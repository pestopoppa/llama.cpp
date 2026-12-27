#include "llama-kv-sealkv.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

#define CHECK(expr) do { if (!(expr)) { throw std::runtime_error(#expr); } } while (0)

using cache = llama_kv_sealkv;
using row = cache::row;
using score_mode = cache::score_mode;

constexpr size_t block_size = cache::default_block_size;
constexpr double score_scale = 1.0 / 16.0;
using baseline_row = std::array<block_q4_1, cache::head_dim / QK4_1>;

static_assert(sizeof(cache::quant_row) == 144, "q4_0 row bytes");
static_assert(sizeof(baseline_row) == 160, "q4_1 row bytes");
static_assert(cache::sealed_bytes_per_row() == 160.0, "q4_0 row plus amortized FP16 mean");

static double dot(const row & a, const row & b) {
    double sum = 0;
    for (size_t d = 0; d < a.size(); ++d) {
        sum += static_cast<double>(a[d]) * b[d];
    }
    return sum;
}

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    CHECK(_putenv_s(name, value ? value : "") == 0);
#else
    CHECK((value ? setenv(name, value, 1) : unsetenv(name)) == 0);
#endif
}

static void check_opt_in() {
    set_env("LLAMA_KV_SEALKV_BMS", nullptr);
    set_env("LLAMA_KV_SEALKV_BLOCK", "2");
    ggml_lever_registry_reset_for_test("");
    CHECK(!cache::from_env(false));

    set_env("LLAMA_KV_SEALKV_BMS", "1");
    ggml_lever_registry_reset_for_test("");
    auto small = cache::from_env(false);
    CHECK(small.has_value());
    small->append(row{});
    CHECK(small->tail_rows() == 1);
    small->append(row{});
    CHECK(small->sealed_rows() == 2 && small->tail_rows() == 0);

    for (const char * value : {static_cast<const char *>(nullptr), "0", "bogus", "2x"}) {
        set_env("LLAMA_KV_SEALKV_BLOCK", value);
        auto standard = cache::from_env(false);
        CHECK(standard.has_value());
        for (size_t i = 0; i < block_size; ++i) {
            standard->append(row{});
        }
        CHECK(standard->sealed_rows() == block_size && standard->tail_rows() == 0);
    }
}

static void check_inaccessible(const cache & keys, const row & q, size_t k, size_t prefix) {
    for (auto mode : {score_mode::reconstruct, score_mode::factored}) {
        try {
            keys.score(q, k, prefix, mode);
        } catch (const std::out_of_range &) {
            continue;
        }
        throw std::runtime_error("SealKV exposed a key or mean outside the prefix");
    }
}

static void check_causal_tail() {
    for (bool rotate : {false, true}) {
        cache keys(block_size, rotate);
        const row q{1.25f, -2.0f};
        for (size_t i = 0; i < 2 * block_size - 1; ++i) {
            const row key{static_cast<float>(i + 1), -0.5f};
            keys.append(key);
            const size_t prefix = i + 1;
            const size_t sealed = prefix / block_size * block_size;
            CHECK(keys.size() == prefix && keys.sealed_rows() == sealed && keys.tail_rows() == prefix - sealed);
            CHECK(keys.payload_bytes() == sealed * 160 + keys.tail_rows() * sizeof(row));
            for (size_t k = sealed; k < prefix; ++k) {
                const row raw{static_cast<float>(k + 1), -0.5f};
                CHECK(keys.score(q, k, prefix, score_mode::reconstruct) == dot(q, raw));
                CHECK(keys.score(q, k, prefix, score_mode::factored) == dot(q, raw));
            }
            check_inaccessible(keys, q, i + 1, prefix);
        }
        const double first_block = keys.score(q, 0, block_size, score_mode::factored);
        keys.append(row{4096.0f, 256.0f});
        CHECK(keys.sealed_rows() == 2 * block_size && keys.tail_rows() == 0);
        CHECK(keys.payload_bytes() == keys.size() * sizeof(baseline_row));
        CHECK(keys.score(q, 0, block_size, score_mode::factored) == first_block);
        check_inaccessible(keys, q, 0, block_size - 1);
        check_inaccessible(keys, q, block_size, 2 * block_size - 1);
    }
}

static void check_mean_restoration() {
    const row key{3.5f, -9.0f};
    const row q{2.0f, 4.0f};
    for (bool rotate : {false, true}) {
        cache keys(block_size, rotate);
        for (size_t i = 0; i < block_size; ++i) {
            keys.append(key);
        }
        // Constant keys have zero residual, so the score comes entirely from the mean.
        CHECK(keys.score(q, 0, block_size, score_mode::reconstruct) == -29.0);
        CHECK(keys.score(q, 0, block_size, score_mode::factored) == -29.0);
    }
}

static void softmax(std::vector<double> & logits) {
    const double max = *std::max_element(logits.begin(), logits.end());
    double sum = 0;
    for (double & x : logits) {
        x = std::exp(x - max);
        sum += x;
    }
    for (double & x : logits) {
        x /= sum;
    }
}

struct attention_error {
    double kld = 0;
    double output_error_sq = 0;

    void add(const std::vector<double> & p, const std::vector<double> & approx,
            const std::vector<row> & values) {
        std::array<double, cache::head_dim> error{};
        for (size_t i = 0; i < p.size(); ++i) {
            kld += p[i] * std::log(p[i] / approx[i]);
            for (size_t d = 0; d < error.size(); ++d) {
                error[d] += (approx[i] - p[i]) * values[i][d];
            }
        }
        for (double x : error) {
            output_error_sq += x * x;
        }
    }
};

static void check_scores_and_quality() {
    constexpr size_t n_keys = 16 * block_size;
    constexpr size_t n_queries = 64;
    std::mt19937 rng(141);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    cache plain(block_size, false);
    cache rotated(block_size, true);
    std::vector<row> keys(n_keys), values(n_keys), baseline(n_keys);
    const std::array<size_t, 4> outlier_channels = {7, 29, 98, 201};
    const std::array<float, 4> channel_bias = {13.0f, -11.0f, 9.0f, -8.0f};
    for (size_t i = 0; i < n_keys; ++i) {
        for (size_t d = 0; d < cache::head_dim; ++d) {
            keys[i][d] = normal(rng);
            values[i][d] = normal(rng);
        }
        for (size_t j = 0; j < outlier_channels.size(); ++j) {
            float & key = keys[i][outlier_channels[j]];
            const float drift = std::sin(0.5f * (i / block_size) + j);
            key = 1.8f * key + channel_bias[j] * (1.0f + 0.2f * drift);
        }
        plain.append(keys[i]);
        rotated.append(keys[i]);
        row key_rot = keys[i];
        cache::fwht(key_rot);
        baseline_row quant;
        quantize_row_q4_1_ref(key_rot.data(), quant.data(), cache::head_dim);
        dequantize_row_q4_1(quant.data(), baseline[i].data(), cache::head_dim);
    }
    CHECK(rotated.payload_bytes() == n_keys * sizeof(baseline_row));

    attention_error bms_error, baseline_error;
    double output_ref_sq = 0;
    double max_diff = 0;
    for (size_t t = 0; t < n_queries; ++t) {
        row q;
        for (float & x : q) {
            x = normal(rng);
        }
        row q_rot = q;
        cache::fwht(q_rot);
        CHECK(std::abs(dot(q_rot, q_rot) - dot(q, q)) < 1e-4);

        std::vector<double> p(n_keys), bms(n_keys), q4_1(n_keys);
        for (size_t i = 0; i < n_keys; ++i) {
            for (const cache * kv : {&plain, &rotated}) {
                const double direct = kv->score(q, i, n_keys, score_mode::reconstruct);
                const double factored = kv->score(q, i, n_keys, score_mode::factored);
                CHECK(std::isfinite(direct) && std::isfinite(factored));
                max_diff = std::max(max_diff, std::abs(direct - factored));
            }
            p[i] = dot(q, keys[i]) * score_scale;
            bms[i] = rotated.score(q, i, n_keys, score_mode::factored) * score_scale;
            q4_1[i] = dot(q_rot, baseline[i]) * score_scale;
        }
        softmax(p);
        softmax(bms);
        softmax(q4_1);
        bms_error.add(p, bms, values);
        baseline_error.add(p, q4_1, values);
        for (size_t d = 0; d < cache::head_dim; ++d) {
            double ref = 0;
            for (size_t i = 0; i < n_keys; ++i) {
                ref += p[i] * values[i][d];
            }
            output_ref_sq += ref * ref;
        }
    }

    const double bms_rel_l2 = std::sqrt(bms_error.output_error_sq / output_ref_sq);
    const double baseline_rel_l2 = std::sqrt(baseline_error.output_error_sq / output_ref_sq);
    std::printf("sealkv_bms_B32|q4_0|rot: %.1f B/row, KLD %.12f, rel-L2 %.12f\n",
            cache::sealed_bytes_per_row(), bms_error.kld / n_queries, bms_rel_l2);
    std::printf("plain q4_1|rot: %.1f B/row, KLD %.12f, rel-L2 %.12f\n",
            static_cast<double>(sizeof(baseline_row)), baseline_error.kld / n_queries, baseline_rel_l2);
    std::printf("score identity max abs diff %.12g\n", max_diff);
    CHECK(max_diff < 1e-5);
    CHECK(bms_error.kld < baseline_error.kld);
    CHECK(bms_rel_l2 < baseline_rel_l2);
}

int main() {
    try {
        check_opt_in();
        check_causal_tail();
        check_mean_restoration();
        check_scores_and_quality();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
