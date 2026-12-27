#include "ggml-cpu/kv-semantic-int4-pagemean.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>

namespace codec = ggml_semantic_int4;

#define CHECK(expr) do { if (!(expr)) { throw std::runtime_error(#expr); } } while (0)

using rows = std::vector<codec::vector>;
using logits = std::vector<double>;

static double dot(const codec::vector & q, const codec::vector & x) {
    double sum = 0;
    for (int i = 0; i < codec::dimension; ++i) {
        sum += static_cast<double>(q[i]) * x[i];
    }
    return sum;
}

// Use the original row norm as the common denominator for all three encodings.
static double residual_rel_l2(const rows & exact, const rows & approx) {
    double error = 0;
    double norm = 0;
    for (size_t t = 0; t < exact.size(); ++t) {
        for (int i = 0; i < codec::dimension; ++i) {
            const double x = exact[t][i];
            const double delta = x - approx[t][i];
            error += delta * delta;
            norm += x * x;
        }
    }
    return std::sqrt(error / norm);
}

static double logsumexp(const logits & x) {
    const double highest = *std::max_element(x.begin(), x.end());
    double sum = 0;
    for (double v : x) {
        sum += std::exp(v - highest);
    }
    return highest + std::log(sum);
}

static double kld(const logits & exact, const logits & approx) {
    const double exact_norm = logsumexp(exact);
    const double approx_norm = logsumexp(approx);
    double sum = 0;
    for (size_t t = 0; t < exact.size(); ++t) {
        const double log_p = exact[t] - exact_norm;
        sum += std::exp(log_p) * (log_p - (approx[t] - approx_norm));
    }
    return sum;
}

template<class Row>
static void check_causal(const rows & input, bool rotate) {
    // KVQ-CAUSAL-LEAK-GATE-1: mutate every token after the inclusive cutoff.
    constexpr size_t cutoff = 100;
    rows mutated = input;
    for (size_t t = cutoff + 1; t < mutated.size(); ++t) {
        for (float & v : mutated[t]) {
            v = 11.0f - 3.0f * v;
        }
    }
    const auto before = codec::encode_prefix<Row>(input.data(), cutoff + 1, rotate);
    const auto after = codec::encode_prefix<Row>(mutated.data(), cutoff + 1, rotate);
    const auto full = codec::encode_prefix<Row>(input.data(), input.size(), rotate);
    const auto changed = codec::encode_prefix<Row>(mutated.data(), mutated.size(), rotate);
    CHECK(before.size() == after.size());

    const auto same_page = [](const auto & a, const auto & b) {
        CHECK(a.tokens == b.tokens && a.size == b.size);
        CHECK(std::memcmp(&a.payload, &b.payload, sizeof(a.payload)) == 0);
    };
    size_t sealed = 0;
    size_t partial = 0;
    size_t covered = 0;
    for (size_t p = 0; p < before.size(); ++p) {
        same_page(before[p], after[p]);
        covered += before[p].size;
        CHECK(before[p].tokens[before[p].size - 1] <= cutoff);
        if (before[p].size == codec::page_size) {
            same_page(before[p], full.at(sealed));
            same_page(before[p], changed.at(sealed));
            ++sealed;
        } else {
            ++partial;
        }
    }
    CHECK(covered == cutoff + 1 && sealed > 0 && partial > 0);
    for (const auto * pages : { &full, &changed }) {
        size_t visible = 0;
        for (const auto & page : *pages) {
            if (page.tokens[page.size - 1] <= cutoff) {
                const auto match = std::find_if(before.begin(), before.end(), [&](const auto & candidate) {
                    return candidate.tokens[0] == page.tokens[0];
                });
                CHECK(match != before.end());
                same_page(*match, page);
                visible += page.size == codec::page_size;
            }
        }
        CHECK(visible == sealed);
    }
}

template<class Row>
static void check_quality(const rows & input, const codec::vector & query, bool rotate, size_t bytes_per_row) {
    const auto q = rotate ? codec::wht(query) : query;
    const auto semantic = codec::encode_prefix<Row>(input.data(), input.size(), rotate);
    const auto chrono = codec::encode_prefix<Row>(input.data(), input.size(), rotate, false);
    CHECK(semantic.size() * sizeof(semantic.front().payload) == bytes_per_row * input.size());
    CHECK(chrono.size() * sizeof(chrono.front().payload) == bytes_per_row * input.size());

    const auto decode = [&](const auto & pages, rows & decoded, logits & scores) {
        std::vector<bool> seen(input.size());
        for (const auto & page : pages) {
            CHECK(page.size == codec::page_size);
            const double mean = codec::mean_dot(q, page.payload);
            for (int slot = 0; slot < page.size; ++slot) {
                const size_t t = page.tokens[slot];
                CHECK(t < input.size() && !seen[t]);
                seen[t] = true;
                decoded[t] = codec::reconstruct(page.payload, slot, rotate);
                scores[t] = codec::factored_dot(q, page.payload.rows[slot], mean);
                CHECK(std::abs(scores[t] - dot(query, decoded[t])) <= 1e-5);
            }
        }
        CHECK(std::all_of(seen.begin(), seen.end(), [](bool value) { return value; }));
    };

    rows sem(input.size()), chronological(input.size()), plain(input.size());
    logits exact(input.size()), sem_scores(input.size()), chrono_scores(input.size()), plain_scores(input.size());
    decode(semantic, sem, sem_scores);
    decode(chrono, chronological, chrono_scores);
    for (size_t t = 0; t < input.size(); ++t) {
        codec::q4_0_pagemean row;
        codec::quantize(input[t], row);
        dequantize_row_q4_0(row.blocks, plain[t].data(), codec::dimension);
        exact[t] = dot(query, input[t]);
        plain_scores[t] = dot(query, plain[t]);
    }

    CHECK(residual_rel_l2(input, sem) < residual_rel_l2(input, chronological));
    CHECK(residual_rel_l2(input, sem) < residual_rel_l2(input, plain));
    CHECK(kld(exact, sem_scores) < kld(exact, chrono_scores));
    CHECK(kld(exact, sem_scores) < kld(exact, plain_scores));
    check_causal<Row>(input, rotate);
}

static void set_opt_in(const char * value) {
#ifdef _WIN32
    CHECK(_putenv_s("GGML_KV_SEMANTIC_INT4_PAGEMEAN", value ? value : "") == 0);
#else
    CHECK((value ? setenv("GGML_KV_SEMANTIC_INT4_PAGEMEAN", value, 1)
                 : unsetenv("GGML_KV_SEMANTIC_INT4_PAGEMEAN")) == 0);
#endif
    ggml_lever_registry_reset_for_test("");
}

int main() {
    try {
        set_opt_in(nullptr);
        CHECK(!codec::enabled());
        set_opt_in("1");
        CHECK(codec::enabled());
        set_opt_in("0");
        CHECK(!codec::enabled());

        for (unsigned layer = 0; layer < 16; ++layer) {
            std::mt19937 rng(141 + layer);
            const auto sample = [&]() { return static_cast<float>(rng() >> 8) / 8388608.0f - 1.0f; };
            std::array<codec::vector, 4> topics;
            for (auto & topic : topics) {
                for (float & value : topic) {
                    value = 2.0f * sample();
                }
            }
            rows input(128);
            for (size_t t = 0; t < input.size(); ++t) {
                input[t] = topics[t % topics.size()];
                for (float & value : input[t]) {
                    value += 0.12f * sample();
                }
            }
            codec::vector query;
            for (float & value : query) {
                value = sample() / 16.0f;
            }
            for (bool rotate : { false, true }) {
                check_quality<codec::grp4_int4>(input, query, rotate, 168);
                check_quality<codec::q4_0_pagemean>(input, query, rotate, 176);
            }
        }
        std::puts("16/16 synthetic layers passed both formats, both bases, and KVQ-CAUSAL-LEAK-GATE-1");
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
