#include "llama-q4k-hessian-refit.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void check(bool passed, const char * message) {
    if (!passed) {
        fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

static void check_decode(const std::vector<block_q4_K> & blocks, std::vector<float> & decoded) {
    std::fill(decoded.begin(), decoded.end(), NAN);
    dequantize_row_q4_K(blocks.data(), decoded.data(), decoded.size());
    check(std::all_of(decoded.begin(), decoded.end(), [](float v) { return std::isfinite(v); }),
            "stock Q4_K decoder returned non-finite data");
}

static void check_layout() {
    for (int k : { 256, 512, 2048, 4096, 6144 }) {
        std::vector<float> weights(k), decoded(k), diagonal(k);
        std::vector<float> grams(k * QK_K);
        std::vector<block_q4_K> stock(k / QK_K), dense(k / QK_K), diag(k / QK_K);
        for (int i = 0; i < k; ++i) {
            weights[i] = float((i * 43) % 97 - 50) / 97;
            diagonal[i] = float(1 + i % 23);
            grams[i * QK_K + i % QK_K] = diagonal[i];
        }
        quantize_row_q4_K_ref(weights.data(), stock.data(), k);
        refit_row_q4_K_hessian(weights.data(), grams.data(), k, dense.data(), 0.25f, 1);
        refit_row_q4_K_imatrix(weights.data(), diagonal.data(), k, diag.data(), 1);
        const size_t bytes = ggml_row_size(GGML_TYPE_Q4_K, k);
        for (const auto * blocks : { &stock, &dense, &diag }) {
            check(blocks->size() * sizeof(block_q4_K) == bytes && bytes == size_t(k / QK_K) * 144,
                    "Q4_K artifact size changed");
            check(ggml_validate_row_data(GGML_TYPE_Q4_K, blocks->data(), bytes), "invalid Q4_K artifact");
            check_decode(*blocks, decoded);
        }

        std::fill(grams.begin(), grams.end(), 0.0f);
        refit_row_q4_K_hessian(weights.data(), grams.data(), k, dense.data());
        refit_row_q4_K_imatrix(weights.data(), nullptr, k, diag.data());
        check(std::memcmp(dense.data(), stock.data(), bytes) == 0 &&
                std::memcmp(diag.data(), stock.data(), bytes) == 0, "missing calibration changed stock Q4_K");
        for (int i = 0; i < k; ++i) {
            grams[i * QK_K + i % QK_K] = diagonal[i];
        }

        std::fill(weights.begin(), weights.end(), 0.0f);
        refit_row_q4_K_hessian(weights.data(), grams.data(), k, dense.data());
        refit_row_q4_K_imatrix(weights.data(), diagonal.data(), k, diag.data());
        for (const auto * blocks : { &dense, &diag }) {
            check_decode(*blocks, decoded);
            check(std::all_of(decoded.begin(), decoded.end(), [](float v) { return v == 0; }),
                    "zero row changed during refit");
        }
        printf("K=%d bytes=%zu (stock, Hessian, imatrix)\n", k, bytes);
    }
}

constexpr int width = 512;
constexpr int rows = 24;
constexpr int samples = 768;
constexpr int rank = 16;

static float draw(std::mt19937 & rng) {
    // Use fixed uniform draws so the fixture is independent of normal_distribution implementations.
    float sum = 0;
    for (int i = 0; i < 6; ++i) {
        sum += float(rng() >> 8) * (1.0f / 16777216);
    }
    return (sum - 3) * 1.41421356f;
}

static std::vector<float> activations(std::mt19937 & rng, const std::vector<float> & mix,
        const std::array<float, width> & scale) {
    std::vector<float> data(samples * width);
    for (int n = 0; n < samples; ++n) {
        for (int block = 0; block < width; block += QK_K) {
            std::array<float, rank> latent;
            for (float & v : latent) {
                v = draw(rng);
            }
            for (int i = block; i < block + QK_K; ++i) {
                float v = 0.25f * draw(rng);
                for (int r = 0; r < rank; ++r) {
                    v += mix[i * rank + r] * latent[r];
                }
                data[n * width + i] = v * scale[i];
            }
        }
    }
    return data;
}

static std::vector<float> block_grams(const std::vector<float> & data) {
    std::vector<float> result(width * QK_K);
    for (int block = 0; block < width; block += QK_K) {
        float * gram = result.data() + block * QK_K;
        for (int i = 0; i < QK_K; ++i) {
            for (int j = 0; j <= i; ++j) {
                double sum = 0;
                for (int n = 0; n < samples; ++n) {
                    const float * x = data.data() + n * width + block;
                    sum += double(x[i]) * x[j];
                }
                gram[i * QK_K + j] = gram[j * QK_K + i] = float(sum / samples);
            }
        }
    }
    return result;
}

struct metrics {
    double mse;
    double rel_l2;
};

static metrics measure(const std::vector<float> & activations, const std::vector<float> & weights,
        const std::vector<float> & decoded) {
    double error = 0;
    double reference = 0;
    for (int n = 0; n < samples; ++n) {
        for (int row = 0; row < rows; ++row) {
            double residual = 0;
            double output = 0;
            for (int i = 0; i < width; ++i) {
                const double x = activations[n * width + i];
                const double w = weights[row * width + i];
                residual += x * (w - decoded[row * width + i]);
                output += x * w;
            }
            error += residual * residual;
            reference += output * output;
        }
    }
    return { error / (samples * rows), std::sqrt(error / reference) };
}

static void check_quality() {
    std::mt19937 fixture_rng(7), cal_rng(11), val_rng(19);
    std::vector<float> weights(rows * width), mix(width * rank);
    std::array<float, width> scale;
    for (float & w : weights) {
        w = 0.02f * draw(fixture_rng);
    }
    for (float & v : mix) {
        v = draw(fixture_rng) / std::sqrt(float(rank));
    }
    for (float & v : scale) {
        v = std::exp(0.7f * draw(fixture_rng));
    }
    const auto cal = activations(cal_rng, mix, scale);
    const auto val = activations(val_rng, mix, scale);
    const auto grams = block_grams(cal);
    std::array<float, width> diagonal;
    for (int i = 0; i < width; ++i) {
        diagonal[i] = grams[i * QK_K + i % QK_K];
    }

    std::vector<block_q4_K> stock(rows * width / QK_K), dense(stock.size());
    std::vector<block_q4_K> repeated(stock.size()), diag(stock.size());
    quantize_row_q4_K_ref(weights.data(), stock.data(), weights.size());
    for (int row = 0; row < rows; ++row) {
        const float * w = weights.data() + row * width;
        const int offset = row * width / QK_K;
        refit_row_q4_K_hessian(w, grams.data(), width, dense.data() + offset, 0.25f, 3);
        refit_row_q4_K_hessian(w, grams.data(), width, repeated.data() + offset);
        refit_row_q4_K_imatrix(w, diagonal.data(), width, diag.data() + offset);
    }
    check(std::memcmp(dense.data(), repeated.data(), dense.size() * sizeof(block_q4_K)) == 0,
            "Hessian refit was not deterministic");

    std::vector<float> y_stock(weights.size()), y_dense(weights.size()), y_diag(weights.size());
    check_decode(stock, y_stock);
    check_decode(dense, y_dense);
    check_decode(diag, y_diag);

    const auto evaluate = [&](const char * name, const std::vector<float> & data) {
        const auto baseline = measure(data, weights, y_stock);
        const auto refit = measure(data, weights, y_dense);
        const auto imatrix = measure(data, weights, y_diag);
        printf("%s MSE %.10g -> %.10g (-%.6f%%), rel-L2 %.10g -> %.10g (-%.6f%%), imatrix MSE %.10g\n",
                name, baseline.mse, refit.mse, 100 * (1 - refit.mse / baseline.mse),
                baseline.rel_l2, refit.rel_l2, 100 * (1 - refit.rel_l2 / baseline.rel_l2), imatrix.mse);
        check(refit.mse < 0.97 * baseline.mse && refit.rel_l2 < 0.985 * baseline.rel_l2,
                "Hessian refit failed the minimum improvement over stock Q4_K");
        check(refit.mse < imatrix.mse, "Hessian refit failed to improve on diagonal refit");
    };
    evaluate("calibration", cal);
    evaluate("held-out", val);
}

int main() {
    check_layout();
    check_quality();
}
