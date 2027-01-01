// Run only during a reserved MI210 window. Each case owns a fresh graph capture.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

static bool run_case(int prefix, int window, ggml_type type) {
    constexpr int D = 256, L = 8, H = 4;
    const int n = (prefix + L + 255) / 256 * 256;
    setenv("GGML_HIP_GV_SWA_PREFIX", std::to_string(prefix).c_str(), 1);
    setenv("GGML_HIP_GV_SWA_WINDOW", std::to_string(window).c_str(), 1);
    auto * backend = ggml_backend_cuda_init(0);
    GGML_ASSERT(backend);
    auto * ctx = ggml_init({16*ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true});
    GGML_ASSERT(ctx);
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, L, H);
    auto * k = ggml_new_tensor_2d(ctx, type, D, n);
    auto * v = ggml_new_tensor_2d(ctx, type, D, n);
    auto * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n, L);
    auto * out = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f/16, 0, 0);
    auto * graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, out);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer);
    std::mt19937 rng(123);
    auto sample = [&]() { return (int(rng() % 129) - 64) / 64.0f; };
    std::vector<float> Q(D*L*H), K(n*D), V(n*D), result(Q.size());
    std::generate(Q.begin(), Q.end(), sample);
    ggml_backend_tensor_set(q, Q.data(), 0, ggml_nbytes(q));
    auto upload = [&](ggml_tensor * t, std::vector<float> & data) {
        std::generate(data.begin(), data.end(), sample);
        std::vector<uint8_t> bytes(ggml_nbytes(t));
        ggml_quantize_chunk(type, data.data(), bytes.data(), 0, n, D, nullptr);
        ggml_backend_tensor_set(t, bytes.data(), 0, bytes.size());
        ggml_get_type_traits(type)->to_float(bytes.data(), data.data(), n*D);
    };
    upload(k, K);
    upload(v, V);
    // Supply only the causal right edge so a missing kernel left bound fails parity.
    std::vector<ggml_fp16_t> M(n*L, ggml_fp32_to_fp16(-INFINITY));
    for (int i = 0; i < L; ++i) {
        std::fill_n(M.begin() + i*n, prefix + i + 1, ggml_fp32_to_fp16(0));
    }
    ggml_backend_tensor_set(mask, M.data(), 0, ggml_nbytes(mask));
    auto compute = [&]() {
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
    };
    for (int i = 0; i < 3; ++i) {
        compute();
    }
    using clock = std::chrono::steady_clock;
    const auto start = clock::now();
    for (int i = 0; i < 10; ++i) {
        compute();
    }
    const double us = std::chrono::duration<double, std::micro>(clock::now() - start).count()/10;
    ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
    float error = 0;
    for (int i = 0; i < L; ++i) {
        for (int h = 0; h < H; ++h) {
            const int first = std::max(0, prefix + i + 1 - window);
            std::vector<float> scores(prefix + i + 1 - first);
            for (int j = first; j <= prefix + i; ++j) {
                float dot = 0;
                for (int d = 0; d < D; ++d) {
                    dot += Q[(h*L + i)*D + d] * K[j*D + d];
                }
                scores[j - first] = dot/16;
            }
            const float peak = *std::max_element(scores.begin(), scores.end());
            float sum = 0, ref[D] = {};
            for (int j = first; j <= prefix + i; ++j) {
                const float weight = std::exp(scores[j - first] - peak);
                sum += weight;
                for (int d = 0; d < D; ++d) {
                    ref[d] += weight * V[j*D + d];
                }
            }
            for (int d = 0; d < D; ++d) {
                const float diff = std::abs(result[(i*H + h)*D + d] - ref[d]/sum);
                GGML_ASSERT(std::isfinite(diff));
                error = std::max(error, diff);
            }
        }
    }
    printf("{\"prefix\":%d,\"window\":%d,\"type\":\"%s\",\"max_err\":%.9g,\"latency_us\":%.9g}\n",
           prefix, window, ggml_type_name(type), error, us);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return error <= 0.002f;
}

int main() {
    bool ok = true;
    for (int prefix : {8, 64, 2048, 8192}) {
        for (int window : {1, 4, 7, 16, 64, 2048}) {
            for (auto type : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
                ok &= run_case(prefix, window, type);
            }
        }
    }
    return ok ? 0 : 1;
}
