#include "ggml-cpu/moe-group-reuse.h"

#include <cfloat>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

using namespace ggml_moe;

static void check(bool ok, const char * what) {
    if (!ok) {
        fprintf(stderr, "failed: %s\n", what);
        std::exit(1);
    }
}

static void test_half() {
    const float cases[] = { 1e5f, 1e20f, FLT_MAX, 65504.f, 65520.f, INFINITY, NAN,
                            0.f, 1.f, 1.00048828125f, 65503.f, FLT_MIN, std::nextafter(0.f, 1.f),
                            std::ldexp(1.f, -24), std::ldexp(1.f, -25), std::ldexp(1.f, -14) };
    std::vector<float> input;
    for (float v : cases) {
        input.push_back(v);
        input.push_back(-v);
    }
    for (int i = 0; i < 65536; ++i) {
        if ((i & 0x7c00) != 0x7c00) {
            input.push_back(ggml_fp16_to_fp32(i));
        }
    }
    std::vector<ggml_fp16_t> result(input.size());
    finite_half(input.data(), result.data(), (int) input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        const float v = input[i];
        const float bounded = std::isnan(v) ? 0.f : v > 65504 ? 65504.f : v < -65504 ? -65504.f : v;
        const auto expected = ggml_fp32_to_fp16(bounded);
        check((result[i] & 0x7c00) != 0x7c00 && result[i] == expected, "finite half");
        if (i < 32) {
            ggml_fp16_t scalar;
            finite_half(&v, &scalar, 1);
            check(scalar == expected, "scalar half");
        }
    }
    check(std::isinf(ggml_fp16_to_fp32(ggml_fp32_to_fp16(65520.f))), "unguarded overflow");
    printf("FP16: %zu values, 0 nonfinite, 0 mismatches\n", input.size());
}

static void fill(block_iq4_xs & w, std::mt19937 & rng) {
    w.d = ggml_fp32_to_fp16(0.00031f);
    w.scales_h = rng();
    for (auto & a : w.scales_l) { a = rng(); }
    for (auto & a : w.qs) { a = rng(); }
}

static void fill(block_q4_K & w, std::mt19937 & rng) {
    w.d = ggml_fp32_to_fp16(0.00173f);
    w.dmin = ggml_fp32_to_fp16(0.0123f);
    for (auto & a : w.scales) { a = rng(); }
    for (auto & a : w.qs) { a = rng(); }
}

template<class W>
static void benchmark(const W * gate, const W * up, const block_q8_K * x, int k) {
    std::vector<std::thread> workers;
    float sums[48] = {};
    const auto begin = std::chrono::steady_clock::now();
    for (int i = 0; i < 48; ++i) {
        workers.emplace_back([=, &sums]() {
            float y[32];
            for (int j = 0; j < 1000; ++j) {
                project(gate, up, x, k, 32, y);
                sums[i] += y[j%32];
            }
        });
    }
    float total = 0;
    for (int i = 0; i < 48; ++i) {
        workers[i].join();
        total += sums[i];
    }
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - begin;
    printf("48 threads, K=%d, %.0f fused rows/s, checksum %g\n", k, 48000/elapsed.count(), total);
}

template<class W>
static void test_rows(ggml_type type, bool bench) {
    const auto dot = ggml_get_type_traits_cpu(type)->vec_dot;
    std::mt19937 rng(741);
    float worst[2] = {};
    for (int k : {256, 2048, 5120, 7168}) {
        const int nb = k/QK_K;
        std::vector<W> gate(nb), up(nb);
        std::vector<block_q8_K> x(32*nb);
        for (int b = 0; b < nb; ++b) {
            fill(gate[b], rng);
            fill(up[b], rng);
        }
        for (int t = 0; t < 32; ++t) {
            for (int b = 0; b < nb; ++b) {
                auto & y = x[t*nb+b];
                y.d = (t%2 ? -1.f : 1.f)*(1 + rng()%31)*0.00017f;
                for (int j = 0; j < QK_K; ++j) {
                    int v = int(rng()%255) - 127;
                    if (t == 0) { v = j%2 ? 127 : -128; }
                    if (t == 1) { v = -128; }
                    if (t == 2) { v = j%2 ? 127 : -127; }
                    y.qs[j] = v;
                    y.bsums[j/16] += v;
                }
            }
        }
        if (bench && k == 7168) {
            benchmark(gate.data(), up.data(), x.data(), k);
        }
        for (int cancel = 0; cancel < 2; ++cancel) {
            if (cancel) {
                for (auto & w : gate) { memset(w.qs, 0x77, sizeof(w.qs)); }
                for (auto & w : up) { memset(w.qs, 0xaa, sizeof(w.qs)); }
            }
            float ref[2][32];
            for (int t = 0; t < 32; ++t) {
                float g, u;
                dot(k, &g, 0, gate.data(), 0, &x[t*nb], 0, 1);
                dot(k, &u, 0, up.data(), 0, &x[t*nb], 0, 1);
                ref[0][t] = g;
                ref[1][t] = g/(1.f + std::exp(-g))*u;
            }
            if (cancel) {
                check(ref[0][2] == 0.f, "alternating cancellation");
            }
            for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 32}) {
                for (int threshold : {1, default_threshold, 16}) {
                    for (int fused : {0, 1}) {
                        float out[33];
                        std::fill_n(out, 33, NAN);
                        project(gate.data(), fused ? up.data() : nullptr, x.data(), k, n, out, threshold);
                        check(std::isnan(out[n]), "tail overwrite");
                        for (int t = 0; t < n; ++t) {
                            const float err = std::fabs(out[t] - ref[fused][t]);
                            if (!(err <= 1e-5f)) {
                                fprintf(stderr, "%s k=%d n=%d t=%d threshold=%d fused=%d got=%g expected=%g\n",
                                        ggml_type_name(type), k, n, t, threshold, fused, out[t], ref[fused][t]);
                                std::exit(1);
                            }
                            worst[fused] = std::max(worst[fused], err);
                        }
                    }
                }
            }
        }
    }
    printf("%s max_abs=%g fused SwiGLU max_abs=%g\n", ggml_type_name(type), worst[0], worst[1]);
}

int main(int argc, char ** argv) {
    const bool bench = argc == 2 && strcmp(argv[1], "--bench-48t") == 0;
    check(argc == 1 || bench, "expected optional --bench-48t");
    ggml_cpu_init();
#ifdef GGML_MOE_ROW_SIMD
    puts("AVX-512 grouped reuse");
#else
    puts("direct CPU fallback");
#endif
    for (int h = 1; h <= 16; ++h) {
        for (int n = 0; n <= 32; ++n) {
            check(dispatch(true, n, h) == (n < h ? route::gpu : route::reuse), "resident split");
            check(dispatch(false, n, h) == (n < h ? route::direct : route::reuse), "CPU split");
        }
    }
    test_half();
    test_rows<block_iq4_xs>(GGML_TYPE_IQ4_XS, bench);
    test_rows<block_q4_K>(GGML_TYPE_Q4_K, bench);
}
