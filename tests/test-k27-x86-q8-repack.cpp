// [K27] x86 AVX-512 VNNI Q8_0_4x8 repack GEMV/GEMM: correctness vs exact int64 reference and vs the
// generic scalar kernel, plus a 1-thread microbench (VNNI vs generic).
//
// Layout under test: block_q8_0x4 with blocklen 8 (repack_q8_0_to_q8_0_4_bl(t, 8, ...)):
//   d[4] = fp16 scales of 4 rows; qs[k*32 + j*8 + i] = row j, element 8k+i (k=0..3, i=0..7).
// GEMM activations use the same interleave over 4 activation rows (ggml_quantize_mat_q8_0_4x8).
//
// Checks:
//   1. int-exact mode (all scales 1.0): VNNI output == exact int64 dot, bit-for-bit, incl. all -128
//      weights x all -128 activations (128*128*K).
//   2. random mode: |VNNI - ref| <= 1e-5 * sum|per-block terms|; generic: <= 1e-5 * sum|per-8-chunk terms|
//      (its own accumulation granularity).
//   K in {32, 64, 256, 2560}, M in {1, 4, 8, 64}, N in {1, 4, 8, 20, 32} (N=1: skipped, the 4-row
//   interleave cannot represent it and the trait selector returns nullptr for ne[1] % 4 != 0).

#include "ggml.h"
#include "ggml-cpu.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

extern "C" {
// On x86 arch-fallback.h maps *_generic -> these names, i.e. these are the generic scalar kernels.
void ggml_gemv_q8_0_4x8_q8_0(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void ggml_gemm_q8_0_4x8_q8_0(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void ggml_gemv_q8_0_4x8_q8_0_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void ggml_gemm_q8_0_4x8_q8_0_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
}

static int g_fail = 0;
#define K27_CHECK(cond, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "K27 FAIL [%s:%d] %s: ", __FILE__, __LINE__, #cond); \
        std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); \
        ++g_fail; \
    } \
} while (0)

namespace {

struct q8x4 { ggml_fp16_t d[4]; int8_t qs[128]; };
static_assert(sizeof(q8x4) == 136, "block_q8_0x4 size");
struct q8 { ggml_fp16_t d; int8_t qs[32]; };
static_assert(sizeof(q8) == 34, "block_q8_0 size");

enum class mode { random, ones_scale, all_neg128 };

struct rows {
    int64_t r = 0, k = 0;
    std::vector<int8_t> q;   // r*k
    std::vector<float>  d;   // r*(k/32), already fp16-rounded
};

static rows make_rows(int64_t r, int64_t k, mode md, std::mt19937 & rng) {
    rows x; x.r = r; x.k = k;
    x.q.resize(r * k); x.d.resize(r * (k / 32));
    std::uniform_int_distribution<int> qd(-128, 127);
    std::uniform_real_distribution<float> sd(0.001f, 0.05f);
    for (auto & v : x.q) {
        v = md == mode::all_neg128 ? (int8_t) -128 : (int8_t) qd(rng);
    }
    // sprinkle extra -128s in random mode
    if (md != mode::all_neg128) {
        for (int64_t i = 0; i < r * k; i += 7) x.q[i] = -128;
    }
    for (auto & v : x.d) {
        v = md == mode::random ? ggml_fp16_to_fp32(ggml_fp32_to_fp16(sd(rng))) : 1.0f;
    }
    return x;
}

// pack 4 consecutive rows starting at r0 into block_q8_0x4 (blocklen 8)
static std::vector<q8x4> pack4(const rows & x) {
    const int64_t nb = x.k / 32;
    std::vector<q8x4> out((x.r / 4) * nb);
    for (int64_t g = 0; g < x.r / 4; ++g) {
        for (int64_t b = 0; b < nb; ++b) {
            q8x4 & o = out[g * nb + b];
            for (int j = 0; j < 4; ++j) {
                o.d[j] = ggml_fp32_to_fp16(x.d[(g * 4 + j) * nb + b]);
                for (int kk = 0; kk < 4; ++kk) {
                    std::memcpy(o.qs + kk * 32 + j * 8, &x.q[(g * 4 + j) * x.k + b * 32 + kk * 8], 8);
                }
            }
        }
    }
    return out;
}

static std::vector<q8> plain(const rows & x, int64_t row) {
    const int64_t nb = x.k / 32;
    std::vector<q8> out(nb);
    for (int64_t b = 0; b < nb; ++b) {
        out[b].d = ggml_fp32_to_fp16(x.d[row * nb + b]);
        std::memcpy(out[b].qs, &x.q[row * x.k + b * 32], 32);
    }
    return out;
}

// exact reference: per block int64 dot, accumulated in double; also returns sum|terms| for tolerance
// mag8 = sum |8-element chunk terms|: the error scale of the generic kernel, which accumulates per chunk.
static void ref_dot(const rows & w, int64_t n, const rows & a, int64_t m, double & val, double & mag, double & mag8, int64_t & isum) {
    const int64_t nb = w.k / 32;
    val = 0; mag = 0; mag8 = 0; isum = 0;
    for (int64_t b = 0; b < nb; ++b) {
        int64_t s = 0;
        const double sc = (double) w.d[n * nb + b] * a.d[m * nb + b];
        for (int c = 0; c < 4; ++c) {
            int64_t s8 = 0;
            for (int i = c * 8; i < c * 8 + 8; ++i) {
                s8 += (int64_t) w.q[n * w.k + b * 32 + i] * a.q[m * a.k + b * 32 + i];
            }
            s += s8; mag8 += std::fabs((double) s8 * sc);
        }
        isum += s;
        const double t = (double) s * w.d[n * nb + b] * a.d[m * nb + b];
        val += t; mag += std::fabs(t);
    }
}

static void run_case(int64_t K, int64_t M, int64_t N, mode md, std::mt19937 & rng) {
    const char * mname = md == mode::random ? "random" : md == mode::ones_scale ? "int-exact" : "all-128";
    if (N % 4 != 0) {
        std::printf("  skip K=%lld M=%lld N=%lld (%s): N %% 4 != 0 not representable / not dispatched\n",
                    (long long) K, (long long) M, (long long) N, mname);
        return;
    }
    rows w = make_rows(N, K, md, rng);
    rows a = make_rows(M, K, md, rng);
    std::vector<q8x4> wp = pack4(w);

    std::vector<float> out_v(M * N, NAN), out_g(M * N, NAN);
    // GEMM over M - M%4 rows, GEMV for the rest (mirrors tensor_traits::forward_mul_mat)
    const int64_t m4 = M - M % 4;
    if (m4 > 0) {
        rows a4 = a; a4.r = m4;
        std::vector<q8x4> ap = pack4(a4);
        ggml_gemm_q8_0_4x8_q8_0_avx512vnni((int) K, out_v.data(), N, wp.data(), ap.data(), (int) m4, (int) N);
        ggml_gemm_q8_0_4x8_q8_0          ((int) K, out_g.data(), N, wp.data(), ap.data(), (int) m4, (int) N);
    }
    for (int64_t m = m4; m < M; ++m) {
        std::vector<q8> ar = plain(a, m);
        ggml_gemv_q8_0_4x8_q8_0_avx512vnni((int) K, out_v.data() + m * N, N, wp.data(), ar.data(), 1, (int) N);
        ggml_gemv_q8_0_4x8_q8_0          ((int) K, out_g.data() + m * N, N, wp.data(), ar.data(), 1, (int) N);
    }
    // also: GEMV on every row (decode path) must match the reference independently of GEMM
    std::vector<float> out_gv(M * N, NAN);
    for (int64_t m = 0; m < M; ++m) {
        std::vector<q8> ar = plain(a, m);
        ggml_gemv_q8_0_4x8_q8_0_avx512vnni((int) K, out_gv.data() + m * N, N, wp.data(), ar.data(), 1, (int) N);
    }

    double max_rel_v = 0, max_rel_g = 0, max_vg = 0;
    int bad = 0;
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            double ref, mag, mag8; int64_t isum;
            ref_dot(w, n, a, m, ref, mag, mag8, isum);
            const float v = out_v[m * N + n], gv = out_gv[m * N + n], g = out_g[m * N + n];
            const double den = mag > 0 ? mag : 1.0;
            const double rv = std::fabs(v - ref) / den, rgv = std::fabs(gv - ref) / den, rg = std::fabs(g - ref) / (mag8 > 0 ? mag8 : 1.0);
            max_rel_v = std::fmax(max_rel_v, std::fmax(rv, rgv));
            max_rel_g = std::fmax(max_rel_g, rg);
            max_vg = std::fmax(max_vg, std::fabs((double) v - g));
            if (md != mode::random) {
                // scales are exactly 1.0: per-block int sums are exact in fp32 when |sum| < 2^24 or when all
                // per-block partials are 2^19-multiples (all -128 case)
                if (std::llabs(isum) < (1ll << 24) || md == mode::all_neg128) {
                    if (v != (float) isum || gv != (float) isum) {
                        if (bad++ < 4) {
                            K27_CHECK(false, "%s K=%lld M=%lld N=%lld m=%lld n=%lld: vnni=%.1f gemv=%.1f exact=%lld",
                                      mname, (long long) K, (long long) M, (long long) N, (long long) m, (long long) n,
                                      v, gv, (long long) isum);
                        }
                    }
                }
                if (md == mode::all_neg128) {
                    K27_CHECK(isum == 16384ll * K, "all-128 exact sum %lld", (long long) isum);
                }
            }
        }
    }
    K27_CHECK(bad == 0, "%s K=%lld M=%lld N=%lld: %d non-bit-exact outputs", mname, (long long) K, (long long) M, (long long) N, bad);
    K27_CHECK(max_rel_v <= 1e-5, "%s K=%lld M=%lld N=%lld: vnni max_rel=%.3g", mname, (long long) K, (long long) M, (long long) N, max_rel_v);
    K27_CHECK(max_rel_g <= 1e-5, "%s K=%lld M=%lld N=%lld: generic max_rel=%.3g", mname, (long long) K, (long long) M, (long long) N, max_rel_g);
    std::printf("  %-9s K=%-5lld M=%-3lld N=%-3lld vnni_rel=%.2e generic_rel=%.2e |vnni-generic|max=%.3g %s\n",
                mname, (long long) K, (long long) M, (long long) N, max_rel_v, max_rel_g, max_vg,
                (bad == 0 && max_rel_v <= 1e-5 && max_rel_g <= 1e-5) ? "OK" : "FAIL");
}

template <typename F>
static double bench_ns(F && f, int reps) {
    f(); // warm
    double best = 1e30;
    for (int r = 0; r < 5; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) f();
        auto t1 = std::chrono::steady_clock::now();
        best = std::fmin(best, std::chrono::duration<double, std::nano>(t1 - t0).count() / reps);
    }
    return best;
}

static void bench(int64_t K, int64_t N, int64_t M, std::mt19937 & rng) {
    rows w = make_rows(N, K, mode::random, rng);
    rows a = make_rows(M == 1 ? 1 : M, K, mode::random, rng);
    std::vector<q8x4> wp = pack4(w);
    std::vector<float> out(M * N);
    double tv, tg;
    if (M == 1) {
        std::vector<q8> ar = plain(a, 0);
        tv = bench_ns([&] { ggml_gemv_q8_0_4x8_q8_0_avx512vnni((int) K, out.data(), N, wp.data(), ar.data(), 1, (int) N); }, 20);
        tg = bench_ns([&] { ggml_gemv_q8_0_4x8_q8_0          ((int) K, out.data(), N, wp.data(), ar.data(), 1, (int) N); }, 3);
    } else {
        std::vector<q8x4> ap = pack4(a);
        tv = bench_ns([&] { ggml_gemm_q8_0_4x8_q8_0_avx512vnni((int) K, out.data(), N, wp.data(), ap.data(), (int) M, (int) N); }, 3);
        tg = bench_ns([&] { ggml_gemm_q8_0_4x8_q8_0          ((int) K, out.data(), N, wp.data(), ap.data(), (int) M, (int) N); }, 1);
    }
    const double gops = 2.0 * K * N * M;
    std::printf("  bench 1T %s K=%lld N=%lld M=%lld: vnni %.3f ms (%.1f GOP/s)  generic %.3f ms (%.1f GOP/s)  speedup x%.2f\n",
                M == 1 ? "GEMV" : "GEMM", (long long) K, (long long) N, (long long) M,
                tv * 1e-6, gops / tv, tg * 1e-6, gops / tg, tg / tv);
}

} // namespace

int main(int argc, char ** argv) {
    bool do_bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-bench") == 0) do_bench = false;
    }
#if !(defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__))
    std::printf("note: test TU built without AVX-512 VNNI flags; the library decides which kernel runs\n");
#endif
    ggml_cpu_init(); // FP16 tables used by the kernels
    std::mt19937 rng(0x27);
    const int64_t Ks[] = { 32, 64, 256, 2560 };
    const int64_t Ms[] = { 1, 4, 8, 64 };
    const int64_t Ns[] = { 1, 4, 8, 20, 32 };
    for (mode md : { mode::all_neg128, mode::ones_scale, mode::random }) {
        for (int64_t K : Ks) for (int64_t M : Ms) for (int64_t N : Ns) {
            run_case(K, M, N, md, rng);
        }
    }
    if (do_bench) {
        bench(4096, 4096, 1, rng);
        bench(2560, 2560, 1, rng);
        bench(4096, 1024, 64, rng);
    }
    if (g_fail) {
        std::printf("K27 test: %d FAILURE(S)\n", g_fail);
        return 1;
    }
    std::printf("K27 test: ALL OK\n");
    return 0;
}
