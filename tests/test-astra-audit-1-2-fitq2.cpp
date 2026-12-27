// ASTRA-AUDIT-1-2-FITQ2: (a) MXFP4 IQK Z1+Z2 (GGML_CPU_IQK_MXFP4_Z1Z2) 0-ULP parity; (b) FITQ 2.0 Zen 5 NB=2 parity.
//   (a) Z1Z2=1 vs Z1Z2=0 (same binary, env toggled between calls) must be memcmp-identical for ny=1..8 and
//       K in {32..2048}, on full-range random data. A scalar FP64 reference must agree to 1e-4 relative-to-|terms|.
//       On an "exact regime" data set (small ints, power-of-two scales: every FP32 op is exact) the scalar
//       reference is additionally required to be bit-identical (max_ulp == 0) for both toggle states.
//   (b) fq3 NB=2 vs NB=4 vs scalar FP32 oracle (bit-exact y + exact int32 block dots); fq2/fq4 generic core vs oracle.
#include "ggml.h"
#include "ggml-cpu.h"
#include "iqk_mul_mat.h"
#include "fitq2_zen5.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...) do { ++g_checks; if (!(c)) { ++g_fail; std::fprintf(stderr, "FAIL %s:%d %s : ", __FILE__, __LINE__, #c); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } } while (0)

static const int8_t kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

static uint16_t f32_to_f16(float f) { return (uint16_t) ggml_fp32_to_fp16(f); }
static float    f16_to_f32(uint16_t h) { return ggml_fp16_to_fp32((ggml_fp16_t) h); }

static int64_t ulp_dist(float a, float b) {
    int32_t ia, ib; std::memcpy(&ia, &a, 4); std::memcpy(&ib, &b, 4);
    if (ia < 0) ia = INT32_MIN - ia;
    if (ib < 0) ib = INT32_MIN - ib;
    return std::llabs((int64_t) ia - (int64_t) ib);
}

struct mxfp4_blk { uint8_t e; uint8_t qs[16]; };

struct problem {
    int nx, ny, K;
    std::vector<mxfp4_blk> A, A2;      // nx rows
    std::vector<uint8_t> B;            // ny rows in Q8_2_X4_H layout
    size_t strideA, strideB;
    std::vector<uint16_t> dy;          // [ny][nb] fp16 scales (as stored)
    std::vector<int8_t>   qy;          // [ny][K]
};

static void build(problem & p, int nx, int ny, int K, bool exact, uint32_t seed, bool second) {
    std::mt19937 rng(seed);
    const int nb = K / 32;
    p.nx = nx; p.ny = ny; p.K = K;
    p.strideA = (size_t) nb * sizeof(mxfp4_blk);
    p.strideB = (size_t) nb * 36;
    p.A.assign((size_t) nx * nb, {});
    if (second) p.A2.assign((size_t) nx * nb, {});
    auto fillA = [&](std::vector<mxfp4_blk> & A) {
        for (auto & b : A) {
            b.e = exact ? (uint8_t) (125 + rng() % 5) : (uint8_t) (118 + rng() % 16);
            for (auto & q : b.qs) q = (uint8_t) rng();
        }
    };
    fillA(p.A);
    if (second) fillA(p.A2);
    p.dy.assign((size_t) ny * nb, 0);
    p.qy.assign((size_t) ny * K, 0);
    p.B.assign((size_t) ny * p.strideB + 64, 0);
    const int nb4 = nb / 4;
    for (int y = 0; y < ny; ++y) {
        uint8_t * row = p.B.data() + (size_t) y * p.strideB;
        for (int b = 0; b < nb; ++b) {
            uint16_t d;
            int8_t * q = p.qy.data() + (size_t) y * K + 32 * b;
            if (exact) {
                d = f32_to_f16(std::ldexp(1.0f, -(int) (3 + rng() % 3)));
                for (int i = 0; i < 32; ++i) q[i] = (int8_t) ((int) (rng() % 31) - 15);
            } else {
                float amax = 0.f; float x[32];
                for (int i = 0; i < 32; ++i) { x[i] = ((int) (rng() % 20001) - 10000) / 1500.f; amax = std::fmax(amax, std::fabs(x[i])); }
                if (amax < 1e-6f) amax = 1e-6f;
                d = f32_to_f16(amax / 127.f);
                const float inv = 1.f / f16_to_f32(d);
                for (int i = 0; i < 32; ++i) q[i] = (int8_t) std::lrintf(x[i] * inv);
            }
            p.dy[(size_t) y * nb + b] = d;
            if (b < 4 * nb4) {   // x4 region: d[4] fp16 then 128 qs
                uint8_t * blk = row + (size_t) (b / 4) * 144;
                std::memcpy(blk + 2 * (b % 4), &d, 2);
                std::memcpy(blk + 16 + 32 * (b % 4), q, 32);
            } else {             // tail: plain block_q8_2 {d, s, qs[32]}
                uint8_t * blk = row + (size_t) b * 36;
                std::memcpy(blk, &d, 2);
                std::memcpy(blk + 4, q, 32);
            }
        }
    }
}

static void ref_dot(const problem & p, const std::vector<mxfp4_blk> & A, std::vector<double> & out, std::vector<double> & mag) {
    const int nb = p.K / 32;
    out.assign((size_t) p.nx * p.ny, 0.0); mag = out;
    for (int y = 0; y < p.ny; ++y) for (int x = 0; x < p.nx; ++x) {
        double s = 0, m = 0;
        for (int b = 0; b < nb; ++b) {
            const mxfp4_blk & blk = A[(size_t) x * nb + b];
            long dot = 0;
            for (int i = 0; i < 16; ++i) {
                dot += (long) kv[blk.qs[i] & 15] * p.qy[(size_t) y * p.K + 32 * b + i];
                dot += (long) kv[blk.qs[i] >> 4] * p.qy[(size_t) y * p.K + 32 * b + 16 + i];
            }
            const double w = std::ldexp(1.0, (int) blk.e - 128) * (double) f16_to_f32(p.dy[(size_t) y * nb + b]);
            s += w * (double) dot; m += std::fabs(w * (double) dot);
        }
        out[(size_t) y * p.nx + x] = s; mag[(size_t) y * p.nx + x] = m;
    }
}

static void run_mm(const problem & p, int z12, std::vector<float> & C) {
    setenv("GGML_CPU_IQK_MXFP4_Z1Z2", z12 ? "1" : "0", 1);
    C.assign((size_t) p.nx * p.ny + 16, -12345.f);
    const bool ok = iqk_mul_mat(p.nx, p.ny, p.K, GGML_TYPE_MXFP4, p.A.data(), (long) p.strideA,
                                GGML_TYPE_Q8_2_X4_H, p.B.data(), (long) p.strideB, C.data(), p.nx, 0, 1);
    CHECK(ok, "iqk_mul_mat declined ny=%d K=%d z12=%d", p.ny, p.K, z12);
}

static long g_ulp_max_pair = 0, g_ulp_max_ref = 0, g_nref_exact = 0, g_ncases = 0;

static void test_mxfp4() {
    const int Ks[] = {32, 64, 96, 128, 256, 512, 768, 2048};
    const int nxs[] = {70, 37};
    for (int nx : nxs) for (int K : Ks) for (int ny = 1; ny <= 8; ++ny) for (int exact = 0; exact <= 1; ++exact) {
        problem p; build(p, nx, ny, K, exact, 1000u + K * 31 + ny + nx, false);
        std::vector<float> c0, c1; run_mm(p, 0, c0); run_mm(p, 1, c1);
        const size_t n = (size_t) nx * ny;
        const int eq = std::memcmp(c0.data(), c1.data(), n * 4) == 0;
        long mu = 0; for (size_t i = 0; i < n; ++i) mu = std::max<long>(mu, (long) ulp_dist(c0[i], c1[i]));
        g_ulp_max_pair = std::max(g_ulp_max_pair, mu);
        CHECK(eq && mu == 0, "Z1Z2=1 vs 0 differ nx=%d ny=%d K=%d exact=%d max_ulp=%ld", nx, ny, K, exact, mu);
        std::vector<double> r, mag; ref_dot(p, p.A, r, mag);
        long mr = 0; bool tolok = true;
        for (size_t i = 0; i < n; ++i) {
            const float rf = (float) r[i];
            mr = std::max<long>(mr, (long) ulp_dist(c1[i], rf));
            if (std::fabs((double) c1[i] - r[i]) > 1e-4 * mag[i] + 1e-30) tolok = false;
        }
        if (exact) {
            g_nref_exact++;
            g_ulp_max_ref = std::max(g_ulp_max_ref, mr);
            CHECK(mr == 0, "scalar ref not bit-exact (exact regime) nx=%d ny=%d K=%d max_ulp=%ld", nx, ny, K, mr);
        } else {
            CHECK(tolok, "scalar ref tolerance nx=%d ny=%d K=%d", nx, ny, K);
        }
        ++g_ncases;
    }
}

// ny=1 fused up+gate (Z1 hoisted helper); limit=0 -> silu(gate)*up, compare Z1Z2 on/off bitwise.
static void test_up_gate() {
    long cases = 0;
    for (int K : {32, 96, 128, 512, 768, 2048}) for (int nx : {64, 100}) {
        problem p; build(p, nx, 1, K, false, 77u + K + nx, true);
        std::vector<float> o[2];
        for (int z = 0; z < 2; ++z) {
            setenv("GGML_CPU_IQK_MXFP4_Z1Z2", z ? "1" : "0", 1);
            o[z].assign((size_t) nx + 16, -1.f);
            const bool ok = iqk_mxfp4_zmm_up_gate_rows(nx, 1, K, 1, p.A.data(), p.A2.data(), (long) p.strideA, p.B.data(),
                    (long) p.strideB, o[z].data(), (long) nx * 4, 0, nullptr, 0.f, 0, nx);
            CHECK(ok, "up_gate declined K=%d nx=%d", K, nx);
        }
        CHECK(std::memcmp(o[0].data(), o[1].data(), (size_t) nx * 4) == 0, "up_gate Z1Z2 differs K=%d nx=%d", K, nx);
        ++cases;
    }
    std::printf("[up_gate] cases=%ld\n", cases);
}

// ---------------------------------------------------------------- FITQ 2.0
static long g_fq_cases = 0;
static void test_fitq2() {
    if (!fitq2_avx512_compiled()) { std::printf("[fitq2] AVX512 VNNI/VBMI not compiled -> SKIP\n"); return; }
    struct S { int N, K; };
    const S shapes[] = {{16, 128}, {48, 256}, {32, 512}, {64, 2048}, {80, 2560}, {48, 4096}, {176, 2048}, {32, 4096}, {160, 2560}};
    for (const char * name : {"fq3", "fq2", "fq4"}) {
        const fitq2_code * c = fitq2_code_by_name(name);
        CHECK(c && fitq2_avx512_supported(c), "code %s unsupported", name);
        if (!c) continue;
        for (const S & s : shapes) for (int seed = 1; seed <= 2; ++seed) {
            const int N = s.N, K = s.K, nBlk = K / FITQ2_A8_BLOCK;
            const size_t ntile = (size_t) (N / 16) * (K / 16);
            std::vector<uint32_t> w(ntile * c->W);
            for (size_t t = 0; t < ntile; ++t) fitq2_random_ring(c, 256, 0x9E3779B97F4A7C15ull * (t + 1) + seed * 7919, w.data() + t * c->W);
            std::mt19937 rng(seed * 1234567u + K + N);
            std::vector<float> x(K), srow(N);
            for (auto & v : x) v = ((int) (rng() % 20001) - 10000) / 3000.f;
            x[5] = 40.f;
            for (auto & v : srow) v = 0.5f + (rng() % 1000) / 1000.f;
            std::vector<int8_t> a(K); std::vector<float> sc(nBlk); std::vector<int32_t> sa(nBlk);
            fitq2_quantize_a8_ref(x.data(), K, a.data(), sc.data(), sa.data());
            const float unit = fitq2_u32_to_f32(c->unit_u32);
            std::vector<float> yr(N), y4(N, -1.f), y2(N, -2.f), y2s(N, -3.f);
            fitq2_gemv_ref(c, w.data(), N, K, a.data(), sc.data(), sa.data(), srow.data(), unit, yr.data());
            CHECK(fitq2_gemv_avx512(c, w.data(), N, K, a.data(), sc.data(), sa.data(), srow.data(), unit, y4.data()) == 0, "nb4 rc");
            const float corr = fitq2_centre_corr(sc.data(), sa.data(), nBlk);
            CHECK(fitq2_gemv_avx512_nb2_range(c, w.data(), N, K, a.data(), sc.data(), corr, srow.data(), unit, y2.data(), 0, N / 16) == 0, "nb2 rc");
            // split range with an odd boundary (exercises tail1)
            const int mid = (N / 16 > 2) ? 1 : 0;
            CHECK(fitq2_gemv_avx512_nb2_range(c, w.data(), N, K, a.data(), sc.data(), corr, srow.data(), unit, y2s.data(), 0, mid) == 0, "nb2 lo");
            CHECK(fitq2_gemv_avx512_nb2_range(c, w.data(), N, K, a.data(), sc.data(), corr, srow.data(), unit, y2s.data(), mid, N / 16) == 0, "nb2 hi");
            CHECK(std::memcmp(yr.data(), y4.data(), 4 * (size_t) N) == 0, "%s N=%d K=%d NB4 != scalar ref", name, N, K);
            CHECK(std::memcmp(yr.data(), y2.data(), 4 * (size_t) N) == 0, "%s N=%d K=%d NB2 != scalar ref", name, N, K);
            CHECK(std::memcmp(y4.data(), y2.data(), 4 * (size_t) N) == 0, "%s N=%d K=%d NB2 != NB4", name, N, K);
            CHECK(std::memcmp(y2.data(), y2s.data(), 4 * (size_t) N) == 0, "%s N=%d K=%d NB2 split != full", name, N, K);
            if (std::strcmp(name, "fq3") == 0) {
                std::vector<int32_t> ar((size_t) N * nBlk), a4(ar.size(), 0x55), a2(ar.size(), 0x66);
                fitq2_gemv_acc_ref(c, w.data(), N, K, a.data(), ar.data());
                CHECK(fitq2_fq3_acc_nb4(w.data(), N, K, a.data(), a4.data()) == 0, "acc4 rc");
                CHECK(fitq2_fq3_acc_nb2(w.data(), N, K, a.data(), a2.data()) == 0, "acc2 rc");
                CHECK(std::memcmp(ar.data(), a4.data(), 4 * ar.size()) == 0, "fq3 N=%d K=%d int acc NB4 != ref", N, K);
                CHECK(std::memcmp(ar.data(), a2.data(), 4 * ar.size()) == 0, "fq3 N=%d K=%d int acc NB2 != ref", N, K);
            }
            ++g_fq_cases;
        }
    }
}

int main() {
    unsetenv("GGML_IQK");
    ggml_cpu_init();
    test_mxfp4();
    test_up_gate();
    test_fitq2();
    std::printf("[mxfp4] cases=%ld exact_regime_cases=%ld max_ulp(Z1Z2 vs base)=%ld max_ulp(vs scalar, exact regime)=%ld\n",
                g_ncases, g_nref_exact, g_ulp_max_pair, g_ulp_max_ref);
    std::printf("[fitq2] cases=%ld\n", g_fq_cases);
    std::printf("checks=%d failures=%d\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
