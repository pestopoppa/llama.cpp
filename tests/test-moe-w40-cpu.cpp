// CPU check of the Wave 40 Q4_K MoE kernels (GGML_HIP_Q4_MOE_W40): runs q4w40_gu / q4w40_dn wave by wave with the lane math of
// q4k-moe-w40.cuh, emulated ballot and DPP steps, and compares with dequantize_row_*. No GPU needed. Standalone build:
//   c++ -std=c++17 -O2 -fopenmp -Iggml/include -Iggml/src tests/test-moe-w40-cpu.cpp -L<build>/bin -lggml-base -lggml-cpu
#define Q4W40_CPU_EMULATE
#include "ggml-cuda/q4k-moe-w40.cuh"
#include "ggml-cuda/q8m1-gemv-plan.h"
#include "ggml-quants.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <vector>

static constexpr int E = 2048, F = 512, NEXP = 12;
static std::mt19937 rng(40);
static double max_rel = 0;
static size_t checks = 0;

#define REQUIRE(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); exit(1); } } while (0)

typedef std::array<float, 64> wave;

// DPP controls used by the kernels. Invalid source lanes read 0 (bound_ctrl).
static wave dpp(const wave & v, int ctrl) {
    wave r;
    for (int i = 0; i < 64; ++i) {
        int s = -1;
        switch (ctrl) {
            case 0xB1:  s = i ^ 1;  break;                          // quad_perm [1,0,3,2]
            case 0x4E:  s = i ^ 2;  break;                          // quad_perm [2,3,0,1]
            case 0x141: s = i ^ 7;  break;                          // row_half_mirror
            case 0x140: s = i ^ 15; break;                          // row_mirror
            case 0x142: s = i >= 16 ? (i & ~15) - 1 : -1; break;    // row_bcast:15
            case 0x143: s = i >= 32 ? 31 : -1; break;               // row_bcast:31
        }
        r[i] = s < 0 ? 0.0f : v[s];
    }
    return r;
}
static wave reduce(wave v, int n) {
    std::vector<int> steps = { 0xB1, 0x4E, 0x141, 0x140 };
    if (n >= 32) { steps.push_back(0x142); }
    if (n >= 64) { steps.push_back(0x143); }
    for (int c : steps) {
        const wave o = dpp(v, c);
        for (int i = 0; i < 64; ++i) { v[i] += o[i]; }
    }
    return v;
}

static uint16_t half(float x) { _Float16 f = (_Float16) x; uint16_t h; memcpy(&h, &f, 2); return h; }

// Activations, with the edge cases: all zero, all +127, all -127, random.
static std::vector<q4w40_q8> activations(int nvec, int nblk) {
    std::vector<q4w40_q8> y((size_t) nvec * nblk);
    for (auto & b : y) {
        const int kind = rng() % 16;
        int8_t q[32];
        int sum = 0;
        for (auto & v : q) { v = kind == 0 ? 0 : kind == 1 ? 127 : kind == 2 ? -127 : (int) (rng() % 255) - 127; sum += v; }
        memcpy(b.qs, q, 32);
        b.ds = half(kind == 0 ? 0.0f : 0.001f * (1 + rng() % 50)) | ((uint32_t) (uint16_t) (int16_t) sum << 16);
    }
    return y;
}

static std::vector<block_q4_K> q4_weights(int K, int N) {
    std::vector<block_q4_K> w((size_t) NEXP * N * K / 256);
    for (auto & b : w) {
        uint32_t r[sizeof(b) / 4];
        for (auto & v : r) { v = rng(); }
        memcpy((void *) &b, r, sizeof(b));
        b.d    = half(1e-5f * (1 + rng() % 100));
        b.dmin = half(1e-4f * (1 + rng() % 100));
    }
    return w;
}
static std::vector<block_q8_0> q8_weights(int K, int N) {
    std::vector<block_q8_0> w((size_t) N * K / 32);
    for (auto & b : w) {
        b.d = half(1e-4f * (1 + rng() % 50));
        for (auto & q : b.qs) { q = (int) (rng() % 255) - 127; }
    }
    return w;
}

// ref: value and the sum of |terms|, the scale of the rounding error
struct refv { double v, a; };
static refv ref_dot(const std::vector<float> & w, const q4w40_q8 * y) {
    refv r = { 0, 0 };
    for (size_t i = 0; i < w.size(); ++i) {
        const double t = (double) w[i] * q4w40_h2f(y[i / 32].ds) * ((const int8_t *) y[i / 32].qs)[i % 32];
        r.v += t;
        r.a += std::abs(t);
    }
    return r;
}
static refv ref_q4(const block_q4_K * w, int K, const q4w40_q8 * y) {
    std::vector<float> x(K);
    dequantize_row_q4_K(w, x.data(), K);
    return ref_dot(x, y);
}
static refv ref_q8(const block_q8_0 * w, int K, const q4w40_q8 * y) {
    std::vector<float> x(K);
    dequantize_row_q8_0(w, x.data(), K);
    return ref_dot(x, y);
}
static void check(double got, double want, double scale) {
    const double rel = std::abs(got - want) / std::max(scale, 1e-12);
    max_rel = std::max(max_rel, rel);
    ++checks;
    REQUIRE(std::isfinite(got) && rel < 1e-5, "got %.9g want %.9g rel %.3g", got, want, rel);
}
static double silu(double g) { return g / (1.0 + std::exp(-g)); }

// q4w40_claim
static uint64_t claim(const std::vector<int32_t> & ids, int ld, int T, int first, int & e) {
    int32_t id[64];
    for (int L = 0; L < 64; ++L) { id[L] = (L >> 3) < T ? ids[(L >> 3) * ld + (L & 7)] : -1; }
    e = id[first];
    if ((unsigned) e >= (unsigned) NEXP) { return 0; }
    uint64_t m = 0;
    for (int L = 0; L < 64; ++L) { m |= (uint64_t) (id[L] == e) << L; }
    return __builtin_ctzll(m) == first ? m : 0;
}

// q8m1_dot_row for a whole wave. at(L): address of the 16-B load of lane L, blk(L): its activation block.
static void q8_dot_row(const std::function<const char *(int)> & at, const std::function<const q4w40_q8 *(int)> & blk, wave & acc) {
    q4w40_i4 w[64];
    uint32_t b4[64];
    for (int L = 0; L < 64; ++L) {
        w[L]  = q4w40_load4(at(L));
        b4[L] = 0;
        if ((L & 3) == 1) { memcpy(&b4[L], at(L) + 16, 4); }
    }
    for (int L = 0; L < 64; ++L) {
        const int q = L & 3, Q = L & ~3;
        const uint32_t tail = q == 0 ? (uint32_t) w[Q + 1][0] : b4[L];
        const uint32_t dw   = (q & 2) ? b4[Q + 1] >> 16 : (uint32_t) w[Q][0] & 0xffff;
        const int      sh   = (q & 2) ? 0 : 16;
        const q4w40_q8 * b  = blk(L);
        const q4w40_i4 a    = q4w40_load4(b->qs + 4 * (L & 1));
        int s = 0;
        for (int i = 0; i < 4; ++i) {
            const uint64_t t = ((uint64_t) (i < 3 ? (uint32_t) w[L][i + 1] : tail) << 32) | (uint32_t) w[L][i];
            s = q4w40_sdot4((int32_t) (t >> sh), a[i], s);
        }
        acc[L] += (float) s * (q4w40_h2f(dw) * q4w40_h2f(b->ds));
    }
}

struct out_t {
    std::vector<float> v;
    std::vector<int>   n;  // writes
    out_t(size_t s) : v(s, NAN), n(s, 0) {}
    void store(size_t i, float x) { v.at(i) = x; n.at(i)++; }
};

static std::vector<block_q4_K> wu, wg, wd;
static std::vector<block_q8_0> su, sg, sd;

static void run_gu(const std::vector<int32_t> & ids, int ld, int T, bool shexp) {
    const auto y = activations(T, E / 32);
    out_t dst((size_t) T * 8 * F), sdst((size_t) T * F);
    const std::vector<int> rows = { 0, 1, (int) (rng() % F), F - 1 };
    for (int row : rows) for (int z = 0; z < T; ++z) for (int s = 0; s < (shexp ? 9 : 8); ++s) {
        if (s == 8) {
            if (z != 0) { continue; }
            for (int t = 0; t < T; ++t) {
                wave acc[2] = {};
                for (int k = 0; k < 2; ++k) for (int r = 0; r < 2; ++r) {
                    const char * base = (const char *) (r ? sg : su).data() + (size_t) row * 2176;
                    q8_dot_row([&](int L) { return base + k * 1088 + q8m1_lane_x4_off(L); },
                               [&](int L) { return &y.at(t * (E / 32) + 32 * k + (L >> 1)); }, acc[r]);
                }
                const float u = reduce(acc[0], 64)[63], g = reduce(acc[1], 64)[63];
                sdst.store((size_t) t * F + row, u * (g / (1.0f + std::exp(-g))));
            }
            continue;
        }
        int e;
        uint64_t m = claim(ids, ld, T, z * 8 + s, e);
        for (; m; m &= m - 1) {
            const int en = __builtin_ctzll(m);
            wave a[2];
            for (int L = 0; L < 64; ++L) {
                const q4w40_lane l(L);
                const size_t off = (size_t) e * (F * 1152) + (size_t) row * 1152 + l.sb * 144;
                const q4w40_act act = q4w40_load_act(y.data() + q4w40_vec_gu(en) * (E / 32), l);
                for (int r = 0; r < 2; ++r) {
                    const char * p = (const char *) (r ? wg : wu).data() + off;
                    a[r][L] = q4w40_dot(q4w40_decode(q4w40_load4(p), q4w40_load4(p + 16 + 16 * l.c), l), act);
                }
            }
            const float u = reduce(a[0], 64)[63], g = reduce(a[1], 64)[63];
            dst.store((size_t) (en >> 3) * 8 * F + (en & 7) * F + row, u * (g / (1.0f + std::exp(-g))));
        }
    }
    auto glu_check = [&](float got, refv u, refv g) { check(got, u.v * silu(g.v), (u.a + 1) * (g.a + 1)); };
    for (int row : rows) {
        const int dup = (int) std::count(rows.begin(), rows.end(), row);
        for (int t = 0; t < T; ++t) {
            const q4w40_q8 * yt = y.data() + t * (E / 32);
            for (int s = 0; s < 8; ++s) {
                const int e = ids[t * ld + s];
                const size_t i = (size_t) t * 8 * F + s * F + row;
                if ((unsigned) e >= (unsigned) NEXP) { REQUIRE(dst.n[i] == 0, "invalid id was written"); continue; }
                REQUIRE(dst.n[i] == dup, "t=%d s=%d row=%d writes=%d", t, s, row, dst.n[i]);
                const size_t b = ((size_t) e * F + row) * (E / 256);
                glu_check(dst.v[i], ref_q4(&wu[b], E, yt), ref_q4(&wg[b], E, yt));
            }
            if (shexp) {
                REQUIRE(sdst.n[(size_t) t * F + row] == dup, "shexp t=%d row=%d", t, row);
                const size_t b = (size_t) row * (E / 32);
                glu_check(sdst.v[(size_t) t * F + row], ref_q8(&su[b], E, yt), ref_q8(&sg[b], E, yt));
            }
        }
    }
}

static void run_dn(const std::vector<int32_t> & ids, int ld, int T, bool shexp) {
    const auto y = activations(T * 9, F / 32);  // 8 T routed vectors, then T shared
    out_t dst((size_t) T * 8 * E), sdst((size_t) T * E);
    const int groups[3] = { 0, 1 + (int) (rng() % (E / 8 - 2)), E / 8 - 1 };
    for (int bx : groups) for (int z = 0; z < T; ++z) for (int s = 0; s < (shexp ? 9 : 8); ++s) {
        if (s == 8) {
            if (z != 0) { continue; }
            for (int t = 0; t < T; ++t) for (int r = 0; r < 4; ++r) {
                wave acc = {};
                const char * base = (const char *) sd.data() + (size_t) bx * 8 * 544;
                q8_dot_row([&](int L) { return base + r * 544 + (L >> 5) * 4 * 544 + q8m1_lane_x4_off(L & 31); },
                           [&](int L) { return &y.at(q4w40_vec_dn_shexp(T, t) * (F / 32) + ((L & 31) >> 1)); }, acc);
                acc = reduce(acc, 32);
                for (int L : { 31, 63 }) { sdst.store((size_t) t * E + bx * 8 + (L >> 5) * 4 + r, acc[L]); }
            }
            continue;
        }
        int e;
        uint64_t m = claim(ids, ld, T, z * 8 + s, e);
        for (; m; m &= m - 1) {
            const int en = __builtin_ctzll(m);
            for (int r = 0; r < 2; ++r) {
                wave a;
                for (int L = 0; L < 64; ++L) {
                    const q4w40_lane l(L & 15);
                    const char * p = (const char *) wd.data() + (size_t) e * (E * 288) + (bx * 8 + (L >> 4)) * 288 + l.sb * 144 + r * 4 * 288;
                    a[L] = q4w40_dot(q4w40_decode(q4w40_load4(p), q4w40_load4(p + 16 + 16 * l.c), l),
                                     q4w40_load_act(y.data() + q4w40_vec_dn(en) * (F / 32), l));
                }
                a = reduce(a, 16);
                for (int L = 0; L < 64; L += 16) {
                    dst.store((size_t) (en >> 3) * 8 * E + (en & 7) * E + bx * 8 + (L >> 4) + 4 * r, a[L]);
                }
            }
        }
    }
    for (int bx : groups) for (int row = bx * 8; row < bx * 8 + 8; ++row) for (int t = 0; t < T; ++t) {
        for (int s = 0; s < 8; ++s) {
            const int e = ids[t * ld + s];
            const size_t i = (size_t) t * 8 * E + s * E + row;
            if ((unsigned) e >= (unsigned) NEXP) { REQUIRE(dst.n[i] == 0, "invalid id was written"); continue; }
            REQUIRE(dst.n[i] == 1, "down t=%d s=%d row=%d writes=%d", t, s, row, dst.n[i]);
            const refv w = ref_q4(&wd[((size_t) e * E + row) * 2], F, y.data() + (t * 8 + s) * (F / 32));
            check(dst.v[i], w.v, w.a + 1);
        }
        if (shexp) {
            REQUIRE(sdst.n[(size_t) t * E + row] == 1, "down shexp t=%d row=%d", t, row);
            const refv w = ref_q8(&sd[(size_t) row * 16], F, y.data() + (8 * T + t) * (F / 32));
            check(sdst.v[(size_t) t * E + row], w.v, w.a + 1);
        }
    }
}

int main() {
    ggml_quantize_init(GGML_TYPE_Q4_K);
    wu = q4_weights(E, F); wg = q4_weights(E, F); wd = q4_weights(F, E);
    su = q8_weights(E, F); sg = q8_weights(E, F); sd = q8_weights(F, E);
    const char * names[] = { "random distinct", "all tokens share 8 experts", "one expert in every slot", "duplicates in a row",
                             "expert 5 shared by tokens 0..T-1 at moving slots", "out-of-range ids" };
    for (int route = 0; route < 6; ++route) {
        for (int T = 2; T <= 8; ++T) for (int ld : { 8, 256 }) {  // ids may be a view of the argsort
            std::vector<int32_t> ids((size_t) T * ld, 3);          // 3: a valid id in the gap must not be matched
            for (int t = 0; t < T; ++t) {
                std::vector<int> p(NEXP);
                for (int i = 0; i < NEXP; ++i) { p[i] = i; }
                std::shuffle(p.begin(), p.end(), rng);
                for (int s = 0; s < 8; ++s) {
                    int e = p[s];
                    if (route == 1) { e = (s + t) % 8; }
                    if (route == 2) { e = NEXP - 1; }
                    if (route == 3) { e = p[s / 3]; }
                    if (route == 4) { std::replace(p.begin(), p.end(), 5, 0); e = s == t ? 5 : p[s]; }
                    if (route == 5 && (s + t) % 3 == 0) { e = s & 1 ? -1 : NEXP; }
                    ids[t * ld + s] = e;
                }
            }
            for (bool shexp : { false, true }) { run_gu(ids, ld, T, shexp); run_dn(ids, ld, T, shexp); }
        }
        printf("ok  %s\n", names[route]);
    }
    printf("PASS %zu values, max error / sum|terms| = %.3g\n", checks, max_rel);
}
