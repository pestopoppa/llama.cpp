// V141-MOE-EXPERT-GROUPING-CLEANROOM-1 (HIP half): deterministic CPU test of ggml/src/ggml-cuda/moe-expert-group.cuh.
// Clean-room: authored from first principles against the MIT llama.cpp MUL_MAT_ID contract; no external reuse.
#include "moe-expert-group.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace meg = ggml_moe_expert_group;

static int g_fail = 0;
#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++g_fail; } } while (0)

struct lcg {
    uint64_t s;
    explicit lcg(uint64_t seed) : s(seed * 6364136223846793005ULL + 1442695040888963407ULL) {}
    uint32_t next() { s = s * 6364136223846793005ULL + 1442695040888963407ULL; return uint32_t(s >> 33); }
    float    unif() { return float(next() % 2001) / 1000.0f - 1.0f; }
};

// duplicate-free top-k ids per row drawn from a pool of `pool` experts (pool <= n_experts); p_unset -> -1 slots
static std::vector<int32_t> make_ids(lcg & rng, int64_t B, int64_t k, int64_t n_experts, int64_t pool, int unset_pct) {
    std::vector<int32_t> ids(size_t(B*k), -1);
    for (int64_t r = 0; r < B; ++r) {
        for (int64_t j = 0; j < k; ++j) {
            if (int(rng.next() % 100) < unset_pct) { continue; }
            for (;;) {
                const int32_t e = int32_t(rng.next() % pool) * int32_t(n_experts / pool);
                bool dup = false;
                for (int64_t q = 0; q < j; ++q) { dup = dup || ids[r*k + q] == e; }
                if (!dup) { ids[r*k + j] = e; break; }
            }
        }
    }
    return ids;
}

struct problem {
    int64_t B, k, E, K, N, ne11;   // rows, n_used, experts, in-dim, out-dim, src1 rows per token
    std::vector<float> W[2];       // [class][E][N][K]  (class 1 = MOE-TOPR low-precision copy)
    std::vector<float> x;          // [B][ne11][K]
    std::vector<int32_t> ids, cls; // [B][k]
};

static float dotp(const float * a, const float * b, int64_t K) {
    float s = 0.0f;
    for (int64_t i = 0; i < K; ++i) { s += a[i]*b[i]; }
    return s;
}

// ungrouped reference: out[(r*k + j)*N + n]
static void ref_mmid(const problem & P, std::vector<float> & out) {
    out.assign(size_t(P.B*P.k*P.N), 0.0f);
    for (int64_t r = 0; r < P.B; ++r) for (int64_t j = 0; j < P.k; ++j) {
        const int32_t e = P.ids[r*P.k + j];
        if (e < 0) { continue; }
        const float * w  = P.W[P.cls.empty() ? 0 : P.cls[r*P.k + j]].data() + size_t(e)*P.N*P.K;
        const float * xr = P.x.data() + (r*P.ne11 + j % P.ne11)*P.K;
        for (int64_t n = 0; n < P.N; ++n) { out[(r*P.k + j)*P.N + n] = dotp(w + n*P.K, xr, P.K); }
    }
}

// grouped: gather -> per-bucket matmul -> scatter (mirrors the HIP host dispatch); scratch buffers reused by caller
static void grouped_mmid(const problem & P, meg::plan & p, std::vector<int32_t> & maps,
                         std::vector<float> & xg, std::vector<float> & yg, std::vector<float> & out) {
    meg::device_maps(p, P.ne11, maps);
    const int64_t R = p.R;
    xg.resize(size_t(R*P.K));
    yg.resize(size_t((R + 1)*P.N));
    for (int64_t g = 0; g < R; ++g) { std::memcpy(&xg[g*P.K], &P.x[maps[g]*P.K], P.K*sizeof(float)); }
    std::fill(yg.begin() + R*P.N, yg.end(), 0.0f); // zero row for -1 slots
    for (int64_t u = 0; u < p.U; ++u) {
        const float * w = P.W[p.expert_class[u]].data() + size_t(p.expert_ids[u])*P.N*P.K;
        for (int32_t g = p.expert_offsets[u]; g < p.expert_offsets[u + 1]; ++g) {
            for (int64_t n = 0; n < P.N; ++n) { yg[g*P.N + n] = dotp(w + n*P.K, &xg[g*P.K], P.K); }
        }
    }
    out.resize(size_t(P.B*P.k*P.N));
    for (int64_t s = 0; s < P.B*P.k; ++s) { std::memcpy(&out[s*P.N], &yg[maps[R + s]*P.N], P.N*sizeof(float)); }
}

static problem make_problem(uint64_t seed, int64_t B, int64_t k, int64_t E, int64_t pool, int unset_pct, int64_t ne11, bool topr) {
    lcg rng(seed);
    problem P{B, k, E, 32, 24, ne11, {}, {}, {}, {}};
    for (auto & w : P.W) { w.resize(size_t(E*P.N*P.K)); for (float & v : w) { v = rng.unif(); } }
    P.x.resize(size_t(B*ne11*P.K)); for (float & v : P.x) { v = rng.unif(); }
    P.ids = make_ids(rng, B, k, E, pool, unset_pct);
    if (topr) { // top-r ranks high (class 0), the rest low (class 1): router rank order defines the class
        P.cls.resize(P.ids.size());
        for (int64_t r = 0; r < B; ++r) for (int64_t j = 0; j < k; ++j) { P.cls[r*k + j] = j < 2 ? 0 : 1; }
    }
    return P;
}

static bool build_for(const problem & P, meg::plan & p) {
    return meg::build(p, P.ids.data(), P.B, P.k, P.k, P.E, P.cls.empty() ? nullptr : P.cls.data(), P.cls.empty() ? 1 : 2);
}

// greedy parity: router-weighted reduction in rank order, then argmax
static int64_t argmax_reduced(const problem & P, const std::vector<float> & out, int64_t r) {
    std::vector<float> acc(size_t(P.N), 0.0f);
    for (int64_t j = 0; j < P.k; ++j) {
        const float wgt = 1.0f / float(j + 1);
        for (int64_t n = 0; n < P.N; ++n) { acc[n] += wgt*out[(r*P.k + j)*P.N + n]; }
    }
    int64_t best = 0;
    for (int64_t n = 1; n < P.N; ++n) { if (acc[n] > acc[best]) { best = n; } }
    return best;
}

static void test_eligibility() {
    for (int64_t B : {1, 2, 3, 4, 8, 16, 17}) {
        meg::shape s{B, 4, 64, true, true};
        CHECK(meg::eligible(s) == (B >= 3 && B <= 16));
    }
    CHECK(!meg::eligible({8, 0, 64, true, true}));
    CHECK(!meg::eligible({8, 4, 0, true, true}));
    CHECK(!meg::eligible({8, 4, 64, false, true}));
    CHECK(!meg::eligible({8, 4, 64, true, false}));
    CHECK(!meg::parse_lever(nullptr) && !meg::parse_lever("0") && !meg::parse_lever("") && !meg::parse_lever("2") && meg::parse_lever("1"));
    // V141-TPOOL-NSEQ-GUARD mirror: unchanged predicate
    CHECK(!meg::needs_batch_threads(8, 8) && meg::needs_batch_threads(9, 8) && !meg::needs_batch_threads(1, 1));
}

static void test_zero_overlap_and_invalid() {
    meg::plan p;
    // B=4, k=2, all 8 routes on distinct experts -> R == U -> fallback
    const std::vector<int32_t> ids = {0, 1, 2, 3, 4, 5, 6, 7};
    CHECK(meg::build(p, ids.data(), 4, 2, 2, 8));
    CHECK(p.R == 8 && p.U == 8 && !p.worthwhile());
    // all -1 -> R = U = 0 -> fallback
    const std::vector<int32_t> none(12, -1);
    CHECK(meg::build(p, none.data(), 3, 4, 4, 8) && p.R == 0 && p.U == 0 && !p.worthwhile());
    // out of range id -> build fails, plan cleared
    const std::vector<int32_t> bad = {0, 1, 9, 0, 1, 2};
    CHECK(!meg::build(p, bad.data(), 3, 2, 2, 8) && p.R == 0 && p.row_rank_to_grouped.empty());
    // strided ids (ids_stride > n_used)
    const std::vector<int32_t> strided = {3, 1, 99, 3, 2, 99, 1, 3, 99};
    CHECK(meg::build(p, strided.data(), 3, 2, 3, 4) && p.R == 6 && p.U == 3 && meg::verify(p, strided.data(), 3));
}

static void test_bijection_and_parity() {
    struct cfg { int64_t E, pool; int unset; int64_t ne11; bool topr; const char * name; };
    const cfg cfgs[] = {
        {64,  4,  0, 1, false, "dense-overlap"},
        {64, 16,  0, 1, false, "partial-overlap"},
        {64, 16, 20, 1, false, "unset-routes"},
        {64, 64,  0, 4, false, "duplicate-free-ne11=k"},
        {64,  8, 10, 1, true,  "moe-topr-classes"},
    };
    meg::plan p;
    std::vector<int32_t> maps;
    std::vector<float> xg, yg, out_g, out_r;
    for (const cfg & c : cfgs) {
        for (int64_t B : {1, 2, 3, 4, 8, 16}) {
            const problem P = make_problem(1000 + uint64_t(B)*7 + c.pool, B, 4, c.E, c.pool, c.unset, c.ne11, c.topr);
            CHECK(build_for(P, p));
            CHECK(meg::verify(p, P.ids.data(), P.k));
            const bool group = meg::eligible({B, P.k, P.E, true, true}) && p.worthwhile();
            if (B < 3) { CHECK(!group); }
            // precision classes are never merged inside a bucket and bucket keys are unique & ordered
            for (int64_t u = 0; u < p.U; ++u) {
                for (int32_t g = p.expert_offsets[u]; g < p.expert_offsets[u + 1]; ++g) {
                    const int64_t s = p.grouped_to_row[g]*P.k + p.grouped_to_rank[g];
                    CHECK((P.cls.empty() ? 0 : P.cls[s]) == p.expert_class[u]);
                }
                if (u > 0) {
                    CHECK(p.expert_class[u - 1] < p.expert_class[u] ||
                          (p.expert_class[u - 1] == p.expert_class[u] && p.expert_ids[u - 1] < p.expert_ids[u]));
                }
            }
            ref_mmid(P, out_r);
            grouped_mmid(P, p, maps, xg, yg, out_g);
            double maxd = 0.0;
            for (size_t i = 0; i < out_r.size(); ++i) { maxd = std::fmax(maxd, std::fabs(double(out_r[i]) - out_g[i])); }
            CHECK(maxd <= 1e-6);
            for (int64_t s = 0; s < B*P.k; ++s) {
                if (P.ids[s] < 0) { for (int64_t n = 0; n < P.N; ++n) { CHECK(out_g[s*P.N + n] == 0.0f); } }
            }
            for (int64_t r = 0; r < B; ++r) { CHECK(argmax_reduced(P, out_r, r) == argmax_reduced(P, out_g, r)); }
            std::printf("  %-22s B=%2lld R=%3lld U=%3lld reuse=%.2f group=%d maxdiff=%.3g\n", c.name, (long long) B,
                        (long long) p.R, (long long) p.U, p.reuse_ratio(), int(group), maxd);
        }
    }
}

static void test_contraction_lifetime() {
    meg::plan reused;
    std::vector<int32_t> maps_reused;
    std::vector<float> xg, yg, out_reused;
    for (int64_t B : {16, 5, 3, 16, 3}) {
        const problem P = make_problem(77 + uint64_t(B), B, 4, 32, 6, 10, 1, false);
        CHECK(build_for(P, reused));
        meg::plan fresh;
        CHECK(build_for(P, fresh));
        CHECK(reused.R == fresh.R && reused.U == fresh.U);
        CHECK(reused.expert_ids == fresh.expert_ids && reused.expert_offsets == fresh.expert_offsets);
        CHECK(reused.grouped_to_row == fresh.grouped_to_row && reused.grouped_to_rank == fresh.grouped_to_rank);
        CHECK(reused.row_rank_to_grouped == fresh.row_rank_to_grouped);
        CHECK(int64_t(reused.row_rank_to_grouped.size()) == B*P.k); // no stale tail from a larger batch
        grouped_mmid(P, reused, maps_reused, xg, yg, out_reused);
        std::vector<int32_t> maps_f; std::vector<float> xf, yf, out_f;
        grouped_mmid(P, fresh, maps_f, xf, yf, out_f);
        CHECK(maps_reused == maps_f);
        CHECK(out_reused.size() == out_f.size() && std::memcmp(out_reused.data(), out_f.data(), out_f.size()*sizeof(float)) == 0);
    }
}

int main() {
    test_eligibility();
    test_zero_overlap_and_invalid();
    test_bijection_and_parity();
    test_contraction_lifetime();
    if (g_fail) {
        std::fprintf(stderr, "test-v141-moe-expert-grouping-hip: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("test-v141-moe-expert-grouping-hip: OK\n");
    return 0;
}
