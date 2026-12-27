// Pure-CPU test for flashhead-gather.h: synthetic SIMD/scalar parity, tie-breaking, permutation validation,
// and real on-disk Qwen4 / DS41F-1214 / Q38FN centroid bundles (skipped per-bundle when absent).
#include "flashhead-gather.h"
#include <cmath>
#include <cstdio>
#include <random>

using namespace flashhead;
static int fails = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #x); ++fails; } } while (0)

static void parity(const FlashHeadIndex & idx, const std::vector<float> & lm, const std::vector<float> & h, int64_t p) {
    std::vector<float> a(idx.n_clusters), b(idx.n_clusters);
    stage1_scores(idx, h.data(), a.data(), true);
    stage1_scores(idx, h.data(), b.data(), false);
    for (int64_t c = 0; c < idx.n_clusters; ++c) {
        const float tol = 1e-3f * (1.f + std::fabs(b[c]));
        CHECK(std::fabs(a[c] - b[c]) <= tol);
    }
    std::vector<int32_t> ids(p);
    const int64_t n = stage1_topk_from_scores(idx, b.data(), p, ids.data(), nullptr);
    CHECK(n == std::min<int64_t>(p, idx.n_clusters));
    for (int64_t i = 1; i < n; ++i) CHECK(b[ids[i-1]] > b[ids[i]] || (b[ids[i-1]] == b[ids[i]] && ids[i-1] < ids[i]));
    if (lm.empty()) return;
    std::vector<int32_t> ta(n * idx.cluster_size), tb(n * idx.cluster_size);
    std::vector<float> la(ta.size()), lb(ta.size());
    stage2_gather_argmax(idx, lm.data(), h.data(), ids.data(), n, ta.data(), la.data(), true);
    stage2_gather_argmax(idx, lm.data(), h.data(), ids.data(), n, tb.data(), lb.data(), false);
    CHECK(ta == tb);
    for (size_t k = 0; k < la.size(); ++k) CHECK(std::fabs(la[k] - lb[k]) <= 1e-3f * (1.f + std::fabs(lb[k])));
}

int main() {
    CHECK(!gather_enabled() || std::getenv("GGML_FLASHHEAD_GATHER"));
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd;
    // synthetic, odd dim to exercise tails
    {
        const int64_t nc = 50, cs = 8, dim = 203;
        std::vector<int8_t> cen(nc * dim); std::vector<float> sc(nc), lm(nc * cs * dim), h(dim);
        std::vector<int32_t> ci(nc * cs);
        for (auto & v : cen) v = (int8_t)(rng() % 255 - 127);
        for (auto & v : sc) v = 0.01f + (rng() % 100) * 1e-4f;
        for (auto & v : lm) v = nd(rng);
        for (auto & v : h) v = nd(rng);
        for (int64_t i = 0; i < nc * cs; ++i) ci[i] = (int32_t) i;
        std::shuffle(ci.begin(), ci.end(), rng);
        FlashHeadIndex idx(nc, cs, dim, cen.data(), sc.data(), ci.data());
        CHECK(validate_permutation(idx));
        parity(idx, lm, h, 7);
        parity(idx, lm, h, 1000); // p > n_clusters clamps
        // bad permutations
        ci[3] = ci[4]; CHECK(!validate_permutation(idx));
        ci[3] = -1;    CHECK(!validate_permutation(idx));
        ci[3] = (int32_t)(nc * cs); CHECK(!validate_permutation(idx));
    }
    // tie-breaking: identical centroids / identical rows
    {
        const int64_t nc = 4, cs = 2, dim = 16;
        std::vector<int8_t> cen(nc * dim, 3); std::vector<float> sc(nc, 1.f), lm(nc * cs * dim, 1.f), h(dim, 1.f);
        std::vector<int32_t> ci = {7, 5, 3, 1, 6, 4, 2, 0};
        FlashHeadIndex idx(nc, cs, dim, cen.data(), sc.data(), ci.data());
        int32_t ids[2]; stage1_topk(idx, h.data(), 2, ids, nullptr);
        CHECK(ids[0] == 0 && ids[1] == 1);
        auto r = stage2_gather_argmax(idx, lm.data(), h.data(), ids, 2);
        CHECK(r.first == 1 && r.second == 16.f); // tokens {7,5,3,1}: lowest id among ties
    }
    // real bundles
    const char * dirs[] = {
        "/mnt/raid0/llm/tmp/colab_results/flashhead_qwen4_cluster_fit",
        "/mnt/raid0/llm/tmp/colab_results/flashhead_ds41f_q38fn/ds41f_1214",
        "/mnt/raid0/llm/tmp/colab_results/flashhead_ds41f_q38fn/q38fn"};
    int found = 0;
    for (const char * d : dirs) {
        LoadedIndex L;
        if (!load_index(d, L)) { std::printf("SKIP (absent/unloadable): %s\n", d); continue; }
        ++found;
        const FlashHeadIndex & idx = L.idx;
        const bool perm = validate_permutation(idx);
        std::printf("%s: nc=%lld cs=%lld dim=%lld vocab=%lld perm=%d\n", d, (long long) idx.n_clusters,
                    (long long) idx.cluster_size, (long long) idx.dim, (long long) idx.vocab_size, (int) perm);
        CHECK(perm);
        // Stage-2 needs lm_head rows for p clusters only; build a sparse random lm_head lazily would be huge
        // (vocab*dim f32), so use a compact surrogate: map tokens of selected clusters to private rows.
        std::vector<float> h(idx.dim);
        for (auto & v : h) v = nd(rng);
        std::vector<float> a(idx.n_clusters), b(idx.n_clusters);
        stage1_scores(idx, h.data(), a.data(), true);
        stage1_scores(idx, h.data(), b.data(), false);
        double maxrel = 0;
        for (int64_t c = 0; c < idx.n_clusters; ++c) maxrel = std::max(maxrel, (double) std::fabs(a[c] - b[c]) / (1.0 + std::fabs(b[c])));
        CHECK(maxrel < 1e-4);
        const int64_t p = 4;
        std::vector<int32_t> ids(p);
        stage1_topk_from_scores(idx, b.data(), p, ids.data(), nullptr);
        // stage 2 with remapped compact index over the selected clusters
        std::vector<int32_t> ci2(p * idx.cluster_size);
        std::vector<float> lm(p * idx.cluster_size * idx.dim);
        for (auto & v : lm) v = nd(rng);
        for (int64_t i = 0; i < p * idx.cluster_size; ++i) ci2[i] = (int32_t) i;
        FlashHeadIndex sub(p, idx.cluster_size, idx.dim, idx.centroids_int8, idx.centroid_scales_f32, ci2.data());
        int32_t top2[4] = {0, 1, 2, 3};
        std::vector<int32_t> ta(ci2.size()), tb(ci2.size()); std::vector<float> la(ci2.size()), lb(ci2.size());
        auto ra = stage2_gather_argmax(sub, lm.data(), h.data(), top2, p, ta.data(), la.data(), true);
        auto rb = stage2_gather_argmax(sub, lm.data(), h.data(), top2, p, tb.data(), lb.data(), false);
        CHECK(ta == tb);
        for (size_t k = 0; k < la.size(); ++k) CHECK(std::fabs(la[k] - lb[k]) <= 1e-3f * (1.f + std::fabs(lb[k])));
        CHECK(std::fabs(ra.second - rb.second) <= 1e-3f * (1.f + std::fabs(rb.second)));
    }
    std::printf("real bundles found: %d/3\n", found);
    CHECK(found == 3);
    std::printf(fails ? "FAILED (%d)\n" : "OK\n", fails);
    return fails ? 1 : 0;
}
