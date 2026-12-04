// DS41-INDEXER-MASK-MEM-1: port of upstream PR #33495 (deepseek41: cut the indexer candidate mask memory).
// Builds OLD (leaf fill + non-inplace add / materialized repeat mask) and NEW (computed fill + in-place
// broadcast add) indexer top-k mask subgraphs, mirroring src/models/deepseek4.cpp build_top_k_mask and
// src/models/deepseek41.cpp build_v41_candidate_mask + consumer.
//  (a) peak compute buffer (ggml_gallocr_reserve) at n_kv=65536, n_ubatch=2048: NEW must be much smaller
//  (b) CPU execution at small dims: outputs must be bit-identical (memcmp == 0)
// Uses DS41_CHECK (never assert) so Release -DNDEBUG still runs every check.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static int g_fail = 0;
#define DS41_CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); \
    fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); ++g_fail; } } while (0)

struct sg { ggml_context * ctx; ggml_cgraph * gf; ggml_tensor * kq; ggml_tensor * idx; ggml_tensor * out; };

static ggml_context * mkctx() {
    ggml_init_params p = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    return ggml_init(p);
}

// deepseek4 build_top_k_mask: kq_mask [n_kv, nt, 1, 1] F32, top_k [k, nt, 1, 1] I32
static sg build_topk(int64_t n_kv, int64_t nt, int64_t k, bool neu) {
    sg r{}; r.ctx = mkctx();
    ggml_context * c = r.ctx;
    r.kq  = ggml_new_tensor_4d(c, GGML_TYPE_F32, n_kv, nt, 1, 1); ggml_set_input(r.kq);
    r.idx = ggml_new_tensor_4d(c, GGML_TYPE_I32, k, nt, 1, 1);    ggml_set_input(r.idx);
    ggml_tensor * all = ggml_fill(c, r.kq, -INFINITY);
    all = ggml_view_4d(c, all, 1, all->ne[0], all->ne[1], all->ne[3], all->nb[0], all->nb[1], all->nb[2], 0);
    ggml_tensor * t3 = ggml_view_4d(c, r.idx, r.idx->ne[0], r.idx->ne[1], r.idx->ne[3], 1,
            r.idx->nb[1], r.idx->nb[2], r.idx->ne[3]*r.idx->nb[3], 0);
    ggml_tensor * z = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, t3->ne[0], t3->ne[1], t3->ne[2]);
    z = neu ? ggml_fill_inplace(c, z, 0.0f) : ggml_fill(c, z, 0.0f);
    ggml_tensor * m = ggml_set_rows(c, all, z, t3);
    m = ggml_view_4d(c, m, m->ne[1], m->ne[2], 1, m->ne[3], m->nb[2], m->nb[3], m->nb[3], 0);
    r.out = neu ? ggml_add_inplace(c, m, r.kq) : ggml_add(c, m, r.kq);
    ggml_set_output(r.out);
    r.gf = ggml_new_graph(c); ggml_build_forward_expand(r.gf, r.out);
    return r;
}

// deepseek41 candidate mask + consumer: score [n_comp, nt] F32, block ids [n_keep, nt] I32
static sg build_cand(int64_t n_comp, int64_t nt, int64_t blk, int64_t n_keep, bool neu) {
    sg r{}; r.ctx = mkctx();
    ggml_context * c = r.ctx;
    const int64_t n_blk = n_comp/blk;
    r.kq  = ggml_new_tensor_4d(c, GGML_TYPE_F32, n_comp, nt, 1, 1); ggml_set_input(r.kq);
    r.idx = ggml_new_tensor_4d(c, GGML_TYPE_I32, n_keep, nt, 1, 1); ggml_set_input(r.idx);
    // a computed node of shape [n_blk, nt] standing in for `pooled`
    ggml_tensor * pooled = ggml_cont(c, ggml_view_4d(c, r.kq, 1, n_blk, nt, 1, blk*4, r.kq->nb[1], r.kq->nb[2], 0));
    pooled = ggml_reshape_4d(c, pooled, n_blk, nt, 1, 1);
    ggml_tensor * all = neu ? ggml_fill(c, pooled, -INFINITY)
                            : ggml_fill(c, ggml_new_tensor_4d(c, GGML_TYPE_F32, n_blk, nt, 1, 1), -INFINITY);
    all = ggml_view_4d(c, all, 1, all->ne[0], all->ne[1], all->ne[3], all->nb[0], all->nb[1], all->nb[2], 0);
    ggml_tensor * t3 = ggml_view_4d(c, r.idx, n_keep, nt, 1, 1, r.idx->nb[1], r.idx->nb[2], r.idx->nb[3], 0);
    ggml_tensor * z = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, n_keep, nt, 1);
    z = neu ? ggml_fill_inplace(c, z, 0.0f) : ggml_fill(c, z, 0.0f);
    ggml_tensor * keep = ggml_set_rows(c, all, z, t3);
    keep = ggml_view_4d(c, keep, keep->ne[1], keep->ne[2], 1, keep->ne[3], keep->nb[2], keep->nb[3], keep->nb[3], 0);
    keep = ggml_cont(c, keep);
    keep = ggml_reshape_4d(c, keep, 1, n_blk, nt, 1);
    // consumer's score: a computed copy of the input (as indexer_score is a computed node)
    ggml_tensor * score = ggml_scale(c, r.kq, 1.0f);
    if (neu) {
        ggml_tensor * s4 = ggml_add_inplace(c, ggml_reshape_4d(c, score, blk, n_blk, nt, 1), keep);
        r.out = ggml_reshape_4d(c, s4, n_comp, nt, 1, 1);
    } else {
        keep = ggml_repeat_4d(c, keep, blk, n_blk, nt, 1);
        keep = ggml_reshape_4d(c, keep, n_blk*blk, nt, 1, 1);
        keep = ggml_cont(c, ggml_view_4d(c, keep, n_comp, nt, 1, 1, keep->nb[1], keep->nb[2], keep->nb[3], 0));
        r.out = ggml_add(c, score, keep);
    }
    ggml_set_output(r.out);
    r.gf = ggml_new_graph(c); ggml_build_forward_expand(r.gf, r.out);
    return r;
}

static size_t reserve_size(ggml_backend_t be, sg & g) {
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    DS41_CHECK(ggml_gallocr_reserve(ga, g.gf), "reserve failed");
    size_t s = ggml_gallocr_get_buffer_size(ga, 0);
    ggml_gallocr_free(ga);
    return s;
}

static std::vector<float> run(ggml_backend_t be, sg & g, const std::vector<float> & kq, const std::vector<int32_t> & idx) {
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    DS41_CHECK(ggml_gallocr_alloc_graph(ga, g.gf), "alloc failed");
    ggml_backend_tensor_set(g.kq, kq.data(), 0, ggml_nbytes(g.kq));
    ggml_backend_tensor_set(g.idx, idx.data(), 0, ggml_nbytes(g.idx));
    DS41_CHECK(ggml_backend_graph_compute(be, g.gf) == GGML_STATUS_SUCCESS, "compute failed");
    std::vector<float> o(ggml_nelements(g.out));
    ggml_backend_tensor_get(g.out, o.data(), 0, ggml_nbytes(g.out));
    ggml_gallocr_free(ga);
    return o;
}

static void compare(const char * tag, const std::vector<float> & a, const std::vector<float> & b) {
    DS41_CHECK(a.size() == b.size(), "%s size", tag);
    float mad = 0.0f; size_t ninf = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::isinf(a[i])) { ++ninf; if (a[i] != b[i]) mad = INFINITY; continue; }
        mad = std::max(mad, std::fabs(a[i] - b[i]));
    }
    const bool eq = memcmp(a.data(), b.data(), a.size()*sizeof(float)) == 0;
    printf("[%s] bit-identical: memcmp=%s max_abs_diff=%g (-inf entries %zu/%zu)\n", tag, eq ? "0" : "!=0", mad, ninf, a.size());
    DS41_CHECK(eq && mad == 0.0f, "%s outputs differ", tag);
    DS41_CHECK(ninf > 0 && ninf < a.size(), "%s degenerate mask", tag);
}

int main() {
    ggml_backend_t be = ggml_backend_cpu_init();
    DS41_CHECK(be != nullptr, "cpu backend");
    if (!be) return 1;
    const double MiB = 1024.0*1024.0;

    // (a) memory at n_kv=65536, n_ubatch=2048
    {
        sg o = build_topk(65536, 2048, 512, false), n = build_topk(65536, 2048, 512, true);
        size_t so = reserve_size(be, o), sn = reserve_size(be, n);
        printf("[ds4 top_k_mask] n_kv=65536 n_ubatch=2048: old %.1f MiB new %.1f MiB (ratio %.3f, -%.1f MiB)\n",
               so/MiB, sn/MiB, (double) sn/so, (so - (double) sn)/MiB);
        // gallocr already reuses the parent for ADD in place, so ds4 is a no-regression check
        DS41_CHECK(sn <= so, "ds4 regression: %zu vs %zu", sn, so);
        ggml_free(o.ctx); ggml_free(n.ctx);
    }
    {
        sg o = build_cand(65536, 2048, 8, 512, false), n = build_cand(65536, 2048, 8, 512, true);
        size_t so = reserve_size(be, o), sn = reserve_size(be, n);
        printf("[ds41 cand_mask] n_comp=65536 n_ubatch=2048: old %.1f MiB new %.1f MiB (ratio %.3f, -%.1f MiB)\n",
               so/MiB, sn/MiB, (double) sn/so, (so - (double) sn)/MiB);
        DS41_CHECK(sn*4 <= so*3 && so - sn >= (size_t) 256*1024*1024, "ds41 reduction too small: %zu vs %zu", sn, so);
        ggml_free(o.ctx); ggml_free(n.ctx);
    }

    // (b) bit-identical CPU execution at n_kv=256, n_ubatch=16
    std::mt19937 rng(1234);
    {
        const int64_t n_kv = 256, nt = 16, k = 32;
        std::vector<float> kq(n_kv*nt);
        std::normal_distribution<float> nd(0.0f, 3.0f);
        for (int64_t t = 0; t < nt; ++t) for (int64_t i = 0; i < n_kv; ++i)
            kq[t*n_kv + i] = (i > 200 + t) ? -INFINITY : nd(rng);   // causal-ish -inf tail
        std::vector<int32_t> idx(k*nt);
        for (int64_t t = 0; t < nt; ++t) for (int64_t j = 0; j < k; ++j) idx[t*k + j] = (int32_t)((j*7 + t*3) % n_kv);
        sg o = build_topk(n_kv, nt, k, false), n = build_topk(n_kv, nt, k, true);
        compare("ds4 top_k_mask", run(be, o, kq, idx), run(be, n, kq, idx));
        ggml_free(o.ctx); ggml_free(n.ctx);
    }
    {
        const int64_t n_comp = 256, nt = 16, blk = 8, n_keep = 6, n_blk = n_comp/blk;
        std::vector<float> kq(n_comp*nt);
        std::normal_distribution<float> nd(0.0f, 3.0f);
        for (auto & v : kq) v = nd(rng);
        std::vector<int32_t> idx(n_keep*nt);
        for (int64_t t = 0; t < nt; ++t) for (int64_t j = 0; j < n_keep; ++j) idx[t*n_keep + j] = (int32_t)((j*5 + t) % n_blk);
        sg o = build_cand(n_comp, nt, blk, n_keep, false), n = build_cand(n_comp, nt, blk, n_keep, true);
        compare("ds41 cand_mask", run(be, o, kq, idx), run(be, n, kq, idx));
        ggml_free(o.ctx); ggml_free(n.ctx);
    }

    ggml_backend_free(be);
    printf(g_fail ? "FAILED (%d checks)\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
