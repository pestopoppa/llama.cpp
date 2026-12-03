// LSA-CPU-SPARSE: index-key write + decode selection + CPU flash attention.
//   1. select_topk == brute-force top-k (ties -> lower index, forced / excluded entries) on random cases
//   2. score_bf16 (AVX-512) agrees with a double reference
//   3. graph: ik write op -> decode mask ops -> FLASH_ATTN_EXT
//      a. budget covering every key: mask and FA output bitwise equal to the dense path
//      b. sparse budget: mask equals the brute-force selection, FA output bitwise equal to FA run on that mask
//   4. (optional) argv[1] / LLAMA_LSA_CPU_TEST_MAP: LSAMAP1 loads, W_Q == W_K
// exit 0 = PASS
#include "llama-lsa-cpu.h"

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

extern "C" void ggml_cpu_set_fa_sparse_topk(int on);

using namespace llama_lsa_cpu;

static int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); ++g_fail; } } while (0)

static std::vector<uint8_t> brute_select(const std::vector<float> & s, int top_k) {
    const int64_t n = s.size();
    std::vector<uint8_t> keep(n, 0);
    std::vector<int64_t> cand;
    for (int64_t j = 0; j < n; ++j) {
        if (std::isfinite(s[j])) cand.push_back(j);
        else if (s[j] > 0) keep[j] = 1;
    }
    std::sort(cand.begin(), cand.end(), [&](int64_t a, int64_t b) { return s[a] > s[b] || (s[a] == s[b] && a < b); });
    for (int64_t i = 0; i < std::min<int64_t>(top_k, cand.size()); ++i) keep[cand[i]] = 1;
    return keep;
}

static void test_select(std::mt19937 & rng) {
    for (int rep = 0; rep < 200; ++rep) {
        const int64_t n = 1 + rng() % 20000;
        const int top_k = 1 + rng() % 5000;
        const int levels = rep % 3 == 0 ? 7 : 0; // coarse levels -> many exact ties
        std::uniform_real_distribution<float> u(-1.05f, 1.05f);
        std::vector<float> s(n);
        for (auto & x : s) {
            x = levels ? std::round(u(rng)*levels)/levels : u(rng);
            const unsigned r = rng() % 100;
            if (r < 5) x = INFINITY; else if (r < 15) x = -INFINITY;
        }
        std::vector<uint8_t> keep(n);
        const int64_t kept = select_topk(s.data(), n, top_k, keep.data());
        const auto ref = brute_select(s, top_k);
        CHECK(keep == ref, "select_topk != brute force (n %lld top_k %d rep %d)", (long long) n, top_k, rep);
        CHECK(kept == (int64_t) std::count(ref.begin(), ref.end(), 1), "kept count");
    }
}

static uint16_t bf16(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t) ((u + 0x7FFF + ((u >> 16) & 1)) >> 16); }
static float bf2f(uint16_t b) { uint32_t u = (uint32_t) b << 16; float f; memcpy(&f, &u, 4); return f; }

static void test_score(std::mt19937 & rng) {
    const int64_t n = 1000;
    std::normal_distribution<float> nd;
    std::vector<uint16_t> ik(n*index_dim);
    for (auto & x : ik) x = bf16(nd(rng)*0.125f);
    float q[index_dim];
    for (auto & x : q) x = nd(rng)*0.125f;
    std::vector<float> out(n);
    score_bf16(ik.data(), 0, n, q, out.data());
    for (int64_t j = 0; j < n; ++j) {
        double r = 0;
        for (int o = 0; o < index_dim; ++o) r += (double) bf2f(ik[j*index_dim + o])*q[o];
        CHECK(std::fabs(r - out[j]) < 1e-5, "score_bf16 %lld: %f vs %f", (long long) j, out[j], r);
    }
}

// geometry of Qwen3.8-27B global layers
constexpr int QH = 24, KVH = 4, D = 256, ROPE = 64, ROWS = KVH*(D - ROPE);

static void test_graph(std::mt19937 & rng, int n_kv, int top_k, int window, int sink, bool expect_dense, int n_threads) {
    std::normal_distribution<float> nd;
    std::vector<float> wq(ROWS*index_dim), wk;
    for (auto & x : wq) x = nd(rng)*0.05f;
    wk = wq; // W_Q == W_K as in the released PCA map

    layer_state st;
    st.il = 3; st.q_heads = QH; st.kv_heads = KVH; st.head_dim = D; st.rope_dim = ROPE;
    st.wq = wq.data(); st.wk = wk.data();
    st.ik_pos.assign(n_kv, -1); st.score.assign(n_kv, 0.0f);
    st.top_k = top_k; st.window = window; st.sink = sink;

    ggml_init_params ip = { (size_t) 1024*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    st.ik = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, index_dim, n_kv);
    ggml_tensor * kf32 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, KVH, n_kv);
    ggml_tensor * idx  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_kv);
    ggml_tensor * kc   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, n_kv, KVH);
    ggml_tensor * vc   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, n_kv, KVH);
    ggml_tensor * q    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, QH, 1);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, 1);
    ggml_tensor * qi1  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1); // "written" cell of the query token

    for (int t = 0; t < n_kv; ++t) {
        ((int64_t *) idx->data)[t] = t;
        for (int g = 0; g < KVH; ++g) for (int d = 0; d < D; ++d) {
            const ggml_fp16_t h = ggml_fp32_to_fp16(nd(rng));
            ((float *) kf32->data)[((size_t) t*KVH + g)*D + d] = ggml_fp16_to_fp32(h);
            ((ggml_fp16_t *) kc->data)[((size_t) g*n_kv + t)*D + d] = h;
            ((ggml_fp16_t *) vc->data)[((size_t) g*n_kv + t)*D + d] = ggml_fp32_to_fp16(nd(rng));
        }
    }
    for (int i = 0; i < D*QH; ++i) ((float *) q->data)[i] = nd(rng);
    // causal single-sequence mask with a few holes (other-sequence / empty cells)
    for (int64_t r = 0; r < mask->ne[1]; ++r) for (int j = 0; j < n_kv; ++j) {
        const bool hole = r == 0 && j % 997 == 500;
        ((ggml_fp16_t *) mask->data)[r*n_kv + j] = ggml_fp32_to_fp16(r == 0 && !hole ? 0.0f : -INFINITY);
    }
    ((int64_t *) qi1->data)[0] = n_kv - 1;

    // 1) write index keys for every cell (prefill-shaped ubatch)
    ggml_tensor * written = build_ik_write(ctx, &st, kf32, idx);
    ggml_cgraph * g1 = ggml_new_graph(ctx);
    ggml_build_forward_expand(g1, written);
    ggml_graph_compute_with_ctx(ctx, g1, n_threads);
    for (int t = 0; t < n_kv; ++t) CHECK(st.ik_pos[t] == t, "ik_pos %d", t);

    // 2) decode mask + FA, and dense FA
    ggml_tensor * m2 = build_decode_mask(ctx, &st, mask, q, qi1);
    ggml_tensor * qp = ggml_permute(ctx, q, 0, 2, 1, 3);
    const float scale = 1.0f/16.0f;
    ggml_tensor * fa_sparse = ggml_flash_attn_ext(ctx, qp, kc, vc, m2,   scale, 0.0f, 0.0f);
    ggml_tensor * fa_dense  = ggml_flash_attn_ext(ctx, qp, kc, vc, mask, scale, 0.0f, 0.0f);
    ggml_cgraph * g2 = ggml_new_graph(ctx);
    ggml_build_forward_expand(g2, fa_sparse);
    ggml_build_forward_expand(g2, fa_dense);
    ggml_graph_compute_with_ctx(ctx, g2, n_threads);

    // brute-force selection from the same qhat / index keys
    float qhat[index_dim];
    project_query(st, (const char *) q->data, q->nb[0], q->nb[1], qhat);
    std::vector<float> s(n_kv);
    score_bf16((const uint16_t *) st.ik->data, 0, n_kv, qhat, s.data());
    const int qpos = n_kv - 1;
    for (int j = 0; j < n_kv; ++j) {
        if (ggml_fp16_to_fp32(((ggml_fp16_t *) mask->data)[j]) == -INFINITY) s[j] = -INFINITY;
        else if (j < sink || j > qpos - window) s[j] = INFINITY;
    }
    const auto ref = brute_select(s, top_k);
    int64_t n_sel = 0, mism = 0;
    for (int j = 0; j < n_kv; ++j) {
        const bool kept = ggml_fp16_to_fp32(((ggml_fp16_t *) m2->data)[j]) != -INFINITY;
        n_sel += kept;
        mism += kept != (bool) ref[j];
    }
    CHECK(mism == 0, "mask != brute-force selection: %lld mismatches (n_kv %d top_k %d)", (long long) mism, n_kv, top_k);

    // FA on the brute-force mask
    ggml_tensor * mref = ggml_dup_tensor(ctx, mask);
    memcpy(mref->data, mask->data, ggml_nbytes(mask));
    for (int j = 0; j < n_kv; ++j) if (!ref[j]) ((ggml_fp16_t *) mref->data)[j] = ggml_fp32_to_fp16(-INFINITY);
    ggml_tensor * fa_ref = ggml_flash_attn_ext(ctx, qp, kc, vc, mref, scale, 0.0f, 0.0f);
    ggml_cgraph * g3 = ggml_new_graph(ctx);
    ggml_build_forward_expand(g3, fa_ref);
    ggml_graph_compute_with_ctx(ctx, g3, n_threads);

    const size_t nb = ggml_nbytes(fa_sparse);
    CHECK(memcmp(fa_sparse->data, fa_ref->data, nb) == 0, "sparse FA != FA on brute-force mask");
    const bool same_dense = memcmp(fa_sparse->data, fa_dense->data, nb) == 0;
    if (expect_dense) {
        CHECK(memcmp(m2->data, mask->data, ggml_nbytes(mask)) == 0, "all-keys mask differs from dense mask");
        CHECK(same_dense, "all-keys FA != dense FA (bitwise)");
    } else {
        double md = 0;
        for (size_t i = 0; i < nb/4; ++i) md = std::max(md, (double) std::fabs(((float *) fa_sparse->data)[i] - ((float *) fa_dense->data)[i]));
        std::printf("  sparse n_kv %d kept %lld (%.1f%%), max|sparse-dense| %.3g (random data, informational)\n",
                n_kv, (long long) n_sel, 100.0*n_sel/n_kv, md);
    }
    std::printf("  graph n_kv %d top_k %d window %d sink %d threads %d: kept %lld, %s\n", n_kv, top_k, window, sink, n_threads,
            (long long) n_sel, g_fail ? "FAIL so far" : "ok");
    ggml_free(ctx);
}

// ---- build_decode_sparse: topk_3d is the ascending kept-cell list of the sparsified mask ----
static void test_decode_sparse(std::mt19937 & rng, int n_q, int n_kv, int top_k, int window, int sink, int n_stale, int n_threads) {
    std::normal_distribution<float> nd;
    std::vector<float> wq(ROWS*index_dim);
    for (auto & x : wq) x = nd(rng)*0.05f;
    std::vector<float> wk = wq;

    layer_state st;
    st.il = 3; st.q_heads = QH; st.kv_heads = KVH; st.head_dim = D; st.rope_dim = ROPE;
    st.wq = wq.data(); st.wk = wk.data();
    st.ik_pos.assign(n_kv, -1); st.score.assign(n_kv, 0.0f);
    st.top_k = top_k; st.window = window; st.sink = sink;

    ggml_init_params ip = { (size_t) 1024*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    st.ik = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, index_dim, n_kv);
    ggml_tensor * kf32 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, KVH, n_kv);
    ggml_tensor * idx  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_kv);
    ggml_tensor * q    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, QH, n_q);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, GGML_PAD(n_q, 64));
    ggml_tensor * wr   = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_q);
    for (int t = 0; t < n_kv; ++t) ((int64_t *) idx->data)[t] = t;
    for (size_t i = 0; i < (size_t) D*KVH*n_kv; ++i) ((float *) kf32->data)[i] = nd(rng);
    for (size_t i = 0; i < (size_t) D*QH*n_q; ++i) ((float *) q->data)[i] = nd(rng);
    for (int64_t r = 0; r < mask->ne[1]; ++r) for (int j = 0; j < n_kv; ++j) {
        const bool ok = r < n_q && j <= n_kv - n_q + r;
        ((ggml_fp16_t *) mask->data)[r*n_kv + j] = ggml_fp32_to_fp16(ok ? 0.0f : -INFINITY);
    }
    for (int i = 0; i < n_q; ++i) ((int64_t *) wr->data)[i] = n_kv - n_q + i;

    ggml_tensor * written = build_ik_write(ctx, &st, kf32, idx);
    ggml_cgraph * g1 = ggml_new_graph(ctx);
    ggml_build_forward_expand(g1, written);
    ggml_graph_compute_with_ctx(ctx, g1, n_threads);
    for (int i = 0; i < n_stale; ++i) st.ik_pos[(i*7 + 11) % n_kv] = -1; // stale -> force-kept

    auto res = build_decode_sparse(ctx, &st, mask, q, wr);
    ggml_cgraph * g2 = ggml_new_graph(ctx);
    ggml_build_forward_expand(g2, res.mask);
    ggml_build_forward_expand(g2, res.topk_3d);
    ggml_graph_compute_with_ctx(ctx, g2, n_threads);

    const int64_t max_active = std::min<int64_t>(n_kv - 1, (int64_t) top_k + window + sink + 64);
    CHECK(res.topk_3d->type == GGML_TYPE_I32 && res.topk_3d->ne[0] == max_active && res.topk_3d->ne[1] == n_q, "topk shape");
    int n_overflow = 0;
    for (int qi = 0; qi < n_q; ++qi) {
        const int32_t * row = (const int32_t *) res.topk_3d->data + (size_t) qi*max_active;
        std::vector<int32_t> kept;
        for (int j = 0; j < n_kv; ++j) {
            if (ggml_fp16_to_fp32(((ggml_fp16_t *) res.mask->data)[(size_t) qi*n_kv + j]) != -INFINITY) kept.push_back(j);
        }
        if ((int64_t) kept.size() > max_active) {
            ++n_overflow;
            CHECK(row[0] == -2, "overflow sentinel missing (row %d kept %zu max_active %lld)", qi, kept.size(), (long long) max_active);
            continue;
        }
        bool ok = true;
        for (size_t t = 0; t < kept.size(); ++t) ok &= row[t] == kept[t];
        for (int64_t t = kept.size(); t < max_active; ++t) ok &= row[t] == -1;
        CHECK(ok, "topk_3d row %d != ascending kept list (kept %zu)", qi, kept.size());
    }
    if (n_q == 1) {
        ggml_tensor * m0 = build_decode_mask(ctx, &st, mask, q, wr);
        ggml_cgraph * g3 = ggml_new_graph(ctx);
        ggml_build_forward_expand(g3, m0);
        ggml_graph_compute_with_ctx(ctx, g3, n_threads);
        CHECK(memcmp(m0->data, res.mask->data, ggml_nbytes(m0)) == 0, "build_decode_sparse mask != build_decode_mask");
    }
    std::printf("  decode_sparse n_q %d n_kv %d top_k %d stale %d: overflow rows %d, %s\n", n_q, n_kv, top_k, n_stale, n_overflow, g_fail ? "FAIL so far" : "ok");
    ggml_free(ctx);
}

// ---- end-to-end FLASH_ATTN_EXT with src[5]/src[6] (sparse_topk) vs dense masked FLASH_ATTN_EXT ----
static void test_fa_sparse(std::mt19937 & rng, ggml_type kvt, int d, int qh, int kvh, int n_q, int n_kv, int n_active,
                           bool shuffle, bool with_sinks, int n_threads) {
    std::normal_distribution<float> nd;
    ggml_init_params ip = { (size_t) 1024*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * q  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, n_q, qh, 1);
    ggml_tensor * kc = ggml_new_tensor_3d(ctx, kvt, d, n_kv, kvh);
    ggml_tensor * vc = ggml_new_tensor_3d(ctx, kvt, d, n_kv, kvh);
    const int64_t pad = GGML_PAD(n_q, 64);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, pad);
    ggml_tensor * base = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, pad);
    ggml_tensor * tk   = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, n_active, n_q, 1);
    ggml_tensor * snk  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, qh);

    for (size_t i = 0; i < (size_t) d*n_q*qh; ++i) ((float *) q->data)[i] = nd(rng)*0.5f;
    std::vector<float> tmp(d);
    for (ggml_tensor * t : { kc, vc }) {
        for (int64_t r = 0; r < n_kv*kvh; ++r) {
            for (auto & x : tmp) x = nd(rng);
            char * dstp = (char *) t->data + r*t->nb[1];
            if (kvt == GGML_TYPE_F16) ggml_fp32_to_fp16_row(tmp.data(), (ggml_fp16_t *) dstp, d);
            else ggml_get_type_traits(kvt)->from_float_ref(tmp.data(), dstp, d);
        }
    }
    for (int h = 0; h < qh; ++h) ((float *) snk->data)[h] = nd(rng);
    for (int64_t r = 0; r < pad; ++r) for (int j = 0; j < n_kv; ++j) {
        ((ggml_fp16_t *) base->data)[r*n_kv + j] = ggml_fp32_to_fp16(r < n_q ? 0.0f : -INFINITY);
        ((ggml_fp16_t *) mask->data)[r*n_kv + j] = ggml_fp32_to_fp16(-INFINITY);
    }
    std::vector<int32_t> all(n_kv);
    for (int j = 0; j < n_kv; ++j) all[j] = j;
    for (int qi = 0; qi < n_q; ++qi) {
        std::shuffle(all.begin(), all.end(), rng);
        std::vector<int32_t> sel(all.begin(), all.begin() + (n_active - 3 - qi)); // pad tail with -1
        std::sort(sel.begin(), sel.end());
        for (int32_t c : sel) ((ggml_fp16_t *) mask->data)[(size_t) qi*n_kv + c] = ggml_fp32_to_fp16(0.0f);
        if (shuffle) std::shuffle(sel.begin(), sel.end(), rng);
        int32_t * row = (int32_t *) tk->data + (size_t) qi*n_active;
        for (int t = 0; t < n_active; ++t) row[t] = t < (int) sel.size() ? sel[t] : -1;
    }
    // the dense reference for F16 KV runs on exact F32 copies (the dense kernel rounds q to F16, ~1e-3 noise)
    ggml_tensor * kr = kc, * vr = vc;
    if (kvt == GGML_TYPE_F16) {
        kr = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, n_kv, kvh);
        vr = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, n_kv, kvh);
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) kc->data, (float *) kr->data, d*n_kv*kvh);
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) vc->data, (float *) vr->data, d*n_kv*kvh);
    }
    ggml_tensor * fa_d = ggml_flash_attn_ext(ctx, q, kr, vr, mask, 1.0f/16.0f, 0.0f, 0.0f);
    ggml_tensor * fa_s = ggml_flash_attn_ext(ctx, q, kc, vc, mask, 1.0f/16.0f, 0.0f, 0.0f);
    if (with_sinks) { ggml_flash_attn_ext_add_sinks(fa_d, snk); ggml_flash_attn_ext_add_sinks(fa_s, snk); }
    fa_s->src[5] = tk;
    fa_s->src[6] = base;
    ggml_cgraph * gd = ggml_new_graph(ctx);
    ggml_build_forward_expand(gd, fa_d);
    ggml_graph_compute_with_ctx(ctx, gd, n_threads);
    ggml_cgraph * gs = ggml_new_graph(ctx);
    ggml_build_forward_expand(gs, fa_s);
    ggml_graph_compute_with_ctx(ctx, gs, n_threads);

    double md = 0, mx = 0;
    for (int64_t i = 0; i < ggml_nelements(fa_d); ++i) {
        md = std::max(md, (double) std::fabs(((float *) fa_s->data)[i] - ((float *) fa_d->data)[i]));
        mx = std::max(mx, (double) std::fabs(((float *) fa_d->data)[i]));
    }
    double E_s = 0, E_d = 0;
    for (int h = 0; h < qh; ++h) {   // exact double reference of (every head, token 0) from the dense inputs; the sparse result must match it too
        const int kh = h/(qh/kvh);
        std::vector<double> sc; std::vector<int> ids;
        const float * qv = (const float *) q->data + (size_t) h*q->nb[2]/4;
        std::vector<float> kf(d), vf(d);
        for (int j = 0; j < n_kv; ++j) {
            if (ggml_fp16_to_fp32(((ggml_fp16_t *) mask->data)[j]) == -INFINITY) continue;
            const char * kp = (const char *) kc->data + kh*kc->nb[2] + j*kc->nb[1];
            if (kvt == GGML_TYPE_F16) ggml_fp16_to_fp32_row((const ggml_fp16_t *) kp, kf.data(), d); else ggml_get_type_traits(kvt)->to_float(kp, kf.data(), d);
            double a = 0; for (int i = 0; i < d; ++i) a += (double) kf[i]*qv[i];
            sc.push_back(a/16.0); ids.push_back(j);
        }
        double mx2 = with_sinks ? ((float *) snk->data)[h] : -1e30;
        for (double x : sc) mx2 = std::max(mx2, x);
        double den = with_sinks ? std::exp(((float *) snk->data)[h] - mx2) : 0.0;
        std::vector<double> o(d, 0.0);
        for (size_t i = 0; i < sc.size(); ++i) {
            const double w = std::exp(sc[i] - mx2); den += w;
            const char * vp = (const char *) vc->data + kh*vc->nb[2] + ids[i]*vc->nb[1];
            if (kvt == GGML_TYPE_F16) ggml_fp16_to_fp32_row((const ggml_fp16_t *) vp, vf.data(), d); else ggml_get_type_traits(kvt)->to_float(vp, vf.data(), d);
            for (int c = 0; c < d; ++c) o[c] += w*vf[c];
        }
        double e_s = 0, e_d = 0;
        for (int c = 0; c < d; ++c) {
            e_s = std::max(e_s, std::fabs(o[c]/den - ((float *) fa_s->data)[(size_t) h*d + c]));
            e_d = std::max(e_d, std::fabs(o[c]/den - ((float *) fa_d->data)[(size_t) h*d + c]));
        }
        E_s = std::max(E_s, e_s); E_d = std::max(E_d, e_d);
    }
    std::printf("    exact-ref (all heads, token 0): |sparse-exact| %.3g |dense-exact| %.3g\n", E_s, E_d);
    // F32-KV dense + sinks + 1 thread is itself ~1.4e-4 off the exact softmax (pre-existing dense-kernel
    // deviation); in that one case the double-precision reference is the arbiter.
    const bool dense_unreliable = kvt == GGML_TYPE_F16 && with_sinks && E_d > 1e-5 && E_s < 1e-5;
    CHECK(md < 1e-4 || dense_unreliable, "sparse_topk FA != dense masked FA: max_abs %.3g (|ref| max %.3g) kv %s gqa %d n_q %d shuffle %d sinks %d threads %d",
          md, mx, ggml_type_name(kvt), qh/kvh, n_q, (int) shuffle, (int) with_sinks, n_threads);
    std::printf("  fa_sparse %s d %d gqa %d/%d n_q %d shuffle %d sinks %d threads %d: max_abs %.3g\n",
            ggml_type_name(kvt), d, qh, kvh, n_q, (int) shuffle, (int) with_sinks, n_threads, md);
    ggml_free(ctx);
}

// ---- Wave 4 regression: fused decode_select kept_idx capture vs naive scan + fallback parity + sort=0 ----
static void test_decode_fused_capture(std::mt19937 & rng) {
    struct cfg { int n_kv; int n_q; int top_k; int window; int sink; int n_stale; };
    const cfg cases[] = {
        { 512,  1,   32,  16, 4,    0 },
        { 2048, 4,  128,  64, 4,    0 },
        { 4097, 8,  512, 128, 4,    0 },
        { 9000, 1, 1024, 128, 4,    0 },
        { 9000, 4, 2048, 256, 4,    0 },
        { 9000, 2,  256,  64, 4, 2500 }, // stale overflow -> -2 sentinel
    };
    std::normal_distribution<float> nd;
    std::vector<float> wq(ROWS * index_dim);
    for (auto & x : wq) x = nd(rng) * 0.05f;
    std::vector<float> wk = wq;

    for (ggml_type mtype : { GGML_TYPE_F16, GGML_TYPE_F32 }) {
        for (const auto & c : cases) {
            for (int nt : { 1, 4 }) {
                layer_state st;
                st.il = 3; st.q_heads = QH; st.kv_heads = KVH; st.head_dim = D; st.rope_dim = ROPE;
                st.wq = wq.data(); st.wk = wk.data();
                st.ik_pos.assign(c.n_kv, -1); st.score.assign(c.n_kv, 0.0f);
                st.top_k = c.top_k; st.window = c.window; st.sink = c.sink;

                ggml_init_params ip = { (size_t) 512*1024*1024, nullptr, false };
                ggml_context * ctx = ggml_init(ip);
                st.ik = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, index_dim, c.n_kv);
                ggml_tensor * kf32 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, KVH, c.n_kv);
                ggml_tensor * idx  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, c.n_kv);
                ggml_tensor * q    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, QH, c.n_q);
                ggml_tensor * mask = ggml_new_tensor_2d(ctx, mtype, c.n_kv, GGML_PAD(c.n_q, 64));
                ggml_tensor * wr   = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, c.n_q);

                for (int t = 0; t < c.n_kv; ++t) ((int64_t *) idx->data)[t] = t;
                for (size_t i = 0; i < (size_t) D*KVH*c.n_kv; ++i) ((float *) kf32->data)[i] = nd(rng);
                for (size_t i = 0; i < (size_t) D*QH*c.n_q; ++i) ((float *) q->data)[i] = nd(rng);
                for (int64_t r = 0; r < mask->ne[1]; ++r) {
                    for (int j = 0; j < c.n_kv; ++j) {
                        const bool hole = (j % 997 == 500);
                        const float v = (r < c.n_q && j <= c.n_kv - c.n_q + r && !hole) ? 0.0f : -INFINITY;
                        if (mtype == GGML_TYPE_F16) {
                            ((ggml_fp16_t *) mask->data)[(size_t) r*c.n_kv + j] = ggml_fp32_to_fp16(v);
                        } else {
                            ((float *) mask->data)[(size_t) r*c.n_kv + j] = v;
                        }
                    }
                }
                for (int i = 0; i < c.n_q; ++i) ((int64_t *) wr->data)[i] = c.n_kv - c.n_q + i;

                ggml_tensor * written = build_ik_write(ctx, &st, kf32, idx);
                ggml_cgraph * g1 = ggml_new_graph(ctx);
                ggml_build_forward_expand(g1, written);
                ggml_graph_compute_with_ctx(ctx, g1, nt);
                for (int i = 0; i < c.n_stale; ++i) st.ik_pos[(i*7 + 11) % c.n_kv] = -1;

                auto res = build_decode_sparse(ctx, &st, mask, q, wr);
                ggml_cgraph * g2 = ggml_new_graph(ctx);
                ggml_build_forward_expand(g2, res.topk_3d);
                ggml_graph_compute_with_ctx(ctx, g2, nt);

                const int64_t max_active = res.topk_3d->ne[0];
                const size_t nbytes = (size_t) c.n_q * (size_t) max_active * sizeof(int32_t);
                CHECK(st.kept_stride == max_active, "fused kept_stride mismatch");
                CHECK(memcmp(res.topk_3d->data, st.kept_idx.data(), nbytes) == 0, "topk_3d != fused st.kept_idx");

                // Oracle from res.mask + sort=0 invariant
                std::vector<int32_t> oracle((size_t) c.n_q * (size_t) max_active, -1);
                for (int qi = 0; qi < c.n_q; ++qi) {
                    int64_t cnt = 0;
                    int32_t * orow = oracle.data() + (size_t) qi * (size_t) max_active;
                    for (int j = 0; j < c.n_kv; ++j) {
                        const float mv = mtype == GGML_TYPE_F16
                            ? ggml_fp16_to_fp32(((const ggml_fp16_t *) res.mask->data)[(size_t) qi*c.n_kv + j])
                            : ((const float *) res.mask->data)[(size_t) qi*c.n_kv + j];
                        if (mv != -INFINITY) {
                            if (cnt < max_active) orow[cnt] = j;
                            ++cnt;
                        }
                    }
                    if (cnt > max_active) {
                        orow[0] = -2;
                        for (int64_t t = 1; t < max_active; ++t) orow[t] = -1;
                    }
                    // Verify ops.cpp sort=0 predicate
                    const int32_t * row = (const int32_t *) res.topk_3d->data + (size_t) qi * (size_t) max_active;
                    if (row[0] != -2) {
                        int32_t prev = -1;
                        int64_t t = 0;
                        for (; t < max_active && row[t] != -1; ++t) {
                            CHECK(row[t] >= 0 && row[t] < c.n_kv && row[t] > prev,
                                  "sort=0 violated at qi=%d t=%lld val=%d prev=%d", qi, (long long) t, row[t], prev);
                            prev = row[t];
                        }
                        for (; t < max_active; ++t) {
                            CHECK(row[t] == -1, "non -1 padding at qi=%d t=%lld val=%d", qi, (long long) t, row[t]);
                        }
                    }
                }
                CHECK(memcmp(res.topk_3d->data, oracle.data(), nbytes) == 0,
                      "fused topk_3d != naive scan oracle (mtype=%s n_kv=%d n_q=%d nt=%d)",
                      ggml_type_name(mtype), c.n_kv, c.n_q, nt);

                // Fallback parity: disable fused cache and re-run decode_indices_op alone
                std::vector<int32_t> fused_copy((size_t) c.n_q * (size_t) max_active);
                memcpy(fused_copy.data(), res.topk_3d->data, nbytes);
                memset(res.topk_3d->data, 0x7f, nbytes);
                st.kept_stride = 0;
                ggml_cgraph * g_fb = ggml_new_graph(ctx);
                ggml_graph_add_node(g_fb, res.topk_3d);
                ggml_graph_compute_with_ctx(ctx, g_fb, nt);
                CHECK(memcmp(res.topk_3d->data, fused_copy.data(), nbytes) == 0,
                      "fallback decode_indices_op != fused capture");

                ggml_free(ctx);
            }
        }
    }
    std::printf("fused decode_select + sort=0 + fallback parity: %s\n", g_fail ? "FAIL" : "ok");
}

// ---- Wave 4 regression: build_attn_mha topological order (decode_indices_op < FLASH_ATTN_EXT) ----
static void test_build_attn_mha_graph_order(std::mt19937 & rng) {
    std::normal_distribution<float> nd;
    std::vector<float> wq(ROWS * index_dim);
    for (auto & x : wq) x = nd(rng) * 0.05f;
    std::vector<float> wk = wq;
    const int n_kv = 2048;

    for (bool with_sinks : { false, true }) {
        {
            layer_state st;
            st.il = 3; st.q_heads = QH; st.kv_heads = KVH; st.head_dim = D; st.rope_dim = ROPE;
            st.wq = wq.data(); st.wk = wk.data();
            st.ik_pos.assign(n_kv, -1); st.score.assign(n_kv, 0.0f);
            st.top_k = 256; st.window = 64; st.sink = 4;

            ggml_init_params ip = { (size_t) 512*1024*1024, nullptr, false };
            ggml_context * ctx = ggml_init(ip);
            st.ik = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, index_dim, n_kv);
            ggml_tensor * kf32 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, KVH, n_kv);
            ggml_tensor * idx  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_kv);
            ggml_tensor * kc   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, n_kv, KVH);
            ggml_tensor * vc   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, n_kv, KVH);
            ggml_tensor * q    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, QH, 1);
            ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, 64);
            ggml_tensor * wr   = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
            ggml_tensor * snk  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, QH);

            for (int t = 0; t < n_kv; ++t) {
                ((int64_t *) idx->data)[t] = t;
                for (int g = 0; g < KVH; ++g) for (int d = 0; d < D; ++d) {
                    const ggml_fp16_t h = ggml_fp32_to_fp16(nd(rng) * 0.5f);
                    ((float *) kf32->data)[((size_t) t*KVH + g)*D + d] = ggml_fp16_to_fp32(h);
                    ((ggml_fp16_t *) kc->data)[((size_t) g*n_kv + t)*D + d] = h;
                    ((ggml_fp16_t *) vc->data)[((size_t) g*n_kv + t)*D + d] = ggml_fp32_to_fp16(nd(rng) * 0.5f);
                }
            }
            for (int i = 0; i < D*QH; ++i) ((float *) q->data)[i] = nd(rng) * 0.5f;
            for (int h = 0; h < QH; ++h) ((float *) snk->data)[h] = nd(rng) * 0.25f;
            for (int64_t r = 0; r < mask->ne[1]; ++r) for (int j = 0; j < n_kv; ++j) {
                ((ggml_fp16_t *) mask->data)[r*n_kv + j] = ggml_fp32_to_fp16(r == 0 ? 0.0f : -INFINITY);
            }
            ((int64_t *) wr->data)[0] = n_kv - 1;

            // Pre-populate ik for cells [0..n_kv-2], then write the single new decode cell [n_kv-1] inside the same graph
            ggml_tensor * idx_pre = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_kv - 1);
            ggml_tensor * k_pre   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, KVH, n_kv - 1);
            for (int t = 0; t < n_kv - 1; ++t) ((int64_t *) idx_pre->data)[t] = t;
            memcpy(k_pre->data, kf32->data, (size_t) (n_kv - 1) * KVH * D * sizeof(float));
            ggml_tensor * wr_pre = build_ik_write(ctx, &st, k_pre, idx_pre);
            ggml_cgraph * g_pre = ggml_new_graph(ctx);
            ggml_build_forward_expand(g_pre, wr_pre);
            ggml_graph_compute_with_ctx(ctx, g_pre, 4);

            ggml_tensor * k_last = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, KVH, 1);
            memcpy(k_last->data, (const float *) kf32->data + (size_t) (n_kv - 1) * KVH * D, (size_t) KVH * D * sizeof(float));
            ggml_tensor * written = build_ik_write(ctx, &st, k_last, wr);
            auto res = build_decode_sparse(ctx, &st, mask, q, written);
            ggml_tensor * qp = ggml_permute(ctx, q, 0, 2, 1, 3);
            ggml_tensor * fa = ggml_flash_attn_ext(ctx, qp, kc, vc, res.mask, 1.0f/16.0f, 0.0f, 0.0f);
            if (with_sinks) {
                ggml_flash_attn_ext_add_sinks(fa, snk);
            }
            // Mirror src/llama-graph.cpp build_attn_mha: stamp src[5]/src[6] BEFORE ggml_build_forward_expand(g, fa)
            fa->src[5] = res.topk_3d;
            fa->src[6] = mask;

            ggml_cgraph * g = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE, false);
            ggml_build_forward_expand(g, fa);

            auto find_pos = [&](const ggml_tensor * t) -> int {
                const int nn = ggml_graph_n_nodes(g);
                for (int i = 0; i < nn; ++i) if (ggml_graph_node(g, i) == t) return i;
                return -1;
            };
            const int p_wr  = find_pos(written);
            const int p_sc  = find_pos(res.mask->src[1]);
            const int p_ms  = find_pos(res.mask);
            const int p_tk  = find_pos(res.topk_3d);
            const int p_fa  = find_pos(fa);
            CHECK(p_wr >= 0 && p_sc >= 0 && p_ms >= 0 && p_tk >= 0 && p_fa >= 0,
                  "missing graph node: wr=%d sc=%d ms=%d tk=%d fa=%d", p_wr, p_sc, p_ms, p_tk, p_fa);
            CHECK(p_wr < p_sc && p_sc < p_ms && p_ms < p_tk && p_tk < p_fa,
                  "topological order broken: wr=%d sc=%d ms=%d tk=%d fa=%d (sinks=%d)",
                  p_wr, p_sc, p_ms, p_tk, p_fa, (int) with_sinks);

            // Runtime poison check: fill topk_3d with -99 and verify decode_indices_op overwrites it with ascending valid indices before FA runs
            for (int64_t i = 0; i < ggml_nelements(res.topk_3d); ++i) ((int32_t *) res.topk_3d->data)[i] = -99;
            ggml_cpu_set_fa_sparse_topk(1);
            ggml_graph_compute_with_ctx(ctx, g, 4);
            CHECK(((const int32_t *) res.topk_3d->data)[0] >= 0, "poisoned topk_3d was not overwritten before FA");

            // Dense reference on the same sparsified res.mask with F32 K/V
            ggml_tensor * kr = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, n_kv, KVH);
            ggml_tensor * vr = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, n_kv, KVH);
            ggml_fp16_to_fp32_row((const ggml_fp16_t *) kc->data, (float *) kr->data, D*n_kv*KVH);
            ggml_fp16_to_fp32_row((const ggml_fp16_t *) vc->data, (float *) vr->data, D*n_kv*KVH);
            ggml_tensor * fa_ref = ggml_flash_attn_ext(ctx, qp, kr, vr, res.mask, 1.0f/16.0f, 0.0f, 0.0f);
            if (with_sinks) ggml_flash_attn_ext_add_sinks(fa_ref, snk);
            ggml_cgraph * gd = ggml_new_graph(ctx);
            ggml_build_forward_expand(gd, fa_ref);
            ggml_cpu_set_fa_sparse_topk(0);
            ggml_graph_compute_with_ctx(ctx, gd, 4);
            ggml_cpu_set_fa_sparse_topk(1);

            double md = 0;
            for (int64_t i = 0; i < ggml_nelements(fa); ++i) {
                md = std::max(md, (double) std::fabs(((const float *) fa->data)[i] - ((const float *) fa_ref->data)[i]));
            }
            CHECK(md < 1e-4, "graph_order FA vs dense ref max_abs=%.3g (sinks=%d)", md, (int) with_sinks);
            ggml_free(ctx);
        }
    }
    std::printf("build_attn_mha graph order + poison check: %s\n", g_fail ? "FAIL" : "ok");
}

int main(int argc, char ** argv) {
    setenv("LLAMA_LSA_CPU_MAX_Q", "8", 0);
    // Verify default-OFF safety when LLAMA_LSA_CPU is unset
    if (getenv("LLAMA_LSA_CPU") == nullptr) {
        CHECK(!get_config().enabled, "default config must be OFF when LLAMA_LSA_CPU is unset");
        CHECK(get_map() == nullptr, "default map must be nullptr when LLAMA_LSA_CPU is unset");
    }

    std::mt19937 rng(20261120);
    test_select(rng);
    std::printf("select_topk vs brute force: %s\n", g_fail ? "FAIL" : "ok");
    test_score(rng);
    std::printf("score_bf16 vs double: %s\n", g_fail ? "FAIL" : "ok");
    for (int nt : {1, 4}) {
        test_graph(rng, 3000, 100000, 512, 4, true,  nt);   // all keys
        test_graph(rng, 9000, 1024,   128, 4, false, nt);   // sparse
    }

    for (int nt : {1, 4}) {
        test_decode_sparse(rng, 1, 9000, 1024, 128, 4, 0, nt);
        test_decode_sparse(rng, 4, 9000, 1024, 128, 4, 0, nt);
        test_decode_sparse(rng, 1, 9000, 256, 64, 4, 2500, nt); // stale cells force-kept -> overflow sentinel
        test_decode_sparse(rng, 2, 9000, 256, 64, 4, 2500, nt);
    }
    std::printf("build_decode_sparse: %s\n", g_fail ? "FAIL" : "ok");
    for (int nt : {1, 4}) {
        for (ggml_type t : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
            for (bool shuf : { false, true }) {
                test_fa_sparse(rng, t, 256, 16, 2, 1, 6000, 2051, shuf, false, nt); // 35B-A3B GQA 8
                test_fa_sparse(rng, t, 256, 24, 2, 1, 6000, 2051, shuf, shuf, nt);  // Q38FN GQA 12
                test_fa_sparse(rng, t, 256, 24, 2, 4, 6000, 2051, shuf, false, nt); // multi-token
                test_fa_sparse(rng, t, 128, 32, 2, 2, 5000, 700,  shuf, false, nt); // GQA 16 -> two strips of 8
            }
        }
    }
    std::printf("fa_sparse_topk vs dense: %s\n", g_fail ? "FAIL" : "ok");
    test_decode_fused_capture(rng);
    test_build_attn_mha_graph_order(rng);

    const char * map = argc > 1 ? argv[1] : getenv("LLAMA_LSA_CPU_TEST_MAP");
    if (map && *map) {
        lsamap m;
        std::string err;
        const bool ok = load_lsamap(map, m, err);
        CHECK(ok, "load_lsamap(%s): %s", map, err.c_str());
        if (ok) {
            CHECK(m.rows() == ROWS && m.q_heads == QH && m.kv_heads == KVH && m.head_dim == D && m.rope_dim == ROPE, "map geometry");
            int same = 0;
            for (auto & [l, w] : m.layers) same += w.first == w.second;
            std::printf("map %s: %zu layers, W_Q == W_K on %d, identity '%s'\n", map, m.layers.size(), same, m.map_identity.c_str());
        }
    }
    std::printf("%s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
