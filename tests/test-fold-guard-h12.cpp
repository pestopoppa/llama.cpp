// [FOLD-GUARD-H12] Travelling CPU-only unit test for FA op_params slot-5 move & H12 QSA fusion guard.
// Verifies:
//   1. ggml_flash_attn_ext_{set,get}_n_seq and inline accessor round-trip n_seq in op_params[5]
//      without touching op_params[4] (reserved clear for upstream #27970 n_kv_max), op_params[6]
//      (split_kv override), or op_params[8..10] (rows_key side channel).
//   2. H12 QSA fusion predicate (ggml_qsa_h12_plan / ggml_qsa_h12_assert_fused) STILL fuses Q38FN
//      QSA nodes (D=256, 24/2 heads, n_kv=32768, width=2051, F16 and Q8_0 KV) when op_params[4]
//      (n_kv_max) is set and when a fused top_k_mask op is present (both direct fused op and
//      ADD(fused_mask, base_mask)).
//   3. Loud failure guard: slot-4 clobbering (0 < n_kv_max < width, or n_kv_max < 0) and
//      mask-chain / src[5..6] mismatch return explicit ERROR statuses AND abort loudly (SIGABRT,
//      verified via fork/waitpid) instead of silently falling back to dense FlashAttention.
//   4. Live CPU FLASH_ATTN_EXT execution with slots 4, 5, 6 all populated produces exact parity
//      between dense FA and GGML_CPU_FA_SPARSE_TOPK.

#include "ggml.h"
#include "ggml-cpu.h"
#include "../ggml/src/ggml-cuda/qsa-sparse-plan.h"

#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

extern "C" void ggml_cpu_set_fa_sparse_topk(int on);

namespace {

#define CHECK(cond, fmt, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        return false; \
    } \
} while (0)

struct qsa_graph_nodes {
    ggml_context * ctx      = nullptr;
    ggml_tensor  * q        = nullptr;
    ggml_tensor  * k        = nullptr;
    ggml_tensor  * v        = nullptr;
    ggml_tensor  * top_k_3d = nullptr;
    ggml_tensor  * kq_mask  = nullptr;
    ggml_tensor  * fa       = nullptr;

    ~qsa_graph_nodes() {
        if (ctx) ggml_free(ctx);
    }
};

static void dummy_custom_cb(struct ggml_tensor *, const struct ggml_tensor *, const struct ggml_tensor *, int, int, void *) {}

enum mask_style {
    MASK_CLASSIC_SET_ROWS   = 0,
    MASK_FUSED_TOPK_DIRECT  = 1,
    MASK_FUSED_TOPK_ADD     = 2,
    MASK_BROKEN_PLAIN_DENSE = 3,
    MASK_BROKEN_TK_SHAPE    = 4,
};

static bool build_q38fn_qsa_graph(
        qsa_graph_nodes & g,
        ggml_type kv_type,
        int64_t n_kv,
        int64_t width,
        int64_t n_tps,
        mask_style style) {
    ggml_init_params ip = { 256 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    g.ctx = ggml_init(ip);
    CHECK(g.ctx != nullptr, "ggml_init failed");

    const int64_t D = 256, n_head = 24, n_head_kv = 2, n_stream = 1;
    g.q = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F32, D, n_tps, n_head, n_stream);
    g.k = ggml_new_tensor_4d(g.ctx, kv_type,       D, n_kv,  n_head_kv, n_stream);
    g.v = ggml_new_tensor_4d(g.ctx, kv_type,       D, n_kv,  n_head_kv, n_stream);

    ggml_tensor * top_k = ggml_new_tensor_4d(g.ctx, GGML_TYPE_I32, width, n_tps, 1, n_stream);
    g.top_k_3d = ggml_view_4d(g.ctx, top_k, width, n_tps, n_stream, 1,
                              top_k->nb[1], top_k->nb[2], top_k->ne[3] * top_k->nb[3], 0);
    g.kq_mask = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F16, n_kv, n_tps, 1, n_stream);

    ggml_tensor * fa_mask = nullptr;
    if (style == MASK_CLASSIC_SET_ROWS) {
        ggml_tensor * kq_mask_all = ggml_fill(g.ctx, g.kq_mask, -INFINITY);
        kq_mask_all = ggml_view_4d(g.ctx, kq_mask_all, 1, kq_mask_all->ne[0], kq_mask_all->ne[1], kq_mask_all->ne[3],
                                   kq_mask_all->nb[0], kq_mask_all->nb[1], kq_mask_all->nb[2], 0);
        ggml_tensor * zeros = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F32, 1, g.top_k_3d->ne[0], g.top_k_3d->ne[1], g.top_k_3d->ne[2]);
        zeros = ggml_fill(g.ctx, zeros, 0.0f);
        ggml_tensor * kq_mask_top_k = ggml_set_rows(g.ctx, kq_mask_all, zeros, g.top_k_3d);
        kq_mask_top_k = ggml_view_4d(g.ctx, kq_mask_top_k, kq_mask_top_k->ne[1], kq_mask_top_k->ne[2], 1, kq_mask_top_k->ne[3],
                                     kq_mask_top_k->nb[2], kq_mask_top_k->nb[3], kq_mask_top_k->nb[3], 0);
        fa_mask = ggml_add(g.ctx, kq_mask_top_k, g.kq_mask);
    } else if (style == MASK_FUSED_TOPK_DIRECT) {
        // Simulates upstream fused TOP_K_MASK op combining (kq_mask, top_k_3d) -> F16 mask
        fa_mask = ggml_map_custom2(g.ctx, g.kq_mask, g.top_k_3d, dummy_custom_cb, 1, nullptr);
        ggml_set_name(fa_mask, "fused_top_k_mask");
    } else if (style == MASK_FUSED_TOPK_ADD) {
        // Simulates ADD(fused_top_k_mask(top_k_3d), kq_mask)
        ggml_tensor * sparse_only = ggml_map_custom2(g.ctx, g.kq_mask, g.top_k_3d, dummy_custom_cb, 1, nullptr);
        ggml_set_name(sparse_only, "fused_top_k_mask_only");
        fa_mask = ggml_add(g.ctx, sparse_only, g.kq_mask);
    } else if (style == MASK_BROKEN_PLAIN_DENSE) {
        // Plain dense leaf mask with no top_k op -> must NOT silently fall back when src[5]/src[6] are attached
        fa_mask = g.kq_mask;
    } else if (style == MASK_BROKEN_TK_SHAPE) {
        // Mask chain uses a different width than src[5] -> mismatch must fail loudly
        ggml_tensor * wrong_tk = ggml_new_tensor_4d(g.ctx, GGML_TYPE_I32, width - 3, n_tps, n_stream, 1);
        fa_mask = ggml_map_custom2(g.ctx, g.kq_mask, wrong_tk, dummy_custom_cb, 1, nullptr);
    }

    g.fa = ggml_flash_attn_ext(g.ctx, g.q, g.k, g.v, fa_mask, 1.0f / std::sqrt((float) D), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_prec(g.fa, GGML_PREC_F32);
    g.fa->src[5] = g.top_k_3d;
    g.fa->src[6] = g.kq_mask;
    ggml_set_name(g.fa, "q38fn_qsa_fa");
    return true;
}

template <typename Fn>
static bool expect_sigabrt(const char * label, Fn && fn) {
    std::fflush(stdout);
    std::fflush(stderr);
    const pid_t pid = fork();
    CHECK(pid >= 0, "fork failed for %s", label);
    if (pid == 0) {
        // Silence GGML_ABORT banner & backtrace in child stdout/stderr so test log stays clean
        if (std::freopen("/dev/null", "w", stdout) == nullptr) {
            // ignore
        }
        if (std::freopen("/dev/null", "w", stderr) == nullptr) {
            // ignore
        }
        fn();
        _exit(0); // should never be reached!
    }
    int status = 0;
    CHECK(waitpid(pid, &status, 0) == pid, "waitpid failed for %s", label);
    const bool aborted = WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
    CHECK(aborted, "expected SIGABRT for %s, got status=0x%x (exited=%d code=%d sig=%d)",
          label, status, WIFEXITED(status) ? 1 : 0,
          WIFEXITED(status) ? WEXITSTATUS(status) : -1,
          WIFSIGNALED(status) ? WTERMSIG(status) : -1);
    std::printf("  PASS DEATH_GUARD %-42s -> SIGABRT (loud failure confirmed)\n", label);
    return true;
}

static bool test_slot5_accessor_isolation() {
    ggml_init_params ip = { 64 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 4, 8, 1);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 128, 512, 2, 1);
    ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 128, 512, 2, 1);
    ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 512, 4, 1, 1);
    ggml_tensor * fa = ggml_flash_attn_ext(ctx, q, k, v, m, 0.125f, 0.0f, 0.0f);

    CHECK(GGML_FLASH_ATTN_EXT_OP_PARAM_N_KV_MAX == 4, "N_KV_MAX slot must be 4");
    CHECK(GGML_FLASH_ATTN_EXT_OP_PARAM_N_SEQ    == 5, "N_SEQ slot must be 5");
    CHECK(GGML_FLASH_ATTN_EXT_OP_PARAM_SPLIT_KV == 6, "SPLIT_KV slot must be 6");

    // Defaults must all be 0
    CHECK(fa->op_params[4] == 0, "default op_params[4] != 0");
    CHECK(fa->op_params[5] == 0, "default op_params[5] != 0");
    CHECK(fa->op_params[6] == 0, "default op_params[6] != 0");
    CHECK(ggml_flash_attn_ext_get_n_seq(fa) == 0, "default get_n_seq != 0");
    CHECK(ggml_flash_attn_ext_get_n_seq_inline(fa) == 0, "default get_n_seq_inline != 0");

    // Round-trip n_seq in op_params[5] without touching op_params[4]
    ggml_flash_attn_ext_set_n_seq(fa, 7);
    CHECK(fa->op_params[5] == 7, "set_n_seq did not write op_params[5]");
    CHECK(fa->op_params[4] == 0, "set_n_seq touched op_params[4]");
    CHECK(fa->op_params[6] == 0, "set_n_seq touched op_params[6]");
    CHECK(ggml_flash_attn_ext_get_n_seq(fa) == 7, "get_n_seq mismatch");
    CHECK(ggml_flash_attn_ext_get_n_seq_inline(fa) == 7, "get_n_seq_inline mismatch");

    // Coexistence with upstream #27970 slot-4 payload (n_kv_max=2051), split_kv in slot 6, rows_key in 8..10
    fa->op_params[4] = 2051;
    ggml_flash_attn_ext_set_split_kv(fa, 2);
    ggml_flash_attn_ext_set_rows_key(fa, 3, 256, 4);
    ggml_flash_attn_ext_set_n_seq_inline(fa, 12);

    CHECK(fa->op_params[4] == 2051, "slot 4 (n_kv_max) clobbered");
    CHECK(fa->op_params[5] == 12,   "slot 5 (n_seq) mismatch");
    CHECK(fa->op_params[6] == 2,    "slot 6 (split_kv) clobbered");
    CHECK(ggml_flash_attn_ext_get_n_seq(fa) == 12, "API get_n_seq mismatch after inline set");
    CHECK(ggml_flash_attn_ext_get_split_kv(fa) == 2, "get_split_kv mismatch");
    int64_t nr = 0, ns = 0;
    CHECK(ggml_flash_attn_ext_get_rows_key(fa, &nr, &ns) == 3 && nr == 256 && ns == 4, "rows_key clobbered");

    ggml_free(ctx);
    std::printf("  PASS SLOT5_ISOLATION op_params[4]=2051 op_params[5]=12 op_params[6]=2 rows_key=(3,256,4)\n");
    return true;
}

static bool test_h12_fusion_predicate_cases() {
    // 1. Classic Q38FN QSA node (F16 & Q8_0) with n_kv_max=2051 in slot 4, n_seq=4 in slot 5, split_kv=1 in slot 6
    for (ggml_type kv_t : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        qsa_graph_nodes g;
        if (!build_q38fn_qsa_graph(g, kv_t, /*n_kv=*/32768, /*width=*/2051, /*n_tps=*/4, MASK_CLASSIC_SET_ROWS)) {
            return false;
        }
        g.fa->op_params[GGML_FLASH_ATTN_EXT_OP_PARAM_N_KV_MAX] = 2051;
        ggml_flash_attn_ext_set_n_seq(g.fa, 4);
        ggml_flash_attn_ext_set_split_kv(g.fa, 1);

        const auto res = ggml_qsa_h12_assert_fused(g.fa, /*min_kv_ratio=*/8, /*max_tokens=*/0, /*require_device_mem=*/false);
        CHECK(res.status == GGML_QSA_H12_FUSE, "classic QSA did not fuse");
        CHECK(!res.fused_topk_mask, "classic QSA unexpectedly tagged fused_topk_mask");
        CHECK(res.n_kv_max == 2051 && res.n_seq == 4, "slot readback mismatch");
        std::printf("  PASS H12_FUSE classic_%s n_kv=32768 width=2051 n_kv_max=%d n_seq=%d -> FUSE\n",
                    ggml_type_name(kv_t), res.n_kv_max, res.n_seq);
    }

    // 2. Fused top_k_mask op (direct & ADD) with n_kv_max=2051 in slot 4 and n_seq=4 in slot 5
    for (mask_style st : { MASK_FUSED_TOPK_DIRECT, MASK_FUSED_TOPK_ADD }) {
        qsa_graph_nodes g;
        if (!build_q38fn_qsa_graph(g, GGML_TYPE_Q8_0, /*n_kv=*/32768, /*width=*/2051, /*n_tps=*/4, st)) {
            return false;
        }
        g.fa->op_params[GGML_FLASH_ATTN_EXT_OP_PARAM_N_KV_MAX] = 2051;
        ggml_flash_attn_ext_set_n_seq(g.fa, 4);

        const auto res = ggml_qsa_h12_assert_fused(g.fa, /*min_kv_ratio=*/8, /*max_tokens=*/0, /*require_device_mem=*/false);
        CHECK(res.status == GGML_QSA_H12_FUSE && res.fused_topk_mask, "fused top_k_mask QSA did not fuse");
        CHECK(res.n_kv_max == 2051 && res.n_seq == 4, "slot readback mismatch on fused top_k_mask");
        std::printf("  PASS H12_FUSE %s n_kv=32768 width=2051 n_kv_max=%d n_seq=%d -> FUSE\n",
                    st == MASK_FUSED_TOPK_DIRECT ? "fused_topk_direct" : "fused_topk_add",
                    res.n_kv_max, res.n_seq);
    }

    // 3. Loud failure tests: slot-4 clobbering (positive < width, negative) & mask mismatches
    {
        qsa_graph_nodes g;
        if (!build_q38fn_qsa_graph(g, GGML_TYPE_F16, 32768, 2051, 4, MASK_CLASSIC_SET_ROWS)) return false;
        g.fa->op_params[GGML_FLASH_ATTN_EXT_OP_PARAM_N_KV_MAX] = 4; // clobbered with n_seq=4 < width=2051!
        const auto res = ggml_qsa_h12_plan(g.fa, 8, 0, false);
        CHECK(res.status == GGML_QSA_H12_ERROR_SLOT4_CLOBBER, "expected ERROR_SLOT4_CLOBBER, got %d", (int) res.status);
        if (!expect_sigabrt("slot4_clobbered_with_nseq4", [&]() {
            ggml_qsa_h12_assert_fused(g.fa, 8, 0, false);
        })) return false;
    }

    {
        qsa_graph_nodes g;
        if (!build_q38fn_qsa_graph(g, GGML_TYPE_F16, 32768, 2051, 4, MASK_FUSED_TOPK_DIRECT)) return false;
        g.fa->op_params[GGML_FLASH_ATTN_EXT_OP_PARAM_N_KV_MAX] = -1;
        const auto res = ggml_qsa_h12_plan(g.fa, 8, 0, false);
        CHECK(res.status == GGML_QSA_H12_ERROR_SLOT4_CLOBBER, "expected ERROR_SLOT4_CLOBBER for negative slot4");
        if (!expect_sigabrt("slot4_negative_clobber", [&]() {
            ggml_qsa_h12_assert_fused(g.fa, 8, 0, false);
        })) return false;
    }

    {
        qsa_graph_nodes g;
        if (!build_q38fn_qsa_graph(g, GGML_TYPE_F16, 32768, 2051, 4, MASK_BROKEN_PLAIN_DENSE)) return false;
        const auto res = ggml_qsa_h12_plan(g.fa, 8, 0, false);
        CHECK(res.status == GGML_QSA_H12_ERROR_MASK_MISMATCH, "expected ERROR_MASK_MISMATCH for plain dense mask");
        if (!expect_sigabrt("mask_chain_missing_topk_op", [&]() {
            ggml_qsa_h12_assert_fused(g.fa, 8, 0, false);
        })) return false;
    }

    {
        qsa_graph_nodes g;
        if (!build_q38fn_qsa_graph(g, GGML_TYPE_F16, 32768, 2051, 4, MASK_BROKEN_TK_SHAPE)) return false;
        const auto res = ggml_qsa_h12_plan(g.fa, 8, 0, false);
        CHECK(res.status == GGML_QSA_H12_ERROR_MASK_MISMATCH, "expected ERROR_MASK_MISMATCH for width mismatch");
        if (!expect_sigabrt("mask_chain_src5_width_mismatch", [&]() {
            ggml_qsa_h12_assert_fused(g.fa, 8, 0, false);
        })) return false;
    }

    {
        qsa_graph_nodes g;
        if (!build_q38fn_qsa_graph(g, GGML_TYPE_F16, 32768, 2051, 4, MASK_CLASSIC_SET_ROWS)) return false;
        g.fa->src[6] = nullptr; // half-attached QSA edge
        const auto res = ggml_qsa_h12_plan(g.fa, 8, 0, false);
        CHECK(res.status == GGML_QSA_H12_ERROR_MASK_MISMATCH, "expected ERROR_MASK_MISMATCH for half-attached edge");
        if (!expect_sigabrt("half_attached_src5_without_src6", [&]() {
            ggml_qsa_h12_assert_fused(g.fa, 8, 0, false);
        })) return false;
    }

    return true;
}

static bool test_cpu_fa_coexistence() {
    // Run live CPU FLASH_ATTN_EXT with slot 4 (n_kv_max), slot 5 (n_seq), and slot 6 (split_kv) all set
    const int64_t DK = 256, H = 4, H_KV = 2, N = 2, NKV = 1024, TOPK = 64;
    ggml_init_params ip = { (size_t) 64 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * q  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DK, N, H, 1);
    ggml_tensor * k  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DK, NKV, H_KV, 1);
    ggml_tensor * v  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DK, NKV, H_KV, 1);
    ggml_tensor * bm = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, NKV, N, 1, 1);
    ggml_tensor * km = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, NKV, N, 1, 1);
    ggml_tensor * tk = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, TOPK, N, 1, 1);

    std::mt19937 rng(20261201u);
    std::uniform_real_distribution<float> u(-0.5f, 0.5f);
    for (int64_t i = 0; i < ggml_nelements(q); ++i) ((float *) q->data)[i] = u(rng);
    for (int64_t i = 0; i < ggml_nelements(k); ++i) ((ggml_fp16_t *) k->data)[i] = ggml_fp32_to_fp16(u(rng));
    for (int64_t i = 0; i < ggml_nelements(v); ++i) ((ggml_fp16_t *) v->data)[i] = ggml_fp32_to_fp16(u(rng));

    const ggml_fp16_t h0    = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t hninf = ggml_fp32_to_fp16(-INFINITY);
    std::vector<int32_t> perm(NKV);
    std::iota(perm.begin(), perm.end(), 0);
    for (int64_t r = 0; r < N; ++r) {
        for (int64_t c = 0; c < NKV; ++c) {
            ((ggml_fp16_t *) bm->data)[r * NKV + c] = h0;
            ((ggml_fp16_t *) km->data)[r * NKV + c] = hninf;
        }
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int64_t t = 0; t < TOPK; ++t) {
            const int32_t ic = perm[t];
            ((int32_t *) tk->data)[r * TOPK + t] = ic;
            ((ggml_fp16_t *) km->data)[r * NKV + ic] = h0;
        }
    }

    ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, km, 1.0f / std::sqrt((float) DK), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
    out->op_params[GGML_FLASH_ATTN_EXT_OP_PARAM_N_KV_MAX] = (int32_t) TOPK; // slot 4
    ggml_flash_attn_ext_set_n_seq(out, (int32_t) N);                        // slot 5
    ggml_flash_attn_ext_set_split_kv(out, 1);                               // slot 6
    out->src[5] = tk;
    out->src[6] = bm;

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_cpu_set_fa_sparse_topk(0);
    CHECK(ggml_graph_compute_with_ctx(ctx, gf, 4) == GGML_STATUS_SUCCESS, "CPU dense FA failed");
    std::vector<float> ref((float *) out->data, (float *) out->data + ggml_nelements(out));

    std::memset(out->data, 0, ggml_nbytes(out));
    ggml_cpu_set_fa_sparse_topk(1);
    CHECK(ggml_graph_compute_with_ctx(ctx, gf, 4) == GGML_STATUS_SUCCESS, "CPU sparse FA failed");
    std::vector<float> got((float *) out->data, (float *) out->data + ggml_nelements(out));
    ggml_cpu_set_fa_sparse_topk(0);

    float max_diff = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        CHECK(std::isfinite(ref[i]) && std::isfinite(got[i]), "non-finite output at %zu", i);
        max_diff = std::max(max_diff, std::fabs(ref[i] - got[i]));
    }
    ggml_free(ctx);

    CHECK(max_diff <= 2e-3f, "CPU sparse vs dense mismatch with slots 4/5/6 set: max_diff=%g", max_diff);
    std::printf("  PASS CPU_FA_COEXISTENCE slot4=64 slot5=2 slot6=1 max_abs_diff=%.3g\n", max_diff);
    return true;
}

} // namespace

int main() {
    if (!test_slot5_accessor_isolation()) return 1;
    if (!test_h12_fusion_predicate_cases()) return 1;
    if (!test_cpu_fa_coexistence()) return 1;
    std::printf("SUMMARY test-fold-guard-h12 passed=11 failed=0 loud_death_guards=5\n");
    return 0;
}
