#pragma once

// [FOLD-GUARD-H12] Shared host-side H12 QSA sparse FlashAttention fusion predicate & slot-4 guard.
// Shared between ggml/src/ggml-cuda/qsa-sparse.cu and CPU-only travelling test tests/test-fold-guard-h12.cpp.
//
// Invariants enforced:
//   1. FA op_params[5] holds our kv-unified n_seq hint (ggml_flash_attn_ext_{get,set}_n_seq_inline),
//      leaving op_params[4] clear for upstream #27970 (8e93a9773) n_kv_max / fused TOP_K_MASK.
//   2. A Q38FN QSA node carrying src[5]=top_k and src[6]=base_mask fuses under H12 for BOTH:
//      (a) classic ADD(VIEW(SET_ROWS(FILL(-inf), FILL(0), top_k)), base_mask) chain, and
//      (b) a fused top_k_mask op chain carrying (top_k, base_mask),
//      even when op_params[4] (n_kv_max >= width) and op_params[5] (n_seq) are both populated.
//   3. Slot-4 clobbering (n_kv_max < 0 or 0 < n_kv_max < width) or mask/src[5..6] mismatch returns
//      an explicit ERROR status (and aborts loudly via ggml_qsa_h12_assert_fused / strict guard)
//      instead of silently falling back to dense FlashAttention.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-impl.h"

#include <cstdlib>

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

enum ggml_qsa_h12_status {
    GGML_QSA_H12_FUSE                = 0,
    GGML_QSA_H12_SKIP_NOT_QSA        = 1,
    GGML_QSA_H12_SKIP_DENSE_BETTER   = 2,
    GGML_QSA_H12_SKIP_UNSUPPORTED    = 3,
    GGML_QSA_H12_ERROR_SLOT4_CLOBBER = 4,
    GGML_QSA_H12_ERROR_MASK_MISMATCH = 5,
};

struct ggml_qsa_h12_match {
    const ggml_tensor * top_k           = nullptr; // I32 [width, n_tps, n_stream, 1]
    const ggml_tensor * mask            = nullptr; // F16 [n_kv, >=n_tps, 1, n_stream or 1]
    bool                fused_topk_mask = false;   // true if matched via fused top_k_mask op
};

struct ggml_qsa_h12_plan_result {
    ggml_qsa_h12_status status          = GGML_QSA_H12_SKIP_NOT_QSA;
    const ggml_tensor * top_k           = nullptr;
    const ggml_tensor * mask            = nullptr;
    int32_t             n_kv_max        = 0;
    int32_t             n_seq           = 0;
    bool                fused_topk_mask = false;
    const char *        why             = nullptr;
};

static inline const ggml_tensor * ggml_qsa_h12_strip_views(const ggml_tensor * t) {
    while (t && (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE)) {
        t = t->src[0];
    }
    return t;
}

static inline const ggml_tensor * ggml_qsa_h12_strip_views_cpy(const ggml_tensor * t) {
    while (t && (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_CPY || t->op == GGML_OP_CONT)) {
        t = t->src[0];
    }
    return t;
}

static inline bool ggml_qsa_h12_is_fill(const ggml_tensor * t, float value) {
    if (!t || t->op != GGML_OP_FILL) {
        return false;
    }
    float c = 0.0f;
    std::memcpy(&c, t->op_params, sizeof(float));
    if (std::isinf(value)) {
        return std::isinf(c) && ((c < 0.0f) == (value < 0.0f));
    }
    return c == value;
}

static inline bool ggml_qsa_h12_same_tensor_desc(const ggml_tensor * a, const ggml_tensor * b) {
    return a != nullptr && b != nullptr && a->type == b->type && ggml_are_same_shape(a, b);
}

static inline bool ggml_qsa_h12_on_device(const ggml_tensor * t) {
    return t && t->data && t->buffer && !ggml_backend_buffer_is_host(t->buffer);
}

// Match either:
//   (a) Classic QSA mask chain:
//       ADD(VIEW(SET_ROWS(dst=VIEW(FILL(-inf)), values=FILL(0), idx=VIEW(top_k))), base_mask)
//   (b) Fused top_k_mask op chain (forward-compatible with upstream fused TOP_K_MASK work):
//       - mask_op (op != NONE) whose src[] contains both a top_k I32 tensor matching fa->src[5]
//         and a base_mask F16 tensor matching fa->src[6], OR
//       - ADD(fused_mask_op, base_mask) where fused_mask_op (op != NONE) has a src[] matching
//         fa->src[5] (I32) and base_mask matches fa->src[6] (F16).
static inline bool ggml_qsa_h12_match_mask(
        const ggml_tensor * fa,
        ggml_qsa_h12_match & m,
        const char ** why_out) {
    m = {};
    const ggml_tensor * mask = fa->src[3];
    if (!mask) {
        if (why_out) *why_out = "no mask";
        return false;
    }
    // [TAG_QSA_DIRECT_SPARSE] direct mode: the graph skipped the FILL/SET_ROWS/ADD chain; FA reads the base mask as src[3]==src[6]
    if (fa->src[5] != nullptr && fa->src[6] != nullptr && mask == fa->src[6] &&
            fa->op_params[GGML_FLASH_ATTN_EXT_OP_PARAM_N_KV_MAX] == fa->src[5]->ne[0] &&
            fa->src[5]->type == GGML_TYPE_I32 && mask->type == GGML_TYPE_F16) {
        m.top_k           = fa->src[5];
        m.mask            = fa->src[6];
        m.fused_topk_mask = false;
        return true;
    }
    const ggml_tensor * root = ggml_qsa_h12_strip_views_cpy(mask);
    if (!root) {
        if (why_out) *why_out = "empty mask chain";
        return false;
    }

    // (a) Classic ADD + SET_ROWS(FILL(-inf), FILL(0), top_k) composition
    const char * why = "mask is not an ADD or fused top_k_mask";
    if (root->op == GGML_OP_ADD) {
        why = "no SET_ROWS or fused top_k_mask operand in ADD";
        for (int side = 0; side < 2; ++side) {
            const ggml_tensor * sr   = ggml_qsa_h12_strip_views(root->src[side]);
            const ggml_tensor * base = root->src[1 - side];
            if (!sr || sr->op != GGML_OP_SET_ROWS || !base) {
                continue;
            }
            if (!ggml_qsa_h12_is_fill(ggml_qsa_h12_strip_views(sr->src[2]), -INFINITY)) {
                why = "SET_ROWS destination is not FILL(-inf)";
                continue;
            }
            if (!ggml_qsa_h12_is_fill(ggml_qsa_h12_strip_views(sr->src[0]), 0.0f)) {
                why = "SET_ROWS values are not FILL(0)";
                continue;
            }
            if (sr->ne[0] != 1) {
                why = "SET_ROWS rows are not of size 1";
                continue;
            }
            m.top_k           = sr->src[1];
            m.mask            = base;
            m.fused_topk_mask = false;
            return true;
        }
    }

    // (b) Fused top_k_mask op path (requires explicit QSA side edges src[5]=top_k, src[6]=base_mask)
    const ggml_tensor * tk_edge   = fa->src[5];
    const ggml_tensor * mask_edge = fa->src[6];
    if (tk_edge != nullptr && mask_edge != nullptr && root->op != GGML_OP_NONE) {
        // Case b1: single fused op taking both (top_k, base_mask) among its src[] inputs
        const ggml_tensor * found_tk   = nullptr;
        const ggml_tensor * found_mask = nullptr;
        for (int i = 0; i < GGML_MAX_SRC; ++i) {
            const ggml_tensor * s = root->src[i];
            if (!s) continue;
            if (!found_tk && s->type == GGML_TYPE_I32 && ggml_qsa_h12_same_tensor_desc(s, tk_edge)) {
                found_tk = s;
            } else if (!found_mask && s->type == GGML_TYPE_F16 && ggml_qsa_h12_same_tensor_desc(s, mask_edge)) {
                found_mask = s;
            }
        }
        if (found_tk && found_mask) {
            m.top_k           = found_tk;
            m.mask            = found_mask;
            m.fused_topk_mask = true;
            return true;
        }

        // Case b2: ADD(fused_top_k_mask(top_k), base_mask)
        if (root->op == GGML_OP_ADD) {
            for (int side = 0; side < 2; ++side) {
                const ggml_tensor * lhs  = ggml_qsa_h12_strip_views_cpy(root->src[side]);
                const ggml_tensor * base = root->src[1 - side];
                if (!lhs || lhs->op == GGML_OP_NONE || !base) continue;
                if (!ggml_qsa_h12_same_tensor_desc(base, mask_edge)) continue;
                for (int i = 0; i < GGML_MAX_SRC; ++i) {
                    const ggml_tensor * s = lhs->src[i];
                    if (s && s->type == GGML_TYPE_I32 && ggml_qsa_h12_same_tensor_desc(s, tk_edge)) {
                        m.top_k           = s;
                        m.mask            = base;
                        m.fused_topk_mask = true;
                        return true;
                    }
                }
            }
        }
    }

    if (why_out) *why_out = why;
    return false;
}

static inline ggml_qsa_h12_plan_result ggml_qsa_h12_plan(
        const ggml_tensor * dst,
        int                 min_kv_ratio,
        int                 max_tokens,
        bool                require_device_mem) {
    ggml_qsa_h12_plan_result res = {};

    if (!dst || dst->op != GGML_OP_FLASH_ATTN_EXT) {
        res.status = GGML_QSA_H12_SKIP_NOT_QSA;
        res.why    = "not FLASH_ATTN_EXT";
        return res;
    }

    const ggml_tensor * q    = dst->src[0];
    const ggml_tensor * k    = dst->src[1];
    const ggml_tensor * v    = dst->src[2];
    const ggml_tensor * tk   = dst->src[5];
    const ggml_tensor * mask = dst->src[6];

    // Non-QSA dense FA node (no QSA side edges attached)
    if (!tk && !mask) {
        res.status = GGML_QSA_H12_SKIP_NOT_QSA;
        res.why    = "FA carries no src[5]/src[6] (top_k, base mask) edge";
        return res;
    }
    // Half-attached QSA side edges -> explicit mismatch error
    if (!tk || !mask) {
        res.status = GGML_QSA_H12_ERROR_MASK_MISMATCH;
        res.why    = "FA carries only one of src[5]/src[6] QSA edges";
        return res;
    }

    if (dst->src[4] != nullptr) {
        res.status = GGML_QSA_H12_SKIP_UNSUPPORTED;
        res.why    = "sinks not supported by QSA sparse kernel";
        return res;
    }

    float scale = 0.0f, max_bias = 0.0f, softcap = 0.0f;
    std::memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    std::memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    std::memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    (void) scale;
    if (max_bias != 0.0f || softcap != 0.0f) {
        res.status = GGML_QSA_H12_SKIP_UNSUPPORTED;
        res.why    = "ALiBi or softcap not supported by QSA sparse kernel";
        return res;
    }

    // Slot-4 (upstream #27970 n_kv_max) & slot-5 (our n_seq hint) readback + clobber guard
    const int32_t n_kv_max = dst->op_params[GGML_FLASH_ATTN_EXT_OP_PARAM_N_KV_MAX];
    const int32_t n_seq    = ggml_flash_attn_ext_get_n_seq_inline(dst);
    res.n_kv_max = n_kv_max;
    res.n_seq    = n_seq;

    const int64_t width = tk->ne[0];
    if (width < 1 || width > INT32_MAX / 2) {
        res.status = GGML_QSA_H12_ERROR_MASK_MISMATCH;
        res.why    = "top_k width out of range";
        return res;
    }
    // [FOLD-GUARD-H12] If op_params[4] (n_kv_max) was clobbered (negative or 0 < n_kv_max < top_k width,
    // e.g. from an n_seq hint written to slot 4 instead of slot 5), fail loudly instead of silently misrouting.
    if (n_kv_max < 0 || (n_kv_max > 0 && n_kv_max < width)) {
        res.status = GGML_QSA_H12_ERROR_SLOT4_CLOBBER;
        res.why    = "op_params[4] (n_kv_max) clobbered: negative or smaller than top_k width";
        return res;
    }

    ggml_qsa_h12_match m;
    const char * match_why = nullptr;
    if (!ggml_qsa_h12_match_mask(dst, m, &match_why)) {
        res.status = GGML_QSA_H12_ERROR_MASK_MISMATCH;
        res.why    = match_why ? match_why : "QSA mask chain mismatch";
        return res;
    }
    if (!ggml_qsa_h12_same_tensor_desc(tk, m.top_k) || !ggml_qsa_h12_same_tensor_desc(mask, m.mask)) {
        res.status = GGML_QSA_H12_ERROR_MASK_MISMATCH;
        res.why    = "src[5]/src[6] do not match the mask chain";
        return res;
    }
    for (int i = 7; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i]) {
            res.status = GGML_QSA_H12_ERROR_MASK_MISMATCH;
            res.why    = "unexpected extra FA source";
            return res;
        }
    }

    const int64_t D         = q->ne[0];
    const int64_t n_tps     = q->ne[1];
    const int64_t n_head    = q->ne[2];
    const int64_t n_stream  = q->ne[3];
    const int64_t n_kv      = k->ne[1];
    const int64_t n_head_kv = k->ne[2];

    if (q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst)) {
        res.status = GGML_QSA_H12_SKIP_UNSUPPORTED;
        res.why    = "q/dst type or dst layout";
        return res;
    }
    // symmetric F16/F16, Q8_0/Q8_0, or asymmetric Q8_0 K + Q4_0 V
    const bool kv_q8q4 = k->type == GGML_TYPE_Q8_0 && v->type == GGML_TYPE_Q4_0;
    if (!kv_q8q4 && (k->type != v->type || (k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_Q8_0))) {
        res.status = GGML_QSA_H12_SKIP_UNSUPPORTED;
        res.why    = "K/V type";
        return res;
    }
    if (D != 256 || k->ne[0] != D || v->ne[0] != D || v->ne[1] != n_kv || v->ne[2] != n_head_kv) {
        res.status = GGML_QSA_H12_SKIP_UNSUPPORTED;
        res.why    = "head size / K-V shape";
        return res;
    }
    if (k->ne[3] != n_stream || v->ne[3] != n_stream || n_head_kv <= 0 || n_head % n_head_kv != 0) {
        res.status = GGML_QSA_H12_SKIP_UNSUPPORTED;
        res.why    = "stream / head split";
        return res;
    }
    if (q->nb[0] != sizeof(float) || k->nb[0] != ggml_type_size(k->type) || v->nb[0] != ggml_type_size(v->type)) {
        res.status = GGML_QSA_H12_SKIP_UNSUPPORTED;
        res.why    = "row strides";
        return res;
    }
    if (kv_q8q4) {
        // whole V rows of 18-byte blocks (144 B for D = 256), 2-byte aligned
        const size_t row = ggml_row_size(GGML_TYPE_Q4_0, D);
        if (v->nb[1] < row || v->nb[2] < row || v->nb[1] % 2 != 0 || v->nb[2] % 2 != 0 || v->nb[3] % 2 != 0 ||
                (require_device_mem && (uintptr_t) v->data % 2 != 0)) {
            res.status = GGML_QSA_H12_SKIP_UNSUPPORTED;
            res.why    = "Q4_0 V strides/alignment";
            return res;
        }
    }
    if (require_device_mem && k->type == GGML_TYPE_F16) {
        if (((uintptr_t) k->data % 16) != 0 || k->nb[1] % 16 != 0 || k->nb[2] % 16 != 0 || k->nb[3] % 16 != 0) {
            res.status = GGML_QSA_H12_SKIP_UNSUPPORTED;
            res.why    = "F16 K alignment";
            return res;
        }
    }
    if (tk->type != GGML_TYPE_I32 || tk->nb[0] != sizeof(int32_t) || tk->ne[1] != n_tps || tk->ne[2] != n_stream || tk->ne[3] != 1) {
        res.status = GGML_QSA_H12_ERROR_MASK_MISMATCH;
        res.why    = "top_k shape/type";
        return res;
    }
    if (mask->type != GGML_TYPE_F16 || mask->nb[0] != sizeof(ggml_fp16_t) || mask->ne[0] != n_kv || mask->ne[1] < n_tps ||
            mask->ne[2] != 1 || mask->ne[3] <= 0 || n_stream % mask->ne[3] != 0) {
        res.status = GGML_QSA_H12_ERROR_MASK_MISMATCH;
        res.why    = "base mask shape/type";
        return res;
    }
    if (require_device_mem && (!ggml_qsa_h12_on_device(tk) || !ggml_qsa_h12_on_device(mask))) {
        res.status = GGML_QSA_H12_SKIP_UNSUPPORTED;
        res.why    = "top_k or mask not in device memory";
        return res;
    }
    if (width >= n_kv) {
        res.status = GGML_QSA_H12_SKIP_DENSE_BETTER;
        res.why    = "width >= n_kv (dense is better)";
        return res;
    }
    if ((int64_t) min_kv_ratio * width > n_kv) {
        res.status = GGML_QSA_H12_SKIP_DENSE_BETTER;
        res.why    = "n_kv < GGML_CUDA_QSA_SPARSE_MIN_KV_RATIO * width";
        return res;
    }
    if (max_tokens > 0 && n_tps * n_stream > max_tokens) {
        res.status = GGML_QSA_H12_SKIP_DENSE_BETTER;
        res.why    = "GGML_CUDA_QSA_SPARSE_MAX_TOKENS";
        return res;
    }

    const int G = (int) (n_head / n_head_kv);
    if (G != 1 && G != 2 && G != 4 && G != 8 && G != 12 && G != 16) {
        res.status = GGML_QSA_H12_SKIP_UNSUPPORTED;
        res.why    = "unsupported GQA group size";
        return res;
    }

    res.status          = GGML_QSA_H12_FUSE;
    res.top_k           = tk;
    res.mask            = mask;
    res.fused_topk_mask = m.fused_topk_mask;
    res.why             = m.fused_topk_mask ? "fused_topk_mask" : "classic_set_rows";
    return res;
}

// Loud fold guard: aborts immediately if a Q38FN QSA node fails H12 fusion (slot-4 clobber,
// mask mismatch, or unexpected fallback) instead of silently falling back to dense FA.
static inline ggml_qsa_h12_plan_result ggml_qsa_h12_assert_fused(
        const ggml_tensor * dst,
        int                 min_kv_ratio,
        int                 max_tokens,
        bool                require_device_mem) {
    const ggml_qsa_h12_plan_result res = ggml_qsa_h12_plan(dst, min_kv_ratio, max_tokens, require_device_mem);
    if (res.status != GGML_QSA_H12_FUSE) {
        GGML_ABORT("FOLD-GUARD-H12: QSA node '%s' failed H12 fusion (status=%d, op_params[4]=%d, op_params[5]=%d): %s",
                   dst ? dst->name : "(null)", (int) res.status, res.n_kv_max, res.n_seq,
                   res.why ? res.why : "unknown");
    }
    return res;
}

static inline bool ggml_qsa_sigmoid_w32f_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_HIP_QSA_SIGMOID_W32F");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled;
}

// Match the W28F gate tail without extending any input lifetime past its original use.
static inline int ggml_qsa_sigmoid_match(const ggml_cgraph * graph, int i) {
    if (i < 0 || i + 4 >= graph->n_nodes) return 0;
    const ggml_tensor * fa = graph->nodes[i];
    int n = 5;
    if (graph->nodes[i + 2]->op == GGML_OP_VIEW) n = 6;
    if (i + n > graph->n_nodes) return 0;
    const int idxs[] = { i, i + 1, i + n - 3, i + n - 2, i + n - 1 };
    const ggml_op ops[] = { GGML_OP_FLASH_ATTN_EXT, GGML_OP_RESHAPE, GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL };
    const int output = i + n - 1;
    if (!ggml_can_fuse_subgraph_ext(graph, idxs, 5, ops, &output, 1)) return 0;
    const ggml_tensor * resh  = graph->nodes[i + 1];
    const ggml_tensor * cont  = graph->nodes[i + n - 3];
    const ggml_tensor * unary = graph->nodes[i + n - 2];
    const ggml_tensor * mul   = graph->nodes[output];
    const ggml_tensor * gate  = cont->src[0];
    if (!fa->src[0] || !fa->src[5] || !fa->src[6] || !gate ||
            resh->src[0] != fa || unary->src[0] != cont ||
            ggml_get_unary_op(unary) != GGML_UNARY_OP_SIGMOID ||
            !((mul->src[0] == resh && mul->src[1] == unary) ||
              (mul->src[1] == resh && mul->src[0] == unary)) ||
            (n == 6 && gate != graph->nodes[i + 2])) return 0;
    if (fa->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(fa) || !ggml_is_contiguous(mul) ||
            gate->nb[0] != sizeof(float) || gate->ne[3] != 1 ||
            gate->nb[1] % sizeof(float) || gate->nb[2] % sizeof(float) ||
            gate->ne[0] != fa->ne[0] || gate->ne[1] != fa->ne[1] ||
            gate->ne[2] != fa->ne[2]*fa->ne[3] ||
            ggml_nelements(mul) != ggml_nelements(fa) || ggml_nelements(gate) != ggml_nelements(fa) ||
            !gate->data || !mul->data || (uintptr_t) mul->data % 16) return 0;

    // Include view_src edges and the optional gate VIEW in the external-consumer guard.
    for (int j = 0; j < graph->n_nodes; ++j) {
        const ggml_tensor * user = graph->nodes[j];
        if (j >= i && j < i + n) continue;
        for (int k = i; k < output; ++k) {
            const ggml_tensor * t = graph->nodes[k];
            if (t->flags & GGML_TENSOR_FLAG_OUTPUT) return 0;
            if (user->view_src == t) return 0;
            for (const ggml_tensor * src : user->src) if (src == t) return 0;
        }
    }
    if (n == 6 && (gate->flags & GGML_TENSOR_FLAG_OUTPUT)) return 0;

    const auto disjoint = [mul](const ggml_tensor * src) {
        if (!src || !src->data) return src == nullptr;
        const uintptr_t a = (uintptr_t) mul->data, b = (uintptr_t) src->data;
        return a + ggml_nbytes(mul) <= b || b + ggml_nbytes(src) <= a;
    };
    if (!disjoint(gate)) return 0;
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        if (s != 3 && !disjoint(fa->src[s])) return 0; // sparse FA never reads the dense mask
    }

    // The gate VIEW may follow FA, but its storage producer must already have executed.
    const ggml_tensor * ready = gate;
    while (ready && (ready->op == GGML_OP_VIEW || ready->op == GGML_OP_RESHAPE)) ready = ready->src[0];
    for (int j = i; j < graph->n_nodes; ++j) if (graph->nodes[j] == ready) return 0;
    return n;
}
