#pragma once

// EVL-02 INK2-MI210-300TPS: Host-only graph planner for fusing Inkling-2 / Inkling-2-Loop
// micro-kernel chains on MI210 (gfx90a) and CUDA/HIP backends:
//
//   1. INK2_FUSE_SITU:            LLM_FFN_SITU (2x CONT + 2x softcap + SIGMOID + 2x MUL -> 1 launch)
//   2. INK2_FUSE_CLIP:            clip() (+ optional * tau) (7-9 ops -> 1 launch)
//   3. INK2_FUSE_REL_BIAS_FA_MASK: [optional r_clip (+ *tau)] + PAD + MUL_MAT + SUB(sinks)
//                                  + CONT(PERMUTE) + GET_ROWS + CONT(PERMUTE) + [CAST] + ADD + CAST_F16 -> 1 launch
//   4. INK2_FUSE_CONVOLVE:        [optional direct state read (ns==1)] + CONCAT + K_roll x CPY(state)
//                                  + SSM_CONV + [optional dynamic 4-lag conv] + ADD(cur) + SCALE
//                                  + [optional ADD(residual) | CLIP(k) [+ KV SET_ROWS] | RMS_NORM(v) [+ KV SET_ROWS]] -> 1 launch
//   5. INK2_FUSE_MIX:             M-way CONCAT + RMS_NORM + REPEAT(query) + MUL_MAT + SOFT_MAX
//                                  + CONT(TRANSPOSE) + MUL_MAT + [optional 1x or 3x RMS_NORM+MUL(gamma)] -> 1 launch
//   6. INK2_FUSE_CONTROL / _3X:   [optional CONT(cur/msg)] + 2x RMS_NORM + CONCAT + MUL_MAT(down)
//                                  + MUL_MAT(gain)+TANH + MUL_MAT(forget)+TANH + gated_mix
//                                  (2 launches per control, or 2 batched launches for 3x Q/K/V controls)
//   7. INK2_FUSE_RMS_NORM_3X:     3 independent consecutive RMS_NORM+MUL(gamma) pairs -> 1 batched launch
//
// Host-only C++ so the planner, C7R buffer-lifetime guard, and exact launch-count reduction
// can be unit-tested on CPU without executing any GPU code.

#include "ggml.h"
#include "ggml-backend.h"
#include "../ggml-impl.h"
#include "plan-index.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#define INK2_FUSE_MAX_MIX_STATES   8
#define INK2_FUSE_MAX_MIX_QUERIES  8
#define INK2_FUSE_MAX_CONV_KERNEL  8
#define INK2_FUSE_MAX_CONV_ROLL   16

enum ggml_cuda_ink2_kind {
    INK2_FUSE_NONE = 0,
    INK2_FUSE_SITU = 1,
    INK2_FUSE_CLIP = 2,
    INK2_FUSE_REL_BIAS_FA_MASK = 3,
    INK2_FUSE_CONVOLVE = 4,
    INK2_FUSE_MIX = 5,
    INK2_FUSE_CONTROL = 6,
    INK2_FUSE_CONTROL_3X = 7,
    INK2_FUSE_RMS_NORM_3X = 8,
};

enum ggml_cuda_ink2_conv_post {
    INK2_CONV_POST_NONE = 0,
    INK2_CONV_POST_ADD_RES = 1,
    INK2_CONV_POST_CLIP = 2,
    INK2_CONV_POST_RMS_NORM = 3,
};

struct ggml_cuda_ink2_ctrl_item {
    const ggml_tensor * cur       = nullptr; // [E, T] F32 (may be strided along dim 1)
    const ggml_tensor * msg       = nullptr; // [E, T] F32 (may be strided along dim 1)
    const ggml_tensor * w_down    = nullptr; // [2*E, R] F32 contiguous
    const ggml_tensor * w_gain    = nullptr; // [R, E] F32 contiguous
    const ggml_tensor * w_forget  = nullptr; // [R, E] F32 contiguous
    ggml_tensor *       gate_buf  = nullptr; // [R, T] F32 contiguous (existing gallocr buffer!)
    ggml_tensor *       dst       = nullptr; // [E, T] F32 contiguous
    float               rms_eps   = 1e-6f;
};

struct ggml_cuda_ink2_anchor {
    ggml_cuda_ink2_kind kind = INK2_FUSE_NONE;
    ggml_tensor *       dst  = nullptr; // primary anchor node in cgraph

    // All non-anchor output buffers written by this fused op (state cells, 3x outputs, etc.)
    std::vector<const ggml_tensor *> extra_writes;
    // External inputs that must stay live until dst completes (#27301 add_alloc_dep + C7R)
    std::vector<ggml_tensor *>       keep_live;
    // All elided nodes belonging to this anchor (excluding dst itself)
    std::vector<const ggml_tensor *> elided;
    int                              min_pos = -1;
    int                              anchor_pos = -1;

    // ---- SITU ----
    const ggml_tensor * situ_gate = nullptr;
    const ggml_tensor * situ_up   = nullptr;
    float situ_beta = 4.0f;
    float situ_lb   = 0.0f;

    // ---- CLIP ----
    const ggml_tensor * clip_in    = nullptr;
    const ggml_tensor * clip_scale = nullptr;
    const ggml_tensor * clip_tau   = nullptr;
    float clip_eps   = 1e-6f;
    float clip_thr   = 1.0f;
    float clip_cmin  = 0.0f;
    float clip_cmax  = 1.0f;

    // ---- REL_BIAS_FA_MASK ----
    const ggml_tensor * rb_rel_bias  = nullptr; // [nr, extent] F32 contiguous
    const ggml_tensor * rb_r         = nullptr; // [nr, nh, T] F32 contiguous (pre-clip if rb_fuse_r_clip)
    const ggml_tensor * rb_sinks     = nullptr; // [nh, T] F32 contiguous
    const ggml_tensor * rb_distances = nullptr; // [n_kv, T] I32 contiguous
    const ggml_tensor * rb_mask      = nullptr; // [n_kv, n_tps, 1, streams] F16 or F32
    bool                rb_fuse_r_clip = false;
    const ggml_tensor * rb_r_scale   = nullptr;
    const ggml_tensor * rb_r_tau     = nullptr;
    float rb_r_eps = 1e-6f, rb_r_thr = 1.0f, rb_r_cmin = 0.0f, rb_r_cmax = 1.0f;

    // ---- CONVOLVE ----
    const ggml_tensor * conv_cur     = nullptr; // [C, nt*ns] F32 contiguous
    const ggml_tensor * conv_past    = nullptr; // view_3d [K-1, C, ns] F32
    const ggml_tensor * conv_weight  = nullptr; // [K, C] F32 contiguous
    const ggml_tensor * conv_dynamic = nullptr; // [K*heads, nt*ns] F32 contiguous (or nullptr)
    const ggml_tensor * conv_res     = nullptr; // [C, nt*ns] F32 contiguous (if POST_ADD_RES)
    // Optional direct state read (eliding rs_state GET_ROWS when ns == 1)
    const ggml_tensor * conv_rs_get_rows = nullptr;
    const ggml_tensor * conv_state_buf   = nullptr; // raw state buffer for direct read
    const ggml_tensor * conv_rs_idxs     = nullptr; // I32 [ns]
    int64_t             conv_state_off_f = 0;       // float offset within a state row
    int                 conv_kernel      = 4;
    int                 conv_nt          = 1;
    int                 conv_ns          = 1;
    int                 conv_dyn_heads   = 0;
    float               conv_scale       = 1.0f;
    // State rollback copies (verified linear slot layout: slot k at cell_slot0 + k*slot_stride, s_idx = max(0, nt - k))
    int                 conv_n_roll        = 0;
    const ggml_tensor * conv_cell_slot0    = nullptr;
    int64_t             conv_slot_stride_f = 0;
    std::array<const ggml_tensor *, INK2_FUSE_MAX_CONV_ROLL> conv_cells{};
    std::array<int,                 INK2_FUSE_MAX_CONV_ROLL> conv_s_idx{};
    // Optional post-op
    ggml_cuda_ink2_conv_post conv_post = INK2_CONV_POST_NONE;
    int   conv_post_hd   = 0;
    float conv_post_eps  = 1e-6f;
    float conv_post_thr  = 1.0f;
    float conv_post_cmin = 0.0f;
    float conv_post_cmax = 1.0f;
    // Optional KV SET_ROWS fused into K-clip or V-rms_norm
    bool                conv_kv_set_rows = false;
    ggml_tensor *       conv_kv_dst      = nullptr; // SET_ROWS node (target KV cache)
    const ggml_tensor * conv_kv_idxs     = nullptr; // I64/I32 row indices [T]

    // ---- MIX ----
    int mix_M = 0;
    int mix_Q = 0;
    std::array<const ggml_tensor *, INK2_FUSE_MAX_MIX_STATES> mix_states{};
    const ggml_tensor * mix_query    = nullptr; // [E, Q] F32/F16/BF16
    float mix_rms_eps = 1e-6f;
    float mix_sm_scale = 1.0f;
    bool  mix_has_norm = false;
    int   mix_n_norm_outs = 0; // 1 or 3
    float mix_norm_eps = 1e-6f;
    std::array<const ggml_tensor *, 3> mix_norm_gamma{};
    std::array<ggml_tensor *,       3> mix_norm_dst{};

    // ---- CONTROL / CONTROL_3X ----
    int ctrl_count = 0; // 1 or 3
    std::array<ggml_cuda_ink2_ctrl_item, 3> ctrl{};

    // ---- RMS_NORM_3X ----
    std::array<const ggml_tensor *, 3> rn3_x{};
    std::array<const ggml_tensor *, 3> rn3_gamma{};
    std::array<ggml_tensor *,       3> rn3_dst{};
    float rn3_eps = 1e-6f;
};

struct ggml_cuda_ink2_plan {
    std::unordered_set<const ggml_tensor *>                  skip;
    std::unordered_map<const ggml_tensor *, ggml_cuda_ink2_anchor> anchors;
    int n_unsafe = 0;
    // Per-kind telemetry for diagnostics and unit tests
    int n_situ = 0, n_clip = 0, n_rel_bias = 0, n_convolve = 0;
    int n_mix = 0, n_control = 0, n_control_3x = 0, n_rms_norm_3x = 0;
    int n_conv_post_res = 0, n_conv_post_clip = 0, n_conv_post_norm = 0, n_conv_kv_set = 0;
    int n_conv_rs_elided = 0, n_rb_r_clip = 0, n_mix_norm_fused = 0;
};

namespace ggml_ink2_plan_detail {

// Wave 32B-2: the planner context is the flat ggml_plan_index, built on first use: on graphs without Inkling-2
// patterns (every qwen4exp graph) the matchers reject on op codes alone and nothing is ever hashed. The three adaptors
// keep the find() / end() / at() / count() vocabulary the matchers are written in.
struct plan_ctx {
    const ggml_cgraph * graph = nullptr;
    mutable bool        indexed = false;

    explicit plan_ctx(const ggml_cgraph * g) : graph(g), pos{ this }, consumers{ this } {}
    plan_ctx(const plan_ctx &) = delete;
    plan_ctx & operator=(const plan_ctx &) = delete;

    ggml_plan_index & ix() const {
        ggml_plan_index & x = ggml_plan_index::scratch();
        if (!indexed) {
            x.build(graph, /*with_edges=*/true);
            indexed = true;
        }
        return x;
    }

    template <typename V> struct result {
        bool ok;
        V    second;
        const result * operator->() const { return this; }
        bool operator==(const result & o) const { return ok == o.ok; }  // only ever compared with end()
        bool operator!=(const result & o) const { return ok != o.ok; }
    };

    // consumers of a tensor inside this split, in graph order, one entry per src reference, self references excluded
    struct user_list {
        const ggml_plan_index * ix;
        int head;
        int n;
        struct iterator {
            const ggml_plan_index * ix;
            int k;
            const ggml_tensor * operator*() const { return ix->graph->nodes[ix->edges[k].node]; }
            iterator & operator++() { k = ix->edges[k].next; return *this; }
            bool operator!=(const iterator & o) const { return k != o.k; }
        };
        iterator begin() const { return { ix, head }; }
        iterator end()   const { return { ix, -1 }; }
        size_t   size()  const { return (size_t) n; }
        const ggml_tensor * front() const { return *begin(); }
    };

    struct pos_map {
        const plan_ctx * c;
        result<int> find(const ggml_tensor * t) const { const int p = c->ix().pos(t); return { p >= 0, p }; }
        result<int> end() const { return { false, -1 }; }
        size_t count(const ggml_tensor * t) const { return c->ix().pos(t) >= 0; }
        int at(const ggml_tensor * t) const {
            const int p = c->ix().pos(t);
            GGML_ASSERT(p >= 0);
            return p;
        }
    } pos;

    struct consumer_map {
        const plan_ctx * c;
        result<user_list> find(const ggml_tensor * t) const {
            const ggml_plan_index &       x = c->ix();
            const ggml_plan_index::info * e = x.get(t);
            if (!e || e->head < 0) return end();
            return { true, { &x, e->head, e->uses - e->self_uses } };
        }
        result<user_list> end() const { return { false, { nullptr, -1, 0 } }; }
    } consumers;
};

// nodes already owned by an anchor (info::mark bit 0); empty until the first commit, which implies a built index
struct claim_set {
    const plan_ctx & ctx;
    bool any = false;
    size_t count(const ggml_tensor * t) const {
        if (!any) return 0;
        const ggml_plan_index::info * e = ctx.ix().get(t);
        return e && (e->mark & 1);
    }
    void insert(const ggml_tensor * t) {
        ggml_plan_index & x = ctx.ix();
        const int p = x.pos(t);
        GGML_ASSERT(p >= 0);  // verify_chain_closed: anchors and elided nodes are nodes of this split
        x.infos[p].mark |= 1;
        any = true;
    }
};

inline int global_uses(const ggml_cgraph * g, const ggml_tensor * t) {
    if (!g || !t || !g->use_counts || !g->visited_hash_set.keys || !g->visited_hash_set.used) {
        return -1;
    }
    const size_t h = ggml_hash_find(&g->visited_hash_set, t);
    if (h == GGML_HASHSET_FULL || !ggml_bitset_get(g->visited_hash_set.used, h) || g->visited_hash_set.keys[h] != t) {
        return -1;
    }
    return g->use_counts[h];
}

inline bool f32c(const ggml_tensor * t) {
    return t != nullptr && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
}

inline bool is_unary(const ggml_tensor * t, ggml_unary_op op) {
    return t != nullptr && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == op;
}

inline bool is_cast_op(const ggml_tensor * t) {
    return t != nullptr && t->op == GGML_OP_CPY && t->src[1] == t;
}

inline bool is_reshape_or_view(const ggml_tensor * t) {
    return t != nullptr && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW);
}

inline const ggml_tensor * strip_reshape(const ggml_tensor * t, std::vector<const ggml_tensor *> & chain) {
    while (t != nullptr && t->op == GGML_OP_RESHAPE && t->src[0] != nullptr) {
        chain.push_back(t);
        t = t->src[0];
    }
    return t;
}

// Verify every node in `internal` (which MUST NOT include external inputs or final outputs of the fusion)
// is in this split, not flagged OUTPUT, not already claimed by another anchor, and ALL its graph uses
// come exclusively from nodes in `all_chain` (where `all_chain` = `internal` U `anchor_outputs`).
inline bool verify_chain_closed(
        const plan_ctx & ctx,
        const std::vector<const ggml_tensor *> & internal,
        const std::vector<const ggml_tensor *> & all_chain,
        const claim_set & claimed) {
    ggml_plan_index & ix = ctx.ix();
    for (const ggml_tensor * n : all_chain) {
        if (!n || ix.pos(n) < 0 || claimed.count(n)) {
            return false;
        }
    }

    // info::count = src references from the (distinct) chain nodes, info::mark bit 1 = chain node already counted.
    // Both are reset before returning. `internal` is a subset of `all_chain`, so only nodes need counting.
    for (const ggml_tensor * n : all_chain) {
        ggml_plan_index::info & e = ix.infos[ix.pos(n)];
        if (e.mark & 2) {
            continue;
        }
        e.mark |= 2;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const int p = n->src[s] != nullptr ? ix.pos(n->src[s]) : -1;
            if (p >= 0) {
                ix.infos[p].count++;
            }
        }
    }
    bool ok = true;
    for (const ggml_tensor * v : internal) {
        if ((v->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            ok = false;
            break;
        }
        const int gu = global_uses(ctx.graph, v);
        const ggml_plan_index::info * e = ix.get(v);
        if (gu < 0 || (e ? e->count : 0) != gu) {
            ok = false;
            break;
        }
    }
    for (const ggml_tensor * n : all_chain) {
        ix.infos[ix.pos(n)].mark &= ~2;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const int p = n->src[s] != nullptr ? ix.pos(n->src[s]) : -1;
            if (p >= 0) {
                ix.infos[p].count = 0;
            }
        }
    }
    return ok;
}

inline bool is_gallocr_managed_keep_live(const ggml_tensor * p) {
    if (!p) {
        return false;
    }
    if (p->op != GGML_OP_NONE) {
        return true;
    }
    // GGML_OP_NONE: static weights & persistent KV/recurrent caches live in pre-allocated non-compute buffers
    // and never need gallocr alloc_deps; however, ggml_backend_sched split-input copies (e.g. ROCm0#s_copy_main#0,
    // ROCm0#distances#0, ROCm0#attn_inp_kq_mask#0, ROCm0#k_idxs#0) ALSO have op == GGML_OP_NONE and flags == 0
    // (when n_copies == 1), with buffer == nullptr during graph_optimize and COMPUTE buffer after gallocr!
    // Dropping them lets gallocr free and overwrite split-input copies (e.g. rs_idxs) before fused anchors run.
    if ((p->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT)) != 0) {
        return false;
    }
    if (p->buffer == nullptr) {
        return p->data == nullptr;
    }
    return ggml_backend_buffer_get_usage(p->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE;
}

inline void add_unique_keep_live(std::vector<ggml_tensor *> & kl, const ggml_tensor * t) {
    if (!t) {
        return;
    }
    auto push = [&](const ggml_tensor * p) {
        if (!is_gallocr_managed_keep_live(p)) {
            return;
        }
        for (const ggml_tensor * existing : kl) {
            if (existing == p) {
                return;
            }
        }
        kl.push_back(const_cast<ggml_tensor *>(p));
    };
    // Walk full view_src chain so gallocr tracks both views and their owning root tensor (including split copies).
    for (const ggml_tensor * cur = t; cur != nullptr; cur = cur->view_src) {
        push(cur);
        if (cur->view_src == cur) {
            break;
        }
    }
}

inline bool ns_slice_c7r_enabled() {
    const char * e = std::getenv("GGML_CUDA_INK2_FUSE_NS_SLICE");
    return e == nullptr || std::atoi(e) != 0; // INK2-V3: default ON (=0 reverts to bounding-box C7R)
}

inline const ggml_tensor * view_root_tensor(const ggml_tensor * t) {
    if (!t) {
        return nullptr;
    }
    while (t->view_src && t->view_src != t) {
        t = t->view_src;
    }
    return t;
}

// True when `a` and `b` are 3D strided F32 conv-state slices [3, C, ns] into the SAME
// recurrent state tensor (`row_size = nb[2]`) covering strictly disjoint channel ranges
// within every row (e.g. k_conv at [0, kv) vs v_conv at [kv, 2*kv) at ns >= 2).
// Without this check, contiguous ggml_nbytes() bounding boxes span (ns-1)*row_size + 3*C*4
// and falsely overlap at ns >= 2, causing C7R to unfuse all 96 k/v convs on np >= 2!
inline bool conv_cells_disjoint_slices(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32) {
        return false;
    }
    if (!a->view_src || !b->view_src) {
        return false;
    }
    const ggml_tensor * ra = view_root_tensor(a);
    const ggml_tensor * rb = view_root_tensor(b);
    if (!ra || ra != rb || !a->data || !b->data || !ra->data) {
        return false;
    }
    if (a->ne[0] != 3 || b->ne[0] != 3 || a->ne[3] != 1 || b->ne[3] != 1) {
        return false;
    }
    if (a->nb[0] != sizeof(float) || b->nb[0] != sizeof(float) ||
        a->nb[1] != 3 * sizeof(float) || b->nb[1] != 3 * sizeof(float)) {
        return false;
    }
    const size_t row_size = a->nb[2];
    if (row_size == 0 || b->nb[2] != row_size) {
        return false;
    }
    const uintptr_t base = (uintptr_t) ra->data;
    const uintptr_t pa   = (uintptr_t) a->data;
    const uintptr_t pb   = (uintptr_t) b->data;
    if (pa < base || pb < base) {
        return false;
    }
    const size_t a_span = (size_t) a->ne[1] * a->nb[1];
    const size_t b_span = (size_t) b->ne[1] * b->nb[1];
    const size_t a_off  = (size_t) (pa - base) % row_size;
    const size_t b_off  = (size_t) (pb - base) % row_size;
    if (a_span == 0 || b_span == 0 || a_off + a_span > row_size || b_off + b_span > row_size) {
        return false;
    }
    return (a_off + a_span <= b_off) || (b_off + b_span <= a_off);
}

inline bool ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || !a->data || !b->data) {
        return false;
    }
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t b0 = (uintptr_t) b->data;
    const size_t sa = ggml_nbytes(a);
    const size_t sb = ggml_nbytes(b);
    const uintptr_t a1 = a0 + sa;
    const uintptr_t b1 = b0 + sb;
    return (b0 <= a0 && a0 < b1) || (a0 <= b0 && b0 < a1);
}

inline bool ranges_overlap_conv_aware(const ggml_tensor * a, const ggml_tensor * b, bool allow_ns_slice) {
    if (!ranges_overlap(a, b)) {
        return false;
    }
    if (allow_ns_slice && conv_cells_disjoint_slices(a, b)) {
        return false;
    }
    return true;
}

inline bool is_noop_node(const ggml_tensor * n) {
    return !n || n->op == GGML_OP_NONE || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_VIEW ||
           n->op == GGML_OP_PERMUTE || n->op == GGML_OP_TRANSPOSE;
}

// ====================================================================================================
// 1. INK2_FUSE_SITU
// ====================================================================================================
inline bool try_match_situ(
        const plan_ctx & ctx, ggml_tensor * mul_final,
        const claim_set & claimed,
        ggml_cuda_ink2_anchor & out) {
    if (mul_final->op != GGML_OP_MUL || !f32c(mul_final) || mul_final->ne[3] != 1) {
        return false;
    }
    // mul_final = MUL(act, up_val)
    const ggml_tensor * act = mul_final->src[0];
    const ggml_tensor * upv = mul_final->src[1];
    if (!act || !upv || act->op != GGML_OP_MUL || !f32c(act) || !f32c(upv)) {
        return false;
    }
    if (!ggml_are_same_shape(act, mul_final) || !ggml_are_same_shape(upv, mul_final)) {
        return false;
    }
    // act = MUL(g_softcap, sigmoid(g_c))
    const ggml_tensor * g_sc2 = act->src[0];
    const ggml_tensor * g_sig = act->src[1];
    if (!g_sc2 || !g_sig || g_sc2->op != GGML_OP_SCALE || !is_unary(g_sig, GGML_UNARY_OP_SIGMOID)) {
        return false;
    }
    const ggml_tensor * g_tanh = g_sc2->src[0];
    if (!is_unary(g_tanh, GGML_UNARY_OP_TANH)) {
        return false;
    }
    const ggml_tensor * g_sc1 = g_tanh->src[0];
    if (!g_sc1 || g_sc1->op != GGML_OP_SCALE) {
        return false;
    }
    const ggml_tensor * g_c = g_sc1->src[0];
    if (!g_c || g_sig->src[0] != g_c) {
        return false;
    }
    const float beta     = ggml_get_op_params_f32(g_sc2, 0);
    const float b2       = ggml_get_op_params_f32(g_sc2, 1);
    const float inv_beta = ggml_get_op_params_f32(g_sc1, 0);
    const float b1       = ggml_get_op_params_f32(g_sc1, 1);
    if (beta <= 0.0f || b1 != 0.0f || b2 != 0.0f || fabsf(inv_beta * beta - 1.0f) > 1e-4f) {
        return false;
    }

    std::vector<const ggml_tensor *> internal = { act, g_sc2, g_tanh, g_sc1, g_sig };
    const ggml_tensor * gate_in = g_c;
    if (g_c->op == GGML_OP_CONT && g_c->src[0] != nullptr && g_c->src[0]->type == GGML_TYPE_F32 &&
        g_c->src[0]->nb[0] == sizeof(float) && ggml_are_same_shape(g_c->src[0], mul_final)) {
        internal.push_back(g_c);
        gate_in = g_c->src[0];
        if (gate_in->op == GGML_OP_VIEW) {
            // view itself stays non-elided or elided only if single-use; reading gate_in directly works either way
        }
    } else if (gate_in->type != GGML_TYPE_F32 || gate_in->nb[0] != sizeof(float)) {
        return false;
    }

    // Optional softcap on up
    float lb = 0.0f;
    const ggml_tensor * up_in = upv;
    if (upv->op == GGML_OP_SCALE && is_unary(upv->src[0], GGML_UNARY_OP_TANH) &&
        upv->src[0]->src[0] != nullptr && upv->src[0]->src[0]->op == GGML_OP_SCALE) {
        const ggml_tensor * u_sc2  = upv;
        const ggml_tensor * u_tanh = u_sc2->src[0];
        const ggml_tensor * u_sc1  = u_tanh->src[0];
        const ggml_tensor * u_c    = u_sc1->src[0];
        const float lb_v     = ggml_get_op_params_f32(u_sc2, 0);
        const float ub2      = ggml_get_op_params_f32(u_sc2, 1);
        const float inv_lb_v = ggml_get_op_params_f32(u_sc1, 0);
        const float ub1      = ggml_get_op_params_f32(u_sc1, 1);
        if (u_c && lb_v > 0.0f && ub1 == 0.0f && ub2 == 0.0f && fabsf(inv_lb_v * lb_v - 1.0f) <= 1e-4f) {
            lb = lb_v;
            internal.push_back(u_sc2);
            internal.push_back(u_tanh);
            internal.push_back(u_sc1);
            up_in = u_c;
            if (u_c->op == GGML_OP_CONT && u_c->src[0] != nullptr && u_c->src[0]->type == GGML_TYPE_F32 &&
                u_c->src[0]->nb[0] == sizeof(float) && ggml_are_same_shape(u_c->src[0], mul_final)) {
                internal.push_back(u_c);
                up_in = u_c->src[0];
            }
        }
    }
    if (!up_in || up_in->type != GGML_TYPE_F32 || up_in->nb[0] != sizeof(float) ||
        (gate_in->nb[1] % sizeof(float)) != 0 || (gate_in->nb[2] % sizeof(float)) != 0 ||
        (up_in->nb[1] % sizeof(float)) != 0 || (up_in->nb[2] % sizeof(float)) != 0 ||
        !ggml_are_same_shape(up_in, mul_final)) {
        return false;
    }

    std::vector<const ggml_tensor *> all_chain = internal;
    all_chain.push_back(mul_final);
    if (!verify_chain_closed(ctx, internal, all_chain, claimed)) {
        return false;
    }

    out = ggml_cuda_ink2_anchor{};
    out.kind      = INK2_FUSE_SITU;
    out.dst       = mul_final;
    out.situ_gate = gate_in;
    out.situ_up   = up_in;
    out.situ_beta = beta;
    out.situ_lb   = lb;
    out.elided    = internal;
    add_unique_keep_live(out.keep_live, gate_in);
    add_unique_keep_live(out.keep_live, up_in);
    return true;
}

// ====================================================================================================
// 2. INK2_FUSE_CLIP (+ optional trailing * tau)
// ====================================================================================================
struct clip_match_raw {
    const ggml_tensor * in    = nullptr;
    const ggml_tensor * scale = nullptr;
    const ggml_tensor * tau   = nullptr;
    ggml_tensor *       dst   = nullptr;
    float eps = 1e-6f, thr = 1.0f, cmin = 0.0f, cmax = 1.0f;
    std::vector<const ggml_tensor *> internal; // excludes dst
};

inline bool match_clip_core(
        const plan_ctx & ctx, ggml_tensor * mul_out,
        const claim_set & claimed,
        clip_match_raw & cm) {
    if (mul_out->op != GGML_OP_MUL || !f32c(mul_out) || mul_out->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * x1  = mul_out->src[0];
    const ggml_tensor * clp = mul_out->src[1];
    if (!x1 || !clp || clp->op != GGML_OP_CLAMP || !f32c(x1)) {
        return false;
    }
    const ggml_tensor * fac  = clp->src[0];
    if (!fac || fac->op != GGML_OP_DIV) {
        return false;
    }
    const ggml_tensor * thr_n = fac->src[0];
    const ggml_tensor * norm  = fac->src[1];
    if (!thr_n || !norm || thr_n->op != GGML_OP_FILL || thr_n->src[0] != norm || norm->op != GGML_OP_SCALE) {
        return false;
    }
    if (ggml_get_op_params_f32(norm, 0) != 1.0f) {
        return false;
    }
    const ggml_tensor * rt  = norm->src[0];
    if (!rt || rt->op != GGML_OP_SQRT) {
        return false;
    }
    const ggml_tensor * sr  = rt->src[0];
    if (!sr || sr->op != GGML_OP_SUM_ROWS) {
        return false;
    }
    const ggml_tensor * sqr = sr->src[0];
    if (!sqr || sqr->op != GGML_OP_SQR || sqr->src[0] != x1) {
        return false;
    }
    if (x1->ne[0] <= 0 || x1->ne[0] > 4096) {
        return false;
    }

    std::vector<const ggml_tensor *> internal = { clp, fac, thr_n, norm, rt, sr, sqr };
    const ggml_tensor * x0    = x1;
    const ggml_tensor * scale = nullptr;

    // Optional leading scale multiply: cur = ggml_mul(ctx0, cur, scale) where scale is [D, H, 1, 1]
    if (x1->op == GGML_OP_MUL && x1->src[0] != nullptr && x1->src[1] != nullptr &&
        f32c(x1->src[0]) && f32c(x1->src[1]) &&
        ggml_are_same_shape(x1->src[0], x1) &&
        x1->src[1]->ne[0] == x1->ne[0] && x1->src[1]->ne[1] == x1->ne[1] &&
        x1->src[1]->ne[2] == 1 && x1->src[1]->ne[3] == 1) {
        // Test if x1 is closed inside this chain (used only by sqr and mul_out)
        std::vector<const ggml_tensor *> try_int = internal;
        try_int.push_back(x1);
        std::vector<const ggml_tensor *> try_all = try_int;
        try_all.push_back(mul_out);
        if (verify_chain_closed(ctx, try_int, try_all, claimed)) {
            internal = try_int;
            x0       = x1->src[0];
            scale    = x1->src[1];
        }
    }

    std::vector<const ggml_tensor *> all_chain = internal;
    all_chain.push_back(mul_out);
    if (!verify_chain_closed(ctx, internal, all_chain, claimed)) {
        return false;
    }

    cm.in       = x0;
    cm.scale    = scale;
    cm.tau      = nullptr;
    cm.dst      = mul_out;
    cm.eps      = ggml_get_op_params_f32(norm, 1);
    cm.thr      = ggml_get_op_params_f32(thr_n, 0);
    cm.cmin     = ggml_get_op_params_f32(clp, 0);
    cm.cmax     = ggml_get_op_params_f32(clp, 1);
    cm.internal = internal;

    // Optional trailing * tau: tau is [1, 1, T, 1] F32 contiguous
    auto cit = ctx.consumers.find(mul_out);
    if (cit != ctx.consumers.end() && cit->second.size() == 1) {
        const ggml_tensor * u = cit->second.front();
        if (u && u->op == GGML_OP_MUL && f32c(u) && ggml_are_same_shape(u, mul_out) && !claimed.count(u)) {
            const ggml_tensor * other = (u->src[0] == mul_out) ? u->src[1] : (u->src[1] == mul_out ? u->src[0] : nullptr);
            if (other && f32c(other) && other->ne[0] == 1 && other->ne[1] == 1 &&
                other->ne[2] == mul_out->ne[2] && other->ne[3] == 1) {
                std::vector<const ggml_tensor *> ext_int = cm.internal;
                ext_int.push_back(mul_out);
                std::vector<const ggml_tensor *> ext_all = ext_int;
                ext_all.push_back(u);
                if (verify_chain_closed(ctx, ext_int, ext_all, claimed)) {
                    cm.internal = ext_int;
                    cm.dst      = const_cast<ggml_tensor *>(u);
                    cm.tau      = other;
                }
            }
        }
    }
    return true;
}

inline bool try_match_clip(
        const plan_ctx & ctx, ggml_tensor * mul_out,
        const claim_set & claimed,
        ggml_cuda_ink2_anchor & out) {
    clip_match_raw cm;
    if (!match_clip_core(ctx, mul_out, claimed, cm)) {
        return false;
    }
    out = ggml_cuda_ink2_anchor{};
    out.kind       = INK2_FUSE_CLIP;
    out.dst        = cm.dst;
    out.clip_in    = cm.in;
    out.clip_scale = cm.scale;
    out.clip_tau   = cm.tau;
    out.clip_eps   = cm.eps;
    out.clip_thr   = cm.thr;
    out.clip_cmin  = cm.cmin;
    out.clip_cmax  = cm.cmax;
    out.elided     = cm.internal;
    add_unique_keep_live(out.keep_live, cm.in);
    add_unique_keep_live(out.keep_live, cm.scale);
    add_unique_keep_live(out.keep_live, cm.tau);
    return true;
}

// ====================================================================================================
// 3. INK2_FUSE_REL_BIAS_FA_MASK (+ optional r_clip absorption; unchunked & chunked SET_ROWS)
// ====================================================================================================
inline bool try_match_rel_bias_fa_mask(
        const plan_ctx & ctx, ggml_tensor * fa_mask,
        const claim_set & claimed,
        ggml_cuda_ink2_anchor & out) {
    const bool is_unchunked = is_cast_op(fa_mask);
    const bool is_chunked   = (fa_mask != nullptr && fa_mask->op == GGML_OP_SET_ROWS);
    if ((!is_unchunked && !is_chunked) || fa_mask->type != GGML_TYPE_F16 || !ggml_is_contiguous(fa_mask)) {
        return false;
    }

    const int64_t n_kv    = fa_mask->ne[0];
    const int64_t n_tps   = fa_mask->ne[1];
    const int64_t nh      = fa_mask->ne[2];
    const int64_t streams = fa_mask->ne[3];
    const int64_t T       = n_tps * streams;
    if (n_kv <= 0 || n_tps <= 0 || nh <= 0 || streams <= 0) {
        return false;
    }

    std::vector<const ggml_tensor *> internal;
    const ggml_tensor * table_p = nullptr;
    const ggml_tensor * dist_n  = nullptr;
    const ggml_tensor * mask_in = nullptr;

    if (is_unchunked) {
        // fa_mask = ggml_cast(ctx0, ggml_add(ctx0, bias, mask_f32), GGML_TYPE_F16)
        const ggml_tensor * add_n = fa_mask->src[0];
        if (!add_n || add_n->op != GGML_OP_ADD || !f32c(add_n)) {
            return false;
        }
        internal.push_back(add_n);

        // Identify bias_p (CONT(PERMUTE(...))) and mask_f32
        const ggml_tensor * bias_p = nullptr;
        const ggml_tensor * mask_s = nullptr;
        for (int side = 0; side < 2; ++side) {
            const ggml_tensor * cand = add_n->src[side];
            if (cand && cand->op == GGML_OP_CONT && cand->src[0] && cand->src[0]->op == GGML_OP_PERMUTE) {
                bias_p = cand;
                mask_s = add_n->src[1 - side];
                break;
            }
        }
        if (!bias_p || !mask_s) {
            return false;
        }

        mask_in = mask_s;
        if (is_cast_op(mask_s) && mask_s->type == GGML_TYPE_F32 && mask_s->src[0] != nullptr &&
            mask_s->src[0]->type == GGML_TYPE_F16) {
            internal.push_back(mask_s);
            mask_in = mask_s->src[0];
        }

        // bias_p = CONT(PERMUTE(RESHAPE_4D(GET_ROWS(table_p, distances)), 2, 0, 1, 3))
        const ggml_tensor * perm2 = bias_p->src[0];
        if (!perm2 || perm2->op != GGML_OP_PERMUTE ||
            ggml_get_op_params_i32(perm2, 0) != 2 || ggml_get_op_params_i32(perm2, 1) != 0 ||
            ggml_get_op_params_i32(perm2, 2) != 1 || ggml_get_op_params_i32(perm2, 3) != 3) {
            return false;
        }
        internal.push_back(bias_p);
        internal.push_back(perm2);
        const ggml_tensor * gr_n = strip_reshape(perm2->src[0], internal);
        if (!gr_n || gr_n->op != GGML_OP_GET_ROWS || !f32c(gr_n)) {
            return false;
        }
        if (gr_n->ne[0] != nh || gr_n->ne[1] != n_kv || gr_n->ne[2] != T || gr_n->ne[3] != 1) {
            return false;
        }
        internal.push_back(gr_n);

        table_p = gr_n->src[0];
        dist_n  = gr_n->src[1];
    } else {
        // Chunked SET_ROWS loop (src/models/inkling2.cpp:453-479 when n_tps > 32):
        // Match ONLY on the final SET_ROWS node (no downstream SET_ROWS consumes it on src[2]).
        // (The loop below requires ADD / VIEW operands on it; checking that first keeps plain F16 KV SET_ROWS index-free.)
        if (!fa_mask->src[0] || fa_mask->src[0]->op != GGML_OP_ADD || !fa_mask->src[1] ||
            fa_mask->src[1]->op != GGML_OP_VIEW) {
            return false;
        }
        auto cit = ctx.consumers.find(fa_mask);
        if (cit != ctx.consumers.end()) {
            for (const ggml_tensor * cons : cit->second) {
                if (cons && cons->op == GGML_OP_SET_ROWS && cons->src[2] == fa_mask) {
                    return false;
                }
            }
        }

        struct rb_chunk_rec {
            const ggml_tensor * sr;
            const ggml_tensor * rows_v;
            const ggml_tensor * bias_chunk;
            const ggml_tensor * pos_chunk;
            const ggml_tensor * mask_chunk;
            int64_t             n;
        };
        std::vector<rb_chunk_rec> chunks;
        const ggml_tensor * self_rows_root = nullptr;
        const ggml_tensor * rel_pos        = nullptr;

        const ggml_tensor * cur_sr = fa_mask;
        while (cur_sr != nullptr && cur_sr->op == GGML_OP_SET_ROWS) {
            if (cur_sr->type != GGML_TYPE_F16 || !ggml_is_contiguous(cur_sr) ||
                cur_sr->ne[0] != n_kv || cur_sr->ne[1] != n_tps ||
                cur_sr->ne[2] != nh   || cur_sr->ne[3] != streams) {
                return false;
            }
            if (cur_sr != fa_mask) {
                internal.push_back(cur_sr);
            }

            const ggml_tensor * cur_b  = cur_sr->src[0];
            const ggml_tensor * rows_v = cur_sr->src[1];
            const ggml_tensor * prev   = cur_sr->src[2];
            if (!cur_b || !rows_v || !prev) {
                return false;
            }
            if (rows_v->op != GGML_OP_VIEW || !rows_v->src[0] ||
                (rows_v->type != GGML_TYPE_I32 && rows_v->type != GGML_TYPE_I64) ||
                rows_v->ne[0] <= 0 || rows_v->ne[1] != 1 || rows_v->ne[2] != 1 || rows_v->ne[3] != 1) {
                return false;
            }
            const ggml_tensor * sr_root = rows_v->src[0];
            if (sr_root->op != GGML_OP_NONE) {
                return false;
            }
            if (!self_rows_root) {
                self_rows_root = sr_root;
            } else if (self_rows_root != sr_root) {
                return false;
            }
            const int64_t n = rows_v->ne[0];

            if (cur_b->op != GGML_OP_ADD || !f32c(cur_b) ||
                cur_b->ne[0] != n_kv || cur_b->ne[1] != n ||
                cur_b->ne[2] != nh   || cur_b->ne[3] != streams) {
                return false;
            }
            internal.push_back(rows_v);
            internal.push_back(cur_b);

            const ggml_tensor * bias_p = nullptr;
            const ggml_tensor * mask_s = nullptr;
            for (int side = 0; side < 2; ++side) {
                const ggml_tensor * cand = cur_b->src[side];
                if (cand && cand->op == GGML_OP_CONT && cand->src[0] && cand->src[0]->op == GGML_OP_PERMUTE) {
                    bias_p = cand;
                    mask_s = cur_b->src[1 - side];
                    break;
                }
            }
            if (!bias_p || !mask_s) {
                return false;
            }

            const ggml_tensor * mask_chunk = mask_s;
            if (is_cast_op(mask_s) && mask_s->type == GGML_TYPE_F32 && mask_s->src[0] != nullptr &&
                mask_s->src[0]->type == GGML_TYPE_F16) {
                internal.push_back(mask_s);
                mask_chunk = mask_s->src[0];
            }
            if (!mask_chunk || mask_chunk->op != GGML_OP_VIEW || !mask_chunk->src[0] ||
                mask_chunk->ne[0] != n_kv || mask_chunk->ne[1] != n ||
                mask_chunk->ne[2] != 1    || mask_chunk->ne[3] != streams) {
                return false;
            }
            const ggml_tensor * m_root = mask_chunk->src[0];
            if (!mask_in) {
                mask_in = m_root;
            } else if (mask_in != m_root) {
                return false;
            }
            if (mask_chunk->nb[1] != mask_in->nb[1] ||
                mask_chunk->nb[2] != mask_in->nb[2] ||
                mask_chunk->nb[3] != mask_in->nb[3]) {
                return false;
            }
            internal.push_back(mask_chunk);

            const ggml_tensor * perm2 = bias_p->src[0];
            if (!perm2 || perm2->op != GGML_OP_PERMUTE ||
                ggml_get_op_params_i32(perm2, 0) != 2 || ggml_get_op_params_i32(perm2, 1) != 0 ||
                ggml_get_op_params_i32(perm2, 2) != 1 || ggml_get_op_params_i32(perm2, 3) != 3) {
                return false;
            }
            internal.push_back(bias_p);
            internal.push_back(perm2);
            const ggml_tensor * gr_n = strip_reshape(perm2->src[0], internal);
            if (!gr_n || gr_n->op != GGML_OP_GET_ROWS || !f32c(gr_n) ||
                gr_n->ne[0] != nh || gr_n->ne[1] != n_kv ||
                gr_n->ne[2] != n  || gr_n->ne[3] != streams) {
                return false;
            }
            internal.push_back(gr_n);

            const ggml_tensor * bias_chunk = gr_n->src[0];
            const ggml_tensor * pos_chunk  = gr_n->src[1];
            if (!bias_chunk || bias_chunk->op != GGML_OP_VIEW || !bias_chunk->src[0] ||
                !pos_chunk  || pos_chunk->op  != GGML_OP_VIEW || !pos_chunk->src[0]) {
                return false;
            }
            const ggml_tensor * tp_root = bias_chunk->src[0];
            const ggml_tensor * rp_root = pos_chunk->src[0];
            if (!table_p) {
                table_p = tp_root;
            } else if (table_p != tp_root) {
                return false;
            }
            if (!rel_pos) {
                rel_pos = rp_root;
            } else if (rel_pos != rp_root) {
                return false;
            }
            if (bias_chunk->ne[0] != nh || bias_chunk->ne[2] != n || bias_chunk->ne[3] != streams ||
                bias_chunk->nb[1] != table_p->nb[1] || bias_chunk->nb[2] != table_p->nb[2] ||
                bias_chunk->nb[3] != (size_t) n_tps * table_p->nb[2]) {
                return false;
            }
            if (pos_chunk->ne[0] != n_kv || pos_chunk->ne[1] != n ||
                pos_chunk->ne[2] != streams || pos_chunk->ne[3] != 1 ||
                pos_chunk->nb[1] != rel_pos->nb[1] ||
                pos_chunk->nb[2] != (size_t) n_tps * rel_pos->nb[1]) {
                return false;
            }
            internal.push_back(bias_chunk);
            internal.push_back(pos_chunk);

            chunks.push_back({ cur_sr, rows_v, bias_chunk, pos_chunk, mask_chunk, n });
            cur_sr = prev;
        }

        if (chunks.empty() || !cur_sr || !self_rows_root || !rel_pos || !table_p || !mask_in) {
            return false;
        }
        // Bottom of SET_ROWS chain must be ggml_repeat_4d(mask_f16, n_kv, n_tps, nh, streams)
        const ggml_tensor * repeat_4d = cur_sr;
        if (repeat_4d->op != GGML_OP_REPEAT || repeat_4d->type != GGML_TYPE_F16 || !ggml_is_contiguous(repeat_4d) ||
            repeat_4d->ne[0] != n_kv || repeat_4d->ne[1] != n_tps ||
            repeat_4d->ne[2] != nh   || repeat_4d->ne[3] != streams) {
            return false;
        }
        const ggml_tensor * mask_f16 = repeat_4d->src[0];
        if (!mask_f16) {
            return false;
        }
        internal.push_back(repeat_4d);
        if (mask_f16 != mask_in) {
            if (!is_cast_op(mask_f16) || mask_f16->type != GGML_TYPE_F16 || mask_f16->src[0] != mask_in) {
                return false;
            }
            internal.push_back(mask_f16);
        }

        // Verify contiguous [0, n_tps) coverage in forward chunk order
        const size_t sr_elem_sz = ggml_element_size(self_rows_root);
        int64_t expected_i0 = 0;
        for (size_t ci = chunks.size(); ci-- > 0; ) {
            const rb_chunk_rec & ch = chunks[ci];
            if (ch.rows_v->view_offs != self_rows_root->view_offs + (size_t) expected_i0 * sr_elem_sz ||
                ch.bias_chunk->view_offs != table_p->view_offs + (size_t) expected_i0 * table_p->nb[2] ||
                ch.pos_chunk->view_offs  != rel_pos->view_offs + (size_t) expected_i0 * rel_pos->nb[1] ||
                ch.mask_chunk->view_offs != mask_in->view_offs + (size_t) expected_i0 * mask_in->nb[1]) {
                return false;
            }
            expected_i0 += ch.n;
        }
        if (expected_i0 != n_tps) {
            return false;
        }

        // Elide rel_pos = ggml_cont(ctx0, distances[swa]) when distances[swa] is already contiguous I32
        if (rel_pos->op == GGML_OP_CONT && rel_pos->src[0] != nullptr &&
            rel_pos->src[0]->type == GGML_TYPE_I32 && ggml_is_contiguous(rel_pos->src[0])) {
            internal.push_back(rel_pos);
            dist_n = rel_pos->src[0];
        } else {
            dist_n = rel_pos;
        }
    }

    if (!mask_in || (mask_in->type != GGML_TYPE_F16 && mask_in->type != GGML_TYPE_F32)) {
        return false;
    }
    // mask_in must broadcast over dim 2 (nh): [n_kv, n_tps, 1, streams]
    if (mask_in->ne[0] != n_kv || mask_in->ne[1] != n_tps || mask_in->ne[2] != 1 ||
        (mask_in->ne[3] != streams && mask_in->ne[3] != 1) ||
        mask_in->nb[0] != ggml_type_size(mask_in->type) ||
        (mask_in->nb[1] % ggml_type_size(mask_in->type)) != 0 ||
        (mask_in->nb[3] % ggml_type_size(mask_in->type)) != 0) {
        return false;
    }

    if (!table_p || !dist_n || dist_n->type != GGML_TYPE_I32 || !ggml_is_contiguous(dist_n) ||
        dist_n->ne[0] != n_kv || dist_n->ne[1] != T || dist_n->ne[2] != 1 || dist_n->ne[3] != 1) {
        return false;
    }
    // table_p = CONT(PERMUTE(sub_n, 1, 0, 2, 3))
    if (table_p->op != GGML_OP_CONT || !table_p->src[0] || table_p->src[0]->op != GGML_OP_PERMUTE) {
        return false;
    }
    const ggml_tensor * perm1 = table_p->src[0];
    if (ggml_get_op_params_i32(perm1, 0) != 1 || ggml_get_op_params_i32(perm1, 1) != 0 ||
        ggml_get_op_params_i32(perm1, 2) != 2 || ggml_get_op_params_i32(perm1, 3) != 3) {
        return false;
    }
    const ggml_tensor * sub_n = perm1->src[0];
    if (!sub_n || sub_n->op != GGML_OP_SUB || !f32c(sub_n)) {
        return false;
    }
    internal.push_back(table_p);
    internal.push_back(perm1);
    internal.push_back(sub_n);

    const ggml_tensor * mm_n    = sub_n->src[0];
    const ggml_tensor * sinks_r = sub_n->src[1];
    if (!mm_n || mm_n->op != GGML_OP_MUL_MAT || !f32c(mm_n) || !sinks_r) {
        return false;
    }
    internal.push_back(mm_n);
    const ggml_tensor * sinks_in = strip_reshape(sinks_r, internal);
    if (!sinks_in || !f32c(sinks_in) || sinks_in->ne[0] != nh || sinks_in->ne[1] != T ||
        sinks_in->ne[2] != 1 || sinks_in->ne[3] != 1) {
        return false;
    }

    const ggml_tensor * pad_n = mm_n->src[0];
    const ggml_tensor * r_n   = mm_n->src[1];
    if (!pad_n || pad_n->op != GGML_OP_PAD || !f32c(pad_n) || !r_n || !f32c(r_n)) {
        return false;
    }
    const ggml_tensor * rel_bias = pad_n->src[0];
    if (!rel_bias || !f32c(rel_bias) || rel_bias->ne[2] != 1 || rel_bias->ne[3] != 1) {
        return false;
    }
    // Verify pad is exactly (0, 0, 0, 1, 0, 0, 0, 0) (adds 1 zero row on dim 1)
    if (ggml_get_op_params_i32(pad_n, 0) != 0 || ggml_get_op_params_i32(pad_n, 1) != 0 ||
        ggml_get_op_params_i32(pad_n, 2) != 0 || ggml_get_op_params_i32(pad_n, 3) != 1 ||
        ggml_get_op_params_i32(pad_n, 4) != 0 || ggml_get_op_params_i32(pad_n, 5) != 0 ||
        ggml_get_op_params_i32(pad_n, 6) != 0 || ggml_get_op_params_i32(pad_n, 7) != 0) {
        return false;
    }
    const int64_t nr     = rel_bias->ne[0];
    const int64_t extent = rel_bias->ne[1];
    if (nr <= 0 || nr > 64 || extent <= 0) {
        return false;
    }
    if (r_n->ne[0] != nr || r_n->ne[1] != nh || r_n->ne[2] != T || r_n->ne[3] != 1) {
        return false;
    }
    internal.push_back(pad_n);

    std::vector<const ggml_tensor *> all_chain = internal;
    all_chain.push_back(fa_mask);
    if (!verify_chain_closed(ctx, internal, all_chain, claimed)) {
        return false;
    }

    out = ggml_cuda_ink2_anchor{};
    out.kind         = INK2_FUSE_REL_BIAS_FA_MASK;
    out.dst          = fa_mask;
    out.rb_rel_bias  = rel_bias;
    out.rb_r         = r_n;
    out.rb_sinks     = sinks_in;
    out.rb_distances = dist_n;
    out.rb_mask      = mask_in;
    out.elided       = internal;
    add_unique_keep_live(out.keep_live, rel_bias);
    add_unique_keep_live(out.keep_live, r_n);
    add_unique_keep_live(out.keep_live, sinks_in);
    add_unique_keep_live(out.keep_live, dist_n);
    add_unique_keep_live(out.keep_live, mask_in);
    return true;
}

// ====================================================================================================
// 4. INK2_FUSE_CONVOLVE (+ optional dynamic conv, + optional ADD_RES / CLIP(+KV) / RMS_NORM(+KV))
// ====================================================================================================
inline bool try_match_convolve(
        const plan_ctx & ctx, ggml_tensor * scale_n,
        const claim_set & claimed,
        ggml_cuda_ink2_anchor & out) {
    // scale_n = ggml_scale(ctx0, ggml_add(ctx0, cur, conv_out), inv_sqrt)
    if (scale_n->op != GGML_OP_SCALE || !f32c(scale_n) || ggml_get_op_params_f32(scale_n, 1) != 0.0f) {
        return false;
    }
    const ggml_tensor * add_res = scale_n->src[0];
    if (!add_res || add_res->op != GGML_OP_ADD || !f32c(add_res) || add_res->ne[2] != 1 || add_res->ne[3] != 1) {
        return false;
    }

    // Determine which side is `cur` and which side is `conv_out` (starts from SSM_CONV + optional dynamic ADDs).
    // Check RESHAPE(SSM_CONV) on BOTH sides first because `cur` itself may be a GGML_OP_ADD (e.g. MoE weighted sum!).
    const ggml_tensor * cur = nullptr;
    const ggml_tensor * conv_tail = nullptr;
    for (int side = 0; side < 2; ++side) {
        const ggml_tensor * cand = add_res->src[side];
        if (cand && cand->op == GGML_OP_RESHAPE && cand->src[0] && cand->src[0]->op == GGML_OP_SSM_CONV) {
            conv_tail = cand;
            cur       = add_res->src[1 - side];
            break;
        }
    }
    if (!conv_tail) {
        for (int side = 0; side < 2; ++side) {
            const ggml_tensor * cand = add_res->src[side];
            if (cand && cand->op == GGML_OP_ADD && cand->src[1] &&
                cand->src[1]->op == GGML_OP_RESHAPE && cand->src[1]->src[0] &&
                cand->src[1]->src[0]->op == GGML_OP_MUL) {
                conv_tail = cand;
                cur       = add_res->src[1 - side];
                break;
            }
        }
    }
    if (!cur || !conv_tail || !f32c(cur) || !ggml_are_same_shape(cur, add_res)) {
        return false;
    }

    std::vector<const ggml_tensor *> internal = { add_res };

    // Unwind optional dynamic conv ADD chain
    const ggml_tensor * dyn_src_tensor = nullptr;
    const ggml_tensor * dyn_reshaped   = nullptr;
    int dyn_lags = 0;
    int dyn_heads = 0;
    const ggml_tensor * x_tensor_expected = nullptr;
    std::vector<const ggml_tensor *> dyn_terms; // collected newest-lag-first (lag = K-1 .. 0)
    std::vector<size_t> dyn_tap_offs;
    std::vector<size_t> dyn_win_offs;

    const ggml_tensor * walk = conv_tail;
    while (walk && walk->op == GGML_OP_ADD) {
        internal.push_back(walk);
        const ggml_tensor * prev_acc = walk->src[0];
        const ggml_tensor * term_r   = walk->src[1];
        if (!prev_acc || !term_r || term_r->op != GGML_OP_RESHAPE || !term_r->src[0] || term_r->src[0]->op != GGML_OP_MUL) {
            return false;
        }
        const ggml_tensor * mul_t = term_r->src[0];
        internal.push_back(term_r);
        internal.push_back(mul_t);

        const ggml_tensor * win_r = mul_t->src[0];
        const ggml_tensor * tap_v = mul_t->src[1];
        if (!win_r || !tap_v || win_r->op != GGML_OP_RESHAPE || tap_v->op != GGML_OP_VIEW) {
            return false;
        }
        const ggml_tensor * win_c = win_r->src[0];
        if (!win_c || win_c->op != GGML_OP_CONT || !win_c->src[0] || win_c->src[0]->op != GGML_OP_TRANSPOSE) {
            return false;
        }
        const ggml_tensor * win_t = win_c->src[0];
        const ggml_tensor * win_v = win_t->src[0];
        if (!win_v || win_v->op != GGML_OP_VIEW || !win_v->src[0]) {
            return false;
        }
        internal.push_back(win_r);
        internal.push_back(win_c);
        internal.push_back(win_t);
        internal.push_back(win_v);
        internal.push_back(tap_v);

        if (x_tensor_expected == nullptr) {
            x_tensor_expected = win_v->src[0];
        } else if (win_v->src[0] != x_tensor_expected) {
            return false;
        }

        const ggml_tensor * dr = tap_v->src[0];
        if (!dr || dr->op != GGML_OP_RESHAPE || !dr->src[0]) {
            return false;
        }
        if (dyn_reshaped == nullptr) {
            dyn_reshaped   = dr;
            dyn_src_tensor = dr->src[0];
            dyn_heads      = (int) dr->ne[1];
        } else if (dr != dyn_reshaped) {
            return false;
        }

        dyn_tap_offs.push_back(tap_v->view_offs);
        dyn_win_offs.push_back(win_v->view_offs);
        dyn_lags++;
        walk = prev_acc;
        if (dyn_lags > INK2_FUSE_MAX_CONV_KERNEL) {
            return false;
        }
    }
    if (dyn_reshaped != nullptr) {
        internal.push_back(dyn_reshaped);
    }

    const ggml_tensor * ssm_n = strip_reshape(walk, internal);
    if (!ssm_n || ssm_n->op != GGML_OP_SSM_CONV || ssm_n->src[2] != nullptr) {
        return false;
    }
    internal.push_back(ssm_n);

    const ggml_tensor * x_n = ssm_n->src[0];
    const ggml_tensor * w_n = ssm_n->src[1];
    if (!x_n || !w_n || x_n->op != GGML_OP_CONCAT || ggml_get_op_params_i32(x_n, 0) != 0 || !f32c(w_n)) {
        return false;
    }
    if (x_tensor_expected != nullptr && x_n != x_tensor_expected) {
        return false;
    }

    const int kernel = (int) w_n->ne[0];
    const int64_t C  = w_n->ne[1];
    if (kernel < 2 || kernel > INK2_FUSE_MAX_CONV_KERNEL || C != cur->ne[0] || x_n->ne[1] != C) {
        return false;
    }
    if (dyn_lags != 0) {
        if (dyn_lags != kernel || !f32c(dyn_src_tensor) || dyn_heads <= 0 || C % dyn_heads != 0 ||
            dyn_src_tensor->ne[0] != (int64_t) kernel * dyn_heads || dyn_src_tensor->ne[1] != cur->ne[1]) {
            return false;
        }
        // Verify collected lags match lag = kernel-1 down to 0
        for (int idx = 0; idx < kernel; ++idx) {
            const int lag = kernel - 1 - idx;
            if (dyn_tap_offs[idx] != (size_t) lag * sizeof(float) ||
                dyn_win_offs[idx] != (size_t) (kernel - 1 - lag) * sizeof(float)) {
                return false;
            }
        }
    }

    const ggml_tensor * past_v = x_n->src[0];
    const ggml_tensor * x_t    = x_n->src[1];
    if (!past_v || !x_t || past_v->op != GGML_OP_VIEW || x_t->op != GGML_OP_TRANSPOSE || !x_t->src[0]) {
        return false;
    }
    const ggml_tensor * cur_r = x_t->src[0];
    if (cur_r->op != GGML_OP_RESHAPE || cur_r->src[0] != cur) {
        return false;
    }
    const int nt = (int) cur_r->ne[1];
    const int ns = (int) cur_r->ne[2];
    if (nt <= 0 || ns <= 0 || (int64_t) nt * ns != cur->ne[1] ||
        past_v->ne[0] != kernel - 1 || past_v->ne[1] != C || past_v->ne[2] != ns ||
        past_v->type != GGML_TYPE_F32 || past_v->nb[0] != sizeof(float) ||
        (past_v->nb[1] % sizeof(float)) != 0 || (past_v->nb[2] % sizeof(float)) != 0) {
        return false;
    }

    internal.push_back(x_n);
    internal.push_back(x_t);
    internal.push_back(cur_r);

    // Find all state rollback CPY(last_k, cell_k) consumers of x_n
    std::vector<const ggml_tensor *> cell_list;
    std::vector<int> s_idx_list;
    std::vector<const ggml_tensor *> cpy_nodes;
    auto xit = ctx.consumers.find(x_n);
    if (xit != ctx.consumers.end()) {
        for (const ggml_tensor * u : xit->second) {
            if (!u || u->op != GGML_OP_VIEW) {
                continue;
            }
            // Distinguish rollback `last_k` view ([K-1, C, ns]) from dynamic window view ([nt, C, ns])
            auto uit = ctx.consumers.find(u);
            if (uit == ctx.consumers.end() || uit->second.size() != 1) {
                continue;
            }
            const ggml_tensor * cpy = uit->second.front();
            if (!cpy || cpy->op != GGML_OP_CPY || cpy->src[0] != u || cpy->src[1] == cpy) {
                continue;
            }
            const ggml_tensor * cell = cpy->src[1];
            if (!cell || cell->type != GGML_TYPE_F32 || cell->ne[0] != kernel - 1 || cell->ne[1] != C ||
                cell->ne[2] != ns || cell->nb[0] != sizeof(float) ||
                (cell->nb[1] % sizeof(float)) != 0 || (cell->nb[2] % sizeof(float)) != 0 ||
                u->ne[0] != kernel - 1 || u->ne[1] != C || u->ne[2] != ns ||
                (u->view_offs % sizeof(float)) != 0) {
                return false;
            }
            const int s_idx = (int) (u->view_offs / sizeof(float));
            if (s_idx < 0 || s_idx > nt) {
                return false;
            }
            // CPY node must appear before scale_n in cgraph
            auto pit_c = ctx.pos.find(cpy);
            auto pit_s = ctx.pos.find(scale_n);
            if (pit_c == ctx.pos.end() || pit_s == ctx.pos.end() || pit_c->second >= pit_s->second) {
                return false;
            }
            // CPY result itself must have no consumers (build_conv_state_store only forward-expands it)
            if (global_uses(ctx.graph, cpy) != 0) {
                return false;
            }
            internal.push_back(u);
            internal.push_back(cpy);
            if (cell->op == GGML_OP_VIEW && global_uses(ctx.graph, cell) == 1) {
                internal.push_back(cell);
            }
            cell_list.push_back(cell);
            s_idx_list.push_back(s_idx);
            cpy_nodes.push_back(cpy);
        }
    }
    if (cell_list.empty() || (int) cell_list.size() > INK2_FUSE_MAX_CONV_ROLL || kernel != 4) {
        return false;
    }

    // Verify build_conv_state_store regular rollback slot layout:
    // K = cell_list.size(); slot s in 0..K-1 has s_idx == max(0, nt - s) and
    // cell_offs(s) == cell_offs(0) + s * slot_stride_bytes (with common cell_s1, cell_s2).
    const int n_roll = (int) cell_list.size();
    std::vector<int> slot_order(n_roll);
    for (int i = 0; i < n_roll; ++i) slot_order[i] = i;
    std::sort(slot_order.begin(), slot_order.end(), [&](int a, int b) {
        return cell_list[a]->view_offs < cell_list[b]->view_offs;
    });
    const ggml_tensor * cell0 = cell_list[slot_order[0]];
    const int64_t c0_nb1 = (int64_t) cell0->nb[1];
    const int64_t c0_nb2 = (int64_t) cell0->nb[2];
    const int64_t slot_stride_b = (n_roll > 1) ? ((int64_t) cell_list[slot_order[1]]->view_offs - (int64_t) cell0->view_offs) : 0;
    if ((slot_stride_b % (int64_t) sizeof(float)) != 0 || (n_roll > 1 && slot_stride_b <= 0)) {
        return false;
    }
    for (int slot = 0; slot < n_roll; ++slot) {
        const int idx = slot_order[slot];
        const ggml_tensor * ck = cell_list[idx];
        if ((int64_t) ck->nb[1] != c0_nb1 || (int64_t) ck->nb[2] != c0_nb2 || ck->view_src != cell0->view_src) {
            return false;
        }
        if ((int64_t) ck->view_offs != (int64_t) cell0->view_offs + (int64_t) slot * slot_stride_b) {
            return false;
        }
        const int expected_s_idx = std::max(0, nt - slot);
        if (s_idx_list[idx] != expected_s_idx) {
            return false;
        }
    }

    std::vector<const ggml_tensor *> all_chain = internal;
    all_chain.push_back(scale_n);
    if (!verify_chain_closed(ctx, internal, all_chain, claimed)) {
        return false;
    }

    out = ggml_cuda_ink2_anchor{};
    out.kind         = INK2_FUSE_CONVOLVE;
    out.dst          = scale_n;
    out.conv_cur     = cur;
    out.conv_past    = past_v;
    out.conv_weight  = w_n;
    out.conv_dynamic = dyn_src_tensor;
    out.conv_kernel  = kernel;
    out.conv_nt      = nt;
    out.conv_ns      = ns;
    out.conv_dyn_heads = dyn_heads;
    out.conv_scale   = ggml_get_op_params_f32(scale_n, 0);
    out.conv_n_roll  = n_roll;
    out.conv_cell_slot0    = cell0;
    out.conv_slot_stride_f = slot_stride_b / (int64_t) sizeof(float);
    for (int slot = 0; slot < n_roll; ++slot) {
        const int idx = slot_order[slot];
        out.conv_cells[slot] = cell_list[idx];
        out.conv_s_idx[slot] = s_idx_list[idx];
        out.extra_writes.push_back(cell_list[idx]);
    }
    out.elided = internal;

    // Track underlying rs_state GET_ROWS for optional direct-state read post-pass (ns == 1)
    if (ns == 1 && past_v->src[0] != nullptr && past_v->src[0]->op == GGML_OP_RESHAPE &&
        past_v->src[0]->src[0] != nullptr && past_v->src[0]->src[0]->op == GGML_OP_GET_ROWS) {
        const ggml_tensor * gr = past_v->src[0]->src[0];
        if (gr->src[0] && gr->src[0]->type == GGML_TYPE_F32 && gr->src[0]->nb[0] == sizeof(float) &&
            (gr->src[0]->nb[1] % sizeof(float)) == 0 &&
            gr->src[1] && gr->src[1]->type == GGML_TYPE_I32 && ggml_is_contiguous(gr->src[1]) &&
            (past_v->view_offs % sizeof(float)) == 0) {
            out.conv_rs_get_rows = gr;
            out.conv_state_buf   = gr->src[0];
            out.conv_rs_idxs     = gr->src[1];
            out.conv_state_off_f = (int64_t) (past_v->view_offs / sizeof(float));
        }
    }

    // ---- Optional Post-Fusions on scale_n (when scale_n has a single consumer!) ----
    auto try_attach_kv_set_rows = [&](ggml_tensor * post_out, std::vector<const ggml_tensor *> & cur_int) -> bool {
        auto pit = ctx.consumers.find(post_out);
        if (pit == ctx.consumers.end() || pit->second.size() != 1) {
            return false;
        }
        const ggml_tensor * v2d = pit->second.front();
        if (!v2d || v2d->op != GGML_OP_VIEW || v2d->ne[0] != C || v2d->ne[1] != (int64_t) nt * ns ||
            v2d->ne[2] != 1 || v2d->ne[3] != 1 || v2d->view_offs != 0) {
            return false;
        }
        auto vit = ctx.consumers.find(v2d);
        if (vit == ctx.consumers.end() || vit->second.size() != 1) {
            return false;
        }
        const ggml_tensor * sr = vit->second.front();
        if (!sr || sr->op != GGML_OP_SET_ROWS || sr->src[0] != v2d || !sr->src[1] ||
            (sr->type != GGML_TYPE_F16 && sr->type != GGML_TYPE_F32) ||
            (sr->src[1]->type != GGML_TYPE_I64 && sr->src[1]->type != GGML_TYPE_I32) ||
            !ggml_is_contiguous(sr->src[1]) || sr->ne[0] != C || sr->ne[2] != 1 || sr->ne[3] != 1 ||
            sr->nb[0] != ggml_type_size(sr->type) || (sr->nb[1] % ggml_type_size(sr->type)) != 0 ||
            sr->src[1]->ne[0] != (int64_t) nt * ns ||
            sr->src[1]->ne[1] != 1 || sr->src[1]->ne[2] != 1 || sr->src[1]->ne[3] != 1 || claimed.count(sr)) {
            return false;
        }
        std::vector<const ggml_tensor *> ext_int = cur_int;
        ext_int.push_back(post_out);
        ext_int.push_back(v2d);
        std::vector<const ggml_tensor *> ext_all = ext_int;
        ext_all.push_back(sr);
        if (!verify_chain_closed(ctx, ext_int, ext_all, claimed)) {
            return false;
        }
        cur_int = ext_int;
        out.conv_kv_set_rows = true;
        out.conv_kv_dst      = const_cast<ggml_tensor *>(sr);
        out.conv_kv_idxs     = sr->src[1];
        out.dst              = const_cast<ggml_tensor *>(sr);
        return true;
    };

    auto sit = ctx.consumers.find(scale_n);
    if (sit != ctx.consumers.end() && sit->second.size() == 1) {
        const ggml_tensor * u = sit->second.front();
        // Post-A: ADD(residual, scale_n)
        if (u && u->op == GGML_OP_ADD && f32c(u) && ggml_are_same_shape(u, scale_n) && !claimed.count(u)) {
            const ggml_tensor * res = (u->src[0] == scale_n) ? u->src[1] : (u->src[1] == scale_n ? u->src[0] : nullptr);
            if (res && f32c(res) && ggml_are_same_shape(res, scale_n)) {
                std::vector<const ggml_tensor *> ext_int = out.elided;
                ext_int.push_back(scale_n);
                std::vector<const ggml_tensor *> ext_all = ext_int;
                ext_all.push_back(u);
                if (verify_chain_closed(ctx, ext_int, ext_all, claimed)) {
                    out.elided    = ext_int;
                    out.dst       = const_cast<ggml_tensor *>(u);
                    out.conv_post = INK2_CONV_POST_ADD_RES;
                    out.conv_res  = res;
                }
            }
        }
        // Post-B / Post-C: RESHAPE_3D(hd, nk, T) -> CLIP(scale=null, tau=null) or RMS_NORM
        else if (u && u->op == GGML_OP_RESHAPE &&
                 (u->ne[0] == 64 || u->ne[0] == 128) &&
                 u->ne[0] * u->ne[1] == C && u->ne[2] == (int64_t) nt * ns && u->ne[3] == 1) {
            auto rit = ctx.consumers.find(u);
            if (rit != ctx.consumers.end()) {
                // Check Post-C: RMS_NORM(u, eps)
                if (rit->second.size() == 1 && rit->second.front() && rit->second.front()->op == GGML_OP_RMS_NORM &&
                    f32c(rit->second.front()) && !claimed.count(rit->second.front())) {
                    ggml_tensor * rn = const_cast<ggml_tensor *>(rit->second.front());
                    std::vector<const ggml_tensor *> ext_int = out.elided;
                    ext_int.push_back(scale_n);
                    ext_int.push_back(u);
                    std::vector<const ggml_tensor *> ext_all = ext_int;
                    ext_all.push_back(rn);
                    if (verify_chain_closed(ctx, ext_int, ext_all, claimed)) {
                        out.elided       = ext_int;
                        out.dst          = rn;
                        out.conv_post    = INK2_CONV_POST_RMS_NORM;
                        out.conv_post_hd = (int) u->ne[0];
                        out.conv_post_eps = ggml_get_op_params_f32(rn, 0);
                        try_attach_kv_set_rows(rn, out.elided);
                    }
                }
                // Check Post-B: CLIP(u, nullptr, thr) -> u has 2 consumers (SQR and final MUL)
                else if (rit->second.size() == 2) {
                    ggml_tensor * clip_mul = nullptr;
                    for (const ggml_tensor * cu : rit->second) {
                        if (cu && cu->op == GGML_OP_MUL) {
                            clip_mul = const_cast<ggml_tensor *>(cu);
                        }
                    }
                    if (clip_mul != nullptr && !claimed.count(clip_mul)) {
                        clip_match_raw cm;
                        if (match_clip_core(ctx, clip_mul, claimed, cm) &&
                            cm.in == u && cm.scale == nullptr && cm.tau == nullptr && cm.dst == clip_mul) {
                            std::vector<const ggml_tensor *> ext_int = out.elided;
                            ext_int.push_back(scale_n);
                            ext_int.push_back(u);
                            for (const ggml_tensor * ci : cm.internal) {
                                ext_int.push_back(ci);
                            }
                            std::vector<const ggml_tensor *> ext_all = ext_int;
                            ext_all.push_back(clip_mul);
                            if (verify_chain_closed(ctx, ext_int, ext_all, claimed)) {
                                out.elided        = ext_int;
                                out.dst           = clip_mul;
                                out.conv_post     = INK2_CONV_POST_CLIP;
                                out.conv_post_hd  = (int) u->ne[0];
                                out.conv_post_eps = cm.eps;
                                out.conv_post_thr = cm.thr;
                                out.conv_post_cmin = cm.cmin;
                                out.conv_post_cmax = cm.cmax;
                                try_attach_kv_set_rows(clip_mul, out.elided);
                            }
                        }
                    }
                }
            }
        }
    }

    add_unique_keep_live(out.keep_live, cur);
    add_unique_keep_live(out.keep_live, past_v);
    add_unique_keep_live(out.keep_live, w_n);
    add_unique_keep_live(out.keep_live, dyn_src_tensor);
    add_unique_keep_live(out.keep_live, out.conv_res);
    add_unique_keep_live(out.keep_live, out.conv_kv_idxs);
    return true;
}

// ====================================================================================================
// 5. INK2_FUSE_MIX (+ optional 1x or 3x trailing RMS_NORM + MUL(gamma))
// ====================================================================================================
inline bool try_match_mix(
        const plan_ctx & ctx, ggml_tensor * mm2,
        const claim_set & claimed,
        ggml_cuda_ink2_anchor & out) {
    // mm2 = MUL_MAT(CONT(TRANSPOSE(states_norm)), SOFT_MAX(MUL_MAT(states_norm, queries)))
    if (mm2->op != GGML_OP_MUL_MAT || !f32c(mm2) || mm2->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * st_tc  = mm2->src[0];
    const ggml_tensor * sm_n   = mm2->src[1];
    if (!st_tc || !sm_n || st_tc->op != GGML_OP_CONT || sm_n->op != GGML_OP_SOFT_MAX || !f32c(sm_n)) {
        return false;
    }
    if (sm_n->src[1] != nullptr || sm_n->src[2] != nullptr || ggml_get_op_params_f32(sm_n, 1) != 0.0f) {
        return false;
    }
    const ggml_tensor * st_t = st_tc->src[0];
    if (!st_t || st_t->op != GGML_OP_TRANSPOSE || !st_t->src[0]) {
        return false;
    }
    const ggml_tensor * st_norm = st_t->src[0];
    if (!st_norm || st_norm->op != GGML_OP_RMS_NORM || !f32c(st_norm)) {
        return false;
    }
    const ggml_tensor * mm1 = sm_n->src[0];
    if (!mm1 || mm1->op != GGML_OP_MUL_MAT || mm1->src[0] != st_norm) {
        return false;
    }
    const ggml_tensor * queries = mm1->src[1];
    if (!queries || !f32c(queries)) {
        return false;
    }

    const int64_t E = mm2->ne[0];
    const int64_t Q = mm2->ne[1];
    const int64_t T = mm2->ne[2];
    const int64_t M = st_norm->ne[1];
    if (E <= 0 || Q <= 0 || Q > INK2_FUSE_MAX_MIX_QUERIES || M < 2 || M > INK2_FUSE_MAX_MIX_STATES || T <= 0) {
        return false;
    }
    if (st_norm->ne[0] != E || st_norm->ne[2] != T || st_norm->ne[3] != 1) {
        return false;
    }

    std::vector<const ggml_tensor *> internal = { st_tc, st_t, sm_n, mm1, st_norm };

    // Unwind queries: RESHAPE_3D(REPEAT(q_f32, E, Q, T, 1), E, Q, T)
    const ggml_tensor * rep_n = strip_reshape(queries, internal);
    if (!rep_n || rep_n->op != GGML_OP_REPEAT || !rep_n->src[0]) {
        return false;
    }
    internal.push_back(rep_n);
    const ggml_tensor * q_src = rep_n->src[0];
    if (is_cast_op(q_src) && q_src->type == GGML_TYPE_F32 && q_src->src[0] != nullptr &&
        q_src->src[0]->type == GGML_TYPE_F32) {
        internal.push_back(q_src);
        q_src = q_src->src[0];
    }
    if (!q_src || q_src->type != GGML_TYPE_F32 || !ggml_is_contiguous(q_src) ||
        q_src->ne[0] != E || q_src->ne[1] != Q || q_src->ne[2] != 1 || q_src->ne[3] != 1) {
        return false;
    }

    // Unwind concat chain along dim == 1:
    //   states = reshape_3d(cur, E, 1, T)
    //   for block in blocks: states = concat(reshape_3d(block, E, 1, T), states, dim=1)
    // Resulting dim-1 order is [src0_outer, ..., src0_inner, cur]
    std::vector<const ggml_tensor *> states;
    const ggml_tensor * cat_w = st_norm->src[0];
    while (cat_w && cat_w->op == GGML_OP_CONCAT && ggml_get_op_params_i32(cat_w, 0) == 1) {
        internal.push_back(cat_w);
        const ggml_tensor * lhs = strip_reshape(cat_w->src[0], internal);
        if (!lhs || !f32c(lhs) || lhs->ne[0] != E || lhs->ne[1] != T || lhs->ne[2] != 1 || lhs->ne[3] != 1) {
            return false;
        }
        states.push_back(lhs);
        cat_w = cat_w->src[1];
        if ((int) states.size() >= INK2_FUSE_MAX_MIX_STATES) {
            return false;
        }
    }
    const ggml_tensor * last_s = strip_reshape(cat_w, internal);
    if (!last_s || !f32c(last_s) || last_s->ne[0] != E || last_s->ne[1] != T || last_s->ne[2] != 1 || last_s->ne[3] != 1) {
        return false;
    }
    states.push_back(last_s);
    if ((int) states.size() != M) {
        return false;
    }

    std::vector<const ggml_tensor *> all_chain = internal;
    all_chain.push_back(mm2);
    if (!verify_chain_closed(ctx, internal, all_chain, claimed)) {
        return false;
    }

    out = ggml_cuda_ink2_anchor{};
    out.kind         = INK2_FUSE_MIX;
    out.dst          = mm2;
    out.mix_M        = (int) M;
    out.mix_Q        = (int) Q;
    for (int m = 0; m < M; ++m) {
        out.mix_states[m] = states[m];
        add_unique_keep_live(out.keep_live, states[m]);
    }
    out.mix_query    = q_src;
    out.mix_rms_eps  = ggml_get_op_params_f32(st_norm, 0);
    out.mix_sm_scale = ggml_get_op_params_f32(sm_n, 0);
    out.elided       = internal;
    add_unique_keep_live(out.keep_live, q_src);

    // Optional trailing RMS_NORM + MUL(gamma) fusion for Q == 1 or Q == 3!
    auto match_norm_after = [&](const ggml_tensor * view_or_mm,
                                std::vector<const ggml_tensor *> & add_int,
                                const ggml_tensor *& out_gamma,
                                ggml_tensor *& out_mul,
                                float & out_eps) -> bool {
        const ggml_tensor * cur_n = view_or_mm;
        // Optional CONT (e.g., Q==3 at T > 1)
        auto c1 = ctx.consumers.find(cur_n);
        if (c1 == ctx.consumers.end() || c1->second.size() != 1) {
            return false;
        }
        const ggml_tensor * next = c1->second.front();
        if (next && next->op == GGML_OP_CONT) {
            add_int.push_back(next);
            cur_n = next;
            c1 = ctx.consumers.find(cur_n);
            if (c1 == ctx.consumers.end() || c1->second.size() != 1) {
                return false;
            }
            next = c1->second.front();
        }
        if (!next || next->op != GGML_OP_RMS_NORM || !f32c(next) || claimed.count(next)) {
            return false;
        }
        const ggml_tensor * rn = next;
        auto c2 = ctx.consumers.find(rn);
        if (c2 == ctx.consumers.end() || c2->second.size() != 1) {
            return false;
        }
        const ggml_tensor * mul = c2->second.front();
        if (!mul || mul->op != GGML_OP_MUL || !f32c(mul) || claimed.count(mul) ||
            mul->ne[0] != E || mul->ne[1] != T || mul->ne[2] != 1 || mul->ne[3] != 1) {
            return false;
        }
        const ggml_tensor * g = (mul->src[0] == rn) ? mul->src[1] : (mul->src[1] == rn ? mul->src[0] : nullptr);
        if (!g || !f32c(g) || g->ne[0] != E || g->ne[1] != 1 || g->ne[2] != 1 || g->ne[3] != 1) {
            return false;
        }
        add_int.push_back(rn);
        out_gamma = g;
        out_mul   = const_cast<ggml_tensor *>(mul);
        out_eps   = ggml_get_op_params_f32(rn, 0);
        return true;
    };

    auto mit = ctx.consumers.find(mm2);
    if (Q == 1 && mit != ctx.consumers.end() && mit->second.size() == 1) {
        const ggml_tensor * v = mit->second.front();
        if (v && is_reshape_or_view(v) && ggml_is_contiguous(v) &&
            v->ne[0] == E && v->ne[1] == T && v->ne[2] == 1 && v->ne[3] == 1 &&
            (v->op == GGML_OP_RESHAPE || v->view_offs == 0)) {
            std::vector<const ggml_tensor *> ext_int = out.elided;
            ext_int.push_back(mm2);
            ext_int.push_back(v);
            const ggml_tensor * gamma = nullptr;
            ggml_tensor * mul_n = nullptr;
            float eps2 = 1e-6f;
            if (match_norm_after(v, ext_int, gamma, mul_n, eps2)) {
                std::vector<const ggml_tensor *> ext_all = ext_int;
                ext_all.push_back(mul_n);
                if (verify_chain_closed(ctx, ext_int, ext_all, claimed)) {
                    out.elided            = ext_int;
                    out.dst               = mul_n;
                    out.mix_has_norm      = true;
                    out.mix_n_norm_outs   = 1;
                    out.mix_norm_eps      = eps2;
                    out.mix_norm_gamma[0] = gamma;
                    out.mix_norm_dst[0]   = mul_n;
                    add_unique_keep_live(out.keep_live, gamma);
                }
            }
        }
    } else if (Q == 3 && mit != ctx.consumers.end() && mit->second.size() == 3) {
        // Non-looped full-attn: 3 views at offset j * mm2->nb[1], each -> [CONT] -> RMS_NORM -> MUL(gamma_j)
        const ggml_tensor * views[3] = { nullptr, nullptr, nullptr };
        bool ok3 = true;
        for (const ggml_tensor * v : mit->second) {
            if (!v || v->op != GGML_OP_VIEW || v->ne[0] != E || v->ne[1] != T || v->ne[2] != 1 || v->ne[3] != 1 ||
                v->nb[1] != mm2->nb[2]) {
                ok3 = false;
                break;
            }
            if (v->view_offs == 0) {
                views[0] = v;
            } else if (v->view_offs == mm2->nb[1]) {
                views[1] = v;
            } else if (v->view_offs == 2 * mm2->nb[1]) {
                views[2] = v;
            } else {
                ok3 = false;
                break;
            }
        }
        if (ok3 && views[0] && views[1] && views[2]) {
            std::vector<const ggml_tensor *> ext_int = out.elided;
            ext_int.push_back(mm2);
            const ggml_tensor * gammas[3] = {};
            ggml_tensor * muls[3] = {};
            float epss[3] = {};
            for (int j = 0; j < 3; ++j) {
                ext_int.push_back(views[j]);
                if (!match_norm_after(views[j], ext_int, gammas[j], muls[j], epss[j])) {
                    ok3 = false;
                    break;
                }
            }
            if (ok3 && epss[0] == epss[1] && epss[1] == epss[2]) {
                // Anchor must be the latest mul_n in cgraph order!
                ggml_tensor * last_mul = muls[0];
                int last_p = ctx.pos.at(muls[0]);
                for (int j = 1; j < 3; ++j) {
                    int p = ctx.pos.at(muls[j]);
                    if (p > last_p) {
                        last_p = p;
                        last_mul = muls[j];
                    }
                }
                // Check no consumer of muls[0..2] runs before last_mul!
                for (int j = 0; j < 3 && ok3; ++j) {
                    auto u_it = ctx.consumers.find(muls[j]);
                    if (u_it != ctx.consumers.end()) {
                        for (const ggml_tensor * cu : u_it->second) {
                            auto cp = ctx.pos.find(cu);
                            if (cp != ctx.pos.end() && cp->second < last_p) {
                                ok3 = false;
                                break;
                            }
                        }
                    }
                }
                if (ok3) {
                    std::vector<const ggml_tensor *> ext_all = ext_int;
                    for (int j = 0; j < 3; ++j) {
                        ext_all.push_back(muls[j]);
                    }
                    if (verify_chain_closed(ctx, ext_int, ext_all, claimed)) {
                        // Also mark the non-anchor muls as skipped so they don't execute separately!
                        for (int j = 0; j < 3; ++j) {
                            if (muls[j] != last_mul) {
                                ext_int.push_back(muls[j]);
                                out.extra_writes.push_back(muls[j]);
                            }
                        }
                        out.elided          = ext_int;
                        out.dst             = last_mul;
                        out.mix_has_norm    = true;
                        out.mix_n_norm_outs = 3;
                        out.mix_norm_eps    = epss[0];
                        for (int j = 0; j < 3; ++j) {
                            out.mix_norm_gamma[j] = gammas[j];
                            out.mix_norm_dst[j]   = muls[j];
                            add_unique_keep_live(out.keep_live, gammas[j]);
                        }
                    }
                }
            }
        }
    }

    return true;
}

// ====================================================================================================
// 6. INK2_FUSE_CONTROL
// ====================================================================================================
inline bool try_match_control(
        const plan_ctx & ctx, ggml_tensor * add_out,
        const claim_set & claimed,
        ggml_cuda_ink2_anchor & out) {
    // add_out = ADD(SUB(cur, MUL(TANH(MUL_MAT(w_forget, gate)), cur)),
    //               MUL(TANH(MUL_MAT(w_gain, gate)), msg))
    if (add_out->op != GGML_OP_ADD || !f32c(add_out) || add_out->ne[2] != 1 || add_out->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * sub_n    = add_out->src[0];
    const ggml_tensor * mul_gain = add_out->src[1];
    if (!sub_n || !mul_gain || sub_n->op != GGML_OP_SUB || mul_gain->op != GGML_OP_MUL) {
        return false;
    }
    const ggml_tensor * cur        = sub_n->src[0];
    const ggml_tensor * mul_forget = sub_n->src[1];
    if (!cur || !mul_forget || mul_forget->op != GGML_OP_MUL) {
        return false;
    }
    const ggml_tensor * forget_t = (mul_forget->src[1] == cur) ? mul_forget->src[0]
                                 : (mul_forget->src[0] == cur ? mul_forget->src[1] : nullptr);
    if (!is_unary(forget_t, GGML_UNARY_OP_TANH)) {
        return false;
    }
    const ggml_tensor * gain_t = nullptr;
    const ggml_tensor * msg    = nullptr;
    if (is_unary(mul_gain->src[0], GGML_UNARY_OP_TANH)) {
        gain_t = mul_gain->src[0];
        msg    = mul_gain->src[1];
    } else if (is_unary(mul_gain->src[1], GGML_UNARY_OP_TANH)) {
        gain_t = mul_gain->src[1];
        msg    = mul_gain->src[0];
    } else {
        return false;
    }
    const ggml_tensor * mm_forget = forget_t->src[0];
    const ggml_tensor * mm_gain   = gain_t->src[0];
    if (!mm_forget || !mm_gain || mm_forget->op != GGML_OP_MUL_MAT || mm_gain->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const ggml_tensor * gate = mm_forget->src[1];
    if (!gate || mm_gain->src[1] != gate || gate->op != GGML_OP_MUL_MAT || !f32c(gate)) {
        return false;
    }
    const ggml_tensor * w_forget = mm_forget->src[0];
    const ggml_tensor * w_gain   = mm_gain->src[0];
    const ggml_tensor * w_down   = gate->src[0];
    const ggml_tensor * cat_n    = gate->src[1];
    if (!cat_n || cat_n->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cat_n, 0) != 0) {
        return false;
    }
    const ggml_tensor * rn_cur = cat_n->src[0];
    const ggml_tensor * rn_msg = cat_n->src[1];
    if (!rn_cur || !rn_msg || rn_cur->op != GGML_OP_RMS_NORM || rn_msg->op != GGML_OP_RMS_NORM) {
        return false;
    }
    if (rn_cur->src[0] != cur || rn_msg->src[0] != msg) {
        return false;
    }
    const float eps_c = ggml_get_op_params_f32(rn_cur, 0);
    const float eps_m = ggml_get_op_params_f32(rn_msg, 0);
    if (eps_c != eps_m) {
        return false;
    }

    const int64_t E = add_out->ne[0];
    const int64_t T = add_out->ne[1];
    const int64_t R = gate->ne[0];
    if (E <= 0 || T <= 0 || R <= 0 || gate->ne[1] != T || gate->ne[2] != 1 || gate->ne[3] != 1) {
        return false;
    }
    if (!f32c(w_down) || !f32c(w_gain) || !f32c(w_forget) ||
        w_down->ne[0] != 2 * E || w_down->ne[1] != R || w_down->ne[2] != 1 || w_down->ne[3] != 1 ||
        w_gain->ne[0] != R || w_gain->ne[1] != E || w_gain->ne[2] != 1 || w_gain->ne[3] != 1 ||
        w_forget->ne[0] != R || w_forget->ne[1] != E || w_forget->ne[2] != 1 || w_forget->ne[3] != 1) {
        return false;
    }

    std::vector<const ggml_tensor *> internal = {
        sub_n, mul_forget, mul_gain, forget_t, gain_t, mm_forget, mm_gain, gate, cat_n, rn_cur, rn_msg
    };

    // Unwrap optional CONT on msg (eliminates strided message copy at T=2..8!) and cur!
    const ggml_tensor * msg_in = msg;
    if (msg->op == GGML_OP_CONT && msg->src[0] != nullptr && msg->src[0]->type == GGML_TYPE_F32 &&
        msg->src[0]->nb[0] == sizeof(float) && (msg->src[0]->nb[1] % sizeof(float)) == 0 &&
        msg->src[0]->ne[0] == E && msg->src[0]->ne[1] == T && msg->src[0]->ne[2] == 1 && msg->src[0]->ne[3] == 1) {
        std::vector<const ggml_tensor *> try_int = internal;
        try_int.push_back(msg);
        std::vector<const ggml_tensor *> try_all = try_int;
        try_all.push_back(add_out);
        if (verify_chain_closed(ctx, try_int, try_all, claimed)) {
            internal = try_int;
            msg_in   = msg->src[0];
        }
    }
    const ggml_tensor * cur_in = cur;
    if (cur->op == GGML_OP_CONT && cur->src[0] != nullptr && cur->src[0]->type == GGML_TYPE_F32 &&
        cur->src[0]->nb[0] == sizeof(float) && (cur->src[0]->nb[1] % sizeof(float)) == 0 &&
        cur->src[0]->ne[0] == E && cur->src[0]->ne[1] == T && cur->src[0]->ne[2] == 1 && cur->src[0]->ne[3] == 1) {
        std::vector<const ggml_tensor *> try_int = internal;
        try_int.push_back(cur);
        std::vector<const ggml_tensor *> try_all = try_int;
        try_all.push_back(add_out);
        if (verify_chain_closed(ctx, try_int, try_all, claimed)) {
            internal = try_int;
            cur_in   = cur->src[0];
        }
    }
    if (!cur_in || !msg_in || cur_in->type != GGML_TYPE_F32 || msg_in->type != GGML_TYPE_F32 ||
        cur_in->ne[0] != E || cur_in->ne[1] != T || cur_in->ne[2] != 1 || cur_in->ne[3] != 1 ||
        msg_in->ne[0] != E || msg_in->ne[1] != T || msg_in->ne[2] != 1 || msg_in->ne[3] != 1 ||
        cur_in->nb[0] != sizeof(float) || msg_in->nb[0] != sizeof(float) ||
        (cur_in->nb[1] % sizeof(float)) != 0 || (msg_in->nb[1] % sizeof(float)) != 0) {
        return false;
    }

    std::vector<const ggml_tensor *> all_chain = internal;
    all_chain.push_back(add_out);
    if (!verify_chain_closed(ctx, internal, all_chain, claimed)) {
        return false;
    }

    out = ggml_cuda_ink2_anchor{};
    out.kind            = INK2_FUSE_CONTROL;
    out.dst             = add_out;
    out.ctrl_count      = 1;
    out.ctrl[0].cur     = cur_in;
    out.ctrl[0].msg     = msg_in;
    out.ctrl[0].w_down  = w_down;
    out.ctrl[0].w_gain  = w_gain;
    out.ctrl[0].w_forget = w_forget;
    out.ctrl[0].gate_buf = const_cast<ggml_tensor *>(gate);
    out.ctrl[0].dst     = add_out;
    out.ctrl[0].rms_eps = eps_c;
    out.elided          = internal;
    out.extra_writes.push_back(gate); // Kernel 1 writes gate_buf, Kernel 2 reads it
    add_unique_keep_live(out.keep_live, cur_in);
    add_unique_keep_live(out.keep_live, msg_in);
    add_unique_keep_live(out.keep_live, w_down);
    add_unique_keep_live(out.keep_live, w_gain);
    add_unique_keep_live(out.keep_live, w_forget);
    add_unique_keep_live(out.keep_live, gate);
    return true;
}

// Check C7R buffer-lifetime safety for a single anchor (when check_addresses == true)
inline bool anchor_is_address_safe(
        const plan_ctx & ctx,
        const ggml_cgraph * cgraph,
        const ggml_cuda_ink2_anchor & an,
        const std::unordered_set<const ggml_tensor *> & skip_set,
        const std::unordered_map<const ggml_tensor *, ggml_cuda_ink2_anchor> & anchors) {
    // Collect all inputs read by this anchor along with their producer position in cgraph
    struct in_rec {
        const ggml_tensor * t;
        int prod_pos;
    };
    std::vector<in_rec> inputs;
    auto add_in = [&](const ggml_tensor * t) {
        if (!t || !t->data) return;
        const ggml_tensor * r = t;
        while (r->view_src) r = r->view_src;
        auto pit = ctx.pos.find(r);
        const int ppos = (pit != ctx.pos.end()) ? pit->second : -1;
        inputs.push_back({ t, ppos });
    };
    switch (an.kind) {
        case INK2_FUSE_SITU:
            add_in(an.situ_gate); add_in(an.situ_up);
            break;
        case INK2_FUSE_CLIP:
            add_in(an.clip_in); add_in(an.clip_scale); add_in(an.clip_tau);
            break;
        case INK2_FUSE_REL_BIAS_FA_MASK:
            add_in(an.rb_rel_bias); add_in(an.rb_r); add_in(an.rb_sinks);
            add_in(an.rb_distances); add_in(an.rb_mask);
            add_in(an.rb_r_scale); add_in(an.rb_r_tau);
            break;
        case INK2_FUSE_CONVOLVE:
            add_in(an.conv_cur);
            if (an.conv_rs_get_rows != nullptr && skip_set.count(an.conv_rs_get_rows)) {
                add_in(an.conv_state_buf);
                add_in(an.conv_rs_idxs);
            } else {
                add_in(an.conv_past);
            }
            add_in(an.conv_weight); add_in(an.conv_dynamic);
            add_in(an.conv_res); add_in(an.conv_kv_idxs);
            break;
        case INK2_FUSE_MIX:
            for (int m = 0; m < an.mix_M; ++m) add_in(an.mix_states[m]);
            add_in(an.mix_query);
            if (an.mix_has_norm) {
                for (int j = 0; j < an.mix_n_norm_outs; ++j) add_in(an.mix_norm_gamma[j]);
            }
            break;
        case INK2_FUSE_CONTROL:
        case INK2_FUSE_CONTROL_3X:
            for (int c = 0; c < an.ctrl_count; ++c) {
                add_in(an.ctrl[c].cur); add_in(an.ctrl[c].msg);
                add_in(an.ctrl[c].w_down); add_in(an.ctrl[c].w_gain); add_in(an.ctrl[c].w_forget);
            }
            break;
        case INK2_FUSE_RMS_NORM_3X:
            for (int j = 0; j < 3; ++j) {
                add_in(an.rn3_x[j]); add_in(an.rn3_gamma[j]);
            }
            break;
        default:
            return false;
    }

    // Collect all output buffers written by this anchor, along with the cgraph position where each
    // extra_write buffer becomes live (-1 for persistent external buffer views such as conv_cells;
    // ctx.pos[ew] for gallocr-allocated compute outputs such as CONTROL_3X gate_bufs / 3x outputs).
    struct ew_rec {
        const ggml_tensor * t;
        int alloc_pos;
    };
    std::vector<const ggml_tensor *> outputs;
    std::vector<ew_rec>              ew_recs;
    if (an.dst && an.dst->data) outputs.push_back(an.dst);
    for (const ggml_tensor * ew : an.extra_writes) {
        if (ew && ew->data) {
            outputs.push_back(ew);
            int apos = -1;
            if (ew->view_src == nullptr) {
                auto pit = ctx.pos.find(ew);
                if (pit != ctx.pos.end()) {
                    apos = pit->second;
                }
            }
            ew_recs.push_back({ ew, apos });
        }
    }

    const bool allow_ns_slice = ns_slice_c7r_enabled();

    // Rule A: No computed node strictly between [min_pos, anchor_pos) may overwrite an already-produced input
    // (i.e. at p > inp.prod_pos) or collide with an already-live extra_write output buffer (at p > ew.alloc_pos).
    for (int p = std::max(0, an.min_pos); p < an.anchor_pos; ++p) {
        const ggml_tensor * mid = cgraph->nodes[p];
        if (!mid || is_noop_node(mid) || skip_set.count(mid)) {
            continue;
        }
        auto ait = anchors.find(mid);
        auto check_writer = [&](const ggml_tensor * w, bool is_disjoint_conv_cell) -> bool {
            for (const in_rec & inp : inputs) {
                if (p <= inp.prod_pos) {
                    continue; // at or before inp's own producer -> overwritten when inp is produced
                }
                if (ranges_overlap_conv_aware(w, inp.t, allow_ns_slice)) {
                    // Exception: for CONVOLVE direct-state read (ns==1), another CONVOLVE in the same layer
                    // writes a disjoint channel slice of `state_buf`.
                    if (is_disjoint_conv_cell && an.kind == INK2_FUSE_CONVOLVE && inp.t == an.conv_state_buf) {
                        continue;
                    }
                    return false;
                }
            }
            for (const ew_rec & ew : ew_recs) {
                if (p <= ew.alloc_pos) {
                    continue; // ew was not allocated yet at p; any prior buffer at this address was freed <= ew.alloc_pos < anchor_pos
                }
                if (ranges_overlap_conv_aware(w, ew.t, allow_ns_slice)) {
                    return false;
                }
            }
            return true;
        };
        if (ait != anchors.end()) {
            const bool same_conv_state =
                an.kind == INK2_FUSE_CONVOLVE && ait->second.kind == INK2_FUSE_CONVOLVE &&
                an.conv_state_buf != nullptr && ait->second.conv_state_buf == an.conv_state_buf &&
                (an.conv_state_off_f + an.conv_cur->ne[0] * 3 <= ait->second.conv_state_off_f ||
                 ait->second.conv_state_off_f + ait->second.conv_cur->ne[0] * 3 <= an.conv_state_off_f);
            if (!check_writer(ait->second.dst, false)) return false;
            for (const ggml_tensor * ew : ait->second.extra_writes) {
                if (!check_writer(ew, same_conv_state)) return false;
            }
        } else {
            const ggml_tensor * w = (mid->op == GGML_OP_CPY && mid->src[1] && mid->src[1] != mid) ? mid->src[1] : mid;
            if (!check_writer(w, false)) return false;
        }
        // Also check no un-elided node after ew.alloc_pos (in (ew.alloc_pos, anchor_pos)) READS one of our delayed extra_writes
        if (!ew_recs.empty()) {
            auto check_reader = [&](const ggml_tensor * ms) -> bool {
                if (!ms || ms == mid) return true;
                for (const ew_rec & ew : ew_recs) {
                    if (p <= ew.alloc_pos) {
                        continue;
                    }
                    if (ranges_overlap_conv_aware(ms, ew.t, allow_ns_slice)) return false;
                }
                return true;
            };
            if (ait != anchors.end()) {
                for (const ggml_tensor * kl : ait->second.keep_live) {
                    if (!check_reader(kl)) return false;
                }
            } else {
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    if (!check_reader(mid->src[s])) return false;
                }
            }
        }
    }

    // Rule B: Anchor's outputs must not overlap its inputs (except safe same-index / register-loaded cases)
    for (const ggml_tensor * outp : outputs) {
        for (const in_rec & inp : inputs) {
            if (!ranges_overlap_conv_aware(outp, inp.t, allow_ns_slice)) {
                continue;
            }
            // Safe exceptions:
            // 1. CONVOLVE cell_k into state_buf when direct_state_read (ns==1): each thread reads past into regs first
            if (an.kind == INK2_FUSE_CONVOLVE && inp.t == an.conv_state_buf) {
                bool is_cell = false;
                for (int k = 0; k < an.conv_n_roll; ++k) {
                    if (outp == an.conv_cells[k]) { is_cell = true; break; }
                }
                if (is_cell) continue;
            }
            // 2. CLIP exact in-place alias (same start ptr and size, clip_in)
            if (an.kind == INK2_FUSE_CLIP && outp == an.dst && inp.t == an.clip_in &&
                outp->data == inp.t->data && ggml_nbytes(outp) == ggml_nbytes(inp.t)) {
                continue;
            }
            return false;
        }
    }

    // Rule C: For CONTROL_3X, the 3 gate_bufs and 3 dsts must be pairwise disjoint
    if (an.kind == INK2_FUSE_CONTROL_3X) {
        for (int a = 0; a < 3; ++a) {
            for (int b = a + 1; b < 3; ++b) {
                if (ranges_overlap(an.ctrl[a].gate_buf, an.ctrl[b].gate_buf) ||
                    ranges_overlap(an.ctrl[a].dst,      an.ctrl[b].dst) ||
                    ranges_overlap(an.ctrl[a].gate_buf, an.ctrl[b].dst) ||
                    ranges_overlap(an.ctrl[b].gate_buf, an.ctrl[a].dst)) {
                    return false;
                }
            }
            if (ranges_overlap(an.ctrl[a].gate_buf, an.ctrl[a].dst)) {
                return false;
            }
        }
    }
    if (an.kind == INK2_FUSE_CONTROL) {
        if (ranges_overlap(an.ctrl[0].gate_buf, an.ctrl[0].dst)) {
            return false;
        }
    }
    if (an.kind == INK2_FUSE_MIX && an.mix_has_norm && an.mix_n_norm_outs == 3) {
        for (int a = 0; a < 3; ++a) {
            for (int b = a + 1; b < 3; ++b) {
                if (ranges_overlap(an.mix_norm_dst[a], an.mix_norm_dst[b])) {
                    return false;
                }
            }
        }
    }
    if (an.kind == INK2_FUSE_RMS_NORM_3X) {
        for (int a = 0; a < 3; ++a) {
            for (int b = a + 1; b < 3; ++b) {
                if (ranges_overlap(an.rn3_dst[a], an.rn3_dst[b])) {
                    return false;
                }
            }
        }
    }

    return true;
}

inline void finalize_anchor_positions(const plan_ctx & ctx, ggml_cuda_ink2_anchor & an) {
    an.anchor_pos = ctx.pos.at(an.dst);
    int mn = an.anchor_pos;
    for (const ggml_tensor * e : an.elided) {
        auto it = ctx.pos.find(e);
        if (it != ctx.pos.end() && it->second < mn) {
            mn = it->second;
        }
    }
    an.min_pos = mn;
}

} // namespace ggml_ink2_plan_detail

inline void ggml_ink2_fuse_plan_build(const ggml_cgraph * cgraph, ggml_cuda_ink2_plan & plan, bool check_addresses) {
    using namespace ggml_ink2_plan_detail;
    plan = ggml_cuda_ink2_plan{};
    if (!cgraph || cgraph->n_nodes <= 0) {
        return;
    }

    // One op-code pass buckets the possible anchors (ascending node order); every later pass visits only its bucket.
    static thread_local std::vector<int> c_conv, c_mask, c_main, c_clip, c_rms;
    for (auto * v : { &c_conv, &c_mask, &c_main, &c_clip, &c_rms }) v->clear();
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (!n) continue;
        // the operand op checks repeat the first rejects of the matching try_match_* function
        const ggml_tensor * s0 = n->src[0];
        const ggml_tensor * s1 = n->src[1];
        switch (n->op) {
            case GGML_OP_SCALE:
                if (s0 && s0->op == GGML_OP_ADD) c_conv.push_back(i);
                break;
            case GGML_OP_CPY:
                if (is_cast_op(n)) c_mask.push_back(i);
                break;
            case GGML_OP_SET_ROWS:
                c_mask.push_back(i);
                break;
            case GGML_OP_MUL:
                if (s0 && s0->op == GGML_OP_MUL)   c_main.push_back(i);  // SITU
                if (s1 && s1->op == GGML_OP_CLAMP) c_clip.push_back(i);  // CLIP
                break;
            case GGML_OP_MUL_MAT:
                if (s0 && s1 && s0->op == GGML_OP_CONT && s1->op == GGML_OP_SOFT_MAX) c_main.push_back(i);  // MIX
                break;
            case GGML_OP_ADD:
                if (s0 && s1 && s0->op == GGML_OP_SUB && s1->op == GGML_OP_MUL) c_main.push_back(i);  // CONTROL
                break;
            case GGML_OP_RMS_NORM:
                c_rms.push_back(i);
                break;
            default:
                break;
        }
    }

    plan_ctx  ctx(cgraph);
    claim_set claimed{ ctx };

    auto commit_anchor = [&](ggml_cuda_ink2_anchor & an) {
        finalize_anchor_positions(ctx, an);
        claimed.insert(an.dst);
        for (const ggml_tensor * e : an.elided) {
            claimed.insert(e);
            plan.skip.insert(e);
        }
        plan.anchors[an.dst] = std::move(an);
    };

    // Pass 1: Match primary patterns in priority order (CONVOLVE first so it can absorb k_clip/v_norm/res_add;
    // then REL_BIAS_FA_MASK; then SITU, MIX, CONTROL; then remaining CLIPs!)
    // (the matchers write `an` only when they succeed, and commit_anchor moves it out)
    ggml_cuda_ink2_anchor an;
    for (const int i : c_conv) {
        ggml_tensor * n = cgraph->nodes[i];
        if (!claimed.count(n) && try_match_convolve(ctx, n, claimed, an)) {
            commit_anchor(an);
        }
    }
    for (const int i : c_mask) {
        ggml_tensor * n = cgraph->nodes[i];
        if (!claimed.count(n) && try_match_rel_bias_fa_mask(ctx, n, claimed, an)) {
            commit_anchor(an);
        }
    }
    for (const int i : c_main) {
        ggml_tensor * n = cgraph->nodes[i];
        if (claimed.count(n)) continue;
        if (n->op == GGML_OP_MUL     ? try_match_situ(ctx, n, claimed, an) :
            n->op == GGML_OP_MUL_MAT ? try_match_mix(ctx, n, claimed, an) :
                                       try_match_control(ctx, n, claimed, an)) {
            commit_anchor(an);
        }
    }
    for (const int i : c_clip) {
        ggml_tensor * n = cgraph->nodes[i];
        if (!claimed.count(n) && try_match_clip(ctx, n, claimed, an)) {
            commit_anchor(an);
        }
    }

    // Pass 2: Absorb standalone r_clip into REL_BIAS_FA_MASK when r_clip's sole consumer is the elided MUL_MAT!
    {
        std::vector<const ggml_tensor *> rb_keys;
        for (const auto & kv : plan.anchors) {
            if (kv.second.kind == INK2_FUSE_REL_BIAS_FA_MASK && !kv.second.rb_fuse_r_clip) {
                rb_keys.push_back(kv.first);
            }
        }
        for (const ggml_tensor * rb_key : rb_keys) {
            auto rbit = plan.anchors.find(rb_key);
            if (rbit == plan.anchors.end()) {
                continue;
            }
            ggml_cuda_ink2_anchor & rb = rbit->second;
            auto rit = plan.anchors.find(rb.rb_r);
            if (rit == plan.anchors.end() || rit->second.kind != INK2_FUSE_CLIP) {
                continue;
            }
            const ggml_tensor * r_node = rb.rb_r;
            if ((r_node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || global_uses(cgraph, r_node) != 1) {
                continue;
            }
            // Merge r_clip into rb!
            ggml_cuda_ink2_anchor rclip = std::move(rit->second);
            plan.anchors.erase(rit);
            rb.rb_fuse_r_clip = true;
            rb.rb_r           = rclip.clip_in;
            rb.rb_r_scale     = rclip.clip_scale;
            rb.rb_r_tau       = rclip.clip_tau;
            rb.rb_r_eps       = rclip.clip_eps;
            rb.rb_r_thr       = rclip.clip_thr;
            rb.rb_r_cmin      = rclip.clip_cmin;
            rb.rb_r_cmax      = rclip.clip_cmax;
            rb.elided.push_back(r_node);
            plan.skip.insert(r_node);
            for (const ggml_tensor * e : rclip.elided) {
                rb.elided.push_back(e);
            }
            // Rebuild keep_live (replace r_node with rclip's keep_live)
            rb.keep_live.erase(std::remove(rb.keep_live.begin(), rb.keep_live.end(), r_node), rb.keep_live.end());
            for (ggml_tensor * kl : rclip.keep_live) {
                add_unique_keep_live(rb.keep_live, kl);
            }
            finalize_anchor_positions(ctx, rb);
        }
    }

    // Pass 3: Batch 3 independent consecutive INK2_FUSE_CONTROL anchors (Q/K/V loop controllers) into INK2_FUSE_CONTROL_3X
    {
        std::vector<ggml_tensor *> ctrl_anchors;
        for (const int i : c_main) {  // a CONTROL anchor is its ADD
            ggml_tensor * n = cgraph->nodes[i];
            if (n->op != GGML_OP_ADD) continue;
            auto it = plan.anchors.find(n);
            if (it != plan.anchors.end() && it->second.kind == INK2_FUSE_CONTROL) {
                ctrl_anchors.push_back(n);
            }
        }
        for (size_t idx = 0; idx + 2 < ctrl_anchors.size(); ) {
            const auto & a0 = plan.anchors.at(ctrl_anchors[idx + 0]);
            const auto & a1 = plan.anchors.at(ctrl_anchors[idx + 1]);
            const auto & a2 = plan.anchors.at(ctrl_anchors[idx + 2]);
            const int64_t E0 = a0.dst->ne[0], T0 = a0.dst->ne[1], R0 = a0.ctrl[0].gate_buf->ne[0];
            bool same_shape =
                a1.dst->ne[0] == E0 && a1.dst->ne[1] == T0 && a1.ctrl[0].gate_buf->ne[0] == R0 &&
                a2.dst->ne[0] == E0 && a2.dst->ne[1] == T0 && a2.ctrl[0].gate_buf->ne[0] == R0 &&
                a0.ctrl[0].rms_eps == a1.ctrl[0].rms_eps && a1.ctrl[0].rms_eps == a2.ctrl[0].rms_eps;
            // Ensure a0/a1's outputs are not consumed before a2's anchor_pos and no unrelated compute runs between them
            bool indep = same_shape && a0.anchor_pos < a1.anchor_pos && a1.anchor_pos < a2.anchor_pos;
            if (indep) {
                // Check no consumer of a0.dst or a1.dst appears before a2.anchor_pos
                for (const ggml_tensor * d_early : { (const ggml_tensor *) a0.dst, (const ggml_tensor *) a1.dst }) {
                    auto cit = ctx.consumers.find(d_early);
                    if (cit != ctx.consumers.end()) {
                        for (const ggml_tensor * cu : cit->second) {
                            auto pit = ctx.pos.find(cu);
                            if (pit != ctx.pos.end() && pit->second <= a2.anchor_pos) {
                                indep = false;
                                break;
                            }
                        }
                    }
                    if (!indep) break;
                }
                // Check all nodes between a0.anchor_pos and a2.anchor_pos are elided/noop/a1/a2
                for (int p = a0.anchor_pos + 1; indep && p < a2.anchor_pos; ++p) {
                    const ggml_tensor * mid = cgraph->nodes[p];
                    if (is_noop_node(mid) || plan.skip.count(mid) || mid == a1.dst) {
                        continue;
                    }
                    indep = false;
                }
            }
            if (indep) {
                ggml_cuda_ink2_anchor merged{};
                merged.kind       = INK2_FUSE_CONTROL_3X;
                merged.dst        = a2.dst;
                merged.ctrl_count = 3;
                merged.ctrl[0]    = a0.ctrl[0];
                merged.ctrl[1]    = a1.ctrl[0];
                merged.ctrl[2]    = a2.ctrl[0];
                merged.extra_writes.push_back(a0.dst);
                merged.extra_writes.push_back(a1.dst);
                merged.extra_writes.push_back(a0.ctrl[0].gate_buf);
                merged.extra_writes.push_back(a1.ctrl[0].gate_buf);
                merged.extra_writes.push_back(a2.ctrl[0].gate_buf);
                merged.elided.push_back(a0.dst);
                merged.elided.push_back(a1.dst);
                plan.skip.insert(a0.dst);
                plan.skip.insert(a1.dst);
                for (const auto * src_a : { &a0, &a1, &a2 }) {
                    for (const ggml_tensor * e : src_a->elided) merged.elided.push_back(e);
                    for (ggml_tensor * kl : src_a->keep_live)   add_unique_keep_live(merged.keep_live, kl);
                }
                finalize_anchor_positions(ctx, merged);
                ggml_tensor * k0 = a0.dst;
                ggml_tensor * k1 = a1.dst;
                ggml_tensor * k2 = a2.dst;
                plan.anchors.erase(k0);
                plan.anchors.erase(k1);
                plan.anchors[k2] = std::move(merged);
                idx += 3;
            } else {
                idx += 1;
            }
        }
    }

    // Pass 4: Batch 3 consecutive independent RMS_NORM+MUL(gamma) pairs (after looped Q/K/V controls) -> INK2_FUSE_RMS_NORM_3X
    {
        int next = 0;  // first node not consumed by the previous match
        for (const int i : c_rms) {
            if (i < next || i + 5 >= cgraph->n_nodes) continue;
            ggml_tensor * r0 = cgraph->nodes[i + 0];
            ggml_tensor * m0 = cgraph->nodes[i + 1];
            ggml_tensor * r1 = cgraph->nodes[i + 2];
            ggml_tensor * m1 = cgraph->nodes[i + 3];
            ggml_tensor * r2 = cgraph->nodes[i + 4];
            ggml_tensor * m2 = cgraph->nodes[i + 5];
            if (!r0 || !m0 || !r1 || !m1 || !r2 || !m2) continue;
            if (r0->op != GGML_OP_RMS_NORM || m0->op != GGML_OP_MUL ||
                r1->op != GGML_OP_RMS_NORM || m1->op != GGML_OP_MUL ||
                r2->op != GGML_OP_RMS_NORM || m2->op != GGML_OP_MUL) continue;
            if (claimed.count(r0) || claimed.count(m0) || claimed.count(r1) ||
                claimed.count(m1) || claimed.count(r2) || claimed.count(m2)) continue;
            auto get_gamma = [](const ggml_tensor * rn, const ggml_tensor * mul) -> const ggml_tensor * {
                if (!f32c(rn) || !f32c(mul) || !ggml_are_same_shape(rn, mul) || rn->ne[2] != 1 || rn->ne[3] != 1) return nullptr;
                const ggml_tensor * g = (mul->src[0] == rn) ? mul->src[1] : (mul->src[1] == rn ? mul->src[0] : nullptr);
                if (!g || !f32c(g) || g->ne[0] != rn->ne[0] || g->ne[1] != 1 || g->ne[2] != 1 || g->ne[3] != 1) return nullptr;
                return g;
            };
            const ggml_tensor * g0 = get_gamma(r0, m0);
            const ggml_tensor * g1 = get_gamma(r1, m1);
            const ggml_tensor * g2 = get_gamma(r2, m2);
            if (!g0 || !g1 || !g2) continue;
            const ggml_tensor * x0 = r0->src[0];
            const ggml_tensor * x1 = r1->src[0];
            const ggml_tensor * x2 = r2->src[0];
            if (!f32c(x0) || !f32c(x1) || !f32c(x2)) continue;
            if (!ggml_are_same_shape(x0, x1) || !ggml_are_same_shape(x0, x2)) continue;
            if (x1 == m0 || x2 == m0 || x2 == m1 || g1 == m0 || g2 == m0 || g2 == m1) continue;
            const float e0 = ggml_get_op_params_f32(r0, 0);
            if (e0 != ggml_get_op_params_f32(r1, 0) || e0 != ggml_get_op_params_f32(r2, 0)) continue;
            std::vector<const ggml_tensor *> internal = { r0, r1, r2 };
            std::vector<const ggml_tensor *> all_c    = { r0, m0, r1, m1, r2, m2 };
            if (!verify_chain_closed(ctx, internal, all_c, claimed)) continue;

            ggml_cuda_ink2_anchor an{};
            an.kind = INK2_FUSE_RMS_NORM_3X;
            an.dst  = m2;
            an.rn3_x     = { x0, x1, x2 };
            an.rn3_gamma = { g0, g1, g2 };
            an.rn3_dst   = { m0, m1, m2 };
            an.rn3_eps   = e0;
            an.extra_writes = { m0, m1 };
            an.elided = { r0, m0, r1, m1, r2 };
            for (int j = 0; j < 3; ++j) {
                add_unique_keep_live(an.keep_live, an.rn3_x[j]);
                add_unique_keep_live(an.keep_live, an.rn3_gamma[j]);
            }
            commit_anchor(an);
            next = i + 6;
        }
    }

    // Pass 5: C7R iterative buffer-lifetime validation (when check_addresses == true)
    if (check_addresses && !plan.anchors.empty()) {
        bool changed = true;
        while (changed) {
            changed = false;
            std::vector<const ggml_tensor *> bad;
            for (const auto & kv : plan.anchors) {
                if (!anchor_is_address_safe(ctx, cgraph, kv.second, plan.skip, plan.anchors)) {
                    bad.push_back(kv.first);
                }
            }
            for (const ggml_tensor * k : bad) {
                auto it = plan.anchors.find(k);
                if (it != plan.anchors.end()) {
                    for (const ggml_tensor * e : it->second.elided) {
                        plan.skip.erase(e);
                    }
                    plan.anchors.erase(it);
                    plan.n_unsafe++;
                    changed = true;
                }
            }
        }
    }

    // Pass 6: Direct RS-state read (elide rs_state GET_ROWS when ns == 1 and ALL its consumers are surviving fused CONVOLVEs)
    {
        std::unordered_map<const ggml_tensor *, std::vector<ggml_cuda_ink2_anchor *>> by_rs_gr;
        for (auto & kv : plan.anchors) {
            auto & an = kv.second;
            if (an.kind == INK2_FUSE_CONVOLVE && an.conv_ns == 1 && an.conv_rs_get_rows != nullptr) {
                by_rs_gr[an.conv_rs_get_rows].push_back(&an);
            }
        }
        for (auto & kv : by_rs_gr) {
            const ggml_tensor * gr = kv.first;
            if (!gr || (gr->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || plan.skip.count(gr) || plan.anchors.count(gr)) {
                continue;
            }
            // gr -> reshape_3d (history) -> views (past_v) -> fused convolves
            auto gcit = ctx.consumers.find(gr);
            if (gcit == ctx.consumers.end() || gcit->second.size() != 1) continue;
            const ggml_tensor * hist = gcit->second.front();
            if (!hist || hist->op != GGML_OP_RESHAPE || global_uses(cgraph, gr) != 1) continue;
            auto hcit = ctx.consumers.find(hist);
            if (hcit == ctx.consumers.end()) continue;
            if ((int) hcit->second.size() != (int) kv.second.size() || global_uses(cgraph, hist) != (int) kv.second.size()) {
                continue;
            }
            // Verify every view consumer of hist matches one of our surviving convolves
            bool all_ok = true;
            int max_conv_pos = -1;
            const ggml_tensor * state_buf = kv.second[0]->conv_state_buf;
            const ggml_tensor * rs_idxs   = kv.second[0]->conv_rs_idxs;
            if (!state_buf || !rs_idxs || (check_addresses && (!state_buf->data || !rs_idxs->data))) {
                continue;
            }
            const ggml_tensor * state_root = state_buf;
            while (state_root->view_src && state_root->view_src != state_root) state_root = state_root->view_src;
            const ggml_tensor * rs_idxs_root = rs_idxs;
            while (rs_idxs_root->view_src && rs_idxs_root->view_src != rs_idxs_root) rs_idxs_root = rs_idxs_root->view_src;
            std::unordered_set<const ggml_tensor *> our_convs;
            for (size_t ai = 0; ai < kv.second.size(); ++ai) {
                const ggml_cuda_ink2_anchor * an = kv.second[ai];
                our_convs.insert(an->dst);
                if (an->anchor_pos > max_conv_pos) {
                    max_conv_pos = an->anchor_pos;
                }
                if (an->conv_state_buf != state_buf || an->conv_rs_idxs != rs_idxs) {
                    all_ok = false;
                }
                // Verify channel slices across our_convs are pairwise disjoint so earlier convolves writing
                // their own slice cannot clobber a later convolve's direct read even when rs_row == kv_head.
                const int64_t a0 = an->conv_state_off_f;
                const int64_t a1 = a0 + an->conv_cur->ne[0] * 3;
                for (size_t bi = ai + 1; bi < kv.second.size(); ++bi) {
                    const ggml_cuda_ink2_anchor * bn = kv.second[bi];
                    const int64_t b0 = bn->conv_state_off_f;
                    const int64_t b1 = b0 + bn->conv_cur->ne[0] * 3;
                    if (a0 < b1 && b0 < a1) {
                        all_ok = false;
                    }
                }
            }
            for (const ggml_tensor * hv : hcit->second) {
                bool found = false;
                for (const ggml_cuda_ink2_anchor * an : kv.second) {
                    if (an->conv_past == hv) { found = true; break; }
                }
                if (!found) { all_ok = false; break; }
            }
            // Verify no non-empty node in (gr_pos, max_conv_pos] mutates state_buf or overwrites rs_idxs
            // (including split-input copies like ROCm0#s_copy_main#0 that gallocr may free after gr if not kept live,
            // and other fused anchors' extra_writes!).
            const int gr_pos = ctx.pos.at(gr);
            auto check_writer_against_rs = [&](const ggml_tensor * w, bool allow_state_buf) -> bool {
                if (!w) return true;
                const ggml_tensor * w_root = w;
                while (w_root->view_src && w_root->view_src != w_root) w_root = w_root->view_src;
                if (!allow_state_buf && (w_root == state_root || (check_addresses && ranges_overlap(w, state_buf)))) {
                    return false;
                }
                if (w == rs_idxs || w_root == rs_idxs_root || (check_addresses && ranges_overlap(w, rs_idxs))) {
                    return false;
                }
                return true;
            };
            for (int p = gr_pos + 1; all_ok && p <= max_conv_pos; ++p) {
                const ggml_tensor * mid = cgraph->nodes[p];
                if (!mid || is_noop_node(mid) || plan.skip.count(mid) || ggml_nelements(mid) == 0) {
                    continue;
                }
                auto ait = plan.anchors.find(mid);
                if (our_convs.count(mid)) {
                    if (ait != plan.anchors.end()) {
                        // Our own convolve may write its disjoint conv_cells in state_buf, but must NEVER
                        // alias rs_idxs (nor overlap state_buf with its non-cell dst).
                        if (!check_writer_against_rs(ait->second.dst, false)) {
                            all_ok = false;
                        }
                        for (const ggml_tensor * ew : ait->second.extra_writes) {
                            if (!check_writer_against_rs(ew, true)) {
                                all_ok = false;
                            }
                        }
                    }
                    continue;
                }
                if (ait != plan.anchors.end()) {
                    if (!check_writer_against_rs(ait->second.dst, false)) {
                        all_ok = false;
                    }
                    for (const ggml_tensor * ew : ait->second.extra_writes) {
                        if (!check_writer_against_rs(ew, false)) {
                            all_ok = false;
                        }
                    }
                } else {
                    const ggml_tensor * w = (mid->op == GGML_OP_CPY && mid->src[1] && mid->src[1] != mid) ? mid->src[1] : mid;
                    if (!check_writer_against_rs(w, false)) {
                        all_ok = false;
                    }
                }
            }
            if (!all_ok) continue;
            // For each convolve, add keep_live on state_buf & rs_idxs (and mark gr elided!)
            plan.skip.insert(gr);
            plan.skip.insert(hist);
            for (ggml_cuda_ink2_anchor * an : kv.second) {
                add_unique_keep_live(an->keep_live, an->conv_state_buf);
                add_unique_keep_live(an->keep_live, an->conv_rs_idxs);
                if (gr_pos < an->min_pos) {
                    an->min_pos = gr_pos;
                }
            }
            plan.n_conv_rs_elided++;
        }
        // Clear conv_rs_get_rows on convolves whose GET_ROWS was NOT elided so kernel uses conv_past
        for (auto & kv : plan.anchors) {
            auto & an = kv.second;
            if (an.kind == INK2_FUSE_CONVOLVE && an.conv_rs_get_rows != nullptr && !plan.skip.count(an.conv_rs_get_rows)) {
                an.conv_rs_get_rows = nullptr;
            }
        }
    }

    // Tally telemetry
    for (const auto & kv : plan.anchors) {
        const auto & an = kv.second;
        switch (an.kind) {
            case INK2_FUSE_SITU:             plan.n_situ++; break;
            case INK2_FUSE_CLIP:             plan.n_clip++; break;
            case INK2_FUSE_REL_BIAS_FA_MASK: plan.n_rel_bias++; if (an.rb_fuse_r_clip) plan.n_rb_r_clip++; break;
            case INK2_FUSE_CONVOLVE:
                plan.n_convolve++;
                if (an.conv_post == INK2_CONV_POST_ADD_RES)  plan.n_conv_post_res++;
                if (an.conv_post == INK2_CONV_POST_CLIP)     plan.n_conv_post_clip++;
                if (an.conv_post == INK2_CONV_POST_RMS_NORM) plan.n_conv_post_norm++;
                if (an.conv_kv_set_rows)                     plan.n_conv_kv_set++;
                break;
            case INK2_FUSE_MIX:
                plan.n_mix++;
                if (an.mix_has_norm) plan.n_mix_norm_fused += an.mix_n_norm_outs;
                break;
            case INK2_FUSE_CONTROL:          plan.n_control++; break;
            case INK2_FUSE_CONTROL_3X:       plan.n_control_3x++; break;
            case INK2_FUSE_RMS_NORM_3X:      plan.n_rms_norm_3x++; break;
            default: break;
        }
    }
}
