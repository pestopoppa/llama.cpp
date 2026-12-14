#pragma once

// C26-GDN-SUBLAYER (Arm 1 of C26-GDN-SUBLAYER-AND-MFMA-SMOKE, INF-48):
// Host-only graph planner for fusing the 10-op / 16+ node Qwen3.5/3.8 GDN decode/verify sub-layer
// into a single HIP kernel launch on MI210 (gfx90a):
//
//   CONCAT(conv_states, qkv_mixed^T)
//   + K_conv x CPY(conv_state rollback slots)   [via self-resetting atomicInc ticket]
//   + SSM_CONV + SILU(conv)
//   + L2_NORM(Q) + L2_NORM(K)
//   + ADD(alpha, dt) + SOFTPLUS + MUL(a)        [gate]
//   + SIGMOID(beta)                             [beta]
//   + GATED_DELTA_NET (+ state snapshot CPY)    [strict __fmul_rn / __fmaf_rn FP32 parity]
//   + RMS_NORM + MUL(ssm_norm) + SILU(z) + MUL  [gated output norm]
//
// Host-only C++ so the planner and buffer-lifetime rules can be unit-tested on CPU without touching MI210.
// Mirrors hc-fuse-plan.h (C7R buffer-lifetime guard) + #27301 add_alloc_dep integration in graph_optimize.

#include "ggml.h"
#include "ggml-lever-registry.h"
#include "qwen4-wave3b-plan.h"
#include "../ggml-impl.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#define GDN_SUBLAYER_TMAX           16
#define GDN_SUBLAYER_DCONV          4
#define GDN_SUBLAYER_MAX_CONV_SLOTS 16
#define GDN_SUBLAYER_MAX_STATE_K    16

struct ggml_cuda_gdn_sublayer_anchor {
    // External inputs read by the fused kernel
    const ggml_tensor * conv_st   = nullptr; // [3, C, B] F32 (or [3*C, N_slots] when conv_idx != nullptr)
    const ggml_tensor * conv_idx  = nullptr; // optional I32[B] row index when read-side conv GET_ROWS is elided
    const ggml_tensor * qkv_t     = nullptr; // [T, C, B] F32 (transposed qkv_mixed)
    const ggml_tensor * conv_w    = nullptr; // [4, C] F32
    const ggml_tensor * alpha     = nullptr; // [H_v, T, B] F32 (contiguous)
    const ggml_tensor * dt        = nullptr; // [H_v] F32
    const ggml_tensor * a         = nullptr; // [H_v] F32
    const ggml_tensor * beta      = nullptr; // [1, H_v, T, B] F32 (contiguous)
    const ggml_tensor * state_in  = nullptr; // [S_v, S_v, H_v, B] (or [D, N_slots] when state_idx != nullptr)
    const ggml_tensor * state_idx = nullptr; // optional I32[B] row index when read-side state GET_ROWS is elided
    const ggml_tensor * norm_w    = nullptr; // [S_v] F32
    const ggml_tensor * z_in      = nullptr; // [S_v, H_v, T, B] F32

    // Original un-elided conv_st / state_in and GET_ROWS nodes (for safe fallback if cache has intervening writes)
    const ggml_tensor * conv_st_orig  = nullptr;
    const ggml_tensor * conv_gr_node  = nullptr;
    int                 conv_gr_pos   = -1;
    const ggml_tensor * state_in_orig = nullptr;
    const ggml_tensor * state_gr_node = nullptr;
    int                 state_gr_pos  = -1;

    // Anchor output (final MUL of build_norm_gated)
    ggml_tensor * dst = nullptr; // [S_v, H_v, T, B] F32 (contiguous)

    // SSM state output destination (cache view, snap_inplace dst, or gdn tail)
    ggml_tensor * state_dst         = nullptr;
    size_t        state_dst_off     = 0;       // byte offset into state_dst->data
    int64_t       state_slot_stride = 0;       // stride between snapshot slots (elements of state_t)
    int           K_state           = 1;       // snapshot slot count (1..16)
    int           state_write_pos   = -1;      // cgraph node index of elided state_cpy (or gdn)

    // Conv-state rollback slot destinations
    int           K_conv = 0;
    int32_t       conv_sidx[GDN_SUBLAYER_MAX_CONV_SLOTS]    = { 0 };
    ggml_tensor * conv_dst[GDN_SUBLAYER_MAX_CONV_SLOTS]     = { nullptr };
    int64_t       conv_dst_s1[GDN_SUBLAYER_MAX_CONV_SLOTS]  = { 0 }; // seq stride in floats
    int           conv_cpy_pos[GDN_SUBLAYER_MAX_CONV_SLOTS] = { -1 };

    // Geometry & scalar params
    int64_t S_v = 0, H_k = 0, H_v = 0, C = 0, T = 0, B = 0;
    int64_t q_off = 0, k_off = 0, v_off = 0;
    float   eps_q = 0.0f, eps_k = 0.0f, eps_rms = 0.0f;
    bool    dt_first = false;
    bool    a_first  = false;
    bool    z_sigmoid = false;
    ggml_type state_type = GGML_TYPE_F32;

    // Elided nodes, keep-live roots for add_alloc_dep, and fused compute op count
    std::vector<const ggml_tensor *> elided;
    std::vector<ggml_tensor *>       keep_live;
    int                              ops_fused = 0;
};

struct ggml_cuda_gdn_sublayer_plan {
    std::unordered_set<const ggml_tensor *>                        skip;
    std::unordered_map<const ggml_tensor *, ggml_cuda_gdn_sublayer_anchor> anchors;
    int n_unsafe  = 0;
    int last_fail = 0; // last reject reason id for debug diagnostics
};

namespace ggml_gdn_sublayer_plan_detail {

struct plan_ctx {
    const ggml_cgraph *                                              graph = nullptr;
    std::unordered_map<const ggml_tensor *, int>                     uses;    // local uses in this graph
    std::unordered_map<const ggml_tensor *, int>                     pos;     // node index in this graph
    std::unordered_map<const ggml_tensor *, std::vector<const ggml_tensor *>> consumers;
};

inline int global_uses(const ggml_cgraph * g, const ggml_tensor * t) {
    if (!g || !g->use_counts || !g->visited_hash_set.keys || !g->visited_hash_set.used) {
        return -1;
    }
    const size_t h = ggml_hash_find(&g->visited_hash_set, t);
    if (h == GGML_HASHSET_FULL || !ggml_bitset_get(g->visited_hash_set.used, h) || g->visited_hash_set.keys[h] != t) {
        return -1;
    }
    return g->use_counts[h];
}

inline bool is_noop(const ggml_tensor * t) {
    return t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW ||
           t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
}

inline bool is_unary(const ggml_tensor * t, ggml_unary_op op) {
    return t && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == op;
}

inline bool f32c(const ggml_tensor * t) {
    return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
}

// Check that `t` is a graph node, not an OUTPUT, with exact `expected_uses` both locally and globally.
inline bool inner_uses(const plan_ctx & c, const ggml_tensor * t, int expected_uses) {
    if (!t || !c.pos.count(t) || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    auto it = c.uses.find(t);
    const int lu = (it != c.uses.end()) ? it->second : 0;
    if (lu != expected_uses) {
        return false;
    }
    const int gu = global_uses(c.graph, t);
    return gu < 0 || gu == expected_uses;
}

inline const ggml_tensor * root_tensor(const ggml_tensor * t) {
    while (t && t->view_src != nullptr) {
        t = t->view_src;
    }
    return t;
}

// Return the node index where the backing storage of `t` is produced (-1 if leaf / external weight / pre-allocated).
inline int prod_pos(const plan_ctx & c, const ggml_tensor * t) {
    const ggml_tensor * r = root_tensor(t);
    auto it = c.pos.find(r);
    if (it == c.pos.end()) {
        return -1;
    }
    return it->second;
}

struct byte_range {
    uintptr_t lo = 0;
    uintptr_t hi = 0;
    bool valid() const { return lo != 0 && hi > lo; }
};

inline byte_range tensor_range(const ggml_tensor * t) {
    if (!t || !t->data) {
        return {};
    }
    const size_t nb = ggml_nbytes(t);
    if (nb == 0) {
        return {};
    }
    const uintptr_t lo = (uintptr_t) t->data;
    return { lo, lo + nb };
}

inline bool ranges_overlap(const byte_range & a, const byte_range & b) {
    return a.valid() && b.valid() && a.lo < b.hi && b.lo < a.hi;
}

inline bool conv_view_ok(const ggml_tensor * view, const ggml_tensor * silu,
                         int64_t & off_ch, int64_t & head_dim, int64_t & n_heads) {
    if (!view || view->op != GGML_OP_VIEW || view->view_src != silu || view->src[0] != silu ||
        view->type != GGML_TYPE_F32 || view->nb[0] != sizeof(float) ||
        view->nb[1] != (size_t) view->ne[0] * sizeof(float) ||
        view->nb[2] != silu->nb[1] || view->nb[3] != silu->nb[2] ||
        view->ne[2] != silu->ne[1] || view->ne[3] != silu->ne[2] ||
        view->view_offs % sizeof(float) != 0) {
        return false;
    }
    head_dim = view->ne[0];
    n_heads  = view->ne[1];
    off_ch   = (int64_t) (view->view_offs / sizeof(float));
    return off_ch >= 0 && off_ch + n_heads * head_dim <= silu->ne[0];
}

inline bool elide_getrows_batch(int64_t B) {
    const char * batch = getenv("GGML_HIP_GDN_ELIDE_BATCH");
    return B == 1 || (B >= 2 && B <= 8 && (batch == nullptr || atoi(batch) != 0));
}

inline bool inplace_batch_enabled() {
    const char * e = getenv("GGML_HIP_GDN_INPLACE_BATCH_W31J");
    const bool on = (e == nullptr || atoi(e) != 0) && ggml_lever_enabled(GGML_LEVER_G5_INPLACE_GDN_CACHE);
    return on;
}

inline byte_range identity_read_range(const ggml_tensor * gr, const ggml_tensor * cache,
                                      const ggml_tensor * idx, int64_t B) {
    const int32_t first = ggml_get_rows_get_identity(gr);
    if (!inplace_batch_enabled() || B < 2 || B > 8 || first < 0 || !cache || !idx ||
        gr->src[0] != cache || gr->src[1] != idx || idx->ne[0] != B ||
        cache->ne[2] != 1 || cache->ne[3] != 1 || !cache->data ||
        (int64_t) first + B > cache->ne[1] || ggml_is_quantized(cache->type) ||
        cache->nb[1] != ggml_row_size(cache->type, cache->ne[0])) {
        return {};
    }
    const uintptr_t lo = (uintptr_t) cache->data + (size_t) first * cache->nb[1];
    return { lo, lo + (size_t) B * cache->nb[1] };
}

inline bool match_anchor(const plan_ctx & c, ggml_tensor * anchor, ggml_cuda_gdn_sublayer_plan & plan) {
    if (!anchor || anchor->op != GGML_OP_MUL || !f32c(anchor)) {
        return false;
    }

    const char * q4_env = getenv("GGML_HIP_Q4_REUSE_FUSE");
    const bool q4_reuse = q4_env == nullptr || atoi(q4_env) != 0;

    // 1. Epilogue: MUL(MUL(rms, norm_w), SILU(z_in) or SIGMOID(z_in))
    const ggml_tensor * nw = nullptr;
    const ggml_tensor * sl = nullptr;
    for (int i = 0; i < 2; ++i) {
        const ggml_tensor * a = anchor->src[i];
        const ggml_tensor * b = anchor->src[1 - i];
        if (a && b && a->op == GGML_OP_MUL &&
            (is_unary(b, GGML_UNARY_OP_SILU) || (q4_reuse && is_unary(b, GGML_UNARY_OP_SIGMOID)))) {
            nw = a;
            sl = b;
            break;
        }
    }
    if (!nw || !sl || !inner_uses(c, nw, 1) || !inner_uses(c, sl, 1)) {
        return false;
    }

    const ggml_tensor * rms    = nullptr;
    const ggml_tensor * norm_w = nullptr;
    if (nw->src[0] && nw->src[0]->op == GGML_OP_RMS_NORM) {
        rms    = nw->src[0];
        norm_w = nw->src[1];
    } else if (nw->src[1] && nw->src[1]->op == GGML_OP_RMS_NORM) {
        rms    = nw->src[1];
        norm_w = nw->src[0];
    } else {
        return false;
    }
    if (!norm_w || !inner_uses(c, rms, 1) || !f32c(norm_w) || ggml_nrows(norm_w) != 1 ||
        !f32c(nw) || !f32c(sl) || !f32c(rms)) {
        return false;
    }

    const bool z_sigmoid = is_unary(sl, GGML_UNARY_OP_SIGMOID);
    const char * sigmoid_t32 = getenv("GGML_HIP_GDN_SIGMOID_T32");
    const int64_t sigmoid_max_tokens = !sigmoid_t32 || strcmp(sigmoid_t32, "1") == 0 ? 32 : 8;
    const bool q4_batch = z_sigmoid && ggml_q4_wave3b_enabled() &&
                          anchor->ne[2] >= 1 && anchor->ne[3] >= 1 && anchor->ne[3] <= 8 &&
                          anchor->ne[2] <= sigmoid_max_tokens / anchor->ne[3];
    if (z_sigmoid && !q4_batch && (anchor->ne[2] != 1 || anchor->ne[3] != 1)) {
        return false;
    }
    const ggml_tensor * z_in = sl->src[0];
    if (!z_in || z_in->type != GGML_TYPE_F32 || !ggml_are_same_shape(z_in, anchor) ||
        !ggml_are_same_shape(nw, anchor) || !ggml_are_same_shape(rms, anchor) ||
        z_in->nb[0] != sizeof(float) || z_in->nb[1] % sizeof(float) != 0 ||
        z_in->nb[1] < (size_t) z_in->ne[0] * sizeof(float) ||
        (!z_sigmoid && (z_in->nb[2] != z_in->nb[1] * z_in->ne[1] ||
                        z_in->nb[3] != z_in->nb[2] * z_in->ne[2]))) {
        return false;
    }

    if (q4_batch && !ggml_q4_wave3b_strided_f32(z_in)) return false;

    float eps_rms = 0.0f;
    std::memcpy(&eps_rms, rms->op_params, sizeof(float));
    if (!(eps_rms >= 0.0f)) {
        return false;
    }

    // 2. Output view of GATED_DELTA_NET (with optional BF16->F32 ggml_cast CPY)
    const ggml_tensor * rms_in   = rms->src[0];
    const ggml_tensor * cast_out = nullptr;
    const ggml_tensor * gdn_outv = rms_in;
    if (rms_in && rms_in->op == GGML_OP_CPY && rms_in->src[1] == rms_in && rms_in->type == GGML_TYPE_F32) {
        // ggml_cast(output, GGML_TYPE_F32): src[1] == self, so use_count is 2 (self + rms)
        if (!inner_uses(c, rms_in, 2)) {
            return false;
        }
        cast_out = rms_in;
        gdn_outv = rms_in->src[0];
    }
    if (!gdn_outv || gdn_outv->op != GGML_OP_VIEW || gdn_outv->view_offs != 0 ||
        !inner_uses(c, gdn_outv, 1) || !ggml_is_contiguous(gdn_outv) ||
        !ggml_are_same_shape(gdn_outv, anchor)) {
        return false;
    }

    ggml_tensor * gdn = const_cast<ggml_tensor *>(gdn_outv->view_src);
    if (!gdn || gdn != gdn_outv->src[0] || gdn->op != GGML_OP_GATED_DELTA_NET || !c.pos.count(gdn)) {
        return false;
    }
    if (gdn->type != GGML_TYPE_F32 && gdn->type != GGML_TYPE_BF16) {
        return false;
    }
    if (gdn->type == GGML_TYPE_F32 && cast_out != nullptr) {
        return false;
    }
    if (gdn->type == GGML_TYPE_BF16 && cast_out == nullptr) {
        return false;
    }
    // Non-tree, non-replay only
    if (gdn->src[6] != nullptr || ggml_get_op_params_i32(gdn, 1) != 0) {
        return false;
    }

    const int K_state = ggml_get_op_params_i32(gdn, 0);
    if (K_state < 1 || K_state > GDN_SUBLAYER_MAX_STATE_K) {
        return false;
    }

    const ggml_tensor * l2q      = gdn->src[0];
    const ggml_tensor * l2k      = gdn->src[1];
    const ggml_tensor * vv       = gdn->src[2];
    const ggml_tensor * gate_in  = gdn->src[3];
    const ggml_tensor * beta_sig = gdn->src[4];
    const ggml_tensor * state_in = gdn->src[5];
    if (!l2q || !l2k || !vv || !gate_in || !beta_sig || !state_in) {
        return false;
    }

    const int64_t S_v = vv->ne[0];
    const int64_t H_v = vv->ne[1];
    const int64_t T   = vv->ne[2];
    const int64_t B   = vv->ne[3];
    const int64_t H_k = l2q->ne[1];

    if ((S_v != 128 && S_v != 64) || H_k < 1 || H_v < 1 || (H_v % H_k) != 0 ||
        T < 1 || T > GDN_SUBLAYER_TMAX || B < 1 || B > 65535) {
        return false;
    }
    if (norm_w->ne[0] != S_v || anchor->ne[0] != S_v || anchor->ne[1] != H_v ||
        anchor->ne[2] != T || anchor->ne[3] != B) {
        return false;
    }
    // Non-KDA scalar gate
    if (gate_in->ne[0] != 1 || gate_in->ne[1] != H_v || gate_in->ne[2] != T || gate_in->ne[3] != B) {
        return false;
    }
    if (beta_sig->ne[0] != 1 || beta_sig->ne[1] != H_v || beta_sig->ne[2] != T || beta_sig->ne[3] != B) {
        return false;
    }
    if (state_in->type != gdn->type || !ggml_is_contiguous(state_in) ||
        state_in->ne[0] != S_v || state_in->ne[1] != S_v || state_in->ne[2] != H_v || state_in->ne[3] != B) {
        return false;
    }

    // 3. GDN state output resolution (snap_inplace, state_cpy, or direct gdn tail)
    const size_t  esz       = ggml_type_size(gdn->type);
    const int64_t D         = S_v * S_v * H_v;
    const size_t  tail_off  = ggml_row_size(gdn->type, S_v * H_v * T * B);
    const int64_t n_written = std::min<int64_t>(T, K_state);

    ggml_tensor *       state_dst         = nullptr;
    size_t              state_dst_off     = 0;
    int64_t             state_slot_stride = 0;
    int                 state_write_pos   = c.pos.at(gdn);
    const ggml_tensor * state_src_view    = nullptr;
    const ggml_tensor * state_cpy         = nullptr;

    if (gdn->src[7] != nullptr) {
        // [Q38FN-GDN-SNAP] LLAMA_GDN_SNAP_INPLACE=1: gdn writes directly to gdn->src[7]
        if (!inner_uses(c, gdn, 1)) {
            return false;
        }
        ggml_tensor * sd = gdn->src[7];
        if (sd->type != gdn->type || sd->nb[0] != esz || sd->nb[1] != (size_t) D * esz) {
            return false;
        }
        if (K_state > 1 && (sd->ne[0] != D || sd->ne[1] != B || sd->ne[2] != n_written || sd->nb[2] % esz != 0)) {
            return false;
        }
        state_dst         = sd;
        state_dst_off     = 0;
        state_slot_stride = (K_state > 1) ? (int64_t) (sd->nb[2] / esz) : 0;
    } else {
        // Inspect consumers of gdn inside this graph
        auto cit = c.consumers.find(gdn);
        if (cit == c.consumers.end()) {
            return false;
        }
        const auto & gdn_cons = cit->second;
        const int    gu_gdn   = global_uses(c.graph, gdn);
        if ((int) gdn_cons.size() == 2 && !(gdn->flags & GGML_TENSOR_FLAG_OUTPUT) &&
            (gu_gdn < 0 || gu_gdn == 2)) {
            // Find the other view (state tail)
            const ggml_tensor * sv = (gdn_cons[0] == gdn_outv) ? gdn_cons[1] : gdn_cons[0];
            if (sv->op == GGML_OP_VIEW && sv->view_src == gdn && sv->view_offs == tail_off && ggml_is_contiguous(sv)) {
                auto sv_cit = c.consumers.find(sv);
                const int gu_sv = global_uses(c.graph, sv);
                if (sv_cit != c.consumers.end() && sv_cit->second.size() == 1 && (gu_sv < 0 || gu_sv == 1) &&
                    !(sv->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    sv_cit->second[0]->op == GGML_OP_CPY && sv_cit->second[0]->src[0] == sv) {
                    const ggml_tensor * scpy = sv_cit->second[0];
                    const int gu_scpy = global_uses(c.graph, scpy);
                    if (gu_scpy <= 0 && !(scpy->flags & GGML_TENSOR_FLAG_OUTPUT) && c.pos.count(scpy)) {
                        ggml_tensor * sd = scpy->src[1];
                        if (!sd || sd->type != gdn->type || sd->nb[0] != esz) {
                            return false;
                        }
                        if (K_state == 1) {
                            const bool ok_2d = (sd->ne[0] == D && sd->ne[1] == B && sd->ne[2] == 1 && sd->ne[3] == 1 &&
                                                sd->nb[1] == (size_t) D * esz);
                            const bool ok_4d = (sd->ne[0] == S_v && sd->ne[1] == S_v && sd->ne[2] == H_v && sd->ne[3] == B &&
                                                ggml_is_contiguous(sd));
                            if (!ok_2d && !ok_4d) {
                                return false;
                            }
                            state_slot_stride = 0;
                        } else {
                            if (sd->ne[0] != D || sd->ne[1] != B || sd->ne[2] != n_written || sd->ne[3] != 1 ||
                                sd->nb[1] != (size_t) D * esz || sd->nb[2] % esz != 0) {
                                return false;
                            }
                            state_slot_stride = (int64_t) (sd->nb[2] / esz);
                        }
                        state_src_view  = sv;
                        state_cpy       = scpy;
                        state_dst       = sd;
                        state_dst_off   = 0;
                        state_write_pos = c.pos.at(scpy);
                    }
                } else if ((sv_cit == c.consumers.end() || sv_cit->second.empty()) && gu_sv <= 0) {
                    // Direct output view of gdn state tail (e.g. standalone parity test without state_cpy)
                    state_dst         = gdn;
                    state_dst_off     = tail_off;
                    state_slot_stride = (K_state > 1) ? (D * B) : 0;
                    state_write_pos   = c.pos.at(gdn);
                }
            }
        } else if ((int) gdn_cons.size() == 1 && (gdn->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                   (gu_gdn < 0 || gu_gdn == 1)) {
            // gdn itself is a graph output (standalone test)
            state_dst         = gdn;
            state_dst_off     = tail_off;
            state_slot_stride = (K_state > 1) ? (D * B) : 0;
            state_write_pos   = c.pos.at(gdn);
        }
        if (state_dst == nullptr) {
            return false;
        }
    }

    // 4. Gate chain: gate_in = [RESHAPE] <- MUL(SOFTPLUS(ADD(alpha, dt)), a)
    const ggml_tensor * gate_rs  = nullptr;
    const ggml_tensor * gate_mul = gate_in;
    if (gate_in->op == GGML_OP_RESHAPE || gate_in->op == GGML_OP_VIEW) {
        if (!inner_uses(c, gate_in, 1) || !f32c(gate_in)) {
            return false;
        }
        gate_rs  = gate_in;
        gate_mul = gate_in->src[0];
    }
    if (!gate_mul || gate_mul->op != GGML_OP_MUL || !inner_uses(c, gate_mul, 1) || !f32c(gate_mul)) {
        return false;
    }
    const ggml_tensor * alpha_sp = nullptr;
    const ggml_tensor * ssm_a    = nullptr;
    bool a_first = false;
    if (is_unary(gate_mul->src[0], GGML_UNARY_OP_SOFTPLUS)) {
        alpha_sp = gate_mul->src[0];
        ssm_a    = gate_mul->src[1];
        a_first  = false;
    } else if (is_unary(gate_mul->src[1], GGML_UNARY_OP_SOFTPLUS)) {
        alpha_sp = gate_mul->src[1];
        ssm_a    = gate_mul->src[0];
        a_first  = true;
    } else {
        return false;
    }
    if (!ssm_a || !inner_uses(c, alpha_sp, 1) || !f32c(alpha_sp) || !f32c(ssm_a) ||
        ssm_a->ne[0] != H_v || ggml_nrows(ssm_a) != 1) {
        return false;
    }
    const ggml_tensor * alpha_add = alpha_sp->src[0];
    if (!alpha_add || alpha_add->op != GGML_OP_ADD || !inner_uses(c, alpha_add, 1) || !f32c(alpha_add) ||
        !ggml_are_same_shape(alpha_add, alpha_sp) || !ggml_are_same_shape(alpha_add, gate_mul)) {
        return false;
    }
    const bool dt_first = (ggml_nrows(alpha_add->src[0]) == 1 && ggml_nrows(alpha_add->src[1]) != 1);
    const ggml_tensor * alpha_in = dt_first ? alpha_add->src[1] : alpha_add->src[0];
    const ggml_tensor * ssm_dt   = dt_first ? alpha_add->src[0] : alpha_add->src[1];
    const bool alpha_ok = q4_batch ? ggml_q4_wave3b_strided_f32(alpha_in) &&
        alpha_in->ne[0] == H_v && alpha_in->ne[1] == T && alpha_in->ne[2] == B && alpha_in->ne[3] == 1
        : f32c(alpha_in);
    if (!alpha_ok || !f32c(ssm_dt) || ssm_dt->ne[0] != H_v || ggml_nrows(ssm_dt) != 1 ||
        alpha_in->ne[0] != H_v || ggml_nelements(alpha_in) != H_v * T * B ||
        !ggml_are_same_shape(alpha_in, alpha_add)) {
        return false;
    }

    // 5. Beta chain: beta_sig = SIGMOID(beta_in)
    if (!is_unary(beta_sig, GGML_UNARY_OP_SIGMOID) || !inner_uses(c, beta_sig, 1) || !f32c(beta_sig)) {
        return false;
    }
    const ggml_tensor * beta_in = beta_sig->src[0];
    const bool beta_ok = q4_batch ? ggml_q4_wave3b_strided_f32(beta_in) &&
        beta_in->ne[0] == 1 && beta_in->ne[1] == H_v && beta_in->ne[2] == T && beta_in->ne[3] == B
        : f32c(beta_in);
    if (!beta_ok || ggml_nelements(beta_in) != H_v * T * B) {
        return false;
    }

    // 6. Q/K L2_NORM + V view <- SILU(SSM_CONV(CONCAT(conv_st, qkv_t), conv_w))
    if (l2q->op != GGML_OP_L2_NORM || l2k->op != GGML_OP_L2_NORM ||
        !inner_uses(c, l2q, 1) || !inner_uses(c, l2k, 1) || !f32c(l2q) || !f32c(l2k)) {
        return false;
    }
    const ggml_tensor * vq = l2q->src[0];
    const ggml_tensor * vk = l2k->src[0];
    if (!vq || !vk || !inner_uses(c, vq, 1) || !inner_uses(c, vk, 1) || !inner_uses(c, vv, 1)) {
        return false;
    }
    if (vq->op != GGML_OP_VIEW || vk->op != GGML_OP_VIEW || vv->op != GGML_OP_VIEW) {
        return false;
    }
    const ggml_tensor * conv_silu = vq->view_src;
    if (!conv_silu || vk->view_src != conv_silu || vv->view_src != conv_silu ||
        !is_unary(conv_silu, GGML_UNARY_OP_SILU) || !inner_uses(c, conv_silu, 3) || !f32c(conv_silu)) {
        return false;
    }

    int64_t q_off = 0, k_off = 0, v_off = 0;
    int64_t sq_d = 0, sk_d = 0, sv_d = 0;
    int64_t nq_h = 0, nk_h = 0, nv_h = 0;
    if (!conv_view_ok(vq, conv_silu, q_off, sq_d, nq_h) ||
        !conv_view_ok(vk, conv_silu, k_off, sk_d, nk_h) ||
        !conv_view_ok(vv, conv_silu, v_off, sv_d, nv_h)) {
        return false;
    }
    if (sq_d != S_v || sk_d != S_v || sv_d != S_v || nq_h != H_k || nk_h != H_k || nv_h != H_v) {
        return false;
    }
    if (!ggml_are_same_shape(l2q, vq) || !ggml_are_same_shape(l2k, vk)) {
        return false;
    }
    const int64_t C = conv_silu->ne[0];
    if (C != 2 * H_k * S_v + H_v * S_v) {
        return false;
    }
    // Verify Q, K, V channel slices partition [0, C) disjointly
    const int64_t q_end = q_off + H_k * S_v;
    const int64_t k_end = k_off + H_k * S_v;
    const int64_t v_end = v_off + H_v * S_v;
    const bool qk_disjoint = (q_end <= k_off || k_end <= q_off);
    const bool qv_disjoint = (q_end <= v_off || v_end <= q_off);
    const bool kv_disjoint = (k_end <= v_off || v_end <= k_off);
    if (!qk_disjoint || !qv_disjoint || !kv_disjoint) {
        return false;
    }

    float eps_q = 0.0f, eps_k = 0.0f;
    std::memcpy(&eps_q, l2q->op_params, sizeof(float));
    std::memcpy(&eps_k, l2k->op_params, sizeof(float));
    if (!(eps_q >= 0.0f) || !(eps_k >= 0.0f)) {
        return false;
    }

    const ggml_tensor * conv_raw = conv_silu->src[0];
    if (!conv_raw || conv_raw->op != GGML_OP_SSM_CONV || !inner_uses(c, conv_raw, 1) ||
        ggml_get_op_params_i32(conv_raw, 0) != 0 || conv_raw->src[2] != nullptr ||
        conv_raw->type != GGML_TYPE_F32 || !ggml_are_same_shape(conv_raw, conv_silu)) {
        return false;
    }
    const ggml_tensor * conv_input = conv_raw->src[0];
    const ggml_tensor * conv_w     = conv_raw->src[1];
    if (!conv_input || !conv_w || conv_input->op != GGML_OP_CONCAT ||
        ggml_get_op_params_i32(conv_input, 0) != 0 || !f32c(conv_input) || !c.pos.count(conv_input) ||
        (conv_input->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    if (conv_w->type != GGML_TYPE_F32 || conv_w->ne[0] != GDN_SUBLAYER_DCONV || conv_w->ne[1] != C ||
        conv_w->ne[2] != 1 || conv_w->ne[3] != 1 || conv_w->nb[0] != sizeof(float) ||
        conv_w->nb[1] % sizeof(float) != 0) {
        return false;
    }
    const int64_t nk = GDN_SUBLAYER_DCONV - 1; // 3
    const ggml_tensor * conv_st = conv_input->src[0];
    const ggml_tensor * qkv_t   = conv_input->src[1];
    if (!conv_st || !qkv_t || conv_st->type != GGML_TYPE_F32 || qkv_t->type != GGML_TYPE_F32 ||
        conv_st->ne[0] != nk || conv_st->ne[1] != C || conv_st->ne[2] != B || conv_st->ne[3] != 1 ||
        conv_st->nb[0] != sizeof(float) || conv_st->nb[1] % sizeof(float) != 0 || conv_st->nb[2] % sizeof(float) != 0 ||
        qkv_t->ne[0] != T || qkv_t->ne[1] != C || qkv_t->ne[2] != B || qkv_t->ne[3] != 1 ||
        qkv_t->nb[0] % sizeof(float) != 0 || qkv_t->nb[1] % sizeof(float) != 0 || qkv_t->nb[2] % sizeof(float) != 0 ||
        conv_input->ne[0] != nk + T || conv_input->ne[1] != C || conv_input->ne[2] != B || conv_input->ne[3] != 1) {
        return false;
    }

    // 7. Match ALL conv-state shift CPY consumers of conv_input
    ggml_cuda_gdn_sublayer_anchor an;
    an.conv_st           = conv_st;
    an.qkv_t             = qkv_t;
    an.conv_w            = conv_w;
    an.alpha             = alpha_in;
    an.dt                = ssm_dt;
    an.a                 = ssm_a;
    an.beta              = beta_in;
    an.state_in          = state_in;
    an.norm_w            = norm_w;
    an.z_in              = z_in;
    an.dst               = anchor;
    an.state_dst         = state_dst;
    an.state_dst_off     = state_dst_off;
    an.state_slot_stride = state_slot_stride;
    an.K_state           = K_state;
    an.state_write_pos   = state_write_pos;
    an.S_v               = S_v;
    an.H_k               = H_k;
    an.H_v               = H_v;
    an.C                 = C;
    an.T                 = T;
    an.B                 = B;
    an.q_off             = q_off;
    an.k_off             = k_off;
    an.v_off             = v_off;
    an.eps_q             = eps_q;
    an.eps_k             = eps_k;
    an.eps_rms           = eps_rms;
    an.dt_first          = dt_first;
    an.a_first           = a_first;
    an.z_sigmoid         = z_sigmoid;
    an.state_type        = gdn->type;

    std::vector<const ggml_tensor *> conv_elided;
    auto ci_cit = c.consumers.find(conv_input);
    if (ci_cit == c.consumers.end()) {
        return false;
    }
    for (const ggml_tensor * cons : ci_cit->second) {
        if (cons == conv_raw) {
            continue;
        }
        if (cons->op != GGML_OP_VIEW || cons->view_src != conv_input || !inner_uses(c, cons, 1)) {
            return false;
        }
        if (cons->ne[0] != nk || cons->ne[1] != C || cons->ne[2] != B || cons->ne[3] != 1 ||
            cons->nb[0] != sizeof(float) || cons->nb[1] != conv_input->nb[1] || cons->nb[2] != conv_input->nb[2] ||
            cons->view_offs % sizeof(float) != 0 ||
            (int64_t) (cons->view_offs / sizeof(float)) + nk > conv_input->ne[0]) {
            return false;
        }
        auto vc = c.consumers.find(cons);
        if (vc == c.consumers.end() || vc->second.size() != 1) {
            return false;
        }
        const ggml_tensor * cpy  = vc->second[0];
        const ggml_tensor * cont = nullptr;
        if (cpy->op == GGML_OP_CONT) {
            if (!inner_uses(c, cpy, 1)) {
                return false;
            }
            cont = cpy;
            auto cc = c.consumers.find(cont);
            if (cc == c.consumers.end() || cc->second.size() != 1) {
                return false;
            }
            cpy = cc->second[0];
        }
        if (cpy->op != GGML_OP_CPY || cpy->src[0] != (cont ? cont : cons) || !c.pos.count(cpy) ||
            (cpy->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return false;
        }
        const int gu_cpy = global_uses(c.graph, cpy);
        if (gu_cpy > 0) {
            return false;
        }
        ggml_tensor * cdst = cpy->src[1];
        if (!cdst || cdst->type != GGML_TYPE_F32 || cdst->nb[0] != sizeof(float) ||
            ggml_nelements(cdst) != nk * C * B) {
            return false;
        }
        int64_t dst_s1 = 0;
        if (cdst->ne[0] == nk * C && cdst->ne[1] == B && cdst->ne[2] == 1 && cdst->ne[3] == 1 &&
            cdst->nb[1] % sizeof(float) == 0) {
            dst_s1 = (int64_t) (cdst->nb[1] / sizeof(float));
        } else if (cdst->ne[0] == nk && cdst->ne[1] == C && cdst->ne[2] == B && cdst->ne[3] == 1 &&
                   cdst->nb[1] == (size_t) nk * sizeof(float) && cdst->nb[2] % sizeof(float) == 0) {
            dst_s1 = (int64_t) (cdst->nb[2] / sizeof(float));
        } else {
            return false;
        }
        if (an.K_conv >= GDN_SUBLAYER_MAX_CONV_SLOTS) {
            return false;
        }
        const int k = an.K_conv++;
        an.conv_sidx[k]    = (int32_t) (cons->view_offs / sizeof(float));
        an.conv_dst[k]     = cdst;
        an.conv_dst_s1[k]  = dst_s1;
        an.conv_cpy_pos[k] = c.pos.at(cpy);

        conv_elided.push_back(cons);
        if (cont) {
            conv_elided.push_back(cont);
        }
        conv_elided.push_back(cpy);
    }
    const int gu_ci = global_uses(c.graph, conv_input);
    if (gu_ci >= 0 && gu_ci != 1 + an.K_conv) {
        return false;
    }

    // Collect every elided node (except anchor itself) and make sure none already belongs to another plan
    auto add_elided = [&](const ggml_tensor * t) -> bool {
        if (!t) {
            return true;
        }
        if (plan.skip.count(t) || plan.anchors.count(t)) {
            return false;
        }
        an.elided.push_back(t);
        return true;
    };

    const int i_anchor = c.pos.at(anchor);

    // Batched indexed overlap requires an immutable identity promise from the graph producer.
    // Unproven device indices keep the GET_ROWS fallback after allocation.
    const char * e_gr = getenv("GGML_HIP_GDN_ELIDE_GETROWS");
    const bool elide_gr_en = (e_gr == nullptr || atoi(e_gr) != 0);
    const ggml_tensor * elided_conv_rs  = nullptr;
    const ggml_tensor * elided_conv_gr  = nullptr;
    const ggml_tensor * elided_state_rs = nullptr;
    const ggml_tensor * elided_state_gr = nullptr;
    if (elide_gr_en && elide_getrows_batch(B)) {
        if (conv_st->op == GGML_OP_RESHAPE && inner_uses(c, conv_st, 1) &&
            conv_st->src[0] && conv_st->src[0]->op == GGML_OP_GET_ROWS) {
            const ggml_tensor * cgr = conv_st->src[0];
            const ggml_tensor * csrc = cgr->src[0];
            const ggml_tensor * cidx = cgr->src[1];
            if (inner_uses(c, cgr, 1) && cgr->type == GGML_TYPE_F32 &&
                !plan.skip.count(conv_st) && !plan.anchors.count(conv_st) &&
                !plan.skip.count(cgr) && !plan.anchors.count(cgr) &&
                csrc && cidx && csrc->type == GGML_TYPE_F32 &&
                csrc->ne[0] == nk * C && csrc->ne[1] >= 1 && csrc->ne[2] == 1 && csrc->ne[3] == 1 &&
                csrc->nb[0] == sizeof(float) && csrc->nb[1] % sizeof(float) == 0 &&
                cidx->type == GGML_TYPE_I32 && cidx->ne[0] == B &&
                cidx->ne[1] == 1 && cidx->ne[2] == 1 && cidx->ne[3] == 1 && cidx->nb[0] == sizeof(int32_t) &&
                prod_pos(c, csrc) < i_anchor && prod_pos(c, cidx) < i_anchor &&
                c.pos.at(cgr) < i_anchor && c.pos.at(conv_st) < i_anchor) {
                an.conv_st_orig = conv_st;
                an.conv_gr_node = cgr;
                an.conv_gr_pos  = c.pos.at(cgr);
                an.conv_st      = csrc;
                an.conv_idx     = cidx;
                elided_conv_rs  = conv_st;
                elided_conv_gr  = cgr;
            }
        }
        if (state_in->op == GGML_OP_RESHAPE && inner_uses(c, state_in, 1) &&
            state_in->src[0] && state_in->src[0]->op == GGML_OP_GET_ROWS) {
            const ggml_tensor * sgr  = state_in->src[0];
            const ggml_tensor * ssrc = sgr->src[0];
            const ggml_tensor * sidx = sgr->src[1];
            if (inner_uses(c, sgr, 1) && sgr->type == gdn->type &&
                !plan.skip.count(state_in) && !plan.anchors.count(state_in) &&
                !plan.skip.count(sgr) && !plan.anchors.count(sgr) &&
                ssrc && sidx && ssrc->type == gdn->type &&
                ssrc->ne[0] == D && ssrc->ne[1] >= 1 && ssrc->ne[2] == 1 && ssrc->ne[3] == 1 &&
                ssrc->nb[0] == esz && ssrc->nb[1] % (4 * esz) == 0 &&
                sidx->type == GGML_TYPE_I32 && sidx->ne[0] == B &&
                sidx->ne[1] == 1 && sidx->ne[2] == 1 && sidx->ne[3] == 1 && sidx->nb[0] == sizeof(int32_t) &&
                prod_pos(c, ssrc) < i_anchor && prod_pos(c, sidx) < i_anchor &&
                c.pos.at(sgr) < i_anchor && c.pos.at(state_in) < i_anchor) {
                an.state_in_orig = state_in;
                an.state_gr_node = sgr;
                an.state_gr_pos  = c.pos.at(sgr);
                an.state_in      = ssrc;
                an.state_idx     = sidx;
                elided_state_rs  = state_in;
                elided_state_gr  = sgr;
            }
        }
    }

    const ggml_tensor * core_nodes[] = {
        elided_conv_gr, elided_conv_rs, elided_state_gr, elided_state_rs,
        conv_input, conv_raw, conv_silu, vq, vk, vv, l2q, l2k,
        alpha_add, alpha_sp, gate_mul, gate_rs, beta_sig,
        gdn, state_src_view, state_cpy, gdn_outv, cast_out,
        rms, nw, sl
    };
    for (const ggml_tensor * t : core_nodes) {
        if (!add_elided(t)) {
            return false;
        }
    }
    for (const ggml_tensor * t : conv_elided) {
        if (!add_elided(t)) {
            return false;
        }
    }

    // Count real compute ops fused (including anchor itself):
    // concat(1) + K_conv*cpy + ssm_conv(1) + silu(1) + l2q(1) + l2k(1) + add(1) + softplus(1) + mul(1)
    // + sigmoid(1) + gdn(1) + state_cpy(0|1) + cast_out(0|1) + rms(1) + mul_w(1) + silu_z(1) + anchor_mul(1)
    // + elided read-side GET_ROWS (0..2)
    an.ops_fused = 14 + an.K_conv + (state_cpy ? 1 : 0) + (cast_out ? 1 : 0) +
                   (elided_conv_gr ? 1 : 0) + (elided_state_gr ? 1 : 0);

    // Ensure every external input is produced strictly BEFORE anchor
    const ggml_tensor * all_inputs[] = {
        an.conv_st, an.qkv_t, an.conv_w, an.alpha, an.dt, an.a, an.beta, an.state_in, an.norm_w, an.z_in,
        an.conv_idx, an.state_idx
    };
    for (const ggml_tensor * inp : all_inputs) {
        if (inp && prod_pos(c, inp) >= i_anchor) {
            return false;
        }
    }
    // Also ensure every elided node precedes anchor
    for (const ggml_tensor * el : an.elided) {
        auto it = c.pos.find(el);
        if (it == c.pos.end() || it->second >= i_anchor) {
            return false;
        }
    }

    // Record dynamic roots to keep live until anchor via add_alloc_dep in graph_optimize
    auto add_keep = [&](const ggml_tensor * t) {
        const ggml_tensor * r = root_tensor(t);
        if (!r || r == anchor || !c.pos.count(r)) {
            return;
        }
        ggml_tensor * rm = const_cast<ggml_tensor *>(r);
        if (std::find(an.keep_live.begin(), an.keep_live.end(), rm) == an.keep_live.end()) {
            an.keep_live.push_back(rm);
        }
    };
    add_keep(an.conv_st);
    add_keep(an.conv_st_orig);
    add_keep(an.conv_idx);
    add_keep(an.qkv_t);
    add_keep(an.alpha);
    add_keep(an.beta);
    add_keep(an.state_in);
    add_keep(an.state_in_orig);
    add_keep(an.state_idx);
    add_keep(an.z_in);
    if (an.state_dst == gdn) {
        add_keep(gdn);
    }

    for (const ggml_tensor * t : an.elided) {
        plan.skip.insert(t);
    }
    plan.anchors[anchor] = std::move(an);
    return true;
}

// C7R exact address-range & dependency verification (called when tensor buffers are allocated)
inline int check_anchor_safe(const plan_ctx & c, const ggml_cuda_gdn_sublayer_anchor & an,
                             const std::unordered_set<const ggml_tensor *> & skip) {
    const int i_anchor = c.pos.at(an.dst);
    const size_t esz = ggml_type_size(an.state_type);

    // Alignment required for vectorized state load/store (4 * esz = 16 B for F32, 8 B for BF16)
    if (!an.state_in->data || !an.state_dst->data || !an.dst->data) {
        return 1;
    }
    const uintptr_t sin_ptr  = (uintptr_t) an.state_in->data;
    const uintptr_t sdst_ptr = (uintptr_t) an.state_dst->data + an.state_dst_off;
    if (sin_ptr % (4 * esz) != 0 || sdst_ptr % (4 * esz) != 0 || an.state_slot_stride % 4 != 0) {
        return 2;
    }
    if (an.state_idx != nullptr && (!an.state_idx->data || an.state_in->nb[1] % (4 * esz) != 0)) {
        return 2;
    }
    if (an.conv_idx != nullptr && !an.conv_idx->data) {
        return 2;
    }

    const ggml_tensor * inputs[12] = {
        an.conv_st, an.qkv_t, an.conv_w, an.alpha, an.dt, an.a, an.beta, an.state_in, an.norm_w, an.z_in,
        an.conv_idx, an.state_idx
    };
    const int n_inputs = 12;
    const byte_range conv_identity = identity_read_range(an.conv_gr_node, an.conv_st, an.conv_idx, an.B);
    const byte_range state_identity = identity_read_range(an.state_gr_node, an.state_in, an.state_idx, an.B);
    byte_range in_r[12];
    int        in_prod[12];
    for (int k = 0; k < n_inputs; ++k) {
        if (!inputs[k]) {
            in_r[k]    = {};
            in_prod[k] = -1;
            continue;
        }
        in_r[k]    = k == 0 && conv_identity.valid() ? conv_identity :
                     k == 7 && state_identity.valid() ? state_identity : tensor_range(inputs[k]);
        in_prod[k] = prod_pos(c, inputs[k]);
        // For elided read-side GET_ROWS on persistent state caches, the logical read point is
        // the elided GET_ROWS node (after build_rs state_zero, before states_extra / anchor).
        if (k == 0 && an.conv_gr_pos >= 0 && an.conv_gr_pos > in_prod[k]) {
            in_prod[k] = an.conv_gr_pos;
        }
        if (k == 7 && an.state_gr_pos >= 0 && an.state_gr_pos > in_prod[k]) {
            in_prod[k] = an.state_gr_pos;
        }
        if (!in_r[k].valid()) {
            return 3;
        }
    }

    const byte_range dst_r = tensor_range(an.dst);
    if (!dst_r.valid()) {
        return 4;
    }

    // Exact byte span written to state_dst: slots 0 .. n_written - 1
    const int64_t D         = an.S_v * an.S_v * an.H_v;
    const int64_t n_written = (an.K_state > 1) ? std::min<int64_t>(an.T, an.K_state) : 1;
    const size_t  slot_sz   = (size_t) D * (size_t) an.B * esz;
    if (an.B > 1 && n_written > 1 && an.state_slot_stride < D * an.B) {
        return 2;
    }
    byte_range state_dst_r;
    if (an.K_state == 1 || n_written == 1) {
        state_dst_r = { sdst_ptr, sdst_ptr + slot_sz };
    } else {
        const size_t span = (size_t) (n_written - 1) * (size_t) an.state_slot_stride * esz + slot_sz;
        state_dst_r = { sdst_ptr, sdst_ptr + span };
    }

    byte_range conv_dst_r[GDN_SUBLAYER_MAX_CONV_SLOTS];
    for (int k = 0; k < an.K_conv; ++k) {
        if (an.B > 1 && an.conv_dst_s1[k] < (GDN_SUBLAYER_DCONV - 1) * an.C) {
            return 5;
        }
        conv_dst_r[k] = tensor_range(an.conv_dst[k]);
        if (!conv_dst_r[k].valid()) {
            return 5;
        }
    }

    // Invariant 1: Output-vs-input intra-kernel aliasing
    // dst must not overlap ANY input, state_dst, or conv_dst
    for (int k = 0; k < n_inputs; ++k) {
        if (ranges_overlap(dst_r, in_r[k])) {
            return 10 + k;
        }
    }
    if (ranges_overlap(dst_r, state_dst_r)) {
        return 20;
    }
    for (int k = 0; k < an.K_conv; ++k) {
        if (ranges_overlap(dst_r, conv_dst_r[k])) {
            return 21;
        }
    }

    // state_dst must not overlap any input EXCEPT:
    //  - exact same-address state_in when K_state == 1, OR
    //  - indexed state_in for B == 1, or proven identity rows starting at state_dst slot 0.
    // Each WG loads its disjoint (sequence, h_idx, col) slice before writing any snapshot.
    for (int k = 0; k < n_inputs; ++k) {
        if (ranges_overlap(state_dst_r, in_r[k])) {
            if (inputs[k] == an.state_in) {
                if (an.state_idx == nullptr && an.K_state == 1 &&
                    state_dst_r.lo == in_r[k].lo && state_dst_r.hi == in_r[k].hi) {
                    continue;
                }
                if (an.state_idx != nullptr && (an.B == 1 ||
                    (state_identity.valid() && state_identity.lo == sdst_ptr &&
                     an.state_in->nb[1] == (size_t) D * esz))) {
                    continue;
                }
            }
            return 30 + k;
        }
    }
    for (int k = 0; k < an.K_conv; ++k) {
        if (ranges_overlap(state_dst_r, conv_dst_r[k])) {
            return 40;
        }
    }

    // Indexed overlap is safe only for matching sequence-local rows; Q/K tickets cover one sequence.
    for (int k = 0; k < an.K_conv; ++k) {
        for (int j = 0; j < n_inputs; ++j) {
            if (inputs[j] == an.conv_st && (an.conv_idx == nullptr || an.B == 1 ||
                (conv_identity.valid() && conv_identity.lo == conv_dst_r[k].lo &&
                 conv_identity.hi == conv_dst_r[k].hi &&
                 (size_t) an.conv_dst_s1[k] * sizeof(float) == an.conv_st->nb[1]))) {
                continue;
            }
            if (ranges_overlap(conv_dst_r[k], in_r[j])) {
                return 50 + j;
            }
        }
    }

    // Invariant 2: No non-skipped compute node q in (prod_pos(input), i_anchor) may overwrite input
    int min_scan = i_anchor;
    for (int k = 0; k < n_inputs; ++k) {
        if (inputs[k] && in_prod[k] >= 0 && in_prod[k] + 1 < min_scan) {
            min_scan = in_prod[k] + 1;
        }
    }
    if (an.state_write_pos >= 0 && an.state_write_pos + 1 < min_scan) {
        min_scan = an.state_write_pos + 1;
    }
    for (int k = 0; k < an.K_conv; ++k) {
        if (an.conv_cpy_pos[k] >= 0 && an.conv_cpy_pos[k] + 1 < min_scan) {
            min_scan = an.conv_cpy_pos[k] + 1;
        }
    }

    for (int q = min_scan; q < i_anchor; ++q) {
        const ggml_tensor * n = c.graph->nodes[q];
        if (!n || skip.count(n) || is_noop(n)) {
            continue;
        }
        const byte_range nr  = tensor_range(n);
        const byte_range nr2 = (n->op == GGML_OP_CPY && n->src[1]) ? tensor_range(n->src[1]) : byte_range{};
        // Check input overwrite (WAR/WAW)
        for (int k = 0; k < n_inputs; ++k) {
            if (inputs[k] && q > in_prod[k] &&
                (ranges_overlap(nr, in_r[k]) || ranges_overlap(nr2, in_r[k]))) {
                return 70 + k;
            }
        }
        // Check delayed state_dst read/write after state_write_pos
        if (an.state_write_pos >= 0 && q > an.state_write_pos) {
            if (ranges_overlap(nr, state_dst_r) || ranges_overlap(nr2, state_dst_r)) {
                return 80;
            }
            for (int si = 0; si < GGML_MAX_SRC; ++si) {
                if (n->src[si] && ranges_overlap(tensor_range(n->src[si]), state_dst_r)) {
                    return 81;
                }
            }
        }
        // Check delayed conv_dst[k] read/write after conv_cpy_pos[k]
        for (int k = 0; k < an.K_conv; ++k) {
            if (an.conv_cpy_pos[k] >= 0 && q > an.conv_cpy_pos[k]) {
                if (ranges_overlap(nr, conv_dst_r[k]) || ranges_overlap(nr2, conv_dst_r[k])) {
                    return 82;
                }
                for (int si = 0; si < GGML_MAX_SRC; ++si) {
                    if (n->src[si] && ranges_overlap(tensor_range(n->src[si]), conv_dst_r[k])) {
                        return 83;
                    }
                }
            }
        }
    }

    return 0;
}

// Safely roll back read-side GET_ROWS elision on a single anchor while keeping the 10-op sublayer fused.
inline bool unelide_getrows_on_anchor(ggml_cuda_gdn_sublayer_anchor & an,
                                      std::unordered_set<const ggml_tensor *> & skip,
                                      bool unelide_conv, bool unelide_state) {
    bool did = false;
    auto erase_elided = [&](const ggml_tensor * t) {
        if (!t) {
            return;
        }
        skip.erase(t);
        an.elided.erase(std::remove(an.elided.begin(), an.elided.end(), t), an.elided.end());
    };
    if (unelide_conv && an.conv_idx != nullptr) {
        erase_elided(an.conv_gr_node);
        erase_elided(an.conv_st_orig);
        an.conv_st      = an.conv_st_orig;
        an.conv_idx     = nullptr;
        an.conv_st_orig = nullptr;
        an.conv_gr_node = nullptr;
        an.conv_gr_pos  = -1;
        an.ops_fused--;
        did = true;
    }
    if (unelide_state && an.state_idx != nullptr) {
        erase_elided(an.state_gr_node);
        erase_elided(an.state_in_orig);
        an.state_in      = an.state_in_orig;
        an.state_idx     = nullptr;
        an.state_in_orig = nullptr;
        an.state_gr_node = nullptr;
        an.state_gr_pos  = -1;
        an.ops_fused--;
        did = true;
    }
    return did;
}

} // namespace ggml_gdn_sublayer_plan_detail

inline void ggml_gdn_sublayer_plan_build(const ggml_cgraph * cgraph, ggml_cuda_gdn_sublayer_plan & plan,
                                         bool check_addresses) {
    using namespace ggml_gdn_sublayer_plan_detail;
    plan.skip.clear();
    plan.anchors.clear();
    plan.n_unsafe  = 0;
    plan.last_fail = 0;

    if (!cgraph || cgraph->n_nodes <= 0) {
        return;
    }

    // Zero-allocation fast-skip when no GDN node exists in the graph.
    bool has_gdn = false;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (n && n->op == GGML_OP_GATED_DELTA_NET) {
            has_gdn = true;
            break;
        }
    }
    if (!has_gdn) {
        return;
    }

    plan_ctx ctx;
    ctx.graph = cgraph;
    ctx.pos.reserve((size_t) cgraph->n_nodes * 2);
    ctx.uses.reserve((size_t) cgraph->n_nodes * 2);

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (!n) {
            continue;
        }
        ctx.pos[n] = i;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = n->src[s];
            if (src) {
                ctx.uses[src]++;
                ctx.consumers[src].push_back(n);
            }
        }
    }

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * n = cgraph->nodes[i];
        if (n && n->op == GGML_OP_MUL) {
            match_anchor(ctx, n, plan);
        }
    }

    if (!check_addresses || plan.anchors.empty()) {
        return;
    }

    // Fixed-point C7R buffer-lifetime guard (un-elided nodes become active writers/readers).
    // If an anchor fails solely due to read-side GET_ROWS elision (e.g. states_extra writes into the
    // persistent cache between GET_ROWS and anchor), roll back ONLY the GET_ROWS elision first so
    // the 10-op sublayer itself remains fused.
    bool changed = true;
    while (changed && !plan.anchors.empty()) {
        changed = false;
        std::vector<const ggml_tensor *> to_drop;
        for (auto & kv : plan.anchors) {
            const int rc = check_anchor_safe(ctx, kv.second, plan.skip);
            if (rc != 0) {
                const bool conv_fail  = (rc == 10 || rc == 20 || rc == 30 || rc == 50 || rc == 70 || rc == 80 || rc == 81 || rc == 2);
                const bool state_fail = (rc == 17 || rc == 37 || rc == 57 || rc == 77 || rc == 2);
                if ((kv.second.conv_idx != nullptr || kv.second.state_idx != nullptr) &&
                    unelide_getrows_on_anchor(kv.second, plan.skip,
                        conv_fail || rc == 70 || rc == 80 || !state_fail,
                        state_fail || rc == 77 || !conv_fail)) {
                    changed = true;
                    continue;
                }
                plan.last_fail = rc;
                to_drop.push_back(kv.first);
            }
        }
        if (!to_drop.empty()) {
            changed = true;
            for (const ggml_tensor * a : to_drop) {
                const auto & el = plan.anchors[a].elided;
                for (const ggml_tensor * t : el) {
                    plan.skip.erase(t);
                }
                plan.anchors.erase(a);
                plan.n_unsafe++;
            }
        }
    }
}
