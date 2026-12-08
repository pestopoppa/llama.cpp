#pragma once

// S1-Q4-FUSE Track A: planner for the WHOLE qwen4exp hyper-connection mix and the merged-inject combine
// (src/models/qwen4exp.cpp build_hc_mix / build_hc_combine). Host-only C++, like hc-fuse-plan.h, so it can be unit-tested
// on the CPU (tests/test-hc-fuse-plan.cpp style) without a GPU.
//
// What it adds on top of AK-ASM-H13b (hc-fuse-plan.h), which only fuses elementwise tails:
//   MIX     anchor = MEAN_D1. Elides RMS_NORM, MUL(gamma), RESHAPE(xn), MUL_MAT(down|down_inject), SCALE, [VIEW lo],
//           SILU, MUL_MAT(up), SIGMOID, MUL, RESHAPE and runs 2 kernels at the anchor (qwen4-hc-fuse.cu):
//             k_q4hc_down: rms_norm*gamma + down matvec + scale  -> the SCALE node's own buffer (merged: the hc_inject
//                          view reads it later, so it is written exactly where the unfused graph left it)
//             k_q4hc_up  : up matvec + sigmoid + xn*gate + mean over hc -> the MEAN_D1 dst
//   COMBINE anchor = ADD. Elides [SCALE], SIGMOID, SCALE, RESHAPE, REPEAT, MUL. Unlike H13b try_combine it accepts the
//           merged #31028 form (no first SCALE, inject = strided VIEW of the down_inject SCALE output), which is the only
//           form in the Qwen4-35B-A3B GGUF (all 80 trunk combines), so H13b's combine fusion never fires on it.
//
// Safety rules (same threat model as hc-fuse-plan.h C7R; ggml-alloc laid out memory for the UNFUSED graph):
//   1. an elided intermediate has exactly the expected number of consumers in this split AND in the whole graph
//      (xn: 2 = down MUL_MAT + gate MUL; everything else 1) and is not a graph output;
//   2. the merged down_inject SCALE is NOT elided-as-dead: it is recomputed at the anchor into its own buffer, so every
//      consumer other than the lo VIEW must come after the anchor in this split (or live in a later split);
//   3. the two device-side scratch areas (lo for the un-merged head mix, xn always) are carved out of ELIDED
//      intermediates whose memory is checked by address: no overlap with the anchor dst, x, gamma, each other, or any
//      node that still runs between the chain start and the anchor;
//   4. every anchor input is checked as in hc-fuse-plan.h anchor_safe (no non-elided writer between chain start and
//      anchor, dst overlaps an input only as an exact same-index alias: combine residual);
//   5. rule 3/4 run to a fixed point, since dropping an anchor un-elides its chain (whose nodes then write memory).
// Shape/type gates (anything else runs unfused, i.e. falls through to H13b and the stock kernels):
//   x f32 [E,H,T] nb0==4, 1 <= T <= GGML_HIP_Q4_HC_FUSE_MAX_T (default 8), E % 1024 == 0, H*E <= 8192, H | 64,
//   (Wave35B, GGML_HIP_Q4_HC_SLICE_T32, default on: BF16 mixes of the W31C shape and the MoE combine up to T = 32)
//   gamma f32 contiguous with E*H elements, weights F32/F16/BF16/Q8_0 (Q8_0 can be excluded: GGML_HIP_Q4_HC_FUSE_Q8=0),
//   low rank R % 256 == 0 && R <= 512, all vector rows 16-byte aligned.
// The un-merged mix WITH an inject (separate hc_*_inject MUL_MAT reading xn) is deliberately not matched (xn would have
// 3 consumers): no Qwen4 GGUF uses it, and H13b still covers its tail.

#include "ggml.h"
#include "../ggml-impl.h"
#include "hc-fuse-plan.h"
#include "plan-index.h"
#include "qwen4-wave3b-plan.h"

#include <algorithm>
#include <cstdlib>
#include <unordered_map>
#include <unordered_set>
#include <vector>

enum ggml_cuda_q4hc_kind { Q4HC_MIX = 1, Q4HC_COMBINE = 2 };

struct ggml_cuda_q4hc_anchor {
    ggml_cuda_q4hc_kind kind;
    // ---- MIX
    const ggml_tensor * x      = nullptr;  // res_hc [E,H,T] (RMS_NORM src)
    const ggml_tensor * gamma  = nullptr;  // [E,H] f32
    const ggml_tensor * w_down = nullptr;  // [D, Rout]  (down_inject: Rout = R + H, else R)
    const ggml_tensor * w_up   = nullptr;  // [R, D]
    void *              lo     = nullptr;  // scaled down output, row t at lo + t*lo_ld floats (merged: the SCALE node data)
    int64_t             lo_ld  = 0;        // floats
    void *              xn     = nullptr;  // scratch, xn [D, T] contiguous (elided intermediate memory)
    float               eps    = 0.0f;
    float               s_lo   = 1.0f, b_lo = 0.0f;  // SCALE(s, b) applied to the down matvec
    int64_t             E = 0, H = 0, T = 0, R = 0, Rout = 0;
    bool                merged = false;  // #31028 down_inject: lo = rows [0,R) of the SCALE, inject = rows [R,R+H)
    // ---- COMBINE: out = res + bo * (s2 * sigmoid([s1 *] inj [+ b1]) + b2)
    const ggml_tensor * res = nullptr;     // [E,H,T]
    const ggml_tensor * bo  = nullptr;     // block_out viewed [E,1,T]
    const ggml_tensor * inj = nullptr;     // [H,T] (merged: strided VIEW)
    const ggml_tensor * experts = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights = nullptr;
    const ggml_tensor * gate_w = nullptr;
    const ggml_tensor * gate_x = nullptr;
    const ggml_tensor * shexp = nullptr;
    bool                has_s1 = false;
    float               s1 = 1.0f, b1 = 0.0f, s2 = 1.0f, b2 = 0.0f;
    // ---- Wave9D combine -> mix fold (GGML_HIP_Q4_COMBINE_MIX_FUSE)
    const ggml_tensor * fold   = nullptr;  // MIX: the COMBINE anchor whose dst is this mix's x, deferred to this anchor
    bool                folded = false;    // COMBINE: runs inside the mix anchor that consumes it (no own launch)
};

struct ggml_cuda_q4hc_plan {
    ggml_plan_map<ggml_cuda_q4hc_kind>   skip;      // elided node -> the kind of its chain
    ggml_plan_map<ggml_cuda_q4hc_anchor> anchors;
    ggml_plan_map<ggml_plan_vec>         chains;    // anchor -> its elided nodes
    ggml_plan_map<ggml_plan_vec>         scratch;   // anchor -> elided nodes whose memory it writes
    int n_unsafe = 0;
    int n_mix = 0, n_combine = 0;
    int n_fold = 0;
};

struct ggml_cuda_q4hc_opts {
    bool    wave2b   = false;
    bool    wave3b   = false;
    bool    mix      = true;
    bool    combine  = true;
    bool    allow_q8 = true;
    int64_t max_t    = 8;
    bool    fold     = false;  // Wave9D
    int64_t fold_max_t = 1;    // Wave32O: largest T whose plain combine may be folded (k_q4hc_batch_cdown_w32o)
    int64_t mix_slice_t = 0;   // Wave35B: largest T of a BF16 mix run as token slices <= 8 (0: max_t is the limit)
    int64_t moe_max_t   = 8;   // Wave35B: largest T of the MoE + shexp combine (wave3b on)
};

// ------------------------------------------------------------------------------------------------- Wave35B slices
// GGML_HIP_Q4_HC_SLICE_T32 (default 1, 0 disables): T = 9..32. A BF16 mix runs the W31C kernels once per balanced token slice of at
// most 8 tokens; the MoE combine takes T from its grid and needs no slicing. Q8_0 mixes keep T <= max_t.
#define GGML_Q4HC_SLICE_NT    8
#define GGML_Q4HC_SLICE_MAX_T 32

inline bool ggml_q4hc_slice_t32_enabled() {
    const char * v = std::getenv("GGML_HIP_Q4_HC_SLICE_T32");
    return v == nullptr || std::atoi(v) != 0;
}

inline int64_t ggml_q4hc_slice_count(int64_t T) { return (T + GGML_Q4HC_SLICE_NT - 1) / GGML_Q4HC_SLICE_NT; }

// slice i covers tokens [t0, t0 + n): sizes differ by at most 1, largest first (so T >= 9 gives 4 <= n <= 8)
inline void ggml_q4hc_slice_range(int64_t T, int64_t i, int64_t & t0, int64_t & n) {
    const int64_t ns = ggml_q4hc_slice_count(T), q = T / ns, r = T % ns;
    t0 = i * q + std::min(i, r);
    n  = q + (i < r ? 1 : 0);
}

// Tokens [t0, t0 + n) of a MIX anchor (and of the COMBINE folded into it) as a self-contained anchor. Only host tensor
// headers are copied: strides are kept, data moves by whole tokens. gamma and the weights have no token dimension.
// The anchors point into this object, so it is not copyable.
struct ggml_cuda_q4hc_mix_slice {
    ggml_tensor           x, dst, res, bo, inj;
    ggml_cuda_q4hc_anchor an, can;  // can.kind == Q4HC_COMBINE only if a folded combine was given; its dst is &x

    ggml_cuda_q4hc_mix_slice(const ggml_cuda_q4hc_anchor & mix, const ggml_tensor * mix_dst,
                             const ggml_cuda_q4hc_anchor * cmb, int64_t t0, int64_t n) : an(mix), can(cmb ? *cmb : mix) {
        view(x, mix.x, 2, t0, n);
        view(dst, mix_dst, 2, t0, n);
        an.x    = &x;
        an.T    = n;
        an.lo   = (float *) mix.lo + t0 * mix.lo_ld;
        an.xn   = (float *) mix.xn + t0 * mix.E * mix.H;
        an.fold = nullptr;
        if (cmb) {
            view(res, cmb->res, 2, t0, n);
            view(bo, cmb->bo, 2, t0, n);
            view(inj, cmb->inj, 1, t0, n);
            can.res = &res;
            can.bo  = &bo;
            can.inj = &inj;
            can.T   = n;
        }
    }
    ggml_cuda_q4hc_mix_slice(const ggml_cuda_q4hc_mix_slice &) = delete;
    ggml_cuda_q4hc_mix_slice & operator=(const ggml_cuda_q4hc_mix_slice &) = delete;

private:
    static void view(ggml_tensor & v, const ggml_tensor * t, int dim, int64_t t0, int64_t n) {
        v         = *t;
        v.ne[dim] = n;
        v.data    = (char *) t->data + t0 * t->nb[dim];
    }
};

namespace ggml_q4hc_detail {

using ggml_hc_plan_detail::f32c;
using ggml_hc_plan_detail::global_uses;
using ggml_hc_plan_detail::is_noop;
using ggml_hc_plan_detail::is_unary;
using ggml_hc_plan_detail::overlaps;
using ggml_hc_plan_detail::root_of;

// Wave 32B-2: positions and use counts come from the flat ggml_plan_index; `skip` mirrors
// plan.skip by node position so the window scans do not hash.
struct q4_ctx {
    const ggml_cgraph *    graph = nullptr;
    ggml_plan_index &      ix;
    std::vector<uint8_t> & skip;
    ggml_cuda_q4hc_opts    opts;

    int pos(const ggml_tensor * t) const {
        const int p = ix.pos(t);
        GGML_ASSERT(p >= 0);
        return p;
    }
};

// elidable with exactly n consumers, all of them in this split
inline bool inner_n(const q4_ctx & c, const ggml_tensor * t, int n) {
    if (!t || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    const ggml_plan_index::info * e = c.ix.get(t);
    return e && e->uses == n && global_uses(c.graph, t) == n;
}
inline bool inner1(const q4_ctx & c, const ggml_tensor * t) { return inner_n(c, t, 1); }

inline void elide(const q4_ctx & c, ggml_cuda_q4hc_plan & plan, const ggml_tensor * t, ggml_cuda_q4hc_kind kind) {
    plan.skip[t]      = kind;
    c.skip[c.pos(t)]  = 1;
}

inline bool aligned16(const void * p) { return ((uintptr_t) p & 15) == 0; }

inline bool weight_ok(const q4_ctx & c, const ggml_tensor * w, int64_t ne0, int64_t ne1) {
    if (!w || w->ne[0] != ne0 || w->ne[1] != ne1 || w->ne[2] != 1 || w->ne[3] != 1) return false;
    if (w->nb[0] != ggml_type_size(w->type)) return false;
    switch (w->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            // 8 elements per lane per 16-byte (BF16/F16) or 2x16-byte (F32) load
            return ggml_row_size(w->type, ne0) == w->nb[1] && w->nb[1] % 16 == 0 && (!w->data || aligned16(w->data));
        case GGML_TYPE_Q8_0:
            // 34-byte blocks, read with 2-byte loads; rows must be whole blocks
            return c.opts.allow_q8 && ne0 % 32 == 0 && w->nb[1] == ggml_row_size(w->type, ne0) &&
                   (!w->data || ((uintptr_t) w->data & 1) == 0);
        default:
            return false;
    }
}

inline bool same_alias(const ggml_tensor * a, const ggml_tensor * b) {
    return a->data == b->data && ggml_nbytes(a) == ggml_nbytes(b) && a->nb[1] == b->nb[1] && a->nb[2] == b->nb[2];
}

// Wave35B: the shape contract of q4hc_batch_w31c, BF16 only. T > max_t has no other kernel to fall back to, so everything
// that function checks per anchor must hold here (weight_ok already pinned dense rows and 16-byte alignment).
inline bool mix_slice_ok(const q4_ctx & c, const ggml_tensor * w_down, const ggml_tensor * w_up,
                         int64_t E, int64_t H, int64_t T, int64_t R, int64_t Rout) {
    return T > GGML_Q4HC_SLICE_NT && T <= std::min<int64_t>(c.opts.mix_slice_t, GGML_Q4HC_SLICE_MAX_T) &&
           w_down->type == GGML_TYPE_BF16 && w_up->type == GGML_TYPE_BF16 &&
           E == 2048 && H == 4 && R == 256 && (Rout == 256 || Rout == 260);
}

// ---------------------------------------------------------------------------------------------------------- MIX
// anchor: mean = MEAN_D1(RESHAPE(MUL(xn, SIGMOID(MUL_MAT(w_up, SILU(lo))))))
//   lo  = VIEW(SCALE(MUL_MAT(w_down_inject, xn)), R)  (merged #31028)   or   SCALE(MUL_MAT(w_down, xn))  (un-merged)
//   xn  = RESHAPE(MUL(RMS_NORM(x), gamma))
inline bool match_mix(const q4_ctx & c, const ggml_tensor * mean, ggml_cuda_q4hc_plan & plan) {
    if (!mean || mean->op != GGML_OP_MEAN_D1 || !f32c(mean) || mean->ne[1] != 1 || mean->ne[3] != 1) return false;
    const ggml_tensor * rg = mean->src[0];
    if (!rg || rg->op != GGML_OP_RESHAPE || !inner1(c, rg) || !ggml_is_contiguous(rg)) return false;
    const ggml_tensor * g = rg->src[0];
    if (!g || g->op != GGML_OP_MUL || !inner1(c, g) || !f32c(g)) return false;
    const ggml_tensor * xn  = g->src[0];  // unfused operand order: mul(xn, gate)
    const ggml_tensor * sig = g->src[1];
    if (!is_unary(sig, GGML_UNARY_OP_SIGMOID) || !inner1(c, sig) || !f32c(sig)) return false;
    const ggml_tensor * up = sig->src[0];
    if (!up || up->op != GGML_OP_MUL_MAT || !inner1(c, up) || !f32c(up)) return false;
    const ggml_tensor * silu = up->src[1];
    if (!is_unary(silu, GGML_UNARY_OP_SILU) || !inner1(c, silu) || !f32c(silu)) return false;

    // lo: merged (VIEW of SCALE) or un-merged (SCALE)
    const ggml_tensor * lov = nullptr;
    const ggml_tensor * sc  = silu->src[0];
    bool merged = false;
    if (sc && sc->op == GGML_OP_VIEW) {
        lov = sc;
        if (!inner1(c, lov) || lov->view_offs != 0 || lov->nb[0] != sizeof(float)) return false;
        sc     = lov->src[0];
        merged = true;
    }
    if (!sc || sc->op != GGML_OP_SCALE || !f32c(sc)) return false;
    if (merged) {
        if (lov->view_src != sc || lov->nb[1] != sc->nb[1] || lov->ne[1] != sc->ne[1]) return false;
    } else if (!inner1(c, sc)) {
        return false;
    }
    const ggml_tensor * dn = sc->src[0];
    if (!dn || dn->op != GGML_OP_MUL_MAT || !inner1(c, dn) || !f32c(dn) || dn->src[1] != xn) return false;

    // xn = RESHAPE(MUL(RMS_NORM(x), gamma)), consumed by exactly the down MUL_MAT and the gate MUL
    if (!xn || xn->op != GGML_OP_RESHAPE || !inner_n(c, xn, 2) || !f32c(xn)) return false;
    const ggml_tensor * nm = xn->src[0];
    if (!nm || nm->op != GGML_OP_MUL || !inner1(c, nm) || !f32c(nm)) return false;
    const ggml_tensor * rms   = nm->src[0];
    const ggml_tensor * gamma = nm->src[1];
    if (!rms || rms->op != GGML_OP_RMS_NORM || !inner1(c, rms) || !f32c(rms)) return false;
    const ggml_tensor * x = rms->src[0];
    if (!x || x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->ne[3] != 1) return false;

    const int64_t E = x->ne[0], H = x->ne[1], T = x->ne[2], D = E * H;
    if (T < 1 || T > std::max(c.opts.max_t, c.opts.mix_slice_t) || H < 1 || H > 64 || 64 % H != 0 || E % 1024 != 0 || D > 8192) return false;
    if (x->nb[1] % 16 != 0 || x->nb[2] % 16 != 0 || (x->data && !aligned16(x->data))) return false;
    if (!ggml_are_same_shape(rms, x) || !ggml_are_same_shape(nm, x)) return false;
    if (!f32c(gamma) || ggml_nelements(gamma) != D || gamma->ne[0] != E || (gamma->data && !aligned16(gamma->data))) return false;
    if (xn->ne[0] != D || xn->ne[1] != T || g->ne[0] != D || g->ne[1] != T || !ggml_are_same_shape(up, g) || !ggml_are_same_shape(sig, g)) return false;
    if (rg->ne[0] != E || rg->ne[1] != H || rg->ne[2] != T || mean->ne[0] != E || mean->ne[2] != T) return false;

    const ggml_tensor * w_down = dn->src[0];
    const ggml_tensor * w_up   = up->src[0];
    const int64_t R    = silu->ne[0];
    const int64_t Rout = sc->ne[0];
    if (R % 256 != 0 || R > 512 || silu->ne[1] != T || dn->ne[0] != Rout || dn->ne[1] != T || sc->ne[1] != T) return false;
    if (merged ? (lov->ne[0] != R || Rout <= R) : (Rout != R)) return false;
    if (!weight_ok(c, w_down, D, Rout) || !weight_ok(c, w_up, R, D)) return false;
    if (T > c.opts.max_t && !mix_slice_ok(c, w_down, w_up, E, H, T, R, Rout)) return false;
    if (sc->nb[1] % sizeof(float) != 0) return false;

    // rule 2: merged -- every other consumer of the down_inject SCALE (the hc_inject VIEW / its get_rows) runs after the anchor
    // srcs precede their readers, so every offending reader (of sc, or of a view of sc other than lov) sits between sc and
    // the anchor; a VIEW of sc is not a reader itself
    if (merged) {
        const int apos = c.pos(mean);
        for (int i = c.pos(sc) + 1; i <= apos; ++i) {
            const ggml_tensor * u = c.graph->nodes[i];
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                const ggml_tensor * s = u->src[j];
                if (!s || s == lov) continue;
                if (s == sc ? u->view_src != sc : s->view_src == sc) return false;
            }
        }
    }

    ggml_cuda_q4hc_anchor an{Q4HC_MIX};
    an.x = x; an.gamma = gamma; an.w_down = w_down; an.w_up = w_up;
    an.eps = ggml_get_op_params_f32(rms, 0);
    an.s_lo = ggml_get_op_params_f32(sc, 0);
    an.b_lo = ggml_get_op_params_f32(sc, 1);
    an.E = E; an.H = H; an.T = T; an.R = R; an.Rout = Rout;
    an.merged = merged;
    // lo/xn pointers are bound after address checks (bind_mix_scratch)
    plan.anchors[mean] = an;
    auto & chain = plan.chains[mean];
    if (lov) chain = { rms, nm, xn, dn, sc, silu, up, sig, g, rg, lov };
    else     chain = { rms, nm, xn, dn, sc, silu, up, sig, g, rg };
    for (const ggml_tensor * t : chain) elide(c, plan, t, Q4HC_MIX);
    // scratch candidates, in preference order. lo: merged -> the SCALE itself (mandatory); xn: any [D,T] f32 intermediate
    auto & scr = plan.scratch[mean];
    if (merged) {
        scr = { sc, /*lo*/ nm, up, sig, g /*xn*/ };
    } else {
        scr = { sc, dn, silu /*lo*/, nm, up, sig, g /*xn*/ };
    }
    plan.n_mix++;
    return true;
}

// ------------------------------------------------------------------------------------------------------ COMBINE
// anchor: add = ADD(res, MUL(REPEAT(bo [E,1,T]), RESHAPE(SCALE(SIGMOID(inj | SCALE(inj))) [1,H,T])))
inline bool match_combine(const q4_ctx & c, const ggml_tensor * add, ggml_cuda_q4hc_plan & plan) {
    if (!add || add->op != GGML_OP_ADD || !f32c(add) || add->ne[3] != 1) return false;
    const ggml_tensor * res = add->src[0];  // unfused order: add(residual, mul)
    const ggml_tensor * m   = add->src[1];
    if (!m || m->op != GGML_OP_MUL || !inner1(c, m) || !f32c(m) || !ggml_are_same_shape(m, add)) return false;
    if (!res || res->type != GGML_TYPE_F32 || res->nb[0] != sizeof(float) || !ggml_are_same_shape(res, add)) return false;
    const ggml_tensor * rep = m->src[0];  // unfused order: mul(b_rep, w)
    const ggml_tensor * wr  = m->src[1];
    if (!rep || rep->op != GGML_OP_REPEAT || !inner1(c, rep) || !f32c(rep) || !ggml_are_same_shape(rep, add)) return false;
    if (!wr || wr->op != GGML_OP_RESHAPE || !inner1(c, wr)) return false;
    const ggml_tensor * s2 = wr->src[0];
    if (!s2 || s2->op != GGML_OP_SCALE || !inner1(c, s2) || !f32c(s2)) return false;
    const ggml_tensor * sg = s2->src[0];
    if (!is_unary(sg, GGML_UNARY_OP_SIGMOID) || !inner1(c, sg) || !f32c(sg)) return false;
    const ggml_tensor * inj = sg->src[0];
    const ggml_tensor * s1  = nullptr;
    if (inj && inj->op == GGML_OP_SCALE && inner1(c, inj) && f32c(inj)) {
        s1  = inj;
        inj = s1->src[0];
    }
    const ggml_tensor * bo = rep->src[0];
    const int64_t E = add->ne[0], H = add->ne[1], T = add->ne[2];
    if (!inj || inj->type != GGML_TYPE_F32 || inj->nb[0] != sizeof(float) || inj->ne[0] != H || inj->ne[1] != T ||
        inj->ne[2] != 1 || inj->ne[3] != 1) return false;
    if (!bo || bo->type != GGML_TYPE_F32 || bo->nb[0] != sizeof(float) || bo->ne[0] != E || bo->ne[1] != 1 || bo->ne[2] != T || bo->ne[3] != 1) return false;
    if (wr->ne[0] != 1 || wr->ne[1] != H || wr->ne[2] != T || ggml_nelements(sg) != H * T) return false;
    if (E % 4 != 0 || res->nb[1] % 16 != 0 || res->nb[2] % 16 != 0 || bo->nb[2] % 16 != 0) return false;
    if ((res->data && !aligned16(res->data)) || (bo->data && !aligned16(bo->data)) || (add->data && !aligned16(add->data))) return false;

    ggml_cuda_q4hc_anchor an{Q4HC_COMBINE};
    an.res = res; an.bo = bo; an.inj = inj;
    an.has_s1 = s1 != nullptr;
    if (s1) { an.s1 = ggml_get_op_params_f32(s1, 0); an.b1 = ggml_get_op_params_f32(s1, 1); }
    an.s2 = ggml_get_op_params_f32(s2, 0);
    an.b2 = ggml_get_op_params_f32(s2, 1);
    an.E = E; an.H = H; an.T = T;
    plan.anchors[add] = an;
    auto & chain = plan.chains[add];
    if (s1) chain = { m, rep, wr, s2, sg, s1 };
    else    chain = { m, rep, wr, s2, sg };
    for (const ggml_tensor * t : chain) elide(c, plan, t, Q4HC_COMBINE);
    plan.n_combine++;
    return true;
}

// Small-batch extension of an existing HC combine; all extra intermediates are single-use.
inline bool match_wave2b(const q4_ctx & c, const ggml_tensor * dst, ggml_cuda_q4hc_plan & plan) {
    auto ia = plan.anchors.find(dst);
    if (!c.opts.wave2b || ia == plan.anchors.end() || ia->second.kind != Q4HC_COMBINE) return false;
    auto an = ia->second;
    if (an.T < 1 || an.T > (c.opts.wave3b ? c.opts.moe_max_t : 1) || an.E < 256 || an.E > 8192 || an.E % 256 || an.H > 8) return false;
    const ggml_tensor * bo = an.bo;
    if (bo->op != GGML_OP_RESHAPE || !inner1(c, bo) || !f32c(bo)) return false;
    const ggml_tensor * add = bo->src[0];
    if (!add || add->op != GGML_OP_ADD || !inner1(c, add) || !f32c(add)) return false;
    const ggml_tensor * red = add->src[0];
    const ggml_tensor * mul = add->src[1];
    if (!mul || mul->op != GGML_OP_MUL || !inner1(c, mul) || !f32c(mul)) return false;
    const ggml_tensor * sig = mul->src[1];
    if (!is_unary(sig, GGML_UNARY_OP_SIGMOID) || !inner1(c, sig) || !f32c(sig)) return false;
    const ggml_tensor * mm = sig->src[0];
    if (!mm || mm->op != GGML_OP_MUL_MAT || !inner1(c, mm) || !f32c(mm) || ggml_nelements(mm) != an.T) return false;
    an.gate_w = mm->src[0]; an.gate_x = mm->src[1]; an.shexp = mul->src[0];
    if (!f32c(an.gate_w) || an.gate_w->ne[0] != an.E || ggml_nelements(an.gate_w) != an.E ||
        (an.gate_w->data && !aligned16(an.gate_w->data))) return false;
    for (const ggml_tensor * t : {an.gate_x, an.shexp, add, mul}) {
        if (!f32c(t) || t->ne[0] != an.E || t->ne[1] != an.T || ggml_nelements(t) != an.E * an.T ||
            (t->data && !aligned16(t->data))) return false;
    }
    ggml_plan_vec extra = {bo, add, mul, sig, mm};
    ggml_plan_vec views;
    while (red && red->op == GGML_OP_ADD) {
        if (!inner1(c, red) || !f32c(red) || ggml_nelements(red) != an.E * an.T || views.size() >= 14) return false;
        extra.push_back(red); views.push_back(red->src[1]); red = red->src[0];
    }
    views.push_back(red);
    std::reverse(views.begin(), views.end());
    const int k = (int) views.size();
    if (k < 2 || k > 15 || !red) return false;
    const ggml_tensor * weighted = red->src[0];
    if (!weighted || weighted->op != GGML_OP_MUL || !f32c(weighted) || !inner_n(c, weighted, k) ||
        weighted->ne[0] != an.E || weighted->ne[1] != k || weighted->ne[2] != an.T || weighted->ne[3] != 1) return false;
    for (int j = 0; j < k; ++j) {
        const ggml_tensor * v = views[j];
        if (!v || v->op != GGML_OP_VIEW || !inner1(c, v) || v->src[0] != weighted || v->view_src != weighted ||
            v->type != GGML_TYPE_F32 || v->ne[0] != an.E || v->ne[1] != an.T || v->ne[2] != 1 || v->ne[3] != 1 ||
            v->nb[0] != sizeof(float) || v->nb[1] != weighted->nb[2] || v->view_offs != j * weighted->nb[1]) return false;
        extra.push_back(v);
    }
    auto split = [&](const ggml_tensor * m, const ggml_tensor *& full, const ggml_tensor *& scalar) {
        full = m->src[0]; scalar = m->src[1];
        return f32c(full) && f32c(scalar) && ggml_are_same_shape(full, m) &&
               scalar->ne[0] == 1 && scalar->ne[1] == m->ne[1] && scalar->ne[2] == an.T && scalar->ne[3] == 1;
    };
    if (!split(weighted, an.experts, an.weights)) return false;
    if (an.experts->op == GGML_OP_MUL) {
        const ggml_tensor * raw = nullptr;
        const ggml_tensor * scale = nullptr;
        if (split(an.experts, raw, scale)) {
            if (!inner1(c, an.experts)) return false;
            extra.push_back(an.experts); an.experts = raw; an.expert_scale = scale;
        }
    }
    extra.push_back(weighted);
    if (an.experts->data && !aligned16(an.experts->data)) return false;
    for (const ggml_tensor * t : extra) if (plan.skip.count(t) || plan.anchors.count(t)) return false;
    ia->second = an;
    auto & chain = plan.chains.at(dst);
    chain.insert(chain.end(), extra.begin(), extra.end());
    for (const ggml_tensor * t : extra) elide(c, plan, t, Q4HC_COMBINE);
    return true;
}

// ------------------------------------------------------------------------------------------------------ safety
struct region { const char * p; size_t n; };
inline bool ovl(region a, region b) { return a.p < b.p + b.n && b.p < a.p + a.n; }
inline region reg(const ggml_tensor * t) { return { (const char *) t->data, ggml_nbytes(t) }; }

inline int chain_start(const q4_ctx & c, const ggml_cuda_q4hc_plan & plan, const ggml_tensor * dst) {
    int s = c.pos(dst);
    for (const ggml_tensor * t : plan.chains.at(dst)) s = std::min(s, c.pos(t));
    return s;
}

// a node that still runs (not elided by this plan, not a no-op) between chain start and anchor writes `r`?
inline bool clobbered(const q4_ctx & c, int i0, int i1, region r, const ggml_tensor * except_root) {
    for (int i = i0; i < i1; ++i) {
        if (c.skip[i]) continue;
        const ggml_tensor * w = c.graph->nodes[i];
        if (w == except_root || is_noop(w) || !w->data) continue;
        if (ovl(reg(w), r)) return true;
    }
    return false;
}

inline bool input_safe(const q4_ctx & c, int cs, int apos, const ggml_tensor * x) {
    if (!x->data) return false;
    const ggml_tensor * r  = root_of(x);
    const int           i0 = std::max(cs + 1, c.ix.pos(r) + 1);  // pos -1: no producer in this split
    return !clobbered(c, i0, apos, reg(x), r);
}

// bind lo / xn scratch for a MIX anchor; false -> anchor must be dropped
inline bool bind_mix(const q4_ctx & c, const ggml_cuda_q4hc_plan & plan, const ggml_tensor * dst, ggml_cuda_q4hc_anchor & an) {
    if (!dst->data) return false;
    const int apos = c.pos(dst);
    const int cs   = chain_start(c, plan, dst);
    const region rd = reg(dst), rx = reg(an.x), rgam = reg(an.gamma);
    if (ovl(rd, rx) || ovl(rd, rgam)) return false;
    if (!input_safe(c, cs, apos, an.x) || !input_safe(c, cs, apos, an.gamma)) return false;
    const ggml_plan_vec & scr = plan.scratch.at(dst);
    const size_t lo_bytes = (size_t) an.Rout * an.T * sizeof(float);
    const size_t xn_bytes = (size_t) an.E * an.H * an.T * sizeof(float);
    const bool   merged   = an.merged;
    auto usable = [&](const ggml_tensor * t, size_t need, region avoid) -> bool {
        if (!t->data || ggml_nbytes(t) < need || !aligned16(t->data)) return false;
        const region r{ (const char *) t->data, need };
        return !ovl(r, rd) && !ovl(r, rx) && !ovl(r, rgam) && !ovl(r, avoid) && !clobbered(c, cs + 1, apos, r, nullptr);
    };
    const ggml_tensor * lo_t = nullptr;
    size_t ilo = 0;
    if (merged) {
        lo_t = scr[0];  // the SCALE: its rows hold [lo | inject], row stride nb[1]
        const region r{ (const char *) lo_t->data, ggml_nbytes(lo_t) };
        if (!lo_t->data || ovl(r, rd) || ovl(r, rx) || ovl(r, rgam) || clobbered(c, cs + 1, apos, r, nullptr)) return false;
        an.lo    = lo_t->data;
        an.lo_ld = (int64_t) (lo_t->nb[1] / sizeof(float));
        ilo      = 1;
    } else {
        for (; ilo < 3 && !lo_t; ++ilo) {
            if (usable(scr[ilo], lo_bytes, region{ nullptr, 0 })) lo_t = scr[ilo];
        }
        if (!lo_t) return false;
        an.lo    = lo_t->data;
        an.lo_ld = an.Rout;
        ilo      = 3;
    }
    const region rlo{ (const char *) an.lo, (size_t) (an.lo_ld * (an.T - 1) + an.Rout) * sizeof(float) };
    for (size_t i = ilo; i < scr.size(); ++i) {
        if (usable(scr[i], xn_bytes, rlo)) {
            an.xn = scr[i]->data;
            return true;
        }
    }
    return false;
}

inline bool combine_safe(const q4_ctx & c, const ggml_cuda_q4hc_plan & plan, const ggml_tensor * dst, const ggml_cuda_q4hc_anchor & an) {
    if (!dst->data) return false;
    const int apos = c.pos(dst);
    const int cs   = chain_start(c, plan, dst);
    const region rd = reg(dst);
    for (const ggml_tensor * x : { an.res, an.experts ? nullptr : an.bo, an.inj, an.experts,
                                 an.expert_scale, an.weights, an.gate_w, an.gate_x, an.shexp }) {
        if (!x) continue;
        if (!x->data) return false;
        const bool alias_ok = x == an.res && same_alias(dst, x);
        if (ovl(rd, reg(x)) && !alias_ok) return false;
        if (!input_safe(c, cs, apos, x)) return false;
    }
    return true;
}

// ------------------------------------------------------------------------------------------------- Wave9D fold
// A plain (non-MoE) T == 1 COMBINE anchor C whose dst is exactly the x of a later MIX anchor M (R == 256: the
// k_q4hc_mix8 shape) is deferred into M: k_q4hc_cmix8 builds x in registers from res / bo / inj and stores it to
// C's dst itself. Sound iff
//   F1 every node strictly between C and M is elided by this plan or a no-op view: nothing runs in that window, so
//      nothing reads C's dst before M writes it, and nothing writes res / bo / inj before M reads them
//      (C's own inputs were already proven intact up to C by combine_safe);
//   F2 (addresses) res / bo / inj do not overlap any memory M writes while other blocks may still read them: the mix
//      dst, lo (merged: the whole down_inject SCALE), xn. (x == C dst vs lo / xn / dst is bind_mix's rx check;
//      C dst vs bo / inj and the exact-alias res rule are combine_safe's.)
//   F3 T > 1 (Wave32O: k_q4hc_batch_cdown_w32o stores C's dst while other blocks still read res): res does not overlap
//      C's dst at all. The allocation deps keep res alive to M, so gallocr does not place C in res' buffer.
// Consumers of C's dst after M (next combine's residual, layer_inp, h_nextn) see the value M stored.
// check_addresses=false (graph_optimize): F1 only, so ggml_cuda_q4hc_add_alloc_deps keeps res / bo / inj alive to M.
inline void fold_combines(const q4_ctx & c, ggml_cuda_q4hc_plan & plan, bool check_addresses) {
    plan.n_fold = 0;
    if (!c.opts.fold) return;
    for (auto & kv : plan.anchors) {
        const ggml_tensor *     m  = kv.first;
        ggml_cuda_q4hc_anchor & an = kv.second;
        if (an.kind != Q4HC_MIX || an.T > std::max<int64_t>(1, c.opts.fold_max_t) || an.R != 256) continue;
        auto ic = plan.anchors.find(an.x);
        if (ic == plan.anchors.end() || ic->second.kind != Q4HC_COMBINE || ic->second.folded) continue;
        const ggml_cuda_q4hc_anchor & cn = ic->second;
        const ggml_tensor * cd = ic->first;
        if (cn.experts || cn.T != an.T || cn.E != an.E || cn.H != an.H || !ggml_is_contiguous(cd)) continue;
        if (cn.inj->nb[0] != sizeof(float)) continue;
        const int cpos = c.pos(cd), mpos = c.pos(m);
        if (cpos >= mpos) continue;
        bool ok = true;  // F1
        for (int i = cpos + 1; i < mpos && ok; ++i) {
            ok = c.skip[i] || is_noop(c.graph->nodes[i]);
        }
        if (!ok) continue;
        if (check_addresses) {  // F2
            if (!an.lo || !an.xn || !m->data) continue;
            if (an.T > 1 && (!cn.res->data || ovl(reg(cn.res), reg(cd)))) continue;  // F3
            const size_t lo_n = (size_t) (an.lo_ld * (an.T - 1) + (an.merged ? an.lo_ld : an.Rout)) * sizeof(float);
            const region w[3] = { reg(m), { (const char *) an.lo, lo_n },
                                  { (const char *) an.xn, (size_t) (an.E * an.H * an.T) * sizeof(float) } };
            for (const ggml_tensor * x : { cn.res, cn.bo, cn.inj }) {
                if (!x->data) { ok = false; break; }
                for (const region & r : w) ok = ok && !ovl(reg(x), r);
            }
            if (!ok) continue;
        }
        an.fold          = cd;
        ic->second.folded = true;
        plan.n_fold++;
    }
}

} // namespace ggml_q4hc_detail

// Build the plan for one graph evaluation. `cgraph` may be a scheduler split view of a larger graph.
// check_addresses=false: graph_optimize (no data yet) -- match only, skip rules 3-5; used only to EXTEND lifetimes.
inline void ggml_cuda_q4hc_plan_build(const ggml_cgraph * cgraph, const ggml_cuda_q4hc_opts & opts, ggml_cuda_q4hc_plan & plan,
                                      bool check_addresses = true) {
    using namespace ggml_q4hc_detail;
    plan.skip.clear(); plan.anchors.clear(); plan.chains.clear(); plan.scratch.clear();
    plan.n_unsafe = 0; plan.n_mix = 0; plan.n_combine = 0; plan.n_fold = 0;
    bool any = false;  // cheap pre-check: only qwen4exp-style graphs carry MEAN_D1
    for (int i = 0; i < cgraph->n_nodes && !any; ++i) any = cgraph->nodes[i]->op == GGML_OP_MEAN_D1;
    if (!any) return;

    static thread_local std::vector<uint8_t> skip;
    static thread_local std::vector<int>     order;  // anchor positions, ascending
    skip.assign((size_t) cgraph->n_nodes, 0);
    order.clear();
    q4_ctx c{ cgraph, ggml_plan_index::scratch(), skip, opts };
    c.ix.build(cgraph, /*with_edges=*/false);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if ((n->op != GGML_OP_MEAN_D1 && n->op != GGML_OP_ADD) || skip[i]) continue;  // the only anchor ops
        if (n->op == GGML_OP_MEAN_D1 ? c.opts.mix && match_mix(c, n, plan) : c.opts.combine && match_combine(c, n, plan)) {
            order.push_back(i);
        }
    }
    if (c.opts.wave2b) {
        for (const int i : order) match_wave2b(c, cgraph->nodes[i], plan);
    }
    // a node must never be both an anchor and elided; if it ever happens, fuse nothing
    for (const int i : order) {
        if (skip[i]) {
            plan.skip.clear(); plan.anchors.clear(); plan.chains.clear(); plan.scratch.clear();
            return;
        }
    }
    if (!check_addresses) {
        fold_combines(c, plan, false);
        return;
    }
    // rules 3-5 to a fixed point
    for (bool changed = true; changed;) {
        changed = false;
        size_t n_kept = 0;
        for (const int i : order) {
            const ggml_tensor * dst = cgraph->nodes[i];
            ggml_cuda_q4hc_anchor & an = plan.anchors.at(dst);
            const bool ok = an.kind == Q4HC_MIX ? bind_mix(c, plan, dst, an) : combine_safe(c, plan, dst, an);
            if (ok) { order[n_kept++] = i; continue; }
            for (const ggml_tensor * t : plan.chains[dst]) { plan.skip.erase(t); skip[c.pos(t)] = 0; }
            plan.chains.erase(dst);
            plan.scratch.erase(dst);
            if (an.kind == Q4HC_MIX) plan.n_mix--; else plan.n_combine--;
            plan.anchors.erase(dst);
            plan.n_unsafe++;
            changed = true;
        }
        order.resize(n_kept);
    }
    fold_combines(c, plan, true);
}
