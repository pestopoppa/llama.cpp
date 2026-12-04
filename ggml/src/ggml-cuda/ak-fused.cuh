#pragma once

// AK_DF2_HOST_ONLY: tests/test-df2-fuse-match.cpp includes this header without CUDA/HIP to run the exact
// DFLASH2 conv / selector matcher predicates on host-built graphs.
#ifndef AK_DF2_HOST_ONLY
#include "common.cuh"
#endif
#include "ggml.h"
#include "ggml-impl.h"

#include <cstdint>
#include <cstring>
#include <vector>

#ifndef AK_DF2_HOST_ONLY
// AK-ASM-H14 / AK-ASM-H15 decode-path fusions (autokernel-loop.md).
//
// H14: RMS_NORM -> MUL(weight) -> ROPE [-> VIEW -> SET_ROWS(F32|F16|Q8_0)]
//      q/k head norm + rope (+ KV-cache write, + q8_0 quantize) in one launch.
//      Kill switch: GGML_CUDA_AK_H14=0.
// H15: CONCAT(conv_state, qkv^T) -> (VIEW, VIEW, CPY) x K -> SSM_CONV -> SILU
//      -> VIEW -> L2_NORM(q) -> VIEW -> L2_NORM(k)
//      gated-DeltaNet conv1d state update + conv + silu + q/k l2 norm in one launch.
//      Default OFF since C19; GGML_CUDA_AK_H15=1 opts in.
// GGML_CUDA_AK_FUSE_LOG=1 prints one line the first time each fusion fires.
//
// Both return the number of graph nodes to skip (0 = pattern not taken, run unfused).
int ggml_cuda_ak_h14_try(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);
int ggml_cuda_ak_h15_try(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);

// DFLASH2-DRAFT-FLOOR-FUSE: build_dflash2_conv fast path (K >= 2)
//      CONT(coeffs_side) -> RESHAPE -> REPEAT -> ADD(base_side) -> PAD_EXT(blocks)
//      -> MUL(w_tap0, values0) -> (MUL(w_tap_k, values_k) -> ADD(result, term_k)) x (K-1)
//      grouped causal conv in one launch, bit-identical tap order (no FMA contraction).
//      Default OFF; GGML_CUDA_AK_DF2_CONV_FUSE=1 opts in. Starts at the CONT node.
//      The fused kernel reads coef/blocks while writing dst, so the allocator must not hand dst the memory of
//      the (otherwise dead after PAD / CONT) inputs: ggml_cuda_ak_df2_graph_optimize() adds alloc deps for that.
//
// DFLASH2 selector lattice (GGML_CUDA_AK_DF2_SELECTOR_FUSE=1, default OFF): the build_post_sampling loop
//      FILL(packed) -> per position p = 1..P:
//        CONT(ids_p), CONT(unary_p), GET_ROWS(next, ids_p), CONT(hidden_p), GET_ROWS(prev, anchor | ids_{p-1}),
//        REPEAT + MUL (conditioned), MUL_MAT (scores) [-> REPEAT_4D at p = 1], REPEAT + ADD (unary), CPY (cast ids),
//        CONCAT(dim 0), PAD, RESHAPE, CONCAT(packed, row, dim 1)
//      in one launch (TOP_K, the unary GET_ROWS and the selector_hidden matmul stay unfused). Starts at the FILL.
int ggml_cuda_ak_df2_conv_try(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);
int ggml_cuda_ak_df2_sel_try (ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);
bool ggml_cuda_ak_df2_conv_enabled();
bool ggml_cuda_ak_df2_sel_enabled();
// called from ggml_backend_cuda_graph_optimize: keep the fused kernels' external inputs alive until their dst
void ggml_cuda_ak_df2_graph_optimize(ggml_cgraph * cgraph, void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
                                     void * user_data);
#endif // AK_DF2_HOST_ONLY

// ---------------------------------------------------------------------------------------------
// host-visible matchers (shared by the HIP dispatch and tests/test-df2-fuse-match.cpp)
// ---------------------------------------------------------------------------------------------

#define AK_DF2_MAX_K   16
#define AK_DF2_SEL_MAX_P 16

static inline bool ak_df2_is_view_op(const ggml_tensor * t) {
    return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE ||
           t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_NONE;
}

static inline ggml_tensor * ak_df2_root(const ggml_tensor * t) {
    return const_cast<ggml_tensor *>(t->view_src ? t->view_src : t);
}

// every node in [i, end) that is internal must be consumed only inside [i, end] and must not be a graph output
static inline const char * ak_df2_check_internal_uses(const ggml_cgraph * cgraph, int i, int end,
                                                      const std::vector<const ggml_tensor *> & internal,
                                                      bool all_nodes_internal) {
    auto is_internal = [&](const ggml_tensor * t) {
        for (; t; t = t->view_src) {
            for (const ggml_tensor * x : internal) {
                if (x == t) {
                    return true;
                }
            }
            if (!ak_df2_is_view_op(t)) {
                return false;
            }
        }
        return false;
    };
    for (int j = i; j <= end; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (!ak_df2_is_view_op(n) && (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return "node without COMPUTE flag in range";
        }
        if (j == end) {
            break;
        }
        bool in_set = false;
        for (const ggml_tensor * x : internal) {
            in_set = in_set || x == n;
        }
        if (all_nodes_internal && !in_set) {
            return "foreign node inside the fused range";
        }
        if (!in_set && !is_internal(n)) {
            continue; // view of an external tensor: no-op, safe to skip
        }
        if (n->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return "intermediate is a graph output";
        }
        int uses = 0;
        for (int k = i; k <= end; ++k) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (cgraph->nodes[k]->src[s] == n) {
                    uses++;
                }
            }
        }
        if (uses != ggml_node_get_use_count(cgraph, j)) {
            return "intermediate consumed outside the fused range";
        }
    }
    return nullptr;
}

struct ak_df2_conv_match {
    const ggml_tensor * coef   = nullptr; // coeffs_side view [n_groups, K, n_tokens]
    const ggml_tensor * base   = nullptr; // base_side view   [group_size, n_groups, K, 1]
    const ggml_tensor * blocks = nullptr; // [hidden, block_size, n_blocks]
    ggml_tensor       * dst    = nullptr;
    int64_t hidden = 0, n_tokens = 0, group_size = 0, block_size = 0, n_blocks = 0;
    int K = 0;
    int end = -1;
    const char * why = nullptr;
};

// structural match of the build_dflash2_conv fast path starting at the CONT node i (no data pointers needed)
static inline bool ak_df2_conv_match_at(const ggml_cgraph * cgraph, int i, ak_df2_conv_match & m) {
    auto fail = [&](const char * why) { m.why = why; return false; };

    ggml_tensor * c_cont = cgraph->nodes[i];
    if (c_cont->op != GGML_OP_CONT || c_cont->type != GGML_TYPE_F32) {
        return fail("node is not an F32 CONT");
    }
    const ggml_tensor * coef = c_cont->src[0];
    if (!coef || coef->type != GGML_TYPE_F32 || coef->ne[3] != 1) {
        return fail("CONT src is not a 3d F32 tensor");
    }
    const int64_t n_groups = coef->ne[0];
    const int     K        = (int) coef->ne[1];
    const int64_t n_tokens = coef->ne[2];
    if (K < 2 || K > AK_DF2_MAX_K || !ggml_are_same_shape(coef, c_cont)) {
        return fail("K out of range / CONT shape");
    }

    // collect the compute nodes after the CONT, skipping view-like nodes
    const int n_compute = 4 + 2*(K - 1); // REPEAT, ADD, PAD, MUL0, (MUL, ADD) x (K-1)
    ggml_tensor * cn[4 + 2*(AK_DF2_MAX_K - 1)];
    int nc = 0;
    int end = -1;
    for (int j = i + 1; j < cgraph->n_nodes && j <= i + 8*n_compute + 16; ++j) {
        ggml_tensor * n = cgraph->nodes[j];
        if (ak_df2_is_view_op(n)) {
            continue;
        }
        cn[nc++] = n;
        if (nc == n_compute) {
            end = j;
            break;
        }
    }
    if (end < 0) {
        return fail("not enough compute nodes after CONT");
    }

    ggml_tensor * rep  = cn[0];
    ggml_tensor * wadd = cn[1];
    ggml_tensor * pad  = cn[2];

    const ggml_tensor * c4 = rep->src[0];
    if (rep->op != GGML_OP_REPEAT || rep->type != GGML_TYPE_F32 || !c4 || c4->op != GGML_OP_RESHAPE ||
        c4->src[0] != c_cont || c4->view_src != c_cont || c4->ne[0] != 1 || c4->ne[1] != n_groups ||
        c4->ne[2] != K || c4->ne[3] != n_tokens || rep->ne[1] != n_groups || rep->ne[2] != K || rep->ne[3] != n_tokens) {
        return fail("compute node #1 is not REPEAT(RESHAPE(CONT))");
    }
    const int64_t group_size = rep->ne[0];
    const int64_t hidden     = group_size * n_groups;

    const ggml_tensor * base = wadd->src[1];
    if (wadd->op != GGML_OP_ADD || wadd->type != GGML_TYPE_F32 || wadd->src[0] != rep || !base ||
        base->type != GGML_TYPE_F32 || base->ne[0] != group_size || base->ne[1] != n_groups || base->ne[2] != K ||
        base->ne[3] != 1 || !ggml_are_same_shape(wadd, rep) || !ggml_is_contiguous(wadd)) {
        return fail("compute node #2 is not ADD(REPEAT, base_side)");
    }

    const ggml_tensor * blocks = pad->src[0];
    if (pad->op != GGML_OP_PAD || pad->type != GGML_TYPE_F32 || !blocks || blocks->type != GGML_TYPE_F32 ||
        blocks->ne[0] != hidden || blocks->ne[3] != 1 || blocks->ne[1]*blocks->ne[2] != n_tokens || !ggml_is_contiguous(pad)) {
        return fail("compute node #3 is not PAD(blocks) (foreign node between ADD and PAD?)");
    }
    {
        const int32_t * pp = (const int32_t *) pad->op_params;
        const int32_t want[9] = { 0, 0, K - 1, 0, 0, 0, 0, 0, 0 };
        for (int k = 0; k < 9; ++k) {
            if (pp[k] != want[k]) {
                return fail("PAD op_params != {0,0,K-1,0,...}");
            }
        }
    }
    const int64_t block_size = blocks->ne[1];
    const int64_t n_blocks   = blocks->ne[2];

    ggml_tensor * result = nullptr;
    for (int tap = 0; tap < K; ++tap) {
        ggml_tensor * term = cn[tap == 0 ? 3 : 2 + 2*tap];
        if (term->op != GGML_OP_MUL || term->type != GGML_TYPE_F32 || !ggml_is_contiguous(term)) {
            return fail("tap term is not a contiguous F32 MUL");
        }
        const ggml_tensor * wt = term->src[0];
        const ggml_tensor * vl = term->src[1];
        if (!wt || wt->op != GGML_OP_VIEW || wt->src[0] != wadd || wt->view_src != wadd ||
            wt->ne[0] != hidden || wt->ne[1] != block_size || wt->ne[2] != n_blocks || wt->ne[3] != 1 ||
            wt->nb[0] != sizeof(float) || wt->nb[1] != wadd->nb[3] || wt->nb[2] != wadd->nb[3]*block_size ||
            wt->view_offs != (size_t) tap*wadd->nb[2]) {
            return fail("tap weight view mismatch");
        }
        if (!vl || vl->op != GGML_OP_VIEW || vl->src[0] != pad || vl->view_src != pad ||
            !ggml_are_same_shape(vl, wt) || vl->nb[0] != sizeof(float) || vl->nb[1] != pad->nb[1] ||
            vl->nb[2] != pad->nb[2] || vl->view_offs != (size_t) (K - 1 - tap)*pad->nb[1] ||
            !ggml_are_same_shape(term, wt)) {
            return fail("tap values view mismatch");
        }
        if (tap == 0) {
            result = term;
        } else {
            ggml_tensor * add = cn[3 + 2*tap];
            if (add->op != GGML_OP_ADD || add->type != GGML_TYPE_F32 || add->src[0] != result || add->src[1] != term ||
                !ggml_are_same_shape(add, term) || !ggml_is_contiguous(add)) {
                return fail("tap accumulate ADD mismatch");
            }
            result = add;
        }
    }
    if (result != cgraph->nodes[end]) {
        return fail("dst is not the last collected node");
    }

    std::vector<const ggml_tensor *> internal;
    internal.push_back(c_cont);
    for (int k = 0; k < nc - 1; ++k) {
        internal.push_back(cn[k]);
    }
    if (const char * why = ak_df2_check_internal_uses(cgraph, i, end, internal, false)) {
        return fail(why);
    }

    m.coef = coef; m.base = base; m.blocks = blocks; m.dst = result;
    m.hidden = hidden; m.n_tokens = n_tokens; m.group_size = group_size;
    m.block_size = block_size; m.n_blocks = n_blocks; m.K = K; m.end = end; m.why = nullptr;
    return true;
}

struct ak_df2_sel_match {
    // per position p = 1..P (index p): external strided views the fused kernel reads
    const ggml_tensor * ids_v[AK_DF2_SEL_MAX_P + 1] = {};  // I32 [K, NB] view of candidates
    const ggml_tensor * un_v [AK_DF2_SEL_MAX_P + 1] = {};  // F32 [K, NB] view of unary
    const ggml_tensor * hid_v[AK_DF2_SEL_MAX_P + 1] = {};  // F32 [R, NB] view of hidden
    const ggml_tensor * anchor = nullptr;                  // I32 [NB]
    const ggml_tensor * next   = nullptr;                  // successor table [R, n_vocab]
    const ggml_tensor * prev   = nullptr;                  // predecessor table [R, n_vocab]
    ggml_tensor       * dst    = nullptr;                  // F32 [E, P + 1, NB]
    int P = 0, K = 0, R = 0;
    int64_t NB = 0, E = 0;
    int end = -1;
    const char * why = nullptr;
};

static inline bool ak_df2_sel_table_ok(const ggml_tensor * t, int64_t R) {
    return t && (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_Q8_0) &&
           t->ne[0] == R && t->ne[2] == 1 && t->ne[3] == 1 && t->nb[0] == ggml_type_size(t->type) &&
           (t->type != GGML_TYPE_Q8_0 || R % 32 == 0);
}

// structural match of the build_post_sampling selector lattice starting at the FILL node i
static inline bool ak_df2_sel_match_at(const ggml_cgraph * cgraph, int i, ak_df2_sel_match & m) {
    auto fail = [&](const char * why) { m.why = why; return false; };
    auto is = [](const ggml_tensor * t, ggml_op op, ggml_type type) { return t && t->op == op && t->type == type; };
    auto ne4 = [](const ggml_tensor * t, int64_t a, int64_t b, int64_t c, int64_t d) {
        return t->ne[0] == a && t->ne[1] == b && t->ne[2] == c && t->ne[3] == d;
    };

    ggml_tensor * fill = cgraph->nodes[i];
    if (!is(fill, GGML_OP_FILL, GGML_TYPE_F32) || fill->ne[1] != 1 || fill->ne[3] != 1 ||
        ggml_get_op_params_f32(fill, 0) != 0.0f || !ggml_is_contiguous(fill)) {
        return fail("node is not a zero F32 FILL [E, 1, NB]");
    }
    const int64_t E  = fill->ne[0];
    const int64_t NB = fill->ne[2];

    // the packed CONCAT(dim 1) chain
    ggml_tensor * chain[AK_DF2_SEL_MAX_P + 1] = { fill };
    int chain_idx[AK_DF2_SEL_MAX_P + 1] = { i };
    int P = 0;
    while (P < AK_DF2_SEL_MAX_P) {
        int found = -1;
        for (int j = chain_idx[P] + 1; j < cgraph->n_nodes && j <= chain_idx[P] + 256; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (n->op == GGML_OP_CONCAT && n->src[0] == chain[P]) {
                found = j;
                break;
            }
        }
        if (found < 0) {
            break;
        }
        ++P;
        chain[P] = cgraph->nodes[found];
        chain_idx[P] = found;
    }
    if (P < 1) {
        return fail("no CONCAT(packed, row) after FILL");
    }

    std::vector<const ggml_tensor *> S;
    S.push_back(fill);
    int K = 0, R = 0;
    const ggml_tensor * next = nullptr;
    const ggml_tensor * prev = nullptr;
    const ggml_tensor * ids_prev = nullptr;
    for (int p = 1; p <= P; ++p) {
        const ggml_tensor * c = chain[p];
        if (c->type != GGML_TYPE_F32 || ggml_get_op_params_i32(c, 0) != 1 || !ne4(c, E, p + 1, NB, 1) ||
            !ggml_is_contiguous(c)) {
            return fail("packed CONCAT shape/dim");
        }
        const ggml_tensor * r3 = c->src[1];
        if (!is(r3, GGML_OP_RESHAPE, GGML_TYPE_F32) || !ne4(r3, E, 1, NB, 1)) {
            return fail("row RESHAPE");
        }
        const ggml_tensor * pad = r3->src[0];
        if (!is(pad, GGML_OP_PAD, GGML_TYPE_F32) || !ne4(pad, E, NB, 1, 1)) {
            return fail("row PAD");
        }
        const ggml_tensor * rc = pad->src[0];
        if (!is(rc, GGML_OP_CONCAT, GGML_TYPE_F32) || ggml_get_op_params_i32(rc, 0) != 0 || rc->ne[1] != NB ||
            rc->ne[2] != 1 || rc->ne[3] != 1) {
            return fail("row CONCAT(dim 0)");
        }
        {
            const int32_t * pp = (const int32_t *) pad->op_params;
            const int32_t want[9] = { 0, (int32_t) (E - rc->ne[0]), 0, 0, 0, 0, 0, 0, 0 };
            if (memcmp(pp, want, sizeof(want)) != 0) {
                return fail("row PAD op_params");
            }
        }
        const ggml_tensor * cast = rc->src[0];
        if (!is(cast, GGML_OP_CPY, GGML_TYPE_F32) || cast->src[1] != cast) {
            return fail("ids cast");
        }
        const ggml_tensor * ids = cast->src[0];
        if (!is(ids, GGML_OP_CONT, GGML_TYPE_I32) || ids->ne[2] != 1 || ids->ne[3] != 1 || ids->ne[1] != NB) {
            return fail("ids CONT");
        }
        if (p == 1) {
            K = (int) ids->ne[0];
            if (K < 1 || rc->ne[0] != K + (int64_t) K*K || rc->ne[0] > E) {
                return fail("K / row length");
            }
        } else if (ids->ne[0] != K) {
            return fail("K mismatch across positions");
        }
        if (!ggml_are_same_shape(cast, ids)) {
            return fail("cast shape");
        }
        const ggml_tensor * idv = ids->src[0];
        if (!idv || idv->type != GGML_TYPE_I32 || !ggml_are_same_shape(idv, ids) || idv->nb[0] != sizeof(int32_t)) {
            return fail("ids view");
        }
        const ggml_tensor * s2 = rc->src[1];
        if (!is(s2, GGML_OP_RESHAPE, GGML_TYPE_F32) || !ne4(s2, (int64_t) K*K, NB, 1, 1)) {
            return fail("scores RESHAPE");
        }
        const ggml_tensor * add = s2->src[0];
        if (!is(add, GGML_OP_ADD, GGML_TYPE_F32) || !ne4(add, K, K, NB, 1) || !ggml_is_contiguous(add)) {
            return fail("scores ADD");
        }
        const ggml_tensor * ru = add->src[1];
        if (!is(ru, GGML_OP_REPEAT, GGML_TYPE_F32) || !ne4(ru, K, K, NB, 1)) {
            return fail("unary REPEAT");
        }
        const ggml_tensor * u3 = ru->src[0];
        if (!is(u3, GGML_OP_RESHAPE, GGML_TYPE_F32) || !ne4(u3, K, 1, NB, 1)) {
            return fail("unary RESHAPE");
        }
        const ggml_tensor * un = u3->src[0];
        if (!is(un, GGML_OP_CONT, GGML_TYPE_F32) || !ne4(un, K, NB, 1, 1)) {
            return fail("unary CONT");
        }
        const ggml_tensor * unv = un->src[0];
        if (!unv || unv->type != GGML_TYPE_F32 || !ggml_are_same_shape(unv, un) || unv->nb[0] != sizeof(float)) {
            return fail("unary view");
        }
        const int Kp = p == 1 ? 1 : K;
        const ggml_tensor * sc = add->src[0];
        const ggml_tensor * mm = sc;
        if (p == 1) {
            if (!is(sc, GGML_OP_REPEAT, GGML_TYPE_F32) || !ne4(sc, K, K, NB, 1)) {
                return fail("p=1 scores REPEAT_4D");
            }
            mm = sc->src[0];
        }
        if (!is(mm, GGML_OP_MUL_MAT, GGML_TYPE_F32) || !ne4(mm, K, Kp, NB, 1)) {
            return fail("scores MUL_MAT");
        }
        const ggml_tensor * s3 = mm->src[0];
        const ggml_tensor * cond = mm->src[1];
        if (!is(s3, GGML_OP_RESHAPE, GGML_TYPE_F32) || s3->ne[1] != K || s3->ne[2] != NB || s3->ne[3] != 1) {
            return fail("successor RESHAPE");
        }
        if (p == 1) {
            R = (int) s3->ne[0];
        } else if (s3->ne[0] != R) {
            return fail("rank mismatch");
        }
        const ggml_tensor * sg = s3->src[0];
        if (!is(sg, GGML_OP_GET_ROWS, GGML_TYPE_F32) || !ne4(sg, R, (int64_t) K*NB, 1, 1)) {
            return fail("successor GET_ROWS");
        }
        const ggml_tensor * sidx = sg->src[1];
        if (!is(sidx, GGML_OP_RESHAPE, GGML_TYPE_I32) || sidx->src[0] != ids || !ne4(sidx, (int64_t) K*NB, 1, 1, 1)) {
            return fail("successor ids RESHAPE");
        }
        if (p == 1) {
            next = sg->src[0];
        } else if (sg->src[0] != next) {
            return fail("successor table differs");
        }
        if (!is(cond, GGML_OP_MUL, GGML_TYPE_F32) || !ne4(cond, R, Kp, NB, 1)) {
            return fail("conditioned MUL");
        }
        const ggml_tensor * pr3 = cond->src[0];
        const ggml_tensor * rh  = cond->src[1];
        if (!is(pr3, GGML_OP_RESHAPE, GGML_TYPE_F32) || !ne4(pr3, R, Kp, NB, 1)) {
            return fail("predecessor RESHAPE");
        }
        const ggml_tensor * pg = pr3->src[0];
        if (!is(pg, GGML_OP_GET_ROWS, GGML_TYPE_F32) || !ne4(pg, R, (int64_t) Kp*NB, 1, 1)) {
            return fail("predecessor GET_ROWS");
        }
        if (p == 1) {
            prev = pg->src[0];
            m.anchor = pg->src[1];
            if (!m.anchor || m.anchor->type != GGML_TYPE_I32 || !ne4(m.anchor, NB, 1, 1, 1) ||
                m.anchor->nb[0] != sizeof(int32_t)) {
                return fail("anchor ids");
            }
        } else {
            if (pg->src[0] != prev) {
                return fail("predecessor table differs");
            }
            const ggml_tensor * pidx = pg->src[1];
            if (!is(pidx, GGML_OP_RESHAPE, GGML_TYPE_I32) || pidx->src[0] != ids_prev ||
                !ne4(pidx, (int64_t) K*NB, 1, 1, 1)) {
                return fail("predecessor ids are not the previous position's ids");
            }
            S.push_back(pidx);
        }
        if (!is(rh, GGML_OP_REPEAT, GGML_TYPE_F32) || !ne4(rh, R, Kp, NB, 1)) {
            return fail("hidden REPEAT");
        }
        const ggml_tensor * h3 = rh->src[0];
        if (!is(h3, GGML_OP_RESHAPE, GGML_TYPE_F32) || !ne4(h3, R, 1, NB, 1)) {
            return fail("hidden RESHAPE");
        }
        const ggml_tensor * hp = h3->src[0];
        if (!is(hp, GGML_OP_CONT, GGML_TYPE_F32) || !ne4(hp, R, NB, 1, 1)) {
            return fail("hidden CONT");
        }
        const ggml_tensor * hv = hp->src[0];
        if (!hv || hv->type != GGML_TYPE_F32 || !ggml_are_same_shape(hv, hp) || hv->nb[0] != sizeof(float)) {
            return fail("hidden view");
        }
        if (p > 1 && (idv->nb[1] != m.ids_v[1]->nb[1] || unv->nb[1] != m.un_v[1]->nb[1] ||
                      hv->nb[1] != m.hid_v[1]->nb[1])) {
            return fail("per-position view strides differ");
        }
        m.ids_v[p] = idv; m.un_v[p] = unv; m.hid_v[p] = hv;
        for (const ggml_tensor * t : { c, r3, pad, rc, cast, ids, idv, s2, add, ru, u3, un, unv, sc, mm, s3, sg, sidx,
                                       cond, pr3, pg, rh, h3, hp, hv }) {
            S.push_back(t);
        }
        ids_prev = ids;
    }
    if (!ak_df2_sel_table_ok(next, R) || !ak_df2_sel_table_ok(prev, R)) {
        return fail("selector tables (type F32/F16/Q8_0, ne0 = rank)");
    }
    if (K > AK_DF2_MAX_K || R > 1024) {
        return fail("K > 16 or rank > 1024");
    }

    // every node between FILL and the last CONCAT must belong to the lattice (pin external inputs first)
    const int end = chain_idx[P];
    if (const char * why = ak_df2_check_internal_uses(cgraph, i, end, S, true)) {
        return fail(why);
    }

    m.next = next; m.prev = prev; m.dst = chain[P];
    m.P = P; m.K = K; m.R = R; m.NB = NB; m.E = E; m.end = end; m.why = nullptr;
    return true;
}

// keep the fused kernels' external inputs allocated until their dst has been computed. Without these deps gallocr
// hands the dead hidden (last use: PAD) / dynamic (last use: CONT) buffers to the tap MUL/ADD outputs, i.e. to dst,
// and the runtime aliasing guard rejects every conv launch (the C2B NO_FIRE); same for the lattice inputs.
static inline void ak_df2_plan_alloc_deps(const ggml_cgraph * cgraph, bool conv, bool sel,
                                          void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *), void * user_data) {
    if ((!conv && !sel) || add_alloc_dep == nullptr) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (conv && n->op == GGML_OP_CONT) {
            ak_df2_conv_match m;
            if (ak_df2_conv_match_at(cgraph, i, m)) {
                add_alloc_dep(user_data, ak_df2_root(m.coef),   m.dst);
                add_alloc_dep(user_data, ak_df2_root(m.blocks), m.dst);
                add_alloc_dep(user_data, ak_df2_root(m.base),   m.dst);
                i = m.end;
            }
        } else if (sel && n->op == GGML_OP_FILL) {
            ak_df2_sel_match m;
            if (ak_df2_sel_match_at(cgraph, i, m)) {
                for (int p = 1; p <= m.P; ++p) {
                    add_alloc_dep(user_data, ak_df2_root(m.ids_v[p]), m.dst);
                    add_alloc_dep(user_data, ak_df2_root(m.un_v[p]),  m.dst);
                    add_alloc_dep(user_data, ak_df2_root(m.hid_v[p]), m.dst);
                }
                add_alloc_dep(user_data, ak_df2_root(m.anchor), m.dst);
                add_alloc_dep(user_data, ak_df2_root(m.next),   m.dst);
                add_alloc_dep(user_data, ak_df2_root(m.prev),   m.dst);
                i = m.end;
            }
        }
    }
}
