#pragma once

// WAVE 33X (GGML_HIP_QSA_IDXFUSE_W33X, default 0): qwen4exp QSA indexer, everything after the score GEMM.
// src/models/qwen4exp.cpp build_qsa_top_k; WAVE 28D (qsa-score-fuse.cuh) only covers n_tps <= 8 and includes the GEMM.
//
//   =1 REDUCE  RELU -> PERMUTE -> CONT -> SUM_ROWS [-> RESHAPE -> ADD(bias)]                        x[B,4,T,S] -> [B,T,S]
//   =2 EXPAND  REDUCE -> PERMUTE -> CONT -> GET_ROWS(cells) -> PERMUTE -> CONT -> RESHAPE(mask) -> ADD         -> [L,T,S]
//              (falls back to REDUCE, e.g. in the first QSA layer, where the mask cast sits inside the chain)
//
// Same operations in the same order as the unfused kernels (op_relu, sum_rows_f32_short_vec4, op_add), so bit-exact.
//
// Memory: ggml-alloc laid the buffers out for the unfused graph, so the output may overlap x (dead after RELU there).
//   direct  output does not overlap x/bias/cells: one launch
//   staged  block scores go through the buffer of an elided chain node first, then copy / expand: two launches
// The chain is consecutive, so every tensor that outlives it is disjoint from every chain buffer; only the chain's own
// inputs need address checks. No pool memory and no host reads: safe under graph capture.
//
// Host-only C++ apart from the per-item bodies, which the kernels and the host parity test share.

#include "ggml.h"
#include "../ggml-impl.h"

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>

// WAVE 37D (GGML_HIP_QSA_FUSE_W37D, bitmask, default 7, 0 disables): fuse the two QSA layers 28D / 33X leave behind
//   1  28D: out may overlap bias, or cell_blk (then read from a pool copy)  -- last QSA layer
//   2  28D (T <= 8): the F16 -> F32 mask CPY inside the chain               -- first QSA layer
//   4  33X (T > 8, staged): the same CPY                                    -- first QSA layer
static inline int ggml_qsa_w37d() {
    static const int v = [] {
        const char * e = getenv("GGML_HIP_QSA_FUSE_W37D");
        return e ? atoi(e) : 7;
    }();
    return v;
}

#if defined(__CUDACC__) || defined(__HIP__)
#define QSA_IDXFUSE_FN static __host__ __device__ __forceinline__
#else
#define QSA_IDXFUSE_FN static inline
#endif

// 4 adjacent floats, dword aligned: head rows are B floats apart and B need not be a multiple of 4
typedef float qsa_idxfuse_f4 __attribute__((vector_size(16), aligned(4), may_alias));

QSA_IDXFUSE_FN float qsa_idxfuse_sum(const float h0, const float h1, const float h2, const float h3) {
    return (fmaxf(h0, 0.0f) + fmaxf(h1, 0.0f)) + (fmaxf(h2, 0.0f) + fmaxf(h3, 0.0f));
}

// score of block b in flat row u = s*T + t
QSA_IDXFUSE_FN float qsa_idxfuse_score(const float * x, const float * bias, const int64_t B, const int64_t u, const int64_t b) {
    const float * p = x + 4*B*u + b;
    const float   v = qsa_idxfuse_sum(p[0], p[B], p[2*B], p[3*B]);
    return bias ? v + bias[B*u + b] : v;
}

struct qsa_idxfuse_in4 {
    qsa_idxfuse_f4 h0, h1, h2, h3, bias;
};

QSA_IDXFUSE_FN qsa_idxfuse_in4 qsa_idxfuse_load4(const float * x, const float * bias, const int64_t B, const int64_t u, const int64_t b) {
    const float *   p = x + 4*B*u + b;
    qsa_idxfuse_in4 v;
    v.h0 = *(const qsa_idxfuse_f4 *) p;
    v.h1 = *(const qsa_idxfuse_f4 *) (p + B);
    v.h2 = *(const qsa_idxfuse_f4 *) (p + 2*B);
    v.h3 = *(const qsa_idxfuse_f4 *) (p + 3*B);
    if (bias) {
        v.bias = *(const qsa_idxfuse_f4 *) (bias + B*u + b);
    }
    return v;
}

QSA_IDXFUSE_FN qsa_idxfuse_f4 qsa_idxfuse_eval4(const qsa_idxfuse_in4 & v, const bool has_bias) {
    qsa_idxfuse_f4 r = {
        qsa_idxfuse_sum(v.h0[0], v.h1[0], v.h2[0], v.h3[0]), qsa_idxfuse_sum(v.h0[1], v.h1[1], v.h2[1], v.h3[1]),
        qsa_idxfuse_sum(v.h0[2], v.h1[2], v.h2[2], v.h3[2]), qsa_idxfuse_sum(v.h0[3], v.h1[3], v.h2[3], v.h3[3]),
    };
    return has_bias ? r + v.bias : r;
}

// REDUCE work item: blocks [b, b+4) and [b+256, b+260) of row u. 64 lanes (b = 4*lane) cover 512 adjacent blocks.
QSA_IDXFUSE_FN void qsa_idxfuse_reduce_item(const float * __restrict__ x, const float * __restrict__ bias,
                                            float * __restrict__ dst, const int64_t B, const int64_t u, const int64_t b) {
    if (b + 260 <= B) {
        const qsa_idxfuse_in4 v0 = qsa_idxfuse_load4(x, bias, B, u, b);
        const qsa_idxfuse_in4 v1 = qsa_idxfuse_load4(x, bias, B, u, b + 256);
        *(qsa_idxfuse_f4 *) (dst + B*u + b)       = qsa_idxfuse_eval4(v0, bias != nullptr);
        *(qsa_idxfuse_f4 *) (dst + B*u + b + 256) = qsa_idxfuse_eval4(v1, bias != nullptr);
        return;
    }
    for (int64_t c = b; c < B && c <= b + 256; c += 256) {
        for (int64_t k = c; k < c + 4 && k < B; ++k) {
            dst[B*u + k] = qsa_idxfuse_score(x, bias, B, u, k);
        }
    }
}

// EXPAND work item: cell c of stream s, queries [t0, t0+4). from_x: score from x/bias, else x holds block scores [B,T,S].
// mask may be the same buffer as dst: each element is only read by the item that writes it.
template <bool from_x>
QSA_IDXFUSE_FN void qsa_idxfuse_expand_item(const float * x, const float * bias, const int32_t * cells, const float * mask,
                                            float * dst, const int64_t B, const int64_t L, const int64_t T,
                                            const int64_t s, const int64_t t0, const int64_t c) {
    const int64_t b = cells[s*L + c];
    const auto eval = [&](const int64_t u) {
        return (from_x ? qsa_idxfuse_score(x, nullptr, B, u, b) + bias[B*u + b] : x[B*u + b]) + mask[L*u + c];
    };
    const int64_t u = s*T + t0;
    if (t0 + 4 <= T) {
        const float v0 = eval(u), v1 = eval(u + 1), v2 = eval(u + 2), v3 = eval(u + 3);
        dst[L*(u + 0) + c] = v0;
        dst[L*(u + 1) + c] = v1;
        dst[L*(u + 2) + c] = v2;
        dst[L*(u + 3) + c] = v3;
        return;
    }
    for (int64_t t = t0; t < T; ++t) {
        dst[L*(s*T + t) + c] = eval(s*T + t);
    }
}

struct ggml_qsa_idxfuse_plan {
    int                 n_nodes = 0;        // nodes covered, starting at the RELU; 0 = no match
    bool                expand  = false;
    const ggml_tensor * x       = nullptr;  // [B,4,T,S]
    const ggml_tensor * bias    = nullptr;  // [B,T,S], optional in REDUCE
    const ggml_tensor * cells   = nullptr;  // I32 [L,S]
    const ggml_tensor * mask    = nullptr;  // [L,T,S]
    const ggml_tensor * dst     = nullptr;
    const ggml_tensor * cast    = nullptr;  // WAVE 37D: mask CPY inside the chain, run between the two launches
    float *             scratch = nullptr;  // staged route: [B,T,S] inside an elided node's buffer; nullptr = direct
    int64_t B = 0, T = 0, S = 0, L = 0;
    // WAVE 34C: expand + TOP_K. scratch is always set, dst (the expanded scores) is not computed
    const ggml_tensor * topk    = nullptr;  // I32 [k,T,S]
    uint32_t *          quads   = nullptr;  // [L/4,T,S] inside the buffer of dst
};

namespace ggml_qsa_idxfuse_detail {

inline bool overlap(const void * a, size_t na, const ggml_tensor * b) {
    const uintptr_t a0 = (uintptr_t) a, b0 = (uintptr_t) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + na;
}

inline bool f32(const ggml_tensor * t, int64_t n0, int64_t n1, int64_t n2, int64_t n3) {
    return t && t->type == GGML_TYPE_F32 && t->data && ggml_is_contiguous(t) &&
        t->ne[0] == n0 && t->ne[1] == n1 && t->ne[2] == n2 && t->ne[3] == n3;
}

// p = permute(a, 1, 0, 2, 3), c = cont(p)
inline bool transposed(const ggml_tensor * p, const ggml_tensor * c, const ggml_tensor * a) {
    return p->src[0] == a && c->src[0] == p && p->type == GGML_TYPE_F32 &&
        p->ne[0] == a->ne[1] && p->ne[1] == a->ne[0] && p->ne[2] == a->ne[2] && p->ne[3] == a->ne[3] &&
        p->nb[0] == a->nb[1] && p->nb[1] == a->nb[0] && p->nb[2] == a->nb[2] && p->nb[3] == a->nb[3] &&
        f32(c, p->ne[0], p->ne[1], p->ne[2], p->ne[3]);
}

// t neither is nor views a chain node
inline bool external(const ggml_tensor * t, ggml_tensor * const * n, int count) {
    for (; t; t = t->view_src) {
        for (int j = 0; j < count; ++j) {
            if (t == n[j]) {
                return false;
            }
        }
    }
    return true;
}

// Chooses direct or staged. False if neither is safe.
inline bool route(ggml_qsa_idxfuse_plan & p, ggml_tensor * const * n) {
    const void * d  = p.dst->data;
    const size_t nd = ggml_nbytes(p.dst);
    if (p.expand) {
        // the last launch reads cells and mask while it writes dst
        if (overlap(d, nd, p.cells) || (overlap(d, nd, p.mask) && d != p.mask->data)) {
            return false;
        }
    }
    const ggml_tensor * cast_src = p.cast ? p.cast->src[0] : nullptr;
    if (p.cast) {
        const void * c  = p.cast->data;
        const size_t nc = ggml_nbytes(p.cast);
        if (overlap(c, nc, p.bias) || overlap(c, nc, p.cells) || overlap(c, nc, cast_src) || overlap(c, nc, p.dst)) {
            return false;
        }
    } else if (!overlap(d, nd, p.x) && !(p.bias && overlap(d, nd, p.bias))) {
        return true; // with a cast never direct: the CPY may overwrite x
    }
    const size_t ns = sizeof(float)*p.B*p.T*p.S;
    for (int j = 0; j < p.n_nodes - 1; ++j) {
        if (n[j] == p.cast || n[j]->view_src || ggml_nbytes(n[j]) < ns) {
            continue;
        }
        // the first or the last [B,T,S] of the buffer
        for (const size_t off : { (size_t) 0, ggml_nbytes(n[j]) - ns }) {
            char * c = (char *) n[j]->data + off;
            if (overlap(c, ns, p.x) || (p.bias && overlap(c, ns, p.bias)) || overlap(c, ns, p.dst) ||
                (p.expand && (overlap(c, ns, p.cells) || overlap(c, ns, p.mask))) ||
                (cast_src && overlap(c, ns, cast_src))) {
                continue;
            }
            p.scratch = (float *) c;
            return true;
        }
    }
    return false;
}

// WAVE 37D: c is the ggml_cast() of an external F16 tensor and m views it
inline bool mask_cast(const ggml_tensor * c, const ggml_tensor * m, ggml_tensor * const * n, int count) {
    const ggml_tensor * a = c->src[0];
    return c->op == GGML_OP_CPY && c->src[1] == c && c->type == GGML_TYPE_F32 && c->data && !c->view_src &&
        (c->flags & GGML_TENSOR_FLAG_COMPUTE) && ggml_is_contiguous(c) &&
        a->type == GGML_TYPE_F16 && a->data && ggml_is_contiguous(a) && ggml_are_same_shape(a, c) &&
        m->view_src == c && external(a, n, count);
}

} // namespace ggml_qsa_idxfuse_detail

// mode: 1 = REDUCE only, 2 = EXPAND where possible
static inline ggml_qsa_idxfuse_plan ggml_qsa_idxfuse_match(const ggml_cgraph * g, const int i, const int mode,
                                                           const bool allow_cast = false) {
    using namespace ggml_qsa_idxfuse_detail;
    const ggml_qsa_idxfuse_plan none;
    if (mode <= 0 || i + 4 > g->n_nodes || g->nodes[i]->op != GGML_OP_UNARY ||
        ggml_get_unary_op(g->nodes[i]) != GGML_UNARY_OP_RELU) {
        return none;
    }
    static const ggml_op ops[] = {
        GGML_OP_UNARY, GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_SUM_ROWS, GGML_OP_RESHAPE, GGML_OP_ADD,
        GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_GET_ROWS, GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_ADD,
    };
    // single-use, not an output, COMPUTE set, views stay inside: all but the last node
    const auto fusible = [&](const int * idxs, const int count) {
        return ggml_can_fuse_subgraph_ext(g, idxs, count, ops, &idxs[count - 1], 1);
    };
    int idxs[] = { i, i + 1, i + 2, i + 3, i + 4, i + 5, i + 6, i + 7, i + 8, i + 9, i + 10, i + 12 };
    ggml_tensor * const * n = g->nodes + i;

    ggml_qsa_idxfuse_plan p;
    p.x = n[0]->src[0];
    p.B = n[0]->ne[0];
    p.T = n[0]->ne[2];
    p.S = n[0]->ne[3];
    // T*S and B also bound the launch grids
    if (p.B < 1 || p.T < 1 || p.S < 1 || p.B > INT_MAX/2 || p.T*p.S > INT_MAX/256 ||
        !f32(n[0], p.B, 4, p.T, p.S) || !f32(p.x, p.B, 4, p.T, p.S) ||
        !fusible(idxs, 4) || !transposed(n[1], n[2], n[0]) || n[3]->src[0] != n[2] || !f32(n[3], 1, p.B, p.T, p.S)) {
        return none;
    }
    p.dst     = n[3];
    p.n_nodes = 4;

    if (i + 6 <= g->n_nodes && fusible(idxs, 6) && n[4]->src[0] == n[3] && f32(n[4], p.B, p.T, p.S, 1) &&
        n[5]->src[0] == n[4] && f32(n[5], p.B, p.T, p.S, 1) && f32(n[5]->src[1], p.B, p.T, p.S, 1) &&
        external(n[5]->src[1], n, 6)) {
        p.bias    = n[5]->src[1];
        p.dst     = n[5];
        p.n_nodes = 6;
    }

    // WAVE 37D bit 4: ..., CONT, CPY(mask), RESHAPE, ADD; T <= 8 is 28D's (bit 2)
    const bool has_cast = allow_cast && p.T > 8 && i + 14 <= g->n_nodes && n[11]->op == GGML_OP_CPY;
    const int  n_e      = has_cast ? 14 : 13;
    const int  mi       = n_e - 2;      // the mask RESHAPE
    idxs[11] = i + n_e - 1;

    if (mode >= 2 && p.bias && i + n_e <= g->n_nodes && fusible(idxs, 12)) {
        ggml_qsa_idxfuse_plan e = p;
        const ggml_tensor * gr = n[8], * m = n[mi], * out = n[n_e - 1];
        e.expand  = true;
        e.cells   = gr->src[1];
        e.mask    = m;
        e.dst     = out;
        e.cast    = has_cast ? n[11] : nullptr;
        e.n_nodes = n_e;
        e.L       = out->ne[0];
        if (e.L >= 1 && e.L <= INT_MAX/2 && transposed(n[6], n[7], n[5]) &&
            gr->src[0] == n[7] && f32(gr, p.T, e.L, p.S, 1) && transposed(n[9], n[10], gr) &&
            e.cells->type == GGML_TYPE_I32 && e.cells->data && ggml_is_contiguous(e.cells) &&
            e.cells->ne[0] == e.L && e.cells->ne[1] == p.S && e.cells->ne[2] == 1 && e.cells->ne[3] == 1 &&
            m->op == GGML_OP_RESHAPE && !(m->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(g, i + mi) == 1 &&
            f32(m, e.L, p.T, p.S, 1) && (has_cast ? mask_cast(n[11], m, n, n_e) : external(m->view_src, n, n_e)) &&
            external(e.cells, n, n_e) &&
            out->src[0] == n[10] && out->src[1] == m && f32(out, e.L, p.T, p.S, 1) && route(e, n)) {
            return e;
        }
    }
    return route(p, n) ? p : none;
}

// WAVE 34C: extends an EXPAND plan by the TOP_K that consumes it. Launch 1 reads x, bias and writes the block scores;
// launch 2 reads block scores, cells, mask, uses the quad keys as scratch and writes the TOP_K output.
// Both temporaries live in chain buffers: quad keys in dst, block scores in the 33X scratch or, without one, also in dst.
// Returns p unchanged if the TOP_K does not match or a buffer is in the way.
static inline ggml_qsa_idxfuse_plan ggml_qsa_idxfuse_match_topk(const ggml_cgraph * g, const int i, const ggml_qsa_idxfuse_plan & p) {
    using namespace ggml_qsa_idxfuse_detail;
    if (!p.expand || (p.n_nodes != 13 && p.n_nodes != 14) || i + p.n_nodes + 1 > g->n_nodes) {
        return p;
    }
    // the rest of the chain was checked with dst as its only output; now dst has to be internal too
    static const ggml_op ops[] = { GGML_OP_ADD, GGML_OP_TOP_K };
    const int idxs[] = { i + p.n_nodes - 1, i + p.n_nodes };
    const ggml_tensor * tk = g->nodes[i + p.n_nodes];
    if (!ggml_can_fuse_subgraph_ext(g, idxs, 2, ops, &idxs[1], 1) || tk->src[0] != p.dst) {
        return p;
    }
    const int64_t k = tk->ne[0];
    // the shapes that W29E serves
    if (tk->type != GGML_TYPE_I32 || !tk->data || !ggml_is_contiguous(tk) || tk->ne[1] != p.T || tk->ne[2] != p.S || tk->ne[3] != 1 ||
        p.T*p.S <= 32 || p.L < 4096 || p.L % 16 != 0 || k < 1 || k > 4096 || k > p.L) {
        return p;
    }
    ggml_qsa_idxfuse_plan e = p;
    const int64_t rows = p.T*p.S;
    const size_t  nz   = sizeof(float)*p.B*rows;
    float *       d    = (float *) p.dst->data;
    if (!e.scratch) {
        if (p.B + p.L/4 > p.L) {
            return p;
        }
        e.scratch = d;
        e.quads   = (uint32_t *) (d + p.B*rows);
    } else {
        e.quads   = (uint32_t *) d;
    }
    const size_t nd = ggml_nbytes(p.dst);
    if (overlap(d, nd, p.cells) || overlap(d, nd, p.mask) || overlap(d, nd, tk) || overlap(e.scratch, nz, tk) ||
        overlap(tk->data, ggml_nbytes(tk), p.cells) || overlap(tk->data, ggml_nbytes(tk), p.mask)) {
        return p;
    }
    e.topk    = tk;
    e.n_nodes = p.n_nodes + 1;
    return e;
}
