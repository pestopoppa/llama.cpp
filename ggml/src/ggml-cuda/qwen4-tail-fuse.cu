// S1-Q4-FUSE Track C: qwen4exp PLE + QSA tails fused on the device. See qwen4-tail-fuse.cuh for the patterns, the
// numerics contract and the safety rules (they mirror hc-fuse-plan.h).

#include "qwen4-tail-fuse.cuh"

#include "convert.cuh"
#include "ggml-backend.h"
#include "plan-index.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>

// ------------------------------------------------------------------------------------------------------------ env
static int q4t_env_int(const char * name, int def) {
    const char * e = getenv(name);
    return e ? (int) strtol(e, nullptr, 0) : def;
}

static bool q4t_wave2b_enabled() {
    static const bool v = q4t_env_int("GGML_HIP_Q4_WAVE2B", 1) != 0;
    return v;
}

bool ggml_cuda_q4_tail_fuse_enabled() {
    static const bool v = q4t_env_int("GGML_HIP_Q4_TAIL_FUSE", 0) != 0;
    return v || q4t_wave2b_enabled();
}

static int q4t_kind_mask() {
    static const int v = q4t_env_int("GGML_HIP_Q4_TAIL_FUSE", 0) == 0
        ? (q4t_wave2b_enabled() ? Q4T_QSA_POOL : 0)
        : q4t_env_int("GGML_HIP_Q4_TAIL_FUSE_MASK", 0xF);
    return v;
}

static std::atomic<uint64_t> g_q4t_n_calls{0};
static std::atomic<uint64_t> g_q4t_n_unsafe{0};

uint64_t ggml_cuda_q4_tail_fuse_n_calls() {
    return g_q4t_n_calls.load(std::memory_order_relaxed);
}

// --------------------------------------------------------------------------------------------------------- kernels
static unsigned q4t_blocks(int64_t n) {
    const int64_t b = (n + 255) / 256;
    return (unsigned) (b < 65535 ? (b > 0 ? b : 1) : 65535);
}

struct q4t_pool_args {
    const char * base[Q4T_MAX_TAPS];
    int          r;
    int64_t      ne0, ne1, ne2;
    size_t       nb0, nb1, nb2;   // common strides of the member slices
    float        s, b;
    float *      dst;             // contiguous [ne0, ne1, ne2]
};

// pooled = ((m_0 + m_1) + m_2) + ... ; dst = s * pooled + b    (CONT copies are exact; ADD left fold; scale.cu expr)
static __global__ void k_q4t_qsa_pool(const q4t_pool_args a) {
    const int64_t n = a.ne0 * a.ne1 * a.ne2;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) blockDim.x * gridDim.x) {
        const int64_t i0  = i % a.ne0;
        const int64_t i1  = (i / a.ne0) % a.ne1;
        const int64_t i2  = i / (a.ne0 * a.ne1);
        const size_t  off = i0 * a.nb0 + i1 * a.nb1 + i2 * a.nb2;
        float acc = *(const float *) (a.base[0] + off);
        for (int k = 1; k < a.r; ++k) {
            acc = __fadd_rn(acc, *(const float *) (a.base[k] + off));
        }
        a.dst[i] = a.s * acc + a.b;
    }
}

// g = sigmoid(sgn(S) * sqrt(clamp(|S|, lo, hi))), S = s*x + b      (unary.cu / clamp.cu / scale.cu expressions)
static __global__ void k_q4t_ple_gate(const float * __restrict__ x, float * __restrict__ dst, const int64_t n,
                                      const float s, const float b, const float lo, const float hi) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) blockDim.x * gridDim.x) {
        const float S   = s * x[i] + b;
        const float mag = sqrtf(fminf(fmaxf(fabsf(S), lo), hi));
        const float sg  = S > 0.f ? 1.f : (S < 0.f ? -1.f : 0.f);
        const float y   = __fmul_rn(sg, mag);
        dst[i] = 1.0f / (1.0f + expf(-y));
    }
}

// gated[e,h,t] = value[e,t] * gate[h,t]     (REPEAT is a copy; binbcast mul src0*src1)
static __global__ void k_q4t_ple_gated(const float * __restrict__ v, const float * __restrict__ g, float * __restrict__ dst,
                                       const int64_t E, const int64_t H, const int64_t T) {
    const int64_t n = E * H * T;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) blockDim.x * gridDim.x) {
        const int64_t e = i % E;
        const int64_t h = (i / E) % H;
        const int64_t t = i / (E * H);
        dst[i] = __fmul_rn(v[t * E + e], g[t * H + h]);
    }
}

struct q4t_conv_args {
    const char *  tap[Q4T_MAX_TAPS];  // padded view k: element (t, c, s) at t*tnb0 + c*tnb1 + s*tnb2
    const char *  wk[Q4T_MAX_TAPS];   // weight tap k: channel c at c*wnb1
    int           K;
    int           wtype;              // 0 f32, 1 f16, 2 bf16
    size_t        tnb0, tnb1, tnb2, wnb1;
    int64_t       C, Tt, S;           // hc_dim, n_seq_tokens, n_seqs
    const float * hidden;             // contiguous, same linear layout as dst
    const float * gated;
    float *       dst;
};

static __device__ __forceinline__ float q4t_load_w(const char * p, const int wtype) {
    if (wtype == 1) {
        return __half2float(*(const half *) p);
    }
    if (wtype == 2) {
        return ggml_cuda_cast<float>(*(const nv_bfloat16 *) p);
    }
    return *(const float *) p;
}

// conv = ((x_0*w_0 + x_1*w_1) + ...) ; dst = hidden + (gated + silu(conv))
static __global__ void k_q4t_ple_conv_tail(const q4t_conv_args a) {
    const int64_t n = a.C * a.Tt * a.S;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) blockDim.x * gridDim.x) {
        const int64_t c  = i % a.C;
        const int64_t t  = (i / a.C) % a.Tt;
        const int64_t sq = i / (a.C * a.Tt);
        const size_t  to = t * a.tnb0 + c * a.tnb1 + sq * a.tnb2;
        const size_t  wo = c * a.wnb1;
        float acc = __fmul_rn(*(const float *) (a.tap[0] + to), q4t_load_w(a.wk[0] + wo, a.wtype));
        for (int k = 1; k < a.K; ++k) {
            acc = __fadd_rn(acc, __fmul_rn(*(const float *) (a.tap[k] + to), q4t_load_w(a.wk[k] + wo, a.wtype)));
        }
        const float sl = acc / (1.0f + expf(-acc));   // ggml_cuda_op_silu_single
        a.dst[i] = __fadd_rn(a.hidden[i], __fadd_rn(a.gated[i], sl));
    }
}

void ggml_cuda_q4_tail_fuse_run(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_q4t_anchor & an) {
    cudaStream_t  stream = ctx.stream();
    const int64_t n      = ggml_nelements(dst);
    if (n == 0) {
        return;   // e.g. QSA idxk-cache graph with an empty suffix (n_rc == 0): the unfused ops launch nothing either
    }
    switch (an.kind) {
        case Q4T_QSA_POOL: {
            q4t_pool_args a{};
            for (int k = 0; k < an.n_taps; ++k) a.base[k] = (const char *) an.tap[k]->data;
            const ggml_tensor * t0 = an.tap[0];
            a.r = an.n_taps;
            a.ne0 = t0->ne[0]; a.ne1 = t0->ne[1]; a.ne2 = t0->ne[2];
            a.nb0 = t0->nb[0]; a.nb1 = t0->nb[1]; a.nb2 = t0->nb[2];
            a.s = an.s; a.b = an.bias;
            a.dst = (float *) dst->data;
            k_q4t_qsa_pool<<<q4t_blocks(n), 256, 0, stream>>>(a);
        } break;
        case Q4T_PLE_GATE: {
            k_q4t_ple_gate<<<q4t_blocks(n), 256, 0, stream>>>((const float *) an.a->data, (float *) dst->data, n, an.s,
                                                             an.bias, an.lo, an.hi);
        } break;
        case Q4T_PLE_GATED: {
            k_q4t_ple_gated<<<q4t_blocks(n), 256, 0, stream>>>((const float *) an.a->data, (const float *) an.b->data,
                                                              (float *) dst->data, dst->ne[0], dst->ne[1], dst->ne[2]);
        } break;
        case Q4T_PLE_CONV_TAIL: {
            q4t_conv_args a{};
            for (int k = 0; k < an.n_taps; ++k) {
                a.tap[k] = (const char *) an.tap[k]->data;
                a.wk[k]  = (const char *) an.wk[k]->data;
            }
            const ggml_tensor * t0 = an.tap[0];
            a.K     = an.n_taps;
            a.wtype = an.wk[0]->type == GGML_TYPE_F16 ? 1 : an.wk[0]->type == GGML_TYPE_BF16 ? 2 : 0;
            a.tnb0 = t0->nb[0]; a.tnb1 = t0->nb[1]; a.tnb2 = t0->nb[2];
            a.wnb1 = an.wk[0]->nb[1];
            a.Tt = t0->ne[0]; a.C = t0->ne[1]; a.S = t0->ne[2];
            a.hidden = (const float *) an.a->data;
            a.gated  = (const float *) an.b->data;
            a.dst    = (float *) dst->data;
            k_q4t_ple_conv_tail<<<q4t_blocks(n), 256, 0, stream>>>(a);
        } break;
    }
    CUDA_CHECK(cudaGetLastError());
    if (g_q4t_n_calls.fetch_add(1, std::memory_order_relaxed) == 0) {
        GGML_LOG_INFO("ggml_cuda_q4_tail_fuse: fused path ran (call 1) kind=%d node=%s\n", (int) an.kind, dst->name);
    }
}

// ------------------------------------------------------------------------------------------------------- planning
namespace {

using ggml_hc_plan_detail::global_uses;
using ggml_hc_plan_detail::is_noop;
using ggml_hc_plan_detail::is_unary;
using ggml_hc_plan_detail::overlaps;
using ggml_hc_plan_detail::root_of;

struct q4t_ctx {
    const ggml_cgraph *       graph = nullptr;
    const ggml_cuda_hc_plan * hc    = nullptr;                           // nodes owned by earlier planners
    const std::unordered_set<const ggml_tensor *> * claimed = nullptr;
    bool strict = true;   // false: graph_optimize (global use counts may be unknown; result only extends lifetimes)
    int  mask   = 0xF;
    mutable bool indexed = false;

    // Wave 32B-2: flat index of this split, built only once a node passes the structural pre-checks
    const ggml_plan_index & ix() const {
        ggml_plan_index & x = ggml_plan_index::scratch();
        if (!indexed) {
            x.build(graph, /*with_edges=*/false);
            indexed = true;
        }
        return x;
    }
    bool busy(const ggml_tensor * t) const {
        return (claimed && claimed->count(t)) || (hc && (hc->skip.count(t) || hc->anchors.count(t)));
    }
};

bool f32c(const ggml_tensor * t) { return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t); }
bool self_ref(const ggml_tensor * t) {
    for (int j = 0; j < GGML_MAX_SRC; ++j) if (t->src[j] == t) return true;
    return false;
}

// elidable: a node of this split, not an output, not claimed by hc, with exactly k consumers here and in the whole graph
bool inner_k(const q4t_ctx & c, const ggml_tensor * t, int k) {
    if (!t || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
    const ggml_plan_index::info * e = c.ix().get(t);
    if (!e || e->uses - e->self_uses != k || c.busy(t)) return false;  // self references excluded
    const int g = global_uses(c.graph, t);
    if (g < 0) return !c.strict;
    // ggml_cast sets src[1] = itself; tolerate that self-reference in the global count
    return g == k || (self_ref(t) && g == k + 1);
}
bool inner(const q4t_ctx & c, const ggml_tensor * t) { return inner_k(c, t, 1); }

void add_chain(ggml_cuda_q4t_plan & plan, const ggml_tensor * anchor, const ggml_cuda_q4t_anchor & an,
               std::vector<const ggml_tensor *> && chain) {
    for (const ggml_tensor * t : chain) plan.skip.insert(t);
    plan.anchors[anchor] = an;
    plan.chains[anchor]  = std::move(chain);
}

// CONT(VIEW(src)) whose CONT is elidable; returns the VIEW
const ggml_tensor * cont_of_view(const q4t_ctx & c, const ggml_tensor * t) {
    if (!t || t->op != GGML_OP_CONT || !inner(c, t) || !f32c(t)) return nullptr;
    const ggml_tensor * v = t->src[0];
    return v && v->op == GGML_OP_VIEW && v->type == GGML_TYPE_F32 && v->nb[0] == sizeof(float) ? v : nullptr;
}

// ---- Q4T_QSA_POOL, anchor = SCALE
bool try_qsa_pool(const q4t_ctx & c, const ggml_tensor * sc, ggml_cuda_q4t_plan & plan) {
    if (!(c.mask & Q4T_QSA_POOL) || !sc || sc->op != GGML_OP_SCALE || !f32c(sc)) return false;
    const ggml_tensor * x = sc->src[0];
    // cheap structural pre-check (implied by the walk below): the outermost ADD takes a CONT(VIEW) slice
    if (!x || x->op != GGML_OP_ADD || !x->src[1] || x->src[1]->op != GGML_OP_CONT || !x->src[1]->src[0] ||
        x->src[1]->src[0]->op != GGML_OP_VIEW || c.busy(sc)) return false;
    std::vector<const ggml_tensor *> chain, views;
    while (x && x->op == GGML_OP_ADD) {
        if (!inner(c, x) || !f32c(x) || views.size() >= Q4T_MAX_TAPS) return false;
        const ggml_tensor * v = cont_of_view(c, x->src[1]);
        if (!v) return false;
        chain.push_back(x);
        chain.push_back(x->src[1]);
        views.push_back(v);
        x = x->src[0];
    }
    const ggml_tensor * v0 = cont_of_view(c, x);
    if (!v0 || views.size() + 1 > Q4T_MAX_TAPS || views.empty()) return false;  // need >= 2 slices (an ADD)
    chain.push_back(x);
    views.push_back(v0);
    std::reverse(views.begin(), views.end());
    const ggml_tensor * root = root_of(v0);
    for (const ggml_tensor * v : views) {
        if (root_of(v) != root || !ggml_are_same_shape(v, v0) || v->ne[3] != 1) return false;
        for (int d = 0; d < 3; ++d) if (v->nb[d] != v0->nb[d]) return false;
    }
    if (!ggml_are_same_shape(v0, sc)) return false;
    ggml_cuda_q4t_anchor an;
    an.kind   = Q4T_QSA_POOL;
    an.n_taps = (int) views.size();
    for (int k = 0; k < an.n_taps; ++k) an.tap[k] = views[k];
    an.s    = ggml_get_op_params_f32(sc, 0);
    an.bias = ggml_get_op_params_f32(sc, 1);
    add_chain(plan, sc, an, std::move(chain));
    return true;
}

// ---- Q4T_PLE_GATE, anchor = SIGMOID
bool try_ple_gate(const q4t_ctx & c, const ggml_tensor * sg, ggml_cuda_q4t_plan & plan) {
    if (!(c.mask & Q4T_PLE_GATE) || !is_unary(sg, GGML_UNARY_OP_SIGMOID) || !f32c(sg) || c.busy(sg)) return false;
    const ggml_tensor * m = sg->src[0];
    if (!m || m->op != GGML_OP_MUL || !inner(c, m) || !f32c(m)) return false;
    const ggml_tensor * sn = m->src[0];   // unfused order: mul(sgn(s), mag)
    const ggml_tensor * sq = m->src[1];
    if (!is_unary(sn, GGML_UNARY_OP_SGN) || !inner(c, sn) || !f32c(sn)) return false;
    if (!sq || sq->op != GGML_OP_SQRT || !inner(c, sq) || !f32c(sq)) return false;
    const ggml_tensor * cl = sq->src[0];
    if (!cl || cl->op != GGML_OP_CLAMP || !inner(c, cl) || !f32c(cl)) return false;
    const ggml_tensor * ab = cl->src[0];
    if (!is_unary(ab, GGML_UNARY_OP_ABS) || !inner(c, ab) || !f32c(ab)) return false;
    const ggml_tensor * S = ab->src[0];
    if (!S || S != sn->src[0] || S->op != GGML_OP_SCALE || !inner_k(c, S, 2) || !f32c(S)) return false;
    const ggml_tensor * x = S->src[0];
    if (!f32c(x) || ggml_nelements(x) != ggml_nelements(sg)) return false;
    for (const ggml_tensor * t : { m, sn, sq, cl, ab, S }) if (ggml_nelements(t) != ggml_nelements(sg)) return false;
    ggml_cuda_q4t_anchor an;
    an.kind = Q4T_PLE_GATE;
    an.a    = x;
    an.s    = ggml_get_op_params_f32(S, 0);
    an.bias = ggml_get_op_params_f32(S, 1);
    an.lo   = ggml_get_op_params_f32(cl, 0);
    an.hi   = ggml_get_op_params_f32(cl, 1);
    add_chain(plan, sg, an, { m, sn, sq, cl, ab, S });
    return true;
}

// ---- Q4T_PLE_GATED, anchor = MUL(REPEAT(value [E,1,T]), gate [1,H,T])
bool try_ple_gated(const q4t_ctx & c, const ggml_tensor * ml, ggml_cuda_q4t_plan & plan) {
    if (!(c.mask & Q4T_PLE_GATED) || !ml || ml->op != GGML_OP_MUL || !f32c(ml) || c.busy(ml)) return false;
    const ggml_tensor * rp = ml->src[0];
    const ggml_tensor * g  = ml->src[1];
    if (!rp || rp->op != GGML_OP_REPEAT || !inner(c, rp) || !f32c(rp) || !ggml_are_same_shape(rp, ml)) return false;
    const ggml_tensor * v = rp->src[0];
    const int64_t E = ml->ne[0], H = ml->ne[1], T = ml->ne[2];
    if (ml->ne[3] != 1 || !f32c(v) || !f32c(g)) return false;
    if (v->ne[0] != E || v->ne[1] != 1 || v->ne[2] != T || v->ne[3] != 1) return false;
    if (g->ne[0] != 1 || g->ne[1] != H || g->ne[2] != T || g->ne[3] != 1) return false;
    ggml_cuda_q4t_anchor an;
    an.kind = Q4T_PLE_GATED;
    an.a    = v;
    an.b    = g;
    add_chain(plan, ml, an, { rp });
    return true;
}

// ---- Q4T_PLE_CONV_TAIL, anchor = ADD(hidden, ADD(gated, RESHAPE(SILU(conv))))
bool conv_weight_tap(const q4t_ctx & c, const ggml_tensor * t, std::vector<const ggml_tensor *> & chain,
                     const ggml_tensor *& wview) {
    if (t && t->op == GGML_OP_CPY && t->src[1] == t) {          // ggml_cast(wk, F32)
        if (!inner(c, t) || !f32c(t)) return false;
        chain.push_back(t);
        t = t->src[0];
    }
    if (!t || t->op != GGML_OP_RESHAPE) return false;
    t = t->src[0];
    if (!t || t->op != GGML_OP_CONT || !inner(c, t)) return false;
    chain.push_back(t);
    const ggml_tensor * v = t->src[0];
    if (!v || v->op != GGML_OP_VIEW || v->ne[0] != 1 || v->ne[2] != 1 || v->ne[3] != 1) return false;
    if (v->type != GGML_TYPE_F32 && v->type != GGML_TYPE_F16 && v->type != GGML_TYPE_BF16) return false;
    // the weight must be a resident device tensor with no producer in this graph
    const ggml_tensor * w = root_of(v);
    if (c.ix().pos(w) >= 0 || !w->buffer || ggml_backend_buffer_is_host(w->buffer)) return false;
    wview = v;
    return true;
}

bool try_ple_conv_tail(const q4t_ctx & c, const ggml_tensor * out, ggml_cuda_q4t_plan & plan) {
    if (!(c.mask & Q4T_PLE_CONV_TAIL) || !out || out->op != GGML_OP_ADD || !f32c(out) || c.busy(out)) return false;
    const ggml_tensor * hidden = out->src[0];
    const ggml_tensor * ia     = out->src[1];
    if (!ia || ia->op != GGML_OP_ADD || !inner(c, ia) || !f32c(ia) || !f32c(hidden)) return false;
    const ggml_tensor * gated = ia->src[0];
    const ggml_tensor * rs    = ia->src[1];
    if (!f32c(gated) || !rs || rs->op != GGML_OP_RESHAPE || !inner(c, rs)) return false;
    const ggml_tensor * sl = rs->src[0];
    if (!is_unary(sl, GGML_UNARY_OP_SILU) || !inner(c, sl) || !f32c(sl)) return false;
    if (!ggml_are_same_shape(hidden, out) || !ggml_are_same_shape(gated, out) || !ggml_are_same_shape(ia, out)) return false;

    std::vector<const ggml_tensor *> chain = { ia, rs, sl };
    std::vector<const ggml_tensor *> terms;
    const ggml_tensor * x = sl->src[0];
    while (x && x->op == GGML_OP_ADD) {
        if (!inner(c, x) || !f32c(x) || terms.size() >= Q4T_MAX_TAPS) return false;
        chain.push_back(x);
        terms.push_back(x->src[1]);
        x = x->src[0];
    }
    terms.push_back(x);
    if (terms.size() > Q4T_MAX_TAPS) return false;
    std::reverse(terms.begin(), terms.end());

    ggml_cuda_q4t_anchor an;
    an.kind   = Q4T_PLE_CONV_TAIL;
    an.n_taps = (int) terms.size();
    const ggml_tensor * padded = nullptr;
    for (int k = 0; k < an.n_taps; ++k) {
        const ggml_tensor * term = terms[k];
        if (!term || term->op != GGML_OP_MUL || !inner(c, term) || !f32c(term)) return false;
        chain.push_back(term);
        // shifted = CONT(TRANSPOSE(VIEW(padded))): [hc_dim, n_seq_tokens, n_seqs] contiguous
        const ggml_tensor * sh = term->src[0];
        if (!sh || sh->op != GGML_OP_CONT || !inner(c, sh) || !f32c(sh) || !ggml_are_same_shape(sh, term)) return false;
        const ggml_tensor * tr = sh->src[0];
        if (!tr || tr->op != GGML_OP_TRANSPOSE) return false;
        const ggml_tensor * v = tr->src[0];
        if (!v || v->op != GGML_OP_VIEW || v->type != GGML_TYPE_F32 || v->ne[3] != 1) return false;
        if (v->ne[0] != sh->ne[1] || v->ne[1] != sh->ne[0] || v->ne[2] != sh->ne[2]) return false;
        chain.push_back(sh);
        const ggml_tensor * w = nullptr;
        if (!conv_weight_tap(c, term->src[1], chain, w) || w->ne[1] != sh->ne[0]) return false;
        if (k == 0) {
            padded = root_of(v);
        } else if (root_of(v) != padded || v->nb[0] != an.tap[0]->nb[0] || v->nb[1] != an.tap[0]->nb[1] ||
                   v->nb[2] != an.tap[0]->nb[2] || !ggml_are_same_shape(v, an.tap[0]) || w->type != an.wk[0]->type ||
                   w->nb[1] != an.wk[0]->nb[1]) {
            return false;
        }
        an.tap[k] = v;
        an.wk[k]  = w;
    }
    if (ggml_nelements(an.tap[0]) != ggml_nelements(out) || out->ne[3] != 1) return false;
    an.a             = hidden;
    an.b             = gated;
    an.same_index_ok = hidden;
    add_chain(plan, out, an, std::move(chain));
    return true;
}

void anchor_inputs(const ggml_cuda_q4t_anchor & an, std::vector<const ggml_tensor *> & ins) {
    ins.clear();
    if (an.a) ins.push_back(an.a);
    if (an.b) ins.push_back(an.b);
    for (int k = 0; k < an.n_taps; ++k) {
        ins.push_back(an.tap[k]);
        if (an.wk[k]) ins.push_back(an.wk[k]);
    }
}

// rule 2 (hc-fuse-plan.h anchor_safe, generalized to N inputs)
bool anchor_safe(const q4t_ctx & c, const ggml_cuda_q4t_plan & plan, const ggml_tensor * dst, const ggml_cuda_q4t_anchor & an) {
    const ggml_plan_index & ix = c.ix();
    const int  apos = ix.pos(dst);
    const auto ic   = plan.chains.find(dst);
    if (apos < 0 || ic == plan.chains.end() || !dst->data) return false;
    int chain_start = apos;
    for (const ggml_tensor * t : ic->second) {
        const int p = ix.pos(t);
        if (p < 0) return false;
        chain_start = std::min(chain_start, p);
    }
    std::vector<const ggml_tensor *> ins;
    anchor_inputs(an, ins);
    for (const ggml_tensor * x : ins) {
        if (!x->data) return false;
        if (overlaps(dst, x) && !(x == an.same_index_ok && dst->data == x->data && ggml_nbytes(dst) == ggml_nbytes(x))) {
            return false;
        }
        const ggml_tensor * r  = root_of(x);
        const int           i0 = std::max(chain_start + 1, ix.pos(r) + 1);  // pos -1: no producer in this split
        for (int i = i0; i < apos; ++i) {
            const ggml_tensor * w = c.graph->nodes[i];
            if (w == r || is_noop(w) || plan.skip.count(w) || !w->data) continue;
            if (overlaps(w, x)) return false;
        }
    }
    return true;
}

} // namespace

int ggml_cuda_q4_tail_fuse_mode_sig() {
    return ggml_cuda_q4_tail_fuse_enabled() ? (1 | ((q4t_kind_mask() & 0xF) << 1)) : 0;
}

void ggml_cuda_q4_tail_fuse_plan(const ggml_cgraph * cgraph, const ggml_cuda_hc_plan * hc, ggml_cuda_q4t_plan & plan,
                                 bool check_addresses, const std::unordered_set<const ggml_tensor *> * claimed) {
    plan.skip.clear();
    plan.anchors.clear();
    plan.chains.clear();
    plan.n_unsafe = 0;
    if (!ggml_cuda_q4_tail_fuse_enabled() || q4t_kind_mask() == 0) {
        return;
    }
    // cheap pre-check: only graphs with a SCALE (QSA pool) or a CLAMP/REPEAT (PLE) are planned
    bool any = false;
    for (int i = 0; i < cgraph->n_nodes && !any; ++i) {
        const ggml_op op = cgraph->nodes[i]->op;
        any = op == GGML_OP_SCALE || op == GGML_OP_CLAMP || op == GGML_OP_REPEAT;
    }
    if (!any) {
        return;
    }
    q4t_ctx c;
    c.graph   = cgraph;
    c.hc      = hc;
    c.claimed = claimed;
    c.strict  = check_addresses;
    c.mask    = q4t_kind_mask();
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        switch (n->op) {  // each kind has exactly one anchor op
            case GGML_OP_SCALE: if (!(c.mask & Q4T_QSA_POOL))      continue; break;
            case GGML_OP_UNARY: if (!(c.mask & Q4T_PLE_GATE))      continue; break;
            case GGML_OP_MUL:   if (!(c.mask & Q4T_PLE_GATED))     continue; break;
            case GGML_OP_ADD:   if (!(c.mask & Q4T_PLE_CONV_TAIL)) continue; break;
            default: continue;
        }
        if (plan.skip.count(n) || plan.anchors.count(n)) continue;
        switch (n->op) {
            case GGML_OP_SCALE: try_qsa_pool(c, n, plan);      break;
            case GGML_OP_UNARY: try_ple_gate(c, n, plan);      break;
            case GGML_OP_MUL:   try_ple_gated(c, n, plan);     break;
            default:            try_ple_conv_tail(c, n, plan); break;
        }
    }
    if (plan.anchors.empty()) {
        return;
    }
    // a node must never be both an anchor and elided; if it ever happens, fuse nothing
    for (const auto & kv : plan.anchors) {
        if (plan.skip.count(kv.first)) {
            plan.skip.clear();
            plan.anchors.clear();
            plan.chains.clear();
            return;
        }
    }
    if (!check_addresses) {
        return;
    }
    for (bool changed = true; changed;) {
        changed = false;
        std::vector<const ggml_tensor *> order;
        order.reserve(plan.anchors.size());
        for (const auto & kv : plan.anchors) order.push_back(kv.first);
        std::sort(order.begin(), order.end(), [&](const ggml_tensor * x, const ggml_tensor * y) { return c.ix().pos(x) < c.ix().pos(y); });
        for (const ggml_tensor * dst : order) {
            if (anchor_safe(c, plan, dst, plan.anchors.at(dst))) continue;
            for (const ggml_tensor * t : plan.chains[dst]) plan.skip.erase(t);
            plan.chains.erase(dst);
            plan.anchors.erase(dst);
            plan.n_unsafe++;
            changed = true;
        }
    }
    if (plan.n_unsafe > 0 && g_q4t_n_unsafe.fetch_add((uint64_t) plan.n_unsafe, std::memory_order_relaxed) == 0) {
        GGML_LOG_INFO("ggml_cuda_q4_tail_fuse: buffer-lifetime guard kept %d fusion(s) unfused (first graph)\n", plan.n_unsafe);
    }
}

// graph_optimize: keep every gallocr-managed fused input live until its anchor writes dst (#27301 add_alloc_dep)
void ggml_cuda_q4_tail_fuse_add_alloc_deps(ggml_cgraph * cgraph, void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
                                           void * user_data) {
    if (!add_alloc_dep || !ggml_cuda_q4_tail_fuse_enabled()) {
        return;
    }
    ggml_cuda_q4t_plan p;
    ggml_cuda_q4_tail_fuse_plan(cgraph, nullptr, p, /*check_addresses=*/false);
    std::vector<const ggml_tensor *> ins;
    for (const auto & kv : p.anchors) {
        anchor_inputs(kv.second, ins);
        for (const ggml_tensor * x : ins) {
            ggml_tensor * r = const_cast<ggml_tensor *>(root_of(x));
            if (r->buffer == nullptr && r->data == nullptr && (r->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT)) == 0) {
                add_alloc_dep(user_data, r, const_cast<ggml_tensor *>(kv.first));
            }
        }
    }
}
