// [W13-B] See gdn-conv-l2-fuse.h. Chain-mode SSM_CONV only (src[2]==NULL, op_param0 != 1): covers
// d0 and linear MTP; tree / tree-fused conv ops are left to the unfused path.
// Numerics mirror the unfused ops: conv = sequential `sum += s*c` (same form as ops.cpp
// ggml_ssm_conv_rows_f32), silu = ggml_vec_silu_f32 on 16-aligned chunks, l2 = double sum of (float)(x*x),
// scale = 1/fmaxf(sqrtf(sum), eps), y = x*scale.

#include "gdn-conv-l2-fuse.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "vec.h"
#include "ops.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>

static std::atomic<int> g_gdn_fuse_flag{-1};
static std::atomic<int> g_gdn_fuse_logged{0};

extern "C" void ggml_cpu_set_gdn_conv_l2_fuse(int on) {
    g_gdn_fuse_flag.store(on < 0 ? -1 : (on ? 1 : 0), std::memory_order_relaxed);
}

static bool gdn_fuse_enabled(void) {
    int v = g_gdn_fuse_flag.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_GDN_CONV_L2_FUSE");
        v = (e == nullptr || e[0] == 0) ? 1 : (atoi(e) != 0);
        g_gdn_fuse_flag.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

static constexpr int CHUNK = 128; // V chunk width (floats), multiple of 16

struct gdn_fuse_plan {
    const ggml_tensor * conv; const ggml_tensor * silu;
    const ggml_tensor * lq;   const ggml_tensor * lk;
    int64_t nr, T, S, D, Hq, Hk, nc, ncs;
    int64_t qk;       // (Hq+Hk)*D
    int64_t nvc;      // V chunks per (t,s)
    float eps_q, eps_k;
    bool staged;
};

static bool ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data; const char * a1 = a0 + ggml_nbytes(a);
    const char * b0 = (const char *) b->data; const char * b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

static bool gdn_fuse_match(
        const ggml_cgraph * g, int n,
        int use_conv, int use_silu, int use_vq, int use_vk,
        gdn_fuse_plan & p) {
    if (n < 0 || n + 5 >= g->n_nodes) return false;
    if (use_conv != 1 || use_vq != 1 || use_vk != 1 || (use_silu != 2 && use_silu != 3)) return false;
    ggml_tensor * const * nd = g->nodes + n;
    ggml_tensor * conv = nd[0], * silu = nd[1], * vq = nd[2], * lq = nd[3], * vk = nd[4], * lk = nd[5];

    if (conv->op != GGML_OP_SSM_CONV || conv->src[2] != nullptr || ggml_get_op_params_i32(conv, 0) == 1) return false;
    if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv) return false;
    if (vq->op != GGML_OP_VIEW || vq->src[0] != silu || vk->op != GGML_OP_VIEW || vk->src[0] != silu) return false;
    if (lq->op != GGML_OP_L2_NORM || lq->src[0] != vq || lk->op != GGML_OP_L2_NORM || lk->src[0] != vk) return false;

    for (const ggml_tensor * t : {conv, silu, lq, lk}) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return false;
    }
    // Only normalized Q/K and the SILU V tail are guaranteed to be produced.
    for (const ggml_tensor * t : {conv, silu, vq, vk}) {
        if (t->flags & GGML_TENSOR_FLAG_OUTPUT) return false;
    }
    const ggml_tensor * sx = conv->src[0]; const ggml_tensor * w = conv->src[1];
    if (!sx || !w || sx->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32) return false;
    if (sx->nb[0] != sizeof(float) || w->nb[0] != sizeof(float)) return false;
    if (sx->nb[1] != sx->ne[0]*(int64_t) sizeof(float) || !sx->data || !w->data) return false;

    p.conv = conv; p.silu = silu; p.lq = lq; p.lk = lk;
    p.nc = w->ne[0]; p.ncs = sx->ne[0]; p.nr = sx->ne[1];
    p.T = conv->ne[1]; p.S = conv->ne[2];
    if (conv->ne[0] != p.nr || conv->ne[3] != 1 || sx->ne[2] != p.S || w->ne[1] != p.nr) return false;
    if (p.ncs != p.nc - 1 + p.T || sx->nb[2] < sx->nb[1]*p.nr) return false;

    p.D = vq->ne[0]; p.Hq = vq->ne[1]; p.Hk = vk->ne[1];
    if (vk->ne[0] != p.D || p.D % 16 != 0 || p.nr % 16 != 0) return false;
    for (const ggml_tensor * v : {vq, vk}) {
        if (v->type != GGML_TYPE_F32 || v->ne[2] != p.T || v->ne[3] != p.S) return false;
        if (v->nb[0] != sizeof(float) || v->nb[1] != (size_t) p.D*sizeof(float) ||
            v->nb[2] != (size_t) p.nr*sizeof(float) || v->nb[3] != (size_t) p.nr*p.T*sizeof(float)) return false;
        if (v->view_src != silu && v->view_src != silu->view_src) return false;
    }
    p.qk = (p.Hq + p.Hk)*p.D;
    if (vq->view_offs != 0 || vk->view_offs != (size_t) p.Hq*p.D*sizeof(float) || p.qk > p.nr) return false;
    if (lq->ne[0] != p.D || lq->ne[1] != p.Hq || lq->ne[2] != p.T || lq->ne[3] != p.S) return false;
    if (lk->ne[0] != p.D || lk->ne[1] != p.Hk || lk->ne[2] != p.T || lk->ne[3] != p.S) return false;
    if (silu->ne[0] != p.nr || silu->ne[1] != p.T || silu->ne[2] != p.S) return false;
    memcpy(&p.eps_q, lq->op_params, sizeof(float));
    memcpy(&p.eps_k, lk->op_params, sizeof(float));
    if (!(p.eps_q >= 0.0f) || !(p.eps_k >= 0.0f)) return false;
    p.nvc = (p.nr - p.qk + CHUNK - 1)/CHUNK;

    // The allocator can reuse the dead conv input for the normalization outputs.
    p.staged = false;
    for (const ggml_tensor * o : {silu, lq, lk}) {
        if (!o->data || ranges_overlap(o, w)) return false;
        p.staged = p.staged || ranges_overlap(o, sx);
    }
    if (p.staged) {
        if (!conv->data || ranges_overlap(conv, sx) || ranges_overlap(conv, w) ||
            ranges_overlap(conv, lq) || ranges_overlap(conv, lk)) return false;
        if (ranges_overlap(conv, silu) && conv->data != silu->data) return false;
    }

    // O(1) use-count verified above: conv(1)==silu, vq(1)==lq, vk(1)==lk.
    // If silu has a 3rd consumer (use_silu == 3), locate VIEW(v) in the local window and confirm offset >= v_off.
    if (use_silu == 3) {
        const size_t v_off = (size_t) p.qk*sizeof(float);
        bool found_v = false;
        const int lim = std::min(g->n_nodes, n + 24);
        for (int i = n + 6; i < lim; ++i) {
            const ggml_tensor * x = g->nodes[i];
            if (x->src[0] == silu && x->op == GGML_OP_VIEW && x->view_offs >= v_off) {
                found_v = true;
                break;
            }
        }
        if (!found_v) return false;
    }
    return true;
}

static constexpr int GDN_CONV_2SRC = 1 << 23; // graph-compute lifetime, SSM_CONV anchor

struct gdn_2src_plan {
    ggml_tensor * concat = nullptr, * tail = nullptr, * cont = nullptr, * copy = nullptr;
    const ggml_tensor * old = nullptr, * cur = nullptr;
    const char * state = nullptr;
};

static bool gdn_2src_match(const ggml_cgraph * g, int n, const gdn_fuse_plan & p, gdn_2src_plan & a) {
    a.concat = const_cast<ggml_tensor *>(p.conv->src[0]);
    const auto * c = a.concat;
    if (p.S != 1 || p.nc != 4 || p.T < 1 || p.T > 4 || c->op != GGML_OP_CONCAT ||
        ggml_get_op_params_i32(c, 0) != 0 || !ggml_is_contiguous(c) ||
        (c->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
    a.old = c->src[0]; a.cur = c->src[1];
    if (!a.old || !a.cur || a.old->type != GGML_TYPE_F32 || a.cur->type != GGML_TYPE_F32 ||
        !a.old->data || !a.cur->data || !ggml_is_contiguous(a.old) ||
        a.old->ne[0] != 3 || a.old->ne[1] != p.nr || a.old->ne[2] != 1 || a.old->ne[3] != 1 ||
        a.cur->ne[0] != p.T || a.cur->ne[1] != p.nr || a.cur->ne[2] != 1 || a.cur->ne[3] != 1 ||
        a.cur->nb[0] % sizeof(float) || a.cur->nb[1] % sizeof(float)) return false;
    a.state = (const char *) a.old->data;
    const auto * rows = a.old->view_src;
    if (c->flags & GGML_CPU_TFLAG_CONV_FWD) {
        if (!rows || rows->op != GGML_OP_GET_ROWS || !rows->src[0] || !rows->src[1] ||
            !rows->src[1]->data || rows->src[1]->type != GGML_TYPE_I32) return false;
        const auto * cache = rows->src[0];
        const int32_t idx = *(const int32_t *) rows->src[1]->data;
        if (idx < 0 || idx >= cache->ne[1] || cache->ne[0] != 3*p.nr || !cache->data) return false;
        a.state = (const char *) cache->data + idx*cache->nb[1];
    }
    if (rows && rows->op == GGML_OP_GET_ROWS) {
        const auto * index = rows->src[1];
        if (!index || index->op != GGML_OP_NONE || !index->data) return false;
        for (int i = 0; i < n; ++i) {
            const auto * x = g->nodes[i];
            if (!ggml_op_is_empty(x->op) && x->data && ranges_overlap(x, index)) return false;
        }
    }
    int start = -1, cont_pos = -1, copy_pos = -1;
    // Enumerate all edges, including metadata aliases, rather than relying on a local window.
    for (int i = 0; i < g->n_nodes; ++i) {
        auto * x = g->nodes[i];
        if (x == c) start = i;
        for (auto * src : x->src) if (src == c && x != p.conv) {
            if (a.tail || x->op != GGML_OP_VIEW || x->view_src != c ||
                x->view_offs != p.T*sizeof(float) || x->ne[0] != 3 || x->ne[1] != p.nr ||
                x->ne[2] != 1 || x->ne[3] != 1 || x->nb[0] != sizeof(float) ||
                x->nb[1] != c->nb[1] || (x->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
            a.tail = x;
        }
        if (x->view_src == c && x != a.tail) return false;
    }
    if (start < 0 || start >= n || ggml_node_get_use_count(g, start) != (a.tail ? 2 : 1)) return false;
    if (a.tail) {
        for (int i = start + 1; i < g->n_nodes; ++i) {
            auto * x = g->nodes[i];
            if (x == a.tail && ggml_node_get_use_count(g, i) != 1) return false;
            for (auto * src : x->src) if (src == a.tail) {
                if (a.cont || x->op != GGML_OP_CONT || x->src[0] != a.tail ||
                    !ggml_is_contiguous(x) || (x->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
                a.cont = x; cont_pos = i;
            }
        }
        if (!a.cont) return false;
        for (int i = start + 1; i < g->n_nodes; ++i) {
            auto * x = g->nodes[i];
            if (x == a.cont && ggml_node_get_use_count(g, i) != 1) return false;
            for (auto * src : x->src) if (src == a.cont) {
                if (a.copy || x->op != GGML_OP_CPY || x->src[0] != a.cont || !x->src[1] ||
                    x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
                    ggml_nelements(x) != 3*p.nr || i >= n) return false;
                a.copy = x; copy_pos = i;
            }
        }
        if (!a.copy || a.copy->data != a.copy->src[1]->data) return false;
        // A gathered input must write back to the exact cache row it read.
        if (rows && rows->op == GGML_OP_GET_ROWS) {
            const auto * cache = rows->src[0];
            if (!cache || cache->type != GGML_TYPE_F32 || cache->nb[0] != sizeof(float) ||
                cache->ne[0] != 3*p.nr || !rows->src[1] || !rows->src[1]->data ||
                rows->src[1]->type != GGML_TYPE_I32 || ggml_nelements(rows->src[1]) != 1) return false;
            const int32_t idx = *(const int32_t *) rows->src[1]->data;
            if (idx < 0 || idx >= cache->ne[1] ||
                a.copy->data != (char *) cache->data + idx*cache->nb[1]) return false;
        } else if (a.copy->data != a.old->data) return false;
    }
    ggml_tensor state = *a.old;
    state.data = const_cast<char *>(a.state);
    const auto * w = p.conv->src[1];
    if (ranges_overlap(&state, a.cur) || ranges_overlap(w, &state) ||
        (a.copy && (ranges_overlap(a.copy, a.cur) || ranges_overlap(a.copy, w)))) return false;
    for (const auto * o : {p.conv, p.silu, p.lq, p.lk}) {
        if (!o->data || ranges_overlap(o, &state) || ranges_overlap(o, a.old) ||
            ranges_overlap(o, a.cur) || (a.copy && ranges_overlap(o, a.copy))) return false;
    }
    if (ranges_overlap(p.conv, c) || ranges_overlap(p.conv, p.conv->src[1]) ||
        ranges_overlap(p.conv, p.lq) || ranges_overlap(p.conv, p.lk) ||
        (ranges_overlap(p.conv, p.silu) && p.conv->data != p.silu->data)) return false;
    // Storage reused by later outputs is valid; older aliases cannot read an elided buffer.
    for (int i = start + 1; i < g->n_nodes; ++i) {
        const auto * x = g->nodes[i];
        for (const auto * src : x->src) {
            if (!src || !src->data || src == c || src == a.tail || src == a.cont) continue;
            if (!ranges_overlap(src, c) && (!a.cont || !ranges_overlap(src, a.cont))) continue;
            const auto * root = src->view_src ? src->view_src : src;
            const int boundary = a.cont && ranges_overlap(src, a.cont) ? cont_pos : start;
            int produced = -1;
            for (int j = i - 1; j > boundary; --j) if (g->nodes[j] == root) { produced = j; break; }
            if (produced < 0) return false;
        }
    }
    for (int i = start + 1; i < n; ++i) {
        const auto * x = g->nodes[i];
        if (x == a.tail || x == a.cont || x == a.copy || ggml_op_is_empty(x->op)) continue;
        if (x->data && (ranges_overlap(x, &state) || ranges_overlap(x, a.old) ||
                       ranges_overlap(x, a.cur) || (a.copy && ranges_overlap(x, a.copy)))) return false;
        for (const auto * src : x->src) {
            if (src && src->data && (ranges_overlap(src, c) ||
                (copy_pos >= 0 && i > copy_pos && ranges_overlap(src, a.copy)))) return false;
        }
    }
    return true;
}

extern "C" void ggml_cpu_gdn_conv_2src_setup(ggml_cgraph * g, int enable) {
    const char * env = getenv("GGML_CPU_GDN_CONV_2SRC");
    if (enable && (!gdn_fuse_enabled() || (env && env[0] && atoi(env) == 0))) return;
    for (int n = 0; n + 5 < g->n_nodes; ++n) {
        if (g->nodes[n]->op != GGML_OP_SSM_CONV ||
            (!enable && !(g->nodes[n]->flags & GDN_CONV_2SRC))) continue;
        gdn_fuse_plan p;
        gdn_2src_plan a;
        if (!gdn_fuse_match(g, n, ggml_node_get_use_count(g, n), ggml_node_get_use_count(g, n+1),
                ggml_node_get_use_count(g, n+2), ggml_node_get_use_count(g, n+4), p) || p.D > 512 ||
                !gdn_2src_match(g, n, p, a)) continue;
        if (!enable && !(a.concat->flags & GGML_CPU_TFLAG_CONV_SKIP)) continue;
        if (enable) {
            bool busy = false;
            for (int j = n; j <= n + 5; ++j) {
                busy |= (g->nodes[j]->flags & (GGML_CPU_TFLAG_CONV_SKIP |
                    GGML_CPU_TFLAG_HC_SKIP | GGML_CPU_TFLAG_HC_ANCHOR)) != 0;
            }
            for (const auto * x : {a.concat, a.cont, a.copy}) if (x) {
                busy |= (x->flags & (GGML_CPU_TFLAG_CONV_SKIP |
                    GGML_CPU_TFLAG_HC_SKIP | GGML_CPU_TFLAG_HC_ANCHOR)) != 0;
            }
            if (busy) continue;
        }
        if (enable) g->nodes[n]->flags |= GDN_CONV_2SRC;
        else g->nodes[n]->flags &= ~GDN_CONV_2SRC;
        for (auto * x : {a.concat, a.cont, a.copy}) if (x) {
            if (enable) x->flags |= GGML_CPU_TFLAG_CONV_SKIP;
            else x->flags &= ~GGML_CPU_TFLAG_CONV_SKIP;
        }
    }
}

static void gdn_2src_run(const gdn_fuse_plan & p, const gdn_2src_plan & a, const ggml_compute_params * params) {
    const int64_t dr = (p.nr + params->nth - 1)/params->nth;
    const int64_t first = dr*params->ith, last = std::min(first + dr, p.nr);
    for (int64_t ch = first; ch < last; ++ch) {
        float row[7];
        memcpy(row, a.state + ch*3*sizeof(float), 3*sizeof(float));
        for (int t = 0; t < p.T; ++t) {
            row[3+t] = *(const float *) ((const char *) a.cur->data + ch*a.cur->nb[1] + t*a.cur->nb[0]);
        }
        const float * w = (const float *) ((const char *) p.conv->src[1]->data + ch*p.conv->src[1]->nb[1]);
        for (int t = 0; t < p.T; ++t) {
            float v = 0.0f;
#if defined(__AVX512F__)
            if (ch - first < (last - first)/16*16) {
                v = row[t]*w[0];
                for (int k = 1; k < 4; ++k) v = fmaf(row[t+k], w[k], v);
            } else
#endif
            {
                // Match the unfused scalar remainder without contraction.
                for (int k = 0; k < 4; ++k) {
                    volatile float product = row[t+k]*w[k];
                    v += product;
                }
            }
            ((float *) p.conv->data)[t*p.nr + ch] = v;
        }
        // All old columns of this channel are local before the in-place tail write.
        if (a.copy) memcpy((char *) a.copy->data + ch*3*sizeof(float), row + p.T, 3*sizeof(float));
    }
    ggml_barrier(params->threadpool);
}

static inline void conv_range(const gdn_fuse_plan & p, int64_t s, int64_t t, int64_t ch0, int64_t n, float * out) {
    if (p.staged) {
        const float * src = (const float *) p.conv->data + (s*p.T + t)*p.nr + ch0;
        memcpy(out, src, n*sizeof(float));
        return;
    }
    const ggml_tensor * sx = p.conv->src[0]; const ggml_tensor * w = p.conv->src[1];
    const float * sp = (const float *) ((const char *) sx->data + s*sx->nb[2] + ch0*sx->nb[1]) + t;
    const float * cp = (const float *) ((const char *) w->data + ch0*w->nb[1]);
    const int nc = (int) p.nc; const int64_t ncs = p.ncs;
    if (nc == 4) {
        int64_t i = 0;
#if defined(__AVX512F__)
        if (n >= 16) {
            const __m512i idx_unperm = _mm512_set_epi32(
                15, 11, 7, 3, 14, 10, 6, 2, 13, 9, 5, 1, 12, 8, 4, 0);
            auto transpose4x4_zmm = [](__m512 z0, __m512 z1, __m512 z2, __m512 z3,
                                       __m512 & col0, __m512 & col1, __m512 & col2, __m512 & col3) {
                const __m512 t0 = _mm512_unpacklo_ps(z0, z1);
                const __m512 t1 = _mm512_unpackhi_ps(z0, z1);
                const __m512 t2 = _mm512_unpacklo_ps(z2, z3);
                const __m512 t3 = _mm512_unpackhi_ps(z2, z3);
                col0 = _mm512_shuffle_ps(t0, t2, 0x44);
                col1 = _mm512_shuffle_ps(t0, t2, 0xEE);
                col2 = _mm512_shuffle_ps(t1, t3, 0x44);
                col3 = _mm512_shuffle_ps(t1, t3, 0xEE);
            };
            auto load4_s = [&](int64_t base) -> __m512 {
                __m512 v = _mm512_castps128_ps512(_mm_loadu_ps(sp + (base + 0)*ncs));
                v = _mm512_insertf32x4(v, _mm_loadu_ps(sp + (base + 1)*ncs), 1);
                v = _mm512_insertf32x4(v, _mm_loadu_ps(sp + (base + 2)*ncs), 2);
                v = _mm512_insertf32x4(v, _mm_loadu_ps(sp + (base + 3)*ncs), 3);
                return v;
            };
            if (ncs == 4) {
                for (; i + 15 < n; i += 16) {
                    __m512 c0, c1, c2, c3, s0, s1, s2, s3;
                    transpose4x4_zmm(
                        _mm512_loadu_ps(cp + (i +  0)*4), _mm512_loadu_ps(cp + (i +  4)*4),
                        _mm512_loadu_ps(cp + (i +  8)*4), _mm512_loadu_ps(cp + (i + 12)*4),
                        c0, c1, c2, c3);
                    transpose4x4_zmm(
                        _mm512_loadu_ps(sp + (i +  0)*4), _mm512_loadu_ps(sp + (i +  4)*4),
                        _mm512_loadu_ps(sp + (i +  8)*4), _mm512_loadu_ps(sp + (i + 12)*4),
                        s0, s1, s2, s3);
                    __m512 acc = _mm512_mul_ps(s0, c0);
                    acc = _mm512_fmadd_ps(s1, c1, acc);
                    acc = _mm512_fmadd_ps(s2, c2, acc);
                    acc = _mm512_fmadd_ps(s3, c3, acc);
                    _mm512_storeu_ps(out + i, _mm512_permutexvar_ps(idx_unperm, acc));
                }
            } else {
                for (; i + 15 < n; i += 16) {
                    __m512 c0, c1, c2, c3, s0, s1, s2, s3;
                    transpose4x4_zmm(
                        _mm512_loadu_ps(cp + (i +  0)*4), _mm512_loadu_ps(cp + (i +  4)*4),
                        _mm512_loadu_ps(cp + (i +  8)*4), _mm512_loadu_ps(cp + (i + 12)*4),
                        c0, c1, c2, c3);
                    transpose4x4_zmm(
                        load4_s(i + 0), load4_s(i + 4), load4_s(i + 8), load4_s(i + 12),
                        s0, s1, s2, s3);
                    __m512 acc = _mm512_mul_ps(s0, c0);
                    acc = _mm512_fmadd_ps(s1, c1, acc);
                    acc = _mm512_fmadd_ps(s2, c2, acc);
                    acc = _mm512_fmadd_ps(s3, c3, acc);
                    _mm512_storeu_ps(out + i, _mm512_permutexvar_ps(idx_unperm, acc));
                }
            }
        }
#endif
        for (; i < n; ++i) {
            const float * si = sp + i*ncs;
            const float * ci = cp + i*4;
            out[i] = ((si[0]*ci[0] + si[1]*ci[1]) + si[2]*ci[2]) + si[3]*ci[3];
        }
    } else {
        for (int64_t i = 0; i < n; ++i) {
            float sumf = 0.0f;
            for (int k = 0; k < nc; ++k) {
                sumf += sp[k + i*ncs] * cp[k + i*nc];
            }
            out[i] = sumf;
        }
    }
}

#if defined(__AVX512F__)
static void conv_range_t4(const gdn_fuse_plan & p, int64_t s, int64_t t, int64_t ch0, int64_t n, float out[4][512]) {
    const ggml_tensor * sx = p.conv->src[0]; const ggml_tensor * w = p.conv->src[1];
    const float * sp = (const float *) ((const char *) sx->data + s*sx->nb[2] + ch0*sx->nb[1]) + t;
    const float * cp = (const float *) ((const char *) w->data + ch0*w->nb[1]);
    const __m512i idx = _mm512_set_epi32(15, 11, 7, 3, 14, 10, 6, 2, 13, 9, 5, 1, 12, 8, 4, 0);
    auto transpose = [](__m512 z0, __m512 z1, __m512 z2, __m512 z3,
                        __m512 & c0, __m512 & c1, __m512 & c2, __m512 & c3) {
        const __m512 a = _mm512_unpacklo_ps(z0, z1), b = _mm512_unpackhi_ps(z0, z1);
        const __m512 c = _mm512_unpacklo_ps(z2, z3), d = _mm512_unpackhi_ps(z2, z3);
        c0 = _mm512_shuffle_ps(a, c, 0x44); c1 = _mm512_shuffle_ps(a, c, 0xEE);
        c2 = _mm512_shuffle_ps(b, d, 0x44); c3 = _mm512_shuffle_ps(b, d, 0xEE);
    };
    const bool last = t + 7 >= p.ncs;
    auto load4 = [&](int64_t base, int offset) -> __m512 {
        auto load = [&](int64_t channel) -> __m128 {
            const float * src = sp + channel*p.ncs + offset;
            return offset == 4 && last ? _mm_maskz_loadu_ps(7, src) : _mm_loadu_ps(src);
        };
        __m512 v = _mm512_castps128_ps512(load(base));
        v = _mm512_insertf32x4(v, load(base + 1), 1);
        v = _mm512_insertf32x4(v, load(base + 2), 2);
        return _mm512_insertf32x4(v, load(base + 3), 3);
    };
    int64_t i = 0;
    for (; i + 15 < n; i += 16) {
        __m512 c0, c1, c2, c3, s0, s1, s2, s3, s4, s5, s6, unused;
        transpose(_mm512_loadu_ps(cp + (i + 0)*4), _mm512_loadu_ps(cp + (i + 4)*4),
                  _mm512_loadu_ps(cp + (i + 8)*4), _mm512_loadu_ps(cp + (i + 12)*4), c0, c1, c2, c3);
        transpose(load4(i, 0), load4(i + 4, 0), load4(i + 8, 0), load4(i + 12, 0), s0, s1, s2, s3);
        transpose(load4(i, 4), load4(i + 4, 4), load4(i + 8, 4), load4(i + 12, 4), s4, s5, s6, unused);
        auto store = [&](int k, __m512 a, __m512 b, __m512 c, __m512 d) {
            __m512 acc = _mm512_mul_ps(a, c0);
            acc = _mm512_fmadd_ps(b, c1, acc);
            acc = _mm512_fmadd_ps(c, c2, acc);
            acc = _mm512_fmadd_ps(d, c3, acc);
            _mm512_storeu_ps(out[k] + i, _mm512_permutexvar_ps(idx, acc));
        };
        store(0, s0, s1, s2, s3); store(1, s1, s2, s3, s4);
        store(2, s2, s3, s4, s5); store(3, s3, s4, s5, s6);
    }
    for (int k = 0; k < 4; ++k) {
        for (int64_t j = i; j < n; ++j) {
            const float * si = sp + j*p.ncs + k; const float * ci = cp + j*4;
            out[k][j] = ((si[0]*ci[0] + si[1]*ci[1]) + si[2]*ci[2]) + si[3]*ci[3];
        }
    }
}
#endif

static void gdn_fuse_run(const gdn_fuse_plan & p, const ggml_compute_params * params, bool ready = false) {
    const int ith = params->ith, nth = params->nth;
    if (p.staged && !ready) {
        ggml_compute_forward_ssm_conv(params, const_cast<ggml_tensor *>(p.conv));
        // All input reads must finish before the normalization outputs reuse its storage.
        ggml_barrier(params->threadpool);
    }
    const int64_t H = p.Hq + p.Hk;
    const int64_t per = H + p.nvc;
    bool tiled = false;
#if defined(__AVX512F__)
    static std::atomic<int> t4_flag{-1};
    int t4 = t4_flag.load(std::memory_order_relaxed);
    if (t4 < 0) {
        const char * e = getenv("GGML_CPU_GDN_CONV_T4");
        t4 = (e == nullptr || strcmp(e, "0") != 0);
        t4_flag.store(t4, std::memory_order_relaxed);
    }
    tiled = !p.staged && p.nc == 4 && p.T >= 4 && t4;
#endif
    const int64_t blocks = tiled ? (p.T + 3)/4 : p.T;
    const int64_t total = p.S*blocks*per;
    alignas(64) float raw4[4][512]; // D <= 512 (guarded), CHUNK <= 512
    alignas(64) float act[512];
    const bool d_fits = p.D <= 512;
    for (int64_t it = ith; it < total; it += nth) {
        const int64_t st = it / per, r = it % per;
        const int64_t s = st / blocks;
        const int64_t t0 = (st % blocks)*(tiled ? 4 : 1);
        const int64_t count = tiled ? std::min<int64_t>(4, p.T - t0) : 1;
        const int64_t ch0_tile = r < H ? r*p.D : p.qk + (r - H)*CHUNK;
        const int64_t n_tile = r < H ? p.D : std::min<int64_t>(CHUNK, p.nr - ch0_tile);
#if defined(__AVX512F__)
        if (tiled && count == 4) conv_range_t4(p, s, t0, ch0_tile, n_tile, raw4);
#endif
        for (int64_t tt = 0; tt < count; ++tt) {
            const int64_t t = t0 + tt;
            float * raw = raw4[tt];
            if (r < H) {
                if (!d_fits) { // cannot happen: guarded in try_fuse
                    continue;
                }
                const bool isq = r < p.Hq;
                const int64_t h = isq ? r : r - p.Hq;
                const int64_t ch0 = r*p.D; // q heads then k heads are contiguous channel blocks
                if (!tiled || count != 4) conv_range(p, s, t, ch0, p.D, raw);
                ggml_vec_silu_f32((int) p.D, act, raw);
                ggml_float sum = 0.0;
                int64_t i = 0;
    #if defined(__AVX512F__)
                __m512 vsum = _mm512_setzero_ps();
                for (; i + 15 < p.D; i += 16) {
                    const __m512 va = _mm512_load_ps(act + i);
                    vsum = _mm512_fmadd_ps(va, va, vsum);
                }
                sum = (ggml_float) _mm512_reduce_add_ps(vsum);
    #endif
                for (; i < p.D; ++i) sum += (ggml_float)(act[i]*act[i]);
                const float eps = isq ? p.eps_q : p.eps_k;
                const float scale = 1.0f/fmaxf(sqrtf(sum), eps);
                const ggml_tensor * dst = isq ? p.lq : p.lk;
                const int64_t Hn = isq ? p.Hq : p.Hk;
                float * y = (float *) dst->data + ((s*p.T + t)*Hn + h)*p.D;
                i = 0;
    #if defined(__AVX512F__)
                const __m512 vscale = _mm512_set1_ps(scale);
                for (; i + 15 < p.D; i += 16) {
                    _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_load_ps(act + i), vscale));
                }
    #endif
                for (; i < p.D; ++i) y[i] = act[i]*scale;
            } else {
                const int64_t c = r - H;
                const int64_t ch0 = p.qk + c*CHUNK;
                const int64_t n = std::min<int64_t>(CHUNK, p.nr - ch0);
                if (!tiled || count != 4) conv_range(p, s, t, ch0, n, raw);
                float * y = (float *) p.silu->data + (s*p.T + t)*p.nr + ch0;
                ggml_vec_silu_f32((int) n, y, raw);
            }
        }
    }
}

extern "C" int ggml_cpu_try_fuse_gdn_conv_l2(
        const struct ggml_compute_params * params,
        const struct ggml_cgraph * cgraph,
        int node_n,
        int use_conv,
        int use_silu,
        int use_vq,
        int use_vk) {
    if (!gdn_fuse_enabled() || params->use_ref) return 0;
    gdn_fuse_plan p;
    if (!gdn_fuse_match(cgraph, node_n, use_conv, use_silu, use_vq, use_vk, p) || p.D > 512) return 0;
    if (params->ith == 0 && getenv("GGML_CPU_GDN_CONV_L2_FUSE_VERBOSE") != nullptr &&
        g_gdn_fuse_logged.exchange(1) == 0) {
        fprintf(stderr, "[gdn-conv-l2-fuse] fused: nr=%lld T=%lld S=%lld D=%lld Hq=%lld Hk=%lld nc=%lld\n",
                (long long) p.nr, (long long) p.T, (long long) p.S, (long long) p.D,
                (long long) p.Hq, (long long) p.Hk, (long long) p.nc);
    }
    const bool two = (p.conv->flags & GDN_CONV_2SRC) != 0;
    if (two) {
        // Setup already validated every consumer and alias before marking CONCAT.
        gdn_2src_plan a;
        a.concat = const_cast<ggml_tensor *>(p.conv->src[0]);
        a.old = a.concat->src[0]; a.cur = a.concat->src[1];
        a.state = (const char *) a.old->data;
        if (a.concat->flags & GGML_CPU_TFLAG_CONV_FWD) {
            const auto * rows = a.old->view_src;
            const auto * cache = rows->src[0];
            a.state = (const char *) cache->data + *(const int32_t *) rows->src[1]->data*cache->nb[1];
        }
        for (int i = node_n - 1; i >= 0 && cgraph->nodes[i] != a.concat; --i) {
            auto * x = cgraph->nodes[i];
            if (x->op == GGML_OP_CPY && x->src[0] && x->src[0]->op == GGML_OP_CONT &&
                x->src[0]->src[0] && x->src[0]->src[0]->src[0] == a.concat) a.copy = x;
        }
        gdn_2src_run(p, a, params);
        p.staged = true;
    }
    gdn_fuse_run(p, params, two);
    return 5;
}
