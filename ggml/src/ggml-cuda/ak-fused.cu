#include "ak-fused.cuh"
#include "cpy-utils.cuh"
#include "unary.cuh"
#include "ggml-impl.h"

#include <cstdlib>
#include <cstring>
#include <atomic>
#include <vector>

// ---------------------------------------------------------------------------------------------
// switches
// ---------------------------------------------------------------------------------------------

static bool ak_env_enabled(const char * name) {
    const char * v = getenv(name);
    return v == nullptr || atoi(v) != 0; // default ON, "0" disables
}

// C7: AK-ASM-H14 was DROPPED at its gate; it stays compiled but default OFF (GGML_CUDA_AK_H14=1 opts in).
static bool ak_env_opt_in(const char * name) {
    const char * v = getenv(name);
    return v != nullptr && atoi(v) != 0;
}

static void ak_log_once(std::atomic<bool> & flag, const char * what, const ggml_tensor * t) {
    static const bool do_log = getenv("GGML_CUDA_AK_FUSE_LOG") != nullptr && atoi(getenv("GGML_CUDA_AK_FUSE_LOG")) != 0;
    if (do_log && !flag.exchange(true)) {
        GGML_LOG_INFO("ggml_cuda_ak: %s fused (first hit at node %s)\n", what, t->name);
        fprintf(stderr, "ggml_cuda_ak: %s fused (first hit at node %s)\n", what, t->name);
    }
}

// ---------------------------------------------------------------------------------------------
// H14: rms_norm * w -> rope [-> set_rows]
// ---------------------------------------------------------------------------------------------

struct ak_rope_corr_dims { float v[2]; };
struct ak_mrope_sections { int v[4]; };

// verbatim copy of rope.cu rope_yarn_ramp / rope_yarn<forward=true> so results match the unfused rope
static __device__ float ak_rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / max(0.001f, high - low);
    return 1.0f - min(1.0f, max(0.0f, y));
}

static __device__ void ak_rope_yarn(
        const float theta_extrap, const float freq_scale, const ak_rope_corr_dims corr_dims, const int64_t i0, const float ext_factor,
        float mscale, float & cos_theta, float & sin_theta) {
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = ak_rope_yarn_ramp(corr_dims.v[0], corr_dims.v[1], i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    cos_theta = cosf(theta) * mscale;
    sin_theta = sinf(theta) * mscale;
}

enum ak_rope_kind { AK_ROPE_NORM = 0, AK_ROPE_NEOX = 1, AK_ROPE_MROPE = 2, AK_ROPE_IMROPE = 3 };
enum ak_out_kind  { AK_OUT_F32 = 0, AK_OUT_SR_F32 = 1, AK_OUT_SR_F16 = 2, AK_OUT_SR_Q8_0 = 3 };

struct ak_h14_params {
    const float * x;
    int64_t s01, s02, s03;   // x strides (elements)
    int ne0, ne1, ne2;       // head dim, heads, tokens
    const float * w;
    float eps;

    void * dst;
    int64_t s1, s2, s3;      // rope dst strides (elements, F32 out)
    const int64_t * row_idx; // set_rows
    int64_t row_bytes;       // set_rows nb[1]

    int kind;
    int n_dims;
    const int32_t * pos;
    float freq_scale, ext_factor, attn_factor, theta_scale;
    ak_rope_corr_dims corr_dims;
    const float * freq_factors;
    ak_mrope_sections sections;
};

template <int out_kind>
static __global__ void ak_h14_rms_rope_kernel(const ak_h14_params p) {
    extern __shared__ float ak_smem[]; // ne0 floats of rotated output + 32 reduce slots
    float * buf   = ak_smem;
    float * s_red = ak_smem + p.ne0;

    const int row = blockIdx.x;
    const int i1  = row % p.ne1;
    const int i2  = (row / p.ne1) % p.ne2;
    const int i3  = row / (p.ne1 * p.ne2);
    const int tid = threadIdx.x;

    const float * x = p.x + i1*p.s01 + i2*p.s02 + i3*p.s03;

    float sumsq = 0.0f;
    for (int c = tid; c < p.ne0; c += blockDim.x) {
        const float v = x[c];
        sumsq += v*v;
    }
    sumsq = block_reduce<block_reduce_method::SUM>(sumsq, s_red);
    const float scale = rsqrtf(sumsq / p.ne0 + p.eps);

    // normalized + weighted value, same op order as rms_norm (scale*x) then mul (*w)
    auto nv = [&](int e) -> float { return (scale * x[e]) * p.w[e]; };

    const int n_half = p.ne0 / 2;
    for (int q = tid; q < n_half; q += blockDim.x) {
        const int i0 = 2*q;
        int ea, eb;
        if (p.kind == AK_ROPE_NORM) {
            ea = i0; eb = i0 + 1;
        } else {
            ea = q;  eb = q + p.n_dims/2;
        }
        if (i0 >= p.n_dims) {
            buf[i0 + 0] = nv(i0 + 0);
            buf[i0 + 1] = nv(i0 + 1);
            continue;
        }

        float theta_base;
        if (p.kind == AK_ROPE_NORM || p.kind == AK_ROPE_NEOX) {
            theta_base = p.pos[i2]*powf(p.theta_scale, i0/2.0f);
        } else {
            const int sect_dims = p.sections.v[0] + p.sections.v[1] + p.sections.v[2] + p.sections.v[3];
            const int sec_w     = p.sections.v[1] + p.sections.v[0];
            const int sector    = (i0 / 2) % sect_dims;
            const int ne02      = p.ne2;
            theta_base = 0.0f;
            if (p.kind == AK_ROPE_IMROPE) {
                if (sector % 3 == 1 && sector < 3 * p.sections.v[1]) {
                    theta_base = p.pos[i2 + ne02 * 1] * powf(p.theta_scale, i0 / 2.0f);
                } else if (sector % 3 == 2 && sector < 3 * p.sections.v[2]) {
                    theta_base = p.pos[i2 + ne02 * 2] * powf(p.theta_scale, i0 / 2.0f);
                } else if (sector % 3 == 0 && sector < 3 * p.sections.v[0]) {
                    theta_base = p.pos[i2] * powf(p.theta_scale, i0 / 2.0f);
                } else {
                    theta_base = p.pos[i2 + ne02 * 3] * powf(p.theta_scale, i0 / 2.0f);
                }
            } else {
                if (sector < p.sections.v[0]) {
                    theta_base = p.pos[i2] * powf(p.theta_scale, i0 / 2.0f);
                } else if (sector >= p.sections.v[0] && sector < sec_w) {
                    theta_base = p.pos[i2 + ne02 * 1] * powf(p.theta_scale, i0 / 2.0f);
                } else if (sector >= sec_w && sector < sec_w + p.sections.v[2]) {
                    theta_base = p.pos[i2 + ne02 * 2] * powf(p.theta_scale, i0 / 2.0f);
                } else if (sector >= sec_w + p.sections.v[2]) {
                    theta_base = p.pos[i2 + ne02 * 3] * powf(p.theta_scale, i0 / 2.0f);
                }
            }
        }
        const float freq_factor = p.freq_factors ? p.freq_factors[i0/2] : 1.0f;

        float cos_theta, sin_theta;
        ak_rope_yarn(theta_base/freq_factor, p.freq_scale, p.corr_dims, i0, p.ext_factor, p.attn_factor, cos_theta, sin_theta);

        const float x0 = nv(ea);
        const float x1 = nv(eb);
        buf[ea] = x0*cos_theta - x1*sin_theta;
        buf[eb] = x0*sin_theta + x1*cos_theta;
    }
    __syncthreads();

    if constexpr (out_kind == AK_OUT_F32) {
        float * d = (float *) p.dst + i1*p.s1 + i2*p.s2 + i3*p.s3;
        for (int c = tid; c < p.ne0; c += blockDim.x) {
            d[c] = buf[c];
        }
    } else {
        char * rowp = (char *) p.dst + p.row_idx[i2]*p.row_bytes;
        if constexpr (out_kind == AK_OUT_SR_F32) {
            float * d = (float *) rowp + (int64_t) i1*p.ne0;
            for (int c = tid; c < p.ne0; c += blockDim.x) {
                d[c] = buf[c];
            }
        } else if constexpr (out_kind == AK_OUT_SR_F16) {
            half * d = (half *) rowp + (int64_t) i1*p.ne0;
            for (int c = tid; c < p.ne0; c += blockDim.x) {
                d[c] = __float2half(buf[c]);
            }
        } else {
            block_q8_0 * d = (block_q8_0 *) rowp + (int64_t) i1*(p.ne0/QK8_0);
            for (int b = tid; b < p.ne0/QK8_0; b += blockDim.x) {
                quantize_f32_q8_0_block(buf + b*QK8_0, d + b);
            }
        }
    }
}

int ggml_cuda_ak_h14_try(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    static const bool enabled = ak_env_opt_in("GGML_CUDA_AK_H14");
    static std::atomic<bool> logged_sr{false}, logged_rope{false};
    if (!enabled || i + 2 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * rms  = cgraph->nodes[i];
    ggml_tensor * mul  = cgraph->nodes[i + 1];
    ggml_tensor * rope = cgraph->nodes[i + 2];
    if (rms->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return 0;
    }

    ggml_tensor * view = nullptr;
    ggml_tensor * sr   = nullptr;
    if (i + 4 < cgraph->n_nodes && cgraph->nodes[i + 3]->op == GGML_OP_VIEW && cgraph->nodes[i + 4]->op == GGML_OP_SET_ROWS) {
        view = cgraph->nodes[i + 3];
        sr   = cgraph->nodes[i + 4];
        if (view->view_src != rope || sr->src[0] != view ||
                !ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, { i + 4 })) {
            view = nullptr;
            sr   = nullptr;
        }
    }
    if (!sr && !ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, { i + 2 })) {
        return 0;
    }

    const ggml_tensor * x = rms->src[0];
    if (mul->src[0] != rms) {
        return 0;
    }
    const ggml_tensor * w = mul->src[1];
    if (x->type != GGML_TYPE_F32 || rms->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32 ||
        w->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || !ggml_is_contiguous(w) || ggml_nelements(w) != x->ne[0] ||
        rope->src[0] != mul || rope->src[1]->type != GGML_TYPE_I32 || !ggml_are_same_shape(x, rope)) {
        return 0;
    }
    if (rope->src[2] && (rope->src[2]->type != GGML_TYPE_F32 || !ggml_is_contiguous(rope->src[2]))) {
        return 0;
    }

    const int ne0 = x->ne[0];
    if (ne0 % 2 != 0 || ne0 > 2048) {
        return 0;
    }

    const int32_t * op = (const int32_t *) rope->op_params;
    const int n_dims     = op[1];
    const int mode       = op[2];
    const int n_ctx_orig = op[4];
    int kind;
    if (mode == GGML_ROPE_TYPE_NORMAL) {
        kind = AK_ROPE_NORM;
    } else if (mode == GGML_ROPE_TYPE_NEOX) {
        kind = AK_ROPE_NEOX;
    } else if (mode == GGML_ROPE_TYPE_MROPE) {
        kind = AK_ROPE_MROPE;
    } else if (mode == GGML_ROPE_TYPE_IMROPE) {
        kind = AK_ROPE_IMROPE;
    } else {
        return 0; // vision / unknown
    }
    if (n_dims > ne0 || n_dims % 2 != 0) {
        return 0;
    }

    int out_kind = AK_OUT_F32;
    if (sr) {
        if (x->ne[3] != 1 || !ggml_is_contiguous(view) || view->ne[0] != (int64_t) ne0 * x->ne[1] ||
            sr->src[1]->type != GGML_TYPE_I64 || !ggml_is_contiguous(sr->src[1]) || sr->src[1]->ne[0] != x->ne[2] ||
            ggml_nelements(sr->src[1]) != x->ne[2] || sr->ne[0] != view->ne[0]) {
            return 0;
        }
        if (sr->type == GGML_TYPE_F32) {
            out_kind = AK_OUT_SR_F32;
        } else if (sr->type == GGML_TYPE_F16) {
            out_kind = AK_OUT_SR_F16;
        } else if (sr->type == GGML_TYPE_Q8_0 && ne0 % QK8_0 == 0) {
            out_kind = AK_OUT_SR_Q8_0;
        } else {
            return 0;
        }
    } else if (rope->nb[0] != sizeof(float)) {
        return 0;
    }

    ak_h14_params p{};
    p.x   = (const float *) x->data;
    p.s01 = x->nb[1] / sizeof(float);
    p.s02 = x->nb[2] / sizeof(float);
    p.s03 = x->nb[3] / sizeof(float);
    p.ne0 = ne0;
    p.ne1 = x->ne[1];
    p.ne2 = x->ne[2];
    p.w   = (const float *) w->data;
    memcpy(&p.eps, rms->op_params, sizeof(float));

    if (sr) {
        p.dst       = sr->data;
        p.row_idx   = (const int64_t *) sr->src[1]->data;
        p.row_bytes = sr->nb[1];
    } else {
        p.dst = rope->data;
        p.s1  = rope->nb[1] / sizeof(float);
        p.s2  = rope->nb[2] / sizeof(float);
        p.s3  = rope->nb[3] / sizeof(float);
    }

    float freq_base, beta_fast, beta_slow;
    memcpy(&freq_base,     op +  5, sizeof(float));
    memcpy(&p.freq_scale,  op +  6, sizeof(float));
    memcpy(&p.ext_factor,  op +  7, sizeof(float));
    memcpy(&p.attn_factor, op +  8, sizeof(float));
    memcpy(&beta_fast,     op +  9, sizeof(float));
    memcpy(&beta_slow,     op + 10, sizeof(float));
    memcpy(&p.sections.v,  op + 11, sizeof(int)*4);
    if ((kind == AK_ROPE_MROPE || kind == AK_ROPE_IMROPE) &&
            p.sections.v[0] + p.sections.v[1] + p.sections.v[2] + p.sections.v[3] <= 0) {
        return 0;
    }
    p.kind         = kind;
    p.n_dims       = n_dims;
    p.pos          = (const int32_t *) rope->src[1]->data;
    p.theta_scale  = powf(freq_base, -2.0f / n_dims);
    p.freq_factors = rope->src[2] ? (const float *) rope->src[2]->data : nullptr;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, p.corr_dims.v);

    const int warp = ggml_cuda_info().devices[ctx.device].warp_size;
    int bs = ((ne0/2 + warp - 1) / warp) * warp;
    bs = std::min(bs, 1024);
    const int64_t nrows = ggml_nrows(x);
    const size_t  smem  = (ne0 + 32) * sizeof(float);
    cudaStream_t  st    = ctx.stream();

    switch (out_kind) {
        case AK_OUT_F32:     ak_h14_rms_rope_kernel<AK_OUT_F32>    <<<nrows, bs, smem, st>>>(p); break;
        case AK_OUT_SR_F32:  ak_h14_rms_rope_kernel<AK_OUT_SR_F32> <<<nrows, bs, smem, st>>>(p); break;
        case AK_OUT_SR_F16:  ak_h14_rms_rope_kernel<AK_OUT_SR_F16> <<<nrows, bs, smem, st>>>(p); break;
        case AK_OUT_SR_Q8_0: ak_h14_rms_rope_kernel<AK_OUT_SR_Q8_0><<<nrows, bs, smem, st>>>(p); break;
    }
    CUDA_CHECK(cudaGetLastError());

    if (sr) {
        ak_log_once(logged_sr, "H14 rms_norm+mul+rope+set_rows", sr);
        return 4;
    }
    ak_log_once(logged_rope, "H14 rms_norm+mul+rope", rope);
    return 2;
}

// ---------------------------------------------------------------------------------------------
// H15: concat + conv-state cpy(s) + ssm_conv + silu + l2_norm(q) + l2_norm(k)
// ---------------------------------------------------------------------------------------------

#define AK_H15_MAX_SLOTS 8
#define AK_H15_MAX_DCONV 8
#define AK_H15_MAX_GAP   48

static thread_local const ggml_tensor * ak_h15_pending_conv   = nullptr;
static thread_local const ggml_cgraph * ak_h15_pending_cgraph = nullptr;

struct ak_h15_params {
    const char * s0; int64_t s0_nb0, s0_nb1, s0_nb2; // conv states  [dconv-1, C, ns]
    const char * s1; int64_t s1_nb0, s1_nb1, s1_nb2; // qkv^T       [nt, C, ns]
    const float * w; int64_t w_s1;                   // weight [dconv, C], row stride (elements)
    float * silu;                                    // [C, nt, ns] contiguous
    float * l2q; int q_off, nq; float eps_q;         // channel offset, heads
    float * l2k; int k_off, nk; float eps_k;
    int C, nt, dconv;
    int n_slots;
    int sidx[AK_H15_MAX_SLOTS];
    float * sdst[AK_H15_MAX_SLOTS];
    int64_t sdst_nb1[AK_H15_MAX_SLOTS];               // bytes
};

static __global__ void ak_h15_conv_fused_kernel(const ak_h15_params p) {
    __shared__ float s_red[32];
    const int hk  = blockDim.x;
    const int tid = threadIdx.x;
    const int c   = blockIdx.x*hk + tid;
    const int t   = blockIdx.y;
    const int s   = blockIdx.z;
    const int nst = p.dconv - 1;

    auto X = [&](int idx) -> float {
        if (idx < nst) {
            return *(const float *) (p.s0 + idx*p.s0_nb0 + c*p.s0_nb1 + s*p.s0_nb2);
        }
        return *(const float *) (p.s1 + (idx - nst)*p.s1_nb0 + c*p.s1_nb1 + s*p.s1_nb2);
    };

    const float * w = p.w + (int64_t) c*p.w_s1;
    float sumf = 0.0f;
    for (int j = 0; j < p.dconv; ++j) {
        sumf += X(t + j) * w[j];
    }
    const float y = ggml_cuda_op_silu_single(sumf);
    p.silu[((int64_t) s*p.nt + t)*p.C + c] = y;

    // conv-state snapshot(s): done once per (channel, seq)
    if (t == 0) {
        for (int k = 0; k < p.n_slots; ++k) {
            float * d = (float *) ((char *) p.sdst[k] + s*p.sdst_nb1[k]) + (int64_t) c*nst;
            for (int j = 0; j < nst; ++j) {
                d[j] = X(p.sidx[k] + j);
            }
        }
    }

    // q / k l2 norm: block is exactly one head (uniform branch per block)
    const int c0 = blockIdx.x*hk;
    float * out = nullptr; float eps = 0.0f; int h = 0; int nh = 0;
    if (c0 >= p.q_off && c0 < p.q_off + p.nq*hk) {
        out = p.l2q; eps = p.eps_q; h = (c0 - p.q_off)/hk; nh = p.nq;
    } else if (c0 >= p.k_off && c0 < p.k_off + p.nk*hk) {
        out = p.l2k; eps = p.eps_k; h = (c0 - p.k_off)/hk; nh = p.nk;
    }
    if (out) {
        const float ss    = block_reduce<block_reduce_method::SUM>(y*y, s_red);
        const float scale = rsqrtf(fmaxf(ss, eps * eps));
        out[(((int64_t) s*p.nt + t)*nh + h)*hk + tid] = scale * y;
    }
}

static bool ak_h15_l2_view_ok(const ggml_tensor * view, const ggml_tensor * l2, const ggml_tensor * silu,
                              int64_t & off_ch, int64_t & hk) {
    if (view->view_src != silu || view->type != GGML_TYPE_F32 || view->nb[0] != sizeof(float) ||
        view->nb[1] != (size_t) view->ne[0]*sizeof(float) || view->nb[2] != silu->nb[1] || view->nb[3] != silu->nb[2] ||
        view->ne[2] != silu->ne[1] || view->ne[3] != silu->ne[2] || view->view_offs % (view->ne[0]*sizeof(float)) != 0) {
        return false;
    }
    if (l2->src[0] != view || l2->type != GGML_TYPE_F32 || !ggml_is_contiguous(l2) || !ggml_are_same_shape(l2, view)) {
        return false;
    }
    hk     = view->ne[0];
    off_ch = view->view_offs / sizeof(float);
    return off_ch + view->ne[1]*hk <= silu->ne[0];
}

// GGML_CUDA_AK_FUSE_DEBUG=1: log why H15 did not take a CONCAT it started matching (first 32 rejects per process).
// Reject ids are numbered in source order inside ggml_cuda_ak_h15_try.
static int ak_h15_reject(int id, const ggml_tensor * concat) {
    static const bool dbg = getenv("GGML_CUDA_AK_FUSE_DEBUG") != nullptr && atoi(getenv("GGML_CUDA_AK_FUSE_DEBUG")) != 0;
    static std::atomic<int> n{0};
    if (dbg && n.fetch_add(1) < 32) {
        GGML_LOG_INFO("ggml_cuda_ak: H15 reject %d at %s\n", id, concat->name);
    }
    return 0;
}

int ggml_cuda_ak_h15_try(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    // C19: default OFF (Q38FN GPU greedy loops past position 256 with H15 on, ak-c10-fusion-bisect-20261122 on C12;
    // kernel-champion-and-promotion.md:C19-AK-H15-DEFAULT-OFF-AND-FIX). GGML_CUDA_AK_H15=1 opts in.
    static const bool enabled = ak_env_opt_in("GGML_CUDA_AK_H15");
    static std::atomic<bool> logged{false};
    if (!enabled) {
        return 0;
    }
    // the fused kernel already ran at the CONCAT position: skip the tail it computed
    // (SSM_CONV, SILU, VIEW, L2_NORM, VIEW, L2_NORM)
    if (cgraph->nodes[i]->op == GGML_OP_SSM_CONV) {
        if (ak_h15_pending_cgraph == cgraph && ak_h15_pending_conv == cgraph->nodes[i]) {
            ak_h15_pending_conv   = nullptr;
            ak_h15_pending_cgraph = nullptr;
            return 5;
        }
        return 0;
    }

    ggml_tensor * concat = cgraph->nodes[i];
    if (concat->op != GGML_OP_CONCAT || ggml_get_op_params_i32(concat, 0) != 0 || concat->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(concat) || concat->ne[3] != 1) {
        return 0;
    }

    int idxs[32];
    ggml_op ops[32];
    int outs[32];
    int n = 0, n_out = 0;
    idxs[n] = i; ops[n++] = GGML_OP_CONCAT;

    // each conv-state snapshot is VIEW(concat) [-> CONT] -> VIEW(state buffer) -> CPY
    // (qwen35/qwen35moe/qwen3next: no CONT; qwen4exp/Q38FN: ggml_cont(tail))
    ggml_tensor * cpys[AK_H15_MAX_SLOTS];
    ggml_tensor * tails[AK_H15_MAX_SLOTS];
    int K = 0;
    int j = i + 1;
    while (K < AK_H15_MAX_SLOTS && j + 2 < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_VIEW) {
        ggml_tensor * tail = cgraph->nodes[j];
        if (tail->view_src != concat) {
            break;
        }
        const bool has_cont = cgraph->nodes[j + 1]->op == GGML_OP_CONT;
        const int  o        = has_cont ? 1 : 0;
        if (j + 2 + o >= cgraph->n_nodes || cgraph->nodes[j + 1 + o]->op != GGML_OP_VIEW || cgraph->nodes[j + 2 + o]->op != GGML_OP_CPY) {
            break;
        }
        ggml_tensor * cpy = cgraph->nodes[j + 2 + o];
        ggml_tensor * csrc = has_cont ? cgraph->nodes[j + 1] : tail;
        if ((has_cont && csrc->src[0] != tail) || cpy->src[0] != csrc || cpy->src[1] != cgraph->nodes[j + 1 + o] ||
                n + 3 + o + 6 > 32) {
            break;
        }
        cpys[K]  = cpy;
        tails[K] = tail;
        K++;
        idxs[n] = j; ops[n++] = GGML_OP_VIEW;
        if (has_cont) {
            idxs[n] = j + 1; ops[n++] = GGML_OP_CONT;
        }
        idxs[n] = j + 1 + o; ops[n++] = GGML_OP_VIEW; outs[n_out++] = j + 1 + o; // view of the persistent state buffer
        idxs[n] = j + 2 + o; ops[n++] = GGML_OP_CPY;  outs[n_out++] = j + 2 + o;
        j += 3 + o;
    }
    if (K == 0) {
        return ak_h15_reject(1, concat);
    }
    const int j_first_tail_search = j;

    // The conv tail is emitted when the GDN op is expanded, after build_rs() of the recurrent state has
    // expanded its own nodes (state zeroing, get_rows) -> allow a short run of independent nodes between
    // the last snapshot CPY and SSM_CONV. They are checked below and left to run in place.
    int jt = -1;
    for (int q = j; q < cgraph->n_nodes && q < j + AK_H15_MAX_GAP; ++q) {
        if (cgraph->nodes[q]->op == GGML_OP_SSM_CONV && cgraph->nodes[q]->src[0] == concat) {
            jt = q;
            break;
        }
    }
    if (jt < 0 || jt + 5 >= cgraph->n_nodes) {
        return ak_h15_reject(2, concat);
    }
    j = jt;

    ggml_tensor * conv  = cgraph->nodes[j];
    ggml_tensor * silu  = cgraph->nodes[j + 1];
    ggml_tensor * vq    = cgraph->nodes[j + 2];
    ggml_tensor * l2q   = cgraph->nodes[j + 3];
    ggml_tensor * vk    = cgraph->nodes[j + 4];
    ggml_tensor * l2k   = cgraph->nodes[j + 5];
    if (conv->op != GGML_OP_SSM_CONV || silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU ||
        vq->op != GGML_OP_VIEW || l2q->op != GGML_OP_L2_NORM || vk->op != GGML_OP_VIEW || l2k->op != GGML_OP_L2_NORM ||
        conv->src[0] != concat || silu->src[0] != conv) {
        return ak_h15_reject(3, concat);
    }
    const ggml_op tail_ops[6] = { GGML_OP_SSM_CONV, GGML_OP_UNARY, GGML_OP_VIEW, GGML_OP_L2_NORM, GGML_OP_VIEW, GGML_OP_L2_NORM };
    for (int k = 0; k < 6; ++k) {
        idxs[n] = j + k; ops[n++] = tail_ops[k];
    }
    outs[n_out++] = j + 1;
    outs[n_out++] = j + 3;
    outs[n_out++] = j + 5;

    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n, ops, outs, n_out)) {
        return ak_h15_reject(4, concat);
    }

    // geometry
    const ggml_tensor * st  = concat->src[0];
    const ggml_tensor * qkv = concat->src[1];
    const ggml_tensor * wt  = conv->src[1];
    const int64_t dconv = wt->ne[0];
    const int64_t C     = concat->ne[1];
    const int64_t nt    = conv->ne[1];
    const int64_t ns    = conv->ne[2];
    if (st->type != GGML_TYPE_F32 || qkv->type != GGML_TYPE_F32 || wt->type != GGML_TYPE_F32 || wt->nb[0] != sizeof(float) ||
        dconv < 2 || dconv > AK_H15_MAX_DCONV || nt < 1 || nt > 32 ||
        st->ne[0] != dconv - 1 || qkv->ne[0] != nt || st->ne[1] != C || qkv->ne[1] != C || st->ne[2] != ns || qkv->ne[2] != ns ||
        concat->ne[0] != dconv - 1 + nt || concat->ne[2] != ns || wt->ne[1] != C ||
        conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32 || conv->ne[0] != C || !ggml_is_contiguous(silu) ||
        !ggml_are_same_shape(conv, silu)) {
        return ak_h15_reject(5, concat);
    }

    int64_t q_off, hkq, k_off, hkk;
    if (!ak_h15_l2_view_ok(vq, l2q, silu, q_off, hkq) || !ak_h15_l2_view_ok(vk, l2k, silu, k_off, hkk) || hkq != hkk) {
        return ak_h15_reject(6, concat);
    }
    const int64_t hk   = hkq;
    const int     warp = ggml_cuda_info().devices[ctx.device].warp_size;
    if (hk % warp != 0 || hk > 1024 || C % hk != 0) {
        return ak_h15_reject(7, concat);
    }

    // The kernel's outputs must not alias its own inputs: its blocks run concurrently, so a block that writes silu / l2q /
    // l2k while another block still reads st / qkv corrupts the conv input. The allocator is free to place them there
    // (in the unfused graph st and qkv die at CONCAT, before SSM_CONV / L2_NORM are born). Seen on multi-sequence
    // ubatches (AK-DTREE path-row verify, 2-3 seqs): silu == st and l2q/l2k inside qkv; the result is a wrong conv
    // state and a wrong token, 0.5-18 nat below a fresh prefill. Fall back to the unfused ops.
    for (const ggml_tensor * w : { silu, l2q, l2k }) {
        const char * w0 = (const char *) w->data;
        const char * w1 = w0 + ggml_nbytes(w);
        for (const ggml_tensor * r : { st, qkv, wt }) {
            const char * r0 = (const char *) r->data;
            const char * r1 = r0 + ggml_nbytes(r);
            if (w0 < r1 && r0 < w1) {
                return ak_h15_reject(14, concat);
            }
        }
    }

    ak_h15_params p{};
    p.s0 = (const char *) st->data;  p.s0_nb0 = st->nb[0];  p.s0_nb1 = st->nb[1];  p.s0_nb2 = st->nb[2];
    p.s1 = (const char *) qkv->data; p.s1_nb0 = qkv->nb[0]; p.s1_nb1 = qkv->nb[1]; p.s1_nb2 = qkv->nb[2];
    p.w = (const float *) wt->data;  p.w_s1 = wt->nb[1] / sizeof(float);
    p.silu = (float *) silu->data;
    p.l2q = (float *) l2q->data; p.q_off = q_off; p.nq = vq->ne[1]; memcpy(&p.eps_q, l2q->op_params, sizeof(float));
    p.l2k = (float *) l2k->data; p.k_off = k_off; p.nk = vk->ne[1]; memcpy(&p.eps_k, l2k->op_params, sizeof(float));
    p.C = C; p.nt = nt; p.dconv = dconv;
    p.n_slots = K;
    for (int k = 0; k < K; ++k) {
        const ggml_tensor * src = tails[k];
        const ggml_tensor * dst = cpys[k]->src[1];
        if (src->ne[0] != dconv - 1 || src->ne[1] != C || src->ne[2] != ns || src->nb[0] != sizeof(float) ||
            src->nb[1] != concat->nb[1] || src->nb[2] != concat->nb[2] || src->view_offs % sizeof(float) != 0 ||
            (int64_t) (src->view_offs / sizeof(float)) + dconv - 1 > concat->ne[0] ||
            dst->type != GGML_TYPE_F32 || dst->nb[0] != sizeof(float) || dst->ne[0] != (dconv - 1)*C || dst->ne[1] != ns ||
            ggml_nelements(dst) != ggml_nelements(src)) {
            return ak_h15_reject(8, concat);
        }
        // the snapshot write must not alias anything the other blocks still read
        const char * d0 = (const char *) dst->data;
        const char * d1 = d0 + ggml_nbytes(dst);
        for (const ggml_tensor * r : { st, qkv }) {
            const char * r0 = (const char *) r->data;
            const char * r1 = r0 + ggml_nbytes(r);
            if (d0 < r1 && r0 < d1) {
                return ak_h15_reject(9, concat);
            }
        }
        p.sidx[k]     = src->view_offs / sizeof(float);
        p.sdst[k]     = (float *) dst->data;
        p.sdst_nb1[k] = dst->nb[1];
    }

    // Hazards of running the tail early, before the gap nodes [j_first_tail_search, j):
    //  - a gap node must not consume any fused node;
    //  - a gap node's output must not alias what the fused kernel writes (silu, l2q, l2k, snapshot slots) -- the
    //    allocator may reuse memory across dead tensors (aliasing what it READ is fine: those reads already happened);
    //  - a gap node's inputs must not alias what the fused kernel writes.
    if (j > j_first_tail_search) {
        auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
            if (!a->data || !b->data || ggml_nbytes(a) == 0 || ggml_nbytes(b) == 0) {
                return false;
            }
            const char * a0 = (const char *) a->data; const char * a1 = a0 + ggml_nbytes(a);
            const char * b0 = (const char *) b->data; const char * b1 = b0 + ggml_nbytes(b);
            return a0 < b1 && b0 < a1;
        };
        std::vector<const ggml_tensor *> wr = { silu, l2q, l2k };
        for (int k = 0; k < K; ++k) {
            wr.push_back(cpys[k]->src[1]);
        }
        for (int q = j_first_tail_search; q < j; ++q) {
            const ggml_tensor * g = cgraph->nodes[q];
            for (int si = 0; si < GGML_MAX_SRC; ++si) {
                const ggml_tensor * src = g->src[si];
                if (!src) {
                    continue;
                }
                for (int f = 0; f < n; ++f) {
                    if (src == cgraph->nodes[idxs[f]]) {
                        return ak_h15_reject(10, concat);
                    }
                }
                for (const ggml_tensor * w : wr) {
                    if (overlaps(src, w)) {
                        return ak_h15_reject(11, concat);
                    }
                }
            }
            if (!(g->op == GGML_OP_VIEW || g->op == GGML_OP_RESHAPE || g->op == GGML_OP_PERMUTE || g->op == GGML_OP_TRANSPOSE || g->op == GGML_OP_NONE)) {
                // (former reject 12, removed: a gap node writing over st/qkv/weight is harmless -- the fused kernel has already
                // read them at the CONCAT position, before any gap node runs. The allocator does exactly this in the model:
                // st and qkv die at CONCAT and the recurrent-state get_rows reuses their memory.)
                for (const ggml_tensor * w : wr) {
                    if (overlaps(g, w)) {
                        return ak_h15_reject(13, concat);
                    }
                }
            }
        }
    }

    const dim3 grid(C / hk, nt, ns);
    ak_h15_conv_fused_kernel<<<grid, hk, 0, ctx.stream()>>>(p);
    CUDA_CHECK(cudaGetLastError());

    ak_log_once(logged, "H15 concat+conv_state_cpy+ssm_conv+silu+l2norm(q,k)", conv);
    if (j == j_first_tail_search) {
        return (j + 5) - i;
    }
    // skip CONCAT + snapshot groups now; the gap runs normally; SSM_CONV..L2_NORM are skipped when reached
    ak_h15_pending_conv   = conv;
    ak_h15_pending_cgraph = cgraph;
    return j_first_tail_search - 1 - i;
}

// ---------------------------------------------------------------------------------------------
// DFLASH2-DRAFT-FLOOR-FUSE: dflash2 grouped causal conv (cont + repeat + add + pad + K x (mul [+ add]))
// ---------------------------------------------------------------------------------------------

struct ak_df2_conv_params {
    const char * coef; int64_t c0, c1, c2;          // coeffs_side [n_groups, K, n_tokens] (bytes)
    const char * base; int64_t b0, b1, b2;          // base_side   [group_size, n_groups, K, 1] (bytes)
    const char * hid;  int64_t h0, h1, h2;          // blocks      [hidden, block_size, n_blocks] (bytes)
    float * dst;                                     // contiguous  [hidden, block_size, n_blocks]
    int64_t hidden, block_size, n_total;
    int group_size, K;
};

static __global__ void ak_df2_conv_kernel(const ak_df2_conv_params p) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= p.n_total) {
        return;
    }
    const int64_t h   = idx % p.hidden;
    const int64_t tok = idx / p.hidden;
    const int64_t t   = tok % p.block_size;
    const int64_t blk = tok / p.block_size;
    const int64_t g   = h / p.group_size;
    const int64_t gs  = h % p.group_size;

    float acc = 0.0f;
    for (int tap = 0; tap < p.K; ++tap) {
        const float c = *(const float *) (p.coef + g*p.c0 + tap*p.c1 + tok*p.c2);
        const float b = *(const float *) (p.base + gs*p.b0 + g*p.b1 + tap*p.b2);
        const float w = __fadd_rn(c, b);                              // ADD(repeat(coeff), base_side)
        const float v = t >= tap ? *(const float *) (p.hid + h*p.h0 + (t - tap)*p.h1 + blk*p.h2) : 0.0f; // PAD_EXT zeros
        const float term = __fmul_rn(w, v);                           // MUL(w_tap, values)
        acc = tap == 0 ? term : __fadd_rn(acc, term);                 // ADD(result, term)
    }
    p.dst[idx] = acc;
}

static bool ak_df2_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data; const char * a1 = a0 + ggml_nbytes(a);
    const char * b0 = (const char *) b->data; const char * b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

bool ggml_cuda_ak_df2_conv_enabled() {
    static const bool enabled = ak_env_opt_in("GGML_CUDA_AK_DF2_CONV_FUSE");
    return enabled;
}

bool ggml_cuda_ak_df2_sel_enabled() {
    static const bool enabled = ak_env_opt_in("GGML_CUDA_AK_DF2_SELECTOR_FUSE");
    return enabled;
}

// one stderr line per distinct reject reason when GGML_CUDA_AK_FUSE_LOG=1 (NO_FIRE triage)
static void ak_df2_log_reject(const char * tag, const char * why) {
    static const bool do_log = getenv("GGML_CUDA_AK_FUSE_LOG") != nullptr && atoi(getenv("GGML_CUDA_AK_FUSE_LOG")) != 0;
    static std::vector<const char *> seen;
    if (!do_log || why == nullptr) {
        return;
    }
    for (const char * w : seen) {
        if (w == why) {
            return;
        }
    }
    seen.push_back(why);
    fprintf(stderr, "[%s] not fused: %s\n", tag, why);
}

void ggml_cuda_ak_df2_graph_optimize(ggml_cgraph * cgraph, void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
                                     void * user_data) {
    ak_df2_plan_alloc_deps(cgraph, ggml_cuda_ak_df2_conv_enabled(), ggml_cuda_ak_df2_sel_enabled(), add_alloc_dep, user_data);
}

int ggml_cuda_ak_df2_conv_try(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    static std::atomic<bool> logged{false};
    if (!ggml_cuda_ak_df2_conv_enabled()) {
        return 0;
    }

    ak_df2_conv_match m;
    if (!ak_df2_conv_match_at(cgraph, i, m)) {
        if (m.why && strcmp(m.why, "node is not an F32 CONT") != 0 && strcmp(m.why, "CONT src is not a 3d F32 tensor") != 0 &&
            strcmp(m.why, "K out of range / CONT shape") != 0) {
            ak_df2_log_reject("AK_DF2_CONV", m.why);
        }
        return 0;
    }
    ggml_tensor * dst = m.dst;

    // the fused kernel reads the external inputs while writing dst: reject any aliasing
    if (!dst->data || ak_df2_overlap(dst, m.coef) || ak_df2_overlap(dst, m.base) || ak_df2_overlap(dst, m.blocks)) {
        ak_df2_log_reject("AK_DF2_CONV", "dst aliases an input buffer (missing alloc dep?)");
        return 0;
    }

    ak_df2_conv_params p;
    p.coef = (const char *) m.coef->data;   p.c0 = m.coef->nb[0];   p.c1 = m.coef->nb[1];   p.c2 = m.coef->nb[2];
    p.base = (const char *) m.base->data;   p.b0 = m.base->nb[0];   p.b1 = m.base->nb[1];   p.b2 = m.base->nb[2];
    p.hid  = (const char *) m.blocks->data; p.h0 = m.blocks->nb[0]; p.h1 = m.blocks->nb[1]; p.h2 = m.blocks->nb[2];
    p.dst  = (float *) dst->data;
    p.hidden     = m.hidden;
    p.block_size = m.block_size;
    p.n_total    = m.hidden * m.n_tokens;
    p.group_size = (int) m.group_size;
    p.K          = m.K;

    const int bs = 256;
    const int64_t nblk = (p.n_total + bs - 1) / bs;
    ak_df2_conv_kernel<<<(unsigned) nblk, bs, 0, ctx.stream()>>>(p);
    CUDA_CHECK(cudaGetLastError());

    ak_log_once(logged, "DF2 conv (cont+repeat+add+pad+mul/add taps)", dst);
    return m.end - i;
}

// ---------------------------------------------------------------------------------------------
// DFLASH2 selector lattice: gather + conditioned dot scores + unary add + id cast + pack, all positions, one launch
// ---------------------------------------------------------------------------------------------

struct ak_df2_sel_params {
    const char * ids[AK_DF2_SEL_MAX_P + 1];  // I32 [K, NB] per position (index 1..P)
    const char * un [AK_DF2_SEL_MAX_P + 1];  // F32 [K, NB]
    const char * hid[AK_DF2_SEL_MAX_P + 1];  // F32 [R, NB]
    int64_t ids0, ids1, un0, un1, hid0, hid1;
    const char * anchor; int64_t anc0;       // I32 [NB]
    const char * tnext; int64_t tn1; int tn_type;
    const char * tprev; int64_t tp1; int tp_type;
    float * dst;                             // [E, P + 1, NB] contiguous
    int P, K, R;
    int64_t NB, E;
};

// == k_get_rows + dequantize_{f32,f16,q8_0}: v = (float) q * d for Q8_0 (dfloat = float), exact widen for F16
static __device__ __forceinline__ float ak_df2_sel_load(const char * t, int64_t nb1, int type, int32_t row, int r) {
    const char * rp = t + (int64_t) row * nb1;
    if (type == GGML_TYPE_F32) {
        return ((const float *) rp)[r];
    }
    if (type == GGML_TYPE_F16) {
        return __half2float(((const half *) rp)[r]);
    }
    const block_q8_0 * b = (const block_q8_0 *) rp + r / QK8_0;
    return __fmul_rn((float) b->qs[r % QK8_0], __half2float(b->d));
}

static __global__ void ak_df2_sel_kernel(const ak_df2_sel_params p) {
    extern __shared__ float ak_df2_sel_smem[];
    const int     pos = blockIdx.x % (p.P + 1);
    const int64_t n   = blockIdx.x / (p.P + 1);
    float * out = p.dst + (n*(p.P + 1) + pos)*p.E;

    if (pos == 0) { // FILL(packed, 0)
        for (int64_t e = threadIdx.x; e < p.E; e += blockDim.x) {
            out[e] = 0.0f;
        }
        return;
    }

    const int K  = p.K;
    const int R  = p.R;
    const int Kp = pos == 1 ? 1 : K;
    const int RS = R + 1;               // padded LDS row stride
    float * succ = ak_df2_sel_smem;     // [K][RS]   GET_ROWS(next, ids_pos)
    float * cond = succ + K*RS;         // [Kp][RS]  MUL(GET_ROWS(prev, anchor | ids_{pos-1}), REPEAT(hidden_pos))

    const char * ids  = p.ids[pos] + n*p.ids1;
    for (int idx = threadIdx.x; idx < K*R; idx += blockDim.x) {
        const int a = idx / R, r = idx % R;
        const int32_t id = *(const int32_t *) (ids + a*p.ids0);
        succ[a*RS + r] = ak_df2_sel_load(p.tnext, p.tn1, p.tn_type, id, r);
    }
    const char * hid = p.hid[pos] + n*p.hid1;
    for (int idx = threadIdx.x; idx < Kp*R; idx += blockDim.x) {
        const int b = idx / R, r = idx % R;
        const int32_t id = pos == 1 ? *(const int32_t *) (p.anchor + n*p.anc0)
                                    : *(const int32_t *) (p.ids[pos - 1] + n*p.ids1 + b*p.ids0);
        const float h = *(const float *) (hid + r*p.hid0);
        cond[b*RS + r] = __fmul_rn(ak_df2_sel_load(p.tprev, p.tp1, p.tp_type, id, r), h);
    }
    __syncthreads();

    const char * un = p.un[pos] + n*p.un1;
    const int L = K + K*K;
    for (int64_t e = threadIdx.x; e < p.E; e += blockDim.x) {
        float v = 0.0f;                                                       // PAD zeros
        if (e < K) {
            v = (float) *(const int32_t *) (ids + e*p.ids0);                  // CPY(I32 -> F32)
        } else if (e < L) {
            const int q = (int) e - K;
            const int a = q % K;                                              // scores[a, b] at a + K*b
            const int b = Kp == 1 ? 0 : q / K;                                // REPEAT_4D at pos 1
            const float * sa = succ + a*RS;
            const float * cb = cond + b*RS;
            float acc = 0.0f;
            for (int r = 0; r < R; ++r) {                                     // MUL_MAT (sequential order)
                acc = __fadd_rn(acc, __fmul_rn(sa[r], cb[r]));
            }
            v = __fadd_rn(acc, *(const float *) (un + a*p.un0));              // ADD(scores, REPEAT(unary))
        }
        out[e] = v;
    }
}

int ggml_cuda_ak_df2_sel_try(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_ak_df2_sel_enabled()) {
        return 0;
    }
    ak_df2_sel_match m;
    if (!ak_df2_sel_match_at(cgraph, i, m)) {
        if (m.why && strcmp(m.why, "node is not a zero F32 FILL [E, 1, NB]") != 0) {
            ak_df2_log_reject("AK_DF2_SELECTOR", m.why);
        }
        return 0;
    }
    ggml_tensor * dst = m.dst;
    const size_t smem = (size_t) (2*m.K) * (m.R + 1) * sizeof(float);
    if (!dst->data || smem > 48*1024) {
        ak_df2_log_reject("AK_DF2_SELECTOR", "no dst data / LDS budget");
        return 0;
    }
    for (int p = 1; p <= m.P; ++p) {
        if (ak_df2_overlap(dst, m.ids_v[p]) || ak_df2_overlap(dst, m.un_v[p]) || ak_df2_overlap(dst, m.hid_v[p])) {
            ak_df2_log_reject("AK_DF2_SELECTOR", "dst aliases an input buffer (missing alloc dep?)");
            return 0;
        }
    }
    if (ak_df2_overlap(dst, m.anchor) || ak_df2_overlap(dst, m.next) || ak_df2_overlap(dst, m.prev)) {
        ak_df2_log_reject("AK_DF2_SELECTOR", "dst aliases an input buffer (missing alloc dep?)");
        return 0;
    }

    ak_df2_sel_params p;
    for (int k = 0; k <= AK_DF2_SEL_MAX_P; ++k) {
        p.ids[k] = p.un[k] = p.hid[k] = nullptr;
    }
    for (int k = 1; k <= m.P; ++k) {
        p.ids[k] = (const char *) m.ids_v[k]->data;
        p.un [k] = (const char *) m.un_v [k]->data;
        p.hid[k] = (const char *) m.hid_v[k]->data;
    }
    p.ids0 = m.ids_v[1]->nb[0]; p.ids1 = m.ids_v[1]->nb[1];
    p.un0  = m.un_v [1]->nb[0]; p.un1  = m.un_v [1]->nb[1];
    p.hid0 = m.hid_v[1]->nb[0]; p.hid1 = m.hid_v[1]->nb[1];
    p.anchor = (const char *) m.anchor->data; p.anc0 = m.anchor->nb[0];
    p.tnext = (const char *) m.next->data; p.tn1 = m.next->nb[1]; p.tn_type = m.next->type;
    p.tprev = (const char *) m.prev->data; p.tp1 = m.prev->nb[1]; p.tp_type = m.prev->type;
    p.dst = (float *) dst->data;
    p.P = m.P; p.K = m.K; p.R = m.R; p.NB = m.NB; p.E = m.E;

    ak_df2_sel_kernel<<<(unsigned) (m.NB*(m.P + 1)), 256, smem, ctx.stream()>>>(p);
    CUDA_CHECK(cudaGetLastError());

    static std::atomic<bool> witnessed{false};
    if (!witnessed.exchange(true)) {
        fprintf(stderr, "[AK_DF2_SELECTOR] fused selector lattice active (P %d, K %d, rank %d, n_blocks %lld, %d nodes -> 1 launch)\n",
                m.P, m.K, m.R, (long long) m.NB, m.end - i + 1);
    }
    return m.end - i;
}
