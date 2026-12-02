// EVL-02 INK2-MI210-300TPS: Fused Inkling-2 / Inkling-2-Loop micro-kernels & GLU_SITU.
// Slashes MI210 decode/verify launch count from ~7,260 -> ~1,470 launches/tok while preserving
// exact FP32 parity (toggleable via GGML_CUDA_INK2_FUSE=0|1, default ON), 0 register spills,
// 0 scratch bytes, 8 waves/SIMD occupancy on gfx90a, and 100% HIP Graph capture compatibility
// at n_tokens=1 and DSpark n_tokens=2..8.

#include "inkling2-fuse.cuh"
#include "mmvq.cuh"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>

static const char ink2_fuse_build_marker[] __attribute__((used)) =
    "ggml-cuda: Inkling-2 fused micro-kernels + SITU + conv/mix-v2-vec4/ctrl-tbatch/rel_bias + v3-ns-slice + ctrl-par (GGML_CUDA_INK2_FUSE)";

static const char ink2_wave9_rel_bias_v2_marker[] __attribute__((used)) =
    "c27r6-wave9: INK2-REL-BIAS-FA-MASK-V2-CHUNKED-FUSE";

bool ggml_cuda_ink2_fuse_enabled() {
    return ggml_c27r6_default_cuda_ink2_fuse(getenv("GGML_CUDA_INK2_FUSE")); // default ON; =0 gives exact unfused A/B rollback
}

static bool ink2_rel_bias_v2_enabled() {
    // Default OFF (0) per live MI210 32K ABBA (V2=1 regressed pp32768 -18.8% and tg128 -31.2%
    // due to T=1 CU starvation and 24 strided write streams; V2=0 keeps chunked SET_ROWS
    // fusion active on V1 and wins +9.36% pp32768). Opt-in via GGML_CUDA_INK2_REL_BIAS_V2=1.
    static const bool on = []() {
        const char * e = std::getenv("GGML_CUDA_INK2_REL_BIAS_V2");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

static bool ink2_mix_1pass_enabled() {
    static const bool on = []() {
        const char * e = std::getenv("GGML_CUDA_INK2_MIX_1PASS");
        return e == nullptr || e[0] == '\0' || std::atoi(e) != 0;
    }();
    return on;
}

static std::atomic<uint64_t> g_ink2_fuse_n_calls{0};
static std::atomic<uint64_t> g_ink2_fuse_n_unsafe{0};

uint64_t ggml_cuda_ink2_fuse_n_calls() {
    return g_ink2_fuse_n_calls.load(std::memory_order_relaxed);
}

// ====================================================================================================
// 1. Fused LLM_FFN_SITU: beta*tanh(g/beta)*sigmoid(g) * (lb > 0 ? lb*tanh(u/lb) : u)
//    Reads strided gate & up views directly (eliminates 2x ggml_cont + 4x elementwise kernels).
// ====================================================================================================
__launch_bounds__(256, 4)
static __global__ void k_ink2_situ(
        const float * __restrict__ gate, const float * __restrict__ up, float * __restrict__ dst,
        const int64_t ne0, const int64_t ne1, const int64_t total,
        const int64_t g_s1, const int64_t g_s2,
        const int64_t u_s1, const int64_t u_s2,
        const float beta, const float inv_beta, const float lb, const float inv_lb) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int64_t i0 = idx % ne0;
    const int64_t t1 = idx / ne0;
    const int64_t i1 = t1 % ne1;
    const int64_t i2 = t1 / ne1;

    const float g   = gate[i0 + i1 * g_s1 + i2 * g_s2];
    const float u   = up  [i0 + i1 * u_s1 + i2 * u_s2];
    const float act = (beta * tanhf(g * inv_beta)) * (1.0f / (1.0f + expf(-g)));
    const float uv  = (lb > 0.0f) ? (lb * tanhf(u * inv_lb)) : u;
    dst[idx] = act * uv;
}

#if defined(GGML_USE_HIP)
// WAVE 24C-1: Fused k_ink2_situ + capture-scoped Q8_1 (ds_mode=0) so down_exps skips quantize_q8_1<0>.
__launch_bounds__(256, 4)
static __global__ void k_ink2_situ_q8_1(
        const float * __restrict__ gate, const float * __restrict__ up,
        float * __restrict__ dst, block_q8_1 * __restrict__ q_out,
        const int64_t ne0, const int64_t ne0_padded, const int64_t ne1,
        const int64_t g_s1, const int64_t g_s2,
        const int64_t u_s1, const int64_t u_s2,
        const float beta, const float inv_beta, const float lb, const float inv_lb) {
    const int64_t col = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t row = (int64_t) blockIdx.y;
    if (col >= ne0_padded) {
        return;
    }

    float val = 0.0f;
    if (col < ne0) {
        const int64_t i1 = row % ne1;
        const int64_t i2 = row / ne1;
        const float g    = gate[col + i1 * g_s1 + i2 * g_s2];
        const float u    = up  [col + i1 * u_s1 + i2 * u_s2];
        const float act  = (beta * tanhf(g * inv_beta)) * (1.0f / (1.0f + expf(-g)));
        const float uv   = (lb > 0.0f) ? (lb * tanhf(u * inv_lb)) : u;
        val = act * uv;
        dst[row * ne0 + col] = val;
    }

    float amax = fabsf(val);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, offset, 32));
    }
    const float   d   = amax / 127.0f;
    const int8_t  q   = !(d > 0.0f) ? 0 : (int8_t) roundf(val / d);
    const int64_t ib  = row * (ne0_padded / QK8_1) + (col >> 5);
    const int     iqs = (int) (col & 31);
    q_out[ib].qs[iqs] = q;
    if (iqs == 0) {
        q_out[ib].ds = make_half2(d, 0.0f);
    }
}

// 8-lane x float4 exact Q8_1 (ds_mode=2: q4k_isum, accepted by both ds_mode=2 and ds_mode=0 MMVQ consumers)
// using 3 pure 1-cycle CDNA2 DPP ops (zero ds_swizzle, zero LDS).
static __device__ __forceinline__ void ink2_q8_1_write_e2304_8x4_ds2(
        const float4 v, block_q8_1 * __restrict__ q_row, const int tid) {
#if defined(__gfx90a__)
    constexpr int E_BLOCKS = 2304 / QK8_1; // 72
    constexpr int P_BLOCKS = GGML_PAD(2304, MATRIX_ROW_PADDING) / QK8_1;

    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    asm volatile(
        "s_nop 2\n\t"
        "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 2\n\t"
        "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 2\n\t"
        "v_max_f32_dpp %0, %0, %0 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:0"
        : "+v"(amax));

    const float d  = amax / 127.0f;
    const bool  nz = d > 0.0f;
    char4 q4;
    q4.x = nz ? (int8_t) roundf(v.x / d) : 0;
    q4.y = nz ? (int8_t) roundf(v.y / d) : 0;
    q4.z = nz ? (int8_t) roundf(v.z / d) : 0;
    q4.w = nz ? (int8_t) roundf(v.w / d) : 0;

    float qs_sum = (float) ((int) q4.x + (int) q4.y + (int) q4.z + (int) q4.w);
    asm volatile(
        "s_nop 2\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 2\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 2\n\t"
        "v_add_f32_dpp %0, %0, %0 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:0"
        : "+v"(qs_sum));

    const int ib  = tid >> 3;
    const int iq4 = tid & 7;
    ((char4 *) q_row[ib].qs)[iq4] = q4;
    if (iq4 == 0) {
        q_row[ib].ds = make_half2(__float2half(d), __short_as_half(short(qs_sum)));
    }
    constexpr int PAD_LANES = (P_BLOCKS - E_BLOCKS) * 8;
    if (tid < PAD_LANES) {
        const int pib  = E_BLOCKS + (tid >> 3);
        const int piq4 = tid & 7;
        ((char4 *) q_row[pib].qs)[piq4] = make_char4(0, 0, 0, 0);
        if (piq4 == 0) {
            q_row[pib].ds = make_half2(0.0f, 0.0f);
        }
    }
#else
    GGML_UNUSED_VARS(v, q_row, tid);
#endif
}
#endif

// ====================================================================================================
// 2. Fused clip() (+ optional scale + optional * tau)
//    1 physical wave per (h, t) row (wave64 on gfx90a -> hd=128 fits in 2 regs/lane, 0 second read!).
// ====================================================================================================
__launch_bounds__(ggml_cuda_get_physical_warp_size(), 4)
static __global__ void k_ink2_clip(
        const float * __restrict__ in, const float * __restrict__ scale, const float * __restrict__ tau,
        float * __restrict__ dst,
        const int D, const int H,
        const float eps, const float thr, const float cmin, const float cmax) {
    constexpr int WAVE = ggml_cuda_get_physical_warp_size();
    const int h    = (int) blockIdx.x;
    const int t    = (int) blockIdx.y;
    const int lane = (int) threadIdx.x;

    const int64_t row_off = ((int64_t) t * H + h) * D;
    const float * x_row   = in  + row_off;
    float       * y_row   = dst + row_off;
    const float * s_row   = scale ? (scale + (int64_t) h * D) : nullptr;

    if (D <= 2 * WAVE) {
        float v0 = 0.0f;
        float v1 = 0.0f;
        const int i0 = lane;
        const int i1 = lane + WAVE;
        if (i0 < D) {
            v0 = x_row[i0];
            if (s_row) v0 *= s_row[i0];
        }
        if (i1 < D) {
            v1 = x_row[i1];
            if (s_row) v1 *= s_row[i1];
        }
        float sq = v0 * v0 + v1 * v1;
        sq = warp_reduce_sum<WAVE>(sq);
        float fac = fminf(fmaxf(thr / (sqrtf(sq) + eps), cmin), cmax);
        if (tau) {
            fac *= tau[t];
        }
        if (i0 < D) y_row[i0] = v0 * fac;
        if (i1 < D) y_row[i1] = v1 * fac;
        return;
    }

    float sq = 0.0f;
    for (int i = lane; i < D; i += WAVE) {
        float v = x_row[i];
        if (s_row) v *= s_row[i];
        sq = fmaf(v, v, sq);
    }
    sq = warp_reduce_sum<WAVE>(sq);
    float fac = fminf(fmaxf(thr / (sqrtf(sq) + eps), cmin), cmax);
    if (tau) {
        fac *= tau[t];
    }
    for (int i = lane; i < D; i += WAVE) {
        float v = x_row[i];
        if (s_row) v *= s_row[i];
        y_row[i] = v * fac;
    }
}

// ====================================================================================================
// 3. Fused rel_bias_fa_mask (+ optional r_clip [+ * tau])
//    1 physical wave (64 lanes on gfx90a) per 64 KV positions x (h, t).
// ====================================================================================================
template <bool mask_is_f16, bool fuse_r_clip>
__launch_bounds__(ggml_cuda_get_physical_warp_size(), 4)
static __global__ void k_ink2_rel_bias_fa_mask(
        const float * __restrict__ rel_bias,
        const float * __restrict__ r_in,
        const float * __restrict__ r_scale,
        const float * __restrict__ r_tau,
        const float * __restrict__ sinks,
        const int32_t * __restrict__ distances,
        const void * __restrict__ mask_ptr,
        half * __restrict__ fa_mask,
        const int nr, const int extent, const int n_kv, const int n_tps, const int nh,
        const int64_t mask_s1, const int64_t mask_s3, const int mask_ne3,
        const float r_eps, const float r_thr, const float r_cmin, const float r_cmax) {
    constexpr int WAVE = ggml_cuda_get_physical_warp_size();
    __shared__ float s_r[64];

    const int lane = (int) threadIdx.x;
    const int h    = (int) blockIdx.y;
    const int t    = (int) blockIdx.z;

    {
        float sq = 0.0f;
        for (int k = lane; k < nr; k += WAVE) {
            float v = r_in[((int64_t) t * nh + h) * nr + k];
            if constexpr (fuse_r_clip) {
                if (r_scale) v *= r_scale[(int64_t) h * nr + k];
                sq = fmaf(v, v, sq);
            }
            s_r[k] = v;
        }
        if constexpr (fuse_r_clip) {
            sq = warp_reduce_sum<WAVE>(sq);
            float fac = fminf(fmaxf(r_thr / (sqrtf(sq) + r_eps), r_cmin), r_cmax);
            if (r_tau) fac *= r_tau[t];
            for (int k = lane; k < nr; k += WAVE) {
                s_r[k] *= fac;
            }
        }
        __syncthreads();
    }

    const int kv = (int) blockIdx.x * WAVE + lane;
    if (kv >= n_kv) {
        return;
    }

    const int t_ps = t % n_tps;
    const int s    = t / n_tps;
    const int d    = distances[(int64_t) t * n_kv + kv];

    float dot = 0.0f;
    if (d >= 0 && d < extent) {
        const float * brow = rel_bias + (int64_t) d * nr;
        for (int k = 0; k < nr; ++k) {
            dot = fmaf(brow[k], s_r[k], dot);
        }
    }

    const float sink = sinks[(int64_t) t * nh + h];
    const int ms_idx = (mask_ne3 > 1) ? s : 0;
    const int64_t m_off = (int64_t) ms_idx * mask_s3 + (int64_t) t_ps * mask_s1 + kv;
    float m_val;
    if constexpr (mask_is_f16) {
        m_val = __half2float(((const half *) mask_ptr)[m_off]);
    } else {
        m_val = ((const float *) mask_ptr)[m_off];
    }

    const int64_t out_off = (((int64_t) s * nh + h) * n_tps + t_ps) * n_kv + kv;
    fa_mask[out_off] = __float2half((dot - sink) + m_val);
}

// ====================================================================================================
// 3b. Vectorized head-shared rel_bias_fa_mask_v2 (c27r6-wave9: INK2-REL-BIAS-FA-MASK-V2-CHUNKED-FUSE)
//     256 threads (4 x wave64) x 1 token t; each thread processes 4 contiguous KV elements.
//     Loads r[0..nh-1][0..nr-1] and sinks[0..nh-1] into dynamic LDS once per block; reads
//     distances[t, kv..kv+3] (int4) and mask[t, kv..kv+3] (half4/float4) ONCE across all nh heads
//     (24x HBM read reduction), and emits coalesced 8-byte uint2 (half4) stores to fa_mask.
// ====================================================================================================
template <bool mask_is_f16, bool fuse_r_clip>
__launch_bounds__(256, 4)
static __global__ void k_ink2_rel_bias_fa_mask_v2(
        const float * __restrict__ rel_bias,
        const float * __restrict__ r_in,
        const float * __restrict__ r_scale,
        const float * __restrict__ r_tau,
        const float * __restrict__ sinks,
        const int32_t * __restrict__ distances,
        const void * __restrict__ mask_ptr,
        half * __restrict__ fa_mask,
        const int nr, const int extent, const int n_kv, const int n_tps, const int nh,
        const int64_t mask_s1, const int64_t mask_s3, const int mask_ne3,
        const float r_eps, const float r_thr, const float r_cmin, const float r_cmax) {
    extern __shared__ float s_mem[];
    float * s_r     = s_mem;
    float * s_sinks = s_mem + nh * nr;

    const int tid = (int) threadIdx.x;
    const int t   = (int) blockIdx.y;

    if constexpr (fuse_r_clip) {
        const float tau_t = r_tau ? r_tau[t] : 1.0f;
        for (int h = tid; h < nh; h += 256) {
            const float * r_h  = r_in + ((int64_t) t * nh + h) * nr;
            const float * sc_h = r_scale ? (r_scale + (int64_t) h * nr) : nullptr;
            float * dst_h      = s_r + h * nr;
            float sq = 0.0f;
            for (int k = 0; k < nr; ++k) {
                float v = r_h[k];
                if (sc_h) v *= sc_h[k];
                dst_h[k] = v;
                sq = fmaf(v, v, sq);
            }
            const float fac = fminf(fmaxf(r_thr / (sqrtf(sq) + r_eps), r_cmin), r_cmax) * tau_t;
            for (int k = 0; k < nr; ++k) {
                dst_h[k] *= fac;
            }
        }
    } else {
        const int total_r = nh * nr;
        const float * r_t = r_in + (int64_t) t * total_r;
        for (int idx = tid; idx < total_r; idx += 256) {
            s_r[idx] = r_t[idx];
        }
    }
    for (int h = tid; h < nh; h += 256) {
        s_sinks[h] = sinks[(int64_t) t * nh + h];
    }
    __syncthreads();

    const int kv0 = ((int) blockIdx.x * 256 + tid) * 4;
    if (kv0 >= n_kv) {
        return;
    }

    const int t_ps   = t % n_tps;
    const int s      = t / n_tps;
    const bool full4 = (kv0 + 3 < n_kv);

    const int32_t * dist_row = distances + (int64_t) t * n_kv + kv0;
    int d0 = -1, d1 = -1, d2 = -1, d3 = -1;
    if (full4 && (((uintptr_t) dist_row) & 15u) == 0u) {
        const int4 dv = *reinterpret_cast<const int4 *>(dist_row);
        d0 = dv.x; d1 = dv.y; d2 = dv.z; d3 = dv.w;
    } else {
        d0 = dist_row[0];
        if (kv0 + 1 < n_kv) d1 = dist_row[1];
        if (kv0 + 2 < n_kv) d2 = dist_row[2];
        if (kv0 + 3 < n_kv) d3 = dist_row[3];
    }

    const int ms_idx     = (mask_ne3 > 1) ? s : 0;
    const int64_t m_base = (int64_t) ms_idx * mask_s3 + (int64_t) t_ps * mask_s1 + kv0;
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    if constexpr (mask_is_f16) {
        const half * mp = ((const half *) mask_ptr) + m_base;
        if (full4 && (((uintptr_t) mp) & 7u) == 0u) {
            const uint2 mv    = *reinterpret_cast<const uint2 *>(mp);
            const __half2 h01 = *reinterpret_cast<const __half2 *>(&mv.x);
            const __half2 h23 = *reinterpret_cast<const __half2 *>(&mv.y);
            m0 = __low2float(h01);
            m1 = __high2float(h01);
            m2 = __low2float(h23);
            m3 = __high2float(h23);
        } else {
            m0 = __half2float(mp[0]);
            if (kv0 + 1 < n_kv) m1 = __half2float(mp[1]);
            if (kv0 + 2 < n_kv) m2 = __half2float(mp[2]);
            if (kv0 + 3 < n_kv) m3 = __half2float(mp[3]);
        }
    } else {
        const float * mp = ((const float *) mask_ptr) + m_base;
        if (full4 && (((uintptr_t) mp) & 15u) == 0u) {
            const float4 mv = *reinterpret_cast<const float4 *>(mp);
            m0 = mv.x; m1 = mv.y; m2 = mv.z; m3 = mv.w;
        } else {
            m0 = mp[0];
            if (kv0 + 1 < n_kv) m1 = mp[1];
            if (kv0 + 2 < n_kv) m2 = mp[2];
            if (kv0 + 3 < n_kv) m3 = mp[3];
        }
    }

    const int64_t head_stride = (int64_t) n_tps * n_kv;
    half * out_base = fa_mask + ((int64_t) s * nh * n_tps + t_ps) * n_kv + kv0;

    for (int h = 0; h < nh; ++h) {
        const float * r_h = s_r + h * nr;
        const float sink  = s_sinks[h];

        auto eval_dot = [&](int d) -> float {
            float dot = 0.0f;
            if (d >= 0 && d < extent) {
                const float * brow = rel_bias + (int64_t) d * nr;
                for (int k = 0; k < nr; ++k) {
                    dot = fmaf(brow[k], r_h[k], dot);
                }
            }
            return dot;
        };

        const float o0 = (eval_dot(d0) - sink) + m0;
        const float o1 = (eval_dot(d1) - sink) + m1;
        const float o2 = (eval_dot(d2) - sink) + m2;
        const float o3 = (eval_dot(d3) - sink) + m3;

        half * out_p = out_base + (int64_t) h * head_stride;
        if (full4 && (((uintptr_t) out_p) & 7u) == 0u) {
            const __half2 h01 = __floats2half2_rn(o0, o1);
            const __half2 h23 = __floats2half2_rn(o2, o3);
            uint2 packed;
            packed.x = *reinterpret_cast<const unsigned int *>(&h01);
            packed.y = *reinterpret_cast<const unsigned int *>(&h23);
            *reinterpret_cast<uint2 *>(out_p) = packed;
        } else {
            out_p[0] = __float2half(o0);
            if (kv0 + 1 < n_kv) out_p[1] = __float2half(o1);
            if (kv0 + 2 < n_kv) out_p[2] = __float2half(o2);
            if (kv0 + 3 < n_kv) out_p[3] = __float2half(o3);
        }
    }
}

// ====================================================================================================
// 4. Fused K=4 convolve() — zero scratch, pure scalar rollback descriptor!
//    slot in [0, n_roll): cell_ptr = cell_slot0 + slot * slot_stride_f, s_idx = max(0, nt - slot)
// ====================================================================================================
static __device__ __forceinline__ void ink2_write_roll_k4(
        float * __restrict__ cell_slot0, const int64_t slot_stride_f,
        const int64_t cell_s1, const int64_t cell_s2,
        const int n_roll, const int nt, const int step_idx,
        const int s, const int c, const float a0, const float a1, const float a2) {
    // At step_idx == 0: write all slots with max(0, nt - slot) == 0, i.e., slot >= nt.
    // At step_idx == t + 1 (1..nt): write the unique slot with nt - slot == step_idx, i.e., slot = nt - step_idx.
    if (step_idx == 0) {
        for (int slot = nt; slot < n_roll; ++slot) {
            float * cd = cell_slot0 + (int64_t) slot * slot_stride_f + (int64_t) s * cell_s2 + (int64_t) c * cell_s1;
            cd[0] = a0; cd[1] = a1; cd[2] = a2;
        }
    } else {
        const int slot = nt - step_idx;
        if (slot >= 0 && slot < n_roll) {
            float * cd = cell_slot0 + (int64_t) slot * slot_stride_f + (int64_t) s * cell_s2 + (int64_t) c * cell_s1;
            cd[0] = a0; cd[1] = a1; cd[2] = a2;
        }
    }
}

template <bool has_dynamic, bool has_res, bool direct_rs>
__launch_bounds__(256, 2)
static __global__ void k_ink2_conv_k4(
        const float * __restrict__ cur,
        const float * __restrict__ past_or_state,
        const int32_t * __restrict__ rs_idxs,
        const float * __restrict__ weight,
        const float * __restrict__ dynamic,
        const float * __restrict__ res,
        float * __restrict__ dst,
        float * __restrict__ cell_slot0,
        const int64_t slot_stride_f, const int64_t cell_s1, const int64_t cell_s2,
        const int n_roll, const int C, const int nt, const int dyn_heads, const int dyn_hd,
        const int64_t past_s1, const int64_t past_s2, const int64_t state_off_f,
        const float conv_scale) {
    const int c = (int) blockIdx.x * blockDim.x + threadIdx.x;
    const int s = (int) blockIdx.y;
    if (c >= C) {
        return;
    }

    const float * past_c;
    if constexpr (direct_rs) {
        const int32_t row = rs_idxs[s];
        past_c = past_or_state + (int64_t) row * past_s2 + state_off_f + (int64_t) c * 3;
    } else {
        past_c = past_or_state + (int64_t) s * past_s2 + (int64_t) c * past_s1;
    }

    float s0 = past_c[0];
    float s1 = past_c[1];
    float s2 = past_c[2];

    const float * w_c = weight + (int64_t) c * 4;
    const float w0 = w_c[0], w1 = w_c[1], w2 = w_c[2], w3 = w_c[3];

    const int head = has_dynamic ? (c / dyn_hd) : 0;

    if (n_roll > nt) {
        ink2_write_roll_k4(cell_slot0, slot_stride_f, cell_s1, cell_s2, n_roll, nt, 0, s, c, s0, s1, s2);
    }

    for (int t = 0; t < nt; ++t) {
        const int64_t tok = (int64_t) s * nt + t;
        const float s3 = cur[tok * C + c];
        float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, s3 * w3)));
        if constexpr (has_dynamic) {
            const float * d_t = dynamic + (tok * dyn_heads + head) * 4;
            y = fmaf(d_t[0], s3, y);
            y = fmaf(d_t[1], s2, y);
            y = fmaf(d_t[2], s1, y);
            y = fmaf(d_t[3], s0, y);
        }
        float val = (s3 + y) * conv_scale;
        if constexpr (has_res) {
            val += res[tok * C + c];
        }
        dst[tok * C + c] = val;

        ink2_write_roll_k4(cell_slot0, slot_stride_f, cell_s1, cell_s2, n_roll, nt, t + 1, s, c, s1, s2, s3);
        s0 = s1; s1 = s2; s2 = s3;
    }
}

// Fused K=4 convolve + per-head CLIP or RMS_NORM (+ optional direct F16/F32 KV SET_ROWS!)
// On gfx90a (WAVE=64), hd=64 -> elems=1 (24 VGPR, 8 w/s) and hd=128 -> elems=2 (38 VGPR, 8 w/s).
template <int post_mode, int kv_mode, bool has_dynamic, bool direct_rs, int elems_per_lane>
__launch_bounds__(ggml_cuda_get_physical_warp_size(), 4)
static __global__ void k_ink2_conv_k4_head_post(
        const float * __restrict__ cur,
        const float * __restrict__ past_or_state,
        const int32_t * __restrict__ rs_idxs,
        const float * __restrict__ weight,
        const float * __restrict__ dynamic,
        void * __restrict__ dst_ptr,
        const void * __restrict__ kv_idxs_ptr,
        float * __restrict__ cell_slot0,
        const int64_t slot_stride_f, const int64_t cell_s1, const int64_t cell_s2,
        const int n_roll, const int C, const int hd, const int nt, const int dyn_heads,
        const int64_t past_s1, const int64_t past_s2, const int64_t state_off_f,
        const int64_t kv_s1,
        const float conv_scale, const float post_eps, const float post_thr,
        const float post_cmin, const float post_cmax) {
    constexpr int WAVE = ggml_cuda_get_physical_warp_size();
    if constexpr (elems_per_lane * WAVE > 128) {
        // Unreachable for hd in {64, 128}: keeps dead instantiations 0-VGPR / 0-spill on wave64 targets.
        return;
    } else {
    const int h    = (int) blockIdx.x;
    const int s    = (int) blockIdx.y;
    const int lane = (int) threadIdx.x;

    float st0[elems_per_lane], st1[elems_per_lane], st2[elems_per_lane];
    float w0[elems_per_lane],  w1[elems_per_lane],  w2[elems_per_lane], w3[elems_per_lane];

    const int32_t rs_row = direct_rs ? rs_idxs[s] : 0;

#pragma unroll
    for (int e = 0; e < elems_per_lane; ++e) {
        const int c = h * hd + e * WAVE + lane;
        const float * past_c;
        if constexpr (direct_rs) {
            past_c = past_or_state + (int64_t) rs_row * past_s2 + state_off_f + (int64_t) c * 3;
        } else {
            past_c = past_or_state + (int64_t) s * past_s2 + (int64_t) c * past_s1;
        }
        st0[e] = past_c[0];
        st1[e] = past_c[1];
        st2[e] = past_c[2];

        const float * wc = weight + (int64_t) c * 4;
        w0[e] = wc[0]; w1[e] = wc[1]; w2[e] = wc[2]; w3[e] = wc[3];

        if (n_roll > nt) {
            ink2_write_roll_k4(cell_slot0, slot_stride_f, cell_s1, cell_s2, n_roll, nt, 0, s, c, st0[e], st1[e], st2[e]);
        }
    }

    for (int t = 0; t < nt; ++t) {
        const int64_t tok = (int64_t) s * nt + t;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        if constexpr (has_dynamic) {
            const float * d_t = dynamic + (tok * dyn_heads + h) * 4;
            d0 = d_t[0]; d1 = d_t[1]; d2 = d_t[2]; d3 = d_t[3];
        }

        float vals[elems_per_lane];
        float sq = 0.0f;
#pragma unroll
        for (int e = 0; e < elems_per_lane; ++e) {
            const int c = h * hd + e * WAVE + lane;
            const float s3 = cur[tok * C + c];
            float y = fmaf(st0[e], w0[e], fmaf(st1[e], w1[e], fmaf(st2[e], w2[e], s3 * w3[e])));
            if constexpr (has_dynamic) {
                y = fmaf(d0, s3, y);
                y = fmaf(d1, st2[e], y);
                y = fmaf(d2, st1[e], y);
                y = fmaf(d3, st0[e], y);
            }
            const float v = (s3 + y) * conv_scale;
            vals[e] = v;
            sq = fmaf(v, v, sq);

            ink2_write_roll_k4(cell_slot0, slot_stride_f, cell_s1, cell_s2, n_roll, nt, t + 1, s, c, st1[e], st2[e], s3);
            st0[e] = st1[e]; st1[e] = st2[e]; st2[e] = s3;
        }

        sq = warp_reduce_sum<WAVE>(sq);
        float fac;
        if constexpr (post_mode == 0) {
            fac = fminf(fmaxf(post_thr / (sqrtf(sq) + post_eps), post_cmin), post_cmax);
        } else {
            fac = rsqrtf(sq / (float) hd + post_eps);
        }

        int64_t kv_row = 0;
        if constexpr (kv_mode == 1 || kv_mode == 2) {
            kv_row = ((const int64_t *) kv_idxs_ptr)[tok];
        } else if constexpr (kv_mode == 3 || kv_mode == 4) {
            kv_row = (int64_t) ((const int32_t *) kv_idxs_ptr)[tok];
        }

#pragma unroll
        for (int e = 0; e < elems_per_lane; ++e) {
            const int c = h * hd + e * WAVE + lane;
            const float out_v = vals[e] * fac;
            if constexpr (kv_mode == 0) {
                ((float *) dst_ptr)[tok * C + c] = out_v;
            } else if constexpr (kv_mode == 1 || kv_mode == 3) {
                ((half *) dst_ptr)[kv_row * kv_s1 + c] = __float2half(out_v);
            } else {
                ((float *) dst_ptr)[kv_row * kv_s1 + c] = out_v;
            }
        }
    }
    }
}

// ====================================================================================================
// 5. Fused mix() (+ optional trailing 1x or 3x RMS_NORM + MUL(gamma))
//    Pure scalar kernarg struct + compile-time Q_FIXED -> ZERO scratch, ~24 VGPR, 8 w/s!
// ====================================================================================================
struct ink2_mix_desc {
    const float * s0, * s1, * s2, * s3, * s4, * s5, * s6, * s7;
    const float * g0, * g1, * g2;
    float *       d0, * d1, * d2;
    block_q8_1 *  q0, * q1, * q2;
};

static __device__ __forceinline__ const float * ink2_mix_get_state(const ink2_mix_desc & d, int m) {
    switch (m) {
        case 0: return d.s0;
        case 1: return d.s1;
        case 2: return d.s2;
        case 3: return d.s3;
        case 4: return d.s4;
        case 5: return d.s5;
        case 6: return d.s6;
        default: return d.s7;
    }
}

template <bool has_norm, int Q_FIXED>
__launch_bounds__(512, 2)
static __global__ void k_ink2_mix(
        const ink2_mix_desc desc,
        const float * __restrict__ query,
        float * __restrict__ dst,
        const int E, const int M, const int Q,
        const float rms_eps, const float sm_scale, const float norm_eps) {
    constexpr int  BLOCK   = 512;
    constexpr int  WAVE    = ggml_cuda_get_physical_warp_size();
    constexpr int  NWARPS  = BLOCK / WAVE;
    constexpr bool EXACT_Q = (Q_FIXED != 8);

    __shared__ float s_red_sq [INK2_FUSE_MAX_MIX_STATES][NWARPS];
    __shared__ float s_red_dot[INK2_FUSE_MAX_MIX_STATES][Q_FIXED][NWARPS];
    __shared__ float s_r      [INK2_FUSE_MAX_MIX_STATES];
    __shared__ float s_w      [Q_FIXED][INK2_FUSE_MAX_MIX_STATES];
    __shared__ float s_norm   [has_norm ? Q_FIXED : 1][NWARPS];
    __shared__ const float * s_x[INK2_FUSE_MAX_MIX_STATES];

    const int tid  = (int) threadIdx.x;
    const int warp = tid / WAVE;
    const int lane = tid % WAVE;
    const int t    = (int) blockIdx.x;
    const int64_t t_off = (int64_t) t * E;
    const bool vec4 = ((E & 3) == 0);
    const int E4 = E >> 2;

    // Phase 1: Wave-parallel across M states (1 barrier total instead of 2*M barriers).
    // Each wave handles one uniform state m_self (zero switch inside the inner loop) with float4 loads.
    const int wpm    = (M <= 1) ? NWARPS : ((M <= 2) ? (NWARPS / 2) : ((M <= 4) ? (NWARPS / 4) : (NWARPS / 8)));
    const int m_self = warp / wpm;
    const int sub_w  = warp % wpm;

    if (m_self < M) {
        const float * xm = ink2_mix_get_state(desc, m_self) + t_off;
        float sq = 0.0f;
        float dots[Q_FIXED];
#pragma unroll
        for (int q = 0; q < Q_FIXED; ++q) {
            dots[q] = 0.0f;
        }
        if (vec4) {
            const float4 * xm4 = (const float4 *) xm;
            const int stride4  = wpm * WAVE;
            const int start4   = sub_w * WAVE + lane;
            for (int e4 = start4; e4 < E4; e4 += stride4) {
                const float4 xv = xm4[e4];
                sq = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, sq))));
#pragma unroll
                for (int q = 0; q < Q_FIXED; ++q) {
                    if (EXACT_Q || q < Q) {
                        const float4 qv = ((const float4 *) (query + (int64_t) q * E))[e4];
                        dots[q] = fmaf(xv.x, qv.x, fmaf(xv.y, qv.y, fmaf(xv.z, qv.z, fmaf(xv.w, qv.w, dots[q]))));
                    }
                }
            }
        } else {
            const int stride = wpm * WAVE;
            const int start  = sub_w * WAVE + lane;
            for (int e = start; e < E; e += stride) {
                const float xv = xm[e];
                sq = fmaf(xv, xv, sq);
#pragma unroll
                for (int q = 0; q < Q_FIXED; ++q) {
                    if (EXACT_Q || q < Q) {
                        dots[q] = fmaf(xv, query[(int64_t) q * E + e], dots[q]);
                    }
                }
            }
        }
        sq = warp_reduce_sum<WAVE, true>(sq);
        if (lane == 0) {
            s_red_sq[m_self][sub_w] = sq;
        }
#pragma unroll
        for (int q = 0; q < Q_FIXED; ++q) {
            if (EXACT_Q || q < Q) {
                const float dq = warp_reduce_sum<WAVE, true>(dots[q]);
                if (lane == 0) {
                    s_red_dot[m_self][q][sub_w] = dq;
                }
            }
        }
    }
    __syncthreads();

    if (tid < M) {
        float tot_sq = 0.0f;
        for (int w = 0; w < wpm; ++w) {
            tot_sq += s_red_sq[tid][w];
        }
        s_r[tid] = rsqrtf(tot_sq / (float) E + rms_eps);
        s_x[tid] = ink2_mix_get_state(desc, tid) + t_off;
    }
    // M <= INK2_FUSE_MAX_MIX_STATES (8) and Q <= 8: both tid < M and tid < Q reside in warp 0.
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_wave_barrier();
#else
    __syncthreads();
#endif

    if (tid < Q) {
        const int q = tid;
        for (int m = 0; m < M; ++m) {
            float tot_d = 0.0f;
            for (int w = 0; w < wpm; ++w) {
                tot_d += s_red_dot[m][q][w];
            }
            s_w[q][m] = s_r[m] * tot_d * sm_scale;
        }
        float mx = s_w[q][0];
        for (int m = 1; m < M; ++m) {
            mx = fmaxf(mx, s_w[q][m]);
        }
        float sum = 0.0f;
        for (int m = 0; m < M; ++m) {
            const float ex = expf(s_w[q][m] - mx);
            s_w[q][m] = ex;
            sum += ex;
        }
        const float inv = 1.0f / sum;
        for (int m = 0; m < M; ++m) {
            s_w[q][m] = (s_w[q][m] * inv) * s_r[m];
        }
    }
    __syncthreads();

    // Phase 2: Read state pointers from LDS s_x[m] (zero switch in inner loop, <= 56 VGPR / 8 w/s!),
    // read each state ONCE across all Q outputs via float4, and fuse RMSNorm in registers when E <= 4096.
#define INK2_MIX_ACC4_ALL(E4I, ACC, QBASE, QCNT) \
    do { \
        _Pragma("unroll 2") \
        for (int m = 0; m < M; ++m) { \
            const float4 vv = ((const float4 *) s_x[m])[(E4I)]; \
            _Pragma("unroll") \
            for (int qq = 0; qq < (QCNT); ++qq) { \
                const int q_abs = (QBASE) + qq; \
                if (EXACT_Q || q_abs < Q) { \
                    const float ww = s_w[q_abs][m]; \
                    (ACC)[qq].x = fmaf(vv.x, ww, (ACC)[qq].x); \
                    (ACC)[qq].y = fmaf(vv.y, ww, (ACC)[qq].y); \
                    (ACC)[qq].z = fmaf(vv.z, ww, (ACC)[qq].z); \
                    (ACC)[qq].w = fmaf(vv.w, ww, (ACC)[qq].w); \
                } \
            } \
        } \
    } while (0)

#define INK2_MIX_ACC1_ALL(EI, ACC, QBASE, QCNT) \
    do { \
        _Pragma("unroll 2") \
        for (int m = 0; m < M; ++m) { \
            const float vv = s_x[m][(EI)]; \
            _Pragma("unroll") \
            for (int qq = 0; qq < (QCNT); ++qq) { \
                const int q_abs = (QBASE) + qq; \
                if (EXACT_Q || q_abs < Q) { \
                    (ACC)[qq] = fmaf(vv, s_w[q_abs][m], (ACC)[qq]); \
                } \
            } \
        } \
    } while (0)

    if constexpr (!has_norm) {
        if constexpr (Q_FIXED <= 4) {
            if (vec4) {
                for (int e4 = tid; e4 < E4; e4 += BLOCK) {
                    float4 acc[Q_FIXED];
#pragma unroll
                    for (int q = 0; q < Q_FIXED; ++q) {
                        acc[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                    INK2_MIX_ACC4_ALL(e4, acc, 0, Q_FIXED);
#pragma unroll
                    for (int q = 0; q < Q_FIXED; ++q) {
                        float4 * out4 = (float4 *) (dst + ((int64_t) t * Q + q) * E);
                        out4[e4] = acc[q];
                    }
                }
            } else {
                for (int e = tid; e < E; e += BLOCK) {
                    float acc[Q_FIXED];
#pragma unroll
                    for (int q = 0; q < Q_FIXED; ++q) {
                        acc[q] = 0.0f;
                    }
                    INK2_MIX_ACC1_ALL(e, acc, 0, Q_FIXED);
#pragma unroll
                    for (int q = 0; q < Q_FIXED; ++q) {
                        dst[((int64_t) t * Q + q) * E + e] = acc[q];
                    }
                }
            }
        } else {
            // Q_FIXED == 8 fallback: chunk in groups of 4 queries to stay low-VGPR & low-SGPR.
            for (int qb = 0; qb < Q; qb += 4) {
                if (vec4) {
                    for (int e4 = tid; e4 < E4; e4 += BLOCK) {
                        float4 acc[4];
#pragma unroll
                        for (int qq = 0; qq < 4; ++qq) {
                            acc[qq] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        }
                        INK2_MIX_ACC4_ALL(e4, acc, qb, 4);
#pragma unroll
                        for (int qq = 0; qq < 4; ++qq) {
                            const int q_abs = qb + qq;
                            if (q_abs < Q) {
                                float4 * out4 = (float4 *) (dst + ((int64_t) t * Q + q_abs) * E);
                                out4[e4] = acc[qq];
                            }
                        }
                    }
                } else {
                    for (int e = tid; e < E; e += BLOCK) {
                        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                        INK2_MIX_ACC1_ALL(e, acc, qb, 4);
#pragma unroll
                        for (int qq = 0; qq < 4; ++qq) {
                            const int q_abs = qb + qq;
                            if (q_abs < Q) {
                                dst[((int64_t) t * Q + q_abs) * E + e] = acc[qq];
                            }
                        }
                    }
                }
            }
        }
    } else {
        // has_norm is only instantiated for Q_FIXED == 1 or Q_FIXED == 3.
        if (vec4 && E4 <= 2 * BLOCK) {
            // Register-resident fused mix + RMSNorm: zero global read-back, 1 barrier for all Q outputs!
            const int  e4_0 = tid;
            const int  e4_1 = tid + BLOCK;
            const bool has0 = (e4_0 < E4);
            const bool has1 = (e4_1 < E4);

            float4 acc0[Q_FIXED];
            float4 acc1[Q_FIXED];
            float  nsq [Q_FIXED];
#pragma unroll
            for (int q = 0; q < Q_FIXED; ++q) {
                acc0[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                acc1[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                nsq [q] = 0.0f;
            }
            if (has0) {
                INK2_MIX_ACC4_ALL(e4_0, acc0, 0, Q_FIXED);
#pragma unroll
                for (int q = 0; q < Q_FIXED; ++q) {
                    nsq[q] = fmaf(acc0[q].x, acc0[q].x,
                             fmaf(acc0[q].y, acc0[q].y,
                             fmaf(acc0[q].z, acc0[q].z,
                             fmaf(acc0[q].w, acc0[q].w, nsq[q]))));
                }
            }
            if (has1) {
                INK2_MIX_ACC4_ALL(e4_1, acc1, 0, Q_FIXED);
#pragma unroll
                for (int q = 0; q < Q_FIXED; ++q) {
                    nsq[q] = fmaf(acc1[q].x, acc1[q].x,
                             fmaf(acc1[q].y, acc1[q].y,
                             fmaf(acc1[q].z, acc1[q].z,
                             fmaf(acc1[q].w, acc1[q].w, nsq[q]))));
                }
            }
#pragma unroll
            for (int q = 0; q < Q_FIXED; ++q) {
                const float r = warp_reduce_sum<WAVE, true>(nsq[q]);
                if (lane == 0) {
                    s_norm[q][warp] = r;
                }
            }
            __syncthreads();
            if (tid < Q_FIXED) {
                float tot = 0.0f;
                for (int w = 0; w < NWARPS; ++w) {
                    tot += s_norm[tid][w];
                }
                s_norm[tid][0] = rsqrtf(tot / (float) E + norm_eps);
            }
            __syncthreads();
#pragma unroll
            for (int q = 0; q < Q_FIXED; ++q) {
                const float inv_rms = s_norm[q][0];
                float4       * out4 = (float4 *)       (((q == 0) ? desc.d0 : ((q == 1) ? desc.d1 : desc.d2)) + t_off);
                const float4 * g4   = (const float4 *) ((q == 0) ? desc.g0 : ((q == 1) ? desc.g1 : desc.g2));
                if (has0) {
                    const float4 gv = g4[e4_0];
                    out4[e4_0] = make_float4(
                        acc0[q].x * inv_rms * gv.x,
                        acc0[q].y * inv_rms * gv.y,
                        acc0[q].z * inv_rms * gv.z,
                        acc0[q].w * inv_rms * gv.w);
                }
                if (has1) {
                    const float4 gv = g4[e4_1];
                    out4[e4_1] = make_float4(
                        acc1[q].x * inv_rms * gv.x,
                        acc1[q].y * inv_rms * gv.y,
                        acc1[q].z * inv_rms * gv.z,
                        acc1[q].w * inv_rms * gv.w);
                }
            }
        } else {
            // General fallback for E > 4096 or E % 4 != 0 (single-pass state loads + 1 norm barrier).
            float nsq[Q_FIXED];
#pragma unroll
            for (int q = 0; q < Q_FIXED; ++q) {
                nsq[q] = 0.0f;
            }
            if (vec4) {
                for (int e4 = tid; e4 < E4; e4 += BLOCK) {
                    float4 acc[Q_FIXED];
#pragma unroll
                    for (int q = 0; q < Q_FIXED; ++q) {
                        acc[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                    INK2_MIX_ACC4_ALL(e4, acc, 0, Q_FIXED);
#pragma unroll
                    for (int q = 0; q < Q_FIXED; ++q) {
                        float4 * out4 = (float4 *) (((q == 0) ? desc.d0 : ((q == 1) ? desc.d1 : desc.d2)) + t_off);
                        out4[e4] = acc[q];
                        nsq[q] = fmaf(acc[q].x, acc[q].x,
                                 fmaf(acc[q].y, acc[q].y,
                                 fmaf(acc[q].z, acc[q].z,
                                 fmaf(acc[q].w, acc[q].w, nsq[q]))));
                    }
                }
            } else {
                for (int e = tid; e < E; e += BLOCK) {
                    float acc[Q_FIXED];
#pragma unroll
                    for (int q = 0; q < Q_FIXED; ++q) {
                        acc[q] = 0.0f;
                    }
                    INK2_MIX_ACC1_ALL(e, acc, 0, Q_FIXED);
#pragma unroll
                    for (int q = 0; q < Q_FIXED; ++q) {
                        float * out_q = ((q == 0) ? desc.d0 : ((q == 1) ? desc.d1 : desc.d2)) + t_off;
                        out_q[e] = acc[q];
                        nsq[q] = fmaf(acc[q], acc[q], nsq[q]);
                    }
                }
            }
#pragma unroll
            for (int q = 0; q < Q_FIXED; ++q) {
                const float r = warp_reduce_sum<WAVE, true>(nsq[q]);
                if (lane == 0) {
                    s_norm[q][warp] = r;
                }
            }
            __syncthreads();
            if (tid < Q_FIXED) {
                float tot = 0.0f;
                for (int w = 0; w < NWARPS; ++w) {
                    tot += s_norm[tid][w];
                }
                s_norm[tid][0] = rsqrtf(tot / (float) E + norm_eps);
            }
            __syncthreads();
#pragma unroll
            for (int q = 0; q < Q_FIXED; ++q) {
                const float inv_rms = s_norm[q][0];
                float       * out_q = ((q == 0) ? desc.d0 : ((q == 1) ? desc.d1 : desc.d2)) + t_off;
                const float * gamma =  (q == 0) ? desc.g0 : ((q == 1) ? desc.g1 : desc.g2);
                if (vec4) {
                    float4       * out4 = (float4 *) out_q;
                    const float4 * g4   = (const float4 *) gamma;
                    for (int e4 = tid; e4 < E4; e4 += BLOCK) {
                        const float4 ov = out4[e4];
                        const float4 gv = g4[e4];
                        out4[e4] = make_float4(
                            ov.x * inv_rms * gv.x,
                            ov.y * inv_rms * gv.y,
                            ov.z * inv_rms * gv.z,
                            ov.w * inv_rms * gv.w);
                    }
                } else {
                    for (int e = tid; e < E; e += BLOCK) {
                        out_q[e] = out_q[e] * inv_rms * gamma[e];
                    }
                }
            }
        }
    }

#undef INK2_MIX_ACC1_ALL
#undef INK2_MIX_ACC4_ALL
}

// WAVE 18D (GGML_CUDA_INK2_MIX_1PASS=1): Single-pass register-resident mix() for Ink2 E=2304 (E4=576=9x64) on CDNA2.
// Eliminates the 2nd global read pass over all M states, Wave-0's 2x Phase-2 straggler (e4_1=tid+512), idle Phase-1
// waves when M=3/5/6/7, and cuts barriers from 2 -> 1 (!has_norm) and 4 -> 2 (has_norm) via in-wave lane-packed softmax.
template <bool has_norm, int Q_FIXED>
__launch_bounds__(576, 2)
static __global__ void k_ink2_mix_e2304_1pass(
        const ink2_mix_desc desc,
        const float * __restrict__ query,
        float * __restrict__ dst,
        const int M,
        const float rms_eps, const float sm_scale, const float norm_eps) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    static_assert(Q_FIXED >= 1 && Q_FIXED <= 4, "k_ink2_mix_e2304_1pass supports Q_FIXED in 1..4");
    constexpr int E      = 2304;
    constexpr int NWARPS = 9; // 576 / 64

    __shared__ float s_red_sq [INK2_FUSE_MAX_MIX_STATES][NWARPS];
    __shared__ float s_red_dot[INK2_FUSE_MAX_MIX_STATES][Q_FIXED][NWARPS];
    __shared__ float s_norm   [has_norm ? Q_FIXED : 1][NWARPS];

    const int     tid   = (int) threadIdx.x;
    const int     warp  = tid >> 6;
    const int     lane  = tid & 63;
    const int     t     = (int) blockIdx.x;
    const int64_t t_off = (int64_t) t * E;

    // Issue all M state float4 loads and all Q_FIXED query float4 loads up front to overlap memory latency.
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 x0 = z4, x1 = z4, x2 = z4, x3 = z4;
    float4 x4 = z4, x5 = z4, x6 = z4, x7 = z4;
    if (M > 0) { x0 = ((const float4 *) (desc.s0 + t_off))[tid]; }
    if (M > 1) { x1 = ((const float4 *) (desc.s1 + t_off))[tid]; }
    if (M > 2) { x2 = ((const float4 *) (desc.s2 + t_off))[tid]; }
    if (M > 3) { x3 = ((const float4 *) (desc.s3 + t_off))[tid]; }
    if (M > 4) { x4 = ((const float4 *) (desc.s4 + t_off))[tid]; }
    if (M > 5) { x5 = ((const float4 *) (desc.s5 + t_off))[tid]; }
    if (M > 6) { x6 = ((const float4 *) (desc.s6 + t_off))[tid]; }
    if (M > 7) { x7 = ((const float4 *) (desc.s7 + t_off))[tid]; }

    float4 q0 = z4, q1 = z4, q2 = z4, q3 = z4;
    if constexpr (Q_FIXED > 0) { q0 = ((const float4 *) (query + (int64_t) 0 * E))[tid]; }
    if constexpr (Q_FIXED > 1) { q1 = ((const float4 *) (query + (int64_t) 1 * E))[tid]; }
    if constexpr (Q_FIXED > 2) { q2 = ((const float4 *) (query + (int64_t) 2 * E))[tid]; }
    if constexpr (Q_FIXED > 3) { q3 = ((const float4 *) (query + (int64_t) 3 * E))[tid]; }

    auto dot4 = [](const float4 a, const float4 b) __attribute__((always_inline)) {
        return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
    };

#define INK2_1P_REDUCE_M(IDX, XV) \
    do { \
        if (M > (IDX)) { \
            const float r_sq = warp_reduce_sum<64, true>(dot4((XV), (XV))); \
            if (lane == 0) { s_red_sq[(IDX)][warp] = r_sq; } \
            if constexpr (Q_FIXED > 0) { \
                const float r_d = warp_reduce_sum<64, true>(dot4((XV), q0)); \
                if (lane == 0) { s_red_dot[(IDX)][0][warp] = r_d; } \
            } \
            if constexpr (Q_FIXED > 1) { \
                const float r_d = warp_reduce_sum<64, true>(dot4((XV), q1)); \
                if (lane == 0) { s_red_dot[(IDX)][1][warp] = r_d; } \
            } \
            if constexpr (Q_FIXED > 2) { \
                const float r_d = warp_reduce_sum<64, true>(dot4((XV), q2)); \
                if (lane == 0) { s_red_dot[(IDX)][2][warp] = r_d; } \
            } \
            if constexpr (Q_FIXED > 3) { \
                const float r_d = warp_reduce_sum<64, true>(dot4((XV), q3)); \
                if (lane == 0) { s_red_dot[(IDX)][3][warp] = r_d; } \
            } \
        } \
    } while (0)

    INK2_1P_REDUCE_M(0, x0);
    INK2_1P_REDUCE_M(1, x1);
    INK2_1P_REDUCE_M(2, x2);
    INK2_1P_REDUCE_M(3, x3);
    INK2_1P_REDUCE_M(4, x4);
    INK2_1P_REDUCE_M(5, x5);
    INK2_1P_REDUCE_M(6, x6);
    INK2_1P_REDUCE_M(7, x7);
#undef INK2_1P_REDUCE_M

    // Barrier #1: all 9 waves' partial sums visible in LDS.
    __syncthreads();

    // Every wave computes all (q, m) softmax weights in parallel across lanes 0..Q_FIXED*8-1 (no Barrier #2!).
    const int q_lane = lane >> 3;
    const int m_lane = lane & 7;
    float r_m   = 0.0f;
    float logit = -INFINITY;
    if (q_lane < Q_FIXED && m_lane < M) {
        const float tot_sq =
            s_red_sq[m_lane][0] + s_red_sq[m_lane][1] + s_red_sq[m_lane][2] +
            s_red_sq[m_lane][3] + s_red_sq[m_lane][4] + s_red_sq[m_lane][5] +
            s_red_sq[m_lane][6] + s_red_sq[m_lane][7] + s_red_sq[m_lane][8];
        r_m = rsqrtf(tot_sq / (float) E + rms_eps);
        const float tot_d =
            s_red_dot[m_lane][q_lane][0] + s_red_dot[m_lane][q_lane][1] + s_red_dot[m_lane][q_lane][2] +
            s_red_dot[m_lane][q_lane][3] + s_red_dot[m_lane][q_lane][4] + s_red_dot[m_lane][q_lane][5] +
            s_red_dot[m_lane][q_lane][6] + s_red_dot[m_lane][q_lane][7] + s_red_dot[m_lane][q_lane][8];
        logit = r_m * tot_d * sm_scale;
    }
    const float mx     = warp_reduce_max<8>(logit);
    const float ex     = (q_lane < Q_FIXED && m_lane < M) ? expf(logit - mx) : 0.0f;
    const float sm_sum = warp_reduce_sum<8>(ex);
    const float w_qm   = (q_lane < Q_FIXED && m_lane < M) ? ((ex * (1.0f / sm_sum)) * r_m) : 0.0f;

    // Phase 2: Accumulate directly from register-resident x0..x7 (zero 2nd memory pass!).
    float4 acc0 = z4, acc1 = z4, acc2 = z4, acc3 = z4;
#define INK2_1P_ACC_M(IDX, XV) \
    do { \
        if (M > (IDX)) { \
            if constexpr (Q_FIXED > 0) { \
                const float w = __shfl(w_qm, 0 * 8 + (IDX), 64); \
                acc0.x = fmaf((XV).x, w, acc0.x); acc0.y = fmaf((XV).y, w, acc0.y); \
                acc0.z = fmaf((XV).z, w, acc0.z); acc0.w = fmaf((XV).w, w, acc0.w); \
            } \
            if constexpr (Q_FIXED > 1) { \
                const float w = __shfl(w_qm, 1 * 8 + (IDX), 64); \
                acc1.x = fmaf((XV).x, w, acc1.x); acc1.y = fmaf((XV).y, w, acc1.y); \
                acc1.z = fmaf((XV).z, w, acc1.z); acc1.w = fmaf((XV).w, w, acc1.w); \
            } \
            if constexpr (Q_FIXED > 2) { \
                const float w = __shfl(w_qm, 2 * 8 + (IDX), 64); \
                acc2.x = fmaf((XV).x, w, acc2.x); acc2.y = fmaf((XV).y, w, acc2.y); \
                acc2.z = fmaf((XV).z, w, acc2.z); acc2.w = fmaf((XV).w, w, acc2.w); \
            } \
            if constexpr (Q_FIXED > 3) { \
                const float w = __shfl(w_qm, 3 * 8 + (IDX), 64); \
                acc3.x = fmaf((XV).x, w, acc3.x); acc3.y = fmaf((XV).y, w, acc3.y); \
                acc3.z = fmaf((XV).z, w, acc3.z); acc3.w = fmaf((XV).w, w, acc3.w); \
            } \
        } \
    } while (0)

    INK2_1P_ACC_M(0, x0);
    INK2_1P_ACC_M(1, x1);
    INK2_1P_ACC_M(2, x2);
    INK2_1P_ACC_M(3, x3);
    INK2_1P_ACC_M(4, x4);
    INK2_1P_ACC_M(5, x5);
    INK2_1P_ACC_M(6, x6);
    INK2_1P_ACC_M(7, x7);
#undef INK2_1P_ACC_M

    if constexpr (!has_norm) {
        if constexpr (Q_FIXED > 0) { ((float4 *) (dst + ((int64_t) t * Q_FIXED + 0) * E))[tid] = acc0; }
        if constexpr (Q_FIXED > 1) { ((float4 *) (dst + ((int64_t) t * Q_FIXED + 1) * E))[tid] = acc1; }
        if constexpr (Q_FIXED > 2) { ((float4 *) (dst + ((int64_t) t * Q_FIXED + 2) * E))[tid] = acc2; }
        if constexpr (Q_FIXED > 3) { ((float4 *) (dst + ((int64_t) t * Q_FIXED + 3) * E))[tid] = acc3; }
    } else {
        // Phase 3: Fused RMSNorm + gamma with ONLY 1 barrier (Barrier #2 total!).
        if constexpr (Q_FIXED > 0) {
            const float r = warp_reduce_sum<64, true>(dot4(acc0, acc0));
            if (lane == 0) { s_norm[0][warp] = r; }
        }
        if constexpr (Q_FIXED > 1) {
            const float r = warp_reduce_sum<64, true>(dot4(acc1, acc1));
            if (lane == 0) { s_norm[1][warp] = r; }
        }
        if constexpr (Q_FIXED > 2) {
            const float r = warp_reduce_sum<64, true>(dot4(acc2, acc2));
            if (lane == 0) { s_norm[2][warp] = r; }
        }
        __syncthreads();

        float inv_rms_lane = 0.0f;
        if (lane < Q_FIXED) {
            const float tot =
                s_norm[lane][0] + s_norm[lane][1] + s_norm[lane][2] +
                s_norm[lane][3] + s_norm[lane][4] + s_norm[lane][5] +
                s_norm[lane][6] + s_norm[lane][7] + s_norm[lane][8];
            inv_rms_lane = rsqrtf(tot / (float) E + norm_eps);
        }
        constexpr int64_t Q_ROW_BLOCKS = GGML_PAD(E, MATRIX_ROW_PADDING) / QK8_1;
        if constexpr (Q_FIXED > 0) {
            const float  inv_rms = __shfl(inv_rms_lane, 0, 64);
            const float4 gv      = ((const float4 *) desc.g0)[tid];
            const float4 ov      = make_float4(
                acc0.x * inv_rms * gv.x, acc0.y * inv_rms * gv.y,
                acc0.z * inv_rms * gv.z, acc0.w * inv_rms * gv.w);
            ((float4 *) (desc.d0 + t_off))[tid] = ov;
            if (desc.q0 != nullptr) {
                ink2_q8_1_write_e2304_8x4_ds2(ov, desc.q0 + (int64_t) t * Q_ROW_BLOCKS, tid);
            }
        }
        if constexpr (Q_FIXED > 1) {
            const float  inv_rms = __shfl(inv_rms_lane, 1, 64);
            const float4 gv      = ((const float4 *) desc.g1)[tid];
            const float4 ov      = make_float4(
                acc1.x * inv_rms * gv.x, acc1.y * inv_rms * gv.y,
                acc1.z * inv_rms * gv.z, acc1.w * inv_rms * gv.w);
            ((float4 *) (desc.d1 + t_off))[tid] = ov;
            if (desc.q1 != nullptr) {
                ink2_q8_1_write_e2304_8x4_ds2(ov, desc.q1 + (int64_t) t * Q_ROW_BLOCKS, tid);
            }
        }
        if constexpr (Q_FIXED > 2) {
            const float  inv_rms = __shfl(inv_rms_lane, 2, 64);
            const float4 gv      = ((const float4 *) desc.g2)[tid];
            const float4 ov      = make_float4(
                acc2.x * inv_rms * gv.x, acc2.y * inv_rms * gv.y,
                acc2.z * inv_rms * gv.z, acc2.w * inv_rms * gv.w);
            ((float4 *) (desc.d2 + t_off))[tid] = ov;
            if (desc.q2 != nullptr) {
                ink2_q8_1_write_e2304_8x4_ds2(ov, desc.q2 + (int64_t) t * Q_ROW_BLOCKS, tid);
            }
        }
    }
#else
    GGML_UNUSED_VARS(desc, query, dst, M, rms_eps, sm_scale, norm_eps);
    NO_DEVICE_CODE;
#endif
}

// ====================================================================================================
// 6. Fused control() & control_3x() — scalar fields (zero array scratch!), 2 fast multi-CU kernels
//    Single-token path uses float4 + overlapped RPW=4 loads; batched path tiles T to share wd/wg/wf!
// ====================================================================================================
struct ink2_ctrl_batch_desc {
    const float * cur0, * cur1, * cur2;
    const float * msg0, * msg1, * msg2;
    const float * wd0,  * wd1,  * wd2;
    const float * wg0,  * wg1,  * wg2;
    const float * wf0,  * wf1,  * wf2;
    float *       g0,   * g1,   * g2;
    float *       d0,   * d1,   * d2;
    int64_t       cs0,    cs1,    cs2;
    int64_t       ms0,    ms1,    ms2;
};

__launch_bounds__(256, 2)
static __global__ void k_ink2_ctrl_down(
        const ink2_ctrl_batch_desc d, const int E, const int R, const float eps) {
    constexpr int BLOCK  = 256;
    constexpr int WAVE   = ggml_cuda_get_physical_warp_size();
    constexpr int NWARPS = BLOCK / WAVE;
    __shared__ float s_red[NWARPS * 4];

    const int r    = (int) blockIdx.x;
    const int c    = (int) blockIdx.y;
    const int t    = (int) blockIdx.z;
    const int tid  = (int) threadIdx.x;
    const int warp = tid / WAVE;
    const int lane = tid % WAVE;

    const float * cur_b = (c == 0) ? d.cur0 : ((c == 1) ? d.cur1 : d.cur2);
    const float * msg_b = (c == 0) ? d.msg0 : ((c == 1) ? d.msg1 : d.msg2);
    const float * wd_b  = (c == 0) ? d.wd0  : ((c == 1) ? d.wd1  : d.wd2);
    float       * g_b   = (c == 0) ? d.g0   : ((c == 1) ? d.g1   : d.g2);
    const int64_t cs    = (c == 0) ? d.cs0  : ((c == 1) ? d.cs1  : d.cs2);
    const int64_t ms    = (c == 0) ? d.ms0  : ((c == 1) ? d.ms1  : d.ms2);

    const float * cur_t = cur_b + (int64_t) t * cs;
    const float * msg_t = msg_b + (int64_t) t * ms;
    const float * wd_r0 = wd_b  + (int64_t) r * (2 * E);
    const float * wd_r1 = wd_r0 + E;

    float sq_c = 0.0f, sq_m = 0.0f, dot_c = 0.0f, dot_m = 0.0f;
    if (((E | (int) cs | (int) ms) & 3) == 0) {
        const int E4 = E >> 2;
        const float4 * cur4 = (const float4 *) cur_t;
        const float4 * msg4 = (const float4 *) msg_t;
        const float4 * w0_4 = (const float4 *) wd_r0;
        const float4 * w1_4 = (const float4 *) wd_r1;
        for (int e4 = tid; e4 < E4; e4 += BLOCK) {
            const float4 cv = cur4[e4];
            const float4 mv = msg4[e4];
            const float4 w0 = w0_4[e4];
            const float4 w1 = w1_4[e4];
            sq_c  = fmaf(cv.x, cv.x, fmaf(cv.y, cv.y, fmaf(cv.z, cv.z, fmaf(cv.w, cv.w, sq_c))));
            sq_m  = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, sq_m))));
            dot_c = fmaf(w0.x, cv.x, fmaf(w0.y, cv.y, fmaf(w0.z, cv.z, fmaf(w0.w, cv.w, dot_c))));
            dot_m = fmaf(w1.x, mv.x, fmaf(w1.y, mv.y, fmaf(w1.z, mv.z, fmaf(w1.w, mv.w, dot_m))));
        }
    } else {
        for (int e = tid; e < E; e += BLOCK) {
            const float cv = cur_t[e];
            const float mv = msg_t[e];
            sq_c  = fmaf(cv, cv, sq_c);
            sq_m  = fmaf(mv, mv, sq_m);
            dot_c = fmaf(wd_r0[e], cv, dot_c);
            dot_m = fmaf(wd_r1[e], mv, dot_m);
        }
    }

    sq_c  = warp_reduce_sum<WAVE, true>(sq_c);
    sq_m  = warp_reduce_sum<WAVE, true>(sq_m);
    dot_c = warp_reduce_sum<WAVE, true>(dot_c);
    dot_m = warp_reduce_sum<WAVE, true>(dot_m);
    if (lane == 0) {
        s_red[warp * 4 + 0] = sq_c;
        s_red[warp * 4 + 1] = sq_m;
        s_red[warp * 4 + 2] = dot_c;
        s_red[warp * 4 + 3] = dot_m;
    }
    __syncthreads();
    if (tid == 0) {
        float sc = 0.0f, sm = 0.0f, dc = 0.0f, dm = 0.0f;
        for (int w = 0; w < NWARPS; ++w) {
            sc += s_red[w * 4 + 0];
            sm += s_red[w * 4 + 1];
            dc += s_red[w * 4 + 2];
            dm += s_red[w * 4 + 3];
        }
        const float rc = rsqrtf(sc / (float) E + eps);
        const float rm = rsqrtf(sm / (float) E + eps);
        g_b[(int64_t) t * R + r] = fmaf(rc, dc, rm * dm);
    }
}

__launch_bounds__(256, 2)
static __global__ void k_ink2_ctrl_down_batched(
        const ink2_ctrl_batch_desc d, const int E, const int R, const int T, const float eps) {
    constexpr int BLOCK  = 256;
    constexpr int WAVE   = ggml_cuda_get_physical_warp_size();
    constexpr int NWARPS = BLOCK / WAVE;
    constexpr int T_TILE = 4;
    __shared__ float s_red[NWARPS][T_TILE * 4];

    const int r    = (int) blockIdx.x;
    const int c    = (int) blockIdx.y;
    const int t0   = (int) blockIdx.z * T_TILE;
    const int nt   = (T - t0 < T_TILE) ? (T - t0) : T_TILE;
    const int tid  = (int) threadIdx.x;
    const int warp = tid / WAVE;
    const int lane = tid % WAVE;

    const float * cur_b = (c == 0) ? d.cur0 : ((c == 1) ? d.cur1 : d.cur2);
    const float * msg_b = (c == 0) ? d.msg0 : ((c == 1) ? d.msg1 : d.msg2);
    const float * wd_b  = (c == 0) ? d.wd0  : ((c == 1) ? d.wd1  : d.wd2);
    float       * g_b   = (c == 0) ? d.g0   : ((c == 1) ? d.g1   : d.g2);
    const int64_t cs    = (c == 0) ? d.cs0  : ((c == 1) ? d.cs1  : d.cs2);
    const int64_t ms    = (c == 0) ? d.ms0  : ((c == 1) ? d.ms1  : d.ms2);

    const float * wd_r0 = wd_b + (int64_t) r * (2 * E);
    const float * wd_r1 = wd_r0 + E;

    float sq_c[T_TILE]  = { 0.0f, 0.0f, 0.0f, 0.0f };
    float sq_m[T_TILE]  = { 0.0f, 0.0f, 0.0f, 0.0f };
    float dot_c[T_TILE] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float dot_m[T_TILE] = { 0.0f, 0.0f, 0.0f, 0.0f };

    if (((E | (int) cs | (int) ms) & 3) == 0) {
        const int E4 = E >> 2;
        const float4 * w0_4 = (const float4 *) wd_r0;
        const float4 * w1_4 = (const float4 *) wd_r1;
        for (int e4 = tid; e4 < E4; e4 += BLOCK) {
            // Read wd_r0 and wd_r1 ONCE from HBM across all nt <= 4 tokens in the tile!
            const float4 w0 = w0_4[e4];
            const float4 w1 = w1_4[e4];
#pragma unroll
            for (int dt = 0; dt < T_TILE; ++dt) {
                if (dt < nt) {
                    const float4 cv = ((const float4 *) (cur_b + (int64_t) (t0 + dt) * cs))[e4];
                    const float4 mv = ((const float4 *) (msg_b + (int64_t) (t0 + dt) * ms))[e4];
                    sq_c [dt] = fmaf(cv.x, cv.x, fmaf(cv.y, cv.y, fmaf(cv.z, cv.z, fmaf(cv.w, cv.w, sq_c [dt]))));
                    sq_m [dt] = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, sq_m [dt]))));
                    dot_c[dt] = fmaf(w0.x, cv.x, fmaf(w0.y, cv.y, fmaf(w0.z, cv.z, fmaf(w0.w, cv.w, dot_c[dt]))));
                    dot_m[dt] = fmaf(w1.x, mv.x, fmaf(w1.y, mv.y, fmaf(w1.z, mv.z, fmaf(w1.w, mv.w, dot_m[dt]))));
                }
            }
        }
    } else {
        for (int e = tid; e < E; e += BLOCK) {
            const float w0 = wd_r0[e];
            const float w1 = wd_r1[e];
#pragma unroll
            for (int dt = 0; dt < T_TILE; ++dt) {
                if (dt < nt) {
                    const float cv = cur_b[(int64_t) (t0 + dt) * cs + e];
                    const float mv = msg_b[(int64_t) (t0 + dt) * ms + e];
                    sq_c [dt] = fmaf(cv, cv, sq_c [dt]);
                    sq_m [dt] = fmaf(mv, mv, sq_m [dt]);
                    dot_c[dt] = fmaf(w0, cv, dot_c[dt]);
                    dot_m[dt] = fmaf(w1, mv, dot_m[dt]);
                }
            }
        }
    }

#pragma unroll
    for (int dt = 0; dt < T_TILE; ++dt) {
        if (dt < nt) {
            const float sc = warp_reduce_sum<WAVE, true>(sq_c[dt]);
            const float sm = warp_reduce_sum<WAVE, true>(sq_m[dt]);
            const float dc = warp_reduce_sum<WAVE, true>(dot_c[dt]);
            const float dm = warp_reduce_sum<WAVE, true>(dot_m[dt]);
            if (lane == 0) {
                s_red[warp][dt * 4 + 0] = sc;
                s_red[warp][dt * 4 + 1] = sm;
                s_red[warp][dt * 4 + 2] = dc;
                s_red[warp][dt * 4 + 3] = dm;
            }
        }
    }
    __syncthreads();
    if (tid < nt) {
        const int dt = tid;
        float sc = 0.0f, sm = 0.0f, dc = 0.0f, dm = 0.0f;
        for (int w = 0; w < NWARPS; ++w) {
            sc += s_red[w][dt * 4 + 0];
            sm += s_red[w][dt * 4 + 1];
            dc += s_red[w][dt * 4 + 2];
            dm += s_red[w][dt * 4 + 3];
        }
        const float rc = rsqrtf(sc / (float) E + eps);
        const float rm = rsqrtf(sm / (float) E + eps);
        g_b[(int64_t) (t0 + dt) * R + r] = fmaf(rc, dc, rm * dm);
    }
}

__launch_bounds__(4 * ggml_cuda_get_physical_warp_size(), 2)
static __global__ void k_ink2_ctrl_apply(
        const ink2_ctrl_batch_desc d, const int E, const int R) {
    constexpr int WAVE   = ggml_cuda_get_physical_warp_size();
    constexpr int NWARPS = 4;
    constexpr int RPW    = 4;
    const int row0 = ((int) blockIdx.x * NWARPS + (int) threadIdx.y) * RPW;
    const int c    = (int) blockIdx.y;
    const int t    = (int) blockIdx.z;
    const int lane = (int) threadIdx.x;
    if (row0 >= E) {
        return;
    }

    const float * cur_b = (c == 0) ? d.cur0 : ((c == 1) ? d.cur1 : d.cur2);
    const float * msg_b = (c == 0) ? d.msg0 : ((c == 1) ? d.msg1 : d.msg2);
    const float * wg    = (c == 0) ? d.wg0  : ((c == 1) ? d.wg1  : d.wg2);
    const float * wf    = (c == 0) ? d.wf0  : ((c == 1) ? d.wf1  : d.wf2);
    const float * g_b   = (c == 0) ? d.g0   : ((c == 1) ? d.g1   : d.g2);
    float       * d_b   = (c == 0) ? d.d0   : ((c == 1) ? d.d1   : d.d2);
    const int64_t cs    = (c == 0) ? d.cs0  : ((c == 1) ? d.cs1  : d.cs2);
    const int64_t ms    = (c == 0) ? d.ms0  : ((c == 1) ? d.ms1  : d.ms2);

    const float * gate_t = g_b   + (int64_t) t * R;
    const float * cur_t  = cur_b + (int64_t) t * cs;
    const float * msg_t  = msg_b + (int64_t) t * ms;
    float       * dst_t  = d_b   + (int64_t) t * E;

    if (R == WAVE) {
        const float gl = gate_t[lane];
        if (row0 + RPW <= E) {
            // Overlap all 8 weight loads in flight before running DPP reductions!
            float wgl[RPW];
            float wfl[RPW];
#pragma unroll
            for (int i = 0; i < RPW; ++i) {
                const int64_t off = (int64_t) (row0 + i) * R + lane;
                wgl[i] = wg[off];
                wfl[i] = wf[off];
            }
#pragma unroll
            for (int i = 0; i < RPW; ++i) {
                const int e = row0 + i;
                const float g_sum = warp_reduce_sum<WAVE, true>(wgl[i] * gl);
                const float f_sum = warp_reduce_sum<WAVE, true>(wfl[i] * gl);
                if (lane == 0) {
                    const float gain   = tanhf(g_sum);
                    const float forget = tanhf(f_sum);
                    const float cv     = cur_t[e];
                    const float mv     = msg_t[e];
                    dst_t[e] = (cv - forget * cv) + gain * mv;
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < RPW; ++i) {
                const int e = row0 + i;
                if (e >= E) break;
                const float g_sum = warp_reduce_sum<WAVE, true>(wg[(int64_t) e * R + lane] * gl);
                const float f_sum = warp_reduce_sum<WAVE, true>(wf[(int64_t) e * R + lane] * gl);
                if (lane == 0) {
                    const float gain   = tanhf(g_sum);
                    const float forget = tanhf(f_sum);
                    const float cv     = cur_t[e];
                    const float mv     = msg_t[e];
                    dst_t[e] = (cv - forget * cv) + gain * mv;
                }
            }
        }
        return;
    }

    for (int i = 0; i < RPW; ++i) {
        const int e = row0 + i;
        if (e >= E) break;
        float g_acc = 0.0f, f_acc = 0.0f;
        for (int k = lane; k < R; k += WAVE) {
            const float gk = gate_t[k];
            g_acc = fmaf(wg[(int64_t) e * R + k], gk, g_acc);
            f_acc = fmaf(wf[(int64_t) e * R + k], gk, f_acc);
        }
        const float g_sum = warp_reduce_sum<WAVE, true>(g_acc);
        const float f_sum = warp_reduce_sum<WAVE, true>(f_acc);
        if (lane == 0) {
            const float gain   = tanhf(g_sum);
            const float forget = tanhf(f_sum);
            const float cv     = cur_t[e];
            const float mv     = msg_t[e];
            dst_t[e] = (cv - forget * cv) + gain * mv;
        }
    }
}

__launch_bounds__(4 * ggml_cuda_get_physical_warp_size(), 2)
static __global__ void k_ink2_ctrl_apply_batched(
        const ink2_ctrl_batch_desc d, const int E, const int R, const int T) {
    constexpr int WAVE   = ggml_cuda_get_physical_warp_size();
    constexpr int NWARPS = 4;
    constexpr int RPW    = 4;
    constexpr int T_TILE = 8;
    __shared__ float s_gate[T_TILE * WAVE];

    const int row0 = ((int) blockIdx.x * NWARPS + (int) threadIdx.y) * RPW;
    const int c    = (int) blockIdx.y;
    const int t0   = (int) blockIdx.z * T_TILE;
    const int nt   = (T - t0 < T_TILE) ? (T - t0) : T_TILE;
    const int lane = (int) threadIdx.x;
    const int tid  = (int) threadIdx.y * WAVE + lane;

    const float * cur_b = (c == 0) ? d.cur0 : ((c == 1) ? d.cur1 : d.cur2);
    const float * msg_b = (c == 0) ? d.msg0 : ((c == 1) ? d.msg1 : d.msg2);
    const float * wg    = (c == 0) ? d.wg0  : ((c == 1) ? d.wg1  : d.wg2);
    const float * wf    = (c == 0) ? d.wf0  : ((c == 1) ? d.wf1  : d.wf2);
    const float * g_b   = (c == 0) ? d.g0   : ((c == 1) ? d.g1   : d.g2);
    float       * d_b   = (c == 0) ? d.d0   : ((c == 1) ? d.d1   : d.d2);
    const int64_t cs    = (c == 0) ? d.cs0  : ((c == 1) ? d.cs1  : d.cs2);
    const int64_t ms    = (c == 0) ? d.ms0  : ((c == 1) ? d.ms1  : d.ms2);

    if (R == WAVE) {
        static_assert(RPW * T_TILE <= WAVE, "RPW * T_TILE must fit in one wave");
        const int total_g = nt * WAVE;
        for (int idx = tid; idx < total_g; idx += NWARPS * WAVE) {
            const int dt = idx / WAVE;
            const int k  = idx % WAVE;
            s_gate[idx] = g_b[(int64_t) (t0 + dt) * R + k];
        }
        __syncthreads();

        if (row0 >= E) {
            return;
        }
        // INK2-V3: overlap all RPW=4 wg/wf HBM loads in flight, collect all RPW*nt <= 32
        // reduced (g_sum, f_sum) pairs into distinct lanes (dt*RPW + i) with zero extra LDS,
        // then execute all tanhf() + coalesced cur/msg loads + dst stores in ONE parallel wave!
        float wgl[RPW];
        float wfl[RPW];
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int e = row0 + i;
            if (e < E) {
                wgl[i] = wg[(int64_t) e * R + lane];
                wfl[i] = wf[(int64_t) e * R + lane];
            } else {
                wgl[i] = 0.0f;
                wfl[i] = 0.0f;
            }
        }
        float my_g = 0.0f;
        float my_f = 0.0f;
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            if (row0 + i < E) {
                for (int dt = 0; dt < nt; ++dt) {
                    const float gl    = s_gate[dt * WAVE + lane];
                    const float g_sum = warp_reduce_sum<WAVE, false>(wgl[i] * gl);
                    const float f_sum = warp_reduce_sum<WAVE, false>(wfl[i] * gl);
                    if (lane == dt * RPW + i) {
                        my_g = g_sum;
                        my_f = f_sum;
                    }
                }
            }
        }
        const int i_out  = lane % RPW;
        const int dt_out = lane / RPW;
        if (dt_out < nt) {
            const int e_out = row0 + i_out;
            if (e_out < E) {
                const int   t_abs  = t0 + dt_out;
                const float gain   = tanhf(my_g);
                const float forget = tanhf(my_f);
                const float cv     = cur_b[(int64_t) t_abs * cs + e_out];
                const float mv     = msg_b[(int64_t) t_abs * ms + e_out];
                d_b[(int64_t) t_abs * E + e_out] = (cv - forget * cv) + gain * mv;
            }
        }
        return;
    }

    if (row0 >= E) {
        return;
    }
    for (int i = 0; i < RPW; ++i) {
        const int e = row0 + i;
        if (e >= E) break;
        for (int dt = 0; dt < nt; ++dt) {
            const int t_abs = t0 + dt;
            const float * gate_t = g_b + (int64_t) t_abs * R;
            float g_acc = 0.0f, f_acc = 0.0f;
            for (int k = lane; k < R; k += WAVE) {
                const float gk = gate_t[k];
                g_acc = fmaf(wg[(int64_t) e * R + k], gk, g_acc);
                f_acc = fmaf(wf[(int64_t) e * R + k], gk, f_acc);
            }
            const float g_sum = warp_reduce_sum<WAVE, true>(g_acc);
            const float f_sum = warp_reduce_sum<WAVE, true>(f_acc);
            if (lane == 0) {
                const float gain   = tanhf(g_sum);
                const float forget = tanhf(f_sum);
                const float cv     = cur_b[(int64_t) t_abs * cs + e];
                const float mv     = msg_b[(int64_t) t_abs * ms + e];
                d_b[(int64_t) t_abs * E + e] = (cv - forget * cv) + gain * mv;
            }
        }
    }
}

// ====================================================================================================
// 7. Batched 3x RMS_NORM + MUL(gamma) — scalar fields (zero scratch!)
// ====================================================================================================
struct ink2_rn3_desc {
    const float * x0, * x1, * x2;
    const float * g0, * g1, * g2;
    float *       d0, * d1, * d2;
    block_q8_1 *  q0, * q1, * q2;
};

__launch_bounds__(256, 2)
static __global__ void k_ink2_rms_norm_3x(const ink2_rn3_desc d, const int E, const float eps) {
    constexpr int BLOCK  = 256;
    constexpr int WAVE   = ggml_cuda_get_physical_warp_size();
    constexpr int NWARPS = BLOCK / WAVE;
    __shared__ float s_red[NWARPS];

    const int t    = (int) blockIdx.x;
    const int j    = (int) blockIdx.y;
    const int tid  = (int) threadIdx.x;
    const int warp = tid / WAVE;
    const int lane = tid % WAVE;

    const float * x_b = (j == 0) ? d.x0 : ((j == 1) ? d.x1 : d.x2);
    const float * g   = (j == 0) ? d.g0 : ((j == 1) ? d.g1 : d.g2);
    float       * y_b = (j == 0) ? d.d0 : ((j == 1) ? d.d1 : d.d2);

    const float * x_t = x_b + (int64_t) t * E;
    float       * y_t = y_b + (int64_t) t * E;

    float sq = 0.0f;
    for (int e = tid; e < E; e += BLOCK) {
        const float v = x_t[e];
        sq = fmaf(v, v, sq);
    }
    sq = warp_reduce_sum<WAVE, true>(sq);
    if (lane == 0) {
        s_red[warp] = sq;
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < NWARPS; ++w) tot += s_red[w];
        s_red[0] = rsqrtf(tot / (float) E + eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];
    for (int e = tid; e < E; e += BLOCK) {
        y_t[e] = x_t[e] * inv_rms * g[e];
    }
}

#if defined(GGML_USE_HIP)
// WAVE 24C-2: Fused k_ink2_rms_norm_3x + capture-scoped Q8_1 (ds_mode=2) so Q/K/V skip quantize_q8_1_1d.
__launch_bounds__(256, 2)
static __global__ void k_ink2_rms_norm_3x_q8_1(
        const ink2_rn3_desc d, const int E, const int E_padded, const float eps) {
    constexpr int BLOCK  = 256;
    constexpr int WAVE   = ggml_cuda_get_physical_warp_size();
    constexpr int NWARPS = BLOCK / WAVE;
    __shared__ float s_red[NWARPS];

    const int t    = (int) blockIdx.x;
    const int j    = (int) blockIdx.y;
    const int tid  = (int) threadIdx.x;
    const int warp = tid / WAVE;
    const int lane = tid % WAVE;

    const float * x_b = (j == 0) ? d.x0 : ((j == 1) ? d.x1 : d.x2);
    const float * g   = (j == 0) ? d.g0 : ((j == 1) ? d.g1 : d.g2);
    float       * y_b = (j == 0) ? d.d0 : ((j == 1) ? d.d1 : d.d2);
    block_q8_1  * q_b = (j == 0) ? d.q0 : ((j == 1) ? d.q1 : d.q2);

    const float * x_t = x_b + (int64_t) t * E;
    float       * y_t = y_b + (int64_t) t * E;
    block_q8_1  * q_t = q_b ? (q_b + (int64_t) t * (E_padded / QK8_1)) : nullptr;

    float sq = 0.0f;
    for (int e = tid; e < E; e += BLOCK) {
        const float v = x_t[e];
        sq = fmaf(v, v, sq);
    }
    sq = warp_reduce_sum<WAVE, true>(sq);
    if (lane == 0) {
        s_red[warp] = sq;
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < NWARPS; ++w) tot += s_red[w];
        s_red[0] = rsqrtf(tot / (float) E + eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];
    const int   iqs     = tid & 31;

    for (int e = tid; e < E_padded; e += BLOCK) {
        const float yv = (e < E) ? (x_t[e] * inv_rms * g[e]) : 0.0f;
        if (e < E) {
            y_t[e] = yv;
        }
        if (q_t != nullptr) {
            float amax = fabsf(yv);
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                amax = fmaxf(amax, __shfl_xor(amax, offset, 32));
            }
            const float  sc = amax / 127.0f;
            const int8_t q  = !(sc > 0.0f) ? 0 : (int8_t) roundf(yv / sc);
            float        qs = (float) q;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                qs += __shfl_xor(qs, offset, 32);
            }
            const int ib = e >> 5;
            q_t[ib].qs[iqs] = q;
            if (iqs == 0) {
                q_t[ib].ds = make_half2(__float2half(sc), __short_as_half(short(qs)));
            }
        }
    }
}

// Single-pass 576T float4 + 3-DPP fast path for E=2304 on CDNA2 (eliminates 100x ds_bpermute in 256T loop).
__launch_bounds__(576, 2)
static __global__ void k_ink2_rms_norm_3x_e2304_q8_1(
        const ink2_rn3_desc d, const float eps) {
#if defined(__gfx90a__)
    constexpr int E        = 2304;
    constexpr int NWARPS   = 9;
    constexpr int P_BLOCKS = GGML_PAD(E, MATRIX_ROW_PADDING) / QK8_1;
    __shared__ float s_red[NWARPS];

    const int t    = (int) blockIdx.x;
    const int j    = (int) blockIdx.y;
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 6;
    const int lane = tid & 63;

    const float * x_b = (j == 0) ? d.x0 : ((j == 1) ? d.x1 : d.x2);
    const float * g   = (j == 0) ? d.g0 : ((j == 1) ? d.g1 : d.g2);
    float       * y_b = (j == 0) ? d.d0 : ((j == 1) ? d.d1 : d.d2);
    block_q8_1  * q_b = (j == 0) ? d.q0 : ((j == 1) ? d.q1 : d.q2);

    const float4 xv = ((const float4 *) (x_b + (int64_t) t * E))[tid];
    const float4 gv = ((const float4 *) g)[tid];
    const float  sq = warp_reduce_sum<64, true>(
        fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, xv.w * xv.w))));
    if (lane == 0) {
        s_red[warp] = sq;
    }
    __syncthreads();

    float inv_rms_lane = 0.0f;
    if (lane == 0) {
        const float tot =
            s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] +
            s_red[5] + s_red[6] + s_red[7] + s_red[8];
        inv_rms_lane = rsqrtf(tot / (float) E + eps);
    }
    const float  inv_rms = __shfl(inv_rms_lane, 0, 64);
    const float4 ov = make_float4(
        xv.x * inv_rms * gv.x, xv.y * inv_rms * gv.y,
        xv.z * inv_rms * gv.z, xv.w * inv_rms * gv.w);
    ((float4 *) (y_b + (int64_t) t * E))[tid] = ov;
    if (q_b != nullptr) {
        ink2_q8_1_write_e2304_8x4_ds2(ov, q_b + (int64_t) t * P_BLOCKS, tid);
    }
#else
    GGML_UNUSED_VARS(d, eps);
    NO_DEVICE_CODE;
#endif
}
#endif

// ====================================================================================================
// Host Dispatch & Planner Entrypoints
// ====================================================================================================
void ggml_cuda_ink2_fuse_plan(const ggml_cgraph * cgraph, ggml_cuda_ink2_plan & plan, bool check_addresses) {
    plan = ggml_cuda_ink2_plan{};
    if (!ggml_cuda_ink2_fuse_enabled()) {
        return;
    }
    ggml_ink2_fuse_plan_build(cgraph, plan, check_addresses);
    if (check_addresses && plan.n_unsafe > 0 &&
        g_ink2_fuse_n_unsafe.fetch_add((uint64_t) plan.n_unsafe, std::memory_order_relaxed) == 0) {
        GGML_LOG_INFO("ggml_cuda_ink2_fuse: C7R buffer-lifetime guard kept %d ink2 fusion(s) unfused (first graph)\n",
                      plan.n_unsafe);
    }
}

template <int post_mode, int kv_mode, bool has_dynamic, bool direct_rs>
static void dispatch_conv_k4_head_post_elems(
        const ggml_cuda_ink2_anchor & an,
        float * cell_slot0, const int64_t slot_stride_f, const int64_t cell_s1, const int64_t cell_s2,
        const int C, const int hd, const int n_heads, const int nt, const int ns,
        const int64_t past_s1, const int64_t past_s2, const int64_t kv_s1,
        void * dst_ptr, const void * kv_idxs_ptr, const int wsize, cudaStream_t stream) {
    const dim3 grid((unsigned) n_heads, (unsigned) ns, 1);
    const dim3 block((unsigned) wsize, 1, 1);
    const int elems = hd / wsize;
    const float * past_or_state = direct_rs ? (const float *) an.conv_state_buf->data : (const float *) an.conv_past->data;
    const int32_t * rs_idxs     = direct_rs ? (const int32_t *) an.conv_rs_idxs->data : nullptr;
    const float * dyn_ptr       = has_dynamic ? (const float *) an.conv_dynamic->data : nullptr;

#define LAUNCH_ELEMS(EL) \
    k_ink2_conv_k4_head_post<post_mode, kv_mode, has_dynamic, direct_rs, EL><<<grid, block, 0, stream>>>( \
        (const float *) an.conv_cur->data, past_or_state, rs_idxs, \
        (const float *) an.conv_weight->data, dyn_ptr, dst_ptr, kv_idxs_ptr, \
        cell_slot0, slot_stride_f, cell_s1, cell_s2, an.conv_n_roll, \
        C, hd, nt, an.conv_dyn_heads, past_s1, past_s2, an.conv_state_off_f, kv_s1, \
        an.conv_scale, an.conv_post_eps, an.conv_post_thr, an.conv_post_cmin, an.conv_post_cmax)

    switch (elems) {
        case 1: LAUNCH_ELEMS(1); break;
        case 2: LAUNCH_ELEMS(2); break;
        case 4: LAUNCH_ELEMS(4); break;
        default: GGML_ABORT("ink2_conv_k4_head_post: unsupported hd/wsize=%d (hd=%d wsize=%d)", elems, hd, wsize);
    }
#undef LAUNCH_ELEMS
}

void ggml_cuda_ink2_fuse_run(ggml_backend_cuda_context & ctx, const ggml_cuda_ink2_anchor & an) {
    cudaStream_t stream = ctx.stream();
    const int wsize = ggml_cuda_info().devices[ctx.device].warp_size;
    switch (an.kind) {
        case INK2_FUSE_SITU: {
            const int64_t ne0   = an.dst->ne[0];
            const int64_t ne1   = an.dst->ne[1];
            const int64_t total = ggml_nelements(an.dst);
            const int64_t g_s1  = an.situ_gate->nb[1] / sizeof(float);
            const int64_t g_s2  = an.situ_gate->nb[2] / sizeof(float);
            const int64_t u_s1  = an.situ_up->nb[1]   / sizeof(float);
            const int64_t u_s2  = an.situ_up->nb[2]   / sizeof(float);
            const float inv_beta = 1.0f / an.situ_beta;
            const float inv_lb   = an.situ_lb > 0.0f ? (1.0f / an.situ_lb) : 0.0f;
#if defined(GGML_USE_HIP)
            int64_t ne0_padded = 0;
            void * q8_1_ptr = ggml_cuda_mmvq_q8_1_graph_cache_alloc(ctx, an.dst, /*ds_mode=*/0, &ne0_padded);
            if (q8_1_ptr != nullptr && (ne0_padded % 256) == 0) {
                const int64_t nrows = an.dst->ne[1] * an.dst->ne[2];
                const dim3 grid((unsigned) (ne0_padded / 256), (unsigned) nrows, 1);
                k_ink2_situ_q8_1<<<grid, 256, 0, stream>>>(
                    (const float *) an.situ_gate->data, (const float *) an.situ_up->data,
                    (float *) an.dst->data, (block_q8_1 *) q8_1_ptr,
                    ne0, ne0_padded, ne1, g_s1, g_s2, u_s1, u_s2, an.situ_beta, inv_beta, an.situ_lb, inv_lb);
                break;
            }
#endif
            const dim3 blocks((unsigned) ((total + 255) / 256), 1, 1);
            k_ink2_situ<<<blocks, 256, 0, stream>>>(
                (const float *) an.situ_gate->data, (const float *) an.situ_up->data, (float *) an.dst->data,
                ne0, ne1, total, g_s1, g_s2, u_s1, u_s2, an.situ_beta, inv_beta, an.situ_lb, inv_lb);
        } break;

        case INK2_FUSE_CLIP: {
            const int D = (int) an.dst->ne[0];
            const int H = (int) an.dst->ne[1];
            const int T = (int) an.dst->ne[2];
            const dim3 grid((unsigned) H, (unsigned) T, 1);
            k_ink2_clip<<<grid, (unsigned) wsize, 0, stream>>>(
                (const float *) an.clip_in->data,
                an.clip_scale ? (const float *) an.clip_scale->data : nullptr,
                an.clip_tau   ? (const float *) an.clip_tau->data   : nullptr,
                (float *) an.dst->data, D, H, an.clip_eps, an.clip_thr, an.clip_cmin, an.clip_cmax);
        } break;

        case INK2_FUSE_REL_BIAS_FA_MASK: {
            const int nr      = (int) an.rb_rel_bias->ne[0];
            const int extent  = (int) an.rb_rel_bias->ne[1];
            const int n_kv    = (int) an.dst->ne[0];
            const int n_tps   = (int) an.dst->ne[1];
            const int nh      = (int) an.dst->ne[2];
            const int streams = (int) an.dst->ne[3];
            const int T       = n_tps * streams;
            const bool mask_f16 = (an.rb_mask->type == GGML_TYPE_F16);
            const size_t mts    = ggml_type_size(an.rb_mask->type);
            const int64_t mask_s1 = an.rb_mask->nb[1] / mts;
            const int64_t mask_s3 = an.rb_mask->nb[3] / mts;
            const int mask_ne3    = (int) an.rb_mask->ne[3];
            const dim3 grid((unsigned) ((n_kv + wsize - 1) / wsize), (unsigned) nh, (unsigned) T);

            const float * r_scale = an.rb_r_scale ? (const float *) an.rb_r_scale->data : nullptr;
            const float * r_tau   = an.rb_r_tau   ? (const float *) an.rb_r_tau->data   : nullptr;

            const size_t v2_smem_floats = (size_t) nh * (size_t) nr + (size_t) nh;
            if (ink2_rel_bias_v2_enabled() && v2_smem_floats <= 4096) {
                const dim3 grid_v2((unsigned) ((n_kv + 1023) / 1024), (unsigned) T, 1);
                const size_t smem_bytes = v2_smem_floats * sizeof(float);

#define LAUNCH_RB_V2(MF16, FRC) \
    k_ink2_rel_bias_fa_mask_v2<MF16, FRC><<<grid_v2, 256, smem_bytes, stream>>>( \
        (const float *) an.rb_rel_bias->data, (const float *) an.rb_r->data, r_scale, r_tau, \
        (const float *) an.rb_sinks->data, (const int32_t *) an.rb_distances->data, \
        an.rb_mask->data, (half *) an.dst->data, nr, extent, n_kv, n_tps, nh, \
        mask_s1, mask_s3, mask_ne3, an.rb_r_eps, an.rb_r_thr, an.rb_r_cmin, an.rb_r_cmax)

                if (mask_f16) {
                    if (an.rb_fuse_r_clip) { LAUNCH_RB_V2(true,  true);  }
                    else                   { LAUNCH_RB_V2(true,  false); }
                } else {
                    if (an.rb_fuse_r_clip) { LAUNCH_RB_V2(false, true);  }
                    else                   { LAUNCH_RB_V2(false, false); }
                }
#undef LAUNCH_RB_V2
            } else {
#define LAUNCH_RB(MF16, FRC) \
    k_ink2_rel_bias_fa_mask<MF16, FRC><<<grid, (unsigned) wsize, 0, stream>>>( \
        (const float *) an.rb_rel_bias->data, (const float *) an.rb_r->data, r_scale, r_tau, \
        (const float *) an.rb_sinks->data, (const int32_t *) an.rb_distances->data, \
        an.rb_mask->data, (half *) an.dst->data, nr, extent, n_kv, n_tps, nh, \
        mask_s1, mask_s3, mask_ne3, an.rb_r_eps, an.rb_r_thr, an.rb_r_cmin, an.rb_r_cmax)

                if (mask_f16) {
                    if (an.rb_fuse_r_clip) { LAUNCH_RB(true,  true);  }
                    else                   { LAUNCH_RB(true,  false); }
                } else {
                    if (an.rb_fuse_r_clip) { LAUNCH_RB(false, true);  }
                    else                   { LAUNCH_RB(false, false); }
                }
#undef LAUNCH_RB
            }
        } break;

        case INK2_FUSE_CONVOLVE: {
            const int C  = (int) an.conv_cur->ne[0];
            const int nt = an.conv_nt;
            const int ns = an.conv_ns;
            const bool has_dyn   = an.conv_dynamic != nullptr;
            const bool direct_rs = an.conv_rs_get_rows != nullptr && an.conv_state_buf != nullptr && an.conv_rs_idxs != nullptr;
            const int64_t past_s1 = direct_rs ? 3 : (int64_t) (an.conv_past->nb[1] / sizeof(float));
            const int64_t past_s2 = direct_rs ? (int64_t) (an.conv_state_buf->nb[1] / sizeof(float))
                                              : (int64_t) (an.conv_past->nb[2] / sizeof(float));

            float * cell_slot0    = (float *) an.conv_cell_slot0->data;
            const int64_t cell_s1 = (int64_t) (an.conv_cell_slot0->nb[1] / sizeof(float));
            const int64_t cell_s2 = (int64_t) (an.conv_cell_slot0->nb[2] / sizeof(float));

            if (an.conv_post == INK2_CONV_POST_CLIP || an.conv_post == INK2_CONV_POST_RMS_NORM) {
                const int hd      = an.conv_post_hd;
                const int n_heads = C / hd;
                int kv_mode = 0;
                void * dst_ptr = an.dst->data;
                const void * kv_idxs_ptr = nullptr;
                int64_t kv_s1 = 0;
                if (an.conv_kv_set_rows) {
                    const bool is_f16 = (an.conv_kv_dst->type == GGML_TYPE_F16);
                    const bool is_i64 = (an.conv_kv_idxs->type == GGML_TYPE_I64);
                    kv_mode = is_i64 ? (is_f16 ? 1 : 2) : (is_f16 ? 3 : 4);
                    dst_ptr = an.conv_kv_dst->data;
                    kv_idxs_ptr = an.conv_kv_idxs->data;
                    kv_s1 = (int64_t) (an.conv_kv_dst->nb[1] / ggml_type_size(an.conv_kv_dst->type));
                }
                const int pm = (an.conv_post == INK2_CONV_POST_CLIP) ? 0 : 1;

#define DISPATCH_HP(PM, KVM, DYN, DRS) \
    dispatch_conv_k4_head_post_elems<PM, KVM, DYN, DRS>( \
        an, cell_slot0, an.conv_slot_stride_f, cell_s1, cell_s2, \
        C, hd, n_heads, nt, ns, past_s1, past_s2, kv_s1, dst_ptr, kv_idxs_ptr, wsize, stream)

#define DISPATCH_HP_FLAGS(PM, KVM) \
    do { \
        if (has_dyn) { \
            if (direct_rs) { DISPATCH_HP(PM, KVM, true,  true);  } \
            else           { DISPATCH_HP(PM, KVM, true,  false); } \
        } else { \
            if (direct_rs) { DISPATCH_HP(PM, KVM, false, true);  } \
            else           { DISPATCH_HP(PM, KVM, false, false); } \
        } \
    } while (0)

                if (pm == 0) {
                    switch (kv_mode) {
                        case 0: DISPATCH_HP_FLAGS(0, 0); break;
                        case 1: DISPATCH_HP_FLAGS(0, 1); break;
                        case 2: DISPATCH_HP_FLAGS(0, 2); break;
                        case 3: DISPATCH_HP_FLAGS(0, 3); break;
                        case 4: DISPATCH_HP_FLAGS(0, 4); break;
                        default: GGML_ABORT("invalid kv_mode");
                    }
                } else {
                    switch (kv_mode) {
                        case 0: DISPATCH_HP_FLAGS(1, 0); break;
                        case 1: DISPATCH_HP_FLAGS(1, 1); break;
                        case 2: DISPATCH_HP_FLAGS(1, 2); break;
                        case 3: DISPATCH_HP_FLAGS(1, 3); break;
                        case 4: DISPATCH_HP_FLAGS(1, 4); break;
                        default: GGML_ABORT("invalid kv_mode");
                    }
                }
#undef DISPATCH_HP_FLAGS
#undef DISPATCH_HP
            } else {
                const bool has_res = (an.conv_post == INK2_CONV_POST_ADD_RES);
                const int dyn_hd   = has_dyn ? (C / an.conv_dyn_heads) : 1;
                const dim3 grid((unsigned) ((C + 255) / 256), (unsigned) ns, 1);
                const float * past_or_state = direct_rs ? (const float *) an.conv_state_buf->data : (const float *) an.conv_past->data;
                const int32_t * rs_idxs     = direct_rs ? (const int32_t *) an.conv_rs_idxs->data : nullptr;
                const float * dyn_ptr       = has_dyn ? (const float *) an.conv_dynamic->data : nullptr;
                const float * res_ptr       = has_res ? (const float *) an.conv_res->data : nullptr;

#define LAUNCH_CONV(DYN, RES, DRS) \
    k_ink2_conv_k4<DYN, RES, DRS><<<grid, 256, 0, stream>>>( \
        (const float *) an.conv_cur->data, past_or_state, rs_idxs, \
        (const float *) an.conv_weight->data, dyn_ptr, res_ptr, (float *) an.dst->data, \
        cell_slot0, an.conv_slot_stride_f, cell_s1, cell_s2, an.conv_n_roll, \
        C, nt, an.conv_dyn_heads, dyn_hd, past_s1, past_s2, an.conv_state_off_f, an.conv_scale)

                if (has_dyn) {
                    if (has_res) {
                        if (direct_rs) { LAUNCH_CONV(true, true,  true);  }
                        else           { LAUNCH_CONV(true, true,  false); }
                    } else {
                        if (direct_rs) { LAUNCH_CONV(true, false, true);  }
                        else           { LAUNCH_CONV(true, false, false); }
                    }
                } else {
                    if (has_res) {
                        if (direct_rs) { LAUNCH_CONV(false, true,  true);  }
                        else           { LAUNCH_CONV(false, true,  false); }
                    } else {
                        if (direct_rs) { LAUNCH_CONV(false, false, true);  }
                        else           { LAUNCH_CONV(false, false, false); }
                    }
                }
#undef LAUNCH_CONV
            }
        } break;

        case INK2_FUSE_MIX: {
            const int E = (int) an.mix_query->ne[0];
            const int Q = an.mix_Q;
            const int M = an.mix_M;
            const int T = (int) an.mix_states[0]->ne[1];
            ink2_mix_desc desc{};
            desc.s0 = M > 0 ? (const float *) an.mix_states[0]->data : nullptr;
            desc.s1 = M > 1 ? (const float *) an.mix_states[1]->data : nullptr;
            desc.s2 = M > 2 ? (const float *) an.mix_states[2]->data : nullptr;
            desc.s3 = M > 3 ? (const float *) an.mix_states[3]->data : nullptr;
            desc.s4 = M > 4 ? (const float *) an.mix_states[4]->data : nullptr;
            desc.s5 = M > 5 ? (const float *) an.mix_states[5]->data : nullptr;
            desc.s6 = M > 6 ? (const float *) an.mix_states[6]->data : nullptr;
            desc.s7 = M > 7 ? (const float *) an.mix_states[7]->data : nullptr;
            if (an.mix_has_norm) {
                desc.g0 = an.mix_n_norm_outs > 0 ? (const float *) an.mix_norm_gamma[0]->data : nullptr;
                desc.g1 = an.mix_n_norm_outs > 1 ? (const float *) an.mix_norm_gamma[1]->data : nullptr;
                desc.g2 = an.mix_n_norm_outs > 2 ? (const float *) an.mix_norm_gamma[2]->data : nullptr;
                desc.d0 = an.mix_n_norm_outs > 0 ? (float *) an.mix_norm_dst[0]->data : nullptr;
                desc.d1 = an.mix_n_norm_outs > 1 ? (float *) an.mix_norm_dst[1]->data : nullptr;
                desc.d2 = an.mix_n_norm_outs > 2 ? (float *) an.mix_norm_dst[2]->data : nullptr;
#if defined(GGML_USE_HIP)
                if (E == 2304 && M >= 1 && M <= 8 && ink2_mix_1pass_enabled() &&
                    GGML_CUDA_CC_IS_CDNA2(ggml_cuda_info().devices[ctx.device].cc)) {
                    if (T <= MMVQ_MAX_BATCH_SIZE) {
                        if (an.mix_n_norm_outs > 0) {
                            desc.q0 = (block_q8_1 *) ggml_cuda_mmvq_q8_1_graph_cache_alloc(ctx, an.mix_norm_dst[0], /*ds_mode=*/2, nullptr);
                        }
                        if (an.mix_n_norm_outs > 1) {
                            desc.q1 = (block_q8_1 *) ggml_cuda_mmvq_q8_1_graph_cache_alloc(ctx, an.mix_norm_dst[1], /*ds_mode=*/2, nullptr);
                        }
                        if (an.mix_n_norm_outs > 2) {
                            desc.q2 = (block_q8_1 *) ggml_cuda_mmvq_q8_1_graph_cache_alloc(ctx, an.mix_norm_dst[2], /*ds_mode=*/2, nullptr);
                        }
                    }
                    if (an.mix_n_norm_outs == 1) {
                        k_ink2_mix_e2304_1pass<true, 1><<<(unsigned) T, 576, 0, stream>>>(
                            desc, (const float *) an.mix_query->data, (float *) an.dst->data,
                            M, an.mix_rms_eps, an.mix_sm_scale, an.mix_norm_eps);
                    } else {
                        k_ink2_mix_e2304_1pass<true, 3><<<(unsigned) T, 576, 0, stream>>>(
                            desc, (const float *) an.mix_query->data, (float *) an.dst->data,
                            M, an.mix_rms_eps, an.mix_sm_scale, an.mix_norm_eps);
                    }
                    break;
                }
#endif
                if (an.mix_n_norm_outs == 1) {
                    k_ink2_mix<true, 1><<<(unsigned) T, 512, 0, stream>>>(
                        desc, (const float *) an.mix_query->data, (float *) an.dst->data,
                        E, M, 1, an.mix_rms_eps, an.mix_sm_scale, an.mix_norm_eps);
                } else {
                    k_ink2_mix<true, 3><<<(unsigned) T, 512, 0, stream>>>(
                        desc, (const float *) an.mix_query->data, (float *) an.dst->data,
                        E, M, 3, an.mix_rms_eps, an.mix_sm_scale, an.mix_norm_eps);
                }
            } else {
#if defined(GGML_USE_HIP)
                if (E == 2304 && M >= 1 && M <= 8 && (Q == 1 || Q == 3 || Q == 4) && ink2_mix_1pass_enabled() &&
                    GGML_CUDA_CC_IS_CDNA2(ggml_cuda_info().devices[ctx.device].cc)) {
                    if (Q == 1) {
                        k_ink2_mix_e2304_1pass<false, 1><<<(unsigned) T, 576, 0, stream>>>(
                            desc, (const float *) an.mix_query->data, (float *) an.dst->data,
                            M, an.mix_rms_eps, an.mix_sm_scale, 0.0f);
                    } else if (Q == 3) {
                        k_ink2_mix_e2304_1pass<false, 3><<<(unsigned) T, 576, 0, stream>>>(
                            desc, (const float *) an.mix_query->data, (float *) an.dst->data,
                            M, an.mix_rms_eps, an.mix_sm_scale, 0.0f);
                    } else {
                        k_ink2_mix_e2304_1pass<false, 4><<<(unsigned) T, 576, 0, stream>>>(
                            desc, (const float *) an.mix_query->data, (float *) an.dst->data,
                            M, an.mix_rms_eps, an.mix_sm_scale, 0.0f);
                    }
                    break;
                }
#endif
                if (Q == 1) {
                    k_ink2_mix<false, 1><<<(unsigned) T, 512, 0, stream>>>(
                        desc, (const float *) an.mix_query->data, (float *) an.dst->data,
                        E, M, 1, an.mix_rms_eps, an.mix_sm_scale, 0.0f);
                } else if (Q == 3) {
                    k_ink2_mix<false, 3><<<(unsigned) T, 512, 0, stream>>>(
                        desc, (const float *) an.mix_query->data, (float *) an.dst->data,
                        E, M, 3, an.mix_rms_eps, an.mix_sm_scale, 0.0f);
                } else if (Q == 4) {
                    k_ink2_mix<false, 4><<<(unsigned) T, 512, 0, stream>>>(
                        desc, (const float *) an.mix_query->data, (float *) an.dst->data,
                        E, M, 4, an.mix_rms_eps, an.mix_sm_scale, 0.0f);
                } else {
                    k_ink2_mix<false, 8><<<(unsigned) T, 512, 0, stream>>>(
                        desc, (const float *) an.mix_query->data, (float *) an.dst->data,
                        E, M, Q, an.mix_rms_eps, an.mix_sm_scale, 0.0f);
                }
            }
        } break;

        case INK2_FUSE_CONTROL:
        case INK2_FUSE_CONTROL_3X: {
            const int cnt = an.ctrl_count;
            const int E   = (int) an.ctrl[0].dst->ne[0];
            const int T   = (int) an.ctrl[0].dst->ne[1];
            const int R   = (int) an.ctrl[0].gate_buf->ne[0];
            ink2_ctrl_batch_desc desc{};
            desc.cur0 = (const float *) an.ctrl[0].cur->data;
            desc.msg0 = (const float *) an.ctrl[0].msg->data;
            desc.wd0  = (const float *) an.ctrl[0].w_down->data;
            desc.wg0  = (const float *) an.ctrl[0].w_gain->data;
            desc.wf0  = (const float *) an.ctrl[0].w_forget->data;
            desc.g0   = (float *) an.ctrl[0].gate_buf->data;
            desc.d0   = (float *) an.ctrl[0].dst->data;
            desc.cs0  = (int64_t) (an.ctrl[0].cur->nb[1] / sizeof(float));
            desc.ms0  = (int64_t) (an.ctrl[0].msg->nb[1] / sizeof(float));
            if (cnt > 1) {
                desc.cur1 = (const float *) an.ctrl[1].cur->data;
                desc.msg1 = (const float *) an.ctrl[1].msg->data;
                desc.wd1  = (const float *) an.ctrl[1].w_down->data;
                desc.wg1  = (const float *) an.ctrl[1].w_gain->data;
                desc.wf1  = (const float *) an.ctrl[1].w_forget->data;
                desc.g1   = (float *) an.ctrl[1].gate_buf->data;
                desc.d1   = (float *) an.ctrl[1].dst->data;
                desc.cs1  = (int64_t) (an.ctrl[1].cur->nb[1] / sizeof(float));
                desc.ms1  = (int64_t) (an.ctrl[1].msg->nb[1] / sizeof(float));
                desc.cur2 = (const float *) an.ctrl[2].cur->data;
                desc.msg2 = (const float *) an.ctrl[2].msg->data;
                desc.wd2  = (const float *) an.ctrl[2].w_down->data;
                desc.wg2  = (const float *) an.ctrl[2].w_gain->data;
                desc.wf2  = (const float *) an.ctrl[2].w_forget->data;
                desc.g2   = (float *) an.ctrl[2].gate_buf->data;
                desc.d2   = (float *) an.ctrl[2].dst->data;
                desc.cs2  = (int64_t) (an.ctrl[2].cur->nb[1] / sizeof(float));
                desc.ms2  = (int64_t) (an.ctrl[2].msg->nb[1] / sizeof(float));
            }
            constexpr int NWARPS = 4;
            constexpr int RPW    = 4;
            const dim3 block_apply((unsigned) wsize, NWARPS, 1);
            if (T == 1) {
                const dim3 grid_down((unsigned) R, (unsigned) cnt, 1);
                k_ink2_ctrl_down<<<grid_down, 256, 0, stream>>>(desc, E, R, an.ctrl[0].rms_eps);

                const dim3 grid_apply((unsigned) ((E + NWARPS * RPW - 1) / (NWARPS * RPW)), (unsigned) cnt, 1);
                k_ink2_ctrl_apply<<<grid_apply, block_apply, 0, stream>>>(desc, E, R);
            } else {
                const dim3 grid_down((unsigned) R, (unsigned) cnt, (unsigned) ((T + 3) / 4));
                k_ink2_ctrl_down_batched<<<grid_down, 256, 0, stream>>>(desc, E, R, T, an.ctrl[0].rms_eps);

                const dim3 grid_apply((unsigned) ((E + NWARPS * RPW - 1) / (NWARPS * RPW)), (unsigned) cnt, (unsigned) ((T + 7) / 8));
                k_ink2_ctrl_apply_batched<<<grid_apply, block_apply, 0, stream>>>(desc, E, R, T);
            }
        } break;

        case INK2_FUSE_RMS_NORM_3X: {
            const int E = (int) an.rn3_dst[0]->ne[0];
            const int T = (int) an.rn3_dst[0]->ne[1];
            ink2_rn3_desc desc{};
            desc.x0 = (const float *) an.rn3_x[0]->data;
            desc.x1 = (const float *) an.rn3_x[1]->data;
            desc.x2 = (const float *) an.rn3_x[2]->data;
            desc.g0 = (const float *) an.rn3_gamma[0]->data;
            desc.g1 = (const float *) an.rn3_gamma[1]->data;
            desc.g2 = (const float *) an.rn3_gamma[2]->data;
            desc.d0 = (float *) an.rn3_dst[0]->data;
            desc.d1 = (float *) an.rn3_dst[1]->data;
            desc.d2 = (float *) an.rn3_dst[2]->data;
            const dim3 grid((unsigned) T, 3, 1);
#if defined(GGML_USE_HIP)
            if (T <= MMVQ_MAX_BATCH_SIZE) {
                int64_t E_padded = 0;
                desc.q0 = (block_q8_1 *) ggml_cuda_mmvq_q8_1_graph_cache_alloc(ctx, an.rn3_dst[0], /*ds_mode=*/2, &E_padded);
                desc.q1 = (block_q8_1 *) ggml_cuda_mmvq_q8_1_graph_cache_alloc(ctx, an.rn3_dst[1], /*ds_mode=*/2, nullptr);
                desc.q2 = (block_q8_1 *) ggml_cuda_mmvq_q8_1_graph_cache_alloc(ctx, an.rn3_dst[2], /*ds_mode=*/2, nullptr);
                if ((desc.q0 || desc.q1 || desc.q2) && E_padded > 0 && (E_padded % 256) == 0) {
                    if (E == 2304 && GGML_CUDA_CC_IS_CDNA2(ggml_cuda_info().devices[ctx.device].cc)) {
                        k_ink2_rms_norm_3x_e2304_q8_1<<<grid, 576, 0, stream>>>(desc, an.rn3_eps);
                    } else {
                        k_ink2_rms_norm_3x_q8_1<<<grid, 256, 0, stream>>>(desc, E, (int) E_padded, an.rn3_eps);
                    }
                    break;
                }
            }
#endif
            k_ink2_rms_norm_3x<<<grid, 256, 0, stream>>>(desc, E, an.rn3_eps);
        } break;

        default:
            GGML_ABORT("ggml_cuda_ink2_fuse_run: unexpected kind %d", (int) an.kind);
    }

    CUDA_CHECK(cudaGetLastError());
    const uint64_t call = g_ink2_fuse_n_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (call == 1) {
        GGML_LOG_INFO("ggml_cuda_ink2_fuse: Inkling-2 fused path ran (call 1) kind=%d node=%s (%s)\n",
                      (int) an.kind, an.dst->name, ink2_fuse_build_marker);
    }
}
