#pragma once

#include "common.cuh"
#include "fattn-common.cuh"

#include <cfloat>
#include <cstdlib>
#include <cstring>

// GGML_HIP_FA_MLA_D512 (default ON, =0 disables): CDNA2 (gfx90a) decode FlashAttention for D = 512, q8_0 K/V and
// 1..4 query rows with many Q heads per KV head (DS41F MLA/MQA: 64 Q heads, or 32 with -sm tensor, on 1 KV head).
//
// The generic MMA kernel groups 8 heads per 32-column tile, which leaves at most 8 (n_q = 1) output tiles for 104 CUs.
// Here a workgroup is ONE wave64 that owns 4 Q heads x one slice of the KV cells:
//   - lane l owns d in [8l, 8l + 8) (a quarter of a q8_0 block), so the 4 heads share every K/V load;
//   - 16 KV cells x 4 heads = 64 dot products per chunk. Instead of 64 full wave reductions the 64 per-lane partial sums
//     are reduce-scattered (DPP inside the 16-lane rows, a 1 KiB LDS transpose across the 4 rows): lane l ends up with
//     the score of head l/16 and cell l%16, so mask, max, exp and row sum are one value per lane;
//   - V is accumulated in registers (4 heads x 8 values per lane). No MFMA, no LDS copy of K/V, no FP16 conversion.
// grid = [KV splits, head groups, n_q * n_stream]. flash_attn_mla_d512_combine then merges the KV splits (one wave per
// output row) and adds the attention sinks. Both launches only use ctx.pool() memory and never synchronize the stream.

#if defined(GGML_USE_HIP)

static const char ggml_hip_fa_mla_d512_marker[] __attribute__((used)) = "GGML_HIP_FA_MLA_D512_V1";

struct ggml_cuda_fa_mla_d512_dims {
    int64_t nb01, nb02, nb03; // Q   : row, head, stream (bytes)
    int64_t nb11, nb12, nb13; // K   : cell, head, stream (bytes)
    int64_t nb21, nb22, nb23; // V
    int64_t nb31, nb33;       // mask: row, stream (bytes), nb33 == 0 if broadcast
    float   scale;
    int     n_kv;
    int     n_q;
    int     n_head;           // Q heads
    int     hg_per_kv;        // groups of 4 Q heads per KV head
    int     chunks_per_split; // 16-cell chunks per KV split
};

static constexpr int FA_MLA_D512_NT         = 16; // KV cells per chunk
static constexpr int FA_MLA_D512_NH         = 4;  // Q heads per workgroup
static constexpr int FA_MLA_D512_MAX_SPLITS = 64; // one lane per KV split in the combine kernel

#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
// 8 consecutive q8_0 quants; blocks are 34 bytes, so this is only 2-byte aligned (gfx90a: unaligned dword loads are legal).
struct __attribute__((packed, aligned(2))) fa_mla_d512_qs { uint32_t w[2]; };

// One reduce-scatter step over N values: the lanes are paired by dpp_ctrl, lanes with hi == false keep the sums of the
// lower half of the values and lanes with hi == true the sums of the upper half.
template <int dpp_ctrl, int N>
static __device__ __forceinline__ void fa_mla_d512_rs_step(float * v, const bool hi) {
#pragma unroll
    for (int i = 0; i < N/2; ++i) {
        const float a    = v[i];
        const float b    = v[i + N/2];
        const float keep = hi ? b : a;
        const float send = hi ? a : b;
        v[i] = keep + ggml_hip_dpp_update<dpp_ctrl>(send);
    }
}

// Reductions over the 16 lanes of a DPP row; every lane gets the result.
static __device__ __forceinline__ float fa_mla_d512_row_max(float x) {
    x = fmaxf(x, ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_1032>(x));
    x = fmaxf(x, ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_2301>(x));
    x = fmaxf(x, ggml_hip_dpp_update<GGML_HIP_DPP_ROW_HALF_MIRROR>(x));
    x = fmaxf(x, ggml_hip_dpp_update<GGML_HIP_DPP_ROW_ROR_8>(x));
    return x;
}

static __device__ __forceinline__ float fa_mla_d512_row_sum(float x) {
    x += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_1032>(x);
    x += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_2301>(x);
    x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_HALF_MIRROR>(x);
    x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_ROR_8>(x);
    return x;
}

static __device__ __forceinline__ void fa_mla_d512_unpack(const uint32_t w, float * dq) {
#if defined(__gfx90a__)
    // One VALU op per quant: SDWA sext(BYTE_n) sign-extends byte n of w and converts it (exact, |q| <= 128).
    // The plain C++ below compiles to v_lshrrev_b32 + v_bfe_i32 + v_cvt_f32_i32_sdwa(WORD_0) per byte.
    asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0" : "=v"(dq[0]) : "v"(w));
    asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1" : "=v"(dq[1]) : "v"(w));
    asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_2" : "=v"(dq[2]) : "v"(w));
    asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3" : "=v"(dq[3]) : "v"(w));
#else
    dq[0] = (float) (int8_t) (w      );
    dq[1] = (float) (int8_t) (w >>  8);
    dq[2] = (float) (int8_t) (w >> 16);
    dq[3] = (float) (int8_t) (w >> 24);
#endif // defined(__gfx90a__)
}

// Issue the loads of this lane's 8 quants + block scale for all 16 cells of a chunk back-to-back (one HBM/L2 round trip).
// Cells past the end of the KV cache re-read the last cell; their scores are -inf.
static __device__ __forceinline__ void fa_mla_d512_load_chunk(
        const char * __restrict__ kv, const int64_t nb1, const int k0, const int n_kv, const int lane,
        uint32_t * w0, uint32_t * w1, uint32_t * d) {
    const uint32_t off_b = (uint32_t) (lane >> 2) * (uint32_t) sizeof(block_q8_0);
    const uint32_t off_q = off_b + (uint32_t) sizeof(ggml_half) + (uint32_t) (lane & 3)*8u;
#pragma unroll
    for (int t = 0; t < FA_MLA_D512_NT; ++t) {
        const int64_t k = k0 + t < n_kv ? k0 + t : n_kv - 1;
        const char * row = kv + k*nb1;
        const fa_mla_d512_qs * qs = (const fa_mla_d512_qs *) (row + off_q);
        d[t]  = *(const uint16_t *) (row + off_b);
        w0[t] = qs->w[0];
        w1[t] = qs->w[1];
    }
}

static __device__ __forceinline__ float fa_mla_d512_h2f(const uint32_t d) {
    return __half2float(reinterpret_cast<const half *>(&d)[0]);
}
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)

// __launch_bounds__(64, 2): up to 256 VGPRs, i.e. no reason for the register allocator to spill; the live set is
// 32 (Q) + 32 (output) + 64 (partial scores, or probabilities) + up to 48 (raw K/V) + ~16.
__launch_bounds__(64, 2)
static __global__ void flash_attn_mla_d512_q8(
        const char   * __restrict__ Q_ptr,
        const char   * __restrict__ K_ptr,
        const char   * __restrict__ V_ptr,
        const char   * __restrict__ mask_ptr,
        float        * __restrict__ parts,   // [512, n_splits, n_head, n_q*n_stream]
        float2       * __restrict__ meta,    // [     n_splits, n_head, n_q*n_stream] (KQ max, row sum)
        const ggml_cuda_fa_mla_d512_dims p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    constexpr int NT = FA_MLA_D512_NT;
    constexpr int NH = FA_MLA_D512_NH;

    const int lane  = (int) threadIdx.x;
    const int col   = lane & 15; // KV cell inside the chunk after the reduce-scatter
    const int row   = lane >> 4; // head inside the group after the reduce-scatter
    const int split = (int) blockIdx.x;
    const int hg    = (int) blockIdx.y;
    const int z     = (int) blockIdx.z;
    const int iq    = z % p.n_q;
    const int is    = z / p.n_q;
    const int kvh   = hg / p.hg_per_kv;

    const char * K    = K_ptr + kvh*p.nb12 + is*p.nb13;
    const char * V    = V_ptr + kvh*p.nb22 + is*p.nb23;
    const half * mask = mask_ptr ? (const half *) (mask_ptr + iq*p.nb31 + is*p.nb33) : nullptr;

    alignas(16) __shared__ float s_x[4*64]; // reduce-scatter across the 4 DPP rows: [lane][4]
    alignas(16) __shared__ float s_p[4*NT]; // unnormalized probabilities: [cell][head]
    __shared__ float s_a[NH];               // rescale factor of the already accumulated output

    float q[NH][8];
#pragma unroll
    for (int h = 0; h < NH; ++h) {
        const float4 * q4 = (const float4 *) (Q_ptr + (int64_t) (hg*NH + h)*p.nb02 + iq*p.nb01 + is*p.nb03);
        const float4 lo = q4[2*lane + 0];
        const float4 hi = q4[2*lane + 1];
        q[h][0] = lo.x; q[h][1] = lo.y; q[h][2] = lo.z; q[h][3] = lo.w;
        q[h][4] = hi.x; q[h][5] = hi.y; q[h][6] = hi.z; q[h][7] = hi.w;
    }

    float acc[NH][8];
#pragma unroll
    for (int h = 0; h < NH; ++h) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[h][j] = 0.0f;
        }
    }

    float kqmax  = -FLT_MAX; // of head `row`, identical on the 16 lanes of a DPP row
    float rowsum = 0.0f;

    const int c_begin = split*p.chunks_per_split;
    for (int c = c_begin; c < c_begin + p.chunks_per_split && c*NT < p.n_kv; ++c) {
        const int k0 = c*NT;

        bool  live   = k0 + col < p.n_kv;
        float mask_v = 0.0f;
        if (mask) {
            const int k = live ? k0 + col : p.n_kv - 1;
            mask_v = __half2float(mask[k]);
            live   = live && mask_v != -INFINITY;
            if (!__any(live)) {
                continue; // all 16 cells are masked out
            }
        }

        uint32_t w0[NT];
        uint32_t w1[NT];
        uint32_t wd[NT];

        // scores of 16 cells x 4 heads
        float v[NT*NH];
        fa_mla_d512_load_chunk(K, p.nb11, k0, p.n_kv, lane, w0, w1, wd);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float dq[8];
            fa_mla_d512_unpack(w0[t], dq);
            fa_mla_d512_unpack(w1[t], dq + 4);
            const float d = fa_mla_d512_h2f(wd[t]);
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                float sum = dq[0]*q[h][0];
#pragma unroll
                for (int j = 1; j < 8; ++j) {
                    sum = __builtin_fmaf(dq[j], q[h][j], sum);
                }
                v[t*NH + h] = sum*d;
            }
        }

        // 64 -> 4 values per lane inside the 16-lane rows: lane column c keeps v[4c .. 4c + 3].
        // Pairs: c ^ 8 (row_ror:8), c ^ 7 (row_half_mirror), c ^ 2, c ^ 1; each pair still holds the same value subset.
        fa_mla_d512_rs_step<GGML_HIP_DPP_ROW_ROR_8,       64>(v, (lane & 8) != 0);
        fa_mla_d512_rs_step<GGML_HIP_DPP_ROW_HALF_MIRROR, 32>(v, (lane & 4) != 0);
        fa_mla_d512_rs_step<GGML_HIP_DPP_QUAD_PERM_2301,  16>(v, (lane & 2) != 0);
        fa_mla_d512_rs_step<GGML_HIP_DPP_QUAD_PERM_1032,   8>(v, (lane & 1) != 0);

        // 4 -> 1 value per lane across the rows: lane (row, col) gets v[4*col + row] = score of head row, cell col.
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s_x[4*lane + i] = v[i];
        }
        __syncthreads();
        const int ix = 4*col + row;
        float score = s_x[ix] + s_x[ix + 64] + s_x[ix + 128] + s_x[ix + 192];
        score = live ? score*p.scale + mask_v : -INFINITY;

        const float kqmax_new = fmaxf(kqmax, fa_mla_d512_row_max(score));
        const float alpha     = expf(kqmax - kqmax_new);
        const float prob      = expf(score - kqmax_new);
        rowsum = rowsum*alpha + fa_mla_d512_row_sum(prob);
        kqmax  = kqmax_new;

        s_p[ix] = prob;
        if (col == 0) {
            s_a[row] = alpha;
        }
        __syncthreads();

        fa_mla_d512_load_chunk(V, p.nb21, k0, p.n_kv, lane, w0, w1, wd);
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            const float a = s_a[h];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[h][j] *= a;
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float dq[8];
            fa_mla_d512_unpack(w0[t], dq);
            fa_mla_d512_unpack(w1[t], dq + 4);
            const float d = fa_mla_d512_h2f(wd[t]);
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                const float pd = s_p[t*NH + h]*d;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[h][j] = __builtin_fmaf(pd, dq[j], acc[h][j]);
                }
            }
        }
        // The next chunk's s_x/s_p writes cannot overtake these LDS reads: the workgroup is a single wave.
    }

    const int64_t n_splits = (int64_t) gridDim.x;
    const int64_t i_out    = ((int64_t) z*p.n_head + hg*NH)*n_splits + split;
#pragma unroll
    for (int h = 0; h < NH; ++h) {
        float4 * o4 = (float4 *) (parts + (i_out + h*n_splits)*512);
        o4[2*lane + 0] = make_float4(acc[h][0], acc[h][1], acc[h][2], acc[h][3]);
        o4[2*lane + 1] = make_float4(acc[h][4], acc[h][5], acc[h][6], acc[h][7]);
    }
    if (col == 0) {
        meta[i_out + row*n_splits] = make_float2(kqmax, rowsum);
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, parts, meta, p);
    NO_DEVICE_CODE;
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
}

// grid = [n_head, n_q*n_stream], one wave64 per output row. n_splits <= 64.
__launch_bounds__(64, 4)
static __global__ void flash_attn_mla_d512_combine(
        const float  * __restrict__ parts,
        const float2 * __restrict__ meta,
        const float  * __restrict__ sinks, // [n_head] or nullptr
        float        * __restrict__ dst,
        const int n_splits) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    const int     lane  = (int) threadIdx.x;
    const int64_t i_dst = (int64_t) blockIdx.y*gridDim.x + blockIdx.x;

    parts += i_dst*n_splits*512;
    meta  += i_dst*n_splits;
    dst   += i_dst*512;

    __shared__ float s_w[FA_MLA_D512_MAX_SPLITS]; // weight of each KV split

    const bool   used = lane < n_splits;
    const float2 m    = meta[used ? lane : 0];

    // wave-wide max, same lane pattern as warp_reduce_sum_impl<float, 64>
    float x = fa_mla_d512_row_max(m.x);
    x = fmaxf(x, ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_15>(x));
    x = fmaxf(x, ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_31>(x));
    float kqmax = ggml_hip_readlane<63>(x);
    float sink  = 0.0f;
    if (sinks) {
        sink  = sinks[blockIdx.x];
        kqmax = fmaxf(kqmax, sink);
    }

    const float w = used ? expf(m.x - kqmax) : 0.0f;
    float rowsum = warp_reduce_sum<64>(used ? w*m.y : 0.0f);
    if (sinks) {
        rowsum += expf(sink - kqmax);
    }
    s_w[lane] = w*fattn_rowsum_inv(rowsum); // 0 for an all-masked row and for lane >= n_splits
    __syncthreads();

    float o[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        o[j] = 0.0f;
    }
    constexpr int U = 4;
    for (int s0 = 0; s0 < n_splits; s0 += U) {
        float4 lo[U];
        float4 hi[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int s = s0 + u < n_splits ? s0 + u : n_splits - 1; // weight 0 past the end
            const float4 * p4 = (const float4 *) (parts + (int64_t) s*512);
            lo[u] = p4[2*lane + 0];
            hi[u] = p4[2*lane + 1];
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const float ws = s_w[s0 + u]; // s0 + u < 64: n_splits <= 64 and 64 % U == 0
            o[0] = __builtin_fmaf(ws, lo[u].x, o[0]);
            o[1] = __builtin_fmaf(ws, lo[u].y, o[1]);
            o[2] = __builtin_fmaf(ws, lo[u].z, o[2]);
            o[3] = __builtin_fmaf(ws, lo[u].w, o[3]);
            o[4] = __builtin_fmaf(ws, hi[u].x, o[4]);
            o[5] = __builtin_fmaf(ws, hi[u].y, o[5]);
            o[6] = __builtin_fmaf(ws, hi[u].z, o[6]);
            o[7] = __builtin_fmaf(ws, hi[u].w, o[7]);
        }
    }

    float4 * d4 = (float4 *) dst;
    d4[2*lane + 0] = make_float4(o[0], o[1], o[2], o[3]);
    d4[2*lane + 1] = make_float4(o[4], o[5], o[6], o[7]);
#else
    GGML_UNUSED_VARS(parts, meta, sinks, dst, n_splits);
    NO_DEVICE_CODE;
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
}

static bool ggml_cuda_fattn_mla_d512_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_HIP_FA_MLA_D512");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled;
}

// Shape/type/stride checks only: also called before buffers are allocated (supports_op, get_alloc_size).
static bool ggml_cuda_fattn_mla_d512_applies(const int device, const ggml_tensor * dst) {
    if (!ggml_cuda_fattn_mla_d512_enabled() || !GGML_CUDA_CC_IS_CDNA2(ggml_cuda_info().devices[device].cc)) {
        return false;
    }
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    if (Q->ne[0] != 512 || K->ne[0] != 512 || V->ne[0] != 512 ||
        Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_Q8_0 || V->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (Q->ne[1] < 1 || Q->ne[1] > 4 || K->ne[1] < 1 || K->ne[1] > INT32_MAX/2 || V->ne[1] != K->ne[1]) {
        return false;
    }
    if (Q->ne[2] % K->ne[2] != 0 || (Q->ne[2]/K->ne[2]) % FA_MLA_D512_NH != 0 || V->ne[2] != K->ne[2] ||
        K->ne[3] != Q->ne[3] || V->ne[3] != Q->ne[3]) {
        return false;
    }
    if (dst->src[7] != nullptr || dst->src[8] != nullptr) { // two-segment K/V, see llm_graph_context::build_attn_mha
        return false;
    }
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || Q->nb[0] != sizeof(float) ||
        K->nb[0] != ggml_type_size(K->type) || V->nb[0] != ggml_type_size(V->type)) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (Q->nb[i] % 16 != 0 || K->nb[i] % 2 != 0 || V->nb[i] % 2 != 0) {
            return false;
        }
    }
    if (mask && (mask->type != GGML_TYPE_F16 || mask->nb[0] != sizeof(half) || mask->ne[0] < K->ne[1] || mask->ne[1] < Q->ne[1] ||
                 mask->ne[2] != 1 || (mask->ne[3] != 1 && mask->ne[3] != Q->ne[3]))) {
        return false;
    }
    if (sinks && (sinks->type != GGML_TYPE_F32 || sinks->nb[0] != sizeof(float) || sinks->ne[0] != Q->ne[2])) {
        return false;
    }
    return true;
}

static void ggml_cuda_flash_attn_ext_mla_d512(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    const int64_t n_head   = Q->ne[2];
    const int64_t n_hg     = n_head / FA_MLA_D512_NH;
    const int64_t nz       = Q->ne[1]*Q->ne[3];
    const int64_t n_chunks = (K->ne[1] + FA_MLA_D512_NT - 1) / FA_MLA_D512_NT;

    // KV split: at least one wave per SIMD if the KV length allows it, then minimize (waves per SIMD) x (chunks per wave).
    // The partial results are bounded to ~4 MiB (2048 rows) so that they stay in L2 between the two kernels.
    const int64_t n_simd     = 4*(int64_t) ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int64_t max_splits = std::max<int64_t>(8, std::min<int64_t>(FA_MLA_D512_MAX_SPLITS, 2048/(n_head*nz)));
    const int64_t cps_min    = (n_chunks + max_splits - 1) / max_splits;
    int64_t chunks_per_split = cps_min;
    int64_t cost_best        = INT64_MAX;
    for (int64_t cps = cps_min; cps <= 2*cps_min + 4; ++cps) {
        const int64_t splits = (n_chunks + cps - 1) / cps;
        const int64_t waves  = (splits*n_hg*nz + n_simd - 1) / n_simd;
        // ~6 units of VALU work per chunk; a single wave per SIMD cannot hide its ~2 units of memory latency.
        const int64_t cost   = 64*cps*std::max<int64_t>(6*waves, 8) + splits;
        if (cost < cost_best) {
            cost_best        = cost;
            chunks_per_split = cps;
        }
    }
    const int64_t n_splits = (n_chunks + chunks_per_split - 1) / chunks_per_split;
    GGML_ASSERT(n_splits >= 1 && n_splits <= FA_MLA_D512_MAX_SPLITS);

    ggml_cuda_fa_mla_d512_dims p;
    p.nb01 = Q->nb[1]; p.nb02 = Q->nb[2]; p.nb03 = Q->nb[3];
    p.nb11 = K->nb[1]; p.nb12 = K->nb[2]; p.nb13 = K->nb[3];
    p.nb21 = V->nb[1]; p.nb22 = V->nb[2]; p.nb23 = V->nb[3];
    p.nb31 = mask ? mask->nb[1] : 0;
    p.nb33 = mask && mask->ne[3] != 1 ? mask->nb[3] : 0;
    memcpy(&p.scale, (const float *) dst->op_params + 0, sizeof(float));
    p.n_kv             = (int) K->ne[1];
    p.n_q              = (int) Q->ne[1];
    p.n_head           = (int) n_head;
    p.hg_per_kv        = (int) (n_head / K->ne[2] / FA_MLA_D512_NH);
    p.chunks_per_split = (int) chunks_per_split;

    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<float>  parts(ctx.pool(), n_splits*n_head*nz*512);
    ggml_cuda_pool_alloc<float2> meta (ctx.pool(), n_splits*n_head*nz);

    const dim3 block(64, 1, 1);
    {
        const dim3 grid((unsigned) n_splits, (unsigned) n_hg, (unsigned) nz);
        const ggml_cuda_kernel_launch_params launch_params(grid, block, (size_t) 0, stream);
        ggml_cuda_kernel_launch(flash_attn_mla_d512_q8, launch_params,
            (const char *) Q->data, (const char *) K->data, (const char *) V->data,
            mask ? (const char *) mask->data : (const char *) nullptr,
            parts.ptr, meta.ptr, p);
    }
    {
        const dim3 grid((unsigned) n_head, (unsigned) nz, 1);
        const ggml_cuda_kernel_launch_params launch_params(grid, block, (size_t) 0, stream);
        ggml_cuda_kernel_launch(flash_attn_mla_d512_combine, launch_params,
            (const float *) parts.ptr, (const float2 *) meta.ptr,
            sinks ? (const float *) sinks->data : (const float *) nullptr,
            (float *) dst->data, (int) n_splits);
    }

    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_WARN("%s: %s engaged: n_head=%lld n_head_kv=%lld n_kv=%lld n_q=%lld sinks=%d splits=%lld x %lld cells\n",
            __func__, ggml_hip_fa_mla_d512_marker, (long long) n_head, (long long) K->ne[2], (long long) K->ne[1],
            (long long) Q->ne[1], sinks != nullptr, (long long) n_splits, (long long) chunks_per_split*FA_MLA_D512_NT);
    }
}

#else // !defined(GGML_USE_HIP)

static bool ggml_cuda_fattn_mla_d512_applies(const int device, const ggml_tensor * dst) {
    GGML_UNUSED_VARS(device, dst);
    return false;
}

static void ggml_cuda_flash_attn_ext_mla_d512(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, dst);
    GGML_ABORT("fatal error");
}

#endif // defined(GGML_USE_HIP)
