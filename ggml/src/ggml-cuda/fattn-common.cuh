#pragma once

#include "common.cuh"
#include "convert.cuh"
#include "dequantize.cuh"
#include "vecdotq.cuh"
#include "q8-preq-emit.cuh"
#include "fattn.cuh"
#ifdef GGML_USE_HIP
#include "fattn-wavefit.h"
#endif

#include <cstdint>

#define FATTN_KQ_STRIDE       256
#define HALF_MAX_HALF         __float2half(65504.0f/2) // Use neg. of this instead of -INFINITY to initialize KQ max vals to avoid NaN upon subtraction.
#define SOFTMAX_FTZ_THRESHOLD -20.0f                   // Softmax exp. of values smaller than this are flushed to zero to avoid NaNs.

// log(2) = 0.6931, by adding this to the KQ maximum used for the softmax the numerical range representable
//     by the VKQ accumulators is effectively being shifted up by a factor of 2.
// This reduces issues with numerical overflow but also causes larger values to be flushed to zero.
// However, as the output from FlashAttention will usually be used as an input for a matrix multiplication this should be negligible.
// Still, the value range should be shifted as much as necessary but as little as possible.
// The macro on the following line shifts it by a factor of 2**3=8, as was needed to fix https://github.com/ggml-org/llama.cpp/issues/18606 .
#define FATTN_KQ_MAX_OFFSET (3.0f*0.6931f)

// With similar KQ values the sum of the softmax weights grows with the number of KV cells and the FP16 VKQ accumulators can overflow.
// Above this sum the KQ maximum is raised by log(2), which halves the accumulators and the sum. The normalized result does not change.
#define FATTN_KQ_SUM_LIMIT 2.0f

static __device__ __forceinline__ float fattn_limit_KQ_sum(const float KQ_max, const float KQ_sum) {
    return KQ_sum > FATTN_KQ_SUM_LIMIT ? KQ_max + 0.69314718f : KQ_max;
}

// INF48-FA-ALLMASK-NAN: a query row whose mask is entirely -inf has a softmax row sum of exactly 0 (every
// exp(score - KQ_max) underflows to 0 because KQ_max is initialised to a finite floor, -FLT_MAX/2 or -HALF_MAX_HALF).
// The CPU reference (ggml-cpu ops.cpp: S_inv = S == 0.0f ? 0.0f : 1.0f/S) returns 0 for such rows; the GPU kernels
// used to compute 0/0 = NaN. Every final normalisation and every partial-result combine goes through these helpers.
static __device__ __forceinline__ float fattn_div_rowsum(const float val, const float rowsum) {
    return rowsum == 0.0f ? 0.0f : val / rowsum;
}
static __device__ __forceinline__ float fattn_rowsum_inv(const float rowsum) {
    return rowsum == 0.0f ? 0.0f : 1.0f / rowsum;
}
// Scale of a partial result with max m relative to the combined max m_new. A partial that saw no KV at all may carry
// m == -inf; -inf - -inf would be NaN, and such a partial contributes nothing.
static __device__ __forceinline__ float fattn_combine_scale(const float m, const float m_new) {
    return m == -INFINITY ? 0.0f : expf(m - m_new);
}

typedef void (* fattn_kernel_t)(
        const char * __restrict__ Q,
        const char * __restrict__ K,
        const char * __restrict__ V,
        const char * __restrict__ mask,
        const char * __restrict__ sinks,
        const int  * __restrict__ KV_max,
        const uint8_t * __restrict__ KV_live,
        float      * __restrict__ dst,
        float2     * __restrict__ dst_meta,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t nb01, const int32_t nb02, const int32_t nb03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t nb11, const int32_t nb12, const int64_t nb13,
                            const int32_t nb21, const int32_t nb22, const int64_t nb23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t nb31, const int64_t nb32, const int64_t nb33);

typedef float (*vec_dot_KQ_t)(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8 , const void * __restrict__ Q_ds);

struct ggml_cuda_flash_attn_ext_f16_extra_data {
    uintptr_t K;
    uintptr_t V;
    uintptr_t end;
};

static inline ggml_cuda_flash_attn_ext_f16_extra_data ggml_cuda_flash_attn_ext_get_f16_extra_data(
        const ggml_tensor * dst, const bool need_f16_K, const bool need_f16_V) {
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    GGML_ASSERT(K != nullptr);
    GGML_ASSERT(V != nullptr);

    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));

    ggml_cuda_flash_attn_ext_f16_extra_data data = {};
    data.end = (uintptr_t) dst->data + ggml_nbytes(dst);

    if (need_f16_K && K->type != GGML_TYPE_F16) {
        data.end = GGML_PAD(data.end, 128);
        data.K   = data.end;
        data.end += ggml_nelements(K)*ggml_type_size(GGML_TYPE_F16);
    }

    if (need_f16_V && V->type != GGML_TYPE_F16) {
        if (V_is_K_view) {
            data.V = data.K;
        } else {
            data.end = GGML_PAD(data.end, 128);
            data.V   = data.end;
            data.end += ggml_nelements(V)*ggml_type_size(GGML_TYPE_F16);
        }
    }

    return data;
}

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_f16(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8 , const void * __restrict__ Q_ds_v) {

    const half2 * K_h2 = (const half2 *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D/2; k_KQ_0 += nthreads*cpy_ne) {
        __align__(16) half2 tmp[cpy_ne];
        ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, K_h2 + k_KQ_0 + (threadIdx.x % nthreads)*cpy_ne);
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < cpy_ne; ++k_KQ_1) {
#ifdef V_DOT2_F32_F16_AVAILABLE
            ggml_cuda_mad(sum,                tmp[k_KQ_1] , ((const half2  *) Q_v)[k_KQ_0/nthreads + k_KQ_1]);
#else
            ggml_cuda_mad(sum, __half22float2(tmp[k_KQ_1]), ((const float2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1]);
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    return sum;
}

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_bf16(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8 , const void * __restrict__ Q_ds_v) {

    const nv_bfloat162 * K_bf16 = (const nv_bfloat162 *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D/2; k_KQ_0 += nthreads*cpy_ne) {
        __align__(16) nv_bfloat162 tmp[cpy_ne];
        ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, K_bf16 + k_KQ_0 + (threadIdx.x % nthreads)*cpy_ne);
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < cpy_ne; ++k_KQ_1) {
#ifdef V_DOT2_F32_F16_AVAILABLE
            // FIXME replace macros in vector FA kernel with templating and use FP32 for BF16
            ggml_cuda_mad(sum, ggml_cuda_cast<float2>(tmp[k_KQ_1]), __half22float2(((const half2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1]));
#else
            ggml_cuda_mad(sum, ggml_cuda_cast<float2>(tmp[k_KQ_1]), ((const float2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1]);
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q4_0(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_q4_0 * K_q4_0 = (const block_q4_0 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI4_0;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int), 2>(&v, K_q4_0[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;
        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];
        sum += __half2float(K_q4_0[ib].d) * (sumi*Q_ds.x - (8/QI8_1)*Q_ds.y);
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q4_1(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_q4_1 * K_q4_1 = (const block_q4_1 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI4_1;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int)>(&v, K_q4_1[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;
        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 K_dm = __half22float2(K_q4_1[ib].dm);
        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];

        sum += K_dm.x*Q_ds.x*sumi + K_dm.y*Q_ds.y/QI8_1;
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q5_0(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_q5_0 * K_q5_0 = (const block_q5_0 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI5_0;
        const int iqs8  = k_KQ %  QI8_1;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int), 2>(&v, K_q5_0[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;

        {
            int vh;
            ggml_cuda_memcpy_1<sizeof(int), 2>(&vh, K_q5_0[ib].qh);
            vh >>= iqs8 * QI5_0;

            v |= (vh <<  4) & 0x00000010; // 0 ->  4
            v |= (vh << 11) & 0x00001000; // 1 -> 12
            v |= (vh << 18) & 0x00100000; // 2 -> 20
            v |= (vh << 25) & 0x10000000; // 3 -> 28
        }

        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];

        sum += __half2float(K_q5_0[ib].d) * (sumi*Q_ds.x - (16/QI8_1)*Q_ds.y);
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q5_1(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_q5_1 * K_q5_1 = (const block_q5_1 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI5_1;
        const int iqs8  = k_KQ %  QI8_1;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int)>(&v, K_q5_1[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;

        {
            int vh;
            ggml_cuda_memcpy_1<sizeof(int)>(&vh, K_q5_1[ib].qh);
            vh >>= iqs8 * QI5_0;

            v |= (vh <<  4) & 0x00000010; // 0 ->  4
            v |= (vh << 11) & 0x00001000; // 1 -> 12
            v |= (vh << 18) & 0x00100000; // 2 -> 20
            v |= (vh << 25) & 0x10000000; // 3 -> 28
        }

        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 K_dm = __half22float2(K_q5_1[ib].dm);
        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];

        sum += K_dm.x*Q_ds.x*sumi + K_dm.y*Q_ds.y/QI8_1;
    }

    return sum;
}

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q8_0(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_q8_0 * K_q8_0 = (const block_q8_0 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib  = k_KQ / QI8_0;
        const int iqs = k_KQ % QI8_0;

        int v;
        ggml_cuda_memcpy_1<sizeof(v), 2>(&v, K_q8_0[ib].qs + 4*iqs);

        const float2 * Q_ds = (const float2 *) Q_ds_v;
        const float Q_d = Q_ds[k_KQ_0/nthreads].x;

        sum += vec_dot_q8_0_q8_1_impl<float, 1>(&v, &Q_q8[k_KQ_0/nthreads], K_q8_0[ib].d, Q_d);
    }

    return sum;
}

template <typename Tds, int ni>
static __device__ __forceinline__ void quantize_q8_1_to_shared(
    const float * __restrict__ x, const float scale, int * __restrict__ yq32, void * __restrict__ yds) {

    float vals[sizeof(int)] = {0.0f};
#pragma unroll
    for (int l = 0; l < int(sizeof(int)); ++l) {
        vals[l] = (ni == WARP_SIZE || threadIdx.x < ni) ? scale * x[4*threadIdx.x + l] : 0.0f;
    }

    float amax = fabsf(vals[0]);
    float sum  = vals[0];
#pragma unroll
    for (int l = 1; l < int(sizeof(int)); ++l) {
        amax = fmaxf(amax, fabsf(vals[l]));
        sum += vals[l];
    }
#pragma unroll
    for (int mask = QI8_1/2; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, mask, 32));
        sum +=             __shfl_xor_sync(0xFFFFFFFF, sum,  mask, 32);
    }

    const float d = amax / 127;
    int q32 = 0;
    int8_t * q8 = (int8_t *) &q32;

    if (d != 0.0f) {
#pragma unroll
        for (int l = 0; l < int(sizeof(int)); ++l) {
            q8[l] = roundf(vals[l] / d);
        }
    }

    yq32[threadIdx.x] = q32;
    if (threadIdx.x % QI8_1 == 0 && (ni == WARP_SIZE || threadIdx.x < ni)) {
        if (std::is_same<Tds, half2>::value) {
            ((half2  *) yds)[threadIdx.x/QI8_1] =  make_half2(d, sum);
        } else {
            ((float2 *) yds)[threadIdx.x/QI8_1] = make_float2(d, sum);
        }
    }
}

typedef void (*dequantize_V_t)(const void *, void *, const int64_t);

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_f16(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    if constexpr (std::is_same_v<T, half>) {
        ggml_cuda_memcpy_1<ne*sizeof(half)>(dst, (const half *) vx + i0);
    } else if constexpr (std::is_same_v<T, float>) {
        static_assert(ne % 2 == 0, "bad ne");
        __align__(16) half2 tmp[ne/2];
        ggml_cuda_memcpy_1<ne*sizeof(half)>(tmp, (const half *) vx + i0);
        float2 * dst_f2 = (float2 *) dst;
#pragma unroll
        for (int l = 0; l < ne/2; ++l) {
            dst_f2[l] = __half22float2(tmp[l]);
        }
    } else {
        static_assert(std::is_same_v<T, void>, "unsupported type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_bf16(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    static_assert(std::is_same_v<T, float>, "BF16 V dequantization only supports float output");
    static_assert(ne % 2 == 0, "bad ne");
    __align__(16) nv_bfloat162 tmp[ne/2];
    ggml_cuda_memcpy_1<ne*sizeof(nv_bfloat16)>(tmp, (const nv_bfloat16 *) vx + i0);
    float2 * dst_f2 = (float2 *) dst;
#pragma unroll
    for (int l = 0; l < ne/2; ++l) {
        dst_f2[l] = ggml_cuda_cast<float2>(tmp[l]);
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q4_0(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_q4_0 * x = (const block_q4_0 *) vx;

    const int64_t ib    =  i0          /  QK4_0;
    const int     iqs   =  i0          % (QK4_0/2);
    const int     shift = (i0 % QK4_0) / (QK4_0/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne, 2>(&q, x[ib].qs + iqs);
    q >>= 4*shift;
    q &= 0x0F0F0F0F;
    q = __vsubss4(q, 0x08080808);

    const int8_t * q8 = (const int8_t *) &q;

#ifdef FP16_AVAILABLE
    if constexpr (std::is_same_v<T, half>) {
        const half2 d = __half2half2(x[ib].d);

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]);
        }
    } else
#endif // FP16_AVAILABLE
    if constexpr (std::is_same_v<T, float>) {
        const float d = x[ib].d;

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = d * q8[l];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q4_1(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_q4_1 * x = (const block_q4_1 *) vx;

    const int64_t ib    =  i0          /  QK4_1;
    const int     iqs   =  i0          % (QK4_1/2);
    const int     shift = (i0 % QK4_1) / (QK4_1/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne>(&q, x[ib].qs + iqs);
    q >>= 4*shift;
    q &= 0x0F0F0F0F;

    const int8_t * q8 = (const int8_t *) &q;

#ifdef FP16_AVAILABLE
    if constexpr (std::is_same_v<T, half>) {
        const half2 dm = x[ib].dm;
        const half2 d  = __half2half2( __low2half(dm));
        const half2 m  = __half2half2(__high2half(dm));

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]) + m;
        }
    } else
#endif // FP16_AVAILABLE
    if constexpr (std::is_same_v<T, float>) {
        const float2 dm = __half22float2(x[ib].dm);

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = dm.x * q8[l] + dm.y;
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q5_0(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_q5_0 * x = (const block_q5_0 *) vx;

    const int64_t ib    =  i0          /  QK5_0;
    const int     idq   =  i0          %  QK5_0;
    const int     iqs   =  i0          % (QK5_0/2);
    const int     shift = (i0 % QK5_0) / (QK5_0/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne, 2>(&q, x[ib].qs + iqs);
    q >>= 4*shift;
    q &= 0x0F0F0F0F;

    {
        int qh;
        ggml_cuda_memcpy_1<ne, 2>(&qh, x[ib].qh);
#pragma unroll
        for (int l = 0; l < ne; ++l) {
            q |= ((qh >> (idq + l)) & 0x00000001) << (8*l + 4);
        }
    }

    q = __vsubss4(q, 0x10101010);

    const int8_t * q8 = (const int8_t *) &q;

#ifdef FP16_AVAILABLE
    if constexpr (std::is_same_v<T, half>) {
        const half2 d = __half2half2(x[ib].d);

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]);
        }
    } else
#endif // FP16_AVAILABLE
    if constexpr (std::is_same_v<T, float>) {
        const float d = x[ib].d;

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = d * q8[l];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q5_1(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_q5_1 * x = (const block_q5_1 *) vx;

    const int64_t ib    =  i0          /  QK5_1;
    const int     idq   =  i0          %  QK5_1;
    const int     iqs   =  i0          % (QK5_1/2);
    const int     shift = (i0 % QK5_1) / (QK5_1/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne>(&q, x[ib].qs + iqs);
    q >>= 4*shift;
    q &= 0x0F0F0F0F;

    {
        int qh;
        ggml_cuda_memcpy_1<ne>(&qh, x[ib].qh);
#pragma unroll
        for (int l = 0; l < ne; ++l) {
            q |= ((qh >> (idq + l)) & 0x00000001) << (8*l + 4);
        }
    }

    const int8_t * q8 = (const int8_t *) &q;

#ifdef FP16_AVAILABLE
    if constexpr (std::is_same_v<T, half>) {
        const half2 dm = x[ib].dm;
        const half2 d  = __half2half2( __low2half(dm));
        const half2 m  = __half2half2(__high2half(dm));

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]) + m;
        }
    } else
#endif // FP16_AVAILABLE
    if constexpr (std::is_same_v<T, float>) {
        const float2 dm = __half22float2(x[ib].dm);

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = dm.x * q8[l] + dm.y;
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q8_0(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_q8_0 * x = (const block_q8_0 *) vx;

    const int64_t ib  = i0 / QK8_0;
    const int     iqs = i0 % QK8_0;

    static_assert(ne % 2 == 0, "bad ne");
    int8_t qs[ne];
    ggml_cuda_memcpy_1<ne, 2>(qs, x[ib].qs + iqs);

#ifdef FP16_AVAILABLE
    if constexpr (std::is_same<T, half>::value) {
        const half2 d = __half2half2(x[ib].d);

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(qs[l0 + 0], qs[l0 + 1]);
        }
    } else
#endif // FP16_AVAILABLE
    if constexpr (std::is_same<T, float>::value) {
        const float d = x[ib].d;

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = d * qs[l];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "unsupported type");
    }
}

template <ggml_type type_K, int D, int nthreads>
constexpr __device__ vec_dot_KQ_t get_vec_dot_KQ() {
    if constexpr (type_K == GGML_TYPE_F16) {
        return vec_dot_fattn_vec_KQ_f16<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q4_0) {
        return vec_dot_fattn_vec_KQ_q4_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q4_1) {
        return vec_dot_fattn_vec_KQ_q4_1<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q5_0) {
        return vec_dot_fattn_vec_KQ_q5_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q5_1) {
        return vec_dot_fattn_vec_KQ_q5_1<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q8_0) {
        return vec_dot_fattn_vec_KQ_q8_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_BF16) {
        return vec_dot_fattn_vec_KQ_bf16<D, nthreads>;
    } else {
        static_assert(type_K == -1, "bad type");
        return nullptr;
    }
}

template <ggml_type type_V, typename T, int ne>
constexpr __device__ dequantize_V_t get_dequantize_V() {
    if constexpr (type_V == GGML_TYPE_F16) {
        return dequantize_V_f16<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q4_0) {
        return dequantize_V_q4_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q4_1) {
        return dequantize_V_q4_1<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q5_0) {
        return dequantize_V_q5_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q5_1) {
        return dequantize_V_q5_1<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q8_0) {
        return dequantize_V_q8_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_BF16) {
        return dequantize_V_bf16<float, ne>;
    } else {
        static_assert(type_V == -1, "bad type");
        return nullptr;
    }
}

template <int ncols1>
__launch_bounds__(FATTN_KQ_STRIDE/2, 1)
static __global__ void flash_attn_mask_to_KV_max(
        const half2 * mask_ptr, int * KV_max_ptr, const int ne30, const int64_t s31, const int64_t s33,
        const int ne33, const int n_queries) {
    const half2 * GGML_CUDA_RESTRICT mask   = mask_ptr;
    int         * GGML_CUDA_RESTRICT KV_max = KV_max_ptr;

    const int ne31     = gridDim.x;
    const int tid      = threadIdx.x;
    const int sequence = blockIdx.y;
    const int jt       = blockIdx.x;

    mask += (sequence % ne33)*s33 + jt*ncols1*s31;

    __shared__ int buf_iw[WARP_SIZE];
    if (tid < WARP_SIZE) {
        buf_iw[tid] = 1;
    }
    ggml_cuda_pdl_sync();
    __syncthreads();

    int KV_max_sj = (ne30 - 1) * FATTN_KQ_STRIDE;
    for (; KV_max_sj >= 0; KV_max_sj -= FATTN_KQ_STRIDE) {
        int all_inf = 1;

#pragma unroll
        for (int j = 0; j < ncols1; ++j) {
            if (jt*ncols1 + j < n_queries) {
                const float2 tmp = __half22float2(mask[j*s31 + KV_max_sj/2 + tid]);
                all_inf = all_inf && int(isinf(tmp.x)) && int(isinf(tmp.y));
            }
        }

        all_inf = warp_reduce_all(all_inf);
        if (tid % WARP_SIZE == 0) {
            buf_iw[tid / WARP_SIZE] = all_inf;
        }
        __syncthreads();
        all_inf = buf_iw[tid % WARP_SIZE];
        __syncthreads();
        all_inf = warp_reduce_all(all_inf);

        if (!all_inf) {
            break;
        }
    }

    // If the break in the loop was not triggered, KV_max_sj is now -FATTN_KQ_STRIDE.
    // If the break was triggered it's the lower edge of the tile with the first non-masked values.
    // In either case, walk back the decrementation by FATTN_KQ_STRIDE.
    KV_max_sj += FATTN_KQ_STRIDE;

    if (threadIdx.x != 0) {
        return;
    }

    KV_max[sequence*ne31 + jt] = KV_max_sj;
}

// ---------------------------------------------------------------------------------------------------------------------
// Masked KV block skip.
//
// With a unified KV cache (--kv-unified) the cells of all sequences share one buffer, and every FlashAttention call
// attends over all occupied cells. Cells that belong to other sequences are masked with -INF. The KV_max scan above
// only trims the masked TAIL of the mask. The scan below records, for each query tile and each block of
// FATTN_KQ_STRIDE KV cells, whether any query row in the tile has a non -INF mask value in the block ("live").
// The kernels skip dead blocks (tile and WMMA by advancing their loop index over them, vec and MMA with one uniform
// branch per KV chunk), and K/V are converted to FP16 only for the blocks that some tile reads. A dead block
// contributes exactly nothing in the unpatched kernels (exp(-INF - max) == 0, max and sums unchanged), so skipping it
// does not change the result: the output with the skip is bit-identical to the output with GGML_CUDA_FA_MASK_SKIP=0.
//
// Layout of KV_live: [n_seq][ntiles_x][n_kv_blocks] bytes, 1 == live, with n_kv_blocks = ne11/FATTN_KQ_STRIDE.
// Index of the row for a tile: (sequence*ntiles_x + tile)*n_kv_blocks, i.e. the same tile indexing as KV_max.

// Returns true if the KV chunk [k_VKQ_0, k_VKQ_0 + nbatch) is fully masked for every query row of the tile.
// k_VKQ_0 must be a multiple of nbatch, and nbatch must divide FATTN_KQ_STRIDE, so a chunk never straddles two flags.
template <int nbatch>
static __device__ __forceinline__ bool flash_attn_kv_chunk_is_dead(const uint8_t * __restrict__ KV_live_row, const int k_VKQ_0) {
    static_assert(nbatch > 0 && FATTN_KQ_STRIDE % nbatch == 0, "KV chunk size must divide FATTN_KQ_STRIDE");
    return KV_live_row[k_VKQ_0 / FATTN_KQ_STRIDE] == 0;
}

// One warp per (KV block, query tile, sequence). Each lane checks FATTN_KQ_STRIDE/warp_size consecutive mask values
// of each of the ncols1 query rows of the tile. Rows >= n_rows (padding of the last tile) are ignored.
template <int ncols1>
__launch_bounds__(256, 1)
static __global__ void flash_attn_mask_to_KV_live(
        const half * __restrict__ mask, uint8_t * __restrict__ KV_live,
        const int n_kv_blocks, const int n_rows, const int ne33, const int64_t s31, const int64_t s33) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = 256/warp_size;
    constexpr int ne_lane   = FATTN_KQ_STRIDE/warp_size; // mask values per lane
    static_assert(ne_lane % 2 == 0 && ne_lane <= 8, "bad ne_lane");

    ggml_cuda_pdl_sync();

    const int warp     = threadIdx.x / warp_size;
    const int lane     = threadIdx.x % warp_size;
    const int kb       = blockIdx.x*nwarps + warp;
    const int jt       = blockIdx.y;
    const int sequence = blockIdx.z;

    if (kb >= n_kv_blocks) {
        return;
    }

    const half * mask_tile = mask + (sequence % ne33)*s33 + int64_t(jt)*ncols1*s31 + kb*FATTN_KQ_STRIDE + lane*ne_lane;

    int live = 0;
#pragma unroll
    for (int j = 0; j < ncols1; ++j) {
        if (jt*ncols1 + j >= n_rows) {
            break;
        }
        uint16_t vals[ne_lane];
        ggml_cuda_memcpy_1<ne_lane*sizeof(half)>(vals, mask_tile + j*s31);
#pragma unroll
        for (int l = 0; l < ne_lane; ++l) {
            live |= vals[l] != 0xFC00u; // bit pattern of -INF in fp16
        }
    }

    live = warp_reduce_any<warp_size>(live);

    if (lane == 0) {
        KV_live[(int64_t(sequence)*gridDim.y + jt)*n_kv_blocks + kb] = live ? 1 : 0;
    }
}

// Dequantize K or V to FP16 only for the KV blocks that are live for at least one query tile.
// The values written are produced by the same expressions as the corresponding ggml_get_to_fp16_cuda converter, so
// the converted data is bit-identical for every block that a kernel reads. Requires a cell-major, contiguously
// allocated tensor (the KV cache view): the elements of cell c are [c*ne_cell, (c+1)*ne_cell).
template <ggml_type type>
__launch_bounds__(256, 1)
static __global__ void flash_attn_convert_live_f16(
        const char * __restrict__ src, half * __restrict__ dst, const uint8_t * __restrict__ KV_live,
        const int n_live_rows, const int n_kv_blocks, const int64_t ne_cell) {
    const int kb = blockIdx.x;

    int live = 0;
    for (int r = threadIdx.x; r < n_live_rows; r += blockDim.x) {
        live |= KV_live[int64_t(r)*n_kv_blocks + kb];
    }
    if (!__syncthreads_or(live)) {
        return;
    }

    const int64_t ne_block = ne_cell*FATTN_KQ_STRIDE; // elements per KV block
    const int64_t i_start  = int64_t(kb)*ne_block;

    if constexpr (type == GGML_TYPE_F32 || type == GGML_TYPE_BF16) {
        typedef std::conditional_t<type == GGML_TYPE_F32, float, nv_bfloat16> src_t;
        const src_t * x = (const src_t *) src;
        for (int64_t i = i_start + blockIdx.y*blockDim.x + threadIdx.x; i < i_start + ne_block; i += int64_t(gridDim.y)*blockDim.x) {
            dst[i] = ggml_cuda_cast<half>(x[i]);
        }
    } else if constexpr (type == GGML_TYPE_Q8_0) {
        // same arithmetic as dequantize_block_q8_0_f16 (fp16 multiply), or dequantize_q8_0 without fast fp16
        const block_q8_0 * x = (const block_q8_0 *) src;
        for (int64_t i = i_start + 2*(blockIdx.y*blockDim.x + threadIdx.x); i < i_start + ne_block; i += 2*int64_t(gridDim.y)*blockDim.x) {
            const int64_t ib  = i / QK8_0;
            const int     iqs = i % QK8_0;
#ifdef FP16_AVAILABLE
            const half d = x[ib].d;
            *((half2 *) (dst + i)) = __hmul2(make_half2(x[ib].qs[iqs + 0], x[ib].qs[iqs + 1]), __half2half2(d));
#else
            float2 v;
            dequantize_q8_0(x, ib, iqs, v);
            dst[i + 0] = ggml_cuda_cast<half>(v.x);
            dst[i + 1] = ggml_cuda_cast<half>(v.y);
#endif // FP16_AVAILABLE
        }
    } else if constexpr (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1) {
        // same arithmetic as dequantize_block_q4_0 / dequantize_block_q4_1
        constexpr int qk = 32;
        for (int64_t i = i_start + 2*(blockIdx.y*blockDim.x + threadIdx.x); i < i_start + ne_block; i += 2*int64_t(gridDim.y)*blockDim.x) {
            const int64_t ib  = i / qk;
            const int     iqs = (i % qk) / 2; // 0..15, the element pair is (iqs, iqs + 16)
            half * y = dst + ib*qk + iqs;
            if constexpr (type == GGML_TYPE_Q4_0) {
                const block_q4_0 * x = (const block_q4_0 *) src + ib;
                const float d  = __half2float(x->d);
                const float dm = -8*d;
                const uint8_t q = x->qs[iqs];
                y[ 0] = ggml_cuda_cast<half>(d * (q & 0xF) + dm);
                y[16] = ggml_cuda_cast<half>(d * (q >>  4) + dm);
            } else {
                const block_q4_1 * x = (const block_q4_1 *) src + ib;
                const float2 d = __half22float2(x->dm);
                const uint8_t q = x->qs[iqs];
                y[ 0] = ggml_cuda_cast<half>(d.x * (q & 0xF) + d.y);
                y[16] = ggml_cuda_cast<half>(d.x * (q >>  4) + d.y);
            }
        }
    } else if constexpr (type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) {
        // same arithmetic as dequantize_block_cont_cuda<QK5_x, QR5_x, dequantize_q5_x>
        constexpr int qk = 32;
        constexpr int qr = 2;
        for (int64_t i = i_start + 2*(blockIdx.y*blockDim.x + threadIdx.x); i < i_start + ne_block; i += 2*int64_t(gridDim.y)*blockDim.x) {
            const int64_t ib   = i / qk;
            const int     iqs  = (i % qk) / qr;
            const int64_t iybs = i - i % qk;
            float2 v;
            if constexpr (type == GGML_TYPE_Q5_0) {
                dequantize_q5_0(src, ib, iqs, v);
            } else {
                dequantize_q5_1(src, ib, iqs, v);
            }
            dst[iybs + iqs + 0]    = ggml_cuda_cast<half>(v.x);
            dst[iybs + iqs + qk/2] = ggml_cuda_cast<half>(v.y);
        }
    } else {
        static_assert(type == GGML_TYPE_COUNT, "unsupported type");
    }
}

// Q8_0 -> FP16 for the live KV blocks only: a copy of dequantize_block_q8_0_f16 (convert.cu, the converter that
// ggml_get_to_fp16_cuda returns for Q8_0 when FP16 is available), with a liveness check per 2048-element chunk.
#define FATTN_Q8_0_NE_ALIGN 2048
static __global__ void flash_attn_convert_live_q8_0_f16(
        const void * __restrict__ vx, half * __restrict__ y, const uint8_t * __restrict__ KV_live,
        const int n_live_rows, const int n_kv_blocks, const int64_t ne_block, const int n_chunks) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL
    constexpr int nint = FATTN_Q8_0_NE_ALIGN/sizeof(int) + WARP_SIZE;

    __shared__ int vals[nint];

    // Grid-stride loop over the 2048-element chunks so that dead chunks cost one flag check, not one block launch:
    for (int chunk = blockIdx.x; chunk < n_chunks; chunk += gridDim.x) {
        const int64_t i0 = int64_t(FATTN_Q8_0_NE_ALIGN)*chunk;
        const int kb = i0 / ne_block;

        int live = 0;
        for (int r = threadIdx.x; r < n_live_rows; r += blockDim.x) {
            live |= KV_live[int64_t(r)*n_kv_blocks + kb];
        }
        if (!__syncthreads_or(live)) {
            continue;
        }

        const int * x0 = ((const int *) vx) + int64_t(chunk) * nint;
        half2 * y2 = (half2 *) (y + i0);

#pragma unroll
        for (int ix0 = 0; ix0 < nint; ix0 += WARP_SIZE) {
            const int ix = ix0 + threadIdx.x;
            vals[ix] = x0[ix];
        }

        __syncthreads();

#pragma unroll
        for (int iy = 0; iy < FATTN_Q8_0_NE_ALIGN; iy += 2*WARP_SIZE) {
            const half * b0 = ((const half  *) vals) + (sizeof(block_q8_0)/sizeof(half)) * ((iy + 2*threadIdx.x)/QK8_0);
            const half    d = *b0;
            const char2  qs = ((const char2 *) (b0 + 1))[threadIdx.x % (QK8_0/2)];

            y2[iy/2 + threadIdx.x] = __hmul2(make_half2((int8_t) qs.x, (int8_t) qs.y), __half2half2(d));
        }

        __syncthreads(); // vals is reused by the next chunk
    }
#else
    GGML_UNUSED_VARS(vx, y, KV_live, n_live_rows, n_kv_blocks, ne_block, n_chunks);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL
}

static bool ggml_cuda_fattn_convert_live_supported(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
}

// Converts only the live KV blocks of t (K or V) to FP16. Returns false if t does not have the cell-major layout of a
// KV cache view or its type is not supported, in which case the caller converts the whole tensor.
static bool ggml_cuda_fattn_convert_live(
        const ggml_tensor * t, half * dst, const uint8_t * KV_live, const int n_live_rows, cudaStream_t stream) {
    const ggml_type type = t->type;
    if (!ggml_cuda_fattn_convert_live_supported(type) || t->ne[3] != 1 || t->ne[1] % FATTN_KQ_STRIDE != 0) {
        return false;
    }
    const size_t ts = ggml_type_size(type);
    const int64_t bs = ggml_blck_size(type);
    // [D, n_kv, n_head_kv, 1] view with the heads of one cell adjacent: nb0 = element, nb2 = one head, nb1 = one cell.
    if (t->nb[0] != ts || t->ne[0] % bs != 0 || t->nb[2] != size_t(t->ne[0]/bs)*ts || t->nb[1] != t->nb[2]*t->ne[2]) {
        return false;
    }

    const int n_kv_blocks = t->ne[1] / FATTN_KQ_STRIDE;
    const int64_t ne_cell = t->ne[0]*t->ne[2];

    if (type == GGML_TYPE_Q8_0 && fp16_available(ggml_cuda_info().devices[ggml_cuda_get_device()].cc) &&
            (ne_cell*FATTN_KQ_STRIDE) % FATTN_Q8_0_NE_ALIGN == 0) {
        const int64_t ne_block = ne_cell*FATTN_KQ_STRIDE;
        const int n_chunks   = ggml_nelements(t) / FATTN_Q8_0_NE_ALIGN;
        const int num_blocks = std::min(n_chunks, 32*ggml_cuda_info().devices[ggml_cuda_get_device()].nsm);
        flash_attn_convert_live_q8_0_f16<<<num_blocks, WARP_SIZE, 0, stream>>>(
            t->data, dst, KV_live, n_live_rows, n_kv_blocks, ne_block, n_chunks);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    const dim3 block_dim(256, 1, 1);
    const int nsplit = std::max<int64_t>(1, std::min<int64_t>(64, ne_cell*FATTN_KQ_STRIDE / (2*4*256)));
    const dim3 block_nums(n_kv_blocks, nsplit, 1);
    const char * src = (const char *) t->data;

    switch (type) {
        case GGML_TYPE_F32:
            flash_attn_convert_live_f16<GGML_TYPE_F32><<<block_nums, block_dim, 0, stream>>>(src, dst, KV_live, n_live_rows, n_kv_blocks, ne_cell);
            break;
        case GGML_TYPE_BF16:
            flash_attn_convert_live_f16<GGML_TYPE_BF16><<<block_nums, block_dim, 0, stream>>>(src, dst, KV_live, n_live_rows, n_kv_blocks, ne_cell);
            break;
        case GGML_TYPE_Q4_0:
            flash_attn_convert_live_f16<GGML_TYPE_Q4_0><<<block_nums, block_dim, 0, stream>>>(src, dst, KV_live, n_live_rows, n_kv_blocks, ne_cell);
            break;
        case GGML_TYPE_Q4_1:
            flash_attn_convert_live_f16<GGML_TYPE_Q4_1><<<block_nums, block_dim, 0, stream>>>(src, dst, KV_live, n_live_rows, n_kv_blocks, ne_cell);
            break;
        case GGML_TYPE_Q5_0:
            flash_attn_convert_live_f16<GGML_TYPE_Q5_0><<<block_nums, block_dim, 0, stream>>>(src, dst, KV_live, n_live_rows, n_kv_blocks, ne_cell);
            break;
        case GGML_TYPE_Q5_1:
            flash_attn_convert_live_f16<GGML_TYPE_Q5_1><<<block_nums, block_dim, 0, stream>>>(src, dst, KV_live, n_live_rows, n_kv_blocks, ne_cell);
            break;
        case GGML_TYPE_Q8_0:
            flash_attn_convert_live_f16<GGML_TYPE_Q8_0><<<block_nums, block_dim, 0, stream>>>(src, dst, KV_live, n_live_rows, n_kv_blocks, ne_cell);
            break;
        default:
            GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// Smallest KV length for which the masked KV block skip (and the per-sequence layouts built on it) are used:
// below it the extra scan launch is not worth its overhead. GGML_CUDA_FA_MASK_SKIP_MIN_KV overrides the default.
static int64_t ggml_cuda_fattn_mask_skip_min_kv() {
    static const int64_t min_kv = [] {
        const char * env = getenv("GGML_CUDA_FA_MASK_SKIP_MIN_KV");
        return env ? (int64_t) atoll(env) : (int64_t) 4096;
    }();
    return min_kv;
}

// Whether the mask of this FlashAttention call can be scanned for dead KV blocks (shape and alignment only).
static bool ggml_cuda_fattn_mask_skip_possible(const ggml_tensor * Q, const ggml_tensor * K, const ggml_tensor * mask) {
    return mask && mask->type == GGML_TYPE_F16 &&
        K->ne[1] >= ggml_cuda_fattn_mask_skip_min_kv() && K->ne[1] % FATTN_KQ_STRIDE == 0 && mask->ne[0] >= K->ne[1] &&
        mask->ne[2] == 1 && mask->ne[1] >= Q->ne[1] && mask->nb[1] % 16 == 0 && mask->nb[3] % 16 == 0 &&
        uintptr_t(mask->data) % 16 == 0;
}

// Whether to scan the mask for dead KV blocks. GGML_CUDA_FA_MASK_SKIP=0 disables the skip (A/B and debugging).
static bool ggml_cuda_fattn_mask_skip_enabled(const ggml_tensor * Q, const ggml_tensor * K, const ggml_tensor * mask) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_FA_MASK_SKIP");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled && ggml_cuda_fattn_mask_skip_possible(Q, K, mask);
}

// ---------------------------------------------------------------------------------------------------------------------
// Per-sequence KV iteration for batches in which every query row is a different sequence of a unified KV cache.
//
// The KV_live flags above are per query TILE. When the query rows of one tile belong to different sequences (batched
// decode of several sequences in one ubatch), the live set of the tile is the union of their cells and nothing is
// skipped. The graph tells the backend how many distinct sequences share the query rows
// (ggml_flash_attn_ext_get_n_seq). When every query row is a different sequence, the vec kernel with one query row per
// block makes each row iterate only over the KV blocks of its own sequence (ggml_cuda_fattn_rows_are_seqs).

// GGML_CUDA_FA_SEQ_ROWS=0 disables the per-sequence layout (A/B and debugging).
static bool ggml_cuda_fattn_seq_layout_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_FA_SEQ_ROWS");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

// Whether the query rows of this call are all different sequences of one unified KV stream, and the KV is long enough
// for the masked KV skip to matter.
static bool ggml_cuda_fattn_rows_are_seqs(const ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];
    return ggml_cuda_fattn_seq_layout_enabled() && Q->ne[3] == 1 && Q->ne[1] > 1 &&
        ggml_flash_attn_ext_get_n_seq_inline(dst) >= Q->ne[1] && ggml_cuda_fattn_mask_skip_possible(Q, K, mask);
}

// Launches the scan; returns the number of KV_live rows (n_seq*ntiles_x).
template <int ncols1>
static int ggml_cuda_fattn_compute_KV_live(
        const ggml_tensor * Q, const ggml_tensor * K, const ggml_tensor * mask, uint8_t * KV_live, cudaStream_t stream) {
    const int warp_size   = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int nwarps      = 256 / warp_size;
    const int ntiles_x    = (Q->ne[1] + ncols1 - 1) / ncols1;
    const int n_kv_blocks = K->ne[1] / FATTN_KQ_STRIDE;

    const dim3 block_dim(256, 1, 1);
    const dim3 blocks_num((n_kv_blocks + nwarps - 1) / nwarps, ntiles_x, Q->ne[3]);
    const int64_t s31 = mask->nb[1] / sizeof(half);
    const int64_t s33 = mask->nb[3] / sizeof(half);

    ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num, block_dim, 0, stream);
    ggml_cuda_kernel_launch(flash_attn_mask_to_KV_live<ncols1>, launch_params,
        (const half *) mask->data, KV_live, n_kv_blocks, int(Q->ne[1]), int(mask->ne[3]), s31, s33);
    CUDA_CHECK(cudaGetLastError());

    return ntiles_x*Q->ne[3];
}

template<int D, int ncols1, int ncols2> // D == head size
__launch_bounds__(D, 1)
static __global__ void flash_attn_stream_k_fixup_uniform(
        float * dst_ptr,
        const float2 * dst_fixup_ptr,
        const int ne01, const int ne02,
        const int ne12, const int nblocks_stream_k,
        const int gqa_ratio,
        const int blocks_per_tile,
        const uint3 fd_iter_j_z_ne12,
        const uint3 fd_iter_j_z,
        const uint3 fd_iter_j) {
    constexpr int ncols = ncols1*ncols2;
    ggml_cuda_pdl_lc();
    float        * GGML_CUDA_RESTRICT dst       = dst_ptr;
    const float2 * GGML_CUDA_RESTRICT dst_fixup = dst_fixup_ptr;

    const int tile_idx = blockIdx.x; // One block per output tile.
    const int j        = blockIdx.y;
    const int c        = blockIdx.z;
    const int jc       = j*ncols2 + c;
    const int tid      = threadIdx.x;

    // nblocks_stream_k is a multiple of ntiles_dst (== gridDim.x), so each tile gets the same number of blocks.
    const int b_first = tile_idx * blocks_per_tile;
    const int b_last  = b_first + blocks_per_tile - 1;

    const float * dst_fixup_data = ((const float *) dst_fixup) + nblocks_stream_k*(2*2*ncols);

    // z_KV == K/V head index, zt_gqa = Q head start index per K/V head, jt = token position start index
    const uint2 dm0 = fast_div_modulo(tile_idx, fd_iter_j_z_ne12);
    const uint2 dm1 = fast_div_modulo(dm0.y,    fd_iter_j_z);
    const uint2 dm2 = fast_div_modulo(dm1.y,    fd_iter_j);

    const int sequence = dm0.x;
    const int z_KV     = dm1.x;
    const int zt_gqa   = dm2.x;
    const int jt       = dm2.y;

    const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2; // Global Q head start index.

    if (jt*ncols1 + j >= ne01 || zt_gqa*ncols2 + c >= gqa_ratio) {
        return;
    }

    dst += sequence*ne02*ne01*D + jt*ne02*(ncols1*D) + zt_Q*D + (j*ne02 + c)*D + tid;

    ggml_cuda_pdl_sync();
    // Load the partial result that needs a fixup
    float dst_val = *dst;
    float max_val;
    float rowsum;
    {
        const float2 tmp = dst_fixup[b_last*ncols + jc];
        max_val = tmp.x;
        rowsum  = tmp.y;
    }

    // Combine with all previous blocks in this tile.
    for (int bidx = b_last - 1; bidx >= b_first; --bidx) {
        const float dst_add = dst_fixup_data[bidx*ncols*D + jc*D + tid];

        const float2 tmp = dst_fixup[(nblocks_stream_k + bidx)*ncols + jc];

        const float max_val_new = fmaxf(max_val, tmp.x);

        const float diff_val = max_val - max_val_new;
        const float diff_add = tmp.x   - max_val_new;

        const float scale_val = diff_val >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_val) : 0.0f;
        const float scale_add = diff_add >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_add) : 0.0f;

        dst_val = scale_val*dst_val + scale_add*dst_add;
        rowsum  = scale_val*rowsum  + scale_add*tmp.y;

        max_val = max_val_new;
    }

    // Write back final result:
    *dst = fattn_div_rowsum(dst_val, rowsum);
}

// General fixup kernel for the case where the number of blocks per tile is not uniform across tiles
// (blocks_num.x not a multiple of ntiles_dst)
template <int D, int ncols1, int ncols2> // D == head size
__launch_bounds__(D, 1)
static __global__ void flash_attn_stream_k_fixup_general(
        float * dst_ptr,
        const float2 * dst_fixup_ptr,
        const int ne01, const int ne02,
        const int gqa_ratio,
        const int total_work,
        const uint3 fd_iter_k_j_z_ne12,
        const uint3 fd_iter_k_j_z,
        const uint3 fd_iter_k_j,
        const uint3 fd_iter_k) {
    float        * GGML_CUDA_RESTRICT dst       = dst_ptr;
    const float2 * GGML_CUDA_RESTRICT dst_fixup = dst_fixup_ptr;
    constexpr int ncols = ncols1*ncols2;

    const int bidx0 = blockIdx.x;
    const int j     = blockIdx.y;
    const int c     = blockIdx.z;
    const int jc    = j*ncols2 + c;
    const int tid   = threadIdx.x;

    const float * dst_fixup_data = ((const float *) dst_fixup) + gridDim.x*(2*2*ncols);

    const int kbc0      = int64_t(bidx0 + 0)*total_work / gridDim.x;
    const int kbc0_stop = int64_t(bidx0 + 1)*total_work / gridDim.x;

    const bool did_not_have_any_data   = kbc0 == kbc0_stop;
    const bool wrote_beginning_of_tile = fastmodulo(kbc0, fd_iter_k) == 0;
    const bool did_not_write_last      = fastdiv(kbc0, fd_iter_k) == fastdiv(kbc0_stop, fd_iter_k) && fastmodulo(kbc0_stop, fd_iter_k) != 0;
    if (did_not_have_any_data || wrote_beginning_of_tile || did_not_write_last) {
        return;
    }

    // z_KV == K/V head index, zt_gqa = Q head start index per K/V head, jt = token position start index
    const uint2 dm0 = fast_div_modulo(kbc0, fd_iter_k_j_z_ne12);
    const uint2 dm1 = fast_div_modulo(dm0.y, fd_iter_k_j_z);
    const uint2 dm2 = fast_div_modulo(dm1.y, fd_iter_k_j);
    const uint2 dm3 = fast_div_modulo(dm2.y, fd_iter_k);

    const int sequence = dm0.x;
    const int z_KV     = dm1.x;
    const int zt_gqa   = dm2.x;
    const int jt       = dm3.x;

    const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2; // Global Q head start index.

    if (jt*ncols1 + j >= ne01 || zt_gqa*ncols2 + c >= gqa_ratio) {
        return;
    }

    dst += sequence*ne02*ne01*D + jt*ne02*(ncols1*D) + zt_Q*D + (j*ne02 + c)*D + tid;

    // Load the partial result that needs a fixup:
    float dst_val = 0.0f;
    float max_val = 0.0f;
    float rowsum  = 0.0f;
    ggml_cuda_pdl_sync();
    {
        dst_val = *dst;

        const float2 tmp = dst_fixup[bidx0*ncols + jc];
        max_val = tmp.x;
        rowsum  = tmp.y;
    }

    // Iterate over previous blocks and compute the combined results.
    // All CUDA blocks that get here must have a previous block that needs a fixup.
    const int tile_kbc0 = fastdiv(kbc0, fd_iter_k);
    int bidx = bidx0 - 1;
    int kbc_stop = kbc0;
    while(true) {
        const int kbc = int64_t(bidx)*total_work / gridDim.x;
        if (kbc == kbc_stop) { // Did not have any data.
            bidx--;
            kbc_stop = kbc;
            continue;
        }

        const float dst_add = dst_fixup_data[bidx*ncols*D + jc*D + tid];

        const float2 tmp = dst_fixup[(gridDim.x + bidx)*ncols + jc];

        // Scale the current and new value accumulators depending on the max. values.
        const float max_val_new = fmaxf(max_val, tmp.x);

        const float diff_val = max_val - max_val_new;
        const float diff_add = tmp.x   - max_val_new;

        const float scale_val = diff_val >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_val) : 0.0f;
        const float scale_add = diff_add >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_add) : 0.0f;

        dst_val = scale_val*dst_val + scale_add*dst_add;
        rowsum  = scale_val*rowsum  + scale_add*tmp.y;

        max_val = max_val_new;

        // If this block started in a previous tile we are done and don't need to combine additional partial results.
        if (fastmodulo(kbc, fd_iter_k) == 0 || fastdiv(kbc, fd_iter_k) < tile_kbc0) {
            break;
        }
        bidx--;
        kbc_stop = kbc;
    }

    // Write back final result:
    *dst = fattn_div_rowsum(dst_val, rowsum);
}

bool ggml_cuda_q8_m1_preq_claim(
        ggml_backend_cuda_context & ctx, const void * dst_data, const int nblk, int32_t ** out_aq, float ** out_ad);

template<int D, bool sigmoid_epi = false> // D == head size
__launch_bounds__(D, 1)
static __global__ void flash_attn_combine_results(
        const float  * VKQ_parts_ptr,
        const float2 * VKQ_meta_ptr,
        float * dst_ptr,
        const int parallel_blocks,
        const float * gate_ptr,
        const int64_t gate_s1,
        const int64_t gate_s2,
        int32_t * preq_aq,
        float * preq_ad) {
    ggml_cuda_pdl_lc();
    const float  * GGML_CUDA_RESTRICT VKQ_parts = VKQ_parts_ptr;
    const float2 * GGML_CUDA_RESTRICT VKQ_meta  = VKQ_meta_ptr;
    float        * GGML_CUDA_RESTRICT dst       = dst_ptr;
    // Dimension 0: threadIdx.x
    // Dimension 1: blockIdx.x
    // Dimension 2: blockIdx.y
    // Dimension 3: blockIdx.z
    // Memory layout is permuted with [0, 2, 1, 3]

    const int ne01 = gridDim.x;
    const int ne02 = gridDim.y;

    const int col      = blockIdx.x;
    const int head     = blockIdx.y;
    const int sequence = blockIdx.z;

    const int j_dst_unrolled = (sequence*ne01 + col)*ne02 + head;

    VKQ_parts += j_dst_unrolled * parallel_blocks*D;
    VKQ_meta  += j_dst_unrolled * parallel_blocks;
    dst       += j_dst_unrolled *                 D;

    const int tid = threadIdx.x;
    __builtin_assume(tid < D);

    extern __shared__ float2 meta[];
    ggml_cuda_pdl_sync();
    for (int i = tid; i < 2*parallel_blocks; i += D) {
        ((float *) meta)[i] = ((const float *)VKQ_meta) [i];
    }

    __syncthreads();

    float kqmax = meta[0].x;
    for (int l = 1; l < parallel_blocks; ++l) {
        kqmax = max(kqmax, meta[l].x);
    }

    float VKQ_numerator   = 0.0f;
    float VKQ_denominator = 0.0f;
    for (int l = 0; l < parallel_blocks; ++l) {
        const float KQ_max_scale = fattn_combine_scale(meta[l].x, kqmax);

        VKQ_numerator   += KQ_max_scale * VKQ_parts[l*D + tid];
        VKQ_denominator += KQ_max_scale * meta[l].y;
    }

    if constexpr (!sigmoid_epi) {
        GGML_UNUSED_VARS(gate_ptr, gate_s1, gate_s2, preq_aq, preq_ad);
        dst[tid] = fattn_div_rowsum(VKQ_numerator, VKQ_denominator);
    } else {
        // Same expression and operand order as WAVE 24B-2 (op_sigmoid(g) * attn) -> bit-identical.
        const float attn = fattn_div_rowsum(VKQ_numerator, VKQ_denominator);
        const float g    = gate_ptr[(int64_t) tid + (int64_t) head*gate_s1 + (int64_t) (sequence*ne01 + col)*gate_s2];
        const float out  = (1.0f / (1.0f + expf(-g))) * attn;
        dst[tid] = out;
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
        static_assert(D % 64 == 0, "preq emit needs full waves");
        if (preq_aq != nullptr) { // one Q8_1 block per 32 lanes, all lanes active (no early exit above)
            q8_preq_emit_32lane(out, j_dst_unrolled*(D/32) + (tid >> 5), tid, preq_aq, preq_ad);
        }
#endif
    }
}

#ifdef GGML_USE_HIP
static inline bool ggml_hip_fattn_wavefit_merge(const ggml_tensor * dst, int splits) {
    const bool epi_sig = g_fa_sigmoid_epi.fa == dst && !g_fa_sigmoid_epi.consumed;
    return splits > 1 && !epi_sig && ggml_hip_fattn_wavefit_inplace_enabled();
}

// As in the D=128 fused kernel, dst_meta carries parts, float2 metadata and row counters.
static inline void ggml_hip_wavefit_alloc(ggml_cuda_pool_alloc<float2> & scratch, const ggml_tensor * dst,
                                         int splits, cudaStream_t stream) {
    const size_t rows = ggml_nrows(dst);
    const size_t offset = splits*(ggml_nelements(dst)/2 + rows);
    scratch.alloc(offset + (rows + 1)/2);
    CUDA_CHECK(cudaMemsetAsync(scratch.ptr + offset, 0, rows*sizeof(unsigned int), stream));
}

template<int D>
static __device__ __forceinline__ void ggml_hip_wavefit_combine(
        const float * parts, const float2 * meta, unsigned int * counters, float * dst, size_t row) {
    const int tid = threadIdx.y*blockDim.x + threadIdx.x;
    const int splits = gridDim.y;
    __shared__ bool last;

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        last = atomicAdd(counters + row, 1u) == gridDim.y - 1;
    }
    __syncthreads();
    if (last) {
        __threadfence();
        parts += row*splits*D;
        meta  += row*splits;
        dst   += row*D;
        float kqmax = meta[0].x;
        for (int l = 1; l < splits; ++l) {
            kqmax = max(kqmax, meta[l].x);
        }
        for (int i = tid; i < D; i += blockDim.x*blockDim.y) {
            float numerator = 0.0f;
            float denominator = 0.0f;
            for (int l = 0; l < splits; ++l) {
                const float scale = fattn_combine_scale(meta[l].x, kqmax);
                numerator   += scale * parts[l*D + i];
                denominator += scale * meta[l].y;
            }
            dst[i] = fattn_div_rowsum(numerator, denominator);
        }
        __syncthreads();
        if (tid == 0) {
            atomicExch(counters + row, 0u);
        }
    }
    // A grouped CTA may reuse last for the next head or column.
    __syncthreads();
}
#endif

// KV split count (gridDim.y) for the non-stream-k kernels: start at the occupancy limit and grow while the tail
// efficiency of the last wave of blocks improves. Shared by launch_fattn and the Wave 11A exact-split mode.
static int ggml_cuda_fattn_parallel_blocks(const int ntiles_dst, const int ntiles_KV, const int max_blocks_per_sm, const int nsm) {
#ifdef GGML_USE_HIP
    if (ggml_hip_fattn_wavefit_enabled()) {
        static const auto params = ggml_hip_wavefit_params::from_env();
        return ggml_hip_wavefit_parallel_blocks(ntiles_dst, ntiles_KV, max_blocks_per_sm, nsm, params);
    }
#endif
    // parallel_blocks must not be larger than what the tensor size allows:
    int parallel_blocks = std::min(max_blocks_per_sm, ntiles_KV);

    // If ntiles_total % blocks_per_wave != 0 then some efficiency is lost due to tail effects.
    // Test whether parallel_blocks can be set to a higher value for better efficiency.
    const int blocks_per_wave = nsm * max_blocks_per_sm;
    int nwaves_best = 0;
    int efficiency_percent_best = 0;
    for (int parallel_blocks_test = parallel_blocks; parallel_blocks_test <= ntiles_KV; ++parallel_blocks_test) {
        const int nblocks_total = ntiles_dst * parallel_blocks_test;
        const int nwaves = (nblocks_total + blocks_per_wave - 1) / blocks_per_wave;
        const int efficiency_percent = 100 * nblocks_total / (nwaves*blocks_per_wave);

        // Stop trying configurations with more waves if we already have good efficiency to avoid excessive overhead.
        if (efficiency_percent_best >= 95 && nwaves > nwaves_best) {
            break;
        }

        if (efficiency_percent > efficiency_percent_best) {
            nwaves_best = nwaves;
            efficiency_percent_best = efficiency_percent;
            parallel_blocks = parallel_blocks_test;
        }
    }
    return parallel_blocks;
}

template <int DV, int ncols1, int ncols2>
void launch_fattn(
    ggml_backend_cuda_context & ctx, ggml_tensor * dst, fattn_kernel_t fattn_kernel, const int nwarps, const size_t nbytes_shared,
    const int nbatch_fa, const bool need_f16_K, const bool need_f16_V, const bool stream_k, const int warp_size = WARP_SIZE,
    const bool kv_skip_supported = true, // false if the kernel cannot skip dead KV blocks (see flash_attn_mask_to_KV_live)
    const int parallel_blocks_fixed = 0, // > 0: use this KV split count (clamped to ntiles_KV) instead of the heuristic
    fattn_kernel_t sig_epi_kernel = nullptr, // WAVE 26A: gate-epilogue twin of fattn_kernel, used only if parallel_blocks == 1
    fattn_kernel_t inplace_kernel = nullptr
) {
    constexpr int ncols = ncols1 * ncols2;

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));

    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    ggml_tensor * KQV = dst;

    GGML_ASSERT(Q->type == GGML_TYPE_F32);
    GGML_ASSERT(KQV->type == GGML_TYPE_F32);

    GGML_ASSERT(Q->nb[0] == ggml_element_size(Q));
    GGML_ASSERT(K->nb[0] == ggml_element_size(K));
    GGML_ASSERT(V->nb[0] == ggml_element_size(V));

    GGML_ASSERT(!mask || mask->type == GGML_TYPE_F16);

    ggml_cuda_pool & pool = ctx.pool();
    cudaStream_t main_stream = ctx.stream();
    const int id  = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[id].cc;
    const int nsm = ggml_cuda_info().devices[id].nsm;

    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(KQV, need_f16_K, need_f16_V);

    ggml_cuda_pool_alloc<int>    KV_max(pool);
    ggml_cuda_pool_alloc<uint8_t> KV_live(pool);
    ggml_cuda_pool_alloc<float>  dst_tmp(pool);
    ggml_cuda_pool_alloc<float2> dst_tmp_meta(pool);

    // Scan the mask for KV blocks that are fully masked for a whole query tile (other sequences in a unified KV cache).
    int n_KV_live_rows = 0;
    if (kv_skip_supported && ggml_cuda_fattn_mask_skip_enabled(Q, K, mask)) {
        const int ntiles_x_live = (Q->ne[1] + ncols1 - 1) / ncols1;
        KV_live.alloc(size_t(ntiles_x_live)*Q->ne[3]*(K->ne[1]/FATTN_KQ_STRIDE));
        n_KV_live_rows = ggml_cuda_fattn_compute_KV_live<ncols1>(Q, K, mask, KV_live.ptr, main_stream);
    }

    const char * K_data = (const char *) K->data;
    size_t nb11 = K->nb[1];
    size_t nb12 = K->nb[2];
    size_t nb13 = K->nb[3];

    const char * V_data = (const char *) V->data;
    size_t nb21 = V->nb[1];
    size_t nb22 = V->nb[2];
    size_t nb23 = V->nb[3];

    if (need_f16_K && K->type != GGML_TYPE_F16) {
        const size_t bs = ggml_blck_size(K->type);
        const size_t ts = ggml_type_size(K->type);

        GGML_ASSERT(f16_extra.K != 0);
        half * K_f16 = (half *) f16_extra.K;
        if (ggml_is_contiguously_allocated(K)) {
            // With a KV_live scan only the KV blocks that some query tile reads are converted:
            if (!KV_live.ptr || !ggml_cuda_fattn_convert_live(K, K_f16, KV_live.ptr, n_KV_live_rows, main_stream)) {
                to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(K->type);
                to_fp16(K_data, K_f16, ggml_nelements(K), main_stream);
            }

            nb11 = nb11*bs*sizeof(half)/ts;
            nb12 = nb12*bs*sizeof(half)/ts;
            nb13 = nb13*bs*sizeof(half)/ts;
        } else {
            GGML_ASSERT(K->nb[0] == ts);
            to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(K->type);
            const int64_t s01 = nb11 / ts;
            const int64_t s02 = nb12 / ts;
            const int64_t s03 = nb13 / ts;
            to_fp16(K_data, K_f16, K->ne[0], K->ne[1], K->ne[2], K->ne[3], s01, s02, s03, main_stream);

            nb11 = K->ne[0] * sizeof(half);
            nb12 = K->ne[1] * nb11;
            nb13 = K->ne[2] * nb12;
        }
        K_data = (char *) K_f16;
    }

    if (need_f16_V && V->type != GGML_TYPE_F16) {
        if (V_is_K_view) {
            V_data = K_data;
            nb21   = nb11;
            nb22   = nb12;
            nb23   = nb13;
        } else {
            const size_t bs = ggml_blck_size(V->type);
            const size_t ts = ggml_type_size(V->type);

            GGML_ASSERT(f16_extra.V != 0);
            half * V_f16 = (half *) f16_extra.V;
            if (ggml_is_contiguously_allocated(V)) {
                if (!KV_live.ptr || !ggml_cuda_fattn_convert_live(V, V_f16, KV_live.ptr, n_KV_live_rows, main_stream)) {
                    to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(V->type);
                    to_fp16(V_data, V_f16, ggml_nelements(V), main_stream);
                }
                V_data = (char *) V_f16;

                nb21 = nb21*bs*sizeof(half)/ts;
                nb22 = nb22*bs*sizeof(half)/ts;
                nb23 = nb23*bs*sizeof(half)/ts;
            } else {
                GGML_ASSERT(V->nb[0] == ts);
                to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(V->type);
                const int64_t s01 = nb21 / ts;
                const int64_t s02 = nb22 / ts;
                const int64_t s03 = nb23 / ts;
                to_fp16(V_data, V_f16, V->ne[0], V->ne[1], V->ne[2], V->ne[3], s01, s02, s03, main_stream);

                nb21 = V->ne[0] * sizeof(half);
                nb22 = V->ne[1] * nb21;
                nb23 = V->ne[2] * nb22;
            }
            V_data = (char *) V_f16;
        }
    }

    const int ntiles_x     = ((Q->ne[1] + ncols1 - 1) / ncols1);
    const int gqa_ratio    = Q->ne[2] / K->ne[2];
    const int ntiles_z_gqa = ((gqa_ratio + ncols2 - 1) / ncols2);
    const int ntiles_dst   = ntiles_x * ntiles_z_gqa * K->ne[2] * Q->ne[3];

    // Optional optimization where the mask is scanned to determine whether part of the calculation can be skipped.
    // Only worth the overhead if there is at lease one FATTN_KQ_STRIDE x FATTN_KQ_STRIDE square to be skipped or
    //     multiple sequences of possibly different lengths.
    // Not needed with KV_live: the dead tail blocks are skipped like any other dead block.
    if (!KV_live.ptr && mask && mask->ne[2] == 1 && K->ne[1] % FATTN_KQ_STRIDE == 0 && (Q->ne[1] >= 1024 || Q->ne[3] > 1)) {
        const int64_t s31 = mask->nb[1] / sizeof(half2);
        const int64_t s33 = mask->nb[3] / sizeof(half2);

        const dim3 blocks_num_KV_max(ntiles_x, Q->ne[3], 1);
        const dim3 block_dim_KV_max(FATTN_KQ_STRIDE/2, 1, 1);

        const int ne_KV_max = blocks_num_KV_max.x*blocks_num_KV_max.y;
        const int iter_k = K->ne[1] / FATTN_KQ_STRIDE;

        KV_max.alloc(ne_KV_max);
        ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num_KV_max, block_dim_KV_max, 0, main_stream);
        ggml_cuda_kernel_launch(flash_attn_mask_to_KV_max<ncols1>, launch_params,
            (const half2 *) mask->data, KV_max.ptr, iter_k, s31, s33, (int) mask->ne[3], (int) Q->ne[1]);
        CUDA_CHECK(cudaGetLastError());
    }

    const dim3 block_dim(warp_size, nwarps, 1);
    int max_blocks_per_sm = 1; // Max. number of active blocks limited by occupancy.
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, fattn_kernel, block_dim.x * block_dim.y * block_dim.z, nbytes_shared));
    GGML_ASSERT(max_blocks_per_sm > 0);
    int parallel_blocks = max_blocks_per_sm;

    const int ntiles_KV = (K->ne[1] + nbatch_fa - 1) / nbatch_fa; // Max. number of parallel blocks limited by KV cache length.

    bool inplace = false;
#ifndef GGML_USE_HIP
    GGML_UNUSED(inplace_kernel);
#endif
    dim3 blocks_num;
    if (stream_k) {
        // For short contexts it can be faster to have the SMs work on whole tiles because this lets us skip the fixup.
        const int max_blocks = max_blocks_per_sm*nsm;
        const int tiles_nwaves = (ntiles_dst + max_blocks - 1) / max_blocks;
        const int tiles_efficiency_percent = 100 * ntiles_dst / (max_blocks*tiles_nwaves);

        const bool use_stream_k = cc >= GGML_CUDA_CC_ADA_LOVELACE || amd_wmma_available(cc) || tiles_efficiency_percent < 75;

        blocks_num.x = ntiles_dst;
        blocks_num.y = 1;
        blocks_num.z = 1;

        if(use_stream_k) {
            const int nblocks_stream_k_raw = std::min(max_blocks, ntiles_KV*ntiles_dst);
            // Round down to a multiple of ntiles_dst so that each output tile gets the same number of blocks (avoids fixup).
            // Only do this if the occupancy loss from rounding is acceptable.
            const int nblocks_stream_k_rounded = (nblocks_stream_k_raw / ntiles_dst) * ntiles_dst;
            const int max_efficiency_loss_percent = 5;
            const int efficiency_loss_percent = nblocks_stream_k_rounded > 0
                ? 100 * (nblocks_stream_k_raw - nblocks_stream_k_rounded) / nblocks_stream_k_raw
                : 100;
            const int nblocks_stream_k = efficiency_loss_percent <= max_efficiency_loss_percent
                ? nblocks_stream_k_rounded
                : nblocks_stream_k_raw;

            blocks_num.x = nblocks_stream_k;
        }

        if (ntiles_dst % blocks_num.x != 0) { // Fixup is only needed if the SMs work on fractional tiles.
            dst_tmp_meta.alloc((size_t(blocks_num.x) * ncols * (2 + DV/2)));
        }
    } else {
        parallel_blocks = ggml_cuda_fattn_parallel_blocks(ntiles_dst, ntiles_KV, max_blocks_per_sm, nsm);

#if defined(GGML_USE_HIP)
        // C8-1-LCATTN (b): single-token decode at long context reads the KV with too few blocks in flight (~8% of HBM peak
        // flat from 32k on MI210). Multiply the KV split count by GGML_HIP_FA_VEC_LONGCTX_PB (default 1 = C7r = off; opt-in) when
        // n_q == 1 and n_kv >= GGML_HIP_FA_VEC_LONGCTX_MIN_KV (default 32768).
        if (Q->ne[1] == 1) {
            static const int pb_mult = [] {
                const char * e = getenv("GGML_HIP_FA_VEC_LONGCTX_PB");
                return e ? std::max(1, atoi(e)) : 1; // default OFF: gate r2 showed PB=4 cuts FA BW 95->85 GB/s and tg -7..-10% at d>=32k
            }();
            static const int pb_min_kv = [] {
                const char * e = getenv("GGML_HIP_FA_VEC_LONGCTX_MIN_KV");
                return e ? atoi(e) : 32768;
            }();
            if (pb_mult > 1 && K->ne[1] >= pb_min_kv) {
                parallel_blocks = std::min(ntiles_KV, parallel_blocks*pb_mult);
                static bool logged = false;
                if (!logged) {
                    logged = true;
                    GGML_LOG_WARN("launch_fattn: GGML_HIP_FA_VEC_LONGCTX_PB long-context split ran (n_kv=%lld parallel_blocks=%d)\n",
                        (long long) K->ne[1], parallel_blocks);
                }
            }
        }
#endif // defined(GGML_USE_HIP)

        if (parallel_blocks_fixed > 0) {
            parallel_blocks = std::min(parallel_blocks_fixed, ntiles_KV);
        }

        blocks_num.x = ntiles_x;
        blocks_num.y = parallel_blocks;
        blocks_num.z = ntiles_z_gqa*K->ne[2]*Q->ne[3];

#ifdef GGML_USE_HIP
        inplace = inplace_kernel && ggml_hip_fattn_wavefit_merge(dst, parallel_blocks);
        if (inplace) {
            ggml_hip_wavefit_alloc(dst_tmp_meta, dst, parallel_blocks, main_stream);
            fattn_kernel = inplace_kernel;
        }
#endif
        if (parallel_blocks > 1 && !inplace) {
            dst_tmp.alloc(parallel_blocks*ggml_nelements(KQV));
            dst_tmp_meta.alloc(parallel_blocks*ggml_nrows(KQV));
        }
    }

    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;

    memcpy(&scale,         (const float *) KQV->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *) KQV->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const uint32_t n_head      = Q->ne[2];
    const uint32_t n_head_log2 = 1u << uint32_t(floorf(log2f(float(n_head))));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    // FA-INT64-OFFSET: the kernels take these strides as int32; a truncated stride is a silently wrong
    // address, so refuse instead. nb32 is int64_t so 4D masks with nb[2] > INT32_MAX are supported.
    GGML_ASSERT(Q->nb[1] <= INT32_MAX && Q->nb[2] <= INT32_MAX && Q->nb[3] <= INT32_MAX);
    GGML_ASSERT(nb11 <= INT32_MAX && nb12 <= INT32_MAX && nb21 <= INT32_MAX && nb22 <= INT32_MAX);
    GGML_ASSERT(!mask || mask->nb[1] <= INT32_MAX);

    // TODO other tensor dimensions after removal of WMMA kernel:
    const uint3 ne01 = init_fastdiv_values(Q->ne[1]);

    GGML_ASSERT(block_dim.x % warp_size == 0);

        ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num, block_dim, nbytes_shared, main_stream);
        // WAVE 26A (GGML_HIP_FA_SIGMOID_W26A, default 1): at parallel_blocks == 1 there is no combine for the 18B/21C
        // epilogue to ride on, so launch the single-head kernel's sig_epi twin instead: it writes sigmoid(gate) * attn
        // straight into the MUL output (+ Q8_1 out-proj preq). The otherwise-unused dst_meta/sinks args carry gate/aq.
        fattn_kernel_t launch_kernel = fattn_kernel;
        float *        launch_dst    = !stream_k && parallel_blocks > 1 && !inplace ? dst_tmp.ptr : (float *) KQV->data;
        float2 *       launch_meta   = dst_tmp_meta.ptr;
        const char *   launch_sinks  = sinks ? ((const char *) sinks->data) : nullptr;
#if defined(GGML_USE_HIP)
        if constexpr (DV == 256 && ncols == 1) {
            static const bool w26a_on = [] {
                const char * e = getenv("GGML_HIP_FA_SIGMOID_W26A");
                return e == nullptr || atoi(e) != 0;
            }();
            ggml_cuda_fa_sigmoid_epi & epi = g_fa_sigmoid_epi;
            if (w26a_on && sig_epi_kernel != nullptr && !stream_k && parallel_blocks == 1 && sinks == nullptr &&
                    epi.fa == KQV && !epi.consumed && GGML_CUDA_CC_IS_CDNA2(cc) && ggml_is_contiguous(KQV) &&
                    epi.ne0 == DV && epi.ne1 == Q->ne[2] && epi.ne2 == Q->ne[1]*Q->ne[3] &&
                    epi.s1 == 2*DV && epi.s2 == epi.s1*epi.ne1 &&
                    ggml_nelements(KQV) == epi.ne0*epi.ne1*epi.ne2) {
                int32_t * preq_aq = nullptr;
                float   * preq_ad = nullptr;
                const int64_t total = ggml_nelements(KQV);
                if (epi.want_preq && (total & 1023) == 0 &&
                        ggml_cuda_q8_m1_preq_claim(ctx, epi.out, (int) (total / 32), &preq_aq, &preq_ad)) {
                    GGML_ASSERT((char *) preq_ad == (char *) preq_aq + total); // kernel derives ad from aq
                } else {
                    preq_aq = nullptr;
                }
                launch_kernel = sig_epi_kernel;
                launch_dst    = epi.out;
                launch_meta   = (float2 *) const_cast<float *>(epi.gate);
                launch_sinks  = (const char *) preq_aq;
                epi.consumed  = true;
            }
        }
#else
        GGML_UNUSED(sig_epi_kernel);
#endif // defined(GGML_USE_HIP)
        ggml_cuda_kernel_launch(launch_kernel, launch_params,
        (const char *) Q->data,
        K_data,
        V_data,
        mask ? ((const char *) mask->data) : nullptr,
        launch_sinks,
        KV_max.ptr,
        KV_live.ptr,
        launch_dst, launch_meta,
        scale, max_bias, m0, m1, n_head_log2, logit_softcap,
        Q->ne[0], ne01,     Q->ne[2], Q->ne[3], Q->nb[1], Q->nb[2], Q->nb[3],
        K->ne[0], K->ne[1], K->ne[2], K->ne[3], nb11, nb12, nb13,
        nb21, nb22, nb23,
        mask ? mask->ne[1] : 0, mask ? mask->ne[2] : 0, mask ? mask->ne[3] : 0,
        mask ? mask->nb[1] : 0, mask ? mask->nb[2] : 0, mask ? mask->nb[3] : 0
    );
    CUDA_CHECK(cudaGetLastError());

    if (stream_k) {
        if ((int)blocks_num.x % ntiles_dst == 0 && (int)blocks_num.x > ntiles_dst) {
            // Optimized fixup: nblocks_stream_k is a multiple of ntiles_dst, launch one block per tile.
            const int nblocks_sk  = (int)blocks_num.x;
            const int bpt         = nblocks_sk / ntiles_dst;

            const uint3 fd0 = init_fastdiv_values(ntiles_x * ntiles_z_gqa * K->ne[2]);
            const uint3 fd1 = init_fastdiv_values(ntiles_x * ntiles_z_gqa);
            const uint3 fd2 = init_fastdiv_values(ntiles_x);

            const dim3 block_dim_combine(DV, 1, 1);
            const dim3 blocks_num_combine = {(unsigned)ntiles_dst, ncols1, ncols2};

            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num_combine, block_dim_combine, 0, main_stream);
            ggml_cuda_kernel_launch(flash_attn_stream_k_fixup_uniform<DV, ncols1, ncols2>, launch_params,
                (float *) KQV->data, dst_tmp_meta.ptr,
                 Q->ne[1], Q->ne[2], K->ne[2], nblocks_sk,
                 gqa_ratio, bpt, fd0, fd1, fd2);
        } else if (ntiles_dst % blocks_num.x != 0) {
            // General fixup for the cases where nblocks_stream_k < ntiles_dst.
            const int total_work = ntiles_KV * ntiles_dst;

            const uint3 fd_k_j_z_ne12 = init_fastdiv_values(ntiles_KV * ntiles_x * ntiles_z_gqa * K->ne[2]);
            const uint3 fd_k_j_z      = init_fastdiv_values(ntiles_KV * ntiles_x * ntiles_z_gqa);
            const uint3 fd_k_j        = init_fastdiv_values(ntiles_KV * ntiles_x);
            const uint3 fd_k          = init_fastdiv_values(ntiles_KV);

            const dim3 block_dim_combine(DV, 1, 1);
            const dim3 blocks_num_combine = {blocks_num.x, ncols1, ncols2};

            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num_combine, block_dim_combine, 0, main_stream);
            ggml_cuda_kernel_launch(flash_attn_stream_k_fixup_general<DV, ncols1, ncols2>, launch_params,
                (float *) KQV->data, dst_tmp_meta.ptr,
                 Q->ne[1], Q->ne[2], gqa_ratio, total_work,
                 fd_k_j_z_ne12, fd_k_j_z, fd_k_j, fd_k);
        }
    } else if (parallel_blocks > 1 && !inplace) {
        const dim3 block_dim_combine(DV, 1, 1);
        const dim3 blocks_num_combine(Q->ne[1], Q->ne[2], Q->ne[3]);
        const size_t nbytes_shared_combine = parallel_blocks*sizeof(float2);

        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num_combine, block_dim_combine, nbytes_shared_combine, main_stream);
        bool sigmoid_fused = false;
#if defined(GGML_USE_HIP)
        if constexpr (DV == 256) {
            // WAVE 18B-FA: fused sigmoid gate epilogue (armed by ggml_cuda_try_fuse for this exact FA node only).
            ggml_cuda_fa_sigmoid_epi & epi = g_fa_sigmoid_epi;
            if (epi.fa == KQV && !epi.consumed && GGML_CUDA_CC_IS_CDNA2(cc) && ggml_is_contiguous(KQV) &&
                    epi.ne0 == DV && epi.ne1 == Q->ne[2] && epi.ne2 == Q->ne[1]*Q->ne[3] &&
                    ggml_nelements(KQV) == epi.ne0*epi.ne1*epi.ne2) {
                int32_t * preq_aq = nullptr;
                float   * preq_ad = nullptr;
                const int64_t total = ggml_nelements(KQV);
                if (epi.want_preq && (total & 1023) == 0 &&
                        !ggml_cuda_q8_m1_preq_claim(ctx, epi.out, (int) (total / 32), &preq_aq, &preq_ad)) {
                    preq_aq = nullptr;
                    preq_ad = nullptr;
                }
                ggml_cuda_kernel_launch(flash_attn_combine_results<DV, true>, launch_params,
                    dst_tmp.ptr, dst_tmp_meta.ptr, epi.out, parallel_blocks,
                    epi.gate, epi.s1, epi.s2, preq_aq, preq_ad);
                epi.consumed  = true;
                sigmoid_fused = true;
            }
        }
#endif // defined(GGML_USE_HIP)
        if (!sigmoid_fused) {
            ggml_cuda_kernel_launch(flash_attn_combine_results<DV>, launch_params,
                dst_tmp.ptr, dst_tmp_meta.ptr, (float *) KQV->data, parallel_blocks,
                (const float *) nullptr, (int64_t) 0, (int64_t) 0, (int32_t *) nullptr, (float *) nullptr);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}
