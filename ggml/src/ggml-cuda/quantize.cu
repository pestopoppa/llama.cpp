#include "quantize.cuh"
#include "unary.cuh"
#include <cstdint>

#if defined(__gfx90a__)
template<int offset>
static __device__ __forceinline__ float quantize_q8_1_shuffle_xor_gfx90a(float x) {
    static_assert(offset == 4 || offset == 8 || offset == 16,
        "unsupported XOR shuffle offset");

    union {
        float f;
        int32_t i;
    } value = {x};

    value.i = __builtin_amdgcn_ds_swizzle(value.i, (offset << 10) | 0x1f);

    return value.f;
}
#endif // defined(__gfx90a__)

// C6-Q4-MMVQ-FIX isum: with q4k_isum, ds.y carries the exact integer sum of the block's quantized values as raw
// int16 bits (|sum| <= 32*127) instead of the half-rounded float sum; read by q8_1_q4k_isum (vecdotq.cuh).
static __device__ __forceinline__ half2 q8_1_make_ds_isum(const float d, const float qsum) {
    return make_half2(__float2half(d), __short_as_half(short(qsum)));
}

// ds_mode: 0 = Q8_0 (d only, skip sum reduction), 1 = float sum (legacy/IQ), 2 = q4k_isum (int16 quantized sum)
template <int ds_mode>
__launch_bounds__(CUDA_QUANTIZE_BLOCK_SIZE, 1)
static __global__ void quantize_q8_1(
        const float * x_ptr, void * vy_ptr,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const uint32_t ne1, const uint3 ne2) {
    ggml_cuda_pdl_lc();
    const float * GGML_CUDA_RESTRICT x  = x_ptr;
    void        * GGML_CUDA_RESTRICT vy = vy_ptr;
    const int64_t i0 = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;

#if !defined(__gfx90a__)
    if (i0 >= ne0) {
        return;
    }
#endif // !defined(__gfx90a__)

    const int64_t i3 = fastdiv(blockIdx.z, ne2);
    const int64_t i2 = blockIdx.z - i3*ne2.z;
    const int64_t i1 = blockIdx.y;

    const int64_t & i00 = i0;
    const int64_t & i01 = i1;
    const int64_t & i02 = i2;
    const int64_t & i03 = i3;

    const int64_t i_cont = ((i3*ne2.z + i2) * ne1 + i1) * ne0 + i0;

    block_q8_1 * y = (block_q8_1 *) vy;

    const int64_t ib  = i_cont / QK8_1; // block index
    const int64_t iqs = i_cont % QK8_1; // quant index

    ggml_cuda_pdl_sync();
    const float xi = (i0 < ne0 && i0 < ne00) ? x[i03*s03 + i02*s02 + i01*s01 + i00] : 0.0f;
    float amax = fabsf(xi);
    float sum = 0.0f;

#if defined(__gfx90a__)
    if constexpr (ds_mode == 1) {
        sum = xi;
        amax = fmaxf(amax, quantize_q8_1_shuffle_xor_gfx90a<16>(amax));
        sum += quantize_q8_1_shuffle_xor_gfx90a<16>(sum);
        amax = fmaxf(amax, quantize_q8_1_shuffle_xor_gfx90a<8>(amax));
        sum += quantize_q8_1_shuffle_xor_gfx90a<8>(sum);
        amax = fmaxf(amax, quantize_q8_1_shuffle_xor_gfx90a<4>(amax));
        sum += quantize_q8_1_shuffle_xor_gfx90a<4>(sum);
        asm volatile(
            "s_nop 1\n\t"
            "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "s_nop 0\n\t"
            "v_add_f32_dpp %1, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "s_nop 0\n\t"
            "v_add_f32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0"
            : "+v"(amax), "+v"(sum));
    } else {
        amax = fmaxf(amax, quantize_q8_1_shuffle_xor_gfx90a<16>(amax));
        amax = fmaxf(amax, quantize_q8_1_shuffle_xor_gfx90a<8>(amax));
        amax = fmaxf(amax, quantize_q8_1_shuffle_xor_gfx90a<4>(amax));
        asm volatile(
            "s_nop 1\n\t"
            "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "s_nop 1\n\t"
            "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0"
            : "+v"(amax));
    }
    __builtin_amdgcn_wave_barrier();
    if constexpr (ds_mode == 2) {
        const float d_q = amax / 127.0f;
        float qs_sum = !(d_q > 0.0f) ? 0.0f : float(int8_t(roundf(xi / d_q)));
        qs_sum += quantize_q8_1_shuffle_xor_gfx90a<16>(qs_sum);
        qs_sum += quantize_q8_1_shuffle_xor_gfx90a<8>(qs_sum);
        qs_sum += quantize_q8_1_shuffle_xor_gfx90a<4>(qs_sum);
        asm volatile(
            "s_nop 1\n\t"
            "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "s_nop 1\n\t"
            "v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0"
            : "+v"(qs_sum));
        __builtin_amdgcn_wave_barrier();
        sum = qs_sum;
    }
    if (i0 >= ne0) {
        return;
    }
#else
    amax = warp_reduce_max<QK8_1>(amax);
    if constexpr (ds_mode == 1) {
        sum = warp_reduce_sum<QK8_1>(xi);
    }
#endif // defined(__gfx90a__)

    const float  d = amax / 127.0f;
    const int8_t q = !(d > 0.0f) ? 0 : roundf(xi / d);

    y[ib].qs[iqs] = q;

#if !defined(__gfx90a__)
    if constexpr (ds_mode == 2) {
        // float sum of int8 values is exact (|sum| <= 4064 < 2^24)
        sum = warp_reduce_sum<QK8_1>(float(q));
    }
#endif // !defined(__gfx90a__)

    if (iqs > 0) {
        return;
    }

    if constexpr (ds_mode == 2) {
        y[ib].ds = q8_1_make_ds_isum(d, sum);
    } else if constexpr (ds_mode == 0) {
        y[ib].ds = make_half2(d, 0.0f);
    } else {
        y[ib].ds = make_half2(d, sum);
    }
}

template <int ds_mode>
__launch_bounds__(CUDA_QUANTIZE_BLOCK_SIZE, 1)
static __global__ void quantize_q8_1_1d(
        const float * x_ptr, void * vy_ptr, const int64_t ne00, const int64_t ne0) {
    ggml_cuda_pdl_lc();
    const float * GGML_CUDA_RESTRICT x  = x_ptr;
    void        * GGML_CUDA_RESTRICT vy = vy_ptr;
    const int64_t i0 = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;

#if !defined(__gfx90a__)
    if (i0 >= ne0) {
        return;
    }
#endif // !defined(__gfx90a__)

    block_q8_1 * y = (block_q8_1 *) vy;

#if defined(__gfx90a__)
    const int64_t ib  = 2*(int64_t) blockIdx.x + threadIdx.x / QK8_1;
    const int64_t iqs = threadIdx.x % QK8_1;
#else
    const int64_t ib  = i0 / QK8_1;
    const int64_t iqs = i0 % QK8_1;
#endif // defined(__gfx90a__)

    ggml_cuda_pdl_sync();
    const float xi = i0 < ne0 && i0 < ne00 ? x[i0] : 0.0f;
    float amax = fabsf(xi);
    float sum = 0.0f;

#if defined(__gfx90a__)
    if constexpr (ds_mode == 1) {
        sum = xi;
        amax = fmaxf(amax, quantize_q8_1_shuffle_xor_gfx90a<16>(amax));
        sum += quantize_q8_1_shuffle_xor_gfx90a<16>(sum);
        amax = fmaxf(amax, quantize_q8_1_shuffle_xor_gfx90a<8>(amax));
        sum += quantize_q8_1_shuffle_xor_gfx90a<8>(sum);
        amax = fmaxf(amax, quantize_q8_1_shuffle_xor_gfx90a<4>(amax));
        sum += quantize_q8_1_shuffle_xor_gfx90a<4>(sum);
        // DPP reads need two wait states after a VGPR write on gfx90a.
        asm volatile(
            "s_nop 1\n\t"
            "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "s_nop 0\n\t"
            "v_add_f32_dpp %1, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "s_nop 0\n\t"
            "v_add_f32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0"
            : "+v"(amax), "+v"(sum));
    } else {
        amax = fmaxf(amax, quantize_q8_1_shuffle_xor_gfx90a<16>(amax));
        amax = fmaxf(amax, quantize_q8_1_shuffle_xor_gfx90a<8>(amax));
        amax = fmaxf(amax, quantize_q8_1_shuffle_xor_gfx90a<4>(amax));
        asm volatile(
            "s_nop 1\n\t"
            "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "s_nop 1\n\t"
            "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0"
            : "+v"(amax));
    }
    __builtin_amdgcn_wave_barrier();
    if constexpr (ds_mode == 2) {
        // Quantized-sum reduction before the out-of-range exit, with the same swizzle/DPP pattern as above
        // (float adds of int8 values are exact). Replaces the float sum, which this layout does not store.
        const float d_q = amax / 127.0f;
        float qs_sum = !(d_q > 0.0f) ? 0.0f : float(int8_t(roundf(xi / d_q)));
        qs_sum += quantize_q8_1_shuffle_xor_gfx90a<16>(qs_sum);
        qs_sum += quantize_q8_1_shuffle_xor_gfx90a<8>(qs_sum);
        qs_sum += quantize_q8_1_shuffle_xor_gfx90a<4>(qs_sum);
        asm volatile(
            "s_nop 1\n\t"
            "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "s_nop 1\n\t"
            "v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0"
            : "+v"(qs_sum));
        __builtin_amdgcn_wave_barrier();
        sum = qs_sum;
    }
    if (i0 >= ne0) {
        return;
    }
#else
    amax = warp_reduce_max<QK8_1>(amax);
    if constexpr (ds_mode == 1) {
        sum = warp_reduce_sum<QK8_1>(xi);
    }
#endif // defined(__gfx90a__)

    const float  d = amax / 127.0f;
    const int8_t q = !(d > 0.0f) ? 0 : roundf(xi / d);

    y[ib].qs[iqs] = q;

#if !defined(__gfx90a__)
    if constexpr (ds_mode == 2) {
        sum = warp_reduce_sum<QK8_1>(float(q)); // exact: int8 values, |sum| <= 4064
    }
#endif // !defined(__gfx90a__)

    if (iqs > 0) {
        return;
    }

    if constexpr (ds_mode == 2) {
        y[ib].ds = q8_1_make_ds_isum(d, sum);
    } else if constexpr (ds_mode == 0) {
        y[ib].ds = make_half2(d, 0.0f);
    } else {
        y[ib].ds = make_half2(d, sum);
    }
}

// C26-QUANT-Q81-VEC4 (C24-A3B-QUANT-Q81-MULTIROW): 4 floats/thread (float4 load, char4 32-bit store, 8 lanes/block),
// 8-lane reduction via 3 pure 1-cycle DPP ops (quad_perm:[1,0,3,2], quad_perm:[2,3,0,1], row_half_mirror) — ZERO ds_swizzle!
template <int ds_mode, bool is_1d>
__launch_bounds__(64, 4)
static __global__ void quantize_q8_1_vec4(
        const float * x_ptr, void * vy_ptr,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const uint32_t ne1, const uint3 ne2) {
#if defined(__gfx90a__)
    const float * GGML_CUDA_RESTRICT x  = x_ptr;
    block_q8_1  * GGML_CUDA_RESTRICT y  = (block_q8_1 *) vy_ptr;

    const int64_t i0_4 = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    const int64_t i0   = i0_4 * 4;

    int64_t i1 = 0, i2 = 0, i3 = 0;
    if constexpr (!is_1d) {
        i3 = fastdiv(blockIdx.z, ne2);
        i2 = blockIdx.z - i3 * ne2.z;
        i1 = blockIdx.y;
    }

    const int64_t row_off  = is_1d ? 0 : (i3 * s03 + i2 * s02 + i1 * s01);
    const int64_t i_cont_4 = is_1d ? i0_4 : (((i3 * ne2.z + i2) * ne1 + i1) * (ne0 >> 2) + i0_4);
    const int64_t ib       = i_cont_4 >> 3;   // 8 float4s = 32 floats = 1 block_q8_1
    const int     iq4      = (int) (i_cont_4 & 7);

    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (i0 < ne0 && i0 < ne00) {
        v = *(const float4 *) (x + row_off + i0);
    }

    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    float sum  = 0.0f;

    if constexpr (ds_mode == 1) {
        sum = (v.x + v.y) + (v.z + v.w);
        asm volatile(
            "s_nop 2\n\t"
            "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "v_add_f32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "s_nop 1\n\t"
            "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "v_add_f32_dpp %1, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "s_nop 1\n\t"
            "v_max_f32_dpp %0, %0, %0 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "v_add_f32_dpp %1, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:0"
            : "+v"(amax), "+v"(sum));
    } else {
        asm volatile(
            "s_nop 2\n\t"
            "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "s_nop 2\n\t"
            "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "s_nop 2\n\t"
            "v_max_f32_dpp %0, %0, %0 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:0"
            : "+v"(amax));
    }

    const float d  = amax / 127.0f;
    const bool  nz = d > 0.0f;
    char4 q4;
    q4.x = nz ? (int8_t) roundf(v.x / d) : 0;
    q4.y = nz ? (int8_t) roundf(v.y / d) : 0;
    q4.z = nz ? (int8_t) roundf(v.z / d) : 0;
    q4.w = nz ? (int8_t) roundf(v.w / d) : 0;

    if constexpr (ds_mode == 2) {
        float qs_sum = (float) ((int) q4.x + (int) q4.y + (int) q4.z + (int) q4.w);
        asm volatile(
            "s_nop 2\n\t"
            "v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "s_nop 2\n\t"
            "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "s_nop 2\n\t"
            "v_add_f32_dpp %0, %0, %0 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:0"
            : "+v"(qs_sum));
        sum = qs_sum;
    }

    if (i0 >= ne0) {
        return;
    }

    ((char4 *) y[ib].qs)[iq4] = q4;

    if (iq4 > 0) {
        return;
    }

    if constexpr (ds_mode == 2) {
        y[ib].ds = q8_1_make_ds_isum(d, sum);
    } else if constexpr (ds_mode == 0) {
        y[ib].ds = make_half2(d, 0.0f);
    } else {
        y[ib].ds = make_half2(d, sum);
    }
#else
    GGML_UNUSED(x_ptr); GGML_UNUSED(vy_ptr); GGML_UNUSED(ne00); GGML_UNUSED(s01); GGML_UNUSED(s02);
    GGML_UNUSED(s03); GGML_UNUSED(ne0); GGML_UNUSED(ne1); GGML_UNUSED(ne2);
    NO_DEVICE_CODE;
#endif // defined(__gfx90a__)
}

__device__ __forceinline__ uint8_t compute_e8m0_scale(float amax) {
    if (!(amax > 0.0f)) {
        return 0;
    }

    // FP4 E2M1: max exponent (unbiased) is 2.
    constexpr int FP4_E2M1_EMAX = 2;

    const float e = log2f(amax);

    // "even" -> round-to-nearest integer, ties-to-even
    const int e_int = __float2int_rn(e);

    const int shared_exp = e_int - FP4_E2M1_EMAX;

    int biased = shared_exp + 127;

    biased = max(biased, 0);
    biased = min(biased, 254);

    return static_cast<uint8_t>(biased);
}


// scatter: grid over tokens, quantize once, write to all the token's compact rows
template <bool scatter>
static __global__ void quantize_mmq_nvfp4(
        const float * __restrict__ x, const int32_t * __restrict__ ids, void * __restrict__ vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int n_expert_used) {
#if defined(BLACKWELL_MMA_AVAILABLE)

    const int64_t i0_base = ((int64_t) blockDim.x * blockIdx.y + threadIdx.x) * QK_NVFP4_SUB;
    if (i0_base >= ne0) {
        return;
    }

    const int64_t k_block = i0_base / QK_FP4_MMQ;
    const int64_t blocks_per_col = (ne0 + QK_FP4_MMQ - 1) / QK_FP4_MMQ;
    if (k_block >= blocks_per_col) {
        return;
    }
    const int sub = (i0_base % QK_FP4_MMQ) / QK_NVFP4_SUB;

    int64_t base_idx;
    if constexpr (scatter) {
        base_idx = (int64_t) blockIdx.x * s02; // one physical row per token
    } else {
        const int64_t i2  = blockIdx.z % ne2;
        const int64_t i3  = blockIdx.z / ne2;
        const int64_t i01 = ids ? ids[blockIdx.x] : blockIdx.x;
        base_idx = i3 * s03 + i2 * s02 + i01 * s01;
    }

    float vals_raw[QK_NVFP4_SUB];
    float amax_raw = 0.0f;
#pragma unroll
    for (int k = 0; k < QK_NVFP4_SUB; k++) {
        const int64_t i00 = i0_base + k;
        if (i00 < ne00) {
            const float v = x[base_idx + i00];
            vals_raw[k] = v;
            amax_raw = fmaxf(amax_raw, fabsf(v));
        } else {
            vals_raw[k] = 0.0f;
        }
    }

    static constexpr int test_offsets[5] = { 0, -1, 1, -2, 2};
    const int first_fp8_code = (int) ggml_cuda_fp32_to_ue4m3(amax_raw / 6.0f);

    float best_err = FLT_MAX;
    uint8_t fp8_code = 0;
    float subblock_scale = 0.0f;

#pragma unroll // Check +/- 2 to find best code to reduce NVFP4 activation loss. Negligible overhead on Blackwell.
    for (int i = 0; i < 5; i++) {
        const int test_code = first_fp8_code + test_offsets[i];
        if (test_code < 0 || test_code > 0x7e) {
            continue;
        }
        const uint8_t code = (uint8_t) test_code;
        const float test_scale = ggml_cuda_ue4m3_to_fp32(code);
        const float test_inv_scale = test_scale > 0.0f ? 0.5f / test_scale : 0.0f;
        float cur_err = 0.0f;
#pragma unroll
        for (int k = 0; k < QK_NVFP4_SUB; ++k) {
            const float v = vals_raw[k];
            const uint8_t q = ggml_cuda_float_to_fp4_e2m1(v, test_inv_scale);
            const float err_diff = fabsf(v) - fabsf(kvalues_mxfp4[q & 0x7]) * test_scale;
            cur_err = fmaf(err_diff, err_diff, cur_err);
        }

        if (cur_err < best_err) {
            best_err = cur_err;
            fp8_code = test_code;
            subblock_scale = test_scale;
        }
    }

    const float inv_scale = subblock_scale > 0.0f ? 0.5f / subblock_scale : 0.0f;
    uint32_t q0 = 0;
    uint32_t q1 = 0;
#pragma unroll // this is faster than the previous __nv_fp4x4_e2m1
    for (int k = 0; k < QK_NVFP4_SUB / 4; ++k) {
        q0 |= (uint32_t) ggml_cuda_float_to_fp4_e2m1(vals_raw[k +  0], inv_scale) << (8 * k);
        q0 |= (uint32_t) ggml_cuda_float_to_fp4_e2m1(vals_raw[k +  8], inv_scale) << (8 * k + 4);
        q1 |= (uint32_t) ggml_cuda_float_to_fp4_e2m1(vals_raw[k +  4], inv_scale) << (8 * k);
        q1 |= (uint32_t) ggml_cuda_float_to_fp4_e2m1(vals_raw[k + 12], inv_scale) << (8 * k + 4);
    }

    block_fp4_mmq * y = (block_fp4_mmq *) vy;
    if constexpr (scatter) {
#pragma unroll
        for (int slot = 0; slot < n_expert_used; ++slot) {
            const int64_t i = ids[(int64_t) blockIdx.x * n_expert_used + slot];
            block_fp4_mmq * yb = y + (k_block * ne1 + i);
            uint32_t * yqs = reinterpret_cast<uint32_t *>(yb->qs);
            yqs[2 * sub + 0] = q0;
            yqs[2 * sub + 1] = q1;
            reinterpret_cast<uint8_t *>(yb->d4)[sub] = fp8_code;
        }
    } else {
        block_fp4_mmq * yb = y + (blockIdx.z * ((int64_t) blocks_per_col * ne1) + k_block * ne1 + blockIdx.x);
        uint32_t * yqs = reinterpret_cast<uint32_t *>(yb->qs);
        yqs[2 * sub + 0] = q0;
        yqs[2 * sub + 1] = q1;
        reinterpret_cast<uint8_t *>(yb->d4)[sub] = fp8_code;
    }
    GGML_UNUSED(n_expert_used);
#else
    GGML_UNUSED(n_expert_used);
    NO_DEVICE_CODE; // This is for Blackwell NVFP4 activations only.
#endif // defined(BLACKWELL_MMA_AVAILABLE)

}

// quantize values in the format mxfp4 is stored which is interleaved nibbles
// i.e. a block a0-a31 is represented as a0a16,a1a17 ...a15a31
// scatter: grid over tokens, quantize once, write to all the token's compact rows
template <bool scatter>
static __global__ void quantize_mmq_mxfp4(const float * __restrict__ x,
                                          const int32_t * __restrict__ ids,
                                          void * __restrict__ vy,
                                          const int64_t ne00,
                                          const int64_t s01,
                                          const int64_t s02,
                                          const int64_t s03,
                                          const int64_t ne0,
                                          const int     ne1,
                                          const int     ne2,
                                          const int     n_expert_used) {
    constexpr int vals_per_scale = 32;
    constexpr int vals_per_warp  = 2 * vals_per_scale;  // Each warp processes 2 blocks of 32 = 64 values

    const int warp_id = threadIdx.y;
    const int lane_id_32 = threadIdx.x;

    const int nwarps = blockDim.y;

    const int64_t warp_start_offset = (blockIdx.y * nwarps + warp_id) * vals_per_warp;

    if (warp_start_offset >= ne0) {
        return;
    }

    const int64_t block_fp4_mmq_size = QK_FP4_MMQ;
    const int64_t k_block            = warp_start_offset / block_fp4_mmq_size;
    const int64_t quad_idx_in_block  = (warp_start_offset % block_fp4_mmq_size) / vals_per_warp;

    const int group_id = lane_id_32 / 4;
    const int lane_in_group = lane_id_32 % 4;
    const int base = group_id * 2;

    ggml_cuda_pdl_sync();
    int64_t base_pos;
    if constexpr (scatter) {
        base_pos = (int64_t) blockIdx.x * s02; // one physical row per token
    } else {
        const int64_t i2  = blockIdx.z % ne2;
        const int64_t i3  = blockIdx.z / ne2;
        const int64_t i01 = ids ? ids[blockIdx.x] : blockIdx.x;
        base_pos = i3 * s03 + i2 * s02 + i01 * s01;
    }

    uint8_t scales[2];
    char2   packed[2];

#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const int64_t i0 = warp_start_offset + b * vals_per_scale + lane_id_32;
        const float xi = (i0 < ne00) ? x[base_pos + i0] : 0.0f;

        float amax = fabsf(xi);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, mask, WARP_SIZE));
        }

        const uint8_t e = compute_e8m0_scale(amax);
        scales[b] = e;
        const float inv_s = (amax == 0.0f) ? 0.0f : __frcp_rn(ggml_cuda_e8m0_to_fp32(e));

#if CUDART_VERSION >= 12080
        const float scaled_val = xi * inv_s;

        const float val0 = __shfl_sync(0xFFFFFFFF, scaled_val, base, WARP_SIZE);
        const float val1 = __shfl_sync(0xFFFFFFFF, scaled_val, base + 16, WARP_SIZE);
        const float val2 = __shfl_sync(0xFFFFFFFF, scaled_val, base + 1, WARP_SIZE);
        const float val3 = __shfl_sync(0xFFFFFFFF, scaled_val, base + 17, WARP_SIZE);

        __nv_fp4x4_e2m1 fp4_packed(make_float4(val0, val1, val2, val3));
        packed[b] = *(char2 *) &fp4_packed;
#else
        // Fallback: manual FP4 conversion using LUT
        const uint8_t q_val = ggml_cuda_float_to_fp4_e2m1(xi, inv_s);

        const uint8_t q_lo_0 = __shfl_sync(0xFFFFFFFF, q_val, base,      WARP_SIZE);
        const uint8_t q_lo_1 = __shfl_sync(0xFFFFFFFF, q_val, base + 1,  WARP_SIZE);
        const uint8_t q_hi_0 = __shfl_sync(0xFFFFFFFF, q_val, base + 16, WARP_SIZE);
        const uint8_t q_hi_1 = __shfl_sync(0xFFFFFFFF, q_val, base + 17, WARP_SIZE);

        char2 q;
        q.x = (q_hi_0 << 4) | q_lo_0;
        q.y = (q_hi_1 << 4) | q_lo_1;
        packed[b] = q;
#endif // CUDART_VERSION >= 12080
    }

    block_fp4_mmq * y = (block_fp4_mmq *) vy;
    if constexpr (scatter) {
#pragma unroll
        for (int slot = 0; slot < n_expert_used; ++slot) {
            const int64_t i = ids[(int64_t) blockIdx.x * n_expert_used + slot];
            block_fp4_mmq * yb = y + (k_block * ne1 + i);
            char2 * yqs2 = (char2 *) yb->qs;
            if (lane_in_group == 0) {
                yqs2[quad_idx_in_block * 16 + 0 * 8 + group_id] = packed[0];
                yqs2[quad_idx_in_block * 16 + 1 * 8 + group_id] = packed[1];
            }
            if (lane_id_32 == 0) {
                yb->d4[quad_idx_in_block] = (scales[1] << 8) | scales[0];
            }
        }
    } else {
        const int64_t ib0 = blockIdx.z * ((int64_t) ne1 * (ne0 / block_fp4_mmq_size));
        block_fp4_mmq * yb = y + (ib0 + k_block * ne1 + blockIdx.x);
        char2 * yqs2 = (char2 *) yb->qs;
        if (lane_in_group == 0) {
            yqs2[quad_idx_in_block * 16 + 0 * 8 + group_id] = packed[0];
            yqs2[quad_idx_in_block * 16 + 1 * 8 + group_id] = packed[1];
        }
        if (lane_id_32 == 0) {
            yb->d4[quad_idx_in_block] = (scales[1] << 8) | scales[0];
        }
    }
    GGML_UNUSED(n_expert_used);
}

// PR #30489: GLU of the MMQ activation fused into its Q8_1 quantization
template <ggml_glu_op op>
static __device__ __forceinline__ float quantize_glu_apply(const float gate, const float up, const float alpha, const float limit) {
    if constexpr (op == GGML_GLU_OP_SWIGLU) {
        return ggml_cuda_op_silu_single(gate) * up;
    } else if constexpr (op == GGML_GLU_OP_GEGLU) {
        return ggml_cuda_op_gelu_single(gate) * up;
    } else {
        static_assert(op == GGML_GLU_OP_SWIGLU_OAI, "unsupported glu op for fused Q8_1 quantization");
        return ggml_cuda_op_swiglu_oai_single(gate, up, alpha, limit);
    }
}

// scatter: grid over tokens, quantize once, write to all the token's compact rows
template <mmq_q8_1_ds_layout ds_layout, bool scatter, ggml_glu_op op = GGML_GLU_OP_COUNT>
static __global__ void quantize_mmq_q8_1(
        const float * __restrict__ x, const int32_t * __restrict__ ids, void * __restrict__ vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int ne1, const int ne2, const int n_expert_used,
        const float * __restrict__ up = nullptr, const int64_t us01 = 0, const int64_t us02 = 0, const int64_t us03 = 0,
        const float alpha = 0.0f, const float limit = 0.0f) {

    static_assert(!scatter || op == GGML_GLU_OP_COUNT, "GLU fusion is only supported on the plain quantization path");

    constexpr int vals_per_scale = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 64 : 32;
    constexpr int vals_per_sum   = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 16 : 32;

    const int64_t i0 = ((int64_t)blockDim.x*blockIdx.y + threadIdx.x)*4;

    if (i0 >= ne0) {
        return;
    }

    const int64_t i00 = i0;
    ggml_cuda_pdl_sync();

    int64_t base_idx;
    int64_t up_idx = 0;
    if constexpr (scatter) {
        base_idx = (int64_t) blockIdx.x * s02; // one physical row per token
    } else {
        const int64_t i2  = blockIdx.z % ne2;
        const int64_t i3  = blockIdx.z / ne2;
        const int64_t i01 = ids ? ids[blockIdx.x] : blockIdx.x;
        base_idx = i3*s03 + i2*s02 + i01*s01;
        up_idx   = i3*us03 + i2*us02 + i01*us01;
    }

    const float4 * x4 = (const float4 *) x;
    block_q8_1_mmq * y = (block_q8_1_mmq *) vy;

    const int64_t k_block = i0 / QK8_1_MMQ; // column block in the channel
    const int64_t iqs     = i0 % QK8_1_MMQ; // quant index in block

    // Load 4 floats per thread and calculate max. abs. value between them:
    float4 xi = i0 < ne00 ? x4[(base_idx + i00)/4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (op != GGML_GLU_OP_COUNT) {
        if (i0 < ne00) {
            const float4 u = ((const float4 *) up)[(up_idx + i00)/4];
            xi.x = quantize_glu_apply<op>(xi.x, u.x, alpha, limit);
            xi.y = quantize_glu_apply<op>(xi.y, u.y, alpha, limit);
            xi.z = quantize_glu_apply<op>(xi.z, u.z, alpha, limit);
            xi.w = quantize_glu_apply<op>(xi.w, u.w, alpha, limit);
        }
    } else {
        GGML_UNUSED(up);
        GGML_UNUSED(us01);
        GGML_UNUSED(us02);
        GGML_UNUSED(us03);
        GGML_UNUSED(alpha);
        GGML_UNUSED(limit);
    }
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));

    // Exchange max. abs. value between vals_per_scale/4 threads.
#pragma unroll
    for (int offset = vals_per_scale/8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
    }

    float sum = 0.0f;
    if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
        sum = xi.x + xi.y + xi.z + xi.w;

        // Calculate sums across vals_per_sum/4 threads.
#pragma unroll
        for (int offset = vals_per_sum/8; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xFFFFFFFF, sum, offset, WARP_SIZE);
        }
    }

    const float d_inv_raw = amax > 0.0f ? 127.0f / amax : 0.0f;
    const float d_inv     = isfinite(d_inv_raw) ? d_inv_raw : 0.0f;
    char4 q;
    q.x = roundf(xi.x*d_inv);
    q.y = roundf(xi.y*d_inv);
    q.z = roundf(xi.z*d_inv);
    q.w = roundf(xi.w*d_inv);
    const float d = d_inv > 0.0f ? 1.0f / d_inv : 0.0f;

    // AKX-ALL-31 v2: DS4 ds.y carries the exact integer sum of the block's 32 quantized values as raw int16 bits
    // (|sum| <= 32*127, the C6-Q4-MMVQ-FIX isum encoding) instead of the f16 float sum, which overflows to +-inf
    // at near-f16-max activations. Computed once per block here, so MMQ consumers read d*isum from the half2 they
    // already load and never rescan the y tile.
    int qsum = 0;
    if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
        qsum = int(q.x) + int(q.y) + int(q.z) + int(q.w);
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            qsum += __shfl_xor_sync(0xFFFFFFFF, qsum, offset, WARP_SIZE);
        }
    }

    // write the block once (normal) or to each of the token's compact rows (scatter)
    const int nwrite = scatter ? n_expert_used : 1;
#pragma unroll
    for (int slot = 0; slot < nwrite; ++slot) {
        int64_t ib;
        if constexpr (scatter) {
            const int64_t i = ids[(int64_t) blockIdx.x * n_expert_used + slot];
            ib = k_block*ne1 + i;
        } else {
            const int64_t ib0 = blockIdx.z*((int64_t)gridDim.x*gridDim.y*blockDim.x/QK8_1); // first block of channel
            ib = ib0 + k_block*ne1 + blockIdx.x;
        }

        // Write back 4 int8 values as a single 32 bit value for better memory bandwidth:
        char4 * yqs4 = (char4 *) y[ib].qs;
        yqs4[iqs/4] = q;

        if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
            if (iqs % 16 == 0 && iqs < 96) {
                y[ib].d2s6[2 + iqs/16] = sum;
                if (iqs % 64 == 0) {
                    y[ib].d2s6[iqs/64] = d;
                }
            }
        } else if (iqs % 32 == 0) {
            if (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
                y[ib].ds4[iqs/32] = make_half2(__float2half(d), __short_as_half(short(qsum)));
            } else {
                y[ib].d4[iqs/32]  = d;
            }
        }
    }
    GGML_UNUSED(n_expert_used);
}

void quantize_row_q8_1_cuda(
        const float * x, const int32_t * ids, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(!ids);
    GGML_ASSERT(ne0 % QK8_1 == 0);

    const bool is_1d = ne1 == 1 && ne2 == 1 && ne3 == 1;
    const bool is_cdna2 = ggml_cuda_info().devices[ggml_cuda_get_device()].cc == GGML_CUDA_CC_CDNA2;
    // ds_mode: 0 = d only (skip sum reduction), 2 = Q4_K (exact int16 qsum, C6-Q4-MMVQ-FIX), 1 = float sum
    // Q8_0, Q4_0, Q5_K, Q6_K, MXFP4, IQ4_NL, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS
    // only read __low2float(bq8_1->ds) (never ds.y / sum) in MMVQ.
    const int ds_mode = (type_src0 == GGML_TYPE_Q8_0 || type_src0 == GGML_TYPE_Q4_0 ||
                         type_src0 == GGML_TYPE_Q5_K || type_src0 == GGML_TYPE_Q6_K ||
                         type_src0 == GGML_TYPE_MXFP4 || type_src0 == GGML_TYPE_IQ4_NL ||
                         type_src0 == GGML_TYPE_IQ4_XS || type_src0 == GGML_TYPE_IQ3_S ||
                         type_src0 == GGML_TYPE_IQ3_XXS || type_src0 == GGML_TYPE_IQ2_S ||
                         type_src0 == GGML_TYPE_IQ2_XS || type_src0 == GGML_TYPE_IQ2_XXS) ? 0
                      : (type_src0 == GGML_TYPE_Q4_K ? 2 : 1);

    static const bool use_vec4_env = [] {
        const char * e = getenv("GGML_HIP_QUANT_Q81_VEC4");
        return e == nullptr || atoi(e) != 0;
    }();
    const int64_t vec4_blocks_x = (ne0 + 255) / 256;
    const int64_t vec4_total_blocks = vec4_blocks_x * ne1 * ne2 * ne3;
    if (is_cdna2 && use_vec4_env && !is_1d && vec4_total_blocks >= 104 &&
        (ne00 & 3) == 0 && (((uintptr_t) x) & 15) == 0 && (((uintptr_t) vy) & 3) == 0 &&
        (s01 & 3) == 0 && (s02 & 3) == 0 && (s03 & 3) == 0) {
        const dim3 num_blocks(vec4_blocks_x, ne1, ne2 * ne3);
        const dim3 block_size(64, 1, 1);
        const uint3 ne2_fastdiv = init_fastdiv_values(ne2);
        if (ds_mode == 0) {
            quantize_q8_1_vec4<0, false><<<num_blocks, block_size, 0, stream>>>(x, vy, ne00, s01, s02, s03, ne0, ne1, ne2_fastdiv);
        } else if (ds_mode == 2) {
            quantize_q8_1_vec4<2, false><<<num_blocks, block_size, 0, stream>>>(x, vy, ne00, s01, s02, s03, ne0, ne1, ne2_fastdiv);
        } else {
            quantize_q8_1_vec4<1, false><<<num_blocks, block_size, 0, stream>>>(x, vy, ne00, s01, s02, s03, ne0, ne1, ne2_fastdiv);
        }
        return;
    }

    const int block_size_x = is_cdna2 ? 64 : CUDA_QUANTIZE_BLOCK_SIZE;
    const int64_t block_num_x = (ne0 + block_size_x - 1) / block_size_x;
    const dim3 num_blocks(block_num_x, ne1, ne2*ne3);
    const dim3 block_size(block_size_x, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, block_size, 0, stream);
    if (is_1d) {
        if (ds_mode == 0) {
            ggml_cuda_kernel_launch(quantize_q8_1_1d<0>, launch_params, x, vy, ne00, ne0);
        } else if (ds_mode == 2) {
            ggml_cuda_kernel_launch(quantize_q8_1_1d<2>, launch_params, x, vy, ne00, ne0);
        } else {
            ggml_cuda_kernel_launch(quantize_q8_1_1d<1>, launch_params, x, vy, ne00, ne0);
        }
    } else {
        const uint3 ne2_fastdiv = init_fastdiv_values(ne2);
        if (ds_mode == 0) {
            ggml_cuda_kernel_launch(quantize_q8_1<0>, launch_params, x, vy, ne00, s01, s02, s03, ne0, ne1, ne2_fastdiv);
        } else if (ds_mode == 2) {
            ggml_cuda_kernel_launch(quantize_q8_1<2>, launch_params, x, vy, ne00, s01, s02, s03, ne0, ne1, ne2_fastdiv);
        } else {
            ggml_cuda_kernel_launch(quantize_q8_1<1>, launch_params, x, vy, ne00, s01, s02, s03, ne0, ne1, ne2_fastdiv);
        }
    }
}

template <ggml_glu_op op = GGML_GLU_OP_COUNT>
static void quantize_mmq_q8_1_cuda_impl(
        const float * x, const int32_t * ids, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream,
        const float * up = nullptr, const int64_t us01 = 0, const int64_t us02 = 0, const int64_t us03 = 0,
        const float alpha = 0.0f, const float limit = 0.0f) {
    GGML_ASSERT(ne00 % 4 == 0);
    GGML_ASSERT(ne0 % QK8_1_MMQ == 0);

    // ne1 tends to assume the highest values, therefore use it as the "x" dimension of the CUDA grid:
    const int64_t block_num_y = (ne0 + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(ne1, block_num_y, ne2*ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    switch (mmq_get_q8_1_ds_layout(type_src0)) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D4, false, op>
                <<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2, /*n_expert_used=*/0, up, us01, us02, us03, alpha, limit);
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_DS4, false, op>
                <<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2, /*n_expert_used=*/0, up, us01, us02, us03, alpha, limit);
            break;
        case MMQ_Q8_1_DS_LAYOUT_D2S6:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D2S6, false, op>
                <<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2, /*n_expert_used=*/0, up, us01, us02, us03, alpha, limit);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

void quantize_mmq_q8_1_cuda(
        const float * x, const int32_t * ids, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    quantize_mmq_q8_1_cuda_impl<>(x, ids, vy, type_src0, ne00, s01, s02, s03, ne0, ne1, ne2, ne3, stream);
}

void quantize_glu_mmq_q8_1_cuda(
        const ggml_tensor * glu, const int32_t * ids, void * vy, ggml_type type_src0, int64_t ne0,
        int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream) {
    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up   = glu->src[1] != nullptr ? glu->src[1] : gate;

    const float * gate_d = (const float *) gate->data;
    const float * up_d   = (const float *) up->data;
    if (glu->src[1] == nullptr) {
        const bool swapped = ggml_get_op_params_i32(glu, 1);
        gate_d += swapped ? glu->ne[0] : 0;
        up_d   += swapped ? 0 : glu->ne[0];
    }

    const int64_t gs01 = gate->nb[1] / sizeof(float);
    const int64_t gs02 = gate->nb[2] / sizeof(float);
    const int64_t gs03 = gate->nb[3] / sizeof(float);
    const int64_t us01 = up->nb[1] / sizeof(float);
    const int64_t us02 = up->nb[2] / sizeof(float);
    const int64_t us03 = up->nb[3] / sizeof(float);

    const float alpha = ggml_get_op_params_f32(glu, 2);
    const float limit = ggml_get_op_params_f32(glu, 3);
    switch (ggml_get_glu_op(glu)) {
        case GGML_GLU_OP_SWIGLU:
            quantize_mmq_q8_1_cuda_impl<GGML_GLU_OP_SWIGLU>(gate_d, ids, vy, type_src0,
                glu->ne[0], gs01, gs02, gs03, ne0, ne1, ne2, ne3, stream, up_d, us01, us02, us03);
            break;
        case GGML_GLU_OP_GEGLU:
            quantize_mmq_q8_1_cuda_impl<GGML_GLU_OP_GEGLU>(gate_d, ids, vy, type_src0,
                glu->ne[0], gs01, gs02, gs03, ne0, ne1, ne2, ne3, stream, up_d, us01, us02, us03);
            break;
        case GGML_GLU_OP_SWIGLU_OAI:
            quantize_mmq_q8_1_cuda_impl<GGML_GLU_OP_SWIGLU_OAI>(gate_d, ids, vy, type_src0,
                glu->ne[0], gs01, gs02, gs03, ne0, ne1, ne2, ne3, stream, up_d, us01, us02, us03, alpha, limit);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

// scatter=true reuses the quant kernel: grid over tokens, ids = inverse map (token slot -> compact row)
void quantize_scatter_mmq_q8_1_cuda(
        const float * x, const int32_t * ids_src1_inv, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t stride_token, const int64_t ne0,
        const int64_t n_tokens, const int64_t nrows_dst, const int n_expert_used, cudaStream_t stream) {
    GGML_ASSERT(ne00 % 4 == 0);
    GGML_ASSERT(ne0 % QK8_1_MMQ == 0);

    const int64_t block_num_y = (ne0 + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(n_tokens, block_num_y, 1);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    switch (mmq_get_q8_1_ds_layout(type_src0)) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D4, true><<<num_blocks, block_size, 0, stream>>>(
                x, ids_src1_inv, vy, ne00, /*s01=*/0, /*s02=*/stride_token, /*s03=*/0, ne0, /*ne1=*/(int) nrows_dst, /*ne2=*/1, n_expert_used);
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_DS4, true><<<num_blocks, block_size, 0, stream>>>(
                x, ids_src1_inv, vy, ne00, /*s01=*/0, /*s02=*/stride_token, /*s03=*/0, ne0, /*ne1=*/(int) nrows_dst, /*ne2=*/1, n_expert_used);
            break;
        case MMQ_Q8_1_DS_LAYOUT_D2S6:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D2S6, true><<<num_blocks, block_size, 0, stream>>>(
                x, ids_src1_inv, vy, ne00, /*s01=*/0, /*s02=*/stride_token, /*s03=*/0, ne0, /*ne1=*/(int) nrows_dst, /*ne2=*/1, n_expert_used);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

// scatter=true reuses the quant kernels: grid over tokens, ids = inverse map (token slot -> compact row)
void quantize_scatter_mmq_fp4_cuda(
        const float * x, const int32_t * ids_src1_inv, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t stride_token, const int64_t ne0,
        const int64_t n_tokens, const int64_t nrows_dst, const int n_expert_used, cudaStream_t stream) {
    GGML_ASSERT(ne0 > 0);
    if (type_src0 == GGML_TYPE_NVFP4) {
        GGML_ASSERT(ne00 % QK_NVFP4 == 0);
        constexpr int nvfp4_block_size = 128;
        const int64_t block_num_y = (ne0 + QK_NVFP4_SUB * nvfp4_block_size - 1) / (QK_NVFP4_SUB * nvfp4_block_size);
        const dim3 block_size(nvfp4_block_size, 1, 1);
        const dim3 num_blocks(n_tokens, block_num_y, 1);
        quantize_mmq_nvfp4<true><<<num_blocks, block_size, 0, stream>>>(
            x, ids_src1_inv, vy, ne00, /*s01=*/0, /*s02=*/stride_token, /*s03=*/0, ne0, /*ne1=*/nrows_dst, /*ne2=*/1, n_expert_used);
    } else {
        GGML_ASSERT(type_src0 == GGML_TYPE_MXFP4);
        constexpr int nwarps = 8;
        constexpr int vals_per_block = nwarps * 2 * QK_MXFP4;
        const int64_t block_num_y = (ne0 + vals_per_block - 1) / vals_per_block;
        const dim3 block_size(WARP_SIZE, nwarps, 1);
        const dim3 num_blocks(n_tokens, block_num_y, 1);
        quantize_mmq_mxfp4<true><<<num_blocks, block_size, 0, stream>>>(
            x, ids_src1_inv, vy, ne00, /*s01=*/0, /*s02=*/stride_token, /*s03=*/0, ne0, /*ne1=*/(int) nrows_dst, /*ne2=*/1, n_expert_used);
    }
}

void quantize_mmq_fp4_cuda(
        const float * x, const int32_t * ids, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(type_src0 == GGML_TYPE_MXFP4 || type_src0 == GGML_TYPE_NVFP4);
    GGML_ASSERT(ne0 > 0);

    if (type_src0 == GGML_TYPE_NVFP4) {
        GGML_ASSERT(ne00 % QK_NVFP4 == 0);
        constexpr int nvfp4_block_size = 128;
        const int64_t block_num_y = (ne0 + QK_NVFP4_SUB * nvfp4_block_size - 1) / (QK_NVFP4_SUB * nvfp4_block_size);
        const dim3 block_size(nvfp4_block_size, 1, 1);
        const dim3 num_blocks(ne1, block_num_y, ne2 * ne3);
        quantize_mmq_nvfp4<false><<<num_blocks, block_size, 0, stream>>>(
            x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2, /*n_expert_used=*/0);
    } else {
        GGML_ASSERT(ne0 % (2 * QK_MXFP4) == 0);

        constexpr int nwarps = 8;
        constexpr int vals_per_warp  = 2 * QK_MXFP4;
        constexpr int vals_per_block = nwarps * vals_per_warp;

        const int64_t block_num_y = (ne0 + vals_per_block - 1) / vals_per_block;
        const dim3    num_blocks(ne1, block_num_y, ne2 * ne3);
        const dim3    block_size(WARP_SIZE, nwarps, 1);

        quantize_mmq_mxfp4<false><<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2, /*n_expert_used=*/0);
    }
}
