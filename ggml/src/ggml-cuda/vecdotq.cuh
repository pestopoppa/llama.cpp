#pragma once

#include "common.cuh"

#include <cstdint>

static __device__ __forceinline__ int get_int_b1(const void * x, const int & i32) {
    const uint8_t * x8 = (const uint8_t *) x;

    int x32  = x8[4*i32 + 0] <<  0;
    x32     |= x8[4*i32 + 1] <<  8;
    x32     |= x8[4*i32 + 2] << 16;
    x32     |= x8[4*i32 + 3] << 24;

    return x32;
}

static __device__ __forceinline__ int get_int_b2(const void * x, const int & i32) {
    const uint16_t * x16 = (const uint16_t *) x; // assume at least 2 byte alignment

    int x32  = x16[2*i32 + 0] <<  0;
    x32     |= x16[2*i32 + 1] << 16;

    return x32;
}

static __device__ __forceinline__ int get_int_b4(const void * x, const int & i32) {
    return ((const int *) x)[i32]; // assume at least 4 byte alignment
}

// q4 contains 8 indices with 4 bit each.
// This function selects those bytes from table that are at those indices and returns them as int2.
// The first int contains the bytes with even indices in q4, the second int contains the bytes with odd indices in q4.
static __device__ __forceinline__ int2 get_int_from_table_16(const int & q4, const int8_t * table) {
#if defined(GGML_USE_HIP)
    // Load the 16-byte table into four 32-bit unsigned integers.
    const uint32_t *values = (const uint32_t *)table;

    const uint32_t q_even = q4;
    const uint32_t q_odd  = (q4 >> 4);

    // Perform lookups in the lower half of the table (indices 0-7).
    uint32_t v_even_low = __builtin_amdgcn_perm(values[1], values[0], q_even & 0x07070707);
    uint32_t v_odd_low = __builtin_amdgcn_perm(values[1], values[0], q_odd & 0x07070707);

    // Perform lookups in the upper half of the table (indices 8-15).
    uint32_t v_even_high = __builtin_amdgcn_perm(values[3], values[2], q_even & 0x07070707);
    uint32_t v_odd_high = __builtin_amdgcn_perm(values[3], values[2], q_odd & 0x07070707);

    // Select between the low and high results based on the MSB of each index nibble.
    uint32_t mask_even = 0x03020100 | ((q_even & 0x08080808) >> 1);
    uint32_t res_x = __builtin_amdgcn_perm(v_even_high, v_even_low, mask_even);
    uint32_t mask_odd = 0x03020100 | ((q_odd & 0x08080808) >> 1);
    uint32_t res_y = __builtin_amdgcn_perm(v_odd_high, v_odd_low, mask_odd);

    return make_int2(res_x, res_y);
#elif !defined(GGML_USE_MUSA)
    // CUDA does not have an instruction for selecting bytes with 4 bit indices.
    // However, __byte_perm is an instruction that selects bytes with 3 bit indices that can be used instead.
    const uint32_t * table32 = (const uint32_t *) table;

    // __byte_perm selects bytes based on the lower 16 bits in its third argument.
    // Therefore, do 2 iterations over the 32 bits in q4 with 0 and 16 shift.
    // To handle the fourth bit, first call _byte_perm both for the low and the high 64 bit of table, using the low 3 bits.
    // Then, call __byte_perm again to select from the low and high bytes based on the fourth bit.
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = (0x32103210 | ((q4 & 0x88888888) >> 1));
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;

        const uint32_t low  = __byte_perm(table32[0], table32[1], q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }

    // tmp contains the bytes from tyble in the same order as the 4 bit indices in q4.
    // However, for the result we need ints with all even/odd 4 bit indices in q4.
    // Therefore, 2 more calls to __byte_perm to put the bytes in the correct order.
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
#else
    // Generic implementation.
    const int      q0_32  = (q4 >> 0) & 0x0F0F0F0F;
    const int8_t * q0_8   = (const int8_t *) &q0_32;
    const char4    val0_8 = make_char4(
        table[q0_8[0]], table[q0_8[1]], table[q0_8[2]], table[q0_8[3]]);

    const int      q1_32  = (q4 >> 4) & 0x0F0F0F0F;
    const int8_t * q1_8   = (const int8_t *) &q1_32;
    const char4    val1_8 = make_char4(
        table[q1_8[0]], table[q1_8[1]], table[q1_8[2]], table[q1_8[3]]);

    return make_int2(*((const int *) &val0_8), *((const int *) &val1_8));
#endif
}

static __device__ __forceinline__ uint32_t unpack_ksigns(const uint8_t v) {
    // v is a 7 bit int, with the 8th sign being encodable as popcnt
    // with xor we can "correct" the bit instead of having to mask
    const uint32_t p = __popc(v) & 1;
    const uint32_t s = v ^ p << 7;
    // broadcast over uint to allow for 0x08040201 / 0x80402010 as selectors
    return s * 0x01010101;
}

// VDR = vec dot ratio, how many contiguous integers each thread processes when the vec dot kernel is called
// MMVQ = mul_mat_vec_q, MMQ = mul_mat_q

#define VDR_Q1_0_Q8_1_MMVQ 1  // Process one 32-element chunk at a time for parallelism
#define VDR_Q1_0_Q8_1_MMQ  4  // Q1_0 has 128 bits (4 ints) per block

#define VDR_Q2_0_Q8_1_MMVQ 1  // QI2_0 == 2: each thread processes 32 elements, i.e. exactly one q8_1 block

#define VDR_Q4_0_Q8_1_MMVQ 2
#define VDR_Q4_0_Q8_1_MMQ  4

// AKX-ALL-31.EDGE-HIP-NONFINITE: ds.y of a q8_1 block is the half-precision sum of the 32 original activations,
// which overflows to +-inf once |x| reaches ~2e3 on average (32*6e4 >> 65504). The offset/min correction terms
// therefore take the exact sum of the quantized int8 values actually multiplied in this call (the same quantity
// C6-Q4-MMVQ-FIX uses for q4_0/q4_K), scaled by d8 in f32. Each caller sums only its own u ints, so the per-thread
// partial sums add up to the block sum exactly instead of the QI8_1/vdr fraction of ds.y.
template <int n> static __device__ __forceinline__ int q8_1_isum_ints(const int * u) {
    int s = 0;
#pragma unroll
    for (int i = 0; i < n; ++i) {
        s = ggml_cuda_dp4a(0x01010101, u[i], s);
    }
    return s;
}

// AKX-ALL-31 v2: in the MMQ DS4 layout (block_q8_1_mmq::ds4), quantize_mmq_q8_1 stores ds.y as the exact integer
// sum of the block's 32 quantized values in raw int16 bits (same encoding as C6-Q4-MMVQ-FIX isum). Returns
// {d, d*isum} in f32: finite for every finite input, one cvt + one mul, no extra shared-memory reads.
static __device__ __forceinline__ float2 q8_1_mmq_ds4_d_dsum(const half2 ds) {
    const float d = __low2float(ds);
    return make_float2(d, d * float(__half_as_short(__high2half(ds))));
}

template <int vdr> static __device__ __forceinline__ float vec_dot_q4_0_q8_1_impl(
    const int * v, const int * u, const float & d4, const half2 & ds8) {

    int sumi = 0;

#pragma unroll
    for (int i = 0; i < vdr; ++i) {
        const int vi0 = (v[i] >> 0) & 0x0F0F0F0F;
        const int vi1 = (v[i] >> 4) & 0x0F0F0F0F;

        // SIMD dot product of quantized values
        sumi = ggml_cuda_dp4a(vi0, u[2*i+0], sumi);
        sumi = ggml_cuda_dp4a(vi1, u[2*i+1], sumi);
    }

    // subtract 8 from each quant value in integer space (AKX-ALL-31: ds8.y overflows at near-f16-max inputs)
    return d4 * __low2float(ds8) * float(sumi - 8*q8_1_isum_ints<2*vdr>(u));
}

#define VDR_Q4_1_Q8_1_MMVQ 2
#define VDR_Q4_1_Q8_1_MMQ  4

template <int vdr> static __device__ __forceinline__ float vec_dot_q4_1_q8_1_impl(
    const int * v, const int * u, const half2 & dm4, const half2 & ds8) {

    int sumi = 0;

#pragma unroll
    for (int i = 0; i < vdr; ++i) {
        const int vi0 = (v[i] >> 0) & 0x0F0F0F0F;
        const int vi1 = (v[i] >> 4) & 0x0F0F0F0F;

        // SIMD dot product of quantized values
        sumi = ggml_cuda_dp4a(vi0, u[2*i+0], sumi);
        sumi = ggml_cuda_dp4a(vi1, u[2*i+1], sumi);
    }

    // min term from the exact quantized partial sum of this call's u values (AKX-ALL-31), f32 throughout
    const float2 dm4f = __half22float2(dm4);
    const float  d8   = __low2float(ds8);
    return d8 * (sumi * dm4f.x + dm4f.y * float(q8_1_isum_ints<2*vdr>(u)));
}

#define VDR_Q5_0_Q8_1_MMVQ 2
#define VDR_Q5_0_Q8_1_MMQ  4

template <int vdr> static __device__ __forceinline__ float vec_dot_q5_0_q8_1_impl(
    const int * vl, const int * vh, const int * u, const float & d5, const half2 & ds8) {

    int sumi = 0;

#pragma unroll
    for (int i = 0; i < vdr; ++i) {
        int vi0 = (vl[i] >>  0) & 0x0F0F0F0F; // lower 4 qs bits, still need qh as 5th bits
        vi0    |= (vh[i] <<  4) & 0x00000010; // 0 ->  4
        vi0    |= (vh[i] << 11) & 0x00001000; // 1 -> 12
        vi0    |= (vh[i] << 18) & 0x00100000; // 2 -> 20
        vi0    |= (vh[i] << 25) & 0x10000000; // 3 -> 28
        sumi = ggml_cuda_dp4a(vi0, u[2*i+0], sumi); // SIMD dot product of quantized values

        int vi1 = (vl[i] >>  4) & 0x0F0F0F0F; // upper 4 qs bits, still need qh as 5th bits
        vi1    |= (vh[i] >> 12) & 0x00000010; // 16 ->  4
        vi1    |= (vh[i] >>  5) & 0x00001000; // 17 -> 12
        vi1    |= (vh[i] <<  2) & 0x00100000; // 18 -> 20
        vi1    |= (vh[i] <<  9) & 0x10000000; // 19 -> 28
        sumi = ggml_cuda_dp4a(vi1, u[2*i+1], sumi); // SIMD dot product of quantized values
    }

    // subtract 16 from each quant value in integer space (AKX-ALL-31: ds8.y overflows at near-f16-max inputs)
    return d5 * __low2float(ds8) * float(sumi - 16*q8_1_isum_ints<2*vdr>(u));
}

#define VDR_Q5_1_Q8_1_MMVQ 2
#define VDR_Q5_1_Q8_1_MMQ  4

template <int vdr> static __device__ __forceinline__ float vec_dot_q5_1_q8_1_impl(
    const int * vl, const int * vh, const int * u, const half2 & dm5, const half2 & ds8) {

    int sumi = 0;

#pragma unroll
    for (int i = 0; i < vdr; ++i) {
        int vi0 = (vl[i] >>  0) & 0x0F0F0F0F; // lower 4 qs bits, still need qh as 5th bits
        vi0    |= (vh[i] <<  4) & 0x00000010; // 0 ->  4
        vi0    |= (vh[i] << 11) & 0x00001000; // 1 -> 12
        vi0    |= (vh[i] << 18) & 0x00100000; // 2 -> 20
        vi0    |= (vh[i] << 25) & 0x10000000; // 3 -> 28
        sumi = ggml_cuda_dp4a(vi0, u[2*i+0], sumi); // SIMD dot product of quantized values

        int vi1 = (vl[i] >>  4) & 0x0F0F0F0F; // upper 4 qs bits, still need qh as 5th bits
        vi1    |= (vh[i] >> 12) & 0x00000010; // 16 ->  4
        vi1    |= (vh[i] >>  5) & 0x00001000; // 17 -> 12
        vi1    |= (vh[i] <<  2) & 0x00100000; // 18 -> 20
        vi1    |= (vh[i] <<  9) & 0x10000000; // 19 -> 28
        sumi = ggml_cuda_dp4a(vi1, u[2*i+1], sumi); // SIMD dot product of quantized values
    }

    // min term from the exact quantized partial sum of this call's u values (AKX-ALL-31), f32 throughout
    const float2 dm5f = __half22float2(dm5);
    const float  d8   = __low2float(ds8);
    return d8 * (sumi * dm5f.x + dm5f.y * float(q8_1_isum_ints<2*vdr>(u)));
}

#define VDR_Q8_0_Q8_1_MMVQ 2
#define VDR_Q8_0_Q8_1_MMQ 8

template <typename T, int vdr> static __device__ __forceinline__ T vec_dot_q8_0_q8_1_impl(
    const int * v, const int * u, const T & d8_0, const T & d8_1) {

    int sumi = 0;

#pragma unroll
    for (int i = 0; i < vdr; ++i) {
        // SIMD dot product of quantized values
        sumi = ggml_cuda_dp4a(v[i], u[i], sumi);
    }

    return d8_0*d8_1 * ((T) sumi);
}

template <int vdr> static __device__ __forceinline__ float vec_dot_q8_1_q8_1_impl(
    const int * v, const int * u, const half2 & dm8, const half2 & ds8) {

    int sumi = 0;

#pragma unroll
    for (int i = 0; i < vdr; ++i) {
        // SIMD dot product of quantized values
        sumi = ggml_cuda_dp4a(v[i], u[i], sumi);
    }

    // min term from the exact quantized partial sum of this call's u values (AKX-ALL-31), f32 throughout
    const float2 dm8f = __half22float2(dm8);
    const float  d8   = __low2float(ds8);
    return d8 * (sumi * dm8f.x + dm8f.y * float(q8_1_isum_ints<vdr>(u)));
}

template <int vdr> static __device__ __forceinline__ float vec_dot_q8_0_16_q8_1_impl(
    const int * v, const int * u, const float * d8_0, const float & d8_1) {

    float sumf = 0.0f;

#pragma unroll
    for (int i0 = 0; i0 < vdr; i0 += QI8_0/2) {
        int sumi = 0;

#pragma unroll
        for (int i = i0; i < i0 + QI8_0/2; ++i) {
            // SIMD dot product of quantized values
            sumi = ggml_cuda_dp4a(v[i], u[i], sumi);
        }

        sumf += d8_0[i0/(QI8_0/2)]*sumi;
    }

    return d8_1*sumf;
}

#define VDR_MXFP4_Q8_1_MMVQ 2
#define VDR_MXFP4_Q8_1_MMQ  4

static __device__ __forceinline__ float vec_dot_mxfp4_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int64_t & kbx, const int & iqs) {

    const block_mxfp4 * bq4 = (const block_mxfp4 *) vbq + kbx;

    const int * q8 = (const int *) bq8_1->qs + iqs;

    int sumi = 0;
#if defined(GGML_USE_HIP)
    // VDR_MXFP4_Q8_1_MMVQ == 2 (used for ncols_dst >= 2 to preserve VGPR occupancy): use 2x
    // independent unaligned 32-bit global_load_dword instead of 1x 64-bit ext_vector_type(2)
    // (avoids even-VGPR-pair constraint and 8B cross-cacheline splits on 17B block_mxfp4).
    static_assert(VDR_MXFP4_Q8_1_MMVQ == 2, "VDR_MXFP4_Q8_1_MMVQ must equal 2 for 2x4B load");
#pragma unroll
    for (int l = 0; l < VDR_MXFP4_Q8_1_MMVQ; ++l) {
        uint32_t aux_q4;
        __builtin_memcpy(&aux_q4, bq4->qs + 4 * (iqs + l), sizeof(aux_q4));
        const int2 v = get_int_from_table_16(static_cast<int>(aux_q4), kvalues_mxfp4);

        sumi = ggml_cuda_dp4a(v.x, q8[l + 0], sumi);
        sumi = ggml_cuda_dp4a(v.y, q8[l + 4], sumi);
    }
#else
#pragma unroll
    for (int l = 0; l < VDR_MXFP4_Q8_1_MMVQ; ++l) {
        const int aux_q4 = get_int_b1(bq4->qs, iqs + l);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_mxfp4);

        sumi = ggml_cuda_dp4a(v.x, q8[l + 0], sumi);
        sumi = ggml_cuda_dp4a(v.y, q8[l + 4], sumi);
    }
#endif

    const float d = ggml_cuda_e8m0_to_fp32(bq4->e) * 0.5f * __low2float(bq8_1->ds);
    return d * sumi;
}

#if defined(GGML_USE_HIP)
// Full-block VDR=4 MXFP4 dot product for ncols_dst==1 and mul_mat_vec_q_moe (Occ=8 on gfx90a):
// loads all 16 weight bytes in one unaligned 128-bit global_load_dwordx4 + 1x ubyte scale.
static __device__ __forceinline__ float vec_dot_mxfp4_q8_1_vdr4(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int64_t & kbx) {

    const block_mxfp4 * bq4 = (const block_mxfp4 *) vbq + kbx;
    const int * q8 = (const int *) bq8_1->qs;

    static_assert(QI_MXFP4 == 4, "QI_MXFP4 must equal 4 for 16B load");
    using mxfp4_u32x4_t = __attribute__((ext_vector_type(4))) uint32_t;
    mxfp4_u32x4_t aux_q4;
    __builtin_memcpy(&aux_q4, bq4->qs, sizeof(aux_q4));

    int sumi = 0;
#pragma unroll
    for (int l = 0; l < QI_MXFP4; ++l) {
        const int2 v = get_int_from_table_16(static_cast<int>(aux_q4[l]), kvalues_mxfp4);

        sumi = ggml_cuda_dp4a(v.x, q8[l + 0], sumi);
        sumi = ggml_cuda_dp4a(v.y, q8[l + 4], sumi);
    }

    const float d = ggml_cuda_e8m0_to_fp32(bq4->e) * 0.5f * __low2float(bq8_1->ds);
    return d * sumi;
}
#endif // defined(GGML_USE_HIP)

#define VDR_NVFP4_Q8_1_MMVQ 4
#define VDR_NVFP4_Q8_1_MMQ  8

static __device__ __forceinline__ float vec_dot_nvfp4_q8_1(
                                        const void * __restrict__ vbq,
                                        const block_q8_1 * __restrict__ bq8_1,
                                        const int64_t & kbx,
                                        const int32_t & iqs) {

    const block_nvfp4 * bq4 = (const block_nvfp4 *) vbq + kbx;
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < VDR_NVFP4_Q8_1_MMVQ/2; i++) {
        const int32_t iqs0 = iqs + 2*i;
        const int32_t iqs1 = iqs0 + 1;
        const int32_t is = iqs0 >> 1;
        const int2 v0 = get_int_from_table_16(get_int_b4(bq4->qs, iqs0), kvalues_mxfp4);
        const int2 v1 = get_int_from_table_16(get_int_b4(bq4->qs, iqs1), kvalues_mxfp4);
        const block_q8_1 * bq8 = bq8_1 + (is >> 1);
        const int32_t i8 = ((is & 1) << 2);

        int sumi = ggml_cuda_dp4a(v0.x, get_int_b4(bq8->qs, i8 + 0), 0);
        sumi = ggml_cuda_dp4a(v0.y, get_int_b4(bq8->qs, i8 + 2), sumi);
        sumi = ggml_cuda_dp4a(v1.x, get_int_b4(bq8->qs, i8 + 1), sumi);
        sumi = ggml_cuda_dp4a(v1.y, get_int_b4(bq8->qs, i8 + 3), sumi);

        const float d = ggml_cuda_ue4m3_to_fp32(bq4->d[is]) * __low2float(bq8->ds);
        sum += d * float(sumi);
    }

    return sum;
}

#if defined(GGML_USE_HIP)
// CDNA2/HIP branchless bit-exact IEEE-754 UE4M3->FP32 (0/256 mismatches vs ldexpf, 0 branches).
static __device__ __forceinline__ float ggml_cuda_ue4m3_to_fp32_cdna2_fast(uint8_t x) {
    const uint32_t exp       = (x >> 3) & 0xFu;
    const uint32_t man       = x & 0x7u;
    const uint32_t norm_bits = ((exp + 119u) << 23) | (man << 20);
    const float    res       = (exp == 0u) ? (static_cast<float>(man) * (1.0f / 1024.0f)) : __uint_as_float(norm_bits);
    return (x == 0x7Fu) ? 0.0f : res;
}

// CDNA2 half-block (32-element = 1 block_q8_1) NVFP4 dot product for WPR / packed-tail MoE kernels.
// Loads all 16 weight bytes for the half-block in one 128-bit load + 2 UE4M3 scales, factorizing d8 once.
static __device__ __forceinline__ float vec_dot_nvfp4_q8_1_cdna2_half(
        const void * __restrict__ vbq,
        const block_q8_1 * __restrict__ bq8,
        const int64_t kbx_row,
        const int half_blk) {
    const block_nvfp4 * bq4 = (const block_nvfp4 *) vbq + kbx_row;
    const int * q8 = (const int *) bq8->qs;

    using nvfp4_u32x4_t = __attribute__((ext_vector_type(4))) uint32_t;
    nvfp4_u32x4_t aux_q4;
    __builtin_memcpy(&aux_q4, bq4->qs + (half_blk << 4), sizeof(aux_q4));

    const int is0 = half_blk << 1;
    const int2 v0 = get_int_from_table_16(static_cast<int>(aux_q4[0]), kvalues_mxfp4);
    const int2 v1 = get_int_from_table_16(static_cast<int>(aux_q4[1]), kvalues_mxfp4);
    int sumi0 = ggml_cuda_dp4a(v0.x, q8[0], 0);
    sumi0     = ggml_cuda_dp4a(v0.y, q8[2], sumi0);
    sumi0     = ggml_cuda_dp4a(v1.x, q8[1], sumi0);
    sumi0     = ggml_cuda_dp4a(v1.y, q8[3], sumi0);

    const int2 v2 = get_int_from_table_16(static_cast<int>(aux_q4[2]), kvalues_mxfp4);
    const int2 v3 = get_int_from_table_16(static_cast<int>(aux_q4[3]), kvalues_mxfp4);
    int sumi1 = ggml_cuda_dp4a(v2.x, q8[4], 0);
    sumi1     = ggml_cuda_dp4a(v2.y, q8[6], sumi1);
    sumi1     = ggml_cuda_dp4a(v3.x, q8[5], sumi1);
    sumi1     = ggml_cuda_dp4a(v3.y, q8[7], sumi1);

    const float d0 = ggml_cuda_ue4m3_to_fp32_cdna2_fast(bq4->d[is0 + 0]);
    const float d1 = ggml_cuda_ue4m3_to_fp32_cdna2_fast(bq4->d[is0 + 1]);
    return __low2float(bq8->ds) * (d0 * float(sumi0) + d1 * float(sumi1));
}

// CDNA2 G=4 expert-grouped half-block NVFP4 dot product: loads & dequants weight half-block ONCE,
// reuses across count in [1..4] tokens sharing the same expert.
static __device__ __forceinline__ void vec_dot_nvfp4_q8_1_cdna2_half_g4(
        const void * __restrict__ vbq,
        const block_q8_1 * __restrict__ y0,
        const block_q8_1 * __restrict__ y1,
        const block_q8_1 * __restrict__ y2,
        const block_q8_1 * __restrict__ y3,
        const uint32_t count,
        const int64_t kbx_row,
        const int half_blk,
        float & acc0, float & acc1, float & acc2, float & acc3) {
    const block_nvfp4 * bq4 = (const block_nvfp4 *) vbq + kbx_row;
    using nvfp4_u32x4_t = __attribute__((ext_vector_type(4))) uint32_t;
    nvfp4_u32x4_t aux_q4;
    __builtin_memcpy(&aux_q4, bq4->qs + (half_blk << 4), sizeof(aux_q4));

    const int is0 = half_blk << 1;
    const float d0 = ggml_cuda_ue4m3_to_fp32_cdna2_fast(bq4->d[is0 + 0]);
    const float d1 = ggml_cuda_ue4m3_to_fp32_cdna2_fast(bq4->d[is0 + 1]);

    // Sub-block 0 (elements 0..15)
    {
        const int2 v0 = get_int_from_table_16(static_cast<int>(aux_q4[0]), kvalues_mxfp4);
        const int2 v1 = get_int_from_table_16(static_cast<int>(aux_q4[1]), kvalues_mxfp4);
        {
            const int * q8 = (const int *) y0->qs;
            int s = ggml_cuda_dp4a(v0.x, q8[0], 0);
            s     = ggml_cuda_dp4a(v0.y, q8[2], s);
            s     = ggml_cuda_dp4a(v1.x, q8[1], s);
            s     = ggml_cuda_dp4a(v1.y, q8[3], s);
            acc0 += (d0 * __low2float(y0->ds)) * float(s);
        }
        if (count > 1u) {
            const int * q8 = (const int *) y1->qs;
            int s = ggml_cuda_dp4a(v0.x, q8[0], 0);
            s     = ggml_cuda_dp4a(v0.y, q8[2], s);
            s     = ggml_cuda_dp4a(v1.x, q8[1], s);
            s     = ggml_cuda_dp4a(v1.y, q8[3], s);
            acc1 += (d0 * __low2float(y1->ds)) * float(s);
        }
        if (count > 2u) {
            const int * q8 = (const int *) y2->qs;
            int s = ggml_cuda_dp4a(v0.x, q8[0], 0);
            s     = ggml_cuda_dp4a(v0.y, q8[2], s);
            s     = ggml_cuda_dp4a(v1.x, q8[1], s);
            s     = ggml_cuda_dp4a(v1.y, q8[3], s);
            acc2 += (d0 * __low2float(y2->ds)) * float(s);
        }
        if (count > 3u) {
            const int * q8 = (const int *) y3->qs;
            int s = ggml_cuda_dp4a(v0.x, q8[0], 0);
            s     = ggml_cuda_dp4a(v0.y, q8[2], s);
            s     = ggml_cuda_dp4a(v1.x, q8[1], s);
            s     = ggml_cuda_dp4a(v1.y, q8[3], s);
            acc3 += (d0 * __low2float(y3->ds)) * float(s);
        }
    }
    // Sub-block 1 (elements 16..31)
    {
        const int2 v2 = get_int_from_table_16(static_cast<int>(aux_q4[2]), kvalues_mxfp4);
        const int2 v3 = get_int_from_table_16(static_cast<int>(aux_q4[3]), kvalues_mxfp4);
        {
            const int * q8 = (const int *) y0->qs;
            int s = ggml_cuda_dp4a(v2.x, q8[4], 0);
            s     = ggml_cuda_dp4a(v2.y, q8[6], s);
            s     = ggml_cuda_dp4a(v3.x, q8[5], s);
            s     = ggml_cuda_dp4a(v3.y, q8[7], s);
            acc0 += (d1 * __low2float(y0->ds)) * float(s);
        }
        if (count > 1u) {
            const int * q8 = (const int *) y1->qs;
            int s = ggml_cuda_dp4a(v2.x, q8[4], 0);
            s     = ggml_cuda_dp4a(v2.y, q8[6], s);
            s     = ggml_cuda_dp4a(v3.x, q8[5], s);
            s     = ggml_cuda_dp4a(v3.y, q8[7], s);
            acc1 += (d1 * __low2float(y1->ds)) * float(s);
        }
        if (count > 2u) {
            const int * q8 = (const int *) y2->qs;
            int s = ggml_cuda_dp4a(v2.x, q8[4], 0);
            s     = ggml_cuda_dp4a(v2.y, q8[6], s);
            s     = ggml_cuda_dp4a(v3.x, q8[5], s);
            s     = ggml_cuda_dp4a(v3.y, q8[7], s);
            acc2 += (d1 * __low2float(y2->ds)) * float(s);
        }
        if (count > 3u) {
            const int * q8 = (const int *) y3->qs;
            int s = ggml_cuda_dp4a(v2.x, q8[4], 0);
            s     = ggml_cuda_dp4a(v2.y, q8[6], s);
            s     = ggml_cuda_dp4a(v3.x, q8[5], s);
            s     = ggml_cuda_dp4a(v3.y, q8[7], s);
            acc3 += (d1 * __low2float(y3->ds)) * float(s);
        }
    }
}
#endif // defined(GGML_USE_HIP)
#define VDR_Q2_K_Q8_1_MMVQ 1
#define VDR_Q2_K_Q8_1_MMQ  4

// contiguous v/x values
static __device__ __forceinline__ float vec_dot_q2_K_q8_1_impl_mmvq(
    const int & v, const int * __restrict__ u, const uint8_t * __restrict__ scales,
    const half2 & dm2, const float * __restrict__ d8) {

    float sumf_d = 0.0f;
    float sumf_m = 0.0f;

#pragma unroll
    for (int i = 0; i < QR2_K; ++i) {
        const int sc = scales[2*i];

        const int vi = (v >> (2*i)) & 0x03030303;

        sumf_d += d8[i] * (ggml_cuda_dp4a(vi, u[i], 0) * (sc & 0xF)); // SIMD dot product

        // fill int with 4x m
        int m = sc >> 4;
        m |= m <<  8;
        m |= m << 16;
        sumf_m += d8[i] * ggml_cuda_dp4a(m, u[i], 0); // multiply constant q2_K part with sum of q8_1 values
    }

    const float2 dm2f = __half22float2(dm2);

    return dm2f.x*sumf_d - dm2f.y*sumf_m;
}

// contiguous v/x + u/y values
template <int ns8>
static __device__ __forceinline__ float vec_dot_q2_K_q8_1_impl_mmq(
    const int * __restrict__ v, const int * __restrict__ u, const half2 * dm2, const float & d8, const half2 * s8) {

    float sumf    = 0.0f;
    float sumf_d8 = 0.0f;

#pragma unroll
    for (int i0 = 0; i0 < QR2_K*VDR_Q2_K_Q8_1_MMQ; i0 += QI8_1) {
        const float2 dm2f0 = __half22float2(dm2[i0/(QI8_1/2) + 0]);
        int sumi_d0 = 0;

        const float2 dm2f1 = __half22float2(dm2[i0/(QI8_1/2) + 1]);
        int sumi_d1 = 0;

#pragma unroll
        for (int i = i0; i < i0 + QI8_1/2; ++i) {
            sumi_d0 = ggml_cuda_dp4a(v[i], u[i], sumi_d0);
        }
        sumf_d8 += dm2f0.x * sumi_d0;

#pragma unroll
        for (int i = i0 + QI8_1/2; i < i0 + QI8_1; ++i) {
            sumi_d1 = ggml_cuda_dp4a(v[i], u[i], sumi_d1);
        }
        sumf_d8 += dm2f1.x * sumi_d1;

        if (i0/QI8_1 < ns8) {
            const float2 s8f = __half22float2(s8[i0/QI8_1]);
            sumf -= dm2f0.y*s8f.x;
            sumf -= dm2f1.y*s8f.y;
        } else {
            int sumi_m0 = 0;
#pragma unroll
            for (int i = i0; i < i0 + QI8_1/2; ++i) {
                sumi_m0 = ggml_cuda_dp4a(0x01010101, u[i], sumi_m0);
            }
            sumf_d8 -= dm2f0.y * sumi_m0;

            int sumi_m1 = 0;
#pragma unroll
            for (int i = i0 + QI8_1/2; i < i0 + QI8_1; ++i) {
                sumi_m1 = ggml_cuda_dp4a(0x01010101, u[i], sumi_m1);
            }
            sumf_d8 -= dm2f1.y * sumi_m1;
        }
    }

    return sumf + d8*sumf_d8;
}

#define VDR_Q3_K_Q8_1_MMVQ 1
#define VDR_Q3_K_Q8_1_MMQ  2

// contiguous v/x values
static __device__ __forceinline__ float vec_dot_q3_K_q8_1_impl_mmvq(
    const int & vl, const int & vh, const int * __restrict__ u, const uint8_t * __restrict__ scales,
    const int & scale_offset, const float & d3, const float * __restrict__ d8) {

    float sumf = 0.0f;

#pragma unroll
    for (int i = 0; i < QR3_K; ++i) {
        const int isc = scale_offset + 2*i;

        const int isc_low = isc % (QK_K/32);
        const int sc_shift_low = 4 * (isc / (QK_K/32));
        const int sc_low  = (scales[isc_low] >> sc_shift_low) & 0xF;

        const int isc_high = isc % (QK_K/64);
        const int sc_shift_high = 2 * (isc / (QK_K/64));
        const int sc_high = ((scales[(QK_K/32) + isc_high] >> sc_shift_high) & 3) << 4;

        const int sc = (sc_low | sc_high) - 32;

        const int vil = (vl >> (2*i)) & 0x03030303;

        const int vih = ((vh >> i) << 2) & 0x04040404;

        const int vi = __vsubss4(vil, vih);

        sumf += d8[i] * (ggml_cuda_dp4a(vi, u[i], 0) * sc); // SIMD dot product
    }

    return d3 * sumf;
}

// contiguous v/x + u/y values
static __device__ __forceinline__ float vec_dot_q3_K_q8_1_impl_mmq(
    const int * __restrict__ v, const int * __restrict__ u, const int8_t * __restrict__ scales,
    const float & d3, const float & d8) {

    int sumi = 0;

#pragma unroll
    for (int i0 = 0; i0 < QR3_K*VDR_Q3_K_Q8_1_MMQ; i0 += QI8_1/2) {
        int sumi_sc = 0;

#pragma unroll
        for (int i = i0; i < i0 + QI8_1/2; ++i) {
            sumi_sc = ggml_cuda_dp4a(v[i], u[i], sumi_sc); // SIMD dot product
        }

        sumi += sumi_sc * scales[i0 / (QI8_1/2)];
    }

    return d3*d8 * sumi;
}

#define VDR_Q4_K_Q8_1_MMVQ 2
#define VDR_Q4_K_Q8_1_MMQ  8

// C6-Q4-MMVQ-FIX isum: for MMVQ q4_K consumers, quantize_q8_1 stores the exact integer sum of the block's 32
// quantized values (|sum| <= 4064) as raw int16 bits in ds.y instead of the half-rounded float sum.
static __device__ __forceinline__ int q8_1_q4k_isum(const half2 & ds8) {
    return int(__half_as_short(__high2half(ds8)));
}

// contiguous v/x values
static __device__ __forceinline__ float vec_dot_q4_K_q8_1_impl_vmmq(
    const int * __restrict__ v, const int * __restrict__ u, const uint8_t * __restrict__ sc,
    const uint8_t * __restrict__ m, const half2 & dm4, const block_q8_1 * __restrict__ bq8_1,
    const bool sum_lane) {

    float sumf_d = 0.0f;
    float sumf_m = 0.0f;

#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const int v0i = (v[0] >> (4*i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4*i)) & 0x0F0F0F0F;

        const int dot0 = ggml_cuda_dp4a(v1i, u[2*i+1], ggml_cuda_dp4a(v0i, u[2*i+0], 0));
        const half2 ds8 = bq8_1[i].ds;
        const float d8 = __low2float(ds8);

        sumf_d += d8 * (dot0 * sc[i]);
        if (sum_lane) {
            // Min correction from the same quantized activations used by dot0: the exact integer sum of the
            // block's q8 values, stored by quantize_q8_1 for q4_K consumers (C6-Q4-MMVQ-FIX isum).
            sumf_m += (d8 * float(q8_1_q4k_isum(ds8))) * m[i];
        }
    }

    const float2 dm4f = __half22float2(dm4);

    return dm4f.x*sumf_d - dm4f.y*sumf_m;
}

// contiguous v/x + u/y values
static __device__ __forceinline__ float vec_dot_q4_K_q8_1_impl_mmq(
    const int * __restrict__ v, const int * __restrict__ u, const uint8_t * __restrict__ sc,
    const uint8_t * __restrict__ m, const half2 & dm4, const half2 * __restrict__ ds8) {

    float sumf_d = 0.0f;
    float sumf_m = 0.0f;

#pragma unroll
    for (int i = 0; i < QR4_K*VDR_Q4_K_Q8_1_MMQ/QI8_1; ++i) {
        int sumi_d0 = 0;
        int sumi_d1 = 0;

#pragma unroll
        for (int j = 0; j < QI8_1; j += 2) {
            sumi_d0 = ggml_cuda_dp4a((v[j + 0] >> (4*i)) & 0x0F0F0F0F, u[i*QI8_1 + j + 0], sumi_d0);
            sumi_d1 = ggml_cuda_dp4a((v[j + 1] >> (4*i)) & 0x0F0F0F0F, u[i*QI8_1 + j + 1], sumi_d1);
        }

        const float d8 = __low2float(ds8[i]);

        sumf_d += d8 * (sc[i] * (sumi_d0 + sumi_d1));
        // exact quantized block sum (int16 bits in the MMQ DS4 ds.y, AKX-ALL-31 v2) * q4_K min val
        sumf_m += d8 * float(int(__half_as_short(__high2half(ds8[i]))) * m[i]);
    }

    const float2 dm4f = __half22float2(dm4);

    return dm4f.x*sumf_d - dm4f.y*sumf_m;
}

#define VDR_Q5_K_Q8_1_MMVQ 2
#define VDR_Q5_K_Q8_1_MMQ  8

// contiguous v/x values
static __device__ __forceinline__ float vec_dot_q5_K_q8_1_impl_vmmq(
    const int * __restrict__ vl, const int * __restrict__ vh, const int * __restrict__ u, const uint8_t * __restrict__ sc,
    const uint8_t * __restrict__ m, const half2 & dm5, const float * __restrict__ d8) {

    float sumf_d = 0.0f;
    float sumf_m = 0.0f;

#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const int vl0i = (vl[0] >> (4*i)) & 0x0F0F0F0F;
        const int vl1i = (vl[1] >> (4*i)) & 0x0F0F0F0F;

        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;

        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;

        const int dot1 = ggml_cuda_dp4a(v0i, u[2*i+0], ggml_cuda_dp4a(v1i, u[2*i+1], 0)); // SIMD dot product
        const int dot2 = ggml_cuda_dp4a(0x01010101, u[2*i+0], ggml_cuda_dp4a(0x01010101, u[2*i+1], 0)); // sum of u

        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);

    }

    const float2 dm5f = __half22float2(dm5);

    return dm5f.x*sumf_d - dm5f.y*sumf_m;
}

// contiguous v/x + u/y values
static __device__ __forceinline__ float vec_dot_q5_K_q8_1_impl_mmq(
    const int * __restrict__ v, const int * __restrict__ u, const uint8_t * __restrict__ sc,
    const uint8_t * __restrict__ m, const half2 & dm4, const half2 * __restrict__ ds8) {

    float sumf_d = 0.0f;
    float sumf_m = 0.0f;

#pragma unroll
    for (int i = 0; i < QR5_K*VDR_Q5_K_Q8_1_MMQ/QI8_1; ++i) {
        int sumi_d = 0;

#pragma unroll
        for (int j = 0; j < QI8_1; ++j) {
            sumi_d = ggml_cuda_dp4a(v[i*QI8_1 + j], u[i*QI8_1 + j], sumi_d); // SIMD dot product
        }

        const float d8 = __low2float(ds8[i]);

        sumf_d += d8 * (sc[i] * sumi_d);
        // exact quantized block sum (int16 bits in the MMQ DS4 ds.y, AKX-ALL-31 v2) * q5_K min val
        sumf_m += d8 * float(int(__half_as_short(__high2half(ds8[i]))) * m[i]);
    }

    const float2 dm4f = __half22float2(dm4);

    return dm4f.x*sumf_d - dm4f.y*sumf_m;
}

#define VDR_Q6_K_Q8_1_MMVQ 1
#define VDR_Q6_K_Q8_1_MMQ  8

// contiguous v/x + u/y values
static __device__ __forceinline__ float vec_dot_q6_K_q8_1_impl_mmq(
    const int * __restrict__ v, const int * __restrict__ u, const int8_t * __restrict__ sc,
    const float & d6, const float * __restrict__ d8) {

    float sumf_d = 0.0f;

    const int      sc_packed = get_int_b4(sc, 0);
    const int8_t * sc_reg    = (const int8_t *) &sc_packed;

#pragma unroll
    for (int i0 = 0; i0 < VDR_Q6_K_Q8_1_MMQ; i0 += 4) {
        int2 sumi_d = {0, 0}; // 2 q6_K scales per q8_1 scale

#pragma unroll
        for (int i = i0; i < i0 + 2; ++i) {
            sumi_d.x = ggml_cuda_dp4a(v[2*i+0], u[2*i+0], sumi_d.x); // SIMD dot product
            sumi_d.x = ggml_cuda_dp4a(v[2*i+1], u[2*i+1], sumi_d.x); // SIMD dot product

            sumi_d.y = ggml_cuda_dp4a(v[2*i+4], u[2*i+4], sumi_d.y); // SIMD dot product
            sumi_d.y = ggml_cuda_dp4a(v[2*i+5], u[2*i+5], sumi_d.y); // SIMD dot product
        }

        sumf_d += d8[i0/4] * (sc_reg[i0/2+0]*sumi_d.x + sc_reg[i0/2+1]*sumi_d.y);
    }

    return d6 * sumf_d;
}

static __device__ __forceinline__ float vec_dot_q1_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int64_t & kbx, const int & iqs) {

    const block_q1_0 * bq1_0 = (const block_q1_0 *) vbq + kbx;

    // Q1_0: 128 elements with ONE scale
    // Q8_1: 32 elements per block with individual scales
    // iqs selects which of the 4 chunks of 32 elements to process (0-3)

    const float     d1 = bq1_0->d;
    const int16_t * qs = (const int16_t *) bq1_0->qs + iqs * 2;

    // Process only the chunk specified by iqs
    const block_q8_1 * bq8_1_chunk = bq8_1 + iqs;

    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int q  = qs[j];

        const int u0 = get_int_b4(bq8_1_chunk->qs, j*4+0);
        const int u1 = get_int_b4(bq8_1_chunk->qs, j*4+1);
        const int u2 = get_int_b4(bq8_1_chunk->qs, j*4+2);
        const int u3 = get_int_b4(bq8_1_chunk->qs, j*4+3);

        // unpack crumbs into nibble indices
        const int n0 = __byte_perm(0x11100100, 0x11100100, q >> 0); // [0, 1, 4, 5] [ 8,  9, 12, 13]
        const int n1 = __byte_perm(0x11100100, 0x11100100, q >> 2); // [2, 3, 6, 7] [10, 11, 14, 15]
        // unpack nibbles into byte values
        const int s0 = __byte_perm(0x01FF, 0x01FF, n0 >>  0);
        const int s1 = __byte_perm(0x01FF, 0x01FF, n1 >>  0);
        const int s2 = __byte_perm(0x01FF, 0x01FF, n0 >> 16);
        const int s3 = __byte_perm(0x01FF, 0x01FF, n1 >> 16);
        // unshuffle values
        const int v0 = __byte_perm(s0, s1, 0x5410);
        const int v1 = __byte_perm(s0, s1, 0x7632);
        const int v2 = __byte_perm(s2, s3, 0x5410);
        const int v3 = __byte_perm(s2, s3, 0x7632);

        sumi = ggml_cuda_dp4a(v0, u0, sumi);
        sumi = ggml_cuda_dp4a(v1, u1, sumi);
        sumi = ggml_cuda_dp4a(v2, u2, sumi);
        sumi = ggml_cuda_dp4a(v3, u3, sumi);
    }

    // Apply Q1_0's single scale and this chunk's Q8_1 scale
    const float d8 = __low2float(bq8_1_chunk->ds);
    return d1 * d8 * sumi;
}

// Selects 4 bytes from {x (0-3), y (4-7)}, nibble i of sel is the source index of result byte i (as __byte_perm).
template <uint32_t sel> static __device__ __forceinline__ uint32_t q2_0_byte_perm(const uint32_t x, const uint32_t y) {
#if defined(GGML_USE_HIP)
    constexpr uint32_t sel_bytes =
        ((sel & 0x000F) << 0) | ((sel & 0x00F0) << 4) | ((sel & 0x0F00) << 8) | ((sel & 0xF000) << 12);
    return __builtin_amdgcn_perm(y, x, sel_bytes); // v_perm_b32: 0-3 select from the second operand
#else
    return __byte_perm(x, y, sel);
#endif // defined(GGML_USE_HIP)
}

// Q2_0: 64 elements with one scale, 4 consecutive 2-bit codes per byte, w = d*(q - 1).
// One q2_0 block spans two q8_1 blocks with individual scales, iqs (0-1) selects the half to process.
// Requires the exact integer q8_1 sum in ds.y (ds_mode 2, see q8_1_q4k_isum), NOT the half-precision float sum:
//   sum_j (q_j - 1)*y_j = sum_j q_j*y_j - sum_j y_j
// A call covers all 32 values of its q8_1 block, so the sum is subtracted exactly once per q8_1 block.
static __device__ __forceinline__ float vec_dot_q2_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int64_t & kbx, const int & iqs) {
    static_assert(QK2_0 == 2*QK8_1 && QI2_0 == 2 && VDR_Q2_0_Q8_1_MMVQ == 1, "one thread per q8_1 block");

    const block_q2_0 * bq2_0       = (const block_q2_0 *) vbq + kbx;
    const block_q8_1 * bq8_1_chunk = bq8_1 + iqs;

#if defined(GGML_USE_HIP)
    using q2_0_u32x2_t = __attribute__((ext_vector_type(2))) uint32_t;
    q2_0_u32x2_t v;
    __builtin_memcpy(&v, bq2_0->qs + 8*iqs, sizeof(v)); // single 64 bit load
#else
    const uint32_t v[2] = {
        (uint32_t) get_int_b2(bq2_0->qs, 2*iqs + 0),
        (uint32_t) get_int_b2(bq2_0->qs, 2*iqs + 1),
    };
#endif // defined(GGML_USE_HIP)

    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t u0 = get_int_b4(bq8_1_chunk->qs, 4*i + 0);
        const uint32_t u1 = get_int_b4(bq8_1_chunk->qs, 4*i + 1);
        const uint32_t u2 = get_int_b4(bq8_1_chunk->qs, 4*i + 2);
        const uint32_t u3 = get_int_b4(bq8_1_chunk->qs, 4*i + 3);

        // Transpose the activations instead of unpacking the weights: (v >> 2*k) & 0x03030303 holds elements
        // [k, 4+k, 8+k, 12+k]. The transpose does not depend on the row and is shared across rows of a thread.
        const uint32_t s0 = q2_0_byte_perm<0x5140>(u0, u1); // [0, 4, 1, 5]
        const uint32_t s1 = q2_0_byte_perm<0x7362>(u0, u1); // [2, 6, 3, 7]
        const uint32_t s2 = q2_0_byte_perm<0x5140>(u2, u3); // [ 8, 12,  9, 13]
        const uint32_t s3 = q2_0_byte_perm<0x7362>(u2, u3); // [10, 14, 11, 15]

        const uint32_t vi = v[i];
        sumi = ggml_cuda_dp4a((vi >> 0) & 0x03030303, q2_0_byte_perm<0x5410>(s0, s2), sumi); // [0, 4,  8, 12]
        sumi = ggml_cuda_dp4a((vi >> 2) & 0x03030303, q2_0_byte_perm<0x7632>(s0, s2), sumi); // [1, 5,  9, 13]
        sumi = ggml_cuda_dp4a((vi >> 4) & 0x03030303, q2_0_byte_perm<0x5410>(s1, s3), sumi); // [2, 6, 10, 14]
        sumi = ggml_cuda_dp4a((vi >> 6) & 0x03030303, q2_0_byte_perm<0x7632>(s1, s3), sumi); // [3, 7, 11, 15]
    }

    const half2 ds8 = bq8_1_chunk->ds;
    return float(bq2_0->d) * __low2float(ds8) * float(sumi - q8_1_q4k_isum(ds8));
}

static __device__ __forceinline__ float vec_dot_q4_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int64_t & kbx, const int & iqs) {

    const block_q4_0 * bq4_0 = (const block_q4_0 *) vbq + kbx;

    int v[VDR_Q4_0_Q8_1_MMVQ];
    int u[2*VDR_Q4_0_Q8_1_MMVQ];

#pragma unroll
    for (int i = 0; i < VDR_Q4_0_Q8_1_MMVQ; ++i) {
        v[i]     = get_int_b2(bq4_0->qs, iqs + i);
        u[2*i+0] = get_int_b4(bq8_1->qs, iqs + i);
        u[2*i+1] = get_int_b4(bq8_1->qs, iqs + i + QI4_0);
    }

    // Center the four-bit weights in integer space.  ds8.y is the rounded
    // sum of the original activations, not the sum of their q8 integers; using
    // it for the -8 correction adds a second quantization discrepancy.
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q4_0_Q8_1_MMVQ; ++i) {
        const uint32_t lo = uint32_t(v[i]) & 0x0f0f0f0fU;
        const uint32_t hi = (uint32_t(v[i]) >> 4) & 0x0f0f0f0fU;
        const uint32_t slo = (lo & 0x07070707U) | (((~lo) & 0x08080808U) * 31U);
        const uint32_t shi = (hi & 0x07070707U) | (((~hi) & 0x08080808U) * 31U);
        sumi = ggml_cuda_dp4a(static_cast<int>(slo), u[2*i+0], sumi);
        sumi = ggml_cuda_dp4a(static_cast<int>(shi), u[2*i+1], sumi);
    }
    return float(bq4_0->d) * float(sumi) * __half22float2(bq8_1->ds).x;
}

#if defined(GGML_USE_HIP)
// EVL-02 Fix 3a: Full-block VDR=4 Q4_0 dot product for CDNA2 WPR / MoE MMVQ (8 w/s on gfx90a).
// Loads all 16 weight bytes in one unaligned 128-bit global_load_dwordx4 + 1x f16 scale,
// eliminating duplicate d/ds loads and 8x global_load_ushort per block. Exact integer centering (ds_mode=0).
template <bool c_full_unroll = true>
static __device__ __forceinline__ float vec_dot_q4_0_q8_1_vdr4(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int64_t & kbx) {

    const block_q4_0 * bq4_0 = (const block_q4_0 *) vbq + kbx;
    const int * q8 = (const int *) bq8_1->qs;

    static_assert(QI4_0 == 4, "QI4_0 must equal 4 for 16B load");
    // Two 64-bit loads (2x global_load_dwordx2) + compile-time constant vh[0]/vh[1]: zero dynamic
    // lane-mux tree; c_full_unroll=false keeps mul_mat_vec_q_moe<Q4_0,4> <= 64 VGPR (8 w/s on gfx90a).
    using q4_0_u32x2_t = __attribute__((ext_vector_type(2))) uint32_t;
    int sumi = 0;
    if constexpr (c_full_unroll) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            q4_0_u32x2_t vh;
            __builtin_memcpy(&vh, bq4_0->qs + 8 * h, sizeof(vh));
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int i = 2 * h + j;
                const uint32_t vi = (j == 0) ? vh[0] : vh[1];
                uint32_t w = vi & 0x0f0f0f0fU;
                w = (w & 0x07070707U) | (((~w) & 0x08080808U) * 31U);
                sumi = ggml_cuda_dp4a(static_cast<int>(w), q8[i + 0], sumi);
                w = (vi >> 4) & 0x0f0f0f0fU;
                w = (w & 0x07070707U) | (((~w) & 0x08080808U) * 31U);
                sumi = ggml_cuda_dp4a(static_cast<int>(w), q8[i + 4], sumi);
            }
        }
    } else {
#pragma unroll 1
        for (int h = 0; h < 2; ++h) {
            q4_0_u32x2_t vh;
            __builtin_memcpy(&vh, bq4_0->qs + 8 * h, sizeof(vh));
            const int i0 = 2 * h;
            {
                const uint32_t vi = vh[0];
                uint32_t w = vi & 0x0f0f0f0fU;
                w = (w & 0x07070707U) | (((~w) & 0x08080808U) * 31U);
                sumi = ggml_cuda_dp4a(static_cast<int>(w), q8[i0 + 0], sumi);
                w = (vi >> 4) & 0x0f0f0f0fU;
                w = (w & 0x07070707U) | (((~w) & 0x08080808U) * 31U);
                sumi = ggml_cuda_dp4a(static_cast<int>(w), q8[i0 + 4], sumi);
            }
            {
                const uint32_t vi = vh[1];
                uint32_t w = vi & 0x0f0f0f0fU;
                w = (w & 0x07070707U) | (((~w) & 0x08080808U) * 31U);
                sumi = ggml_cuda_dp4a(static_cast<int>(w), q8[i0 + 1], sumi);
                w = (vi >> 4) & 0x0f0f0f0fU;
                w = (w & 0x07070707U) | (((~w) & 0x08080808U) * 31U);
                sumi = ggml_cuda_dp4a(static_cast<int>(w), q8[i0 + 5], sumi);
            }
        }
    }
    return __half2float(bq4_0->d) * float(sumi) * __low2float(bq8_1->ds);
}
#endif // defined(GGML_USE_HIP)


static __device__ __forceinline__ float vec_dot_q4_1_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int64_t & kbx, const int & iqs) {

    const block_q4_1 * bq4_1 = (const block_q4_1 *) vbq + kbx;

    int v[VDR_Q4_1_Q8_1_MMVQ];
    int u[2*VDR_Q4_1_Q8_1_MMVQ];

#pragma unroll
    for (int i = 0; i < VDR_Q4_1_Q8_1_MMVQ; ++i) {
        v[i]     = get_int_b4(bq4_1->qs, iqs + i);
        u[2*i+0] = get_int_b4(bq8_1->qs, iqs + i);
        u[2*i+1] = get_int_b4(bq8_1->qs, iqs + i + QI4_1);
    }

    return vec_dot_q4_1_q8_1_impl<VDR_Q4_1_Q8_1_MMVQ>(v, u, bq4_1->dm, bq8_1->ds);
}

static __device__ __forceinline__ float vec_dot_q5_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int64_t & kbx, const int & iqs) {

    const block_q5_0 * bq5_0 = (const block_q5_0 *) vbq + kbx;

    int vl[VDR_Q5_0_Q8_1_MMVQ];
    int vh[VDR_Q5_0_Q8_1_MMVQ];
    int  u[2*VDR_Q5_0_Q8_1_MMVQ];

#pragma unroll
    for (int i = 0; i < VDR_Q5_0_Q8_1_MMVQ; ++i) {
        vl[i]    = get_int_b2(bq5_0->qs, iqs + i);
        vh[i]    = get_int_b2(bq5_0->qh, 0) >> (4 * (iqs + i));
        u[2*i+0] = get_int_b4(bq8_1->qs, iqs + i);
        u[2*i+1] = get_int_b4(bq8_1->qs, iqs + i + QI5_0);
    }

    return vec_dot_q5_0_q8_1_impl<VDR_Q5_0_Q8_1_MMVQ>(vl, vh, u, bq5_0->d, bq8_1->ds);
}

static __device__ __forceinline__ float vec_dot_q5_1_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int64_t & kbx, const int & iqs) {

    const block_q5_1 * bq5_1 = (const block_q5_1 *) vbq + kbx;

    int vl[VDR_Q5_1_Q8_1_MMVQ];
    int vh[VDR_Q5_1_Q8_1_MMVQ];
    int  u[2*VDR_Q5_1_Q8_1_MMVQ];

#pragma unroll
    for (int i = 0; i < VDR_Q5_1_Q8_1_MMVQ; ++i) {
        vl[i]    = get_int_b4(bq5_1->qs, iqs + i);
        vh[i]    = get_int_b4(bq5_1->qh, 0) >> (4 * (iqs + i));
        u[2*i+0] = get_int_b4(bq8_1->qs, iqs + i);
        u[2*i+1] = get_int_b4(bq8_1->qs, iqs + i + QI5_1);
    }

    return vec_dot_q5_1_q8_1_impl<VDR_Q5_1_Q8_1_MMVQ>(vl, vh, u, bq5_1->dm, bq8_1->ds);
}

static __device__ __forceinline__ float vec_dot_q8_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int64_t & kbx, const int & iqs) {

    const block_q8_0 * bq8_0 = (const block_q8_0 *) vbq + kbx;

    int v[VDR_Q8_0_Q8_1_MMVQ];
    int u[VDR_Q8_0_Q8_1_MMVQ];

#pragma unroll
    for (int i = 0; i < VDR_Q8_0_Q8_1_MMVQ; ++i) {
        v[i] = get_int_b2(bq8_0->qs, iqs + i);
        u[i] = get_int_b4(bq8_1->qs, iqs + i);
    }

    return vec_dot_q8_0_q8_1_impl<float, VDR_Q8_0_Q8_1_MMVQ>(v, u, bq8_0->d, __low2half(bq8_1->ds));
}

static __device__ __forceinline__ float vec_dot_q2_K_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int64_t & kbx, const int & iqs) {

    const block_q2_K * bq2_K = (const block_q2_K *) vbq + kbx;

    const int bq8_offset = QR2_K * (iqs / QI8_1);
    const int scale_offset = iqs - iqs % QI8_1 + (iqs % QI8_1) / (QI8_1/2);

    const uint8_t * scales = bq2_K->scales + scale_offset;

    const int v = get_int_b4(bq2_K->qs, iqs);
    int    u[QR2_K];
    float d8[QR2_K];

#pragma unroll
    for (int i = 0; i < QR2_K; ++ i) {
        u[i]  = get_int_b4(bq8_1[bq8_offset + i].qs, iqs % QI8_1);
        d8[i] = __low2float(bq8_1[bq8_offset + i].ds);
    }

    return vec_dot_q2_K_q8_1_impl_mmvq(v, u, scales, bq2_K->dm, d8);
}

static __device__ __forceinline__ float vec_dot_q3_K_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int64_t & kbx, const int & iqs) {

    const block_q3_K * bq3_K = (const block_q3_K *) vbq + kbx;

    const int bq8_offset = QR3_K * (iqs / (QI3_K/2));
    const int scale_offset = iqs - iqs % QI8_1 + (iqs % QI8_1) / (QI8_1/2);

    const float d = bq3_K->d;

    const int vl = get_int_b2(bq3_K->qs, iqs);

    // invert the mask with ~ so that a 0/1 results in 4/0 being subtracted
    const int vh = ~get_int_b2(bq3_K->hmask, iqs % (QI3_K/2)) >> bq8_offset;

    int    u[QR3_K];
    float d8[QR3_K];

#pragma unroll
    for (int i = 0; i < QR3_K; ++i) {
        u[i]  = get_int_b4(bq8_1[bq8_offset + i].qs, iqs % QI8_1);
        d8[i] = __low2float(bq8_1[bq8_offset + i].ds);
    }

    return vec_dot_q3_K_q8_1_impl_mmvq(vl, vh, u, bq3_K->scales, scale_offset, d, d8);
}

static __device__ __forceinline__ float vec_dot_q4_K_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int64_t & kbx, const int & iqs) {

    const block_q4_K * bq4_K = (const block_q4_K *) vbq + kbx;

    int    v[2];
    int    u[2*QR4_K];

    // iqs is in 0,2..30. bq8_offset = iqs/4 -> bq8_offset = 0, 2, 4, 6
    const int bq8_offset = QR4_K * ((iqs/2) / (QI8_1/2));

    // iqs = 0....3 -> bq8_offset = 0, want q4_offset = 0, 4, 8, 12
    // iqs = 4....7 -> bq8_offset = 2, want q4_offset = 32, 36, 40, 44
    // iqs = 8...11 -> bq8_offset = 4, want q4_offset = 64, 68, 72, 76
    // iqs = 12..15 -> bq8_offset = 6, want q4_offset = 96, 100, 104, 108

    const int * q4 = (const int *)(bq4_K->qs + 16 * bq8_offset + 4 * ((iqs/2)%4));
    v[0] = q4[0];
    v[1] = q4[4];

    const uint16_t * scales = (const uint16_t *)bq4_K->scales;
    const int j = bq8_offset/2;
    const uint8_t * sc;
#if defined(GGML_USE_HIP)
    uint32_t aux = 0;
#if defined(__gfx90a__)
    if ((threadIdx.x & 3) == 0) {
#endif
        const int is = j & 1;
        const uint32_t s0 = scales[is + 0];
        const uint32_t s1 = scales[is + 2];
        const uint32_t s2 = scales[is + 4];
        const uint32_t s01 = __builtin_amdgcn_perm(s1, s0, 0x05040100);
        const uint32_t aux_low = s01 & 0x3f3f3f3f;
        const uint32_t aux_high = (__builtin_amdgcn_perm(s2 >> 4, s2, 0x05040100) & 0x0f0f0f0f) |
                                  ((s01 & 0xc0c0c0c0) >> 2);
        aux = j < 2 ? aux_low : aux_high;
#if defined(__gfx90a__)
    }
    aux = __builtin_amdgcn_mov_dpp(aux, 0x00, 0xf, 0xf, false); // quad_perm:[0,0,0,0]
#endif
    sc = (const uint8_t *)&aux;
#else
    uint16_t aux[2];
    if (j < 2) {
        aux[0] = scales[j+0] & 0x3f3f;
        aux[1] = scales[j+2] & 0x3f3f;
    } else {
        aux[0] = ((scales[j+2] >> 0) & 0x0f0f) | ((scales[j-2] & 0xc0c0) >> 2);
        aux[1] = ((scales[j+2] >> 4) & 0x0f0f) | ((scales[j-0] & 0xc0c0) >> 2);
    }
    sc = (const uint8_t *)aux;
#endif
    const uint8_t * m  = sc + 2;
    const bool sum_lane = iqs % QI8_1 == 0;

    for (int i = 0; i < QR4_K; ++i) {
        const block_q8_1 * bq8i = bq8_1 + bq8_offset + i;

        const int * q8 = (const int *)bq8i->qs + ((iqs/2)%4);
        u[2*i+0] = q8[0];
        u[2*i+1] = q8[4];
    }

    return vec_dot_q4_K_q8_1_impl_vmmq(v, u, sc, m, bq4_K->dm, bq8_1 + bq8_offset, sum_lane);
}

static __device__ __forceinline__ float vec_dot_q5_K_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int64_t & kbx, const int & iqs) {

    const block_q5_K * bq5_K = (const block_q5_K *) vbq + kbx;

    int   vl[2];
    int   vh[2];
    int    u[2*QR5_K];
    float d8[QR5_K];

    const int bq8_offset = QR5_K * ((iqs/2) / (QI8_1/2));
    const int * ql = (const int *)(bq5_K->qs + 16 * bq8_offset + 4 * ((iqs/2)%4));
    const int * qh = (const int *)(bq5_K->qh + 4 * ((iqs/2)%4));

    vl[0] = ql[0];
    vl[1] = ql[4];

    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;

    const uint16_t * scales = (const uint16_t *)bq5_K->scales;
    uint16_t aux[2];
    const int j = bq8_offset/2;
    if (j < 2) {
        aux[0] = scales[j+0] & 0x3f3f;
        aux[1] = scales[j+2] & 0x3f3f;
    } else {
        aux[0] = ((scales[j+2] >> 0) & 0x0f0f) | ((scales[j-2] & 0xc0c0) >> 2);
        aux[1] = ((scales[j+2] >> 4) & 0x0f0f) | ((scales[j-0] & 0xc0c0) >> 2);
    }
    const uint8_t * sc = (const uint8_t *)aux;
    const uint8_t * m  = sc + 2;

#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const block_q8_1 * bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);

        const int * q8 = (const int *)bq8i->qs + ((iqs/2)%4);
        u[2*i+0] = q8[0];
        u[2*i+1] = q8[4];
    }

    return vec_dot_q5_K_q8_1_impl_vmmq(vl, vh, u, sc, m, bq5_K->dm, d8);
}

#if defined(__gfx90a__)
struct q6_K_weight {
    int vi0, vi1, sc0, sc1;
    float d;
};

static __device__ __forceinline__ q6_K_weight load_q6_K_weight(const block_q6_K * bq6_K, int iqs) {
    const int scale_offset = (QI6_K/4) * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/8);
    const int vh_shift = 2 * ((iqs % (QI6_K/2)) / (QI6_K/4));

    const int ql = get_int_b2(bq6_K->ql, iqs);
    const int qh = get_int_b2(
        bq6_K->qh, (QI6_K/4) * (iqs / (QI6_K/2)) + iqs % (QI6_K/4)) >> vh_shift;

    const int vil0 = (ql >> 0) & 0x0F0F0F0F;
    const int vih0 = ((qh >> 0) << 4) & 0x30303030;
    const int vi0  = int((uint32_t(vil0 | vih0) << 2) ^ 0x80808080u);
    const int vil1 = (ql >> 4) & 0x0F0F0F0F;
    const int vih1 = ((qh >> 4) << 4) & 0x30303030;
    const int vi1  = int((uint32_t(vil1 | vih1) << 2) ^ 0x80808080u);
    return {vi0, vi1, bq6_K->scales[scale_offset], bq6_K->scales[scale_offset + 4], 0.25f * __half2float(bq6_K->d)};
}

static __device__ __forceinline__ float dot_q6_K_weight(const q6_K_weight & w, const block_q8_1 * bq8_1, int iqs) {
    const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/4);
    const int u0   = get_int_b4(bq8_1[bq8_offset].qs, iqs % QI8_1);
    const int dot0 = ggml_cuda_dp4a(w.vi0, u0, 0);

    const int u1   = get_int_b4(bq8_1[bq8_offset + 2].qs, iqs % QI8_1);
    const int dot1 = ggml_cuda_dp4a(w.vi1, u1, 0);

    using floatx2_t = __attribute__((ext_vector_type(2))) float;
    const floatx2_t d8_packed = {
        __low2float(bq8_1[bq8_offset].ds), __low2float(bq8_1[bq8_offset + 2].ds)};
    const floatx2_t dot_packed = {
        float(dot0 * w.sc0), float(dot1 * w.sc1)};
    floatx2_t sumf = {0.0f, 0.0f};
    sumf = __builtin_elementwise_fma(d8_packed, dot_packed, sumf);

    return w.d * (sumf[0] + sumf[1]);
}
#endif

static __device__ __forceinline__ float vec_dot_q6_K_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int64_t & kbx, const int & iqs) {

    const block_q6_K * bq6_K = (const block_q6_K *) vbq + kbx;

#if defined(__gfx90a__)
    return dot_q6_K_weight(load_q6_K_weight(bq6_K, iqs), bq8_1, iqs);
#else
    const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/4);
    const int scale_offset = (QI6_K/4) * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/8);
    const int vh_shift = 2 * ((iqs % (QI6_K/2)) / (QI6_K/4));

    float sumf;
    {
        const int ql  = get_int_b2(bq6_K->ql, iqs);
        const int qh  = get_int_b2(bq6_K->qh, (QI6_K/4) * (iqs / (QI6_K/2)) + iqs % (QI6_K/4)) >> vh_shift;
        const int vil = (ql >> 0) & 0x0F0F0F0F;
        const int vih = ((qh >> 0) << 4) & 0x30303030;
        const int vi  = __vsubss4((vil | vih), 0x20202020);
        const int u   = get_int_b4(bq8_1[bq8_offset].qs, iqs % QI8_1);
        const int dot = ggml_cuda_dp4a(vi, u, 0);

        sumf = __low2float(bq8_1[bq8_offset].ds) * (dot * bq6_K->scales[scale_offset]);
    }
    {
        const int ql  = get_int_b2(bq6_K->ql, iqs);
        const int qh  = get_int_b2(bq6_K->qh, (QI6_K/4) * (iqs / (QI6_K/2)) + iqs % (QI6_K/4)) >> vh_shift;
        const int vil = (ql >> 4) & 0x0F0F0F0F;
        const int vih = ((qh >> 4) << 4) & 0x30303030;
        const int vi  = __vsubss4((vil | vih), 0x20202020);
        const int u   = get_int_b4(bq8_1[bq8_offset + 2].qs, iqs % QI8_1);
        const int dot = ggml_cuda_dp4a(vi, u, 0);

        sumf += __low2float(bq8_1[bq8_offset + 2].ds) * (dot * bq6_K->scales[scale_offset + 4]);
    }

    const float d = bq6_K->d;
    return d * sumf;
#endif
}

#if defined(GGML_USE_HIP)
// EVL-02 Fix 3a: Branchless 6-op 2's-complement byte negation for IQ2_XXS / IQ2_XS / IQ2_S /
// IQ3_XXS / IQ3_S grid words on HIP. Every byte in all 5 grids is strictly non-zero in [1..62]
// (iq2* in {8,25,43}, iq3xxs in {4..62}, iq3s in {1..15}), so for any negated byte:
//   (g_byte ^ 0xFF) + 1 <= 0xFF with ZERO cross-byte carry.
// Replaces HIP's software-emulated __vcmpne4 + __vsub4 (~250 VALU ops per 32 weights) and cuts
// gfx90a VGPR pressure from ~128 -> ~55 VGPR (4 -> 8 waves/SIMD occupancy!).
// s4: 4 sign bits in [0..15] (bit k == 1 negates byte k of grid_u).
static __device__ __forceinline__ int iq_apply_signs_hip(const uint32_t grid_u, const uint32_t s4) {
    const uint32_t s_bits = static_cast<uint32_t>(__umul24(s4, 0x00204081u)) & 0x01010101u;
    const uint32_t s_mask = (s_bits << 8) - s_bits;
    return static_cast<int>((grid_u ^ s_mask) + s_bits);
}

static __device__ __forceinline__ int iq3s_apply_signs_hip(const uint32_t grid_u, const uint32_t s4) {
    return iq_apply_signs_hip(grid_u, s4);
}

// Unpack 7-bit ksign byte into 8-bit sign mask matching unpack_ksigns(uint8_t v):
// bit 7 = parity(bits 0..6), bits 0..3 negate grid_pos.x, bits 4..7 negate grid_pos.y.
static __device__ __forceinline__ uint32_t iq_unpack_ksigns_8b_hip(const uint8_t v) {
    return static_cast<uint32_t>(v) ^ ((static_cast<uint32_t>(__popc(v)) & 1u) << 7);
}
#endif // defined(GGML_USE_HIP)

#define VDR_IQ2_XXS_Q8_1_MMVQ 2
#define VDR_IQ2_XXS_Q8_1_MMQ  2

template <int c_hip_unroll = 2>
static __device__ __forceinline__ float vec_dot_iq2_xxs_q8_1_grid(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int64_t & kbx, const int & iqs,
    const uint2 * __restrict__ grid) {

    const block_iq2_xxs * bq2 = (const block_iq2_xxs *) vbq + kbx;

#if defined(GGML_USE_HIP)
    using iq2_u32x2_t = __attribute__((ext_vector_type(2))) uint32_t;
    iq2_u32x2_t packed;
    __builtin_memcpy(&packed, ((const uint8_t *) bq2->qs) + 4 * iqs, sizeof(packed));
    const uint32_t q2    = packed[0];
    const uint32_t aux32 = packed[1];
#else
    const int q2 = get_int_b2(bq2->qs, iqs);
    const uint8_t * aux8 = (const uint8_t *) &q2;
    const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
#endif

    int sumi = 0;
#if defined(GGML_USE_HIP)
#pragma unroll c_hip_unroll
#else
#pragma unroll
#endif
    for (int k0 = 0; k0 < 8; k0 += 2) {
#if defined(GGML_USE_HIP)
        const uint2 grid_pos = grid[(q2 >> (4 * k0)) & 0xFFu];
        const uint32_t s8 = iq_unpack_ksigns_8b_hip(static_cast<uint8_t>(aux32 >> (7 * k0 / 2)));
        const int grid0 = iq_apply_signs_hip(grid_pos.x, s8 & 0x0Fu);
        const int u0 = get_int_b4(bq8_1[iqs/2].qs, k0 + 0);
        sumi = ggml_cuda_dp4a(grid0, u0, sumi);

        const int grid1 = iq_apply_signs_hip(grid_pos.y, (s8 >> 4) & 0x0Fu);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, k0 + 1);
        sumi = ggml_cuda_dp4a(grid1, u1, sumi);
#else
        const uint2 grid_pos = grid[aux8[k0/2]];
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));

        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid0 = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs/2].qs, k0 + 0);
        sumi = ggml_cuda_dp4a(grid0, u0, sumi);

        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid1 = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, k0 + 1);
        sumi = ggml_cuda_dp4a(grid1, u1, sumi);
#endif
    }

    const int ls = aux32 >> 27 | 1; // (scale * 2 + 1)
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs/2].ds);
    return d * (float(sumi * ls) * 0.125f);
}

static __device__ __forceinline__ float vec_dot_iq2_xxs_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int64_t & kbx, const int & iqs) {
    return vec_dot_iq2_xxs_q8_1_grid<1>(vbq, bq8_1, kbx, iqs, (const uint2 *) iq2xxs_grid);
}

#define VDR_IQ2_XS_Q8_1_MMVQ 2
#define VDR_IQ2_XS_Q8_1_MMQ  2

static __device__ __forceinline__ float vec_dot_iq2_xs_q8_1_grid(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int64_t & kbx, const int & iqs,
    const uint2 * __restrict__ grid) {

    const block_iq2_xs * bq2 = (const block_iq2_xs *) vbq + kbx;

#if defined(GGML_USE_HIP)
    using iq2xs_u32x2_t = __attribute__((ext_vector_type(2))) uint32_t;
    iq2xs_u32x2_t q2_packed;
    __builtin_memcpy(&q2_packed, ((const uint8_t *) bq2->qs) + 4 * iqs, sizeof(q2_packed));
    const uint16_t * q2 = (const uint16_t *) &q2_packed;
#else
    const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
    const uint16_t * q2 = (const uint16_t *) &q2_packed;
#endif
    const int ls0 = bq2->scales[iqs/2] & 0x0F;
    const int ls1 = bq2->scales[iqs/2] >> 4;

    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = grid[q2[l0/2] & 0x1FF];
#if defined(GGML_USE_HIP)
        const uint32_t s8 = iq_unpack_ksigns_8b_hip(static_cast<uint8_t>(q2[l0/2] >> 9));
        const int grid_l = iq_apply_signs_hip(grid_pos.x, s8 & 0x0Fu);
        const int grid_h = iq_apply_signs_hip(grid_pos.y, (s8 >> 4) & 0x0Fu);
#else
        const uint32_t signs = unpack_ksigns(q2[l0/2] >> 9);

        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);

        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
#endif
        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);

        if (l0 < 4) {
            sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
            sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
            sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
        }
    }
    const float sumi = float(sumi0*(2*ls0 + 1) + sumi1*(2*ls1 + 1)) * 0.125f;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

static __device__ __forceinline__ float vec_dot_iq2_xs_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int64_t & kbx, const int & iqs) {

    const block_iq2_xs * bq2 = (const block_iq2_xs *) vbq + kbx;

    const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
    const uint16_t * q2 = (const uint16_t *) &q2_packed;
    const int ls0 = bq2->scales[iqs/2] & 0x0F;
    const int ls1 = bq2->scales[iqs/2] >> 4;

    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = ((const uint2*)iq2xs_grid)[q2[l0/2] & 0x1FF];
        const uint32_t signs = unpack_ksigns(q2[l0/2] >> 9);

        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);

        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);

        if (l0 < 4) {
            sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
            sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
            sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
        }
    }
    const float sumi = float(sumi0*(2*ls0 + 1) + sumi1*(2*ls1 + 1)) * 0.125f;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

#define VDR_IQ2_S_Q8_1_MMVQ 2
#define VDR_IQ2_S_Q8_1_MMQ  2

static __device__ __forceinline__ float vec_dot_iq2_s_q8_1_grid(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int64_t & kbx, const int & iqs,
    const uint2 * __restrict__ grid) {

    const block_iq2_s * bq2 = (const block_iq2_s *) vbq + kbx;

#if defined(GGML_USE_HIP)
    uint32_t qs_packed;
    __builtin_memcpy(&qs_packed, ((const uint8_t *) bq2->qs) + 4 * (iqs/2), sizeof(qs_packed));

    const uint32_t qh = bq2->qh[iqs/2];

    uint32_t signs_packed_32;
    __builtin_memcpy(&signs_packed_32, ((const uint8_t *) bq2->qs) + 4 * (QK_K/32 + iqs/2), sizeof(signs_packed_32));
#else
    const int       qs_packed = get_int_b2(bq2->qs, iqs/2);
    const uint8_t * qs        = (const uint8_t *) &qs_packed;

    const int qh = bq2->qh[iqs/2];

    const int       signs_packed_32 = get_int_b2(bq2->qs, QK_K/32 + iqs/2);
    const uint8_t * signs_packed_8  = (const uint8_t *) &signs_packed_32;
#endif

    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
#if defined(GGML_USE_HIP)
        const uint32_t q_byte   = (qs_packed >> (4 * l0)) & 0xFFu;
        const uint2    grid_pos = grid[q_byte | ((qh << (8 - l0)) & 0x300u)];
        const uint32_t s0 = (signs_packed_32 >> (4 * l0 + 0)) & 0x0Fu;
        const uint32_t s1 = (signs_packed_32 >> (4 * l0 + 4)) & 0x0Fu;
        const int grid_l = iq_apply_signs_hip(grid_pos.x, s0);
        const int grid_h = iq_apply_signs_hip(grid_pos.y, s1);
#else
        const uint2 grid_pos = grid[qs[l0/2] | ((qh << (8 - l0)) & 0x300)];
        const int signs0 = __vcmpne4(((signs_packed_8[l0/2] & 0x03) << 7) | ((signs_packed_8[l0/2] & 0x0C) << 21), 0x00000000);
        const int signs1 = __vcmpne4(((signs_packed_8[l0/2] & 0x30) << 3) | ((signs_packed_8[l0/2] & 0xC0) << 17), 0x00000000);

        const int grid_l = __vsub4(static_cast<int>(grid_pos.x) ^ signs0, signs0);
        const int grid_h = __vsub4(static_cast<int>(grid_pos.y) ^ signs1, signs1);
#endif

        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);

        if (l0 < 4) {
            sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
            sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
            sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
        }
    }
    const uint8_t sc = bq2->scales[iqs/2];
    const int ls0 = sc & 0x0F;
    const int ls1 = sc >> 4;
    const float sumi = float(sumi0*(2*ls0 + 1) + sumi1*(2*ls1 + 1)) * 0.125f;

    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

static __device__ __forceinline__ float vec_dot_iq2_s_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int64_t & kbx, const int & iqs) {

    const block_iq2_s * bq2 = (const block_iq2_s *) vbq + kbx;

    const int       qs_packed = get_int_b2(bq2->qs, iqs/2);
    const uint8_t * qs        = (const uint8_t *) &qs_packed;

    const int qh = bq2->qh[iqs/2];

    const int       signs_packed_32 = get_int_b2(bq2->qs, QK_K/32 + iqs/2);
    const uint8_t * signs_packed_8  = (const uint8_t *) &signs_packed_32;

    const int ls0 = bq2->scales[iqs/2] & 0x0F;
    const int ls1 = bq2->scales[iqs/2] >> 4;

    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int * grid_pos = (const int *)(iq2s_grid + (qs[l0/2] | ((qh << (8-l0)) & 0x300)));

        const int signs0 = __vcmpne4(((signs_packed_8[l0/2] & 0x03) << 7) | ((signs_packed_8[l0/2] & 0x0C) << 21), 0x00000000);
        const int signs1 = __vcmpne4(((signs_packed_8[l0/2] & 0x30) << 3) | ((signs_packed_8[l0/2] & 0xC0) << 17), 0x00000000);

        const int grid_l = __vsub4(grid_pos[0] ^ signs0, signs0);
        const int grid_h = __vsub4(grid_pos[1] ^ signs1, signs1);

        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);

        if (l0 < 4) {
            sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
            sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
            sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
        }
    }
    const float sumi = float(sumi0*(2*ls0 + 1) + sumi1*(2*ls1 + 1)) * 0.125f;

    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

#define VDR_IQ3_XXS_Q8_1_MMVQ 2
#define VDR_IQ3_XXS_Q8_1_MMQ  2

static __device__ __forceinline__ float vec_dot_iq3_xxs_q8_1_grid(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int64_t & kbx, const int & iqs,
    const uint32_t * __restrict__ grid) {

    const block_iq3_xxs * bq3 = (const block_iq3_xxs *) vbq + kbx;

#if defined(GGML_USE_HIP)
    using iq3xxs_u32x2_t = __attribute__((ext_vector_type(2))) uint32_t;
    iq3xxs_u32x2_t q3_packed;
    __builtin_memcpy(&q3_packed, ((const uint8_t *) bq3->qs) + 4 * iqs, sizeof(q3_packed));
    const uint8_t * q3 = (const uint8_t *) &q3_packed;
    uint32_t aux32;
    __builtin_memcpy(&aux32, ((const uint8_t *) bq3->qs) + 4 * (QK_K/16 + iqs/2), sizeof(aux32));
#else
    const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs+1));
    const uint8_t * q3 = (const uint8_t *) &q3_packed;
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K/16 + iqs/2);
#endif

    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint32_t g0 = grid[q3[l0 + 0]];
        const uint32_t g1 = grid[q3[l0 + 1]];
#if defined(GGML_USE_HIP)
        const uint32_t s8 = iq_unpack_ksigns_8b_hip(static_cast<uint8_t>(aux32 >> (7 * l0 / 2)));
        const int grid_l = iq_apply_signs_hip(g0, s8 & 0x0Fu);
        const int grid_h = iq_apply_signs_hip(g1, (s8 >> 4) & 0x0Fu);
#else
        const uint32_t signs = unpack_ksigns(aux32 >> (7*l0/2));

        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid_l = __vsub4(static_cast<int>(g0) ^ signs0, signs0);

        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid_h = __vsub4(static_cast<int>(g1) ^ signs1, signs1);
#endif

        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);

        sumi = ggml_cuda_dp4a(grid_l, u0, sumi);
        sumi = ggml_cuda_dp4a(grid_h, u1, sumi);
    }

    const int ls = aux32 >> 28;
    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs/2].ds);
    return d * (float(sumi * (2*ls + 1)) * 0.25f);
}

static __device__ __forceinline__ float vec_dot_iq3_xxs_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int64_t & kbx, const int & iqs) {
    return vec_dot_iq3_xxs_q8_1_grid(vbq, bq8_1, kbx, iqs, iq3xxs_grid);
}

#define VDR_IQ3_S_Q8_1_MMVQ 2
#define VDR_IQ3_S_Q8_1_MMQ  2

static __device__ __forceinline__ float vec_dot_iq3_s_q8_1_grid(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int64_t & kbx, const int & iqs,
    const uint32_t * __restrict__ grid) {

    const block_iq3_s * bq3 = (const block_iq3_s *) vbq + kbx;

#if defined(GGML_USE_HIP)
    using iq3s_u32x2_t = __attribute__((ext_vector_type(2))) uint32_t;
    iq3s_u32x2_t qs_packed;
    __builtin_memcpy(&qs_packed, bq3->qs + 4 * iqs, sizeof(qs_packed));
    const uint8_t * qs = (const uint8_t *) &qs_packed;

    const int qh = bq3->qh[iqs/2];

    uint32_t signs_packed_32;
    __builtin_memcpy(&signs_packed_32, bq3->signs + 4 * (iqs/2), sizeof(signs_packed_32));
#else
    const int2      qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t * qs        = (const uint8_t *) &qs_packed;

    const int qh = bq3->qh[iqs/2];

    const int       signs_packed_32 = get_int_b2(bq3->signs, iqs/2);
    const uint8_t * signs_packed_8  = (const uint8_t *) &signs_packed_32;
#endif

    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint32_t g0 = grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
        const uint32_t g1 = grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];

#if defined(GGML_USE_HIP)
        const uint32_t s0 = (signs_packed_32 >> (4 * l0 + 0)) & 0x0Fu;
        const uint32_t s1 = (signs_packed_32 >> (4 * l0 + 4)) & 0x0Fu;
        const int grid_l = iq3s_apply_signs_hip(g0, s0);
        const int grid_h = iq3s_apply_signs_hip(g1, s1);
#else
        const int signs0 = __vcmpne4(((signs_packed_8[l0/2] & 0x03) << 7) | ((signs_packed_8[l0/2] & 0x0C) << 21), 0x00000000);
        const int signs1 = __vcmpne4(((signs_packed_8[l0/2] & 0x30) << 3) | ((signs_packed_8[l0/2] & 0xC0) << 17), 0x00000000);

        const int grid_l = __vsub4(static_cast<int>(g0) ^ signs0, signs0);
        const int grid_h = __vsub4(static_cast<int>(g1) ^ signs1, signs1);
#endif

        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);

        sumi = ggml_cuda_dp4a(grid_l, u0, sumi);
        sumi = ggml_cuda_dp4a(grid_h, u1, sumi);
    }

    sumi *= 1 + 2*((bq3->scales[iqs/4] >> ((iqs << 1) & 0x04)) & 0x0F);

    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

static __device__ __forceinline__ float vec_dot_iq3_s_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int64_t & kbx, const int & iqs) {
    return vec_dot_iq3_s_q8_1_grid(vbq, bq8_1, kbx, iqs, iq3s_grid);
}

#define VDR_IQ1_S_Q8_1_MMVQ 1
#define VDR_IQ1_S_Q8_1_MMQ  1

static __device__ __forceinline__ float vec_dot_iq1_s_q8_1_grid(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int64_t & kbx, const int & iqs,
    const uint32_t * __restrict__ grid_tbl) {
    const block_iq1_s * bq1 = (const block_iq1_s *) vbq + kbx;

#if defined(GGML_USE_HIP)
    uint32_t qs_packed;
    __builtin_memcpy(&qs_packed, ((const uint8_t *) bq1->qs) + 4 * iqs, sizeof(qs_packed));
    const uint8_t * qs = (const uint8_t *) &qs_packed;
#else
    const int       qs_packed = get_int_b2(bq1->qs, iqs);
    const uint8_t * qs        = (const uint8_t *) &qs_packed;
#endif

    const int qh = bq1->qh[iqs];

    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int grid = static_cast<int>(grid_tbl[qs[l0/2] | (((qh >> 3*(l0/2)) & 0x07) << 8)]);

        const int grid0 = (grid >> 0) & 0x0F0F0F0F;
        const int grid1 = (grid >> 4) & 0x0F0F0F0F;

        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);

        sumi = ggml_cuda_dp4a(grid0, u0, sumi);
        sumi = ggml_cuda_dp4a(grid1, u1, sumi);
    }

    const float  d1q   = __half2float(bq1->d) * (((qh >> 11) & 0x0E) + 1);
    const float  delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f*IQ1S_DELTA/0x8000);
    const float2 ds    = __half22float2(bq8_1[iqs].ds);
    return d1q * (ds.x*sumi + ds.y*delta);
}

static __device__ __forceinline__ float vec_dot_iq1_s_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int64_t & kbx, const int & iqs) {
    return vec_dot_iq1_s_q8_1_grid(vbq, bq8_1, kbx, iqs, iq1s_grid_gpu);
}

#define VDR_IQ1_M_Q8_1_MMVQ 1
#define VDR_IQ1_M_Q8_1_MMQ  1

static __device__ __forceinline__ float vec_dot_iq1_m_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int64_t & kbx, const int & iqs) {

    const block_iq1_m * bq1 = (const block_iq1_m *) vbq + kbx;

    const int       qs_packed = get_int_b4(bq1->qs, iqs);
    const uint8_t * qs        = (const uint8_t *) &qs_packed;

    int   sumi[2] = {0};
    float sumf[2] = {0.0f};
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int qhl = bq1->qh[2*iqs + l0/4] >> (4 * ((l0/2) % 2));

        const int grid = iq1s_grid_gpu[qs[l0/2] | ((qhl & 0x07) << 8)];

        const int grid0 = (grid >> 0) & 0x0F0F0F0F;
        const int grid1 = (grid >> 4) & 0x0F0F0F0F;

        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);

        sumi[l0/4] = ggml_cuda_dp4a(grid0, u0, sumi[l0/4]);
        sumi[l0/4] = ggml_cuda_dp4a(grid1, u1, sumi[l0/4]);

        const float delta = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f*IQ1M_DELTA/0x08);
        int sumy = 0;
        sumy = ggml_cuda_dp4a(u0, 0x01010101, sumy);
        sumy = ggml_cuda_dp4a(u1, 0x01010101, sumy);
        sumf[l0/4] += delta*sumy;
    }

    const uint16_t * sc = (const uint16_t *) bq1->scales;

    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
    const float d = __half2float(scale.f16) * __low2float(bq8_1[iqs].ds);

    const int tmp = sc[iqs/2] >> (6*(iqs%2));
    const int sc0 = 2*((tmp >> 0) & 0x07) + 1;
    const int sc1 = 2*((tmp >> 3) & 0x07) + 1;
    return d * ((sumi[0] + sumf[0]) * sc0 + (sumi[1] + sumf[1]) * sc1);
}

#define VDR_IQ4_NL_Q8_1_MMVQ 2
#define VDR_IQ4_NL_Q8_1_MMQ  4

static __device__ __forceinline__ float vec_dot_iq4_nl_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int64_t & kbx, const int & iqs) {

    const block_iq4_nl * bq4 = (const block_iq4_nl *) vbq + kbx;

    const int * q8 = (const int *) bq8_1->qs + iqs;

    int sumi = 0;
#if defined(GGML_USE_HIP)
#pragma unroll
    for (int l = 0; l < VDR_Q4_0_Q8_1_MMVQ; ++l) {
        uint32_t aux_q4;
        __builtin_memcpy(&aux_q4, bq4->qs + 4 * (iqs + l), sizeof(aux_q4));
        const int2 v = get_int_from_table_16(static_cast<int>(aux_q4), kvalues_iq4nl);

        sumi = ggml_cuda_dp4a(v.x, q8[l + 0], sumi);
        sumi = ggml_cuda_dp4a(v.y, q8[l + 4], sumi);
    }
#else
#pragma unroll
    for (int l = 0; l < VDR_Q4_0_Q8_1_MMVQ; ++l) {
        const int aux_q4 = get_int_b2(bq4->qs, iqs + l);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);

        sumi = ggml_cuda_dp4a(v.x, q8[l + 0], sumi);
        sumi = ggml_cuda_dp4a(v.y, q8[l + 4], sumi);
    }
#endif

    const float d = __half2float(bq4->d) * __low2float(bq8_1->ds);
    return d * sumi;
}

#if defined(GGML_USE_HIP)
// Full-block VDR=4 IQ4_NL dot product for CDNA2 warp-per-row low-quant MMVQ (Occ=8 on gfx90a):
// loads all 16 weight bytes in one unaligned 128-bit global_load_dwordx4 + 1x f16 scale,
// eliminating duplicate d/ds reads and replacing 8x global_load_ushort per block.
static __device__ __forceinline__ float vec_dot_iq4_nl_q8_1_vdr4(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int64_t & kbx) {

    const block_iq4_nl * bq4 = (const block_iq4_nl *) vbq + kbx;
    const int * q8 = (const int *) bq8_1->qs;

    static_assert(QI4_NL == 4, "QI4_NL must equal 4 for 16B load");
    using iq4nl_u32x4_t = __attribute__((ext_vector_type(4))) uint32_t;
    iq4nl_u32x4_t aux_q4;
    __builtin_memcpy(&aux_q4, bq4->qs, sizeof(aux_q4));

    int sumi = 0;
#pragma unroll
    for (int l = 0; l < QI4_NL; ++l) {
        const int2 v = get_int_from_table_16(static_cast<int>(aux_q4[l]), kvalues_iq4nl);

        sumi = ggml_cuda_dp4a(v.x, q8[l + 0], sumi);
        sumi = ggml_cuda_dp4a(v.y, q8[l + 4], sumi);
    }

    const float d = __half2float(bq4->d) * __low2float(bq8_1->ds);
    return d * sumi;
}
#endif // defined(GGML_USE_HIP)

#define VDR_IQ4_XS_Q8_1_MMVQ 4
#define VDR_IQ4_XS_Q8_1_MMQ  4

static __device__ __forceinline__ float vec_dot_iq4_xs_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int64_t & kbx, const int & iqs) {

    const block_iq4_xs * bq4 = (const block_iq4_xs *) vbq + kbx;

    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = get_int_b4(bq4->qs, iqs + j);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);

        const int u0 = get_int_b4(bq8_1[iqs/4].qs, j + 0);
        const int u1 = get_int_b4(bq8_1[iqs/4].qs, j + 4);

        sumi = ggml_cuda_dp4a(v.x, u0, sumi);
        sumi = ggml_cuda_dp4a(v.y, u1, sumi);
    }

    const int ls = ((bq4->scales_l[iqs/8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs/2)) & 0x03) << 4);
    sumi *= ls - 32;

    const float d = __half2float(bq4->d) * __low2float(bq8_1[iqs/4].ds);
    return d * sumi;
}
