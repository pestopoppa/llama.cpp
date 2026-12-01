#pragma once

// c27r6-wave9: CUDA-CPY-STRIDED-TRANSPOSE-AND-GETROWS-SMALLROW
// Host-testable dispatch planners for:
//   1. Strided 2D transpose eligibility in ggml/src/ggml-cuda/cpy.cu
//   2. Small-row (ne00 <= 64) multi-row-per-block + float4 packing in ggml/src/ggml-cuda/getrows.cu

#include <cstddef>
#include <cstdint>

namespace ggml_wave9_cpy_getrows_detail {

// Returns true when src0 -> src1 can be executed by cpy_scalar_transpose<T> with
// strided nb00 (>= ne01 * elem_sz) and strided nb02 (>= ne00 * ne01 * elem_sz).
// Preserves exact existing behavior when nb00 == ne01 * elem_sz and nb02 == ne00 * ne01 * elem_sz.
inline bool cpy_can_be_transposed_strided(
        const int64_t ne00,
        const int64_t ne01,
        const int64_t ne02,
        const int64_t ne03,
        const int64_t nb00,
        const int64_t nb01,
        const int64_t nb02,
        const int64_t elem_sz,
        const bool    dst_is_contiguous) {
    if (!dst_is_contiguous || elem_sz <= 0 || ne00 <= 0 || ne01 <= 0 || ne02 <= 0 || ne03 != 1) {
        return false;
    }
    if (nb01 != elem_sz) {
        return false;
    }
    if ((nb00 % elem_sz) != 0 || (nb02 % elem_sz) != 0) {
        return false;
    }
    // Classic contiguous-matrix case (including nb00 > nb02 dim1/dim2 merge when ne02 > 1)
    if (nb02 == ne00 * ne01 * elem_sz && (nb00 == ne01 * elem_sz || nb00 == ne01 * ne02 * elem_sz)) {
        return true;
    }
    // Strided nb00 / nb02 case (e.g. Inkling-2 dynamic conv window: ne=[1024,512,1,1], nb=[2060,4,2109440,...])
    if (nb00 < ne01 * elem_sz || nb02 < ne00 * ne01 * elem_sz) {
        return false;
    }
    if (ne02 > 1 && nb00 > nb02) {
        return false;
    }
    return true;
}

struct getrows_smallrow_plan {
    bool use_smallrow   = false;
    bool use_float4     = false;
    int  cols_per_row   = 256;
    int  rows_per_block = 1;
};

inline int next_pow2_clamped(int v, int min_v, int max_v) {
    int p = min_v;
    while (p < v && p < max_v) {
        p <<= 1;
    }
    return p;
}

// Plan multi-row-per-block packing (256 threads/block) for small-row get_rows (ne00 <= 64).
// Uses float4 loads/stores when src0/dst are both F32, ne00 % 4 == 0, and pointers/strides are 16-byte aligned.
inline getrows_smallrow_plan plan_getrows_smallrow(
        const int64_t   ne00,
        const int64_t   ne10,
        const bool      both_f32,
        const uintptr_t src0_addr,
        const uintptr_t dst_addr,
        const size_t    nb01,
        const size_t    nb02,
        const size_t    nb03,
        const size_t    nb1,
        const size_t    nb2,
        const size_t    nb3) {
    getrows_smallrow_plan p;
    if (ne00 <= 0 || ne00 > 64 || ne10 <= 1) {
        return p;
    }
    p.use_smallrow = true;
    const bool f4_aligned = both_f32 &&
        (ne00 % 4 == 0) &&
        ((src0_addr & 15u) == 0u) && ((dst_addr & 15u) == 0u) &&
        ((nb01 & 15u) == 0u) && ((nb02 & 15u) == 0u) && ((nb03 & 15u) == 0u) &&
        ((nb1  & 15u) == 0u) && ((nb2  & 15u) == 0u) && ((nb3  & 15u) == 0u);
    if (f4_aligned) {
        p.use_float4     = true;
        p.cols_per_row   = next_pow2_clamped((int) (ne00 / 4), 1, 16);
        p.rows_per_block = 256 / p.cols_per_row;
    } else {
        p.use_float4     = false;
        p.cols_per_row   = next_pow2_clamped((int) ne00, 8, 64);
        p.rows_per_block = 256 / p.cols_per_row;
    }
    return p;
}

} // namespace ggml_wave9_cpy_getrows_detail
