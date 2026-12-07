#pragma once

// c27r6-wave9: CUDA-CPY-STRIDED-TRANSPOSE-AND-GETROWS-SMALLROW
// Host-testable dispatch planners for:
//   1. Strided 2D transpose eligibility in ggml/src/ggml-cuda/cpy.cu
//   2. Small-row (ne00 <= 64) multi-row-per-block + float4 packing in ggml/src/ggml-cuda/getrows.cu

#include <cstddef>
#include <cstdint>
#include <initializer_list>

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

struct cpy_transpose_w33q_plan {
    int ne0, ne1, ne2;
    int tiles_x, tiles_y, blocks, rows;
    size_t sb0, sb2, sb3;
    size_t db1, db2, db3;
};

inline bool plan_cpy_transpose_w33q(
        const int64_t * sne, const size_t * snb,
        const int64_t * dne, const size_t * dnb,
        const size_t elem_sz, const bool dst_is_contiguous,
        cpy_transpose_w33q_plan & p) {
    if ((elem_sz != 2 && elem_sz != 4) || snb[1] != elem_sz) {
        return false;
    }
    for (int d = 0; d < 4; ++d) {
        if (sne[d] <= 0 || sne[d] > INT32_MAX - 31 || (!dst_is_contiguous && sne[d] != dne[d])) {
            return false;
        }
    }
    if (snb[0] < (size_t) sne[1] * elem_sz || (!dst_is_contiguous && dnb[0] != elem_sz)) {
        return false;
    }
    p.ne0 = (int) sne[0];
    p.ne1 = (int) sne[1];
    p.ne2 = (int) sne[2];
    p.rows = p.ne0 <= 4 ? 4 : p.ne0 <= 8 ? 8 : 32;
    p.tiles_x = (p.ne1 + 31) / 32;
    p.tiles_y = (p.ne0 + p.rows - 1) / p.rows;
    int64_t blocks = p.tiles_x;
    for (int64_t n : { (int64_t) p.tiles_y, sne[2], sne[3] }) {
        if (blocks > (INT32_MAX / 256) / n) {
            return false;
        }
        blocks *= n;
    }
    p.blocks = (int) blocks;
    p.sb0 = snb[0];
    p.sb2 = snb[2];
    p.sb3 = snb[3];
    p.db1 = dst_is_contiguous ? sne[0] * elem_sz : dnb[1];
    p.db2 = dst_is_contiguous ? sne[1] * p.db1 : dnb[2];
    p.db3 = dst_is_contiguous ? sne[2] * p.db2 : dnb[3];

    // Reject overlapping destination rows/planes; allow either order of the outer dimensions.
    size_t span = (size_t) sne[0] * elem_sz;
    if (p.db1 < span || (uint64_t) (sne[1] - 1) > (SIZE_MAX - span) / p.db1) {
        return false;
    }
    span += (sne[1] - 1) * p.db1;
    const int first = p.db2 <= p.db3 ? 2 : 3;
    for (int d : { first, 5 - first }) {
        const size_t stride = d == 2 ? p.db2 : p.db3;
        if (sne[d] > 1) {
            if (stride < span || (uint64_t) (sne[d] - 1) > (SIZE_MAX - span) / stride) {
                return false;
            }
            span += (sne[d] - 1) * stride;
        }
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
