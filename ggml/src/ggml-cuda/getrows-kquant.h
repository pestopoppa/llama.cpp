#pragma once

// Q8-SERVED-IDLE-1-Q4K-GET-ROWS: Shared host/device exact K-quant pair dequantization helpers
// for GGML_OP_GET_ROWS on CUDA/HIP (Q4_K, Q5_K, Q6_K), plus runtime toggle GGML_HIP_GET_ROWS_Q4K.
//
// Env toggle GGML_HIP_GET_ROWS_Q4K:
//   unset / empty / != 0 (default ON): enables GPU GGML_OP_GET_ROWS for Q4_K / Q5_K / Q6_K so
//       DFlash2 selector_predecessor/selector_successor (and Q4_K/Q5_K/Q6_K embeddings) stay
//       100% GPU-resident with zero GPU<->CPU graph splits.
//   0: disables GPU Q4_K / Q5_K / Q6_K GET_ROWS in supports_op (clean MI210 A/B kill-switch).

#include "ggml.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
#    define GETROWS_KQ_FN static __device__ __forceinline__
#    define GETROWS_KQ_HD __host__ __device__ __forceinline__
#else
#    ifndef GGML_COMMON_DECL
#        define GGML_COMMON_DECL_C
#    endif
#    include "ggml-common.h"
#    define GETROWS_KQ_FN inline
#    define GETROWS_KQ_HD inline
#endif

#include <cstdint>
#include <cstdlib>

namespace ggml_get_rows_kquant_detail {

inline bool parse_hip_get_rows_q4k_env(const char * e) {
    if (e == nullptr || e[0] == '\0') {
        return true; // default ON (=1)
    }
    return std::atoi(e) != 0;
}

GETROWS_KQ_HD bool kquant_type_supported(const enum ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K;
}

GETROWS_KQ_FN void get_scale_min_k4_inline(
        const int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

// Dequantizes pair index iq in [0, QK_K/2) = [0, 128) of block_q4_K x[ib].
// Matches dequantize_row_q4_K (ggml-quants.c) and dequantize_block_q4_K (convert.cu) bit-for-bit.
GETROWS_KQ_FN void dequantize_q4_K_pair(
        const block_q4_K * x, const int64_t ib, const int iq,
        float & v0, float & v1, int & off0, int & off1) {
    const int il = iq >> 5;  // 0..3 (64-element chunk)
    const int l  = iq & 31;  // 0..31 (offset within 32-byte chunk)
    const int is = il << 1;  // 0, 2, 4, 6

#if defined(__CUDACC__) || defined(__HIPCC__)
    const float2 dm   = __half22float2(x[ib].dm);
    const float  dall = dm.x;
    const float  dmin = dm.y;
#else
    const float dall = ggml_fp16_to_fp32(x[ib].d);
    const float dmin = ggml_fp16_to_fp32(x[ib].dmin);
#endif

    uint8_t sc0, m0, sc1, m1;
    get_scale_min_k4_inline(is + 0, x[ib].scales, sc0, m0);
    get_scale_min_k4_inline(is + 1, x[ib].scales, sc1, m1);

    const float d1 = dall * sc0;
    const float f1 = dmin * m0;
    const float d2 = dall * sc1;
    const float f2 = dmin * m1;

    const uint8_t q = x[ib].qs[iq];
    v0 = d1 * (q & 0xF) - f1;
    v1 = d2 * (q >>  4) - f2;

    off0 = (il << 6) + l;
    off1 = off0 + 32;
}

// Dequantizes pair index iq in [0, QK_K/2) = [0, 128) of block_q5_K x[ib].
// Matches dequantize_row_q5_K (ggml-quants.c) and dequantize_block_q5_K (convert.cu) bit-for-bit.
GETROWS_KQ_FN void dequantize_q5_K_pair(
        const block_q5_K * x, const int64_t ib, const int iq,
        float & v0, float & v1, int & off0, int & off1) {
    const int il = iq >> 5;  // 0..3
    const int l  = iq & 31;  // 0..31
    const int is = il << 1;  // 0, 2, 4, 6

#if defined(__CUDACC__) || defined(__HIPCC__)
    const float2 dm   = __half22float2(x[ib].dm);
    const float  dall = dm.x;
    const float  dmin = dm.y;
#else
    const float dall = ggml_fp16_to_fp32(x[ib].d);
    const float dmin = ggml_fp16_to_fp32(x[ib].dmin);
#endif

    uint8_t sc0, m0, sc1, m1;
    get_scale_min_k4_inline(is + 0, x[ib].scales, sc0, m0);
    get_scale_min_k4_inline(is + 1, x[ib].scales, sc1, m1);

    const float d1 = dall * sc0;
    const float f1 = dmin * m0;
    const float d2 = dall * sc1;
    const float f2 = dmin * m1;

    const uint8_t ql  = x[ib].qs[iq];
    const uint8_t qh  = x[ib].qh[l];
    const uint8_t hm0 = static_cast<uint8_t>(1u << is);
    const uint8_t hm1 = static_cast<uint8_t>(hm0 << 1);

    v0 = d1 * ((ql & 0xF) + ((qh & hm0) ? 16 : 0)) - f1;
    v1 = d2 * ((ql >>  4) + ((qh & hm1) ? 16 : 0)) - f2;

    off0 = (il << 6) + l;
    off1 = off0 + 32;
}

// Dequantizes pair index iq in [0, QK_K/2) = [0, 128) of block_q6_K x[ib].
// Matches dequantize_row_q6_K (ggml-quants.c) and dequantize_block_q6_K (convert.cu) bit-for-bit.
GETROWS_KQ_FN void dequantize_q6_K_pair(
        const block_q6_K * x, const int64_t ib, const int iq,
        float & v0, float & v1, int & off0, int & off1) {
    const int half_idx = iq >> 6;        // 0 or 1 (128-element half)
    const int sub      = (iq >> 5) & 1;  // 0 (offsets +0/+64) or 1 (offsets +32/+96)
    const int l        = iq & 31;        // 0..31
    const int is       = (half_idx << 3) + (l >> 4); // 0, 1, 8, 9

#if defined(__CUDACC__) || defined(__HIPCC__)
    const float d = __half2float(x[ib].d);
#else
    const float d = ggml_fp16_to_fp32(x[ib].d);
#endif

    const uint8_t ql_byte = x[ib].ql[(half_idx << 6) + (sub << 5) + l];
    const uint8_t qh_byte = x[ib].qh[(half_idx << 5) + l];

    const int shift_lo = sub << 1;          // 0 or 2
    const int shift_hi = 4 + (sub << 1);    // 4 or 6

    const int8_t q0 = static_cast<int8_t>((ql_byte & 0xF) | (((qh_byte >> shift_lo) & 3) << 4)) - 32;
    const int8_t q1 = static_cast<int8_t>((ql_byte >>  4) | (((qh_byte >> shift_hi) & 3) << 4)) - 32;

    v0 = d * x[ib].scales[is + (sub << 1) + 0] * q0;
    v1 = d * x[ib].scales[is + (sub << 1) + 4] * q1;

    off0 = (half_idx << 7) + (sub << 5) + l;
    off1 = off0 + 64;
}

} // namespace ggml_get_rows_kquant_detail
