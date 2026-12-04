#pragma once

// OPT-55: host argmax over a raw logits row for provably greedy DSpark proposal chains.
//
// common_argmax_unique_f32(x, n) returns the index of the maximum of x[0..n) when that maximum is
// UNIQUE, not -inf and the row has no NaN; otherwise -1 (caller must run the full sampler chain).
// Restricting to a unique, NaN-free maximum makes the result independent of any tie-breaking or
// NaN ordering in the chain's (unstable) std::partial_sort: on such rows every correct sort puts
// exactly this element at data[0]. Rows with ties / NaN / all -inf fall back, so parity is exact.

#include <cstdint>
#include <cmath>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define COMMON_DSPARK_ARGMAX_X86 1
#endif

static inline int32_t common_argmax_unique_f32_scalar(const float * x, int32_t n) {
    float   best = -INFINITY;
    int32_t arg  = -1;
    bool    tie  = false;
    for (int32_t i = 0; i < n; ++i) {
        const float v = x[i];
        if (v > best) {
            best = v; arg = i; tie = false;
        } else if (v == best) {
            tie = true;
        } else if (v != v) {
            return -1;
        }
    }
    return tie ? -1 : arg; // arg == -1 when every value is -inf
}

#ifdef COMMON_DSPARK_ARGMAX_X86
__attribute__((target("avx512f")))
static inline int32_t common_argmax_unique_f32_avx512(const float * x, int32_t n) {
    // pass 1: max + NaN detection (4 independent accumulators)
    __m512 m0 = _mm512_set1_ps(-INFINITY), m1 = m0, m2 = m0, m3 = m0;
    __mmask16 nan = 0;
    int32_t i = 0;
    for (; i + 64 <= n; i += 64) {
        const __m512 a = _mm512_loadu_ps(x + i);
        const __m512 b = _mm512_loadu_ps(x + i + 16);
        const __m512 c = _mm512_loadu_ps(x + i + 32);
        const __m512 d = _mm512_loadu_ps(x + i + 48);
        nan |= _mm512_cmp_ps_mask(a, b, _CMP_UNORD_Q) | _mm512_cmp_ps_mask(c, d, _CMP_UNORD_Q);
        m0 = _mm512_max_ps(m0, a); m1 = _mm512_max_ps(m1, b);
        m2 = _mm512_max_ps(m2, c); m3 = _mm512_max_ps(m3, d);
    }
    for (; i + 16 <= n; i += 16) {
        const __m512 a = _mm512_loadu_ps(x + i);
        nan |= _mm512_cmp_ps_mask(a, a, _CMP_UNORD_Q);
        m0 = _mm512_max_ps(m0, a);
    }
    if (i < n) {
        const __mmask16 k = (__mmask16) ((1u << (n - i)) - 1u);
        const __m512 a = _mm512_mask_loadu_ps(_mm512_set1_ps(-INFINITY), k, x + i);
        nan |= _mm512_cmp_ps_mask(a, a, _CMP_UNORD_Q);
        m0 = _mm512_max_ps(m0, a);
    }
    if (nan) {
        return -1;
    }
    const float best = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_max_ps(m0, m1), _mm512_max_ps(m2, m3)));
    if (!(best > -INFINITY)) {
        return -1;
    }

    // pass 2: first index equal to max, reject if any other element equals it
    const __m512 vb = _mm512_set1_ps(best);
    int32_t arg = -1;
    for (i = 0; i + 16 <= n; i += 16) {
        const __mmask16 e = _mm512_cmp_ps_mask(_mm512_loadu_ps(x + i), vb, _CMP_EQ_OQ);
        if (e) {
            if (arg >= 0 || (e & (e - 1))) {
                return -1;
            }
            arg = i + __builtin_ctz((unsigned) e);
        }
    }
    if (i < n) {
        const __mmask16 k = (__mmask16) ((1u << (n - i)) - 1u);
        const __mmask16 e2 = _mm512_mask_cmp_ps_mask(k, _mm512_maskz_loadu_ps(k, x + i), vb, _CMP_EQ_OQ);
        if (e2) {
            if (arg >= 0 || (e2 & (e2 - 1))) {
                return -1;
            }
            arg = i + __builtin_ctz((unsigned) e2);
        }
    }
    return arg;
}
#endif

static inline int32_t common_argmax_unique_f32(const float * x, int32_t n) {
#ifdef COMMON_DSPARK_ARGMAX_X86
    static const bool has_avx512 = __builtin_cpu_supports("avx512f");
    if (has_avx512) {
        return common_argmax_unique_f32_avx512(x, n);
    }
#endif
    return common_argmax_unique_f32_scalar(x, n);
}
