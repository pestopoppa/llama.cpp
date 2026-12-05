#pragma once
// OPT-168: env-gated GGML_CPU_CLAMP_LRELU_AVX512=1 (default OFF) AVX-512 kernels for
// CLAMP F16 (bit-exact) and XIELU F32 (max_rel ~1.3e-7 vs scalar expm1f).
// LEAKY_RELU / SQR / SCALE+bias were measured already vectorized (~1.0x) and are not included.
#include <cstring>

#include "ggml.h"
#include <atomic>
#include <cstdlib>
#include <cstdint>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

static inline bool opt168_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * s = getenv("GGML_CPU_CLAMP_LRELU_AVX512");
        v = (s == nullptr || strcmp(s, "0") != 0);
        cached.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
#define GGML_OPT168_CLAMP_F16 1
static inline void opt168_clamp_f16(int64_t n, ggml_fp16_t * y, const ggml_fp16_t * x, float mn, float mx) {
    const __m512 vmn = _mm512_set1_ps(mn), vmx = _mm512_set1_ps(mx);
    int64_t i = 0;
    for (; i <= n - 16; i += 16) {
        __m512 v = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(x + i)));
        v = _mm512_max_ps(_mm512_min_ps(v, vmx), vmn);
        _mm256_storeu_si256((__m256i *)(y + i), _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
    if (i < n) {
        const __mmask16 m = (__mmask16)((1u << (n - i)) - 1);
        __m512 v = _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(m, x + i));
        v = _mm512_max_ps(_mm512_min_ps(v, vmx), vmn);
        _mm256_mask_storeu_epi16(y + i, m, _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
}
#endif

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#define GGML_OPT168_XIELU 1
// xielu: x>0: ap*x*x + b*x ; else (expm1(min(x,eps)) - x)*an + b*x
static inline __m512 opt168_xielu16(__m512 x, __m512 an, __m512 ap, __m512 be, __m512 ve) {
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 m = _mm512_min_ps(x, ve);              // == fminf(x,eps) incl. NaN x -> eps
    // q(m) = expm1(m) - m via Taylor for |m| < 0.5 (Horner, terms to m^10)
    __m512 p = _mm512_set1_ps(1.0f/39916800.0f);
    p = _mm512_fmadd_ps(p, m, _mm512_set1_ps(1.0f/3628800.0f));
    p = _mm512_fmadd_ps(p, m, _mm512_set1_ps(1.0f/362880.0f));
    p = _mm512_fmadd_ps(p, m, _mm512_set1_ps(1.0f/40320.0f));
    p = _mm512_fmadd_ps(p, m, _mm512_set1_ps(1.0f/5040.0f));
    p = _mm512_fmadd_ps(p, m, _mm512_set1_ps(1.0f/720.0f));
    p = _mm512_fmadd_ps(p, m, _mm512_set1_ps(1.0f/120.0f));
    p = _mm512_fmadd_ps(p, m, _mm512_set1_ps(1.0f/24.0f));
    p = _mm512_fmadd_ps(p, m, _mm512_set1_ps(1.0f/6.0f));
    p = _mm512_fmadd_ps(p, m, _mm512_set1_ps(0.5f));
    const __m512 m2 = _mm512_mul_ps(m, m);
    const __m512 qs = _mm512_mul_ps(p, m2);             // expm1(m) - m
    // large |m|: exp(m) - 1 with m clamped to [-88, 0.5+]
    const __m512 mc = _mm512_max_ps(m, _mm512_set1_ps(-88.0f));
    const __m512 k  = _mm512_roundscale_ps(_mm512_mul_ps(mc, _mm512_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(k, _mm512_set1_ps(0.693359375f), mc);
    r = _mm512_fnmadd_ps(k, _mm512_set1_ps(-2.12194440e-4f), r);
    __m512 e = _mm512_set1_ps(1.0f/40320.0f); e = _mm512_fmadd_ps(e, r, _mm512_set1_ps(1.0f/5040.0f));
    e = _mm512_fmadd_ps(e, r, _mm512_set1_ps(1.0f/720.0f));
    e = _mm512_fmadd_ps(e, r, _mm512_set1_ps(1.0f/120.0f));
    e = _mm512_fmadd_ps(e, r, _mm512_set1_ps(1.0f/24.0f));
    e = _mm512_fmadd_ps(e, r, _mm512_set1_ps(1.0f/6.0f));
    e = _mm512_fmadd_ps(e, r, _mm512_set1_ps(0.5f));
    e = _mm512_fmadd_ps(e, _mm512_mul_ps(r, r), _mm512_add_ps(r, one));
    e = _mm512_scalef_ps(e, k);
    const __m512 em1 = _mm512_sub_ps(e, one);
    const __mmask16 small = _mm512_cmp_ps_mask(_mm512_abs_ps(m), _mm512_set1_ps(0.5f), _CMP_LT_OQ);
    const __mmask16 same  = _mm512_cmp_ps_mask(m, x, _CMP_EQ_OQ);
    // d = expm1(m) - x
    __m512 d = _mm512_sub_ps(_mm512_mask_mov_ps(em1, small, _mm512_add_ps(qs, m)), x);
    d = _mm512_mask_mov_ps(d, small & same, qs);
    const __m512 bx = _mm512_mul_ps(be, x);
    const __m512 neg = _mm512_fmadd_ps(d, an, bx);
    const __m512 pos = _mm512_fmadd_ps(_mm512_mul_ps(ap, x), x, bx);
    return _mm512_mask_mov_ps(neg, _mm512_cmp_ps_mask(x, _mm512_setzero_ps(), _CMP_GT_OQ), pos);
}
static inline void opt168_xielu_f32(int64_t n, float * y, const float * x, float an, float ap, float be, float eps) {
    const __m512 van = _mm512_set1_ps(an), vap = _mm512_set1_ps(ap), vbe = _mm512_set1_ps(be), ve = _mm512_set1_ps(eps);
    int64_t i = 0;
    for (; i <= n - 16; i += 16) _mm512_storeu_ps(y + i, opt168_xielu16(_mm512_loadu_ps(x + i), van, vap, vbe, ve));
    if (i < n) {
        const __mmask16 m = (__mmask16)((1u << (n - i)) - 1);
        _mm512_mask_storeu_ps(y + i, m, opt168_xielu16(_mm512_maskz_loadu_ps(m, x + i), van, vap, vbe, ve));
    }
}
#endif
