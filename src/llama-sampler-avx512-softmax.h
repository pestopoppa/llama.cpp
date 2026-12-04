#pragma once
// OPT-83: AVX-512 softmax over llama_token_data (AoS stride 12B {id, logit, p}).
// Returns false (caller must use scalar path) if unavailable or input has NaN / non-finite max.
#include "llama.h"
#include <cmath>
#include <cstddef>
#include <cstdint>
static_assert(offsetof(llama_token_data, id) == 0, "OPT-83 AoS layout");
static_assert(offsetof(llama_token_data, logit) == 4, "OPT-83 AoS layout");
static_assert(offsetof(llama_token_data, p) == 8, "OPT-83 AoS layout");
#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>

static inline __m512 llama_opt83_expf16(__m512 x) {
    // valid for x <= 0; x < -103.97 (incl. -inf) -> 0; scalef yields IEEE subnormals down to 2^-149 (parity with expf)
    const __m512 lo = _mm512_set1_ps(-103.97208f);
    __mmask16 ok = _mm512_cmp_ps_mask(x, lo, _CMP_GE_OQ);
    x = _mm512_max_ps(x, lo);
    __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4f), r);
    __m512 p = _mm512_set1_ps(1.9875691500E-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507E-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073E-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894E-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459E-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201E-1f));
    __m512 r2 = _mm512_mul_ps(r, r);
    p = _mm512_fmadd_ps(p, r2, _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
    __m512 e = _mm512_scalef_ps(p, n);
    return _mm512_maskz_mov_ps(ok, e);
}

struct llama_opt83_perm {
    __m512i lab, lc;            // logit deinterleave: permutex2var(a,lab,b) then c via mask
    __m512i pa, pb, pc;         // p interleave into a/b/c
    __mmask16 mc, ma, mb, mcc;
};

static inline llama_opt83_perm llama_opt83_make_perm() {
    alignas(64) int lab[16], lc[16], pa[16], pb[16], pc[16];
    llama_opt83_perm P;
    P.mc = 0; P.ma = 0; P.mb = 0; P.mcc = 0;
    for (int j = 0; j < 16; ++j) {
        int f = 3*j + 1;
        lab[j] = f < 32 ? f : 0;
        lc[j]  = f >= 32 ? f - 32 : 0;
        if (f >= 32) P.mc |= (1u << j);
    }
    for (int k = 0; k < 16; ++k) {
        pa[k] = pb[k] = pc[k] = 0;
        if ((k      - 2) % 3 == 0 && k >= 2) { pa[k] = (k - 2)/3;  P.ma  |= 1u << k; }
        if ((k + 16 - 2) % 3 == 0)           { pb[k] = (k + 14)/3; P.mb  |= 1u << k; }
        if ((k + 32 - 2) % 3 == 0)           { pc[k] = (k + 30)/3; P.mcc |= 1u << k; }
    }
    P.lab = _mm512_load_si512(lab); P.lc = _mm512_load_si512(lc);
    P.pa = _mm512_load_si512(pa); P.pb = _mm512_load_si512(pb); P.pc = _mm512_load_si512(pc);
    return P;
}

static inline __m512 llama_opt83_logits(const llama_opt83_perm & P, const float * f) {
    __m512 a = _mm512_loadu_ps(f), b = _mm512_loadu_ps(f + 16), c = _mm512_loadu_ps(f + 32);
    __m512 t = _mm512_permutex2var_ps(a, P.lab, b);
    return _mm512_mask_permutexvar_ps(t, P.mc, P.lc, c);
}

static inline bool llama_opt83_softmax_avx512(llama_token_data * d, size_t n, bool sorted) {
    if (n < 16) return false;
    static_assert(sizeof(llama_token_data) == 12, "layout");
    static const llama_opt83_perm P = llama_opt83_make_perm();
    float * base = reinterpret_cast<float *>(d);
    const size_t n16 = n & ~size_t(15);
    // max + NaN detection
    __m512 vmax = _mm512_set1_ps(-INFINITY);
    __mmask16 nan = 0;
    for (size_t i = 0; i < n16; i += 16) {
        __m512 l = llama_opt83_logits(P, base + 3*i);
        nan |= _mm512_cmp_ps_mask(l, l, _CMP_UNORD_Q);
        vmax = _mm512_max_ps(vmax, l);
    }
    float max_l = _mm512_reduce_max_ps(vmax);
    for (size_t i = n16; i < n; ++i) {
        float l = d[i].logit;
        if (l != l) nan = 1;
        max_l = l > max_l ? l : max_l;
    }
    if (nan || !std::isfinite(max_l)) return false; // scalar path handles NaN / all -inf identically to before
    if (sorted) max_l = d[0].logit; // matches scalar semantics (sorted => data[0] is max)
    const __m512 vm = _mm512_set1_ps(max_l);
    __m512d vs0 = _mm512_setzero_pd(), vs1 = _mm512_setzero_pd(); // f64 accumulation (sum over up to ~150k terms)
    for (size_t i = 0; i < n16; i += 16) {
        float * f = base + 3*i;
        __m512 e = llama_opt83_expf16(_mm512_sub_ps(llama_opt83_logits(P, f), vm));
        vs0 = _mm512_add_pd(vs0, _mm512_cvtps_pd(_mm512_castps512_ps256(e)));
        vs1 = _mm512_add_pd(vs1, _mm512_cvtps_pd(_mm512_extractf32x8_ps(e, 1)));
        _mm512_storeu_ps(f,      _mm512_mask_permutexvar_ps(_mm512_loadu_ps(f),      P.ma,  P.pa, e));
        _mm512_storeu_ps(f + 16, _mm512_mask_permutexvar_ps(_mm512_loadu_ps(f + 16), P.mb,  P.pb, e));
        _mm512_storeu_ps(f + 32, _mm512_mask_permutexvar_ps(_mm512_loadu_ps(f + 32), P.mcc, P.pc, e));
    }
    double sumd = _mm512_reduce_add_pd(_mm512_add_pd(vs0, vs1));
    for (size_t i = n16; i < n; ++i) {
        float e = std::exp(d[i].logit - max_l);
        d[i].p = e; sumd += e;
    }
    const float sum = (float) sumd;
    // normalize: p lives at fixed lanes of every 48-float block; multiply those lanes only
    const __m512 vinv = _mm512_set1_ps(1.0f / sum);
    for (size_t i = 0; i < n16; i += 16) {
        float * f = base + 3*i;
        __m512 a = _mm512_loadu_ps(f), b = _mm512_loadu_ps(f + 16), c = _mm512_loadu_ps(f + 32);
        _mm512_storeu_ps(f,      _mm512_mask_mul_ps(a, P.ma,  a, vinv));
        _mm512_storeu_ps(f + 16, _mm512_mask_mul_ps(b, P.mb,  b, vinv));
        _mm512_storeu_ps(f + 32, _mm512_mask_mul_ps(c, P.mcc, c, vinv));
    }
    const float inv = 1.0f / sum;
    for (size_t i = n16; i < n; ++i) d[i].p *= inv;
    return true;
}
#endif
