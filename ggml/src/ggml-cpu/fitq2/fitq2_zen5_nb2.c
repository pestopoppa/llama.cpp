/* SPDX-License-Identifier: Apache-2.0
 * Library TU: this file #includes fitq2_zen5.c, so compile ONLY this file (not fitq2_zen5.c) into the library.
 * Astra Audit #2 S1: fq3 GEMV NB=4 (baseline, verbatim original core) vs NB=2 (spill-free candidate).
 * Includes the original translation unit so every helper and the baseline stay byte-identical.  */
#include "fitq2_zen5.c"

#if FITQ2_HAVE_AVX512
#include <stdio.h>

#define FQ3_W 24

/* baseline: the original NB=4 core, fq3 specialisation */
__attribute__((noinline)) void fq3_gemv_nb4(const uint32_t *streams, int N, int K, const int8_t *a,
                                            const float *scale, float cc, const float *s_row, float unit,
                                            float *y, int32_t *acc_out, int nb0, int nb1) {
  gemv_core(streams, N, K, a, scale, cc, s_row, unit, y, acc_out, nb0, nb1, FITQ2_MODE_Q2, 1, 1, FQ3_W, 4);
}

/* fq3 (Q2, FB=1, SC=1) group decoder with only 6 resident constants. Group g's vpermb / vpermd index
 * vectors equal group 0's plus 16g bytes / 2g dwords (the instructions ignore the high index bits), which
 * is the same as permuting a rotated source: valignd(x, x, n) gives x[(i+n)&15]. That needs no per-group
 * constant registers, which is what forced the NB=2 loop to spill. Bit-identical to decode_group(). */
typedef struct { __m512i idx0, fidx0, frot, k0v, m0f, fmask; } fq3_const;
#define FQ3_ROT(x, n) _mm512_alignr_epi32((x), (x), (n))
FQ_INLINE __m512i fq3_decode_group(const fq3_const *k, const __m512i coarse, const __m512i fine0, const int g) {
  const __m512i cg = g == 0 ? coarse : g == 1 ? FQ3_ROT(coarse, 4) : g == 2 ? FQ3_ROT(coarse, 8) : FQ3_ROT(coarse, 12);
  const __m512i fg = g == 0 ? fine0 : g == 1 ? FQ3_ROT(fine0, 2) : g == 2 ? FQ3_ROT(fine0, 4) : FQ3_ROT(fine0, 6);
  const __m512i st = _mm512_permutexvar_epi8(k->idx0, cg);
  const __m512i A = _mm512_mullo_epi32(st, k->k0v);
  const __m512i cw = _mm512_add_epi32(_mm512_and_si512(A, k->m0f), _mm512_and_si512(_mm512_srli_epi32(A, 4), k->m0f));
  const __m512i fr = _mm512_rolv_epi32(_mm512_permutexvar_epi32(k->fidx0, fg), k->frot);
  return _mm512_add_epi32(cw, _mm512_and_si512(fr, k->fmask));
}

FQ_INLINE void fq3_tile_dp(const fq3_const *k, const uint32_t *w, __m512i acc[4], const __m512i av) {
  const __m512i coarse = _mm512_loadu_si512((const void *)w);
  const __m512i fine0 = _mm512_maskz_loadu_epi32((__mmask16)0x00FF, (const void *)(w + 16));
  acc[0] = _mm512_dpbusd_epi32(acc[0], fq3_decode_group(k, coarse, fine0, 0), av);
  acc[1] = _mm512_dpbusd_epi32(acc[1], fq3_decode_group(k, coarse, fine0, 1), av);
  acc[2] = _mm512_dpbusd_epi32(acc[2], fq3_decode_group(k, coarse, fine0, 2), av);
  acc[3] = _mm512_dpbusd_epi32(acc[3], fq3_decode_group(k, coarse, fine0, 3), av);
}

/* single odd n-tile leftover (outside the audited NB=2 loop) */
__attribute__((noinline)) static void fq3_tail1(const uint32_t *streams, int N, int K, const int8_t *a,
                                                const float *scale, float cc, const float *s_row, float unit,
                                                float *y, int32_t *acc_out, int nb, int nb1) {
  gemv_core(streams, N, K, a, scale, cc, s_row, unit, y, acc_out, nb, nb1, FITQ2_MODE_Q2, 1, 1, FQ3_W, 1);
}

/* candidate: 2 n-tiles per k step -> 8 int accumulators + 2 fp accumulators. ACC=1 is the
 * deterministic verification twin (stores exact int32 block dots); ACC=0 is the timed FP kernel. */
FQ_INLINE void nb2_body(const uint32_t *streams, int N, int K, const int8_t *a, const float *scale, float cc,
                        const float *s_row, float unit, float *y, int32_t *acc_out, int nb0, int nb1,
                        const int ACC) {
  const int nKB = K / 16, nBlk = K / FITQ2_A8_BLOCK;
  const size_t rstride = (size_t)nKB * FQ3_W;
  fq3_const kc = { _mm512_load_si512((const void *)g_idx_state[0]), _mm512_load_si512((const void *)g_fidx[1][0]),
                   _mm512_load_si512((const void *)g_frot[1]), _mm512_load_si512((const void *)g_k0v),
                   _mm512_set1_epi32(0x0F0F0F0F), _mm512_set1_epi32(0x08080808) };
  int nb = nb0;
  for (; nb + 2 <= nb1; nb += 2) {
    __m512 f0 = _mm512_setzero_ps(), f1 = _mm512_setzero_ps();
    const uint32_t *base = streams + (size_t)nb * rstride;
    for (int b = 0; b < nBlk; b++) {
      __m512i a0[4], a1[4];
      for (int g = 0; g < 4; g++) a0[g] = a1[g] = _mm512_setzero_si512();
      _Pragma("GCC unroll 2") /* breaks GCC loop-carried accumulator copies: removes the last ZMM spill */
      for (int kb = 8 * b; kb < 8 * b + 8; kb++) {
        const __m512i av = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(a + 16 * kb)));
        const uint32_t *tp = base + (size_t)kb * FQ3_W;
        _mm_prefetch((const char *)(tp + (size_t)FITQ2_PF_KB * FQ3_W), _MM_HINT_T0);
        _mm_prefetch((const char *)(tp + rstride + (size_t)FITQ2_PF_KB * FQ3_W), _MM_HINT_T0);
        fq3_tile_dp(&kc, tp, a0, av);
        fq3_tile_dp(&kc, tp + rstride, a1, av);
      }
      const __m512i r0 = reduce4(a0), r1 = reduce4(a1);
      const __m512i perm_out = _mm512_load_si512((const void *)g_perm_out);
      if (ACC) {
        int32_t t0[16], t1[16];
        _mm512_storeu_si512((void *)t0, _mm512_permutexvar_epi32(perm_out, r0));
        _mm512_storeu_si512((void *)t1, _mm512_permutexvar_epi32(perm_out, r1));
        for (int i = 0; i < 16; i++) {
          acc_out[(size_t)(nb * 16 + i) * nBlk + b] = t0[i];
          acc_out[(size_t)((nb + 1) * 16 + i) * nBlk + b] = t1[i];
        }
      } else {
        const __m512 sb = _mm512_set1_ps(scale[b]);
        f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(r0), sb, f0);
        f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(r1), sb, f1);
      }
    }
    if (!ACC) {
      const __m512i perm_out = _mm512_load_si512((const void *)g_perm_out);
      const __m512 uv = _mm512_set1_ps(unit), cv = _mm512_set1_ps(cc);
      _mm512_storeu_ps(y + nb * 16, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(s_row + nb * 16), uv),
                                                  _mm512_sub_ps(_mm512_permutexvar_ps(perm_out, f0), cv)));
      _mm512_storeu_ps(y + (nb + 1) * 16, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(s_row + (nb + 1) * 16), uv),
                                                        _mm512_sub_ps(_mm512_permutexvar_ps(perm_out, f1), cv)));
    }
  }
  if (nb < nb1) fq3_tail1(streams, N, K, a, scale, cc, s_row, unit, y, ACC ? acc_out : NULL, nb, nb1);
}

__attribute__((noinline)) void fq3_gemv_nb2(const uint32_t *streams, int N, int K, const int8_t *a,
                                            const float *scale, float cc, const float *s_row, float unit,
                                            float *y, int32_t *acc_out, int nb0, int nb1) {
  (void)acc_out; /* FP kernel only; exact-int twin is fq3_gemv_nb2_acc */
  nb2_body(streams, N, K, a, scale, cc, s_row, unit, y, NULL, nb0, nb1, 0);
}
__attribute__((noinline)) void fq3_gemv_nb2_acc(const uint32_t *streams, int N, int K, const int8_t *a,
                                                const float *scale, float cc, const float *s_row, float unit,
                                                float *y, int32_t *acc_out, int nb0, int nb1) {
  nb2_body(streams, N, K, a, scale, cc, s_row, unit, y, acc_out, nb0, nb1, 1);
}


/* Public entry: fq3 uses the spill-free NB=2 kernel; every other supported code uses the generic (NB=4) core. */
int fitq2_gemv_avx512_nb2_range(const fitq2_code *c, const uint32_t *streams, int N, int K, const int8_t *a,
                                const float *scale, float corr, const float *s_row, float unit, float *y,
                                int nb0, int nb1) {
  if (!c || strcmp(c->name, "fq3") != 0 || !fitq2_avx512_supported(c))
    return fitq2_gemv_avx512_range(c, streams, N, K, a, scale, corr, s_row, unit, y, nb0, nb1);
  if (!(N > 0 && K > 0 && N % 16 == 0 && K % FITQ2_A8_BLOCK == 0) || nb0 < 0 || nb1 > N / 16 || nb0 > nb1) return -1;
  fq3_gemv_nb2(streams, N, K, a, scale, c->centre * corr, s_row, unit, y, NULL, nb0, nb1);
  return 0;
}
/* Exact int32 block-dot twin (acc[r * K/128 + b]) for the NB=2 / NB=4 fq3 kernels. */
int fitq2_fq3_acc_nb2(const uint32_t *streams, int N, int K, const int8_t *a, int32_t *acc) {
  if (!(N > 0 && K > 0 && N % 16 == 0 && K % FITQ2_A8_BLOCK == 0)) return -1;
  fq3_gemv_nb2_acc(streams, N, K, a, NULL, 0.0f, NULL, 0.0f, NULL, acc, 0, N / 16);
  return 0;
}
int fitq2_fq3_acc_nb4(const uint32_t *streams, int N, int K, const int8_t *a, int32_t *acc) {
  if (!(N > 0 && K > 0 && N % 16 == 0 && K % FITQ2_A8_BLOCK == 0)) return -1;
  fq3_gemv_nb4(streams, N, K, a, NULL, 0.0f, NULL, 0.0f, NULL, acc, 0, N / 16);
  return 0;
}
#endif /* FITQ2_HAVE_AVX512 */
