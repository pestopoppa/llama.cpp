#pragma once

// OPT-92: AVX-512 GET_ROWS dequantize fast paths for IQ4_XS, IQ3_S, IQ2_XXS, NVFP4.
// Bit-exact with the scalar dequantize_row_* reference (every output is a single
// fp32 product of the same operands; sign flips are applied as exact XORs).

#include <stdint.h>
#include <string.h>

#if !defined(GGML_COMMON_DECL)
#define GGML_COMMON_DECL_CPP
#endif
#if !defined(GGML_COMMON_IMPL)
#define GGML_COMMON_IMPL_CPP
#endif
#include "ggml-common.h"
#include "ggml-impl.h"

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
#include <immintrin.h>
#define GGML_GET_ROWS_IQ_AVX512 1

static inline __m512 ggml_gr_lut16_ps(const int8_t * v) {
    return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *) v)));
}

static inline void ggml_get_rows_dequant_iq4_xs_avx512(const void * vx, float * y, int64_t k) {
    const block_iq4_xs * x = (const block_iq4_xs *) vx;
    const int64_t nb = k / QK_K;
    const __m512  lut = ggml_gr_lut16_ps(kvalues_iq4nl);
    const __m128i m4  = _mm_set1_epi8(0x0f);
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t * qs = x[i].qs;
        const float d = GGML_FP16_TO_FP32(x[i].d);
        for (int ib = 0; ib < QK_K/32; ++ib) {
            const int ls = ((x[i].scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((x[i].scales_h >> 2*ib) & 3) << 4);
            const __m512 dl = _mm512_set1_ps(d * (ls - 32));
            const __m128i q  = _mm_loadu_si128((const __m128i *) qs);
            const __m128i lo = _mm_and_si128(q, m4);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), m4);
            _mm512_storeu_ps(y +  0, _mm512_mul_ps(dl, _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(lo), lut)));
            _mm512_storeu_ps(y + 16, _mm512_mul_ps(dl, _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(hi), lut)));
            y  += 32;
            qs += 16;
        }
    }
}

static inline void ggml_get_rows_dequant_nvfp4_avx512(const void * vx, float * y, int64_t k) {
    const block_nvfp4 * x = (const block_nvfp4 *) vx;
    const int64_t nb = k / QK_NVFP4;
    const __m512  lut = ggml_gr_lut16_ps(kvalues_mxfp4);
    const __m128i m4  = _mm_set1_epi8(0x0f);
    for (int64_t i = 0; i < nb; ++i) {
        for (int s = 0; s < QK_NVFP4/QK_NVFP4_SUB; ++s) {
            const __m512 d = _mm512_set1_ps(ggml_ue4m3_to_fp32(x[i].d[s]));
            const __m128i q  = _mm_loadl_epi64((const __m128i *) (x[i].qs + s*(QK_NVFP4_SUB/2)));
            const __m128i lo = _mm_and_si128(q, m4);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), m4);
            const __m128i idx = _mm_unpacklo_epi64(lo, hi);
            _mm512_storeu_ps(y, _mm512_mul_ps(d, _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(idx), lut)));
            y += QK_NVFP4_SUB;
        }
    }
}

static inline void ggml_get_rows_dequant_iq2_xxs_avx512(const void * vx, float * y, int64_t k) {
    const block_iq2_xxs * x = (const block_iq2_xxs *) vx;
    const int64_t nb = k / QK_K;
    const __m512 sbit = _mm512_set1_ps(-0.0f);
    for (int64_t i = 0; i < nb; ++i) {
        const float d = GGML_FP16_TO_FP32(x[i].d);
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            uint32_t aux32[2];
            memcpy(aux32, x[i].qs + 4*ib32, 2*sizeof(uint32_t));
            const uint8_t * aux8 = (const uint8_t *) aux32;
            const __m512 db = _mm512_set1_ps(d * (0.5f + (aux32[1] >> 28)) * 0.25f);
            for (int l = 0; l < 4; l += 2) {
                const __m128i g = _mm_set_epi64x((long long) iq2xxs_grid[aux8[l+1]], (long long) iq2xxs_grid[aux8[l]]);
                const __mmask16 sm = (__mmask16) (ksigns_iq2xs[(aux32[1] >> 7*l) & 127] |
                                                 (ksigns_iq2xs[(aux32[1] >> 7*(l+1)) & 127] << 8));
                __m512 v = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(g));
                v = _mm512_mul_ps(db, _mm512_mask_xor_ps(v, sm, v, sbit));
                _mm512_storeu_ps(y, v);
                y += 16;
            }
        }
    }
}

static inline void ggml_get_rows_dequant_iq3_s_avx512(const void * vx, float * y, int64_t k) {
    const block_iq3_s * x = (const block_iq3_s *) vx;
    const int64_t nb = k / QK_K;
    const __m512 sbit = _mm512_set1_ps(-0.0f);
    for (int64_t i = 0; i < nb; ++i) {
        const float d = GGML_FP16_TO_FP32(x[i].d);
        const uint8_t * qs = x[i].qs;
        const uint8_t * qh = x[i].qh;
        const uint8_t * signs = x[i].signs;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            const int sc = (x[i].scales[ib32/2] >> 4*(ib32%2)) & 0xf;
            const __m512 db = _mm512_set1_ps(d * (1 + 2*sc));
            const int h = qh[0];
            for (int l = 0; l < 4; l += 2) {
                const __m128i g = _mm_set_epi32(
                        (int) iq3s_grid[qs[2*l+3] | ((h << (7-2*(l+1))) & 256)],
                        (int) iq3s_grid[qs[2*l+2] | ((h << (8-2*(l+1))) & 256)],
                        (int) iq3s_grid[qs[2*l+1] | ((h << (7-2*l)) & 256)],
                        (int) iq3s_grid[qs[2*l+0] | ((h << (8-2*l)) & 256)]);
                const __mmask16 sm = (__mmask16) (signs[l] | (signs[l+1] << 8));
                __m512 v = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(g));
                v = _mm512_mul_ps(db, _mm512_mask_xor_ps(v, sm, v, sbit));
                _mm512_storeu_ps(y, v);
                y += 16;
            }
            qh += 1;
            qs += 8;
            signs += 4;
        }
    }
}

// Returns true if handled.
static inline bool ggml_get_rows_dequant_iq_avx512(enum ggml_type type, const void * x, float * y, int64_t k) {
    switch (type) {
        case GGML_TYPE_IQ4_XS:  ggml_get_rows_dequant_iq4_xs_avx512 (x, y, k); return true;
        case GGML_TYPE_IQ3_S:   ggml_get_rows_dequant_iq3_s_avx512  (x, y, k); return true;
        case GGML_TYPE_IQ2_XXS: ggml_get_rows_dequant_iq2_xxs_avx512(x, y, k); return true;
        case GGML_TYPE_NVFP4:   ggml_get_rows_dequant_nvfp4_avx512  (x, y, k); return true;
        default: return false;
    }
}
#endif
