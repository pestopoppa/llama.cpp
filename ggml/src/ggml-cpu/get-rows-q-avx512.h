// OPT-90: AVX-512 dequantize kernels for get_rows (MXFP4, IQ4_NL, Q4_K, Q6_K).
// Bit-exact vs scalar dequantize_row_* (same per-element op order, no FMA contraction).
// Caller must define GROWS_Q_FP16_TO_FP32(ggml_fp16_t) before including.
#pragma once
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

#define GGML_GET_ROWS_Q_AVX512_AVAILABLE 1

static inline __m512 ggml_grq_lut16(__m128i idx, __m128i lut, __m512 d) {
    return _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, idx))), d);
}

// block_mxfp4: uint8_t e; uint8_t qs[16]  (17 bytes)
static inline void ggml_get_rows_dequant_mxfp4_avx512(const char * x, float * y, int64_t k) {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m4  = _mm_set1_epi8(0x0F);
    for (int64_t b = 0; b < k/32; ++b) {
        const char * blk = x + b*17;
        const uint8_t e = (uint8_t) blk[0];
        const uint32_t bits = e < 2 ? (0x00200000u << e) : ((uint32_t)(e - 1) << 23);
        float df; memcpy(&df, &bits, 4);
        const __m512 d = _mm512_set1_ps(df);
        const __m128i q = _mm_loadu_si128((const __m128i *)(blk + 1));
        _mm512_storeu_ps(y + b*32,      ggml_grq_lut16(_mm_and_si128(q, m4), lut, d));
        _mm512_storeu_ps(y + b*32 + 16, ggml_grq_lut16(_mm_and_si128(_mm_srli_epi16(q, 4), m4), lut, d));
    }
}

// block_iq4_nl: ggml_fp16_t d; uint8_t qs[16]  (18 bytes)
static inline void ggml_get_rows_dequant_iq4_nl_avx512(const char * x, float * y, int64_t k) {
    const __m128i lut = _mm_setr_epi8(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);
    const __m128i m4  = _mm_set1_epi8(0x0F);
    for (int64_t b = 0; b < k/32; ++b) {
        const char * blk = x + b*18;
        ggml_fp16_t dh; memcpy(&dh, blk, 2);
        const __m512 d = _mm512_set1_ps(GROWS_Q_FP16_TO_FP32(dh));
        const __m128i q = _mm_loadu_si128((const __m128i *)(blk + 2));
        _mm512_storeu_ps(y + b*32,      ggml_grq_lut16(_mm_and_si128(q, m4), lut, d));
        _mm512_storeu_ps(y + b*32 + 16, ggml_grq_lut16(_mm_and_si128(_mm_srli_epi16(q, 4), m4), lut, d));
    }
}

// block_q4_K: fp16 d; fp16 dmin; uint8_t scales[12]; uint8_t qs[128]  (144 bytes)
static inline void ggml_get_rows_dequant_q4_K_avx512(const char * x, float * y, int64_t k) {
    const __m128i m4 = _mm_set1_epi8(0x0F);
    for (int64_t b = 0; b < k/256; ++b) {
        const uint8_t * blk = (const uint8_t *)(x + b*144);
        ggml_fp16_t dh, mh; memcpy(&dh, blk, 2); memcpy(&mh, blk + 2, 2);
        const float d = GROWS_Q_FP16_TO_FP32(dh), mn = GROWS_Q_FP16_TO_FP32(mh);
        const uint8_t * s = blk + 4;
        const uint8_t * q = blk + 16;
        for (int j = 0; j < 8; ++j) {
            uint8_t sc, m;
            if (j < 4) { sc = s[j] & 63; m = s[j + 4] & 63; }
            else       { sc = (s[j+4] & 0xF) | ((s[j-4] >> 6) << 4); m = (s[j+4] >> 4) | ((s[j] >> 6) << 4); }
            const __m512 vd = _mm512_set1_ps(d * sc);
            const __m512 vm = _mm512_set1_ps(mn * m);
            const uint8_t * qq = q + (j/2)*32;
            for (int h = 0; h < 2; ++h) {
                __m128i v = _mm_loadu_si128((const __m128i *)(qq + 16*h));
                v = (j & 1) ? _mm_and_si128(_mm_srli_epi16(v, 4), m4) : _mm_and_si128(v, m4);
                const __m512 f = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(v));
                _mm512_storeu_ps(y + j*32 + 16*h, _mm512_sub_ps(_mm512_mul_ps(vd, f), vm));
            }
        }
        y += 256;
    }
}

// block_q6_K: uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; fp16 d  (210 bytes)
static inline void ggml_get_rows_dequant_q6_K_avx512(const char * x, float * y, int64_t k) {
    const __m512i m4 = _mm512_set1_epi32(0x0F);
    const __m512i m3 = _mm512_set1_epi32(3);
    const __m512i c32 = _mm512_set1_epi32(32);
    for (int64_t b = 0; b < k/256; ++b) {
        const uint8_t * blk = (const uint8_t *)(x + b*210);
        ggml_fp16_t dh; memcpy(&dh, blk + 208, 2);
        const float d = GROWS_Q_FP16_TO_FP32(dh);
        const uint8_t * ql = blk;
        const uint8_t * qh = blk + 128;
        const int8_t  * sc = (const int8_t *)(blk + 192);
        for (int n = 0; n < 2; ++n) {
            for (int h = 0; h < 2; ++h) {
                const int l = 16*h;
                const __m512i a  = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(ql + l)));
                const __m512i c  = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(ql + l + 32)));
                const __m512i hh = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(qh + l)));
                const __m512i q1 = _mm512_sub_epi32(_mm512_or_si512(_mm512_and_si512(a, m4), _mm512_slli_epi32(_mm512_and_si512(hh, m3), 4)), c32);
                const __m512i q2 = _mm512_sub_epi32(_mm512_or_si512(_mm512_and_si512(c, m4), _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(hh, 2), m3), 4)), c32);
                const __m512i q3 = _mm512_sub_epi32(_mm512_or_si512(_mm512_srli_epi32(a, 4), _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(hh, 4), m3), 4)), c32);
                const __m512i q4 = _mm512_sub_epi32(_mm512_or_si512(_mm512_srli_epi32(c, 4), _mm512_slli_epi32(_mm512_srli_epi32(hh, 6), 4)), c32);
                _mm512_storeu_ps(y + l +  0, _mm512_mul_ps(_mm512_set1_ps(d * sc[h + 0]), _mm512_cvtepi32_ps(q1)));
                _mm512_storeu_ps(y + l + 32, _mm512_mul_ps(_mm512_set1_ps(d * sc[h + 2]), _mm512_cvtepi32_ps(q2)));
                _mm512_storeu_ps(y + l + 64, _mm512_mul_ps(_mm512_set1_ps(d * sc[h + 4]), _mm512_cvtepi32_ps(q3)));
                _mm512_storeu_ps(y + l + 96, _mm512_mul_ps(_mm512_set1_ps(d * sc[h + 6]), _mm512_cvtepi32_ps(q4)));
            }
            y += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}
#endif
