// OPT-155: AVX-512 bitonic argsort on packed (order-preserving f32 key << 32 | idx) u64 keys.
// Produces exactly the same output as the Wave 23C stable radix path (ties broken by ascending index).
#pragma once
#include <stdint.h>
#include <string.h>
#if defined(__AVX512F__)
#include <immintrin.h>

// Returns false (caller falls back) if row has NaN or n not in [1, 512].
static inline bool ggml_argsort_f32_avx512(const float * src, int32_t * dst, int64_t n, bool desc) {
    if (n < 1 || n > 512) {
        return false;
    }
    int np = 8;
    while (np < n) np <<= 1;
    alignas(64) uint64_t buf[512];
    const __m512i sign  = _mm512_set1_epi32((int) 0x80000000u);
    const __m512i dmask = _mm512_set1_epi32(desc ? -1 : 0);
    const __m512i iota  = _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    const __m512i ones  = _mm512_set1_epi32(-1);
    const __m512i inf   = _mm512_set1_epi32(0x7F800000);
    const __m512i abs_m = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512i lo_idx = _mm512_setr_epi32(16,0,17,1,18,2,19,3,20,4,21,5,22,6,23,7);
    const __m512i hi_idx = _mm512_setr_epi32(24,8,25,9,26,10,27,11,28,12,29,13,30,14,31,15);
    for (int64_t j = 0; j < np; j += 16) {
        const int64_t rem = n - j;
        __mmask16 m = rem >= 16 ? (__mmask16) 0xFFFF : rem > 0 ? (__mmask16) ((1u << rem) - 1u) : (__mmask16) 0;
        __m512i u = _mm512_maskz_loadu_epi32(m, src + (rem > 0 ? j : 0));
        if (_mm512_mask_cmpgt_epu32_mask(m, _mm512_and_si512(u, abs_m), inf)) {
            return false; // NaN
        }
        u = _mm512_mask_mov_epi32(u, _mm512_cmpeq_epi32_mask(u, sign), _mm512_setzero_si512()); // -0 -> +0
        const __mmask16 neg = _mm512_test_epi32_mask(u, sign);
        __m512i key = _mm512_mask_xor_epi32(_mm512_xor_si512(u, sign), neg, u, ones);
        key = _mm512_xor_si512(key, dmask);
        key = _mm512_mask_mov_epi32(ones, m, key);          // padding sorts last
        __m512i idx = _mm512_add_epi32(iota, _mm512_set1_epi32((int) j));
        idx = _mm512_mask_mov_epi32(ones, m, idx);
        // interleave (idx low, key high) into u64
        _mm512_store_si512(buf + j,     _mm512_permutex2var_epi32(key, lo_idx, idx));
        if (j + 8 < np) {
            _mm512_store_si512(buf + j + 8, _mm512_permutex2var_epi32(key, hi_idx, idx));
        }
    }
    const __m512i lane = _mm512_setr_epi64(0,1,2,3,4,5,6,7);
    const __m512i p4 = _mm512_xor_si512(lane, _mm512_set1_epi64(4));
    const __m512i p2 = _mm512_xor_si512(lane, _mm512_set1_epi64(2));
    const __m512i p1 = _mm512_xor_si512(lane, _mm512_set1_epi64(1));
#define GGML_AS_CX(v, P, M) do { const __m512i q_ = _mm512_permutexvar_epi64(P, v); \
        v = _mm512_mask_blend_epi64((__mmask8) (M), _mm512_min_epu64(v, q_), _mm512_max_epu64(v, q_)); } while (0)
#define GGML_AS_VX(x, y, asc) do { const __m512i mn_ = _mm512_min_epu64(x, y); const __m512i mx_ = _mm512_max_epu64(x, y); \
        x = (asc) ? mn_ : mx_; y = (asc) ? mx_ : mn_; } while (0)
    for (int k = 2; k <= np; k <<= 1) {
        int jj = k >> 1;
        // fused two-level cross-vector stages (jj, jj/2) on 4 vectors
        for (; jj >= 16; jj >>= 2) {
            const int h = jj >> 1;
            for (int i = 0; i < np; i += 8) {
                if (i & (jj | h)) continue;
                const bool asc = (i & k) == 0;
                __m512i a0 = _mm512_load_si512(buf + i),      a1 = _mm512_load_si512(buf + i + h);
                __m512i a2 = _mm512_load_si512(buf + i + jj), a3 = _mm512_load_si512(buf + i + jj + h);
                GGML_AS_VX(a0, a2, asc); GGML_AS_VX(a1, a3, asc);
                GGML_AS_VX(a0, a1, asc); GGML_AS_VX(a2, a3, asc);
                _mm512_store_si512(buf + i, a0);      _mm512_store_si512(buf + i + h, a1);
                _mm512_store_si512(buf + i + jj, a2); _mm512_store_si512(buf + i + jj + h, a3);
            }
        }
        // remaining jj (8 or less): optional jj==8 stage fused with in-vector 4/2/1 stages
        __mmask8 dk = 0;
        for (int l = 0; l < 8; ++l) if (l & k) dk |= (__mmask8) (1u << l);
        if (jj == 8) {
            for (int i = 0; i < np; i += 16) {
                const bool asc = (i & k) == 0;
                const __mmask8 dm = asc ? 0 : 0xFF;
                __m512i a0 = _mm512_load_si512(buf + i), a1 = _mm512_load_si512(buf + i + 8);
                GGML_AS_VX(a0, a1, asc);
                GGML_AS_CX(a0, p4, 0xF0 ^ dm); GGML_AS_CX(a0, p2, 0xCC ^ dm); GGML_AS_CX(a0, p1, 0xAA ^ dm);
                GGML_AS_CX(a1, p4, 0xF0 ^ dm); GGML_AS_CX(a1, p2, 0xCC ^ dm); GGML_AS_CX(a1, p1, 0xAA ^ dm);
                _mm512_store_si512(buf + i, a0); _mm512_store_si512(buf + i + 8, a1);
            }
        } else {
            for (int i = 0; i < np; i += 8) {
                const __mmask8 dm = k >= 8 ? (__mmask8) ((i & k) ? 0xFF : 0) : dk;
                __m512i a0 = _mm512_load_si512(buf + i);
                if (jj >= 4) GGML_AS_CX(a0, p4, 0xF0 ^ dm);
                if (jj >= 2) GGML_AS_CX(a0, p2, 0xCC ^ dm);
                GGML_AS_CX(a0, p1, 0xAA ^ dm);
                _mm512_store_si512(buf + i, a0);
            }
        }
    }
#undef GGML_AS_CX
#undef GGML_AS_VX
    // extract low 32 bits (idx) of first n entries
    int64_t j = 0;
    for (; j + 8 <= n; j += 8) {
        _mm256_storeu_si256((__m256i *) (dst + j), _mm512_cvtepi64_epi32(_mm512_load_si512(buf + j)));
    }
    for (; j < n; ++j) dst[j] = (int32_t) (uint32_t) buf[j];
    return true;
}
#endif
