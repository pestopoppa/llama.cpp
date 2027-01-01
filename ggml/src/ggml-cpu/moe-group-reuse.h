#pragma once

#include "ggml-cpu.h"
#include "ggml-quants.h"

#include <algorithm>
#include <cmath>
#include <type_traits>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif
#if defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX2__) && defined(__FMA__)
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#undef GGML_COMMON_IMPL_CPP
#define GGML_MOE_ROW_SIMD
#endif

namespace ggml_moe {

constexpr int default_threshold = 4;
enum class route { gpu, direct, reuse };

inline route dispatch(bool resident, int hits, int hit_thresh = default_threshold) {
    return hits >= hit_thresh ? route::reuse : resident ? route::gpu : route::direct;
}

inline void finite_half(const float * src, ggml_fp16_t * dst, int n) {
    constexpr float limit = 65504.0f;
    int i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= n; i += 16) {
        __m512 v = _mm512_loadu_ps(src + i);
        v = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(v, v, _CMP_ORD_Q), v);
        v = _mm512_min_ps(_mm512_set1_ps(limit), _mm512_max_ps(_mm512_set1_ps(-limit), v));
        _mm256_storeu_si256((__m256i *) (dst + i), _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
    }
#endif
    for (; i < n; ++i) {
        const float v = src[i];
        dst[i] = ggml_fp32_to_fp16(std::isnan(v) ? 0.0f : std::min(limit, std::max(-limit, v)));
    }
}

#ifdef GGML_MOE_ROW_SIMD
struct alignas(64) decoded {
    int8_t q[QK_K];
    int16_t scale[8];
    int16_t minimum[8];
    float d, dmin;
};

inline void unpack(decoded & dst, const block_iq4_xs & w) {
    dst.d = ggml_fp16_to_fp32(w.d);
    const __m128i table = _mm_loadu_si128((const __m128i *) kvalues_iq4nl);
    for (int j = 0; j < 8; ++j) {
        const int lo = (w.scales_l[j/2] >> (4*(j%2))) & 15;
        dst.scale[j] = lo + 16*((w.scales_h >> (2*j)) & 3) - 32;
        const __m128i bytes = _mm_loadu_si128((const __m128i *) (w.qs + 16*j));
        const __m128i mask = _mm_set1_epi8(15);
        __m128i * out = (__m128i *) (dst.q + 32*j);
        _mm_store_si128(out, _mm_shuffle_epi8(table, _mm_and_si128(bytes, mask)));
        _mm_store_si128(out + 1, _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(bytes, 4), mask)));
    }
}

inline void unpack(decoded & dst, const block_q4_K & w) {
    dst.d = ggml_fp16_to_fp32(w.d);
    dst.dmin = -ggml_fp16_to_fp32(w.dmin);
    for (int j = 0; j < 4; ++j) {
        const uint8_t a = w.scales[j], b = w.scales[j+4], c = w.scales[j+8];
        dst.scale[j] = a & 63;
        dst.minimum[j] = b & 63;
        dst.scale[j+4] = (c & 15) + 16*(a >> 6);
        dst.minimum[j+4] = (c >> 4) + 16*(b >> 6);
        const __m256i bytes = _mm256_loadu_si256((const __m256i *) (w.qs + 32*j));
        const __m256i mask = _mm256_set1_epi8(15);
        __m256i * out = (__m256i *) (dst.q + 64*j);
        _mm256_store_si256(out, _mm256_and_si256(bytes, mask));
        _mm256_store_si256(out + 1, _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask));
    }
}

inline float reduce4(__m128 v) {
    const __m128 pairs = _mm_add_ps(v, _mm_shuffle_ps(v, v, 0x4e));
    return _mm_cvtss_f32(_mm_add_ss(pairs, _mm_shuffle_ps(pairs, pairs, 0x55)));
}

template<bool iq, int width>
inline void tile(const decoded * row, const block_q8_K * x, int nb, float * out) {
    __m256 sum[width] = {};
    __m128 offset[width] = {};
    for (int b = 0; b < nb; ++b) {
        const decoded & w = row[b];
        __m512i dot[width] = {};
        for (int j = 0; j < 8; j += 2) {
            const __m512i q = _mm512_load_si512(w.q + j*32);
            const __m512i mag = iq ? _mm512_abs_epi8(q) : q;
            const __m512i scale = _mm512_mask_blend_epi16(0xffff0000u,
                    _mm512_set1_epi16(w.scale[j]), _mm512_set1_epi16(w.scale[j+1]));
            for (int t = 0; t < width; ++t) {
                __m512i v = _mm512_loadu_si512(x[t*nb+b].qs + j*32);
                if (iq) {
                    // Match ggml's byte sign transfer, including wraparound for -128.
                    v = _mm512_mask_sub_epi8(v, _mm512_movepi8_mask(q), _mm512_setzero_si512(), v);
                }
                const __m512i pairs = _mm512_maddubs_epi16(mag, v);
                dot[t] = _mm512_add_epi32(dot[t], _mm512_madd_epi16(pairs, scale));
            }
        }
        for (int t = 0; t < width; ++t) {
            const block_q8_K & y = x[t*nb+b];
            const __m256i lanes = _mm256_add_epi32(_mm512_extracti32x8_epi32(dot[t], 1),
                                                    _mm512_castsi512_si256(dot[t]));
            sum[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(lanes), _mm256_set1_ps(w.d*y.d), sum[t]);
            if (!iq) {
                const __m128i * p = (const __m128i *) y.bsums;
                const __m128i sub = _mm_hadd_epi16(_mm_loadu_si128(p), _mm_loadu_si128(p+1));
                const __m128i m = _mm_madd_epi16(sub, _mm_loadu_si128((const __m128i *) w.minimum));
                offset[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(m), _mm_set1_ps(w.dmin*y.d), offset[t]);
            }
        }
    }
    for (int t = 0; t < width; ++t) {
        out[t] = reduce4(_mm_add_ps(_mm256_castps256_ps128(sum[t]), _mm256_extractf128_ps(sum[t], 1)));
        if (!iq) {
            out[t] += reduce4(offset[t]);
        }
    }
}
#endif

// One expert row, with the selected tokens packed consecutively in x.
template<class W>
inline void project(const W * weights, const W * up, const block_q8_K * x, int k, int hits,
                    float * out, int hit_thresh = default_threshold) {
    constexpr bool iq = std::is_same<W, block_iq4_xs>::value;
    static_assert(iq || std::is_same<W, block_q4_K>::value, "unsupported MoE row");
    GGML_ASSERT(k > 0 && k % QK_K == 0);
    const int nb = k/QK_K;
    const auto direct = ggml_get_type_traits_cpu(iq ? GGML_TYPE_IQ4_XS : GGML_TYPE_Q4_K)->vec_dot;
#ifdef GGML_MOE_ROW_SIMD
    constexpr int capacity = 7168/QK_K;
    alignas(64) decoded rows[2][capacity];
    const bool reuse = nb <= capacity && dispatch(false, hits, hit_thresh) == route::reuse;
    if (reuse) {
        for (int b = 0; b < nb; ++b) {
            unpack(rows[0][b], weights[b]);
            if (up) {
                unpack(rows[1][b], up[b]);
            }
        }
    }
#else
    (void) hit_thresh;
#endif
    for (int start = 0; start < hits; start += 16) {
        const int n = std::min(16, hits - start);
        alignas(64) float u[16];
        for (int r = 0; r < (up ? 2 : 1); ++r) {
            float * dst = r ? u : out + start;
            int t = 0;
#ifdef GGML_MOE_ROW_SIMD
            if (reuse) {
                const block_q8_K * input = x + start*nb;
                if (iq && n == 16) {
                    tile<iq, 16>(rows[r], input, nb, dst);
                    t = 16;
                }
                for (; t + 8 <= n; t += 8) {
                    tile<iq, 8>(rows[r], input + t*nb, nb, dst + t);
                }
                if (t + 4 <= n) {
                    tile<iq, 4>(rows[r], input + t*nb, nb, dst + t);
                    t += 4;
                }
                for (; t < n; ++t) {
                    tile<iq, 1>(rows[r], input + t*nb, nb, dst + t);
                }
            }
#endif
            for (; t < n; ++t) {
                direct(k, dst + t, 0, r ? up : weights, 0, x + (start+t)*nb, 0, 1);
            }
        }
        if (up) {
            for (int t = 0; t < n; ++t) {
                float & gate = out[start+t];
                gate = (gate / (1.0f + std::exp(-gate))) * u[t];
            }
        }
    }
}

} // namespace ggml_moe
