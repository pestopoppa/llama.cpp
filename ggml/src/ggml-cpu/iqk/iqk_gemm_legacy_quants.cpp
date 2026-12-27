#include <cstring>

#include "iqk_gemm_legacy_quants.h"

#include <atomic>
#include <algorithm>
#include <cstdio>
#include <type_traits>
#include <vector>

#ifdef IQK_IMPLEMENT

#include "ggml-impl.h"
#include "iqk_utils.h"

#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

//
// ============================== Legacy quants
//

#ifdef __x86_64__

namespace {

struct DotHelper {
    const __m256i m1 = _mm256_set1_epi16(1);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    inline __m256i dot(__m256i x, __m256i y) const {
        return _mm256_dpbusd_epi32(_mm256_setzero_si256(), x, y);
    }
#else
    inline __m256i dot(__m256i x, __m256i y) const {
        return _mm256_madd_epi16(m1, _mm256_maddubs_epi16(x, y));
    }
#endif
};

struct SignedDot {
    DotHelper helper;
    inline __m256i compute(__m256i x, __m256i y) const {
        return helper.dot(_mm256_sign_epi8(x, x), _mm256_sign_epi8(y, x));
    }
};
struct UnsignedDot {
    DotHelper helper;
    inline __m256i compute(__m256i x, __m256i y) const {
        return helper.dot(x, y);
    }
};

template <typename Q8, typename Q8x4, typename Dot, bool can_pack = true> struct Sum4 {
    Dot dot;
    inline __m256i compute(const __m256i * qx, const Q8 * y) const {
        const Q8x4 * y4 = (const Q8x4 *)y;
        const __m256i p0 = dot.compute(qx[0], _mm256_loadu_si256((const __m256i *)y4->qs+0)); // 8x block 0
        const __m256i p1 = dot.compute(qx[1], _mm256_loadu_si256((const __m256i *)y4->qs+1)); // 8x block 1
        const __m256i p2 = dot.compute(qx[2], _mm256_loadu_si256((const __m256i *)y4->qs+2)); // 8x block 2
        const __m256i p3 = dot.compute(qx[3], _mm256_loadu_si256((const __m256i *)y4->qs+3)); // 8x block 3
        if constexpr (can_pack) {
            const __m256i p01 = _mm256_madd_epi16(dot.helper.m1, _mm256_packs_epi32(p0, p1));    // 0,0, 1,1, 0,0, 1,1
            const __m256i p23 = _mm256_madd_epi16(dot.helper.m1, _mm256_packs_epi32(p2, p3));    // 2,2, 3,3, 2,2, 3,3
            return _mm256_madd_epi16(dot.helper.m1, _mm256_packs_epi32(p01, p23)); // 0,1,2,3, 0,1,2,3
        } else {
            // Note to myself: this is much faster than using _mm256_hadd_epi32()
            auto p01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1)); // 0,1, 0,1, 0,1, 0,1
            auto p23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2, p3), _mm256_unpackhi_epi32(p2, p3)); // 2,3, 2,3, 2,3, 2,3
            return _mm256_add_epi32(_mm256_unpacklo_epi64(p01, p23), _mm256_unpackhi_epi64(p01, p23)); // 0,1,2,3, 0,1,2,3
        }
    }
    inline __m256i compute(__m256i x, __m256i y) const { return dot.compute(x, y); }
};

template <typename Q8, typename Q8x4> struct Sum4q4 {
    inline __m256i compute(const __m256i * qx, const Q8 * y) const {
        const Q8x4 * y4 = (const Q8x4 *)y;
        auto p0 = _mm256_maddubs_epi16(qx[0], _mm256_loadu_si256((const __m256i *)y4->qs+0)); // 16x block 0
        auto p1 = _mm256_maddubs_epi16(qx[1], _mm256_loadu_si256((const __m256i *)y4->qs+1)); // 16x block 1
        auto p2 = _mm256_maddubs_epi16(qx[2], _mm256_loadu_si256((const __m256i *)y4->qs+2)); // 16x block 2
        auto p3 = _mm256_maddubs_epi16(qx[3], _mm256_loadu_si256((const __m256i *)y4->qs+3)); // 16x block 3
        auto p01 = _mm256_add_epi16(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1)); // 0,0, 1,1, 0,0, 1,1, 0,0, 1,1, 0,0, 1,1
        auto p23 = _mm256_add_epi16(_mm256_unpacklo_epi32(p2, p3), _mm256_unpackhi_epi32(p2, p3)); // 2,2, 3,3, 2,2, 3,3, 2,2, 3,3, 2,2, 3,3
        auto p0123 = _mm256_add_epi16(_mm256_unpacklo_epi64(p01, p23), _mm256_unpackhi_epi64(p01, p23)); // 0,0, 1,1, 2,2, 3,3, 0,0, 1,1, 2,2, 3,3
        return _mm256_madd_epi16(_mm256_set1_epi16(1), p0123);
    }
    inline __m256i compute(__m256i x, __m256i y) const { return _mm256_madd_epi16(_mm256_set1_epi16(1), _mm256_maddubs_epi16(x, y)); }
};

inline __m256 convert_scales(const uint16_t * scales) {
    auto aux_d = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)scales)), 16));
    auto aux_m = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)(scales+4))));
    return _mm256_set_m128(_mm_mul_ps(aux_d, aux_m), aux_d);
}

// C6-IQKQ8PF-FP16S: Q8_2_X4 layout whose d slot holds an FP16 (not BF16) scale: activations quantized with
// ggml's own quantize_row_q8_0 (bit-identical codes and scale to the native Q8_0 path), s = int16 block sum.
inline __m256 convert_scales_h(const uint16_t * scales) {
    auto aux_d = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)scales));
    auto aux_m = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)(scales+4))));
    return _mm256_set_m128(_mm_mul_ps(aux_d, aux_m), aux_d);
}

template <bool fp16_scale> inline __m256 convert_scales_T(const uint16_t * scales) {
    if constexpr (fp16_scale) return convert_scales_h(scales); else return convert_scales(scales);
}

inline __m128 convert_scales_s(const uint16_t * scales) {
    return _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)scales)), 16));
}

struct ScaleHelperQ8_0 {
    inline __m128 prepare4(const block_q8_0 * y) {
        const block_q8_0_x4 * y4 = (const block_q8_0_x4 *)y;
        return _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)y4->d));
    }
    inline __m128 prepare4(__m128 other_scales, const block_q8_0 * y) {
        return _mm_mul_ps(other_scales, prepare4(y));
    }
    template <typename Q> inline float prepare1(const Q * y) const { return GGML_FP16_TO_FP32(y->d); }
    template <typename Q> inline float prepare1(float d, const Q * y) const { return d*prepare1(y); }
};

struct ScaleHelperQ_0 {
    ggml_half scales8[4];
    template <typename Q>
    inline __m128 prepare4(const Q * y) {
        for (int j = 0; j < 4; ++j) scales8[j] = y[j].d;
        return _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)scales8));
    }
    template <typename Q>
    inline __m128 prepare4(__m128 other_scales, const Q * y) {
        return _mm_mul_ps(other_scales, prepare4<Q>(y));
    }
    template <typename Q> inline float prepare1(const Q * y) const { return GGML_FP16_TO_FP32(y->d); }
    template <typename Q> inline float prepare1(float d, const Q * y) const { return d*prepare1(y); }
};

struct ScaleHelperQ8_2S {
    template <typename Q>
    inline __m128 prepare4(const Q * y) {
        const block_q8_2_x4 * y4 = (const block_q8_2_x4 *)y;
        return convert_scales_s((const uint16_t *)y4->d);
    }
    template <typename Q>
    inline __m128 prepare4(__m128 other_scales, const Q * y) {
        return _mm_mul_ps(other_scales, prepare4<Q>(y));
    }
    template <typename Q> static inline float prepare1(const Q * y) { return GGML_BF16_TO_FP32(ggml_bf16_t{y->d}); }
    template <typename Q> static inline float prepare1(float d, const Q * y) { return d*prepare1(y); }
};

static inline __m128 iqk_e8m0_to_fp32_half_x4(uint8_t e0, uint8_t e1, uint8_t e2, uint8_t e3) {
#ifdef __SSE4_1__
    const __m128i e    = _mm_set_epi32((int) e3, (int) e2, (int) e1, (int) e0);
    const __m128i norm = _mm_slli_epi32(_mm_sub_epi32(e, _mm_set1_epi32(1)), 23);
    const __m128i is_0 = _mm_cmpeq_epi32(e, _mm_setzero_si128());
    const __m128i is_1 = _mm_cmpeq_epi32(e, _mm_set1_epi32(1));
    __m128i bits = _mm_blendv_epi8(norm, _mm_set1_epi32(0x00200000), is_0);
    bits         = _mm_blendv_epi8(bits, _mm_set1_epi32(0x00400000), is_1);
    return _mm_castsi128_ps(bits);
#else
    float s[4] = {
        GGML_E8M0_TO_FP32_HALF(e0), GGML_E8M0_TO_FP32_HALF(e1),
        GGML_E8M0_TO_FP32_HALF(e2), GGML_E8M0_TO_FP32_HALF(e3),
    };
    return _mm_loadu_ps(s);
#endif
}

struct ScaleHelperQ_0_MXFP4 {
    template <typename Q>
    inline __m128 prepare4(const Q * y) {
        return iqk_e8m0_to_fp32_half_x4(y[0].e, y[1].e, y[2].e, y[3].e);
    }
    template <typename Q>
    inline __m128 prepare4(__m128 other_scales, const Q * y) {
        return _mm_mul_ps(other_scales, prepare4<Q>(y));
    }
    template <typename Q> inline float prepare1(const Q * y) const { return GGML_E8M0_TO_FP32_HALF(y->e); }
    template <typename Q> inline float prepare1(float d, const Q * y) const { return d*prepare1(y); }
};

template <int min_value>
struct ScaleHelperQ_0_1 {
    ggml_half scales8[4];
    template <typename Q>
    inline __m256 prepare4(const Q * y) {
        for (int j = 0; j < 4; ++j) scales8[j] = y[j].d;
        auto s4 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)scales8));
        return _mm256_set_m128(_mm_mul_ps(s4, min), s4);
    }
    template <typename Q>
    inline __m256 prepare4(__m256 other_scales, const Q * y) {
        return _mm_mul256_ps(other_scales, prepare4<Q>(y));
    }
    template <typename Q> inline std::pair<float, float> prepare1(const Q * y) const {
        float d = GGML_FP16_TO_FP32(y->d);
        return std::make_pair(d, -d*float(min_value));
    }
    std::pair<float, float> inline prepare1(const std::pair<float, float>& dm, const block_q8_1 * y) const {
        return std::make_pair(dm.first*GGML_FP16_TO_FP32(y->d), dm.second*GGML_FP16_TO_FP32(y->s));
    }
    const __m128 min = _mm_set1_ps(float(-min_value));
};

template <int min_value>
struct ScaleHelperQ_0_1_MXFP4 {
    template <typename Q>
    inline __m256 prepare4(const Q * y) {
        auto s4 = iqk_e8m0_to_fp32_half_x4(y[0].e, y[1].e, y[2].e, y[3].e);
        return _mm256_set_m128(_mm_mul_ps(s4, min), s4);
    }
    template <typename Q>
    inline __m256 prepare4(__m256 other_scales, const Q * y) {
        return _mm_mul256_ps(other_scales, prepare4<Q>(y));
    }
    template <typename Q> inline std::pair<float, float> prepare1(const Q * y) const {
        float d = GGML_E8M0_TO_FP32_HALF(y->e);
        return std::make_pair(d, -d*float(min_value));
    }
    std::pair<float, float> inline prepare1(const std::pair<float, float>& dm, const block_q8_1 * y) const {
        return std::make_pair(dm.first*GGML_FP16_TO_FP32(y->d), dm.second*GGML_FP16_TO_FP32(y->s));
    }
    const __m128 min = _mm_set1_ps(float(-min_value));
};

struct ScaleHelperQ8_1 {
    template <typename Q>
    inline __m256 prepare4(const Q * y) {
        const block_q8_1_x4 * y4 = (const block_q8_1_x4 *)y;
        return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)y4->d));
    }
    template <typename Q>
    inline __m256 prepare4(__m256 other_scales, const Q * y) {
        return _mm256_mul_ps(other_scales, prepare4<Q>(y));
    }
    template <typename Q> inline std::pair<float, float> prepare1(const Q * y) const {
        return std::make_pair(GGML_FP16_TO_FP32(y->d), GGML_FP16_TO_FP32(y->m));
    }
    template <typename Q> inline std::pair<float, float> prepare1(const std::pair<float, float>& dm, const Q * y) const {
        return std::make_pair(dm.first*GGML_FP16_TO_FP32(y->d), dm.second*GGML_FP16_TO_FP32(y->m));
    }
    std::pair<float, float> inline prepare1(const std::pair<float, float>& dm, const block_q8_1 * y) const {
        return std::make_pair(dm.first*GGML_FP16_TO_FP32(y->d), dm.second*GGML_FP16_TO_FP32(y->s));
    }
};

struct ScaleHelperQ8_2 {
    template <typename Q>
    inline __m256 prepare4(const Q * y) {
        const block_q8_2_x4 * y4 = (const block_q8_2_x4 *)y;
        return convert_scales((const uint16_t *)y4->d);
    }
    template <typename Q>
    inline __m256 prepare4(__m256 other_scales, const Q * y) {
        return _mm256_mul_ps(other_scales, prepare4<Q>(y));
    }
    template <typename Q> static inline std::pair<float, float> prepare1(const Q * y) {
        float   d = GGML_BF16_TO_FP32(ggml_bf16_t{y->d});
        int16_t m = *(const int16_t *)&y->s;
        return std::make_pair(d, d*m);
    }
    static inline std::pair<float, float> prepare1(const std::pair<float, float>& dm, const block_q8_2 * y) {
        auto d = prepare1(y);
        return std::make_pair(dm.first*d.first, dm.second*d.second);
    }
};

struct ScaleHelperQ8_2H {   // C6-IQKQ8PF-FP16S: fp16 d variant of ScaleHelperQ8_2
    template <typename Q>
    inline __m256 prepare4(const Q * y) {
        const block_q8_2_x4 * y4 = (const block_q8_2_x4 *)y;
        return convert_scales_h((const uint16_t *)y4->d);
    }
    template <typename Q>
    inline __m256 prepare4(__m256 other_scales, const Q * y) {
        return _mm256_mul_ps(other_scales, prepare4<Q>(y));
    }
    template <typename Q> static inline std::pair<float, float> prepare1(const Q * y) {
        float   d = GGML_FP16_TO_FP32(y->d);
        int16_t m = *(const int16_t *)&y->s;
        return std::make_pair(d, d*m);
    }
    static inline std::pair<float, float> prepare1(const std::pair<float, float>& dm, const block_q8_2 * y) {
        auto d = prepare1(y);
        return std::make_pair(dm.first*d.first, dm.second*d.second);
    }
};

struct ScaleHelperQ_1 {
    uint32_t scales8[4];
    const __m128i shuffle = _mm_set_epi16(0x0f0e, 0x0b0a, 0x0706, 0x0302, 0x0d0c, 0x0908, 0x0504, 0x0100);

    template <typename Q>
    inline __m256 prepare4(const Q * y) {
        for (int j = 0; j < 4; ++j) {
            // it is slightly faster to directly dereference (const uint32 *)&y[j].d, but some compilers
            // complain that this breaks strict-aliasing rules.
            memcpy(scales8 + j, &y[j].d, sizeof(uint32_t));
        }
        return _mm256_cvtph_ps(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)scales8), shuffle));
    }

    template <typename Q>
    inline __m256 prepare4(__m256 other_scales, const Q * y) {
        return _mm256_mul_ps(other_scales, prepare4<Q>(y));
    }

    template <typename Q> inline std::pair<float, float> prepare1(const Q * y) const {
        return std::make_pair(GGML_FP16_TO_FP32(y->d), GGML_FP16_TO_FP32(y->m));
    }
    template <typename Q> inline std::pair<float, float> prepare1(const std::pair<float, float>& dm, const Q * y) const {
        return std::make_pair(dm.first*GGML_FP16_TO_FP32(y->d), dm.second*GGML_FP16_TO_FP32(y->m));
    }
    std::pair<float, float> inline prepare1(const std::pair<float, float>& dm, const block_q8_1 * y) const {
        return std::make_pair(dm.first*GGML_FP16_TO_FP32(y->d), dm.second*GGML_FP16_TO_FP32(y->s));
    }
};

struct MinusType0 {
    inline __m256 compute(__m128 d, int) const { return _mm256_set_m128(d, d); }
    inline float compute(float d, int) const { return d; }
    inline float result(__m256 acc, int) const { return hsum_float_8(acc); }
    inline __m256 vresult(__m256 acc, int) const { return acc; }
};

template <int nrc_y> struct MinusType1 {
    __m128 accm[nrc_y];
    MinusType1() { for (int iy = 0; iy < nrc_y; ++iy) accm[iy] = _mm_setzero_ps(); }
    inline __m256 compute(__m256 dm, int iy) {
        const __m128 d = _mm256_castps256_ps128(dm);
        const __m128 m = _mm256_extractf128_ps(dm, 1);
        accm[iy] = _mm_add_ps(accm[iy], m);
        return _mm256_set_m128(d, d);
    }
    inline float compute(const std::pair<float, float>& dm, int iy) {
        accm[iy] = _mm_add_ps(accm[iy], _mm_set1_ps(dm.second*0.25f));
        return dm.first;
    }
    inline float result(__m256 acc, int iy) const {
        const __m128 sum = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        return hsum_float_4(_mm_add_ps(sum, accm[iy]));
    }
    inline __m256 vresult(__m256 acc, int iy) const {
        return _mm256_add_ps(acc, _mm256_insertf128_ps(_mm256_setzero_ps(), accm[iy], 0));
    }
};

template <typename Minus, int nrc_y, bool is_multiple_of_4> struct AccumT {
    __m256 acc[nrc_y];
    Minus accm;
    AccumT() {  for (int iy = 0; iy < nrc_y; ++iy) acc[iy] = _mm256_setzero_ps(); }
    template <typename Unpacker, typename Scales, typename Sum, typename Q8>
    inline void compute(int nb, Unpacker& unp, Scales& scales, Sum& sum, const Q8 ** y, const DataInfo& info, int ix) {
        auto qx = unp.quants();
        __m256 dall[nrc_y];
        for (int i = 0; i < nb/4; ++i) {
            auto other_scales = unp.set_block_4(i);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto s12 = scales.prepare4(other_scales, y[iy] + 4*i);
                dall[iy] = accm.compute(s12, iy);
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto pall = sum.compute(qx, y[iy] + 4*i);
                acc[iy] = _mm256_fmadd_ps(dall[iy], _mm256_cvtepi32_ps(pall), acc[iy]);
            }
        }
        if (!is_multiple_of_4) {
            for (int i = 4*(nb/4); i < nb; ++i) {
                auto other_scales = unp.set_block(i);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto s12 = scales.prepare1(other_scales, y[iy] + i);
                    auto d = accm.compute(s12, iy);
                    const __m256i p0 = sum.compute(qx[0], _mm256_loadu_si256((const __m256i *)y[iy][i].qs));
                    acc[iy] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(p0), acc[iy]);
                }
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, accm.result(acc[iy], iy));
        }
    }
    template <typename Unpacker, typename Scales, typename Sum, typename Q8>
    inline void compute(int nb, Unpacker& unp, Scales& scales, Sum& sum, const Q8 ** y, __m256 * result) {
        auto qx = unp.quants();
        __m256 dall[nrc_y];
        for (int i = 0; i < nb/4; ++i) {
            auto other_scales = unp.set_block_4(i);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto s12 = scales.prepare4(other_scales, y[iy] + 4*i);
                dall[iy] = accm.compute(s12, iy);
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto pall = sum.compute(qx, y[iy] + 4*i);
                acc[iy] = _mm256_fmadd_ps(dall[iy], _mm256_cvtepi32_ps(pall), acc[iy]);
            }
        }
        if (!is_multiple_of_4) {
            for (int i = 4*(nb/4); i < nb; ++i) {
                auto other_scales = unp.set_block(i);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto s12 = scales.prepare1(other_scales, y[iy] + i);
                    auto d = accm.compute(s12, iy);
                    const __m256i p0 = sum.compute(qx[0], _mm256_loadu_si256((const __m256i *)y[iy][i].qs));
                    acc[iy] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(p0), acc[iy]);
                }
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            result[iy] = accm.vresult(acc[iy], iy);
        }
    }
};

template <int nrc_y, bool is_multiple_of_4>
using AccumType0 = AccumT<MinusType0, nrc_y, is_multiple_of_4>;

template <int nrc_y, bool is_multiple_of_4>
using AccumType1 = AccumT<MinusType1<nrc_y>, nrc_y, is_multiple_of_4>;

using Sum4TypeQ80 = Sum4<block_q8_0, block_q8_0_x4, SignedDot, false>;
using Sum4TypeQ82 = Sum4<block_q8_2, block_q8_2_x4, UnsignedDot, false>;
using Sum4TypeQ82S = Sum4<block_q8_2, block_q8_2_x4, SignedDot, false>;

template <typename Unpacker, typename AccumType, typename Scales, typename Q8, int nrc_y>
void mul_mat_qX_q8_Helper(int nb, const void * vx, size_t bx, const DataInfo& info, const Q8 ** y, int nrc_x) {
    Unpacker unp(vx, bx);
    typename Unpacker::Sum4T sum4;
    Scales scales;
    for (int ix = 0; ix < nrc_x; ++ix) {
        unp.set_row(ix);
        AccumType accum;
        accum.compute(nb, unp, scales, sum4, y, info, ix);
    }
}

template <typename Unpacker, typename AccumType, typename Scales, typename Q8, int nrc_y>
void mul_mat_qX_q8_Helper_x2(int nb, const void * vx, size_t bx, const DataInfo& info, const Q8 ** y, int nrc_x) {
    GGML_ASSERT(nrc_x%2 == 0);
    Unpacker unp(vx, bx);
    typename Unpacker::Sum4T sum4;
    Scales scales;
    for (int ix = 0; ix < nrc_x; ix += 2) {
        unp.set_row(ix);
        AccumType accum;
        accum.compute(nb, unp, scales, sum4, y, info, ix);
    }
}

template <typename Unpacker, int nrc_y, typename Block = block_q8_0>
void mul_mat_qX_0_q8_0_T(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    assert(n%Unpacker::block_size() == 0);
    Q8<nrc_y, Block> q8(info);
    int nb = n/Unpacker::block_size();
    if constexpr (std::is_same_v<Block, block_q8_2>) {
        if (nb%4 == 0) {
            mul_mat_qX_q8_Helper<Unpacker, AccumType0<nrc_y, true>, ScaleHelperQ8_2S, Block, nrc_y>(
                    nb, vx, bx, info, q8.y, nrc_x);
        } else {
            mul_mat_qX_q8_Helper<Unpacker, AccumType0<nrc_y, false>, ScaleHelperQ8_2S, Block, nrc_y>(
                    nb, vx, bx, info, q8.y, nrc_x);
        }
    }
    else {
        if (nb%4 == 0) {
            mul_mat_qX_q8_Helper<Unpacker, AccumType0<nrc_y, true>, ScaleHelperQ8_0, Block, nrc_y>(
                    nb, vx, bx, info, q8.y, nrc_x);
        } else {
            mul_mat_qX_q8_Helper<Unpacker, AccumType0<nrc_y, false>, ScaleHelperQ8_0, Block, nrc_y>(
                    nb, vx, bx, info, q8.y, nrc_x);
        }
    }
}

template <typename Unpacker, int nrc_y>
void mul_mat_qX_0_q8_2_T(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    assert(n%Unpacker::block_size() == 0);
    Q8<nrc_y, block_q8_2> q8(info);
    int nb = n/Unpacker::block_size();
    if (nb%4 == 0) {
        mul_mat_qX_q8_Helper<Unpacker, AccumType0<nrc_y, true>, ScaleHelperQ8_0, block_q8_0, nrc_y>(
                nb, vx, bx, info, q8.y, nrc_x
        );
    } else {
        mul_mat_qX_q8_Helper<Unpacker, AccumType0<nrc_y, false>, ScaleHelperQ8_0, block_q8_0, nrc_y>(
                nb, vx, bx, info, q8.y, nrc_x
        );
    }
}

template <typename Unpacker, int nrc_y, int nrc_x>
void mul_mat_qX_0_q8_0_Tx(int n, const void * vx, size_t bx, const DataInfo& info, int) {
    static_assert(8%nrc_y == 0);
    Q8<nrc_y, block_q8_2> q8(info);
    int nb = n/Unpacker::block_size();
    Unpacker unp(vx, bx);
    typename Unpacker::Sum4T sum4;
    ScaleHelperQ8_2S scales;
    __m256 result[8];
    auto store = [&info, &result] (int ix0) {
        if constexpr (nrc_y == 1) {
            info.store(ix0, 0, hsum_float_8x8(result));
        }
        else if constexpr (nrc_y == 2) {
            auto value = hsum_float_8x8(result);
            auto value1 = _mm256_extractf128_ps(value, 1);
            info.store(ix0, 0, _mm_shuffle_ps(_mm256_castps256_ps128(value), value1, 0x88));
            info.store(ix0, 1, _mm_shuffle_ps(_mm256_castps256_ps128(value), value1, 0xdd));
        }
        else {
            float val[8];
            _mm256_storeu_ps(val, hsum_float_8x8(result));
            for (int iy = 0; iy < nrc_y; ++iy) for (int ix = 0; ix < 8/nrc_y; ++ix) info.store(ix0+ix, iy, val[nrc_y*ix+iy]);
        }
    };
    if (nb%4 == 0) {
        for (int ix0 = 0; ix0 < nrc_x; ix0 += 8/nrc_y) {
            for (int ix = 0; ix < 8/nrc_y; ++ix) {
                unp.set_row(ix0 + ix);
                AccumType0<nrc_y, true> accum;
                accum.compute(nb, unp, scales, sum4, q8.y, result + nrc_y*ix);
            }
            store(ix0);
        }
    } else {
        for (int ix0 = 0; ix0 < nrc_x; ix0 += 8/nrc_y) {
            for (int ix = 0; ix < 8/nrc_y; ++ix) {
                unp.set_row(ix0 + ix);
                AccumType0<nrc_y, false> accum;
                accum.compute(nb, unp, scales, sum4, q8.y, result + nrc_y*ix);
            }
            store(ix0);
        }
    }
}

template <typename Unpacker, int nrc_y>
void mul_mat_qX_1_q8_1_T(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    assert(n%Unpacker::block_size() == 0);
    Q8<nrc_y, block_q8_1> q8(info);
    int nb = n/Unpacker::block_size();
    if (nb%4 == 0) {
        mul_mat_qX_q8_Helper<Unpacker, AccumType1<nrc_y, true>, ScaleHelperQ8_1, block_q8_1, nrc_y>(
                nb, vx, bx, info, q8.y, nrc_x
        );
    } else {
        mul_mat_qX_q8_Helper<Unpacker, AccumType1<nrc_y, false>, ScaleHelperQ8_1, block_q8_1, nrc_y>(
                nb, vx, bx, info, q8.y, nrc_x
        );
    }
}

template <typename Unpacker, typename ScaleHelper, int nrc_y>
void mul_mat_qX_1_q8_2_impl(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    assert(n%Unpacker::block_size() == 0);
    Q8<nrc_y, block_q8_2> q8(info);
    int nb = n/Unpacker::block_size();
    if (nb%4 == 0) {
        mul_mat_qX_q8_Helper<Unpacker, AccumType1<nrc_y, true>, ScaleHelper, block_q8_2, nrc_y>(
                nb, vx, bx, info, q8.y, nrc_x
        );
    } else {
        mul_mat_qX_q8_Helper<Unpacker, AccumType1<nrc_y, false>, ScaleHelper, block_q8_2, nrc_y>(
                nb, vx, bx, info, q8.y, nrc_x
        );
    }
}
template <typename Unpacker, int nrc_y>
void mul_mat_qX_1_q8_2_T(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    mul_mat_qX_1_q8_2_impl<Unpacker, ScaleHelperQ8_2, nrc_y>(n, vx, bx, info, nrc_x);
}
template <typename Unpacker, int nrc_y>
void mul_mat_qX_1_q8_2H_T(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    mul_mat_qX_1_q8_2_impl<Unpacker, ScaleHelperQ8_2H, nrc_y>(n, vx, bx, info, nrc_x);
}

template <typename Unpacker, int nrc_y, int nrc_x>
void mul_mat_qX_0_q8_2_Tx(int n, const void * vx, size_t bx, const DataInfo& info, int) {
    static_assert(8%nrc_y == 0);
    Q8<nrc_y, block_q8_2> q8(info);
    int nb = n/Unpacker::block_size();
    Unpacker unp(vx, bx);
    typename Unpacker::Sum4T sum4;
    ScaleHelperQ8_2 scales;
    __m256 result[8];
    auto store = [&info, &result] (int ix0) {
        if constexpr (nrc_y == 1) {
            info.store(ix0, 0, hsum_float_8x8(result));
        }
        else if constexpr (nrc_y == 2) {
            auto value = hsum_float_8x8(result);
            auto value1 = _mm256_extractf128_ps(value, 1);
            info.store(ix0, 0, _mm_shuffle_ps(_mm256_castps256_ps128(value), value1, 0x88));
            info.store(ix0, 1, _mm_shuffle_ps(_mm256_castps256_ps128(value), value1, 0xdd));
        }
        else {
            float val[8];
            _mm256_storeu_ps(val, hsum_float_8x8(result));
            for (int iy = 0; iy < nrc_y; ++iy) for (int ix = 0; ix < 8/nrc_y; ++ix) info.store(ix0+ix, iy, val[nrc_y*ix+iy]);
        }
    };
    if (nb%4 == 0) {
        for (int ix0 = 0; ix0 < nrc_x; ix0 += 8/nrc_y) {
            for (int ix = 0; ix < 8/nrc_y; ++ix) {
                unp.set_row(ix0 + ix);
                AccumType1<nrc_y, true> accum;
                accum.compute(nb, unp, scales, sum4, q8.y, result + nrc_y*ix);
            }
            store(ix0);
        }
    } else {
        for (int ix0 = 0; ix0 < nrc_x; ix0 += 8/nrc_y) {
            for (int ix = 0; ix < 8/nrc_y; ++ix) {
                unp.set_row(ix0 + ix);
                AccumType1<nrc_y, false> accum;
                accum.compute(nb, unp, scales, sum4, q8.y, result + nrc_y*ix);
            }
            store(ix0);
        }
    }
}

struct Dequantizer4bit {
    const __m256i m4 = _mm256_set1_epi8(0xf);
    inline __m256i dequant(const uint8_t * qs) const {
        const __m128i aux128 = _mm_loadu_si128((const __m128i *)qs);
        return _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(aux128, 4), aux128), m4);
    }
};

struct Q8_0_Dequantizer {
    inline __m256i dequant(const block_q8_0 * x) const {
        return _mm256_loadu_si256((const __m256i *)x->qs);
    }
};

struct Q8_0_1_Dequantizer {
    inline __m256i dequant(const block_q8_0 * x) const {
        return _mm256_add_epi8(_mm256_set1_epi8(127), _mm256_loadu_si256((const __m256i *)x->qs));
    }
};

struct Q4_0_Dequantizer {
    Dequantizer4bit b4;
    const __m256i m8 = _mm256_set1_epi8(-8);
    inline __m256i dequant(const block_q4_0 * x) const {
        return _mm256_add_epi8(b4.dequant(x->qs), m8);
    }
};

struct Q4_0_1_Dequantizer {
    Dequantizer4bit b4;
    inline __m256i dequant(const block_q4_0 * x) const {
        return b4.dequant(x->qs);
    }
};

struct IQ4_NL_DequantizerU {
    Dequantizer4bit b4;
    const __m256i values = load_iq4nl_values_256();
    inline __m256i dequant(const block_iq4_nl * x) const {
        return _mm256_shuffle_epi8(values, b4.dequant(x->qs));
    }
};

struct IQ4_NL_DequantizerS {
    Dequantizer4bit b4;
    const __m256i values = load_iq4k_values_256();
    inline __m256i dequant(const block_iq4_nl * x) const {
        return _mm256_shuffle_epi8(values, b4.dequant(x->qs));
    }
};

//=============================
static inline __m128i load_unsigned_mxfp4_values_128() {
    static const uint8_t kvalues_mxfp4_unsigned[16] = {12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0};
    return _mm_loadu_si128((const __m128i *)kvalues_mxfp4_unsigned);
}

static inline __m256i load_unsigned_mxfp4_values_256() {
    auto val128 = load_unsigned_mxfp4_values_128();
    return MM256_SET_M128I(val128, val128);
}

#ifdef HAVE_FANCY_SIMD
static inline __m512i load_unsigned_mxfp4_values_512() {
    auto val256 = load_unsigned_mxfp4_values_256();
    return _mm512_inserti32x8(_mm512_castsi256_si512(val256), val256, 1);
}
#endif

static inline __m128i load_mxfp4_values_128() {
    return _mm_loadu_si128((const __m128i *)kvalues_mxfp4);
}

static inline __m256i load_mxfp4_values_256() {
    auto val128 = load_mxfp4_values_128();
    return MM256_SET_M128I(val128, val128);
}

struct MXFP4_Dequantizer {
    Dequantizer4bit b4;
    const __m256i values = load_unsigned_mxfp4_values_256();
    inline __m256i dequant(const block_mxfp4 * x) const {
        return _mm256_shuffle_epi8(values, b4.dequant(x->qs));
    }
};

struct MXFP40_Dequantizer {
    Dequantizer4bit b4;
    const __m256i values = load_mxfp4_values_256();
    inline __m256i dequant(const block_mxfp4 * x) const {
        return _mm256_shuffle_epi8(values, b4.dequant(x->qs));
    }
};

struct Q4_1_Dequantizer {
    Dequantizer4bit b4;
    inline __m256i dequant(const block_q4_1 * x) const {
        return b4.dequant(x->qs);
    }
};

struct HBitDequantizer {
    const __m256i shuffle = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0x0000000000000000);
    const __m256i mask = _mm256_set1_epi64x(0x7fbfdfeff7fbfdfe);
    const __m256i minus1 = _mm256_set1_epi64x(-1);
    inline __m256i to_bytes(const uint8_t * bits) const {
        // Note: Data in all ggml quants is at least 2-byte aligned.
        // => we can cast to uint16_t and use or on two consecutive entries
        // which is faster than memcpy
        const uint16_t * aux16 = (const uint16_t *)bits;
        const uint32_t aux32 = (uint32_t) aux16[0] | ((uint32_t) aux16[1] << 16);
        //uint32_t aux32; memcpy(&aux32, bits, sizeof(uint32_t));
        __m256i bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(aux32), shuffle);
        bytes = _mm256_or_si256(bytes, mask);
        return _mm256_cmpeq_epi8(bytes, minus1);
    }
};

struct Q5_0_Dequantizer {
    Dequantizer4bit b4;
    HBitDequantizer hbit;
    const __m256i mh = _mm256_set1_epi8((char)0xF0);
    inline __m256i dequant(const block_q5_0 * x) const {
        const __m256i vqh = _mm256_andnot_si256(hbit.to_bytes(x->qh), mh);
        return _mm256_or_si256(b4.dequant(x->qs), vqh);
    }
};

template <typename Q5>
struct Q5_1_Dequantizer {
    Dequantizer4bit b4;
    HBitDequantizer hbit;
    const __m256i mh = _mm256_set1_epi8(0x10);
    inline __m256i dequant(const Q5 * x) const {
        const __m256i vqh = _mm256_and_si256(hbit.to_bytes(x->qh), mh);
        return _mm256_or_si256(b4.dequant(x->qs), vqh);
    }
};
struct Q6_0_1_Dequantizer {
    Dequantizer4bit b4;
    const __m256i mh = _mm256_set1_epi8(0x30);
    const __m256i shift1 = _mm256_set_epi64x(0, 2, 0, 4);
    const __m256i shift2 = _mm256_set_epi64x(2, 0, 0, 0);
    inline __m256i dequant(const block_q6_0 * x) const {
        uint64_t aux64; std::memcpy(&aux64, x->qh, 8);
        auto h256 = _mm256_sllv_epi64(_mm256_set1_epi64x(aux64), shift1);
        return _mm256_or_si256(b4.dequant(x->qs), _mm256_and_si256(_mm256_srlv_epi64(h256, shift2), mh));
    }
};
struct Q6_0_Dequantizer {
    Q6_0_1_Dequantizer deq;
    inline __m256i dequant(const block_q6_0 * x) const {
        return _mm256_add_epi8(deq.dequant(x), _mm256_set1_epi8(-32));
    }
};

template <typename Q, typename Scales, typename Dequantizer>
struct Q_Unpacker {
    Q_Unpacker(const void * vx, size_t bx) : cx_0((const char *)vx), x((const Q*)cx_0), bx(bx) {}

    const char * cx_0;
    const Q    * x;
    size_t       bx;

    Scales scales;
    Dequantizer deq;

    __m256i qx[4];

    inline const __m256i* quants() const { return qx; }

    inline void set_row(int ix) { x = (const Q*)(cx_0 + ix*bx); }

    inline auto set_block_4(int i) {
        for (int j = 0; j < 4; ++j) {
            qx[j] = deq.dequant(x + 4*i + j);
        }
        return scales.prepare4(x + 4*i);
    }
    inline auto set_block(int i) {
        qx[0] = deq.dequant(x + i);
        return scales.prepare1(x + i);
    }
};

struct Q8_0_Unpacker final : public Q_Unpacker<block_q8_0, ScaleHelperQ_0, Q8_0_Dequantizer> {
    Q8_0_Unpacker(const void * vx, size_t bx) : Q_Unpacker(vx, bx) {}
    using Sum4T = Sum4TypeQ82S;
    inline static int block_size() { return QK8_0; }
};
struct Q8_0_1_Unpacker final : public Q_Unpacker<block_q8_0, ScaleHelperQ_0_1<127>, Q8_0_1_Dequantizer> {
    Q8_0_1_Unpacker(const void * vx, size_t bx) : Q_Unpacker(vx, bx) {}
    using Sum4T = Sum4TypeQ82;
    inline static int block_size() { return QK8_0; }
};
struct Q8_0_2_Unpacker final : public Q_Unpacker<block_q8_0, ScaleHelperQ_0, Q8_0_Dequantizer> {
    Q8_0_2_Unpacker(const void * vx, size_t bx) : Q_Unpacker(vx, bx) {}
    using Sum4T = Sum4TypeQ82;
    inline static int block_size() { return QK8_0; }
};
struct Q4_0_Unpacker final : public Q_Unpacker<block_q4_0, ScaleHelperQ_0, Q4_0_Dequantizer> {
    Q4_0_Unpacker(const void * vx, size_t bx) : Q_Unpacker(vx, bx) {}
    using Sum4T = Sum4TypeQ80;
    inline static int block_size() { return QK4_0; }
};
struct Q4_0_1_Unpacker final : public Q_Unpacker<block_q4_0, ScaleHelperQ_0_1<8>, Q4_0_1_Dequantizer> {
    Q4_0_1_Unpacker(const void * vx, size_t bx) : Q_Unpacker(vx, bx) {}
    //using Sum4T = Sum4TypeQ82;
    using Sum4T = Sum4q4<block_q8_2, block_q8_2_x4>;
    inline static int block_size() { return QK4_0; }
};
struct MXFP4_Unpacker final : public Q_Unpacker<block_mxfp4, ScaleHelperQ_0_1_MXFP4<12>, MXFP4_Dequantizer> {
    MXFP4_Unpacker(const void * vx, size_t bx) : Q_Unpacker(vx, bx) {}
    using Sum4T = Sum4TypeQ82;
    inline static int block_size() { return QK4_NL; }
};
struct IQ4_NL_UnpackerU final : public Q_Unpacker<block_iq4_nl, ScaleHelperQ_0_1<128>, IQ4_NL_DequantizerU> {
    IQ4_NL_UnpackerU(const void * vx, size_t bx) : Q_Unpacker(vx, bx) {}
    using Sum4T = Sum4TypeQ82;
    inline static int block_size() { return QK4_NL; }
};
struct IQ4_NL_UnpackerS final : public Q_Unpacker<block_iq4_nl, ScaleHelperQ_0, IQ4_NL_DequantizerS> {
    IQ4_NL_UnpackerS(const void * vx, size_t bx) : Q_Unpacker(vx, bx) {}
    using Sum4T = Sum4TypeQ82S;
    inline static int block_size() { return QK4_NL; }
};
struct Q5_0_Unpacker final : public Q_Unpacker<block_q5_0, ScaleHelperQ_0, Q5_0_Dequantizer> {
    Q5_0_Unpacker(const void * vx, size_t bx) : Q_Unpacker(vx, bx) {}
    using Sum4T = Sum4TypeQ80;
    inline static int block_size() { return QK5_0; }
};
struct Q5_0_1_Unpacker final : public Q_Unpacker<block_q5_0, ScaleHelperQ_0_1<16>, Q5_1_Dequantizer<block_q5_0>> {
    Q5_0_1_Unpacker(const void * vx, size_t bx) : Q_Unpacker(vx, bx) {}
    using Sum4T = Sum4TypeQ82;
    inline static int block_size() { return QK5_0; }
};
struct Q4_1_Unpacker final : public Q_Unpacker<block_q4_1, ScaleHelperQ_1, Q4_1_Dequantizer> {
    Q4_1_Unpacker(const void * vx, size_t bx) : Q_Unpacker(vx, bx) {}
    using Sum4T = Sum4TypeQ82;
    inline static int block_size() { return QK4_1; }
};
struct Q5_1_Unpacker final : public Q_Unpacker<block_q5_1, ScaleHelperQ_1, Q5_1_Dequantizer<block_q5_1>> {
    Q5_1_Unpacker(const void * vx, size_t bx) : Q_Unpacker(vx, bx) {}
    using Sum4T = Sum4TypeQ82;
    inline static int block_size() { return QK5_1; }
};
struct Q6_0_1_Unpacker final : public Q_Unpacker<block_q6_0, ScaleHelperQ_0_1<32>, Q6_0_1_Dequantizer> {
    Q6_0_1_Unpacker(const void * vx, size_t bx) : Q_Unpacker(vx, bx) {}
    using Sum4T = Sum4TypeQ82;
    inline static int block_size() { return QK6_0; }
};

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
// OPT-286: GGML_IQK_Q41_Q51_ZMM_ROWS=1 (default OFF). Direct Q4_1/Q5_1 x Q8_2_X4 GEMM with two
// independent weight rows packed into the two 256-bit halves of a ZMM. Every lane performs exactly
// the same integer dot / fp32 scale / min*sum correction sequence as AccumType1 + Sum4TypeQ82 on
// YMM, so results are bit-identical to the default path. Odd last row and K%128 tails use the
// same per-block arithmetic (odd row falls back to the YMM path).
static inline bool iqk_q41_q51_zmm_rows_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * s = getenv("GGML_IQK_Q41_Q51_ZMM_ROWS");
        v = (s == nullptr || strcmp(s, "0") != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

static inline __m512i iqk_q1_zmm_nibbles(const uint8_t * qa, const uint8_t * qb, __m512i m4) {
    const __m256i t = _mm256_set_m128i(_mm_loadu_si128((const __m128i *)qb), _mm_loadu_si128((const __m128i *)qa));
    __m512i z = _mm512_inserti64x4(_mm512_castsi256_si512(t), _mm256_srli_epi16(t, 4), 1); // A, B, A>>4, B>>4
    z = _mm512_and_si512(z, m4);
    return _mm512_shuffle_i64x2(z, z, _MM_SHUFFLE(3, 1, 2, 0));                             // A, A>>4, B, B>>4
}

struct Q4_1_ZmmDeq2 {
    const __m512i m4 = _mm512_set1_epi8(0xf);
    inline __m512i dequant(const block_q4_1 * a, const block_q4_1 * b) const {
        return iqk_q1_zmm_nibbles(a->qs, b->qs, m4);
    }
};

struct Q5_1_ZmmDeq2 {
    const __m512i m4  = _mm512_set1_epi8(0xf);
    const __m512i m16 = _mm512_set1_epi8(0x10);
    inline __m512i dequant(const block_q5_1 * a, const block_q5_1 * b) const {
        uint32_t ha, hb;
        memcpy(&ha, a->qh, sizeof(ha));
        memcpy(&hb, b->qh, sizeof(hb));
        const __mmask64 k = (__mmask64)ha | ((__mmask64)hb << 32);   // bit j <-> element j (same as HBitDequantizer)
        const __m512i lo = iqk_q1_zmm_nibbles(a->qs, b->qs, m4);
        return _mm512_mask_add_epi8(lo, k, lo, m16);   // nibble + 0x10 == nibble | 0x10
    }
};

static inline __m512 iqk_q1_zmm_join(__m256 lo, __m256 hi) {
    return _mm512_castpd_ps(_mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_castps_pd(lo)), _mm256_castps_pd(hi), 1));
}
static inline __m256 iqk_q1_zmm_hi(__m512 v) {
    return _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1));
}
static inline float iqk_q1_zmm_result(__m256 acc, __m256 accm) {
    // identical to MinusType1::result
    const __m128 sum = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    return hsum_float_4(_mm_add_ps(sum, _mm256_extractf128_ps(accm, 1)));
}

template <typename Block, typename Deq2, int nrc_y, bool is_multiple_of_4>
static inline void mul_mat_q1_q8_2_zmm_2rows(int nb, const Block * xa, const Block * xb, const DataInfo& info,
        const block_q8_2 * const * y, int ix) {
    Deq2 deq;
    ScaleHelperQ_1 sx;
    ScaleHelperQ8_2 sy;
    const __m512i zero = _mm512_setzero_si512();
    __m512 acc[nrc_y], accm[nrc_y];
    for (int iy = 0; iy < nrc_y; ++iy) { acc[iy] = _mm512_setzero_ps(); accm[iy] = _mm512_setzero_ps(); }
    for (int i = 0; i < nb/4; ++i) {
        const __m256 sa = sx.prepare4(xa + 4*i);
        const __m256 sb = sx.prepare4(xb + 4*i);
        const __m512 xs = iqk_q1_zmm_join(sa, sb);
        __m512i qx[4];
        for (int j = 0; j < 4; ++j) qx[j] = deq.dequant(xa + 4*i + j, xb + 4*i + j);
        for (int iy = 0; iy < nrc_y; ++iy) {
            const __m256 ys = sy.prepare4(y[iy] + 4*i);
            const __m512 s12 = _mm512_mul_ps(xs, iqk_q1_zmm_join(ys, ys));
            accm[iy] = _mm512_add_ps(accm[iy], s12);
            const __m512 dall = _mm512_shuffle_f32x4(s12, s12, _MM_SHUFFLE(2, 2, 0, 0));
            const block_q8_2_x4 * y4 = (const block_q8_2_x4 *)(y[iy] + 4*i);
            __m512i p[4];
            for (int j = 0; j < 4; ++j) {
                const __m512i yj = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)y4->qs + j));
                p[j] = _mm512_dpbusd_epi32(zero, qx[j], yj);
            }
            const __m512i p01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));
            const __m512i p23 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));
            const __m512i pall = _mm512_add_epi32(_mm512_unpacklo_epi64(p01, p23), _mm512_unpackhi_epi64(p01, p23));
            acc[iy] = _mm512_fmadd_ps(dall, _mm512_cvtepi32_ps(pall), acc[iy]);
        }
    }
    if constexpr (!is_multiple_of_4) {
        for (int i = 4*(nb/4); i < nb; ++i) {
            const auto dma = sx.prepare1(xa + i);
            const auto dmb = sx.prepare1(xb + i);
            const __m512i qx = deq.dequant(xa + i, xb + i);
            for (int iy = 0; iy < nrc_y; ++iy) {
                const auto da = ScaleHelperQ8_2::prepare1(dma, y[iy] + i);
                const auto db = ScaleHelperQ8_2::prepare1(dmb, y[iy] + i);
                accm[iy] = _mm512_add_ps(accm[iy], iqk_q1_zmm_join(_mm256_set1_ps(da.second*0.25f), _mm256_set1_ps(db.second*0.25f)));
                const __m512i yq = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)y[iy][i].qs));
                const __m512i p0 = _mm512_dpbusd_epi32(zero, qx, yq);
                acc[iy] = _mm512_fmadd_ps(iqk_q1_zmm_join(_mm256_set1_ps(da.first), _mm256_set1_ps(db.first)),
                                          _mm512_cvtepi32_ps(p0), acc[iy]);
            }
        }
    }
    for (int iy = 0; iy < nrc_y; ++iy) {
        info.store(ix + 0, iy, iqk_q1_zmm_result(_mm512_castps512_ps256(acc[iy]), _mm512_castps512_ps256(accm[iy])));
        info.store(ix + 1, iy, iqk_q1_zmm_result(iqk_q1_zmm_hi(acc[iy]), iqk_q1_zmm_hi(accm[iy])));
    }
}

template <typename Unpacker, typename Block, typename Deq2, int nrc_y>
static void mul_mat_q1_q8_2_zmm_T(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    assert(n%QK8_0 == 0);
    Q8<nrc_y, block_q8_2> q8(info);
    const int nb = n/QK8_0;
    const int nx2 = nrc_x & ~1;
    for (int ix = 0; ix < nx2; ix += 2) {
        const Block * xa = (const Block *)((const char *)vx + (ix + 0)*bx);
        const Block * xb = (const Block *)((const char *)vx + (ix + 1)*bx);
        if (nb%4 == 0) mul_mat_q1_q8_2_zmm_2rows<Block, Deq2, nrc_y, true >(nb, xa, xb, info, q8.y, ix);
        else           mul_mat_q1_q8_2_zmm_2rows<Block, Deq2, nrc_y, false>(nb, xa, xb, info, q8.y, ix);
    }
    if (nx2 < nrc_x) {
        // odd last row: unchanged YMM path
        Unpacker unp(vx, bx);
        typename Unpacker::Sum4T sum4;
        ScaleHelperQ8_2 scales;
        unp.set_row(nx2);
        if (nb%4 == 0) { AccumType1<nrc_y, true > accum; accum.compute(nb, unp, scales, sum4, q8.y, info, nx2); }
        else           { AccumType1<nrc_y, false> accum; accum.compute(nb, unp, scales, sum4, q8.y, info, nx2); }
    }
}
template <typename Unpacker, int nrc_y>
static void mul_mat_q4_1_q8_2_zmm(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    mul_mat_q1_q8_2_zmm_T<Unpacker, block_q4_1, Q4_1_ZmmDeq2, nrc_y>(n, vx, bx, info, nrc_x);
}
template <typename Unpacker, int nrc_y>
static void mul_mat_q5_1_q8_2_zmm(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    mul_mat_q1_q8_2_zmm_T<Unpacker, block_q5_1, Q5_1_ZmmDeq2, nrc_y>(n, vx, bx, info, nrc_x);
}
#endif // OPT-286

#ifdef HAVE_FANCY_SIMD
template <int nrc_y>
static void mul_mat_iq4_nl_r4_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%8 == 0);
    Q8<nrc_y, block_q8_2_x4> q8(info);
    auto m4 = _mm512_set1_epi8(0xf);
    auto values = load_iq4nl_values_512();
    int nb = n / QK4_NL;
    __m512  acc[2*nrc_y] = {};
    __m512i qx[4];
    float d8[8*nrc_y];
    auto prepare = [&qx, &m4, &values] (const block_iq4_nl_r4& iq4l, const block_iq4_nl_r4& iq4h) {
        auto scales128 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)iq4l.d));
        auto scales1 = _mm256_set_m128(scales128, scales128);
        scales128 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)iq4h.d));
        auto scales2 = _mm256_set_m128(scales128, scales128);
        auto scales = _mm512_insertf32x8(_mm512_castps256_ps512(scales1), scales2, 1);
        auto bits1 = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)iq4l.qs+0)),
                                                               _mm256_loadu_si256((const __m256i *)iq4h.qs+0), 1);
        auto bits2 = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)iq4l.qs+1)),
                                                               _mm256_loadu_si256((const __m256i *)iq4h.qs+1), 1);
        qx[0] = _mm512_shuffle_epi8(values, _mm512_and_si512(bits1, m4));
        qx[1] = _mm512_shuffle_epi8(values, _mm512_and_si512(bits2, m4));
        qx[2] = _mm512_shuffle_epi8(values, _mm512_and_si512(_mm512_srli_epi16(bits1, 4), m4));
        qx[3] = _mm512_shuffle_epi8(values, _mm512_and_si512(_mm512_srli_epi16(bits2, 4), m4));
        return scales;
    };
    auto dot = [&qx] (__m256i y8) {
        auto y = _mm512_inserti32x8(_mm512_castsi256_si512(y8), y8, 1);
        auto sumi = _mm512_setzero_si512();
        sumi = _mm512_dpbusd_epi32(sumi, qx[0], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0x00)));
        sumi = _mm512_dpbusd_epi32(sumi, qx[1], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0x55)));
        sumi = _mm512_dpbusd_epi32(sumi, qx[2], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0xaa)));
        sumi = _mm512_dpbusd_epi32(sumi, qx[3], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0xff)));
        return sumi;
    };
    for (int ix = 0; ix < nrc_x; ix += 8) {
        const block_iq4_nl_r4 * iq4l = (const block_iq4_nl_r4 *)((const char *)vx + (ix+0)*bx);
        const block_iq4_nl_r4 * iq4h = (const block_iq4_nl_r4 *)((const char *)vx + (ix+4)*bx);
        for (int ib4 = 0; ib4 < nb/4; ++ib4) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                _mm256_storeu_ps(d8+8*iy, convert_scales((const uint16_t *)q8.y[iy][ib4].d));
            }
            for (int k = 0; k < 4; ++k) {
                auto scales = prepare(iq4l[4*ib4+k], iq4h[4*ib4+k]);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto sumi = dot(_mm256_loadu_si256((const __m256i*)q8.y[iy][ib4].qs+k));
                    auto dy = _mm512_set1_ps(d8[8*iy+k]);
                    acc[2*iy+0] = _mm512_fmadd_ps(_mm512_mul_ps(scales, dy), _mm512_cvtepi32_ps(sumi), acc[2*iy+0]);
                    acc[2*iy+1] = _mm512_fmadd_ps(scales, _mm512_set1_ps(d8[8*iy+k+4]), acc[2*iy+1]);
                }
            }
        }
        for (int ib = 4*(nb/4); ib < nb; ++ib) {
            auto scales = prepare(iq4l[ib], iq4h[ib]);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto qy = (const block_q8_1 *)q8.y[iy];
                auto sumi = dot(_mm256_loadu_si256((const __m256i*)qy[ib].qs));
                ggml_bf16_t d, s; d.bits = qy[ib].d; s.bits = qy[ib].s;
                auto dy = _mm512_set1_ps(GGML_BF16_TO_FP32(d));
                acc[2*iy+0] = _mm512_fmadd_ps(_mm512_mul_ps(scales, dy), _mm512_cvtepi32_ps(sumi), acc[2*iy+0]);
                acc[2*iy+1] = _mm512_fmadd_ps(scales, _mm512_set1_ps(GGML_BF16_TO_FP32(s)), acc[2*iy+1]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            auto sum512 = _mm512_fmadd_ps(_mm512_set1_ps(-64.f), acc[2*iy+1], acc[2*iy+0]);
            acc[2*iy+0] = acc[2*iy+1] = _mm512_setzero_ps();
            auto sum1 = _mm_add_ps(_mm512_extractf32x4_ps(sum512, 0), _mm512_extractf32x4_ps(sum512, 1));
            auto sum2 = _mm_add_ps(_mm512_extractf32x4_ps(sum512, 2), _mm512_extractf32x4_ps(sum512, 3));
            info.store(ix+0, iy, sum1);
            info.store(ix+4, iy, sum2);
        }
    }
}
#else
template <int nrc_y>
static void mul_mat_iq4_nl_r4_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%4 == 0);
    Q8<nrc_y, block_q8_2_x4> q8(info);
    auto m4 = _mm256_set1_epi8(0xf);
#ifndef HAVE_VNNI256
    auto m1 = _mm256_set1_epi16(1);
#endif
    auto values128 = _mm_loadu_si128((const __m128i *)iq4k_values);
    auto values = MM256_SET_M128I(values128, values128);
    int nb = n / QK4_NL;
    __m256 acc[nrc_y] = {};
    __m256i qs[4];
    float d8[4*nrc_y];
    auto prepare = [&qs, &values, &m4] (const block_iq4_nl_r4& iq4) {
        auto scales128 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)iq4.d));
        auto scales = _mm256_set_m128(scales128, scales128);
        auto bits1 = _mm256_loadu_si256((const __m256i *)iq4.qs+0);
        auto bits2 = _mm256_loadu_si256((const __m256i *)iq4.qs+1);
        qs[0] = _mm256_shuffle_epi8(values, _mm256_and_si256(bits1, m4));
        qs[1] = _mm256_shuffle_epi8(values, _mm256_and_si256(bits2, m4));
        qs[2] = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srli_epi16(bits1, 4), m4));
        qs[3] = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srli_epi16(bits2, 4), m4));
        return scales;
    };
#ifdef HAVE_VNNI256
    auto dot = [&qs] (__m256i y) {
        auto sumi = _mm256_setzero_si256();
        sumi = _mm256_dpbusd_epi32(sumi, _mm256_sign_epi8(qs[0], qs[0]), _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0x00), qs[0]));
        sumi = _mm256_dpbusd_epi32(sumi, _mm256_sign_epi8(qs[1], qs[1]), _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0x55), qs[1]));
        sumi = _mm256_dpbusd_epi32(sumi, _mm256_sign_epi8(qs[2], qs[2]), _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0xaa), qs[2]));
        sumi = _mm256_dpbusd_epi32(sumi, _mm256_sign_epi8(qs[3], qs[3]), _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0xff), qs[3]));
        return sumi;
    };
#else
    auto dot = [&qs, &m1] (__m256i y) {
        auto u1 = _mm256_sign_epi8(qs[0], qs[0]);
        auto u2 = _mm256_sign_epi8(qs[1], qs[1]);
        auto sumi1 = _mm256_add_epi32(
                _mm256_madd_epi16(m1, _mm256_maddubs_epi16(u1, _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0x00), qs[0]))),
                _mm256_madd_epi16(m1, _mm256_maddubs_epi16(u2, _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0x55), qs[1]))));
        u1 = _mm256_sign_epi8(qs[2], qs[2]);
        u2 = _mm256_sign_epi8(qs[3], qs[3]);
        auto sumi2 = _mm256_add_epi32(
                _mm256_madd_epi16(m1, _mm256_maddubs_epi16(u1, _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0xaa), qs[2]))),
                _mm256_madd_epi16(m1, _mm256_maddubs_epi16(u2, _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0xff), qs[3]))));
        return _mm256_add_epi32(sumi1, sumi2);
    };
#endif
    for (int ix = 0; ix < nrc_x; ix += 4) {
        const block_iq4_nl_r4 * iq4 = (const block_iq4_nl_r4 *)((const char *)vx + ix*bx);
        for (int ib4 = 0; ib4 < nb/4; ++ib4) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto aux = _mm_slli_epi32(_mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)q8.y[iy][ib4].d)), 16);
                _mm_storeu_ps(d8+4*iy, _mm_castsi128_ps(aux));
            }
            for (int k = 0; k < 4; ++k) {
                auto scales = prepare(iq4[4*ib4+k]);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto sumi = dot(_mm256_loadu_si256((const __m256i*)q8.y[iy][ib4].qs+k));
                    auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8[4*iy+k]));
                    acc[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[iy]);
                }
            }
        }
        for (int ib = 4*(nb/4); ib < nb; ++ib) {
            auto scales = prepare(iq4[ib]);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto qy = (const block_q8_1 *)q8.y[iy];
                auto sumi = dot(_mm256_loadu_si256((const __m256i*)qy[ib].qs));
                ggml_bf16_t d{qy[ib].d};
                auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(GGML_BF16_TO_FP32(d)));
                acc[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[iy]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            auto sum = _mm_add_ps(_mm256_castps256_ps128(acc[iy]), _mm256_extractf128_ps(acc[iy], 1));
            info.store(ix, iy, sum);
            acc[iy] = _mm256_setzero_ps();
        }
    }
}
#endif

inline void prepare_q4_0_quants_avx2(const uint8_t * qs, __m256i * v, const __m256i& m4) {
    auto bits1 = _mm256_loadu_si256((const __m256i *)qs+0);
    auto bits2 = _mm256_loadu_si256((const __m256i *)qs+1);
    auto bits3 = _mm256_loadu_si256((const __m256i *)qs+2);
    auto bits4 = _mm256_loadu_si256((const __m256i *)qs+3);
    v[0] = _mm256_and_si256(bits1, m4);
    v[1] = _mm256_and_si256(bits2, m4);
    v[2] = _mm256_and_si256(bits3, m4);
    v[3] = _mm256_and_si256(bits4, m4);
    v[4] = _mm256_and_si256(_mm256_srli_epi16(bits1, 4), m4);
    v[5] = _mm256_and_si256(_mm256_srli_epi16(bits2, 4), m4);
    v[6] = _mm256_and_si256(_mm256_srli_epi16(bits3, 4), m4);
    v[7] = _mm256_and_si256(_mm256_srli_epi16(bits4, 4), m4);
}

inline __m256i accum_q4_0_quants(const __m256i * v, const int8_t * qs) {
    auto y4l = _mm_loadu_si128((const __m128i*)qs+0);
    auto y4h = _mm_loadu_si128((const __m128i*)qs+1);
    auto yl  = MM256_SET_M128I(y4l, y4l);
    auto yh  = MM256_SET_M128I(y4h, y4h);
#ifdef HAVE_FANCY_SIMD
    auto sumi = _mm256_setzero_si256();
    sumi = _mm256_dpbusd_epi32(sumi, v[0], _mm256_shuffle_epi32(yl, 0x00));
    sumi = _mm256_dpbusd_epi32(sumi, v[1], _mm256_shuffle_epi32(yl, 0x55));
    sumi = _mm256_dpbusd_epi32(sumi, v[2], _mm256_shuffle_epi32(yl, 0xaa));
    sumi = _mm256_dpbusd_epi32(sumi, v[3], _mm256_shuffle_epi32(yl, 0xff));
    sumi = _mm256_dpbusd_epi32(sumi, v[4], _mm256_shuffle_epi32(yh, 0x00));
    sumi = _mm256_dpbusd_epi32(sumi, v[5], _mm256_shuffle_epi32(yh, 0x55));
    sumi = _mm256_dpbusd_epi32(sumi, v[6], _mm256_shuffle_epi32(yh, 0xaa));
    sumi = _mm256_dpbusd_epi32(sumi, v[7], _mm256_shuffle_epi32(yh, 0xff));
#else
    auto sumi1 = _mm256_add_epi16(_mm256_maddubs_epi16(v[0], _mm256_shuffle_epi32(yl, 0x00)),
                                  _mm256_maddubs_epi16(v[1], _mm256_shuffle_epi32(yl, 0x55)));
    auto sumi2 = _mm256_add_epi16(_mm256_maddubs_epi16(v[2], _mm256_shuffle_epi32(yl, 0xaa)),
                                  _mm256_maddubs_epi16(v[3], _mm256_shuffle_epi32(yl, 0xff)));
    auto sumi3 = _mm256_add_epi16(_mm256_maddubs_epi16(v[4], _mm256_shuffle_epi32(yh, 0x00)),
                                  _mm256_maddubs_epi16(v[5], _mm256_shuffle_epi32(yh, 0x55)));
    auto sumi4 = _mm256_add_epi16(_mm256_maddubs_epi16(v[6], _mm256_shuffle_epi32(yh, 0xaa)),
                                  _mm256_maddubs_epi16(v[7], _mm256_shuffle_epi32(yh, 0xff)));
    auto sumi = _mm256_madd_epi16(_mm256_set1_epi16(1), _mm256_add_epi16(_mm256_add_epi16(sumi1, sumi2), _mm256_add_epi16(sumi3, sumi4)));
#endif
    return sumi;
}

template <int nrc_y>
static void mul_mat_q4_0_r8_q8_2_avx2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%8 == 0);
    Q8<nrc_y, block_q8_2_x4> q8(info);
    auto m4 = _mm256_set1_epi8(0xf);
    int nb = n / QK4_NL;
    __m256i v[8];
    if constexpr (nrc_y == 1) {
        union { __m256 vec; float val[8]; } helper;
        for (int ix = 0; ix < nrc_x; ix += 8) {
            const block_iq4_nl_r8 * iq4 = (const block_iq4_nl_r8 *)((const char *)vx + ix*bx);
            auto acc1 = _mm256_setzero_ps();
            auto acc2 = _mm256_setzero_ps();
            for (int ib4 = 0; ib4 < nb/4; ++ib4) {
                helper.vec = convert_scales((const uint16_t *)q8.y[0][ib4].d);
                for (int k = 0; k < 4; ++k) {
                    auto scales = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq4[4*ib4+k].d));
                    prepare_q4_0_quants_avx2(iq4[4*ib4+k].qs, v, m4);
                    auto sumi = accum_q4_0_quants(v, q8.y[0][ib4].qs+32*k);
                    auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(helper.val[k]));
                    acc1 = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc1);
                    acc2 = _mm256_fmadd_ps(scales, _mm256_set1_ps(helper.val[k+4]), acc2);
                }
            }
            for (int ib = 4*(nb/4); ib < nb; ++ib) {
                auto qy = (const block_q8_2 *)q8.y[0];
                auto scales = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq4[ib].d));
                prepare_q4_0_quants_avx2(iq4[ib].qs, v, m4);
                auto sumi = accum_q4_0_quants(v, qy[ib].qs);
                auto [d8, m8] = ScaleHelperQ8_2::prepare1(qy + ib);
                auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8));
                acc1 = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc1);
                acc2 = _mm256_fmadd_ps(scales, _mm256_set1_ps(m8), acc2);
            }
            acc1 = _mm256_fmadd_ps(acc2, _mm256_set1_ps(-8.f), acc1);
            info.store(ix, 0, acc1);
        }
    }
    else {
    __m256 acc[nrc_y] = {};
    float d8[8*nrc_y];
    for (int ix = 0; ix < nrc_x; ix += 8) {
        const block_iq4_nl_r8 * iq4 = (const block_iq4_nl_r8 *)((const char *)vx + ix*bx);
        for (int ib4 = 0; ib4 < nb/4; ++ib4) {
            {
                __m256 d4[4];
                for (int k = 0; k < 4; ++k) {
                    d4[k] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq4[4*ib4+k].d));
                }
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto scales = convert_scales((const uint16_t *)q8.y[iy][ib4].d);
                    _mm256_storeu_ps(d8 + 8*iy, scales);
                    auto m4 = _mm256_extractf128_ps(scales, 1);
                    auto m8 = _mm256_set_m128(m4, m4);
                    auto sumf = _mm256_mul_ps(d4[0], _mm256_shuffle_ps(m8, m8, 0x00));
                    sumf = _mm256_fmadd_ps(d4[1], _mm256_shuffle_ps(m8, m8, 0x55), sumf);
                    sumf = _mm256_fmadd_ps(d4[2], _mm256_shuffle_ps(m8, m8, 0xaa), sumf);
                    sumf = _mm256_fmadd_ps(d4[3], _mm256_shuffle_ps(m8, m8, 0xff), sumf);
                    acc[iy] = _mm256_fmadd_ps(sumf, _mm256_set1_ps(-8.f), acc[iy]);
                }
            }
            for (int k = 0; k < 4; ++k) {
                auto scales = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq4[4*ib4+k].d));
                prepare_q4_0_quants_avx2(iq4[4*ib4+k].qs, v, m4);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto sumi = accum_q4_0_quants(v, q8.y[iy][ib4].qs+32*k);
                    auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8[8*iy+k]));
                    acc[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[iy]);
                }
            }
        }
        for (int ib = 4*(nb/4); ib < nb; ++ib) {
            auto scales = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq4[ib].d));
            auto scales_m = _mm256_mul_ps(scales, _mm256_set1_ps(-8.f));
            prepare_q4_0_quants_avx2(iq4[ib].qs, v, m4);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto qy = (const block_q8_2 *)q8.y[iy];
                auto sumi = accum_q4_0_quants(v, qy[ib].qs);
                auto [d8, m8] = ScaleHelperQ8_2::prepare1(qy + ib);
                auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8));
                acc[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[iy]);
                acc[iy] = _mm256_fmadd_ps(scales_m, _mm256_set1_ps(m8), acc[iy]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, acc[iy]);
            acc[iy] = _mm256_setzero_ps();
        }
    }
    }
}

#if defined(HAVE_FANCY_SIMD) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX512VNNI__)
// OPT-319 (W70-05/W70-06): env-gated GGML_IQK_LEGACY_R_DECODE_ZMM=1 paired-group ZMM+VNNI ny=1 decode for
// Q4_0_R8 / Q5_0_R4 (Q8_0_R8 measured ~1.0x, not added). Two interleaved row groups share one ZMM (low 256 = group 0, high 256 =
// group 1); every float op per lane mirrors the default YMM ny=1 kernel exactly (same products, same FMA
// chains, same accumulator split, same final combine), integer dot products are exact -> bit-identical.
// An incomplete trailing group falls back to the unchanged YMM kernel. Default OFF.
#define IQK_OPT319_LEGACY_R_DECODE_ZMM 1
static inline bool iqk_legacy_r_decode_zmm_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * s = getenv("GGML_IQK_LEGACY_R_DECODE_ZMM");
        v = (s == nullptr || strcmp(s, "0") != 0) ? 1 : 0;
        int expected = -1;
        if (cached.compare_exchange_strong(expected, v, std::memory_order_relaxed) && v) {
            fprintf(stderr, "[iqk] INFO: GGML_IQK_LEGACY_R_DECODE_ZMM=1 (OPT-319 Q4_0_R8/Q5_0_R4 ny=1 ZMM)\n");
        }
        v = cached.load(std::memory_order_relaxed);
    }
    return v == 1;
}
static inline __m512i iqk_opt319_dot8(const __m512i * qx, const int8_t * qy) {
    auto y4l = _mm_loadu_si128((const __m128i*)qy+0);
    auto y4h = _mm_loadu_si128((const __m128i*)qy+1);
    auto y8l = MM256_SET_M128I(y4l, y4l);
    auto y8h = MM256_SET_M128I(y4h, y4h);
    auto yl = _mm512_inserti32x8(_mm512_castsi256_si512(y8l), y8l, 1);
    auto yh = _mm512_inserti32x8(_mm512_castsi256_si512(y8h), y8h, 1);
    auto sumi = _mm512_setzero_si512();
    sumi = _mm512_dpbusd_epi32(sumi, qx[0], _mm512_shuffle_epi32(yl, _MM_PERM_ENUM(0x00)));
    sumi = _mm512_dpbusd_epi32(sumi, qx[1], _mm512_shuffle_epi32(yl, _MM_PERM_ENUM(0x55)));
    sumi = _mm512_dpbusd_epi32(sumi, qx[2], _mm512_shuffle_epi32(yl, _MM_PERM_ENUM(0xaa)));
    sumi = _mm512_dpbusd_epi32(sumi, qx[3], _mm512_shuffle_epi32(yl, _MM_PERM_ENUM(0xff)));
    sumi = _mm512_dpbusd_epi32(sumi, qx[4], _mm512_shuffle_epi32(yh, _MM_PERM_ENUM(0x00)));
    sumi = _mm512_dpbusd_epi32(sumi, qx[5], _mm512_shuffle_epi32(yh, _MM_PERM_ENUM(0x55)));
    sumi = _mm512_dpbusd_epi32(sumi, qx[6], _mm512_shuffle_epi32(yh, _MM_PERM_ENUM(0xaa)));
    sumi = _mm512_dpbusd_epi32(sumi, qx[7], _mm512_shuffle_epi32(yh, _MM_PERM_ENUM(0xff)));
    return sumi;
}
static inline __m512 iqk_opt319_scales_r8(const ggml_half * dl, const ggml_half * dh) {
    auto s1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)dl));
    auto s2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)dh));
    return _mm512_insertf32x8(_mm512_castps256_ps512(s1), s2, 1);
}
static void mul_mat_q4_0_r8_q8_2_ny1_zmm(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%8 == 0);
    Q8<1, block_q8_2_x4> q8(info);
    auto m4 = _mm512_set1_epi8(0xf);
    int nb = n / QK4_NL;
    int nrc_x16 = nrc_x & ~15;
    __m512i qx[8];
    auto prepare = [&qx, &m4] (const block_iq4_nl_r8& l, const block_iq4_nl_r8& h) {
        for (int j = 0; j < 4; ++j) {
            auto bits = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)l.qs+j)),
                    _mm256_loadu_si256((const __m256i *)h.qs+j), 1);
            qx[j+0] = _mm512_and_si512(bits, m4);
            qx[j+4] = _mm512_and_si512(_mm512_srli_epi16(bits, 4), m4);
        }
    };
    union { __m256 vec; float val[8]; } helper;
    for (int ix = 0; ix < nrc_x16; ix += 16) {
        const block_iq4_nl_r8 * iql = (const block_iq4_nl_r8 *)((const char *)vx + (ix+0)*bx);
        const block_iq4_nl_r8 * iqh = (const block_iq4_nl_r8 *)((const char *)vx + (ix+8)*bx);
        auto acc1 = _mm512_setzero_ps();
        auto acc2 = _mm512_setzero_ps();
        for (int ib4 = 0; ib4 < nb/4; ++ib4) {
            helper.vec = convert_scales((const uint16_t *)q8.y[0][ib4].d);
            for (int k = 0; k < 4; ++k) {
                auto scales = iqk_opt319_scales_r8(iql[4*ib4+k].d, iqh[4*ib4+k].d);
                prepare(iql[4*ib4+k], iqh[4*ib4+k]);
                auto sumi = iqk_opt319_dot8(qx, q8.y[0][ib4].qs+32*k);
                auto d4d8 = _mm512_mul_ps(scales, _mm512_set1_ps(helper.val[k]));
                acc1 = _mm512_fmadd_ps(d4d8, _mm512_cvtepi32_ps(sumi), acc1);
                acc2 = _mm512_fmadd_ps(scales, _mm512_set1_ps(helper.val[k+4]), acc2);
            }
        }
        for (int ib = 4*(nb/4); ib < nb; ++ib) {
            auto qy = (const block_q8_2 *)q8.y[0];
            auto scales = iqk_opt319_scales_r8(iql[ib].d, iqh[ib].d);
            prepare(iql[ib], iqh[ib]);
            auto sumi = iqk_opt319_dot8(qx, qy[ib].qs);
            auto [d8, m8] = ScaleHelperQ8_2::prepare1(qy + ib);
            auto d4d8 = _mm512_mul_ps(scales, _mm512_set1_ps(d8));
            acc1 = _mm512_fmadd_ps(d4d8, _mm512_cvtepi32_ps(sumi), acc1);
            acc2 = _mm512_fmadd_ps(scales, _mm512_set1_ps(m8), acc2);
        }
        acc1 = _mm512_fmadd_ps(acc2, _mm512_set1_ps(-8.f), acc1);
        info.store(ix, 0, acc1);
    }
    if (nrc_x16 < nrc_x) {
        DataInfo tail = info;
        tail.s += nrc_x16;
        mul_mat_q4_0_r8_q8_2_avx2<1>(n, (const char *)vx + nrc_x16*bx, bx, tail, nrc_x - nrc_x16);
    }
}
#endif

#ifdef HAVE_FANCY_SIMD
template <int nrc_y>
static void mul_mat_q4_0_r8_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    if constexpr (nrc_y == 1) {
#ifdef IQK_OPT319_LEGACY_R_DECODE_ZMM
        if (iqk_legacy_r_decode_zmm_enabled()) {
            mul_mat_q4_0_r8_q8_2_ny1_zmm(n, vx, bx, info, nrc_x);
            return;
        }
#endif
        mul_mat_q4_0_r8_q8_2_avx2<1>(n, vx, bx, info, nrc_x);
        return;
    }
    GGML_ASSERT(nrc_x%16 == 0);
    Q8<nrc_y, block_q8_2_x4> q8(info);
    auto m4 = _mm512_set1_epi8(0xf);
    int nb = n / QK4_NL;
    __m512  acc[2*nrc_y] = {};
    __m512i qx[8];
    auto prepare = [&qx, &m4] (const block_iq4_nl_r8& iq4l, const block_iq4_nl_r8& iq4h) {
        auto scales1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq4l.d));
        auto scales2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq4h.d));
        auto scales = _mm512_insertf32x8(_mm512_castps256_ps512(scales1), scales2, 1);
        for (int j = 0; j < 4; ++j) {
            auto bits = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)iq4l.qs+j)),
                    _mm256_loadu_si256((const __m256i *)iq4h.qs+j), 1);
            qx[j+0] = _mm512_and_si512(bits, m4);
            qx[j+4] = _mm512_and_si512(_mm512_srli_epi16(bits, 4), m4);
        }
        return scales;
    };
    auto dot = [&qx] (const int8_t * qy) {
        auto y4l = _mm_loadu_si128((const __m128i*)qy+0);
        auto y4h = _mm_loadu_si128((const __m128i*)qy+1);
        auto y8l = MM256_SET_M128I(y4l, y4l);
        auto y8h = MM256_SET_M128I(y4h, y4h);
        auto yl = _mm512_inserti32x8(_mm512_castsi256_si512(y8l), y8l, 1);
        auto yh = _mm512_inserti32x8(_mm512_castsi256_si512(y8h), y8h, 1);
        auto sumi = _mm512_setzero_si512();
        sumi = _mm512_dpbusd_epi32(sumi, qx[0], _mm512_shuffle_epi32(yl, _MM_PERM_ENUM(0x00)));
        sumi = _mm512_dpbusd_epi32(sumi, qx[1], _mm512_shuffle_epi32(yl, _MM_PERM_ENUM(0x55)));
        sumi = _mm512_dpbusd_epi32(sumi, qx[2], _mm512_shuffle_epi32(yl, _MM_PERM_ENUM(0xaa)));
        sumi = _mm512_dpbusd_epi32(sumi, qx[3], _mm512_shuffle_epi32(yl, _MM_PERM_ENUM(0xff)));
        sumi = _mm512_dpbusd_epi32(sumi, qx[4], _mm512_shuffle_epi32(yh, _MM_PERM_ENUM(0x00)));
        sumi = _mm512_dpbusd_epi32(sumi, qx[5], _mm512_shuffle_epi32(yh, _MM_PERM_ENUM(0x55)));
        sumi = _mm512_dpbusd_epi32(sumi, qx[6], _mm512_shuffle_epi32(yh, _MM_PERM_ENUM(0xaa)));
        sumi = _mm512_dpbusd_epi32(sumi, qx[7], _mm512_shuffle_epi32(yh, _MM_PERM_ENUM(0xff)));
        return sumi;
    };
    float d8[8*nrc_y];
    for (int ix = 0; ix < nrc_x; ix += 16) {
        const block_iq4_nl_r8 * iq4l = (const block_iq4_nl_r8 *)((const char *)vx + (ix+0)*bx);
        const block_iq4_nl_r8 * iq4h = (const block_iq4_nl_r8 *)((const char *)vx + (ix+8)*bx);
        for (int ib4 = 0; ib4 < nb/4; ++ib4) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                _mm256_storeu_ps(d8+8*iy, convert_scales((const uint16_t *)q8.y[iy][ib4].d));
            }
            for (int k = 0; k < 4; ++k) {
                auto scales = prepare(iq4l[4*ib4+k], iq4h[4*ib4+k]);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto sumi = dot(q8.y[iy][ib4].qs+32*k);
                    auto dy = _mm512_set1_ps(d8[8*iy+k]);
                    acc[2*iy+0] = _mm512_fmadd_ps(_mm512_mul_ps(scales, dy), _mm512_cvtepi32_ps(sumi), acc[2*iy+0]);
                    acc[2*iy+1] = _mm512_fmadd_ps(scales, _mm512_set1_ps(d8[8*iy+k+4]), acc[2*iy+1]);
                }
            }
        }
        for (int ib = 4*(nb/4); ib < nb; ++ib) {
            auto scales = prepare(iq4l[ib], iq4h[ib]);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto qy = (const block_q8_1 *)q8.y[iy];
                auto sumi = dot(qy[ib].qs);
                auto [d8, m8] = ScaleHelperQ8_2::prepare1(qy + ib);
                auto dy = _mm512_set1_ps(d8);
                acc[2*iy+0] = _mm512_fmadd_ps(_mm512_mul_ps(scales, dy), _mm512_cvtepi32_ps(sumi), acc[2*iy+0]);
                acc[2*iy+1] = _mm512_fmadd_ps(scales, _mm512_set1_ps(m8), acc[2*iy+1]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            auto sum = _mm512_fmadd_ps(_mm512_set1_ps(-8.f), acc[2*iy+1], acc[2*iy+0]);
            acc[2*iy+0] = acc[2*iy+1] = _mm512_setzero_ps();
            info.store(ix, iy, sum);
        }
    }
}
#else
template <int nrc_y>
static void mul_mat_q4_0_r8_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    mul_mat_q4_0_r8_q8_2_avx2<nrc_y>(n, vx, bx, info, nrc_x);
}
#endif

template <int nrc_y>
static void mul_mat_q5_0_r4_q8_2_avx2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%4 == 0);
    Q8<nrc_y, block_q8_2_x4> q8(info);
    auto m4 = _mm256_set1_epi8(0xf);
    auto m5 = _mm256_set1_epi8(0x10);
#ifndef HAVE_FANCY_SIMD
    auto m1 = _mm256_set1_epi16(1);
#endif
    auto mscale = _mm256_set_m128(_mm_set1_ps(-8.f), _mm_set1_ps(1.f));
    int nb = n / QK5_0;
    __m256 acc[nrc_y] = {};
    __m256i qx[4];
    float d8[8*nrc_y];
    auto prepare = [&qx, &m4, &m5] (const block_q5_0_r4& iq5) {
        auto scales128 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)iq5.d));
        auto scales = _mm256_set_m128(scales128, scales128);
        auto bits1 = _mm256_loadu_si256((const __m256i *)iq5.qs+0);
        auto bits2 = _mm256_loadu_si256((const __m256i *)iq5.qs+1);
        auto hbits = _mm_loadu_si128((const __m128i *)iq5.qh);
        auto hb = MM256_SET_M128I(_mm_srli_epi16(hbits, 1), hbits);
        qx[0] = _mm256_or_si256(_mm256_and_si256(bits1, m4), _mm256_and_si256(_mm256_slli_epi16(hb, 4), m5));
        qx[1] = _mm256_or_si256(_mm256_and_si256(bits2, m4), _mm256_and_si256(_mm256_slli_epi16(hb, 2), m5));
        qx[2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(bits1, 4), m4), _mm256_and_si256(hb, m5));
        qx[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(bits2, 4), m4), _mm256_and_si256(_mm256_srli_epi16(hb, 2), m5));;
        return scales;
    };
#ifdef HAVE_FANCY_SIMD
    auto dot = [&qx] (__m256i y) {
        auto sumi = _mm256_setzero_si256();
        sumi = _mm256_dpbusd_epi32(sumi, qx[0], _mm256_shuffle_epi32(y, 0x00));
        sumi = _mm256_dpbusd_epi32(sumi, qx[1], _mm256_shuffle_epi32(y, 0x55));
        sumi = _mm256_dpbusd_epi32(sumi, qx[2], _mm256_shuffle_epi32(y, 0xaa));
        sumi = _mm256_dpbusd_epi32(sumi, qx[3], _mm256_shuffle_epi32(y, 0xff));
        return sumi;
    };
#else
    auto dot = [&qx, &m1] (__m256i y) {
        auto sumi1 = _mm256_add_epi16(_mm256_maddubs_epi16(qx[0], _mm256_shuffle_epi32(y, 0x00)),
                                      _mm256_maddubs_epi16(qx[1], _mm256_shuffle_epi32(y, 0x55)));
        auto sumi2 = _mm256_add_epi16(_mm256_maddubs_epi16(qx[2], _mm256_shuffle_epi32(y, 0xaa)),
                                      _mm256_maddubs_epi16(qx[3], _mm256_shuffle_epi32(y, 0xff)));
        auto sumi = _mm256_madd_epi16(m1, _mm256_add_epi16(sumi1, sumi2));
        return sumi;
    };
#endif
    for (int ix = 0; ix < nrc_x; ix += 4) {
        const block_q5_0_r4 * iq5 = (const block_q5_0_r4 *)((const char *)vx + ix*bx);
        for (int ib4 = 0; ib4 < nb/4; ++ib4) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto scales = convert_scales((const uint16_t *)q8.y[iy][ib4].d);
                _mm256_storeu_ps(d8 + 8*iy, _mm256_mul_ps(mscale, scales));
            }
            for (int k = 0; k < 4; ++k) {
                auto scales = prepare(iq5[4*ib4+k]);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto sumi = dot(_mm256_loadu_si256((const __m256i*)q8.y[iy][ib4].qs+k));
                    auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8[8*iy+k]));
                    acc[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[iy]);
                    acc[iy] = _mm256_fmadd_ps(scales, _mm256_set1_ps(d8[8*iy+k+4]), acc[iy]);
                }
            }
        }
        for (int ib = 4*(nb/4); ib < nb; ++ib) {
            auto scales = prepare(iq5[ib]);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto qy = (const block_q8_2 *)q8.y[iy];
                auto sumi = dot(_mm256_loadu_si256((const __m256i*)qy[ib].qs));
                auto [d8, m8] = ScaleHelperQ8_2::prepare1(qy + ib);
                auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8));
                acc[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[iy]);
                acc[iy] = _mm256_fmadd_ps(scales, _mm256_set1_ps(-8.f*m8), acc[iy]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            auto sum = _mm_add_ps(_mm256_castps256_ps128(acc[iy]), _mm256_extractf128_ps(acc[iy], 1));
            info.store(ix, iy, sum);
            acc[iy] = _mm256_setzero_ps();
        }
    }
}

#ifdef IQK_OPT319_LEGACY_R_DECODE_ZMM
static void mul_mat_q5_0_r4_q8_2_ny1_zmm(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%4 == 0);
    Q8<1, block_q8_2_x4> q8(info);
    auto m4 = _mm512_set1_epi8(0xf);
    auto m5 = _mm512_set1_epi8(0x10);
    auto mscale = _mm256_set_m128(_mm_set1_ps(-8.f), _mm_set1_ps(1.f));
    int nb = n / QK5_0;
    int nrc_x8 = nrc_x & ~7;
    __m512i qx[4];
    float d8[8];
    auto prepare = [&qx, &m4, &m5] (const block_q5_0_r4& iq5l, const block_q5_0_r4& iq5h) {
        auto scales128 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)iq5l.d));
        auto scales1 = _mm256_set_m128(scales128, scales128);
        scales128 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)iq5h.d));
        auto scales2 = _mm256_set_m128(scales128, scales128);
        auto scales = _mm512_insertf32x8(_mm512_castps256_ps512(scales1), scales2, 1);
        auto bits1 = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)iq5l.qs+0)),
                _mm256_loadu_si256((const __m256i *)iq5h.qs+0), 1);
        auto bits2 = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)iq5l.qs+1)),
                _mm256_loadu_si256((const __m256i *)iq5h.qs+1), 1);
        auto hbits1 = _mm_loadu_si128((const __m128i *)iq5l.qh);
        auto hbits2 = _mm_loadu_si128((const __m128i *)iq5h.qh);
        auto hb1 = MM256_SET_M128I(_mm_srli_epi16(hbits1, 1), hbits1);
        auto hb2 = MM256_SET_M128I(_mm_srli_epi16(hbits2, 1), hbits2);
        auto hb = _mm512_inserti32x8(_mm512_castsi256_si512(hb1), hb2, 1);
        qx[0] = _mm512_or_si512(_mm512_and_si512(bits1, m4), _mm512_and_si512(_mm512_slli_epi16(hb, 4), m5));
        qx[1] = _mm512_or_si512(_mm512_and_si512(bits2, m4), _mm512_and_si512(_mm512_slli_epi16(hb, 2), m5));
        qx[2] = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(bits1, 4), m4), _mm512_and_si512(hb, m5));
        qx[3] = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(bits2, 4), m4), _mm512_and_si512(_mm512_srli_epi16(hb, 2), m5));
        return scales;
    };
    auto dot = [&qx] (__m256i y8) {
        auto y = _mm512_inserti32x8(_mm512_castsi256_si512(y8), y8, 1);
        auto sumi = _mm512_setzero_si512();
        sumi = _mm512_dpbusd_epi32(sumi, qx[0], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0x00)));
        sumi = _mm512_dpbusd_epi32(sumi, qx[1], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0x55)));
        sumi = _mm512_dpbusd_epi32(sumi, qx[2], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0xaa)));
        sumi = _mm512_dpbusd_epi32(sumi, qx[3], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0xff)));
        return sumi;
    };
    for (int ix = 0; ix < nrc_x8; ix += 8) {
        const block_q5_0_r4 * iq5l = (const block_q5_0_r4 *)((const char *)vx + (ix+0)*bx);
        const block_q5_0_r4 * iq5h = (const block_q5_0_r4 *)((const char *)vx + (ix+4)*bx);
        auto acc = _mm512_setzero_ps();
        for (int ib4 = 0; ib4 < nb/4; ++ib4) {
            _mm256_storeu_ps(d8, _mm256_mul_ps(mscale, convert_scales((const uint16_t *)q8.y[0][ib4].d)));
            for (int k = 0; k < 4; ++k) {
                auto scales = prepare(iq5l[4*ib4+k], iq5h[4*ib4+k]);
                auto sumi = dot(_mm256_loadu_si256((const __m256i*)q8.y[0][ib4].qs+k));
                auto d4d8 = _mm512_mul_ps(scales, _mm512_set1_ps(d8[k]));
                acc = _mm512_fmadd_ps(d4d8, _mm512_cvtepi32_ps(sumi), acc);
                acc = _mm512_fmadd_ps(scales, _mm512_set1_ps(d8[k+4]), acc);
            }
        }
        for (int ib = 4*(nb/4); ib < nb; ++ib) {
            auto scales = prepare(iq5l[ib], iq5h[ib]);
            auto qy = (const block_q8_2 *)q8.y[0];
            auto sumi = dot(_mm256_loadu_si256((const __m256i*)qy[ib].qs));
            auto [d8s, m8] = ScaleHelperQ8_2::prepare1(qy + ib);
            auto d4d8 = _mm512_mul_ps(scales, _mm512_set1_ps(d8s));
            acc = _mm512_fmadd_ps(d4d8, _mm512_cvtepi32_ps(sumi), acc);
            acc = _mm512_fmadd_ps(scales, _mm512_set1_ps(-8.f*m8), acc);
        }
        auto sum1 = _mm_add_ps(_mm512_extractf32x4_ps(acc, 0), _mm512_extractf32x4_ps(acc, 1));
        auto sum2 = _mm_add_ps(_mm512_extractf32x4_ps(acc, 2), _mm512_extractf32x4_ps(acc, 3));
        info.store(ix+0, 0, sum1);
        info.store(ix+4, 0, sum2);
    }
    if (nrc_x8 < nrc_x) {
        DataInfo tail = info;
        tail.s += nrc_x8;
        mul_mat_q5_0_r4_q8_2_avx2<1>(n, (const char *)vx + nrc_x8*bx, bx, tail, nrc_x - nrc_x8);
    }
}
#endif

#ifdef HAVE_FANCY_SIMD
template <int nrc_y>
static void mul_mat_q5_0_r4_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    if constexpr (nrc_y == 1) {
#ifdef IQK_OPT319_LEGACY_R_DECODE_ZMM
        if (iqk_legacy_r_decode_zmm_enabled()) {
            mul_mat_q5_0_r4_q8_2_ny1_zmm(n, vx, bx, info, nrc_x);
            return;
        }
#endif
        mul_mat_q5_0_r4_q8_2_avx2<1>(n, vx, bx, info, nrc_x);
    } else {
    GGML_ASSERT(nrc_x%8 == 0);
    Q8<nrc_y, block_q8_2_x4> q8(info);
    auto m4 = _mm512_set1_epi8(0xf);
    auto m5 = _mm512_set1_epi8(0x10);
    int nb = n / QK5_0;
    __m512  acc[2*nrc_y] = {};
    __m512i qx[4];
    float d8[8*nrc_y];
    auto prepare = [&qx, &m4, &m5] (const block_q5_0_r4& iq5l, const block_q5_0_r4& iq5h) {
        auto scales128 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)iq5l.d));
        auto scales1 = _mm256_set_m128(scales128, scales128);
        scales128 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)iq5h.d));
        auto scales2 = _mm256_set_m128(scales128, scales128);
        auto scales = _mm512_insertf32x8(_mm512_castps256_ps512(scales1), scales2, 1);
        auto bits1 = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)iq5l.qs+0)),
                _mm256_loadu_si256((const __m256i *)iq5h.qs+0), 1);
        auto bits2 = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)iq5l.qs+1)),
                _mm256_loadu_si256((const __m256i *)iq5h.qs+1), 1);
        auto hbits1 = _mm_loadu_si128((const __m128i *)iq5l.qh);
        auto hbits2 = _mm_loadu_si128((const __m128i *)iq5h.qh);
        auto hb1 = MM256_SET_M128I(_mm_srli_epi16(hbits1, 1), hbits1);
        auto hb2 = MM256_SET_M128I(_mm_srli_epi16(hbits2, 1), hbits2);
        auto hb = _mm512_inserti32x8(_mm512_castsi256_si512(hb1), hb2, 1);
        qx[0] = _mm512_or_si512(_mm512_and_si512(bits1, m4), _mm512_and_si512(_mm512_slli_epi16(hb, 4), m5));
        qx[1] = _mm512_or_si512(_mm512_and_si512(bits2, m4), _mm512_and_si512(_mm512_slli_epi16(hb, 2), m5));
        qx[2] = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(bits1, 4), m4), _mm512_and_si512(hb, m5));
        qx[3] = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(bits2, 4), m4), _mm512_and_si512(_mm512_srli_epi16(hb, 2), m5));
        return scales;
    };
    auto dot = [&qx] (__m256i y8) {
        auto y = _mm512_inserti32x8(_mm512_castsi256_si512(y8), y8, 1);
        auto sumi = _mm512_setzero_si512();
        sumi = _mm512_dpbusd_epi32(sumi, qx[0], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0x00)));
        sumi = _mm512_dpbusd_epi32(sumi, qx[1], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0x55)));
        sumi = _mm512_dpbusd_epi32(sumi, qx[2], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0xaa)));
        sumi = _mm512_dpbusd_epi32(sumi, qx[3], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0xff)));
        return sumi;
    };
    for (int ix = 0; ix < nrc_x; ix += 8) {
        const block_q5_0_r4 * iq5l = (const block_q5_0_r4 *)((const char *)vx + (ix+0)*bx);
        const block_q5_0_r4 * iq5h = (const block_q5_0_r4 *)((const char *)vx + (ix+4)*bx);
        for (int ib4 = 0; ib4 < nb/4; ++ib4) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                _mm256_storeu_ps(d8+8*iy, convert_scales((const uint16_t *)q8.y[iy][ib4].d));
            }
            for (int k = 0; k < 4; ++k) {
                auto scales = prepare(iq5l[4*ib4+k], iq5h[4*ib4+k]);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto sumi = dot(_mm256_loadu_si256((const __m256i*)q8.y[iy][ib4].qs+k));
                    auto dy = _mm512_set1_ps(d8[8*iy+k]);
                    acc[2*iy+0] = _mm512_fmadd_ps(_mm512_mul_ps(scales, dy), _mm512_cvtepi32_ps(sumi), acc[2*iy+0]);
                    acc[2*iy+1] = _mm512_fmadd_ps(scales, _mm512_set1_ps(d8[8*iy+k+4]), acc[2*iy+1]);
                }
            }
        }
        for (int ib = 4*(nb/4); ib < nb; ++ib) {
            auto scales = prepare(iq5l[ib], iq5h[ib]);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto qy = (const block_q8_2 *)q8.y[iy];
                auto sumi = dot(_mm256_loadu_si256((const __m256i*)qy[ib].qs));
                auto [d8, m8] = ScaleHelperQ8_2::prepare1(qy + ib);
                auto dy = _mm512_set1_ps(d8);
                acc[2*iy+0] = _mm512_fmadd_ps(_mm512_mul_ps(scales, dy), _mm512_cvtepi32_ps(sumi), acc[2*iy+0]);
                acc[2*iy+1] = _mm512_fmadd_ps(scales, _mm512_set1_ps(m8), acc[2*iy+1]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            auto sum512 = _mm512_fmadd_ps(_mm512_set1_ps(-8.f), acc[2*iy+1], acc[2*iy+0]);
            acc[2*iy+0] = acc[2*iy+1] = _mm512_setzero_ps();
            auto sum1 = _mm_add_ps(_mm512_extractf32x4_ps(sum512, 0), _mm512_extractf32x4_ps(sum512, 1));
            auto sum2 = _mm_add_ps(_mm512_extractf32x4_ps(sum512, 2), _mm512_extractf32x4_ps(sum512, 3));
            info.store(ix+0, iy, sum1);
            info.store(ix+4, iy, sum2);
        }
    }
    }
}
#else
template <int nrc_y>
static void mul_mat_q5_0_r4_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    mul_mat_q5_0_r4_q8_2_avx2<nrc_y>(n, vx, bx, info, nrc_x);
}
#endif

template <int nrc_y>
static void mul_mat_q6_0_r4_q8_2_avx2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%4 == 0);
    Q8<nrc_y, block_q8_2_x4> q8(info);
    auto m4 = _mm256_set1_epi8(0xf);
    auto m6 = _mm256_set1_epi8(0x30);
    auto mscale = _mm256_set_m128(_mm_set1_ps(-16.f), _mm_set1_ps(1.f));
#ifndef HAVE_FANCY_SIMD
    auto m1 = _mm256_set1_epi16(1);
#endif
    int nb = n / QK6_0;
    __m256 acc[nrc_y] = {};
    float d8[8*nrc_y];
    __m256i qx[4];
    auto prepare = [&qx, &m4, &m6] (const block_q6_0_r4& iq6) {
        auto scales128 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)iq6.d));
        auto scales = _mm256_set_m128(scales128, scales128);
        auto bits1 = _mm256_loadu_si256((const __m256i *)iq6.qs+0);
        auto bits2 = _mm256_loadu_si256((const __m256i *)iq6.qs+1);
        auto hbits = _mm256_loadu_si256((const __m256i *)iq6.qh);
        qx[0] = _mm256_or_si256(_mm256_and_si256(bits1, m4), _mm256_and_si256(_mm256_slli_epi16(hbits, 4), m6));
        qx[1] = _mm256_or_si256(_mm256_and_si256(bits2, m4), _mm256_and_si256(_mm256_slli_epi16(hbits, 2), m6));
        qx[2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(bits1, 4), m4), _mm256_and_si256(hbits, m6));
        qx[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(bits2, 4), m4), _mm256_and_si256(_mm256_srli_epi16(hbits, 2), m6));
        return scales;
    };
#ifdef HAVE_FANCY_SIMD
    auto dot = [&qx] (__m256i y) {
        auto sumi = _mm256_dpbusd_epi32(_mm256_setzero_si256(), qx[0], _mm256_shuffle_epi32(y, 0x00));
        sumi = _mm256_dpbusd_epi32(sumi, qx[1], _mm256_shuffle_epi32(y, 0x55));
        sumi = _mm256_dpbusd_epi32(sumi, qx[2], _mm256_shuffle_epi32(y, 0xaa));
        sumi = _mm256_dpbusd_epi32(sumi, qx[3], _mm256_shuffle_epi32(y, 0xff));
        return sumi;
    };
#else
    auto dot = [&qx, &m1] (__m256i y) {
        auto sumi1 = _mm256_add_epi16(_mm256_maddubs_epi16(qx[0], _mm256_shuffle_epi32(y, 0x00)),
                                      _mm256_maddubs_epi16(qx[1], _mm256_shuffle_epi32(y, 0x55)));
        auto sumi2 = _mm256_add_epi16(_mm256_maddubs_epi16(qx[2], _mm256_shuffle_epi32(y, 0xaa)),
                                      _mm256_maddubs_epi16(qx[3], _mm256_shuffle_epi32(y, 0xff)));
        auto sumi = _mm256_add_epi32(_mm256_madd_epi16(m1, sumi1), _mm256_madd_epi16(m1, sumi2));
        return sumi;
    };
#endif
    for (int ix = 0; ix < nrc_x; ix += 4) {
        const block_q6_0_r4 * iq6 = (const block_q6_0_r4 *)((const char *)vx + ix*bx);
        for (int ib4 = 0; ib4 < nb/4; ++ib4) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto scales = convert_scales((const uint16_t *)q8.y[iy][ib4].d);
                _mm256_storeu_ps(d8 + 8*iy,  _mm256_mul_ps(scales, mscale));
            }
            for (int k = 0; k < 4; ++k) {
                auto scales = prepare(iq6[4*ib4+k]);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto sumi = dot(_mm256_loadu_si256((const __m256i*)q8.y[iy][ib4].qs+k));
                    auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8[8*iy+k]));
                    acc[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[iy]);
                    acc[iy] = _mm256_fmadd_ps(scales, _mm256_set1_ps(d8[8*iy+k+4]), acc[iy]);
                }
            }
        }
        for (int ib = 4*(nb/4); ib < nb; ++ib) {
            auto scales = prepare(iq6[ib]);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto qy = (const block_q8_2 *)q8.y[iy];
                auto sumi = dot(_mm256_loadu_si256((const __m256i*)qy[ib].qs));
                auto [d8, m8] = ScaleHelperQ8_2::prepare1(qy + ib);
                auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8));
                acc[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[iy]);
                acc[iy] = _mm256_fmadd_ps(scales, _mm256_set1_ps(-16.f*m8), acc[iy]);
            }
        }

        for (int iy = 0; iy < nrc_y; ++iy) {
            auto sum = _mm_add_ps(_mm256_castps256_ps128(acc[iy]), _mm256_extractf128_ps(acc[iy], 1));
            info.store(ix, iy, sum);
            acc[iy] = _mm256_setzero_ps();
        }
    }
}

#ifdef HAVE_FANCY_SIMD
template <int nrc_y>
static void mul_mat_q6_0_r4_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    if constexpr (nrc_y == 1) {
        mul_mat_q6_0_r4_q8_2_avx2<1>(n, vx, bx, info, nrc_x);
    } else {
    GGML_ASSERT(nrc_x%8 == 0);
    Q8<nrc_y, block_q8_2_x4> q8(info);
    auto m4 = _mm512_set1_epi8(0xf);
    auto m6 = _mm512_set1_epi8(0x30);
    int nb = n / QK6_0;
    __m512  acc[2*nrc_y] = {};
    __m512i qx[4];
    float d8[8*nrc_y];
    auto prepare = [&qx, &m4, &m6] (const block_q6_0_r4& iq6l, const block_q6_0_r4& iq6h) {
        auto scales128 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)iq6l.d));
        auto scales1 = _mm256_set_m128(scales128, scales128);
        scales128 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)iq6h.d));
        auto scales2 = _mm256_set_m128(scales128, scales128);
        auto scales = _mm512_insertf32x8(_mm512_castps256_ps512(scales1), scales2, 1);
        auto bits1 = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)iq6l.qs+0)),
                                                               _mm256_loadu_si256((const __m256i *)iq6h.qs+0), 1);
        auto bits2 = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)iq6l.qs+1)),
                                                               _mm256_loadu_si256((const __m256i *)iq6h.qs+1), 1);
        auto hbits1 = _mm256_loadu_si256((const __m256i *)iq6l.qh);
        auto hbits2 = _mm256_loadu_si256((const __m256i *)iq6h.qh);
        auto hb = _mm512_inserti32x8(_mm512_castsi256_si512(hbits1), hbits2, 1);
        qx[0] = _mm512_and_si512(bits1, m4) | _mm512_and_si512(_mm512_slli_epi16(hb, 4), m6);
        qx[1] = _mm512_and_si512(bits2, m4) | _mm512_and_si512(_mm512_slli_epi16(hb, 2), m6);;
        qx[2] = _mm512_and_si512(_mm512_srli_epi16(bits1, 4), m4) | _mm512_and_si512(hb, m6);
        qx[3] = _mm512_and_si512(_mm512_srli_epi16(bits2, 4), m4) | _mm512_and_si512(_mm512_srli_epi16(hb, 2), m6);
        return scales;
    };
    auto dot = [&qx] (__m256i y8) {
        auto y = _mm512_inserti32x8(_mm512_castsi256_si512(y8), y8, 1);
        auto sumi = _mm512_setzero_si512();
        sumi = _mm512_dpbusd_epi32(sumi, qx[0], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0x00)));
        sumi = _mm512_dpbusd_epi32(sumi, qx[1], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0x55)));
        sumi = _mm512_dpbusd_epi32(sumi, qx[2], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0xaa)));
        sumi = _mm512_dpbusd_epi32(sumi, qx[3], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0xff)));
        return sumi;
    };
    for (int ix = 0; ix < nrc_x; ix += 8) {
        const block_q6_0_r4 * iq6l = (const block_q6_0_r4 *)((const char *)vx + (ix+0)*bx);
        const block_q6_0_r4 * iq6h = (const block_q6_0_r4 *)((const char *)vx + (ix+4)*bx);
        for (int ib4 = 0; ib4 < nb/4; ++ib4) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto scales = convert_scales((const uint16_t *)q8.y[iy][ib4].d);
                _mm256_storeu_ps(d8 + 8*iy, scales);
            }
            for (int k = 0; k < 4; ++k) {
                auto scales = prepare(iq6l[4*ib4+k], iq6h[4*ib4+k]);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto sumi = dot(_mm256_loadu_si256((const __m256i*)q8.y[iy][ib4].qs+k));
                    auto dy = _mm512_set1_ps(d8[8*iy+k]);
                    acc[2*iy+0] = _mm512_fmadd_ps(_mm512_mul_ps(scales, dy), _mm512_cvtepi32_ps(sumi), acc[2*iy+0]);
                    acc[2*iy+1] = _mm512_fmadd_ps(scales, _mm512_set1_ps(d8[8*iy+k+4]), acc[2*iy+1]);
                }
            }
        }
        for (int ib = 4*(nb/4); ib < nb; ++ib) {
            auto scales = prepare(iq6l[ib], iq6h[ib]);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto qy = (const block_q8_2 *)q8.y[iy];
                auto sumi = dot(_mm256_loadu_si256((const __m256i*)qy[ib].qs));
                auto [d8, m8] = ScaleHelperQ8_2::prepare1(qy + ib);
                auto dy = _mm512_set1_ps(d8);
                acc[2*iy+0] = _mm512_fmadd_ps(_mm512_mul_ps(scales, dy), _mm512_cvtepi32_ps(sumi), acc[2*iy+0]);
                acc[2*iy+1] = _mm512_fmadd_ps(scales, _mm512_set1_ps(m8), acc[2*iy+1]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            auto sum512 = _mm512_fmadd_ps(_mm512_set1_ps(-16.f), acc[2*iy+1], acc[2*iy+0]);
            acc[2*iy+0] = acc[2*iy+1] = _mm512_setzero_ps();
            auto sum1 = _mm_add_ps(_mm512_extractf32x4_ps(sum512, 0), _mm512_extractf32x4_ps(sum512, 1));
            auto sum2 = _mm_add_ps(_mm512_extractf32x4_ps(sum512, 2), _mm512_extractf32x4_ps(sum512, 3));
            info.store(ix+0, iy, sum1);
            info.store(ix+4, iy, sum2);
        }
    }
    }
}
#else
template <int nrc_y>
static void mul_mat_q6_0_r4_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    mul_mat_q6_0_r4_q8_2_avx2<nrc_y>(n, vx, bx, info, nrc_x);
}
#endif

#ifdef HAVE_FANCY_SIMD
inline __m512i qx_r8_q8_dot_product(const __m512i * qx, const int8_t * y) {
    auto y4l = _mm_loadu_si128((const __m128i*)y+0);
    auto y4h = _mm_loadu_si128((const __m128i*)y+1);
    auto y8l = MM256_SET_M128I(y4l, y4l);
    auto y8h = MM256_SET_M128I(y4h, y4h);
    auto yl  = _mm512_inserti32x8(_mm512_castsi256_si512(y8l), y8l, 1);
    auto yh  = _mm512_inserti32x8(_mm512_castsi256_si512(y8h), y8h, 1);
    auto sumi = _mm512_setzero_si512();
    sumi = _mm512_dpbusd_epi32(sumi, qx[0], _mm512_shuffle_epi32(yl, _MM_PERM_ENUM(0x00)));
    sumi = _mm512_dpbusd_epi32(sumi, qx[1], _mm512_shuffle_epi32(yl, _MM_PERM_ENUM(0x55)));
    sumi = _mm512_dpbusd_epi32(sumi, qx[2], _mm512_shuffle_epi32(yl, _MM_PERM_ENUM(0xaa)));
    sumi = _mm512_dpbusd_epi32(sumi, qx[3], _mm512_shuffle_epi32(yl, _MM_PERM_ENUM(0xff)));
    sumi = _mm512_dpbusd_epi32(sumi, qx[4], _mm512_shuffle_epi32(yh, _MM_PERM_ENUM(0x00)));
    sumi = _mm512_dpbusd_epi32(sumi, qx[5], _mm512_shuffle_epi32(yh, _MM_PERM_ENUM(0x55)));
    sumi = _mm512_dpbusd_epi32(sumi, qx[6], _mm512_shuffle_epi32(yh, _MM_PERM_ENUM(0xaa)));
    sumi = _mm512_dpbusd_epi32(sumi, qx[7], _mm512_shuffle_epi32(yh, _MM_PERM_ENUM(0xff)));
    return sumi;
}
inline __m256i qx_r8_q8_dot_product(const __m256i * qx, const int8_t * y) {
    auto y4l = _mm_loadu_si128((const __m128i*)y+0);
    auto y4h = _mm_loadu_si128((const __m128i*)y+1);
    auto yl  = MM256_SET_M128I(y4l, y4l);
    auto yh  = MM256_SET_M128I(y4h, y4h);
    auto sumi = _mm256_setzero_si256();
    sumi = _mm256_dpbusd_epi32(sumi, qx[0], _mm256_shuffle_epi32(yl, 0x00));
    sumi = _mm256_dpbusd_epi32(sumi, qx[1], _mm256_shuffle_epi32(yl, 0x55));
    sumi = _mm256_dpbusd_epi32(sumi, qx[2], _mm256_shuffle_epi32(yl, 0xaa));
    sumi = _mm256_dpbusd_epi32(sumi, qx[3], _mm256_shuffle_epi32(yl, 0xff));
    sumi = _mm256_dpbusd_epi32(sumi, qx[4], _mm256_shuffle_epi32(yh, 0x00));
    sumi = _mm256_dpbusd_epi32(sumi, qx[5], _mm256_shuffle_epi32(yh, 0x55));
    sumi = _mm256_dpbusd_epi32(sumi, qx[6], _mm256_shuffle_epi32(yh, 0xaa));
    sumi = _mm256_dpbusd_epi32(sumi, qx[7], _mm256_shuffle_epi32(yh, 0xff));
    return sumi;
}
inline __m256i q8_0_r8_dot_product(const uint8_t * x, const int8_t * y, __m256i * qx) {
    for (int i = 0; i < 8; ++i) {
        qx[i] = _mm256_add_epi8(_mm256_loadu_si256((const __m256i *)x+i), _mm256_set1_epi8(127));
    }
    return qx_r8_q8_dot_product(qx, y);
}
template <int nrc_y, bool fp16_scale = false>
static void mul_mat_q8_0_r8_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%16 == 0);
    Q8<nrc_y, block_q8_2_x4> q8(info);
    int nb = n / QK8_0;
    if constexpr (nrc_y == 1) {
        __m256 acc[2] = {};
        __m256i qx[8];
        float d8[8];
        for (int ix = 0; ix < nrc_x; ix += 8) {
            const block_q8_0_r8 * iq8 = (const block_q8_0_r8 *)((const char *)vx + ix*bx);
            for (int ib4 = 0; ib4 < nb/4; ++ib4) {
                _mm256_storeu_ps(d8, convert_scales_T<fp16_scale>((const uint16_t *)q8.y[0][ib4].d));
                for (int k = 0; k < 4; ++k) {
                    auto scales = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq8[4*ib4+k].d));
                    auto sumi = q8_0_r8_dot_product((const uint8_t *)iq8[4*ib4+k].qs, q8.y[0][ib4].qs+32*k, qx);
                    auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8[k]));
                    acc[0] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[0]);
                    acc[1] = _mm256_fmadd_ps(scales, _mm256_set1_ps(d8[k+4]), acc[1]);
                }
            }
            if (4*(nb/4) < nb) {
                auto qy = (const block_q8_2 *)q8.y[0];
                for (int ib = 4*(nb/4); ib < nb; ++ib) {
                    auto scales = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq8[ib].d));
                    auto sumi = q8_0_r8_dot_product((const uint8_t *)iq8[ib].qs, qy[ib].qs, qx);
                    auto [d8, m8] = std::conditional_t<fp16_scale, ScaleHelperQ8_2H, ScaleHelperQ8_2>::prepare1(qy + ib);
                    auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8));
                    acc[0] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[0]);
                    acc[1] = _mm256_fmadd_ps(scales, _mm256_set1_ps(m8), acc[1]);
                }
            }
            info.store(ix, 0, _mm256_fmadd_ps(_mm256_set1_ps(-127.f), acc[1], acc[0]));
            acc[0] = acc[1] = _mm256_setzero_ps();
        }
    } else {
        __m512  acc[2*nrc_y] = {};
        __m512i qx[8];
        float d8[8*nrc_y];
        for (int ix = 0; ix < nrc_x; ix += 16) {
            const block_q8_0_r8 * q8l = (const block_q8_0_r8 *)((const char *)vx + (ix+0)*bx);
            const block_q8_0_r8 * q8h = (const block_q8_0_r8 *)((const char *)vx + (ix+8)*bx);
            for (int ib4 = 0; ib4 < nb/4; ++ib4) {
                for (int iy = 0; iy < nrc_y; ++iy) {
                    _mm256_storeu_ps(d8+8*iy, convert_scales_T<fp16_scale>((const uint16_t *)q8.y[iy][ib4].d));
                }
                for (int k = 0; k < 4; ++k) {
                    auto scales1  = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)q8l[4*ib4+k].d));
                    auto scales2  = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)q8h[4*ib4+k].d));
                    auto scales   = _mm512_insertf32x8(_mm512_castps256_ps512(scales1), scales2, 1);
                    for (int j = 0; j < 8; ++j) {
                        qx[j] = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)q8l[4*ib4+k].qs+j)),
                                                                          _mm256_loadu_si256((const __m256i *)q8h[4*ib4+k].qs+j), 1);
                        qx[j] = _mm512_add_epi8(qx[j], _mm512_set1_epi8(127));
                    }
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        auto sumi = qx_r8_q8_dot_product(qx, q8.y[iy][ib4].qs+32*k);
                        auto dy = _mm512_set1_ps(d8[8*iy+k]);
                        acc[2*iy+0] = _mm512_fmadd_ps(_mm512_mul_ps(scales, dy), _mm512_cvtepi32_ps(sumi), acc[2*iy+0]);
                        acc[2*iy+1] = _mm512_fmadd_ps(scales, _mm512_set1_ps(d8[8*iy+k+4]), acc[2*iy+1]);
                    }
                }
            }
            for (int ib = 4*(nb/4); ib < nb; ++ib) {
                auto scales1  = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)q8l[ib].d));
                auto scales2  = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)q8h[ib].d));
                auto scales   = _mm512_insertf32x8(_mm512_castps256_ps512(scales1), scales2, 1);
                for (int j = 0; j < 8; ++j) {
                    qx[j] = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)q8l[ib].qs+j)),
                                                                      _mm256_loadu_si256((const __m256i *)q8h[ib].qs+j), 1);
                    qx[j] = _mm512_add_epi8(qx[j], _mm512_set1_epi8(127));
                }
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto qy = (const block_q8_2 *)q8.y[iy];
                    auto sumi = qx_r8_q8_dot_product(qx, qy[ib].qs);
                    auto [d8, m8] = std::conditional_t<fp16_scale, ScaleHelperQ8_2H, ScaleHelperQ8_2>::prepare1(qy + ib);
                    auto dy = _mm512_set1_ps(d8);
                    acc[2*iy+0] = _mm512_fmadd_ps(_mm512_mul_ps(scales, dy), _mm512_cvtepi32_ps(sumi), acc[2*iy+0]);
                    acc[2*iy+1] = _mm512_fmadd_ps(scales, _mm512_set1_ps(m8), acc[2*iy+1]);
                }
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto sum512 = _mm512_fmadd_ps(_mm512_set1_ps(-127.f), acc[2*iy+1], acc[2*iy+0]);
                info.store(ix, iy, sum512);
                acc[2*iy+0] = acc[2*iy+1] = _mm512_setzero_ps();
            }
        }
    }
}
// C6-IQKQ8PF-FP16S: Q8_0_R8 x Q8_2_X4 with fp16 activation scales (activations from quantize_row_q8_0).
template <int nrc_y>
static void mul_mat_q8_0_r8_q8_2H(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    mul_mat_q8_0_r8_q8_2<nrc_y, true>(n, vx, bx, info, nrc_x);
}

// -------------------------------------------------------------------------------------------------
// P5b (#30036): Zen 5 AVX-512 VNNI Q8_0 kernels using XOR 0x80 (u8 = w + 128) + comp-seeded
// (-128 * isum) vpdpbusd. Zero extra FP32 FMA, exact integer cancellation, <= 27 ZMMs (0 spills).
// -------------------------------------------------------------------------------------------------
#if defined(__GNUC__) || defined(__clang__)
#define IQK_Q8_ZMM_NOINLINE __attribute__((noinline))
#else
#define IQK_Q8_ZMM_NOINLINE
#endif

static inline int32_t iqk_load_i32_u(const void * p) {
    int32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static inline void iqk_transpose_16x32_stage02_from_z(const __m512i z[8], __m512i u[8]) {
    const __m512i t0 = _mm512_unpacklo_epi32(z[0], z[1]);
    const __m512i t1 = _mm512_unpackhi_epi32(z[0], z[1]);
    const __m512i t2 = _mm512_unpacklo_epi32(z[2], z[3]);
    const __m512i t3 = _mm512_unpackhi_epi32(z[2], z[3]);
    const __m512i t4 = _mm512_unpacklo_epi32(z[4], z[5]);
    const __m512i t5 = _mm512_unpackhi_epi32(z[4], z[5]);
    const __m512i t6 = _mm512_unpacklo_epi32(z[6], z[7]);
    const __m512i t7 = _mm512_unpackhi_epi32(z[6], z[7]);

    u[0] = _mm512_unpacklo_epi64(t0, t2);
    u[1] = _mm512_unpackhi_epi64(t0, t2);
    u[2] = _mm512_unpacklo_epi64(t1, t3);
    u[3] = _mm512_unpackhi_epi64(t1, t3);
    u[4] = _mm512_unpacklo_epi64(t4, t6);
    u[5] = _mm512_unpackhi_epi64(t4, t6);
    u[6] = _mm512_unpacklo_epi64(t5, t7);
    u[7] = _mm512_unpackhi_epi64(t5, t7);
}

static inline void iqk_transpose_16x32_xor80_stage02(
        const block_q8_0 * const x16[16], const int ib, const __m512i off8, __m512i u[8]) {
    __m512i z[8];
    for (int r = 0; r < 4; ++r) {
        __m256i lo0 = _mm256_loadu_si256((const __m256i *) x16[r    ][ib].qs);
        __m256i hi0 = _mm256_loadu_si256((const __m256i *) x16[r + 4][ib].qs);
        z[r] = _mm512_xor_si512(_mm512_inserti64x4(_mm512_castsi256_si512(lo0), hi0, 1), off8);

        __m256i lo1 = _mm256_loadu_si256((const __m256i *) x16[r +  8][ib].qs);
        __m256i hi1 = _mm256_loadu_si256((const __m256i *) x16[r + 12][ib].qs);
        z[r + 4] = _mm512_xor_si512(_mm512_inserti64x4(_mm512_castsi256_si512(lo1), hi1, 1), off8);
    }
    iqk_transpose_16x32_stage02_from_z(z, u);
}

static IQK_Q8_ZMM_NOINLINE void mul_mat_q8_0_q8_2H_zmm_ny1(
        int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    const int nb  = n / QK8_0;
    const int nb4 = nb / 4;
    const block_q8_2_x4 * y4 = (const block_q8_2_x4 *) info.src1_row(0);
    const block_q8_2    * qy = (const block_q8_2    *) y4;
    const __m512i off8  = _mm512_set1_epi8((char) 0x80);
    const __m256i off8h = _mm256_set1_epi8((char) 0x80);

    int ix = 0;
    for (; ix + 3 < nrc_x; ix += 4) {
        const block_q8_0 * x[4];
        for (int r = 0; r < 4; ++r) {
            x[r] = (const block_q8_0 *) ((const char *) vx + (ix + r) * bx);
        }
        __m512 acc[4] = { _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps() };
        for (int i4 = 0; i4 < nb4; ++i4) {
            float da[4];
            _mm_storeu_ps(da, _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) y4[i4].d)));
            const int32_t s0 = -16 * (int32_t)(int16_t) y4[i4].d[4];
            const int32_t s1 = -16 * (int32_t)(int16_t) y4[i4].d[5];
            const int32_t s2 = -16 * (int32_t)(int16_t) y4[i4].d[6];
            const int32_t s3 = -16 * (int32_t)(int16_t) y4[i4].d[7];
            const __m512i seed01 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(s0)), _mm256_set1_epi32(s1), 1);
            const __m512i seed23 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(s2)), _mm256_set1_epi32(s3), 1);
            const __m512i ay01   = _mm512_loadu_si512((const __m512i *) (y4[i4].qs +  0));
            const __m512i ay23   = _mm512_loadu_si512((const __m512i *) (y4[i4].qs + 64));
            const int b0 = 4 * i4;
            for (int r = 0; r < 4; ++r) {
                const __m512i qx01 = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) x[r][b0 + 0].qs)),
                    _mm256_loadu_si256((const __m256i *) x[r][b0 + 1].qs), 1);
                const __m512i d01 = _mm512_dpbusd_epi32(seed01, _mm512_xor_si512(qx01, off8), ay01);
                const float sc0 = GGML_FP16_TO_FP32(x[r][b0 + 0].d) * da[0];
                const float sc1 = GGML_FP16_TO_FP32(x[r][b0 + 1].d) * da[1];
                const __m512 vsc01 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(sc0)), _mm256_set1_ps(sc1), 1);
                acc[r] = _mm512_fmadd_ps(vsc01, _mm512_cvtepi32_ps(d01), acc[r]);

                const __m512i qx23 = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) x[r][b0 + 2].qs)),
                    _mm256_loadu_si256((const __m256i *) x[r][b0 + 3].qs), 1);
                const __m512i d23 = _mm512_dpbusd_epi32(seed23, _mm512_xor_si512(qx23, off8), ay23);
                const float sc2 = GGML_FP16_TO_FP32(x[r][b0 + 2].d) * da[2];
                const float sc3 = GGML_FP16_TO_FP32(x[r][b0 + 3].d) * da[3];
                const __m512 vsc23 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(sc2)), _mm256_set1_ps(sc3), 1);
                acc[r] = _mm512_fmadd_ps(vsc23, _mm512_cvtepi32_ps(d23), acc[r]);
            }
        }
        float tail_sum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (int ib = 4 * nb4; ib < nb; ++ib) {
            const float da = GGML_FP16_TO_FP32(qy[ib].d);
            const __m256i seed = _mm256_set1_epi32(-16 * (int32_t)(int16_t) qy[ib].s);
            const __m256i ay   = _mm256_loadu_si256((const __m256i *) qy[ib].qs);
            for (int r = 0; r < 4; ++r) {
                const __m256i ux = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) x[r][ib].qs), off8h);
                const __m256i di = _mm256_dpbusd_epi32(seed, ux, ay);
                const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(di), _mm256_extracti128_si256(di, 1));
                const __m128i s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4e));
                const int32_t tot = _mm_cvtsi128_si32(_mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0xb1)));
                tail_sum[r] += GGML_FP16_TO_FP32(x[r][ib].d) * da * (float) tot;
            }
        }
        for (int r = 0; r < 4; ++r) {
            info.store(ix + r, 0, _mm512_reduce_add_ps(acc[r]) + tail_sum[r]);
        }
    }
    for (; ix < nrc_x; ++ix) {
        const block_q8_0 * x = (const block_q8_0 *) ((const char *) vx + ix * bx);
        __m512 acc = _mm512_setzero_ps();
        for (int i4 = 0; i4 < nb4; ++i4) {
            float da[4];
            _mm_storeu_ps(da, _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) y4[i4].d)));
            const int32_t s0 = -16 * (int32_t)(int16_t) y4[i4].d[4];
            const int32_t s1 = -16 * (int32_t)(int16_t) y4[i4].d[5];
            const int32_t s2 = -16 * (int32_t)(int16_t) y4[i4].d[6];
            const int32_t s3 = -16 * (int32_t)(int16_t) y4[i4].d[7];
            const __m512i seed01 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(s0)), _mm256_set1_epi32(s1), 1);
            const __m512i seed23 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(s2)), _mm256_set1_epi32(s3), 1);
            const int b0 = 4 * i4;
            const __m512i qx01 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) x[b0 + 0].qs)),
                _mm256_loadu_si256((const __m256i *) x[b0 + 1].qs), 1);
            const __m512i d01 = _mm512_dpbusd_epi32(seed01, _mm512_xor_si512(qx01, off8), _mm512_loadu_si512((const __m512i *) (y4[i4].qs + 0)));
            const __m512 vsc01 = _mm512_insertf32x8(
                _mm512_castps256_ps512(_mm256_set1_ps(GGML_FP16_TO_FP32(x[b0 + 0].d) * da[0])),
                _mm256_set1_ps(GGML_FP16_TO_FP32(x[b0 + 1].d) * da[1]), 1);
            acc = _mm512_fmadd_ps(vsc01, _mm512_cvtepi32_ps(d01), acc);

            const __m512i qx23 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) x[b0 + 2].qs)),
                _mm256_loadu_si256((const __m256i *) x[b0 + 3].qs), 1);
            const __m512i d23 = _mm512_dpbusd_epi32(seed23, _mm512_xor_si512(qx23, off8), _mm512_loadu_si512((const __m512i *) (y4[i4].qs + 64)));
            const __m512 vsc23 = _mm512_insertf32x8(
                _mm512_castps256_ps512(_mm256_set1_ps(GGML_FP16_TO_FP32(x[b0 + 2].d) * da[2])),
                _mm256_set1_ps(GGML_FP16_TO_FP32(x[b0 + 3].d) * da[3]), 1);
            acc = _mm512_fmadd_ps(vsc23, _mm512_cvtepi32_ps(d23), acc);
        }
        float tail_sum = 0.0f;
        for (int ib = 4 * nb4; ib < nb; ++ib) {
            const float da = GGML_FP16_TO_FP32(qy[ib].d);
            const __m256i seed = _mm256_set1_epi32(-16 * (int32_t)(int16_t) qy[ib].s);
            const __m256i ux   = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) x[ib].qs), off8h);
            const __m256i di   = _mm256_dpbusd_epi32(seed, ux, _mm256_loadu_si256((const __m256i *) qy[ib].qs));
            const __m128i s4   = _mm_add_epi32(_mm256_castsi256_si128(di), _mm256_extracti128_si256(di, 1));
            const __m128i s2   = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4e));
            const int32_t tot  = _mm_cvtsi128_si32(_mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0xb1)));
            tail_sum += GGML_FP16_TO_FP32(x[ib].d) * da * (float) tot;
        }
        info.store(ix, 0, _mm512_reduce_add_ps(acc) + tail_sum);
    }
}

// DS41F #35h: K-paired 4-row (R<=4) / 2-row (R=5..8) AVX-512 VNNI Q8_0 kernel.
// Avoids mul_mat_q8_0_q8_2H_zmm_fused's 16-stream strided DRAM thrash, per-block 16x32 transpose,
// and R-pass ny1 tail re-reads on non-16-multiple thread slices (e.g. 24 rows/thread on 96T).
template <int NR, int R>
static IQK_Q8_ZMM_NOINLINE void mul_mat_q8_0_q8_2H_zmm_kpaired(
        int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    static_assert(NR >= 1 && NR <= 4 && R >= 2 && R <= 8 && NR * R <= 16);
    Q8<R, block_q8_2_x4> q8(info);
    const int nb  = n / QK8_0;
    const int nb4 = nb / 4;
    const __m512i off8  = _mm512_set1_epi8((char) 0x80);
    const __m256i off8h = _mm256_set1_epi8((char) 0x80);

    int ix = 0;
    for (; ix + NR - 1 < nrc_x; ix += NR) {
        const block_q8_0 * x[NR];
        for (int r = 0; r < NR; ++r) {
            x[r] = (const block_q8_0 *) ((const char *) vx + (ix + r) * bx);
        }
        __m512 acc[NR][R];
        for (int r = 0; r < NR; ++r) {
            for (int c = 0; c < R; ++c) {
                acc[r][c] = _mm512_setzero_ps();
            }
        }
        for (int i4 = 0; i4 < nb4; ++i4) {
            float da[R][4];
            __m512i seed01[R], seed23[R];
            for (int c = 0; c < R; ++c) {
                _mm_storeu_ps(da[c], _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) q8.y[c][i4].d)));
                const int32_t s0 = -16 * (int32_t)(int16_t) q8.y[c][i4].d[4];
                const int32_t s1 = -16 * (int32_t)(int16_t) q8.y[c][i4].d[5];
                const int32_t s2 = -16 * (int32_t)(int16_t) q8.y[c][i4].d[6];
                const int32_t s3 = -16 * (int32_t)(int16_t) q8.y[c][i4].d[7];
                seed01[c] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(s0)), _mm256_set1_epi32(s1), 1);
                seed23[c] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(s2)), _mm256_set1_epi32(s3), 1);
            }
            const int b0 = 4 * i4;
            for (int r = 0; r < NR; ++r) {
                const __m512i qx01 = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) x[r][b0 + 0].qs)),
                    _mm256_loadu_si256((const __m256i *) x[r][b0 + 1].qs), 1);
                const __m512i ux01 = _mm512_xor_si512(qx01, off8);
                const float dx0 = GGML_FP16_TO_FP32(x[r][b0 + 0].d);
                const float dx1 = GGML_FP16_TO_FP32(x[r][b0 + 1].d);
                for (int c = 0; c < R; ++c) {
                    const __m512i ay01 = _mm512_loadu_si512((const __m512i *) (q8.y[c][i4].qs + 0));
                    const __m512i d01  = _mm512_dpbusd_epi32(seed01[c], ux01, ay01);
                    const __m512 vsc01 = _mm512_insertf32x8(
                        _mm512_castps256_ps512(_mm256_set1_ps(dx0 * da[c][0])),
                        _mm256_set1_ps(dx1 * da[c][1]), 1);
                    acc[r][c] = _mm512_fmadd_ps(vsc01, _mm512_cvtepi32_ps(d01), acc[r][c]);
                }

                const __m512i qx23 = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) x[r][b0 + 2].qs)),
                    _mm256_loadu_si256((const __m256i *) x[r][b0 + 3].qs), 1);
                const __m512i ux23 = _mm512_xor_si512(qx23, off8);
                const float dx2 = GGML_FP16_TO_FP32(x[r][b0 + 2].d);
                const float dx3 = GGML_FP16_TO_FP32(x[r][b0 + 3].d);
                for (int c = 0; c < R; ++c) {
                    const __m512i ay23 = _mm512_loadu_si512((const __m512i *) (q8.y[c][i4].qs + 64));
                    const __m512i d23  = _mm512_dpbusd_epi32(seed23[c], ux23, ay23);
                    const __m512 vsc23 = _mm512_insertf32x8(
                        _mm512_castps256_ps512(_mm256_set1_ps(dx2 * da[c][2])),
                        _mm256_set1_ps(dx3 * da[c][3]), 1);
                    acc[r][c] = _mm512_fmadd_ps(vsc23, _mm512_cvtepi32_ps(d23), acc[r][c]);
                }
            }
        }
        float tail_sum[NR][R] = {};
        for (int ib = 4 * nb4; ib < nb; ++ib) {
            float   da[R];
            __m256i seed[R];
            __m256i ay[R];
            for (int c = 0; c < R; ++c) {
                const block_q8_2 * qy = (const block_q8_2 *) q8.y[c];
                da[c]   = GGML_FP16_TO_FP32(qy[ib].d);
                seed[c] = _mm256_set1_epi32(-16 * (int32_t)(int16_t) qy[ib].s);
                ay[c]   = _mm256_loadu_si256((const __m256i *) qy[ib].qs);
            }
            for (int r = 0; r < NR; ++r) {
                const __m256i ux = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) x[r][ib].qs), off8h);
                const float   dx = GGML_FP16_TO_FP32(x[r][ib].d);
                for (int c = 0; c < R; ++c) {
                    const __m256i di = _mm256_dpbusd_epi32(seed[c], ux, ay[c]);
                    const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(di), _mm256_extracti128_si256(di, 1));
                    const __m128i s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4e));
                    const int32_t tot = _mm_cvtsi128_si32(_mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0xb1)));
                    tail_sum[r][c] += dx * da[c] * (float) tot;
                }
            }
        }
        for (int r = 0; r < NR; ++r) {
            for (int c = 0; c < R; ++c) {
                info.store(ix + r, c, _mm512_reduce_add_ps(acc[r][c]) + tail_sum[r][c]);
            }
        }
    }
    for (; ix < nrc_x; ++ix) {
        const block_q8_0 * x = (const block_q8_0 *) ((const char *) vx + ix * bx);
        __m512 acc[R];
        for (int c = 0; c < R; ++c) acc[c] = _mm512_setzero_ps();
        for (int i4 = 0; i4 < nb4; ++i4) {
            const int b0 = 4 * i4;
            const __m512i qx01 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) x[b0 + 0].qs)),
                _mm256_loadu_si256((const __m256i *) x[b0 + 1].qs), 1);
            const __m512i ux01 = _mm512_xor_si512(qx01, off8);
            const float dx0 = GGML_FP16_TO_FP32(x[b0 + 0].d);
            const float dx1 = GGML_FP16_TO_FP32(x[b0 + 1].d);

            const __m512i qx23 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) x[b0 + 2].qs)),
                _mm256_loadu_si256((const __m256i *) x[b0 + 3].qs), 1);
            const __m512i ux23 = _mm512_xor_si512(qx23, off8);
            const float dx2 = GGML_FP16_TO_FP32(x[b0 + 2].d);
            const float dx3 = GGML_FP16_TO_FP32(x[b0 + 3].d);

            for (int c = 0; c < R; ++c) {
                float da[4];
                _mm_storeu_ps(da, _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) q8.y[c][i4].d)));
                const int32_t s0 = -16 * (int32_t)(int16_t) q8.y[c][i4].d[4];
                const int32_t s1 = -16 * (int32_t)(int16_t) q8.y[c][i4].d[5];
                const int32_t s2 = -16 * (int32_t)(int16_t) q8.y[c][i4].d[6];
                const int32_t s3 = -16 * (int32_t)(int16_t) q8.y[c][i4].d[7];
                const __m512i seed01 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(s0)), _mm256_set1_epi32(s1), 1);
                const __m512i seed23 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(s2)), _mm256_set1_epi32(s3), 1);
                const __m512i d01 = _mm512_dpbusd_epi32(seed01, ux01, _mm512_loadu_si512((const __m512i *) (q8.y[c][i4].qs + 0)));
                const __m512 vsc01 = _mm512_insertf32x8(
                    _mm512_castps256_ps512(_mm256_set1_ps(dx0 * da[0])),
                    _mm256_set1_ps(dx1 * da[1]), 1);
                acc[c] = _mm512_fmadd_ps(vsc01, _mm512_cvtepi32_ps(d01), acc[c]);

                const __m512i d23 = _mm512_dpbusd_epi32(seed23, ux23, _mm512_loadu_si512((const __m512i *) (q8.y[c][i4].qs + 64)));
                const __m512 vsc23 = _mm512_insertf32x8(
                    _mm512_castps256_ps512(_mm256_set1_ps(dx2 * da[2])),
                    _mm256_set1_ps(dx3 * da[3]), 1);
                acc[c] = _mm512_fmadd_ps(vsc23, _mm512_cvtepi32_ps(d23), acc[c]);
            }
        }
        float tail_sum[R] = {};
        for (int ib = 4 * nb4; ib < nb; ++ib) {
            const __m256i ux = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) x[ib].qs), off8h);
            const float   dx = GGML_FP16_TO_FP32(x[ib].d);
            for (int c = 0; c < R; ++c) {
                const block_q8_2 * qy = (const block_q8_2 *) q8.y[c];
                const float   da   = GGML_FP16_TO_FP32(qy[ib].d);
                const __m256i seed = _mm256_set1_epi32(-16 * (int32_t)(int16_t) qy[ib].s);
                const __m256i di   = _mm256_dpbusd_epi32(seed, ux, _mm256_loadu_si256((const __m256i *) qy[ib].qs));
                const __m128i s4   = _mm_add_epi32(_mm256_castsi256_si128(di), _mm256_extracti128_si256(di, 1));
                const __m128i s2   = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4e));
                const int32_t tot  = _mm_cvtsi128_si32(_mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0xb1)));
                tail_sum[c] += dx * da * (float) tot;
            }
        }
        for (int c = 0; c < R; ++c) {
            info.store(ix, c, _mm512_reduce_add_ps(acc[c]) + tail_sum[c]);
        }
    }
}

template <int R>
static IQK_Q8_ZMM_NOINLINE void mul_mat_q8_0_q8_2H_zmm_fused(
        int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    static_assert(R >= 2 && R <= 8, "mul_mat_q8_0_q8_2H_zmm_fused expects R in 2..8");
    Q8<R, block_q8_2_x4> q8(info);
    const int nb  = n / QK8_0;
    const int nb4 = nb / 4;
    const __m512i off8 = _mm512_set1_epi8((char) 0x80);

    int ix = 0;
    for (; ix + 15 < nrc_x; ix += 16) {
        const block_q8_0 * x16[16];
        for (int r = 0; r < 16; ++r) {
            x16[r] = (const block_q8_0 *) ((const char *) vx + (ix + r) * bx);
        }
        __m512 acc[R];
        for (int c = 0; c < R; ++c) acc[c] = _mm512_setzero_ps();

#define IQK_Q8_FUSED_STEP(IB_, DA_, COMP_, AY_) do {                                                    \
            __m512i u_[8];                                                                              \
            iqk_transpose_16x32_xor80_stage02(x16, (IB_), off8, u_);                                    \
            ggml_half hd_[16];                                                                          \
            for (int r_ = 0; r_ < 16; ++r_) hd_[r_] = x16[r_][(IB_)].d;                                 \
            const __m512 dw_ = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) hd_));              \
            if constexpr (R <= 6) {                                                                     \
                __m512i iacc_lo_[R], iacc_hi_[R];                                                       \
                for (int c_ = 0; c_ < R; ++c_) {                                                        \
                    iacc_lo_[c_] = _mm512_set1_epi32((COMP_)[c_]);                                      \
                    iacc_hi_[c_] = _mm512_setzero_si512();                                              \
                }                                                                                       \
                for (int p_ = 0; p_ < 4; ++p_) {                                                        \
                    const __m512i w_lo_ = _mm512_shuffle_i32x4(u_[p_], u_[p_ + 4], 0x88);               \
                    const __m512i w_hi_ = _mm512_shuffle_i32x4(u_[p_], u_[p_ + 4], 0xDD);               \
                    for (int c_ = 0; c_ < R; ++c_) {                                                    \
                        const __m512i a_lo_ = _mm512_set1_epi32(iqk_load_i32_u((AY_)[c_] + 4 * p_));    \
                        const __m512i a_hi_ = _mm512_set1_epi32(iqk_load_i32_u((AY_)[c_] + 4 * (p_+4)));\
                        iacc_lo_[c_] = _mm512_dpbusd_epi32(iacc_lo_[c_], w_lo_, a_lo_);                 \
                        iacc_hi_[c_] = _mm512_dpbusd_epi32(iacc_hi_[c_], w_hi_, a_hi_);                 \
                    }                                                                                   \
                }                                                                                       \
                for (int c_ = 0; c_ < R; ++c_) {                                                        \
                    const __m512i sumi_ = _mm512_add_epi32(iacc_lo_[c_], iacc_hi_[c_]);                 \
                    acc[c_] = _mm512_fmadd_ps(_mm512_mul_ps(dw_, _mm512_set1_ps((DA_)[c_])),            \
                                              _mm512_cvtepi32_ps(sumi_), acc[c_]);                      \
                }                                                                                       \
            } else {                                                                                    \
                __m512i iacc_[R];                                                                       \
                for (int c_ = 0; c_ < R; ++c_) {                                                        \
                    iacc_[c_] = _mm512_set1_epi32((COMP_)[c_]);                                         \
                }                                                                                       \
                for (int p_ = 0; p_ < 4; ++p_) {                                                        \
                    const __m512i w_lo_ = _mm512_shuffle_i32x4(u_[p_], u_[p_ + 4], 0x88);               \
                    const __m512i w_hi_ = _mm512_shuffle_i32x4(u_[p_], u_[p_ + 4], 0xDD);               \
                    for (int c_ = 0; c_ < R; ++c_) {                                                    \
                        const __m512i a_lo_ = _mm512_set1_epi32(iqk_load_i32_u((AY_)[c_] + 4 * p_));    \
                        const __m512i a_hi_ = _mm512_set1_epi32(iqk_load_i32_u((AY_)[c_] + 4 * (p_+4)));\
                        iacc_[c_] = _mm512_dpbusd_epi32(iacc_[c_], w_lo_, a_lo_);                       \
                        iacc_[c_] = _mm512_dpbusd_epi32(iacc_[c_], w_hi_, a_hi_);                       \
                    }                                                                                   \
                }                                                                                       \
                for (int c_ = 0; c_ < R; ++c_) {                                                        \
                    acc[c_] = _mm512_fmadd_ps(_mm512_mul_ps(dw_, _mm512_set1_ps((DA_)[c_])),            \
                                              _mm512_cvtepi32_ps(iacc_[c_]), acc[c_]);                  \
                }                                                                                       \
            }                                                                                           \
        } while (0)

        for (int i4 = 0; i4 < nb4; ++i4) {
            float   da_4[R][4];
            int32_t comp_4[R][4];
            for (int c = 0; c < R; ++c) {
                _mm_storeu_ps(da_4[c], _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) q8.y[c][i4].d)));
                for (int k = 0; k < 4; ++k) {
                    comp_4[c][k] = -128 * (int32_t)(int16_t) q8.y[c][i4].d[k + 4];
                }
            }
            for (int k = 0; k < 4; ++k) {
                float          da_k[R];
                int32_t        comp_k[R];
                const int8_t * ay_k[R];
                for (int c = 0; c < R; ++c) {
                    da_k[c]   = da_4[c][k];
                    comp_k[c] = comp_4[c][k];
                    ay_k[c]   = q8.y[c][i4].qs + 32 * k;
                }
                IQK_Q8_FUSED_STEP(4 * i4 + k, da_k, comp_k, ay_k);
            }
        }
        for (int ib = 4 * nb4; ib < nb; ++ib) {
            float          da_k[R];
            int32_t        comp_k[R];
            const int8_t * ay_k[R];
            for (int c = 0; c < R; ++c) {
                const block_q8_2 * qy = (const block_q8_2 *) q8.y[c];
                da_k[c]   = GGML_FP16_TO_FP32(qy[ib].d);
                comp_k[c] = -128 * (int32_t)(int16_t) qy[ib].s;
                ay_k[c]   = qy[ib].qs;
            }
            IQK_Q8_FUSED_STEP(ib, da_k, comp_k, ay_k);
        }
#undef IQK_Q8_FUSED_STEP
        for (int c = 0; c < R; ++c) {
            info.store(ix, c, acc[c]);
        }
    }
    if (ix < nrc_x) {
        DataInfo sub = info;
        sub.s = info.s + ix;
        mul_mat_q8_0_q8_2H_zmm_kpaired<(R <= 4 ? 4 : 2), R>(n, (const char *) vx + ix * bx, bx, sub, nrc_x - ix);
    }
}

template <int R, bool FP16 = true>
static IQK_Q8_ZMM_NOINLINE void mul_mat_q8_0_r16u_q8_2H(
        int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    static_assert(R >= 1 && R <= 6, "mul_mat_q8_0_r16u_q8_2H expects R in 1..6");
    GGML_ASSERT(nrc_x % 16 == 0);
    Q8<R, block_q8_2_x4> q8(info);
    const int nb  = n / QK8_0;
    const int nb4 = nb / 4;

#define IQK_Q8_R16U_STEP32(IB_, DA_, COMP_, AY_) do {                                                   \
        __m512i iacc0_[R], iacc1_[R];                                                                   \
        for (int c_ = 0; c_ < R; ++c_) {                                                                \
            const __m512i sd_ = _mm512_set1_epi32((COMP_)[c_]);                                         \
            iacc0_[c_] = sd_;                                                                           \
            iacc1_[c_] = sd_;                                                                           \
        }                                                                                               \
        const uint8_t * qs0_ = p0[(IB_)].qs;                                                            \
        const uint8_t * qs1_ = p1[(IB_)].qs;                                                            \
        for (int g_ = 0; g_ < 8; ++g_) {                                                                \
            const __m512i w0_ = _mm512_loadu_si512((const __m512i *) (qs0_ + 64 * g_));                 \
            const __m512i w1_ = _mm512_loadu_si512((const __m512i *) (qs1_ + 64 * g_));                 \
            for (int c_ = 0; c_ < R; ++c_) {                                                            \
                const __m512i ac_ = _mm512_set1_epi32(iqk_load_i32_u((AY_)[c_] + 4 * g_));              \
                iacc0_[c_] = _mm512_dpbusd_epi32(iacc0_[c_], w0_, ac_);                                 \
                iacc1_[c_] = _mm512_dpbusd_epi32(iacc1_[c_], w1_, ac_);                                 \
            }                                                                                           \
        }                                                                                               \
        const __m512 dw0_ = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) p0[(IB_)].d));         \
        for (int c_ = 0; c_ < R; ++c_) {                                                                \
            acc0[c_] = _mm512_fmadd_ps(_mm512_mul_ps(dw0_, _mm512_set1_ps((DA_)[c_])),                  \
                                       _mm512_cvtepi32_ps(iacc0_[c_]), acc0[c_]);                       \
        }                                                                                               \
        const __m512 dw1_ = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) p1[(IB_)].d));         \
        for (int c_ = 0; c_ < R; ++c_) {                                                                \
            acc1[c_] = _mm512_fmadd_ps(_mm512_mul_ps(dw1_, _mm512_set1_ps((DA_)[c_])),                  \
                                       _mm512_cvtepi32_ps(iacc1_[c_]), acc1[c_]);                       \
        }                                                                                               \
    } while (0)

#define IQK_Q8_R16U_STEP16(IB_, DA_, COMP_, AY_) do {                                                   \
        __m512i iacc0_[R];                                                                              \
        for (int c_ = 0; c_ < R; ++c_) iacc0_[c_] = _mm512_set1_epi32((COMP_)[c_]);                     \
        const uint8_t * qs0_ = p0[(IB_)].qs;                                                            \
        for (int g_ = 0; g_ < 8; ++g_) {                                                                \
            const __m512i w0_ = _mm512_loadu_si512((const __m512i *) (qs0_ + 64 * g_));                 \
            for (int c_ = 0; c_ < R; ++c_) {                                                            \
                const __m512i ac_ = _mm512_set1_epi32(iqk_load_i32_u((AY_)[c_] + 4 * g_));              \
                iacc0_[c_] = _mm512_dpbusd_epi32(iacc0_[c_], w0_, ac_);                                 \
            }                                                                                           \
        }                                                                                               \
        const __m512 dw0_ = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) p0[(IB_)].d));         \
        for (int c_ = 0; c_ < R; ++c_) {                                                                \
            acc0[c_] = _mm512_fmadd_ps(_mm512_mul_ps(dw0_, _mm512_set1_ps((DA_)[c_])),                  \
                                       _mm512_cvtepi32_ps(iacc0_[c_]), acc0[c_]);                       \
        }                                                                                               \
    } while (0)

    int ix = 0;
    for (; ix + 31 < nrc_x; ix += 32) {
        const block_q8_0_r16u * p0 = (const block_q8_0_r16u *) ((const char *) vx + (ix +  0) * bx);
        const block_q8_0_r16u * p1 = (const block_q8_0_r16u *) ((const char *) vx + (ix + 16) * bx);
        __m512 acc0[R], acc1[R];
        for (int c = 0; c < R; ++c) {
            acc0[c] = _mm512_setzero_ps();
            acc1[c] = _mm512_setzero_ps();
        }
        for (int i4 = 0; i4 < nb4; ++i4) {
            float   da_4[R][4];
            int32_t comp_4[R][4];
            for (int c = 0; c < R; ++c) {
                const __m128i d = _mm_loadl_epi64((const __m128i *) q8.y[c][i4].d);
                if constexpr (FP16) {
                    _mm_storeu_ps(da_4[c], _mm_cvtph_ps(d));
                } else {
                    _mm_storeu_ps(da_4[c], _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(d), 16)));
                }
                for (int k = 0; k < 4; ++k) {
                    comp_4[c][k] = -128 * (int32_t)(int16_t) q8.y[c][i4].d[k + 4];
                }
            }
            for (int k = 0; k < 4; ++k) {
                float          da_k[R];
                int32_t        comp_k[R];
                const int8_t * ay_k[R];
                for (int c = 0; c < R; ++c) {
                    da_k[c]   = da_4[c][k];
                    comp_k[c] = comp_4[c][k];
                    ay_k[c]   = q8.y[c][i4].qs + 32 * k;
                }
                IQK_Q8_R16U_STEP32(4 * i4 + k, da_k, comp_k, ay_k);
            }
        }
        for (int ib = 4 * nb4; ib < nb; ++ib) {
            float          da_k[R];
            int32_t        comp_k[R];
            const int8_t * ay_k[R];
            for (int c = 0; c < R; ++c) {
                const block_q8_2 * qy = (const block_q8_2 *) q8.y[c];
                da_k[c]   = FP16 ? GGML_FP16_TO_FP32(qy[ib].d) : GGML_BF16_TO_FP32(ggml_bf16_t{qy[ib].d});
                comp_k[c] = -128 * (int32_t)(int16_t) qy[ib].s;
                ay_k[c]   = qy[ib].qs;
            }
            IQK_Q8_R16U_STEP32(ib, da_k, comp_k, ay_k);
        }
        for (int c = 0; c < R; ++c) {
            info.store(ix +  0, c, acc0[c]);
            info.store(ix + 16, c, acc1[c]);
        }
    }
    if (ix + 15 < nrc_x) {
        const block_q8_0_r16u * p0 = (const block_q8_0_r16u *) ((const char *) vx + ix * bx);
        __m512 acc0[R];
        for (int c = 0; c < R; ++c) acc0[c] = _mm512_setzero_ps();
        for (int i4 = 0; i4 < nb4; ++i4) {
            float   da_4[R][4];
            int32_t comp_4[R][4];
            for (int c = 0; c < R; ++c) {
                const __m128i d = _mm_loadl_epi64((const __m128i *) q8.y[c][i4].d);
                if constexpr (FP16) {
                    _mm_storeu_ps(da_4[c], _mm_cvtph_ps(d));
                } else {
                    _mm_storeu_ps(da_4[c], _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(d), 16)));
                }
                for (int k = 0; k < 4; ++k) {
                    comp_4[c][k] = -128 * (int32_t)(int16_t) q8.y[c][i4].d[k + 4];
                }
            }
            for (int k = 0; k < 4; ++k) {
                float          da_k[R];
                int32_t        comp_k[R];
                const int8_t * ay_k[R];
                for (int c = 0; c < R; ++c) {
                    da_k[c]   = da_4[c][k];
                    comp_k[c] = comp_4[c][k];
                    ay_k[c]   = q8.y[c][i4].qs + 32 * k;
                }
                IQK_Q8_R16U_STEP16(4 * i4 + k, da_k, comp_k, ay_k);
            }
        }
        for (int ib = 4 * nb4; ib < nb; ++ib) {
            float          da_k[R];
            int32_t        comp_k[R];
            const int8_t * ay_k[R];
            for (int c = 0; c < R; ++c) {
                const block_q8_2 * qy = (const block_q8_2 *) q8.y[c];
                da_k[c]   = FP16 ? GGML_FP16_TO_FP32(qy[ib].d) : GGML_BF16_TO_FP32(ggml_bf16_t{qy[ib].d});
                comp_k[c] = -128 * (int32_t)(int16_t) qy[ib].s;
                ay_k[c]   = qy[ib].qs;
            }
            IQK_Q8_R16U_STEP16(ib, da_k, comp_k, ay_k);
        }
        for (int c = 0; c < R; ++c) {
            info.store(ix, c, acc0[c]);
        }
    }
#undef IQK_Q8_R16U_STEP32
#undef IQK_Q8_R16U_STEP16
}

// -------------------------------------------------------------------------------------------------
// DS41F-C26 #35e: Zen 5 AVX-512BW + AVX-512VNNI 512-bit ZMM MXFP4 kernels (ny=1 4-row + ny=2..8
// multi-token weight reuse). Uses Sign-Bit Mask algebra: each MXFP4 nibble decomposes into
//   bit 3 (0x08) = sign mask (vptestmb -> k_neg)
//   bits 0..2    = magnitude LUT {0, 1, 2, 3, 4, 6, 8, 12} (vpshufb -> mag)
// Negating Q8_2_X4_H activations (strictly in [-127, 127] from quantize_row_q8_0, so -(-127)=+127
// never overflows int8; subnormal d==0 blocks zero out cleanly) via vpblendmb / vpsubb{k_neg} feeds
// directly into zero-seeded vpdpbusd: ZERO +12 offset, ZERO MinusType1 FP32 overhead, ZERO isum
// seed computation/registers, and bit-identical per-(row, token) accumulation order across ny=1..8.
// -------------------------------------------------------------------------------------------------
static constexpr std::array<float, 256> iqk_make_e8m0_half_lut() {
    std::array<float, 256> lut{};
    float v = 0x1p-128f; // bits 0x00200000: 2^-128 == GGML_E8M0_TO_FP32_HALF(0)
    for (int i = 0; i < 256; ++i) {
        lut[i] = v;
        if (i < 255) {
            v *= 2.0f;
        }
    }
    return lut;
}
static constexpr std::array<float, 256> k_e8m0_half_lut = iqk_make_e8m0_half_lut();
static_assert(k_e8m0_half_lut[0]   == 0x1p-128f, "e8m0 half lut[0] mismatch");
static_assert(k_e8m0_half_lut[1]   == 0x1p-127f, "e8m0 half lut[1] mismatch");
static_assert(k_e8m0_half_lut[2]   == 0x1p-126f, "e8m0 half lut[2] mismatch");
static_assert(k_e8m0_half_lut[128] == 1.0f,      "e8m0 half lut[128] mismatch");
static_assert(k_e8m0_half_lut[255] == 0x1p+127f, "e8m0 half lut[255] mismatch");

static inline __m512i load_mxfp4_mag_values_512() {
    static const uint8_t kvalues_mxfp4_mag[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, 1, 2, 3, 4, 6, 8, 12,
    };
    return _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) kvalues_mxfp4_mag));
}

static inline void iqk_mxfp4_unpack2_sign(
        const block_mxfp4 * blk, const __m512i z_m0f, const __m512i z_mag_lut,
        const __m512i z_sign8, __m512i & mag, __mmask64 & neg) {
    const __m256i q0  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) blk[0].qs));
    const __m256i q1  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) blk[1].qs));
    const __m512i q01 = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
    const __m512i sh  = _mm512_mask_srli_epi16(q01, (__mmask32) 0xFF00FF00u, q01, 4);
    neg = _mm512_test_epi8_mask(sh, z_sign8);
    mag = _mm512_shuffle_epi8(z_mag_lut, _mm512_and_si512(sh, z_m0f));
}

static inline void iqk_mxfp4_unpack1_sign(
        const block_mxfp4 * blk, const __m256i m0f_256, const __m256i mag_lut_256,
        const __m256i sign8_256, __m256i & mag, __mmask32 & neg) {
    const __m256i q  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) blk->qs));
    const __m256i sh = _mm256_mask_srli_epi16(q, (__mmask16) 0xFF00u, q, 4);
    neg = _mm256_test_epi8_mask(sh, sign8_256);
    mag = _mm256_shuffle_epi8(mag_lut_256, _mm256_and_si256(sh, m0f_256));
}

static inline __m512 iqk_mxfp4_wscale2(uint8_t e0, uint8_t e1) {
    return _mm512_mask_broadcastss_ps(
        _mm512_broadcastss_ps(_mm_load_ss(&k_e8m0_half_lut[e0])),
        (__mmask16) 0xFF00u,
        _mm_load_ss(&k_e8m0_half_lut[e1]));
}

static inline __m512 iqk_mxfp4_vda01(__m128 da128) {
    return _mm512_mask_broadcastss_ps(
        _mm512_broadcastss_ps(da128),
        (__mmask16) 0xFF00u,
        _mm_permute_ps(da128, 0x55));
}

static inline __m512 iqk_mxfp4_vda23(__m128 da128) {
    return _mm512_mask_broadcastss_ps(
        _mm512_broadcastss_ps(_mm_permute_ps(da128, 0xAA)),
        (__mmask16) 0xFF00u,
        _mm_permute_ps(da128, 0xFF));
}

static inline __m512 iqk_mxfp4_vda_pair(const float * da_pair) {
    return _mm512_mask_broadcastss_ps(
        _mm512_broadcastss_ps(_mm_load_ss(da_pair + 0)),
        (__mmask16) 0xFF00u,
        _mm_load_ss(da_pair + 1));
}

// Wave8 Zen 5 DDR5-5600 stream-count law (matches Q6_K 62cdd4b57 & Q8_0 8115645c1):
//   1 = 1-row ny1 (1 stream/thr on down, 2 streams/thr on fused up+gate; default ON)
//   2 = 2-row ny1 (2 streams/thr on down, 4 streams/thr on fused up+gate)
//   4 = legacy 4-row ny1 (4 streams/thr on down, 8 streams/thr on fused up+gate; kill-switch)
static inline int iqk_mxfp4_ny1_rows() {
    static const int r = []() {
        const char * s = getenv("GGML_IQK_MXFP4_NY1_ROWS");
        int v = (s && *s) ? atoi(s) : 1;
        if (v != 1 && v != 2 && v != 4) v = 1;
        fprintf(stderr, "[iqk] INFO: GGML_IQK_MXFP4_NY1_ROWS=%d (Wave8: MXFP4 ny=1 row blocking)\n", v);
        return v;
    }();
    return r;
}

static IQK_Q8_ZMM_NOINLINE void mul_mat_mxfp4_q8_2H_zmm_ny1(
        int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    static_assert(QK_MXFP4 == QK8_0, "QK_MXFP4 must match QK8_0");
    if (nrc_x <= 0) return;
    const int nb  = n / QK_MXFP4;
    const int nb4 = nb / 4;
    const block_q8_2_x4 * y4 = (const block_q8_2_x4 *) info.src1_row(0);
    const block_q8_2    * qy = (const block_q8_2    *) y4;
    const __m512i z_m0f       = _mm512_set1_epi8(0x0f);
    const __m512i z_mag_lut   = load_mxfp4_mag_values_512();
    const __m512i z_sign8     = _mm512_set1_epi8(0x08);
    const __m512i z_zero      = _mm512_setzero_si512();
    const __m256i m0f_256     = _mm512_castsi512_si256(z_m0f);
    const __m256i mag_lut_256 = _mm512_castsi512_si256(z_mag_lut);
    const __m256i sign8_256   = _mm512_castsi512_si256(z_sign8);
    const __m256i zero_256    = _mm256_setzero_si256();

    const int r_mode = iqk_mxfp4_ny1_rows();
    int ix = 0;
    if (r_mode == 4) {
        for (; ix + 3 < nrc_x; ix += 4) {
            const block_mxfp4 * x[4];
            for (int r = 0; r < 4; ++r) {
                x[r] = (const block_mxfp4 *) ((const char *) vx + (size_t)(ix + r) * bx);
            }
            __m512 acc[4] = {
                _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()
            };
            for (int i4 = 0; i4 < nb4; ++i4) {
                const __m128  da128    = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) y4[i4].d));
                const __m512  vda01    = iqk_mxfp4_vda01(da128);
                const __m512  vda23    = iqk_mxfp4_vda23(da128);
                const __m512i ay01     = _mm512_loadu_si512((const __m512i *) (y4[i4].qs +  0));
                const __m512i ay23     = _mm512_loadu_si512((const __m512i *) (y4[i4].qs + 64));
                const __m512i ay01_neg = _mm512_sub_epi8(z_zero, ay01);
                const __m512i ay23_neg = _mm512_sub_epi8(z_zero, ay23);
                const int b0 = 4 * i4;
                if (b0 + 12 < nb) {
                    for (int r = 0; r < 4; ++r) {
                        _mm_prefetch((const char *) (x[r] + b0 + 12), _MM_HINT_T0);
                    }
                }
                for (int r = 0; r < 4; ++r) {
                    __m512i   mag01;
                    __mmask64 neg01;
                    iqk_mxfp4_unpack2_sign(x[r] + b0 + 0, z_m0f, z_mag_lut, z_sign8, mag01, neg01);
                    const __m512i ay01_s = _mm512_mask_blend_epi8(neg01, ay01, ay01_neg);
                    const __m512i d01    = _mm512_dpbusd_epi32(z_zero, mag01, ay01_s);
                    const __m512  vw01   = iqk_mxfp4_wscale2(x[r][b0 + 0].e, x[r][b0 + 1].e);
                    acc[r] = _mm512_fmadd_ps(_mm512_mul_ps(vw01, vda01), _mm512_cvtepi32_ps(d01), acc[r]);

                    __m512i   mag23;
                    __mmask64 neg23;
                    iqk_mxfp4_unpack2_sign(x[r] + b0 + 2, z_m0f, z_mag_lut, z_sign8, mag23, neg23);
                    const __m512i ay23_s = _mm512_mask_blend_epi8(neg23, ay23, ay23_neg);
                    const __m512i d23    = _mm512_dpbusd_epi32(z_zero, mag23, ay23_s);
                    const __m512  vw23   = iqk_mxfp4_wscale2(x[r][b0 + 2].e, x[r][b0 + 3].e);
                    acc[r] = _mm512_fmadd_ps(_mm512_mul_ps(vw23, vda23), _mm512_cvtepi32_ps(d23), acc[r]);
                }
            }
            float tail_sum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (int ib = 4 * nb4; ib < nb; ++ib) {
                const float   da = GGML_FP16_TO_FP32(qy[ib].d);
                const __m256i ay = _mm256_loadu_si256((const __m256i *) qy[ib].qs);
                for (int r = 0; r < 4; ++r) {
                    __m256i   mag;
                    __mmask32 neg;
                    iqk_mxfp4_unpack1_sign(x[r] + ib, m0f_256, mag_lut_256, sign8_256, mag, neg);
                    const __m256i ay_s = _mm256_mask_sub_epi8(ay, neg, zero_256, ay);
                    const __m256i di   = _mm256_dpbusd_epi32(zero_256, mag, ay_s);
                    tail_sum[r] += k_e8m0_half_lut[x[r][ib].e] * da * (float) hsum_i32_8(di);
                }
            }
            for (int r = 0; r < 4; ++r) {
                info.store(ix + r, 0, _mm512_reduce_add_ps(acc[r]) + tail_sum[r]);
            }
        }
    } else if (r_mode == 2) {
        for (; ix + 1 < nrc_x; ix += 2) {
            const block_mxfp4 * x0 = (const block_mxfp4 *) ((const char *) vx + (size_t)(ix + 0) * bx);
            const block_mxfp4 * x1 = (const block_mxfp4 *) ((const char *) vx + (size_t)(ix + 1) * bx);
            __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
            for (int i4 = 0; i4 < nb4; ++i4) {
                const __m128  da128    = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) y4[i4].d));
                const __m512  vda01    = iqk_mxfp4_vda01(da128);
                const __m512  vda23    = iqk_mxfp4_vda23(da128);
                const __m512i ay01     = _mm512_loadu_si512((const __m512i *) (y4[i4].qs +  0));
                const __m512i ay23     = _mm512_loadu_si512((const __m512i *) (y4[i4].qs + 64));
                const __m512i ay01_neg = _mm512_sub_epi8(z_zero, ay01);
                const __m512i ay23_neg = _mm512_sub_epi8(z_zero, ay23);
                const int b0 = 4 * i4;
                __m512i mag; __mmask64 neg;
                iqk_mxfp4_unpack2_sign(x0 + b0 + 0, z_m0f, z_mag_lut, z_sign8, mag, neg);
                acc0 = _mm512_fmadd_ps(_mm512_mul_ps(iqk_mxfp4_wscale2(x0[b0+0].e, x0[b0+1].e), vda01),
                        _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z_zero, mag, _mm512_mask_blend_epi8(neg, ay01, ay01_neg))), acc0);
                iqk_mxfp4_unpack2_sign(x0 + b0 + 2, z_m0f, z_mag_lut, z_sign8, mag, neg);
                acc0 = _mm512_fmadd_ps(_mm512_mul_ps(iqk_mxfp4_wscale2(x0[b0+2].e, x0[b0+3].e), vda23),
                        _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z_zero, mag, _mm512_mask_blend_epi8(neg, ay23, ay23_neg))), acc0);
                iqk_mxfp4_unpack2_sign(x1 + b0 + 0, z_m0f, z_mag_lut, z_sign8, mag, neg);
                acc1 = _mm512_fmadd_ps(_mm512_mul_ps(iqk_mxfp4_wscale2(x1[b0+0].e, x1[b0+1].e), vda01),
                        _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z_zero, mag, _mm512_mask_blend_epi8(neg, ay01, ay01_neg))), acc1);
                iqk_mxfp4_unpack2_sign(x1 + b0 + 2, z_m0f, z_mag_lut, z_sign8, mag, neg);
                acc1 = _mm512_fmadd_ps(_mm512_mul_ps(iqk_mxfp4_wscale2(x1[b0+2].e, x1[b0+3].e), vda23),
                        _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z_zero, mag, _mm512_mask_blend_epi8(neg, ay23, ay23_neg))), acc1);
            }
            float t0 = 0.0f, t1 = 0.0f;
            for (int ib = 4 * nb4; ib < nb; ++ib) {
                const float   da = GGML_FP16_TO_FP32(qy[ib].d);
                const __m256i ay = _mm256_loadu_si256((const __m256i *) qy[ib].qs);
                __m256i mag; __mmask32 neg;
                iqk_mxfp4_unpack1_sign(x0 + ib, m0f_256, mag_lut_256, sign8_256, mag, neg);
                t0 += k_e8m0_half_lut[x0[ib].e] * da * (float) hsum_i32_8(_mm256_dpbusd_epi32(zero_256, mag, _mm256_mask_sub_epi8(ay, neg, zero_256, ay)));
                iqk_mxfp4_unpack1_sign(x1 + ib, m0f_256, mag_lut_256, sign8_256, mag, neg);
                t1 += k_e8m0_half_lut[x1[ib].e] * da * (float) hsum_i32_8(_mm256_dpbusd_epi32(zero_256, mag, _mm256_mask_sub_epi8(ay, neg, zero_256, ay)));
            }
            info.store(ix + 0, 0, _mm512_reduce_add_ps(acc0) + t0);
            info.store(ix + 1, 0, _mm512_reduce_add_ps(acc1) + t1);
        }
    }
    if (ix < nrc_x) {
        // Wave15A+16: pre-unpack y scales da[nb] once per slab call (640B L1d) + direct mask_sub_epi8
        // (avoids 16KB ay_neg_pre L1d pressure) + scalar w*da before 1-op broadcast + bounded +16 T0 prefetch.
        constexpr int MAX_PRE_NB = 512; // covers up to n=16384 (DS41 n=5120 -> nb=160, 640 B)
        const bool use_pre = (nb4 > 0 && nb <= MAX_PRE_NB && (nrc_x - ix) >= 32);
        alignas(64) float da_pre[MAX_PRE_NB];
        if (use_pre) {
            for (int i4 = 0; i4 < nb4; ++i4) {
                const __m128 da128 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) y4[i4].d));
                _mm_store_ps(da_pre + 4 * i4, da128);
            }
        }
        for (; ix < nrc_x; ++ix) {
            const block_mxfp4 * x = (const block_mxfp4 *) ((const char *) vx + (size_t) ix * bx);
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            if (use_pre) {
                for (int i4 = 0; i4 < nb4; ++i4) {
                    const int b0 = 4 * i4;
                    if (b0 + 16 < nb) {
                        _mm_prefetch((const char *) (x + b0 + 16), _MM_HINT_T0);
                    }
                    const __m512i ay01 = _mm512_loadu_si512((const __m512i *) (y4[i4].qs +  0));
                    const __m512i ay23 = _mm512_loadu_si512((const __m512i *) (y4[i4].qs + 64));

                    __m512i   mag01, mag23;
                    __mmask64 neg01, neg23;
                    iqk_mxfp4_unpack2_sign(x + b0 + 0, z_m0f, z_mag_lut, z_sign8, mag01, neg01);
                    const __m512i d01 = _mm512_dpbusd_epi32(z_zero, mag01, _mm512_mask_sub_epi8(ay01, neg01, z_zero, ay01));
                    const float s0 = k_e8m0_half_lut[x[b0 + 0].e] * da_pre[b0 + 0];
                    const float s1 = k_e8m0_half_lut[x[b0 + 1].e] * da_pre[b0 + 1];
                    const __m512 vwd01 = _mm512_mask_broadcastss_ps(_mm512_set1_ps(s0), (__mmask16) 0xFF00u, _mm_set_ss(s1));
                    acc0 = _mm512_fmadd_ps(vwd01, _mm512_cvtepi32_ps(d01), acc0);

                    iqk_mxfp4_unpack2_sign(x + b0 + 2, z_m0f, z_mag_lut, z_sign8, mag23, neg23);
                    const __m512i d23 = _mm512_dpbusd_epi32(z_zero, mag23, _mm512_mask_sub_epi8(ay23, neg23, z_zero, ay23));
                    const float s2 = k_e8m0_half_lut[x[b0 + 2].e] * da_pre[b0 + 2];
                    const float s3 = k_e8m0_half_lut[x[b0 + 3].e] * da_pre[b0 + 3];
                    const __m512 vwd23 = _mm512_mask_broadcastss_ps(_mm512_set1_ps(s2), (__mmask16) 0xFF00u, _mm_set_ss(s3));
                    acc1 = _mm512_fmadd_ps(vwd23, _mm512_cvtepi32_ps(d23), acc1);
                }
            } else {
                for (int i4 = 0; i4 < nb4; ++i4) {
                    const __m128  da128 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) y4[i4].d));
                    const __m512  vda01 = iqk_mxfp4_vda01(da128);
                    const __m512  vda23 = iqk_mxfp4_vda23(da128);
                    const __m512i ay01  = _mm512_loadu_si512((const __m512i *) (y4[i4].qs +  0));
                    const __m512i ay23  = _mm512_loadu_si512((const __m512i *) (y4[i4].qs + 64));
                    const int b0 = 4 * i4;
                    if (b0 + 16 < nb) {
                        _mm_prefetch((const char *) (x + b0 + 16), _MM_HINT_T0);
                    }

                    __m512i   mag01;
                    __mmask64 neg01;
                    iqk_mxfp4_unpack2_sign(x + b0 + 0, z_m0f, z_mag_lut, z_sign8, mag01, neg01);
                    const __m512i ay01_s = _mm512_mask_sub_epi8(ay01, neg01, z_zero, ay01);
                    const __m512i d01    = _mm512_dpbusd_epi32(z_zero, mag01, ay01_s);
                    const __m512  vw01   = iqk_mxfp4_wscale2(x[b0 + 0].e, x[b0 + 1].e);
                    acc0 = _mm512_fmadd_ps(_mm512_mul_ps(vw01, vda01), _mm512_cvtepi32_ps(d01), acc0);

                    __m512i   mag23;
                    __mmask64 neg23;
                    iqk_mxfp4_unpack2_sign(x + b0 + 2, z_m0f, z_mag_lut, z_sign8, mag23, neg23);
                    const __m512i ay23_s = _mm512_mask_sub_epi8(ay23, neg23, z_zero, ay23);
                    const __m512i d23    = _mm512_dpbusd_epi32(z_zero, mag23, ay23_s);
                    const __m512  vw23   = iqk_mxfp4_wscale2(x[b0 + 2].e, x[b0 + 3].e);
                    acc1 = _mm512_fmadd_ps(_mm512_mul_ps(vw23, vda23), _mm512_cvtepi32_ps(d23), acc1);
                }
            }
            float tail_sum = 0.0f;
            for (int ib = 4 * nb4; ib < nb; ++ib) {
                const float   da = GGML_FP16_TO_FP32(qy[ib].d);
                const __m256i ay = _mm256_loadu_si256((const __m256i *) qy[ib].qs);
                __m256i   mag;
                __mmask32 neg;
                iqk_mxfp4_unpack1_sign(x + ib, m0f_256, mag_lut_256, sign8_256, mag, neg);
                const __m256i ay_s = _mm256_mask_sub_epi8(ay, neg, zero_256, ay);
                const __m256i di   = _mm256_dpbusd_epi32(zero_256, mag, ay_s);
                tail_sum += k_e8m0_half_lut[x[ib].e] * da * (float) hsum_i32_8(di);
            }
            info.store(ix, 0, _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1)) + tail_sum);
        }
    }
}

// GGML_CPU_IQK_MXFP4_Z1Z2 (opt-in, default 0): Zen 5 0-ULP MXFP4 Z1 (hoisted ny1 up+gate) + Z2 (vpermb LUT,
// scalar w*da, reduce-before-tail) paths. Re-read each kernel entry (cheap) so one binary can A/B 0 vs 1.
static inline bool iqk_mxfp4_z1z2_enabled() {
    const char * s = getenv("GGML_CPU_IQK_MXFP4_Z1Z2");
    return s != nullptr && s[0] != '\0' && atoi(s) != 0;
}

// 1B / Z2-opt: vpermb LUT indexed by the low 6 bits (period 8 -> bit3 sign + bits 4,5 junk ignored).
alignas(64) static const uint8_t kvalues_mxfp4_mag64[64] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12,
    0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12,
};
// vpermb variants (no vpandd, no z_m0f).
static inline __attribute__((always_inline)) void unpack2_sign_vpermb(const block_mxfp4 * __restrict blk, const __m512i lut64,
                                     const __m512i z_sign8, __m512i & mag, __mmask64 & neg) {
    const __m256i q0  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) blk[0].qs));
    const __m256i q1  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) blk[1].qs));
    const __m512i q01 = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
    const __m512i sh  = _mm512_mask_srli_epi16(q01, (__mmask32) 0xFF00FF00u, q01, 4);
    neg = _mm512_test_epi8_mask(sh, z_sign8);
    mag = _mm512_permutexvar_epi8(sh, lut64);
}
static inline __attribute__((always_inline)) void unpack1_sign_vpermb(const block_mxfp4 * __restrict blk, const __m256i lut32,
                                     const __m256i sign8_256, __m256i & mag, __mmask32 & neg) {
    const __m256i q  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) blk->qs));
    const __m256i sh = _mm256_mask_srli_epi16(q, (__mmask16) 0xFF00u, q, 4);
    neg = _mm256_test_epi8_mask(sh, sign8_256);
    mag = _mm256_permutexvar_epi8(sh, lut32);
}
// ---- Z1 hoisted helper (1A shape), templated on unpack flavour (VPERMB: 0 = vpandd+vpshufb, 1 = vpermb) ----
// All constants passed by value, all pointers __restrict__, always_inline -> no closure object, no reloads.
template <int VPERMB>
static inline __attribute__((always_inline)) float z1_dot_row_hoisted(
        const block_mxfp4 * __restrict x, const block_q8_2_x4 * __restrict y4, const block_q8_2 * __restrict qy,
        const float * __restrict da_pre, const int nb, const int nb4, const bool use_pre,
        const __m512i z_m0f, const __m512i z_lut, const __m512i z_sign8, const __m512i z_zero) {
    const __m256i lut_256   = _mm512_castsi512_si256(z_lut);
    const __m256i m0f_256   = _mm512_castsi512_si256(z_m0f);
    const __m256i sign8_256 = _mm512_castsi512_si256(z_sign8);
    const __m256i zero_256  = _mm256_setzero_si256();
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    if (use_pre) {
        for (int i4 = 0; i4 < nb4; ++i4) {
            const int b0 = 4 * i4;
            if (b0 + 16 < nb) {
                _mm_prefetch((const char *) (x + b0 + 16), _MM_HINT_T0);
            }
            // 1B scale overlap: all 4 scalar scales issued before either vpdpbusd.
            const float s0 = k_e8m0_half_lut[x[b0 + 0].e] * da_pre[b0 + 0];
            const float s1 = k_e8m0_half_lut[x[b0 + 1].e] * da_pre[b0 + 1];
            const float s2 = k_e8m0_half_lut[x[b0 + 2].e] * da_pre[b0 + 2];
            const float s3 = k_e8m0_half_lut[x[b0 + 3].e] * da_pre[b0 + 3];
            const __m512i ay01 = _mm512_loadu_si512((const __m512i *) (y4[i4].qs +  0));
            const __m512i ay23 = _mm512_loadu_si512((const __m512i *) (y4[i4].qs + 64));
            __m512i   mag01, mag23;
            __mmask64 neg01, neg23;
            if constexpr (VPERMB) {
                unpack2_sign_vpermb(x + b0 + 0, z_lut, z_sign8, mag01, neg01);
                unpack2_sign_vpermb(x + b0 + 2, z_lut, z_sign8, mag23, neg23);
            } else {
                iqk_mxfp4_unpack2_sign(x + b0 + 0, z_m0f, z_lut, z_sign8, mag01, neg01);
                iqk_mxfp4_unpack2_sign(x + b0 + 2, z_m0f, z_lut, z_sign8, mag23, neg23);
            }
            const __m512i d01 = _mm512_dpbusd_epi32(z_zero, mag01, _mm512_mask_sub_epi8(ay01, neg01, z_zero, ay01));
            const __m512i d23 = _mm512_dpbusd_epi32(z_zero, mag23, _mm512_mask_sub_epi8(ay23, neg23, z_zero, ay23));
            const __m512 vwd01 = _mm512_mask_broadcastss_ps(_mm512_set1_ps(s0), (__mmask16) 0xFF00u, _mm_set_ss(s1));
            const __m512 vwd23 = _mm512_mask_broadcastss_ps(_mm512_set1_ps(s2), (__mmask16) 0xFF00u, _mm_set_ss(s3));
            acc0 = _mm512_fmadd_ps(vwd01, _mm512_cvtepi32_ps(d01), acc0);
            acc1 = _mm512_fmadd_ps(vwd23, _mm512_cvtepi32_ps(d23), acc1);
        }
    } else {
        for (int i4 = 0; i4 < nb4; ++i4) {
            const int b0 = 4 * i4;
            if (b0 + 16 < nb) {
                _mm_prefetch((const char *) (x + b0 + 16), _MM_HINT_T0);
            }
            const __m128  da128    = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) y4[i4].d));
            const __m512  vda01    = iqk_mxfp4_vda01(da128);
            const __m512  vda23    = iqk_mxfp4_vda23(da128);
            const __m512i ay01     = _mm512_loadu_si512((const __m512i *) (y4[i4].qs +  0));
            const __m512i ay23     = _mm512_loadu_si512((const __m512i *) (y4[i4].qs + 64));
            const __m512i ay01_neg = _mm512_sub_epi8(z_zero, ay01);
            const __m512i ay23_neg = _mm512_sub_epi8(z_zero, ay23);
            __m512i   mag01, mag23;
            __mmask64 neg01, neg23;
            if constexpr (VPERMB) {
                unpack2_sign_vpermb(x + b0 + 0, z_lut, z_sign8, mag01, neg01);
                unpack2_sign_vpermb(x + b0 + 2, z_lut, z_sign8, mag23, neg23);
            } else {
                iqk_mxfp4_unpack2_sign(x + b0 + 0, z_m0f, z_lut, z_sign8, mag01, neg01);
                iqk_mxfp4_unpack2_sign(x + b0 + 2, z_m0f, z_lut, z_sign8, mag23, neg23);
            }
            const __m512i d01 = _mm512_dpbusd_epi32(z_zero, mag01, _mm512_mask_blend_epi8(neg01, ay01, ay01_neg));
            acc0 = _mm512_fmadd_ps(_mm512_mul_ps(iqk_mxfp4_wscale2(x[b0 + 0].e, x[b0 + 1].e), vda01),
                                   _mm512_cvtepi32_ps(d01), acc0);
            const __m512i d23 = _mm512_dpbusd_epi32(z_zero, mag23, _mm512_mask_blend_epi8(neg23, ay23, ay23_neg));
            acc1 = _mm512_fmadd_ps(_mm512_mul_ps(iqk_mxfp4_wscale2(x[b0 + 2].e, x[b0 + 3].e), vda23),
                                   _mm512_cvtepi32_ps(d23), acc1);
        }
    }
    float tail = 0.0f;
    for (int ib = 4 * nb4; ib < nb; ++ib) {
        const float   da = GGML_FP16_TO_FP32(qy[ib].d);
        const __m256i ay = _mm256_loadu_si256((const __m256i *) qy[ib].qs);
        __m256i   mag;
        __mmask32 neg;
        if constexpr (VPERMB) {
            unpack1_sign_vpermb(x + ib, lut_256, sign8_256, mag, neg);
        } else {
            iqk_mxfp4_unpack1_sign(x + ib, m0f_256, lut_256, sign8_256, mag, neg);
        }
        const __m256i a_s = _mm256_mask_sub_epi8(ay, neg, zero_256, ay);
        tail += k_e8m0_half_lut[x[ib].e] * da * (float) hsum_i32_8(_mm256_dpbusd_epi32(zero_256, mag, a_s));
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1)) + tail;
}

template <int nrc_y>
static IQK_Q8_ZMM_NOINLINE void mul_mat_mxfp4_q8_2H_zmm_nyN(
        int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    static_assert(nrc_y >= 2 && nrc_y <= 8, "mul_mat_mxfp4_q8_2H_zmm_nyN expects nrc_y in 2..8");
    if (nrc_x <= 0) return;
    // Register budget (<= 31 ZMMs across all nrc_y=2..8 -> 0 acc spills, R_ROWS divides slab_gran=4):
    //   nrc_y=2,3: R_ROWS=4, hoist ay+ay_neg -> 3-4 const + 4*ny acc + ny vda + 2*ny ay + 4 temp <= 28 ZMMs
    //   nrc_y=4:   R_ROWS=4, stream ay L1    -> 4 const + 16 acc + 4 vda + 4 temp = 28 ZMMs
    //   nrc_y=5:   R_ROWS=2, hoist ay        -> 4 const + 10 acc + 5 vda + 5 ay + 4 temp = 28 ZMMs
    //   nrc_y=6..8: R_ROWS=2, stream ay L1   -> 4 const + 2*ny acc + ny vda + 3-4 temp <= 31 ZMMs
    constexpr int R_ROWS = (nrc_y <= 6) ? 2 : 1;

    Q8<nrc_y, block_q8_2_x4> q8(info);
    const int nb  = n / QK_MXFP4;
    const int nb4 = nb / 4;
    const __m512i z_m0f       = _mm512_set1_epi8(0x0f);
    const __m512i z_mag_lut   = load_mxfp4_mag_values_512();
    const __m512i z_sign8     = _mm512_set1_epi8(0x08);
    const __m512i z_zero      = _mm512_setzero_si512();
    const __m256i m0f_256     = _mm512_castsi512_si256(z_m0f);
    const __m256i mag_lut_256 = _mm512_castsi512_si256(z_mag_lut);
    const __m256i sign8_256   = _mm512_castsi512_si256(z_sign8);
    const __m256i zero_256    = _mm256_setzero_si256();
    const __m512i z_lut64     = _mm512_load_si512((const __m512i *) kvalues_mxfp4_mag64);
    const bool    z12         = iqk_mxfp4_z1z2_enabled();

    int ix = 0;
    for (; ix + (R_ROWS - 1) < nrc_x; ix += R_ROWS) {
        const block_mxfp4 * x[R_ROWS];
        for (int r = 0; r < R_ROWS; ++r) {
            x[r] = (const block_mxfp4 *) ((const char *) vx + (size_t)(ix + r) * bx);
        }
        __m512 acc[R_ROWS][nrc_y];
        for (int r = 0; r < R_ROWS; ++r) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                acc[r][iy] = _mm512_setzero_ps();
            }
        }
        for (int i4 = 0; i4 < nb4; ++i4) {
            const int b0 = 4 * i4;
            if (b0 + 12 < nb) {
                for (int r = 0; r < R_ROWS; ++r) {
                    _mm_prefetch((const char *) (x[r] + b0 + 12), _MM_HINT_T0);
                }
            }
            float da_f[nrc_y][4];
            for (int iy = 0; iy < nrc_y; ++iy) {
                _mm_storeu_ps(da_f[iy], _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) q8.y[iy][i4].d)));
            }
            for (int h = 0; h < 2; ++h) {
                const int blk_off = 2 * h;
                const int qs_off  = 64 * h;
                // Z2: vda[] only materialized for the hoisted (ny<=3) and ny==5 paths; streaming path uses scalar w*da.
                __m512 vda[nrc_y];
                if (!z12 || nrc_y <= 3 || nrc_y == 5) {
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        vda[iy] = iqk_mxfp4_vda_pair(da_f[iy] + blk_off);
                    }
                }
                if constexpr (nrc_y <= 3) {
                    __m512i ay[nrc_y];
                    __m512i ay_neg[nrc_y];
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        ay[iy]     = _mm512_loadu_si512((const __m512i *) (q8.y[iy][i4].qs + qs_off));
                        ay_neg[iy] = _mm512_sub_epi8(z_zero, ay[iy]);
                    }
                    for (int r = 0; r < R_ROWS; ++r) {
                        __m512i   mag;
                        __mmask64 neg;
                        iqk_mxfp4_unpack2_sign(x[r] + b0 + blk_off, z_m0f, z_mag_lut, z_sign8, mag, neg);
                        const __m512 vw = iqk_mxfp4_wscale2(x[r][b0 + blk_off + 0].e, x[r][b0 + blk_off + 1].e);
                        for (int iy = 0; iy < nrc_y; ++iy) {
                            const __m512i ay_s = _mm512_mask_blend_epi8(neg, ay[iy], ay_neg[iy]);
                            const __m512i d    = _mm512_dpbusd_epi32(z_zero, mag, ay_s);
                            acc[r][iy] = _mm512_fmadd_ps(_mm512_mul_ps(vw, vda[iy]), _mm512_cvtepi32_ps(d), acc[r][iy]);
                        }
                    }
                } else if constexpr (nrc_y == 5) {
                    __m512i ay[nrc_y];
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        ay[iy] = _mm512_loadu_si512((const __m512i *) (q8.y[iy][i4].qs + qs_off));
                    }
                    for (int r = 0; r < R_ROWS; ++r) {
                        __m512i   mag;
                        __mmask64 neg;
                        iqk_mxfp4_unpack2_sign(x[r] + b0 + blk_off, z_m0f, z_mag_lut, z_sign8, mag, neg);
                        const __m512 vw = iqk_mxfp4_wscale2(x[r][b0 + blk_off + 0].e, x[r][b0 + blk_off + 1].e);
                        for (int iy = 0; iy < nrc_y; ++iy) {
                            const __m512i ay_s = _mm512_mask_sub_epi8(ay[iy], neg, z_zero, ay[iy]);
                            const __m512i d    = _mm512_dpbusd_epi32(z_zero, mag, ay_s);
                            acc[r][iy] = _mm512_fmadd_ps(_mm512_mul_ps(vw, vda[iy]), _mm512_cvtepi32_ps(d), acc[r][iy]);
                        }
                    }
                } else {
                    if (!z12) {
                        for (int r = 0; r < R_ROWS; ++r) {
                            __m512i   mag;
                            __mmask64 neg;
                            iqk_mxfp4_unpack2_sign(x[r] + b0 + blk_off, z_m0f, z_mag_lut, z_sign8, mag, neg);
                            const __m512 vw = iqk_mxfp4_wscale2(x[r][b0 + blk_off + 0].e, x[r][b0 + blk_off + 1].e);
                            for (int iy = 0; iy < nrc_y; ++iy) {
                                const __m512i ay   = _mm512_loadu_si512((const __m512i *) (q8.y[iy][i4].qs + qs_off));
                                const __m512i ay_s = _mm512_mask_sub_epi8(ay, neg, z_zero, ay);
                                const __m512i d    = _mm512_dpbusd_epi32(z_zero, mag, ay_s);
                                acc[r][iy] = _mm512_fmadd_ps(_mm512_mul_ps(vw, vda[iy]), _mm512_cvtepi32_ps(d), acc[r][iy]);
                            }
                        }
                    } else {
                        // Z2 (ny=4,6,7,8): no vda[]/vw ZMMs -> scalar s = w*da (== lanewise vw*vda, same single FP32
                        // rounding) broadcast into 1 vwd ZMM; vpermb 64-entry LUT (no z_m0f / vpandd).
                        for (int r = 0; r < R_ROWS; ++r) {
                            __m512i   mag;
                            __mmask64 neg;
                            unpack2_sign_vpermb(x[r] + b0 + blk_off, z_lut64, z_sign8, mag, neg);
                            const float w0 = k_e8m0_half_lut[x[r][b0 + blk_off + 0].e];
                            const float w1 = k_e8m0_half_lut[x[r][b0 + blk_off + 1].e];
                            for (int iy = 0; iy < nrc_y; ++iy) {
                                const float   s0   = w0 * da_f[iy][blk_off + 0];
                                const float   s1   = w1 * da_f[iy][blk_off + 1];
                                const __m512  vwd  = _mm512_mask_broadcastss_ps(_mm512_set1_ps(s0), (__mmask16) 0xFF00u, _mm_set_ss(s1));
                                const __m512i ay   = _mm512_loadu_si512((const __m512i *) (q8.y[iy][i4].qs + qs_off));
                                const __m512i ay_s = _mm512_mask_sub_epi8(ay, neg, z_zero, ay);
                                const __m512i d    = _mm512_dpbusd_epi32(z_zero, mag, ay_s);
                                acc[r][iy] = _mm512_fmadd_ps(vwd, _mm512_cvtepi32_ps(d), acc[r][iy]);
                            }
                        }
                    }
                }
            }
        }
        // Z2: reduce acc[][] to scalars before the tail so acc stays register-resident (no per-iteration stack stores).
        float acc_red[R_ROWS][nrc_y];
        for (int r = 0; r < R_ROWS; ++r) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                acc_red[r][iy] = _mm512_reduce_add_ps(acc[r][iy]);
            }
        }
        float tail_sum[R_ROWS][nrc_y] = {};
        for (int ib = 4 * nb4; ib < nb; ++ib) {
            for (int r = 0; r < R_ROWS; ++r) {
                __m256i   mag;
                __mmask32 neg;
                iqk_mxfp4_unpack1_sign(x[r] + ib, m0f_256, mag_lut_256, sign8_256, mag, neg);
                const float w = k_e8m0_half_lut[x[r][ib].e];
                for (int iy = 0; iy < nrc_y; ++iy) {
                    const block_q8_2 * qy   = (const block_q8_2 *) q8.y[iy];
                    const float        da   = GGML_FP16_TO_FP32(qy[ib].d);
                    const __m256i      ay   = _mm256_loadu_si256((const __m256i *) qy[ib].qs);
                    const __m256i      ay_s = _mm256_mask_sub_epi8(ay, neg, zero_256, ay);
                    const __m256i      di   = _mm256_dpbusd_epi32(zero_256, mag, ay_s);
                    tail_sum[r][iy] += w * da * (float) hsum_i32_8(di);
                }
            }
        }
        for (int r = 0; r < R_ROWS; ++r) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                info.store(ix + r, iy, acc_red[r][iy] + tail_sum[r][iy]);
            }
        }
    }
    for (; ix < nrc_x; ++ix) {
        const block_mxfp4 * x = (const block_mxfp4 *) ((const char *) vx + (size_t) ix * bx);
        __m512 acc[nrc_y];
        for (int iy = 0; iy < nrc_y; ++iy) {
            acc[iy] = _mm512_setzero_ps();
        }
        for (int i4 = 0; i4 < nb4; ++i4) {
            const int b0 = 4 * i4;
            if (b0 + 12 < nb) {
                _mm_prefetch((const char *) (x + b0 + 12), _MM_HINT_T0);
            }
            float da_f[nrc_y][4];
            for (int iy = 0; iy < nrc_y; ++iy) {
                _mm_storeu_ps(da_f[iy], _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) q8.y[iy][i4].d)));
            }
            for (int h = 0; h < 2; ++h) {
                const int blk_off = 2 * h;
                const int qs_off  = 64 * h;
                __m512i   mag;
                __mmask64 neg;
                iqk_mxfp4_unpack2_sign(x + b0 + blk_off, z_m0f, z_mag_lut, z_sign8, mag, neg);
                const __m512 vw = iqk_mxfp4_wscale2(x[b0 + blk_off + 0].e, x[b0 + blk_off + 1].e);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    const __m512  vda  = iqk_mxfp4_vda_pair(da_f[iy] + blk_off);
                    const __m512i ay   = _mm512_loadu_si512((const __m512i *) (q8.y[iy][i4].qs + qs_off));
                    const __m512i ay_s = _mm512_mask_sub_epi8(ay, neg, z_zero, ay);
                    const __m512i d    = _mm512_dpbusd_epi32(z_zero, mag, ay_s);
                    acc[iy] = _mm512_fmadd_ps(_mm512_mul_ps(vw, vda), _mm512_cvtepi32_ps(d), acc[iy]);
                }
            }
        }
        float tail_sum[nrc_y] = {};
        for (int ib = 4 * nb4; ib < nb; ++ib) {
            __m256i   mag;
            __mmask32 neg;
            iqk_mxfp4_unpack1_sign(x + ib, m0f_256, mag_lut_256, sign8_256, mag, neg);
            const float w = k_e8m0_half_lut[x[ib].e];
            for (int iy = 0; iy < nrc_y; ++iy) {
                const block_q8_2 * qy   = (const block_q8_2 *) q8.y[iy];
                const float        da   = GGML_FP16_TO_FP32(qy[ib].d);
                const __m256i      ay   = _mm256_loadu_si256((const __m256i *) qy[ib].qs);
                const __m256i      ay_s = _mm256_mask_sub_epi8(ay, neg, zero_256, ay);
                const __m256i      di   = _mm256_dpbusd_epi32(zero_256, mag, ay_s);
                tail_sum[iy] += w * da * (float) hsum_i32_8(di);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, _mm512_reduce_add_ps(acc[iy]) + tail_sum[iy]);
        }
    }
}

// -------------------------------------------------------------------------------------------------
// Wave 7B-1: Zen 5 AVX-512BW + AVX-512VNNI 512-bit ZMM IQ4_NL kernels (ny=1..8).
// Uses unsigned +128 LUT (load_iq4nl_values_512) with exact -16*isum per-lane vpdpbusd seed
// (8 lanes * -16 = -128) from block_q8_2_x4::d[4..7].
// Stream-count law (96T DDR5-5600): R_ROWS=1 for ny=1 and ny=5..8, R_ROWS=2 for ny=2..4.
// Kill-switch: GGML_IQK_IQ4NL_ZMM=0 falls back to YMM IQ4_NL_UnpackerU.
// -------------------------------------------------------------------------------------------------
static inline bool iqk_iq4_nl_zmm_enabled() {
    static const bool enabled = []() {
        const char * s = getenv("GGML_IQK_IQ4NL_ZMM");
        const bool on = (s == nullptr || s[0] == '\0') ? true : (atoi(s) != 0);
        fprintf(stderr, "[iqk] INFO: GGML_IQK_IQ4NL_ZMM=%d (Wave 7B-1: AVX-512 VNNI ZMM IQ4_NL kernel; default ON)\n", on ? 1 : 0);
        return on;
    }();
    return enabled;
}

static inline __m512i iqk_iq4nl_unpack2_u8(
        const block_iq4_nl * blk, const __m512i z_m0f, const __m512i z_lut) {
    const __m256i q0  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) blk[0].qs));
    const __m256i q1  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) blk[1].qs));
    const __m512i q01 = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
    const __m512i sh  = _mm512_mask_srli_epi16(q01, (__mmask32) 0xFF00FF00u, q01, 4);
    return _mm512_shuffle_epi8(z_lut, _mm512_and_si512(sh, z_m0f));
}

static inline __m256i iqk_iq4nl_unpack1_u8(
        const block_iq4_nl * blk, const __m256i m0f_256, const __m256i lut_256) {
    const __m256i q  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) blk->qs));
    const __m256i sh = _mm256_mask_srli_epi16(q, (__mmask16) 0xFF00u, q, 4);
    return _mm256_shuffle_epi8(lut_256, _mm256_and_si256(sh, m0f_256));
}

static inline __m512 iqk_iq4nl_wscale2(ggml_half d0, ggml_half d1) {
    const __m128i h2 = _mm_cvtsi32_si128((int) ((uint32_t) d0 | ((uint32_t) d1 << 16)));
    const __m128  f2 = _mm_cvtph_ps(h2);
    return _mm512_mask_broadcastss_ps(
        _mm512_broadcastss_ps(f2),
        (__mmask16) 0xFF00u,
        _mm_permute_ps(f2, 0x55));
}

static inline __m512i iqk_iq4nl_seed_pair(int32_t s0, int32_t s1) {
    return _mm512_mask_set1_epi32(_mm512_set1_epi32(s0), (__mmask16) 0xFF00u, s1);
}

static IQK_Q8_ZMM_NOINLINE void mul_mat_iq4_nl_q8_2H_zmm_ny1(
        int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    static_assert(QK4_NL == QK8_0, "QK4_NL must match QK8_0");
    if (nrc_x <= 0) return;
    const int nb  = n / QK4_NL;
    const int nb4 = nb / 4;
    const block_q8_2_x4 * y4 = (const block_q8_2_x4 *) info.src1_row(0);
    const block_q8_2    * qy = (const block_q8_2    *) y4;
    const __m512i z_m0f      = _mm512_set1_epi8(0x0f);
    const __m512i z_iq4_lut  = load_iq4nl_values_512();
    const __m256i m0f_256    = _mm512_castsi512_si256(z_m0f);
    const __m256i lut_256    = _mm512_castsi512_si256(z_iq4_lut);

    for (int ix = 0; ix < nrc_x; ++ix) {
        const block_iq4_nl * x = (const block_iq4_nl *) ((const char *) vx + (size_t) ix * bx);
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        for (int i4 = 0; i4 < nb4; ++i4) {
            const int b0 = 4 * i4;
            if (b0 + 12 < nb) {
                _mm_prefetch((const char *) (x + b0 + 12), _MM_HINT_T0);
            }
            const __m128  da128  = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) y4[i4].d));
            const __m512  vda01  = iqk_mxfp4_vda01(da128);
            const __m512  vda23  = iqk_mxfp4_vda23(da128);
            const int32_t s0     = -16 * (int32_t)(int16_t) y4[i4].d[4];
            const int32_t s1     = -16 * (int32_t)(int16_t) y4[i4].d[5];
            const int32_t s2     = -16 * (int32_t)(int16_t) y4[i4].d[6];
            const int32_t s3     = -16 * (int32_t)(int16_t) y4[i4].d[7];
            const __m512i seed01 = iqk_iq4nl_seed_pair(s0, s1);
            const __m512i seed23 = iqk_iq4nl_seed_pair(s2, s3);

            const __m512i u01  = iqk_iq4nl_unpack2_u8(x + b0 + 0, z_m0f, z_iq4_lut);
            const __m512i ay01 = _mm512_loadu_si512((const __m512i *) (y4[i4].qs +  0));
            const __m512i d01  = _mm512_dpbusd_epi32(seed01, u01, ay01);
            const __m512  vw01 = iqk_iq4nl_wscale2(x[b0 + 0].d, x[b0 + 1].d);
            acc0 = _mm512_fmadd_ps(_mm512_mul_ps(vw01, vda01), _mm512_cvtepi32_ps(d01), acc0);

            const __m512i u23  = iqk_iq4nl_unpack2_u8(x + b0 + 2, z_m0f, z_iq4_lut);
            const __m512i ay23 = _mm512_loadu_si512((const __m512i *) (y4[i4].qs + 64));
            const __m512i d23  = _mm512_dpbusd_epi32(seed23, u23, ay23);
            const __m512  vw23 = iqk_iq4nl_wscale2(x[b0 + 2].d, x[b0 + 3].d);
            acc1 = _mm512_fmadd_ps(_mm512_mul_ps(vw23, vda23), _mm512_cvtepi32_ps(d23), acc1);
        }
        float tail_sum = 0.0f;
        for (int ib = 4 * nb4; ib < nb; ++ib) {
            const float   da   = GGML_FP16_TO_FP32(qy[ib].d);
            const __m256i seed = _mm256_set1_epi32(-16 * (int32_t)(int16_t) qy[ib].s);
            const __m256i u    = iqk_iq4nl_unpack1_u8(x + ib, m0f_256, lut_256);
            const __m256i ay   = _mm256_loadu_si256((const __m256i *) qy[ib].qs);
            const __m256i di   = _mm256_dpbusd_epi32(seed, u, ay);
            tail_sum += GGML_FP16_TO_FP32(x[ib].d) * da * (float) hsum_i32_8(di);
        }
        info.store(ix, 0, _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1)) + tail_sum);
    }
}

template <int nrc_y>
static IQK_Q8_ZMM_NOINLINE void mul_mat_iq4_nl_q8_2H_zmm_nyN(
        int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    static_assert(nrc_y >= 2 && nrc_y <= 8, "mul_mat_iq4_nl_q8_2H_zmm_nyN expects nrc_y in 2..8");
    static_assert(QK4_NL == QK8_0, "QK4_NL must match QK8_0");
    if (nrc_x <= 0) return;
    constexpr int R_ROWS = (nrc_y <= 4) ? 2 : 1;

    Q8<nrc_y, block_q8_2_x4> q8(info);
    const int nb  = n / QK4_NL;
    const int nb4 = nb / 4;
    const __m512i z_m0f     = _mm512_set1_epi8(0x0f);
    const __m512i z_iq4_lut = load_iq4nl_values_512();
    const __m256i m0f_256   = _mm512_castsi512_si256(z_m0f);
    const __m256i lut_256   = _mm512_castsi512_si256(z_iq4_lut);

    int ix = 0;
    if constexpr (R_ROWS == 2) {
        for (; ix + 1 < nrc_x; ix += 2) {
            const block_iq4_nl * x[2] = {
                (const block_iq4_nl *) ((const char *) vx + (size_t)(ix + 0) * bx),
                (const block_iq4_nl *) ((const char *) vx + (size_t)(ix + 1) * bx),
            };
            __m512 acc[2][nrc_y];
            for (int r = 0; r < 2; ++r) {
                for (int iy = 0; iy < nrc_y; ++iy) {
                    acc[r][iy] = _mm512_setzero_ps();
                }
            }
            for (int i4 = 0; i4 < nb4; ++i4) {
                const int b0 = 4 * i4;
                if (b0 + 12 < nb) {
                    _mm_prefetch((const char *) (x[0] + b0 + 12), _MM_HINT_T0);
                    _mm_prefetch((const char *) (x[1] + b0 + 12), _MM_HINT_T0);
                }
                float   da_f[nrc_y][4];
                int32_t s_i32[nrc_y][4];
                for (int iy = 0; iy < nrc_y; ++iy) {
                    _mm_storeu_ps(da_f[iy], _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) q8.y[iy][i4].d)));
                    s_i32[iy][0] = -16 * (int32_t)(int16_t) q8.y[iy][i4].d[4];
                    s_i32[iy][1] = -16 * (int32_t)(int16_t) q8.y[iy][i4].d[5];
                    s_i32[iy][2] = -16 * (int32_t)(int16_t) q8.y[iy][i4].d[6];
                    s_i32[iy][3] = -16 * (int32_t)(int16_t) q8.y[iy][i4].d[7];
                }
                for (int h = 0; h < 2; ++h) {
                    const int blk_off = 2 * h;
                    const int qs_off  = 64 * h;
                    __m512  vda[nrc_y];
                    __m512i seed[nrc_y];
                    __m512i ay[nrc_y];
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        vda[iy]  = iqk_mxfp4_vda_pair(da_f[iy] + blk_off);
                        seed[iy] = iqk_iq4nl_seed_pair(s_i32[iy][blk_off + 0], s_i32[iy][blk_off + 1]);
                        ay[iy]   = _mm512_loadu_si512((const __m512i *) (q8.y[iy][i4].qs + qs_off));
                    }
                    for (int r = 0; r < 2; ++r) {
                        const __m512i u  = iqk_iq4nl_unpack2_u8(x[r] + b0 + blk_off, z_m0f, z_iq4_lut);
                        const __m512  vw = iqk_iq4nl_wscale2(x[r][b0 + blk_off + 0].d, x[r][b0 + blk_off + 1].d);
                        for (int iy = 0; iy < nrc_y; ++iy) {
                            const __m512i d = _mm512_dpbusd_epi32(seed[iy], u, ay[iy]);
                            acc[r][iy] = _mm512_fmadd_ps(_mm512_mul_ps(vw, vda[iy]), _mm512_cvtepi32_ps(d), acc[r][iy]);
                        }
                    }
                }
            }
            float tail_sum[2][nrc_y] = {};
            for (int ib = 4 * nb4; ib < nb; ++ib) {
                for (int r = 0; r < 2; ++r) {
                    const __m256i u  = iqk_iq4nl_unpack1_u8(x[r] + ib, m0f_256, lut_256);
                    const float   dx = GGML_FP16_TO_FP32(x[r][ib].d);
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        const block_q8_2 * qy   = (const block_q8_2 *) q8.y[iy];
                        const float        da   = GGML_FP16_TO_FP32(qy[ib].d);
                        const __m256i      seed = _mm256_set1_epi32(-16 * (int32_t)(int16_t) qy[ib].s);
                        const __m256i      ay   = _mm256_loadu_si256((const __m256i *) qy[ib].qs);
                        const __m256i      di   = _mm256_dpbusd_epi32(seed, u, ay);
                        tail_sum[r][iy] += dx * da * (float) hsum_i32_8(di);
                    }
                }
            }
            for (int r = 0; r < 2; ++r) {
                for (int iy = 0; iy < nrc_y; ++iy) {
                    info.store(ix + r, iy, _mm512_reduce_add_ps(acc[r][iy]) + tail_sum[r][iy]);
                }
            }
        }
    }
    for (; ix < nrc_x; ++ix) {
        const block_iq4_nl * x = (const block_iq4_nl *) ((const char *) vx + (size_t) ix * bx);
        __m512 acc[nrc_y];
        for (int iy = 0; iy < nrc_y; ++iy) {
            acc[iy] = _mm512_setzero_ps();
        }
        for (int i4 = 0; i4 < nb4; ++i4) {
            const int b0 = 4 * i4;
            if (b0 + 12 < nb) {
                _mm_prefetch((const char *) (x + b0 + 12), _MM_HINT_T0);
            }
            float   da_f[nrc_y][4];
            int32_t s_i32[nrc_y][4];
            for (int iy = 0; iy < nrc_y; ++iy) {
                _mm_storeu_ps(da_f[iy], _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) q8.y[iy][i4].d)));
                s_i32[iy][0] = -16 * (int32_t)(int16_t) q8.y[iy][i4].d[4];
                s_i32[iy][1] = -16 * (int32_t)(int16_t) q8.y[iy][i4].d[5];
                s_i32[iy][2] = -16 * (int32_t)(int16_t) q8.y[iy][i4].d[6];
                s_i32[iy][3] = -16 * (int32_t)(int16_t) q8.y[iy][i4].d[7];
            }
            for (int h = 0; h < 2; ++h) {
                const int blk_off = 2 * h;
                const int qs_off  = 64 * h;
                const __m512i u  = iqk_iq4nl_unpack2_u8(x + b0 + blk_off, z_m0f, z_iq4_lut);
                const __m512  vw = iqk_iq4nl_wscale2(x[b0 + blk_off + 0].d, x[b0 + blk_off + 1].d);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    const __m512  vda  = iqk_mxfp4_vda_pair(da_f[iy] + blk_off);
                    const __m512i seed = iqk_iq4nl_seed_pair(s_i32[iy][blk_off + 0], s_i32[iy][blk_off + 1]);
                    const __m512i ay   = _mm512_loadu_si512((const __m512i *) (q8.y[iy][i4].qs + qs_off));
                    const __m512i d    = _mm512_dpbusd_epi32(seed, u, ay);
                    acc[iy] = _mm512_fmadd_ps(_mm512_mul_ps(vw, vda), _mm512_cvtepi32_ps(d), acc[iy]);
                }
            }
        }
        float tail_sum[nrc_y] = {};
        for (int ib = 4 * nb4; ib < nb; ++ib) {
            const __m256i u  = iqk_iq4nl_unpack1_u8(x + ib, m0f_256, lut_256);
            const float   dx = GGML_FP16_TO_FP32(x[ib].d);
            for (int iy = 0; iy < nrc_y; ++iy) {
                const block_q8_2 * qy   = (const block_q8_2 *) q8.y[iy];
                const float        da   = GGML_FP16_TO_FP32(qy[ib].d);
                const __m256i      seed = _mm256_set1_epi32(-16 * (int32_t)(int16_t) qy[ib].s);
                const __m256i      ay   = _mm256_loadu_si256((const __m256i *) qy[ib].qs);
                const __m256i      di   = _mm256_dpbusd_epi32(seed, u, ay);
                tail_sum[iy] += dx * da * (float) hsum_i32_8(di);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, _mm512_reduce_add_ps(acc[iy]) + tail_sum[iy]);
        }
    }
}

// -------------------------------------------------------------------------------------------------
// DS41F-C26 #35g: Fused lockstep W_gate + W_up + clamp + SwiGLU AVX-512 ZMM MXFP4 kernels (ny=1..8).
// Streams W_gate and W_up rows in lockstep over i4 so Q8_2_X4_H activation loads, FP16 scale
// conversions, and sign-mask negations are shared across both matrices, then applies DS41F clamp
// (gate <= limit BEFORE silu, up in [-limit, limit]) + SwiGLU in AVX-512 registers and stores
// directly to glu->data with zero intermediate buffers.
// -------------------------------------------------------------------------------------------------
static inline __m128 iqk_mxfp4_clamp_swiglu_4(const float g[4], const float u[4], float limit) {
    __m512 vg = _mm512_maskz_mov_ps((__mmask16) 0x000Fu, _mm512_castps128_ps512(_mm_loadu_ps(g)));
    __m512 vu = _mm512_maskz_mov_ps((__mmask16) 0x000Fu, _mm512_castps128_ps512(_mm_loadu_ps(u)));
    if (limit > 1e-6f) {
        const __m512 vlim  = _mm512_set1_ps(limit);
        const __m512 vnlim = _mm512_set1_ps(-limit);
        vg = _mm512_min_ps(vg, vlim);
        vu = _mm512_max_ps(vnlim, _mm512_min_ps(vu, vlim));
    }
    const __m512 vout = _mm512_mul_ps(v_silu(vg), vu);
    return _mm512_castps512_ps128(vout);
}

static inline float iqk_mxfp4_clamp_swiglu_1(float g, float u, float limit) {
    if (limit > 1e-6f) {
        if (g > limit) g = limit;
        if (u > limit) u = limit;
        else if (u < -limit) u = -limit;
    }
    return (g / (1.0f + expf(-g))) * u;
}

static IQK_Q8_ZMM_NOINLINE void mul_mat_mxfp4_q8_2H_zmm_up_gate_ny1(
        int n, const void * vx_up, const void * vx_gate, size_t bx,
        const DataInfo& info, int nrc_x, float limit) {
    static_assert(QK_MXFP4 == QK8_0, "QK_MXFP4 must match QK8_0");
    if (nrc_x <= 0) return;
    const int nb  = n / QK_MXFP4;
    const int nb4 = nb / 4;
    const block_q8_2_x4 * y4 = (const block_q8_2_x4 *) info.src1_row(0);
    const block_q8_2    * qy = (const block_q8_2    *) y4;
    const __m512i z_m0f       = _mm512_set1_epi8(0x0f);
    const __m512i z_mag_lut   = load_mxfp4_mag_values_512();
    const __m512i z_sign8     = _mm512_set1_epi8(0x08);
    const __m512i z_zero      = _mm512_setzero_si512();
    const __m256i m0f_256     = _mm512_castsi512_si256(z_m0f);
    const __m256i mag_lut_256 = _mm512_castsi512_si256(z_mag_lut);
    const __m256i sign8_256   = _mm512_castsi512_si256(z_sign8);
    const __m256i zero_256    = _mm256_setzero_si256();

    const int r_mode = iqk_mxfp4_ny1_rows();
    int ix = 0;
    if (r_mode == 4) {
        for (; ix + 3 < nrc_x; ix += 4) {
            const block_mxfp4 * xg[4];
            const block_mxfp4 * xu[4];
            for (int r = 0; r < 4; ++r) {
                xg[r] = (const block_mxfp4 *) ((const char *) vx_gate + (size_t)(ix + r) * bx);
                xu[r] = (const block_mxfp4 *) ((const char *) vx_up   + (size_t)(ix + r) * bx);
            }
            __m512 acc_g[4] = {
                _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()
            };
            __m512 acc_u[4] = {
                _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()
            };
            for (int i4 = 0; i4 < nb4; ++i4) {
                const __m128  da128    = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) y4[i4].d));
                const __m512  vda01    = iqk_mxfp4_vda01(da128);
                const __m512  vda23    = iqk_mxfp4_vda23(da128);
                const __m512i ay01     = _mm512_loadu_si512((const __m512i *) (y4[i4].qs +  0));
                const __m512i ay23     = _mm512_loadu_si512((const __m512i *) (y4[i4].qs + 64));
                const __m512i ay01_neg = _mm512_sub_epi8(z_zero, ay01);
                const __m512i ay23_neg = _mm512_sub_epi8(z_zero, ay23);
                const int b0 = 4 * i4;
                if (b0 + 12 < nb) {
                    for (int r = 0; r < 4; ++r) {
                        _mm_prefetch((const char *) (xg[r] + b0 + 12), _MM_HINT_T0);
                        _mm_prefetch((const char *) (xu[r] + b0 + 12), _MM_HINT_T0);
                    }
                }
                for (int r = 0; r < 4; ++r) {
                    __m512i   mag01, mag23;
                    __mmask64 neg01, neg23;

                    iqk_mxfp4_unpack2_sign(xg[r] + b0 + 0, z_m0f, z_mag_lut, z_sign8, mag01, neg01);
                    const __m512i ag01_s = _mm512_mask_blend_epi8(neg01, ay01, ay01_neg);
                    const __m512i dg01   = _mm512_dpbusd_epi32(z_zero, mag01, ag01_s);
                    const __m512  vwg01  = iqk_mxfp4_wscale2(xg[r][b0 + 0].e, xg[r][b0 + 1].e);
                    acc_g[r] = _mm512_fmadd_ps(_mm512_mul_ps(vwg01, vda01), _mm512_cvtepi32_ps(dg01), acc_g[r]);

                    iqk_mxfp4_unpack2_sign(xg[r] + b0 + 2, z_m0f, z_mag_lut, z_sign8, mag23, neg23);
                    const __m512i ag23_s = _mm512_mask_blend_epi8(neg23, ay23, ay23_neg);
                    const __m512i dg23   = _mm512_dpbusd_epi32(z_zero, mag23, ag23_s);
                    const __m512  vwg23  = iqk_mxfp4_wscale2(xg[r][b0 + 2].e, xg[r][b0 + 3].e);
                    acc_g[r] = _mm512_fmadd_ps(_mm512_mul_ps(vwg23, vda23), _mm512_cvtepi32_ps(dg23), acc_g[r]);

                    iqk_mxfp4_unpack2_sign(xu[r] + b0 + 0, z_m0f, z_mag_lut, z_sign8, mag01, neg01);
                    const __m512i au01_s = _mm512_mask_blend_epi8(neg01, ay01, ay01_neg);
                    const __m512i du01   = _mm512_dpbusd_epi32(z_zero, mag01, au01_s);
                    const __m512  vwu01  = iqk_mxfp4_wscale2(xu[r][b0 + 0].e, xu[r][b0 + 1].e);
                    acc_u[r] = _mm512_fmadd_ps(_mm512_mul_ps(vwu01, vda01), _mm512_cvtepi32_ps(du01), acc_u[r]);

                    iqk_mxfp4_unpack2_sign(xu[r] + b0 + 2, z_m0f, z_mag_lut, z_sign8, mag23, neg23);
                    const __m512i au23_s = _mm512_mask_blend_epi8(neg23, ay23, ay23_neg);
                    const __m512i du23   = _mm512_dpbusd_epi32(z_zero, mag23, au23_s);
                    const __m512  vwu23  = iqk_mxfp4_wscale2(xu[r][b0 + 2].e, xu[r][b0 + 3].e);
                    acc_u[r] = _mm512_fmadd_ps(_mm512_mul_ps(vwu23, vda23), _mm512_cvtepi32_ps(du23), acc_u[r]);
                }
            }
            float g4[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            float u4[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (int ib = 4 * nb4; ib < nb; ++ib) {
                const float   da = GGML_FP16_TO_FP32(qy[ib].d);
                const __m256i ay = _mm256_loadu_si256((const __m256i *) qy[ib].qs);
                for (int r = 0; r < 4; ++r) {
                    __m256i   mag;
                    __mmask32 neg;
                    iqk_mxfp4_unpack1_sign(xg[r] + ib, m0f_256, mag_lut_256, sign8_256, mag, neg);
                    const __m256i ag_s = _mm256_mask_sub_epi8(ay, neg, zero_256, ay);
                    const __m256i dg   = _mm256_dpbusd_epi32(zero_256, mag, ag_s);
                    g4[r] += k_e8m0_half_lut[xg[r][ib].e] * da * (float) hsum_i32_8(dg);

                    iqk_mxfp4_unpack1_sign(xu[r] + ib, m0f_256, mag_lut_256, sign8_256, mag, neg);
                    const __m256i au_s = _mm256_mask_sub_epi8(ay, neg, zero_256, ay);
                    const __m256i du   = _mm256_dpbusd_epi32(zero_256, mag, au_s);
                    u4[r] += k_e8m0_half_lut[xu[r][ib].e] * da * (float) hsum_i32_8(du);
                }
            }
            for (int r = 0; r < 4; ++r) {
                g4[r] += _mm512_reduce_add_ps(acc_g[r]);
                u4[r] += _mm512_reduce_add_ps(acc_u[r]);
            }
            info.store(ix, 0, iqk_mxfp4_clamp_swiglu_4(g4, u4, limit));
        }
    } else if (r_mode == 2) {
        for (; ix + 1 < nrc_x; ix += 2) {
            const block_mxfp4 * xg[2] = {
                (const block_mxfp4 *) ((const char *) vx_gate + (size_t)(ix + 0) * bx),
                (const block_mxfp4 *) ((const char *) vx_gate + (size_t)(ix + 1) * bx),
            };
            const block_mxfp4 * xu[2] = {
                (const block_mxfp4 *) ((const char *) vx_up   + (size_t)(ix + 0) * bx),
                (const block_mxfp4 *) ((const char *) vx_up   + (size_t)(ix + 1) * bx),
            };
            __m512 acc_g[2] = { _mm512_setzero_ps(), _mm512_setzero_ps() };
            __m512 acc_u[2] = { _mm512_setzero_ps(), _mm512_setzero_ps() };
            for (int i4 = 0; i4 < nb4; ++i4) {
                const __m128  da128    = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) y4[i4].d));
                const __m512  vda01    = iqk_mxfp4_vda01(da128);
                const __m512  vda23    = iqk_mxfp4_vda23(da128);
                const __m512i ay01     = _mm512_loadu_si512((const __m512i *) (y4[i4].qs +  0));
                const __m512i ay23     = _mm512_loadu_si512((const __m512i *) (y4[i4].qs + 64));
                const __m512i ay01_neg = _mm512_sub_epi8(z_zero, ay01);
                const __m512i ay23_neg = _mm512_sub_epi8(z_zero, ay23);
                const int b0 = 4 * i4;
                for (int r = 0; r < 2; ++r) {
                    __m512i mag01, mag23; __mmask64 neg01, neg23;
                    iqk_mxfp4_unpack2_sign(xg[r] + b0 + 0, z_m0f, z_mag_lut, z_sign8, mag01, neg01);
                    acc_g[r] = _mm512_fmadd_ps(_mm512_mul_ps(iqk_mxfp4_wscale2(xg[r][b0+0].e, xg[r][b0+1].e), vda01),
                            _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z_zero, mag01, _mm512_mask_blend_epi8(neg01, ay01, ay01_neg))), acc_g[r]);
                    iqk_mxfp4_unpack2_sign(xg[r] + b0 + 2, z_m0f, z_mag_lut, z_sign8, mag23, neg23);
                    acc_g[r] = _mm512_fmadd_ps(_mm512_mul_ps(iqk_mxfp4_wscale2(xg[r][b0+2].e, xg[r][b0+3].e), vda23),
                            _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z_zero, mag23, _mm512_mask_blend_epi8(neg23, ay23, ay23_neg))), acc_g[r]);
                    iqk_mxfp4_unpack2_sign(xu[r] + b0 + 0, z_m0f, z_mag_lut, z_sign8, mag01, neg01);
                    acc_u[r] = _mm512_fmadd_ps(_mm512_mul_ps(iqk_mxfp4_wscale2(xu[r][b0+0].e, xu[r][b0+1].e), vda01),
                            _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z_zero, mag01, _mm512_mask_blend_epi8(neg01, ay01, ay01_neg))), acc_u[r]);
                    iqk_mxfp4_unpack2_sign(xu[r] + b0 + 2, z_m0f, z_mag_lut, z_sign8, mag23, neg23);
                    acc_u[r] = _mm512_fmadd_ps(_mm512_mul_ps(iqk_mxfp4_wscale2(xu[r][b0+2].e, xu[r][b0+3].e), vda23),
                            _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z_zero, mag23, _mm512_mask_blend_epi8(neg23, ay23, ay23_neg))), acc_u[r]);
                }
            }
            float g2[2] = { 0.0f, 0.0f }, u2[2] = { 0.0f, 0.0f };
            for (int ib = 4 * nb4; ib < nb; ++ib) {
                const float   da = GGML_FP16_TO_FP32(qy[ib].d);
                const __m256i ay = _mm256_loadu_si256((const __m256i *) qy[ib].qs);
                for (int r = 0; r < 2; ++r) {
                    __m256i mag; __mmask32 neg;
                    iqk_mxfp4_unpack1_sign(xg[r] + ib, m0f_256, mag_lut_256, sign8_256, mag, neg);
                    g2[r] += k_e8m0_half_lut[xg[r][ib].e] * da * (float) hsum_i32_8(_mm256_dpbusd_epi32(zero_256, mag, _mm256_mask_sub_epi8(ay, neg, zero_256, ay)));
                    iqk_mxfp4_unpack1_sign(xu[r] + ib, m0f_256, mag_lut_256, sign8_256, mag, neg);
                    u2[r] += k_e8m0_half_lut[xu[r][ib].e] * da * (float) hsum_i32_8(_mm256_dpbusd_epi32(zero_256, mag, _mm256_mask_sub_epi8(ay, neg, zero_256, ay)));
                }
            }
            for (int r = 0; r < 2; ++r) {
                info.store(ix + r, 0, iqk_mxfp4_clamp_swiglu_1(
                        _mm512_reduce_add_ps(acc_g[r]) + g2[r],
                        _mm512_reduce_add_ps(acc_u[r]) + u2[r], limit));
            }
        }
    } else if (r_mode == 1) {
        // Wave14C+15A+16: 1-stream TILE_R=16 + pre-unpacked da_pre (640B) + direct mask_sub_epi8 + scalar w*da (bit-exact).
        constexpr int TILE_R = 16;
        constexpr int MAX_PRE_NB = 512;
        const bool use_pre = (nb4 > 0 && nb <= MAX_PRE_NB && (nrc_x - ix) >= 32);
        alignas(64) float da_pre[MAX_PRE_NB];
        if (use_pre) {
            for (int i4 = 0; i4 < nb4; ++i4) {
                const __m128 da128 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) y4[i4].d));
                _mm_store_ps(da_pre + 4 * i4, da128);
            }
        }
        const bool z12 = iqk_mxfp4_z1z2_enabled();
        auto dot_row = [&](const block_mxfp4 * x) -> float {
            __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
            if (use_pre) {
                for (int i4 = 0; i4 < nb4; ++i4) {
                    const int b0 = 4 * i4;
                    if (b0 + 16 < nb) {
                        _mm_prefetch((const char *) (x + b0 + 16), _MM_HINT_T0);
                    }
                    const __m512i ay01 = _mm512_loadu_si512((const __m512i *) (y4[i4].qs +  0));
                    const __m512i ay23 = _mm512_loadu_si512((const __m512i *) (y4[i4].qs + 64));
                    __m512i   mag01, mag23;
                    __mmask64 neg01, neg23;
                    iqk_mxfp4_unpack2_sign(x + b0 + 0, z_m0f, z_mag_lut, z_sign8, mag01, neg01);
                    const __m512i d01 = _mm512_dpbusd_epi32(z_zero, mag01, _mm512_mask_sub_epi8(ay01, neg01, z_zero, ay01));
                    const float s0 = k_e8m0_half_lut[x[b0 + 0].e] * da_pre[b0 + 0];
                    const float s1 = k_e8m0_half_lut[x[b0 + 1].e] * da_pre[b0 + 1];
                    const __m512 vwd01 = _mm512_mask_broadcastss_ps(_mm512_set1_ps(s0), (__mmask16) 0xFF00u, _mm_set_ss(s1));
                    acc0 = _mm512_fmadd_ps(vwd01, _mm512_cvtepi32_ps(d01), acc0);
                    iqk_mxfp4_unpack2_sign(x + b0 + 2, z_m0f, z_mag_lut, z_sign8, mag23, neg23);
                    const __m512i d23 = _mm512_dpbusd_epi32(z_zero, mag23, _mm512_mask_sub_epi8(ay23, neg23, z_zero, ay23));
                    const float s2 = k_e8m0_half_lut[x[b0 + 2].e] * da_pre[b0 + 2];
                    const float s3 = k_e8m0_half_lut[x[b0 + 3].e] * da_pre[b0 + 3];
                    const __m512 vwd23 = _mm512_mask_broadcastss_ps(_mm512_set1_ps(s2), (__mmask16) 0xFF00u, _mm_set_ss(s3));
                    acc1 = _mm512_fmadd_ps(vwd23, _mm512_cvtepi32_ps(d23), acc1);
                }
            } else {
                for (int i4 = 0; i4 < nb4; ++i4) {
                    const int b0 = 4 * i4;
                    if (b0 + 16 < nb) {
                        _mm_prefetch((const char *) (x + b0 + 16), _MM_HINT_T0);
                    }
                    const __m128  da128    = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) y4[i4].d));
                    const __m512  vda01    = iqk_mxfp4_vda01(da128);
                    const __m512  vda23    = iqk_mxfp4_vda23(da128);
                    const __m512i ay01     = _mm512_loadu_si512((const __m512i *) (y4[i4].qs +  0));
                    const __m512i ay23     = _mm512_loadu_si512((const __m512i *) (y4[i4].qs + 64));
                    const __m512i ay01_neg = _mm512_sub_epi8(z_zero, ay01);
                    const __m512i ay23_neg = _mm512_sub_epi8(z_zero, ay23);
                    __m512i   mag01, mag23;
                    __mmask64 neg01, neg23;
                    iqk_mxfp4_unpack2_sign(x + b0 + 0, z_m0f, z_mag_lut, z_sign8, mag01, neg01);
                    const __m512i d01 = _mm512_dpbusd_epi32(z_zero, mag01, _mm512_mask_blend_epi8(neg01, ay01, ay01_neg));
                    acc0 = _mm512_fmadd_ps(_mm512_mul_ps(iqk_mxfp4_wscale2(x[b0 + 0].e, x[b0 + 1].e), vda01),
                                           _mm512_cvtepi32_ps(d01), acc0);
                    iqk_mxfp4_unpack2_sign(x + b0 + 2, z_m0f, z_mag_lut, z_sign8, mag23, neg23);
                    const __m512i d23 = _mm512_dpbusd_epi32(z_zero, mag23, _mm512_mask_blend_epi8(neg23, ay23, ay23_neg));
                    acc1 = _mm512_fmadd_ps(_mm512_mul_ps(iqk_mxfp4_wscale2(x[b0 + 2].e, x[b0 + 3].e), vda23),
                                           _mm512_cvtepi32_ps(d23), acc1);
                }
            }
            float tail = 0.0f;
            for (int ib = 4 * nb4; ib < nb; ++ib) {
                const float   da = GGML_FP16_TO_FP32(qy[ib].d);
                const __m256i ay = _mm256_loadu_si256((const __m256i *) qy[ib].qs);
                __m256i   mag;
                __mmask32 neg;
                iqk_mxfp4_unpack1_sign(x + ib, m0f_256, mag_lut_256, sign8_256, mag, neg);
                const __m256i a_s = _mm256_mask_sub_epi8(ay, neg, zero_256, ay);
                tail += k_e8m0_half_lut[x[ib].e] * da * (float) hsum_i32_8(_mm256_dpbusd_epi32(zero_256, mag, a_s));
            }
            return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1)) + tail;
        };
        const __m512i z_lut64 = _mm512_load_si512((const __m512i *) kvalues_mxfp4_mag64);
        const block_q8_2_x4 * __restrict y4r = y4;
        const block_q8_2    * __restrict qyr = qy;
        const char * __restrict gbase = (const char *) vx_gate;
        const char * __restrict ubase = (const char *) vx_up;
        for (; ix + TILE_R - 1 < nrc_x; ix += TILE_R) {
            alignas(64) float g_buf[TILE_R];
            alignas(64) float u_buf[TILE_R];
            for (int r = 0; r < TILE_R; ++r) {
                g_buf[r] = !z12 ? dot_row((const block_mxfp4 *) (gbase + (size_t)(ix + r) * bx)) : z1_dot_row_hoisted<1>((const block_mxfp4 *) (gbase + (size_t)(ix + r) * bx), y4r, qyr,
                        da_pre, nb, nb4, use_pre, z_m0f, z_lut64, z_sign8, z_zero);
            }
            for (int r = 0; r < TILE_R; ++r) {
                u_buf[r] = !z12 ? dot_row((const block_mxfp4 *) (ubase + (size_t)(ix + r) * bx)) : z1_dot_row_hoisted<1>((const block_mxfp4 *) (ubase + (size_t)(ix + r) * bx), y4r, qyr,
                        da_pre, nb, nb4, use_pre, z_m0f, z_lut64, z_sign8, z_zero);
            }
            __m512 vg = _mm512_load_ps(g_buf);
            __m512 vu = _mm512_load_ps(u_buf);
            if (limit > 1e-6f) {
                const __m512 vlim  = _mm512_set1_ps(limit);
                const __m512 vnlim = _mm512_set1_ps(-limit);
                vg = _mm512_min_ps(vg, vlim);
                vu = _mm512_max_ps(vnlim, _mm512_min_ps(vu, vlim));
            }
            _mm512_store_ps(g_buf, _mm512_mul_ps(v_silu(vg), vu));
            for (int r = 0; r < TILE_R; ++r) {
                info.store(ix + r, 0, g_buf[r]);
            }
        }
    }
    for (; ix < nrc_x; ++ix) {
        const block_mxfp4 * xg = (const block_mxfp4 *) ((const char *) vx_gate + (size_t) ix * bx);
        const block_mxfp4 * xu = (const block_mxfp4 *) ((const char *) vx_up   + (size_t) ix * bx);
        __m512 acc_g0 = _mm512_setzero_ps(), acc_g1 = _mm512_setzero_ps();
        __m512 acc_u0 = _mm512_setzero_ps(), acc_u1 = _mm512_setzero_ps();
        for (int i4 = 0; i4 < nb4; ++i4) {
            const __m128  da128    = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) y4[i4].d));
            const __m512  vda01    = iqk_mxfp4_vda01(da128);
            const __m512  vda23    = iqk_mxfp4_vda23(da128);
            const __m512i ay01     = _mm512_loadu_si512((const __m512i *) (y4[i4].qs +  0));
            const __m512i ay23     = _mm512_loadu_si512((const __m512i *) (y4[i4].qs + 64));
            const __m512i ay01_neg = _mm512_sub_epi8(z_zero, ay01);
            const __m512i ay23_neg = _mm512_sub_epi8(z_zero, ay23);
            const int b0 = 4 * i4;

            __m512i   mag01, mag23;
            __mmask64 neg01, neg23;

            iqk_mxfp4_unpack2_sign(xg + b0 + 0, z_m0f, z_mag_lut, z_sign8, mag01, neg01);
            const __m512i ag01_s = _mm512_mask_blend_epi8(neg01, ay01, ay01_neg);
            const __m512i dg01   = _mm512_dpbusd_epi32(z_zero, mag01, ag01_s);
            const __m512  vwg01  = iqk_mxfp4_wscale2(xg[b0 + 0].e, xg[b0 + 1].e);
            acc_g0 = _mm512_fmadd_ps(_mm512_mul_ps(vwg01, vda01), _mm512_cvtepi32_ps(dg01), acc_g0);

            iqk_mxfp4_unpack2_sign(xg + b0 + 2, z_m0f, z_mag_lut, z_sign8, mag23, neg23);
            const __m512i ag23_s = _mm512_mask_blend_epi8(neg23, ay23, ay23_neg);
            const __m512i dg23   = _mm512_dpbusd_epi32(z_zero, mag23, ag23_s);
            const __m512  vwg23  = iqk_mxfp4_wscale2(xg[b0 + 2].e, xg[b0 + 3].e);
            acc_g1 = _mm512_fmadd_ps(_mm512_mul_ps(vwg23, vda23), _mm512_cvtepi32_ps(dg23), acc_g1);

            iqk_mxfp4_unpack2_sign(xu + b0 + 0, z_m0f, z_mag_lut, z_sign8, mag01, neg01);
            const __m512i au01_s = _mm512_mask_blend_epi8(neg01, ay01, ay01_neg);
            const __m512i du01   = _mm512_dpbusd_epi32(z_zero, mag01, au01_s);
            const __m512  vwu01  = iqk_mxfp4_wscale2(xu[b0 + 0].e, xu[b0 + 1].e);
            acc_u0 = _mm512_fmadd_ps(_mm512_mul_ps(vwu01, vda01), _mm512_cvtepi32_ps(du01), acc_u0);

            iqk_mxfp4_unpack2_sign(xu + b0 + 2, z_m0f, z_mag_lut, z_sign8, mag23, neg23);
            const __m512i au23_s = _mm512_mask_blend_epi8(neg23, ay23, ay23_neg);
            const __m512i du23   = _mm512_dpbusd_epi32(z_zero, mag23, au23_s);
            const __m512  vwu23  = iqk_mxfp4_wscale2(xu[b0 + 2].e, xu[b0 + 3].e);
            acc_u1 = _mm512_fmadd_ps(_mm512_mul_ps(vwu23, vda23), _mm512_cvtepi32_ps(du23), acc_u1);
        }
        float tail_g = 0.0f, tail_u = 0.0f;
        for (int ib = 4 * nb4; ib < nb; ++ib) {
            const float   da = GGML_FP16_TO_FP32(qy[ib].d);
            const __m256i ay = _mm256_loadu_si256((const __m256i *) qy[ib].qs);
            __m256i   mag;
            __mmask32 neg;
            iqk_mxfp4_unpack1_sign(xg + ib, m0f_256, mag_lut_256, sign8_256, mag, neg);
            const __m256i ag_s = _mm256_mask_sub_epi8(ay, neg, zero_256, ay);
            const __m256i dg   = _mm256_dpbusd_epi32(zero_256, mag, ag_s);
            tail_g += k_e8m0_half_lut[xg[ib].e] * da * (float) hsum_i32_8(dg);

            iqk_mxfp4_unpack1_sign(xu + ib, m0f_256, mag_lut_256, sign8_256, mag, neg);
            const __m256i au_s = _mm256_mask_sub_epi8(ay, neg, zero_256, ay);
            const __m256i du   = _mm256_dpbusd_epi32(zero_256, mag, au_s);
            tail_u += k_e8m0_half_lut[xu[ib].e] * da * (float) hsum_i32_8(du);
        }
        info.store(ix, 0, iqk_mxfp4_clamp_swiglu_1(
                _mm512_reduce_add_ps(_mm512_add_ps(acc_g0, acc_g1)) + tail_g,
                _mm512_reduce_add_ps(_mm512_add_ps(acc_u0, acc_u1)) + tail_u, limit));
    }
}

// -------------------------------------------------------------------------------------------------
// Wave 16: Zen 5 AVX-512BW + AVX-512VNNI 512-bit ZMM NVFP4 kernels (ny=1..8 + fused up+gate+SwiGLU)
// 1 block_nvfp4 (64 elems, 4x16 UE4M3 sub-blocks, 36 B) = exactly 1 512-bit ZMM register.
// Matches ggml_vec_dot_nvfp4_q8_0 bit-exact per sub-block (ue4m3[d[s]] * dy_{s/2} * vpdpbusd).
// -------------------------------------------------------------------------------------------------
static constexpr std::array<float, 256> make_ue4m3_lut() {
    std::array<float, 256> t{};
    for (int i = 0; i < 256; ++i) {
        if (i == 0 || i == 0x7F) {
            t[i] = 0.0f;
            continue;
        }
        const int exp = (i >> 3) & 0xF;
        const int man = i & 0x7;
        if (exp == 0) {
            t[i] = (float) man * (1.0f / 1024.0f);
        } else {
            const float m = 1.0f + (float) man * 0.125f;
            const int e = exp - 8;
            float p2 = 1.0f;
            if (e > 0) {
                for (int k = 0; k < e; ++k) p2 *= 2.0f;
            } else if (e < 0) {
                for (int k = 0; k < -e; ++k) p2 *= 0.5f;
            }
            t[i] = m * p2;
        }
    }
    return t;
}
static constexpr std::array<float, 256> k_ue4m3_lut = make_ue4m3_lut();
static_assert(k_ue4m3_lut[0x00] == 0.0f,       "ue4m3[0x00]");
static_assert(k_ue4m3_lut[0x01] == 0x1p-10f,   "ue4m3[0x01]");
static_assert(k_ue4m3_lut[0x07] == 7*0x1p-10f, "ue4m3[0x07]");
static_assert(k_ue4m3_lut[0x08] == 0x1p-7f,    "ue4m3[0x08]");
static_assert(k_ue4m3_lut[0x38] == 0.5f,       "ue4m3[0x38]");
static_assert(k_ue4m3_lut[0x40] == 1.0f,       "ue4m3[0x40]");
static_assert(k_ue4m3_lut[0x7E] == 224.0f,     "ue4m3[0x7E]");
static_assert(k_ue4m3_lut[0x7F] == 0.0f,       "ue4m3[0x7F]");
static_assert(k_ue4m3_lut[0xFF] == 240.0f,     "ue4m3[0xFF]");

static inline void iqk_nvfp4_unpack_imm50(
        const block_nvfp4 * blk, const __m512i z_m0f, const __m512i z_mag_lut,
        const __m512i z_sign8, __m512i & mag, __mmask64 & neg) {
    const __m128i q01   = _mm_loadu_si128((const __m128i *) (blk->qs +  0));
    const __m128i q23   = _mm_loadu_si128((const __m128i *) (blk->qs + 16));
    const __m512i q_dup = _mm512_permutex_epi64(
        _mm512_inserti32x4(_mm512_zextsi128_si512(q01), q23, 2), 0x50);
    const __m512i sh    = _mm512_mask_srli_epi16(q_dup, (__mmask32) 0xF0F0F0F0u, q_dup, 4);
    neg = _mm512_test_epi8_mask(sh, z_sign8);
    mag = _mm512_shuffle_epi8(z_mag_lut, _mm512_and_si512(sh, z_m0f));
}

static inline __m128 iqk_nvfp4_wscale4(const uint8_t d[4]) {
    const __m128 w01 = _mm_unpacklo_ps(_mm_load_ss(&k_ue4m3_lut[d[0]]), _mm_load_ss(&k_ue4m3_lut[d[1]]));
    const __m128 w23 = _mm_unpacklo_ps(_mm_load_ss(&k_ue4m3_lut[d[2]]), _mm_load_ss(&k_ue4m3_lut[d[3]]));
    return _mm_movelh_ps(w01, w23);
}

static inline __m512 iqk_nvfp4_wscale16(const uint8_t d[4], const __m512i z_s4_idx) {
    return _mm512_permutexvar_ps(z_s4_idx, _mm512_castps128_ps512(iqk_nvfp4_wscale4(d)));
}

static IQK_Q8_ZMM_NOINLINE void mul_mat_nvfp4_q8_2H_zmm_ny1(
        int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    if (nrc_x <= 0) return;
    const int nb  = n / QK_NVFP4; // 64 elems per block_nvfp4
    const int nb4 = nb / 2;       // 128 elems per block_q8_2_x4
    const block_q8_2_x4 * y4 = (const block_q8_2_x4 *) info.src1_row(0);
    const block_q8_2    * qy = (const block_q8_2    *) y4;

    const __m512i z_m0f     = _mm512_set1_epi8(0x0f);
    const __m512i z_mag_lut = load_mxfp4_mag_values_512();
    const __m512i z_sign8   = _mm512_set1_epi8(0x08);
    const __m512i z_zero    = _mm512_setzero_si512();
    const __m512i z_s4_idx  = _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);

    const bool has_tail = (2 * nb4 < nb);
    __m512i tail_ay = z_zero;
    __m128  tail_dy4 = _mm_setzero_ps();
    if (has_tail) {
        const int ib_q = 4 * nb4;
        tail_ay = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) qy[ib_q + 0].qs)),
            _mm256_loadu_si256((const __m256i *) qy[ib_q + 1].qs), 1);
        const float dy0 = GGML_FP16_TO_FP32(qy[ib_q + 0].d);
        const float dy1 = GGML_FP16_TO_FP32(qy[ib_q + 1].d);
        tail_dy4 = _mm_set_ps(dy1, dy1, dy0, dy0);
    }

    for (int ix = 0; ix < nrc_x; ++ix) {
        const block_nvfp4 * x = (const block_nvfp4 *) ((const char *) vx + (size_t) ix * bx);
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        for (int i4 = 0; i4 < nb4; ++i4) {
            const int b0 = 2 * i4;
            if (b0 + 8 < nb) {
                _mm_prefetch((const char *) (x + b0 + 8), _MM_HINT_T0);
            }
            const __m128  da128 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) y4[i4].d));
            const __m512i ay0   = _mm512_loadu_si512((const __m512i *) (y4[i4].qs +  0));
            const __m512i ay1   = _mm512_loadu_si512((const __m512i *) (y4[i4].qs + 64));

            __m512i   mag0, mag1;
            __mmask64 neg0, neg1;
            iqk_nvfp4_unpack_imm50(x + b0 + 0, z_m0f, z_mag_lut, z_sign8, mag0, neg0);
            const __m512i d0 = _mm512_dpbusd_epi32(z_zero, mag0, _mm512_mask_sub_epi8(ay0, neg0, z_zero, ay0));
            const __m128  s0 = _mm_mul_ps(iqk_nvfp4_wscale4(x[b0 + 0].d), _mm_permute_ps(da128, 0x50));
            acc0 = _mm512_fmadd_ps(_mm512_permutexvar_ps(z_s4_idx, _mm512_castps128_ps512(s0)),
                                   _mm512_cvtepi32_ps(d0), acc0);

            iqk_nvfp4_unpack_imm50(x + b0 + 1, z_m0f, z_mag_lut, z_sign8, mag1, neg1);
            const __m512i d1 = _mm512_dpbusd_epi32(z_zero, mag1, _mm512_mask_sub_epi8(ay1, neg1, z_zero, ay1));
            const __m128  s1 = _mm_mul_ps(iqk_nvfp4_wscale4(x[b0 + 1].d), _mm_permute_ps(da128, 0xFA));
            acc1 = _mm512_fmadd_ps(_mm512_permutexvar_ps(z_s4_idx, _mm512_castps128_ps512(s1)),
                                   _mm512_cvtepi32_ps(d1), acc1);
        }
        if (has_tail) {
            const int bt = 2 * nb4;
            __m512i   magt;
            __mmask64 negt;
            iqk_nvfp4_unpack_imm50(x + bt, z_m0f, z_mag_lut, z_sign8, magt, negt);
            const __m512i dt = _mm512_dpbusd_epi32(z_zero, magt, _mm512_mask_sub_epi8(tail_ay, negt, z_zero, tail_ay));
            const __m128  st = _mm_mul_ps(iqk_nvfp4_wscale4(x[bt].d), tail_dy4);
            acc0 = _mm512_fmadd_ps(_mm512_permutexvar_ps(z_s4_idx, _mm512_castps128_ps512(st)),
                                   _mm512_cvtepi32_ps(dt), acc0);
        }
        info.store(ix, 0, _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1)));
    }
}

template <int nrc_y>
static IQK_Q8_ZMM_NOINLINE void mul_mat_nvfp4_q8_2H_zmm_nyN(
        int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    static_assert(nrc_y >= 2 && nrc_y <= 8, "mul_mat_nvfp4_q8_2H_zmm_nyN expects nrc_y in 2..8");
    if (nrc_x <= 0) return;
    constexpr int R_ROWS = (nrc_y <= 6) ? 2 : 1;

    Q8<nrc_y, block_q8_2_x4> q8(info);
    const int nb  = n / QK_NVFP4;
    const int nb4 = nb / 2;
    const bool has_tail = (2 * nb4 < nb);

    const __m512i z_m0f     = _mm512_set1_epi8(0x0f);
    const __m512i z_mag_lut = load_mxfp4_mag_values_512();
    const __m512i z_sign8   = _mm512_set1_epi8(0x08);
    const __m512i z_zero    = _mm512_setzero_si512();
    const __m512i z_s4_idx  = _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);

    int ix = 0;
    for (; ix + R_ROWS - 1 < nrc_x; ix += R_ROWS) {
        const block_nvfp4 * x[R_ROWS];
        __m512 acc[R_ROWS][nrc_y];
        for (int r = 0; r < R_ROWS; ++r) {
            x[r] = (const block_nvfp4 *) ((const char *) vx + (size_t) (ix + r) * bx);
            for (int iy = 0; iy < nrc_y; ++iy) {
                acc[r][iy] = _mm512_setzero_ps();
            }
        }
        for (int i4 = 0; i4 < nb4; ++i4) {
            const int b0 = 2 * i4;
            if (b0 + 8 < nb) {
                for (int r = 0; r < R_ROWS; ++r) {
                    _mm_prefetch((const char *) (x[r] + b0 + 8), _MM_HINT_T0);
                }
            }
            alignas(16) float da_f[nrc_y][4];
            for (int iy = 0; iy < nrc_y; ++iy) {
                _mm_store_ps(da_f[iy], _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) q8.y[iy][i4].d)));
            }
            for (int h = 0; h < 2; ++h) {
                const int qs_off = h * 64;
                __m512 vda[nrc_y];
                for (int iy = 0; iy < nrc_y; ++iy) {
                    vda[iy] = iqk_mxfp4_vda_pair(da_f[iy] + 2 * h);
                }
                if constexpr (nrc_y <= 3) {
                    __m512i ay[nrc_y], ay_neg[nrc_y];
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        ay[iy]     = _mm512_loadu_si512((const __m512i *) (q8.y[iy][i4].qs + qs_off));
                        ay_neg[iy] = _mm512_sub_epi8(z_zero, ay[iy]);
                    }
                    for (int r = 0; r < R_ROWS; ++r) {
                        __m512i   mag;
                        __mmask64 neg;
                        iqk_nvfp4_unpack_imm50(x[r] + b0 + h, z_m0f, z_mag_lut, z_sign8, mag, neg);
                        const __m512 vw = iqk_nvfp4_wscale16(x[r][b0 + h].d, z_s4_idx);
                        for (int iy = 0; iy < nrc_y; ++iy) {
                            const __m512i d = _mm512_dpbusd_epi32(z_zero, mag, _mm512_mask_blend_epi8(neg, ay[iy], ay_neg[iy]));
                            acc[r][iy] = _mm512_fmadd_ps(_mm512_mul_ps(vw, vda[iy]), _mm512_cvtepi32_ps(d), acc[r][iy]);
                        }
                    }
                } else if constexpr (nrc_y <= 5) {
                    __m512i ay[nrc_y];
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        ay[iy] = _mm512_loadu_si512((const __m512i *) (q8.y[iy][i4].qs + qs_off));
                    }
                    for (int r = 0; r < R_ROWS; ++r) {
                        __m512i   mag;
                        __mmask64 neg;
                        iqk_nvfp4_unpack_imm50(x[r] + b0 + h, z_m0f, z_mag_lut, z_sign8, mag, neg);
                        const __m512 vw = iqk_nvfp4_wscale16(x[r][b0 + h].d, z_s4_idx);
                        for (int iy = 0; iy < nrc_y; ++iy) {
                            const __m512i d = _mm512_dpbusd_epi32(z_zero, mag, _mm512_mask_sub_epi8(ay[iy], neg, z_zero, ay[iy]));
                            acc[r][iy] = _mm512_fmadd_ps(_mm512_mul_ps(vw, vda[iy]), _mm512_cvtepi32_ps(d), acc[r][iy]);
                        }
                    }
                } else {
                    for (int r = 0; r < R_ROWS; ++r) {
                        __m512i   mag;
                        __mmask64 neg;
                        iqk_nvfp4_unpack_imm50(x[r] + b0 + h, z_m0f, z_mag_lut, z_sign8, mag, neg);
                        const __m512 vw = iqk_nvfp4_wscale16(x[r][b0 + h].d, z_s4_idx);
                        for (int iy = 0; iy < nrc_y; ++iy) {
                            const __m512i ay = _mm512_loadu_si512((const __m512i *) (q8.y[iy][i4].qs + qs_off));
                            const __m512i d  = _mm512_dpbusd_epi32(z_zero, mag, _mm512_mask_sub_epi8(ay, neg, z_zero, ay));
                            acc[r][iy] = _mm512_fmadd_ps(_mm512_mul_ps(vw, vda[iy]), _mm512_cvtepi32_ps(d), acc[r][iy]);
                        }
                    }
                }
            }
        }
        if (has_tail) {
            const int bt = 2 * nb4;
            const int ib_q = 4 * nb4;
            for (int r = 0; r < R_ROWS; ++r) {
                __m512i   mag;
                __mmask64 neg;
                iqk_nvfp4_unpack_imm50(x[r] + bt, z_m0f, z_mag_lut, z_sign8, mag, neg);
                const __m512 vw = iqk_nvfp4_wscale16(x[r][bt].d, z_s4_idx);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    const block_q8_2 * qy = (const block_q8_2 *) q8.y[iy];
                    const __m512i ay = _mm512_inserti64x4(
                        _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) qy[ib_q + 0].qs)),
                        _mm256_loadu_si256((const __m256i *) qy[ib_q + 1].qs), 1);
                    const float dy[2] = { GGML_FP16_TO_FP32(qy[ib_q + 0].d), GGML_FP16_TO_FP32(qy[ib_q + 1].d) };
                    const __m512 vda = iqk_mxfp4_vda_pair(dy);
                    const __m512i d  = _mm512_dpbusd_epi32(z_zero, mag, _mm512_mask_sub_epi8(ay, neg, z_zero, ay));
                    acc[r][iy] = _mm512_fmadd_ps(_mm512_mul_ps(vw, vda), _mm512_cvtepi32_ps(d), acc[r][iy]);
                }
            }
        }
        for (int r = 0; r < R_ROWS; ++r) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                info.store(ix + r, iy, _mm512_reduce_add_ps(acc[r][iy]));
            }
        }
    }
    for (; ix < nrc_x; ++ix) {
        const block_nvfp4 * x = (const block_nvfp4 *) ((const char *) vx + (size_t) ix * bx);
        __m512 acc[nrc_y];
        for (int iy = 0; iy < nrc_y; ++iy) acc[iy] = _mm512_setzero_ps();
        for (int i4 = 0; i4 < nb4; ++i4) {
            const int b0 = 2 * i4;
            alignas(16) float da_f[nrc_y][4];
            for (int iy = 0; iy < nrc_y; ++iy) {
                _mm_store_ps(da_f[iy], _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) q8.y[iy][i4].d)));
            }
            for (int h = 0; h < 2; ++h) {
                const int qs_off = h * 64;
                __m512i   mag;
                __mmask64 neg;
                iqk_nvfp4_unpack_imm50(x + b0 + h, z_m0f, z_mag_lut, z_sign8, mag, neg);
                const __m512 vw = iqk_nvfp4_wscale16(x[b0 + h].d, z_s4_idx);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    const __m512  vda = iqk_mxfp4_vda_pair(da_f[iy] + 2 * h);
                    const __m512i ay  = _mm512_loadu_si512((const __m512i *) (q8.y[iy][i4].qs + qs_off));
                    const __m512i d   = _mm512_dpbusd_epi32(z_zero, mag, _mm512_mask_sub_epi8(ay, neg, z_zero, ay));
                    acc[iy] = _mm512_fmadd_ps(_mm512_mul_ps(vw, vda), _mm512_cvtepi32_ps(d), acc[iy]);
                }
            }
        }
        if (has_tail) {
            const int bt = 2 * nb4;
            const int ib_q = 4 * nb4;
            __m512i   mag;
            __mmask64 neg;
            iqk_nvfp4_unpack_imm50(x + bt, z_m0f, z_mag_lut, z_sign8, mag, neg);
            const __m512 vw = iqk_nvfp4_wscale16(x[bt].d, z_s4_idx);
            for (int iy = 0; iy < nrc_y; ++iy) {
                const block_q8_2 * qy = (const block_q8_2 *) q8.y[iy];
                const __m512i ay = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) qy[ib_q + 0].qs)),
                    _mm256_loadu_si256((const __m256i *) qy[ib_q + 1].qs), 1);
                const float dy[2] = { GGML_FP16_TO_FP32(qy[ib_q + 0].d), GGML_FP16_TO_FP32(qy[ib_q + 1].d) };
                const __m512 vda = iqk_mxfp4_vda_pair(dy);
                const __m512i d  = _mm512_dpbusd_epi32(z_zero, mag, _mm512_mask_sub_epi8(ay, neg, z_zero, ay));
                acc[iy] = _mm512_fmadd_ps(_mm512_mul_ps(vw, vda), _mm512_cvtepi32_ps(d), acc[iy]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, _mm512_reduce_add_ps(acc[iy]));
        }
    }
}

// -------------------------------------------------------------------------------------------------
// OPT-190 (Wave 44 #1): env-gated GGML_IQK_FP4_VNNI_BIAS_SEED=1 (default OFF) MXFP4/NVFP4 bias-seed path.
// Signed E2M1x2 w in {0,1,2,3,4,6,8,12,-0,-1,...,-12} is fed to vpdpbusd as the unsigned byte
// u = w + 16 (LUT {16,17,18,19,20,22,24,28,16,15,14,13,12,10,8,4}) against the UNMODIFIED Q8 bytes a.
// Each int32 lane is seeded with -16*(a0+a1+a2+a3) for its own 4 activation bytes, computed ONCE
// per activation vector per call and reused across every weight row:
//   seed + sum_k (w_k + 16) * a_k == sum_k w_k * a_k   (exact int32: every partial is bounded by
//   4*28*128 + 16*4*128 << 2^31). Removes the per-row vptestmb + masked vpsubb/blend.
// Float accumulation order, scale products and reductions mirror the default kernels exactly
// (ny=1: MXFP4 r_mode=1 acc0/acc1 split; NVFP4 acc0/acc1 split; ny>=2: single acc), so outputs
// are bit-identical for Q8 activations in [-127,127] (and correct for -128, which the sign-flip
// path would wrap).
// -------------------------------------------------------------------------------------------------
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
static inline bool iqk_fp4_vnni_bias_seed_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * s = getenv("GGML_IQK_FP4_VNNI_BIAS_SEED");
        v = (s == nullptr || strcmp(s, "0") != 0) ? 1 : 0;
        int expected = -1;
        if (cached.compare_exchange_strong(expected, v, std::memory_order_relaxed) && v) {
            fprintf(stderr, "[iqk] INFO: GGML_IQK_FP4_VNNI_BIAS_SEED=1 (OPT-190 MXFP4/NVFP4 VNNI bias seed)\n");
        }
        v = cached.load(std::memory_order_relaxed);
    }
    return v == 1;
}

static inline __m512i load_fp4_seed_lut_512() {
    static const uint8_t kvalues_fp4_u16[16] = {
        16, 17, 18, 19, 20, 22, 24, 28,
        16, 15, 14, 13, 12, 10,  8,  4,
    };
    return _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) kvalues_fp4_u16));
}

// -16 * (sum of the 4 activation bytes) per int32 lane, in the activation's own byte order.
static inline __m512i iqk_fp4_seed512(__m512i ay, __m512i z_c16) {
    const __m512i z = _mm512_setzero_si512();
    return _mm512_sub_epi32(z, _mm512_dpbusd_epi32(z, z_c16, ay));
}
static inline __m256i iqk_fp4_seed256(__m256i ay, __m256i c16) {
    const __m256i z = _mm256_setzero_si256();
    return _mm256_sub_epi32(z, _mm256_dpbusd_epi32(z, c16, ay));
}

// Per-thread seed scratch: n/4 int32 per activation row (64-byte aligned).
static inline int32_t * iqk_fp4_seed_scratch(size_t n_i32) {
    thread_local std::vector<int32_t> buf;
    if (buf.size() < n_i32 + 16) buf.resize(n_i32 + 16);
    return (int32_t *) (((uintptr_t) buf.data() + 63) & ~(uintptr_t) 63);
}

static inline __m512i iqk_mxfp4_unpack2_u16(const block_mxfp4 * blk, const __m512i z_m0f, const __m512i z_lut) {
    const __m256i q0  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) blk[0].qs));
    const __m256i q1  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) blk[1].qs));
    const __m512i q01 = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
    const __m512i sh  = _mm512_mask_srli_epi16(q01, (__mmask32) 0xFF00FF00u, q01, 4);
    return _mm512_shuffle_epi8(z_lut, _mm512_and_si512(sh, z_m0f));
}
static inline __m256i iqk_mxfp4_unpack1_u16(const block_mxfp4 * blk, const __m256i m0f, const __m256i lut) {
    const __m256i q  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) blk->qs));
    const __m256i sh = _mm256_mask_srli_epi16(q, (__mmask16) 0xFF00u, q, 4);
    return _mm256_shuffle_epi8(lut, _mm256_and_si256(sh, m0f));
}
static inline __m512i iqk_nvfp4_unpack_u16(const block_nvfp4 * blk, const __m512i z_m0f, const __m512i z_lut) {
    const __m128i q01   = _mm_loadu_si128((const __m128i *) (blk->qs +  0));
    const __m128i q23   = _mm_loadu_si128((const __m128i *) (blk->qs + 16));
    const __m512i q_dup = _mm512_permutex_epi64(
        _mm512_inserti32x4(_mm512_zextsi128_si512(q01), q23, 2), 0x50);
    const __m512i sh    = _mm512_mask_srli_epi16(q_dup, (__mmask32) 0xF0F0F0F0u, q_dup, 4);
    return _mm512_shuffle_epi8(z_lut, _mm512_and_si512(sh, z_m0f));
}

// Row-block body shared by MXFP4 seed kernels. SPLIT mirrors the default ny=1 r_mode=1 kernel
// (separate acc for the h=0/h=1 halves); otherwise a single acc like the default nyN kernels.
template <int nrc_y, int R, bool SPLIT>
static inline void iqk_mxfp4_seed_rows(int nb, const void * vx, size_t bx, const DataInfo & info, int ix,
        const block_q8_2_x4 * const * yr, const int32_t * seed, size_t row_i32,
        __m512i z_m0f, __m512i z_lut) {
    const int nb4 = nb / 4;
    const block_mxfp4 * x[R];
    for (int r = 0; r < R; ++r) x[r] = (const block_mxfp4 *) ((const char *) vx + (size_t) (ix + r) * bx);
    __m512 acc[R][nrc_y], acc1[R][nrc_y];
    for (int r = 0; r < R; ++r) for (int iy = 0; iy < nrc_y; ++iy) {
        acc[r][iy] = _mm512_setzero_ps(); acc1[r][iy] = _mm512_setzero_ps();
    }
    for (int i4 = 0; i4 < nb4; ++i4) {
        const int b0 = 4 * i4;
        if constexpr (nrc_y == 1) {
            if (b0 + 16 < nb) _mm_prefetch((const char *) (x[0] + b0 + 16), _MM_HINT_T0);
        } else {
            if (b0 + 12 < nb) for (int r = 0; r < R; ++r) _mm_prefetch((const char *) (x[r] + b0 + 12), _MM_HINT_T0);
        }
        alignas(16) float da_f[nrc_y][4];
        for (int iy = 0; iy < nrc_y; ++iy) {
            _mm_store_ps(da_f[iy], _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) yr[iy][i4].d)));
        }
        for (int h = 0; h < 2; ++h) {
            const int blk_off = 2 * h;
            __m512 vda[nrc_y];
            for (int iy = 0; iy < nrc_y; ++iy) vda[iy] = iqk_mxfp4_vda_pair(da_f[iy] + blk_off);
            for (int r = 0; r < R; ++r) {
                const __m512i u  = iqk_mxfp4_unpack2_u16(x[r] + b0 + blk_off, z_m0f, z_lut);
                const __m512  vw = iqk_mxfp4_wscale2(x[r][b0 + blk_off + 0].e, x[r][b0 + blk_off + 1].e);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    const __m512i ay = _mm512_loadu_si512((const __m512i *) (yr[iy][i4].qs + 64 * h));
                    const __m512i s  = _mm512_loadu_si512((const __m512i *) (seed + iy * row_i32 + 32 * i4 + 16 * h));
                    const __m512  f  = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(s, u, ay));
                    if (SPLIT && h == 1) acc1[r][iy] = _mm512_fmadd_ps(_mm512_mul_ps(vw, vda[iy]), f, acc1[r][iy]);
                    else                 acc[r][iy]  = _mm512_fmadd_ps(_mm512_mul_ps(vw, vda[iy]), f, acc[r][iy]);
                }
            }
        }
    }
    const __m256i m0f_256 = _mm512_castsi512_si256(z_m0f);
    const __m256i lut_256 = _mm512_castsi512_si256(z_lut);
    float tail_sum[R][nrc_y] = {};
    for (int ib = 4 * nb4; ib < nb; ++ib) {
        for (int r = 0; r < R; ++r) {
            const __m256i u = iqk_mxfp4_unpack1_u16(x[r] + ib, m0f_256, lut_256);
            const float   w = k_e8m0_half_lut[x[r][ib].e];
            for (int iy = 0; iy < nrc_y; ++iy) {
                const block_q8_2 * qy = (const block_q8_2 *) yr[iy];
                const float   da = GGML_FP16_TO_FP32(qy[ib].d);
                const __m256i ay = _mm256_loadu_si256((const __m256i *) qy[ib].qs);
                const __m256i s  = _mm256_loadu_si256((const __m256i *) (seed + iy * row_i32 + 8 * ib));
                tail_sum[r][iy] += w * da * (float) hsum_i32_8(_mm256_dpbusd_epi32(s, u, ay));
            }
        }
    }
    for (int r = 0; r < R; ++r) for (int iy = 0; iy < nrc_y; ++iy) {
        if constexpr (SPLIT) info.store(ix + r, iy, _mm512_reduce_add_ps(_mm512_add_ps(acc[r][iy], acc1[r][iy])) + tail_sum[r][iy]);
        else                 info.store(ix + r, iy, _mm512_reduce_add_ps(acc[r][iy]) + tail_sum[r][iy]);
    }
}

template <int nrc_y>
static IQK_Q8_ZMM_NOINLINE void mul_mat_mxfp4_q8_2H_zmm_seed(
        int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    static_assert(nrc_y >= 1 && nrc_y <= 8, "nrc_y in 1..8");
    if (nrc_x <= 0) return;
    constexpr int R_ROWS = (nrc_y == 1) ? 1 : (nrc_y <= 6 ? 2 : 1);
    const int nb  = n / QK_MXFP4;
    const int nb4 = nb / 4;
    const size_t row_i32 = (((size_t) nb * 8) + 15) & ~(size_t) 15;  // one int32 per 4 activation bytes
    const block_q8_2_x4 * yr[nrc_y];
    for (int iy = 0; iy < nrc_y; ++iy) yr[iy] = (const block_q8_2_x4 *) info.src1_row(iy);
    const __m512i z_m0f = _mm512_set1_epi8(0x0f);
    const __m512i z_lut = load_fp4_seed_lut_512();
    const __m512i z_c16 = _mm512_set1_epi8(16);

    int32_t * seed = iqk_fp4_seed_scratch(row_i32 * nrc_y);
    for (int iy = 0; iy < nrc_y; ++iy) {
        int32_t * sy = seed + iy * row_i32;
        for (int i4 = 0; i4 < nb4; ++i4) {
            _mm512_storeu_si512((__m512i *) (sy + 32 * i4 +  0), iqk_fp4_seed512(_mm512_loadu_si512((const __m512i *) (yr[iy][i4].qs +  0)), z_c16));
            _mm512_storeu_si512((__m512i *) (sy + 32 * i4 + 16), iqk_fp4_seed512(_mm512_loadu_si512((const __m512i *) (yr[iy][i4].qs + 64)), z_c16));
        }
        const block_q8_2 * qy = (const block_q8_2 *) yr[iy];
        for (int ib = 4 * nb4; ib < nb; ++ib) {
            _mm256_storeu_si256((__m256i *) (sy + 8 * ib),
                    iqk_fp4_seed256(_mm256_loadu_si256((const __m256i *) qy[ib].qs), _mm512_castsi512_si256(z_c16)));
        }
    }
    int ix = 0;
    for (; ix + (R_ROWS - 1) < nrc_x; ix += R_ROWS) {
        iqk_mxfp4_seed_rows<nrc_y, R_ROWS, nrc_y == 1>(nb, vx, bx, info, ix, yr, seed, row_i32, z_m0f, z_lut);
    }
    for (; ix < nrc_x; ++ix) {
        iqk_mxfp4_seed_rows<nrc_y, 1, nrc_y == 1>(nb, vx, bx, info, ix, yr, seed, row_i32, z_m0f, z_lut);
    }
}

// NVFP4: 1 block (64 elems) == 1 ZMM. Seeds: [i4][h] ZMM, then one ZMM for the K%128==64 tail.
template <int nrc_y, int R, bool SPLIT>
static inline void iqk_nvfp4_seed_rows(int nb, const void * vx, size_t bx, const DataInfo & info, int ix,
        const block_q8_2_x4 * const * yr, const int32_t * seed, size_t row_i32,
        __m512i z_m0f, __m512i z_lut, __m512i z_s4_idx) {
    const int nb4 = nb / 2;
    const block_nvfp4 * x[R];
    for (int r = 0; r < R; ++r) x[r] = (const block_nvfp4 *) ((const char *) vx + (size_t) (ix + r) * bx);
    __m512 acc[R][nrc_y], acc1[R][nrc_y];
    for (int r = 0; r < R; ++r) for (int iy = 0; iy < nrc_y; ++iy) {
        acc[r][iy] = _mm512_setzero_ps(); acc1[r][iy] = _mm512_setzero_ps();
    }
    for (int i4 = 0; i4 < nb4; ++i4) {
        const int b0 = 2 * i4;
        if (b0 + 8 < nb) for (int r = 0; r < R; ++r) _mm_prefetch((const char *) (x[r] + b0 + 8), _MM_HINT_T0);
        alignas(16) float da_f[nrc_y][4];
        for (int iy = 0; iy < nrc_y; ++iy) {
            _mm_store_ps(da_f[iy], _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) yr[iy][i4].d)));
        }
        for (int h = 0; h < 2; ++h) {
            __m512 vda[nrc_y];
            for (int iy = 0; iy < nrc_y; ++iy) vda[iy] = iqk_mxfp4_vda_pair(da_f[iy] + 2 * h);
            for (int r = 0; r < R; ++r) {
                const __m512i u  = iqk_nvfp4_unpack_u16(x[r] + b0 + h, z_m0f, z_lut);
                const __m512  vw = iqk_nvfp4_wscale16(x[r][b0 + h].d, z_s4_idx);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    const __m512i ay = _mm512_loadu_si512((const __m512i *) (yr[iy][i4].qs + 64 * h));
                    const __m512i s  = _mm512_loadu_si512((const __m512i *) (seed + iy * row_i32 + 32 * i4 + 16 * h));
                    const __m512  f  = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(s, u, ay));
                    if (SPLIT && h == 1) acc1[r][iy] = _mm512_fmadd_ps(_mm512_mul_ps(vw, vda[iy]), f, acc1[r][iy]);
                    else                 acc[r][iy]  = _mm512_fmadd_ps(_mm512_mul_ps(vw, vda[iy]), f, acc[r][iy]);
                }
            }
        }
    }
    if (2 * nb4 < nb) {
        const int bt = 2 * nb4, ib_q = 4 * nb4;
        for (int r = 0; r < R; ++r) {
            const __m512i u  = iqk_nvfp4_unpack_u16(x[r] + bt, z_m0f, z_lut);
            const __m512  vw = iqk_nvfp4_wscale16(x[r][bt].d, z_s4_idx);
            for (int iy = 0; iy < nrc_y; ++iy) {
                const block_q8_2 * qy = (const block_q8_2 *) yr[iy];
                const __m512i ay = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) qy[ib_q + 0].qs)),
                    _mm256_loadu_si256((const __m256i *) qy[ib_q + 1].qs), 1);
                const float dy[2] = { GGML_FP16_TO_FP32(qy[ib_q + 0].d), GGML_FP16_TO_FP32(qy[ib_q + 1].d) };
                const __m512i s = _mm512_loadu_si512((const __m512i *) (seed + iy * row_i32 + 32 * nb4));
                acc[r][iy] = _mm512_fmadd_ps(_mm512_mul_ps(vw, iqk_mxfp4_vda_pair(dy)),
                                             _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(s, u, ay)), acc[r][iy]);
            }
        }
    }
    for (int r = 0; r < R; ++r) for (int iy = 0; iy < nrc_y; ++iy) {
        if constexpr (SPLIT) info.store(ix + r, iy, _mm512_reduce_add_ps(_mm512_add_ps(acc[r][iy], acc1[r][iy])));
        else                 info.store(ix + r, iy, _mm512_reduce_add_ps(acc[r][iy]));
    }
}

template <int nrc_y>
static IQK_Q8_ZMM_NOINLINE void mul_mat_nvfp4_q8_2H_zmm_seed(
        int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    static_assert(nrc_y >= 1 && nrc_y <= 8, "nrc_y in 1..8");
    if (nrc_x <= 0) return;
    constexpr int R_ROWS = (nrc_y == 1) ? 1 : (nrc_y <= 6 ? 2 : 1);
    const int nb  = n / QK_NVFP4;
    const int nb4 = nb / 2;
    const size_t row_i32 = (((size_t) nb * 16) + 15) & ~(size_t) 15;  // 64B-padded
    const block_q8_2_x4 * yr[nrc_y];
    for (int iy = 0; iy < nrc_y; ++iy) yr[iy] = (const block_q8_2_x4 *) info.src1_row(iy);
    const __m512i z_m0f    = _mm512_set1_epi8(0x0f);
    const __m512i z_lut    = load_fp4_seed_lut_512();
    const __m512i z_c16    = _mm512_set1_epi8(16);
    const __m512i z_s4_idx = _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);

    int32_t * seed = iqk_fp4_seed_scratch(row_i32 * nrc_y);
    for (int iy = 0; iy < nrc_y; ++iy) {
        int32_t * sy = seed + iy * row_i32;
        for (int i4 = 0; i4 < nb4; ++i4) {
            _mm512_storeu_si512((__m512i *) (sy + 32 * i4 +  0), iqk_fp4_seed512(_mm512_loadu_si512((const __m512i *) (yr[iy][i4].qs +  0)), z_c16));
            _mm512_storeu_si512((__m512i *) (sy + 32 * i4 + 16), iqk_fp4_seed512(_mm512_loadu_si512((const __m512i *) (yr[iy][i4].qs + 64)), z_c16));
        }
        if (2 * nb4 < nb) {
            const block_q8_2 * qy = (const block_q8_2 *) yr[iy];
            const int ib_q = 4 * nb4;
            const __m512i ay = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) qy[ib_q + 0].qs)),
                _mm256_loadu_si256((const __m256i *) qy[ib_q + 1].qs), 1);
            _mm512_storeu_si512((__m512i *) (sy + 32 * nb4), iqk_fp4_seed512(ay, z_c16));
        }
    }
    int ix = 0;
    for (; ix + (R_ROWS - 1) < nrc_x; ix += R_ROWS) {
        iqk_nvfp4_seed_rows<nrc_y, R_ROWS, nrc_y == 1>(nb, vx, bx, info, ix, yr, seed, row_i32, z_m0f, z_lut, z_s4_idx);
    }
    for (; ix < nrc_x; ++ix) {
        iqk_nvfp4_seed_rows<nrc_y, 1, nrc_y == 1>(nb, vx, bx, info, ix, yr, seed, row_i32, z_m0f, z_lut, z_s4_idx);
    }
}
#endif // __AVX512F__ && __AVX512BW__ && __AVX512VNNI__

static IQK_Q8_ZMM_NOINLINE void mul_mat_nvfp4_q8_2H_zmm_up_gate_ny1(
        int n, const void * vx_up, const void * vx_gate, size_t bx,
        const DataInfo& info, int nrc_x, float limit) {
    if (nrc_x <= 0) return;
    const int nb  = n / QK_NVFP4;
    const int nb4 = nb / 2;
    const block_q8_2_x4 * y4 = (const block_q8_2_x4 *) info.src1_row(0);
    const block_q8_2    * qy = (const block_q8_2    *) y4;

    const __m512i z_m0f     = _mm512_set1_epi8(0x0f);
    const __m512i z_mag_lut = load_mxfp4_mag_values_512();
    const __m512i z_sign8   = _mm512_set1_epi8(0x08);
    const __m512i z_zero    = _mm512_setzero_si512();
    const __m512i z_s4_idx  = _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);

    const bool has_tail = (2 * nb4 < nb);
    __m512i tail_ay = z_zero;
    __m128  tail_dy4 = _mm_setzero_ps();
    if (has_tail) {
        const int ib_q = 4 * nb4;
        tail_ay = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) qy[ib_q + 0].qs)),
            _mm256_loadu_si256((const __m256i *) qy[ib_q + 1].qs), 1);
        const float dy0 = GGML_FP16_TO_FP32(qy[ib_q + 0].d);
        const float dy1 = GGML_FP16_TO_FP32(qy[ib_q + 1].d);
        tail_dy4 = _mm_set_ps(dy1, dy1, dy0, dy0);
    }

    auto dot_row = [&](const block_nvfp4 * x) -> float {
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        for (int i4 = 0; i4 < nb4; ++i4) {
            const int b0 = 2 * i4;
            if (b0 + 8 < nb) _mm_prefetch((const char *) (x + b0 + 8), _MM_HINT_T0);
            const __m128  da128 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) y4[i4].d));
            const __m512i ay0   = _mm512_loadu_si512((const __m512i *) (y4[i4].qs +  0));
            const __m512i ay1   = _mm512_loadu_si512((const __m512i *) (y4[i4].qs + 64));
            __m512i mag0, mag1;
            __mmask64 neg0, neg1;
            iqk_nvfp4_unpack_imm50(x + b0 + 0, z_m0f, z_mag_lut, z_sign8, mag0, neg0);
            const __m512i d0 = _mm512_dpbusd_epi32(z_zero, mag0, _mm512_mask_sub_epi8(ay0, neg0, z_zero, ay0));
            const __m128  s0 = _mm_mul_ps(iqk_nvfp4_wscale4(x[b0 + 0].d), _mm_permute_ps(da128, 0x50));
            acc0 = _mm512_fmadd_ps(_mm512_permutexvar_ps(z_s4_idx, _mm512_castps128_ps512(s0)), _mm512_cvtepi32_ps(d0), acc0);
            iqk_nvfp4_unpack_imm50(x + b0 + 1, z_m0f, z_mag_lut, z_sign8, mag1, neg1);
            const __m512i d1 = _mm512_dpbusd_epi32(z_zero, mag1, _mm512_mask_sub_epi8(ay1, neg1, z_zero, ay1));
            const __m128  s1 = _mm_mul_ps(iqk_nvfp4_wscale4(x[b0 + 1].d), _mm_permute_ps(da128, 0xFA));
            acc1 = _mm512_fmadd_ps(_mm512_permutexvar_ps(z_s4_idx, _mm512_castps128_ps512(s1)), _mm512_cvtepi32_ps(d1), acc1);
        }
        if (has_tail) {
            const int bt = 2 * nb4;
            __m512i magt;
            __mmask64 negt;
            iqk_nvfp4_unpack_imm50(x + bt, z_m0f, z_mag_lut, z_sign8, magt, negt);
            const __m512i dt = _mm512_dpbusd_epi32(z_zero, magt, _mm512_mask_sub_epi8(tail_ay, negt, z_zero, tail_ay));
            const __m128  st = _mm_mul_ps(iqk_nvfp4_wscale4(x[bt].d), tail_dy4);
            acc0 = _mm512_fmadd_ps(_mm512_permutexvar_ps(z_s4_idx, _mm512_castps128_ps512(st)), _mm512_cvtepi32_ps(dt), acc0);
        }
        return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    };

    constexpr int TILE_R = 16;
    int ix = 0;
    for (; ix + TILE_R - 1 < nrc_x; ix += TILE_R) {
        alignas(64) float g_buf[TILE_R];
        alignas(64) float u_buf[TILE_R];
        for (int r = 0; r < TILE_R; ++r) {
            g_buf[r] = dot_row((const block_nvfp4 *) ((const char *) vx_gate + (size_t) (ix + r) * bx));
        }
        for (int r = 0; r < TILE_R; ++r) {
            u_buf[r] = dot_row((const block_nvfp4 *) ((const char *) vx_up + (size_t) (ix + r) * bx));
        }
        __m512 vg = _mm512_load_ps(g_buf);
        __m512 vu = _mm512_load_ps(u_buf);
        if (limit > 1e-6f) {
            const __m512 vlim  = _mm512_set1_ps(limit);
            const __m512 vnlim = _mm512_set1_ps(-limit);
            vg = _mm512_min_ps(vg, vlim);
            vu = _mm512_max_ps(vnlim, _mm512_min_ps(vu, vlim));
        }
        _mm512_store_ps(g_buf, _mm512_mul_ps(v_silu(vg), vu));
        for (int r = 0; r < TILE_R; ++r) {
            info.store(ix + r, 0, g_buf[r]);
        }
    }
    for (; ix < nrc_x; ++ix) {
        const float g = dot_row((const block_nvfp4 *) ((const char *) vx_gate + (size_t) ix * bx));
        const float u = dot_row((const block_nvfp4 *) ((const char *) vx_up   + (size_t) ix * bx));
        info.store(ix, 0, iqk_mxfp4_clamp_swiglu_1(g, u, limit));
    }
}

template <int nrc_y>
static IQK_Q8_ZMM_NOINLINE void mul_mat_nvfp4_q8_2H_zmm_up_gate_nyN(
        int n, const void * vx_up, const void * vx_gate, size_t bx,
        const DataInfo& info, int nrc_x, float limit) {
    static_assert(nrc_y >= 2 && nrc_y <= 8, "mul_mat_nvfp4_q8_2H_zmm_up_gate_nyN expects nrc_y in 2..8");
    if (nrc_x <= 0) return;
    constexpr int R_ROWS = (nrc_y <= 4) ? 2 : 1;

    Q8<nrc_y, block_q8_2_x4> q8(info);
    const int nb  = n / QK_NVFP4;
    const int nb4 = nb / 2;
    const bool has_tail = (2 * nb4 < nb);

    const __m512i z_m0f     = _mm512_set1_epi8(0x0f);
    const __m512i z_mag_lut = load_mxfp4_mag_values_512();
    const __m512i z_sign8   = _mm512_set1_epi8(0x08);
    const __m512i z_zero    = _mm512_setzero_si512();
    const __m512i z_s4_idx  = _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);

    int ix = 0;
    for (; ix + R_ROWS - 1 < nrc_x; ix += R_ROWS) {
        const block_nvfp4 * xg[R_ROWS], * xu[R_ROWS];
        __m512 acc_g[R_ROWS][nrc_y], acc_u[R_ROWS][nrc_y];
        for (int r = 0; r < R_ROWS; ++r) {
            xg[r] = (const block_nvfp4 *) ((const char *) vx_gate + (size_t) (ix + r) * bx);
            xu[r] = (const block_nvfp4 *) ((const char *) vx_up   + (size_t) (ix + r) * bx);
            for (int iy = 0; iy < nrc_y; ++iy) {
                acc_g[r][iy] = _mm512_setzero_ps();
                acc_u[r][iy] = _mm512_setzero_ps();
            }
        }
        for (int i4 = 0; i4 < nb4; ++i4) {
            const int b0 = 2 * i4;
            if (b0 + 8 < nb) {
                for (int r = 0; r < R_ROWS; ++r) {
                    _mm_prefetch((const char *) (xg[r] + b0 + 8), _MM_HINT_T0);
                    _mm_prefetch((const char *) (xu[r] + b0 + 8), _MM_HINT_T0);
                }
            }
            alignas(16) float da_f[nrc_y][4];
            for (int iy = 0; iy < nrc_y; ++iy) {
                _mm_store_ps(da_f[iy], _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) q8.y[iy][i4].d)));
            }
            for (int h = 0; h < 2; ++h) {
                const int qs_off = h * 64;
                for (int r = 0; r < R_ROWS; ++r) {
                    __m512i mag_g, mag_u;
                    __mmask64 neg_g, neg_u;
                    iqk_nvfp4_unpack_imm50(xg[r] + b0 + h, z_m0f, z_mag_lut, z_sign8, mag_g, neg_g);
                    const __m512 vwg = iqk_nvfp4_wscale16(xg[r][b0 + h].d, z_s4_idx);
                    iqk_nvfp4_unpack_imm50(xu[r] + b0 + h, z_m0f, z_mag_lut, z_sign8, mag_u, neg_u);
                    const __m512 vwu = iqk_nvfp4_wscale16(xu[r][b0 + h].d, z_s4_idx);
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        const __m512  vda = iqk_mxfp4_vda_pair(da_f[iy] + 2 * h);
                        const __m512i ay  = _mm512_loadu_si512((const __m512i *) (q8.y[iy][i4].qs + qs_off));
                        const __m512i dg  = _mm512_dpbusd_epi32(z_zero, mag_g, _mm512_mask_sub_epi8(ay, neg_g, z_zero, ay));
                        const __m512i du  = _mm512_dpbusd_epi32(z_zero, mag_u, _mm512_mask_sub_epi8(ay, neg_u, z_zero, ay));
                        acc_g[r][iy] = _mm512_fmadd_ps(_mm512_mul_ps(vwg, vda), _mm512_cvtepi32_ps(dg), acc_g[r][iy]);
                        acc_u[r][iy] = _mm512_fmadd_ps(_mm512_mul_ps(vwu, vda), _mm512_cvtepi32_ps(du), acc_u[r][iy]);
                    }
                }
            }
        }
        if (has_tail) {
            const int bt = 2 * nb4;
            const int ib_q = 4 * nb4;
            for (int r = 0; r < R_ROWS; ++r) {
                __m512i mag_g, mag_u;
                __mmask64 neg_g, neg_u;
                iqk_nvfp4_unpack_imm50(xg[r] + bt, z_m0f, z_mag_lut, z_sign8, mag_g, neg_g);
                const __m512 vwg = iqk_nvfp4_wscale16(xg[r][bt].d, z_s4_idx);
                iqk_nvfp4_unpack_imm50(xu[r] + bt, z_m0f, z_mag_lut, z_sign8, mag_u, neg_u);
                const __m512 vwu = iqk_nvfp4_wscale16(xu[r][bt].d, z_s4_idx);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    const block_q8_2 * qy = (const block_q8_2 *) q8.y[iy];
                    const __m512i ay = _mm512_inserti64x4(
                        _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) qy[ib_q + 0].qs)),
                        _mm256_loadu_si256((const __m256i *) qy[ib_q + 1].qs), 1);
                    const float dy[2] = { GGML_FP16_TO_FP32(qy[ib_q + 0].d), GGML_FP16_TO_FP32(qy[ib_q + 1].d) };
                    const __m512 vda = iqk_mxfp4_vda_pair(dy);
                    const __m512i dg = _mm512_dpbusd_epi32(z_zero, mag_g, _mm512_mask_sub_epi8(ay, neg_g, z_zero, ay));
                    const __m512i du = _mm512_dpbusd_epi32(z_zero, mag_u, _mm512_mask_sub_epi8(ay, neg_u, z_zero, ay));
                    acc_g[r][iy] = _mm512_fmadd_ps(_mm512_mul_ps(vwg, vda), _mm512_cvtepi32_ps(dg), acc_g[r][iy]);
                    acc_u[r][iy] = _mm512_fmadd_ps(_mm512_mul_ps(vwu, vda), _mm512_cvtepi32_ps(du), acc_u[r][iy]);
                }
            }
        }
        for (int r = 0; r < R_ROWS; ++r) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                info.store(ix + r, iy, iqk_mxfp4_clamp_swiglu_1(
                    _mm512_reduce_add_ps(acc_g[r][iy]),
                    _mm512_reduce_add_ps(acc_u[r][iy]), limit));
            }
        }
    }
    for (; ix < nrc_x; ++ix) {
        const block_nvfp4 * xg = (const block_nvfp4 *) ((const char *) vx_gate + (size_t) ix * bx);
        const block_nvfp4 * xu = (const block_nvfp4 *) ((const char *) vx_up   + (size_t) ix * bx);
        __m512 acc_g[nrc_y], acc_u[nrc_y];
        for (int iy = 0; iy < nrc_y; ++iy) {
            acc_g[iy] = _mm512_setzero_ps();
            acc_u[iy] = _mm512_setzero_ps();
        }
        for (int i4 = 0; i4 < nb4; ++i4) {
            const int b0 = 2 * i4;
            alignas(16) float da_f[nrc_y][4];
            for (int iy = 0; iy < nrc_y; ++iy) {
                _mm_store_ps(da_f[iy], _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) q8.y[iy][i4].d)));
            }
            for (int h = 0; h < 2; ++h) {
                const int qs_off = h * 64;
                __m512i mag_g, mag_u;
                __mmask64 neg_g, neg_u;
                iqk_nvfp4_unpack_imm50(xg + b0 + h, z_m0f, z_mag_lut, z_sign8, mag_g, neg_g);
                const __m512 vwg = iqk_nvfp4_wscale16(xg[b0 + h].d, z_s4_idx);
                iqk_nvfp4_unpack_imm50(xu + b0 + h, z_m0f, z_mag_lut, z_sign8, mag_u, neg_u);
                const __m512 vwu = iqk_nvfp4_wscale16(xu[b0 + h].d, z_s4_idx);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    const __m512  vda = iqk_mxfp4_vda_pair(da_f[iy] + 2 * h);
                    const __m512i ay  = _mm512_loadu_si512((const __m512i *) (q8.y[iy][i4].qs + qs_off));
                    const __m512i dg  = _mm512_dpbusd_epi32(z_zero, mag_g, _mm512_mask_sub_epi8(ay, neg_g, z_zero, ay));
                    const __m512i du  = _mm512_dpbusd_epi32(z_zero, mag_u, _mm512_mask_sub_epi8(ay, neg_u, z_zero, ay));
                    acc_g[iy] = _mm512_fmadd_ps(_mm512_mul_ps(vwg, vda), _mm512_cvtepi32_ps(dg), acc_g[iy]);
                    acc_u[iy] = _mm512_fmadd_ps(_mm512_mul_ps(vwu, vda), _mm512_cvtepi32_ps(du), acc_u[iy]);
                }
            }
        }
        if (has_tail) {
            const int bt = 2 * nb4;
            const int ib_q = 4 * nb4;
            __m512i mag_g, mag_u;
            __mmask64 neg_g, neg_u;
            iqk_nvfp4_unpack_imm50(xg + bt, z_m0f, z_mag_lut, z_sign8, mag_g, neg_g);
            const __m512 vwg = iqk_nvfp4_wscale16(xg[bt].d, z_s4_idx);
            iqk_nvfp4_unpack_imm50(xu + bt, z_m0f, z_mag_lut, z_sign8, mag_u, neg_u);
            const __m512 vwu = iqk_nvfp4_wscale16(xu[bt].d, z_s4_idx);
            for (int iy = 0; iy < nrc_y; ++iy) {
                const block_q8_2 * qy = (const block_q8_2 *) q8.y[iy];
                const __m512i ay = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) qy[ib_q + 0].qs)),
                    _mm256_loadu_si256((const __m256i *) qy[ib_q + 1].qs), 1);
                const float dy[2] = { GGML_FP16_TO_FP32(qy[ib_q + 0].d), GGML_FP16_TO_FP32(qy[ib_q + 1].d) };
                const __m512 vda = iqk_mxfp4_vda_pair(dy);
                const __m512i dg = _mm512_dpbusd_epi32(z_zero, mag_g, _mm512_mask_sub_epi8(ay, neg_g, z_zero, ay));
                const __m512i du = _mm512_dpbusd_epi32(z_zero, mag_u, _mm512_mask_sub_epi8(ay, neg_u, z_zero, ay));
                acc_g[iy] = _mm512_fmadd_ps(_mm512_mul_ps(vwg, vda), _mm512_cvtepi32_ps(dg), acc_g[iy]);
                acc_u[iy] = _mm512_fmadd_ps(_mm512_mul_ps(vwu, vda), _mm512_cvtepi32_ps(du), acc_u[iy]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, iqk_mxfp4_clamp_swiglu_1(
                _mm512_reduce_add_ps(acc_g[iy]),
                _mm512_reduce_add_ps(acc_u[iy]), limit));
        }
    }
}

// -------------------------------------------------------------------------------------------------
// CPU-35G-FUSED-UPGATE-SWIGLU-QUANTS: Fused lockstep 16-row transposed W_gate + W_up + clamp +
// SwiGLU AVX-512 VNNI Q8_0 kernels (R = 1..8) over Q8_2_X4_H activations.
// Exact int32 32-element block dot accumulation matches mul_mat_q8_0_q8_2H_zmm_fused bit-for-bit,
// shares activation loads/scales/-128*sum across W_gate and W_up, converts all 16 fp16 weight
// scales in one vcvtph2ps, and applies vectorized 16-row SwiGLU directly in ZMM registers.
// -------------------------------------------------------------------------------------------------
template <int R>
static IQK_Q8_ZMM_NOINLINE void mul_mat_q8_0_q8_2H_zmm_up_gate_16row(
        int n, const void * vx_up, const void * vx_gate, size_t bx,
        const DataInfo& info, int nrc_x, float limit) {
    static_assert(R >= 1 && R <= 8, "mul_mat_q8_0_q8_2H_zmm_up_gate_16row expects R in 1..8");
    if (nrc_x <= 0) return;
    Q8<R, block_q8_2_x4> q8(info);
    const int nb  = n / QK8_0;
    const int nb4 = nb / 4;
    const __m512i off8  = _mm512_set1_epi8((char) 0x80);
    const __m256i off8h = _mm256_set1_epi8((char) 0x80);

    int ix = 0;
    for (; ix + 15 < nrc_x; ix += 16) {
        const block_q8_0 * xg16[16];
        const block_q8_0 * xu16[16];
        for (int r = 0; r < 16; ++r) {
            xg16[r] = (const block_q8_0 *) ((const char *) vx_gate + (size_t)(ix + r) * bx);
            xu16[r] = (const block_q8_0 *) ((const char *) vx_up   + (size_t)(ix + r) * bx);
        }
        alignas(64) float g_tile[R][16];
        auto run_half = [&](const block_q8_0 * const x16[16], __m512 acc[R]) {
            for (int c = 0; c < R; ++c) {
                acc[c] = _mm512_setzero_ps();
            }

#define IQK_Q8_UPGATE_STEP(IB_, DA_, COMP_, AY_) do {                                                   \
                __m512i u_[8];                                                                          \
                iqk_transpose_16x32_xor80_stage02(x16, (IB_), off8, u_);                                \
                ggml_half hd_[16];                                                                      \
                for (int r_ = 0; r_ < 16; ++r_) hd_[r_] = x16[r_][(IB_)].d;                             \
                const __m512 dw_ = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) hd_));          \
                if constexpr (R <= 6) {                                                                 \
                    __m512i iacc_lo_[R], iacc_hi_[R];                                                   \
                    for (int c_ = 0; c_ < R; ++c_) {                                                    \
                        iacc_lo_[c_] = _mm512_set1_epi32((COMP_)[c_]);                                  \
                        iacc_hi_[c_] = _mm512_setzero_si512();                                          \
                    }                                                                                   \
                    for (int p_ = 0; p_ < 4; ++p_) {                                                    \
                        const __m512i w_lo_ = _mm512_shuffle_i32x4(u_[p_], u_[p_ + 4], 0x88);           \
                        const __m512i w_hi_ = _mm512_shuffle_i32x4(u_[p_], u_[p_ + 4], 0xDD);           \
                        for (int c_ = 0; c_ < R; ++c_) {                                                \
                            const __m512i a_lo_ = _mm512_set1_epi32(iqk_load_i32_u((AY_)[c_] + 4 * p_));\
                            const __m512i a_hi_ = _mm512_set1_epi32(iqk_load_i32_u((AY_)[c_] + 4 * (p_+4)));\
                            iacc_lo_[c_] = _mm512_dpbusd_epi32(iacc_lo_[c_], w_lo_, a_lo_);             \
                            iacc_hi_[c_] = _mm512_dpbusd_epi32(iacc_hi_[c_], w_hi_, a_hi_);             \
                        }                                                                               \
                    }                                                                                   \
                    for (int c_ = 0; c_ < R; ++c_) {                                                    \
                        const __m512i sumi_ = _mm512_add_epi32(iacc_lo_[c_], iacc_hi_[c_]);             \
                        acc[c_] = _mm512_fmadd_ps(_mm512_mul_ps(dw_, _mm512_set1_ps((DA_)[c_])),        \
                                                  _mm512_cvtepi32_ps(sumi_), acc[c_]);                  \
                    }                                                                                   \
                } else {                                                                                \
                    __m512i iacc_[R];                                                                   \
                    for (int c_ = 0; c_ < R; ++c_) {                                                    \
                        iacc_[c_] = _mm512_set1_epi32((COMP_)[c_]);                                     \
                    }                                                                                   \
                    for (int p_ = 0; p_ < 4; ++p_) {                                                    \
                        const __m512i w_lo_ = _mm512_shuffle_i32x4(u_[p_], u_[p_ + 4], 0x88);           \
                        const __m512i w_hi_ = _mm512_shuffle_i32x4(u_[p_], u_[p_ + 4], 0xDD);           \
                        for (int c_ = 0; c_ < R; ++c_) {                                                \
                            const __m512i a_lo_ = _mm512_set1_epi32(iqk_load_i32_u((AY_)[c_] + 4 * p_));\
                            const __m512i a_hi_ = _mm512_set1_epi32(iqk_load_i32_u((AY_)[c_] + 4 * (p_+4)));\
                            iacc_[c_] = _mm512_dpbusd_epi32(iacc_[c_], w_lo_, a_lo_);                   \
                            iacc_[c_] = _mm512_dpbusd_epi32(iacc_[c_], w_hi_, a_hi_);                   \
                        }                                                                               \
                    }                                                                                   \
                    for (int c_ = 0; c_ < R; ++c_) {                                                    \
                        acc[c_] = _mm512_fmadd_ps(_mm512_mul_ps(dw_, _mm512_set1_ps((DA_)[c_])),        \
                                                  _mm512_cvtepi32_ps(iacc_[c_]), acc[c_]);              \
                    }                                                                                   \
                }                                                                                       \
            } while (0)

            for (int i4 = 0; i4 < nb4; ++i4) {
                float   da_4[R][4];
                int32_t comp_4[R][4];
                for (int c = 0; c < R; ++c) {
                    _mm_storeu_ps(da_4[c], _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) q8.y[c][i4].d)));
                    for (int k = 0; k < 4; ++k) {
                        comp_4[c][k] = -128 * (int32_t)(int16_t) q8.y[c][i4].d[k + 4];
                    }
                }
                for (int k = 0; k < 4; ++k) {
                    float          da_k[R];
                    int32_t        comp_k[R];
                    const int8_t * ay_k[R];
                    for (int c = 0; c < R; ++c) {
                        da_k[c]   = da_4[c][k];
                        comp_k[c] = comp_4[c][k];
                        ay_k[c]   = q8.y[c][i4].qs + 32 * k;
                    }
                    IQK_Q8_UPGATE_STEP(4 * i4 + k, da_k, comp_k, ay_k);
                }
            }
            for (int ib = 4 * nb4; ib < nb; ++ib) {
                float          da_k[R];
                int32_t        comp_k[R];
                const int8_t * ay_k[R];
                for (int c = 0; c < R; ++c) {
                    const block_q8_2 * qy = (const block_q8_2 *) q8.y[c];
                    da_k[c]   = GGML_FP16_TO_FP32(qy[ib].d);
                    comp_k[c] = -128 * (int32_t)(int16_t) qy[ib].s;
                    ay_k[c]   = qy[ib].qs;
                }
                IQK_Q8_UPGATE_STEP(ib, da_k, comp_k, ay_k);
            }
#undef IQK_Q8_UPGATE_STEP
        };

        __m512 acc_g[R];
        run_half(xg16, acc_g);
        for (int c = 0; c < R; ++c) {
            _mm512_store_ps(g_tile[c], acc_g[c]);
        }
        __m512 acc_u[R];
        run_half(xu16, acc_u);

        for (int c = 0; c < R; ++c) {
            __m512 vg = _mm512_load_ps(g_tile[c]);
            __m512 vu = acc_u[c];
            if (limit > 1e-6f) {
                const __m512 vlim  = _mm512_set1_ps(limit);
                const __m512 vnlim = _mm512_set1_ps(-limit);
                vg = _mm512_min_ps(vg, vlim);
                vu = _mm512_max_ps(vnlim, _mm512_min_ps(vu, vlim));
            }
            info.store(ix, c, _mm512_mul_ps(v_silu(vg), vu));
        }
    }

    // Remainder rows (< 16): exact int32 per-block reduction matching 16-row path.
    for (; ix < nrc_x; ++ix) {
        const block_q8_0 * xg = (const block_q8_0 *) ((const char *) vx_gate + (size_t) ix * bx);
        const block_q8_0 * xu = (const block_q8_0 *) ((const char *) vx_up   + (size_t) ix * bx);
        float sg[R] = {};
        float su[R] = {};
        for (int i4 = 0; i4 < nb4; ++i4) {
            float   da[R][4];
            int32_t comp[R][4];
            for (int c = 0; c < R; ++c) {
                _mm_storeu_ps(da[c], _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) q8.y[c][i4].d)));
                for (int k = 0; k < 4; ++k) {
                    comp[c][k] = -128 * (int32_t)(int16_t) q8.y[c][i4].d[k + 4];
                }
            }
            for (int k = 0; k < 4; ++k) {
                const int ib = 4 * i4 + k;
                const __m256i uxg = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) xg[ib].qs), off8h);
                const __m256i uxu = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) xu[ib].qs), off8h);
                const float dxg = GGML_FP16_TO_FP32(xg[ib].d);
                const float dxu = GGML_FP16_TO_FP32(xu[ib].d);
                for (int c = 0; c < R; ++c) {
                    const __m256i ay = _mm256_loadu_si256((const __m256i *) (q8.y[c][i4].qs + 32 * k));
                    const int32_t dg = hsum_i32_8(_mm256_dpbusd_epi32(_mm256_setzero_si256(), uxg, ay)) + comp[c][k];
                    const int32_t du = hsum_i32_8(_mm256_dpbusd_epi32(_mm256_setzero_si256(), uxu, ay)) + comp[c][k];
                    sg[c] += (dxg * da[c][k]) * (float) dg;
                    su[c] += (dxu * da[c][k]) * (float) du;
                }
            }
        }
        for (int ib = 4 * nb4; ib < nb; ++ib) {
            const __m256i uxg = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) xg[ib].qs), off8h);
            const __m256i uxu = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) xu[ib].qs), off8h);
            const float dxg = GGML_FP16_TO_FP32(xg[ib].d);
            const float dxu = GGML_FP16_TO_FP32(xu[ib].d);
            for (int c = 0; c < R; ++c) {
                const block_q8_2 * qy = (const block_q8_2 *) q8.y[c];
                const float da = GGML_FP16_TO_FP32(qy[ib].d);
                const int32_t comp = -128 * (int32_t)(int16_t) qy[ib].s;
                const __m256i ay = _mm256_loadu_si256((const __m256i *) qy[ib].qs);
                const int32_t dg = hsum_i32_8(_mm256_dpbusd_epi32(_mm256_setzero_si256(), uxg, ay)) + comp;
                const int32_t du = hsum_i32_8(_mm256_dpbusd_epi32(_mm256_setzero_si256(), uxu, ay)) + comp;
                sg[c] += (dxg * da) * (float) dg;
                su[c] += (dxu * da) * (float) du;
            }
        }
        alignas(64) float g16[16] = {};
        alignas(64) float u16[16] = {};
        for (int c = 0; c < R; ++c) { g16[c] = sg[c]; u16[c] = su[c]; }
        __m512 vg = _mm512_load_ps(g16);
        __m512 vu = _mm512_load_ps(u16);
        if (limit > 1e-6f) {
            const __m512 vlim  = _mm512_set1_ps(limit);
            const __m512 vnlim = _mm512_set1_ps(-limit);
            vg = _mm512_min_ps(vg, vlim);
            vu = _mm512_max_ps(vnlim, _mm512_min_ps(vu, vlim));
        }
        alignas(64) float out16[16];
        _mm512_store_ps(out16, _mm512_mul_ps(v_silu(vg), vu));
        for (int c = 0; c < R; ++c) {
            info.store(ix, c, out16[c]);
        }
    }
}

// K-paired W_gate/W_up + clamp + SwiGLU. Any nrc_x >= 1. R<=4: lockstep gate+up (2 streams/thr);
// R=5..8: sequential gate then up (1 stream/thr), acc[R] <= 8 ZMMs. No transposes.
template <int R>
static IQK_Q8_ZMM_NOINLINE void mul_mat_q8_0_q8_2H_zmm_up_gate_kpaired(
        int n, const void * vx_up, const void * vx_gate, size_t bx,
        const DataInfo& info, int nrc_x, float limit) {
    static_assert(R >= 1 && R <= 8, "mul_mat_q8_0_q8_2H_zmm_up_gate_kpaired expects R in 1..8");
    if (nrc_x <= 0) return;
    Q8<R, block_q8_2_x4> q8(info);
    const int nb  = n / QK8_0;
    const int nb4 = nb / 4;
    const __m512i off8  = _mm512_set1_epi8((char) 0x80);
    const __m256i off8h = _mm256_set1_epi8((char) 0x80);

    // NW weight rows in lockstep sharing da/seed/ay.
    auto run = [&](auto nw_tag, const block_q8_0 * const * xs, float (*out)[R]) {
        constexpr int NW = decltype(nw_tag)::value;
        __m512 acc[NW][R];
        for (int w = 0; w < NW; ++w) for (int c = 0; c < R; ++c) acc[w][c] = _mm512_setzero_ps();
        for (int i4 = 0; i4 < nb4; ++i4) {
            float da[R][4];
            __m512i seed01[R], seed23[R];
            for (int c = 0; c < R; ++c) {
                _mm_storeu_ps(da[c], _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) q8.y[c][i4].d)));
                const int32_t s0 = -16 * (int32_t)(int16_t) q8.y[c][i4].d[4];
                const int32_t s1 = -16 * (int32_t)(int16_t) q8.y[c][i4].d[5];
                const int32_t s2 = -16 * (int32_t)(int16_t) q8.y[c][i4].d[6];
                const int32_t s3 = -16 * (int32_t)(int16_t) q8.y[c][i4].d[7];
                seed01[c] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(s0)), _mm256_set1_epi32(s1), 1);
                seed23[c] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(s2)), _mm256_set1_epi32(s3), 1);
            }
            const int b0 = 4 * i4;
            for (int w = 0; w < NW; ++w) {
                const block_q8_0 * x = xs[w];
                if (b0 + 8 < nb) {
                    _mm_prefetch((const char *) (x + b0 + 8), _MM_HINT_T0);
                }
                const __m512i ux01 = _mm512_xor_si512(_mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) x[b0 + 0].qs)),
                    _mm256_loadu_si256((const __m256i *) x[b0 + 1].qs), 1), off8);
                const float dx0 = GGML_FP16_TO_FP32(x[b0 + 0].d);
                const float dx1 = GGML_FP16_TO_FP32(x[b0 + 1].d);
                const __m512i ux23 = _mm512_xor_si512(_mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) x[b0 + 2].qs)),
                    _mm256_loadu_si256((const __m256i *) x[b0 + 3].qs), 1), off8);
                const float dx2 = GGML_FP16_TO_FP32(x[b0 + 2].d);
                const float dx3 = GGML_FP16_TO_FP32(x[b0 + 3].d);
                for (int c = 0; c < R; ++c) {
                    const __m512i d01 = _mm512_dpbusd_epi32(seed01[c], ux01, _mm512_loadu_si512((const __m512i *) (q8.y[c][i4].qs + 0)));
                    const __m512 vsc01 = _mm512_insertf32x8(
                        _mm512_castps256_ps512(_mm256_set1_ps(dx0 * da[c][0])), _mm256_set1_ps(dx1 * da[c][1]), 1);
                    acc[w][c] = _mm512_fmadd_ps(vsc01, _mm512_cvtepi32_ps(d01), acc[w][c]);
                    const __m512i d23 = _mm512_dpbusd_epi32(seed23[c], ux23, _mm512_loadu_si512((const __m512i *) (q8.y[c][i4].qs + 64)));
                    const __m512 vsc23 = _mm512_insertf32x8(
                        _mm512_castps256_ps512(_mm256_set1_ps(dx2 * da[c][2])), _mm256_set1_ps(dx3 * da[c][3]), 1);
                    acc[w][c] = _mm512_fmadd_ps(vsc23, _mm512_cvtepi32_ps(d23), acc[w][c]);
                }
            }
        }
        float tail[NW][R] = {};
        for (int ib = 4 * nb4; ib < nb; ++ib) {
            for (int c = 0; c < R; ++c) {
                const block_q8_2 * qy = (const block_q8_2 *) q8.y[c];
                const float   da   = GGML_FP16_TO_FP32(qy[ib].d);
                const __m256i seed = _mm256_set1_epi32(-16 * (int32_t)(int16_t) qy[ib].s);
                const __m256i ay   = _mm256_loadu_si256((const __m256i *) qy[ib].qs);
                for (int w = 0; w < NW; ++w) {
                    const __m256i ux = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) xs[w][ib].qs), off8h);
                    const __m256i di = _mm256_dpbusd_epi32(seed, ux, ay);
                    tail[w][c] += GGML_FP16_TO_FP32(xs[w][ib].d) * da * (float) hsum_i32_8(di);
                }
            }
        }
        for (int w = 0; w < NW; ++w) for (int c = 0; c < R; ++c) out[w][c] = _mm512_reduce_add_ps(acc[w][c]) + tail[w][c];
    };

    // Tile up to TILE_R rows per 16-wide ZMM SwiGLU (16 rows @ R=1 -> 16x fewer v_silu calls).
    // 1-stream sequential gate-tile then up-tile obeys Zen 5 DDR5-5600 stream-count law (48 streams @ 48T).
    constexpr int TILE_R = 16 / R;
    static_assert(TILE_R >= 1 && TILE_R * R <= 16);

    if constexpr (R == 1) {
        if (nb <= 1024) {
            // Pre-unpack y ONCE per call: contiguous quants, FP32 scales, exact int32 -16*isum seeds.
            alignas(64) int8_t  y_qs[1024 * QK8_0];
            alignas(64) float   y_d[1024];
            alignas(64) int32_t y_seed[1024];
            for (int i4 = 0; i4 < nb4; ++i4) {
                const auto & yb = q8.y[0][i4];
                for (int k = 0; k < 4; ++k) {
                    y_d[4 * i4 + k]    = GGML_FP16_TO_FP32(yb.d[k]);
                    y_seed[4 * i4 + k] = -16 * (int32_t)(int16_t) yb.d[4 + k];
                }
                for (int k = 0; k < 4; ++k) {
                    _mm256_store_si256((__m256i *) (y_qs + (4 * i4 + k) * QK8_0),
                        _mm256_loadu_si256((const __m256i *) (yb.qs + 32 * k)));
                }
            }
            const block_q8_2 * qy = (const block_q8_2 *) q8.y[0];
            for (int ib = 4 * nb4; ib < nb; ++ib) {
                _mm256_store_si256((__m256i *) (y_qs + ib * QK8_0), _mm256_loadu_si256((const __m256i *) qy[ib].qs));
                y_d[ib]    = GGML_FP16_TO_FP32(qy[ib].d);
                y_seed[ib] = -16 * (int32_t)(int16_t) qy[ib].s;
            }

            auto dot1 = [&](const block_q8_0 * x) -> float {
                __m512 acc0 = _mm512_setzero_ps();
                __m512 acc1 = _mm512_setzero_ps();
                int ib = 0;
                for (; ib + 3 < nb; ib += 4) {
                    if (ib + 16 < nb) {
                        _mm_prefetch((const char *) (x + ib + 16), _MM_HINT_T0);
                        _mm_prefetch((const char *) (x + ib + 18), _MM_HINT_T0);
                    }
                    const __m512i qy01 = _mm512_load_si512((const void *) (y_qs + ib * QK8_0));
                    const __m512i qy23 = _mm512_load_si512((const void *) (y_qs + (ib + 2) * QK8_0));
                    const __m512i ux01 = _mm512_xor_si512(_mm512_inserti64x4(
                        _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) x[ib + 0].qs)),
                        _mm256_loadu_si256((const __m256i *) x[ib + 1].qs), 1), off8);
                    const __m512i ux23 = _mm512_xor_si512(_mm512_inserti64x4(
                        _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) x[ib + 2].qs)),
                        _mm256_loadu_si256((const __m256i *) x[ib + 3].qs), 1), off8);
                    const __m512i seed01 = _mm512_mask_blend_epi32(0xFF00, _mm512_set1_epi32(y_seed[ib + 0]), _mm512_set1_epi32(y_seed[ib + 1]));
                    const __m512i seed23 = _mm512_mask_blend_epi32(0xFF00, _mm512_set1_epi32(y_seed[ib + 2]), _mm512_set1_epi32(y_seed[ib + 3]));
                    const __m512i d01 = _mm512_dpbusd_epi32(seed01, ux01, qy01);
                    const __m512i d23 = _mm512_dpbusd_epi32(seed23, ux23, qy23);
                    const float s0 = GGML_FP16_TO_FP32(x[ib + 0].d) * y_d[ib + 0];
                    const float s1 = GGML_FP16_TO_FP32(x[ib + 1].d) * y_d[ib + 1];
                    const float s2 = GGML_FP16_TO_FP32(x[ib + 2].d) * y_d[ib + 2];
                    const float s3 = GGML_FP16_TO_FP32(x[ib + 3].d) * y_d[ib + 3];
                    const __m512 sc01 = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(s0), _mm512_set1_ps(s1));
                    const __m512 sc23 = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(s2), _mm512_set1_ps(s3));
                    acc0 = _mm512_fmadd_ps(sc01, _mm512_cvtepi32_ps(d01), acc0);
                    acc1 = _mm512_fmadd_ps(sc23, _mm512_cvtepi32_ps(d23), acc1);
                }
                for (; ib + 1 < nb; ib += 2) {
                    const __m512i qy01 = _mm512_load_si512((const void *) (y_qs + ib * QK8_0));
                    const __m512i ux01 = _mm512_xor_si512(_mm512_inserti64x4(
                        _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) x[ib + 0].qs)),
                        _mm256_loadu_si256((const __m256i *) x[ib + 1].qs), 1), off8);
                    const __m512i seed01 = _mm512_mask_blend_epi32(0xFF00, _mm512_set1_epi32(y_seed[ib + 0]), _mm512_set1_epi32(y_seed[ib + 1]));
                    const __m512i d01 = _mm512_dpbusd_epi32(seed01, ux01, qy01);
                    const float s0 = GGML_FP16_TO_FP32(x[ib + 0].d) * y_d[ib + 0];
                    const float s1 = GGML_FP16_TO_FP32(x[ib + 1].d) * y_d[ib + 1];
                    const __m512 sc01 = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(s0), _mm512_set1_ps(s1));
                    acc0 = _mm512_fmadd_ps(sc01, _mm512_cvtepi32_ps(d01), acc0);
                }
                float tail = 0.0f;
                if (ib < nb) {
                    const __m256i ay = _mm256_load_si256((const __m256i *) (y_qs + ib * QK8_0));
                    const __m256i ux = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) x[ib].qs), off8h);
                    const __m256i di = _mm256_dpbusd_epi32(_mm256_set1_epi32(y_seed[ib]), ux, ay);
                    tail = GGML_FP16_TO_FP32(x[ib].d) * y_d[ib] * (float) hsum_i32_8(di);
                }
                return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1)) + tail;
            };

            for (int ix0 = 0; ix0 < nrc_x; ix0 += TILE_R) {
                const int nr = std::min(TILE_R, nrc_x - ix0);
                alignas(64) float g16[16] = {};
                alignas(64) float u16[16] = {};
                for (int r = 0; r < nr; ++r)
                    g16[r] = dot1((const block_q8_0 *) ((const char *) vx_gate + (size_t) (ix0 + r) * bx));
                for (int r = 0; r < nr; ++r)
                    u16[r] = dot1((const block_q8_0 *) ((const char *) vx_up + (size_t) (ix0 + r) * bx));
                __m512 vg = _mm512_load_ps(g16);
                __m512 vu = _mm512_load_ps(u16);
                if (limit > 1e-6f) {
                    const __m512 vlim  = _mm512_set1_ps(limit);
                    const __m512 vnlim = _mm512_set1_ps(-limit);
                    vg = _mm512_min_ps(vg, vlim);
                    vu = _mm512_max_ps(vnlim, _mm512_min_ps(vu, vlim));
                }
                alignas(64) float out16[16];
                _mm512_store_ps(out16, _mm512_mul_ps(v_silu(vg), vu));
                for (int r = 0; r < nr; ++r) info.store(ix0 + r, 0, out16[r]);
            }
            return;
        }
    }

    for (int ix0 = 0; ix0 < nrc_x; ix0 += TILE_R) {
        const int nr = std::min(TILE_R, nrc_x - ix0);
        alignas(64) float g16[16] = {};
        alignas(64) float u16[16] = {};
        float res[2][R];
        if constexpr (R == 1 || R >= 5) {
            // 1 DRAM stream/thread: all gate rows in tile, then all up rows in tile
            for (int r = 0; r < nr; ++r) {
                const block_q8_0 * xg = (const block_q8_0 *) ((const char *) vx_gate + (size_t) (ix0 + r) * bx);
                run(std::integral_constant<int, 1>{}, &xg, res);
                for (int c = 0; c < R; ++c) g16[r * R + c] = res[0][c];
            }
            for (int r = 0; r < nr; ++r) {
                const block_q8_0 * xu = (const block_q8_0 *) ((const char *) vx_up + (size_t) (ix0 + r) * bx);
                run(std::integral_constant<int, 1>{}, &xu, res);
                for (int c = 0; c < R; ++c) u16[r * R + c] = res[0][c];
            }
        } else {
            // R in 2..4: lockstep gate+up sharing da/seed/ay across R columns
            for (int r = 0; r < nr; ++r) {
                const block_q8_0 * xg = (const block_q8_0 *) ((const char *) vx_gate + (size_t) (ix0 + r) * bx);
                const block_q8_0 * xu = (const block_q8_0 *) ((const char *) vx_up   + (size_t) (ix0 + r) * bx);
                const block_q8_0 * xs[2] = { xg, xu };
                run(std::integral_constant<int, 2>{}, xs, res);
                for (int c = 0; c < R; ++c) {
                    g16[r * R + c] = res[0][c];
                    u16[r * R + c] = res[1][c];
                }
            }
        }
        __m512 vg = _mm512_load_ps(g16);
        __m512 vu = _mm512_load_ps(u16);
        if (limit > 1e-6f) {
            const __m512 vlim  = _mm512_set1_ps(limit);
            const __m512 vnlim = _mm512_set1_ps(-limit);
            vg = _mm512_min_ps(vg, vlim);
            vu = _mm512_max_ps(vnlim, _mm512_min_ps(vu, vlim));
        }
        alignas(64) float out16[16];
        _mm512_store_ps(out16, _mm512_mul_ps(v_silu(vg), vu));
        for (int r = 0; r < nr; ++r) {
            for (int c = 0; c < R; ++c) info.store(ix0 + r, c, out16[r * R + c]);
        }
    }
}

template <int nrc_y>
static IQK_Q8_ZMM_NOINLINE void mul_mat_mxfp4_q8_2H_zmm_up_gate_nyN(
        int n, const void * vx_up, const void * vx_gate, size_t bx,
        const DataInfo& info, int nrc_x, float limit) {
    static_assert(nrc_y >= 2 && nrc_y <= 8, "mul_mat_mxfp4_q8_2H_zmm_up_gate_nyN expects nrc_y in 2..8");
    if (nrc_x <= 0) return;
    // Register budget (<= 29 ZMMs across all nrc_y=2..8 -> 0 acc spills, R_ROWS divides slab_gran=4):
    //   nrc_y=2:   R_ROWS=4 -> 16 acc + 4 const + 2 vda + 2 ay + 4 temp = 28 ZMMs
    //   nrc_y=3:   R_ROWS=2 -> 12 acc + 4 const + 3 vda + 6 ay/neg + 4 temp = 29 ZMMs
    //   nrc_y=4:   R_ROWS=2 -> 16 acc + 4 const + 4 vda + 4 temp = 28 ZMMs (stream ay L1)
    //   nrc_y=5:   R_ROWS=2 -> 20 acc + 4 const + 4 temp = 28 ZMMs (stream vda + ay L1)
    //   nrc_y=6,7: R_ROWS=1 -> 12-14 acc + 4 const + 6-7 vda + 4 temp <= 29 ZMMs (stream ay L1)
    //   nrc_y=8:   R_ROWS=1 -> 16 acc + 4 const + 4 temp = 24 ZMMs (stream vda + ay L1)
    constexpr int R_ROWS = (nrc_y <= 5) ? 2 : 1;
    static_assert(R_ROWS * nrc_y <= 16, "R_ROWS * nrc_y must fit in one ZMM for vectorized SwiGLU");

    Q8<nrc_y, block_q8_2_x4> q8(info);
    const int nb  = n / QK_MXFP4;
    const int nb4 = nb / 4;
    const __m512i z_m0f       = _mm512_set1_epi8(0x0f);
    const __m512i z_mag_lut   = load_mxfp4_mag_values_512();
    const __m512i z_sign8     = _mm512_set1_epi8(0x08);
    const __m512i z_zero      = _mm512_setzero_si512();
    const __m256i m0f_256     = _mm512_castsi512_si256(z_m0f);
    const __m256i mag_lut_256 = _mm512_castsi512_si256(z_mag_lut);
    const __m256i sign8_256   = _mm512_castsi512_si256(z_sign8);
    const __m256i zero_256    = _mm256_setzero_si256();

    int ix = 0;
    for (; ix + (R_ROWS - 1) < nrc_x; ix += R_ROWS) {
        const block_mxfp4 * xg[R_ROWS];
        const block_mxfp4 * xu[R_ROWS];
        for (int r = 0; r < R_ROWS; ++r) {
            xg[r] = (const block_mxfp4 *) ((const char *) vx_gate + (size_t)(ix + r) * bx);
            xu[r] = (const block_mxfp4 *) ((const char *) vx_up   + (size_t)(ix + r) * bx);
        }
        __m512 acc_g[R_ROWS][nrc_y];
        __m512 acc_u[R_ROWS][nrc_y];
        for (int r = 0; r < R_ROWS; ++r) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                acc_g[r][iy] = _mm512_setzero_ps();
                acc_u[r][iy] = _mm512_setzero_ps();
            }
        }
        for (int i4 = 0; i4 < nb4; ++i4) {
            const int b0 = 4 * i4;
            if (b0 + 12 < nb) {
                for (int r = 0; r < R_ROWS; ++r) {
                    _mm_prefetch((const char *) (xg[r] + b0 + 12), _MM_HINT_T0);
                    _mm_prefetch((const char *) (xu[r] + b0 + 12), _MM_HINT_T0);
                }
            }
            float da_f[nrc_y][4];
            for (int iy = 0; iy < nrc_y; ++iy) {
                _mm_storeu_ps(da_f[iy], _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) q8.y[iy][i4].d)));
            }
            for (int h = 0; h < 2; ++h) {
                const int blk_off = 2 * h;
                const int qs_off  = 64 * h;
                if constexpr (nrc_y == 2) {
                    __m512  vda[nrc_y];
                    __m512i ay[nrc_y];
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        vda[iy] = iqk_mxfp4_vda_pair(da_f[iy] + blk_off);
                        ay[iy]  = _mm512_loadu_si512((const __m512i *) (q8.y[iy][i4].qs + qs_off));
                    }
                    for (int r = 0; r < R_ROWS; ++r) {
                        __m512i   mag;
                        __mmask64 neg;
                        iqk_mxfp4_unpack2_sign(xg[r] + b0 + blk_off, z_m0f, z_mag_lut, z_sign8, mag, neg);
                        const __m512 vwg = iqk_mxfp4_wscale2(xg[r][b0 + blk_off + 0].e, xg[r][b0 + blk_off + 1].e);
                        for (int iy = 0; iy < nrc_y; ++iy) {
                            const __m512i ay_s = _mm512_mask_sub_epi8(ay[iy], neg, z_zero, ay[iy]);
                            const __m512i d    = _mm512_dpbusd_epi32(z_zero, mag, ay_s);
                            acc_g[r][iy] = _mm512_fmadd_ps(_mm512_mul_ps(vwg, vda[iy]), _mm512_cvtepi32_ps(d), acc_g[r][iy]);
                        }
                        iqk_mxfp4_unpack2_sign(xu[r] + b0 + blk_off, z_m0f, z_mag_lut, z_sign8, mag, neg);
                        const __m512 vwu = iqk_mxfp4_wscale2(xu[r][b0 + blk_off + 0].e, xu[r][b0 + blk_off + 1].e);
                        for (int iy = 0; iy < nrc_y; ++iy) {
                            const __m512i ay_s = _mm512_mask_sub_epi8(ay[iy], neg, z_zero, ay[iy]);
                            const __m512i d    = _mm512_dpbusd_epi32(z_zero, mag, ay_s);
                            acc_u[r][iy] = _mm512_fmadd_ps(_mm512_mul_ps(vwu, vda[iy]), _mm512_cvtepi32_ps(d), acc_u[r][iy]);
                        }
                    }
                } else if constexpr (nrc_y == 3) {
                    __m512  vda[nrc_y];
                    __m512i ay[nrc_y];
                    __m512i ay_neg[nrc_y];
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        vda[iy]    = iqk_mxfp4_vda_pair(da_f[iy] + blk_off);
                        ay[iy]     = _mm512_loadu_si512((const __m512i *) (q8.y[iy][i4].qs + qs_off));
                        ay_neg[iy] = _mm512_sub_epi8(z_zero, ay[iy]);
                    }
                    for (int r = 0; r < R_ROWS; ++r) {
                        __m512i   mag;
                        __mmask64 neg;
                        iqk_mxfp4_unpack2_sign(xg[r] + b0 + blk_off, z_m0f, z_mag_lut, z_sign8, mag, neg);
                        const __m512 vwg = iqk_mxfp4_wscale2(xg[r][b0 + blk_off + 0].e, xg[r][b0 + blk_off + 1].e);
                        for (int iy = 0; iy < nrc_y; ++iy) {
                            const __m512i ay_s = _mm512_mask_blend_epi8(neg, ay[iy], ay_neg[iy]);
                            const __m512i d    = _mm512_dpbusd_epi32(z_zero, mag, ay_s);
                            acc_g[r][iy] = _mm512_fmadd_ps(_mm512_mul_ps(vwg, vda[iy]), _mm512_cvtepi32_ps(d), acc_g[r][iy]);
                        }
                        iqk_mxfp4_unpack2_sign(xu[r] + b0 + blk_off, z_m0f, z_mag_lut, z_sign8, mag, neg);
                        const __m512 vwu = iqk_mxfp4_wscale2(xu[r][b0 + blk_off + 0].e, xu[r][b0 + blk_off + 1].e);
                        for (int iy = 0; iy < nrc_y; ++iy) {
                            const __m512i ay_s = _mm512_mask_blend_epi8(neg, ay[iy], ay_neg[iy]);
                            const __m512i d    = _mm512_dpbusd_epi32(z_zero, mag, ay_s);
                            acc_u[r][iy] = _mm512_fmadd_ps(_mm512_mul_ps(vwu, vda[iy]), _mm512_cvtepi32_ps(d), acc_u[r][iy]);
                        }
                    }
                } else if constexpr (nrc_y == 4 || nrc_y == 6 || nrc_y == 7) {
                    __m512 vda[nrc_y];
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        vda[iy] = iqk_mxfp4_vda_pair(da_f[iy] + blk_off);
                    }
                    for (int r = 0; r < R_ROWS; ++r) {
                        __m512i   mag;
                        __mmask64 neg;
                        iqk_mxfp4_unpack2_sign(xg[r] + b0 + blk_off, z_m0f, z_mag_lut, z_sign8, mag, neg);
                        const __m512 vwg = iqk_mxfp4_wscale2(xg[r][b0 + blk_off + 0].e, xg[r][b0 + blk_off + 1].e);
                        for (int iy = 0; iy < nrc_y; ++iy) {
                            const __m512i ay   = _mm512_loadu_si512((const __m512i *) (q8.y[iy][i4].qs + qs_off));
                            const __m512i ay_s = _mm512_mask_sub_epi8(ay, neg, z_zero, ay);
                            const __m512i d    = _mm512_dpbusd_epi32(z_zero, mag, ay_s);
                            acc_g[r][iy] = _mm512_fmadd_ps(_mm512_mul_ps(vwg, vda[iy]), _mm512_cvtepi32_ps(d), acc_g[r][iy]);
                        }
                        iqk_mxfp4_unpack2_sign(xu[r] + b0 + blk_off, z_m0f, z_mag_lut, z_sign8, mag, neg);
                        const __m512 vwu = iqk_mxfp4_wscale2(xu[r][b0 + blk_off + 0].e, xu[r][b0 + blk_off + 1].e);
                        for (int iy = 0; iy < nrc_y; ++iy) {
                            const __m512i ay   = _mm512_loadu_si512((const __m512i *) (q8.y[iy][i4].qs + qs_off));
                            const __m512i ay_s = _mm512_mask_sub_epi8(ay, neg, z_zero, ay);
                            const __m512i d    = _mm512_dpbusd_epi32(z_zero, mag, ay_s);
                            acc_u[r][iy] = _mm512_fmadd_ps(_mm512_mul_ps(vwu, vda[iy]), _mm512_cvtepi32_ps(d), acc_u[r][iy]);
                        }
                    }
                } else {
                    // nrc_y == 5 (R_ROWS=2) or nrc_y == 8 (R_ROWS=1): stream vda + ay from L1 -> <= 28 ZMMs
                    for (int r = 0; r < R_ROWS; ++r) {
                        __m512i   mag;
                        __mmask64 neg;
                        iqk_mxfp4_unpack2_sign(xg[r] + b0 + blk_off, z_m0f, z_mag_lut, z_sign8, mag, neg);
                        const __m512 vwg = iqk_mxfp4_wscale2(xg[r][b0 + blk_off + 0].e, xg[r][b0 + blk_off + 1].e);
                        for (int iy = 0; iy < nrc_y; ++iy) {
                            const __m512  vda  = iqk_mxfp4_vda_pair(da_f[iy] + blk_off);
                            const __m512i ay   = _mm512_loadu_si512((const __m512i *) (q8.y[iy][i4].qs + qs_off));
                            const __m512i ay_s = _mm512_mask_sub_epi8(ay, neg, z_zero, ay);
                            const __m512i d    = _mm512_dpbusd_epi32(z_zero, mag, ay_s);
                            acc_g[r][iy] = _mm512_fmadd_ps(_mm512_mul_ps(vwg, vda), _mm512_cvtepi32_ps(d), acc_g[r][iy]);
                        }
                        iqk_mxfp4_unpack2_sign(xu[r] + b0 + blk_off, z_m0f, z_mag_lut, z_sign8, mag, neg);
                        const __m512 vwu = iqk_mxfp4_wscale2(xu[r][b0 + blk_off + 0].e, xu[r][b0 + blk_off + 1].e);
                        for (int iy = 0; iy < nrc_y; ++iy) {
                            const __m512  vda  = iqk_mxfp4_vda_pair(da_f[iy] + blk_off);
                            const __m512i ay   = _mm512_loadu_si512((const __m512i *) (q8.y[iy][i4].qs + qs_off));
                            const __m512i ay_s = _mm512_mask_sub_epi8(ay, neg, z_zero, ay);
                            const __m512i d    = _mm512_dpbusd_epi32(z_zero, mag, ay_s);
                            acc_u[r][iy] = _mm512_fmadd_ps(_mm512_mul_ps(vwu, vda), _mm512_cvtepi32_ps(d), acc_u[r][iy]);
                        }
                    }
                }
            }
        }
        float tail_g[R_ROWS][nrc_y] = {};
        float tail_u[R_ROWS][nrc_y] = {};
        for (int ib = 4 * nb4; ib < nb; ++ib) {
            for (int r = 0; r < R_ROWS; ++r) {
                __m256i   mag;
                __mmask32 neg;
                iqk_mxfp4_unpack1_sign(xg[r] + ib, m0f_256, mag_lut_256, sign8_256, mag, neg);
                const float wg = k_e8m0_half_lut[xg[r][ib].e];
                for (int iy = 0; iy < nrc_y; ++iy) {
                    const block_q8_2 * qy   = (const block_q8_2 *) q8.y[iy];
                    const float        da   = GGML_FP16_TO_FP32(qy[ib].d);
                    const __m256i      ay   = _mm256_loadu_si256((const __m256i *) qy[ib].qs);
                    const __m256i      ay_s = _mm256_mask_sub_epi8(ay, neg, zero_256, ay);
                    const __m256i      di   = _mm256_dpbusd_epi32(zero_256, mag, ay_s);
                    tail_g[r][iy] += wg * da * (float) hsum_i32_8(di);
                }
                iqk_mxfp4_unpack1_sign(xu[r] + ib, m0f_256, mag_lut_256, sign8_256, mag, neg);
                const float wu = k_e8m0_half_lut[xu[r][ib].e];
                for (int iy = 0; iy < nrc_y; ++iy) {
                    const block_q8_2 * qy   = (const block_q8_2 *) q8.y[iy];
                    const float        da   = GGML_FP16_TO_FP32(qy[ib].d);
                    const __m256i      ay   = _mm256_loadu_si256((const __m256i *) qy[ib].qs);
                    const __m256i      ay_s = _mm256_mask_sub_epi8(ay, neg, zero_256, ay);
                    const __m256i      di   = _mm256_dpbusd_epi32(zero_256, mag, ay_s);
                    tail_u[r][iy] += wu * da * (float) hsum_i32_8(di);
                }
            }
        }
        alignas(64) float g_buf[16] = {};
        alignas(64) float u_buf[16] = {};
        for (int iy = 0; iy < nrc_y; ++iy) {
            for (int r = 0; r < R_ROWS; ++r) {
                g_buf[iy * R_ROWS + r] = _mm512_reduce_add_ps(acc_g[r][iy]) + tail_g[r][iy];
                u_buf[iy * R_ROWS + r] = _mm512_reduce_add_ps(acc_u[r][iy]) + tail_u[r][iy];
            }
        }
        __m512 vg = _mm512_load_ps(g_buf);
        __m512 vu = _mm512_load_ps(u_buf);
        if (limit > 1e-6f) {
            const __m512 vlim  = _mm512_set1_ps(limit);
            const __m512 vnlim = _mm512_set1_ps(-limit);
            vg = _mm512_min_ps(vg, vlim);
            vu = _mm512_max_ps(vnlim, _mm512_min_ps(vu, vlim));
        }
        alignas(64) float out_buf[16];
        _mm512_store_ps(out_buf, _mm512_mul_ps(v_silu(vg), vu));
        for (int iy = 0; iy < nrc_y; ++iy) {
            if constexpr (R_ROWS == 4) {
                info.store(ix, iy, _mm_loadu_ps(out_buf + iy * 4));
            } else {
                for (int r = 0; r < R_ROWS; ++r) {
                    info.store(ix + r, iy, out_buf[iy * R_ROWS + r]);
                }
            }
        }
    }
    for (; ix < nrc_x; ++ix) {
        const block_mxfp4 * xg = (const block_mxfp4 *) ((const char *) vx_gate + (size_t) ix * bx);
        const block_mxfp4 * xu = (const block_mxfp4 *) ((const char *) vx_up   + (size_t) ix * bx);
        __m512 acc_g[nrc_y];
        __m512 acc_u[nrc_y];
        for (int iy = 0; iy < nrc_y; ++iy) {
            acc_g[iy] = _mm512_setzero_ps();
            acc_u[iy] = _mm512_setzero_ps();
        }
        for (int i4 = 0; i4 < nb4; ++i4) {
            const int b0 = 4 * i4;
            if (b0 + 12 < nb) {
                _mm_prefetch((const char *) (xg + b0 + 12), _MM_HINT_T0);
                _mm_prefetch((const char *) (xu + b0 + 12), _MM_HINT_T0);
            }
            float da_f[nrc_y][4];
            for (int iy = 0; iy < nrc_y; ++iy) {
                _mm_storeu_ps(da_f[iy], _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) q8.y[iy][i4].d)));
            }
            for (int h = 0; h < 2; ++h) {
                const int blk_off = 2 * h;
                const int qs_off  = 64 * h;
                __m512i   mag;
                __mmask64 neg;
                iqk_mxfp4_unpack2_sign(xg + b0 + blk_off, z_m0f, z_mag_lut, z_sign8, mag, neg);
                const __m512 vwg = iqk_mxfp4_wscale2(xg[b0 + blk_off + 0].e, xg[b0 + blk_off + 1].e);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    const __m512  vda  = iqk_mxfp4_vda_pair(da_f[iy] + blk_off);
                    const __m512i ay   = _mm512_loadu_si512((const __m512i *) (q8.y[iy][i4].qs + qs_off));
                    const __m512i ay_s = _mm512_mask_sub_epi8(ay, neg, z_zero, ay);
                    const __m512i d    = _mm512_dpbusd_epi32(z_zero, mag, ay_s);
                    acc_g[iy] = _mm512_fmadd_ps(_mm512_mul_ps(vwg, vda), _mm512_cvtepi32_ps(d), acc_g[iy]);
                }
                iqk_mxfp4_unpack2_sign(xu + b0 + blk_off, z_m0f, z_mag_lut, z_sign8, mag, neg);
                const __m512 vwu = iqk_mxfp4_wscale2(xu[b0 + blk_off + 0].e, xu[b0 + blk_off + 1].e);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    const __m512  vda  = iqk_mxfp4_vda_pair(da_f[iy] + blk_off);
                    const __m512i ay   = _mm512_loadu_si512((const __m512i *) (q8.y[iy][i4].qs + qs_off));
                    const __m512i ay_s = _mm512_mask_sub_epi8(ay, neg, z_zero, ay);
                    const __m512i d    = _mm512_dpbusd_epi32(z_zero, mag, ay_s);
                    acc_u[iy] = _mm512_fmadd_ps(_mm512_mul_ps(vwu, vda), _mm512_cvtepi32_ps(d), acc_u[iy]);
                }
            }
        }
        float tail_g[nrc_y] = {};
        float tail_u[nrc_y] = {};
        for (int ib = 4 * nb4; ib < nb; ++ib) {
            __m256i   mag;
            __mmask32 neg;
            iqk_mxfp4_unpack1_sign(xg + ib, m0f_256, mag_lut_256, sign8_256, mag, neg);
            const float wg = k_e8m0_half_lut[xg[ib].e];
            for (int iy = 0; iy < nrc_y; ++iy) {
                const block_q8_2 * qy   = (const block_q8_2 *) q8.y[iy];
                const float        da   = GGML_FP16_TO_FP32(qy[ib].d);
                const __m256i      ay   = _mm256_loadu_si256((const __m256i *) qy[ib].qs);
                const __m256i      ay_s = _mm256_mask_sub_epi8(ay, neg, zero_256, ay);
                const __m256i      di   = _mm256_dpbusd_epi32(zero_256, mag, ay_s);
                tail_g[iy] += wg * da * (float) hsum_i32_8(di);
            }
            iqk_mxfp4_unpack1_sign(xu + ib, m0f_256, mag_lut_256, sign8_256, mag, neg);
            const float wu = k_e8m0_half_lut[xu[ib].e];
            for (int iy = 0; iy < nrc_y; ++iy) {
                const block_q8_2 * qy   = (const block_q8_2 *) q8.y[iy];
                const float        da   = GGML_FP16_TO_FP32(qy[ib].d);
                const __m256i      ay   = _mm256_loadu_si256((const __m256i *) qy[ib].qs);
                const __m256i      ay_s = _mm256_mask_sub_epi8(ay, neg, zero_256, ay);
                const __m256i      di   = _mm256_dpbusd_epi32(zero_256, mag, ay_s);
                tail_u[iy] += wu * da * (float) hsum_i32_8(di);
            }
        }
        alignas(64) float g_buf[16] = {};
        alignas(64) float u_buf[16] = {};
        for (int iy = 0; iy < nrc_y; ++iy) {
            g_buf[iy] = _mm512_reduce_add_ps(acc_g[iy]) + tail_g[iy];
            u_buf[iy] = _mm512_reduce_add_ps(acc_u[iy]) + tail_u[iy];
        }
        __m512 vg = _mm512_load_ps(g_buf);
        __m512 vu = _mm512_load_ps(u_buf);
        if (limit > 1e-6f) {
            const __m512 vlim  = _mm512_set1_ps(limit);
            const __m512 vnlim = _mm512_set1_ps(-limit);
            vg = _mm512_min_ps(vg, vlim);
            vu = _mm512_max_ps(vnlim, _mm512_min_ps(vu, vlim));
        }
        alignas(64) float out_buf[16];
        _mm512_store_ps(out_buf, _mm512_mul_ps(v_silu(vg), vu));
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, out_buf[iy]);
        }
    }
}
#else
template <int nrc_y>
static void mul_mat_q8_0_r8_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%8 == 0);
    Q8<nrc_y, block_q8_2_x4> q8(info);
    auto m1 = _mm256_set1_epi16(1);
    int nb = n / QK8_0;
    __m256 acc[nrc_y] = {};
    float d8[4*nrc_y];
    __m256i qx[4], sx[4];
    auto dot = [&qx, &sx, &m1] (const int8_t * qy) {
        auto y128 = _mm_loadu_si128((const __m128i*)qy);
        auto y = MM256_SET_M128I(y128, y128);
#ifdef HAVE_VNNI256
        auto sumi = _mm256_setzero_si256();
        sumi = _mm256_dpbusd_epi32(sumi, sx[0], _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0x00), qx[0]));
        sumi = _mm256_dpbusd_epi32(sumi, sx[1], _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0x55), qx[1]));
        sumi = _mm256_dpbusd_epi32(sumi, sx[2], _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0xaa), qx[2]));
        sumi = _mm256_dpbusd_epi32(sumi, sx[3], _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0xff), qx[3]));
        return sumi;
#else
        auto sumi1 = _mm256_add_epi32(
                _mm256_madd_epi16(m1, _mm256_maddubs_epi16(sx[0], _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0x00), qx[0]))),
                _mm256_madd_epi16(m1, _mm256_maddubs_epi16(sx[1], _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0x55), qx[1])))
        );
        auto sumi2 = _mm256_add_epi32(
                _mm256_madd_epi16(m1, _mm256_maddubs_epi16(sx[2], _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0xaa), qx[2]))),
                _mm256_madd_epi16(m1, _mm256_maddubs_epi16(sx[3], _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0xff), qx[3])))
        );
        return _mm256_add_epi32(sumi1, sumi2);
#endif
    };
    for (int ix = 0; ix < nrc_x; ix += 8) {
        const block_q8_0_r8 * iq8 = (const block_q8_0_r8 *)((const char *)vx + ix*bx);
        for (int ib4 = 0; ib4 < nb/4; ++ib4) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto scales = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)q8.y[iy][ib4].d)), 16));
                _mm_storeu_ps(d8 + 4*iy, scales);
            }
            for (int k = 0; k < 4; ++k) {
                auto scales = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq8[4*ib4+k].d));
                __m256i sumi_first[nrc_y];
                for (int j = 0; j < 4; ++j) {
                    qx[j] = _mm256_loadu_si256((const __m256i *)iq8[4*ib4+k].qs+j);
                    sx[j] = _mm256_sign_epi8(qx[j], qx[j]);
                }
                for (int iy = 0; iy < nrc_y; ++iy) {
                    sumi_first[iy] = dot(q8.y[iy][ib4].qs+32*k);
                }
                for (int j = 0; j < 4; ++j) {
                    qx[j] = _mm256_loadu_si256((const __m256i *)iq8[4*ib4+k].qs+4+j);
                    sx[j] = _mm256_sign_epi8(qx[j], qx[j]);
                }
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto sumi = _mm256_add_epi32(sumi_first[iy], dot(q8.y[iy][ib4].qs+32*k+16));
                    auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8[4*iy+k]));
                    acc[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[iy]);
                }
            }
        }
        for (int ib = 4*(nb/4); ib < nb; ++ib) {
            auto scales = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq8[ib].d));
            __m256i sumi_first[nrc_y];
            for (int j = 0; j < 4; ++j) {
                qx[j] = _mm256_loadu_si256((const __m256i *)iq8[ib].qs+j);
                sx[j] = _mm256_sign_epi8(qx[j], qx[j]);
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto qy = (const block_q8_2 *)q8.y[iy];
                sumi_first[iy] = dot(qy[ib].qs);
            }
            for (int j = 0; j < 4; ++j) {
                qx[j] = _mm256_loadu_si256((const __m256i *)iq8[ib].qs+4+j);
                sx[j] = _mm256_sign_epi8(qx[j], qx[j]);
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto qy = (const block_q8_2 *)q8.y[iy];
                auto sumi = _mm256_add_epi32(sumi_first[iy], dot(qy[ib].qs+16));
                auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(GGML_BF16_TO_FP32(ggml_bf16_t{qy[ib].d})));
                acc[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[iy]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, acc[iy]);
            acc[iy] = _mm256_setzero_ps();
        }
    }
}
#endif

typedef struct {
    ggml_half d[16];
    uint8_t   qs[256];
} block_q8_1_r8;

#ifdef HAVE_FANCY_SIMD
template <int nrc_y>
static void mul_mat_q8_1_r8_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%16 == 0);
    Q8<nrc_y, block_q8_2_x4> q8(info);
    int nb = n / QK8_0;
    if constexpr (nrc_y == 1) {
        __m256 acc[1] = {};
        float d8[4];
        __m256i qx[4];
        auto dot = [&qx] (const int8_t * qy) {
            auto y128 = _mm_loadu_si128((const __m128i*)qy);
            auto y = MM256_SET_M128I(y128, y128);
            auto sumi = _mm256_setzero_si256();
            sumi = _mm256_dpbusd_epi32(sumi, qx[0], _mm256_shuffle_epi32(y, 0x00));
            sumi = _mm256_dpbusd_epi32(sumi, qx[1], _mm256_shuffle_epi32(y, 0x55));
            sumi = _mm256_dpbusd_epi32(sumi, qx[2], _mm256_shuffle_epi32(y, 0xaa));
            sumi = _mm256_dpbusd_epi32(sumi, qx[3], _mm256_shuffle_epi32(y, 0xff));
            return sumi;
        };
        for (int ix = 0; ix < nrc_x; ix += 8) {
            const block_q8_1_r8 * iq8 = (const block_q8_1_r8 *)((const char *)vx + ix*bx);
            for (int i4 = 0; i4 < nb/4; ++i4) {
                {
                    __m256 mx[4];
                    for (int ib32 = 0; ib32 < 4; ++ib32) mx[ib32] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq8[4*i4+ib32].d+1));
                    auto scales = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)q8.y[0][i4].d)), 16));
                    _mm_storeu_ps(d8, scales);
                    auto bsums4 = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)(q8.y[0][i4].d+4))));
                    bsums4 = _mm_mul_ps(bsums4, scales);
                    auto bsums  = _mm256_set_m128(bsums4, bsums4);
                    acc[0] = _mm256_fmadd_ps(mx[0], _mm256_shuffle_ps(bsums, bsums, 0x00), acc[0]);
                    acc[0] = _mm256_fmadd_ps(mx[1], _mm256_shuffle_ps(bsums, bsums, 0x55), acc[0]);
                    acc[0] = _mm256_fmadd_ps(mx[2], _mm256_shuffle_ps(bsums, bsums, 0xaa), acc[0]);
                    acc[0] = _mm256_fmadd_ps(mx[3], _mm256_shuffle_ps(bsums, bsums, 0xff), acc[0]);
                }
                for (int ib32 = 0; ib32 < 4; ++ib32) {
                    auto scales = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq8[4*i4+ib32].d));
                    for (int j = 0; j < 4; ++j) {
                        qx[j] = _mm256_loadu_si256((const __m256i *)iq8[4*i4+ib32].qs+j);
                    }
                    auto sumi = dot(q8.y[0][i4].qs+32*ib32);
                    auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8[ib32]));
                    acc[0] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[0]);
                    for (int j = 0; j < 4; ++j) {
                        qx[j] = _mm256_loadu_si256((const __m256i *)iq8[4*i4+ib32].qs+4+j);
                    }
                    sumi = dot(q8.y[0][i4].qs+32*ib32+16);
                    d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8[ib32]));
                    acc[0] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[0]);
                }
            }
            info.store(ix, 0, acc[0]);
            acc[0] = _mm256_setzero_ps();
        }
    } else {
        __m512  acc[nrc_y] = {};
        __m512i qx[8];
        float d8[4*nrc_y];
        for (int ix = 0; ix < nrc_x; ix += 16) {
            const block_q8_1_r8 * q8l = (const block_q8_1_r8 *)((const char *)vx + (ix+0)*bx);
            const block_q8_1_r8 * q8h = (const block_q8_1_r8 *)((const char *)vx + (ix+8)*bx);
            for (int i4 = 0; i4 < nb/4; ++i4) {
                {
                    __m512 mx[4];
                    for (int ib32 = 0; ib32 < 4; ++ib32) {
                        auto mx_l = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)q8l[4*i4+ib32].d+1));
                        auto mx_h = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)q8h[4*i4+ib32].d+1));
                        mx[ib32] = _mm512_insertf32x8(_mm512_castps256_ps512(mx_l), mx_h, 1);
                    }
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        auto scales128 = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)q8.y[iy][i4].d)), 16));
                        _mm_storeu_ps(d8 + 4*iy, scales128);
                        auto bsums4 = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)(q8.y[iy][i4].d+4))));
                        bsums4 = _mm_mul_ps(bsums4, scales128);
                        auto bsums256 = _mm256_set_m128(bsums4, bsums4);
                        auto bsums = _mm512_insertf32x8(_mm512_castps256_ps512(bsums256), bsums256, 1);
                        acc[iy] = _mm512_fmadd_ps(mx[0], _mm512_shuffle_ps(bsums, bsums, 0x00), acc[iy]);
                        acc[iy] = _mm512_fmadd_ps(mx[1], _mm512_shuffle_ps(bsums, bsums, 0x55), acc[iy]);
                        acc[iy] = _mm512_fmadd_ps(mx[2], _mm512_shuffle_ps(bsums, bsums, 0xaa), acc[iy]);
                        acc[iy] = _mm512_fmadd_ps(mx[3], _mm512_shuffle_ps(bsums, bsums, 0xff), acc[iy]);
                    }
                }
                for (int ib32 = 0; ib32 < 4; ++ib32) {
                    auto scales_l = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)q8l[4*i4+ib32].d));
                    auto scales_h = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)q8h[4*i4+ib32].d));
                    auto scales   = _mm512_insertf32x8(_mm512_castps256_ps512(scales_l), scales_h, 1);
                    for (int j = 0; j < 8; ++j) {
                        qx[j] = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)q8l[4*i4+ib32].qs+j)),
                                                                          _mm256_loadu_si256((const __m256i *)q8h[4*i4+ib32].qs+j), 1);
                    }
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        auto sumi = qx_r8_q8_dot_product(qx, q8.y[iy][i4].qs+32*ib32);
                        auto dy = _mm512_set1_ps(d8[4*iy+ib32]);
                        acc[iy] = _mm512_fmadd_ps(_mm512_mul_ps(scales, dy), _mm512_cvtepi32_ps(sumi), acc[iy]);
                    }
                }
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                info.store(ix, iy, acc[iy]);
                acc[iy] = _mm512_setzero_ps();
            }
        }
    }
}
#else
template <int nrc_y>
static void mul_mat_q8_1_r8_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%8 == 0);
    Q8<nrc_y, block_q8_2_x4> q8(info);
    int nb = n / QK8_0;
    __m256 acc[nrc_y] = {};
    float d8[4*nrc_y];
    __m256i qx[4];
    auto dot = [&qx] (const int8_t * qy) {
        auto y128 = _mm_loadu_si128((const __m128i*)qy);
        auto y = MM256_SET_M128I(y128, y128);
#ifdef HAVE_VNNI256
        auto sumi = _mm256_setzero_si256();
        sumi = _mm256_dpbusd_epi32(sumi, qx[0], _mm256_shuffle_epi32(y, 0x00));
        sumi = _mm256_dpbusd_epi32(sumi, qx[1], _mm256_shuffle_epi32(y, 0x55));
        sumi = _mm256_dpbusd_epi32(sumi, qx[2], _mm256_shuffle_epi32(y, 0xaa));
        sumi = _mm256_dpbusd_epi32(sumi, qx[3], _mm256_shuffle_epi32(y, 0xff));
        return sumi;
#else
        auto sumi1 = _mm256_add_epi16(_mm256_maddubs_epi16(qx[0], _mm256_shuffle_epi32(y, 0x00)),
                                      _mm256_maddubs_epi16(qx[1], _mm256_shuffle_epi32(y, 0x55)));
        auto sumi2 = _mm256_add_epi16(_mm256_maddubs_epi16(qx[2], _mm256_shuffle_epi32(y, 0xaa)),
                                      _mm256_maddubs_epi16(qx[3], _mm256_shuffle_epi32(y, 0xff)));
        return _mm256_add_epi32(_mm256_madd_epi16(_mm256_set1_epi16(1), sumi1), _mm256_madd_epi16(_mm256_set1_epi16(1), sumi2));
#endif
    };
    for (int ix = 0; ix < nrc_x; ix += 8) {
        const block_q8_1_r8 * iq8 = (const block_q8_1_r8 *)((const char *)vx + ix*bx);
        for (int i4 = 0; i4 < nb/4; ++i4) {
            {
                __m256 mx[4];
                for (int ib32 = 0; ib32 < 4; ++ib32) mx[ib32] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq8[4*i4+ib32].d+1));
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto scales = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)q8.y[iy][i4].d)), 16));
                    _mm_storeu_ps(d8 + 4*iy + 0, scales);
                    auto bsums4 = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)(q8.y[iy][i4].d+4))));
                    bsums4 = _mm_mul_ps(bsums4, scales);
                    auto bsums  = _mm256_set_m128(bsums4, bsums4);
                    acc[iy] = _mm256_fmadd_ps(mx[0], _mm256_shuffle_ps(bsums, bsums, 0x00), acc[iy]);
                    acc[iy] = _mm256_fmadd_ps(mx[1], _mm256_shuffle_ps(bsums, bsums, 0x55), acc[iy]);
                    acc[iy] = _mm256_fmadd_ps(mx[2], _mm256_shuffle_ps(bsums, bsums, 0xaa), acc[iy]);
                    acc[iy] = _mm256_fmadd_ps(mx[3], _mm256_shuffle_ps(bsums, bsums, 0xff), acc[iy]);
                }
            }
            for (int ib32 = 0; ib32 < 4; ++ib32) {
                auto scales = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq8[4*i4+ib32].d));
                for (int j = 0; j < 4; ++j) {
                    qx[j] = _mm256_loadu_si256((const __m256i *)iq8[4*i4+ib32].qs+j);
                }
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto sumi = dot(q8.y[iy][i4].qs+32*ib32);
                    auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8[4*iy+ib32]));
                    acc[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[iy]);
                }
                for (int j = 0; j < 4; ++j) {
                    qx[j] = _mm256_loadu_si256((const __m256i *)iq8[4*i4+ib32].qs+4+j);
                }
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto sumi = dot(q8.y[iy][i4].qs+32*ib32+16);
                    auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8[4*iy+ib32]));
                    acc[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[iy]);
                }
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, acc[iy]);
            acc[iy] = _mm256_setzero_ps();
        }
    }
}
#endif

void iqk_convert_q80_q80_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    static_assert(QK4_0 == QK8_0);
    GGML_ASSERT(n%QK4_0 == 0);
    GGML_ASSERT(nrc_x%8 == 0);

    const int nb = n/QK4_0;

    block_q8_0_r8 * y = (block_q8_0_r8 *)vy;

    const block_q8_0 * x8[8];

    uint32_t block[8];

    for (int ix = 0; ix < nrc_x; ix += 8) {

        for (int k = 0; k < 8; ++k) x8[k] = (const block_q8_0 *)((const char *)vx + (ix + k)*bx);

        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 8; ++k) {
                y[i].d[k] = x8[k][i].d;
                _mm256_storeu_si256((__m256i *)block, _mm256_loadu_si256((const __m256i *)x8[k][i].qs));
                auto qs = (uint32_t *)y[i].qs;
                for (int l = 0; l < 4; ++l) {
                    qs[8*l + k +  0] = block[l + 0];
                    qs[8*l + k + 32] = block[l + 4];
                }
            }
        }
        y += nb;
    }
}

template <typename Block, typename Dequantizer>
void iqk_convert_qX_q80_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%QK4_0 == 0);
    GGML_ASSERT(nrc_x%8 == 0);

    const int nb = n/QK8_0;

    block_q8_0_r8 * y = (block_q8_0_r8 *)vy;

    const Block * x8[8];

    uint32_t block[8];

    Dequantizer deq;

    for (int ix = 0; ix < nrc_x; ix += 8) {

        for (int k = 0; k < 8; ++k) x8[k] = (const Block *)((const char *)vx + (ix + k)*bx);

        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 8; ++k) {
                if constexpr (std::is_same_v<Dequantizer, MXFP40_Dequantizer>) {
                    y[i].d[k] = GGML_FP32_TO_FP16(GGML_E8M0_TO_FP32_HALF(x8[k][i].e));
                } else {
                    y[i].d[k] = x8[k][i].d;
                }
                _mm256_storeu_si256((__m256i *)block, deq.dequant(x8[k] + i));
                auto qs = (uint32_t *)y[i].qs;
                for (int l = 0; l < 4; ++l) {
                    qs[8*l + k +  0] = block[l + 0];
                    qs[8*l + k + 32] = block[l + 4];
                }
            }
        }
        y += nb;
    }
}

template <typename Block, typename Dequantizer>
void iqk_convert_qX_1_q8_1_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%QK8_0 == 0);
    GGML_ASSERT(nrc_x%8 == 0);

    int nb = n/QK8_0;

    const Block * x8[8];

    block_q8_1_r8 * y = (block_q8_1_r8 *)vy;

    uint32_t block[8];

    Dequantizer deq;

    for (int ix = 0; ix < nrc_x; ix += 8) {
        for (int k = 0; k < 8; ++k) x8[k] = (const Block *)((const char *)vx + (ix + k)*bx);
        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 8; ++k) {
                y[i].d[k+0] = x8[k][i].d;
                y[i].d[k+8] = x8[k][i].m;
                _mm256_storeu_si256((__m256i *)block, deq.dequant(x8[k]+i));
                auto qs = (uint32_t *)y[i].qs;
                for (int l = 0; l < 4; ++l) {
                    qs[8*l + k +  0] = block[l + 0];
                    qs[8*l + k + 32] = block[l + 4];
                }
            }
        }
        y += nb;
    }
}

template <typename Dequantizer> void set_functions(std::array<mul_mat_t, IQK_MAX_NY>& funcs) {
    if constexpr (std::is_same_v<Dequantizer, Q4_0_Unpacker> || std::is_same_v<Dequantizer, Q5_0_Unpacker>) {
        IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_0_q8_0_T, Dequantizer, funcs)
    }
    else if constexpr (std::is_same_v<Dequantizer, Q8_0_Unpacker>) {
        IQK_SET_MUL_MAT_FUNCTIONS_T2(mul_mat_qX_0_q8_0_T, Dequantizer, block_q8_2, funcs)
    }
    else if constexpr (std::is_same_v<Dequantizer, Q4_1_Unpacker> || std::is_same_v<Dequantizer, Q5_1_Unpacker>) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
        if (iqk_q41_q51_zmm_rows_enabled()) {
            if constexpr (std::is_same_v<Dequantizer, Q4_1_Unpacker>) {
                IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_q4_1_q8_2_zmm, Dequantizer, funcs)
            } else {
                IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_q5_1_q8_2_zmm, Dequantizer, funcs)
            }
            return;
        }
#endif
        IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_1_q8_2_T, Dequantizer, funcs)
    }
    else if constexpr (std::is_same_v<Dequantizer, IQ4_NL_UnpackerU>) {
        IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_1_q8_2_T, Dequantizer, funcs)
    }
    else if constexpr (std::is_same_v<Dequantizer, IQ4_NL_UnpackerS>) {
        IQK_SET_MUL_MAT_FUNCTIONS_T2(mul_mat_qX_0_q8_0_T, Dequantizer, block_q8_2, funcs)
    }
    else if constexpr (std::is_same_v<Dequantizer, Q8_0_1_Unpacker> || std::is_same_v<Dequantizer, Q4_0_1_Unpacker> ||
                       std::is_same_v<Dequantizer, Q5_0_1_Unpacker> || std::is_same_v<Dequantizer, Q6_0_1_Unpacker> ||
                       std::is_same_v<Dequantizer, MXFP4_Unpacker>) {
        IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_1_q8_2_T, Dequantizer, funcs)
    }
}

} // namespace

#if defined(__AVX512F__) && defined(HAVE_FANCY_SIMD)
// OPT-228: lockstep 1-pass IQ4_NL up+gate dots for ny=1. Per row, the gate and up weight rows are
// streamed together through one pass over the Q8_2_X4_H activation blocks (activation scales/seeds
// loaded once and shared). Per-row arithmetic is identical to mul_mat_iq4_nl_q8_2H_zmm_ny1; only
// engages when that kernel is the active ny=1 kernel (GGML_IQK_IQ4NL_ZMM=1) so output is bit-identical.
bool iqk_iq4_nl_zmm_up_gate_ny1_dots(int n, const void * vx_up, const void * vx_gate, size_t bx,
        const void * vy, float * up, float * gate, int nrc_x) {
    static_assert(QK4_NL == QK8_0, "QK4_NL must match QK8_0");
    if (!iqk_iq4_nl_zmm_enabled()) return false;
    if (nrc_x <= 0) return true;
    const int nb  = n / QK4_NL;
    const int nb4 = nb / 4;
    const block_q8_2_x4 * y4 = (const block_q8_2_x4 *) vy;
    const block_q8_2    * qy = (const block_q8_2    *) y4;
    const __m512i z_m0f      = _mm512_set1_epi8(0x0f);
    const __m512i z_iq4_lut  = load_iq4nl_values_512();
    const __m256i m0f_256    = _mm512_castsi512_si256(z_m0f);
    const __m256i lut_256    = _mm512_castsi512_si256(z_iq4_lut);

    for (int ix = 0; ix < nrc_x; ++ix) {
        const block_iq4_nl * xu = (const block_iq4_nl *) ((const char *) vx_up   + (size_t) ix * bx);
        const block_iq4_nl * xg = (const block_iq4_nl *) ((const char *) vx_gate + (size_t) ix * bx);
        __m512 au0 = _mm512_setzero_ps(), au1 = _mm512_setzero_ps();
        __m512 ag0 = _mm512_setzero_ps(), ag1 = _mm512_setzero_ps();
        for (int i4 = 0; i4 < nb4; ++i4) {
            const int b0 = 4 * i4;
            if (b0 + 12 < nb) {
                _mm_prefetch((const char *) (xu + b0 + 12), _MM_HINT_T0);
                _mm_prefetch((const char *) (xg + b0 + 12), _MM_HINT_T0);
            }
            const __m128  da128  = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) y4[i4].d));
            const __m512  vda01  = iqk_mxfp4_vda01(da128);
            const __m512  vda23  = iqk_mxfp4_vda23(da128);
            const __m512i seed01 = iqk_iq4nl_seed_pair(-16 * (int32_t)(int16_t) y4[i4].d[4], -16 * (int32_t)(int16_t) y4[i4].d[5]);
            const __m512i seed23 = iqk_iq4nl_seed_pair(-16 * (int32_t)(int16_t) y4[i4].d[6], -16 * (int32_t)(int16_t) y4[i4].d[7]);
            const __m512i ay01   = _mm512_loadu_si512((const __m512i *) (y4[i4].qs +  0));
            const __m512i ay23   = _mm512_loadu_si512((const __m512i *) (y4[i4].qs + 64));

            const __m512i dg01 = _mm512_dpbusd_epi32(seed01, iqk_iq4nl_unpack2_u8(xg + b0 + 0, z_m0f, z_iq4_lut), ay01);
            const __m512i du01 = _mm512_dpbusd_epi32(seed01, iqk_iq4nl_unpack2_u8(xu + b0 + 0, z_m0f, z_iq4_lut), ay01);
            ag0 = _mm512_fmadd_ps(_mm512_mul_ps(iqk_iq4nl_wscale2(xg[b0 + 0].d, xg[b0 + 1].d), vda01), _mm512_cvtepi32_ps(dg01), ag0);
            au0 = _mm512_fmadd_ps(_mm512_mul_ps(iqk_iq4nl_wscale2(xu[b0 + 0].d, xu[b0 + 1].d), vda01), _mm512_cvtepi32_ps(du01), au0);

            const __m512i dg23 = _mm512_dpbusd_epi32(seed23, iqk_iq4nl_unpack2_u8(xg + b0 + 2, z_m0f, z_iq4_lut), ay23);
            const __m512i du23 = _mm512_dpbusd_epi32(seed23, iqk_iq4nl_unpack2_u8(xu + b0 + 2, z_m0f, z_iq4_lut), ay23);
            ag1 = _mm512_fmadd_ps(_mm512_mul_ps(iqk_iq4nl_wscale2(xg[b0 + 2].d, xg[b0 + 3].d), vda23), _mm512_cvtepi32_ps(dg23), ag1);
            au1 = _mm512_fmadd_ps(_mm512_mul_ps(iqk_iq4nl_wscale2(xu[b0 + 2].d, xu[b0 + 3].d), vda23), _mm512_cvtepi32_ps(du23), au1);
        }
        float tg = 0.0f, tu = 0.0f;
        for (int ib = 4 * nb4; ib < nb; ++ib) {
            const float   da   = GGML_FP16_TO_FP32(qy[ib].d);
            const __m256i seed = _mm256_set1_epi32(-16 * (int32_t)(int16_t) qy[ib].s);
            const __m256i ay   = _mm256_loadu_si256((const __m256i *) qy[ib].qs);
            tg += GGML_FP16_TO_FP32(xg[ib].d) * da * (float) hsum_i32_8(_mm256_dpbusd_epi32(seed, iqk_iq4nl_unpack1_u8(xg + ib, m0f_256, lut_256), ay));
            tu += GGML_FP16_TO_FP32(xu[ib].d) * da * (float) hsum_i32_8(_mm256_dpbusd_epi32(seed, iqk_iq4nl_unpack1_u8(xu + ib, m0f_256, lut_256), ay));
        }
        gate[ix] = _mm512_reduce_add_ps(_mm512_add_ps(ag0, ag1)) + tg;
        up[ix]   = _mm512_reduce_add_ps(_mm512_add_ps(au0, au1)) + tu;
    }
    return true;
}
#endif

void iqk_convert_q80_q80_r16u(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n % QK8_0 == 0);
    GGML_ASSERT(nrc_x % 16 == 0);
#ifdef HAVE_FANCY_SIMD
    const int nb = n / QK8_0;
    block_q8_0_r16u * y = (block_q8_0_r16u *) vy;
    const block_q8_0 * x16[16];
    const __m512i off8 = _mm512_set1_epi8((char) 0x80);
    for (int ix = 0; ix < nrc_x; ix += 16) {
        for (int r = 0; r < 16; ++r) {
            x16[r] = (const block_q8_0 *) ((const char *) vx + (ix + r) * bx);
        }
        for (int ib = 0; ib < nb; ++ib) {
            for (int r = 0; r < 16; ++r) {
                y[ib].d[r] = x16[r][ib].d;
            }
            __m512i u[8];
            iqk_transpose_16x32_xor80_stage02(x16, ib, off8, u);
            for (int p = 0; p < 4; ++p) {
                const __m512i out_lo = _mm512_shuffle_i32x4(u[p], u[p + 4], 0x88);
                const __m512i out_hi = _mm512_shuffle_i32x4(u[p], u[p + 4], 0xDD);
                _mm512_storeu_si512((__m512i *) (y[ib].qs + 64 * p),       out_lo);
                _mm512_storeu_si512((__m512i *) (y[ib].qs + 64 * (p + 4)), out_hi);
            }
        }
        y += nb;
    }
#else
    GGML_UNUSED(n); GGML_UNUSED(vx); GGML_UNUSED(bx); GGML_UNUSED(vy); GGML_UNUSED(nrc_x);
    GGML_ABORT("iqk_convert_q80_q80_r16u requires HAVE_FANCY_SIMD (AVX-512 VNNI)");
#endif
}

#if defined(__AVX512F__) && defined(HAVE_FANCY_SIMD)
template <typename Block>
static void iqk_convert_nl_q80_r16u(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n % QK8_0 == 0);
    GGML_ASSERT(nrc_x % 16 == 0);
    // Decode directly to unsigned bytes before the shared 16-row transpose.
    static const std::array<uint16_t, 256> k_e8m0_half_f16 = []() {
        std::array<uint16_t, 256> t{};
        for (int e = 0; e < 256; ++e) {
            t[e] = GGML_FP32_TO_FP16(GGML_E8M0_TO_FP32_HALF((uint8_t) e));
        }
        return t;
    }();
    static const uint8_t kvalues_mxfp4_r16u[16] = {
        128, 129, 130, 131, 132, 134, 136, 140,
        128, 127, 126, 125, 124, 122, 120, 116,
    };
    const __m512i z_lut = std::is_same_v<Block, block_iq4_nl>
        ? _mm512_xor_si512(_mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) iq4k_values)), _mm512_set1_epi8((char) 0x80))
        : _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) kvalues_mxfp4_r16u));
    const __m512i z_m0f = _mm512_set1_epi8(0x0f);
    const int nb = n / QK_MXFP4;
    block_q8_0_r16u * y = (block_q8_0_r16u *) vy;
    const Block * x16[16];
    for (int ix = 0; ix < nrc_x; ix += 16) {
        for (int r = 0; r < 16; ++r) {
            x16[r] = (const Block *) ((const char *) vx + (size_t) (ix + r) * bx);
        }
        for (int ib = 0; ib < nb; ++ib) {
            for (int r = 0; r < 16; ++r) {
                if constexpr (std::is_same_v<Block, block_iq4_nl>) {
                    y[ib].d[r] = x16[r][ib].d;
                } else {
                    y[ib].d[r] = k_e8m0_half_f16[x16[r][ib].e];
                }
            }
            __m512i z[8], u[8];
            for (int r = 0; r < 4; ++r) {
                const __m256i q0a = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) x16[r     ][ib].qs));
                const __m256i q0b = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) x16[r +  4][ib].qs));
                const __m512i q0  = _mm512_inserti64x4(_mm512_castsi256_si512(q0a), q0b, 1);
                z[r] = _mm512_shuffle_epi8(z_lut, _mm512_and_si512(
                    _mm512_mask_srli_epi16(q0, (__mmask32) 0xFF00FF00u, q0, 4), z_m0f));

                const __m256i q1a = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) x16[r +  8][ib].qs));
                const __m256i q1b = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) x16[r + 12][ib].qs));
                const __m512i q1  = _mm512_inserti64x4(_mm512_castsi256_si512(q1a), q1b, 1);
                z[r + 4] = _mm512_shuffle_epi8(z_lut, _mm512_and_si512(
                    _mm512_mask_srli_epi16(q1, (__mmask32) 0xFF00FF00u, q1, 4), z_m0f));
            }
            iqk_transpose_16x32_stage02_from_z(z, u);
            for (int p = 0; p < 4; ++p) {
                _mm512_storeu_si512((__m512i *) (y[ib].qs + 64 * p),       _mm512_shuffle_i32x4(u[p], u[p + 4], 0x88));
                _mm512_storeu_si512((__m512i *) (y[ib].qs + 64 * (p + 4)), _mm512_shuffle_i32x4(u[p], u[p + 4], 0xDD));
            }
        }
        y += nb;
    }
}

void iqk_convert_iq4_nl_q80_r16u(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    iqk_convert_nl_q80_r16u<block_iq4_nl>(n, vx, bx, vy, nrc_x);
}
#endif

#if defined(__AVX512F__) && defined(HAVE_FANCY_SIMD)
// OPT-95: direct ZMM Q6_K -> Q8_0_R16U. Each 32-elem Q8_0 block covers two Q6_K 16-elem sub-blocks with
// different int8 scales; the scaled int16 products are requantized with exactly the numerics of
// iqk_convert_q6_k_q8_0_r8 (max/127, 1/max, round-to-nearest-even), then XOR 0x80 + 16-row transpose.
void iqk_convert_q6_k_q80_r16u(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n % QK_K == 0);
    GGML_ASSERT(nrc_x % 16 == 0);
    const int nb = n / QK_K;
    block_q8_0_r16u * y = (block_q8_0_r16u *) vy;
    const block_q6_K * x16[16];
    alignas(64) uint8_t tmp[QK_K/32][16][32];
    alignas(64) float   dsc[QK_K/32][16];
    const __m512i ml   = _mm512_set1_epi8(0x0f);
    const __m512i mh   = _mm512_set1_epi8(0x30);
    const __m512i m32  = _mm512_set1_epi8(32);
    const __m512i off8 = _mm512_set1_epi8((char) 0x80);
    const __m512i shl  = _mm512_set_epi64(2, 2, 2, 2, 4, 4, 4, 4);   // low 256 (even ib32): <<4, high 256 (odd): <<2; mh masks off cross-byte bits
    const __m512i shr  = _mm512_set_epi64(2, 2, 2, 2, 0, 0, 0, 0);
    const __m512i sidx = _mm512_set_epi16(1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0);
    for (int ix = 0; ix < nrc_x; ix += 16) {
        for (int r = 0; r < 16; ++r) {
            x16[r] = (const block_q6_K *) ((const char *) vx + (size_t) (ix + r) * bx);
        }
        for (int i = 0; i < nb; ++i) {
            for (int r = 0; r < 16; ++r) {
                const block_q6_K & xb = x16[r][i];
                const float d = GGML_FP16_TO_FP32(xb.d);
                const __m512i sc = _mm512_cvtepi8_epi16(_mm256_zextsi128_si256(_mm_loadu_si128((const __m128i *) xb.scales)));
                for (int i128 = 0; i128 < 2; ++i128) {
                    const __m512i L = _mm512_loadu_si512((const __m512i *) (xb.ql + 64*i128));
                    const __m512i H = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *) (xb.qh + 32*i128)));
                    __m512i v[2];
                    v[0] = _mm512_or_si512(_mm512_and_si512(L, ml), _mm512_and_si512(_mm512_sllv_epi64(H, shl), mh));
                    v[1] = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(L, 4), ml), _mm512_and_si512(_mm512_srlv_epi64(H, shr), mh));
                    for (int h = 0; h < 2; ++h) {
                        const __m512i q8 = _mm512_sub_epi8(v[h], m32);
                        for (int k = 0; k < 2; ++k) {
                            const int ib32 = 4*i128 + 2*h + k;
                            const __m256i q8h = k == 0 ? _mm512_castsi512_si256(q8) : _mm512_extracti64x4_epi64(q8, 1);
                            const __m512i s16 = _mm512_permutexvar_epi16(_mm512_add_epi16(sidx, _mm512_set1_epi16((short) (2*ib32))), sc);
                            const __m512i q16 = _mm512_mullo_epi16(_mm512_cvtepi8_epi16(q8h), s16);
                            const __m512i a16 = _mm512_abs_epi16(q16);
                            __m256i m = _mm256_max_epu16(_mm512_castsi512_si256(a16), _mm512_extracti64x4_epi64(a16, 1));
                            __m128i m8 = _mm_max_epu16(_mm256_castsi256_si128(m), _mm256_extracti128_si256(m, 1));
                            m8 = _mm_max_epu16(m8, _mm_srli_si128(m8, 8));
                            m8 = _mm_max_epu16(m8, _mm_srli_si128(m8, 4));
                            m8 = _mm_max_epu16(m8, _mm_srli_si128(m8, 2));
                            const int imax = _mm_extract_epi16(m8, 0);
                            const float max = float(imax) / 127;
                            dsc[ib32][r] = d*max;
                            __m256i out;
                            if (max > 1e-9f) {
                                const __m512 scale = _mm512_set1_ps(1/max);
                                const __m512i i0 = _mm512_cvtps_epi32(_mm512_mul_ps(scale, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(q16)))));
                                const __m512i i1 = _mm512_cvtps_epi32(_mm512_mul_ps(scale, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(q16, 1)))));
                                out = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm512_cvtepi32_epi8(i0)), _mm512_cvtepi32_epi8(i1), 1);
                            } else {
                                out = _mm256_setzero_si256();
                            }
                            _mm256_store_si256((__m256i *) tmp[ib32][r], _mm256_xor_si256(out, _mm512_castsi512_si256(off8)));
                        }
                    }
                }
            }
            for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
                _mm256_storeu_si256((__m256i *) y[ib32].d, _mm512_cvtps_ph(_mm512_max_ps(_mm512_min_ps(_mm512_load_ps(dsc[ib32]), _mm512_set1_ps(65504.f)), _mm512_set1_ps(-65504.f)), _MM_FROUND_TO_NEAREST_INT));
                __m512i z[8], u[8];
                for (int r = 0; r < 4; ++r) {
                    z[r]     = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_load_si256((const __m256i *) tmp[ib32][r    ])),
                                                  _mm256_load_si256((const __m256i *) tmp[ib32][r +  4]), 1);
                    z[r + 4] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_load_si256((const __m256i *) tmp[ib32][r +  8])),
                                                  _mm256_load_si256((const __m256i *) tmp[ib32][r + 12]), 1);
                }
                iqk_transpose_16x32_stage02_from_z(z, u);
                for (int p = 0; p < 4; ++p) {
                    _mm512_storeu_si512((__m512i *) (y[ib32].qs + 64 * p),       _mm512_shuffle_i32x4(u[p], u[p + 4], 0x88));
                    _mm512_storeu_si512((__m512i *) (y[ib32].qs + 64 * (p + 4)), _mm512_shuffle_i32x4(u[p], u[p + 4], 0xDD));
                }
            }
            y += QK_K/32;
        }
    }
}
#endif

void iqk_convert_mxfp4_q80_r16u(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
#if defined(__AVX512F__) && defined(HAVE_FANCY_SIMD)
    iqk_convert_nl_q80_r16u<block_mxfp4>(n, vx, bx, vy, nrc_x);
#else
    GGML_UNUSED(n); GGML_UNUSED(vx); GGML_UNUSED(bx); GGML_UNUSED(vy); GGML_UNUSED(nrc_x);
    GGML_ABORT("iqk_convert_mxfp4_q80_r16u requires HAVE_FANCY_SIMD (AVX-512 VNNI)");
#endif
}

bool iqk_convert_legacy_quants_q8_r8(int type, int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    switch (type) {
        case GGML_TYPE_Q4_0  : iqk_convert_qX_q80_r8<block_q4_0, Q4_0_Dequantizer>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q4_1  : iqk_convert_qX_1_q8_1_r8<block_q4_1, Q4_1_Dequantizer>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q5_0  : iqk_convert_qX_q80_r8<block_q5_0, Q5_0_Dequantizer>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q5_1  : iqk_convert_qX_1_q8_1_r8<block_q5_1, Q5_1_Dequantizer<block_q5_1>>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q6_0  : iqk_convert_qX_q80_r8<block_q6_0, Q6_0_Dequantizer>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_IQ4_NL: iqk_convert_qX_q80_r8<block_iq4_nl, IQ4_NL_DequantizerS>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q8_0  : iqk_convert_q80_q80_r8(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_MXFP4 : iqk_convert_qX_q80_r8<block_mxfp4, MXFP40_Dequantizer>(n, vx, bx, vy, nrc_x); break;
        default: return false;
    }
    return true;
}

#if defined(__AVX512F__) && defined(HAVE_FANCY_SIMD)
void iqk_nvfp4_panel(int n, const void * vx, size_t bx, const DataInfo& info, int nx, int ny);

template <int R>
static void iqk_nvfp4_panel_rows(int n, const void * vx, size_t bx, const DataInfo& info, int nx, int ny) {
    struct DecodedBlock {
        uint8_t mag[64];
        float scales[4];
        __mmask64 neg;
    };
    const int nb = n / QK_NVFP4;
    // Reuse two decoded rows across all column slices without requantization.
    thread_local std::vector<DecodedBlock> panel;
    panel.resize(R * nb);
    const __m512i zero = _mm512_setzero_si512();
    const __m512i idx = _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);
    for (int ix = 0; ix < nx; ix += R) {
        for (int r = 0; r < R; ++r) {
            const auto * x = (const block_nvfp4 *) ((const char *) vx + (ix + r) * bx);
            for (int b = 0; b < nb; ++b) {
                __m512i mag;
                iqk_nvfp4_unpack_imm50(x + b, _mm512_set1_epi8(15), load_mxfp4_mag_values_512(),
                    _mm512_set1_epi8(8), mag, panel[r * nb + b].neg);
                _mm512_storeu_si512(panel[r * nb + b].mag, mag);
                _mm_storeu_ps(panel[r * nb + b].scales, iqk_nvfp4_wscale4(x[b].d));
            }
        }
        for (int iy = 0; iy < ny; iy += 8) {
            auto slice = info;
            slice.cur_y += iy;
            Q8<8, block_q8_2_x4> q8(slice);
            __m512 acc[R][8];
            for (int r = 0; r < R; ++r) {
                for (int j = 0; j < 8; ++j) acc[r][j] = _mm512_setzero_ps();
            }
            for (int i4 = 0; i4 < nb / 2; ++i4) {
                alignas(16) float da[8][4];
                for (int j = 0; j < 8; ++j) {
                    _mm_store_ps(da[j], _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) q8.y[j][i4].d)));
                }
                for (int h = 0; h < 2; ++h) {
                    for (int r = 0; r < R; ++r) {
                        const auto& p = panel[r * nb + 2 * i4 + h];
                        const __m512i mag = _mm512_loadu_si512(p.mag);
                        const __m512 vw = _mm512_permutexvar_ps(idx, _mm512_castps128_ps512(_mm_loadu_ps(p.scales)));
                        for (int j = 0; j < 8; ++j) {
                            const __m512i ay = _mm512_loadu_si512(q8.y[j][i4].qs + 64 * h);
                            const __m512i d = _mm512_dpbusd_epi32(zero, mag, _mm512_mask_sub_epi8(ay, p.neg, zero, ay));
                            acc[r][j] = _mm512_fmadd_ps(_mm512_mul_ps(vw, iqk_mxfp4_vda_pair(da[j] + 2 * h)),
                                _mm512_cvtepi32_ps(d), acc[r][j]);
                        }
                    }
                }
            }
            for (int r = 0; r < R; ++r) {
                for (int j = 0; j < 8; ++j) slice.store(ix + r, j, _mm512_reduce_add_ps(acc[r][j]));
            }
        }
    }
}

void iqk_nvfp4_panel(int n, const void * vx, size_t bx, const DataInfo& info, int nx, int ny) {
    const int pairs = nx & ~1;
    iqk_nvfp4_panel_rows<2>(n, vx, bx, info, pairs, ny);
    if (pairs < nx) {
        auto tail = info;
        tail.s += pairs;
        iqk_nvfp4_panel_rows<1>(n, (const char *) vx + pairs * bx, bx, tail, 1, ny);
    }
}

// GGML_IQK_NVFP4_PREFILL_TILE=1 reuses decoded row tiles across prefill columns.
// For Q8 activations in [-127, 127], dpbusd(-128*sum(w), y + 128, w)
// matches the stock signed dot product; preserve its FMA and reduction order.
struct alignas(64) iqk_nvfp4_tile_block {
    int8_t  w[64];
    int32_t seed[16];
    float   vw[16];
};
static_assert(sizeof(iqk_nvfp4_tile_block) == 192, "iqk_nvfp4_tile_block layout");

template <int R, int NY>
static inline void iqk_nvfp4_tile_kernel(int nb4, const iqk_nvfp4_tile_block * p0, int pstride,
        const block_q8_2_x4 * const * y, const float * da, const DataInfo& info, int ix, int rel_y) {
    const __m512i z_x80 = _mm512_set1_epi8((char) 0x80);
    __m512 acc[R][NY];
    for (int r = 0; r < R; ++r) for (int j = 0; j < NY; ++j) acc[r][j] = _mm512_setzero_ps();
    for (int i4 = 0; i4 < nb4; ++i4) {
        for (int h = 0; h < 2; ++h) {
            const iqk_nvfp4_tile_block * p[R];
            __m512i w[R];
            __m512  vw[R];
            for (int r = 0; r < R; ++r) {
                p[r]  = p0 + r * pstride + 2 * i4 + h;
                w[r]  = _mm512_load_si512((const __m512i *) p[r]->w);
                vw[r] = _mm512_load_ps(p[r]->vw);
            }
            for (int j = 0; j < NY; ++j) {
                const __m512i u   = _mm512_xor_si512(_mm512_loadu_si512((const __m512i *) (y[j][i4].qs + 64 * h)), z_x80);
                const __m512  vda = iqk_mxfp4_vda_pair(da + (j * nb4 + i4) * 4 + 2 * h);
                for (int r = 0; r < R; ++r) {
                    const __m512i d = _mm512_dpbusd_epi32(_mm512_load_si512((const __m512i *) p[r]->seed), u, w[r]);
                    acc[r][j] = _mm512_fmadd_ps(_mm512_mul_ps(vw[r], vda), _mm512_cvtepi32_ps(d), acc[r][j]);
                }
            }
        }
    }
    for (int r = 0; r < R; ++r) for (int j = 0; j < NY; ++j) info.store(ix + r, rel_y + j, _mm512_reduce_add_ps(acc[r][j]));
}

template <int NY>
static void iqk_nvfp4_tile_slice(int nb4, const iqk_nvfp4_tile_block * panel, int nb, int rows,
        const DataInfo& info, int ix0, int rel_y, float * da) {
    const block_q8_2_x4 * y[NY];
    for (int j = 0; j < NY; ++j) {
        y[j] = (const block_q8_2_x4 *) info.src1_row(rel_y + j);
        for (int i4 = 0; i4 < nb4; ++i4) {
            _mm_storeu_ps(da + (j * nb4 + i4) * 4, _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) y[j][i4].d)));
        }
    }
    int r = 0;
    for (; r + 1 < rows; r += 2) {
        iqk_nvfp4_tile_kernel<2, NY>(nb4, panel + r * nb, nb, y, da, info, ix0 + r, rel_y);
    }
    if (r < rows) {
        iqk_nvfp4_tile_kernel<1, NY>(nb4, panel + r * nb, nb, y, da, info, ix0 + r, rel_y);
    }
}

void iqk_nvfp4_prefill_tile(int n, const void * vx, size_t bx, const DataInfo& info, int nx, int ny);

void iqk_nvfp4_prefill_tile(int n, const void * vx, size_t bx, const DataInfo& info, int nx, int ny) {
    const int nb  = n / QK_NVFP4;
    const int nb4 = nb / 2;
    // Target 384 KiB of decoded weights in L2.
    int rt = (384 * 1024) / (nb * (int) sizeof(iqk_nvfp4_tile_block));
    rt = std::max(2, std::min(64, rt & ~1));
    thread_local std::vector<iqk_nvfp4_tile_block> panel;
    thread_local std::vector<float> da;
    panel.resize((size_t) rt * nb);
    da.resize((size_t) 8 * nb4 * 4);
    const __m512i z_m0f     = _mm512_set1_epi8(0x0f);
    const __m512i z_mag_lut = load_mxfp4_mag_values_512();
    const __m512i z_sign8   = _mm512_set1_epi8(0x08);
    const __m512i z_zero    = _mm512_setzero_si512();
    const __m512i z_m128    = _mm512_set1_epi8((char) 0x80);
    const __m512i z_s4_idx  = _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);
    for (int ix0 = 0; ix0 < nx; ix0 += rt) {
        const int rows = std::min(rt, nx - ix0);
        for (int r = 0; r < rows; ++r) {
            const block_nvfp4 * x = (const block_nvfp4 *) ((const char *) vx + (size_t) (ix0 + r) * bx);
            iqk_nvfp4_tile_block * p = panel.data() + (size_t) r * nb;
            for (int b = 0; b < nb; ++b) {
                __m512i   mag;
                __mmask64 neg;
                iqk_nvfp4_unpack_imm50(x + b, z_m0f, z_mag_lut, z_sign8, mag, neg);
                const __m512i w = _mm512_mask_sub_epi8(mag, neg, z_zero, mag);
                // seed = -128 * sum_k w_k per 4-lane group (|seed| <= 128*48, exact in int32)
                const __m512i seed = _mm512_sub_epi32(z_zero, _mm512_dpbusd_epi32(z_zero, z_m128, w));
                _mm512_store_si512((__m512i *) p[b].w, w);
                _mm512_store_si512((__m512i *) p[b].seed, seed);
                _mm512_store_ps(p[b].vw, iqk_nvfp4_wscale16(x[b].d, z_s4_idx));
            }
        }
        int iy = 0;
        for (; iy + 8 <= ny; iy += 8) iqk_nvfp4_tile_slice<8>(nb4, panel.data(), nb, rows, info, ix0, iy, da.data());
        switch (ny - iy) {
            case 7: iqk_nvfp4_tile_slice<7>(nb4, panel.data(), nb, rows, info, ix0, iy, da.data()); break;
            case 6: iqk_nvfp4_tile_slice<6>(nb4, panel.data(), nb, rows, info, ix0, iy, da.data()); break;
            case 5: iqk_nvfp4_tile_slice<5>(nb4, panel.data(), nb, rows, info, ix0, iy, da.data()); break;
            case 4: iqk_nvfp4_tile_slice<4>(nb4, panel.data(), nb, rows, info, ix0, iy, da.data()); break;
            case 3: iqk_nvfp4_tile_slice<3>(nb4, panel.data(), nb, rows, info, ix0, iy, da.data()); break;
            case 2: iqk_nvfp4_tile_slice<2>(nb4, panel.data(), nb, rows, info, ix0, iy, da.data()); break;
            case 1: iqk_nvfp4_tile_slice<1>(nb4, panel.data(), nb, rows, info, ix0, iy, da.data()); break;
            default: break;
        }
    }
}
#endif

bool iqk_set_kernels_legacy_quants(int ne00, int typeA, int typeB, std::array<mul_mat_t, IQK_MAX_NY>& kernels, mul_mat_t& func16) {

    if (ne00%QK8_0 != 0) return false;

#ifdef HAVE_FANCY_SIMD
    // C6-IQKQ8PF-FP16S + P5b (#30036): Q8_0 weights with Q8_0-rounded (fp16-scale) activations.
    if (typeB == GGML_TYPE_Q8_2_X4_H) {
        func16 = nullptr;
        if (typeA == GGML_TYPE_Q8_0) {
            if (iqk_q8_0_zmm_enabled()) {
                // Wave11: default ny=2..8 to K-paired 2-row (R<=6) / 1-row (R=7..8) instead of
                // 16-row zmm_fused (which opens 768 concurrent DRAM streams at 48T and thrashes DDR5-5600).
                // GGML_IQK_Q8_0_ZMM_ROWS: 2 (default: NR=2 R<=6 / NR=1 R>=7), 1 (NR=1 all), 4 (NR=4 R<=4 / NR=2 R>=5), 16 (legacy 16-row).
                static const int q8_zmm_mode = []() {
                    const char * r = getenv("GGML_IQK_Q8_0_ZMM_ROWS");
                    if (r != nullptr && r[0] != '\0') {
                        return atoi(r);
                    }
                    const char * s = getenv("GGML_IQK_Q8_0_ZMM_4ROW");
                    if (s != nullptr && s[0] != '\0') {
                        return (atoi(s) != 0) ? 4 : 16;
                    }
                    return 2;
                }();
                kernels[0] = mul_mat_q8_0_q8_2H_zmm_ny1;
                if (q8_zmm_mode == 1) {
                    kernels[1] = mul_mat_q8_0_q8_2H_zmm_kpaired<1, 2>;
                    kernels[2] = mul_mat_q8_0_q8_2H_zmm_kpaired<1, 3>;
                    kernels[3] = mul_mat_q8_0_q8_2H_zmm_kpaired<1, 4>;
                    kernels[4] = mul_mat_q8_0_q8_2H_zmm_kpaired<1, 5>;
                    kernels[5] = mul_mat_q8_0_q8_2H_zmm_kpaired<1, 6>;
                    kernels[6] = mul_mat_q8_0_q8_2H_zmm_kpaired<1, 7>;
                    kernels[7] = mul_mat_q8_0_q8_2H_zmm_kpaired<1, 8>;
                } else if (q8_zmm_mode == 2) {
                    kernels[1] = mul_mat_q8_0_q8_2H_zmm_kpaired<2, 2>;
                    kernels[2] = mul_mat_q8_0_q8_2H_zmm_kpaired<2, 3>;
                    kernels[3] = mul_mat_q8_0_q8_2H_zmm_kpaired<2, 4>;
                    kernels[4] = mul_mat_q8_0_q8_2H_zmm_kpaired<2, 5>;
                    kernels[5] = mul_mat_q8_0_q8_2H_zmm_kpaired<2, 6>;
                    kernels[6] = mul_mat_q8_0_q8_2H_zmm_kpaired<1, 7>;
                    kernels[7] = mul_mat_q8_0_q8_2H_zmm_kpaired<1, 8>;
                } else if (q8_zmm_mode == 4) {
                    kernels[1] = mul_mat_q8_0_q8_2H_zmm_kpaired<4, 2>;
                    kernels[2] = mul_mat_q8_0_q8_2H_zmm_kpaired<4, 3>;
                    kernels[3] = mul_mat_q8_0_q8_2H_zmm_kpaired<4, 4>;
                    kernels[4] = mul_mat_q8_0_q8_2H_zmm_kpaired<2, 5>;
                    kernels[5] = mul_mat_q8_0_q8_2H_zmm_kpaired<2, 6>;
                    kernels[6] = mul_mat_q8_0_q8_2H_zmm_kpaired<2, 7>;
                    kernels[7] = mul_mat_q8_0_q8_2H_zmm_kpaired<2, 8>;
                } else {
                    kernels[1] = mul_mat_q8_0_q8_2H_zmm_fused<2>;
                    kernels[2] = mul_mat_q8_0_q8_2H_zmm_fused<3>;
                    kernels[3] = mul_mat_q8_0_q8_2H_zmm_fused<4>;
                    kernels[4] = mul_mat_q8_0_q8_2H_zmm_fused<5>;
                    kernels[5] = mul_mat_q8_0_q8_2H_zmm_fused<6>;
                    kernels[6] = mul_mat_q8_0_q8_2H_zmm_fused<7>;
                    kernels[7] = mul_mat_q8_0_q8_2H_zmm_fused<8>;
                }
                return true;
            }
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_1_q8_2H_T, Q8_0_1_Unpacker, kernels)
            return true;
        }
        if (typeA == GGML_TYPE_Q8_0_R16U) {
            kernels[0] = mul_mat_q8_0_r16u_q8_2H<1>;
            kernels[1] = mul_mat_q8_0_r16u_q8_2H<2>;
            kernels[2] = mul_mat_q8_0_r16u_q8_2H<3>;
            kernels[3] = mul_mat_q8_0_r16u_q8_2H<4>;
            kernels[4] = mul_mat_q8_0_r16u_q8_2H<5>;
            kernels[5] = mul_mat_q8_0_r16u_q8_2H<6>;
            kernels[6] = nullptr;
            kernels[7] = nullptr;
            return true;
        }
        if (typeA == GGML_TYPE_Q8_0_R8) {
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q8_0_r8_q8_2H, kernels)
            return true;
        }
        if (typeA == GGML_TYPE_IQ4_NL) {   // Q38FN-GEMV2 + Wave 7B-1: fp16-scale activations for GGML_IQK_IQ4_NL
            if (iqk_iq4_nl_zmm_enabled()) {
                kernels[0] = mul_mat_iq4_nl_q8_2H_zmm_ny1;
                kernels[1] = mul_mat_iq4_nl_q8_2H_zmm_nyN<2>;
                kernels[2] = mul_mat_iq4_nl_q8_2H_zmm_nyN<3>;
                kernels[3] = mul_mat_iq4_nl_q8_2H_zmm_nyN<4>;
                kernels[4] = mul_mat_iq4_nl_q8_2H_zmm_nyN<5>;
                kernels[5] = mul_mat_iq4_nl_q8_2H_zmm_nyN<6>;
                kernels[6] = mul_mat_iq4_nl_q8_2H_zmm_nyN<7>;
                kernels[7] = mul_mat_iq4_nl_q8_2H_zmm_nyN<8>;
                return true;
            }
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_1_q8_2H_T, IQ4_NL_UnpackerU, kernels)
            return true;
        }
        if (typeA == GGML_TYPE_MXFP4) {    // DS41F #35a/#35e: fp16-scale activations for GGML_IQK_MXFP4
            if (iqk_mxfp4_zmm_enabled()) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
                if (iqk_fp4_vnni_bias_seed_enabled()) {   // OPT-190: ny=1 flat (BW-bound) -> keep default
                    kernels[0] = mul_mat_mxfp4_q8_2H_zmm_ny1;
                    kernels[1] = mul_mat_mxfp4_q8_2H_zmm_seed<2>;
                    kernels[2] = mul_mat_mxfp4_q8_2H_zmm_seed<3>;
                    kernels[3] = mul_mat_mxfp4_q8_2H_zmm_seed<4>;
                    kernels[4] = mul_mat_mxfp4_q8_2H_zmm_seed<5>;
                    kernels[5] = mul_mat_mxfp4_q8_2H_zmm_seed<6>;
                    kernels[6] = mul_mat_mxfp4_q8_2H_zmm_seed<7>;
                    kernels[7] = mul_mat_mxfp4_q8_2H_zmm_seed<8>;
                    return true;
                }
#endif
                kernels[0] = mul_mat_mxfp4_q8_2H_zmm_ny1;
                kernels[1] = mul_mat_mxfp4_q8_2H_zmm_nyN<2>;
                kernels[2] = mul_mat_mxfp4_q8_2H_zmm_nyN<3>;
                kernels[3] = mul_mat_mxfp4_q8_2H_zmm_nyN<4>;
                kernels[4] = mul_mat_mxfp4_q8_2H_zmm_nyN<5>;
                kernels[5] = mul_mat_mxfp4_q8_2H_zmm_nyN<6>;
                kernels[6] = mul_mat_mxfp4_q8_2H_zmm_nyN<7>;
                kernels[7] = mul_mat_mxfp4_q8_2H_zmm_nyN<8>;
                return true;
            }
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_1_q8_2H_T, MXFP4_Unpacker, kernels)
            return true;
        }
        if (typeA == GGML_TYPE_NVFP4) {    // Wave16: Zen 5 AVX-512 VNNI ZMM NVFP4 (ny=1..8)
            if (iqk_nvfp4_enabled() && ne00 % QK_NVFP4 == 0) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
                if (iqk_fp4_vnni_bias_seed_enabled()) {   // OPT-190: seed wins ny=2..4 only (ny=1 flat, ny>=5 regresses)
                    kernels[0] = mul_mat_nvfp4_q8_2H_zmm_ny1;
                    kernels[1] = mul_mat_nvfp4_q8_2H_zmm_seed<2>;
                    kernels[2] = mul_mat_nvfp4_q8_2H_zmm_seed<3>;
                    kernels[3] = mul_mat_nvfp4_q8_2H_zmm_seed<4>;
                    kernels[4] = mul_mat_nvfp4_q8_2H_zmm_nyN<5>;
                    kernels[5] = mul_mat_nvfp4_q8_2H_zmm_nyN<6>;
                    kernels[6] = mul_mat_nvfp4_q8_2H_zmm_nyN<7>;
                    kernels[7] = mul_mat_nvfp4_q8_2H_zmm_nyN<8>;
                    return true;
                }
#endif
                kernels[0] = mul_mat_nvfp4_q8_2H_zmm_ny1;
                kernels[1] = mul_mat_nvfp4_q8_2H_zmm_nyN<2>;
                kernels[2] = mul_mat_nvfp4_q8_2H_zmm_nyN<3>;
                kernels[3] = mul_mat_nvfp4_q8_2H_zmm_nyN<4>;
                kernels[4] = mul_mat_nvfp4_q8_2H_zmm_nyN<5>;
                kernels[5] = mul_mat_nvfp4_q8_2H_zmm_nyN<6>;
                kernels[6] = mul_mat_nvfp4_q8_2H_zmm_nyN<7>;
                kernels[7] = mul_mat_nvfp4_q8_2H_zmm_nyN<8>;
                return true;
            }
            return false;
        }
        return false;
    }
#endif

    auto expected_typeB = GGML_TYPE_Q8_2_X4;

    func16 = nullptr;

    switch (typeA) {
        case GGML_TYPE_Q4_0:
            set_functions<Q4_0_1_Unpacker>(kernels);
            break;
        case GGML_TYPE_Q4_1:
            set_functions<Q4_1_Unpacker>(kernels);
            break;
        case GGML_TYPE_Q5_0:
            set_functions<Q5_0_1_Unpacker>(kernels);
            break;
        case GGML_TYPE_Q5_1:
            set_functions<Q5_1_Unpacker>(kernels);
            break;
        case GGML_TYPE_Q6_0:
            set_functions<Q6_0_1_Unpacker>(kernels);
            break;
        case GGML_TYPE_Q8_0:
#ifdef HAVE_FANCY_SIMD
            set_functions<Q8_0_1_Unpacker>(kernels);
#else
            set_functions<Q8_0_Unpacker>(kernels);
#endif
            break;
        case GGML_TYPE_IQ4_NL:
#ifdef HAVE_FANCY_SIMD
            set_functions<IQ4_NL_UnpackerU>(kernels);
#else
            set_functions<IQ4_NL_UnpackerS>(kernels);
#endif
            break;
        case GGML_TYPE_MXFP4:
            set_functions<MXFP4_Unpacker>(kernels);
            break;
        case GGML_TYPE_Q4_0_R8:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q4_0_r8_q8_2, kernels)
#ifdef HAVE_FANCY_SIMD
            func16 = mul_mat_q4_0_r8_q8_2<16>;
#endif
            break;
        case GGML_TYPE_Q5_0_R4:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q5_0_r4_q8_2, kernels)
            break;
        case GGML_TYPE_Q6_0_R4:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q6_0_r4_q8_2, kernels)
            break;
#ifdef HAVE_FANCY_SIMD
        case GGML_TYPE_Q8_0_R16U:
            kernels[0] = mul_mat_q8_0_r16u_q8_2H<1, false>;
            kernels[1] = mul_mat_q8_0_r16u_q8_2H<2, false>;
            kernels[2] = mul_mat_q8_0_r16u_q8_2H<3, false>;
            kernels[3] = mul_mat_q8_0_r16u_q8_2H<4, false>;
            kernels[4] = mul_mat_q8_0_r16u_q8_2H<5, false>;
            kernels[5] = mul_mat_q8_0_r16u_q8_2H<6, false>;
            kernels[6] = nullptr;
            kernels[7] = nullptr;
            break;
#endif
        case GGML_TYPE_Q8_0_R8:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q8_0_r8_q8_2, kernels)
            break;
        case GGML_TYPE_IQ4_NL_R4:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_iq4_nl_r4_q8_2, kernels)
            break;
        case GGML_TYPE_Q8_1: // Note: we are misusing the Q8_1 type for Q8_1_R8
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q8_1_r8_q8_2, kernels)
            break;
        default:
            return false;
    }

    return ggml_type(typeB) == expected_typeB;
}

extern "C" IQK_API bool iqk_mxfp4_zmm_up_gate_rows(
        long Nx, long Ny, long ne00, int ne11,
        const void * Aup, const void * Agate, long strideA,
        const void * B, long strideB,
        float * C, long nb1, long nb2,
        const void * vrow_mapping, float limit,
        long first_x, long nrc_x) {
#ifdef HAVE_FANCY_SIMD
    if (!iqk_mxfp4_zmm_enabled() || Ny < 1 || Ny > 8 || ne00 <= 0 || ne00 % QK_MXFP4 != 0) {
        return false;
    }
    if (first_x < 0 || nrc_x < 0 || first_x + nrc_x > Nx) {
        return false;
    }
    if (nrc_x == 0) {
        return true;
    }
    DataInfo info{C + first_x, (const char *) B, (size_t) nb1 / sizeof(float), (size_t) strideB,
            0, ne11, (const mmid_row_mapping *) vrow_mapping, (size_t) nb2 / sizeof(float)};
    const char * pu = (const char *) Aup   + (size_t) first_x * (size_t) strideA;
    const char * pg = (const char *) Agate + (size_t) first_x * (size_t) strideA;
    switch (Ny) {
        case 1: mul_mat_mxfp4_q8_2H_zmm_up_gate_ny1   ((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 2: mul_mat_mxfp4_q8_2H_zmm_up_gate_nyN<2>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 3: mul_mat_mxfp4_q8_2H_zmm_up_gate_nyN<3>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 4: mul_mat_mxfp4_q8_2H_zmm_up_gate_nyN<4>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 5: mul_mat_mxfp4_q8_2H_zmm_up_gate_nyN<5>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 6: mul_mat_mxfp4_q8_2H_zmm_up_gate_nyN<6>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 7: mul_mat_mxfp4_q8_2H_zmm_up_gate_nyN<7>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 8: mul_mat_mxfp4_q8_2H_zmm_up_gate_nyN<8>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        default: return false;
    }
#else
    GGML_UNUSED(Nx); GGML_UNUSED(Ny); GGML_UNUSED(ne00); GGML_UNUSED(ne11);
    GGML_UNUSED(Aup); GGML_UNUSED(Agate); GGML_UNUSED(strideA);
    GGML_UNUSED(B); GGML_UNUSED(strideB); GGML_UNUSED(C);
    GGML_UNUSED(nb1); GGML_UNUSED(nb2); GGML_UNUSED(vrow_mapping);
    GGML_UNUSED(limit); GGML_UNUSED(first_x); GGML_UNUSED(nrc_x);
    return false;
#endif
}

extern "C" IQK_API bool iqk_nvfp4_zmm_up_gate_rows(
        long Nx, long Ny, long ne00, int ne11,
        const void * Aup, const void * Agate, long strideA,
        const void * B, long strideB,
        float * C, long nb1, long nb2,
        const void * vrow_mapping, float limit,
        long first_x, long nrc_x) {
#ifdef HAVE_FANCY_SIMD
    if (!iqk_nvfp4_enabled() || Ny < 1 || Ny > 8 || ne00 <= 0 || ne00 % QK_NVFP4 != 0) {
        return false;
    }
    if (first_x < 0 || nrc_x < 0 || first_x + nrc_x > Nx) {
        return false;
    }
    if (nrc_x == 0) {
        return true;
    }
    DataInfo info{C + first_x, (const char *) B, (size_t) nb1 / sizeof(float), (size_t) strideB,
            0, ne11, (const mmid_row_mapping *) vrow_mapping, (size_t) nb2 / sizeof(float)};
    const char * pu = (const char *) Aup   + (size_t) first_x * (size_t) strideA;
    const char * pg = (const char *) Agate + (size_t) first_x * (size_t) strideA;
    switch (Ny) {
        case 1: mul_mat_nvfp4_q8_2H_zmm_up_gate_ny1   ((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 2: mul_mat_nvfp4_q8_2H_zmm_up_gate_nyN<2>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 3: mul_mat_nvfp4_q8_2H_zmm_up_gate_nyN<3>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 4: mul_mat_nvfp4_q8_2H_zmm_up_gate_nyN<4>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 5: mul_mat_nvfp4_q8_2H_zmm_up_gate_nyN<5>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 6: mul_mat_nvfp4_q8_2H_zmm_up_gate_nyN<6>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 7: mul_mat_nvfp4_q8_2H_zmm_up_gate_nyN<7>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 8: mul_mat_nvfp4_q8_2H_zmm_up_gate_nyN<8>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        default: return false;
    }
#else
    GGML_UNUSED(Nx); GGML_UNUSED(Ny); GGML_UNUSED(ne00); GGML_UNUSED(ne11);
    GGML_UNUSED(Aup); GGML_UNUSED(Agate); GGML_UNUSED(strideA);
    GGML_UNUSED(B); GGML_UNUSED(strideB); GGML_UNUSED(C);
    GGML_UNUSED(nb1); GGML_UNUSED(nb2); GGML_UNUSED(vrow_mapping);
    GGML_UNUSED(limit); GGML_UNUSED(first_x); GGML_UNUSED(nrc_x);
    return false;
#endif
}

extern "C" IQK_API bool iqk_q8_0_zmm_up_gate_rows(
        long Nx, long Ny, long ne00, int ne11,
        const void * Aup, const void * Agate, long strideA,
        const void * B, long strideB,
        float * C, long nb1, long nb2,
        const void * vrow_mapping, float limit,
        long first_x, long nrc_x) {
#ifdef HAVE_FANCY_SIMD
    if (!iqk_cpu_fused_upgate_quants_enabled() || !iqk_q8_0_zmm_enabled() ||
            Ny < 1 || Ny > 8 || ne00 <= 0 || ne00 % QK8_0 != 0) {
        return false;
    }
    if (first_x < 0 || nrc_x < 0 || first_x + nrc_x > Nx) {
        return false;
    }
    if (nrc_x == 0) {
        return true;
    }
    DataInfo info{C + first_x, (const char *) B, (size_t) nb1 / sizeof(float), (size_t) strideB,
            0, ne11, (const mmid_row_mapping *) vrow_mapping, (size_t) nb2 / sizeof(float)};
    const char * pu = (const char *) Aup   + (size_t) first_x * (size_t) strideA;
    const char * pg = (const char *) Agate + (size_t) first_x * (size_t) strideA;
    switch (Ny) {
        case 1: mul_mat_q8_0_q8_2H_zmm_up_gate_kpaired<1>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 2: mul_mat_q8_0_q8_2H_zmm_up_gate_kpaired<2>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 3: mul_mat_q8_0_q8_2H_zmm_up_gate_kpaired<3>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 4: mul_mat_q8_0_q8_2H_zmm_up_gate_kpaired<4>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 5: mul_mat_q8_0_q8_2H_zmm_up_gate_kpaired<5>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 6: mul_mat_q8_0_q8_2H_zmm_up_gate_kpaired<6>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 7: mul_mat_q8_0_q8_2H_zmm_up_gate_kpaired<7>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 8: mul_mat_q8_0_q8_2H_zmm_up_gate_kpaired<8>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        default: return false;
    }
#else
    GGML_UNUSED(Nx); GGML_UNUSED(Ny); GGML_UNUSED(ne00); GGML_UNUSED(ne11);
    GGML_UNUSED(Aup); GGML_UNUSED(Agate); GGML_UNUSED(strideA);
    GGML_UNUSED(B); GGML_UNUSED(strideB); GGML_UNUSED(C);
    GGML_UNUSED(nb1); GGML_UNUSED(nb2); GGML_UNUSED(vrow_mapping);
    GGML_UNUSED(limit); GGML_UNUSED(first_x); GGML_UNUSED(nrc_x);
    return false;
#endif
}

#else
// ---------------------------- __aarch64__ ----------------------------------------------

namespace {

template <typename Block>
inline float16x4_t load_scales_q0(const Block * x, ggml_half * aux) {
    for (int k = 0; k < 4; ++k) aux[k] = x[k].d;
    return vld1_f16((const float16_t *)aux);
}

template <typename Block>
inline float16x8_t load_scales_q1(const Block * x, ggml_half * aux) {
    if constexpr (std::is_same_v<Block, block_q8_1>) {
        for (int k = 0; k < 4; ++k) { aux[k] = x[k].d; aux[k+4] = x[k].s; }
    } else {
        for (int k = 0; k < 4; ++k) { aux[k] = x[k].d; aux[k+4] = x[k].m; }
    }
    return vld1q_f16((const float16_t *)aux);
}

struct Q4LegacyBits {
    template <typename Block>
    inline void prepare(const Block * x) {
        for (int i = 0; i < 4; ++i) {
            auto q4bits = vld1q_u8(x[i].qs);
            b[2*i+0] = vreinterpretq_s8_u8(vandq_u8(q4bits, m4b));
            b[2*i+1] = vreinterpretq_s8_u8(vshrq_n_u8(q4bits, 4));
        }
    }
    inline void prepare1(const uint8_t * qs, int8x16_t * q) const {
        auto q4bits = vld1q_u8(qs);
        q[0] = vreinterpretq_s8_u8(vandq_u8(q4bits, m4b));
        q[1] = vreinterpretq_s8_u8(vshrq_n_u8(q4bits, 4));
    }
    inline void prepare1(const uint8_t * qs) {
        prepare1(qs, b);
    }
    const uint8x16_t m4b = vdupq_n_u8(0xf);
    int8x16_t b[8];
};

// One would think this commented out version would do better than the one below
// because it offers more opportunities to execute instructions in parallel.
// Instead, it runs significantly slower. Why? If the compiler is running out of vector registers
// cannot it just do the sequential version below on its own?
//inline int32x4_t sum_4_blocks(const int8x16_t * b, const int8_t * qs) {
//    const auto q8b_1 = vld1q_s8_x2(qs + 0);
//    auto p12 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b[0], q8b_1.val[0]), b[1], q8b_1.val[1]);
//    const auto q8b_2 = vld1q_s8_x2(qs + 32);
//    auto p34 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b[2], q8b_2.val[0]), b[3], q8b_2.val[1]);
//    auto p1234 = vpaddq_s32(p12, p34);
//    const auto q8b_3 = vld1q_s8_x2(qs + 64);
//    auto p56 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b[4], q8b_3.val[0]), b[5], q8b_3.val[1]);
//    const auto q8b_4 = vld1q_s8_x2(qs + 96);
//    auto p78 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b[6], q8b_4.val[0]), b[7], q8b_4.val[1]);
//    return vpaddq_s32(p1234, vpaddq_s32(p56, p78));
//}

inline int32x4_t sum_4_blocks(const int8x16_t * b, const int8_t * qs) {
    auto q8b = vld1q_s8_x2(qs + 0);
    auto p12 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b[0], q8b.val[0]), b[1], q8b.val[1]);
    q8b = vld1q_s8_x2(qs + 32);
    auto p34 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b[2], q8b.val[0]), b[3], q8b.val[1]);
    auto p1234 = vpaddq_s32(p12, p34);
    q8b = vld1q_s8_x2(qs + 64);
    auto p56 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b[4], q8b.val[0]), b[5], q8b.val[1]);
    q8b = vld1q_s8_x2(qs + 96);
    auto p78 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b[6], q8b.val[0]), b[7], q8b.val[1]);
    return vpaddq_s32(p1234, vpaddq_s32(p56, p78));
}

inline int32x4x2_t sum_4_blocks(const int8x16_t * b1, const int8x16_t * b2, const int8_t * qs) {
    auto q8b = vld1q_s8_x2(qs + 0);
    auto p12_1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b1[0], q8b.val[0]), b1[1], q8b.val[1]);
    auto p12_2 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b2[0], q8b.val[0]), b2[1], q8b.val[1]);
    q8b = vld1q_s8_x2(qs + 32);
    auto p34_1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b1[2], q8b.val[0]), b1[3], q8b.val[1]);
    auto p34_2 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b2[2], q8b.val[0]), b2[3], q8b.val[1]);
    auto p1234_1 = vpaddq_s32(p12_1, p34_1);
    auto p1234_2 = vpaddq_s32(p12_2, p34_2);
    q8b = vld1q_s8_x2(qs + 64);
    auto p56_1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b1[4], q8b.val[0]), b1[5], q8b.val[1]);
    auto p56_2 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b2[4], q8b.val[0]), b2[5], q8b.val[1]);
    q8b = vld1q_s8_x2(qs + 96);
    auto p78_1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b1[6], q8b.val[0]), b1[7], q8b.val[1]);
    auto p78_2 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b2[6], q8b.val[0]), b2[7], q8b.val[1]);
    auto p5678_1 = vpaddq_s32(p56_1, p78_1);
    auto p5678_2 = vpaddq_s32(p56_2, p78_2);
    return { vpaddq_s32(p1234_1, p5678_1), vpaddq_s32(p1234_2, p5678_2)};
}

template <int nrc> struct Q80 {

    constexpr static int nrc_y = nrc;

    Q80(const DataInfo& info) {
        for (int iy = 0; iy < nrc_y; ++iy) y[iy] = (const block_q8_0 *)info.src1_row(iy);
    }

    inline const int8_t * quant_data(int iy, int i) const {
        const block_q8_0_x4 * y4 = (const block_q8_0_x4 *)y[iy] + i;
        return y4->qs;
    }

    inline float16x4_t load_scales(int iy, int i) const {
        const block_q8_0_x4 * y4 = (const block_q8_0_x4 *)y[iy] + i;
        return vld1_f16((const float16_t *)y4->d);
    }

    template <typename Dequantizer>
    inline void process_scales(int i, Dequantizer& deq, float16x4_t * sc16, float32x4_t * /*acc*/) const {
        auto qx_scales = deq.new_block(i);
        for (int iy = 0; iy < nrc; ++iy) {
            auto q8_scales = load_scales(iy, i);
            sc16[iy] = vmul_f16(qx_scales, q8_scales);
        }
    }

    template <typename Dequantizer>
    inline void process_scales(int i, Dequantizer& deq1, Dequantizer& deq2, float16x4_t * sc16, float32x4_t * /*acc*/) const {
        auto qx_scales_1 = deq1.new_block(i);
        auto qx_scales_2 = deq2.new_block(i);
        for (int iy = 0; iy < nrc; ++iy) {
            auto q8_scales = load_scales(iy, i);
            sc16[iy      ] = vmul_f16(qx_scales_1, q8_scales);
            sc16[iy+nrc_y] = vmul_f16(qx_scales_2, q8_scales);
        }
    }

    template <typename Dequantizer>
    inline void process_1_block(int i, Dequantizer& deq, float32x4_t * acc) const {
        deq.prepare1(i);
        float d = deq.block_scale(i);
        for (int iy = 0; iy < nrc; ++iy) {
            auto q8b = vld1q_s8_x2(y[iy][i].qs);
            auto p = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), deq.bits.b[0], q8b.val[0]), deq.bits.b[1], q8b.val[1]);
            acc[iy] = vmlaq_f32(acc[iy], vdupq_n_f32(d*GGML_FP16_TO_FP32(y[iy][i].d)), vcvtq_f32_s32(p));
        }
    }

    const block_q8_0 * y[nrc_y];
};

template <int nrc> struct Q81 {

    constexpr static int nrc_y = nrc;

    Q81(const DataInfo& info) {
        for (int iy = 0; iy < nrc_y; ++iy) y[iy] = (const block_q8_1 *)info.src1_row(iy);
    }

    inline const int8_t * quant_data(int iy, int i) const {
        const block_q8_1_x4 * y4 = (const block_q8_1_x4 *)y[iy] + i;
        return y4->qs;
    }

    inline float16x8_t load_scales(int iy, int i) const {
        const block_q8_1_x4 * y4 = (const block_q8_1_x4 *)y[iy] + i;
        return vld1q_f16((const float16_t *)y4->d);
    }

    template <typename Dequantizer>
    inline void process_scales(int i, Dequantizer& deq, float16x4_t * sc16, float32x4_t * acc) const {
        auto qx_scales = deq.new_block(i);
        for (int iy = 0; iy < nrc; ++iy) {
            auto q8_scales = load_scales(iy, i);
            auto m = vmul_f16(vget_high_f16(qx_scales), vget_high_f16(q8_scales));
            acc[iy] = vaddq_f32(acc[iy], vcvt_f32_f16(m));
            sc16[iy] = vmul_f16(vget_low_f16(qx_scales), vget_low_f16(q8_scales));
        }
    }

    template <typename Dequantizer>
    inline void process_scales(int i, Dequantizer& deq1, Dequantizer& deq2, float16x4_t * sc16, float32x4_t * acc) const {
        auto qx_scales_1 = deq1.new_block(i);
        auto qx_scales_2 = deq2.new_block(i);
        for (int iy = 0; iy < nrc; ++iy) {
            auto q8_scales = load_scales(iy, i);
            auto q8_scales_l = vget_low_f16(q8_scales);
            auto q8_scales_h = vget_high_f16(q8_scales);
            auto m1 = vmul_f16(vget_high_f16(qx_scales_1), q8_scales_h);
            auto m2 = vmul_f16(vget_high_f16(qx_scales_2), q8_scales_h);
            acc[iy       ] = vaddq_f32(acc[iy      ], vcvt_f32_f16(m1));
            acc[iy+nrc_y ] = vaddq_f32(acc[iy+nrc_y], vcvt_f32_f16(m2));
            sc16[iy      ] = vmul_f16(vget_low_f16(qx_scales_1), q8_scales_l);
            sc16[iy+nrc_y] = vmul_f16(vget_low_f16(qx_scales_2), q8_scales_l);
        }
    }

    template <typename Dequantizer>
    inline void process_1_block(int i, Dequantizer& deq, float32x4_t * acc) const {
        deq.prepare1(i);
        float d = GGML_FP16_TO_FP32(deq.x[i].d), m = 0.25f*GGML_FP16_TO_FP32(deq.x[i].m);
        for (int iy = 0; iy < nrc; ++iy) {
            auto q8b = vld1q_s8_x2(y[iy][i].qs);
            auto p = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), deq.bits.b[0], q8b.val[0]), deq.bits.b[1], q8b.val[1]);
            acc[iy] = vmlaq_f32(acc[iy], vdupq_n_f32(d*GGML_FP16_TO_FP32(y[iy][i].d)), vcvtq_f32_s32(p));
            acc[iy] = vaddq_f32(acc[iy], vdupq_n_f32(m*GGML_FP16_TO_FP32(y[iy][i].s)));
        }
    }

    const block_q8_1 * y[nrc_y];
};

template <typename block_q>
struct BaseLegacyDequantizer {

    BaseLegacyDequantizer(const void * vx, size_t bx) : vx(vx), x(nullptr), bx(bx) {}

    inline void new_row(int ix) { x = (const block_q *)((const char *)vx + bx*ix); }

    Q4LegacyBits bits;

    const void * vx;
    const block_q * x;
    size_t bx;
};

struct DequantizerQ40 final : public BaseLegacyDequantizer<block_q4_0> {

    DequantizerQ40(const void * vx, size_t bx) : BaseLegacyDequantizer(vx, bx) {}

    inline void prepare1(int i, int8x16_t * q) const {
        bits.prepare1(x[i].qs, q);
        q[0] = vaddq_s8(q[0], m8);
        q[1] = vaddq_s8(q[1], m8);
    }
    inline void prepare1(int i) {
        prepare1(i, bits.b);
    }

    inline float16x4_t new_block(int i) {
        ggml_half aux[4];
        for (int k = 0; k < 4; ++k) {
            aux[k] = x[4*i+k].d;
            prepare1(4*i+k, bits.b + 2*k);
        }
        return vld1_f16((const float16_t *)aux);
    }

    inline float block_scale(int i) const { return GGML_FP16_TO_FP32(x[i].d); }

    const int8x16_t m8 = vdupq_n_s8(-8);
    //ggml_half aux[4];
};

struct DequantizerQ60 final : public BaseLegacyDequantizer<block_q6_0> {

    DequantizerQ60(const void * vx, size_t bx) : BaseLegacyDequantizer(vx, bx) {}

    inline void prepare1(int i, int8x16_t * q) const {
        bits.prepare1(x[i].qs, q);
        auto qh8 = vld1_u8(x[i].qh);
        auto qh  = vcombine_u8(vshl_n_u8(qh8, 4), qh8);
        q[0] = vaddq_s8(vorrq_u8(q[0], vandq_u8(qh, hmask)), m32);
        q[1] = vaddq_s8(vorrq_u8(q[1], vandq_u8(vshrq_n_u8(qh, 2), hmask)), m32);
    }
    inline void prepare1(int i) {
        prepare1(i, bits.b);
    }

    inline float16x4_t new_block(int i) {
        ggml_half aux[4];
        for (int k = 0; k < 4; ++k) {
            aux[k] = x[4*i+k].d;
            prepare1(4*i+k, bits.b + 2*k);
        }
        return vld1_f16((const float16_t *)aux);
    }
    inline float block_scale(int i) const { return GGML_FP16_TO_FP32(x[i].d); }

    const int8x16_t m32 = vdupq_n_s8(-32);
    const uint8x16_t hmask = vdupq_n_u8(0x30);
};

struct DequantizerIQ4NL final : public BaseLegacyDequantizer<block_iq4_nl> {

    DequantizerIQ4NL(const void * vx, size_t bx) : BaseLegacyDequantizer(vx, bx) {}

    inline void prepare1(int i, int8x16_t * q) const {
        bits.prepare1(x[i].qs, q);
        q[0] = vqtbl1q_s8(values, q[0]);
        q[1] = vqtbl1q_s8(values, q[1]);
    }
    inline void prepare1(int i) {
        prepare1(i, bits.b);
    }

    inline float16x4_t new_block(int i) {
        ggml_half aux[4];
        for (int k = 0; k < 4; ++k) {
            aux[k] = x[4*i+k].d;
            prepare1(4*i+k, bits.b + 2*k);
        }
        return vld1_f16((const float16_t *)aux);
    }
    static int8x16_t load_values() {
        static const int8_t iq4nl_values[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        return vld1q_s8(iq4nl_values);
    }
    inline float block_scale(int i) const { return GGML_FP16_TO_FP32(x[i].d); }

    const int8x16_t values = load_values();
};

struct DequantizerMXFP4 final : public BaseLegacyDequantizer<block_mxfp4> {

    DequantizerMXFP4(const void * vx, size_t bx) : BaseLegacyDequantizer(vx, bx) {}

    inline void prepare1(int i, int8x16_t * q) const {
        bits.prepare1(x[i].qs, q);
        q[0] = vqtbl1q_s8(values, q[0]);
        q[1] = vqtbl1q_s8(values, q[1]);
    }
    inline void prepare1(int i) {
        prepare1(i, bits.b);
    }

    inline float16x4_t new_block(int i) {
        float aux[4];
        for (int k = 0; k < 4; ++k) {
            aux[k] = GGML_E8M0_TO_FP32_HALF(x[4*i+k].e);
            prepare1(4*i+k, bits.b + 2*k);
        }
        return vcvt_f16_f32(vld1q_f32(aux));
    }
    static int8x16_t load_values() {
        return vld1q_s8(kvalues_mxfp4);
    }
    inline float block_scale(int i) const { return GGML_E8M0_TO_FP32_HALF(x[i].e); }

    const int8x16_t values = load_values();
};

struct DequantizerQ41 : public BaseLegacyDequantizer<block_q4_1> {

    DequantizerQ41(const void * vx, size_t bx) : BaseLegacyDequantizer(vx, bx) {}

    inline void prepare1(int i) {
        bits.prepare1(x[i].qs);
    }

    inline float16x8_t new_block(int i) {
        uint32_t aux32[4];
        const uint32_t * s32 = (const uint32_t *)&x[4*i].d;
        for (int k = 0; k < 4; ++k) {
            aux32[k] = *s32; s32 += sizeof(block_q4_1)/4;
            bits.prepare1(x[4*i+k].qs, bits.b + 2*k);
        }
        return vreinterpretq_f16_u8(vqtbl1q_u8(vld1q_u8((const uint8_t *)aux32), vreinterpretq_u8_u64(shuffle)));
    }
    // Leaving this commented out attempt to be reminded that I already tried this.
    // It has basically the same performance as the version above.
    //inline float16x8_t new_block(int i) {
    //    uint32x4_t scales = {};
    //    const block_q4_1 * xi = x + 4*i;
    //    const uint32_t * s32 = (const uint32_t *)&xi->d;
    //    scales = vsetq_lane_u32(*s32, scales, 0); s32 += sizeof(block_q4_1)/4;
    //    bits.prepare1(xi[0].qs, bits.b + 0);
    //    scales = vsetq_lane_u32(*s32, scales, 1); s32 += sizeof(block_q4_1)/4;
    //    bits.prepare1(xi[1].qs, bits.b + 2);
    //    scales = vsetq_lane_u32(*s32, scales, 2); s32 += sizeof(block_q4_1)/4;
    //    bits.prepare1(xi[2].qs, bits.b + 4);
    //    scales = vsetq_lane_u32(*s32, scales, 3);
    //    bits.prepare1(xi[3].qs, bits.b + 6);
    //    return vreinterpretq_f16_u8(vqtbl1q_u8(vreinterpretq_u8_u32(scales), vreinterpretq_u8_u64(shuffle)));
    //}

    const uint64x2_t shuffle = {0x0d0c090805040100, 0x0f0e0b0a07060302};
};

struct HighBit5Legacy {
    inline uint8x16_t to_bytes(const uint8_t * qh) const {
        uint8x16_t h = vqtbl1q_u8(vreinterpretq_u8_u16(vdupq_n_u16(*(const uint16_t *)qh)), shuffle);
        return vceqq_u8(vandq_u8(h, vreinterpretq_u8_u64(mask)), vreinterpretq_u8_u64(mask));
    }
    inline uint8x16_t to_negated_bytes(const uint8_t * qh) const {
        uint8x16_t h = vqtbl1q_u8(vreinterpretq_u8_u16(vdupq_n_u16(*(const uint16_t *)qh)), shuffle);
        return vceqq_u8(vandq_u8(h, vreinterpretq_u8_u64(mask)), vdupq_n_u8(0));
    }
    const uint64x2_t mask = vdupq_n_u64(0x8040201008040201);
    const uint8x16_t shuffle = vcombine_u8(vdup_n_u8(0), vdup_n_u8(1));
};

struct DequantizerQ50 final : public BaseLegacyDequantizer<block_q5_0> {

    DequantizerQ50(const void * vx, size_t bx) : BaseLegacyDequantizer(vx, bx) {}

    inline void prepare1(int i, int8x16_t * q) const {
        bits.prepare1(x[i].qs, q);
        auto qh = x[i].qh;
        q[0] = vreinterpretq_s8_u8(vorrq_u8(vreinterpretq_u8_s8(q[0]), vandq_u8(mh, hbits.to_negated_bytes(qh+0))));
        q[1] = vreinterpretq_s8_u8(vorrq_u8(vreinterpretq_u8_s8(q[1]), vandq_u8(mh, hbits.to_negated_bytes(qh+2))));
    }
    inline void prepare1(int i) {
        prepare1(i, bits.b);
    }

    inline float16x4_t new_block(int i) {
        ggml_half aux[4];
        for (int k = 0; k < 4; ++k) {
            aux[k] = x[4*i+k].d;
            prepare1(4*i+k, bits.b + 2*k);
        }
        return vld1_f16((const float16_t *)aux);
    }
    inline float block_scale(int i) const { return GGML_FP16_TO_FP32(x[i].d); }

    HighBit5Legacy hbits;

    const uint8x16_t mh = vdupq_n_u8(0xf0);

};

struct DequantizerQ80 final : public BaseLegacyDequantizer<block_q8_0> {

    DequantizerQ80(const void * vx, size_t bx) : BaseLegacyDequantizer(vx, bx) {}

    inline void prepare1(int i) {
        bits.b[0] = vld1q_s8(x[i].qs);
        bits.b[1] = vld1q_s8(x[i].qs+16);
    }

    inline float16x4_t new_block(int i) {
        ggml_half aux[4];
        for (int k = 0; k < 4; ++k) {
            aux[k] = x[4*i+k].d;
            bits.b[2*k+0] = vld1q_s8(x[4*i+k].qs);
            bits.b[2*k+1] = vld1q_s8(x[4*i+k].qs+16);
        }
        return vld1_f16((const float16_t *)aux);
    }
    inline float block_scale(int i) const { return GGML_FP16_TO_FP32(x[i].d); }

};

// TODO: handle case where row size is not a multiple of 128
struct DequantizerQ80_x4 final : public BaseLegacyDequantizer<block_q8_0_x4> {

    DequantizerQ80_x4(const void * vx, size_t bx) : BaseLegacyDequantizer(vx, bx) {}

    inline void prepare1(int i) {
        bits.b[0] = vld1q_s8(x[i].qs);
        bits.b[1] = vld1q_s8(x[i].qs+16);
    }

    inline float16x4_t new_block(int i) {
        auto scale = vld1_f16((const float16_t *)x[i].d);
        for (int k = 0; k < 4; ++k) {
            bits.b[2*k+0] = vld1q_s8(x[i].qs+32*k);
            bits.b[2*k+1] = vld1q_s8(x[i].qs+32*k+16);
        }
        return scale;
    }

};

struct DequantizerQ51 final : public BaseLegacyDequantizer<block_q5_1> {

    DequantizerQ51(const void * vx, size_t bx) : BaseLegacyDequantizer(vx, bx) {}

    inline void prepare1(int i, int8x16_t * q) const {
        bits.prepare1(x[i].qs, q);
        auto qh = x[i].qh;
        q[0] = vreinterpretq_s8_u8(vorrq_u8(vreinterpretq_u8_s8(q[0]), vandq_u8(mh, hbits.to_bytes(qh+0))));
        q[1] = vreinterpretq_s8_u8(vorrq_u8(vreinterpretq_u8_s8(q[1]), vandq_u8(mh, hbits.to_bytes(qh+2))));
    }
    inline void prepare1(int i) {
        bits.prepare1(x[i].qs, bits.b);
    }

    inline float16x8_t new_block(int i) {
        uint32_t aux32[4];
        const uint32_t * s32 = (const uint32_t *)&x[4*i].d;
        for (int k = 0; k < 4; ++k) {
            aux32[k] = *s32; s32 += sizeof(block_q5_1)/4;
            prepare1(4*i+k, bits.b + 2*k);
        }
        return vreinterpretq_f16_u8(vqtbl1q_u8(vld1q_u8((const uint8_t *)aux32), vreinterpretq_u8_u64(shuffle)));
    }

    HighBit5Legacy hbits;

    const uint8x16_t mh = vdupq_n_u8(0x10);
    const uint64x2_t shuffle = {0x0d0c090805040100, 0x0f0e0b0a07060302};

};

template <typename Dequantizer, typename Q8>
inline void sum_4(int i, Dequantizer& deq, const Q8& q8, const float16x4_t * sc16, float32x4_t * acc) {
    for (int iy = 0; iy < Q8::nrc_y; ++iy) {
        auto pall = sum_4_blocks(deq.bits.b, q8.quant_data(iy, i));
        auto scale = vcvt_f32_f16(sc16[iy]);
        acc[iy] = vmlaq_f32(acc[iy], scale, vcvtq_f32_s32(pall));
    }
}

template <typename Dequantizer, typename Q8>
inline void sum_4(int i, Dequantizer& deq1, Dequantizer& deq2, const Q8& q8, const float16x4_t * sc16, float32x4_t * acc) {
    for (int iy = 0; iy < Q8::nrc_y; ++iy) {
        auto pall = sum_4_blocks(deq1.bits.b, deq2.bits.b, q8.quant_data(iy, i));
        auto scale1 = vcvt_f32_f16(sc16[iy]);
        auto scale2 = vcvt_f32_f16(sc16[iy+Q8::nrc_y]);
        acc[iy] = vmlaq_f32(acc[iy], scale1, vcvtq_f32_s32(pall.val[0]));
        acc[iy+Q8::nrc_y] = vmlaq_f32(acc[iy+Q8::nrc_y], scale2, vcvtq_f32_s32(pall.val[1]));
    }
}

template <typename Dequantizer, typename Q8>
inline void mul_mat_qX_Y_q8_Y(int n, Dequantizer& deq, Q8& q8, const DataInfo& info, int nrc_x) {
    const int nb = n / QK4_1;

    float16x4_t sc16[Q8::nrc_y];

    for (int ix = 0; ix < nrc_x; ++ix) {

        deq.new_row(ix);

        float32x4_t acc[Q8::nrc_y];
        for (int iy = 0; iy < Q8::nrc_y; ++iy) acc[iy] = vdupq_n_f32(0.f);

        for (int i = 0; i < nb/4; ++i) {
            q8.process_scales(i, deq, sc16, acc);
            sum_4(i, deq, q8, sc16, acc);
        }
        for (int i = 4*(nb/4); i < nb; ++i) {
            q8.process_1_block(i, deq, acc);
        }

        for (int iy = 0; iy < Q8::nrc_y; ++iy) {
            info.store(ix, iy, vaddvq_f32(acc[iy]));
        }
    }
}

template <typename Dequantizer, typename Q8>
inline void mul_mat_qX_Y_q8_Y_IK(int n, Dequantizer& deq1, Dequantizer& deq2, Q8& q8, const DataInfo& info, int nrc_x) {
    const int nb = n / QK4_1;

    float16x4_t sc16[2*Q8::nrc_y];
    float32x4_t acc[2*Q8::nrc_y];

    for (int ix = 0; ix < nrc_x; ix += 2) {

        deq1.new_row(ix+0);
        deq2.new_row(ix+1);

        for (int iy = 0; iy < 2*Q8::nrc_y; ++iy) acc[iy] = vdupq_n_f32(0.f);

        for (int i = 0; i < nb/4; ++i) {
            q8.process_scales(i, deq1, deq2, sc16, acc);
            sum_4(i, deq1, deq2, q8, sc16, acc);
        }
        //for (int i = 4*(nb/4); i < nb; ++i) {
        //    q8.process_1_block(i, deq, acc);
        //}

        for (int iy = 0; iy < Q8::nrc_y; ++iy) {
            info.store(ix+0, iy, vaddvq_f32(acc[iy]));
            info.store(ix+1, iy, vaddvq_f32(acc[iy+Q8::nrc_y]));
        }
    }
}

template <typename Dequantizer, typename Q8>
inline void mul_mat_qX_Y_q8_Y_1(int n, Dequantizer& deq1, Dequantizer& deq2, Q8& q8, const DataInfo& info, int nrc_x) {
    const int nb = n / QK4_1;

    float16x4_t sc16[2];

    for (int ix = 0; ix < nrc_x; ++ix) {

        deq1.new_row(ix);
        deq2.new_row(ix);

        float32x4_t acc[2] = { vdupq_n_f32(0.f), vdupq_n_f32(0.f) };

        for (int i = 0; i < nb/8; ++i) {
            q8.process_scales(2*i+0, deq1, sc16+0, acc+0);
            q8.process_scales(2*i+1, deq2, sc16+1, acc+1);
            sum_4(2*i+0, deq1, q8, sc16+0, acc+0);
            sum_4(2*i+1, deq2, q8, sc16+1, acc+1);
        }
        for (int i = 2*(nb/8); i < nb/4; ++i) {
            q8.process_scales(i, deq1, sc16, acc);
            sum_4(i, deq1, q8, sc16, acc);
        }
        //for (int i = 4*(nb/4); i < nb; ++i) {
        //    q8.process_1_block(i, deq1, acc);
        //}

        info.store(ix, 0, vaddvq_f32(vaddq_f32(acc[0], acc[1])));
    }
}

template <typename Dequantizer, int nrc_y>
static void mul_mat_qX_1_q8_1(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    Q81<nrc_y> q8(info);
    if constexpr (nrc_y == 1) {
        Dequantizer deq1(vx, bx), deq2(vx, bx);
        mul_mat_qX_Y_q8_Y_1(n, deq1, deq2, q8, info, nrc_x);
    } else {
        if (nrc_x%2 == 0 && n%128 == 0) {
            Dequantizer deq1(vx, bx), deq2(vx, bx);
            mul_mat_qX_Y_q8_Y_IK(n, deq1, deq2, q8, info, nrc_x);
        } else {
            Dequantizer deq(vx, bx);
            mul_mat_qX_Y_q8_Y(n, deq, q8, info, nrc_x);
        }
    }
}

template <typename Dequantizer, int nrc_y>
static void mul_mat_qX_0_q8_0(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    Q80<nrc_y> q8(info);
    if constexpr (nrc_y == 1) {
        Dequantizer deq1(vx, bx), deq2(vx, bx);
        mul_mat_qX_Y_q8_Y_1(n, deq1, deq2, q8, info, nrc_x);
    } else {
        if (nrc_x%2 == 0 && n%128 == 0) {
            Dequantizer deq1(vx, bx), deq2(vx, bx);
            mul_mat_qX_Y_q8_Y_IK(n, deq1, deq2, q8, info, nrc_x);
        } else {
            Dequantizer deq(vx, bx);
            mul_mat_qX_Y_q8_Y(n, deq, q8, info, nrc_x);
        }
    }
}

template <typename Dequantizer>
static void mul_mat_qX_1_q8_1_1(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    Dequantizer deq1(vx, bx), deq2(vx, bx);
    Q81<1> q8(info);
    mul_mat_qX_Y_q8_Y_1(n, deq1, deq2, q8, info, nrc_x);
}

template <typename Dequantizer>
static void mul_mat_qX_0_q8_0_1(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    Dequantizer deq1(vx, bx), deq2(vx, bx);
    Q80<1> q8(info);
    mul_mat_qX_Y_q8_Y(n, deq1, deq2, q8, info, nrc_x);
}

template <typename Dequantizer, int nrc_y>
void mul_mat_qx_r4_q8_0(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%4 == 0);
    Q8<nrc_y, block_q8_0_x4> q8(info);
    Dequantizer deq(vx, bx);
    int nb = n / QK4_NL;
    int8x16_t qx[8];
    float d8[4*nrc_y];
    float32x4_t acc[nrc_y] = {};
    for (int ix = 0; ix < nrc_x; ix += 4) {
        deq.new_row(ix);
        for (int ib4 = 0; ib4 < nb/4; ++ib4) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                vst1q_f32(d8+4*iy, vcvt_f32_f16(vld1_f16((const float16_t *)q8.y[iy][ib4].d)));
            }
            for (int k = 0; k < 4; ++k) {
                auto scales = deq.prepare(4*ib4+k, qx);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto y = vld1q_s8_x2(q8.y[iy][ib4].qs+32*k);
                    auto sumi = interleaved_dotq(qx, y);
                    auto d4d8 = vmulq_f32(scales, vdupq_n_f32(d8[4*iy+k]));
                    acc[iy] = vfmaq_f32(acc[iy], d4d8, vcvtq_f32_s32(sumi));
                }
            }
        }
        for (int ib = 4*(nb/4); ib < nb; ++ib) {
            auto scales = deq.prepare(ib, qx);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto qy = (const block_q8_0 *)q8.y[iy];
                auto y = vld1q_s8_x2(qy[ib].qs);
                auto sumi = interleaved_dotq(qx, y);
                auto d4d8 = vmulq_f32(scales, vdupq_n_f32(GGML_FP16_TO_FP32(qy[ib].d)));
                acc[iy] = vfmaq_f32(acc[iy], d4d8, vcvtq_f32_s32(sumi));
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, deq.result(acc[iy]));
            acc[iy] = vdupq_n_f32(0.f);
        }
    }
}

template <typename Dequantizer, int nrc_y>
void mul_mat_qx_r8_q8_0(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%8 == 0);
    Q8<nrc_y, block_q8_0_x4> q8(info);
    Dequantizer deq(vx, bx);
    int nb = n / QK4_NL;
    int8x16_t qx[16];
    float d8[4*nrc_y];
    float32x4_t acc[2*nrc_y] = {};
    for (int ix = 0; ix < nrc_x; ix += 8) {
        deq.new_row(ix);
        for (int ib4 = 0; ib4 < nb/4; ++ib4) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                vst1q_f32(d8+4*iy, vcvt_f32_f16(vld1_f16((const float16_t *)q8.y[iy][ib4].d)));
            }
            for (int k = 0; k < 4; ++k) {
                auto scales = deq.prepare(ib4, k, qx);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto y = vld1q_s8_x2(q8.y[iy][ib4].qs+32*k);
                    auto sumi1 = interleaved_dotq(qx+0, y);
                    auto sumi2 = interleaved_dotq(qx+8, y);
                    auto dy = vdupq_n_f32(d8[4*iy+k]);
                    acc[2*iy+0] = vfmaq_f32(acc[2*iy+0], vmulq_f32(scales.val[0], dy), vcvtq_f32_s32(sumi1));
                    acc[2*iy+1] = vfmaq_f32(acc[2*iy+1], vmulq_f32(scales.val[1], dy), vcvtq_f32_s32(sumi2));
                }
            }
        }
        for (int ib = 4*(nb/4); ib < nb; ++ib) {
            auto scales = deq.prepare(ib, 0, qx);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto qy = (const block_q8_0 *)q8.y[iy];
                auto y = vld1q_s8_x2(qy[ib].qs);
                auto sumi1 = interleaved_dotq(qx+0, y);
                auto sumi2 = interleaved_dotq(qx+8, y);
                auto dy = vdupq_n_f32(GGML_FP16_TO_FP32(qy[ib].d));
                acc[2*iy+0] = vfmaq_f32(acc[2*iy+0], vmulq_f32(scales.val[0], dy), vcvtq_f32_s32(sumi1));
                acc[2*iy+1] = vfmaq_f32(acc[2*iy+1], vmulq_f32(scales.val[1], dy), vcvtq_f32_s32(sumi2));
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix+0, iy, deq.result(acc[2*iy+0]));
            info.store(ix+4, iy, deq.result(acc[2*iy+1]));
            acc[2*iy] = acc[2*iy+1] = vdupq_n_f32(0.f);
        }
    }
}

struct IQ4_NL_R4_Dequantizer {
    IQ4_NL_R4_Dequantizer(const void * vx, size_t bx) : cx((const char *)vx), bx(bx), values(vld1q_s8(iq4k_values)) {}
    inline void new_row(int ix) { iq4 = (const block_iq4_nl_r4 *)(cx + ix*bx); }
    inline float32x4_t prepare(int ib, int8x16_t * qx) const {
        auto scales = vcvt_f32_f16(vld1_f16((const float16_t *)iq4[ib].d));
        auto bits   = vld1q_u8_x4(iq4[ib].qs);
        prepare_iq4_nl_quants(values, m4, bits, qx);
        return scales;
    }
    inline float32x4_t result(float32x4_t acc) const {
        return acc;
    }

    const char * cx;
    const size_t bx;
    const block_iq4_nl_r4 * iq4;
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    const int8x16_t values;
};

struct Q4_0_R8_Dequantizer {
    Q4_0_R8_Dequantizer(const void * vx, size_t bx) : cx((const char *)vx), bx(bx) {}
    inline void new_row(int ix) { iq4 = (const block_iq4_nl_r8 *)(cx + ix*bx); }
    inline float32x4x2_t prepare(int ib4, int k, int8x16_t * qx) const {
        auto scales16 = vld1q_f16((const float16_t *)iq4[4*ib4+k].d);
        float32x4x2_t scales = { vcvt_f32_f16(vget_low_f16(scales16)), vcvt_f32_f16(vget_high_f16(scales16)) };
        for (int j = 0; j < 4; ++j) {
            auto bits = vld1q_u8_x2(iq4[4*ib4+k].qs + 32*j);
            bits.val[0] = veorq_u8(m88, bits.val[0]);
            bits.val[1] = veorq_u8(m88, bits.val[1]);
            qx[2*j+0] = vshlq_n_u8(bits.val[0], 4);
            qx[2*j+1] = vandq_u8(bits.val[0], m4);
            qx[2*j+8] = vshlq_n_u8(bits.val[1], 4);
            qx[2*j+9] = vandq_u8(bits.val[1], m4);
        }
        return scales;
    }
    inline float32x4_t result(float32x4_t acc) const {
        return vmulq_f32(norm, acc);
    }

    const char * cx;
    const size_t bx;
    const block_iq4_nl_r8 * iq4;
    const uint8x16_t m4 = vdupq_n_u8(0xf0);
    const uint8x16_t m88 = vdupq_n_u8(0x88);
    const float32x4_t norm = vdupq_n_f32(1.f/16);
};

struct Q5_0_R4_Dequantizer {
    Q5_0_R4_Dequantizer(const void * vx, size_t bx) : cx((const char *)vx), bx(bx) {}
    inline void new_row(int ix) { iq5 = (const block_q5_0_r4 *)(cx + ix*bx); }
    inline float32x4_t prepare(int ib, int8x16_t * qx) const {
        auto scales = vcvt_f32_f16(vld1_f16((const float16_t *)iq5[ib].d));
        auto lbits   = vld1q_u8_x4(iq5[ib].qs);
        auto hbits   = vld1q_u8(iq5[ib].qh);
        qx[0] = vaddq_s8(vandq_u8(lbits.val[0], m4) | vandq_u8(vshlq_n_u8(hbits, 4), m5), m16); //  0...3
        qx[1] = vaddq_s8(vandq_u8(lbits.val[1], m4) | vandq_u8(vshlq_n_u8(hbits, 3), m5), m16); // 16..19
        qx[2] = vaddq_s8(vandq_u8(lbits.val[2], m4) | vandq_u8(vshlq_n_u8(hbits, 2), m5), m16); //  4...7
        qx[3] = vaddq_s8(vandq_u8(lbits.val[3], m4) | vandq_u8(vshlq_n_u8(hbits, 1), m5), m16); // 20..23
        qx[4] = vaddq_s8(vshrq_n_u8(lbits.val[0], 4)| vandq_u8(hbits, m5), m16);                //  8..11
        qx[5] = vaddq_s8(vshrq_n_u8(lbits.val[1], 4)| vandq_u8(vshrq_n_u8(hbits, 1), m5), m16); // 24..27
        qx[6] = vaddq_s8(vshrq_n_u8(lbits.val[2], 4)| vandq_u8(vshrq_n_u8(hbits, 2), m5), m16); // 12..15
        qx[7] = vaddq_s8(vshrq_n_u8(lbits.val[3], 4)| vandq_u8(vshrq_n_u8(hbits, 3), m5), m16); // 28..31
        return scales;
    }
    inline float32x4_t result(float32x4_t acc) const {
        return acc;
    }

    const char * cx;
    const size_t bx;
    const block_q5_0_r4 * iq5;
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    const uint8x16_t m5 = vdupq_n_u8(0x10);
    const int8x16_t m16 = vdupq_n_s8(-16);
};

struct Q6_0_R4_Dequantizer {
    Q6_0_R4_Dequantizer(const void * vx, size_t bx) : cx((const char *)vx), bx(bx) {}
    inline void new_row(int ix) { iq6 = (const block_q6_0_r4 *)(cx + ix*bx); }
    inline float32x4_t prepare(int ib, int8x16_t * qx) const {
        auto scales = vcvt_f32_f16(vld1_f16((const float16_t *)iq6[ib].d));
        auto lbits   = vld1q_u8_x4(iq6[ib].qs);
        auto hbits   = vld1q_u8_x2(iq6[ib].qh);
        qx[0] = vaddq_s8(vandq_u8(lbits.val[0], m4) | vandq_u8(vshlq_n_u8(hbits.val[0], 4), m6), m32); //  0...3
        qx[1] = vaddq_s8(vandq_u8(lbits.val[1], m4) | vandq_u8(vshlq_n_u8(hbits.val[1], 4), m6), m32); // 16..19
        qx[2] = vaddq_s8(vandq_u8(lbits.val[2], m4) | vandq_u8(vshlq_n_u8(hbits.val[0], 2), m6), m32); //  4...7
        qx[3] = vaddq_s8(vandq_u8(lbits.val[3], m4) | vandq_u8(vshlq_n_u8(hbits.val[1], 2), m6), m32); // 20..23
        qx[4] = vaddq_s8(vshrq_n_u8(lbits.val[0], 4)| vandq_u8(hbits.val[0], m6), m32);                //  8..11
        qx[5] = vaddq_s8(vshrq_n_u8(lbits.val[1], 4)| vandq_u8(hbits.val[1], m6), m32);                // 24..27
        qx[6] = vaddq_s8(vshrq_n_u8(lbits.val[2], 4)| vandq_u8(vshrq_n_u8(hbits.val[0], 2), m6), m32); // 12..15
        qx[7] = vaddq_s8(vshrq_n_u8(lbits.val[3], 4)| vandq_u8(vshrq_n_u8(hbits.val[1], 2), m6), m32); // 28..31
        return scales;
    }
    inline float32x4_t result(float32x4_t acc) const {
        return acc;
    }

    const char * cx;
    const size_t bx;
    const block_q6_0_r4 * iq6;
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    const uint8x16_t m6 = vdupq_n_u8(0x30);
    const int8x16_t m32 = vdupq_n_s8(-32);
};

inline void qx_0_q8_0_dot(const int8x16_t * qx, const int8_t * qy, int32x4_t& sumi1, int32x4_t& sumi2) {
    auto y = vld1q_s8_x2(qy);
    sumi1 = sumi2 = vdupq_n_s32(0);
    sumi1 = vdotq_laneq_s32(sumi1, qx[0], y.val[0], 0);
    sumi2 = vdotq_laneq_s32(sumi2, qx[1], y.val[0], 0);
    sumi1 = vdotq_laneq_s32(sumi1, qx[2], y.val[0], 1);
    sumi2 = vdotq_laneq_s32(sumi2, qx[3], y.val[0], 1);
    sumi1 = vdotq_laneq_s32(sumi1, qx[4], y.val[0], 2);
    sumi2 = vdotq_laneq_s32(sumi2, qx[5], y.val[0], 2);
    sumi1 = vdotq_laneq_s32(sumi1, qx[6], y.val[0], 3);
    sumi2 = vdotq_laneq_s32(sumi2, qx[7], y.val[0], 3);
    sumi1 = vdotq_laneq_s32(sumi1, qx[8+0], y.val[1], 0);
    sumi2 = vdotq_laneq_s32(sumi2, qx[8+1], y.val[1], 0);
    sumi1 = vdotq_laneq_s32(sumi1, qx[8+2], y.val[1], 1);
    sumi2 = vdotq_laneq_s32(sumi2, qx[8+3], y.val[1], 1);
    sumi1 = vdotq_laneq_s32(sumi1, qx[8+4], y.val[1], 2);
    sumi2 = vdotq_laneq_s32(sumi2, qx[8+5], y.val[1], 2);
    sumi1 = vdotq_laneq_s32(sumi1, qx[8+6], y.val[1], 3);
    sumi2 = vdotq_laneq_s32(sumi2, qx[8+7], y.val[1], 3);
}

template <int nrc_y>
void mul_mat_q8_0_r8_q8_0(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%8 == 0);
    Q8<nrc_y, block_q8_0_x4> q8(info);
    int nb = n / QK8_0;
    float32x4_t acc[2*nrc_y] = {};
    int8x16_t qx[16];
    float d8[4*nrc_y];
    for (int ix = 0; ix < nrc_x; ix += 8) {
        const block_q8_0_r8 * iq8 = (const block_q8_0_r8 *)((const char *)vx + ix*bx);
        for (int ib4 = 0; ib4 < nb/4; ++ib4) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                vst1q_f32(d8+4*iy, vcvt_f32_f16(vld1_f16((const float16_t *)q8.y[iy][ib4].d)));
            }
            for (int k = 0; k < 4; ++k) {
                auto scales16 = vld1q_f16((const float16_t *)iq8[4*ib4+k].d);
                auto scales1 = vcvt_f32_f16(vget_low_f16 (scales16));
                auto scales2 = vcvt_f32_f16(vget_high_f16(scales16));
                for (int j = 0; j < 16; ++j) qx[j] = vld1q_s8(iq8[4*ib4+k].qs + 16*j);
                int32x4_t sumi1, sumi2;
                for (int iy = 0; iy < nrc_y; ++iy) {
                    qx_0_q8_0_dot(qx, q8.y[iy][ib4].qs+32*k, sumi1, sumi2);
                    auto dy = vdupq_n_f32(d8[4*iy+k]);
                    acc[2*iy+0] = vfmaq_f32(acc[2*iy+0], vmulq_f32(scales1, dy), vcvtq_f32_s32(sumi1));
                    acc[2*iy+1] = vfmaq_f32(acc[2*iy+1], vmulq_f32(scales2, dy), vcvtq_f32_s32(sumi2));
                }
            }
        }
        for (int ib = 4*(nb/4); ib < nb; ++ib) {
            auto scales16 = vld1q_f16((const float16_t *)iq8[ib].d);
            auto scales1 = vcvt_f32_f16(vget_low_f16 (scales16));
            auto scales2 = vcvt_f32_f16(vget_high_f16(scales16));
            for (int j = 0; j < 16; ++j) qx[j] = vld1q_s8(iq8[ib].qs + 16*j);
            int32x4_t sumi1, sumi2;
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto qy = (const block_q8_0 *)q8.y[iy];
                qx_0_q8_0_dot(qx, qy[ib].qs, sumi1, sumi2);
                auto dy = vdupq_n_f32(GGML_FP16_TO_FP32(qy[ib].d));
                acc[2*iy+0] = vfmaq_f32(acc[2*iy+0], vmulq_f32(scales1, dy), vcvtq_f32_s32(sumi1));
                acc[2*iy+1] = vfmaq_f32(acc[2*iy+1], vmulq_f32(scales2, dy), vcvtq_f32_s32(sumi2));
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix+0, iy, acc[2*iy+0]);
            info.store(ix+4, iy, acc[2*iy+1]);
            acc[2*iy] = acc[2*iy+1] = vdupq_n_f32(0.f);
        }
    }
}

typedef struct {
    ggml_half d[16];
    int8_t    qs[256];
} block_q8_1_r8;

template <int nrc_y>
void mul_mat_q8_1_r8_q8_1(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%8 == 0);
    Q8<nrc_y, block_q8_1_x4> q8(info);
    int nb = n / QK8_0;
    float32x4_t acc[2*nrc_y] = {};
    int8x16_t qx[16];
    float d8[8*nrc_y];
    for (int ix = 0; ix < nrc_x; ix += 8) {
        const block_q8_1_r8 * iq8 = (const block_q8_1_r8 *)((const char *)vx + ix*bx);
        for (int ib4 = 0; ib4 < nb/4; ++ib4) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                vst1q_f32(d8+8*iy+0, vcvt_f32_f16(vld1_f16((const float16_t *)q8.y[iy][ib4].d+0)));
                vst1q_f32(d8+8*iy+4, vcvt_f32_f16(vld1_f16((const float16_t *)q8.y[iy][ib4].d+4)));
            }
            for (int k = 0; k < 4; ++k) {
                auto scales16 = vld1q_f16((const float16_t *)iq8[4*ib4+k].d);
                auto scales1 = vcvt_f32_f16(vget_low_f16 (scales16));
                auto scales2 = vcvt_f32_f16(vget_high_f16(scales16));
                auto m16 = vld1q_f16((const float16_t *)iq8[4*ib4+k].d+8);
                auto m1 = vcvt_f32_f16(vget_low_f16 (m16));
                auto m2 = vcvt_f32_f16(vget_high_f16(m16));
                for (int j = 0; j < 16; ++j) qx[j] = vld1q_s8(iq8[4*ib4+k].qs + 16*j);
                int32x4_t sumi1, sumi2;
                for (int iy = 0; iy < nrc_y; ++iy) {
                    qx_0_q8_0_dot(qx, q8.y[iy][ib4].qs+32*k, sumi1, sumi2);
                    auto dy = vdupq_n_f32(d8[8*iy+k]);
                    acc[2*iy+0] = vfmaq_f32(acc[2*iy+0], vmulq_f32(scales1, dy), vcvtq_f32_s32(sumi1));
                    acc[2*iy+1] = vfmaq_f32(acc[2*iy+1], vmulq_f32(scales2, dy), vcvtq_f32_s32(sumi2));
                    auto my = vdupq_n_f32(d8[8*iy+k+4]);
                    acc[2*iy+0] = vfmaq_f32(acc[2*iy+0], m1, my);
                    acc[2*iy+1] = vfmaq_f32(acc[2*iy+1], m2, my);
                }
            }
        }
        for (int ib = 4*(nb/4); ib < nb; ++ib) {
            auto scales16 = vld1q_f16((const float16_t *)iq8[ib].d);
            auto scales1 = vcvt_f32_f16(vget_low_f16 (scales16));
            auto scales2 = vcvt_f32_f16(vget_high_f16(scales16));
            auto m16 = vld1q_f16((const float16_t *)iq8[ib].d+8);
            auto m1 = vcvt_f32_f16(vget_low_f16 (m16));
            auto m2 = vcvt_f32_f16(vget_high_f16(m16));
            for (int j = 0; j < 16; ++j) qx[j] = vld1q_s8(iq8[ib].qs + 16*j);
            int32x4_t sumi1, sumi2;
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto qy = (const block_q8_1 *)q8.y[iy];
                qx_0_q8_0_dot(qx, qy[ib].qs, sumi1, sumi2);
                auto dy = vdupq_n_f32(GGML_FP16_TO_FP32(qy[ib].d));
                acc[2*iy+0] = vfmaq_f32(acc[2*iy+0], vmulq_f32(scales1, dy), vcvtq_f32_s32(sumi1));
                acc[2*iy+1] = vfmaq_f32(acc[2*iy+1], vmulq_f32(scales2, dy), vcvtq_f32_s32(sumi2));
                auto my = vdupq_n_f32(GGML_FP16_TO_FP32(qy[ib].s));
                acc[2*iy+0] = vfmaq_f32(acc[2*iy+0], m1, my);
                acc[2*iy+1] = vfmaq_f32(acc[2*iy+1], m2, my);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix+0, iy, acc[2*iy+0]);
            info.store(ix+4, iy, acc[2*iy+1]);
            acc[2*iy] = acc[2*iy+1] = vdupq_n_f32(0.f);
        }
    }
}

struct DeqQ40 {
    const int8x16_t m8  = vdupq_n_s8(-8);
    const uint8x16_t ml = vdupq_n_s8(0xf);
    inline int8x16x2_t dequant(const block_q4_0& x) const {
        auto bits = vld1q_u8(x.qs);
        return { vaddq_s8(vreinterpretq_s8_u8(vandq_u8(bits, ml)), m8), vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(bits, 4)), m8) };
    }
};

struct DeqQ41 {
    const uint8x16_t ml = vdupq_n_s8(0xf);
    inline int8x16x2_t dequant(const block_q4_1& x) const {
        auto bits = vld1q_u8(x.qs);
        return { vreinterpretq_s8_u8(vandq_u8(bits, ml)), vreinterpretq_s8_u8(vshrq_n_u8(bits, 4)) };
    }
};

struct DeqIQ4NL {
    const int8x16_t mt  = load_values();
    const uint8x16_t ml = vdupq_n_s8(0xf);
    inline int8x16x2_t dequant(const block_iq4_nl& x) const {
        auto bits = vld1q_u8(x.qs);
        return { vqtbl1q_s8(mt, vandq_u8(bits, ml)), vqtbl1q_s8(mt, vshrq_n_u8(bits, 4)) };
    }
    static inline int8x16_t load_values() { return vld1q_s8(iq4k_values); }
};

struct DeqMXFP4 {
    const int8x16_t mt  = load_values();
    const uint8x16_t ml = vdupq_n_s8(0xf);
    inline int8x16x2_t dequant(const block_mxfp4& x) const {
        auto bits = vld1q_u8(x.qs);
        return { vqtbl1q_s8(mt, vandq_u8(bits, ml)), vqtbl1q_s8(mt, vshrq_n_u8(bits, 4)) };
    }
    static inline int8x16_t load_values() { return vld1q_s8(kvalues_mxfp4); }
};

struct DeqQ50 {

    inline int8x16x2_t dequant(const block_q5_0& x) const {
        int8x16x2_t r;
        bits.prepare1(x.qs, r.val);
        auto qh = x.qh;
        r.val[0] = vreinterpretq_s8_u8(vorrq_u8(vreinterpretq_u8_s8(r.val[0]), vandq_u8(mh, hbits.to_negated_bytes(qh+0))));
        r.val[1] = vreinterpretq_s8_u8(vorrq_u8(vreinterpretq_u8_s8(r.val[1]), vandq_u8(mh, hbits.to_negated_bytes(qh+2))));
        return r;
    }

    Q4LegacyBits bits;
    HighBit5Legacy hbits;
    const uint8x16_t mh = vdupq_n_u8(0xf0);
};

struct DeqQ51 {

    inline int8x16x2_t dequant(const block_q5_1& x) const {
        int8x16x2_t r;
        bits.prepare1(x.qs, r.val);
        auto qh = x.qh;
        r.val[0] = vreinterpretq_s8_u8(vorrq_u8(vreinterpretq_u8_s8(r.val[0]), vandq_u8(mh, hbits.to_bytes(qh+0))));
        r.val[1] = vreinterpretq_s8_u8(vorrq_u8(vreinterpretq_u8_s8(r.val[1]), vandq_u8(mh, hbits.to_bytes(qh+2))));
        return r;
    }

    Q4LegacyBits bits;
    HighBit5Legacy hbits;
    const uint8x16_t mh = vdupq_n_u8(0x10);
};

struct DeqQ60 {

    inline int8x16x2_t dequant(const block_q6_0& x) const {
        int8x16x2_t r;
        bits.prepare1(x.qs, r.val);
        auto qh8 = vld1_u8(x.qh);
        auto qh  = vcombine_u8(vshl_n_u8(qh8, 4), qh8);
        r.val[0] = vaddq_s8(vorrq_u8(r.val[0], vandq_u8(qh, hmask)), m32);
        r.val[1] = vaddq_s8(vorrq_u8(r.val[1], vandq_u8(vshrq_n_u8(qh, 2), hmask)), m32);
        return r;
    }

    Q4LegacyBits bits;
    const int8x16_t m32 = vdupq_n_s8(-32);
    const uint8x16_t hmask = vdupq_n_u8(0x30);
};

struct DeqQ80 {
    inline int8x16x2_t dequant(const block_q8_0& x) const {
        return vld1q_s8_x2(x.qs);
    }
};

template <typename Block, typename Dequantizer>
void iqk_convert_qX_q80_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%QK4_0 == 0);
    GGML_ASSERT(nrc_x%8 == 0);

    const int nb = n/QK8_0;

    block_q8_0_r8 * y = (block_q8_0_r8 *)vy;

    const Block * x8[8];

    uint32_t block[8];

    Dequantizer deq;

    for (int ix = 0; ix < nrc_x; ix += 8) {

        for (int k = 0; k < 8; ++k) x8[k] = (const Block *)((const char *)vx + (ix + k)*bx);

        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 8; ++k) {
                if constexpr (std::is_same_v<Dequantizer, DeqMXFP4>) {
                    y[i].d[k] = GGML_FP32_TO_FP16(GGML_E8M0_TO_FP32_HALF(x8[k][i].e));
                } else {
                    y[i].d[k] = x8[k][i].d;
                }
                vst1q_s8_x2((int8_t *)block, deq.dequant(x8[k][i]));
                auto qs = (uint32_t *)y[i].qs;
                for (int l = 0; l < 4; ++l) {
                    qs[8*l + k +  0] = block[l + 0];
                    qs[8*l + k + 32] = block[l + 4];
                }
            }
        }
        y += nb;
    }
}

template <typename Block, typename Dequantizer>
void iqk_convert_qX_1_q8_1_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%QK4_0 == 0);
    GGML_ASSERT(nrc_x%8 == 0);

    const int nb = n/QK8_0;

    block_q8_1_r8 * y = (block_q8_1_r8 *)vy;

    const Block * x8[8];

    uint32_t block[8];

    Dequantizer deq;

    for (int ix = 0; ix < nrc_x; ix += 8) {

        for (int k = 0; k < 8; ++k) x8[k] = (const Block *)((const char *)vx + (ix + k)*bx);

        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 8; ++k) {
                y[i].d[k+0] = x8[k][i].d;
                y[i].d[k+8] = x8[k][i].m;
                vst1q_s8_x2((int8_t *)block, deq.dequant(x8[k][i]));
                auto qs = (uint32_t *)y[i].qs;
                for (int l = 0; l < 4; ++l) {
                    qs[8*l + k +  0] = block[l + 0];
                    qs[8*l + k + 32] = block[l + 4];
                }
            }
        }
        y += nb;
    }
}

}

void iqk_convert_q80_q80_r16u(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_UNUSED(n); GGML_UNUSED(vx); GGML_UNUSED(bx); GGML_UNUSED(vy); GGML_UNUSED(nrc_x);
    GGML_ABORT("iqk_convert_q80_q80_r16u requires HAVE_FANCY_SIMD (AVX-512 VNNI)");
}

void iqk_convert_mxfp4_q80_r16u(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_UNUSED(n); GGML_UNUSED(vx); GGML_UNUSED(bx); GGML_UNUSED(vy); GGML_UNUSED(nrc_x);
    GGML_ABORT("iqk_convert_mxfp4_q80_r16u requires HAVE_FANCY_SIMD (AVX-512 VNNI)");
}

bool iqk_convert_legacy_quants_q8_r8(int type, int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    switch (type) {
        case GGML_TYPE_Q4_0  : iqk_convert_qX_q80_r8<block_q4_0, DeqQ40>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q4_1  : iqk_convert_qX_1_q8_1_r8<block_q4_1, DeqQ41>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q5_0  : iqk_convert_qX_q80_r8<block_q5_0, DeqQ50>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q5_1  : iqk_convert_qX_1_q8_1_r8<block_q5_1, DeqQ51>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q6_0  : iqk_convert_qX_q80_r8<block_q6_0, DeqQ60>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_IQ4_NL: iqk_convert_qX_q80_r8<block_iq4_nl, DeqIQ4NL>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_MXFP4 : iqk_convert_qX_q80_r8<block_mxfp4, DeqMXFP4>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q8_0  : iqk_convert_qX_q80_r8<block_q8_0, DeqQ80>(n, vx, bx, vy, nrc_x); break;
        default: return false;
    }
    return true;
}

bool iqk_set_kernels_legacy_quants(int ne00, int typeA, int typeB, std::array<mul_mat_t, IQK_MAX_NY>& kernels, mul_mat_t& func16) {

    if (ne00%QK8_0 != 0) return false;

    auto etypeA = ggml_type(typeA);
    auto expected_typeB = etypeA == GGML_TYPE_Q4_1 || etypeA == GGML_TYPE_Q5_1 || etypeA == GGML_TYPE_Q8_1 ? GGML_TYPE_Q8_1_X4 : GGML_TYPE_Q8_0_X4;
    if (ggml_type(typeB) != expected_typeB) return false;

    func16 = nullptr;

    switch (typeA) {
        case GGML_TYPE_Q4_0:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_0_q8_0, DequantizerQ40, kernels);
            break;
        case GGML_TYPE_Q4_1:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_1_q8_1, DequantizerQ41, kernels);
            break;
        case GGML_TYPE_Q5_0:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_0_q8_0, DequantizerQ50, kernels);
            break;
        case GGML_TYPE_Q5_1:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_1_q8_1, DequantizerQ51, kernels);
            break;
        case GGML_TYPE_Q6_0:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_0_q8_0, DequantizerQ60, kernels);
            break;
        case GGML_TYPE_Q8_0:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_0_q8_0, DequantizerQ80, kernels);
            break;
        case GGML_TYPE_IQ4_NL:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_0_q8_0, DequantizerIQ4NL, kernels);
            break;
        case GGML_TYPE_MXFP4:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_0_q8_0, DequantizerMXFP4, kernels);
            break;
        case GGML_TYPE_Q4_0_R8:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qx_r8_q8_0, Q4_0_R8_Dequantizer, kernels);
            break;
        case GGML_TYPE_Q5_0_R4:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qx_r4_q8_0, Q5_0_R4_Dequantizer, kernels);
            break;
        case GGML_TYPE_Q6_0_R4:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qx_r4_q8_0, Q6_0_R4_Dequantizer, kernels);
            break;
        case GGML_TYPE_Q8_0_R8:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q8_0_r8_q8_0, kernels);
            break;
        case GGML_TYPE_Q8_1:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q8_1_r8_q8_1, kernels);
            break;
        case GGML_TYPE_IQ4_NL_R4:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qx_r4_q8_0, IQ4_NL_R4_Dequantizer, kernels);
            break;
        default:
            return false;
    }

    return true;
}

extern "C" IQK_API bool iqk_mxfp4_zmm_up_gate_rows(
        long Nx, long Ny, long ne00, int ne11,
        const void * Aup, const void * Agate, long strideA,
        const void * B, long strideB,
        float * C, long nb1, long nb2,
        const void * vrow_mapping, float limit,
        long first_x, long nrc_x) {
    GGML_UNUSED(Nx); GGML_UNUSED(Ny); GGML_UNUSED(ne00); GGML_UNUSED(ne11);
    GGML_UNUSED(Aup); GGML_UNUSED(Agate); GGML_UNUSED(strideA);
    GGML_UNUSED(B); GGML_UNUSED(strideB); GGML_UNUSED(C);
    GGML_UNUSED(nb1); GGML_UNUSED(nb2); GGML_UNUSED(vrow_mapping);
    GGML_UNUSED(limit); GGML_UNUSED(first_x); GGML_UNUSED(nrc_x);
    return false;
}

extern "C" IQK_API bool iqk_q8_0_zmm_up_gate_rows(
        long Nx, long Ny, long ne00, int ne11,
        const void * Aup, const void * Agate, long strideA,
        const void * B, long strideB,
        float * C, long nb1, long nb2,
        const void * vrow_mapping, float limit,
        long first_x, long nrc_x) {
    GGML_UNUSED(Nx); GGML_UNUSED(Ny); GGML_UNUSED(ne00); GGML_UNUSED(ne11);
    GGML_UNUSED(Aup); GGML_UNUSED(Agate); GGML_UNUSED(strideA);
    GGML_UNUSED(B); GGML_UNUSED(strideB); GGML_UNUSED(C);
    GGML_UNUSED(nb1); GGML_UNUSED(nb2); GGML_UNUSED(vrow_mapping);
    GGML_UNUSED(limit); GGML_UNUSED(first_x); GGML_UNUSED(nrc_x);
    return false;
}

#endif

namespace {
template <int k_step>
inline std::pair<mul_mat_t, int> mul_mat_kernel(int int_typeA, int nq) {
    auto typeA = ggml_type(int_typeA);
    constexpr int kMaxQ = 8;
#define MAKE_FUNCS(mul_mat, n) \
    if (n >= kMaxQ) return std::make_pair(mul_mat, kMaxQ>, kMaxQ);\
    else {\
        switch (n) {\
            case 1: return std::make_pair(mul_mat, 1>, 1);\
            case 2: return std::make_pair(mul_mat, 2>, 2);\
            case 3: return std::make_pair(mul_mat, 3>, 3);\
            case 4: return std::make_pair(mul_mat, 4>, 4);\
            case 5: return std::make_pair(mul_mat, 5>, 5);\
            case 6: return std::make_pair(mul_mat, 6>, 6);\
            case 7: return std::make_pair(mul_mat, 7>, 7);\
        }\
    }
#define MAKE_FUNCS2(mul_mat, block, n) \
    if (n >= kMaxQ) return std::make_pair(mul_mat, kMaxQ, block>, kMaxQ);\
    else {\
        switch (n) {\
            case 1: return std::make_pair(mul_mat, 1, block>, 1);\
            case 2: return std::make_pair(mul_mat, 2, block>, 2);\
            case 3: return std::make_pair(mul_mat, 3, block>, 3);\
            case 4: return std::make_pair(mul_mat, 4, block>, 4);\
            case 5: return std::make_pair(mul_mat, 5, block>, 5);\
            case 6: return std::make_pair(mul_mat, 6, block>, 6);\
            case 7: return std::make_pair(mul_mat, 7, block>, 7);\
        }\
    }
#define MAKE_FUNCS_ONLY_NRC(mul_mat, n) \
    if (n >= kMaxQ) return std::make_pair(mul_mat<kMaxQ>, kMaxQ);\
    else {\
        switch (n) {\
            case 1: return std::make_pair(mul_mat<1>, 1);\
            case 2: return std::make_pair(mul_mat<2>, 2);\
            case 3: return std::make_pair(mul_mat<3>, 3);\
            case 4: return std::make_pair(mul_mat<4>, 4);\
            case 5: return std::make_pair(mul_mat<5>, 5);\
            case 6: return std::make_pair(mul_mat<6>, 6);\
            case 7: return std::make_pair(mul_mat<7>, 7);\
        }\
    }
    if (typeA == GGML_TYPE_Q8_0) {
#ifdef __aarch64__
        MAKE_FUNCS(mul_mat_qX_0_q8_0<DequantizerQ80, nq);
#else
#ifdef HAVE_FANCY_SIMD
        if (nq == 1) return std::make_pair(mul_mat_qX_0_q8_2_Tx<Q8_0_1_Unpacker, 1, k_step>, 1);
        if (nq == 2) return std::make_pair(mul_mat_qX_0_q8_2_Tx<Q8_0_1_Unpacker, 2, k_step>, 2);
        if (nq == 4) return std::make_pair(mul_mat_qX_0_q8_2_Tx<Q8_0_1_Unpacker, 4, k_step>, 4);
        MAKE_FUNCS(mul_mat_qX_1_q8_2_T<Q8_0_1_Unpacker, nq);
#else
        //if (nq == 1) return std::make_pair(mul_mat_qX_0_q8_0_Tx<Q8_0_Unpacker, 1, k_step>, 1);
        //if (nq == 2) return std::make_pair(mul_mat_qX_0_q8_0_Tx<Q8_0_Unpacker, 2, k_step>, 2);
        //if (nq == 4) return std::make_pair(mul_mat_qX_0_q8_0_Tx<Q8_0_Unpacker, 4, k_step>, 4);
        if (nq == 1) return std::make_pair(mul_mat_qX_0_q8_0_T<Q8_0_Unpacker, 1, block_q8_2>, 1);
        if (nq == 2) return std::make_pair(mul_mat_qX_0_q8_0_T<Q8_0_Unpacker, 2, block_q8_2>, 2);
        if (nq == 4) return std::make_pair(mul_mat_qX_0_q8_0_T<Q8_0_Unpacker, 4, block_q8_2>, 4);
        if (nq == 3) return std::make_pair(mul_mat_qX_0_q8_0_T<Q8_0_Unpacker, 3, block_q8_2>, 3);
        if (nq == 5) return std::make_pair(mul_mat_qX_0_q8_0_T<Q8_0_Unpacker, 5, block_q8_2>, 5);
        if (nq == 6) return std::make_pair(mul_mat_qX_0_q8_0_T<Q8_0_Unpacker, 6, block_q8_2>, 6);
        if (nq == 7) return std::make_pair(mul_mat_qX_0_q8_0_T<Q8_0_Unpacker, 7, block_q8_2>, 7);
        return std::make_pair(mul_mat_qX_0_q8_0_T<Q8_0_Unpacker, kMaxQ, block_q8_2>, kMaxQ);
#endif
#endif
    }
    else if (typeA == GGML_TYPE_Q8_0_R8) {
#ifdef __aarch64__
        MAKE_FUNCS_ONLY_NRC(mul_mat_q8_0_r8_q8_0, nq);
#else
        MAKE_FUNCS_ONLY_NRC(mul_mat_q8_0_r8_q8_2, nq);
#endif
    }
    else if (typeA == GGML_TYPE_Q6_0) {
#ifdef __aarch64__
        MAKE_FUNCS(mul_mat_qX_0_q8_0<DequantizerQ60, nq);
#else
        if (nq == 1) return std::make_pair(mul_mat_qX_0_q8_2_Tx<Q6_0_1_Unpacker, 1, k_step>, 1);
        if (nq == 2) return std::make_pair(mul_mat_qX_0_q8_2_Tx<Q6_0_1_Unpacker, 2, k_step>, 2);
        if (nq == 4) return std::make_pair(mul_mat_qX_0_q8_2_Tx<Q6_0_1_Unpacker, 4, k_step>, 4);
        MAKE_FUNCS(mul_mat_qX_1_q8_2_T<Q6_0_1_Unpacker, nq);
#endif
    }
    else if (typeA == GGML_TYPE_Q4_0) {
#ifdef __aarch64__
        MAKE_FUNCS(mul_mat_qX_0_q8_0<DequantizerQ40, nq);
#else
        if (nq == 1) return std::make_pair(mul_mat_qX_0_q8_2_Tx<Q4_0_1_Unpacker, 1, k_step>, 1);
        if (nq == 2) return std::make_pair(mul_mat_qX_0_q8_2_Tx<Q4_0_1_Unpacker, 2, k_step>, 2);
        if (nq == 4) return std::make_pair(mul_mat_qX_0_q8_2_Tx<Q4_0_1_Unpacker, 4, k_step>, 4);
        MAKE_FUNCS(mul_mat_qX_1_q8_2_T<Q4_0_1_Unpacker, nq);
#endif
    }
#if GGML_IQK_FA_ALL_QUANTS
    else if (typeA == GGML_TYPE_Q4_1) {
#ifdef __aarch64__
        MAKE_FUNCS(mul_mat_qX_1_q8_1<DequantizerQ41, nq);
#else
        MAKE_FUNCS(mul_mat_qX_1_q8_2_T<Q4_1_Unpacker, nq);
#endif
    }
    else if (typeA == GGML_TYPE_IQ4_NL) {
#ifdef __aarch64__
       MAKE_FUNCS(mul_mat_qX_0_q8_0<DequantizerIQ4NL, nq);
#else
#ifdef HAVE_FANCY_SIMD
       MAKE_FUNCS(mul_mat_qX_1_q8_2_T<IQ4_NL_UnpackerU, nq);
#else
       MAKE_FUNCS2(mul_mat_qX_0_q8_0_T<IQ4_NL_UnpackerS, block_q8_2, nq);
#endif
#endif
    }
#endif
    else {
        GGML_ASSERT(false);
    }
    return std::make_pair<mul_mat_t, int>(nullptr, 0);
}

inline std::pair<mul_mat_t, int> mul_mat_kernel(int int_typeA, int nq, int k_step) {
    switch (k_step) {
        case  32: return mul_mat_kernel< 32>(int_typeA, nq);
        case  64: return mul_mat_kernel< 64>(int_typeA, nq);
        case 128: return mul_mat_kernel<128>(int_typeA, nq);
        default: GGML_ABORT("Fatal error");
    }
}
}

void iqk_gemm_legacy_fa(int D, int nq, int type_k, const char * k, size_t stride_k, DataInfo& info, int k_step) {
    auto [mul_mat, nrc_q] = mul_mat_kernel(type_k, nq, k_step);
    for (int iq = 0; iq < nq/nrc_q; ++iq) {
        mul_mat(D, k, stride_k, info, k_step);
        info.cur_y += nrc_q;
    }
    int iq = nrc_q*(nq/nrc_q);
    if (iq < nq) {
        auto [mul_mat1, nrc_q1] = mul_mat_kernel(type_k, nq - iq, k_step);
        GGML_ASSERT(nrc_q1 == nq - iq);
        mul_mat1(D, k, stride_k, info, k_step);
    }
}

#else

extern "C" IQK_API bool iqk_mxfp4_zmm_up_gate_rows(
        long, long, long, int,
        const void *, const void *, long,
        const void *, long,
        float *, long, long,
        const void *, float,
        long, long) {
    return false;
}

extern "C" IQK_API bool iqk_nvfp4_zmm_up_gate_rows(
        long, long, long, int,
        const void *, const void *, long,
        const void *, long,
        float *, long, long,
        const void *, float,
        long, long) {
    return false;
}

extern "C" IQK_API bool iqk_q8_0_zmm_up_gate_rows(
        long, long, long, int,
        const void *, const void *, long,
        const void *, long,
        float *, long, long,
        const void *, float,
        long, long) {
    return false;
}

#endif
