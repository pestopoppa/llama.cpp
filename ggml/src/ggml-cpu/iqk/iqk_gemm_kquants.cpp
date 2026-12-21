#include "iqk_gemm_kquants.h"
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

#ifdef IQK_IMPLEMENT

#include "ggml-impl.h"
#include "iqk_utils.h"
#include "iqk_mul_mat.h"

#define GGML_COMMON_IMPL_C
#include "ggml-common.h"
#include "ggml-quants.h"

#ifdef __x86_64__

namespace {

static bool iqk_env_enabled(std::atomic<int> & cached, const char * name) {
    int value = cached.load(std::memory_order_relaxed);
    if (value < 0) {
        const char * env = std::getenv(name);
        value = !env || std::strcmp(env, "0") != 0;
        cached.store(value, std::memory_order_relaxed);
    }
    return value != 0;
}

static bool iqk_kq_meta_tls_enabled() {
    static std::atomic<int> cached{-1};
    return iqk_env_enabled(cached, "GGML_IQK_KQ_META_TLS");
}

static bool iqk_kq_prefetch_enabled() {
    static std::atomic<int> cached{-1};
    return iqk_env_enabled(cached, "GGML_IQK_KQ_PREFETCH");
}

// OPT-65: GGML_IQK_IQ3S_ZMM_PREFILL=1 selects mul_mat_q8_k_r16_q8_k_bcast for Q8_K_R16
// (IQ3_S / IQ4_XS / ... prefill repack target at ny >= 32). Default OFF.
static bool iqk_iq3s_zmm_prefill_enabled() {
    static std::atomic<int> cached{-1};
    return iqk_env_enabled(cached, "GGML_IQK_IQ3S_ZMM_PREFILL");
}

// Handles q4_K and q5_K scales/mins
struct Scales8K {
    template <typename Q8>
    inline __m256i process_mins_and_scales(const uint8_t * data, float c, int i, const Q8& q8, __m256 * accd) {
        make_q4_scales(data, utmp);
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]));
        const __m128i mins128 = _mm256_extracti128_si256(mins_and_scales, 1);
        accum_mins(mins128, q8, i, c, accd);
        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        return MM256_SET_M128I(sc128, sc128);
    }
#ifdef HAVE_FANCY_SIMD
    template <typename Q8>
    inline __m512i process_mins_and_scales_64(const uint8_t * data, float c, int i, const Q8& q8, __m256 * accd) {
        auto scales = process_mins_and_scales(data, c, i, q8, accd);
        return _mm512_inserti32x8(_mm512_castsi256_si512(scales), scales, 1);
    }
#endif
    template <typename Q8>
    inline void accum_mins(const __m128i& mins128, const Q8& q8, int i, float c, __m256 * accd) const {
        base.accum_mins(mins128, q8, i, c, accd);
    }
#ifdef HAVE_FANCY_SIMD
    const __m512i shuffles512[2] = {
        _mm512_set_epi64(0x0706070607060706, 0x0302030203020302, 0x0706070607060706, 0x0302030203020302,
                         0x0504050405040504, 0x0100010001000100, 0x0504050405040504, 0x0100010001000100),
        _mm512_set_epi64(0x0f0e0f0e0f0e0f0e, 0x0b0a0b0a0b0a0b0a, 0x0f0e0f0e0f0e0f0e, 0x0b0a0b0a0b0a0b0a,
                         0x0d0c0d0c0d0c0d0c, 0x0908090809080908, 0x0d0c0d0c0d0c0d0c, 0x0908090809080908)
    };
#endif
    Scales8KBase base;

    uint32_t utmp[4];
};

template <typename Q8>
inline void process_mins_16(const __m256i& all_scales, const Q8& q8, int i, float d, __m256 * accm) {
    for (int iy = 0; iy < Q8::nrc_y; ++iy) {
        const __m256i prod  = _mm256_madd_epi16(all_scales, q8.load_bsums(iy, i));
        accm[iy] = _mm256_fmadd_ps(_mm256_set1_ps(d * q8.scale(iy, i)), _mm256_cvtepi32_ps(prod), accm[iy]);
    }
}
inline void prepare_scales_16(const __m256i& all_scales, __m256i * scales) {
    const __m128i l_scales = _mm256_extracti128_si256(all_scales, 0);
    const __m128i h_scales = _mm256_extracti128_si256(all_scales, 1);
    scales[0] = MM256_SET_M128I(l_scales, l_scales);
    scales[1] = MM256_SET_M128I(h_scales, h_scales);
}

// Handles q3_K scales
struct ScaleQ3 {
    inline __m128i make_scales(const uint16_t * s8) const {
        const uint16_t * scales16 = (const uint16_t *)s8;
        uint32_t aux0 = (uint32_t) scales16[0] | ((uint32_t) scales16[1] << 16);
        uint32_t aux1 = (uint32_t) scales16[2] | ((uint32_t) scales16[3] << 16);
        uint32_t aux2 = (uint32_t) scales16[4] | ((uint32_t) scales16[5] << 16);
        __m128i scales128 = _mm_set_epi32(
            ((aux1 >> 4) & 0x0f0f0f0f) | ((aux2 >> 2) & 0x30303030),
            ((aux0 >> 4) & 0x0f0f0f0f) | ((aux2 >> 0) & 0x30303030),
             (aux1       & 0x0f0f0f0f) | ((aux2 << 2) & 0x30303030),
             (aux0       & 0x0f0f0f0f) | ((aux2 << 4) & 0x30303030));
        return _mm_add_epi8(scales128, m32);
    }
    const __m128i m32 = _mm_set1_epi8(-32);
};

struct Scale16 {
    inline void make_scales(const __m128i& scales8, __m512i * scales) const {
        auto all_scales8 = MM256_SET_M128I(scales8, scales8);
        auto scales1 = _mm256_shuffle_epi8(all_scales8, shuffle1);
        auto scales2 = _mm256_shuffle_epi8(all_scales8, shuffle2);
        scales[0] = _mm512_cvtepi8_epi16(scales1);
        scales[1] = _mm512_cvtepi8_epi16(scales2);
    }
    template <typename Q8>
    inline void process_mins_and_scales(int i, float c, const __m128i& mins8, const __m128i& scales8,
        const Q8& q8, __m256 * accm, __m512i * scales) const {
        process_mins_16(_mm256_cvtepi8_epi16(mins8), q8, i, c, accm);
        make_scales(scales8, scales);
    }
    const __m256i shuffle1 = _mm256_set_epi32(0x07070707, 0x03030303, 0x06060606, 0x02020202,
                                              0x05050505, 0x01010101, 0x04040404, 0x00000000);
    const __m256i shuffle2 = _mm256_set_epi32(0x0f0f0f0f, 0x0b0b0b0b, 0x0e0e0e0e, 0x0a0a0a0a,
                                              0x0d0d0d0d, 0x09090909, 0x0c0c0c0c, 0x08080808);
};

template <typename Q8>
inline void process_mins_and_scales_16(const __m128i& scales128, const Q8& q8, int i, float d,
    __m256 * accm, __m256i * scales) {
    const __m256i all_scales = _mm256_cvtepi8_epi16(scales128);
    process_mins_16(all_scales, q8, i, d, accm);
    prepare_scales_16(all_scales, scales);
}

inline __m256i get_scale_shuffle_8(int i) {
    return _mm256_set1_epi16((2*i) | ((2*i+1) << 8));
}

inline void set_scales_8(const __m256i& all_scales, int j, __m256i * scales) {
    scales[0] = _mm256_shuffle_epi8(all_scales, get_scale_shuffle_8(4*j+0));
    scales[1] = _mm256_shuffle_epi8(all_scales, get_scale_shuffle_8(4*j+1));
    scales[2] = _mm256_shuffle_epi8(all_scales, get_scale_shuffle_8(4*j+2));
    scales[3] = _mm256_shuffle_epi8(all_scales, get_scale_shuffle_8(4*j+3));
}

inline __m256i get_scale_shuffle_16(int i) {
    static const uint8_t k_shuffle[128] = {
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,     2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,     6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,    10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,    14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,
    };
    return _mm256_loadu_si256((const __m256i*)k_shuffle + i);
}

inline void set_scales_16(const __m256i& all_scales, __m256i * scales) {
    scales[0] = _mm256_shuffle_epi8(all_scales, get_scale_shuffle_16(0));
    scales[1] = _mm256_shuffle_epi8(all_scales, get_scale_shuffle_16(1));
    scales[2] = _mm256_shuffle_epi8(all_scales, get_scale_shuffle_16(2));
    scales[3] = _mm256_shuffle_epi8(all_scales, get_scale_shuffle_16(3));
}

struct ScaleIQ4XS {
    inline __m128i make_scales(const uint32_t scales_l, const uint16_t scales_h) {
        uint32_t tmp32 = scales_h | (scales_h << 14);
        const __m128i sh = _mm_slli_epi16(_mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32(tmp32), hshift), hmask), 4);
        const __m128i sl = _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32(scales_l), lshift), lmask);
        return _mm_add_epi16(_mm_or_si128(sh, _mm_cvtepi8_epi16(_mm_shuffle_epi8(sl, lshuffle))), m32);
    }
    const __m128i hshift = _mm_set_epi32(12, 8, 4, 0);
    const __m128i lshift = _mm_set_epi32(4, 0, 4, 0);
    const __m128i hmask  = _mm_set1_epi16(0x03);
    const __m128i lmask  = _mm_set1_epi8(0xf);
    const __m128i lshuffle = _mm_set_epi32(0x07030602, 0x05010400, 0x07030602, 0x05010400);
    const __m128i m32 = _mm_set1_epi16(-32);
};

#ifdef HAVE_FANCY_SIMD
//====================================== Zen4 ==================================================

struct HighBit5 {
    inline void apply(const uint8_t * h, Q4Bits& bits) {
        auto hbits256 = _mm256_loadu_si256((const __m256i *)h);
        auto hbits = _mm512_inserti32x8(_mm512_castsi256_si512(hbits256), _mm256_srli_epi16(hbits256, 1), 1);
        bits.values[0] = _mm512_or_si512(bits.values[0], _mm512_and_si512(_mm512_slli_epi16(hbits, 4), mh));
        bits.values[1] = _mm512_or_si512(bits.values[1], _mm512_and_si512(_mm512_slli_epi16(hbits, 2), mh));
        bits.values[2] = _mm512_or_si512(bits.values[2], _mm512_and_si512(hbits, mh));
        bits.values[3] = _mm512_or_si512(bits.values[3], _mm512_and_si512(_mm512_srli_epi16(hbits, 2), mh));
    }
    const __m512i mh = _mm512_set1_epi8(0x10);
};

struct HighBit3 {
    inline void apply(const uint8_t * h, Q2Bits& bits) {
        auto hbits256 = _mm256_loadu_si256((const __m256i *)h);
        auto hbits = _mm512_inserti32x8(_mm512_castsi256_si512(hbits256), _mm256_srli_epi16(hbits256, 1), 1);
        bits.values[0] = _mm512_or_si512(bits.values[0], _mm512_and_si512(_mm512_slli_epi16(hbits, 2), mh));
        bits.values[1] = _mm512_or_si512(bits.values[1], _mm512_and_si512(hbits, mh));
        bits.values[2] = _mm512_or_si512(bits.values[2], _mm512_and_si512(_mm512_srli_epi16(hbits, 2), mh));
        bits.values[3] = _mm512_or_si512(bits.values[3], _mm512_and_si512(_mm512_srli_epi16(hbits, 4), mh));
    }
    const __m512i mh = _mm512_set1_epi8(0x04);
};


template <typename Q8>
inline void compute_block(int iy, int i, float d, const Q8& q8, const __m512i * values, const __m512i * scales, __m512 * accd) {
    const __m512i p1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), values[0], q8.load_quants64(iy, i, 0));
    const __m512i p2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), values[1], q8.load_quants64(iy, i, 1));
    const __m512i p3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), values[2], q8.load_quants64(iy, i, 2));
    const __m512i p4 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), values[3], q8.load_quants64(iy, i, 3));
    auto sumi = _mm512_dpwssd_epi32(_mm512_setzero_si512(), scales[0], _mm512_packs_epi32(p1, p2));
    sumi = _mm512_dpwssd_epi32(sumi, scales[1], _mm512_packs_epi32(p3, p4));
    accd[iy] = _mm512_fmadd_ps(_mm512_set1_ps(d*q8.scale(iy, i)), _mm512_cvtepi32_ps(sumi), accd[iy]);
}

struct DequantizerQ2K final : public BaseDequantizer<block_q2_K> {
    DequantizerQ2K(const void * vx, size_t bx) : BaseDequantizer(vx, bx) {}
    template <typename Q8>
    inline void new_block(int i, const Q8& q8, __m256 * accm, __m512i * scales) {
        d = GGML_FP16_TO_FP32(x[i].d);
        bits.prepare(x[i].qs);
        const __m128i mins_and_scales = _mm_loadu_si128((const __m128i*)x[i].scales);
        const __m128i scales8 = _mm_and_si128(mins_and_scales, m4);
        const __m128i mins8 = _mm_and_si128(_mm_srli_epi16(mins_and_scales, 4), m4);
        sc16.process_mins_and_scales(i, -GGML_FP16_TO_FP32(x[i].dmin), mins8, scales8, q8, accm, scales);
    }

    Q2Bits bits;
    Scale16 sc16;
    const __m128i m4 = _mm_set1_epi8(0xf);

};

struct DequantizerQ3K final : public BaseDequantizer<block_q3_K> {
    DequantizerQ3K(const void * vx, size_t bx) : BaseDequantizer(vx, bx) {}
    template <typename Q8>
    inline void new_block(int i, const Q8& q8, __m256 * accm, __m512i * scales) {
        d = GGML_FP16_TO_FP32(x[i].d);
        bits.prepare(x[i].qs);
        hbits.apply(x[i].hmask, bits);
        auto scales128 = sc3.make_scales((const uint16_t *)x[i].scales);
        sc16.process_mins_and_scales(i, -4.f*d, scales128, scales128, q8, accm, scales);
    }

    Q2Bits bits;
    HighBit3 hbits;
    ScaleQ3 sc3;
    Scale16 sc16;
    const __m128i m4  = _mm_set1_epi8(0xf);
    const __m128i m32 = _mm_set1_epi8(-32);
};

struct DequantizerQ4K final : public BaseDequantizer<block_q4_K> {
    DequantizerQ4K(const void * vx, size_t bx) : BaseDequantizer(vx, bx) {}
    template <typename Q8>
    inline void new_block(int i, const Q8& q8, __m256 * accd, __m512i * scales) {
        d = GGML_FP16_TO_FP32(x[i].d);
        bits.prepare(x[i].qs);
        auto all_scales = s8k.process_mins_and_scales_64(x[i].scales, -GGML_FP16_TO_FP32(x[i].dmin), i, q8, accd);
        scales[0] = _mm512_shuffle_epi8(all_scales, s8k.shuffles512[0]);
        scales[1] = _mm512_shuffle_epi8(all_scales, s8k.shuffles512[1]);
    }

    Q4Bits bits;
    Scales8K s8k;
};

struct DequantizerQ5K final : public BaseDequantizer<block_q5_K> {
    DequantizerQ5K(const void * vx, size_t bx) : BaseDequantizer(vx, bx) {}
    template <typename Q8>
    inline void new_block(int i, const Q8& q8, __m256 * accd, __m512i * scales) {
        d = GGML_FP16_TO_FP32(x[i].d);
        bits.prepare(x[i].qs);
        hbits.apply(x[i].qh, bits);
        auto all_scales = s8k.process_mins_and_scales_64(x[i].scales, -GGML_FP16_TO_FP32(x[i].dmin), i, q8, accd);
        scales[0] = _mm512_shuffle_epi8(all_scales, s8k.shuffles512[0]);
        scales[1] = _mm512_shuffle_epi8(all_scales, s8k.shuffles512[1]);
    }

    Q4Bits bits;
    HighBit5 hbits;
    Scales8K s8k;
};

struct DequantizerQ6K final : public BaseDequantizer<block_q6_K> {
    DequantizerQ6K(const void * vx, size_t bx) : BaseDequantizer(vx, bx) {}
    template <typename Q8>
    inline void new_block(int i, const Q8& q8, __m256 * accm, __m512i * scales) {
        d = GGML_FP16_TO_FP32(x[i].d);
        bits.prepare64(x[i].ql);
        add_high_bits(x[i].qh, bits);
        auto scales128 = _mm_loadu_si128((const __m128i *)x[i].scales);
        sc16.process_mins_and_scales(i, -32.f*d, scales128, scales128, q8, accm, scales);
    }

    inline void add_high_bits(const uint8_t * qh, Q4Bits& bits) const {
        auto hbits = _mm512_loadu_si512((const __m512i *)qh);
        auto tmp1 = _mm512_and_si512(_mm512_slli_epi16(hbits, 4), mh);
        auto tmp2 = _mm512_and_si512(_mm512_slli_epi16(hbits, 2), mh);
        bits.values[0] = _mm512_or_si512(bits.values[0], _mm512_permutex2var_epi64(tmp1, bits.perm.permute1, tmp2));
        bits.values[2] = _mm512_or_si512(bits.values[2], _mm512_permutex2var_epi64(tmp1, bits.perm.permute2, tmp2));
        tmp1 = _mm512_and_si512(hbits, mh);
        tmp2 = _mm512_and_si512(_mm512_srli_epi16(hbits, 2), mh);
        bits.values[1] = _mm512_or_si512(bits.values[1], _mm512_permutex2var_epi64(tmp1, bits.perm.permute1, tmp2));
        bits.values[3] = _mm512_or_si512(bits.values[3], _mm512_permutex2var_epi64(tmp1, bits.perm.permute2, tmp2));
    }

    Q4Bits bits;
    HighBit3 hbits;
    Scale16 sc16;

    const __m512i mh = _mm512_set1_epi8(0x30);

};

struct DequantizerIQ4XS final : public BaseDequantizer<block_iq4_xs> {
    DequantizerIQ4XS(const void * vx, size_t bx) : BaseDequantizer(vx, bx), values(load_iq4nl_values_512()) {}
    template <typename Q8>
    inline void new_block(int i, const Q8& q8, __m256 * accd, __m512i * scales) {
        d = GGML_FP16_TO_FP32(x[i].d);
        prepare(x[i].qs);
        auto scales128 = siq4.make_scales(*(const uint32_t *)x[i].scales_l, x[i].scales_h);
        s8k.accum_mins(scales128, q8, i, -128.f*d, accd);
        auto scales256 = MM256_SET_M128I(scales128, scales128);
        auto all_scales = _mm512_inserti32x8(_mm512_castsi256_si512(scales256), scales256, 1);
        scales[0] = _mm512_shuffle_epi8(all_scales, shuffles[0]);
        scales[1] = _mm512_shuffle_epi8(all_scales, shuffles[1]);
        scales[2] = _mm512_shuffle_epi8(all_scales, shuffles[2]);
        scales[3] = _mm512_shuffle_epi8(all_scales, shuffles[3]);
    }
    inline void prepare(const uint8_t * q4) {
        bits.prepare64(q4);
        // We now have in bits.valuse[0]: 0...15, 32...47, 64...79, 96...111
        //                bits.valuse[1]: 16..31, 48...63, 80...95, 112..127
        //                etc.
        auto tmp = _mm512_permutex2var_epi64(bits.values[0], permute1, bits.values[1]);
        bits.values[1] = _mm512_shuffle_epi8(values, _mm512_permutex2var_epi64(bits.values[0], permute2, bits.values[1]));
        bits.values[0] = _mm512_shuffle_epi8(values, tmp);
        tmp = _mm512_permutex2var_epi64(bits.values[2], permute1, bits.values[3]);
        bits.values[3] = _mm512_shuffle_epi8(values, _mm512_permutex2var_epi64(bits.values[2], permute2, bits.values[3]));
        bits.values[2] = _mm512_shuffle_epi8(values, tmp);
    }

    Q4Bits bits;
    Scales8KBase s8k;
    ScaleIQ4XS siq4;
    const __m512i values;
    const __m512i permute1 = _mm512_set_epi64(11, 10, 3, 2,  9,  8, 1, 0);
    const __m512i permute2 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
    const __m512i shuffles[4] = {
        _mm512_inserti32x8(_mm512_set1_epi16(0x0100), _mm256_set1_epi16(0x0302), 1),
        _mm512_inserti32x8(_mm512_set1_epi16(0x0504), _mm256_set1_epi16(0x0706), 1),
        _mm512_inserti32x8(_mm512_set1_epi16(0x0908), _mm256_set1_epi16(0x0b0a), 1),
        _mm512_inserti32x8(_mm512_set1_epi16(0x0d0c), _mm256_set1_epi16(0x0f0e), 1),
    };
};

template <typename Dequantizer>
static void mul_mat_qX_K_q8_K_AVX512_1(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    assert(n % QK_K == 0);
    const int nb = n / QK_K;

    constexpr int k_nx = 2;

    Q8<1> q8(info);

    Dequantizer deq1(vx, bx);
    Dequantizer deq2(vx, bx);

    Dequantizer * deq[k_nx];
    deq[0] = &deq1;
    deq[1] = &deq2;

    __m512i scales[2*k_nx];

    for (int ix = 0; ix < nrc_x; ++ix) {

        auto accd = _mm512_setzero_ps();
        auto accm = _mm256_setzero_ps();

        for (int kx = 0; kx < k_nx; ++kx) deq[kx]->new_row(ix);

        for (int i = 0; i < nb/k_nx; ++i) {

            for (int kx = 0; kx < k_nx; ++kx) deq[kx]->new_block(k_nx*i+kx, q8, &accm, scales+2*kx);

            for (int kx = 0; kx < k_nx; ++kx) {
                compute_block(0, k_nx*i+kx, deq[kx]->d, q8, deq[kx]->bits.values, scales+2*kx, &accd);
            }

        }
        if (2*(nb/2) < nb) {
            int i0 = 2*(nb/2);
            deq[0]->new_block(i0, q8, &accm, scales);
            compute_block(0, i0, deq[0]->d, q8, deq[0]->bits.values, scales, &accd);
        }

        auto sum256 = _mm256_add_ps(_mm512_castps512_ps256(accd), _mm512_extractf32x8_ps(accd, 1));
        info.store(ix, 0, hsum_float_8(_mm256_add_ps(accm, sum256)));
    }
}

template <typename Dequantizer, int nrc_y>
static void mul_mat_qX_K_q8_K_AVX512(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    assert(n % QK_K == 0);
    const int nb = n / QK_K;

    Q8<nrc_y> q8(info);

    Dequantizer deq(vx, bx);

    __m256  accm[nrc_y];
    __m512  accd[nrc_y];
    __m512i scales[2];

    for (int ix = 0; ix < nrc_x; ++ix) {

        for (int iy = 0; iy < nrc_y; ++iy) accd[iy] = _mm512_setzero_ps();
        for (int iy = 0; iy < nrc_y; ++iy) accm[iy] = _mm256_setzero_ps();

        deq.new_row(ix);

        for (int i = 0; i < nb; ++i) {

            deq.new_block(i, q8, accm, scales);

            for (int iy = 0; iy < nrc_y; ++iy) {
                const __m512i p1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), deq.bits.values[0], q8.load_quants64(iy, i, 0));
                const __m512i p2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), deq.bits.values[1], q8.load_quants64(iy, i, 1));
                const __m512i p3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), deq.bits.values[2], q8.load_quants64(iy, i, 2));
                const __m512i p4 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), deq.bits.values[3], q8.load_quants64(iy, i, 3));
                auto sumi = _mm512_dpwssd_epi32(_mm512_setzero_si512(), scales[0], _mm512_packs_epi32(p1, p2));
                sumi = _mm512_dpwssd_epi32(sumi, scales[1], _mm512_packs_epi32(p3, p4));
                accd[iy] = _mm512_fmadd_ps(_mm512_set1_ps(deq.d*q8.scale(iy, i)), _mm512_cvtepi32_ps(sumi), accd[iy]);
            }

        }

        for (int iy = 0; iy < nrc_y; ++iy) {
            auto sum256 = _mm256_add_ps(_mm512_castps512_ps256(accd[iy]), _mm512_extractf32x8_ps(accd[iy], 1));
            info.store(ix, iy, hsum_float_8(_mm256_add_ps(accm[iy], sum256)));
        }

    }
}

template <typename Dequantizer, int nrc_y>
static void mul_mat_iqX_k_q8_K_AVX512(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    assert(n % QK_K == 0);
    const int nb = n / QK_K;

    Q8<nrc_y> q8(info);

    Dequantizer deq(vx, bx);
    const bool prefetch = iqk_kq_prefetch_enabled();

    __m256  accm[nrc_y];
    __m512  accd[nrc_y];
    __m512i scales[4];

    for (int ix = 0; ix < nrc_x; ++ix) {

        for (int iy = 0; iy < nrc_y; ++iy) accd[iy] = _mm512_setzero_ps();
        for (int iy = 0; iy < nrc_y; ++iy) accm[iy] = _mm256_setzero_ps();

        deq.new_row(ix);

        for (int i = 0; i < nb; ++i) {
#if defined(__AVX2__) && defined(__SSE__)
            if (prefetch && i + 2 < nb) _mm_prefetch((const char *)(deq.x + i + 2), _MM_HINT_T0);
#endif

            deq.new_block(i, q8, accm, scales);

            for (int iy = 0; iy < nrc_y; ++iy) {
                // IQ4_XS spans the full uint8 range, so maddubs can saturate
                // before scale application. Accumulate exact 4-byte dots in
                // int32 and apply the duplicated signed int16 scale once.
                const __m512i p1 = _mm512_dpbusd_epi32(
                        _mm512_setzero_si512(), deq.bits.values[0], q8.load_quants64(iy, i, 0));
                const __m512i p2 = _mm512_dpbusd_epi32(
                        _mm512_setzero_si512(), deq.bits.values[1], q8.load_quants64(iy, i, 1));
                const __m512i p3 = _mm512_dpbusd_epi32(
                        _mm512_setzero_si512(), deq.bits.values[2], q8.load_quants64(iy, i, 2));
                const __m512i p4 = _mm512_dpbusd_epi32(
                        _mm512_setzero_si512(), deq.bits.values[3], q8.load_quants64(iy, i, 3));
                const __m512i sumi = _mm512_add_epi32(
                        _mm512_add_epi32(
                            _mm512_mullo_epi32(p1, _mm512_srai_epi32(scales[0], 16)),
                            _mm512_mullo_epi32(p2, _mm512_srai_epi32(scales[1], 16))),
                        _mm512_add_epi32(
                            _mm512_mullo_epi32(p3, _mm512_srai_epi32(scales[2], 16)),
                            _mm512_mullo_epi32(p4, _mm512_srai_epi32(scales[3], 16))));
                accd[iy] = _mm512_fmadd_ps(_mm512_set1_ps(deq.d*q8.scale(iy, i)), _mm512_cvtepi32_ps(sumi), accd[iy]);
            }

        }

        for (int iy = 0; iy < nrc_y; ++iy) {
            auto sum256 = _mm256_add_ps(_mm512_castps512_ps256(accd[iy]), _mm512_extractf32x8_ps(accd[iy], 1));
            info.store(ix, iy, hsum_float_8(_mm256_add_ps(accm[iy], sum256)));
        }

    }
}

// NEW-6(a): 16-column IQ4_XS x Q8_K direct kernel (func16, opt-in GGML_IQK_IQ_FUNC16=1).
// Each 256-weight superblock is decoded ONCE (4 ZMM of unsigned iq4nl+128 codes + 4 ZMM of
// int32 sub-block scales) and reused across 16 Q8_K activation columns held in 16 ZMM fp32
// accumulators. The -128 offset correction is folded into the int32 domain per block
// (sumi -= 128 * sum_j s_j * bsum_j) so no separate __m256 min-accumulators are needed.
// Overflow budget per int32 lane per block: |p_k| <= 4*241*127 = 122428, * |s| <= 32 -> 3.92M,
// 4 terms -> 15.7M; correction 128 * 2 * 32 * 16*127 = 16.6M; total < 33M << 2^31.
static void mul_mat_iq4_xs_q8_K_func16(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    constexpr int nrc_y = 16;
    assert(n % QK_K == 0);
    const int nb = n / QK_K;

    Q8<nrc_y> q8(info);
    DequantizerIQ4XS deq(vx, bx);
    const Scales8KBase s8k;

    __m512 accd[nrc_y];
    __m512i sc[4];

    for (int ix = 0; ix < nrc_x; ++ix) {

        for (int iy = 0; iy < nrc_y; ++iy) accd[iy] = _mm512_setzero_ps();

        deq.new_row(ix);

        for (int i = 0; i < nb; ++i) {
            const float d = GGML_FP16_TO_FP32(deq.x[i].d);
            deq.prepare(deq.x[i].qs);
            uint32_t scales_l;
            std::memcpy(&scales_l, deq.x[i].scales_l, sizeof(scales_l));
            const __m128i scales128 = deq.siq4.make_scales(scales_l, deq.x[i].scales_h);
            const __m256i mins = s8k.shuffle(scales128);  // 16 x int16, aligned with Q8_K bsums[16]
            const __m256i scales256 = MM256_SET_M128I(scales128, scales128);
            const __m512i all_scales = _mm512_inserti32x8(_mm512_castsi256_si512(scales256), scales256, 1);
            for (int k = 0; k < 4; ++k) {
                sc[k] = _mm512_srai_epi32(_mm512_shuffle_epi8(all_scales, deq.shuffles[k]), 16);
            }

            for (int iy = 0; iy < nrc_y; ++iy) {
                const __m512i p1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), deq.bits.values[0], q8.load_quants64(iy, i, 0));
                const __m512i p2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), deq.bits.values[1], q8.load_quants64(iy, i, 1));
                const __m512i p3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), deq.bits.values[2], q8.load_quants64(iy, i, 2));
                const __m512i p4 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), deq.bits.values[3], q8.load_quants64(iy, i, 3));
                __m512i sumi = _mm512_add_epi32(
                        _mm512_add_epi32(_mm512_mullo_epi32(p1, sc[0]), _mm512_mullo_epi32(p2, sc[1])),
                        _mm512_add_epi32(_mm512_mullo_epi32(p3, sc[2]), _mm512_mullo_epi32(p4, sc[3])));
                const __m256i m = _mm256_madd_epi16(mins, q8.load_bsums(iy, i));
                sumi = _mm512_sub_epi32(sumi, _mm512_zextsi256_si512(_mm256_slli_epi32(m, 7)));
                accd[iy] = _mm512_fmadd_ps(_mm512_set1_ps(d*q8.scale(iy, i)), _mm512_cvtepi32_ps(sumi), accd[iy]);
            }
        }

        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, _mm512_reduce_add_ps(accd[iy]));
        }
    }
}

#else
//====================================== AVX2 ==================================================

struct HighBit5 {
    inline void load(const uint8_t * h) { hbits = _mm256_loadu_si256((const __m256i *)h); }
    inline void apply(Q4Bits& bits, bool do_shift) {
        bits.values[0] = _mm256_or_si256(bits.values[0], _mm256_and_si256(_mm256_slli_epi16(hbits, 4), mh));
        bits.values[1] = _mm256_or_si256(bits.values[1], _mm256_and_si256(_mm256_slli_epi16(hbits, 3), mh));
        bits.values[2] = _mm256_or_si256(bits.values[2], _mm256_and_si256(_mm256_slli_epi16(hbits, 2), mh));
        bits.values[3] = _mm256_or_si256(bits.values[3], _mm256_and_si256(_mm256_slli_epi16(hbits, 1), mh));
        if (do_shift) {
            hbits = _mm256_srli_epi16(hbits, 4);
        }
    }
    const __m256i mh = _mm256_set1_epi8(0x10);
    __m256i hbits;
};

struct HighBit3 {
    inline void load(const uint8_t * h) { hbits = _mm256_loadu_si256((const __m256i *)h); }
    inline void apply(Q2Bits& bits, bool do_shift) {
        bits.values[0] = _mm256_or_si256(bits.values[0], _mm256_and_si256(_mm256_slli_epi16(hbits, 2), mh));
        bits.values[1] = _mm256_or_si256(bits.values[1], _mm256_and_si256(_mm256_slli_epi16(hbits, 1), mh));
        bits.values[2] = _mm256_or_si256(bits.values[2], _mm256_and_si256(hbits, mh));
        bits.values[3] = _mm256_or_si256(bits.values[3], _mm256_and_si256(_mm256_srli_epi16(hbits, 1), mh));
        if (do_shift) {
            hbits = _mm256_srli_epi16(hbits, 4);
        }
    }
    const __m256i mh = _mm256_set1_epi8(0x04);
    __m256i hbits;
};

template <typename Q8>
inline void compute_block(int iy, int i, float d, const Q8& q8, const __m512i * values, const __m512i * scales, __m512 * accd) {
    const __m512i p1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), values[0], q8.load_quants64(iy, i, 0));
    const __m512i p2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), values[1], q8.load_quants64(iy, i, 1));
    const __m512i p3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), values[2], q8.load_quants64(iy, i, 2));
    const __m512i p4 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), values[3], q8.load_quants64(iy, i, 3));
    auto sumi = _mm512_dpwssd_epi32(_mm512_setzero_si512(), scales[0], _mm512_packs_epi32(p1, p2));
    sumi = _mm512_dpwssd_epi32(sumi, scales[1], _mm512_packs_epi32(p3, p4));
    accd[iy] = _mm512_fmadd_ps(_mm512_set1_ps(d*q8.scale(iy, i)), _mm512_cvtepi32_ps(sumi), accd[iy]);
}

struct DequantizerQ2K final : public BaseDequantizer<block_q2_K> {
    DequantizerQ2K(const void * vx, size_t bx) : BaseDequantizer(vx, bx) {}

    template <typename Q8>
    inline void new_block(int i, const Q8& q8, __m256 * accm, __m256i * scales) {
        d = GGML_FP16_TO_FP32(x[i].d);
        const __m128i mins_and_scales = _mm_loadu_si128((const __m128i*)x[i].scales);
        const __m128i scales8 = _mm_and_si128(mins_and_scales, m4);
        const __m128i mins8 = _mm_and_si128(_mm_srli_epi16(mins_and_scales, 4), m4);
        process_mins_16(_mm256_cvtepi8_epi16(mins8), q8, i, -GGML_FP16_TO_FP32(x[i].dmin), accm);
        prepare_scales_16(_mm256_cvtepi8_epi16(scales8), scales);
    }
    inline void prepare(int i, int j) {
        bits.prepare(x[i].qs, j);
    }

    Q2Bits  bits;

    const __m128i m4 = _mm_set1_epi8(0xf);
};

struct DequantizerQ3K final : public BaseDequantizer<block_q3_K> {
    DequantizerQ3K(const void * vx, size_t bx) : BaseDequantizer(vx, bx) {}

    template <typename Q8>
    inline void new_block(int i, const Q8& q8, __m256 * accm, __m256i * scales) {
        d = GGML_FP16_TO_FP32(x[i].d);
        hbits.load(x[i].hmask);
        process_mins_and_scales_16(sc3.make_scales((const uint16_t *)x[i].scales), q8, i, -4.f*d, accm, scales);
    }
    inline void prepare(int i, int j) {
        bits.prepare(x[i].qs, j);
        hbits.apply(bits, j == 0);
    }

    Q2Bits  bits;
    HighBit3 hbits;
    ScaleQ3 sc3;

    const __m128i m32 = _mm_set1_epi8(-32);
};

struct DequantizerQ4K final : public BaseDequantizer<block_q4_K> {
    DequantizerQ4K(const void * vx, size_t bx) : BaseDequantizer(vx, bx) {}
    template <typename Q8>
    inline __m256i new_block(int i, const Q8& q8, __m256 * accd) {
        d = GGML_FP16_TO_FP32(x[i].d);
        return s8k.process_mins_and_scales(x[i].scales, -GGML_FP16_TO_FP32(x[i].dmin), i, q8, accd);
    }
    inline void prepare(int i, int j) {
        bits.prepare(x[i].qs, j);
    }

    Q4Bits bits;
    Scales8K s8k;
};

struct DequantizerQ5K final : public BaseDequantizer<block_q5_K> {
    DequantizerQ5K(const void * vx, size_t bx) : BaseDequantizer(vx, bx) {}
    template <typename Q8>
    inline __m256i new_block(int i, const Q8& q8, __m256 * accd) {
        d = GGML_FP16_TO_FP32(x[i].d);
        hbits.load(x[i].qh);
        return s8k.process_mins_and_scales(x[i].scales, -GGML_FP16_TO_FP32(x[i].dmin), i, q8, accd);
    }
    inline void prepare(int i, int j) {
        bits.prepare(x[i].qs, j);
        hbits.apply(bits, j == 0);
    }

    Q4Bits  bits;
    HighBit5 hbits;
    Scales8K s8k;
};

struct DequantizerQ6K final : public BaseDequantizer<block_q6_K> {
    DequantizerQ6K(const void * vx, size_t bx) : BaseDequantizer(vx, bx) {}
    template <typename Q8>
    inline void new_block(int i, const Q8& q8, __m256 * accm, __m256i * scales) {
        d = GGML_FP16_TO_FP32(x[i].d);
        process_mins_and_scales_16(_mm_loadu_si128((const __m128i *)x[i].scales), q8, i, -32.f*d, accm, scales);
    }
    inline void prepare(int i, int j) {
        bits.prepare64(x[i].ql, j);
        auto hbits = _mm256_loadu_si256((const __m256i *)x[i].qh + j);
        bits.values[0] = _mm256_or_si256(bits.values[0], _mm256_and_si256(_mm256_slli_epi16(hbits, 4), mh));
        bits.values[1] = _mm256_or_si256(bits.values[1], _mm256_and_si256(_mm256_slli_epi16(hbits, 2), mh));
        bits.values[2] = _mm256_or_si256(bits.values[2], _mm256_and_si256(hbits, mh));
        bits.values[3] = _mm256_or_si256(bits.values[3], _mm256_and_si256(_mm256_srli_epi16(hbits, 2), mh));
    }

    Q4Bits  bits;
    const __m256i mh = _mm256_set1_epi8(0x30);
};

struct DequantizerIQ4XS final : public BaseDequantizer<block_iq4_xs> {
    DequantizerIQ4XS(const void * vx, size_t bx) : BaseDequantizer(vx, bx), values(load_iq4nl_values_256()) {}
    template <typename Q8>
    inline __m256i new_block(int i, const Q8& q8, __m256 * accd) {
        d = GGML_FP16_TO_FP32(x[i].d);
        auto scales128 = siq4.make_scales(*(const uint32_t *)x[i].scales_l, x[i].scales_h);
        s8k.accum_mins(scales128, q8, i, -128.f*d, accd);
        return MM256_SET_M128I(scales128, scales128);
    }
    inline void prepare(int i, int j) {
        bits.prepare16(x[i].qs, j);
        bits.values[0] = _mm256_shuffle_epi8(values, bits.values[0]);
        bits.values[1] = _mm256_shuffle_epi8(values, bits.values[1]);
        bits.values[2] = _mm256_shuffle_epi8(values, bits.values[2]);
        bits.values[3] = _mm256_shuffle_epi8(values, bits.values[3]);
    }

    Q4Bits bits;
    Scales8K s8k;
    ScaleIQ4XS siq4;
    const __m256i values;
};

template <typename Dequantizer, int nrc_y>
static void mul_mat_qX_K_q8_K_T(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    assert(n % QK_K == 0);
    const int nb = n / QK_K;

    Q8<nrc_y> q8(info);

    Dequantizer deq(vx, bx);
    const bool prefetch = iqk_kq_prefetch_enabled();

    __m256  accd[nrc_y];
    __m256i scales[4];

    for (int ix = 0; ix < nrc_x; ++ix) {

        for (int iy = 0; iy < nrc_y; ++iy) accd[iy] = _mm256_setzero_ps();

        deq.new_row(ix);

        for (int i = 0; i < nb; ++i) {
#if defined(__AVX2__) && defined(__SSE__)
            if constexpr (std::is_same_v<Dequantizer, DequantizerIQ4XS>) {
                if (prefetch && i + 2 < nb) _mm_prefetch((const char *)(deq.x + i + 2), _MM_HINT_T0);
            }
#endif

            auto all_scales = deq.new_block(i, q8, accd);

            __m256i sumi[nrc_y];

            for (int j = 0; j < QK_K/128; ++j) {

                deq.prepare(i, j);

                set_scales_8(all_scales, j, scales);

                multiply_add(deq.bits, scales, j, i, q8, sumi);

            }

            for (int iy = 0; iy < nrc_y; ++iy) {
                const __m256 vd = _mm256_set1_ps(deq.d*q8.scale(iy, i));
                accd[iy] = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(sumi[iy]), accd[iy]);
            }

        }

        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, hsum_float_8(accd[iy]));
        }

    }
}

template <typename Dequantizer, int nrc_y>
static void mul_mat_qY_K_q8_K_T(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    assert(n%QK_K == 0);
    const int nb = n/QK_K;

    Q8<nrc_y> q8(info);

    __m256i all_scales[2];
    __m256i scales[4];
    __m256  accd[nrc_y];

    Dequantizer deq(vx, bx);

    for (int ix = 0; ix < nrc_x; ++ix) {

        deq.new_row(ix);

        for (int iy = 0; iy < nrc_y; ++iy) accd[iy] = _mm256_setzero_ps();

        for (int i = 0; i < nb; ++i) {

            deq.new_block(i, q8, accd, all_scales);

            __m256i sumi[nrc_y];

            for (int j = 0; j < QK_K/128; ++j) {
                deq.prepare(i, j);
                set_scales_16(all_scales[j], scales);
                multiply_add(deq.bits, scales, j, i, q8, sumi);
            }

            for (int iy = 0; iy < nrc_y; ++iy) {
                accd[iy] = _mm256_fmadd_ps(_mm256_set1_ps(deq.d*q8.scale(iy, i)), _mm256_cvtepi32_ps(sumi[iy]), accd[iy]);
            }

        }

        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, hsum_float_8(accd[iy]));
        }

    }

}

#endif

//    inline __m256i process_mins_and_scales(const uint8_t * data, float c, int i, const Q8& q8, __m256 * accd) {
//        make_q4_scales(data, utmp);
//        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]));
//        const __m128i mins128 = _mm256_extracti128_si256(mins_and_scales, 1);
//        accum_mins(mins128, q8, i, c, accd);
//        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
//        return MM256_SET_M128I(sc128, sc128);
//    }
//
//    inline void new_block(int i, const Q8& q8, __m256 * accd, __m512i * scales) {
//        d = GGML_FP16_TO_FP32(x[i].d);
//        bits.prepare(x[i].qs);
//        auto all_scales = s8k.process_mins_and_scales_64(x[i].scales, -GGML_FP16_TO_FP32(x[i].dmin), i, q8, accd);
//        scales[0] = _mm512_shuffle_epi8(all_scales, s8k.shuffles512[0]);
//        scales[1] = _mm512_shuffle_epi8(all_scales, s8k.shuffles512[1]);
//    }


struct Q4Bits_AVX2 {
    inline void prepare(const uint8_t * q4, int j) {
        auto q4bits = _mm256_loadu_si256((const __m256i*)q4 + 2*j+0);
        values[0] = _mm256_and_si256(q4bits, ml);
        values[1] = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), ml);
        q4bits = _mm256_loadu_si256((const __m256i*)q4 + 2*j+1);
        values[2] = _mm256_and_si256(q4bits, ml);
        values[3] = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), ml);
    }
    __m256i values[4];
    const __m256i ml = _mm256_set1_epi8(0xf);
};

struct DequantizerQ4K_AVX2 final : public BaseDequantizer<block_q4_K> {
    DequantizerQ4K_AVX2(const void * vx, size_t bx) : BaseDequantizer(vx, bx) {}
    inline void prepare(int i, int j) {
        bits.prepare(x[i].qs, j);
    }
    Q4Bits_AVX2 bits;
};

struct DequantizerQ5K_AVX2 final : public BaseDequantizer<block_q5_K> {
    DequantizerQ5K_AVX2(const void * vx, size_t bx) : BaseDequantizer(vx, bx) {}
    inline void prepare(int i, int j) {
        bits.prepare(x[i].qs, j);
        if (j == 0) {
            hbits = _mm256_loadu_si256((const __m256i *)x[i].qh);
        }
#ifdef HAVE_FANCY_SIMD
        apply_hbits(j);
#else
        if (j != 0) {
            hbits = _mm256_srli_epi16(hbits, 4);
        }
        apply_hbits();
#endif
    }
#ifdef HAVE_FANCY_SIMD
    inline void apply_hbits(int j) {
        const int shift = 4*j;
        bits.values[0] = _mm256_mask_add_epi8(bits.values[0], _mm256_test_epi8_mask(hbits, _mm256_set1_epi8(1 << (shift + 0))), bits.values[0], mh);
        bits.values[1] = _mm256_mask_add_epi8(bits.values[1], _mm256_test_epi8_mask(hbits, _mm256_set1_epi8(1 << (shift + 1))), bits.values[1], mh);
        bits.values[2] = _mm256_mask_add_epi8(bits.values[2], _mm256_test_epi8_mask(hbits, _mm256_set1_epi8(1 << (shift + 2))), bits.values[2], mh);
        bits.values[3] = _mm256_mask_add_epi8(bits.values[3], _mm256_test_epi8_mask(hbits, _mm256_set1_epi8(1 << (shift + 3))), bits.values[3], mh);
    }
#else
    inline void apply_hbits() {
        bits.values[0] = _mm256_or_si256(bits.values[0], _mm256_and_si256(_mm256_slli_epi16(hbits, 4), mh));
        bits.values[1] = _mm256_or_si256(bits.values[1], _mm256_and_si256(_mm256_slli_epi16(hbits, 3), mh));
        bits.values[2] = _mm256_or_si256(bits.values[2], _mm256_and_si256(_mm256_slli_epi16(hbits, 2), mh));
        bits.values[3] = _mm256_or_si256(bits.values[3], _mm256_and_si256(_mm256_slli_epi16(hbits, 1), mh));
    }
#endif

    const __m256i mh = _mm256_set1_epi8(0x10);
    Q4Bits_AVX2 bits;
    __m256i hbits;
};

#ifdef HAVE_FANCY_SIMD
inline __m128i unpack_q4_scales(const uint8_t * scales) {
    const __m128i packed = _mm_loadu_si128((const __m128i *)scales);
    const __m128i ordered = _mm_shuffle_epi8(packed, _mm_setr_epi8(
         0,  1,  2,  3,  8,  9, 10, 11,  4,  5,  6,  7,  8,  9, 10, 11));
    const __m128i low = _mm_and_si128(ordered, _mm_setr_epi8(
        0x3f, 0x3f, 0x3f, 0x3f, 0x0f, 0x0f, 0x0f, 0x0f,
        0x3f, 0x3f, 0x3f, 0x3f, 0x0f, 0x0f, 0x0f, 0x0f));
    const __m128i high = _mm_and_si128(_mm_srli_epi16(ordered, 4), _mm_set1_epi8(0x0f));
    const __m128i upper = _mm_shuffle_epi8(
        _mm_and_si128(_mm_srli_epi16(packed, 2), _mm_set1_epi8(0x30)),
        _mm_setr_epi8(-1, -1, -1, -1, 0, 1, 2, 3, -1, -1, -1, -1, 4, 5, 6, 7));
    return _mm_or_si128(_mm_blend_epi32(low, high, 0x8), upper);
}
#endif

template <typename Dequantizer, int nrc_y>
static void mul_mat_qX_K_q8_2_X4_T(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    assert(n % QK_K == 0);
    const int nb = n / QK_K;

    Q8<nrc_y, block_q8_2_x4> q8(info);
    const bool prefetch = iqk_kq_prefetch_enabled();

    Dequantizer deq(vx, bx);

    [[maybe_unused]] uint32_t utmp[4];
    __m256  accd[nrc_y];
    __m256  scales[2];
    if (nrc_x <= 0) return;

    struct ActivationMetadata {
        float dy[8];
        float my[8];
    };
    const bool meta_tls = iqk_kq_meta_tls_enabled();
    thread_local std::vector<ActivationMetadata> metadata_buffer;
    ActivationMetadata * metadata = nullptr;
    if (!meta_tls || nrc_y != 1) {
        const size_t count = size_t(nb)*nrc_y;
        if (meta_tls) {
            if (metadata_buffer.size() < count) metadata_buffer.resize(count);
            metadata = metadata_buffer.data();
        } else {
            metadata = new ActivationMetadata[count];
        }
    }
    if (metadata) for (int i = 0; i < nb; ++i) {
        for (int iy = 0; iy < nrc_y; ++iy) {
            auto& meta = metadata[size_t(i)*nrc_y + iy];
            auto d4_1 = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(q8.y[iy][2*i+0].d)));
            auto d4_2 = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(q8.y[iy][2*i+1].d)));
            auto dy = _mm256_castsi256_ps(_mm256_slli_epi32(MM256_SET_M128I(d4_2, d4_1), 16));
            _mm256_storeu_ps(meta.dy, dy);
            auto m4_1 = _mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)(q8.y[iy][2*i+0].d+4)));
            auto m4_2 = _mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)(q8.y[iy][2*i+1].d+4)));
            auto myi  = MM256_SET_M128I(m4_2, m4_1);
            auto my   = _mm256_mul_ps(dy, _mm256_cvtepi32_ps(myi));
            _mm256_storeu_ps(meta.my, my);
        }
    }
#ifdef HAVE_FANCY_SIMD
    const __m512i sumi_perm = _mm512_set_epi32(0, 0, 0, 0, 0, 0, 0, 0, 28, 20, 12, 4, 24, 16, 8, 0);
#endif

    for (int ix = 0; ix < nrc_x; ++ix) {

        for (int iy = 0; iy < nrc_y; ++iy) accd[iy] = _mm256_setzero_ps();

        deq.new_row(ix);

        if constexpr (nrc_y == 1) {
            struct BlockData {
                __m256 mins;
                __m256 my;
                __m256 scales[2];
            };

            auto prepare_block = [&](int i, BlockData& data) {
                deq.d = GGML_FP16_TO_FP32(deq.x[i].d);
                auto vm = _mm256_cvtph_ps(_mm_set1_epi16(deq.x[i].dmin));
#ifdef HAVE_FANCY_SIMD
                const __m128i mins_and_scales = unpack_q4_scales(deq.x[i].scales);
#else
                make_q4_scales(deq.x[i].scales, utmp);
                const __m128i mins_and_scales = _mm_loadu_si128((const __m128i *)utmp);
#endif
                data.mins = _mm256_mul_ps(vm, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(mins_and_scales, 8))));
                data.mins = _mm256_mul_ps(_mm256_set1_ps(-1.f), data.mins);

                auto d4_1 = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(q8.y[0][2*i+0].d)));
                auto d4_2 = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(q8.y[0][2*i+1].d)));
                auto dy = _mm256_castsi256_ps(_mm256_slli_epi32(MM256_SET_M128I(d4_2, d4_1), 16));
                auto m4_1 = _mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)(q8.y[0][2*i+0].d+4)));
                auto m4_2 = _mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)(q8.y[0][2*i+1].d+4)));
                data.my = _mm256_mul_ps(dy, _mm256_cvtepi32_ps(MM256_SET_M128I(m4_2, m4_1)));

                auto all_scales = _mm256_mul_ps(_mm256_set1_ps(deq.d), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(mins_and_scales)));
                auto scales_l = _mm256_set_m128(_mm256_castps256_ps128(all_scales), _mm256_castps256_ps128(all_scales));
                auto scales_h = _mm256_extractf128_ps(all_scales, 1);
                auto dy_l = _mm256_castps256_ps128(dy);
                auto dy_h = _mm256_extractf128_ps(dy, 1);
                data.scales[0] = _mm256_mul_ps(scales_l, _mm256_set_m128(dy_l, dy_l));
                data.scales[1] = _mm256_mul_ps(_mm256_set_m128(scales_h, scales_h), _mm256_set_m128(dy_h, dy_h));
            };

            auto compute_sums = [&](int i, __m256i * sums) {
#if defined(__AVX2__) && defined(__SSE__)
                if (prefetch && i + 2 < nb) _mm_prefetch((const char *)(deq.x + i + 2), _MM_HINT_T0);
#endif
#ifdef HAVE_FANCY_SIMD
                if constexpr (std::is_same_v<Dequantizer, DequantizerQ5K_AVX2>) {
                    const __m256i q4_0 = _mm256_loadu_si256((const __m256i *)deq.x[i].qs + 0);
                    const __m256i q4_1 = _mm256_loadu_si256((const __m256i *)deq.x[i].qs + 1);
                    const __m256i q4_2 = _mm256_loadu_si256((const __m256i *)deq.x[i].qs + 2);
                    const __m256i q4_3 = _mm256_loadu_si256((const __m256i *)deq.x[i].qs + 3);
                    const __m512i hbits = _mm512_broadcast_i32x8(_mm256_loadu_si256((const __m256i *)deq.x[i].qh));
                    const __m512i ml = _mm512_set1_epi8(0xf);
                    const __m512i mh = _mm512_set1_epi8(0x10);
                    const __m512i hmask[4] = {
                        _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_set1_epi8(0x01)), _mm256_set1_epi8(0x10), 1),
                        _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_set1_epi8(0x02)), _mm256_set1_epi8(0x20), 1),
                        _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_set1_epi8(0x04)), _mm256_set1_epi8(0x40), 1),
                        _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_set1_epi8(0x08)), _mm256_set1_epi8((char)0x80), 1),
                    };
                    const __m512i q4_02 = _mm512_inserti32x8(_mm512_castsi256_si512(q4_0), q4_2, 1);
                    const __m512i q4_13 = _mm512_inserti32x8(_mm512_castsi256_si512(q4_1), q4_3, 1);
                    __m512i qx[4] = {
                        _mm512_and_si512(q4_02, ml),
                        _mm512_and_si512(_mm512_srli_epi16(q4_02, 4), ml),
                        _mm512_and_si512(q4_13, ml),
                        _mm512_and_si512(_mm512_srli_epi16(q4_13, 4), ml),
                    };
                    for (int k = 0; k < 4; ++k) {
                        qx[k] = _mm512_mask_add_epi8(qx[k], _mm512_test_epi8_mask(hbits, hmask[k]), qx[k], mh);
                    }

                    const block_q8_2_x4& y0 = q8.y[0][2*i+0];
                    const block_q8_2_x4& y1 = q8.y[0][2*i+1];
                    __m512i qy[4];
                    for (int k = 0; k < 4; ++k) {
                        qy[k] = _mm512_inserti32x8(
                            _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)y0.qs + k)),
                            _mm256_loadu_si256((const __m256i *)y1.qs + k), 1);
                    }

                    auto sumi1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), qx[0], qy[0]);
                    auto sumi2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), qx[1], qy[1]);
                    auto sumi3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), qx[2], qy[2]);
                    auto sumi4 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), qx[3], qy[3]);
                    sumi1 = _mm512_add_epi32(_mm512_unpacklo_epi32(sumi1, sumi2), _mm512_unpackhi_epi32(sumi1, sumi2));
                    sumi3 = _mm512_add_epi32(_mm512_unpacklo_epi32(sumi3, sumi4), _mm512_unpackhi_epi32(sumi3, sumi4));
                    sumi1 = _mm512_add_epi32(_mm512_unpacklo_epi64(sumi1, sumi3), _mm512_unpackhi_epi64(sumi1, sumi3));
                    sums[0] = _mm512_castsi512_si256(sumi1);
                    sums[1] = _mm512_extracti32x8_epi32(sumi1, 1);
                    return;
                }
#endif
                for (int j = 0; j < QK_K/128; ++j) {
                    deq.prepare(i, j);
                    const block_q8_2_x4& y = q8.y[0][2*i+j];
#ifdef HAVE_FANCY_SIMD
                    auto sumi1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), deq.bits.values[0], _mm256_loadu_si256((const __m256i*)y.qs+0));
                    auto sumi2 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), deq.bits.values[1], _mm256_loadu_si256((const __m256i*)y.qs+1));
                    auto sumi3 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), deq.bits.values[2], _mm256_loadu_si256((const __m256i*)y.qs+2));
                    auto sumi4 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), deq.bits.values[3], _mm256_loadu_si256((const __m256i*)y.qs+3));
                    sumi1 = _mm256_add_epi32(_mm256_unpacklo_epi32(sumi1, sumi2), _mm256_unpackhi_epi32(sumi1, sumi2));
                    sumi3 = _mm256_add_epi32(_mm256_unpacklo_epi32(sumi3, sumi4), _mm256_unpackhi_epi32(sumi3, sumi4));
                    sums[j] = _mm256_add_epi32(_mm256_unpacklo_epi64(sumi1, sumi3), _mm256_unpackhi_epi64(sumi1, sumi3));
#else
                    auto sumi1 = _mm256_maddubs_epi16(deq.bits.values[0], _mm256_loadu_si256((const __m256i*)y.qs+0));
                    auto sumi2 = _mm256_maddubs_epi16(deq.bits.values[1], _mm256_loadu_si256((const __m256i*)y.qs+1));
                    auto sumi3 = _mm256_maddubs_epi16(deq.bits.values[2], _mm256_loadu_si256((const __m256i*)y.qs+2));
                    auto sumi4 = _mm256_maddubs_epi16(deq.bits.values[3], _mm256_loadu_si256((const __m256i*)y.qs+3));
                    sumi1 = _mm256_add_epi16(_mm256_unpacklo_epi32(sumi1, sumi2), _mm256_unpackhi_epi32(sumi1, sumi2));
                    sumi3 = _mm256_add_epi16(_mm256_unpacklo_epi32(sumi3, sumi4), _mm256_unpackhi_epi32(sumi3, sumi4));
                    sumi1 = _mm256_add_epi16(_mm256_unpacklo_epi64(sumi1, sumi3), _mm256_unpackhi_epi64(sumi1, sumi3));
                    sums[j] = _mm256_madd_epi16(_mm256_set1_epi16(1), sumi1);
#endif
                }
            };

            auto accumulate_block = [&](const BlockData& data, const __m256i * sums) {
                accd[0] = _mm256_fmadd_ps(data.my, data.mins, accd[0]);
                for (int j = 0; j < QK_K/128; ++j) {
                    accd[0] = _mm256_fmadd_ps(data.scales[j], _mm256_cvtepi32_ps(sums[j]), accd[0]);
                }
            };

            int i = 0;
            for (; i + 1 < nb; i += 2) {
                BlockData data[2];
                __m256i sums[2][QK_K/128];
                compute_sums(i + 0, sums[0]);
                prepare_block(i + 0, data[0]);
                compute_sums(i + 1, sums[1]);
                accumulate_block(data[0], sums[0]);
                prepare_block(i + 1, data[1]);
                accumulate_block(data[1], sums[1]);
            }
            if (i < nb) {
                BlockData data;
                __m256i sums[QK_K/128];
                compute_sums(i, sums);
                prepare_block(i, data);
                accumulate_block(data, sums);
            }
        } else {
        for (int i = 0; i < nb; ++i) {
#if defined(__AVX2__) && defined(__SSE__)
            if (prefetch && i + 2 < nb) _mm_prefetch((const char *)(deq.x + i + 2), _MM_HINT_T0);
#endif
            {
                const char * pf;
                if (i + 8 < nb) {
                    pf = (const char *)(deq.x + i + 8);
                } else if (ix + 1 < nrc_x) {
                    pf = (const char *)(deq.x + nb) + (i + 8 - nb) * sizeof(*deq.x);
                } else {
                    pf = nullptr;
                }
                if (pf) {
                    __builtin_prefetch(pf + 0);
                    __builtin_prefetch(pf + 64);
                    __builtin_prefetch(pf + 128);
                }
            }

            deq.d = GGML_FP16_TO_FP32(deq.x[i].d);
            auto vm = _mm256_cvtph_ps(_mm_set1_epi16(deq.x[i].dmin));
#ifdef HAVE_FANCY_SIMD
            const __m128i mins_and_scales = unpack_q4_scales(deq.x[i].scales);
#else
            make_q4_scales(deq.x[i].scales, utmp);
            const __m128i mins_and_scales = _mm_loadu_si128((const __m128i *)utmp);
#endif
            auto mins = _mm256_mul_ps(vm, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(mins_and_scales, 8))));
            mins = _mm256_mul_ps(_mm256_set1_ps(-1.f), mins);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto my = _mm256_loadu_ps(metadata[size_t(i)*nrc_y + iy].my);
                accd[iy]  = _mm256_fmadd_ps(my, mins, accd[iy]);
            }

            auto all_scales = _mm256_mul_ps(_mm256_set1_ps(deq.d), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(mins_and_scales)));
            scales[0] = _mm256_set_m128(_mm256_castps256_ps128(all_scales), _mm256_castps256_ps128(all_scales));
            auto scales_h = _mm256_extractf128_ps(all_scales, 1);
            scales[1] = _mm256_set_m128(scales_h, scales_h);

            for (int j = 0; j < QK_K/128; ++j) {

                deq.prepare(i, j);

                for (int iy = 0; iy < nrc_y; ++iy) {
                    const block_q8_2_x4& y = q8.y[iy][2*i+j];
#ifdef HAVE_FANCY_SIMD
                    const __m512i v01 = _mm512_inserti32x8(_mm512_castsi256_si512(deq.bits.values[0]), deq.bits.values[1], 1);
                    const __m512i v23 = _mm512_inserti32x8(_mm512_castsi256_si512(deq.bits.values[2]), deq.bits.values[3], 1);
                    const __m512i pA = _mm512_dpbusd_epi32(_mm512_setzero_si512(), v01, _mm512_loadu_si512((const __m512i*)y.qs+0));
                    const __m512i pB = _mm512_dpbusd_epi32(_mm512_setzero_si512(), v23, _mm512_loadu_si512((const __m512i*)y.qs+1));
                    auto sa = _mm512_add_epi32(pA, _mm512_shuffle_epi32(pA, _MM_PERM_ENUM(0xb1)));
                    sa = _mm512_add_epi32(sa, _mm512_shuffle_epi32(sa, _MM_PERM_ENUM(0x4e)));
                    auto sb = _mm512_add_epi32(pB, _mm512_shuffle_epi32(pB, _MM_PERM_ENUM(0xb1)));
                    sb = _mm512_add_epi32(sb, _mm512_shuffle_epi32(sb, _MM_PERM_ENUM(0x4e)));
                    auto sumi1 = _mm512_castsi512_si256(_mm512_permutex2var_epi32(sa, sumi_perm, sb));
#else
                    auto sumi1 = _mm256_maddubs_epi16(deq.bits.values[0], _mm256_loadu_si256((const __m256i*)y.qs+0));
                    auto sumi2 = _mm256_maddubs_epi16(deq.bits.values[1], _mm256_loadu_si256((const __m256i*)y.qs+1));
                    auto sumi3 = _mm256_maddubs_epi16(deq.bits.values[2], _mm256_loadu_si256((const __m256i*)y.qs+2));
                    auto sumi4 = _mm256_maddubs_epi16(deq.bits.values[3], _mm256_loadu_si256((const __m256i*)y.qs+3));
                    sumi1 = _mm256_add_epi16(_mm256_unpacklo_epi32(sumi1, sumi2), _mm256_unpackhi_epi32(sumi1, sumi2));
                    sumi3 = _mm256_add_epi16(_mm256_unpacklo_epi32(sumi3, sumi4), _mm256_unpackhi_epi32(sumi3, sumi4));
                    sumi1 = _mm256_add_epi16(_mm256_unpacklo_epi64(sumi1, sumi3), _mm256_unpackhi_epi64(sumi1, sumi3));
                    sumi1 = _mm256_madd_epi16(_mm256_set1_epi16(1), sumi1);
#endif
                    auto dy4 = _mm_loadu_ps(metadata[size_t(i)*nrc_y + iy].dy + 4*j);
                    auto d4d8 = _mm256_mul_ps(scales[j], _mm256_set_m128(dy4, dy4));
                    accd[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi1), accd[iy]);
                }

            }

        }
        }

        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, hsum_float_8(accd[iy]));
        }

    }
    if (!meta_tls) delete[] metadata;
}

#ifdef HAVE_FANCY_SIMD
// -------------------------------------------------------------------------------------------------
// OPT-41: GGML_IQK_Q4_K_ZMM_DENSE=1 (default OFF) -- 512-bit AVX-512 VNNI dense Q4_K / Q5_K x Q8_2_X4
// GEMV/GEMM for ny = 1..8 (ny > 8 is tiled by MulMat::mul_mat_NxM).
//
// Lane layout: ZMM m (m = 0..3) holds, in qword k (k = 0..7), elements 8m..8m+7 of sub-block k. With
// both weights and activations in this layout, every 32-bit lane of all 4 ZMMs belongs to a single
// sub-block, so the 4 vpdpbusd per (row, block, iy) chain into ONE accumulator and need zero integer
// horizontal reduction: sub-block k lands in lanes 2k, 2k+1. Weight side: 1 vpermt2q + srlv + and per
// ZMM (qword k of ZMM m = qs qword 4*(k/2)+m, nibble k%2; Q5_K adds 1 test + 1 masked add for qh).
// L1d tiling: K is processed in chunks whose reordered activations (<= 24 KiB, on the stack, zero heap)
// stay L1-resident while being reused across a tile of up to 64 rows; per-(row, iy) partial sums are
// carried in a 2 KiB stack array. Weights are software-prefetched kPfDist blocks ahead (crossing into
// the next row of the tile at the chunk end).
// -------------------------------------------------------------------------------------------------
static inline bool iqk_q4_k_zmm_dense_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * s = std::getenv("GGML_IQK_Q4_K_ZMM_DENSE");
        v = (s == nullptr || strcmp(s, "0") != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

struct alignas(64) Q4KZmmDenseAct {
    __m512i q[4];      // q[m], qword k = sub-block k, elements 8m..8m+7
    float   dy16[16];  // lane l: dy of sub-block l/2
    float   my16[16];  // lane 2k: dy*s of sub-block k, odd lanes 0
};

template <int nrc_y>
static inline void iqk_q4_k_zmm_dense_prep_act(const Q8<nrc_y, block_q8_2_x4> & q8, int i0, int i1, Q4KZmmDenseAct * act) {
    const __m512i k_dup = _mm512_set_epi32(7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0);
    // Y0 = sub0|sub1, Y1 = sub2|sub3 (4 qwords per sub-block): qword k of ZMM m <- sub-block k qword m
    const __m512i a_idx = _mm512_set_epi64(12, 8, 4, 0, 12, 8, 4, 0);
    for (int i = i0; i < i1; ++i) {
        for (int iy = 0; iy < nrc_y; ++iy) {
            const block_q8_2_x4 & y0 = q8.y[iy][2 * i + 0];
            const block_q8_2_x4 & y1 = q8.y[iy][2 * i + 1];
            const __m512i Y0 = _mm512_loadu_si512((const __m512i *) (y0.qs +  0));
            const __m512i Y1 = _mm512_loadu_si512((const __m512i *) (y0.qs + 64));
            const __m512i Y2 = _mm512_loadu_si512((const __m512i *) (y1.qs +  0));
            const __m512i Y3 = _mm512_loadu_si512((const __m512i *) (y1.qs + 64));
            Q4KZmmDenseAct & a = act[(size_t) (i - i0) * nrc_y + iy];
            for (int m = 0; m < 4; ++m) {
                const __m512i idx = _mm512_add_epi64(a_idx, _mm512_set1_epi64(m));
                const __m512i lo  = _mm512_permutex2var_epi64(Y0, idx, Y1);
                const __m512i hi  = _mm512_permutex2var_epi64(Y2, idx, Y3);
                _mm512_store_si512(a.q + m, _mm512_inserti64x4(lo, _mm512_castsi512_si256(hi), 1));
            }
            const __m128i d4_1 = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(y0.d)));
            const __m128i d4_2 = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(y1.d)));
            const __m256  dy   = _mm256_castsi256_ps(_mm256_slli_epi32(MM256_SET_M128I(d4_2, d4_1), 16));
            const __m128i m4_1 = _mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)(y0.d + 4)));
            const __m128i m4_2 = _mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)(y1.d + 4)));
            const __m256  my   = _mm256_mul_ps(dy, _mm256_cvtepi32_ps(MM256_SET_M128I(m4_2, m4_1)));
            _mm512_store_ps(a.dy16, _mm512_permutexvar_ps(k_dup, _mm512_castps256_ps512(dy)));
            _mm512_store_ps(a.my16, _mm512_maskz_permutexvar_ps(0x5555, k_dup, _mm512_castps256_ps512(my)));
        }
    }
}

template <typename Block, int nrc_y>
static void mul_mat_q45_K_q8_2_X4_zmm_dense(int n, const void * vx, size_t bx, const DataInfo & info, int nrc_x) {
    static_assert(nrc_y >= 1 && nrc_y <= 8);
    constexpr bool is_q5 = std::is_same_v<Block, block_q5_K>;
    static_assert(is_q5 || std::is_same_v<Block, block_q4_K>);
    assert(n % QK_K == 0);
    if (nrc_x <= 0) return;
    const int nb = n / QK_K;

    Q8<nrc_y, block_q8_2_x4> q8(info);

    constexpr int kActEntries = 64;                                   // 64 * 384 B = 24 KiB (half of Zen5 L1d)
    constexpr int kChunk      = kActEntries / nrc_y > 0 ? kActEntries / nrc_y : 1;
    constexpr int kRowTile    = 64;
    constexpr int kPfDist     = 8;                            // 8 x 144 B ahead: beat 2 on DRAM-bound K=17408 ny=2 (A/B on Zen5)
    constexpr bool kSplitMin  = nrc_y <= 4;                           // separate min accumulators while registers are plentiful
    Q4KZmmDenseAct act[kChunk * nrc_y];
    float part[kRowTile * nrc_y] = {};

    const __m512i z_zero  = _mm512_setzero_si512();
    const __m512i z_m0f   = _mm512_set1_epi8(0x0f);
    const __m512i w_shift = _mm512_set_epi64(4, 0, 4, 0, 4, 0, 4, 0);
    const __m512i w_idx0  = _mm512_set_epi64(12, 12, 8, 8, 4, 4, 0, 0);
    const __m512i w_one   = _mm512_set1_epi64(1);
    const __m128i k_sc    = _mm_setr_epi8(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    const __m128i k_mn    = _mm_setr_epi8(8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15);
    [[maybe_unused]] const __m512i z_m10  = _mm512_set1_epi8(0x10);
    // Q5_K: high bit of sub-block k element p is bit k of qh[p] -> qword k tests bit k of every byte
    [[maybe_unused]] const __m512i z_hsel = _mm512_set_epi64(
            (int64_t) 0x8080808080808080ULL, 0x4040404040404040LL, 0x2020202020202020LL, 0x1010101010101010LL,
            0x0808080808080808LL, 0x0404040404040404LL, 0x0202020202020202LL, 0x0101010101010101LL);

    for (int ix0 = 0; ix0 < nrc_x; ix0 += kRowTile) {
        const int nx = std::min(kRowTile, nrc_x - ix0);
        for (int i0 = 0; i0 < nb; i0 += kChunk) {
            const int i1 = std::min(nb, i0 + kChunk);
            iqk_q4_k_zmm_dense_prep_act<nrc_y>(q8, i0, i1, act);
            for (int r = 0; r < nx; ++r) {
                const Block * x = (const Block *) ((const char *) vx + (size_t) (ix0 + r) * bx);
                __m512 acc[nrc_y];
                __m512 accm[kSplitMin ? nrc_y : 1];
                for (int iy = 0; iy < nrc_y; ++iy) acc[iy] = _mm512_setzero_ps();
                if constexpr (kSplitMin) for (int iy = 0; iy < nrc_y; ++iy) accm[iy] = _mm512_setzero_ps();

                for (int i = i0; i < i1; ++i) {
                    {
                        // next blocks of this row's chunk, then the same chunk of the next row in the tile
                        const char * pf = nullptr;
                        if (i + kPfDist < i1) {
                            pf = (const char *) (x + i + kPfDist);
                        } else if (r + 1 < nx && i0 + i + kPfDist - i1 < i1) {
                            pf = (const char *) vx + (size_t) (ix0 + r + 1) * bx + (size_t) (i0 + i + kPfDist - i1) * sizeof(Block);
                        }
                        if (pf) {
                            _mm_prefetch(pf +   0, _MM_HINT_T0);
                            _mm_prefetch(pf +  64, _MM_HINT_T0);
                            _mm_prefetch(pf + 128, _MM_HINT_T0);
                            _mm_prefetch(pf + sizeof(Block) - 1, _MM_HINT_T0);
                        }
                    }
                    const Block & blk = x[i];

                    const __m128i ms  = unpack_q4_scales(blk.scales);
                    const __m512  wsc = _mm512_mul_ps(_mm512_set1_ps(GGML_FP16_TO_FP32(blk.d)),
                            _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_shuffle_epi8(ms, k_sc))));
                    const __m512  wmn = _mm512_mul_ps(_mm512_set1_ps(-GGML_FP16_TO_FP32(blk.dmin)),
                            _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_shuffle_epi8(ms, k_mn))));

                    __m512i v[4];
                    {
                        const __m512i Q0 = _mm512_loadu_si512((const __m512i *) (blk.qs +  0));
                        const __m512i Q1 = _mm512_loadu_si512((const __m512i *) (blk.qs + 64));
                        __m512i idx = w_idx0;
                        for (int m = 0; m < 4; ++m) {
                            v[m] = _mm512_and_si512(_mm512_srlv_epi64(_mm512_permutex2var_epi64(Q0, idx, Q1), w_shift), z_m0f);
                            if constexpr (is_q5) {
                                uint64_t h;
                                std::memcpy(&h, blk.qh + 8 * m, sizeof(h));
                                const __mmask64 hm = _mm512_test_epi8_mask(_mm512_set1_epi64((int64_t) h), z_hsel);
                                v[m] = _mm512_mask_add_epi8(v[m], hm, v[m], z_m10);
                            }
                            idx = _mm512_add_epi64(idx, w_one);
                        }
                    }

                    const Q4KZmmDenseAct * a = act + (size_t) (i - i0) * nrc_y;
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        __m512i s = _mm512_dpbusd_epi32(z_zero, v[0], _mm512_load_si512(a[iy].q + 0));
                        s = _mm512_dpbusd_epi32(s, v[1], _mm512_load_si512(a[iy].q + 1));
                        s = _mm512_dpbusd_epi32(s, v[2], _mm512_load_si512(a[iy].q + 2));
                        s = _mm512_dpbusd_epi32(s, v[3], _mm512_load_si512(a[iy].q + 3));
                        acc[iy] = _mm512_fmadd_ps(_mm512_mul_ps(wsc, _mm512_load_ps(a[iy].dy16)), _mm512_cvtepi32_ps(s), acc[iy]);
                        if constexpr (kSplitMin) {
                            accm[iy] = _mm512_fmadd_ps(wmn, _mm512_load_ps(a[iy].my16), accm[iy]);
                        } else {
                            acc[iy]  = _mm512_fmadd_ps(wmn, _mm512_load_ps(a[iy].my16), acc[iy]);
                        }
                    }
                }
                for (int iy = 0; iy < nrc_y; ++iy) {
                    if constexpr (kSplitMin) acc[iy] = _mm512_add_ps(acc[iy], accm[iy]);
                    const float sum = _mm512_reduce_add_ps(acc[iy]);
                    part[r * nrc_y + iy] = i0 == 0 ? sum : part[r * nrc_y + iy] + sum;
                }
            }
        }
        for (int r = 0; r < nx; ++r) {
            for (int iy = 0; iy < nrc_y; ++iy) info.store(ix0 + r, iy, part[r * nrc_y + iy]);
        }
    }
}

template <int nrc_y>
static void mul_mat_q4_K_q8_2_X4_zmm_dense(int n, const void * vx, size_t bx, const DataInfo & info, int nrc_x) {
    mul_mat_q45_K_q8_2_X4_zmm_dense<block_q4_K, nrc_y>(n, vx, bx, info, nrc_x);
}
template <int nrc_y>
static void mul_mat_q5_K_q8_2_X4_zmm_dense(int n, const void * vx, size_t bx, const DataInfo & info, int nrc_x) {
    mul_mat_q45_K_q8_2_X4_zmm_dense<block_q5_K, nrc_y>(n, vx, bx, info, nrc_x);
}
#endif // HAVE_FANCY_SIMD

struct DequantizerQ6K_AVX2 final : public BaseDequantizer<block_q6_K> {
    DequantizerQ6K_AVX2(const void * vx, size_t bx) : BaseDequantizer(vx, bx) {}
    inline void prepare(int i, int j) {
        auto lbits1 = _mm256_loadu_si256((const __m256i *)x[i].ql + 2*j+0);
        auto lbits2 = _mm256_loadu_si256((const __m256i *)x[i].ql + 2*j+1);
        auto hbits  = _mm256_loadu_si256((const __m256i *)x[i].qh + j);
        bits.values[0] = _mm256_or_si256(_mm256_and_si256(lbits1, bits.ml), _mm256_and_si256(_mm256_slli_epi16(hbits, 4), mh));
        bits.values[1] = _mm256_or_si256(_mm256_and_si256(lbits2, bits.ml), _mm256_and_si256(_mm256_slli_epi16(hbits, 2), mh));
        bits.values[2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lbits1, 4), bits.ml), _mm256_and_si256(hbits, mh));
        bits.values[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lbits2, 4), bits.ml), _mm256_and_si256(_mm256_srli_epi16(hbits, 2), mh));
    }
    inline void prepare_signed(int i, int j, __m256i * us) {
        prepare(i, j);
        for (int k = 0; k < 4; ++k) {
            bits.values[k] = _mm256_add_epi8(bits.values[k], _mm256_set1_epi8(-32));
            us[k] = _mm256_sign_epi8(bits.values[k], bits.values[k]);
        }
    }
    inline __m256i make_scales(int i) const {
        return _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)x[i].scales));
    }

    const __m256i mh = _mm256_set1_epi8(0x30);
    Q4Bits_AVX2 bits;
};

struct SimpleBits {
    __m256i values[4];
};

struct DequantizerQ3K_AVX2 final : public BaseDequantizer<block_q3_K> {
    DequantizerQ3K_AVX2(const void * vx, size_t bx) : BaseDequantizer(vx, bx) {}

    inline void prepare(int i, int j) {
        hbits = j == 0 ? _mm256_loadu_si256((const __m256i *)x[i].hmask) : _mm256_srli_epi16(hbits, 4);
        auto q2bits = _mm256_loadu_si256((const __m256i *)x[i].qs + j);
        bits.values[0] = _mm256_and_si256(q2bits, ml);
        bits.values[1] = _mm256_and_si256(_mm256_srli_epi16(q2bits, 2), ml);
        bits.values[2] = _mm256_and_si256(_mm256_srli_epi16(q2bits, 4), ml);
        bits.values[3] = _mm256_and_si256(_mm256_srli_epi16(q2bits, 6), ml);
        bits.values[0] = _mm256_or_si256(bits.values[0], _mm256_and_si256(_mm256_slli_epi16(hbits, 2), mh));
        bits.values[1] = _mm256_or_si256(bits.values[1], _mm256_and_si256(_mm256_slli_epi16(hbits, 1), mh));
        bits.values[2] = _mm256_or_si256(bits.values[2], _mm256_and_si256(hbits, mh));
        bits.values[3] = _mm256_or_si256(bits.values[3], _mm256_and_si256(_mm256_srli_epi16(hbits, 1), mh));
        //bits.values[0] = _mm256_sub_epi8(bits.values[0], _mm256_xor_si256(mh, _mm256_and_si256(_mm256_slli_epi16(hbits, 2), mh)));
        //bits.values[1] = _mm256_sub_epi8(bits.values[1], _mm256_xor_si256(mh, _mm256_and_si256(_mm256_slli_epi16(hbits, 1), mh)));
        //bits.values[2] = _mm256_sub_epi8(bits.values[2], _mm256_xor_si256(mh, _mm256_and_si256(hbits, mh)));
        //bits.values[3] = _mm256_sub_epi8(bits.values[3], _mm256_xor_si256(mh, _mm256_and_si256(_mm256_srli_epi16(hbits, 1), mh)));
    }
    inline void prepare_signed(int i, int j, __m256i * us) {
        prepare(i, j);
        for (int k = 0; k < 4; ++k) {
            bits.values[k] = _mm256_sub_epi8(bits.values[k], mh);
            us[k] = _mm256_sign_epi8(bits.values[k], bits.values[k]);
        }
        //for (int k = 0; k < 4; ++k) {
        //    us[k] = _mm256_sign_epi8(bits.values[k], bits.values[k]);
        //}
    }
    inline __m256i make_scales(int i) const {
        return _mm256_cvtepi8_epi16(sc3.make_scales((const uint16_t *)x[i].scales));
    }

    ScaleQ3 sc3;

    __m256i hbits;
    SimpleBits bits;
    const __m256i ml  = _mm256_set1_epi8(3);
    const __m256i mh  = _mm256_set1_epi8(4);
};

template <typename Dequantizer, int nrc_y>
static void mul_mat_qY_K_q8_2_X4_T(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    assert(n % QK_K == 0);
    const int nb = n / QK_K;

    Q8<nrc_y, block_q8_2_x4> q8(info);

    Dequantizer deq(vx, bx);

    __m256  accd[nrc_y];
    __m256  scales[2];
    float   d8[8*nrc_y];
    __m256i us[4];

    uint8_t k_shuff[32] = {0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15, 0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15};
    auto shuff = _mm256_loadu_si256((const __m256i *)k_shuff);

    for (int ix = 0; ix < nrc_x; ++ix) {

        for (int iy = 0; iy < nrc_y; ++iy) accd[iy] = _mm256_setzero_ps();

        deq.new_row(ix);

        for (int i = 0; i < nb; ++i) {

            deq.d = GGML_FP16_TO_FP32(deq.x[i].d);
            auto vd = _mm256_set1_ps(deq.d);
            auto sc16 = _mm256_shuffle_epi8(deq.make_scales(i), shuff);
            scales[0] = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(sc16))));
            scales[1] = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(sc16, 1))));
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto d4_1 = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(q8.y[iy][2*i+0].d)));
                auto d4_2 = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(q8.y[iy][2*i+1].d)));
                auto dy = _mm256_castsi256_ps(_mm256_slli_epi32(MM256_SET_M128I(d4_2, d4_1), 16));
                if constexpr (nrc_y == 1) {
                    auto dyh = _mm256_extractf128_ps(dy, 1);
                    scales[0] = _mm256_mul_ps(scales[0], _mm256_set_m128(_mm256_castps256_ps128(dy), _mm256_castps256_ps128(dy)));
                    scales[1] = _mm256_mul_ps(scales[1], _mm256_set_m128(dyh, dyh));
                } else {
                    _mm256_storeu_ps(d8 + 8*iy, dy);
                }
            }

            for (int j = 0; j < QK_K/128; ++j) {

                deq.prepare_signed(i, j, us);

                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto qs = q8.y[iy][2*i+j].qs;
#ifdef HAVE_FANCY_SIMD
                    // 0...31
                    auto sumi1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), us[0], _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)qs+0), deq.bits.values[0]));
                    // 32...63
                    auto sumi2 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), us[1], _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)qs+1), deq.bits.values[1]));
                    // 64...95
                    auto sumi3 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), us[2], _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)qs+2), deq.bits.values[2]));
                    // 96...128
                    auto sumi4 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), us[3], _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)qs+3), deq.bits.values[3]));
                    // 0...3, 32...35,  4....7, 36...39, 16...19, 48...51, 20...23, 52...56 +
                    // 8..11, 40...43, 12...15, 44...47, 24...27, 56...59, 28...31, 60...63
                    //  b0      b2       b0       b2       b1       b3       b1       b3
                    sumi1 = _mm256_add_epi32(_mm256_unpacklo_epi32(sumi1, sumi2), _mm256_unpackhi_epi32(sumi1, sumi2));
                    // same as above + 64, so
                    //  b4      b6,      b4       b6       b5       b7       b5       b7
                    sumi3 = _mm256_add_epi32(_mm256_unpacklo_epi32(sumi3, sumi4), _mm256_unpackhi_epi32(sumi3, sumi4));
                    //  b0 b2 b4 b6 b1 b3 b5 b7 +
                    //  b0 b2 b4 b6 b1 b3 b5 b7
                    sumi1 = _mm256_add_epi32(_mm256_unpacklo_epi64(sumi1, sumi3), _mm256_unpackhi_epi64(sumi1, sumi3));
#else
                    auto sumi1 = _mm256_maddubs_epi16(us[0], _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)qs+0), deq.bits.values[0]));
                    auto sumi2 = _mm256_maddubs_epi16(us[1], _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)qs+1), deq.bits.values[1]));
                    auto sumi3 = _mm256_maddubs_epi16(us[2], _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)qs+2), deq.bits.values[2]));
                    auto sumi4 = _mm256_maddubs_epi16(us[3], _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)qs+3), deq.bits.values[3]));
                    sumi1 = _mm256_add_epi16(_mm256_unpacklo_epi32(sumi1, sumi2), _mm256_unpackhi_epi32(sumi1, sumi2));
                    sumi3 = _mm256_add_epi16(_mm256_unpacklo_epi32(sumi3, sumi4), _mm256_unpackhi_epi32(sumi3, sumi4));
                    sumi1 = _mm256_add_epi16(_mm256_unpacklo_epi64(sumi1, sumi3), _mm256_unpackhi_epi64(sumi1, sumi3));
                    sumi1 = _mm256_madd_epi16(_mm256_set1_epi16(1), sumi1);
#endif
                    if constexpr (nrc_y > 1) {
                        auto dy4 = _mm_loadu_ps(d8 + 8*iy + 4*j);
                        auto d4d8 = _mm256_mul_ps(scales[j], _mm256_set_m128(dy4, dy4));
                        accd[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi1), accd[iy]);
                    } else {
                        accd[iy] = _mm256_fmadd_ps(scales[j], _mm256_cvtepi32_ps(sumi1), accd[iy]);
                    }
                }

            }

        }

        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, hsum_float_8(accd[iy]));
        }

    }
}

#ifdef HAVE_FANCY_SIMD
static inline bool iqk_q6_k_zmm_enabled() {
    static const bool on = []() {
        const char * s = std::getenv("GGML_IQK_Q6_K_ZMM");
        return (s == nullptr || s[0] == '\0') ? true : (std::atoi(s) != 0);
    }();
    return on;
}

static inline __m512i iqk_q6_k_hsum4x4_512(__m512i p0, __m512i p1, __m512i p2, __m512i p3) {
    const __m512i t0 = _mm512_add_epi32(_mm512_unpacklo_epi32(p0, p1), _mm512_unpackhi_epi32(p0, p1));
    const __m512i t1 = _mm512_add_epi32(_mm512_unpacklo_epi32(p2, p3), _mm512_unpackhi_epi32(p2, p3));
    return _mm512_add_epi32(_mm512_unpacklo_epi64(t0, t1), _mm512_unpackhi_epi64(t0, t1));
}

static inline void iqk_q6_k_unpack_u8_512(
        const block_q6_K & blk, const __m512i z_m0f, const __m512i z_m30,
        __m512i & v0, __m512i & v1, __m512i & v2, __m512i & v3) {
    const __m512i ql0    = _mm512_loadu_si512((const __m512i *) (blk.ql +  0));
    const __m256i qh0    = _mm256_loadu_si256((const __m256i *) (blk.qh +  0));
    const __m512i qh0_lo = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_slli_epi16(qh0, 4)), _mm256_slli_epi16(qh0, 2), 1);
    const __m512i qh0_hi = _mm512_inserti64x4(_mm512_castsi256_si512(qh0), _mm256_srli_epi16(qh0, 2), 1);
    v0 = _mm512_ternarylogic_epi32(_mm512_and_si512(ql0, z_m0f), qh0_lo, z_m30, 0xF8);
    v1 = _mm512_ternarylogic_epi32(_mm512_and_si512(_mm512_srli_epi16(ql0, 4), z_m0f), qh0_hi, z_m30, 0xF8);

    const __m512i ql1    = _mm512_loadu_si512((const __m512i *) (blk.ql + 64));
    const __m256i qh1    = _mm256_loadu_si256((const __m256i *) (blk.qh + 32));
    const __m512i qh1_lo = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_slli_epi16(qh1, 4)), _mm256_slli_epi16(qh1, 2), 1);
    const __m512i qh1_hi = _mm512_inserti64x4(_mm512_castsi256_si512(qh1), _mm256_srli_epi16(qh1, 2), 1);
    v2 = _mm512_ternarylogic_epi32(_mm512_and_si512(ql1, z_m0f), qh1_lo, z_m30, 0xF8);
    v3 = _mm512_ternarylogic_epi32(_mm512_and_si512(_mm512_srli_epi16(ql1, 4), z_m0f), qh1_hi, z_m30, 0xF8);
}

static inline __m512 iqk_q6_k_scales_perm_512(const block_q6_K & blk, const __m128i k_sc_shuf) {
    const __m128i sc_i8 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *) blk.scales), k_sc_shuf);
    return _mm512_mul_ps(_mm512_set1_ps(GGML_FP16_TO_FP32(blk.d)),
                         _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(sc_i8)));
}

// Zen5 AVX-512 VNNI multi-row Q6_K x Q8_2_X4 GEMV/GEMM (ny = 1..8):
// Unpacks unsigned q6 in [0..63] directly into 4 ZMMs, runs 4x vpdpbusd, removes exact 32*bsum16 bias.
// R_ROWS: 1-row for ny<=2 (avoids 384-stream DDR5-5600 thrash at 96T), 2-row for ny=3..6 (wins +9.9% on MTP n=5),
// 1-row for ny=7..8 (avoids ZMM spill). Wave 26C: GGML_IQK_Q6K_R1_MTP=1 (default OFF) forces R_ROWS=1 for ny=3..6
// so 1-row vs 2-row can be A/B'd on the [2560, 248320] lm_head without rebuilding.
template <int nrc_y, int R_ROWS>
static void mul_mat_q6_K_q8_2_X4_zmm_impl(int n, const void * vx, size_t bx, const DataInfo & info, int nrc_x) {
    static_assert(nrc_y >= 1 && nrc_y <= 8);
    static_assert(R_ROWS == 1 || R_ROWS == 2);
    assert(n % QK_K == 0);
    if (nrc_x <= 0) return;
    const int nb = n / QK_K;

    Q8<nrc_y, block_q8_2_x4> q8(info);

    struct alignas(64) Q6KActMeta {
        int32_t bsum32[16];
        float   dy16[16];
    };
    constexpr int kMaxStackEntries = 64 * 8;
    Q6KActMeta stack_meta[kMaxStackEntries];
    std::vector<Q6KActMeta> heap_meta;
    Q6KActMeta * meta = stack_meta;
    if ((size_t) nb * nrc_y > kMaxStackEntries) {
        heap_meta.resize((size_t) nb * nrc_y);
        meta = heap_meta.data();
    }

    const __m512i z_zero    = _mm512_setzero_si512();
    const __m512i z_32      = _mm512_set1_epi8(32);
    const __m512i k_dy_perm = _mm512_set_epi32(7, 5, 3, 1,  7, 5, 3, 1,  6, 4, 2, 0,  6, 4, 2, 0);
    for (int i = 0; i < nb; ++i) {
        for (int iy = 0; iy < nrc_y; ++iy) {
            const block_q8_2_x4 & y0 = q8.y[iy][2 * i + 0];
            const block_q8_2_x4 & y1 = q8.y[iy][2 * i + 1];
            const __m512i b0 = _mm512_dpbusd_epi32(z_zero, z_32, _mm512_loadu_si512((const __m512i *) (y0.qs +  0)));
            const __m512i b1 = _mm512_dpbusd_epi32(z_zero, z_32, _mm512_loadu_si512((const __m512i *) (y0.qs + 64)));
            const __m512i b2 = _mm512_dpbusd_epi32(z_zero, z_32, _mm512_loadu_si512((const __m512i *) (y1.qs +  0)));
            const __m512i b3 = _mm512_dpbusd_epi32(z_zero, z_32, _mm512_loadu_si512((const __m512i *) (y1.qs + 64)));
            Q6KActMeta & m = meta[(size_t) i * nrc_y + iy];
            _mm512_store_si512((__m512i *) m.bsum32, iqk_q6_k_hsum4x4_512(b0, b1, b2, b3));

            const __m128i d4_0 = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *) y0.d));
            const __m128i d4_1 = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *) y1.d));
            const __m256  dy8  = _mm256_castsi256_ps(_mm256_slli_epi32(MM256_SET_M128I(d4_1, d4_0), 16));
            _mm512_store_ps(m.dy16, _mm512_permutexvar_ps(k_dy_perm, _mm512_castps256_ps512(dy8)));
        }
    }

    const __m512i z_m0f     = _mm512_set1_epi8(0x0f);
    const __m512i z_m30     = _mm512_set1_epi8(0x30);
    const __m128i k_sc_shuf = _mm_setr_epi8(0, 4, 8, 12,  1, 5, 9, 13,  2, 6, 10, 14,  3, 7, 11, 15);
    constexpr int kPfDist   = 4;

    int ix = 0;
    for (; ix + (R_ROWS - 1) < nrc_x; ix += R_ROWS) {
        const block_q6_K * x[R_ROWS];
        __m512 acc[R_ROWS][nrc_y];
        for (int r = 0; r < R_ROWS; ++r) {
            x[r] = (const block_q6_K *) ((const char *) vx + (size_t) (ix + r) * bx);
            for (int iy = 0; iy < nrc_y; ++iy) acc[r][iy] = _mm512_setzero_ps();
        }
        for (int i = 0; i < nb; ++i) {
            for (int r = 0; r < R_ROWS; ++r) {
                const char * pf = nullptr;
                if (i + kPfDist < nb) {
                    pf = (const char *) (x[r] + i + kPfDist);
                } else if (ix + R_ROWS + r < nrc_x) {
                    pf = ((const char *) vx + (size_t) (ix + R_ROWS + r) * bx) + (size_t) (i + kPfDist - nb) * sizeof(block_q6_K);
                }
                if (pf) {
                    // block_q6_K is 210 B and rows are not 64B-aligned (bx = nb*210), so a block straddles 4-5
                    // cache lines: touch +0/+64/+128/+192 and the last byte (+209) to cover every line.
                    static_assert(sizeof(block_q6_K) == 210);
                    _mm_prefetch(pf +   0, _MM_HINT_T0);
                    _mm_prefetch(pf +  64, _MM_HINT_T0);
                    _mm_prefetch(pf + 128, _MM_HINT_T0);
                    _mm_prefetch(pf + 192, _MM_HINT_T0);
                    _mm_prefetch(pf + sizeof(block_q6_K) - 1, _MM_HINT_T0);
                }
            }
            if constexpr (nrc_y == 1) {
                const block_q8_2_x4 & y0 = q8.y[0][2 * i + 0];
                const block_q8_2_x4 & y1 = q8.y[0][2 * i + 1];
                const __m512i qy0 = _mm512_loadu_si512((const __m512i *) (y0.qs +  0));
                const __m512i qy1 = _mm512_loadu_si512((const __m512i *) (y0.qs + 64));
                const __m512i qy2 = _mm512_loadu_si512((const __m512i *) (y1.qs +  0));
                const __m512i qy3 = _mm512_loadu_si512((const __m512i *) (y1.qs + 64));
                const __m512i b32 = _mm512_load_si512((const __m512i *) meta[i].bsum32);
                const __m512  dy  = _mm512_load_ps(meta[i].dy16);
                for (int r = 0; r < R_ROWS; ++r) {
                    __m512i v0, v1, v2, v3;
                    iqk_q6_k_unpack_u8_512(x[r][i], z_m0f, z_m30, v0, v1, v2, v3);
                    const __m512i p0 = _mm512_dpbusd_epi32(z_zero, v0, qy0);
                    const __m512i p1 = _mm512_dpbusd_epi32(z_zero, v1, qy1);
                    const __m512i t0 = _mm512_add_epi32(_mm512_unpacklo_epi32(p0, p1), _mm512_unpackhi_epi32(p0, p1));
                    const __m512i p2 = _mm512_dpbusd_epi32(z_zero, v2, qy2);
                    const __m512i p3 = _mm512_dpbusd_epi32(z_zero, v3, qy3);
                    const __m512i t1 = _mm512_add_epi32(_mm512_unpacklo_epi32(p2, p3), _mm512_unpackhi_epi32(p2, p3));
                    const __m512i sumi = _mm512_sub_epi32(
                        _mm512_add_epi32(_mm512_unpacklo_epi64(t0, t1), _mm512_unpackhi_epi64(t0, t1)), b32);
                    const __m512 wsc = iqk_q6_k_scales_perm_512(x[r][i], k_sc_shuf);
                    acc[r][0] = _mm512_fmadd_ps(_mm512_mul_ps(wsc, dy), _mm512_cvtepi32_ps(sumi), acc[r][0]);
                }
            } else {
                for (int r = 0; r < R_ROWS; ++r) {
                    __m512i v0, v1, v2, v3;
                    iqk_q6_k_unpack_u8_512(x[r][i], z_m0f, z_m30, v0, v1, v2, v3);
                    const __m512 wsc = iqk_q6_k_scales_perm_512(x[r][i], k_sc_shuf);
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        const block_q8_2_x4 & y0 = q8.y[iy][2 * i + 0];
                        const block_q8_2_x4 & y1 = q8.y[iy][2 * i + 1];
                        const __m512i p0 = _mm512_dpbusd_epi32(z_zero, v0, _mm512_loadu_si512((const __m512i *) (y0.qs +  0)));
                        const __m512i p1 = _mm512_dpbusd_epi32(z_zero, v1, _mm512_loadu_si512((const __m512i *) (y0.qs + 64)));
                        const __m512i t0 = _mm512_add_epi32(_mm512_unpacklo_epi32(p0, p1), _mm512_unpackhi_epi32(p0, p1));
                        const __m512i p2 = _mm512_dpbusd_epi32(z_zero, v2, _mm512_loadu_si512((const __m512i *) (y1.qs +  0)));
                        const __m512i p3 = _mm512_dpbusd_epi32(z_zero, v3, _mm512_loadu_si512((const __m512i *) (y1.qs + 64)));
                        const __m512i t1 = _mm512_add_epi32(_mm512_unpacklo_epi32(p2, p3), _mm512_unpackhi_epi32(p2, p3));
                        const Q6KActMeta & m = meta[(size_t) i * nrc_y + iy];
                        const __m512i sumi = _mm512_sub_epi32(
                            _mm512_add_epi32(_mm512_unpacklo_epi64(t0, t1), _mm512_unpackhi_epi64(t0, t1)),
                            _mm512_load_si512((const __m512i *) m.bsum32));
                        acc[r][iy] = _mm512_fmadd_ps(_mm512_mul_ps(wsc, _mm512_load_ps(m.dy16)),
                                                     _mm512_cvtepi32_ps(sumi), acc[r][iy]);
                    }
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
        const block_q6_K * xr = (const block_q6_K *) ((const char *) vx + (size_t) ix * bx);
        __m512 acc[nrc_y];
        for (int iy = 0; iy < nrc_y; ++iy) acc[iy] = _mm512_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            __m512i v0, v1, v2, v3;
            iqk_q6_k_unpack_u8_512(xr[i], z_m0f, z_m30, v0, v1, v2, v3);
            const __m512 wsc = iqk_q6_k_scales_perm_512(xr[i], k_sc_shuf);
            for (int iy = 0; iy < nrc_y; ++iy) {
                const block_q8_2_x4 & y0 = q8.y[iy][2 * i + 0];
                const block_q8_2_x4 & y1 = q8.y[iy][2 * i + 1];
                const __m512i p0 = _mm512_dpbusd_epi32(z_zero, v0, _mm512_loadu_si512((const __m512i *) (y0.qs +  0)));
                const __m512i p1 = _mm512_dpbusd_epi32(z_zero, v1, _mm512_loadu_si512((const __m512i *) (y0.qs + 64)));
                const __m512i t0 = _mm512_add_epi32(_mm512_unpacklo_epi32(p0, p1), _mm512_unpackhi_epi32(p0, p1));
                const __m512i p2 = _mm512_dpbusd_epi32(z_zero, v2, _mm512_loadu_si512((const __m512i *) (y1.qs +  0)));
                const __m512i p3 = _mm512_dpbusd_epi32(z_zero, v3, _mm512_loadu_si512((const __m512i *) (y1.qs + 64)));
                const __m512i t1 = _mm512_add_epi32(_mm512_unpacklo_epi32(p2, p3), _mm512_unpackhi_epi32(p2, p3));
                const Q6KActMeta & m = meta[(size_t) i * nrc_y + iy];
                const __m512i sumi = _mm512_sub_epi32(
                    _mm512_add_epi32(_mm512_unpacklo_epi64(t0, t1), _mm512_unpackhi_epi64(t0, t1)),
                    _mm512_load_si512((const __m512i *) m.bsum32));
                acc[iy] = _mm512_fmadd_ps(_mm512_mul_ps(wsc, _mm512_load_ps(m.dy16)),
                                          _mm512_cvtepi32_ps(sumi), acc[iy]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, _mm512_reduce_add_ps(acc[iy]));
        }
    }
}

static inline bool iqk_q6k_r1_mtp_enabled() {
    static const bool enabled = [] {
        const char * e = std::getenv("GGML_IQK_Q6K_R1_MTP");
        return !e || std::atoi(e) != 0;
    }();
    return enabled;
}

template <int nrc_y>
static void mul_mat_q6_K_q8_2_X4_zmm(int n, const void * vx, size_t bx, const DataInfo & info, int nrc_x) {
    if constexpr (nrc_y >= 3 && nrc_y <= 6) {
        if (iqk_q6k_r1_mtp_enabled()) {
            mul_mat_q6_K_q8_2_X4_zmm_impl<nrc_y, 1>(n, vx, bx, info, nrc_x);
        } else {
            mul_mat_q6_K_q8_2_X4_zmm_impl<nrc_y, 2>(n, vx, bx, info, nrc_x);
        }
    } else {
        mul_mat_q6_K_q8_2_X4_zmm_impl<nrc_y, 1>(n, vx, bx, info, nrc_x);
    }
}
#endif

template <int nrc_y>
static void mul_mat_iq4_xs_r8_q8_k_avx2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%8 == 0);
    Q8<nrc_y, block_q8_K> q8(info);
    auto m4 = _mm256_set1_epi8(0xf);
    auto m30 = _mm256_set1_epi8(0x30);
    auto m32 = _mm256_set1_epi8(32);
#ifndef HAVE_FANCY_SIMD
    auto s_shuffle = _mm256_set_epi64x(0x0f0e0f0e0d0c0d0c, 0x0b0a0b0a09080908, 0x0706070605040504, 0x0302030201000100);
    auto values128 = _mm_loadu_si128((const __m128i *)iq4k_values);
    auto values = MM256_SET_M128I(values128, values128);
#else
    auto values = load_iq4nl_values_256();
#endif
    int nbl = n / QK_K;
    __m256  acc[nrc_y] = {};
    __m256i qx[4];
    for (int ix = 0; ix < nrc_x; ix += 8) {
        const block_iq4_xs_r8 * iq4 = (const block_iq4_xs_r8 *)((const char *)vx + (ix+0)*bx);
        for (int ibl = 0; ibl < nbl; ++ibl) { // Block of 256
            auto d4 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq4[ibl].d));
            auto slbits = _mm256_loadu_si256((const __m256i *)iq4[ibl].scales_l);
            auto sl1 = _mm256_and_si256(slbits, m4);
            auto sl2 = _mm256_and_si256(_mm256_srli_epi16(slbits, 4), m4);
            auto shbits = _mm_loadu_si128((const __m128i*)iq4[ibl].scales_h);
            auto sh = MM256_SET_M128I(_mm_srli_epi16(shbits, 2), shbits);
            const __m256i hv0 = _mm256_sub_epi8(_mm256_or_si256(sl1, _mm256_and_si256(_mm256_slli_epi16(sh, 4), m30)), m32);
            const __m256i hv1 = _mm256_sub_epi8(_mm256_or_si256(sl2, _mm256_and_si256(sh, m30)), m32);
            const __m128i hv0l = _mm256_castsi256_si128(hv0), hv0h = _mm256_extracti128_si256(hv0, 1);
            const __m128i hv1l = _mm256_castsi256_si128(hv1), hv1h = _mm256_extracti128_si256(hv1, 1);
            const __m128i h64[8] = {
                _mm_unpacklo_epi64(hv0l, hv0l), _mm_unpackhi_epi64(hv0l, hv0l),
                _mm_unpacklo_epi64(hv0h, hv0h), _mm_unpackhi_epi64(hv0h, hv0h),
                _mm_unpacklo_epi64(hv1l, hv1l), _mm_unpackhi_epi64(hv1l, hv1l),
                _mm_unpacklo_epi64(hv1h, hv1h), _mm_unpackhi_epi64(hv1h, hv1h),
            };
            __m256i isum[nrc_y] = {};
            for (int ib = 0; ib < QK_K/32; ++ib) {
#ifdef HAVE_FANCY_SIMD
                auto iscales = _mm256_cvtepi8_epi32(h64[ib]);
                auto scales  = _mm256_mul_ps(d4, _mm256_cvtepi32_ps(iscales));
                auto scales_m = _mm256_mul_ps(scales, _mm256_set1_ps(-128.f));
                for (int iy = 0; iy < nrc_y; ++iy) {
                    float m8 = ((const float *)q8.y[iy][ibl].bsums)[ib];
                    acc[iy] = _mm256_fmadd_ps(scales_m, _mm256_set1_ps(m8), acc[iy]);
                }
#else
                auto iscales = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(h64[ib]), s_shuffle);
#endif
                auto bits1 = _mm256_loadu_si256((const __m256i *)iq4[ibl].qs+4*ib+0);
                auto bits2 = _mm256_loadu_si256((const __m256i *)iq4[ibl].qs+4*ib+1);
                qx[0] = _mm256_shuffle_epi8(values, _mm256_and_si256(m4, bits1));
                qx[1] = _mm256_shuffle_epi8(values, _mm256_and_si256(m4, _mm256_srli_epi16(bits1, 4)));
                qx[2] = _mm256_shuffle_epi8(values, _mm256_and_si256(m4, bits2));
                qx[3] = _mm256_shuffle_epi8(values, _mm256_and_si256(m4, _mm256_srli_epi16(bits2, 4)));
#ifndef HAVE_FANCY_SIMD
                auto s1 = _mm256_sign_epi8(qx[0], qx[0]);
                auto s2 = _mm256_sign_epi8(qx[1], qx[1]);
                auto s3 = _mm256_sign_epi8(qx[2], qx[2]);
                auto s4 = _mm256_sign_epi8(qx[3], qx[3]);
#endif
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto y128 = _mm_loadu_si128((const __m128i*)q8.y[iy][ibl].qs+2*ib+0);
                    auto y = MM256_SET_M128I(y128, y128);
#ifdef HAVE_FANCY_SIMD
                    auto sumi = _mm256_setzero_si256();
                    sumi = _mm256_dpbusd_epi32(sumi, qx[0], _mm256_shuffle_epi32(y, 0x00));
                    sumi = _mm256_dpbusd_epi32(sumi, qx[1], _mm256_shuffle_epi32(y, 0x55));
                    sumi = _mm256_dpbusd_epi32(sumi, qx[2], _mm256_shuffle_epi32(y, 0xaa));
                    sumi = _mm256_dpbusd_epi32(sumi, qx[3], _mm256_shuffle_epi32(y, 0xff));
                    isum[iy] = _mm256_add_epi32(isum[iy], _mm256_mullo_epi32(iscales, sumi));
#else
                    auto sumi1 = _mm256_maddubs_epi16(s1, _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0x00), qx[0]));
                    auto sumi2 = _mm256_maddubs_epi16(s2, _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0x55), qx[1]));
                    auto sumi3 = _mm256_maddubs_epi16(s3, _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0xaa), qx[2]));
                    auto sumi4 = _mm256_maddubs_epi16(s4, _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0xff), qx[3]));
                    auto sumi  = _mm256_add_epi32(_mm256_add_epi32(_mm256_madd_epi16(iscales, sumi1), _mm256_madd_epi16(iscales, sumi2)),
                                                  _mm256_add_epi32(_mm256_madd_epi16(iscales, sumi3), _mm256_madd_epi16(iscales, sumi4)));
                    isum[iy] = _mm256_add_epi32(isum[iy], sumi);
#endif
                }
                bits1 = _mm256_loadu_si256((const __m256i *)iq4[ibl].qs+4*ib+2);
                bits2 = _mm256_loadu_si256((const __m256i *)iq4[ibl].qs+4*ib+3);
                qx[0] = _mm256_shuffle_epi8(values, _mm256_and_si256(m4, bits1));
                qx[1] = _mm256_shuffle_epi8(values, _mm256_and_si256(m4, _mm256_srli_epi16(bits1, 4)));
                qx[2] = _mm256_shuffle_epi8(values, _mm256_and_si256(m4, bits2));
                qx[3] = _mm256_shuffle_epi8(values, _mm256_and_si256(m4, _mm256_srli_epi16(bits2, 4)));
#ifndef HAVE_FANCY_SIMD
                s1 = _mm256_sign_epi8(qx[0], qx[0]);
                s2 = _mm256_sign_epi8(qx[1], qx[1]);
                s3 = _mm256_sign_epi8(qx[2], qx[2]);
                s4 = _mm256_sign_epi8(qx[3], qx[3]);
#endif
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto y128 = _mm_loadu_si128((const __m128i*)q8.y[iy][ibl].qs+2*ib+1);
                    auto y = MM256_SET_M128I(y128, y128);
#ifdef HAVE_FANCY_SIMD
                    auto sumi = _mm256_setzero_si256();
                    sumi = _mm256_dpbusd_epi32(sumi, qx[0], _mm256_shuffle_epi32(y, 0x00));
                    sumi = _mm256_dpbusd_epi32(sumi, qx[1], _mm256_shuffle_epi32(y, 0x55));
                    sumi = _mm256_dpbusd_epi32(sumi, qx[2], _mm256_shuffle_epi32(y, 0xaa));
                    sumi = _mm256_dpbusd_epi32(sumi, qx[3], _mm256_shuffle_epi32(y, 0xff));
                    isum[iy] = _mm256_add_epi32(isum[iy], _mm256_mullo_epi32(iscales, sumi));
#else
                    auto sumi1 = _mm256_maddubs_epi16(s1, _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0x00), qx[0]));
                    auto sumi2 = _mm256_maddubs_epi16(s2, _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0x55), qx[1]));
                    auto sumi3 = _mm256_maddubs_epi16(s3, _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0xaa), qx[2]));
                    auto sumi4 = _mm256_maddubs_epi16(s4, _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0xff), qx[3]));
                    auto sumi  = _mm256_add_epi32(_mm256_add_epi32(_mm256_madd_epi16(iscales, sumi1), _mm256_madd_epi16(iscales, sumi2)),
                                                  _mm256_add_epi32(_mm256_madd_epi16(iscales, sumi3), _mm256_madd_epi16(iscales, sumi4)));
                    isum[iy] = _mm256_add_epi32(isum[iy], sumi);
#endif
                }
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                acc[iy] = _mm256_fmadd_ps(_mm256_mul_ps(d4, _mm256_set1_ps(q8.scale(iy, ibl))), _mm256_cvtepi32_ps(isum[iy]), acc[iy]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, acc[iy]);
            acc[iy] = _mm256_setzero_ps();
        }
    }
}

#if defined(HAVE_FANCY_SIMD) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX512VNNI__)
// OPT-263: GGML_IQK_IQ4XS_R8_ZMM=1 (default OFF). The previous HAVE_FANCY_SIMD body here was
// dead (early return into AVX2) and wrong for R8: it used the IQ4_XS_R4 layout (second 4-row block at
// ix+4, qs+2*ib, 16-byte scales_l per half). This kernel keeps the exact R8 layout and the AVX2
// fancy-path float ops/order (bit-identical result); only the exact int32 dot products are widened:
// bits1=[chunk 4ib+0 | 4ib+2], bits2=[4ib+1 | 4ib+3] pair with y lanes [q0..15 x2 | q16..31 x2],
// halving pshufd/vpdpbusd/vpmulld count per (ib, iy). Halves are folded once per 256-block.
static bool iqk_iq4xs_r8_zmm_enabled() {
    static std::atomic<int> cached{-1};
    return iqk_env_enabled(cached, "GGML_IQK_IQ4XS_R8_ZMM");
}

template <int nrc_y>
static void mul_mat_iq4_xs_r8_q8_k_zmm(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%8 == 0);
    Q8<nrc_y, block_q8_K> q8(info);
    const __m256i m4_256 = _mm256_set1_epi8(0xf);
    const __m256i m30 = _mm256_set1_epi8(0x30);
    const __m256i m32 = _mm256_set1_epi8(32);
    const __m512i m4 = _mm512_set1_epi8(0xf);
    const __m512i values = load_iq4nl_values_512();
    const int nbl = n / QK_K;
    __m256 acc[nrc_y] = {};
    for (int ix = 0; ix < nrc_x; ix += 8) {
        const block_iq4_xs_r8 * iq4 = (const block_iq4_xs_r8 *)((const char *)vx + (ix+0)*bx);
        for (int ibl = 0; ibl < nbl; ++ibl) {
            auto d4 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq4[ibl].d));
            auto slbits = _mm256_loadu_si256((const __m256i *)iq4[ibl].scales_l);
            auto sl1 = _mm256_and_si256(slbits, m4_256);
            auto sl2 = _mm256_and_si256(_mm256_srli_epi16(slbits, 4), m4_256);
            auto shbits = _mm_loadu_si128((const __m128i*)iq4[ibl].scales_h);
            auto sh = MM256_SET_M128I(_mm_srli_epi16(shbits, 2), shbits);
            const __m256i hv0 = _mm256_sub_epi8(_mm256_or_si256(sl1, _mm256_and_si256(_mm256_slli_epi16(sh, 4), m30)), m32);
            const __m256i hv1 = _mm256_sub_epi8(_mm256_or_si256(sl2, _mm256_and_si256(sh, m30)), m32);
            const __m128i hv0l = _mm256_castsi256_si128(hv0), hv0h = _mm256_extracti128_si256(hv0, 1);
            const __m128i hv1l = _mm256_castsi256_si128(hv1), hv1h = _mm256_extracti128_si256(hv1, 1);
            const __m128i h64[8] = {
                _mm_unpacklo_epi64(hv0l, hv0l), _mm_unpackhi_epi64(hv0l, hv0l),
                _mm_unpacklo_epi64(hv0h, hv0h), _mm_unpackhi_epi64(hv0h, hv0h),
                _mm_unpacklo_epi64(hv1l, hv1l), _mm_unpackhi_epi64(hv1l, hv1l),
                _mm_unpacklo_epi64(hv1h, hv1h), _mm_unpackhi_epi64(hv1h, hv1h),
            };
            __m512i isum[nrc_y] = {};
            for (int ib = 0; ib < QK_K/32; ++ib) {
                auto iscales  = _mm256_cvtepi8_epi32(h64[ib]);
                auto scales   = _mm256_mul_ps(d4, _mm256_cvtepi32_ps(iscales));
                auto scales_m = _mm256_mul_ps(scales, _mm256_set1_ps(-128.f));
                for (int iy = 0; iy < nrc_y; ++iy) {
                    float m8 = ((const float *)q8.y[iy][ibl].bsums)[ib];
                    acc[iy] = _mm256_fmadd_ps(scales_m, _mm256_set1_ps(m8), acc[iy]);
                }
                // h64[ib] holds the 8 row scales twice -> 16 x int32 [s0..s7, s0..s7]
                auto iscales512 = _mm512_cvtepi8_epi32(h64[ib]);
                const __m256i * qs = (const __m256i *)iq4[ibl].qs + 4*ib;
                if (ibl + 8 < nbl) {
                    const char * pf = (const char *)(iq4 + ibl + 8) + 160*ib;
                    _mm_prefetch(pf, _MM_HINT_T0); _mm_prefetch(pf + 64, _MM_HINT_T0);
                }
                auto bits1 = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_loadu_si256(qs+0)), _mm256_loadu_si256(qs+2), 1);
                auto bits2 = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_loadu_si256(qs+1)), _mm256_loadu_si256(qs+3), 1);
                auto qx0 = _mm512_shuffle_epi8(values, _mm512_and_si512(bits1, m4));
                auto qx1 = _mm512_shuffle_epi8(values, _mm512_and_si512(_mm512_srli_epi16(bits1, 4), m4));
                auto qx2 = _mm512_shuffle_epi8(values, _mm512_and_si512(bits2, m4));
                auto qx3 = _mm512_shuffle_epi8(values, _mm512_and_si512(_mm512_srli_epi16(bits2, 4), m4));
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto y = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)q8.y[iy][ibl].qs + ib));
                    y = _mm512_shuffle_i32x4(y, y, 0x50); // [q0..15, q0..15, q16..31, q16..31]
                    auto sumi = _mm512_dpbusd_epi32(_mm512_setzero_si512(), qx0, _mm512_shuffle_epi32(y, _MM_PERM_AAAA));
                    sumi = _mm512_dpbusd_epi32(sumi, qx1, _mm512_shuffle_epi32(y, _MM_PERM_BBBB));
                    sumi = _mm512_dpbusd_epi32(sumi, qx2, _mm512_shuffle_epi32(y, _MM_PERM_CCCC));
                    sumi = _mm512_dpbusd_epi32(sumi, qx3, _mm512_shuffle_epi32(y, _MM_PERM_DDDD));
                    isum[iy] = _mm512_add_epi32(isum[iy], _mm512_mullo_epi32(iscales512, sumi));
                }
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto s = _mm256_add_epi32(_mm512_castsi512_si256(isum[iy]), _mm512_extracti32x8_epi32(isum[iy], 1));
                acc[iy] = _mm256_fmadd_ps(_mm256_mul_ps(d4, _mm256_set1_ps(q8.scale(iy, ibl))), _mm256_cvtepi32_ps(s), acc[iy]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, acc[iy]);
            acc[iy] = _mm256_setzero_ps();
        }
    }
}
#endif

template <int nrc_y>
static void mul_mat_q2_k_r4_q8_k(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%4 == 0);
    Q8<nrc_y, block_q8_K> q8(info);
    auto mxf = _mm256_set1_epi8(0xf);
    auto m03 = _mm256_set1_epi8(0x03);
    static const uint8_t k_shuff[32] = {0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15, 0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15};
    auto shuff = _mm256_loadu_si256((const __m256i *)k_shuff);
#ifdef HAVE_FANCY_SIMD
    __m256i isum[nrc_y] = {};
#else
    auto m1 = _mm256_set1_epi16(1);
#endif
    int nbl = n / QK_K;
    __m256  acc[nrc_y] = {};
    __m256i qx[4];
    int8_t scales[64];
    for (int ix = 0; ix < nrc_x; ix += 4) {
        const block_q2_k_r4 * iq2 = (const block_q2_k_r4 *)((const char *)vx + (ix+0)*bx);
        for (int ibl = 0; ibl < nbl; ++ibl) { // Block of 256
            auto dm = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq2[ibl].d));
            auto d4 = _mm256_set_m128(_mm256_castps256_ps128(dm), _mm256_castps256_ps128(dm));
            auto m4 = _mm256_set_m128(_mm256_extractf128_ps(dm, 1), _mm256_extractf128_ps(dm, 1));
            m4 = _mm256_mul_ps(m4, _mm256_set1_ps(-1.f));
            auto all_scales1 = _mm256_loadu_si256((const __m256i *)iq2[ibl].scales+0);
            auto all_scales2 = _mm256_loadu_si256((const __m256i *)iq2[ibl].scales+1);
            auto scales1 = _mm256_and_si256(_mm256_srli_epi16(all_scales1, 4), mxf);
            auto scales2 = _mm256_and_si256(_mm256_srli_epi16(all_scales2, 4), mxf);
            {
                auto t1 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(scales1, 0)), shuff); // blocks  0,  1,  2,  3 for each row
                auto t2 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(scales1, 1)), shuff); // blocks  4,  5,  6,  7 for each row
                auto t3 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(scales2, 0)), shuff); // blocks  8,  9, 10, 11 for each row
                auto t4 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(scales2, 1)), shuff); // blocks 12, 13, 14, 15 for each row
                auto s1 = MM256_SET_M128I(_mm256_extracti128_si256(t3, 0), _mm256_extracti128_si256(t1, 0)); // blocks 0, 1,  8, 9
                auto s2 = MM256_SET_M128I(_mm256_extracti128_si256(t3, 1), _mm256_extracti128_si256(t1, 1)); // blocks 2, 3, 10, 11
                auto s3 = MM256_SET_M128I(_mm256_extracti128_si256(t4, 0), _mm256_extracti128_si256(t2, 0)); // blocks 4, 5, 12, 13
                auto s4 = MM256_SET_M128I(_mm256_extracti128_si256(t4, 1), _mm256_extracti128_si256(t2, 1)); // blocks 6, 7, 14, 15
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto bsums = q8.load_bsums(iy, ibl);
                    auto sumi = _mm256_setzero_si256();
#ifdef HAVE_FANCY_SIMD
                    sumi = _mm256_dpwssd_epi32(sumi, s1, _mm256_shuffle_epi32(bsums, 0x00));
                    sumi = _mm256_dpwssd_epi32(sumi, s2, _mm256_shuffle_epi32(bsums, 0x55));
                    sumi = _mm256_dpwssd_epi32(sumi, s3, _mm256_shuffle_epi32(bsums, 0xaa));
                    sumi = _mm256_dpwssd_epi32(sumi, s4, _mm256_shuffle_epi32(bsums, 0xff));
                    auto d8 = _mm256_set1_ps(q8.scale(iy, ibl));
                    acc[iy] = _mm256_fmadd_ps(_mm256_mul_ps(m4, d8), _mm256_cvtepi32_ps(sumi), acc[iy]);
#else
                    sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(s1, _mm256_shuffle_epi32(bsums, 0x00)));
                    sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(s2, _mm256_shuffle_epi32(bsums, 0x55)));
                    sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(s3, _mm256_shuffle_epi32(bsums, 0xaa)));
                    sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(s4, _mm256_shuffle_epi32(bsums, 0xff)));
                    auto d8 = _mm256_set1_ps(q8.scale(iy, ibl));
                    acc[iy] = _mm256_fmadd_ps(_mm256_mul_ps(m4, d8), _mm256_cvtepi32_ps(sumi), acc[iy]);
                    if constexpr (nrc_y == 1) {
                        d4 = _mm256_mul_ps(d4, d8);
                    }
#endif
                }
            }
            all_scales1 = _mm256_and_si256(all_scales1, mxf);
            all_scales2 = _mm256_and_si256(all_scales2, mxf);
            _mm256_storeu_si256((__m256i *)scales+0, all_scales1);
            _mm256_storeu_si256((__m256i *)scales+1, all_scales2);
            for (int ib = 0; ib < QK_K/32; ++ib) {
                auto iscales = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(scales + 8*ib)));
#ifndef HAVE_FANCY_SIMD
                auto scales  = _mm256_mul_ps(d4, _mm256_cvtepi32_ps(iscales));
#endif
                auto lb = _mm256_loadu_si256((const __m256i *)iq2[ibl].qs+ib);
                qx[0] = _mm256_and_si256(lb, m03);
                qx[1] = _mm256_and_si256(_mm256_srli_epi16(lb, 2), m03);
                qx[2] = _mm256_and_si256(_mm256_srli_epi16(lb, 4), m03);
                qx[3] = _mm256_and_si256(_mm256_srli_epi16(lb, 6), m03);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto y = _mm256_loadu_si256((const __m256i*)q8.y[iy][ibl].qs+ib);
#ifdef HAVE_FANCY_SIMD
                    auto sumi = _mm256_setzero_si256();
                    sumi = _mm256_dpbusd_epi32(sumi, qx[0], _mm256_shuffle_epi32(y, 0x00));
                    sumi = _mm256_dpbusd_epi32(sumi, qx[1], _mm256_shuffle_epi32(y, 0x55));
                    sumi = _mm256_dpbusd_epi32(sumi, qx[2], _mm256_shuffle_epi32(y, 0xaa));
                    sumi = _mm256_dpbusd_epi32(sumi, qx[3], _mm256_shuffle_epi32(y, 0xff));
                    isum[iy] = _mm256_add_epi32(isum[iy], _mm256_mullo_epi32(iscales, sumi));
#else
                    auto sumi1 = _mm256_add_epi16(_mm256_maddubs_epi16(qx[0], _mm256_shuffle_epi32(y, 0x00)),
                                                  _mm256_maddubs_epi16(qx[1], _mm256_shuffle_epi32(y, 0x55)));
                    auto sumi2 = _mm256_add_epi16(_mm256_maddubs_epi16(qx[2], _mm256_shuffle_epi32(y, 0xaa)),
                                                  _mm256_maddubs_epi16(qx[3], _mm256_shuffle_epi32(y, 0xff)));
                    // Quants are in 0...3, so we can add add up all of them as int16_t without overflowing
                    auto sumi = _mm256_madd_epi16(m1, _mm256_add_epi16(sumi1, sumi2));
                    if constexpr (nrc_y == 1) {
                        acc[iy] = _mm256_fmadd_ps(scales, _mm256_cvtepi32_ps(sumi), acc[iy]);
                    } else {
                        acc[iy] = _mm256_fmadd_ps(_mm256_mul_ps(scales, _mm256_set1_ps(q8.scale(iy, ibl))), _mm256_cvtepi32_ps(sumi), acc[iy]);
                    }
#endif
                }
            }
#ifdef HAVE_FANCY_SIMD
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto d4y = _mm256_mul_ps(d4, _mm256_set1_ps(q8.scale(iy, ibl)));
                acc[iy] = _mm256_fmadd_ps(d4y, _mm256_cvtepi32_ps(isum[iy]), acc[iy]);
                isum[iy] = _mm256_setzero_si256();
            }
#endif
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            auto sum = _mm_add_ps(_mm256_castps256_ps128(acc[iy]), _mm256_extractf128_ps(acc[iy], 1));
            acc[iy] = _mm256_setzero_ps();
            info.store(ix+0, iy, sum);
        }
    }
}

template <int nrc_y>
static void mul_mat_q3_k_r4_q8_k(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%4 == 0);
    Q8<nrc_y, block_q8_K> q8(info);
    auto m4 = _mm256_set1_epi8(0xf);
    auto m30 = _mm256_set1_epi8(0x30);
    auto m32 = _mm256_set1_epi8(32);
    auto m03 = _mm256_set1_epi8(0x03);
    auto m04 = _mm256_set1_epi8(0x04);
    static const uint8_t k_shuff[32] = {0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15, 0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15};
    auto shuff = _mm256_loadu_si256((const __m256i *)k_shuff);
#ifdef HAVE_FANCY_SIMD
    __m256i isum[nrc_y];
#elif !defined(HAVE_VNNI256)
    auto m1 = _mm256_set1_epi16(1);
#endif
    int nbl = n / QK_K;
    __m256  acc[nrc_y] = {};
    __m256i qx[4];
    int8_t scales[64];
    for (int ix = 0; ix < nrc_x; ix += 4) {
        const block_q3_k_r4 * iq3 = (const block_q3_k_r4 *)((const char *)vx + (ix+0)*bx);
        for (int ibl = 0; ibl < nbl; ++ibl) { // Block of 256
            auto dl = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)iq3[ibl].d));
            auto d4 = _mm256_set_m128(dl, dl);
#ifndef HAVE_FANCY_SIMD
            if constexpr (nrc_y == 1) {
                d4 = _mm256_mul_ps(d4, _mm256_set1_ps(q8.scale(0, ibl)));
            }
#endif
            auto slb = _mm256_loadu_si256((const __m256i *)iq3[ibl].scales_l);
            auto shbits = _mm_loadu_si128((const __m128i *)iq3[ibl].scales_h);
            auto shb = MM256_SET_M128I(_mm_srli_epi16(shbits, 2), shbits);
            auto scales1 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(slb, m4), _mm256_and_si256(_mm256_slli_epi16(shb, 4), m30)), m32);
            auto scales2 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(slb, 4), m4), _mm256_and_si256(shb, m30)), m32);
            _mm256_storeu_si256((__m256i *)scales+0, scales1);
            _mm256_storeu_si256((__m256i *)scales+1, scales2);
            {
#ifndef HAVE_FANCY_SIMD
                auto min = _mm256_mul_ps(d4, _mm256_set1_ps(-4.f));
#endif
                auto t1 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(scales1, 0)), shuff); // blocks  0,  1,  2,  3 for each row
                auto t2 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(scales1, 1)), shuff); // blocks  4,  5,  6,  7 for each row
                auto t3 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(scales2, 0)), shuff); // blocks  8,  9, 10, 11 for each row
                auto t4 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(scales2, 1)), shuff); // blocks 12, 13, 14, 15 for each row
                auto s1 = MM256_SET_M128I(_mm256_extracti128_si256(t3, 0), _mm256_extracti128_si256(t1, 0)); // blocks 0, 1,  8, 9
                auto s2 = MM256_SET_M128I(_mm256_extracti128_si256(t3, 1), _mm256_extracti128_si256(t1, 1)); // blocks 2, 3, 10, 11
                auto s3 = MM256_SET_M128I(_mm256_extracti128_si256(t4, 0), _mm256_extracti128_si256(t2, 0)); // blocks 4, 5, 12, 13
                auto s4 = MM256_SET_M128I(_mm256_extracti128_si256(t4, 1), _mm256_extracti128_si256(t2, 1)); // blocks 6, 7, 14, 15
#ifdef HAVE_FANCY_SIMD
                s1 = _mm256_mullo_epi16(s1, _mm256_set1_epi16(-4));
                s2 = _mm256_mullo_epi16(s2, _mm256_set1_epi16(-4));
                s3 = _mm256_mullo_epi16(s3, _mm256_set1_epi16(-4));
                s4 = _mm256_mullo_epi16(s4, _mm256_set1_epi16(-4));
#endif
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto bsums = q8.load_bsums(iy, ibl);
                    auto sumi = _mm256_setzero_si256();
#ifdef HAVE_FANCY_SIMD
                    sumi = _mm256_dpwssd_epi32(sumi, s1, _mm256_shuffle_epi32(bsums, 0x00));
                    sumi = _mm256_dpwssd_epi32(sumi, s2, _mm256_shuffle_epi32(bsums, 0x55));
                    sumi = _mm256_dpwssd_epi32(sumi, s3, _mm256_shuffle_epi32(bsums, 0xaa));
                    sumi = _mm256_dpwssd_epi32(sumi, s4, _mm256_shuffle_epi32(bsums, 0xff));
                    isum[iy] = sumi;
#elif defined(HAVE_VNNI256)
                    sumi = _mm256_dpwssd_epi32(sumi, s1, _mm256_shuffle_epi32(bsums, 0x00));
                    sumi = _mm256_dpwssd_epi32(sumi, s2, _mm256_shuffle_epi32(bsums, 0x55));
                    sumi = _mm256_dpwssd_epi32(sumi, s3, _mm256_shuffle_epi32(bsums, 0xaa));
                    sumi = _mm256_dpwssd_epi32(sumi, s4, _mm256_shuffle_epi32(bsums, 0xff));
                    if constexpr (nrc_y == 1) {
                        acc[iy] = _mm256_fmadd_ps(min, _mm256_cvtepi32_ps(sumi), acc[iy]);
                    } else {
                        acc[iy] = _mm256_fmadd_ps(_mm256_mul_ps(min, _mm256_set1_ps(q8.scale(iy, ibl))), _mm256_cvtepi32_ps(sumi), acc[iy]);
                    }
#else
                    sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(s1, _mm256_shuffle_epi32(bsums, 0x00)));
                    sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(s2, _mm256_shuffle_epi32(bsums, 0x55)));
                    sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(s3, _mm256_shuffle_epi32(bsums, 0xaa)));
                    sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(s4, _mm256_shuffle_epi32(bsums, 0xff)));
                    if constexpr (nrc_y == 1) {
                        acc[iy] = _mm256_fmadd_ps(min, _mm256_cvtepi32_ps(sumi), acc[iy]);
                    } else {
                        acc[iy] = _mm256_fmadd_ps(_mm256_mul_ps(min, _mm256_set1_ps(q8.scale(iy, ibl))), _mm256_cvtepi32_ps(sumi), acc[iy]);
                    }
#endif
                }
            }
            for (int ib = 0; ib < QK_K/32; ++ib) {
                auto iscales = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(scales + 8*ib)));
#ifndef HAVE_FANCY_SIMD
                auto scales  = _mm256_mul_ps(d4, _mm256_cvtepi32_ps(iscales));
#endif
                auto lb = _mm256_loadu_si256((const __m256i *)iq3[ibl].qs+ib);
                auto hbits = _mm_loadu_si128((const __m128i *)iq3[ibl].qh+ib);
                auto hb = MM256_SET_M128I(hbits, _mm_slli_epi16(hbits, 4));
                qx[0] = _mm256_or_si256(_mm256_and_si256(lb, m03),                       _mm256_and_si256(m04, _mm256_srli_epi16(hb, 2)));
                qx[1] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lb, 2), m03), _mm256_and_si256(m04, _mm256_srli_epi16(hb, 3)));
                qx[2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lb, 4), m03), _mm256_and_si256(m04, _mm256_srli_epi16(hb, 4)));
                qx[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lb, 6), m03), _mm256_and_si256(m04, _mm256_srli_epi16(hb, 5)));
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto y = _mm256_loadu_si256((const __m256i*)q8.y[iy][ibl].qs+ib);
#ifdef HAVE_FANCY_SIMD
                    auto sumi = _mm256_setzero_si256();
                    sumi = _mm256_dpbusd_epi32(sumi, qx[0], _mm256_shuffle_epi32(y, 0x00));
                    sumi = _mm256_dpbusd_epi32(sumi, qx[1], _mm256_shuffle_epi32(y, 0x55));
                    sumi = _mm256_dpbusd_epi32(sumi, qx[2], _mm256_shuffle_epi32(y, 0xaa));
                    sumi = _mm256_dpbusd_epi32(sumi, qx[3], _mm256_shuffle_epi32(y, 0xff));
                    isum[iy] = _mm256_add_epi32(isum[iy], _mm256_mullo_epi32(iscales, sumi));
#elif defined(HAVE_VNNI256)
                    auto sumi = _mm256_setzero_si256();
                    sumi = _mm256_dpbusd_epi32(sumi, qx[0], _mm256_shuffle_epi32(y, 0x00));
                    sumi = _mm256_dpbusd_epi32(sumi, qx[1], _mm256_shuffle_epi32(y, 0x55));
                    sumi = _mm256_dpbusd_epi32(sumi, qx[2], _mm256_shuffle_epi32(y, 0xaa));
                    sumi = _mm256_dpbusd_epi32(sumi, qx[3], _mm256_shuffle_epi32(y, 0xff));
                    if constexpr (nrc_y == 1) {
                        acc[iy] = _mm256_fmadd_ps(scales, _mm256_cvtepi32_ps(sumi), acc[iy]);
                    } else {
                        acc[iy] = _mm256_fmadd_ps(_mm256_mul_ps(scales, _mm256_set1_ps(q8.scale(iy, ibl))), _mm256_cvtepi32_ps(sumi), acc[iy]);
                    }
#else
                    auto sumi1 = _mm256_add_epi16(_mm256_maddubs_epi16(qx[0], _mm256_shuffle_epi32(y, 0x00)),
                                                  _mm256_maddubs_epi16(qx[1], _mm256_shuffle_epi32(y, 0x55)));
                    auto sumi2 = _mm256_add_epi16(_mm256_maddubs_epi16(qx[2], _mm256_shuffle_epi32(y, 0xaa)),
                                                  _mm256_maddubs_epi16(qx[3], _mm256_shuffle_epi32(y, 0xff)));
                    // Quants are in 0...8, so we can add add up all of them as int16_t without overflowing
                    auto sumi = _mm256_madd_epi16(m1, _mm256_add_epi16(sumi1, sumi2));
                    if constexpr (nrc_y == 1) {
                        acc[iy] = _mm256_fmadd_ps(scales, _mm256_cvtepi32_ps(sumi), acc[iy]);
                    } else {
                        acc[iy] = _mm256_fmadd_ps(_mm256_mul_ps(scales, _mm256_set1_ps(q8.scale(iy, ibl))), _mm256_cvtepi32_ps(sumi), acc[iy]);
                    }
#endif

                }
            }
#ifdef HAVE_FANCY_SIMD
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto d4y = _mm256_mul_ps(d4, _mm256_set1_ps(q8.scale(iy, ibl)));
                acc[iy] = _mm256_fmadd_ps(d4y, _mm256_cvtepi32_ps(isum[iy]), acc[iy]);
            }
#endif
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            auto sum = _mm_add_ps(_mm256_castps256_ps128(acc[iy]), _mm256_extractf128_ps(acc[iy], 1));
            acc[iy] = _mm256_setzero_ps();
            info.store(ix+0, iy, sum);
        }
    }
}

// -------------------------------------------------------------------------------------------------
// OPT-315: GGML_IQK_Q23K_R4_ZMM=1 (default OFF). Paired-R4 ZMM+VNNI kernels for Q2_K_R4 / Q3_K_R4,
// ny=1..8. Two consecutive R4 groups (8 rows) share one ZMM: group A (rows ix..ix+3) in the low 256
// bits, group B (rows ix+4..ix+7) in the high 256 bits. Each 32-bit lane executes exactly the same
// integer ops and the same FP op sequence as the HAVE_FANCY_SIMD YMM kernel -> bit-identical output.
// A trailing 4-row group (nrc_x % 8 == 4) falls back to the YMM kernel.
// -------------------------------------------------------------------------------------------------
#if defined(HAVE_FANCY_SIMD) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__) && defined(__F16C__)
#define IQK_HAVE_Q23K_R4_ZMM 1
static bool iqk_q23k_r4_zmm_enabled() {
    static std::atomic<int> cached{-1};
    return iqk_env_enabled(cached, "GGML_IQK_Q23K_R4_ZMM");
}

static inline __m512i iqk_q23_join(__m256i a, __m256i b) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(a), b, 1);
}
static inline __m512 iqk_q23_join_ps(__m256 a, __m256 b) {
    return _mm512_castpd_ps(_mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_castps_pd(a)), _mm256_castps_pd(b), 1));
}
template <int nrc_y>
static inline void iqk_q23_store_pair(const DataInfo & info, int ix, int iy, __m512 acc) {
    // per group: low128 + high128 (same as YMM kernel's final reduction)
    info.store(ix+0, iy, _mm_add_ps(_mm512_extractf32x4_ps(acc, 0), _mm512_extractf32x4_ps(acc, 1)));
    info.store(ix+4, iy, _mm_add_ps(_mm512_extractf32x4_ps(acc, 2), _mm512_extractf32x4_ps(acc, 3)));
}

// Q2_K_R4 per-group scale setup (identical to YMM kernel).
static inline void iqk_q2r4_group_setup(const block_q2_k_r4 & b, __m256i shuff, __m256i mxf,
        __m256 & d4, __m256 & m4, __m256i * s, int8_t * scales) {
    auto dm = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)b.d));
    d4 = _mm256_set_m128(_mm256_castps256_ps128(dm), _mm256_castps256_ps128(dm));
    m4 = _mm256_set_m128(_mm256_extractf128_ps(dm, 1), _mm256_extractf128_ps(dm, 1));
    m4 = _mm256_mul_ps(m4, _mm256_set1_ps(-1.f));
    auto all_scales1 = _mm256_loadu_si256((const __m256i *)b.scales+0);
    auto all_scales2 = _mm256_loadu_si256((const __m256i *)b.scales+1);
    auto scales1 = _mm256_and_si256(_mm256_srli_epi16(all_scales1, 4), mxf);
    auto scales2 = _mm256_and_si256(_mm256_srli_epi16(all_scales2, 4), mxf);
    auto t1 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(scales1, 0)), shuff);
    auto t2 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(scales1, 1)), shuff);
    auto t3 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(scales2, 0)), shuff);
    auto t4 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(scales2, 1)), shuff);
    s[0] = MM256_SET_M128I(_mm256_extracti128_si256(t3, 0), _mm256_extracti128_si256(t1, 0));
    s[1] = MM256_SET_M128I(_mm256_extracti128_si256(t3, 1), _mm256_extracti128_si256(t1, 1));
    s[2] = MM256_SET_M128I(_mm256_extracti128_si256(t4, 0), _mm256_extracti128_si256(t2, 0));
    s[3] = MM256_SET_M128I(_mm256_extracti128_si256(t4, 1), _mm256_extracti128_si256(t2, 1));
    _mm256_storeu_si256((__m256i *)scales+0, _mm256_and_si256(all_scales1, mxf));
    _mm256_storeu_si256((__m256i *)scales+1, _mm256_and_si256(all_scales2, mxf));
}

template <int nrc_y>
static void mul_mat_q2_k_r4_q8_k_zmm(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%4 == 0);
    Q8<nrc_y, block_q8_K> q8(info);
    auto mxf = _mm256_set1_epi8(0xf);
    auto m03 = _mm512_set1_epi8(0x03);
    static const uint8_t k_shuff[32] = {0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15, 0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15};
    auto shuff = _mm256_loadu_si256((const __m256i *)k_shuff);
    int nbl = n / QK_K;
    __m512i isum[nrc_y];
    __m512  acc[nrc_y];
    __m512i qx[4];
    alignas(32) int8_t scalesA[64], scalesB[64];
    const int nrc_x8 = nrc_x & ~7;
    for (int ix = 0; ix < nrc_x8; ix += 8) {
        const block_q2_k_r4 * iqA = (const block_q2_k_r4 *)((const char *)vx + (ix+0)*bx);
        const block_q2_k_r4 * iqB = (const block_q2_k_r4 *)((const char *)vx + (ix+4)*bx);
        for (int iy = 0; iy < nrc_y; ++iy) acc[iy] = _mm512_setzero_ps();
        for (int ibl = 0; ibl < nbl; ++ibl) {
            __m256 d4A, m4A, d4B, m4B;
            __m256i sA[4], sB[4];
            iqk_q2r4_group_setup(iqA[ibl], shuff, mxf, d4A, m4A, sA, scalesA);
            iqk_q2r4_group_setup(iqB[ibl], shuff, mxf, d4B, m4B, sB, scalesB);
            auto d4 = iqk_q23_join_ps(d4A, d4B);
            auto m4 = iqk_q23_join_ps(m4A, m4B);
            auto s1 = iqk_q23_join(sA[0], sB[0]);
            auto s2 = iqk_q23_join(sA[1], sB[1]);
            auto s3 = iqk_q23_join(sA[2], sB[2]);
            auto s4 = iqk_q23_join(sA[3], sB[3]);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto bsums = _mm512_broadcast_i64x4(q8.load_bsums(iy, ibl));
                auto sumi = _mm512_setzero_si512();
                sumi = _mm512_dpwssd_epi32(sumi, s1, _mm512_shuffle_epi32(bsums, _MM_PERM_AAAA));
                sumi = _mm512_dpwssd_epi32(sumi, s2, _mm512_shuffle_epi32(bsums, _MM_PERM_BBBB));
                sumi = _mm512_dpwssd_epi32(sumi, s3, _mm512_shuffle_epi32(bsums, _MM_PERM_CCCC));
                sumi = _mm512_dpwssd_epi32(sumi, s4, _mm512_shuffle_epi32(bsums, _MM_PERM_DDDD));
                auto d8 = _mm512_set1_ps(q8.scale(iy, ibl));
                acc[iy] = _mm512_fmadd_ps(_mm512_mul_ps(m4, d8), _mm512_cvtepi32_ps(sumi), acc[iy]);
                isum[iy] = _mm512_setzero_si512();
            }
            for (int ib = 0; ib < QK_K/32; ++ib) {
                auto iscales = _mm512_cvtepi8_epi32(_mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)(scalesA + 8*ib)),
                                                                       _mm_loadl_epi64((const __m128i *)(scalesB + 8*ib))));
                auto lb = iqk_q23_join(_mm256_loadu_si256((const __m256i *)iqA[ibl].qs+ib), _mm256_loadu_si256((const __m256i *)iqB[ibl].qs+ib));
                qx[0] = _mm512_and_si512(lb, m03);
                qx[1] = _mm512_and_si512(_mm512_srli_epi16(lb, 2), m03);
                qx[2] = _mm512_and_si512(_mm512_srli_epi16(lb, 4), m03);
                qx[3] = _mm512_and_si512(_mm512_srli_epi16(lb, 6), m03);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto y = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*)q8.y[iy][ibl].qs+ib));
                    auto sumi = _mm512_setzero_si512();
                    sumi = _mm512_dpbusd_epi32(sumi, qx[0], _mm512_shuffle_epi32(y, _MM_PERM_AAAA));
                    sumi = _mm512_dpbusd_epi32(sumi, qx[1], _mm512_shuffle_epi32(y, _MM_PERM_BBBB));
                    sumi = _mm512_dpbusd_epi32(sumi, qx[2], _mm512_shuffle_epi32(y, _MM_PERM_CCCC));
                    sumi = _mm512_dpbusd_epi32(sumi, qx[3], _mm512_shuffle_epi32(y, _MM_PERM_DDDD));
                    isum[iy] = _mm512_add_epi32(isum[iy], _mm512_mullo_epi32(iscales, sumi));
                }
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto d4y = _mm512_mul_ps(d4, _mm512_set1_ps(q8.scale(iy, ibl)));
                acc[iy] = _mm512_fmadd_ps(d4y, _mm512_cvtepi32_ps(isum[iy]), acc[iy]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) iqk_q23_store_pair<nrc_y>(info, ix, iy, acc[iy]);
    }
    if (nrc_x8 < nrc_x) {
        DataInfo tail = info; tail.s += nrc_x8;
        mul_mat_q2_k_r4_q8_k<nrc_y>(n, (const char *)vx + nrc_x8*bx, bx, tail, nrc_x - nrc_x8);
    }
}

// Q3_K_R4 per-group scale setup (identical to YMM kernel, FANCY branch).
static inline void iqk_q3r4_group_setup(const block_q3_k_r4 & b, __m256i shuff, __m256 & d4, __m256i * s, int8_t * scales) {
    auto m4 = _mm256_set1_epi8(0xf);
    auto m30 = _mm256_set1_epi8(0x30);
    auto m32 = _mm256_set1_epi8(32);
    auto dl = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)b.d));
    d4 = _mm256_set_m128(dl, dl);
    auto slb = _mm256_loadu_si256((const __m256i *)b.scales_l);
    auto shbits = _mm_loadu_si128((const __m128i *)b.scales_h);
    auto shb = MM256_SET_M128I(_mm_srli_epi16(shbits, 2), shbits);
    auto scales1 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(slb, m4), _mm256_and_si256(_mm256_slli_epi16(shb, 4), m30)), m32);
    auto scales2 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(slb, 4), m4), _mm256_and_si256(shb, m30)), m32);
    _mm256_storeu_si256((__m256i *)scales+0, scales1);
    _mm256_storeu_si256((__m256i *)scales+1, scales2);
    auto t1 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(scales1, 0)), shuff);
    auto t2 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(scales1, 1)), shuff);
    auto t3 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(scales2, 0)), shuff);
    auto t4 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(scales2, 1)), shuff);
    auto m4s = _mm256_set1_epi16(-4);
    s[0] = _mm256_mullo_epi16(MM256_SET_M128I(_mm256_extracti128_si256(t3, 0), _mm256_extracti128_si256(t1, 0)), m4s);
    s[1] = _mm256_mullo_epi16(MM256_SET_M128I(_mm256_extracti128_si256(t3, 1), _mm256_extracti128_si256(t1, 1)), m4s);
    s[2] = _mm256_mullo_epi16(MM256_SET_M128I(_mm256_extracti128_si256(t4, 0), _mm256_extracti128_si256(t2, 0)), m4s);
    s[3] = _mm256_mullo_epi16(MM256_SET_M128I(_mm256_extracti128_si256(t4, 1), _mm256_extracti128_si256(t2, 1)), m4s);
}

template <int nrc_y>
static void mul_mat_q3_k_r4_q8_k_zmm(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%4 == 0);
    Q8<nrc_y, block_q8_K> q8(info);
    auto m03 = _mm512_set1_epi8(0x03);
    auto m04 = _mm512_set1_epi8(0x04);
    static const uint8_t k_shuff[32] = {0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15, 0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15};
    auto shuff = _mm256_loadu_si256((const __m256i *)k_shuff);
    int nbl = n / QK_K;
    __m512i isum[nrc_y];
    __m512  acc[nrc_y];
    __m512i qx[4];
    alignas(32) int8_t scalesA[64], scalesB[64];
    const int nrc_x8 = nrc_x & ~7;
    for (int ix = 0; ix < nrc_x8; ix += 8) {
        const block_q3_k_r4 * iqA = (const block_q3_k_r4 *)((const char *)vx + (ix+0)*bx);
        const block_q3_k_r4 * iqB = (const block_q3_k_r4 *)((const char *)vx + (ix+4)*bx);
        for (int iy = 0; iy < nrc_y; ++iy) acc[iy] = _mm512_setzero_ps();
        for (int ibl = 0; ibl < nbl; ++ibl) {
            __m256 d4A, d4B;
            __m256i sA[4], sB[4];
            iqk_q3r4_group_setup(iqA[ibl], shuff, d4A, sA, scalesA);
            iqk_q3r4_group_setup(iqB[ibl], shuff, d4B, sB, scalesB);
            auto d4 = iqk_q23_join_ps(d4A, d4B);
            auto s1 = iqk_q23_join(sA[0], sB[0]);
            auto s2 = iqk_q23_join(sA[1], sB[1]);
            auto s3 = iqk_q23_join(sA[2], sB[2]);
            auto s4 = iqk_q23_join(sA[3], sB[3]);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto bsums = _mm512_broadcast_i64x4(q8.load_bsums(iy, ibl));
                auto sumi = _mm512_setzero_si512();
                sumi = _mm512_dpwssd_epi32(sumi, s1, _mm512_shuffle_epi32(bsums, _MM_PERM_AAAA));
                sumi = _mm512_dpwssd_epi32(sumi, s2, _mm512_shuffle_epi32(bsums, _MM_PERM_BBBB));
                sumi = _mm512_dpwssd_epi32(sumi, s3, _mm512_shuffle_epi32(bsums, _MM_PERM_CCCC));
                sumi = _mm512_dpwssd_epi32(sumi, s4, _mm512_shuffle_epi32(bsums, _MM_PERM_DDDD));
                isum[iy] = sumi;
            }
            for (int ib = 0; ib < QK_K/32; ++ib) {
                auto iscales = _mm512_cvtepi8_epi32(_mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)(scalesA + 8*ib)),
                                                                       _mm_loadl_epi64((const __m128i *)(scalesB + 8*ib))));
                auto lb = iqk_q23_join(_mm256_loadu_si256((const __m256i *)iqA[ibl].qs+ib), _mm256_loadu_si256((const __m256i *)iqB[ibl].qs+ib));
                auto hbA = _mm_loadu_si128((const __m128i *)iqA[ibl].qh+ib);
                auto hbB = _mm_loadu_si128((const __m128i *)iqB[ibl].qh+ib);
                auto hb = iqk_q23_join(MM256_SET_M128I(hbA, _mm_slli_epi16(hbA, 4)), MM256_SET_M128I(hbB, _mm_slli_epi16(hbB, 4)));
                qx[0] = _mm512_or_si512(_mm512_and_si512(lb, m03),                       _mm512_and_si512(m04, _mm512_srli_epi16(hb, 2)));
                qx[1] = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(lb, 2), m03), _mm512_and_si512(m04, _mm512_srli_epi16(hb, 3)));
                qx[2] = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(lb, 4), m03), _mm512_and_si512(m04, _mm512_srli_epi16(hb, 4)));
                qx[3] = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(lb, 6), m03), _mm512_and_si512(m04, _mm512_srli_epi16(hb, 5)));
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto y = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*)q8.y[iy][ibl].qs+ib));
                    auto sumi = _mm512_setzero_si512();
                    sumi = _mm512_dpbusd_epi32(sumi, qx[0], _mm512_shuffle_epi32(y, _MM_PERM_AAAA));
                    sumi = _mm512_dpbusd_epi32(sumi, qx[1], _mm512_shuffle_epi32(y, _MM_PERM_BBBB));
                    sumi = _mm512_dpbusd_epi32(sumi, qx[2], _mm512_shuffle_epi32(y, _MM_PERM_CCCC));
                    sumi = _mm512_dpbusd_epi32(sumi, qx[3], _mm512_shuffle_epi32(y, _MM_PERM_DDDD));
                    isum[iy] = _mm512_add_epi32(isum[iy], _mm512_mullo_epi32(iscales, sumi));
                }
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto d4y = _mm512_mul_ps(d4, _mm512_set1_ps(q8.scale(iy, ibl)));
                acc[iy] = _mm512_fmadd_ps(d4y, _mm512_cvtepi32_ps(isum[iy]), acc[iy]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) iqk_q23_store_pair<nrc_y>(info, ix, iy, acc[iy]);
    }
    if (nrc_x8 < nrc_x) {
        DataInfo tail = info; tail.s += nrc_x8;
        mul_mat_q3_k_r4_q8_k<nrc_y>(n, (const char *)vx + nrc_x8*bx, bx, tail, nrc_x - nrc_x8);
    }
}
#endif // OPT-315

template <int nrc_y>
inline void process_min_r4_b32(int ibl, __m256 m4, __m256i mins, const Q8<nrc_y, block_q8_K>& q8, __m256 * acc) {
    auto mins_l = _mm256_castsi256_si128(mins);
    auto mins_h = _mm256_extracti128_si256(mins, 1);
    auto aux1   = _mm_unpacklo_epi32(mins_l, mins_h);
    auto aux2   = _mm_unpackhi_epi32(mins_l, mins_h);
    auto ic1 = _mm256_cvtepi8_epi32(aux1);
    auto ic2 = _mm256_cvtepi8_epi32(_mm_shuffle_epi32(aux1, 0xee));
    auto ic3 = _mm256_cvtepi8_epi32(aux2);
    auto ic4 = _mm256_cvtepi8_epi32(_mm_shuffle_epi32(aux2, 0xee));
    if constexpr (nrc_y == 1) {
        auto bs = _mm256_loadu_ps((const float *)q8.y[0][ibl].bsums);
        auto sumf = _mm256_mul_ps(_mm256_cvtepi32_ps(ic1), _mm256_shuffle_ps(bs, bs, 0x00));
        sumf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ic2), _mm256_shuffle_ps(bs, bs, 0x55), sumf);
        sumf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ic3), _mm256_shuffle_ps(bs, bs, 0xaa), sumf);
        sumf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ic4), _mm256_shuffle_ps(bs, bs, 0xff), sumf);
        acc[0] = _mm256_fmadd_ps(m4, sumf, acc[0]);
    } else {
        auto c1 = _mm256_mul_ps(m4, _mm256_cvtepi32_ps(ic1));
        auto c2 = _mm256_mul_ps(m4, _mm256_cvtepi32_ps(ic2));
        auto c3 = _mm256_mul_ps(m4, _mm256_cvtepi32_ps(ic3));
        auto c4 = _mm256_mul_ps(m4, _mm256_cvtepi32_ps(ic4));
        for (int iy = 0; iy < nrc_y; ++iy) {
            auto bs = _mm256_loadu_ps((const float *)q8.y[iy][ibl].bsums);
            acc[iy] = _mm256_fmadd_ps(c1, _mm256_shuffle_ps(bs, bs, 0x00), acc[iy]);
            acc[iy] = _mm256_fmadd_ps(c2, _mm256_shuffle_ps(bs, bs, 0x55), acc[iy]);
            acc[iy] = _mm256_fmadd_ps(c3, _mm256_shuffle_ps(bs, bs, 0xaa), acc[iy]);
            acc[iy] = _mm256_fmadd_ps(c4, _mm256_shuffle_ps(bs, bs, 0xff), acc[iy]);
        }
    }
}

template <int nrc_y>
static void mul_mat_q4_k_r4_q8_k(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%4 == 0);
    Q8<nrc_y, block_q8_K> q8(info);
    auto mf = _mm256_set1_epi8(0xf);
    auto m3 = _mm256_set1_epi8(0x30);
    int nbl = n / QK_K;
    __m256  acc[nrc_y] = {};
    __m256i isum[nrc_y] = {};
    __m256i qx[4];
    for (int ix = 0; ix < nrc_x; ix += 4) {
        const block_q4_k_r4 * iq4 = (const block_q4_k_r4 *)((const char *)vx + (ix+0)*bx);
        for (int ibl = 0; ibl < nbl; ++ibl) { // Block of 256
            auto dl = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq4[ibl].d));
            auto d4 = _mm256_set_m128(_mm256_castps256_ps128(dl), _mm256_castps256_ps128(dl));
            auto m4 = _mm256_mul_ps(_mm256_set1_ps(-1.0f), _mm256_set_m128(_mm256_extractf128_ps(dl, 1), _mm256_extractf128_ps(dl, 1)));
            auto lbits = _mm256_loadu_si256((const __m256i *)iq4[ibl].scales_l);
            auto hbits128 = _mm_loadu_si128((const __m128i *)iq4[ibl].scales_h);
            auto hbits = MM256_SET_M128I(hbits128, _mm_slli_epi16(hbits128, 4));
            const __m256i hdv = _mm256_or_si256(_mm256_and_si256(lbits, mf), _mm256_and_si256(hbits, m3));
            const __m128i hd0 = _mm256_castsi256_si128(hdv), hd1 = _mm256_extracti128_si256(hdv, 1);
            const __m128i hd32[8] = {
                _mm_shuffle_epi32(hd0, 0x00), _mm_shuffle_epi32(hd0, 0x55),
                _mm_shuffle_epi32(hd0, 0xaa), _mm_shuffle_epi32(hd0, 0xff),
                _mm_shuffle_epi32(hd1, 0x00), _mm_shuffle_epi32(hd1, 0x55),
                _mm_shuffle_epi32(hd1, 0xaa), _mm_shuffle_epi32(hd1, 0xff),
            };
            auto mins = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lbits, 4), mf), _mm256_and_si256(_mm256_srli_epi16(hbits, 2), m3));
            process_min_r4_b32(ibl, m4, mins, q8, acc);
            for (int ib = 0; ib < QK_K/32; ++ib) {
#ifdef HAVE_VNNI256
                auto scales_d = _mm256_cvtepi8_epi32(hd32[ib]);
#else
                auto aux = hd32[ib];
                aux = _mm_cvtepu8_epi16(_mm_unpacklo_epi8(aux, aux));
                auto scales_d = MM256_SET_M128I(aux, aux);
#endif
                auto bits1 = _mm256_loadu_si256((const __m256i *)iq4[ibl].qs+2*ib+0);
                auto bits2 = _mm256_loadu_si256((const __m256i *)iq4[ibl].qs+2*ib+1);
                qx[0] = _mm256_and_si256(bits1, mf);
                qx[1] = _mm256_and_si256(bits2, mf);
                qx[2] = _mm256_and_si256(_mm256_srli_epi16(bits1, 4), mf);
                qx[3] = _mm256_and_si256(_mm256_srli_epi16(bits2, 4), mf);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto y = _mm256_loadu_si256((const __m256i*)q8.y[iy][ibl].qs+ib);
#ifdef HAVE_VNNI256
                    auto sumi = _mm256_setzero_si256();
                    sumi = _mm256_dpbusd_epi32(sumi, qx[0], _mm256_shuffle_epi32(y, 0x00));
                    sumi = _mm256_dpbusd_epi32(sumi, qx[1], _mm256_shuffle_epi32(y, 0x55));
                    sumi = _mm256_dpbusd_epi32(sumi, qx[2], _mm256_shuffle_epi32(y, 0xaa));
                    sumi = _mm256_dpbusd_epi32(sumi, qx[3], _mm256_shuffle_epi32(y, 0xff));
                    isum[iy] = _mm256_add_epi32(isum[iy], _mm256_mullo_epi32(scales_d, sumi));
#else
                    auto sumi1 = _mm256_add_epi16(_mm256_maddubs_epi16(qx[0], _mm256_shuffle_epi32(y, 0x00)),
                                                  _mm256_maddubs_epi16(qx[1], _mm256_shuffle_epi32(y, 0x55)));
                    auto sumi2 = _mm256_add_epi16(_mm256_maddubs_epi16(qx[2], _mm256_shuffle_epi32(y, 0xaa)),
                                                  _mm256_maddubs_epi16(qx[3], _mm256_shuffle_epi32(y, 0xff)));
                    isum[iy] = _mm256_add_epi32(isum[iy], _mm256_madd_epi16(scales_d, _mm256_add_epi16(sumi1, sumi2)));
#endif
                }
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                acc[iy] = _mm256_fmadd_ps(_mm256_mul_ps(d4, _mm256_set1_ps(q8.scale(iy, ibl))), _mm256_cvtepi32_ps(isum[iy]), acc[iy]);
                isum[iy] = _mm256_setzero_si256();
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            auto sum = _mm_add_ps(_mm256_castps256_ps128(acc[iy]), _mm256_extractf128_ps(acc[iy], 1));
            acc[iy] = _mm256_setzero_ps();
            info.store(ix+0, iy, sum);
        }
    }
}


template <int nrc_y>
static void mul_mat_q5_k_r4_q8_k(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%4 == 0);
    Q8<nrc_y, block_q8_K> q8(info);
    auto mf = _mm256_set1_epi8(0xf);
    auto m10 = _mm256_set1_epi8(0x10);
    auto m30 = _mm256_set1_epi8(0x30);
    int nbl = n / QK_K;
    __m256  acc[nrc_y] = {};
    __m256i isum[nrc_y] = {};
    __m256i qx[4];
    for (int ix = 0; ix < nrc_x; ix += 4) {
        const block_q5_k_r4 * iq5 = (const block_q5_k_r4 *)((const char *)vx + (ix+0)*bx);
        for (int ibl = 0; ibl < nbl; ++ibl) { // Block of 256
            auto dl = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq5[ibl].d));
            auto d4 = _mm256_set_m128(_mm256_castps256_ps128(dl), _mm256_castps256_ps128(dl));
            auto m4 = _mm256_mul_ps(_mm256_set1_ps(-1.0f), _mm256_set_m128(_mm256_extractf128_ps(dl, 1), _mm256_extractf128_ps(dl, 1)));
            auto lbits = _mm256_loadu_si256((const __m256i *)iq5[ibl].scales_l);
            auto hbits128 = _mm_loadu_si128((const __m128i *)iq5[ibl].scales_h);
            auto hbits = MM256_SET_M128I(hbits128, _mm_slli_epi16(hbits128, 4));
            const __m256i hdv = _mm256_or_si256(_mm256_and_si256(lbits, mf), _mm256_and_si256(hbits, m30));
            const __m128i hd0 = _mm256_castsi256_si128(hdv), hd1 = _mm256_extracti128_si256(hdv, 1);
            const __m128i hd32[8] = {
                _mm_shuffle_epi32(hd0, 0x00), _mm_shuffle_epi32(hd0, 0x55),
                _mm_shuffle_epi32(hd0, 0xaa), _mm_shuffle_epi32(hd0, 0xff),
                _mm_shuffle_epi32(hd1, 0x00), _mm_shuffle_epi32(hd1, 0x55),
                _mm_shuffle_epi32(hd1, 0xaa), _mm_shuffle_epi32(hd1, 0xff),
            };
            auto mins = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lbits, 4), mf), _mm256_and_si256(_mm256_srli_epi16(hbits, 2), m30));
            process_min_r4_b32(ibl, m4, mins, q8, acc);
            for (int ib = 0; ib < QK_K/32; ++ib) {
#ifdef HAVE_VNNI256
                auto scales_d = _mm256_cvtepi8_epi32(hd32[ib]);
#else
                auto aux = hd32[ib];
                aux = _mm_cvtepu8_epi16(_mm_unpacklo_epi8(aux, aux));
                auto scales_d = MM256_SET_M128I(aux, aux);
#endif
                auto lbits1 = _mm256_loadu_si256((const __m256i *)iq5[ibl].qs+2*ib+0);
                auto lbits2 = _mm256_loadu_si256((const __m256i *)iq5[ibl].qs+2*ib+1);
                auto hbits128 = _mm_loadu_si128((const __m128i*)iq5[ibl].qh + ib);
                auto hbits = MM256_SET_M128I(hbits128, _mm_slli_epi16(hbits128, 4));
                qx[0] = _mm256_or_si256(_mm256_and_si256(lbits1, mf), _mm256_and_si256(m10, hbits));
                qx[1] = _mm256_or_si256(_mm256_and_si256(lbits2, mf), _mm256_and_si256(m10, _mm256_srli_epi16(hbits, 2)));
                qx[2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lbits1, 4), mf), _mm256_and_si256(m10, _mm256_srli_epi16(hbits, 1)));
                qx[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lbits2, 4), mf), _mm256_and_si256(m10, _mm256_srli_epi16(hbits, 3)));
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto y = _mm256_loadu_si256((const __m256i*)q8.y[iy][ibl].qs+ib);
#ifdef HAVE_VNNI256
                    auto sumi = _mm256_setzero_si256();
                    sumi = _mm256_dpbusd_epi32(sumi, qx[0], _mm256_shuffle_epi32(y, 0x00));
                    sumi = _mm256_dpbusd_epi32(sumi, qx[1], _mm256_shuffle_epi32(y, 0x55));
                    sumi = _mm256_dpbusd_epi32(sumi, qx[2], _mm256_shuffle_epi32(y, 0xaa));
                    sumi = _mm256_dpbusd_epi32(sumi, qx[3], _mm256_shuffle_epi32(y, 0xff));
                    isum[iy] = _mm256_add_epi32(isum[iy], _mm256_mullo_epi32(scales_d, sumi));
#else
                    auto sumi1 = _mm256_add_epi16(_mm256_maddubs_epi16(qx[0], _mm256_shuffle_epi32(y, 0x00)),
                                                  _mm256_maddubs_epi16(qx[1], _mm256_shuffle_epi32(y, 0x55)));
                    auto sumi2 = _mm256_add_epi16(_mm256_maddubs_epi16(qx[2], _mm256_shuffle_epi32(y, 0xaa)),
                                                  _mm256_maddubs_epi16(qx[3], _mm256_shuffle_epi32(y, 0xff)));
                    // To avoid overflow, we can only add up to 4 q5 x q8 products.
                    auto sumi = _mm256_add_epi32(_mm256_madd_epi16(scales_d, sumi1), _mm256_madd_epi16(scales_d, sumi2));
                    isum[iy] = _mm256_add_epi32(isum[iy], sumi);
#endif
                }
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                acc[iy] = _mm256_fmadd_ps(_mm256_mul_ps(d4, _mm256_set1_ps(q8.scale(iy, ibl))), _mm256_cvtepi32_ps(isum[iy]), acc[iy]);
                isum[iy] = _mm256_setzero_si256();
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            auto sum = _mm_add_ps(_mm256_castps256_ps128(acc[iy]), _mm256_extractf128_ps(acc[iy], 1));
            acc[iy] = _mm256_setzero_ps();
            info.store(ix+0, iy, sum);
        }
    }
}

template <int nrc_y>
static void mul_mat_q6_k_r4_q8_k(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%4 == 0);
    Q8<nrc_y, block_q8_K> q8(info);
    auto m4 = _mm256_set1_epi8(0xf);
    auto m3 = _mm256_set1_epi8(0x30);
    static const uint8_t k_shuff[32] = {0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15, 0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15};
    auto shuff = _mm256_loadu_si256((const __m256i *)k_shuff);
#ifdef HAVE_FANCY_SIMD
    __m256i isum[nrc_y];
#elif !defined(HAVE_VNNI256)
    auto m1 = _mm256_set1_epi16(1);
#endif
    int nbl = n / QK_K;
    __m256  acc[nrc_y] = {};
    __m256i qx[4];
    for (int ix = 0; ix < nrc_x; ix += 4) {
        const block_q6_k_r4 * iq6 = (const block_q6_k_r4 *)((const char *)vx + (ix+0)*bx);
        for (int ibl = 0; ibl < nbl; ++ibl) { // Block of 256
            auto dl = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)iq6[ibl].d));
            auto d4 = _mm256_set_m128(dl, dl);
#ifndef HAVE_FANCY_SIMD
            if constexpr (nrc_y == 1) {
                d4 = _mm256_mul_ps(d4, _mm256_set1_ps(q8.scale(0, ibl)));
            }
#endif
            {
#ifndef HAVE_FANCY_SIMD
                auto min = _mm256_mul_ps(d4, _mm256_set1_ps(-32.f));
#endif
                auto t1 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)iq6[ibl].scales+0)), shuff); // blocks  0,  1,  2,  3 for each row
                auto t2 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)iq6[ibl].scales+1)), shuff); // blocks  4,  5,  6,  7 for each row
                auto t3 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)iq6[ibl].scales+2)), shuff); // blocks  8,  9, 10, 11 for each row
                auto t4 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)iq6[ibl].scales+3)), shuff); // blocks 12, 13, 14, 15 for each row
                auto s1 = MM256_SET_M128I(_mm256_extracti128_si256(t3, 0), _mm256_extracti128_si256(t1, 0)); // blocks 0, 1,  8, 9
                auto s2 = MM256_SET_M128I(_mm256_extracti128_si256(t3, 1), _mm256_extracti128_si256(t1, 1)); // blocks 2, 3, 10, 11
                auto s3 = MM256_SET_M128I(_mm256_extracti128_si256(t4, 0), _mm256_extracti128_si256(t2, 0)); // blocks 4, 5, 12, 13
                auto s4 = MM256_SET_M128I(_mm256_extracti128_si256(t4, 1), _mm256_extracti128_si256(t2, 1)); // blocks 6, 7, 14, 15
#ifdef HAVE_FANCY_SIMD
                s1 = _mm256_mullo_epi16(s1, _mm256_set1_epi16(-32));
                s2 = _mm256_mullo_epi16(s2, _mm256_set1_epi16(-32));
                s3 = _mm256_mullo_epi16(s3, _mm256_set1_epi16(-32));
                s4 = _mm256_mullo_epi16(s4, _mm256_set1_epi16(-32));
#endif
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto bsums = q8.load_bsums(iy, ibl);
                    auto sumi = _mm256_setzero_si256();
#ifdef HAVE_FANCY_SIMD
                    sumi = _mm256_dpwssd_epi32(sumi, s1, _mm256_shuffle_epi32(bsums, 0x00));
                    sumi = _mm256_dpwssd_epi32(sumi, s2, _mm256_shuffle_epi32(bsums, 0x55));
                    sumi = _mm256_dpwssd_epi32(sumi, s3, _mm256_shuffle_epi32(bsums, 0xaa));
                    sumi = _mm256_dpwssd_epi32(sumi, s4, _mm256_shuffle_epi32(bsums, 0xff));
                    isum[iy] = sumi;
#elif defined(HAVE_VNNI256)
                    sumi = _mm256_dpwssd_epi32(sumi, s1, _mm256_shuffle_epi32(bsums, 0x00));
                    sumi = _mm256_dpwssd_epi32(sumi, s2, _mm256_shuffle_epi32(bsums, 0x55));
                    sumi = _mm256_dpwssd_epi32(sumi, s3, _mm256_shuffle_epi32(bsums, 0xaa));
                    sumi = _mm256_dpwssd_epi32(sumi, s4, _mm256_shuffle_epi32(bsums, 0xff));
                    if constexpr (nrc_y == 1) {
                        acc[iy] = _mm256_fmadd_ps(min, _mm256_cvtepi32_ps(sumi), acc[iy]);
                    } else {
                        acc[iy] = _mm256_fmadd_ps(_mm256_mul_ps(min, _mm256_set1_ps(q8.scale(iy, ibl))), _mm256_cvtepi32_ps(sumi), acc[iy]);
                    }
#else
                    sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(s1, _mm256_shuffle_epi32(bsums, 0x00)));
                    sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(s2, _mm256_shuffle_epi32(bsums, 0x55)));
                    sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(s3, _mm256_shuffle_epi32(bsums, 0xaa)));
                    sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(s4, _mm256_shuffle_epi32(bsums, 0xff)));
                    if constexpr (nrc_y == 1) {
                        acc[iy] = _mm256_fmadd_ps(min, _mm256_cvtepi32_ps(sumi), acc[iy]);
                    } else {
                        acc[iy] = _mm256_fmadd_ps(_mm256_mul_ps(min, _mm256_set1_ps(q8.scale(iy, ibl))), _mm256_cvtepi32_ps(sumi), acc[iy]);
                    }
#endif
                }
            }
            const uint32_t * scales = (const uint32_t *)iq6[ibl].scales;
            for (int ib = 0; ib < QK_K/32; ++ib) {
                auto iscales = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(scales + 2*ib)));
#ifndef HAVE_FANCY_SIMD
                auto scales  = _mm256_mul_ps(d4, _mm256_cvtepi32_ps(iscales));
#endif
                auto lbits1 = _mm256_loadu_si256((const __m256i *)iq6[ibl].ql+2*ib+0);
                auto lbits2 = _mm256_loadu_si256((const __m256i *)iq6[ibl].ql+2*ib+1);
                auto hbits  = _mm256_loadu_si256((const __m256i *)iq6[ibl].qh+ib);
                qx[0] = _mm256_or_si256(_mm256_and_si256(lbits1, m4), _mm256_and_si256(m3, _mm256_slli_epi16(hbits, 4)));
                qx[1] = _mm256_or_si256(_mm256_and_si256(lbits2, m4), _mm256_and_si256(m3, hbits));
                qx[2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lbits1, 4), m4), _mm256_and_si256(m3, _mm256_slli_epi16(hbits, 2)));
                qx[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lbits2, 4), m4), _mm256_and_si256(m3, _mm256_srli_epi16(hbits, 2)));
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto y = _mm256_loadu_si256((const __m256i*)q8.y[iy][ibl].qs+ib);
#ifdef HAVE_FANCY_SIMD
                    auto sumi = _mm256_setzero_si256();
                    sumi = _mm256_dpbusd_epi32(sumi, qx[0], _mm256_shuffle_epi32(y, 0x00));
                    sumi = _mm256_dpbusd_epi32(sumi, qx[1], _mm256_shuffle_epi32(y, 0x55));
                    sumi = _mm256_dpbusd_epi32(sumi, qx[2], _mm256_shuffle_epi32(y, 0xaa));
                    sumi = _mm256_dpbusd_epi32(sumi, qx[3], _mm256_shuffle_epi32(y, 0xff));
                    isum[iy] = _mm256_add_epi32(isum[iy], _mm256_mullo_epi32(iscales, sumi));
#elif defined(HAVE_VNNI256)
                    auto sumi = _mm256_setzero_si256();
                    sumi = _mm256_dpbusd_epi32(sumi, qx[0], _mm256_shuffle_epi32(y, 0x00));
                    sumi = _mm256_dpbusd_epi32(sumi, qx[1], _mm256_shuffle_epi32(y, 0x55));
                    sumi = _mm256_dpbusd_epi32(sumi, qx[2], _mm256_shuffle_epi32(y, 0xaa));
                    sumi = _mm256_dpbusd_epi32(sumi, qx[3], _mm256_shuffle_epi32(y, 0xff));
                    if constexpr (nrc_y == 1) {
                        acc[iy] = _mm256_fmadd_ps(scales, _mm256_cvtepi32_ps(sumi), acc[iy]);
                    } else {
                        acc[iy] = _mm256_fmadd_ps(_mm256_mul_ps(scales, _mm256_set1_ps(q8.scale(iy, ibl))), _mm256_cvtepi32_ps(sumi), acc[iy]);
                    }
#else
                    auto sumi1 = _mm256_add_epi16(_mm256_maddubs_epi16(qx[0], _mm256_shuffle_epi32(y, 0x00)),
                                                  _mm256_maddubs_epi16(qx[1], _mm256_shuffle_epi32(y, 0x55)));
                    auto sumi2 = _mm256_add_epi16(_mm256_maddubs_epi16(qx[2], _mm256_shuffle_epi32(y, 0xaa)),
                                                  _mm256_maddubs_epi16(qx[3], _mm256_shuffle_epi32(y, 0xff)));
                    // Quants are in 0...63, so we can add at most 4 as int16_t to be sure of no int16_t overflow
                    auto sumi = _mm256_add_epi32(_mm256_madd_epi16(m1, sumi1), _mm256_madd_epi16(m1, sumi2));
                    if constexpr (nrc_y == 1) {
                        acc[iy] = _mm256_fmadd_ps(scales, _mm256_cvtepi32_ps(sumi), acc[iy]);
                    } else {
                        acc[iy] = _mm256_fmadd_ps(_mm256_mul_ps(scales, _mm256_set1_ps(q8.scale(iy, ibl))), _mm256_cvtepi32_ps(sumi), acc[iy]);
                    }
#endif
                }
            }
#ifdef HAVE_FANCY_SIMD
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto d4y = _mm256_mul_ps(d4, _mm256_set1_ps(q8.scale(iy, ibl)));
                acc[iy] = _mm256_fmadd_ps(d4y, _mm256_cvtepi32_ps(isum[iy]), acc[iy]);
            }
#endif
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            auto sum = _mm_add_ps(_mm256_castps256_ps128(acc[iy]), _mm256_extractf128_ps(acc[iy], 1));
            acc[iy] = _mm256_setzero_ps();
            info.store(ix+0, iy, sum);
        }
    }
}

// Default OFF. Pair R4 groups in the low/high ZMM halves, preserving each YMM
// lane's integer sums and floating-point order. The remaining four rows use YMM.
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
#define IQK_HAVE_R4_VERIFY_ZMM 1
static bool iqk_r4_verify_zmm_enabled() {
    static std::atomic<int> cached{-1};
    return iqk_env_enabled(cached, "GGML_IQK_R4_VERIFY_ZMM");
}

template <int nrc_y, typename block_t>
static void mul_mat_q45_k_r4_q8_k_zmm(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%4 == 0);
    Q8<nrc_y, block_q8_K> q8(info);
    const __m512i mf  = _mm512_set1_epi8(0xf);
    const __m512i m3  = _mm512_set1_epi8(0x30);
    const __m512  neg = _mm512_set1_ps(-1.0f);
    int nbl = n / QK_K;
    __m512  acc[nrc_y];
    __m512i isum[nrc_y];
    __m512i qx[4];
    __m512i sidx[8];
    // dwords 0..3 = [A.ib, A.ib, B.ib, B.ib] -> cvtepi8_epi32 gives A's 8 scales in lanes 0..7, B's in 8..15
    for (int ib = 0; ib < 8; ++ib) sidx[ib] = _mm512_setr_epi32(ib, ib, 8+ib, 8+ib, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    const int nrc_x8 = nrc_x & ~7;
    for (int ix = 0; ix < nrc_x8; ix += 8) {
        const block_t * iqa = (const block_t *)((const char *)vx + (ix+0)*bx);
        const block_t * iqb = (const block_t *)((const char *)vx + (ix+4)*bx);
        for (int iy = 0; iy < nrc_y; ++iy) { acc[iy] = _mm512_setzero_ps(); isum[iy] = _mm512_setzero_si512(); }
        for (int ibl = 0; ibl < nbl; ++ibl) {
            if (ix + 8 < nrc_x8) {
                const char * next = (const char *)vx + (ix + 8)*bx + 2*ibl*sizeof(block_t);
                for (int c = 0; c < 2*(int)sizeof(block_t); c += 64) {
                    _mm_prefetch(next + c, _MM_HINT_T0);
                }
            }
            // dl = [A.d(lo), A.d(hi), B.d(lo), B.d(hi)] in 128-bit lanes
            auto dl = _mm512_cvtph_ps(MM256_SET_M128I(_mm_loadu_si128((const __m128i *)iqb[ibl].d), _mm_loadu_si128((const __m128i *)iqa[ibl].d)));
            auto d4 = _mm512_shuffle_f32x4(dl, dl, 0xa0);                    // [A_lo, A_lo, B_lo, B_lo]
            auto m4 = _mm512_mul_ps(neg, _mm512_shuffle_f32x4(dl, dl, 0xf5)); // [A_hi, A_hi, B_hi, B_hi]
            auto lbits = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)iqa[ibl].scales_l)),
                                            _mm256_loadu_si256((const __m256i *)iqb[ibl].scales_l), 1);
            auto ha = _mm_loadu_si128((const __m128i *)iqa[ibl].scales_h);
            auto hb = _mm_loadu_si128((const __m128i *)iqb[ibl].scales_h);
            auto hbits = _mm512_inserti64x4(_mm512_castsi256_si512(MM256_SET_M128I(ha, _mm_slli_epi16(ha, 4))), MM256_SET_M128I(hb, _mm_slli_epi16(hb, 4)), 1);
            auto hdv  = _mm512_or_si512(_mm512_and_si512(lbits, mf), _mm512_and_si512(hbits, m3));
            auto mins = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(lbits, 4), mf), _mm512_and_si512(_mm512_srli_epi16(hbits, 2), m3));
            {
                // same as process_min_r4_b32, for both groups at once
                auto aux1a = _mm_unpacklo_epi32(_mm512_extracti32x4_epi32(mins, 0), _mm512_extracti32x4_epi32(mins, 1));
                auto aux2a = _mm_unpackhi_epi32(_mm512_extracti32x4_epi32(mins, 0), _mm512_extracti32x4_epi32(mins, 1));
                auto aux1b = _mm_unpacklo_epi32(_mm512_extracti32x4_epi32(mins, 2), _mm512_extracti32x4_epi32(mins, 3));
                auto aux2b = _mm_unpackhi_epi32(_mm512_extracti32x4_epi32(mins, 2), _mm512_extracti32x4_epi32(mins, 3));
                auto ic1 = _mm512_cvtepi8_epi32(_mm_unpacklo_epi64(aux1a, aux1b));
                auto ic2 = _mm512_cvtepi8_epi32(_mm_unpackhi_epi64(aux1a, aux1b));
                auto ic3 = _mm512_cvtepi8_epi32(_mm_unpacklo_epi64(aux2a, aux2b));
                auto ic4 = _mm512_cvtepi8_epi32(_mm_unpackhi_epi64(aux2a, aux2b));
                if constexpr (nrc_y == 1) {
                    auto bs = _mm512_castsi512_ps(_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)q8.y[0][ibl].bsums)));
                    auto sumf = _mm512_mul_ps(_mm512_cvtepi32_ps(ic1), _mm512_shuffle_ps(bs, bs, 0x00));
                    sumf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ic2), _mm512_shuffle_ps(bs, bs, 0x55), sumf);
                    sumf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ic3), _mm512_shuffle_ps(bs, bs, 0xaa), sumf);
                    sumf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ic4), _mm512_shuffle_ps(bs, bs, 0xff), sumf);
                    acc[0] = _mm512_fmadd_ps(m4, sumf, acc[0]);
                } else {
                    auto c1 = _mm512_mul_ps(m4, _mm512_cvtepi32_ps(ic1));
                    auto c2 = _mm512_mul_ps(m4, _mm512_cvtepi32_ps(ic2));
                    auto c3 = _mm512_mul_ps(m4, _mm512_cvtepi32_ps(ic3));
                    auto c4 = _mm512_mul_ps(m4, _mm512_cvtepi32_ps(ic4));
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        auto bs = _mm512_castsi512_ps(_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)q8.y[iy][ibl].bsums)));
                        acc[iy] = _mm512_fmadd_ps(c1, _mm512_shuffle_ps(bs, bs, 0x00), acc[iy]);
                        acc[iy] = _mm512_fmadd_ps(c2, _mm512_shuffle_ps(bs, bs, 0x55), acc[iy]);
                        acc[iy] = _mm512_fmadd_ps(c3, _mm512_shuffle_ps(bs, bs, 0xaa), acc[iy]);
                        acc[iy] = _mm512_fmadd_ps(c4, _mm512_shuffle_ps(bs, bs, 0xff), acc[iy]);
                    }
                }
            }
            for (int ib = 0; ib < QK_K/32; ++ib) {
                auto scales_d = _mm512_cvtepi8_epi32(_mm512_castsi512_si128(_mm512_permutexvar_epi32(sidx[ib], hdv)));
                auto bits1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)iqa[ibl].qs+2*ib+0)),
                                                _mm256_loadu_si256((const __m256i *)iqb[ibl].qs+2*ib+0), 1);
                auto bits2 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)iqa[ibl].qs+2*ib+1)),
                                                _mm256_loadu_si256((const __m256i *)iqb[ibl].qs+2*ib+1), 1);
                qx[0] = _mm512_and_si512(bits1, mf);
                qx[1] = _mm512_and_si512(bits2, mf);
                qx[2] = _mm512_and_si512(_mm512_srli_epi16(bits1, 4), mf);
                qx[3] = _mm512_and_si512(_mm512_srli_epi16(bits2, 4), mf);
                if constexpr (std::is_same<block_t, block_q5_k_r4>::value) {
                    auto ha = _mm_loadu_si128((const __m128i *)iqa[ibl].qh + ib);
                    auto hb = _mm_loadu_si128((const __m128i *)iqb[ibl].qh + ib);
                    auto hbits = _mm512_inserti64x4(_mm512_castsi256_si512(MM256_SET_M128I(ha, _mm_slli_epi16(ha, 4))),
                                                   MM256_SET_M128I(hb, _mm_slli_epi16(hb, 4)), 1);
                    auto m10 = _mm512_set1_epi8(0x10);
                    qx[0] = _mm512_or_si512(qx[0], _mm512_and_si512(m10, hbits));
                    qx[1] = _mm512_or_si512(qx[1], _mm512_and_si512(m10, _mm512_srli_epi16(hbits, 2)));
                    qx[2] = _mm512_or_si512(qx[2], _mm512_and_si512(m10, _mm512_srli_epi16(hbits, 1)));
                    qx[3] = _mm512_or_si512(qx[3], _mm512_and_si512(m10, _mm512_srli_epi16(hbits, 3)));
                }
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto y = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*)q8.y[iy][ibl].qs+ib));
                    auto sumi = _mm512_dpbusd_epi32(_mm512_setzero_si512(), qx[0], _mm512_shuffle_epi32(y, _MM_PERM_AAAA));
                    sumi = _mm512_dpbusd_epi32(sumi, qx[1], _mm512_shuffle_epi32(y, _MM_PERM_BBBB));
                    sumi = _mm512_dpbusd_epi32(sumi, qx[2], _mm512_shuffle_epi32(y, _MM_PERM_CCCC));
                    sumi = _mm512_dpbusd_epi32(sumi, qx[3], _mm512_shuffle_epi32(y, _MM_PERM_DDDD));
                    isum[iy] = _mm512_add_epi32(isum[iy], _mm512_mullo_epi32(scales_d, sumi));
                }
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                acc[iy] = _mm512_fmadd_ps(_mm512_mul_ps(d4, _mm512_set1_ps(q8.scale(iy, ibl))), _mm512_cvtepi32_ps(isum[iy]), acc[iy]);
                isum[iy] = _mm512_setzero_si512();
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            // per group: lo128 + hi128 (same operand order as the YMM kernel)
            auto lo = _mm512_shuffle_f32x4(acc[iy], acc[iy], 0x08); // [A_lo, B_lo, ., .]
            auto hi = _mm512_shuffle_f32x4(acc[iy], acc[iy], 0x0d); // [A_hi, B_hi, ., .]
            info.store(ix, iy, _mm256_add_ps(_mm512_castps512_ps256(lo), _mm512_castps512_ps256(hi)));
        }
    }
    if (nrc_x8 < nrc_x) {
        DataInfo tail = info;
        tail.s += nrc_x8;
        if constexpr (std::is_same<block_t, block_q4_k_r4>::value) {
            mul_mat_q4_k_r4_q8_k<nrc_y>(n, (const char *)vx + nrc_x8*bx, bx, tail, nrc_x - nrc_x8);
        } else {
            mul_mat_q5_k_r4_q8_k<nrc_y>(n, (const char *)vx + nrc_x8*bx, bx, tail, nrc_x - nrc_x8);
        }
    }
}

template <int nrc_y>
static void mul_mat_q4_k_r4_q8_k_zmm(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    mul_mat_q45_k_r4_q8_k_zmm<nrc_y, block_q4_k_r4>(n, vx, bx, info, nrc_x);
}

template <int nrc_y>
static void mul_mat_q5_k_r4_q8_k_zmm(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    mul_mat_q45_k_r4_q8_k_zmm<nrc_y, block_q5_k_r4>(n, vx, bx, info, nrc_x);
}

// Match the integer correction and single FMA per block of the fancy SIMD reference.
#ifdef HAVE_FANCY_SIMD
template <int nrc_y>
static void mul_mat_q6_k_r4_q8_k_zmm(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%4 == 0);
    Q8<nrc_y, block_q8_K> q8(info);
    const auto mf = _mm512_set1_epi8(0xf);
    const auto m3 = _mm512_set1_epi8(0x30);
    static const uint8_t k_shuff[32] = {0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15, 0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15};
    const auto shuff = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)k_shuff));
    const auto idx1 = _mm512_setr_epi64(0, 1, 8, 9, 4, 5, 12, 13);
    const auto idx2 = _mm512_setr_epi64(2, 3, 10, 11, 6, 7, 14, 15);
    const int nbl = n / QK_K;
    const int nrc_x8 = nrc_x & ~7;
    for (int ix = 0; ix < nrc_x8; ix += 8) {
        const auto * a = (const block_q6_k_r4 *)((const char *)vx + ix*bx);
        const auto * b = (const block_q6_k_r4 *)((const char *)vx + (ix+4)*bx);
        __m512 acc[nrc_y] = {};
        for (int ibl = 0; ibl < nbl; ++ibl) {
            if (ix + 8 < nrc_x8) {
                const char * next = (const char *)vx + (ix+8)*bx + 2*ibl*sizeof(block_q6_k_r4);
                for (int c = 0; c < 2*(int)sizeof(block_q6_k_r4); c += 64) {
                    _mm_prefetch(next + c, _MM_HINT_T0);
                }
            }
            auto da = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)a[ibl].d));
            auto db = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)b[ibl].d));
            auto d4 = _mm512_castsi512_ps(_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_castps_si256(_mm256_set_m128(da, da))),
                                                        _mm256_castps_si256(_mm256_set_m128(db, db)), 1));
            __m512i t[4];
            for (int j = 0; j < 4; ++j) {
                auto scales = MM256_SET_M128I(_mm_loadu_si128((const __m128i *)b[ibl].scales+j),
                                             _mm_loadu_si128((const __m128i *)a[ibl].scales+j));
                t[j] = _mm512_shuffle_epi8(_mm512_cvtepi8_epi16(scales), shuff);
            }
            auto s1 = _mm512_mullo_epi16(_mm512_permutex2var_epi64(t[0], idx1, t[2]), _mm512_set1_epi16(-32));
            auto s2 = _mm512_mullo_epi16(_mm512_permutex2var_epi64(t[0], idx2, t[2]), _mm512_set1_epi16(-32));
            auto s3 = _mm512_mullo_epi16(_mm512_permutex2var_epi64(t[1], idx1, t[3]), _mm512_set1_epi16(-32));
            auto s4 = _mm512_mullo_epi16(_mm512_permutex2var_epi64(t[1], idx2, t[3]), _mm512_set1_epi16(-32));
            __m512i isum[nrc_y];
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto bs = _mm512_broadcast_i64x4(q8.load_bsums(iy, ibl));
                auto sum = _mm512_dpwssd_epi32(_mm512_setzero_si512(), s1, _mm512_shuffle_epi32(bs, _MM_PERM_AAAA));
                sum = _mm512_dpwssd_epi32(sum, s2, _mm512_shuffle_epi32(bs, _MM_PERM_BBBB));
                sum = _mm512_dpwssd_epi32(sum, s3, _mm512_shuffle_epi32(bs, _MM_PERM_CCCC));
                isum[iy] = _mm512_dpwssd_epi32(sum, s4, _mm512_shuffle_epi32(bs, _MM_PERM_DDDD));
            }
            for (int ib = 0; ib < QK_K/32; ++ib) {
                auto sc = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)(a[ibl].scales+8*ib)),
                                           _mm_loadl_epi64((const __m128i *)(b[ibl].scales+8*ib)));
                auto scales = _mm512_cvtepi8_epi32(sc);
                auto lo1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)a[ibl].ql+2*ib)),
                                            _mm256_loadu_si256((const __m256i *)b[ibl].ql+2*ib), 1);
                auto lo2 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)a[ibl].ql+2*ib+1)),
                                            _mm256_loadu_si256((const __m256i *)b[ibl].ql+2*ib+1), 1);
                auto hi = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)a[ibl].qh+ib)),
                                           _mm256_loadu_si256((const __m256i *)b[ibl].qh+ib), 1);
                __m512i qx[4];
                qx[0] = _mm512_or_si512(_mm512_and_si512(lo1, mf), _mm512_and_si512(m3, _mm512_slli_epi16(hi, 4)));
                qx[1] = _mm512_or_si512(_mm512_and_si512(lo2, mf), _mm512_and_si512(m3, hi));
                qx[2] = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(lo1, 4), mf), _mm512_and_si512(m3, _mm512_slli_epi16(hi, 2)));
                qx[3] = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(lo2, 4), mf), _mm512_and_si512(m3, _mm512_srli_epi16(hi, 2)));
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto y = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)q8.y[iy][ibl].qs+ib));
                    auto sum = _mm512_dpbusd_epi32(_mm512_setzero_si512(), qx[0], _mm512_shuffle_epi32(y, _MM_PERM_AAAA));
                    sum = _mm512_dpbusd_epi32(sum, qx[1], _mm512_shuffle_epi32(y, _MM_PERM_BBBB));
                    sum = _mm512_dpbusd_epi32(sum, qx[2], _mm512_shuffle_epi32(y, _MM_PERM_CCCC));
                    sum = _mm512_dpbusd_epi32(sum, qx[3], _mm512_shuffle_epi32(y, _MM_PERM_DDDD));
                    isum[iy] = _mm512_add_epi32(isum[iy], _mm512_mullo_epi32(scales, sum));
                }
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                acc[iy] = _mm512_fmadd_ps(_mm512_mul_ps(d4, _mm512_set1_ps(q8.scale(iy, ibl))), _mm512_cvtepi32_ps(isum[iy]), acc[iy]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            auto lo = _mm512_shuffle_f32x4(acc[iy], acc[iy], 0x08);
            auto hi = _mm512_shuffle_f32x4(acc[iy], acc[iy], 0x0d);
            info.store(ix, iy, _mm256_add_ps(_mm512_castps512_ps256(lo), _mm512_castps512_ps256(hi)));
        }
    }
    if (nrc_x8 < nrc_x) {
        DataInfo tail = info;
        tail.s += nrc_x8;
        mul_mat_q6_k_r4_q8_k<nrc_y>(n, (const char *)vx + nrc_x8*bx, bx, tail, nrc_x - nrc_x8);
    }
}
#endif
#endif

#ifdef HAVE_FANCY_SIMD
// NEW-6(a): opt-in 16-column func16 for plain IQ4_XS direct prefill (default OFF).
static inline bool iqk_iq_func16_enabled_kq() {
    static const bool on = []() {
        const char * s = getenv("GGML_IQK_IQ_FUNC16");
        return s != nullptr && s[0] != '\0' && atoi(s) != 0;
    }();
    return on;
}
#endif

#ifdef HAVE_FANCY_SIMD
// Wave9A: Zero-spill L1d-prepared AVX-512 VNNI IQ4_XS kernel (ny=1..8, R_ROWS=1).
// Pre-deinterleaves Q8_K once into L1d (2.92 KB/tok @ K=2560), eliminating 4x cross-lane
// permutex2var_epi64, 4x 512-bit scale shuffles, 4x ZMM vpmulld, and separate accum_mins.
// Live SIMD regs: 15..22 across ny=1..8 (0 spills vs 28..42 in DequantizerIQ4XS).
static inline bool iqk_iq4_xs_zmm_enabled() {
    static const bool on = []() {
        const char * s = getenv("GGML_IQK_IQ4XS_ZMM");
        const bool e = (s == nullptr || s[0] == '\0') ? true : (atoi(s) != 0);
        fprintf(stderr, "[iqk] INFO: GGML_IQK_IQ4XS_ZMM=%d (Wave9A: zero-spill L1d-prepared AVX-512 VNNI IQ4_XS ny=1..8)\n", e ? 1 : 0);
        return e;
    }();
    return on;
}

struct alignas(64) IQ4XSPreparedBlk {
    __m512i y_lo0;        // [sb0_lo, sb1_lo, sb2_lo, sb3_lo]
    __m512i y_hi0;        // [sb0_hi, sb1_hi, sb2_hi, sb3_hi]
    __m512i y_lo1;        // [sb4_lo, sb5_lo, sb6_lo, sb7_lo]
    __m512i y_hi1;        // [sb4_hi, sb5_hi, sb6_hi, sb7_hi]
    __m256i neg128_bsums; // 8 x int32: -128 * (bsums[2b] + bsums[2b+1])
    float   d;
};

static constexpr int IQ4XS_STACK_PREP_MAX = 192;

template <int nrc_y>
static inline void iq4_xs_prepare_q8k(const Q8<nrc_y> & q8, int nb, IQ4XSPreparedBlk * dst) {
    const __m512i p_lo   = _mm512_setr_epi64(0, 1, 4, 5, 8, 9, 12, 13);
    const __m512i p_hi   = _mm512_setr_epi64(2, 3, 6, 7, 10, 11, 14, 15);
    const __m256i m_n128 = _mm256_set1_epi16(-128);
    for (int i = 0; i < nb; ++i) {
        for (int iy = 0; iy < nrc_y; ++iy) {
            auto & p = dst[i * nrc_y + iy];
            const __m512i a0 = q8.load_quants64(iy, i, 0);
            const __m512i a1 = q8.load_quants64(iy, i, 1);
            const __m512i a2 = q8.load_quants64(iy, i, 2);
            const __m512i a3 = q8.load_quants64(iy, i, 3);
            p.y_lo0        = _mm512_permutex2var_epi64(a0, p_lo, a1);
            p.y_hi0        = _mm512_permutex2var_epi64(a0, p_hi, a1);
            p.y_lo1        = _mm512_permutex2var_epi64(a2, p_lo, a3);
            p.y_hi1        = _mm512_permutex2var_epi64(a2, p_hi, a3);
            p.neg128_bsums = _mm256_madd_epi16(q8.load_bsums(iy, i), m_n128);
            p.d            = q8.scale(iy, i);
        }
    }
}

template <int nrc_y>
static inline void iq4_xs_eval_row_prepared(
        const block_iq4_xs * x, int nb, const IQ4XSPreparedBlk * prep,
        const __m512i & lut, const __m512i & m0f, const __m512i & perm_8,
        ScaleIQ4XS & siq4, float * out_vals) {
    const bool prefetch = iqk_kq_prefetch_enabled();
    __m256 acc[nrc_y];
    for (int iy = 0; iy < nrc_y; ++iy) acc[iy] = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
#if defined(__AVX2__) && defined(__SSE__)
        if (prefetch && i + 2 < nb) _mm_prefetch((const char *)(x + i + 2), _MM_HINT_T0);
#endif
        const float dx = GGML_FP16_TO_FP32(x[i].d);
        uint32_t scales_l32;
        std::memcpy(&scales_l32, x[i].scales_l, sizeof(scales_l32));
        const __m256i sc32 = _mm256_cvtepi16_epi32(siq4.make_scales(scales_l32, x[i].scales_h));

        const __m512i q0    = _mm512_loadu_si512((const __m512i *)(x[i].qs +  0));
        const __m512i w0_lo = _mm512_shuffle_epi8(lut, _mm512_and_si512(q0, m0f));
        const __m512i w0_hi = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(q0, 4), m0f));

        const __m512i q1    = _mm512_loadu_si512((const __m512i *)(x[i].qs + 64));
        const __m512i w1_lo = _mm512_shuffle_epi8(lut, _mm512_and_si512(q1, m0f));
        const __m512i w1_hi = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(q1, 4), m0f));

        const IQ4XSPreparedBlk * pb = prep + i * nrc_y;
        for (int iy = 0; iy < nrc_y; ++iy) {
            __m512i p0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w0_lo, pb[iy].y_lo0);
            p0         = _mm512_dpbusd_epi32(p0,                     w0_hi, pb[iy].y_hi0);
            __m512i p1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w1_lo, pb[iy].y_lo1);
            p1         = _mm512_dpbusd_epi32(p1,                     w1_hi, pb[iy].y_hi1);

            const __m512i u   = _mm512_add_epi32(_mm512_unpacklo_epi32(p0, p1), _mm512_unpackhi_epi32(p0, p1));
            const __m512i v   = _mm512_add_epi32(u, _mm512_shuffle_epi32(u, _MM_PERM_ENUM(0x4E)));
            const __m256i sb8 = _mm512_castsi512_si256(_mm512_permutexvar_epi32(perm_8, v));

            const __m256i s_sb8  = _mm256_add_epi32(sb8, pb[iy].neg128_bsums);
            const __m256i scaled = _mm256_mullo_epi32(s_sb8, sc32);
            acc[iy] = _mm256_fmadd_ps(_mm256_set1_ps(dx * pb[iy].d), _mm256_cvtepi32_ps(scaled), acc[iy]);
        }
    }
    for (int iy = 0; iy < nrc_y; ++iy) {
        out_vals[iy] = hsum_float_8(acc[iy]);
    }
}

template <int nrc_y>
static void mul_mat_iq4_xs_q8_K_zmm_fast(int n, const void * vx, size_t bx, const DataInfo & info, int nrc_x) {
    assert(n % QK_K == 0);
    if (nrc_x <= 0) return;
    const int nb = n / QK_K;
    if (nb * nrc_y > IQ4XS_STACK_PREP_MAX) {
        mul_mat_iqX_k_q8_K_AVX512<DequantizerIQ4XS, nrc_y>(n, vx, bx, info, nrc_x);
        return;
    }
    Q8<nrc_y> q8(info);
    alignas(64) IQ4XSPreparedBlk prep[IQ4XS_STACK_PREP_MAX];
    iq4_xs_prepare_q8k<nrc_y>(q8, nb, prep);

    const __m512i lut    = load_iq4nl_values_512();
    const __m512i m0f    = _mm512_set1_epi8(0x0f);
    const __m512i perm_8 = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 0, 0, 0, 0, 0, 0, 0, 0);
    ScaleIQ4XS siq4;

    float vals[nrc_y];
    for (int ix = 0; ix < nrc_x; ++ix) {
        const auto * x = (const block_iq4_xs *)((const char *) vx + (size_t) ix * bx);
        iq4_xs_eval_row_prepared<nrc_y>(x, nb, prep, lut, m0f, perm_8, siq4, vals);
        for (int iy = 0; iy < nrc_y; ++iy) info.store(ix, iy, vals[iy]);
    }
}
#endif

template <typename Dequantizer> void set_functions(std::array<mul_mat_t, IQK_MAX_NY>& funcs) {
#ifdef HAVE_FANCY_SIMD
    if constexpr (std::is_same_v<Dequantizer, DequantizerIQ4XS>) {
        if (iqk_iq4_xs_zmm_enabled()) {
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_iq4_xs_q8_K_zmm_fast, funcs)
        } else {
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_iqX_k_q8_K_AVX512, Dequantizer, funcs)
        }
    } else {
        IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_K_q8_K_AVX512, Dequantizer, funcs)
        funcs[0] = mul_mat_qX_K_q8_K_AVX512_1<Dequantizer>;
    }
#else
    if constexpr (std::is_same_v<Dequantizer, DequantizerQ2K> ||
                  std::is_same_v<Dequantizer, DequantizerQ3K> ||
                  std::is_same_v<Dequantizer, DequantizerQ6K>) {
        IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qY_K_q8_K_T, Dequantizer, funcs)
    } else {
        IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_K_q8_K_T, Dequantizer, funcs)
    }
#endif
}

// The HAVE_FANCY_SIMD should only be #if defined(__AVX512_VNNI__ && defined(__AVX512VL__)
template <int nrc_y>
static void mul_mat_q8_k_r8_q8_k(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%8 == 0);
    Q8<nrc_y, block_q8_K> q8(info);
#ifndef HAVE_VNNI256
    auto m1 = _mm256_set1_epi16(1);
#endif
    int nbl = n / QK_K;
    __m256  acc[nrc_y] = {};
    __m256i isum[nrc_y] = {};
    __m256i qx[4];
    for (int ix = 0; ix < nrc_x; ix += 8) {
        const block_q8_k_r8 * iq8 = (const block_q8_k_r8 *)((const char *)vx + (ix+0)*bx);
        for (int ibl = 0; ibl < nbl; ++ibl) { // Block of 256
            auto d4 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq8[ibl].d));
            for (int ib = 0; ib < QK_K/16; ++ib) {
                qx[0] = _mm256_loadu_si256((const __m256i *)iq8[ibl].qs+4*ib+0);
                qx[1] = _mm256_loadu_si256((const __m256i *)iq8[ibl].qs+4*ib+1);
                qx[2] = _mm256_loadu_si256((const __m256i *)iq8[ibl].qs+4*ib+2);
                qx[3] = _mm256_loadu_si256((const __m256i *)iq8[ibl].qs+4*ib+3);
                auto s0 = _mm256_sign_epi8(qx[0], qx[0]);
                auto s1 = _mm256_sign_epi8(qx[1], qx[1]);
                auto s2 = _mm256_sign_epi8(qx[2], qx[2]);
                auto s3 = _mm256_sign_epi8(qx[3], qx[3]);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto y128 = _mm_loadu_si128((const __m128i*)q8.y[iy][ibl].qs+ib);
                    auto y = MM256_SET_M128I(y128, y128);
#ifdef HAVE_VNNI256
                    isum[iy] = _mm256_dpbusd_epi32(isum[iy], s0, _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0x00), qx[0]));
                    isum[iy] = _mm256_dpbusd_epi32(isum[iy], s1, _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0x55), qx[1]));
                    isum[iy] = _mm256_dpbusd_epi32(isum[iy], s2, _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0xaa), qx[2]));
                    isum[iy] = _mm256_dpbusd_epi32(isum[iy], s3, _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0xff), qx[3]));
#else
                    auto sumi1 = _mm256_madd_epi16(m1, _mm256_maddubs_epi16(s0, _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0x00), qx[0])));
                    auto sumi2 = _mm256_madd_epi16(m1, _mm256_maddubs_epi16(s1, _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0x55), qx[1])));
                    auto sumi3 = _mm256_madd_epi16(m1, _mm256_maddubs_epi16(s2, _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0xaa), qx[2])));
                    auto sumi4 = _mm256_madd_epi16(m1, _mm256_maddubs_epi16(s3, _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0xff), qx[3])));
                    isum[iy] = _mm256_add_epi32(isum[iy], _mm256_add_epi32(sumi1, sumi2));
                    isum[iy] = _mm256_add_epi32(isum[iy], _mm256_add_epi32(sumi3, sumi4));
#endif
                }
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto d4y = _mm256_mul_ps(d4, _mm256_set1_ps(q8.scale(iy, ibl)));
                acc[iy] = _mm256_fmadd_ps(d4y, _mm256_cvtepi32_ps(isum[iy]), acc[iy]);
                isum[iy] = _mm256_setzero_si256();
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, acc[iy]);
            acc[iy] = _mm256_setzero_ps();
        }
    }
}

#ifdef HAVE_FANCY_SIMD
template <int nrc_y>
static void mul_mat_q8_k_r16_q8_k(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%16 == 0);
    Q8<nrc_y, block_q8_K> q8(info);
    int nbl = n / QK_K;
    __m512  acc[nrc_y] = {};
    __m512i isum[nrc_y] = {};
    __m512i qx[4];
    for (int ix = 0; ix < nrc_x; ix += 16) {
        const block_q8_k_r16 * iq16 = (const block_q8_k_r16 *)((const char *)vx + ix*bx);
        for (int ibl = 0; ibl < nbl; ++ibl) { // Block of 256
            auto d4 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)iq16[ibl].d));
            for (int ib = 0; ib < QK_K/16; ++ib) {
                qx[0] = _mm512_loadu_si512((const __m512i *)iq16[ibl].qs+4*ib+0);
                qx[1] = _mm512_loadu_si512((const __m512i *)iq16[ibl].qs+4*ib+1);
                qx[2] = _mm512_loadu_si512((const __m512i *)iq16[ibl].qs+4*ib+2);
                qx[3] = _mm512_loadu_si512((const __m512i *)iq16[ibl].qs+4*ib+3);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto y128 = _mm_loadu_si128((const __m128i*)q8.y[iy][ibl].qs+ib);
                    auto y256 = MM256_SET_M128I(y128, y128);
                    auto y = _mm512_inserti32x8(_mm512_castsi256_si512(y256), y256, 1);
                    isum[iy] = _mm512_dpbusd_epi32(isum[iy], qx[0], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0x00)));
                    isum[iy] = _mm512_dpbusd_epi32(isum[iy], qx[1], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0x55)));
                    isum[iy] = _mm512_dpbusd_epi32(isum[iy], qx[2], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0xaa)));
                    isum[iy] = _mm512_dpbusd_epi32(isum[iy], qx[3], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0xff)));
                }
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                const auto d4y  = _mm512_mul_ps(d4, _mm512_set1_ps(q8.scale(iy, ibl)));
                const auto corr = _mm512_set1_epi32(-128 * iqk_block_q8_K_isum(q8.y[iy][ibl]));
                acc[iy] = _mm512_fmadd_ps(d4y, _mm512_cvtepi32_ps(_mm512_add_epi32(isum[iy], corr)), acc[iy]);
                isum[iy] = _mm512_setzero_si512();
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, acc[iy]);
            acc[iy] = _mm512_setzero_ps();
        }
    }
}
// OPT-65: same arithmetic (and op order) as mul_mat_q8_k_r16_q8_k -> bit-identical output, but the
// four per-row y operands are vpbroadcastd-from-memory instead of xmm load + 2 inserts + 4 vpshufd.
// Removes 6 shuffle-port uops per 4 vpdpbusd; 1.15-1.24x standalone (Zen5, ny 16..512, K 2048..10240).
template <int nrc_y>
static void mul_mat_q8_k_r16_q8_k_bcast(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%16 == 0);
    Q8<nrc_y, block_q8_K> q8(info);
    int nbl = n / QK_K;
    __m512  acc[nrc_y] = {};
    __m512i isum[nrc_y] = {};
    __m512i qx[4];
    for (int ix = 0; ix < nrc_x; ix += 16) {
        const block_q8_k_r16 * iq16 = (const block_q8_k_r16 *)((const char *)vx + ix*bx);
        for (int ibl = 0; ibl < nbl; ++ibl) { // Block of 256
            auto d4 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)iq16[ibl].d));
            for (int ib = 0; ib < QK_K/16; ++ib) {
                qx[0] = _mm512_loadu_si512((const __m512i *)iq16[ibl].qs+4*ib+0);
                qx[1] = _mm512_loadu_si512((const __m512i *)iq16[ibl].qs+4*ib+1);
                qx[2] = _mm512_loadu_si512((const __m512i *)iq16[ibl].qs+4*ib+2);
                qx[3] = _mm512_loadu_si512((const __m512i *)iq16[ibl].qs+4*ib+3);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    const int8_t * yq = q8.y[iy][ibl].qs + 16*ib;
                    int32_t y0, y1, y2, y3;
                    std::memcpy(&y0, yq +  0, 4);
                    std::memcpy(&y1, yq +  4, 4);
                    std::memcpy(&y2, yq +  8, 4);
                    std::memcpy(&y3, yq + 12, 4);
                    isum[iy] = _mm512_dpbusd_epi32(isum[iy], qx[0], _mm512_set1_epi32(y0));
                    isum[iy] = _mm512_dpbusd_epi32(isum[iy], qx[1], _mm512_set1_epi32(y1));
                    isum[iy] = _mm512_dpbusd_epi32(isum[iy], qx[2], _mm512_set1_epi32(y2));
                    isum[iy] = _mm512_dpbusd_epi32(isum[iy], qx[3], _mm512_set1_epi32(y3));
                }
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                const auto d4y  = _mm512_mul_ps(d4, _mm512_set1_ps(q8.scale(iy, ibl)));
                const auto corr = _mm512_set1_epi32(-128 * iqk_block_q8_K_isum(q8.y[iy][ibl]));
                acc[iy] = _mm512_fmadd_ps(d4y, _mm512_cvtepi32_ps(_mm512_add_epi32(isum[iy], corr)), acc[iy]);
                isum[iy] = _mm512_setzero_si512();
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, acc[iy]);
            acc[iy] = _mm512_setzero_ps();
        }
    }
}
#endif

template <int nrc_y>
static void mul_mat_q8_KV_q8_KV(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%4 == 0);
    GGML_ASSERT(n%32 == 0);
    __m256i qx[4];
#ifndef HAVE_FANCY_SIMD
    __m256i sx[4];
    auto m1 = _mm256_set1_epi16(1);
#endif
    __m256i acc[nrc_y] = {};
    float dy[nrc_y];
#ifdef HAVE_FANCY_SIMD
    int32_t sy[nrc_y];
#endif
    const int8_t * q8y[nrc_y];
    for (int iy = 0; iy < nrc_y; ++iy) {
        auto dptr = (const float *)info.src1_row(iy);
        dy[iy] = dptr[0];
#ifdef HAVE_FANCY_SIMD
        auto iptr = (const int32_t *)(dptr + 1);
        sy[iy] = -127*iptr[0];
#endif
        q8y[iy] = (const int8_t *)(dptr + 2);
    }
    const int8_t * q8x[4];
    float dx[4];
    for (int ix = 0; ix < nrc_x; ix += 4) {
        for (int kx = 0; kx < 4; ++kx) {
            auto dptr = (const float *)((const char *)vx + (ix+kx)*bx);
            dx[kx] = dptr[0];
            q8x[kx] = (const int8_t *)(dptr + 2);
        }
        for (int i = 0; i < n/32; ++i) {
            for (int kx = 0; kx < 4; ++kx) qx[kx] = _mm256_loadu_si256((const __m256i *)q8x[kx] + i);
            auto t0 = _mm256_unpacklo_epi32(qx[0], qx[1]);
            auto t1 = _mm256_unpacklo_epi32(qx[2], qx[3]);
            auto t2 = _mm256_unpackhi_epi32(qx[0], qx[1]);
            auto t3 = _mm256_unpackhi_epi32(qx[2], qx[3]);
#ifdef HAVE_FANCY_SIMD
            qx[0] = _mm256_add_epi8(_mm256_unpacklo_epi64(t0, t1), _mm256_set1_epi8(127));
            qx[1] = _mm256_add_epi8(_mm256_unpackhi_epi64(t0, t1), _mm256_set1_epi8(127));
            qx[2] = _mm256_add_epi8(_mm256_unpacklo_epi64(t2, t3), _mm256_set1_epi8(127));
            qx[3] = _mm256_add_epi8(_mm256_unpackhi_epi64(t2, t3), _mm256_set1_epi8(127));
#else
            qx[0] = _mm256_unpacklo_epi64(t0, t1); sx[0] = _mm256_sign_epi8(qx[0], qx[0]);
            qx[1] = _mm256_unpackhi_epi64(t0, t1); sx[1] = _mm256_sign_epi8(qx[1], qx[1]);
            qx[2] = _mm256_unpacklo_epi64(t2, t3); sx[2] = _mm256_sign_epi8(qx[2], qx[2]);
            qx[3] = _mm256_unpackhi_epi64(t2, t3); sx[3] = _mm256_sign_epi8(qx[3], qx[3]);
#endif
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto y = _mm256_loadu_si256((const __m256i *)q8y[iy] + i);
#ifdef HAVE_FANCY_SIMD
                acc[iy] = _mm256_dpbusd_epi32(acc[iy], qx[0], _mm256_shuffle_epi32(y, 0x00));
                acc[iy] = _mm256_dpbusd_epi32(acc[iy], qx[1], _mm256_shuffle_epi32(y, 0x55));
                acc[iy] = _mm256_dpbusd_epi32(acc[iy], qx[2], _mm256_shuffle_epi32(y, 0xaa));
                acc[iy] = _mm256_dpbusd_epi32(acc[iy], qx[3], _mm256_shuffle_epi32(y, 0xff));
#else
                auto dot1 = _mm256_maddubs_epi16(sx[0], _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0x00), qx[0]));
                auto dot2 = _mm256_maddubs_epi16(sx[1], _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0x55), qx[1]));
                auto dot3 = _mm256_maddubs_epi16(sx[2], _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0xaa), qx[2]));
                auto dot4 = _mm256_maddubs_epi16(sx[3], _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0xff), qx[3]));
                auto dot12 = _mm256_add_epi32(_mm256_madd_epi16(m1, dot1), _mm256_madd_epi16(m1, dot2));
                auto dot34 = _mm256_add_epi32(_mm256_madd_epi16(m1, dot3), _mm256_madd_epi16(m1, dot4));
                acc[iy] = _mm256_add_epi32(acc[iy], _mm256_add_epi32(dot12, dot34));
#endif
            }
        }
        auto scales_x = _mm_loadu_ps(dx);
        for (int iy = 0; iy < nrc_y; ++iy) {
            auto sumi = _mm_add_epi32(_mm256_castsi256_si128(acc[iy]), _mm256_extracti128_si256(acc[iy], 1));
#ifdef HAVE_FANCY_SIMD
            sumi = _mm_add_epi32(sumi, _mm_set1_epi32(sy[iy]));
#endif
            auto scale = _mm_mul_ps(scales_x, _mm_set1_ps(dy[iy]));
            info.store(ix, iy, _mm_mul_ps(scale, _mm_cvtepi32_ps(sumi)));
            acc[iy] = _mm256_setzero_si256();
        }
    }
}

// The HAVE_FANCY_SIMD should only be #if defined(__AVX512_VNNI__ && defined(__AVX512VL__)
template <int nrc_y>
static void mul_mat_q8_KV_r8_q8_KV(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(n%32 == 0);
    GGML_ASSERT(nrc_x%8 == 0);
#ifndef HAVE_FANCY_SIMD
    auto m1 = _mm256_set1_epi16(1);
#endif
    int nb = n / 16;
    __m256i acc[nrc_y] = {};
    __m256i qx[4];
    float dy[nrc_y];
#ifdef HAVE_FANCY_SIMD
    float sy[nrc_y];
#endif
    const int8_t * q8y[nrc_y];
    for (int iy = 0; iy < nrc_y; ++iy) {
        auto dptr = (const float *)info.src1_row(iy);
        dy[iy] = dptr[0];
#ifdef HAVE_FANCY_SIMD
        auto iptr = (const int32_t *)(dptr + 1);
        sy[iy] = -127*iptr[0];
#endif
        q8y[iy] = (const int8_t *)(dptr + 2);
    }
    for (int ix = 0; ix < nrc_x; ix += 8) {
        auto dptr = (const float *)((const char *)vx + ix*bx);
        auto dx = _mm256_loadu_ps(dptr);
        auto q8x = (const int8_t *)(dptr + 8);
        for (int ib = 0; ib < nb; ++ib) { // Blocks of 16 for 8 interleaved rows
            qx[0] = _mm256_loadu_si256((const __m256i *)q8x+4*ib+0);
            qx[1] = _mm256_loadu_si256((const __m256i *)q8x+4*ib+1);
            qx[2] = _mm256_loadu_si256((const __m256i *)q8x+4*ib+2);
            qx[3] = _mm256_loadu_si256((const __m256i *)q8x+4*ib+3);
#ifndef HAVE_FANCY_SIMD
            auto s0 = _mm256_sign_epi8(qx[0], qx[0]);
            auto s1 = _mm256_sign_epi8(qx[1], qx[1]);
            auto s2 = _mm256_sign_epi8(qx[2], qx[2]);
            auto s3 = _mm256_sign_epi8(qx[3], qx[3]);
#else
            qx[0] = _mm256_add_epi8(qx[0], _mm256_set1_epi8(127));
            qx[1] = _mm256_add_epi8(qx[1], _mm256_set1_epi8(127));
            qx[2] = _mm256_add_epi8(qx[2], _mm256_set1_epi8(127));
            qx[3] = _mm256_add_epi8(qx[3], _mm256_set1_epi8(127));
#endif
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto y128 = _mm_loadu_si128((const __m128i*)q8y[iy]+ib);
                auto y = MM256_SET_M128I(y128, y128);
#ifdef HAVE_FANCY_SIMD
                acc[iy] = _mm256_dpbusd_epi32(acc[iy], qx[0], _mm256_shuffle_epi32(y, 0x00));
                acc[iy] = _mm256_dpbusd_epi32(acc[iy], qx[1], _mm256_shuffle_epi32(y, 0x55));
                acc[iy] = _mm256_dpbusd_epi32(acc[iy], qx[2], _mm256_shuffle_epi32(y, 0xaa));
                acc[iy] = _mm256_dpbusd_epi32(acc[iy], qx[3], _mm256_shuffle_epi32(y, 0xff));
#else
                auto sumi1 = _mm256_maddubs_epi16(s0, _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0x00), qx[0]));
                auto sumi2 = _mm256_maddubs_epi16(s1, _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0x55), qx[1]));
                auto sumi3 = _mm256_maddubs_epi16(s2, _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0xaa), qx[2]));
                auto sumi4 = _mm256_maddubs_epi16(s3, _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0xff), qx[3]));
                auto sumi12 = _mm256_add_epi32(_mm256_madd_epi16(m1, sumi1), _mm256_madd_epi16(m1, sumi2));
                auto sumi34 = _mm256_add_epi32(_mm256_madd_epi16(m1, sumi3), _mm256_madd_epi16(m1, sumi4));
                acc[iy] = _mm256_add_epi32(acc[iy], _mm256_add_epi32(sumi12, sumi34));
#endif
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            auto scale = _mm256_mul_ps(dx, _mm256_set1_ps(dy[iy]));
#ifdef HAVE_FANCY_SIMD
            acc[iy] = _mm256_add_epi32(acc[iy], _mm256_set1_epi32(sy[iy]));
#endif
            info.store(ix, iy, _mm256_mul_ps(scale, _mm256_cvtepi32_ps(acc[iy])));
            acc[iy] = _mm256_setzero_si256();
        }
    }
}

typedef struct {
    ggml_half d[16];
    int8_t qs[8*QK8_1];
} block_q8_1_r8;

void iqk_convert_q2_k_q8_k_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
#ifdef HAVE_FANCY_SIMD
    constexpr int k_nr = 16;
    using block_q8_k_r = block_q8_k_r16;
#else
    constexpr int k_nr = 8;
    using block_q8_k_r = block_q8_k_r8;
#endif
    GGML_ASSERT(n%QK_K == 0);
    GGML_ASSERT(nrc_x%k_nr == 0);

    int nb = n/QK_K;

    const block_q2_K * x8[k_nr];

    block_q8_k_r * y = (block_q8_k_r *)vy;

    float    f_values[QK_K];
    uint32_t block[8];

    __m256i xv[4];

    auto ml = _mm256_set1_epi8(0x03);
    auto sign_bit = _mm256_set1_ps(-0.0f);
    auto perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    for (int ix = 0; ix < nrc_x; ix += k_nr) {
        for (int k = 0; k < k_nr; ++k) x8[k] = (const block_q2_K *)((const char *)vx + (ix + k)*bx);
        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < k_nr; ++k) {
                auto vd = _mm256_set1_ps(GGML_FP16_TO_FP32(x8[k][i].d));
                auto vm = _mm256_mul_ps(_mm256_set1_ps(GGML_FP16_TO_FP32(x8[k][i].dmin)), _mm256_set1_ps(-1.f));
                auto block_max = _mm256_setzero_ps();
                for (int i128 = 0; i128 < 2; ++i128) {
                    auto bits = _mm256_loadu_si256((const __m256i *)x8[k][i].qs+i128);
                    xv[0] = _mm256_and_si256(bits, ml);
                    xv[1] = _mm256_and_si256(_mm256_srli_epi16(bits, 2), ml);
                    xv[2] = _mm256_and_si256(_mm256_srli_epi16(bits, 4), ml);
                    xv[3] = _mm256_and_si256(_mm256_srli_epi16(bits, 6), ml);
                    for (int l = 0; l < 4; ++l) {
                        auto q1 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(xv[l]));
                        auto q2 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(xv[l], 1));
                        q1 = _mm256_mullo_epi16(q1, _mm256_set1_epi16(x8[k][i].scales[8*i128 + 2*l + 0] & 0xf));
                        q2 = _mm256_mullo_epi16(q2, _mm256_set1_epi16(x8[k][i].scales[8*i128 + 2*l + 1] & 0xf));
                        auto m1 = _mm256_mul_ps(vm, _mm256_set1_ps(x8[k][i].scales[8*i128 + 2*l + 0] >> 4));
                        auto m2 = _mm256_mul_ps(vm, _mm256_set1_ps(x8[k][i].scales[8*i128 + 2*l + 1] >> 4));
                        auto v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(q1))), vd, m1);
                        auto v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(q1, 1))), vd, m1);
                        auto v2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(q2))), vd, m2);
                        auto v3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(q2, 1))), vd, m2);
                        auto max = _mm256_max_ps(_mm256_max_ps(_mm256_andnot_ps(sign_bit, v0), _mm256_andnot_ps(sign_bit, v1)),
                                                 _mm256_max_ps(_mm256_andnot_ps(sign_bit, v2), _mm256_andnot_ps(sign_bit, v3)));
                        block_max = _mm256_max_ps(block_max, max);
                        _mm256_storeu_ps(f_values + 128*i128 + 32*l +  0, v0);
                        _mm256_storeu_ps(f_values + 128*i128 + 32*l +  8, v1);
                        _mm256_storeu_ps(f_values + 128*i128 + 32*l + 16, v2);
                        _mm256_storeu_ps(f_values + 128*i128 + 32*l + 24, v3);
                    }
                }
                auto max4 = _mm_max_ps(_mm256_extractf128_ps(block_max, 1), _mm256_castps256_ps128(block_max));
                max4 = _mm_max_ps(max4, _mm_movehl_ps(max4, max4));
                max4 = _mm_max_ss(max4, _mm_movehdup_ps(max4));
                float d = _mm_cvtss_f32(max4)/127.f;
                auto id = _mm256_set1_ps(d != 0.0f ? 1/d : 0.0f);
                y[i].d[k] = GGML_FP32_TO_FP16(d);
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    auto v0 = _mm256_loadu_ps(f_values + 32*ib32 +  0);
                    auto v1 = _mm256_loadu_ps(f_values + 32*ib32 +  8);
                    auto v2 = _mm256_loadu_ps(f_values + 32*ib32 + 16);
                    auto v3 = _mm256_loadu_ps(f_values + 32*ib32 + 24);
                    auto i0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v0, id), _MM_ROUND_NEAREST));
                    auto i1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v1, id), _MM_ROUND_NEAREST));
                    auto i2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v2, id), _MM_ROUND_NEAREST));
                    auto i3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v3, id), _MM_ROUND_NEAREST));
                    i0 = _mm256_packs_epi32(i0, i1);
                    i2 = _mm256_packs_epi32(i2, i3);
                    i0 = _mm256_packs_epi16(i0, i2);
                    i0 = _mm256_permutevar8x32_epi32(i0, perm);

                    _mm256_storeu_si256((__m256i *)block, i0);
                    auto q8 = (uint32_t *)y[i].qs + 8*k_nr*ib32;
                    for (int l = 0; l < 8; ++l) {
                        q8[k_nr*l + k] = block[l];
                    }
                }
            }
#ifdef HAVE_FANCY_SIMD
            for (int l = 0; l < 64; ++l) {
                auto v = _mm512_xor_si512(_mm512_loadu_si512((const __m512i *)y[i].qs + l), _mm512_set1_epi8(-128));
                _mm512_storeu_si512((__m512i *)y[i].qs + l, v);
            }
#endif
        }
        y += nb;
    }
}

void iqk_convert_q4_k_q8_1_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%QK_K == 0);
    GGML_ASSERT(nrc_x%8 == 0);

    int nb = n/QK_K;

    const block_q4_K * x8[8];

    block_q8_1_r8 * y = (block_q8_1_r8 *)vy;

    ggml_half dh[16];
    uint16_t all_ls[128];

    uint32_t utmp[4];
    const uint8_t * u8 = (const uint8_t *)utmp;
#ifndef HAVE_FANCY_SIMD
    uint32_t block[8];
#else
    const __m512i transpose = _mm512_setr_epi64(0, 1, 4, 5, 2, 3, 6, 7);
#endif

    for (int ix = 0; ix < nrc_x; ix += 8) {
        for (int k = 0; k < 8; ++k) x8[k] = (const block_q4_K *)((const char *)vx + (ix + k)*bx);
        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 8; ++k) {
                dh[k+0] = x8[k][i].d;
                dh[k+8] = x8[k][i].dmin;
                make_q4_scales(x8[k][i].scales, utmp);
                for (int ib64 = 0; ib64 < 4; ++ib64) {
                    all_ls[8*(2*ib64 + 0) + k     ] = u8[2*ib64+0];
                    all_ls[8*(2*ib64 + 1) + k     ] = u8[2*ib64+1];
                    all_ls[8*(2*ib64 + 0) + k + 64] = u8[2*ib64+8];
                    all_ls[8*(2*ib64 + 1) + k + 64] = u8[2*ib64+9];
                }
            }
#ifdef HAVE_FANCY_SIMD
            for (int ib64 = 0; ib64 < 4; ++ib64) {
                __m512i values[2][4];
                for (int k = 0; k < 4; ++k) {
                    auto bits0 = _mm256_loadu_si256((const __m256i *)x8[k+0][i].qs + ib64);
                    auto bits4 = _mm256_loadu_si256((const __m256i *)x8[k+4][i].qs + ib64);
                    auto low0  = _mm256_and_si256(bits0, _mm256_set1_epi8(0xf));
                    auto low4  = _mm256_and_si256(bits4, _mm256_set1_epi8(0xf));
                    auto high0 = _mm256_and_si256(_mm256_srli_epi16(bits0, 4), _mm256_set1_epi8(0xf));
                    auto high4 = _mm256_and_si256(_mm256_srli_epi16(bits4, 4), _mm256_set1_epi8(0xf));
                    values[0][k] = _mm512_inserti32x8(_mm512_castsi256_si512(low0),  low4,  1);
                    values[1][k] = _mm512_inserti32x8(_mm512_castsi256_si512(high0), high4, 1);
                }
                for (int j = 0; j < 2; ++j) {
                    auto t0 = _mm512_unpacklo_epi32(values[j][0], values[j][1]);
                    auto t1 = _mm512_unpacklo_epi32(values[j][2], values[j][3]);
                    auto t2 = _mm512_unpackhi_epi32(values[j][0], values[j][1]);
                    auto t3 = _mm512_unpackhi_epi32(values[j][2], values[j][3]);
                    values[j][0] = _mm512_unpacklo_epi64(t0, t1);
                    values[j][1] = _mm512_unpackhi_epi64(t0, t1);
                    values[j][2] = _mm512_unpacklo_epi64(t2, t3);
                    values[j][3] = _mm512_unpackhi_epi64(t2, t3);
                    auto q8 = (uint32_t *)y[2*ib64+j].qs;
                    for (int l = 0; l < 4; ++l) {
                        auto v = _mm512_permutexvar_epi64(transpose, values[j][l]);
                        _mm256_storeu_si256((__m256i *)(q8 + 8*(l+0)), _mm512_castsi512_si256(v));
                        _mm256_storeu_si256((__m256i *)(q8 + 8*(l+4)), _mm512_extracti64x4_epi64(v, 1));
                    }
                }
            }
#else
            for (int k = 0; k < 8; ++k) {
                auto qs = x8[k][i].qs;
                for (int ib64 = 0; ib64 < 4; ++ib64) {
                    auto bits = _mm256_loadu_si256((const __m256i *)qs+ib64);
                    auto values1 = _mm256_and_si256(bits, _mm256_set1_epi8(0xf));
                    auto values2 = _mm256_and_si256(_mm256_srli_epi16(bits, 4), _mm256_set1_epi8(0xf));
                    _mm256_storeu_si256((__m256i *)block, values1);
                    auto q8 = (uint32_t *)y[2*ib64+0].qs;
                    for (int l = 0; l < 4; ++l) {
                        q8[8*l + k +  0] = block[l + 0];
                        q8[8*l + k + 32] = block[l + 4];
                    }
                    _mm256_storeu_si256((__m256i *)block, values2);
                    q8 = (uint32_t *)y[2*ib64+1].qs;
                    for (int l = 0; l < 4; ++l) {
                        q8[8*l + k +  0] = block[l + 0];
                        q8[8*l + k + 32] = block[l + 4];
                    }
                }
            }
#endif
            auto vd = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)dh+0));
            auto vm = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)dh+1));
            vm = _mm256_mul_ps(_mm256_set1_ps(-1.f), vm);
            for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
                auto iscales16 = _mm_loadu_si128((const __m128i *)all_ls + ib32);
                auto iscales32 = _mm256_cvtepi16_epi32(iscales16);
                auto scales = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(iscales32));
                _mm_storeu_si128((__m128i *)y[ib32].d+0, _mm256_cvtps_ph(scales, _MM_FROUND_TO_NEAREST_INT));
                iscales16 = _mm_loadu_si128((const __m128i *)all_ls + ib32 + 8);
                iscales32 = _mm256_cvtepi16_epi32(iscales16);
                scales = _mm256_mul_ps(vm, _mm256_cvtepi32_ps(iscales32));
                _mm_storeu_si128((__m128i *)y[ib32].d+1, _mm256_cvtps_ph(scales, _MM_FROUND_TO_NEAREST_INT));
            }
            y += QK_K/32;
        }
    }
}

void iqk_convert_q5_k_q8_1_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%QK_K == 0);
    GGML_ASSERT(nrc_x%8 == 0);

    int nb = n/QK_K;

    const block_q5_K * x8[8];

    block_q8_1_r8 * y = (block_q8_1_r8 *)vy;

    ggml_half dh[16];
    uint16_t all_ls[128];

    uint32_t utmp[4];
    const uint8_t * u8 = (const uint8_t *)utmp;
    uint32_t block[8];

    for (int ix = 0; ix < nrc_x; ix += 8) {
        for (int k = 0; k < 8; ++k) x8[k] = (const block_q5_K *)((const char *)vx + (ix + k)*bx);
        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 8; ++k) {
                dh[k+0] = x8[k][i].d;
                dh[k+8] = x8[k][i].dmin;
                make_q4_scales(x8[k][i].scales, utmp);
                auto qs  = x8[k][i].qs;
                auto hbits = _mm256_loadu_si256((const __m256i *)x8[k][i].qh);
                for (int ib64 = 0; ib64 < 4; ++ib64) {
                    all_ls[8*(2*ib64 + 0) + k     ] = u8[2*ib64+0];
                    all_ls[8*(2*ib64 + 1) + k     ] = u8[2*ib64+1];
                    all_ls[8*(2*ib64 + 0) + k + 64] = u8[2*ib64+8];
                    all_ls[8*(2*ib64 + 1) + k + 64] = u8[2*ib64+9];
                    auto bits = _mm256_loadu_si256((const __m256i *)qs+ib64);
                    auto values1 = _mm256_and_si256(bits, _mm256_set1_epi8(0xf));
                    auto values2 = _mm256_and_si256(_mm256_srli_epi16(bits, 4), _mm256_set1_epi8(0xf));
                    values1 = _mm256_or_si256(values1, _mm256_and_si256(_mm256_set1_epi8(0x10), _mm256_slli_epi16(hbits, 4)));
                    values2 = _mm256_or_si256(values2, _mm256_and_si256(_mm256_set1_epi8(0x10), _mm256_slli_epi16(hbits, 3)));
                    hbits = _mm256_srli_epi16(hbits, 2);
                    _mm256_storeu_si256((__m256i *)block, values1);
                    auto q8 = (uint32_t *)y[2*ib64+0].qs;
                    for (int l = 0; l < 4; ++l) {
                        q8[8*l + k +  0] = block[l + 0];
                        q8[8*l + k + 32] = block[l + 4];
                    }
                    _mm256_storeu_si256((__m256i *)block, values2);
                    q8 = (uint32_t *)y[2*ib64+1].qs;
                    for (int l = 0; l < 4; ++l) {
                        q8[8*l + k +  0] = block[l + 0];
                        q8[8*l + k + 32] = block[l + 4];
                    }
                }
            }
            auto vd = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)dh+0));
            auto vm = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)dh+1));
            vm = _mm256_mul_ps(_mm256_set1_ps(-1.f), vm);
            for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
                auto iscales16 = _mm_loadu_si128((const __m128i *)all_ls + ib32);
                auto iscales32 = _mm256_cvtepi16_epi32(iscales16);
                auto scales = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(iscales32));
                _mm_storeu_si128((__m128i *)y[ib32].d+0, _mm256_cvtps_ph(scales, _MM_FROUND_TO_NEAREST_INT));
                iscales16 = _mm_loadu_si128((const __m128i *)all_ls + ib32 + 8);
                iscales32 = _mm256_cvtepi16_epi32(iscales16);
                scales = _mm256_mul_ps(vm, _mm256_cvtepi32_ps(iscales32));
                _mm_storeu_si128((__m128i *)y[ib32].d+1, _mm256_cvtps_ph(scales, _MM_FROUND_TO_NEAREST_INT));
            }
            y += QK_K/32;
        }
    }
}

void iqk_convert_q6_k_q8_0_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%QK_K == 0);
    GGML_ASSERT(nrc_x%8 == 0);

    int nb = n/QK_K;

    const block_q6_K * x8[8];

    block_q8_0_r8 * y = (block_q8_0_r8 *)vy;

    float all_s[64];
    uint32_t block[8];
    __m256i values[8];

    auto ml  = _mm256_set1_epi8(0x0f);
    auto mh  = _mm256_set1_epi8(0x30);

    for (int ix = 0; ix < nrc_x; ix += 8) {
        for (int k = 0; k < 8; ++k) x8[k] = (const block_q6_K *)((const char *)vx + (ix + k)*bx);
        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 8; ++k) {
                float d = GGML_FP16_TO_FP32(x8[k][i].d);
                auto ql = x8[k][i].ql;
                auto qh = x8[k][i].qh;
                for (int i128 = 0; i128 < 2; ++i128) {
                    auto lbits1 = _mm256_loadu_si256((const __m256i *)ql + 2*i128 + 0);
                    auto lbits2 = _mm256_loadu_si256((const __m256i *)ql + 2*i128 + 1);
                    auto hbits  = _mm256_loadu_si256((const __m256i *)qh + i128);
                    values[4*i128+0] = _mm256_or_si256(_mm256_and_si256(lbits1, ml), _mm256_and_si256(_mm256_slli_epi16(hbits, 4), mh));
                    values[4*i128+1] = _mm256_or_si256(_mm256_and_si256(lbits2, ml), _mm256_and_si256(_mm256_slli_epi16(hbits, 2), mh));
                    values[4*i128+2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lbits1, 4), ml), _mm256_and_si256(hbits, mh));
                    values[4*i128+3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lbits2, 4), ml), _mm256_and_si256(_mm256_srli_epi16(hbits, 2), mh));
                }
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    // We have two blocks of 16 with different scales
                    // We multiply the quants with the scales, find the max value, and convert to 8-bit quants with a single block scale.
                    auto q8 = _mm256_add_epi8(values[ib32], _mm256_set1_epi8(-32));
                    auto q16_l = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(q8));
                    auto q16_h = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(q8, 1));
                    q16_l = _mm256_mullo_epi16(q16_l, _mm256_set1_epi16(x8[k][i].scales[2*ib32+0]));
                    q16_h = _mm256_mullo_epi16(q16_h, _mm256_set1_epi16(x8[k][i].scales[2*ib32+1]));
                    auto abs_q16_l = _mm256_sign_epi16(q16_l, q16_l);
                    auto abs_q16_h = _mm256_sign_epi16(q16_h, q16_h);
                    auto max_q16 = _mm256_max_epi16(abs_q16_l, abs_q16_h);
                    auto max_q32 = _mm256_cvtepi16_epi32(_mm_max_epi16(_mm256_castsi256_si128(max_q16), _mm256_extracti128_si256(max_q16, 1)));
                    auto imax4 = _mm_max_epi32(_mm256_castsi256_si128(max_q32), _mm256_extracti128_si256(max_q32, 1));
                    auto max4  = _mm_cvtepi32_ps(imax4);
                    max4 = _mm_max_ps( max4, _mm_movehl_ps( max4, max4 ) );
                    max4 = _mm_max_ss( max4, _mm_movehdup_ps( max4 ) );
                    float max = _mm_cvtss_f32(max4) / 127;
                    all_s[8*ib32+k] = d*max;
                    if (max > 1e-9f) {
                        auto scale = _mm256_set1_ps(1/max);
                        auto i0 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(q16_l));
                        auto i1 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(q16_l, 1));
                        auto i2 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(q16_h));
                        auto i3 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(q16_h, 1));
                        i0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(scale, _mm256_cvtepi32_ps(i0)), _MM_ROUND_NEAREST));
                        i1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(scale, _mm256_cvtepi32_ps(i1)), _MM_ROUND_NEAREST));
                        i2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(scale, _mm256_cvtepi32_ps(i2)), _MM_ROUND_NEAREST));
                        i3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(scale, _mm256_cvtepi32_ps(i3)), _MM_ROUND_NEAREST));
                        i0 = _mm256_packs_epi32(i0, i1);
                        i2 = _mm256_packs_epi32(i2, i3);
                        i0 = _mm256_packs_epi16(i0, i2);
                        i0 = _mm256_permutevar8x32_epi32(i0, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
                        _mm256_storeu_si256((__m256i *)block, i0);
                    } else {
                        _mm256_storeu_si256((__m256i *)block, _mm256_setzero_si256());
                    }
                    auto qs = (uint32_t *)y[ib32].qs;
                    for (int l = 0; l < 4; ++l) {
                        qs[8*l + k +  0] = block[l + 0];
                        qs[8*l + k + 32] = block[l + 4];
                    }
                }
            }
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                _mm_storeu_si128((__m128i *)y[ib32].d, _mm256_cvtps_ph(_mm256_loadu_ps(all_s + 8*ib32), _MM_FROUND_TO_NEAREST_INT));
            }
            y += QK_K/32;
        }
    }
}

void iqk_convert_q3_k_q8_0_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%QK_K == 0);
    GGML_ASSERT(nrc_x%8 == 0);

    int nb = n/QK_K;

    const block_q3_K * x8[8];

    block_q8_0_r8 * y = (block_q8_0_r8 *)vy;

    float all_s[64];
    uint32_t block[8];
    __m256i values[8];

    ScaleQ3 sc3;
    auto ml  = _mm256_set1_epi8(0x03);
    auto mh  = _mm256_set1_epi8(0x04);

    union { __m256i vec; int16_t val[16]; } helper;

    for (int ix = 0; ix < nrc_x; ix += 8) {
        for (int k = 0; k < 8; ++k) x8[k] = (const block_q3_K *)((const char *)vx + (ix + k)*bx);
        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 8; ++k) {
                float d = GGML_FP16_TO_FP32(x8[k][i].d);
                auto hbits = _mm256_loadu_si256((const __m256i *)x8[k][i].hmask);
                for (int i128 = 0; i128 < 2; ++i128) {
                    auto q2bits = _mm256_loadu_si256((const __m256i *)x8[k][i].qs + i128);
                    values[4*i128+0] = _mm256_and_si256(q2bits, ml);
                    values[4*i128+1] = _mm256_and_si256(_mm256_srli_epi16(q2bits, 2), ml);
                    values[4*i128+2] = _mm256_and_si256(_mm256_srli_epi16(q2bits, 4), ml);
                    values[4*i128+3] = _mm256_and_si256(_mm256_srli_epi16(q2bits, 6), ml);
                    values[4*i128+0] = _mm256_or_si256(values[4*i128+0], _mm256_and_si256(_mm256_slli_epi16(hbits, 2), mh));
                    values[4*i128+1] = _mm256_or_si256(values[4*i128+1], _mm256_and_si256(_mm256_slli_epi16(hbits, 1), mh));
                    values[4*i128+2] = _mm256_or_si256(values[4*i128+2], _mm256_and_si256(hbits, mh));
                    values[4*i128+3] = _mm256_or_si256(values[4*i128+3], _mm256_and_si256(_mm256_srli_epi16(hbits, 1), mh));
                    values[4*i128+0] = _mm256_sub_epi8(values[4*i128+0], mh);
                    values[4*i128+1] = _mm256_sub_epi8(values[4*i128+1], mh);
                    values[4*i128+2] = _mm256_sub_epi8(values[4*i128+2], mh);
                    values[4*i128+3] = _mm256_sub_epi8(values[4*i128+3], mh);
                    hbits = _mm256_srli_epi16(hbits, 4);
                }
                helper.vec = _mm256_cvtepi8_epi16(sc3.make_scales((const uint16_t *)x8[k][i].scales));
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    auto q16_l = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(values[ib32]));
                    auto q16_h = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(values[ib32], 1));
                    q16_l = _mm256_mullo_epi16(q16_l, _mm256_set1_epi16(helper.val[2*ib32+0]));
                    q16_h = _mm256_mullo_epi16(q16_h, _mm256_set1_epi16(helper.val[2*ib32+1]));
                    auto abs_q16_l = _mm256_sign_epi16(q16_l, q16_l);
                    auto abs_q16_h = _mm256_sign_epi16(q16_h, q16_h);
                    auto max_q16 = _mm256_max_epi16(abs_q16_l, abs_q16_h);
                    auto max_q32 = _mm256_cvtepi16_epi32(_mm_max_epi16(_mm256_castsi256_si128(max_q16), _mm256_extracti128_si256(max_q16, 1)));
                    auto imax4 = _mm_max_epi32(_mm256_castsi256_si128(max_q32), _mm256_extracti128_si256(max_q32, 1));
                    auto max4  = _mm_cvtepi32_ps(imax4);
                    max4 = _mm_max_ps( max4, _mm_movehl_ps( max4, max4 ) );
                    max4 = _mm_max_ss( max4, _mm_movehdup_ps( max4 ) );
                    float max = _mm_cvtss_f32(max4) / 127;
                    all_s[8*ib32+k] = d*max;
                    if (max > 1e-9f) {
                        auto scale = _mm256_set1_ps(1/max);
                        auto i0 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(q16_l));
                        auto i1 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(q16_l, 1));
                        auto i2 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(q16_h));
                        auto i3 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(q16_h, 1));
                        i0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(scale, _mm256_cvtepi32_ps(i0)), _MM_ROUND_NEAREST));
                        i1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(scale, _mm256_cvtepi32_ps(i1)), _MM_ROUND_NEAREST));
                        i2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(scale, _mm256_cvtepi32_ps(i2)), _MM_ROUND_NEAREST));
                        i3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(scale, _mm256_cvtepi32_ps(i3)), _MM_ROUND_NEAREST));
                        i0 = _mm256_packs_epi32(i0, i1);
                        i2 = _mm256_packs_epi32(i2, i3);
                        i0 = _mm256_packs_epi16(i0, i2);
                        i0 = _mm256_permutevar8x32_epi32(i0, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
                        _mm256_storeu_si256((__m256i *)block, i0);
                    } else {
                        _mm256_storeu_si256((__m256i *)block, _mm256_setzero_si256());
                    }
                    auto qs = (uint32_t *)y[ib32].qs;
                    for (int l = 0; l < 4; ++l) {
                        qs[8*l + k +  0] = block[l + 0];
                        qs[8*l + k + 32] = block[l + 4];
                    }
                }
            }
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                _mm_storeu_si128((__m128i *)y[ib32].d, _mm256_cvtps_ph(_mm256_loadu_ps(all_s + 8*ib32), _MM_FROUND_TO_NEAREST_INT));
            }
            y += QK_K/32;
        }
    }
}

void iqk_convert_q3_k_q8_k_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
#ifdef HAVE_FANCY_SIMD
    constexpr int k_nr = 16;
    using block_q8_k_r = block_q8_k_r16;
#else
    constexpr int k_nr = 8;
    using block_q8_k_r = block_q8_k_r8;
#endif
    GGML_ASSERT(n%QK_K == 0);
    GGML_ASSERT(nrc_x%k_nr == 0);

    int nb = n/QK_K;

    const block_q3_K * x8[k_nr];

    block_q8_k_r * y = (block_q8_k_r *)vy;

    uint32_t block[8];
    __m256i values[8];

    ScaleQ3 sc3;
    auto ml  = _mm256_set1_epi8(0x03);
    auto mh  = _mm256_set1_epi8(0x04);

    union { __m256i vec; int16_t val[16]; } helper;

    for (int ix = 0; ix < nrc_x; ix += k_nr) {
        for (int k = 0; k < k_nr; ++k) x8[k] = (const block_q3_K *)((const char *)vx + (ix + k)*bx);
        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < k_nr; ++k) {
                float d = GGML_FP16_TO_FP32(x8[k][i].d);
                auto hbits = _mm256_loadu_si256((const __m256i *)x8[k][i].hmask);
                helper.vec = _mm256_cvtepi8_epi16(sc3.make_scales((const uint16_t *)x8[k][i].scales));
                auto max_i16 = _mm256_setzero_si256();
                for (int i128 = 0; i128 < 2; ++i128) {
                    auto q2bits = _mm256_loadu_si256((const __m256i *)x8[k][i].qs + i128);
                    values[4*i128+0] = _mm256_and_si256(q2bits, ml);
                    values[4*i128+1] = _mm256_and_si256(_mm256_srli_epi16(q2bits, 2), ml);
                    values[4*i128+2] = _mm256_and_si256(_mm256_srli_epi16(q2bits, 4), ml);
                    values[4*i128+3] = _mm256_and_si256(_mm256_srli_epi16(q2bits, 6), ml);
                    values[4*i128+0] = _mm256_or_si256(values[4*i128+0], _mm256_and_si256(_mm256_slli_epi16(hbits, 2), mh));
                    values[4*i128+1] = _mm256_or_si256(values[4*i128+1], _mm256_and_si256(_mm256_slli_epi16(hbits, 1), mh));
                    values[4*i128+2] = _mm256_or_si256(values[4*i128+2], _mm256_and_si256(hbits, mh));
                    values[4*i128+3] = _mm256_or_si256(values[4*i128+3], _mm256_and_si256(_mm256_srli_epi16(hbits, 1), mh));
                    values[4*i128+0] = _mm256_sub_epi8(values[4*i128+0], mh);
                    values[4*i128+1] = _mm256_sub_epi8(values[4*i128+1], mh);
                    values[4*i128+2] = _mm256_sub_epi8(values[4*i128+2], mh);
                    values[4*i128+3] = _mm256_sub_epi8(values[4*i128+3], mh);
                    hbits = _mm256_srli_epi16(hbits, 4);

                    for (int l = 0; l < 4; ++l) {
                        auto q16_l = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(values[4*i128+l]));
                        auto q16_h = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(values[4*i128+l], 1));
                        q16_l = _mm256_mullo_epi16(_mm256_set1_epi16(helper.val[8*i128+2*l+0]), q16_l);
                        q16_h = _mm256_mullo_epi16(_mm256_set1_epi16(helper.val[8*i128+2*l+1]), q16_h);
                        max_i16 = _mm256_max_epi16(max_i16, _mm256_sign_epi16(q16_l, q16_l));
                        max_i16 = _mm256_max_epi16(max_i16, _mm256_sign_epi16(q16_h, q16_h));
                    }
                }
                auto max_q32 = _mm256_cvtepi16_epi32(_mm_max_epi16(_mm256_castsi256_si128(max_i16), _mm256_extracti128_si256(max_i16, 1)));
                auto imax4 = _mm_max_epi32(_mm256_castsi256_si128(max_q32), _mm256_extracti128_si256(max_q32, 1));
                auto max4  = _mm_cvtepi32_ps(imax4);
                max4 = _mm_max_ps(max4, _mm_movehl_ps(max4, max4));
                max4 = _mm_max_ss(max4, _mm_movehdup_ps(max4));
                bool needs_scaling = true;
                float dnew = _mm_cvtss_f32(max4) / 127;
                if (dnew < 1.f) {
                    dnew = 1.f; needs_scaling = false;
                }
                d *= dnew;
                y[i].d[k] = GGML_FP32_TO_FP16(d);
                auto scale = _mm256_set1_ps(std::abs(dnew) > 1e-9f ? 1/dnew : 0.f);
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    auto q16_l = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(values[ib32]));
                    auto q16_h = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(values[ib32], 1));
                    q16_l = _mm256_mullo_epi16(q16_l, _mm256_set1_epi16(helper.val[2*ib32+0]));
                    q16_h = _mm256_mullo_epi16(q16_h, _mm256_set1_epi16(helper.val[2*ib32+1]));
                    if (needs_scaling) {
                        auto i0 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(q16_l));
                        auto i1 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(q16_l, 1));
                        auto i2 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(q16_h));
                        auto i3 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(q16_h, 1));
                        i0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(scale, _mm256_cvtepi32_ps(i0)), _MM_ROUND_NEAREST));
                        i1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(scale, _mm256_cvtepi32_ps(i1)), _MM_ROUND_NEAREST));
                        i2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(scale, _mm256_cvtepi32_ps(i2)), _MM_ROUND_NEAREST));
                        i3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(scale, _mm256_cvtepi32_ps(i3)), _MM_ROUND_NEAREST));
                        i0 = _mm256_packs_epi32(i0, i1);
                        i2 = _mm256_packs_epi32(i2, i3);
                        i0 = _mm256_packs_epi16(i0, i2);
                        i0 = _mm256_permutevar8x32_epi32(i0, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
                        _mm256_storeu_si256((__m256i *)block, i0);
                    } else {
                        // 0, 1, 2, 3, 4, 5, 6, 7, 8, 16, 17, 18, 19, 20, 21, 22, 23, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31
                        auto i0 = _mm256_packs_epi16(q16_l, q16_h);
                        auto i0_l = _mm256_castsi256_si128(i0);
                        auto i0_h = _mm256_extracti128_si256(i0, 1);
                        _mm_storeu_si128((__m128i *)block+0, _mm_unpacklo_epi64(i0_l, i0_h));
                        _mm_storeu_si128((__m128i *)block+1, _mm_unpackhi_epi64(i0_l, i0_h));
                    }
                    auto qs = (uint32_t *)y[i].qs + 8*k_nr*ib32;
                    for (int l = 0; l < 8; ++l) {
                        qs[k_nr*l + k] = block[l];
                    }
                }
            }
#ifdef HAVE_FANCY_SIMD
            for (int l = 0; l < 64; ++l) {
                auto v = _mm512_xor_si512(_mm512_loadu_si512((const __m512i *)y[i].qs + l), _mm512_set1_epi8(-128));
                _mm512_storeu_si512((__m512i *)y[i].qs + l, v);
            }
#endif
        }
        y += nb;
    }
}

// TODO: move this to iqk_gemm_iquants
void iqk_convert_iq4_xs_q8_k_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {

#ifdef HAVE_FANCY_SIMD
    constexpr int k_nr = 16;
    using block_q8_k_r = block_q8_k_r16;
#else
    constexpr int k_nr = 8;
    using block_q8_k_r = block_q8_k_r8;
#endif
    GGML_ASSERT(n%QK_K == 0);
    GGML_ASSERT(nrc_x%k_nr == 0);

    int nb = n/QK_K;

    const block_iq4_xs * x8[k_nr];

    block_q8_k_r * y = (block_q8_k_r *)vy;

    auto values128 = _mm_loadu_si128((const __m128i *)iq4k_values);
    auto values = MM256_SET_M128I(values128, values128);

    int16_t  ls[16];
    float    dnew[k_nr];
    uint32_t block[8];
    __m256i  xv[8];

    for (int ix = 0; ix < nrc_x; ix += k_nr) {
        for (int k = 0; k < k_nr; ++k) x8[k] = (const block_iq4_xs *)((const char *)vx + (ix + k)*bx);
        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < k_nr; ++k) {
                float d = GGML_FP16_TO_FP32(x8[k][i].d);
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    ls[2*ib32+0] = ls[2*ib32+1] = (((x8[k][i].scales_l[ib32/2] >> 4*(ib32%2)) & 0xf) | (((x8[k][i].scales_h >> 2*ib32) & 3) << 4)) - 32;
                    auto bits = _mm_loadu_si128((const __m128i *)x8[k][i].qs + ib32);
                    xv[ib32] = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(bits, 4), bits), _mm256_set1_epi8(0xf));
                    xv[ib32] = _mm256_shuffle_epi8(values, xv[ib32]);
                }
                dnew[k] = d * convert_to_q8_k_r8<k_nr>(k, 1.f/127, xv, ls, block, y[i].qs);
            }
#ifdef HAVE_FANCY_SIMD
            _mm256_storeu_si256((__m256i *)y[i].d, _mm512_cvtps_ph(_mm512_loadu_ps(dnew), _MM_ROUND_NEAREST));
            for (int l = 0; l < 64; ++l) {
                auto v = _mm512_xor_si512(_mm512_loadu_si512((const __m512i *)y[i].qs + l), _mm512_set1_epi8(-128));
                _mm512_storeu_si512((__m512i *)y[i].qs + l, v);
            }
#else
            _mm_storeu_si128((__m128i *)y[i].d, _mm256_cvtps_ph(_mm256_loadu_ps(dnew), _MM_ROUND_NEAREST));
#endif
        }
        y += nb;
    }
}


#ifdef HAVE_FANCY_SIMD
// -------------------------------------------------------------------------------------------------
// CPU-35G-FUSED-UPGATE-SWIGLU-QUANTS: Zen 5 AVX-512 lockstep W_gate + W_up + clamp + SwiGLU
// kernels for IQ4_XS (Q8_K activations) and Q4_K (Q8_2_X4 activations), ny=1..8.
// Shares activation loads, bsums, and scale unpacks across both W_gate and W_up in L1d/ZMM,
// applies optional DS41F clamp + vectorized v_silu(gate)*up in AVX-512 registers with zero
// intermediate buffers and zero heap allocations.
// -------------------------------------------------------------------------------------------------
static inline void iqk_kquants_clamp_swiglu_store(
        const float * g_buf, const float * u_buf, int nrows_cur, int nrc_y,
        const DataInfo & info, int ix, float limit) {
    alignas(64) float g16[16] = {};
    alignas(64) float u16[16] = {};
    const int n_tot = nrows_cur * nrc_y;
    for (int k = 0; k < n_tot; ++k) {
        g16[k] = g_buf[k];
        u16[k] = u_buf[k];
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
    int k = 0;
    for (int r = 0; r < nrows_cur; ++r) {
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix + r, iy, out16[k++]);
        }
    }
}

// Wave9A: 2-pass L1d-tiled fused IQ4_XS up+gate+SwiGLU (1 DRAM stream/thread — obeys Zen 5 stream-count law!)
template <int nrc_y>
static void mul_mat_iq4_xs_q8_K_zmm_up_gate_tiled(
        int n, const void * vx_up, const void * vx_gate, size_t bx,
        const DataInfo & info, int nrc_x, float limit) {
    assert(n % QK_K == 0);
    if (nrc_x <= 0) return;
    const int nb = n / QK_K;
    Q8<nrc_y> q8(info);
    alignas(64) IQ4XSPreparedBlk stack_prep[IQ4XS_STACK_PREP_MAX];
    std::vector<IQ4XSPreparedBlk> heap_prep;
    IQ4XSPreparedBlk * prep = stack_prep;
    if (nb * nrc_y > IQ4XS_STACK_PREP_MAX) {
        heap_prep.resize((size_t) nb * nrc_y);
        prep = heap_prep.data();
    }
    iq4_xs_prepare_q8k<nrc_y>(q8, nb, prep);

    const __m512i lut    = load_iq4nl_values_512();
    const __m512i m0f    = _mm512_set1_epi8(0x0f);
    const __m512i perm_8 = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 0, 0, 0, 0, 0, 0, 0, 0);
    ScaleIQ4XS siq4;

    constexpr int TILE_R = (nrc_y == 1) ? 16 : (16 / nrc_y);
    float g_buf[16], u_buf[16];
    for (int ix0 = 0; ix0 < nrc_x; ix0 += TILE_R) {
        const int nr = std::min(TILE_R, nrc_x - ix0);
        for (int r = 0; r < nr; ++r) {
            const auto * xg = (const block_iq4_xs *)((const char *) vx_gate + (size_t)(ix0 + r) * bx);
            iq4_xs_eval_row_prepared<nrc_y>(xg, nb, prep, lut, m0f, perm_8, siq4, g_buf + r * nrc_y);
        }
        for (int r = 0; r < nr; ++r) {
            const auto * xu = (const block_iq4_xs *)((const char *) vx_up + (size_t)(ix0 + r) * bx);
            iq4_xs_eval_row_prepared<nrc_y>(xu, nb, prep, lut, m0f, perm_8, siq4, u_buf + r * nrc_y);
        }
        iqk_kquants_clamp_swiglu_store(g_buf, u_buf, nr, nrc_y, info, ix0, limit);
    }
}

static void mul_mat_iq4_xs_q8_K_zmm_up_gate_ny1(
        int n, const void * vx_up, const void * vx_gate, size_t bx,
        const DataInfo & info, int nrc_x, float limit) {
    assert(n % QK_K == 0);
    if (nrc_x <= 0) return;
    const int nb = n / QK_K;

    Q8<1> q8(info);
    // Single DequantizerIQ4XS shares all 7 constant ZMMs across gate and up (zero register spills).
    DequantizerIQ4XS deq(vx_gate, bx);
    __m512i scales[4];

    float g_batch[4], u_batch[4];
    int b_cnt = 0;
    int b_ix0 = 0;
    auto flush_batch = [&]() {
        if (b_cnt > 0) {
            iqk_kquants_clamp_swiglu_store(g_batch, u_batch, b_cnt, 1, info, b_ix0, limit);
            b_cnt = 0;
        }
    };

    for (int ix = 0; ix < nrc_x; ++ix) {
        if (b_cnt == 0) b_ix0 = ix;
        const block_iq4_xs * xg = (const block_iq4_xs *)((const char *) vx_gate + (size_t) ix * bx);
        const block_iq4_xs * xu = (const block_iq4_xs *)((const char *) vx_up   + (size_t) ix * bx);
        __m512 accd_g = _mm512_setzero_ps();
        __m256 accm_g = _mm256_setzero_ps();
        __m512 accd_u = _mm512_setzero_ps();
        __m256 accm_u = _mm256_setzero_ps();

        for (int i = 0; i < nb; ++i) {
            const __m512i qy0 = q8.load_quants64(0, i, 0);
            const __m512i qy1 = q8.load_quants64(0, i, 1);
            const __m512i qy2 = q8.load_quants64(0, i, 2);
            const __m512i qy3 = q8.load_quants64(0, i, 3);
            const float   dy  = q8.scale(0, i);

            deq.x = xg;
            deq.new_block(i, q8, &accm_g, scales);
            {
                const __m512i p1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), deq.bits.values[0], qy0);
                const __m512i p2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), deq.bits.values[1], qy1);
                const __m512i p3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), deq.bits.values[2], qy2);
                const __m512i p4 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), deq.bits.values[3], qy3);
                const __m512i sumi = _mm512_add_epi32(
                    _mm512_add_epi32(
                        _mm512_mullo_epi32(p1, _mm512_srai_epi32(scales[0], 16)),
                        _mm512_mullo_epi32(p2, _mm512_srai_epi32(scales[1], 16))),
                    _mm512_add_epi32(
                        _mm512_mullo_epi32(p3, _mm512_srai_epi32(scales[2], 16)),
                        _mm512_mullo_epi32(p4, _mm512_srai_epi32(scales[3], 16))));
                accd_g = _mm512_fmadd_ps(_mm512_set1_ps(deq.d * dy), _mm512_cvtepi32_ps(sumi), accd_g);
            }

            deq.x = xu;
            deq.new_block(i, q8, &accm_u, scales);
            {
                const __m512i p1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), deq.bits.values[0], qy0);
                const __m512i p2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), deq.bits.values[1], qy1);
                const __m512i p3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), deq.bits.values[2], qy2);
                const __m512i p4 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), deq.bits.values[3], qy3);
                const __m512i sumi = _mm512_add_epi32(
                    _mm512_add_epi32(
                        _mm512_mullo_epi32(p1, _mm512_srai_epi32(scales[0], 16)),
                        _mm512_mullo_epi32(p2, _mm512_srai_epi32(scales[1], 16))),
                    _mm512_add_epi32(
                        _mm512_mullo_epi32(p3, _mm512_srai_epi32(scales[2], 16)),
                        _mm512_mullo_epi32(p4, _mm512_srai_epi32(scales[3], 16))));
                accd_u = _mm512_fmadd_ps(_mm512_set1_ps(deq.d * dy), _mm512_cvtepi32_ps(sumi), accd_u);
            }
        }
        const __m256 sg256 = _mm256_add_ps(_mm512_castps512_ps256(accd_g), _mm512_extractf32x8_ps(accd_g, 1));
        const __m256 su256 = _mm256_add_ps(_mm512_castps512_ps256(accd_u), _mm512_extractf32x8_ps(accd_u, 1));
        g_batch[b_cnt] = hsum_float_8(_mm256_add_ps(accm_g, sg256));
        u_batch[b_cnt] = hsum_float_8(_mm256_add_ps(accm_u, su256));
        if (++b_cnt == 4) {
            flush_batch();
        }
    }
    flush_batch();
}

template <int nrc_y>
static void mul_mat_iq4_xs_q8_K_zmm_up_gate_nyN(
        int n, const void * vx_up, const void * vx_gate, size_t bx,
        const DataInfo & info, int nrc_x, float limit) {
    static_assert(nrc_y >= 2 && nrc_y <= 8, "mul_mat_iq4_xs_q8_K_zmm_up_gate_nyN expects nrc_y in 2..8");
    assert(n % QK_K == 0);
    if (nrc_x <= 0) return;
    const int nb = n / QK_K;

    Q8<nrc_y> q8(info);
    // Single DequantizerIQ4XS shares all 7 constant ZMMs across gate and up.
    DequantizerIQ4XS deq(vx_gate, bx);

    // Per-row 2-pass L1d-tile loop: keeps only 1 weight stream and half the accumulators live
    // in ZMMs while q8 stays hot in Zen 5's 48 KB L1d across gate -> up -> fused SwiGLU.
    auto eval_row = [&](const block_iq4_xs * x_row, float * out_vals) {
        __m512  accd[nrc_y];
        __m256  accm[nrc_y];
        __m512i scales[4];
        for (int iy = 0; iy < nrc_y; ++iy) {
            accd[iy] = _mm512_setzero_ps();
            accm[iy] = _mm256_setzero_ps();
        }
        deq.x = x_row;
        for (int i = 0; i < nb; ++i) {
            deq.new_block(i, q8, accm, scales);
            for (int iy = 0; iy < nrc_y; ++iy) {
                const __m512i p1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), deq.bits.values[0], q8.load_quants64(iy, i, 0));
                const __m512i p2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), deq.bits.values[1], q8.load_quants64(iy, i, 1));
                const __m512i p3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), deq.bits.values[2], q8.load_quants64(iy, i, 2));
                const __m512i p4 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), deq.bits.values[3], q8.load_quants64(iy, i, 3));
                const __m512i sumi = _mm512_add_epi32(
                    _mm512_add_epi32(
                        _mm512_mullo_epi32(p1, _mm512_srai_epi32(scales[0], 16)),
                        _mm512_mullo_epi32(p2, _mm512_srai_epi32(scales[1], 16))),
                    _mm512_add_epi32(
                        _mm512_mullo_epi32(p3, _mm512_srai_epi32(scales[2], 16)),
                        _mm512_mullo_epi32(p4, _mm512_srai_epi32(scales[3], 16))));
                accd[iy] = _mm512_fmadd_ps(_mm512_set1_ps(deq.d * q8.scale(iy, i)), _mm512_cvtepi32_ps(sumi), accd[iy]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            auto s256 = _mm256_add_ps(_mm512_castps512_ps256(accd[iy]), _mm512_extractf32x8_ps(accd[iy], 1));
            out_vals[iy] = hsum_float_8(_mm256_add_ps(accm[iy], s256));
        }
    };

    for (int ix = 0; ix < nrc_x; ++ix) {
        const block_iq4_xs * xg = (const block_iq4_xs *)((const char *) vx_gate + (size_t) ix * bx);
        const block_iq4_xs * xu = (const block_iq4_xs *)((const char *) vx_up   + (size_t) ix * bx);
        float g_vals[nrc_y], u_vals[nrc_y];
        eval_row(xg, g_vals);
        eval_row(xu, u_vals);
        iqk_kquants_clamp_swiglu_store(g_vals, u_vals, 1, nrc_y, info, ix, limit);
    }
}

// Fast intra-lane 256-bit VNNI Q4_K block dot matching mul_mat_qX_K_q8_2_X4_T (zero cross-lane permutes).
static inline void iqk_q4_k_block_dot_256(
        const block_q4_K & blk,
        const block_q8_2_x4 & y0, const block_q8_2_x4 & y1,
        const __m256 & dy_l2, const __m256 & dy_h2, const __m256 & my,
        const __m256i & ml,
        __m256 & accd) {
    const float   d  = GGML_FP16_TO_FP32(blk.d);
    const __m256  vm = _mm256_cvtph_ps(_mm_set1_epi16(blk.dmin));
    const __m128i mins_and_scales = unpack_q4_scales(blk.scales);
    const __m256  mins = _mm256_mul_ps(_mm256_set1_ps(-1.f),
            _mm256_mul_ps(vm, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(mins_and_scales, 8)))));
    accd = _mm256_fmadd_ps(my, mins, accd);

    const __m256 all_scales = _mm256_mul_ps(_mm256_set1_ps(d),
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(mins_and_scales)));
    const __m128 sc_l = _mm256_castps256_ps128(all_scales);
    const __m128 sc_h = _mm256_extractf128_ps(all_scales, 1);
    const __m256 scales0 = _mm256_mul_ps(_mm256_set_m128(sc_l, sc_l), dy_l2);
    const __m256 scales1 = _mm256_mul_ps(_mm256_set_m128(sc_h, sc_h), dy_h2);

    // Half 0 (qs[0..63])
    {
        const __m256i q4_0 = _mm256_loadu_si256((const __m256i *) blk.qs + 0);
        const __m256i q4_1 = _mm256_loadu_si256((const __m256i *) blk.qs + 1);
        __m256i sumi1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_and_si256(q4_0, ml),                       _mm256_loadu_si256((const __m256i *) y0.qs + 0));
        __m256i sumi2 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_and_si256(_mm256_srli_epi16(q4_0, 4), ml), _mm256_loadu_si256((const __m256i *) y0.qs + 1));
        __m256i sumi3 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_and_si256(q4_1, ml),                       _mm256_loadu_si256((const __m256i *) y0.qs + 2));
        __m256i sumi4 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_and_si256(_mm256_srli_epi16(q4_1, 4), ml), _mm256_loadu_si256((const __m256i *) y0.qs + 3));
        sumi1 = _mm256_add_epi32(_mm256_unpacklo_epi32(sumi1, sumi2), _mm256_unpackhi_epi32(sumi1, sumi2));
        sumi3 = _mm256_add_epi32(_mm256_unpacklo_epi32(sumi3, sumi4), _mm256_unpackhi_epi32(sumi3, sumi4));
        const __m256i sum0 = _mm256_add_epi32(_mm256_unpacklo_epi64(sumi1, sumi3), _mm256_unpackhi_epi64(sumi1, sumi3));
        accd = _mm256_fmadd_ps(scales0, _mm256_cvtepi32_ps(sum0), accd);
    }
    // Half 1 (qs[64..127])
    {
        const __m256i q4_2 = _mm256_loadu_si256((const __m256i *) blk.qs + 2);
        const __m256i q4_3 = _mm256_loadu_si256((const __m256i *) blk.qs + 3);
        __m256i sumi1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_and_si256(q4_2, ml),                       _mm256_loadu_si256((const __m256i *) y1.qs + 0));
        __m256i sumi2 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_and_si256(_mm256_srli_epi16(q4_2, 4), ml), _mm256_loadu_si256((const __m256i *) y1.qs + 1));
        __m256i sumi3 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_and_si256(q4_3, ml),                       _mm256_loadu_si256((const __m256i *) y1.qs + 2));
        __m256i sumi4 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_and_si256(_mm256_srli_epi16(q4_3, 4), ml), _mm256_loadu_si256((const __m256i *) y1.qs + 3));
        sumi1 = _mm256_add_epi32(_mm256_unpacklo_epi32(sumi1, sumi2), _mm256_unpackhi_epi32(sumi1, sumi2));
        sumi3 = _mm256_add_epi32(_mm256_unpacklo_epi32(sumi3, sumi4), _mm256_unpackhi_epi32(sumi3, sumi4));
        const __m256i sum1 = _mm256_add_epi32(_mm256_unpacklo_epi64(sumi1, sumi3), _mm256_unpackhi_epi64(sumi1, sumi3));
        accd = _mm256_fmadd_ps(scales1, _mm256_cvtepi32_ps(sum1), accd);
    }
}

static void mul_mat_q4_K_q8_2_X4_zmm_up_gate_ny1(
        int n, const void * vx_up, const void * vx_gate, size_t bx,
        const DataInfo & info, int nrc_x, float limit) {
    assert(n % QK_K == 0);
    if (nrc_x <= 0) return;
    const int nb = n / QK_K;

    Q8<1, block_q8_2_x4> q8(info);
    const __m256i ml = _mm256_set1_epi8(0x0f);

    // Hoist activation scale/min metadata once on stack for nb <= 128 (K <= 32768).
    struct Q4KActMeta {
        float dy_l2[8];
        float dy_h2[8];
        float my[8];
    };
    constexpr int kMaxStackNb = 128;
    Q4KActMeta stack_meta[kMaxStackNb];
    const bool use_stack_meta = (nb <= kMaxStackNb);
    if (use_stack_meta) {
        for (int i = 0; i < nb; ++i) {
            const block_q8_2_x4 & y0 = q8.y[0][2 * i + 0];
            const block_q8_2_x4 & y1 = q8.y[0][2 * i + 1];
            const __m128i d4_1 = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(y0.d)));
            const __m128i d4_2 = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(y1.d)));
            const __m256  dy   = _mm256_castsi256_ps(_mm256_slli_epi32(MM256_SET_M128I(d4_2, d4_1), 16));
            const __m128i m4_1 = _mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)(y0.d + 4)));
            const __m128i m4_2 = _mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)(y1.d + 4)));
            const __m256  my   = _mm256_mul_ps(dy, _mm256_cvtepi32_ps(MM256_SET_M128I(m4_2, m4_1)));
            const __m128  dy_l = _mm256_castps256_ps128(dy);
            const __m128  dy_h = _mm256_extractf128_ps(dy, 1);
            _mm256_storeu_ps(stack_meta[i].dy_l2, _mm256_set_m128(dy_l, dy_l));
            _mm256_storeu_ps(stack_meta[i].dy_h2, _mm256_set_m128(dy_h, dy_h));
            _mm256_storeu_ps(stack_meta[i].my,    my);
        }
    }

    float g_batch[4], u_batch[4];
    int b_cnt = 0;
    int b_ix0 = 0;
    auto flush_batch = [&]() {
        if (b_cnt > 0) {
            iqk_kquants_clamp_swiglu_store(g_batch, u_batch, b_cnt, 1, info, b_ix0, limit);
            b_cnt = 0;
        }
    };

    for (int ix = 0; ix < nrc_x; ++ix) {
        if (b_cnt == 0) b_ix0 = ix;
        const block_q4_K * xg = (const block_q4_K *)((const char *) vx_gate + (size_t) ix * bx);
        const block_q4_K * xu = (const block_q4_K *)((const char *) vx_up   + (size_t) ix * bx);
        __m256 acc_g = _mm256_setzero_ps();
        __m256 acc_u = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const block_q8_2_x4 & y0 = q8.y[0][2 * i + 0];
            const block_q8_2_x4 & y1 = q8.y[0][2 * i + 1];
            __m256 dy_l2, dy_h2, my;
            if (use_stack_meta) {
                dy_l2 = _mm256_loadu_ps(stack_meta[i].dy_l2);
                dy_h2 = _mm256_loadu_ps(stack_meta[i].dy_h2);
                my    = _mm256_loadu_ps(stack_meta[i].my);
            } else {
                const __m128i d4_1 = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(y0.d)));
                const __m128i d4_2 = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(y1.d)));
                const __m256  dy   = _mm256_castsi256_ps(_mm256_slli_epi32(MM256_SET_M128I(d4_2, d4_1), 16));
                const __m128i m4_1 = _mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)(y0.d + 4)));
                const __m128i m4_2 = _mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)(y1.d + 4)));
                my    = _mm256_mul_ps(dy, _mm256_cvtepi32_ps(MM256_SET_M128I(m4_2, m4_1)));
                const __m128 dy_l = _mm256_castps256_ps128(dy);
                const __m128 dy_h = _mm256_extractf128_ps(dy, 1);
                dy_l2 = _mm256_set_m128(dy_l, dy_l);
                dy_h2 = _mm256_set_m128(dy_h, dy_h);
            }
            iqk_q4_k_block_dot_256(xg[i], y0, y1, dy_l2, dy_h2, my, ml, acc_g);
            iqk_q4_k_block_dot_256(xu[i], y0, y1, dy_l2, dy_h2, my, ml, acc_u);
        }
        g_batch[b_cnt] = hsum_float_8(acc_g);
        u_batch[b_cnt] = hsum_float_8(acc_u);
        if (++b_cnt == 4) {
            flush_batch();
        }
    }
    flush_batch();
}

template <int nrc_y>
static void mul_mat_q4_K_q8_2_X4_zmm_up_gate_nyN(
        int n, const void * vx_up, const void * vx_gate, size_t bx,
        const DataInfo & info, int nrc_x, float limit) {
    static_assert(nrc_y >= 2 && nrc_y <= 8, "mul_mat_q4_K_q8_2_X4_zmm_up_gate_nyN expects nrc_y in 2..8");
    assert(n % QK_K == 0);
    if (nrc_x <= 0) return;
    const int nb = n / QK_K;

    Q8<nrc_y, block_q8_2_x4> q8(info);
    const __m256i ml = _mm256_set1_epi8(0x0f);

    // Precompute activation metadata once on stack for nb <= 64 (K <= 16384), eliminating per-row recomputation.
    struct Q4KActMeta {
        float dy[8];
        float my[8];
    };
    constexpr int kMaxStackEntries = 64 * 8;
    Q4KActMeta stack_meta[kMaxStackEntries];
    const bool use_stack_meta = (nb * nrc_y <= kMaxStackEntries);
    if (use_stack_meta) {
        for (int i = 0; i < nb; ++i) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                Q4KActMeta & meta = stack_meta[(size_t) i * nrc_y + iy];
                const block_q8_2_x4 & y0 = q8.y[iy][2 * i + 0];
                const block_q8_2_x4 & y1 = q8.y[iy][2 * i + 1];
                const __m128i d4_1 = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(y0.d)));
                const __m128i d4_2 = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(y1.d)));
                const __m256  dy   = _mm256_castsi256_ps(_mm256_slli_epi32(MM256_SET_M128I(d4_2, d4_1), 16));
                const __m128i m4_1 = _mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)(y0.d + 4)));
                const __m128i m4_2 = _mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)(y1.d + 4)));
                const __m256  my   = _mm256_mul_ps(dy, _mm256_cvtepi32_ps(MM256_SET_M128I(m4_2, m4_1)));
                _mm256_storeu_ps(meta.dy, dy);
                _mm256_storeu_ps(meta.my, my);
            }
        }
    }

    // Per-row 2-pass L1d-tile loop: 1 stream + half the accumulators while q8 + stack_meta stay in L1d.
    auto eval_row = [&](const block_q4_K * x_row, float * out_vals) {
        __m256 acc[nrc_y];
        for (int iy = 0; iy < nrc_y; ++iy) {
            acc[iy] = _mm256_setzero_ps();
        }
        for (int i = 0; i < nb; ++i) {
            const block_q4_K & blk = x_row[i];
            const float   d  = GGML_FP16_TO_FP32(blk.d);
            const __m256  vm = _mm256_cvtph_ps(_mm_set1_epi16(blk.dmin));
            const __m128i mins_and_scales = unpack_q4_scales(blk.scales);
            const __m256  mins = _mm256_mul_ps(_mm256_set1_ps(-1.f),
                    _mm256_mul_ps(vm, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(mins_and_scales, 8)))));
            const __m256 all_scales = _mm256_mul_ps(_mm256_set1_ps(d),
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(mins_and_scales)));
            const __m128 sc_l = _mm256_castps256_ps128(all_scales);
            const __m128 sc_h = _mm256_extractf128_ps(all_scales, 1);
            const __m256 sc_half[2] = { _mm256_set_m128(sc_l, sc_l), _mm256_set_m128(sc_h, sc_h) };

            for (int iy = 0; iy < nrc_y; ++iy) {
                __m256 my;
                if (use_stack_meta) {
                    my = _mm256_loadu_ps(stack_meta[(size_t) i * nrc_y + iy].my);
                } else {
                    const block_q8_2_x4 & y0 = q8.y[iy][2 * i + 0];
                    const block_q8_2_x4 & y1 = q8.y[iy][2 * i + 1];
                    const __m128i d4_1 = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(y0.d)));
                    const __m128i d4_2 = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(y1.d)));
                    const __m256  dy   = _mm256_castsi256_ps(_mm256_slli_epi32(MM256_SET_M128I(d4_2, d4_1), 16));
                    const __m128i m4_1 = _mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)(y0.d + 4)));
                    const __m128i m4_2 = _mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)(y1.d + 4)));
                    my = _mm256_mul_ps(dy, _mm256_cvtepi32_ps(MM256_SET_M128I(m4_2, m4_1)));
                }
                acc[iy] = _mm256_fmadd_ps(my, mins, acc[iy]);
            }

            for (int j = 0; j < 2; ++j) {
                const __m256i q4_0 = _mm256_loadu_si256((const __m256i *) blk.qs + 2 * j + 0);
                const __m256i q4_1 = _mm256_loadu_si256((const __m256i *) blk.qs + 2 * j + 1);
                const __m256i v0 = _mm256_and_si256(q4_0, ml);
                const __m256i v1 = _mm256_and_si256(_mm256_srli_epi16(q4_0, 4), ml);
                const __m256i v2 = _mm256_and_si256(q4_1, ml);
                const __m256i v3 = _mm256_and_si256(_mm256_srli_epi16(q4_1, 4), ml);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    const block_q8_2_x4 & y = q8.y[iy][2 * i + j];
                    __m256i sumi1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), v0, _mm256_loadu_si256((const __m256i *) y.qs + 0));
                    __m256i sumi2 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), v1, _mm256_loadu_si256((const __m256i *) y.qs + 1));
                    __m256i sumi3 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), v2, _mm256_loadu_si256((const __m256i *) y.qs + 2));
                    __m256i sumi4 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), v3, _mm256_loadu_si256((const __m256i *) y.qs + 3));
                    sumi1 = _mm256_add_epi32(_mm256_unpacklo_epi32(sumi1, sumi2), _mm256_unpackhi_epi32(sumi1, sumi2));
                    sumi3 = _mm256_add_epi32(_mm256_unpacklo_epi32(sumi3, sumi4), _mm256_unpackhi_epi32(sumi3, sumi4));
                    const __m256i sumi = _mm256_add_epi32(_mm256_unpacklo_epi64(sumi1, sumi3), _mm256_unpackhi_epi64(sumi1, sumi3));
                    __m256 dy_half;
                    if (use_stack_meta) {
                        const __m128 d128 = _mm_loadu_ps(stack_meta[(size_t) i * nrc_y + iy].dy + 4 * j);
                        dy_half = _mm256_set_m128(d128, d128);
                    } else {
                        const __m128i d4 = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(y.d)));
                        const __m128 d128 = _mm_castsi128_ps(_mm_slli_epi32(d4, 16));
                        dy_half = _mm256_set_m128(d128, d128);
                    }
                    acc[iy] = _mm256_fmadd_ps(_mm256_mul_ps(sc_half[j], dy_half), _mm256_cvtepi32_ps(sumi), acc[iy]);
                }
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            out_vals[iy] = hsum_float_8(acc[iy]);
        }
    };

    for (int ix = 0; ix < nrc_x; ++ix) {
        const block_q4_K * xg = (const block_q4_K *)((const char *) vx_gate + (size_t) ix * bx);
        const block_q4_K * xu = (const block_q4_K *)((const char *) vx_up   + (size_t) ix * bx);
        float g_vals[nrc_y], u_vals[nrc_y];
        eval_row(xg, g_vals);
        eval_row(xu, u_vals);
        iqk_kquants_clamp_swiglu_store(g_vals, u_vals, 1, nrc_y, info, ix, limit);
    }
}
#endif // HAVE_FANCY_SIMD

} // namespace

bool iqk_set_kernels_kquants(int ne00, int typeA, int typeB, std::array<mul_mat_t, IQK_MAX_NY>& kernels, mul_mat_t& func16) {

    auto etypeA = ggml_type(typeA);
    auto expected_type_B = etypeA == GGML_TYPE_IQ4_XS_R8 || etypeA == GGML_TYPE_Q4_K_R4 || etypeA == GGML_TYPE_Q5_K_R4 ? GGML_TYPE_Q8_K32
                         //: etypeA == GGML_TYPE_Q8_K_R8 ? GGML_TYPE_Q8_KR8
                         : etypeA == GGML_TYPE_Q8_KV || etypeA == GGML_TYPE_Q8_KV_R8 ? GGML_TYPE_Q8_KV
                         : etypeA == GGML_TYPE_Q4_K  || etypeA == GGML_TYPE_Q5_K ||
                           etypeA == GGML_TYPE_Q6_K  ? GGML_TYPE_Q8_2_X4
                           //etypeA == GGML_TYPE_Q6_K  || etypeA == GGML_TYPE_Q3_K ? GGML_TYPE_Q8_2_X4
                         //: etypeA == GGML_TYPE_Q4_K  || etypeA == GGML_TYPE_Q5_K ? GGML_TYPE_Q8_2_X4
                         : GGML_TYPE_Q8_K;

    if (ne00%QK_K != 0 || ggml_type(typeB) != expected_type_B) {
        return false;
    }

    func16 = nullptr;

    switch (typeA) {
        case GGML_TYPE_Q2_K:
            set_functions<DequantizerQ2K>(kernels);
            break;
        case GGML_TYPE_Q3_K:
            set_functions<DequantizerQ3K>(kernels);
            //IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qY_K_q8_2_X4_T, DequantizerQ3K_AVX2, kernels);
            break;
        case GGML_TYPE_Q4_K:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_K_q8_2_X4_T, DequantizerQ4K_AVX2, kernels);
#ifdef HAVE_FANCY_SIMD
            if (iqk_q4_k_zmm_dense_enabled()) {
                // Keep 4-row-parallel AVX2 kernel for nrc_y==1 (decode); ZMM dense wins at nrc_y>=2 (prefill/batch)
                kernels[1] = mul_mat_q4_K_q8_2_X4_zmm_dense<2>;
                kernels[2] = mul_mat_q4_K_q8_2_X4_zmm_dense<3>;
                kernels[3] = mul_mat_q4_K_q8_2_X4_zmm_dense<4>;
                kernels[4] = mul_mat_q4_K_q8_2_X4_zmm_dense<5>;
                kernels[5] = mul_mat_q4_K_q8_2_X4_zmm_dense<6>;
                kernels[6] = mul_mat_q4_K_q8_2_X4_zmm_dense<7>;
                kernels[7] = mul_mat_q4_K_q8_2_X4_zmm_dense<8>;
            }
#endif
            break;
        case GGML_TYPE_Q5_K:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_K_q8_2_X4_T, DequantizerQ5K_AVX2, kernels);
#ifdef HAVE_FANCY_SIMD
            if (iqk_q4_k_zmm_dense_enabled()) {
                kernels[1] = mul_mat_q5_K_q8_2_X4_zmm_dense<2>;
                kernels[2] = mul_mat_q5_K_q8_2_X4_zmm_dense<3>;
                kernels[3] = mul_mat_q5_K_q8_2_X4_zmm_dense<4>;
                kernels[4] = mul_mat_q5_K_q8_2_X4_zmm_dense<5>;
                kernels[5] = mul_mat_q5_K_q8_2_X4_zmm_dense<6>;
                kernels[6] = mul_mat_q5_K_q8_2_X4_zmm_dense<7>;
                kernels[7] = mul_mat_q5_K_q8_2_X4_zmm_dense<8>;
            }
#endif
            break;
        case GGML_TYPE_Q6_K:
#ifdef HAVE_FANCY_SIMD
            if (iqk_q6_k_zmm_enabled()) {
                IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q6_K_q8_2_X4_zmm, kernels);
            } else
#endif
            {
                IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qY_K_q8_2_X4_T, DequantizerQ6K_AVX2, kernels);
            }
            break;
        case GGML_TYPE_IQ4_XS:
            set_functions<DequantizerIQ4XS>(kernels);
#ifdef HAVE_FANCY_SIMD
            if (iqk_iq_func16_enabled_kq()) {
                func16 = mul_mat_iq4_xs_q8_K_func16;
            }
#endif
            break;
        case GGML_TYPE_Q2_K_R4:
#ifdef IQK_HAVE_Q23K_R4_ZMM
            if (iqk_q23k_r4_zmm_enabled()) {
                IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q2_k_r4_q8_k_zmm, kernels)
            } else
#endif
            {
                IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q2_k_r4_q8_k, kernels)
            }
            break;
        case GGML_TYPE_Q3_K_R4:
#ifdef IQK_HAVE_Q23K_R4_ZMM
            if (iqk_q23k_r4_zmm_enabled()) {
                IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q3_k_r4_q8_k_zmm, kernels)
            } else
#endif
            {
                IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q3_k_r4_q8_k, kernels)
            }
            break;
        case GGML_TYPE_Q4_K_R4:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q4_k_r4_q8_k, kernels)
#ifdef IQK_HAVE_R4_VERIFY_ZMM
            if (iqk_r4_verify_zmm_enabled()) {
                kernels[1] = mul_mat_q4_k_r4_q8_k_zmm<2>;
                kernels[2] = mul_mat_q4_k_r4_q8_k_zmm<3>;
                kernels[3] = mul_mat_q4_k_r4_q8_k_zmm<4>;
                kernels[4] = mul_mat_q4_k_r4_q8_k_zmm<5>;
                kernels[5] = mul_mat_q4_k_r4_q8_k_zmm<6>;
                kernels[6] = mul_mat_q4_k_r4_q8_k_zmm<7>;
                kernels[7] = mul_mat_q4_k_r4_q8_k_zmm<8>;
            }
#endif
            break;
        case GGML_TYPE_Q5_K_R4:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q5_k_r4_q8_k, kernels)
#if defined(IQK_HAVE_R4_VERIFY_ZMM)
            if (iqk_r4_verify_zmm_enabled()) {
                kernels[1] = mul_mat_q5_k_r4_q8_k_zmm<2>;
                kernels[2] = mul_mat_q5_k_r4_q8_k_zmm<3>;
                kernels[3] = mul_mat_q5_k_r4_q8_k_zmm<4>;
                kernels[4] = mul_mat_q5_k_r4_q8_k_zmm<5>;
                kernels[5] = mul_mat_q5_k_r4_q8_k_zmm<6>;
                kernels[6] = mul_mat_q5_k_r4_q8_k_zmm<7>;
                kernels[7] = mul_mat_q5_k_r4_q8_k_zmm<8>;
            }
#endif
            break;
        case GGML_TYPE_Q6_K_R4:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q6_k_r4_q8_k, kernels)
#if defined(IQK_HAVE_R4_VERIFY_ZMM) && defined(HAVE_FANCY_SIMD)
            if (iqk_r4_verify_zmm_enabled()) {
                kernels[1] = mul_mat_q6_k_r4_q8_k_zmm<2>;
                kernels[2] = mul_mat_q6_k_r4_q8_k_zmm<3>;
                kernels[3] = mul_mat_q6_k_r4_q8_k_zmm<4>;
                kernels[4] = mul_mat_q6_k_r4_q8_k_zmm<5>;
                kernels[5] = mul_mat_q6_k_r4_q8_k_zmm<6>;
                kernels[6] = mul_mat_q6_k_r4_q8_k_zmm<7>;
                kernels[7] = mul_mat_q6_k_r4_q8_k_zmm<8>;
            }
#endif
            break;
        case GGML_TYPE_IQ4_XS_R8:
#if defined(HAVE_FANCY_SIMD) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX512VNNI__)
            if (iqk_iq4xs_r8_zmm_enabled()) {
                IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_iq4_xs_r8_q8_k_zmm, kernels)
                break;
            }
#endif
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_iq4_xs_r8_q8_k_avx2, kernels)
            break;
        case GGML_TYPE_Q8_K_R8:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q8_k_r8_q8_k, kernels)
//#ifdef HAVE_FANCY_SIMD
//            func16 = mul_mat_q8_k_r8_q8_k<16>;
//#endif
            break;
#ifdef HAVE_FANCY_SIMD
        case GGML_TYPE_Q8_K_R16:
            if (iqk_iq3s_zmm_prefill_enabled()) {
                IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q8_k_r16_q8_k_bcast, kernels)
            } else {
                IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q8_k_r16_q8_k, kernels)
            }
            break;
#endif
        case GGML_TYPE_Q8_KV:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q8_KV_q8_KV, kernels)
#ifdef HAVE_FANCY_SIMD
            func16 = mul_mat_q8_KV_q8_KV<16>;
#endif
            break;
        case GGML_TYPE_Q8_KV_R8:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q8_KV_r8_q8_KV, kernels);
            break;
        default:
            return false;
    }

    return true;

}

bool iqk_convert_kquants_q8X_r8(int type, int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    switch (ggml_type(type)) {
        case GGML_TYPE_Q2_K: iqk_convert_q2_k_q8_k_r8(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q3_K: iqk_convert_q3_k_q8_k_r8(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q4_K: iqk_convert_q4_k_q8_1_r8(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q5_K: iqk_convert_q5_k_q8_1_r8(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q6_K: iqk_convert_q6_k_q8_0_r8(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_IQ4_XS: iqk_convert_iq4_xs_q8_k_r8(n, vx, bx, vy, nrc_x); break;
        default: return false;
    }
    return true;
}

extern "C" IQK_API bool iqk_iq4_xs_zmm_up_gate_rows(
        long Nx, long Ny, long ne00, int ne11,
        const void * Aup, const void * Agate, long strideA,
        const void * B, long strideB,
        float * C, long nb1, long nb2,
        const void * vrow_mapping, float limit,
        long first_x, long nrc_x) {
#ifdef HAVE_FANCY_SIMD
    if (!iqk_cpu_fused_upgate_quants_enabled() || Ny < 1 || Ny > 8 || ne00 <= 0 || ne00 % QK_K != 0) {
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
    if (iqk_iq4_xs_zmm_enabled()) {
        switch (Ny) {
            case 1: mul_mat_iq4_xs_q8_K_zmm_up_gate_tiled<1>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
            case 2: mul_mat_iq4_xs_q8_K_zmm_up_gate_tiled<2>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
            case 3: mul_mat_iq4_xs_q8_K_zmm_up_gate_tiled<3>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
            case 4: mul_mat_iq4_xs_q8_K_zmm_up_gate_tiled<4>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
            case 5: mul_mat_iq4_xs_q8_K_zmm_up_gate_tiled<5>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
            case 6: mul_mat_iq4_xs_q8_K_zmm_up_gate_tiled<6>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
            case 7: mul_mat_iq4_xs_q8_K_zmm_up_gate_tiled<7>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
            case 8: mul_mat_iq4_xs_q8_K_zmm_up_gate_tiled<8>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
            default: return false;
        }
    }
    switch (Ny) {
        case 1: mul_mat_iq4_xs_q8_K_zmm_up_gate_ny1   ((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 2: mul_mat_iq4_xs_q8_K_zmm_up_gate_nyN<2>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 3: mul_mat_iq4_xs_q8_K_zmm_up_gate_nyN<3>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 4: mul_mat_iq4_xs_q8_K_zmm_up_gate_nyN<4>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 5: mul_mat_iq4_xs_q8_K_zmm_up_gate_nyN<5>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 6: mul_mat_iq4_xs_q8_K_zmm_up_gate_nyN<6>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 7: mul_mat_iq4_xs_q8_K_zmm_up_gate_nyN<7>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 8: mul_mat_iq4_xs_q8_K_zmm_up_gate_nyN<8>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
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

extern "C" IQK_API bool iqk_q4_k_zmm_up_gate_rows(
        long Nx, long Ny, long ne00, int ne11,
        const void * Aup, const void * Agate, long strideA,
        const void * B, long strideB,
        float * C, long nb1, long nb2,
        const void * vrow_mapping, float limit,
        long first_x, long nrc_x) {
#ifdef HAVE_FANCY_SIMD
    if (!iqk_cpu_fused_upgate_quants_enabled() || Ny < 1 || Ny > 8 || ne00 <= 0 || ne00 % QK_K != 0) {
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
        case 1: mul_mat_q4_K_q8_2_X4_zmm_up_gate_ny1   ((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 2: mul_mat_q4_K_q8_2_X4_zmm_up_gate_nyN<2>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 3: mul_mat_q4_K_q8_2_X4_zmm_up_gate_nyN<3>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 4: mul_mat_q4_K_q8_2_X4_zmm_up_gate_nyN<4>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 5: mul_mat_q4_K_q8_2_X4_zmm_up_gate_nyN<5>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 6: mul_mat_q4_K_q8_2_X4_zmm_up_gate_nyN<6>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 7: mul_mat_q4_K_q8_2_X4_zmm_up_gate_nyN<7>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
        case 8: mul_mat_q4_K_q8_2_X4_zmm_up_gate_nyN<8>((int) ne00, pu, pg, (size_t) strideA, info, (int) nrc_x, limit); return true;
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
// --------------------------------- __aarch64__ --------------------------------------

namespace {

template <typename Q8>
inline void accum_mins_8(const int16x8_t& mins, const Q8& q8, float32x4_t * acc, int i, float c) {
    for (int iy = 0; iy < Q8::nrc_y; ++iy) {
        auto q8s = q8.load_bsums8(iy, i);
        int32x4_t b1 = vmull_s16(vget_low_s16(mins), vget_low_s16(q8s));
        int32x4_t b2 = vmull_s16(vget_high_s16(mins), vget_high_s16(q8s));
        float32x4_t prod = vcvtq_f32_s32(vaddq_s32(b1, b2));
        acc[iy] = vmlaq_f32(acc[iy], prod, vdupq_n_f32(c*q8.scale(iy, i)));
    }
}
template <typename Q8>
inline void accum_mins_16(const int16x8x2_t& mins, const Q8& q8, float32x4_t * acc, int i, float c) {
    for (int iy = 0; iy < Q8::nrc_y; ++iy) {
        auto q8s = q8.load_bsums(iy, i);
        int32x4_t b1 = vmull_s16(vget_low_s16 (mins.val[0]), vget_low_s16 (q8s.val[0]));
        int32x4_t b2 = vmull_s16(vget_high_s16(mins.val[0]), vget_high_s16(q8s.val[0]));
        int32x4_t b3 = vmull_s16(vget_low_s16 (mins.val[1]), vget_low_s16 (q8s.val[1]));
        int32x4_t b4 = vmull_s16(vget_high_s16(mins.val[1]), vget_high_s16(q8s.val[1]));
        float32x4_t prod = vcvtq_f32_s32(vaddq_s32(vaddq_s32(b1, b2), vaddq_s32(b3, b4)));
        acc[iy] = vmlaq_f32(acc[iy], prod, vdupq_n_f32(c*q8.scale(iy, i)));
    }
}

struct Scales8 {
    uint32_t utmp[4];
    const uint8_t * sc8 = (const uint8_t *)utmp;
    template <typename Q8, typename Qx>
    inline int32x4x2_t process_scales_mins(const Qx& x, const Q8& q8, int i, float32x4_t * acc) {
        make_q4_scales(x.scales, utmp);
        int16x8_t mins = vmovl_s8(vld1_s8((const int8_t *)sc8 + 8));
        accum_mins_8(mins, q8, acc, i, -GGML_FP16_TO_FP32(x.dmin));

        uint8x8_t scales8 = vld1_u8(sc8);
        uint16x8_t scales16 = vmovl_u8(scales8);
        int32x4x2_t scales = {vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(scales16))),
                              vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(scales16)))};
        return scales;
    }
    inline float32x4x4_t make_scales(float d, float m, const uint8_t * scales) {
        make_q4_scales(scales, utmp);
        auto d16 = vmovl_u8(vld1_u8(sc8+0));
        auto m16 = vmovl_u8(vld1_u8(sc8+8));
        auto vd  = vdupq_n_f32(d);
        auto vm  = vdupq_n_f32(m);
        return { vmulq_f32(vd, vcvtq_f32_u32(vmovl_u16(vget_low_u16 (d16)))),
                 vmulq_f32(vd, vcvtq_f32_u32(vmovl_u16(vget_high_u16(d16)))),
                 vmulq_f32(vm, vcvtq_f32_u32(vmovl_u16(vget_low_u16 (m16)))),
                 vmulq_f32(vm, vcvtq_f32_u32(vmovl_u16(vget_high_u16(m16)))) };
    }
};

struct DequantizerQ4K final : public BaseDequantizer<block_q4_K> {
    DequantizerQ4K(const void * vx, size_t bx, int nrc) : BaseDequantizer(vx, bx, nrc) {}

    constexpr static int num_blocks() { return 8; }
    constexpr static bool should_scale_quants() { return false; }

    template <typename Q8>
    inline int32x4x2_t new_block(int i, const Q8& q8, float32x4_t * acc) {
        d = GGML_FP16_TO_FP32(x[i].d);
        return s8.process_scales_mins(x[i], q8, i, acc);
    }
    inline float32x4x4_t new_block(int i) {
        d = GGML_FP16_TO_FP32(x[i].d);
        float m = -GGML_FP16_TO_FP32(x[i].dmin);
        return s8.make_scales(d, m, x[i].scales);
    }
    inline void prepare(int i, int j) {
        if (nrc == 1) bits.prepare_v2(x[i].qs+64*j);
        else bits.prepare(x[i].qs+64*j);
    }

    Q4bits bits;
    Scales8 s8;

};

struct HighBit5 {
    const uint8x16_t mhb = vdupq_n_u8(0x10);
    uint8x16x2_t bits;
    inline void apply(uint8x16x4_t& b1, uint8x16x4_t& b2, bool do_shift) {
        b1.val[0] = vorrq_u8(b1.val[0], vandq_u8(vshlq_n_u8(bits.val[0], 4), mhb));
        b1.val[1] = vorrq_u8(b1.val[1], vandq_u8(vshlq_n_u8(bits.val[1], 4), mhb));
        b1.val[2] = vorrq_u8(b1.val[2], vandq_u8(vshlq_n_u8(bits.val[0], 3), mhb));
        b1.val[3] = vorrq_u8(b1.val[3], vandq_u8(vshlq_n_u8(bits.val[1], 3), mhb));

        b2.val[0] = vorrq_u8(b2.val[0], vandq_u8(vshlq_n_u8(bits.val[0], 2), mhb));
        b2.val[1] = vorrq_u8(b2.val[1], vandq_u8(vshlq_n_u8(bits.val[1], 2), mhb));
        b2.val[2] = vorrq_u8(b2.val[2], vandq_u8(vshlq_n_u8(bits.val[0], 1), mhb));
        b2.val[3] = vorrq_u8(b2.val[3], vandq_u8(vshlq_n_u8(bits.val[1], 1), mhb));

        if (do_shift) {
            bits.val[0] = vshrq_n_u8(bits.val[0], 4);
            bits.val[1] = vshrq_n_u8(bits.val[1], 4);
        }
    }
};

struct HighBit3 {
    const uint8x16_t mhb = vdupq_n_u8(0x04);
    uint8x16x2_t bits;
    inline void apply(uint8x16x4_t& b1, uint8x16x4_t& b2, bool do_shift) {
        b1.val[0] = vorrq_u8(b1.val[0], vandq_u8(vshlq_n_u8(bits.val[0], 2), mhb));
        b1.val[1] = vorrq_u8(b1.val[1], vandq_u8(vshlq_n_u8(bits.val[1], 2), mhb));
        b1.val[2] = vorrq_u8(b1.val[2], vandq_u8(vshlq_n_u8(bits.val[0], 1), mhb));
        b1.val[3] = vorrq_u8(b1.val[3], vandq_u8(vshlq_n_u8(bits.val[1], 1), mhb));

        b2.val[0] = vorrq_u8(b2.val[0], vandq_u8(bits.val[0], mhb));
        b2.val[1] = vorrq_u8(b2.val[1], vandq_u8(bits.val[1], mhb));
        b2.val[2] = vorrq_u8(b2.val[2], vandq_u8(vshrq_n_u8(bits.val[0], 1), mhb));
        b2.val[3] = vorrq_u8(b2.val[3], vandq_u8(vshrq_n_u8(bits.val[1], 1), mhb));

        if (do_shift) {
            bits.val[0] = vshrq_n_u8(bits.val[0], 4);
            bits.val[1] = vshrq_n_u8(bits.val[1], 4);
        }
    }
};

struct DequantizerQ5K final : public BaseDequantizer<block_q5_K> {
    DequantizerQ5K(const void * vx, size_t bx, int nrc) : BaseDequantizer(vx, bx, nrc) {}

    constexpr static int num_blocks() { return 8; }
    constexpr static bool should_scale_quants() { return false; }

    template <typename Q8>
    inline int32x4x2_t new_block(int i, const Q8& q8, float32x4_t * acc) {
        d = GGML_FP16_TO_FP32(x[i].d);
        h.bits = vld1q_u8_x2(x[i].qh);
        return s8.process_scales_mins(x[i], q8, i, acc);
    }
    inline float32x4x4_t new_block(int i) {
        d = GGML_FP16_TO_FP32(x[i].d);
        float m = -GGML_FP16_TO_FP32(x[i].dmin);
        h.bits = vld1q_u8_x2(x[i].qh);
        return s8.make_scales(d, m, x[i].scales);
    }
    inline void prepare(int i, int j) {
        if (nrc == 1) bits.prepare_v2(x[i].qs+64*j);
        else bits.prepare(x[i].qs+64*j);
        h.apply(bits.b1, bits.b2, j == 0);
    }

    Q4bits bits;
    HighBit5 h;
    Scales8 s8;

    uint8x16x2_t hbits;

};

inline int32x4x4_t make_wider(const int16x8x2_t& scales16) {
    int32x4x4_t scales = {
        vmovl_s16(vget_low_s16 (scales16.val[0])),
        vmovl_s16(vget_high_s16(scales16.val[0])),
        vmovl_s16(vget_low_s16 (scales16.val[1])),
        vmovl_s16(vget_high_s16(scales16.val[1])),
    };
    return scales;
}

template <typename Q8>
inline int32x4x4_t process_scales_mins_16(const int8x16_t& scales8, const Q8& q8, float32x4_t * acc, int i, float c) {
    int16x8x2_t scales16;
    scales16.val[0] = vmovl_s8(vget_low_s8(scales8));
    scales16.val[1] = vmovl_s8(vget_high_s8(scales8));
    accum_mins_16(scales16, q8, acc, i, c);
    return make_wider(scales16);
}

struct DequantizerQ6K final : public BaseDequantizer<block_q6_K> {
    DequantizerQ6K(const void * vx, size_t bx, int nrc) : BaseDequantizer(vx, bx, nrc) {}

    constexpr static int num_blocks() { return 16; }
    constexpr static bool should_scale_quants() { return false; }

    template <typename Q8>
    inline int32x4x4_t new_block(int i, const Q8& q8, float32x4_t * acc) {
        d = GGML_FP16_TO_FP32(x[i].d);
        return process_scales_mins_16(vld1q_s8(x[i].scales), q8, acc, i, -32.f*d);
    }
    inline float32x4x4_t new_block(int i) {
        d = GGML_FP16_TO_FP32(x[i].d);
        auto vd = vdupq_n_f32(d);
        auto scales8 = vld1q_s8(x[i].scales);
        auto scales16_1 = vmovl_s8(vget_low_s8 (scales8));
        auto scales16_2 = vmovl_s8(vget_high_s8(scales8));
        return { vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_low_s16 (scales16_1)))),
                 vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_high_s16(scales16_1)))),
                 vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_low_s16 (scales16_2)))),
                 vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_high_s16(scales16_2)))) };
    }

    inline void prepare(int i, int j) {

        auto hbits = vld1q_u8_x2(x[i].qh + 32*j);

        bits.prepare64(x[i].ql+64*j);
        bits.b1.val[0] = vorrq_u8(bits.b1.val[0], vandq_u8(vshlq_n_u8(hbits.val[0], 4), mhb));
        bits.b1.val[1] = vorrq_u8(bits.b1.val[1], vandq_u8(vshlq_n_u8(hbits.val[1], 4), mhb));
        bits.b1.val[2] = vorrq_u8(bits.b1.val[2], vandq_u8(vshlq_n_u8(hbits.val[0], 2), mhb));
        bits.b1.val[3] = vorrq_u8(bits.b1.val[3], vandq_u8(vshlq_n_u8(hbits.val[1], 2), mhb));

        bits.b2.val[0] = vorrq_u8(bits.b2.val[0], vandq_u8(hbits.val[0], mhb));
        bits.b2.val[1] = vorrq_u8(bits.b2.val[1], vandq_u8(hbits.val[1], mhb));
        bits.b2.val[2] = vorrq_u8(bits.b2.val[2], vandq_u8(vshrq_n_u8(hbits.val[0], 2), mhb));
        bits.b2.val[3] = vorrq_u8(bits.b2.val[3], vandq_u8(vshrq_n_u8(hbits.val[1], 2), mhb));

    }

    inline void prepare_signed(int i, int j) {
        prepare(i, j);
        auto m32 = vdupq_n_s8(-32);
        for (int k = 0; k < 4; ++k) {
            bits.b1.val[k] = vaddq_s8(bits.b1.val[k], m32);
            bits.b2.val[k] = vaddq_s8(bits.b2.val[k], m32);
        }
    }

    Q4bits bits;

    const uint8x16_t mhb = vdupq_n_u8(0x30);

};

struct DequantizerQ3K final : public BaseDequantizer<block_q3_K> {
    DequantizerQ3K(const void * vx, size_t bx, int nrc) : BaseDequantizer(vx, bx, nrc) {}

    constexpr static int num_blocks() { return 16; }
    constexpr static bool should_scale_quants() { return false; }

    template <typename Q8>
    inline int32x4x4_t new_block(int i, const Q8& q8, float32x4_t * acc) {
        d = GGML_FP16_TO_FP32(x[i].d);
        h.bits = vld1q_u8_x2(x[i].hmask);
        mask = vdupq_n_u8(0x01);
        const uint16_t * sc16 = (const uint16_t *)x[i].scales;
        uint32_t aux0 = (uint32_t) sc16[0] | ((uint32_t) sc16[1] << 16);
        uint32_t aux1 = (uint32_t) sc16[2] | ((uint32_t) sc16[3] << 16);
        uint32_t aux2 = (uint32_t) sc16[4] | ((uint32_t) sc16[5] << 16);
        aux32[0] =  (aux0       & 0x0f0f0f0f) | ((aux2 << 4) & 0x30303030);
        aux32[1] =  (aux1       & 0x0f0f0f0f) | ((aux2 << 2) & 0x30303030);
        aux32[2] = ((aux0 >> 4) & 0x0f0f0f0f) | ((aux2 >> 0) & 0x30303030);
        aux32[3] = ((aux1 >> 4) & 0x0f0f0f0f) | ((aux2 >> 2) & 0x30303030);
        auto scales8 = vaddq_s8(vld1q_s8((const int8_t *)aux32), vdupq_n_s8(-32));
        if (nrc > 1) {
            return process_scales_mins_16(scales8, q8, acc, i, -4.f*d);
        }
        int16x8x2_t scales16;
        scales16.val[0] = vmovl_s8(vget_low_s8(scales8));
        scales16.val[1] = vmovl_s8(vget_high_s8(scales8));
        return make_wider(scales16);
    }

    inline void prepare(int i, int j) {
        bits.prepare(x[i].qs+32*j);
        if (nrc > 1) {
            h.apply(bits.b1, bits.b2, j == 0);
        } else {
            auto minus4 = vdupq_n_u8(0xfc);
            auto zero = vdupq_n_u8(0);
            bits.b1.val[0] = vorrq_u8(bits.b1.val[0], vandq_u8(minus4, vceqq_u8(vandq_u8(h.bits.val[0], mask), zero)));
            bits.b1.val[1] = vorrq_u8(bits.b1.val[1], vandq_u8(minus4, vceqq_u8(vandq_u8(h.bits.val[1], mask), zero)));
            mask = vshlq_n_u8(mask, 1);
            bits.b1.val[2] = vorrq_u8(bits.b1.val[2], vandq_u8(minus4, vceqq_u8(vandq_u8(h.bits.val[0], mask), zero)));
            bits.b1.val[3] = vorrq_u8(bits.b1.val[3], vandq_u8(minus4, vceqq_u8(vandq_u8(h.bits.val[1], mask), zero)));
            mask = vshlq_n_u8(mask, 1);
            bits.b2.val[0] = vorrq_u8(bits.b2.val[0], vandq_u8(minus4, vceqq_u8(vandq_u8(h.bits.val[0], mask), zero)));
            bits.b2.val[1] = vorrq_u8(bits.b2.val[1], vandq_u8(minus4, vceqq_u8(vandq_u8(h.bits.val[1], mask), zero)));
            mask = vshlq_n_u8(mask, 1);
            bits.b2.val[2] = vorrq_u8(bits.b2.val[2], vandq_u8(minus4, vceqq_u8(vandq_u8(h.bits.val[0], mask), zero)));
            bits.b2.val[3] = vorrq_u8(bits.b2.val[3], vandq_u8(minus4, vceqq_u8(vandq_u8(h.bits.val[1], mask), zero)));
            mask = vshlq_n_u8(mask, 1);
        }
    }

    uint32_t aux32[4];

    Q2bits bits;

    uint8x16_t mask;
    HighBit3 h;

};

struct DequantizerQ2K final : public BaseDequantizer<block_q2_K> {
    DequantizerQ2K(const void * vx, size_t bx, int nrc) : BaseDequantizer(vx, bx, nrc) {}

    constexpr static int num_blocks() { return 16; }
    constexpr static bool should_scale_quants() { return true; }

    template <typename Q8>
    inline void process_scales(int i, const Q8& q8, float32x4_t * acc) {
        d = GGML_FP16_TO_FP32(x[i].d);
        auto scales_and_mins = vld1q_u8(x[i].scales);
        auto mins8 = vreinterpretq_s8_u8(vshrq_n_u8(scales_and_mins, 4));
        int16x8x2_t scales16;
        scales16.val[0] = vmovl_s8(vget_low_s8(mins8));
        scales16.val[1] = vmovl_s8(vget_high_s8(mins8));
        accum_mins_16(scales16, q8, acc, i, -GGML_FP16_TO_FP32(x[i].dmin));

        scales8 = vandq_u8(scales_and_mins, vdupq_n_u8(0xf));
    }

    template <typename Q8>
    inline int32x4x4_t new_block(int i, const Q8& q8, float32x4_t * acc) {
        process_scales(i, q8, acc);
        int16x8x2_t scales16;
        scales16.val[0] = vmovl_s8(vget_low_s8(vreinterpretq_s8_u8(scales8)));
        scales16.val[1] = vmovl_s8(vget_high_s8(vreinterpretq_s8_u8(scales8)));
        return make_wider(scales16);
    }

    template <typename Q8>
    inline void compute(const Q8& q8, int i, int j, int32x4_t * sumi) {
        auto m1 = vdupq_n_u8(1);
        auto shuffle = vdupq_n_u8(8*j);
        bits.b1.val[0] = vmulq_u8(bits.b1.val[0], vqtbl1q_u8(scales8, shuffle)); shuffle = vaddq_u8(shuffle, m1);
        bits.b1.val[1] = vmulq_u8(bits.b1.val[1], vqtbl1q_u8(scales8, shuffle)); shuffle = vaddq_u8(shuffle, m1);
        bits.b1.val[2] = vmulq_u8(bits.b1.val[2], vqtbl1q_u8(scales8, shuffle)); shuffle = vaddq_u8(shuffle, m1);
        bits.b1.val[3] = vmulq_u8(bits.b1.val[3], vqtbl1q_u8(scales8, shuffle)); shuffle = vaddq_u8(shuffle, m1);
        bits.b2.val[0] = vmulq_u8(bits.b2.val[0], vqtbl1q_u8(scales8, shuffle)); shuffle = vaddq_u8(shuffle, m1);
        bits.b2.val[1] = vmulq_u8(bits.b2.val[1], vqtbl1q_u8(scales8, shuffle)); shuffle = vaddq_u8(shuffle, m1);
        bits.b2.val[2] = vmulq_u8(bits.b2.val[2], vqtbl1q_u8(scales8, shuffle)); shuffle = vaddq_u8(shuffle, m1);
        bits.b2.val[3] = vmulq_u8(bits.b2.val[3], vqtbl1q_u8(scales8, shuffle)); shuffle = vaddq_u8(shuffle, m1);
        for (int iy = 0; iy < Q8::nrc_y; ++iy) {
            auto q8b_1 = q8.load_quants(iy, i, 4*j+0);
            sumi[iy] = ggml_vdotq_s32(ggml_vdotq_s32(sumi[iy], vreinterpretq_s8_u8(bits.b1.val[0]), q8b_1.val[0]),
                    vreinterpretq_s8_u8(bits.b1.val[1]), q8b_1.val[1]);

            auto q8b_2 = q8.load_quants(iy, i, 4*j+1);
            sumi[iy] = ggml_vdotq_s32(ggml_vdotq_s32(sumi[iy], vreinterpretq_s8_u8(bits.b1.val[2]), q8b_2.val[0]),
                    vreinterpretq_s8_u8(bits.b1.val[3]), q8b_2.val[1]);

            auto q8b_3 = q8.load_quants(iy, i, 4*j+2);
            sumi[iy] = ggml_vdotq_s32(ggml_vdotq_s32(sumi[iy], vreinterpretq_s8_u8(bits.b2.val[0]), q8b_3.val[0]),
                    vreinterpretq_s8_u8(bits.b2.val[1]), q8b_3.val[1]);

            auto q8b_4 = q8.load_quants(iy, i, 4*j+3);
            sumi[iy] = ggml_vdotq_s32(ggml_vdotq_s32(sumi[iy], vreinterpretq_s8_u8(bits.b2.val[2]), q8b_4.val[0]),
                    vreinterpretq_s8_u8(bits.b2.val[3]), q8b_4.val[1]);
        }
    }

    inline void prepare(int i, int j) {
        bits.prepare(x[i].qs+32*j);
    }

    uint32_t aux32[4];

    uint8x16_t scales8;

    Q2bits bits;

};

struct DequantizerIQ4XS final : public BaseDequantizer<block_iq4_xs> {

    static int8x16_t load_values() {
        static const int8_t iq4nl_values[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        return vld1q_s8(iq4nl_values);
    }

    DequantizerIQ4XS(const void * vx, size_t bx, int nrc) : BaseDequantizer(vx, bx, nrc), values(load_values()) {}

    constexpr static int num_blocks() { return 8; }
    constexpr static bool should_scale_quants() { return false; }

    inline void new_row(int ix) { x = (const block_iq4_xs *)((const char *)vx + bx*ix); }

    template <typename Q8>
    inline int32x4x2_t new_block(int i, const Q8& q8, float32x4_t * acc) {
        (void)q8;
        (void)acc;
        d = GGML_FP16_TO_FP32(x[i].d);
        const uint16_t scales_h = x[i].scales_h;
        const uint16_t * scales_l = (const uint16_t *)x[i].scales_l;
        aux32[0] = (uint32_t) scales_l[0] | ((uint32_t) scales_l[1] << 16);
        aux32[1] = aux32[0] >> 4;
        // scl is ordered as 0, 2, 4, 6, 1, 3, 5, 7
        uint8x8_t scl8 = vand_u8(vld1_u8((const uint8_t *)aux32), vdup_n_u8(0xf));
        uint16_t * aux16 = (uint16_t *)aux32;
        aux16[0] = scales_h << 4; aux16[1] = scales_h << 2; aux16[2] = scales_h; aux16[3] = scales_h >> 2;
        // sch is ordered as 0, 4, 1, 5, 2, 6, 3, 7
        uint8x8_t sch8 = vand_u8(vld1_u8((const uint8_t *)aux16), vdup_n_u8(0x30));
        int8x8_t scales8 = vadd_s8(vreinterpret_s8_u8(vorr_u8(scl8, vtbl1_u8(sch8, vreinterpret_u8_u32(hshuff)))), vdup_n_s8(-32));
        // shuffle 0, 2, 4, 6, 1, 3, 5, 7 -> 0, 1, 2, 3, 4, 5, 6, 7
        scales8 = vtbl1_s8(scales8, vreinterpret_s8_u32(hshuff));
        int16x8_t scales16 = vmovl_s8(scales8);
        int32x4x2_t scales = {vmovl_s16(vget_low_s16(scales16)), vmovl_s16(vget_high_s16(scales16))};
        return scales;
    }
    inline void prepare(int i, int j) {
        bits.prepare16(x[i].qs+64*j);
        //if (nrc == 1) {
        //    bits.prepare16_v2(x[i].qs+64*j);
        //} else {
        //    bits.prepare16(x[i].qs+64*j);
        //}
        for (int k = 0; k < 4; ++k) {
            bits.b1.val[k] = vreinterpretq_u8_s8(vqtbl1q_s8(values, bits.b1.val[k]));
            bits.b2.val[k] = vreinterpretq_u8_s8(vqtbl1q_s8(values, bits.b2.val[k]));
        }
    }

    Q4bits bits;
    const int8x16_t values;
    uint32_t aux32[2];

    constexpr static uint32x2_t hshuff = {0x05010400, 0x07030602};

};

IQK_ALWAYS_INLINE void prepare_q4_k_quants(const uint8x16_t& m4, const uint8x16x4_t& bits, int8x16_t * qx) {
    qx[0] = vandq_u8(bits.val[0], m4);   //  0...3 from the 4 rows
    qx[1] = vandq_u8(bits.val[1], m4);   // 16..19
    qx[2] = vandq_u8(bits.val[2], m4);   //  4...7
    qx[3] = vandq_u8(bits.val[3], m4);   // 20..23
    qx[4] = vshrq_n_u8(bits.val[0], 4);  //  8..11
    qx[5] = vshrq_n_u8(bits.val[1], 4);  // 24..27
    qx[6] = vshrq_n_u8(bits.val[2], 4);  // 12..15
    qx[7] = vshrq_n_u8(bits.val[3], 4);  // 28..31
}

template <int nrc_y>
void mul_mat_q2_k_r4_q8_k(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%4 == 0);
    Q8<nrc_y, block_q8_K> q8(info);
    auto mf = vdupq_n_u8(0x0f);
    auto m03 = vdupq_n_u8(0x03);
    int nbl = n / QK_K;
    int8x16_t qx[4];
    float32x4_t acc[nrc_y] = {};
    int16x8x4_t i16scales;
    for (int ix = 0; ix < nrc_x; ix += 4) {
        const block_q2_k_r4 * iq2 = (const block_q2_k_r4 *)((const char *)vx + ix*bx);
        for (int ibl = 0; ibl < nbl; ++ibl) {
            int32x4_t isum[nrc_y] = {};
            auto d4 = vcvt_f32_f16(vld1_f16((const float16_t *)iq2[ibl].d));
            auto m4 = vmulq_f32(vdupq_n_f32(-1.f), vcvt_f32_f16(vld1_f16((const float16_t *)iq2[ibl].d+4)));
            for (int is = 0; is < 2; ++is) {
                auto sl = vld1q_u8_x2(iq2[ibl].scales + 32*is);
                auto m = vshrq_n_u8(sl.val[0], 4);
                i16scales.val[0] = vmovl_u8(vget_low_u8 (m));
                i16scales.val[1] = vmovl_u8(vget_high_u8(m));
                m = vshrq_n_u8(sl.val[1], 4);
                i16scales.val[2] = vmovl_u8(vget_low_u8 (m));
                i16scales.val[3] = vmovl_u8(vget_high_u8(m));
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto sumi = vdupq_n_s32(0);
                    auto bsums = vld1q_s16(q8.y[iy][ibl].bsums + 8*is);
                    auto b8 = vget_low_s16(bsums);
                    //auto bsums = q8.load_bsums(iy, ibl);
                    //auto b8 = vget_low_s16(bsums.val[0]);
                    sumi = vmlal_lane_s16(sumi, vget_low_s16 (i16scales.val[0]), b8, 0);
                    sumi = vmlal_lane_s16(sumi, vget_high_s16(i16scales.val[0]), b8, 1);
                    sumi = vmlal_lane_s16(sumi, vget_low_s16 (i16scales.val[1]), b8, 2);
                    sumi = vmlal_lane_s16(sumi, vget_high_s16(i16scales.val[1]), b8, 3);
                    b8 = vget_high_s16(bsums);
                    sumi = vmlal_lane_s16(sumi, vget_low_s16 (i16scales.val[2]), b8, 0);
                    sumi = vmlal_lane_s16(sumi, vget_high_s16(i16scales.val[2]), b8, 1);
                    sumi = vmlal_lane_s16(sumi, vget_low_s16 (i16scales.val[3]), b8, 2);
                    sumi = vmlal_lane_s16(sumi, vget_high_s16(i16scales.val[3]), b8, 3);
                    acc[iy] = vfmaq_f32(acc[iy], vmulq_f32(m4, vdupq_n_f32(q8.scale(iy, ibl))), vcvtq_f32_s32(sumi));
                }
                m = vandq_u8(sl.val[0], mf);
                i16scales.val[0] = vmovl_u8(vget_low_u8 (m));
                i16scales.val[1] = vmovl_u8(vget_high_u8(m));
                m = vandq_u8(sl.val[1], mf);
                i16scales.val[2] = vmovl_u8(vget_low_u8 (m));
                i16scales.val[3] = vmovl_u8(vget_high_u8(m));
                for (int ib = 0; ib < 4; ++ib) {
                    auto bits = vld1q_u8_x2(iq2[ibl].qs + 128*is + 32*ib);
                    auto scales = vmovl_s16(vget_low_s16 (i16scales.val[ib]));
                    qx[0] = vreinterpretq_s8_u8(vandq_u8(           bits.val[0],     m03));
                    qx[1] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bits.val[0], 2), m03));
                    qx[2] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bits.val[0], 4), m03));
                    qx[3] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bits.val[0], 6), m03));
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        auto y = vld1q_s8(q8.y[iy][ibl].qs+128*is+32*ib);
                        auto sumi = interleaved_dotq(qx, y);
                        isum[iy] = vmlaq_s32(isum[iy], scales, sumi);
                    }
                    scales = vmovl_s16(vget_high_s16(i16scales.val[ib]));
                    qx[0] = vreinterpretq_s8_u8(vandq_u8(           bits.val[1],     m03));
                    qx[1] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bits.val[1], 2), m03));
                    qx[2] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bits.val[1], 4), m03));
                    qx[3] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bits.val[1], 6), m03));
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        auto y = vld1q_s8(q8.y[iy][ibl].qs+128*is+32*ib+16);
                        auto sumi = interleaved_dotq(qx, y);
                        isum[iy] = vmlaq_s32(isum[iy], scales, sumi);
                    }
                }
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                acc[iy] = vfmaq_f32(acc[iy], vmulq_f32(d4, vdupq_n_f32(q8.scale(iy, ibl))), vcvtq_f32_s32(isum[iy]));
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, acc[iy]);
            acc[iy] = vdupq_n_f32(0.f);
        }
    }
}

template <int nrc_y>
void mul_mat_q3_k_r4_q8_k(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%4 == 0);
    Q8<nrc_y, block_q8_K> q8(info);
    auto mf = vdupq_n_u8(0x0f);
    auto m30 = vdupq_n_u8(0x30);
    auto m32 = vdupq_n_s8(-32);
    auto m03 = vdupq_n_u8(0x03);
    auto m04 = vdupq_n_u8(0x04);
    int nbl = n / QK_K;
    int8x16_t qx[4];
    float32x4_t acc[nrc_y] = {};
    int8x16x4_t i8scales;
    int16x8x4_t i16scales;
    for (int ix = 0; ix < nrc_x; ix += 4) {
        const block_q3_k_r4 * iq3 = (const block_q3_k_r4 *)((const char *)vx + ix*bx);
        for (int ibl = 0; ibl < nbl; ++ibl) {
            int32x4_t isum[nrc_y] = {};
            auto d4 = vcvt_f32_f16(vld1_f16((const float16_t *)iq3[ibl].d));
            auto sl = vld1q_u8_x2(iq3[ibl].scales_l);
            auto sh = vld1q_u8(iq3[ibl].scales_h);
            i8scales.val[0] = vaddq_s8(m32, vorrq_u8(vandq_u8(sl.val[0],  mf), vandq_u8(vshlq_n_u8(sh, 4), m30)));
            i8scales.val[1] = vaddq_s8(m32, vorrq_u8(vandq_u8(sl.val[1],  mf), vandq_u8(vshlq_n_u8(sh, 2), m30)));
            i8scales.val[2] = vaddq_s8(m32, vorrq_u8(vshrq_n_u8(sl.val[0], 4), vandq_u8(sh, m30)));
            i8scales.val[3] = vaddq_s8(m32, vorrq_u8(vshrq_n_u8(sl.val[1], 4), vandq_u8(vshrq_n_u8(sh, 2), m30)));
            for (int is = 0; is < 2; ++is) {
                i16scales.val[0] = vmovl_s8(vget_low_s8 (i8scales.val[2*is+0]));
                i16scales.val[1] = vmovl_s8(vget_high_s8(i8scales.val[2*is+0]));
                i16scales.val[2] = vmovl_s8(vget_low_s8 (i8scales.val[2*is+1]));
                i16scales.val[3] = vmovl_s8(vget_high_s8(i8scales.val[2*is+1]));
                for (int ib = 0; ib < 4; ++ib) {
                    auto lbits = vld1q_u8_x2(iq3[ibl].qs + 128*is + 32*ib);
                    auto hbits = vld1q_u8(iq3[ibl].qh + 64*is + 16*ib);
                    hbits = veorq_u8(hbits, vdupq_n_u8(0xff));
                    auto scales = vmovl_s16(vget_low_s16 (i16scales.val[ib]));
                    qx[0] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(           lbits.val[0],     m03)), vreinterpretq_s8_u8(vandq_u8(m04, vshlq_n_u8(hbits, 2))));
                    qx[1] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(lbits.val[0], 2), m03)), vreinterpretq_s8_u8(vandq_u8(m04, vshlq_n_u8(hbits, 1))));
                    qx[2] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(lbits.val[0], 4), m03)), vreinterpretq_s8_u8(vandq_u8(m04, hbits)));
                    qx[3] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(lbits.val[0], 6), m03)), vreinterpretq_s8_u8(vandq_u8(m04, vshrq_n_u8(hbits, 1))));
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        auto y = vld1q_s8(q8.y[iy][ibl].qs+128*is+32*ib);
                        auto sumi = interleaved_dotq(qx, y);
                        isum[iy] = vmlaq_s32(isum[iy], scales, sumi);
                    }
                    scales = vmovl_s16(vget_high_s16(i16scales.val[ib]));
                    qx[0] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(           lbits.val[1],     m03)), vreinterpretq_s8_u8(vandq_u8(m04, vshrq_n_u8(hbits, 2))));
                    qx[1] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(lbits.val[1], 2), m03)), vreinterpretq_s8_u8(vandq_u8(m04, vshrq_n_u8(hbits, 3))));
                    qx[2] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(lbits.val[1], 4), m03)), vreinterpretq_s8_u8(vandq_u8(m04, vshrq_n_u8(hbits, 4))));
                    qx[3] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(lbits.val[1], 6), m03)), vreinterpretq_s8_u8(vandq_u8(m04, vshrq_n_u8(hbits, 5))));
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        auto y = vld1q_s8(q8.y[iy][ibl].qs+128*is+32*ib+16);
                        auto sumi = interleaved_dotq(qx, y);
                        isum[iy] = vmlaq_s32(isum[iy], scales, sumi);
                    }
                }
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                acc[iy] = vfmaq_f32(acc[iy], vmulq_f32(d4, vdupq_n_f32(q8.scale(iy, ibl))), vcvtq_f32_s32(isum[iy]));
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, acc[iy]);
            acc[iy] = vdupq_n_f32(0.f);
        }
    }
}

template <int nrc_y>
void mul_mat_q4_k_r4_q8_k(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%4 == 0);
    Q8<nrc_y, block_q8_K> q8(info);
    auto mf = vdupq_n_u8(0xf);
    auto m3 = vdupq_n_u8(0x30);
    int nbl = n / QK_K;
    int8x16_t qx[8];
    int8x16x2_t iscales;
    int32x4x4_t scales;
    float32x4_t acc[nrc_y] = {};
    for (int ix = 0; ix < nrc_x; ix += 4) {
        const block_q4_k_r4 * iq4 = (const block_q4_k_r4 *)((const char *)vx + ix*bx);
        for (int ibl = 0; ibl < nbl; ++ibl) {
            auto d4 = vcvt_f32_f16(vld1_f16((const float16_t *)iq4[ibl].d));
            auto m4 = vcvt_f32_f16(vld1_f16((const float16_t *)iq4[ibl].d+4));
            m4 = vmulq_f32(m4, vdupq_n_f32(-1.f));
            auto sl = vld1q_u8_x2(iq4[ibl].scales_l);
            auto sh = vld1q_u8(iq4[ibl].scales_h);
            iscales.val[0] = vorrq_u8(vshrq_n_u8(sl.val[0], 4), vandq_u8(vshlq_n_u8(sh, 2), m3));
            iscales.val[1] = vorrq_u8(vshrq_n_u8(sl.val[1], 4), vandq_u8(vshrq_n_u8(sh, 2), m3));
            for (int is = 0; is < 2; ++is) {
                auto iscales16_1 = vmovl_s8(vget_low_s8(iscales.val[is]));
                auto iscales16_2 = vmovl_s8(vget_high_s8(iscales.val[is]));
                float32x4x4_t fscales;
                fscales.val[0] = vmulq_f32(m4, vcvtq_f32_s32(vmovl_s16(vget_low_s16(iscales16_1))));
                fscales.val[1] = vmulq_f32(m4, vcvtq_f32_s32(vmovl_s16(vget_high_s16(iscales16_1))));
                fscales.val[2] = vmulq_f32(m4, vcvtq_f32_s32(vmovl_s16(vget_low_s16(iscales16_2))));
                fscales.val[3] = vmulq_f32(m4, vcvtq_f32_s32(vmovl_s16(vget_high_s16(iscales16_2))));
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto m8 = vld1q_f32((const float *)q8.y[iy][ibl].bsums + 4*is);
                    acc[iy] = vmlaq_laneq_f32(acc[iy], fscales.val[0], m8, 0);
                    acc[iy] = vmlaq_laneq_f32(acc[iy], fscales.val[1], m8, 1);
                    acc[iy] = vmlaq_laneq_f32(acc[iy], fscales.val[2], m8, 2);
                    acc[iy] = vmlaq_laneq_f32(acc[iy], fscales.val[3], m8, 3);
                }
            }
            iscales.val[0] = vorrq_u8(vandq_u8(sl.val[0], mf), vandq_u8(vshlq_n_u8(sh, 4), m3));
            iscales.val[1] = vorrq_u8(vandq_u8(sl.val[1], mf), vandq_u8(sh, m3));
            int32x4_t isum[nrc_y] = {};
            for (int is = 0; is < 2; ++is) {
                auto iscales16_1 = vmovl_s8(vget_low_s8(iscales.val[is]));
                auto iscales16_2 = vmovl_s8(vget_high_s8(iscales.val[is]));
                scales.val[0] = vmovl_s16(vget_low_s16(iscales16_1));
                scales.val[1] = vmovl_s16(vget_high_s16(iscales16_1));
                scales.val[2] = vmovl_s16(vget_low_s16(iscales16_2));
                scales.val[3] = vmovl_s16(vget_high_s16(iscales16_2));
                for (int ib = 0; ib < 4; ++ib) {
                    auto bits = vld1q_u8_x4(iq4[ibl].qs + 256*is + 64*ib);
                    prepare_q4_k_quants(mf, bits, qx);
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        auto y = vld1q_s8_x2(q8.y[iy][ibl].qs+128*is+32*ib);
                        auto sumi = interleaved_dotq(qx, y);
                        isum[iy] = vmlaq_s32(isum[iy], scales.val[ib], sumi);
                    }
                }
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                acc[iy] = vfmaq_f32(acc[iy], vmulq_f32(d4, vdupq_n_f32(q8.scale(iy, ibl))), vcvtq_f32_s32(isum[iy]));
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, acc[iy]);
            acc[iy] = vdupq_n_f32(0.f);
        }
    }
}

template <int nrc_y>
void mul_mat_q5_k_r4_q8_k(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%4 == 0);
    Q8<nrc_y, block_q8_K> q8(info);
    auto mf = vdupq_n_u8(0xf);
    auto m30 = vdupq_n_u8(0x30);
    auto m10 = vdupq_n_u8(0x10);
    int nbl = n / QK_K;
    int8x16_t qx[8];
    int8x16x2_t iscales;
    int32x4x4_t scales;
    float32x4_t acc[nrc_y] = {};
    for (int ix = 0; ix < nrc_x; ix += 4) {
        const block_q5_k_r4 * iq5 = (const block_q5_k_r4 *)((const char *)vx + ix*bx);
        for (int ibl = 0; ibl < nbl; ++ibl) {
            auto d4 = vcvt_f32_f16(vld1_f16((const float16_t *)iq5[ibl].d));
            auto m4 = vcvt_f32_f16(vld1_f16((const float16_t *)iq5[ibl].d+4));
            m4 = vmulq_f32(m4, vdupq_n_f32(-1.f));
            auto sl = vld1q_u8_x2(iq5[ibl].scales_l);
            auto sh = vld1q_u8(iq5[ibl].scales_h);
            iscales.val[0] = vorrq_u8(vshrq_n_u8(sl.val[0], 4), vandq_u8(vshlq_n_u8(sh, 2), m30));
            iscales.val[1] = vorrq_u8(vshrq_n_u8(sl.val[1], 4), vandq_u8(vshrq_n_u8(sh, 2), m30));
            for (int is = 0; is < 2; ++is) {
                auto iscales16_1 = vmovl_s8(vget_low_s8(iscales.val[is]));
                auto iscales16_2 = vmovl_s8(vget_high_s8(iscales.val[is]));
                float32x4x4_t fscales;
                fscales.val[0] = vmulq_f32(m4, vcvtq_f32_s32(vmovl_s16(vget_low_s16(iscales16_1))));
                fscales.val[1] = vmulq_f32(m4, vcvtq_f32_s32(vmovl_s16(vget_high_s16(iscales16_1))));
                fscales.val[2] = vmulq_f32(m4, vcvtq_f32_s32(vmovl_s16(vget_low_s16(iscales16_2))));
                fscales.val[3] = vmulq_f32(m4, vcvtq_f32_s32(vmovl_s16(vget_high_s16(iscales16_2))));
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto m8 = vld1q_f32((const float *)q8.y[iy][ibl].bsums + 4*is);
                    acc[iy] = vmlaq_laneq_f32(acc[iy], fscales.val[0], m8, 0);
                    acc[iy] = vmlaq_laneq_f32(acc[iy], fscales.val[1], m8, 1);
                    acc[iy] = vmlaq_laneq_f32(acc[iy], fscales.val[2], m8, 2);
                    acc[iy] = vmlaq_laneq_f32(acc[iy], fscales.val[3], m8, 3);
                }
            }
            iscales.val[0] = vorrq_u8(vandq_u8(sl.val[0], mf), vandq_u8(vshlq_n_u8(sh, 4), m30));
            iscales.val[1] = vorrq_u8(vandq_u8(sl.val[1], mf), vandq_u8(sh, m30));
            int32x4_t isum[nrc_y] = {};
            for (int is = 0; is < 2; ++is) {
                auto iscales16_1 = vmovl_s8(vget_low_s8(iscales.val[is]));
                auto iscales16_2 = vmovl_s8(vget_high_s8(iscales.val[is]));
                scales.val[0] = vmovl_s16(vget_low_s16(iscales16_1));
                scales.val[1] = vmovl_s16(vget_high_s16(iscales16_1));
                scales.val[2] = vmovl_s16(vget_low_s16(iscales16_2));
                scales.val[3] = vmovl_s16(vget_high_s16(iscales16_2));
                for (int ib = 0; ib < 4; ++ib) {
                    auto lbits = vld1q_u8_x4(iq5[ibl].qs + 256*is + 64*ib);
                    auto hbits2 = vld1q_u8(iq5[ibl].qh + 64*is + 16*ib);
                    auto hbits1 = vshlq_n_u8(hbits2, 4);
                    prepare_q4_k_quants(mf, lbits, qx);
                    qx[0] = vorrq_u8(qx[0], vandq_u8(m10, hbits1));
                    qx[1] = vorrq_u8(qx[1], vandq_u8(m10, hbits2));
                    qx[2] = vorrq_u8(qx[2], vandq_u8(m10, vshrq_n_u8(hbits1, 2)));
                    qx[3] = vorrq_u8(qx[3], vandq_u8(m10, vshrq_n_u8(hbits2, 2)));
                    qx[4] = vorrq_u8(qx[4], vandq_u8(m10, vshrq_n_u8(hbits1, 1)));
                    qx[5] = vorrq_u8(qx[5], vandq_u8(m10, vshrq_n_u8(hbits2, 1)));
                    qx[6] = vorrq_u8(qx[6], vandq_u8(m10, vshrq_n_u8(hbits1, 3)));
                    qx[7] = vorrq_u8(qx[7], vandq_u8(m10, vshrq_n_u8(hbits2, 3)));
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        auto y = vld1q_s8_x2(q8.y[iy][ibl].qs+128*is+32*ib);
                        auto sumi = interleaved_dotq(qx, y);
                        isum[iy] = vmlaq_s32(isum[iy], scales.val[ib], sumi);
                    }
                }
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                acc[iy] = vfmaq_f32(acc[iy], vmulq_f32(d4, vdupq_n_f32(q8.scale(iy, ibl))), vcvtq_f32_s32(isum[iy]));
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, acc[iy]);
            acc[iy] = vdupq_n_f32(0.f);
        }
    }
}

template <int nrc_y>
void mul_mat_q6_k_r4_q8_k(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%4 == 0);
    Q8<nrc_y, block_q8_K> q8(info);
    auto mf = vdupq_n_u8(0x0f);
    auto m3 = vdupq_n_u8(0x30);
    auto m32 = vdupq_n_s8(-32);
    int nbl = n / QK_K;
    int8x16_t qx[4];
    float32x4_t acc[nrc_y] = {};
    for (int ix = 0; ix < nrc_x; ix += 4) {
        const block_q6_k_r4 * iq6 = (const block_q6_k_r4 *)((const char *)vx + ix*bx);
        for (int ibl = 0; ibl < nbl; ++ibl) {
            auto d4 = vcvt_f32_f16(vld1_f16((const float16_t *)iq6[ibl].d));
            int32x4_t isum[nrc_y] = {};
            for (int is = 0; is < 2; ++is) {
                for (int ib = 0; ib < 4; ++ib) {
                    auto lbits = vld1q_u8_x4(iq6[ibl].ql + 256*is + 64*ib);
                    auto hbits = vld1q_u8(iq6[ibl].qh + 128*is + 32*ib);
                    auto iscales = vmovl_s8(vld1_s8(iq6[ibl].scales + 32*is + 8*ib));
                    auto scales = vmovl_s16(vget_low_s16(iscales));
                    qx[0] = vaddq_s8(m32, vorrq_u8(vandq_u8 (lbits.val[0], mf), vandq_u8(m3, vshlq_n_u8(hbits, 4))));
                    qx[1] = vaddq_s8(m32, vorrq_u8(vandq_u8 (lbits.val[2], mf), vandq_u8(m3, hbits)));
                    qx[2] = vaddq_s8(m32, vorrq_u8(vshrq_n_u8(lbits.val[0], 4), vandq_u8(m3, vshlq_n_u8(hbits, 2))));
                    qx[3] = vaddq_s8(m32, vorrq_u8(vshrq_n_u8(lbits.val[2], 4), vandq_u8(m3, vshrq_n_u8(hbits, 2))));
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        auto y = vld1q_s8(q8.y[iy][ibl].qs+128*is+32*ib);
                        auto sumi = interleaved_dotq(qx, y);
                        isum[iy] = vmlaq_s32(isum[iy], scales, sumi);
                    }
                    scales = vmovl_s16(vget_high_s16(iscales));
                    hbits = vld1q_u8(iq6[ibl].qh + 128*is + 32*ib + 16);
                    qx[0] = vaddq_s8(m32, vorrq_u8(vandq_u8 (lbits.val[1], mf), vandq_u8(m3, vshlq_n_u8(hbits, 4))));
                    qx[1] = vaddq_s8(m32, vorrq_u8(vandq_u8 (lbits.val[3], mf), vandq_u8(m3, hbits)));
                    qx[2] = vaddq_s8(m32, vorrq_u8(vshrq_n_u8(lbits.val[1], 4), vandq_u8(m3, vshlq_n_u8(hbits, 2))));
                    qx[3] = vaddq_s8(m32, vorrq_u8(vshrq_n_u8(lbits.val[3], 4), vandq_u8(m3, vshrq_n_u8(hbits, 2))));
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        auto y = vld1q_s8(q8.y[iy][ibl].qs+128*is+32*ib+16);
                        auto sumi = interleaved_dotq(qx, y);
                        isum[iy] = vmlaq_s32(isum[iy], scales, sumi);
                    }
                }
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                acc[iy] = vfmaq_f32(acc[iy], vmulq_f32(d4, vdupq_n_f32(q8.scale(iy, ibl))), vcvtq_f32_s32(isum[iy]));
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, acc[iy]);
            acc[iy] = vdupq_n_f32(0.f);
        }
    }
}

template <int nrc_y>
void mul_mat_q8_k_r8_q8_k(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%8 == 0);
    Q8<nrc_y, block_q8_K> q8(info);
    int nbl = n / QK_K;
    float32x4_t acc[2*nrc_y] = {};
    for (int ix = 0; ix < nrc_x; ix += 8) {
        const block_q8_k_r8 * iq8 = (const block_q8_k_r8 *)((const char *)vx + ix*bx);
        for (int ibl = 0; ibl < nbl; ++ibl) {
            auto d4l = vcvt_f32_f16(vld1_f16((const float16_t *)iq8[ibl].d+0));
            auto d4h = vcvt_f32_f16(vld1_f16((const float16_t *)iq8[ibl].d+4));
            int32x4_t isum[2*nrc_y] = {};
            for (int ib = 0; ib < QK_K/16; ++ib) {
                auto q1 = vld1q_s8_x4(iq8[ibl].qs + 128*ib +  0);
                auto q2 = vld1q_s8_x4(iq8[ibl].qs + 128*ib + 64);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto y = vld1q_s8(q8.y[iy][ibl].qs+16*ib);
                    isum[2*iy+0] = vdotq_laneq_s32(isum[2*iy+0], q1.val[0], y, 0);
                    isum[2*iy+1] = vdotq_laneq_s32(isum[2*iy+1], q1.val[1], y, 0);
                    isum[2*iy+0] = vdotq_laneq_s32(isum[2*iy+0], q1.val[2], y, 1);
                    isum[2*iy+1] = vdotq_laneq_s32(isum[2*iy+1], q1.val[3], y, 1);
                    isum[2*iy+0] = vdotq_laneq_s32(isum[2*iy+0], q2.val[0], y, 2);
                    isum[2*iy+1] = vdotq_laneq_s32(isum[2*iy+1], q2.val[1], y, 2);
                    isum[2*iy+0] = vdotq_laneq_s32(isum[2*iy+0], q2.val[2], y, 3);
                    isum[2*iy+1] = vdotq_laneq_s32(isum[2*iy+1], q2.val[3], y, 3);
                }
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto d8 = vdupq_n_f32(q8.scale(iy, ibl));
                acc[2*iy+0] = vfmaq_f32(acc[2*iy+0], vmulq_f32(d4l, d8), vcvtq_f32_s32(isum[2*iy+0]));
                acc[2*iy+1] = vfmaq_f32(acc[2*iy+1], vmulq_f32(d4h, d8), vcvtq_f32_s32(isum[2*iy+1]));
                // Why did I have this? It is plain wrong!
                //const float * bsum = (const float *)q8.y[iy][ibl].bsums;
                //auto m8 = vdupq_n_f32(-128.f*bsum[0]);
                //acc[2*iy+0] = vfmaq_f32(acc[2*iy+0], d4l, m8);
                //acc[2*iy+1] = vfmaq_f32(acc[2*iy+1], d4l, m8);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix+0, iy, acc[2*iy+0]);
            info.store(ix+4, iy, acc[2*iy+1]);
            acc[2*iy+0] = acc[2*iy+1] = vdupq_n_f32(0.f);
        }
    }
}

template <int nrc_y>
void mul_mat_iq4_xs_r8_q8_k(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%4 == 0);
    Q8<nrc_y, block_q8_K> q8(info);
    auto m4 = vdupq_n_u8(0xf);
    auto m3 = vdupq_n_u8(0x30);
    auto m32 = vdupq_n_s8(-32);
    auto values = vld1q_s8(iq4k_values);
    int nbl = n / QK_K;
    int8x16_t qx[8];
    int8x16x4_t iscales;
    int32x4x2_t scales;
    float32x4_t acc[2*nrc_y] = {};
    for (int ix = 0; ix < nrc_x; ix += 8) {
        const block_iq4_xs_r8 * iq4 = (const block_iq4_xs_r8 *)((const char *)vx + ix*bx);
        for (int ibl = 0; ibl < nbl; ++ibl) {
            auto d4_f16 = vld1q_f16((const float16_t *)iq4[ibl].d);
            auto d4l = vcvt_f32_f16(vget_low_f16 (d4_f16));
            auto d4h = vcvt_f32_f16(vget_high_f16(d4_f16));
            auto sl = vld1q_u8_x2(iq4[ibl].scales_l);
            auto sh = vld1q_u8(iq4[ibl].scales_h);
            iscales.val[0] = vaddq_s8(vorrq_u8(vandq_u8(sl.val[0], m4), vandq_u8(vshlq_n_u8(sh, 4), m3)), m32);
            iscales.val[1] = vaddq_s8(vorrq_u8(vandq_u8(sl.val[1], m4), vandq_u8(vshlq_n_u8(sh, 2), m3)), m32);
            iscales.val[2] = vaddq_s8(vorrq_u8(vshrq_n_u8(sl.val[0], 4), vandq_u8(sh, m3)), m32);
            iscales.val[3] = vaddq_s8(vorrq_u8(vshrq_n_u8(sl.val[1], 4), vandq_u8(vshrq_n_u8(sh, 2), m3)), m32);
            int32x4_t isum[nrc_y] = {};
            for (int ib64 = 0; ib64 < QK_K/64; ++ib64) {
                auto iscales16_1 = vmovl_s8(vget_low_s8(iscales.val[ib64]));
                auto iscales16_2 = vmovl_s8(vget_high_s8(iscales.val[ib64]));
                scales.val[0] = vmovl_s16(vget_low_s16(iscales16_1));
                scales.val[1] = vmovl_s16(vget_low_s16(iscales16_2));
                for (int l = 0; l < 2; ++l) {
                    uint8x16x2_t bits;
                    bits.val[0] = vld1q_u8(iq4[ibl].qs + 256*ib64 + 128*l);
                    bits.val[1] = vld1q_u8(iq4[ibl].qs + 256*ib64 + 128*l + 32);
                    prepare_iq4_nl_quants_r8(values, m4, bits, qx+0);
                    bits.val[0] = vld1q_u8(iq4[ibl].qs + 256*ib64 + 128*l + 64);
                    bits.val[1] = vld1q_u8(iq4[ibl].qs + 256*ib64 + 128*l + 96);
                    prepare_iq4_nl_quants_r8(values, m4, bits, qx+4);
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        auto y = vld1q_s8_x2(q8.y[iy][ibl].qs+64*ib64+32*l);
                        auto sumi = vdupq_n_s32(0);
                        sumi = vdotq_laneq_s32(sumi, qx[0], y.val[0], 0);
                        sumi = vdotq_laneq_s32(sumi, qx[1], y.val[0], 1);
                        sumi = vdotq_laneq_s32(sumi, qx[2], y.val[0], 2);
                        sumi = vdotq_laneq_s32(sumi, qx[3], y.val[0], 3);
                        sumi = vdotq_laneq_s32(sumi, qx[4], y.val[1], 0);
                        sumi = vdotq_laneq_s32(sumi, qx[5], y.val[1], 1);
                        sumi = vdotq_laneq_s32(sumi, qx[6], y.val[1], 2);
                        sumi = vdotq_laneq_s32(sumi, qx[7], y.val[1], 3);
                        isum[iy] = vmlaq_s32(isum[iy], sumi, scales.val[l]);
                    }
                }
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto d8 = vdupq_n_f32(q8.scale(iy, ibl));
                acc[2*iy+0] = vfmaq_f32(acc[2*iy+0], vmulq_f32(d4l, d8), vcvtq_f32_s32(isum[iy]));
                isum[iy] = vdupq_n_s32(0);
            }
            for (int ib64 = 0; ib64 < QK_K/64; ++ib64) {
                auto iscales16_1 = vmovl_s8(vget_low_s8(iscales.val[ib64]));
                auto iscales16_2 = vmovl_s8(vget_high_s8(iscales.val[ib64]));
                scales.val[0] = vmovl_s16(vget_high_s16(iscales16_1));
                scales.val[1] = vmovl_s16(vget_high_s16(iscales16_2));
                for (int l = 0; l < 2; ++l) {
                    uint8x16x2_t bits;
                    bits.val[0] = vld1q_u8(iq4[ibl].qs + 256*ib64 + 128*l + 16);
                    bits.val[1] = vld1q_u8(iq4[ibl].qs + 256*ib64 + 128*l + 48);
                    prepare_iq4_nl_quants_r8(values, m4, bits, qx+0);
                    bits.val[0] = vld1q_u8(iq4[ibl].qs + 256*ib64 + 128*l + 80);
                    bits.val[1] = vld1q_u8(iq4[ibl].qs + 256*ib64 + 128*l +112);
                    prepare_iq4_nl_quants_r8(values, m4, bits, qx+4);
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        auto y = vld1q_s8_x2(q8.y[iy][ibl].qs+64*ib64+32*l);
                        auto sumi = vdupq_n_s32(0);
                        sumi = vdotq_laneq_s32(sumi, qx[0], y.val[0], 0);
                        sumi = vdotq_laneq_s32(sumi, qx[1], y.val[0], 1);
                        sumi = vdotq_laneq_s32(sumi, qx[2], y.val[0], 2);
                        sumi = vdotq_laneq_s32(sumi, qx[3], y.val[0], 3);
                        sumi = vdotq_laneq_s32(sumi, qx[4], y.val[1], 0);
                        sumi = vdotq_laneq_s32(sumi, qx[5], y.val[1], 1);
                        sumi = vdotq_laneq_s32(sumi, qx[6], y.val[1], 2);
                        sumi = vdotq_laneq_s32(sumi, qx[7], y.val[1], 3);
                        isum[iy] = vmlaq_s32(isum[iy], sumi, scales.val[l]);
                    }
                }
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto d8 = vdupq_n_f32(q8.scale(iy, ibl));
                acc[2*iy+1] = vfmaq_f32(acc[2*iy+1], vmulq_f32(d4h, d8), vcvtq_f32_s32(isum[iy]));
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix+0, iy, acc[2*iy+0]);
            info.store(ix+4, iy, acc[2*iy+1]);
            acc[2*iy+0] = acc[2*iy+1] = vdupq_n_f32(0.f);
        }
    }
}

static void mul_mat_q8_KV_q8_KV_1(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(n%32 == 0);
    int32x4_t acc[4] = {};
    auto dptr = (const float *)info.src1_row(0);
    const float dy = dptr[0];
    auto q8y = (const int8_t *)(dptr + 2);
    for (int ix = 0; ix < nrc_x; ++ix) {
        auto dx  = (const float *)((const char *)vx + ix*bx);
        auto q8x = (const int8_t *)(dx + 2);
        for (int i = 0; i < n/64; ++i) {
            auto qx = vld1q_s8_x4(q8x + 64*i);
            for (int j = 0; j < 4; ++j) {
                acc[j] = ggml_vdotq_s32(acc[j], qx.val[j], vld1q_s8(q8y + 64*i + 16*j));
            }
        }
        if (int i = 2*(n/64); i < n/32) {
            auto qx = vld1q_s8_x2(q8x + 32*i);
            for (int j = 0; j < 2; ++j) {
                acc[j] = ggml_vdotq_s32(acc[j], qx.val[j], vld1q_s8(q8y + 32*i + 16*j));
            }
        }
        acc[0] = vaddq_s32(acc[0], acc[1]);
        acc[2] = vaddq_s32(acc[2], acc[3]);
        acc[0] = vaddq_s32(acc[0], acc[2]);
        info.store(ix, 0, dx[0]*dy*vaddvq_s32(acc[0]));
        acc[0] = acc[1] = acc[2] = acc[3] = vdupq_n_s32(0);
    }
}

template <int nrc_y>
static void mul_mat_q8_KV_q8_KV(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%4 == 0);
    GGML_ASSERT(n%16 == 0);
    int8x16_t qx[4];
    int32x4_t acc[nrc_y] = {};
    float dy[nrc_y];
    const int8_t * q8y[nrc_y];
    for (int iy = 0; iy < nrc_y; ++iy) {
        auto dptr = (const float *)info.src1_row(iy);
        dy[iy] = dptr[0];
        q8y[iy] = (const int8_t *)(dptr + 2);
    }
    const int8_t * q8x[4];
    float dx[4];
    for (int ix = 0; ix < nrc_x; ix += 4) {
        for (int kx = 0; kx < 4; ++kx) {
            auto dptr = (const float *)((const char *)vx + (ix+kx)*bx);
            dx[kx] = dptr[0];
            q8x[kx] = (const int8_t *)(dptr + 2);
        }
        for (int i = 0; i < n/16; ++i) {
            for (int kx = 0; kx < 4; ++kx) qx[kx] = vld1q_s8(q8x[kx] + 16*i);
            auto row01 = vtrnq_s32(qx[0], qx[1]);
            auto row23 = vtrnq_s32(qx[2], qx[3]);
            qx[0] = vtrn1q_s64(row01.val[0], row23.val[0]);
            qx[1] = vtrn1q_s64(row01.val[1], row23.val[1]);
            qx[2] = vtrn2q_s64(row01.val[0], row23.val[0]);
            qx[3] = vtrn2q_s64(row01.val[1], row23.val[1]);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto y = vld1q_s8(q8y[iy] + 16*i);
                acc[iy] = vdotq_laneq_s32(acc[iy], qx[0], y, 0);
                acc[iy] = vdotq_laneq_s32(acc[iy], qx[1], y, 1);
                acc[iy] = vdotq_laneq_s32(acc[iy], qx[2], y, 2);
                acc[iy] = vdotq_laneq_s32(acc[iy], qx[3], y, 3);
            }
        }
        auto scales_x = vld1q_f32(dx);
        for (int iy = 0; iy < nrc_y; ++iy) {
            auto scale = vmulq_f32(scales_x, vdupq_n_f32(dy[iy]));
            info.store(ix, iy, vmulq_f32(scale, vcvtq_f32_s32(acc[iy])));
            acc[iy] = vdupq_n_s32(0);
        }
    }
}

template <int nrc_y>
void mul_mat_q8_KV_r8_q8_KV(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%8 == 0);
    int32x4_t acc[2*nrc_y] = {};
    float dy[nrc_y];
    const int8_t * q8y[nrc_y];
    for (int iy = 0; iy < nrc_y; ++iy) {
        auto dptr = (const float *)info.src1_row(iy);
        dy[iy] = dptr[0];
        q8y[iy] = (const int8_t *)(dptr + 2);
    }
    for (int ix = 0; ix < nrc_x; ix += 8) {
        const float * dptr = (const float *)((const char *)vx + ix*bx);
        auto q8x = (const int8_t *)(dptr + 8);
        for (int ib = 0; ib < n/16; ++ib) {
            auto q1 = vld1q_s8_x4(q8x + 128*ib +  0);
            auto q2 = vld1q_s8_x4(q8x + 128*ib + 64);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto y = vld1q_s8(q8y[iy]+16*ib);
                acc[2*iy+0] = vdotq_laneq_s32(acc[2*iy+0], q1.val[0], y, 0);
                acc[2*iy+1] = vdotq_laneq_s32(acc[2*iy+1], q1.val[1], y, 0);
                acc[2*iy+0] = vdotq_laneq_s32(acc[2*iy+0], q1.val[2], y, 1);
                acc[2*iy+1] = vdotq_laneq_s32(acc[2*iy+1], q1.val[3], y, 1);
                acc[2*iy+0] = vdotq_laneq_s32(acc[2*iy+0], q2.val[0], y, 2);
                acc[2*iy+1] = vdotq_laneq_s32(acc[2*iy+1], q2.val[1], y, 2);
                acc[2*iy+0] = vdotq_laneq_s32(acc[2*iy+0], q2.val[2], y, 3);
                acc[2*iy+1] = vdotq_laneq_s32(acc[2*iy+1], q2.val[3], y, 3);
            }
        }
        auto scale1_x = vld1q_f32(dptr+0);
        auto scale2_x = vld1q_f32(dptr+4);
        for (int iy = 0; iy < nrc_y; ++iy) {
            auto scale_y = vdupq_n_f32(dy[iy]);
            auto scale1 = vmulq_f32(scale1_x, scale_y);
            auto scale2 = vmulq_f32(scale2_x, scale_y);
            info.store(ix+0, iy, vmulq_f32(scale1, vcvtq_f32_s32(acc[2*iy+0])));
            info.store(ix+4, iy, vmulq_f32(scale2, vcvtq_f32_s32(acc[2*iy+1])));
            acc[2*iy+0] = acc[2*iy+1] = vdupq_n_s32(0.f);
        }
    }
}

typedef struct {
    ggml_half d[16];
    int8_t qs[8*QK8_1];
} block_q8_1_r8;

void iqk_convert_q2_k_q8_k_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%QK_K == 0);
    GGML_ASSERT(nrc_x%8 == 0);

    int nb = n/QK_K;

    const block_q2_K * x8[8];

    block_q8_k_r8 * y = (block_q8_k_r8 *)vy;

    float32_t f_values[QK_K];
    uint32_t block[8];

    int8x16x2_t xv[4];

    auto ml = vdupq_n_u8(0x03);

    for (int ix = 0; ix < nrc_x; ix += 8) {
        for (int k = 0; k < 8; ++k) x8[k] = (const block_q2_K *)((const char *)vx + (ix + k)*bx);
        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 8; ++k) {
                auto vd = vdupq_n_f32(GGML_FP16_TO_FP32(x8[k][i].d));
                auto vm = vdupq_n_f32(-GGML_FP16_TO_FP32(x8[k][i].dmin));
                auto block_max = vdupq_n_f32(0);
                for (int i128 = 0; i128 < 2; ++i128) {
                    auto bits = vld1q_u8_x2(x8[k][i].qs+32*i128);
                    xv[0].val[0] = vandq_u8(bits.val[0], ml);
                    xv[0].val[1] = vandq_u8(bits.val[1], ml);
                    xv[1].val[0] = vandq_u8(vshrq_n_u8(bits.val[0], 2), ml);
                    xv[1].val[1] = vandq_u8(vshrq_n_u8(bits.val[1], 2), ml);
                    xv[2].val[0] = vandq_u8(vshrq_n_u8(bits.val[0], 4), ml);
                    xv[2].val[1] = vandq_u8(vshrq_n_u8(bits.val[1], 4), ml);
                    xv[3].val[0] = vshrq_n_u8(bits.val[0], 6);
                    xv[3].val[1] = vshrq_n_u8(bits.val[1], 6);
                    for (int l = 0; l < 4; ++l) {
                        auto d1 = vdupq_n_s8(x8[k][i].scales[8*i128 + 2*l + 0] & 0xf);
                        auto d2 = vdupq_n_s8(x8[k][i].scales[8*i128 + 2*l + 1] & 0xf);
                        auto q1_8 = vmulq_s8(d1, xv[l].val[0]);
                        auto q2_8 = vmulq_s8(d2, xv[l].val[1]);
                        auto q1_16_1 = vmovl_s8(vget_low_s8 (q1_8));
                        auto q1_16_2 = vmovl_s8(vget_high_s8(q1_8));
                        auto q2_16_1 = vmovl_s8(vget_low_s8 (q2_8));
                        auto q2_16_2 = vmovl_s8(vget_high_s8(q2_8));
                        float32x4x4_t f1{vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1_16_1))), vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1_16_1))),
                                         vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1_16_2))), vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1_16_2)))};
                        float32x4x4_t f2{vcvtq_f32_s32(vmovl_s16(vget_low_s16(q2_16_1))), vcvtq_f32_s32(vmovl_s16(vget_high_s16(q2_16_1))),
                                         vcvtq_f32_s32(vmovl_s16(vget_low_s16(q2_16_2))), vcvtq_f32_s32(vmovl_s16(vget_high_s16(q2_16_2)))};

                        auto m1 = vmulq_f32(vm, vcvtq_f32_s32(vdupq_n_s32(x8[k][i].scales[8*i128 + 2*l + 0] >> 4)));
                        auto m2 = vmulq_f32(vm, vcvtq_f32_s32(vdupq_n_s32(x8[k][i].scales[8*i128 + 2*l + 1] >> 4)));

                        for (int j = 0; j < 4; ++j) {
                            f1.val[j] = vfmaq_f32(m1, vd, f1.val[j]);
                            f2.val[j] = vfmaq_f32(m2, vd, f2.val[j]);
                        }
                        vst1q_f32_x4(f_values + 128*i128 + 32*l +  0, f1);
                        vst1q_f32_x4(f_values + 128*i128 + 32*l + 16, f2);

                        auto max1 = vmaxq_f32(vmaxq_f32(vabsq_f32(f1.val[0]), vabsq_f32(f1.val[1])), vmaxq_f32(vabsq_f32(f1.val[2]), vabsq_f32(f1.val[3])));
                        auto max2 = vmaxq_f32(vmaxq_f32(vabsq_f32(f2.val[0]), vabsq_f32(f2.val[1])), vmaxq_f32(vabsq_f32(f2.val[2]), vabsq_f32(f2.val[3])));
                        block_max = vmaxq_f32(block_max, vmaxq_f32(max1, max2));
                    }
                }
                auto max = vmaxvq_f32(block_max);
                float d = max / 127.f;
                auto id = vdupq_n_f32(d != 0.0f ? 1/d : 0.0f);
                y[i].d[k] = GGML_FP32_TO_FP16(d);
                int16x8x4_t i16;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    auto v1 = vld1q_f32_x4(f_values + 32*ib32 +  0);
                    auto v2 = vld1q_f32_x4(f_values + 32*ib32 + 16);
                    i16.val[0] = vcombine_s16(vmovn_s32(vcvtnq_s32_f32(vmulq_f32(id, v1.val[0]))), vmovn_s32(vcvtnq_s32_f32(vmulq_f32(id, v1.val[1]))));
                    i16.val[1] = vcombine_s16(vmovn_s32(vcvtnq_s32_f32(vmulq_f32(id, v1.val[2]))), vmovn_s32(vcvtnq_s32_f32(vmulq_f32(id, v1.val[3]))));
                    i16.val[2] = vcombine_s16(vmovn_s32(vcvtnq_s32_f32(vmulq_f32(id, v2.val[0]))), vmovn_s32(vcvtnq_s32_f32(vmulq_f32(id, v2.val[1]))));
                    i16.val[3] = vcombine_s16(vmovn_s32(vcvtnq_s32_f32(vmulq_f32(id, v2.val[2]))), vmovn_s32(vcvtnq_s32_f32(vmulq_f32(id, v2.val[3]))));
                    vst1q_s8((int8_t *)block +  0, vcombine_s8(vmovn_s16(i16.val[0]), vmovn_s16(i16.val[1])));
                    vst1q_s8((int8_t *)block + 16, vcombine_s8(vmovn_s16(i16.val[2]), vmovn_s16(i16.val[3])));
                    auto q8 = (uint32_t *)y[i].qs + 64*ib32;
                    for (int l = 0; l < 4; ++l) {
                        q8[8*l + k +  0] = block[l + 0];
                        q8[8*l + k + 32] = block[l + 4];
                    }
                }
            }
        }
        y += nb;
    }
}

void iqk_convert_q3_k_q8_k_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%QK_K == 0);
    GGML_ASSERT(nrc_x%8 == 0);

    int nb = n/QK_K;

    const block_q3_K * x8[8];

    block_q8_k_r8 * y = (block_q8_k_r8 *)vy;

    uint32_t block[8];
    int8x16x2_t xv[8];
    uint32_t aux32[4];

    auto ml  = vdupq_n_s8(0x03);
    auto mh  = vdupq_n_s8(0x04);

    union { int8x16_t vec; int8_t val[16]; } helper;

    for (int ix = 0; ix < nrc_x; ix += 8) {
        for (int k = 0; k < 8; ++k) x8[k] = (const block_q3_K *)((const char *)vx + (ix + k)*bx);
        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 8; ++k) {
                float d = GGML_FP16_TO_FP32(x8[k][i].d);
                auto sc16 = (const uint16_t *)x8[k][i].scales;
                uint32_t aux0 = (uint32_t) sc16[0] | ((uint32_t) sc16[1] << 16);
                uint32_t aux1 = (uint32_t) sc16[2] | ((uint32_t) sc16[3] << 16);
                uint32_t aux2 = (uint32_t) sc16[4] | ((uint32_t) sc16[5] << 16);
                aux32[0] =  (aux0       & 0x0f0f0f0f) | ((aux2 << 4) & 0x30303030);
                aux32[1] =  (aux1       & 0x0f0f0f0f) | ((aux2 << 2) & 0x30303030);
                aux32[2] = ((aux0 >> 4) & 0x0f0f0f0f) | ((aux2 >> 0) & 0x30303030);
                aux32[3] = ((aux1 >> 4) & 0x0f0f0f0f) | ((aux2 >> 2) & 0x30303030);
                helper.vec = vaddq_s8(vld1q_s8((const int8_t *)aux32), vdupq_n_s8(-32));
                auto hbits = vld1q_u8_x2(x8[k][i].hmask);
                auto max_i16 = vdupq_n_u16(0);
                for (int i128 = 0; i128 < 2; ++i128) {
                    auto q2bits = vld1q_u8_x2(x8[k][i].qs + 32*i128);
                    xv[4*i128+0].val[0] = vsubq_s8(vorrq_s8(vandq_s8(q2bits.val[0], ml), vandq_s8(vshlq_n_u8(hbits.val[0], 2), mh)), mh);
                    xv[4*i128+0].val[1] = vsubq_s8(vorrq_s8(vandq_s8(q2bits.val[1], ml), vandq_s8(vshlq_n_u8(hbits.val[1], 2), mh)), mh);
                    xv[4*i128+1].val[0] = vsubq_s8(vorrq_s8(vandq_s8(vshrq_n_u8(q2bits.val[0], 2), ml), vandq_s8(vshlq_n_u8(hbits.val[0], 1), mh)), mh);
                    xv[4*i128+1].val[1] = vsubq_s8(vorrq_s8(vandq_s8(vshrq_n_u8(q2bits.val[1], 2), ml), vandq_s8(vshlq_n_u8(hbits.val[1], 1), mh)), mh);
                    xv[4*i128+2].val[0] = vsubq_s8(vorrq_s8(vandq_s8(vshrq_n_u8(q2bits.val[0], 4), ml), vandq_s8(hbits.val[0], mh)), mh);
                    xv[4*i128+2].val[1] = vsubq_s8(vorrq_s8(vandq_s8(vshrq_n_u8(q2bits.val[1], 4), ml), vandq_s8(hbits.val[1], mh)), mh);
                    xv[4*i128+3].val[0] = vsubq_s8(vorrq_s8(vshrq_n_u8(q2bits.val[0], 6), vandq_s8(vshrq_n_u8(hbits.val[0], 1), mh)), mh);
                    xv[4*i128+3].val[1] = vsubq_s8(vorrq_s8(vshrq_n_u8(q2bits.val[1], 6), vandq_s8(vshrq_n_u8(hbits.val[1], 1), mh)), mh);
                    hbits.val[0] = vshrq_n_u8(hbits.val[0], 4);
                    hbits.val[1] = vshrq_n_u8(hbits.val[1], 4);

                    for (int l = 0; l < 4; ++l) {
                        auto s1 = vdup_n_s8(helper.val[8*i128+2*l+0]);
                        auto s2 = vdup_n_s8(helper.val[8*i128+2*l+1]);
                        auto q16_1 = vmull_s8(s1, vget_low_s8 (xv[4*i128+l].val[0]));
                        auto q16_2 = vmull_s8(s1, vget_high_s8(xv[4*i128+l].val[0]));
                        auto q16_3 = vmull_s8(s2, vget_low_s8 (xv[4*i128+l].val[1]));
                        auto q16_4 = vmull_s8(s2, vget_high_s8(xv[4*i128+l].val[1]));
                        auto max1  = vmaxq_s16(vabsq_s16(q16_1), vabsq_s16(q16_2));
                        auto max2  = vmaxq_s16(vabsq_s16(q16_3), vabsq_s16(q16_4));
                        max_i16    = vmaxq_s16(max_i16, vmaxq_s16(max1, max2));
                    }
                }
                auto imax16 = vmaxvq_s16(max_i16);
                bool needs_scaling = true;
                float dnew = float(imax16) / 127;
                if (dnew < 1.f) {
                    dnew = 1.f; needs_scaling = false;
                }
                d *= dnew;
                y[i].d[k] = GGML_FP32_TO_FP16(d);
                auto scale = vdupq_n_f32(std::abs(dnew) > 1e-9f ? 1/dnew : 0.f);
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    auto s1 = vdup_n_s8(helper.val[2*ib32+0]);
                    auto s2 = vdup_n_s8(helper.val[2*ib32+1]);
                    auto q16_1 = vmull_s8(s1, vget_low_s8 (xv[ib32].val[0]));
                    auto q16_2 = vmull_s8(s1, vget_high_s8(xv[ib32].val[0]));
                    auto q16_3 = vmull_s8(s2, vget_low_s8 (xv[ib32].val[1]));
                    auto q16_4 = vmull_s8(s2, vget_high_s8(xv[ib32].val[1]));
                    if (needs_scaling) {
                        int32x4x4_t i1{vcvtnq_s32_f32(vmulq_f32(scale, vcvtq_f32_s32(vmovl_s16(vget_low_s16 (q16_1))))),
                                       vcvtnq_s32_f32(vmulq_f32(scale, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16_1))))),
                                       vcvtnq_s32_f32(vmulq_f32(scale, vcvtq_f32_s32(vmovl_s16(vget_low_s16 (q16_2))))),
                                       vcvtnq_s32_f32(vmulq_f32(scale, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16_2)))))};
                        int32x4x4_t i2{vcvtnq_s32_f32(vmulq_f32(scale, vcvtq_f32_s32(vmovl_s16(vget_low_s16 (q16_3))))),
                                       vcvtnq_s32_f32(vmulq_f32(scale, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16_3))))),
                                       vcvtnq_s32_f32(vmulq_f32(scale, vcvtq_f32_s32(vmovl_s16(vget_low_s16 (q16_4))))),
                                       vcvtnq_s32_f32(vmulq_f32(scale, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16_4)))))};
                        int16x8x4_t i3{vcombine_s16(vmovn_s32(i1.val[0]), vmovn_s32(i1.val[1])),
                                       vcombine_s16(vmovn_s32(i1.val[2]), vmovn_s32(i1.val[3])),
                                       vcombine_s16(vmovn_s32(i2.val[0]), vmovn_s32(i2.val[1])),
                                       vcombine_s16(vmovn_s32(i2.val[2]), vmovn_s32(i2.val[3]))};
                        vst1q_s8((int8_t *)block +  0, vcombine_s8(vmovn_s16(i3.val[0]), vmovn_s16(i3.val[1])));
                        vst1q_s8((int8_t *)block + 16, vcombine_s8(vmovn_s16(i3.val[2]), vmovn_s16(i3.val[3])));
                    } else {
                        vst1q_s8((int8_t *)block +  0, vcombine_s8(vmovn_s16(q16_1), vmovn_s16(q16_2)));
                        vst1q_s8((int8_t *)block + 16, vcombine_s8(vmovn_s16(q16_3), vmovn_s16(q16_4)));
                    }
                    auto qs = (uint32_t *)y[i].qs + 64*ib32;
                    for (int l = 0; l < 8; ++l) {
                        qs[8*l + k] = block[l];
                    }
                }
            }
        }
        y += nb;
    }
}

void iqk_convert_q6_k_q8_0_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%QK_K == 0);
    GGML_ASSERT(nrc_x%8 == 0);

    int nb = n/QK_K;

    const block_q6_K * x8[8];

    block_q8_0_r8 * y = (block_q8_0_r8 *)vy;

    float all_s[64];
    uint32_t block[8];
    int8x16x2_t xv[8];

    auto ml  = vdupq_n_u8(0x0f);
    auto mh  = vdupq_n_u8(0x30);
    auto m32 = vdupq_n_s8(-32);

    for (int ix = 0; ix < nrc_x; ix += 8) {
        for (int k = 0; k < 8; ++k) x8[k] = (const block_q6_K *)((const char *)vx + (ix + k)*bx);
        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 8; ++k) {
                float d = GGML_FP16_TO_FP32(x8[k][i].d);
                auto ql = x8[k][i].ql;
                auto qh = x8[k][i].qh;
                for (int i128 = 0; i128 < 2; ++i128) {
                    auto lbits1 = vld1q_u8_x2(ql + 64*i128 +  0);
                    auto lbits2 = vld1q_u8_x2(ql + 64*i128 + 32);
                    auto hbits  = vld1q_u8_x2(qh + 32*i128);
                    xv[4*i128+0].val[0] = vaddq_s8(m32, vorrq_u8(vandq_u8(lbits1.val[0],  ml), vandq_u8(vshlq_n_u8(hbits.val[0], 4), mh)));
                    xv[4*i128+0].val[1] = vaddq_s8(m32, vorrq_u8(vandq_u8(lbits1.val[1],  ml), vandq_u8(vshlq_n_u8(hbits.val[1], 4), mh)));
                    xv[4*i128+1].val[0] = vaddq_s8(m32, vorrq_u8(vandq_u8(lbits2.val[0],  ml), vandq_u8(vshlq_n_u8(hbits.val[0], 2), mh)));
                    xv[4*i128+1].val[1] = vaddq_s8(m32, vorrq_u8(vandq_u8(lbits2.val[1],  ml), vandq_u8(vshlq_n_u8(hbits.val[1], 2), mh)));
                    xv[4*i128+2].val[0] = vaddq_s8(m32, vorrq_u8(vshrq_n_u8(lbits1.val[0], 4), vandq_u8(hbits.val[0], mh)));
                    xv[4*i128+2].val[1] = vaddq_s8(m32, vorrq_u8(vshrq_n_u8(lbits1.val[1], 4), vandq_u8(hbits.val[1], mh)));
                    xv[4*i128+3].val[0] = vaddq_s8(m32, vorrq_u8(vshrq_n_u8(lbits2.val[0], 4), vandq_u8(vshrq_n_u8(hbits.val[0], 2), mh)));
                    xv[4*i128+3].val[1] = vaddq_s8(m32, vorrq_u8(vshrq_n_u8(lbits2.val[1], 4), vandq_u8(vshrq_n_u8(hbits.val[1], 2), mh)));
                }
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    // We have two blocks of 16 with different scales
                    // We multiply the quants with the scales, find the max value, and convert to 8-bit quants with a single block scale.
                    auto s1 = vdup_n_s8(x8[k][i].scales[2*ib32+0]);
                    auto s2 = vdup_n_s8(x8[k][i].scales[2*ib32+1]);
                    int16x8x4_t i16{vmull_s8(s1, vget_low_s8(xv[ib32].val[0])), vmull_s8(s1, vget_high_s8(xv[ib32].val[0])),
                                    vmull_s8(s2, vget_low_s8(xv[ib32].val[1])), vmull_s8(s2, vget_high_s8(xv[ib32].val[1]))};
                    auto imax16 = vmaxq_u16(vmaxq_u16(vabsq_s16(i16.val[0]), vabsq_s16(i16.val[1])), vmaxq_u16(vabsq_s16(i16.val[2]), vabsq_s16(i16.val[3])));
                    auto imax = vmaxvq_u16(imax16);
                    float max = float(imax) / 127;
                    all_s[8*ib32+k] = d*max;
                    if (max > 1e-9f) {
                        auto scale = vdupq_n_f32(1/max);
                        int32x4x4_t i32_1 = {vcvtnq_s32_f32(vmulq_f32(scale, vcvtq_f32_s32(vmovl_s16(vget_low_s16 (i16.val[0]))))),
                                             vcvtnq_s32_f32(vmulq_f32(scale, vcvtq_f32_s32(vmovl_s16(vget_high_s16(i16.val[0]))))),
                                             vcvtnq_s32_f32(vmulq_f32(scale, vcvtq_f32_s32(vmovl_s16(vget_low_s16 (i16.val[1]))))),
                                             vcvtnq_s32_f32(vmulq_f32(scale, vcvtq_f32_s32(vmovl_s16(vget_high_s16(i16.val[1])))))};
                        int32x4x4_t i32_2 = {vcvtnq_s32_f32(vmulq_f32(scale, vcvtq_f32_s32(vmovl_s16(vget_low_s16 (i16.val[2]))))),
                                             vcvtnq_s32_f32(vmulq_f32(scale, vcvtq_f32_s32(vmovl_s16(vget_high_s16(i16.val[2]))))),
                                             vcvtnq_s32_f32(vmulq_f32(scale, vcvtq_f32_s32(vmovl_s16(vget_low_s16 (i16.val[3]))))),
                                             vcvtnq_s32_f32(vmulq_f32(scale, vcvtq_f32_s32(vmovl_s16(vget_high_s16(i16.val[3])))))};
                        i16.val[0] = vcombine_s16(vmovn_s32(i32_1.val[0]), vmovn_s32(i32_1.val[1]));
                        i16.val[1] = vcombine_s16(vmovn_s32(i32_1.val[2]), vmovn_s32(i32_1.val[3]));
                        i16.val[2] = vcombine_s16(vmovn_s32(i32_2.val[0]), vmovn_s32(i32_2.val[1]));
                        i16.val[3] = vcombine_s16(vmovn_s32(i32_2.val[2]), vmovn_s32(i32_2.val[3]));
                        vst1q_s8((int8_t *)block +  0, vcombine_s8(vmovn_s16(i16.val[0]), vmovn_s16(i16.val[1])));
                        vst1q_s8((int8_t *)block + 16, vcombine_s8(vmovn_s16(i16.val[2]), vmovn_s16(i16.val[3])));
                    } else {
                        std::memset(block, 0, 8*sizeof(uint32_t));
                    }
                    auto qs = (uint32_t *)y[ib32].qs;
                    for (int l = 0; l < 4; ++l) {
                        qs[8*l + k +  0] = block[l + 0];
                        qs[8*l + k + 32] = block[l + 4];
                    }
                }
            }
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                vst1_f16((float16_t *)y[ib32].d + 0, vcvt_f16_f32(vld1q_f32(all_s + 8*ib32 + 0)));
                vst1_f16((float16_t *)y[ib32].d + 4, vcvt_f16_f32(vld1q_f32(all_s + 8*ib32 + 4)));
            }
            y += QK_K/32;
        }
    }
}

template <int nrc_y>
static void mul_mat_q6_k_q8_0_x4(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    assert(n % QK_K == 0);
    const int nb = n / QK_K;

    Q8<nrc_y, block_q8_0_x4> q8(info);

    DequantizerQ6K deq(vx, bx, nrc_y);

    for (int ix = 0; ix < nrc_x; ++ix) {

        deq.new_row(ix);

        float32x4_t acc[nrc_y];
        for (int iy = 0; iy < nrc_y; ++iy) acc[iy] = vdupq_n_f32(0.f);

        for (int i = 0; i < nb; ++i) {

            auto scales = deq.new_block(i);

            deq.prepare_signed(i, 0);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto y = vld1q_s8_x2(q8.y[iy][2*i+0].qs);
                auto dot1 = vpaddq_s32(ggml_vdotq_s32(vdupq_n_s32(0), deq.bits.b1.val[0], y.val[0]), ggml_vdotq_s32(vdupq_n_s32(0), deq.bits.b1.val[1], y.val[1]));
                y = vld1q_s8_x2(q8.y[iy][2*i+0].qs+32);
                auto dot2 = vpaddq_s32(ggml_vdotq_s32(vdupq_n_s32(0), deq.bits.b1.val[2], y.val[0]), ggml_vdotq_s32(vdupq_n_s32(0), deq.bits.b1.val[3], y.val[1]));
                auto dot12 = vpaddq_s32(dot1, dot2); // 0, 1, 2, 3
                y = vld1q_s8_x2(q8.y[iy][2*i+0].qs+64);
                auto dot3 = vpaddq_s32(ggml_vdotq_s32(vdupq_n_s32(0), deq.bits.b2.val[0], y.val[0]), ggml_vdotq_s32(vdupq_n_s32(0), deq.bits.b2.val[1], y.val[1]));
                y = vld1q_s8_x2(q8.y[iy][2*i+0].qs+96);
                auto dot4 = vpaddq_s32(ggml_vdotq_s32(vdupq_n_s32(0), deq.bits.b2.val[2], y.val[0]), ggml_vdotq_s32(vdupq_n_s32(0), deq.bits.b2.val[3], y.val[1]));
                auto dot34 = vpaddq_s32(dot3, dot4); // 4, 5, 6, 7
                auto d8 = vcvt_f32_f16(vld1_f16((const float16_t *)q8.y[iy][2*i+0].d));
                auto d8_1 = vzip1q_f32(d8, d8);
                auto d8_2 = vzip2q_f32(d8, d8);
                acc[iy]   = vfmaq_f32(acc[iy], vmulq_f32(scales.val[0], d8_1), vcvtq_f32_s32(dot12));
                acc[iy]   = vfmaq_f32(acc[iy], vmulq_f32(scales.val[1], d8_2), vcvtq_f32_s32(dot34));
            }

            deq.prepare_signed(i, 1);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto y = vld1q_s8_x2(q8.y[iy][2*i+1].qs);
                auto dot1 = vpaddq_s32(ggml_vdotq_s32(vdupq_n_s32(0), deq.bits.b1.val[0], y.val[0]), ggml_vdotq_s32(vdupq_n_s32(0), deq.bits.b1.val[1], y.val[1]));
                y = vld1q_s8_x2(q8.y[iy][2*i+1].qs+32);
                auto dot2 = vpaddq_s32(ggml_vdotq_s32(vdupq_n_s32(0), deq.bits.b1.val[2], y.val[0]), ggml_vdotq_s32(vdupq_n_s32(0), deq.bits.b1.val[3], y.val[1]));
                auto dot12 = vpaddq_s32(dot1, dot2); // 0, 1, 2, 3
                y = vld1q_s8_x2(q8.y[iy][2*i+1].qs+64);
                auto dot3 = vpaddq_s32(ggml_vdotq_s32(vdupq_n_s32(0), deq.bits.b2.val[0], y.val[0]), ggml_vdotq_s32(vdupq_n_s32(0), deq.bits.b2.val[1], y.val[1]));
                y = vld1q_s8_x2(q8.y[iy][2*i+1].qs+96);
                auto dot4 = vpaddq_s32(ggml_vdotq_s32(vdupq_n_s32(0), deq.bits.b2.val[2], y.val[0]), ggml_vdotq_s32(vdupq_n_s32(0), deq.bits.b2.val[3], y.val[1]));
                auto dot34 = vpaddq_s32(dot3, dot4); // 4, 5, 6, 7
                auto d8 = vcvt_f32_f16(vld1_f16((const float16_t *)q8.y[iy][2*i+1].d));
                auto d8_1 = vzip1q_f32(d8, d8);
                auto d8_2 = vzip2q_f32(d8, d8);
                acc[iy]   = vfmaq_f32(acc[iy], vmulq_f32(scales.val[2], d8_1), vcvtq_f32_s32(dot12));
                acc[iy]   = vfmaq_f32(acc[iy], vmulq_f32(scales.val[3], d8_2), vcvtq_f32_s32(dot34));
            }
        }

        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, vaddvq_f32(acc[iy]));
        }
    }
}

void iqk_convert_q4_k_q8_1_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%QK_K == 0);
    GGML_ASSERT(nrc_x%8 == 0);

    int nb = n/QK_K;

    const block_q4_K * x8[8];

    block_q8_1_r8 * y = (block_q8_1_r8 *)vy;

    ggml_half dh[16];
    uint16_t all_ls[128];

    uint32_t utmp[4];
    const uint8_t * u8 = (const uint8_t *)utmp;
    uint32_t block[8];

    auto ml = vdupq_n_u8(0xf);

    for (int ix = 0; ix < nrc_x; ix += 8) {
        for (int k = 0; k < 8; ++k) x8[k] = (const block_q4_K *)((const char *)vx + (ix + k)*bx);
        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 8; ++k) {
                dh[k+0] = x8[k][i].d;
                dh[k+8] = x8[k][i].dmin;
                make_q4_scales(x8[k][i].scales, utmp);
                auto qs  = x8[k][i].qs;
                for (int ib64 = 0; ib64 < 4; ++ib64) {
                    all_ls[8*(2*ib64 + 0) + k     ] = u8[2*ib64+0];
                    all_ls[8*(2*ib64 + 1) + k     ] = u8[2*ib64+1];
                    all_ls[8*(2*ib64 + 0) + k + 64] = u8[2*ib64+8];
                    all_ls[8*(2*ib64 + 1) + k + 64] = u8[2*ib64+9];
                    auto bits = vld1q_u8_x2(qs+32*ib64);
                    uint8x16x2_t xv1{vandq_u8(bits.val[0],  ml), vandq_u8(bits.val[1],  ml)};
                    uint8x16x2_t xv2{vshrq_n_u8(bits.val[0], 4), vshrq_n_u8(bits.val[1], 4)};
                    vst1q_u8_x2((uint8_t *)block, xv1);
                    auto q8 = (uint32_t *)y[2*ib64+0].qs;
                    for (int l = 0; l < 4; ++l) {
                        q8[8*l + k +  0] = block[l + 0];
                        q8[8*l + k + 32] = block[l + 4];
                    }
                    vst1q_u8_x2((uint8_t *)block, xv2);
                    q8 = (uint32_t *)y[2*ib64+1].qs;
                    for (int l = 0; l < 4; ++l) {
                        q8[8*l + k +  0] = block[l + 0];
                        q8[8*l + k + 32] = block[l + 4];
                    }
                }
            }
            float32x4x2_t vd{ vcvt_f32_f16(vld1_f16((const float16_t *)dh+0)), vcvt_f32_f16(vld1_f16((const float16_t *)dh+ 4)) };
            float32x4x2_t vm{ vcvt_f32_f16(vld1_f16((const float16_t *)dh+8)), vcvt_f32_f16(vld1_f16((const float16_t *)dh+12)) };
            vm.val[0] = vmulq_f32(vdupq_n_f32(-1.f), vm.val[0]);
            vm.val[1] = vmulq_f32(vdupq_n_f32(-1.f), vm.val[1]);
            for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
                auto iscales16 = vld1q_u16(all_ls + 8*ib32);
                uint32x4x2_t iscales32 = { vmovl_u16(vget_low_u16(iscales16)), vmovl_u16(vget_high_u16(iscales16)) };
                auto scales1 = vmulq_f32(vd.val[0], vcvtq_f32_u32(iscales32.val[0]));
                auto scales2 = vmulq_f32(vd.val[1], vcvtq_f32_u32(iscales32.val[1]));
                vst1_f16((float16_t *)y[ib32].d+0, vcvt_f16_f32(scales1));
                vst1_f16((float16_t *)y[ib32].d+4, vcvt_f16_f32(scales2));

                iscales16 = vld1q_u16(all_ls + 8*ib32 + 64);
                iscales32 = { vmovl_u16(vget_low_u16(iscales16)), vmovl_u16(vget_high_u16(iscales16)) };
                scales1 = vmulq_f32(vm.val[0], vcvtq_f32_u32(iscales32.val[0]));
                scales2 = vmulq_f32(vm.val[1], vcvtq_f32_u32(iscales32.val[1]));
                vst1_f16((float16_t *)y[ib32].d+ 8, vcvt_f16_f32(scales1));
                vst1_f16((float16_t *)y[ib32].d+12, vcvt_f16_f32(scales2));
            }
            y += QK_K/32;
        }
    }
}

void iqk_convert_q5_k_q8_1_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%QK_K == 0);
    GGML_ASSERT(nrc_x%8 == 0);

    int nb = n/QK_K;

    const block_q5_K * x8[8];

    block_q8_1_r8 * y = (block_q8_1_r8 *)vy;

    ggml_half dh[16];
    uint16_t all_ls[128];

    uint32_t utmp[4];
    const uint8_t * u8 = (const uint8_t *)utmp;
    uint32_t block[8];

    auto ml = vdupq_n_u8(0x0f);
    auto mh = vdupq_n_u8(0x10);

    for (int ix = 0; ix < nrc_x; ix += 8) {
        for (int k = 0; k < 8; ++k) x8[k] = (const block_q5_K *)((const char *)vx + (ix + k)*bx);
        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 8; ++k) {
                dh[k+0] = x8[k][i].d;
                dh[k+8] = x8[k][i].dmin;
                make_q4_scales(x8[k][i].scales, utmp);
                auto qs  = x8[k][i].qs;
                auto hbits = vld1q_u8_x2(x8[k][i].qh);
                for (int ib64 = 0; ib64 < 4; ++ib64) {
                    all_ls[8*(2*ib64 + 0) + k     ] = u8[2*ib64+0];
                    all_ls[8*(2*ib64 + 1) + k     ] = u8[2*ib64+1];
                    all_ls[8*(2*ib64 + 0) + k + 64] = u8[2*ib64+8];
                    all_ls[8*(2*ib64 + 1) + k + 64] = u8[2*ib64+9];
                    auto bits = vld1q_u8_x2(qs+32*ib64);
                    uint8x16x2_t xv1{vandq_u8(bits.val[0],  ml), vandq_u8(bits.val[1],  ml)};
                    uint8x16x2_t xv2{vshrq_n_u8(bits.val[0], 4), vshrq_n_u8(bits.val[1], 4)};
                    xv1.val[0] = vorrq_u8(xv1.val[0], vandq_u8(vshlq_n_u8(hbits.val[0], 4), mh));
                    xv1.val[1] = vorrq_u8(xv1.val[1], vandq_u8(vshlq_n_u8(hbits.val[1], 4), mh));
                    xv2.val[0] = vorrq_u8(xv2.val[0], vandq_u8(vshlq_n_u8(hbits.val[0], 3), mh));
                    xv2.val[1] = vorrq_u8(xv2.val[1], vandq_u8(vshlq_n_u8(hbits.val[1], 3), mh));
                    vst1q_u8_x2((uint8_t *)block, xv1);
                    auto q8 = (uint32_t *)y[2*ib64+0].qs;
                    for (int l = 0; l < 4; ++l) {
                        q8[8*l + k +  0] = block[l + 0];
                        q8[8*l + k + 32] = block[l + 4];
                    }
                    vst1q_u8_x2((uint8_t *)block, xv2);
                    q8 = (uint32_t *)y[2*ib64+1].qs;
                    for (int l = 0; l < 4; ++l) {
                        q8[8*l + k +  0] = block[l + 0];
                        q8[8*l + k + 32] = block[l + 4];
                    }
                    hbits.val[0] = vshrq_n_u8(hbits.val[0], 2);
                    hbits.val[1] = vshrq_n_u8(hbits.val[1], 2);
                }
            }
            float32x4x2_t vd{ vcvt_f32_f16(vld1_f16((const float16_t *)dh+0)), vcvt_f32_f16(vld1_f16((const float16_t *)dh+ 4)) };
            float32x4x2_t vm{ vcvt_f32_f16(vld1_f16((const float16_t *)dh+8)), vcvt_f32_f16(vld1_f16((const float16_t *)dh+12)) };
            vm.val[0] = vmulq_f32(vdupq_n_f32(-1.f), vm.val[0]);
            vm.val[1] = vmulq_f32(vdupq_n_f32(-1.f), vm.val[1]);
            for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
                auto iscales16 = vld1q_u16(all_ls + 8*ib32);
                uint32x4x2_t iscales32 = { vmovl_u16(vget_low_u16(iscales16)), vmovl_u16(vget_high_u16(iscales16)) };
                auto scales1 = vmulq_f32(vd.val[0], vcvtq_f32_u32(iscales32.val[0]));
                auto scales2 = vmulq_f32(vd.val[1], vcvtq_f32_u32(iscales32.val[1]));
                vst1_f16((float16_t *)y[ib32].d+0, vcvt_f16_f32(scales1));
                vst1_f16((float16_t *)y[ib32].d+4, vcvt_f16_f32(scales2));

                iscales16 = vld1q_u16(all_ls + 8*ib32 + 64);
                iscales32 = { vmovl_u16(vget_low_u16(iscales16)), vmovl_u16(vget_high_u16(iscales16)) };
                scales1 = vmulq_f32(vm.val[0], vcvtq_f32_u32(iscales32.val[0]));
                scales2 = vmulq_f32(vm.val[1], vcvtq_f32_u32(iscales32.val[1]));
                vst1_f16((float16_t *)y[ib32].d+ 8, vcvt_f16_f32(scales1));
                vst1_f16((float16_t *)y[ib32].d+12, vcvt_f16_f32(scales2));
            }
            y += QK_K/32;
        }
    }
}

template <typename Dequantizer, int nrc_y>
static void mul_mat_qX_k_q8_1_x4(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    assert(n % QK_K == 0);
    const int nb = n / QK_K;

    Q8<nrc_y, block_q8_1_x4> q8(info);

    Dequantizer deq(vx, bx, nrc_y);

    for (int ix = 0; ix < nrc_x; ++ix) {

        deq.new_row(ix);

        float32x4_t acc[nrc_y];
        for (int iy = 0; iy < nrc_y; ++iy) acc[iy] = vdupq_n_f32(0.f);

        for (int i = 0; i < nb; ++i) {

            auto scales = deq.new_block(i);

            for (int iy = 0; iy < nrc_y; ++iy) {
                auto m1 = vcvt_f32_f16(vld1_f16((const float16_t *)q8.y[iy][2*i+0].d+4));
                auto m2 = vcvt_f32_f16(vld1_f16((const float16_t *)q8.y[iy][2*i+1].d+4));
                acc[iy] = vfmaq_f32(acc[iy], scales.val[2], m1);
                acc[iy] = vfmaq_f32(acc[iy], scales.val[3], m2);
            }

            deq.prepare(i, 0);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto y = vld1q_s8_x2(q8.y[iy][2*i+0].qs);
                auto dot1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), deq.bits.b1.val[0], y.val[0]), deq.bits.b1.val[1], y.val[1]);
                y = vld1q_s8_x2(q8.y[iy][2*i+0].qs+32);
                auto dot2 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), deq.bits.b1.val[2], y.val[0]), deq.bits.b1.val[3], y.val[1]);
                auto dot12 = vpaddq_s32(dot1, dot2); // 0, 0, 1, 1
                y = vld1q_s8_x2(q8.y[iy][2*i+0].qs+64);
                auto dot3 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), deq.bits.b2.val[0], y.val[0]), deq.bits.b2.val[1], y.val[1]);
                y = vld1q_s8_x2(q8.y[iy][2*i+0].qs+96);
                auto dot4 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), deq.bits.b2.val[2], y.val[0]), deq.bits.b2.val[3], y.val[1]);
                auto dot34 = vpaddq_s32(dot3, dot4); // 2, 2, 3, 3
                auto dot = vpaddq_s32(dot12, dot34); // 0, 1, 2, 3
                auto d8 = vcvt_f32_f16(vld1_f16((const float16_t *)q8.y[iy][2*i+0].d));
                acc[iy] = vfmaq_f32(acc[iy], vmulq_f32(scales.val[0], d8), vcvtq_f32_s32(dot));
            }

            deq.prepare(i, 1);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto y = vld1q_s8_x2(q8.y[iy][2*i+1].qs);
                auto dot1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), deq.bits.b1.val[0], y.val[0]), deq.bits.b1.val[1], y.val[1]);
                y = vld1q_s8_x2(q8.y[iy][2*i+1].qs+32);
                auto dot2 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), deq.bits.b1.val[2], y.val[0]), deq.bits.b1.val[3], y.val[1]);
                auto dot12 = vpaddq_s32(dot1, dot2); // 0, 0, 1, 1
                y = vld1q_s8_x2(q8.y[iy][2*i+1].qs+64);
                auto dot3 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), deq.bits.b2.val[0], y.val[0]), deq.bits.b2.val[1], y.val[1]);
                y = vld1q_s8_x2(q8.y[iy][2*i+1].qs+96);
                auto dot4 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), deq.bits.b2.val[2], y.val[0]), deq.bits.b2.val[3], y.val[1]);
                auto dot34 = vpaddq_s32(dot3, dot4); // 2, 2, 3, 3
                auto dot = vpaddq_s32(dot12, dot34); // 0, 1, 2, 3
                auto d8 = vcvt_f32_f16(vld1_f16((const float16_t *)q8.y[iy][2*i+1].d));
                acc[iy] = vfmaq_f32(acc[iy], vmulq_f32(scales.val[1], d8), vcvtq_f32_s32(dot));
            }
        }

        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, vaddvq_f32(acc[iy]));
        }
    }
}

inline float convert_to_q8_k_r8(float d0, const int8x16x2_t * qx, const int8_t * scales, uint32_t * block, uint32_t * q8_k) {
    auto max_i16 = vdupq_n_u16(0);
    int16x8x4_t q[8];
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        auto scale_l = vdup_n_s8(scales[2*ib32+0]);
        auto scale_h = vdup_n_s8(scales[2*ib32+1]);
        q[ib32].val[0] = vmull_s8(scale_l, vget_low_s8 (qx[ib32].val[0]));
        q[ib32].val[1] = vmull_s8(scale_l, vget_high_s8(qx[ib32].val[0]));
        q[ib32].val[2] = vmull_s8(scale_h, vget_low_s8 (qx[ib32].val[1]));
        q[ib32].val[3] = vmull_s8(scale_h, vget_high_s8(qx[ib32].val[1]));
        max_i16 = vmaxq_u16(max_i16, vmaxq_u16(vabsq_s16(q[ib32].val[0]), vabsq_s16(q[ib32].val[1])));
        max_i16 = vmaxq_u16(max_i16, vmaxq_u16(vabsq_s16(q[ib32].val[2]), vabsq_s16(q[ib32].val[3])));
    }
    uint16_t imax = vmaxvq_u16(max_i16);
    if (!imax) {
        for (int ib32 = 0; ib32 < 8; ++ib32) for (int l = 0; l < 8; ++l) q8_k[64*ib32 + 8*l] = 0;
        return 0.f;
    }
    float dnew = float(imax) * d0;
    //auto max_u32 = vmaxq_u32(vmovl_u16(vget_low_u16(max_i16)), vmovl_u16(vget_high_u16(max_i16)));
    //auto max_f32 = vcvtq_f32_u32(max_u32);
    //auto dnew = vmaxvq_f32(max_f32) * d0;
    bool needs_scaling = true;
    if (dnew <= 1.f) {
        dnew = 1.f; needs_scaling = false;
    }
    auto scale = vdupq_n_f32(1/dnew);
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        if (needs_scaling) {
            for (int l = 0; l < 4; ++l) {
                auto i1 = vcvtnq_s32_f32(vmulq_f32(scale, vcvtq_f32_s32(vmovl_s16(vget_low_s16 (q[ib32].val[l])))));
                auto i2 = vcvtnq_s32_f32(vmulq_f32(scale, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q[ib32].val[l])))));
                q[ib32].val[l] = vcombine_s16(vmovn_s32(i1), vmovn_s32(i2));
            }
        }
        for (int l = 0; l < 2; ++l) {
            auto s8 = vcombine_s8(vmovn_s16(q[ib32].val[2*l+0]), vmovn_s16(q[ib32].val[2*l+1]));
            vst1q_s8((int8_t *)block + 16*l, s8);
        }
        auto qb = q8_k + 64*ib32;
        for (int l = 0; l < 8; ++l) {
            qb[8*l] = block[l];
        }
    }
    return dnew;
}

// TODO: move this to iqk_gemm_iquants
void iqk_convert_iq4_xs_q8_k_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%QK_K == 0);
    GGML_ASSERT(nrc_x%8 == 0);

    int nb = n/QK_K;

    const block_iq4_xs * x8[8];

    block_q8_k_r8 * y = (block_q8_k_r8 *)vy;

    auto values = vld1q_s8(iq4k_values);

    int8_t   ls[16];
    float    dnew[8];
    uint32_t block[8];
    int8x16x2_t xv[8];

    for (int ix = 0; ix < nrc_x; ix += 8) {
        for (int k = 0; k < 8; ++k) x8[k] = (const block_iq4_xs *)((const char *)vx + (ix + k)*bx);
        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 8; ++k) {
                float d = GGML_FP16_TO_FP32(x8[k][i].d);
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    ls[2*ib32+0] = ls[2*ib32+1] = (((x8[k][i].scales_l[ib32/2] >> 4*(ib32%2)) & 0xf) | (((x8[k][i].scales_h >> 2*ib32) & 3) << 4)) - 32;
                    auto bits = vld1q_u8(x8[k][i].qs + 16*ib32);
                    xv[ib32].val[0] = vqtbl1q_s8(values, vandq_u8(bits, vdupq_n_u8(0xf)));
                    xv[ib32].val[1] = vqtbl1q_s8(values, vshrq_n_u8(bits, 4));
                }
                dnew[k] = d * convert_to_q8_k_r8(1.f/127, xv, ls, block, (uint32_t *)y[i].qs + k);
            }
            vst1_f16((float16_t *)y[i].d + 0, vcvt_f16_f32(vld1q_f32(dnew+0)));
            vst1_f16((float16_t *)y[i].d + 4, vcvt_f16_f32(vld1q_f32(dnew+4)));
        }
        y += nb;
    }
}

}

bool iqk_convert_kquants_q8X_r8(int type, int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    switch (ggml_type(type)) {
        case GGML_TYPE_Q2_K: iqk_convert_q2_k_q8_k_r8(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q3_K: iqk_convert_q3_k_q8_k_r8(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q4_K: iqk_convert_q4_k_q8_1_r8(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q5_K: iqk_convert_q5_k_q8_1_r8(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q6_K: iqk_convert_q6_k_q8_0_r8(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_IQ4_XS: iqk_convert_iq4_xs_q8_k_r8(n, vx, bx, vy, nrc_x); break;
        default: return false;
    }
    return true;
}

bool iqk_set_kernels_kquants(int ne00, int typeA, int typeB, std::array<mul_mat_t, IQK_MAX_NY>& kernels, [[maybe_unused]] mul_mat_t& func16) {

    auto etypeA = ggml_type(typeA);
    auto expected_type_B = etypeA == GGML_TYPE_IQ4_XS_R8 || etypeA == GGML_TYPE_Q4_K_R4 || etypeA == GGML_TYPE_Q5_K_R4 ? GGML_TYPE_Q8_K32
                         //: etypeA == GGML_TYPE_Q8_K_R8 ? GGML_TYPE_Q8_KR8
                         : etypeA == GGML_TYPE_Q8_KV || etypeA == GGML_TYPE_Q8_KV_R8 ? GGML_TYPE_Q8_KV
                         : etypeA == GGML_TYPE_Q6_K ? GGML_TYPE_Q8_0_X4
                         : etypeA == GGML_TYPE_Q4_K  || etypeA == GGML_TYPE_Q5_K ? GGML_TYPE_Q8_1_X4
                         : GGML_TYPE_Q8_K;

    if (ne00%QK_K != 0 || ggml_type(typeB) != expected_type_B) {
        return false;
    }

    func16 = nullptr;

    switch (typeA) {
        case GGML_TYPE_Q2_K:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_K_q8_K_T, DequantizerQ2K, kernels)
            break;
        case GGML_TYPE_Q3_K:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_K_q8_K_T, DequantizerQ3K, kernels)
            break;
        case GGML_TYPE_Q4_K:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_k_q8_1_x4, DequantizerQ4K, kernels)
            break;
        case GGML_TYPE_Q5_K:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_k_q8_1_x4, DequantizerQ5K, kernels)
            break;
        case GGML_TYPE_Q6_K:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q6_k_q8_0_x4, kernels)
            break;
        case GGML_TYPE_IQ4_XS:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_K_q8_K_T, DequantizerIQ4XS, kernels)
            break;
        case GGML_TYPE_Q2_K_R4:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q2_k_r4_q8_k, kernels)
            break;
        case GGML_TYPE_Q3_K_R4:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q3_k_r4_q8_k, kernels)
            break;
        case GGML_TYPE_Q4_K_R4:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q4_k_r4_q8_k, kernels)
            break;
        case GGML_TYPE_Q5_K_R4:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q5_k_r4_q8_k, kernels)
            break;
        case GGML_TYPE_Q6_K_R4:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q6_k_r4_q8_k, kernels)
            break;
        case GGML_TYPE_IQ4_XS_R8:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_iq4_xs_r8_q8_k, kernels)
            break;
        case GGML_TYPE_Q8_K_R8:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q8_k_r8_q8_k, kernels)
            break;
        case GGML_TYPE_Q8_KV:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q8_KV_q8_KV, kernels)
            kernels[0] = mul_mat_q8_KV_q8_KV_1;
            func16 = mul_mat_q8_KV_q8_KV<16>;
            break;
        case GGML_TYPE_Q8_KV_R8:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q8_KV_r8_q8_KV, kernels);
            break;
        default:
            return false;
    }

    return true;

}

extern "C" IQK_API bool iqk_iq4_xs_zmm_up_gate_rows(
        long, long, long, int,
        const void *, const void *, long,
        const void *, long,
        float *, long, long,
        const void *, float,
        long, long) {
    return false;
}

extern "C" IQK_API bool iqk_q4_k_zmm_up_gate_rows(
        long, long, long, int,
        const void *, const void *, long,
        const void *, long,
        float *, long, long,
        const void *, float,
        long, long) {
    return false;
}

#endif

namespace {

#ifdef __AVX2__
template <int nrc_y>
static void mul_mat_q8_KV_q8_KV_1(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(n%32 == 0);
    if (nrc_y == 1 && nrc_x == 1) { 
        auto dx = (const float *)vx;
        auto dy = (const float *)info.src1_row(0);
#ifdef HAVE_FANCY_SIMD
        auto sy = (const int32_t *)(dy + 1);
        auto x = (const int8_t *)(dx + 2);
        auto y = (const int8_t *)(dy + 2);
        auto isum = _mm512_setzero_si512();
        for (int i = 0; i < n/64; ++i) {
            auto qx = _mm512_loadu_si512((const __m512i *)x + i);
            auto qy = _mm512_loadu_si512((const __m512i *)y + i);
            isum = _mm512_dpbusd_epi32(isum, _mm512_add_epi8(qx, _mm512_set1_epi8(127)), qy); 
        }
        auto isum256 = _mm256_add_epi32(_mm512_castsi512_si256(isum), _mm512_extracti32x8_epi32(isum, 1)); 
        for (int i = 2*(n/64); i < n/32; ++i) {
            auto qx = _mm256_loadu_si256((const __m256i *)x + i);
            auto qy = _mm256_loadu_si256((const __m256i *)y + i);
            isum256 = _mm256_dpbusd_epi32(isum256, _mm256_add_epi8(qx, _mm256_set1_epi8(127)), qy); 
        }
        info.store(0, 0, dx[0]*dy[0]*(hsum_i32_8(isum256) - 127*sy[0]));
#else
        auto x = (const int8_t *)(dx + 2);
        auto y = (const int8_t *)(dy + 2);
        auto isum = _mm256_setzero_si256();
        for (int i = 0; i < n/32; ++i) {
            auto qx = _mm256_loadu_si256((const __m256i *)x + i);
            auto qy = _mm256_loadu_si256((const __m256i *)y + i);
            auto dot = _mm256_maddubs_epi16(_mm256_sign_epi8(qx, qx), _mm256_sign_epi8(qy, qx));
            isum = _mm256_add_epi32(isum, _mm256_madd_epi16(_mm256_set1_epi16(1), dot));
        }
        info.store(0, 0, dx[0]*dy[0]*hsum_i32_8(isum));
#endif
        return;
    }
    __m256i qx[2];
    __m256i acc[2*nrc_y] = {};
    float   dy[nrc_y];
#ifdef HAVE_FANCY_SIMD
    int32_t sy[nrc_y];
#else
    __m256i sx[2];
    auto m1 = _mm256_set1_epi16(1);
#endif
    const int8_t * q8y[nrc_y];
    for (int iy = 0; iy < nrc_y; ++iy) {
        auto dptr = (const float *)info.src1_row(iy);
        dy[iy] = dptr[0];
#ifdef HAVE_FANCY_SIMD
        auto iptr = (const int32_t *)(dptr+1);
        sy[iy] = -127*iptr[0];
#endif
        q8y[iy] = (const int8_t *)(dptr + 2);
    }
    for (int ix = 0; ix < nrc_x; ++ix) {
        auto dx  = (const float *)((const char *)vx + ix*bx);
        auto q8x = (const int8_t *)(dx + 2);
        for (int i = 0; i < n/64; ++i) {
            for (int j = 0; j < 2; ++j) {
#ifdef HAVE_FANCY_SIMD
                qx[j] = _mm256_add_epi8(_mm256_loadu_si256((const __m256i *)q8x + 2*i + j), _mm256_set1_epi8(127));
#else
                qx[j] = _mm256_loadu_si256((const __m256i *)q8x + 2*i + j);
                sx[j] = _mm256_sign_epi8(qx[j], qx[j]);
#endif
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                for (int j = 0; j < 2; ++j) {
#ifdef HAVE_FANCY_SIMD
                    acc[2*iy+j] = _mm256_dpbusd_epi32(acc[2*iy+j], qx[j], _mm256_loadu_si256((const __m256i *)q8y[iy] + 2*i + j));
#else
                    auto dot = _mm256_maddubs_epi16(sx[j], _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)q8y[iy] + 2*i + j), qx[j]));
                    acc[2*iy+j] = _mm256_add_epi32(acc[2*iy+j], _mm256_madd_epi16(m1, dot));
#endif
                }
            }
        }
        if (int i = 2*(n/64); i < n/32) {
#ifdef HAVE_FANCY_SIMD
            qx[0] = _mm256_add_epi8(_mm256_loadu_si256((const __m256i *)q8x + i), _mm256_set1_epi8(127));
#else
            qx[0] = _mm256_loadu_si256((const __m256i *)q8x + i);
            sx[0] = _mm256_sign_epi8(qx[0], qx[0]);
#endif
            for (int iy = 0; iy < nrc_y; ++iy) {
#ifdef HAVE_FANCY_SIMD
                acc[2*iy] = _mm256_dpbusd_epi32(acc[2*iy], qx[0], _mm256_loadu_si256((const __m256i *)q8y[iy] + i));
#else
                auto dot = _mm256_maddubs_epi16(sx[0], _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)q8y[iy] + i), qx[0]));
                acc[2*iy] = _mm256_add_epi32(acc[2*iy], _mm256_madd_epi16(m1, dot));
#endif
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            auto sumi = hsum_i32_8(_mm256_add_epi32(acc[2*iy], acc[2*iy+1]));
#ifdef HAVE_FANCY_SIMD
            info.store(ix, iy, dx[0]*dy[iy]*(sumi+sy[iy]));
#else
            info.store(ix, iy, dx[0]*dy[iy]*sumi);
#endif
            acc[2*iy] = acc[2*iy+1] = _mm256_setzero_si256();
        }
    }
}

#ifdef HAVE_FANCY_SIMD
template <int nrc_y>
static void mul_mat_q8_KV_q8_KV_8(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%8 == 0);
    GGML_ASSERT(n%32 == 0);
    __m512i qx[4];
    __m512i acc[nrc_y <= 4 ? 2*nrc_y : nrc_y] = {};
    float dy[nrc_y];
    int32_t sy[nrc_y];
    const int8_t * q8y[nrc_y];
    for (int iy = 0; iy < nrc_y; ++iy) {
        auto dptr = (const float *)info.src1_row(iy);
        dy[iy] = dptr[0];
        auto iptr = (const int32_t *)(dptr + 1);
        sy[iy] = -64*iptr[0];
        q8y[iy] = (const int8_t *)(dptr + 2);
    }
    const int8_t * q8x[8];
    float dx[8];
    for (int ix = 0; ix < nrc_x; ix += 8) {
        for (int kx = 0; kx < 8; ++kx) {
            auto dptr = (const float *)((const char *)vx + (ix+kx)*bx);
            dx[kx] = dptr[0];
            q8x[kx] = (const int8_t *)(dptr + 2);
        }
        for (int i = 0; i < n/32; ++i) {
            for (int kx = 0; kx < 4; ++kx) {
                qx[kx] = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)q8x[kx+0] + i)),
                                                                   _mm256_loadu_si256((const __m256i *)q8x[kx+4] + i), 1);
            }
            auto t0 = _mm512_unpacklo_epi32(qx[0], qx[1]);
            auto t1 = _mm512_unpacklo_epi32(qx[2], qx[3]);
            auto t2 = _mm512_unpackhi_epi32(qx[0], qx[1]);
            auto t3 = _mm512_unpackhi_epi32(qx[2], qx[3]);
            qx[0] = _mm512_xor_si512(_mm512_unpacklo_epi64(t0, t1), _mm512_set1_epi8(-128));
            qx[1] = _mm512_xor_si512(_mm512_unpackhi_epi64(t0, t1), _mm512_set1_epi8(-128));
            qx[2] = _mm512_xor_si512(_mm512_unpacklo_epi64(t2, t3), _mm512_set1_epi8(-128));
            qx[3] = _mm512_xor_si512(_mm512_unpackhi_epi64(t2, t3), _mm512_set1_epi8(-128));
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto y256 = _mm256_loadu_si256((const __m256i *)q8y[iy] + i);
                auto y = _mm512_inserti32x8(_mm512_castsi256_si512(y256), y256, 1);
                if constexpr (nrc_y <= 4) {
                    acc[2*iy+0] = _mm512_dpbusd_epi32(acc[2*iy+0], qx[0], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0x00)));
                    acc[2*iy+1] = _mm512_dpbusd_epi32(acc[2*iy+1], qx[1], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0x55)));
                    acc[2*iy+0] = _mm512_dpbusd_epi32(acc[2*iy+0], qx[2], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0xaa)));
                    acc[2*iy+1] = _mm512_dpbusd_epi32(acc[2*iy+1], qx[3], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0xff)));
                } else {
                    acc[iy] = _mm512_dpbusd_epi32(acc[iy], qx[0], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0x00)));
                    acc[iy] = _mm512_dpbusd_epi32(acc[iy], qx[1], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0x55)));
                    acc[iy] = _mm512_dpbusd_epi32(acc[iy], qx[2], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0xaa)));
                    acc[iy] = _mm512_dpbusd_epi32(acc[iy], qx[3], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0xff)));
                }
            }
        }
        auto scales_x = _mm256_loadu_ps(dx);
        for (int iy = 0; iy < nrc_y; ++iy) {
            if constexpr (nrc_y <= 4) {
                auto ss = _mm512_add_epi32(_mm512_add_epi32(acc[2*iy+0], acc[2*iy+1]), _mm512_set1_epi32(sy[iy]));
                auto sum1 = _mm_add_epi32(_mm512_extracti32x4_epi32(ss, 0), _mm512_extracti32x4_epi32(ss, 1));
                auto sum2 = _mm_add_epi32(_mm512_extracti32x4_epi32(ss, 2), _mm512_extracti32x4_epi32(ss, 3));
                auto scale = _mm256_mul_ps(scales_x, _mm256_set1_ps(dy[iy]));
                info.store(ix+0, iy, _mm_mul_ps(_mm256_castps256_ps128(scale),   _mm_cvtepi32_ps(sum1)));
                info.store(ix+4, iy, _mm_mul_ps(_mm256_extractf128_ps(scale, 1), _mm_cvtepi32_ps(sum2)));
                acc[2*iy+0] = acc[2*iy+1] = _mm512_setzero_si512();
            } else {
                acc[iy] = _mm512_add_epi32(acc[iy], _mm512_set1_epi32(sy[iy]));
                auto sum1 = _mm_add_epi32(_mm512_extracti32x4_epi32(acc[iy], 0), _mm512_extracti32x4_epi32(acc[iy], 1));
                auto sum2 = _mm_add_epi32(_mm512_extracti32x4_epi32(acc[iy], 2), _mm512_extracti32x4_epi32(acc[iy], 3));
                auto scale = _mm256_mul_ps(scales_x, _mm256_set1_ps(dy[iy]));
                info.store(ix+0, iy, _mm_mul_ps(_mm256_castps256_ps128(scale),   _mm_cvtepi32_ps(sum1)));
                info.store(ix+4, iy, _mm_mul_ps(_mm256_extractf128_ps(scale, 1), _mm_cvtepi32_ps(sum2)));
                acc[iy] = _mm512_setzero_si512();
            }
        }
    }
}
#endif
#endif

template <int k_step>
inline std::pair<mul_mat_t, int> mul_mat_kernel([[maybe_unused]] int D, int int_typeA, int nq) {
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
    if (typeA == GGML_TYPE_Q8_KV) {
#ifdef __aarch64__
        if (nq%16 == 0) return std::make_pair(mul_mat_q8_KV_q8_KV<16>, 16);
        if (nq == 1) return std::make_pair(mul_mat_q8_KV_q8_KV_1, 1);
        MAKE_FUNCS_ONLY_NRC(mul_mat_q8_KV_q8_KV, nq);
#else
        if (nq == 1) return std::make_pair(mul_mat_q8_KV_q8_KV_1<1>, 1);
#ifdef HAVE_FANCY_SIMD
        if (D%32 == 0 && k_step%8 == 0) {
            if (nq%16 == 0) return std::make_pair(mul_mat_q8_KV_q8_KV_8<16>, 16);
            MAKE_FUNCS_ONLY_NRC(mul_mat_q8_KV_q8_KV_8, nq);
        } else {
            if (nq%16 == 0) return std::make_pair(mul_mat_q8_KV_q8_KV<16>, 16);
        }
#endif
        MAKE_FUNCS_ONLY_NRC(mul_mat_q8_KV_q8_KV, nq);
#endif
    }
    else if (typeA == GGML_TYPE_Q8_KV_R8) {
        MAKE_FUNCS_ONLY_NRC(mul_mat_q8_KV_r8_q8_KV, nq);
    }
    GGML_ABORT("Fatal error");
}

inline std::pair<mul_mat_t, int> mul_mat_kernel(int D, int int_typeA, int nq, int k_step) {
    switch (k_step) {
        case  32: return mul_mat_kernel< 32>(D, int_typeA, nq);
        case  64: return mul_mat_kernel< 64>(D, int_typeA, nq);
        case 128: return mul_mat_kernel<128>(D, int_typeA, nq);
        default: GGML_ABORT("Fatal error");
    }
}

}

void iqk_gemm_q8kv_fa(int D, int nq, int type_k, const char * k, size_t stride_k, DataInfo& info, int k_step) {
    auto [mul_mat, nrc_q] = mul_mat_kernel(D, type_k, nq, k_step);
    for (int iq = 0; iq < nq/nrc_q; ++iq) {
        mul_mat(D, k, stride_k, info, k_step);
        info.cur_y += nrc_q;
    }
    int iq = nrc_q*(nq/nrc_q);
    if (iq < nq) {
        auto [mul_mat1, nrc_q1] = mul_mat_kernel(D, type_k, nq - iq, k_step);
        GGML_ASSERT(nrc_q1 == nq - iq);
        mul_mat1(D, k, stride_k, info, k_step);
    }
}

#else

extern "C" IQK_API bool iqk_iq4_xs_zmm_up_gate_rows(
        long, long, long, int,
        const void *, const void *, long,
        const void *, long,
        float *, long, long,
        const void *, float,
        long, long) {
    return false;
}

extern "C" IQK_API bool iqk_q4_k_zmm_up_gate_rows(
        long, long, long, int,
        const void *, const void *, long,
        const void *, long,
        float *, long, long,
        const void *, float,
        long, long) {
    return false;
}

#endif
