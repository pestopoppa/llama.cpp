#pragma once

#include <algorithm>
#include <cstdint>
#include <climits>

#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#undef GGML_COMMON_IMPL_CPP
#undef GGML_COMMON_DECL_C

#if defined(__AVX512BW__)
#include <immintrin.h>
#endif

namespace leannative {

struct interval {
    int64_t lo, hi;

    constexpr interval times(uint32_t n) const { return {lo*n, hi*n}; }
    constexpr bool fits16() const { return lo >= INT16_MIN && hi <= INT16_MAX; }
    constexpr bool fits32() const { return lo >= INT32_MIN && hi <= INT32_MAX; }

    constexpr int64_t depth16() const {
        return std::min(lo < 0 ? INT16_MIN/lo : INT64_MAX, hi > 0 ? INT16_MAX/hi : INT64_MAX);
    }
};

enum class op { maddubs, maddwd };

struct certificate {
    interval pair, sum;
    bool valid_operands, exact;
};

// Independent lanes attain both extrema by repeating a corner of the product rectangle.
// Signed byte domains describe mathematical products before any sign transfer.
constexpr certificate certify(interval a, interval b, op instruction, uint32_t depth) {
    const bool narrow = instruction == op::maddubs;
    if (a.lo > a.hi || b.lo > b.hi || a.lo < (narrow ? 0 : INT16_MIN) ||
        a.hi > (narrow ? UINT8_MAX : INT16_MAX) || b.lo < (narrow ? INT8_MIN : INT16_MIN) ||
        b.hi > (narrow ? INT8_MAX : INT16_MAX)) {
        return {{}, {}, false, false};
    }
    const auto products = {a.lo*b.lo, a.lo*b.hi, a.hi*b.lo, a.hi*b.hi};
    const interval pair = {2*std::min(products), 2*std::max(products)};
    const interval sum = pair.times(depth);
    return {pair, sum, true, narrow ? pair.fits16() && sum.fits16() : pair.fits32() && sum.fits32()};
}

constexpr interval s8 = {-128, 127};
constexpr interval q4 = certify({0, 15}, s8, op::maddubs, 1).pair;
constexpr interval iq4 = certify({-127, 113}, s8, op::maddwd, 1).pair;
constexpr interval q8 = certify(s8, s8, op::maddwd, 1).pair;
static_assert(q4.depth16() == 8 && iq4.depth16() == 1 && q8.depth16() == 0, "unsafe depth");
static_assert(q4.times(128*63).fits32() && iq4.times(128*32).fits32() && q8.times(16).fits32(),
              "scaled block overflow");

// MI210 CDNA2, ideal per CU cycle. Even crediting packed VALU a fused MAC
// per halfword, 64 lanes x 2 MACs trail the dense int8 MFMA array.
constexpr int mi210_packed_i16_macs = 64*2;
constexpr int mi210_int8_mfma_macs = 512; // 181 TOPS / (104 CUs x 1.7 GHz x 2 ops)

#if defined(__AVX512BW__)
struct sums {
    int32_t dot, minimum;
};

inline sums block_dot(const block_q4_K & x, const block_q8_K & y) {
    static_assert(certify({0, 15}, s8, op::maddubs, 4).exact, "unsafe i16 fold");
    const auto mask = _mm512_set1_epi8(15);
    auto acc = _mm512_setzero_si512();
    int minimum = 0;
    for (int j = 0; j < 4; ++j) {
        const auto bits = _mm256_loadu_si256((const __m256i *) (x.qs + 32*j));
        const auto bytes = _mm512_inserti64x4(_mm512_castsi256_si512(bits), _mm256_srli_epi16(bits, 4), 1);
        auto p = _mm512_maddubs_epi16(_mm512_and_si512(bytes, mask), _mm512_loadu_si512(y.qs + 64*j));
        // Fold four pairs per word within each 16-byte group. Never mix scales.
        p = _mm512_add_epi16(p, _mm512_bsrli_epi128(p, 8));
        p = _mm512_add_epi16(p, _mm512_bsrli_epi128(p, 4));
        int scale[2];
        for (int h = 0; h < 2; ++h) {
            const int g = 2*j + h;
            const auto * s = x.scales;
            scale[h] = g < 4 ? s[g] & 63 : (s[g+4] & 15) | ((s[g-4] >> 6) << 4);
            const int m = g < 4 ? s[g+4] & 63 : (s[g+4] >> 4) | ((s[g] >> 6) << 4);
            minimum += m*(y.bsums[2*g] + y.bsums[2*g+1]);
        }
        const auto scales = _mm512_mask_blend_epi16(0xffff0000, _mm512_set1_epi16(scale[0]),
                                                                  _mm512_set1_epi16(scale[1]));
        acc = _mm512_mask_add_epi32(acc, 0x1111, acc, _mm512_madd_epi16(p, scales));
    }
    return {_mm512_reduce_add_epi32(acc), minimum};
}

// Sign-extend both operands before multiplication so negating -128 is unnecessary.
inline __m512i signed_pairs(__m256i a, const int8_t * b) {
    return _mm512_madd_epi16(_mm512_cvtepi8_epi16(a),
                             _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *) b)));
}

inline sums block_dot(const block_iq4_xs & x, const block_q8_K & y) {
    const auto table = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kvalues_iq4nl));
    auto acc = _mm512_setzero_si512();
    for (int g = 0; g < 8; ++g) {
        const auto bits = _mm_loadu_si128((const __m128i *) (x.qs + 16*g));
        const auto idx = _mm256_set_m128i(_mm_srli_epi16(bits, 4), bits);
        const auto v = _mm256_shuffle_epi8(table, _mm256_and_si256(idx, _mm256_set1_epi8(15)));
        const int lo = (x.scales_l[g/2] >> (4*(g%2))) & 15;
        const int scale = lo + 16*((x.scales_h >> (2*g)) & 3) - 32;
        acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(signed_pairs(v, y.qs + 32*g), _mm512_set1_epi32(scale)));
    }
    return {_mm512_reduce_add_epi32(acc), 0};
}

inline sums block_dot(const block_q8_0 & x, const block_q8_0 & y) {
    return {_mm512_reduce_add_epi32(signed_pairs(_mm256_loadu_si256((const __m256i *) x.qs), y.qs)), 0};
}

inline float fp16(ggml_half h) { return _cvtsh_ss(h); }
inline float fp16(float f) { return f; }
inline float min_scale(const block_q4_K & x) { return fp16(x.dmin); }
template<class X> inline float min_scale(const X &) { return 0; }

template<class X, class Y>
inline float dot(int blocks, const X * x, const Y * y) {
    float sum = 0;
    for (int i = 0; i < blocks; ++i) {
        const sums v = block_dot(x[i], y[i]);
        sum += fp16(y[i].d)*(fp16(x[i].d)*v.dot - min_scale(x[i])*v.minimum);
    }
    return sum;
}
#endif
} // namespace leannative
