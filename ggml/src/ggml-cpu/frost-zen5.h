// SPDX-License-Identifier: MIT
#pragma once

#define GGML_COMMON_DECL_CPP
#include "../ggml-common.h"
#include <immintrin.h>
#include <cassert>
#include <cmath>
#include <cstring>

constexpr int QK_FROST = 128;

struct block_frost3 {
    static constexpr int bits = 3;
    ggml_half d;
    uint8_t tables[10];
    uint8_t qs[48];
};

struct block_frost4 {
    static constexpr int bits = 4;
    ggml_half d;
    uint8_t tables[8];
    uint8_t qs[64];
};

static_assert(sizeof(block_frost3) == 60, "wrong FROST3 block size");
static_assert(sizeof(block_frost4) == 74, "wrong FROST4 block size");

struct frost_codebook {
    int8_t bank[2][256];
};

namespace frost {

inline float scale(ggml_half d) {
    return _cvtsh_ss(d & 0x7fff);
}

// Both streams start at the least significant bit of byte zero.
inline int unpack(const uint8_t * p, int i, int bits) {
    const int offset = i * bits;
    const int shift = offset % 8;
    p += offset / 8;
    const int word = p[0] | (shift + bits > 8 ? p[1] << 8 : 0);
    return (word >> shift) & ((1 << bits) - 1);
}

inline void pack(uint8_t * p, int i, int bits, int value) {
    assert(value >= 0 && value < (1 << bits));
    const int offset = i * bits;
    const int shift = offset % 8;
    p += offset / 8;
    p[0] |= uint8_t(value << shift);
    if (shift + bits > 8) {
        p[1] |= uint8_t(value >> (8 - shift));
    }
}

template<class B>
inline void encode(B & b, float d, const uint8_t * tables, const uint8_t * indices) {
    b = {};
    b.d = _cvtss_sh(d, 0);
    for (int g = 0; g < 16; ++g) {
        pack(b.tables, g, 8 - B::bits, tables[g]);
    }
    for (int i = 0; i < QK_FROST; ++i) {
        pack(b.qs, i, B::bits, indices[i]);
    }
}

// Exhaustive test encoder for a supplied signed scale and codebook.
template<class B>
inline void quantize(B & b, float d, const float * x, const frost_codebook & cb) {
    const ggml_half h = _cvtss_sh(d, 0);
    const int8_t * bank = cb.bank[h >> 15];
    constexpr int n = 1 << B::bits;
    uint8_t tables[16], indices[128];
    for (int g = 0; g < 16; ++g) {
        double best = HUGE_VAL;
        for (int t = 0; t < 256/n; ++t) {
            double error = 0;
            uint8_t idx[8] = {};
            for (int j = 0; j < 8; ++j) {
                double nearest = HUGE_VAL;
                for (int v = 0; v < n; ++v) {
                    const double diff = x[8*g+j] - scale(h)*bank[t*n+v];
                    if (diff*diff < nearest) {
                        nearest = diff*diff;
                        idx[j] = v;
                    }
                }
                error += nearest;
            }
            if (error < best) {
                best = error;
                tables[g] = t;
                std::memcpy(indices + 8*g, idx, 8);
            }
        }
    }
    encode(b, d, tables, indices);
}

template<class B>
inline int value(const B & b, int i, const frost_codebook & cb) {
    const int t = unpack(b.tables, i/8, 8 - B::bits);
    return cb.bank[b.d >> 15][(t << B::bits) | unpack(b.qs, i, B::bits)];
}

template<class B>
inline void dequantize(const B & b, float * x, const frost_codebook & cb) {
    for (int i = 0; i < QK_FROST; ++i) {
        x[i] = scale(b.d)*value(b, i, cb);
    }
}

template<class B>
inline float dot_ref(int k, const B * w, const block_q8_0 * a, const frost_codebook & cb, int32_t * sums = nullptr) {
    assert(k % QK_FROST == 0);
    double result = 0;
    for (int q = 0; q < k/32; ++q) {
        const B & b = w[q/4];
        int sum = 0;
        for (int j = 0; j < 32; ++j) {
            sum += value(b, 32*(q%4)+j, cb)*a[q].qs[j];
        }
        if (sums) {
            sums[q] = sum;
        }
        result += double(scale(b.d))*_cvtsh_ss(a[q].d)*sum;
    }
    return float(result);
}

template<class B>
inline __m512i decode64(const B & b, int half, const frost_codebook & cb) {
    constexpr int bits = B::bits;
    const int8_t * bank = cb.bank[b.d >> 15];
    uint64_t bases[8];
    for (int g = 0; g < 8; ++g) {
        const int table = unpack(b.tables, 8*half+g, 8-bits);
        bases[g] = uint64_t(table << bits)*0x0101010101010101ULL;
    }
    // Expand each group into one qword without reading past the block.
    const __mmask64 groups = bits == 3 ? 0x0707070707070707ULL : 0x0f0f0f0f0f0f0f0fULL;
    const __m512i data = _mm512_maskz_expandloadu_epi8(groups, b.qs + half*8*bits);
    const __m512i shifts = _mm512_set1_epi64(0x0706050403020100ULL*bits);
    const __m512i codes = _mm512_multishift_epi64_epi8(shifts, data);
    const __m512i idx = _mm512_or_si512(_mm512_loadu_si512(bases),
            _mm512_and_si512(codes, _mm512_set1_epi8((1 << bits)-1)));
    const __mmask64 upper = _mm512_movepi8_mask(idx);
    const __m512i lo = _mm512_permutex2var_epi8(_mm512_loadu_si512(bank), idx, _mm512_loadu_si512(bank+64));
    const __m512i hi = _mm512_mask2_permutex2var_epi8(
            _mm512_loadu_si512(bank+128), idx, upper, _mm512_loadu_si512(bank+192));
    return _mm512_mask_blend_epi8(upper, lo, hi);
}

// Activations and optional integer traces are row-major, with k/32 entries per row.
template<int M, class B>
inline void dot_tile(int k, const B * w, const block_q8_0 * a, const frost_codebook & cb,
                     float * out, int32_t * sums = nullptr) {
    assert(k % QK_FROST == 0);
    double acc[M] = {};
    const __m512i bias = _mm512_set1_epi8(-128);
    for (int q = 0; q < k/32; q += 2) {
        const __m512i weights = decode64(w[q/4], (q/2)%2, cb);
        // (a + 128)*w - 128*w preserves both signed endpoints.
        const __m512i correction = _mm512_dpbusd_epi32(_mm512_setzero_si512(), bias, weights);
        const __m512i init = _mm512_sub_epi32(_mm512_setzero_si512(), correction);
        const double d = scale(w[q/4].d);
        for (int m = 0; m < M; ++m) {
            const int pos = m*(k/32) + q;
            const block_q8_0 * x = a + pos;
            const __m512i bytes = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) x[0].qs)),
                _mm256_loadu_si256((const __m256i *) x[1].qs), 1);
            const __m512i dots = _mm512_dpbusd_epi32(init, _mm512_xor_si512(bytes, bias), weights);
            const int s0 = _mm512_mask_reduce_add_epi32(0x00ff, dots);
            const int s1 = _mm512_mask_reduce_add_epi32(0xff00, dots);
            if (sums) {
                sums[pos] = s0;
                sums[pos+1] = s1;
            }
            acc[m] += d*_cvtsh_ss(x[0].d)*s0;
            acc[m] += d*_cvtsh_ss(x[1].d)*s1;
        }
    }
    for (int m = 0; m < M; ++m) {
        out[m] = float(acc[m]);
    }
}

} // namespace frost

inline float ggml_vec_dot_frost3_q8_0_zen5(int k, const block_frost3 * w, const block_q8_0 * a,
                                           const frost_codebook & cb, int32_t * sums = nullptr) {
    float out;
    frost::dot_tile<1>(k, w, a, cb, &out, sums);
    return out;
}

inline float ggml_vec_dot_frost4_q8_0_zen5(int k, const block_frost4 * w, const block_q8_0 * a,
                                           const frost_codebook & cb, int32_t * sums = nullptr) {
    float out;
    frost::dot_tile<1>(k, w, a, cb, &out, sums);
    return out;
}
