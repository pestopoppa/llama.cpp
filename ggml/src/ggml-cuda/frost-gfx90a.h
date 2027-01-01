// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cmath>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define FROST_HD __host__ __device__
#else
#define FROST_HD
#endif

namespace frost {

inline bool mfma_enabled() {
    const char * v = std::getenv("GGML_HIP_FROST_MFMA");
    return v && v[0] == '1' && v[1] == 0;
}

// Little-endian binary16 followed by a contiguous LSB-first index stream.
template<int Bits>
struct block {
    static_assert(Bits == 3 || Bits == 4, "unsupported index width");
    static constexpr int format_id = Bits == 3 ? 160 : 161;
    uint16_t scale;
    uint8_t indices[16 * Bits];
};

using block_frost3 = block<3>;
using block_frost4 = block<4>;
static_assert(sizeof(block_frost3) == 50 && sizeof(block_frost4) == 66, "block layout");

struct codebook {
    int8_t bank[2][16][8];
};

FROST_HD inline float magnitude(uint16_t h) {
    const int e = (h >> 10) & 31;
    const int m = h & 1023;
    if (e == 31) {
        return m ? NAN : INFINITY;
    }
    return ldexpf(float(e ? 1024 + m : m), e ? e - 25 : -24);
}

template<int Bits>
FROST_HD inline bool lookup(const codebook & book, unsigned bank, unsigned i, unsigned code, int8_t & value) {
    if (bank >= 2 || i >= 128 || code >= (1u << Bits)) {
        return false;
    }
    // Eight 3-bit values or sixteen 4-bit values per sub-group.
    const unsigned row = Bits == 3 ? i / 8 : 2 * (i / 16) + (code >> 3);
    value = book.bank[bank][row][code & 7];
    return true;
}

template<int Bits>
FROST_HD inline int8_t decode(const block<Bits> & b, const codebook & book, unsigned i) {
    if (i >= 128) {
        return 0;
    }
    const unsigned byte = i * Bits / 8;
    const unsigned shift = i * Bits % 8;
    unsigned bits = b.indices[byte];
    if (shift + Bits > 8) {
        bits |= unsigned(b.indices[byte + 1]) << 8;
    }
    int8_t value = 0;
    lookup<Bits>(book, b.scale >> 15, i, (bits >> shift) & ((1u << Bits) - 1), value);
    return value;
}

template<int Bits>
FROST_HD inline bool dequantize(const block<Bits> & b, const codebook & book, float * dst, unsigned count) {
    if (!dst || count != 128 || (b.scale & 0x7c00) == 0x7c00) {
        return false;
    }
    const float d = magnitude(b.scale);
    for (unsigned i = 0; i < 128; ++i) {
        dst[i] = d * decode(b, book, i);
    }
    return true;
}

FROST_HD inline bool dequantize_block_frost3(const block_frost3 & b, const codebook & book,
                                            float * dst, unsigned count) {
    return dequantize(b, book, dst, count);
}

FROST_HD inline bool dequantize_block_frost4(const block_frost4 & b, const codebook & book,
                                            float * dst, unsigned count) {
    return dequantize(b, book, dst, count);
}

FROST_HD inline int dot_k32(const int8_t * a, const int8_t * b) {
    int sum = 0;
    for (int k = 0; k < 32; ++k) {
        sum += int(a[k]) * b[k];
    }
    return sum;
}

FROST_HD inline void scalar_lane(const int8_t x[][128], const int8_t y[][128], unsigned t, int acc[4]) {
    for (int k = 0; k < 128; k += 32) {
        for (int i = 0; i < 4; ++i) {
            acc[i] += dot_k32(x[t / 16 * 4 + i] + k, y[t % 16] + k);
        }
    }
}

#if defined(__HIPCC__)
// Grid (ceil(cols/16), ceil(rows/Rows)), one wave per 16 rows.
// A[rows][blocks*128], W[cols][blocks], C[rows][cols]. Verify pads four rows.
template<int Rows, int Bits>
__global__ void __launch_bounds__((Rows == 32 ? 128 : 64)) __attribute__((amdgpu_num_vgpr(64)))
frost_gemm_gfx90a_k32_i8(const int8_t * a, const block<Bits> * w, const codebook * book,
                         float * c, unsigned rows, unsigned cols, unsigned blocks) {
    static_assert(Rows == 4 || Rows == 16 || Rows == 32, "invalid tile");
    constexpr unsigned padded = Rows == 4 ? 16 : Rows;
    static_assert((padded + 16) * 128 + 16 * sizeof(float) <= 65536, "LDS limit");
    __shared__ int8_t x[padded][128];
    __shared__ int8_t y[16][128];
    __shared__ float scales[16];
    const unsigned t = threadIdx.x;
    const unsigned r0 = blockIdx.y * Rows;
    const unsigned c0 = blockIdx.x * 16;
    const unsigned col = t % 16;
    const unsigned row = t / 16 * 4;
    float sum[4] = {};
    for (unsigned b = 0; b < blocks; ++b) {
        for (unsigned j = t; j < padded * 128; j += blockDim.x) {
            const unsigned r = j / 128;
            x[r][j % 128] = r < Rows && r0 + r < rows ?
                a[(size_t(r0 + r) * blocks + b) * 128 + j % 128] : 0;
        }
        for (unsigned j = t; j < 16 * 128; j += blockDim.x) {
            const unsigned n = j / 128;
            const size_t idx = size_t(c0 + n) * blocks + b;
            y[n][j % 128] = c0 + n < cols ? decode(w[idx], *book, j % 128) : 0;
            if (j % 128 == 0) {
                scales[n] = c0 + n < cols ? magnitude(w[idx].scale) : 0;
            }
        }
        __syncthreads();
#if defined(__gfx90a__)
        using int4v = int __attribute__((ext_vector_type(4)));
        int4v acc = {};
        for (int k = 0; k < 128; k += 32) {
            for (int half_k = 0; half_k < 32; half_k += 16) {
                const unsigned off = k + half_k + row % 16;
                int lhs, rhs;
                __builtin_memcpy(&lhs, &x[t / 64 * 16 + col][off], 4);
                __builtin_memcpy(&rhs, &y[col][off], 4);
                acc = __builtin_amdgcn_mfma_i32_16x16x16i8(lhs, rhs, acc, 0, 0, 0);
            }
        }
#else
        int acc[4] = {};
        scalar_lane(x, y, t, acc);
#endif
        for (int i = 0; i < 4; ++i) {
            sum[i] += scales[col] * acc[i];
        }
        __syncthreads();
    }
    for (unsigned i = 0; i < 4; ++i) {
        if (row + i < Rows && r0 + row + i < rows && c0 + col < cols) {
            c[size_t(r0 + row + i) * cols + c0 + col] = sum[i];
        }
    }
}

template<int Rows, int Bits>
inline hipError_t launch(const int8_t * a, const block<Bits> * w, const codebook * book, float * c,
                         unsigned rows, unsigned cols, unsigned blocks, hipStream_t stream) {
    if (!mfma_enabled()) {
        return hipErrorNotSupported;
    }
    const dim3 grid((cols + 15) / 16, (rows + Rows - 1) / Rows);
    frost_gemm_gfx90a_k32_i8<Rows, Bits><<<grid, Rows == 32 ? 128 : 64, 0, stream>>>(
        a, w, book, c, rows, cols, blocks);
    return hipGetLastError();
}
#endif

} // namespace frost
#undef FROST_HD
