// ak-reg-dequant-mfma-gfx90a.cuh -- clean-room register-resident Q4_0-style dequant feeding
// v_mfma_f32_16x16x16f16 (gfx90a, wave64, one wave = one 16x16 output tile).
// Variants kept: RegDequant_PreInterleave (GO) and RegDequant_VGPR (GO fallback).
// RegDequant_IssueFirst is DROPPED and intentionally not present. Zero LDS; 4 MFMA accumulator AGPRs (Occ=8).
#pragma once
#include <stdint.h>

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx90a__)
#include <hip/hip_runtime.h>

namespace ggml_hip_ak_reg_dequant {

using H  = _Float16;
using H2 = H __attribute__((ext_vector_type(2)));
using H4 = H __attribute__((ext_vector_type(4)));
using F4 = float __attribute__((ext_vector_type(4)));
using U  = uint32_t;

enum Kind { VGPR, PRE };

struct Slice { U q; H scale; H4 b0, b1; };
struct Stream {
    const U * q; const H * scale; const H4 * b; int n;
    __device__ __forceinline__ Slice load(int i) const {
        return {q[i * 64], scale[i * 16], b[i * 8 * n], b[(i * 8 + 4) * n]};
    }
};

// Inject two nibbles into the mantissas of 1024, then subtract 1024 + 8.
__device__ __forceinline__ H2 unpack(U q, H2 scale) {
    H2 h = __builtin_bit_cast(H2, (q & 0x000f000fu) | 0x64006400u);
    return (h - H2{1032, 1032}) * scale;
}

template <Kind V>
__device__ __forceinline__ F4 step(Slice x, F4 acc) {
    H2 d{x.scale, x.scale};
    H2 a = unpack(x.q, d), b = unpack(x.q >> 4, d);
    H2 c = unpack(x.q >> 8, d), f = unpack(x.q >> 12, d);
    H4 lo, hi;
    if constexpr (V == PRE) {
        lo = H4{a[0], a[1], b[0], b[1]};
        hi = H4{c[0], c[1], f[0], f[1]};
    } else {
        lo = H4{a[0], c[0], a[1], c[1]};
        hi = H4{b[0], f[0], b[1], f[1]};
    }
    acc = __builtin_amdgcn_mfma_f32_16x16x16f16(lo, x.b0, acc, 0, 0, 0);
    return __builtin_amdgcn_mfma_f32_16x16x16f16(hi, x.b1, acc, 0, 0, 0);
}

// Launch with blockDim=64 (one wave), grid=(m/16, n/16); k % 128 == 0.
template <Kind V>
__device__ __forceinline__ void gemm(const U * q, const H * scales, const H4 * b,
                                     float * out, int k, int n) {
    int t = threadIdx.x, row = t % 16, group = t / 16;
    int blocks = k / 32, m0 = blockIdx.x * 16, col = blockIdx.y * 16 + row;
    int base = blockIdx.x * blocks;
    Stream s{q + 64 * base + (V == PRE ? t : row * 4 + group),
             scales + 16 * base + row, b + group * n + col, n};
    F4 acc{};
    #pragma unroll 1
    for (int i = 0; i < blocks; i += 4) {
        Slice data[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) data[j] = s.load(i + j);
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc = step<V>(data[j], acc);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) out[(m0 + group * 4 + j) * n + col] = acc[j];
}

}  // namespace ggml_hip_ak_reg_dequant
#endif  // __HIP_DEVICE_COMPILE__ && __gfx90a__
