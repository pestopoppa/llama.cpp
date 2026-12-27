// e4m3fn-bitwise-gfx90a.cuh -- clean-room OCP FP8 E4M3FN bitwise codec + dot helpers.
// HIP-E4M3FN-AND-GDP-SKINNY-PROBE-1 Part (1). Usable from g++ -std=c++17 (no ROCm headers)
// and hipcc --offload-arch=gfx90a. gfx90a has NO native FP8 conversion; this header never
// emits a native FP8 instruction (pure integer/bit ops).
//
// Format contract (OCP 8-bit FP spec v1.0, E4M3 "FN" variant):
//   bias = 7, no Inf, S.1111.111 (0x7F/0xFF) = NaN, max finite 0x7E/0xFE = +-448,
//   0x00 = +0.0, 0x80 = -0.0 (NOT NaN -- that is the FNUZ convention of gfx942),
//   subnormals (E=0) = +-k * 2^-9, k = 1..7.
// Saturating encode ("satfinite", as in NemoChonk PR #16 plus the missing Inf case):
//   |x| > 448 and +-Inf -> 0x7E/0xFE; NaN -> sign-preserving NaN (0x7F or 0xFF; OCP defines
//   both as NaN, we keep the input sign bit so the byte is a pure function of the f32 bits);
//   +-0 -> 0x00/0x80; RNE everywhere, underflow keeps the sign (-tiny -> 0x80).
#pragma once
#include <stdint.h>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define E4M3_HD __host__ __device__ __forceinline__
#else
#define E4M3_HD inline
#endif

#if defined(__gfx90a__) && defined(E4M3FN_USE_NATIVE_FP8)
#error "gfx90a has no native FP8 cvt; gfx942 v_cvt_*fp8 are FNUZ-flavoured on MI300 -- forbidden here"
#endif

namespace e4m3fn {

E4M3_HD uint32_t f32_bits(float f) { uint32_t u; __builtin_memcpy(&u, &f, 4); return u; }
E4M3_HD float bits_f32(uint32_t u) { float f; __builtin_memcpy(&f, &u, 4); return f; }

// ---- decode: byte -> IEEE-754 binary32 bits, no table ----
E4M3_HD uint32_t e4m3fn_to_f32_bits(uint8_t b) {
  const uint32_t s = (uint32_t)(b & 0x80u) << 24;
  const uint32_t e = (b >> 3) & 0xFu;
  const uint32_t m = b & 0x7u;
  if (e == 0xFu && m == 0x7u) return s | 0x7FC00000u;               // qNaN, sign kept
  if (e != 0u) return s | ((e + 120u) << 23) | (m << 20);            // normal: rebias 7 -> 127
  if (m == 0u) return s;                                             // signed zero
  // subnormal m*2^-9: leading-one position p in {0,1,2}
  const uint32_t p = (m >= 4u) ? 2u : ((m >= 2u) ? 1u : 0u);
  return s | ((p + 118u) << 23) | ((m - (1u << p)) << (23u - p));
}
E4M3_HD float e4m3fn_to_f32_bitwise(uint8_t b) { return bits_f32(e4m3fn_to_f32_bits(b)); }
// Every finite E4M3FN value is exact in BF16 (3 mantissa bits <= 7).
E4M3_HD uint16_t e4m3fn_to_bf16_bits(uint8_t b) { return (uint16_t)(e4m3fn_to_f32_bits(b) >> 16); }

// ---- saturating RNE encode: f32 -> byte ----
E4M3_HD uint8_t f32_bits_to_e4m3fn_sat(uint32_t u) {
  const uint8_t s = (uint8_t)((u >> 24) & 0x80u);
  const uint32_t a = u & 0x7FFFFFFFu;
  if (a > 0x7F800000u) return (uint8_t)(s | 0x7Fu);                  // NaN (sign-preserving)
  if (a >= 0x43E00000u) return (uint8_t)(s | 0x7Eu);                 // >=448, +-Inf: satfinite
  if (a >= 0x3C800000u) {                                            // >= 2^-6: normal result
    const uint32_t r = a - (120u << 23);                             // rebias 127 -> 7
    uint32_t v = r >> 20;
    const uint32_t rem = r & 0xFFFFFu;
    v += (rem > 0x80000u || (rem == 0x80000u && (v & 1u))) ? 1u : 0u;
    if (v > 0x7Eu) v = 0x7Eu;                                        // (448,464] -> 448
    return (uint8_t)(s | v);
  }
  const uint32_t ea = a >> 23;                                       // subnormal result
  if (ea == 0u) return s;                                            // f32 denormal/zero
  const uint32_t shift = 141u - ea;                                  // units of 2^-9
  if (shift >= 25u) return s;                                        // < 2^-10 -> signed 0
  const uint32_t full = (a & 0x7FFFFFu) | 0x800000u;
  uint32_t q = full >> shift;
  const uint32_t rem = full & ((1u << shift) - 1u), half = 1u << (shift - 1u);
  q += (rem > half || (rem == half && (q & 1u))) ? 1u : 0u;          // q==8 -> 0x08 = 2^-6
  return (uint8_t)(s | q);
}
E4M3_HD uint8_t f32_to_e4m3fn_sat_bitwise(float f) { return f32_bits_to_e4m3fn_sat(f32_bits(f)); }

// ---- FNUZ contrast reference (gfx942 / MI300 native fp8): bias 8, 0x80 = NaN, max 240, no -0 ----
E4M3_HD float e4m3fnuz_to_f32_reference(uint8_t b) {
  if (b == 0x80u) return bits_f32(0x7FC00000u);
  const uint32_t s = (uint32_t)(b & 0x80u) << 24, e = (b >> 3) & 0xFu, m = b & 7u;
  if (e != 0u) return bits_f32(s | ((e + 119u) << 23) | (m << 20));
  if (m == 0u) return 0.0f;
  const uint32_t p = (m >= 4u) ? 2u : ((m >= 2u) ? 1u : 0u);
  return bits_f32(s | ((p + 117u) << 23) | ((m - (1u << p)) << (23u - p)));
}

// Strict FN-vs-FNUZ divergence check. Returns a bitmask; all 6 bits set (0x3F) == pass.
enum : uint32_t {
  FN_NEG_ZERO_0x80 = 1u, FNUZ_NAN_0x80 = 2u, FN_MAX_448 = 4u, FNUZ_MAX_240 = 8u,
  BIAS_7_VS_8 = 16u, FN_NAN_0x7F = 32u, FN_VS_FNUZ_ALL = 63u
};
E4M3_HD uint32_t e4m3fn_vs_fnuz_check() {
  uint32_t ok = 0;
  const float z = e4m3fn_to_f32_bitwise(0x80);
  if (f32_bits(z) == 0x80000000u) ok |= FN_NEG_ZERO_0x80;
  const float nz = e4m3fnuz_to_f32_reference(0x80);
  if (nz != nz) ok |= FNUZ_NAN_0x80;
  if (e4m3fn_to_f32_bitwise(0x7E) == 448.0f) ok |= FN_MAX_448;
  if (e4m3fnuz_to_f32_reference(0x7F) == 240.0f) ok |= FNUZ_MAX_240;
  if (e4m3fn_to_f32_bitwise(0x38) == 1.0f && e4m3fnuz_to_f32_reference(0x40) == 1.0f) ok |= BIAS_7_VS_8;
  const float n = e4m3fn_to_f32_bitwise(0x7F);
  if (n != n && f32_to_e4m3fn_sat_bitwise(-0.0f) == 0x80u) ok |= FN_NAN_0x7F;
  return ok;
}

// ---- dot helpers: FP32 accumulation (sequential fmaf; device kernels reduce per-lane partials
// then wave64 tree, so cross-backend reduction order is NOT bit-identical by contract) ----
E4M3_HD float e4m3fn_f32_dot_f32(const uint8_t* q, const float* x, int n) {
  float acc = 0.0f;
  for (int i = 0; i < n; ++i) acc = __builtin_fmaf(e4m3fn_to_f32_bitwise(q[i]), x[i], acc);
  return acc;
}
E4M3_HD float bf16_bits_to_f32(uint16_t h) { return bits_f32((uint32_t)h << 16); }
E4M3_HD float e4m3fn_bf16_dot_f32(const uint8_t* q, const uint16_t* x_bf16, int n) {
  float acc = 0.0f;
  for (int i = 0; i < n; ++i)
    acc = __builtin_fmaf(bf16_bits_to_f32(e4m3fn_to_bf16_bits(q[i])), bf16_bits_to_f32(x_bf16[i]), acc);
  return acc;
}

}  // namespace e4m3fn
