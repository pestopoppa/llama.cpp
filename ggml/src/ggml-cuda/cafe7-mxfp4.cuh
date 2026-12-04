#pragma once

// CAFE-7 (DS41-VERIFY-3-HYBRID-STATIC-PARITY-1, P4): direct-packed MXFP4 exact-parity primitives.
//
// Default OFF. Opt-in with GGML_CUDA_CAFE7_MXFP4_EXACT=1.
//
// Contract (route-pinned exactness):
//   * weights are read straight from packed block_mxfp4 (17 B: E8M0 scale + 16 B nibbles) - no BF16/F16 staging;
//   * activations are quantized to block_q8_0 with the exact quantize_row_q8_0_ref arithmetic;
//   * per row the dot product follows ggml_vec_dot_mxfp4_q8_0_generic order: per block
//       d = fp16(y.d) * e8m0_half(x.e); sumi = sumi1 + sumi2 (int, j ascending); sumf = sumf + d * (float) sumi
//     with every float op individually rounded (no FMA contraction: __fmul_rn/__fadd_rn on device,
//     -ffp-contract=off on host).
//
// This header is host+device: it compiles under hipcc/nvcc (for cafe7-mxfp4.cu) and under a plain host C++
// compiler (for tests/test-cafe7-seqmoe.cpp, which never touches a GPU). The block structs mirror
// block_mxfp4 / block_q8_0 bit-for-bit (static_asserted against the ggml types in cafe7-mxfp4.cu).

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define CAFE7_HD __host__ __device__ __forceinline__
#else
#define CAFE7_HD inline
#endif

#define CAFE7_QK 32

struct cafe7_block_mxfp4 {
    uint8_t e;                 // E8M0
    uint8_t qs[CAFE7_QK/2];    // packed E2M1 nibbles: low nibble -> j, high nibble -> j + 16
};
static_assert(sizeof(cafe7_block_mxfp4) == 17, "cafe7_block_mxfp4 must be 17 B (block_mxfp4)");

struct cafe7_block_q8_0 {
    uint16_t d;                // fp16 bits
    int8_t   qs[CAFE7_QK];
};
static_assert(sizeof(cafe7_block_q8_0) == 34, "cafe7_block_q8_0 must be 34 B (block_q8_0)");

// ---- individually-rounded float ops (no contraction) ----------------------------------------------------------
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
CAFE7_HD float cafe7_mul(float a, float b) { return __fmul_rn(a, b); }
CAFE7_HD float cafe7_add(float a, float b) { return __fadd_rn(a, b); }
CAFE7_HD float cafe7_div(float a, float b) { return __fdiv_rn(a, b); }
#else
// host: the translation unit must be compiled with -ffp-contract=off (asserted by the test build); the
// separate statements below are then individually rounded to binary32.
CAFE7_HD float cafe7_mul(float a, float b) { const float r = a * b; return r; }
CAFE7_HD float cafe7_add(float a, float b) { const float r = a + b; return r; }
CAFE7_HD float cafe7_div(float a, float b) { const float r = a / b; return r; }
#endif

CAFE7_HD float cafe7_bits_to_f32(uint32_t b) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(b);
#else
    float f; memcpy(&f, &b, sizeof(f)); return f;
#endif
}

CAFE7_HD uint32_t cafe7_f32_to_bits(float f) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __float_as_uint(f);
#else
    uint32_t b; memcpy(&b, &f, sizeof(b)); return b;
#endif
}

// E2M1 values doubled (kvalues_mxfp4); paired with the half E8M0 scale below.
CAFE7_HD int cafe7_kvalue_mxfp4(int nib) {
    // 0, .5, 1, 1.5, 2, 3, 4, 6 (x2) and negatives
    const int mag = (nib & 7) < 4 ? (nib & 7) : ((nib & 7) == 4 ? 4 : ((nib & 7) == 5 ? 6 : ((nib & 7) == 6 ? 8 : 12)));
    return (nib & 8) ? -mag : mag;
}

// == ggml_e8m0_to_fp32_half (bit-exact, includes the x < 2 denormal patterns)
CAFE7_HD float cafe7_e8m0_to_fp32_half(uint8_t x) {
    const uint32_t bits = x < 2 ? (0x00200000u << x) : ((uint32_t) (x - 1) << 23);
    return cafe7_bits_to_f32(bits);
}

// IEEE binary16 -> binary32 (exact, software; matches GGML_FP16_TO_FP32 for all 65536 inputs)
CAFE7_HD float cafe7_fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x3FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    return cafe7_bits_to_f32(bits);
}

// IEEE binary32 -> binary16, round-to-nearest-even (matches F16C vcvtps2ph / GGML_FP32_TO_FP16 for finite inputs)
CAFE7_HD uint16_t cafe7_fp32_to_fp16(float f) {
    const uint32_t x    = cafe7_f32_to_bits(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t absx = x & 0x7FFFFFFFu;
    if (absx >= 0x7F800000u) { // inf / nan
        return (uint16_t) (sign | 0x7C00u | (absx > 0x7F800000u ? 0x200u : 0u));
    }
    if (absx >= 0x477FF000u) { // rounds to >= 65520 -> inf
        return (uint16_t) (sign | 0x7C00u);
    }
    if (absx < 0x38800000u) { // result is subnormal or zero
        if (absx < 0x33000000u) { // < 2^-25 -> 0
            return (uint16_t) sign;
        }
        const uint32_t e     = absx >> 23;
        const uint32_t m     = (absx & 0x7FFFFFu) | 0x800000u;
        const uint32_t shift = 126 - e; // 14..24
        uint32_t r = m >> shift;
        const uint32_t rem  = m & ((1u << shift) - 1);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (r & 1u))) { ++r; }
        return (uint16_t) (sign | r);
    }
    uint32_t r = ((absx >> 13) - (112u << 10));
    const uint32_t rem = absx & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) { ++r; }
    return (uint16_t) (sign | r);
}

// == quantize_row_q8_0_ref for one block of 32 floats
CAFE7_HD void cafe7_quantize_q8_0_block(const float * x, cafe7_block_q8_0 * y) {
    float amax = 0.0f;
    for (int j = 0; j < CAFE7_QK; ++j) {
        const float a = fabsf(x[j]);
        amax = amax > a ? amax : a;
    }
    const float d  = cafe7_div(amax, 127.0f);
    const float id = d != 0.0f ? cafe7_div(1.0f, d) : 0.0f;
    y->d = cafe7_fp32_to_fp16(d);
    for (int j = 0; j < CAFE7_QK; ++j) {
        y->qs[j] = (int8_t) roundf(cafe7_mul(x[j], id));
    }
}

// == ggml_vec_dot_mxfp4_q8_0_generic (fixed block order, fixed j order, no contraction)
CAFE7_HD float cafe7_mxfp4_q8_0_row_dot(const cafe7_block_mxfp4 * x, const cafe7_block_q8_0 * y, int nb) {
    float sumf = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        const float d = cafe7_mul(cafe7_fp16_to_fp32(y[ib].d), cafe7_e8m0_to_fp32_half(x[ib].e));
        int sumi1 = 0;
        int sumi2 = 0;
        for (int j = 0; j < CAFE7_QK/2; ++j) {
            const uint8_t q = x[ib].qs[j];
            sumi1 += y[ib].qs[j +          0] * cafe7_kvalue_mxfp4(q & 0xF);
            sumi2 += y[ib].qs[j + CAFE7_QK/2] * cafe7_kvalue_mxfp4(q >> 4);
        }
        sumf = cafe7_add(sumf, cafe7_mul(d, (float) (sumi1 + sumi2)));
    }
    return sumf;
}

// ---- host-side opt-in gate + one-time witness ------------------------------------------------------------------
static inline bool cafe7_mxfp4_exact_enabled() {
    static const bool enabled = [] {
        const char * v = getenv("GGML_CUDA_CAFE7_MXFP4_EXACT");
        return v != nullptr && atoi(v) != 0;
    }();
    return enabled;
}

inline std::atomic<bool> & cafe7_mxfp4_witness_flag() {
    static std::atomic<bool> fired{false};
    return fired;
}

// Prints "[CAFE7-MXFP4] direct-packed exact path active" to stderr exactly once per process.
// Returns true only for the call that emitted the witness.
inline bool cafe7_mxfp4_log_witness_once() {
    bool expected = false;
    if (cafe7_mxfp4_witness_flag().compare_exchange_strong(expected, true)) {
        fprintf(stderr, "[CAFE7-MXFP4] direct-packed exact path active\n");
        fflush(stderr);
        return true;
    }
    return false;
}

// ---- GPU entry points (defined in cafe7-mxfp4.cu; only available in GPU builds) --------------------------------
#if defined(__CUDACC__) || defined(__HIPCC__)
struct ggml_tensor;
struct ggml_backend_cuda_context;

// Graph-side hooks (ggml-cuda.cu). applies() is false unless GGML_CUDA_CAFE7_MXFP4_EXACT=1 and the op is a
// contiguous MXFP4 x F32 -> F32 MUL_MAT (ids == nullptr) or MUL_MAT_ID (ids != nullptr) on a non-split buffer.
// The kernel launch is async on ctx.stream() with no host sync (HIP/CUDA graph capture safe).
bool ggml_cuda_cafe7_mxfp4_exact_applies(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
                                         const ggml_tensor * dst);
void ggml_cuda_cafe7_mxfp4_exact_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                                         const ggml_tensor * ids, ggml_tensor * dst);

// Host-callable verification entry point (synchronous; host pointers in/out; allocates its own device buffers).
//   w:   nrows rows of ncols/32 packed MXFP4 blocks (raw GGUF bytes, row-major), uploaded as-is (no staging)
//   x:   n_vec activation vectors of ncols floats
//   out: [n_vec][nrows] floats, out[v*nrows + r] = dot(w[r], q8_0(x[v]))
// Returns 0 on success, nonzero on bad shape or runtime error.
int ggml_cuda_cafe7_mxfp4_exact_verify(int device, const void * w, const float * x,
                                       int nrows, int ncols, int n_vec, float * out);
#endif
