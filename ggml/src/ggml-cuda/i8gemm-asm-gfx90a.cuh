#pragma once

// Wave 32A (AITER rank 3b): I8PC Q8_0 MUL_MAT on gfx90a (MI210) through the retargeted AITER
// I8gemm_bf16_perTokenI8_BpreShuffle_<tile_m>x<tile_n> asm GEMMs (ggml/src/ggml-hip/i8gemm-asm-gfx90a/).
// Compiled with GGML_USE_HIP && GGML_HIP_I8GEMM_ASM_GFX90A; runs only with GGML_HIP_I8GEMM_ASM=1.
//
// The host-only part (config table, kernarg layout, layout maps, heuristic selector) has no HIP dependency so the CPU
// unit test tests/test-i8gemm-asm-dispatch.cpp can include it with GGML_I8GEMM_ASM_HOST_ONLY defined.

#include <cstddef>
#include <cstdint>

namespace ggml_i8gemm_asm {

// hsa/gfx90a/i8gemm/i8gemm_bf16_perTokenI8.csv, same row order (the heuristic's tie-break depends on it).
struct cfg {
    int          tile_m;
    int          tile_n;
    int          splitk;   // 1: kernel accepts ks > 1 (atomic bf16 accumulation into a zeroed C)
    const char * name;     // <tile_m>x<tile_n>
    const char * sym;
};
constexpr int  N_CFGS  = 9;
constexpr int  BLOCK   = 256;
constexpr int  TILE_K  = 128;
constexpr size_t KARGS = 208;
constexpr cfg  k_cfgs[N_CFGS] = {
    { 112, 256, 0, "112x256", "_ZN5aiter42I8gemm_bf16_perTokenI8_BpreShuffle_112x256E" },
    {  32, 128, 1, "32x128",  "_ZN5aiter41I8gemm_bf16_perTokenI8_BpreShuffle_32x128E"  },
    {  48, 128, 1, "48x128",  "_ZN5aiter41I8gemm_bf16_perTokenI8_BpreShuffle_48x128E"  },
    { 128, 128, 1, "128x128", "_ZN5aiter42I8gemm_bf16_perTokenI8_BpreShuffle_128x128E" },
    { 160, 128, 1, "160x128", "_ZN5aiter42I8gemm_bf16_perTokenI8_BpreShuffle_160x128E" },
    {  64, 128, 1, "64x128",  "_ZN5aiter41I8gemm_bf16_perTokenI8_BpreShuffle_64x128E"  },
    {  80, 128, 1, "80x128",  "_ZN5aiter41I8gemm_bf16_perTokenI8_BpreShuffle_80x128E"  },
    {  96, 128, 1, "96x128",  "_ZN5aiter41I8gemm_bf16_perTokenI8_BpreShuffle_96x128E"  },
    {  16, 128, 1, "16x128",  "_ZN5aiter41I8gemm_bf16_perTokenI8_BpreShuffle_16x128E"  },
};

// asm_gemm_a8w8.cu KernelArgs: 6 x (pointer + p2) then 7 x (uint32 + p3) = 6*16 + 7*16 = 208 bytes.
struct __attribute__((packed)) kargs {
    void *   ptr_c;    uint32_t _p0[2];   // bf16 [M, N]
    void *   ptr_a;    uint32_t _p1[2];   // int8 [M, K]
    void *   ptr_b;    uint32_t _p2[2];   // int8 [N, K] shuffle_weight(layout=(16,16))
    void *   ptr_sa;   uint32_t _p3[2];   // f32 [M]
    void *   ptr_sb;   uint32_t _p4[2];   // f32 [N]
    void *   ptr_bias; uint32_t _p5[2];   // f32 [N], must be valid (zeroed); asm reads it unconditionally
    uint32_t m;   uint32_t _p12[3];
    uint32_t n;   uint32_t _p13[3];
    uint32_t k;   uint32_t _p14[3];
    uint32_t lda; uint32_t _p15[3];       // A->stride(0): elements (== bytes for int8) = K
    uint32_t ldb; uint32_t _p16[3];       // B->stride(0): elements (== bytes for int8) = K
    uint32_t ldc; uint32_t _p17[3];       // out->stride(0) * sizeof(uint16_t): BYTES = 2N
    uint32_t ks;  uint32_t _p18[3];
};
static_assert(sizeof(kargs) == KARGS, "i8gemm kernarg size");

// mmq-q8-mf.cu q8pc_off (Q8MF_RT = 64, S = K / 256).
static inline int64_t q8pc_off(const int64_t r, const int64_t k, const int S) {
    return (((r / 64) * S + k / 256) * 64 + r % 64) * 256 + k % 256;
}

// aiter/ops/shuffle.py shuffle_weight(layout=(16,16)), int8: view [N/16, 16, K/32, 2, 16] -> permute (0,2,3,1,4).
static inline int64_t bshuf_off(const int64_t n, const int64_t k, const int64_t K) {
    return (((n / 16) * (K / 32) + k / 32) * 2 + (k / 16) % 2) * 256 + (n % 16) * 16 + k % 16;
}

struct selection {
    int idx    = -1;
    int splitk = 1;
};

// get_heuristic_kernel (asm_gemm_a8w8.cu) as intended: with no forced splitK every ks in 1..16 is tried on the
// splitK-capable tiles (AITER's `k_split = k_split.value_or(0) ?: 1` makes that list {1} in practice; we keep the
// search), then the TileK(128) correction of gemm_a8w8_asm step 1. force_splitk > 0 pins ks and, like AITER, drops
// the non-splitK 112x256 tile. Returns idx -1 when nothing fits.
static inline selection select(const int M, const int N, const int K, const int num_cu, const int force_splitk) {
    selection best;
    uint32_t  empty_cu = (uint32_t) num_cu;
    uint32_t  round    = 0xffffffffu;
    const float compute2mem_effi = 1.0f;
    for (int i = 0; i < N_CFGS; ++i) {
        const cfg & c = k_cfgs[i];
        if (force_splitk > 0 && c.splitk < 1) {
            continue;
        }
        if (N % c.tile_n != 0) {
            continue;
        }
        const int ks_lo = force_splitk > 0 ? force_splitk : 1;
        const int ks_hi = force_splitk > 0 ? force_splitk : (c.splitk ? 16 : 1);
        for (int ks = ks_lo; ks <= ks_hi; ++ks) {
            const uint32_t tg    = (uint32_t) (((M + c.tile_m - 1) / c.tile_m) * ((N + c.tile_n - 1) / c.tile_n) * ks);
            const uint32_t lround = (tg + num_cu - 1) / num_cu;
            const float    effi  = (float) (c.tile_m * c.tile_n / (c.tile_m + c.tile_n));
            if (lround < round ||
                (lround == round && (empty_cu > lround * num_cu - tg || effi > compute2mem_effi))) {
                round    = lround;
                empty_cu = lround * num_cu - tg;
                best.idx    = i;
                best.splitk = ks;
            }
        }
    }
    if (best.idx < 0) {
        return best;
    }
    if (k_cfgs[best.idx].splitk == 1) {
        const int kps  = (K + best.splitk - 1) / best.splitk;
        const int kpsa = ((kps + TILE_K - 1) / TILE_K) * TILE_K;
        const int act  = (K + kpsa - 1) / kpsa;
        if (force_splitk > 0 && act != best.splitk) {
            best.idx = -1;   // explicit splitK misaligned: AITER rejects
            return best;
        }
        best.splitk = act;
    } else {
        best.splitk = 1;
    }
    return best;
}

} // namespace ggml_i8gemm_asm

#ifndef GGML_I8GEMM_ASM_HOST_ONLY
#include "common.cuh"

#if defined(GGML_USE_HIP) && defined(GGML_HIP_I8GEMM_ASM_GFX90A)
#define GGML_CUDA_I8GEMM_ASM_GFX90A_AVAILABLE
// MUL_MAT(src0 = I8PC-registered Q8_0 [K, N], src1 = f32 [K, M]) -> dst f32 [N, M] through the asm GEMM. Returns
// false having enqueued nothing when disabled (GGML_HIP_I8GEMM_ASM != 1) or any gate fails.
bool ggml_cuda_try_i8gemm_asm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
uint64_t ggml_cuda_i8gemm_asm_gfx90a_n_calls();
// drop cached BpreShuffle entries whose weight data lies in [base, base + size) (write / free of registered bytes)
void ggml_cuda_i8gemm_asm_invalidate(const void * base, size_t size);
#else
static inline void ggml_cuda_i8gemm_asm_invalidate(const void *, size_t) {}
static inline bool ggml_cuda_try_i8gemm_asm(ggml_backend_cuda_context &, ggml_tensor *) {
    return false;
}
#endif
#endif // GGML_I8GEMM_ASM_HOST_ONLY
