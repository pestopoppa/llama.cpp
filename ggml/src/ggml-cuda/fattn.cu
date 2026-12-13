#include "common.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-tile.cuh"
#include "fattn-asm-gfx90a.cuh"
#include "fattn-gv-minmax-plan.h"
#include "fattn-vec-kvrows-plan.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

// CDNA (MFMA) tuning of the D=256 MMA FlashAttention kernel (experimental, v11 FA A/B 2026-10-04).
//
// Upstream picks ncols2 = 8 for any GQA ratio > 4 and, above 32/ncols2 query rows, a 64-column tile
// (<256, 256, 64/ncols2, ncols2>). On CDNA the 64-column D=256 config runs 512 threads per block, i.e. two waves
// per SIMD, which caps every wave at 256 of the unified VGPR+AGPR file. ROCm 6.2 then spills on gfx90a:
// <256,256,8,8> 190 VGPRs (696 B scratch/lane), <256,256,32,2> 314 VGPRs (1040 B). The 32-column configs run
// 256 threads (one wave per SIMD, 512 registers): <256,256,16,2> uses 499 with 0 spills.
//
// With the tuning on (default; GGML_CUDA_FA_CDNA_D256_TUNE=0 restores the upstream selection exactly):
//   - ncols2 is the largest of 8/4/2 that divides the GQA ratio (GQA 6 -> 2: no wasted head slots,
//     where upstream's ncols2 = 8 computes 8 head columns for 6 real heads);
//   - a block never exceeds GGML_CUDA_FA_CDNA_D256_MAX_COLS columns (16 by default, or 32; ncols1 <= cap/ncols2).
// GGML_CUDA_FA_CDNA_D256_MMA_MIN_ROWS=n (n >= 3) additionally sends D=256 to MMA from n query rows on instead of
// upstream's "rows * gqa_ratio_eff > 64" crossover (TILE below it). Unset/0 = upstream crossover. This knob is
// independent of GGML_CUDA_FA_CDNA_D256_TUNE.
static bool ggml_cuda_fattn_cdna_d256_tune() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_FA_CDNA_D256_TUNE");
        return !(e && atoi(e) == 0);
    }();
    return enabled;
}

// GGML_CUDA_FA_CDNA_D256_MAX_COLS = 16 (default) or 32: the column cap applied while the tuning is on.
// With #28576's fp32 VKQ accumulators (ROCm 6.2, gfx90a) only the 16-column configs stay spill-free:
// <256,256,8,2> 512 regs / 0 spills, while <256,256,16,2> spills 209 VGPRs (840 B) and <256,256,8,8> 215 (780 B).
// Without #28576 (fp16 VKQ) <256,256,16,2> fits (499 regs, 0 spills), hence the knob.
static int ggml_cuda_fattn_cdna_d256_max_cols() {
    static const int max_cols = [] {
        const char * e = getenv("GGML_CUDA_FA_CDNA_D256_MAX_COLS");
        return e && atoi(e) >= 32 ? 32 : 16;
    }();
    return max_cols;
}

static int ggml_cuda_fattn_cdna_d256_mma_min_rows() {
    static const int min_rows = [] {
        const char * e = getenv("GGML_CUDA_FA_CDNA_D256_MMA_MIN_ROWS");
        const int v = e ? atoi(e) : 0;
        return v <= 0 ? 0 : (v < 3 ? 3 : v); // never take decode (<= 2 rows) away from the vec kernel
    }();
    return min_rows;
}

// CDNA2 (gfx90a) MFMA FlashAttention for DKQ=512, DV=512 (DS41F GQA=64; replaces 5,600 B/lane spilling tile<512,512>).
static bool ggml_cuda_fattn_cdna_d512_mma() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_FA_CDNA_D512_MMA");
        return !(e && atoi(e) == 0);
    }();
    return enabled;
}

template <int DV, int ncols1, int ncols2>
static void launch_fattn_vec(
    ggml_backend_cuda_context & ctx, ggml_tensor * dst, fattn_kernel_t fattn_kernel, const int nwarps, const size_t nbytes_shared,
    const int nbatch_fa, const bool need_f16_K, const bool need_f16_V, const bool stream_k, const int warp_size = WARP_SIZE
) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];

    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const dim3 block_dim(warp_size, nwarps, 1);
    int max_blocks_per_sm = 1;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_blocks_per_sm, fattn_kernel, block_dim.x * block_dim.y * block_dim.z, nbytes_shared));

    const int ntiles_x     = (Q->ne[1] + ncols1 - 1) / ncols1;
    const int gqa_ratio    = Q->ne[2] / K->ne[2];
    const int ntiles_z_gqa = (gqa_ratio + ncols2 - 1) / ncols2;
    const int ntiles_dst   = ntiles_x * ntiles_z_gqa * K->ne[2] * Q->ne[3];
    const int ntiles_KV    = (K->ne[1] + nbatch_fa - 1) / nbatch_fa;

    int parallel_blocks = std::min(max_blocks_per_sm, ntiles_KV);
    const int blocks_per_wave = nsm * max_blocks_per_sm;
    int nwaves_best = 0;
    int efficiency_percent_best = 0;
    for (int parallel_blocks_test = parallel_blocks; parallel_blocks_test <= ntiles_KV; ++parallel_blocks_test) {
        const int nblocks_total = ntiles_dst * parallel_blocks_test;
        const int nwaves = (nblocks_total + blocks_per_wave - 1) / blocks_per_wave;
        const int efficiency_percent = 100 * nblocks_total / (nwaves * blocks_per_wave);

        if (efficiency_percent_best >= 95 && nwaves > nwaves_best) {
            break;
        }
        if (efficiency_percent > efficiency_percent_best) {
            nwaves_best = nwaves;
            efficiency_percent_best = efficiency_percent;
            parallel_blocks = parallel_blocks_test;
        }
    }

    const int nbatch_fa_launch = !stream_k && parallel_blocks == 2 ? K->ne[1] : nbatch_fa;
    launch_fattn<DV, ncols1, ncols2>(
        ctx, dst, fattn_kernel, nwarps, nbytes_shared, nbatch_fa_launch,
        need_f16_K, need_f16_V, stream_k, warp_size);
}

#define launch_fattn launch_fattn_vec
#include "fattn-vec.cuh"
#undef launch_fattn
#include "fattn-wmma-f16.cuh"
#include "fattn.cuh"
#include "fattn-gqa-verify.cuh"
#include "fattn-mla-d512.cuh"

template <int DKQ, int DV, int ncols2>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * Q = dst->src[0];

    if constexpr (ncols2 <= 8) {
        if (turing_mma_available(cc) && Q->ne[1] <= 8/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 8/ncols2, ncols2>(ctx, dst);
            return;
        }
    }

    // CDNA D=256 with a 16-column cap: every block uses the 16-column config (GQA 6 -> <256,256,8,2>).
    // INF48-FA-HS256-MMA-PRECISION: not for ncols2 == 1 (no GQA packing: no mask, ALiBi, GQA 1). There the tuned
    // <256,256,16,1> exceeded the 5e-4 NMSE gate on diffuse no-mask rows (fa-bugfix-gpu-20261117-r2: 5 hs256 cases fail
    // with the tune, pass 5/5 with GGML_CUDA_FA_CDNA_D256_TUNE=0), so those shapes keep the upstream selection. Serving
    // shapes (masked, GQA >= 2) keep the tune.
    if constexpr (DKQ == 256 && DV == 256 && ncols2 > 1 && ncols2 <= 16) {
        if (amd_mfma_available(cc) && ggml_cuda_fattn_cdna_d256_tune() && ggml_cuda_fattn_cdna_d256_max_cols() <= 16) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 16/ncols2, ncols2>(ctx, dst);
            return;
        }
    }

    if constexpr (ncols2 <= 16) {
        if (Q->ne[1] <= 16/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 16/ncols2, ncols2>(ctx, dst);
            return;
        }
    }

    if (Q->ne[1] <= 32/ncols2 || (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING) ||
            (GGML_CUDA_CC_IS_AMD(cc) && DKQ > 256) ||
            (DKQ == 256 && ncols2 > 1 && amd_mfma_available(cc) && ggml_cuda_fattn_cdna_d256_tune())) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 32/ncols2, ncols2>(ctx, dst);
        return;
    }

    ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 64/ncols2, ncols2>(ctx, dst);
}

template <int DKQ, int DV>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // Edge cases like no mask, ALiBi, unpadded K/V, or misaligned addresses for large data transfers
    //     are put into the template specialization without GQA optimizations.
    // a mask with a head dimension is not shared by the Q heads of a K/V head
    bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f && K->ne[1] % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                use_gqa_opt = false;
                break;
            }
        }
    }

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    // On Volta the GQA optimizations aren't as impactful vs. minimizing wasted compute.
    // Also when attention sinks are present (DKQ <= 256), pick ncols2 dividing gqa_ratio so
    // sinks_f[jc % ncols2] never reads out of bounds on padded GQA columns (#32813, zero VGPR/SGPR cost).
    const bool sinks_exact_gqa = (DKQ <= 256) && (dst->src[4] != nullptr);
    if (cc == GGML_CUDA_CC_VOLTA || sinks_exact_gqa) {
        if (use_gqa_opt && gqa_ratio % 8 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8>(ctx, dst);
            return;
        }

        if (use_gqa_opt && gqa_ratio % 4 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4>(ctx, dst);
            return;
        }

        if constexpr (DKQ <= 256) {
            if (use_gqa_opt && gqa_ratio % 2 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2>(ctx, dst);
                return;
            }

            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1>(ctx, dst);
            return;
        } else {
            GGML_ABORT("fatal error");
        }
    }

    // CDNA D=256: pick ncols2 by divisibility (see ggml_cuda_fattn_cdna_d256_tune). Ratios with no power-of-2
    // divisor fall through to the upstream selection.
    if constexpr (DKQ == 256 && DV == 256) {
        if (use_gqa_opt && amd_mfma_available(cc) && ggml_cuda_fattn_cdna_d256_tune()) {
            if (gqa_ratio % 8 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8>(ctx, dst);
                return;
            }
            if (gqa_ratio % 4 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4>(ctx, dst);
                return;
            }
            if (gqa_ratio % 2 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2>(ctx, dst);
                return;
            }
        }
    }

    if (use_gqa_opt && gqa_ratio > 4) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8>(ctx, dst);
        return;
    }

    if (use_gqa_opt && gqa_ratio > 2) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4>(ctx, dst);
        return;
    }

    if (use_gqa_opt && gqa_ratio > 1) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2>(ctx, dst);
        return;
    }

    if constexpr (DKQ <= 256) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1>(ctx, dst);
    } else {
        GGML_ABORT("fatal error");
    }
}

static void ggml_cuda_flash_attn_ext_mma_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    switch (Q->ne[0]) {
        case 64:
            GGML_ASSERT(V->ne[0] == 64);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 64,  64>(ctx, dst);
            break;
        case 80:
            GGML_ASSERT(V->ne[0] == 80);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 80,  80>(ctx, dst);
            break;
        case 96:
            GGML_ASSERT(V->ne[0] == 96);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 96,  96>(ctx, dst);
            break;
        case 112:
            GGML_ASSERT(V->ne[0] == 112);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<112, 112>(ctx, dst);
            break;
        case 128:
            GGML_ASSERT(V->ne[0] == 128);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<128, 128>(ctx, dst);
            break;
        case 192: {
            // MiMo-V2.5 / V2.5-Pro / V2-Flash: gqa_ratio is 8 (SWA) or 16 (full attn)
            GGML_ASSERT(V->ne[0] == 128);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));
            const bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);
            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128, 16>(ctx, dst);
            } else {
                GGML_ASSERT(gqa_ratio % 8 == 0);
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128,  8>(ctx, dst);
            }
        } break;
        case 256:
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<256, 256>(ctx, dst);
            break;
        case 320:
            // For Mistral Small 4, go straight to the ncols1 switch (ncols2=32-only build).
            GGML_ASSERT(V->ne[0] == 256);
            {
                float max_bias = 0.0f;
                memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

                const bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f;
                GGML_ASSERT(use_gqa_opt);
                GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
                const int gqa_ratio = Q->ne[2] / K->ne[2];
                GGML_ASSERT(gqa_ratio % 32 == 0);

                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<320, 256, 32>(ctx, dst);
            }
            break;
        case 512:
            GGML_ASSERT(V->ne[0] == 512);
            if (amd_mfma_available(cc) && Q->ne[2] % K->ne[2] == 0) {
                const int gqa_ratio = Q->ne[2] / K->ne[2];
                if (gqa_ratio % 32 == 0 && Q->ne[1] == 1) {
                    ggml_cuda_flash_attn_ext_mma_f16_case<512, 512, 1, 32>(ctx, dst);
                    break;
                }
                if (gqa_ratio % 16 == 0 && Q->ne[1] == 2) {
                    ggml_cuda_flash_attn_ext_mma_f16_case<512, 512, 2, 16>(ctx, dst);
                    break;
                }
                if (gqa_ratio % 16 == 0 && Q->ne[1] == 1) {
                    ggml_cuda_flash_attn_ext_mma_f16_case<512, 512, 1, 16>(ctx, dst);
                    break;
                }
            }
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<512, 512>(ctx, dst);
            break;
        case 576: {
            // For Deepseek, go straight to the ncols1 switch to avoid compiling unnecessary kernels.
            GGML_ASSERT(V->ne[0] == 512);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

            const bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);

            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (gqa_ratio == 20) { // GLM 4.7 Flash
                if (cc >= GGML_CUDA_CC_DGX_SPARK) {
                    if (Q->ne[1] <= 8) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_BLACKWELL) {
                    if (Q->ne[1] <= 4 && K->ne[1] >= 65536) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 4) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    if (Q->ne[1] <= 4) {
                        if (K->ne[1] <= 16384) {
                            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                            break;
                        }
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 32>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                // Volta:
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
            } else if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512,  4>(ctx, dst);
            }
        } break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

#define FATTN_VEC_CASE(D, type_K, type_V)                                                                        \
    {                                                                                                            \
        const bool type_K_okay = K->type == (type_K) || (K->type == GGML_TYPE_F32 && (type_K) == GGML_TYPE_F16); \
        const bool type_V_okay = V->type == (type_V) || (V->type == GGML_TYPE_F32 && (type_V) == GGML_TYPE_F16); \
        if (Q->ne[0] == (D) && type_K_okay && type_V_okay) {                                                     \
            ggml_cuda_flash_attn_ext_vec_case<D, type_K, type_V>(ctx, dst);                                      \
            return;                                                                                              \
        }                                                                                                        \
    }                                                                                                            \

#define FATTN_VEC_CASES_ALL_D(type_K, type_V) \
    FATTN_VEC_CASE( 64, type_K, type_V)       \
    FATTN_VEC_CASE(128, type_K, type_V)       \
    FATTN_VEC_CASE(256, type_K, type_V)       \

static void ggml_cuda_flash_attn_ext_vec(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_tensor * Q = dst->src[0];
    ggml_tensor * K = dst->src[1];
    ggml_tensor * V = dst->src[2];

#ifdef GGML_CUDA_FA_ALL_QUANTS
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_BF16, GGML_TYPE_F16)

    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_BF16, GGML_TYPE_Q4_0)

    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_Q4_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_Q4_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_Q4_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_Q4_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_Q4_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_Q4_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_BF16, GGML_TYPE_Q4_1)

    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_Q5_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_Q5_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_Q5_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_Q5_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_Q5_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_Q5_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_BF16, GGML_TYPE_Q5_0)

    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_Q5_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_Q5_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_Q5_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_Q5_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_Q5_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_Q5_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_BF16, GGML_TYPE_Q5_1)

    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_Q8_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_Q8_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_Q8_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_Q8_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_Q8_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_BF16, GGML_TYPE_Q8_0)

    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_BF16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_BF16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_BF16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_BF16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_BF16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_BF16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_BF16, GGML_TYPE_BF16)
#else
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_BF16, GGML_TYPE_BF16)
    FATTN_VEC_CASE(256, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0) // Wave 35B: asym q8_0 K / q4_0 V, D=256 only
#endif // GGML_CUDA_FA_ALL_QUANTS

    GGML_ABORT("fatal error");
}

static const char ggml_hip_fa_vec_kvrows_marker[] __attribute__((used)) =
    "GGML_HIP_FA_VEC_KVROWS_V1";

static bool ggml_cuda_fattn_vec_kvrows_enabled() {
    static const bool enabled = ggml_hip_fa_vec_kvrows_env_enabled();
    return enabled;
}

#define FATTN_VEC_KVROWS_CASE(D, type_KV)                                                              \
    if (Q->ne[0] == (D) && K->type == (type_KV) && V->type == (type_KV)) {                             \
        ggml_cuda_flash_attn_ext_vec_kvrows_case<D, type_KV, type_KV>(ctx, dst, kv_rows, kv_rows_s1);  \
        return;                                                                                        \
    }

#define FATTN_VEC_KVROWS_CASES_ALL_D(type_KV) \
    FATTN_VEC_KVROWS_CASE( 64, type_KV)       \
    FATTN_VEC_KVROWS_CASE(128, type_KV)       \
    FATTN_VEC_KVROWS_CASE(256, type_KV)

static void ggml_cuda_flash_attn_ext_vec_kvrows(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const int32_t * kv_rows, const int64_t kv_rows_s1) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    FATTN_VEC_KVROWS_CASES_ALL_D(GGML_TYPE_Q8_0)
    FATTN_VEC_KVROWS_CASES_ALL_D(GGML_TYPE_Q4_0)
#ifdef GGML_CUDA_FA_ALL_QUANTS
    FATTN_VEC_KVROWS_CASES_ALL_D(GGML_TYPE_Q4_1)
    FATTN_VEC_KVROWS_CASES_ALL_D(GGML_TYPE_Q5_0)
    FATTN_VEC_KVROWS_CASES_ALL_D(GGML_TYPE_Q5_1)
#endif
#ifndef GGML_USE_HIP
    FATTN_VEC_KVROWS_CASES_ALL_D(GGML_TYPE_BF16)
#endif

    GGML_ABORT("ggml_cuda_flash_attn_ext_vec_kvrows: unsupported D=%lld K=%s V=%s",
        (long long) Q->ne[0], ggml_type_name(K->type), ggml_type_name(V->type));
}

// Best FlashAttention kernel for a specific GPU:
enum best_fattn_kernel {
    BEST_FATTN_KERNEL_NONE     =   0,
    BEST_FATTN_KERNEL_TILE     = 200,
    BEST_FATTN_KERNEL_VEC      = 100,
    BEST_FATTN_KERNEL_WMMA_F16 = 300,
    BEST_FATTN_KERNEL_MMA_F16  = 400,
    BEST_FATTN_KERNEL_GQA_VERIFY = 500, // AK-ASM-H10 (fattn-gqa-verify.cu), CDNA only
    BEST_FATTN_KERNEL_MLA_D512 = 600, // fattn-mla-d512.cuh, CDNA2 only
};

static bool ggml_cuda_fattn_kv_type_supported(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
            return true;
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
#ifndef GGML_CUDA_FA_ALL_QUANTS
            return false;
#endif // GGML_CUDA_FA_ALL_QUANTS
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_BF16:
            return true;
        default:
            return false;
    }
}

// allow_wmma = false: skip the rocWMMA/WMMA kernel and fall through to the MFMA/tile/vec selection (the selection of a
// build without GGML_HIP_ROCWMMA_FATTN). Used by the UP-FAROWS-HIP gathered call, see ggml_cuda_fattn_rows_kernel.
static best_fattn_kernel ggml_cuda_get_best_fattn_kernel_ex(const int device, const ggml_tensor * dst, const bool allow_wmma) {
#ifndef FLASH_ATTN_AVAILABLE
    GGML_UNUSED(device); GGML_UNUSED(dst); GGML_UNUSED(allow_wmma);
    return BEST_FATTN_KERNEL_NONE;
#endif// FLASH_ATTN_AVAILABLE

    const ggml_tensor * KQV   = dst;
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];

    const int gqa_ratio = Q->ne[2] / K->ne[2];
    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // The effective batch size for the kernel can be increased by gqa_ratio.
    // The kernel versions without this optimization are also used for ALiBi, if there is no mask, if the mask has a head dimension,
    //     or if the KV cache is not padded,
    bool gqa_opt_applies = gqa_ratio >= 2 && mask && mask->ne[2] == 1 && max_bias == 0.0f && K->ne[1] % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                gqa_opt_applies = false;
                break;
            }
        }
    }

    const int cc = ggml_cuda_info().devices[device].cc;
    const int ncols2_max = Q->ne[0] == 320 ? 32 : ((Q->ne[0] == 576 || Q->ne[0] == 192) ? 16 : 8);
    int gqa_ratio_eff = 1;
    while ((!mask || mask->ne[2] == 1) && gqa_ratio % (2*gqa_ratio_eff) == 0 && gqa_ratio_eff < ncols2_max) {
        gqa_ratio_eff *= 2;
    }

    float logit_softcap = 0.0f;
    memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
    bool force_tile = false; // C6-HIP-FA-F16-HS

    // D=512 q8_0 MLA/MQA decode (1..4 query rows), any n_kv, with or without mask. GGML_HIP_FA_MLA_D512=0 restores the selection below.
    if (ggml_cuda_fattn_mla_d512_applies(device, dst)) {
        return BEST_FATTN_KERNEL_MLA_D512;
    }

    switch (K->ne[0]) {
        case  40:
        case  64:
        case  72:
        case  80:
        case  96:
        case 128:
        case 112:
        case 256:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        // C6-HIP-FA-F16-HS: the MMA kernels for 192/320/512/576 need a fixed GQA grouping. Shapes where it
        // cannot apply (gqa=1, no mask, ALiBi, unpadded KV, non-dividing ratio, 192/192) run on the
        // generic tile kernel (ncols2 = 1/2/4/8 path) for an f16 KV cache instead of returning NONE.
        case 192:
            if (V->ne[0] == 192) {
                force_tile = true; // tile-only instance; no softcap variant compiled for DV=192
                if (logit_softcap != 0.0f) {
                    return BEST_FATTN_KERNEL_NONE;
                }
                break;
            }
            if (V->ne[0] != 128) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies || gqa_ratio % 8 != 0 ||
                (GGML_CUDA_CC_IS_AMD(cc) && Q->ne[1] * int64_t(gqa_ratio_eff) > 256)) {
                force_tile = true;
            }
            break;
        case 320:
            if (V->ne[0] != 256) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies || gqa_ratio % 32 != 0) {
                force_tile = true;
            }
            break;
        case 512:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                force_tile = true;
            }
            break;
        case 576:
            if (V->ne[0] != 512) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                force_tile = true;
            }
            break;
        default:
            return BEST_FATTN_KERNEL_NONE;
    }

#ifndef GGML_CUDA_FA_ALL_QUANTS
    // Wave 35B: narrow exception for q8_0 K / q4_0 V at D=256 (vec instance compiled unconditionally)
    if (K->type != V->type && !ggml_cuda_fattn_mma_q_applies(device, dst) &&
        !(K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q4_0 && Q->ne[0] == 256)) {
        return BEST_FATTN_KERNEL_NONE;
    }
#endif // GGML_CUDA_FA_ALL_QUANTS

    if (!ggml_cuda_fattn_kv_type_supported(K->type) || !ggml_cuda_fattn_kv_type_supported(V->type)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    if (mask && mask->ne[2] != 1) {
        // QSA sparse FA (src[5]/src[6]) has no per-head mask path.
        // Note: the C13 row-list gather path (ggml_cuda_fattn_rows_gather_why_not) already
        // rejects mask->ne[2] != 1 and falls back cleanly to dense FA.
        if (dst->src[5] != nullptr || dst->src[6] != nullptr) {
            return BEST_FATTN_KERNEL_NONE;
        }
        // the logit softcap kernels are compiled for these head sizes only
        if (logit_softcap != 0.0f && Q->ne[0] != 128 && Q->ne[0] != 256) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }

    // AK-ASM-H10: GQA-packed multi-token verify attention (hd256, f16/q8_0 KV, n_q 2..16) on CDNA.
    // GGML_CUDA_FA_GQA_VERIFY=0 restores the C6 selection below.
    if (ggml_cuda_fattn_gqa_verify_applicable(device, dst)) {
        return BEST_FATTN_KERNEL_GQA_VERIFY;
    }

    if (force_tile) {
        // C6-HIP-FA-F16-HS: scope is the f16 KV cache only.
        if (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) {
            return BEST_FATTN_KERNEL_NONE;
        }
        return BEST_FATTN_KERNEL_TILE;
    }

    // For small batch sizes the vector kernel may be preferable over the kernels optimized for large batch sizes:
    // 192 satisfies % 64 == 0 but has no vec instance (DKQ != DV); force it onto the MMA path.
    const bool can_use_vector_kernel =
        Q->ne[0] <= 256 && Q->ne[0] % 64 == 0 && Q->ne[0] != 192 && K->ne[1] % FATTN_KQ_STRIDE == 0 &&
        !(GGML_CUDA_CC_IS_AMD(cc) && (K->type == GGML_TYPE_BF16 || V->type == GGML_TYPE_BF16))
#ifndef GGML_CUDA_FA_ALL_QUANTS
        && (K->type == V->type || (K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q4_0 && Q->ne[0] == 256))
#endif
        ;

    // A batch whose query rows are all different sequences of a unified KV cache (batched decode with --kv-unified):
    // the vector kernel with one query row per block iterates only over the KV blocks of each row's own sequence.
    // The kernels for large batches would iterate over the union of the cells of all sequences in each query tile.
    if (can_use_vector_kernel && ggml_cuda_fattn_rows_are_seqs(dst)) {
        return BEST_FATTN_KERNEL_VEC;
    }

    // If Turing tensor cores are available, use them:
    if (turing_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if (can_use_vector_kernel) {
            if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE && Q->ne[1] == 1 && Q->ne[3] == 1 && !(gqa_ratio > 4 && K->ne[1] >= 8192)) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            } else {
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 2) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                } else {
                    if (Q->ne[1] == 1) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                }
            }
            if (!gqa_opt_applies && Q->ne[1] == 1) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    if (volta_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if (can_use_vector_kernel && Q->ne[1] * gqa_ratio_eff <= 2) {
            return BEST_FATTN_KERNEL_VEC;
        }
        if (Q->ne[1] * gqa_ratio_eff <= 16) {
            return BEST_FATTN_KERNEL_TILE; // On Volta tensor cores are only faster for sufficiently large matrices.
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // Opt-in D=256 prefill MFMA selection ahead of rocWMMA.
    static const bool prefer_d256_prefill_mfma = [] {
        const char * e = getenv("GGML_HIP_FA_D256_PREFILL_MFMA");
        return e && atoi(e) != 0;
    }();
    if (prefer_d256_prefill_mfma && amd_mfma_available(cc) && Q->ne[0] == 256 && V->ne[0] == 256 &&
            K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16 && gqa_opt_applies &&
            Q->ne[1] >= 16 && Q->ne[1] * gqa_ratio_eff > 64) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // Use the WMMA kernel if possible (deprecated WMMA kernel has no per-head 4D mask path):
    if (allow_wmma && (!mask || mask->ne[2] == 1) && ggml_cuda_should_use_wmma_fattn(cc) && K->ne[1] % FATTN_KQ_STRIDE == 0 && Q->ne[0] != 40 && Q->ne[0] != 72 && Q->ne[0] != 192 && Q->ne[0] != 320 && Q->ne[0] != 512 && Q->ne[0] != 576) {
        if (can_use_vector_kernel && Q->ne[1] <= 2) {
            return BEST_FATTN_KERNEL_VEC;
        }
        return BEST_FATTN_KERNEL_WMMA_F16;
    }

    if (amd_mfma_available(cc) && Q->ne[0] == 320 && gqa_opt_applies) {
        if (Q->ne[1] <= 3) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        return BEST_FATTN_KERNEL_TILE;
    }

    if (amd_mfma_available(cc) &&
            ((Q->ne[0] == 512 && V->ne[0] == 512) ||
             (Q->ne[0] == 576 && V->ne[0] == 512 && gqa_ratio % 4 == 0 && ggml_cuda_fattn_mma_q_applies(device, dst))) &&
            gqa_opt_applies && ggml_cuda_fattn_cdna_d512_mma()) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // AMD MFMA needs a certain minimum batch size to outscale the tile kernel for large head sizes.
    // CDNA D=256 crossover override (GGML_CUDA_FA_CDNA_D256_MMA_MIN_ROWS): MMA from min_rows on; below it skip the
    // upstream MFMA crossover and fall through to the tile/vec selection at the end of this function.
    const bool cdna_d256_override = amd_mfma_available(cc) && Q->ne[0] == 256 && gqa_opt_applies &&
        K->ne[1] % FATTN_KQ_STRIDE == 0 && ggml_cuda_fattn_cdna_d256_mma_min_rows() > 0;
    if (cdna_d256_override && Q->ne[1] >= ggml_cuda_fattn_cdna_d256_mma_min_rows()) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    if ((amd_mfma_available(cc) && Q->ne[0] <= 256) && Q->ne[0] != 40 && Q->ne[0] != 72 && !cdna_d256_override) {
        if ((Q->ne[0] <= 64 && Q->ne[1] * gqa_ratio_eff > 8)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 128 && Q->ne[1] * gqa_ratio_eff > 16)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 256 && Q->ne[1] * gqa_ratio_eff > 64)) {
            if (Q->ne[0] == 256 && K->ne[1] % FATTN_KQ_STRIDE != 0) {
                return BEST_FATTN_KERNEL_TILE;
            }
            return BEST_FATTN_KERNEL_MMA_F16;
        }
    }

    // AMD WMMA is always faster than the tile kernel if the full tile width of 16 can be utilized.
    if ((amd_wmma_available(cc) && gqa_opt_applies && Q->ne[0] <= 128) && Q->ne[0] != 40 && Q->ne[0] != 72 && Q->ne[1] * gqa_ratio_eff > 8) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // If there are no tensor cores available, use the generic tile kernel:
    if (can_use_vector_kernel) {
        if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
            if (Q->ne[1] == 1) {
                if (!gqa_opt_applies) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            }
        } else {
            if (Q->ne[1] <= 2) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
    }
    return BEST_FATTN_KERNEL_TILE;
}

static best_fattn_kernel ggml_cuda_get_best_fattn_kernel(const int device, const ggml_tensor * dst) {
    return ggml_cuda_get_best_fattn_kernel_ex(device, dst, true);
}

// ---------------------------------------------------------------------------------------------------------------------
// Host-side mirror of the compile-time NO_DEVICE_CODE stubs of the FA kernels. A stub traps the device
// (no_device_code -> __trap -> HSA exception 0x1016 on ROCm) and can never produce a result, so a selection that lands
// on one is a defect. The conditions below are copied from the kernel bodies and must be kept in sync with them:
//   fattn-tile.cuh   flash_attn_tile:   GGML_USE_WMMA_FATTN && ncols2 != 1 && DV not in {40,72,512} && !(192/128 or 192/192) && !(320/256),
//                                       or softcap && DV not in {128,256,512}
//   fattn-wmma-f16.cu flash_attn_ext_f16: whole body needs GGML_HIP_ROCWMMA_FATTN && GGML_USE_WMMA_FATTN (HIP);
//                                       softcap && D not in {128,256}
//   fattn-vec.cuh    flash_attn_ext_vec: softcap && D not in {128,256}
//   fattn-mma-f16.cuh flash_attn_ext_f16: needs VOLTA/TURING MMA or AMD WMMA/MFMA; softcap && DKQ not in {128,256,512}
// GGML_USE_WMMA_FATTN is a DEVICE-pass macro (fattn-wmma-f16.cuh, from the CDNA/RDNA3/RDNA4 arch macros and the
// rocWMMA version); on gfx90a with GGML_HIP_ROCWMMA_FATTN and rocWMMA 1.x it IS defined, which compiles every tile
// variant with ncols2 > 1 (the GQA-packed ones) as a stub. Host side it equals ggml_cuda_should_use_wmma_fattn(cc).
static bool ggml_cuda_fattn_wmma_macro_on_device(const int cc) {
#if defined(GGML_USE_MUSA)
    GGML_UNUSED(cc);
    return true;
#elif defined(GGML_USE_HIP)
    return GGML_CUDA_CC_IS_AMD(cc) && ggml_cuda_should_use_wmma_fattn(cc);
#else
    GGML_UNUSED(cc);
    return false;
#endif
}

// ncols2 that launch_fattn_tile_switch_ncols2 (fattn-tile.cuh) picks for dst; 0 = that function aborts.
static int ggml_cuda_fattn_tile_ncols2(const int cc, const ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    const int64_t DKQ = Q->ne[0];
    const int64_t DV  = V->ne[0];
    const int gqa_ratio = Q->ne[2] / K->ne[2];
    const int gqa_limit = GGML_CUDA_CC_IS_NVIDIA(cc) && gqa_ratio <= 4 && DV <= 256 ? 16 : INT_MAX;
    const bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f && Q->ne[1] <= gqa_limit && K->ne[1] % FATTN_KQ_STRIDE == 0;
    // Mirrors launch_fattn_tile_switch_ncols2 (fattn-tile.cuh). C6-HIP-FA-F16-HS: 320 and 192 fall through to the
    // generic path, which now covers every head size with an ncols2 = 1 fallback.
    if (DKQ == 320) {
#ifdef GGML_USE_HIP
        if (use_gqa_opt && gqa_ratio % 32 == 0) { return 32; }
#else
        if (use_gqa_opt && gqa_ratio % 16 == 0) { return 16; }
#endif
    }
    if (DKQ == 576) {
        if (use_gqa_opt && gqa_ratio % 16 == 0) { return 16; }
        if (use_gqa_opt && gqa_ratio %  4 == 0) { return  4; }
    }
    if (DKQ == 192) {
        if (use_gqa_opt && gqa_ratio % 16 == 0) { return 16; }
        if (use_gqa_opt && gqa_ratio %  8 == 0) { return  8; }
    }
    GGML_UNUSED(DV);
    if (use_gqa_opt && gqa_ratio % 8 == 0) { return 8; }
    if (use_gqa_opt && gqa_ratio % 4 == 0) { return 4; }
    if (use_gqa_opt && gqa_ratio % 2 == 0) { return 2; }
    return 1;
}

// nullptr if `kernel` has real device code for dst on `device`, else why it is a stub.
static const char * ggml_cuda_fattn_kernel_stub_why(const int device, const best_fattn_kernel kernel, const ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[device].cc;
    const int64_t DKQ = dst->src[0]->ne[0];
    const int64_t DV  = dst->src[2]->ne[0];
    float logit_softcap = 0.0f;
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    const bool softcap = logit_softcap != 0.0f;
    switch (kernel) {
        case BEST_FATTN_KERNEL_NONE:
            return "no kernel";
        case BEST_FATTN_KERNEL_TILE: {
            const int ncols2 = ggml_cuda_fattn_tile_ncols2(cc, dst);
            if (ncols2 == 0) {
                return "tile: no ncols2 variant";
            }
            if (ggml_cuda_fattn_wmma_macro_on_device(cc) && ncols2 != 1 && DV != 40 && DV != 72 && DV != 512 &&
                    !(DKQ == 192 && (DV == 128 || DV == 192)) && !(DKQ == 320 && DV == 256)) {
                return "tile: ncols2>1 compiled out (GGML_USE_WMMA_FATTN)";
            }
            if (softcap && !(DV == 128 || DV == 256 || DV == 512)) {
                return "tile: softcap D";
            }
            return nullptr;
        }
        case BEST_FATTN_KERNEL_WMMA_F16:
#if defined(GGML_USE_HIP)
            if (!ggml_cuda_fattn_wmma_macro_on_device(cc)) {
                return "wmma: not compiled for this arch";
            }
#endif
            if (softcap && !(DKQ == 128 || DKQ == 256)) {
                return "wmma: softcap D";
            }
            return nullptr;
        case BEST_FATTN_KERNEL_VEC:
            if (softcap && !(DKQ == 128 || DKQ == 256)) {
                return "vec: softcap D";
            }
            return nullptr;
        case BEST_FATTN_KERNEL_MMA_F16:
#if defined(GGML_USE_HIP)
            if (!amd_mfma_available(cc) && !amd_wmma_available(cc)) {
                return "mma: no AMD MFMA/WMMA";
            }
            if (amd_wmma_available(cc) && DKQ > 128) {
                return "mma: DKQ > 128 compiled out on AMD WMMA";
            }
            if (amd_mfma_available(cc) && DKQ > 256 &&
                    !(DKQ == 320 && DV == 256) && !(DKQ == 512 && DV == 512) &&
                    !(DKQ == 576 && DV == 512 && ggml_cuda_fattn_mma_q_applies(device, dst))) {
                return "mma: DKQ > 256 compiled out on AMD MFMA";
            }
#endif
            if (softcap && !(DKQ == 128 || DKQ == 256 || DKQ == 512)) {
                return "mma: softcap D";
            }
            return nullptr;
        case BEST_FATTN_KERNEL_GQA_VERIFY:
            return nullptr; // ggml_cuda_fattn_gqa_verify_applicable already gates arch and shape
        case BEST_FATTN_KERNEL_MLA_D512:
            return nullptr; // ggml_cuda_fattn_mla_d512_applies already gates arch and shape
    }
    return "unknown kernel";
}

// Dense-path detector for the same defect: warn once per (kernel, reason) family if the dense selection lands on a
// stub. The dense launch is left unchanged (it traps exactly as before); this only names the cause in the log.
static void ggml_cuda_fattn_warn_dense_stub(const int device, const best_fattn_kernel kernel, const ggml_tensor * dst) {
    const char * why = ggml_cuda_fattn_kernel_stub_why(device, kernel, dst);
    if (why == nullptr) {
        return;
    }
    static std::atomic<int> n_warned{0};
    if (n_warned.fetch_add(1) < 4) {
        GGML_LOG_WARN("%s: dense FA selection kernel=%d is a NO_DEVICE_CODE stub for this shape (%s): D=%lld/%lld Q=[%lld,%lld,%lld,%lld] K=[%lld,%lld] %s\n",
            __func__, (int) kernel, why, (long long) dst->src[0]->ne[0], (long long) dst->src[2]->ne[0],
            (long long) dst->src[0]->ne[0], (long long) dst->src[0]->ne[1], (long long) dst->src[0]->ne[2], (long long) dst->src[0]->ne[3],
            (long long) dst->src[1]->ne[1], (long long) dst->src[1]->ne[2], ggml_type_name(dst->src[1]->type));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// UP-FAROWS-HIP: per-sequence K/V row gather (port of upstream 1b6935b22 / #29510 "flash_attn_ext_rows", gather form).
//
// With a unified KV cache (--kv-unified) all sequences share one stream, so every query row's K/V view spans the cells
// of all sequences and the mask hides the foreign ones. When the op carries a row-list key (op_params 8..10, I32
// [n_rows, n_slices], see ggml_flash_attn_ext_set_rows_key) and GGML_CUDA_FA_ROWS_GATHER=1, the backend copies the
// listed K/V rows (raw bytes, any K/V type) and the matching mask columns of each slice into a compact
// [D, n_rows, H_kv, n_slices] K/V and an [n_rows, n_tok/n_slices, 1, n_slices] mask, then runs the UNCHANGED kernel
// selection on that multi-stream shape (the non-unified layout). Padding entries (< 0) become zero K/V rows with a
// -inf mask, so they contribute exactly nothing. Default OFF: without the env knob the op runs exactly as before and
// the key is ignored, like the CPU backend does.
//
// C13 SIDE CHANNEL (replaces the src[7] graph edge of the up-farows-hip branch, which corrupted served generation
// even when the backend ignored it, r9/r10): the list itself is NOT in the graph. llama.cpp uploads it on every
// set_input through the registry below (proc "ggml_backend_fa_rows_set"); the FA node only carries the key and the
// shape in op_params, so its src[] is identical to the upstream dense op.
//
// The gather buffers live after the f16 conversion area of dst (ggml_cuda_flash_attn_ext_get_alloc_size, sized from
// the op_params shape), so the path allocates nothing at run time. The list buffers are owned by the registry.

static bool ggml_cuda_fattn_rows_gather_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_FA_ROWS_GATHER");
        return env == nullptr || atoi(env) != 0; // C15: default ON (=0 disables)
    }();
    return enabled;
}

// r8 diagnostics.
// GGML_CUDA_FA_ROWS_LISTS_ONLY=1: llama.cpp still builds and uploads the row lists (side channel), but the backend never
//   gathers and never reserves gather scratch: splits llama-side effects of the knob from ggml-side ones.
// GGML_CUDA_FA_ROWS_SCRATCH_CANARY=1: a FA_ROWS_GUARD_BYTES guard band follows each scratch region of the gathered
//   call (f16 conversion area, gathered K, V, mask); filled with 0xA5 before the gather, checked on the host after the
//   kernel (outside graph capture only). Any overwrite is printed as FA_ROWS_CANARY ... CLOBBERED.
#define FA_ROWS_GUARD_BYTES 4096
static bool ggml_cuda_fattn_rows_env_flag(const char * name) {
    const char * env = getenv(name);
    return env != nullptr && atoi(env) != 0;
}
static bool ggml_cuda_fattn_rows_lists_only() {
    static const bool v = ggml_cuda_fattn_rows_env_flag("GGML_CUDA_FA_ROWS_LISTS_ONLY");
    return v;
}
static bool ggml_cuda_fattn_rows_canary() {
    static const bool v = ggml_cuda_fattn_rows_env_flag("GGML_CUDA_FA_ROWS_SCRATCH_CANARY");
    return v;
}

// ---- row-list registry (side channel) --------------------------------------------------------------------------
// key -> per device: every buffer ever allocated for the key (capacity in int32), plus the shape of the last upload.
// Buffers are NEVER freed or reused for another key while the process lives: a HIP/CUDA graph captured earlier bakes
// in the device pointer of the buffer that was current at capture time. Each upload therefore writes the list into
// EVERY buffer of the key whose capacity fits it, so a replayed graph (which can only be replayed for the same
// op_params, i.e. the same n_rows*n_slices, see ggml-cuda graph property matching) reads the current list whichever
// buffer it captured. Capacity grows geometrically, so the number of buffers per key stays logarithmic.
struct ggml_cuda_fattn_rows_buf {
    int32_t * ptr;
    int64_t   cap;
};
struct ggml_cuda_fattn_rows_entry {
    std::vector<ggml_cuda_fattn_rows_buf> bufs[GGML_CUDA_MAX_DEVICES];
    int64_t  n_rows           = 0;
    int64_t  n_slices         = 0;
    uint64_t n_set            = 0;
    bool     all_full_uniform = false;
};
static std::mutex & ggml_cuda_fattn_rows_mutex() {
    static std::mutex m;
    return m;
}
static std::unordered_map<int32_t, ggml_cuda_fattn_rows_entry> & ggml_cuda_fattn_rows_registry() {
    static std::unordered_map<int32_t, ggml_cuda_fattn_rows_entry> r;
    return r;
}

bool ggml_cuda_fa_rows_set(int32_t key, const int32_t * rows, int64_t n_rows, int64_t n_slices) {
    if (key == 0 || rows == nullptr || n_rows <= 0 || n_slices <= 0) {
        return false;
    }
    const int64_t n = n_rows*n_slices;
    std::lock_guard<std::mutex> lock(ggml_cuda_fattn_rows_mutex());
    ggml_cuda_fattn_rows_entry & e = ggml_cuda_fattn_rows_registry()[key];

    int cur_device = 0;
    CUDA_CHECK(cudaGetDevice(&cur_device));
    for (int id = 0; id < ggml_cuda_info().device_count; ++id) {
        ggml_cuda_set_device(id);
        // a previously enqueued graph may still read the old list: wait for the device before overwriting it
        CUDA_CHECK(cudaDeviceSynchronize());
        auto & bufs = e.bufs[id];
        int64_t max_cap = 0;
        for (const auto & b : bufs) {
            max_cap = std::max(max_cap, b.cap);
        }
        if (max_cap < n) {
            ggml_cuda_fattn_rows_buf b;
            b.cap = std::max<int64_t>(n, 2*max_cap);
            CUDA_CHECK(cudaMalloc((void **) &b.ptr, b.cap*sizeof(int32_t)));
            bufs.push_back(b);
        }
        for (const auto & b : bufs) {
            if (b.cap >= n) {
                CUDA_CHECK(cudaMemcpy(b.ptr, rows, n*sizeof(int32_t), cudaMemcpyHostToDevice));
            }
        }
    }
    ggml_cuda_set_device(cur_device);

    // GV-MINMAX-PERSEQ-SPLIT: O(n_slices * log(n_rows)) host check whether every slice fills all
    // padded chunks (n_rows / GV_KC). When true outside HIP graph capture, gv_run skips minmax planning.
    bool all_full_uniform = true;
    if (n_slices > 1 && n_rows > 0 && n_rows <= INT32_MAX) {
        const int32_t full_chunks = (int32_t) ((n_rows + GGML_HIP_GV_MINMAX_KC - 1) / GGML_HIP_GV_MINMAX_KC);
        for (int64_t s = 0; s < n_slices; ++s) {
            const int32_t live = ggml_hip_gv_minmax_find_live_rows(rows + s * n_rows, (int32_t) n_rows);
            const int32_t c    = (live + GGML_HIP_GV_MINMAX_KC - 1) / GGML_HIP_GV_MINMAX_KC;
            if (c != full_chunks) {
                all_full_uniform = false;
                break;
            }
        }
    }

    e.n_rows           = n_rows;
    e.n_slices         = n_slices;
    e.all_full_uniform = all_full_uniform;
    e.n_set++;
    return true;
}

// device pointer of the list for dst (nullptr: no list, or the registry does not hold this shape for the key)
static const int32_t * ggml_cuda_fattn_rows_lookup(
        const int device, const ggml_tensor * dst, const char ** why, bool * all_full_uniform_out = nullptr) {
    int64_t R = 0;
    int64_t S = 0;
    const int32_t key = ggml_flash_attn_ext_get_rows_key(dst, &R, &S);
    std::lock_guard<std::mutex> lock(ggml_cuda_fattn_rows_mutex());
    auto & reg = ggml_cuda_fattn_rows_registry();
    auto it = reg.find(key);
    if (it == reg.end() || it->second.n_set == 0) {
        *why = "registry: key never uploaded";
        return nullptr;
    }
    const ggml_cuda_fattn_rows_entry & e = it->second;
    if (e.n_rows != R || e.n_slices != S) {
        *why = "registry: uploaded shape != op shape (stale list)";
        return nullptr;
    }
    if (all_full_uniform_out != nullptr) {
        *all_full_uniform_out = e.all_full_uniform;
    }
    // the newest buffer is the largest; any buffer that fits holds the current list
    for (auto b = e.bufs[device].rbegin(); b != e.bufs[device].rend(); ++b) {
        if (b->cap >= R*S) {
            return b->ptr;
        }
    }
    *why = "registry: no buffer on this device";
    return nullptr;
}

// GGML_CUDA_FA_ROWS_TRACE=1: unfilterable stderr trace of every FA node that carries a row-list key, first
// FA_ROWS_TRACE_MAX calls: which path it takes and why. Written with fprintf(stderr) on purpose: GGML_LOG_INFO is
// mapped to TRACE verbosity by llama-server's log callback (common/log.cpp common_get_verbosity) and dropped below -lv 4.
#define FA_ROWS_TRACE_MAX 20

static bool ggml_cuda_fattn_rows_trace_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_FA_ROWS_TRACE");
        return env != nullptr && atoi(env) != 0;
    }();
    return enabled;
}

static void ggml_cuda_fattn_rows_trace(const ggml_tensor * dst, const char * path, const char * why, int kernel) {
    // separate budgets for gathered and dense calls, so that one kind cannot hide the other
    static std::atomic<int> n_trace[2] = {{0}, {0}};
    const bool gathered = strcmp(path, "gather") == 0 || strcmp(path, "inplace") == 0;
    if (!ggml_cuda_fattn_rows_trace_enabled() || n_trace[gathered ? 1 : 0].fetch_add(1) >= FA_ROWS_TRACE_MAX) {
        return;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];
    int64_t rows_ne0 = 0;
    int64_t rows_ne1 = 0;
    const int32_t rows_key = ggml_flash_attn_ext_get_rows_key(dst, &rows_ne0, &rows_ne1);
    fprintf(stderr, "FA_ROWS_TRACE fattn: node=%s path=%s why=%s kernel=%d knob=%d Q=[%lld,%lld,%lld,%lld] K=[%lld,%lld,%lld,%lld] %s "
            "mask=[%lld,%lld,%lld,%lld] %s rows_key=%d rows=[%lld,%lld] n_seq_hint=%d src5=%d src6=%d src7=%d\n",
        dst->name, path, why ? why : "-", kernel, (int) ggml_cuda_fattn_rows_gather_enabled(),
        (long long) Q->ne[0], (long long) Q->ne[1], (long long) Q->ne[2], (long long) Q->ne[3],
        (long long) K->ne[0], (long long) K->ne[1], (long long) K->ne[2], (long long) K->ne[3], ggml_type_name(K->type),
        mask ? (long long) mask->ne[0] : -1LL, mask ? (long long) mask->ne[1] : -1LL,
        mask ? (long long) mask->ne[2] : -1LL, mask ? (long long) mask->ne[3] : -1LL, mask ? ggml_type_name(mask->type) : "none",
        (int) rows_key, (long long) rows_ne0, (long long) rows_ne1,
        (int) ggml_flash_attn_ext_get_n_seq_inline(dst), dst->src[5] != nullptr, dst->src[6] != nullptr, dst->src[7] != nullptr);
    fflush(stderr);
}

// nullptr when the gather applies, else the reason it does not (traced by GGML_CUDA_FA_ROWS_TRACE)
static const char * ggml_cuda_fattn_rows_gather_why_not(const ggml_tensor * dst) {
    if (!ggml_cuda_fattn_rows_gather_enabled()) {
        return "knob off";
    }
    if (ggml_cuda_fattn_rows_lists_only()) {
        return "lists-only (GGML_CUDA_FA_ROWS_LISTS_ONLY=1)";
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    int64_t n_rows   = 0;
    int64_t n_slices = 0;
    if (ggml_flash_attn_ext_get_rows_key(dst, &n_rows, &n_slices) == 0) {
        return "no row list";
    }
    if (dst->src[5] != nullptr || dst->src[6] != nullptr) {
        return "qsa top-k FA (src5/src6)";
    }
    if (n_rows <= 0 || n_rows % FATTN_KQ_STRIDE != 0 || n_slices <= 0 || n_slices > 65535) {
        return "n_rows/n_slices";
    }
    if (mask == nullptr || mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->ne[3] != 1 ||
            mask->ne[0] < K->ne[1] || mask->ne[1] < Q->ne[1] || mask->nb[0] != sizeof(half)) {
        return "mask missing/type/shape";
    }
    if (Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 || Q->ne[1] % n_slices != 0 || Q->ne[1]/n_slices > 65535) {
        return "Q/K/V ne3 != 1 or n_tok % n_slices";
    }
    for (const ggml_tensor * t : {K, V}) {
        if (t->nb[0] != ggml_type_size(t->type) || ggml_row_size(t->type, t->ne[0]) % 2 != 0) {
            return "K/V element stride";
        }
    }
    return nullptr;
}

static bool ggml_cuda_fattn_rows_gather_applies(const ggml_tensor * dst) {
    return ggml_cuda_fattn_rows_gather_why_not(dst) == nullptr;
}

// Kernel for the gathered [D, n_rows, H_kv, n_slices] call. The WMMA kernel (300) is excluded: with a
// GGML_HIP_ROCWMMA_FATTN build on gfx90a it is the first choice for every hd256 prefill shape, and at the Qwen3.8-27B
// prefill shapes (up-farows-hip-gpu-20261116-r3: Q 1200 = 2 x 600 / 848 rows, 1280 / 1536 gathered rows, q8_0) its
// output was garbage from token 1 while the row lists were exact. No layout defect was found by inspection of the
// gathered views against fattn-wmma-f16.cu (Q nb03 = nb01*T, contiguous K/V with K-strides reused for V, mask
// nb33*(seq % ne33), dst row (seq*T + j)*H + head all agree), and the existing kv_rows cases (T multiple of 16,
// gathered KV >= 8192 rows) pass through WMMA, so the failing regime is WMMA hd256 with T % 16 != 0 per slice and/or a
// short gathered KV (parallel_blocks 1, gridDim.y == 1 epilogue). The gathered call instead takes the MFMA/tile/vec
// selection of a non-rocWMMA build, which upstream test-backend-ops covers on CDNA. GGML_CUDA_FA_ROWS_WMMA=1 restores
// WMMA for the gathered call (reproduction in test-backend-ops, see the UP-FAROWS-HIP r4 cases).
static bool ggml_cuda_fattn_rows_wmma_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_FA_ROWS_WMMA");
        return env != nullptr && atoi(env) != 0;
    }();
    return enabled;
}

// r5 hard guard: the gathered call may only launch a kernel with real device code (ggml_cuda_fattn_kernel_stub_why).
// up-farows-hip-gpu-20261116-r4 tbo arm B: the non-WMMA selection for the gathered hd256 GQA-6 shape with few query
// rows per slice (rows * gqa_ratio_eff <= 64, or under GGML_CUDA_FA_CDNA_D256_MMA_MIN_ROWS) is TILE with ncols2 = 2,
// which the rocWMMA gfx90a build compiles as a stub -> 56x "fattn-tile.cuh:845 no device code" + HSA 0x1016.
// The dense path never reaches that variant: for K->ne[1] % 256 == 0 it takes asm/CK, GQA-verify, vec or WMMA first,
// and otherwise gqa_opt is off and tile runs ncols2 = 1 (real). Order for the gathered call:
//   1. the selection (WMMA only with GGML_CUDA_FA_ROWS_WMMA=1) if it has device code;
//   2. a stub TILE on an MFMA/WMMA-capable AMD device with D <= 256 -> MMA_F16 (the selection's own choice for larger
//      batches of the same shape; real device code on CDNA, gathered n_rows % FATTN_KQ_STRIDE == 0 is guaranteed);
//   3. otherwise NONE: ggml_cuda_fattn_rows_gather_run returns false and the node runs dense (traced).
// `why` (optional) receives the stub reason of the first choice, nullptr if it was usable.
static best_fattn_kernel ggml_cuda_fattn_rows_kernel(const int device, const ggml_tensor * gathered_dst, const char ** why = nullptr) {
    const best_fattn_kernel first = ggml_cuda_get_best_fattn_kernel_ex(device, gathered_dst, ggml_cuda_fattn_rows_wmma_enabled());
    const char * stub = ggml_cuda_fattn_kernel_stub_why(device, first, gathered_dst);
    if (why) {
        *why = first == BEST_FATTN_KERNEL_NONE ? nullptr : stub;
    }
    if (stub == nullptr || first == BEST_FATTN_KERNEL_NONE) {
        return first;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    if (first == BEST_FATTN_KERNEL_TILE && GGML_CUDA_CC_IS_AMD(cc) && (amd_mfma_available(cc) || amd_wmma_available(cc)) &&
            gathered_dst->src[0]->ne[0] <= 256 && gathered_dst->src[0]->ne[0] != 40 && gathered_dst->src[0]->ne[0] != 72 &&
            ggml_cuda_fattn_kernel_stub_why(device, BEST_FATTN_KERNEL_MMA_F16, gathered_dst) == nullptr) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }
    return BEST_FATTN_KERNEL_NONE;
}

// KPF-41 FAROWS-INPLACE knob (C18: default ON, GGML_CUDA_FA_ROWS_INPLACE=0 disables): see ggml_cuda_fattn_rows_gather_run.
static bool ggml_cuda_fattn_rows_inplace_enabled() {
    static const bool v = [] {
        const char * env = getenv("GGML_CUDA_FA_ROWS_INPLACE");
        return env == nullptr || atoi(env) != 0;
    }();
    return v;
}

static thread_local bool ggml_cuda_fattn_rows_inplace_suppressed = false; // INPLACE_VERIFY reference arm

static bool ggml_cuda_fattn_rows_inplace_applies(const best_fattn_kernel kernel, const ggml_tensor * dst) {
    if (!ggml_cuda_fattn_rows_inplace_enabled() || ggml_cuda_fattn_rows_inplace_suppressed || kernel != BEST_FATTN_KERNEL_GQA_VERIFY || ggml_cuda_fattn_rows_canary()) {
        return false;
    }
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const bool q8_q4 = K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q4_0;
    if (!q8_q4 && (K->type != V->type || (K->type != GGML_TYPE_F16 && K->type != GGML_TYPE_Q8_0))) {
        return false;
    }
    if (K->type == GGML_TYPE_F16) {
        return K->nb[1] % 16 == 0 && V->nb[1] % 16 == 0 && K->nb[2] % 16 == 0 && V->nb[2] % 16 == 0 &&
            (uintptr_t) K->data % 16 == 0 && (uintptr_t) V->data % 16 == 0;
    }
    return K->nb[1] % 2 == 0 && V->nb[1] % 2 == 0 && K->nb[2] % 2 == 0 && V->nb[2] % 2 == 0 &&
        (uintptr_t) K->data % 2 == 0 && (uintptr_t) V->data % 2 == 0;
}

// KPF-50: batched decode (one query row per slice, S >= 2) of a unified q8_0 cache on the in-place GQA-verify kernel.
// The dense call sees all the slices' query rows at once (rows_are_seqs) and selects VEC, the gathered view has one query
// row per slice and selects GQA_VERIFY; the r7 parity rule would refuse that, so the node ran on vec_kvrows instead.
// GGML_HIP_FA_ROWS_GQA_VERIFY, default on, =0 restores vec_kvrows.
static bool ggml_cuda_fattn_rows_gqa_verify_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_HIP_FA_ROWS_GQA_VERIFY");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

// true only if ggml_cuda_fattn_rows_inplace_applies holds too, i.e. the call cannot end up on a gathered K/V copy. Batches
// with several query rows per slice need nothing here: the dense call already selects GQA_VERIFY for them. The remaining
// conditions select the launch of gv7_rows_kernel (q8_0 K/V, 4 B aligned rows addressed with 32-bit offsets, one tile).
static bool ggml_cuda_fattn_rows_gqa_verify_applies(
        const best_fattn_kernel kernel, const best_fattn_kernel dense_kernel, const ggml_tensor * dst) {
    if (!ggml_cuda_fattn_rows_gqa_verify_enabled() || dense_kernel != BEST_FATTN_KERNEL_VEC ||
            !ggml_cuda_fattn_rows_inplace_applies(kernel, dst)) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    int64_t S = 0;
    ggml_flash_attn_ext_get_rows_key(dst, nullptr, &S);
    if (S < 2 || Q->ne[1] != S || K->type != GGML_TYPE_Q8_0 || V->type != GGML_TYPE_Q8_0 || Q->ne[2] > 16*K->ne[2]) {
        return false;
    }
    for (const ggml_tensor * t : {K, V}) {
        if (t->nb[1] % 4 != 0 || t->nb[2] % 4 != 0 || (uintptr_t) t->data % 4 != 0 ||
                t->nb[2] >= (size_t(1) << 31) || t->ne[1]*t->nb[1] > UINT32_MAX) {
            return false;
        }
    }
    return true;
}

struct ggml_cuda_fattn_rows_plan {
    ggml_tensor Q;
    ggml_tensor K;
    ggml_tensor V;
    ggml_tensor mask;
    ggml_tensor dst;
    size_t off_K;    // byte offsets of the gathered K, V and mask relative to dst->data
    size_t off_V;
    size_t off_mask;
    size_t end;      // total bytes needed from dst->data on
    size_t off_guard[4]; // r8 GGML_CUDA_FA_ROWS_SCRATCH_CANARY: guard bands after f16 extra, K, V, mask (0: none)
};


static void ggml_cuda_fattn_rows_set_contiguous(ggml_tensor & t, ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
    t.type  = type;
    t.ne[0] = ne0;
    t.ne[1] = ne1;
    t.ne[2] = ne2;
    t.ne[3] = ne3;
    t.nb[0] = ggml_type_size(type);
    t.nb[1] = ggml_row_size(type, ne0);
    t.nb[2] = t.nb[1]*ne1;
    t.nb[3] = t.nb[2]*ne2;
    t.op        = GGML_OP_NONE;
    t.view_src  = nullptr;
    t.view_offs = 0;
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        t.src[i] = nullptr;
    }
}

// Shapes only (data pointers are bound by the caller). Deterministic in dst, so the size computed at allocation time
// (get_alloc_size) and the offsets used at run time agree.
static void ggml_cuda_fattn_rows_build_plan(const int device, const ggml_tensor * dst, ggml_cuda_fattn_rows_plan & p);

static size_t ggml_cuda_fattn_rows_extra_end(const int device, ggml_cuda_fattn_rows_plan & p);

static void ggml_cuda_fattn_rows_build_plan(const int device, const ggml_tensor * dst, ggml_cuda_fattn_rows_plan & p) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    int64_t R = 0;
    int64_t S = 0;
    ggml_flash_attn_ext_get_rows_key(dst, &R, &S);
    const int64_t T = Q->ne[1]/S;

    // Q: a strided view of the same data, the query rows of slice s are rows [s*T, (s+1)*T)
    p.Q = *Q;
    p.Q.ne[1] = T;
    p.Q.ne[3] = S;
    p.Q.nb[3] = Q->nb[1]*T;
    p.Q.view_src  = nullptr;
    p.Q.view_offs = 0;

    p.K = *K;
    ggml_cuda_fattn_rows_set_contiguous(p.K, K->type, K->ne[0], R, K->ne[2], S);
    p.V = *V;
    ggml_cuda_fattn_rows_set_contiguous(p.V, V->type, V->ne[0], R, V->ne[2], S);
    p.mask = *dst->src[3];
    ggml_cuda_fattn_rows_set_contiguous(p.mask, GGML_TYPE_F16, R, T, 1, S);

    // dst: same memory as [D_v, H, n_tok, 1]
    p.dst = *dst;
    p.dst.ne[2] = T;
    p.dst.ne[3] = S;
    p.dst.nb[3] = p.dst.nb[2]*T;
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        p.dst.src[i] = nullptr;
    }
    p.dst.src[0] = &p.Q;
    p.dst.src[1] = &p.K;
    p.dst.src[2] = &p.V;
    p.dst.src[3] = &p.mask;
    p.dst.src[4] = dst->src[4]; // sinks (per head)
    ggml_set_op_params_i32(&p.dst, 8, 0); // the gathered view itself carries no row list (C13 side-channel key)
    if (S > 1) {
        // each ne[3] slice of the gathered view is ONE sequence: the dst's n_seq hint (distinct sequences over all
        // n_tok query rows) would make GQA-verify split each slice's T rows into n_seq row groups (gv_group_rows)
        ggml_flash_attn_ext_set_n_seq_inline(&p.dst, 1);
    }

    p.end = ggml_cuda_fattn_rows_extra_end(device, p);

    const bool canary = ggml_cuda_fattn_rows_canary();
    const auto guard = [&](int i) {
        p.off_guard[i] = 0;
        if (canary) {
            p.end = GGML_PAD(p.end, 128);
            p.off_guard[i] = p.end - (uintptr_t) dst->data;
            p.end += FA_ROWS_GUARD_BYTES;
        }
    };
    guard(0);
    p.end      = GGML_PAD(p.end, 128);
    p.off_K    = p.end - (uintptr_t) dst->data;
    p.end     += ggml_nbytes(&p.K);
    guard(1);
    p.end      = GGML_PAD(p.end, 128);
    p.off_V    = p.end - (uintptr_t) dst->data;
    p.end     += ggml_nbytes(&p.V);
    guard(2);
    p.end      = GGML_PAD(p.end, 128);
    p.off_mask = p.end - (uintptr_t) dst->data;
    p.end     += ggml_nbytes(&p.mask);
    guard(3);
}

template <typename word_t>
static __global__ void ggml_cuda_fattn_rows_gather_kv(
        const char * __restrict__ src, char * __restrict__ dst, const int32_t * __restrict__ rows,
        const int64_t rows_s1, const int H, const int n_words_row,
        const int64_t nb1, const int64_t nb2, const int64_t dnb1, const int64_t dnb2, const int64_t dnb3) {
    const int64_t i = blockIdx.x;
    const int64_t s = blockIdx.y;
    const int32_t row = rows[s*rows_s1 + i];

    for (int idx = threadIdx.x; idx < H*n_words_row; idx += blockDim.x) {
        const int h = idx / n_words_row;
        const int w = idx - h*n_words_row;
        word_t * d = (word_t *) (dst + i*dnb1 + h*dnb2 + s*dnb3) + w;
        *d = row < 0 ? word_t(0) : ((const word_t *) (src + int64_t(row)*nb1 + h*nb2))[w];
    }
}

static __global__ void ggml_cuda_fattn_rows_gather_mask(
        const half * __restrict__ mask, half * __restrict__ dst, const int32_t * __restrict__ rows,
        const int R, const int T, const int64_t rows_s1, const int64_t m_s1) {
    const int     i = blockIdx.x*blockDim.x + threadIdx.x;
    const int64_t t = blockIdx.y;
    const int64_t s = blockIdx.z;
    if (i >= R) {
        return;
    }
    const int32_t row = rows[s*rows_s1 + i];
    dst[(s*T + t)*R + i] = row < 0 ? __float2half(-INFINITY) : mask[(s*T + t)*m_s1 + row];
}

static void ggml_cuda_fattn_rows_gather_one(
        const ggml_tensor * src, const ggml_tensor & dst, const int32_t * rows, const int64_t rows_s1, cudaStream_t stream) {
    const int64_t R = dst.ne[1];
    const int64_t S = dst.ne[3];
    const int     H = (int) src->ne[2];
    const size_t row_bytes = ggml_row_size(src->type, src->ne[0]);

    const bool words4 = row_bytes % 4 == 0 && src->nb[1] % 4 == 0 && src->nb[2] % 4 == 0 &&
        uintptr_t(src->data) % 4 == 0 && dst.nb[1] % 4 == 0;

    const dim3 grid((unsigned) R, (unsigned) S, 1);
    const dim3 block(256, 1, 1);
    if (words4) {
        ggml_cuda_fattn_rows_gather_kv<uint32_t><<<grid, block, 0, stream>>>(
            (const char *) src->data, (char *) dst.data, rows, rows_s1, H, (int) (row_bytes/4),
            src->nb[1], src->nb[2], dst.nb[1], dst.nb[2], dst.nb[3]);
    } else {
        ggml_cuda_fattn_rows_gather_kv<uint16_t><<<grid, block, 0, stream>>>(
            (const char *) src->data, (char *) dst.data, rows, rows_s1, H, (int) (row_bytes/2),
            src->nb[1], src->nb[2], dst.nb[1], dst.nb[2], dst.nb[3]);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------------------------------------------------
// KPF-42: gathered prefill on the CK-tile hd256 fmha kernel (GGML_HIP_FA_ROWS_PREFILL_CK, default on, =0 disables).
//
// The CK path (fattn-asm-gfx90a.cu) is not a best_fattn_kernel: ggml_cuda_flash_attn_ext_dense tries it first, and it
// needs a mask that is causal (or full) from cell 0 on. On a unified cache that holds only for the sequence that owns
// the first cells; for any other one the neighbours' cells are -INF holes, so the dense call lands on WMMA over the whole
// cache, and the gathered call is refused by the r7 parity rule below (gathered MMA_F16 vs dense WMMA).
// Seen through the row list the same mask IS causal, so each slice runs on its gathered rows on the kernel the dense call
// uses for a sequence without neighbours. Anything else (holes, SWA, several sequences in one slice) is left to the caller.
//
// Never inside graph capture: the kernargs bake the effective KV length L, and the capture signature
// (ggml_cuda_fattn_asm_gfx90a_graph_prepass) only covers the dense mask, so a replay would use a stale L.
#ifdef GGML_CUDA_FA_ASM_GFX90A_AVAILABLE
#define FA_ROWS_CK_MASK_FULL   1 // ggml_cuda_fattn_asm_mask_cache::kind
#define FA_ROWS_CK_MASK_CAUSAL 2

static bool ggml_cuda_fattn_rows_prefill_ck_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_HIP_FA_ROWS_PREFILL_CK");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

// One block per query row q = s*T + t: first[q] = first list index whose mask value is not +-0 (R if none).
// bad[s] = 1 if an index from first[q] on is not -INF. Padding entries (< 0) count as -INF.
static __global__ void ggml_cuda_fattn_rows_ck_mask_scan(
        const uint16_t * __restrict__ mask, const int64_t m_s1, const int32_t * __restrict__ rows,
        const int R, const int T, int * __restrict__ first, int * __restrict__ bad) {
    const int        q     = blockIdx.x;
    const int        s     = q / T;
    const int32_t  * rows_s = rows + (int64_t) s*R;
    const uint16_t * m     = mask + (int64_t) q*m_s1;

    __shared__ int s_first;
    if (threadIdx.x == 0) {
        s_first = R;
    }
    __syncthreads();

    for (int i = threadIdx.x; i < R; i += blockDim.x) {
        const int32_t row = rows_s[i];
        if (row < 0 || (m[row] & 0x7fffu) != 0) {
            atomicMin(&s_first, i);
            break;
        }
    }
    __syncthreads();

    const int f = s_first;
    for (int i = f + threadIdx.x; i < R; i += blockDim.x) {
        const int32_t row = rows_s[i];
        if (row >= 0 && m[row] != 0xFC00u) {
            atomicOr(&bad[s], 1);
            break;
        }
    }
    if (threadIdx.x == 0) {
        first[q] = f;
    }
}

// One block per slice: res[2*s] = kind (0: neither), res[2*s + 1] = effective KV length.
static __global__ void ggml_cuda_fattn_rows_ck_mask_reduce(
        const int * __restrict__ first, const int * __restrict__ bad, const int T, int * __restrict__ res) {
    const int   s   = blockIdx.x;
    const int * f_s = first + (int64_t) s*T;

    __shared__ int s_not_full;
    __shared__ int s_not_causal;
    if (threadIdx.x == 0) {
        s_not_full   = 0;
        s_not_causal = 0;
    }
    __syncthreads();

    const int f0 = f_s[0];
    int nf = 0;
    int nc = 0;
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        nf |= f_s[t] != f0;
        nc |= f_s[t] - t != f0;
    }
    if (nf) { atomicOr(&s_not_full,   1); }
    if (nc) { atomicOr(&s_not_causal, 1); }
    __syncthreads();

    if (threadIdx.x == 0) {
        const bool ok     = bad[s] == 0 && f0 >= 1;
        const bool full   = ok && !s_not_full;
        const bool causal = ok && !full && !s_not_causal;
        res[2*s + 0] = full ? FA_ROWS_CK_MASK_FULL : causal ? FA_ROWS_CK_MASK_CAUSAL : 0;
        res[2*s + 1] = full ? f0 : causal ? f_s[T - 1] : 0;
    }
}

// Per-slice {kind, L} of the mask seen through the row list. The mask and the list are graph inputs, hence one stream
// sync per (graph compute, mask tensor, list), not one per layer. Must be called outside graph capture.
static const std::vector<int> & ggml_cuda_fattn_rows_ck_classify(
        ggml_backend_cuda_context & ctx, const ggml_tensor * mask, const int32_t * rows, const int R, const int T, const int S) {
    struct entry {
        const void *     ctx   = nullptr;
        uint64_t         epoch = 0;
        const void *     mask  = nullptr;
        const void *     data  = nullptr;
        const int32_t *  rows  = nullptr;
        int              R = 0, T = 0, S = 0;
        std::vector<int> res;
    };
    static thread_local entry cache[4];
    static thread_local int   cache_next = 0;
    for (const entry & e : cache) {
        if (e.ctx == &ctx && e.epoch == ctx.graph_compute_epoch && e.mask == mask && e.data == mask->data && e.rows == rows &&
                e.R == R && e.T == T && e.S == S) {
            return e.res;
        }
    }

    cudaStream_t stream = ctx.stream();
    const int n_q = S*T;
    ggml_cuda_pool_alloc<int> buf(ctx.pool(), (size_t) n_q + 3*S); // first[n_q], bad[S], res[2*S]
    int * d_bad = buf.ptr + n_q;
    int * d_res = d_bad + S;
    CUDA_CHECK(cudaMemsetAsync(d_bad, 0, S*sizeof(int), stream));
    ggml_cuda_fattn_rows_ck_mask_scan<<<(unsigned) n_q, 256, 0, stream>>>(
        (const uint16_t *) mask->data, mask->nb[1]/sizeof(uint16_t), rows, R, T, buf.ptr, d_bad);
    CUDA_CHECK(cudaGetLastError());
    ggml_cuda_fattn_rows_ck_mask_reduce<<<(unsigned) S, 256, 0, stream>>>(buf.ptr, d_bad, T, d_res);
    CUDA_CHECK(cudaGetLastError());

    entry & e = cache[cache_next];
    cache_next = (cache_next + 1) % 4;
    e.res.assign(2*S, 0);
    CUDA_CHECK(cudaMemcpyAsync(e.res.data(), d_res, 2*S*sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    e.ctx   = &ctx;
    e.epoch = ctx.graph_compute_epoch;
    e.mask  = mask;
    e.data  = mask->data;
    e.rows  = rows;
    e.R     = R;
    e.T     = T;
    e.S     = S;
    return e.res;
}

// true: dst is computed. false: the caller goes on as if this path did not exist (it overwrites all of dst).
static bool ggml_cuda_fattn_rows_prefill_ck_try(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_fattn_rows_plan & p, const int32_t * rows) {
    const ggml_tensor * mask = dst->src[3];
    const int64_t R = p.K.ne[1];
    const int64_t T = p.Q.ne[1];
    const int64_t S = p.K.ne[3];

    // cheap host-side gates; ggml_cuda_fattn_asm_gfx90a_try repeats the full predicate on each slice
    const bool types_ok = (p.K.type == GGML_TYPE_Q8_0 || p.K.type == GGML_TYPE_F16) && p.V.type == p.K.type;
    if (!ggml_cuda_fattn_rows_prefill_ck_enabled() || !ggml_cuda_fattn_ck_hd256_usable(ctx.device) || !types_ok ||
            p.Q.ne[0] != 256 || p.V.ne[0] != 256 || T < ggml_cuda_fattn_asm_gfx90a_min_batch() ||
            R > INT_MAX || S*T > INT_MAX || p.dst.src[4] != nullptr || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst)) {
        return false;
    }
    float max_bias = 0.0f;
    float softcap  = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || softcap != 0.0f) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone) {
        return false;
    }

    const std::vector<int> & verdict = ggml_cuda_fattn_rows_ck_classify(ctx, mask, rows, (int) R, (int) T, (int) S);
    for (int64_t s = 0; s < S; ++s) {
        const int     kind = verdict[2*s + 0];
        const int64_t L    = verdict[2*s + 1];
        if ((kind != FA_ROWS_CK_MASK_FULL && kind != FA_ROWS_CK_MASK_CAUSAL) || L < 1 || L > R ||
                (kind == FA_ROWS_CK_MASK_CAUSAL && L < T)) {
            return false;
        }
    }

    char * base = (char *) dst->data;
    p.K.data    = base + p.off_K;
    p.V.data    = base + p.off_V;
    p.mask.data = base + p.off_mask;
    ggml_cuda_fattn_rows_gather_one(dst->src[1], p.K, rows, R, stream);
    ggml_cuda_fattn_rows_gather_one(dst->src[2], p.V, rows, R, stream);

    for (int64_t s = 0; s < S; ++s) {
        const bool    causal = verdict[2*s] == FA_ROWS_CK_MASK_CAUSAL;
        const int64_t L      = verdict[2*s + 1];
        ggml_tensor q = p.Q;
        ggml_tensor k = p.K;
        ggml_tensor v = p.V;
        ggml_tensor m = p.mask;
        ggml_tensor d = p.dst;
        for (ggml_tensor * t : {&q, &k, &v, &m, &d}) {
            t->data  = (char *) t->data + s*t->nb[3];
            t->ne[3] = 1;
        }
        d.src[0] = &q;
        d.src[1] = &k;
        d.src[2] = &v;
        d.src[3] = causal ? &m : nullptr;
        if (!causal) {
            k.ne[1] = L; // no mask: every query row sees the first L rows
            v.ne[1] = L;
        }

        // The CK path reads a mask only through its verdict cache, so the mask is not gathered: lend it an entry with the
        // verdict above. `m` is a stack object, no graph tensor can match the entry; the slot is restored afterwards.
        ggml_cuda_fattn_asm_mask_cache & slot  = ctx.fattn_asm_mask_cache[ctx.fattn_asm_mask_cache_next];
        const ggml_cuda_fattn_asm_mask_cache saved = slot;
        if (causal) {
            slot.epoch  = ctx.graph_compute_epoch;
            slot.tensor = &m;
            slot.data   = m.data;
            slot.n_q    = T;
            slot.n_kv   = R;
            slot.kind   = FA_ROWS_CK_MASK_CAUSAL;
            slot.len    = L;
        }
        const bool ran = ggml_cuda_fattn_asm_gfx90a_try(ctx, &d);
        slot = saved;
        if (!ran) {
            return false;
        }
    }

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        GGML_LOG_WARN("%s: GGML_HIP_FA_ROWS_PREFILL_CK engaged: n_kv=%lld -> n_rows=%lld x n_slices=%lld, n_q=%lld per slice, L=%d %s\n",
            __func__, (long long) dst->src[1]->ne[1], (long long) R, (long long) S, (long long) T, verdict[1], ggml_type_name(p.K.type));
    }
    return true;
}
#else
static bool ggml_cuda_fattn_rows_prefill_ck_try(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_fattn_rows_plan & p, const int32_t * rows) {
    GGML_UNUSED(ctx); GGML_UNUSED(dst); GGML_UNUSED(p); GGML_UNUSED(rows);
    return false;
}
#endif // GGML_CUDA_FA_ASM_GFX90A_AVAILABLE

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst) {
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    GGML_ASSERT(K != nullptr);
    GGML_ASSERT(V != nullptr);

    const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(device, dst);

    bool need_f16_K = false;
    bool need_f16_V = false;

    switch (kernel) {
        case BEST_FATTN_KERNEL_TILE:
        case BEST_FATTN_KERNEL_WMMA_F16:
            need_f16_K = true;
            need_f16_V = true;
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            if (!ggml_cuda_fattn_mma_q_applies(device, dst)) {
                need_f16_K = true;
                need_f16_V = true;
            }
            break;
        case BEST_FATTN_KERNEL_VEC:
            need_f16_K = K->type == GGML_TYPE_F32;
            need_f16_V = V->type == GGML_TYPE_F32;
            break;
        case BEST_FATTN_KERNEL_GQA_VERIFY: // q8_0 dequantized in registers, no f16 copy
        case BEST_FATTN_KERNEL_MLA_D512:
        case BEST_FATTN_KERNEL_NONE:
            break;
    }

    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, need_f16_K, need_f16_V);

    size_t size = f16_extra.end - (uintptr_t) dst->data;

    // UP-FAROWS-HIP: room for the f16 conversion of the gathered K/V and for the gather buffers themselves.
    if (ggml_cuda_fattn_rows_gather_applies(dst)) {
        ggml_cuda_fattn_rows_plan plan;
        ggml_cuda_fattn_rows_build_plan(device, dst, plan);
        size = std::max(size, plan.end - (uintptr_t) dst->data);
    }

    return size;
}

static size_t ggml_cuda_fattn_rows_extra_end(const int device, ggml_cuda_fattn_rows_plan & p) {
    const best_fattn_kernel kernel = ggml_cuda_fattn_rows_kernel(device, &p.dst);

    bool need_f16_K = false;
    bool need_f16_V = false;
    switch (kernel) {
        case BEST_FATTN_KERNEL_TILE:
        case BEST_FATTN_KERNEL_WMMA_F16:
            need_f16_K = true;
            need_f16_V = true;
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            if (!ggml_cuda_fattn_mma_q_applies(device, &p.dst)) {
                need_f16_K = true;
                need_f16_V = true;
            }
            break;
        case BEST_FATTN_KERNEL_VEC:
            need_f16_K = p.K.type == GGML_TYPE_F32;
            need_f16_V = p.V.type == GGML_TYPE_F32;
            break;
        case BEST_FATTN_KERNEL_GQA_VERIFY:
        case BEST_FATTN_KERNEL_MLA_D512:
        case BEST_FATTN_KERNEL_NONE:
            break;
    }
    // p.K/p.V are not views of each other, so the V area never aliases the K area.
    return ggml_cuda_flash_attn_ext_get_f16_extra_data(&p.dst, need_f16_K, need_f16_V).end;
}

// Returns false (nothing enqueued) when the gathered shape has no kernel; the caller then runs the dense path.
static bool ggml_cuda_fattn_rows_gather_run(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

static void ggml_cuda_flash_attn_ext_dense(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// UP-FAROWS-HIP r6: GGML_CUDA_FA_ROWS_VERIFY=N runs, for the first N gathered calls, the DENSE path too and compares
// the two outputs on the host (stderr, unfilterable): max |dense - gathered| and the first bad query row, per slice.
// This splits "row lists / mask are wrong on the llama side" from "the gathered kernel call is wrong" in a served run
// without any reference model. Synchronous (D2H copies): calls made inside a HIP/CUDA graph capture are skipped, so
// run it with GGML_CUDA_DISABLE_GRAPHS=1. The gathered result is the one left in dst (the A/B arm stays the A/B arm).
static int ggml_cuda_fattn_rows_verify_budget() {
    static const int n = [] {
        const char * env = getenv("GGML_CUDA_FA_ROWS_VERIFY");
        return env ? atoi(env) : 0;
    }();
    return n;
}

static bool ggml_cuda_fattn_rows_verify_take() {
    static std::atomic<int> n_done{0};
    return ggml_cuda_fattn_rows_verify_budget() > 0 && n_done.fetch_add(1) < ggml_cuda_fattn_rows_verify_budget();
}

static bool ggml_cuda_fattn_rows_verify_run(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();
    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture_status));
    if (capture_status != cudaStreamCaptureStatusNone || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst)) {
        return ggml_cuda_fattn_rows_gather_run(ctx, dst);
    }

    const int64_t n = ggml_nelements(dst);
    std::vector<float> ref(n);
    std::vector<float> got(n);

    ggml_cuda_flash_attn_ext_dense(ctx, dst);
    CUDA_CHECK(cudaMemcpyAsync(ref.data(), dst->data, n*sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    if (!ggml_cuda_fattn_rows_gather_run(ctx, dst)) {
        return true; // dense result already in dst
    }
    CUDA_CHECK(cudaMemcpyAsync(got.data(), dst->data, n*sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // dst is [D_v, H, n_tok, 1]; slice s = query rows [s*T, (s+1)*T)
    const int64_t D     = dst->ne[0];
    const int64_t H     = dst->ne[1];
    const int64_t n_tok = dst->ne[2];
    int64_t R_list = 0;
    int64_t S      = 0;
    ggml_flash_attn_ext_get_rows_key(dst, &R_list, &S);
    const int64_t T     = n_tok/S;
    std::string per_slice;
    double max_all = 0.0;
    for (int64_t s = 0; s < S; ++s) {
        double  max_s   = 0.0;
        int64_t first_t = -1;
        int64_t n_nan   = 0;
        for (int64_t t = s*T; t < (s + 1)*T; ++t) {
            double max_t = 0.0;
            for (int64_t i = t*H*D; i < (t + 1)*H*D; ++i) {
                if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
                    n_nan += std::isfinite(got[i]) != std::isfinite(ref[i]);
                    max_t = INFINITY;
                    continue;
                }
                const double d = std::fabs((double) got[i] - (double) ref[i]);
                max_t = std::max(max_t, std::isfinite(d) ? d : 0.0);
            }
            if (max_t > 1e-2 && first_t < 0) {
                first_t = t;
            }
            max_s = std::max(max_s, max_t);
        }
        max_all = std::max(max_all, max_s);
        if (s < 8) {
            per_slice += " s" + std::to_string(s) + "=" + std::to_string(max_s) + "(first_bad_row=" + std::to_string(first_t) +
                ",nonfinite_mismatch=" + std::to_string(n_nan) + ")";
        }
    }
    fprintf(stderr, "FA_ROWS_VERIFY fattn: node=%s Q=[%lld,%lld,%lld] K=[%lld,%lld] rows=[%lld,%lld] max_abs_diff=%g %s%s\n",
        dst->name, (long long) dst->src[0]->ne[0], (long long) n_tok, (long long) dst->src[0]->ne[2],
        (long long) dst->src[1]->ne[1], (long long) dst->src[1]->ne[2], (long long) R_list, (long long) S,
        max_all, max_all > 1e-2 ? "MISMATCH" : "ok", per_slice.c_str());
    fflush(stderr);
    return true;
}

// KPF-41 FAROWS-INPLACE: GGML_CUDA_FA_ROWS_INPLACE_VERIFY=N (with GGML_CUDA_FA_ROWS_INPLACE=1) runs, for the first N
// row-list calls outside graph capture, the GATHER path (reference) and then the in-place path, and prints the number of
// bitwise-different output floats and max |diff| (FA_ROWS_INPLACE_VERIFY ... BITWISE_IDENTICAL | DIFF). The in-place
// result is the one left in dst. Run with GGML_CUDA_DISABLE_GRAPHS=1.
static bool ggml_cuda_fattn_rows_inplace_verify_take() {
    static const int budget = [] {
        const char * env = getenv("GGML_CUDA_FA_ROWS_INPLACE_VERIFY");
        return env ? atoi(env) : 0;
    }();
    static std::atomic<int> n_done{0};
    return budget > 0 && ggml_cuda_fattn_rows_inplace_enabled() && n_done.fetch_add(1) < budget;
}

static bool ggml_cuda_fattn_rows_inplace_verify_run(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &cs));
    if (cs != cudaStreamCaptureStatusNone || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst)) {
        return ggml_cuda_fattn_rows_gather_run(ctx, dst);
    }
    const int64_t n = ggml_nelements(dst);
    std::vector<float> ref(n);
    std::vector<float> got(n);
    ggml_cuda_fattn_rows_inplace_suppressed = true;
    const bool ran_ref = ggml_cuda_fattn_rows_gather_run(ctx, dst);
    ggml_cuda_fattn_rows_inplace_suppressed = false;
    if (!ran_ref) {
        return false;
    }
    CUDA_CHECK(cudaMemcpyAsync(ref.data(), dst->data, n*sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (!ggml_cuda_fattn_rows_gather_run(ctx, dst)) {
        return true;
    }
    CUDA_CHECK(cudaMemcpyAsync(got.data(), dst->data, n*sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int64_t n_diff = 0;
    double max_d = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        if (memcmp(&ref[i], &got[i], sizeof(float)) != 0) {
            n_diff++;
            const double d = std::fabs((double) ref[i] - (double) got[i]);
            max_d = std::max(max_d, std::isfinite(d) ? d : INFINITY);
        }
    }
    fprintf(stderr, "FA_ROWS_INPLACE_VERIFY fattn: node=%s Q=[%lld,%lld,%lld] K=[%lld,%lld] %s/%s n=%lld n_bitwise_diff=%lld max_abs_diff=%g %s\n",
        dst->name, (long long) dst->src[0]->ne[0], (long long) dst->src[0]->ne[1], (long long) dst->src[0]->ne[2],
        (long long) dst->src[1]->ne[1], (long long) dst->src[1]->ne[2], ggml_type_name(dst->src[1]->type),
        ggml_type_name(dst->src[2]->type), (long long) n, (long long) n_diff, max_d, n_diff == 0 ? "BITWISE_IDENTICAL" : "DIFF");
    fflush(stderr);
    return true;
}

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_set_device(ctx.device);
    // UP-FAROWS-HIP: per-sequence K/V row gather (GGML_CUDA_FA_ROWS_GATHER=1 and a row-list key only).
    if (ggml_flash_attn_ext_get_rows_key(dst, nullptr, nullptr) != 0) {
        const char * why = ggml_cuda_fattn_rows_gather_why_not(dst);
        if (why == nullptr) {
            const bool verify_inplace = ggml_cuda_fattn_rows_inplace_verify_take();
            const bool verify_rows = !verify_inplace && ggml_cuda_fattn_rows_verify_take();
            bool ran;
            if (verify_inplace || verify_rows) {
                // Compare native FA outputs, then execute any armed fused epilogue once.
                const auto sigmoid_epi = g_fa_sigmoid_epi;
                float * fwht_out = ggml_cuda_fattn_gqa_verify_get_fwht64_out();
                g_fa_sigmoid_epi = {};
                ggml_cuda_fattn_gqa_verify_set_fwht64_out(nullptr);
                ran = verify_inplace ? ggml_cuda_fattn_rows_inplace_verify_run(ctx, dst) :
                                       ggml_cuda_fattn_rows_verify_run(ctx, dst);
                g_fa_sigmoid_epi = sigmoid_epi;
                ggml_cuda_fattn_gqa_verify_set_fwht64_out(fwht_out);
                if (sigmoid_epi.fa || fwht_out) {
                    ran = ggml_cuda_fattn_rows_gather_run(ctx, dst);
                }
            } else {
                ran = ggml_cuda_fattn_rows_gather_run(ctx, dst);
            }
            if (ran) {
                return;
            }
        } else {
            ggml_cuda_fattn_rows_trace(dst, "dense", why, (int) ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), dst));
        }
    }
    ggml_cuda_flash_attn_ext_dense(ctx, dst);
}

static void ggml_cuda_flash_attn_ext_dense(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    // AK-ASM-H5-PORT: gfx90a hd128 asm fast path (fattn-asm-gfx90a.cu). Returns false without enqueuing anything for
    // every case it does not cover, and the selection below then runs exactly as before.
    if (ggml_cuda_fattn_asm_gfx90a_try(ctx, dst)) {
        return;
    }
    const best_fattn_kernel dense_kernel = ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), dst);
    ggml_cuda_fattn_warn_dense_stub(ggml_cuda_get_device(), dense_kernel, dst);
    switch (dense_kernel) {
        case BEST_FATTN_KERNEL_NONE:
            GGML_ABORT("fatal error");
        case BEST_FATTN_KERNEL_TILE:
            ggml_cuda_flash_attn_ext_tile(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VEC:
            ggml_cuda_flash_attn_ext_vec(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_WMMA_F16:
            ggml_cuda_flash_attn_ext_wmma_f16(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_GQA_VERIFY:
            ggml_cuda_fattn_gqa_verify(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_MLA_D512:
            ggml_cuda_flash_attn_ext_mla_d512(ctx, dst);
            break;
    }
}

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst) {
    return ggml_cuda_get_best_fattn_kernel(device, dst) != BEST_FATTN_KERNEL_NONE;
}

static bool ggml_cuda_fattn_rows_gather_run(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int device = ggml_cuda_get_device();

    ggml_cuda_fattn_rows_plan p;
    ggml_cuda_fattn_rows_build_plan(device, dst, p);

    // side channel: the list must have been uploaded for this key with exactly the op's shape
    const char * reg_why = nullptr;
    bool rows_all_full_uniform = false;
    const int32_t * rows_d = ggml_cuda_fattn_rows_lookup(device, dst, &reg_why, &rows_all_full_uniform);
    if (rows_d == nullptr) {
        ggml_cuda_fattn_rows_trace(dst, "dense", reg_why, (int) ggml_cuda_get_best_fattn_kernel(device, dst));
        return false;
    }

    const char * stub_why = nullptr;
    const best_fattn_kernel kernel       = ggml_cuda_fattn_rows_kernel(device, &p.dst, &stub_why);
    const best_fattn_kernel dense_kernel = ggml_cuda_get_best_fattn_kernel(device, dst);
    const bool gqa_verify_decode = ggml_cuda_fattn_rows_gqa_verify_applies(kernel, dense_kernel, dst); // KPF-50

    // FA-MMA-DEQ-D512-1 (P1 / PR #32520): in-place indexed kv_rows reads in flash_attn_ext_vec for
    // same-type compiled non-F16 quantized KV pairs on unified KV caches (nrows==1 per slice, no bias).
    // Runs before the r7 gathered-vs-dense parity rejection so np>=2 Q8_0/Q4_0 unified decode (where
    // dense_kernel == VEC while single-row p.dst selects GQA_VERIFY, unless KPF-50 takes it) executes in-place without
    // falling back to a full unified-KV dense scan or copying K/V/mask scratch buffers.
    if (!ggml_cuda_fattn_rows_inplace_suppressed && !ggml_cuda_fattn_rows_canary() &&
        (dense_kernel == BEST_FATTN_KERNEL_VEC || kernel == BEST_FATTN_KERNEL_VEC)) {
        const ggml_tensor * Q    = dst->src[0];
        const ggml_tensor * K    = dst->src[1];
        const ggml_tensor * V    = dst->src[2];
        const ggml_tensor * mask = dst->src[3];
        int64_t R_list = 0;
        int64_t S_list = 0;
        const int32_t rkey = ggml_flash_attn_ext_get_rows_key(dst, &R_list, &S_list);

        float max_bias      = 0.0f;
        float logit_softcap = 0.0f;
        memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
        memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

        const int cc = ggml_cuda_info().devices[device].cc;
        ggml_hip_fa_vec_kvrows_plan_input vpin;
        vpin.enabled                 = ggml_cuda_fattn_vec_kvrows_enabled();
        vpin.is_amd                  = GGML_CUDA_CC_IS_AMD(cc);
#ifdef GGML_CUDA_FA_ALL_QUANTS
        vpin.fa_all_quants           = true;
#else
        vpin.fa_all_quants           = false;
#endif
        vpin.has_rows_key            = (rkey != 0);
        vpin.has_qsa_sparse          = (dst->src[5] != nullptr || dst->src[6] != nullptr);
        vpin.keep_gqa_verify_inplace = gqa_verify_decode ||
                                       (dense_kernel == BEST_FATTN_KERNEL_GQA_VERIFY &&
                                        kernel == BEST_FATTN_KERNEL_GQA_VERIFY &&
                                        ggml_cuda_fattn_rows_inplace_applies(kernel, dst));
        vpin.n_rows                  = R_list;
        vpin.n_slices                = S_list;
        vpin.D_k                     = K->ne[0];
        vpin.D_v                     = V->ne[0];
        vpin.n_q_total               = Q->ne[1];
        vpin.n_kv                    = K->ne[1];
        vpin.q_ne2                   = Q->ne[2];
        vpin.k_ne2                   = K->ne[2];
        vpin.v_ne2                   = V->ne[2];
        vpin.q_ne3                   = Q->ne[3];
        vpin.k_ne3                   = K->ne[3];
        vpin.v_ne3                   = V->ne[3];
        vpin.type_k                  = K->type;
        vpin.type_v                  = V->type;
        vpin.has_mask                = (mask != nullptr);
        vpin.mask_type               = mask ? mask->type : GGML_TYPE_COUNT;
        vpin.mask_ne0                = mask ? mask->ne[0] : 0;
        vpin.mask_ne1                = mask ? mask->ne[1] : 0;
        vpin.mask_ne2                = mask ? mask->ne[2] : 0;
        vpin.mask_ne3                = mask ? mask->ne[3] : 0;
        vpin.mask_nb0                = mask ? mask->nb[0] : 0;
        vpin.mask_nb1                = mask ? mask->nb[1] : 0;
        vpin.max_bias                = max_bias;
        vpin.logit_softcap           = logit_softcap;
        vpin.q_nb0                   = Q->nb[0];
        vpin.q_nb1                   = Q->nb[1];
        vpin.q_nb2                   = Q->nb[2];
        vpin.k_nb0                   = K->nb[0];
        vpin.k_nb1                   = K->nb[1];
        vpin.k_nb2                   = K->nb[2];
        vpin.k_data_addr             = (uintptr_t) K->data;
        vpin.v_nb0                   = V->nb[0];
        vpin.v_nb1                   = V->nb[1];
        vpin.v_nb2                   = V->nb[2];
        vpin.v_data_addr             = (uintptr_t) V->data;

        const ggml_hip_fa_vec_kvrows_plan_result vplan = ggml_hip_fa_vec_kvrows_plan(vpin);
        if (vplan.route == GGML_HIP_FA_VEC_KVROWS_INPLACE) {
            ggml_tensor Ki = p.K;
            ggml_tensor Vi = p.V;
            ggml_tensor Mi = *mask;
            Ki.data = K->data; Ki.nb[1] = K->nb[1]; Ki.nb[2] = K->nb[2]; Ki.nb[3] = 0;
            Vi.data = V->data; Vi.nb[1] = V->nb[1]; Vi.nb[2] = V->nb[2]; Vi.nb[3] = 0;
            Mi.ne[1] = 1;
            Mi.ne[3] = S_list;
            Mi.nb[3] = mask->nb[1];
            p.dst.src[1] = &Ki;
            p.dst.src[2] = &Vi;
            p.dst.src[3] = &Mi;

            static bool logged_vec_kvrows = false;
            if (!logged_vec_kvrows) {
                logged_vec_kvrows = true;
                GGML_LOG_WARN("%s: %s engaged: D=%lld type=%s n_kv=%lld -> n_rows=%lld x n_slices=%lld (zero-copy K/V/mask indexed vec FA)\n",
                    __func__, ggml_hip_fa_vec_kvrows_marker, (long long) K->ne[0], ggml_type_name(K->type),
                    (long long) K->ne[1], (long long) R_list, (long long) S_list);
            }
            ggml_cuda_fattn_rows_trace(dst, "inplace", "vec_kvrows", (int) BEST_FATTN_KERNEL_VEC);
            ggml_cuda_flash_attn_ext_vec_kvrows(ctx, &p.dst, rows_d, R_list);
            return true;
        }
    }

    // KPF-42: prefill on the CK kernel, which is in neither kernel selection; hence ahead of the r7 parity rule.
    if (dense_kernel != BEST_FATTN_KERNEL_VEC && dense_kernel != BEST_FATTN_KERNEL_GQA_VERIFY &&
        ggml_cuda_fattn_rows_prefill_ck_try(ctx, dst, p, rows_d)) {
        ggml_cuda_fattn_rows_trace(dst, "gather", "prefill_ck (CK-tile hd256; kernel = the dense selection it replaces)", (int) dense_kernel);
        return true;
    }

    if (kernel == BEST_FATTN_KERNEL_NONE) {
        ggml_cuda_fattn_rows_trace(dst, "dense", stub_why ? stub_why : "gathered shape has no kernel",
            (int) dense_kernel);
        return false;
    }
    // r7 kernel-parity rule: run the gather only when the gathered call uses the SAME kernel the dense call would.
    // up-farows-hip-gpu-20261116-r6 (GGML_CUDA_FA_ROWS_VERIFY=50, served Qwen3.8-27B): all 32 mismatching compares
    // were prefill calls where dense = WMMA (rocWMMA gfx90a build) and gathered = MMA_F16 (forced by this function
    // since r4/r5), INCLUDING single-slice calls (Q 826, rows [1536,1]: max |diff| 0.02-0.31 from row 0), so neither
    // slicing nor the row lists are implicated; all 18 matching compares were decode calls where both took VEC.
    // A kernel the dense call never runs at that shape is not a drop-in for it on real activations.
    // GGML_CUDA_FA_ROWS_ANY_KERNEL=1 restores the r5 behaviour (for A/B and test-backend-ops reproduction).
    {
        static const bool any_kernel = [] {
            const char * env = getenv("GGML_CUDA_FA_ROWS_ANY_KERNEL");
            return env != nullptr && atoi(env) != 0;
        }();
        if (!any_kernel && !gqa_verify_decode && kernel != dense_kernel) {
            ggml_cuda_fattn_rows_trace(dst, "dense", "gathered kernel != dense kernel (r7 parity rule)", (int) dense_kernel);
            return false;
        }
    }
    // last line of defence: never launch a stub from the gathered path
    GGML_ASSERT(ggml_cuda_fattn_kernel_stub_why(device, kernel, &p.dst) == nullptr);
    ggml_cuda_fattn_rows_trace(dst, "gather", stub_why /* first choice was a stub -> promoted */, (int) kernel);

    char * base = (char *) dst->data;

    // GQA-verify reads supported K/V pairs through the row list; only the mask is gathered.
    // Mixed Q8_0/Q4_0 uses the RF7 VQ4 specialization, with the same cache alignment contract.
    if (ggml_cuda_fattn_rows_inplace_applies(kernel, dst)) {
        const ggml_tensor * K = dst->src[1];
        const ggml_tensor * V = dst->src[2];
        ggml_tensor Ki = p.K;
        ggml_tensor Vi = p.V;
        Ki.data = K->data; Ki.nb[1] = K->nb[1]; Ki.nb[2] = K->nb[2]; Ki.nb[3] = 0;
        Vi.data = V->data; Vi.nb[1] = V->nb[1]; Vi.nb[2] = V->nb[2]; Vi.nb[3] = 0;
        p.dst.src[1] = &Ki;
        p.dst.src[2] = &Vi;
        p.mask.data  = base + p.off_mask;
        const ggml_tensor * mask = dst->src[3];
        const int64_t rows_s1 = p.K.ne[1];
        cudaStream_t stream = ctx.stream();
        const int R = (int) p.mask.ne[0];
        const int T = (int) p.mask.ne[1];
        const int S = (int) p.mask.ne[3];
        const dim3 grid((unsigned) ((R + 255)/256), (unsigned) T, (unsigned) S);
        ggml_cuda_fattn_rows_gather_mask<<<grid, dim3(256, 1, 1), 0, stream>>>(
            (const half *) mask->data, (half *) p.mask.data, rows_d, R, T, rows_s1, mask->nb[1] / sizeof(half));
        CUDA_CHECK(cudaGetLastError());
        static bool logged_inplace = false;
        if (!logged_inplace) {
            logged_inplace = true;
            GGML_LOG_WARN("%s: GGML_CUDA_FA_ROWS_INPLACE engaged: n_kv=%lld -> n_rows=%lld x n_slices=%lld, in-place K/V read (no K/V gather)\n",
                __func__, (long long) K->ne[1], (long long) p.K.ne[1], (long long) p.K.ne[3]);
        }
        ggml_cuda_fattn_rows_trace(dst, "inplace", nullptr, (int) kernel);
        ggml_cuda_fattn_gqa_verify_rows(ctx, &p.dst, rows_d, rows_s1, rows_all_full_uniform);
        return true;
    }

    p.K.data    = base + p.off_K;
    p.V.data    = base + p.off_V;
    p.mask.data = base + p.off_mask;

    const ggml_tensor * mask = dst->src[3];
    const int64_t   rows_s1 = p.K.ne[1]; // the list is contiguous [n_rows, n_slices]

    cudaStream_t stream = ctx.stream();

    // engagement proof for A/B rows: one line per process on the first gathered call. WARN, not INFO: llama-server maps
    // ggml INFO to TRACE verbosity (common/log.cpp common_get_verbosity) and drops it below -lv 4, which hid this line
    // in up-farows-hip-gpu-20261116-r2 (-lv 3).
    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_WARN("%s: GGML_CUDA_FA_ROWS_GATHER engaged: n_kv=%lld -> n_rows=%lld x n_slices=%lld, kernel=%d\n", __func__,
            (long long) dst->src[1]->ne[1], (long long) p.K.ne[1], (long long) p.K.ne[3], (int) kernel);
    }

    bool canary_armed = false;
    if (ggml_cuda_fattn_rows_canary()) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &cs));
        canary_armed = cs == cudaStreamCaptureStatusNone;
        for (int i = 0; canary_armed && i < 4; ++i) {
            CUDA_CHECK(cudaMemsetAsync(base + p.off_guard[i], 0xA5, FA_ROWS_GUARD_BYTES, stream));
        }
    }

    ggml_cuda_fattn_rows_gather_one(dst->src[1], p.K, rows_d, rows_s1, stream);
    ggml_cuda_fattn_rows_gather_one(dst->src[2], p.V, rows_d, rows_s1, stream);
    {
        const int R = (int) p.mask.ne[0];
        const int T = (int) p.mask.ne[1];
        const int S = (int) p.mask.ne[3];
        const dim3 grid((unsigned) ((R + 255)/256), (unsigned) T, (unsigned) S);
        ggml_cuda_fattn_rows_gather_mask<<<grid, dim3(256, 1, 1), 0, stream>>>(
            (const half *) mask->data, (half *) p.mask.data, rows_d, R, T, rows_s1, mask->nb[1] / sizeof(half));
        CUDA_CHECK(cudaGetLastError());
    }

    switch (kernel) {
        case BEST_FATTN_KERNEL_NONE:
            GGML_ABORT("fatal error");
        case BEST_FATTN_KERNEL_TILE:
            ggml_cuda_flash_attn_ext_tile(ctx, &p.dst);
            break;
        case BEST_FATTN_KERNEL_VEC:
            ggml_cuda_flash_attn_ext_vec(ctx, &p.dst);
            break;
        case BEST_FATTN_KERNEL_WMMA_F16:
            ggml_cuda_flash_attn_ext_wmma_f16(ctx, &p.dst);
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            ggml_cuda_flash_attn_ext_mma_f16(ctx, &p.dst);
            break;
        case BEST_FATTN_KERNEL_GQA_VERIFY:
            ggml_cuda_fattn_gqa_verify(ctx, &p.dst);
            break;
        case BEST_FATTN_KERNEL_MLA_D512:
            ggml_cuda_flash_attn_ext_mla_d512(ctx, &p.dst);
            break;
    }
    if (canary_armed) {
        static const char * names[4] = {"after_f16_extra", "after_K", "after_V", "after_mask"};
        std::vector<uint8_t> g(FA_ROWS_GUARD_BYTES);
        for (int i = 0; i < 4; ++i) {
            CUDA_CHECK(cudaMemcpyAsync(g.data(), base + p.off_guard[i], FA_ROWS_GUARD_BYTES, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            int64_t first = -1;
            int64_t n_bad = 0;
            for (int64_t b = 0; b < FA_ROWS_GUARD_BYTES; ++b) {
                if (g[b] != 0xA5) {
                    first = first < 0 ? b : first;
                    n_bad++;
                }
            }
            if (n_bad > 0) {
                fprintf(stderr, "FA_ROWS_CANARY fattn: node=%s kernel=%d guard=%s CLOBBERED n_bad=%lld first_byte=%lld rows=[%lld,%lld]\n",
                    dst->name, (int) kernel, names[i], (long long) n_bad, (long long) first,
                    (long long) p.K.ne[1], (long long) p.K.ne[3]);
                fflush(stderr);
            }
        }
    }
    return true;
}
