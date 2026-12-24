#include "ggml-cuda/common.cuh"
#include "ggml.h"
#include "topk-moe.cuh"
#include "topk-moe-asm-gfx90a.cuh"

#include <climits>
#include <cmath>
#include <initializer_list>

// topk_moe_config is declared in topk-moe.cuh (shared with moe-router-plan.cu).

// Warp-local softmax used for both the pre-top-k logits and the post-top-k delayed path.
template <int experts_per_thread, bool use_limit>
__device__ void softmax_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    float max_val = -INFINITY;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * WARP_SIZE;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            max_val = max(max_val, vals[i]);
        }
    }

    max_val = warp_reduce_max(max_val);

    float sum = 0.f;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * WARP_SIZE;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            const float val = expf(vals[i] - max_val);
            vals[i]         = val;
            sum += val;
        } else {
            vals[i] = 0.f;
        }
    }

    sum = warp_reduce_sum(sum);

    const float inv_sum = 1.0f / sum;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * WARP_SIZE;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            vals[i] *= inv_sum;
        }
    }
}

template <int experts_per_thread, bool use_limit>
__device__ void sigmoid_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * WARP_SIZE;
        const bool active = !use_limit || (idx < limit);
        vals[i]           = active ? 1.f / (1.f + expf(-vals[i])) : -INFINITY;
    }
}

template <int experts_per_thread, bool use_limit>
__device__ void sqrt_softplus_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * WARP_SIZE;
        const bool active = !use_limit || (idx < limit);
        vals[i]           = active ? sqrtf(vals[i] > 20.0f ? vals[i] : logf(1.0f + expf(vals[i]))) : -INFINITY;
    }
}

// HIP-TOPK-MOE-BITPACK-SHUFFLE-1 (GGML_HIP_TOPK_MOE_BITPACK=1, compile-time, default off): the per-round butterfly
// argmax in topk_moe_cuda shuffles one 64-bit packed (ordered value key, expert) word instead of separate
// float/int registers. Packing: hi = order-preserving key of the value with -0.0f canonicalized to +0.0f,
// lo = ~((expert << 1) | is_neg_zero). Unsigned u64 max == the reference rule
// `v > m || (v == m && e < me)` for every non-NaN input (ties -> lowest expert; (-INF, INT_MAX) sentinel loses to
// every real expert, including real -INF). The is_neg_zero bit never affects order (experts are unique) but lets
// the winner's value be decoded bit-exactly (-0.0f preserved) without an extra shuffle. With bias, the selected
// weight wt is fetched once per round from the winning lane's local best. Proof + verifier:
// /mnt/raid0/llm/tmp/hip_topk_moe_bitpack/. NaN in selection_wt (bias path only) is the sole documented divergence
// (the reference butterfly is order-dependent on NaN; here NaN ranks as -INF).
#if defined(GGML_USE_HIP) && defined(GGML_HIP_TOPK_MOE_BITPACK) && GGML_HIP_TOPK_MOE_BITPACK
#define GGML_TOPK_MOE_BITPACK_ACTIVE 1
// nan_to_ninf (bias path): selection_wt = wt + bias can be NaN of either sign; a -NaN key would sort below the
// (-INF, INT_MAX) sentinel and let INT_MAX win a round. NaN is ranked as -INF (ties by lowest expert), so the
// k ids stay distinct and valid. Unused for has_bias == false, where wt is already NaN-sanitized.
template <bool nan_to_ninf>
static __device__ __forceinline__ uint64_t topk_moe_bitpack_pack(const float v, const int expert) {
    uint32_t       b   = (nan_to_ninf && v != v) ? 0xFF800000u : __float_as_uint(v);
    const uint32_t nz  = b == 0x80000000u ? 1u : 0u;  // -0.0f == +0.0f must tie -> canonicalize
    b                  = nz ? 0u : b;
    const uint32_t key = b ^ ((uint32_t) ((int32_t) b >> 31) | 0x80000000u);
    const uint32_t lo  = ~(((uint32_t) expert << 1) | nz);
    return ((uint64_t) key << 32) | lo;
}

static __device__ __forceinline__ int topk_moe_bitpack_expert(const uint64_t p) {
    return (int) (~(uint32_t) p >> 1);  // sentinel lo = 1 -> INT_MAX
}

static __device__ __forceinline__ float topk_moe_bitpack_value(const uint64_t p) {
    const uint32_t key = (uint32_t) (p >> 32);
    const uint32_t b   = key ^ (~(uint32_t) ((int32_t) key >> 31) | 0x80000000u);
    return __uint_as_float(b | ((~(uint32_t) p & 1u) << 31));  // restore -0.0f
}
#else
#define GGML_TOPK_MOE_BITPACK_ACTIVE 0
#endif

/*
    This kernel does the following:
    1. optionally softmax over the logits per token [n_experts, n_tokens]
    2. argmax reduce over the top-k (n_experts_used) logits
    3. write weights + ids to global memory
    4. optionally normalize the weights or apply softmax over the selected logits

    It is intended as fusion of softmax->top-k->get_rows pipeline for MoE models
*/
template <int n_experts, bool has_bias>
__launch_bounds__(4 * WARP_SIZE, 1) __global__ void topk_moe_cuda(const float *         logits,
                                                                  float *               weights,
                                                                  int32_t *             ids,
                                                                  float *               bias,
                                                                  const int             n_rows,
                                                                  const int             n_expert_used,
                                                                  const float           clamp_val,
                                                                  const float           scale_val,
                                                                  const topk_moe_config config) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= n_rows) {
        return;
    }

    logits += n_experts * row;
    weights += n_expert_used * row;
    ids += n_experts * row;

    constexpr int experts_per_thread = (n_experts > WARP_SIZE) ? n_experts / WARP_SIZE : 1;

    float wt[experts_per_thread];

    // Initialize all slots to -INFINITY
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        wt[i] = -INFINITY;
    }

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int i = 0; i < n_experts; i += WARP_SIZE) {
        const int expert  = i + threadIdx.x;
        wt[i / WARP_SIZE] = (n_experts % WARP_SIZE == 0 || expert < n_experts) ? logits[expert] : -INFINITY;
    }

    if (!config.delayed_softmax) {
        if (config.use_sigmoid) {
           sigmoid_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        } else if (config.use_sqrt_softplus) {
           sqrt_softplus_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        } else {
           softmax_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        }
    }

    // Sanitize NaN to -FLT_MAX so the iterative argmax produces unique expert IDs.
    // NaN comparisons always return false, which would cause the same expert to be
    // selected repeatedly. -FLT_MAX compares normally and is still excluded by the
    // -INFINITY sentinel used after each selection round.
    // More relevant for the cuBLAS path. See https://github.com/ggml-org/llama.cpp/issues/19659
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        if (__isnanf(wt[i])) {
            wt[i] = -FLT_MAX;
        }
    }

    // selection_wt is only needed when bias is present (selection uses wt + bias)
    // when no bias, we use wt directly for both selection and weight values
    [[maybe_unused]] float selection_wt[has_bias ? experts_per_thread : 1];

    if constexpr (has_bias) {
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            selection_wt[i] = -INFINITY;
        }
#pragma unroll
        for (int i = 0; i < n_experts; i += WARP_SIZE) {
            const int expert = i + threadIdx.x;
            selection_wt[i / WARP_SIZE] =
                (n_experts % WARP_SIZE == 0 || expert < n_experts) ? wt[i / WARP_SIZE] + bias[expert] : -INFINITY;
        }
    }

    //at this point, each thread holds either a portion of the softmax distribution
    //or the raw logits. We do the argmax reduce over n_expert_used, each time marking
    //the expert weight as -inf to exclude from the next iteration

    float wt_sum = 0.f;

    float output_weights[experts_per_thread];

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        output_weights[i] = 0.f;
    }

    ggml_cuda_pdl_lc();
    // AK-ASM-H11-UNIQ: selection order is (value desc, expert index asc), the CPU argsort rule, and an expert is
    // excluded by a per-thread taken bit, not by overwriting its value with -INFINITY. The old sentinel scheme let a
    // round re-pick an already-selected expert when the remaining candidates compared equal to the sentinel, and wrote
    // the mark through a dynamically indexed private array; both are gone. A thread with no untaken candidate offers
    // (-INFINITY, INT_MAX), which loses every compare, so the k ids are distinct on every row (ties, -inf, NaN).
    static_assert(experts_per_thread <= 32, "taken mask is 32 bits");
    uint32_t taken = 0;
    for (int k = 0; k < n_expert_used; k++) {
        float max_val    = -INFINITY;
        int   max_expert = INT_MAX;

        if constexpr (has_bias) {
            float max_val_s = -INFINITY;

#pragma unroll
            for (int i = 0; i < experts_per_thread; i++) {
                const int expert = threadIdx.x + i * WARP_SIZE;
                if ((n_experts % WARP_SIZE == 0 || expert < n_experts) && !((taken >> i) & 1u) &&
                    (max_expert == INT_MAX || selection_wt[i] > max_val_s)) {
                    max_val    = wt[i];
                    max_val_s  = selection_wt[i];
                    max_expert = expert;
                }
            }

#if GGML_TOPK_MOE_BITPACK_ACTIVE
            uint64_t best = topk_moe_bitpack_pack<true>(max_val_s, max_expert);
#pragma unroll
            for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2) {
                const uint64_t other = __shfl_xor_sync(0xFFFFFFFF, best, mask, WARP_SIZE);
                best                 = other > best ? other : best;
            }
            max_expert = topk_moe_bitpack_expert(best);
            // every lane's max_val is the wt of its own local best (or -INF for the sentinel), so the winner lane
            // holds exactly the wt the 3-register butterfly would have carried along.
            max_val    = __shfl_sync(0xFFFFFFFF, max_val, max_expert & (WARP_SIZE - 1), WARP_SIZE);
#else
#pragma unroll
            for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2) {
                const float val    = __shfl_xor_sync(0xFFFFFFFF, max_val, mask, WARP_SIZE);
                const float val_s  = __shfl_xor_sync(0xFFFFFFFF, max_val_s, mask, WARP_SIZE);
                const int   expert = __shfl_xor_sync(0xFFFFFFFF, max_expert, mask, WARP_SIZE);
                if (val_s > max_val_s || (val_s == max_val_s && expert < max_expert)) {
                    max_val    = val;
                    max_val_s  = val_s;
                    max_expert = expert;
                }
            }
#endif
        } else {
#pragma unroll
            for (int i = 0; i < experts_per_thread; i++) {
                const int expert = threadIdx.x + i * WARP_SIZE;
                if ((n_experts % WARP_SIZE == 0 || expert < n_experts) && !((taken >> i) & 1u) &&
                    (max_expert == INT_MAX || wt[i] > max_val)) {
                    max_val    = wt[i];
                    max_expert = expert;
                }
            }

#if GGML_TOPK_MOE_BITPACK_ACTIVE
            uint64_t best = topk_moe_bitpack_pack<false>(max_val, max_expert);
#pragma unroll
            for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2) {
                const uint64_t other = __shfl_xor_sync(0xFFFFFFFF, best, mask, WARP_SIZE);
                best                 = other > best ? other : best;
            }
            max_expert = topk_moe_bitpack_expert(best);
            max_val    = topk_moe_bitpack_value(best);  // bit-exact incl. -0.0f (wt is NaN-free here)
#else
#pragma unroll
            for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2) {
                const float val    = __shfl_xor_sync(0xFFFFFFFF, max_val, mask, WARP_SIZE);
                const int   expert = __shfl_xor_sync(0xFFFFFFFF, max_expert, mask, WARP_SIZE);
                if (val > max_val || (val == max_val && expert < max_expert)) {
                    max_val    = val;
                    max_expert = expert;
                }
            }
#endif
        }

        if ((max_expert & (WARP_SIZE - 1)) == threadIdx.x) {
            taken |= 1u << (max_expert / WARP_SIZE);
        }

        if ((k & (WARP_SIZE - 1)) == threadIdx.x) {
            output_weights[k / WARP_SIZE] = max_val;
        }

        if ((max_expert & (WARP_SIZE - 1)) == threadIdx.x) {
            ids[k] = max_expert;
            if (config.with_norm) {
                wt_sum += max_val;
            }
        }
    }

    if (config.with_norm) {
        wt_sum              = warp_reduce_sum(wt_sum);
        wt_sum              = config.norm_eps ? (wt_sum + clamp_val) : max(wt_sum, clamp_val);
        const float inv_sum = 1.0f / wt_sum;

        for (int i = 0; i < experts_per_thread; i++) {
            output_weights[i] *= inv_sum;
        }
    }

    if (config.delayed_softmax) {
        softmax_warp_inplace<experts_per_thread, true>(output_weights, n_expert_used, threadIdx.x);
    }

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int idx = i * WARP_SIZE + threadIdx.x;
        if (idx < n_expert_used) {
            weights[idx] = output_weights[i] * scale_val;
        }
    }
}

// WAVE 19A (GGML_HIP_TOPK_MOE_W64=1): Full 64-lane CDNA2 wave64 topk_moe for n_experts == 128 or 256.
// Eliminates logical WARP_SIZE=32 half-wave waste and 3/4 idle warps at M=1, shuffles only (val_s, expert)
// across 6 steps (33% fewer shuffles vs 3-reg topk_moe_cuda), supports all topk_moe_config flags bit-for-bit
// (including use_sqrt_softplus and norm_eps), and writes ids/weights in a single coalesced transaction.
#if defined(GGML_USE_HIP)
static bool topk_moe_w64_enabled() {
    static const bool on = []() {
        const char * v = getenv("GGML_HIP_TOPK_MOE_W64");
        return v == nullptr || atoi(v) != 0;
    }();
    return on;
}

#if defined(__gfx90a__)
template <int mask>
static __device__ __forceinline__ float topk_swizzle_xor_f32(float x) {
    union { float f; int32_t i; } u = { x };
    u.i = __builtin_amdgcn_ds_swizzle(u.i, (mask << 10) | 0x1f);
    return u.f;
}

template <int mask>
static __device__ __forceinline__ int32_t topk_swizzle_xor_i32(int32_t x) {
    return __builtin_amdgcn_ds_swizzle(x, (mask << 10) | 0x1f);
}

static __device__ __forceinline__ void topk_argmax_step(float & mv, int & mx, const float vs, const int ex) {
    if (vs > mv || (vs == mv && ex < mx)) {
        mv = vs;
        mx = ex;
    }
}
#endif

template <int n_experts, bool has_bias>
__launch_bounds__(64, 8)
static __global__ void topk_moe_wave64(
        const float * __restrict__ logits,
        float * __restrict__       weights,
        int32_t * __restrict__     ids,
        const float * __restrict__ bias,
        const int                  n_rows,
        const int                  n_expert_used,
        const float                clamp_val,
        const float                scale_val,
        const topk_moe_config      config) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    static_assert(n_experts == 128 || n_experts == 256, "topk_moe_wave64 supports n_experts == 128 or 256");
    constexpr int EPT = n_experts / 64;

    const int row  = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    if (row >= n_rows) {
        return;
    }

    logits  += (int64_t) n_experts     * row;
    weights += (int64_t) n_expert_used * row;
    ids     += (int64_t) n_experts     * row;

    float wt[EPT];
    ggml_cuda_pdl_sync();
#pragma unroll
    for (int i = 0; i < EPT; ++i) {
        wt[i] = logits[i * 64 + lane];
    }

    if (!config.delayed_softmax) {
        if (config.use_sigmoid) {
#pragma unroll
            for (int i = 0; i < EPT; ++i) {
                wt[i] = 1.0f / (1.0f + expf(-wt[i]));
            }
        } else if (config.use_sqrt_softplus) {
#pragma unroll
            for (int i = 0; i < EPT; ++i) {
                wt[i] = sqrtf(wt[i] > 20.0f ? wt[i] : logf(1.0f + expf(wt[i])));
            }
        } else {
            float mv = -INFINITY;
#pragma unroll
            for (int i = 0; i < EPT; ++i) {
                mv = fmaxf(mv, wt[i]);
            }
            mv = warp_reduce_max<64>(mv);
            float sm = 0.0f;
#pragma unroll
            for (int i = 0; i < EPT; ++i) {
                wt[i] = expf(wt[i] - mv);
                sm += wt[i];
            }
            const float inv_sm = 1.0f / warp_reduce_sum<64>(sm);
#pragma unroll
            for (int i = 0; i < EPT; ++i) {
                wt[i] *= inv_sm;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < EPT; ++i) {
        if (__isnanf(wt[i])) {
            wt[i] = -FLT_MAX;
        }
    }

    [[maybe_unused]] float sel[has_bias ? EPT : 1];
    if constexpr (has_bias) {
#pragma unroll
        for (int i = 0; i < EPT; ++i) {
            sel[i] = wt[i] + bias[i * 64 + lane];
        }
    }

    ggml_cuda_pdl_lc();
    uint32_t taken     = 0u;
    float    my_out_wt = 0.0f;
    int32_t  my_out_id = 0;
    float    wt_sum    = 0.0f;

    for (int k = 0; k < n_expert_used; ++k) {
        float max_val_s  = -INFINITY;
        int   max_expert = INT_MAX;

#pragma unroll
        for (int i = 0; i < EPT; ++i) {
            const float cand = has_bias ? sel[i] : wt[i];
            if (!((taken >> i) & 1u) && (max_expert == INT_MAX || cand > max_val_s)) {
                max_val_s  = cand;
                max_expert = i * 64 + lane;
            }
        }

#if defined(__gfx90a__)
        {
            // WAVE 25B: Replace 5 of 6 wave64 ds_bpermute steps with ds_swizzle (16,8,4) + 1-cycle DPP (2,1), bit-exact.
            topk_argmax_step(max_val_s, max_expert,
                __shfl_xor(max_val_s, 32, 64), __shfl_xor(max_expert, 32, 64));
            topk_argmax_step(max_val_s, max_expert,
                topk_swizzle_xor_f32<16>(max_val_s), topk_swizzle_xor_i32<16>(max_expert));
            topk_argmax_step(max_val_s, max_expert,
                topk_swizzle_xor_f32<8>(max_val_s),  topk_swizzle_xor_i32<8>(max_expert));
            topk_argmax_step(max_val_s, max_expert,
                topk_swizzle_xor_f32<4>(max_val_s),  topk_swizzle_xor_i32<4>(max_expert));
            float vs2; int ex2;
            asm volatile(
                "s_nop 1\n\t"
                "v_mov_b32_dpp %0, %2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
                "v_mov_b32_dpp %1, %3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0"
                : "=&v"(vs2), "=&v"(ex2) : "v"(max_val_s), "v"(max_expert));
            topk_argmax_step(max_val_s, max_expert, vs2, ex2);
            float vs1; int ex1;
            asm volatile(
                "s_nop 1\n\t"
                "v_mov_b32_dpp %0, %2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
                "v_mov_b32_dpp %1, %3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0"
                : "=&v"(vs1), "=&v"(ex1) : "v"(max_val_s), "v"(max_expert));
            topk_argmax_step(max_val_s, max_expert, vs1, ex1);
        }
#else
#pragma unroll
        for (int mask = 32; mask > 0; mask >>= 1) {
            const float vs = __shfl_xor(max_val_s,  mask, 64);
            const int   ex = __shfl_xor(max_expert, mask, 64);
            if (vs > max_val_s || (vs == max_val_s && ex < max_expert)) {
                max_val_s  = vs;
                max_expert = ex;
            }
        }
#endif

        float max_val = max_val_s;
        if constexpr (has_bias) {
            const int win_lane = max_expert & 63;
            const int win_i    = max_expert >> 6;
            float my_cand = wt[0];
            if constexpr (EPT == 2) {
                my_cand = (win_i == 0) ? wt[0] : wt[1];
            } else {
                my_cand = (win_i == 0) ? wt[0] : ((win_i == 1) ? wt[1] : ((win_i == 2) ? wt[2] : wt[3]));
            }
            max_val = __shfl(my_cand, win_lane, 64);
        }

        if ((max_expert & 63) == lane) {
            taken |= 1u << (max_expert >> 6);
        }
        if (lane == k) {
            my_out_wt = max_val;
            my_out_id = max_expert;
        }
        if (config.with_norm) {
            wt_sum += max_val;
        }
    }

    if (config.with_norm) {
        const float denom = config.norm_eps ? (wt_sum + clamp_val) : fmaxf(wt_sum, clamp_val);
        my_out_wt *= (1.0f / denom);
    }

    if (config.delayed_softmax) {
        const float mv = warp_reduce_max<64>((lane < n_expert_used) ? my_out_wt : -INFINITY);
        const float ev = (lane < n_expert_used) ? expf(my_out_wt - mv) : 0.0f;
        const float sv = warp_reduce_sum<64>(ev);
        my_out_wt = ev * (1.0f / sv);
    }

    if (lane < n_expert_used) {
        ids[lane]     = my_out_id;
        weights[lane] = my_out_wt * scale_val;
    }
#else
    GGML_UNUSED_VARS(logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
    NO_DEVICE_CODE;
#endif
}
#endif // defined(GGML_USE_HIP)

template<bool has_bias>
static void launch_topk_moe_cuda(ggml_backend_cuda_context & ctx,
                                 const float *               logits,
                                 float *                     weights,
                                 int32_t *                   ids,
                                 float *                     bias,
                                 const int                   n_rows,
                                 const int                   n_expert,
                                 const int                   n_expert_used,
                                 const float                 clamp_val,
                                 const float                 scale_val,
                                 const topk_moe_config       config) {
    GGML_ASSERT(!(config.with_norm && config.delayed_softmax) &&
                "delayed softmax is not supported with weight normalization");
#if defined(GGML_USE_HIP)
    if ((n_expert == 128 || n_expert == 256) && n_expert_used <= 64 && topk_moe_w64_enabled() &&
        GGML_CUDA_CC_IS_CDNA2(ggml_cuda_info().devices[ctx.device].cc)) {
        const dim3 grid_w64((unsigned) n_rows, 1, 1);
        const dim3 block_w64(64, 1, 1);
        if (n_expert == 128) {
            topk_moe_wave64<128, has_bias><<<grid_w64, block_w64, 0, ctx.stream()>>>(
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
        } else {
            topk_moe_wave64<256, has_bias><<<grid_w64, block_w64, 0, ctx.stream()>>>(
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
        }
        return;
    }
#endif
    const int    rows_per_block = 4;
    dim3         grid_dims((n_rows + rows_per_block - 1) / rows_per_block, 1, 1);
    dim3         block_dims(WARP_SIZE, rows_per_block, 1);
    cudaStream_t stream = ctx.stream();
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

    switch (n_expert) {
        case 1:
            ggml_cuda_kernel_launch(topk_moe_cuda<1, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 2:
            ggml_cuda_kernel_launch(topk_moe_cuda<2, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 4:
            ggml_cuda_kernel_launch(topk_moe_cuda<4, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 8:
            ggml_cuda_kernel_launch(topk_moe_cuda<8, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 16:
            ggml_cuda_kernel_launch(topk_moe_cuda<16, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 32:
            ggml_cuda_kernel_launch(topk_moe_cuda<32, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 64:
            ggml_cuda_kernel_launch(topk_moe_cuda<64, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 128:
            ggml_cuda_kernel_launch(topk_moe_cuda<128, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 256:
            ggml_cuda_kernel_launch(topk_moe_cuda<256, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 288: // StepFun 3.7
            ggml_cuda_kernel_launch(topk_moe_cuda<288, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 512:
            ggml_cuda_kernel_launch(topk_moe_cuda<512, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 576:
            ggml_cuda_kernel_launch(topk_moe_cuda<576, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        default:
            GGML_ASSERT(false && "fatal error");
            break;
    }
}

void ggml_cuda_op_topk_moe(ggml_backend_cuda_context &     ctx,
                           const ggml_tensor *             logits,
                           ggml_tensor *                   weights,
                           ggml_tensor *                   ids,
                           const ggml_tensor *             clamp,
                           const ggml_tensor *             scale,
                           const ggml_tensor *             bias,
                           const ggml_cuda_topk_moe_args & args) {
    GGML_ASSERT(logits->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type == GGML_TYPE_I32);

    // AK-ASM-H11: gfx90a AITER topksoftmax asm fast path (topk-moe-asm-gfx90a.cu). Returns false without enqueuing
    // anything for every case it does not cover; the existing kernel below then runs unchanged.
    if (ggml_cuda_topk_moe_asm_gfx90a_try(ctx, logits, weights, ids, clamp, scale, bias, args)) {
        return;
    }

    const int n_experts = logits->ne[0];
    const int n_rows    = logits->ne[1];

    const float * logits_d  = (const float *) logits->data;
    float *       weights_d = (float *) weights->data;
    int32_t *     ids_d     = (int32_t *) ids->data;
    float *       bias_d    = bias ? (float *) bias->data : nullptr;

    float scale_val = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;

    GGML_ASSERT(ids->nb[1] / ggml_type_size(ids->type) == (size_t) n_experts);

    const int n_expert_used = weights->ne[1];

    const bool with_norm = clamp != nullptr;

    float clamp_val = -INFINITY;
    if (clamp) {
        clamp_val = args.norm_eps ? ggml_get_op_params_f32(clamp, 1) : ggml_get_op_params_f32(clamp, 0);
    }

    topk_moe_config config;
    config.use_sigmoid       = args.sigmoid;
    config.use_sqrt_softplus = args.sqrt_softplus;
    config.with_norm         = with_norm;
    config.norm_eps          = args.norm_eps;
    config.delayed_softmax   = args.delayed_softmax;

    if (bias) {
        launch_topk_moe_cuda<true>(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used, clamp_val,
                             scale_val, config);
    } else {
        launch_topk_moe_cuda<false>(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used, clamp_val,
                             scale_val, config);
    }
}

bool ggml_cuda_should_use_topk_moe(const ggml_tensor * gating_op,
                                   const ggml_tensor * weights,
                                   const ggml_tensor * logits,
                                   const ggml_tensor * ids) {
    // must match an instantiation of launch_topk_moe_cuda: a power of 2 up to 512,
    // or one of the non-power-of-2 expert counts of supported models
    const int n_expert = ids->nb[1] / ids->nb[0];
    if (((n_expert & (n_expert - 1)) != 0 || n_expert > 512) && n_expert != 288 && n_expert != 576) {
        return false;
    }

    if (!ggml_is_contiguous(weights) || !ggml_is_contiguous(logits)) {
        return false;
    }

    if (gating_op->op == GGML_OP_SOFT_MAX) {
        const ggml_tensor * softmax  = gating_op;
        float               scale    = 1.0f;
        float               max_bias = 0.0f;

        memcpy(&scale, (const float *) softmax->op_params + 0, sizeof(float));
        memcpy(&max_bias, (const float *) softmax->op_params + 1, sizeof(float));

        if (!ggml_is_contiguous(softmax->src[0])) {
            return false;
        }

        if (scale != 1.0f || max_bias != 0.0f) {
            return false;
        }

        // don't fuse when masks or sinks are present
        if (softmax->src[1] || softmax->src[2]) {
            return false;
        }
    } else if (gating_op->op == GGML_OP_UNARY) {
        ggml_unary_op op = ggml_get_unary_op(gating_op);

        if (op != GGML_UNARY_OP_SIGMOID && op != GGML_UNARY_OP_SOFTPLUS) {
            return false;
        }
    }

    return true;
}
