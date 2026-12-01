#include "moe-router-plan.cuh"

#include <atomic>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdlib>

// C26-SPLITK-DETERMINISTIC-PLAN-1 (#37b, intake-3204 / TensorFold#5684 / intake-3203):
// Atomic-free deterministic single-WG fused MoE router+select+plan and standalone small_plan.
// Static LDS per WG: pk[1024] (4 KiB) + cnt[512] (2 KiB) + off[512] (2 KiB) = 8,192 B (<= 64 KiB, 0 spills).

static const char moe_router_plan_build_marker[] __attribute__((used)) =
    "ggml-cuda: atomic-free deterministic fused MoE router+select+plan (GGML_HIP_MOE_ROUTER_PLAN)";

static constexpr int MOE_PLAN_NT = 256;

bool ggml_cuda_moe_router_plan_enabled() {
    static const bool on = [] {
        const char * s = getenv("GGML_HIP_MOE_ROUTER_PLAN");
        return s != nullptr && atoi(s) != 0; // default OFF for clean A/B
    }();
    return on;
}

bool ggml_cuda_moe_router_plan_supports_experts(int n_experts) {
    switch (n_experts) {
        case 1: case 2: case 4: case 8: case 16: case 32:
        case 64: case 128: case 256: case 288: case 512:
            return true;
        default:
            return false;
    }
}

size_t ggml_cuda_moe_plan_scratch_layout(int      n_tokens,
                                         int      n_experts,
                                         int      n_expert_used,
                                         size_t & off_ids_dst,
                                         size_t & off_ids_src1,
                                         size_t & off_exp_bounds,
                                         size_t & off_items,
                                         size_t & off_counts) {
    const size_t pairs          = (size_t) n_tokens * (size_t) n_expert_used;
    const size_t ids_dst_bytes  = GGML_PAD((pairs + MOE_PLAN_IDS_DST_PAD) * sizeof(int32_t), 256);
    const size_t ids_src1_bytes = GGML_PAD(pairs * sizeof(int32_t), 256);
    const size_t exp_bytes      = GGML_PAD((size_t) (n_experts + 1) * sizeof(int32_t), 256);
    const size_t items_bytes    = GGML_PAD(pairs * 3 * sizeof(int32_t), 256);
    const size_t counts_bytes   = GGML_PAD(4 * sizeof(int32_t), 256);

    off_ids_dst    = 0;
    off_ids_src1   = off_ids_dst + ids_dst_bytes;
    off_exp_bounds = off_ids_src1 + ids_src1_bytes;
    off_items      = off_exp_bounds + exp_bytes;
    off_counts     = off_items + items_bytes;
    return off_counts + counts_bytes;
}

// Warp-level gating helpers identical to topk-moe.cu (logical WARP_SIZE = 32, bit-exact).
template <int experts_per_thread, bool use_limit>
static __device__ __forceinline__ void moe_plan_softmax_warp(float (&vals)[experts_per_thread], const int limit, const int lane) {
    float max_val = -INFINITY;
#pragma unroll
    for (int i = 0; i < experts_per_thread; ++i) {
        const int idx = lane + i * WARP_SIZE;
        if (!use_limit || idx < limit) {
            max_val = max(max_val, vals[i]);
        }
    }
    max_val = warp_reduce_max<WARP_SIZE>(max_val);

    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < experts_per_thread; ++i) {
        const int idx = lane + i * WARP_SIZE;
        if (!use_limit || idx < limit) {
            const float v = expf(vals[i] - max_val);
            vals[i] = v;
            sum += v;
        } else {
            vals[i] = 0.0f;
        }
    }
    sum = warp_reduce_sum<WARP_SIZE>(sum);
    const float inv_sum = 1.0f / sum;
#pragma unroll
    for (int i = 0; i < experts_per_thread; ++i) {
        const int idx = lane + i * WARP_SIZE;
        if (!use_limit || idx < limit) {
            vals[i] *= inv_sum;
        }
    }
}

template <int experts_per_thread>
static __device__ __forceinline__ void moe_plan_sigmoid_warp(float (&vals)[experts_per_thread], const int limit, const int lane) {
#pragma unroll
    for (int i = 0; i < experts_per_thread; ++i) {
        const int idx = lane + i * WARP_SIZE;
        vals[i] = (idx < limit) ? (1.0f / (1.0f + expf(-vals[i]))) : -INFINITY;
    }
}

template <int experts_per_thread>
static __device__ __forceinline__ void moe_plan_sqrt_softplus_warp(float (&vals)[experts_per_thread], const int limit, const int lane) {
#pragma unroll
    for (int i = 0; i < experts_per_thread; ++i) {
        const int idx = lane + i * WARP_SIZE;
        vals[i] = (idx < limit) ? sqrtf(vals[i] > 20.0f ? vals[i] : logf(1.0f + expf(vals[i]))) : -INFINITY;
    }
}

// Atomic-free deterministic small_plan over LDS pk[0..pairs-1]:
//  - Computes exact expert histogram + exclusive prefix offsets off[0..n_experts-1] + expert_bounds[0..n_experts].
//  - Emits active-expert compact tile list items[3*item] = {expert_e, first_slot, count_in_tile} and counts[0..1].
//  - Computes each pair's intra-expert rank via deterministic scan rank = #{q < p : pk[q] == e} (zero atomic scramble!),
//    guaranteeing strict row-major order identical to serial mm_ids_helper.
static __device__ __forceinline__ void moe_small_plan_device(
        const int * __restrict__ pk,
        int * __restrict__ cnt,
        int * __restrict__ off,
        int32_t * __restrict__ ids_src1,
        int32_t * __restrict__ ids_dst,
        int32_t * __restrict__ expert_bounds,
        int32_t * __restrict__ items,
        int32_t * __restrict__ counts,
        const int pairs,
        const int n_experts,
        const int n_expert_used,
        const int nchannels_y,
        const int sis1,
        const int tile_m,
        const bool write_inverse,
        const int tid) {
    for (int e = tid; e < n_experts; e += MOE_PLAN_NT) {
        cnt[e] = 0;
    }
    __syncthreads();

    for (int p = tid; p < pairs; p += MOE_PLAN_NT) {
        const int e = pk[p];
        if (e >= 0 && e < n_experts) {
            atomicAdd(&cnt[e], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int running = 0;
        int n_items = 0;
        int n_active = 0;
        const int tm = tile_m > 0 ? tile_m : MOE_PLAN_TILE_M;
        for (int e = 0; e < n_experts; ++e) {
            const int c = cnt[e];
            off[e] = running;
            if (expert_bounds != nullptr) {
                expert_bounds[e] = running;
            }
            if (c > 0) {
                ++n_active;
                if (items != nullptr) {
                    for (int j = 0; j < c; j += tm) {
                        const int take = min(tm, c - j);
                        items[3 * n_items + 0] = e;
                        items[3 * n_items + 1] = running + j;
                        items[3 * n_items + 2] = take;
                        ++n_items;
                    }
                }
            }
            running += c;
        }
        if (expert_bounds != nullptr) {
            expert_bounds[n_experts] = running;
        }
        if (counts != nullptr) {
            counts[0] = n_items;
            counts[1] = n_active;
        }
    }
    __syncthreads();

    // Atomic-free deterministic member compaction (strict row-major order identical to mm_ids_helper).
    for (int p = tid; p < pairs; p += MOE_PLAN_NT) {
        const int e = pk[p];
        if (e < 0 || e >= n_experts) {
            continue;
        }
        int rank = 0;
        for (int q = 0; q < p; ++q) {
            rank += (pk[q] == e) ? 1 : 0;
        }
        const int dst_slot = off[e] + rank;
        if (ids_dst != nullptr) {
            ids_dst[dst_slot] = p;
        }
        if (ids_src1 != nullptr) {
            if (write_inverse) {
                ids_src1[p] = dst_slot;
            } else {
                const int it  = p / n_expert_used;
                const int iex = p % n_expert_used;
                ids_src1[dst_slot] = it * sis1 + iex % nchannels_y;
            }
        }
    }
}

template <int n_experts, bool has_bias>
static __global__ void __launch_bounds__(MOE_PLAN_NT, 2)
moe_router_select_plan_kernel(const float * __restrict__ logits,
                              const float * __restrict__ bias,
                              float * __restrict__ weights,
                              int32_t * __restrict__ ids,
                              int32_t * __restrict__ ids_src1,
                              int32_t * __restrict__ ids_dst,
                              int32_t * __restrict__ expert_bounds,
                              int32_t * __restrict__ items,
                              int32_t * __restrict__ counts,
                              const int n_tokens,
                              const int n_expert_used,
                              const int nchannels_y,
                              const int sis1,
                              const int tile_m,
                              const bool write_inverse,
                              const float clamp_val,
                              const float scale_val,
                              const topk_moe_config cfg) {
    __shared__ int pk[MOE_PLAN_MAX_PAIRS];    // 4,096 B
    __shared__ int cnt[MOE_PLAN_MAX_EXPERTS]; // 2,048 B
    __shared__ int off[MOE_PLAN_MAX_EXPERTS]; // 2,048 B  (Total = 8,192 B LDS)

    const int tid  = threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int warp = tid / WARP_SIZE;
    constexpr int n_warps = MOE_PLAN_NT / WARP_SIZE; // 8 logical warps of 32
    constexpr int experts_per_thread = (n_experts > WARP_SIZE) ? ((n_experts + WARP_SIZE - 1) / WARP_SIZE) : 1;
    static_assert(experts_per_thread <= 32, "taken bitmask requires <= 32 experts per thread");

    for (int row = warp; row < n_tokens; row += n_warps) {
        const float * logits_r  = logits  + (int64_t) n_experts * row;
        float *       weights_r = weights + (int64_t) n_expert_used * row;
        int32_t *     ids_r     = ids     + (int64_t) n_experts * row;

        float wt[experts_per_thread];
#pragma unroll
        for (int i = 0; i < experts_per_thread; ++i) {
            const int expert = lane + i * WARP_SIZE;
            wt[i] = (n_experts % WARP_SIZE == 0 || expert < n_experts) ? logits_r[expert] : -INFINITY;
        }

        if (!cfg.delayed_softmax) {
            if (cfg.use_sigmoid) {
                moe_plan_sigmoid_warp<experts_per_thread>(wt, n_experts, lane);
            } else if (cfg.use_sqrt_softplus) {
                moe_plan_sqrt_softplus_warp<experts_per_thread>(wt, n_experts, lane);
            } else {
                moe_plan_softmax_warp<experts_per_thread, (n_experts % WARP_SIZE != 0)>(wt, n_experts, lane);
            }
        }

#pragma unroll
        for (int i = 0; i < experts_per_thread; ++i) {
            if (__isnanf(wt[i])) {
                wt[i] = -FLT_MAX;
            }
        }

        [[maybe_unused]] float selection_wt[has_bias ? experts_per_thread : 1];
        if constexpr (has_bias) {
#pragma unroll
            for (int i = 0; i < experts_per_thread; ++i) {
                const int expert = lane + i * WARP_SIZE;
                selection_wt[i] = (n_experts % WARP_SIZE == 0 || expert < n_experts) ? (wt[i] + bias[expert]) : -INFINITY;
            }
        }

        float wt_sum = 0.0f;
        float output_weights[experts_per_thread];
#pragma unroll
        for (int i = 0; i < experts_per_thread; ++i) {
            output_weights[i] = 0.0f;
        }

        uint32_t taken = 0u;
        for (int k = 0; k < n_expert_used; ++k) {
            float max_val    = -INFINITY;
            int   max_expert = INT_MAX;

            if constexpr (has_bias) {
                float max_val_s = -INFINITY;
#pragma unroll
                for (int i = 0; i < experts_per_thread; ++i) {
                    const int expert = lane + i * WARP_SIZE;
                    if ((n_experts % WARP_SIZE == 0 || expert < n_experts) && !((taken >> i) & 1u) &&
                        (max_expert == INT_MAX || selection_wt[i] > max_val_s)) {
                        max_val    = wt[i];
                        max_val_s  = selection_wt[i];
                        max_expert = expert;
                    }
                }
#pragma unroll
                for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
                    const float val    = __shfl_xor_sync(0xFFFFFFFF, max_val, mask, WARP_SIZE);
                    const float val_s  = __shfl_xor_sync(0xFFFFFFFF, max_val_s, mask, WARP_SIZE);
                    const int   expert = __shfl_xor_sync(0xFFFFFFFF, max_expert, mask, WARP_SIZE);
                    if (val_s > max_val_s || (val_s == max_val_s && expert < max_expert)) {
                        max_val    = val;
                        max_val_s  = val_s;
                        max_expert = expert;
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < experts_per_thread; ++i) {
                    const int expert = lane + i * WARP_SIZE;
                    if ((n_experts % WARP_SIZE == 0 || expert < n_experts) && !((taken >> i) & 1u) &&
                        (max_expert == INT_MAX || wt[i] > max_val)) {
                        max_val    = wt[i];
                        max_expert = expert;
                    }
                }
#pragma unroll
                for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
                    const float val    = __shfl_xor_sync(0xFFFFFFFF, max_val, mask, WARP_SIZE);
                    const int   expert = __shfl_xor_sync(0xFFFFFFFF, max_expert, mask, WARP_SIZE);
                    if (val > max_val || (val == max_val && expert < max_expert)) {
                        max_val    = val;
                        max_expert = expert;
                    }
                }
            }

            if ((max_expert & (WARP_SIZE - 1)) == lane) {
                taken |= 1u << (max_expert / WARP_SIZE);
                ids_r[k] = max_expert;
                pk[row * n_expert_used + k] = max_expert;
                if (cfg.with_norm) {
                    wt_sum += max_val;
                }
            }
            if ((k & (WARP_SIZE - 1)) == lane) {
                output_weights[k / WARP_SIZE] = max_val;
            }
        }

        if (cfg.with_norm) {
            wt_sum = warp_reduce_sum<WARP_SIZE>(wt_sum);
            wt_sum = cfg.norm_eps ? (wt_sum + clamp_val) : max(wt_sum, clamp_val);
            const float inv_sum = 1.0f / wt_sum;
#pragma unroll
            for (int i = 0; i < experts_per_thread; ++i) {
                output_weights[i] *= inv_sum;
            }
        }

        if (cfg.delayed_softmax) {
            moe_plan_softmax_warp<experts_per_thread, true>(output_weights, n_expert_used, lane);
        }

#pragma unroll
        for (int i = 0; i < experts_per_thread; ++i) {
            const int idx = i * WARP_SIZE + lane;
            if (idx < n_expert_used) {
                weights_r[idx] = output_weights[i] * scale_val;
            }
        }
    }

    __syncthreads();

    const int pairs = n_tokens * n_expert_used;
    moe_small_plan_device(pk, cnt, off, ids_src1, ids_dst, expert_bounds, items, counts,
                          pairs, n_experts, n_expert_used, nchannels_y, sis1, tile_m, write_inverse, tid);
}

static __global__ void __launch_bounds__(MOE_PLAN_NT, 2)
moe_plan_only_kernel(const int32_t * __restrict__ ids,
                     int32_t * __restrict__ ids_src1,
                     int32_t * __restrict__ ids_dst,
                     int32_t * __restrict__ expert_bounds,
                     int32_t * __restrict__ items,
                     int32_t * __restrict__ counts,
                     const int n_tokens,
                     const int n_experts,
                     const int n_expert_used,
                     const int nchannels_y,
                     const int si1,
                     const int sis1,
                     const int tile_m,
                     const bool write_inverse) {
    __shared__ int pk[MOE_PLAN_MAX_PAIRS];    // 4,096 B
    __shared__ int cnt[MOE_PLAN_MAX_EXPERTS]; // 2,048 B
    __shared__ int off[MOE_PLAN_MAX_EXPERTS]; // 2,048 B  (Total = 8,192 B LDS)

    const int tid   = threadIdx.x;
    const int pairs = n_tokens * n_expert_used;
    for (int p = tid; p < pairs; p += MOE_PLAN_NT) {
        const int it  = p / n_expert_used;
        const int iex = p % n_expert_used;
        pk[p] = ids[it * si1 + iex];
    }
    __syncthreads();

    moe_small_plan_device(pk, cnt, off, ids_src1, ids_dst, expert_bounds, items, counts,
                          pairs, n_experts, n_expert_used, nchannels_y, sis1, tile_m, write_inverse, tid);
}

template <bool has_bias>
static void launch_moe_router_select_plan_impl(const float *   logits,
                                               const float *   bias,
                                               float *         weights,
                                               int32_t *       ids,
                                               int32_t *       ids_src1,
                                               int32_t *       ids_dst,
                                               int32_t *       expert_bounds,
                                               int32_t *       items,
                                               int32_t *       counts,
                                               int             n_tokens,
                                               int             n_experts,
                                               int             n_expert_used,
                                               int             nchannels_y,
                                               int             sis1,
                                               int             tile_m,
                                               bool            write_inverse,
                                               float           clamp_val,
                                               float           scale_val,
                                               topk_moe_config cfg,
                                               cudaStream_t    stream) {
#define MOE_PLAN_CASE(NE) \
    case NE: \
        moe_router_select_plan_kernel<NE, has_bias><<<1, MOE_PLAN_NT, 0, stream>>>( \
            logits, bias, weights, ids, ids_src1, ids_dst, expert_bounds, items, counts, \
            n_tokens, n_expert_used, nchannels_y, sis1, tile_m, write_inverse, clamp_val, scale_val, cfg); \
        break;
    switch (n_experts) {
        MOE_PLAN_CASE(1)
        MOE_PLAN_CASE(2)
        MOE_PLAN_CASE(4)
        MOE_PLAN_CASE(8)
        MOE_PLAN_CASE(16)
        MOE_PLAN_CASE(32)
        MOE_PLAN_CASE(64)
        MOE_PLAN_CASE(128)
        MOE_PLAN_CASE(256)
        MOE_PLAN_CASE(288)
        MOE_PLAN_CASE(512)
        default:
            GGML_ABORT("moe_router_select_plan: unsupported n_experts=%d", n_experts);
    }
#undef MOE_PLAN_CASE
}

void ggml_cuda_launch_moe_router_select_plan(const float *   logits,
                                             const float *   bias,
                                             float *         weights,
                                             int32_t *       ids,
                                             int32_t *       ids_src1,
                                             int32_t *       ids_dst,
                                             int32_t *       expert_bounds,
                                             int32_t *       items,
                                             int32_t *       counts,
                                             int             n_tokens,
                                             int             n_experts,
                                             int             n_expert_used,
                                             int             nchannels_y,
                                             int             sis1,
                                             int             tile_m,
                                             bool            write_inverse,
                                             float           clamp_val,
                                             float           scale_val,
                                             topk_moe_config cfg,
                                             cudaStream_t    stream) {
    GGML_ASSERT(n_tokens > 0 && n_tokens <= MOE_PLAN_MAX_TOKENS);
    GGML_ASSERT(n_experts > 0 && n_experts <= MOE_PLAN_MAX_EXPERTS);
    GGML_ASSERT(n_tokens * n_expert_used <= MOE_PLAN_MAX_PAIRS);
    GGML_ASSERT(!(cfg.with_norm && cfg.delayed_softmax));

    static std::atomic<int64_t> n_calls{0};
    if (n_calls.fetch_add(1) == 0) {
        GGML_LOG_INFO("ggml_cuda_moe_router_plan: fused atomic-free router+select+plan ran "
                      "(call 1, n_tokens=%d n_experts=%d k=%d tile_m=%d, %s)\n",
                      n_tokens, n_experts, n_expert_used, tile_m, moe_router_plan_build_marker);
    }

    if (bias != nullptr) {
        launch_moe_router_select_plan_impl<true>(
            logits, bias, weights, ids, ids_src1, ids_dst, expert_bounds, items, counts,
            n_tokens, n_experts, n_expert_used, nchannels_y, sis1, tile_m, write_inverse, clamp_val, scale_val, cfg, stream);
    } else {
        launch_moe_router_select_plan_impl<false>(
            logits, bias, weights, ids, ids_src1, ids_dst, expert_bounds, items, counts,
            n_tokens, n_experts, n_expert_used, nchannels_y, sis1, tile_m, write_inverse, clamp_val, scale_val, cfg, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_launch_moe_plan_only(const int32_t * ids,
                                    int32_t *       ids_src1,
                                    int32_t *       ids_dst,
                                    int32_t *       expert_bounds,
                                    int32_t *       items,
                                    int32_t *       counts,
                                    int             n_tokens,
                                    int             n_experts,
                                    int             n_expert_used,
                                    int             nchannels_y,
                                    int             si1,
                                    int             sis1,
                                    int             tile_m,
                                    bool            write_inverse,
                                    cudaStream_t    stream) {
    GGML_ASSERT(n_tokens > 0 && n_tokens <= MOE_PLAN_MAX_TOKENS);
    GGML_ASSERT(n_experts > 0 && n_experts <= MOE_PLAN_MAX_EXPERTS);
    GGML_ASSERT(n_tokens * n_expert_used <= MOE_PLAN_MAX_PAIRS);

    static std::atomic<int64_t> n_calls{0};
    if (n_calls.fetch_add(1) == 0) {
        GGML_LOG_INFO("ggml_cuda_moe_router_plan: standalone atomic-free small_plan ran "
                      "(call 1, n_tokens=%d n_experts=%d k=%d tile_m=%d)\n",
                      n_tokens, n_experts, n_expert_used, tile_m);
    }

    moe_plan_only_kernel<<<1, MOE_PLAN_NT, 0, stream>>>(
        ids, ids_src1, ids_dst, expert_bounds, items, counts,
        n_tokens, n_experts, n_expert_used, nchannels_y, si1, sis1, tile_m, write_inverse);
    CUDA_CHECK(cudaGetLastError());
}
