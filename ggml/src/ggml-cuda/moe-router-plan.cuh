#pragma once

#include "common.cuh"
#include "topk-moe.cuh"

#include <cstddef>
#include <cstdint>

// C26-SPLITK-DETERMINISTIC-PLAN-1 (#37b, intake-3204 / TensorFold#5684 / intake-3203):
// Atomic-free deterministic single-WG fused MoE router+select+plan and standalone plan kernels.
static constexpr int MOE_PLAN_MAX_TOKENS  = 32;
static constexpr int MOE_PLAN_MAX_PAIRS   = 1024;
static constexpr int MOE_PLAN_MAX_EXPERTS = 512;
static constexpr int MOE_PLAN_TILE_M      = 4;
static constexpr int MOE_PLAN_IDS_DST_PAD = 128; // covers MMQ J_best <= 128 tail slack

// Gated by GGML_HIP_MOE_ROUTER_PLAN (default OFF = 0 for clean A/B; =1 enables).
bool ggml_cuda_moe_router_plan_enabled();

// Returns true if n_experts is instantiated by moe_router_select_plan_kernel.
bool ggml_cuda_moe_router_plan_supports_experts(int n_experts);

// Computes 256-byte-aligned scratch offsets for [ids_dst, ids_src1, expert_bounds, items, counts].
size_t ggml_cuda_moe_plan_scratch_layout(int      n_tokens,
                                         int      n_experts,
                                         int      n_expert_used,
                                         size_t & off_ids_dst,
                                         size_t & off_ids_src1,
                                         size_t & off_exp_bounds,
                                         size_t & off_items,
                                         size_t & off_counts);

// Single-WG fused router+select+plan kernel (1 WG, 256 threads, 8,192 B LDS, atomic-free rank compaction).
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
                                             cudaStream_t    stream);

// Standalone atomic-free single-WG plan kernel from existing `ids` tensor (replaces n_experts-WG mm_ids_helper).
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
                                    cudaStream_t    stream);
