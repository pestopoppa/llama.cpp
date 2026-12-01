#pragma once

#include "mmid-compact-plan.h"

void ggml_cuda_launch_mm_ids_helper(
        const int32_t * ids, int32_t * ids_src1, int32_t * ids_dst, int32_t * expert_bounds,
        int n_experts, int n_tokens, int n_expert_used, int nchannels_y, int si1, int sis1, bool write_inverse, cudaStream_t stream);

// INK2-V3 CDNA2 Expert-Grouped Packed-Tail Compact WPR MUL_MAT_ID (GGML_HIP_MMID_COMPACT_WPR)
struct ggml_backend_cuda_context;
struct ggml_cgraph;
struct ggml_cuda_mm_fusion_args_host;

int  ggml_cuda_mmid_compact_wpr_mode();
bool ggml_cuda_mmid_compact_wpr_enabled();
bool ggml_cuda_mmid_compact_wpr_applies(ggml_type type, int64_t ne00, int64_t n_experts, int64_t n_tokens, int cc);
int  ggml_cuda_mmid_compact_fuse_mode();
bool ggml_cuda_mmid_compact_fuse_enabled();
bool ggml_cuda_mmid_compact_wpr_fusion_applies(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion, int cc, int warp_size);
void ggml_cuda_mmid_compact_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);

void ggml_cuda_launch_mmid_compact_pairs(
        const int32_t * ids, mmid_compact_pair * pairs, uint32_t * n_pairs,
        int n_experts, int n_tokens, int n_expert_used, int ids_stride, int max_pairs,
        cudaStream_t stream);
