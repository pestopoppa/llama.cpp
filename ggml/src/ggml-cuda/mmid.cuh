#pragma once

#include "common.cuh"
#include "mmid-compact-plan.h"

void ggml_cuda_launch_mm_ids_helper(
        const int32_t * ids, int32_t * ids_src1, int32_t * ids_dst, int32_t * expert_bounds,
        int n_experts, int n_tokens, int n_expert_used, int nchannels_y, int si1, int sis1, bool write_inverse, cudaStream_t stream, int nids_dst = 0);

// Called by the first warp of the expert-zero block after counting negative IDs.
static __device__ __forceinline__ void init_negative_mmid_maps(
        const int32_t * ids, int32_t * ids_src1, int32_t * ids_dst,
        const int nslots, const int nused, const int ids_stride, const bool inverse,
        const int nnegative, const int nids_dst) {
    constexpr int width = ggml_cuda_get_physical_warp_size();
    if (nnegative > 0) {
        int row = 0;
        for (int base = 0; base < nslots; base += width) {
            const int i = base + threadIdx.x;
            const bool negative = i < nslots && ids[(i/nused)*ids_stride + i%nused] < 0;
            const int prefix = warp_prefix_inclusive_sum<int, width>(int(negative));
            if (negative) {
                const int compact = row + prefix - 1;
                ids_dst[compact] = i;
                if (inverse) {
                    ids_src1[i] = compact;
                } else {
                    ids_src1[compact] = 0;
                }
            }
            row += __shfl_sync(0xffffffff, prefix, width - 1, width);
        }
    }
    for (int i = nslots + threadIdx.x; i < nids_dst; i += width) {
        ids_dst[i] = 0;
    }
}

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

// Q8-PAIR helper: obtains (and graph-epoch caches) the on-device compacted expert-pair list for `ids`
// (same cache keys as the compact WPR path in mmvq.cu, so gate/up/down nodes sharing one ids tensor
// run mmid_compact_pairs_kernel exactly once per graph epoch). `fallback` backs the transient buffer
// only when no persistent buffer exists (e.g. during graph capture). Returns false on invalid shapes.
bool ggml_cuda_mmid_compact_get_pairs(
        ggml_backend_cuda_context & ctx, const ggml_tensor * ids,
        int n_experts, int n_tokens, int n_expert_used, int ids_stride,
        ggml_cuda_pool_alloc<char> & fallback, cudaStream_t stream,
        const mmid_compact_pair ** pairs_out, const uint32_t ** n_pairs_out, int * max_pairs_out);
