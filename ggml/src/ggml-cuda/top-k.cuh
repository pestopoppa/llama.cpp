#include "common.cuh"

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// AK-ASM-H12: without CUB (HIP/MUSA) TOP_K was limited to ncols <= 1024 (bitonic in shared memory), so the
// Q38FN QSA indexer top-k over n_kv cells fell back to the CPU with a D2H/H2D round trip per QSA layer.
// A per-row radix select (after AITER topk_per_row) lifts the limit. GGML_CUDA_TOPK_RADIX=0 restores it.
bool ggml_cuda_top_k_radix_enabled();

// AK-GAP-1-IDSORT: multi-block small-k (k <= 16) top-k for wide rows, default ON since C17, GGML_HIP_TOPK_FAST=0 disables.
// Output sorted by value desc, ties by ascending index.
bool ggml_cuda_top_k_fast_enabled();

// C26-SPLITK-DETERMINISTIC-PLAN-1 (#37c) + DS41F d64k multi-CU wave64 LDS top-k:
// - GGML_HIP_TOPK_CAND (default ON, =0 disables): multi-block wave64 1024-bin LDS histogram + -INFINITY early-skip
//   for k > 16 (covers DS41F lid_top_k k=512 AND cand_topk k=2048 across 64-104 WGs/row when nrows <= 32).
// - ggml_cuda_cand_topk: wave64 LDS candidate top-K gather into packed [head[0]=count, head[1]=thresh_bin, idx[cap], val[cap]].
bool ggml_cuda_top_k_cand_enabled();

void ggml_cuda_cand_topk(ggml_cuda_pool & pool,
                         const float *    x,
                         int              n_vocab,
                         int              n_rows,
                         int              K,
                         int              cap,
                         int32_t *        out_packed,
                         cudaStream_t     stream,
                         float            softcap = 0.0f);
