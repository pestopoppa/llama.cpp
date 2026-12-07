#pragma once

#include "common.cuh"

// WAVE 33X (GGML_HIP_QSA_IDXFUSE_W33X: 0 = off (default), 1 = reduce, 2 = reduce + expand), see qsa-indexer-fuse-plan.h.
// Call at a UNARY node. Returns the number of extra nodes consumed, 0 if nothing was launched.
int ggml_cuda_try_qsa_indexer_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// WAVE 34C (GGML_HIP_QSA_W34C: 0 = off (default), 1 = quad top-k, 2 = and fused with the 33X expand), see top-k.cu.
// fused: p.scratch holds the block scores, p.topk and p.quads are set (ggml_qsa_idxfuse_match_topk)
struct ggml_qsa_idxfuse_plan;
int  ggml_cuda_top_k_w34c_mode();
void ggml_cuda_top_k_w34c_fused(const ggml_qsa_idxfuse_plan & p, cudaStream_t stream);
