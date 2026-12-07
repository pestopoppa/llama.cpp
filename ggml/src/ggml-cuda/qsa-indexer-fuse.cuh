#pragma once

#include "common.cuh"

// WAVE 33X (GGML_HIP_QSA_IDXFUSE_W33X: 0 = off (default), 1 = reduce, 2 = reduce + expand), see qsa-indexer-fuse-plan.h.
// Call at a UNARY node. Returns the number of extra nodes consumed, 0 if nothing was launched.
int ggml_cuda_try_qsa_indexer_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
