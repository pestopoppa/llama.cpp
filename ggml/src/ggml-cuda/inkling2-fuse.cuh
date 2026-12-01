#pragma once

// EVL-02 INK2-MI210-300TPS: Fused Inkling-2 / Inkling-2-Loop micro-kernels & GLU_SITU.
// Default ON; toggle dynamically via GGML_CUDA_INK2_FUSE=0|1 for bit-exact A/B rollback.

#include "common.cuh"
#include "inkling2-fuse-plan.h"

bool     ggml_cuda_ink2_fuse_enabled();
uint64_t ggml_cuda_ink2_fuse_n_calls();

// Build fusion plan (check_addresses=false in graph_optimize for #27301 add_alloc_dep,
// check_addresses=true in graph_compute for C7R buffer-lifetime guard).
void ggml_cuda_ink2_fuse_plan(const ggml_cgraph * cgraph, ggml_cuda_ink2_plan & plan, bool check_addresses);

// Launch the fused kernel(s) at the anchor node.
void ggml_cuda_ink2_fuse_run(ggml_backend_cuda_context & ctx, const ggml_cuda_ink2_anchor & an);
