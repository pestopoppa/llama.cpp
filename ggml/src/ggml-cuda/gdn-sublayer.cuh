#pragma once

// C26-GDN-SUBLAYER (Arm 1 of C26-GDN-SUBLAYER-AND-MFMA-SMOKE, INF-48):
// Single-launch 10-op GDN decode/verify sub-layer fusion for MI210 (gfx90a).
// Default OFF; enable via GGML_HIP_GDN_SUBLAYER=1 (read dynamically per call for clean ABBA / in-process parity).

#include "common.cuh"
#include "gdn-sublayer-plan.h"

bool     ggml_cuda_gdn_sublayer_enabled();
uint64_t ggml_cuda_gdn_sublayer_n_calls();

// Pre-allocate & zero-init persistent self-resetting atomicInc ticket + RMSNorm partial scratch
// OUTSIDE HIP graph capture (must be called in ggml_backend_cuda_graph_compute before cudaStreamBeginCapture).
void ggml_cuda_gdn_sublayer_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);

// Plan sub-layer fusions for graph_optimize (check_addresses=false, registers add_alloc_dep) or
// graph_compute (check_addresses=true, runs C7R buffer-lifetime guard).
void ggml_cuda_gdn_sublayer_build_plan(const ggml_cgraph * cgraph, ggml_cuda_gdn_sublayer_plan & plan, bool check_addresses);

// Launch the single fused sub-layer kernel at the anchor node.
void ggml_cuda_gdn_sublayer_run(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_sublayer_anchor & an);
