// [W13-B] Fused Q38FN GDN front end:
//   SSM_CONV -> SILU -> VIEW(q) -> L2_NORM(q) -> VIEW(k) -> L2_NORM(k)
// in ONE thread-team pass (6 nodes, 5 barriers elided per layer).
// Kill-switch: GGML_CPU_GDN_CONV_L2_FUSE=0 (default ON); GGML_CPU_GDN_CONV_L2_FUSE_VERBOSE=1 logs once.
#pragma once

#include "ggml-cpu-impl.h"
#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

// Returns 5 (nodes node_n+1..node_n+5 were consumed too) when the pattern at node_n matched and was
// computed by this thread's share, 0 when not applicable (caller then runs node_n normally).
// The decision is a pure function of the graph, so every thread of the team agrees.
GGML_BACKEND_API int ggml_cpu_try_fuse_gdn_conv_l2(
        const struct ggml_compute_params * params,
        const struct ggml_cgraph * cgraph,
        int node_n,
        int use_conv,
        int use_silu,
        int use_vq,
        int use_vk);

// Single-threaded setup/teardown; GGML_CPU_GDN_CONV_2SRC=0 disables CONCAT/tail elision.
GGML_BACKEND_API void ggml_cpu_gdn_conv_2src_setup(struct ggml_cgraph * graph, int enable);

// Test/runtime override of the env switch (1 on, 0 off, <0 re-read env).
GGML_BACKEND_API void ggml_cpu_set_gdn_conv_l2_fuse(int on);

#ifdef __cplusplus
}
#endif
