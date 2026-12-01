#pragma once

// INK2-V3 (GGML_HIP_GRAPH_MMID_MAX_NE2, default 64; =16 reverts to V2):
// Host-testable HIP/CUDA graph compatibility gate for GGML_OP_MUL_MAT_ID.
//
// In ggml_cuda_mul_mat_id(), ONLY the CUBLAS_MMID fallback synchronizes the stream
// (cudaMemcpyAsync D2H + cudaStreamSynchronize to sort expert IDs on host).
// Both MMVQ_MMID (ne2 <= mmvq_mmid_max) and MMQ_MMID (ggml_cuda_should_use_mmq == true,
// using device-only mm_ids_helper + quantize_*_mmq_q8_1 + mul_mat_q + stream_k_fixup)
// execute 100% on-device with shape-deterministic grids and zero stream syncs, so they
// are safe to capture inside HIP/CUDA graphs up to GGML_HIP_GRAPH_MMID_MAX_NE2 (default 64,
// covering np=4 nmax=7 [B=32] and np=8 nmax=7 [B=64] without bloating prefill graphs).

#include "ggml.h"

#include <cstdlib>

namespace ggml_cuda_mmid_graph_detail {

static constexpr int k_default_hip_graph_mmid_max_ne2 = 64;
static constexpr int k_hard_max_hip_graph_mmid_max_ne2 = 128;

inline int parse_hip_graph_mmid_max_ne2_env(const char * e) {
    if (e == nullptr || e[0] == '\0') {
        return k_default_hip_graph_mmid_max_ne2;
    }
    const int v = std::atoi(e);
    if (v < 0) {
        return 0;
    }
    if (v > k_hard_max_hip_graph_mmid_max_ne2) {
        return k_hard_max_hip_graph_mmid_max_ne2;
    }
    return v;
}

inline int hip_graph_mmid_max_ne2() {
    return parse_hip_graph_mmid_max_ne2_env(std::getenv("GGML_HIP_GRAPH_MMID_MAX_NE2"));
}

inline bool mmid_is_graph_compatible(
        enum ggml_type src0_type,
        enum ggml_type src1_type,
        enum ggml_type dst_type,
        int64_t        ne2,
        int            mmvq_mmid_max,
        bool           mmq_supported,
        int            hip_graph_max_ne2) {
    if (!ggml_is_quantized(src0_type) || src1_type != GGML_TYPE_F32 || dst_type != GGML_TYPE_F32) {
        return false;
    }
    if (ne2 <= 0) {
        return false;
    }
    if (ne2 <= mmvq_mmid_max) {
        return true;
    }
    // MMQ_MMID executes 100% on-device (no host D2H/sync); allow up to hip_graph_max_ne2.
    return mmq_supported && ne2 <= hip_graph_max_ne2;
}

} // namespace ggml_cuda_mmid_graph_detail
