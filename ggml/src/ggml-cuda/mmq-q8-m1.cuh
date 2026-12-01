#pragma once

#include "common.cuh"

// Q8-BW-HYBRID-M1-MF6: returns true when M==1 q8m1_gemv should dispatch ahead of Q8_MF
// (GGML_HIP_Q8_M1_BEFORE_MF=1 default ON unless GGML_HIP_Q8_M1_OPT=0; =0 restores C27-r4 order).
bool ggml_cuda_q8_m1_before_mf_enabled();

// Q8-BW-ROOFLINE-M1: returns true and executes fused-quantize full-coalesced M=1 Q8_0 GEMV (+ optional SwiGLU)
// when GGML_HIP_Q8_M1_OPT=1 (default ON) and the tensor/fusion shape is eligible on CDNA2 (gfx90a).
// Returns false (zero side effects) to fall through cleanly to incumbent quantize_q8_1 + mul_mat_vec_q.
bool ggml_cuda_q8_m1_opt_try(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const ggml_tensor * ids,
    ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion);
