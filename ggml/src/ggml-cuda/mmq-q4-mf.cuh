#pragma once
// EXL3-LB1c-Q4K-MFMA L1: gfx90a streaming int8 MFMA small-M (ne11 = 1..32) dense MUL_MAT for natural-layout Q4_K, Q5_K and
// IQ4_XS weights. OPT-IN: GGML_HIP_Q4_MF=1 (default 0: the stock MMVQ / MMQ routes are unchanged).
// GGML_HIP_Q4_MF_MIN / _MAX: M range, default 3..32 (M = 1, 2 stay on MMVQ). Tests that should cover every M need
// GGML_HIP_Q4_MF_MIN=1. GGML_HIP_Q4_MF_REPACK: packed-layout experiment. Design notes: mmq-q4-mf.cu.
#include "common.cuh"

// true if GGML_HIP_Q4_MF is on and this MUL_MAT is covered (type, shapes, M within _MIN.._MAX). src1 may be a GLU that will be fused.
bool ggml_cuda_q4_mf_eligible(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);
// two MUL_MATs with the same src1 that can share one activation pre-pass (the caller checks that they are adjacent nodes)
bool ggml_cuda_q4_mf_pair_eligible(const ggml_tensor * mm0, const ggml_tensor * mm1, int cc);
// dst = dst->src[0] * src1 and, if dst2 is set, dst2 = dst2->src[0] * src1. fuse_glu: src1 is a GLU node that has not been computed
void ggml_cuda_mul_mat_q4_mf(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_tensor * dst, ggml_tensor * dst2 = nullptr,
                             bool fuse_glu = false);
