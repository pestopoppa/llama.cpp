#pragma once
// EXL3-LB1c-Q4K-MFMA L1: gfx90a streaming int8 MFMA small-M (ne11 = 1..32) dense MUL_MAT for natural-layout Q4_K, Q5_K and
// IQ4_XS weights. OPT-IN: GGML_HIP_Q4_MF=1 (default 0: the stock MMVQ / MMQ routes are unchanged).
// GGML_HIP_Q4_MF_MIN / _MAX: M range, default 3..24 (M = 1, 2 stay on MMVQ, M = 25..32 on MMQ). Tests that should cover every M
// need GGML_HIP_Q4_MF_MIN=1 GGML_HIP_Q4_MF_MAX=32. GGML_HIP_Q4_MF_REPACK: packed-layout experiment. Design notes: mmq-q4-mf.cu.
#include "common.cuh"

// true if GGML_HIP_Q4_MF is on and (type, K, N, M) is covered (M within _MIN.._MAX); used to keep graph fusions off weights this path will take
bool ggml_cuda_q4_mf_covers(const ggml_tensor * src0, int64_t M, int cc);
bool ggml_cuda_q4_mf_eligible(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);
void ggml_cuda_mul_mat_q4_mf(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
