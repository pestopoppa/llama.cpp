#pragma once

#include "common.cuh"

#define CUDA_SET_ROWS_BLOCK_SIZE 256

void ggml_cuda_op_set_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_op_fwht_set_rows_q8_0(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * fwht_src,
    const ggml_tensor * set_rows_idx,
    ggml_tensor * set_rows_dst,
    int hadamard_n);

// WAVE 26B: up to GGML_CUDA_SET_ROWS_MULTI_MAX independent plain SET_ROWS (F32 src -> F32/F16/BF16, same
// src/idx/dst types) in one launch (blockIdx.y selects the tensor). Per-element math identical to k_set_rows.
#define GGML_CUDA_SET_ROWS_MULTI_MAX 3
bool ggml_cuda_set_rows_multi_supported(const ggml_tensor * a, const ggml_tensor * b);
bool ggml_cuda_op_set_rows_multi(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n);
