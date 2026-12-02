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
