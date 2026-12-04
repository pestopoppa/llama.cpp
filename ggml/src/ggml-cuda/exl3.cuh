#pragma once

#include "common.cuh"

bool ggml_cuda_exl3_supports(const ggml_tensor * op, int device);
void ggml_cuda_exl3_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
