#include "common.cuh"

#define CUDA_ROPE_BLOCK_SIZE 256

void ggml_cuda_op_rope(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rope_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * set_rows);

// WAVE 25C (GGML_HIP_NORM_ROPE_FUSE=1): 1-wave64/head fused RMS_NORM(256) + MUL(w) + ROPE_MULTI (F32->F32).
bool ggml_cuda_op_rms_norm_mul_rope_multi_256(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * rms_norm_node,
    const ggml_tensor * mul_node,
    ggml_tensor * rope_node);
