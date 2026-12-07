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

// WAVE 32I (GGML_HIP_ROPE_SETROWS_W32I=1 default, =0 disables): RMS_NORM(256) + MUL(w) + ROPE_MULTI [+ FWHT(256)] +
// SET_ROWS(K) [+ SET_ROWS(V)] in one launch, F16 or Q8_0 KV cache. fwht / set_rows_v may be null.
// Returns false (nothing launched) if unsupported.
bool ggml_cuda_op_norm_rope_set_rows_w32i(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * rms_norm_node,
    const ggml_tensor * mul_node,
    const ggml_tensor * rope_node,
    const ggml_tensor * fwht_node,
    ggml_tensor *       set_rows_k,
    ggml_tensor *       set_rows_v);
