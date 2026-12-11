#include "common.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// dst = scale*sigmoid(x) + bias. x and dst are contiguous F32, either at the same address or disjoint.
void ggml_cuda_dsv4_hc_gate(ggml_backend_cuda_context & ctx, const ggml_tensor * x, ggml_tensor * dst, float scale, float bias);
