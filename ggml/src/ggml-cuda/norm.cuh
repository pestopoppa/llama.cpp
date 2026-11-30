#include "common.cuh"

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor);

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor);

// AK-RF-27B-TAIL-FUSE G1 (GGML_CUDA_AK_ADD_RMS_NORM=1, default off): ADD + RMS_NORM + MUL(weight) in one launch.
bool     ggml_cuda_ak_add_rms_norm_enabled();
bool     ggml_cuda_ak_add_rms_norm_supported(const ggml_tensor * add, const ggml_tensor * rms_norm, const ggml_tensor * mul);
void     ggml_cuda_op_ak_add_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * add, ggml_tensor * rms_norm,
                                            ggml_tensor * mul);
uint64_t ggml_cuda_ak_add_rms_norm_n_calls();

// C25-TAILFUSE3 (GGML_CUDA_AK_TF3_NORM_Q8MF=1, default off): fuse [ADD +] RMS_NORM + MUL(weight) -> q8mf_pre_i8
// into #31898 add_scratch act buffer + cooperative zeroing of up to 2 non-overlapping I8PC/V5I consumer dsts.
bool     ggml_cuda_ak_tf3_norm_q8mf_enabled();
void     ggml_cuda_op_ak_tf3_norm_q8mf_fused(ggml_backend_cuda_context & ctx, ggml_tensor * add, ggml_tensor * rms_norm,
                                             ggml_tensor * mul, char * act,
                                             float * z0, int64_t z0_s1, int z0_N,
                                             float * z1, int64_t z1_s1, int z1_N);

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
