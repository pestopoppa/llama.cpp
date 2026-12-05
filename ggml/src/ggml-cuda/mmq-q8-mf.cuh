#pragma once
// DTREE-0-Q8MF-V2: gfx90a small-M (ne11 = 9..16 by default) Q8_0 x F32 MUL_MAT, LARGE weights only (> 6 MiB by default).
// OPT-IN: GGML_HIP_Q8_MF=1 (int8 v_mfma_i32_16x16x16i8) or =2 (f16 v_mfma_f32_32x32x8f16, in-register Q8_0 dequant);
// V3 (DTREE-0-Q8MF-V3, 2 WGs/CU, 3 register stages): =3 (int8 16x16x16i8) or =4 (f16 16x16x16f16, in-register dequant);
// V5 (DTREE-0-Q8MF-V5): =6, packed (GGML_HIP_Q8_MF_INPLACE) weights only, 4 WGs/CU half-tile units, atomic split-tile tail;
// natural-layout weights run V3 MF=3. 2 register stages; GGML_HIP_Q8_MF_SLC=1 nontemporal loads.
// default off -> wvsk / skinny / C6 route unchanged. Design note + roofline accounting: mmq-q8-mf.cu.
#include "common.cuh"

bool ggml_cuda_q8_mf_eligible(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);
void ggml_cuda_mul_mat_q8_mf(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// DTREE-0-Q8MF-REPACK-INPLACE (GGML_HIP_Q8_MF_INPLACE=1 weights / =2 any buffer; needs GGML_HIP_Q8_MF=3|4|6): in-place
// load-time stage-contiguous repack of Q8_0 weights; design + consumer list in mmq-q8-mf.cu.
struct ggml_cuda_q8ip_subst {
    ggml_tensor                copy[GGML_MAX_SRC];
    ggml_tensor *              orig[GGML_MAX_SRC] = {};
    ggml_cuda_pool_alloc<char> buf[GGML_MAX_SRC];
};
bool ggml_cuda_q8ip_any();
bool ggml_cuda_q8ip_is_packed(const ggml_tensor * t);   // either in-place layout
bool ggml_cuda_q8ip_is_stage(const ggml_tensor * t);    // V5I stage layout (MF / MMQ / packed-convert readers)
bool ggml_cuda_q8ip_is_q8wp(const ggml_tensor * t);     // Q8W8 design 5 q8wp layout (GGML_HIP_Q8W8_INPLACE)
bool ggml_cuda_q8ip_want(const ggml_tensor * t, bool weights_buffer);
void ggml_cuda_q8ip_before_write(ggml_tensor * t, size_t offset, size_t size, cudaStream_t stream);
void ggml_cuda_q8ip_after_write(ggml_tensor * t, size_t offset, size_t size, bool weights_buffer, cudaStream_t stream);
void ggml_cuda_q8ip_forget_range(const void * base, size_t size);
bool ggml_cuda_q8ip_get(const ggml_tensor * t, void * data, size_t offset, size_t size);
bool ggml_cuda_q8ip_mmq_handles(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);
bool ggml_cuda_q8ip_blas_handles(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);
bool ggml_cuda_q8ip_mf_handles(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);
#if defined(GGML_USE_HIP)
bool ggml_cuda_q8pc_is_registered_base(const ggml_tensor * t);
void ggml_cuda_q8pc_convert_f16(const void * packed, half * natural_f16, int64_t rows, int64_t k, cudaStream_t stream);
#endif
void ggml_cuda_q8ip_substitute(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_q8ip_subst & s);
void ggml_cuda_q8ip_restore(ggml_tensor * dst, ggml_cuda_q8ip_subst & s);
void ggml_cuda_q8ip_prepare_graph(const ggml_cgraph * cgraph, cudaStream_t stream);

// AK-RF-27B-TAIL-FUSE-2 G2 (GGML_CUDA_AK_TF2_G2=1): GLU(SWIGLU, a, b) -> MUL_MAT(packed Q8_0) with the SwiGLU in the pre-pass
bool ggml_cuda_q8_mf6_glu_supported(const ggml_tensor * glu, const ggml_tensor * mm);
void ggml_cuda_q8_mf6_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * glu, ggml_tensor * mm);

// WAVE 12B (GGML_HIP_Q8_MF6_GLU_M1=1): zero-split-K fused stage-packed Q8_0 gate+up+SwiGLU for M == 1
bool ggml_cuda_q8_mf6_gate_up_glu_supported(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu);
void ggml_cuda_q8_mf6_gate_up_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * w_up, const ggml_tensor * w_gate,
                                  const ggml_tensor * src1, ggml_tensor * dst);

// WAVE 16A: packed GEMV + natural sibling pair; strictly one token.
bool ggml_cuda_q8mf_triple_w16a_supported(const ggml_tensor * main, const ggml_tensor * mm1,
                                         const ggml_tensor * mm2, int cc, bool extension = false);
bool ggml_cuda_q8mf_triple_w16a_try(ggml_backend_cuda_context & ctx, ggml_tensor * main,
                                   ggml_tensor * mm1, ggml_tensor * mm2, bool extension = false);

bool ggml_cuda_q8mf_bf16_w16b_supported(const ggml_tensor * main, const ggml_tensor * small, int cc);
bool ggml_cuda_q8mf_bf16_w16b_try(ggml_backend_cuda_context & ctx, ggml_tensor * main, ggml_tensor * small);

// WAVE 17A: two packed + optional natural pair (or merged BF16 rows), T == 1 only.
bool ggml_cuda_q8mf_quad_w17a_supported(const ggml_tensor * a, const ggml_tensor * b,
                                      const ggml_tensor * c, const ggml_tensor * d, int cc);
bool ggml_cuda_q8mf_quad_w17a_try(ggml_backend_cuda_context & ctx, ggml_tensor * a,
                                ggml_tensor * b, ggml_tensor * c, ggml_tensor * d);
