#pragma once

#include "common.cuh"

bool ggml_cuda_shexp_w39_supported(const ggml_tensor * up, const ggml_tensor * gate,
    const ggml_tensor * glu, const ggml_tensor * down, int cc);
void ggml_cuda_shexp_w39(ggml_backend_cuda_context & ctx, const ggml_tensor * up,
    const ggml_tensor * gate, ggml_tensor * glu, ggml_tensor * down);

// Wave 40 Q4_K routed MoE, 2..8 tokens (GGML_HIP_Q4_MOE_W40, default 3, 0 = off). See q4k-moe-w40.cuh.
int  ggml_cuda_q4_moe_w40_mode();
void ggml_cuda_q4_moe_w40_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph);
bool ggml_cuda_q4_moe_w40_eligible(
    const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * ids, const ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion, int cc);
bool ggml_cuda_q4_moe_w40_try(
    ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * ids,
    ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion);
// Mode 3: routed Q4_K + shared Q8_0 expert in one launch.
bool ggml_cuda_q4_moe_w40_shexp_allows_t(int64_t n_tokens);
bool ggml_cuda_q4_moe_w40_shexp_try(ggml_backend_cuda_context & ctx, ggml_tensor * routed, ggml_tensor * shared, bool up);

// Q8-BW-HYBRID-M1-MF6: returns true when M==1 q8m1_gemv should dispatch ahead of Q8_MF
// (GGML_HIP_Q8_M1_BEFORE_MF=1 default ON unless GGML_HIP_Q8_M1_OPT=0; =0 restores C27-r4 order).
bool ggml_cuda_q8_m1_before_mf_enabled();

// Q8-BW-ROOFLINE-M1: returns true and executes fused-quantize full-coalesced M=1 Q8_0 GEMV (+ optional SwiGLU)
// when GGML_HIP_Q8_M1_OPT=1 (default ON) and the tensor/fusion shape is eligible on CDNA2 (gfx90a).
// Returns false (zero side effects) to fall through cleanly to incumbent quantize_q8_1 + mul_mat_vec_q.
bool ggml_cuda_q8_m1_opt_try(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const ggml_tensor * ids,
    ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion);

// WAVE 23C (GGML_HIP_Q8_M1_PAIR=1, default ON): fuse two adjacent small-N (N <= 512) natural-Q8_0 M==1
// MUL_MAT ops sharing the same F32 src1 into 1 launch (grid.y = 2; e.g. ssm_alpha+ssm_beta, attn_k+attn_v).
bool ggml_cuda_q8_m1_pair_supported(
    const ggml_tensor * mm0,
    const ggml_tensor * mm1,
    int cc);

bool ggml_cuda_q8_m1_pair_try(
    ggml_backend_cuda_context & ctx,
    ggml_tensor * mm0,
    ggml_tensor * mm1);

// WAVE 16A: non-launching twin of ggml_cuda_q8_m1_pair_try's gate (pair would fire on q8m1_gemv_pair).
bool ggml_cuda_q8_m1_pair_eligible(
    const ggml_backend_cuda_context & ctx,
    const ggml_tensor * mm0,
    const ggml_tensor * mm1);

// MMID-Q8-PAIR (GGML_HIP_MMID_Q8_PAIR, default ON): persistent wave64 Q8_0 MoE MUL_MAT_ID for n_tokens <= 16 ONLY
// (src1->ne[2] <= 16; n > 16 / prefill is never touched). n_tokens == 1 reads ids directly (zero compaction launch);
// n_tokens in [2, 16] reuses the graph-epoch-cached mmid_compact_pairs_kernel output (expert weights streamed once
// per pair of up to 4 tokens). Supports plain MUL_MAT_ID and fused gate+up+SwiGLU (no bias/scale/other GLU).
// Pure shape/type/fusion predicate (no side effects). Same predicate gates ggml_cuda_q8_moe_pair_try.
bool ggml_cuda_q8_moe_pair_fusion_eligible(
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const ggml_tensor * ids,
    const ggml_cuda_mm_fusion_args_host * fusion);

// Executes the kernel(s) and returns true, or returns false with zero side effects (caller falls back).
// `fusion` may be nullptr.
bool ggml_cuda_q8_moe_pair_try(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const ggml_tensor * ids,
    ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion);

// WAVE 26A (GGML_HIP_Q8_M1_PREQUANT=1, default ON): L2-hot pre-quantized {int32_t aq, float ad} activation cache
// shared by 1-wave64 zero-LDS Q8_0 MoE (q8_moe_m1_w64_preq / q8_moe_m1_hw16_w64_preq) and Q8_MF6 M=1 GEMVs.
bool ggml_cuda_q8_m1_preq_enabled();
// Inline decode MoE gate/up output prequantization (GGML_HIP_Q8_MOE_PREQ_EMIT, default ON).
bool ggml_cuda_q8_moe_preq_emit_enabled();
void ggml_cuda_q8_m1_preq_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);
// Claim the persistent L2-hot preq buffer for a fused producer (e.g. ak_add_rms_norm_mul / k_moe_red_shexp)
// that writes {aq, ad} inline at 0 extra launch cost. Requires nblk % 32 == 0 and n_vecs == 1.
bool ggml_cuda_q8_m1_preq_claim(
    ggml_backend_cuda_context & ctx,
    const void * dst_data,
    int nblk,
    int32_t ** out_aq,
    float ** out_ad);
bool ggml_cuda_q8_m1_preq_ensure(
    ggml_backend_cuda_context & ctx,
    const void * src_data,
    int nblk,
    int n_vecs,
    uint32_t vec_stride_bytes,
    const int32_t ** out_aq,
    const float ** out_ad,
    int * out_nblk_pad,
    bool allow_launch = true);

bool ggml_cuda_q8_moe_shexp9_enabled();
bool ggml_cuda_q8_moe_shexp9_try(ggml_backend_cuda_context & ctx,
    ggml_tensor * routed, ggml_tensor * shared, bool up);

// Wave 35C (GGML_HIP_MOE_SHEXP_T, default 3): same fusion for n_tokens = 2..8 (=1), 2..32 (=2) or 5..32 (=3); 0 = off.
// allows_t is the env policy alone; t_supported adds kernel availability. Never true for 1 token.
bool ggml_cuda_q8_moe_shexp_allows_t(int64_t n_tokens);
// The shared output stays ungated: sigmoid(gate) is applied per token by the existing downstream graph nodes.
bool ggml_cuda_q8_moe_shexp_t_supported(int64_t n_tokens);
bool ggml_cuda_q8_moe_shexp_t_try(ggml_backend_cuda_context & ctx,
    ggml_tensor * routed, ggml_tensor * shared, bool up);
