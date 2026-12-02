#pragma once

#include "common.cuh"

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
