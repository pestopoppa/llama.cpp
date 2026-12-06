#pragma once

#include "common.cuh"

// WAVE 18B-FA (GGML_HIP_FA_SIGMOID_W18B, default 1): Qwen3.5/Qwen4 full-attn output gate handed from
// ggml_cuda_try_fuse (FLASH_ATTN_EXT -> RESHAPE -> [VIEW] -> CONT(gate) -> SIGMOID -> MUL) to the D == 256 split-KV
// combine, which then writes sigmoid(gate) * attn straight into the MUL output (+ Q8_1 out-proj preq). Host-only,
// per-thread; armed for exactly one FA node and only reported consumed when the fused combine was launched.
struct ggml_cuda_fa_sigmoid_epi {
    const ggml_tensor * fa        = nullptr; // FLASH_ATTN_EXT node the epilogue belongs to
    const float *       gate      = nullptr; // gate view base (view offset included), F32, nb[0] == 4
    float *             out       = nullptr; // MUL output, contiguous [D*H, T]
    int64_t             ne0       = 0;       // D
    int64_t             ne1       = 0;       // n_head
    int64_t             ne2       = 0;       // n_tokens
    int64_t             s1        = 0;       // gate head stride (floats)
    int64_t             s2        = 0;       // gate token stride (floats)
    bool                want_preq = false;   // same condition as WAVE 24B-2 (GGML_HIP_OUTPROJ_PREQ && n_tokens == 1)
    bool                consumed  = false;
};
inline thread_local ggml_cuda_fa_sigmoid_epi g_fa_sigmoid_epi;

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst);

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst);

// UP-FAROWS-HIP C13 side channel: upload the FA row list of `key` (proc "ggml_backend_fa_rows_set",
// ggml_backend_fa_rows_set_t in ggml.h). Synchronous; see fattn.cu.
bool ggml_cuda_fa_rows_set(int32_t key, const int32_t * rows, int64_t n_rows, int64_t n_slices);
