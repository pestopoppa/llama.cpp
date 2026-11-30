#pragma once

// EXL3 (exllamav3 trellis, mul1 codebook) matrix executor for the CPU backend.
// Runs MUL_MAT / MUL_MAT_ID whose src0 is GGML_TYPE_EXL3_<K>; the per-tensor Hadamard
// vectors ride on the op as extra sources (MUL_MAT: src2 = svh, src3 = suh;
// MUL_MAT_ID: src3 = svh, src4 = suh). See EXL3-CPU-DESIGN.md at the repository root.

#include "ggml.h"
#include "ggml-backend.h"

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// Packed EXL3 per-dispatch config carried in op_params[GGML_EXL3_OP_PARAM_IDX]
// (op_params[0] holds GGML_PREC, op_params[1] holds GGML_HINT; 0 == legacy default:
//  n_halfwords = 16*bits, window = 16, codebook = ggml_exl3_codebook(w->type), has_svh = 1, band8-v1):
//   bits  0.. 7: codebook       (0 = mul1, 1 = mcg)
//   bits  8..15: window         (8..16; 14 for Sushi-3bpw, 16 default)
//   bits 16..23: n_halfwords    (even in [32, 64] or legacy 16*k in [16, 128]; 48 = k=3)
//   bit      24: GGML_EXL3_OP_FLAG_NO_SVH  (0 = svh present, 1 = out_scales == "none")
//   bit      25: GGML_EXL3_OP_FLAG_NATIVE  (0 = band8-v1, 1 = native-v1)
#define GGML_EXL3_OP_PARAM_IDX     2
#define GGML_EXL3_OP_FLAG_NO_SVH   (1u << 24)
#define GGML_EXL3_OP_FLAG_NATIVE   (1u << 25)

static inline int32_t ggml_exl3_pack_op_param(
        uint16_t n_halfwords, uint8_t window, uint8_t codebook,
        bool has_svh, bool layout_native) {
    const uint32_t packed =
        (((uint32_t) n_halfwords & 0xFFu) << 16) |
        (((uint32_t) window      & 0xFFu) <<  8) |
        (((uint32_t) codebook    & 0xFFu)      ) |
        (has_svh       ? 0u : GGML_EXL3_OP_FLAG_NO_SVH) |
        (layout_native ? GGML_EXL3_OP_FLAG_NATIVE : 0u);
    return (int32_t) packed;
}

struct ggml_compute_params;

GGML_BACKEND_API bool   ggml_cpu_exl3_supports(const struct ggml_tensor * op);
size_t ggml_cpu_exl3_work_size(const struct ggml_tensor * dst, int n_threads);
void   ggml_cpu_exl3_compute(const struct ggml_compute_params * params, struct ggml_tensor * dst);

// test hooks: active ISA tier name ("scalar", "vnni", "vbmi") and an override
// (also settable with env GGML_EXL3_ISA=scalar|vnni|vbmi, which can only lower the tier)
GGML_BACKEND_API const char * ggml_cpu_exl3_isa(void);
GGML_BACKEND_API void ggml_cpu_exl3_set_isa(const char * name);
// test hook: largest per-expert instance count still routed to the int8 GEMV path (default 8)
GGML_BACKEND_API void ggml_cpu_exl3_set_gemv_max_rows(int rows);
// test hook: GEMV split-K target unit count (default 64: ops with < 32 units split; env GGML_EXL3_SPLITK_TARGET); 1 disables
GGML_BACKEND_API void ggml_cpu_exl3_set_splitk_target(int target);

#ifdef __cplusplus
}
#endif
