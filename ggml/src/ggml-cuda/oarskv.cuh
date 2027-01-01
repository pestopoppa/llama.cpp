#pragma once

#include "common.cuh"

// GGML_OP_OARSKV: pack / read / restore of the OARSKV 2.5-bit packed KV cache (ggml/src/ggml-oarskv.h)
void ggml_cuda_op_oarskv(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_oarskv_supported(const ggml_tensor * op);
