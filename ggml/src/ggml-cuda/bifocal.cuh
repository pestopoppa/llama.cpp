#pragma once

// V15-BIFOCAL-GPU-RESIDENT: CUDA/HIP implementation of ggml-bifocal-ops.h.
// Only reachable through ggml_backend_reg_get_proc_address(reg, "ggml_backend_bifocal_get_ops").

#include "ggml-bifocal-ops.h"

const struct ggml_bifocal_ops * ggml_backend_cuda_bifocal_get_ops(void);
