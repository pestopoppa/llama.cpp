#pragma once

#if defined(GGML_USE_HIP)
#include "ggml.h"
#include <hip/hip_runtime_api.h>

// The caller certifies token independence and supplies resident tensors and
// their dependency-ordered stream. False means to keep the original dispatch
// and its ordering, including recurrent state, cache writes and aliases.
bool ggml_hip_utility_2d_eligible(const ggml_tensor * dst, bool independent_tokens);

// hipErrorNotSupported means the caller must keep the original dispatch.
// gcn_arch is the architecture string of the device owning stream.
hipError_t ggml_hip_utility_2d_coalesce(
        ggml_tensor * dst, bool independent_tokens, const char * gcn_arch, hipStream_t stream);
#endif
