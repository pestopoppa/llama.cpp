#pragma once

#if defined(GGML_USE_HIP)
#include "ggml.h"
#include <hip/hip_runtime_api.h>

struct ggml_hip_blood_kv_span {
    const void * keys;
    const void * values;
    uint32_t rows;
};

struct ggml_hip_blood_kv_agent {
    const float * query;
    float * output;
    ggml_hip_blood_kv_span suffix;
};

struct ggml_hip_blood_kv_group {
    ggml_hip_blood_kv_span prefix;
    ggml_hip_blood_kv_agent agents[8];
    uint32_t count;
};

// Each device descriptor represents one head and 1..8 agents. Every KV span
// uses dense, naturally aligned rows of kv_type. Q and output are dense FP32.
// The caller supplies finite inputs, pretruncated causal spans with a common
// prefix, and disjoint outputs that do not overlap any inputs or descriptors.
// The descriptor array and its buffers must remain live until stream completion.
// gcn_arch is the architecture string of the device owning stream.
// hipErrorNotSupported leaves dispatch to the caller.
hipError_t ggml_hip_blood_shared_kv(
        const ggml_hip_blood_kv_group * groups, uint32_t group_count, ggml_type kv_type,
        int head_dim, const char * gcn_arch, hipStream_t stream);
#endif
