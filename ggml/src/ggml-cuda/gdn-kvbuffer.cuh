#pragma once

#include <hip/hip_runtime_api.h>
#include <cstdint>
#include <vector>

// One sequence, one layer. Device tensors are token-major, with 128 floats per head.
// The caller owns the arena and orders operations on the same stream.
struct gdn_kvb_input {
    const float * q;
    const float * k;
    const float * v;
    const float * g;
    const float * beta;
};

struct gdn_kvb_slot {
    float * base;
    int hk, hv, m, width;
    bool fp16;
    int len = 0, pending = 0;

    // FP32 S followed by token records [FP32 log alpha | k | u], in S2 checkpoint order.
    size_t bytes(int factors) const {
        return size_t(hv)*128*128*4 + factors*(hv*4 + (hk + hv)*128*(fp16 ? 2 : 4));
    }
    size_t capacity_bytes() const { return bytes(m - 1 + width); }

    // Blocking checkpoints. FP32 uses the S2 v2 wire format.
    hipError_t save(std::vector<uint8_t> & blob, hipStream_t stream = nullptr) const;
    hipError_t load(const std::vector<uint8_t> & blob, hipStream_t stream = nullptr);
    hipError_t verify(gdn_kvb_input in, int n, float * out, hipStream_t stream = nullptr);
    hipError_t accept(int n);
    hipError_t fold(hipStream_t stream = nullptr);
};

// Benchmark reference. The caller supplies n full snapshot planes after the live state.
hipError_t gdn_kvb_scan(float * state, int hk, int hv, gdn_kvb_input in, int n, float * out, hipStream_t stream = nullptr);
