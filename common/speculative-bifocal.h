#pragma once

#include "common.h"

#include <vector>

// CPU reference for one sequence and draft layer. Target data is borrowed from
// one QSA layer. All tensor inputs are contiguous host F32, positions zero-based.
struct common_bifocal {
    common_bifocal(common_params_bifocal params, int head_dim, int n_kv_heads, double rope_base);

    // Commit one [head_dim, n_kv_heads] row. All cached keys already have NeoX RoPE.
    void append(const float * k, const float * v);
    void reset();
    // Returns the first position to replay through append() if old rows were evicted.
    int32_t rollback(int32_t end);

    // Head-summed target mass [position, committed query], oldest query first.
    // Returns true only on refresh. Cache hits do not access mass.
    bool select(int64_t step, const ggml_tensor * mass);
    const std::vector<int32_t> & slots() const { return ranked; }

    // Pre-RoPE query [head_dim, n_heads], target K/V [head_dim, n_kv_heads, position].
    // Output has the query shape. Returns joint softmax mass on far slots per head.
    std::vector<float> attend(const ggml_tensor * q, const ggml_tensor * target_k,
                              const ggml_tensor * target_v, ggml_tensor * out) const;

    // BIFOCAL-ANCHOR: row-major draft-to-target query projection, shared by heads.
    std::vector<float> anchor;

private:
    common_params_bifocal params;
    int dim;
    int heads;
    size_t width;
    int32_t past = 0;
    int32_t replay_end = 0;
    int64_t last_refresh = -1;
    std::vector<double> freq;
    std::vector<float> keys, values;
    std::vector<int32_t> ranked, chronological;

    void rotate(const float * src, float * dst, int32_t delta) const;
};
