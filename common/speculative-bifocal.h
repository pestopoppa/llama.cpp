#pragma once

#include "common.h"
#include "ggml-bifocal-ops.h"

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

struct common_bifocal_anchor_residual {
    int near_window, far_slots, refresh_stride, n_kv_heads, group, head_dim, target_layer, hidden;
    float attention_scale;
    std::vector<float> k_adapter, res_out;

    int version = 1;
    float res_norm_eps = 1e-6f;
    std::vector<float> alpha_gate, slot_gate;

    ggml_bifocal_gpu_config gpu_config(int n_seq_max) const;
    static common_bifocal_anchor_residual load_gguf(const std::string & path);

    struct slot_cache {
        int refresh = -1;
        int length = 0;
        std::vector<float> k, v;
    };

    std::vector<int> select_slots(const float * recent, const float * keys, int refresh) const;
    bool prepare_slots(llama_context * ctx, llama_seq_id seq, int length, int block_len,
                       slot_cache & cache, float * out_rows) const;
    void apply_residual_slots(const float * q, const float * near_k, int n_near, const float * far_k,
                              const float * far_v, int n_far, int block_len, float * out_rows) const;

    // One sequence, contiguous [tokens, heads, head_dim] inputs and [tokens, hidden] output.
    void apply_residual(const float * q, int n_tokens, const float * near_k, int n_near,
                        const float * far_k, const float * far_v, int n_far, float * out_hidden) const;
};
