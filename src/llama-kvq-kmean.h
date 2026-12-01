#pragma once

// KVQ-KMEAN-STATIC-SUB-1 (C27-r6 Stage-4 Wave 8):
// Strictly opt-in (default OFF, zero overhead when unset) static per-channel post-RoPE
// K-mean subtraction before KV cache quantization (Q4_0 / Q8_0).
//
// Mathematical identity (zero-cost softmax shift invariance):
//   For a fixed query Q_i and per-channel static mean mu_h depending only on
//   (layer, kv_head, channel) — NOT on key position j — every key logit shifts by the
//   same additive constant -(Q_i . mu_h) / sqrt(d) across all key positions j = 0..T-1:
//     softmax((Q_i . (K_j - mu_h)) / sqrt(d)) == softmax((Q_i . K_j) / sqrt(d))
//   EXACTLY in FP32 with ZERO runtime logit bias correction, PROVIDED:
//     1) logit_softcap == 0.0f  (no nonlinear tanh before softmax), AND
//     2) attn_sinks == nullptr  (no uncentered learned sink logit mixed into softmax).
//   Under K Hadamard rotation H (orthogonal, H^T H = I), centering BEFORE H preserves
//   (H Q_i) . (H (K_j - mu_h)) = Q_i . (K_j - mu_h), so both V-only rotation
//   (LLAMA_ATTN_ROT_K=0 LLAMA_ATTN_ROT_V=1) and K+V rotation remain exact.
//
// Environment variable:
//   LLAMA_KVQ_KMEAN_FILE=<path>   Path to binary .kmean file (default unset/empty = OFF).
//
// Binary .kmean file format (little-endian):
//   bytes [0..7]   : magic = "KMEAN001" (8 ASCII bytes, no NUL)
//   bytes [8..11]  : uint32 n_layer
//   bytes [12..15] : uint32 n_head_kv
//   bytes [16..19] : uint32 head_dim
//   bytes [20..]   : contiguous float32[n_layer][n_head_kv][head_dim] (C row-major order)
//                    element (il, h, d) at index ((il * n_head_kv) + h) * head_dim + d,
//                    matching ggml tensor [head_dim, n_head_kv] directly without transpose.
//
// Python emitter snippet (for kvq_kmean_sim.py / 64-prompt dump):
//   import struct, numpy as np
//   # mu: float32 array of shape (n_layer, n_head_kv, head_dim); all-zero for non-full-attn layers
//   with open(out_path, "wb") as f:
//       f.write(struct.pack("<8sIII", b"KMEAN001", *mu.shape))
//       f.write(np.ascontiguousarray(mu, dtype="<f4").tobytes())

#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#define LLAMA_KVQ_KMEAN_MAGIC          "KMEAN001"
#define LLAMA_KVQ_KMEAN_MAGIC_LEN      8u
#define LLAMA_KVQ_KMEAN_HEADER_BYTES   20u
#define LLAMA_KVQ_KMEAN_WAVE8_MARKER   "c27r6-wave8: KVQ-KMEAN-STATIC-SUB-1"

struct llama_kvq_kmean_table {
    uint32_t           n_layer   = 0;
    uint32_t           n_head_kv = 0;
    uint32_t           head_dim  = 0;
    std::vector<float> data;
    std::string        source_path;

    size_t layer_elems() const {
        return (size_t) n_head_kv * (size_t) head_dim;
    }

    const float * layer_data(uint32_t il) const {
        if (il >= n_layer || data.empty()) {
            return nullptr;
        }
        return data.data() + (size_t) il * layer_elems();
    }

    bool layer_has_nonzero(uint32_t il) const;
};

// Returns nullptr if env_val is unset or empty (strict zero-overhead OFF).
LLAMA_API const char * llama_kvq_kmean_env_path(const char * env_val);

// Load and validate a "KMEAN001" binary file (magic, exact byte size, finite float32 values).
LLAMA_API bool llama_kvq_kmean_load_file(
        const char * path,
        llama_kvq_kmean_table & out,
        std::string & err);

// Save a "KMEAN001" binary file (helper for tests & calibration tools).
LLAMA_API bool llama_kvq_kmean_save_file(
        const char * path,
        uint32_t n_layer,
        uint32_t n_head_kv,
        uint32_t head_dim,
        const float * data,
        std::string & err);

// Validate loaded table dimensions strictly against model full-attention KV layers.
// Accepts tbl.n_layer == model_n_layer or tbl.n_layer == model_n_layer_all (for MTP models).
LLAMA_API bool llama_kvq_kmean_validate_model(
        const llama_kvq_kmean_table & tbl,
        uint32_t model_n_layer,
        uint32_t model_n_layer_all,
        const std::vector<uint32_t> & full_attn_layers,
        const std::vector<uint32_t> & full_attn_n_head_kv,
        const std::vector<uint32_t> & full_attn_head_dim,
        std::string & err);

// Exact per-layer safety gate: requires full-attention non-MLA layer, softcap == 0,
// sinks == none, and non-zero mu[il] norm.
LLAMA_API bool llama_kvq_kmean_layer_eligible(
        bool is_full_attn,
        bool is_mla,
        float eff_logit_softcap,
        bool has_sinks,
        bool layer_nonzero);
