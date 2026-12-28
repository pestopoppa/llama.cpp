#pragma once

// COLAB-DSPRUCE-CORRECTION-HEAD-PILOT-1: opt-in (LLAMA_DSPRUCE_HEAD=<gguf>, default OFF) shortlist-restricted serial
// correction head on top of the DFlash2 selector. Standard ggml ops only (no new backend kernels).

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <string>
#include <vector>

struct llama_dspruce_host {            // parsed GGUF, host memory
    std::string path;
    int64_t M = 0, R = 0, H2 = 0;      // shortlist, rank, 2*n_embd
    uint32_t teacher_bins = 0;
    ggml_type w_in_type  = GGML_TYPE_F32;
    ggml_type w_out_type = GGML_TYPE_F32;
    std::vector<uint8_t> w_in, w_out;  // raw tensor payload
    std::vector<float>   gate, b_in;
};

struct llama_dspruce_head {            // backend copy
    int64_t M = 0, R = 0, H = 0;
    ggml_tensor * w_in = nullptr, * b_in = nullptr, * w_out = nullptr, * gate_sig = nullptr, * one_minus_gate = nullptr;
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
};

// Non-aborting loader/validator. n_embd == 0 skips the hidden-size check. nullptr + err on any mismatch.
LLAMA_API const llama_dspruce_host * llama_dspruce_load_host(const char * path, int64_t n_embd, std::string & err);
// Fail-closed (GGML_ABORT) cached per (path, buft). nullptr only when the lever is off.
LLAMA_API const llama_dspruce_head * llama_dspruce_head_get(ggml_backend_buffer_type_t buft, int64_t n_embd);
// Upload a validated host head into buft (uncached; caller owns, see llama_dspruce_head_free).
LLAMA_API llama_dspruce_head * llama_dspruce_head_create(const llama_dspruce_host & h, ggml_backend_buffer_type_t buft);
LLAMA_API void llama_dspruce_head_free(llama_dspruce_head * h);

// delta[j] = W_out s_j, s_j = g*s_{j-1} + (1-g)*z_j, z_j = tanh(W_in [feat_j; pred_j] + b). All inputs F32 [H, n_blocks].
LLAMA_API std::vector<ggml_tensor *> llama_dspruce_build_deltas(ggml_context * ctx, const llama_dspruce_head & h,
        const std::vector<ggml_tensor *> & feat, const std::vector<ggml_tensor *> & pred_emb);
