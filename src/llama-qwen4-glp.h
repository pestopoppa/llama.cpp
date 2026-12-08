#pragma once

// BOUNDED-GLP-PROTOTYPE: default-off rank-1 projection on the qwen4exp post-layer HC state
//   x_out = x - alpha * dot(x, u_l) * u_l      (one dot over all hc streams, d[s*n_embd + j])
//
//   LLAMA_QWEN4_GLP_ALPHA       finite float; unset or 0 => off, no graph nodes
//   LLAMA_QWEN4_GLP_SYNTH_SEED  uint64; synthetic directions for trunk layers 1..n_layer-1
//   LLAMA_QWEN4_GLP_VEC_FILE    alternative to the seed (setting both is an error)
//   LLAMA_QWEN4_GLP_VEC_SHA256  required with VEC_FILE: SHA-256 of the whole file
//
// vector file, little-endian: "Q4GLPV01", u32 dim, u32 count, count x { u32 layer, f32[dim] }
//
// Env is read once per process. Saved sessions / prompt caches are NOT keyed by these settings.

#include "ggml.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

struct llama_qwen4_glp_config {
    float       alpha = 0.0f; // 0 => off
    uint64_t    seed  = 0;
    std::string vec_file;     // empty => synthetic
    std::string vec_sha256;

    bool active() const { return alpha != 0.0f; }
};

// all of these throw std::runtime_error on invalid input (fail closed, never renormalize)
llama_qwen4_glp_config llama_qwen4_glp_config_from_env();

const llama_qwen4_glp_config & llama_qwen4_glp_get_config(); // cached

std::vector<float> llama_qwen4_glp_synth_dir(uint64_t seed, uint32_t layer, int64_t dim);

std::map<uint32_t, std::vector<float>> llama_qwen4_glp_load(
        const std::string & path, const std::string & sha256_hex, int64_t dim, uint32_t n_layer);

std::string llama_qwen4_glp_sha256_hex(const void * data, size_t size);

// x: F32 contiguous [n_embd, hc, n_tokens], u: F32 [n_embd*hc]. returns x itself when alpha == 0
ggml_tensor * llama_qwen4_glp_project(ggml_context * ctx, ggml_tensor * x, ggml_tensor * u, float alpha);
