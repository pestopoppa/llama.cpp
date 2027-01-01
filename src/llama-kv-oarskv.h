#pragma once

// V15-OARSKV-PACKED-2P5BIT-KV-1: host-side helpers for the OARSKV packed KV cache.
//
// Default OFF: nothing here runs unless --kv-oars-mask <path> (llama_context_params.kv_oars_mask) is set.
//
// Static masks come from a safetensors file with BOOL/U8 tensors named
//   <profile>.layer_<il>.mask   shape [n_kv_head, 256]   (1 = protected 4-bit key channel)
// e.g. post_rope.uniform.2.50.layer_3.mask. Codec and byte layout: ggml/src/ggml-oarskv.h.

#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#define LLAMA_OARSKV_HEAD_DIM 256
#define LLAMA_OARSKV_GROUP    32
#define LLAMA_OARSKV_ORDER_N  (2 + 2*LLAMA_OARSKV_HEAD_DIM)

struct llama_oarskv_layer_mask {
    uint32_t             n_head = 0;
    std::vector<uint8_t> prot;   // [n_head][256], 1 = protected (4-bit) channel
};

struct llama_oarskv_masks {
    std::string path;
    std::string profile;
    std::map<uint32_t, llama_oarskv_layer_mask> layers; // il -> mask
};

// construction-time config picked up by every llama_kv_cache built while a scope is active
struct llama_oarskv_config {
    std::string mask_path;
    std::string profile  = "post_rope.uniform.2.50";
    uint32_t    tail     = 128;  // exact FP16 tokens kept beyond the packed prefix (multiple of 32)
    uint32_t    n_ubatch = 512;  // largest ubatch written in one graph (sizes the FP16 ring)
};

struct llama_oarskv_config_scope {
    explicit llama_oarskv_config_scope(const llama_oarskv_config * cfg);
    ~llama_oarskv_config_scope();
    const llama_oarskv_config * prev;
};

const llama_oarskv_config * llama_oarskv_config_current();

// parse the safetensors header and load every "<profile>.layer_<il>.mask" tensor
LLAMA_API bool llama_oarskv_load_masks(const std::string & path, const std::string & profile,
                                       llama_oarskv_masks & out, std::string & err);

// per-head order table (OARSKV_ORDER_N int32): n_prot, head byte offset, slot->channel, channel->slot
LLAMA_API void llama_oarskv_build_order(const uint8_t * prot, int32_t head_offset, int32_t * ord);

// bytes of one packed key head for one 32-token group
LLAMA_API size_t llama_oarskv_k_head_bytes(uint32_t n_prot);

struct llama_oarskv_footprint {
    size_t packed_k = 0; // [group bytes] x n_groups
    size_t packed_v = 0; // [96 * n_head] x 32*n_groups
    size_t ring     = 0; // K + V FP16 ring rows
    size_t total() const { return packed_k + packed_v + ring; }
};

// n_prot: protected channels per head; ring rows = llama_oarskv_ring_rows(tail, n_ubatch)
LLAMA_API llama_oarskv_footprint llama_oarskv_layer_footprint(const std::vector<uint32_t> & n_prot,
                                                             uint32_t kv_size, uint32_t n_ring);

LLAMA_API uint32_t llama_oarskv_ring_rows(uint32_t tail, uint32_t n_ubatch);
