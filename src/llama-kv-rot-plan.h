#pragma once
// Monitor M4 (KVQ-ROT-SPLIT-KV-1): independent K / V Hadamard KV-cache rotation switches
// with 100% backwards-compatible LLAMA_ATTN_ROT_DISABLE=1 precedence.
//
// Env contract:
//   - LLAMA_ATTN_ROT_DISABLE: if non-zero ("1"), disables BOTH K and V rotation (strict
//     precedence over LLAMA_ATTN_ROT_K / LLAMA_ATTN_ROT_V; preserves DSA indexer invariant).
//   - LLAMA_ATTN_ROT_K:       default 1 (when unset/empty); "0" disables K rotation only.
//   - LLAMA_ATTN_ROT_V:       default 1 (when unset/empty); "0" disables V rotation only.

#include <cstdlib>

static constexpr const char * LLAMA_ATTN_ROT_SPLIT_KV_MARKER =
    "LLAMA_ATTN_ROT_SPLIT_KV_V1: independent LLAMA_ATTN_ROT_K / LLAMA_ATTN_ROT_V with LLAMA_ATTN_ROT_DISABLE precedence (M4)";

struct llama_attn_rot_decision {
    bool disable_all = false;
    bool allow_k_env = true;
    bool allow_v_env = true;
    bool attn_rot_k  = false;
    bool attn_rot_v  = false;
};

static inline bool llama_attn_rot_parse_env_bool(const char * val, bool default_val) {
    if (val == nullptr || val[0] == '\0') {
        return default_val;
    }
    return std::atoi(val) != 0;
}

static inline llama_attn_rot_decision llama_attn_rot_resolve(
        const char * env_disable,
        const char * env_rot_k,
        const char * env_rot_v,
        bool         k_eligible,
        bool         v_eligible,
        bool         force_k_for_dsa) {
    llama_attn_rot_decision d;
    d.disable_all = llama_attn_rot_parse_env_bool(env_disable, false);
    d.allow_k_env = llama_attn_rot_parse_env_bool(env_rot_k,   true);
    d.allow_v_env = llama_attn_rot_parse_env_bool(env_rot_v,   true);

    d.attn_rot_k = !d.disable_all && d.allow_k_env && k_eligible;
    if (force_k_for_dsa) {
        d.attn_rot_k = true;
    }

    d.attn_rot_v = !d.disable_all && d.allow_v_env && v_eligible;
    return d;
}
