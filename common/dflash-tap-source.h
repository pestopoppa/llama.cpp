// QWEN4-DFLASH-TAP-SOURCE-1: which target stream a DFlash2 draft layer-input taps read.
//   mean     - mean over the hyper-connection streams (default)
//   attn_mix - the pre-attention HC-mixed stream of that layer (upstream PR #33879)
// Precedence: --dflash-tap-source > LLAMA_DFLASH_TAP_SOURCE > draft GGUF
//   (dflash.target.feature_source / dflash.target_feature / dflash.feature_source) > mean.
// "auto" defers to the draft GGUF. GGUF aliases hc_mixed, post_next_hc_mix, attn_in_next -> attn_mix.
#pragma once

#include <stdexcept>
#include <string>

#define COMMON_DFLASH_TAP_SOURCE_KEY        "dflash.target.feature_source"
#define COMMON_DFLASH_TAP_SOURCE_KEY_GUFO   "dflash.target_feature"
#define COMMON_DFLASH_TAP_SOURCE_KEY_LEGACY "dflash.feature_source"

// cli/env/gguf may be null or empty (= not given); returns true for attn_mix
static inline bool common_dflash_tap_attn_mix(const char * cli, const char * env, const char * gguf) {
    std::string value  = cli && cli[0] ? cli : env && env[0] ? env : "auto";
    const char * where = "--dflash-tap-source / LLAMA_DFLASH_TAP_SOURCE";
    bool from_gguf     = false;
    if (value == "auto") {
        value     = gguf && gguf[0] ? gguf : "mean";
        where     = COMMON_DFLASH_TAP_SOURCE_KEY;
        from_gguf = true;
    }
    if (from_gguf && (value == "hc_mixed" || value == "post_next_hc_mix" || value == "attn_in_next")) {
        value = "attn_mix";
    }
    if (value != "mean" && value != "attn_mix") {
        throw std::invalid_argument(std::string("invalid DFlash tap source '") + value + "' from " + where);
    }
    return value == "attn_mix";
}
