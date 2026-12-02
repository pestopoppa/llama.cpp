#pragma once

// INK2-V3 CDNA2 Expert-Grouped Packed-Tail Compact WPR MUL_MAT_ID (GGML_HIP_MMID_COMPACT_WPR):
// Shared host/device contract for the 2,052 B LDS bitmask expert-pair compaction kernel
// (n_experts <= 512, n_tokens <= 32, G = 4 tokens/group, zero host sync, HIP-graph capturable)
// and packed-tail CDNA2 WPR consumers (mul_mat_vec_q_lowquant_wpr_moe_{vdr4,qk256}_compact).
//
// Env toggle GGML_HIP_MMID_COMPACT_WPR:
//   1 (default ON): active for B in [9, 32] (np=4 verify B=12..32, np=2 verify B=12..16, np=8 B=32)
//                   where Inkling-2-Mini (64 experts, top-8) achieves 1.5x-4.0x expert weight reuse.
//   2:              active for B in [4, 32] (allows MI210 A/B testing on pp4/pp8 np=1 verify).
//   0:              OFF (reverts cleanly to V2 WPR for B<=16 and graphed MMQ_MMID for B>16).

#include "ggml.h"
#include "ggml-c27r6-defaults.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#    define MMID_COMPACT_HD __host__ __device__ __forceinline__
#else
#    define MMID_COMPACT_HD inline
#endif

static constexpr int MMID_COMPACT_MAX_EXPERTS       = 512;
static constexpr int MMID_COMPACT_MAX_TOKENS        = 32;
static constexpr int MMID_COMPACT_GROUP_MAX         = 4;
static constexpr int MMID_COMPACT_DEFAULT_MIN_BATCH    = 9;
static constexpr int MMID_COMPACT_WIDE_MIN_BATCH       = 4;
static constexpr int MMID_COMPACT_FUSE_AUTO_MIN_TOKENS = 4;
static constexpr int MMID_COMPACT_DEFAULT_MAX_BATCH    = 32;
static constexpr int MMID_COMPACT_HARD_MAX_PAIRS       = MMID_COMPACT_MAX_EXPERTS * (MMID_COMPACT_MAX_TOKENS / MMID_COMPACT_GROUP_MAX); // 4096

enum mmid_compact_fuse_mode {
    MMID_COMPACT_FUSE_OFF   = 0, // explicit =0: force off for all n_tokens
    MMID_COMPACT_FUSE_AUTO  = 1, // unset/empty/"auto": engage when n_tokens >= 4 (up to 32)
    MMID_COMPACT_FUSE_FORCE = 2, // explicit =1 (or !=0): force on for all n_tokens in [1, 32]
};

// Exact 2,048 B (2 KiB) static LDS layout (fits 32 WGs/CU = 8 w/s on gfx90a):
//   - expert_mask[512] : 512 experts x 32-bit token presence bitmask = 2,048 B
struct mmid_compact_lds_state {
    uint32_t expert_mask[MMID_COMPACT_MAX_EXPERTS];
};

static constexpr int MMID_COMPACT_LDS_BYTES = static_cast<int>(sizeof(mmid_compact_lds_state));
static_assert(MMID_COMPACT_LDS_BYTES == 2048, "mmid_compact_lds_state must be exactly 2,048 bytes (2 KiB)");

// Cacheline-friendly 32-byte compacted expert-group descriptor emitted on-device.
// Each active group holds up to G = 4 tokens sharing the SAME expert_id in strictly ascending order.
struct mmid_compact_pair {
    int32_t  expert_id;                        // [0, n_experts), or -1 if inactive tail
    uint32_t count;                            // [1, MMID_COMPACT_GROUP_MAX], or 0 if inactive tail
    uint32_t token_mask;                       // 32-bit bitmask of tokens in this group (popcnt == count)
    uint32_t _pad;                             // 16-byte alignment padding
    uint32_t entries[MMID_COMPACT_GROUP_MAX];  // packed (token_idx << 16) | slot_idx for c in [0, count)
};
static_assert(sizeof(mmid_compact_pair) == 32, "mmid_compact_pair must be 32 bytes");

static constexpr size_t MMID_COMPACT_PERSISTENT_BYTES =
    static_cast<size_t>(MMID_COMPACT_HARD_MAX_PAIRS) * sizeof(mmid_compact_pair) + 16u;

MMID_COMPACT_HD uint32_t mmid_compact_pack_entry(const uint32_t token_idx, const uint32_t slot_idx) {
    return (token_idx << 16) | (slot_idx & 0xFFFFu);
}

MMID_COMPACT_HD uint32_t mmid_compact_entry_token(const uint32_t packed) {
    return packed >> 16;
}

MMID_COMPACT_HD uint32_t mmid_compact_entry_slot(const uint32_t packed) {
    return packed & 0xFFFFu;
}

// Exact host-computable upper bound on active compacted groups (zero host sync):
//   npairs = sum_{e in active} ceil(c_e / G) = k + sum floor((c_e - 1) / G)
//          <= k_max + floor((n_entries - k_max) / G),  where k_max = min(n_experts, n_entries)
//   and simultaneously npairs <= n_experts * ceil(n_tokens / G).
static inline bool ggml_mmid_compact_detail_default_on(const char * e) {
    return e == nullptr || e[0] == '\0' || std::atoi(e) != 0;
}

// GGML_HIP_MMID_Q8_PAIR (default 1): persistent wave64 Q8_0 MoE MUL_MAT_ID for n_tokens <= 16 (mmq-q8-m1.cu).
static inline bool ggml_cuda_mmid_q8_pair_enabled() {
    static const bool v = ggml_mmid_compact_detail_default_on(std::getenv("GGML_HIP_MMID_Q8_PAIR"));
    return v;
}

MMID_COMPACT_HD int mmid_compact_max_pairs(const int n_experts, const int n_tokens, const int n_expert_used) {
    if (n_experts <= 0 || n_tokens <= 0 || n_expert_used <= 0) {
        return 0;
    }
    const int n_entries = n_tokens * n_expert_used;
    const int k_max     = n_experts < n_entries ? n_experts : n_entries;
    const int bound_a   = k_max + (n_entries - k_max) / MMID_COMPACT_GROUP_MAX;
    const int chunks_t  = (n_tokens + MMID_COMPACT_GROUP_MAX - 1) / MMID_COMPACT_GROUP_MAX;
    const int bound_b   = n_experts * chunks_t;
    return bound_a < bound_b ? bound_a : bound_b;
}

MMID_COMPACT_HD bool mmid_compact_wpr_type_supported(const enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
            return true;
        default:
            return false;
    }
}

namespace ggml_mmid_compact_detail {

inline int parse_compact_wpr_mode_env(const char * e) {
    return ggml_c27r6_default_hip_mmid_compact_wpr(e); // default ON (1) for B in [9, 32]
}

// INK2-MMID-COMPACT-FUSION-1 + WAVE5-DEFAULT-GATING-TUNE: runtime toggle GGML_HIP_MMID_COMPACT_FUSE.
//   unset / empty / "auto" -> MMID_COMPACT_FUSE_AUTO  (engage when n_tokens >= 4, skipping np=1 batch<4)
//   "0"                    -> MMID_COMPACT_FUSE_OFF   (force off; restores exact 243a429a9 behavior)
//   "1" (or != 0)          -> MMID_COMPACT_FUSE_FORCE (force on for all n_tokens in [1, 32])
inline int parse_compact_fuse_mode_env(const char * e) {
    if (e == nullptr || e[0] == '\0' ||
            std::strcmp(e, "auto") == 0 || std::strcmp(e, "AUTO") == 0) {
        return MMID_COMPACT_FUSE_AUTO;
    }
    return std::atoi(e) != 0 ? MMID_COMPACT_FUSE_FORCE : MMID_COMPACT_FUSE_OFF;
}

inline bool parse_compact_fuse_env(const char * e) {
    return parse_compact_fuse_mode_env(e) != MMID_COMPACT_FUSE_OFF;
}

inline int compact_wpr_min_batch_for_mode(int mode) {
    return mode >= 2 ? MMID_COMPACT_WIDE_MIN_BATCH : MMID_COMPACT_DEFAULT_MIN_BATCH;
}

inline int compact_wpr_fusion_min_batch(int wpr_mode, int fuse_mode) {
    if (wpr_mode <= 0 || fuse_mode <= MMID_COMPACT_FUSE_OFF) {
        return MMID_COMPACT_DEFAULT_MAX_BATCH + 1;
    }
    if (fuse_mode >= MMID_COMPACT_FUSE_FORCE) {
        return 1;
    }
    return MMID_COMPACT_FUSE_AUTO_MIN_TOKENS;
}

inline bool compact_wpr_fusion_node_eligible(
        const enum ggml_type type,
        const int64_t        ne00,
        const int64_t        n_experts,
        const int64_t        n_tokens,
        const int64_t        n_expert_used,
        const int            wpr_mode,
        const int            fuse_mode) {
    if (wpr_mode <= 0 || fuse_mode <= MMID_COMPACT_FUSE_OFF || !mmid_compact_wpr_type_supported(type)) {
        return false;
    }
    if (n_experts <= 0 || n_experts > MMID_COMPACT_MAX_EXPERTS || n_expert_used <= 0) {
        return false;
    }
    const int min_b = compact_wpr_fusion_min_batch(wpr_mode, fuse_mode);
    if (n_tokens < min_b || n_tokens > MMID_COMPACT_DEFAULT_MAX_BATCH) {
        return false;
    }
    // Wave 31B (MMID-UB-CEIL-2): for moderate-expert MoEs (n_experts < 64, e.g. 32x4),
    // n_tokens > 16 yields >=2-4 tokens/expert where MFMA MMQ_MMID beats scalar compact WPR
    // (1.68x faster on 32x4 q4_0 n=32: 222 vs 373 us). High-expert MoEs (>=64: Ink2/A3B/DS41/Q38FN) unchanged.
    if (n_experts < 64 && n_tokens > 16) {
        return false;
    }
    const int64_t qk = ggml_blck_size(type);
    if (qk <= 0 || ne00 <= 0 || (ne00 % qk) != 0) {
        return false;
    }
    const int max_pairs = mmid_compact_max_pairs(
        static_cast<int>(n_experts), static_cast<int>(n_tokens), static_cast<int>(n_expert_used));
    return max_pairs > 0 && max_pairs <= MMID_COMPACT_HARD_MAX_PAIRS;
}

inline bool compact_wpr_plan_applies(
        const enum ggml_type type,
        const int64_t        ne00,
        const int64_t        n_experts,
        const int64_t        n_tokens,
        const int            mode) {
    if (mode <= 0 || !mmid_compact_wpr_type_supported(type)) {
        return false;
    }
    if (n_experts <= 0 || n_experts > MMID_COMPACT_MAX_EXPERTS) {
        return false;
    }
    const int min_b = compact_wpr_min_batch_for_mode(mode);
    if (n_tokens < min_b || n_tokens > MMID_COMPACT_DEFAULT_MAX_BATCH) {
        return false;
    }
    if (n_experts < 64 && n_tokens > 16) {
        return false;
    }
    const int64_t qk = ggml_blck_size(type);
    if (qk <= 0 || ne00 <= 0 || (ne00 % qk) != 0) {
        return false;
    }
    return true;
}

inline bool compact_wpr_glu_op_supported(const enum ggml_glu_op glu_op) {
    return glu_op == GGML_GLU_OP_SWIGLU ||
           glu_op == GGML_GLU_OP_GEGLU  ||
           glu_op == GGML_GLU_OP_SWIGLU_OAI;
}

// Shared host/unit-test eligibility predicate for fused compact WPR MUL_MAT_ID:
// covers gate+up+{SwiGLU,GeGLU,SwiGLU_OAI} (+ optional per-expert ADD_ID biases) and bias-only MUL_MAT_ID+ADD_ID.
inline bool compact_wpr_fusion_plan_applies(
        const enum ggml_type   type,
        const int64_t          ne00,
        const int64_t          n_experts,
        const int64_t          n_tokens,
        const int64_t          n_expert_used,
        const int64_t          ne03,
        const int64_t          ne13,
        const int64_t          ne3,
        const int              wpr_mode,
        const int              fuse_mode,
        const bool             has_gate,
        const bool             has_x_bias,
        const bool             has_gate_bias,
        const bool             has_x_scale,
        const bool             has_gate_scale,
        const enum ggml_glu_op glu_op) {
    if (fuse_mode <= MMID_COMPACT_FUSE_OFF || ne03 != 1 || ne13 != 1 || ne3 != 1) {
        return false;
    }
    if (type == GGML_TYPE_NVFP4) {
        // NVFP4 compact WPR supports per-expert scale-only fusion (MUL_MAT_ID + x_scale).
        if (!has_x_scale || has_gate || has_x_bias || has_gate_bias || has_gate_scale) {
            return false;
        }
        return compact_wpr_fusion_node_eligible(
            type, ne00, n_experts, n_tokens, n_expert_used, wpr_mode, fuse_mode);
    }
    if (has_x_scale || has_gate_scale) {
        return false; // scale fusion is NVFP4-only
    }
    if (!has_gate && !has_x_bias) {
        return false;
    }
    if (has_gate_bias && !has_gate) {
        return false;
    }
    if (has_gate && !compact_wpr_glu_op_supported(glu_op)) {
        return false;
    }
    return compact_wpr_fusion_node_eligible(
        type, ne00, n_experts, n_tokens, n_expert_used, wpr_mode, fuse_mode);
}

// Scalar reference epilogue matching ggml_cuda_op_{silu,gelu,swiglu_oai}_single in unary.cuh.
inline float compact_wpr_fusion_epilogue_ref(
        const float            up_val,
        const float            gate_val,
        const bool             has_gate,
        const float            x_bias_val,
        const float            gate_bias_val,
        const enum ggml_glu_op glu_op) {
    const float u = up_val + x_bias_val;
    if (!has_gate) {
        return u;
    }
    const float g = gate_val + gate_bias_val;
    switch (glu_op) {
        case GGML_GLU_OP_SWIGLU:
            return u * (g / (1.0f + std::exp(-g)));
        case GGML_GLU_OP_GEGLU: {
            constexpr float GELU_COEF_A    = 0.044715f;
            constexpr float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
            const float gelu_g = 0.5f * g * (1.0f + std::tanh(SQRT_2_OVER_PI * g * (1.0f + GELU_COEF_A * g * g)));
            return u * gelu_g;
        }
        case GGML_GLU_OP_SWIGLU_OAI: {
            constexpr float alpha = 1.702f;
            constexpr float limit = 7.0f;
            const float gc = g < limit ? g : limit;
            const float uc = u < -limit ? -limit : (u > limit ? limit : u);
            return (gc / (1.0f + std::exp(-gc * alpha))) * (1.0f + uc);
        }
        default:
            return u * g;
    }
}

} // namespace ggml_mmid_compact_detail

static inline uint32_t mmid_compact_host_popcnt32(uint32_t x) {
#    if defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_popcount(x));
#    else
    uint32_t c = 0;
    while (x != 0u) {
        x &= x - 1u;
        ++c;
    }
    return c;
#    endif
}

static inline uint32_t mmid_compact_host_ctz32(uint32_t x) {
#    if defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_ctz(x));
#    else
    uint32_t r = 0;
    while ((x & 1u) == 0u) {
        x >>= 1;
        ++r;
    }
    return r;
#    endif
}

// Host-side bit-exact model of mmid_compact_pairs_kernel (using the exact 2,052 B mmid_compact_lds_state).
static inline uint32_t mmid_compact_pairs_host_ref(
        const int32_t * ids,
        mmid_compact_pair * pairs,
        const int n_experts,
        const int n_tokens,
        const int n_expert_used,
        const int ids_stride,
        const int max_pairs) {
    mmid_compact_lds_state lds{};
    for (int e = 0; e < n_experts; ++e) {
        lds.expert_mask[e] = 0u;
    }
    uint32_t pair_count = 0u;

    const int n_entries = n_tokens * n_expert_used;
    for (int p = 0; p < n_entries; ++p) {
        const int tok  = p / n_expert_used;
        const int slot = p % n_expert_used;
        const int e    = ids[static_cast<size_t>(tok) * ids_stride + slot];
        if (static_cast<uint32_t>(e) < static_cast<uint32_t>(n_experts)) {
            lds.expert_mask[e] |= (1u << static_cast<uint32_t>(tok));
        }
    }

    constexpr int sim_warp = 64;
    for (int e0 = 0; e0 < n_experts; e0 += sim_warp) {
        uint32_t np_chunk[sim_warp];
        uint32_t inc_chunk[sim_warp];
        uint32_t running = 0u;
        for (int lane = 0; lane < sim_warp; ++lane) {
            const int      e    = e0 + lane;
            const uint32_t mask = (e < n_experts) ? lds.expert_mask[e] : 0u;
            const uint32_t cnt  = mmid_compact_host_popcnt32(mask);
            const uint32_t np   = (cnt + MMID_COMPACT_GROUP_MAX - 1u) / MMID_COMPACT_GROUP_MAX;
            np_chunk[lane]  = np;
            running        += np;
            inc_chunk[lane] = running;
        }
        const uint32_t base = pair_count;
        pair_count          = base + inc_chunk[sim_warp - 1];

        for (int lane = 0; lane < sim_warp; ++lane) {
            const int      e    = e0 + lane;
            const uint32_t mask = (e < n_experts) ? lds.expert_mask[e] : 0u;
            if (mask == 0u) {
                continue;
            }
            uint32_t pair_idx = base + (inc_chunk[lane] - np_chunk[lane]);
            uint32_t rem      = mask;
            while (rem != 0u) {
                mmid_compact_pair out_pair{};
                out_pair.expert_id  = e;
                out_pair.token_mask = 0u;
                out_pair._pad       = 0u;
                uint32_t c = 0u;
                for (int k = 0; k < MMID_COMPACT_GROUP_MAX; ++k) {
                    if (rem != 0u) {
                        const uint32_t tok = mmid_compact_host_ctz32(rem);
                        rem &= rem - 1u;
                        out_pair.token_mask |= (1u << tok);

                        uint32_t matched_slot = 0u;
                        const int32_t * row_ids = ids + static_cast<size_t>(tok) * ids_stride;
                        for (int s = 0; s < n_expert_used; ++s) {
                            if (row_ids[s] == e) {
                                matched_slot = static_cast<uint32_t>(s);
                                break;
                            }
                        }
                        out_pair.entries[k] = mmid_compact_pack_entry(tok, matched_slot);
                        ++c;
                    } else {
                        out_pair.entries[k] = 0u;
                    }
                }
                out_pair.count = c;
                if (pair_idx < static_cast<uint32_t>(max_pairs)) {
                    pairs[pair_idx] = out_pair;
                }
                ++pair_idx;
            }
        }
    }

    for (uint32_t p = pair_count; p < static_cast<uint32_t>(max_pairs); ++p) {
        pairs[p].expert_id  = -1;
        pairs[p].count      = 0u;
        pairs[p].token_mask = 0u;
        pairs[p]._pad       = 0u;
        for (int k = 0; k < MMID_COMPACT_GROUP_MAX; ++k) {
            pairs[p].entries[k] = 0u;
        }
    }

    return pair_count;
}
