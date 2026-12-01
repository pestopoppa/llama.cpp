#pragma once

// KVQ-KMEAN-DUMP-HOOK-1: Strictly opt-in (default OFF, zero overhead when unset)
// post-RoPE K ("Kcur") and Q ("Qcur") tensor dump hook for full-attention layers.
//
// Environment variables:
//   LLAMA_DUMP_POST_ROPE_KQ_DIR=<dir>           Enables dumping into <dir>. When unset
//                                               or empty, no state is allocated and no
//                                               cb_eval callback is installed.
//   LLAMA_DUMP_POST_ROPE_KQ_MAX_PROMPTS=<N>     Optional positive integer cap on the
//                                               number of prompts captured (0/unset = all).

#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

struct llama_hparams;

struct llama_kvq_dump_config {
    std::string dump_dir;
    uint32_t    max_prompts = 0; // 0 = unlimited
};

struct llama_kvq_dump_parsed_tensor {
    bool     matched = false;
    char     kind    = '\0'; // 'Q' or 'K'
    uint32_t layer   = 0;
};

// Parse LLAMA_DUMP_POST_ROPE_KQ_DIR / LLAMA_DUMP_POST_ROPE_KQ_MAX_PROMPTS.
// Returns false immediately when LLAMA_DUMP_POST_ROPE_KQ_DIR is unset or empty.
LLAMA_API bool llama_kvq_dump_parse_env(llama_kvq_dump_config & out);

// Build per-layer eligibility mask: true strictly for full-attention KV layers
// (!is_recr(il) && !is_swa(il) && has_kv(il)), skipping GDN/recurrent and SWA layers.
LLAMA_API std::vector<bool> llama_kvq_dump_full_attn_mask(const llama_hparams & hparams);

// Strict post-RoPE Kcur/Qcur matcher: requires t->op == GGML_OP_ROPE, exact
// "Qcur-<il>"/"Kcur-<il>" (or "Qcur_rope-<il>"/"Kcur_rope-<il>"), float/f16/bf16 type,
// and full_attn_mask[il] == true. Excludes pre-RoPE Kcur, Qcur_normed, mtp_Qcur, etc.
LLAMA_API llama_kvq_dump_parsed_tensor llama_kvq_dump_match_tensor(
        const ggml_tensor * t,
        const std::vector<bool> & full_attn_mask);

// Write a standard NumPy .npy v1.0 float32 C-order 3D array with shape (d0, d1, d2).
LLAMA_API bool llama_kvq_dump_write_npy_f32(
        const std::string & path,
        const float * data,
        int64_t d0, int64_t d1, int64_t d2);

class LLAMA_API llama_kvq_dump {
public:
    // Returns nullptr with zero filesystem side effects when LLAMA_DUMP_POST_ROPE_KQ_DIR is unset/empty.
    static std::unique_ptr<llama_kvq_dump> create_from_env(
            const llama_hparams & hparams,
            ggml_backend_sched_eval_callback chained_cb,
            void * chained_user_data);

    // Direct constructor for explicit configuration (used by create_from_env and unit tests).
    static std::unique_ptr<llama_kvq_dump> create(
            llama_kvq_dump_config cfg,
            std::vector<bool> full_attn_mask,
            ggml_backend_sched_eval_callback chained_cb = nullptr,
            void * chained_user_data = nullptr);

    ~llama_kvq_dump() = default;

    // Lifecycle hooks called by llama_context::decode() / encode() / process_ubatch().
    void begin_decode(bool is_warmup);
    void on_ubatch_begin();
    void end_decode();

    // ggml_backend_sched eval callback entry point.
    static bool eval_callback(ggml_tensor * t, bool ask, void * user_data);
    bool on_eval(ggml_tensor * t, bool ask);

    uint64_t            tensors_dumped() const { return n_tensors_dumped; }
    uint32_t            prompts_dumped() const;
    bool                limit_reached()  const;
    const std::string & dump_dir()       const { return cfg.dump_dir; }
    uint32_t            max_prompts()    const { return cfg.max_prompts; }
    size_t              n_full_attn_layers() const;

private:
    llama_kvq_dump(
            llama_kvq_dump_config cfg,
            std::vector<bool> full_attn_mask,
            ggml_backend_sched_eval_callback chained_cb,
            void * chained_user_data);

    bool dump_tensor(const ggml_tensor * t, const llama_kvq_dump_parsed_tensor & parsed);

    llama_kvq_dump_config            cfg;
    std::vector<bool>                full_attn_mask;
    ggml_backend_sched_eval_callback chained_cb        = nullptr;
    void *                           chained_user_data = nullptr;

    bool     in_decode_scope     = false;
    bool     skip_current_decode = false;
    bool     wrote_in_decode     = false;
    bool     wrote_in_ubatch     = false;
    uint32_t cur_prompt_idx      = 0;
    uint32_t cur_ubatch_idx      = 0;
    uint32_t prompts_completed   = 0;
    uint64_t n_tensors_dumped    = 0;

    // Tracks (layer << 1) | (kind == 'K') already dumped in the active ubatch/prompt.
    std::unordered_set<uint64_t> seen_keys;

    // Remember chained callback interest for the current asked tensor so we do not invoke ask twice.
    const ggml_tensor * last_asked_tensor  = nullptr;
    bool                last_chained_wants = false;

    // Reusable host scratch buffers (zero allocations after steady state).
    std::vector<uint8_t> raw_buf;
    std::vector<float>   f32_buf;
};

struct llama_kvq_dump_decode_scope {
    llama_kvq_dump * dump = nullptr;
    llama_kvq_dump_decode_scope(llama_kvq_dump * d, bool is_warmup) : dump(d) {
        if (dump) {
            dump->begin_decode(is_warmup);
        }
    }
    ~llama_kvq_dump_decode_scope() {
        if (dump) {
            dump->end_decode();
        }
    }
    llama_kvq_dump_decode_scope(const llama_kvq_dump_decode_scope &) = delete;
    llama_kvq_dump_decode_scope & operator=(const llama_kvq_dump_decode_scope &) = delete;
};
