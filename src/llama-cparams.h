#pragma once

#include "llama.h"

#include <cstdint>
#include <vector>

#define LLAMA_MAX_SEQ 256

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_ctx_seq;       // context for a single sequence
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_rs_seq;        // number of recurrent-state snapshots per seq for rollback
    bool     rs_replay;       // roll back by replaying kept tokens instead of keeping n_rs_seq snapshots
    uint32_t n_outputs_max;   // max outputs supported by the context
    uint32_t kv_affine_chunk; // KPF-32: affine KV chunk size in cells (0 = off)
    int32_t  n_threads;       // number of threads to use for generation
    int32_t  n_threads_batch; // number of threads to use for batch processing

    int32_t  nextn_layer_offset = 0;

    bool split_mode_tensor = false; // the model is split with LLAMA_SPLIT_MODE_TENSOR: every device has a part of each logits row

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;

    // Dual Chunk Attention (0 = off); see llama_context_params
    uint32_t dca_chunk_size;
    uint32_t dca_local_size;
    uint32_t dca_orig_ctx;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;

    bool embeddings;
    bool embeddings_nextn;        // also extract the hidden state before the final output norm
    bool embeddings_nextn_masked; // extract for only rows where batch.logits != 0
    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    bool auto_fa;
    bool fused_gdn_ar;       // use fused gated delta net (autoregressive)
    bool fused_gdn_ch;       // use fused gated delta net (chunked)
    bool auto_fgdn;
    bool fused_lid;          // use fused lightning indexer
    bool auto_flid;
    bool fused_dsv4_hc_pre;
    bool fused_dsv4_hc_comb;
    bool fused_dsv4_hc_post;
    bool auto_fhc;
    bool no_perf;
    bool warmup;             // TODO: remove [TAG_LLAMA_GRAPH_NO_WARMUP]
    bool op_offload;
    bool kv_unified;
    bool pipeline_parallel;

    size_t moe_cache_size;
    float  moe_cache_cpu_share;

    std::vector<bool> embeddings_layer_inp; // [n_layer()] extract input embeddings for layer
    int32_t stopharm_tap_il = -1;          // export the post-layer residual at this block only
    bool layer_inp_attn_mix = false;        // taps read the pre-attention HC mix (qwen4exp only)

    // MoE-Spec budget (arXiv:2602.16052) for spec-dec verification batches:
    // top-B aggregate-routing-score expert shortlist, applied per-batch before per-token argsort_top_k.
    // 0 = off (default); 1..n_expert-1 = budget. Fires only when n_tokens >= moe_spec_min_batch.
    int32_t moe_spec_budget;
    int32_t moe_spec_min_batch;  // default 4; minimum batch size to trigger budgeting

    enum llama_context_type ctx_type;
    enum llama_pooling_type pooling_type;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;

    llama_context * ctx_other;

    // Q8-SERVED-DEV-INJECT-1 (LLAMA_DFLASH_DEV_INJECT): persistent device tensor [n_embd, n_ubatch] that the
    // DFlash encoder graph writes its output into and the KV-inject decode graph reads from, so the encoder
    // output never round-trips through the host. nullptr = off (default).
    struct ggml_tensor * dflash_dev_inject          = nullptr;
    int64_t              dflash_dev_inject_offset   = 0;
    uint32_t             dflash_dev_inject_n_tokens = 0;

    // Q8-SERVED-IDLE-1-DFLASH-DEV-SELECT-AND-INJECT: per-context DFlash2 device selector argmax chain toggle
    bool                 dflash_dev_select          = false;

    // Per-token post-norm residual, sliced by draft ubatch.
    const float        * dflash_bifocal_res        = nullptr;
    struct ggml_tensor * dflash_bifocal_res_dev    = nullptr;
    uint32_t             dflash_bifocal_res_offset = 0;

    // DF2-SINGLE-SYNC-RING-1 (LLAMA_INK2_DSPARK_DEV_RING): persistent device F32 ring
    // [n_embd, n_seq_max * ring_rows] for Inkling-2 DSpark f_rnn handoff (zero D2H/sync/8xH2D).
    struct ggml_tensor * ink2_dev_ring              = nullptr;
    int32_t              ink2_dev_ring_rows         = 0;
    const int32_t      * ink2_dev_ring_read_slots   = nullptr;
    uint32_t             ink2_dev_ring_read_n       = 0;
};
