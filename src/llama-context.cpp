#include "llama-context.h"
#include "llama-kv-oarskv.h"
#include "llama-kv-compress-gatesight.h"

#include "ggml.h"
#include "ggml-bifocal-ops.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"

#include "llama-batch.h"
#include "llama-io.h"
#include "llama-ckpt-mt.h"
#include "llama-kv-host-mirror-bind.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-recurrent.h"
#include "llama-kvq-dump.h"
#include "llama-moer-extract.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "llama-ext.h"
#include "llama-dflash-select.h"
#include "llama-fused-guard.h"
#include "llama-fast-copy.h"
#include "llama.h"
#include "../ggml/src/ggml-cuda/spec-sample-accept.cuh" // ssa_request / ssa_result, no CUDA dependency

#include <cinttypes>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <atomic>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#include <filesystem>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

//
// llama_context
//

struct llama_context::bifocal_gpu_context {
    struct sequence {
        struct entry {
            int32_t slot;
            int32_t src_row;
        };
        std::map<llama_pos, entry> ring;
        std::vector<int32_t> cells;
        int32_t cached_refresh = -1;
    };

    const ggml_bifocal_ops * ops = nullptr;
    ggml_bifocal_gpu_state * state = nullptr;
    ggml_tensor * residual = nullptr;
    ggml_backend_t target_backend = nullptr;
    ggml_backend_t draft_backend = nullptr;
    ggml_backend_event_ptr ready;
    ggml_backend_event_ptr consumed;
    std::vector<sequence> seqs;
    int32_t near_window;
    int32_t refresh_stride;
    int32_t ring_cap;

    ~bifocal_gpu_context() {
        if (state) {
            ops->destroy(state);
        }
    }
};

static std::pair<llama_kv_cache *, llama_kv_cache *> attention_caches(llama_memory_t mem) {
    if (auto * indexed = dynamic_cast<llama_memory_hybrid_idx *>(mem)) {
        return {indexed->get_mem_attn(), indexed->get_mem_idx()};
    }
    if (auto * hybrid = dynamic_cast<llama_memory_hybrid *>(mem)) {
        mem = hybrid->get_mem_attn();
    } else if (auto * hybrid_iswa = dynamic_cast<llama_memory_hybrid_iswa *>(mem)) {
        mem = hybrid_iswa->get_mem_attn();
    }
    if (auto * iswa = dynamic_cast<llama_kv_cache_iswa *>(mem)) {
        return {iswa->get_base(), iswa->get_swa()};
    }
    return {dynamic_cast<llama_kv_cache *>(mem), nullptr};
}

static llama_memory_recurrent * recurrent_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }
    llama_memory_t mem = ctx->get_memory();
    if (auto * r = dynamic_cast<llama_memory_recurrent *>(mem)) {
        return r;
    }
    if (auto * h = dynamic_cast<llama_memory_hybrid *>(mem)) {
        return h->get_mem_recr();
    }
    if (auto * h = dynamic_cast<llama_memory_hybrid_iswa *>(mem)) {
        return h->get_mem_recr();
    }
    return nullptr;
}

static bool has_exact_tail(llama_memory_t mem) {
    const auto [base, secondary] = attention_caches(mem);
    return (base && base->get_exact_tail()) || (secondary && secondary->get_exact_tail());
}

// Keep incremental QSA inputs out of in-place score operations in both allocation plans.
static void preserve_qsa_inputs(ggml_cgraph * gf) {
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        for (auto * src : ggml_graph_node(gf, i)->src) {
            if (src && (src->flags & GGML_TENSOR_FLAG_INPUT_INCREMENTAL)) {
                ggml_set_output(src);
            }
        }
    }
}

// check that each folded weight in the graph gets its Hadamard transform, and each latent lookup gets the inverse
// without this check, an arch that skips the transform helpers loads and computes wrong results
static void llama_verify_hadamard_graph(
        ggml_cgraph * gf,
        const llama_hadamard & hdmd,
        const llama_moe_cache * moe_cache) {
    // the MoE cache gives the matmul a copy of the expert weights, so the copy also needs the transform of its source
    const auto & rotations = hdmd.rot;
    const auto & inverses = hdmd.inv;
    llama_hadamard_rotations forward = rotations;
    for (const auto & [w, t] : rotations) {
        if (const ggml_tensor * cached = moe_cache ? moe_cache->get_experts(w) : nullptr) {
            forward.emplace(cached, t);
        }
    }

    auto unwrap = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
            t = t->src[0];
        }
        return t;
    };

    std::map<const ggml_tensor *, bool> lookups; // get_rows results of latent tables

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);

        if (node->op == GGML_OP_GET_ROWS && inverses.count(node->src[0])) {
            lookups.emplace(node, false);
            continue;
        }

        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT && ((const int32_t *) node->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD) {
            const ggml_tensor * input = unwrap(node->src[1]);
            const ggml_tensor * signs = nullptr;
            if (hdmd.signs_after && input && input->op == GGML_OP_MUL) {
                signs = input->src[1];
                input = unwrap(input->src[0]);
            }
            const auto lk = lookups.find(input);
            if (lk != lookups.end() && node->src[0] == inverses.at(input->src[0]).rot &&
                    (!hdmd.signs_after || signs == inverses.at(input->src[0]).signs)) {
                lk->second = true;
            }
            continue;
        }

        const auto it = forward.find(node->src[0]);
        if (it == forward.end()) {
            if (inverses.count(node->src[0])) {
                throw std::runtime_error(format(
                    "Hadamard-latent table '%s' is used as a head without a forward transform", node->src[0]->name));
            }
            continue;
        }
        const ggml_tensor * src = unwrap(node->src[1]);
        if (hdmd.signs_after && it->second.signs) {
            src = src && src->op == GGML_OP_MUL && src->src[1] == it->second.signs ? unwrap(src->src[0]) : nullptr;
        }
        const bool transformed = src && src->op == GGML_OP_MUL_MAT &&
            ((const int32_t *) src->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD &&
            src->src[0] == it->second.rot;
        if (!transformed) {
            throw std::runtime_error(format(
                "Hadamard-folded weight '%s' is consumed without its activation transform; "
                "this graph's matmul path does not support prism.hadamard folding",
                node->src[0]->name));
        }
    }

    for (const auto & [node, ok] : lookups) {
        if (!ok) {
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                const ggml_tensor * n2 = ggml_graph_node(gf, i);
                for (int s = 0; s < GGML_MAX_SRC && n2->src[s]; ++s) {
                    if (unwrap(n2->src[s]) == node) {
                        LLAMA_LOG_WARN("%s: latent lookup '%s' consumed by op=%s name='%s' src%d hint=%d\n",
                                __func__, node->name, ggml_op_name(n2->op), n2->name, s,
                                ((const int32_t *) n2->op_params)[1]);
                    }
                }
            }
            throw std::runtime_error(format(
                "Hadamard-latent table '%s' is read without the inverse transform",
                node->src[0]->name));
        }
    }
}

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
    }
    throw std::runtime_error("Unsupported ctx type");
}

struct llm_fused_op_probe {
    llm_fused_op op;
    const char * name;
    uint32_t n_tokens_per_seq;
};

static const llm_fused_op_probe llm_fused_op_flash_attn_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN,
    /*.name             =*/ "Flash Attention",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_gdn_ar_probe = {
    /*.op               =*/ LLM_FUSED_OP_GDN_AR,
    /*.name             =*/ "fused Gated Delta Net (autoregressive)",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_gdn_ch_probe = {
    /*.op               =*/ LLM_FUSED_OP_GDN_CH,
    /*.name             =*/ "fused Gated Delta Net (chunked)",
    /*.n_tokens_per_seq =*/ 16,
};

static const llm_fused_op_probe llm_fused_op_lid_probe = {
    /*.op               =*/ LLM_FUSED_OP_LIGHTNING_INDEXER,
    /*.name             =*/ "Lightning Indexer",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_pre_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_PRE,
    /*.name             =*/ "fused DeepSeek V4 HC pre",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_comb_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_COMB,
    /*.name             =*/ "fused DeepSeek V4 HC comb",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_post_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_POST,
    /*.name             =*/ "fused DeepSeek V4 HC post",
    /*.n_tokens_per_seq =*/ 1,
};

static bool llama_mmap_eviction_callback(ggml_tensor * tensor, bool ask, void * user_data) {
    return static_cast<llama_context *>(user_data)->mmap_eviction_eval(tensor, ask);
}

// OPT-318 (W67-04/05/06): LLAMA_CPU_SCHED_OUTPUT_FAST=1 (default off)
static bool llama_cpu_sched_output_fast() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("LLAMA_CPU_SCHED_OUTPUT_FAST");
        v = (e == nullptr || strcmp(e, "0") != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd())) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    if (model.arch == LLM_ARCH_DFLASH) {
        const char * stats = getenv("LLAMA_DFLASH_ARENA_STATS");
        if (stats && strcmp(stats, "1") == 0) {
            dflash_stats = std::make_unique<llama_dflash_arena_stats>();
        }
    }
    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;
    if (cparams.n_rs_seq > 0 && !llm_arch_supports_rs_rollback(model.arch)) {
        LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                        __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }

    // [EXPERIMENTAL] deferred commit for delta-net: keep one state and the inputs of the last ubatch
    // LLAMA_RS_REPLAY=1: the gdn op replays the kept pending tokens before the new ones
    cparams.rs_replay = false;
    if (cparams.n_rs_seq > 0) {
        const char * env = getenv("LLAMA_RS_REPLAY");
        // [RS-REPLAY] allowlist: qwen35 / qwen35moe only. qwen4exp is excluded: RS-REPLAY-GATE-CPU-R3 r4 (Q38FN, CPU) found ON != OFF on
        // 2/4 single-slot prompts where OFF2 == OFF (fixed batching), a real replay-vs-snapshot difference on the qwen4exp path (suspect:
        // the second, PLE conv-history row). qwen3next is excluded until it has its own identity gate. The PR's KDA/Clover archs are not
        // in this tree.
        const bool supported = model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE;
        // [RS-REPLAY-AUTO] LLAMA_RS_REPLAY: unset/0 = off (snapshots); 1 = auto, on only when the context serves more than one
        // sequence slot (n_seq_max > 1: RS-REPLAY-GATE-R4 measured ms/round 0.931 at np4 but 1.024 at np1); 2 = force on.
        const int mode = env ? atoi(env) : 0;
        cparams.rs_replay = supported && (mode >= 2 || (mode == 1 && cparams.n_seq_max > 1));
        if (mode == 1 && supported && !cparams.rs_replay) {
            LLAMA_LOG_INFO("%s: LLAMA_RS_REPLAY=1 (auto): n_seq_max = 1, using snapshots (LLAMA_RS_REPLAY=2 forces replay)\n", __func__);
        }
        if (cparams.rs_replay && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR && model.arch == LLM_ARCH_QWEN3NEXT) {
            // its conv channels split in two segments, which the channels-first replay conv history cannot keep
            LLAMA_LOG_WARN("%s: LLAMA_RS_REPLAY is not supported for qwen3next with SPLIT_MODE_TENSOR, using snapshots\n", __func__);
            cparams.rs_replay = false;
        }
    }

    cparams.split_mode_tensor       = model.split_mode() == LLAMA_SPLIT_MODE_TENSOR;
    cparams.n_threads               = params.n_threads;
    cparams.n_threads_batch         = params.n_threads_batch;
    cparams.yarn_ext_factor         = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor        = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast          = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow          = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings              = params.embeddings;
    cparams.embeddings_nextn        = false;
    cparams.embeddings_nextn_masked = false;
    cparams.offload_kqv             = params.offload_kqv;
    cparams.no_perf                 = params.no_perf;
    cparams.warmup                  = false;

    // +1: id n_layer() taps the output of the last layer ("input" of the head)
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    embd_layer_inp.resize(hparams.n_layer() + 1);

    cparams.ctx_type     = params.ctx_type;
    cparams.pooling_type = params.pooling_type;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.dca_chunk_size = params.dca_chunk_size;
    cparams.dca_local_size = params.dca_local_size;
    cparams.dca_orig_ctx   = params.dca_orig_ctx;
    if (cparams.dca_chunk_size > 0) {
        if (cparams.dca_local_size >= cparams.dca_chunk_size) {
            throw std::runtime_error("dca_local_size must be smaller than dca_chunk_size");
        }
        switch (model.arch) {
            case LLM_ARCH_QWEN2:
            case LLM_ARCH_QWEN35:
            case LLM_ARCH_QWEN35MOE:
                break;
            default:
                throw std::runtime_error(std::string("dual chunk attention is not wired for arch ") + llm_arch_name(model.arch));
        }
        if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
            throw std::runtime_error("dual chunk attention is not supported for an MTP context (the nextn layer ropes plainly)");
        }
        LLAMA_LOG_INFO("%s: dual chunk attention: chunk_size = %u, local_size = %u (chunk_len = %u), orig_ctx = %u\n",
                __func__, cparams.dca_chunk_size, cparams.dca_local_size,
                cparams.dca_chunk_size - cparams.dca_local_size, cparams.dca_orig_ctx);
    }

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    cparams.ctx_other = nullptr;

    // TODO: more generic
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        if (params.ctx_other == nullptr) {
            // TODO: change from runtime_error to llama_exception to avoid printing error message
            throw std::runtime_error("Gemma4Assistant requires ctx_other to be set (this warning is normal during memory fitting)");
        }

        cparams.ctx_other = params.ctx_other;
    }

    if (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH) {
        if (model.tok_embd == nullptr || model.output == nullptr) {
            if (params.ctx_other == nullptr) {
                throw std::runtime_error(model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
            }
            cparams.ctx_other = params.ctx_other;
        }
    }

    const bool df2_single_sync = llama_df2_single_sync_from_env();
    sync_tracker.reset(df2_single_sync);
    {
        static const char k_df2_single_sync_marker[] __attribute__((used)) =
            "DF2-SINGLE-SYNC-RING-1: single-sync dirty-bit guard + DFlash2 accessor hoist (GGML_HIP_DF2_SINGLE_SYNC)";
        static std::atomic<bool> logged_df2_sync = false;
        if (!logged_df2_sync.exchange(true, std::memory_order_relaxed)) {
            LLAMA_LOG_INFO("%s: GGML_HIP_DF2_SINGLE_SYNC=%d (%s)\n",
                    __func__, (int) df2_single_sync, k_df2_single_sync_marker);
        }
    }

    const char * mmap_evict = std::getenv("LLAMA_MMAP_EVICT_LAST_USE");
    if (mmap_evict != nullptr && std::strcmp(mmap_evict, "1") == 0) {
        if (!llama_mmap_evict::can_enable(cparams.cb_eval != nullptr)) {
            throw std::runtime_error("LLAMA_MMAP_EVICT_LAST_USE cannot replace an existing graph evaluation callback");
        }
        mmap_eviction_enabled = true;
        LLAMA_LOG_WARN("%s: experimental process-local mmap page eviction enabled at graph last-use boundaries\n", __func__);
    }

    // KVQ-KMEAN-DUMP-HOOK-1: strictly opt-in via LLAMA_DUMP_POST_ROPE_KQ_DIR (null & zero cb_eval overhead when unset).
    if (auto dump = llama_kvq_dump::create_from_env(hparams, cparams.cb_eval, cparams.cb_eval_user_data)) {
        if (mmap_eviction_enabled) {
            throw std::runtime_error("LLAMA_DUMP_POST_ROPE_KQ_DIR cannot be combined with LLAMA_MMAP_EVICT_LAST_USE=1");
        }
        kvq_dump                  = std::move(dump);
        cparams.cb_eval           = llama_kvq_dump::eval_callback;
        cparams.cb_eval_user_data = kvq_dump.get();
    }

    // KVC-GATESIGHT-FUSED-EXTRACT-1: opt-in GDN feature capture; chains (preserves) any caller cb_eval.
    if (auto gs = llama_gatesight_capture::create_from_env((int) GGML_PAD(cparams.n_ctx, 256), hparams.n_layer(), hparams.ssm_d_inner, cparams.cb_eval, cparams.cb_eval_user_data)) {
        if (mmap_eviction_enabled || kvq_dump) {
            throw std::runtime_error("LLAMA_GATESIGHT_MODEL cannot be combined with LLAMA_MMAP_EVICT_LAST_USE=1 / LLAMA_DUMP_POST_ROPE_KQ_DIR");
        }
        gatesight                 = std::move(gs);  // cb_eval stays untouched; installed per-ubatch in process_ubatch
    }

    moer_extract = llama_moer_extract::create_from_env(hparams.n_layer());

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    auto rope_scaling_type = params.rope_scaling_type;
    if (rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    if (cparams.yarn_ext_factor != 0) {
        static auto get_mscale = [](float scale, float mscale) {
            return scale <= 1.0f ? 1.0f : (0.1f * mscale * logf(scale) + 1.0f);
        };

        const float factor = 1.0f / cparams.rope_freq_scale;

        // ref: https://github.com/huggingface/transformers/blob/6d00f6b0a5679c36510f203e4226e36f517c3032/src/transformers/modeling_rope_utils.py#L336-L348
        if (hparams.rope_yarn_log_mul != 0.0f) {
            // note: here we assume `mscale == 1.0f`
            // TODO: start reading the actual value of mscale and handle the case where it is not 1.0f
                  float mscale          = 1.0f;
            const float mscale_all_dims = hparams.rope_yarn_log_mul;

            // [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX]
            // special-case DEEPSEEK v2:
            // https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/blob/main/config.json#L42-L43
            if (model.arch == LLM_ARCH_DEEPSEEK2 && mscale_all_dims != 1.0f) {
                mscale = mscale_all_dims;
            }

            cparams.yarn_attn_factor = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dims);

            LLAMA_LOG_WARN("%s: setting new yarn_attn_factor = %.4f (mscale == %.1f, mscale_all_dim = %.1f)\n",
                    __func__, cparams.yarn_attn_factor, mscale, mscale_all_dims);
        } else {
            cparams.yarn_attn_factor = get_mscale(factor, 1.0f);
        }

        // when YARN is applied with yarn_ext_factor != 0.0f, we need to cancel this factor:
        // https://github.com/ggml-org/llama.cpp/blob/a81a569577cc38b32558958b048228150be63eae/ggml/src/ggml-cpu/ops.cpp#L5541-L5544
        //
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        //      https://github.com/ggml-org/llama.cpp/pull/17945
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }

    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (model.arch == LLM_ARCH_MOBIUS_FLASH || params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    cparams.fused_gdn_ar = true;
    cparams.fused_gdn_ch = true;
    cparams.auto_fgdn    = true;

    cparams.fused_lid    = true;
    cparams.auto_flid    = true;

    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    cparams.fused_dsv4_hc_post = true;
    cparams.auto_fhc           = true;

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    if (model.arch == LLM_ARCH_MOBIUS_FLASH) {
        cparams.n_ubatch = cparams.n_batch;
    }
    const bool exact_tail = params.kv_exact_tail &&
            (llama_kv_cache::exact_type(params.type_k) || llama_kv_cache::exact_type(params.type_v));
    if (exact_tail && (!cparams.causal_attn || params.kv_exact_tail > 1024)) {
        throw std::runtime_error("exact KV tail requires causal attention and at most 1024 positions");
    }
    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) ? cparams.n_batch : params.n_outputs_max;

    cparams.op_offload          = params.op_offload;
    cparams.kv_unified          = params.kv_unified;
    // KPF-32: affine KV chunk allocator; env LLAMA_KV_AFFINE_CHUNK is the fallback when the param is 0
    cparams.kv_affine_chunk     = params.kv_affine_chunk;
    if (cparams.kv_affine_chunk == 0) {
        if (const char * e = getenv("LLAMA_KV_AFFINE_CHUNK")) {
            const long v = strtol(e, nullptr, 10);
            cparams.kv_affine_chunk = v > 0 ? (uint32_t) v : 0;
        }
    }
    cparams.moe_cache_size      = params.moe_cache_size;
    cparams.moe_cache_cpu_share = params.moe_cache_cpu_share;
    cparams.moe_spec_budget     = params.moe_spec_budget;
    cparams.moe_spec_min_batch  = params.moe_spec_min_batch > 0 ? params.moe_spec_min_batch : 4;

    // initialized later
    cparams.pipeline_parallel = false;

    if (model.arch == LLM_ARCH_DFLASH && model.dflash_selector_hidden != nullptr) {
        const auto ds_mode = llama_dflash_parse_dev_select_env(std::getenv("LLAMA_DFLASH_DEV_SELECT"));
        cparams.dflash_dev_select =
            (ds_mode == LLAMA_DFLASH_DEV_SELECT_FORCE) ||
            (ds_mode == LLAMA_DFLASH_DEV_SELECT_AUTO && llama_model_dflash_selector_on_gpu(&model));
    }

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }

        // GGML_CUDA_GRAPH_OPT keeps one stream plan per backend, so it cannot serve two live graphs
        const char * LLAMA_MTP_GRAPH_CACHE_W32K = getenv("LLAMA_MTP_GRAPH_CACHE_W32K");
        const char * GGML_CUDA_GRAPH_OPT        = getenv("GGML_CUDA_GRAPH_OPT");
        mtp_graph_cache = cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && !graph_reuse_disable &&
            (!LLAMA_MTP_GRAPH_CACHE_W32K || atoi(LLAMA_MTP_GRAPH_CACHE_W32K) != 0) &&
            (!GGML_CUDA_GRAPH_OPT        || atoi(GGML_CUDA_GRAPH_OPT)        == 0) &&
            // the meta backend keeps the views of the KV cache for one live graph only
            !cparams.split_mode_tensor;
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max     = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx         = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq     = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch       = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch      = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: causal_attn   = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn    = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified    = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base     = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale    = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq      = %u\n",   __func__, cparams.n_rs_seq);
    LLAMA_LOG_INFO("%s: rs_replay     = %s\n",   __func__, cparams.rs_replay ? "true" : "false");
    // [Q38FN-GDN-SNAP] per-context witness (a log-once in the graph builder fell inside common/fit's muted context)
    if (cparams.n_rs_seq > 0) {
        const bool snap = llama_gdn_snap_inplace_enabled();
        LLAMA_LOG_INFO("%s: LLAMA_GDN_SNAP_INPLACE = %d (%s)\n", __func__, snap ? 1 : 0,
                snap ? "GDN rollback snapshots written in place, no state CPY" : "reference: snapshots copied by ggml_cpy");
    }
    LLAMA_LOG_INFO("%s: n_outputs_max = %u\n",   __func__, cparams.n_outputs_max);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (!hparams.vocab_only) {
        // GPU backends
        for (const auto & dev : model.devices) {
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // CH-19: Q8_0-only MoE up+gate+SwiGLU extension (argv switch; default off; Q4_K/Q5_K unchanged)
        if (params.cpu_fused_moe_upgate) {
            ggml_backend_reg_t cpu_reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
            auto * set_fused_fn = cpu_reg ? (decltype(ggml_backend_cpu_set_fused_moe_upgate) *)
                ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_cpu_set_fused_moe_upgate") : nullptr;
            if (set_fused_fn) {
                set_fused_fn(backend_cpu, true);
                LLAMA_LOG_INFO("%s: cpu_fused_moe_upgate_q8 = 1\n", __func__);
            } else {
                throw std::runtime_error("cpu_fused_moe_upgate requested but the CPU backend does not export it");
            }
        }

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
            }
        }

        if (backend_cpu != nullptr) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend_cpu);
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                set_rowexact_fn = (ggml_backend_set_rowexact_t) ggml_backend_reg_get_proc_address(
                        reg, "ggml_backend_cpu_set_rowexact");
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        llama_memory_params params_mem = {
            /*.type_k    =*/ params.type_k,
            /*.type_v    =*/ params.type_v,
            /*.swa_full  =*/ params.swa_full,
            /*.ctx_type  =*/ cparams.ctx_type,
            /*.mem_other =*/ llama_get_memory(cparams.ctx_other),
        };

        {
            // V15-OARSKV: default off; the scope is only armed by a non-empty kv_oars_mask
            llama_oarskv_config oars_cfg;
            if (params.kv_oars_mask && params.kv_oars_mask[0]) {
                oars_cfg.mask_path = params.kv_oars_mask;
                if (params.kv_oars_profile && params.kv_oars_profile[0]) {
                    oars_cfg.profile = params.kv_oars_profile;
                }
                if (params.kv_oars_tail) {
                    oars_cfg.tail = params.kv_oars_tail;
                }
                oars_cfg.n_ubatch = cparams.n_ubatch;
            }
            llama_oarskv_config_scope oars_scope(oars_cfg.mask_path.empty() ? nullptr : &oars_cfg);
            memory.reset(model.create_memory(params_mem, cparams));
        }

        if (exact_tail) {
            const auto [base, secondary] = attention_caches(memory.get());
            if (!base && !secondary) {
                throw std::runtime_error("exact KV tail requires an ordinary attention cache");
            }
            for (auto * kv : {base, secondary}) {
                if (kv) {
                    kv->set_exact_tail(params.kv_exact_tail);
                }
            }
        }

        // KPF-32: affine chunk allocation only for a unified KV cache shared by > 1 sequences
        if (memory && cparams.kv_affine_chunk > 0 && cparams.kv_unified && cparams.n_seq_max > 1) {
            llama_kv_cache * kv = nullptr;
            if (auto * k = dynamic_cast<llama_kv_cache *>(memory.get())) {
                kv = k;
            } else if (auto * ki = dynamic_cast<llama_kv_cache_iswa *>(memory.get())) {
                kv = ki->get_base();
            } else if (auto * mh = dynamic_cast<llama_memory_hybrid *>(memory.get())) {
                kv = mh->get_mem_attn();
            }
            if (kv) {
                kv->set_affine_chunk(cparams.kv_affine_chunk);
                LLAMA_LOG_INFO("%s: kv_affine_chunk = %u (KPF-32, %s)\n", __func__, cparams.kv_affine_chunk,
                        kv->get_affine_chunk() > 0 ? "on" : "inactive for this cache shape");
            }
        }
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                const auto & dev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        bool pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > model.hparams.n_layer_all &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            !model.has_tensor_overrides() &&
            cparams.moe_cache_size == 0; // not supported by the MoE cache

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        if (cparams.moe_cache_size > 0) {
            moe_cache = std::make_unique<llama_moe_cache>(model, model.hparams.no_alloc, backend_ptrs, backend_buft, cparams.moe_cache_size, cparams.moe_cache_cpu_share);
        }

        sched_reserve();

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }
}

static uint32_t logits_width(const llama_model & model) {
    return model.arch == LLM_ARCH_MOBIUS_FLASH ? model.hparams.n_cls_out : model.vocab.n_tokens();
}

static bool llama_device_accept_enabled(); // AK-GAP-1-SAMPLE, defined below
static bool llama_lazy_verify_argmax_enabled(); // OPT-195, defined below

llama_context::~llama_context() {
    if (dflash_stats) {
        const auto & i = dflash_stats->inject;
        const auto & d = dflash_stats->draft;
        size_t bytes = 0;
        for (size_t size : backend_buf_exp_size) {
            bytes += size;
        }
        LLAMA_LOG_INFO("dflash: inject_calls=%" PRIu64 " inject_reuses=%" PRIu64 " inject_rebuilds=%" PRIu64
                       " draft_calls=%" PRIu64 " draft_reuses=%" PRIu64 " draft_rebuilds=%" PRIu64 " draft_reserve_mib=%.2f\n",
                       i.calls, i.reuses, i.rebuilds, d.calls, d.reuses, d.rebuilds, bytes / 1048576.0);
    }
    // DF2-DRAFT-SHARED-COMPUTE-BUF-1: unlink; the pool itself is refcounted in ggml-alloc
    if (share_parent) {
        share_parent->share_child = nullptr;
        share_parent = nullptr;
    }
    if (share_child) {
        share_child->share_parent = nullptr;
        share_child = nullptr;
    }
    if (graph_cache_slots > 1) {
        LLAMA_LOG_INFO("%s: graph cache [OPT-146]: slots = %u, prev reused = %d, cache hits = %d, cache misses = %d\n",
                __func__, graph_cache_slots, n_reused, n_graph_cache_hits, n_graph_cache_miss);
    }
    if (llama_device_accept_enabled()) {
        fprintf(stderr, "llama_device_accept: lazy_skipped=%lld flushed=%lld\n",
                (long long) n_logits_lazy_skip, (long long) n_logits_lazy_flush);
        if (n_logits_borrow > 0) {
            fprintf(stderr, "llama_verify_borrow_host_logits: borrowed=%lld\n", (long long) n_logits_borrow);
        }
    }
    if (n_spec_smpl_device + n_spec_smpl_no_lazy + n_spec_smpl_undec > 0) {
        fprintf(stderr, "llama_device_sampled_accept: rounds device=%lld host_no_deferred_logits=%lld host_undecided=%lld\n",
                (long long) n_spec_smpl_device, (long long) n_spec_smpl_no_lazy, (long long) n_spec_smpl_undec);
    }
    if (llama_lazy_verify_argmax_enabled() && n_logits_lazy_skip > 0) {
        fprintf(stderr, "lazy_verify_argmax [OPT-195]: lazy_batches=%lld rows_copied_ith=%lld flushes=%lld rows_discarded=%lld\n",
                (long long) n_logits_lazy_skip, (long long) n_logits_lazy_rows, (long long) n_logits_lazy_flush,
                (long long) n_logits_lazy_discard_rows);
    }
    if (!model.hparams.no_alloc) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            for (const auto & s : gf_sched_cache) { // OPT-146: the reserved scheduler may be a cached one
                size_act = std::max(size_act, ggml_backend_sched_get_buffer_size(s.get(), backend));
            }
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);
}

void llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    const char * func = __func__;
    auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled) {
        if (!enabled) {
            return;
        }

        const uint32_t n_tokens_probe = probe.n_tokens_per_seq*n_seqs;

        auto * gf = graph_reserve(n_tokens_probe, n_seqs, n_tokens_probe, mctx, true);
        if (!gf) {
            throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
        }

        bool device_mismatch = false;
        for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
            if (node.op != probe.op) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t backend_fused = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
            ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

            // TODO: make this descriptor-specific; model.dev_layer() preserves the current behavior,
            // but is still wrong for cases like --no-kv-offload.
            ggml_backend_dev_t device_layer = model.dev_layer(node.il);

            // Weightless fused ops can follow the preceding GPU across a layer boundary.
            const bool gpu_placement = device_fused && device_layer &&
                ggml_backend_dev_type(device_fused) == GGML_BACKEND_DEVICE_TYPE_GPU &&
                ggml_backend_dev_type(device_layer) == GGML_BACKEND_DEVICE_TYPE_GPU &&
                ggml_backend_supports_op(backend_fused, node.tensor);
            if (device_fused != device_layer && !gpu_placement) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but %s "
                        "is assigned to device %s (usually due to missing support)\n",
                        func, node.il,
                        device_layer ? ggml_backend_dev_name(device_layer) : "none",
                        probe.name,
                        device_fused ? ggml_backend_dev_name(device_fused) : "none");
                device_mismatch = true;
                break;
            }
        }

        if (device_mismatch) {
            enabled = false;
            LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", func, probe.name);
        } else {
            enabled = true;
            LLAMA_LOG_INFO("%s: %s enabled\n", func, probe.name);
        }
    };

    if (cparams.auto_fa) {
        resolve(llm_fused_op_flash_attn_probe, cparams.flash_attn);
        cparams.auto_fa = false;
    }

    if (cparams.auto_fgdn) {
        LLAMA_LOG_INFO("%s: resolving fused Gated Delta Net support:\n", func);
        resolve(llm_fused_op_gdn_ar_probe, cparams.fused_gdn_ar);
        resolve(llm_fused_op_gdn_ch_probe, cparams.fused_gdn_ch);
        cparams.auto_fgdn = false;
    }

    if (cparams.auto_flid) {
        LLAMA_LOG_INFO("%s: resolving fused Lightning Indexer support:\n", func);
        resolve(llm_fused_op_lid_probe, cparams.fused_lid);
        cparams.auto_flid = false;
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", func);
        resolve(llm_fused_op_dsv4_hc_pre_probe,  cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        cparams.auto_fhc = false;
    }
}

static uint32_t decoder_reserve_tokens(const llama_model & model, const llama_cparams & cparams) {
    const uint32_t n = std::min(cparams.n_ctx, cparams.n_ubatch);
    if (model.arch == LLM_ARCH_DFLASH && model.hparams.dflash_block_size > 0) {
        return std::min<uint64_t>(n, uint64_t(model.hparams.dflash_block_size) * cparams.n_seq_max);
    }
    return n;
}

void llama_context::sched_reserve() {
    if (!sched_need_reserve) {
        return;
    }

    sched_need_reserve = false;

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    synchronize();

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs = cparams.n_seq_max;
    const uint32_t n_full = std::min(cparams.n_ctx, cparams.n_ubatch);
    const uint32_t n_tokens = decoder_reserve_tokens(model, cparams);

    const size_t max_nodes = this->graph_max_nodes(n_full);

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    gf_res_prev.reset(new llm_graph_result(max_nodes));
    gf_res_reserve.reset(new llm_graph_result(max_nodes));

    // OPT-146: multi-slot graph cache (env LLAMA_GRAPH_CACHE_SLOTS, default 1 = off, max 4)
    // restricted to a single backend without pipeline parallelism: each slot owns its own scheduler
    // (same backend/bufts), which is only known to be safe when nothing is copied between backends
    gf_res_cache.clear();
    gf_sched_cache.clear();
    graph_cache_max_nodes = max_nodes;
    graph_cache_slots = 1;
    if (const char * env = getenv("LLAMA_GRAPH_CACHE_SLOTS")) {
        const int v = atoi(env);
        graph_cache_slots = (uint32_t) std::max(1, std::min(4, v));
        if (graph_cache_slots > 1 && (graph_reuse_disable || backend_ptrs.size() != 1 || cparams.pipeline_parallel)) {
            LLAMA_LOG_WARN("%s: LLAMA_GRAPH_CACHE_SLOTS=%d ignored (needs graph reuse, a single backend, no pipeline parallelism)\n", __func__, v);
            graph_cache_slots = 1;
        }
        if (graph_cache_slots > 1) {
            LLAMA_LOG_INFO("%s: graph cache slots = %u [OPT-146]\n", __func__, graph_cache_slots);
        }
    }

    // Recompute the slot count and sharing policy together on every reserve.
    dflash_dual_arena = false;
    {
        const uint32_t n = llama_dflash_dual_arena_slots(model.arch == LLM_ARCH_DFLASH, getenv("LLAMA_DFLASH_DUAL_ARENA"),
                graph_reuse_disable, cparams.pipeline_parallel, getenv("LLAMA_GRAPH_CACHE_SLOTS") != nullptr, backend_ptrs.size());
        if (n > 1 && !mmap_eviction_enabled) {
            graph_cache_slots = n;
            dflash_dual_arena = true;
            LLAMA_LOG_INFO("%s: DFlash dual arena (inject/draft) slots = %u, shared compute buffers [V15-DFLASH2-DUAL-ARENA-REUSE-1]\n", __func__, n);
        }
    }

    gf_res_catchup.reset();
    sched_catchup.reset();

    sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, cparams.pipeline_parallel, cparams.op_offload));
    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);

    // DF2-DRAFT-SHARED-COMPUTE-BUF-1: a child joins the parent's buffer pool before its worst-case reserve,
    // so the reserve grows the shared buffers once to max(parent, child)
    if (share_parent != nullptr) {
        const bool ok = !cparams.pipeline_parallel && (graph_cache_slots <= 1 || dflash_dual_arena) && share_parent->sched &&
                        ggml_backend_sched_share_buffers(sched.get(), share_parent->sched.get());
        if (!ok) {
            LLAMA_LOG_WARN("%s: LLAMA_SHARE_COMPUTE_BUFFERS: cannot share with the parent context, using private buffers\n", __func__);
            share_parent->share_child = nullptr;
            share_parent = nullptr;
        }
    }

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    resolve_fused_ops(mctx.get(), n_seqs);

    // reserve worst-case graph
    int n_splits_pp = -1;
    int n_nodes_pp  = -1;

    int n_splits_tg = -1;
    int n_nodes_tg  = -1;

    const uint32_t n_outputs_pp = std::min(n_tokens, cparams.n_outputs_max);

    // Feature fusion still processes full prompt ubatches.
    std::vector<size_t> encoder_sizes;
    if (n_tokens < n_full && llama_model_has_encoder(&model)) {
        if (model.hparams.no_alloc) {
            encoder_sizes.resize(backend_ptrs.size());
        }
        if (!graph_reserve(n_full, 1, n_full, nullptr, model.hparams.no_alloc, encoder_sizes.data(), true)) {
            throw std::runtime_error("failed to reserve DFlash encoder buffers");
        }
    }

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(),
                model.hparams.no_alloc, model.hparams.no_alloc ? backend_buf_exp_size.data() : nullptr);
        if (!gf) {
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, false, cparams.op_offload));
                ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get());
            }
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }

        n_splits_pp = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp  = ggml_graph_n_nodes(gf);
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    {
        auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.hparams.no_alloc);
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }

        n_splits_tg = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg  = ggml_graph_n_nodes(gf);
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: not sure if the following graph would be worst case for multi-stream KV caches:
        //
        // auto * gf = graph_reserve(n_tokens, 1, n_tokens, mctx.get());
        //
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.hparams.no_alloc);
        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.hparams.no_alloc) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (!encoder_sizes.empty()) {
            backend_buf_exp_size[i] = std::max(backend_buf_exp_size[i], encoder_sizes[i]);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }

    if (n_nodes_pp == n_nodes_tg) {
        LLAMA_LOG_INFO("%s: graph nodes  = %d\n", __func__, n_nodes_pp);
    } else {
        LLAMA_LOG_INFO("%s: graph nodes  = %d (with bs=%d), %d (with bs=1)\n", __func__, n_nodes_pp, n_tokens, n_nodes_tg);
    }

    if (n_splits_pp == n_splits_tg) {
        LLAMA_LOG_INFO("%s: graph splits = %d\n", __func__, n_splits_pp);
    } else {
        LLAMA_LOG_INFO("%s: graph splits = %d (with bs=%d), %d (with bs=1)\n", __func__, n_splits_pp, n_tokens, n_splits_tg);
    }

    const int64_t t_end_us = ggml_time_us();

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));
}

void llama_context::synchronize() {
    if (!sched) {
        return;
    }

    // P6 (DF2-SINGLE-SYNC-RING-1): skip redundant host<->device backend syncs when no async
    // work or queued perf tokens exist since the last synchronize() (GGML_HIP_DF2_SINGLE_SYNC=0 reverts).
    if (!sync_tracker.should_sync(n_queued_tokens)) {
        return;
    }

    ggml_backend_sched_synchronize(sched.get());
    sync_tracker.on_synced();

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        // reset the previous graph result to make sure that it won't be reused
        // TODO: change the mctx->apply() to return information if a graph reserve is needed
        //       reset the graph result only if the memory module did reset the scheduler
        graph_cache_reset();

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
        // The hybrid update only drains the attention stream copies.
        if (auto * indexed = dynamic_cast<llama_memory_hybrid_idx *>(memory.get())) {
            auto * idx = indexed->get_mem_idx();
            if (idx && idx->get_exact_tail() && idx->get_n_stream() > 1) {
                auto update = idx->init_update(this, optimize);
                if (update->get_status() == LLAMA_MEMORY_STATUS_SUCCESS && !update->apply()) {
                    LLAMA_LOG_ERROR("%s: failed to copy indexer keys\n", __func__);
                }
            }
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const auto mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        const uint32_t n_tokens = decoder_reserve_tokens(model, cparams);

        const uint32_t n_outputs_max = std::min(n_tokens, cparams.n_outputs_max);

        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

// AK-GAP-1-SAMPLE: default ON since C17 (LLAMA_DEVICE_ACCEPT=0 disables), read once
static bool llama_device_accept_enabled() {
    static const bool v = [] {
        const char * e = getenv("LLAMA_DEVICE_ACCEPT");
        const bool on = e == nullptr || e[0] != '0';
        if (on) {
            fprintf(stderr, "llama_device_accept: ENABLED (LLAMA_DEVICE_ACCEPT default on, =0 disables; lazy logits download behind device argmax)\n");
        }
        return on;
    }();
    return v;
}

// OPT-195: LLAMA_LAZY_VERIFY_ARGMAX=1 (default OFF) -> multi-output decodes whose logits tensor lives in a
// host buffer skip the bulk n_outputs*n_vocab copy; get_logits_ith() serves rows straight from the graph
// tensor and get_logits()/any compute/reserve/output_reserve materializes the rest via logits_lazy_flush().
static bool llama_lazy_verify_argmax_enabled() {
    static std::atomic<int> v{-1};
    int cur = v.load(std::memory_order_relaxed);
    if (cur < 0) {
        const char * e = getenv("LLAMA_LAZY_VERIFY_ARGMAX");
        cur = (e != nullptr && e[0] == '1') ? 1 : 0;
        v.store(cur, std::memory_order_relaxed);
    }
    return cur == 1;
}

static bool llama_logits_tensor_host_rows(const ggml_tensor * t, int64_t n_vocab) {
    return t != nullptr && t->buffer != nullptr && t->data != nullptr && ggml_backend_buffer_is_host(t->buffer) &&
           t->type == GGML_TYPE_F32 && t->ne[0] == n_vocab && t->nb[0] == sizeof(float) &&
           t->nb[1] == (size_t) n_vocab*sizeof(float);
}

void llama_context::logits_lazy_flush() {
    if (logits_lazy_t == nullptr) {
        return;
    }
    ggml_tensor *  t = logits_lazy_t;
    ggml_backend_t b = logits_lazy_backend;
    const int64_t  n = logits_lazy_n;
    logits_lazy_t = nullptr;
    logits_lazy_backend = nullptr;
    logits_lazy_n = 0;
    const uint64_t copied = logits_lazy_copied;
    logits_lazy_copied = 0;
    GGML_ASSERT(logits.data != nullptr);
    if (copied != 0) {
        // OPT-195: per-row lazy path (host tensor, n <= 64) -> copy only rows not yet served by get_logits_ith()
        const int64_t n_vocab = model.vocab.n_tokens();
        for (int64_t r = 0; r < n; ++r) {
            if (!(copied & (1ull << r))) {
                memcpy(logits.data + r*n_vocab, (const char *) t->data + r*t->nb[1], n_vocab*sizeof(float));
            }
        }
    } else {
        llama_logits_get_rows(b, t, logits.data, n, model.vocab.n_tokens());
        ggml_backend_synchronize(b);
    }
    n_logits_lazy_flush++;
}

void llama_context::logits_lazy_discard() {
    if (logits_lazy_t == nullptr) {
        return;
    }
    synchronize();
    int64_t unread = logits_lazy_n;
    for (int64_t r = 0; r < logits_lazy_n && r < 64; ++r) {
        if (logits_lazy_copied & (1ull << r)) unread--;
    }
    n_logits_lazy_discard_rows += unread;
    logits_lazy_t = nullptr;
    logits_lazy_backend = nullptr;
    logits_lazy_n = 0;
    logits_lazy_copied = 0;
}

float * llama_context::get_logits() {
    output_reorder();
    logits_lazy_flush();

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    output_reorder();

    // OPT-195: per-row lazy copy from the host-resident logits tensor into logits.data, so the returned
    // pointer always aliases get_logits() + j*n_vocab; remaining rows are copied by logits_lazy_flush()
    if (logits_lazy_t != nullptr && llama_lazy_verify_argmax_enabled() && logits_lazy_n <= 64 &&
        logits.data != nullptr && llama_logits_tensor_host_rows(logits_lazy_t, model.vocab.n_tokens())) {
        try {
            const int64_t j = output_resolve_row(i);
            if (j < logits_lazy_n) {
                const int64_t n_vocab = model.vocab.n_tokens();
                float * dst = logits.data + j*n_vocab;
                if (!(logits_lazy_copied & (1ull << j))) {
                    memcpy(dst, (const char *) logits_lazy_t->data + j*logits_lazy_t->nb[1], n_vocab*sizeof(float));
                    logits_lazy_copied |= (1ull << j);
                    n_logits_lazy_rows++;
                }
                return dst;
            }
        } catch (const std::exception &) {
            // fall through to the materialized path for the error report
        }
    }

    logits_lazy_flush();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        return logits.data + j*logits_width(model);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

// OPT-262: LLAMA_VERIFY_BORROW_HOST_LOGITS=1 (default OFF) lets read-only samplers read a deferred host logits row
// straight from the compute buffer instead of flushing (memcpy) all n_outputs x n_vocab floats into the output buffer.
static bool llama_verify_borrow_host_logits_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("LLAMA_VERIFY_BORROW_HOST_LOGITS");
        v = (e == nullptr || strcmp(e, "0") != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
        if (v) {
            fprintf(stderr, "llama_verify_borrow_host_logits: ENABLED (LLAMA_VERIFY_BORROW_HOST_LOGITS=1)\n");
        }
    }
    return v == 1;
}

const float * llama_context::get_logits_ith_ro(int32_t i) {
    // reorder first: with pending swaps it materializes the lazy rows itself (logits_lazy_t -> nullptr)
    output_reorder();

    // Borrow only while the lazy download is still pending. Its invariants (single ubatch, n_outputs_prev == 0,
    // so tensor row j == output row j) are established in decode(); every path that reuses/rebuilds the compute
    // buffer (process_ubatch, graph_compute, output_reserve, graph_reserve, state I/O) flushes or drops it first.
    const ggml_tensor * t = logits_lazy_t;
    if (t != nullptr && llama_verify_borrow_host_logits_enabled()) {
        const int64_t n_vocab = model.vocab.n_tokens();
        if (t->data != nullptr && t->buffer != nullptr && ggml_backend_buffer_is_host(t->buffer) &&
            t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && t->ne[0] == n_vocab && t->ne[1] >= logits_lazy_n) {
            int64_t j = -1;
            try {
                j = output_resolve_row(i);
            } catch (const std::exception &) {
                j = -1; // fall through: get_logits_ith() logs the error
            }
            if (j >= 0 && j < logits_lazy_n) {
                n_logits_borrow++;
                return (const float *) t->data + j*n_vocab;
            }
        }
    }

    return get_logits_ith(i);
}

llama_token llama_context::get_argmax_ith(int32_t i) {
    output_reorder();

    if (!argmax_valid || argmax_out.empty()) {
        return LLAMA_TOKEN_NULL;
    }
    try {
        const int64_t j = output_resolve_row(i);
        if (j < 0 || j >= (int64_t) argmax_out.size() || argmax_out[j] < 0) {
            return LLAMA_TOKEN_NULL;
        }
        return argmax_out[j];
    } catch (const std::exception &) {
        return LLAMA_TOKEN_NULL;
    }
}

bool llama_context::spec_sample_accept(const int32_t * idxs, ssa_request & rq, ssa_result & res) {
    output_reorder(); // pending swaps materialize the deferred rows (logits_lazy_t -> nullptr)

    const ggml_tensor * t = logits_lazy_t;
    if (t == nullptr || t->buffer == nullptr || ggml_backend_buffer_is_host(t->buffer)) {
        n_spec_smpl_no_lazy++;
        return false;
    }

    ggml_backend_dev_t dev = ggml_backend_get_device(logits_lazy_backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    auto * fn = reg ? (ggml_backend_spec_sample_accept_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_spec_sample_accept") : nullptr;
    if (fn == nullptr) {
        n_spec_smpl_no_lazy++;
        return false;
    }

    rq.n_vocab = model.vocab.n_tokens();
    try {
        for (int32_t r = 0; r < rq.n_rows; ++r) {
            const int64_t j = output_resolve_row(idxs[r]);
            if (j >= logits_lazy_n) {
                n_spec_smpl_no_lazy++;
                return false;
            }
            rq.row[r] = (int32_t) j;
        }
    } catch (const std::exception &) {
        return false; // the host path reports the invalid index
    }

    if (!fn(logits_lazy_backend, t, &rq, &res) || res.status != SSA_OK) {
        n_spec_smpl_undec++;
        return false;
    }
    n_spec_smpl_device++;
    return true;
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

float * llama_context::get_embeddings_nextn() {
    output_reorder();

    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    output_reorder();

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd = model.hparams.n_embd_out();

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: nextn rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t)(i + 1) * n_embd > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
            }
            return embd_nextn.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j*n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    output_reorder();

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    cparams.embeddings = value;

    // TODO: not sure yet if we want to reserve here
    //sched_need_reserve = true;
}

void llama_context::set_rowexact(bool enabled) {
    if (rowexact_enabled == enabled) {
        return;
    }
    LLAMA_LOG_DEBUG("%s: enabled = %d\n", __func__, enabled);
    rowexact_enabled = enabled;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    // INF-70 E2a diagnostic only: force the gathered (masked) nextn export so the
    // arch graph keeps its normal last-layer inp_out_ids gather. Not a fix.
    if (value && getenv("LLAMA_MTP_DIAG_FORCE_MASKED") != NULL) {
        masked = true;
    }

    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;
}

bool llama_context::set_layer_inp_attn_mix(bool enable) {
    if (enable && model.arch != LLM_ARCH_QWEN4EXP) {
        return false;
    }
    if (cparams.layer_inp_attn_mix != enable) {
        cparams.layer_inp_attn_mix = enable;
        sched_need_reserve = true;
    }
    return true;
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid <= model.hparams.n_layer());

    cparams.embeddings_layer_inp[lid] = enable;

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    sched_need_reserve = true;
}

bool llama_context::set_dflash_dev_inject(bool enable) {
    static const char k_dflash_dev_select_inject_marker[] __attribute__((used)) =
        "llama-context: Q8-SERVED-IDLE-1-DFLASH-DEV-SELECT-AND-INJECT GPU-resident DEV_SELECT default-ON + multi-slot DEV_INJECT (LLAMA_DFLASH_DEV_SELECT, LLAMA_DFLASH_DEV_INJECT_MULTI)";
    if (!enable) {
        cparams.dflash_dev_inject          = nullptr;
        cparams.dflash_dev_inject_offset   = 0;
        cparams.dflash_dev_inject_n_tokens = 0;
        dev_inject_buf.reset();
        dev_inject_ctx.reset();
        return true;
    }
    const bool mtp = model.arch == LLM_ARCH_QWEN4EXP || model.arch == LLM_ARCH_QWEN35MOE;
    if (mtp && !mtp_h) {
        return false;
    }
    if (!mtp && model.arch != LLM_ARCH_DFLASH && model.arch != LLM_ARCH_DEEPSEEK41_DSPARK) {
        LLAMA_LOG_WARN("%s: dflash dev inject requires a DFlash/DSpark draft model\n", __func__);
        return false;
    }
    if (model.arch == LLM_ARCH_DEEPSEEK41_DSPARK && cparams.n_seq_max > 1 && !cparams.kv_unified) {
        LLAMA_LOG_WARN("%s: dspark41 dev inject with n_seq_max=%u requires kv_unified=true\n",
                __func__, cparams.n_seq_max);
        return false;
    }
    if (cparams.dflash_dev_inject) {
        return true;
    }
    // place the buffer on the first GPU backend (the drafter's offload device), else the CPU backend
    ggml_backend_t backend = backend_cpu;
    for (auto & b : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(b.get());
        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            backend = b.get();
            break;
        }
    }
    if (!backend) {
        return false;
    }
    ggml_init_params ip = { ggml_tensor_overhead() * 2, nullptr, true };
    dev_inject_ctx.reset(ggml_init(ip));
    ggml_tensor * t = ggml_new_tensor_2d(dev_inject_ctx.get(), GGML_TYPE_F32,
            mtp ? model.hparams.n_embd_out() : model.hparams.n_embd, mtp ? cparams.n_batch : cparams.n_ubatch);
    ggml_set_name(t, "dflash_dev_inject");
    dev_inject_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(dev_inject_ctx.get(), ggml_backend_get_default_buffer_type(backend)));
    if (!dev_inject_buf) {
        dev_inject_ctx.reset();
        return false;
    }
    cparams.dflash_dev_inject          = t;
    cparams.dflash_dev_inject_offset   = 0;
    cparams.dflash_dev_inject_n_tokens = 0;
    LLAMA_LOG_INFO("%s: DFlash dev inject on: %s buffer [%lld, %u] (%.2f MiB, n_seq_max=%u, kv_unified=%d) [%s]\n", __func__,
            ggml_backend_name(backend), (long long) model.hparams.n_embd, cparams.n_ubatch,
            ggml_backend_buffer_get_size(dev_inject_buf.get()) / 1048576.0,
            cparams.n_seq_max, (int) cparams.kv_unified, k_dflash_dev_select_inject_marker);
    return true;
}

namespace {

ggml_tensor tensor_row_view(ggml_tensor * tensor, int64_t offset, int64_t count) {
    GGML_ASSERT(tensor && ggml_is_contiguous(tensor));
    const size_t row_bytes = tensor->nb[1];
    GGML_ASSERT(offset >= 0 && count > 0 && (offset + count) * row_bytes <= ggml_nbytes(tensor));
    ggml_tensor view = *tensor;
    view.ne[0] = tensor->ne[0];
    view.ne[1] = count;
    view.ne[2] = view.ne[3] = 1;
    view.nb[1] = row_bytes;
    view.nb[2] = view.nb[3] = row_bytes * count;
    view.data = (char *) tensor->data + offset * row_bytes;
    return view;
}

}

bool llama_context::mtp_zerocopy_init(llama_context & draft) {
    const auto supported = [](const llama_context & ctx) {
        return (ctx.model.arch == LLM_ARCH_QWEN4EXP || ctx.model.arch == LLM_ARCH_QWEN35MOE) &&
            ctx.cparams.n_seq_max == 1 && ctx.model.devices.size() == 1 &&
            ctx.model.n_gpu_layers() > ctx.model.hparams.n_layer_all &&
            ctx.cparams.pooling_type == LLAMA_POOLING_TYPE_NONE && !ctx.cparams.embeddings;
    };
    ggml_backend_dev_t dev = model.dev_output();
    if (this == &draft || !supported(*this) || !supported(draft) ||
            model.arch != draft.model.arch || draft.model.hparams.n_layer_nextn != 1 ||
            cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP || draft.cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP ||
            model.hparams.n_embd_out() != draft.model.hparams.n_embd_out() ||
            !dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU ||
            dev != draft.model.dev_output() || cparams.embeddings_nextn_masked ||
            !draft.cparams.embeddings_nextn_masked || mtp_h || draft.mtp_h ||
            cparams.dflash_dev_inject || draft.cparams.dflash_dev_inject) {
        return false;
    }
    for (auto * ctx : { this, &draft }) {
        ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
        ctx->mtp_h_ctx.reset(ggml_init(ip));
        auto * h = ggml_new_tensor_2d(ctx->mtp_h_ctx.get(), GGML_TYPE_F32,
                ctx->model.hparams.n_embd_out(), ctx->cparams.n_batch + 1);
        ctx->mtp_h_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(
                ctx->mtp_h_ctx.get(), ggml_backend_dev_buffer_type(dev)));
        if (!ctx->mtp_h_buf) {
            for (auto * cleanup : { this, &draft }) {
                cleanup->mtp_h = nullptr;
                cleanup->mtp_h_buf.reset();
                cleanup->mtp_h_ctx.reset();
            }
            return false;
        }
        ctx->mtp_h = h;
        ggml_backend_buffer_clear(ctx->mtp_h_buf.get(), 0);
    }
    if (!draft.set_dflash_dev_inject(true)) {
        for (auto * ctx : { this, &draft }) {
            ctx->mtp_h = nullptr;
            ctx->mtp_h_buf.reset();
            ctx->mtp_h_ctx.reset();
        }
        return false;
    }
    draft.cparams.dflash_dev_inject_n_tokens = draft.cparams.n_batch;
    synchronize();
    draft.synchronize();
    graph_cache_reset();
    draft.graph_cache_reset();
    sched_need_reserve = draft.sched_need_reserve = true;
    return true;
}

void llama_context::mtp_copy_h(int32_t dst_row, llama_context & src, int32_t src_row) {
    GGML_ASSERT(mtp_h && src.mtp_h);
    ggml_tensor * dst = dst_row < 0 ? mtp_h : cparams.dflash_dev_inject;
    GGML_ASSERT(dst_row >= -1 && dst_row < (int32_t) cparams.n_batch && src_row >= -2);
    GGML_ASSERT(src_row < 0 || src_row < src.mtp_h_rows);
    auto dst_view = tensor_row_view(dst, dst_row < 0 ? cparams.n_batch : dst_row, 1);
    if (src_row == -2) {
        ggml_backend_tensor_memset(&dst_view, 0, 0, ggml_nbytes(&dst_view));
        return;
    }
    auto src_view = tensor_row_view(src.mtp_h, src_row < 0 ? src.cparams.n_batch : src_row, 1);
    ggml_backend_tensor_copy(&src_view, &dst_view);
}

bool llama_context::set_bifocal_residual(const float * rows, uint32_t n_tokens_total, uint32_t n_embd) {
    if (model.arch != LLM_ARCH_DFLASH || cparams.dflash_bifocal_res_dev ||
            (rows && (!n_tokens_total || n_tokens_total > cparams.n_batch || n_embd != model.hparams.n_embd))) {
        return false;
    }
    if (rows) {
        bifocal_res.resize(size_t(cparams.n_batch) * n_embd);
        std::copy_n(rows, size_t(n_tokens_total) * n_embd, bifocal_res.begin());
    }
    cparams.dflash_bifocal_res = rows ? bifocal_res.data() : nullptr;
    return true;
}

static const ggml_bifocal_ops * bifocal_backend_ops(ggml_backend_t backend) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    auto get_ops = reg ? (ggml_backend_bifocal_get_ops_t)
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_bifocal_get_ops") : nullptr;
    return get_ops ? get_ops() : nullptr;
}

bool llama_context::bifocal_gpu_attach(llama_context & draft, int32_t layer, const ggml_bifocal_gpu_config & cfg) {
    const auto & hp = model.hparams;
    if (bifocal_gpu || draft.cparams.dflash_bifocal_res_dev || draft.cparams.dflash_bifocal_res ||
            draft.model.arch != LLM_ARCH_DFLASH || cfg.hidden <= 0 || uint32_t(cfg.hidden) != draft.model.hparams.n_embd ||
            layer < 0 || uint32_t(layer) >= hp.n_layer() || cfg.n_kv_heads <= 0 || cfg.head_dim <= 0 || cfg.group <= 0 ||
            hp.n_head(layer) != int64_t(cfg.n_kv_heads) * cfg.group || hp.n_head_kv(layer) != uint32_t(cfg.n_kv_heads) ||
            hp.n_embd_head_k(layer) != uint32_t(cfg.head_dim) || hp.n_embd_head_v(layer) != uint32_t(cfg.head_dim) ||
            cfg.n_seq_max <= 0 || uint32_t(cfg.n_seq_max) > std::min(cparams.n_seq_max, draft.cparams.n_seq_max) ||
            cfg.near_window <= 0 || cfg.far_slots <= 0 || cfg.refresh_stride <= 0 || cfg.q_ring_cap != 64 ||
            2LL * cfg.refresh_stride - 1 > cfg.q_ring_cap || !cfg.k_adapter || !cfg.res_out ||
            !(cfg.attention_scale > 0) || !std::isfinite(cfg.attention_scale) ||
            (cfg.version != 1 && cfg.version != 2) ||
            (cfg.version == 2 && (!cfg.alpha_gate || !cfg.slot_gate || cfg.max_slots_gate < 1 ||
             cfg.max_slots_gate > 64 || !(cfg.res_norm_eps > 0) || !std::isfinite(cfg.res_norm_eps)))) {
        return false;
    }
    auto * kv = attention_caches(memory.get()).first;
    ggml_bifocal_kv_view view;
    if (!kv || !kv->get_layer_device_view(0, layer, view) ||
            cfg.head_dim % ggml_blck_size(view.k_tensor->type) != 0 ||
            cfg.head_dim % ggml_blck_size(view.v_tensor->type) != 0 ||
            (view.attn_rot_k && cfg.head_dim % view.rot_block_k != 0) ||
            (view.attn_rot_v && cfg.head_dim % view.rot_block_v != 0)) {
        return false;
    }
    auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(view.k_tensor->buffer));
    if (!dev || (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU &&
                 ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_IGPU) ||
            dev != ggml_backend_buft_get_device(ggml_backend_buffer_get_type(view.v_tensor->buffer))) {
        return false;
    }
    auto gpu = std::make_unique<bifocal_gpu_context>();
    for (auto & b : backends) {
        if (ggml_backend_get_device(b.get()) == dev) {
            gpu->target_backend = b.get();
            break;
        }
    }
    for (auto & b : draft.backends) {
        if (ggml_backend_get_device(b.get()) == dev) {
            gpu->draft_backend = b.get();
            break;
        }
    }
    if (!gpu->target_backend || !gpu->draft_backend) {
        return false;
    }
    gpu->ops = bifocal_backend_ops(gpu->target_backend);
    if (!gpu->ops || !bifocal_backend_ops(gpu->draft_backend) || !gpu->ops->create || !gpu->ops->destroy ||
            !gpu->ops->reset_seq || !gpu->ops->capture_q_async || !gpu->ops->update_cells_async ||
            !gpu->ops->compute_step_async) {
        return false;
    }
    gpu->ready.reset(ggml_backend_event_new(dev));
    gpu->consumed.reset(ggml_backend_event_new(dev));
    if (!gpu->ready || !gpu->consumed) {
        return false;
    }
    ggml_context_ptr ctx(ggml_init({ 2 * ggml_tensor_overhead(), nullptr, true }));
    if (!ctx) {
        return false;
    }
    auto * res = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, cfg.hidden, draft.cparams.n_batch);
    ggml_set_name(res, "dflash_bifocal_res_dev");
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(),
            ggml_backend_get_default_buffer_type(gpu->draft_backend)));
    if (!buf || ggml_backend_buffer_is_host(buf.get())) {
        return false;
    }
    gpu->residual = res;
    gpu->seqs.resize(cfg.n_seq_max);
    gpu->near_window = cfg.near_window;
    gpu->refresh_stride = cfg.refresh_stride;
    gpu->ring_cap = cfg.q_ring_cap;
    gpu->state = gpu->ops->create(gpu->target_backend, &cfg);
    if (!gpu->state || !set_bifocal_capture(layer, cfg.q_ring_cap, hp.n_head(layer), cfg.n_kv_heads, cfg.head_dim)) {
        return false;
    }
    bifocal_gpu = std::move(gpu);
    draft.bifocal_res_dev_ctx = std::move(ctx);
    draft.bifocal_res_dev_buf = std::move(buf);
    draft.cparams.dflash_bifocal_res_dev = res;
    draft.cparams.dflash_bifocal_res_offset = 0;
    return true;
}

void llama_context::bifocal_gpu_detach(llama_context & draft) {
    if (!bifocal_gpu || draft.cparams.dflash_bifocal_res_dev != bifocal_gpu->residual) {
        return;
    }
    ggml_backend_synchronize(bifocal_gpu->target_backend);
    ggml_backend_synchronize(bifocal_gpu->draft_backend);
    bifocal_gpu.reset();
    set_bifocal_capture(-1, 0, 0, 0, 0);
    draft.graph_cache_reset();
    draft.cparams.dflash_bifocal_res_dev = nullptr;
    draft.cparams.dflash_bifocal_res_offset = 0;
    draft.bifocal_res_dev_buf.reset();
    draft.bifocal_res_dev_ctx.reset();
}

void llama_context::bifocal_gpu_reset_seq(llama_seq_id seq) {
    if (bifocal_gpu && size_t(seq) < bifocal_gpu->seqs.size()) {
        bifocal_gpu->ops->reset_seq(bifocal_gpu->state, seq);
        bifocal_gpu->seqs[seq] = {};
    }
}

int32_t llama_context::bifocal_gpu_debug_get_slots(llama_seq_id seq, int32_t * out, int32_t capacity) {
    if (!bifocal_gpu || size_t(seq) >= bifocal_gpu->seqs.size() || !bifocal_gpu->ops->debug_get_slots ||
            !out || capacity < 1) {
        return 0;
    }
    return bifocal_gpu->ops->debug_get_slots(bifocal_gpu->state, bifocal_gpu->target_backend, seq, out, capacity);
}

bool llama_context::bifocal_gpu_prepare_batch(llama_context & draft, const llama_seq_id * ids,
        const int32_t * lengths, const int32_t * offsets, const int32_t * blocks, int32_t count) {
    auto * dst = draft.cparams.dflash_bifocal_res_dev;
    auto * kv = attention_caches(memory.get()).first;
    if (!bifocal_gpu || dst != bifocal_gpu->residual || !kv || !ids || !lengths || !offsets || !blocks || count <= 0 ||
            size_t(count) > bifocal_gpu->seqs.size()) {
        return false;
    }
    auto & gpu = *bifocal_gpu;
    auto * backend = gpu.target_backend;
    // The target produces the residual. The previous draft must finish reading it before reuse.
    ggml_backend_event_record(gpu.consumed.get(), gpu.draft_backend);
    ggml_backend_event_wait(backend, gpu.consumed.get());
    for (int i = 0; i < count; ++i) {
        const auto id = ids[i];
        const int32_t length = lengths[i];
        if (size_t(id) >= gpu.seqs.size() || length < 0 || offsets[i] < 0 || blocks[i] <= 0 ||
                int64_t(offsets[i]) + blocks[i] > dst->ne[1]) {
            return false;
        }
        auto & seq = gpu.seqs[id];
        const int32_t refresh = length - length % gpu.refresh_stride;
        const bool zero_only = refresh <= gpu.near_window;
        ggml_bifocal_kv_view view = {};
        int32_t recent[64];
        int32_t n_recent = 0;
        int32_t anchor = -1;
        if (zero_only) {
            if (!seq.cells.empty()) {
                bifocal_gpu_reset_seq(id);
            }
            seq.cached_refresh = -1;
        } else {
            const int32_t prev_len = seq.cells.size();
            int32_t dirty;
            if (!kv->get_layer_device_view(id, bifocal_il, view) ||
                    !kv->read_layer_pos_cells(id, length, seq.cells, dirty)) {
                seq.cached_refresh = -1;
                return false;
            }
            if (length <= prev_len || dirty < seq.cached_refresh) {
                seq.cached_refresh = -1;
            }
            if (dirty < length && !gpu.ops->update_cells_async(gpu.state, backend, id, seq.cells.data(), dirty, length)) {
                seq.cells.clear();
                seq.cached_refresh = -1;
                return false;
            }
            auto it = seq.ring.find(length - 1);
            if (it == seq.ring.end()) {
                return false;
            }
            anchor = it->second.slot;
            if (seq.cached_refresh != refresh) {
                for (int p = std::max(0, refresh - gpu.refresh_stride); p < refresh; ++p) {
                    it = seq.ring.find(p);
                    if (it == seq.ring.end()) {
                        return false;
                    }
                    recent[n_recent++] = it->second.slot;
                }
            }
        }
        if (!gpu.ops->compute_step_async(gpu.state, backend, id, &view, zero_only,
                !zero_only && seq.cached_refresh != refresh, length, refresh, recent, n_recent, anchor,
                dst, offsets[i], blocks[i])) {
            seq.cached_refresh = -1;
            return false;
        }
        if (!zero_only) {
            seq.cached_refresh = refresh;
        }
    }
    ggml_backend_event_record(gpu.ready.get(), backend);
    ggml_backend_event_wait(gpu.draft_backend, gpu.ready.get());
    return true;
}

bool llama_context::set_bifocal_capture(int32_t layer, uint32_t history, uint32_t heads, uint32_t kv_heads, uint32_t dim) {
    if (bifocal_gpu) {
        return false;
    }
    const auto & hp = model.hparams;
    if (layer >= 0 && (!history || uint32_t(layer) >= hp.n_layer() || hp.n_head(layer) != heads ||
            hp.n_head_kv(layer) != kv_heads || hp.n_embd_head_k(layer) != dim || hp.n_embd_head_v(layer) != dim ||
            !attention_caches(memory.get()).first)) {
        return false;
    }
    bifocal_il = layer;
    bifocal_history = history;
    bifocal_q_name = "Qcur-" + std::to_string(layer);
    bifocal_q.clear();
    if (layer >= 0) {
        bifocal_q.resize(cparams.n_seq_max);
    }
    graph_cache_reset();
    return true;
}

void llama_context::capture_bifocal_q(ggml_cgraph * gf, const llama_ubatch & ubatch) {
    auto * t = ggml_graph_get_tensor(gf, "bifocal_query");
    if (!t || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[2] != ubatch.n_tokens) {
        return;
    }
    if (bifocal_gpu) {
        auto & gpu = *bifocal_gpu;
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            for (int j = 0; j < ubatch.n_seq_id[i]; ++j) {
                const auto id = ubatch.seq_id[i][j];
                if (size_t(id) >= gpu.seqs.size()) {
                    continue;
                }
                auto & seq = gpu.seqs[id];
                const llama_pos pos = ubatch.pos[i];
                if (pos == 0 || pos < seq.cached_refresh - gpu.near_window) {
                    // Rewritten far keys can reuse physical cells with old projections.
                    bifocal_gpu_reset_seq(id);
                } else if (size_t(pos) < seq.cells.size()) {
                    // A near rollback keeps the committed Q prefix needed by the next refresh.
                    seq.cached_refresh = -1;
                }
                auto & ring = seq.ring;
                ring.erase(ring.lower_bound(pos), ring.end());
                const int32_t slot = ring.empty() ? 0 : (ring.rbegin()->second.slot + 1) % gpu.ring_cap;
                if (ring.size() == size_t(gpu.ring_cap)) {
                    ring.erase(ring.begin());
                }
                ring[pos] = { slot, int32_t(i) };
            }
        }
        // Emit each destination once, even for long prefills and repeated positions.
        std::vector<int32_t> rows, ids, slots;
        for (size_t id = 0; id < gpu.seqs.size(); ++id) {
            for (auto & item : gpu.seqs[id].ring) {
                auto & entry = item.second;
                if (entry.src_row >= 0) {
                    rows.push_back(entry.src_row);
                    ids.push_back(id);
                    slots.push_back(entry.slot);
                    entry.src_row = -1;
                }
            }
        }
        if (!rows.empty() && (ggml_backend_sched_get_tensor_backend(sched.get(), t) != gpu.target_backend ||
                !gpu.ops->capture_q_async(gpu.state, gpu.target_backend, t, rows.data(), ids.data(),
                        slots.data(), int32_t(rows.size())))) {
            for (auto id : ids) {
                gpu.seqs[id].ring.clear();
            }
            LLAMA_LOG_ERROR("%s: BIFOCAL device Q capture failed\n", __func__);
        }
        return;
    }
    const size_t width = t->ne[0] * t->ne[1];
    std::vector<float> rows(ggml_nelements(t));
    ggml_backend_sched_synchronize(sched.get());
    ggml_backend_tensor_get(t, rows.data(), 0, ggml_nbytes(t));
    // Keep the previous committed suffix even when verification later rejects the entire draft.
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        for (int j = 0; j < ubatch.n_seq_id[i]; ++j) {
            const auto seq = ubatch.seq_id[i][j];
            if (size_t(seq) >= bifocal_q.size()) {
                continue;
            }
            auto & cache = bifocal_q[seq];
            const llama_pos pos = ubatch.pos[i];
            cache.erase(cache.lower_bound(pos), cache.end());
            cache[pos].assign(rows.data() + i * width, rows.data() + (i + 1) * width);
            while (cache.size() > size_t(bifocal_history) + cparams.n_batch) {
                cache.erase(cache.begin());
            }
        }
    }
}

bool llama_context::read_bifocal_q(llama_seq_id seq, llama_pos p0, llama_pos p1, float * q, size_t capacity) const {
    if (!q || size_t(seq) >= bifocal_q.size() || p0 < 0 || p1 <= p0) {
        return false;
    }
    const auto & cache = bifocal_q[seq];
    for (auto pos = p0; pos < p1; ++pos) {
        auto it = cache.find(pos);
        if (it == cache.end() || it->second.size() > capacity) {
            return false;
        }
        q = std::copy(it->second.begin(), it->second.end(), q);
        capacity -= it->second.size();
    }
    return true;
}

void llama_context::set_dflash_dev_select(bool enable) {
    if (cparams.dflash_dev_select == enable) {
        return;
    }
    cparams.dflash_dev_select = enable;
    graph_cache_reset();
}

bool llama_context::set_ink2_dev_ring(bool enable, uint32_t ring_rows) {
    if (!enable) {
        cparams.ink2_dev_ring            = nullptr;
        cparams.ink2_dev_ring_rows       = 0;
        cparams.ink2_dev_ring_read_slots = nullptr;
        cparams.ink2_dev_ring_read_n     = 0;
        ink2_ring_buf.reset();
        ink2_ring_ctx.reset();
        graph_cache_reset();
        return true;
    }
    if (model.arch != LLM_ARCH_DFLASH || !model.hparams.inkling2_dspark) {
        LLAMA_LOG_WARN("%s: ink2 dev ring requires an Inkling2 DSpark draft model\n", __func__);
        return false;
    }
    if (ring_rows < 2 || cparams.n_seq_max == 0) {
        return false;
    }
    if (cparams.ink2_dev_ring != nullptr) {
        return (uint32_t) cparams.ink2_dev_ring_rows == ring_rows;
    }
    ggml_backend_t backend = backend_cpu;
    for (auto & b : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(b.get());
        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            backend = b.get();
            break;
        }
    }
    if (!backend) {
        return false;
    }
    const int64_t total_rows = (int64_t) cparams.n_seq_max * (int64_t) ring_rows;
    ggml_init_params ip = { ggml_tensor_overhead() * 2, nullptr, true };
    ink2_ring_ctx.reset(ggml_init(ip));
    ggml_tensor * t = ggml_new_tensor_2d(ink2_ring_ctx.get(), GGML_TYPE_F32, model.hparams.n_embd, total_rows);
    ggml_set_name(t, "ink2_dev_ring");
    ink2_ring_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(
            ink2_ring_ctx.get(), ggml_backend_get_default_buffer_type(backend)));
    if (!ink2_ring_buf) {
        ink2_ring_ctx.reset();
        return false;
    }
    ggml_backend_buffer_clear(ink2_ring_buf.get(), 0);
    cparams.ink2_dev_ring            = t;
    cparams.ink2_dev_ring_rows       = (int32_t) ring_rows;
    cparams.ink2_dev_ring_read_slots = nullptr;
    cparams.ink2_dev_ring_read_n     = 0;
    graph_cache_reset();
    LLAMA_LOG_INFO("%s: Inkling2 DSpark dev_ring on: %s buffer [%lld, %lld] (%.3f MiB, n_seq_max=%u, ring_rows=%u) [DF2-SINGLE-SYNC-RING-1]\n",
            __func__, ggml_backend_name(backend), (long long) model.hparams.n_embd, (long long) total_rows,
            ggml_backend_buffer_get_size(ink2_ring_buf.get()) / 1048576.0,
            cparams.n_seq_max, ring_rows);
    return true;
}

void llama_context::set_ink2_dev_ring_read_slots(const int32_t * slots, uint32_t n) {
    cparams.ink2_dev_ring_read_slots = slots;
    cparams.ink2_dev_ring_read_n     = n;
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (model.arch == LLM_ARCH_MOBIUS_FLASH || cparams.causal_attn == value) {
        return;
    }

    cparams.causal_attn = value;

    sched_need_reserve = true;
}

void llama_context::set_warmup(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.warmup == value) {
        return;
    }

    cparams.warmup = value;

    // warmups are usually with small batches, so no need to reserve
    //sched_need_reserve = true;

    // the warmup graph uses all experts, and the reuse check does not compare cparams.warmup
    if (gf_res_catchup) {
        gf_res_catchup->reset();
    }
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    if (sampler && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        static bool warned = false;
        if (!warned) {
            LLAMA_LOG_WARN("%s: backend sampling not supported with SPLIT_MODE_TENSOR; using CPU\n", __func__);
            warned = true;
        }
        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }
        sampling.samplers.erase(seq_id);
        return false;
    }

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft);

        sampling.samplers[seq_id] = sampler;

        sched_need_reserve = true;

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }

        sampling.samplers.erase(seq_id);

        return false;
    }

    sampling.samplers.erase(seq_id);

    sched_need_reserve = true;

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

void llama_context::graph_cache_reset() {
    if (gf_res_prev) {
        gf_res_prev->reset();
    }
    if (gf_res_catchup) {
        gf_res_catchup->reset();
    }
    gf_res_cache.clear();
    gf_sched_cache.clear();
}

void llama_context::mtp_catchup_swap() {
    std::swap(sched,       sched_catchup);
    std::swap(gf_res_prev, gf_res_catchup);
}

bool llama_context::mtp_catchup_begin(const llama_ubatch & ubatch) {
    // a draft step reads every row it decodes, a catch-up at most the last one of each sequence
    // larger ubatches (the prompt) stay on the main scheduler, which is reserved for them
    if (!mtp_graph_cache || ubatch.n_tokens > mtp_catchup_max_tokens || n_outputs >= ubatch.n_tokens ||
            cparams.pipeline_parallel || moe_cache || mmap_eviction_enabled) {
        return false;
    }

    if (!sched_catchup) {
        const size_t max_nodes = graph_max_nodes(mtp_catchup_max_tokens);

        gf_res_catchup.reset(new llm_graph_result(max_nodes));
        sched_catchup.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, false, cparams.op_offload));
        ggml_backend_sched_set_copy_callback(sched_catchup.get(), sched_copy_experts, this);

        LLAMA_LOG_INFO("%s: separate graph slot for the MTP catch-up (LLAMA_MTP_GRAPH_CACHE_W32K=0 disables)\n", __func__);
    }

    mtp_catchup_swap();

    return true;
}

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    // C17-FIX-LAZY: a deferred logits download must complete BEFORE this ubatch's graph is reset/rebuilt
    // (graph_compute's flush runs after the rebuild, when the tensor may already belong to the new graph)
    if (logits_lazy_t != nullptr) {
        synchronize();
        logits_lazy_flush();
    }
    // DF2-DRAFT-SHARED-COMPUTE-BUF-1: the peer's work in the shared buffers must be finished before we overwrite them
    if (share_parent) {
        share_parent->synchronize();
    }
    if (share_child) {
        share_child->synchronize();
    }
    if (getenv("GGML_FUSED_DUMP_GLAYERS") != NULL && ubatch.token != nullptr && ubatch.n_tokens == 1) {
        fprintf(stderr, "process_ubatch: ubatch.token[0]=%d (0x%x) pos=%lld n_tokens=%lld\n",
                ubatch.token[0], (unsigned) ubatch.token[0], (long long) ubatch.pos[0], (long long) ubatch.n_tokens);
    }
#ifdef GGML_CPU_PROF
    const int64_t t_phase0 = ggml_time_us();
#endif
    if (mctx && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }
#ifdef GGML_CPU_PROF
    const int64_t t_mctx = ggml_time_us();
#endif

    // A seal or rollback changes the precision of indexer keys without rewriting their cells.
    if (model.arch == LLM_ARCH_QWEN4EXP && mctx) {
        auto * indexed = dynamic_cast<llama_memory_hybrid_idx *>(memory.get());
        auto * idx = indexed ? indexed->get_mem_idx() : nullptr;
        if (idx && idx->get_exact_tail() && indexed->get_idxk()) {
            const llama_pos first = ubatch.pos[0] - (llama_pos) idx->get_exact_tail();
            indexed->get_idxk()->on_write(idx->get_seq_stream(ubatch.seq_id[0][0]), first);
            if (indexed->qsa_ms_enabled()) {
                for (const auto & it : indexed->get_idxk()->state) {
                    indexed->qsa_ms_drop_rows(it.first);
                }
            }
        }
    }

    auto * res = gf_res_prev.get();
    auto * gf  = res->get_gf();

    // the fused decode fast path (INF-64): single-token decode on a fully
    // CPU-resident model runs the fused layer functions instead of the graph;
    // any failure falls through to the graph path below
    // it is OPT-IN (default OFF since champion C5): it runs only with
    // GGML_FUSED_DECODE_ON=1 and without GGML_FUSED_DECODE_OFF (OFF wins), see
    // llama_fused_decode_env_enabled(); on the real UD-IQ4_XS Q38FN model it was
    // measured to diverge from the graph and to be ~20x slower (FD-DIV-1a), and a
    // second fused-MoE defect is open (FD-DIV-1b, INF-67)
    // the fused path produces logits only; it exports no t_h_nextn, so an MTP
    // draft target must stay on the graph path or the draft head sees no hidden state
    // EXL3 weights need the matrix executor's aux sources; the fused path calls vec_dot directly
    // it also needs a previous graph with a logits row to write into, which a
    // zero-output ubatch does not leave behind; that case takes the graph path
    if (kvq_dump) {
        kvq_dump->on_ubatch_begin();
    }
    if (gatesight) {
        gatesight->on_ubatch_begin(ubatch);
    }

    if (llama_fused_decode_env_enabled() && !has_exact_tail(memory.get()) && !kvq_dump && !shared_compute_buffers_active() && !cparams.rs_replay /* [RS-REPLAY] fused decode bypasses the replay graph */ && !moe_cache && model.supports_fused_decode() && model.exl3_aux.empty() && model.hdmd.rot.empty() &&
            gtype == LLM_GRAPH_TYPE_DEFAULT && !cparams.embeddings_nextn &&
            ubatch.n_tokens == 1 && ubatch.n_seqs == 1 && ubatch.token != nullptr &&
            llama_fused_decode_prev_logits_ok(res->get_logits(), model.vocab.n_tokens())) {
        // snapshot the previous graph's per-layer inputs (the fused path may
        // compare against them for layer-level isolation; the reset clears them)
        const int64_t n_layers = model.hparams.n_layer();
        std::vector<const ggml_tensor *> prev_inp(n_layers + 2);
        for (int64_t il = 0; il <= n_layers; il++) {
            prev_inp[il] = res->get_layer_inp((int) il);
        }
        prev_inp[n_layers + 1] = res->get_logits();
        res->reset();
        if (model.fused_decode(ubatch, mctx, res, cparams, prev_inp.data())) {
            n_fused_decode++;
            ret = GGML_STATUS_SUCCESS;
            return res;
        }
    }

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    auto gparams = graph_params(res, ubatch, mctx, gtype);

    // OPT-146: on a miss of the previous graph, look for a compatible graph in the multi-slot cache.
    // every cached graph keeps the scheduler that split and allocated it, so a hit swaps both in and
    // runs exactly like the reuse of the previous graph (no build, no sched reset/split/alloc)
    bool cache_hit = false;
    // OPT-318 W67-04: remember the active-result probe verdict; valid only while res/gparams are unchanged
    int active_reuse_verdict = -1;
    // A pool grow invalidates every older graph. Check before probing its inputs.
    bool share_stale = ggml_backend_sched_buffers_stale(sched.get());
    const bool use_cache = graph_cache_slots > 1 && !mmap_eviction_enabled && !graph_reuse_disable && !share_stale;
    if (use_cache) {
        active_reuse_verdict = res->can_reuse(gparams) ? 1 : 0;
    }
    if (use_cache && active_reuse_verdict == 0) {
        active_reuse_verdict = -1; // the cache branch may swap res/sched: discard the verdict
        for (size_t i = 0; i < gf_res_cache.size(); ++i) {
            if (!ggml_backend_sched_buffers_stale(gf_sched_cache[i].get()) && gf_res_cache[i]->can_reuse(gparams)) {
                // the hit becomes active, the previous graph + scheduler go to the front of the LRU
                llm_graph_result_ptr   hit_res   = std::move(gf_res_cache[i]);
                ggml_backend_sched_ptr hit_sched = std::move(gf_sched_cache[i]);
                gf_res_cache  .erase(gf_res_cache  .begin() + i);
                gf_sched_cache.erase(gf_sched_cache.begin() + i);
                gf_res_cache  .insert(gf_res_cache  .begin(), std::move(gf_res_prev));
                gf_sched_cache.insert(gf_sched_cache.begin(), std::move(sched));
                if (dflash_dual_arena) {
                    // All slots use the same backends. Drain the outgoing slot once.
                    ggml_backend_sched_synchronize(gf_sched_cache.front().get());
                }
                gf_res_prev = std::move(hit_res);
                sched       = std::move(hit_sched);
                cache_hit = true;
                break;
            }
        }
        if (!cache_hit) {
            // the graph will be rebuilt below: keep the previous one (if it holds a graph) with its
            // scheduler, and build into a free slot (or the least recently used one)
            const bool prev_valid = res->get_gf() != nullptr && ggml_graph_n_nodes(res->get_gf()) > 0 && res->has_inputs();
            if (prev_valid) {
                llm_graph_result_ptr   fresh_res;
                ggml_backend_sched_ptr fresh_sched;
                if (gf_res_cache.size() + 1 >= graph_cache_slots) {
                    fresh_res   = std::move(gf_res_cache.back());
                    fresh_sched = std::move(gf_sched_cache.back());
                    gf_res_cache  .pop_back();
                    gf_sched_cache.pop_back();
                } else {
                    fresh_res.reset(new llm_graph_result(graph_cache_max_nodes));
                    fresh_sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
                                graph_cache_max_nodes, false, cparams.op_offload));
                    ggml_backend_sched_set_copy_callback(fresh_sched.get(), sched_copy_experts, this);
                    if (dflash_dual_arena && !ggml_backend_sched_share_buffers(fresh_sched.get(), sched.get())) {
                        LLAMA_LOG_WARN("%s: DFlash dual arena: cannot share buffers, using private ones\n", __func__);
                    }
                }
                if (dflash_dual_arena) {
                    // both arenas alias one pool and run on the same stream; drain before switching
                    ggml_backend_sched_synchronize(sched.get());
                }
                gf_res_cache  .insert(gf_res_cache  .begin(), std::move(gf_res_prev));
                gf_sched_cache.insert(gf_sched_cache.begin(), std::move(sched));
                gf_res_prev = std::move(fresh_res);
                sched       = std::move(fresh_sched);
                share_stale = ggml_backend_sched_buffers_stale(sched.get());
            }
            n_graph_cache_miss++;
        }
        res = gf_res_prev.get();
        gf  = res->get_gf();
        gparams.res = res; // the active result object may have changed: build into it, not into a cached one
        gparams.sched = sched.get(); // likewise for the active scheduler
    }

    if (share_stale && res->has_inputs()) {
        n_share_stale_rebuilds++;
    }

    bool reused = true;
    if (cache_hit) {
        ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);
        n_graph_cache_hits++;
    } else if (!share_stale && !graph_reuse_disable &&
               ((active_reuse_verdict == 1 && llama_cpu_sched_output_fast()) || res->can_reuse(gparams))) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        // with pipeline parallelism, the previous graph_compute_async may still be running
        // on the GPU. we must synchronize before set_inputs to avoid overwriting input tensors
        // that the previous compute is still reading.
        if (cparams.pipeline_parallel) {
            ggml_backend_sched_synchronize(sched.get());
        }

        n_reused++;
    } else {
        reused = false;
        res->reset();

        ggml_backend_sched_reset(sched.get());
        if (!mmap_eviction_enabled) {
            ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);
        }

        //const auto t_start_us = ggml_time_us();

        gf = model.build_graph(gparams);

        //LLAMA_LOG_INFO("graph build time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }

        if (bifocal_il >= 0) {
            for (int i = ggml_graph_n_nodes(gf) - 1; i >= 0; --i) {
                auto * q = ggml_graph_node(gf, i);
                if (q->op == GGML_OP_ROPE && bifocal_q_name == q->name) {
                    ggml_set_name(q, "bifocal_query");
                    ggml_set_output(q);
                    break;
                }
            }
        }

        if (model.arch == LLM_ARCH_QWEN4EXP && has_exact_tail(memory.get())) {
            preserve_qsa_inputs(gf);
        }

        if (mmap_eviction_enabled) {
            if (!prepare_mmap_eviction_plan(gf)) {
                LLAMA_LOG_ERROR("%s: failed to prove mapped tensor last-use boundaries; refusing experimental eviction\n", __func__);
                ret = GGML_STATUS_FAILED;
                return nullptr;
            }
            ggml_backend_sched_set_eval_callback(sched.get(), llama_mmap_eviction_callback, this);
        }

        // Split only once. alloc_graph reserves fresh/stale pools from that split.
        // A separate reserve rewrites src edges to copies destroyed by the next split.
        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }
    }

    if (dflash_stats && gtype != LLM_GRAPH_TYPE_ENCODER) {
        dflash_stats->record(!ubatch.token, reused);
    }

    // KVC-GATESIGHT-HIPGRAPH-SAFE-CAPTURE-1: per-ubatch callback; decode/verify ubatches run with the caller's callback (usually none)
    if (!mmap_eviction_enabled && gatesight) {
        const bool gs_cap = gatesight->is_ubatch_active();
        ggml_backend_sched_set_eval_callback(sched.get(),
            gs_cap ? llama_gatesight_capture::eval_callback : gatesight->prev_cb,
            gs_cap ? gatesight.get()                        : gatesight->prev_ud);
    }

    // set the input data for the input tensors
    {
        //const auto t_start_us = ggml_time_us();

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        res->set_inputs(&ubatch);
        if (getenv("GGML_FUSED_DUMP_GLAYERS") != NULL && ubatch.n_tokens == 1) {
            const ggml_tensor * tk = res->get_inp_tokens();
            fprintf(stderr, "after set_inputs: inp_tokens raw bytes: %02x %02x %02x %02x (ubatch token %d)\n",
                    ((const uint8_t *) tk->data)[0], ((const uint8_t *) tk->data)[1],
                    ((const uint8_t *) tk->data)[2], ((const uint8_t *) tk->data)[3],
                    ubatch.token[0]);
        }

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }
#ifdef GGML_CPU_PROF
    const int64_t t_inputs = ggml_time_us();
#endif

    if (getenv("GGML_FUSED_DUMP_GLAYERS") != NULL && ubatch.n_tokens == 1) {
        const ggml_tensor * tk = res->get_inp_tokens();
        fprintf(stderr, "before compute: inp_tokens %02x %02x %02x %02x (data %p flags %u view_src %p)\n",
                ((const uint8_t *) tk->data)[0], ((const uint8_t *) tk->data)[1],
                ((const uint8_t *) tk->data)[2], ((const uint8_t *) tk->data)[3], (void *) tk->data,
                tk->flags, (void *) tk->view_src);
        ggml_cgraph * gf = (ggml_cgraph *) res->get_gf();
        fprintf(stderr, "graph n_nodes=%d\n", ggml_graph_n_nodes(gf));
        for (int i = 0; i < ggml_graph_n_nodes(gf) && i < 300; i++) {
            const ggml_tensor * nd = ggml_graph_node(gf, i);
            if (nd->data == tk->data && nd != tk) {
                fprintf(stderr, "ALIAS i=%d op=%s name=%s size=%zu nbytes=%zu\n", i, ggml_op_name(nd->op), nd->name,
                        (size_t) ggml_nbytes(nd), (size_t) ggml_nbytes(nd));
            }
        }
        for (int i = 0; i < 26; i++) {
            const ggml_tensor * nd = ggml_graph_node(gf, i);
            const char * nm = nd->name[0] ? nd->name : ggml_op_name(nd->op);
            fprintf(stderr, "node %d op=%-16s name=%-30s data=%p\n", i, ggml_op_name(nd->op), nm, (void *) nd->data);
        }
        {
            const ggml_tensor * nd = ggml_graph_node(gf, 21);
            fprintf(stderr, "node21: src0=%s data=%p | src1=%s data=%p | out data=%p shape %lld x %lld type=%d\n",
                    nd->src[0] ? nd->src[0]->name : "-", (void *) (nd->src[0] ? nd->src[0]->data : nullptr),
                    nd->src[1] ? nd->src[1]->name : "-", (void *) (nd->src[1] ? nd->src[1]->data : nullptr),
                    (void *) nd->data, (long long) nd->ne[0], (long long) nd->ne[1], (int) nd->type);
        }
        for (int i = 19; i <= 21; i++) {
            const ggml_tensor * nd = ggml_graph_node(gf, i);
            fprintf(stderr, "node%d: op=%s ne=%lldx%lldx%lldx%lld data=%p | src1=%s ne=%lldx%lld data=%p\n",
                    i, ggml_op_name(nd->op), (long long) nd->ne[0], (long long) nd->ne[1],
                    (long long) nd->ne[2], (long long) nd->ne[3], (void *) nd->data,
                    nd->src[1] ? nd->src[1]->name : "-",
                    nd->src[1] ? (long long) nd->src[1]->ne[0] : -1,
                    nd->src[1] ? (long long) nd->src[1]->ne[1] : -1,
                    (void *) (nd->src[1] ? nd->src[1]->data : nullptr));
        }
        const ggml_tensor * lf7 = ggml_graph_node(gf, 18)->src[0];
        if (lf7) {
            const uint8_t * b = (const uint8_t *) lf7->data;
            fprintf(stderr, "leaf7 name=%s data=%p first bytes: %02x %02x %02x %02x | i32 %d %d | ne %lldx%lld\n",
                    lf7->name, (void *) lf7->data, b[0], b[1], b[2], b[3],
                    ((const int32_t *) lf7->data)[0], ((const int32_t *) lf7->data)[1],
                    (long long) lf7->ne[0], (long long) lf7->ne[1]);
        }
        for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
            const ggml_tensor * nd = ggml_graph_node(gf, i);
            if (nd->data == tk->data) {
                fprintf(stderr, "NODE %d type=%s name=%s data == inp_tokens data!\n", i, ggml_op_name(nd->op), nd->name);
            }
        }
    }
    const auto status = graph_compute(res->get_gf(), ubatch.needs_batch_threads());
    if (getenv("GGML_FUSED_DUMP_GLAYERS") != NULL && ubatch.n_tokens == 1) {
        const ggml_tensor * tk = res->get_inp_tokens();
        fprintf(stderr, "after compute:  inp_tokens %02x %02x %02x %02x\n",
                ((const uint8_t *) tk->data)[0], ((const uint8_t *) tk->data)[1],
                ((const uint8_t *) tk->data)[2], ((const uint8_t *) tk->data)[3]);
    }
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        ret = status;
        return nullptr;
    }
    if (bifocal_il >= 0) {
        capture_bifocal_q(res->get_gf(), ubatch);
    }
#ifdef GGML_CPU_PROF
    const int64_t t_graph = ggml_time_us();
    // DS41-C4: these three spans used to be printed per ubatch and never summed, so they could
    // not be compared with anything.  They are now accumulated by phase name and land in the
    // host-profile JSON next to the per-node profile; the per-ubatch line is opt-in because on
    // decode it is one stderr write per token.
    if (llama_host_prof_enabled()) {
        const bool decode = ubatch.n_tokens == 1;
        llama_host_prof_add("ctx.mctx_apply",             t_mctx   - t_phase0, decode);
        llama_host_prof_add("ctx.build_alloc_set_inputs", t_inputs - t_mctx,   decode);
        llama_host_prof_add("ctx.graph_compute",          t_graph  - t_inputs, decode);
        if (getenv("GGML_CPU_PROF_VERBOSE") != NULL) {
            fprintf(stderr, "[phase_prof] n_tokens=%d mctx_apply=%.3f ms set_inputs=%.3f ms graph_compute=%.3f ms\n",
                    ubatch.n_tokens, (t_mctx - t_phase0)/1e3, (t_inputs - t_mctx)/1e3, (t_graph - t_inputs)/1e3);
        }
    }
#endif

    ret = GGML_STATUS_SUCCESS;

    // INF-64 debug: dump the graph's per-layer outputs (env-gated) for the
    // same-position comparison against the fused decode's layer dump
    if (getenv("GGML_FUSED_DUMP_GLAYERS") != NULL) {
        FILE * f = fopen("/tmp/qwen4exp-builds/g_layers.bin", "wb");
        if (f) {
            const int64_t nl = model.hparams.n_layer();
            for (int64_t il = 0; il + 1 < nl; il++) {
                const ggml_tensor * t = res->get_layer_inp((int) il + 1);
                if (!t || !t->data) {
                    fprintf(stderr, "g_layers: il=%lld missing\\n", (long long) il);
                    fclose(f);
                    return res;
                }
                const int64_t nt = t->ne[1];
                fwrite((const float *) t->data + (nt - 1) * t->ne[0] * t->ne[1], 4, t->ne[0] * t->ne[1], f);
            }
            fclose(f);
        }
        // the first occurrence of each fused-relevant op (layer 0), by op type
        if (res->get_gf()) {
            FILE * f = fopen("/tmp/qwen4exp-builds/g_nodes.bin", "wb");
            if (f) {
                enum ggml_op want[] = {
                    GGML_OP_SSM_CONV, GGML_OP_GATED_DELTA_NET, GGML_OP_MUL_MAT_ID,
                    GGML_OP_DSV4_HC_PRE, GGML_OP_DSV4_HC_COMB, GGML_OP_MEAN_D1,
                    GGML_OP_MOE_TOPK_NORM, GGML_OP_L2_NORM, GGML_OP_MUL_MAT, GGML_OP_COUNT
                };
                const int64_t n_nodes = ggml_graph_n_nodes(res->get_gf());
                const int n_want = 9;
                for (int ni = 0; ni < n_nodes; ni++) {
                    const ggml_tensor * nd = ggml_graph_node(res->get_gf(), (int) ni);
                    if (!nd || !nd->data) continue;
                    if (nd->op == GGML_OP_GET_ROWS && strcmp(ggml_get_name(nd->src[1]), "inp_tokens") == 0) {
                        fprintf(stderr, "inp_tokens data: %d 0x%x (expect 11751)\n",
                                ((const int32_t *) nd->src[1]->data)[0],
                                (unsigned) ((const int32_t *) nd->src[1]->data)[0]);
                    }
                    if (nd->op == GGML_OP_GET_ROWS && nd->src[1] && nd->src[1]->data && nd->src[1]->ne[0] == 1 && ni < 20) {
                        fprintf(stderr, "get_rows[%d] src1=%s src0=%s token=%lld (0x%x)\n",
                                ni, ggml_get_name(nd->src[1]), nd->src[0] ? ggml_get_name(nd->src[0]) : "?",
                                (long long) ((const int32_t *) nd->src[1]->data)[0],
                                (unsigned) ((const int32_t *) nd->src[1]->data)[0]);
                    }
                    if (nd->op == GGML_OP_GET_ROWS && nd->src[0] && strstr(ggml_get_name(nd->src[0]), "per_layer") && nd->src[1]->data) {
                        const int64_t nr = nd->src[1]->ne[0];
                        fprintf(stderr, "graph ple gather: node %d rows[0..2]=%d %d %d nrows=%lld\n",
                                ni,
                                ((const int32_t *) nd->src[1]->data)[0],
                                ((const int32_t *) nd->src[1]->data)[1],
                                ((const int32_t *) nd->src[1]->data)[2],
                                (long long) nr);
                    }
                    if (nd->op == GGML_OP_RMS_NORM && nd->data && ni == 3 && nd->src[0] && nd->src[0]->data && !getenv("GGML_FUSED_NORMSRC") && nd->src[0]->ne[2] == 1) {
                        // dump the full step-1 hc_init (the rms_norm input) + its src chain
                        const ggml_tensor * s0 = nd->src[0];
                        FILE * f = fopen("/tmp/qwen4exp-builds/g_hcinit.bin", "wb");
                        if (f) { fwrite(s0->data, 4, s0->ne[0] * s0->ne[1], f); fclose(f); }
                        if (s0->src[0] && s0->src[0]->src[0] && s0->src[0]->src[0]->src[0] && s0->src[0]->src[0]->src[0]->op == GGML_OP_GET_ROWS) {
                            const ggml_tensor * gr = s0->src[0]->src[0]->src[0];
                            fprintf(stderr, "embedding get_rows: tokens[0]=%lld src0=%s src1=%s ne0=[%lld,%lld]\n",
                                    gr->src[1] && gr->src[1]->data ? (long long) ((const int32_t *) gr->src[1]->data)[0] : -1,
                                    gr->src[0] ? ggml_get_name(gr->src[0]) : "?",
                                    gr->src[1] ? ggml_get_name(gr->src[1]) : "?",
                                    gr->src[0] ? (long long) gr->src[0]->ne[0] : 0,
                                    gr->src[0] ? (long long) gr->src[0]->ne[1] : 0);
                        }
                        fprintf(stderr, "hc_init node: op=%d name=%s src0=%s src1=%s src2=%s src0op=%d src0name=%s src0ne=[%lld,%lld,%lld]\n",
                                (int) nd->op, ggml_get_name(nd),
                                s0->src[0] ? ggml_get_name(s0->src[0]) : "?",
                                s0->src[1] ? ggml_get_name(s0->src[1]) : "?",
                                s0->src[2] ? ggml_get_name(s0->src[2]) : "?",
                                s0->src[0] ? (int) s0->src[0]->op : -1,
                                s0->src[0] ? ggml_get_name(s0->src[0]) : "?",
                                s0->src[0] ? (long long) s0->src[0]->ne[0] : 0,
                                s0->src[0] ? (long long) s0->src[0]->ne[1] : 0,
                                s0->src[0] ? (long long) s0->src[0]->ne[2] : 0);
                    }
                    if (nd->op == GGML_OP_RMS_NORM && nd->data && ni < 30 && !getenv("GGML_FUSED_NORMSRC")) {
                        // the rms_norm output + its eps + the name + the src0's first values
                        const ggml_tensor * s0 = nd->src[0];
                        float eps;
                        memcpy(&eps, nd->op_params, sizeof(eps));
                        fprintf(stderr, "rms_norm[%d] %s eps=%.6g out[0..3]=%.6g %.6g %.6g %.6g src0=%s ne=[%lld,%lld,%lld] src0[0..3]=%.6g %.6g %.6g %.6g\n",
                                ni, ggml_get_name(nd),
                                eps,
                                ((const float *) nd->data)[0], ((const float *) nd->data)[1],
                                ((const float *) nd->data)[2], ((const float *) nd->data)[3],
                                s0 ? ggml_get_name(s0) : "?",
                                s0 ? (long long) s0->ne[0] : 0, s0 ? (long long) s0->ne[1] : 0, s0 ? (long long) s0->ne[2] : 0,
                                s0 && s0->data ? ((const float *) s0->data)[0] : 0,
                                s0 && s0->data ? ((const float *) s0->data)[1] : 0,
                                s0 && s0->data ? ((const float *) s0->data)[2] : 0,
                                s0 && s0->data ? ((const float *) s0->data)[3] : 0);
                    }
                    if (nd->op == GGML_OP_MEAN_D1 && nd->data && nd->src[0] && nd->src[0]->data) {
                        const ggml_tensor * gated = nd->src[0];
                        for (int si = 0; si < 3; si++) {
                            const ggml_tensor * s0 = si == 0 ? gated : (si == 1 ? (gated ? gated->src[0] : nullptr) : (gated ? gated->src[1] : nullptr));
                            if (!s0 || !s0->data) continue;
                            char nm[32];
                            snprintf(nm, sizeof(nm), si == 0 ? "hc_gated" : (si == 1 ? "hc_xn" : "hc_gate"));
                            size_t nm_len = strlen(nm);
                            fwrite(&nm_len, 4, 1, f);
                            fwrite(nm, 1, nm_len, f);
                            uint32_t nmpad = (4 - (nm_len % 4)) % 4;
                            for (uint32_t z = 0; z < nmpad; z++) fputc(0, f);
                            char tag[32];
                            snprintf(tag, sizeof(tag), "%d", (int) s0->op);
                            size_t tlen = strlen(tag);
                            fwrite(&tlen, 4, 1, f);
                            fwrite(tag, 1, tlen, f);
                            uint32_t pad = (4 - (tlen % 4)) % 4;
                            for (uint32_t z = 0; z < pad; z++) fputc(0, f);
                            int64_t ne[4] = { s0->ne[0], s0->ne[1], s0->ne[2], s0->ne[3] };
                            size_t nb[4] = { s0->nb[0], s0->nb[1], s0->nb[2], s0->nb[3] };
                            fwrite(ne, 8, 4, f);
                            fwrite(nb, 8, 4, f);
                            int type = (int) s0->type;
                            fwrite(&type, 4, 1, f);
                            size_t nbytes = ggml_nbytes(s0);
                            fwrite(&nbytes, 8, 1, f);
                            fwrite(s0->data, 1, nbytes, f);
                        }
                    }
                    if ((nd->op == GGML_OP_SSM_CONV || nd->op == GGML_OP_DSV4_HC_PRE) && nd->src[0] && nd->src[0]->data && want[8] == GGML_OP_COUNT) {
                        // dump the src0 (and src1 for the hc pre) as side entries
                        for (int si = 0; si < (nd->op == GGML_OP_DSV4_HC_PRE ? 2 : 1); si++) {
                            const ggml_tensor * s0 = nd->src[si];
                            if (!s0 || !s0->data) continue;
                            char nm[32];
                            if (nd->op == GGML_OP_DSV4_HC_PRE) {
                                snprintf(nm, sizeof(nm), "hcpre_s%d", si);
                            } else {
                                snprintf(nm, sizeof(nm), "conv_window");
                            }
                            size_t nm_len = strlen(nm);
                            fwrite(&nm_len, 4, 1, f);
                            fwrite(nm, 1, nm_len, f);
                            uint32_t nmpad = (4 - (nm_len % 4)) % 4;
                            for (uint32_t z = 0; z < nmpad; z++) fputc(0, f);
                            char tag[32];
                            snprintf(tag, sizeof(tag), "%d", (int) nd->op);
                            size_t tlen = strlen(tag);
                            fwrite(&tlen, 4, 1, f);
                            fwrite(tag, 1, tlen, f);
                            uint32_t pad = (4 - (tlen % 4)) % 4;
                            for (uint32_t z = 0; z < pad; z++) fputc(0, f);
                            int64_t ne[4] = { s0->ne[0], s0->ne[1], s0->ne[2], s0->ne[3] };
                            size_t nb[4] = { s0->nb[0], s0->nb[1], s0->nb[2], s0->nb[3] };
                            fwrite(ne, 8, 4, f);
                            fwrite(nb, 8, 4, f);
                            int type = (int) s0->type;
                            fwrite(&type, 4, 1, f);
                            size_t nbytes = ggml_nbytes(s0);
                            fwrite(&nbytes, 8, 1, f);
                            fwrite(s0->data, 1, nbytes, f);
                        }
                    }
                    for (int k = 0; k < n_want; k++) {
                        if (want[k] != GGML_OP_COUNT && nd->op == want[k]) {
                            const char * nm = ggml_get_name(nd);
                            size_t nm_len = nm ? strlen(nm) : 0;
                            fwrite(&nm_len, 4, 1, f);
                            if (nm_len) fwrite(nm, 1, nm_len, f);
                            uint32_t nmpad = (4 - (nm_len % 4)) % 4;
                            for (uint32_t z = 0; z < nmpad; z++) fputc(0, f);
                            char tag[32];
                            snprintf(tag, sizeof(tag), "%d", (int) nd->op);
                            size_t tlen = strlen(tag);
                            fwrite(&tlen, 4, 1, f);
                            fwrite(tag, 1, tlen, f);
                            uint32_t pad = (4 - (tlen % 4)) % 4;
                            for (uint32_t z = 0; z < pad; z++) fputc(0, f);
                            int64_t ne[4] = { nd->ne[0], nd->ne[1], nd->ne[2], nd->ne[3] };
                            size_t nb[4] = { nd->nb[0], nd->nb[1], nd->nb[2], nd->nb[3] };
                            fwrite(ne, 8, 4, f);
                            fwrite(nb, 8, 4, f);
                            int type = (int) nd->type;
                            fwrite(&type, 4, 1, f);
                            size_t nbytes = ggml_nbytes(nd);
                            fwrite(&nbytes, 8, 1, f);
                            fwrite(nd->data, 1, nbytes, f);
                            want[k] = GGML_OP_COUNT;
                            break;
                        }
                    }
                }
                fclose(f);
            }
        }
    }

    return res;
}

int llama_context::encode(const llama_batch & batch_inp) {
    // MTP hook batches carry both token (next-token id) and embd (h_nextn row),
    // so accept either present rather than requiring exactly one.
    GGML_ASSERT(batch_inp.token || batch_inp.embd);

    if (batch_inp.n_tokens == 0) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    const int64_t n_embd = hparams.n_embd_inp_enc();
    const int64_t n_vocab = logits_width(model);

    // note: during encode, we always pass the full sequence starting from pos = 0
    if (!balloc->init(batch_inp, model.vocab, nullptr, n_embd, cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max, true)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    GGML_ASSERT(cparams.n_ubatch >= n_tokens && "encoder requires n_ubatch >= n_tokens");

    if (cparams.dflash_dev_inject != nullptr) {
        GGML_ASSERT((int64_t) n_tokens <= cparams.dflash_dev_inject->ne[1] && "dflash_dev_inject encode exceeds n_ubatch");
        cparams.dflash_dev_inject_n_tokens = n_tokens;
        if (cparams.dflash_dev_inject_offset != 0) {
            cparams.dflash_dev_inject_offset = 0;
            graph_cache_reset();
        }
    }

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    embd_seq.clear();

    // OPT-195: new encode invalidates previous outputs -> discard unread lazy rows instead of flushing
    logits_lazy_discard();

    sched_reserve();

    n_queued_tokens += n_tokens;

    // reserve output buffer
    if (output_reserve(n_tokens) < n_tokens) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_tokens);
        return -2;
    };

    for (uint32_t i = 0; i < n_tokens; ++i) {
        output_ids[i] = i;
    }
    if (llama_cpu_sched_output_fast()) {
        for (uint32_t i = 0; i < n_tokens; ++i) {
            output_ids_touched.push_back((int32_t) i);
        }
    }

    n_outputs = n_tokens;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    llama_kvq_dump_decode_scope kvq_scope(kvq_dump.get(), cparams.warmup);
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        llama_logits_get_rows(backend_res, t_logits, logits.data, n_tokens, n_vocab);
    }

    // extract embeddings
    if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_tokens*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_tokens*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract nextn embeddings (hidden state before the final output norm)
    // (dev inject: the encoder graph wrote it to the persistent device buffer instead; no D2H)
    if (embd_nextn.data && t_h_nextn && !cparams.dflash_dev_inject && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = hparams.n_embd_out();
        GGML_ASSERT(n_tokens*n_embd <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_tokens*n_embd*sizeof(float));
    }

    // TODO: hacky solution
    if (model.arch == LLM_ARCH_T5 && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

static std::map<llama_seq_id, uint32_t> build_seq_to_output_row(const llama_ubatch & ubatch, uint32_t row_offset) {
    std::map<llama_seq_id, uint32_t> seq_to_row;
    // how many output tokens we have seen so far for this ubatch.
    uint32_t local = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        // skip tokens that are not output.
        if (!ubatch.output[i]) {
            continue;
        }

        const llama_seq_id seq_id = ubatch.seq_id[i][0];
        // row_offset is the number of output tokens before this ubatch.
        seq_to_row[seq_id] = row_offset + local;
        ++local;
    }
    return seq_to_row;
}

static void copy_tensor_async_ints(
    const std::map<llama_seq_id, ggml_tensor*> & tensor_map,
    const buffer_view<llama_token> & sampled,
    const std::map<llama_seq_id, uint32_t> & seq_to_row,
    ggml_backend_sched_t sched) {
    if (!sampled.has_data()) {
        return;
    }

    for (const auto & [seq_id, tensor] : tensor_map) {
        auto it = seq_to_row.find(seq_id);
        if (it == seq_to_row.end()) {
            continue;
        }

        const uint32_t row = it->second;
        GGML_ASSERT(row < sampled.size);

        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampled tokens tensor must be contiguous for async copy");

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        ggml_backend_tensor_get_async(backend, tensor, sampled.data + row, 0, sizeof(sampled.data[row]));
    }
}

static void copy_tensor_async_floats(
    const std::map<llama_seq_id, ggml_tensor*> & tensor_map,
    const buffer_view<float> & dst,
    size_t stride,
    std::vector<uint32_t> & counts,
    const std::map<llama_seq_id, uint32_t> & seq_to_row,
    ggml_backend_sched_t sched) {
    if (!dst.has_data()) {
        return;
    }

    for (const auto & [seq_id, tensor] : tensor_map) {
        auto it = seq_to_row.find(seq_id);
        if (it == seq_to_row.end()) {
            continue;
        }

        const uint32_t row = it->second;
        GGML_ASSERT(row < counts.size());

        GGML_ASSERT(ggml_is_contiguous(tensor) && "logits/probs tensor must be contiguous for async copy");

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        float * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        // Update the actual number of logits/probabilities that were written for this row.
        counts[row] = ggml_nelements(tensor);
    }
}

static void copy_tensor_async_candidates(
    const std::map<llama_seq_id, ggml_tensor*> & tensor_map,
    const buffer_view<llama_token> & dst,
    size_t stride,
    std::vector<uint32_t> & counts,
    const std::map<llama_seq_id, uint32_t> & seq_to_row,
    ggml_backend_sched_t sched) {
    if (!dst.has_data()) {
        return;
    }

    for (const auto & [seq_id, tensor] : tensor_map) {
        auto it = seq_to_row.find(seq_id);
        if (it == seq_to_row.end()) {
            continue;
        }

        const uint32_t row = it->second;
        GGML_ASSERT(row < counts.size());

        GGML_ASSERT(ggml_is_contiguous(tensor) && "candidates tensor must be contiguous for async copy");

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        llama_token * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        // Update the actual number of candidates that were written.
        counts[row] = ggml_nelements(tensor);
    }
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

// A split verification batch must leave the same rollback slots as one recurrent graph.
static void save_split_snapshot(
        llama_memory_recurrent & mem,
        std::map<ggml_tensor *, std::vector<uint8_t>> & conv_rows,
        uint32_t n_tokens, uint32_t back) {
    const uint32_t head = mem.head;
    const uint32_t row = back*mem.size + head;
    if (back) {
        // Single-token GDN only writes slot zero. Save directly into its final slot.
        for (auto * t : mem.s_l) {
            if (t && t->ne[0]) {
                auto src = tensor_row_view(t, head, 1);
                auto dst = tensor_row_view(t, row, 1);
                ggml_backend_tensor_copy(&src, &dst);
            }
        }
    }
    // Convolution rewrites every slot on each step. Restore older rows after the last step.
    for (auto * planes : {&mem.r_l, &mem.p_l}) {
        for (auto * t : *planes) {
            if (!t || !t->ne[0]) {
                continue;
            }
            const size_t bytes = t->nb[1];
            auto & data = conv_rows[t];
            if (back) {
                data.resize((n_tokens - 1)*bytes);
                ggml_backend_tensor_get(t, data.data() + (back - 1)*bytes, head*bytes, bytes);
            } else {
                for (uint32_t slot = 1; slot < n_tokens; ++slot) {
                    ggml_backend_tensor_set(t, data.data() + (slot - 1)*bytes,
                            (slot*mem.size + head)*bytes, bytes);
                }
            }
        }
    }
    if (!back) {
        auto & cell = mem.cells[head];
        cell.rs_max = cell.snap_valid = n_tokens - 1;
    }
}

int llama_context::decode(const llama_batch & batch_inp) {
    // MTP hook batches carry both token (next-token id) and embd (h_nextn row),
    // so accept either present rather than requiring exactly one.
    GGML_ASSERT(batch_inp.token || batch_inp.embd);

    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    if (batch_inp.n_tokens == 0) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    // HSF-5.P host KV mirror: poll finished copies, issue due recurrent checkpoints (never a host wait)
    if (kv_mirror) {
        kv_mirror->on_decode_begin();
    }

    llama_kvq_dump_decode_scope kvq_scope(kvq_dump.get(), cparams.warmup);

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();
    const bool    mtp_embd = cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && batch_inp.embd;
    const bool    inkling2_dspark_inject = hparams.inkling2_dspark && batch_inp.embd && !batch_inp.token;
    const int64_t n_embd  = mtp_embd ? hparams.n_embd_out()
                          : (inkling2_dspark_inject ? hparams.n_embd_inp_enc() : hparams.n_embd_inp());

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    // non-causal attention needs the whole sequence in one ubatch
    const bool embd_all     = output_all || !cparams.causal_attn;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // TODO: avoid this workaround in the future
    if (has_samplers && batch_inp.logits) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (int32_t i = 0; i < batch_inp.n_tokens; ++i) {
            if (batch_inp.logits[i] == 0) {
                continue;
            }

            const int ns = batch_inp.n_seq_id ? batch_inp.n_seq_id[i] : 1;

            for (int32_t s = 0; s < ns; ++s) {
                const llama_seq_id seq_id = batch_inp.seq_id ? batch_inp.seq_id[i][s] : 0;

                seq_output_count[seq_id]++;
                if (seq_output_count[seq_id] > 1) {
                    LLAMA_LOG_ERROR("%s: backend sampling requires at most one output token per sequence (seq_id %d had %d)\n",
                            __func__, seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    if (!balloc->init(batch_inp, vocab, memory.get(), n_embd, n_seq_max, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    GGML_ASSERT(n_tokens_all <= cparams.n_batch);

    GGML_ASSERT((cparams.causal_attn || cparams.n_ubatch >= n_tokens_all) && "non-causal attention requires n_ubatch >= n_tokens");

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    // TODO: this clear of the buffer can easily be forgotten - need something better
    embd_seq.clear();
    output_swaps.clear();

    // OPT-195: this decode rewrites every output row -> unread rows of the previous decode are dead; discard them
    // BEFORE sched_reserve()/memory_update()/output_reserve() would otherwise flush (memcpy) them pointlessly
    logits_lazy_discard();

    sched_reserve();

    bool did_optimize = false;

    // handle any pending shifts/copies
    memory_update(false);

    llama_memory_context_ptr mctx;

    // Choose the split before composite memories prepare their attention and recurrent slots.
    // split_equal requires more space than the entire rollback group.
    const bool small_ubatch = cparams.n_rs_seq && cparams.n_ubatch <= cparams.n_rs_seq + 1;
    bool split_tail = false;
    bool split_seq = embd_all;
    if (n_tokens_all > 1 || small_ubatch) {
        const auto [base, secondary] = attention_caches(memory.get());
        for (const auto * kv : {base, secondary}) {
            if (kv && kv->get_exact_tail()) {
                split_tail |= kv->tail_needs_split(balloc->get_batch());
                split_seq |= split_tail || small_ubatch;
            }
        }
    }

    while (true) {
        mctx = memory->init_batch(*balloc, split_tail ? 1 : cparams.n_ubatch, split_seq);
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        if (memory_update(true)) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    };

    if (cparams.stopharm_tap_il >= 0) {
        stopharm_tap.resize((size_t) n_outputs_all * stopharm_tap_dim());
        stopharm_tap_ok.assign(n_outputs_all, 0);
    }

    // Restrict pruning to a contiguous single-sequence prefill with at most a final-row output.
    int64_t ced_batch_tail = 0;
    if (model.arch == LLM_ARCH_DEEPSEEK41 && n_tokens_all > 1 && !cparams.embeddings &&
            cparams.causal_attn && !batch_inp.parent) {
        const char * e = std::getenv("LLAMA_DSV41_CED_TAIL");
        const auto & batch = balloc->get_batch();
        if (e && n_outputs_all <= 1 && (n_outputs_all == 0 || batch.logits[n_tokens_all - 1])) {
            ced_batch_tail = std::max<int64_t>(0, std::strtoll(e, nullptr, 10));
            for (uint32_t i = 0; ced_batch_tail && i < n_tokens_all; ++i) {
                if (batch.n_seq_id[i] != 1 || batch.seq_id[i][0] != batch.seq_id[0][0] ||
                        (i > 0 && (int64_t) batch.pos[i] != (int64_t) batch.pos[i - 1] + 1)) {
                    ced_batch_tail = 0;
                }
            }
        }
    }

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;
    cparams.dflash_bifocal_res_offset = 0;
    size_t  embd_nextn_floats_prev = 0;
    mtp_h_rows = 0;

    if (batch_inp.embd != nullptr && cparams.dflash_dev_inject != nullptr && !cparams.kv_unified && cparams.n_seq_max > 1) {
        std::vector<int32_t> batch_seqs((size_t) batch_inp.n_tokens, 0);
        for (int32_t i = 0; i < batch_inp.n_tokens; ++i) {
            const int32_t ns = batch_inp.n_seq_id ? batch_inp.n_seq_id[i] : 1;
            GGML_ASSERT(ns == 1 && "dflash_dev_inject multi-slot requires single seq_id per token");
            batch_seqs[(size_t) i] = batch_inp.seq_id ? batch_inp.seq_id[i][0] : 0;
        }
        GGML_ASSERT(llama_dflash_dev_inject_seq_contiguous(batch_seqs.data(), batch_inp.n_tokens) &&
                "dflash_dev_inject multi-slot requires seq-contiguous rows to avoid cross-slot aliasing");
    }

    auto * snapshots = split_tail && cparams.n_rs_seq && !batch_inp.parent &&
            n_tokens_all <= cparams.n_rs_seq + 1 ? recurrent_memory(this) : nullptr;
    if (snapshots && (snapshots->rs_replay || snapshots->dl.row)) {
        snapshots = nullptr;
    }
    if (snapshots) {
        const auto & batch = balloc->get_batch();
        for (int32_t i = 0; i < batch.n_tokens; ++i) {
            if (batch.n_seq_id[i] != 1 || batch.seq_id[i][0] != batch.seq_id[0][0]) {
                snapshots = nullptr;
                break;
            }
        }
    }
    std::map<ggml_tensor *, std::vector<uint8_t>> conv_rows;

    argmax_out.assign(n_outputs_all, -1);
    argmax_valid = true;

    do {
        const auto & ubatch = mctx->get_ubatch();

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;
        }

        ggml_status status;

        if (batch_inp.embd != nullptr && cparams.dflash_dev_inject != nullptr) {
            int64_t row_off = 0;
            const bool slice_ok = llama_dflash_dev_inject_ubatch_slice(
                    n_tokens_prev,
                    (int64_t) ubatch.n_tokens,
                    (int64_t) cparams.dflash_dev_inject_n_tokens,
                    cparams.dflash_dev_inject->ne[1],
                    row_off);
            GGML_ASSERT(slice_ok && "dflash_dev_inject ubatch slice exceeds encoded device buffer");
            if (cparams.dflash_dev_inject_offset != row_off) {
                cparams.dflash_dev_inject_offset = row_off;
                graph_cache_reset();
            }
        }

        ced_tail = ced_batch_tail;
        ced_n_tokens_after = ced_tail > 0 ? n_tokens_all - n_tokens_prev - ubatch.n_tokens : 0;

        // the outputs are read through `sched` too, so the pair stays active until the end of this iteration
        struct catchup_guard {
            llama_context * ctx;
            ~catchup_guard() {
                if (ctx) {
                    ctx->mtp_catchup_swap();
                }
            }
        } catchup_guard = { mtp_catchup_begin(ubatch) ? this : nullptr };

        const auto * res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status);
        ced_n_tokens_after = 0;
        ced_tail = 0;

        if (!res) {
            // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
            llama_pos pos_min[LLAMA_MAX_SEQ];
            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                pos_min[s] = std::numeric_limits<llama_pos>::max();
            }

            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const auto & seq_id = ubatch.seq_id[i][0];

                pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                    continue;
                }

                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

                memory->seq_rm(s, pos_min[s], -1);
            }

            switch (status) {
                case GGML_STATUS_ABORTED:      return  2;
                case GGML_STATUS_ALLOC_FAILED: return -2;
                case GGML_STATUS_FAILED:       return -3;
                case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
            }
        }

        // plot the computation graph in dot format (for debugging purposes)
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()     : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn()  : nullptr;

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        // DTREE-A: device argmax rows (one int32 per output)
        if (n_outputs > 0) {
            ggml_tensor * t_am = res->t_argmax;
            if (t_am != nullptr && t_am->ne[0] == n_outputs) {
                ggml_backend_t backend_am = ggml_backend_sched_get_tensor_backend(sched.get(), t_am);
                GGML_ASSERT(n_outputs_prev + n_outputs <= (int64_t) argmax_out.size());
                ggml_backend_tensor_get_async(backend_am, t_am, argmax_out.data() + n_outputs_prev, 0, n_outputs*sizeof(int32_t));
            } else {
                argmax_valid = false;
            }
        }

        // extract logits
        if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers)) {
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(logits.data != nullptr);

            const int64_t n_logits_row = logits_width(model);
            float * logits_out = logits.data + n_outputs_prev*n_logits_row;

            // AK-GAP-1-SAMPLE: single-ubatch decode with valid device argmax -> defer the download.
            // C17-FIX-LAZY: "all outputs in this ubatch" is NOT "single ubatch" (multi-seq split_equal / multi-slot
            // server batches put every output in the first ubatch and run more ubatches after it, whose graph
            // rebuild leaves logits_lazy_t pointing at a tensor that no longer has n_outputs rows -> OOB read).
            // Lazy only when this ubatch is the whole batch, i.e. the LAST (and only) ubatch of the decode.
            const bool last_ubatch = n_tokens_prev == 0 && (int64_t) ubatch.n_tokens == (int64_t) n_tokens_all;
            // DF2-DRAFT-SHARED-COMPUTE-BUF-1: no deferred reads from shared buffers (the peer may overwrite them)
            const bool lazy = t_logits->ne[0] == n_vocab && !shared_compute_buffers_active() && llama_device_accept_enabled() && argmax_valid && res->t_argmax != nullptr &&
                              n_outputs_prev == 0 && n_outputs == n_outputs_all && last_ubatch;
            // OPT-195: same last/only-ubatch guards, no device argmax needed; host-resident logits only
            const bool lazy_host = !lazy && !shared_compute_buffers_active() && llama_lazy_verify_argmax_enabled() && n_outputs > 1 &&
                                   n_outputs_prev == 0 && n_outputs == n_outputs_all && last_ubatch &&
                                   llama_logits_tensor_host_rows(t_logits, n_vocab) &&
                                   ggml_nrows(t_logits) >= n_outputs;
            if (lazy || lazy_host) {
                logits_lazy_t       = t_logits;
                logits_lazy_backend = backend_res;
                logits_lazy_n       = n_outputs;
                logits_lazy_copied  = 0;
                n_logits_lazy_skip++;
            } else if (n_outputs) {
                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_logits_row <= (int64_t) logits.size);
                llama_logits_get_rows(backend_res, t_logits, logits_out, n_outputs, n_logits_row);
            }
        }

        // extract embeddings
        if (embd.data && t_embd && n_outputs > 0) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(embd.data != nullptr);
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                        if (n_outputs) {
                            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        extract_layer_inputs(res, n_tokens_prev, ubatch.n_tokens);

        // extract nextn embeddings before
        // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
        {
            const bool masked    = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs       : (int64_t) ubatch.n_tokens;
            const int64_t offset = masked ? n_outputs_prev  : n_tokens_prev;

            if (mtp_h && t_h_nextn && n_rows > 0) {
                ggml_backend_sched_synchronize(sched.get());
                auto src = *t_h_nextn;
                // Qwen4 exports [n_embd, hc, n_rows]; copy the contiguous FP32 bytes as rows.
                GGML_ASSERT(src.type == GGML_TYPE_F32 && ggml_is_contiguous(&src));
                const int64_t width = model.hparams.n_embd_out();
                GGML_ASSERT(ggml_nbytes(t_h_nextn) >= (size_t) (width * n_rows) * sizeof(float));
                GGML_ASSERT(ggml_backend_buft_get_device(ggml_backend_buffer_get_type(src.buffer)) == model.dev_output());
                src.ne[0] = width;
                src.ne[1] = n_rows;
                src.ne[2] = src.ne[3] = 1;
                src.nb[0] = sizeof(float);
                src.nb[1] = width * sizeof(float);
                src.nb[2] = src.nb[3] = src.nb[1] * n_rows;
                auto dst = tensor_row_view(mtp_h, offset, n_rows);
                ggml_backend_tensor_copy(&src, &dst);
                mtp_h_rows = offset + n_rows;
            } else if (embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);

                const uint32_t n_embd = hparams.n_embd_out();
                size_t dst_offset_floats = 0;
                size_t copy_floats       = 0;
                const bool ok = llama_dflash_dev_select_nextn_offset(
                        embd_nextn_floats_prev, offset, n_embd, n_rows,
                        ggml_nbytes(t_h_nextn), embd_nextn.size,
                        dst_offset_floats, copy_floats);
                GGML_ASSERT(ok && "embd_nextn copy out of bounds");
                ggml_backend_tensor_get_async(
                        backend_h, t_h_nextn,
                        embd_nextn.data + dst_offset_floats,
                        0, copy_floats * sizeof(float));
                embd_nextn_floats_prev += copy_floats;
            }
        }

        // Copy backend sampling output if this ubatch produced any sampling tensors.
        if (has_samplers && (!res->t_sampled.empty() || !res->t_sampled_probs.empty() || !res->t_sampled_logits.empty())) {
            const auto seq_to_output_row = build_seq_to_output_row(ubatch, n_outputs_prev);
            const auto stride = n_vocab;

            // async copy the sampling data from the backend to the host
            copy_tensor_async_ints(res->t_sampled, sampling.sampled, seq_to_output_row, sched.get());

            copy_tensor_async_floats    (res->t_sampled_logits, sampling.logits,     stride, sampling.logits_count,     seq_to_output_row, sched.get());
            copy_tensor_async_floats    (res->t_sampled_probs,  sampling.probs,      stride, sampling.probs_count,      seq_to_output_row, sched.get());
            copy_tensor_async_candidates(res->t_candidates,     sampling.candidates, stride, sampling.candidates_count, seq_to_output_row, sched.get());
        }

        if (cparams.stopharm_tap_il >= 0 && n_outputs > 0) {
            stopharm_tap_extract(res->get_gf(), ubatch, n_outputs_prev, n_outputs);
        }

        n_outputs_prev += n_outputs;
        n_tokens_prev  += ubatch.n_tokens;
        if (cparams.dflash_bifocal_res_dev || cparams.dflash_bifocal_res) {
            cparams.dflash_bifocal_res_offset += ubatch.n_tokens;
        }

        if (snapshots) {
            ggml_backend_sched_synchronize(sched.get());
            save_split_snapshot(*snapshots, conv_rows, n_tokens_all, n_tokens_all - n_tokens_prev);
        }
    } while (mctx->next());

    cparams.dflash_bifocal_res_offset = 0;
    if (cparams.dflash_dev_inject_offset != 0) {
        cparams.dflash_dev_inject_offset = 0;
        graph_cache_reset();
    }

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        const bool out_fast = llama_cpu_sched_output_fast();
        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_fast) {
                output_ids_touched.push_back((int32_t) out_id);
            }
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            if (out_fast) {
                // OPT-318 W67-06: same swap sequence as the selection sort below, in O(N log N).
                // out_ids are unique, so selection step i always picks the element of rank i
                const uint32_t n = (uint32_t) n_outputs;
                std::vector<uint32_t> by_rank(n); // by_rank[r] = current position of the rank-r element
                for (uint32_t i = 0; i < n; ++i) {
                    by_rank[i] = i;
                }
                std::sort(by_rank.begin(), by_rank.end(), [&](uint32_t a, uint32_t b) { return out_ids[a] < out_ids[b]; });
                std::vector<uint32_t> rank_at(n); // rank_at[p] = rank of element currently at position p
                for (uint32_t r = 0; r < n; ++r) {
                    rank_at[by_rank[r]] = r;
                }
                for (uint32_t i = 0; i + 1 < n; ++i) {
                    const uint32_t j_min = by_rank[i];
                    if (j_min == i) {
                        continue;
                    }
                    std::swap(out_ids[i], out_ids[j_min]);
                    const uint32_t r_i = rank_at[i];
                    rank_at[j_min] = r_i;
                    by_rank[r_i]   = j_min;
                    rank_at[i]     = i;
                    by_rank[i]     = i;
                    output_swaps.push_back({ i, j_min });
                }
                // the set of mapped indices is unchanged, so no full invalidation is needed
                for (uint32_t i = 0; i < n; ++i) {
                    output_ids[out_ids[i]] = i;
                }
            } else {
            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
            }
        }
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    // HSF-5.P host KV mirror: one async copy of this step's KV cells, on a side stream after the launch
    if (kv_mirror) {
        kv_mirror->on_decode_end(batch_inp);
    }

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs) {
    if (logits_lazy_t != nullptr) {
        synchronize();
        logits_lazy_flush();
    }
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd     = hparams.n_embd;
    const auto n_embd_out = hparams.n_embd_out();

    bool has_logits     = true;
    bool has_embd       = cparams.embeddings;
    bool has_embd_nextn = cparams.embeddings_nextn;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    logits.size     = has_logits     ? logits_width(model)*n_outputs_max     : 0;
    embd.size       = has_embd       ? n_embd_out*n_outputs_max  : 0;
    embd_nextn.size = has_embd_nextn ? n_embd_out*n_outputs_max  : 0;

    if (has_embd_nextn && !cparams.embeddings_nextn_masked) {
        // unmasked: nextn row exists for every token in the batch, not just
        // those flagged via batch.logits[i] -> size by token count instead.
        embd_nextn.size = (size_t) n_embd_out * n_batch;
    }

    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled) {
            embd_layer_inp_float_count += (size_t) n_embd * n_batch;
        }
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (logits.size + embd.size + embd_nextn.size + embd_layer_inp_float_count + backend_float_count) * sizeof(float) +
        (                                                                         backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = has_embd_nextn ? buffer_view<float>{(float *) (base + offset), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += embd_nextn.size * sizeof(float);

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il]) {
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd * n_batch};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{nullptr, 0};
        }
    }

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.probs_count.begin(),      sampling.probs_count.end(),      0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.probs      = {nullptr, 0};
        sampling.sampled    = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
    }

    // set all ids as invalid (negative)
    // OPT-318 W67-05: only reset the previously written entries when they are known and sparse
    if (llama_cpu_sched_output_fast() && output_ids_touched_valid && output_ids_touched.size()*4 < output_ids.size()) {
        for (const int32_t idx : output_ids_touched) {
            output_ids[idx] = -1;
        }
    } else {
        std::fill(output_ids.begin(), output_ids.end(), -1);
    }
    output_ids_touched.clear();
    output_ids_touched_valid = llama_cpu_sched_output_fast();

    this->n_outputs = 0;

    GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max);

    return n_outputs_max;
}

void llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens) {
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        const size_t nbytes = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        GGML_ASSERT(n_tokens > 0);
        GGML_ASSERT(nfloats % n_tokens == 0);

        const size_t row_floats = nfloats / n_tokens;
        const size_t dst_offset = token_offset * row_floats;
        GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), t);
        GGML_ASSERT(backend != nullptr);
        sync_tracker.mark_dirty();
        ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);
    }
}

void llama_context::output_reorder() {
    if (logits_lazy_t != nullptr && !output_swaps.empty()) {
        synchronize();
        logits_lazy_flush();
    }
    const uint64_t n_vocab     = model.vocab.n_tokens();
    const uint64_t n_embd      = model.hparams.n_embd;
    const uint64_t n_embd_out  = model.hparams.n_embd_out();

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            const auto width = logits_width(model);
            for (uint64_t k = 0; k < width; k++) {
                std::swap(logits.data[i0*width + k], logits.data[i1*width + k]);
            }
        }

        if (i0 < argmax_out.size() && i1 < argmax_out.size()) {
            std::swap(argmax_out[i0], argmax_out[i1]);
        }

        if (i1 < stopharm_tap_ok.size()) {
            const uint64_t n_tap = stopharm_tap_dim();
            std::swap_ranges(stopharm_tap.begin() + i0*n_tap, stopharm_tap.begin() + (i0 + 1)*n_tap,
                             stopharm_tap.begin() + i1*n_tap);
            std::swap(stopharm_tap_ok[i0], stopharm_tap_ok[i1]);
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd.data[i0*n_embd_out + k], embd.data[i1*n_embd_out + k]);
            }
        }

        if (embd_nextn.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd_nextn.data[i0*n_embd_out + k], embd_nextn.data[i1*n_embd_out + k]);
            }
        }

        if (embd_layer_inp.size() > 0) {
            for (int lid = 0; lid < (int) embd_layer_inp.size(); ++lid) {
                if (embd_layer_inp[lid].size > 0) {
                    for (uint64_t k = 0; k < n_embd; ++k) {
                        std::swap(embd_layer_inp[lid].data[i0*n_embd + k], embd_layer_inp[lid].data[i1*n_embd + k]);
                    }
                }
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.sampled.data[i0],     sampling.sampled.data[i1]);
            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0],      sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }
    }

    output_swaps.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes(uint32_t n_tokens) const {
    uint32_t res = 0;
    if (model.arch == LLM_ARCH_INKLING2_LOOP) {
        // 48 logical visits share 24 physical blocks (704 tensors); scale with tensor count, expanded visits,
        // and short-conv rollback snapshot slots (4 convs/layer x (n_rs_seq + 1) snapshot writes).
        res = std::max<uint32_t>(n_tokens * 40, std::max<uint32_t>(32u * model.n_tensors(), 512u * model.hparams.n_layer_all))
            + 16u * cparams.n_rs_seq * model.hparams.n_layer_all;
    } else if (model.arch == LLM_ARCH_QWEN3NEXT ||
        model.arch == LLM_ARCH_KIMI_LINEAR ||
        model.arch == LLM_ARCH_MOBIUS_FLASH ||
        model.arch == LLM_ARCH_QWEN35 ||
        model.arch == LLM_ARCH_QWEN35MOE ||
        model.arch == LLM_ARCH_QWEN4EXP ||
        model.arch == LLM_ARCH_DEEPSEEK4 ||
        model.arch == LLM_ARCH_DEEPSEEK41 ||
        model.arch == LLM_ARCH_INKLING2 ||
        (model.arch == LLM_ARCH_DFLASH && model.hparams.dsv4_hc_mult > 0)) {
        res = std::max<uint32_t>(n_tokens * 40, 32u * model.n_tensors());
    } else {
        res = std::max<uint32_t>(1024u, 8u*model.n_tensors());
        for (const auto & lora : model.loras) {
            res += lora->get_n_nodes();
        }

        if (model.arch == LLM_ARCH_DFLASH && model.hparams.dflash_selector_rank > 0) {
            const uint32_t selector_tokens = std::min<uint32_t>(
                    n_tokens, model.hparams.dflash_block_size * cparams.n_seq_max);
            res += 32*selector_tokens;
        }
        if (model.arch == LLM_ARCH_DFLASH && model.hparams.inkling2_dspark) {
            res = std::max<uint32_t>(res, 2048u + 32u * model.n_tensors());
        }
    }

    if (has_exact_tail(memory.get())) {
        res += 32u*model.hparams.n_layer_all;
    }

    // the MoE cache adds a lookup to each MoE layer, and a second expert path with a CPU share (up to ~16 tensors per layer),
    // which the per-tensor estimates above do not cover for models with few tensors per layer
    if (cparams.moe_cache_size > 0) {
        res += 32u*model.hparams.n_layer_all;
    }

    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes, bool encoder) {
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1);

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    // OPT-262: a reserve may reallocate the compute buffer that a deferred logits download (and its
    // borrowed host rows) points into -> materialize the pending rows into the output buffer first
    if (logits_lazy_t != nullptr) {
        synchronize();
        logits_lazy_flush();
    }

    ggml_backend_sched_reset(sched.get());

    // when the scheduler is reset, we cannot reuse the old graph, so we reset the previous graph result to prevent that
    graph_cache_reset();

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    // set one output token per sequence in order to activate all backend samplers
    std::vector<llama_seq_id> seq_ids(n_seqs);
    for (uint32_t i = 0; i < n_seqs; ++i) {
        seq_ids[i] = i;
        ubatch.n_seq_id[i] = 1;
        ubatch.seq_id[i] = &seq_ids[i];
        ubatch.output[i] = true;
    }

    auto * res = gf_res_reserve.get();

    auto gparams = graph_params(res, ubatch, mctx, encoder ? LLM_GRAPH_TYPE_ENCODER : ctx_type_to_graph_type(cparams.ctx_type));
    gparams.is_reserve = true;

    res->reset();

    auto * gf = model.build_graph(gparams);
    if (gf && model.arch == LLM_ARCH_QWEN4EXP && has_exact_tail(memory.get())) {
        preserve_qsa_inputs(gf);
    }

    // check the graph before scheduling: cross-backend copies break the producer chain that the check follows
    if (!hadamard_verified && gf && (!model.hdmd.rot.empty() || !model.hdmd.inv.empty())) {
        llama_verify_hadamard_graph(gf, model.hdmd, moe_cache.get());
        hadamard_verified = true;
    }

    this->n_outputs = save_n_outputs;

    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched.get(), gf);
        }
    } else if (!ggml_backend_sched_reserve(sched.get(), gf)) {
        GGML_ASSERT(!sizes);
        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        return nullptr;
    }

    return gf;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const {
    return {
        /*.arch        =*/ model.arch,
        /*.hparams     =*/ model.hparams,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ sched.get(),
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.moe_cache   =*/ moe_cache.get(),
        /*.hdmd        =*/ model.hdmd.rot.empty() ? nullptr : &model.hdmd,
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ n_outputs,
        /*.cb          =*/ graph_get_cb(),
        /*.res         =*/ res,
        /*.exl3_aux    =*/ &model.exl3_aux,
        /*.n_tokens_after =*/ ced_n_tokens_after,
        /*.ced_tail    =*/ ced_tail,
    };
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched) {
    if (logits_lazy_t != nullptr) {
        synchronize();
        logits_lazy_flush();
    }
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
    }


    // A CPU backend can be shared by contexts and cached graph plans. Reapply the
    // context policy at every compute boundary so neither can retain stale state.
    if (set_rowexact_fn != nullptr) {
        set_rowexact_fn(backend_cpu, rowexact_enabled);
    }

    int n_threads_cpu = n_threads;
    static const bool mtp_fast_gap = [] {
        const char * value = std::getenv("LLAMA_MTP_FAST_GAP");
        return value == nullptr || std::strcmp(value, "0") != 0;
    }();
    if (mtp_fast_gap && backend_cpu != nullptr && n_threads > 1 &&
            model.arch == LLM_ARCH_QWEN4EXP && cparams.embeddings_nextn) {
        int64_t n_elements = 0;
        bool small_gathers = true;
        bool has_ple = false;
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            ggml_tensor * node = ggml_graph_node(gf, i);
            if (node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW ||
                    node->op == GGML_OP_RESHAPE || node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE ||
                    ggml_backend_sched_get_tensor_backend(sched.get(), node) != backend_cpu) {
                continue;
            }
            if (node->op != GGML_OP_GET_ROWS || ggml_nelements(node) > 65536 - n_elements) {
                small_gathers = false;
                break;
            }
            n_elements += ggml_nelements(node);
            has_ple = has_ple || (node->src[0] != nullptr && node->src[0]->type == GGML_TYPE_IQ4_NL);
        }
        // Avoid waking a full CPU team for a few PLE rows between GPU splits.
        if (small_gathers && has_ple) {
            n_threads_cpu = 1;
        }
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first,
                set_n_threads_fn.first == backend_cpu ? n_threads_cpu : n_threads);
    }

    mmap_eviction_failed = false;
    copy_experts.reset();

    sync_tracker.mark_dirty();
    auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    if (mmap_eviction_failed) {
        LLAMA_LOG_ERROR("%s: experimental mmap page advice failed; refusing graph result\n", __func__);
        return GGML_STATUS_FAILED;
    }

    if (status == GGML_STATUS_SUCCESS && moer_extract && moer_extract->enabled_for(batched)) {
        moer_extract->on_graph_done(gf, sched.get(), batched);
    }

    return status;
}

bool llama_context::sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);

    // the slot maps of the MoE cache
    if (lctx->moe_cache && lctx->moe_cache->copy(backend, src, dst, graph)) {
        return true;
    }

    auto & st = lctx->copy_experts;

    // the ids must be computed before the split starts, so only the first node of the split is considered
    if (ggml_graph_n_nodes(graph) == 0) {
        return false;
    }
    const ggml_tensor * node = ggml_graph_node(graph, 0);
    if (node->op != GGML_OP_MUL_MAT_ID || node->src[0] != dst) {
        return false;
    }

    const ggml_tensor * ids = node->src[2];
    if (ggml_nelements(ids) == 0) {
        return true;
    }

    const int64_t n_expert    = src->ne[2];
    const size_t  expert_size = src->nb[2];

    if (ids != st.ids || (int64_t) st.used.size() != n_expert) {
        st.ids_data.resize(ggml_nbytes(ids)/sizeof(int32_t));
        ggml_backend_tensor_get_async(backend, ids, st.ids_data.data(), 0, ggml_nbytes(ids));
        ggml_backend_synchronize(backend);

        st.used.assign(n_expert, false);
        for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
            for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
                const int32_t id = st.ids_data[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];
                GGML_ASSERT(id >= 0 && id < n_expert);
                st.used[id] = true;
            }
        }

        st.ids = ids;
    }

    if (lctx->moe_cache && lctx->moe_cache->copy_experts_meta(backend, src, dst, st.used)) {
        return true;
    }

    // group consecutive experts and copy them together
    for (int64_t first = 0; first < n_expert; ) {
        if (!st.used[first]) {
            first++;
            continue;
        }
        int64_t last = first;
        while (last + 1 < n_expert && st.used[last + 1]) {
            last++;
        }

        // the experts in the MoE cache are copied from device memory, the others are uploaded
        int64_t next = first;
        for (int64_t e = first; e <= last && lctx->moe_cache; ) {
            const int64_t n = lctx->moe_cache->copy_experts(backend, src, dst, e, last);
            if (n == 0) {
                e++;
                continue;
            }
            if (next < e) {
                ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + next*expert_size, next*expert_size, (e - next)*expert_size);
            }
            e   += n;
            next = e;
        }

        // copy a bit extra to ensure there are no NaNs in the padding of the last expert, this is necessary for MMQ in the CUDA backend
        const size_t offset  = next*expert_size;
        const size_t padding = last < n_expert - 1 ? std::min<size_t>(expert_size, 512) : 0;
        const size_t size    = (last + 1 - next)*expert_size + padding;
        if (size > 0) {
            ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + offset, offset, size);
        }

        first = last + 1;
    }

    return true;
}

bool llama_context::prepare_mmap_eviction_plan(ggml_cgraph * graph) {
    if (graph == nullptr) return false;
    const int node_count = ggml_graph_n_nodes(graph);
    if (node_count <= 0) return false;
    std::vector<llama_mmap_evict::mapping> mappings;
    auto append_model_mappings = [&](const llama_model & mapped_model) {
        for (const auto & [address, size] : mapped_model.mmap_address_ranges()) {
            const auto duplicate = std::find_if(mappings.begin(), mappings.end(), [&](const auto & item) {
                return item.address == address && item.size == size;
            });
            if (duplicate == mappings.end()) mappings.push_back({address, size});
        }
    };
    append_model_mappings(model);
    if (cparams.ctx_other != nullptr) {
        append_model_mappings(cparams.ctx_other->get_model());
    }
    if (mappings.empty()) return false;

    auto candidate = std::make_unique<llama_mmap_evict::plan>(std::move(mappings));
    size_t mapped_uses = 0;
    for (int i = 0; i < node_count; ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        if (node == nullptr) return false;
        for (size_t source = 0; source < GGML_MAX_SRC; ++source) {
            const ggml_tensor * input = node->src[source];
            if (input == nullptr || input->data == nullptr) continue;
            try {
                if (candidate->add_tensor_use(static_cast<size_t>(i), input->data, ggml_nbytes(input))) {
                    ++mapped_uses;
                }
            } catch (const std::exception & error) {
                const char * buffer_name = input->buffer != nullptr ?
                    ggml_backend_buffer_name(input->buffer) : "null";
                throw std::invalid_argument(std::string(error.what()) +
                    " graph_node=" + std::to_string(i) +
                    " node_name=" + ggml_get_name(node) +
                    " node_op=" + ggml_op_name(node->op) +
                    " source_index=" + std::to_string(source) +
                    " source_name=" + ggml_get_name(input) +
                    " source_type=" + ggml_type_name(input->type) +
                    " source_buffer=" + buffer_name +
                    " source_data=" + std::to_string(reinterpret_cast<uintptr_t>(input->data)) +
                    " source_bytes=" + std::to_string(ggml_nbytes(input)));
            }
        }
    }
    if (mapped_uses == 0) return false;

    candidate->finalize(static_cast<size_t>(node_count));
    std::unordered_map<const ggml_tensor *, size_t> boundaries;
    for (int i = 0; i < node_count; ++i) {
        if (!candidate->after(static_cast<size_t>(i)).empty()) {
            boundaries.emplace(ggml_graph_node(graph, i), static_cast<size_t>(i));
        }
    }
    if (boundaries.empty()) return false;
    mmap_eviction_nodes = std::move(boundaries);
    mmap_eviction_plan = std::move(candidate);
    mmap_eviction_failed = false;
    LLAMA_LOG_INFO("%s: planned %zu graph-boundary mapped-page eviction points from %zu tensor uses\n",
            __func__, mmap_eviction_nodes.size(), mapped_uses);
    return true;
}

bool llama_context::mmap_eviction_eval(ggml_tensor * tensor, bool ask) {
    const auto it = mmap_eviction_nodes.find(tensor);
    if (ask) return it != mmap_eviction_nodes.end();
    if (it == mmap_eviction_nodes.end() || !mmap_eviction_plan ||
            !mmap_eviction_plan->drop_after(it->second)) {
        mmap_eviction_failed = true;
        return true; // allow scheduler cleanup; graph_compute rejects its result
    }
    return true;
}

// V15-STOPHARM-IN-SERVER-PROBE-HOOK-1 single-layer hidden tap
bool llama_context::stopharm_tap_set(int32_t il) {
    if (il < -1 || il >= (int32_t) model.hparams.n_layer()) {
        return false;
    }
    if (il != cparams.stopharm_tap_il) {
        // A lazy logits download can still reference the graph being invalidated.
        if (logits_lazy_t != nullptr) {
            synchronize();
            logits_lazy_flush();
        }
        cparams.stopharm_tap_il = il;
        std::vector<float>().swap(stopharm_tap);
        std::vector<uint8_t>().swap(stopharm_tap_ok);
        graph_cache_reset(); // the l_out output flag is set at graph build time
    }
    return true;
}

// V15P1-STOPHARM-QWEN4-HC-TAP-1: per-token width of the tap row. QWEN4EXP taps the whole hyper-connection
// residual [n_embd, hc] (== the reference's layers[layer-1] output [seq, hc, n_embd] -> [seq, hc*n_embd]).
int64_t llama_context::stopharm_tap_dim() const {
    return llama_model_stopharm_tap_dim(&model);
}

void llama_context::stopharm_tap_extract(ggml_cgraph * gf, const llama_ubatch & ubatch, int64_t n_outputs_prev, int64_t n_outputs_ub) {
    char want[32];
    snprintf(want, sizeof(want), "l_out-%d", cparams.stopharm_tap_il);
    ggml_tensor * t = nullptr;
    for (int k = ggml_graph_n_nodes(gf) - 1; k >= 0; --k) {
        ggml_tensor * n = ggml_graph_node(gf, k);
        if ((n->flags & GGML_TENSOR_FLAG_OUTPUT) && n->type == GGML_TYPE_F32 && strcmp(n->name, want) == 0) {
            t = n;
            break;
        }
    }
    const int64_t dim = stopharm_tap_dim();
    if (t == nullptr || t->ne[0] != dim || t->nb[0] != sizeof(float)) {
        return; // rows stay flagged invalid -> llama_get_stopharm_tap_hidden returns NULL
    }
    const int64_t nr = ggml_nrows(t);
    const bool all_rows = nr == (int64_t) ubatch.n_tokens;
    if (!all_rows && nr != n_outputs_ub) {
        return;
    }
    ggml_backend_sched_synchronize(sched.get());
    int64_t o = 0;
    for (int64_t r = 0; r < nr && o < n_outputs_ub; ++r) {
        if (all_rows && ubatch.output && !ubatch.output[r]) {
            continue;
        }
        const size_t dst = (size_t) (n_outputs_prev + o);
        ggml_backend_tensor_get(t, stopharm_tap.data() + dst*dim, r*t->nb[1], dim*sizeof(float));
        stopharm_tap_ok[dst] = 1;
        ++o;
    }
}

const float * llama_context::stopharm_tap_ith(int32_t i) {
    if (cparams.stopharm_tap_il < 0) {
        return nullptr;
    }
    output_reorder();
    int64_t j = -1;
    try {
        j = output_resolve_row(i);
    } catch (const std::exception &) {
        return nullptr;
    }
    if (j < 0 || (size_t) j >= stopharm_tap_ok.size() || !stopharm_tap_ok[j]) {
        return nullptr;
    }
    return stopharm_tap.data() + (size_t) j*stopharm_tap_dim();
}

llm_graph_cb llama_context::graph_get_cb() const {
    return [&](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        if (moer_extract && moer_extract->enabled_for(ubatch.n_tokens > 1)) {
            moer_extract->mark_output(cur, name, il);
        }

        // V15-STOPHARM: only when the tap is on (il >= 0); off = untouched graph
        if (cparams.stopharm_tap_il >= 0 && il == cparams.stopharm_tap_il && strcmp(name, "l_out") == 0) {
            ggml_set_output(cur);
        }

        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // - force the last op of the layer on the specified backend to avoid running it on the backend of the next layer due to scheduling
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > model.hparams.n_layer_all;
        if (ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && (strcmp(name, "norm") == 0 || strcmp(name, "l_last") == 0)) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;

    size_t size_written = 0;
};

// OPT-203 (W49-3): LLAMA_RECURRENT_FAST_CHECKPOINT=1 fast host copy for large state transfers.
// Returns false (nothing copied) unless enabled, every tensor lives in a plain CPU buffer (whose
// get/set_tensor is a memcpy at tensor->data + offset) and the total is large enough to exceed the LLC.
// to_host: tensor -> host buffer (state_seq_get_data); otherwise host buffer -> tensor (set_data).
template <typename INFO>
static bool llama_state_fast_copy(const std::vector<INFO> & infos, bool to_host) {
    if (infos.empty() || !llama_recurrent_fast_checkpoint_enabled()) {
        return false;
    }
    static const ggml_backend_buffer_type_t buft_cpu = ggml_backend_cpu_buffer_type();
    size_t total = 0;
    for (const auto & info : infos) {
        const ggml_tensor * t = info.tensor;
        const ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
        if (buf == nullptr || t->data == nullptr || ggml_backend_buffer_get_type(buf) != buft_cpu ||
            info.offset + info.size > ggml_nbytes(t)) {
            return false;
        }
        total += info.size;
    }
    if (total < LLAMA_FAST_CKPT_MIN_TOTAL) {
        return false;
    }
    for (const auto & info : infos) {
        uint8_t * tdata = (uint8_t *) info.tensor->data + info.offset;
        uint8_t * hdata = const_cast<uint8_t *>(info.ptr);
        uint8_t * dst   = to_host ? hdata : tdata;
        const uint8_t * src = to_host ? tdata : hdata;
        if (info.size >= LLAMA_FAST_CKPT_MIN_CHUNK) {
            llama_fast_copy_nt(dst, src, info.size);
        } else if (info.size > 0) {
            memcpy(dst, src, info.size);
        }
    }
    llama_fast_copy_fence();
    return true;
}

class llama_io_write_host : public llama_io_write_i {
public:
    llama_io_write_host(
            uint8_t * p, size_t len) : ptr(p), buf_size(len) {}

    ~llama_io_write_host() override {
        // Never flush uncommitted/discarded writes from a destructor.
    }

    void commit() override {
        if (discarded || committed) {
            return;
        }
if (llama_state_fast_copy(winfos, /*to_host=*/true)) {
            committed = true;
            winfos.clear();
            return;
        }
#ifdef LLAMA_LB7_PROBES
        // UFH14-LB7.1 probe: one line per flush = one llama_state_seq_get_data call (target or draft context).
        // ser_us = serialization walk (ctor -> flush), flush_us = all deferred device->host copies; transfers of
        // >= 1 MiB are timed individually (big_*) so the small-transfer remainder separates count from bandwidth.
        const int64_t lb7p_t0 = ggml_time_us();
        size_t  lb7p_bytes = 0, lb7p_n_big = 0, lb7p_b_big = 0, lb7p_n_host = 0;
        int64_t lb7p_us_big = 0;
        for (const auto & winfo : winfos) {
            lb7p_bytes += winfo.size;
            lb7p_n_host += ggml_backend_buffer_is_host(winfo.tensor->buffer) ? 1 : 0;
            if (winfo.size >= (1u << 20)) {
                const int64_t lb7p_tb = ggml_time_us();
                ggml_backend_tensor_get(winfo.tensor, winfo.ptr, winfo.offset, winfo.size);
                lb7p_us_big += ggml_time_us() - lb7p_tb;
                lb7p_n_big++;
                lb7p_b_big += winfo.size;
            } else {
                ggml_backend_tensor_get(winfo.tensor, winfo.ptr, winfo.offset, winfo.size);
            }
        }
        if (!winfos.empty()) {
            const int64_t lb7p_t1 = ggml_time_us();
            LLAMA_LOG_INFO("lb7p: io_write t0_us=%lld n_xfer=%zu n_host=%zu bytes=%zu ser_us=%lld flush_us=%lld n_big=%zu bytes_big=%zu big_us=%lld\n",
                    (long long) lb7p_t0, winfos.size(), lb7p_n_host, lb7p_bytes, (long long) (lb7p_t0 - lb7p_t_ctor),
                    (long long) (lb7p_t1 - lb7p_t0), lb7p_n_big, lb7p_b_big, (long long) lb7p_us_big);
        }
#else
        // TODO: add backend support to batch tensor_get? or some other way to speed this up
        bool done_mt = false;
        if (llama_ckpt_mt_threads() > 1) { // OPT-277: LLAMA_RECURRENT_CKPT_MT
            std::vector<llama_ckpt_mt_job> jobs;
            jobs.reserve(winfos.size());
            for (const auto & winfo : winfos) {
                jobs.push_back({winfo.tensor, winfo.ptr, winfo.size, winfo.offset});
            }
            done_mt = llama_ckpt_mt_copy(jobs, /*to_host =*/ true);
        }
        if (!done_mt) {
            for (const auto & winfo : winfos) {
                ggml_backend_tensor_get(winfo.tensor, winfo.ptr, winfo.offset, winfo.size);
            }
        }
#endif
        committed = true;
        winfos.clear();
    }

    void discard() override {
        winfos.clear();
        discarded = true;
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for explicit commit()
        winfos.push_back({tensor, ptr, size, offset});

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;
    bool committed = false;
    bool discarded = false;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;
#ifdef LLAMA_LB7_PROBES
    const int64_t lb7p_t_ctor = ggml_time_us();
#endif
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len) : ptr(p), buf_size(len) {}

    ~llama_io_read_host() override {
        // Never flush uncommitted/discarded writes from a destructor.
    }

    void commit() override {
        if (discarded || committed) {
            return;
        }
if (llama_state_fast_copy(rinfos, /*to_host=*/false)) {
            committed = true;
            rinfos.clear();
            return;
        }
#ifdef LLAMA_LB7_PROBES
        // UFH14-LB7.1 probe: one line per flush = one llama_state_seq_set_data call (target or draft context).
        // ser_us = deserialization walk incl. find_slot (ctor -> flush), flush_us = all deferred host->device copies;
        // transfers of >= 1 MiB are timed individually (big_*). A temporary magic-only reader (no transfers) logs nothing.
        const int64_t lb7p_t0 = ggml_time_us();
        size_t  lb7p_bytes = 0, lb7p_n_big = 0, lb7p_b_big = 0, lb7p_n_host = 0;
        int64_t lb7p_us_big = 0;
        for (const auto & rinfo : rinfos) {
            lb7p_bytes += rinfo.size;
            lb7p_n_host += ggml_backend_buffer_is_host(rinfo.tensor->buffer) ? 1 : 0;
            if (rinfo.size >= (1u << 20)) {
                const int64_t lb7p_tb = ggml_time_us();
                ggml_backend_tensor_set(rinfo.tensor, rinfo.ptr, rinfo.offset, rinfo.size);
                lb7p_us_big += ggml_time_us() - lb7p_tb;
                lb7p_n_big++;
                lb7p_b_big += rinfo.size;
            } else {
                ggml_backend_tensor_set(rinfo.tensor, rinfo.ptr, rinfo.offset, rinfo.size);
            }
        }
        if (!rinfos.empty()) {
            const int64_t lb7p_t1 = ggml_time_us();
            LLAMA_LOG_INFO("lb7p: io_read t0_us=%lld n_xfer=%zu n_host=%zu bytes=%zu ser_us=%lld flush_us=%lld n_big=%zu bytes_big=%zu big_us=%lld\n",
                    (long long) lb7p_t0, rinfos.size(), lb7p_n_host, lb7p_bytes, (long long) (lb7p_t0 - lb7p_t_ctor),
                    (long long) (lb7p_t1 - lb7p_t0), lb7p_n_big, lb7p_b_big, (long long) lb7p_us_big);
        }
#else
        // flush the reads
        bool done_mt = false;
        if (llama_ckpt_mt_threads() > 1) { // OPT-277: LLAMA_RECURRENT_CKPT_MT
            std::vector<llama_ckpt_mt_job> jobs;
            jobs.reserve(rinfos.size());
            for (const auto & rinfo : rinfos) {
                jobs.push_back({rinfo.tensor, const_cast<uint8_t *>(rinfo.ptr), rinfo.size, rinfo.offset});
            }
            done_mt = llama_ckpt_mt_copy(jobs, /*to_host =*/ false);
        }
        if (!done_mt) {
            for (const auto & rinfo : rinfos) {
                ggml_backend_tensor_set(rinfo.tensor, rinfo.ptr, rinfo.offset, rinfo.size);
            }
        }
#endif
        committed = true;
        rinfos.clear();
    }

    void discard() override {
        rinfos.clear();
        discarded = true;
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save for explicit commit()
        rinfos.push_back({tensor, ptr, size, offset});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;
    bool committed = false;
    bool discarded = false;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;
#ifdef LLAMA_LB7_PROBES
    const int64_t lb7p_t_ctor = ggml_time_us();
#endif
};

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
        ggml_backend_tensor_set(tensor, temp_buffer.data(), offset, size);
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_write_device : public llama_io_write_i {
public:
    llama_io_write_device(
            uint8_t * p,
            size_t len,
            std::map<llama_seq_id, llama_memory_buffers> & mem_storage,
            llama_seq_id seq_id)
        : ptr(p), buf_size(len), mem_storage(mem_storage), seq_id(seq_id) {
    }

    ~llama_io_write_device() override {
        // Never mutate mem_storage or run device copies from a destructor.
    }

    void commit() override {
        if (discarded || committed) {
            return;
        }

        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            if (!winfo.tensor || !winfo.tensor->buffer) {
                throw std::runtime_error("invalid tensor in device state write");
            }
            const size_t el_size = ggml_element_size(winfo.tensor);
            if (el_size == 0 || (winfo.size % el_size) != 0 || winfo.offset + winfo.size > ggml_nbytes(winfo.tensor)) {
                throw std::runtime_error("invalid tensor slice in device state write");
            }

            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));
            if (!mbuf.ctx) {
                throw std::runtime_error("failed to allocate ggml context for device state write");
            }

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            const int64_t n = (int64_t) ((winfo.size / ggml_element_size(winfo.tensor)) * ggml_blck_size(winfo.tensor->type));

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
        }

        auto & mbufs = mem_storage[seq_id];

        // Remove stale buffer types no longer present in this checkpoint (e.g. PARTIAL_ONLY or empty save)
        for (auto it = mbufs.begin(); it != mbufs.end(); ) {
            if (mbufs_new.find(it->first) == mbufs_new.end()) {
                it = mbufs.erase(it);
            } else {
                ++it;
            }
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (org0->type != org1->type || !ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));
                    if (!mbuf_cur.buf) {
                        throw std::runtime_error("failed to allocate device buffer for state write");
                    }

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf_cur.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                ggml_backend_tensor_copy(mbuf_cur.org[i], mbuf_cur.cpy[i]);
            }
        }

        committed = true;
        winfos.clear();
    }

    void discard() override {
        winfos.clear();
        discarded = true;
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for explicit commit()
        winfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;
    bool committed = false;
    bool discarded = false;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    std::map<llama_seq_id, llama_memory_buffers> & mem_storage;
    llama_seq_id seq_id = -1;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs) {
    }

    ~llama_io_read_device() override {
        // Never flush deferred writes or assert from a destructor:
        // - On success, commit() validates and copies inside the caller's try/catch.
        // - On failure / discard / unwind, pending writes MUST be dropped cleanly (KPF-RESTORE-RECOVERY / UA-3).
    }

    void commit() override {
        if (discarded || committed) {
            return;
        }

        if (buf_size != 0) {
            throw std::runtime_error("device state buffer was not fully consumed");
        }

        llama_memory_buffers mbufs_new;

        for (const auto & rinfo : rinfos) {
            if (!rinfo.tensor || !rinfo.tensor->buffer) {
                throw std::runtime_error("invalid destination tensor in device state restore");
            }
            const size_t el_size = ggml_element_size(rinfo.tensor);
            if (el_size == 0 || (rinfo.size % el_size) != 0 || rinfo.offset + rinfo.size > ggml_nbytes(rinfo.tensor)) {
                throw std::runtime_error("invalid destination tensor slice in device state restore");
            }

            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));
            if (!mbuf.ctx) {
                throw std::runtime_error("failed to allocate ggml context for device state restore");
            }

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            const int64_t n = (int64_t) ((rinfo.size / ggml_element_size(rinfo.tensor)) * ggml_blck_size(rinfo.tensor->type));

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d(mbuf.ctx.get(), rinfo.tensor, n, rinfo.offset));

            ggml_backend_view_init(mbuf.org.back());
        }

        // Pass 1: validate EVERY buffer and tensor layout BEFORE executing any device copy
        // so any mismatch aborts with zero writes executed.
        if (mbufs_new.size() != mbufs.size()) {
            throw std::runtime_error("device memory buffer type count mismatch");
        }

        for (const auto & [buft, mbuf] : mbufs_new) {
            const auto it = mbufs.find(buft);
            if (it == mbufs.end()) {
                throw std::runtime_error("missing device memory buffer for buffer type");
            }

            const auto & mbuf_cur = it->second;

            if (!mbuf_cur.buf ||
                mbuf_cur.n_tensors != mbuf.n_tensors ||
                mbuf_cur.total_size != mbuf.total_size ||
                mbuf_cur.cpy.size() != mbuf.org.size()) {
                throw std::runtime_error("device memory buffer mismatch");
            }

            for (size_t i = 0; i < mbuf_cur.cpy.size(); ++i) {
                if (mbuf_cur.cpy[i]->type != mbuf.org[i]->type ||
                    !ggml_are_same_shape(mbuf_cur.cpy[i], mbuf.org[i])) {
                    throw std::runtime_error("device memory tensor layout mismatch");
                }
            }
        }

        // Pass 2: all checks succeeded; execute the deferred copies.
        for (const auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            for (size_t i = 0; i < mbuf_cur.cpy.size(); ++i) {
                ggml_backend_tensor_copy(mbuf_cur.cpy[i], mbuf.org[i]);
            }
        }

        committed = true;
        rinfos.clear();
    }

    void discard() override {
        rinfos.clear();
        discarded = true;
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save for explicit commit()
        rinfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;
    bool committed = false;
    bool discarded = false;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    const llama_memory_buffers & mbufs;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    llama_io_write_host io(dst, size);
    try {
        if (dst == nullptr && size > 0) {
            throw std::runtime_error("null state buffer");
        }
        const size_t n_written = state_write_data(io);
        io.commit();
        return n_written;
    } catch (const std::exception & err) {
        io.discard();
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    llama_io_read_host io(src, size);
    try {
        if (src == nullptr && size > 0) {
            throw std::runtime_error("null state buffer");
        }
        const size_t n_read = state_read_data(io);
        io.commit();
        return n_read;
    } catch (const std::exception & err) {
        io.discard();
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        return 0;
    }
}

static constexpr uint32_t io_magic = 0xaf143cd8;

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_write_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage, seq_id);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size);
    }

    try {
        if (dst == nullptr && size > 0) {
            throw std::runtime_error("null sequence state buffer");
        }

        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        const size_t n_written = state_seq_write_data(*io, seq_id, flags);
        io->commit();
        return n_written;
    } catch (const std::exception & err) {
        io->discard();
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    if (seq_id < 0 || (uint32_t) seq_id >= cparams.n_seq_max) {
        LLAMA_LOG_ERROR("%s: invalid seq_id %d (n_seq_max = %u)\n", __func__, seq_id, cparams.n_seq_max);
        return 0;
    }

    std::unique_ptr<llama_io_read_i> io;

    try {
        if (src == nullptr && size > 0) {
            throw std::runtime_error("null sequence state buffer");
        }

        if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
            // Read header (magic + source seq_id) inside the recoverable try block
            // before looking up on-device storage.
            llama_io_read_host io_hdr(src, size);

            uint32_t magic_read;
            io_hdr.read(&magic_read, sizeof(magic_read));
            if (io_magic != magic_read) {
                throw std::runtime_error("wrong sequence state magic");
            }

            llama_seq_id seq_id_read;
            io_hdr.read(&seq_id_read, sizeof(seq_id_read));

            const auto it = mem_storage.find(seq_id_read);
            if (it == mem_storage.end()) {
                throw std::runtime_error(format("missing on-device state storage for seq_id %d", seq_id_read));
            }

            io = std::make_unique<llama_io_read_device>(src, size, it->second);
        } else {
            io = std::make_unique<llama_io_read_host>(src, size);
        }

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        const size_t n_read = state_seq_read_data(*io, seq_id, flags);
        if (n_read != size) {
            throw std::runtime_error("sequence state buffer was not fully consumed");
        }
        io->commit();

        return n_read;
    } catch (const std::exception & err) {
        if (io) {
            io->discard();
        }
        if (memory) {
            memory->seq_rm(seq_id, -1, -1);
        }
        if (kv_mirror) {
            kv_mirror->on_state_read(seq_id);
        }
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    if (seq_id < 0 || (uint32_t) seq_id >= cparams.n_seq_max) {
        return 0;
    }

#ifdef _WIN32
    // Reject reparse-point links and non-files before opening a path on Windows.
    if (!std::filesystem::is_regular_file(std::filesystem::symlink_status(std::filesystem::u8path(filepath)))) {
        return 0;
    }
    FILE * fp = ggml_fopen(filepath, "rb");
#else
    const int fd = open(filepath, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        return 0;
    }
    struct stat st;
    FILE * fp = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) ? fdopen(fd, "rb") : nullptr;
    if (!fp) {
        close(fd);
    }
#endif
    if (!fp) {
        return 0;
    }
    auto close_file = [](FILE * f) { fclose(f); };
    const std::unique_ptr<FILE, decltype(close_file)> handle(fp, close_file);
    llama_file file(handle.get());

    constexpr size_t header_size = 3 * sizeof(uint32_t);
    if (file.size() < header_size) {
        throw std::runtime_error("truncated sequence state file header");
    }

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    const uint32_t n_token_count = file.read_u32();
    if (n_token_count > n_token_capacity || n_token_count > (file.size() - header_size) / sizeof(llama_token)) {
        throw std::runtime_error("invalid token count in sequence state file");
    }
    file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);

    const size_t state_size = file.size() - file.tell();
    try {
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread || nread != state_size || fgetc(handle.get()) != EOF || ferror(handle.get())) {
            throw std::runtime_error("sequence state file was not fully consumed");
        }
    } catch (...) {
        if (memory) {
            memory->seq_rm(seq_id, -1, -1);
        }
        if (kv_mirror) {
            kv_mirror->on_state_read(seq_id);
        }
        throw;
    }

    *n_token_count_out = n_token_count;
    return file.size();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    if (kv_mirror) {
        kv_mirror->on_state_read(-1);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    GGML_UNUSED(seq_id);

    if (memory) {
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    GGML_UNUSED(seq_id);

    if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    if (kv_mirror) {
        kv_mirror->on_state_read(seq_id);
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
#ifdef GGML_CPU_PROF
    // DS41-C4: the reconciliation denominator.  t_eval_us / n_eval is the measured wall time of
    // one decode token; the node profile and the host phases must account for it.
    llama_host_prof_set_eval(t_eval_us, n_eval, t_p_eval_us, n_p_eval);
#endif
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (moe_cache) {
        for (const auto & [buft, size] : moe_cache->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (model.hparams.no_alloc) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += backend_buf_exp_size[i];
        }
    } else {
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend);
            for (const auto & s : gf_sched_cache) { // OPT-146: compute buffers of the cached graphs
                ret[buft].compute += ggml_backend_sched_get_buffer_size(s.get(), backend);
            }
        }
    }
    return ret;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch                    & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.n_tokens = n_batch;
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            batch.token   [pos_batch]    = tokens[pos_ctx + pos_batch];
            batch.pos     [pos_batch]    = pos_ctx + pos_batch;
            batch.n_seq_id[pos_batch]    = 1;
            batch.seq_id  [pos_batch][0] = 0;
            batch.logits  [pos_batch]    = true;
        }

        if (!balloc->init(batch, model.vocab, nullptr, model.hparams.n_embd_inp(), cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max, true)) {
            LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
            return;
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            auto * res = gf_res_prev.get();

            const auto gparams = graph_params(res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type));

            res->reset();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            copy_experts.reset();
            sync_tracker.mark_dirty();
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    struct llama_batch batch = llama_batch_init(n_batch, 0, 1);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    llama_batch_free(batch);
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_outputs_max               =*/ 0,
        /*.kv_affine_chunk             =*/ 0,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.dca_chunk_size              =*/ 0,
        /*.dca_local_size              =*/ 0,
        /*.dca_orig_ctx                =*/ 0,
        /*.defrag_thold                =*/ -1.0f,
        /*.moe_spec_budget             =*/ 0,
        /*.moe_spec_min_batch          =*/ 4,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.moe_cache_size              =*/ 0,
        /*.moe_cache_cpu_share         =*/ 0.0f,
        /*.kv_exact_tail               =*/ 0,
        /*.kv_oars_mask                =*/ nullptr,
        /*.kv_oars_profile             =*/ nullptr,
        /*.kv_oars_tail                =*/ 0,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.cpu_fused_moe_upgate        =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
    };

    if (const char * env = std::getenv("LLAMA_KV_EXACT_TAIL")) {
        char * end = nullptr;
        const long n = std::strtol(env, &end, 10);
        if (end != env && !*end && n >= 0 && n <= 1024) {
            result.kv_exact_tail = (uint32_t) n;
        }
    }
    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if ((model->hparams.is_mla() || model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41) &&
            params.type_k != params.type_v) {
        LLAMA_LOG_ERROR("%s: model does not support different K (%s) and V (%s) cache types\n", __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        return nullptr;
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_k(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_v(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        model->hparams.n_layer_nextn == 0) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }

    try {
        auto * ctx = new llama_context(*model, params);
        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

// deprecated
llama_context * llama_new_context_with_model(
                 llama_model * model,
        llama_context_params   params) {
    return llama_init_from_model(model, params);
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_rowexact(llama_context * ctx, bool enabled) {
    ctx->set_rowexact(enabled);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

void llama_set_warmup(llama_context * ctx, bool warmup) {
    ctx->set_warmup(warmup);
}

bool llama_context::shared_compute_buffers_active() const {
    return sched && ggml_backend_sched_buffers_shared(sched.get());
}

static bool llama_share_compute_buffers_env() {
    const char * env = getenv("LLAMA_SHARE_COMPUTE_BUFFERS");
    return env != nullptr && atoi(env) == 1;
}

bool llama_context::attach_shared_compute_buffers(llama_context * parent) {
    if (!llama_share_compute_buffers_env() || parent == nullptr || parent == this ||
            share_parent || share_child || parent->share_parent || parent->share_child ||
            cparams.pipeline_parallel || parent->cparams.pipeline_parallel ||
            (graph_cache_slots > 1 && !dflash_dual_arena) || (parent->graph_cache_slots > 1 && !parent->dflash_dual_arena) || !parent->sched || sched_catchup || parent->sched_catchup) {
        return false;
    }
    // no deferred reads may survive into the shared buffers
    synchronize();
    logits_lazy_flush();
    parent->synchronize();
    parent->logits_lazy_flush();

    share_parent = parent;
    parent->share_child = this;
    sched_need_reserve = true;
    sched_reserve(); // re-creates our scheduler inside the parent's pool (or unlinks on failure)
    const bool ok = share_parent != nullptr && shared_compute_buffers_active();
    if (ok) {
        // the parent's graph may now be stale (pool grown): its next ubatch rebuilds it
        LLAMA_LOG_INFO("%s: LLAMA_SHARE_COMPUTE_BUFFERS=1: sharing compute buffers with the parent context (generation %llu)\n",
                __func__, (unsigned long long) ggml_backend_sched_buffers_generation(sched.get()));
    }
    return ok;
}

bool llama_attach_shared_compute_buffers(llama_context * child, llama_context * parent) {
    return child != nullptr && child->attach_shared_compute_buffers(parent);
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

const float * llama_get_logits_ith_ro(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    const float * res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith_ro(i);
    }

    return res;
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

bool llama_set_stopharm_tap_layer(llama_context * ctx, int32_t layer_idx) {
    return ctx->stopharm_tap_set(layer_idx);
}

int32_t llama_get_stopharm_tap_layer(const llama_context * ctx) {
    return ctx->stopharm_tap_layer();
}

const float * llama_get_stopharm_tap_hidden(llama_context * ctx, int32_t i) {
    if (ctx->stopharm_tap_layer() < 0) {
        return nullptr;
    }
    ctx->synchronize();
    return ctx->stopharm_tap_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

bool llama_set_layer_inp_attn_mix(llama_context * ctx, bool value) {
    return ctx->set_layer_inp_attn_mix(value);
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

bool llama_set_dflash_dev_inject(llama_context * ctx, bool enable) {
    return ctx->set_dflash_dev_inject(enable);
}

bool llama_mtp_zerocopy_init(llama_context * target, llama_context * draft) {
    return target->mtp_zerocopy_init(*draft);
}

void llama_mtp_copy_h(llama_context * dst, int32_t dst_row, llama_context * src, int32_t src_row) {
    dst->mtp_copy_h(dst_row, *src, src_row);
}

bool llama_get_dflash_dev_inject(const llama_context * ctx) {
    return ctx->get_dflash_dev_inject();
}

bool llama_set_dflash_bifocal_residual(llama_context * ctx, const float * rows, uint32_t n_tokens_total, uint32_t n_embd) {
    return ctx->set_bifocal_residual(rows, n_tokens_total, n_embd);
}

bool llama_bifocal_capture(llama_context * ctx, int32_t layer, uint32_t history, uint32_t heads, uint32_t kv_heads, uint32_t dim) {
    return ctx->set_bifocal_capture(layer, history, heads, kv_heads, dim);
}

bool llama_bifocal_read_q(llama_context * ctx, llama_seq_id seq, llama_pos p0, llama_pos p1, float * q, size_t capacity) {
    return ctx->read_bifocal_q(seq, p0, p1, q, capacity);
}

bool llama_bifocal_read_kv(llama_context * ctx, llama_seq_id seq, llama_pos p0, llama_pos p1,
        float * k, float * v, size_t capacity) {
    auto * kv = attention_caches(ctx->get_memory()).first;
    if (!kv || ctx->bifocal_layer() < 0 || (!k && !v)) {
        return false;
    }
    ctx->synchronize();
    return !kv->get_has_shift() && kv->read_layer_f32(seq, p0, p1, ctx->bifocal_layer(), k, v, capacity) != 0;
}

bool llama_bifocal_gpu_attach(llama_context * ctx_tgt, llama_context * ctx_dft, int32_t target_layer,
        const ggml_bifocal_gpu_config * cfg) {
    return ctx_tgt && ctx_dft && cfg && ctx_tgt->bifocal_gpu_attach(*ctx_dft, target_layer, *cfg);
}

void llama_bifocal_gpu_detach(llama_context * ctx_tgt, llama_context * ctx_dft) {
    if (ctx_tgt && ctx_dft) {
        ctx_tgt->bifocal_gpu_detach(*ctx_dft);
    }
}

void llama_bifocal_gpu_reset_seq(llama_context * ctx_tgt, llama_seq_id seq_id) {
    if (ctx_tgt) {
        ctx_tgt->bifocal_gpu_reset_seq(seq_id);
    }
}

bool llama_bifocal_gpu_prepare_batch(llama_context * ctx_tgt, llama_context * ctx_dft,
        const llama_seq_id * seq_ids, const int32_t * lengths, const int32_t * tok_offsets,
        const int32_t * block_lens, int32_t n_active_seqs) {
    return ctx_tgt && ctx_dft && ctx_tgt->bifocal_gpu_prepare_batch(*ctx_dft, seq_ids, lengths,
            tok_offsets, block_lens, n_active_seqs);
}

int32_t llama_bifocal_gpu_debug_get_slots(llama_context * ctx_tgt, llama_seq_id seq_id,
        int32_t * out_slots, int32_t capacity) {
    return ctx_tgt ? ctx_tgt->bifocal_gpu_debug_get_slots(seq_id, out_slots, capacity) : 0;
}

void llama_set_dflash_dev_select(llama_context * ctx, bool enable) {
    ctx->set_dflash_dev_select(enable);
}

bool llama_get_dflash_dev_select(const llama_context * ctx) {
    return ctx->get_dflash_dev_select();
}

bool llama_set_ink2_dev_ring(llama_context * ctx, bool enable, uint32_t ring_rows) {
    return ctx->set_ink2_dev_ring(enable, ring_rows);
}

bool llama_get_ink2_dev_ring(const llama_context * ctx) {
    return ctx->get_ink2_dev_ring();
}

void llama_set_ink2_dev_ring_read_slots(llama_context * ctx, const int32_t * slots, uint32_t n) {
    ctx->set_ink2_dev_ring_read_slots(slots, n);
}

bool llama_get_kv_unified(const llama_context * ctx) {
    return ctx->get_kv_unified();
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

bool llama_cafe4_target_configure(struct llama_context * ctx, int mode) {
    auto * r = recurrent_memory(ctx);
    if (mode < 0 || mode > 2 || !r || r->n_rs_seq == 0) {
        return false;
    }
    r->cafe4_selected.store(0);
    r->cafe4_faulted.store(0);
    r->cafe4_mode.store(mode);
    return true;
}

bool llama_cafe4_target_counts(const struct llama_context * ctx, uint64_t * selected, uint64_t * faulted) {
    auto * r = recurrent_memory(ctx);
    if (!r || !selected || !faulted) {
        return false;
    }
    *selected = r->cafe4_selected.load();
    *faulted  = r->cafe4_faulted.load();
    return true;
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize();

    return ctx->get_embeddings_layer_inp(lid);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

void llama_device_accept_stats(const llama_context * ctx, int64_t * lazy_skipped, int64_t * flushed) {
    if (lazy_skipped) {
        *lazy_skipped = ctx->n_lazy_skipped();
    }
    if (flushed) {
        *flushed = ctx->n_lazy_flushed();
    }
}

bool llama_spec_sample_accept(llama_context * ctx, const int32_t * idxs, ssa_request * rq, ssa_result * res) {
    ctx->synchronize();

    return ctx->spec_sample_accept(idxs, *rq, *res);
}

void llama_sync_stats(const llama_context * ctx, int64_t * sync_executed, int64_t * sync_skipped) {
    if (sync_executed) {
        *sync_executed = ctx->n_sync_executed();
    }
    if (sync_skipped) {
        *sync_skipped = ctx->n_sync_skipped();
    }
}

llama_token llama_get_argmax_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_argmax_ith(i);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

int64_t llama_n_fused_decode(const struct llama_context * ctx) {
    return ctx->get_n_fused_decode();
}

bool llama_fused_decode_env_enabled(void) {
    // GGML_FUSED_DECODE_OFF (any value) forces the graph path and wins over ON;
    // it is kept for back-compat and is a no-op on its own now that OFF is the default
    if (getenv("GGML_FUSED_DECODE_OFF") != NULL) {
        return false;
    }
    // GGML_FUSED_DECODE_ON opts in; unset, empty or "0" keeps the default graph path
    const char * on = getenv("GGML_FUSED_DECODE_ON");
    return on != NULL && on[0] != '\0' && strcmp(on, "0") != 0;
}

// chunk-KV reuse (experimental; see llama-ext.h)

static constexpr uint32_t chunk_kv_magic = 0x31564b43; // "CKV1"

static llama_kv_cache * chunk_kv_cache(const llama_context * ctx, std::string * why) {
    if (ctx->get_cparams().dca_chunk_size > 0) {
        if (why) *why = "dual chunk attention does not support K-shift";
        return nullptr;
    }
    auto * kv = dynamic_cast<llama_kv_cache *>(ctx->get_memory());
    if (!kv) {
        if (why) {
            *why = "memory is not a plain attention KV cache (hybrid/recurrent/iswa or none)";
        }
        return nullptr;
    }
    if (!kv->chunk_supported(why)) {
        return nullptr;
    }
    return kv;
}

bool llama_chunk_kv_supported(const struct llama_context * ctx, char * why, size_t why_size) {
    std::string w;
    const bool ok = chunk_kv_cache(ctx, &w) != nullptr;
    if (!ok && why && why_size > 0) {
        snprintf(why, why_size, "%s", w.c_str());
    }
    return ok;
}

size_t llama_chunk_kv_export(struct llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    std::string why;
    auto * kv = chunk_kv_cache(ctx, &why);
    if (!kv) {
        LLAMA_LOG_WARN("%s: chunk-KV export refused: %s\n", __func__, why.c_str());
        return 0;
    }

    ctx->synchronize();

    try {
        if (dst == nullptr) {
            llama_io_write_dummy io(false);
            io.write(&chunk_kv_magic, sizeof(chunk_kv_magic));
            return kv->chunk_export(io, seq_id, p0, p1) ? io.n_bytes() : 0;
        }

        size_t n = 0;
        bool ok = false;
        {
            llama_io_write_host io(dst, size);
            io.write(&chunk_kv_magic, sizeof(chunk_kv_magic));
            ok = kv->chunk_export(io, seq_id, p0, p1);
            n = io.n_bytes();
            if (ok) {
                io.commit();
            } else {
                io.discard();
            }
        }
        return ok ? n : 0;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: chunk-KV export failed: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_chunk_kv_inject(struct llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_pos pos_delta) {
    std::string why;
    auto * kv = chunk_kv_cache(ctx, &why);
    if (!kv) {
        LLAMA_LOG_WARN("%s: chunk-KV inject refused: %s\n", __func__, why.c_str());
        return 0;
    }

    ctx->synchronize();

    try {
        size_t n = 0;
        bool ok = false;
        {
            llama_io_read_host io(src, size);
            uint32_t magic = 0;
            io.read(&magic, sizeof(magic));
            if (magic != chunk_kv_magic) {
                throw std::runtime_error("wrong chunk magic");
            }
            ok = kv->chunk_inject(io, seq_id, pos_delta);
            n = io.n_bytes();
            if (ok) {
                io.commit();
            } else {
                io.discard();
            }
        }
        return ok ? n : 0;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: chunk-KV inject failed: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_chunk_kv_read_f32(struct llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1, float * k_out, float * v_out, size_t * n_v_out) {
    std::string why;
    auto * kv = chunk_kv_cache(ctx, &why);
    if (!kv) {
        return 0;
    }
    ctx->synchronize();
    ctx->memory_update(false);
    if (kv->get_has_shift()) {
        LLAMA_LOG_ERROR("%s: pending K-shift could not be applied\n", __func__);
        return 0;
    }

    return kv->chunk_read_f32(seq_id, p0, p1, k_out, v_out, n_v_out);
}

size_t llama_chunk_kv_read_layer_k_f32(struct llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1,
        uint32_t layer, float * out, size_t capacity) {
    std::string why;
    auto * kv = chunk_kv_cache(ctx, &why);
    if (!kv) return 0;
    ctx->synchronize();
    ctx->memory_update(false);
    if (kv->get_has_shift()) return 0;
    return kv->chunk_read_layer_k_f32(seq_id, p0, p1, layer, out, capacity);
}

bool llama_chunk_kv_apply_shift(struct llama_context * ctx) {
    ctx->synchronize();
    return ctx->memory_update(false);
}

bool llama_chunk_kv_rope_selfcheck(struct llama_context * ctx, llama_pos delta, double * nmse_out) {
    std::string why;
    auto * kv = chunk_kv_cache(ctx, &why);
    if (!kv) {
        LLAMA_LOG_WARN("%s: chunk-KV rope self-check skipped: %s\n", __func__, why.c_str());
        return false;
    }
    ctx->synchronize();
    return kv->chunk_rope_selfcheck(ctx, delta, nmse_out);
}

void llama_context::set_allow_pos_holes(bool value) {
    balloc->allow_pos_holes = value;
}

int32_t llama_chunk_kv_decode_at(struct llama_context * ctx, struct llama_batch batch) {
    std::string why;
    auto * kv = chunk_kv_cache(ctx, &why);
    if (!kv) {
        LLAMA_LOG_WARN("%s: chunk-KV sparse decode refused: %s\n", __func__, why.c_str());
        return -1;
    }
    if (batch.n_tokens <= 0 || !batch.token || !batch.pos || !batch.seq_id || !batch.n_seq_id) {
        LLAMA_LOG_ERROR("%s: needs a token batch with explicit pos and seq_id\n", __func__);
        return -1;
    }

    if (batch.n_seq_id[0] != 1 || !batch.seq_id[0] || batch.pos[0] < 0 ||
            int64_t(batch.pos[0]) + batch.n_tokens > std::numeric_limits<llama_pos>::max()) {
        LLAMA_LOG_ERROR("%s: invalid initial sequence or position range\n", __func__);
        return -1;
    }

    const llama_seq_id seq = batch.seq_id[0][0];
    if (seq < 0 || (uint32_t) seq >= llama_n_seq_max(ctx)) {
        LLAMA_LOG_ERROR("%s: invalid seq_id %d\n", __func__, (int) seq);
        return -1;
    }
    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        if (batch.n_seq_id[i] != 1 || !batch.seq_id[i] || batch.seq_id[i][0] != seq) {
            LLAMA_LOG_ERROR("%s: one sequence per batch, one sequence per token\n", __func__);
            return -1;
        }
        if (batch.pos[i] != batch.pos[0] + i) {
            LLAMA_LOG_ERROR("%s: positions must be consecutive (token %d has pos %d, first %d)\n", __func__, i,
                    (int) batch.pos[i], (int) batch.pos[0]);
            return -1;
        }
    }
    ctx->synchronize();

    // a position already present in the sequence would become a second cell with the same pos: refuse
    if (!kv->chunk_range_free(seq, batch.pos[0], batch.pos[0] + batch.n_tokens)) {
        LLAMA_LOG_ERROR("%s: positions [%d, %d) are not free in sequence %d (seq_rm them first)\n", __func__,
                (int) batch.pos[0], (int) (batch.pos[0] + batch.n_tokens), (int) seq);
        return -1;
    }

    ctx->set_allow_pos_holes(true);
    int32_t ret = -1;
    try {
        ret = llama_decode(ctx, batch);
    } catch (...) {
        ctx->set_allow_pos_holes(false);
        throw;
    }
    ctx->set_allow_pos_holes(false);
    return ret;
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm(seq_id, p0, p1);
}

bool llama_memory_tree_accept(
        llama_memory_t mem,
          llama_seq_id seq_id,
        const int32_t * cols,
               int32_t n_cols) {
    if (!mem) {
        return false;
    }

    return mem->tree_accept(seq_id, cols, n_cols);
}

uint64_t llama_memory_rs_refused_rollbacks(llama_memory_t mem) {
    return mem ? mem->rs_refused_rollbacks() : 0;
}

bool llama_memory_seq_snap_begin(llama_memory_t mem, llama_seq_id seq_id, int32_t n_back) {
    if (!mem || n_back < 0) {
        return false;
    }
    return mem->seq_snap_begin(seq_id, (uint32_t) n_back);
}

void llama_memory_seq_snap_end(llama_memory_t mem, llama_seq_id seq_id) {
    if (mem) {
        mem->seq_snap_end(seq_id);
    }
}

bool llama_memory_set_state_write_pos_cap(llama_memory_t mem, llama_pos cap) {
    if (!mem) {
        return false;
    }
    return mem->set_state_write_pos_cap(cap);
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

bool llama_memory_seq_cp_ext(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1,
llama_memory_seq_cp_flags flags) {
    if (!mem) {
        return false;
    }

    if (flags & LLAMA_MEMORY_SEQ_CP_FLAGS_ATTN_ONLY) {
        return mem->seq_cp_attn(seq_id_src, seq_id_dst, p0, p1);
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);

    return true;
}

bool llama_memory_get_cell_stats(
        llama_memory_t mem,
        struct llama_memory_cell_stats * stats,
               int32_t n_seq,
               int64_t * seq_private,
               int64_t * seq_shared) {
    if (stats) {
        *stats = { 0, 0, 0 };
    }
    for (int32_t s = 0; s < n_seq; ++s) {
        if (seq_private) {
            seq_private[s] = 0;
        }
        if (seq_shared) {
            seq_shared[s] = 0;
        }
    }

    if (!mem) {
        return false;
    }

    int64_t n_size   = 0;
    int64_t n_used   = 0;
    int64_t n_shared = 0;

    if (!mem->cell_stats(n_size, n_used, n_shared, n_seq, seq_private, seq_shared)) {
        return false;
    }

    if (stats) {
        stats->n_size   = n_size;
        stats->n_used   = n_used;
        stats->n_shared = n_shared;
    }

    return true;
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_clear_rollback(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_clear_rollback(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

bool llama_memory_set_beta(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos pos,
                 float beta) {
    return mem ? mem->set_beta(seq_id, pos, beta) : false;
}

bool llama_context_can_reuse_full_prefix(const llama_context * ctx, llama_seq_id seq_id, llama_pos end) {
    if (!ctx || !ctx->get_cparams().causal_attn || !ctx->get_memory()) {
        return false;
    }
    return ctx->get_memory()->seq_can_reuse_full_prefix(seq_id, end);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

// llama state API

// deprecated
size_t llama_get_state_size(llama_context * ctx) {
    return llama_state_get_size(ctx);
}

// deprecated
size_t llama_copy_state_data(llama_context * ctx, uint8_t * dst) {
    return llama_state_get_data(ctx, dst, -1);
}

// deprecated
size_t llama_set_state_data(llama_context * ctx, const uint8_t * src) {
    return llama_state_set_data(ctx, src, -1);
}

// deprecated
bool llama_load_session_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    return llama_state_load_file(ctx, path_session, tokens_out, n_token_capacity, n_token_count_out);
}

// deprecated
bool llama_save_session_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    return llama_state_save_file(ctx, path_session, tokens, n_token_count);
}

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}
size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}
