#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-dflash-arena.h"
#include "llama-graph.h"
#include "llama-adapter.h"
#include "llama-sync-plan.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-moe-cache.h"
#include "llama-mmap-evict.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"

#include <map>
#include <unordered_map>
#include <vector>

struct llama_model;
struct ssa_request; // ggml-cuda/spec-sample-accept.cuh
struct ssa_result;
class llama_batch_allocr;
class llama_moe_cache;

// HSF-5.P host KV mirror (experimental), see llama-kv-host-mirror-bind.h
struct llama_kv_mirror;

// KVQ-KMEAN-DUMP-HOOK-1 opt-in post-RoPE K/Q dump hook (default OFF, zero overhead when unset)
class llama_kvq_dump;
struct llama_gatesight_capture;
class llama_moer_extract;

class llama_io_read_i;
class llama_io_write_i;

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;

// stores copy of the memory in device buffer. used for fast state save/load
struct llama_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org;
    std::vector<ggml_tensor *> cpy;
};

using llama_memory_buffers = std::map<ggml_backend_buffer_type_t, llama_memory_buffer>;

struct llama_context {
    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params);

    ~llama_context();

    llama_gatesight_capture * get_gatesight() const { return gatesight.get(); } // null unless LLAMA_GATESIGHT_MODEL

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();

    // DF2-DRAFT-SHARED-COMPUTE-BUF-1 (LLAMA_SHARE_COMPUTE_BUFFERS=1): this (child, e.g. a draft context) reuses
    // the compute buffers of parent; the parent must outlive the child. returns true when sharing is active
    bool attach_shared_compute_buffers(llama_context * parent);
    bool shared_compute_buffers_active() const;

    void synchronize();

    const llama_model   & get_model()   const;
    const llama_cparams & get_cparams() const;

    ggml_backend_sched_t get_sched() const;

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_seq_max() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;

    // HSF-5.P host KV mirror (experimental); defined in llama-kv-host-mirror-bind.cpp
    bool              kv_mirror_enable(const char * spec);
    llama_kv_mirror * get_kv_mirror() const { return kv_mirror.get(); }
    size_t            kv_mirror_seq_load_file(const char * filepath, llama_seq_id seq_id, llama_token * tokens_out,
                                              size_t n_token_capacity, size_t * n_token_count_out);

    // return true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);
    const float * get_logits_ith_ro(int32_t i); // OPT-262
    llama_token get_argmax_ith(int32_t i);

    // LLAMA_DEVICE_SAMPLED_ACCEPT: sampled verify of the output rows idxs[0 .. rq.n_rows) on the device that holds the
    // deferred logits. Fills rq.row / rq.n_vocab. false: not decided, the logits are still available to the host path
    bool spec_sample_accept(const int32_t * idxs, ssa_request & rq, ssa_result & res);
    int64_t n_lazy_skipped() const { return n_logits_lazy_skip; }
    int64_t n_lazy_flushed() const { return n_logits_lazy_flush; }
    int64_t n_lazy_rows() const { return n_logits_lazy_rows; }
    int64_t n_lazy_discarded_rows() const { return n_logits_lazy_discard_rows; }
    int64_t n_sync_executed() const { return sync_tracker.n_executed; }
    int64_t n_sync_skipped()  const { return sync_tracker.n_skipped;  }

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);

    // V15-STOPHARM-IN-SERVER-PROBE-HOOK-1 single-layer hidden tap (-1 = off)
    bool          stopharm_tap_set(int32_t il);
    int32_t       stopharm_tap_layer() const { return cparams.stopharm_tap_il; }
    const float * stopharm_tap_ith(int32_t i);
    int64_t       stopharm_tap_dim() const; // floats per tap row (n_embd; n_embd*hc for QWEN4EXP)
    float * get_embeddings_seq(llama_seq_id seq_id);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);

    float * get_embeddings_layer_inp(uint32_t lid);

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    void set_embeddings (bool value);
    void set_rowexact   (bool enabled);
    void set_embeddings_nextn(bool value, bool masked);
    bool set_dflash_dev_inject(bool enable);
    bool mtp_zerocopy_init(llama_context & draft);
    void mtp_copy_h(int32_t dst_row, llama_context & src, int32_t src_row);
    bool get_dflash_dev_inject() const { return cparams.dflash_dev_inject != nullptr; }
    bool set_bifocal_residual(const float * rows, uint32_t n_tokens_total, uint32_t n_embd);
    bool set_bifocal_capture(int32_t layer, uint32_t history, uint32_t heads, uint32_t kv_heads, uint32_t dim);
    bool read_bifocal_q(llama_seq_id seq, llama_pos p0, llama_pos p1, float * q, size_t capacity) const;
    bool bifocal_gpu_attach(llama_context & draft, int32_t layer, const ggml_bifocal_gpu_config & cfg);
    void bifocal_gpu_detach(llama_context & draft);
    void bifocal_gpu_reset_seq(llama_seq_id seq);
    bool bifocal_gpu_prepare_batch(llama_context & draft, const llama_seq_id * ids, const int32_t * lengths,
                                   const int32_t * offsets, const int32_t * blocks, int32_t count);
    int32_t bifocal_gpu_debug_get_slots(llama_seq_id seq, int32_t * out, int32_t capacity);
    int32_t bifocal_layer() const { return bifocal_il; }

    void set_dflash_dev_select(bool enable);
    bool get_dflash_dev_select() const { return cparams.dflash_dev_select; }
    bool set_ink2_dev_ring(bool enable, uint32_t ring_rows);
    bool get_ink2_dev_ring() const { return cparams.ink2_dev_ring != nullptr; }
    void set_ink2_dev_ring_read_slots(const int32_t * slots, uint32_t n);
    bool get_kv_unified() const { return cparams.kv_unified; }
    bool set_layer_inp_attn_mix(bool enable);
    void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_nextn_layer_offset(int32_t offset);
    void set_causal_attn(bool value);
    void set_warmup(bool value);

    void set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret);

    int encode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp);

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);

    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();

    llama_memory_breakdown memory_breakdown() const;

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);

    // TODO: more flexible combinations of logical/physical batch size and context size
    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch                    & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

private:
    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs);

    void output_reorder();

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // async-copy enabled layer-input tensors (per cparams.output_layer_inp)
    // from backend into host-side embd_layer_inp buffers
    void extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens);

    //
    // graph
    //

public:
    uint32_t graph_max_nodes(uint32_t n_tokens) const;

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    ggml_status graph_compute(ggml_cgraph * gf, bool batched);

    // Experimental opt-in mapped-page eviction, implemented at proven graph
    // last-use boundaries. Not enabled for normal/full runs.
    bool mmap_eviction_eval(ggml_tensor * tensor, bool ask);
    bool prepare_mmap_eviction_plan(ggml_cgraph * graph);

    // reserve a graph with a dummy ubatch of the specified size
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr,
        bool encoder = false);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);

    int64_t get_n_fused_decode() const { return n_fused_decode; }

    // chunk-KV sparse recompute: let the next decode fill a position hole (see llama_batch_allocr::allow_pos_holes)
    void set_allow_pos_holes(bool value);

private:
    int32_t ced_n_tokens_after = 0;
    int64_t ced_tail = 0;

    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const;

    llm_graph_cb graph_get_cb() const;

    // ggml_backend_sched copy callback, copies only the experts used by MUL_MAT_ID and updates the MoE cache
    static bool sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data);

    // disable auto fused ops (Flash Attention, Gated Delta Net) whose op lands on a device
    // that differs from the layer it belongs to (usually due to missing backend support)
    void resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    //
    // members
    //

    const llama_model & model;

    llama_cparams cparams;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_loras_ptr loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    llama_memory_ptr memory;
    llama_moe_cache_ptr moe_cache;

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // hidden state required by the nextn layers (2-dimensional array: [n_outputs][n_embd])
    // populated only when cparams.embeddings_nextn is enabled and the model graph
    // sets llm_graph_result::t_h_nextn
    buffer_view<float> embd_nextn = {nullptr, 0};

    // host buffers for output layer input embeddings, per layer
    // populated when cparams.output_layer_inp[il] is true
    std::vector<buffer_view<float>> embd_layer_inp;

    struct sampling_info {
        // !samplers.empty() to check if any samplers are active
        std::map<llama_seq_id, llama_sampler *> samplers;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers
    std::vector<int32_t> output_ids_touched;          // OPT-318: indices written since the last output_reserve
    bool                 output_ids_touched_valid = false;
    // DTREE-A: device argmax per output row (LLAMA_DEVICE_ARGMAX=1); empty / -1 when not computed
    std::vector<int32_t> argmax_out;
    bool                 argmax_valid = false;

    // AK-GAP-1-SAMPLE (LLAMA_DEVICE_ACCEPT=1): when a single-ubatch decode produced device argmax rows, the
    // n_outputs x n_vocab logits download is deferred until something reads the logits. A greedy accept that
    // only reads argmax ids never pays it. Discarded at the next decode, flushed before any other compute.
    ggml_tensor *  logits_lazy_t       = nullptr;
    ggml_backend_t logits_lazy_backend = nullptr;
    int64_t        logits_lazy_n       = 0;
    uint64_t       logits_lazy_copied  = 0; // OPT-195 per-row copied mask
    int64_t        n_logits_lazy_rows  = 0;
    int64_t        n_logits_lazy_skip  = 0;
    int64_t        n_logits_lazy_flush = 0;
    int64_t        n_logits_lazy_discard_rows = 0;
    int64_t        n_logits_borrow     = 0; // OPT-262
    int64_t        n_spec_smpl_device  = 0; // LLAMA_DEVICE_SAMPLED_ACCEPT: verify rounds decided on the device
    int64_t        n_spec_smpl_no_lazy = 0; //   rounds without deferred device logits (host path)
    int64_t        n_spec_smpl_undec   = 0; //   rounds the device could not decide exactly (host path)

    void logits_lazy_flush();
    void logits_lazy_discard(); // OPT-195: drop unread rows when a new decode/encode invalidates them

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    ggml_backend_sched_ptr sched;

    // DF2-DRAFT-SHARED-COMPUTE-BUF-1 links (both null unless LLAMA_SHARE_COMPUTE_BUFFERS=1 and attached)
    llama_context * share_parent = nullptr; // set on the child
    llama_context * share_child  = nullptr; // set on the parent
    int64_t n_share_stale_rebuilds = 0;

    bool sched_need_reserve = true;

    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr> backends;

    // training
    ggml_opt_context_t opt_ctx = nullptr;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    using ggml_backend_set_rowexact_t = void (*)(ggml_backend_t backend, bool enabled);
    ggml_backend_set_rowexact_t set_rowexact_fn = nullptr;
    bool rowexact_enabled = true;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size; // expected buffer sizes

    llm_graph_result_ptr gf_res_prev;
    llm_graph_result_ptr gf_res_reserve;

    // OPT-146: env LLAMA_GRAPH_CACHE_SLOTS (default 1 = only gf_res_prev, no change)
    // when > 1 (max 4), up to (slots - 1) previously built graphs are kept here in LRU order (front = most
    // recent), each together with the ggml_backend_sched that split and allocated it (gf_sched_cache[i]
    // belongs to gf_res_cache[i]); a hit swaps both in as gf_res_prev/sched, skipping build_graph AND
    // sched reset/split/alloc - the graph's tensors still point into its own scheduler's compute buffer
    uint32_t                            graph_cache_slots = 1;
    bool                                dflash_dual_arena = false; // V15-DFLASH2-DUAL-ARENA-REUSE-1
    std::vector<llm_graph_result_ptr>   gf_res_cache;
    std::vector<ggml_backend_sched_ptr> gf_sched_cache;
    size_t                            graph_cache_max_nodes = 0;
    int32_t                           n_graph_cache_hits = 0;
    int32_t                           n_graph_cache_miss = 0;

    // Wave 32K: an MTP draft context alternates two small graphs, the catch-up and the draft step. Each shape keeps its
    // own graph and scheduler, so neither evicts the other and both can be reused (and captured as HIP graphs).
    // Created on first use, swapped with sched/gf_res_prev while a catch-up ubatch is processed.
    // env: LLAMA_MTP_GRAPH_CACHE_W32K (default on, 0 disables)
    static constexpr uint32_t mtp_catchup_max_tokens = 8;

    bool                   mtp_graph_cache = false;
    ggml_backend_sched_ptr sched_catchup;
    llm_graph_result_ptr   gf_res_catchup;

    bool mtp_catchup_begin(const llama_ubatch & ubatch); // true if the catch-up pair is now active
    void mtp_catchup_swap();

    struct bifocal_gpu_context;
    std::unique_ptr<bifocal_gpu_context> bifocal_gpu;
    ggml_context_ptr bifocal_res_dev_ctx;
    ggml_backend_buffer_ptr bifocal_res_dev_buf;
    int32_t bifocal_il = -1;
    uint32_t bifocal_history = 0;
    std::string bifocal_q_name;
    std::vector<std::map<llama_pos, std::vector<float>>> bifocal_q;
    std::vector<float> bifocal_res;
    void capture_bifocal_q(ggml_cgraph * gf, const llama_ubatch & ubatch);

    // drop the cached graphs, so that the next ubatch rebuilds them
    void graph_cache_reset();

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // Q8-SERVED-DEV-INJECT-1 persistent encoder-output buffer (see cparams.dflash_dev_inject)
    ggml_context_ptr        dev_inject_ctx;
    ggml_backend_buffer_ptr dev_inject_buf;

    ggml_context_ptr        mtp_h_ctx;
    ggml_backend_buffer_ptr mtp_h_buf;
    ggml_tensor *          mtp_h = nullptr; // [n_embd_out, n_batch + 1], final row is carryover
    int64_t                mtp_h_rows = 0;

    // DF2-SINGLE-SYNC-RING-1 persistent device f_rnn ring for Inkling-2 DSpark (see cparams.ink2_dev_ring)
    ggml_context_ptr        ink2_ring_ctx;
    ggml_backend_buffer_ptr ink2_ring_buf;

    // keep copies of the per-sequence memory on the device
    std::map<llama_seq_id, llama_memory_buffers> mem_storage;

    bool has_evaluated_once = false;

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool hadamard_verified = false;
    bool graph_reuse_disable = false;

    // state of sched_copy_experts, reset before each graph compute
    struct copy_experts_info {
        const ggml_tensor *  ids = nullptr;
        std::vector<int32_t> ids_data;
        std::vector<bool>    used;

        void reset() {
            ids = nullptr;
            ids_data.clear();
            used.clear();
        }
    };

    copy_experts_info copy_experts;

    bool mmap_eviction_enabled = false;
    bool mmap_eviction_failed = false;
    std::unique_ptr<llama_mmap_evict::plan> mmap_eviction_plan;
    std::unordered_map<const ggml_tensor *, size_t> mmap_eviction_nodes;

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    std::unique_ptr<llama_dflash_arena_stats> dflash_stats;
    mutable int32_t n_reused = 0; // number of times the previous graph was reused
    mutable int64_t n_fused_decode = 0; // number of ubatches served by model.fused_decode (no graph)

    // P6 (DF2-SINGLE-SYNC-RING-1): dirty-bit tracker eliminating redundant backend synchronizations
    mutable llama_sync_tracker sync_tracker;

    // HSF-5.P host KV mirror: null unless llama_kv_mirror_enable() was called. Declared last so it is destroyed
    // first, while the memory and backends it observes still exist.
    std::unique_ptr<llama_kv_mirror> kv_mirror;

    // KVQ-KMEAN-DUMP-HOOK-1: null unless LLAMA_DUMP_POST_ROPE_KQ_DIR is set and non-empty.
    std::unique_ptr<llama_kvq_dump> kvq_dump;
    // KVC-GATESIGHT-FUSED-EXTRACT-1: null unless LLAMA_GATESIGHT_MODEL is set (zero overhead otherwise).
    std::unique_ptr<llama_gatesight_capture> gatesight;
    std::unique_ptr<llama_moer_extract> moer_extract;

    // V15-STOPHARM-IN-SERVER-PROBE-HOOK-1: -1 = off (no graph mutation, no copy)
    std::vector<float>   stopharm_tap;        // [n_outputs * stopharm_tap_dim()], row order == logits rows
    std::vector<uint8_t> stopharm_tap_ok;     // [n_outputs] row was captured in the last decode
    void stopharm_tap_extract(ggml_cgraph * gf, const llama_ubatch & ubatch, int64_t n_outputs_prev, int64_t n_outputs_ub);
};

// LLAMA_DEVICE_SAMPLED_ACCEPT, called by common/sampling.cpp (which declares it itself: this is not public API)
LLAMA_API bool llama_spec_sample_accept(llama_context * ctx, const int32_t * idxs, ssa_request * rq, ssa_result * res);
