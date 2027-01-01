#pragma once

#include <functional>
#include <string>
#include "common.h"
#include "llama.h"

#include <memory>
#include <atomic>
#include <string>
#include <unordered_set>
#include <list>
#include <map>
#include <vector>

// TODO: prevent including the whole server-common.h as we only use server_tokens
#include "server-common.h"
#include "server-reorder.h"
#include "server-chunk-recompute.h"

// llama_kv_photon_params
#include "../../src/llama-kv-compress.h"

using json = nlohmann::ordered_json;

enum server_task_type {
    SERVER_TASK_TYPE_COMPLETION,
    SERVER_TASK_TYPE_EMBEDDING,
    SERVER_TASK_TYPE_RERANK,
    SERVER_TASK_TYPE_INFILL,
    SERVER_TASK_TYPE_CANCEL,
    SERVER_TASK_TYPE_CONTROL,
    SERVER_TASK_TYPE_NEXT_RESPONSE,
    SERVER_TASK_TYPE_METRICS,
    SERVER_TASK_TYPE_SLOT_SAVE,
    SERVER_TASK_TYPE_SLOT_RESTORE,
    SERVER_TASK_TYPE_SLOT_ERASE,
    SERVER_TASK_TYPE_SLOT_COMPACT,
    SERVER_TASK_TYPE_MOBIUS_DECIDE,
    SERVER_TASK_TYPE_GET_LORA,
    SERVER_TASK_TYPE_SET_LORA,
};

// TODO: change this to more generic "response_format" to replace the "format_response_*" in server-common
enum task_response_type {
    TASK_RESPONSE_TYPE_NONE, // llama.cpp native format
    TASK_RESPONSE_TYPE_OAI_CHAT,
    TASK_RESPONSE_TYPE_OAI_CMPL,
    TASK_RESPONSE_TYPE_OAI_RESP,
    TASK_RESPONSE_TYPE_OAI_ASR, // transcriptions API
    TASK_RESPONSE_TYPE_OAI_EMBD,
    TASK_RESPONSE_TYPE_ANTHROPIC,
};

enum stop_type {
    STOP_TYPE_NONE,
    STOP_TYPE_EOS,
    STOP_TYPE_WORD,
    STOP_TYPE_LIMIT,
};

struct task_params {
    std::string stopharm_mode;
    std::string stopharm_alpha;
    float stopharm_tau = -1.0f;

    void parse_stopharm(const json & data);

    bool stream          = false;
    bool include_usage   = false;
    bool cache_prompt    = true; // remember the prompt to avoid reprocessing all prompt
    bool return_tokens   = false;
    bool return_progress = false;

    int32_t sse_ping_interval = 30; // seconds between SSE comment pings while the stream stays silent, -1 disables

    int32_t n_keep    =  0; // number of tokens to keep from initial prompt
    int32_t n_discard =  0; // number of tokens after n_keep that may be discarded when shifting context, 0 defaults to half
    int32_t kv_streaming_sink   = 0; // min initial tokens to keep during context shift, 0 = disabled
    int32_t kv_streaming_window = 0; // recent tokens to keep during context shift, 0 = disabled
    int32_t n_predict = -1; // new tokens to predict
    int32_t n_indent  =  0; // minimum line indentation for the generated text in number of whitespace characters
    int32_t n_cmpl    =  1; // number of completions to generate from this prompt

    int32_t n_cache_reuse = 0; // min chunk size to attempt reusing from the cache via KV shifting (0 = disabled)

    bool slot_fork = true; // [KPF-11] allow a cross-slot prefix fork for this request (needs --slot-fork-min-tokens > 0)
    std::vector<int32_t> checkpoint_at; // [KPF-15] pinned checkpoint positions (token counts, sorted, -1 = end of prompt)
    std::vector<std::pair<int32_t, bool>> checkpoint_at_msg; // [P2] (message index, at_end) - resolved to token
                                                             // positions against message_spans when the task is built

    int64_t t_max_prompt_ms  = -1; // TODO: implement
    int64_t t_max_predict_ms = -1; // if positive, limit the generation phase to this time limit

    std::map<int, float> lora; // mapping adapter ID -> scale

    std::vector<std::string> antiprompt;
    std::vector<std::string> response_fields;

    bool timings_per_token   = false;
    bool post_sampling_probs = false;
    bool pit_probs           = false; // SPEC-PIT.1: emit float64 pit_less/pit_tie per token (needs n_probs>0, post_sampling_probs)

    struct common_params_sampling sampling;
    struct common_params_speculative speculative;

    // response formatting
    bool               verbose  = false;
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;
    std::string        oaicompat_model;
    std::string        oaicompat_cmpl_id;

    // realtime control (SERVER_TASK_TYPE_CONTROL)
    std::string        control_action;
    std::string        control_cmpl_id;

    // per-request parameters for chat parsing
    common_chat_parser_params chat_parser_params;

    // message spans for checkpointing
    common_chat_msg_spans message_spans;

    // opt-in reorder planner (chunk-KV reuse P1a): order-insensitive segments of the prompt, in token positions.
    // empty = feature off for this request (default; the request is then handled exactly as before).
    std::vector<server_reorder::segment> kv_reorder_segments;
    int32_t kv_reorder_min_gain = 0;      // 0 = planner default
    int32_t kv_reorder_budget_ms = 0;     // 0 = planner default
    // planner outcome, filled in by the server when kv_reorder_segments is non-empty (null = not requested)
    json    kv_reorder_report = nullptr;
    // positions in the (possibly reordered) prompt where a copied piece starts: the prompt loop breaks there and
    // creates a context checkpoint, so that a later reordered request can resume a hybrid prefix at a junction
    std::vector<int32_t> kv_reorder_junctions;

    // chunk-KV reuse (P1, KPF-62.5): declared chunks of the prompt, in token positions. Empty = feature off for this
    // request (default; the request is then handled exactly as before). Served only when the server runs with
    // --chunk-store-mib > 0 on attention-only memory; otherwise the field is reported as not applied and ignored.
    std::vector<server_chunk::span> kv_chunks;
    std::vector<bool>               kv_chunks_pin;            // per chunk: never evict from the store
    server_chunk::select_mode       kv_chunks_mode   = server_chunk::SELECT_HEAD; // recompute selection (none|head|all|all-inject)
    int32_t                         kv_chunks_window = 64;    // head window W (P0 default)
    // (the outcome is reported per slot under timings.kv_chunks)

    // Embeddings
    int32_t embd_normalize = 2; // (-1=none, 0=max absolute int16, 1=taxicab, 2=Euclidean/L2, >2=p-norm)

    json format_logit_bias(const std::vector<llama_logit_bias> & logit_bias) const;
    json to_json(bool only_metrics = false) const;

private:
    void add_phase_sampling(json & data) const; // HARNESS-PHASE-SAMPLER-SEAM-1: no-op unless enabled
};

// struct for tracking the state of a task (e.g., for streaming)
struct task_result_state {
    // tracking diffs for partial tool calls
    std::vector<common_chat_msg_diff> diffs;
    common_chat_parser_params chat_parser_params;
    common_chat_msg chat_msg;
    std::string generated_text; // append new chunks of generated text here
    std::vector<std::string> generated_tool_call_ids;
    std::unordered_set<size_t> sent_tool_call_names;

    // for OpenAI Responses and Anthropic streaming API:
    // track output item / content block state across chunks
    bool thinking_block_started = false;
    bool text_block_started = false;

    // for OpenAI Responses streaming API
    bool oai_resp_created = false;
    const std::string oai_resp_id;
    const std::string oai_resp_reasoning_id;
    const std::string oai_resp_message_id;
    std::string oai_resp_fc_id; // function call ID for current args delta

    // PFXC-TOOLPARSE: the message as already streamed to the client. Partial parses never expose tool calls (each call is
    // buffered until the final parse succeeds), so a malformed call never leaks a partial tool_calls delta.
    common_chat_msg chat_msg_visible;

    task_result_state(const common_chat_parser_params & chat_parser_params);

    // parse partial tool calls and update the internal state
    common_chat_msg update_chat_msg(
        const std::string & text_added,
        bool is_partial,
        std::vector<common_chat_msg_diff> & diffs,
        bool filter_tool_calls = false);
};

struct server_task {
    int id = -1; // to be filled by server_queue

    // TODO @ngxson : remove this field and implement a mapping task_id -> idx in the response_reader
    size_t index = 0; // used when there are multiple prompts (batch request)

    // used by SERVER_TASK_TYPE_CANCEL
    int id_target = -1;
    int id_slot   = -1;

    // used by parallel sampling (multiple completions from same prompt)
    int id_parent  = -1;
    // temporary store of child tasks for scheduling
    // note: accessing to elements is invalid after the task is moved to server_slot
    std::vector<server_task> child_tasks;

    // used by SERVER_TASK_TYPE_INFERENCE
    task_params   params;
    server_tokens tokens;

    // only used by CLI, this allow tokenizing CLI inputs on server side
    // we need this because mtmd_context and vocab are not accessible outside of server_context
    bool                    cli = false;
    std::string             cli_prompt;
    std::vector<raw_buffer> cli_files;

    json mobius_request;
    server_task_type type;

    // used by SERVER_TASK_TYPE_SLOT_SAVE, SERVER_TASK_TYPE_SLOT_RESTORE, SERVER_TASK_TYPE_SLOT_ERASE,
    // SERVER_TASK_TYPE_SLOT_COMPACT
    struct slot_action {
        int id_slot;
        std::string filename;
        std::string filepath;

        // used by SERVER_TASK_TYPE_SLOT_SAVE / RESTORE: opt-in staged disk persistence (server-staged-disk.hpp)
        bool staged = false;
        std::shared_ptr<std::atomic<bool>> cancel; // set when the client disconnects

        // used by SERVER_TASK_TYPE_SLOT_COMPACT (Expected Attention KV compaction)
        float keep_ratio       = 0.5f;  // fraction of KV entries to KEEP
        int   keep_first       = 8;     // sink tokens protected from eviction
        int   n_future         = 128;   // RoPE averaging window
        bool  use_covariance   = true;  // include covariance term (more accurate)
        std::vector<float> layer_weights; // per-attention-layer scoring weights (empty = uniform)
        std::vector<float>   external_scores; // KVC-GDN-SCORER-REPLAY-1: per-position scores (empty = stock EA)
        std::vector<int32_t> keep_positions;  // explicit positions to retain (empty = score-based)
        bool  compact_positions = false;  // renumber surviving positions and rewrite the slot prompt
        int   keep_recent       = 1;      // tail tokens protected when compact_positions (min 1)

        // Attention Matching L4 lower bound (selector "uniform_l4"): uniform subsample + constant beta, no refit
        std::string selector   = "expected_attention";
        float beta             = 0.1f;  // constant beta set on every kept cell (needs LLAMA_KV_AM_BETA=1 to act)
        int   keep_last        = 15;    // trailing positions always kept

        // PHOTON/Lux chunk pooling (selector "photon_pool")
        llama_kv_photon_params photon;
    };
    slot_action slot_action;

    // used by SERVER_TASK_TYPE_METRICS
    bool metrics_reset_bucket = false;

    // used by SERVER_TASK_TYPE_SET_LORA
    std::map<int, float> set_lora; // mapping adapter ID -> scale

    server_task() = default;

    server_task(server_task_type type) : type(type) {}

    int32_t n_tokens() const {
        return tokens.size();
    }

    bool need_embd() const {
        switch (type) {
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
                return true;
            default:
                return false;
        }
    }

    bool need_logits() const {
        switch (type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
                return true;
            default:
                return false;
        }
    }

    bool need_sampling() const {
        switch (type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
                return true;
            default:
                return false;
        }
    }

    // utility function
    static std::unordered_set<int> get_list_id(const std::vector<server_task> & tasks) {
        std::unordered_set<int> ids(tasks.size());
        for (size_t i = 0; i < tasks.size(); i++) {
            ids.insert(tasks[i].id);
            for (auto & child : tasks[i].child_tasks) {
                ids.insert(child.id);
            }
        }
        return ids;
    }

    void add_child(int id_parent, int id_child) {
        server_task copy;

        copy.id        = id_child;
        copy.id_parent = id_parent;
        copy.params    = params;
        copy.type      = type;
        copy.tokens    = tokens.clone();
        copy.id_slot   = -1; // child tasks cannot specify slot

        // use different sampling seed for each child
        // note: https://github.com/ggml-org/llama.cpp/pull/18700#discussion_r2675115723
        if (copy.params.sampling.seed != LLAMA_DEFAULT_SEED) {
            copy.params.sampling.seed += (uint32_t)child_tasks.size() + 1;
        }

        child_tasks.push_back(std::move(copy));
    }

    // the task will be moved into queue, then onto slots
    // however, the state must be kept by caller (e.g., HTTP thread)
    task_result_state create_state() const {
        return task_result_state(params.chat_parser_params);
    }

    bool is_parent() const {
        return child_tasks.size() > 0;
    }

    bool is_child() const {
        return id_parent != -1;
    }
};

struct result_timings {
    int32_t cache_n = -1;

    int32_t prompt_n = -1;
    double prompt_ms = 0.0;
    double prompt_per_token_ms = 0.0;
    double prompt_per_second = 0.0;

    int32_t predicted_n = -1;
    double predicted_ms = 0.0;
    double predicted_per_token_ms = 0.0;
    double predicted_per_second = 0.0;

    // Optional speculative metrics - only included when > 0
    int32_t draft_n = 0;
    int32_t draft_n_accepted = 0;
    // SPEC-DTREE-SAMPLED-V2 per-request round counters (only with draft_n > 0)
    int32_t draft_rounds    = 0; // verify rounds
    int64_t draft_nodes     = 0; // drafted verify columns incl. siblings past the shared prefix
    int64_t tree_rrs_rounds = 0; // rounds decided by the RRS tree accept
    int64_t tree_rrs_noq    = 0; // ... run without draft dists (sample-and-compare downgrade; must be 0)
    int64_t tree_rrs_alt    = 0; // rounds that left the main chain through a sibling

    // Optional reorder-planner outcome - only included when the request asked for it (null otherwise)
    json kv_reorder = nullptr;

    // Optional chunk-KV outcome - only included when the request sent kv_chunks (null otherwise)
    json kv_chunks = nullptr;

    // HARNESS-PHASE-SAMPLER-SEAM-1 outcome - only included when the request set a phase temperature
    bool    phase_enabled     = false;
    bool    phase_in_think    = false; // phase after the last token
    int32_t phase_transitions = 0;
    float   phase_temperature = 0.0f;  // live temperature after the last token

    // [KPF-16] cross-slot prefix fork - only included when the fork feature is enabled (fork_enabled)
    bool        fork_enabled  = false;
    int32_t     n_fork_tokens = 0;      // prompt tokens taken from the fork (0 = no fork); part of cache_n
    int32_t     fork_src_slot = -1;
    std::string fork_src_kind = "none"; // none | checkpoint | end | kv
    int32_t     id_slot       = -1;     // [P2] the slot that served the request
    int32_t     id_task       = -1;     // [P2] the task id /slots shows as id_task for that slot

    json to_json() const;
};

struct result_prompt_progress {
    int32_t total = 0;
    int32_t cache = 0;
    int32_t processed = 0;
    int64_t time_ms = 0;

    json to_json() const;
};

struct server_task_result {
    int id           = -1;
    int id_slot      = -1;

    // TODO @ngxson : remove this field and implement a mapping task_id -> idx in the response_reader
    size_t index = 0; // to be used for batched tasks

    virtual bool is_error() {
        // only used by server_task_result_error
        return false;
    }
    virtual bool is_stop() {
        // only used by server_task_result_cmpl_*
        return true;
    }
    virtual void update(task_result_state &) {
        // only used by server_task_result_cmpl_*
    }
    virtual json to_json() = 0;
    // OPT-307: optionally write the complete SSE payload directly (byte-identical to format_oai_sse(to_json())).
    // returns false when the result is not eligible; the caller then uses the json path.
    virtual bool to_sse_direct(std::string & /*out*/) {
        return false;
    }
    virtual ~server_task_result() = default;
    virtual server_task_result * clone() const {
        GGML_ABORT("not implemented for this task type");
    }
};

// using shared_ptr for polymorphism of server_task_result
using server_task_result_ptr = std::unique_ptr<server_task_result>;

struct completion_token_output {
    llama_token tok;
    float prob;
    std::string text_to_send;
    // SPEC-PIT.1 (pit_probs): full-precision float64 post-chain mass strictly below / tied with
    // the sampled token over the full candidate set; -1.0 = not set (default off / zero overhead).
    double pit_less = -1.0;
    double pit_tie  = -1.0;
    // SPEC-PIT.1 diag (LLAMA_SPEC_PIT_DIAG=1, default off): p(tok) and the mass ranked below tok
    // (ties broken by token id); serialized only when has_pit.
    bool  has_pit           = false;
    float pit_prob          = 0.0f;
    float sum_smaller_probs = 0.0f;
    struct prob_info {
        llama_token tok;
        std::string txt;
        float prob;
    };
    std::vector<prob_info> probs;

    json to_json(bool post_sampling_probs) const;

    static json probs_vector_to_json(const std::vector<completion_token_output> & probs, bool post_sampling_probs);

    static float logarithm(float x);

    static std::vector<unsigned char> str_to_bytes(const std::string & str);

};

struct server_task_result_cmpl_final : server_task_result {
    std::string content;
    llama_tokens tokens;

    bool stream;
    bool include_usage;
    result_timings timings;
    std::string prompt;

    bool truncated;
    int32_t n_decoded;
    int32_t n_prompt_tokens;
    int32_t n_prompt_tokens_cache;
    int32_t n_tokens_cached;
    bool has_new_line;
    std::string stopping_word;
    stop_type stop = STOP_TYPE_NONE;

    bool post_sampling_probs;
    std::vector<completion_token_output> probs_output;
    std::vector<std::string>  response_fields;

    task_params generation_params;

    // response formatting
    bool               verbose  = false;
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;
    std::string        oaicompat_model;
    std::string        oaicompat_cmpl_id;
    common_chat_msg    oaicompat_msg; // to be populated by update()

    std::vector<common_chat_msg_diff> oaicompat_msg_diffs; // to be populated by update()
    bool is_updated = false;

    // for OpenAI Responses API
    std::string oai_resp_id;
    std::string oai_resp_reasoning_id;
    std::string oai_resp_message_id;

    virtual bool is_stop() override {
        return true; // in stream mode, final responses are considered stop
    }

    virtual json to_json() override;

    virtual void update(task_result_state & state) override {
        is_updated = true;
        // raw native /completion does not use oaicompat_msg; skip chat parsing so unparseable
        // output (e.g. high-T gibberish) cannot throw an HTTP 500
        if (res_type != TASK_RESPONSE_TYPE_NONE) {
            oaicompat_msg = state.update_chat_msg(content, false, oaicompat_msg_diffs);
        }

        oai_resp_id = state.oai_resp_id;
        oai_resp_reasoning_id = state.oai_resp_reasoning_id;
        oai_resp_message_id = state.oai_resp_message_id;
    }

    json to_json_non_oaicompat();

    json usage_json_oaicompat();

    json to_json_oaicompat();

    json to_json_oaicompat_chat();

    json to_json_oaicompat_chat_stream();

    json to_json_oaicompat_resp();

    json to_json_oaicompat_resp_stream();

    json to_json_oaicompat_asr();

    json to_json_anthropic();

    json to_json_anthropic_stream();
};

struct server_task_result_cmpl_partial : server_task_result {
    std::string  content;
    llama_tokens tokens;

    int32_t n_decoded;
    int32_t n_prompt_tokens;
    int32_t n_prompt_tokens_cache;

    bool post_sampling_probs;
    bool is_progress = false;
    bool is_begin = false; // whether to send 200 status to HTTP client (begin of SSE stream)
                           // ref: https://github.com/ggml-org/llama.cpp/pull/23884
    completion_token_output prob_output;
    result_timings timings;
    result_prompt_progress progress;

    // V15-STOPHARM: serialized as stop_harm_prob / stop_harm_triggered only when has_stop_harm
    bool  has_stop_harm       = false;
    bool  stop_harm_triggered = false;
    float stop_harm_prob      = -1.0f;

    // response formatting
    bool               verbose  = false;
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;
    std::string        oaicompat_model;
    std::string        oaicompat_cmpl_id;
    std::vector<common_chat_msg_diff> oaicompat_msg_diffs; // to be populated by update()
    bool is_updated = false;

    // Streaming state copied from task_result_state for this chunk
    bool thinking_block_started = false;
    bool text_block_started     = false;

    // for OpenAI Responses API
    bool oai_resp_created = false;
    std::string oai_resp_id;
    std::string oai_resp_reasoning_id;
    std::string oai_resp_message_id;
    std::string oai_resp_fc_id;

    // for Anthropic API: track if any reasoning content has been generated
    bool anthropic_has_reasoning = false;

    virtual bool is_stop() override {
        return false; // in stream mode, partial responses are not considered stop
    }

    virtual void update(task_result_state & state) override;

    virtual json to_json() override;

    json to_json_dispatch();

    json to_json_non_oaicompat();

    json to_json_oaicompat();

    json to_json_oaicompat_chat();

    // OPT-307 (W65-03): LLAMA_SERVER_FAST_SSE_DELTA=1 direct serializer for plain content/reasoning chat deltas
    bool to_sse_oaicompat_chat_direct(std::string & out);

    virtual bool to_sse_direct(std::string & out) override;

    json to_json_oaicompat_resp();

    json to_json_oaicompat_asr();

    json to_json_anthropic();
};

struct server_task_result_embd : server_task_result {
    std::vector<std::vector<float>> embedding;

    int32_t n_tokens;

    // response formatting
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;

    virtual json to_json() override;

    json to_json_non_oaicompat();

    json to_json_oaicompat();
};

struct server_task_result_rerank : server_task_result {
    float score = -1e6;

    int32_t n_tokens;

    virtual json to_json() override;
};

struct server_task_result_error : server_task_result {
    error_type err_type = ERROR_TYPE_SERVER;
    std::string err_msg;

    // for ERROR_TYPE_EXCEED_CONTEXT_SIZE
    int32_t n_prompt_tokens = 0;
    int32_t n_ctx           = 0;

    virtual bool is_error() override {
        return true;
    }

    virtual json to_json() override;
};

struct server_task_result_metrics : server_task_result {
    int n_idle_slots;
    int n_processing_slots;
    int n_tasks_deferred;
    int64_t t_start;

    // TODO: somehow reuse server_metrics in the future, instead of duplicating the fields
    uint64_t n_prompt_tokens_processed_total = 0;
    uint64_t t_prompt_processing_total       = 0;
    uint64_t n_tokens_predicted_total        = 0;
    uint64_t t_tokens_generation_total       = 0;

    uint64_t n_tokens_max = 0;

    uint64_t n_prompt_tokens_processed = 0;
    uint64_t t_prompt_processing       = 0;

    uint64_t n_tokens_predicted  = 0;
    uint64_t t_tokens_generation = 0;

    uint64_t n_decode_total     = 0;
    uint64_t n_busy_slots_total = 0;

    // [KPF-16] only filled when the cross-slot prefix fork is enabled
    bool     kv_stats                 = false;
    int64_t  kv_cells_size            = 0;
    int64_t  kv_cells_used            = 0; // unique cells
    int64_t  kv_cells_shared          = 0;
    int64_t  kv_cells_logical         = 0; // sum over slots of the cells each references
    uint64_t n_slot_forks_total       = 0;
    uint64_t n_slot_fork_tokens_total = 0;

    // while we can also use std::vector<server_slot> this requires copying the slot object which can be quite messy
    // therefore, we use json to temporarily store the slot.to_json() result
    json slots_data = json::array();

    virtual json to_json() override;
};

struct server_task_result_slot_save_load : server_task_result {
    std::string filename;
    bool is_save; // true = save, false = load

    size_t n_tokens;
    size_t n_bytes;
    double t_ms;

    virtual json to_json() override;
};

struct server_task_result_slot_erase : server_task_result {
    size_t n_erased;

    virtual json to_json() override;
};

struct server_task_result_slot_compact : server_task_result {
    int        id_slot       = -1;
    int        n_evicted     = 0;
    float      keep_ratio    = 0.5f;
    llama_pos  pos_max_after = 0;
    bool       compact_positions = false;
    bool       logical_context_reclaimed = false;
    std::vector<llama_pos> kept_positions; // only with compact_positions
    std::string scorer       = "expected_attention";
    float      beta          = 0.0f;
    int        n_beta_set    = 0;
    double     gatesight_score_ms = -1.0;  // >=0 only with selector "gatesight"
    json       photon;                     // only with selector "photon_pool"

    virtual json to_json() override;
};

struct server_task_result_control : server_task_result {
    bool        success = false;
    std::string message; // optional detail when success is false

    virtual json to_json() override {
        json out = json { { "success", success } };
        if (!message.empty()) {
            out["message"] = message;
        }
        return out;
    }
};

struct server_task_result_mobius : server_task_result {
    json data;
    json to_json() override { return std::move(data); }
};

struct server_task_result_get_lora : server_task_result {
    struct lora {
        common_adapter_lora_info info;
        std::string  alora_invocation_string;
        llama_tokens alora_invocation_tokens;
    };
    std::vector<lora> loras;

    virtual json to_json() override;
};

struct server_task_result_apply_lora : server_task_result {
    virtual json to_json() override;
};

struct server_prompt {
    server_tokens tokens;

    std::list<common_prompt_checkpoint> checkpoints;

    // chunk-KV reuse: the memory from position approx_from on was built from reused chunks (an approximation of the
    // full recompute). Such a state never seeds exact-prefix reuse: the next task's common prefix is clamped to
    // approx_from, it is not shifted by --cache-reuse, and it is never saved to the prompt cache.
    bool    approx      = false;
    int32_t approx_from = -1;

    // end of the last user message of the prompt (-1 = unknown); drives the outgoing-slot save (#35898)
    int32_t last_user_end = -1;

    void clear() {
        tokens.clear();
        checkpoints.clear();
        approx        = false;
        approx_from   = -1;
        last_user_end = -1;
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
            approx,
            approx_from,
            last_user_end,
        };
    }
};

struct server_prompt_data {
    common_state_data main;
    common_state_data drft;

    size_t size() const {
        return main.size() + drft.size();
    }
};

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;

    // bytes held by this entry, including the buffers it shares with other entries
    size_t size() const;
};

// KV-PROMPTCACHE-SAVE-AND-KEEP-RESTORE-1: index entry of a state spilled to disk (0 bytes of RAM beyond the tokens).
// File frame (little-endian host layout): "KVPCSPL2" | u64 n_tok | u64 size_tgt | u64 size_dft | u64 size_ckpt |
// u64 n_ckpt | i32 last_user_end | tgt bytes | dft bytes | n_ckpt x { i64 n_tokens | i32 id_task | i32 pos_min |
// i32 pos_max | u8 pinned | u8 snapslot | u64 tgt | u64 dft | u64 spec | tgt | dft | spec } | "KVPCEOF1".
// size_ckpt = total serialized checkpoint bytes (headers + payloads).
struct server_prompt_disk_entry {
    server_tokens tokens;
    int32_t       last_user_end = -1;
    size_t        size_tgt      = 0;
    size_t        size_dft      = 0;
    size_t        size_ckpt     = 0;
    std::string   path;
    int64_t       last_used     = 0;

    size_t file_bytes() const;
};

struct server_prompt_cache {
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens) {
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens = limit_tokens;
    }

    std::list<server_prompt_cache_state> states;

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    // PFXC-A2: copy-load threshold (absolute LCP tokens) for entries rejected by the f_keep >= 0.25 rule, 0 = off
    int32_t copy_min_lcp = 0;

    // bytes held by the cache: a buffer shared by several entries is counted once
    size_t size() const;

    size_t n_tokens() const;

    // #34873: `protect` (the entry selected to restore for the incoming request) is never evicted by alloc()/update().
    // std::list keeps element addresses stable across erase of other entries.
    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size_main, size_t state_size_drft,
                                      const server_prompt_cache_state * protect = nullptr);

    // the entry load() would pick for this slot prompt (nullptr = none); used as the protected restore entry
    const server_prompt_cache_state * find_restore(const server_prompt & prompt, const server_tokens & tokens_new) const;

    // disk-spill directory ("" = spill disabled). Evicted entries and outgoing states that cannot fit next to the
    // protected restore entry are written here (tmp + rename) and indexed in `disk`; they take no RAM budget.
    std::string disk_dir;

    // bytes, 0 = disable spill, SIZE_MAX = unlimited
    size_t limit_disk_size = std::min<uint64_t>(16ULL * 1024 * 1024 * 1024, SIZE_MAX - 1);

    std::list<server_prompt_disk_entry> disk;

    // set by alloc() when it declined only because the protected entry leaves no RAM headroom and spill is enabled:
    // the caller should then hand the outgoing state to spill_state()
    bool spill_requested = false;

    // test seam: when set, load() restores through this instead of llama_state_seq_set_data_ext (returns bytes restored)
    std::function<size_t(bool is_draft, const common_state_data &)> restore_hook;

    size_t disk_size() const;

    static bool cleanup_orphan_spills(const std::string & dir);

    // write a framed spill file atomically and index it; false if disabled, over budget, or on I/O error
    bool spill_state(const server_prompt & prompt, const common_state_data & tgt, const common_state_data & dft);

    // read + validate a spill file into `out` (fail-closed: false on any magic/length/EOF mismatch)
    static bool read_spill(const server_prompt_disk_entry & e, common_state_data & tgt, common_state_data & dft,
                           std::list<common_prompt_checkpoint> * ckpts = nullptr);

    // drop a disk index entry once its file is gone
    bool disk_erase(std::list<server_prompt_disk_entry>::iterator it);

    // #34873 disk-cache persistence hook: called with each victim right before it is erased (spill to disk)
    std::function<void(const server_prompt_cache_state &)> on_evict;

    // erase a victim: persist via on_evict (if set), then remove
    std::list<server_prompt_cache_state>::iterator evict(std::list<server_prompt_cache_state>::iterator it);

    // first entry that is not `protect`, or states.end()
    std::list<server_prompt_cache_state>::iterator oldest_unprotected(const server_prompt_cache_state * protect);

    // drop an entry returned by alloc(), e.g. because its state could not be written completely
    void erase(const server_prompt_cache_state * state);

    // `protect`: a RAM entry that must not be evicted while a disk-indexed best match is reloaded into RAM
    bool load(server_prompt & prompt, const server_tokens & tokens_new, llama_context * ctx_main, llama_context * ctx_drft, int32_t id_slot,
              const server_prompt_cache_state * protect = nullptr);

    // [KPF-11] the LCP of the entry load() would pick for this slot prompt, without loading it (-1 = none)
    int best_lcp(const server_prompt & prompt, const server_tokens & tokens_new) const;

    void update(const server_prompt_cache_state * protect = nullptr);
};

// used exclusively by router mode
struct server_task_result_router : server_task_result {
    json data;
    virtual json to_json() override { return data; }
    virtual server_task_result * clone() const override {
        return new server_task_result_router(*this);
    }
};
