#pragma once
// Native GateSight GDN-feature scorer (KVC-GATESIGHT-FUSED-EXTRACT-1 wave 1).
#include <cstdint>
#include <map>
#include <memory>
#include <vector>

struct ggml_tensor;
struct llama_ubatch;

struct llama_gatesight_model {
    int n_full = 0, n_kv = 0, n_gdn = 0, n_heads = 0, window = 0, hidden = 0;
    std::vector<int32_t> linear_layers, full_layers;
    std::vector<float>   gate_weights;     // [n_full*n_kv], normalized
    // per full layer fi: prev = linear indices used; W1s [n_kv*hidden][d_in] (pre-scaled by 1/sd),
    // b1f [n_kv*hidden] (b1 - W1s@mu), W2 [n_kv*hidden], b2 [n_kv]
    std::vector<std::vector<int>>   prev;
    std::vector<std::vector<float>> W1s, b1f, W2, b2;
};

bool llama_gatesight_load(const char * path, llama_gatesight_model & out);

// gdn_feats_f16: [n_gdn, tok_stride(>=n_tok; 0 = n_tok), n_heads, 3] fp16. Returns gate-pooled global scores [n_tok].
std::vector<float> llama_gatesight_score_global(const llama_gatesight_model & m, const uint16_t * gdn_feats_f16,
                                                int n_tok, bool gguf_head_order, int n_threads, int tok_stride = 0);

// Opt-in in-context capture (LLAMA_GATESIGHT_MODEL set at llama_context creation). Never constructed otherwise.
// Buffer per seq: fp16 [n_gdn, cap_tok, n_heads, 3] indexed by token position. Stale entries (after seq_rm/clear)
// are simply overwritten when the position is re-decoded; `valid` tracks which positions were captured.
struct llama_gatesight_capture {
    llama_gatesight_model model;
    int cap_tok = 0;
    struct seq_buf { std::vector<uint16_t> data; std::vector<uint8_t> valid; std::vector<uint8_t> nseen; };
    std::map<int, seq_buf> bufs;
    // current ubatch (set before graph compute)
    std::vector<int32_t> cur_pos, cur_seq;
    // wrapped caller callback
    bool (*prev_cb)(struct ggml_tensor *, bool, void *) = nullptr;
    void * prev_ud = nullptr;
    std::vector<float> scratch;
    // HIP-graph-safe per-ubatch gating: capture only ubatches with > min_capture_tokens tokens per seq
    int  min_capture_tokens = 16;
    bool active_ubatch = false;
    const ggml_tensor * last_asked = nullptr;
    bool last_prev_wants = false;
    bool is_ubatch_active() const { return active_ubatch; }
    static int parse_min_capture_tokens(const char * env_val);

    static std::unique_ptr<llama_gatesight_capture> create_from_env(int n_ctx, uint32_t model_n_layer, uint32_t model_ssm_d_inner,
                                                                    bool (*prev_cb)(struct ggml_tensor *, bool, void *), void * prev_ud);
    static bool eval_callback(struct ggml_tensor * t, bool ask, void * ud);
    void on_ubatch_begin(const llama_ubatch & ub);
    void clear() { bufs.clear(); }
    void clear_seq(int seq) { bufs.erase(seq); }
    // fills `valid` check for positions [0, n_pos); returns pointer or null if any position is missing
    const uint16_t * get(int seq, int n_pos) const;
    // lenient: returns data if seq exists and n_pos <= cap_tok; captured_out[p]=1 where all 3 features were seen
    const uint16_t * get_partial(int seq, int n_pos, std::vector<uint8_t> & captured_out, int & n_captured_out) const;
};

// Score n_pos positions of `seq` from the capture; empty on failure. score_ms (optional) = wall time.
std::vector<float> llama_gatesight_capture_score(const llama_gatesight_capture & c, int seq, int n_pos, int n_threads, double * score_ms,
                                              std::vector<uint8_t> * captured_out = nullptr);
