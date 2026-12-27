// Unit test + offline replay driver for KPF-HYBRID-PREFIX-BUNDLE Commit 3:
// UFH14-A7-GENCKPT (intake-2758#record) generation-time periodic, structural-boundary,
// and causal template-stable-end checkpoints on hybrid/recurrent/SWA slots.
//
// Modes:
//   1. Default (no args, run via ctest): runs 5 hermetic CPU unit suites on a synthetic
//      hybrid attention+GDN Qwen3.5 model verifying:
//        - default-off negative control (0 mid-generation checkpoints),
//        - periodic generation checkpoints & mid-output divergence restore with exact-match logits,
//        - structural boundary detection (</think>, <tool_call>, </tool_call>) across split pieces
//          with boundary_min_gap + exact-match restore,
//        - causal template-stable-end rolling promotion (reusing periodic shared_ptr, <= 2 rolling
//          slots during decode, 0 retained after finalize/reset) + tail-divergence exact restore,
//        - capacity cap enforcement preserving PFXC-A2 oldest prefix anchor and sorted n_tokens.
//   2. --replay <ufh14_diverge_41turns.json> [--json-out <out.json>]:
//      Replays all 35 located divergent turns through the exact server_gen_ckpt_state +
//      server_gen_ckpt_insert_sorted C++ policy and verifies >= 80% recovery of the oracle-
//      recoverable wasted prefix tokens (and >= 92,160 tokens saved at N=1024 + 2/2 tail turns).

#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"
#include "llama-arch.h"
#include "llama-model-saver.h"
#include "server-gen-ckpt.h"
#include "server-task.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <list>
#include <memory>
#include <random>
#include <string>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::abort(); \
    } \
} while (0)

using json = nlohmann::ordered_json;

namespace {

static bool silent_progress(float, void *) {
    return true;
}

static void init_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    size_t seed = *(const size_t *) userdata;
    seed ^= std::hash<std::string>{}(tensor->name);
    std::mt19937 gen(seed);

    const bool is_norm = std::strstr(tensor->name, "norm") != nullptr;
    std::normal_distribution<float> dis(is_norm ? 1.0f : 0.0f, is_norm ? 0.02f : 0.20f);

    const int64_t ne = ggml_nelements(tensor);
    if (tensor->type == GGML_TYPE_F32) {
        std::vector<float> tmp((size_t) ne);
        for (int64_t i = 0; i < ne; ++i) {
            tmp[(size_t) i] = dis(gen);
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp((size_t) ne);
        for (int64_t i = 0; i < ne; ++i) {
            tmp[(size_t) i] = ggml_fp32_to_fp16(dis(gen));
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("unexpected synthetic tensor type %d", (int) tensor->type);
    }
}

static llama_model_ptr make_synthetic_qwen35_model(size_t seed) {
    gguf_context_ptr gctx(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_QWEN35, gctx.get());

    const uint32_t n_vocab = 64;
    const uint32_t n_ctx   = 512;
    const uint32_t n_embd  = 64;
    const uint32_t n_head  = 2;
    const uint32_t n_ff    = 128;
    const uint32_t n_layer = 4; // il=0 GDN, il=1 FA, il=2 GDN, il=3 FA
    const uint32_t hd      = n_embd / n_head;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_QWEN35));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                  n_vocab);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         n_ff);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     n_head);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,     uint32_t(2));
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,     std::vector<uint32_t>({ hd / 4, hd / 4, hd / 4, hd / 4 }));
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,             uint32_t(4));
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,              n_embd);
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,              hd);
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,          n_head);
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,             uint32_t(2));

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t devs[] = { cpu_dev, nullptr };

    llama_model_params mparams = llama_model_default_params();
    mparams.progress_callback = silent_progress;
    mparams.devices           = devs;

    size_t s = seed;
    return llama_model_ptr(llama_model_init_from_user(gctx.get(), init_tensor_data, &s, mparams));
}

static llama_context_ptr make_ctx(llama_model * model, uint32_t n_ctx) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = n_ctx;
    cp.n_batch         = n_ctx;
    cp.n_ubatch        = n_ctx;
    cp.n_seq_max       = 2;
    cp.kv_unified      = true;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    return llama_context_ptr(llama_init_from_model(model, cp));
}

static void decode_tokens(llama_context * ctx, llama_seq_id seq_id, const std::vector<llama_token> & toks, int32_t pos0) {
    if (toks.empty()) {
        return;
    }
    llama_batch batch = llama_batch_init((int32_t) toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        common_batch_add(batch, toks[i], pos0 + (llama_pos) i, { seq_id }, i + 1 == toks.size());
    }
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    CHECK(rc == 0);
}

static std::vector<float> get_logits_vec(llama_context * ctx) {
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    const float * logits = llama_get_logits_ith(ctx, -1);
    CHECK(logits != nullptr);
    return std::vector<float>(logits, logits + n_vocab);
}

static void check_logits_close(const std::vector<float> & a, const std::vector<float> & b, float tol = 1e-4f) {
    CHECK(a.size() == b.size());
    float max_diff = 0.0f;
    int argmax_a = 0, argmax_b = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
        if (a[i] > a[argmax_a]) argmax_a = (int) i;
        if (b[i] > b[argmax_b]) argmax_b = (int) i;
        max_diff = std::max(max_diff, std::fabs(a[i] - b[i]));
    }
    if (max_diff > tol || argmax_a != argmax_b) {
        std::fprintf(stderr, "logits mismatch: max_diff=%.8g (tol=%.8g), argmax %d vs %d\n",
                max_diff, tol, argmax_a, argmax_b);
        std::abort();
    }
}

static std::shared_ptr<const common_prompt_checkpoint> capture_partial_ckpt(
        llama_context * ctx,
        llama_seq_id    seq_id,
        int64_t         n_tokens) {
    const llama_pos pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx), seq_id);
    const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx), seq_id);
    CHECK(pos_min >= 0 && pos_min <= pos_max);
    CHECK(pos_max + 1 == n_tokens);
    auto ckpt = std::make_shared<common_prompt_checkpoint>();
    ckpt->id_task = 1;
    ckpt->update_pos(n_tokens, pos_min, pos_max);
    ckpt->update_tgt(ctx, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    return ckpt;
}

static std::shared_ptr<const common_prompt_checkpoint> select_best_ckpt(
        const std::list<std::shared_ptr<const common_prompt_checkpoint>> & ckpts,
        int64_t lcp,
        int64_t new_prompt_len) {
    // Must satisfy cur.pos_max <= pos_next (= lcp) and cur.n_tokens <= lcp and leave >= 1 token to evaluate
    std::shared_ptr<const common_prompt_checkpoint> best;
    for (auto it = ckpts.rbegin(); it != ckpts.rend(); ++it) {
        const auto & cur = **it;
        if (cur.n_tokens <= lcp && cur.n_tokens < new_prompt_len && cur.pos_max <= (llama_pos) lcp) {
            best = *it;
            break;
        }
    }
    return best;
}

static std::vector<llama_token> make_seq(llama_token base, size_t n) {
    std::vector<llama_token> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = (llama_token) ((base + (llama_token) (i * 7 + 3)) % 60 + 1);
    }
    return out;
}

// -----------------------------------------------------------------------------
// Suite 1: Default-off negative control
// -----------------------------------------------------------------------------

static void test_default_off() {
    server_gen_ckpt_config cfg;
    CHECK(!cfg.enabled());
    CHECK(cfg.interval == 0);
    CHECK(cfg.tail_margin == 0);
    CHECK(!cfg.boundaries);

    server_gen_ckpt_state st;
    st.begin_generation(100, cfg);
    for (int i = 1; i <= 50; ++i) {
        const auto act = st.on_tokens(100 + i, "<tool_call>", cfg);
        CHECK(!act.save_permanent);
        CHECK(!act.save_tail_roll);
    }
    CHECK(st.finalize_template_stable_end(150, cfg.tail_margin) == nullptr);
}

// -----------------------------------------------------------------------------
// Suite 2: Periodic generation checkpoints + mid-output divergence restore (real hybrid model)
// -----------------------------------------------------------------------------

static void test_periodic_gen_ckpt_hybrid_restore(llama_model * model) {
    auto ctx = make_ctx(model, 256);
    CHECK(ctx != nullptr);

    const auto prompt_toks = make_seq(1, 20);
    const auto gen_toks    = make_seq(11, 50); // total end = 70
    const auto suffix_toks = make_seq(41, 10);

    // Prefill prompt + baseline prompt-end - 4 checkpoint (at 16)
    decode_tokens(ctx.get(), 0, std::vector<llama_token>(prompt_toks.begin(), prompt_toks.begin() + 16), 0);
    std::list<std::shared_ptr<const common_prompt_checkpoint>> ckpts;
    server_gen_ckpt_insert_sorted(ckpts, capture_partial_ckpt(ctx.get(), 0, 16), 32);
    decode_tokens(ctx.get(), 0, std::vector<llama_token>(prompt_toks.begin() + 16, prompt_toks.end()), 16);

    // Run generation with periodic interval = 16
    server_gen_ckpt_config cfg;
    cfg.interval = 16;
    server_gen_ckpt_state st;
    st.begin_generation(20, cfg);

    for (size_t i = 0; i < gen_toks.size(); ++i) {
        const int64_t cur_n = 20 + (int64_t) i + 1;
        decode_tokens(ctx.get(), 0, { gen_toks[i] }, (int32_t) (cur_n - 1));
        const auto act = st.on_tokens(cur_n, "", cfg);
        if (act.save_permanent) {
            CHECK(act.is_periodic);
            server_gen_ckpt_insert_sorted(ckpts, capture_partial_ckpt(ctx.get(), 0, cur_n), 32);
        }
    }
    // End-of-generation checkpoint at 70 (PFXC-A1)
    server_gen_ckpt_insert_sorted(ckpts, capture_partial_ckpt(ctx.get(), 0, 70), 32);

    // Expect checkpoints at: 16, 36, 52, 68, 70
    std::vector<int64_t> positions;
    for (const auto & c : ckpts) {
        positions.push_back(c->n_tokens);
    }
    CHECK((positions == std::vector<int64_t>{ 16, 36, 52, 68, 70 }));

    // Next turn diverges at lcp = 58 (inside previous output: 20 + 38)!
    // Without UFH14-A7-GENCKPT it would fall back to 16 (wasting 38 tokens);
    // With UFH14-A7-GENCKPT it restores checkpoint at 52 (saving 36 tokens)!
    std::vector<llama_token> next_turn;
    next_turn.insert(next_turn.end(), prompt_toks.begin(), prompt_toks.end());
    next_turn.insert(next_turn.end(), gen_toks.begin(), gen_toks.begin() + 38);
    next_turn.insert(next_turn.end(), suffix_toks.begin(), suffix_toks.end());

    const auto best = select_best_ckpt(ckpts, 58, (int64_t) next_turn.size());
    CHECK(best != nullptr);
    CHECK(best->n_tokens == 52);

    // Restore partial recurrent state from checkpoint 52 and trim attention KV past 52
    CHECK(best->load_tgt(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
    CHECK(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, 52, -1));
    decode_tokens(ctx.get(), 0, std::vector<llama_token>(next_turn.begin() + 52, next_turn.end()), 52);
    const auto restored_logits = get_logits_vec(ctx.get());

    // Reference: uninterrupted fresh prefill of next_turn on seq 1
    decode_tokens(ctx.get(), 1, next_turn, 0);
    const auto fresh_logits = get_logits_vec(ctx.get());

    check_logits_close(restored_logits, fresh_logits);
}

// -----------------------------------------------------------------------------
// Suite 3: Structural boundary markers across split token pieces + restore
// -----------------------------------------------------------------------------

static void test_structural_boundaries_and_restore(llama_model * model) {
    auto ctx = make_ctx(model, 256);
    CHECK(ctx != nullptr);

    const auto prompt_toks = make_seq(2, 16);
    decode_tokens(ctx.get(), 0, prompt_toks, 0);

    server_gen_ckpt_config cfg;
    cfg.boundaries       = true;
    cfg.boundary_min_gap = 8;

    server_gen_ckpt_state st;
    st.begin_generation(16, cfg);

    // Token pieces simulate split tags: "</" + "think" + ">" at dec=4, then prose, then "<" + "tool_" + "call>" at dec=15,
    // then near-adjacent "</tool_call>" at dec=19 (suppressed by boundary_min_gap=8), then "</tool_call>" at dec=26.
    std::vector<std::string> pieces(30, " x");
    pieces[2]  = "</";
    pieces[3]  = "think";
    pieces[4]  = ">";        // cur_n = 21 -> FIRES!
    pieces[13] = "<";
    pieces[14] = "tool_";
    pieces[15] = "call>";    // cur_n = 32 -> FIRES! (gap = 11 >= 8)
    pieces[19] = "</tool_call>"; // cur_n = 36 -> suppressed (gap = 4 < 8)
    pieces[26] = "</tool_call>"; // cur_n = 43 -> FIRES! (gap = 11 >= 8)

    const auto gen_toks = make_seq(23, pieces.size());
    std::list<std::shared_ptr<const common_prompt_checkpoint>> ckpts;

    for (size_t i = 0; i < pieces.size(); ++i) {
        const int64_t cur_n = 16 + (int64_t) i + 1;
        decode_tokens(ctx.get(), 0, { gen_toks[i] }, (int32_t) (cur_n - 1));
        const auto act = st.on_tokens(cur_n, pieces[i], cfg);
        if (act.save_permanent) {
            CHECK(act.is_boundary);
            server_gen_ckpt_insert_sorted(ckpts, capture_partial_ckpt(ctx.get(), 0, cur_n), 32);
        }
    }

    std::vector<int64_t> positions;
    for (const auto & c : ckpts) {
        positions.push_back(c->n_tokens);
    }
    CHECK((positions == std::vector<int64_t>{ 21, 32, 43 }));

    // Next turn diverges right inside tool arguments at pos 34 -> restores exact <tool_call> boundary at 32!
    const auto alt_args = make_seq(50, 8);
    std::vector<llama_token> next_turn;
    next_turn.insert(next_turn.end(), prompt_toks.begin(), prompt_toks.end());
    next_turn.insert(next_turn.end(), gen_toks.begin(), gen_toks.begin() + 18); // 16 + 18 = 34
    next_turn.insert(next_turn.end(), alt_args.begin(), alt_args.end());

    const auto best = select_best_ckpt(ckpts, 34, (int64_t) next_turn.size());
    CHECK(best != nullptr && best->n_tokens == 32);

    CHECK(best->load_tgt(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
    CHECK(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, 32, -1));
    decode_tokens(ctx.get(), 0, std::vector<llama_token>(next_turn.begin() + 32, next_turn.end()), 32);
    const auto restored_logits = get_logits_vec(ctx.get());

    decode_tokens(ctx.get(), 1, next_turn, 0);
    const auto fresh_logits = get_logits_vec(ctx.get());
    check_logits_close(restored_logits, fresh_logits);
}

// -----------------------------------------------------------------------------
// Suite 4: Causal template-stable-end rolling promotion + shared_ptr reuse + cleanup
// -----------------------------------------------------------------------------

static void test_causal_template_stable_end_and_reuse(llama_model * model) {
    auto ctx = make_ctx(model, 256);
    CHECK(ctx != nullptr);

    const auto prompt_toks = make_seq(5, 16);
    const auto gen_toks    = make_seq(19, 30); // end = 46
    decode_tokens(ctx.get(), 0, prompt_toks, 0);

    server_gen_ckpt_config cfg;
    cfg.interval    = 16; // periodic at 32
    cfg.tail_margin = 8;  // rolling tail at 24, 32 (reuses periodic!), 40

    server_gen_ckpt_state st;
    st.begin_generation(16, cfg);

    std::list<std::shared_ptr<const common_prompt_checkpoint>> ckpts;
    int total_captures = 0;
    std::weak_ptr<const common_prompt_checkpoint> w_discarded_tail;

    for (size_t i = 0; i < gen_toks.size(); ++i) {
        const int64_t cur_n = 16 + (int64_t) i + 1;
        decode_tokens(ctx.get(), 0, { gen_toks[i] }, (int32_t) (cur_n - 1));
        const auto act = st.on_tokens(cur_n, "", cfg);
        std::shared_ptr<const common_prompt_checkpoint> ckpt;
        if (act.save_permanent) {
            ckpt = capture_partial_ckpt(ctx.get(), 0, cur_n);
            total_captures++;
            server_gen_ckpt_insert_sorted(ckpts, ckpt, 32);
        } else if (act.save_tail_roll) {
            ckpt = capture_partial_ckpt(ctx.get(), 0, cur_n);
            total_captures++;
        }
        if (act.save_tail_roll) {
            if (cur_n == 40) {
                w_discarded_tail = ckpt; // curr_tail at 40 is within 6 < 8 of end=46 -> will be dropped on finalize!
            }
            st.record_tail_roll(ckpt);
        }
    }

    // 3 captures total (24, 32 shared!, 40) — NOT 4 (shared_ptr avoided duplicate capture at 32!)
    CHECK(total_captures == 3);
    CHECK(st.rolling_tail_prev->n_tokens == 32);
    CHECK(st.rolling_tail_curr->n_tokens == 40);
    // Verify pointer identity at 32 between permanent list and rolling_tail_prev
    CHECK(ckpts.size() == 1 && ckpts.front().get() == st.rolling_tail_prev.get());

    // Finalize at end = 46 with tail_margin = 8:
    // curr_tail=40 has gap 6 < 8 -> falls back to prev_tail=32 (gap 14 >= 8), and frees curr_tail=40!
    auto tse = st.finalize_template_stable_end(46, cfg.tail_margin);
    CHECK(tse != nullptr && tse->n_tokens == 32);
    CHECK(st.rolling_tail_prev == nullptr && st.rolling_tail_curr == nullptr);
    CHECK(w_discarded_tail.expired()); // unused rolling tail freed immediately!

    // Now test case where curr_tail IS >= tail_margin before end (end = 49, curr_tail = 40 -> gap = 9 >= 8!)
    decode_tokens(ctx.get(), 0, make_seq(31, 3), 46);
    st.begin_generation(16, cfg);
    for (int64_t p : { 24, 32, 40 }) {
        auto dummy = std::make_shared<common_prompt_checkpoint>();
        dummy->n_tokens = p;
        dummy->pos_min  = 0;
        dummy->pos_max  = (llama_pos) (p - 1);
        st.record_tail_roll(dummy);
    }
    auto tse2 = st.finalize_template_stable_end(49, 8);
    CHECK(tse2 != nullptr && tse2->n_tokens == 40);
    CHECK(st.rolling_tail_prev == nullptr && st.rolling_tail_curr == nullptr);
}

// -----------------------------------------------------------------------------
// Suite 5: Sorted insertion + PFXC-A2 oldest-anchor preservation under capacity cap
// -----------------------------------------------------------------------------

static void test_sorted_bounded_insertion_preserves_oldest_anchor() {
    std::list<std::shared_ptr<const common_prompt_checkpoint>> ckpts;
    auto mk = [](int64_t pos) {
        auto c = std::make_shared<common_prompt_checkpoint>();
        c->n_tokens = pos;
        c->pos_min  = 0;
        c->pos_max  = (llama_pos) (pos - 1);
        return c;
    };

    // Cap = 4: insert 100 (oldest anchor), 200, 300, 400, 500, and out-of-order promoted tail 450
    for (int64_t p : { 100, 200, 300, 400, 500 }) {
        server_gen_ckpt_insert_sorted(ckpts, mk(p), 4);
    }
    // Oldest anchor 100 MUST survive; 200 was evicted
    std::vector<int64_t> got;
    for (const auto & c : ckpts) got.push_back(c->n_tokens);
    CHECK((got == std::vector<int64_t>{ 100, 300, 400, 500 }));

    // Insert promoted template-stable-end at 450 -> evicts 300 (second-oldest), stays sorted!
    server_gen_ckpt_insert_sorted(ckpts, mk(450), 4);
    got.clear();
    for (const auto & c : ckpts) got.push_back(c->n_tokens);
    CHECK((got == std::vector<int64_t>{ 100, 400, 450, 500 }));

    // Duplicate at 450 supersedes without evicting anything
    server_gen_ckpt_insert_sorted(ckpts, mk(450), 4);
    got.clear();
    for (const auto & c : ckpts) got.push_back(c->n_tokens);
    CHECK((got == std::vector<int64_t>{ 100, 400, 450, 500 }));
}

// -----------------------------------------------------------------------------
// Offline replay driver for ufh14_diverge_41turns.json
// -----------------------------------------------------------------------------

struct replay_policy_summary {
    std::string name;
    int32_t     interval              = 0;
    int32_t     tail_margin           = 0;
    int32_t     max_ckpts_cap         = 32;
    int64_t     saved_above_cache_n   = 0;
    int64_t     saved_above_prev_p0   = 0;
    int64_t     turns_improved        = 0;
    int64_t     tail_bucket_served    = 0;
    int64_t     max_ckpts_used        = 0;
    int64_t     total_ckpts_created   = 0;
    double      pct_of_oracle_wasted  = 0.0;
    double      pct_of_total_reprefill = 0.0;
    json        per_turn_rows         = json::array();
};

static double round6(double v) {
    return std::round(v * 1e6) / 1e6;
}

static replay_policy_summary run_replay_policy(
        const json & divergent_rows,
        const std::string & name,
        int32_t interval,
        int32_t tail_margin,
        int32_t max_ckpts_cap,
        bool include_eog,
        int64_t oracle_wasted_cn,
        int64_t total_reprefill_loc) {
    replay_policy_summary out;
    out.name          = name;
    out.interval      = interval;
    out.tail_margin   = tail_margin;
    out.max_ckpts_cap = max_ckpts_cap;

    server_gen_ckpt_config cfg;
    cfg.interval    = interval;
    cfg.tail_margin = tail_margin;
    cfg.boundaries  = false;

    auto make_light_ckpt = [](int64_t pos) {
        auto c = std::make_shared<common_prompt_checkpoint>();
        c->n_tokens = pos;
        c->pos_min  = 0;
        c->pos_max  = (llama_pos) (pos > 0 ? pos - 1 : 0);
        return c;
    };

    for (const auto & row : divergent_rows) {
        if (!row.contains("lcp") || !row.value("aligned", false)) {
            continue;
        }
        const int64_t P0       = row.at("prev_prompt").get<int64_t>();
        const int64_t cn       = row.at("cache_n").get<int64_t>();
        const int64_t out_len  = row.at("prev_out_usage").get<int64_t>();
        const int64_t prompt_n = row.at("prompt").get<int64_t>();
        const int64_t lcp      = row.at("lcp").get<int64_t>();
        const int64_t lcp_tol  = row.value("lcp_tol", int64_t(0));
        const int64_t end      = P0 + out_len;

        std::list<std::shared_ptr<const common_prompt_checkpoint>> ckpts;
        // Baseline prompt-end - 4 checkpoint (present in v10 & C27-r3)
        server_gen_ckpt_insert_sorted(ckpts, make_light_ckpt(cn), max_ckpts_cap);

        server_gen_ckpt_state st;
        st.begin_generation(P0, cfg);

        int64_t created_this_turn = 0;
        for (int64_t dec = 1; dec <= out_len; ++dec) {
            const int64_t cur_n = P0 + dec;
            const auto act = st.on_tokens(cur_n, "", cfg);
            std::shared_ptr<const common_prompt_checkpoint> ck;
            if (act.save_permanent) {
                ck = make_light_ckpt(cur_n);
                created_this_turn++;
                server_gen_ckpt_insert_sorted(ckpts, ck, max_ckpts_cap);
            } else if (act.save_tail_roll) {
                ck = make_light_ckpt(cur_n);
            }
            if (act.save_tail_roll && ck) {
                st.record_tail_roll(std::move(ck));
            }
        }

        if (tail_margin > 0) {
            auto tse = st.finalize_template_stable_end(end, tail_margin);
            if (tse) {
                created_this_turn++;
                server_gen_ckpt_insert_sorted(ckpts, std::move(tse), max_ckpts_cap);
            }
        }
        st.reset();

        if (include_eog) {
            server_gen_ckpt_insert_sorted(ckpts, make_light_ckpt(end), max_ckpts_cap);
        }

        out.max_ckpts_used      = std::max<int64_t>(out.max_ckpts_used, (int64_t) ckpts.size());
        out.total_ckpts_created += created_this_turn;

        const auto best = select_best_ckpt(ckpts, lcp, prompt_n);
        const int64_t restored_pos = best ? best->n_tokens : cn;
        const int64_t gain_cn = std::max<int64_t>(0, restored_pos - cn);
        const int64_t gain_p0 = std::max<int64_t>(0, restored_pos - P0);
        if (gain_cn > 0) {
            out.turns_improved++;
            out.saved_above_cache_n += gain_cn;
            out.saved_above_prev_p0 += gain_p0;
            const bool is_tail_bucket = lcp >= end - std::max<int64_t>(64, lcp_tol);
            if (is_tail_bucket) {
                out.tail_bucket_served++;
            }
        }

        out.per_turn_rows.push_back(json{
            { "call",          row.at("call") },
            { "turn",          row.at("turn") },
            { "prev_prompt",   P0 },
            { "baseline_cache_n", cn },
            { "prev_out_usage", out_len },
            { "lcp",           lcp },
            { "oracle_wasted", std::max<int64_t>(0, lcp - cn) },
            { "restored_pos",  restored_pos },
            { "recovered_tokens", gain_cn },
            { "ckpts_retained", (int64_t) ckpts.size() },
        });
    }

    out.pct_of_oracle_wasted   = oracle_wasted_cn > 0 ? round6(100.0 * (double) out.saved_above_cache_n / (double) oracle_wasted_cn) : 0.0;
    out.pct_of_total_reprefill = total_reprefill_loc > 0 ? round6(100.0 * (double) out.saved_above_cache_n / (double) total_reprefill_loc) : 0.0;
    return out;
}

static int run_offline_replay(const std::string & trace_path, const std::string & json_out_path) {
    std::ifstream ifs(trace_path);
    CHECK(ifs.good());
    json trace;
    ifs >> trace;

    const auto & rows = trace.at("divergent_rows");
    int64_t located_turns          = 0;
    int64_t total_reprefill_loc    = 0;
    int64_t inside_output_reprefill = trace.at("summary").at("buckets").at("inside_prev_output").at("reprefill_tokens").get<int64_t>();
    int64_t oracle_wasted_cn       = 0;
    int64_t oracle_wasted_p0       = 0;
    int64_t non_reusable_post_lcp  = 0;

    for (const auto & r : rows) {
        if (!r.contains("lcp") || !r.value("aligned", false)) {
            continue;
        }
        located_turns++;
        const int64_t reprefill = r.at("reprefill").get<int64_t>();
        const int64_t prompt_n  = r.at("prompt").get<int64_t>();
        const int64_t lcp       = r.at("lcp").get<int64_t>();
        const int64_t cn        = r.at("cache_n").get<int64_t>();
        const int64_t P0        = r.at("prev_prompt").get<int64_t>();
        total_reprefill_loc   += reprefill;
        oracle_wasted_cn      += std::max<int64_t>(0, lcp - cn);
        oracle_wasted_p0      += std::max<int64_t>(0, lcp - P0);
        non_reusable_post_lcp += std::max<int64_t>(0, prompt_n - lcp);
    }

    CHECK(located_turns == 35);
    CHECK(total_reprefill_loc == 225078);
    CHECK(inside_output_reprefill == 216972);

    const auto r_n1024_t0   = run_replay_policy(rows, "N1024_tail0",   1024,   0, 32, true, oracle_wasted_cn, total_reprefill_loc);
    const auto r_n1024_t64  = run_replay_policy(rows, "N1024_tail64",  1024,  64, 32, true, oracle_wasted_cn, total_reprefill_loc);
    const auto r_n1024_t128 = run_replay_policy(rows, "N1024_tail128", 1024, 128, 32, true, oracle_wasted_cn, total_reprefill_loc);
    const auto r_n512_t64   = run_replay_policy(rows, "N512_tail64",    512,  64, 32, true, oracle_wasted_cn, total_reprefill_loc);

    // Gates:
    // 1. Reproduces >= 92,160 token saving at N=1024 (UFH14-A7-GENCKPT original criterion)
    // 2. Serves 2/2 template_boundary_tail turns
    // 3. Recovers >= 80.0% of oracle-recoverable wasted prefix tokens across all 35 located turns
    // 4. Stays strictly within --ctx-checkpoints 32
    CHECK(r_n1024_t0.saved_above_prev_p0 >= 92160);
    CHECK(r_n1024_t0.pct_of_oracle_wasted >= 80.0);
    CHECK(r_n1024_t64.saved_above_prev_p0 >= 92160);
    CHECK(r_n1024_t64.pct_of_oracle_wasted >= 80.0);
    CHECK(r_n1024_t64.tail_bucket_served == 2);
    CHECK(r_n1024_t64.max_ckpts_used <= 32);
    CHECK(r_n1024_t128.pct_of_oracle_wasted >= 90.0);
    CHECK(r_n1024_t128.tail_bucket_served == 2);
    CHECK(r_n1024_t128.max_ckpts_used <= 32);

    auto policy_to_json = [](const replay_policy_summary & p, bool include_turns) {
        json j = {
            { "name",                      p.name },
            { "checkpoint_gen_interval",   p.interval },
            { "checkpoint_gen_tail_margin", p.tail_margin },
            { "n_ctx_checkpoints_cap",     p.max_ckpts_cap },
            { "recovered_tokens_above_cache_n", p.saved_above_cache_n },
            { "recovered_tokens_above_prev_prompt", p.saved_above_prev_p0 },
            { "recovery_pct_of_oracle_wasted_prefix", p.pct_of_oracle_wasted },
            { "recovery_pct_of_total_reprefill", p.pct_of_total_reprefill },
            { "turns_improved",            p.turns_improved },
            { "tail_boundary_turns_served", p.tail_bucket_served },
            { "max_checkpoints_retained",  p.max_ckpts_used },
            { "est_peak_27b_linear_state_mib", round6((double) p.max_ckpts_used * 149.6) },
            { "total_gen_checkpoints_created_across_35_turns", p.total_ckpts_created },
        };
        if (include_turns) {
            j["turn_by_turn"] = p.per_turn_rows;
        }
        return j;
    };

    json report = {
        { "trace_path", trace_path },
        { "located_divergent_turns", located_turns },
        { "unlocated_divergent_turns", (int64_t) rows.size() - located_turns },
        { "baseline_total_reprefill_tokens_located", total_reprefill_loc },
        { "baseline_inside_prev_output_reprefill_tokens", inside_output_reprefill },
        { "non_reusable_diverged_tokens_past_lcp", non_reusable_post_lcp },
        { "oracle_recoverable_wasted_tokens_above_cache_n", oracle_wasted_cn },
        { "oracle_recoverable_wasted_tokens_above_prev_prompt", oracle_wasted_p0 },
        { "oracle_ceiling_pct_of_total_reprefill", round6(100.0 * (double) oracle_wasted_cn / (double) total_reprefill_loc) },
        { "qwen38_27b_single_ckpt_linear_state_mib", 149.6 },
        { "recommended_policy", policy_to_json(r_n1024_t128, true) },
        { "policies", json::array({
            policy_to_json(r_n1024_t0,   false),
            policy_to_json(r_n1024_t64,  false),
            policy_to_json(r_n1024_t128, false),
            policy_to_json(r_n512_t64,   false),
        }) },
    };

    if (!json_out_path.empty()) {
        std::ofstream ofs(json_out_path);
        CHECK(ofs.good());
        ofs << report.dump(2) << "\n";
    }

    std::printf(
        "REPLAY ufh14_diverge_41turns (35 located turns):\n"
        "  baseline_reprefill=%lld (inside_prev_output=%lld, non_reusable_post_lcp=%lld)\n"
        "  oracle_recoverable_wasted=%lld (above_prev_prompt=%lld, %.2f%% of total reprefill)\n"
        "  N=1024 tail=0:   recovered=%lld (%.2f%% of oracle wasted), turns=%lld/35, tail=%lld/2, max_ckpts=%lld/32\n"
        "  N=1024 tail=64:  recovered=%lld (%.2f%% of oracle wasted), turns=%lld/35, tail=%lld/2, max_ckpts=%lld/32\n"
        "  N=1024 tail=128: recovered=%lld (%.2f%% of oracle wasted), turns=%lld/35, tail=%lld/2, max_ckpts=%lld/32\n"
        "  N=512  tail=64:  recovered=%lld (%.2f%% of oracle wasted), turns=%lld/35, tail=%lld/2, max_ckpts=%lld/32\n",
        (long long) total_reprefill_loc, (long long) inside_output_reprefill, (long long) non_reusable_post_lcp,
        (long long) oracle_wasted_cn, (long long) oracle_wasted_p0,
        100.0 * (double) oracle_wasted_cn / (double) total_reprefill_loc,
        (long long) r_n1024_t0.saved_above_cache_n,   r_n1024_t0.pct_of_oracle_wasted,   (long long) r_n1024_t0.turns_improved,   (long long) r_n1024_t0.tail_bucket_served,   (long long) r_n1024_t0.max_ckpts_used,
        (long long) r_n1024_t64.saved_above_cache_n,  r_n1024_t64.pct_of_oracle_wasted,  (long long) r_n1024_t64.turns_improved,  (long long) r_n1024_t64.tail_bucket_served,  (long long) r_n1024_t64.max_ckpts_used,
        (long long) r_n1024_t128.saved_above_cache_n, r_n1024_t128.pct_of_oracle_wasted, (long long) r_n1024_t128.turns_improved, (long long) r_n1024_t128.tail_bucket_served, (long long) r_n1024_t128.max_ckpts_used,
        (long long) r_n512_t64.saved_above_cache_n,   r_n512_t64.pct_of_oracle_wasted,   (long long) r_n512_t64.turns_improved,   (long long) r_n512_t64.tail_bucket_served,   (long long) r_n512_t64.max_ckpts_used);
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    std::string replay_path;
    std::string json_out_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--replay") == 0 && i + 1 < argc) {
            replay_path = argv[++i];
        } else if (std::strcmp(argv[i], "--json-out") == 0 && i + 1 < argc) {
            json_out_path = argv[++i];
        }
    }

    if (!replay_path.empty()) {
        return run_offline_replay(replay_path, json_out_path);
    }

    llama_backend_init();

    test_default_off();

    auto model = make_synthetic_qwen35_model(20261201u + 3u);
    CHECK(model != nullptr);

    test_periodic_gen_ckpt_hybrid_restore(model.get());
    test_structural_boundaries_and_restore(model.get());
    test_causal_template_stable_end_and_reuse(model.get());
    test_sorted_bounded_insertion_preserves_oldest_anchor();

    llama_backend_free();
    std::printf("test-kpf-gen-boundary-ckpt: ALL 5 SUITES PASSED\n");
    return 0;
}
