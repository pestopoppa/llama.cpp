// HARNESS-PHASE-SAMPLER-SEAM-1: think / answer phase temperatures in common_sampler.
// Runs the functions llama-server calls on real logits of a tiny random in-memory model (no model file needed).

#include "common.h"
#include "llama-cpp.h"
#include "sampling.h"
#include "speculative.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"

#include "nlohmann/json.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond) do { \
    ++g_checks; \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_fails; \
    } \
} while (0)

static bool same(float a, float b) { return std::fabs(a - b) < 1e-6f; }

// vocab: <unk> <s> </s>, 256 byte tokens, then the tags
static const llama_token T_OPEN  = 259;
static const llama_token T_CLOSE = 260;
static const llama_token T_TURN  = 261;

static void init_tensor(ggml_tensor * t, void *) {
    std::mt19937 gen((uint32_t) std::hash<std::string>{}(t->name));
    const bool norm = strstr(t->name, "norm") != nullptr;
    std::normal_distribution<float> dis(norm ? 1.0f : 0.0f, norm ? 0.02f : 0.25f);
    GGML_ASSERT(t->type == GGML_TYPE_F32);
    std::vector<float> v(ggml_nelements(t));
    for (auto & x : v) { x = dis(gen); }
    ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
}

static llama_model_ptr make_model(bool with_tags) {
    std::vector<std::string> toks = { "<unk>", "<s>", "</s>" };
    std::vector<int32_t> types    = { 2, 3, 3 };
    for (int i = 0; i < 256; ++i) {
        toks.push_back(string_format("<0x%02X>", i));
        types.push_back(6);
    }
    for (const char * t : { "<think>", "</think>", "<|im_start|>" }) {
        toks.push_back(with_tags ? t : std::string("[x") + t[1] + "]");
        types.push_back(with_tags ? 4 : 1);
    }
    std::vector<float> scores(toks.size(), 0.0f);
    std::vector<const char *> ptrs;
    for (const auto & t : toks) { ptrs.push_back(t.c_str()); }

    gguf_context_ptr g(gguf_init_empty());
    gguf_set_val_str(g.get(), "general.architecture", "llama");
    gguf_set_val_u32(g.get(), "llama.context_length", 256);
    gguf_set_val_u32(g.get(), "llama.embedding_length", 64);
    gguf_set_val_u32(g.get(), "llama.block_count", 2);
    gguf_set_val_u32(g.get(), "llama.feed_forward_length", 128);
    gguf_set_val_u32(g.get(), "llama.attention.head_count", 2);
    gguf_set_val_u32(g.get(), "llama.attention.head_count_kv", 2);
    gguf_set_val_f32(g.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_str(g.get(), "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(g.get(), "tokenizer.ggml.tokens", ptrs.data(), ptrs.size());
    gguf_set_arr_data(g.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(g.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());

    ggml_backend_dev_t devs[] = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr };
    llama_model_params mp = llama_model_default_params();
    mp.devices = devs;
    return llama_model_ptr(llama_model_init_from_user(g.get(), init_tensor, nullptr, mp));
}

static llama_model_ptr   g_model;
static llama_context_ptr g_ctx;

// decode tokens at pos..; every row has logits, so batch index i = row of toks[i]
static void decode(const llama_tokens & toks, llama_pos pos) {
    llama_memory_seq_rm(llama_get_memory(g_ctx.get()), 0, pos, -1);
    llama_batch b = llama_batch_init((int32_t) toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        common_batch_add(b, toks[i], pos + (llama_pos) i, { 0 }, true);
    }
    GGML_ASSERT(llama_decode(g_ctx.get(), b) == 0);
    llama_batch_free(b);
}

static common_sampler_ptr make(common_params_sampling & p) {
    return common_sampler_ptr(common_sampler_init(g_model.get(), p));
}

static common_params_sampling base_params(float temp, uint32_t seed = 1234) {
    common_params_sampling p;
    p.temp  = temp;
    p.seed  = seed;
    p.top_k = 40;
    p.penalty_repeat = 1.1f;
    return p;
}

static llama_tokens PROMPT = { 1, 70, 80, 90 };

static llama_tokens generate(common_sampler * s, int n) {
    decode(PROMPT, 0);
    llama_tokens out;
    int row = (int) PROMPT.size() - 1;
    for (int i = 0; i < n; ++i) {
        const llama_token id = common_sampler_sample(s, g_ctx.get(), row);
        common_sampler_accept(s, id, true);
        out.push_back(id);
        decode({ id }, (llama_pos) (PROMPT.size() + i));
        row = 0;
    }
    return out;
}

static void test_default_off() {
    for (const float temp : { 0.0f, 0.8f, 1.5f }) {
        auto p_off = base_params(temp);
        // ids / prompt_in_think alone do not activate the seam
        p_off.think_open_token_ids  = { 3 };
        p_off.think_close_token_ids = { 4 };
        p_off.prompt_in_think       = 1;
        auto p_ref = base_params(temp);
        auto off = make(p_off);
        auto ref = make(p_ref);
        common_sampler_phase_init(off.get(), { T_OPEN });
        CHECK(!common_sampler_phase_enabled(off.get()));
        CHECK(!common_sampler_set_temp(off.get(), 0.1f));
        CHECK(common_sampler_get_temp(off.get()) == temp);
        CHECK(common_sampler_print(off.get()) == common_sampler_print(ref.get())); // stock chain, no wrapper
        CHECK(common_sampler_print(off.get()).find("phase-temp") == std::string::npos);
        const auto a = generate(off.get(), 64);
        CHECK(a == generate(ref.get(), 64));

        // enabled with the same temperature in both phases: the wrapped stage draws the same tokens
        auto p_on = base_params(0.3f);
        p_on.thinking_temperature = p_on.answer_temperature = temp;
        auto on = make(p_on);
        CHECK(common_sampler_print(on.get()).find("phase-temp") != std::string::npos);
        CHECK(a == generate(on.get(), 64));
    }
}

static void test_phases() {
    auto p = base_params(0.5f);
    p.thinking_temperature = 0.9f;
    p.answer_temperature   = 0.2f;
    auto s = make(p);
    // tags resolved from the vocab
    CHECK(p.think_open_token_ids  == llama_tokens({ T_OPEN }));
    CHECK(p.think_close_token_ids == llama_tokens({ T_CLOSE }));

    const auto starts_in_think = [&](const llama_tokens & prompt) {
        common_sampler_phase_init(s.get(), prompt);
        const bool in = common_sampler_phase_in_think(s.get());
        CHECK(same(common_sampler_get_temp(s.get()), in ? 0.9f : 0.2f));
        return in;
    };

    CHECK( starts_in_think({ T_TURN, 70, T_OPEN }));
    CHECK( starts_in_think({ T_TURN, 70, T_OPEN, 13 }));
    CHECK( starts_in_think({ 70, T_OPEN }));                             // no turn marker: full prompt
    CHECK( starts_in_think({ T_TURN, T_OPEN, T_CLOSE, T_OPEN }));
    CHECK( starts_in_think({ T_TURN, T_CLOSE, T_OPEN, LLAMA_TOKEN_NULL }));
    CHECK(!starts_in_think({}));
    CHECK(!starts_in_think({ T_TURN, 70, 71 }));                         // plain
    CHECK(!starts_in_think({ T_TURN, 70, T_OPEN, T_CLOSE }));            // no-think
    CHECK(!starts_in_think({ T_TURN, T_OPEN, T_OPEN, T_CLOSE }));        // tags do not nest
    CHECK(!starts_in_think({ T_TURN, T_OPEN, 70, T_TURN, 71 }));         // open tag of an earlier turn

    common_sampler_phase_init(s.get(), { T_TURN, T_OPEN });
    const auto accept = [&](llama_token id, bool switched, bool in_think, int n) {
        common_sampler_accept(s.get(), id, true);
        CHECK(common_sampler_phase_switched(s.get()) == switched);
        CHECK(common_sampler_phase_in_think(s.get()) == in_think);
        CHECK(common_sampler_phase_n_transitions(s.get()) == n);
        CHECK(same(common_sampler_get_temp(s.get()), in_think ? 0.9f : 0.2f));
    };
    accept(70,      false, true,  0);
    accept(T_OPEN,  false, true,  0); // already open
    accept(T_CLOSE, true,  false, 1);
    accept(T_CLOSE, false, false, 1); // already closed
    accept(70,      false, false, 1);
    accept(T_OPEN,  true,  true,  2); // thinking recurs
    common_sampler_accept(s.get(), T_CLOSE, false); // a prompt token does not step the phase
    CHECK(common_sampler_phase_in_think(s.get()));

    // a clone carries the phase and is independent
    common_sampler_ptr c(common_sampler_clone(s.get()));
    accept(T_CLOSE, true, false, 3);
    CHECK(common_sampler_phase_in_think(c.get()));
    CHECK(common_sampler_phase_n_transitions(c.get()) == 2);
    CHECK(same(common_sampler_get_temp(c.get()), 0.9f));

    // explicit prompt_in_think beats the prompt
    p.prompt_in_think = 1;
    s = make(p);
    CHECK(starts_in_think({ T_OPEN, T_CLOSE }));
    p.prompt_in_think = 0;
    s = make(p);
    CHECK(!starts_in_think({ T_OPEN }));

    // explicit ids, several per tag
    p.prompt_in_think = -1;
    p.think_open_token_ids  = { 10, 11 };
    p.think_close_token_ids = { 12, 13 };
    s = make(p);
    CHECK( starts_in_think({ 11 }));
    CHECK(!starts_in_think({ 10, 13 }));
    CHECK(!starts_in_think({ T_OPEN }));

    // mirostat chains have the stage too; backend sampling is turned off
    for (const int m : { 1, 2 }) {
        p.mirostat = m;
        p.backend_sampling = true;
        s = make(p);
        CHECK(!p.backend_sampling);
        CHECK(starts_in_think({ 10 }));
    }

    // a vocab without the tags: no ids, stays in the answer phase
    auto m2 = make_model(false);
    auto p2 = base_params(0.5f);
    p2.answer_temperature = 0.2f;
    s.reset(common_sampler_init(m2.get(), p2));
    CHECK(p2.think_open_token_ids.empty() && p2.think_close_token_ids.empty());
    CHECK(!starts_in_think({ T_OPEN }));
}

static void test_precedence() {
    auto p = base_params(0.6f);
    p.thinking_temperature = 0.93f;
    auto s = make(p);
    common_sampler_phase_init(s.get(), { T_OPEN });
    CHECK(same(common_sampler_get_temp(s.get()), 0.93f));
    common_sampler_accept(s.get(), T_CLOSE, true);
    CHECK(same(common_sampler_get_temp(s.get()), 0.6f));
    common_sampler_accept(s.get(), T_OPEN, true);
    CHECK(same(common_sampler_get_temp(s.get()), 0.93f));
    CHECK(same(p.temp, 0.6f)); // the request's value is untouched

    p = base_params(0.6f);
    p.answer_temperature = 0.0f; // 0 is a value, not "unset"
    s = make(p);
    common_sampler_phase_init(s.get(), { T_OPEN });
    CHECK(same(common_sampler_get_temp(s.get()), 0.6f));
    common_sampler_accept(s.get(), T_CLOSE, true);
    CHECK(same(common_sampler_get_temp(s.get()), 0.0f));
}

// a temperature change keeps the RNG and penalty state: after the switch, the sampler draws what a stock sampler at
// the new temperature with the same history and number of draws does
static void test_state_preserved() {
    auto p = base_params(0.7f);
    p.thinking_temperature = 1.7f;
    p.penalty_repeat       = 1.5f;
    p.think_close_token_ids = { T_CLOSE };
    auto s = make(p);
    common_sampler_phase_init(s.get(), { T_OPEN });

    auto p_ref = base_params(0.7f);
    p_ref.penalty_repeat = 1.5f;
    auto ref = make(p_ref);

    decode(PROMPT, 0);
    const int row = (int) PROMPT.size() - 1;
    for (int i = 0; i < 10; ++i) {
        const llama_token id = common_sampler_sample(s.get(), g_ctx.get(), row);
        common_sampler_sample(ref.get(), g_ctx.get(), row); // same number of draws
        common_sampler_accept(s.get(),   id, true);
        common_sampler_accept(ref.get(), id, true);
    }
    common_sampler_accept(s.get(),   T_CLOSE, true);
    common_sampler_accept(ref.get(), T_CLOSE, true);
    bool equal = true;
    for (int i = 0; i < 50; ++i) {
        const llama_token a = common_sampler_sample(s.get(),   g_ctx.get(), row);
        const llama_token b = common_sampler_sample(ref.get(), g_ctx.get(), row);
        equal = equal && a == b;
        common_sampler_accept(s.get(),   a, true);
        common_sampler_accept(ref.get(), a, true);
    }
    CHECK(equal);
}

enum verify_fn { VERIFY_COMPARE, VERIFY_GREEDY_FAST, VERIFY_REJECTION };

static size_t n_distinct(common_sampler * s, int row) {
    std::set<llama_token> seen;
    for (int i = 0; i < 50; ++i) {
        seen.insert(common_sampler_sample(s, g_ctx.get(), row));
    }
    return seen.size();
}

// a batch the sampler accepts in full (3 drafts + bonus = 4 tokens) with the tag at offset 1
static void test_speculative(verify_fn fn, float t_think, float t_answer) {
    auto p = base_params(0.5f);
    p.penalty_repeat       = 1.0f;
    p.thinking_temperature = t_think;
    p.answer_temperature   = t_answer;
    p.prompt_in_think      = 1;

    // find a prompt whose continuation has a token at offset 1 that can serve as the tag
    const auto * vocab = llama_model_get_vocab(g_model.get());
    llama_tokens toks;
    bool found = false;
    for (llama_token t = 3; t < 259 && !found; ++t) {
        PROMPT.back() = t;
        auto s = make(p);
        toks  = generate(s.get(), 4);
        found = toks[0] != toks[1];
        for (const llama_token id : toks) {
            found = found && !llama_vocab_is_eog(vocab, id) && id < T_OPEN;
        }
    }
    CHECK(found);
    if (!found) {
        return;
    }
    const llama_tokens draft(toks.begin(), toks.begin() + 3);

    llama_tokens batch = { PROMPT.back() };
    batch.insert(batch.end(), draft.begin(), draft.end());
    decode(PROMPT, 0);
    decode(batch, (llama_pos) PROMPT.size() - 1);
    const std::vector<int> idxs = { 0, 1, 2, 3 };

    const auto verify = [&](common_sampler * s, const llama_tokens & d, const std::vector<int> & rows,
                            std::vector<std::vector<llama_token_data>> * out) {
        if (fn == VERIFY_GREEDY_FAST) {
            return common_sampler_sample_and_accept_n_greedy_fast(s, g_ctx.get(), rows, d);
        }
        if (fn == VERIFY_REJECTION) {
            // q gives the drafted token a tiny mass: p / q >= 1, always accepted
            std::vector<common_speculative_token_dist> dists(d.size());
            for (size_t i = 0; i < d.size(); ++i) {
                dists[i].ids   = { d[i] };
                dists[i].probs = { 1e-6f };
            }
            return common_sampler_sample_and_accept_n(s, g_ctx.get(), rows, d, dists, false, out);
        }
        return common_sampler_sample_and_accept_n(s, g_ctx.get(), rows, d, false, out);
    };

    // control: the tags never occur, all 4 tokens are accepted
    p.think_open_token_ids = p.think_close_token_ids = { T_TURN };
    auto s = make(p);
    CHECK(verify(s.get(), draft, idxs, nullptr).size() == 4);
    CHECK(common_sampler_phase_n_transitions(s.get()) == 0);

    // the token at offset 1 is </think>
    p.think_open_token_ids  = { T_OPEN };
    p.think_close_token_ids = { draft[1] };
    s = make(p);
    CHECK(same(common_sampler_get_temp(s.get()), t_think));
    common_sampler_ptr saved(common_sampler_clone(s.get()));
    std::vector<std::vector<llama_token_data>> out;
    const auto acc = verify(s.get(), draft, idxs, &out);
    CHECK(acc == llama_tokens(draft.begin(), draft.begin() + 2));
    CHECK(fn == VERIFY_GREEDY_FAST || out.size() == 2);
    CHECK(common_sampler_last(s.get()) == draft[1]); // discarded tokens never reached the sampler
    CHECK(!common_sampler_phase_in_think(s.get()));
    CHECK(common_sampler_phase_n_transitions(s.get()) == 1);
    CHECK(same(common_sampler_get_temp(s.get()), t_answer));

    // the next sample, on the row after the tag, uses the answer temperature
    CHECK((n_distinct(s.get(), 2) == 1) == (t_answer == 0.0f));
    // ... while the think temperature still applies to the state saved before the round (checkpoint restore)
    CHECK(common_sampler_phase_in_think(saved.get()));
    CHECK(same(common_sampler_get_temp(saved.get()), t_think));
    CHECK((n_distinct(saved.get(), 2) == 1) == (t_think == 0.0f));

    // a tag in the last draft position also ends the batch: no bonus token
    s = make(p);
    CHECK(verify(s.get(), { draft[0], draft[1] }, { 0, 1, 2 }, nullptr).size() == 2);
    CHECK(common_sampler_phase_n_transitions(s.get()) == 1);

    // <think> when in the answer phase
    p.prompt_in_think       = 0;
    p.thinking_temperature  = t_answer;
    p.answer_temperature    = t_think;
    p.think_open_token_ids  = { draft[1] };
    p.think_close_token_ids = { T_CLOSE };
    s = make(p);
    CHECK(verify(s.get(), draft, idxs, nullptr).size() == 2);
    CHECK(common_sampler_phase_in_think(s.get()));
    CHECK(same(common_sampler_get_temp(s.get()), t_answer));
}

static void test_json() {
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(g_model.get()));
    const auto parse = [&](const char * text) {
        common_params_sampling p;
        common_params_sampling_phase_from_json(p, json::parse(text), n_vocab);
        return p;
    };
    const auto rejects = [&](const char * text) {
        try {
            parse(text);
        } catch (const std::invalid_argument &) {
            return true;
        }
        return false;
    };

    auto p = parse(R"({"temperature": 0.6, "prompt": "x"})");
    CHECK(!p.has_phase_temperature());
    CHECK(p.thinking_temperature == -1.0f && p.answer_temperature == -1.0f && p.prompt_in_think == -1);
    CHECK(p.think_open_token_ids.empty() && p.think_close_token_ids.empty());

    p = parse(R"({"thinking_temperature": 0.93, "answer_temperature": 0, "think_open_token_ids": [5, 6],
                  "think_close_token_ids": [7], "prompt_in_think": true})");
    CHECK(p.has_phase_temperature());
    CHECK(same(p.thinking_temperature, 0.93f));
    CHECK(p.answer_temperature == 0.0f);
    CHECK(p.think_open_token_ids  == llama_tokens({ 5, 6 }));
    CHECK(p.think_close_token_ids == llama_tokens({ 7 }));
    CHECK(p.prompt_in_think == 1);

    CHECK(parse(R"({"prompt_in_think": false})").prompt_in_think == 0);
    CHECK(parse(R"({"prompt_in_think": -1})").prompt_in_think == -1);
    CHECK(parse(R"({"prompt_in_think": null})").prompt_in_think == -1);
    CHECK( parse(R"({"answer_temperature": 0.0})").has_phase_temperature());
    CHECK(!parse(R"({"thinking_temperature": -0.5, "answer_temperature": null})").has_phase_temperature());

    CHECK(rejects(R"({"thinking_temperature": "0.9"})"));
    CHECK(rejects(R"({"answer_temperature": 1e300})"));
    CHECK(rejects(R"({"think_open_token_ids": 5})"));
    CHECK(rejects(R"({"think_open_token_ids": [-1]})"));
    CHECK(rejects(R"({"think_close_token_ids": [1000000]})"));
    CHECK(rejects(R"({"think_close_token_ids": ["</think>"]})"));
    CHECK(rejects(R"({"prompt_in_think": "yes"})"));
    CHECK(rejects(R"({"prompt_in_think": 2})"));
}

int main() {
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) { fputs(text, stderr); }
    }, nullptr);
    llama_backend_init();

    g_model = make_model(true);
    GGML_ASSERT(g_model);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_threads = cp.n_threads_batch = 1;
    g_ctx.reset(llama_init_from_model(g_model.get(), cp));
    GGML_ASSERT(g_ctx);

    const auto run = [](const char * name, auto && fn) {
        const int c = g_checks, f = g_fails;
        fn();
        printf("%-34s %3d/%d checks passed\n", name, g_checks - c - (g_fails - f), g_checks - c);
    };
    run("default-off",                  test_default_off);
    run("phases",                       test_phases);
    run("client-temp-precedence",       test_precedence);
    run("state-preserved",              test_state_preserved);
    run("spec compare 2.0 -> 0.0",      [] { test_speculative(VERIFY_COMPARE,     2.0f, 0.0f); });
    run("spec compare 0.0 -> 2.0",      [] { test_speculative(VERIFY_COMPARE,     0.0f, 2.0f); });
    run("spec greedy-fast 0.0 -> 2.0",  [] { test_speculative(VERIFY_GREEDY_FAST, 0.0f, 2.0f); });
    run("spec rejection 2.0 -> 0.0",    [] { test_speculative(VERIFY_REJECTION,   2.0f, 0.0f); });
    run("json",                         test_json);

    printf("%s: %d/%d checks passed\n", g_fails ? "FAILED" : "OK", g_checks - g_fails, g_checks);

    g_ctx.reset();
    g_model.reset();
    llama_backend_free();
    return g_fails ? 1 : 0;
}
