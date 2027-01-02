// QWEN4-DFLASH-TAP-SOURCE-1: DFlash layer-input tap selector (mean default vs attn_mix) on a tiny qwen4exp target.

#include "common.h"
#include "speculative.h"
#include "arg.h"
#include "dflash-tap-source.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"

#include "llama-arch.h"
#include "llama-context.h"
#include "llama-ext.h"
#include "llama-model.h"
#include "llama-model-saver.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

static int g_failures = 0;

#define CHECK(cond) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures; \
        } \
    } while (0)

#define REQUIRE(cond) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures; \
            return; \
        } \
    } while (0)

namespace {

static bool silent_progress(float, void *) {
    return true;
}

static void init_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    size_t seed = *(const size_t *) userdata;
    seed ^= std::hash<std::string>{}(tensor->name);
    std::mt19937 gen(seed);

    const bool is_norm = std::strstr(tensor->name, "norm") != nullptr;
    std::normal_distribution<float> dis(is_norm ? 1.0f : 0.0f, is_norm ? 0.02f : 0.08f);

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

static llama_model_ptr load_cpu_user_model(gguf_context * gctx, size_t seed) {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t devs[] = { cpu_dev, nullptr };

    llama_model_params mparams = llama_model_default_params();
    mparams.progress_callback = silent_progress;
    mparams.devices           = devs;

    size_t s = seed;
    return llama_model_ptr(llama_model_init_from_user(gctx, init_tensor_data, &s, mparams));
}

static llama_model_ptr make_qwen4exp_target(uint32_t n_layer, uint32_t n_embd, uint32_t n_vocab, size_t seed) {
    gguf_context_ptr gctx(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_QWEN4EXP, gctx.get());

    const uint32_t n_head = 2;
    const uint32_t hd     = n_embd / n_head;
    const uint32_t n_ff   = 128;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,          llm_arch_name(LLM_ARCH_QWEN4EXP));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                    n_vocab);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,               "no_vocab");
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,                uint32_t(128));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,              n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                   n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,           n_ff);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,          n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,       n_head);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,   1e-5f);
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,       uint32_t(2));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,        uint32_t(4));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK,     uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,     std::vector<uint32_t>(n_layer, 4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,  uint32_t(1));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,  hd);
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,       uint32_t(8));
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,       std::vector<uint32_t>({ hd / 4, hd / 4, hd / 4, hd / 4 }));
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,               uint32_t(4));
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,                n_embd);
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,                hd);
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,            n_head);
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,               uint32_t(2));
    ms.add_kv(LLM_KV_EXPERT_COUNT,                  uint32_t(2));
    ms.add_kv(LLM_KV_EXPERT_USED_COUNT,             uint32_t(1));
    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,    n_ff);
    ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff / 2);

    return load_cpu_user_model(gctx.get(), seed);
}

static llama_model_ptr make_dflash_drafter(
        uint32_t n_embd, uint32_t n_vocab, const std::vector<int32_t> & target_layers, size_t seed,
        const char * feature_source = nullptr) {
    gguf_context_ptr gctx(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_DFLASH, gctx.get());

    const uint32_t n_head = 2;
    const uint32_t n_ff   = 128;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,         llm_arch_name(LLM_ARCH_DFLASH));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                   n_vocab);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,              "no_vocab");
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,               uint32_t(128));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,             n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                  uint32_t(1));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,          n_ff);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,         n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,      n_head);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  1e-5f);
    ms.add_kv(LLM_KV_DFLASH_BLOCK_SIZE,            uint32_t(4));
    ms.add_kv(LLM_KV_TARGET_HIDDEN_SIZE,           n_embd);
    gguf_set_arr_data(
        gctx.get(),
        LLM_KV(LLM_ARCH_DFLASH)(LLM_KV_TARGET_LAYERS).c_str(),
        GGUF_TYPE_INT32,
        target_layers.data(),
        target_layers.size());

    if (feature_source) {
        gguf_set_val_str(gctx.get(), COMMON_DFLASH_TAP_SOURCE_KEY, feature_source);
    }

    return load_cpu_user_model(gctx.get(), seed);
}

static float max_abs_diff(const float * a, const float * b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

static std::vector<float> compute_hc_mean_from_res_hc(
        const std::vector<float> & res_hc, uint32_t n_embd, uint32_t hc, uint32_t n_tokens) {
    std::vector<float> mean((size_t) n_tokens * n_embd, 0.0f);
    for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t d = 0; d < n_embd; ++d) {
            float acc = 0.0f;
            for (uint32_t s = 0; s < hc; ++s) {
                acc += res_hc[(size_t) (t * hc + s) * n_embd + d];
            }
            mean[(size_t) t * n_embd + d] = acc / (float) hc;
        }
    }
    return mean;
}

// first "hc_mixed-<il>" per decode is the attention-side mix (the FFN mix reuses the name)
struct tap_capture {
    std::vector<float> mix[3];
    std::vector<float> res_hc[3];
    std::vector<int> stopharm_layers;
};

static bool tap_capture_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * cap = static_cast<tap_capture *>(user_data);
    std::vector<float> * dst = nullptr;
    for (int il = 0; il < 3; ++il) {
        if (ask && t->name == "l_out-" + std::to_string(il)) {
            CHECK(t->flags & GGML_TENSOR_FLAG_OUTPUT);
            cap->stopharm_layers.push_back(il);
        }
        if (t->name == "hc_mixed-" + std::to_string(il) && cap->mix[il].empty()) { dst = &cap->mix[il]; }
        if (t->name == "l_last-"   + std::to_string(il))                          { dst = &cap->res_hc[il]; }
    }
    if (ask) {
        return dst != nullptr;
    }
    if (dst) {
        dst->resize((size_t) ggml_nelements(t));
        ggml_backend_tensor_get(t, dst->data(), 0, ggml_nbytes(t));
    }
    return true;
}

static const uint32_t N_LAYER = 3, N_EMBD = 64, N_VOCAB = 64, HC = 4, N_TOK = 4;

struct run_result {
    bool ok = false;
    bool attn_mix = false;
    std::vector<float> tap[2]; // taps of layers 1, 2
    std::vector<float> mix[2];
    std::vector<float> mean[2];
    std::vector<float> logits;
};

static llama_context_params small_cparams() {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 128;
    cp.n_batch         = 32;
    cp.n_ubatch        = 32;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    return cp;
}

// init DFlash through common_speculative_init, decode on the target, read the taps
static run_result run(const char * gguf_source, const char * cli, const char * env,
        const std::vector<int32_t> & taps = { 1, 2 }) {
    run_result r;
    if (env) { setenv("LLAMA_DFLASH_TAP_SOURCE", env, 1); } else { unsetenv("LLAMA_DFLASH_TAP_SOURCE"); }

    llama_model_ptr model_tgt = make_qwen4exp_target(N_LAYER, N_EMBD, N_VOCAB, 1001u);
    llama_model_ptr model_dft = make_dflash_drafter(N_EMBD, N_VOCAB, taps, 2002u, gguf_source);
    if (!model_tgt || !model_dft) { return r; }

    tap_capture cap;
    llama_context_params cp_tgt = small_cparams();
    cp_tgt.cb_eval           = tap_capture_cb;
    cp_tgt.cb_eval_user_data = &cap;
    llama_context_ptr ctx_tgt(llama_init_from_model(model_tgt.get(), cp_tgt));
    if (!ctx_tgt) { return r; }
    llama_context_params cp_dft = small_cparams();
    cp_dft.ctx_other = ctx_tgt.get();
    llama_context_ptr ctx_dft(llama_init_from_model(model_dft.get(), cp_dft));
    if (!ctx_dft) { return r; }

    common_params_speculative sparams;
    sparams.types         = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH };
    sparams.draft.ctx_tgt = ctx_tgt.get();
    sparams.draft.ctx_dft = ctx_dft.get();
    sparams.draft.n_max   = 3;
    sparams.draft.n_min   = 1;
    if (cli) { sparams.draft.dflash_tap_source = cli; }

    common_speculative_ptr spec;
    try {
        spec.reset(common_speculative_init(sparams, 1));
    } catch (const std::exception & e) {
        printf("  init rejected: %s\n", e.what());
        return r;
    }
    if (!spec) { return r; }
    r.attn_mix = ctx_tgt->get_cparams().layer_inp_attn_mix;

    llama_batch batch = llama_batch_init(N_TOK, 0, 1);
    const llama_token tokens[N_TOK] = { 1, 9, 17, 31 };
    for (uint32_t i = 0; i < N_TOK; ++i) {
        common_batch_add(batch, tokens[i], (llama_pos) i, { 0 }, i + 1 == N_TOK);
    }
    const bool decoded = llama_decode(ctx_tgt.get(), batch) == 0 && common_speculative_process(spec.get(), batch);
    llama_batch_free(batch);
    if (!decoded) { return r; }

    for (int k = 0; k < 2; ++k) {
        const int il = k + 1;
        const float * p = llama_get_embeddings_layer_inp(ctx_tgt.get(), il);
        if (!p || cap.mix[il].size() != N_TOK*N_EMBD || cap.res_hc[il - 1].size() != N_TOK*HC*N_EMBD) { return r; }
        r.tap[k].assign(p, p + N_TOK*N_EMBD);
        r.mix[k]  = cap.mix[il];
        r.mean[k] = compute_hc_mean_from_res_hc(cap.res_hc[il - 1], N_EMBD, HC, N_TOK);
    }
    const float * logits = llama_get_logits_ith(ctx_tgt.get(), -1);
    r.logits.assign(logits, logits + N_VOCAB);
    r.ok = true;
    return r;
}

static void test_stopharm_tap() {
    auto model = make_qwen4exp_target(N_LAYER, N_EMBD, N_VOCAB, 1001u);
    REQUIRE(model);
    CHECK(llama_model_stopharm_tap_dim(model.get()) == HC*N_EMBD);
    tap_capture cap;
    auto cp = small_cparams();
    cp.cb_eval = tap_capture_cb;
    cp.cb_eval_user_data = &cap;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    REQUIRE(ctx);
    CHECK(llama_get_stopharm_tap_layer(ctx.get()) == -1);
    CHECK(!llama_set_stopharm_tap_layer(ctx.get(), N_LAYER));

    // The final layer gathers only the requested outputs. Earlier layers still have all four rows.
    std::vector<float> baseline;
    const struct { int layer; bool nextn; } cases[] = {
        { -1, false }, { 0, false }, { 2, false }, { -1, false }, { 2, true },
    };
    for (const auto & [il, nextn] : cases) {
        llama_set_embeddings_nextn(ctx.get(), nextn, false);
        cap = {};
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        REQUIRE(llama_set_stopharm_tap_layer(ctx.get(), il));
        CHECK(!llama_get_stopharm_tap_hidden(ctx.get(), -1));
        llama_batch batch = llama_batch_init(N_TOK, 0, 1);
        for (int i = 0; i < (int) N_TOK; ++i) {
            common_batch_add(batch, i + 1, i, { 0 }, i % 2 == 1);
        }
        const int ret = llama_decode(ctx.get(), batch);
        llama_batch_free(batch);
        REQUIRE(ret == 0);
        const float * logits = llama_get_logits(ctx.get());
        REQUIRE(logits);
        if (baseline.empty()) {
            baseline.assign(logits, logits + 2*N_VOCAB);
        }
        CHECK(cap.stopharm_layers == (il < 0 ? std::vector<int>{} : std::vector<int>{ il }));
        if (!nextn) {
            CHECK(std::memcmp(logits, baseline.data(), baseline.size()*sizeof(float)) == 0);
        }
        CHECK(!llama_get_stopharm_tap_hidden(ctx.get(), 0));
        if (il < 0) {
            CHECK(!llama_get_stopharm_tap_hidden(ctx.get(), -1));
            continue;
        }
        const bool gathered = !nextn && il == (int) N_LAYER - 1;
        if (!nextn) { REQUIRE(cap.res_hc[il].size() == (gathered ? 2 : N_TOK)*HC*N_EMBD); }
        for (int i = 0; i < 2; ++i) {
            const float * tap = llama_get_stopharm_tap_hidden(ctx.get(), 2*i + 1);
            REQUIRE(tap);
            CHECK(tap == llama_get_stopharm_tap_hidden(ctx.get(), i - 2));
            const float * ref = nextn ? llama_get_embeddings_nextn_ith(ctx.get(), 2*i + 1)
                                      : cap.res_hc[il].data() + (gathered ? i : 2*i + 1)*HC*N_EMBD;
            REQUIRE(ref);
            CHECK(std::memcmp(tap, ref, HC*N_EMBD*sizeof(float)) == 0);
        }
    }
}

static void test_taps() {
    printf("[test_taps]\n");
    const run_result def  = run(nullptr, nullptr, nullptr);
    const run_result mean = run(nullptr, "mean",  nullptr);
    const run_result mix  = run(nullptr, "attn_mix", nullptr);
    REQUIRE(def.ok && mean.ok && mix.ok);
    CHECK(!def.attn_mix && !mean.attn_mix && mix.attn_mix);
    for (int k = 0; k < 2; ++k) {
        const size_t n = def.tap[k].size();
        CHECK(std::memcmp(def.tap[k].data(), mean.tap[k].data(), n*sizeof(float)) == 0);
        CHECK(max_abs_diff(def.tap[k].data(), def.mean[k].data(), n) < 1e-5f);
        CHECK(std::memcmp(mix.tap[k].data(), mix.mix[k].data(), n*sizeof(float)) == 0);
        const float distinct = max_abs_diff(mix.tap[k].data(), def.tap[k].data(), n);
        printf("  il=%d |attn_mix - mean| = %.6f\n", k + 1, distinct);
        CHECK(distinct > 1e-3f);
    }
    // the tap choice must not perturb the target
    CHECK(std::memcmp(def.logits.data(), mix.logits.data(), def.logits.size()*sizeof(float)) == 0);
}

static void test_precedence() {
    printf("[test_precedence]\n");
    struct { const char * gguf; const char * cli; const char * env; bool want; } cases[] = {
        { "attn_mix", nullptr,    nullptr,    true  }, // GGUF over default
        { "mean",     nullptr,    nullptr,    false },
        { "attn_mix", "auto",     nullptr,    true  },
        { "attn_mix", "mean",     nullptr,    false }, // CLI over GGUF
        { "mean",     "attn_mix", nullptr,    true  },
        { "attn_mix", nullptr,    "mean",     false }, // env over GGUF
        { "mean",     nullptr,    "attn_mix", true  },
        { "mean",     "mean",     "attn_mix", false }, // CLI over env
        { "attn_mix", "auto",     "mean",     true  }, // explicit CLI auto defers to GGUF
        { "hc_mixed", nullptr,    nullptr,    true  }, // gufo-org GGUF alias
        { "post_next_hc_mix", nullptr, nullptr, true }, // PR #33695 alias
        { "attn_in_next", nullptr, nullptr,   true  }, // PR #33695 alias
        { "hc_mixed", "mean",     nullptr,    false }, // CLI overrides gufo-org alias
    };
    for (const auto & c : cases) {
        const run_result r = run(c.gguf, c.cli, c.env);
        CHECK(r.ok && r.attn_mix == c.want);
    }
}

static void test_rejects() {
    printf("[test_rejects]\n");
    CHECK(!run("bogus",    nullptr,    nullptr).ok);
    CHECK(!run(nullptr,    nullptr,    "bogus").ok);
    CHECK(!run("attn_mix", nullptr,    nullptr, { 1, (int32_t) N_LAYER }).ok); // undefined at n_layer
    unsetenv("LLAMA_DFLASH_TAP_SOURCE");
}

static void test_cli() {
    printf("[test_cli]\n");
    const auto parse = [](std::vector<std::string> args, const char * env, std::string & out) {
        if (env) { setenv("LLAMA_DFLASH_TAP_SOURCE", env, 1); } else { unsetenv("LLAMA_DFLASH_TAP_SOURCE"); }
        args.insert(args.begin(), "test");
        std::vector<char *> argv;
        for (auto & a : args) { argv.push_back(&a[0]); }
        common_params params;
        const bool ok = common_params_parse((int) argv.size(), argv.data(), params, LLAMA_EXAMPLE_SERVER);
        out = params.speculative.draft.dflash_tap_source;
        unsetenv("LLAMA_DFLASH_TAP_SOURCE");
        return ok;
    };
    std::string v;
    CHECK(parse({}, nullptr, v) && v.empty());
    CHECK(parse({ "--dflash-tap-source", "attn_mix" }, nullptr, v) && v == "attn_mix");
    CHECK(parse({}, "attn_mix", v) && v == "attn_mix");
    CHECK(parse({ "--dflash-tap-source", "mean" }, "attn_mix", v) && v == "mean");
    CHECK(!parse({ "--dflash-tap-source", "bogus" }, nullptr, v));
}

} // namespace

int main() {
    ggml_backend_load_all();
    llama_backend_init();

    test_stopharm_tap();
    test_taps();
    test_precedence();
    test_rejects();
    test_cli();

    llama_backend_free();

    if (g_failures > 0) {
        fprintf(stderr, "test-qwen4-dflash-tap-source: FAILED (%d failures)\n", g_failures);
        return 1;
    }
    printf("test-qwen4-dflash-tap-source: PASSED\n");
    return 0;
}
