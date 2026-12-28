// BF16-ACT contract: type_act defaults, --act-type CLI, ggml compute-type API, CPU-only F32 fallback.

#include "common.h"
#include "arg.h"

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

static llama_model_ptr load_cpu_user_model(gguf_context * gctx, size_t seed, llama_split_mode sm = LLAMA_SPLIT_MODE_LAYER) {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t devs[] = { cpu_dev, nullptr };

    llama_model_params mparams = llama_model_default_params();
    mparams.progress_callback = silent_progress;
    mparams.devices           = devs;
    mparams.split_mode        = sm;

    size_t s = seed;
    return llama_model_ptr(llama_model_init_from_user(gctx, init_tensor_data, &s, mparams));
}

static llama_model_ptr make_qwen4exp_target(uint32_t n_layer, uint32_t n_embd, uint32_t n_vocab, size_t seed,
        llama_split_mode sm = LLAMA_SPLIT_MODE_LAYER) {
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

    return load_cpu_user_model(gctx.get(), seed, sm);
}

static bool parse_args(std::vector<std::string> args, common_params & params) {
    args.insert(args.begin(), "test");
    std::vector<char *> argv;
    for (auto & a : args) { argv.push_back(&a[0]); }
    try {
        return common_params_parse((int) argv.size(), argv.data(), params, LLAMA_EXAMPLE_SERVER);
    } catch (const std::exception &) {
        return false;
    }
}

static void test_defaults_and_cli() {
    printf("[test_defaults_and_cli]\n");
    unsetenv("LLAMA_ARG_ACT_TYPE");
    CHECK(llama_context_default_params().type_act == GGML_TYPE_F32);
    CHECK(common_params{}.act_type == GGML_TYPE_F32); // common_params field is act_type
    common_params p0, p1, p2;
    CHECK(parse_args({ "--act-type", "f32" },  p0) && p0.act_type == GGML_TYPE_F32);
    CHECK(parse_args({ "--act-type", "bf16" }, p1) && p1.act_type == GGML_TYPE_BF16);
    CHECK(!parse_args({ "--act-type", "fp8" }, p2));
}

static void test_ggml_contract() {
    printf("[test_ggml_contract]\n");
    ggml_init_params ip = { 1 << 20, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    REQUIRE(ctx);
    CHECK(ggml_get_compute_type(ctx) == GGML_TYPE_F32);
    ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
    ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 3);
    ggml_tensor * ws  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8, 4, 2);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, 3);
    ggml_tensor * xb  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8, 1, 3);
    CHECK(ggml_mul_mat(ctx, w, x)->type == GGML_TYPE_F32);
    ggml_set_compute_type(ctx, GGML_TYPE_BF16);
    CHECK(ggml_get_compute_type(ctx) == GGML_TYPE_BF16);
    ggml_tensor * mm = ggml_mul_mat(ctx, w, x);
    CHECK(mm->type == GGML_TYPE_BF16);
    CHECK(ggml_mul_mat_id(ctx, ws, xb, ids)->type == GGML_TYPE_BF16);
    ggml_set_type(mm, GGML_TYPE_F32);
    CHECK(mm->type == GGML_TYPE_F32);
    ggml_free(ctx);
}

static std::vector<float> decode_logits(llama_model * model, ggml_type act, bool cb, bool offload_kqv) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 128; cp.n_batch = 32; cp.n_ubatch = 32; cp.n_threads = 2; cp.n_threads_batch = 2;
    cp.type_act = act;
    cp.offload_kqv = offload_kqv;
    if (cb) {
        cp.cb_eval = [](struct ggml_tensor *, bool ask, void *) { return !ask; };
    }
    llama_context_ptr ctx(llama_init_from_model(model, cp));
    if (!ctx) { return {}; }
    llama_batch batch = llama_batch_init(4, 0, 1);
    const llama_token tokens[4] = { 1, 9, 17, 31 };
    for (int i = 0; i < 4; ++i) { common_batch_add(batch, tokens[i], i, { 0 }, i == 3); }
    const int rc = llama_decode(ctx.get(), batch);
    llama_batch_free(batch);
    if (rc != 0) { return {}; }
    const float * l = llama_get_logits_ith(ctx.get(), -1);
    return std::vector<float>(l, l + 64);
}

static void test_cpu_fallback() {
    printf("[test_cpu_fallback]\n");
    llama_model_ptr model = make_qwen4exp_target(3, 64, 64, 1001u, LLAMA_SPLIT_MODE_LAYER);
    REQUIRE(model);
    for (int variant = 0; variant < 3; ++variant) { // plain CPU, eval callback, host-resident KV (offload_kqv=false)
        const bool cb          = variant == 1;
        const bool offload_kqv = variant != 2;
        const auto ref = decode_logits(model.get(), GGML_TYPE_F32,  cb, offload_kqv);
        const auto bf  = decode_logits(model.get(), GGML_TYPE_BF16, cb, offload_kqv);
        REQUIRE(ref.size() == 64 && bf.size() == 64);
        bool finite = true;
        for (float v : bf) { finite = finite && std::isfinite(v); }
        CHECK(finite);
        CHECK(std::memcmp(ref.data(), bf.data(), 64 * sizeof(float)) == 0);
    }
}

} // namespace

int main() {
    ggml_backend_load_all();
    llama_backend_init();

    test_defaults_and_cli();
    test_ggml_contract();
    test_cpu_fallback();

    llama_backend_free();

    if (g_failures > 0) {
        fprintf(stderr, "test-bf16-act-contract: FAILED (%d failures)\n", g_failures);
        return 1;
    }
    printf("test-bf16-act-contract: PASSED\n");
    return 0;
}
