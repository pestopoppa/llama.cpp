// Unit test for C26-ABI-BUG-3: DFlash/DSpark target_layer_id == n_layer_tgt routing on
// 4-stream hyper-connection (HC) targets vs 1-stream non-HC targets.
//
// Multi-stream HC targets (deepseek4, deepseek41, qwen4exp) have n_embd_out == hc * n_embd != n_embd:
//   - res->t_h_nextn exports full [n_embd, hc, nt] streams (stride hc * n_embd per token)
//   - res->t_layer_inp[n_layer] exports the 1-stream HC mean [n_embd, nt] (stride n_embd)
//
// Verifies all three routing sites in common/speculative.cpp (1539-1542, 1660-1662, 1766-1768):
//   (1) HC target (qwen4exp, hc=4, n_layer=2) + plain DFlash tapping [1, 2]:
//       routes il==2 to embeddings_layer_inp[2] (NOT embeddings_nextn), and feeds exact 1-stream
//       HC means of res_hc for every token into the drafter encoder.
//   (2) HC target (qwen4exp, hc=4, n_layer=2) + DSpark41 batched multi-slot (n_seq=2, kv_unified=true)
//       tapping [1, 2]: hits common/speculative.cpp:1660-1662 and feeds exact 1-stream HC means
//       across both sequences into inp_main_hidden.
//   (3) 1-stream non-HC target (laguna, n_embd_out==n_embd, n_layer=2) + plain DFlash tapping [1, 2]:
//       continues routing il==2 to embeddings_nextn (since laguna does not populate t_layer_inp[n_layer]).

#include "common.h"
#include "speculative.h"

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

static llama_model_ptr make_laguna_target(uint32_t n_layer, uint32_t n_embd, uint32_t n_vocab, size_t seed) {
    gguf_context_ptr gctx(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_LAGUNA, gctx.get());

    const uint32_t n_head = 2;
    const uint32_t hd     = n_embd / n_head;
    const uint32_t n_ff   = 128;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,          llm_arch_name(LLM_ARCH_LAGUNA));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                    n_vocab);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,               "no_vocab");
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,                uint32_t(128));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,              n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                   n_layer);
    ms.add_kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT,     uint32_t(1));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,           n_ff);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,          n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,       n_head);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,   1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,      uint32_t(16));
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, uint32_t(2));
    ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,            10000.0f);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT_SWA,      hd);
    ms.add_kv(LLM_KV_EXPERT_COUNT,                  uint32_t(2));
    ms.add_kv(LLM_KV_EXPERT_USED_COUNT,             uint32_t(1));
    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,    n_ff);
    ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT,           uint32_t(1));
    ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff / 2);

    return load_cpu_user_model(gctx.get(), seed);
}

static llama_model_ptr make_dflash_drafter(
        uint32_t n_embd, uint32_t n_vocab, const std::vector<int32_t> & target_layers, size_t seed) {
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

    return load_cpu_user_model(gctx.get(), seed);
}

static llama_model_ptr make_dspark41_drafter(
        uint32_t n_embd, uint32_t n_vocab, const std::vector<int32_t> & target_layers, size_t seed) {
    gguf_context_ptr gctx(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_DEEPSEEK41_DSPARK, gctx.get());

    const uint32_t n_layer   = 1;
    const uint32_t n_head    = 2;
    const uint32_t head_dim  = 64;
    const uint32_t rope_dim  = 32;
    const uint32_t hc_mult   = 4;
    const uint32_t markov_r  = 16;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,               llm_arch_name(LLM_ARCH_DEEPSEEK41_DSPARK));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                         n_vocab);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,                    "no_vocab");
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,                     uint32_t(128));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,                   n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                        n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,                uint32_t(64));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,               n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,            uint32_t(1));
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,               head_dim);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,             head_dim);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,               rope_dim);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,        1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,              uint32_t(32));
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,           uint32_t(16));
    ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,          std::vector<uint32_t>(n_layer, 0));
    ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,       uint32_t(1));
    ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,         uint32_t(32));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,             hc_mult);
    ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(4));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,           1e-5f);
    ms.add_kv(LLM_KV_EXPERT_COUNT,                       uint32_t(2));
    ms.add_kv(LLM_KV_EXPERT_USED_COUNT,                  uint32_t(1));
    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,         uint32_t(32));
    ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT,                uint32_t(1));
    ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,               1.0f);
    ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                false);
    ms.add_kv(LLM_KV_EXPERT_GATING_FUNC,                 "sqrtsoftplus");
    ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                   std::vector<float>(n_layer, 7.0f));
    ms.add_kv(LLM_KV_DSPARK_BLOCK_SIZE,                  uint32_t(4));
    ms.add_kv(LLM_KV_DSPARK_NOISE_TOKEN_ID,              uint32_t(0));
    gguf_set_arr_data(
        gctx.get(),
        LLM_KV(LLM_ARCH_DEEPSEEK41_DSPARK)(LLM_KV_DSPARK_TARGET_LAYER_IDS).c_str(),
        GGUF_TYPE_INT32,
        target_layers.data(),
        target_layers.size());

    // Build a minimal 1-layer deepseek41-dspark GGUF in a tmpfile so ml.get_tensor_meta()
    // sees blk.0.dspark_main_proj.weight and dspark_markov_embd.weight.
    FILE * f = std::tmpfile();
    if (!f) {
        return nullptr;
    }

    ggml_init_params gparams = { 8u * 1024u * 1024u, nullptr, false };
    ggml_context_ptr tctx(ggml_init(gparams));
    if (!tctx) {
        std::fclose(f);
        return nullptr;
    }

    std::mt19937 rng((uint32_t) seed);
    std::normal_distribution<float> dis_w(0.0f, 0.08f);
    std::normal_distribution<float> dis_n(1.0f, 0.02f);

    auto add_tensor_nd = [&](const std::string & name, const std::vector<int64_t> & ne) {
        ggml_tensor * t = nullptr;
        if (ne.size() == 1) {
            t = ggml_new_tensor_1d(tctx.get(), GGML_TYPE_F32, ne[0]);
        } else if (ne.size() == 2) {
            t = ggml_new_tensor_2d(tctx.get(), GGML_TYPE_F32, ne[0], ne[1]);
        } else {
            t = ggml_new_tensor_3d(tctx.get(), GGML_TYPE_F32, ne[0], ne[1], ne[2]);
        }
        ggml_set_name(t, name.c_str());
        const bool is_norm = name.find("norm") != std::string::npos;
        float * data = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) {
            data[i] = is_norm ? dis_n(rng) : dis_w(rng);
        }
        gguf_add_tensor(gctx.get(), t);
    };

    const LLM_TN tn(LLM_ARCH_DEEPSEEK41_DSPARK);
    const int64_t ne_embd    = (int64_t) n_embd;
    const int64_t ne_vocab   = (int64_t) n_vocab;
    const int64_t ne_enc     = (int64_t) target_layers.size() * ne_embd;
    const int64_t ne_hc      = (int64_t) hc_mult;
    const int64_t ne_hc_dim  = ne_hc * ne_embd;
    const int64_t ne_hc_mix  = (2 + ne_hc) * ne_hc;
    const int64_t ne_qlora   = 32;
    const int64_t ne_olora   = 32;
    const int64_t ne_hd      = (int64_t) head_dim;
    const int64_t ne_nh      = (int64_t) n_head;
    const int64_t ne_ff_exp  = 32;
    const int64_t ne_exp     = 2;
    const int64_t ne_markov  = (int64_t) markov_r;

    add_tensor_nd(tn(LLM_TENSOR_TOKEN_EMBD,              "weight").str(),    { ne_embd, ne_vocab });
    add_tensor_nd(tn(LLM_TENSOR_OUTPUT,                  "weight").str(),    { ne_embd, ne_vocab });
    add_tensor_nd(tn(LLM_TENSOR_OUTPUT_NORM,             "weight").str(),    { ne_embd });
    add_tensor_nd(tn(LLM_TENSOR_DSPARK_MAIN_PROJ,        "weight", 0).str(), { ne_enc, ne_embd });
    add_tensor_nd(tn(LLM_TENSOR_DSPARK_MAIN_NORM,        "weight", 0).str(), { ne_embd });
    add_tensor_nd(tn(LLM_TENSOR_DSPARK_MARKOV_EMBD,      "weight").str(),    { ne_markov, ne_vocab });
    add_tensor_nd(tn(LLM_TENSOR_DSPARK_MARKOV_HEAD,      "weight").str(),    { ne_markov, ne_vocab });
    add_tensor_nd(tn(LLM_TENSOR_DSPARK_CONFIDENCE_PROJ,  "weight").str(),    { ne_embd + ne_markov });

    for (int il = 0; il < (int) n_layer; ++il) {
        add_tensor_nd(tn(LLM_TENSOR_ATTN_NORM,       "weight", il).str(), { ne_embd });
        add_tensor_nd(tn(LLM_TENSOR_ATTN_SINKS,      "weight", il).str(), { ne_nh });
        add_tensor_nd(tn(LLM_TENSOR_ATTN_Q_A,        "weight", il).str(), { ne_embd, ne_qlora });
        add_tensor_nd(tn(LLM_TENSOR_ATTN_Q_A_NORM,   "weight", il).str(), { ne_qlora });
        add_tensor_nd(tn(LLM_TENSOR_ATTN_Q_B,        "weight", il).str(), { ne_qlora, ne_nh * ne_hd });
        add_tensor_nd(tn(LLM_TENSOR_ATTN_KV,         "weight", il).str(), { ne_embd, ne_hd });
        add_tensor_nd(tn(LLM_TENSOR_ATTN_KV_NORM,    "weight", il).str(), { ne_hd });
        add_tensor_nd(tn(LLM_TENSOR_ATTN_OUT_A,      "weight", il).str(), { ne_nh * ne_hd, ne_olora, 1 });
        add_tensor_nd(tn(LLM_TENSOR_ATTN_OUT_B,      "weight", il).str(), { ne_olora, ne_embd });
        add_tensor_nd(tn(LLM_TENSOR_HC_ATTN_FN,      "weight", il).str(), { ne_hc_dim, ne_hc_mix });
        add_tensor_nd(tn(LLM_TENSOR_HC_ATTN_BASE,    "weight", il).str(), { ne_hc_mix });
        add_tensor_nd(tn(LLM_TENSOR_HC_ATTN_SCALE,   "weight", il).str(), { 3 });
        add_tensor_nd(tn(LLM_TENSOR_HC_FFN_FN,       "weight", il).str(), { ne_hc_dim, ne_hc_mix });
        add_tensor_nd(tn(LLM_TENSOR_HC_FFN_BASE,     "weight", il).str(), { ne_hc_mix });
        add_tensor_nd(tn(LLM_TENSOR_HC_FFN_SCALE,    "weight", il).str(), { 3 });
        add_tensor_nd(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", il).str(), { ne_embd, ne_exp });
        add_tensor_nd(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   il).str(), { ne_exp });
        add_tensor_nd(tn(LLM_TENSOR_FFN_NORM,        "weight", il).str(), { ne_embd });
        add_tensor_nd(tn(LLM_TENSOR_FFN_GATE_EXPS,   "weight", il).str(), { ne_embd, ne_ff_exp, ne_exp });
        add_tensor_nd(tn(LLM_TENSOR_FFN_DOWN_EXPS,   "weight", il).str(), { ne_ff_exp, ne_embd, ne_exp });
        add_tensor_nd(tn(LLM_TENSOR_FFN_UP_EXPS,     "weight", il).str(), { ne_embd, ne_ff_exp, ne_exp });
        add_tensor_nd(tn(LLM_TENSOR_FFN_GATE_SHEXP,  "weight", il).str(), { ne_embd, ne_ff_exp });
        add_tensor_nd(tn(LLM_TENSOR_FFN_DOWN_SHEXP,  "weight", il).str(), { ne_ff_exp, ne_embd });
        add_tensor_nd(tn(LLM_TENSOR_FFN_UP_SHEXP,    "weight", il).str(), { ne_embd, ne_ff_exp });
    }

    if (!gguf_write_to_file_ptr(gctx.get(), f, false)) {
        std::fclose(f);
        return nullptr;
    }
    std::fflush(f);
    std::rewind(f);

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t devs[] = { cpu_dev, nullptr };

    llama_model_params mparams = llama_model_default_params();
    mparams.progress_callback = silent_progress;
    mparams.use_mmap          = false;
    mparams.devices           = devs;

    llama_model_ptr model(llama_model_load_from_file_ptr(f, mparams));
    std::fclose(f);
    return model;
}

struct named_capture {
    std::string target_name;
    std::string alt_name;
    int capture_src_idx = -1; // -1: capture t itself; >=0: capture t->src[capture_src_idx]
    std::vector<float> data;
    int64_t ne[4] = { 0, 0, 0, 0 };
    int count = 0;

    explicit named_capture(const char * name, const char * alt = "", int src_idx = -1)
        : target_name(name), alt_name(alt), capture_src_idx(src_idx) {}
};

static bool named_capture_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * cap = static_cast<named_capture *>(user_data);
    const bool match = (cap->target_name == t->name) || (!cap->alt_name.empty() && cap->alt_name == t->name);
    if (!match) {
        return false;
    }
    if (ask) {
        return true;
    }
    struct ggml_tensor * src = t;
    if (cap->capture_src_idx >= 0) {
        if (src->op == GGML_OP_MUL && src->src[0] && src->src[0]->op == GGML_OP_MUL_MAT) {
            src = src->src[0];
        }
        src = src->src[cap->capture_src_idx];
    }
    if (!src || src->type != GGML_TYPE_F32) {
        return true;
    }
    cap->data.resize((size_t) ggml_nelements(src));
    ggml_backend_tensor_get(src, cap->data.data(), 0, ggml_nbytes(src));
    for (int d = 0; d < 4; ++d) {
        cap->ne[d] = src->ne[d];
    }
    cap->count++;
    return true;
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

// (1) 4-stream HC target (qwen4exp) + plain DFlash tapping [1, n_layer_tgt=2]
//     Exercises common/speculative.cpp:1539-1542 and 1766-1768.
static void test_hc_target_dflash_last_layer() {
    printf("[test_hc_target_dflash_last_layer]\n");

    const uint32_t n_layer = 2;
    const uint32_t n_embd  = 64;
    const uint32_t n_vocab = 64;
    const uint32_t hc      = 4;

    llama_model_ptr model_tgt = make_qwen4exp_target(n_layer, n_embd, n_vocab, 1001u);
    llama_model_ptr model_dft = make_dflash_drafter(n_embd, n_vocab, { 1, (int32_t) n_layer }, 2002u);
    REQUIRE(model_tgt != nullptr && model_dft != nullptr);
    REQUIRE(llama_model_n_embd(model_tgt.get()) == (int32_t) n_embd);
    REQUIRE(llama_model_n_embd_out(model_tgt.get()) == (int32_t) (hc * n_embd));

    named_capture cap_tgt("l_last-1", "h_nextn");
    named_capture cap_dft("fc_out", "", 1);

    llama_context_params cp_tgt = llama_context_default_params();
    cp_tgt.n_ctx             = 128;
    cp_tgt.n_batch           = 32;
    cp_tgt.n_ubatch          = 32;
    cp_tgt.n_threads         = 2;
    cp_tgt.n_threads_batch   = 2;
    cp_tgt.cb_eval           = named_capture_cb;
    cp_tgt.cb_eval_user_data = &cap_tgt;

    llama_context_params cp_dft = llama_context_default_params();
    cp_dft.n_ctx             = 128;
    cp_dft.n_batch           = 32;
    cp_dft.n_ubatch          = 32;
    cp_dft.n_threads         = 2;
    cp_dft.n_threads_batch   = 2;
    cp_dft.cb_eval           = named_capture_cb;
    cp_dft.cb_eval_user_data = &cap_dft;

    llama_context_ptr ctx_tgt(llama_init_from_model(model_tgt.get(), cp_tgt));
    REQUIRE(ctx_tgt != nullptr);
    cp_dft.ctx_other = ctx_tgt.get();
    llama_context_ptr ctx_dft(llama_init_from_model(model_dft.get(), cp_dft));
    REQUIRE(ctx_dft != nullptr);

    common_params_speculative sparams;
    sparams.types         = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH };
    sparams.draft.ctx_tgt = ctx_tgt.get();
    sparams.draft.ctx_dft = ctx_dft.get();
    sparams.draft.n_max   = 3;
    sparams.draft.n_min   = 1;

    common_speculative_ptr spec(common_speculative_init(sparams, /*n_seq=*/1));
    REQUIRE(spec != nullptr);

    // Routing assertion at common/speculative.cpp:1539-1542
    const auto & tgt_cp = ctx_tgt->get_cparams();
    printf("  qwen4exp init routing: layer_inp[1]=%d layer_inp[2]=%d embeddings_nextn=%d\n",
            (int) tgt_cp.embeddings_layer_inp[1],
            (int) tgt_cp.embeddings_layer_inp[2],
            (int) tgt_cp.embeddings_nextn);
    CHECK(tgt_cp.embeddings_layer_inp[1]);
    CHECK(tgt_cp.embeddings_layer_inp[2]);
    CHECK(!tgt_cp.embeddings_nextn);

    // Decode 4 distinct tokens on ctx_tgt and process through DFlash
    const std::vector<llama_token> tokens = { 1, 9, 17, 31 };
    const uint32_t n_tok = (uint32_t) tokens.size();

    llama_batch batch = llama_batch_init((int32_t) n_tok, 0, 1);
    for (uint32_t i = 0; i < n_tok; ++i) {
        common_batch_add(batch, tokens[i], (llama_pos) i, { 0 }, i + 1 == n_tok);
    }

    REQUIRE(llama_decode(ctx_tgt.get(), batch) == 0);
    REQUIRE(cap_tgt.count > 0 && cap_tgt.data.size() == (size_t) n_tok * hc * n_embd);

    const std::vector<float> ref_mean = compute_hc_mean_from_res_hc(cap_tgt.data, n_embd, hc, n_tok);

    // Non-vacuity check: verify stream 1 of token 0 differs meaningfully from token 1's HC mean
    const float raw_vs_mean = max_abs_diff(cap_tgt.data.data() + n_embd, ref_mean.data() + n_embd, n_embd);
    CHECK(raw_vs_mean > 1e-3f);

    REQUIRE(common_speculative_process(spec.get(), batch));
    llama_batch_free(batch);

    REQUIRE(cap_dft.count > 0 && cap_dft.data.size() == (size_t) n_tok * 2 * n_embd);

    const float * tap1 = llama_get_embeddings_layer_inp(ctx_tgt.get(), 1);
    REQUIRE(tap1 != nullptr);

    float worst_slice0 = 0.0f;
    float worst_slice1 = 0.0f;
    for (uint32_t i = 0; i < n_tok; ++i) {
        const float * row_enc = cap_dft.data.data() + (size_t) i * 2 * n_embd;
        worst_slice0 = std::max(worst_slice0, max_abs_diff(row_enc,          tap1 + (size_t) i * n_embd,            n_embd));
        worst_slice1 = std::max(worst_slice1, max_abs_diff(row_enc + n_embd, ref_mean.data() + (size_t) i * n_embd, n_embd));
    }
    printf("  qwen4exp DFlash process(): worst_slice0(il=1)=%.6f worst_slice1(il=2 vs HC mean)=%.6f (non-vacuity=%.6f)\n",
            worst_slice0, worst_slice1, raw_vs_mean);
    CHECK(worst_slice0 == 0.0f);
    CHECK(worst_slice1 < 1e-5f);
}

// (2) 4-stream HC target (qwen4exp) + DSpark41 batched multi-slot (n_seq=2, kv_unified=true)
//     tapping [1, n_layer_tgt=2]. Exercises common/speculative.cpp:1539-1542 and 1660-1662.
static void test_hc_target_dspark41_batched_last_layer() {
    printf("[test_hc_target_dspark41_batched_last_layer]\n");

    const uint32_t n_layer = 2;
    const uint32_t n_embd  = 64;
    const uint32_t n_vocab = 64;
    const uint32_t hc      = 4;
    const uint32_t n_seq   = 2;

    llama_model_ptr model_tgt = make_qwen4exp_target(n_layer, n_embd, n_vocab, 3003u);
    llama_model_ptr model_dft = make_dspark41_drafter(n_embd, n_vocab, { 1, (int32_t) n_layer }, 4004u);
    REQUIRE(model_tgt != nullptr && model_dft != nullptr);
    REQUIRE(llama_model_dspark_is_v41(model_dft.get()));

    named_capture cap_tgt("l_last-1", "h_nextn");
    named_capture cap_dft("dspark_main_proj", "", 1);

    llama_context_params cp_tgt = llama_context_default_params();
    cp_tgt.n_ctx             = 128;
    cp_tgt.n_batch           = 32;
    cp_tgt.n_ubatch          = 32;
    cp_tgt.n_seq_max         = n_seq;
    cp_tgt.kv_unified        = true;
    cp_tgt.n_threads         = 2;
    cp_tgt.n_threads_batch   = 2;
    cp_tgt.cb_eval           = named_capture_cb;
    cp_tgt.cb_eval_user_data = &cap_tgt;

    llama_context_params cp_dft = llama_context_default_params();
    cp_dft.n_ctx             = 128;
    cp_dft.n_batch           = 32;
    cp_dft.n_ubatch          = 32;
    cp_dft.n_seq_max         = n_seq;
    cp_dft.kv_unified        = true;
    cp_dft.n_threads         = 2;
    cp_dft.n_threads_batch   = 2;
    cp_dft.cb_eval           = named_capture_cb;
    cp_dft.cb_eval_user_data = &cap_dft;

    llama_context_ptr ctx_tgt(llama_init_from_model(model_tgt.get(), cp_tgt));
    REQUIRE(ctx_tgt != nullptr);
    cp_dft.ctx_other = ctx_tgt.get();
    llama_context_ptr ctx_dft(llama_init_from_model(model_dft.get(), cp_dft));
    REQUIRE(ctx_dft != nullptr);

    common_params_speculative sparams;
    sparams.types         = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK };
    sparams.draft.ctx_tgt = ctx_tgt.get();
    sparams.draft.ctx_dft = ctx_dft.get();
    sparams.draft.n_max   = 4;
    sparams.draft.n_min   = 1;

    common_speculative_ptr spec(common_speculative_init(sparams, n_seq));
    REQUIRE(spec != nullptr);

    const auto & tgt_cp = ctx_tgt->get_cparams();
    CHECK(tgt_cp.embeddings_layer_inp[1]);
    CHECK(tgt_cp.embeddings_layer_inp[2]);
    CHECK(!tgt_cp.embeddings_nextn);

    // 2 sequences x 2 tokens = 4 rows in one unified batch -> hits batched DSpark41 path at speculative.cpp:1646
    llama_batch batch = llama_batch_init(4, 0, n_seq);
    common_batch_add(batch, 2,  0, { 0 }, false);
    common_batch_add(batch, 7,  1, { 0 }, true);
    common_batch_add(batch, 13, 0, { 1 }, false);
    common_batch_add(batch, 29, 1, { 1 }, true);

    REQUIRE(llama_decode(ctx_tgt.get(), batch) == 0);
    REQUIRE(cap_tgt.count > 0 && cap_tgt.data.size() == (size_t) 4 * hc * n_embd);

    const std::vector<float> ref_mean = compute_hc_mean_from_res_hc(cap_tgt.data, n_embd, hc, 4);

    REQUIRE(common_speculative_process(spec.get(), batch));
    llama_batch_free(batch);

    REQUIRE(cap_dft.count > 0 && cap_dft.data.size() == (size_t) 4 * 2 * n_embd);

    float worst_slice1 = 0.0f;
    for (uint32_t i = 0; i < 4; ++i) {
        const float * row_enc = cap_dft.data.data() + (size_t) i * 2 * n_embd;
        worst_slice1 = std::max(worst_slice1, max_abs_diff(row_enc + n_embd, ref_mean.data() + (size_t) i * n_embd, n_embd));
    }
    printf("  qwen4exp DSpark41 batched process(): worst_slice1(il=2 vs HC mean)=%.6f\n", worst_slice1);
    CHECK(worst_slice1 < 1e-5f);
}

// (3) 1-stream non-HC target (laguna, n_embd_out == n_embd) + plain DFlash tapping [1, n_layer_tgt=2]
//     Non-regression: Laguna exports final block output via t_h_nextn, NOT t_layer_inp[n_layer].
static void test_non_hc_laguna_dflash_last_layer() {
    printf("[test_non_hc_laguna_dflash_last_layer]\n");

    const uint32_t n_layer = 2;
    const uint32_t n_embd  = 64;
    const uint32_t n_vocab = 64;

    llama_model_ptr model_tgt = make_laguna_target(n_layer, n_embd, n_vocab, 5005u);
    llama_model_ptr model_dft = make_dflash_drafter(n_embd, n_vocab, { 1, (int32_t) n_layer }, 6006u);
    REQUIRE(model_tgt != nullptr && model_dft != nullptr);
    REQUIRE(llama_model_n_embd(model_tgt.get()) == llama_model_n_embd_out(model_tgt.get()));

    named_capture cap_dft("fc_out", "", 1);

    llama_context_params cp_tgt = llama_context_default_params();
    cp_tgt.n_ctx           = 128;
    cp_tgt.n_batch         = 32;
    cp_tgt.n_ubatch        = 32;
    cp_tgt.n_threads       = 2;
    cp_tgt.n_threads_batch = 2;

    llama_context_params cp_dft = llama_context_default_params();
    cp_dft.n_ctx             = 128;
    cp_dft.n_batch           = 32;
    cp_dft.n_ubatch          = 32;
    cp_dft.n_threads         = 2;
    cp_dft.n_threads_batch   = 2;
    cp_dft.cb_eval           = named_capture_cb;
    cp_dft.cb_eval_user_data = &cap_dft;

    llama_context_ptr ctx_tgt(llama_init_from_model(model_tgt.get(), cp_tgt));
    REQUIRE(ctx_tgt != nullptr);
    cp_dft.ctx_other = ctx_tgt.get();
    llama_context_ptr ctx_dft(llama_init_from_model(model_dft.get(), cp_dft));
    REQUIRE(ctx_dft != nullptr);

    common_params_speculative sparams;
    sparams.types         = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH };
    sparams.draft.ctx_tgt = ctx_tgt.get();
    sparams.draft.ctx_dft = ctx_dft.get();
    sparams.draft.n_max   = 3;
    sparams.draft.n_min   = 1;

    common_speculative_ptr spec(common_speculative_init(sparams, /*n_seq=*/1));
    REQUIRE(spec != nullptr);

    const auto & tgt_cp = ctx_tgt->get_cparams();
    printf("  laguna init routing: layer_inp[1]=%d layer_inp[2]=%d embeddings_nextn=%d\n",
            (int) tgt_cp.embeddings_layer_inp[1],
            (int) tgt_cp.embeddings_layer_inp[2],
            (int) tgt_cp.embeddings_nextn);
    CHECK(tgt_cp.embeddings_layer_inp[1]);
    CHECK(!tgt_cp.embeddings_layer_inp[2]);
    CHECK(tgt_cp.embeddings_nextn);

    const std::vector<llama_token> tokens = { 3, 11, 19, 27 };
    const uint32_t n_tok = (uint32_t) tokens.size();
    llama_batch batch = llama_batch_init((int32_t) n_tok, 0, 1);
    for (uint32_t i = 0; i < n_tok; ++i) {
        common_batch_add(batch, tokens[i], (llama_pos) i, { 0 }, i + 1 == n_tok);
    }

    REQUIRE(llama_decode(ctx_tgt.get(), batch) == 0);
    REQUIRE(common_speculative_process(spec.get(), batch));
    llama_batch_free(batch);

    REQUIRE(cap_dft.count > 0 && cap_dft.data.size() == (size_t) n_tok * 2 * n_embd);

    const float * nextn = llama_get_embeddings_nextn(ctx_tgt.get());
    REQUIRE(nextn != nullptr);
    float worst_slice1 = 0.0f;
    for (uint32_t i = 0; i < n_tok; ++i) {
        const float * row_enc = cap_dft.data.data() + (size_t) i * 2 * n_embd;
        worst_slice1 = std::max(worst_slice1, max_abs_diff(row_enc + n_embd, nextn + (size_t) i * n_embd, n_embd));
    }
    printf("  laguna DFlash process(): worst_slice1(il=2 vs nextn)=%.6f\n", worst_slice1);
    CHECK(worst_slice1 == 0.0f);
}

} // namespace

int main() {
    ggml_backend_load_all();
    llama_backend_init();

    test_hc_target_dflash_last_layer();
    test_hc_target_dspark41_batched_last_layer();
    test_non_hc_laguna_dflash_last_layer();

    llama_backend_free();

    if (g_failures > 0) {
        fprintf(stderr, "test-dflash-hc-last-layer: FAILED (%d failures)\n", g_failures);
        return 1;
    }

    printf("test-dflash-hc-last-layer: PASSED\n");
    return 0;
}
