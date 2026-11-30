// Unit tests for Inkling-2 canonical merged PR #32217 1,092-tensor schema:
//   (a) PR #32187 1,260-tensor GGUF legacy tensors are rejected fail-closed with the expected diagnostic;
//       canonical #32217 GGUF loads cleanly with tokenizer_pre="inkling2" (BOS=NULL) and decodes finite logits.
//   (b) Stale log_scaling_n_floor=128000 is rejected fail-closed by default (citing 1df2d97d45) and accepted
//       with an explicit warning only when LLAMA_INKLING2_ALLOW_STALE_FLOOR is set to a non-zero value.
//   (c) llama-quant F32 exclusion protects all 6 critical Inkling-2 tensor patterns:
//       _conv.weight, _conv_proj.weight, _clip.weight, _res_query.weight, attn_rel_bias.weight, attn_sink_proj.weight.
//   (d) SWA-wrap GET_ROWS gather sizing (69437b7): get_n_kv_pos_gather() stays <2% above baseline when the SWA ring
//       wraps (vs linear cell-span get_n_kv() blowup), gather index/mask/rel_pos buffers are exact, and end-to-end
//       CPU Inkling-2 decode past SWA ring wrap produces finite logits with <2% compute-buffer growth.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"

#include "llama-arch.h"
#include "llama-batch.h"
#include "llama-ext.h"
#include "llama-kv-cache.h"
#include "llama-model.h"
#include "llama-model-saver.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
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

struct log_capture {
    std::string messages;
    std::string warnings;
    std::string errors;

    void clear() {
        messages.clear();
        warnings.clear();
        errors.clear();
    }
};

static void capture_log_cb(enum ggml_log_level level, const char * text, void * user_data) {
    if (text == nullptr || user_data == nullptr) {
        return;
    }
    auto * cap = static_cast<log_capture *>(user_data);
    cap->messages += text;
    if (level == GGML_LOG_LEVEL_WARN) {
        cap->warnings += text;
    } else if (level == GGML_LOG_LEVEL_ERROR) {
        cap->errors += text;
    }
}

struct env_guard {
    std::string name;
    bool had_prev = false;
    std::string prev;

    explicit env_guard(const char * var) : name(var) {
        const char * cur = std::getenv(name.c_str());
        if (cur != nullptr) {
            had_prev = true;
            prev = cur;
        }
    }

    void set(const char * val) const {
#ifdef _WIN32
        _putenv_s(name.c_str(), val);
#else
        setenv(name.c_str(), val, 1);
#endif
    }

    void unset() const {
#ifdef _WIN32
        _putenv_s(name.c_str(), "");
#else
        unsetenv(name.c_str());
#endif
    }

    ~env_guard() {
        if (had_prev) {
            set(prev.c_str());
        } else {
            unset();
        }
    }
};

struct file_closer {
    void operator()(FILE * f) const {
        if (f != nullptr) {
            std::fclose(f);
        }
    }
};

using unique_file = std::unique_ptr<FILE, file_closer>;

struct inkling2_synth_cfg {
    uint32_t n_layer             = 2;    // layer 0 = SWA, layer 1 = full
    uint32_t n_embd              = 128;
    uint32_t n_head              = 4;
    uint32_t n_head_kv           = 2;
    uint32_t n_relative          = 4;
    uint32_t n_relative_extent   = 16;
    uint32_t n_swa               = 8;
    uint32_t n_shortconv_l_cache = 4;
    uint32_t attn_res_block_size = 1;
    uint32_t n_expert            = 4;
    uint32_t n_expert_used       = 2;
    uint32_t n_ff_exp            = 32;
    uint32_t n_vocab_unpadded    = 64;
    uint32_t n_vocab_padded      = 66;
    uint32_t n_ctx_train         = 512;
    uint32_t log_scale_floor     = 8192;
    float    log_scale_alpha     = 0.1f;
    const char * extra_legacy_tensor = nullptr;
};

static bool write_synthetic_inkling2_gguf(FILE * file, const inkling2_synth_cfg & cfg) {
    gguf_context_ptr gctx_meta(gguf_init_empty());
    if (!gctx_meta) {
        return false;
    }

    const uint32_t hd = cfg.n_embd / cfg.n_head;

    llama_model_saver ms(LLM_ARCH_INKLING2, gctx_meta.get());
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,         llm_arch_name(LLM_ARCH_INKLING2));
    ms.add_kv(LLM_KV_GENERAL_NAME,                 "synthetic-inkling2-test");
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,               cfg.n_ctx_train);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,             cfg.n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                  cfg.n_layer);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,         cfg.n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,      cfg.n_head_kv);
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,         hd);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,       hd);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_RELATIVE_LENGTH,    cfg.n_relative);
    ms.add_kv(LLM_KV_ATTENTION_RELATIVE_EXTENT,    cfg.n_relative_extent);
    ms.add_kv(LLM_KV_ATTENTION_QK_CLIP,            1.0f);
    ms.add_kv(LLM_KV_ATTENTION_RELATIVE_CLIP,      1.0f);
    ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_FLOOR,    cfg.log_scale_floor);
    ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_ALPHA,    cfg.log_scale_alpha);
    ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,          cfg.attn_res_block_size);
    ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,            cfg.n_shortconv_l_cache);
    ms.add_kv(LLM_KV_VOCAB_SIZE,                   cfg.n_vocab_padded);
    ms.add_kv(LLM_KV_VOCAB_SIZE_UNPADDED,          cfg.n_vocab_unpadded);
    ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,         0.2f);
    ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA,  0.3f);
    ms.add_kv(LLM_KV_EXPERT_COUNT,                 cfg.n_expert);
    ms.add_kv(LLM_KV_EXPERT_USED_COUNT,            cfg.n_expert_used);
    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,   cfg.n_ff_exp);
    ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,         8.0f);
    ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,      30.0f);
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,     cfg.n_swa);

    std::vector<uint8_t> swa_pattern(cfg.n_layer);
    for (uint32_t il = 0; il < cfg.n_layer; ++il) {
        swa_pattern[il] = (il % 2 == 0) ? 1 : 0;
    }
    gguf_set_arr_data(
        gctx_meta.get(),
        LLM_KV(LLM_ARCH_INKLING2)(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN).c_str(),
        GGUF_TYPE_BOOL,
        swa_pattern.data(),
        swa_pattern.size());

    // Tokenizer: gpt2 BPE with tokenizer.ggml.pre = "inkling2"
    ms.add_kv(LLM_KV_TOKENIZER_MODEL, "gpt2");
    ms.add_kv(LLM_KV_TOKENIZER_PRE,   "inkling2");
    std::vector<std::string> tokens(cfg.n_vocab_unpadded);
    for (uint32_t i = 0; i < cfg.n_vocab_unpadded; ++i) {
        tokens[i] = "tok_" + std::to_string(i);
    }
    ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokens);
    ms.add_kv(LLM_KV_TOKENIZER_MERGES, std::vector<std::string>{"tok_0 tok_1"});

    // Allocate all tensors in a host ggml_context and populate finite values
    const size_t mem_size = 16u * 1024u * 1024u;
    ggml_init_params gparams = {
        /*.mem_size   =*/ mem_size,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    ggml_context_ptr gctx(ggml_init(gparams));
    if (!gctx) {
        return false;
    }

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.04f, 0.04f);

    auto add_tensor_nd = [&](const std::string & name, const std::vector<int64_t> & ne) {
        ggml_tensor * t = nullptr;
        if (ne.size() == 1) {
            t = ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, ne[0]);
        } else if (ne.size() == 2) {
            t = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, ne[0], ne[1]);
        } else if (ne.size() == 3) {
            t = ggml_new_tensor_3d(gctx.get(), GGML_TYPE_F32, ne[0], ne[1], ne[2]);
        } else {
            GGML_ABORT("unexpected ndims");
        }
        ggml_set_name(t, name.c_str());

        const bool is_norm = name.find("norm") != std::string::npos || name.find("_clip.") != std::string::npos;
        float * data = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) {
            data[i] = is_norm ? 1.0f : dist(rng);
        }
        gguf_add_tensor(gctx_meta.get(), t);
    };

    const LLM_TN tn(LLM_ARCH_INKLING2);
    const int64_t n_embd   = cfg.n_embd;
    const int64_t nh       = cfg.n_head;
    const int64_t nk       = cfg.n_head_kv;
    const int64_t n_hd     = hd;
    const int64_t nr       = cfg.n_relative;
    const int64_t kernel   = cfg.n_shortconv_l_cache;
    const int64_t n_expert = cfg.n_expert;
    const int64_t n_ff_exp = cfg.n_ff_exp;

    add_tensor_nd(tn(LLM_TENSOR_TOKEN_EMBD,       "weight").str(),    {n_embd, (int64_t) cfg.n_vocab_padded});
    add_tensor_nd(tn(LLM_TENSOR_TOKEN_EMBD_NORM,  "weight", 0).str(), {n_embd});
    add_tensor_nd(tn(LLM_TENSOR_OUTPUT,           "weight").str(),    {n_embd, (int64_t) cfg.n_vocab_padded});
    add_tensor_nd(tn(LLM_TENSOR_OUTPUT_NORM,      "weight").str(),    {n_embd});
    add_tensor_nd(tn(LLM_TENSOR_OUTPUT_RES_QUERY, "weight").str(),    {n_embd});

    for (uint32_t i = 0; i < cfg.n_layer; ++i) {
        const bool swa = swa_pattern[i] != 0;
        const int64_t extent = swa ? cfg.n_swa : cfg.n_relative_extent;
        const int il = (int) i;

        add_tensor_nd(tn(LLM_TENSOR_ATTN_Q,         "weight", il).str(), {n_embd, nh*n_hd});
        add_tensor_nd(tn(LLM_TENSOR_ATTN_K,         "weight", il).str(), {n_embd, nk*n_hd});
        add_tensor_nd(tn(LLM_TENSOR_ATTN_V,         "weight", il).str(), {n_embd, nk*n_hd});
        add_tensor_nd(tn(LLM_TENSOR_ATTN_OUT,       "weight", il).str(), {nh*n_hd, n_embd});
        add_tensor_nd(tn(LLM_TENSOR_ATTN_GATE,      "weight", il).str(), {n_embd, nh*n_hd});
        add_tensor_nd(tn(LLM_TENSOR_ATTN_REL,       "weight", il).str(), {n_embd, nh*nr});
        add_tensor_nd(tn(LLM_TENSOR_ATTN_REL_BIAS,  "weight", il).str(), {nr, extent});
        add_tensor_nd(tn(LLM_TENSOR_ATTN_Q_CLIP,    "weight", il).str(), {n_hd, nh});
        add_tensor_nd(tn(LLM_TENSOR_ATTN_REL_CLIP,  "weight", il).str(), {nr, nh});
        add_tensor_nd(tn(LLM_TENSOR_ATTN_SINK_PROJ, "weight", il).str(), {n_embd, nh});
        add_tensor_nd(tn(LLM_TENSOR_ATTN_K_CONV,    "weight", il).str(), {kernel, nk*n_hd});
        add_tensor_nd(tn(LLM_TENSOR_ATTN_V_CONV,    "weight", il).str(), {kernel, nk*n_hd});
        add_tensor_nd(tn(LLM_TENSOR_ATTN_POST_CONV, "weight", il).str(), {kernel, n_embd});
        add_tensor_nd(tn(LLM_TENSOR_FFN_POST_CONV,  "weight", il).str(), {kernel, n_embd});

        if (swa) {
            add_tensor_nd(tn(LLM_TENSOR_ATTN_NORM, "weight", il).str(), {n_embd});
        } else {
            add_tensor_nd(tn(LLM_TENSOR_ATTN_Q_INP_NORM,  "weight", il).str(), {n_embd});
            add_tensor_nd(tn(LLM_TENSOR_ATTN_K_INP_NORM,  "weight", il).str(), {n_embd});
            add_tensor_nd(tn(LLM_TENSOR_ATTN_V_INP_NORM,  "weight", il).str(), {n_embd});
            add_tensor_nd(tn(LLM_TENSOR_ATTN_K_CONV_PROJ, "weight", il).str(), {n_embd, kernel*nk});
            add_tensor_nd(tn(LLM_TENSOR_ATTN_V_CONV_PROJ, "weight", il).str(), {n_embd, kernel*nk});
        }

        if (i > 0) {
            add_tensor_nd(tn(LLM_TENSOR_ATTN_RES_QUERY, "weight", il).str(), {n_embd, swa ? 1 : 3});
        }
        add_tensor_nd(tn(LLM_TENSOR_FFN_RES_QUERY,    "weight", il).str(), {n_embd});
        add_tensor_nd(tn(LLM_TENSOR_FFN_NORM,         "weight", il).str(), {n_embd});
        add_tensor_nd(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", il).str(), {n_embd, n_expert});
        add_tensor_nd(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   il).str(), {n_expert});
        add_tensor_nd(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", il).str(), {n_embd, 2*n_ff_exp, n_expert});
        add_tensor_nd(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", il).str(), {n_ff_exp, n_embd, n_expert});
    }

    if (cfg.extra_legacy_tensor != nullptr) {
        add_tensor_nd(cfg.extra_legacy_tensor, {n_embd});
    }

    if (!gguf_write_to_file_ptr(gctx_meta.get(), file, /*only_meta =*/ false)) {
        return false;
    }
    std::fflush(file);
    std::rewind(file);
    return true;
}

static llama_model_ptr load_cpu_model_from_cfg(const inkling2_synth_cfg & cfg) {
    unique_file f(std::tmpfile());
    if (!f) {
        fprintf(stderr, "ERROR: tmpfile() failed\n");
        return nullptr;
    }
    if (!write_synthetic_inkling2_gguf(f.get(), cfg)) {
        fprintf(stderr, "ERROR: write_synthetic_inkling2_gguf() failed\n");
        return nullptr;
    }

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t devs[] = { cpu_dev, nullptr };

    llama_model_params mparams = llama_model_default_params();
    mparams.use_mmap = false;
    mparams.devices  = devs;

    return llama_model_ptr(llama_model_load_from_file_ptr(f.get(), mparams));
}

// (a) Fail-closed rejection of PR #32187 1,260-tensor legacy schema + clean canonical #32217 load
static void test_reject_pr32187_schema(log_capture & cap) {
    printf("[test_reject_pr32187_schema]\n");

    const char * expected_diag =
        "inkling2: incompatible PR #32187 1,260-tensor GGUF schema; expected merged #32217 1,092-tensor schema";

    const char * legacy_tensors[] = {
        "blk.0.shortconv_k.weight",
        "blk.0.ffn_res_score.weight",
        "blk.0.ffn_gate_exps.weight",
    };

    for (const char * legacy_name : legacy_tensors) {
        cap.clear();
        inkling2_synth_cfg cfg;
        cfg.extra_legacy_tensor = legacy_name;
        llama_model_ptr model = load_cpu_model_from_cfg(cfg);
        CHECK(model == nullptr);
        CHECK(cap.messages.find(expected_diag) != std::string::npos);
        if (model != nullptr || cap.messages.find(expected_diag) == std::string::npos) {
            fprintf(stderr, "  legacy_tensor=%s model=%p logs:\n%s\n",
                    legacy_name, (void *) model.get(), cap.messages.c_str());
        }
    }

    // Positive control: canonical #32217 GGUF loads cleanly with tokenizer_pre="inkling2" (BOS=NULL)
    cap.clear();
    inkling2_synth_cfg canonical_cfg;
    llama_model_ptr model = load_cpu_model_from_cfg(canonical_cfg);
    REQUIRE(model != nullptr);
    const llama_vocab * vocab = llama_model_get_vocab(model.get());
    REQUIRE(vocab != nullptr);
    CHECK(llama_vocab_n_tokens(vocab) == (int32_t) canonical_cfg.n_vocab_unpadded);
    CHECK(llama_vocab_bos(vocab) == LLAMA_TOKEN_NULL);
    CHECK(llm_arch_is_hybrid(LLM_ARCH_INKLING2));
    CHECK(llm_arch_supports_rs_rollback(LLM_ARCH_INKLING2));
    CHECK(!llm_arch_supports_mixed_batch(LLM_ARCH_INKLING2));
}

// (b) Fail-closed log_scaling_n_floor == 8192 guard (intake-3216 / upstream commit 1df2d97d45)
static void test_log_scale_floor_guard(log_capture & cap) {
    printf("[test_log_scale_floor_guard]\n");

    env_guard guard("LLAMA_INKLING2_ALLOW_STALE_FLOOR");
    inkling2_synth_cfg stale_cfg;
    stale_cfg.log_scale_floor = 128000;

    // 1. Default (env unset): rejected fail-closed citing 1df2d97d45 and 8192
    guard.unset();
    cap.clear();
    {
        llama_model_ptr model = load_cpu_model_from_cfg(stale_cfg);
        CHECK(model == nullptr);
        CHECK(cap.messages.find("1df2d97d45") != std::string::npos);
        CHECK(cap.messages.find("8192") != std::string::npos);
        CHECK(cap.messages.find("128000") != std::string::npos);
    }

    // 2. Env set to "0": still rejected fail-closed
    guard.set("0");
    cap.clear();
    {
        llama_model_ptr model = load_cpu_model_from_cfg(stale_cfg);
        CHECK(model == nullptr);
        CHECK(cap.messages.find("1df2d97d45") != std::string::npos);
    }

    // 3. Env set to "1": accepted with explicit warning citing 1df2d97d45
    guard.set("1");
    cap.clear();
    {
        llama_model_ptr model = load_cpu_model_from_cfg(stale_cfg);
        CHECK(model != nullptr);
        CHECK(cap.warnings.find("1df2d97d45") != std::string::npos);
        CHECK(cap.warnings.find("128000") != std::string::npos);
    }

    guard.unset();
}

// (c) llama-quant F32 exclusion protects all 6 critical Inkling-2 tensor patterns
static void test_quant_f32_exclusions() {
    printf("[test_quant_f32_exclusions]\n");

    llama_quant_model_desc ink_desc = {};
    ink_desc.architecture  = "inkling2";
    ink_desc.n_embd        = 256;
    ink_desc.n_ff          = 512;
    ink_desc.n_layer       = 2;
    ink_desc.n_head        = 4;
    ink_desc.n_head_kv     = 2;
    ink_desc.n_expert      = 4;
    ink_desc.n_embd_head_k = 64;
    ink_desc.n_embd_head_v = 64;

    llama_quant_model_desc llama_desc = ink_desc;
    llama_desc.architecture = "llama";

    llama_model_ptr ink_model(llama_quant_model_from_metadata(&ink_desc));
    llama_model_ptr llama_model_ctrl(llama_quant_model_from_metadata(&llama_desc));
    REQUIRE(ink_model != nullptr && llama_model_ctrl != nullptr);

    llama_model_quantize_params qparams = llama_model_quantize_default_params();
    qparams.ftype = LLAMA_FTYPE_MOSTLY_Q4_K_M;

    quantize_state_impl * qs_ink   = llama_quant_init(ink_model.get(), &qparams);
    quantize_state_impl * qs_llama = llama_quant_init(llama_model_ctrl.get(), &qparams);
    REQUIRE(qs_ink != nullptr && qs_llama != nullptr);

    ggml_init_params gparams = {
        /*.mem_size   =*/ 2u * 1024u * 1024u,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr gctx(ggml_init(gparams));
    REQUIRE(gctx != nullptr);

    auto make_2d = [&](const char * name) {
        ggml_tensor * t = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, 256, 32);
        ggml_set_name(t, name);
        return t;
    };

    auto make_3d = [&](const char * name) {
        ggml_tensor * t = ggml_new_tensor_3d(gctx.get(), GGML_TYPE_F32, 256, 64, 4);
        ggml_set_name(t, name);
        return t;
    };

    // All 6 critical F32 exclusion patterns (13 concrete Inkling-2 tensor names)
    const char * excluded_names[] = {
        // 1. _conv.weight
        "blk.0.attn_k_conv.weight",
        "blk.0.attn_v_conv.weight",
        "blk.0.attn_post_conv.weight",
        "blk.0.ffn_post_conv.weight",
        // 2. _conv_proj.weight
        "blk.1.attn_k_conv_proj.weight",
        "blk.1.attn_v_conv_proj.weight",
        // 3. _clip.weight
        "blk.0.attn_q_clip.weight",
        "blk.0.attn_rel_clip.weight",
        // 4. _res_query.weight
        "blk.1.attn_res_query.weight",
        "blk.0.ffn_res_query.weight",
        "output_res_query.weight",
        // 5. attn_rel_bias.weight
        "blk.0.attn_rel_bias.weight",
        // 6. attn_sink_proj.weight
        "blk.0.attn_sink_proj.weight",
    };

    for (const char * name : excluded_names) {
        ggml_tensor * t = make_2d(name);
        const bool allowed_ink   = llama_quant_tensor_allows_quantization(qs_ink, t);
        const bool allowed_llama = llama_quant_tensor_allows_quantization(qs_llama, t);
        CHECK(!allowed_ink);
        CHECK(allowed_llama); // proves arch == LLM_ARCH_INKLING2 specifically enforces the F32 exclusion
        if (allowed_ink || !allowed_llama) {
            fprintf(stderr, "  quant exclusion check failed for %s: ink=%d llama=%d\n",
                    name, (int) allowed_ink, (int) allowed_llama);
        }
    }

    // Quantizable Inkling-2 2D and 3D weights must still allow quantization
    const char * quantizable_2d[] = {
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "blk.0.attn_v.weight",
        "blk.0.attn_output.weight",
        "blk.0.attn_gate.weight",
        "blk.0.attn_rel.weight",
    };
    for (const char * name : quantizable_2d) {
        ggml_tensor * t = make_2d(name);
        CHECK(llama_quant_tensor_allows_quantization(qs_ink, t));
    }

    const char * quantizable_3d[] = {
        "blk.0.ffn_gate_up_exps.weight",
        "blk.0.ffn_down_exps.weight",
    };
    for (const char * name : quantizable_3d) {
        ggml_tensor * t = make_3d(name);
        CHECK(llama_quant_tensor_allows_quantization(qs_ink, t));
    }

    llama_quant_free(qs_ink);
    llama_quant_free(qs_llama);
}

// (d) SWA-wrap GET_ROWS gather sizing (69437b7) + end-to-end CPU decode past SWA ring wrap
static void test_swa_wrap_pos_gather_sizing() {
    printf("[test_swa_wrap_pos_gather_sizing]\n");

    inkling2_synth_cfg cfg;
    cfg.n_swa = 8;
    cfg.n_ctx_train = 512;

    llama_model_ptr model = load_cpu_model_from_cfg(cfg);
    REQUIRE(model != nullptr);

    // Part 1: Direct llama_kv_cache ring-wrap sizing & gather-index correctness check
    {
        const uint32_t n_swa   = 64;
        const uint32_t kv_size = 2048;

        llama_hparams hp = model->hparams;
        hp.n_swa    = n_swa;
        hp.swa_type = LLAMA_SWA_TYPE_STANDARD;

        llama_kv_cache kv(
            *model,
            hp,
            GGML_TYPE_F16,
            GGML_TYPE_F16,
            /*v_trans   =*/ false,
            /*offload   =*/ false,
            /*unified   =*/ true,
            /*kv_size   =*/ kv_size,
            /*n_seq_max =*/ 1,
            /*n_pad     =*/ 1,
            /*n_swa     =*/ n_swa,
            /*swa_type  =*/ LLAMA_SWA_TYPE_STANDARD,
            /*mem_other =*/ nullptr,
            /*filter    =*/ [](int32_t il) { return il == 0; },
            /*reuse     =*/ nullptr,
            /*share     =*/ nullptr,
            /*name_tag  =*/ "inkling2_swa_test");

        CHECK(kv.can_pos_gather());

        // Startup reserve context must reserve the gathered path at full kv_size
        {
            auto mctx_full = kv.init_full();
            REQUIRE(mctx_full != nullptr);
            auto * kctx_full = static_cast<llama_kv_cache_context *>(mctx_full.get());
            CHECK(kctx_full->get_n_kv() == kv_size);
            CHECK(kctx_full->get_n_kv_pos_gather() == kv_size);
        }

        const llama_vocab * vocab = llama_model_get_vocab(model.get());
        REQUIRE(vocab != nullptr);

        uint32_t baseline_n_kv = 0;
        uint32_t wrapped_linear_n_kv = 0;
        uint32_t wrapped_gather_n_kv = 0;

        llama_batch_allocr balloc(1);
        for (uint32_t pos = 0; pos <= 2055; ++pos) {
            llama_token tok = 1;
            llama_pos p = (llama_pos) pos;
            int32_t n_seq = 1;
            llama_seq_id seq0 = 0;
            llama_seq_id * seq_ptr = &seq0;
            int8_t out_flag = 1;

            llama_batch batch = {};
            batch.n_tokens = 1;
            batch.token    = &tok;
            batch.pos      = &p;
            batch.n_seq_id = &n_seq;
            batch.seq_id   = &seq_ptr;
            batch.logits   = &out_flag;

            REQUIRE(balloc.init(batch, *vocab, &kv, hp.n_embd, /*n_seq_max =*/ 1, /*output_all =*/ false));
            auto mctx = kv.init_batch(balloc, /*n_ubatch =*/ 1, /*embd_all =*/ false);
            REQUIRE(mctx != nullptr && mctx->get_status() == LLAMA_MEMORY_STATUS_SUCCESS);
            REQUIRE(mctx->apply());

            auto * kctx = static_cast<llama_kv_cache_context *>(mctx.get());
            if (pos == 63) {
                // Pre-wrap: cells 0..63 are position-contiguous
                CHECK(kctx->get_n_kv_pos_contiguous() == 64u);
                CHECK(kctx->get_n_kv_pos_gather() == 0u);
                baseline_n_kv = kctx->get_n_kv();
                CHECK(baseline_n_kv == 256u);
            } else if (pos == 2055) {
                // Post-wrap: SWA ring wrapped past kv_size=2048 into cells 0..7
                CHECK(kctx->get_n_kv_pos_contiguous() == 0u);
                wrapped_linear_n_kv = kctx->get_n_kv();
                wrapped_gather_n_kv = kctx->get_n_kv_pos_gather();

                // Linear cell span blows up to full 2048 (8.0x), while gathered size stays 256 (0% growth, <2%)
                CHECK(wrapped_linear_n_kv == kv_size);
                CHECK(wrapped_gather_n_kv == 256u);
                CHECK((double) wrapped_gather_n_kv <= (double) baseline_n_kv * 1.02);

                const llama_ubatch & ub = kctx->get_ubatch();
                std::vector<int32_t> rows;
                REQUIRE(kv.get_pos_gather_cells(ub, rows));
                REQUIRE(rows.size() == n_swa);

                // Verify cells are ordered strictly by ascending position 1992..2055 across the wrap boundary
                const auto & cells = kv.get_cells(0);
                for (size_t k = 0; k < rows.size(); ++k) {
                    const uint32_t c = (uint32_t) rows[k];
                    CHECK(!cells.is_empty(c));
                    CHECK(cells.pos_get(c) == (llama_pos) (2055 - (n_swa - 1) + k));
                }

                // Verify set_input_k_idxs_pos_gather fills idx, mask, and rel_pos accurately
                ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
                REQUIRE(cpu_dev != nullptr);
                ggml_backend_t cpu_backend = ggml_backend_dev_init(cpu_dev, nullptr);
                REQUIRE(cpu_backend != nullptr);

                ggml_init_params tp = {
                    /*.mem_size   =*/ ggml_tensor_overhead() * 8u,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ggml_context_ptr tctx(ggml_init(tp));
                REQUIRE(tctx != nullptr);

                ggml_tensor * idx_t  = ggml_new_tensor_1d(tctx.get(), GGML_TYPE_I32, wrapped_gather_n_kv);
                ggml_tensor * mask_t = ggml_new_tensor_2d(tctx.get(), GGML_TYPE_F16, wrapped_gather_n_kv, 1);
                ggml_tensor * rel_t  = ggml_new_tensor_2d(tctx.get(), GGML_TYPE_I32, wrapped_gather_n_kv, 1);

                ggml_backend_buffer_t tbuf = ggml_backend_alloc_ctx_tensors(tctx.get(), cpu_backend);
                REQUIRE(tbuf != nullptr);

                kctx->set_input_k_idxs_pos_gather(idx_t, mask_t, &ub, rel_t, n_swa);

                const int32_t * idx_data  = static_cast<const int32_t *>(idx_t->data);
                const ggml_fp16_t * m_data = static_cast<const ggml_fp16_t *>(mask_t->data);
                const int32_t * rel_data  = static_cast<const int32_t *>(rel_t->data);

                const int64_t n_lead = (int64_t) wrapped_gather_n_kv - (int64_t) n_swa;
                CHECK(n_lead == 192);
                for (int64_t j = 0; j < n_lead; ++j) {
                    CHECK(idx_data[j] == rows[0]);
                    CHECK(std::isinf(ggml_fp16_to_fp32(m_data[j])) && ggml_fp16_to_fp32(m_data[j]) < 0.0f);
                    CHECK(rel_data[j] == (int32_t) n_swa);
                }
                for (int64_t j = n_lead; j < (int64_t) wrapped_gather_n_kv; ++j) {
                    const int64_t k = j - n_lead;
                    CHECK(idx_data[j] == rows[k]);
                    CHECK(ggml_fp16_to_fp32(m_data[j]) == 0.0f);
                    CHECK(rel_data[j] == (int32_t) (n_swa - 1 - k));
                }

                ggml_backend_buffer_free(tbuf);
                ggml_backend_free(cpu_backend);
            }
        }
    }

    // Part 2: End-to-end Inkling-2 CPU decode past SWA ring wrap (n_swa=8, size_swa=256, decode 270 tokens)
    {
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = 320;
        cparams.n_batch         = 32;
        cparams.n_ubatch        = 32;
        cparams.n_seq_max       = 1;
        cparams.kv_unified      = true;
        cparams.swa_full        = false;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cparams.n_threads       = 2;
        cparams.n_threads_batch = 2;

        llama_context_ptr lctx(llama_init_from_model(model.get(), cparams));
        REQUIRE(lctx != nullptr);

        auto total_compute_bytes = [](const llama_context * ctx) {
            size_t total = 0;
            for (const auto & kv_pair : llama_get_memory_breakdown(ctx)) {
                total += kv_pair.second.compute;
            }
            return total;
        };

        const size_t compute_startup = total_compute_bytes(lctx.get());
        CHECK(compute_startup > 0);

        // Prefill 256 tokens in chunks of 32, then decode 14 single tokens past the 256-cell SWA ring wrap
        std::vector<llama_token> tok_buf(32);
        std::vector<llama_pos>   pos_buf(32);
        std::vector<int32_t>     nseq_buf(32, 1);
        std::vector<llama_seq_id> seq_storage(32, 0);
        std::vector<llama_seq_id *> seq_ptrs(32);
        std::vector<int8_t>      logits_buf(32, 0);
        for (int i = 0; i < 32; ++i) {
            seq_ptrs[i] = &seq_storage[i];
        }

        for (uint32_t chunk = 0; chunk < 8; ++chunk) {
            for (uint32_t i = 0; i < 32; ++i) {
                const uint32_t p = chunk * 32u + i;
                tok_buf[i]    = (llama_token) (p % cfg.n_vocab_unpadded);
                pos_buf[i]    = (llama_pos) p;
                logits_buf[i] = (i == 31) ? 1 : 0;
            }
            llama_batch batch = {};
            batch.n_tokens = 32;
            batch.token    = tok_buf.data();
            batch.pos      = pos_buf.data();
            batch.n_seq_id = nseq_buf.data();
            batch.seq_id   = seq_ptrs.data();
            batch.logits   = logits_buf.data();
            REQUIRE(llama_decode(lctx.get(), batch) == 0);
        }

        for (uint32_t pos = 256; pos < 270; ++pos) {
            tok_buf[0]    = (llama_token) (pos % cfg.n_vocab_unpadded);
            pos_buf[0]    = (llama_pos) pos;
            logits_buf[0] = 1;

            llama_batch batch = {};
            batch.n_tokens = 1;
            batch.token    = tok_buf.data();
            batch.pos      = pos_buf.data();
            batch.n_seq_id = nseq_buf.data();
            batch.seq_id   = seq_ptrs.data();
            batch.logits   = logits_buf.data();
            REQUIRE(llama_decode(lctx.get(), batch) == 0);
        }

        const float * logits = llama_get_logits_ith(lctx.get(), 0);
        REQUIRE(logits != nullptr);
        for (uint32_t v = 0; v < cfg.n_vocab_unpadded; ++v) {
            CHECK(std::isfinite(logits[v]));
        }

        // Compute buffer after SWA ring wrap must stay <2% above startup reservation
        const size_t compute_after_wrap = total_compute_bytes(lctx.get());
        CHECK((double) compute_after_wrap <= (double) compute_startup * 1.02);
    }
}

} // namespace

int main() {
    ggml_backend_load_all();
    llama_backend_init();

    log_capture cap;
    llama_log_set(capture_log_cb, &cap);

    test_reject_pr32187_schema(cap);
    test_log_scale_floor_guard(cap);
    test_quant_f32_exclusions();
    test_swa_wrap_pos_gather_sizing();

    llama_backend_free();

    if (g_failures > 0) {
        fprintf(stderr, "test-inkling2-schema: FAILED (%d failures)\n", g_failures);
        return 1;
    }

    printf("test-inkling2-schema: PASSED\n");
    return 0;
}
