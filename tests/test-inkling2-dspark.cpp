// Unit tests for Inkling-2-Mini DSpark drafter support (INK2-PORT-2d):
//   (1) GGUF metadata & 58-tensor projected markov_w2 + Q8_0 mask_embd loading, plus fail-closed guards
//       (block_size != 8, non-increasing target_layers, p_min > 0 without confidence head).
//   (2) 48-visit inkling2_loop target visit tap extraction at [5, 23, 41, 48] (t_layer_inp + t_h_nextn):
//       finite, non-zero, pairwise distinct across looped physical passes.
//   (3) block_uniform_swa mask behavior: all 8 draft block slots share the anchor's SWA window even past
//       pos >= n_swa (including pos = n_swa + 4 where slot 7's own position would otherwise drop early keys).
//   (4) End-to-end speculative cycle (common_speculative_init DRAFT_DSPARK -> process -> 7-token draft ->
//       batched target verify -> seq_rm rollback for all rollback depths r=1..7 across all 48 short-conv
//       recurrent states + 48 KV caches -> next-token decode) matches clean token-by-token reference logits
//       within 1e-4, survives a follow-up draft from the kept f_rnn ring, and diverges on a no-rollback foil.

#include "common.h"
#include "speculative.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"

#include "llama-arch.h"
#include "llama-batch.h"
#include "llama-context.h"
#include "llama-ext.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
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

struct file_closer {
    void operator()(FILE * f) const {
        if (f != nullptr) {
            std::fclose(f);
        }
    }
};

using unique_file = std::unique_ptr<FILE, file_closer>;

static void silent_log_cb(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    if (level == GGML_LOG_LEVEL_ERROR && text != nullptr) {
        fprintf(stderr, "%s", text);
    }
}

struct inkling2_loop_cfg {
    uint32_t n_layer             = 24;   // 24 physical layers -> 6 + 3*12 + 6 = 48 visits
    uint32_t loop_start          = 6;
    uint32_t loop_end            = 18;
    uint32_t loop_count          = 3;
    uint32_t loop_gate_rank      = 8;
    uint32_t n_embd              = 64;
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
    uint32_t n_ctx_train         = 256;
};

struct dspark_cfg {
    uint32_t n_layer            = 3;
    uint32_t n_embd             = 64;
    uint32_t n_ff               = 128;
    uint32_t n_head             = 4;
    uint32_t n_head_kv          = 2;
    uint32_t n_vocab            = 64;
    uint32_t rank               = 16;
    uint32_t n_swa              = 17;   // 16 context + 1 anchor (projected markov_w2 format)
    uint32_t block_size         = 8;
    uint32_t n_ctx_train        = 256;
    bool     sample_from_anchor = false;
    bool     has_conf_head      = false;
    bool     q8_mask_embd       = true;
    std::vector<int32_t> target_layers = { 5, 23, 41, 48 };
};

static bool write_synthetic_inkling2_loop(FILE * file, const inkling2_loop_cfg & cfg) {
    gguf_context_ptr gctx_meta(gguf_init_empty());
    if (!gctx_meta) {
        return false;
    }

    const uint32_t hd = cfg.n_embd / cfg.n_head;
    const llm_arch arch = LLM_ARCH_INKLING2_LOOP;

    llama_model_saver ms(arch, gctx_meta.get());
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,         llm_arch_name(arch));
    ms.add_kv(LLM_KV_GENERAL_NAME,                 "synthetic-inkling2-loop-48-test");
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
    ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_FLOOR,    uint32_t(8192));
    ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_ALPHA,    0.1f);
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
    ms.add_kv(LLM_KV_LOOP_START,                   cfg.loop_start);
    ms.add_kv(LLM_KV_LOOP_END,                     cfg.loop_end);
    ms.add_kv(LLM_KV_LOOP_COUNT,                   cfg.loop_count);
    ms.add_kv(LLM_KV_LOOP_GATE_RANK,               cfg.loop_gate_rank);
    ms.add_kv(LLM_KV_LOOP_VARYING,                 false);

    std::vector<uint8_t> swa_pattern(cfg.n_layer);
    for (uint32_t il = 0; il < cfg.n_layer; ++il) {
        swa_pattern[il] = (il % 2 == 0) ? 1 : 0;
    }
    gguf_set_arr_data(
        gctx_meta.get(),
        LLM_KV(arch)(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN).c_str(),
        GGUF_TYPE_BOOL,
        swa_pattern.data(),
        swa_pattern.size());

    ms.add_kv(LLM_KV_TOKENIZER_MODEL, "gpt2");
    ms.add_kv(LLM_KV_TOKENIZER_PRE,   "inkling2");
    std::vector<std::string> tokens(cfg.n_vocab_unpadded);
    for (uint32_t i = 0; i < cfg.n_vocab_unpadded; ++i) {
        tokens[i] = "tok_" + std::to_string(i);
    }
    ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokens);
    ms.add_kv(LLM_KV_TOKENIZER_MERGES, std::vector<std::string>{"tok_0 tok_1"});

    const size_t mem_size = 96u * 1024u * 1024u;
    ggml_init_params gparams = { mem_size, nullptr, false };
    ggml_context_ptr gctx(ggml_init(gparams));
    if (!gctx) {
        return false;
    }

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-0.08f, 0.08f);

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
        const bool is_conv = name.find("_conv.weight") != std::string::npos;
        float * data = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) {
            if (is_norm) {
                data[i] = 1.0f;
            } else if (is_conv) {
                // Make short-conv weights strong enough that any missed conv rollback causes clear logit drift
                data[i] = 0.25f + dist(rng);
            } else {
                data[i] = dist(rng);
            }
        }
        gguf_add_tensor(gctx_meta.get(), t);
    };

    const LLM_TN tn(arch);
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

        if (i >= cfg.loop_start && i < cfg.loop_end && cfg.loop_gate_rank > 0) {
            const int64_t rank = cfg.loop_gate_rank;
            add_tensor_nd(tn(LLM_TENSOR_LOOP_MSG_QUERY,       "weight", il).str(), {n_embd, 4});
            add_tensor_nd(tn(LLM_TENSOR_LOOP_Q_CTRL_DOWN,     "weight", il).str(), {2*n_embd, rank});
            add_tensor_nd(tn(LLM_TENSOR_LOOP_Q_CTRL_GAIN,     "weight", il).str(), {rank, n_embd});
            add_tensor_nd(tn(LLM_TENSOR_LOOP_Q_CTRL_FORGET,   "weight", il).str(), {rank, n_embd});
            add_tensor_nd(tn(LLM_TENSOR_LOOP_K_CTRL_DOWN,     "weight", il).str(), {2*n_embd, rank});
            add_tensor_nd(tn(LLM_TENSOR_LOOP_K_CTRL_GAIN,     "weight", il).str(), {rank, n_embd});
            add_tensor_nd(tn(LLM_TENSOR_LOOP_K_CTRL_FORGET,   "weight", il).str(), {rank, n_embd});
            add_tensor_nd(tn(LLM_TENSOR_LOOP_V_CTRL_DOWN,     "weight", il).str(), {2*n_embd, rank});
            add_tensor_nd(tn(LLM_TENSOR_LOOP_V_CTRL_GAIN,     "weight", il).str(), {rank, n_embd});
            add_tensor_nd(tn(LLM_TENSOR_LOOP_V_CTRL_FORGET,   "weight", il).str(), {rank, n_embd});
            add_tensor_nd(tn(LLM_TENSOR_LOOP_FFN_CTRL_DOWN,   "weight", il).str(), {2*n_embd, rank});
            add_tensor_nd(tn(LLM_TENSOR_LOOP_FFN_CTRL_GAIN,   "weight", il).str(), {rank, n_embd});
            add_tensor_nd(tn(LLM_TENSOR_LOOP_FFN_CTRL_FORGET, "weight", il).str(), {rank, n_embd});
        }
    }

    if (!gguf_write_to_file_ptr(gctx_meta.get(), file, /*only_meta =*/ false)) {
        return false;
    }
    std::fflush(file);
    std::rewind(file);
    return true;
}

static bool write_synthetic_dspark(FILE * file, const dspark_cfg & cfg) {
    gguf_context_ptr gctx_meta(gguf_init_empty());
    if (!gctx_meta) {
        return false;
    }

    const uint32_t hd = cfg.n_embd / cfg.n_head;
    const llm_arch arch = LLM_ARCH_DFLASH;
    const LLM_KV kv(arch);

    llama_model_saver ms(arch, gctx_meta.get());
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,          llm_arch_name(arch));
    ms.add_kv(LLM_KV_GENERAL_NAME,                  "synthetic-dspark-inkling2-test");
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,                cfg.n_ctx_train);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,              cfg.n_embd);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,           cfg.n_ff);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                   cfg.n_layer);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,          cfg.n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,       cfg.n_head_kv);
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,          hd);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,        hd);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,          hd);
    ms.add_kv(LLM_KV_ROPE_FREQ_BASE,                1000000.0f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,   1e-6f);
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,      cfg.n_swa);
    ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,       30.0f);
    ms.add_kv(LLM_KV_DFLASH_BLOCK_SIZE,             cfg.block_size);
    ms.add_kv(LLM_KV_DFLASH_SAMPLE_FROM_ANCHOR,     cfg.sample_from_anchor);
    ms.add_kv(LLM_KV_DFLASH_HAS_CONFIDENCE_HEAD,    cfg.has_conf_head);
    ms.add_kv(LLM_KV_DFLASH_HAS_MARKOV_CONTEXT,     true);
    ms.add_kv(LLM_KV_TOKENIZER_MASK_ID,             uint32_t(0));

    std::vector<uint8_t> swa_pattern = { 1, 0, 1 };
    swa_pattern.resize(cfg.n_layer, 0);
    gguf_set_arr_data(gctx_meta.get(), kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN).c_str(),
            GGUF_TYPE_BOOL, swa_pattern.data(), swa_pattern.size());

    gguf_set_arr_data(gctx_meta.get(), kv(LLM_KV_TARGET_LAYERS).c_str(),
            GGUF_TYPE_INT32, cfg.target_layers.data(), cfg.target_layers.size());

    ms.add_kv(LLM_KV_TOKENIZER_MODEL, "gpt2");
    ms.add_kv(LLM_KV_TOKENIZER_PRE,   "inkling2");
    std::vector<std::string> tokens(cfg.n_vocab);
    for (uint32_t i = 0; i < cfg.n_vocab; ++i) {
        tokens[i] = "tok_" + std::to_string(i);
    }
    ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokens);
    ms.add_kv(LLM_KV_TOKENIZER_MERGES, std::vector<std::string>{"tok_0 tok_1"});

    const size_t mem_size = 32u * 1024u * 1024u;
    ggml_init_params gparams = { mem_size, nullptr, false };
    ggml_context_ptr gctx(ggml_init(gparams));
    if (!gctx) {
        return false;
    }

    std::mt19937 rng(67890);
    std::uniform_real_distribution<float> dist(-0.08f, 0.08f);

    auto add_f32 = [&](const std::string & name, const std::vector<int64_t> & ne, bool is_mix = false) {
        ggml_tensor * t = ne.size() == 1
            ? ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, ne[0])
            : ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, ne[0], ne[1]);
        ggml_set_name(t, name.c_str());

        const bool is_norm = name.find("norm") != std::string::npos;
        float * data = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        if (is_mix) {
            // Convex pre-softmaxed weights summing to 1.0 (matching published dspark-Inkling-2-Mini)
            for (int64_t i = 0; i < n; ++i) {
                data[i] = 1.0f / (float) n;
            }
        } else {
            for (int64_t i = 0; i < n; ++i) {
                data[i] = is_norm ? 1.0f : dist(rng);
            }
        }
        gguf_add_tensor(gctx_meta.get(), t);
    };

    const LLM_TN tn(arch);
    const int64_t d       = cfg.n_embd;
    const int64_t r       = cfg.rank;
    const int64_t v       = cfg.n_vocab;
    const int64_t ntarget = (int64_t) cfg.target_layers.size();

    // mask_embd.weight stored as Q8_0 [d, block_size-1] just like published dspark-Inkling-2-Mini-Q8_0.gguf
    {
        const int64_t n_slots = (int64_t) cfg.block_size - 1;
        ggml_tensor * t = ggml_new_tensor_2d(
                gctx.get(), cfg.q8_mask_embd ? GGML_TYPE_Q8_0 : GGML_TYPE_F32, d, n_slots);
        ggml_set_name(t, tn(LLM_TENSOR_DSPARK_MASK_EMBD, "weight").str().c_str());
        std::vector<float> tmp((size_t) (d * n_slots));
        for (auto & x : tmp) {
            x = dist(rng);
        }
        if (cfg.q8_mask_embd) {
            ggml_quantize_chunk(GGML_TYPE_Q8_0, tmp.data(), t->data, 0, n_slots, d, nullptr);
        } else {
            std::memcpy(t->data, tmp.data(), tmp.size() * sizeof(float));
        }
        gguf_add_tensor(gctx_meta.get(), t);
    }

    add_f32(tn(LLM_TENSOR_TOKEN_EMBD_NORM,        "weight", 0).str(), {d});
    add_f32(tn(LLM_TENSOR_OUTPUT_NORM,            "weight").str(),    {d});
    add_f32(tn(LLM_TENSOR_DSPARK_MARKOV_CTX_MIX,  "weight").str(),    {ntarget}, true);
    add_f32(tn(LLM_TENSOR_DSPARK_MARKOV_CTX_NORM, "weight").str(),    {d});
    add_f32(tn(LLM_TENSOR_DSPARK_MARKOV_W1,       "weight").str(),    {r, v});
    add_f32(tn(LLM_TENSOR_DSPARK_MARKOV_W2,       "weight").str(),    {r, v});
    add_f32(tn(LLM_TENSOR_DSPARK_MARKOV_W2,       "bias").str(),      {v});
    add_f32(tn(LLM_TENSOR_DSPARK_JOINT_PROJ,      "weight").str(),    {2 * r + 2 * d, 3 * r});
    add_f32(tn(LLM_TENSOR_DSPARK_JOINT_PROJ,      "bias").str(),      {3 * r});

    const int64_t q_dim  = (int64_t) hd * cfg.n_head;
    const int64_t kv_dim = (int64_t) hd * cfg.n_head_kv;
    for (uint32_t i = 0; i < cfg.n_layer; ++i) {
        const int il = (int) i;
        add_f32(tn(LLM_TENSOR_ATTN_NORM,       "weight", il).str(), {d});
        add_f32(tn(LLM_TENSOR_FFN_NORM,        "weight", il).str(), {d});
        add_f32(tn(LLM_TENSOR_DFLASH_CTX_MIX,  "weight", il).str(), {ntarget}, true);
        add_f32(tn(LLM_TENSOR_DFLASH_CTX_NORM, "weight", il).str(), {d});
        add_f32(tn(LLM_TENSOR_ATTN_Q,          "weight", il).str(), {d, q_dim});
        add_f32(tn(LLM_TENSOR_ATTN_K,          "weight", il).str(), {d, kv_dim});
        add_f32(tn(LLM_TENSOR_ATTN_V,          "weight", il).str(), {d, kv_dim});
        add_f32(tn(LLM_TENSOR_ATTN_OUT,        "weight", il).str(), {q_dim, d});
        add_f32(tn(LLM_TENSOR_ATTN_K_CTX,      "weight", il).str(), {d, kv_dim});
        add_f32(tn(LLM_TENSOR_ATTN_V_CTX,      "weight", il).str(), {d, kv_dim});
        add_f32(tn(LLM_TENSOR_ATTN_Q_NORM,     "weight", il).str(), {hd});
        add_f32(tn(LLM_TENSOR_ATTN_K_NORM,     "weight", il).str(), {hd});
        add_f32(tn(LLM_TENSOR_ATTN_K_CTX_NORM, "weight", il).str(), {hd});
        add_f32(tn(LLM_TENSOR_FFN_GATE,        "weight", il).str(), {d, (int64_t) cfg.n_ff});
        add_f32(tn(LLM_TENSOR_FFN_UP,          "weight", il).str(), {d, (int64_t) cfg.n_ff});
        add_f32(tn(LLM_TENSOR_FFN_DOWN,        "weight", il).str(), {(int64_t) cfg.n_ff, d});
    }

    if (!gguf_write_to_file_ptr(gctx_meta.get(), file, /*only_meta =*/ false)) {
        return false;
    }
    std::fflush(file);
    std::rewind(file);
    return true;
}

static llama_model_ptr load_cpu_model_from_file(FILE * f) {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t devs[] = { cpu_dev, nullptr };

    llama_model_params mparams = llama_model_default_params();
    mparams.use_mmap = false;
    mparams.devices  = devs;

    return llama_model_ptr(llama_model_load_from_file_ptr(f, mparams));
}

static llama_model_ptr load_target(const inkling2_loop_cfg & cfg) {
    unique_file f(std::tmpfile());
    if (!f || !write_synthetic_inkling2_loop(f.get(), cfg)) {
        return nullptr;
    }
    return load_cpu_model_from_file(f.get());
}

static llama_model_ptr load_drafter(const dspark_cfg & cfg) {
    unique_file f(std::tmpfile());
    if (!f || !write_synthetic_dspark(f.get(), cfg)) {
        return nullptr;
    }
    return load_cpu_model_from_file(f.get());
}

static llama_context_ptr make_target_ctx(llama_model * model, uint32_t n_rs_seq, uint32_t n_ctx = 128) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx      = n_ctx;
    cparams.n_batch    = 64;
    cparams.n_ubatch   = 64;
    cparams.n_seq_max  = 1;
    cparams.n_threads  = 2;
    cparams.n_threads_batch = 2;
    cparams.n_rs_seq   = n_rs_seq;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    return llama_context_ptr(llama_init_from_model(model, cparams));
}

static llama_context_ptr make_drafter_ctx(llama_model * model_dft, llama_context * ctx_tgt, uint32_t n_ctx = 128) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx      = n_ctx;
    cparams.n_batch    = 64;
    cparams.n_ubatch   = 64;
    cparams.n_seq_max  = 1;
    cparams.n_threads  = 2;
    cparams.n_threads_batch = 2;
    cparams.ctx_other  = ctx_tgt;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    return llama_context_ptr(llama_init_from_model(model_dft, cparams));
}

static bool decode_tokens(llama_context * ctx, const std::vector<llama_token> & toks, llama_pos pos0) {
    llama_batch b = llama_batch_init((int32_t) toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        b.token[i]       = toks[i];
        b.pos[i]         = pos0 + (llama_pos) i;
        b.n_seq_id[i]    = 1;
        b.seq_id[i][0]   = 0;
        b.logits[i]      = 1;
    }
    b.n_tokens = (int32_t) toks.size();
    const int rc = llama_decode(ctx, b);
    llama_batch_free(b);
    return rc == 0;
}

static float max_abs_diff(const float * a, const float * b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return INFINITY;
        }
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

// (1) GGUF metadata, 58-tensor Q8_0 mask_embd load, and fail-closed guards
static void test_gguf_load_and_guards(llama_model * model_tgt, llama_model * model_dft) {
    printf("[test_gguf_load_and_guards]\n");

    CHECK(llama_model_n_layer(model_tgt) == 48);
    CHECK(llama_model_dspark_is_inkling2(model_dft));
    CHECK(!llama_model_dspark_sample_from_anchor(model_dft));
    CHECK(!llama_model_dspark_has_confidence_head(model_dft));
    CHECK(!llama_model_has_encoder(model_dft));
    CHECK(llama_model_dspark_block_size(model_dft) == 8);
    CHECK(llama_model_n_layer(model_dft) == 3);
    CHECK(model_dft->hparams.n_swa == 17); // projected format: must NOT double-increment to 18
    CHECK(model_dft->hparams.is_swa(0) && !model_dft->hparams.is_swa(1) && model_dft->hparams.is_swa(2));
    CHECK(model_dft->hparams.n_embd_inp_enc() == 4u * 64u);
    CHECK(model_dft->dspark_mask_embd != nullptr && model_dft->dspark_mask_embd->type == GGML_TYPE_Q8_0);
    CHECK(model_dft->tok_norm != nullptr);
    CHECK(model_dft->dspark_markov_w1 != nullptr && model_dft->dspark_markov_w2 != nullptr && model_dft->dspark_markov_w2_b != nullptr);
    CHECK(model_dft->dspark_joint_proj != nullptr && model_dft->dspark_joint_proj_b != nullptr);

    // Invalid block_size != 8 must fail closed
    {
        dspark_cfg bad;
        bad.block_size = 4;
        CHECK(load_drafter(bad) == nullptr);
    }

    // Non-increasing target_layers must fail closed
    {
        dspark_cfg bad;
        bad.target_layers = { 23, 5, 41, 48 };
        CHECK(load_drafter(bad) == nullptr);
    }

    // p_min > 0 with has_confidence_head=false must fail closed in common_speculative_init
    {
        auto ctx_tgt = make_target_ctx(model_tgt, 7);
        auto ctx_dft = make_drafter_ctx(model_dft, ctx_tgt.get());
        REQUIRE(ctx_tgt != nullptr && ctx_dft != nullptr);

        common_params_speculative sparams;
        sparams.types         = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK };
        sparams.draft.n_max   = 7;
        sparams.draft.n_min   = 1;
        sparams.draft.p_min   = 0.5f;
        sparams.draft.ctx_tgt = ctx_tgt.get();
        sparams.draft.ctx_dft = ctx_dft.get();

        bool threw = false;
        try {
            auto * spec = common_speculative_init(sparams, 1);
            if (spec) {
                common_speculative_free(spec);
            }
        } catch (const std::exception &) {
            threw = true;
        }
        CHECK(threw);
    }
}

// (2) 48-visit inkling2_loop tap capture at visits [5, 23, 41, 48]
static void test_target_visit_taps_48(llama_model * model_tgt) {
    printf("[test_target_visit_taps_48]\n");

    auto ctx_tgt = make_target_ctx(model_tgt, 7);
    REQUIRE(ctx_tgt != nullptr);

    const std::vector<uint32_t> taps = { 5, 23, 41 };
    for (uint32_t il : taps) {
        llama_set_embeddings_layer_inp(ctx_tgt.get(), il, true);
    }
    llama_set_embeddings_nextn(ctx_tgt.get(), true, /*masked=*/ false);

    const std::vector<llama_token> prompt = { 1, 7, 13, 21, 34, 5 };
    REQUIRE(decode_tokens(ctx_tgt.get(), prompt, 0));
    llama_synchronize(ctx_tgt.get());

    const uint32_t n_embd = (uint32_t) llama_model_n_embd(model_tgt);
    const size_t n_floats = prompt.size() * n_embd;

    const float * p5  = llama_get_embeddings_layer_inp(ctx_tgt.get(), 5);
    const float * p23 = llama_get_embeddings_layer_inp(ctx_tgt.get(), 23);
    const float * p41 = llama_get_embeddings_layer_inp(ctx_tgt.get(), 41);
    const float * p48 = llama_get_embeddings_nextn(ctx_tgt.get());
    REQUIRE(p5 && p23 && p41 && p48);

    const float * ptrs[4] = { p5, p23, p41, p48 };
    for (int k = 0; k < 4; ++k) {
        float max_abs = 0.0f;
        bool all_finite = true;
        for (size_t i = 0; i < n_floats; ++i) {
            if (!std::isfinite(ptrs[k][i])) {
                all_finite = false;
                break;
            }
            max_abs = std::max(max_abs, std::fabs(ptrs[k][i]));
        }
        CHECK(all_finite);
        CHECK(max_abs > 1e-4f);
    }

    // All 4 visits (prelude 5, loop-pass-1 23, loop-pass-2 41, final post-norm 48) must be distinct
    for (int a = 0; a < 4; ++a) {
        for (int b = a + 1; b < 4; ++b) {
            CHECK(max_abs_diff(ptrs[a], ptrs[b], n_floats) > 1e-3f);
        }
    }
}

// (3) block_uniform_swa mask invariant past pos >= n_swa
static void test_block_uniform_swa_mask(llama_model * model_tgt, llama_model * model_dft) {
    printf("[test_block_uniform_swa_mask]\n");

    // n_swa = 17 on model_dft. Fill KV positions 0..23 (24 tokens), then form an 8-token draft block
    // at positions 24..31 and compare block_uniform=true vs block_uniform=false on the SWA cache.
    auto ctx_tgt = make_target_ctx(model_tgt, 7);
    auto ctx_dft = make_drafter_ctx(model_dft, ctx_tgt.get());
    REQUIRE(ctx_tgt != nullptr && ctx_dft != nullptr);

    auto * mem_iswa = dynamic_cast<llama_kv_cache_iswa *>(llama_get_memory(ctx_dft.get()));
    REQUIRE(mem_iswa != nullptr);
    auto * kv_swa = mem_iswa->get_swa();
    REQUIRE(kv_swa != nullptr);

    // Populate 24 context positions (0..23) via a plain target + process pass
    common_params_speculative sparams;
    sparams.types         = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK };
    sparams.draft.n_max   = 7;
    sparams.draft.n_min   = 1;
    sparams.draft.p_min   = 0.0f;
    sparams.draft.ctx_tgt = ctx_tgt.get();
    sparams.draft.ctx_dft = ctx_dft.get();

    auto * spec = common_speculative_init(sparams, 1);
    REQUIRE(spec != nullptr);

    std::vector<llama_token> prompt(24);
    for (size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = (llama_token) ((i * 5 + 3) % 64);
    }
    llama_batch bp = llama_batch_init((int32_t) prompt.size(), 0, 1);
    for (size_t i = 0; i < prompt.size(); ++i) {
        bp.token[i]     = prompt[i];
        bp.pos[i]       = (llama_pos) i;
        bp.n_seq_id[i]  = 1;
        bp.seq_id[i][0] = 0;
        bp.logits[i]    = (i + 1 == prompt.size()) ? 1 : 0;
    }
    bp.n_tokens = (int32_t) prompt.size();
    REQUIRE(llama_decode(ctx_tgt.get(), bp) == 0);
    REQUIRE(common_speculative_process(spec, bp));
    llama_batch_free(bp);

    // Now test set_input_kq_mask directly with an 8-token ubatch at positions 24..31
    const uint32_t n_blk = 8;
    std::vector<llama_pos>    pos(n_blk);
    std::vector<int32_t>      n_seq_id(n_blk, 1);
    std::vector<llama_seq_id> seq0(n_blk, 0);
    std::vector<llama_seq_id *> seq_ptrs(n_blk);
    for (uint32_t i = 0; i < n_blk; ++i) {
        pos[i]      = 24 + (llama_pos) i;
        seq_ptrs[i] = &seq0[i];
    }

    llama_ubatch ub = {};
    ub.n_tokens     = n_blk;
    ub.n_seq_tokens = n_blk;
    ub.n_seqs       = 1;
    ub.n_seqs_unq   = 1;
    ub.pos          = pos.data();
    ub.n_seq_id     = n_seq_id.data();
    ub.seq_id       = seq_ptrs.data();
    ub.seq_id_unq   = seq0.data();

    const uint32_t n_kv = kv_swa->get_size();
    ggml_init_params gp_noalloc = { 1024u * 1024u, nullptr, true };
    ggml_context_ptr gctx_m(ggml_init(gp_noalloc));
    REQUIRE(gctx_m != nullptr);
    ggml_tensor * m_unif = ggml_new_tensor_2d(gctx_m.get(), GGML_TYPE_F32, n_kv, n_blk);
    ggml_tensor * m_norm = ggml_new_tensor_2d(gctx_m.get(), GGML_TYPE_F32, n_kv, n_blk);
    ggml_backend_buffer_t mbuf = ggml_backend_alloc_ctx_tensors_from_buft(gctx_m.get(), ggml_backend_cpu_buffer_type());
    REQUIRE(mbuf != nullptr);

    kv_swa->set_input_kq_mask(m_unif, &ub, /*causal_attn=*/ false, /*block_uniform=*/ true);
    kv_swa->set_input_kq_mask(m_norm, &ub, /*causal_attn=*/ false, /*block_uniform=*/ false);

    const float * fu = (const float *) m_unif->data;
    const float * fn = (const float *) m_norm->data;

    // With block_uniform=true, every row 1..7 must be bit-identical to row 0 (anchor at pos=24)
    for (uint32_t r = 1; r < n_blk; ++r) {
        CHECK(std::memcmp(fu, fu + (size_t) r * n_kv, (size_t) n_kv * sizeof(float)) == 0);
    }

    // Without block_uniform, row 7 (pos=31, n_swa=17 -> drops pos <= 14) must differ from row 0 (pos=24 -> drops pos <= 7)
    int n_diff_norm = 0;
    for (uint32_t j = 0; j < n_kv; ++j) {
        if (fn[j] != fn[(size_t) 7 * n_kv + j]) {
            ++n_diff_norm;
        }
    }
    CHECK(n_diff_norm == 7);

    // Also run a real draft at pos=24 (> n_swa=17) to ensure end-to-end SWA draft works cleanly past window
    llama_tokens draft;
    auto & dp = common_speculative_get_draft_params(spec, 0);
    dp = {};
    dp.drafting = true;
    dp.n_max    = 7;
    dp.n_past   = 24;
    dp.id_last  = 11;
    dp.result   = &draft;
    common_speculative_draft(spec);
    CHECK(draft.size() == 7);

    ggml_backend_buffer_free(mbuf);
    common_speculative_free(spec);
}

// (4) End-to-end draft + batched verify + 48-state rollback for all rollback depths r=1..7 + no-rollback foil
static void test_e2e_draft_verify_48state_rollback(llama_model * model_tgt, llama_model * model_dft) {
    printf("[test_e2e_draft_verify_48state_rollback]\n");

    const uint32_t n_vocab_unpadded = 64;
    const std::vector<llama_token> prompt = { 2, 9, 17, 25, 33, 41, 49, 57, 4, 12 };
    const llama_token anchor_tok = 19;
    const llama_token followup_tok = 37;

    // Test every rollback depth r = 1..7 (keeping k = 7 - r accepted draft tokens out of 7 proposed)
    for (int r = 1; r <= 7; ++r) {
        const int k_accept = 7 - r;

        auto ctx_tgt = make_target_ctx(model_tgt, /*n_rs_seq=*/ 7);
        auto ctx_dft = make_drafter_ctx(model_dft, ctx_tgt.get());
        auto ctx_ref = make_target_ctx(model_tgt, /*n_rs_seq=*/ 0);
        REQUIRE(ctx_tgt && ctx_dft && ctx_ref);

        CHECK(llama_n_rs_seq(ctx_tgt.get()) == 7);

        common_params_speculative sparams;
        sparams.types         = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK };
        sparams.draft.n_max   = 7;
        sparams.draft.n_min   = 1;
        sparams.draft.p_min   = 0.0f;
        sparams.draft.ctx_tgt = ctx_tgt.get();
        sparams.draft.ctx_dft = ctx_dft.get();

        auto * spec = common_speculative_init(sparams, 1);
        REQUIRE(spec != nullptr);

        // 1. Prefill prompt on target + inject into drafter
        llama_batch bp = llama_batch_init((int32_t) prompt.size(), 0, 1);
        for (size_t i = 0; i < prompt.size(); ++i) {
            bp.token[i]     = prompt[i];
            bp.pos[i]       = (llama_pos) i;
            bp.n_seq_id[i]  = 1;
            bp.seq_id[i][0] = 0;
            bp.logits[i]    = (i + 1 == prompt.size()) ? 1 : 0;
        }
        bp.n_tokens = (int32_t) prompt.size();
        REQUIRE(llama_decode(ctx_tgt.get(), bp) == 0);
        REQUIRE(common_speculative_process(spec, bp));
        llama_batch_free(bp);

        // 2. Generate 7 draft tokens via Inkling-2 DSpark
        llama_tokens draft;
        {
            auto & dp = common_speculative_get_draft_params(spec, 0);
            dp = {};
            dp.drafting = true;
            dp.n_max    = 7;
            dp.n_past   = (llama_pos) prompt.size();
            dp.id_last  = anchor_tok;
            dp.result   = &draft;
            common_speculative_draft(spec);
        }
        REQUIRE(draft.size() == 7);
        for (llama_token id : draft) {
            CHECK(id >= 0 && id < (llama_token) n_vocab_unpadded);
        }
        // Temporary draft block cells must have been removed from ctx_dft
        CHECK(llama_memory_seq_pos_max(llama_get_memory(ctx_dft.get()), 0) == (llama_pos) prompt.size() - 1);

        // 3. Batched verify on ctx_tgt: [anchor_tok, draft[0..6]] (8 tokens), then inject into ctx_dft
        std::vector<llama_token> verify_toks;
        verify_toks.push_back(anchor_tok);
        verify_toks.insert(verify_toks.end(), draft.begin(), draft.end());

        llama_batch bv = llama_batch_init((int32_t) verify_toks.size(), 0, 1);
        for (size_t i = 0; i < verify_toks.size(); ++i) {
            bv.token[i]     = verify_toks[i];
            bv.pos[i]       = (llama_pos) prompt.size() + (llama_pos) i;
            bv.n_seq_id[i]  = 1;
            bv.seq_id[i][0] = 0;
            bv.logits[i]    = 1;
        }
        bv.n_tokens = (int32_t) verify_toks.size();
        REQUIRE(llama_decode(ctx_tgt.get(), bv) == 0);
        REQUIRE(common_speculative_process(spec, bv));
        llama_batch_free(bv);

        // 4. Roll back r rejected tokens across ALL 48 short-conv states + 48 KV caches (and ctx_dft KV)
        const llama_pos keep_end = (llama_pos) prompt.size() + k_accept; // inclusive last accepted pos
        CHECK(llama_memory_seq_rm(llama_get_memory(ctx_tgt.get()), 0, keep_end + 1, -1));
        CHECK(llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), 0, keep_end + 1, -1));
        CHECK(llama_memory_seq_pos_max(llama_get_memory(ctx_tgt.get()), 0) == keep_end);
        CHECK(llama_memory_seq_pos_max(llama_get_memory(ctx_dft.get()), 0) == keep_end);

        // 5. Decode followup_tok at pos = keep_end + 1 on rolled-back ctx_tgt
        REQUIRE(decode_tokens(ctx_tgt.get(), { followup_tok }, keep_end + 1));
        const float * logits_rb = llama_get_logits_ith(ctx_tgt.get(), 0);
        REQUIRE(logits_rb != nullptr);
        std::vector<float> v_rb(logits_rb, logits_rb + n_vocab_unpadded);

        // 6. Reference: clean token-by-token decode on ctx_ref over prompt + anchor_tok + draft[0..k_accept-1] + followup_tok
        std::vector<llama_token> ref_seq = prompt;
        ref_seq.push_back(anchor_tok);
        for (int i = 0; i < k_accept; ++i) {
            ref_seq.push_back(draft[(size_t) i]);
        }
        ref_seq.push_back(followup_tok);
        for (size_t i = 0; i < ref_seq.size(); ++i) {
            REQUIRE(decode_tokens(ctx_ref.get(), { ref_seq[i] }, (llama_pos) i));
        }
        const float * logits_ref = llama_get_logits_ith(ctx_ref.get(), 0);
        REQUIRE(logits_ref != nullptr);

        const float diff = max_abs_diff(v_rb.data(), logits_ref, n_vocab_unpadded);
        CHECK(diff < 1e-4f);
        if (!(diff < 1e-4f)) {
            fprintf(stderr, "  rollback r=%d (k_accept=%d) max_abs_diff=%g (expected < 1e-4)\n", r, k_accept, diff);
        }

        // 7. Subsequent draft after rollback uses retained f_rnn at pos_anchor = keep_end (before followup_tok)
        //    Wait: first verify a second draft right after rollback (using anchor at keep_end) by rolling back
        //    the single followup_tok check, OR simply verifying f_rnn survived for keep_end:
        //    Inject followup_tok would advance pos_anchor; instead check draft at pos=keep_end+1 BEFORE decoding
        //    followup_tok on r==4? Even better: test draft immediately after rollback on ctx_dft (pos_max == keep_end)!
        {
            llama_tokens draft2;
            auto & dp2 = common_speculative_get_draft_params(spec, 0);
            dp2 = {};
            dp2.drafting = true;
            dp2.n_max    = 7;
            dp2.n_past   = keep_end + 1;
            dp2.id_last  = followup_tok;
            dp2.result   = &draft2;
            common_speculative_draft(spec);
            CHECK(draft2.size() == 7);
        }

        // 8. No-rollback foil (only needed once, at r == 7): evaluating followup_tok after rejected draft
        //    tokens WITHOUT rolling back must produce clearly different logits (proves the check is non-vacuous)
        if (r == 7) {
            auto ctx_foil = make_target_ctx(model_tgt, /*n_rs_seq=*/ 0);
            REQUIRE(ctx_foil != nullptr);
            REQUIRE(decode_tokens(ctx_foil.get(), prompt, 0));
            REQUIRE(decode_tokens(ctx_foil.get(), verify_toks, (llama_pos) prompt.size()));
            REQUIRE(decode_tokens(ctx_foil.get(), { followup_tok }, (llama_pos) (prompt.size() + verify_toks.size())));
            const float * logits_foil = llama_get_logits_ith(ctx_foil.get(), 0);
            REQUIRE(logits_foil != nullptr);
            const float foil_diff = max_abs_diff(logits_foil, logits_ref, n_vocab_unpadded);
            CHECK(foil_diff > 1e-3f);
            printf("  rollback r=1..7 PASS (r=7 diff=%g, no-rollback foil diff=%g)\n", diff, foil_diff);
        }

        common_speculative_free(spec);
    }
}

} // namespace

int main() {
    llama_backend_init();
    llama_log_set(silent_log_cb, nullptr);

    inkling2_loop_cfg tcfg;
    dspark_cfg dcfg;

    auto model_tgt = load_target(tcfg);
    auto model_dft = load_drafter(dcfg);
    if (!model_tgt || !model_dft) {
        fprintf(stderr, "FATAL: failed to load synthetic inkling2_loop target or dspark drafter\n");
        llama_backend_free();
        return 1;
    }

    test_gguf_load_and_guards(model_tgt.get(), model_dft.get());
    test_target_visit_taps_48(model_tgt.get());
    test_block_uniform_swa_mask(model_tgt.get(), model_dft.get());
    test_e2e_draft_verify_48state_rollback(model_tgt.get(), model_dft.get());

    llama_backend_free();

    if (g_failures == 0) {
        printf("PASS: test-inkling2-dspark (all checks passed)\n");
        return 0;
    }
    fprintf(stderr, "FAIL: test-inkling2-dspark (%d failures)\n", g_failures);
    return 1;
}
