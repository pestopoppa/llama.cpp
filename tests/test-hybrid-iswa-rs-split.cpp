// Unit test for C26-ABI-BUG-2: llama_memory_hybrid_iswa sequential ubatch split guard.
//
// Verifies that when unified KV is enabled AND recurrent rollback snapshots are active
// (n_rs_seq > 0), llama_memory_hybrid_iswa::init_batch forces sequential equal splitting
// (!unified || n_rs_seq > 0) matching llama_memory_hybrid and llama_memory_hybrid_idx.
//
// Without || n_rs_seq > 0, a non-contiguous multi-sequence batch (e.g. {seq 0, seq 2} while
// seq 1 holds live rollback snapshots) merges into a single non-sequential ubatch, causing
// llama_memory_recurrent::find_slot to swap cell 1 (seq 1) with cell 2 (seq 2) and zero
// seq 1's rollback snapshot bound (C8-NP4-GARBAGE).

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"

#include "llama-arch.h"
#include "llama-batch.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-model.h"
#include "llama-model-saver.h"

#include <cstdint>
#include <cstdio>
#include <memory>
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

struct file_closer {
    void operator()(FILE * f) const {
        if (f != nullptr) {
            std::fclose(f);
        }
    }
};

using unique_file = std::unique_ptr<FILE, file_closer>;

static llama_model_ptr make_synthetic_inkling2_model() {
    unique_file f(std::tmpfile());
    if (!f) {
        return nullptr;
    }

    const uint32_t n_layer             = 2;
    const uint32_t n_embd              = 128;
    const uint32_t n_head              = 4;
    const uint32_t n_head_kv           = 2;
    const uint32_t hd                  = n_embd / n_head;
    const uint32_t n_relative          = 4;
    const uint32_t n_relative_extent   = 16;
    const uint32_t n_swa               = 8;
    const uint32_t n_shortconv_l_cache = 4;
    const uint32_t n_expert            = 4;
    const uint32_t n_expert_used       = 2;
    const uint32_t n_ff_exp            = 32;
    const uint32_t n_vocab_unpadded    = 64;
    const uint32_t n_vocab_padded      = 66;

    gguf_context_ptr gctx_meta(gguf_init_empty());
    if (!gctx_meta) {
        return nullptr;
    }

    llama_model_saver ms(LLM_ARCH_INKLING2, gctx_meta.get());
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,         llm_arch_name(LLM_ARCH_INKLING2));
    ms.add_kv(LLM_KV_GENERAL_NAME,                 "synthetic-inkling2-hybrid-iswa-rs-test");
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,               uint32_t(256));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,             n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                  n_layer);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,         n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,      n_head_kv);
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,         hd);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,       hd);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_RELATIVE_LENGTH,    n_relative);
    ms.add_kv(LLM_KV_ATTENTION_RELATIVE_EXTENT,    n_relative_extent);
    ms.add_kv(LLM_KV_ATTENTION_QK_CLIP,            1.0f);
    ms.add_kv(LLM_KV_ATTENTION_RELATIVE_CLIP,      1.0f);
    ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_FLOOR,    uint32_t(8192));
    ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_ALPHA,    0.1f);
    ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,          uint32_t(1));
    ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,            n_shortconv_l_cache);
    ms.add_kv(LLM_KV_VOCAB_SIZE,                   n_vocab_padded);
    ms.add_kv(LLM_KV_VOCAB_SIZE_UNPADDED,          n_vocab_unpadded);
    ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,         0.2f);
    ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA,  0.3f);
    ms.add_kv(LLM_KV_EXPERT_COUNT,                 n_expert);
    ms.add_kv(LLM_KV_EXPERT_USED_COUNT,            n_expert_used);
    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,   n_ff_exp);
    ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,         8.0f);
    ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,      30.0f);
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,     n_swa);

    std::vector<uint8_t> swa_pattern = { 1, 0 };
    gguf_set_arr_data(
        gctx_meta.get(),
        LLM_KV(LLM_ARCH_INKLING2)(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN).c_str(),
        GGUF_TYPE_BOOL,
        swa_pattern.data(),
        swa_pattern.size());

    ms.add_kv(LLM_KV_TOKENIZER_MODEL, "gpt2");
    ms.add_kv(LLM_KV_TOKENIZER_PRE,   "inkling2");
    std::vector<std::string> tokens(n_vocab_unpadded);
    for (uint32_t i = 0; i < n_vocab_unpadded; ++i) {
        tokens[i] = "tok_" + std::to_string(i);
    }
    ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokens);
    ms.add_kv(LLM_KV_TOKENIZER_MERGES, std::vector<std::string>{"tok_0 tok_1"});

    ggml_init_params gparams = { 16u * 1024u * 1024u, nullptr, false };
    ggml_context_ptr gctx(ggml_init(gparams));
    if (!gctx) {
        return nullptr;
    }

    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-0.02f, 0.02f);

    auto add_tensor_nd = [&](const std::string & name, const std::vector<int64_t> & ne) {
        ggml_tensor * t = nullptr;
        if (ne.size() == 1) {
            t = ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, ne[0]);
        } else if (ne.size() == 2) {
            t = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, ne[0], ne[1]);
        } else {
            t = ggml_new_tensor_3d(gctx.get(), GGML_TYPE_F32, ne[0], ne[1], ne[2]);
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
    add_tensor_nd(tn(LLM_TENSOR_TOKEN_EMBD,       "weight").str(),    { (int64_t) n_embd, (int64_t) n_vocab_padded });
    add_tensor_nd(tn(LLM_TENSOR_TOKEN_EMBD_NORM,  "weight", 0).str(), { (int64_t) n_embd });
    add_tensor_nd(tn(LLM_TENSOR_OUTPUT,           "weight").str(),    { (int64_t) n_embd, (int64_t) n_vocab_padded });
    add_tensor_nd(tn(LLM_TENSOR_OUTPUT_NORM,      "weight").str(),    { (int64_t) n_embd });
    add_tensor_nd(tn(LLM_TENSOR_OUTPUT_RES_QUERY, "weight").str(),    { (int64_t) n_embd });

    for (uint32_t i = 0; i < n_layer; ++i) {
        const bool swa = swa_pattern[i] != 0;
        const int64_t extent = swa ? n_swa : n_relative_extent;
        const int il = (int) i;

        add_tensor_nd(tn(LLM_TENSOR_ATTN_Q,         "weight", il).str(), { (int64_t) n_embd, (int64_t) (n_head * hd) });
        add_tensor_nd(tn(LLM_TENSOR_ATTN_K,         "weight", il).str(), { (int64_t) n_embd, (int64_t) (n_head_kv * hd) });
        add_tensor_nd(tn(LLM_TENSOR_ATTN_V,         "weight", il).str(), { (int64_t) n_embd, (int64_t) (n_head_kv * hd) });
        add_tensor_nd(tn(LLM_TENSOR_ATTN_OUT,       "weight", il).str(), { (int64_t) (n_head * hd), (int64_t) n_embd });
        add_tensor_nd(tn(LLM_TENSOR_ATTN_GATE,      "weight", il).str(), { (int64_t) n_embd, (int64_t) (n_head * hd) });
        add_tensor_nd(tn(LLM_TENSOR_ATTN_REL,       "weight", il).str(), { (int64_t) n_embd, (int64_t) (n_head * n_relative) });
        add_tensor_nd(tn(LLM_TENSOR_ATTN_REL_BIAS,  "weight", il).str(), { (int64_t) n_relative, extent });
        add_tensor_nd(tn(LLM_TENSOR_ATTN_Q_CLIP,    "weight", il).str(), { (int64_t) hd, (int64_t) n_head });
        add_tensor_nd(tn(LLM_TENSOR_ATTN_REL_CLIP,  "weight", il).str(), { (int64_t) n_relative, (int64_t) n_head });
        add_tensor_nd(tn(LLM_TENSOR_ATTN_SINK_PROJ, "weight", il).str(), { (int64_t) n_embd, (int64_t) n_head });
        add_tensor_nd(tn(LLM_TENSOR_ATTN_K_CONV,    "weight", il).str(), { (int64_t) n_shortconv_l_cache, (int64_t) (n_head_kv * hd) });
        add_tensor_nd(tn(LLM_TENSOR_ATTN_V_CONV,    "weight", il).str(), { (int64_t) n_shortconv_l_cache, (int64_t) (n_head_kv * hd) });
        add_tensor_nd(tn(LLM_TENSOR_ATTN_POST_CONV, "weight", il).str(), { (int64_t) n_shortconv_l_cache, (int64_t) n_embd });
        add_tensor_nd(tn(LLM_TENSOR_FFN_POST_CONV,  "weight", il).str(), { (int64_t) n_shortconv_l_cache, (int64_t) n_embd });

        if (swa) {
            add_tensor_nd(tn(LLM_TENSOR_ATTN_NORM, "weight", il).str(), { (int64_t) n_embd });
        } else {
            add_tensor_nd(tn(LLM_TENSOR_ATTN_Q_INP_NORM,  "weight", il).str(), { (int64_t) n_embd });
            add_tensor_nd(tn(LLM_TENSOR_ATTN_K_INP_NORM,  "weight", il).str(), { (int64_t) n_embd });
            add_tensor_nd(tn(LLM_TENSOR_ATTN_V_INP_NORM,  "weight", il).str(), { (int64_t) n_embd });
            add_tensor_nd(tn(LLM_TENSOR_ATTN_K_CONV_PROJ, "weight", il).str(), { (int64_t) n_embd, (int64_t) (n_shortconv_l_cache * n_head_kv) });
            add_tensor_nd(tn(LLM_TENSOR_ATTN_V_CONV_PROJ, "weight", il).str(), { (int64_t) n_embd, (int64_t) (n_shortconv_l_cache * n_head_kv) });
        }
        if (i > 0) {
            add_tensor_nd(tn(LLM_TENSOR_ATTN_RES_QUERY, "weight", il).str(), { (int64_t) n_embd, swa ? 1 : 3 });
        }
        add_tensor_nd(tn(LLM_TENSOR_FFN_RES_QUERY,    "weight", il).str(), { (int64_t) n_embd });
        add_tensor_nd(tn(LLM_TENSOR_FFN_NORM,         "weight", il).str(), { (int64_t) n_embd });
        add_tensor_nd(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", il).str(), { (int64_t) n_embd, (int64_t) n_expert });
        add_tensor_nd(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   il).str(), { (int64_t) n_expert });
        add_tensor_nd(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", il).str(), { (int64_t) n_embd, (int64_t) (2 * n_ff_exp), (int64_t) n_expert });
        add_tensor_nd(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", il).str(), { (int64_t) n_ff_exp, (int64_t) n_embd, (int64_t) n_expert });
    }

    if (!gguf_write_to_file_ptr(gctx_meta.get(), f.get(), false)) {
        return nullptr;
    }
    std::fflush(f.get());
    std::rewind(f.get());

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t devs[] = { cpu_dev, nullptr };

    llama_model_params mparams = llama_model_default_params();
    mparams.use_mmap = false;
    mparams.devices  = devs;

    return llama_model_ptr(llama_model_load_from_file_ptr(f.get(), mparams));
}

struct batch_builder {
    std::vector<llama_token>   tokens;
    std::vector<llama_pos>     pos;
    std::vector<int32_t>       n_seq_id;
    std::vector<llama_seq_id>  seq_storage;
    std::vector<llama_seq_id *> seq_ptrs;
    std::vector<int8_t>        logits;

    void add(llama_token tok, llama_pos p, llama_seq_id seq_id) {
        tokens.push_back(tok);
        pos.push_back(p);
        n_seq_id.push_back(1);
        seq_storage.push_back(seq_id);
        logits.push_back(1);
    }

    llama_batch build() {
        seq_ptrs.resize(seq_storage.size());
        for (size_t i = 0; i < seq_storage.size(); ++i) {
            seq_ptrs[i] = &seq_storage[i];
        }
        llama_batch b = {};
        b.n_tokens = (int32_t) tokens.size();
        b.token    = tokens.data();
        b.pos      = pos.data();
        b.n_seq_id = n_seq_id.data();
        b.seq_id   = seq_ptrs.data();
        b.logits   = logits.data();
        return b;
    }
};

struct split_trace {
    uint32_t n_ubatches = 0;
    bool all_sequential = true;
    std::vector<std::vector<llama_seq_id>> ubatch_seqs;
};

static split_trace apply_batch_and_trace(
        llama_memory_hybrid_iswa & mem,
        const llama_vocab & vocab,
        uint32_t n_embd,
        uint32_t n_seq_max,
        uint32_t n_ubatch,
        batch_builder & bb,
        bool & ok_out) {
    split_trace tr;
    ok_out = false;

    llama_batch batch = bb.build();
    llama_batch_allocr balloc(1);
    if (!balloc.init(batch, vocab, &mem, n_embd, n_seq_max, /*output_all=*/false)) {
        return tr;
    }

    auto mctx = mem.init_batch(balloc, n_ubatch, /*embd_all=*/false);
    if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
        return tr;
    }

    do {
        const llama_ubatch & ub = mctx->get_ubatch();
        std::vector<llama_seq_id> seqs;
        for (uint32_t s = 0; s < ub.n_seqs; ++s) {
            const llama_seq_id sid = ub.seq_id[s * ub.n_seq_tokens][0];
            if (!seqs.empty() && sid != seqs.back() + 1) {
                tr.all_sequential = false;
            }
            seqs.push_back(sid);
        }
        tr.ubatch_seqs.push_back(std::move(seqs));
        ++tr.n_ubatches;
        if (!mctx->apply()) {
            return tr;
        }
    } while (mctx->next());

    ok_out = true;
    return tr;
}

static void test_hybrid_iswa_rs_sequential_split(const llama_model & model) {
    printf("[test_hybrid_iswa_rs_sequential_split]\n");

    const llama_vocab * vocab = llama_model_get_vocab(&model);
    REQUIRE(vocab != nullptr);

    const uint32_t n_seq_max = 4;
    const uint32_t n_ubatch  = 32;
    const uint32_t n_rs_seq  = 4;

    // Case 1: unified = true, n_rs_seq = 4 -> non-contiguous {seq 0, seq 2} MUST split sequentially
    //         so cell 1 (seq 1) is never swapped and its rollback snapshots survive intact.
    {
        llama_memory_hybrid_iswa mem(
            model,
            GGML_TYPE_F16, GGML_TYPE_F16,
            /*v_trans   =*/ false,
            /*swa_full  =*/ false,
            /*kv_size   =*/ 256,
            /*n_ubatch  =*/ n_ubatch,
            /*n_pad     =*/ 1,
            GGML_TYPE_F32, GGML_TYPE_F32,
            /*rs_size   =*/ n_seq_max,
            /*n_seq_max =*/ n_seq_max,
            /*n_rs_seq  =*/ n_rs_seq,
            /*offload   =*/ false,
            /*unified   =*/ true,
            [](int32_t) { return true; },
            [](int32_t) { return true; });

        // Prefill seq 0, seq 1, seq 2 with 5 tokens (= n_rs_seq + 1) each -> pos_max = 4, rs_max = 4 on all three cells
        {
            batch_builder bb;
            for (llama_seq_id s = 0; s < 3; ++s) {
                for (llama_pos p = 0; p < 5; ++p) {
                    bb.add(1 + (llama_token) p, p, s);
                }
            }
            bool ok = false;
            const split_trace tr = apply_batch_and_trace(mem, *vocab, model.hparams.n_embd, n_seq_max, n_ubatch, bb, ok);
            REQUIRE(ok);
            CHECK(tr.n_ubatches == 1); // contiguous {0, 1, 2} still packs into 1 ubatch
            CHECK(tr.all_sequential);
        }

        // Verify batch with non-contiguous active slots {seq 0, seq 2} (seq 1 idle with live rollback snapshots)
        {
            batch_builder bb;
            for (llama_pos p = 5; p < 8; ++p) {
                bb.add(10 + (llama_token) p, p, 0);
            }
            for (llama_pos p = 5; p < 8; ++p) {
                bb.add(20 + (llama_token) p, p, 2);
            }
            bool ok = false;
            const split_trace tr = apply_batch_and_trace(mem, *vocab, model.hparams.n_embd, n_seq_max, n_ubatch, bb, ok);
            REQUIRE(ok);
            printf("  unified=1 n_rs_seq=%u {seq 0, seq 2}: n_ubatches=%u all_sequential=%d\n",
                    n_rs_seq, tr.n_ubatches, (int) tr.all_sequential);
            CHECK(tr.all_sequential);
            CHECK(tr.n_ubatches == 2);
        }

        // Critical C8-NP4-GARBAGE proof: seq 1's rollback snapshot bound (rs_max=4) must NOT have been wiped
        // by a cell swap between cell 1 and cell 2. Rolling back 3 tokens (pos 4 -> 1) must succeed.
        const bool rm_seq1 = mem.seq_rm(1, 2, -1);
        printf("  seq_rm(seq=1, p0=2, -1) after {0,2} batch: %s (pos_max=%d)\n",
                rm_seq1 ? "OK" : "REFUSED", (int) mem.seq_pos_max(1));
        CHECK(rm_seq1);
        CHECK(mem.seq_pos_max(1) == 1);

        // Active seq 0 and seq 2 must also roll back cleanly
        CHECK(mem.seq_rm(0, 6, -1));
        CHECK(mem.seq_pos_max(0) == 5);
        CHECK(mem.seq_rm(2, 6, -1));
        CHECK(mem.seq_pos_max(2) == 5);
    }

    // Case 2: unified = true, n_rs_seq = 0 -> non-regression: non-contiguous {seq 0, seq 2}
    //         still packs into 1 ubatch when rollback snapshots are disabled.
    {
        llama_memory_hybrid_iswa mem(
            model,
            GGML_TYPE_F16, GGML_TYPE_F16,
            /*v_trans   =*/ false,
            /*swa_full  =*/ false,
            /*kv_size   =*/ 256,
            /*n_ubatch  =*/ n_ubatch,
            /*n_pad     =*/ 1,
            GGML_TYPE_F32, GGML_TYPE_F32,
            /*rs_size   =*/ n_seq_max,
            /*n_seq_max =*/ n_seq_max,
            /*n_rs_seq  =*/ 0,
            /*offload   =*/ false,
            /*unified   =*/ true,
            [](int32_t) { return true; },
            [](int32_t) { return true; });

        batch_builder bb;
        for (llama_pos p = 0; p < 3; ++p) {
            bb.add(1 + (llama_token) p, p, 0);
        }
        for (llama_pos p = 0; p < 3; ++p) {
            bb.add(5 + (llama_token) p, p, 2);
        }
        bool ok = false;
        const split_trace tr = apply_batch_and_trace(mem, *vocab, model.hparams.n_embd, n_seq_max, n_ubatch, bb, ok);
        REQUIRE(ok);
        printf("  unified=1 n_rs_seq=0 {seq 0, seq 2}: n_ubatches=%u\n", tr.n_ubatches);
        CHECK(tr.n_ubatches == 1);
    }
}

} // namespace

int main() {
    ggml_backend_load_all();
    llama_backend_init();

    llama_model_ptr model = make_synthetic_inkling2_model();
    if (!model) {
        fprintf(stderr, "FAIL: could not construct synthetic inkling2 model\n");
        llama_backend_free();
        return 1;
    }

    test_hybrid_iswa_rs_sequential_split(*model);

    llama_backend_free();

    if (g_failures > 0) {
        fprintf(stderr, "test-hybrid-iswa-rs-split: FAILED (%d failures)\n", g_failures);
        return 1;
    }

    printf("test-hybrid-iswa-rs-split: PASSED\n");
    return 0;
}
