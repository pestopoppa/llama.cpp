// LLAMA-DSV4-CACHE-CLEAR-COMPRESSED-1 -- 2-slot interleaving regression for the DSV4 KV cache (CPU, no weights file).
//
// Two bugs are covered, both backported from upstream:
//
//  * PR #26756: llama_kv_cache_dsv4::state_read(seq_id) cleared the compressed caches (kv_csa / kv_hca /
//    kv_lid / kv_lid_b) of EVERY stream with clear(true) before reading one sequence. Restoring slot 1
//    silently wiped slot 0's compressed K rows. The fix clears only the target seq (clear_compressed(seq_id)).
//  * PR #31368: seq_rm accepted any value-level rollback up to n_rs_seq, whether or not the last ubatch of the
//    seq actually wrote that snapshot. It must now be bounded by rs_max = min(n tokens of the last ubatch, n_rs_seq).
//
// For both q8_0 and f16 K/V caches the test builds a tiny synthetic DeepSeek-V4 model (ratios 4 and 128 so the
// CSA, HCA and lightning-indexer caches are all populated), prefills two slots in one interleaved batch, and checks:
//   - seq 0's serialized state is byte-identical across seq 1 state_read / seq_rm(-1,-1) (clear_compressed) /
//     decode + rollback,
//   - rollbacks past the last ubatch's snapshots are refused, valid ones accepted,
//   - continuation logits and post-continuation cache state of both slots are bit-identical to a reference.

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"

#include "../src/llama-arch.h"
#include "../src/llama-model-saver.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

static int g_failures = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

#define REQUIRE(cond)                                                              \
    do {                                                                           \
        if (!(cond)) {                                                             \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
            ++g_failures;                                                          \
            return;                                                                \
        }                                                                          \
    } while (0)

static constexpr uint32_t N_VOCAB   = 128;
static constexpr uint32_t N_EMBD    = 128;
static constexpr uint32_t N_HEAD    = 2;
static constexpr uint32_t HEAD_DIM  = 64;
static constexpr uint32_t N_LAYER   = 3;
static constexpr uint32_t N_CTX     = 512;
static constexpr uint32_t N_RS_SEQ  = 4;
static constexpr uint32_t N_PROMPT  = 270; // > 2*128: two HCA rows and plenty of CSA rows per slot
// logits are compared to reduction-order noise only (the other slot's length changes n_kv padding); the serialized
// cache state is compared byte-exact. Without the #26756 fix seq 0 drifts by ~0.7 here.
static constexpr float    LOGIT_TOL = 1e-5f;

static void set_tensor_data(ggml_tensor * tensor, void * userdata) {
    size_t seed = *(const size_t *) userdata;
    seed ^= std::hash<std::string>{}(tensor->name);
    std::mt19937 gen(seed);
    const bool is_norm = strstr(tensor->name, "norm") != nullptr;
    std::normal_distribution<float> dis(is_norm ? 1.0f : 0.0f, is_norm ? 1.0e-2f : 5.0e-2f);

    const int64_t ne = ggml_nelements(tensor);
    if (tensor->type == GGML_TYPE_F32) {
        std::vector<float> tmp(ne);
        for (auto & v : tmp) {
            v = dis(gen);
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(ne);
        for (auto & v : tmp) {
            v = ggml_fp32_to_fp16(dis(gen));
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("unexpected tensor type for %s", tensor->name);
    }
}

static gguf_context_ptr make_dsv4_gguf() {
    gguf_context_ptr ret(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_DEEPSEEK4, ret.get());

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,      llm_arch_name(LLM_ARCH_DEEPSEEK4));
    ms.add_kv(LLM_KV_GENERAL_NAME,              "synthetic-dsv4-interleave-test");
    ms.add_kv(LLM_KV_VOCAB_SIZE,                N_VOCAB);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,            N_CTX);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,          N_EMBD);
    ms.add_kv(LLM_KV_BLOCK_COUNT,               N_LAYER);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,       uint32_t(128));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,      N_HEAD);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,   uint32_t(1));
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,      HEAD_DIM);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,    HEAD_DIM);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,      uint32_t(16));
    ms.add_kv(LLM_KV_ROPE_FREQ_BASE,            10000.0f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-6f);
    ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,     uint32_t(64));
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,  uint32_t(16));

    ms.add_kv(LLM_KV_EXPERT_COUNT,              uint32_t(4));
    ms.add_kv(LLM_KV_EXPERT_USED_COUNT,         uint32_t(2));
    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, uint32_t(64));
    ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT,       uint32_t(1));
    ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,      1.0f);
    ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,       true);
    ms.add_kv(LLM_KV_EXPERT_GATING_FUNC,        uint32_t(4)); // sqrtsoftplus
    ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,          10.0f);
    ms.add_kv(LLM_KV_SWIGLU_CLAMP_SHEXP,        10.0f);

    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, N_HEAD);
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, uint32_t(64));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,      uint32_t(8));

    ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,         uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,           uint32_t(32));
    ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,    160000.0f);
    ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,               uint32_t(4));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(4));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,             1e-6f);
    ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                     uint32_t(0));
    ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,            std::vector<uint32_t>{ 0, 4, 128 });

    ms.add_kv(LLM_KV_TOKENIZER_MODEL, "no_vocab");
    return ret;
}

static llama_model_ptr make_model(size_t seed) {
    gguf_context_ptr gctx = make_dsv4_gguf();

    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    std::vector<ggml_backend_dev_t> devs = { cpu, nullptr };

    llama_model_params mp = llama_model_default_params();
    mp.devices = devs.data();
    mp.progress_callback = [](float, void *) { return true; };

    return llama_model_ptr(llama_model_init_from_user(gctx.get(), set_tensor_data, &seed, mp));
}

static llama_context_ptr make_ctx(llama_model * model, ggml_type type_kv) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = N_CTX*2;
    cp.n_batch         = N_CTX*2;
    cp.n_ubatch        = N_CTX*2;
    cp.n_seq_max       = 2;
    cp.kv_unified      = false;
    cp.n_rs_seq        = N_RS_SEQ;
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    cp.type_k          = type_kv;
    cp.type_v          = type_kv;
    return llama_context_ptr(llama_init_from_model(model, cp));
}

static std::vector<uint8_t> seq_state(llama_context * ctx, llama_seq_id s) {
    std::vector<uint8_t> buf(llama_state_seq_get_size(ctx, s));
    const size_t n = llama_state_seq_get_data(ctx, buf.data(), buf.size(), s);
    buf.resize(n);
    return buf;
}

static bool seq_restore(llama_context * ctx, const std::vector<uint8_t> & blob, llama_seq_id s) {
    llama_memory_seq_rm(llama_get_memory(ctx), s, -1, -1);
    return llama_state_seq_set_data(ctx, blob.data(), blob.size(), s) == blob.size();
}

struct tok_at {
    llama_token  tok;
    llama_pos    pos;
    llama_seq_id seq;
};

// decodes the tokens in one batch, logits on the last token of each seq; returns per-seq logits (seq 0, seq 1)
static bool decode(llama_context * ctx, const std::vector<tok_at> & toks, std::vector<std::vector<float>> * out = nullptr) {
    llama_batch b = llama_batch_init((int32_t) toks.size(), 0, 1);
    int last[2] = { -1, -1 };
    for (size_t i = 0; i < toks.size(); ++i) {
        b.token[i]     = toks[i].tok;
        b.pos[i]       = toks[i].pos;
        b.n_seq_id[i]  = 1;
        b.seq_id[i][0] = toks[i].seq;
        b.logits[i]    = false;
        last[toks[i].seq] = (int) i;
    }
    for (int s = 0; s < 2; ++s) {
        if (last[s] >= 0) {
            b.logits[last[s]] = true;
        }
    }
    b.n_tokens = (int32_t) toks.size();
    const int rc = llama_decode(ctx, b);
    if (rc == 0 && out) {
        out->assign(2, {});
        for (int s = 0; s < 2; ++s) {
            if (last[s] >= 0) {
                const float * l = llama_get_logits_ith(ctx, last[s]);
                (*out)[s].assign(l, l + N_VOCAB);
            }
        }
    }
    llama_batch_free(b);
    return rc == 0;
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) {
        return 1e30f;
    }
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

static std::vector<tok_at> run(llama_seq_id s, const std::vector<llama_token> & t, llama_pos p0) {
    std::vector<tok_at> r;
    for (size_t i = 0; i < t.size(); ++i) {
        r.push_back({ t[i], p0 + (llama_pos) i, s });
    }
    return r;
}

static void test_interleave(llama_model * model, ggml_type type_kv) {
    const char * tname = ggml_type_name(type_kv);
    printf("== %s ==\n", tname);
    const int fail0 = g_failures;

    llama_context_ptr ctx_ptr = make_ctx(model, type_kv);
    REQUIRE(ctx_ptr);
    llama_context * ctx = ctx_ptr.get();
    llama_memory_t  mem = llama_get_memory(ctx);
    REQUIRE(llama_n_rs_seq(ctx) == N_RS_SEQ);

    std::mt19937 rng(1234);
    std::uniform_int_distribution<int> dist(0, N_VOCAB - 1);
    std::vector<llama_token> A(N_PROMPT), B(N_PROMPT);
    for (auto & t : A) { t = dist(rng); }
    for (auto & t : B) { t = dist(rng); }
    const llama_token a_next = dist(rng), b_next = dist(rng);

    // 1. interleaved 2-slot prefill in ONE batch: A0 B0 A1 B1 ...
    {
        std::vector<tok_at> toks;
        for (uint32_t i = 0; i < N_PROMPT; ++i) {
            toks.push_back({ A[i], (llama_pos) i, 0 });
            toks.push_back({ B[i], (llama_pos) i, 1 });
        }
        REQUIRE(decode(ctx, toks));
    }
    REQUIRE(llama_memory_seq_pos_max(mem, 0) == (llama_pos) N_PROMPT - 1);
    REQUIRE(llama_memory_seq_pos_max(mem, 1) == (llama_pos) N_PROMPT - 1);

    const std::vector<uint8_t> s0 = seq_state(ctx, 0);
    const std::vector<uint8_t> s1 = seq_state(ctx, 1);
    REQUIRE(!s0.empty() && !s1.empty());
    CHECK(s0 != s1);

    // 2. reference continuations, one single-token ubatch per seq (the shape of the parity decodes below).
    //    The references are taken AFTER a state_read of the seq so the parity checks isolate cross-slot
    //    interference from any (separate) save/restore round-trip drift, which is only reported (DIAG).
    std::vector<std::vector<float>> live(2), ref(2), tmp;
    REQUIRE(decode(ctx, { { a_next, (llama_pos) N_PROMPT, 0 } }, &tmp));
    live[0] = tmp[0];
    REQUIRE(decode(ctx, { { b_next, (llama_pos) N_PROMPT, 1 } }, &tmp));
    live[1] = tmp[1];
    const std::vector<uint8_t> s0_live = seq_state(ctx, 0);

    REQUIRE(seq_restore(ctx, s0, 0));
    CHECK(seq_state(ctx, 0) == s0);
    REQUIRE(decode(ctx, { { a_next, (llama_pos) N_PROMPT, 0 } }, &tmp));
    ref[0] = tmp[0];
    const std::vector<uint8_t> s0_cont = seq_state(ctx, 0);

    REQUIRE(seq_restore(ctx, s1, 1));
    CHECK(seq_state(ctx, 1) == s1);
    REQUIRE(decode(ctx, { { b_next, (llama_pos) N_PROMPT, 1 } }, &tmp));
    ref[1] = tmp[1];
    const std::vector<uint8_t> s1_cont = seq_state(ctx, 1);

    printf("  [%s] DIAG live vs restored continuation (seq 0): max|d|=%g, cache %s\n", tname,
            max_abs_diff(live[0], ref[0]), s0_live == s0_cont ? "same" : "DIFF");

    REQUIRE(seq_restore(ctx, s0, 0));
    REQUIRE(seq_restore(ctx, s1, 1));
    CHECK(seq_state(ctx, 0) == s0);
    CHECK(seq_state(ctx, 1) == s1);

    // 3. PR #26756: a per-seq state_read of seq 1 must not touch seq 0's compressed caches
    REQUIRE(seq_restore(ctx, s1, 1));
    {
        const bool ok = seq_state(ctx, 0) == s0;
        printf("  [%s] seq 0 byte-exact after seq 1 state_read          : %s\n", tname, ok ? "ok" : "MISMATCH");
        CHECK(ok);
    }
    CHECK(seq_state(ctx, 1) == s1);

    // 4. seq_rm(1, -1, -1) -> clear_compressed(1, true) must not touch seq 0
    REQUIRE(llama_memory_seq_rm(mem, 1, -1, -1));
    CHECK(llama_memory_seq_pos_max(mem, 1) == -1);
    {
        const bool ok = seq_state(ctx, 0) == s0;
        printf("  [%s] seq 0 byte-exact after seq 1 clear_compressed    : %s\n", tname, ok ? "ok" : "MISMATCH");
        CHECK(ok);
    }
    REQUIRE(seq_restore(ctx, s1, 1));

    // 5. PR #31368: rollback bounded by the snapshots the seq's last ubatch wrote
    {
        // fresh restore: no snapshots -> any rollback refused
        CHECK(!llama_memory_seq_rm(mem, 1, (llama_pos) N_PROMPT - 1, -1));

        // 1-token ubatch: rollback 1 ok, rollback 2 refused (it was accepted up to n_rs_seq before #31368)
        REQUIRE(decode(ctx, { { b_next, (llama_pos) N_PROMPT, 1 } }));
        const bool refused2 = !llama_memory_seq_rm(mem, 1, (llama_pos) N_PROMPT - 1, -1);
        printf("  [%s] rollback 2 after 1-token ubatch refused          : %s\n", tname, refused2 ? "ok" : "ACCEPTED");
        CHECK(refused2);
        CHECK(llama_memory_seq_pos_max(mem, 1) == (llama_pos) N_PROMPT);
        const bool ok1 = llama_memory_seq_rm(mem, 1, (llama_pos) N_PROMPT, -1);
        CHECK(ok1);
        CHECK(llama_memory_seq_pos_max(mem, 1) == (llama_pos) N_PROMPT - 1);

        // 3-token ubatch: rollback 3 ok (snapshot d == n is the pre-ubatch state), 4 refused
        const std::vector<llama_token> spec = { b_next, A[0], A[1] };
        REQUIRE(decode(ctx, run(1, spec, (llama_pos) N_PROMPT)));
        CHECK(!llama_memory_seq_rm(mem, 1, (llama_pos) N_PROMPT - 1, -1));
        CHECK(llama_memory_seq_rm(mem, 1, (llama_pos) N_PROMPT, -1));
        CHECK(llama_memory_seq_pos_max(mem, 1) == (llama_pos) N_PROMPT - 1);

        // the pending rollback is consumed by the next ubatch: continuation of seq 1 == reference
        std::vector<std::vector<float>> out;
        REQUIRE(decode(ctx, { { b_next, (llama_pos) N_PROMPT, 1 } }, &out));
        const bool lp = max_abs_diff(out[1], ref[1]) <= LOGIT_TOL;
        printf("  [%s] seq 1 continuation after rollback ~= reference   : %s (max|d|=%g)\n", tname, lp ? "ok" : "MISMATCH", max_abs_diff(out[1], ref[1]));
        CHECK(lp);
        CHECK(seq_state(ctx, 1) == s1_cont);
    }
    {
        const bool ok = seq_state(ctx, 0) == s0;
        printf("  [%s] seq 0 byte-exact after seq 1 decode + rollback   : %s\n", tname, ok ? "ok" : "MISMATCH");
        CHECK(ok);
    }

    // 6. continuation / cache parity for seq 0 after all seq 1 traffic
    {
        std::vector<std::vector<float>> out;
        REQUIRE(decode(ctx, { { a_next, (llama_pos) N_PROMPT, 0 } }, &out));
        const bool lp = max_abs_diff(out[0], ref[0]) <= LOGIT_TOL;
        const bool cp = seq_state(ctx, 0) == s0_cont;
        printf("  [%s] seq 0 continuation logits ~= reference           : %s (max|d|=%g)\n", tname, lp ? "ok" : "MISMATCH", max_abs_diff(out[0], ref[0]));
        printf("  [%s] seq 0 post-continuation cache == reference       : %s\n", tname, cp ? "ok" : "MISMATCH");
        CHECK(lp);
        CHECK(cp);
    }

    printf("  [%s] %s\n", tname, g_failures == fail0 ? "PASS" : "FAIL");
}

int main() {
#ifndef _WIN32
    // Avoid 1-2 ULP fused-vs-unfused sqrt-softplus MoE routing drift between 3-layer reference and replay decodes
    // so strict byte-exact KV cache equality holds deterministically under GGML_CPU_ROPE_FP64=1.
    setenv("GGML_CPU_DS41_MOE_ROUTE_FUSE", "0", 0);
#endif
    ggml_backend_load_all();
    llama_backend_init();
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_WARN) {
            fputs(text, stderr);
        }
    }, nullptr);

    llama_model_ptr model = make_model(42);
    if (!model) {
        fprintf(stderr, "FAIL: could not construct synthetic DeepSeek-V4 model\n");
        return 1;
    }

    test_interleave(model.get(), GGML_TYPE_Q8_0);
    test_interleave(model.get(), GGML_TYPE_F16);

    model.reset();
    llama_backend_free();

    if (g_failures > 0) {
        fprintf(stderr, "test-kv-cache-dsv4-interleave: FAILED (%d failures)\n", g_failures);
        return 1;
    }
    printf("test-kv-cache-dsv4-interleave: PASSED\n");
    return 0;
}
