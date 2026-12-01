// [KPF-RS-1-REFUSED-CTR] Standalone self-contained CPU travelling unit test for
// llama_memory_rs_refused_rollbacks() across pure-attention, hybrid snapshot (n_rs_seq > 0),
// and hybrid no-snapshot (n_rs_seq == 0) recurrent memories.
//
// Verifies (with zero external GGUF dependency):
//   1. Null memory and pure-attention KV memory always report 0.
//   2. On synthetic hybrid attention+GDN (Qwen3.5) with n_rs_seq = 8:
//      - Counter starts at 0.
//      - Bound-guard refusal (rollback past last ubatch rs_max) increments counter 0 -> 1
//        without mutating pos_max.
//      - Accepted legal partial rollback leaves counter unchanged (1 -> 1) and rolls back pos_max.
//      - Pending-guard refusal (second rollback before next decode) increments counter 1 -> 2.
//      - Shared-cell guard refusal (after seq_cp 0 -> 1) increments counter 2 -> 3.
//      - Unsharing (full seq_rm on seq 1) + legal partial rollback leaves counter unchanged (3 -> 3).
//      - Full llama_memory_clear() preserves monotonic counter (3).
//   3. On n_rs_seq = 0 (no rollback snapshots), every partial rollback refusal increments the counter.

#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"

#include "llama-arch.h"
#include "llama-model-saver.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

#define REQUIRE(cond, fmt, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        return false; \
    } \
} while (0)

static bool silent_progress(float, void *) { return true; }

static void init_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    size_t seed = *(const size_t *) userdata;
    seed ^= std::hash<std::string>{}(tensor->name);
    std::mt19937 gen(seed);

    const bool is_norm = std::strstr(tensor->name, "norm") != nullptr;
    std::normal_distribution<float> dis(is_norm ? 1.0f : 0.0f, is_norm ? 0.02f : 0.20f);

    const int64_t ne = ggml_nelements(tensor);
    if (tensor->type == GGML_TYPE_F32) {
        std::vector<float> tmp((size_t) ne);
        for (int64_t i = 0; i < ne; ++i) tmp[(size_t) i] = dis(gen);
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp((size_t) ne);
        for (int64_t i = 0; i < ne; ++i) tmp[(size_t) i] = ggml_fp32_to_fp16(dis(gen));
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("unexpected tensor type %d", (int) tensor->type);
    }
}

static llama_model_ptr make_synthetic_llama_model(size_t seed) {
    gguf_context_ptr gctx(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_LLAMA, gctx.get());

    const uint32_t n_vocab = 64, n_ctx = 128, n_embd = 64, n_head = 2, n_ff = 128, n_layer = 2;
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                  n_vocab);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         n_ff);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     n_head);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t devs[]  = { cpu_dev, nullptr };

    llama_model_params mparams = llama_model_default_params();
    mparams.progress_callback  = silent_progress;
    mparams.devices            = devs;

    size_t s = seed;
    return llama_model_ptr(llama_model_init_from_user(gctx.get(), init_tensor_data, &s, mparams));
}

static llama_model_ptr make_synthetic_qwen35_model(size_t seed) {
    gguf_context_ptr gctx(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_QWEN35, gctx.get());

    const uint32_t n_vocab = 64, n_ctx = 128, n_embd = 64, n_head = 2, n_ff = 128, n_layer = 4;
    const uint32_t hd = n_embd / n_head;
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
    ggml_backend_dev_t devs[]  = { cpu_dev, nullptr };

    llama_model_params mparams = llama_model_default_params();
    mparams.progress_callback  = silent_progress;
    mparams.devices            = devs;

    size_t s = seed;
    return llama_model_ptr(llama_model_init_from_user(gctx.get(), init_tensor_data, &s, mparams));
}

static llama_context_ptr make_ctx(llama_model * model, uint32_t n_seq_max, uint32_t n_rs_seq, bool kv_unified) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = 128;
    cparams.n_batch         = 64;
    cparams.n_ubatch        = 64;
    cparams.n_seq_max       = n_seq_max;
    cparams.n_rs_seq        = n_rs_seq;
    cparams.kv_unified      = kv_unified;
    cparams.n_threads       = 2;
    cparams.n_threads_batch = 2;
    return llama_context_ptr(llama_init_from_model(model, cparams));
}

static bool decode_span(llama_context * ctx, llama_seq_id seq, llama_pos p0, llama_pos p1) {
    const int32_t n = (int32_t) (p1 - p0);
    llama_batch b = llama_batch_init(n, 0, 1);
    for (llama_pos p = p0; p < p1; ++p) {
        const llama_token t = (llama_token) (((uint64_t) (p + 1) * 7919u + (uint64_t) seq * 104729u) % 64u);
        common_batch_add(b, t, p, { seq }, p + 1 == p1);
    }
    const bool ok = (llama_decode(ctx, b) == 0);
    llama_batch_free(b);
    return ok;
}

static bool case_null_and_pure_attention(llama_model * llama_model) {
    REQUIRE(llama_memory_rs_refused_rollbacks(nullptr) == 0, "null memory must return 0");

    auto ctx = make_ctx(llama_model, 2, 0, true);
    REQUIRE(ctx != nullptr, "llama ctx failed");
    llama_memory_t mem = llama_get_memory(ctx.get());
    REQUIRE(llama_memory_rs_refused_rollbacks(mem) == 0, "pure-attention start != 0");
    REQUIRE(decode_span(ctx.get(), 0, 0, 10), "pure-attention decode failed");
    REQUIRE(llama_memory_seq_rm(mem, 0, 6, -1), "pure-attention partial seq_rm failed");
    REQUIRE(llama_memory_rs_refused_rollbacks(mem) == 0, "pure-attention counter != 0 after seq_rm");

    std::printf("  PASS CASE null_and_pure_attention counter=0\n");
    return true;
}

static bool case_hybrid_guards_refused_counter(llama_model * qwen35_model, bool kv_unified) {
    constexpr llama_pos N_PREFIX = 12;
    auto ctx = make_ctx(qwen35_model, 2, /*n_rs_seq=*/ 8, kv_unified);
    REQUIRE(ctx != nullptr, "qwen35 ctx failed");
    llama_memory_t mem = llama_get_memory(ctx.get());

    REQUIRE(llama_memory_rs_refused_rollbacks(mem) == 0, "counter not 0 at init");
    REQUIRE(decode_span(ctx.get(), 0, 0, N_PREFIX), "prefix decode failed");
    REQUIRE(decode_span(ctx.get(), 0, N_PREFIX, N_PREFIX + 5), "second ubatch decode failed");
    REQUIRE(llama_memory_rs_refused_rollbacks(mem) == 0, "counter not 0 after decode");

    // 1. Bound guard: rolling back past the last 5-token ubatch (rs_max = 4) must be refused & counted
    REQUIRE(!llama_memory_seq_rm(mem, 0, N_PREFIX - 3, -1), "rollback past rs_max was accepted");
    REQUIRE(llama_memory_seq_pos_max(mem, 0) == N_PREFIX + 4, "bound refusal mutated pos_max");
    REQUIRE(llama_memory_rs_refused_rollbacks(mem) == 1, "bound refusal not counted (got %llu)",
            (unsigned long long) llama_memory_rs_refused_rollbacks(mem));

    // 2. Accepted legal rollback (within rs_max): must succeed and NOT increment counter
    REQUIRE(llama_memory_seq_rm(mem, 0, N_PREFIX + 3, -1), "legal rollback was refused");
    REQUIRE(llama_memory_seq_pos_max(mem, 0) == N_PREFIX + 2, "accepted rollback did not move pos_max");
    REQUIRE(llama_memory_rs_refused_rollbacks(mem) == 1, "accepted rollback incremented counter");

    // 3. Pending guard: second partial rollback before any decode must be refused & counted
    REQUIRE(!llama_memory_seq_rm(mem, 0, N_PREFIX + 2, -1), "pending second rollback was accepted");
    REQUIRE(llama_memory_rs_refused_rollbacks(mem) == 2, "pending refusal not counted");

    // 4. Shared-cell guard: seq_cp(0 -> 1) then partial rollback of seq 0 must be refused & counted
    REQUIRE(decode_span(ctx.get(), 0, N_PREFIX + 3, N_PREFIX + 7), "post-rollback decode failed");
    llama_memory_seq_cp(mem, 0, 1, -1, -1);
    REQUIRE(!llama_memory_seq_rm(mem, 0, N_PREFIX + 5, -1), "shared-cell rollback was accepted");
    REQUIRE(llama_memory_rs_refused_rollbacks(mem) == 3, "shared-cell refusal not counted");

    // 5. Full seq_rm(1) unshares cell, then legal partial seq_rm(0) must succeed without incrementing counter
    REQUIRE(llama_memory_seq_rm(mem, 1, -1, -1), "full removal of seq 1 failed");
    REQUIRE(llama_memory_seq_rm(mem, 0, N_PREFIX + 5, -1), "rollback after unsharing was refused");
    REQUIRE(llama_memory_rs_refused_rollbacks(mem) == 3, "accepted post-unshare rollback incremented counter");

    // 6. Memory clear preserves the monotonic context-wide telemetry counter
    llama_memory_clear(mem, true);
    REQUIRE(llama_memory_rs_refused_rollbacks(mem) == 3, "clear reset monotonic counter");

    std::printf("  PASS CASE hybrid_guards_refused_counter(kv_unified=%d) refused=3 accepted_unchanged=true\n",
                kv_unified ? 1 : 0);
    return true;
}

static bool case_hybrid_zero_n_rs_seq_refuses_all(llama_model * qwen35_model) {
    auto ctx = make_ctx(qwen35_model, 1, /*n_rs_seq=*/ 0, true);
    REQUIRE(ctx != nullptr, "qwen35 n_rs_seq=0 ctx failed");
    llama_memory_t mem = llama_get_memory(ctx.get());

    REQUIRE(decode_span(ctx.get(), 0, 0, 8), "decode failed");
    REQUIRE(llama_memory_rs_refused_rollbacks(mem) == 0, "counter not 0 at start");

    REQUIRE(!llama_memory_seq_rm(mem, 0, 6, -1), "partial rollback with n_rs_seq=0 was accepted");
    REQUIRE(llama_memory_rs_refused_rollbacks(mem) == 1, "first n_rs_seq=0 refusal not counted");

    REQUIRE(!llama_memory_seq_rm(mem, 0, 7, -1), "second partial rollback with n_rs_seq=0 was accepted");
    REQUIRE(llama_memory_rs_refused_rollbacks(mem) == 2, "second n_rs_seq=0 refusal not counted");

    // Full removal still succeeds and leaves counter unchanged
    REQUIRE(llama_memory_seq_rm(mem, 0, -1, -1), "full seq_rm failed");
    REQUIRE(llama_memory_rs_refused_rollbacks(mem) == 2, "full seq_rm incremented counter");

    std::printf("  PASS CASE hybrid_zero_n_rs_seq_refuses_all refused=2\n");
    return true;
}

} // namespace

int main() {
    ggml_backend_load_all();

    auto llama_model  = make_synthetic_llama_model(20261201u);
    auto qwen35_model = make_synthetic_qwen35_model(20261202u);
    if (!llama_model || !qwen35_model) {
        std::fprintf(stderr, "FATAL: failed to construct synthetic models\n");
        return 1;
    }

    int passed = 0;
    if (!case_null_and_pure_attention(llama_model.get())) return 1;
    passed++;
    if (!case_hybrid_guards_refused_counter(qwen35_model.get(), false)) return 1;
    passed++;
    if (!case_hybrid_guards_refused_counter(qwen35_model.get(), true)) return 1;
    passed++;
    if (!case_hybrid_zero_n_rs_seq_refuses_all(qwen35_model.get())) return 1;
    passed++;

    std::printf("SUMMARY test-kpf-rs-refused-ctr passed=%d failed=0\n", passed);
    return 0;
}
