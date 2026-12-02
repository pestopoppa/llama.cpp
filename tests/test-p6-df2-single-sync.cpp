// Travelling CPU unit test for P6 (DF2-SINGLE-SYNC-RING-1):
// Single-sync dirty-bit tracking in llama_context + DFlash2 accessor hoist
// behind GGML_HIP_DF2_SINGLE_SYNC (default ON, =0 cleanly reverts).
//
// Verifies:
//   1. Pure llama_sync_tracker state-machine invariants & env parser.
//   2. Live CPU llama_context multi-token decode simulating DFlash2 verification
//      (8x llama_get_argmax_ith + 6x llama_get_embeddings_layer_inp + 2x llama_synchronize
//      = 16 sync sites per decode step):
//        - Default (unset) & GGML_HIP_DF2_SINGLE_SYNC=1: 1 backend sync executed, 15 skipped
//          on step 1; 2 executed, 30 skipped across 2 steps.
//        - GGML_HIP_DF2_SINGLE_SYNC=0: 16 backend syncs executed, 0 skipped on step 1;
//          32 executed, 0 skipped across 2 steps.
//        - 100% bit-exact parity of argmax tokens, logits, and layer-input embeddings.

#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"

#include "llama-arch.h"
#include "llama-ext.h"
#include "llama-model-saver.h"
#include "llama-sync-plan.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond) do { \
    ++g_checks; \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_fails; \
    } \
} while (0)

static bool silent_progress(float, void *) {
    return true;
}

static void silent_log_cb(enum ggml_log_level level, const char * text, void * /*ud*/) {
    if (level == GGML_LOG_LEVEL_ERROR && text != nullptr) {
        fprintf(stderr, "%s", text);
    }
}

static void init_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    size_t seed = *(const size_t *) userdata;
    seed ^= std::hash<std::string>{}(tensor->name);
    std::mt19937 gen(seed);

    const bool is_norm = std::strstr(tensor->name, "norm") != nullptr;
    std::normal_distribution<float> dis(is_norm ? 1.0f : 0.0f, is_norm ? 0.02f : 0.25f);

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

static llama_model_ptr make_synthetic_llama(size_t seed) {
    gguf_context_ptr gctx(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_LLAMA, gctx.get());

    const uint32_t n_vocab = 64;
    const uint32_t n_ctx   = 128;
    const uint32_t n_embd  = 64;
    const uint32_t n_head  = 2;
    const uint32_t n_ff    = 128;
    const uint32_t n_layer = 2;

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
    mparams.progress_callback = silent_progress;
    mparams.devices           = devs;

    size_t s = seed;
    return llama_model_ptr(llama_model_init_from_user(gctx.get(), init_tensor_data, &s, mparams));
}

static void test_tracker_state_machine() {
    printf("[test_tracker_state_machine]\n");

    CHECK(std::strstr(LLAMA_DF2_SINGLE_SYNC_MARKER, "DF2-SINGLE-SYNC-RING-1") != nullptr);
    CHECK( llama_df2_single_sync_parse_env(nullptr));
    CHECK( llama_df2_single_sync_parse_env(""));
    CHECK( llama_df2_single_sync_parse_env("1"));
    CHECK(!llama_df2_single_sync_parse_env("0"));

    // Enabled mode: dirty -> sync executes once -> clean skips -> dirty -> sync executes again
    llama_sync_tracker tr;
    tr.reset(true);
    CHECK(tr.dirty);
    CHECK(tr.should_sync(0));
    tr.on_synced();
    CHECK(!tr.dirty);
    CHECK(tr.n_executed == 1 && tr.n_skipped == 0);

    for (int i = 0; i < 15; ++i) {
        CHECK(!tr.should_sync(0));
    }
    CHECK(tr.n_executed == 1 && tr.n_skipped == 15);

    // Queued perf tokens still force sync even if dirty==false
    CHECK(tr.should_sync(4));
    tr.on_synced();
    CHECK(tr.n_executed == 2 && tr.n_skipped == 15);

    // New async submission marks dirty -> next sync executes once
    tr.mark_dirty();
    CHECK(tr.dirty);
    CHECK(tr.should_sync(0));
    tr.on_synced();
    CHECK(!tr.should_sync(0));
    CHECK(tr.n_executed == 3 && tr.n_skipped == 16);

    // Disabled mode (kill-switch = 0): EVERY sync executes, zero skipped
    tr.reset(false);
    for (int i = 0; i < 16; ++i) {
        CHECK(tr.should_sync(0));
        tr.on_synced();
    }
    CHECK(tr.n_executed == 16 && tr.n_skipped == 0);
}

struct sync_run_out {
    int64_t exec_base  = -1;
    int64_t skip_base  = -1;
    int64_t exec_step1 = -1;
    int64_t skip_step1 = -1;
    int64_t exec_step2 = -1;
    int64_t skip_step2 = -1;
    std::vector<llama_token> argmax;
    std::vector<float>       logits;
    std::vector<float>       layer0;
    std::vector<float>       layer1;
};

static sync_run_out run_live_sync_case(llama_model * model, const char * env_val) {
    if (env_val == nullptr) {
        unsetenv("GGML_HIP_DF2_SINGLE_SYNC");
    } else {
        setenv("GGML_HIP_DF2_SINGLE_SYNC", env_val, 1);
    }

    sync_run_out out;

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 128;
    cp.n_batch         = 32;
    cp.n_ubatch        = 32;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;

    llama_context_ptr ctx(llama_init_from_model(model, cp));
    CHECK(ctx != nullptr);
    if (!ctx) {
        unsetenv("GGML_HIP_DF2_SINGLE_SYNC");
        return out;
    }

    // Enable DFlash2-style target layer input extraction on layers 0 and 1
    llama_set_embeddings_layer_inp(ctx.get(), 0, true);
    llama_set_embeddings_layer_inp(ctx.get(), 1, true);
    llama_sync_stats(ctx.get(), &out.exec_base, &out.skip_base);

    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int32_t n_embd  = llama_model_n_embd(model);

    auto run_verify_step = [&](const llama_token * toks, int32_t n_tok, llama_pos pos0,
                               int64_t & exec_delta, int64_t & skip_delta) {
        llama_batch b = llama_batch_init(16, 0, 1);
        for (int32_t i = 0; i < n_tok; ++i) {
            common_batch_add(b, toks[i], pos0 + i, { 0 }, true);
        }
        CHECK(llama_decode(ctx.get(), b) == 0);
        llama_batch_free(b);

        int64_t exec0 = 0, skip0 = 0;
        llama_sync_stats(ctx.get(), &exec0, &skip0);

        // 8x argmax reads + 6x layer-input reads + 2x explicit synchronize = 16 sync sites
        for (int32_t i = 0; i < n_tok; ++i) {
            out.argmax.push_back(llama_get_argmax_ith(ctx.get(), i));
        }
        const float * l0 = nullptr;
        const float * l1 = nullptr;
        for (int r = 0; r < 3; ++r) {
            l0 = llama_get_embeddings_layer_inp(ctx.get(), 0);
            l1 = llama_get_embeddings_layer_inp(ctx.get(), 1);
            CHECK(l0 != nullptr && l1 != nullptr);
        }
        llama_synchronize(ctx.get());
        llama_synchronize(ctx.get());

        int64_t exec1 = 0, skip1 = 0;
        llama_sync_stats(ctx.get(), &exec1, &skip1);
        exec_delta = exec1 - exec0;
        skip_delta = skip1 - skip0;

        if (l0 != nullptr && l1 != nullptr) {
            out.layer0.insert(out.layer0.end(), l0, l0 + (size_t) n_tok * n_embd);
            out.layer1.insert(out.layer1.end(), l1, l1 + (size_t) n_tok * n_embd);
        }
        for (int32_t i = 0; i < n_tok; ++i) {
            const float * row = llama_get_logits_ith(ctx.get(), i);
            CHECK(row != nullptr);
            if (row != nullptr) {
                out.logits.insert(out.logits.end(), row, row + n_vocab);
            }
        }
    };

    const llama_token step1[8] = { 1, 5, 11, 23, 37, 42, 7, 19 };
    const llama_token step2[8] = { 9, 14, 28, 33, 45, 51, 2, 16 };
    run_verify_step(step1, 8, 0, out.exec_step1, out.skip_step1);
    run_verify_step(step2, 8, 8, out.exec_step2, out.skip_step2);

    unsetenv("GGML_HIP_DF2_SINGLE_SYNC");
    return out;
}

static void test_live_context_sync_collapse() {
    printf("[test_live_context_sync_collapse]\n");
    llama_model_ptr model = make_synthetic_llama(20261201u);
    CHECK(model != nullptr);
    if (!model) {
        return;
    }

    const auto r_def = run_live_sync_case(model.get(), nullptr);
    const auto r_on  = run_live_sync_case(model.get(), "1");
    const auto r_off = run_live_sync_case(model.get(), "0");

    printf("  default(unset): step1_reads=(exec=%lld,skip=%lld) step2_reads=(exec=%lld,skip=%lld)\n",
           (long long) r_def.exec_step1, (long long) r_def.skip_step1,
           (long long) r_def.exec_step2, (long long) r_def.skip_step2);
    printf("  SINGLE_SYNC=1 : step1_reads=(exec=%lld,skip=%lld) step2_reads=(exec=%lld,skip=%lld)\n",
           (long long) r_on.exec_step1,  (long long) r_on.skip_step1,
           (long long) r_on.exec_step2,  (long long) r_on.skip_step2);
    printf("  SINGLE_SYNC=0 : step1_reads=(exec=%lld,skip=%lld) step2_reads=(exec=%lld,skip=%lld)\n",
           (long long) r_off.exec_step1, (long long) r_off.skip_step1,
           (long long) r_off.exec_step2, (long long) r_off.skip_step2);

    // Every decode step's 16 accessor/sync reads collapse to 1 executed + 15 skipped when ON,
    // and revert cleanly to 16 executed + 0 skipped when GGML_HIP_DF2_SINGLE_SYNC=0.
    CHECK(r_def.exec_step1 == 1  && r_def.skip_step1 == 15);
    CHECK(r_on.exec_step1  == 1  && r_on.skip_step1  == 15);
    CHECK(r_off.exec_step1 == 16 && r_off.skip_step1 == 0);

    CHECK(r_def.exec_step2 == 1  && r_def.skip_step2 == 15);
    CHECK(r_on.exec_step2  == 1  && r_on.skip_step2  == 15);
    CHECK(r_off.exec_step2 == 16 && r_off.skip_step2 == 0);

    // 100% bit-exact output parity across default, =1, and =0
    CHECK(!r_def.logits.empty() && !r_def.layer0.empty() && !r_def.layer1.empty());
    CHECK(r_def.argmax == r_off.argmax && r_on.argmax == r_off.argmax);
    CHECK(r_def.logits == r_off.logits && r_on.logits == r_off.logits);
    CHECK(r_def.layer0 == r_off.layer0 && r_on.layer0 == r_off.layer0);
    CHECK(r_def.layer1 == r_off.layer1 && r_on.layer1 == r_off.layer1);
}

static void test_swa_ring_and_specfit() {
    printf("[test_swa_ring_and_specfit]\n");

    // 1. SWA ring safety assert helper (ring_cap >= n_swa + block_size)
    CHECK( llama_dflash_swa_ring_cap_ok(1033, 1025, 8));
    CHECK( llama_dflash_swa_ring_cap_ok(2048, 1025, 8));
    CHECK(!llama_dflash_swa_ring_cap_ok(1032, 1025, 8));
    CHECK(!llama_dflash_swa_ring_cap_ok(1025, 1025, 8));
    CHECK(!llama_dflash_swa_ring_cap_ok(1033, 1025, 0));
    CHECK( llama_dflash_swa_ring_cap_ok(64,      0, 8)); // non-SWA drafter

    // 2. Ink2 dev-ring env parser (default ON, =0 reverts)
    CHECK( llama_ink2_dev_ring_parse_env(nullptr));
    CHECK( llama_ink2_dev_ring_parse_env(""));
    CHECK( llama_ink2_dev_ring_parse_env("1"));
    CHECK(!llama_ink2_dev_ring_parse_env("0"));

    // 3. SpecFit O(K) lossless adaptive depth selector & cost parser
    const auto parsed = llama_specfit_parse_costs("1.0, 1.38, 1.72, 2.04, 2.34");
    CHECK(parsed.size() == 5);
    CHECK(parsed[0] == 1.0f && parsed[4] == 2.34f);
    CHECK(llama_specfit_parse_costs("1.0, -0.5").empty());
    CHECK(llama_specfit_parse_costs("1.0,abc").empty());

    const float costs[5] = { 1.00f, 1.38f, 1.72f, 2.04f, 2.34f };
    // High confidence -> keep full depth d=4
    const float p_high[4] = { 0.95f, 0.93f, 0.90f, 0.88f };
    CHECK(llama_specfit_select_depth(p_high, 4, 0, costs, 5, true) == 4);
    // Low confidence -> stop early at d=0
    const float p_low[4]  = { 0.20f, 0.15f, 0.10f, 0.05f };
    CHECK(llama_specfit_select_depth(p_low,  4, 0, costs, 5, true) == 0);
    // Respects n_min=1 even when low confidence
    CHECK(llama_specfit_select_depth(p_low,  4, 1, costs, 5, true) == 1);
    // Mid-drop -> stops right before cliff (d=2):
    // d=0: 1.0/1.0=1.0; d=1: 1.9/1.38=1.377; d=2: (1.9+0.81)/1.72=1.576;
    // d=3: (2.71+0.081)/2.04=1.368 -> best_d = 2
    const float p_cliff[4] = { 0.90f, 0.90f, 0.10f, 0.90f };
    CHECK(llama_specfit_select_depth(p_cliff, 4, 0, costs, 5, true) == 2);
}

int main() {
    llama_log_set(silent_log_cb, nullptr);
    llama_backend_init();

    test_tracker_state_machine();
    test_swa_ring_and_specfit();
    test_live_context_sync_collapse();

    llama_backend_free();

    printf("test-p6-df2-single-sync: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
