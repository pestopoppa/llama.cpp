// Travelling CPU unit test for Monitor M4 (KVQ-ROT-SPLIT-KV-1):
// Independent LLAMA_ATTN_ROT_K / LLAMA_ATTN_ROT_V KV-cache Hadamard rotation switches
// with 100% backwards-compatible LLAMA_ATTN_ROT_DISABLE=1 precedence.
//
// Verifies:
//   1. Pure truth table of llama_attn_rot_resolve() across:
//        - All 4 (K, V) in {0, 1}^2 with LLAMA_ATTN_ROT_DISABLE unset and "0"
//        - Unset / empty defaults -> (K=1, V=1) when eligible
//        - LLAMA_ATTN_ROT_DISABLE=1 strict precedence over all 4 (K, V) in {0, 1}^2
//        - Partial eligibility (k_eligible / v_eligible combinations)
//        - DSA lightning indexer force_k_for_dsa invariant
//   2. Live CPU synthetic-GGUF LLM_ARCH_LLAMA (head_dim=64, type_k=Q4_0, type_v=Q4_0)
//      graph evaluation via cb_eval observing attn_inp_k_rot / attn_inp_v_rot across
//      all 4 (K, V) in {0, 1}^2, unset defaults, and LLAMA_ATTN_ROT_DISABLE=1 + K=1,V=1,
//      plus bit-exact parity of (unset == 1,1) and (0,0 == DISABLE=1) and quantized
//      KV-shift (llama_memory_seq_add) with K-rot off (build_rope_shift null-guard).

#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"

#include "llama-arch.h"
#include "llama-kv-rot-plan.h"
#include "llama-model-saver.h"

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

static llama_model_ptr make_synthetic_llama_hd64(size_t seed) {
    gguf_context_ptr gctx(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_LLAMA, gctx.get());

    const uint32_t n_vocab = 64;
    const uint32_t n_ctx   = 128;
    const uint32_t n_embd  = 128; // n_head=2 -> head_dim=64 (multiple of 64 for Hadamard KV rotation)
    const uint32_t n_head  = 2;
    const uint32_t n_ff    = 256;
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

static void test_pure_truth_table() {
    printf("[test_pure_truth_table]\n");

    // Marker presence check
    CHECK(std::strstr(LLAMA_ATTN_ROT_SPLIT_KV_MARKER, "LLAMA_ATTN_ROT_SPLIT_KV_V1") != nullptr);

    // Unset / empty defaults -> both active when eligible
    {
        const auto d_null  = llama_attn_rot_resolve(nullptr, nullptr, nullptr, true, true, false);
        const auto d_empty = llama_attn_rot_resolve("", "", "", true, true, false);
        CHECK(!d_null.disable_all && d_null.allow_k_env && d_null.allow_v_env);
        CHECK(d_null.attn_rot_k && d_null.attn_rot_v);
        CHECK(d_empty.attn_rot_k && d_empty.attn_rot_v);
    }

    // All 4 (K, V) in {0, 1}^2 with DISABLE unset and DISABLE="0"
    const char * disable_vals[2] = { nullptr, "0" };
    for (const char * dis : disable_vals) {
        for (int k = 0; k <= 1; ++k) {
            for (int v = 0; v <= 1; ++v) {
                const char * ks = k ? "1" : "0";
                const char * vs = v ? "1" : "0";
                const auto d = llama_attn_rot_resolve(dis, ks, vs, true, true, false);
                CHECK(!d.disable_all);
                CHECK(d.allow_k_env == (k != 0));
                CHECK(d.allow_v_env == (v != 0));
                CHECK(d.attn_rot_k  == (k != 0));
                CHECK(d.attn_rot_v  == (v != 0));
            }
        }
    }

    // LLAMA_ATTN_ROT_DISABLE=1 takes strict precedence over all 4 (K, V) in {0, 1}^2
    for (int k = 0; k <= 1; ++k) {
        for (int v = 0; v <= 1; ++v) {
            const char * ks = k ? "1" : "0";
            const char * vs = v ? "1" : "0";
            const auto d = llama_attn_rot_resolve("1", ks, vs, true, true, false);
            CHECK(d.disable_all);
            CHECK(!d.attn_rot_k);
            CHECK(!d.attn_rot_v);
        }
    }

    // Partial eligibility matrix
    for (int ke = 0; ke <= 1; ++ke) {
        for (int ve = 0; ve <= 1; ++ve) {
            const auto d = llama_attn_rot_resolve(nullptr, "1", "1", ke != 0, ve != 0, false);
            CHECK(d.attn_rot_k == (ke != 0));
            CHECK(d.attn_rot_v == (ve != 0));
        }
    }

    // DSA lightning indexer invariant preserved even under DISABLE=1 or K=0
    {
        const auto d1 = llama_attn_rot_resolve("1", "0", "0", false, true, true);
        CHECK(d1.attn_rot_k);
        CHECK(!d1.attn_rot_v);

        const auto d2 = llama_attn_rot_resolve(nullptr, "0", "1", true, true, true);
        CHECK(d2.attn_rot_k);
        CHECK(d2.attn_rot_v);
    }
}

struct kvrot_cb_stats {
    int n_k_rot = 0;
    int n_v_rot = 0;
};

static bool kvrot_cb_eval(ggml_tensor * t, bool ask, void * ud) {
    if (!ask && t != nullptr && ud != nullptr) {
        auto * st = static_cast<kvrot_cb_stats *>(ud);
        auto check_tensor = [&](const ggml_tensor * cand) {
            if (cand == nullptr) {
                return;
            }
            const char * name = ggml_get_name(cand);
            if (name != nullptr) {
                if (std::strcmp(name, "attn_inp_k_rot") == 0) {
                    st->n_k_rot++;
                } else if (std::strcmp(name, "attn_inp_v_rot") == 0) {
                    st->n_v_rot++;
                }
            }
        };
        check_tensor(t);
        for (int i = 0; i < GGML_MAX_SRC; ++i) {
            check_tensor(t->src[i]);
        }
    }
    return true;
}

static void set_or_unset(const char * key, const char * val) {
    if (val == nullptr) {
        unsetenv(key);
    } else {
        setenv(key, val, 1);
    }
}

struct kvrot_run_result {
    bool               saw_k_rot = false;
    bool               saw_v_rot = false;
    bool               shift_ok  = false;
    std::vector<float> logits;
};

static kvrot_run_result run_live_kvrot_case(
        llama_model * model,
        const char  * env_disable,
        const char  * env_rot_k,
        const char  * env_rot_v,
        bool          test_kv_shift) {
    set_or_unset("LLAMA_ATTN_ROT_DISABLE", env_disable);
    set_or_unset("LLAMA_ATTN_ROT_K",       env_rot_k);
    set_or_unset("LLAMA_ATTN_ROT_V",       env_rot_v);

    kvrot_cb_stats st;
    kvrot_run_result res;

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 128;
    cp.n_batch         = 32;
    cp.n_ubatch        = 32;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.type_k          = GGML_TYPE_Q4_0;
    cp.type_v          = GGML_TYPE_Q4_0;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval         = kvrot_cb_eval;
    cp.cb_eval_user_data = &st;

    llama_context_ptr ctx(llama_init_from_model(model, cp));
    CHECK(ctx != nullptr);
    if (!ctx) {
        return res;
    }

    // Prompt decode (6 tokens) + 1-token decode step so both K and V rotation paths execute
    const llama_token prompt[] = { 3, 17, 29, 41, 7, 52 };
    {
        llama_batch b = llama_batch_init(16, 0, 1);
        for (int32_t i = 0; i < 6; ++i) {
            common_batch_add(b, prompt[i], i, { 0 }, i == 5);
        }
        CHECK(llama_decode(ctx.get(), b) == 0);
        llama_batch_free(b);
    }

    {
        llama_batch b = llama_batch_init(4, 0, 1);
        common_batch_add(b, 19, 6, { 0 }, true);
        CHECK(llama_decode(ctx.get(), b) == 0);
        llama_batch_free(b);
    }

    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const float * logits = llama_get_logits_ith(ctx.get(), -1);
    CHECK(logits != nullptr);
    if (logits != nullptr) {
        res.logits.assign(logits, logits + n_vocab);
        for (int32_t i = 0; i < n_vocab; ++i) {
            CHECK(std::isfinite(res.logits[(size_t) i]));
        }
    }

    res.saw_k_rot = st.n_k_rot > 0;
    res.saw_v_rot = st.n_v_rot > 0;

    if (test_kv_shift) {
        // Trigger quantized K-shift (build_rope_shift): must NOT dereference null rot when K-rot is off!
        llama_memory_seq_rm (llama_get_memory(ctx.get()), 0, 0, 2);
        llama_memory_seq_add(llama_get_memory(ctx.get()), 0, 2, -1, -2);
        llama_batch b = llama_batch_init(4, 0, 1);
        common_batch_add(b, 23, 5, { 0 }, true);
        const int rc = llama_decode(ctx.get(), b);
        llama_batch_free(b);
        res.shift_ok = (rc == 0);
        CHECK(res.shift_ok);
    } else {
        res.shift_ok = true;
    }

    unsetenv("LLAMA_ATTN_ROT_DISABLE");
    unsetenv("LLAMA_ATTN_ROT_K");
    unsetenv("LLAMA_ATTN_ROT_V");
    return res;
}

static void test_live_graph_matrix() {
    printf("[test_live_graph_matrix]\n");
    llama_model_ptr model = make_synthetic_llama_hd64(20261201u);
    CHECK(model != nullptr);
    if (!model) {
        return;
    }

    const auto r_def  = run_live_kvrot_case(model.get(), nullptr, nullptr, nullptr, true);
    const auto r_11   = run_live_kvrot_case(model.get(), "0",     "1",     "1",     false);
    const auto r_10   = run_live_kvrot_case(model.get(), "0",     "1",     "0",     true);
    const auto r_01   = run_live_kvrot_case(model.get(), "0",     "0",     "1",     true);
    const auto r_00   = run_live_kvrot_case(model.get(), "0",     "0",     "0",     true);
    const auto r_dis  = run_live_kvrot_case(model.get(), "1",     "1",     "1",     true);

    printf("  default=(K:%d,V:%d) (1,1)=(K:%d,V:%d) (1,0)=(K:%d,V:%d) (0,1)=(K:%d,V:%d) (0,0)=(K:%d,V:%d) DISABLE=1+1,1=(K:%d,V:%d)\n",
           (int) r_def.saw_k_rot, (int) r_def.saw_v_rot,
           (int) r_11.saw_k_rot,  (int) r_11.saw_v_rot,
           (int) r_10.saw_k_rot,  (int) r_10.saw_v_rot,
           (int) r_01.saw_k_rot,  (int) r_01.saw_v_rot,
           (int) r_00.saw_k_rot,  (int) r_00.saw_v_rot,
           (int) r_dis.saw_k_rot, (int) r_dis.saw_v_rot);

    // Graph tensor presence assertions for all 4 (K, V) in {0, 1}^2 + defaults + DISABLE=1 precedence
    CHECK( r_def.saw_k_rot &&  r_def.saw_v_rot);
    CHECK( r_11.saw_k_rot  &&  r_11.saw_v_rot);
    CHECK( r_10.saw_k_rot  && !r_10.saw_v_rot);
    CHECK(!r_01.saw_k_rot  &&  r_01.saw_v_rot);
    CHECK(!r_00.saw_k_rot  && !r_00.saw_v_rot);
    CHECK(!r_dis.saw_k_rot && !r_dis.saw_v_rot);

    // Bit-exact logit parity: unset defaults == (1,1), and (0,0) == DISABLE=1
    CHECK(r_def.logits == r_11.logits);
    CHECK(r_00.logits  == r_dis.logits);

    // Non-triviality: rotating K/V quantization actually changes Q4_0 logits vs unrotated
    CHECK(r_11.logits != r_00.logits);
    CHECK(r_10.logits != r_00.logits);
    CHECK(r_01.logits != r_00.logits);
}

int main() {
    llama_log_set(silent_log_cb, nullptr);
    llama_backend_init();

    test_pure_truth_table();
    test_live_graph_matrix();

    llama_backend_free();

    printf("test-m4-kvrot-split: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
