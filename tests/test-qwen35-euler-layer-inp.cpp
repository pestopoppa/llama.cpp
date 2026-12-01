// Unit test for C26-ABI-BUG-1: Qwen3.5 multi-pass Euler loop t_layer_inp capture.
//
// Verifies that when LLAMA_QWEN35_EULER_LOOP executes layers [start, end) for K > 1 passes
// (both BLOCK and LAYER modes), res->t_layer_inp[il] for layers inside the looped core
// captures the FINAL pass (k = K - 1) input rather than latching pass k = 0.
//
// Non-looped pre-loop and post-loop layers must continue to match their exact inputs.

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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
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
        setenv(name.c_str(), val, 1);
    }

    void unset() const {
        unsetenv(name.c_str());
    }

    ~env_guard() {
        if (had_prev) {
            set(prev.c_str());
        } else {
            unset();
        }
    }
};

static bool silent_progress(float, void *) {
    return true;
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

static llama_model_ptr make_synthetic_qwen35_model(uint32_t n_layer, uint32_t n_embd, size_t seed) {
    gguf_context_ptr gctx(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_QWEN35, gctx.get());

    const uint32_t n_vocab = 64;
    const uint32_t n_ctx   = 128;
    const uint32_t n_head  = 2;
    const uint32_t n_ff    = 128;
    const uint32_t hd      = n_embd / n_head;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,         llm_arch_name(LLM_ARCH_QWEN35));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                   n_vocab);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,              "no_vocab");
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,               n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,             n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                  n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,          n_ff);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,         n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,      n_head);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  1e-5f);
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,      uint32_t(2)); // il=0 GDN, il=1 FA, il=2 GDN, il=3 FA
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,      std::vector<uint32_t>({ hd / 4, hd / 4, hd / 4, hd / 4 }));
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,              uint32_t(4));
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,               n_embd);
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,               hd);
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,           n_head);
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,              uint32_t(2));

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t devs[] = { cpu_dev, nullptr };

    llama_model_params mparams = llama_model_default_params();
    mparams.progress_callback = silent_progress;
    mparams.devices           = devs;

    size_t s = seed;
    return llama_model_ptr(llama_model_init_from_user(gctx.get(), init_tensor_data, &s, mparams));
}

struct eval_capture {
    std::map<std::string, std::vector<std::vector<float>>> tensors;
};

static bool capture_eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * cap = static_cast<eval_capture *>(user_data);
    const std::string name(t->name);
    const bool want =
        name == "euler_block_step-2" ||
        name == "euler_layer_step-1" ||
        name == "euler_layer_step-2" ||
        name == "l_out-1";
    if (!want) {
        return false;
    }
    if (ask) {
        return true;
    }
    if (t->type != GGML_TYPE_F32) {
        return true;
    }
    std::vector<float> buf((size_t) ggml_nelements(t));
    ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));
    cap->tensors[name].push_back(std::move(buf));
    return true;
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) {
        return INFINITY;
    }
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

struct run_result {
    std::vector<std::vector<float>> taps;
    eval_capture cap;
    bool ok = false;
};

static run_result run_decode_with_euler(
        llama_model * model,
        uint32_t n_layer,
        uint32_t n_embd,
        const std::vector<llama_token> & tokens,
        const char * euler_env) {
    run_result out;
    env_guard g_loop("LLAMA_QWEN35_EULER_LOOP");
    env_guard g_step("LLAMA_QWEN35_EULER_STEP");
    env_guard g_bypass("LLAMA_QWEN35_EULER_DECODE_BYPASS");
    g_step.unset();
    g_bypass.unset();
    if (euler_env && euler_env[0] != '\0') {
        g_loop.set(euler_env);
    } else {
        g_loop.unset();
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = 128;
    cparams.n_batch         = 32;
    cparams.n_ubatch        = 32;
    cparams.n_threads       = 2;
    cparams.n_threads_batch = 2;
    cparams.cb_eval           = capture_eval_cb;
    cparams.cb_eval_user_data = &out.cap;

    llama_context_ptr ctx(llama_init_from_model(model, cparams));
    if (!ctx) {
        return out;
    }

    for (uint32_t il = 0; il < n_layer; ++il) {
        llama_set_embeddings_layer_inp(ctx.get(), il, true);
    }

    llama_batch batch = llama_batch_init((int32_t) tokens.size(), 0, 1);
    for (size_t i = 0; i < tokens.size(); ++i) {
        common_batch_add(batch, tokens[i], (llama_pos) i, { 0 }, i + 1 == tokens.size());
    }

    const int rc = llama_decode(ctx.get(), batch);
    llama_batch_free(batch);
    if (rc != 0) {
        return out;
    }

    out.taps.resize(n_layer);
    const size_t n_floats = tokens.size() * (size_t) n_embd;
    for (uint32_t il = 0; il < n_layer; ++il) {
        const float * ptr = llama_get_embeddings_layer_inp(ctx.get(), il);
        if (!ptr) {
            return out;
        }
        out.taps[il].assign(ptr, ptr + n_floats);
    }
    out.ok = true;
    return out;
}

static void test_qwen35_euler_final_pass_taps() {
    printf("[test_qwen35_euler_final_pass_taps]\n");

    const uint32_t n_layer = 4;
    const uint32_t n_embd  = 64;
    llama_model_ptr model = make_synthetic_qwen35_model(n_layer, n_embd, 20261201u);
    REQUIRE(model != nullptr);

    const std::vector<llama_token> tokens = { 1, 7, 19 };

    // 1. Baseline 1-pass (Euler disabled)
    const run_result ref = run_decode_with_euler(model.get(), n_layer, n_embd, tokens, "off");
    REQUIRE(ref.ok);

    // 2. Euler BLOCK mode: layers [1, 3), K = 3 passes (k = 0, 1, 2)
    //    il = 1 (FA) and il = 2 (GDN) are inside the looped core.
    {
        const run_result blk = run_decode_with_euler(model.get(), n_layer, n_embd, tokens, "1:3:3:block");
        REQUIRE(blk.ok);

        const auto it_step = blk.cap.tensors.find("euler_block_step-2");
        const auto it_l1   = blk.cap.tensors.find("l_out-1");
        REQUIRE(it_step != blk.cap.tensors.end() && it_step->second.size() == 3);
        REQUIRE(it_l1   != blk.cap.tensors.end() && it_l1->second.size() == 3);

        // Pre-loop il=0 must be bit-identical to 1-pass baseline
        CHECK(max_abs_diff(blk.taps[0], ref.taps[0]) == 0.0f);

        // Loop entry il=1: final pass k=2 input is euler_block_step-2 after pass k=1 (index 1),
        // NOT pass k=0 input (ref.taps[1]).
        const float d1_vs_pass0 = max_abs_diff(blk.taps[1], ref.taps[1]);
        const float d1_vs_pass2 = max_abs_diff(blk.taps[1], it_step->second[1]);
        printf("  block mode il=1: diff_vs_pass0=%.6f diff_vs_final_pass=%.6f\n", d1_vs_pass0, d1_vs_pass2);
        CHECK(d1_vs_pass0 > 1e-3f);
        CHECK(d1_vs_pass2 == 0.0f);

        // Loop interior il=2: final pass k=2 input is l_out-1 from pass k=2 (index 2),
        // NOT pass k=0 input (it_l1->second[0] / ref.taps[2]).
        const float d2_vs_pass0 = max_abs_diff(blk.taps[2], it_l1->second[0]);
        const float d2_vs_pass2 = max_abs_diff(blk.taps[2], it_l1->second[2]);
        printf("  block mode il=2: diff_vs_pass0=%.6f diff_vs_final_pass=%.6f\n", d2_vs_pass0, d2_vs_pass2);
        CHECK(d2_vs_pass0 > 1e-3f);
        CHECK(d2_vs_pass2 == 0.0f);

        // Post-loop il=3: input is euler_block_step-2 after final pass k=2 (index 2)
        CHECK(max_abs_diff(blk.taps[3], it_step->second[2]) == 0.0f);
    }

    // 3. Euler LAYER mode: layers [1, 3), K = 3 passes per layer
    {
        const run_result lay = run_decode_with_euler(model.get(), n_layer, n_embd, tokens, "1:3:3:layer");
        REQUIRE(lay.ok);

        const auto it_s1 = lay.cap.tensors.find("euler_layer_step-1");
        const auto it_s2 = lay.cap.tensors.find("euler_layer_step-2");
        REQUIRE(it_s1 != lay.cap.tensors.end() && it_s1->second.size() == 3);
        REQUIRE(it_s2 != lay.cap.tensors.end() && it_s2->second.size() == 3);

        CHECK(max_abs_diff(lay.taps[0], ref.taps[0]) == 0.0f);

        // For il=1 in layer mode, pass k=2 input is euler_layer_step-1 after pass k=1 (index 1)
        const float d1_vs_pass0 = max_abs_diff(lay.taps[1], ref.taps[1]);
        const float d1_vs_pass2 = max_abs_diff(lay.taps[1], it_s1->second[1]);
        printf("  layer mode il=1: diff_vs_pass0=%.6f diff_vs_final_pass=%.6f\n", d1_vs_pass0, d1_vs_pass2);
        CHECK(d1_vs_pass0 > 1e-3f);
        CHECK(d1_vs_pass2 == 0.0f);

        // For il=2 in layer mode, pass k=0 input is euler_layer_step-1[2] and pass k=2 input is euler_layer_step-2[1]
        const float d2_vs_pass0 = max_abs_diff(lay.taps[2], it_s1->second[2]);
        const float d2_vs_pass2 = max_abs_diff(lay.taps[2], it_s2->second[1]);
        printf("  layer mode il=2: diff_vs_pass0=%.6f diff_vs_final_pass=%.6f\n", d2_vs_pass0, d2_vs_pass2);
        CHECK(d2_vs_pass0 > 1e-3f);
        CHECK(d2_vs_pass2 == 0.0f);

        // Post-loop il=3: input is euler_layer_step-2 after final pass k=2 (index 2)
        CHECK(max_abs_diff(lay.taps[3], it_s2->second[2]) == 0.0f);
    }
}

} // namespace

int main() {
    ggml_backend_load_all();
    llama_backend_init();

    test_qwen35_euler_final_pass_taps();

    llama_backend_free();

    if (g_failures > 0) {
        fprintf(stderr, "test-qwen35-euler-layer-inp: FAILED (%d failures)\n", g_failures);
        return 1;
    }

    printf("test-qwen35-euler-layer-inp: PASSED\n");
    return 0;
}
