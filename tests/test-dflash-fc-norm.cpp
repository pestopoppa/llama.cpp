// DFLASH-FC-NORM: opt-in per-tap RMSNorm before `fc` (dflash.fc_norm) vs S4 segmented_rmsnorm(tap, W|None, eps).
// Deterministic CPU tests against an independent FP64 reference. Optional: --export-parity <path.json>.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"

#include "llama-arch.h"
#include "llama-ext.h"
#include "llama-model.h"
#include "llama-model-saver.h"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

static int g_failures = 0;

#define CHECK(cond) \
    do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++g_failures; } } while (0)
#define REQUIRE(cond) \
    do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++g_failures; return; } } while (0)

namespace {

constexpr float EPS = 1e-6f;
constexpr int   N_TOK = 6, N_TAPS = 5, N_EMBD = 64;

static bool silent_progress(float, void *) { return true; }

// deterministic weights by tensor name; overrides let tests inject specific tensors
struct weight_store {
    std::map<std::string, std::vector<float>> data;
};
static weight_store g_ws;

static std::vector<float> make_aux_weights(int n_feat);

static void init_tensor_data(struct ggml_tensor * t, void *) {
    std::mt19937 gen(std::hash<std::string>{}(t->name) ^ 0x5eedu);
    const bool is_norm = std::strstr(t->name, "norm") != nullptr;
    std::normal_distribution<float> dis(is_norm ? 1.0f : 0.0f, is_norm ? 0.1f : 0.08f);
    const int64_t ne = ggml_nelements(t);
    std::vector<float> v((size_t) ne);
    for (auto & x : v) { x = dis(gen); }
    if (std::strcmp(t->name, "enc.aux_norm.weight") == 0) { v = make_aux_weights((int) t->ne[0]); }
    if (std::strstr(t->name, ".scale") != nullptr) { std::fill(v.begin(), v.end(), 1.0f); }
    if (t->type == GGML_TYPE_F32) {
        g_ws.data[t->name] = v;
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> h((size_t) ne);
        for (int64_t i = 0; i < ne; ++i) {
            h[(size_t) i] = ggml_fp32_to_fp16(v[(size_t) i]);
            v[(size_t) i] = ggml_fp16_to_fp32(h[(size_t) i]);
        }
        g_ws.data[t->name] = v;
        ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
    } else {
        GGML_ABORT("unexpected tensor type");
    }
}

static llama_model_params cpu_mparams(ggml_backend_dev_t * devs) {
    llama_model_params mp = llama_model_default_params();
    mp.progress_callback = silent_progress;
    mp.devices = devs;
    return mp;
}

enum fcn_mode { FCN_OMIT, FCN_FALSE, FCN_TRUE };

// builds the metadata gguf (+ optional explicit aux_norm tensor of {n_feat, N_TAPS})
static gguf_context_ptr make_meta(uint32_t n_feat, fcn_mode mode, bool with_aux, ggml_context_ptr & tctx) {
    gguf_context_ptr gctx(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_DFLASH, gctx.get());
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_DFLASH));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                  uint32_t(32));
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(128));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            uint32_t(N_EMBD));
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(1));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(128));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, EPS);
    ms.add_kv(LLM_KV_DFLASH_BLOCK_SIZE,           uint32_t(4));
    ms.add_kv(LLM_KV_TARGET_HIDDEN_SIZE,          n_feat);
    if (mode != FCN_OMIT) { ms.add_kv(LLM_KV_DFLASH_FC_NORM, mode == FCN_TRUE); }
    const int32_t layers[N_TAPS] = { 0, 1, 2, 3, 4 };
    gguf_set_arr_data(gctx.get(), LLM_KV(LLM_ARCH_DFLASH)(LLM_KV_TARGET_LAYERS).c_str(),
            GGUF_TYPE_INT32, layers, N_TAPS);
    if (with_aux) {
        ggml_init_params ip = { 1 << 20, nullptr, true };
        tctx.reset(ggml_init(ip));
        ggml_tensor * t = ggml_new_tensor_2d(tctx.get(), GGML_TYPE_F32, n_feat, N_TAPS);
        ggml_set_name(t, "enc.aux_norm.weight");
        gguf_add_tensor(gctx.get(), t);
    }
    return gctx;
}

struct run_out {
    std::vector<float> aux;  // captured enc_aux_norm (empty if never emitted)
    std::vector<float> out;  // enc_norm_out
    bool saw_aux = false;
    bool ok = false;
};

static bool cb_eval(struct ggml_tensor * t, bool ask, void * ud) {
    auto * r = (run_out *) ud;
    if (std::strcmp(t->name, "enc_aux_norm") != 0) { return !ask; }
    if (ask) { return true; }
    r->saw_aux = true;
    r->aux.resize((size_t) ggml_nelements(t));
    ggml_backend_tensor_get(t, r->aux.data(), 0, ggml_nbytes(t));
    return true;
}

static llama_model_ptr make_dummy_target_model() {
    ggml_backend_dev_t devs[] = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr };
    gguf_context_ptr gctx(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_LLAMA, gctx.get());
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                  uint32_t(32));
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(128));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            uint32_t(N_EMBD));
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(1));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(128));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, EPS);
    return llama_model_ptr(llama_model_init_from_user(gctx.get(), init_tensor_data, nullptr, cpu_mparams(devs)));
}

static llama_context * g_ctx_other = nullptr;

static run_out encode(llama_model * model, const std::vector<float> & x, int /*n_in*/) {
    run_out r;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 64; cp.n_batch = 64; cp.n_ubatch = 64;
    cp.ctx_other = g_ctx_other;
    cp.cb_eval = cb_eval;
    cp.cb_eval_user_data = &r;
    llama_context_ptr ctx(llama_init_from_model(model, cp));
    if (!ctx) { return r; }
    llama_set_embeddings_nextn(ctx.get(), true, false);
    std::vector<float> buf = x;
    llama_batch b = {
        /* .n_tokens = */ N_TOK,
        /* .token    = */ nullptr,
        /* .embd     = */ buf.data(),
        /* .pos      = */ nullptr,
        /* .n_seq_id = */ nullptr,
        /* .seq_id   = */ nullptr,
        /* .logits   = */ nullptr,
        /* .parent   = */ nullptr,
    };
    const int rc = llama_encode(ctx.get(), b);
    if (rc != 0) { return r; }
    const float * e = llama_get_embeddings_nextn(ctx.get());
    if (!e) { return r; }
    r.out.assign(e, e + (size_t) N_TOK * N_EMBD);
    r.ok = true;
    return r;
}

// ---- FP64 references ----
static std::vector<double> ref_segmented_rmsnorm(const std::vector<float> & x, const std::vector<float> * w,
        int n_tokens, int n_taps, int n_feat, double eps) {
    std::vector<double> y((size_t) n_tokens * n_taps * n_feat);
    for (int t = 0; t < n_tokens; ++t) {
        for (int k = 0; k < n_taps; ++k) {
            const float * s = &x[((size_t) t * n_taps + k) * n_feat];
            double ss = 0;
            for (int f = 0; f < n_feat; ++f) { ss += (double) s[f] * s[f]; }
            const double inv = 1.0 / std::sqrt(ss / n_feat + eps);
            for (int f = 0; f < n_feat; ++f) {
                double v = s[f] * inv;
                if (w) { v *= (*w)[(size_t) k * n_feat + f]; }
                y[((size_t) t * n_taps + k) * n_feat + f] = v;
            }
        }
    }
    return y;
}

static std::vector<double> ref_encoder_forward(const std::vector<float> & x, const std::vector<float> & fc_w,
        const std::vector<float> & enc_norm_w, const std::vector<float> * aux_w, bool use_fc_norm,
        int n_tokens, int n_taps, int n_feat, int n_embd, double eps) {
    const int n_in = n_taps * n_feat;
    std::vector<double> a;
    if (use_fc_norm) {
        a = ref_segmented_rmsnorm(x, aux_w, n_tokens, n_taps, n_feat, eps);
    } else {
        a.assign(x.begin(), x.end());
    }
    std::vector<double> out((size_t) n_tokens * n_embd);
    for (int t = 0; t < n_tokens; ++t) {
        std::vector<double> h(n_embd, 0.0);
        for (int o = 0; o < n_embd; ++o) {
            double s = 0;
            for (int i = 0; i < n_in; ++i) { s += a[(size_t) t * n_in + i] * (double) fc_w[(size_t) o * n_in + i]; }
            h[o] = s;
        }
        double ss = 0;
        for (double v : h) { ss += v * v; }
        const double inv = 1.0 / std::sqrt(ss / n_embd + eps);
        for (int o = 0; o < n_embd; ++o) { out[(size_t) t * n_embd + o] = h[o] * inv * enc_norm_w[o]; }
    }
    return out;
}

// BOS-sink spike input: token 0 huge per-tap RMS (+ one 91136 outlier in tap 4), tokens 1.. tiny.
static std::vector<float> make_spike_input(int n_feat) {
    static const double bos[N_TAPS] = { 8.27, 26.63, 963.47, 7725.04, 9145.38 };
    static const double asst[N_TAPS] = { 0.071, 0.216, 0.713, 1.412, 3.260 };
    std::vector<float> x((size_t) N_TOK * N_TAPS * n_feat);
    std::mt19937 gen(1234);
    std::normal_distribution<double> nd(0.0, 1.0);
    for (int t = 0; t < N_TOK; ++t) {
        for (int k = 0; k < N_TAPS; ++k) {
            float * s = &x[((size_t) t * N_TAPS + k) * n_feat];
            std::vector<double> v(n_feat);
            double ss = 0;
            for (auto & e : v) { e = nd(gen); ss += e * e; }
            const double scale = (t == 0 ? bos[k] : asst[k]) / std::sqrt(ss / n_feat);
            for (int f = 0; f < n_feat; ++f) { s[f] = (float) (v[f] * scale); }
        }
    }
    x[((size_t) 0 * N_TAPS + 4) * n_feat + 3] = 91136.0f;
    return x;
}

static std::vector<float> make_aux_weights(int n_feat) {
    std::vector<float> w((size_t) N_TAPS * n_feat);
    for (int k = 0; k < N_TAPS; ++k) {
        for (int f = 0; f < n_feat; ++f) { w[(size_t) k * n_feat + f] = 0.5f + 0.25f * k + 0.01f * (f % 17); }
    }
    return w;
}

static double max_diff(const std::vector<float> & a, const std::vector<double> & b) {
    if (a.size() != b.size()) { return 1e30; }
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) { m = std::max(m, std::fabs((double) a[i] - b[i])); }
    return m;
}
static float max_diff_f(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) { return 1e30f; }
    float m = 0;
    for (size_t i = 0; i < a.size(); ++i) { m = std::max(m, std::fabs(a[i] - b[i])); }
    return m;
}

struct built {
    llama_model_ptr model;
    std::vector<float> fc_w, enc_w, aux_w; // aux_w empty when weightless
};

static built build(uint32_t n_feat, fcn_mode mode, bool with_aux) {
    built b;
    ggml_backend_dev_t devs[] = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr };
    ggml_context_ptr tctx;
    gguf_context_ptr g = make_meta(n_feat, mode, with_aux, tctx);
    g_ws.data.clear();
    b.model.reset(llama_model_init_from_user(g.get(), init_tensor_data, nullptr, cpu_mparams(devs)));
    if (!b.model) { return b; }
    if (with_aux) {
        b.aux_w = g_ws.data["enc.aux_norm.weight"];
    }
    b.fc_w  = g_ws.data["fc.weight"];
    b.enc_w = g_ws.data["enc.output_norm.weight"];
    return b;
}

static void check_against_ref(const built & b, uint32_t n_feat, bool fc_norm, const char * tag) {
    REQUIRE(b.model);
    REQUIRE(!b.fc_w.empty() && !b.enc_w.empty());
    const int n_in = N_TAPS * (int) n_feat;
    std::vector<float> x = make_spike_input((int) n_feat);
    run_out r = encode(b.model.get(), x, n_in);
    REQUIRE(r.ok);
    const std::vector<float> * w = b.aux_w.empty() ? nullptr : &b.aux_w;
    if (fc_norm) {
        REQUIRE(r.saw_aux);
        for (float v : r.aux) { CHECK(std::isfinite(v)); }
        auto ref = ref_segmented_rmsnorm(x, w, N_TOK, N_TAPS, (int) n_feat, EPS);
        const double d = max_diff(r.aux, ref);
        fprintf(stderr, "%s: enc_aux_norm max|diff| = %g\n", tag, d);
        CHECK(d <= 1e-5);
        if (!w) {
            for (int t = 0; t < N_TOK; ++t) {
                for (int k = 0; k < N_TAPS; ++k) {
                    double ss = 0;
                    for (int f = 0; f < (int) n_feat; ++f) {
                        const double v = r.aux[((size_t) t * N_TAPS + k) * n_feat + f];
                        ss += v * v;
                    }
                    CHECK(std::fabs(std::sqrt(ss / n_feat) - 1.0) < 1e-4);
                }
            }
        }
    } else {
        CHECK(!r.saw_aux);
    }
    auto ref = ref_encoder_forward(x, b.fc_w, b.enc_w, w, fc_norm, N_TOK, N_TAPS, (int) n_feat, N_EMBD, EPS);
    const double d = max_diff(r.out, ref);
    fprintf(stderr, "%s: enc_norm_out max|diff| = %g\n", tag, d);
    CHECK(d <= 1e-5);
}

// ---- tests ----
static void test_fc_norm_false_bit_exact() {
    built a = build(N_EMBD, FCN_OMIT, false);
    built b = build(N_EMBD, FCN_FALSE, false);
    REQUIRE(a.model && b.model);
    std::vector<float> x = make_spike_input(N_EMBD);
    run_out ra = encode(a.model.get(), x, N_TAPS * N_EMBD);
    run_out rb = encode(b.model.get(), x, N_TAPS * N_EMBD);
    REQUIRE(ra.ok && rb.ok);
    CHECK(!ra.saw_aux && !rb.saw_aux);
    CHECK(ra.out.size() == rb.out.size() && std::memcmp(ra.out.data(), rb.out.data(), ra.out.size() * sizeof(float)) == 0);
    check_against_ref(b, N_EMBD, false, "fc_norm=false");
}

static void test_fc_norm_true_weightless_bos_spike() {
    built c = build(N_EMBD, FCN_TRUE, false);
    check_against_ref(c, N_EMBD, true, "fc_norm=true weightless");
    REQUIRE(c.model);
    built off = build(N_EMBD, FCN_FALSE, false);
    REQUIRE(off.model);
    std::vector<float> x  = make_spike_input(N_EMBD);
    std::vector<float> x2 = x;
    for (int f = 0; f < N_EMBD; ++f) {
        x2[((size_t) 0 * N_TAPS + 4) * N_EMBD + f] *= 10.0f;
        x2[((size_t) 1 * N_TAPS + 4) * N_EMBD + f] *= 100.0f;
    }
    run_out r1 = encode(c.model.get(), x, N_TAPS * N_EMBD), r2 = encode(c.model.get(), x2, N_TAPS * N_EMBD);
    REQUIRE(r1.ok && r2.ok);
    const float d_on = max_diff_f(r1.out, r2.out);
    run_out o1 = encode(off.model.get(), x, N_TAPS * N_EMBD), o2 = encode(off.model.get(), x2, N_TAPS * N_EMBD);
    REQUIRE(o1.ok && o2.ok);
    const float d_off = max_diff_f(o1.out, o2.out);
    fprintf(stderr, "scale invariance: fc_norm=true delta %g, fc_norm=false delta %g\n", d_on, d_off);
    CHECK(d_on < 1e-4f);
    CHECK(d_off > 0.05f);
}

static void test_fc_norm_true_weighted_aux_norm() {
    built d = build(N_EMBD, FCN_TRUE, true);
    CHECK(!d.aux_w.empty());
    check_against_ref(d, N_EMBD, true, "fc_norm=true weighted");
}

static void test_fc_norm_shrunk_drafter_width() {
    built e = build(128, FCN_TRUE, false);
    check_against_ref(e, 128, true, "shrunk weightless");
    built f = build(128, FCN_TRUE, true);
    check_against_ref(f, 128, true, "shrunk weighted");
}

static void roundtrip(fcn_mode mode, bool with_aux, const char * tag) {
    ggml_backend_dev_t devs[] = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr };
    const int n_in = N_TAPS * N_EMBD;
    const int n_ff = 128;
    const int hd = N_EMBD / 2;

    gguf_context_ptr gctx(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_DFLASH, gctx.get());
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_DFLASH));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                  uint32_t(32));
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(128));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            uint32_t(N_EMBD));
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(1));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(n_ff));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, EPS);
    ms.add_kv(LLM_KV_DFLASH_BLOCK_SIZE,           uint32_t(4));
    ms.add_kv(LLM_KV_TARGET_HIDDEN_SIZE,          uint32_t(N_EMBD));
    if (mode != FCN_OMIT) { ms.add_kv(LLM_KV_DFLASH_FC_NORM, mode == FCN_TRUE); }
    const int32_t layers[N_TAPS] = { 0, 1, 2, 3, 4 };
    gguf_set_arr_data(gctx.get(), LLM_KV(LLM_ARCH_DFLASH)(LLM_KV_TARGET_LAYERS).c_str(),
            GGUF_TYPE_INT32, layers, N_TAPS);

    // Allocate real F32 tensors + payloads in a ggml context and serialize to a real GGUF file on disk.
    ggml_init_params ip = { 8ULL << 20, nullptr, false };
    ggml_context_ptr tctx(ggml_init(ip));
    REQUIRE(tctx);
    std::vector<float> fc_w, enc_w, aux_w;
    auto add_t = [&](const char * name, int64_t ne0, int64_t ne1) {
        ggml_tensor * t = ne1 > 0 ? ggml_new_tensor_2d(tctx.get(), GGML_TYPE_F32, ne0, ne1)
                                  : ggml_new_tensor_1d(tctx.get(), GGML_TYPE_F32, ne0);
        ggml_set_name(t, name);
        std::mt19937 gen(std::hash<std::string>{}(name) ^ 0x5eedu);
        const bool is_norm = std::strstr(name, "norm") != nullptr;
        std::normal_distribution<float> dis(is_norm ? 1.0f : 0.0f, is_norm ? 0.1f : 0.08f);
        const int64_t ne = ggml_nelements(t);
        std::vector<float> v((size_t) ne);
        for (auto & x : v) { x = dis(gen); }
        if (std::strcmp(name, "enc.aux_norm.weight") == 0) { v = make_aux_weights((int) ne0); }
        std::memcpy(t->data, v.data(), v.size() * sizeof(float));
        if (std::strcmp(name, "fc.weight") == 0)              { fc_w  = v; }
        if (std::strcmp(name, "enc.output_norm.weight") == 0) { enc_w = v; }
        if (std::strcmp(name, "enc.aux_norm.weight") == 0)    { aux_w = v; }
        gguf_add_tensor(gctx.get(), t);
    };
    add_t("fc.weight",               n_in,   N_EMBD);
    add_t("enc.output_norm.weight",  N_EMBD, 0);
    add_t("output_norm.weight",      N_EMBD, 0);
    if (with_aux) {
        add_t("enc.aux_norm.weight", N_EMBD, N_TAPS);
    }
    add_t("blk.0.attn_norm.weight",   N_EMBD, 0);
    add_t("blk.0.attn_q.weight",      N_EMBD, N_EMBD);
    add_t("blk.0.attn_k.weight",      N_EMBD, N_EMBD);
    add_t("blk.0.attn_v.weight",      N_EMBD, N_EMBD);
    add_t("blk.0.attn_output.weight", N_EMBD, N_EMBD);
    add_t("blk.0.attn_q_norm.weight", hd,     0);
    add_t("blk.0.attn_k_norm.weight", hd,     0);
    add_t("blk.0.ffn_norm.weight",    N_EMBD, 0);
    add_t("blk.0.ffn_gate.weight",    N_EMBD, n_ff);
    add_t("blk.0.ffn_down.weight",    n_ff,   N_EMBD);
    add_t("blk.0.ffn_up.weight",      N_EMBD, n_ff);

    char path[128];
    snprintf(path, sizeof(path), "/tmp/test_dflash_fc_norm_%d_%d_%d.gguf", (int) getpid(), (int) mode, with_aux ? 1 : 0);
    REQUIRE(gguf_write_to_file(gctx.get(), path, false));

    llama_model_params mp = cpu_mparams(devs);
    mp.use_mmap = false;
    llama_model_ptr m(llama_model_load_from_file(path, mp));
    std::remove(path);
    REQUIRE(m);
    built b;
    b.model = std::move(m);
    b.fc_w = std::move(fc_w); b.enc_w = std::move(enc_w); b.aux_w = std::move(aux_w);
    check_against_ref(b, N_EMBD, mode == FCN_TRUE, tag);
}

static void test_fc_norm_gguf_file_roundtrip() {
    roundtrip(FCN_OMIT,  false, "gguf fc_norm=omit");
    roundtrip(FCN_FALSE, false, "gguf fc_norm=false");
    roundtrip(FCN_TRUE,  false, "gguf fc_norm=true weightless");
    roundtrip(FCN_TRUE,  true,  "gguf fc_norm=true weighted");
}

static void write_arr(FILE * f, const char * k, const std::vector<float> & v) {
    fprintf(f, "\"%s\": [", k);
    for (size_t i = 0; i < v.size(); ++i) { fprintf(f, "%s%.9g", i ? "," : "", v[i]); }
    fprintf(f, "]");
}

static void export_parity(const char * path) {
    built c = build(N_EMBD, FCN_TRUE, false);
    built d = build(N_EMBD, FCN_TRUE, true);
    REQUIRE(c.model && d.model);
    std::vector<float> x = make_spike_input(N_EMBD);
    run_out rc = encode(c.model.get(), x, N_TAPS * N_EMBD);
    run_out rd = encode(d.model.get(), x, N_TAPS * N_EMBD);
    REQUIRE(rc.ok && rd.ok);
    FILE * f = std::fopen(path, "w");
    REQUIRE(f);
    fprintf(f, "{\"n_tokens\": %d, \"n_taps\": %d, \"n_feat\": %d, \"eps\": 1e-6,\n", N_TOK, N_TAPS, N_EMBD);
    write_arr(f, "input", x);                     fprintf(f, ",\n");
    write_arr(f, "aux_norm_weight", d.aux_w);     fprintf(f, ",\n");
    write_arr(f, "enc_aux_norm_weightless", rc.aux); fprintf(f, ",\n");
    write_arr(f, "enc_aux_norm_weighted", rd.aux);   fprintf(f, "}\n");
    std::fclose(f);
}

} // namespace

int main(int argc, char ** argv) {
    llama_backend_init();
    llama_model_ptr tgt_model = make_dummy_target_model();
    if (!tgt_model) {
        fprintf(stderr, "test-dflash-fc-norm: FAILED to create dummy target model\n");
        return 1;
    }
    llama_context_params tgt_cp = llama_context_default_params();
    tgt_cp.n_ctx = 64; tgt_cp.n_batch = 64; tgt_cp.n_ubatch = 64;
    llama_context_ptr tgt_ctx(llama_init_from_model(tgt_model.get(), tgt_cp));
    if (!tgt_ctx) {
        fprintf(stderr, "test-dflash-fc-norm: FAILED to create dummy target context\n");
        return 1;
    }
    g_ctx_other = tgt_ctx.get();

    const char * export_path = nullptr;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--export-parity") == 0) { export_path = argv[i + 1]; }
    }
    test_fc_norm_false_bit_exact();
    test_fc_norm_true_weightless_bos_spike();
    test_fc_norm_true_weighted_aux_norm();
    test_fc_norm_shrunk_drafter_width();
    test_fc_norm_gguf_file_roundtrip();
    if (export_path) { export_parity(export_path); }
    g_ctx_other = nullptr;
    if (g_failures) {
        fprintf(stderr, "test-dflash-fc-norm: FAILED (%d failures)\n", g_failures);
        return 1;
    }
    printf("test-dflash-fc-norm: PASSED\n");
    return 0;
}
