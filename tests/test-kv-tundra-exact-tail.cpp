#include "arg.h"
#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"

#include "llama-arch.h"
#include "llama-kv-cache.h"
#include "llama-model-saver.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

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
    std::normal_distribution<float> dis(is_norm ? 1.0f : 0.0f, is_norm ? 0.02f : 0.075f);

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
    const uint32_t n_ctx   = 1024;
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

using logits = std::vector<float>;
static constexpr int vocab = 64;

static llama_context_ptr context(llama_model * model, ggml_type k, ggml_type v, int tail, int seqs = 1, bool unified = false) {
    auto cp = llama_context_default_params();
    cp.n_ctx = 1024;
    cp.n_seq_max = seqs;
    cp.kv_unified = unified;
    cp.n_batch = cp.n_ubatch = 256;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.type_k = k;
    cp.type_v = v;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if (tail >= 0) {
        cp.kv_exact_tail = tail;
    }
    llama_context_ptr ctx(llama_init_from_model(model, cp));
    GGML_ASSERT(ctx);
    auto * kv = dynamic_cast<llama_kv_cache *>(llama_get_memory(ctx.get()));
    GGML_ASSERT(kv && kv->type_k() == k && kv->type_v() == v);
    GGML_ASSERT(kv->get_k_storage(0)->type == k && kv->get_v_layer_raw(0)->type == v);
    return ctx;
}

static logits decode(llama_context * ctx, int start, int count, int seq = 0, int salt = 0, int batch = 256) {
    logits out;
    auto b = llama_batch_init(batch, 0, 1);
    for (int i = start; i < start + count; ) {
        b.n_tokens = 0;
        while (i < start + count && b.n_tokens < batch) {
            common_batch_add(b, (3 + 17*i + i/7 + salt) % vocab, i, {seq}, true);
            ++i;
        }
        GGML_ASSERT(llama_decode(ctx, b) == 0);
        const float * data = llama_get_logits(ctx);
        GGML_ASSERT(data);
        out.insert(out.end(), data, data + vocab*b.n_tokens);
    }
    llama_batch_free(b);
    for (float v : out) {
        GGML_ASSERT(std::isfinite(v));
    }
    return out;
}

static double max_abs(const logits & a, const logits & b) {
    GGML_ASSERT(a.size() == b.size());
    double result = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        result = std::max(result, std::abs((double) a[i] - b[i]));
    }
    return result;
}

static double mean_kl(const logits & ref, const logits & test, int first) {
    GGML_ASSERT(ref.size() == test.size() && ref.size() > size_t(first*vocab));
    double sum = 0;
    for (size_t j = first*vocab; j < ref.size(); j += vocab) {
        double a = 0, b = 0;
        for (int i = 0; i < vocab; ++i) {
            a += std::exp((double) ref[j+i]);
            b += std::exp((double) test[j+i]);
        }
        for (int i = 0; i < vocab; ++i) {
            sum += std::exp((double) ref[j+i])/a * (ref[j+i] - (double) test[j+i] + std::log(b/a));
        }
    }
    return sum/(ref.size()/vocab - first);
}

static void parity(llama_model * model, ggml_type type, int tail, int len) {
    const auto ref = decode(context(model, GGML_TYPE_F16, GGML_TYPE_F16, 0).get(), 0, len, 0, 0, 1);
    const auto plain = decode(context(model, type, type, -1).get(), 0, len);
    const auto plain_serial = decode(context(model, type, type, 0).get(), 0, len, 0, 0, 1);
    const auto off = decode(context(model, type, type, 0).get(), 0, len);
    GGML_ASSERT(!std::memcmp(plain.data(), off.data(), off.size()*sizeof(float)));
    auto ctx = context(model, type, type, tail);
    const auto result = decode(ctx.get(), 0, len);
    auto * kv = dynamic_cast<llama_kv_cache *>(llama_get_memory(ctx.get()));
    auto sealed_prefix = [&]() {
        std::vector<uint8_t> data;
        for (auto * t : {kv->get_k_storage(0), kv->get_v_layer_raw(0)}) {
            const size_t size = (len - tail - 5)*t->nb[1];
            const size_t offset = data.size();
            data.resize(offset + size);
            ggml_backend_tensor_get(t, data.data() + offset, 0, size);
        }
        return data;
    };
    const auto sealed = sealed_prefix();
    GGML_ASSERT(std::any_of(sealed.begin(), sealed.end(), [](uint8_t b) { return b != 0; }));
    const auto serial = decode(context(model, type, type, tail).get(), 0, len, 0, 0, 1);
    GGML_ASSERT(result == serial);
    const double covered = max_abs({ref.begin(), ref.begin() + tail*vocab},
                                   {result.begin(), result.begin() + tail*vocab});
    const double kl = mean_kl(ref, result, tail);
    const double baseline = mean_kl(ref, plain_serial, tail);
    printf("%s N=%d prompt=%d off=bitwise covered=%.9g serial=bitwise KL=%.9g plain=%.9g\n",
           ggml_type_name(type), tail, len, covered, kl, baseline);
    GGML_ASSERT(covered <= 1e-4);
    GGML_ASSERT(std::isfinite(kl) && kl > 0 && kl <= (type == GGML_TYPE_Q4_0 ? 0.01 : 0.0001));
    GGML_ASSERT(std::isfinite(baseline) && kl <= baseline);

    // Reject different tokens across a wrap, then check every re-decoded logit.
    const int commit = len - 5;
    auto mem = llama_get_memory(ctx.get());
    GGML_ASSERT(llama_memory_seq_rm(mem, 0, commit, -1));
    decode(ctx.get(), commit, 64, 0, 11);
    GGML_ASSERT(llama_memory_seq_rm(mem, 0, commit, -1));
    GGML_ASSERT(llama_memory_seq_pos_max(mem, 0) == commit - 1);
    const auto replay = decode(ctx.get(), commit, len - commit);
    const logits expected(result.begin() + commit*vocab, result.end());
    printf("  rejected=64 rollback max_abs=%.9g\n", max_abs(replay, expected));
    GGML_ASSERT(replay == expected && sealed_prefix() == sealed);
    llama_memory_clear(mem, false);
    GGML_ASSERT(decode(ctx.get(), 0, len) == result);
}

static void sequences(llama_model * model, ggml_type type, bool unified) {
    auto ctx = context(model, type, type, 8, 2, unified);
    auto * mem = llama_get_memory(ctx.get());
    decode(ctx.get(), 0, 80);
    std::vector<uint8_t> state(llama_state_seq_get_size(ctx.get(), 0));
    GGML_ASSERT(!state.empty() && llama_state_seq_get_data(ctx.get(), state.data(), state.size(), 0) == state.size());
    llama_memory_seq_cp(mem, 0, 1, 0, -1);
    const auto expected = decode(ctx.get(), 80, 5);
    decode(ctx.get(), 85, 90, 0, 7);
    GGML_ASSERT(llama_memory_seq_rm(mem, 0, 0, -1));
    const auto copied = decode(ctx.get(), 80, 5, 1);
    GGML_ASSERT(expected == copied);
    llama_memory_clear(mem, true);
    GGML_ASSERT(llama_state_seq_set_data(ctx.get(), state.data(), state.size(), 1) == state.size());
    const auto restored = decode(ctx.get(), 80, 5, 1);
    GGML_ASSERT(expected == restored);
    printf("  %s copy and state restore bitwise\n", unified ? "unified" : "multi-stream");
}

static logits shifted(llama_model * model, ggml_type type) {
    auto ctx = context(model, type, type, 16);
    auto * mem = llama_get_memory(ctx.get());
    decode(ctx.get(), 0, 12, 0, 0, 1);
    GGML_ASSERT(llama_memory_seq_rm(mem, 0, 0, 3));
    llama_memory_seq_add(mem, 0, 3, -1, -3);
    return decode(ctx.get(), 9, 3, 0, 0, 1);
}

static void options() {
    common_params params;
    GGML_ASSERT(params.kv_exact_tail == 0);
    const auto parser = common_params_parser_init(params, LLAMA_EXAMPLE_CLI);
    for (const auto & opt : parser.options) {
        if (opt.args.empty() || std::strcmp(opt.args[0], "--kv-exact-tail")) {
            continue;
        }
        GGML_ASSERT(opt.env && !std::strcmp(opt.env, "LLAMA_KV_EXACT_TAIL"));
        for (int n : {128, 512, 1024, 0}) {
            opt.handler_int(params, n);
            GGML_ASSERT(params.kv_exact_tail == (uint32_t) n);
            GGML_ASSERT(common_context_params_to_llama(params).kv_exact_tail == (uint32_t) n);
        }
        return;
    }
    GGML_ABORT("missing --kv-exact-tail");
}

static void covered_windows(llama_model * model, ggml_type type) {
    for (int n : {4, 8, 16, 128, 512, 1024}) {
        const int len = n;
        const auto ref = decode(context(model, GGML_TYPE_F16, GGML_TYPE_F16, 0).get(), 0, len);
        const auto exact = decode(context(model, type, type, n).get(), 0, len);
        printf("  N=%d prompt=%d vs batched F16 max_abs=%.9g\n", n, len, max_abs(ref, exact));
        GGML_ASSERT(max_abs(ref, exact) <= 1e-4);
    }
    const auto ref = decode(context(model, GGML_TYPE_F16, GGML_TYPE_F16, 0).get(), 0, 8);
    GGML_ASSERT(ref == decode(context(model, type, GGML_TYPE_F16, 8).get(), 0, 8));
    GGML_ASSERT(ref == decode(context(model, GGML_TYPE_F16, type, 8).get(), 0, 8));
}

int main() {
    setbuf(stdout, nullptr);
    llama_log_set(silent_log_cb, nullptr);
    llama_backend_init();
#ifdef _WIN32
    _putenv_s("LLAMA_KV_EXACT_TAIL", "");
#else
    unsetenv("LLAMA_KV_EXACT_TAIL");
#endif
    GGML_ASSERT(llama_context_default_params().kv_exact_tail == 0);
    auto model = make_synthetic_llama_hd64(20261201u);
    GGML_ASSERT(model);
    for (auto type : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0}) {
        parity(model.get(), type, 8, 24);
        parity(model.get(), type, 128, 192);
        parity(model.get(), type, 8, 165);
        parity(model.get(), type, 16, 300);
        GGML_ASSERT(shifted(model.get(), type) == shifted(model.get(), GGML_TYPE_F16));
        sequences(model.get(), type, true);
        sequences(model.get(), type, false);
        covered_windows(model.get(), type);
    }
    options();
    model.reset();
    llama_backend_free();
    puts("PASS");
}
