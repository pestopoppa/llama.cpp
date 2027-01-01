#include "speculative-bifocal.h"
#include "llama-cpp.h"
#include "llama-model.h"
#include "llama-model-saver.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>

static constexpr auto path = "/mnt/raid0/llm/artifacts/bifocal_anchor_residual_df2_v1/bifocal_drafter.gguf";

static float difference(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size());
    float error = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        GGML_ASSERT(std::isfinite(a[i] - b[i]));
        error = std::max(error, std::abs(a[i] - b[i]));
    }
    return error;
}

static void test_weights() {
    auto r = common_bifocal_anchor_residual::load_gguf(path);
    GGML_ASSERT(r.near_window == 2048 && r.far_slots == 496 && r.refresh_stride == 4 && r.target_layer == 39);
    GGML_ASSERT(r.n_kv_heads == 2 && r.group == 8 && r.head_dim == 256 && r.hidden == 2048 && r.attention_scale == 0.0625f);
    const std::string cmd = "\"" BIFOCAL_PYTHON "\" \"" BIFOCAL_ORACLE "\" " + std::string(path);
    FILE * pipe = popen(cmd.c_str(), "r");
    GGML_ASSERT(pipe);
    auto read = [&](auto & data) {
        GGML_ASSERT(fread(data.data(), sizeof(data[0]), data.size(), pipe) == data.size());
    };
    std::vector<float> q(7 * 4096), k(3075 * 512), v(k.size()), out(2048, 1), expected(2048);
    std::vector<int32_t> slots(496);
    read(q);
    read(k);
    read(v);
    read(slots);
    GGML_ASSERT(r.select_slots(q.data(), k.data(), 3072) == slots);
    std::vector<float> fk, fv;
    for (int id : slots) {
        fk.insert(fk.end(), k.begin() + id * 512, k.begin() + (id + 1) * 512);
        fv.insert(fv.end(), v.begin() + id * 512, v.begin() + (id + 1) * 512);
    }
    for (int length : {2048, 3072, 3075}) {
        read(expected);
        const int n = length <= 2048 ? 0 : 496;
        r.apply_residual(n ? q.data() + (length - 3069) * 4096 : nullptr, 1, k.data() + (length - 2048) * 512,
                2048, fk.data(), fv.data(), n, out.data());
        const float err = difference(out, expected);
        printf("T=%d slots=%d Python max_abs_diff=%.9g\n", length, n, err);
        GGML_ASSERT(err <= (n ? 1e-4f : 0.0f));
    }
    GGML_ASSERT(pclose(pipe) == 0);
}

static void init_tensor(ggml_tensor * t, void *) {
    std::mt19937 gen(std::hash<std::string>{}(t->name));
    std::normal_distribution<float> dist(strstr(t->name, "norm") ? 1.0f : 0.0f, 0.08f);
    std::vector<float> data(ggml_nelements(t));
    for (auto & x : data) {
        x = dist(gen);
    }
    GGML_ASSERT(t->type == GGML_TYPE_F32);
    ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
}

static llama_model_ptr make_model(llm_arch arch) {
    gguf_context_ptr meta(gguf_init_empty());
    llama_model_saver ms(arch, meta.get());
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE, llm_arch_name(arch));
    ms.add_kv(LLM_KV_VOCAB_SIZE, 32u);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL, "no_vocab");
    ms.add_kv(LLM_KV_CONTEXT_LENGTH, 128u);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH, 64u);
    ms.add_kv(LLM_KV_BLOCK_COUNT, 1u);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, 128u);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, 2u);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, 2u);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-6f);
    if (arch == LLM_ARCH_DFLASH) {
        ms.add_kv(LLM_KV_DFLASH_BLOCK_SIZE, 4u);
        ms.add_kv(LLM_KV_TARGET_HIDDEN_SIZE, 64u);
        int32_t layer = 0;
        gguf_set_arr_data(meta.get(), LLM_KV(arch)(LLM_KV_TARGET_LAYERS).c_str(), GGUF_TYPE_INT32, &layer, 1);
    }
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    return llama_model_ptr(llama_model_init_from_user(meta.get(), init_tensor, nullptr, mp));
}

static void test_graph() {
    auto target = make_model(LLM_ARCH_LLAMA);
    auto draft = make_model(LLM_ARCH_DFLASH);
    GGML_ASSERT(target && draft);
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = 64;
    cp.n_threads = cp.n_threads_batch = 2;
    llama_context_ptr tgt(llama_init_from_model(target.get(), cp));
    GGML_ASSERT(tgt && llama_bifocal_capture(tgt.get(), 0, 8, 2, 2, 32));
    llama_token tokens[] = {1, 2, 3, 4};
    auto batch = llama_batch_get_one(tokens, 4);
    GGML_ASSERT(llama_decode(tgt.get(), batch) == 0);
    std::vector<float> q(256), k(256), v(256);
    GGML_ASSERT(llama_bifocal_read_q(tgt.get(), 0, 0, 4, q.data(), q.size()));
    GGML_ASSERT(llama_bifocal_read_kv(tgt.get(), 0, 0, 4, k.data(), v.data(), k.size()));
    GGML_ASSERT(!llama_bifocal_read_kv(tgt.get(), 0, 0, 5, k.data(), v.data(), k.size()));
    common_bifocal_anchor_residual small{2, 2, 2, 2, 1, 32, 0, 64, 0.125f, {}, {}};
    small.k_adapter.resize(2 * 32 * 32);
    small.res_out.resize(64 * 64);
    for (int i = 0; i < 64; ++i) {
        small.k_adapter[i * 32 + i % 32] = 1;
        small.res_out[i * 64 + i] = 1;
    }
    common_bifocal_anchor_residual::slot_cache cache;
    std::vector<float> actual(64, 1), reference(64);
    GGML_ASSERT(!small.prepare(tgt.get(), 0, 2, cache, actual.data()) && actual == reference);
    GGML_ASSERT(small.prepare(tgt.get(), 0, 4, cache, actual.data()) && cache.refresh == 4);
    small.apply_residual(q.data() + 192, 1, k.data() + 128, 2, k.data(), v.data(), 2, reference.data());
    GGML_ASSERT(actual == reference && std::any_of(actual.begin(), actual.end(), [](float x) { return x != 0; }));
    auto next = llama_batch_get_one(tokens, 1);
    GGML_ASSERT(llama_decode(tgt.get(), next) == 0);
    GGML_ASSERT(small.prepare(tgt.get(), 0, 5, cache, actual.data()) && cache.refresh == 4);
    GGML_ASSERT(llama_bifocal_read_q(tgt.get(), 0, 4, 5, q.data(), q.size()));
    GGML_ASSERT(llama_bifocal_read_kv(tgt.get(), 0, 3, 5, k.data() + 128, nullptr, 128));
    small.apply_residual(q.data(), 1, k.data() + 128, 2, k.data(), v.data(), 2, reference.data());
    GGML_ASSERT(actual == reference);

    std::vector<float> h;
    cp.cb_eval_user_data = &h;
    cp.cb_eval = [](ggml_tensor * t, bool ask, void * data) {
        if (strcmp(t->name, "result_norm") != 0) {
            return !ask;
        }
        if (!ask) {
            auto & hidden = *static_cast<std::vector<float> *>(data);
            hidden.resize(ggml_nelements(t));
            ggml_backend_tensor_get(t, hidden.data(), 0, ggml_nbytes(t));
        }
        return true;
    };
    cp.ctx_other = tgt.get();
    cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    llama_context_ptr ctx(llama_init_from_model(draft.get(), cp));
    GGML_ASSERT(ctx);
    llama_set_causal_attn(ctx.get(), false);
    int8_t logits[] = {1, 1, 1, 1};
    batch.logits = logits;
    auto run = [&]() {
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        GGML_ASSERT(llama_decode(ctx.get(), batch) == 0);
        auto * data = llama_get_logits(ctx.get());
        GGML_ASSERT(data);
        return std::vector<float>(data, data + 4 * 32);
    };
    const auto base = run();
    GGML_ASSERT(h.size() == 256 && target->output && target->output->type == GGML_TYPE_F32);
    std::vector<float> head(32 * 64), row(64), expected(128);
    ggml_backend_tensor_get(target->output, head.data(), 0, head.size() * sizeof(float));
    for (int i = 0; i < 64; ++i) {
        row[i] = 0.01f * (i - 32);
    }
    for (int i = 0; i < 128; ++i) {
        double dot = 0;
        for (int j = 0; j < 64; ++j) {
            dot += (h[i / 32 * 64 + j] + row[j]) * head[i % 32 * 64 + j];
        }
        expected[i] = dot;
    }
    GGML_ASSERT(llama_set_dflash_bifocal_residual(ctx.get(), row.data(), 1, 64));
    const auto shifted = run();
    GGML_ASSERT(llama_set_dflash_bifocal_residual(ctx.get(), nullptr, 0, 0));
    const auto cleared = run();
    printf("DFlash logits max_abs_diff=%.9g cleared=%.9g\n", difference(shifted, expected), difference(base, cleared));
    GGML_ASSERT(difference(shifted, expected) <= 1e-4f && difference(base, shifted) > 1e-4f);
    GGML_ASSERT(memcmp(base.data(), cleared.data(), base.size() * sizeof(float)) == 0);
}

int main() {
    llama_backend_init();
    test_graph();
    if (!std::ifstream(path)) {
        fprintf(stderr, "Missing BIFOCAL weights at %s\n", path);
        llama_backend_free();
        return 77;
    }
    test_weights();
    llama_backend_free();
}
