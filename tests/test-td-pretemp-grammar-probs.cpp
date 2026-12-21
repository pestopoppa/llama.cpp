#include "common.h"
#include "sampling.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama-arch.h"
#include "llama-model-saver.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#define CHECK(x) GGML_ASSERT(x)

static void init_tensor(ggml_tensor * tensor, void *) {
    std::vector<uint8_t> data(ggml_nbytes(tensor), 0);
    ggml_backend_tensor_set(tensor, data.data(), 0, data.size());
}

static llama_model_ptr make_model(int n_vocab) {
    gguf_context_ptr meta(gguf_init_empty());
    llama_model_saver saver(LLM_ARCH_LLAMA, meta.get());
    saver.add_kv(LLM_KV_GENERAL_ARCHITECTURE, "llama");
    saver.add_kv(LLM_KV_VOCAB_SIZE, uint32_t(n_vocab));
    saver.add_kv(LLM_KV_TOKENIZER_MODEL, "gpt2");
    saver.add_kv(LLM_KV_TOKENIZER_PRE, "gpt-2");
    saver.add_kv(LLM_KV_TOKENIZER_BOS_ID, uint32_t(n_vocab - 1));
    saver.add_kv(LLM_KV_TOKENIZER_EOS_ID, uint32_t(n_vocab - 1));
    std::vector<std::string> tokens;
    for (int i = 0; i < n_vocab; ++i) {
        tokens.push_back(std::string(1, char('a' + i)));
    }
    saver.add_kv(LLM_KV_TOKENIZER_LIST, tokens);
    saver.add_kv(LLM_KV_TOKENIZER_MERGES, std::vector<std::string>{});
    saver.add_kv(LLM_KV_CONTEXT_LENGTH, uint32_t(64));
    saver.add_kv(LLM_KV_EMBEDDING_LENGTH, uint32_t(32));
    saver.add_kv(LLM_KV_BLOCK_COUNT, uint32_t(1));
    saver.add_kv(LLM_KV_FEED_FORWARD_LENGTH, uint32_t(64));
    saver.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, uint32_t(2));
    saver.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, uint32_t(2));
    saver.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    return llama_model_ptr(llama_model_init_from_user(meta.get(), init_tensor, nullptr, params));
}

using sampler_ptr = std::unique_ptr<common_sampler, decltype(&common_sampler_free)>;

static void test(llama_model * model, llama_context * ctx, const std::vector<float> & logits,
                 const std::string & grammar, const std::vector<int> & valid, float temp, bool grammar_first, bool truncate = false) {
    common_params_sampling params;
    params.temp = temp;
    params.seed = 123;
    params.top_k = 0;
    params.top_p = 1.0f;
    params.min_p = 0.0f;
    params.grammar = {COMMON_GRAMMAR_TYPE_USER, grammar};
    params.samplers = {COMMON_SAMPLER_TYPE_TEMPERATURE};
    if (truncate) {
        params.top_k = 2;
        params.top_p = 0.6f;
        params.min_p = 0.1f;
        params.samplers = {COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TOP_P,
                           COMMON_SAMPLER_TYPE_MIN_P, COMMON_SAMPLER_TYPE_TEMPERATURE};
    }
    sampler_ptr plain(common_sampler_init(model, params), common_sampler_free);
    params.n_probs = logits.size();
    sampler_ptr reported(common_sampler_init(model, params), common_sampler_free);
    CHECK(plain && reported);

    std::vector<llama_token> ids_plain, ids_reported;
    for (int step = 0; step < 3; ++step) {
        std::copy(logits.begin(), logits.end(), llama_get_logits_ith(ctx, 0));
        const auto a = common_sampler_sample(plain.get(), ctx, 0, grammar_first);
        const auto b = common_sampler_sample(reported.get(), ctx, 0, grammar_first);
        CHECK(a == b);
        ids_plain.push_back(a);
        ids_reported.push_back(b);
        if (temp <= 0.0f) {
            int expected = valid.front();
            for (int id : valid) {
                if (logits[id] > logits[expected]) {
                    expected = id;
                }
            }
            CHECK(a == expected);
        }
        auto * dist = common_sampler_get_candidates(reported.get(), true);
        CHECK(dist->data[dist->selected].id == b);
        double sum = 0.0;
        double denom = 0.0;
        const double max_logit = logits[*std::max_element(valid.begin(), valid.end(),
            [&](int a, int b) { return logits[a] < logits[b]; })];
        for (int id : valid) {
            denom += std::exp((logits[id] - max_logit) / (temp > 0.0f ? temp : 1.0f));
        }
        int positive = 0;
        for (size_t i = 0; i < dist->size; ++i) {
            const auto & token = dist->data[i];
            const bool allowed = std::find(valid.begin(), valid.end(), token.id) != valid.end();
            const double expected = allowed ? std::exp((logits[token.id] - max_logit) /
                (temp > 0.0f ? temp : 1.0f)) / denom : 0.0;
            CHECK(std::fabs(token.p - expected) < 1e-5);
            CHECK(allowed || token.p == 0.0f);
            sum += token.p;
            positive += token.p > 0.0f;
        }
        CHECK(std::fabs(sum - 1.0) < 1e-5);
        CHECK(positive >= (valid.size() > 1 ? 2 : 1));
        if (denom > 1.00001) {
            CHECK(dist->data[0].p < 1.0f);
        }
        sampler_ptr clone(common_sampler_clone(reported.get()), common_sampler_free);
        const auto * cloned = common_sampler_get_candidates(clone.get(), true);
        CHECK(cloned->size == dist->size);
        CHECK(cloned->data != dist->data);
        for (size_t i = 0; i < dist->size; ++i) {
            CHECK(cloned->data[i].id == dist->data[i].id);
            CHECK(cloned->data[i].p == dist->data[i].p);
        }
        common_sampler_accept(plain.get(), a, true);
        common_sampler_accept(reported.get(), b, true);
    }
    CHECK(std::memcmp(ids_plain.data(), ids_reported.data(), ids_plain.size() * sizeof(llama_token)) == 0);
    common_sampler_reset(reported.get());
}

int main() {
    llama_backend_init();
    for (int n_vocab : {8, 16}) {
        auto model = make_model(n_vocab);
        CHECK(model);
        auto params = llama_context_default_params();
        params.n_ctx = 64;
        params.n_batch = 8;
        params.n_threads = 1;
        params.n_threads_batch = 1;
        llama_context_ptr ctx(llama_init_from_model(model.get(), params));
        CHECK(ctx);
        llama_token prompt = 0;
        CHECK(llama_decode(ctx.get(), llama_batch_get_one(&prompt, 1)) == 0);
        const std::vector<std::vector<float>> rows = {
            {1, 2, 3, 10, 4, 5, 6, 7},
            {-7, -3, -5, -1, -8, -9, -10, -11},
            {2, 2, 2, 2, 2, 2, 2, 2},
            {1000, 1001, 999, 1100, 998, 997, 996, 995},
        };
        std::vector<int> all;
        for (int i = 0; i < n_vocab; ++i) { all.push_back(i); }
        for (auto row : rows) {
            row.resize(n_vocab, -20.0f);
            for (bool first : {false, true}) {
                for (float temp : {0.0f, -1.0f}) {
                    test(model.get(), ctx.get(), row, "root ::= [abc]{10}", {0, 1, 2}, temp, first);
                    test(model.get(), ctx.get(), row, "root ::= [bce]{10}", {1, 2, 4}, temp, first);
                    test(model.get(), ctx.get(), row, "root ::= \"b\"{10}", {1}, temp, first);
                    test(model.get(), ctx.get(), row, "", all, temp, first);
                }
            }
        }
        auto row = rows[0];
        row.resize(n_vocab, -20.0f);
        test(model.get(), ctx.get(), row, "root ::= [abc]{10}", {0, 1, 2}, 0.0f, false, true);
        test(model.get(), ctx.get(), row, "", all, 0.0f, false, true);
        // Grammar-first positive-temperature reporting retains the existing post-chain distribution.
        test(model.get(), ctx.get(), row, "root ::= [abc]{10}", {0, 1, 2}, 0.7f, true);
        ctx.reset();
        model.reset();
    }
    llama_backend_free();
    puts("PASS: grammar-masked probabilities, exact T=1 softmax, byte-identical greedy tokens");
}
