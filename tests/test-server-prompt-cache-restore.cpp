// Regression test for server_prompt_cache::load() when the target state restores but the draft state does not
// (upstream llama.cpp #32758). The entry stays in the cache after such a failure, so its target buffer must survive:
// it used to be released before the draft restore, and the next load() then "restored" 0 of 0 bytes, reported success
// and left the slot with a prompt that had no target KV behind it.
#undef NDEBUG
#include "server-task.h"

#include "arg.h"
#include "common.h"
#include "llama.h"
#include "llama-cpp.h"

#include <clocale>
#include <cstdio>
#include <vector>

static int n_check = 0;
static int n_fail  = 0;
#define CHECK(c) do { n_check++; if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); n_fail++; } } while (0)

static constexpr int N_PROMPT = 300;

static llama_context_ptr make_ctx(const common_params & params, llama_model * model, uint32_t n_ctx) {
    auto cparams = common_context_params_to_llama(params);
    cparams.n_ctx     = n_ctx;
    cparams.n_batch   = 512;
    cparams.n_ubatch  = 512;
    cparams.n_seq_max = 1;
    return llama_context_ptr(llama_init_from_model(model, cparams));
}

static bool decode(llama_context * ctx, const llama_tokens & tokens, llama_pos pos0) {
    llama_batch batch = llama_batch_init(tokens.size(), 0, 1);
    for (size_t i = 0; i < tokens.size(); i++) {
        common_batch_add(batch, tokens[i], pos0 + i, { 0 }, i + 1 == tokens.size());
    }
    const bool ok = llama_decode(ctx, batch) == 0;
    llama_batch_free(batch);
    return ok;
}

static std::vector<uint8_t> get_state(llama_context * ctx) {
    std::vector<uint8_t> res(llama_state_seq_get_size_ext(ctx, 0, 0));
    res.resize(llama_state_seq_get_data_ext(ctx, res.data(), res.size(), 0, 0));
    return res;
}

// what server_slot::prompt_clear() does after a failed load
static void slot_clear(server_prompt & prompt, llama_context * ctx_tgt, llama_context * ctx_dft) {
    llama_memory_seq_rm(llama_get_memory(ctx_tgt), 0, -1, -1);
    llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, -1, -1);
    prompt.clear();
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    ggml_backend_load_all();

    auto mparams = common_model_params_to_llama(params);
    llama_model_ptr model(llama_model_load_from_file(params.model.path.c_str(), mparams));
    if (!model) {
        fprintf(stderr, "failed to load the model\n");
        return 1;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

    llama_tokens toks(N_PROMPT);
    for (int i = 0; i < N_PROMPT; i++) {
        toks[i] = (i*7 + 3) % n_vocab;
    }
    const llama_token tok_next = 5 % n_vocab;

    // reference states; the model serves as its own draft
    auto src_tgt = make_ctx(params, model.get(), 512);
    auto src_dft = make_ctx(params, model.get(), 512);
    if (!src_tgt || !src_dft || !decode(src_tgt.get(), toks, 0) || !decode(src_dft.get(), toks, 0)) {
        fprintf(stderr, "failed to build the source states\n");
        return 1;
    }
    const auto state_tgt = get_state(src_tgt.get());
    const auto state_dft = get_state(src_dft.get());

    if (!decode(src_tgt.get(), { tok_next }, N_PROMPT)) {
        return 1;
    }
    const float * lref = llama_get_logits_ith(src_tgt.get(), -1);
    const std::vector<float> logits_ref(lref, lref + n_vocab);

    // copy_load = false: the entry is moved out of the cache (f_keep >= 0.25)
    // copy_load = true : PFXC-A2, the request shares only a short prefix and the entry stays in the cache
    for (const bool copy_load : { false, true }) {
        fprintf(stderr, "copy_load = %d\n", copy_load);

        auto ctx_tgt       = make_ctx(params, model.get(), 512);
        auto ctx_dft       = make_ctx(params, model.get(), 512);
        auto ctx_dft_small = make_ctx(params, model.get(), 256); // cannot hold N_PROMPT cells: the restore fails
        if (!ctx_tgt || !ctx_dft || !ctx_dft_small) {
            return 1;
        }
        if (llama_n_ctx(ctx_dft_small.get()) >= (uint32_t) N_PROMPT) {
            fprintf(stderr, "the small draft context is not small enough\n");
            return 1;
        }

        server_prompt_cache cache(0, 0);
        cache.copy_min_lcp = copy_load ? 32 : 0;
        {
            server_prompt saved;
            saved.tokens = server_tokens(toks, false);
            auto * entry = cache.alloc(saved, state_tgt.size(), state_dft.size());
            if (entry == nullptr) {
                return 1;
            }
            entry->data.main = state_tgt;
            entry->data.drft = state_dft;
        }

        llama_tokens req = toks;
        if (copy_load) {
            req.resize(64);
        }
        req.push_back(tok_next);
        const server_tokens tokens_new(req, false);

        server_prompt prompt;

        // the draft restore fails, repeatedly: each attempt is reported and the entry is left intact
        for (int i = 0; i < 2; i++) {
            CHECK(!cache.load(prompt, tokens_new, ctx_tgt.get(), ctx_dft_small.get(), 0));
            // the target restore itself went through, i.e. it is the draft that failed
            CHECK(llama_memory_seq_pos_max(llama_get_memory(ctx_tgt.get()), 0) == N_PROMPT - 1);
            CHECK(prompt.n_tokens() == 0);
            CHECK(cache.states.size() == 1);
            CHECK(cache.states.front().prompt.n_tokens() == N_PROMPT);
            CHECK(cache.states.front().data.main == state_tgt);
            CHECK(cache.states.front().data.drft == state_dft);

            slot_clear(prompt, ctx_tgt.get(), ctx_dft_small.get());
            cache.update();
            CHECK(cache.states.size() == 1);
            CHECK(llama_memory_seq_pos_max(llama_get_memory(ctx_tgt.get()), 0) == -1);
        }

        // the retry with a working draft context restores both states
        CHECK(cache.load(prompt, tokens_new, ctx_tgt.get(), ctx_dft.get(), 0));
        CHECK(prompt.n_tokens() == N_PROMPT);
        CHECK(llama_memory_seq_pos_max(llama_get_memory(ctx_tgt.get()), 0) == N_PROMPT - 1);
        CHECK(llama_memory_seq_pos_max(llama_get_memory(ctx_dft.get()), 0) == N_PROMPT - 1);
        CHECK(get_state(ctx_tgt.get()) == state_tgt);
        CHECK(get_state(ctx_dft.get()) == state_dft);

        // a moved entry leaves the cache, a copied one stays loadable
        CHECK(cache.states.size() == (copy_load ? 1u : 0u));
        if (copy_load && !cache.states.empty()) {
            CHECK(cache.states.front().data.main == state_tgt);
            CHECK(cache.states.front().data.drft == state_dft);
        }

        // and the restored target continues exactly like the original one
        const bool ok = decode(ctx_tgt.get(), { tok_next }, N_PROMPT);
        CHECK(ok);
        if (ok) {
            const float * l = llama_get_logits_ith(ctx_tgt.get(), -1);
            CHECK(std::vector<float>(l, l + n_vocab) == logits_ref);
        }
    }

    fprintf(stderr, "%s: %d/%d checks passed\n", n_fail ? "FAILED" : "OK", n_check - n_fail, n_check);
    return n_fail ? 1 : 0;
}
