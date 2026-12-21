#include "sampling.h"
#include "speculative-tree.h"
#include "rng-poskey.h"
#include "sampling-fast-topk.h"

#include "common.h"
#include "fit.h"
#include "log.h"
#include "reasoning-budget.h"
#include "speculative.h"

#include "ggml.h"
#include "../ggml/src/ggml-cuda/spec-sample-accept.cuh" // ssa_request / ssa_result, no CUDA dependency

#include "nlohmann/json.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <unordered_map>
#include <vector>
#include "dspark-argmax.h"

// src/llama-context.h
LLAMA_API bool llama_spec_sample_accept(llama_context * ctx, const int32_t * idxs, ssa_request * rq, ssa_result * res);

// the ring buffer works similarly to std::deque, but with a fixed capacity
// TODO: deduplicate with llama-impl.h
template<typename T>
struct ring_buffer {
    ring_buffer(size_t cap) : capacity(cap), data(cap) {}

    T & front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    const T & front() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    T & back() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    const T & back() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    void push_back(const T & value) {
        if (sz == capacity) {
            // advance the start when buffer is full
            first = (first + 1) % capacity;
        } else {
            sz++;
        }
        data[pos] = value;
        pos = (pos + 1) % capacity;
    }

    T pop_front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        T value = data[first];
        first = (first + 1) % capacity;
        sz--;
        return value;
    }

    const T & rat(size_t i) const {
        if (i >= sz) {
            throw std::runtime_error("ring buffer: index out of bounds");
        }
        return data[(first + sz - i - 1) % capacity];
    }

    std::vector<T> to_vector() const {
        std::vector<T> result;
        result.reserve(sz);
        for (size_t i = 0; i < sz; i++) {
            result.push_back(data[(first + i) % capacity]);
        }
        return result;
    }

    void clear() {
        // here only reset the status of the buffer
        sz = 0;
        first = 0;
        pos = 0;
    }

    bool empty() const {
        return sz == 0;
    }

    size_t size() const {
        return sz;
    }

    size_t capacity = 0;
    size_t sz = 0;
    size_t first = 0;
    size_t pos = 0;
    std::vector<T> data;
};

// HARNESS-PHASE-SAMPLER-SEAM-1: temperature stage whose value can change between samples. It delegates to the stock
// temp-ext sampler, which is stateless, so replacing the inner sampler changes nothing but the temperature.
struct mutable_temp_ctx {
    float delta;
    float exponent;
    llama_sampler * inner;
};

static llama_sampler * mutable_temp_wrap(float delta, float exponent, llama_sampler * inner);

static struct llama_sampler_i mutable_temp_i = {
    /* .name              = */ [](const llama_sampler *) { return "phase-temp"; },
    /* .accept            = */ nullptr,
    /* .apply             = */ [](llama_sampler * smpl, llama_token_data_array * cur_p) {
        llama_sampler_apply(((mutable_temp_ctx *) smpl->ctx)->inner, cur_p);
    },
    /* .reset             = */ nullptr,
    /* .clone             = */ [](const llama_sampler * smpl) {
        const auto * ctx = (const mutable_temp_ctx *) smpl->ctx;
        return mutable_temp_wrap(ctx->delta, ctx->exponent, llama_sampler_clone(ctx->inner));
    },
    /* .free              = */ [](llama_sampler * smpl) {
        auto * ctx = (mutable_temp_ctx *) smpl->ctx;
        llama_sampler_free(ctx->inner);
        delete ctx;
    },
    /* .backend_init      = */ nullptr,
    /* .backend_accept    = */ nullptr,
    /* .backend_apply     = */ nullptr,
    /* .backend_set_input = */ nullptr,
};

static llama_sampler * mutable_temp_wrap(float delta, float exponent, llama_sampler * inner) {
    return llama_sampler_init(&mutable_temp_i, new mutable_temp_ctx { delta, exponent, inner });
}

struct phase_state {
    bool        enabled       = false;
    bool        in_think      = false;
    bool        switched      = false; // by the last accepted token
    int32_t     n_transitions = 0;
    float       temp_request  = 0.0f;  // params.temp as requested (params.temp itself follows the phase)
    llama_token turn_marker   = LLAMA_TOKEN_NULL;
};

struct common_sampler {
    common_params_sampling params;

    struct llama_sampler * grmr;
    struct llama_sampler * rbudget;
    struct llama_sampler * chain;

    ring_buffer<llama_token> prev;

    std::vector<llama_token_data> cur;

    llama_token_data_array cur_p;

    uint32_t speculative_seed;
    std::mt19937 speculative_rng;
    uint64_t n_accepted = 0; // SPEC-RNG.1: absolute position (tokens accepted so far)

    int fast_topk_k = 0; // OPT-149: > 0 when the chain starts (modulo provable no-ops) with top_k(fast_topk_k)
    // OPT-170: >0 while a caller needs the full post-sampling candidate list (out_dists snapshots)
    int fast_greedy_block = 0;
    llama_token_data fast_greedy_cur = {};

    std::vector<llama_token_data> probs_pre_temp = {};
    llama_token_data_array probs_pre_temp_p = {};

    phase_state phase = {};

    // LLAMA_DEVICE_SAMPLED_ACCEPT: copy of the dist sampler's RNG, kept in step with it so that the device verify can
    // be given the uniforms the chain would draw. Null when the switch is off or this sampler is not eligible.
    std::unique_ptr<std::mt19937> dist_rng = nullptr;

    struct llama_sampler * dist_sampler() const {
        return llama_sampler_chain_get(chain, llama_sampler_chain_n(chain) - 1);
    }

    // call after every llama_sampler_apply(chain, &cur_p)
    void dist_rng_follow() {
        if (dist_rng && !params.rng_poskey && cur_p.size > 1) {
            dist_rng->discard(2); // one uniform_real_distribution<double> draw; a single candidate draws nothing
        }
    }

    void reset() {
        probs_pre_temp.clear();
        prev.clear();
        n_accepted = 0;

        llama_sampler_reset(chain);
        speculative_rng.seed(speculative_seed);

        if (phase.enabled) {
            common_sampler_phase_init(this, {});
        }
        if (dist_rng) {
            dist_rng->seed(llama_sampler_get_seed(dist_sampler()));
        }
    }

    void set_logits(struct llama_context * ctx, int idx) {
        const float *       sampled_probs  = llama_get_sampled_probs_ith     (ctx, idx);
        const float *       sampled_logits = llama_get_sampled_logits_ith    (ctx, idx);
        const llama_token * sampled_ids    = llama_get_sampled_candidates_ith(ctx, idx);

        const llama_model * model = llama_get_model(ctx);
        const llama_vocab * vocab = llama_model_get_vocab(model);

        const int n_vocab = llama_vocab_n_tokens(vocab);

        if (sampled_probs) {
            const uint32_t sampled_probs_count = llama_get_sampled_probs_count_ith(ctx, idx);
            cur.resize(sampled_probs_count);
            for (uint32_t i = 0; i < sampled_probs_count; ++i) {
                cur[i] = llama_token_data{sampled_ids[i], sampled_logits[i], sampled_probs[i]};
            }
        } else if (sampled_logits) {
            const uint32_t sampled_logits_count = llama_get_sampled_logits_count_ith(ctx, idx);
            cur.resize(sampled_logits_count);
            for (uint32_t i = 0; i < sampled_logits_count; i++) {
                cur[i] = llama_token_data{sampled_ids[i], sampled_logits[i], 0.0f};
            }
        } else {
            const auto * logits = llama_get_logits_ith_ro(ctx, idx);
            GGML_ASSERT(logits != nullptr);
            // OPT-149: zero-copy fill with exactly the array the chain's leading top_k would leave
            // (sorted, size k); top_k then is a no-op. Falls back on NaN / ties (see sampling-fast-topk.h).
            if (!(params.n_probs > 0 && params.temp <= 0.0f) &&
                fast_topk_k > 0 && opt149::enabled() && llama_get_sampled_token_ith(ctx, idx) == LLAMA_TOKEN_NULL) {
                if (cur.size() < (size_t) fast_topk_k) {
                    cur.resize(fast_topk_k);
                }
                if (opt149::fast_topk(logits, n_vocab, fast_topk_k, cur.data())) {
                    cur_p = { cur.data(), (size_t) fast_topk_k, -1, true };
                    return;
                }
            }
            cur.resize(n_vocab);
            for (llama_token token_id = 0; token_id < n_vocab; token_id++) {
                cur[token_id] = llama_token_data{token_id, logits[token_id], 0.0f};
            }
        }

        cur_p = { cur.data(), cur.size(), -1, false };
    }

    common_time_meas tm() {
        return common_time_meas(t_total_us, params.no_perf);
    }

    mutable int64_t t_total_us = 0;
};

std::string common_params_sampling::print() const {
    char result[1024];

    snprintf(result, sizeof(result),
            "\trepeat_last_n = %d, repeat_penalty = %.3f, frequency_penalty = %.3f, presence_penalty = %.3f\n"
            "\tdry_multiplier = %.3f, dry_base = %.3f, dry_allowed_length = %d, dry_penalty_last_n = %d\n"
            "\ttop_k = %d, top_p = %.3f, min_p = %.3f, xtc_probability = %.3f, xtc_threshold = %.3f, typical_p = %.3f, top_n_sigma = %.3f, temp = %.3f\n"
            "\tmirostat = %d, mirostat_lr = %.3f, mirostat_ent = %.3f, adaptive_target = %.3f, adaptive_decay = %.3f",
            penalty_last_n, penalty_repeat, penalty_freq, penalty_present,
            dry_multiplier, dry_base, dry_allowed_length, dry_penalty_last_n,
            top_k, top_p, min_p, xtc_probability, xtc_threshold, typ_p, top_n_sigma, temp,
            mirostat, mirostat_eta, mirostat_tau, adaptive_target, adaptive_decay);

    return std::string(result);
}

// id of `text` when the vocab has it as one token, else LLAMA_TOKEN_NULL
static llama_token phase_resolve_token(const llama_vocab * vocab, const char * text) {
    if (vocab == nullptr || llama_vocab_type(vocab) == LLAMA_VOCAB_TYPE_NONE) {
        return LLAMA_TOKEN_NULL;
    }
    const auto ids = common_tokenize(vocab, text, false, true);
    return ids.size() == 1 ? ids[0] : LLAMA_TOKEN_NULL;
}

static bool device_sampled_accept_enabled();
static bool device_sampled_params_ok(const common_params_sampling & p);

struct common_sampler * common_sampler_init(const struct llama_model * model, struct common_params_sampling & params) {
    const llama_vocab * vocab = llama_model_get_vocab(model);

    phase_state phase;
    if (params.has_phase_temperature()) {
        phase.enabled      = true;
        phase.temp_request = params.temp;
        phase.turn_marker  = phase_resolve_token(vocab, "<|im_start|>");

        const auto resolve = [&](std::vector<llama_token> & ids, const char * tag) {
            if (!ids.empty()) {
                return;
            }
            const llama_token id = phase_resolve_token(vocab, tag);
            if (id != LLAMA_TOKEN_NULL) {
                ids.push_back(id);
            } else {
                LOG_WRN("common_sampler_init: phase temperatures: %s is not a single token in this vocab and no ids were given, it will not be detected\n", tag);
            }
        };
        resolve(params.think_open_token_ids,  "<think>");
        resolve(params.think_close_token_ids, "</think>");
    }

    const auto init_temp_stage = [&](float delta, float exponent) {
        auto * smpl = llama_sampler_init_temp_ext(params.temp, delta, exponent);
        return phase.enabled ? mutable_temp_wrap(delta, exponent, smpl) : smpl;
    };

    llama_sampler_chain_params lparams = llama_sampler_chain_default_params();

    lparams.no_perf = params.no_perf;

    // SPEC-RNG.1: the switch is argv/request (params.rng_poskey); LLAMA_RNG_POSKEY=0 only forces it off (diagnostic kill switch)
    if (params.rng_poskey && llama_rng_poskey_killed()) {
        LOG_WRN("%s: LLAMA_RNG_POSKEY=0 kill switch set, position-keyed RNG disabled for this sampler\n", __func__);
        params.rng_poskey = false;
    }

    llama_sampler * grmr = nullptr;
    llama_sampler * rbudget = nullptr;
    llama_sampler * chain = llama_sampler_chain_init(lparams);

    std::vector<llama_sampler *> samplers;

    const std::string & grammar_str = common_grammar_value(params.grammar);
    if (grammar_str.compare(0, 11, "%llguidance") == 0) {
#ifdef LLAMA_USE_LLGUIDANCE
        grmr = llama_sampler_init_llg(vocab, "lark", grammar_str.c_str());
#else
        // [UFH14-LB1] a request-supplied grammar must never kill the process: throw instead of
        // GGML_ABORT so the server's launch_slot catch turns it into a 400 invalid_request_error
        // ("Failed to initialize samplers: ...") and the server keeps serving.
        throw std::runtime_error("llguidance grammar (\"%llguidance\" prefix) requested, but this build has no "
                                 "llguidance support (cmake -DLLAMA_LLGUIDANCE=ON)");
#endif // LLAMA_USE_LLGUIDANCE
    } else {
        std::vector<std::string> trigger_patterns;
        std::vector<llama_token> trigger_tokens;
        for (const auto & trigger : params.grammar_triggers) {
            switch (trigger.type) {
                case COMMON_GRAMMAR_TRIGGER_TYPE_WORD:
                {
                    const auto & word = trigger.value;
                    trigger_patterns.push_back(regex_escape(word));
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN:
                {
                    trigger_patterns.push_back(trigger.value);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL:
                {
                    const auto & pattern = trigger.value;
                    std::string anchored = "^$";
                    if (!pattern.empty()) {
                        anchored = (pattern.front() != '^' ? "^" : "")
                            + pattern
                            + (pattern.back() != '$' ? "$" : "");
                    }
                    trigger_patterns.push_back(anchored);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN:
                {
                    const auto token = trigger.token;
                    trigger_tokens.push_back(token);
                    break;
                }
                default:
                    GGML_ASSERT(false && "unknown trigger type");
            }
        }

        std::vector<const char *> trigger_patterns_c;
        trigger_patterns_c.reserve(trigger_patterns.size());
        for (const auto & regex : trigger_patterns) {
            trigger_patterns_c.push_back(regex.c_str());
        }

        if (!grammar_str.empty()) {
             if (params.grammar_lazy) {
                 grmr = llama_sampler_init_grammar_lazy_patterns(vocab, grammar_str.c_str(), "root",
                         trigger_patterns_c.data(), trigger_patterns_c.size(),
                         trigger_tokens.data(), trigger_tokens.size());
             } else {
                 grmr = llama_sampler_init_grammar(vocab, grammar_str.c_str(), "root");
             }
        }
    }
    if (!grmr && !grammar_str.empty()) {
        throw std::runtime_error("failed to parse grammar");
    }

    // Compute prefill tokens from the generation prompt
    std::vector<llama_token> prefill_tokens;
    if (!params.generation_prompt.empty()) {
        GGML_ASSERT(vocab != nullptr);
        auto tokens = common_tokenize(vocab, params.generation_prompt, false, true);
        for (size_t i = 0; i < tokens.size(); i++) {
            std::string piece = common_token_to_piece(vocab, tokens[i], true);
            if (i == 0 && std::isspace(piece[0]) && !std::isspace(params.generation_prompt[0])) {
                // Some tokenizers will add a space before the first special token, need to exclude
                continue;
            }
            LOG_DBG("%s: prefill token: %d = %s\n", __func__, tokens[i], piece.c_str());
            prefill_tokens.push_back(tokens[i]);
        }
    }

    // Feed generation prompt tokens to the grammar sampler so it advances past
    // tokens the template already placed in the prompt.
    // Only chat-template/tool-call grammars include the generation prompt in their grammar root.
    // Plain output-format and user-supplied grammars constrain generated content only.
    if (grmr && !params.grammar_lazy && common_grammar_needs_prefill(params.grammar)) {
        try {
            for (const auto & token : prefill_tokens) {
                llama_sampler_accept(grmr, token);
                LOG_DBG("%s: grammar accepted prefill token (%d)\n", __func__, token);
            }
        } catch (std::exception &e) {
            LOG_ERR("%s: error initializing grammar sampler for grammar:\n%s\n\nGeneration prompt:\n'%s'\n", __func__,
                common_grammar_value(params.grammar).c_str(), params.generation_prompt.c_str());
            throw e;
        }
    }

    // reasoning budget sampler (skip when budget is unlimited unless a lazy grammar is active, which needs rbudget for thinking-block suppression)
    if (!params.reasoning_budget_start.empty() && !params.reasoning_budget_end.empty() && (params.grammar_lazy || params.reasoning_budget_tokens >= 0 || params.reasoning_control)) {
        rbudget = common_reasoning_budget_init(
            vocab,
            params.reasoning_budget_start,
            params.reasoning_budget_end,
            params.reasoning_budget_forced,
            params.reasoning_budget_tokens < 0 ? INT_MAX : params.reasoning_budget_tokens);

        for (const auto & token : prefill_tokens) {
            llama_sampler_accept(rbudget, token);
            LOG_DBG("%s: reasoning-budget accepted prefill token (%d)\n", __func__, token);
        }
    }

    if (params.has_logit_bias()) {
        samplers.push_back(llama_sampler_init_logit_bias(llama_vocab_n_tokens(vocab), params.logit_bias.size(), params.logit_bias.data()));
    }

    if (params.mirostat == 0) {

        bool use_adaptive_p = false; // see below

        for (const auto & cnstr : params.samplers) {
            switch (cnstr) {
                case COMMON_SAMPLER_TYPE_DRY:
                    {
                        std::vector<const char *> c_breakers;
                        c_breakers.reserve(params.dry_sequence_breakers.size());
                        for (const auto & str : params.dry_sequence_breakers) {
                            c_breakers.push_back(str.c_str());
                        }
                        samplers.push_back(llama_sampler_init_dry(vocab, llama_model_n_ctx_train(model), params.dry_multiplier, params.dry_base, params.dry_allowed_length, params.dry_penalty_last_n, c_breakers.data(), c_breakers.size()));
                    }
                    break;
                case COMMON_SAMPLER_TYPE_TOP_K:
                    samplers.push_back(llama_sampler_init_top_k(params.top_k));
                    break;
                case COMMON_SAMPLER_TYPE_TOP_P:
                    samplers.push_back(llama_sampler_init_top_p(params.top_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
                    samplers.push_back(llama_sampler_init_top_n_sigma(params.top_n_sigma));
                    break;
                case COMMON_SAMPLER_TYPE_MIN_P:
                    samplers.push_back(llama_sampler_init_min_p(params.min_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_XTC:
                    samplers.push_back(llama_sampler_init_xtc(params.xtc_probability, params.xtc_threshold, params.min_keep, params.seed));
                    break;
                case COMMON_SAMPLER_TYPE_TYPICAL_P:
                    samplers.push_back(llama_sampler_init_typical(params.typ_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_TEMPERATURE:
                    samplers.push_back(init_temp_stage(params.dynatemp_range, params.dynatemp_exponent));
                    break;
                case COMMON_SAMPLER_TYPE_INFILL:
                    samplers.push_back(llama_sampler_init_infill(vocab));
                    break;
                case COMMON_SAMPLER_TYPE_PENALTIES:
                    samplers.push_back(llama_sampler_init_penalties(params.penalty_last_n, params.penalty_repeat, params.penalty_freq, params.penalty_present));
                    break;
                case COMMON_SAMPLER_TYPE_ADAPTIVE_P:
                    // the `adaptive-p` sampler is like `dist` and `mirostat` in that it selects
                    // a single token, so we will add `dist` at the end of the chain by default,
                    // unless the user specifically included `adaptive-p`. we set this flag here
                    // so we know to add the sampler at the very end.
                    use_adaptive_p = true;
                    break;
                default:
                    GGML_ASSERT(false && "unknown sampler type");
            }
        }
        if (use_adaptive_p) {
            // only if user explicitly included adaptive-p sampler
            samplers.push_back(llama_sampler_init_adaptive_p(params.adaptive_target, params.adaptive_decay, params.seed));
        } else {
            // default: sample from distribution
            samplers.push_back(params.rng_poskey ? llama_sampler_init_dist_poskey(params.seed) : llama_sampler_init_dist(params.seed));
        }
    } else if (params.mirostat == 1) {
        samplers.push_back(phase.enabled ? init_temp_stage(0.0f, 1.0f) : llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat(llama_vocab_n_tokens(vocab), params.seed, params.mirostat_tau, params.mirostat_eta, 100));
    } else if (params.mirostat == 2) {
        samplers.push_back(phase.enabled ? init_temp_stage(0.0f, 1.0f) : llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat_v2(params.seed, params.mirostat_tau, params.mirostat_eta));
    } else {
        GGML_ASSERT(false && "unknown mirostat version");
    }

    for (auto * smpl : samplers) {
        llama_sampler_chain_add(chain, smpl);
    }

    if (grmr && params.backend_sampling) {
        LOG_WRN("%s: backend sampling is not compatible with grammar, disabling\n", __func__);

        params.backend_sampling = false;
    }

    if (rbudget && params.backend_sampling) {
        LOG_WRN("%s: backend sampling is not compatible with reasoning budget, disabling\n", __func__);

        params.backend_sampling = false;
    }

    if (params.rng_poskey && params.backend_sampling) {
        LOG_WRN("%s: backend sampling does not implement the position-keyed RNG (rng_poskey), disabling backend sampling\n", __func__);

        params.backend_sampling = false;
    }

    if (params.n_probs > 0 && params.temp <= 0.0f && params.backend_sampling) {
        LOG_WRN("%s: greedy probability reporting requires host logits, disabling backend sampling\n", __func__);
        params.backend_sampling = false;
    }

    if (phase.enabled && params.backend_sampling) {
        LOG_WRN("%s: backend sampling is not compatible with phase temperatures, disabling\n", __func__);

        params.backend_sampling = false;
    }

    // Keep verifier randomness independent from both target and draft sampling.
    const uint32_t speculative_seed = llama_sampler_get_seed(chain) ^ 0x9e3779b9U;
    auto * result = new common_sampler {
        /* .params  = */ params,
        /* .grmr    = */ grmr,
        /* .rbudget = */ rbudget,
        /* .chain   = */ chain,
        /* .prev    = */ ring_buffer<llama_token>(std::max(32, params.n_prev)),
        /* .cur     = */ {},
        /* .cur_p   = */ {},
        /* .speculative_seed = */ speculative_seed,
        /* .speculative_rng  = */ std::mt19937(speculative_seed),
        /* .n_accepted       = */ 0,
    };

    // OPT-149: eligible when nothing before top_k in the chain can change any logit
    if (grmr == nullptr && rbudget == nullptr && params.mirostat == 0 && !params.has_logit_bias() &&
        params.top_k >= 1 && params.top_k <= opt149::MAX_K) {
        for (const auto type : params.samplers) {
            if (type == COMMON_SAMPLER_TYPE_TOP_K) {
                result->fast_topk_k = params.top_k;
                break;
            }
            const bool noop =
                (type == COMMON_SAMPLER_TYPE_PENALTIES && (params.penalty_last_n == 0 ||
                    (params.penalty_repeat == 1.0f && params.penalty_freq == 0.0f && params.penalty_present == 0.0f))) ||
                (type == COMMON_SAMPLER_TYPE_DRY && params.dry_multiplier == 0.0f) ||
                (type == COMMON_SAMPLER_TYPE_TOP_N_SIGMA && params.top_n_sigma <= 0.0f);
            if (!noop) {
                break;
            }
        }
    }

    if (phase.enabled) {
        result->phase = phase;
        common_sampler_phase_init(result, {});
        if (!common_sampler_set_temp(result, result->params.temp)) {
            LOG_WRN("%s: phase temperatures have no effect: the sampler chain has no temperature stage\n", __func__);
        }
    }

    if (device_sampled_accept_enabled() && grmr == nullptr && rbudget == nullptr && !phase.enabled && device_sampled_params_ok(params)) {
        result->dist_rng = std::make_unique<std::mt19937>(llama_sampler_get_seed(result->dist_sampler()));
    }

    return result;
}

void common_sampler_free(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    llama_sampler_free(gsmpl->grmr);
    llama_sampler_free(gsmpl->rbudget);
    llama_sampler_free(gsmpl->chain);

    delete gsmpl;
}

static bool grammar_should_apply(struct common_sampler * gsmpl) {
    if (!gsmpl->grmr) {
        return false;
    }
    if (!gsmpl->rbudget) {
        return true;
    }
    if (gsmpl->params.grammar_lazy) {
        // if grammar is lazy, only apply when reasoning budget is not active
        const auto state = common_reasoning_budget_get_state(gsmpl->rbudget);
        return state == REASONING_BUDGET_IDLE || state == REASONING_BUDGET_DONE;
    }
    return true;
}

void common_sampler_accept(struct common_sampler * gsmpl, llama_token token, bool is_generated) {
    if (!gsmpl) {
        return;
    }

    const auto tm = gsmpl->tm();

    // grammar_should_apply() checks the reasoning budget state, so calculate this before we accept
    const auto accept_grammar = is_generated && grammar_should_apply(gsmpl);

    if (gsmpl->rbudget && is_generated) {
        llama_sampler_accept(gsmpl->rbudget, token);
    }

    if (gsmpl->grmr && accept_grammar) {
        llama_sampler_accept(gsmpl->grmr, token);
    }

    llama_sampler_accept(gsmpl->chain, token);

    gsmpl->prev.push_back(token);
    gsmpl->n_accepted++;

    if (is_generated) {
        common_sampler_phase_step(gsmpl, token);
    }
}

static bool phase_is_tag(const std::vector<llama_token> & ids, llama_token token) {
    return std::find(ids.begin(), ids.end(), token) != ids.end();
}

static void phase_apply_temp(struct common_sampler * gsmpl) {
    const auto & p = gsmpl->params;
    const float  t = gsmpl->phase.in_think ? p.thinking_temperature : p.answer_temperature;
    common_sampler_set_temp(gsmpl, t >= 0.0f ? t : gsmpl->phase.temp_request);
}

void common_sampler_phase_init(struct common_sampler * gsmpl, const llama_tokens & prompt) {
    if (!common_sampler_phase_enabled(gsmpl)) {
        return;
    }

    auto & phase = gsmpl->phase;
    const auto & p = gsmpl->params;

    phase.switched      = false;
    phase.n_transitions = 0;
    phase.in_think      = p.prompt_in_think == 1;

    if (p.prompt_in_think < 0) {
        // the last tag of the last turn decides (tags do not nest); no tag = answer
        for (auto it = prompt.rbegin(); it != prompt.rend(); ++it) {
            if (*it == LLAMA_TOKEN_NULL) {
                continue; // media placeholder
            }
            if (phase_is_tag(p.think_close_token_ids, *it) || *it == phase.turn_marker) {
                break;
            }
            if (phase_is_tag(p.think_open_token_ids, *it)) {
                phase.in_think = true;
                break;
            }
        }
    }

    phase_apply_temp(gsmpl);
}

bool common_sampler_phase_step(struct common_sampler * gsmpl, llama_token token) {
    if (!common_sampler_phase_enabled(gsmpl)) {
        return false;
    }

    auto & phase = gsmpl->phase;

    phase.switched = phase_is_tag(phase.in_think ? gsmpl->params.think_close_token_ids : gsmpl->params.think_open_token_ids, token);
    if (phase.switched) {
        phase.in_think = !phase.in_think;
        phase.n_transitions++;
        phase_apply_temp(gsmpl);
        LOG_DBG("%s: token %d -> %s, temp = %.3f\n", __func__, token, phase.in_think ? "think" : "answer", (double) gsmpl->params.temp);
    }

    return phase.switched;
}

bool common_sampler_phase_enabled(const struct common_sampler * gsmpl) {
    return gsmpl != nullptr && gsmpl->phase.enabled;
}

bool common_sampler_phase_in_think(const struct common_sampler * gsmpl) {
    return gsmpl->phase.in_think;
}

bool common_sampler_phase_switched(const struct common_sampler * gsmpl) {
    return gsmpl->phase.switched;
}

int32_t common_sampler_phase_n_transitions(const struct common_sampler * gsmpl) {
    return gsmpl->phase.n_transitions;
}

float common_sampler_get_temp(const struct common_sampler * gsmpl) {
    return gsmpl->params.temp;
}

bool common_sampler_set_temp(struct common_sampler * gsmpl, float temp) {
    bool found = false;
    for (int i = 0; i < llama_sampler_chain_n(gsmpl->chain); i++) {
        auto * smpl = llama_sampler_chain_get(gsmpl->chain, i);
        if (smpl->iface != &mutable_temp_i) {
            continue;
        }
        auto * ctx = (mutable_temp_ctx *) smpl->ctx;
        if (temp != gsmpl->params.temp) {
            llama_sampler_free(ctx->inner);
            ctx->inner = llama_sampler_init_temp_ext(temp, ctx->delta, ctx->exponent);
        }
        found = true;
    }
    if (found) {
        gsmpl->params.temp = temp; // the greedy fast paths read it
    }
    return found;
}

void common_params_sampling_phase_from_json(struct common_params_sampling & params, const nlohmann::ordered_json & data, int32_t n_vocab) {
    const auto fail = [](const char * name, const char * what) {
        throw std::invalid_argument(string_format("Field '%s': %s", name, what));
    };
    const auto get = [&](const char * name) -> const nlohmann::ordered_json * {
        const auto it = data.find(name);
        return it == data.end() || it->is_null() ? nullptr : &*it;
    };
    const auto get_temp = [&](const char * name, float & dst) {
        if (const auto * v = get(name)) {
            if (!v->is_number()) {
                fail(name, "must be a number");
            }
            const float t = v->get<float>();
            if (!std::isfinite(t)) {
                fail(name, "must be finite");
            }
            dst = t < 0.0f ? -1.0f : t;
        }
    };
    const auto get_ids = [&](const char * name, std::vector<llama_token> & dst) {
        if (const auto * v = get(name)) {
            if (!v->is_array()) {
                fail(name, "must be an array of token ids");
            }
            std::vector<llama_token> ids;
            for (const auto & e : *v) {
                if (!e.is_number_integer() || e.get<int64_t>() < 0 || e.get<int64_t>() >= n_vocab) {
                    fail(name, "must contain only token ids of the model's vocab");
                }
                ids.push_back(e.get<llama_token>());
            }
            dst = std::move(ids);
        }
    };

    get_temp("thinking_temperature",  params.thinking_temperature);
    get_temp("answer_temperature",    params.answer_temperature);
    get_ids ("think_open_token_ids",  params.think_open_token_ids);
    get_ids ("think_close_token_ids", params.think_close_token_ids);

    if (const auto * v = get("prompt_in_think")) {
        if (v->is_boolean()) {
            params.prompt_in_think = v->get<bool>() ? 1 : 0;
        } else if (v->is_number_integer() && v->get<int64_t>() >= -1 && v->get<int64_t>() <= 1) {
            params.prompt_in_think = v->get<int32_t>();
        } else {
            fail("prompt_in_think", "must be a boolean (or -1 = infer, 0, 1)");
        }
    }
}

void common_sampler_reset(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    gsmpl->reset();
}

struct common_sampler * common_sampler_clone(common_sampler * gsmpl) {
    auto * result = new common_sampler {
        /* .params  = */ gsmpl->params,
        /* .grmr    = */ llama_sampler_clone(gsmpl->grmr),
        /* .rbudget = */ llama_sampler_clone(gsmpl->rbudget),
        /* .chain   = */ llama_sampler_clone(gsmpl->chain),
        /* .prev    = */ gsmpl->prev,
        /* .cur     = */ gsmpl->cur,
        /* .cur_p   = */ gsmpl->cur_p,
        /* .speculative_seed = */ gsmpl->speculative_seed,
        /* .speculative_rng  = */ gsmpl->speculative_rng,
        /* .n_accepted       = */ gsmpl->n_accepted,
        /* .fast_topk_k      = */ gsmpl->fast_topk_k,
    };
    result->cur_p.data = result->cur.data();
    if (gsmpl->cur_p.data == &gsmpl->fast_greedy_cur) {
        result->fast_greedy_cur = gsmpl->fast_greedy_cur;
        result->cur_p.data = &result->fast_greedy_cur;
    }
    result->probs_pre_temp = gsmpl->probs_pre_temp;
    result->phase = gsmpl->phase;
    if (gsmpl->dist_rng) {
        result->dist_rng = std::make_unique<std::mt19937>(*gsmpl->dist_rng);
    }
    return result;
}

void common_perf_print(const struct llama_context * ctx, const struct common_sampler * gsmpl) {
    // TODO: measure grammar performance

    const double t_sampling_ms = gsmpl ? 1e-3*gsmpl->t_total_us : 0;

    llama_perf_sampler_data data_smpl;
    llama_perf_context_data data_ctx;

    memset(&data_smpl, 0, sizeof(data_smpl));
    memset(&data_ctx,  0, sizeof(data_ctx));

    if (gsmpl) {
        auto & data = data_smpl;

        data = llama_perf_sampler(gsmpl->chain);

        // note: the sampling time includes the samplers time + extra time spent in common/sampling
        LOG_INF("%s:    sampling time = %10.2f ms\n", __func__, t_sampling_ms);
        LOG_INF("%s:    samplers time = %10.2f ms / %5d tokens\n", __func__, data.t_sample_ms, data.n_sample);
    }

    if (ctx) {
        auto & data = data_ctx;

        data = llama_perf_context(ctx);

        const double t_end_ms = 1e-3 * ggml_time_us();

        const double t_total_ms = t_end_ms - data.t_start_ms;
        const double t_unacc_ms = t_total_ms - (t_sampling_ms + data.t_p_eval_ms + data.t_eval_ms);
        const double t_unacc_pc = 100.0 * t_unacc_ms /  t_total_ms;

        LOG_INF("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
        LOG_INF("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
        LOG_INF("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
        LOG_INF("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
        LOG_INF("%s: unaccounted time = %10.2f ms / %5.1f %%      (total - sampling - prompt eval - eval) / (total)\n", __func__, t_unacc_ms, t_unacc_pc);
        LOG_INF("%s:    graphs reused = %10d\n", __func__, data.n_reused);

        common_memory_breakdown_print(ctx);
    }
}

struct llama_sampler * common_sampler_get(const struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return nullptr;
    }

    return gsmpl->chain;
}

// OPT-170: LLAMA_SAMPLER_FAST_GREEDY=1 (default OFF). For a provably greedy chain with top_k <= 0 (OPT-149
// covers top_k > 0) skip the full-vocab copy into cur_p and take a single AVX-512 pass over the raw logits.
// Engaged only when the row's maximum is unique, finite and NaN-free (common_argmax_unique_f32), so the pick
// is independent of tie / NaN ordering in the chain; otherwise the normal path runs. cur_p is left as the
// 1-element {id, logit, p = 1} array, which equals data[0] of the default chain's sorted candidates.
static bool greedy_fast_params_ok(const common_params_sampling & p);

static bool fast_greedy_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("LLAMA_SAMPLER_FAST_GREEDY");
        v = (e == nullptr || strcmp(e, "0") != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

static std::atomic<uint64_t> g_fast_greedy_hits{0};

// OPT-170: pure-greedy eligibility. The old guard required top_k <= 0 AND greedy_fast_params_ok (which needs
// top_k > 0) and was therefore unreachable. Accept only chains whose result is the first strict maximum of the raw
// logits: temp <= 0, no logit bias, no grammar (checked by caller), every other sampler a no-op or max-preserving.
// Rows with ties/NaN/all -inf fall back (common_argmax_unique_f32 returns -1), so parity is exact. Callers that
// read more than cur_p->data[0] (draft tree) must wrap sampling in common_sampler_fast_greedy_block.
static bool fast_greedy_params_ok(const common_params_sampling & p) {
    if (p.top_k > 0 || p.has_logit_bias() || p.mirostat != 0 || p.n_probs != 0) {
        return false;
    }
    if (!(p.temp <= 0.0f) || !(p.dynatemp_range <= 0.0f)) {
        return false;
    }
    bool has_temp = false;
    for (const auto type : p.samplers) {
        switch (type) {
            case COMMON_SAMPLER_TYPE_PENALTIES:
                if (!(p.penalty_last_n == 0 ||
                      (p.penalty_repeat == 1.0f && p.penalty_freq == 0.0f && p.penalty_present == 0.0f))) { return false; }
                break;
            case COMMON_SAMPLER_TYPE_DRY:         if (p.dry_multiplier != 0.0f)      { return false; } break;
            case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: if (!(p.top_n_sigma <= 0.0f))      { return false; } break;
            case COMMON_SAMPLER_TYPE_TOP_K:       break; // top_k <= 0: no-op
            case COMMON_SAMPLER_TYPE_TYPICAL_P:   if (!(p.typ_p >= 1.0f))            { return false; } break;
            case COMMON_SAMPLER_TYPE_TOP_P:       if (!std::isfinite(p.top_p))       { return false; } break;
            case COMMON_SAMPLER_TYPE_MIN_P:       if (!std::isfinite(p.min_p))       { return false; } break;
            case COMMON_SAMPLER_TYPE_XTC:         if (!(p.xtc_probability <= 0.0f))  { return false; } break;
            case COMMON_SAMPLER_TYPE_TEMPERATURE: has_temp = true; break;
            default: return false; // INFILL, ADAPTIVE_P, future samplers
        }
    }
    return has_temp;
}

static llama_token fast_greedy_try(struct common_sampler * gsmpl, struct llama_context * ctx, int idx) {
    if (gsmpl->fast_greedy_block > 0 || gsmpl->grmr != nullptr || gsmpl->rbudget != nullptr) {
        return LLAMA_TOKEN_NULL;
    }
    const auto & p = gsmpl->params;
    if (!fast_greedy_params_ok(p)) {
        return LLAMA_TOKEN_NULL;
    }
    if (llama_get_sampled_probs_ith(ctx, idx) != nullptr || llama_get_sampled_logits_ith(ctx, idx) != nullptr ||
        llama_get_sampled_token_ith(ctx, idx) != LLAMA_TOKEN_NULL) {
        return LLAMA_TOKEN_NULL;
    }
    const float * logits = llama_get_logits_ith(ctx, idx);
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    if (logits == nullptr || n_vocab <= 0) {
        return LLAMA_TOKEN_NULL;
    }
    const int32_t arg = common_argmax_unique_f32(logits, n_vocab);
    if (arg < 0 || !std::isfinite(logits[arg])) { // +Inf max: defer to scalar chain (softmax/assert parity)
        return LLAMA_TOKEN_NULL;
    }
    gsmpl->fast_greedy_cur = llama_token_data{arg, logits[arg], 1.0f};
    gsmpl->cur_p = { &gsmpl->fast_greedy_cur, 1, 0, true };
    g_fast_greedy_hits.fetch_add(1, std::memory_order_relaxed);
    return arg;
}

uint64_t common_sampler_fast_greedy_hits() { return g_fast_greedy_hits.load(std::memory_order_relaxed); }

void common_sampler_fast_greedy_block(struct common_sampler * gsmpl, bool block) {
    if (gsmpl) { gsmpl->fast_greedy_block += block ? 1 : -1; }
}

struct fast_greedy_block_guard {
    common_sampler * g;
    fast_greedy_block_guard(common_sampler * g, bool on) : g(on ? g : nullptr) { if (this->g) { this->g->fast_greedy_block++; } }
    ~fast_greedy_block_guard() { if (g) { g->fast_greedy_block--; } }
};

llama_token common_sampler_sample(struct common_sampler * gsmpl, struct llama_context * ctx, int idx, bool grammar_first) {
    llama_synchronize(ctx);

    // start measuring sampling time after the llama_context synchronization in order to not measure any ongoing async operations
    const auto tm = gsmpl->tm();

    llama_token id = LLAMA_TOKEN_NULL;
    gsmpl->probs_pre_temp.clear();

    auto & grmr  = gsmpl->grmr;
    auto & rbudget = gsmpl->rbudget;
    auto & chain = gsmpl->chain;
    auto & cur_p = gsmpl->cur_p; // initialized by set_logits

    if (fast_greedy_enabled()) {
        id = fast_greedy_try(gsmpl, ctx, idx);
        if (id != LLAMA_TOKEN_NULL) {
            return id;
        }
    }

    gsmpl->set_logits(ctx, idx);

    // Check if a backend sampler has already sampled a token in which case we
    // return that token id directly.
    {
        id = llama_get_sampled_token_ith(ctx, idx);

        if (id != LLAMA_TOKEN_NULL) {
            LOG_DBG("%s: Backend sampler selected token: '%d'. Will not run any CPU samplers\n", __func__, id);

            GGML_ASSERT(!gsmpl->grmr    && "using grammar in combination with backend sampling is not supported");
            GGML_ASSERT(!gsmpl->rbudget && "using reasoning budget in combination with backend sampling is not supported");

            for (size_t i = 0; i < cur_p.size; ++i) {
                if (cur_p.data[i].id == id) {
                    cur_p.selected = i;
                    break;
                }
            }

            return id;
        }
    }

    // apply reasoning budget first
    llama_sampler_apply(rbudget, &cur_p);

    // Reporting uses grammar-masked model logits at T=1; the selection chain is untouched.
    if (gsmpl->params.n_probs > 0 && gsmpl->params.temp <= 0.0f) {
        auto & probs = gsmpl->probs_pre_temp;
        probs.assign(cur_p.data, cur_p.data + cur_p.size);
        llama_token_data_array snapshot = { probs.data(), probs.size(), -1, false };
        if (grammar_should_apply(gsmpl)) {
            std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> grammar(
                llama_sampler_clone(grmr), llama_sampler_free);
            llama_sampler_apply(grammar.get(), &snapshot);
        }
        float max_logit = -INFINITY;
        for (const auto & token : probs) {
            if (!std::isnan(token.logit)) {
                max_logit = std::max(max_logit, token.logit);
            }
        }
        double sum = 0.0;
        for (auto & token : probs) {
            token.p = max_logit == INFINITY ? float(token.logit == INFINITY) :
                (std::isfinite(token.logit) ? std::exp(double(token.logit) - max_logit) : 0.0);
            sum += token.p;
        }
        for (auto & token : probs) {
            token.p = sum > 0.0 ? token.p / sum : 0.0;
        }
    }

    if (grammar_first && grammar_should_apply(gsmpl)) {
        llama_sampler_apply(grmr, &cur_p);
    }

    llama_sampler_apply(chain, &cur_p);
    gsmpl->dist_rng_follow();

    id = cur_p.data[cur_p.selected].id;

    if (grammar_first || !grammar_should_apply(gsmpl)) {
        return id;
    }

    // check if it the sampled token fits the grammar (grammar-based rejection sampling)
    {
        llama_token_data       single_token_data       = { id, 1.0f, 0.0f };
        llama_token_data_array single_token_data_array = { &single_token_data, 1, -1, false };

        llama_sampler_apply(grmr, &single_token_data_array);

        const bool is_valid = single_token_data_array.data[0].logit != -INFINITY;
        if (is_valid) {
            return id;
        }
    }

    // resampling:
    // if the token is not valid, sample again, but first apply the grammar sampler and then the sampling chain
    gsmpl->set_logits(ctx, idx);

    llama_sampler_apply(rbudget,  &cur_p);

    if (grammar_should_apply(gsmpl)) {
        llama_sampler_apply(grmr,  &cur_p);
    }

    llama_sampler_apply(chain, &cur_p);
    gsmpl->dist_rng_follow();

    GGML_ASSERT(cur_p.selected != -1 && "no selected token during sampling - check your sampling configuration");

    id = cur_p.data[cur_p.selected].id;

    return id;
}

// LLAMA_DEVICE_SAMPLED_ACCEPT=1 (default OFF): decide sampled verify rounds on the device that holds the logits, see
// ggml-cuda/spec-sample-accept.cuh. Needs the deferred logits download, i.e. LLAMA_DEVICE_ACCEPT not set to 0.
static bool device_sampled_accept_enabled() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_DEVICE_SAMPLED_ACCEPT");
        const bool v = e == nullptr || e[0] != '0'; // Wave 33A: default ON (=0 disables)
        if (v) {
            fprintf(stderr, "llama_device_sampled_accept: ENABLED (LLAMA_DEVICE_SAMPLED_ACCEPT=1)\n");
        }
        return v;
    }();
    return on;
}

static bool device_sampled_is_ban(const llama_logit_bias & lb) {
    return std::isinf(lb.bias) && lb.bias < 0.0f;
}

// the sampler ops that run after top-k, in chain order; false: the chain is not [no-ops, top-k, {top-p, min-p, temp}*, dist]
static bool device_sampled_chain(const common_params_sampling & p, ssa_request & rq) {
    rq.n_ops = 0;
    bool has_top_k = false;
    for (const auto type : p.samplers) {
        ssa_op_type op;
        float       val;
        switch (type) {
            case COMMON_SAMPLER_TYPE_PENALTIES:
                if (!(p.penalty_last_n == 0 ||
                      (p.penalty_repeat == 1.0f && p.penalty_freq == 0.0f && p.penalty_present == 0.0f))) {
                    return false;
                }
                continue;
            case COMMON_SAMPLER_TYPE_DRY:         if (p.dry_multiplier != 0.0f)     { return false; } continue;
            case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: if (!(p.top_n_sigma <= 0.0f))     { return false; } continue;
            case COMMON_SAMPLER_TYPE_TYPICAL_P:   if (!(p.typ_p >= 1.0f))           { return false; } continue;
            case COMMON_SAMPLER_TYPE_XTC:         if (!(p.xtc_probability <= 0.0f)) { return false; } continue;
            case COMMON_SAMPLER_TYPE_TOP_K:
                has_top_k = true;
                continue;
            case COMMON_SAMPLER_TYPE_TOP_P:
                if (p.top_p >= 1.0f) { continue; }
                op  = SSA_OP_TOP_P;
                val = p.top_p;
                break;
            case COMMON_SAMPLER_TYPE_MIN_P:
                if (p.min_p <= 0.0f) { continue; }
                op  = SSA_OP_MIN_P;
                val = logf(p.min_p);
                break;
            case COMMON_SAMPLER_TYPE_TEMPERATURE:
                op  = SSA_OP_TEMP;
                val = p.temp;
                break;
            default:
                return false; // INFILL, ADAPTIVE_P, future samplers
        }
        if (!has_top_k || !std::isfinite(val) || rq.n_ops == SSA_MAX_OPS) {
            return false;
        }
        rq.op_type[rq.n_ops] = op;
        rq.op_val [rq.n_ops] = val;
        rq.n_ops++;
    }
    return has_top_k;
}

static bool device_sampled_params_ok(const common_params_sampling & p) {
    if (p.mirostat != 0 || p.n_probs != 0 || p.backend_sampling || !(p.temp > 0.0f) || !(p.dynatemp_range <= 0.0f) ||
        p.top_k < 1 || p.top_k > SSA_MAX_K || p.min_keep < 0 || p.logit_bias.size() > SSA_MAX_BAN) {
        return false;
    }
    for (const auto & lb : p.logit_bias) {
        if (!device_sampled_is_ban(lb)) {
            return false;
        }
    }
    ssa_request rq;
    return device_sampled_chain(p, rq);
}

// Verify round on the device. dists == nullptr: sample and compare, else rejection sampling. On success `result` holds
// what common_sampler_sample_and_accept_n returns, every token is accepted and both RNGs are where the host path would
// have left them; the candidate array is not populated. On false nothing changed and the host path must run.
static bool device_sampled_accept(
        struct common_sampler * gsmpl,
        struct llama_context * ctx,
        const std::vector<int> & idxs,
        const llama_tokens & draft,
        const std::vector<common_speculative_token_dist> * dists,
        std::vector<llama_token> & result) {
    static const bool diag_accept = getenv("LLAMA_SPEC_DIAG_ACCEPT") != NULL;
    if (!gsmpl->dist_rng || idxs.size() > SSA_MAX_ROWS || diag_accept || common_spec_pit_diag_enabled()) {
        return false;
    }

    const auto & p = gsmpl->params;

    ssa_request rq; // the q arrays stay uninitialized without dists
    if (!device_sampled_chain(p, rq)) {
        return false;
    }

    llama_synchronize(ctx);

    for (const int idx : idxs) {
        if (llama_get_sampled_token_ith (ctx, idx) != LLAMA_TOKEN_NULL ||
            llama_get_sampled_probs_ith (ctx, idx) != nullptr ||
            llama_get_sampled_logits_ith(ctx, idx) != nullptr) {
            return false;
        }
    }

    const auto tm = gsmpl->tm();

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));

    const int32_t n_draft = (int32_t) draft.size();

    rq.n_rows   = n_draft + 1;
    rq.n_vocab  = 0; // set by the context, as rq.row
    rq.top_k    = p.top_k;
    rq.min_keep = p.min_keep;
    rq.use_q    = dists != nullptr;
    rq.poskey   = p.rng_poskey;
    rq.eog_stop = -1;
    rq.reserved = 0;
    rq.n_ban    = 0;
    for (const auto & lb : p.logit_bias) {
        rq.ban[rq.n_ban++] = lb.token;
    }

    // Peek the uniforms. The speculative RNG is consumed in row order: one float per row with q(draft) > 0, then, at the
    // row where the walk stops, possibly one double for the residual sample.
    std::uniform_real_distribution<double> u01d(0.0, 1.0);
    std::uniform_real_distribution<float>  u01f(0.0f, 1.0f);

    const uint64_t pos0 = gsmpl->n_accepted;

    if (p.rng_poskey) {
        const uint32_t seed = llama_sampler_get_seed(gsmpl->dist_sampler());
        for (int32_t r = 0; r < rq.n_rows; ++r) {
            rq.u_dist[r] = llama_rng_poskey_u01(seed, pos0 + r, LLAMA_RNG_ROLE_DIST);
        }
    } else {
        std::mt19937 rng = *gsmpl->dist_rng;
        for (int32_t r = 0; r < rq.n_rows; ++r) {
            rq.u_dist[r] = u01d(rng);
        }
    }

    for (int32_t r = 0; r < n_draft; ++r) {
        rq.draft[r] = draft[r];
        if (rq.eog_stop < 0 && r + 1 < n_draft && llama_vocab_is_eog(vocab, draft[r])) {
            rq.eog_stop = r;
        }
    }

    if (dists) {
        std::mt19937 rng = gsmpl->speculative_rng;
        for (int32_t r = 0; r < n_draft; ++r) {
            const auto & q = (*dists)[r];
            GGML_ASSERT(q.ids.size() == q.probs.size());
            if (q.ids.size() > SSA_MAX_Q) {
                return false;
            }
            rq.n_q[r]     = (int32_t) q.ids.size();
            rq.q_draft[r] = 0.0f;
            for (size_t j = 0; j < q.ids.size(); ++j) {
                rq.q_id[r][j] = q.ids[j];
                rq.q_p [r][j] = q.probs[j];
                if (q.ids[j] == draft[r]) {
                    rq.q_draft[r] += q.probs[j];
                }
            }
            if (p.rng_poskey) {
                rq.u_acc[r] = (float) llama_rng_poskey_u01(gsmpl->speculative_seed, pos0 + r, LLAMA_RNG_ROLE_SPEC_ACC);
                rq.u_res[r] =         llama_rng_poskey_u01(gsmpl->speculative_seed, pos0 + r, LLAMA_RNG_ROLE_SPEC_RES);
            } else {
                rq.u_acc[r] = rq.q_draft[r] > 0.0f ? u01f(rng) : 0.0f;
                std::mt19937 rng_res = rng;
                rq.u_res[r] = u01d(rng_res);
            }
        }
        rq.n_q[n_draft] = 0;
    }

    ssa_result res;
    if (!llama_spec_sample_accept(ctx, idxs.data(), &rq, &res)) {
        return false;
    }

    // commit the draws the host path would have made
    if (!p.rng_poskey) {
        if (dists) {
            for (int32_t r = 0; r < std::min(res.n_rows_eval, n_draft); ++r) {
                if (rq.q_draft[r] > 0.0f) {
                    u01f(gsmpl->speculative_rng);
                }
            }
            if (res.res_draw) {
                u01d(gsmpl->speculative_rng);
            }
        }

        // The dist sampler's RNG is private: advance it by sampling from 64 equal candidates, which also exposes the top
        // 6 bits of every draw and so checks that dist_rng still follows it.
        bool in_step = true;
        llama_token_data eq[64];
        for (int32_t i = 0; i < res.n_dist_draws; ++i) {
            for (int32_t j = 0; j < 64; ++j) {
                eq[j] = { j, 0.0f, 0.0f };
            }
            llama_token_data_array eq_p = { eq, 64, -1, true };
            llama_sampler_apply(gsmpl->dist_sampler(), &eq_p);
            const double u = u01d(*gsmpl->dist_rng);
            in_step = in_step && eq_p.selected == std::max<int64_t>(0, (int64_t) std::ceil(64.0*u) - 1);
        }
        if (!in_step) {
            LOG_WRN("%s: the dist sampler was used outside of common_sampler, device sampled accept is off for this sampler\n", __func__);
            gsmpl->dist_rng.reset();
        }
    }

    result.clear();
    result.insert(result.end(), draft.begin(), draft.begin() + res.n_accepted);
    if (res.token >= 0) {
        result.push_back(res.token);
    }
    for (const llama_token id : result) {
        common_sampler_accept(gsmpl, id, true);
    }

    return true;
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, bool grammar_first, std::vector<std::vector<llama_token_data>> * out_dists) {
    const fast_greedy_block_guard fg_guard(gsmpl, out_dists != nullptr);
    GGML_ASSERT(idxs.size() == draft.size() + 1 && "idxs.size() must be draft.size() + 1");

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    if (out_dists == nullptr && device_sampled_accept(gsmpl, ctx, idxs, draft, nullptr, result)) {
        return result;
    }

    // INF-70 E2a diagnostic only: per verification row, the target's argmax, its top-2 margin,
    // the draft token and the row's role. The bonus row (i == draft.size()) is reported too, so the
    // log carries every batched row an emitted token can come from.
    static const bool diag_accept = getenv("LLAMA_SPEC_DIAG_ACCEPT") != NULL;

    auto diag_row = [&](const char * role, size_t i, llama_token id, llama_token draft_tok) {
        if (!diag_accept) {
            return;
        }
        const llama_model * mdl = llama_get_model(ctx);
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mdl));
        const float * lg = llama_get_logits_ith(ctx, idxs[i]);
        int   arg = -1, arg2 = -1;
        float best = -INFINITY, best2 = -INFINITY;
        if (lg) {
            for (int t = 0; t < n_vocab; ++t) {
                if (lg[t] > best) { best2 = best; arg2 = arg; best = lg[t]; arg = t; }
                else if (lg[t] > best2) { best2 = lg[t]; arg2 = t; }
            }
        }
        fprintf(stderr,
            "[spec_diag] role=%s row=%zu idx=%d n_rows=%zu tgt_sampled=%d tgt_argmax=%d tgt_argmax_logit=%.6f "
            "top2=%d margin=%.6f draft=%d draft_logit=%.6f match=%d\n",
            role, i, idxs[i], idxs.size(), id, arg, (double) best, arg2, (double) (best - best2),
            draft_tok, (lg && draft_tok >= 0) ? (double) lg[draft_tok] : 0.0,
            (int) (draft_tok == id));
    };

    size_t i = 0;
    for (; i < draft.size(); i++) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        diag_row("verify", i, id, draft[i]);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);

        if (out_dists) {
            const auto * cur_p = common_sampler_get_candidates(gsmpl, true);
            out_dists->emplace_back(cur_p->data, cur_p->data + cur_p->size);
        }

        if (draft[i] != id) {
            break;
        }

        // SPEC-STALE-1 (upstream #29638): stop at an accepted EOG that is not the last draft token, so
        // nothing past the end of generation is accepted into the slot. A trailing EOG (checkpoint replay
        // draft) is still accepted and followed by the bonus row.
        if (llama_vocab_is_eog(vocab, id) && i + 1 < draft.size()) {
            break;
        }

        // phase switch: the remaining draft was proposed for the old phase
        if (common_sampler_phase_switched(gsmpl)) {
            break;
        }
    }

    if (i == draft.size()) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        diag_row("bonus", i, id, -1);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);

        if (out_dists) {
            const auto * cur_p = common_sampler_get_candidates(gsmpl, true);
            out_dists->emplace_back(cur_p->data, cur_p->data + cur_p->size);
        }
    }

    GGML_ASSERT(!out_dists || out_dists->size() == result.size());

    return result;
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const llama_tokens & draft, bool grammar_first) {
    std::vector<int> idxs(draft.size() + 1);
    for (size_t i = 0; i < idxs.size(); ++i) {
        idxs[i] = i;
    }

    return common_sampler_sample_and_accept_n(gsmpl, ctx, idxs, draft, grammar_first);
}

// GPU-ZOS-2 C2a: true when the chain common_sampler_init builds from these params selects the unique
// maximum of logit + logit_bias whenever that maximum is unique and finite and the row has no NaN.
// Every sampler llama_sampler_temp_impl sees before it either is a no-op for these values or keeps the
// maximum (top-k, top-p, min-p), the temp <= 0 branch then keeps only the first strict maximum, and
// top-k > 0 leaves the array sorted so `dist` selects index 0 (that maximum) for every RNG draw.
static bool greedy_fast_params_ok(const common_params_sampling & p) {
    if (p.mirostat != 0 || p.n_probs != 0) {
        return false;
    }
    if (!(p.temp <= 0.0f) || !(p.dynatemp_range <= 0.0f)) {
        return false; // also rejects NaN
    }

    bool has_temp  = false;
    bool has_top_k = false;

    for (const auto type : p.samplers) {
        switch (type) {
            case COMMON_SAMPLER_TYPE_PENALTIES:
                if (!(p.penalty_last_n == 0 ||
                      (p.penalty_repeat == 1.0f && p.penalty_freq == 0.0f && p.penalty_present == 0.0f))) {
                    return false;
                }
                break;
            case COMMON_SAMPLER_TYPE_DRY:
                if (p.dry_multiplier != 0.0f) {
                    return false;
                }
                break;
            case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
                if (!(p.top_n_sigma <= 0.0f)) {
                    return false;
                }
                break;
            case COMMON_SAMPLER_TYPE_TOP_K:
                if (p.top_k > 0) {
                    has_top_k = true;
                }
                break;
            case COMMON_SAMPLER_TYPE_TYPICAL_P:
                if (!(p.typ_p >= 1.0f)) {
                    return false;
                }
                break;
            case COMMON_SAMPLER_TYPE_TOP_P:
                if (!std::isfinite(p.top_p)) {
                    return false;
                }
                break;
            case COMMON_SAMPLER_TYPE_MIN_P:
                if (!std::isfinite(p.min_p)) {
                    return false;
                }
                break;
            case COMMON_SAMPLER_TYPE_XTC:
                if (!(p.xtc_probability <= 0.0f)) {
                    return false;
                }
                break;
            case COMMON_SAMPLER_TYPE_TEMPERATURE:
                has_temp = true;
                break;
            default:
                // INFILL, ADAPTIVE_P and anything added later: not provably greedy
                return false;
        }
    }

    return has_temp && has_top_k;
}

// AK-GAP-1-SAMPLE: the device argmax row is the greedy pick when the sampler is provably greedy and its logit
// bias only bans tokens (bias == -inf, e.g. the EOG bans ignore_eos adds): a banned token can never be the
// maximum of logit + bias, and when the unbiased first maximum is not banned it is also the first maximum of
// the biased row. A banned (or missing) device pick returns LLAMA_TOKEN_NULL so the caller scans on the host.
static llama_token device_argmax_pick(const common_params_sampling & p, llama_context * ctx, int idx) {
    if (!greedy_fast_params_ok(p)) {
        return LLAMA_TOKEN_NULL;
    }
    for (const auto & lb : p.logit_bias) {
        if (!(std::isinf(lb.bias) && lb.bias < 0.0f)) {
            return LLAMA_TOKEN_NULL;
        }
    }
    const llama_token dam = llama_get_argmax_ith(ctx, idx);
    if (dam == LLAMA_TOKEN_NULL) {
        return LLAMA_TOKEN_NULL;
    }
    for (const auto & lb : p.logit_bias) {
        if (lb.token == dam) {
            return LLAMA_TOKEN_NULL;
        }
    }
    return dam;
}

// DTREE-DEVICE-TREE-ACCEPT: the device argmax row equals this sampler's pick (no grammar / reasoning budget, provably
// greedy params, logit bias only as -inf bans). The tree accept uses it to decide whether it may read device picks.
bool common_sampler_device_greedy_eligible(const struct common_sampler * gsmpl) {
    if (gsmpl == nullptr || gsmpl->grmr != nullptr || gsmpl->rbudget != nullptr || !greedy_fast_params_ok(gsmpl->params)) {
        return false;
    }
    for (const auto & lb : gsmpl->params.logit_bias) {
        if (!(std::isinf(lb.bias) && lb.bias < 0.0f)) {
            return false;
        }
    }
    return true;
}

llama_token common_sampler_sample_device_greedy(struct common_sampler * gsmpl, struct llama_context * ctx, int idx) {
    static const bool dev_accept = [] {
        const char * e = getenv("LLAMA_DEVICE_ACCEPT");
        const bool on = e == nullptr || e[0] != '0';   // C17: default ON
        if (on) {
            // build witness for the fix-1 eligibility rule (ban-only logit bias keeps the device row)
            fprintf(stderr, "llama_device_accept: greedy sample eligible with ban-only logit bias (fix1)\n");
        }
        return on;
    }();
    if (dev_accept && gsmpl->grmr == nullptr && gsmpl->rbudget == nullptr) {
        llama_synchronize(ctx);
        if (llama_get_sampled_token_ith (ctx, idx) == LLAMA_TOKEN_NULL &&
            llama_get_sampled_probs_ith (ctx, idx) == nullptr &&
            llama_get_sampled_logits_ith(ctx, idx) == nullptr) {
            const auto tm = gsmpl->tm();
            const llama_token dam = device_argmax_pick(gsmpl->params, ctx, idx);
            if (dam != LLAMA_TOKEN_NULL) {
                return dam;
            }
        }
    }
    return common_sampler_sample(gsmpl, ctx, idx, false);
}

// OPT-55: see sampling.h. The chain built for {TOP_K (k > 0)} with no logit bias / mirostat is
// [top_k, dist]; after top_k the array is sorted descending, so data[0] is the maximum logit. When
// that maximum is unique and the row has no NaN, data[0] is fixed regardless of partial_sort's
// tie order, and common_argmax_unique_f32 returns it from one scan of the raw logits.
llama_token common_sampler_dspark_host_argmax(struct common_sampler * gsmpl, struct llama_context * ctx, int idx) {
    static const int enabled = [] {
        const char * e = getenv("LLAMA_DSPARK_HOST_ARGMAX");
        return (e != nullptr && e[0] == '1') ? 1 : 0;
    }();
    if (!enabled || gsmpl == nullptr || gsmpl->grmr != nullptr || gsmpl->rbudget != nullptr) {
        return LLAMA_TOKEN_NULL;
    }
    const auto & p = gsmpl->params;
    if (p.mirostat != 0 || p.n_probs != 0 || p.has_logit_bias() || p.top_k <= 0 || p.top_k > 128 ||
        p.samplers.size() != 1 || p.samplers[0] != COMMON_SAMPLER_TYPE_TOP_K) {
        return LLAMA_TOKEN_NULL;
    }

    llama_synchronize(ctx);
    if (llama_get_sampled_token_ith (ctx, idx) != LLAMA_TOKEN_NULL ||
        llama_get_sampled_probs_ith (ctx, idx) != nullptr ||
        llama_get_sampled_logits_ith(ctx, idx) != nullptr) {
        return LLAMA_TOKEN_NULL;
    }

    const auto tm = gsmpl->tm();
    const float * logits = llama_get_logits_ith_ro(ctx, idx);
    if (logits == nullptr) {
        return LLAMA_TOKEN_NULL;
    }
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    const int32_t arg = common_argmax_unique_f32(logits, n_vocab);
    return arg < 0 ? LLAMA_TOKEN_NULL : (llama_token) arg;
}

llama_token common_sampler_greedy_fast_select(const struct common_params_sampling & params, const float * logits, int32_t n_vocab) {
    if (logits == nullptr || n_vocab <= 0 || !greedy_fast_params_ok(params)) {
        return LLAMA_TOKEN_NULL;
    }

    // biased values, exactly as llama_sampler_logit_bias_apply computes them on an id-ordered row:
    // per entry in order, logit += bias; tokens outside [0, n_vocab) match no candidate
    std::vector<std::pair<llama_token, float>> biased;
    for (const auto & lb : params.logit_bias) {
        if (lb.token < 0 || lb.token >= n_vocab) {
            continue;
        }
        auto it = std::find_if(biased.begin(), biased.end(),
                [&](const std::pair<llama_token, float> & e) { return e.first == lb.token; });
        if (it == biased.end()) {
            biased.emplace_back(lb.token, logits[lb.token]);
            it = biased.end() - 1;
        }
        it->second += lb.bias;
    }
    std::sort(biased.begin(), biased.end(),
            [](const std::pair<llama_token, float> & a, const std::pair<llama_token, float> & b) { return a.first < b.first; });

    float       best = -INFINITY;
    llama_token arg  = LLAMA_TOKEN_NULL;
    bool        tie  = false;
    bool        nan  = false;

    auto visit = [&](llama_token t, float v) {
        if (v > best) {
            best = v;
            arg  = t;
            tie  = false;
        } else if (v == best) {
            tie = true;
        } else if (v != v) {
            nan = true;
        }
    };

    llama_token t = 0;
    for (const auto & e : biased) {
        for (; t < e.first; ++t) {
            visit(t, logits[t]);
        }
        visit(t, e.second);
        ++t;
    }
    for (; t < n_vocab; ++t) {
        visit(t, logits[t]);
    }

    if (nan || tie || arg == LLAMA_TOKEN_NULL || !std::isfinite(best)) {
        return LLAMA_TOKEN_NULL;
    }

    return arg;
}

std::vector<llama_token> common_sampler_sample_and_accept_n_greedy_fast(
        struct common_sampler * gsmpl,
        struct llama_context * ctx,
        const std::vector<int> & idxs,
        const llama_tokens & draft,
        int64_t * n_fast,
        int64_t * n_fallback) {
    GGML_ASSERT(idxs.size() == draft.size() + 1 && "idxs.size() must be draft.size() + 1");

    // the INF-70 E2a per-row diagnostic lives in the champion function; keep it complete
    static const bool diag_accept = getenv("LLAMA_SPEC_DIAG_ACCEPT") != NULL;
    if (diag_accept || gsmpl->grmr != nullptr || gsmpl->rbudget != nullptr) {
        auto result = common_sampler_sample_and_accept_n(gsmpl, ctx, idxs, draft, false, nullptr);
        if (n_fallback) {
            *n_fallback += (int64_t) result.size();
        }
        return result;
    }

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    auto sample_row = [&](int idx) -> llama_token {
        llama_synchronize(ctx);

        if (llama_get_sampled_token_ith (ctx, idx) == LLAMA_TOKEN_NULL &&
            llama_get_sampled_probs_ith (ctx, idx) == nullptr &&
            llama_get_sampled_logits_ith(ctx, idx) == nullptr) {
            const auto tm = gsmpl->tm();

            // DTREE-A: device argmax == the greedy chain's pick when the sampler is provably greedy and its bias
            // only bans tokens (device_argmax_pick; eligibility is a function of params alone here)
            {
                const llama_token dam = device_argmax_pick(gsmpl->params, ctx, idx);
                if (dam != LLAMA_TOKEN_NULL) {
                    if (n_fast) {
                        (*n_fast)++;
                    }
                    return dam;
                }
            }

            const llama_token id = common_sampler_greedy_fast_select(gsmpl->params, llama_get_logits_ith_ro(ctx, idx), n_vocab);
            if (id != LLAMA_TOKEN_NULL) {
                if (n_fast) {
                    (*n_fast)++;
                }
                return id;
            }
        }

        if (n_fallback) {
            (*n_fallback)++;
        }
        return common_sampler_sample(gsmpl, ctx, idx, false);
    };

    // same row order, accept calls and stop rule as common_sampler_sample_and_accept_n
    std::vector<llama_token> result;
    result.reserve(idxs.size());

    size_t i = 0;
    for (; i < draft.size(); i++) {
        const llama_token id = sample_row(idxs[i]);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);

        if (draft[i] != id) {
            break;
        }

        // SPEC-STALE-1: same EOG stop as common_sampler_sample_and_accept_n
        if (llama_vocab_is_eog(vocab, id) && i + 1 < draft.size()) {
            break;
        }

        // phase switch: the remaining draft was proposed for the old phase
        if (common_sampler_phase_switched(gsmpl)) {
            break;
        }
    }

    if (i == draft.size()) {
        const llama_token id = sample_row(idxs[i]);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);
    }

    return result;
}

// SPEC-DTREE-SAMPLED-V2: one served rejection-sampling step (moved verbatim out of the loop below, which calls it;
// draws and arithmetic unchanged). Does NOT accept the returned token.
llama_token common_sampler_spec_reject_step(
        struct common_sampler * gsmpl,
        struct llama_context * ctx,
        int idx,
        llama_token draft_tok,
        const common_speculative_token_dist & dists_i,
        bool * accepted) {
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    // Residual sampling needs the target distribution after every constraint.
    const llama_token fallback = common_sampler_sample(gsmpl, ctx, idx, true);
    const auto & q = dists_i;
    GGML_ASSERT(q.ids.size() == q.probs.size());

    static const std::atomic<int> lazy_map{[] {
        const char * e = getenv("LLAMA_SPEC_VERIFY_LAZY_MAP");
        return (e == nullptr || strcmp(e, "0") != 0) ? 1 : 0;
    }()};
    const bool lazy = lazy_map.load(std::memory_order_relaxed) != 0;
    std::unordered_map<llama_token, float> q_probs;
    const auto fill_q_probs = [&] {
        q_probs.reserve(q.ids.size());
        for (size_t j = 0; j < q.ids.size(); ++j) {
            q_probs[q.ids[j]] += q.probs[j];
        }
    };
    if (!lazy) {
        fill_q_probs();
    }
    const auto q_prob = [&](llama_token id) {
        const auto it = q_probs.find(id);
        return it == q_probs.end() ? 0.0f : it->second;
    };

    auto * p = common_sampler_get_candidates(gsmpl, false);
    float p_draft = 0.0f;
    float q_draft = 0.0f;
    if (lazy) {
        for (size_t j = 0; j < q.ids.size(); ++j) {
            if (q.ids[j] == draft_tok) {
                q_draft += q.probs[j];
            }
        }
    } else {
        q_draft = q_prob(draft_tok);
    }
    for (size_t j = 0; j < p->size; ++j) {
        if (p->data[j].id == draft_tok) {
            p_draft = p->data[j].p;
            break;
        }
    }

    const uint64_t spec_pos = gsmpl->n_accepted; // absolute position of the token being decided
    const bool poskey = gsmpl->params.rng_poskey;
    const float u_acc = poskey
        ? (float) llama_rng_poskey_u01(gsmpl->speculative_seed, spec_pos, LLAMA_RNG_ROLE_SPEC_ACC)
        : 0.0f;
    if (q_draft > 0.0f && (poskey ? u_acc : uniform(gsmpl->speculative_rng)) * q_draft <= p_draft) {
        *accepted = true;
        return draft_tok;
    }
    *accepted = false;

    if (lazy) {
        fill_q_probs();
    }
    std::vector<float> residual(p->size);
    float residual_sum = 0.0f;
    for (size_t j = 0; j < p->size; ++j) {
        residual[j] = std::max(0.0f, p->data[j].p - q_prob(p->data[j].id));
        residual_sum += residual[j];
    }

    llama_token id = fallback;
    if (residual_sum > 0.0f) {
        if (poskey) {
            // inverse-CDF on a position-keyed uniform
            const double tgt = llama_rng_poskey_u01(gsmpl->speculative_seed, spec_pos, LLAMA_RNG_ROLE_SPEC_RES) * (double) residual_sum;
            double run = 0.0;
            size_t pick = p->size - 1;
            for (size_t j = 0; j < p->size; ++j) {
                run += residual[j];
                if (residual[j] > 0.0f && run > tgt) { pick = j; break; }
            }
            id = p->data[pick].id;
        } else {
            std::discrete_distribution<size_t> sample(residual.begin(), residual.end());
            id = p->data[sample(gsmpl->speculative_rng)].id;
        }
    }
    return id;
}

std::vector<llama_token> common_sampler_sample_and_accept_n(
        struct common_sampler * gsmpl,
        struct llama_context * ctx,
        const std::vector<int> & idxs,
        const llama_tokens & draft,
        const std::vector<common_speculative_token_dist> & dists,
        bool grammar_first,
        std::vector<std::vector<llama_token_data>> * out_dists) {
    const fast_greedy_block_guard fg_guard(gsmpl, out_dists != nullptr);
    GGML_ASSERT(idxs.size() == draft.size() + 1);
    GGML_ASSERT(dists.size() == draft.size());

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    if (out_dists == nullptr && device_sampled_accept(gsmpl, ctx, idxs, draft, &dists, result)) {
        return result;
    }

    size_t i = 0;
    for (; i < draft.size(); ++i) {
        bool acc = false;
        const llama_token id = common_sampler_spec_reject_step(gsmpl, ctx, idxs[i], draft[i], dists[i], &acc);
        common_sampler_accept(gsmpl, id, true);
        result.push_back(id);

        if (out_dists) {
            const auto * cur_p = common_sampler_get_candidates(gsmpl, true);
            out_dists->emplace_back(cur_p->data, cur_p->data + cur_p->size);
        }

        if (acc && !common_sampler_phase_switched(gsmpl)) {
            // SPEC-STALE-1 (philippesic ed1254a): stop at an accepted EOG that is not the last draft token,
            // same as common_sampler_sample_and_accept_n; after the out_dists capture so dists stay aligned
            if (llama_vocab_is_eog(vocab, draft[i]) && i + 1 < draft.size()) {
                break;
            }
            continue;
        }

        break;
    }

    if (i == draft.size()) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);
        common_sampler_accept(gsmpl, id, true);
        result.push_back(id);

        if (out_dists) {
            const auto * cur_p = common_sampler_get_candidates(gsmpl, true);
            out_dists->emplace_back(cur_p->data, cur_p->data + cur_p->size);
        }
    }

    GGML_ASSERT(!out_dists || out_dists->size() == result.size());

    return result;
}

std::vector<llama_token> common_sampler_sample_and_accept_n(
        struct common_sampler * gsmpl,
        struct llama_context * ctx,
        const llama_tokens & draft,
        const std::vector<common_speculative_token_dist> & dists,
        bool grammar_first) {
    std::vector<int> idxs(draft.size() + 1);
    for (size_t i = 0; i < idxs.size(); ++i) {
        idxs[i] = i;
    }
    return common_sampler_sample_and_accept_n(gsmpl, ctx, idxs, draft, dists, grammar_first);
}

std::vector<llama_token> common_sampler_tree_accept(
        struct common_sampler * gsmpl,
        struct llama_context * ctx,
        const std::vector<const std::vector<int32_t> *>     & rows,
        const std::vector<const std::vector<llama_token> *> & paths,
        const std::vector<common_speculative_token_dist> * dists,
        int32_t * best,
        int64_t * n_alt,
        std::vector<std::vector<llama_token_data>> * out_dists) {
    const fast_greedy_block_guard fg_guard(gsmpl, out_dists != nullptr);
    std::vector<llama_token> result;
    const bool use_q = dists != nullptr && !paths.empty() && dists->size() == paths[0]->size();
    llama_token bonus = LLAMA_TOKEN_NULL;
    common_dtree_rrs_walk(rows, paths,
        [&](int32_t row) { return common_sampler_sample(gsmpl, ctx, row, false); },
        use_q ? std::function<bool(int32_t, int32_t, llama_token *)>([&](int32_t row, int32_t d, llama_token * y) {
            bool acc = false;
            *y = common_sampler_spec_reject_step(gsmpl, ctx, row, (*paths[0])[d], (*dists)[d], &acc);
            return acc;
        }) : std::function<bool(int32_t, int32_t, llama_token *)>(),
        [&](llama_token tok) {
            common_sampler_accept(gsmpl, tok, true);
            result.push_back(tok);
            if (out_dists) {
                const auto * cur_p = common_sampler_get_candidates(gsmpl, true);
                out_dists->emplace_back(cur_p->data, cur_p->data + cur_p->size);
            }
        },
        &bonus, best, n_alt);
    if (bonus != LLAMA_TOKEN_NULL) {
        common_sampler_accept(gsmpl, bonus, true);
        result.push_back(bonus);
        if (out_dists) {
            const auto * cur_p = common_sampler_get_candidates(gsmpl, true);
            out_dists->emplace_back(cur_p->data, cur_p->data + cur_p->size);
        }
    }
    GGML_ASSERT(!out_dists || out_dists->size() == result.size());
    return result;
}

uint32_t common_sampler_get_seed(const struct common_sampler * gsmpl) {
    return llama_sampler_get_seed(gsmpl->chain);
}

bool common_sampler_reasoning_budget_force(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return false;
    }

    return common_reasoning_budget_force(gsmpl->rbudget);
}

// helpers

bool common_spec_pit_diag_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("LLAMA_SPEC_PIT_DIAG");
        return e != nullptr && e[0] != '\0' && !(e[0] == '0' && e[1] == '\0');
    }();
    return enabled;
}

bool common_sampler_compute_pit(const llama_token_data_array * cur_p, llama_token sampled_id, float * out_prob, float * out_sum_smaller) {
    if (cur_p == nullptr || cur_p->data == nullptr || cur_p->size == 0) {
        return false;
    }
    const size_t n = cur_p->size;

    // are the .p fields already a probability distribution?
    bool   use_p = true;
    double p_sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float p = cur_p->data[i].p;
        if (!std::isfinite(p) || p < 0.0f) {
            use_p = false;
            break;
        }
        p_sum += p;
    }
    if (use_p && !(std::fabs(p_sum - 1.0) < 1e-3)) {
        use_p = false;
    }

    // probabilities in double (renormalized p, or exact softmax of the logits)
    std::vector<double> prob(n);
    if (use_p) {
        for (size_t i = 0; i < n; ++i) {
            prob[i] = (double) cur_p->data[i].p / p_sum;
        }
    } else {
        double l_max = -INFINITY;
        for (size_t i = 0; i < n; ++i) {
            l_max = std::max(l_max, (double) cur_p->data[i].logit);
        }
        if (!std::isfinite(l_max)) {
            return false;
        }
        double z = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double l = cur_p->data[i].logit;
            prob[i] = std::isfinite(l) ? std::exp(l - l_max) : 0.0;
            z += prob[i];
        }
        for (size_t i = 0; i < n; ++i) {
            prob[i] /= z;
        }
    }

    size_t k = n;
    for (size_t i = 0; i < n; ++i) {
        if (cur_p->data[i].id == sampled_id) {
            k = i;
            break;
        }
    }
    if (k == n) {
        return false;
    }

    const double p_tok = prob[k];
    double smaller = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (i == k) {
            continue;
        }
        // strict total order: by probability, then by token id
        if (prob[i] < p_tok || (prob[i] == p_tok && cur_p->data[i].id < sampled_id)) {
            smaller += prob[i];
        }
    }

    if (out_prob) {
        *out_prob = (float) p_tok;
    }
    if (out_sum_smaller) {
        *out_sum_smaller = (float) std::min(smaller, 1.0);
    }
    return true;
}

llama_token_data_array * common_sampler_get_candidates(struct common_sampler * gsmpl, bool do_sort) {
    const auto tm = gsmpl->tm();

    auto * res = &gsmpl->cur_p;
    if (!gsmpl->probs_pre_temp.empty()) {
        const llama_token id = res->data[res->selected].id;
        auto & snapshot = gsmpl->probs_pre_temp_p;
        snapshot = { gsmpl->probs_pre_temp.data(), gsmpl->probs_pre_temp.size(), -1, false };
        for (size_t i = 0; i < snapshot.size; ++i) {
            if (snapshot.data[i].id == id) {
                snapshot.selected = i;
                break;
            }
        }
        res = &snapshot;
    }

    if (do_sort && !res->sorted) {
        // remember the selected token before sorting
        const llama_token id = res->data[res->selected].id;

        std::sort(res->data, res->data + res->size, [](const llama_token_data & a, const llama_token_data & b) {
            return a.p > b.p;
        });

        // restore the selected token after sorting
        for (size_t i = 0; i < res->size; ++i) {
            if (res->data[i].id == id) {
                res->selected = i;
                break;
            }
        }

        res->sorted = true;
    }

    return res;
}

llama_token common_sampler_last(const struct common_sampler * gsmpl) {
    return gsmpl->prev.rat(0);
}

std::string common_sampler_print(const struct common_sampler * gsmpl) {
    std::string result = "logits ";

    for (int i = 0; i < llama_sampler_chain_n(gsmpl->chain); i++) {
        const auto * smpl = llama_sampler_chain_get(gsmpl->chain, i);
        result += std::string("-> ");
        result += std::string(llama_sampler_name(smpl)) + " ";
    }

    return result;
}

std::string common_sampler_prev_str(common_sampler * gsmpl, llama_context * ctx_main, int n) {
    n = std::min(n, (int) gsmpl->prev.size());

    if (n <= 0) {
        return "";
    }

    std::string result;
    result.reserve(8*n); // 8 is the average length of a token [citation needed], TODO: compute this from the vocab

    for (int i = n - 1; i >= 0; i--) {
        const llama_token id = gsmpl->prev.rat(i);

        GGML_ASSERT(id != LLAMA_TOKEN_NULL && "null token in the sampling history - should not happen");

        result += common_token_to_piece(ctx_main, id);
    }

    return result;
}

char common_sampler_type_to_chr(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return 'd';
        case COMMON_SAMPLER_TYPE_TOP_K:       return 'k';
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return 'y';
        case COMMON_SAMPLER_TYPE_TOP_P:       return 'p';
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return 's';
        case COMMON_SAMPLER_TYPE_MIN_P:       return 'm';
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return 't';
        case COMMON_SAMPLER_TYPE_XTC:         return 'x';
        case COMMON_SAMPLER_TYPE_INFILL:      return 'i';
        case COMMON_SAMPLER_TYPE_PENALTIES:   return 'e';
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return 'a';
        default : return '?';
    }
}

std::string common_sampler_type_to_str(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return "dry";
        case COMMON_SAMPLER_TYPE_TOP_K:       return "top_k";
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return "typ_p";
        case COMMON_SAMPLER_TYPE_TOP_P:       return "top_p";
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return "top_n_sigma";
        case COMMON_SAMPLER_TYPE_MIN_P:       return "min_p";
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return "temperature";
        case COMMON_SAMPLER_TYPE_XTC:         return "xtc";
        case COMMON_SAMPLER_TYPE_INFILL:      return "infill";
        case COMMON_SAMPLER_TYPE_PENALTIES:   return "penalties";
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return "adaptive_p";
        default : return "";
    }
}

std::vector<common_sampler_type> common_sampler_types_from_names(const std::vector<std::string> & names) {
    // sampler names can be written multiple ways; generate aliases from canonical names
    static const auto sampler_name_map = []{
        // canonical sampler name mapping
        std::unordered_map<std::string, common_sampler_type> canonical_name_map {
            { "dry",         COMMON_SAMPLER_TYPE_DRY         },
            { "top_k",       COMMON_SAMPLER_TYPE_TOP_K       },
            { "top_p",       COMMON_SAMPLER_TYPE_TOP_P       },
            { "top_n_sigma", COMMON_SAMPLER_TYPE_TOP_N_SIGMA },
            { "typ_p",       COMMON_SAMPLER_TYPE_TYPICAL_P   },
            { "min_p",       COMMON_SAMPLER_TYPE_MIN_P       },
            { "temperature", COMMON_SAMPLER_TYPE_TEMPERATURE },
            { "xtc",         COMMON_SAMPLER_TYPE_XTC         },
            { "infill",      COMMON_SAMPLER_TYPE_INFILL      },
            { "penalties",   COMMON_SAMPLER_TYPE_PENALTIES   },
            { "adaptive_p",  COMMON_SAMPLER_TYPE_ADAPTIVE_P  }
        };
        std::unordered_map<std::string, common_sampler_type> alias_name_map;
        for (const auto & entry : canonical_name_map) {
            const std::string & canonical = entry.first;
            if (canonical.find('_') == std::string::npos) {
                continue;
            }
            // kebab-case: "top-k", "min-p", etc.
            {
                std::string kebab_case = canonical;
                std::replace(kebab_case.begin(), kebab_case.end(), '_', '-');
                alias_name_map.insert({kebab_case, entry.second});
            }
            // no dash: "topk", "minp", etc.
            {
                std::string no_dash = canonical;
                no_dash.erase(std::remove(no_dash.begin(), no_dash.end(), '_'), no_dash.end());
                alias_name_map.insert({no_dash, entry.second});
            }
        }
        // misc. aliases
        alias_name_map.insert({"nucleus", COMMON_SAMPLER_TYPE_TOP_P});
        alias_name_map.insert({"temp",    COMMON_SAMPLER_TYPE_TEMPERATURE});
        alias_name_map.insert({"typ",     COMMON_SAMPLER_TYPE_TYPICAL_P});
        // include aliases + canonical names in the complete mapping
        alias_name_map.merge(canonical_name_map);
        return alias_name_map;
    }();

    std::vector<common_sampler_type> samplers;
    samplers.reserve(names.size());

    for (const auto & name : names) {
        std::string name_lower = name;
        std::transform(name_lower.begin(), name_lower.end(), name_lower.begin(), ::tolower);
        auto sampler = sampler_name_map.find(name_lower);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
            continue;
        }
        LOG_WRN("%s: unable to match sampler by name '%s'\n", __func__, name_lower.c_str());
    }

    return samplers;
}

std::vector<common_sampler_type> common_sampler_types_from_chars(const std::string & chars) {
    std::unordered_map<char, common_sampler_type> sampler_name_map = {
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_DRY),         COMMON_SAMPLER_TYPE_DRY },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_K),       COMMON_SAMPLER_TYPE_TOP_K },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TYPICAL_P),   COMMON_SAMPLER_TYPE_TYPICAL_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_P),       COMMON_SAMPLER_TYPE_TOP_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_N_SIGMA), COMMON_SAMPLER_TYPE_TOP_N_SIGMA },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_MIN_P),       COMMON_SAMPLER_TYPE_MIN_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TEMPERATURE), COMMON_SAMPLER_TYPE_TEMPERATURE },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_XTC),         COMMON_SAMPLER_TYPE_XTC },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_INFILL),      COMMON_SAMPLER_TYPE_INFILL },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_PENALTIES),   COMMON_SAMPLER_TYPE_PENALTIES },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_ADAPTIVE_P),  COMMON_SAMPLER_TYPE_ADAPTIVE_P },
    };

    std::vector<common_sampler_type> samplers;
    samplers.reserve(chars.size());

    for (const auto & c : chars) {
        const auto sampler = sampler_name_map.find(c);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
        } else {
            LOG_WRN("%s: unable to match sampler by char '%c'\n", __func__, c);
        }
    }

    return samplers;
}
