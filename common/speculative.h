#pragma once

#include "llama.h"
#include "common.h"

#include <unordered_map>

struct common_speculative;

struct common_speculative_token_dist {
    llama_tokens ids;
    std::vector<float> probs;
};

// comma separated list the provided types
std::string common_speculative_type_name_str(const std::vector<enum common_speculative_type> & types);

// comma separated list of all types
const char * common_speculative_all_types_str();

// parse user provided types
std::vector<enum common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names);

// convert string to type
enum common_speculative_type common_speculative_type_from_name(const std::string & name);

// convert type to string
std::string common_speculative_type_to_str(enum common_speculative_type type);

// SPEC-DISTS-TRUNC: truncate a draft to `cap` tokens and its per-token draft distributions with it (when aligned),
// so a capped draft keeps the rejection-sampling verify path
void common_speculative_cap_draft(llama_tokens & draft, std::vector<common_speculative_token_dist> * dists, int32_t cap);

// A zero cap preserves the configured DFlash2 width for A/B runs.
inline int32_t common_speculative_dflash_n_max(int32_t n_max, uint32_t active_slots, int32_t np4_n_max) {
    return active_slots >= 4 && np4_n_max > 0 ? std::min(n_max, np4_n_max) : n_max;
}

// return the max number of draft tokens based on the speculative parameters
int32_t common_speculative_n_max(const common_params_speculative * spec);
int32_t common_speculative_ngram_mod_width(const common_params_speculative * spec);

// SPEC-CONF.1: effective cross-slot draft budget: --spec-conf-budget if > 0, else LLAMA_SPEC_CONF_BUDGET (int >= 0),
// else 0 (off)
int32_t common_speculative_conf_budget(const common_params_speculative * spec);

// SPEC-CONF.1: rank-and-cut. probs[s] = per-token top-1 draft probabilities of eligible slot s, ids[s] its slot id.
// cum[s][j] = prod_{k<=j} clamp(probs[s][k], 0, 1); the `budget` largest entries over all slots are kept
// (ties: lower position first, then lower slot id). Returns the kept count per slot -- always a prefix, since cum is
// non-increasing along a slot. budget <= 0 -> no cut (every slot keeps its full length).
inline std::vector<size_t> common_speculative_conf_budget_cut(
        const std::vector<const std::vector<float> *> & probs, const std::vector<int32_t> & ids, int32_t budget) {
    std::vector<size_t> keep(probs.size(), 0);
    size_t total = 0;
    for (size_t s = 0; s < probs.size(); ++s) {
        keep[s] = probs[s]->size();
        total  += keep[s];
    }
    if (budget <= 0 || total <= (size_t) budget) {
        return keep;
    }
    struct entry { float cum; int32_t pos; int32_t id; size_t s; };
    std::vector<entry> all;
    all.reserve(total);
    for (size_t s = 0; s < probs.size(); ++s) {
        float cum = 1.0f;
        for (size_t j = 0; j < probs[s]->size(); ++j) {
            float p = (*probs[s])[j];
            p = p != p ? 0.0f : (p < 0.0f ? 0.0f : (p > 1.0f ? 1.0f : p)); // NaN -> 0
            cum *= p;
            all.push_back({ cum, (int32_t) j, ids[s], s });
        }
    }
    std::sort(all.begin(), all.end(), [](const entry & a, const entry & b) {
        if (a.cum != b.cum) { return a.cum > b.cum; }
        if (a.pos != b.pos) { return a.pos < b.pos; }
        return a.id < b.id;
    });
    std::fill(keep.begin(), keep.end(), 0);
    for (size_t i = 0; i < (size_t) budget; ++i) {
        keep[all[i].s]++;
    }
    return keep;
}

common_params common_base_params_to_speculative(const common_params & params);

common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq);

void common_speculative_free(common_speculative * spec);

struct common_speculative_draft_params {
    // this flag is used to chain the drafts through all the available implementations
    // after the first successful draft from an implementation, we set it
    //   to false to prevent further drafts for that sequence
    // at the end of the draft() call, all drafting flags will be reset to false
    bool drafting = false;

    // overrides individual configurations (-1 disabled)
    // can be used to constraint the max draft based on the remaining context size
    int32_t n_max = -1;

    // per-impl width: cap applied only to ngram-mod drafts (-1: not widened, use n_max)
    int32_t n_max_ngram_mod = -1;

    llama_pos   n_past;
    llama_token id_last;

    // TODO: remove in the future by keeping track of the prompt from the _begin() call and the consecutive accept calls
    const llama_tokens * prompt;

    // the generated draft from the last _draft() call
    llama_tokens * result;

    // optional sparse proposal distributions, one per draft token
    std::vector<common_speculative_token_dist> * dists = nullptr;

    // SPEC-CONF.1: optional per-token top-1 draft probability (drafter confidence), aligned with *result
    // (result_p->size() == result->size() after a successful draft; cleared when an impl cannot report it).
    // nullptr (default) -> not collected, zero overhead.
    std::vector<float> * result_p = nullptr;

    float temperature = 0.0f;
    uint32_t seed = LLAMA_DEFAULT_SEED;

    // AK-DTREE-1: when > 0 (tree columns incl. the anchor) and tree_alts is set, a drafter that supports it
    // (DFlash2, greedy) also writes up to 2 alternative root-to-leaf paths, each the same length as *result
    int32_t tree_nodes = 0;
    std::vector<llama_tokens> * tree_alts = nullptr;

    // CAFE-3: per-round chain width cap set by the adaptive controller (-1: off); chain drafters stop at it
    int32_t n_max_cafe3 = -1;
};

common_speculative_draft_params & common_speculative_get_draft_params(common_speculative * spec, llama_seq_id seq_id);

// optionally call once at the beginning of a new generation
void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt);

// process the batch and update the internal state of the speculative context
bool common_speculative_process(common_speculative * spec, const llama_batch & batch);

// true if any implementation requires target post-norm embeddings to be extracted
bool common_speculative_need_embd(common_speculative * spec);

// true if any implementation requires target nextn embeddings to be extracted
bool common_speculative_need_embd_nextn(common_speculative * spec);

// generate drafts for the sequences specified with `common_speculative_get_draft_params`
void common_speculative_draft(common_speculative * spec);

// informs the speculative context that n_accepted tokens were accepted by the target model
void common_speculative_accept(common_speculative * spec, llama_seq_id, uint16_t n_accepted);

// DS41-CONF.1: log one verify round (n_draft verified, n_accepted of them accepted) when the
// env-gated LLAMA_DSPARK_CONF_LOG is set; a no-op otherwise.
void common_speculative_log_round(common_speculative * spec, llama_seq_id seq_id, size_t n_draft, size_t n_accepted);

// (optional) get/set internal state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data);
void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data);

// print statistics about the speculative decoding
void common_speculative_print_stats(const common_speculative * spec);

struct common_speculative_deleter {
    void operator()(common_speculative * s) { common_speculative_free(s); }
};

typedef std::unique_ptr<common_speculative, common_speculative_deleter> common_speculative_ptr;

struct common_speculative_init_result {
    common_speculative_init_result(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
    ~common_speculative_init_result();

    llama_model   * model();
    llama_context * context();

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using common_speculative_init_result_ptr = std::unique_ptr<common_speculative_init_result>;

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);

// Exact longest repeated suffix; end is an inclusive position in history.
// Synchronization checks the supplied history and rebuilds after edits or truncation.
struct common_speculative_suffix_v5 {
    void reset();
    void sync(const llama_tokens & prompt, llama_token last);
    void draft(int32_t n_max, llama_tokens & result, size_t min_match = 2) const;

    size_t match_length() const { return match_len; }
    size_t match_end() const { return match_pos; }

private:
    struct state {
        size_t len = 0;
        int32_t link = -1;
        size_t end = 0;
        std::unordered_map<llama_token, int32_t> next;
    };
    void append(llama_token token);

    llama_tokens history;
    std::vector<state> states;
    int32_t tail = 0;
    size_t match_len = 0;
    size_t match_pos = 0;
};
