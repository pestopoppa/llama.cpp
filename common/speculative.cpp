#include "speculative.h"
#include "speculative-mtp.h"
#include "speculative-tree.h"
#include "speculative-cafe3.h"
#include "speculative-bifocal.h"
#include "speculative-tundra-width.h"

#include "common.h"
#include "ggml.h"
#include "ggml-c27r6-defaults.h"
#include "llama.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"

#include "../src/llama-ext.h" // staging API: llama_set_embeddings_nextn / llama_get_embeddings_nextn_ith (used by MTP)
#include "../src/llama-dflash-select.h"
#include "../src/llama-hidraft.h"
#include "dflash-tap-source.h"
#include "../src/llama-sync-plan.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <map>
#include <mutex>
#include <queue>
#include <random>

#define SPC_DBG(fmt, ...) LOG_DBG("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_TRC(fmt, ...) LOG_TRC("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_INF(fmt, ...) LOG_INF("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_WRN(fmt, ...) LOG_WRN("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_ERR(fmt, ...) LOG_ERR("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5
static constexpr uint32_t SPEC_TREE_MAX_SEQS = 32;

const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"suffix-v5",     COMMON_SPECULATIVE_TYPE_SUFFIX_V5},
    {"none",          COMMON_SPECULATIVE_TYPE_NONE},
    {"draft-simple",  COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"draft-eagle3",  COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"draft-mtp",     COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-dflash",  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"draft-dspark",  COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
    {"ngram-simple",  COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram-map-k",   COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram-map-k4v", COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram-mod",     COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram-cache",   COMMON_SPECULATIVE_TYPE_NGRAM_CACHE},
    {"draft-tree",    COMMON_SPECULATIVE_TYPE_DRAFT_TREE}
};

static std::string common_speculative_get_devices_str(const std::vector<ggml_backend_dev_t> & devices) {
    std::string result;
    for (size_t i = 0; i < devices.size(); i++) {
        if (devices[i] == nullptr) {
            continue;
        }
        if (!result.empty()) result += ", ";
        result += ggml_backend_dev_name(devices[i]);
    }
    return result.empty() ? "default" : result;
}

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

static bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const auto vocab_type_tgt = llama_vocab_type(vocab_tgt);
    SPC_DBG("vocab_type tgt: %d\n", vocab_type_tgt);

    const auto vocab_type_dft = llama_vocab_type(vocab_dft);
    SPC_DBG("vocab_type dft: %d\n", vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        SPC_WRN("draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        SPC_WRN("draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        SPC_WRN("draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            SPC_DBG("draft model vocab must closely match target model to use speculation but "
                    "target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                SPC_DBG("draft model vocab must match target model to use speculation but "
                        "token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

// DS41-CONF.1: env-gated DSpark confidence-head reliability log (default OFF).
//   LLAMA_DSPARK_CONF_LOG=<path>       append one JSON line per verify round (see dspark_conf_log_round).
//                                      Also forces the confidence head to be READ even when p_min == 0.
//   LLAMA_DSPARK_CONF_PMIN_LOG=<float> truncation threshold used WHILE logging (default 0 = never
//                                      truncate, so every position gets an unconditional label).
//                                      The --spec-draft-p-min value is ignored while logging.
// Unset => no file, no allocation, no behaviour change; the gate is a function-local static read once.
struct dspark_conf_logger {
    FILE *     fp   = nullptr;
    float      pmin = 0.0f;
    std::mutex mu;
    std::atomic<uint64_t> round{0};

    dspark_conf_logger() {
        const char * path = std::getenv("LLAMA_DSPARK_CONF_LOG");
        if (path && *path) {
            fp = std::fopen(path, "a");
            if (!fp) {
                LOG_ERR("LLAMA_DSPARK_CONF_LOG: cannot open '%s' for append; logging disabled\n", path);
            }
        }
        const char * pm = std::getenv("LLAMA_DSPARK_CONF_PMIN_LOG");
        if (fp && pm && *pm) {
            pmin = std::strtof(pm, nullptr);
        }
    }
    ~dspark_conf_logger() { if (fp) std::fclose(fp); }
};

static dspark_conf_logger & dspark_conf_log() {
    static dspark_conf_logger g;
    return g;
}

static inline bool dspark_conf_log_on() {
    static const bool on = dspark_conf_log().fp != nullptr;
    return on;
}

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_impl
struct common_speculative_impl {
    const common_speculative_type type;

    uint32_t n_seq;

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    std::vector<size_t> n_acc_tokens_per_pos; // number of tokens accepted per draft position.

    // INF-77 DS41-B13. n_acc_tokens_per_pos alone cannot give alpha: it is normalised by the
    // number of accept calls, so a block the drafter never proposed (confidence truncation,
    // p_min) is indistinguishable from one the target rejected. Measuring alpha rather than
    // assuming it needs the denominator too.
    std::vector<size_t> n_gen_tokens_per_pos;   // tokens PROPOSED at each draft position.
    std::vector<size_t> n_trunc_per_pos;        // blocks the drafter stopped AT this position.
    size_t n_bonus_tokens = 0;                  // cycles where every drafted token was accepted.
    std::vector<size_t> n_last_proposed;        // [n_seq] block length proposed in the last cycle.

    void record_trunc_at(size_t pos) {
        if (n_trunc_per_pos.size() <= pos) {
            n_trunc_per_pos.resize(pos + 1, 0);
        }
        n_trunc_per_pos[pos]++;
    }

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.

    common_speculative_impl(common_speculative_type type, uint32_t n_seq) : type(type), n_seq(n_seq) {}

    virtual ~common_speculative_impl() = default;

    virtual void begin(llama_seq_id seq_id, const llama_tokens & prompt) = 0;

    virtual bool process(const llama_batch & batch) = 0;

    virtual void draft(common_speculative_draft_params_vec & dparams) = 0;

    virtual void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) = 0;

    // DS41-CONF.1: called once per verify round with the draft width actually verified and the
    // number of draft tokens the target accepted. Default: nothing to log.
    virtual void log_round(llama_seq_id /*seq_id*/, size_t /*n_draft*/, size_t /*n_accepted*/) {}

    // (optional) serialize/restore per-seq internal state (e.g. eagle3's deferred boundary).
    virtual bool get_state(llama_seq_id /*seq_id*/, std::vector<uint8_t> & /*data*/) const { return false; }
    virtual void set_state(llama_seq_id /*seq_id*/, const std::vector<uint8_t> & /*data*/) {}

    // true if this implementation requires the target context to extract post-norm embeddings
    virtual bool need_embd() const = 0;

    // true if this implementation requires the target context to extract pre-norm embeddings
    virtual bool need_embd_nextn() const { return false; }
};

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    llama_batch batch;

    std::vector<common_sampler_ptr> smpls;

    common_speculative_impl_draft_simple(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, n_seq)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        SPC_TRC("%s", "adding speculative implementation 'draft-simple'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f\n", this->params.n_max, this->params.n_min, this->params.p_min);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = llama_batch_init(llama_n_batch(ctx_dft), 0, 1);

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers = {
                COMMON_SAMPLER_TYPE_TOP_K,
            };

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        SPC_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            SPC_ERR("%s", "the target and draft vocabs are not compatible\n");

            throw std::runtime_error("draft model vocab type must match target model to use speculation");
        }

        if (n_seq != llama_n_seq_max(ctx_dft)) {
            SPC_ERR("n_seq mismatch: %d != %d\n", n_seq, llama_n_seq_max(ctx_dft));

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }
    }

    ~common_speculative_impl_draft_simple() override {
        llama_batch_free(batch);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const llama_batch & batch) override {
        auto * ctx_dft = params.ctx_dft;

        llama_batch batch_dft = batch;
        batch_dft.logits = nullptr;

        const int ret = llama_decode(ctx_dft, batch_dft);

        if (ret != 0) {
            SPC_ERR("failed to decode draft batch, ret = %d\n", ret);

            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        common_batch_clear(batch);

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            common_batch_add(batch, dp.id_last, dp.n_past, { seq_id }, true);
        }

        int ret = llama_decode(ctx_dft, batch);
        if (ret != 0) {
            SPC_ERR("llama_decode returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            common_batch_clear(batch);

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                // OPT-170: zero string formatting unless debug logging is active
                for (int k = 0; LOG_LEVEL_DEBUG <= common_log_get_verbosity_thold() && k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);
                if (dp.result_p) { dp.result_p->push_back(cur_p->data[0].p); }

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                common_batch_add(batch, id, dp.n_past + i + 1, { seq_id }, true);
            }

            if (batch.n_tokens == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_decode(ctx_dft, batch);
            if (ret != 0) {
                SPC_ERR("llama_decode[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (auto & dp : dparams) {
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }

    bool need_embd() const override {
        return false;
    }
};


// ---------------------------------------------------------------------------
// DySpec tree speculative decoding — Phase 1a
//
// Ported from feature/tree-speculation @ 8b59e1708 and re-expressed against the
// v6 common_speculative_impl begin/process/draft/accept lifecycle (the old
// common_speculative_state / config-vector API this was written for is gone).
//
// This is an EXTERNAL-drafter implementation (uses ctx_dft), the closest analog
// being common_speculative_impl_draft_simple above.
//
// It builds a DySpec draft tree on the draft model — heap/wave frontier
// expansion keyed by cumulative log-probability, a depth-decreasing branching
// schedule, and per-node draft-KV forks via llama_memory_seq_cp — but draft()
// returns ONLY the greedy path (get_greedy_path(): the top-1 child at each
// depth). That greedy path is exactly what a linear draft would produce, so
// v6's existing LINEAR verify path consumes it unchanged and acceptance is
// never worse than linear ("guarantees >= linear"). Alternative branches are
// built to exercise/validate the tree machinery but are discarded here; using
// them requires multi-path target verification, which is Phase 1b.
//
// Draft-side seq_id budget (why this is safe with no server surgery):
//   The primary (greedy) chain stays on the sequence's OWN draft seq_id.
//   Alternative branches fork KV into SCRATCH seq_ids drawn from the range
//   [n_seq, llama_n_seq_max(ctx_dft)). Under the Phase-1a server, ctx_dft is
//   created with seq_max == n_seq (== n_parallel), so that range is EMPTY: no
//   fork happens, the tree degenerates to the greedy chain (== a linear draft),
//   which is safe and correct. When a future server enlarges the draft seq_max
//   (Phase 1b sets 9*n_parallel), the identical code branches for real.
//
// Draft-KV cleanup: like draft-simple, the sequence's own draft KV is left for
// the server to reconcile (it restores from a checkpoint / truncates right
// after common_speculative_draft()). Only the scratch seq_ids that this impl
// itself allocated are removed here.
// ---------------------------------------------------------------------------

// tree topology built during a single draft() call for one sequence.
// kept internal to this .cpp for Phase 1a (no header change).
struct common_speculative_tree {
    std::vector<int32_t>     parent;    // parent[i] = -1 for a root node
    std::vector<llama_token> tokens;    // token at each node
    std::vector<float>       log_probs; // cumulative log-probability to reach node i
    int32_t n_nodes = 0;

    // greedy path: follow the first-added (top-1 / primary) child at each depth.
    // primary children are always recorded before their siblings, so array order
    // encodes the greedy chain. returns node 0's token first, i.e. the drafted
    // tokens (id_last is NOT included), matching draft-simple's result semantics.
    llama_tokens get_greedy_path() const {
        if (n_nodes == 0) {
            return {};
        }

        llama_tokens result;
        int32_t cur = 0;
        result.push_back(tokens[cur]);

        while (true) {
            int32_t first_child = -1;
            for (int32_t i = cur + 1; i < n_nodes; ++i) {
                if (parent[i] == cur) {
                    first_child = i;
                    break;
                }
            }
            if (first_child < 0) {
                break;
            }
            result.push_back(tokens[first_child]);
            cur = first_child;
        }

        return result;
    }
};

struct common_speculative_impl_draft_tree : public common_speculative_impl {
    common_params_speculative_draft params;

    llama_batch batch;

    std::vector<common_sampler_ptr> smpls; // one primary sampler per sequence

    // DySpec fan-out schedule
    static constexpr int MAX_BRANCHES_PER_NODE = 7;
    static constexpr int WAVE_BATCH_SIZE       = 8;

    common_speculative_impl_draft_tree(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_TREE, n_seq)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        LOG_INF("%s: adding speculative implementation 'draft-tree'\n", __func__);
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%f, p_split=%f\n", __func__,
                this->params.n_max, this->params.n_min, this->params.p_min, this->params.p_split);

        batch = llama_batch_init(llama_n_batch(ctx_dft), 0, 1);

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling sparams;
            sparams.no_perf = false;
            sparams.top_k = 10;
            sparams.samplers = {
                COMMON_SAMPLER_TYPE_TOP_K,
            };

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        LOG_DBG("%s: vocab_cmpt = %d\n", __func__, vocab_cmpt);

        if (!vocab_cmpt) {
            LOG_ERR("%s: the target and draft vocabs are not compatible\n", __func__);

            throw std::runtime_error("draft model vocab type must match target model to use speculation");
        }

        // real sequences occupy [0, n_seq); tree branches fork into scratch
        // seq_ids in [n_seq, seq_max). require seq_max >= n_seq so the real slots
        // stay valid. seq_max == n_seq is fine: no scratch -> greedy chain only.
        if (llama_n_seq_max(ctx_dft) < n_seq) {
            LOG_ERR("%s: draft n_seq_max (%d) < n_seq (%d)\n", __func__, llama_n_seq_max(ctx_dft), n_seq);

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }
    }

    ~common_speculative_impl_draft_tree() override {
        llama_batch_free(batch);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const llama_batch & batch) override {
        auto * ctx_dft = params.ctx_dft;

        const int ret = llama_decode(ctx_dft, batch);

        if (ret != 0) {
            LOG_ERR("%s: failed to decode draft batch, ret = %d\n", __func__, ret);

            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto * ctx_dft = params.ctx_dft;
        auto * mem_dft = llama_get_memory(ctx_dft);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            build_tree_seq(ctx_dft, mem_dft, seq_id, dp);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }

    bool need_embd() const override {
        return false;
    }

    // build a DySpec tree for one sequence and write its greedy path to dp.result
    void build_tree_seq(
            llama_context   * ctx_dft,
            llama_memory_t    mem_dft,
            llama_seq_id      seq_id,
            common_speculative_draft_params & dp) {
        auto & result = *dp.result;
        result.clear();

        const int budget    = std::max(1, params.n_max); // max tree nodes (== max greedy length in 1a)
        const int max_depth = budget;                    // depth cap

        // scratch seq_ids for alternative branches: [n_seq, seq_max)
        const llama_seq_id scratch_base = (llama_seq_id) n_seq;
        const llama_seq_id scratch_max  = (llama_seq_id) llama_n_seq_max(ctx_dft);
        llama_seq_id next_scratch = scratch_base;

        common_sampler * root_smpl = smpls[seq_id].get();
        common_sampler_reset(root_smpl);

        // seed: decode id_last at n_past on the sequence's own draft seq
        // (the draft KV for [0, n_past) was populated by process()).
        common_batch_clear(batch);
        common_batch_add(batch, dp.id_last, dp.n_past, { seq_id }, true);
        if (llama_decode(ctx_dft, batch) != 0) {
            LOG_WRN("%s: seed llama_decode failed for seq %d\n", __func__, seq_id);
            return;
        }

        common_speculative_tree tree;

        // cloned samplers created for alternative branches; freed at the end.
        std::vector<common_sampler *> clones;

        // DySpec: fan-out decreases with depth
        auto branching_factor = [&](int depth) -> int {
            if (depth == 0) return MAX_BRANCHES_PER_NODE; // 7 at root
            if (depth <= 2) return 5;
            if (depth <= 4) return 3;
            return 2;
        };

        // max-heap frontier keyed by cumulative log-probability
        struct frontier_node {
            float            cum_log_prob;
            int32_t          node_idx;
            int32_t          depth;
            llama_seq_id     seq;
            common_sampler * smpl;

            bool operator<(const frontier_node & other) const {
                return cum_log_prob < other.cum_log_prob;
            }
        };
        std::priority_queue<frontier_node> heap;

        // sample root candidates from id_last's logits (batch index 0)
        common_sampler_fast_greedy_block(root_smpl, true); // OPT-170: tree needs full candidate probs
        common_sampler_sample(root_smpl, ctx_dft, 0, true);
        common_sampler_fast_greedy_block(root_smpl, false);
        const auto * cur_p = common_sampler_get_candidates(root_smpl, true);
        if (cur_p->size == 0) {
            return;
        }

        // seed the tree with root candidates. primary (k==0) is recorded first so
        // that array order encodes the greedy chain.
        const int n_root = std::min(branching_factor(0), (int) cur_p->size);
        for (int k = 0; k < n_root && tree.n_nodes < budget; ++k) {
            if (k == 0 && cur_p->data[0].p < params.p_min) break; // low-confidence -> no draft (== linear)
            if (k > 0  && cur_p->data[k].p < params.p_split) break;
            if (k > 0  && next_scratch >= scratch_max) break;     // no scratch -> greedy chain only

            const llama_token tok   = cur_p->data[k].id;
            const float       log_p = std::log(std::max(cur_p->data[k].p, 1e-10f));

            const int32_t node = tree.n_nodes;
            tree.parent.push_back(-1);
            tree.tokens.push_back(tok);
            tree.log_probs.push_back(log_p);
            tree.n_nodes++;

            llama_seq_id     seq;
            common_sampler * node_smpl;
            if (k == 0) {
                // primary root: keep on the real seq + the primary sampler
                seq       = seq_id;
                node_smpl = root_smpl;
                common_sampler_accept(root_smpl, tok, true);
            } else {
                // alternative root: fork the draft KV into a scratch seq + clone
                seq = next_scratch++;
                llama_memory_seq_cp(mem_dft, seq_id, seq, 0, -1);
                node_smpl = common_sampler_clone(root_smpl);
                clones.push_back(node_smpl);
                common_sampler_accept(node_smpl, tok, true);
            }

            heap.push({ log_p, node, 0, seq, node_smpl });
        }

        // wave-based expansion: pop up to WAVE_BATCH_SIZE highest-probability
        // frontier nodes, decode them in one batch, then expand their children.
        while (tree.n_nodes < budget && !heap.empty()) {
            std::vector<frontier_node> wave;
            while ((int) wave.size() < WAVE_BATCH_SIZE && !heap.empty()) {
                frontier_node fn = heap.top();
                heap.pop();
                if (fn.depth >= max_depth - 1) {
                    continue; // depth cap reached: leave as a leaf
                }
                wave.push_back(fn);
            }
            if (wave.empty()) {
                break;
            }

            // one forward pass for all wave nodes (decodes each node's own token,
            // producing the logits used to sample its children)
            common_batch_clear(batch);
            for (size_t w = 0; w < wave.size(); ++w) {
                const auto & fn = wave[w];
                common_batch_add(batch, tree.tokens[fn.node_idx], dp.n_past + fn.depth + 1, { fn.seq }, true);
            }
            if (batch.n_tokens == 0) {
                break;
            }
            if (llama_decode(ctx_dft, batch) != 0) {
                LOG_WRN("%s: wave llama_decode failed for seq %d\n", __func__, seq_id);
                break;
            }

            for (size_t w = 0; w < wave.size() && tree.n_nodes < budget; ++w) {
                frontier_node & fn = wave[w];

                common_sampler_fast_greedy_block(fn.smpl, true); // OPT-170: tree needs full candidate probs
                common_sampler_sample(fn.smpl, ctx_dft, (int) w, true);
                common_sampler_fast_greedy_block(fn.smpl, false);
                const auto * cands = common_sampler_get_candidates(fn.smpl, true);
                if (cands->size == 0) {
                    continue;
                }

                const int n_children = std::min(branching_factor(fn.depth + 1), (int) cands->size);
                for (int k = 0; k < n_children && tree.n_nodes < budget; ++k) {
                    if (k == 0 && cands->data[0].p < params.p_min) break;   // greedy stop (== linear)
                    if (k > 0  && cands->data[k].p < params.p_split) break;
                    if (k > 0  && next_scratch >= scratch_max) break;       // no scratch -> greedy chain only

                    const llama_token child_tok   = cands->data[k].id;
                    const float       child_log_p = fn.cum_log_prob + std::log(std::max(cands->data[k].p, 1e-10f));

                    const int32_t child_node = tree.n_nodes;
                    tree.parent.push_back(fn.node_idx);
                    tree.tokens.push_back(child_tok);
                    tree.log_probs.push_back(child_log_p);
                    tree.n_nodes++;

                    llama_seq_id     child_seq;
                    common_sampler * child_smpl;
                    if (k == 0) {
                        // primary child: inherit the parent's seq + sampler
                        child_seq  = fn.seq;
                        child_smpl = fn.smpl;
                        // note: sampler is top-k only, so accepting the primary token
                        // before cloning alternatives below does not perturb them.
                        common_sampler_accept(fn.smpl, child_tok, true);
                    } else {
                        // alternative child: fork the parent's KV + clone its sampler
                        child_seq = next_scratch++;
                        llama_memory_seq_cp(mem_dft, fn.seq, child_seq, 0, -1);
                        child_smpl = common_sampler_clone(fn.smpl);
                        clones.push_back(child_smpl);
                        common_sampler_accept(child_smpl, child_tok, true);
                    }

                    heap.push({ child_log_p, child_node, fn.depth + 1, child_seq, child_smpl });
                }
            }
        }

        // return the greedy path (top-1 at each depth == linear draft output)
        result = tree.get_greedy_path();
        if ((int) result.size() > budget) {
            result.resize(budget);
        }
        if ((int) result.size() < params.n_min) {
            result.clear();
        }

        LOG_DBG("%s: seq %d built tree with %d nodes, returning %zu greedy tokens\n",
                __func__, seq_id, tree.n_nodes, result.size());

        // free cloned samplers
        for (auto * s : clones) {
            common_sampler_free(s);
        }

        // remove only the scratch seq_ids we allocated; the server reconciles the
        // sequence's own draft KV right after common_speculative_draft().
        for (llama_seq_id s = scratch_base; s < next_scratch; ++s) {
            llama_memory_seq_rm(mem_dft, s, 0, -1);
        }
    }
};


// EAGLE3 speculative decoding state
//
// Input of draft decoder: (This is different compared to MTP)
//   At "pos P", the decoder takes input pair (t_{P+1}, g_P), with RoPE at P.
//     - t_{P+1} = token at sequence pos P+1 (the *next* token after P)
//     - g_P     = encoder output = projection of target's extracted hidden states at P
//
// Deferred boundary (MTP doesn't have this issue):
//   Within a single process() call with n_tokens, we can only write decoder KV for
//   training pos 0..n_tokens-2. The last training pos (n_tokens-1) needs t_{n_tokens}
//   which lies *outside* this batch — it is the token target will sample next or the first token from next ubatch.
//   So the last training pos of each process() call is *deferred* to whichever next call has
//   the missing token in hand:
//     - multi-ubatch prefill: the next process()'s first token completes the pair
//                              (handled by the per-seq "cross-ubatch bridge")
//     - single-ubatch prefill / after verify: draft()'s seed step uses "dp.id_last"
//                              (target's freshest sample) to complete the pair
//
// Per-seq carry-over state:
//   pending_g_last    [n_embd_dec]  ┐  the deferred boundary's (g, pos). Set by
//   pending_pos_last  llama_pos     ┘  process() at end of ubatch (= last row);
//                                       rebased by accept() to first-non-accepted pos.
//   verify_g          [N × n_embd_dec] snapshot of process()'s encoder output;
//   verify_pos_first  llama_pos         consumed by accept() to recover the right
//   verify_g_rows     int32_t           pending_g_last row for any n_accepted value.
//
// Performance is overall good but there is waste in verify cycle:
//   process() runs encoder + decoder on the *full* verify batch including rows for
//   rejected drafts. The KV at those positions is then dropped.
//
// TODO: Not sure if we need optimization for this waste?
// If so we may need hybrid stash:
//      in verify mode, have process() only stash features and let draft() seed run
//      encoder+decoder on n_accepted+1 rows).
struct common_speculative_impl_draft_eagle3 : public common_speculative_impl {
    common_params_speculative_draft params;
    llama_batch batch;

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;       // draft hidden size
    int32_t n_embd_enc = 0;       // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;       // target model hidden size

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // [per-seq] deferred boundary state
    std::vector<std::vector<float>> pending_g_last;
    std::vector<llama_pos>          pending_pos_last;

    // [per-seq] snapshot of the most recent process()'s encoder output
    std::vector<std::vector<float>> verify_g;         // [n_seq][n_rows * n_embd_dec]
    std::vector<llama_pos>          verify_pos_first; // [n_seq] — pos of verify_g[seq][0]
    std::vector<int32_t>            verify_g_rows;    // [n_seq] — number of rows

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;
    std::vector<float> g_embd_buf;
    std::vector<llama_token> batch_tokens;

    common_speculative_impl_draft_eagle3(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, n_seq)
        , params(params.draft)
    {
        SPC_TRC("%s", "adding speculative implementation 'draft-eagle3'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f, backend_sampling=%d\n", params.draft.n_max, params.draft.n_min, params.draft.p_min, (int) params.draft.backend_sampling);

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "EAGLE3 requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n != 3) {
            throw std::runtime_error("draft model is not eagle3 (expected 3 extract layers, got " +
                                     std::to_string(target_layer_ids_n) + ")");
        }

        n_embd_tgt = llama_model_n_embd(model_tgt);
        n_embd_dec = llama_model_n_embd(model_dft);
        n_embd_enc = (int32_t) target_layer_ids_n * n_embd_tgt;

        const int32_t n_b = (int32_t) llama_n_batch(ctx_dft);
        batch = llama_batch_init(/*n_tokens=*/ n_b, /*embd=*/ n_embd_dec, /*n_seq_max=*/ 1);
        // llama_batch_init allocates only one of token/embd; eagle3 decoder needs both.
        batch_tokens.resize(n_b);
        batch.token = batch_tokens.data();

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' input embeddings
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }

        // turn on extraction of the draft model's pre-norm hidden state
        // (used both for the encoder output g_embd and the decoder pre-norm output).
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        pending_g_last.assign(n_seq, std::vector<float>(n_embd_dec, 0.0f));
        pending_pos_last.assign(n_seq, -1);

        verify_g.assign(n_seq, std::vector<float>());
        verify_pos_first.assign(n_seq, -1);
        verify_g_rows.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_eagle3() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();

        batch.token = nullptr;
        llama_batch_free(batch);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        // expected state after prefill: ctx_dft has pos 0..N-2 (last position is deferred to
        // draft()'s seed step). Warn only if more than one position is missing.
        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (pos_max < N - 2) {
            SPC_WRN("ctx_dft pos_max=%d < N-2=%d — process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 2);
        }
    }

    bool process(const llama_batch & batch_in) override {
        if (batch_in.n_tokens <= 0) {
            return true;
        }

        if (batch_in.token == nullptr || batch_in.embd != nullptr) {
            return true;
        }

        const int32_t n_tokens = batch_in.n_tokens;

        // i_batch_beg[seq] / i_batch_end[seq]: inclusive batch indices of this seq's
        // first/last token in batch_in. Assumes per-seq tokens are contiguous within
        // the ubatch (server's default ordering).
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int k = 0; k < n_tokens; ++k) {
            GGML_ASSERT(batch_in.n_seq_id[k] == 1);
            const llama_seq_id seq_id = batch_in.seq_id[k][0];
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // Interleave each extract_layer's hidden state into a contiguous buffer of
        // shape [n_tokens, target_layer_ids_n * n_embd_tgt]. Then run EAGLE3 encoder
        // to get one g_embd row per token.
        features_buf.resize((size_t) n_tokens * n_embd_enc, 0.0f);

        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
            if (!layer) {
                GGML_ABORT("EAGLE3: target layer %d input not extracted.", target_layer_ids[k]);
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                float * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                const float * src = layer + (size_t) i * n_embd_tgt;
                std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
            }
        }

        g_embd_buf.resize((size_t) n_tokens * n_embd_dec);

        // llama_encode() requires the full encoder batch to fit in n_ubatch.
        // Allow batch > ubatch: eagle3's per-token encoder can be chunked safely.
        const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t i = 0; i < n_tokens; i += n_ubatch_dft) {
            const int32_t n_chunk = std::min(n_ubatch_dft, n_tokens - i);

            llama_batch enc_batch = {
                /*.n_tokens =*/ n_chunk,
                /*.token    =*/ nullptr,
                /*.embd     =*/ features_buf.data() + (size_t) i * n_embd_enc,
                /*.pos      =*/ nullptr,
                /*.n_seq_id =*/ nullptr,
                /*.seq_id   =*/ nullptr,
                /*.logits   =*/ nullptr,
                /*.parent   =*/ nullptr,
            };
            const int32_t rc = llama_encode(ctx_dft, enc_batch);
            if (rc != 0) {
                SPC_ERR("llama_encode(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        rc, (int) n_chunk, (int) i);
                return false;
            }

            // g_embd has shape [n_chunk, n_embd_dec] in ctx_dft's pre-norm embeddings buffer.
            const float * g_embd_chunk = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(g_embd_chunk && "EAGLE3 encoder produced no output.");
            std::memcpy(g_embd_buf.data() + (size_t) i * n_embd_dec,
                        g_embd_chunk,
                        (size_t) n_chunk * n_embd_dec * sizeof(float));
        }

        const float * g_embd = g_embd_buf.data();

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // EAGLE3 decoder input convention: at memory pos P the input pair is
        // (token[P+1], g_embd[P]). This shifts the token index "left by one" relative to g_embd.
        //
        // Per seq, in order:
        //   (a) cross-ubatch bridge — when applicable, write the previously-deferred
        //       pos using this ubatch's first token + pending_g_last.
        //   (b) main write loop — for k in [beg, end-1], write (token[k+1], g_embd[k])
        //       at pos[k]. The last training pos (k=end) is left unwritten = new
        //       deferred boundary, completed by the next process() or draft() call.
        //   (c) refresh deferred state — stash this ubatch's full g_embd into verify_g,
        //       update pending_g_last / pending_pos_last to the last row.
        common_batch_clear(batch);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_batch_beg[seq_id];
            const int32_t end = i_batch_end[seq_id];
            if (beg < 0 || end < 0) {
                continue;
            }

            // cross-ubatch bridge — complete the prior ubatch's deferred boundary.
            // Fires iff all three preconditions hold:
            //   1) pending_pos_last >= 0
            //   2) pending_pos_last + 1 == pos[beg]
            //   3) pending_pos_last > dft_pos_max // TODO: is this check needed?
            const llama_pos pending_pos = pending_pos_last[seq_id];
            if (pending_pos >= 0 && pending_pos + 1 == batch_in.pos[beg]) {
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (pending_pos > dft_pos_max) {
                    common_batch_add(batch, batch_in.token[beg], pending_pos, { seq_id }, /*logits=*/ false);
                    std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd_dec,
                                pending_g_last[seq_id].data(), row_bytes);
                }
            }

            for (int32_t k = beg; k < end; ++k) {
                common_batch_add(batch, batch_in.token[k + 1], batch_in.pos[k], { seq_id }, /*logits=*/ false);
                std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd_dec,
                            g_embd + (size_t) k * n_embd_dec, row_bytes);
            }

            // refresh deferred state
            const int32_t n_rows = end - beg + 1;
            verify_pos_first[seq_id] = batch_in.pos[beg];
            pending_pos_last[seq_id] = batch_in.pos[end];
            verify_g_rows[seq_id]    = n_rows;
            verify_g[seq_id].resize((size_t) n_rows * n_embd_dec, 0.0f);
            std::memcpy(verify_g[seq_id].data(),       g_embd + (size_t) beg * n_embd_dec, row_bytes * n_rows);
            std::memcpy(pending_g_last[seq_id].data(), g_embd + (size_t) end * n_embd_dec, row_bytes);
        }

        if (batch.n_tokens > 0) {
            const int32_t rc = llama_decode(ctx_dft, batch);
            if (rc != 0) {
                SPC_ERR("llama_decode(ctx_dft) failed rc=%d (n_tokens=%d, ubatch_pos[0]=%d)\n",
                        rc, (int) batch.n_tokens, (int) batch_in.pos[0]);
                return false;
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        common_batch_clear(batch);

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // Complete the deferred boundary pair (dp.id_last, pending_g_last) at memory
        // pos pending_pos_last. dp.id_last is target's freshest sample (= corrected
        // token after verify, or first generated token after prefill), matching the
        // EAGLE3 input convention (token[P+1], g_embd[P]) at pos P.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }
            if (pending_pos_last[seq_id] < 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pending_pos_last[seq_id], -1);

            common_batch_add(batch, dp.id_last, pending_pos_last[seq_id], { seq_id }, true);
            std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd_dec,
                        pending_g_last[seq_id].data(),
                        row_bytes);
        }

        if (batch.n_tokens == 0) {
            return;
        }

        int ret = llama_decode(ctx_dft, batch);
        if (ret != 0) {
            SPC_ERR("llama_decode returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            common_batch_clear(batch);

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                // pre-norm hidden state of this position becomes g_embd for the next step
                const float * prenorm = llama_get_embeddings_nextn_ith(ctx_dft, i_batch);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                // OPT-170: zero string formatting unless debug logging is active
                for (int k = 0; LOG_LEVEL_DEBUG <= common_log_get_verbosity_thold() && k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                // (configurable via --spec-draft-p-min, set to 0.0 to disable early-stop)
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);
                if (dp.result_p) { dp.result_p->push_back(cur_p->data[0].p); }

                if (params.n_max <= (int) result.size() ||
                        (dp.n_max_cafe3 > 0 && dp.n_max_cafe3 <= (int) result.size())) { // CAFE-3 cap (off: -1)
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                common_batch_add(batch, id, pending_pos_last[seq_id] + (i + 1), { seq_id }, true);
                std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd_dec, prenorm, row_bytes);
            }

            if (batch.n_tokens == 0) {
                break;
            }

            ret = llama_decode(ctx_dft, batch);
            if (ret != 0) {
                SPC_ERR("llama_decode[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_g_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_g = std::min<int32_t>(n_accepted, n_rows - 1);
        pending_pos_last[seq_id] = verify_pos_first[seq_id] + i_g;
        std::memcpy(pending_g_last[seq_id].data(),
                    verify_g[seq_id].data() + (size_t) i_g * n_embd_dec,
                    (size_t) n_embd_dec * sizeof(float));
    }

    // we only need to stash the deferred boundary's g_embd row for recurrent/hybrid targets:
    // their single-position checkpoints drop it on restore
    bool need_boundary_stash() const {
        const llama_model * model_tgt = llama_get_model(params.ctx_tgt);
        return llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (!need_boundary_stash()) {
            return false;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || pending_pos_last[seq_id] < 0) {
            return false;
        }

        const llama_pos          pos = pending_pos_last[seq_id];
        const std::vector<float> & g = pending_g_last[seq_id];

        data.resize(sizeof(llama_pos) + g.size() * sizeof(float));
        std::memcpy(data.data(),                     &pos,     sizeof(llama_pos));
        std::memcpy(data.data() + sizeof(llama_pos), g.data(), g.size() * sizeof(float));
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!need_boundary_stash()) {
            return;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (data.size() != sizeof(llama_pos) + (size_t) n_embd_dec * sizeof(float)) {
            return;
        }

        llama_pos pos = -1;
        std::memcpy(&pos, data.data(), sizeof(llama_pos));

        pending_pos_last[seq_id] = pos;
        pending_g_last[seq_id].resize(n_embd_dec);
        std::memcpy(pending_g_last[seq_id].data(), data.data() + sizeof(llama_pos), (size_t) n_embd_dec * sizeof(float));
    }

    bool need_embd() const override {
        return false;
    }
};

// INK2-V3 / INK2-DSPARK-BATCH-DEFAULT-OFF: batched multi-slot Inkling-2 DSpark process() control (LLAMA_DSPARK_BATCH_SLOTS):
//   0 (default OFF): serial per-slot process() & inherited ctx_dft kv_unified (live MI210 INK2-MI210-V3-96104D4FF-300TPS.json
//                    proved mode=1 regressed -26.8% agg vs mode=0: 82.73 vs 113.05 t/s and altered greedy SHAs at np=4)
//   1 (opt-in):      experimental batched multi-slot process() + unified KV on ctx_dft when n_seq_max > 1
//   2 (opt-in):      experimental batched multi-slot process() keeping inherited ctx_dft kv_unified (peel-batching)
static int ink2_dspark_batch_slots_mode() {
    return ggml_c27r6_default_llama_dspark_batch_slots(getenv("LLAMA_DSPARK_BATCH_SLOTS"));
}

static bool ink2_dspark_dev_argmax_enabled() {
    const char * e = getenv("LLAMA_DSPARK_DEV_ARGMAX");
    return e == nullptr || e[0] == '\0' || std::atoi(e) != 0;
}

static const char * k_ink2_dspark_v3_batch_marker =
    "common-speculative: INK2-DSPARK-V3 INK2-DSPARK-BATCH-DEFAULT-OFF (LLAMA_DSPARK_BATCH_SLOTS default=0, LLAMA_DSPARK_DEV_ARGMAX default=1)";

// DFlash: block-diffusion drafting with a draft-side KV cache injection
struct common_speculative_impl_draft_dflash : public common_speculative_impl {
    common_params_speculative_draft params;
    std::unique_ptr<common_bifocal_anchor_residual> bifocal;
    std::vector<common_bifocal_anchor_residual::slot_cache> bifocal_slots;
    bool bifocal_gpu_active = false;
    std::vector<common_tundra::Est> tundra;
    bool full_block = false;

    llama_batch batch;        // noise tokens
    llama_batch batch_inject; // target features for KV cache injection

    std::vector<common_sampler_ptr> smpls;

    int32_t n_embd_dec = 0;  // draft hidden size
    int32_t n_embd_enc = 0;  // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;  // target model hidden size
    int32_t n_layer_tgt = 0; // target model transformer block count
    bool    use_nextn_for_last_layer = true; // false on multi-stream HC targets (n_embd_out != n_embd), which export 1-stream HC mean at t_layer_inp[n_layer]

    bool use_nextn_for_target_layer(int32_t target_layer_id) const {
        return target_layer_id == n_layer_tgt && use_nextn_for_last_layer;
    }

    int32_t     block_size    = 0;
    llama_token mask_token_id = 0;

    // LiLiCorr (upstream #30506): a lattice head on a DFlash drafter. Draft blocks are always block_size
    // tokens and carry, per token, the projected target feature of the anchor position (n_past - 1),
    // kept in a per-seq ring of the last block_size + 1 projected rows.
    bool    is_lilicorr    = false;
    int32_t lilicorr_top_k = 0;
    size_t  lilicorr_rows  = 0;
    std::vector<float>       lilicorr_embd;
    std::vector<llama_pos>   lilicorr_pos;
    llama_batch              batch_lili = {}; // token+embd draft blocks (LiLiCorr only)
    std::vector<llama_token> batch_lili_tokens;

    bool    is_dflash2     = false;
    int32_t np4_n_max      = 0;
    // Q8-SERVED-DEV-INJECT-1 (LLAMA_DFLASH_DEV_INJECT=1): encoder output stays on the device; the
    // KV-inject decode reads it from ctx_dft's persistent buffer (no D2H, host copy, H2D or sync)
    bool    dev_inject     = false;
    // DeepSeek-V4.1-Flash DSpark (arch "deepseek41-dspark"). Same two-phase hand-off as DFlash --
    // llama_encode projects the concatenated target features, llama_decode writes the ring -- but
    // the projection weights are blk.0.dspark_main_proj / dspark_main_norm (model.py:1113-1114,
    // :1130) instead of fc / output_norm_enc. Used here only to make the target-width check real.
    bool    is_dspark41         = false;
    bool    is_inkling2_dspark  = false;
    bool    sample_from_anchor  = true;
    bool    has_confidence_head = true;
    // Inkling-2 DSpark Markov RNN context ring (same shape as LiLiCorr): keeps f_rnn of the last
    // block_size + 1 committed positions so partial verification rollbacks retain the anchor context.
    bool                     ink2_dev_ring = false;
    size_t                   ink2_ctx_rows = 0;
    std::vector<float>       ink2_ctx_embd;
    std::vector<llama_pos>   ink2_ctx_pos;
    llama_batch              batch_ink = {}; // token+embd draft blocks (Inkling-2 DSpark only)
    std::vector<llama_token> batch_ink_tokens;

    // DF2-SINGLE-SYNC-RING-1 / SpecFit O(K) (<1 us) lossless adaptive depth stopper (DSpark41)
    bool               specfit_enabled     = false;
    bool               specfit_cumulative  = true;
    std::vector<float> specfit_costs;
    float              specfit_d0_sunk     = 0.0f; // DS41-VERIFY-0: sunk DSpark draft cost charged to d=0
    size_t             specfit_cycles      = 0;
    size_t             specfit_early_stops = 0;
    size_t             specfit_sum_d       = 0;
    size_t             specfit_sum_max_d   = 0;
    double             specfit_conf_sum[16] = {};
    size_t             specfit_conf_cnt[16] = {};

    // DF2-SINGLE-SYNC-RING-1 sync-per-cycle witness instrumentation (LLAMA_SPEC_SYNC_STATS=1)
    bool    log_sync_stats    = false;
    int64_t dft_sync_exec_0   = 0;
    int64_t dft_sync_skip_0   = 0;
    int64_t tgt_sync_exec_0   = 0;
    int64_t tgt_sync_skip_0   = 0;
    size_t  n_process_calls   = 0;
    size_t  n_draft_cycles    = 0;
    // LLAMA_DSPARK_PROFILE=1: mean ms per phase every 32 draft cycles on stderr (default off, no timing calls)
    const bool prof_on = [] {
        const char * e = getenv("LLAMA_DSPARK_PROFILE");
        return e != nullptr && atoi(e) != 0;
    }();
    const bool dspark41_dev_argmax = [] {
        const char * e = getenv("LLAMA_DSPARK_DEV_ARGMAX");
        return e != nullptr && e[0] == '1';
    }();
    size_t  prof_cycles   = 0;
    double  prof_inject   = 0.0;
    double  prof_noise    = 0.0;
    double  prof_select   = 0.0;
    double  prof_other    = 0.0;
    double  prof_cur_noise = 0.0;
    int64_t prof_sel_t0    = 0;
    int32_t selector_top_k = 0;
    bool    selector_on_gpu = false;
    // Q8-SERVED-DEV-SELECT-1 / Q8-SERVED-IDLE-1: greedy selector chain runs on device (default auto=ON when
    // selector weights are on GPU; LLAMA_DFLASH_DEV_SELECT=0 cleanly disables for ABBA)
    const llama_dflash_dev_select_mode dev_select_mode = llama_dflash_parse_dev_select_env(getenv("LLAMA_DFLASH_DEV_SELECT"));
    // LLAMA_DFLASH_DRAFT_LOG=1: one line per draft with the drafted ids (the DEV-SELECT ON/OFF identity test)
    const bool draft_log = [] {
        const char * e = getenv("LLAMA_DFLASH_DRAFT_LOG");
        return e != nullptr && atoi(e) != 0;
    }();
    void dflash2_draft_log(const llama_tokens & result, int32_t n, const char * path) const {
        if (!draft_log) {
            return;
        }
        std::string s;
        for (int32_t i = std::max<int32_t>(0, (int32_t) result.size() - n); i < (int32_t) result.size(); ++i) {
            s += std::to_string(result[i]);
            s += ' ';
        }
        LOG_INF("dflash2_draft_ids[%s]: %s\n", path, s.c_str());
    }
    std::vector<std::mt19937> selector_rng;
    std::vector<bool> selector_reset;

    // draft-dspark: the draft carries a Markov head and uses an anchor-first block layout
    const bool is_dspark;

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;

    // DS41-CONF.1 (only touched when LLAMA_DSPARK_CONF_LOG is set): per-seq confidences of the
    // last draft, consumed by log_round() at verify time.
    struct conf_pending { std::vector<float> conf; llama_pos n_past = 0; bool valid = false; };
    std::vector<conf_pending> conf_pend;

    void log_round(llama_seq_id seq_id, size_t n_draft, size_t n_accepted) override {
        if (!is_dspark || !dspark_conf_log_on() || (size_t) seq_id >= conf_pend.size()) {
            return;
        }
        conf_pending & cp = conf_pend[seq_id];
        if (!cp.valid) {
            return; // e.g. the re-verify of a checkpoint-restored partial draft: not a fresh round
        }
        cp.valid = false;

        const size_t k = std::min(n_draft, cp.conf.size());
        if (k == 0) {
            return;
        }
        const size_t n_acc = std::min(n_accepted, k);
        const size_t n_eval = std::min(n_acc + 1, k); // up to and including the first rejection

        auto & lg = dspark_conf_log();
        std::string line;
        line.reserve(160 + k * 40);
        char buf[256];
        const uint64_t rnd = lg.round.fetch_add(1);
        std::snprintf(buf, sizeof buf, "{\"round\":%" PRIu64 ",\"slot\":%d,\"n_past\":%d,\"block\":%zu,\"conf\":[",
                rnd, (int) seq_id, (int) cp.n_past, k);
        line += buf;
        for (size_t i = 0; i < k; ++i) {
            std::snprintf(buf, sizeof buf, i ? ",%.9g" : "%.9g", (double) cp.conf[i]);
            line += buf;
        }
        line += "],\"cum\":[";
        double cum = 1.0;
        for (size_t i = 0; i < k; ++i) {
            cum *= (double) cp.conf[i];
            std::snprintf(buf, sizeof buf, i ? ",%.9g" : "%.9g", cum);
            line += buf;
        }
        line += "],\"accepted\":[";
        for (size_t i = 0; i < k; ++i) { line += i ? (i < n_acc ? ",1" : ",0") : (0 < n_acc ? "1" : "0"); }
        line += "],\"evaluated\":[";
        for (size_t i = 0; i < k; ++i) { line += i ? (i < n_eval ? ",1" : ",0") : "1"; }
        std::snprintf(buf, sizeof buf, "],\"n_accepted\":%zu}\n", n_acc);
        line += buf;

        std::lock_guard<std::mutex> lock(lg.mu);
        std::fwrite(line.data(), 1, line.size(), lg.fp);
        std::fflush(lg.fp);
    }

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq,
            common_speculative_type type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)
        : common_speculative_impl(type, n_seq)
        , params(params.draft)
        , is_dspark(type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "DFlash requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n == 0) {
            throw std::runtime_error("DFlash model has no target_layer_ids");
        }

        n_embd_tgt    = llama_model_n_embd(model_tgt);
        n_embd_dec    = llama_model_n_embd(model_dft);
        n_layer_tgt   = llama_model_n_layer(model_tgt);

        int32_t n_embd_tgt_expected = n_embd_dec;
        char target_hidden_size_buf[32] = {};
        if (llama_model_meta_val_str(model_dft, "dflash.target_hidden_size",
                target_hidden_size_buf, sizeof(target_hidden_size_buf)) >= 0) {
            char * end = nullptr;
            const long n_embd_tgt_declared = std::strtol(target_hidden_size_buf, &end, 10);
            if (end == target_hidden_size_buf || *end != '\0' || n_embd_tgt_declared <= 0 ||
                    n_embd_tgt_declared > std::numeric_limits<int32_t>::max()) {
                throw std::runtime_error("DFlash has an invalid dflash.target_hidden_size metadata value");
            }
            n_embd_tgt_expected = (int32_t) n_embd_tgt_declared;
        } else if (const int32_t n_embd_tgt_dspark = llama_model_dspark_target_hidden_size(model_dft)) {
            // deepseek41-dspark writes no dflash.target_hidden_size. Rather than fall back to the
            // DRAFT's hidden size -- which passes here only because both happen to be 5120 on this
            // model, and would silently accept a mismatched pair on the next one -- take the width
            // the drafter's own main_proj implies: main_proj->ne[0] / len(target_layer_ids).
            n_embd_tgt_expected = n_embd_tgt_dspark;
            LOG_INF("%s: target hidden size %d derived from the drafter's main_proj\n",
                    __func__, n_embd_tgt_expected);
        } else {
            LOG_WRN(
                    "%s: missing dflash.target_hidden_size; using legacy draft hidden size %d and "
                    "requiring it to match the target model\n",
                    __func__, n_embd_tgt_expected);
        }
        if (n_embd_tgt_expected != n_embd_tgt) {
            throw std::runtime_error(
                    "DFlash expected target hidden size " + std::to_string(n_embd_tgt_expected) +
                    " does not match target model hidden size " + std::to_string(n_embd_tgt));
        }
        if (target_layer_ids_n > (uint32_t) std::numeric_limits<int32_t>::max() / n_embd_tgt) {
            throw std::runtime_error("DFlash target feature width overflows int32_t");
        }
        n_embd_enc = (int32_t) target_layer_ids_n * n_embd_tgt;

        // read the trained block size from the dflash.block_size metadata key
        block_size = 16;
        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
                block_size = std::atoi(buf);
            }
            if (llama_model_meta_val_str(model_dft, "dflash.selector_top_k", buf, sizeof(buf)) >= 0) {
                selector_top_k = std::atoi(buf);
                is_dflash2 = selector_top_k > 0;
            }
            if (!is_dflash2 && !is_dspark &&
                    llama_model_meta_val_str(model_dft, "lilicorr.candidate_topk", buf, sizeof(buf)) >= 0) {
                lilicorr_top_k = std::atoi(buf);
                is_lilicorr    = lilicorr_top_k > 0;
            }
        }
        if (!this->params.bifocal.gguf_path.empty()) {
            bifocal = std::make_unique<common_bifocal_anchor_residual>(
                    common_bifocal_anchor_residual::load_gguf(this->params.bifocal.gguf_path));
            const auto & r = *bifocal;
            if (!is_dflash2 || r.hidden != n_embd_dec || r.target_layer >= n_layer_tgt) {
                throw std::runtime_error("BIFOCAL residual is incompatible with the draft or target model");
            }
            LOG_INF("%s: dflash2-bifocal-anchor kv=%d group=%d head_dim=%d hidden=%d layer=%d weights=%.2f MiB\n",
                    __func__, r.n_kv_heads, r.group, r.head_dim, r.hidden, r.target_layer,
                    (r.k_adapter.size() + r.res_out.size()) * sizeof(float) / 1048576.0);
        }
        full_block = params.spec_draft_full_block && !is_dspark;
        if (is_dflash2 && params.spec_draft_adaptive == "tundra") {
            tundra.resize(n_seq);
        }
        if (is_dflash2) {
            const auto hidraft = llama_hidraft::config_from_env();
            if (hidraft.enabled) {
                LOG_INF("%s: - HiDraft pre-stage config: budget=%d, recent=%d, page=%d, block=%d\n",
                        __func__, hidraft.budget, hidraft.recent, hidraft.page, hidraft.block);
            }
            if (const char * env = std::getenv("LLAMA_DFLASH_NP4_NMAX")) {
                char * end = nullptr;
                const long cap = std::strtol(env, &end, 10);
                if (end != env && *end == '\0' && cap > 0) {
                    np4_n_max = (int32_t) std::min<long>(cap, std::numeric_limits<int32_t>::max());
                }
            }
        }
        // INF-77 DS41-B13. DeepSeek's tokenizer has no MASK token, so a DSpark draft GGUF
        // declares its filler explicitly (dspark_noise_token_id = 128799, model.py:131). Fall
        // back to the vocabulary's MASK for the DFlash/V4-DSpark drafters that use it.
        {
            const int32_t noise_token_id = llama_model_dspark_noise_token(model_dft);
            mask_token_id = noise_token_id >= 0
                ? (llama_token) noise_token_id
                : llama_vocab_mask(llama_model_get_vocab(model_dft));
        }

        if ((is_dspark || is_dflash2) && mask_token_id == LLAMA_TOKEN_NULL) {
            throw std::runtime_error(
                    std::string(is_dspark ? "DSpark" : "DFlash2") +
                    " draft model declares no noise/MASK token -- the draft block cannot be filled");
        }

        is_inkling2_dspark  = is_dspark && llama_model_dspark_is_inkling2(model_dft);
        sample_from_anchor  = !is_dspark || llama_model_dspark_sample_from_anchor(model_dft);
        has_confidence_head = !is_dspark || llama_model_dspark_has_confidence_head(model_dft);

        if (is_dspark && !has_confidence_head && this->params.p_min > 0.0f) {
            throw std::runtime_error("Inkling2 DSpark has no confidence head: please set --draft-p-min 0");
        }

        // The DSpark block layout is [id_last, NOISE x (B-1)]. When sample_from_anchor is true
        // (DSV4/DSV4.1), all B positions predict draft tokens; when false (Inkling-2 DSpark),
        // position 0 is the anchor and slots 1..B-1 predict at most B-1 draft tokens.
        {
            const int32_t bs = llama_model_dspark_block_size(model_dft);
            if (is_dspark && bs > 0) {
                block_size = bs;
            }
        }

        LOG_INF("%s: adding speculative implementation '%s'\n", __func__, common_speculative_type_to_str(type).c_str());
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%.2f\n", __func__, this->params.n_max, this->params.n_min, this->params.p_min);
        LOG_INF("%s: - block_size=%d, mask_token_id=%d, n_extract=%u, sample_from_anchor=%s\n",
                __func__, block_size, mask_token_id, target_layer_ids_n, sample_from_anchor ? "true" : "false");

        const int32_t n_draft_max = (is_dspark && sample_from_anchor) ? block_size : block_size - 1;
        if (this->params.n_max > n_draft_max || this->params.n_min > n_draft_max) {
            LOG_WRN("%s: requested draft size (n_max=%d, n_min=%d) exceeds the trained block size %d -- clamping to %d\n",
                    __func__, this->params.n_max, this->params.n_min, block_size, n_draft_max);
            this->params.n_max = std::min(this->params.n_max, n_draft_max);
            this->params.n_min = std::min(this->params.n_min, n_draft_max);
        }

        batch        = llama_batch_init(llama_n_batch(ctx_dft), 0, n_seq);
        is_dspark41  = is_dspark && llama_model_dspark_is_v41(model_dft);
        batch_inject = llama_batch_init(llama_n_batch(ctx_dft), is_inkling2_dspark ? n_embd_enc : n_embd_dec, n_seq);

        if (is_inkling2_dspark) {
            if (block_size < 2 || n_embd_tgt != n_embd_dec ||
                    target_layer_ids[target_layer_ids_n - 1] != n_layer_tgt) {
                throw std::runtime_error("Inkling2 DSpark target hidden size or final target layer does not match target model");
            }
            if ((int64_t) block_size * n_seq > (int64_t) llama_n_batch(ctx_dft) ||
                    (int64_t) block_size > (int64_t) llama_n_ubatch(ctx_dft)) {
                throw std::runtime_error("Inkling2 DSpark draft blocks exceed draft n_batch or n_ubatch");
            }
            ink2_ctx_rows = (size_t) block_size + 1;
            ink2_ctx_pos.assign((size_t) n_seq * ink2_ctx_rows, -1);

            if (llama_ink2_dev_ring_from_env() && ink2_dspark_batch_slots_mode() == 0) {
                ink2_dev_ring = llama_set_ink2_dev_ring(ctx_dft, true, (uint32_t) ink2_ctx_rows);
            }
            if (!ink2_dev_ring) {
                ink2_ctx_embd.assign((size_t) n_seq * ink2_ctx_rows * (size_t) n_embd_dec, 0.0f);
            }

            const int32_t n_b = (int32_t) llama_n_batch(ctx_dft);
            batch_ink = llama_batch_init(n_b, ink2_dev_ring ? 0 : n_embd_dec, n_seq);
            if (!ink2_dev_ring) {
                batch_ink_tokens.resize(n_b);
                batch_ink.token = batch_ink_tokens.data();
            }

            LOG_INF("%s: - Inkling2 DSpark Markov RNN head: block=%d, n_draft_max=%d, ctx_rows=%zu, dev_ring=%d\n",
                    __func__, block_size, n_draft_max, ink2_ctx_rows, (int) ink2_dev_ring);
        }

        // DF2-SINGLE-SYNC-RING-1 SWA safety assert: drafter per-seq KV ring capacity must hold
        // at least n_swa + block_size so draft-block KV cells never evict live SWA context cells.
        {
            const uint32_t n_swa_dft = (uint32_t) std::max<int32_t>(0, llama_model_n_swa(model_dft));
            const uint64_t ring_cap  = llama_n_ctx_seq(ctx_dft);
            GGML_ASSERT(llama_dflash_swa_ring_cap_ok(ring_cap, n_swa_dft, block_size) &&
                    "DF2-SINGLE-SYNC-RING-1: drafter SWA ring_cap must be >= n_swa + block_size");
            if (n_swa_dft > 0) {
                LOG_INF("%s: - SWA ring safety assert PASS: ring_cap=%llu >= n_swa(%u) + block_size(%d)\n",
                        __func__, (unsigned long long) ring_cap, n_swa_dft, block_size);
            }
        }

        // DF2-SINGLE-SYNC-RING-1 / SpecFit O(K) (<1 us) lossless adaptive depth stopper (DSpark).
        if (is_dspark && has_confidence_head) {
            const char * env_sf = getenv("LLAMA_DSPARK_SPECFIT");
            if (env_sf != nullptr && env_sf[0] != '\0') {
                specfit_enabled = std::atoi(env_sf) != 0;
            }
            const char * env_cum = getenv("LLAMA_DSPARK_SPECFIT_CUM");
            if (env_cum != nullptr && env_cum[0] != '\0') {
                specfit_cumulative = std::atoi(env_cum) != 0;
            }
            // DS41-VERIFY-0-SPECFIT-AUDIT-1: fail-closed, depth-keyed cost table. The built-in default is
            // used ONLY when the env var is unset/empty; a set-but-malformed or short table aborts
            // instead of silently falling back or truncating the reachable depth.
            const char * env_costs = getenv("LLAMA_DSPARK_SPECFIT_COSTS");
            const bool   costs_set = env_costs != nullptr && env_costs[0] != '\0';
            specfit_costs = llama_specfit_parse_costs(env_costs);
            if (!costs_set) {
                // Default calibrated relative verify+draft step costs for hybrid -ncmoe 37 DS41+DSpark
                // (d = 0..8; d=0 is 1-token verify, d=k is (1+k)-token verify + DSpark draft).
                specfit_costs = { 1.00f, 1.38f, 1.72f, 2.04f, 2.34f, 2.63f, 2.91f, 3.18f, 3.45f };
            }
            // d=0 sunk DSpark draft latency: the draft forward (llama_decode(ctx_dft, batch) in draft())
            // runs BEFORE confidences exist, so stopping at d=0 does not refund it. Unset -> charge the
            // conservative upper bound c1 - c0 (whole d=1 increment attributed to the draft).
            const int32_t sf_kmax = std::min<int32_t>(this->params.n_max, 16);
            const float   d0_fallback = specfit_costs.size() >= 2 && std::isfinite(specfit_costs[0]) && std::isfinite(specfit_costs[1])
                    ? std::max(0.0f, specfit_costs[1] - specfit_costs[0]) : 0.0f;
            specfit_d0_sunk = llama_specfit_parse_d0_sunk(getenv("LLAMA_DSPARK_SPECFIT_D0_SUNK"), d0_fallback);
            if (specfit_enabled && !llama_specfit_costs_valid(specfit_costs.data(), (int32_t) specfit_costs.size(),
                                                              sf_kmax, specfit_d0_sunk)) {
                LOG_ERR("%s: SpecFit cost table invalid for n_max=%d: need finite > 0 costs for EVERY depth d=0..%d "
                        "(got %zu slots from LLAMA_DSPARK_SPECFIT_COSTS='%s', d0_sunk=%f); use depth-keyed '0:c0,1:c1,...,%d:c%d'\n",
                        __func__, sf_kmax, sf_kmax, specfit_costs.size(), costs_set ? env_costs : "<default>",
                        (double) specfit_d0_sunk, sf_kmax, sf_kmax);
                GGML_ABORT("DS41-VERIFY-0: SpecFit cost table rejected (fail-closed)");
            }
            if (specfit_enabled) {
                std::string costs_str;
                for (int32_t d = 0; d <= sf_kmax; ++d) {
                    char buf[32];
                    snprintf(buf, sizeof(buf), "%s%d:%.3f", d ? "," : "", d, (double) specfit_costs[d]);
                    costs_str += buf;
                }
                LOG_INF("%s: - SpecFit O(K) adaptive depth stopper ENABLED (cum=%d, K=%d, costs={%s}, d0_sunk_draft=%.3f)\n",
                        __func__, (int) specfit_cumulative, sf_kmax, costs_str.c_str(), (double) specfit_d0_sunk);
            }
        }

        {
            const char * env_stats = getenv("LLAMA_SPEC_SYNC_STATS");
            log_sync_stats = env_stats != nullptr && env_stats[0] != '\0' && std::atoi(env_stats) != 0;
            llama_sync_stats(ctx_dft, &dft_sync_exec_0, &dft_sync_skip_0);
            llama_sync_stats(ctx_tgt, &tgt_sync_exec_0, &tgt_sync_skip_0);
        }

        if (is_lilicorr) {
            if (block_size < 2 || (int64_t) lilicorr_top_k * (lilicorr_top_k + 1) > n_embd_dec) {
                throw std::runtime_error("LiLiCorr drafter has an invalid block_size / candidate_topk");
            }
            if ((int64_t) block_size * n_seq > (int64_t) llama_n_batch(ctx_dft)) {
                throw std::runtime_error("LiLiCorr draft blocks (block_size x n_seq) exceed the draft n_batch");
            }
            lilicorr_rows = (size_t) block_size + 1;
            lilicorr_embd.assign((size_t) n_seq * lilicorr_rows * (size_t) n_embd_dec, 0.0f);
            lilicorr_pos.assign((size_t) n_seq * lilicorr_rows, -1);

            // llama_batch_init allocates only one of token/embd; the LiLiCorr block needs both
            const int32_t n_b = (int32_t) llama_n_batch(ctx_dft);
            batch_lili = llama_batch_init(n_b, n_embd_dec, n_seq);
            batch_lili_tokens.resize(n_b);
            batch_lili.token = batch_lili_tokens.data();

            LOG_INF("%s: - LiLiCorr lattice head: candidate_topk=%d, draft block=%d tokens\n",
                    __func__, lilicorr_top_k, block_size);
        }

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            if (is_inkling2_dspark) {
                // Inkling2 DSpark uses greedy first-maximum tie-breaking matching the in-graph RNN chain.
                sparams.temp     = 0.0f;
                sparams.samplers = { COMMON_SAMPLER_TYPE_TEMPERATURE };
            } else {
                sparams.top_k    = is_dflash2 ? selector_top_k : 10;
                sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            }
            s.reset(common_sampler_init(model_dft, sparams));
        }

        selector_rng.resize(n_seq);
        selector_reset.assign(n_seq, true);

        if (is_dspark && has_confidence_head && dspark_conf_log_on()) {
            conf_pend.resize(n_seq);
            LOG_INF("%s: LLAMA_DSPARK_CONF_LOG active: confidence head always read, truncation threshold %g (p_min=%g ignored)\n",
                    __func__, (double) dspark_conf_log().pmin, (double) this->params.p_min);
        }

        // GGUF stores HF hidden-state indices: an index below n_layer is the
        // input to that block, while n_layer is the final block output.
        // Multi-stream HC targets (deepseek4, deepseek41, qwen4exp) export full
        // hc*n_embd streams in t_h_nextn (n_embd_out != n_embd) and write the
        // 1-stream HC mean [n_embd, nt] to t_layer_inp[n_layer] (C26-ABI-BUG-3).
        use_nextn_for_last_layer = (llama_model_n_embd_out(model_tgt) == n_embd_tgt);

        char tap_gguf[64] = {0};
        const char * tap_keys[] = {
            COMMON_DFLASH_TAP_SOURCE_KEY,
            COMMON_DFLASH_TAP_SOURCE_KEY_GUFO,
            COMMON_DFLASH_TAP_SOURCE_KEY_LEGACY,
        };
        for (const char * k : tap_keys) {
            if (llama_model_meta_val_str(model_dft, k, tap_gguf, sizeof(tap_gguf)) > 0 && tap_gguf[0]) {
                break;
            }
            tap_gguf[0] = 0;
        }
        const bool tap_attn_mix = common_dflash_tap_attn_mix(
                params.draft.dflash_tap_source.c_str(), getenv("LLAMA_DFLASH_TAP_SOURCE"), tap_gguf);
        if (!llama_set_layer_inp_attn_mix(ctx_tgt, tap_attn_mix)) {
            throw std::runtime_error("DFlash tap source attn_mix is not supported by this target architecture");
        }
        LOG_INF("%s: - tap_source=%s\n", __func__, tap_attn_mix ? "attn_mix" : "mean");

        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const int32_t target_layer_id = target_layer_ids[k];
            if (tap_attn_mix && target_layer_id == n_layer_tgt) {
                // there is no attention mix after the last block
                throw std::runtime_error("DFlash tap source attn_mix is undefined at target layer n_layer");
            }
            if (target_layer_id <= 0 || target_layer_id > n_layer_tgt) {
                throw std::runtime_error(
                        "DFlash target layer " + std::to_string(target_layer_id) +
                        " is outside [1, " + std::to_string(n_layer_tgt) + "]");
            }
            if (use_nextn_for_target_layer(target_layer_id)) {
                llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
            } else {
                llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_id, true);
            }
        }

        // DFlash2, LiLiCorr, and Inkling2 DSpark read full unmasked rows from h_nextn
        // (Inkling2 DSpark emits f_rnn on logits=false injection batches).
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ !is_dflash2 && !is_lilicorr && !is_inkling2_dspark);

        selector_on_gpu = llama_model_dflash_selector_on_gpu(model_dft);

        {
            const char * env_inject       = getenv("LLAMA_DFLASH_DEV_INJECT");
            const char * env_inject_multi = getenv("LLAMA_DFLASH_DEV_INJECT_MULTI");
            const auto   inject_mode      = llama_dflash_parse_dev_inject_env(env_inject);
            const bool   inject_multi     = llama_dflash_parse_dev_inject_multi_env(env_inject_multi);
            if (llama_dflash_should_dev_inject(
                    inject_mode, inject_multi, selector_on_gpu,
                    is_dflash2, is_lilicorr, is_dspark, is_dspark41, n_seq)) {
                dev_inject = llama_set_dflash_dev_inject(ctx_dft, true);
            }
            if (is_dflash2 || is_dspark41 || (env_inject && env_inject[0] != '\0')) {
                LOG_INF("%s: DFlash dev_inject=%d dev_select_mode=%d (selector_on_gpu=%d dflash2=%d dspark41=%d np=%u inject_multi=%d kv_unified=%d)\n",
                        __func__, (int) dev_inject, (int) dev_select_mode, (int) selector_on_gpu,
                        (int) is_dflash2, (int) is_dspark41, n_seq, (int) inject_multi,
                        (int) llama_get_kv_unified(ctx_dft));
            }
        }

        // Generic DFlash uses a non-causal noise block; Laguna is trained causal.
        bool causal = false;
        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.decoder_arch", buf, sizeof(buf)) >= 0) {
                causal = strcmp(buf, "laguna") == 0;
            }
        }
        llama_set_causal_attn(ctx_dft, causal);
        if (bifocal) {
            const auto & r = *bifocal;
            const auto gpu_cfg = r.gpu_config(n_seq);
            bifocal_gpu_active = llama_bifocal_gpu_attach(ctx_tgt, ctx_dft, r.target_layer, &gpu_cfg);
            if (!bifocal_gpu_active) {
                bifocal_slots.resize(n_seq);
                if (!llama_bifocal_capture(ctx_tgt, r.target_layer, 2u * r.refresh_stride,
                        r.n_kv_heads * r.group, r.n_kv_heads, r.head_dim)) {
                    throw std::runtime_error("BIFOCAL target attention geometry mismatch");
                }
            }
            LOG_INF("%s: BIFOCAL v%d %s (layer=%d, near=%d, far=%d, stride=%d)\n", __func__, r.version,
                    bifocal_gpu_active ? "GPU-resident" : "CPU fallback", r.target_layer,
                    r.near_window, r.far_slots, r.refresh_stride);
        }
    }

    ~common_speculative_impl_draft_dflash() override {
        if (bifocal_gpu_active) {
            llama_bifocal_gpu_detach(params.ctx_tgt, params.ctx_dft);
        } else if (bifocal) {
            llama_bifocal_capture(params.ctx_tgt, -1, 0, 0, 0, 0);
            llama_set_dflash_bifocal_residual(params.ctx_dft, nullptr, 0, 0);
        }
        if (log_sync_stats && params.ctx_dft && params.ctx_tgt) {
            int64_t dft_exec = 0, dft_skip = 0, tgt_exec = 0, tgt_skip = 0;
            llama_sync_stats(params.ctx_dft, &dft_exec, &dft_skip);
            llama_sync_stats(params.ctx_tgt, &tgt_exec, &tgt_skip);
            const int64_t d_dft_exec = dft_exec - dft_sync_exec_0;
            const int64_t d_dft_skip = dft_skip - dft_sync_skip_0;
            const int64_t d_tgt_exec = tgt_exec - tgt_sync_exec_0;
            const int64_t d_tgt_skip = tgt_skip - tgt_sync_skip_0;
            const double dft_per_cyc = n_draft_cycles > 0 ? (double) d_dft_exec / (double) n_draft_cycles : 0.0;
            const double tgt_per_cyc = n_draft_cycles > 0 ? (double) d_tgt_exec / (double) n_draft_cycles : 0.0;
            const double sf_avg_d    = specfit_cycles > 0 ? (double) specfit_sum_d / (double) specfit_cycles : 0.0;
            const double sf_avg_max  = specfit_cycles > 0 ? (double) specfit_sum_max_d / (double) specfit_cycles : 0.0;
            const double sf_es_pct   = specfit_cycles > 0 ? 100.0 * (double) specfit_early_stops / (double) specfit_cycles : 0.0;
            LOG_INF("%s: DF2-SINGLE-SYNC-RING-1 stats: cycles=%zu process=%zu "
                    "ctx_dft_sync_exec=%" PRId64 " ctx_dft_sync_skip=%" PRId64 " dft_syncs_per_cycle=%.4f "
                    "ctx_tgt_sync_exec=%" PRId64 " ctx_tgt_sync_skip=%" PRId64 " tgt_syncs_per_cycle=%.4f "
                    "dev_inject=%d ink2_dev_ring=%d specfit=%d specfit_avg_d=%.2f/%.2f specfit_early_stop=%.1f%%\n",
                    __func__, n_draft_cycles, n_process_calls,
                    d_dft_exec, d_dft_skip, dft_per_cyc,
                    d_tgt_exec, d_tgt_skip, tgt_per_cyc,
                    (int) dev_inject, (int) ink2_dev_ring, (int) specfit_enabled,
                    sf_avg_d, sf_avg_max, sf_es_pct);
            if (specfit_cycles > 0) {
                std::string conf_str;
                for (int i = 0; i < 16; ++i) {
                    if (specfit_conf_cnt[i] == 0) {
                        break;
                    }
                    char buf[64];
                    snprintf(buf, sizeof(buf), "%s[%d]=%.4f", i ? " " : "", i,
                            specfit_conf_sum[i] / (double) specfit_conf_cnt[i]);
                    conf_str += buf;
                }
                LOG_INF("%s: DF2-SINGLE-SYNC-RING-1 specfit mean_conf: %s\n", __func__, conf_str.c_str());
            }
        }
        llama_batch_free(batch);
        llama_batch_free(batch_inject);
        if (is_lilicorr) {
            batch_lili.token = nullptr; // owned by batch_lili_tokens
            llama_batch_free(batch_lili);
        }
        if (is_inkling2_dspark) {
            if (!ink2_dev_ring) {
                batch_ink.token = nullptr; // owned by batch_ink_tokens
            }
            llama_batch_free(batch_ink);
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        if (bifocal_gpu_active) {
            // begin() also runs after prefill, when the prompt Q rows are already live.
            if (prompt.empty()) {
                llama_bifocal_gpu_reset_seq(params.ctx_tgt, seq_id);
            }
        } else if (bifocal) {
            bifocal_slots[seq_id] = {};
        }
        if (!tundra.empty()) {
            tundra[seq_id] = common_tundra::Est();
        }
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        selector_reset[seq_id] = true;

        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id);
        if (pos_max < N - 1) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d - process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    __func__, (int) pos_max, N - 1);
        }
    }

    bool process(const llama_batch & batch_in) override {
        if (!prof_on) {
            return process_impl(batch_in);
        }
        const int64_t t0 = ggml_time_us();
        const bool ok = process_impl(batch_in);
        prof_inject += (double) (ggml_time_us() - t0) / 1000.0;
        return ok;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        if (!prof_on) {
            draft_impl(dparams);
            return;
        }
        prof_cur_noise = 0.0;
        prof_sel_t0    = 0;
        const int64_t t0 = ggml_time_us();
        draft_impl(dparams);
        const int64_t t1 = ggml_time_us();
        const double total  = (double) (t1 - t0) / 1000.0;
        const double select = prof_sel_t0 ? (double) (t1 - prof_sel_t0) / 1000.0 : 0.0;
        prof_noise  += prof_cur_noise;
        prof_select += select;
        prof_other  += total - prof_cur_noise - select;
        if (++prof_cycles % 32 == 0) {
            const double n = 32.0;
            fprintf(stderr, "[dspark-prof] cycles=%zu inject_ms=%.3f noise_ms=%.3f select_ms=%.3f other_ms=%.3f\n",
                    prof_cycles, prof_inject / n, prof_noise / n, prof_select / n, prof_other / n);
            prof_inject = prof_noise = prof_select = prof_other = 0.0;
        }
    }

    bool process_impl(const llama_batch & batch_in) {
        if (batch_in.n_tokens <= 0) {
            return true;
        }

        // Target prefill may contain token IDs or multimodal embeddings. Both
        // produce the target-layer features used to seed the draft KV cache, so
        // skipping the embedding batches leaves a hole in the draft's cache and
        // the next injection fails to initialize.
        // TODO: revisit after https://github.com/ggml-org/llama.cpp/pull/24669 is merged
        const bool has_tokens     = batch_in.token != nullptr;
        const bool has_embeddings = batch_in.embd  != nullptr;
        if (has_tokens == has_embeddings) {
            return true;
        }

        const int32_t n_tokens = batch_in.n_tokens;

        // per-seq inclusive batch range (assumes each seq's tokens are contiguous in the batch)
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            GGML_ASSERT(batch_in.n_seq_id[k] == 1);
            const llama_seq_id seq_id = batch_in.seq_id[k][0];
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);

        // [AK-DTREE-2] per-seq batch rows in order: in a single-tree-batch verify the accepted path's rows need not be
        // contiguous (shared main prefix, then a side branch further down the batch); everything below indexes rows[]
        std::vector<std::vector<int32_t>> seq_rows(n_seq);
        bool any_rows = false;
        for (int32_t k = 0; k < n_tokens; ++k) {
            const llama_seq_id s = batch_in.seq_id[k][0];
            if (s >= 0 && s < (llama_seq_id) n_seq) {
                seq_rows[s].push_back(k);
                any_rows = true;
            }
        }
        if (!any_rows) {
            return true;
        }
        ++n_process_calls;

        // P6 (DF2-SINGLE-SYNC-RING-1): hoist target hidden-state pointer resolution ONCE per process()
        // instead of re-invoking llama_get_embeddings_layer_inp / llama_get_embeddings_nextn (and
        // ctx_tgt->synchronize()) on every (seq_id, offset, layer) inner iteration.
        std::vector<const float *> target_layer_ptrs(target_layer_ids_n, nullptr);
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const int32_t target_layer_id = target_layer_ids[k];
            const float * layer = use_nextn_for_target_layer(target_layer_id)
                ? llama_get_embeddings_nextn(ctx_tgt)
                : llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_id);
            if (!layer) {
                GGML_ABORT("DFlash: target hidden state %d not extracted.", target_layer_id);
            }
            target_layer_ptrs[k] = layer;
        }

        // Batched multi-slot DSpark41 / DFlash2 ring/KV write under unified KV cache: pack all active slots'
        // rows (ordered by seq_id for per-sequence contiguity) into one llama_encode + one
        // llama_decode per n_ubatch chunk (with device-resident dev_inject when enabled),
        // eliminating n_seq serial encode/D2H/H2D/decode/sync round-trips per step.
        if ((is_dspark41 || (is_dflash2 && !is_lilicorr && !is_dspark && dev_inject)) &&
                !is_lilicorr && n_seq > 1 && llama_get_kv_unified(ctx_dft)) {
            std::vector<int32_t> all_rows;
            all_rows.reserve(n_tokens);
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                all_rows.insert(all_rows.end(), seq_rows[seq_id].begin(), seq_rows[seq_id].end());
            }

            const int32_t n_rows = (int32_t) all_rows.size();
            for (int32_t offset = 0; offset < n_rows; offset += n_ubatch) {
                const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

                features_buf.resize((size_t) n_chunk * n_embd_enc);
                for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                    const float * layer = target_layer_ptrs[k];
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                        const float * src = layer + (size_t) all_rows[offset + i] * n_embd_tgt;
                        std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                    }
                }

                size_t n_bad = 0;
                for (auto & value : features_buf) {
                    if (!std::isfinite(value)) {
                        value = value != value ? 0.0f : (value > 0.0f ? 65504.0f : -65504.0f);
                        ++n_bad;
                    }
                }
                if (n_bad > 0) {
                    static std::atomic<uint64_t> n_bad_total = 0;
                    const uint64_t total = n_bad_total.fetch_add(n_bad, std::memory_order_relaxed) + n_bad;
                    const size_t n_bad_limit = std::min<size_t>(16, std::max<size_t>(1, features_buf.size() / 100));
                    if (n_bad > n_bad_limit) {
                        LOG_ERR(
                                "%s: rejecting DFlash batch after %zu/%zu non-finite target features "
                                "(limit=%zu, cumulative=%llu)\n",
                                __func__, n_bad, features_buf.size(), n_bad_limit,
                                (unsigned long long) total);
                        return false;
                    }
                    LOG_WRN(
                            "%s: sanitized %zu isolated non-finite target features "
                            "(limit=%zu, cumulative=%llu)\n",
                            __func__, n_bad, n_bad_limit, (unsigned long long) total);
                }

                llama_batch enc_batch = {
                    /*.n_tokens =*/ n_chunk,
                    /*.token    =*/ nullptr,
                    /*.embd     =*/ features_buf.data(),
                    /*.pos      =*/ nullptr,
                    /*.n_seq_id =*/ nullptr,
                    /*.seq_id   =*/ nullptr,
                    /*.logits   =*/ nullptr,
                    /*.parent   =*/ nullptr,
                };

                int32_t rc = llama_encode(ctx_dft, enc_batch);
                if (rc != 0) {
                    LOG_ERR("%s: batched llama_encode(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                            __func__, rc, (int) n_chunk, (int) offset);
                    return false;
                }

                const float * inp_g = dev_inject ? nullptr : llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT((dev_inject || inp_g) && "DFlash encoder produced no output.");

                batch_inject.n_tokens = n_chunk;
                if (!dev_inject) {
                    std::memcpy(batch_inject.embd, inp_g, (size_t) n_chunk * n_embd_dec * sizeof(float));
                }

                for (int32_t i = 0; i < n_chunk; ++i) {
                    const int32_t row = all_rows[offset + i];
                    batch_inject.pos[i]       = batch_in.pos[row];
                    batch_inject.n_seq_id[i]  = 1;
                    batch_inject.seq_id[i][0] = batch_in.seq_id[row][0];
                    batch_inject.logits[i]    = false;
                }

                rc = llama_decode(ctx_dft, batch_inject);
                if (rc != 0) {
                    LOG_ERR("%s: batched llama_decode(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                            __func__, rc, (int) n_chunk, (int) offset);
                    return false;
                }

                if (!dev_inject) {
                    llama_synchronize(ctx_dft);
                }
            }

            static std::atomic<bool> logged_batched = false;
            if (!logged_batched.exchange(true, std::memory_order_relaxed)) {
                LOG_INF("%s: DSpark41 batched multi-slot process() active (np=%d, dev_inject=%d, n_rows=%d)\n",
                        __func__, (int) n_seq, (int) dev_inject, (int) n_rows);
            }

            return true;
        }

        // INK2-V3 / INK2-DSPARK-BATCH-DEFAULT-OFF: Opt-in batched multi-slot Inkling-2 DSpark process()
        // (LLAMA_DSPARK_BATCH_SLOTS=0 default serial; =1/=2 opt-in experimental debugging only).
        // Mode 1 injection in dflash-inkling2.cpp is 100% token-independent (no cross-token attention).
        // Packing all active slots' rows in seq_id-sorted order into n_ubatch chunks:
        //   - When ctx_dft has kv_unified=true (auto-enabled in common_speculative_init_result for mode=1),
        //     split_simple(n_ubatch) runs ALL active slots in ONE single ubatch + 1 decode + 1 synchronize
        //     even for unequal accepted counts or non-contiguous slot IDs.
        //   - When ctx_dft has kv_unified=false (mode=2 or custom non-unified ctx_dft), split_seq(n_ubatch)
        //     consumes each contiguous seq block in exact 0..n_chunk-1 linear order under ONE llama_decode +
        //     ONE llama_synchronize (avoiding per-slot host/device sync stalls).
        if (is_inkling2_dspark && n_seq > 1 && ink2_dspark_batch_slots_mode() != 0) {
            int32_t n_active_seqs = 0;
            std::vector<llama_pos> pos_min_seq(n_seq, 0);
            for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                if (!seq_rows[s].empty()) {
                    ++n_active_seqs;
                    llama_pos pmax = batch_in.pos[seq_rows[s][0]];
                    for (int32_t r : seq_rows[s]) {
                        pmax = std::max(pmax, batch_in.pos[r]);
                    }
                    pos_min_seq[s] = std::max<llama_pos>(0, pmax - block_size);
                }
            }

            if (n_active_seqs >= 2) {
                std::vector<int32_t> all_rows;
                all_rows.reserve(n_tokens);
                for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                    all_rows.insert(all_rows.end(), seq_rows[s].begin(), seq_rows[s].end());
                }

                const int32_t n_rows = (int32_t) all_rows.size();
                int32_t n_chunks_run = 0;
                for (int32_t offset = 0; offset < n_rows; offset += n_ubatch) {
                    const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

                    features_buf.resize((size_t) n_chunk * n_embd_enc);
                    for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                        const float * layer = target_layer_ptrs[k];
                        for (int32_t i = 0; i < n_chunk; ++i) {
                            float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                            const float * src = layer + (size_t) all_rows[offset + i] * n_embd_tgt;
                            std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                        }
                    }

                    size_t n_bad = 0;
                    for (auto & value : features_buf) {
                        if (!std::isfinite(value)) {
                            value = value != value ? 0.0f : (value > 0.0f ? 65504.0f : -65504.0f);
                            ++n_bad;
                        }
                    }
                    if (n_bad > 0) {
                        static std::atomic<uint64_t> n_bad_total = 0;
                        const uint64_t total = n_bad_total.fetch_add(n_bad, std::memory_order_relaxed) + n_bad;
                        const size_t n_bad_limit = std::min<size_t>(16, std::max<size_t>(1, features_buf.size() / 100));
                        if (n_bad > n_bad_limit) {
                            LOG_ERR(
                                    "%s: rejecting batched Inkling2 DSpark injection after %zu/%zu non-finite target features "
                                    "(limit=%zu, cumulative=%llu)\n",
                                    __func__, n_bad, features_buf.size(), n_bad_limit,
                                    (unsigned long long) total);
                            return false;
                        }
                        LOG_WRN(
                                "%s: sanitized %zu isolated non-finite target features "
                                "(limit=%zu, cumulative=%llu)\n",
                                __func__, n_bad, n_bad_limit, (unsigned long long) total);
                    }

                    batch_inject.n_tokens = n_chunk;
                    std::memcpy(batch_inject.embd, features_buf.data(), (size_t) n_chunk * n_embd_enc * sizeof(float));
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const int32_t row = all_rows[offset + i];
                        batch_inject.pos[i]       = batch_in.pos[row];
                        batch_inject.n_seq_id[i]  = 1;
                        batch_inject.seq_id[i][0] = batch_in.seq_id[row][0];
                        batch_inject.logits[i]    = false;
                    }

                    const int32_t rc = llama_decode(ctx_dft, batch_inject);
                    if (rc != 0) {
                        LOG_ERR("%s: batched Inkling2 DSpark inject llama_decode(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                                __func__, rc, (int) n_chunk, (int) offset);
                        return false;
                    }
                    // llama_get_embeddings_nextn(ctx_dft) synchronizes ctx_dft once before returning f_rnn.
                    const float * f_rnn = llama_get_embeddings_nextn(ctx_dft);
                    GGML_ASSERT(f_rnn && "Inkling2 DSpark batched injection produced no f_rnn context");

                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const int32_t      row = all_rows[offset + i];
                        const llama_seq_id s   = batch_in.seq_id[row][0];
                        const llama_pos    pos = batch_in.pos[row];
                        if (pos < pos_min_seq[s]) {
                            continue;
                        }
                        const size_t slot = (size_t) s * ink2_ctx_rows + (size_t) pos % ink2_ctx_rows;
                        std::memcpy(ink2_ctx_embd.data() + slot * (size_t) n_embd_dec,
                                f_rnn + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
                        ink2_ctx_pos[slot] = pos;
                    }
                    ++n_chunks_run;
                }

                static std::atomic<bool> logged_ink2_batched = false;
                if (!logged_ink2_batched.exchange(true, std::memory_order_relaxed)) {
                    LOG_INF("%s: %s (np=%d, active=%d, dft_kv_unified=%d, chunks=%d, n_tokens=%d)\n",
                            __func__, k_ink2_dspark_v3_batch_marker,
                            (int) n_seq, (int) n_active_seqs, (int) llama_get_kv_unified(ctx_dft),
                            (int) n_chunks_run, (int) n_tokens);
                }
                return true;
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }
            const std::vector<int32_t> & rows = seq_rows[seq_id];
            const int32_t n_rows = (int32_t) rows.size();

            for (int32_t offset = 0; offset < n_rows; offset += n_ubatch) {
                const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

                // gather this chunk's target features, interleaved by extract layer
                features_buf.resize((size_t) n_chunk * n_embd_enc);
                for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                    const float * layer = target_layer_ptrs[k];
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                        const float * src = layer + (size_t) (rows[offset + i]) * n_embd_tgt;
                        std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                    }
                }

                // A small number of f16 staging overflows can occur on some
                // backends. Preserve that workaround for isolated values, but
                // reject a corrupted batch rather than masking a recurring
                // backend/model failure.
                size_t n_bad = 0;
                for (auto & value : features_buf) {
                    if (!std::isfinite(value)) {
                        value = value != value ? 0.0f : (value > 0.0f ? 65504.0f : -65504.0f);
                        ++n_bad;
                    }
                }
                if (n_bad > 0) {
                    static std::atomic<uint64_t> n_bad_total = 0;
                    const uint64_t total = n_bad_total.fetch_add(n_bad, std::memory_order_relaxed) + n_bad;
                    const size_t n_bad_limit = std::min<size_t>(16, std::max<size_t>(1, features_buf.size() / 100));
                    if (n_bad > n_bad_limit) {
                        LOG_ERR(
                                "%s: rejecting DFlash batch after %zu/%zu non-finite target features "
                                "(limit=%zu, cumulative=%llu)\n",
                                __func__, n_bad, features_buf.size(), n_bad_limit,
                                (unsigned long long) total);
                        return false;
                    }
                    LOG_WRN(
                            "%s: sanitized %zu isolated non-finite target features "
                            "(limit=%zu, cumulative=%llu)\n",
                            __func__, n_bad, n_bad_limit, (unsigned long long) total);
                }

                if (is_inkling2_dspark) {
                    // Inkling-2 DSpark mixes the 4 target visit taps directly inside its decode
                    // injection graph (no separate fc encoder) and emits f_rnn in h_nextn.
                    batch_inject.n_tokens = n_chunk;
                    std::memcpy(batch_inject.embd, features_buf.data(), (size_t) n_chunk * n_embd_enc * sizeof(float));
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        batch_inject.pos[i]       = batch_in.pos[rows[offset + i]];
                        batch_inject.n_seq_id[i]  = 1;
                        batch_inject.seq_id[i][0] = seq_id;
                        batch_inject.logits[i]    = false;
                    }
                    int32_t rc = llama_decode(ctx_dft, batch_inject);
                    if (rc != 0) {
                        LOG_ERR("%s: Inkling2 DSpark inject llama_decode(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                                __func__, rc, (int) n_chunk, (int) offset);
                        return false;
                    }
                    if (ink2_dev_ring) {
                        // DF2-SINGLE-SYNC-RING-1: Mode 1 wrote the tail f_rnn rows straight into
                        // ctx_dft's persistent device ring via ggml_set_rows -- zero D2H, zero sync!
                        const size_t    seq_offset = (size_t) seq_id * ink2_ctx_rows;
                        const int32_t   n_write    = (int32_t) std::min<size_t>((size_t) n_chunk, ink2_ctx_rows);
                        const int32_t   start      = n_chunk - n_write;
                        for (int32_t i = start; i < n_chunk; ++i) {
                            const llama_pos pos  = batch_in.pos[rows[offset + i]];
                            const size_t    slot = seq_offset + (size_t) pos % ink2_ctx_rows;
                            ink2_ctx_pos[slot]   = pos;
                        }
                        continue;
                    }

                    // llama_get_embeddings_nextn(ctx_dft) synchronizes ctx_dft once before returning f_rnn.
                    const float * f_rnn = llama_get_embeddings_nextn(ctx_dft);
                    GGML_ASSERT(f_rnn && "Inkling2 DSpark injection produced no f_rnn context");

                    const size_t    seq_offset = (size_t) seq_id * ink2_ctx_rows;
                    const llama_pos pos_last   = batch_in.pos[rows[offset + n_chunk - 1]];
                    const llama_pos pos_min    = std::max<llama_pos>(0, pos_last - block_size);
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const llama_pos pos = batch_in.pos[rows[offset + i]];
                        if (pos < pos_min) {
                            continue;
                        }
                        const size_t slot = seq_offset + (size_t) pos % ink2_ctx_rows;
                        std::memcpy(ink2_ctx_embd.data() + slot * (size_t) n_embd_dec,
                                f_rnn + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
                        ink2_ctx_pos[slot] = pos;
                    }
                    continue;
                }

                // fuse extracted features through DFlash encoder
                llama_batch enc_batch = {
                    /*.n_tokens =*/ n_chunk,
                    /*.token    =*/ nullptr,
                    /*.embd     =*/ features_buf.data(),
                    /*.pos      =*/ nullptr,
                    /*.n_seq_id =*/ nullptr,
                    /*.seq_id   =*/ nullptr,
                    /*.logits   =*/ nullptr,
                    /*.parent   =*/ nullptr,
                };

                // llama_encode is the only path whose batch allocator is sized at
                // n_embd_inp_enc() (llama-context.cpp:1709), so the wide feature rows must go
                // through it -- for deepseek41-dspark exactly as for DFlash, even though its
                // projection lives in blk.0.dspark_main_proj rather than fc.
                int32_t rc = llama_encode(ctx_dft, enc_batch);
                if (rc != 0) {
                    LOG_ERR("%s: llama_encode(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                            __func__, rc, (int) n_chunk, (int) offset);
                    return false;
                }

                // dev inject: the encoder output is in ctx_dft's device buffer; reading it here would sync + D2H
                const float * inp_g = dev_inject ? nullptr : llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT((dev_inject || inp_g) && "DFlash encoder produced no output.");

                if (is_lilicorr) {
                    // keep the projected rows of the last block_size + 1 positions: the next draft block
                    // reads the anchor's row (upstream reads the same rows back from its fused decode)
                    const size_t    seq_offset = (size_t) seq_id * lilicorr_rows;
                    const llama_pos pos_last   = batch_in.pos[rows[offset + n_chunk - 1]];
                    const llama_pos pos_min    = std::max<llama_pos>(0, pos_last - block_size);
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const llama_pos pos = batch_in.pos[rows[offset + i]];
                        if (pos < pos_min) {
                            continue;
                        }
                        const size_t slot = seq_offset + (size_t) pos % lilicorr_rows;
                        std::memcpy(lilicorr_embd.data() + slot * (size_t) n_embd_dec,
                                inp_g + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
                        lilicorr_pos[slot] = pos;
                    }
                }

                // inject the draft decoder K/V cache at the tokens' target positions
                batch_inject.n_tokens = n_chunk;
                if (!dev_inject) {
                    std::memcpy(batch_inject.embd, inp_g, (size_t) n_chunk * n_embd_dec * sizeof(float));
                }

                for (int32_t i = 0; i < n_chunk; ++i) {
                    batch_inject.pos[i]       = batch_in.pos[rows[offset + i]];
                    batch_inject.n_seq_id[i]  = 1;
                    batch_inject.seq_id[i][0] = seq_id;
                    batch_inject.logits[i]    = false;
                }
                rc = llama_decode(ctx_dft, batch_inject);
                if (rc != 0) {
                    LOG_ERR("%s: llama_decode(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                            __func__, rc, (int) n_chunk, (int) offset);
                    return false;
                }

                // The server may switch contexts before the next draft decode. Dev inject has no host
                // buffer in flight (batch_inject.embd is not read), and ctx_dft's stream orders the draft.
                if (!dev_inject) {
                    llama_synchronize(ctx_dft);
                }
            }
        }

        return true;
    }

    void draft_impl(common_speculative_draft_params_vec & dparams) {
        if (is_inkling2_dspark) {
            draft_inkling2_dspark(dparams);
            return;
        }
        if (is_lilicorr) {
            draft_lilicorr(dparams);
            return;
        }

        auto & ctx_dft = params.ctx_dft;

        common_batch_clear(batch);

        const uint32_t active_slots = (uint32_t) std::count_if(dparams.begin(), dparams.end(),
                [](const common_speculative_draft_params & dp) { return dp.drafting; });
        const int32_t n_draft_max = is_dflash2
            ? common_speculative_dflash_n_max(params.n_max, active_slots, np4_n_max)
            : params.n_max;

        // A batched selector needs equal strides, even when slots request different widths.
        int32_t width = n_draft_max;
        if (!tundra.empty()) {
            width = 0;
            for (llama_seq_id id = 0; id < (llama_seq_id) n_seq; ++id) {
                const auto & dp = dparams[id];
                if (dp.drafting) {
                    auto & est = tundra[id];
                    const int cap = dp.n_max >= 0 ? std::min(n_draft_max, dp.n_max) : n_draft_max;
                    est.prev = common_tundra::tundra_width(est.p, est.prev, 6.0, cap);
                    width = std::max(width, est.prev);
                }
            }
            if (width == 0) {
                return;
            }
        }
        const bool pad = full_block && block_size > width + 1 &&
                uint64_t(block_size) * active_slots <= llama_n_batch(ctx_dft) &&
                uint32_t(block_size) <= llama_n_ubatch(ctx_dft);

        // build one batch holding every drafting sequence's noise block into a single decode)
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.n_past;

            const int32_t n_draft = pad ? block_size - 1 : width;

            const int32_t n_block_tokens = n_draft + (is_dspark ? 0 : 1);
            i_block_beg[seq_id] = batch.n_tokens;
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                common_batch_add(batch, i == 0 ? dp.id_last : mask_token_id, n + i, { seq_id }, !is_dflash2);
            }
        }

        if (batch.n_tokens == 0) {
            return;
        }
        ++n_draft_cycles;

        bool use_dev_select = false;
        if (is_dflash2) {
            float   max_temp  = 0.0f;
            bool    has_tree  = false;
            int32_t n_blk_tok = 0;
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_block_beg[seq_id] < 0) {
                    continue;
                }
                const auto & dp = dparams[seq_id];
                if (dp.temperature > max_temp) {
                    max_temp = dp.temperature;
                }
                if (dp.tree_alts && dp.tree_nodes > 0) {
                    has_tree = true;
                }
                n_blk_tok = n_block[seq_id];
            }
            use_dev_select = llama_dflash_should_dev_select(
                    dev_select_mode, selector_on_gpu,
                    is_dflash2, is_lilicorr, is_dspark,
                    n_blk_tok, max_temp, params.p_min, has_tree);
            llama_set_dflash_dev_select(ctx_dft, use_dev_select);
        }

        if (bifocal_gpu_active) {
            std::vector<int32_t> ids, lengths, offsets, blocks;
            for (llama_seq_id id = 0; id < (llama_seq_id) n_seq; ++id) {
                if (i_block_beg[id] >= 0) {
                    ids.push_back(id);
                    lengths.push_back(dparams[id].n_past);
                    offsets.push_back(i_block_beg[id]);
                    blocks.push_back(n_block[id]);
                }
            }
            if (!llama_bifocal_gpu_prepare_batch(params.ctx_tgt, ctx_dft, ids.data(), lengths.data(),
                    offsets.data(), blocks.data(), int32_t(ids.size()))) {
                LOG_WRN("%s: BIFOCAL device rows unavailable, skipping draft\n", __func__);
                return;
            }
        } else if (bifocal) {
            std::vector<float> rows(size_t(batch.n_tokens) * bifocal->hidden);
            for (llama_seq_id id = 0; id < (llama_seq_id) n_seq; ++id) {
                if (i_block_beg[id] < 0) {
                    continue;
                }
                const int length = dparams[id].n_past;
                if (!bifocal->prepare_slots(params.ctx_tgt, id, length, n_block[id], bifocal_slots[id],
                        rows.data() + size_t(i_block_beg[id]) * bifocal->hidden) &&
                        length - length % bifocal->refresh_stride > bifocal->near_window) {
                    LOG_WRN("%s: BIFOCAL target rows unavailable for seq %d at %d\n", __func__, id, length);
                }
            }
            if (!llama_set_dflash_bifocal_residual(ctx_dft, rows.data(), batch.n_tokens, bifocal->hidden)) {
                throw std::runtime_error("BIFOCAL residual shape mismatch");
            }
        }

        // decode all sequence's noise block in a single batch
        const int64_t prof_t_n0 = prof_on ? ggml_time_us() : 0;
        int ret = llama_decode(ctx_dft, batch);
        if (ret != 0) {
            LOG_WRN("%s: llama_decode returned %d\n", __func__, ret);
            return;
        }
        if (prof_on) {
            prof_sel_t0    = ggml_time_us();
            prof_cur_noise = (double) (prof_sel_t0 - prof_t_n0) / 1000.0;
        }

        // P6 (DF2-SINGLE-SYNC-RING-1): synchronize ctx_dft ONCE for all drafting sequences
        // instead of repeating llama_get_embeddings_nextn(ctx_dft) inside the per-slot loop.
        const float * dflash2_nextn = is_dflash2 ? llama_get_embeddings_nextn(ctx_dft) : nullptr;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t stride         = n_block[seq_id];
            const int32_t n_block_tokens = tundra.empty() ? n_draft_max + (is_dspark ? 0 : 1) : tundra[seq_id].prev + 1;

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            if (dp.dists) {
                dp.dists->clear();
            }

            if (is_dflash2 && use_dev_select) {
                // Q8-SERVED-DEV-SELECT-1 / Q8-SERVED-IDLE-1: the drafter graph ran the greedy selector chain on the
                // device; the nextn output holds (n_block_tokens-1) F32 ids per block packed in batch order across
                // single-ubatch and multi-ubatch (split_seq) np>1 decodes.
                if (dp.temperature > 0.0f) {
                    GGML_ABORT("LLAMA_DFLASH_DEV_SELECT=1 supports greedy drafting only (temperature %.3f)", dp.temperature);
                }
                if (params.p_min > 0.0f) {
                    GGML_ABORT("LLAMA_DFLASH_DEV_SELECT=1 does not support --draft-p-min > 0 (%.3f); set LLAMA_DFLASH_DEV_SELECT=0", params.p_min);
                }
                GGML_ASSERT(stride <= (int32_t) llama_n_ubatch(ctx_dft) && "DEV_SELECT needs n_block_tokens <= n_ubatch");
                const float * ids = dflash2_nextn;
                GGML_ASSERT(ids && "DFlash2 dev-select produced no ids");
                const int32_t blk = beg / stride;
                for (int32_t i = 1; i < n_block_tokens; ++i) {
                    result.push_back((llama_token) ids[(size_t) blk * (stride - 1) + (i - 1)]);
                }
                if (dp.tree_alts) {
                    dp.tree_alts->clear();
                }
                dflash2_draft_log(result, n_block_tokens - 1, "dev");
                // same tail as the host DFlash2 branch: n_min trim, then next sequence. Without the continue the
                // block fell through to the plain-DFlash sampler loop, which samples ctx_dft logits a DFlash2
                // drafter never produces (GGML_ASSERT(logits != nullptr), 20261125 devhandoff smoke)
                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                }
                continue;
            } else if (is_dflash2) {
                GGML_ASSERT(dp.temperature <= 0.0f || dp.dists);
                const float * lattice = dflash2_nextn;
                GGML_ASSERT(lattice && "DFlash2 selector produced no lattice");

                if (selector_reset[seq_id]) {
                    uint32_t seed = dp.seed;
                    if (seed == LLAMA_DEFAULT_SEED) {
                        seed = (uint32_t) std::chrono::high_resolution_clock::now().time_since_epoch().count();
                    }
                    selector_rng[seq_id].seed(seed ^ 0x85ebca6bU);
                    selector_reset[seq_id] = false;
                }

                int32_t predecessor = 0;
                std::vector<int32_t> main_idx; // SPEC-DTREE-SAMPLED-V2: sampled candidate index per depth (T > 0)
                for (int32_t i = 1; i < n_block_tokens; ++i) {
                    const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                    const float * scores = row + selector_top_k + (size_t) predecessor * selector_top_k;

                    if (dp.temperature > 0.0f) {
                        common_speculative_token_dist dist;
                        dist.ids.resize(selector_top_k);
                        dist.probs.resize(selector_top_k);
                        const float max_score = *std::max_element(scores, scores + selector_top_k);
                        float sum = 0.0f;
                        for (int32_t k = 0; k < selector_top_k; ++k) {
                            dist.ids[k] = (llama_token) row[k];
                            dist.probs[k] = std::exp((scores[k] - max_score) / dp.temperature);
                            sum += dist.probs[k];
                        }
                        for (float & p : dist.probs) {
                            p /= sum;
                        }
                        std::discrete_distribution<int32_t> sample(dist.probs.begin(), dist.probs.end());
                        predecessor = sample(selector_rng[seq_id]);
                        if (params.p_min > 0.0f && dist.probs[predecessor] < params.p_min) {
                            break;
                        }
                        main_idx.push_back(predecessor);
                        if (dp.result_p) { dp.result_p->push_back(dist.probs[predecessor]); }
                        result.push_back(dist.ids[predecessor]);
                        dp.dists->push_back(std::move(dist));
                    } else {
                        const float * max_it = std::max_element(scores, scores + selector_top_k);
                        predecessor = (int32_t) std::distance(scores, max_it);
                        if (params.p_min > 0.0f || dp.result_p) {
                            const float max_score = *max_it;
                            float sum = 0.0f;
                            for (int32_t k = 0; k < selector_top_k; ++k) {
                                sum += std::exp(scores[k] - max_score);
                            }
                            if (dp.result_p && !(params.p_min > 0.0f && 1.0f / sum < params.p_min)) { dp.result_p->push_back(1.0f / sum); }
                            if (params.p_min > 0.0f && 1.0f / sum < params.p_min) {
                                break;
                            }
                        }
                        result.push_back((llama_token) row[predecessor]);
                    }
                }

                if (dp.tree_alts) {
                    dp.tree_alts->clear();
                }
                if (dp.tree_alts && dp.tree_nodes > 0 && dp.temperature > 0.0f && n_block_tokens > 1 &&
                        common_dtree_sampled_enabled() && dp.dists && !main_idx.empty() &&
                        dp.dists->size() >= main_idx.size()) {
                    // SPEC-DTREE-SAMPLED-V2: siblings of the SAMPLED main chain from the drafter's own distribution
                    // (top-q per depth, greedy continuation over the lattice); the tree verify decides them by
                    // recursive rejection sampling against these same dists (path 0 keeps the served rejection)
                    const int32_t D = (int32_t) main_idx.size();
                    const common_dtree_scores_fn scores = [&](int32_t j, int32_t pred) {
                        return lattice + (size_t) (beg + j + 1) * n_embd_dec + selector_top_k + (size_t) pred * selector_top_k;
                    };
                    std::vector<std::vector<float>> q(D);
                    const size_t q0 = dp.dists->size() - (size_t) D; // this block's dists are the last D entries
                    for (int32_t j = 0; j < D; ++j) {
                        q[j] = (*dp.dists)[q0 + j].probs;
                    }
                    const auto paths = common_dtree_build_sampled(D, selector_top_k, scores, main_idx, q, dp.tree_nodes,
                                                                  common_dtree_sampled_max_paths());
                    for (const auto & path : paths) {
                        llama_tokens alt;
                        alt.reserve(path.size());
                        for (size_t j = 0; j < path.size(); ++j) {
                            alt.push_back((llama_token) lattice[(size_t) (beg + j + 1) * n_embd_dec + path[j]]);
                        }
                        dp.tree_alts->push_back(std::move(alt));
                    }
                }
                if (dp.tree_alts && dp.tree_nodes > 0 && dp.temperature <= 0.0f && n_block_tokens > 1) {
                    // AK-DTREE-1: alternative root-to-leaf paths over the same lattice (path 0 == result)
                    const int32_t D = n_block_tokens - 1;
                    const common_dtree_scores_fn scores = [&](int32_t j, int32_t pred) {
                        return lattice + (size_t) (beg + j + 1) * n_embd_dec + selector_top_k + (size_t) pred * selector_top_k;
                    };
                    // DTREE-TREE-QUALITY: LLAMA_DTREE_POLICY=greedy grows a best-first tree; optional
                    // LLAMA_DTREE_MIN_PROB prunes low-expected-gain frontier nodes (critical on MoE verify cost).
                    const bool   greedy   = common_dtree_policy() == 1;
                    const double min_prob = common_dtree_min_prob();
                    const auto paths = greedy
                            ? common_dtree_build_greedy(D, selector_top_k, scores, dp.tree_nodes, false, min_prob)
                            : common_dtree_build_paths(D, selector_top_k, scores, dp.tree_nodes, COMMON_DTREE_MAX_PATHS);
                    if (greedy && !paths.empty()) {
                        // keep main chain (result) strictly synchronized with paths[0]
                        result.clear();
                        if (dp.result_p) { dp.result_p->clear(); } // SPEC-CONF.1: tree rebuild -> p no longer aligned
                        result.reserve(paths[0].size());
                        for (size_t j = 0; j < paths[0].size(); ++j) {
                            result.push_back((llama_token) lattice[(size_t) (beg + j + 1) * n_embd_dec + paths[0][j]]);
                        }
                    }
                    for (size_t p = 1; p < paths.size(); ++p) {
                        llama_tokens alt;
                        alt.reserve(paths[p].size());
                        for (size_t j = 0; j < paths[p].size(); ++j) {
                            alt.push_back((llama_token) lattice[(size_t) (beg + j + 1) * n_embd_dec + paths[p][j]]);
                        }
                        dp.tree_alts->push_back(std::move(alt));
                    }
                }

                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                    if (dp.dists) {
                        dp.dists->clear();
                    }
                    if (dp.tree_alts) {
                        dp.tree_alts->clear();
                    }
                }
                continue;
            }

            if (is_dspark) {
                // DSpark predicts the next token from position 0 and optionally truncates
                // via p_min threshold and/or O(K) (<1 us) lossless SpecFit adaptive depth stopper.
                const bool conf_log = !conf_pend.empty();
                const float p_min_eff = conf_log ? dspark_conf_log().pmin : params.p_min;
                const bool need_conf = conf_log || (p_min_eff > 0.0f) || specfit_enabled || (log_sync_stats && has_confidence_head);
                const float * conf = need_conf ? llama_get_embeddings_nextn(ctx_dft) : nullptr;

                if (conf_log) {
                    conf_pending & cp = conf_pend[seq_id];
                    cp.conf.clear();
                    cp.n_past = (llama_pos) dp.n_past;
                    cp.valid = false;
                }

                int32_t d_limit = n_block_tokens;
                if (conf && (specfit_enabled || log_sync_stats)) {
                    float probs[16] = {};
                    const int32_t k_cap = std::min<int32_t>(n_block_tokens, 16);
                    for (int32_t j = 0; j < k_cap; ++j) {
                        const float c = conf[(size_t) (beg + j) * n_embd_dec];
                        probs[j] = c;
                        specfit_conf_sum[j] += (double) c;
                        specfit_conf_cnt[j] += 1;
                    }
                    if (specfit_enabled) {
                        d_limit = llama_specfit_select_depth(
                                probs, k_cap, params.n_min,
                                specfit_costs.data(), (int32_t) specfit_costs.size(),
                                specfit_cumulative, specfit_d0_sunk);
                        // Validated at init for K=min(n_max,16) >= k_cap; -1 here is an invariant breach.
                        GGML_ASSERT(d_limit >= 0 && "DS41-VERIFY-0: SpecFit cost table does not cover k_cap");
                        ++specfit_cycles;
                        specfit_sum_d     += (size_t) d_limit;
                        specfit_sum_max_d += (size_t) k_cap;
                        if (d_limit < k_cap) {
                            ++specfit_early_stops;
                        }
                    } else if (log_sync_stats) {
                        ++specfit_cycles;
                        specfit_sum_d     += (size_t) k_cap;
                        specfit_sum_max_d += (size_t) k_cap;
                    }
                }

                for (int32_t i = 0; i < d_limit; ++i) {
                    const int32_t idx = beg + i;

                    if (conf_log && conf) {
                        conf_pend[seq_id].conf.push_back(conf[(size_t) idx * n_embd_dec]);
                    }

                    if (conf && p_min_eff > 0.0f && conf[(size_t) idx * n_embd_dec] < p_min_eff) {
                        // model.py:1156 -- the confidence head TRUNCATES the proposal; it never
                        // rejects a token. Counted separately so that alpha/pos (accepted over
                        // proposed) is not polluted by positions that were never proposed.
                        record_trunc_at((size_t) i);
                        break;
                    }

                    // R3 (LLAMA_DSPARK_DEV_ARGMAX=1, default off): device argmax, NULL falls through to host paths
                    if (dspark41_dev_argmax && is_dspark41 && p_min_eff <= 0.0f) {
                        const llama_token dev_id = llama_get_argmax_ith(ctx_dft, idx);
                        if (dev_id != LLAMA_TOKEN_NULL) {
                            common_sampler_accept(smpl, dev_id, true);
                            result.push_back(dev_id);
                            if (dp.result_p) { dp.result_p->push_back(conf ? conf[(size_t) idx * n_embd_dec] : 1.0f); }
                            continue;
                        }
                    }

                    // OPT-55 (LLAMA_DSPARK_HOST_ARGMAX=1): unique-max SIMD scan == chain's data[0];
                    // NULL (off / ineligible / tie / NaN) falls through to the full chain below.
                    {
                        const llama_token fast_id = common_sampler_dspark_host_argmax(smpl, ctx_dft, idx);
                        if (fast_id != LLAMA_TOKEN_NULL) {
                            common_sampler_accept(smpl, fast_id, true);
                            result.push_back(fast_id);
                            continue;
                        }
                    }

                    common_sampler_sample(smpl, ctx_dft, idx, true);

                    const auto * cur_p = common_sampler_get_candidates(smpl, true);

                    // OPT-170: zero string formatting unless debug logging is active
                    for (int k = 0; LOG_LEVEL_DEBUG <= common_log_get_verbosity_thold() && k < std::min(3, (int) cur_p->size); ++k) {
                        LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                                seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                                common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                    }

                    const llama_token id = cur_p->data[0].id;

                    common_sampler_accept(smpl, id, true);

                    result.push_back(id);
                    if (dp.result_p) { dp.result_p->push_back(conf ? conf[(size_t) idx * n_embd_dec] : cur_p->data[0].p); }
                }

                // DS41-B13 / DESIGN.md 3.4. model.py:1066-1067 CONCATENATES the block's own KV
                // onto the window instead of storing it: the ring holds main_kv (target-derived)
                // only. Our block does write into the draft cache, because that is what makes the
                // non-causal SWA mask give in-block bidirectionality -- so the rows are dropped
                // again here, before the next process() injects the real main_kv at the same
                // positions. Without this the ring keeps draft K at positions the target may
                // never have accepted, and the next injection would collide with live cells.
                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, (llama_pos) dp.n_past, -1);

                if (!conf_pend.empty()) {
                    conf_pend[seq_id].valid = !result.empty();
                }
            } else {
                // greedily read the predicted block at this sequence's noise positions 1..n_block_tokens-1
                for (int32_t i = 1; i < n_block_tokens; ++i) {
                    common_sampler_sample(smpl, ctx_dft, beg + i, true);

                    const auto * cur_p = common_sampler_get_candidates(smpl, true);

                    // OPT-170: zero string formatting unless debug logging is active
                    for (int k = 0; LOG_LEVEL_DEBUG <= common_log_get_verbosity_thold() && k < std::min(3, (int) cur_p->size); ++k) {
                        LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                                seq_id, k, i - 1, cur_p->data[k].id, cur_p->data[k].p,
                                common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                    }

                    const llama_token id = cur_p->data[0].id;

                    if (cur_p->data[0].p < params.p_min) {
                        break;
                    }

                    common_sampler_accept(smpl, id, true);

                    result.push_back(id);
                    if (dp.result_p) { dp.result_p->push_back(cur_p->data[0].p); }
                }
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }

    // LiLiCorr: one token+embd batch with a block_size block per drafting sequence,
    // [id_last, MASK x (block_size-1)], every row carrying the anchor's projected feature; the drafter
    // emits a [ids | scores] lattice per slot in h_nextn and the draft is its greedy path.
    void draft_lilicorr(common_speculative_draft_params_vec & dparams) {
        auto * ctx_dft = params.ctx_dft;

        batch_lili.n_tokens = 0;

        std::vector<int32_t> i_block_beg(n_seq, -1);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            const llama_pos n          = dp.n_past;
            const llama_pos pos_anchor = n - 1;
            const size_t    slot       = (size_t) seq_id * lilicorr_rows + (size_t) std::max<llama_pos>(0, pos_anchor) % lilicorr_rows;
            if (pos_anchor < 0 || lilicorr_pos[slot] != pos_anchor) {
                // the anchor's target feature was never processed: no state to condition on
                LOG_DBG("%s: seq %d: no LiLiCorr anchor state at pos %d - skipping the draft\n",
                        __func__, seq_id, (int) pos_anchor);
                continue;
            }
            const float * state = lilicorr_embd.data() + slot * (size_t) n_embd_dec;

            i_block_beg[seq_id] = batch_lili.n_tokens;
            for (int32_t i = 0; i < block_size; ++i) {
                const int32_t idx = batch_lili.n_tokens;
                batch_lili.token   [idx]    = i == 0 ? dp.id_last : mask_token_id;
                batch_lili.pos     [idx]    = n + i;
                batch_lili.n_seq_id[idx]    = 1;
                batch_lili.seq_id  [idx][0] = seq_id;
                batch_lili.logits  [idx]    = false;
                std::memcpy(batch_lili.embd + (size_t) idx * n_embd_dec, state, (size_t) n_embd_dec * sizeof(float));
                batch_lili.n_tokens++;
            }
        }

        if (batch_lili.n_tokens == 0) {
            return;
        }

        const int ret = llama_decode(ctx_dft, batch_lili);
        if (ret != 0) {
            LOG_WRN("%s: llama_decode returned %d\n", __func__, ret);
            return;
        }

        const float * lattice = llama_get_embeddings_nextn(ctx_dft);
        GGML_ASSERT(lattice && "LiLiCorr head produced no lattice");

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp     = dparams[seq_id];
            auto & result = *dp.result;
            if (dp.dists) {
                dp.dists->clear();
            }

            const int32_t beg = i_block_beg[seq_id];

            int32_t predecessor = 0;
            for (int32_t i = 1; i < block_size; ++i) {
                const float * row    = lattice + (size_t) (beg + i) * n_embd_dec;
                const float * scores = row + lilicorr_top_k + (size_t) predecessor * lilicorr_top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + lilicorr_top_k));
                if (params.p_min > 0.0f || dp.result_p) {
                    // softmax(scores) at the argmax, i.e. 1 / sum(exp(s_k - s_max))
                    float sum = 0.0f;
                    for (int32_t k = 0; k < lilicorr_top_k; ++k) {
                        sum += std::exp(scores[k] - scores[predecessor]);
                    }
                    if (dp.result_p && !(params.p_min > 0.0f && 1.0f / sum < params.p_min)) { dp.result_p->push_back(1.0f / sum); }
                    if (params.p_min > 0.0f && 1.0f / sum < params.p_min) {
                        break;
                    }
                }
                result.push_back((llama_token) row[predecessor]);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }

    // Inkling-2 DSpark: one token+embd batch with a block_size (8) block per drafting sequence,
    // [id_last, MASK x 7], carrying the committed anchor's f_rnn context row; runs the 3-layer
    // SWA/full drafter + chained Markov RNN head and drops temporary block KV cells afterwards.
    void draft_inkling2_dspark(common_speculative_draft_params_vec & dparams) {
        auto * ctx_dft = params.ctx_dft;

        batch_ink.n_tokens = 0;

        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_draft_seq(n_seq,  0);
        std::vector<int32_t> ring_read_slots;
        if (ink2_dev_ring) {
            ring_read_slots.assign(n_seq, -1);
        }
        const uint64_t n_ctx_seq = llama_n_ctx_seq(ctx_dft);

        const bool use_dev_argmax = ink2_dspark_dev_argmax_enabled();
        int32_t max_draft = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            const llama_pos n          = dp.n_past;
            const llama_pos pos_anchor = n - 1;
            if (pos_anchor < 0 || (uint64_t) n + (uint64_t) block_size > n_ctx_seq) {
                continue;
            }

            const int32_t n_draft = dp.n_max >= 0 ? std::min(params.n_max, dp.n_max) : params.n_max;
            if (n_draft <= 0 || n_draft < params.n_min) {
                continue;
            }

            const size_t slot = (size_t) seq_id * ink2_ctx_rows + (size_t) pos_anchor % ink2_ctx_rows;
            if (ink2_ctx_pos[slot] != pos_anchor) {
                LOG_DBG("%s: seq %d: no Inkling2 DSpark anchor f_rnn at pos %d - skipping draft\n",
                        __func__, seq_id, (int) pos_anchor);
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());
            const float * ctx_row = ink2_dev_ring ? nullptr : (ink2_ctx_embd.data() + slot * (size_t) n_embd_dec);
            if (ink2_dev_ring) {
                ring_read_slots[seq_id] = (int32_t) slot;
            }

            i_block_beg[seq_id] = batch_ink.n_tokens;
            n_draft_seq[seq_id] = n_draft;
            max_draft = std::max(max_draft, n_draft);

            // All block_size (8) positions participate in non-causal attention.
            for (int32_t i = 0; i < block_size; ++i) {
                const int32_t idx = batch_ink.n_tokens;
                batch_ink.token   [idx]    = i == 0 ? dp.id_last : mask_token_id;
                batch_ink.pos     [idx]    = n + i;
                batch_ink.n_seq_id[idx]    = 1;
                batch_ink.seq_id  [idx][0] = seq_id;
                batch_ink.logits  [idx]    = (n_seq != 1 || i <= n_draft) ? 1 : 0;
                if (!ink2_dev_ring) {
                    std::memcpy(batch_ink.embd + (size_t) idx * n_embd_dec, ctx_row, (size_t) n_embd_dec * sizeof(float));
                }
                batch_ink.n_tokens++;
            }
        }

        if (batch_ink.n_tokens == 0) {
            return;
        }
        ++n_draft_cycles;

        // INK2-V3 Pattern A: request ONLY draft slots [1..max_draft] across every active block
        // (anchor slot 0 and tail slots max_draft+1..block_size-1 are excluded), so dflash-inkling2
        // slices target->output LM-head to max_draft*nb rows and emits in-graph device argmax directly.
        if (use_dev_argmax && max_draft > 0 && max_draft < block_size) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                const int32_t beg = i_block_beg[seq_id];
                if (beg < 0) {
                    continue;
                }
                for (int32_t i = 0; i < block_size; ++i) {
                    batch_ink.logits[beg + i] = (i >= 1 && i <= max_draft) ? 1 : 0;
                }
            }
        }

        if (ink2_dev_ring) {
            llama_set_ink2_dev_ring_read_slots(ctx_dft, ring_read_slots.data(), (uint32_t) ring_read_slots.size());
        }
        const int ret = llama_decode(ctx_dft, batch_ink);
        if (ink2_dev_ring) {
            llama_set_ink2_dev_ring_read_slots(ctx_dft, nullptr, 0);
        }
        if (ret != 0) {
            LOG_WRN("%s: Inkling2 DSpark draft llama_decode returned %d\n", __func__, ret);
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_block_beg[seq_id] >= 0) {
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, dparams[seq_id].n_past, -1);
                }
            }
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp     = dparams[seq_id];
            auto & result = *dp.result;
            auto * smpl   = smpls[seq_id].get();

            if (dp.dists) {
                dp.dists->clear();
            }

            const int32_t beg     = i_block_beg[seq_id];
            const int32_t n_draft = n_draft_seq[seq_id];

            // Position 0 is the anchor token; slots 1..n_draft are the drafted tokens.
            for (int32_t i = 1; i <= n_draft; ++i) {
                llama_token id = LLAMA_TOKEN_NULL;
                if (use_dev_argmax) {
                    id = llama_get_argmax_ith(ctx_dft, beg + i);
                }
                if (id == LLAMA_TOKEN_NULL) {
                    id = common_sampler_sample(smpl, ctx_dft, beg + i, true);
                    common_sampler_accept(smpl, id, true);
                }
                result.push_back(id);
                if (dp.result_p) { dp.result_p->push_back(common_sampler_get_candidates(smpl, true)->data[0].p); }
            }

            // Drop the temporary draft-block KV cells so the drafter cache holds only
            // target-derived context K/V (matching DS41-B13 & upstream PR #32218).
            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, dp.n_past, -1);

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (!tundra.empty() && !is_other) {
            tundra[seq_id].update((int) n_last_proposed[seq_id], n_accepted);
        }
    }

    bool need_embd() const override {
        return false;
    }
};

void common_speculative_mtp_pack_catchup(
        llama_batch & batch, const llama_batch & batch_in, int32_t n_embd, const float * h_tgt,
        const std::vector<std::vector<float>> & pending_h) {
    common_batch_clear(batch);
    const size_t row_bytes = (size_t) n_embd * sizeof(float);
    std::vector<int32_t> prev_row(pending_h.size(), -1);

    for (int k = 0; k < batch_in.n_tokens; ++k) {
        const llama_seq_id s = batch_in.seq_id[k][0];
        if (s < 0 || (size_t) s >= pending_h.size()) {
            continue;
        }

        const llama_pos pos = batch_in.pos[k];
        common_batch_add(batch, batch_in.token[k], pos, { s }, 0);
        float * h_input = batch.embd + (size_t) (batch.n_tokens - 1) * n_embd;
        if (pos == 0) {
            // After a cold reset there is no predecessor for the first token.
            std::fill_n(h_input, n_embd, 0.0f);
        } else {
            // The previous row of this sequence may be nonadjacent on an accepted tree path.
            const float * h_row = prev_row[s] < 0 ? pending_h[s].data() : h_tgt + (size_t) prev_row[s] * n_embd;
            std::memcpy(h_input, h_row, row_bytes);
        }
        prev_row[s] = k;
    }
}

struct common_speculative_impl_draft_mtp : public common_speculative_impl {
    common_params_speculative_draft params; // reuses the draft-model params slot (ctx_tgt/ctx_dft)

    llama_batch batch;

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd = 0;

    // One MTP draft driver, three modes (set once in the ctor):
    //   is_mem_shared (gemma4): shares the target KV, runs all heads in one graph.
    //   chain_heads (step35): n_mtp_layers trained heads, one per draft step.
    //   neither (qwen35 / qwen35moe): a single trained MTP head.
    int32_t n_mtp_layers  = 1;
    bool    is_mem_shared = false;   // gemma4
    bool    chain_heads   = false;   // derived in the ctor: n_mtp_layers > 1 && !is_mem_shared
    bool    zerocopy_h    = false;
    bool    catchup_output = false;  // qwen4exp without the KV-only graph: the catch-up needs one output row
    std::vector<int32_t> verify_h_indices;

    // Per-sequence cross-batch carryover: pair (h_p, x_{p+1}) at MTP pos p+1.
    // The last h-row of one process() call needs the first token of the NEXT
    // call to pair with, so it's stashed here until that next call fires.
    std::vector<std::vector<float>> pending_h;   // [n_seq][n_embd]

    std::vector<int32_t> i_batch_beg;
    std::vector<int32_t> i_batch_end;

    // Hidden rows from the most recent target verification batch, grouped by seq.
    // Row 0 corresponds to the sampled token, row N to the Nth accepted draft token.
    std::vector<std::vector<float>> verify_h;
    std::vector<int32_t> verify_h_rows;

    std::vector<int>                i_last;
    std::vector<std::vector<float>> chain_h;
    std::vector<llama_token>        batch_tokens;

    common_speculative_impl_draft_mtp(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, n_seq)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "MTP requires ctx_tgt and ctx_dft to be set");

        n_embd = llama_model_n_embd_out(llama_get_model(ctx_dft));
        GGML_ASSERT(n_embd == llama_model_n_embd_out(llama_get_model(ctx_tgt)) &&
                "MTP input row width must match the target h_nextn width");
        n_mtp_layers = std::max(1, (int) llama_model_n_layer_nextn(llama_get_model(ctx_dft)));

        SPC_TRC("%s", "adding speculative implementation 'draft-mtp'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%.2f, n_embd=%d, backend_sampling=%d\n", this->params.n_max, this->params.n_min, this->params.p_min, n_embd, (int) this->params.backend_sampling);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        const int32_t n_b = (int32_t) llama_n_batch(ctx_dft);
        batch = llama_batch_init(/*n_tokens=*/ n_b, /*embd=*/ n_embd, /*n_seq_max=*/ 1);
        // llama_batch_init allocates only one of token/embd; MTP needs both.
        batch_tokens.resize(n_b);
        batch.token = batch_tokens.data();

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        is_mem_shared = llama_get_ctx_other(ctx_dft) == ctx_tgt;
        chain_heads   = n_mtp_layers > 1 && !is_mem_shared;

        if (chain_heads) {
            this->params.n_max = std::min(this->params.n_max, n_mtp_layers);

            chain_h.assign(n_seq, {});
            for (auto & c : chain_h) {
                c.reserve((size_t) (this->params.n_max + 1) * n_embd);
            }
        }

        char arch[64] = {};
        llama_model_meta_val_str(llama_get_model(ctx_dft), "general.architecture", arch, sizeof(arch));
        // Wave 32G: only the K/V of the catch-up is used. With no output row the graph stops after the K/V store, so it
        // skips the dense attention, the MoE and the LM head. LLAMA_MTP_KV_ONLY_CATCHUP=0 (parsed as in
        // llm_graph_context::mtp_kv_only_catchup_enabled) builds the full graph, which qwen4exp runs with one output.
        const char * env_kv_only = std::getenv("LLAMA_MTP_KV_ONLY_CATCHUP");
        const bool   kv_only     = !env_kv_only || env_kv_only[0] == '\0' || std::atoi(env_kv_only) != 0;
        catchup_output = std::strcmp(arch, "qwen4exp") == 0 && !kv_only;
        const char * env = std::getenv("LLAMA_MTP_ZEROCOPY_H");
        if ((!env || std::strcmp(env, "0") != 0) && n_seq == 1 && !chain_heads && !is_mem_shared) {
            zerocopy_h = llama_mtp_zerocopy_init(ctx_tgt, ctx_dft);
        }
        SPC_INF("MTP zero-copy hidden handoff: %s\n", zerocopy_h ? "on" : "off");

        pending_h.assign(n_seq, std::vector<float>(n_embd, 0.0f));

        i_last.assign(n_seq, -1);
        i_batch_beg.assign(n_seq, -1);
        i_batch_end.assign(n_seq, -1);

        verify_h.assign(n_seq, {});
        verify_h_rows.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_mtp() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();

        batch.token = nullptr;
        llama_batch_free(batch);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();

        // draft-vocab context rows are shared by all sequences: only a single sequence may reset them
        if (n_seq == 1) {
            llama_mtp_vocab_reset_ctx(prompt.data(), N);
        } else if (N > 0) {
            const int32_t n_tail = std::min<int32_t>(N, 512);
            llama_mtp_vocab_add_ctx(prompt.data(), 1);
            llama_mtp_vocab_add_ctx(prompt.data() + N - n_tail, n_tail);
        }

        if (N <= 0) {
            return;
        }

        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);

        if (pos_max < N - 1 && !is_mem_shared) {
            SPC_WRN("ctx_dft pos_max=%d < N-1=%d - "
                    "process() hook may not have run on every prefill ubatch "
                    "(need_embd / logits=1 on every prompt position?). "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 1);
        }
    }

    bool process(const llama_batch & batch_in) override {
        if (batch_in.n_tokens <= 0) {
            return true;
        }

        // TODO: how to make it work with vision tokens?
        if (batch_in.token == nullptr || batch_in.embd != nullptr) {
            return true;
        }

        const int32_t n_tokens = batch_in.n_tokens;

        // remember the frist and last batch index for each sequence
        std::fill(i_batch_beg.begin(), i_batch_beg.end(), -1);
        std::fill(i_batch_end.begin(), i_batch_end.end(), -1);

        for (int k = 0; k < n_tokens; ++k) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                GGML_ASSERT(batch_in.n_seq_id[k] == 1);

                if (batch_in.seq_id[k][0] == seq_id) {
                    i_batch_end[seq_id] = k;
                    if (i_batch_beg[seq_id] < 0) {
                        i_batch_beg[seq_id] = k;
                    }
                }
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        // if kv is shared with target (e.g Gemma4), then we can skip this catch-up decode
        if (!is_mem_shared) {
            if (zerocopy_h) {
                // a previous catch-up without outputs may still be reading the device rows written below
                llama_synchronize(ctx_dft);
                common_batch_clear(batch);
                int32_t prev_row = -1;
                for (int k = 0; k < n_tokens; ++k) {
                    if (batch_in.seq_id[k][0] != 0) {
                        continue;
                    }
                    common_batch_add(batch, batch_in.token[k], batch_in.pos[k], { 0 }, false);
                    llama_mtp_copy_h(ctx_dft, batch.n_tokens - 1, ctx_tgt,
                            batch_in.pos[k] == 0 ? -2 : prev_row);
                    prev_row = k;
                }
            } else {
                common_speculative_mtp_pack_catchup(batch, batch_in, n_embd,
                        llama_get_embeddings_nextn(ctx_tgt), pending_h);
            }
            if (catchup_output && batch.n_tokens > 0) {
                batch.logits[batch.n_tokens - 1] = true;
            }

            auto * mem_dft = llama_get_memory(ctx_dft);

            bool ok = true;
            for (int head = 0; head < n_mtp_layers; ++head) {
                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340/changes#r3413498544
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        if (i_batch_beg[seq_id] < 0) {
                            continue;
                        }
                        llama_memory_seq_rm(mem_dft, seq_id, batch_in.pos[i_batch_beg[seq_id]], -1);
                    }
                    llama_set_nextn_layer_offset(ctx_dft, head);
                }

                const int32_t rc = llama_decode(ctx_dft, batch);
                if (rc != 0) {
                    SPC_ERR("llama_decode(ctx_dft) head=%d failed rc=%d (pos=%d)\n",
                            head, (int) rc, (int) batch_in.pos[0]);
                    ok = false;
                    break;
                }
            }

            if (chain_heads) {
                llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
            }
            if (!ok) {
                return false;
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }

            std::vector<int32_t> rows;
            for (int32_t k = i_batch_beg[seq_id]; k <= i_batch_end[seq_id]; ++k) {
                if (batch_in.seq_id[k][0] == seq_id) {
                    rows.push_back(k);
                }
            }
            const int32_t n_rows = (int32_t) rows.size();
            verify_h_rows[seq_id] = n_rows;
            if (zerocopy_h) {
                verify_h_indices = rows;
                llama_mtp_copy_h(ctx_tgt, -1, ctx_tgt, rows.back());
                continue;
            }
            verify_h[seq_id].resize((size_t) n_rows * n_embd);

            for (int32_t i = 0; i < n_rows; ++i) {
                const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, rows[i]);
                std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
            }

            std::memcpy(pending_h[seq_id].data(),
                    verify_h[seq_id].data() + (size_t) (n_rows - 1) * n_embd, row_bytes);
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        common_batch_clear(batch);

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        // AK-DTREE-1: per seq, per drafted position, the top candidates (id, logit) of the MTP head
        std::vector<std::vector<std::vector<std::pair<llama_token, float>>>> tree_cands(n_seq);

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());
            llama_mtp_vocab_add_ctx(&dp.id_last, 1);

            common_batch_add(batch, dp.id_last, dp.n_past, { seq_id }, true);
            if (zerocopy_h) {
                // the catch-up of process() has no outputs, so nothing has waited for it yet: it reads the row
                // overwritten here, and the copy runs on another stream
                llama_synchronize(ctx_dft);
                llama_mtp_copy_h(ctx_dft, batch.n_tokens - 1, params.ctx_tgt, -1);
            } else {
                std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd, pending_h[seq_id].data(), row_bytes);
            }

            i_last[seq_id] = batch.n_tokens - 1;

            if (chain_heads) {
                chain_h[seq_id].assign(pending_h[seq_id].begin(), pending_h[seq_id].end());
            }
        }

        int i = 0;

        while (n_drafting > 0) {
            // each step decodes under a different head, i.e. a different decoder layer, and
            // KV is per layer. process() filled this layer's KV only for positions < n_past
            // (prompt + accepted prefix) — nothing in the draft region yet. so reset the
            // draft region (the seq_rm lower bound is n_past, leaving the prompt KV intact)
            // and select head i so it rebuilds its own layer's KV there; decoding just the
            // latest token would leave its attention reading cells only another head wrote.
            if (chain_heads) {
                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        llama_memory_seq_rm(mem_dft, seq_id, dparams[seq_id].n_past, -1);
                    }
                }
                llama_set_nextn_layer_offset(ctx_dft, i);
            }

            int ret = llama_decode(ctx_dft, batch);
            if (ret != 0) {
                SPC_ERR("llama_decode[%d] returned %d\n", i, ret);
                break;
            }

            // rebuild the batch for the next step: the growing-KV paths re-add only the
            // new token (the KV already holds the prefix), while chained heads re-add the
            // whole prefix at the next head. dropped sequences are simply not re-added.
            common_batch_clear(batch);

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_last[seq_id], true);
                const float * h_row = zerocopy_h ? nullptr : llama_get_embeddings_nextn_ith(ctx_dft, i_last[seq_id]);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                // OPT-170: zero string formatting unless debug logging is active
                for (int k = 0; LOG_LEVEL_DEBUG <= common_log_get_verbosity_thold() && k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = cur_p->data[0].id;

                {
                    const auto & dpt = dparams.at(seq_id);
                    // SPEC-DTREE-SAMPLED-V2: LLAMA_DTREE_SAMPLED=1 also collects the alternatives at T > 0 (top of the
                    // drafter's own candidates; the target-side walk samples them, so any proposal set is lossless)
                    if (dpt.tree_alts && dpt.tree_nodes > 0 && (dpt.temperature <= 0.0f || common_dtree_sampled_enabled()) &&
                        cur_p->size >= 2) {
                        std::vector<std::pair<llama_token, float>> c;
                        for (int k = 0; k < std::min(4, (int) cur_p->size); ++k) {
                            c.emplace_back(cur_p->data[k].id, cur_p->data[k].logit);
                        }
                        tree_cands[seq_id].push_back(std::move(c));
                    }
                }

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);
                if (dp.result_p) { dp.result_p->push_back(cur_p->data[0].p); }

                if (params.n_max <= (int) result.size() ||
                        (dp.n_max_cafe3 > 0 && dp.n_max_cafe3 <= (int) result.size())) { // CAFE-3 cap (off: -1)
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340#discussion_r3448031546
                    chain_h[seq_id].insert(chain_h[seq_id].end(), h_row, h_row + n_embd);

                    const int n_rows = (int) result.size() + 1; // id_last + tokens drafted so far
                    for (int t = 0; t < n_rows; ++t) {
                        const llama_token tok = (t == 0) ? dp.id_last : result[t - 1];
                        common_batch_add(batch, tok, dp.n_past + t, { seq_id }, t == n_rows - 1);
                        std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd,
                                    chain_h[seq_id].data() + (size_t) t * n_embd, row_bytes);
                    }
                } else if (is_mem_shared) {
                    // note: with shared memory (e.g. Gemma4 assistants) we use the same position for all draft tokens
                    // ref: https://github.com/huggingface/transformers/blob/effde20942e3f82a1b97449f60b3a48c5ff96145/docs/source/en/model_doc/gemma4_assistant.md?plain=1#L36-L37
                    common_batch_add(batch, id, dp.n_past, { seq_id }, true);
                    std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd, h_row, row_bytes);
                } else {
                    common_batch_add(batch, id, dp.n_past + i + 1, { seq_id }, true);
                    if (zerocopy_h) {
                        llama_mtp_copy_h(ctx_dft, batch.n_tokens - 1, ctx_dft, 0);
                    } else {
                        std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd, h_row, row_bytes);
                    }
                }

                i_last[seq_id] = batch.n_tokens - 1;
            }

            if (batch.n_tokens == 0) {
                break;
            }

            ++i;
        }

        if (chain_heads) {
            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.tree_alts) {
                dp.tree_alts->clear();
            }
            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
                continue;
            }

            // AK-DTREE-1: MTP drafts one path autoregressively, so an alternative can only take a rank-1/2
            // candidate of the MTP head at its branch position; the scores are not conditioned on the branch
            // (the head never saw it), so its continuation is the main path's suffix. Verification is exact
            // either way; this only bounds how good the alternatives are.
            const int32_t D = (int32_t) dp.result->size();
            auto & tc = tree_cands[seq_id];
            if (dp.tree_alts && dp.tree_nodes > 0 && D > 0 && (int32_t) tc.size() >= D) {
                int32_t K = 1 << 30;
                for (int32_t j = 0; j < D; ++j) {
                    K = std::min(K, (int32_t) tc[j].size());
                }
                std::vector<float> sc((size_t) D * K);
                for (int32_t j = 0; j < D; ++j) {
                    for (int32_t k = 0; k < K; ++k) {
                        sc[(size_t) j * K + k] = tc[j][k].second;
                    }
                }
                const common_dtree_scores_fn scores = [&](int32_t j, int32_t) { return sc.data() + (size_t) j * K; };
                const bool greedy = common_dtree_policy() == 1; // DTREE-TREE-QUALITY, see the DFlash2 reader
                const auto paths = greedy ? common_dtree_build_greedy(D, K, scores, dp.tree_nodes, true)
                                          : common_dtree_build_paths(D, K, scores, dp.tree_nodes, COMMON_DTREE_MAX_PATHS);
                if (greedy && !paths.empty() && paths[0].size() < dp.result->size()) {
                    dp.result->resize(paths[0].size());
                }
                for (size_t p = 1; p < paths.size(); ++p) {
                    llama_tokens alt;
                    for (size_t j = 0; j < paths[p].size(); ++j) {
                        alt.push_back(tc[j][paths[p][j]].first);
                    }
                    dp.tree_alts->push_back(std::move(alt));
                }
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_h_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_h = std::min<int32_t>(n_accepted, n_rows - 1);
        if (zerocopy_h) {
            llama_mtp_copy_h(params.ctx_tgt, -1, params.ctx_tgt, verify_h_indices.at(i_h));
            return;
        }
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        std::memcpy(pending_h[seq_id].data(), verify_h[seq_id].data() + (size_t) i_h * n_embd, row_bytes);
    }

    bool need_embd() const override {
        return false;
    }

    bool need_embd_nextn() const override {
        return true;
    }
};

void common_speculative_suffix_v5::reset() {
    history.clear();
    states.clear();
    states.emplace_back();
    tail = 0;
    match_len = 0;
    match_pos = 0;
}

void common_speculative_suffix_v5::append(llama_token token) {
    const size_t pos = history.size();
    const int32_t cur = (int32_t) states.size();
    states.emplace_back();
    states[cur].len = states[tail].len + 1;
    states[cur].end = pos;
    int32_t p = tail;
    while (p >= 0 && states[p].next.count(token) == 0) {
        states[p].next[token] = cur;
        p = states[p].link;
    }
    if (p < 0) {
        states[cur].link = 0;
    } else {
        const int32_t q = states[p].next.at(token);
        if (states[p].len + 1 == states[q].len) {
            states[cur].link = q;
        } else {
            const int32_t clone = (int32_t) states.size();
            // Copy before emplacing: growth can invalidate references into states.
            state copy = states[q];
            copy.len = states[p].len + 1;
            states.push_back(std::move(copy));
            while (p >= 0) {
                auto it = states[p].next.find(token);
                if (it == states[p].next.end() || it->second != q) {
                    break;
                }
                it->second = clone;
                p = states[p].link;
            }
            states[q].link = states[cur].link = clone;
        }
    }
    // The suffix link is the longest suffix with an earlier occurrence.
    const int32_t suffix = states[cur].link;
    match_len = states[suffix].len;
    match_pos = states[suffix].end;
    // Capture the previous occurrence before marking the current suffixes.
    // Updating end positions costs O(number of suffix links), separately from drafting.
    for (p = suffix; p > 0; p = states[p].link) {
        states[p].end = pos;
    }
    tail = cur;
    history.push_back(token);
}

void common_speculative_suffix_v5::sync(const llama_tokens & prompt, llama_token last) {
    const size_t size = prompt.size() + 1;
    if (states.empty()) {
        reset();
    }
    const size_t common = std::min(history.size(), prompt.size());
    const bool prefix = history.size() <= size &&
        std::equal(history.begin(), history.begin() + common, prompt.begin()) &&
        (history.size() <= prompt.size() || history.back() == last);
    if (!prefix) {
        reset();
    }
    while (history.size() < prompt.size()) {
        append(prompt[history.size()]);
    }
    if (history.size() < size) {
        append(last);
    }
}

void common_speculative_suffix_v5::draft(int32_t n_max, llama_tokens & result, size_t min_match) const {
    result.clear();
    if (n_max <= 0 || match_len < std::max<size_t>(2, min_match)) {
        return;
    }
    const size_t start = match_pos + 1;
    // Short matches are weak evidence: draft at most twice the matched length.
    const size_t cap = match_len < 8 ? std::min<size_t>((size_t) n_max, 2*match_len) : (size_t) n_max;
    const size_t count = std::min(cap, history.size() - start);
    result.insert(result.end(), history.begin() + start, history.begin() + start + count);
}

// Default 4 avoids drafting on common token pairs in novel text.
// LLAMA_SPEC_SUFFIX_MIN_MATCH overrides it; values that are not integers >= 2 are ignored.
static size_t common_speculative_suffix_v5_min_match() {
    const char * env = std::getenv("LLAMA_SPEC_SUFFIX_MIN_MATCH");
    if (env) {
        char * end = nullptr;
        const long value = std::strtol(env, &end, 10);
        if (end != env && *end == '\0' && value >= 2) {
            return (size_t) value;
        }
    }
    return 4;
}

struct common_speculative_impl_suffix_v5 : public common_speculative_impl {
    int32_t n_max;
    size_t min_match;
    std::vector<common_speculative_suffix_v5> cursors;

    common_speculative_impl_suffix_v5(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_SUFFIX_V5, n_seq)
        , n_max(params.draft.n_max)
        , min_match(common_speculative_suffix_v5_min_match())
        , cursors(n_seq) {}

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        cursors[seq_id].reset();
    }

    bool process(const llama_batch & /*batch*/) override { return true; }
    bool need_embd() const override { return false; }
    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {}

    void draft(common_speculative_draft_params_vec & dparams) override {
        for (size_t i = 0; i < dparams.size(); ++i) {
            auto & dp = dparams[i];
            if (!dp.drafting) {
                continue;
            }
            cursors[i].sync(*dp.prompt, dp.id_last);
            cursors[i].draft(dp.n_max >= 0 ? std::min(n_max, dp.n_max) : n_max, *dp.result, min_match);
            if (dp.dists) {
                dp.dists->clear();
            }
        }
    }
};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_impl_ngram_simple : public common_speculative_impl {
    common_params_speculative_ngram_map params;

    // shared across all sequences
    common_ngram_simple_config config;

    // OPT-302 (W64-04): per-sequence incremental n-gram index (used only with LLAMA_W64_NGRAM_FAST=1)
    std::vector<common_ngram_simple_index> index;

    common_speculative_impl_ngram_simple(
            const common_params_speculative & params, uint32_t n_seq,
            common_ngram_simple_config config)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq)
        , params(params.ngram_simple)
        , config(config)
        , index(n_seq)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-simple'\n");
        SPC_TRC("- size_n=%d, size_m=%d, min_hits=%d\n",
                this->params.size_n, this->params.size_m, this->params.min_hits);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        // OPT-302: new history -> drop the index (rebuilt lazily on the next draft)
        if (seq_id >= 0 && (size_t) seq_id < index.size()) {
            index[seq_id].reset();
        }
    }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        const bool fast = common_ngram_map_fast_enabled();
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            *dp.result = fast ? common_ngram_simple_draft_indexed(config, index[seq_id], *dp.prompt, dp.id_last)
                              : common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }

    bool need_embd() const override {
        return false;
    }
};

struct common_speculative_impl_ngram_map_k : public common_speculative_impl {
    // n_seq configs
    std::vector<common_ngram_map> config;

    common_speculative_impl_ngram_map_k(
            const common_ngram_map & config,
            uint32_t n_seq)
        : common_speculative_impl(config.key_only ? COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K
            : COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, n_seq)
    {
        for (uint32_t i = 0; i < n_seq; i++) {
            this->config.push_back(config);
        }

        SPC_TRC("adding speculative implementation '%s'\n", common_speculative_type_to_str(this->type).c_str());
        SPC_TRC("- size_key=%d, size_value=%d, key_only=%d, min_hits=%d\n",
                config.size_key, config.size_value, config.key_only, config.min_hits);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        GGML_ASSERT(seq_id < (llama_seq_id) n_seq);

        common_ngram_map_begin(config[seq_id], prompt);
    }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_ngram_map_draft(config[seq_id], *dp.prompt, dp.id_last, *dp.result);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        GGML_ASSERT((seq_id < (llama_seq_id) config.size()));

        if (is_other) {
            return;
        }

        common_ngram_map_accept(config[seq_id], n_accepted);
    }

    bool need_embd() const override {
        return false;
    }
};

struct common_speculative_impl_ngram_mod : public common_speculative_impl {
    common_params_speculative_ngram_mod params;

    // shared across all sequences
    common_ngram_mod mod;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    struct seq_info {
        // the last position in the prompt that was added to the ngram container
        size_t i_last = 0;

        // length of the last drafted n-gram (number of tokens returned by draft)
        size_t n_draft_last = 0;

        // consecutive accept rounds with low acceptance fraction (< 0.5)
        int n_low = 0;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_mod(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, n_seq)
        , params(params.ngram_mod)
        , mod(params.ngram_mod.n_match, 4*1024*1024)
        , verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));

        SPC_TRC("%s", "adding speculative implementation 'ngram-mod'\n");
        SPC_TRC("- n_match=%d, n_max=%d, n_min=%d\n",
                this->params.n_match, this->params.n_max, this->params.n_min);
        SPC_TRC("- mod size=%zu (%.3f MB)\n",
                mod.size(), (float)(mod.size_bytes())/1024/1024);

        if (this->params.n_match < 16) {
            SPC_WRN("ngram_mod n_match=%d is too small - poor quality is possible, "
                    "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", this->params.n_match);
        }

        sinfos.resize(n_seq);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & sinfo = sinfos[seq_id];

        sinfo.i_last = 0;
        sinfo.n_draft_last = 0;

        const size_t n = mod.get_n();
        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        sinfo.i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        SPC_TRC("ngram_mod occupancy = %zu/%zu (%.2f)\n", mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            SPC_WRN("ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", f, f_thold);

            mod.reset();
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        sinfo.n_draft_last = 0;

        const size_t cur_len = prompt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in chunks
        if (sinfo.i_last + 32 < cur_len) {
            for (size_t i = sinfo.i_last; i < cur_len - n; ++i) {
                mod.add(prompt.data() + i);
            }

            sinfo.i_last = cur_len - n;
        }

        result.resize(n + params.n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt.at(cur_len - n + 1 + i);
        }
        result[n - 1] = dparams.id_last;

        for (int i = 0; i < params.n_max; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // store length of drafted n-gram for later acceptance analysis
        sinfo.n_draft_last = result.size();
    }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other) {
            return;
        }

        auto & sinfo = sinfos[seq_id];

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)sinfo.n_draft_last;
            if (f_acc < 0.25) {
                sinfo.n_low++;
                if (sinfo.n_low >= 5) {
                    if (verbose) {
                        SPC_TRC("low acceptance streak (%d) - resetting ngram_mod\n", sinfo.n_low);
                    }

                    mod.reset();
                    sinfo.n_low = 0;
                    sinfo.i_last = 0;
                }
            } else {
                sinfo.n_low = 0;
            }
        }
    }

    bool need_embd() const override {
        return false;
    }
};

struct common_speculative_impl_ngram_cache : public common_speculative_impl {
    common_params_speculative_ngram_cache params;

    uint16_t n_draft;

    bool save_dynamic;
    bool save_static;

    struct seq_info {
        size_t cache_size = 0; // number of tokens in n-gram cache

        common_ngram_cache ngram_cache_context;
        common_ngram_cache ngram_cache_dynamic;
        common_ngram_cache ngram_cache_static;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_cache(
            const common_params_speculative & params,
            uint32_t n_seq,
            uint16_t n_draft,
            const std::string & path_static,
            const std::string & path_dynamic,
            bool save_dynamic,
            bool save_static)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, n_seq)
        , params(params.ngram_cache)
        , n_draft(n_draft)
        , save_dynamic(save_dynamic)
        , save_static(save_static)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-cache'\n");
        SPC_TRC("- n_draft=%d, cache_static=%s, cache_dynamic=%s\n",
                n_draft,
                path_static.empty() ? "none" : path_static.c_str(),
                path_dynamic.empty() ? "none" : path_dynamic.c_str());

        sinfos.resize(n_seq);

        if (!path_static.empty()) {
            try {
                auto ngram_cache_static = common_ngram_cache_load(path_static);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_static = ngram_cache_static;
                }
            } catch (...) {
                SPC_ERR("failed to open static lookup cache: %s", path_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!path_dynamic.empty()) {
            try {
                auto ngram_cache_dynamic = common_ngram_cache_load(path_dynamic);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_dynamic = ngram_cache_dynamic;
                }
            } catch (...) {
                SPC_ERR("failed to open dynamic lookup cache: %s", path_dynamic.c_str());
                GGML_ABORT("Couldn't read dynamic lookup cache");
            }
        }
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        if (sinfo.cache_size < prompt.size() + 1) {
            llama_tokens tokens_new;
            tokens_new.reserve(prompt.size() + 1 - sinfo.cache_size);
            for (size_t j = sinfo.cache_size; j < prompt.size(); ++j) {
                tokens_new.push_back(prompt[j]);
            }
            tokens_new.push_back(dparams.id_last); // add the last token

            // Update context ngram cache with new dparams.prompt:
            common_ngram_cache_update(
                    sinfo.ngram_cache_context,
                    LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    tokens_new, tokens_new.size(), false);
            sinfo.cache_size = prompt.size() + 1;
        }

        llama_tokens inp;
        inp.reserve(prompt.size() + 1);
        for (size_t j = 0; j < prompt.size(); ++j) {
            inp.push_back(prompt[j]);
        }
        inp.push_back(dparams.id_last);

        result.push_back(dparams.id_last);

        common_ngram_cache_draft(
                inp, result, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                sinfo.ngram_cache_context,
                sinfo.ngram_cache_dynamic,
                sinfo.ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }

    bool need_embd() const override {
        return false;
    }
};

struct common_speculative {
    common_speculative_draft_params_vec dparams;

    // list of implementations to use and their states
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // which implementaion was used for a given seq_id
    std::vector<common_speculative_impl *> impl_last;

    // CAFE-3 online chain-width controller (default off: LLAMA_CAFE3_ADAPTIVE=1)
    struct cafe3_seq {
        common_cafe3_ctrl ctrl;
        bool    pending  = false;
        bool    in_round = false;
        int     sel      = -1;
        int     drafted  = 0;
        int     accepted = 0;
        int64_t t0       = 0;
        double  prefix   = -1.0;  // prefix length at round start (de-trending)
        int     allowed  = -1;    // SPEC-CONF.1 confidence cut width (-1: not cut)
        bool    own_p    = false; // result_p points at probs for this call
        std::vector<float> probs = {};
    };
    bool cafe3_on = false;
    int  cafe3_max_w = 0;
    std::vector<cafe3_seq> cafe3;
    std::vector<uint64_t>  cafe3_sel_hist; // rounds per selected cap
    uint64_t cafe3_n_probe = 0;
    double   cafe3_conf_min = 0.0;
    uint64_t cafe3_n_conf_cut = 0;
};

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static common_speculative_impl_ngram_cache create_state_ngram_cache(
        const common_speculative_config & config,
        uint32_t n_seq,
        const std::string & path_static,
        const std::string & path_dynamic) {
    uint16_t n_draft = 8; // TODO get from config?

    // TODO bool param in common/common.h to set save_static/save_dynamic?
    bool save_static = false;
    bool save_dynamic = false;

    common_speculative_impl_ngram_cache state(config.params, n_seq, n_draft, path_static, path_dynamic, save_static, save_dynamic);

    return state;
}

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;

    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<common_speculative_type> types;
        types.reserve(COMMON_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < COMMON_SPECULATIVE_TYPE_COUNT; i++) {
            types.push_back((common_speculative_type) i);
        }
        return common_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:          return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:  return "draft-simple";
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:  return "draft-eagle3";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:     return "draft-mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:  return "draft-dflash";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:  return "draft-dspark";
        case COMMON_SPECULATIVE_TYPE_SUFFIX_V5:     return "suffix-v5";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:  return "ngram-simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:   return "ngram-map-k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: return "ngram-map-k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:     return "ngram-mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:   return "ngram-cache";
        case COMMON_SPECULATIVE_TYPE_DRAFT_TREE:    return "draft-tree";
        default:                                    return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());

    for (const auto & name : names) {
        auto type = common_speculative_type_from_name_map.find(name);
        if (type != common_speculative_type_from_name_map.end()) {
            if (type->second == COMMON_SPECULATIVE_TYPE_NONE) {
                return std::vector<common_speculative_type> { COMMON_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }

    return types;
}

common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (size_t i = 0; i < configs.size(); i++) {
        result |= (1u << configs[i]);
    }
    return result;
}

int32_t common_speculative_n_max(const common_params_speculative * spec) {
    int32_t n_max = 0;

    for (const auto type : spec->types) {
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_SUFFIX_V5:
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_TREE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
                n_max = std::max(n_max, std::max(0, spec->draft.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                n_max = std::max(n_max, (int32_t) spec->ngram_simple.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k4v.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
                n_max = std::max(n_max, std::max(0, spec->ngram_mod.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                n_max = std::max(n_max, (int32_t) 8);
                break;
            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }

    return n_max;
}

void common_speculative_cap_draft(llama_tokens & draft, std::vector<common_speculative_token_dist> * dists, int32_t cap) {
    if (cap < 0 || (int32_t) draft.size() <= cap) {
        return;
    }
    // dists[i] belongs to draft[i]: truncate the prefix-aligned pair together (only when they were aligned)
    if (dists && dists->size() == draft.size()) {
        dists->resize(cap);
    }
    draft.resize(cap);
}

int32_t common_speculative_conf_budget(const common_params_speculative * spec) {
    if (spec && spec->conf_budget > 0) {
        return spec->conf_budget;
    }
    const char * env = getenv("LLAMA_SPEC_CONF_BUDGET");
    if (env && *env) {
        const int v = atoi(env);
        return v > 0 ? v : 0;
    }
    return 0;
}

int32_t common_speculative_ngram_mod_width(const common_params_speculative * spec) {
    // 0 => not widened (legacy: every impl capped by draft.n_max)
    if (!spec->ngram_mod.n_max_set || spec->draft.n_max <= 0) {
        return 0;
    }
    if (std::find(spec->types.begin(), spec->types.end(), COMMON_SPECULATIVE_TYPE_NGRAM_MOD) == spec->types.end()) {
        return 0;
    }
    return std::max(0, spec->ngram_mod.n_max);
}

common_params common_base_params_to_speculative(const common_params & params) {
    const bool has_draft = params.speculative.has_dft();

    const auto & params_spec = params.speculative.draft;
    common_params result = params;
    // the drafter context never sees the tree's alternative sequences (AK-DTREE-1)
    result.speculative.draft_tree_nodes = 0;

    if (has_draft) {
        result.devices               = params_spec.devices;
        result.model                 = params_spec.mparams;
        result.n_gpu_layers          = params_spec.n_gpu_layers;
        result.tensor_buft_overrides = params_spec.tensor_buft_overrides;

        if (params_spec.cpuparams.n_threads > 0) {
            result.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
            result.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
        }
    }

    result.cache_type_k  = params_spec.cache_type_k;
    result.cache_type_v  = params_spec.cache_type_v;
    result.n_outputs_max = params.n_parallel;
    if (std::find(params.speculative.types.begin(),
                  params.speculative.types.end(),
                  COMMON_SPECULATIVE_TYPE_DRAFT_TREE) != params.speculative.types.end()) {
        result.n_outputs_max = std::max(result.n_outputs_max, (int32_t) SPEC_TREE_MAX_SEQS);
    }

    // the MoE cache is only used by the target context
    result.moe_cache_size = 0;

    const bool has_block_draft = std::any_of(
            params.speculative.types.begin(), params.speculative.types.end(),
            [](common_speculative_type type) {
                return type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH ||
                       type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
            });
    if (has_block_draft) {
        const int32_t per_seq = std::max(1, params_spec.n_max + 1);
        result.n_outputs_max = std::max(result.n_outputs_max, params.n_parallel * per_seq);
        result.n_batch  = std::max(result.n_batch,  result.n_outputs_max);
        result.n_ubatch = std::max(result.n_ubatch, result.n_outputs_max);
    }

    return result;
}

struct common_speculative_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top
    llama_model_ptr   model;
    llama_context_ptr context;
};

common_speculative_init_result::common_speculative_init_result(
    common_params & params,
      llama_model * model_tgt,
    llama_context * ctx_tgt) :
    pimpl(new impl{}) {
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp = std::find(params.speculative.types.begin(),
                                    params.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();
    GGML_ASSERT(has_draft || spec_mtp);

    auto cparams = common_context_params_to_llama(params);

    // the MoE cache is only used by the target context
    cparams.moe_cache_size = 0;

    if (spec_mtp) {
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    }

    if (std::find(params.speculative.types.begin(),
                  params.speculative.types.end(),
                  COMMON_SPECULATIVE_TYPE_DRAFT_TREE) != params.speculative.types.end()) {
        cparams.n_seq_max = std::max(cparams.n_seq_max, SPEC_TREE_MAX_SEQS);
        cparams.n_outputs_max = std::max(cparams.n_outputs_max, cparams.n_seq_max);
        cparams.kv_unified = true;
    }

    // note: for small models maybe we can set this to the maximum possible draft from all speculative types
    //       the extra memory for small models is likely negligible?
    cparams.n_rs_seq  = 0;
    cparams.ctx_other = ctx_tgt;

    std::string model_path;
    if (has_draft) {
        model_path = params.speculative.draft.mparams.path;
        LOG_TRC("%s: loading draft model '%s'\n", __func__, model_path.c_str());

        auto params_dft = params;
        params_dft.devices               = params.speculative.draft.devices;
        params_dft.model                 = params.speculative.draft.mparams;
        params_dft.n_gpu_layers          = params.speculative.draft.n_gpu_layers;
        params_dft.tensor_buft_overrides = params.speculative.draft.tensor_buft_overrides;
        if (params_dft.split_mode == LLAMA_SPLIT_MODE_TENSOR) {
            // the drafter must never create a Meta tensor-split device; --device-draft is still honoured
            params_dft.split_mode = LLAMA_SPLIT_MODE_LAYER;
        }
        if (params.speculative.draft.cpuparams.n_threads > 0) {
            params_dft.cpuparams.n_threads       = params.speculative.draft.cpuparams.n_threads;
            params_dft.cpuparams_batch.n_threads = params.speculative.draft.cpuparams_batch.n_threads;
        }

        auto mparams_dft = common_model_params_to_llama(params_dft);
        mparams_dft.model_shared = model_tgt;
        llama_model * model_dft = llama_model_load_from_file(model_path.c_str(), mparams_dft);
        if (model_dft == NULL) {
            LOG_ERR("%s: failed to load draft model, '%s'\n", __func__, model_path.c_str());
            return;
        }

        pimpl->model.reset(model_dft);

        // Inkling-2 DSpark multi-sequence drafting sets batch_ink.logits[idx] = 1 for all block_size (8)
        // positions per sequence (see draft_inkling2_dspark), which exceeds n_seq * (n_max + 1) when
        // n_seq > 1 and n_max + 1 < block_size. Reserve n_seq_max * block_size outputs/batch before init.
        const int32_t dspark_bs = llama_model_dspark_block_size(model_dft);
        if (dspark_bs > 0) {
            const uint32_t need = (uint32_t) dspark_bs * std::max<uint32_t>(1, cparams.n_seq_max);
            cparams.n_outputs_max = std::max(cparams.n_outputs_max, need);
            cparams.n_batch       = std::max(cparams.n_batch,       need);
            cparams.n_ubatch      = std::max(cparams.n_ubatch,      need);
            if (llama_model_dspark_is_inkling2(model_dft) && cparams.n_seq_max > 1 &&
                    ink2_dspark_batch_slots_mode() == 1 && !cparams.kv_unified) {
                cparams.kv_unified = true;
                LOG_INF("%s: %s: enabling unified KV on ctx_dft (n_seq_max=%u)\n",
                        __func__, k_ink2_dspark_v3_batch_marker, cparams.n_seq_max);
            }
        }

        llama_context * ctx_dft = llama_init_from_model(model_dft, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }
        // DF2-DRAFT-SHARED-COMPUTE-BUF-1: no-op unless LLAMA_SHARE_COMPUTE_BUFFERS=1
        if (ctx_tgt != nullptr && llama_attach_shared_compute_buffers(ctx_dft, ctx_tgt)) {
            LOG_INF("%s: draft context shares the target compute buffers\n", __func__);
        }

        pimpl->context.reset(ctx_dft);
    } else if (spec_mtp) {
        model_path = params.model.path;

        LOG_TRC("%s: creating MTP draft context against the target model '%s'\n", __func__, model_path.c_str());

        llama_context * ctx_dft = llama_init_from_model(model_tgt, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }
        // DF2-DRAFT-SHARED-COMPUTE-BUF-1: no-op unless LLAMA_SHARE_COMPUTE_BUFFERS=1
        if (ctx_tgt != nullptr && llama_attach_shared_compute_buffers(ctx_dft, ctx_tgt)) {
            LOG_INF("%s: draft context shares the target compute buffers\n", __func__);
        }

        pimpl->context.reset(ctx_dft);
    }
}

common_speculative_init_result::~common_speculative_init_result() = default;

llama_model * common_speculative_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_speculative_init_result::context() {
    return pimpl->context.get();
}

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt) {
    return std::make_unique<common_speculative_init_result>(params, model_tgt, ctx_tgt);
}

// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq) {
    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        uint32_t enabled_configs = common_get_enabled_speculative_configs(params.types);

        bool has_draft_simple = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE));
        bool has_draft_eagle3 = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3)) && params.draft.ctx_dft != nullptr;
        bool has_draft_mtp    = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_MTP))    && params.draft.ctx_dft != nullptr;
        bool has_draft_tree   = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_TREE))   && params.draft.ctx_dft != nullptr;
        bool has_draft_dflash = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)) && params.draft.ctx_dft != nullptr;
        bool has_draft_dspark = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)) && params.draft.ctx_dft != nullptr;



        bool has_ngram_cache   = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_CACHE));
        bool has_ngram_simple  = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE));
        bool has_ngram_map_k   = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K));
        bool has_ngram_map_k4v = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V));
        bool has_ngram_mod     = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_MOD));

        // when adding a new type - update here the logic above
        static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 13);

        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        if (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_SUFFIX_V5)) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_SUFFIX_V5, params));
        }
        if (has_ngram_simple) {
            // This implementation can guess a lot of tokens without any draft model.
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, params));
        }
        if (has_ngram_map_k) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K, params));
        }
        if (has_ngram_map_k4v) {
            // This implementation can guess tokens with high acceptance rate but is more expensive.
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, params));
        }
        if (has_ngram_mod) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, params));
        }
        if (has_ngram_cache) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, params));
        }
        if (has_draft_simple) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, params));
        }
        if (has_draft_eagle3) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, params));
        }
        if (has_draft_mtp) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, params));
        }
        if (has_draft_tree) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_TREE, params));
        }
        if (has_draft_dflash) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH, params));
        }
        if (has_draft_dspark) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK, params));
        }
    }

    std::vector<std::unique_ptr<common_speculative_impl>> impls = {};

    for (const common_speculative_config & config : configs) {
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_SUFFIX_V5: {
                impls.push_back(std::make_unique<common_speculative_impl_suffix_v5>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_simple>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_eagle3>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_TREE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_tree>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(
                        config.params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram = */ ngram_size_key,
                    /* .size_mgram = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_impl_ngram_simple>(
                    /* .params = */ config.params,
                    /* .n_seq  = */ n_seq,
                    /* .state  = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k4v), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_mod>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                auto state = create_state_ngram_cache(
                        config, n_seq,
                        params.ngram_cache.lookup_cache_static,
                        params.ngram_cache.lookup_cache_dynamic);
                impls.push_back(std::make_unique<common_speculative_impl_ngram_cache>(state));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        SPC_TRC("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    auto * result = new common_speculative {
        /* .dparams   = */ common_speculative_draft_params_vec(n_seq),
        /* .impls     = */ std::move(impls),
        /* .impl_last = */ std::vector<common_speculative_impl *>(n_seq, nullptr),
        /* .cafe3_on  = */ false,
        /* .cafe3_max_w = */ 0,
        /* .cafe3     = */ {},
        /* .cafe3_sel_hist = */ {},
        /* .cafe3_n_probe = */ 0,
        /* .cafe3_conf_min = */ 0.0,
        /* .cafe3_n_conf_cut = */ 0,
    };

    if (common_cafe3_ctrl::env_enabled()) {
        const auto t0 = result->impls.front()->type;
        if (t0 == COMMON_SPECULATIVE_TYPE_DRAFT_MTP || t0 == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH ||
                t0 == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) {
            result->cafe3_on    = true;
            result->cafe3_max_w = std::max(1, std::min(64, params.draft.n_max));
            result->cafe3.resize(n_seq);
            result->cafe3_conf_min = common_cafe3_ctrl::env_conf_min();
            for (auto & cs : result->cafe3) {
                cs.ctrl.init(result->cafe3_max_w, common_cafe3_ctrl::env_alpha(), common_cafe3_ctrl::env_gap());
            }
            result->cafe3_sel_hist.assign(result->cafe3_max_w + 1, 0);
            LOG_INF("%s: CAFE-3 adaptive chain width ON (impl %s, max width %d, alpha %.3f, gap %u)\n", __func__,
                    common_speculative_type_to_str(t0).c_str(), result->cafe3_max_w,
                    result->cafe3.empty() ? 0.0 : result->cafe3[0].ctrl.alpha,
                    result->cafe3.empty() ? 0u : result->cafe3[0].ctrl.gap);
        } else {
            LOG_WRN("%s: LLAMA_CAFE3_ADAPTIVE=1 ignored: first impl %s is not a model chain drafter\n", __func__,
                    common_speculative_type_to_str(t0).c_str());
        }
    }

    return result;
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    delete spec;
}

common_speculative_draft_params & common_speculative_get_draft_params(
        common_speculative * spec,
        llama_seq_id seq_id) {
    GGML_ASSERT(spec);
    GGML_ASSERT(seq_id < (llama_seq_id) spec->dparams.size());

    return spec->dparams[seq_id];
}

void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    if (spec->cafe3_on && seq_id >= 0 && seq_id < (llama_seq_id) spec->cafe3.size()) {
        auto & cs = spec->cafe3[seq_id];
        const double a = cs.ctrl.alpha;
        const uint32_t g = cs.ctrl.gap;
        cs = {};
        cs.ctrl.init(spec->cafe3_max_w, a, g); // one controller per request
    }

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(seq_id, prompt);
        impl->n_call_begin++;
    }
}

bool common_speculative_process(common_speculative * spec, const llama_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->process(batch);
    }

    return result;
}

bool common_speculative_need_embd(common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->need_embd()) {
            return true;
        }
    }

    return false;
}

bool common_speculative_need_embd_nextn(common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->need_embd_nextn()) {
            return true;
        }
    }

    return false;
}

void common_speculative_draft(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    auto & dparams = spec->dparams;

    {
        int n_drafting = 0;

        for (auto & dp : dparams) {
            GGML_ASSERT(!dp.drafting || dp.result->empty());

            if (dp.drafting) {
                n_drafting++;
                // SPEC-CONF.1: per-token top-1 probabilities are rebuilt on every draft call
                if (dp.result_p) {
                    dp.result_p->clear();
                }
            }
        }

        if (n_drafting == 0) {
            return;
        }
    }

    if (spec->cafe3_on) {
        // close the previous round of each drafting sequence (draft-call to draft-call wall time) and select this
        // round's cap; cap 0 = target-only round (the sequence does not draft)
        const int64_t t_now = ggml_time_us();
        int n_drafting = 0;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];
            auto & cs = spec->cafe3[seq_id];
            cs.in_round = false;
            if (!dp.drafting) {
                continue;
            }
            if (cs.pending) {
                cs.ctrl.observe(cs.sel, cs.drafted, cs.accepted, (double) (t_now - cs.t0), cs.prefix, cs.allowed);
            }
            const int cap = dp.n_max > 0 ? dp.n_max : spec->cafe3_max_w;
            const uint64_t n_probe0 = cs.ctrl.n_probe;
            cs.sel      = cs.ctrl.select(cap);
            spec->cafe3_n_probe += cs.ctrl.n_probe - n_probe0;
            spec->cafe3_sel_hist[cs.sel]++;
            cs.pending  = true;
            cs.in_round = true;
            cs.drafted  = 0;
            cs.accepted = 0;
            cs.t0       = t_now;
            cs.prefix   = (double) dp.n_past;
            cs.allowed  = -1;
            cs.own_p    = false;
            if (cs.sel > 0 && spec->cafe3_conf_min > 0.0 && !dp.result_p) {
                cs.probs.clear();
                dp.result_p = &cs.probs;
                cs.own_p    = true;
            }
            if (cs.sel == 0) {
                dp.drafting = false;
            } else {
                dp.n_max       = cs.sel;
                dp.n_max_cafe3 = cs.sel;
                n_drafting++;
            }
        }
        if (n_drafting == 0) {
            return;
        }
    }

    for (auto & impl : spec->impls) {
        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(dparams);
            impl->n_call_draft++;
        }

        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];

            auto & result = *dp.result;

            // a new draft has been sampled
            if (dp.drafting && !result.empty()) {
                dp.drafting = false;

                {
                    // per-impl cap: ngram-mod may use its own (wider) cap
                    const int32_t cap = (impl->type == COMMON_SPECULATIVE_TYPE_NGRAM_MOD && dp.n_max_ngram_mod > 0)
                        ? dp.n_max_ngram_mod : dp.n_max;
                    if (cap > 0 && !result.empty() && (int) result.size() > cap) {
                        SPC_DBG("truncating draft to %d tokens\n", cap);
                        // SPEC-DISTS-TRUNC: keep the draft distributions aligned, else the verify step loses
                        // rejection sampling (dists.size() != draft.size()) on every capped (tail) round
                        common_speculative_cap_draft(result, dp.dists, cap);
                        if (dp.result_p && dp.result_p->size() > result.size()) {
                            dp.result_p->resize(result.size());
                        }
                    }
                }

                // SPEC-CONF.1: an impl that does not report per-token probabilities (or trimmed its draft
                // without trimming them) leaves result_p misaligned -> drop it so consumers skip this seq
                if (dp.result_p && dp.result_p->size() != result.size()) {
                    dp.result_p->clear();
                }

                // CAFE-3 + SPEC-CONF.1: cumulative-confidence cut (chain drafts with aligned probabilities only)
                if (spec->cafe3_on && spec->cafe3_conf_min > 0.0 && dp.result_p && !result.empty() &&
                        dp.result_p->size() == result.size() && (!dp.tree_alts || dp.tree_alts->empty())) {
                    const int keep = common_cafe3_ctrl::conf_width(*dp.result_p, spec->cafe3_conf_min);
                    if (keep < (int) result.size()) {
                        common_speculative_cap_draft(result, dp.dists, keep);
                        dp.result_p->resize(keep);
                        spec->cafe3[seq_id].allowed = keep;
                        spec->cafe3_n_conf_cut++;
                    }
                }

                if (!result.empty()) {
                    SPC_DBG("called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n",
                            common_speculative_type_to_str(impl.get()->type).c_str(), dp.prompt->size(),
                            impl.get()->n_call_draft, result.size());

                    // remember which implementation was used
                    spec->impl_last[seq_id] = impl.get();

                    impl->n_gen_drafts++;
                    impl->n_gen_tokens += result.size();

                    if (impl->n_gen_tokens_per_pos.size() < result.size()) {
                        impl->n_gen_tokens_per_pos.resize(result.size(), 0);
                    }
                    for (size_t i = 0; i < result.size(); ++i) {
                        impl->n_gen_tokens_per_pos[i]++;
                    }

                    if (impl->n_last_proposed.size() <= (size_t) seq_id) {
                        impl->n_last_proposed.resize((size_t) seq_id + 1, 0);
                    }
                    impl->n_last_proposed[seq_id] = result.size();
                }
            }

            if (dp.drafting) {
                // still drafting -> this impl produced nothing; discard any stale probabilities it pushed
                if (dp.result_p) {
                    dp.result_p->clear();
                }
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            break;
        }
    }

    // these sequences failed to generate a draft
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];

        if (dp.drafting) {
            dp.drafting = false;
        }

        if (spec->cafe3_on && spec->cafe3[seq_id].in_round) {
            spec->cafe3[seq_id].drafted = dp.result ? (int) dp.result->size() : 0;
            dp.n_max_cafe3 = -1;
            if (spec->cafe3[seq_id].own_p) {
                dp.result_p = nullptr;
            }
        }
    }
}

void common_speculative_accept(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted) {
    if (spec->cafe3_on && spec->cafe3[seq_id].pending) {
        spec->cafe3[seq_id].accepted = n_accepted;
    }

    common_speculative_impl * impl = spec->impl_last[seq_id];

    GGML_ASSERT(impl);

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);

        if (impl->n_acc_tokens_per_pos.size() < n_accepted) {
            impl->n_acc_tokens_per_pos.resize(n_accepted, 0);
        }

        for (size_t i = 0; i < n_accepted; ++i) {
            impl->n_acc_tokens_per_pos[i]++;
        }

        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        // n_accepted is |accepted| - 1, i.e. the number of DRAFT tokens the target confirmed.
        // Equal to the number proposed in THIS cycle => the target also committed its own bonus
        // token, so the cycle netted block+1 tokens for one target decode.
        if ((size_t) seq_id < impl->n_last_proposed.size() &&
                impl->n_last_proposed[seq_id] > 0 &&
                n_accepted >= impl->n_last_proposed[seq_id]) {
            impl->n_bonus_tokens++;
        }

        impl->accept(seq_id, n_accepted, false);
        impl->n_call_accept++;
    }

    // accept with the rest of the implementations, using is_other == true
    for (auto & impl_other : spec->impls) {
        if (impl_other.get() != impl) {
            impl_other->accept(seq_id, n_accepted, true);
        }
    }
}

void common_speculative_log_round(common_speculative * spec, llama_seq_id seq_id, size_t n_draft, size_t n_accepted) {
    if (!dspark_conf_log_on() || spec == nullptr || seq_id < 0 || (size_t) seq_id >= spec->impl_last.size()) {
        return;
    }
    if (common_speculative_impl * impl = spec->impl_last[seq_id]) {
        impl->log_round(seq_id, n_draft, n_accepted);
    }
}

// TODO: support the case of more than one speculative implementations having a state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->get_state(seq_id, data)) {
            return true;
        }
    }

    return false;
}

void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->set_state(seq_id, data);
    }
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    if (spec->cafe3_on) {
        std::ostringstream h;
        for (size_t w = 0; w < spec->cafe3_sel_hist.size(); ++w) {
            h << (w ? "," : "") << spec->cafe3_sel_hist[w];
        }
        LOG_INF("statistics cafe3: selected-cap rounds [0..%d] = %s, probes = %" PRIu64 ", conf cuts = %" PRIu64 "\n",
                spec->cafe3_max_w, h.str().c_str(), spec->cafe3_n_probe, spec->cafe3_n_conf_cut);
        for (size_t s = 0; s < spec->cafe3.size(); ++s) {
            const auto & ct = spec->cafe3[s].ctrl;
            if (ct.round > 0) {
                LOG_INF("statistics cafe3: seq %zu incumbent = %d, switches = %" PRIu64 ", slope = %.3f us/token\n",
                        s, ct.incumbent, ct.n_switch, ct.slope());
            }
        }
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        std::string str_stats;
        if (impl->n_call_accept > 0) {
            const double mean =
                1.0 + (double) impl->n_acc_tokens / (double) impl->n_call_accept;
            std::ostringstream tmp;
            tmp << std::fixed << std::setprecision(3);
            for (size_t i = 0; i < impl->n_acc_tokens_per_pos.size(); ++i) {
                if (i > 0) {
                    tmp << ", ";
                }
                tmp << (double) impl->n_acc_tokens_per_pos[i] / (double) impl->n_call_accept;
            }
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << mean;
            str_stats = ", #mean acc len = " + oss.str() + ", #acc rate/pos = (" + tmp.str() + ")";
        }

        // INF-77 DS41-B13: accepted/proposed per position -- the quantity a DSpark campaign has
        // to MEASURE. Expected tokens per target decode is 1 + sum_i prod_{j<=i} alpha[j], which
        // cannot be recovered from a scalar acceptance rate.
        std::string str_alpha;
        if (!impl->n_gen_tokens_per_pos.empty()) {
            std::ostringstream acc;
            std::ostringstream prop;
            std::ostringstream alpha;
            std::ostringstream trunc;
            alpha << std::fixed << std::setprecision(4);
            for (size_t i = 0; i < impl->n_gen_tokens_per_pos.size(); ++i) {
                const size_t n_prop = impl->n_gen_tokens_per_pos[i];
                const size_t n_acc  = i < impl->n_acc_tokens_per_pos.size() ? impl->n_acc_tokens_per_pos[i] : 0;
                const size_t n_tr   = i < impl->n_trunc_per_pos.size()      ? impl->n_trunc_per_pos[i]      : 0;
                if (i > 0) {
                    acc << ","; prop << ","; alpha << ","; trunc << ",";
                }
                acc   << n_acc;
                prop  << n_prop;
                trunc << n_tr;
                alpha << (n_prop > 0 ? (double) n_acc / (double) n_prop : 0.0);
            }
            // INF-77 DS41-B13 follow-up. `alpha/pos` above is a SURVIVAL rate, not a conditional
            // one: acceptance is a prefix, so n_acc_tokens_per_pos[i] counts the blocks whose
            // first i+1 draft tokens were ALL accepted. alpha/pos[i] is therefore
            // prod_{j<=i} alpha_j -- exactly the term the expected-tokens sum needs, but it decays
            // by construction and must NOT be read as "the drafter degrades with block depth".
            //
            // The conditional per-position rate is the ratio of successive survival counts:
            //   cond/pos[0] = n_acc[0] / n_reach[0],   cond/pos[i] = n_acc[i] / n_reach[i]
            // with n_reach[i] = the blocks that both survived position i-1 and proposed at i.
            // FLAT cond/pos  -> every position is equally hard: a systematic defect.
            // DECAYING       -> the drafter degrades with depth; the response is a smaller
            //                   --spec-n-max, not a code fix.
            std::ostringstream cond;
            cond << std::fixed << std::setprecision(4);
            for (size_t i = 0; i < impl->n_gen_tokens_per_pos.size(); ++i) {
                const size_t n_acc  = i < impl->n_acc_tokens_per_pos.size() ? impl->n_acc_tokens_per_pos[i] : 0;
                const size_t n_prev = i == 0
                    ? impl->n_call_accept
                    : (i - 1 < impl->n_acc_tokens_per_pos.size() ? impl->n_acc_tokens_per_pos[i - 1] : 0);
                // a block that survived to i-1 but proposed nothing at i (confidence truncation)
                // never gave position i a chance, so it must not sit in the denominator
                const size_t n_reach = std::min(n_prev, impl->n_gen_tokens_per_pos[i]);
                if (i > 0) {
                    cond << ",";
                }
                cond << (n_reach > 0 ? (double) n_acc / (double) n_reach : 0.0);
            }

            str_alpha = ", #acc/pos = (" + acc.str() + ")"
                        ", #prop/pos = (" + prop.str() + ")"
                        ", alpha/pos = (" + alpha.str() + ")"
                        ", cond/pos = (" + cond.str() + ")"
                        ", #trunc/pos = (" + trunc.str() + ")"
                        ", #bonus = " + std::to_string(impl->n_bonus_tokens);
        }

        SPC_TRC("statistics %16s: #calls(b,g,a) = %4zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu%s%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_stats.c_str(),
                str_perf.c_str());

        if (!str_alpha.empty()) {
            SPC_TRC("statistics %16s: %s\n",
                    common_speculative_type_to_str(impl->type).c_str(), str_alpha.c_str());
        }
    }
}
