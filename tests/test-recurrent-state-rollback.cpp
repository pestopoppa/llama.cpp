#include "arg.h"
#include "common.h"
#include "llama.h"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

// ---- SPEC-NS-ROLLBACK-AND-PADBLOCK-DET-1: offline, model-free ring/trim-balance model (Ring.lean mirror) ----
// A verify of W drafted rows stores the state after each row in a W+1 slot ring (slot 0 = committed).
// Accepting j rows must trim exactly W-j: live == serial(prefix+j), pos == p0+j, j + trimmed == W.
namespace ns_ring {
static uint64_t step(uint64_t h, int32_t tok) {
    h ^= (uint64_t) (uint32_t) tok + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    h *= 0x100000001b3ull;
    return h ^ (h >> 29);
}
static uint64_t serial(const std::vector<int32_t> & t, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; ++i) { h = step(h, t[i]); }
    return h;
}
struct ring {
    std::vector<uint64_t> slot; int64_t pos = 0; uint32_t W = 0;
    void verify(uint64_t s0, int64_t p0, const std::vector<int32_t> & t, size_t off, uint32_t w) {
        W = w; slot.assign(w + 1, 0); slot[0] = s0; pos = p0 + w;
        for (uint32_t k = 0; k < w; ++k) { slot[k + 1] = step(slot[k], t[off + k]); }
    }
    bool trim(uint32_t n, uint64_t & live) { // returns false if the trim exceeds the ring
        if (n > W) { return false; }
        pos -= n; live = slot[W - n]; return true;
    }
};
static std::vector<int32_t> toks(size_t n, uint32_t seed) {
    std::vector<int32_t> t(n); uint64_t x = seed * 0x2545f4914f6cdd1dull + 1;
    for (auto & v : t) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; v = (int32_t) (x % 151936); }
    return t;
}
// returns #failures; trim_bias=0 is the correct rule (W-j), trim_bias=1 is the off-by-one mutant (W-1-j)
static int sweep(uint32_t W, uint32_t trim_bias, bool expect_match, const char * tag) {
    int fails = 0;
    const size_t p0 = 17;
    const auto t = toks(p0 + W + 1, 0xC0DE + W);
    for (uint32_t j = 0; j < W; ++j) {
        ring r; r.verify(serial(t, p0), (int64_t) p0, t, p0, W);
        const uint32_t n_trim = W - j - trim_bias;
        uint64_t live = 0;
        if (!r.trim(n_trim, live)) { fprintf(stderr, "%s W=%u j=%u: trim %u rejected\n", tag, W, j, n_trim); ++fails; continue; }
        const uint64_t ref = serial(t, p0 + j);
        const bool balanced = (j + n_trim == W) && r.pos == (int64_t) (p0 + j);
        // continuation: the bonus token t[p0+j] must extend the live state exactly like the serial path
        const bool cont = step(live, t[p0 + j]) == serial(t, p0 + j + 1);
        const bool match = live == ref && balanced && cont;
        if (match != expect_match) {
            fprintf(stderr, "%s W=%u j=%u trim=%u: live=%016llx ref=%016llx balanced=%d cont=%d (expected %s)\n", tag, W, j,
                    n_trim, (unsigned long long) live, (unsigned long long) ref, balanced, cont, expect_match ? "match" : "divergence");
            ++fails;
        }
        if (!expect_match && live == ref) { ++fails; } // strict hash divergence required for the mutant
    }
    return fails;
}
} // namespace ns_ring

// ---- 256-cell pad-block boundary sweep (mirror of NeuralSplice verify_rows.h kv_block_rows) ----
// For W=1..8 and verify starts straddling 256-cell boundaries, split each VERIFY so no batch crosses a pad block,
// recompute every row batched and memcmp it against the width-1 serial reference. Pure CPU, bit-exact by construction;
// the same (start, W) grid is the input set for the MI210 HIP determinism suite post-T4.
namespace ns_pad {
static constexpr uint32_t PAD = 256, NV = 64;
static void row(uint64_t h, float * out) { // deterministic "logit row" from a state hash
    for (uint32_t v = 0; v < NV; ++v) { h = ns_ring::step(h, (int32_t) v); out[v] = (float) (int32_t) (h >> 40) * 0x1p-20f; }
}
static std::vector<uint32_t> kv_block_rows(uint32_t start, uint32_t W) {
    std::vector<uint32_t> chunks;
    for (uint32_t p = start, left = W; left > 0;) {
        const uint32_t n = std::min(left, PAD - p % PAD);
        chunks.push_back(n); p += n; left -= n;
    }
    return chunks;
}
static int sweep() {
    int fails = 0, cases = 0;
    const auto t = ns_ring::toks(3 * PAD + 16, 0x9AD);
    std::vector<uint64_t> pre(t.size() + 1); pre[0] = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < t.size(); ++i) { pre[i + 1] = ns_ring::step(pre[i], t[i]); }
    for (uint32_t W = 1; W <= 8; ++W) {
        for (uint32_t b = PAD; b <= 2 * PAD; b += PAD) {
            for (uint32_t start = b - 8; start <= b + 1; ++start) {
                ++cases;
                const auto chunks = kv_block_rows(start, W);
                uint32_t p = start, covered = 0;
                std::vector<float> got(W * NV), ref(W * NV);
                for (uint32_t n : chunks) {
                    if (n == 0 || p / PAD != (p + n - 1) / PAD) { fprintf(stderr, "pad: W=%u start=%u chunk straddles\n", W, start); ++fails; }
                    uint64_t h = pre[p]; // batched: one state carried across the chunk
                    for (uint32_t k = 0; k < n; ++k) { h = ns_ring::step(h, t[p + k]); row(h, &got[(covered + k) * NV]); }
                    p += n; covered += n;
                }
                for (uint32_t k = 0; k < W; ++k) { row(pre[start + k + 1], &ref[k * NV]); } // width-1 serial reference
                if (covered != W || memcmp(got.data(), ref.data(), sizeof(float) * W * NV) != 0) {
                    fprintf(stderr, "pad: W=%u start=%u covered=%u memcmp mismatch\n", W, start, covered); ++fails;
                }
                const bool crosses = start / PAD != (start + W - 1) / PAD;
                if (chunks.size() != (crosses ? 2u : 1u)) { fprintf(stderr, "pad: W=%u start=%u bad split %zu\n", W, start, chunks.size()); ++fails; }
            }
        }
    }
    fprintf(stderr, "ns_pad: %d cases (W=1..8 x 256-cell boundaries), %d failures\n", cases, fails);
    return fails;
}
} // namespace ns_pad

static int ns_offline_selftest(bool with_pad) {
    int fails = 0;
    fails += ns_ring::sweep(8, 0, true, "ring W=8");                    // j=0..7 trim-balance invariants
    const int mut = ns_ring::sweep(8, 1, false, "mutant W-1-j");       // off-by-one must diverge for every j
    fails += mut;
    for (uint32_t W = 1; W <= 8; ++W) { fails += ns_ring::sweep(W, 0, true, "ring W"); }
    if (with_pad) { fails += ns_pad::sweep(); }
    fprintf(stderr, "ns_offline_selftest: W=8 j=0..7 sweep + W-1-j mutant%s -> %s\n", with_pad ? " + pad-block" : "", fails ? "FAIL" : "OK");
    return fails;
}

static llama_context * make_ctx(const common_params & params, llama_model * model) {
    auto cparams = common_context_params_to_llama(params);
    cparams.n_seq_max = 1;
    cparams.n_rs_seq  = 8;
    cparams.n_batch   = std::max(cparams.n_batch,  (uint32_t) (cparams.n_rs_seq + 1));
    cparams.n_ubatch  = std::max(cparams.n_ubatch, (uint32_t) (cparams.n_rs_seq + 1));
    return llama_init_from_model(model, cparams);
}

static bool decode_tokens(llama_context * ctx, const std::vector<llama_token> & tokens, uint32_t count) {
    llama_batch batch = llama_batch_init(count, 0, 1);
    for (uint32_t pos = 0; pos < count; ++pos) {
        common_batch_add(batch, tokens[pos], pos, { 0 }, pos + 1 == count);
    }
    const bool ok = llama_decode(ctx, batch) == 0;
    llama_batch_free(batch);
    return ok;
}

static bool decode_one(llama_context * ctx, llama_token tok, llama_pos pos) {
    llama_batch batch = llama_batch_init(1, 0, 1);
    common_batch_add(batch, tok, pos, { 0 }, true);
    const bool ok = llama_decode(ctx, batch) == 0;
    llama_batch_free(batch);
    return ok;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    if (ns_offline_selftest(true) != 0) {
        return 1;
    }

    common_params params;
    params.sampling.seed = 1234;
    params.n_predict = 1;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    ggml_backend_load_all();

    common_init_result_ptr llama_init = common_init_from_params(params);
    llama_model * model = llama_init->model();
    if (model == nullptr) {
        fprintf(stderr, "%s : failed to init model\n", __func__);
        return 1;
    }

    if (!llama_model_is_recurrent(model) && !llama_model_is_hybrid(model)) {
        fprintf(stderr, "%s : skipping for non-recurrent model\n", __func__);
        return 0;
    }

    const llama_vocab * vocab   = llama_model_get_vocab(model);
    const int           n_vocab = llama_vocab_n_tokens(vocab);

    llama_context * ctx_src = make_ctx(params, model);
    llama_context * ctx_dst = make_ctx(params, model);
    if (ctx_src == nullptr || ctx_dst == nullptr) {
        fprintf(stderr, "%s : failed to init contexts\n", __func__);
        return 1;
    }

    if (llama_n_rs_seq(ctx_src) == 0) {
        fprintf(stderr, "%s : skipping because n_rs_seq is disabled\n", __func__);
        llama_free(ctx_src);
        llama_free(ctx_dst);
        return 0;
    }

    std::vector<llama_token> tokens;
    if (llama_vocab_type(vocab) == LLAMA_VOCAB_TYPE_NONE) {
        tokens = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    } else {
        tokens = common_tokenize(ctx_src, "The quick brown fox jumps over the lazy dog", true);
    }
    const uint32_t n_rs_seq = llama_n_rs_seq(ctx_src);
    constexpr uint32_t n_rollback = 3;
    if (n_rs_seq < n_rollback) {
        fprintf(stderr, "%s : skipping because n_rs_seq is too small\n", __func__);
        llama_free(ctx_src);
        llama_free(ctx_dst);
        return 0;
    }
    if (tokens.empty()) {
        fprintf(stderr, "%s : not enough prompt tokens\n", __func__);
        return 1;
    }
    tokens.resize(n_rs_seq + 1, tokens.back());

    const uint32_t  n_tokens     = tokens.size();
    const llama_pos rollback_pos = (llama_pos) n_tokens - n_rollback;

    // Decode the full prompt on the source, then roll back three positions.
    // Replaying them crosses DSV4's ratio-4 compressor boundary.
    // Rollback leaves the recurrent memory in a snapshot state (rs_idx != 0).
    if (!decode_tokens(ctx_src, tokens, n_tokens)) {
        fprintf(stderr, "%s : failed to decode prompt\n", __func__);
        return 1;
    }
    if (!llama_memory_seq_rm(llama_get_memory(ctx_src), 0, rollback_pos, -1)) {
        fprintf(stderr, "%s : rollback failed\n", __func__);
        return 1;
    }

    // Save the rolled-back state and restore it into a fresh context.
    common_prompt_checkpoint ckpt;
    ckpt.update_tgt(ctx_src, 0, 0);
    ckpt.load_tgt(ctx_dst, 0, 0);

    constexpr float eps = 1e-5f;
    std::vector<std::vector<float>> logits_src_replay(n_rollback);
    const auto replay_and_compare = [&](const char * mode, bool keep_reference) {
        for (uint32_t i = 0; i < n_rollback; ++i) {
            const llama_pos pos = rollback_pos + i;
            if (!decode_one(ctx_src, tokens[pos], pos) ||
                !decode_one(ctx_dst, tokens[pos], pos)) {
                fprintf(stderr, "%s : %s replay failed at position %d\n", __func__, mode, pos);
                return false;
            }

            const float * logits_src = llama_get_logits_ith(ctx_src, 0);
            const float * logits_dst = llama_get_logits_ith(ctx_dst, 0);
            if (logits_src == nullptr || logits_dst == nullptr) {
                fprintf(stderr, "%s : missing %s logits at position %d\n", __func__, mode, pos);
                return false;
            }

            // the FULL replay is the oracle of the dirty-context stage: a PARTIAL replay must not overwrite it
            if (keep_reference) {
                logits_src_replay[i].assign(logits_src, logits_src + n_vocab);
            }
            for (int token = 0; token < n_vocab; ++token) {
                if (std::fabs(logits_src[token] - logits_dst[token]) > eps) {
                    fprintf(stderr, "%s : %s logits mismatch at position %d, token %d (%g != %g)\n",
                            __func__, mode, pos, token, (double) logits_src[token], (double) logits_dst[token]);
                    return false;
                }
            }
        }
        return true;
    };
    if (!replay_and_compare("full", true)) {
        return 1;
    }

    // the replay above decoded one token per ubatch, which leaves no snapshot to roll back to
    if (llama_memory_seq_rm(llama_get_memory(ctx_src), 0, rollback_pos, -1) ||
        llama_memory_seq_rm(llama_get_memory(ctx_dst), 0, rollback_pos, -1)) {
        fprintf(stderr, "%s : rollback past the snapshots of the last ubatch was accepted\n", __func__);
        return 1;
    }

    // so return to the rolled-back state through the checkpoint instead
    ckpt.load_tgt(ctx_src, 0, 0);
    ckpt.load_tgt(ctx_dst, 0, 0);

    constexpr llama_state_seq_flags partial_flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
    common_prompt_checkpoint ckpt_partial;
    ckpt_partial.update_tgt(ctx_src, 0, partial_flags);
    ckpt_partial.load_tgt(ctx_dst, 0, partial_flags);

    if (!replay_and_compare("partial", false)) {
        return 1;
    }

    // Repeat the load into a context that already has its own rollback state:
    // groups 1..n_rs_seq hold a different prompt's history, and rs_idx[0] is
    // non-zero at load time. The restore must wipe that state and still match.
    llama_context * ctx_dirty = make_ctx(params, model);
    if (ctx_dirty == nullptr) {
        fprintf(stderr, "%s : failed to init dirty ctx\n", __func__);
        return 1;
    }

    std::vector<llama_token> noise = tokens;
    for (auto & t : noise) {
        t = (t + 1) % n_vocab;
        if (t < 0) {
            t = 0;
        }
    }
    if (!decode_tokens(ctx_dirty, noise, n_tokens)) {
        fprintf(stderr, "%s : dirty prompt decode failed\n", __func__);
        return 1;
    }
    if (!llama_memory_seq_rm(llama_get_memory(ctx_dirty), 0, rollback_pos, -1)) {
        fprintf(stderr, "%s : dirty rollback failed\n", __func__);
        return 1;
    }

    ckpt.load_tgt(ctx_dirty, 0, 0);

    for (uint32_t i = 0; i < n_rollback; ++i) {
        const llama_pos pos = rollback_pos + i;
        if (!decode_one(ctx_dirty, tokens[pos], pos)) {
            fprintf(stderr, "%s : dirty replay failed at position %d\n", __func__, pos);
            return 1;
        }

        const float * logits_dirty = llama_get_logits_ith(ctx_dirty, 0);
        if (logits_dirty == nullptr) {
            fprintf(stderr, "%s : missing dirty logits at position %d\n", __func__, pos);
            return 1;
        }

        for (int token = 0; token < n_vocab; ++token) {
            if (std::fabs(logits_src_replay[i][token] - logits_dirty[token]) > eps) {
                fprintf(stderr, "%s : dirty-ctx logits mismatch at position %d, token %d (%g != %g)\n",
                        __func__, pos, token, (double) logits_src_replay[i][token], (double) logits_dirty[token]);
                return 1;
            }
        }
    }

    fprintf(stderr, "%s : recurrent rollback checkpoint restored successfully\n", __func__);
    llama_free(ctx_src);
    llama_free(ctx_dst);
    llama_free(ctx_dirty);
    return 0;
}
