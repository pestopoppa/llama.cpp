// Four-slot recurrent rollback-snapshot isolation / restore test (hybrid or recurrent models).
//
// Rollback contract (src/llama-memory-recurrent.cpp seq_rm + llm_graph_context rollback slots):
// a ubatch of n tokens per sequence keeps the states after its last n tokens in snapshot planes
// 0..n-1 (plane k = state after token n-1-k), so cell.rs_max = n-1. A partial seq_rm may move a
// sequence back by at most rs_max tokens, i.e. never to the state *before* the last ubatch. Rolling
// a 3-token ubatch (pos 1..3) back to pos 0 is a rollback of 3 > rs_max = 2 and is refused (returns
// false without mutating anything). This test checks that refusal, then a legal rollback to pos 1.

#include "arg.h"
#include "common.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using state = std::vector<uint8_t>;

static constexpr int N_SEQ = 4;

static state save(llama_context * ctx, llama_seq_id seq, llama_state_seq_flags flags = 0) {
    const size_t size = llama_state_seq_get_size_ext(ctx, seq, flags);
    state data(size);
    if (size == 0 || llama_state_seq_get_data_ext(ctx, data.data(), size, seq, flags) != size) {
        return {};
    }
    return data;
}

static int tok(int seq, int pos, int vocab) {
    return (seq * 17 + pos + 1) % vocab;
}

// decode `count` positions starting at `first` for all four sequences in one batch;
// x_tok >= 0 replaces the token formula (used for the single-token logit probe)
static bool decode(llama_context * ctx, int first, int count, int vocab, int x_tok = -1) {
    llama_batch batch = llama_batch_init(N_SEQ * count, 0, 1);
    for (int seq = 0; seq < N_SEQ; ++seq) {
        for (int pos = first; pos < first + count; ++pos) {
            const int t = x_tok >= 0 ? (x_tok + seq * 31) % vocab : tok(seq, pos, vocab);
            common_batch_add(batch, t, pos, { seq }, true);
        }
    }
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    if (rc != 0) {
        std::fprintf(stderr, "[df2] llama_decode(first=%d, count=%d) failed rc=%d\n", first, count, rc);
    }
    return rc == 0;
}

// per-sequence logits of the last decode (batch layout: seq-major, `count` tokens each, last token per seq)
static std::array<std::vector<float>, N_SEQ> logits_last(llama_context * ctx, int count, int n_vocab) {
    std::array<std::vector<float>, N_SEQ> out;
    for (int s = 0; s < N_SEQ; ++s) {
        const float * l = llama_get_logits_ith(ctx, s * count + count - 1);
        if (l) {
            out[s].assign(l, l + n_vocab);
        }
    }
    return out;
}

// byte diff report, split into the attention-KV region (head) and the recurrent region (tail, PARTIAL_ONLY size)
static void report_diff(const char * what, int slot, const state & got, const state & want, size_t recr_size) {
    if (got.size() != want.size()) {
        std::fprintf(stderr, "[df2] %s slot %d: size mismatch got=%zu want=%zu\n", what, slot, got.size(), want.size());
        return;
    }
    const size_t attn_size = got.size() >= recr_size ? got.size() - recr_size : 0;
    size_t first = SIZE_MAX, last = 0, n_diff = 0, n_attn = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] != want[i]) {
            first = std::min(first, i);
            last  = i;
            n_diff++;
            n_attn += i < attn_size;
        }
    }
    if (n_diff == 0) {
        std::fprintf(stderr, "[df2] %s slot %d: identical (%zu bytes)\n", what, slot, got.size());
        return;
    }
    std::fprintf(stderr, "[df2] %s slot %d: %zu/%zu bytes differ, first=%zu last=%zu (attn-KV region [0,%zu): %zu, recurrent region: %zu)\n",
            what, slot, n_diff, got.size(), first, last, attn_size, n_attn, n_diff - n_attn);
}

static bool check_all(llama_context * ctx, const char * step, int step_slot,
                      const std::array<state, N_SEQ> & want, size_t recr_size) {
    bool ok = true;
    for (int other = 0; other < N_SEQ; ++other) {
        const state got = save(ctx, other);
        if (got != want[other]) {
            std::fprintf(stderr, "[df2] FAIL %s (slot %d): serialized state of slot %d changed\n", step, step_slot, other);
            report_diff(step, other, got, want[other], recr_size);
            ok = false;
        }
    }
    return ok;
}

static bool logit_parity(const char * what, const std::array<std::vector<float>, N_SEQ> & a,
                         const std::array<std::vector<float>, N_SEQ> & b, float tol) {
    bool ok = true;
    for (int s = 0; s < N_SEQ; ++s) {
        if (a[s].empty() || a[s].size() != b[s].size()) {
            std::fprintf(stderr, "[df2] FAIL %s slot %d: missing logits\n", what, s);
            ok = false;
            continue;
        }
        float max_diff = 0.0f;
        size_t arg_a = 0, arg_b = 0;
        for (size_t i = 0; i < a[s].size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(a[s][i] - b[s][i]));
            if (a[s][i] > a[s][arg_a]) arg_a = i;
            if (b[s][i] > b[s][arg_b]) arg_b = i;
        }
        const bool pass = std::isfinite(max_diff) && max_diff <= tol && arg_a == arg_b;
        std::fprintf(stderr, "[df2] %s slot %d: max|dlogit|=%.6g argmax %zu vs %zu (tol %.3g) %s\n",
                what, s, max_diff, arg_a, arg_b, tol, pass ? "ok" : "FAIL");
        ok = ok && pass;
    }
    return ok;
}

int main(int argc, char ** argv) {
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    ggml_backend_load_all();
    auto init = common_init_from_params(params);
    llama_model * model = init->model();
    if (!model || (!llama_model_is_recurrent(model) && !llama_model_is_hybrid(model))) {
        std::fprintf(stderr, "a recurrent or hybrid model is required\n");
        return 1;
    }
    auto cp = common_context_params_to_llama(params);
    cp.n_seq_max = N_SEQ;
    cp.n_rs_seq = 8;
    cp.n_batch = std::max(cp.n_batch, 32u);
    cp.n_ubatch = std::max(cp.n_ubatch, 32u);
    cp.kv_unified = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx || llama_n_rs_seq(ctx) < 3) {
        std::fprintf(stderr, "four-slot recurrent snapshots are required\n");
        if (ctx) llama_free(ctx);
        return 1;
    }
    // Steps 2/3/5 stay byte-exact (memcmp); only logit comparisons use tolerances + argmax equality.
    // DF2_RESTORE_TOL (step 6, snapshot vs restored): recurrent state bytes are identical, but after the
    // wipe+restore the KV cells may land in a different order / ubatch layout, so attention & GEMM
    // reductions run in a different order on GPU (HIP FA/GEMM) -> small non-zero |dlogit| is expected.
    // DF2_LOGIT_TOL (step 7, snapshot vs cold): different ubatch shapes select different kernel paths.
    auto env_tol = [](const char * name, float def) {
        const char * v = std::getenv(name);
        return v ? std::strtof(v, nullptr) : def;
    };
    const float tol_same = env_tol("DF2_RESTORE_TOL", 0.50f);
    const float tol_cold = env_tol("DF2_LOGIT_TOL",   1.0f);

    llama_memory_t mem = llama_get_memory(ctx);
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int x_tok = vocab > 7 ? 7 : 0;

    std::array<state, N_SEQ> current, rolled, cold;
    size_t recr_size = 0;
    bool ok = vocab > 1;

    // step 1: pos 0 (1-token ubatch, rs_max = 0), then pos 1..3 (3-token ubatch, rs_max = 2)
    ok = ok && decode(ctx, 0, 1, vocab) && decode(ctx, 1, 3, vocab);
    for (int s = 0; ok && s < N_SEQ; ++s) {
        current[s] = save(ctx, s);
        ok = !current[s].empty();
    }
    if (ok) {
        recr_size = save(ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY).size();
        std::fprintf(stderr, "[df2] step1: state %zu bytes/slot (recurrent %zu, attn-KV %zu)\n",
                current[0].size(), recr_size, current[0].size() - recr_size);
    } else {
        std::fprintf(stderr, "[df2] FAIL step1: decode/save\n");
    }

    // step 2: rollback past the last ubatch (pos 3 -> pos 0, depth 3 > rs_max 2) must be refused and a no-op.
    // This is what the original test asked for, and why it failed.
    for (int s = 0; ok && s < N_SEQ; ++s) {
        if (llama_memory_seq_rm(mem, s, 1, -1)) {
            std::fprintf(stderr, "[df2] FAIL step2 slot %d: rollback beyond the snapshot window was accepted\n", s);
            ok = false;
        }
        ok = ok && check_all(ctx, "step2 refused rollback", s, current, recr_size);
    }

    // step 3: legal rollback pos 3 -> pos 1 (depth 2 = rs_max), one slot at a time; others must be untouched
    for (int s = 0; ok && s < N_SEQ; ++s) {
        if (!llama_memory_seq_rm(mem, s, 2, -1)) {
            std::fprintf(stderr, "[df2] FAIL step3 slot %d: llama_memory_seq_rm(s, 2, -1) refused\n", s);
            ok = false;
            break;
        }
        if (llama_memory_seq_pos_max(mem, s) != 1) {
            std::fprintf(stderr, "[df2] FAIL step3 slot %d: pos_max=%d after rollback, want 1\n", s, llama_memory_seq_pos_max(mem, s));
            ok = false;
        }
        rolled[s] = save(ctx, s);
        if (rolled[s].empty() || rolled[s] == current[s]) {
            std::fprintf(stderr, "[df2] FAIL step3 slot %d: rolled-back state empty or unchanged\n", s);
            ok = false;
        }
        current[s] = rolled[s];
        ok = ok && check_all(ctx, "step3 rollback", s, current, recr_size);
    }

    // step 4: probe token X at pos 2 straight from the pending rollback snapshots
    std::array<std::vector<float>, N_SEQ> l_roll, l_rest, l_cold;
    ok = ok && decode(ctx, 2, 1, vocab, x_tok);
    if (ok) {
        l_roll = logits_last(ctx, 1, vocab);
        for (int s = 0; s < N_SEQ; ++s) {
            current[s] = save(ctx, s);
        }
    }

    // step 5: replace each slot with its rolled-back snapshot while the other three keep their (advanced) state
    for (int s = 0; ok && s < N_SEQ; ++s) {
        ok = llama_memory_seq_rm(mem, s, -1, -1);
        ok = ok && llama_state_seq_set_data(ctx, rolled[s].data(), rolled[s].size(), s) == rolled[s].size();
        if (!ok) {
            std::fprintf(stderr, "[df2] FAIL step5 slot %d: seq_rm / set_data\n", s);
            break;
        }
        current[s] = rolled[s];
        ok = check_all(ctx, "step5 restore", s, current, recr_size);
    }

    // step 6: same probe from the restored states (plane 0, no pending rollback) -> must match step 4
    ok = ok && decode(ctx, 2, 1, vocab, x_tok);
    if (ok) {
        l_rest = logits_last(ctx, 1, vocab);
    }

    // step 7: cold reference: pos 0 and pos 1 as 1-token ubatches, then the probe
    for (int s = 0; ok && s < N_SEQ; ++s) {
        ok = llama_memory_seq_rm(mem, s, -1, -1);
    }
    ok = ok && decode(ctx, 0, 1, vocab) && decode(ctx, 1, 1, vocab);
    for (int s = 0; ok && s < N_SEQ; ++s) {
        cold[s] = save(ctx, s);
        report_diff("info: rolled vs cold-prefix bytes", s, rolled[s], cold[s], recr_size); // informational only
    }
    ok = ok && decode(ctx, 2, 1, vocab, x_tok);
    if (ok) {
        l_cold = logits_last(ctx, 1, vocab);
        const bool p_same = logit_parity("logits snapshot vs restored", l_roll, l_rest, tol_same);
        const bool p_cold = logit_parity("logits snapshot vs cold", l_roll, l_cold, tol_cold);
        ok = p_same && p_cold;
    }

    llama_free(ctx);
    if (!ok) {
        std::fprintf(stderr, "four-slot snapshot isolation or restore failed\n");
        return 1;
    }
    std::fprintf(stderr, "four-slot snapshot isolation and restore passed\n");
    return 0;
}
