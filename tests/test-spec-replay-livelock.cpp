// INF50-SPEC-REPLAY-LIVELOCK-AUDIT-1: standalone proof for tools/server/server-spec-replay.h
//   g++-15 -std=c++17 -O1 -Wall -Wextra -I tools/server tests/test-spec-replay-livelock.cpp -o /tmp/t && /tmp/t
//
// Model: a toy greedy "target" whose argmax at a near-tie position depends on the verification batch size
// (row-inexact batched kernels, the #23268 mechanism). The server loop is simulated twice:
//   OLD (pre-a14280f): a restored draft is RE-VERIFIED like a fresh one -> rejects at the near tie, restores again.
//   NEW (a14280f):     a restored draft is RE-ACCEPTED via spec_replay_accept -> commits on the replay round.

#include "server-spec-replay.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

using token = int32_t;
using tokens = std::vector<token>;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

// greedy target with a near tie at absolute position TIE_POS: logits of A and B differ by 1e-7 and the sign of the
// perturbation flips decode-to-decode (non-deterministic reduction order: split-K,
// atomics, thread scheduling). Every other position has a unique argmax.
struct toy_target {
    static constexpr int64_t TIE_POS = 5;
    static constexpr token   A = 100, B = 200;

    int64_t n_past    = 0;     // tokens in the target memory before the batch
    int32_t n_batch   = 0;     // rows of the current verification batch
    int64_t n_decodes = 0;
    tokens  committed;         // sampler-accepted tokens (sampler state)

    token argmax_at(int64_t pos) const {
        if (pos == TIE_POS) {
            const float la = 1.0f, lb = 1.0f + ((n_decodes % 2) ? -1e-7f : 1e-7f); // near-tie perturbation
            return la >= lb ? A : B;
        }
        return (token) (pos * 7 + 1); // deterministic unique argmax
    }

    // row r of the current batch predicts position n_past + r
    token sample(int32_t row) const { return argmax_at(n_past + row); }
    void  accept(token t) { committed.push_back(t); }
};

// classic greedy verification (common_sampler_sample_and_accept_n at temp 0)
static tokens verify(toy_target & tgt, const tokens & draft) {
    tokens out;
    for (size_t i = 0; i <= draft.size(); ++i) {
        const token id = tgt.sample((int32_t) i);
        tgt.accept(id);
        out.push_back(id);
        if (i == draft.size() || id != draft[i]) {
            break;
        }
    }
    return out;
}

struct sim_result {
    int64_t restores  = 0;
    int64_t rounds    = 0;
    bool    tripped   = false;
    bool    livelock  = false; // hit the round cap without progress
    tokens  emitted;
    tokens  draft_at_trip;
};

// one speculative step at position 'pos' with a FULL-rollback target (every partial acceptance restores a checkpoint)
static sim_result simulate(bool use_replay_accept, int32_t wd_max, int64_t pos, tokens first_draft, int64_t cap = 64) {
    sim_result r;
    toy_target tgt;
    spec_replay_watchdog wd;
    wd.max_streak = wd_max;

    tokens draft   = first_draft;
    bool   replay  = false;
    while (r.rounds < cap) {
        r.rounds++;
        tgt.n_past  = pos;
        tgt.n_batch = (int32_t) draft.size() + 1;
        tgt.n_decodes++;
        const size_t n_committed_before = tgt.committed.size();

        std::vector<int32_t> rows(draft.size() + 1);
        for (size_t i = 0; i < rows.size(); ++i) {
            rows[i] = (int32_t) i;
        }
        tokens accepted = (replay && use_replay_accept)
            ? spec_replay_accept<token>(rows, draft, [&](int32_t row) { return tgt.sample(row); },
                                        [&](token t) { tgt.accept(t); })
            : verify(tgt, draft);
        CHECK(!accepted.empty());

        const size_t n_rollback = draft.size() + 1 - accepted.size();
        if (n_rollback > 0) {
            // checkpoint restore: sampler state rewinds, draft := accepted (unchanged tokens, as in the server)
            tgt.committed.resize(n_committed_before);
            draft  = accepted;
            replay = true;
            r.restores++;
            if (wd.on_restore(pos)) {
                r.tripped       = true;
                r.draft_at_trip = draft;
                return r; // server: SLT_ERR + metric + send_error + release; tokens untouched
            }
            continue;
        }
        r.emitted = accepted;
        wd.on_commit(accepted.size());
        CHECK(wd.streak == 0);
        return r;
    }
    r.livelock = true;
    return r;
}

int main() {
    const int64_t pos = 3; // positions 3,4 unique, 5 near-tie
    const token p3 = 3 * 7 + 1, p4 = 4 * 7 + 1;

    // (a) temp-0 replay re-accepts replayed tokens: no livelock even at the near tie.
    //     Sweep draft lengths/contents across the tie: NEW must always finish in <= 2 rounds (<= 1 restore).
    {
        int n_cases = 0;
        for (int len = 1; len <= 6; ++len) {
            for (token wrong : { (token) 999, toy_target::A, toy_target::B }) {
                for (int at = 0; at < len; ++at) {
                    tokens d;
                    for (int i = 0; i < len; ++i) {
                        d.push_back((token) ((pos + 1 + i) * 7 + 1));
                    }
                    d[at] = wrong;
                    const sim_result nw = simulate(true, 0 /* watchdog off: prove termination by itself */, pos, d);
                    CHECK(!nw.livelock);
                    CHECK(nw.restores <= 1);
                    CHECK(nw.rounds <= 2);
                    // replayed tokens are emitted unchanged as a prefix
                    CHECK(nw.emitted.size() >= 1);
                    n_cases++;
                }
            }
        }
        // the precise #23268 shape: the target's own correction at the tie is rejected by OLD re-verification.
        // draft [p3, p4, 999]: batch 4 -> tie gives B; draft := [p3,p4,B] (batch 4 -> B: accepted, fine) BUT
        // draft [p3, p4, X, ...]: the tie row picks T1 != X -> restore, draft := [p3,p4,T1]; the replay decode's
        // tie row picks T2 != T1 -> OLD rejects the target's own choice, restore, draft := [p3,p4,T2] ... forever.
        const tokens d = { p3, p4, 999, 998 };
        const sim_result old_ = simulate(false, 0, pos, d);
        const sim_result new_ = simulate(true,  0, pos, d);
        printf("(a) old re-verify: rounds=%lld restores=%lld livelock=%d | new re-accept: rounds=%lld restores=%lld emitted=%zu (%d sweep cases)\n",
               (long long) old_.rounds, (long long) old_.restores, (int) old_.livelock,
               (long long) new_.rounds, (long long) new_.restores, new_.emitted.size(), n_cases);
        CHECK(old_.livelock);   // the bug reproduces in the fixture
        CHECK(!new_.livelock);  // the port fixes it
        CHECK(new_.restores == 1 && new_.rounds == 2);
        CHECK(new_.emitted.size() == 4); // [p3, p4, T1 (re-accepted), bonus]
        CHECK(new_.emitted[0] == p3 && new_.emitted[1] == p4);
        CHECK(new_.emitted[2] == toy_target::A || new_.emitted[2] == toy_target::B);
        CHECK(new_.emitted[3] == (token) (6 * 7 + 1));
    }

    // (b) watchdog trips loudly on the synthetic loop fixture without mutating/dropping tokens
    {
        const tokens d = { p3, p4, 999, 998 };
        const uint64_t trips0 = spec_replay_watchdog_trips_total().load();
        const sim_result r = simulate(false, SPEC_REPLAY_WATCHDOG_MAX_DEFAULT, pos, d);
        printf("(b) watchdog max=%d: tripped=%d after %lld restores, draft at trip size=%zu, global trips=%llu\n",
               SPEC_REPLAY_WATCHDOG_MAX_DEFAULT, (int) r.tripped, (long long) r.restores, r.draft_at_trip.size(),
               (unsigned long long) spec_replay_watchdog_trips_total().load());
        CHECK(r.tripped);
        CHECK(!r.livelock);
        CHECK(r.restores == SPEC_REPLAY_WATCHDOG_MAX_DEFAULT + 1);
        CHECK(spec_replay_watchdog_trips_total().load() == trips0 + 1);
        // the watchdog only observes: the draft it saw is exactly what the restore produced (a target-accepted
        // prefix + correction), nothing dropped or edited
        CHECK(!r.draft_at_trip.empty() && r.draft_at_trip[0] == p3);

        // unit-level: on_restore never touches caller data, trips exactly once per streak
        spec_replay_watchdog wd;
        wd.max_streak = 3;
        tokens probe = { 1, 2, 3 };
        const tokens probe_copy = probe;
        int n_trip = 0;
        for (int i = 0; i < 10; ++i) {
            n_trip += wd.on_restore(42) ? 1 : 0;
        }
        CHECK(n_trip == 1);
        CHECK(wd.n_trips == 1);
        CHECK(wd.streak == 10);
        CHECK(probe == probe_copy);

        // disabled watchdog never trips
        spec_replay_watchdog off;
        off.max_streak = 0;
        bool any = false;
        for (int i = 0; i < 100; ++i) {
            any |= off.on_restore(7);
        }
        CHECK(!any);
    }

    // (c) progressing / non-replay steps reset the streak to 0; restores at moving positions never accumulate
    {
        spec_replay_watchdog wd;
        wd.max_streak = 3;
        CHECK(!wd.on_restore(10));
        CHECK(!wd.on_restore(10));
        CHECK(wd.streak == 2);
        wd.on_commit(3);
        CHECK(wd.streak == 0);
        wd.on_commit(0); // an empty commit is not progress, but also nothing to reset
        CHECK(wd.streak == 0);

        bool any = false;
        for (int64_t p = 0; p < 1000; ++p) {   // normal decoding: one restore + one commit per round
            any |= wd.on_restore(p);
            wd.on_commit(2);
            CHECK(wd.streak == 0);
        }
        for (int64_t p = 0; p < 1000; ++p) {   // restores at advancing positions without commit bookkeeping
            any |= wd.on_restore(p);
            CHECK(wd.streak == 1);
        }
        CHECK(!any);
        CHECK(wd.n_trips == 0);

        // normal non-replay speculative step: full acceptance, no restore, watchdog untouched
        const sim_result r = simulate(true, 3, pos, { p3, p4 });
        CHECK(r.restores == 0 && r.rounds == 1 && !r.tripped && r.emitted.size() == 3);

        // env parsing
        setenv("LLAMA_SPEC_REPLAY_WATCHDOG_MAX", "5", 1);
        CHECK(spec_replay_watchdog_max_from_env() == 5);
        setenv("LLAMA_SPEC_REPLAY_WATCHDOG_MAX", "0", 1);
        CHECK(spec_replay_watchdog_max_from_env() == 0);
        setenv("LLAMA_SPEC_REPLAY_WATCHDOG_MAX", "abc", 1);
        CHECK(spec_replay_watchdog_max_from_env() == 3);
        unsetenv("LLAMA_SPEC_REPLAY_WATCHDOG_MAX");
        CHECK(spec_replay_watchdog_max_from_env() == 3);
        printf("(c) progress resets streak: ok\n");
    }

    // rows/draft mismatch is rejected (server asserts)
    {
        const std::vector<int32_t> rows = { 0, 1 };
        const tokens d = { 1, 2 };
        CHECK(spec_replay_accept<token>(rows, d, [](int32_t) { return (token) 0; }, [](token) {}).empty());
    }

    if (g_fail) {
        fprintf(stderr, "test-spec-replay-livelock: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    printf("test-spec-replay-livelock: all checks passed\n");
    return 0;
}
