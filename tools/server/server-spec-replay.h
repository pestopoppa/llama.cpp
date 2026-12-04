#pragma once

// INF50-SPEC-REPLAY-LIVELOCK-AUDIT-1: speculative checkpoint-replay helpers, dependency-free so that
// tests/test-spec-replay-livelock.cpp can compile them standalone.
//
// (1) spec_replay_accept: port of upstream a14280f (#33373, fixes #23268). After a speculative checkpoint
//     restore the slot re-decodes the tokens the target ALREADY accepted (accepted drafts + the target's own
//     correction token). Those tokens must be RE-ACCEPTED, never re-verified: a re-verification of a batch with
//     a different shape can flip a near-tie argmax at temp 0 (batch-shape dependent kernels), reject a token
//     the target itself chose one round earlier, restore again, and so on. Only the bonus row after the replayed
//     tokens is sampled.
//
// (2) spec_replay_watchdog: OBSERVE-ONLY rollback-streak watchdog. It counts consecutive checkpoint restores to
//     the SAME position with no committed progress in between. It never touches tokens; the caller decides how to
//     surface a trip (server: SLT_ERR + metric + clean slot error, never a silent drop/mutation as in #25819).

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <vector>

// Re-accept a replayed draft and sample only the bonus row.
//   sample(row)      -> token sampled from logits row `row` (advances the sampler over that position)
//   accept(token)    -> commit `token` into the sampler state
// rows.size() must be draft.size() + 1. Returns draft + bonus; never rejects a replayed token.
template <typename Token, typename SampleFn, typename AcceptFn>
static std::vector<Token> spec_replay_accept(const std::vector<int32_t> & rows, const std::vector<Token> & draft,
                                             SampleFn && sample, AcceptFn && accept) {
    std::vector<Token> result;
    if (rows.size() != draft.size() + 1) {
        return result; // caller asserts non-empty
    }
    result.reserve(rows.size());

    for (size_t i = 0; i < draft.size(); ++i) {
        // the sampled token is discarded - the call is what advances the sampler over this position
        (void) sample(rows[i]);
        accept(draft[i]);
        result.push_back(draft[i]);
    }

    const Token id = sample(rows[draft.size()]);
    accept(id);
    result.push_back(id);

    return result;
}

// default threshold: more than 3 consecutive no-progress restores at the same position trips the watchdog
static constexpr int32_t SPEC_REPLAY_WATCHDOG_MAX_DEFAULT = 3;

// LLAMA_SPEC_REPLAY_WATCHDOG_MAX: unset/invalid -> default 3; 0 -> watchdog disabled (still observes nothing)
static inline int32_t spec_replay_watchdog_max_from_env() {
    const char * v = getenv("LLAMA_SPEC_REPLAY_WATCHDOG_MAX");
    if (v == nullptr || *v == '\0') {
        return SPEC_REPLAY_WATCHDOG_MAX_DEFAULT;
    }
    char * end = nullptr;
    const long n = strtol(v, &end, 10);
    if (end == v || *end != '\0' || n < 0 || n > 1000000) {
        return SPEC_REPLAY_WATCHDOG_MAX_DEFAULT;
    }
    return (int32_t) n;
}

// process-wide trip counter (exported as the Prometheus counter llamacpp:spec_replay_watchdog_trips_total)
static inline std::atomic<uint64_t> & spec_replay_watchdog_trips_total() {
    static std::atomic<uint64_t> n { 0 };
    return n;
}

struct spec_replay_watchdog {
    int32_t max_streak = SPEC_REPLAY_WATCHDOG_MAX_DEFAULT; // 0 = disabled
    int32_t streak     = 0;  // consecutive restores to last_pos without committed progress
    int64_t last_pos   = -1; // checkpoint position (n_tokens) of the last restore
    int64_t n_trips    = 0;  // per-slot diagnostic counter

    // a checkpoint restore to position `pos`; returns true exactly when this restore trips the watchdog
    bool on_restore(int64_t pos) {
        streak   = (streak > 0 && pos == last_pos) ? streak + 1 : 1;
        last_pos = pos;
        if (max_streak > 0 && streak == max_streak + 1) {
            n_trips++;
            spec_replay_watchdog_trips_total().fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        return false;
    }

    // a verification round committed n_committed tokens; any progress ends the streak
    void on_commit(size_t n_committed) {
        if (n_committed > 0) {
            streak   = 0;
            last_pos = -1;
        }
    }

    void reset() {
        streak   = 0;
        last_pos = -1;
    }
};
