#pragma once

// [KPF-CKPT-THINNING-25592] pure context-checkpoint retention and restore-selection policy.
//
// server-context.cpp maps slot.prompt.checkpoints onto a vector of server_ckpt_meta (same order, oldest first),
// asks this header for a plan and applies it; tests/test-kpf-ckpt-thinning-25592.cpp drives the very same functions.
// No llama/ggml dependency on purpose.
//
// Retention (create_checkpoint), applied in this order:
//   1. identity     [KPF-15]  same (n_tokens, pos_max) as an existing checkpoint:
//                             new pinned   -> pin the existing one, no new copy
//                             existing pinned, new unpinned -> no new copy (the pinned one already holds the state)
//   2. supersede    [#28302]  every UNPINNED checkpoint with the new n_tokens is replaced by the new one
//                             (a pinned checkpoint is never discarded or overwritten by an unpinned insert)
//   3. thinning     [#34101]  reverse scan: keep current-task, pinned [KPF-15], oldest (PFXC-A2 shared-prefix
//                             anchor), snapslot [KPF-64] and the last min_step tokens; older ones keep at most the
//                             newest checkpoint of every min_step span
//   4. capacity               evict the oldest unpinned non-anchor checkpoint until there is room (PFXC-A2 / KPF-15)
//
// Restore selection [#25592]: a hybrid/recurrent ("exact") checkpoint holds a state that is valid only at its
// saved position. It is usable only when all of its tokens are a prefix of the new prompt and at least one token is
// left to process; it is never used to stand for an earlier position (no trimming of a later recurrent state, the
// #24797 approach is rejected). Non-exact (attention/SWA) keeps the legacy range rule unchanged.

#include <cstddef>
#include <cstdint>
#include <vector>

struct server_ckpt_meta {
    int64_t n_tokens = 0;
    int32_t pos_min  = 0;
    int32_t pos_max  = 0;
    int     id_task  = -1;
    bool    pinned   = false; // [KPF-15]
    bool    snapslot = false; // [KPF-64] n-4 checkpoint copied from rollback snapshot slot 4
};

enum server_ckpt_action {
    SERVER_CKPT_INSERT     = 0, // erase `erase` (ascending original indices), then append the new checkpoint
    SERVER_CKPT_PIN_EXISTS = 1, // set pinned on checkpoint `existing`, nothing else
    SERVER_CKPT_SKIP       = 2, // an existing pinned checkpoint already holds the state
};

struct server_ckpt_plan {
    server_ckpt_action action = SERVER_CKPT_INSERT;
    int existing = -1;
    bool insert_front = false; // replacing the shared-prefix anchor keeps it at the front
    std::vector<size_t> erase; // original indices, ascending
    size_t n_superseded = 0;   // #28302
    size_t n_thinned    = 0;   // #34101
    size_t n_evicted    = 0;   // capacity
};

struct server_ckpt_new {
    int64_t n_tokens = 0;
    int32_t pos_max  = 0;
    int     id_task  = -1;
    bool    pinned   = false;
};

// hybrid/recurrent memory: the state is valid only at its exact final position
// seq_rm_type values follow common_context_seq_rm_type (FULL = 2, RS = 3)
inline bool server_ckpt_state_exact(int seq_rm_type) {
    return seq_rm_type == 2 || seq_rm_type == 3;
}

// [#25592] the position range recorded for a new checkpoint
inline void server_ckpt_normalize_pos(bool exact, int32_t & pos_min, int32_t & pos_max) {
    if (exact) {
        pos_min = pos_max;
    }
}

inline server_ckpt_plan server_ckpt_plan_create(
        const std::vector<server_ckpt_meta> & ckpts,
        const server_ckpt_new & nw,
        int64_t min_step,
        int32_t n_max) {
    server_ckpt_plan plan;

    // 1. identity [KPF-15]
    for (size_t i = 0; i < ckpts.size(); ++i) {
        const auto & c = ckpts[i];
        if (c.n_tokens != nw.n_tokens || c.pos_max != nw.pos_max) {
            continue;
        }
        if (nw.pinned) {
            plan.action   = SERVER_CKPT_PIN_EXISTS;
            plan.existing = (int) i;
            return plan;
        }
        if (c.pinned) {
            plan.action   = SERVER_CKPT_SKIP;
            plan.existing = (int) i;
            return plan;
        }
    }

    // working list: original indices still alive
    std::vector<size_t> live(ckpts.size());
    for (size_t i = 0; i < ckpts.size(); ++i) {
        live[i] = i;
    }
    std::vector<bool> erased(ckpts.size(), false);

    // 2. supersede unpinned same-n_tokens [#28302]
    for (size_t k = 0; k < live.size(); ) {
        const auto & c = ckpts[live[k]];
        if (!c.pinned && c.n_tokens == nw.n_tokens) {
            if (live[k] == 0) {
                plan.insert_front = true;
            }
            erased[live[k]] = true;
            live.erase(live.begin() + k);
            plan.n_superseded++;
            continue;
        }
        ++k;
    }

    // 3. reverse-scan thinning [#34101]
    {
        int64_t next = nw.n_tokens;
        for (size_t k = live.size(); k-- > 0; ) {
            const auto & c = ckpts[live[k]];
            const bool keep =
                c.id_task == nw.id_task ||
                c.pinned ||
                c.snapslot ||
                (k == 0 && !plan.insert_front) ||
                c.n_tokens + min_step >= nw.n_tokens ||
                c.n_tokens + min_step <= next;
            if (!keep) {
                erased[live[k]] = true;
                live.erase(live.begin() + k);
                plan.n_thinned++;
                continue;
            }
            next = c.n_tokens;
        }
    }

    // 4. capacity: oldest unpinned, never the PFXC-A2 anchor (index 0) while n_max > 1
    while (n_max >= 0 && live.size() >= (size_t) n_max) {
        size_t v = live.size();
        for (size_t k = 0; k < live.size(); ++k) {
            if (!ckpts[live[k]].pinned) {
                v = k;
                break;
            }
        }
        if (v == live.size()) {
            break; // only pinned left: bounded by the requests' checkpoint_at
        }
        if (v == 0 && live.size() > 1 && n_max > 1 && !plan.insert_front) {
            size_t w = live.size();
            for (size_t k = 1; k < live.size(); ++k) {
                if (!ckpts[live[k]].pinned) {
                    w = k;
                    break;
                }
            }
            if (w == live.size()) {
                break; // all non-anchor checkpoints are pinned: keep the anchor
            }
            v = w;
        }
        erased[live[v]] = true;
        live.erase(live.begin() + v);
        plan.n_evicted++;
    }

    for (size_t i = 0; i < ckpts.size(); ++i) {
        if (erased[i]) {
            plan.erase.push_back(i);
        }
    }
    return plan;
}

// apply an INSERT plan's erase list to any sequence container (std::list / std::vector), in place
template <typename C>
inline void server_ckpt_apply_erase(C & c, const std::vector<size_t> & erase) {
    size_t idx = 0;
    size_t e   = 0;
    for (auto it = c.begin(); it != c.end() && e < erase.size(); ++idx) {
        if (idx == erase[e]) {
            it = c.erase(it);
            ++e;
        } else {
            ++it;
        }
    }
}

// whether the live state cannot serve the shared prefix, i.e. a checkpoint must be searched
//   live_pos_min: llama_memory_seq_pos_min() of the live state (hybrid: the recurrent cell, i.e. its last position)
inline bool server_ckpt_need_restore(bool exact, int32_t live_pos_min, int32_t pos_next, bool has_new_tokens, int32_t pos_min_thold) {
    if (exact) {
        // the live recurrent state is valid only at its last position: it must lie strictly before the next token
        return live_pos_min >= pos_next - (has_new_tokens ? 0 : 1);
    }
    return live_pos_min >= pos_min_thold;
}

// whether checkpoint c can restore the prompt prefix ending before pos_next (n_past tokens shared)
//   has_new_tokens: the new prompt is longer than n_past
//   pos_min_thold:  legacy (non-exact) threshold: pos_next - n_swa - (has_new_tokens ? 0 : 1), clamped at 0
inline bool server_ckpt_usable(
        const server_ckpt_meta & c,
        bool exact,
        int64_t n_past,
        int32_t pos_next,
        bool has_new_tokens,
        int32_t pos_min_thold) {
    if (exact) {
        // [#25592] every token of the checkpoint (positions 0..pos_max) is in the shared prefix, and at least one
        // token is left to process [TAG_PROMPT_LOGITS]; n_swa slack does not apply to a self-contained state
        const int32_t pos_eval = pos_next - (has_new_tokens ? 0 : 1);
        const int64_t n_eval   = n_past   - (has_new_tokens ? 0 : 1);
        return c.pos_max < pos_eval && c.n_tokens <= n_eval;
    }
    // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
    if (c.pos_max > pos_next) {
        return false;
    }
    return c.pos_min < pos_min_thold || c.pos_min == 0;
}

// newest usable checkpoint, -1 if none
inline int server_ckpt_select(
        const std::vector<server_ckpt_meta> & ckpts,
        bool exact,
        int64_t n_past,
        int32_t pos_next,
        bool has_new_tokens,
        int32_t pos_min_thold) {
    for (size_t k = ckpts.size(); k-- > 0; ) {
        if (server_ckpt_usable(ckpts[k], exact, n_past, pos_next, has_new_tokens, pos_min_thold)) {
            return (int) k;
        }
    }
    return -1;
}

// pos_next after restoring c (exact: pos_max + 1, the state's own next position)
inline int32_t server_ckpt_restore_pos_next(const server_ckpt_meta & c, bool exact, int32_t pos_next) {
    if (exact) {
        return c.pos_max + 1 < pos_next ? c.pos_max + 1 : pos_next;
    }
    const int32_t p = c.pos_min + 1 > c.pos_max ? c.pos_min + 1 : c.pos_max;
    return p < pos_next ? p : pos_next;
}

// n_past after restoring c; n_up_to_pos = slot.prompt.tokens.size_up_to_pos(restored pos_next)
inline int64_t server_ckpt_restore_n_past(const server_ckpt_meta & c, int64_t n_up_to_pos) {
    return n_up_to_pos < c.n_tokens ? n_up_to_pos : c.n_tokens;
}

// a checkpoint that does not describe a prefix of the (possibly restored) shared prompt is stale
//   exact:     any token at or after pos_next, or more tokens than n_past -> diverged
//   non-exact: legacy rule pos_max > pos_next
inline bool server_ckpt_invalidated(const server_ckpt_meta & c, bool exact, int64_t n_past, int32_t pos_next) {
    if (exact) {
        return c.pos_max >= pos_next || c.n_tokens > n_past;
    }
    return c.pos_max > pos_next;
}
