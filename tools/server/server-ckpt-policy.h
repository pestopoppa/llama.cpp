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
//   3. thinning     [#36375]  walk forward from the last retained checkpoint. Preserve branch points,
//                             current-task checkpoints, recent checkpoints, and pinned/snapslot states.
//   4. capacity               prefer evicting close checkpoints, preserving pinned states and end anchors.
//
// Restore selection [#25592]: a hybrid/recurrent ("exact") checkpoint holds a state that is valid only at its
// saved position. It is usable only when all of its tokens are a prefix of the new prompt and at least one token is
// left to process; it is never used to stand for an earlier position (no trimming of a later recurrent state, the
// #24797 approach is rejected). Non-exact (attention/SWA) keeps the legacy range rule unchanged.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

struct server_checkpoint_candidate {
    int64_t n_tokens = 0;
    int id_task = -1;
    bool is_user = false;
    bool keep_for_spacing = false;
    bool required = false;
};

// Candidates are ordered by token count. Returns retained indices in that same order.
// Required checkpoints can exceed capacity. Based on upstream llama.cpp PR #36375.
inline std::vector<size_t> server_checkpoint_select(
        const std::vector<server_checkpoint_candidate> & candidates,
        int32_t max_checkpoints,
        int64_t min_step,
        bool preserve_tail,
        size_t * n_evicted = nullptr) {
    if (n_evicted) {
        *n_evicted = 0;
    }
    if (candidates.empty() || max_checkpoints <= 0) {
        return {};
    }

    const size_t n_candidates = candidates.size();
    std::vector<bool> anchor(n_candidates, false);
    size_t latest_user = n_candidates;

    for (size_t i = 0; i < n_candidates; ++i) {
        if (candidates[i].is_user) {
            latest_user = i;
        }
    }

    anchor[0] = true;
    anchor[n_candidates - 1] = true;
    if (latest_user < n_candidates) {
        anchor[latest_user] = true;
    }
    if (preserve_tail && n_candidates > 1 &&
        (candidates[n_candidates - 2].id_task == candidates[n_candidates - 1].id_task ||
         candidates[n_candidates - 2].id_task == -1) &&
        candidates[n_candidates - 1].n_tokens - candidates[n_candidates - 2].n_tokens < min_step) {
        anchor[n_candidates - 2] = true;
    }

    const int64_t span = candidates.back().n_tokens - candidates.front().n_tokens;
    const auto required = [&](size_t i) { return candidates[i].required; };
    const size_t capacity = (size_t) max_checkpoints;
    std::vector<size_t> selected;
    if (span < min_step && n_candidates > capacity) {
        std::vector<bool> chosen(n_candidates, false);
        const auto add = [&](size_t i) {
            if (!chosen[i] && (selected.size() < capacity || required(i) || (capacity > 1 && i == n_candidates - 1))) {
                chosen[i] = true;
                selected.push_back(i);
            }
        };
        if (capacity > 1) {
            add(0);
        }
        for (size_t i = 0; i < n_candidates; ++i) {
            if (required(i)) {
                add(i);
            }
        }
        if (capacity > 1 || selected.empty()) {
            add(n_candidates - 1);
        }
        for (size_t i = 1; i + 1 < n_candidates; ++i) {
            if (anchor[i]) {
                add(i);
            }
        }
        for (size_t k = 1; k + 1 < capacity && selected.size() < capacity; ++k) {
            const int64_t target = candidates.front().n_tokens + span * (int64_t) k / (max_checkpoints - 1);
            size_t best = n_candidates;
            int64_t best_distance = 0;
            for (size_t i = 0; i < n_candidates; ++i) {
                if (chosen[i]) {
                    continue;
                }
                const int64_t distance = candidates[i].n_tokens > target
                    ? candidates[i].n_tokens - target
                    : target - candidates[i].n_tokens;
                if (best == n_candidates || distance < best_distance ||
                    (distance == best_distance && candidates[i].is_user && !candidates[best].is_user)) {
                    best = i;
                    best_distance = distance;
                }
            }
            add(best);
        }
        std::sort(selected.begin(), selected.end());
        if (n_evicted) {
            *n_evicted = n_candidates - selected.size();
        }
        return selected;
    }

    if (span < min_step) {
        for (size_t i = 0; i < n_candidates; ++i) {
            selected.push_back(i);
        }
        return selected;
    }

    {
        const auto select_spaced = [&]() {
            std::vector<size_t> result;
            result.push_back(0);
            for (size_t i = 1; i + 1 < n_candidates; ++i) {
                if (anchor[i] || candidates[i].keep_for_spacing || required(i)) {
                    result.push_back(i);
                    continue;
                }

                const size_t last = result.back();
                const int64_t gap = candidates[i].n_tokens - candidates[last].n_tokens;
                if (gap >= min_step) {
                    result.push_back(i);
                } else if (candidates[i].is_user && !candidates[last].is_user &&
                           !anchor[last] && !candidates[last].keep_for_spacing && !required(last)) {
                    result.back() = i;
                }
            }
            if (n_candidates > 1) {
                result.push_back(n_candidates - 1);
            }
            return result;
        };

        selected = select_spaced();
        const bool needs_coverage = selected.size() < 3 ||
            (n_candidates > (size_t) max_checkpoints && selected.size() == 3);
        if (min_step > 0 && needs_coverage && max_checkpoints >= 3 &&
            std::count(anchor.begin(), anchor.end(), true) < max_checkpoints && n_candidates > 2) {
            const int64_t midpoint = candidates.front().n_tokens + span / 2;
            size_t best = n_candidates;
            int64_t best_distance = 0;
            for (size_t i = 1; i + 1 < n_candidates; ++i) {
                if (anchor[i] || candidates[i].keep_for_spacing || required(i)) {
                    continue;
                }
                const int64_t distance = candidates[i].n_tokens > midpoint
                    ? candidates[i].n_tokens - midpoint
                    : midpoint - candidates[i].n_tokens;
                if (best == n_candidates || distance < best_distance) {
                    best = i;
                    best_distance = distance;
                }
            }
            if (best != n_candidates) {
                anchor[best] = true;
                selected = select_spaced();
            }
        }
    }

    auto evict = [&]() {
        size_t victim = selected.size();
        size_t victim_checkpoint = 0;
        int64_t victim_gap = 0;

        for (size_t j = 1; j < selected.size(); ++j) {
            const size_t left = selected[j - 1];
            const size_t right = selected[j];
            const int64_t gap = candidates[right].n_tokens - candidates[left].n_tokens;
            for (int endpoint = 0; endpoint < 2; ++endpoint) {
                const size_t candidate = endpoint == 0 ? left : right;
                const size_t other = endpoint == 0 ? right : left;
                if (anchor[candidate] || required(candidate) || (candidates[candidate].is_user && !candidates[other].is_user)) {
                    continue;
                }
                if (victim == selected.size() ||
                    candidates[candidate].is_user < candidates[victim_checkpoint].is_user ||
                    (candidates[candidate].is_user == candidates[victim_checkpoint].is_user && gap < victim_gap)) {
                    victim = j - 1 + (size_t) endpoint;
                    victim_checkpoint = candidate;
                    victim_gap = gap;
                }
            }
        }

        if (victim == selected.size()) {
            for (size_t j = 0; j < selected.size(); ++j) {
                const size_t candidate = selected[j];
                if (anchor[candidate] || required(candidate)) {
                    continue;
                }
                if (victim == selected.size() || candidates[candidate].is_user < candidates[victim_checkpoint].is_user) {
                    victim = j;
                    victim_checkpoint = candidate;
                }
            }
        }

        if (victim == selected.size()) {
            return false;
        }
        selected.erase(selected.begin() + victim);
        return true;
    };

    while (selected.size() > (size_t) max_checkpoints) {
        if (!evict()) {
            const auto victim = std::find_if(selected.begin(), selected.end(), [&](size_t i) {
                return !required(i) && (max_checkpoints == 1 || i != 0) && i != n_candidates - 1;
            });
            if (victim == selected.end()) {
                break;
            }
            selected.erase(victim);
        }
        if (n_evicted) {
            ++*n_evicted;
        }
    }

    return selected;
}

struct server_ckpt_meta {
    int64_t n_tokens = 0;
    int32_t pos_min  = 0;
    int32_t pos_max  = 0;
    int     id_task  = -1;
    bool    pinned   = false; // [KPF-15]
    bool    snapslot = false; // [KPF-64] n-4 checkpoint copied from rollback snapshot slot 4
    bool    is_user  = false;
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
    size_t n_thinned    = 0;   // #36375
    size_t n_evicted    = 0;   // capacity
};

struct server_ckpt_new {
    int64_t n_tokens = 0;
    int32_t pos_max  = 0;
    int     id_task  = -1;
    bool    pinned   = false;
    bool    is_user  = false;
    bool    preserve_tail = false;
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

    std::vector<size_t> indices;
    indices.reserve(ckpts.size() + 1);
    std::vector<bool> erased(ckpts.size(), false);

    // 2. supersede unpinned same-n_tokens [#28302]
    for (size_t i = 0; i < ckpts.size(); ++i) {
        const auto & c = ckpts[i];
        if (!c.pinned && c.n_tokens == nw.n_tokens) {
            plan.insert_front = plan.insert_front || i == 0;
            erased[i] = true;
            plan.n_superseded++;
        } else {
            indices.push_back(i);
        }
    }

    // 3. forward spacing and capacity, with the pending checkpoint included.
    const size_t pending = ckpts.size();
    indices.insert(plan.insert_front ? indices.begin() : indices.end(), pending);
    const auto tokens = [&](size_t i) { return i == pending ? nw.n_tokens : ckpts[i].n_tokens; };
    std::stable_sort(indices.begin(), indices.end(), [&](size_t a, size_t b) { return tokens(a) < tokens(b); });

    std::vector<server_checkpoint_candidate> candidates;
    candidates.reserve(indices.size());
    for (const size_t i : indices) {
        if (i == pending) {
            candidates.push_back({ nw.n_tokens, nw.id_task, nw.is_user, true, true });
        } else {
            const auto & c = ckpts[i];
            const bool recent = nw.n_tokens - c.n_tokens <= min_step;
            const bool keep_for_spacing = c.id_task == nw.id_task || c.snapslot || c.is_user || recent;
            candidates.push_back({ c.n_tokens, c.id_task, c.is_user, keep_for_spacing, c.pinned });
        }
    }

    // The pending checkpoint is required even if capacity is one.
    const int32_t capacity = n_max < 0 ? INT32_MAX : std::max(1, n_max);
    const auto selected = server_checkpoint_select(candidates, capacity, min_step, nw.preserve_tail, &plan.n_evicted);
    plan.n_thinned = candidates.size() - selected.size() - plan.n_evicted;
    size_t kept = 0;
    for (size_t j = 0; j < indices.size(); ++j) {
        if (kept < selected.size() && selected[kept] == j) {
            ++kept;
        } else {
            erased[indices[j]] = true;
        }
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
