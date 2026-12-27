#pragma once

// UFH14-A7-GENCKPT (intake-2758#record): generation-time periodic, structural-boundary,
// and causal template-stable-end checkpoint policy for hybrid/recurrent/SWA slots.
//
// Shared header consumed directly by server-context.cpp and offline replay / unit tests
// so runtime server behavior and offline trace replay execute the exact same state machine.

#include "common.h"

#include <algorithm>
#include <cstdint>
#include <list>
#include <memory>
#include <string>

struct server_gen_ckpt_config {
    int32_t interval         = 0;     // periodic checkpoint every N generated tokens (0 = off; e.g. 1024)
    int32_t tail_margin      = 0;     // causal template-stable-end rolling stride M (0 = off; e.g. 64 or 128)
    bool    boundaries       = false; // checkpoint at structural assistant/reasoning/tool boundaries
    int32_t boundary_min_gap = 16;    // min tokens between consecutive structural boundary checkpoints

    bool enabled() const {
        return interval > 0 || tail_margin > 0 || boundaries;
    }
};

struct server_gen_ckpt_action {
    bool save_permanent = false; // persist into slot.prompt.checkpoints
    bool save_tail_roll = false; // update causal rolling template-stable-end slots
    bool is_periodic    = false;
    bool is_boundary    = false;
};

// Element adapters so the same policy serves std::list<shared_ptr<const ckpt>> (offline replay/tests)
// and std::list<common_prompt_checkpoint> (v14 slot.prompt.checkpoints; copies share data_tgt/data_dft).
inline const common_prompt_checkpoint & server_gen_ckpt_ref(const std::shared_ptr<const common_prompt_checkpoint> & p) { return *p; }
inline const common_prompt_checkpoint & server_gen_ckpt_ref(const common_prompt_checkpoint & c) { return c; }
inline std::shared_ptr<const common_prompt_checkpoint> server_gen_ckpt_make(std::shared_ptr<const common_prompt_checkpoint> p, const std::shared_ptr<const common_prompt_checkpoint> *) { return p; }
inline common_prompt_checkpoint server_gen_ckpt_make(std::shared_ptr<const common_prompt_checkpoint> p, const common_prompt_checkpoint *) { return *p; }

// Insert a checkpoint into a sorted checkpoint list while enforcing max_checkpoints
// and preserving the oldest prefix-anchor checkpoint (PFXC-A2) on capacity eviction.
// Deduplicates by n_tokens (supersedes existing unpinned checkpoint at the same n_tokens; KPF-15 pinned
// checkpoints are never evicted and an already-held pinned one at that n_tokens wins).
template <typename List>
inline bool server_gen_ckpt_insert_sorted(
        List & checkpoints,
        std::shared_ptr<const common_prompt_checkpoint> ckpt,
        int32_t max_checkpoints) {
    using elem_t = typename List::value_type;
    if (!ckpt || max_checkpoints <= 0) {
        return false;
    }

    const int64_t pos = ckpt->n_tokens;

    for (auto it = checkpoints.begin(); it != checkpoints.end(); ) {
        const auto & c = server_gen_ckpt_ref(*it);
        if (c.n_tokens == pos) {
            if (c.pinned) {
                return false;
            }
            it = checkpoints.erase(it);
        } else {
            ++it;
        }
    }

    // Enforce capacity: evict the oldest unpinned, skipping the oldest (anchor) when possible
    while (checkpoints.size() >= (size_t) max_checkpoints) {
        auto victim = std::find_if(checkpoints.begin(), checkpoints.end(),
                [](const elem_t & e) { return !server_gen_ckpt_ref(e).pinned; });
        if (victim == checkpoints.end()) {
            break;
        }
        if (victim == checkpoints.begin() && checkpoints.size() > 1 && max_checkpoints > 1) {
            auto next = std::find_if(std::next(victim), checkpoints.end(),
                    [](const elem_t & e) { return !server_gen_ckpt_ref(e).pinned; });
            if (next == checkpoints.end()) {
                break;
            }
            victim = next;
        }
        checkpoints.erase(victim);
    }

    auto pos_it = checkpoints.begin();
    while (pos_it != checkpoints.end() && server_gen_ckpt_ref(*pos_it).n_tokens < pos) {
        ++pos_it;
    }
    checkpoints.insert(pos_it, server_gen_ckpt_make(std::move(ckpt), (const elem_t *) nullptr));
    return true;
}

struct server_gen_ckpt_state {
    bool    active           = false;
    int64_t gen_start_tokens = 0;
    int64_t next_periodic_at = 0;
    int64_t last_tail_at     = 0;
    int64_t last_boundary_at = -1;

    std::string tail_text;

    // At most 2 causal rolling tail checkpoints live outside slot.prompt.checkpoints during decode;
    // at most 1 template-stable-end checkpoint is promoted on finish and both slots are released.
    std::shared_ptr<const common_prompt_checkpoint> rolling_tail_prev;
    std::shared_ptr<const common_prompt_checkpoint> rolling_tail_curr;

    void reset() {
        active           = false;
        gen_start_tokens = 0;
        next_periodic_at = 0;
        last_tail_at     = 0;
        last_boundary_at = -1;
        tail_text.clear();
        rolling_tail_prev.reset();
        rolling_tail_curr.reset();
    }

    void begin_generation(int64_t start_n_tokens, const server_gen_ckpt_config & cfg) {
        reset();
        active           = true;
        gen_start_tokens = start_n_tokens;
        next_periodic_at = cfg.interval > 0 ? start_n_tokens + cfg.interval : 0;
        last_tail_at     = start_n_tokens;
        last_boundary_at = -1;
    }

    // Detect newly completed structural assistant/reasoning/tool boundary tags across piece boundaries.
    // Returns true iff appending `added_piece` completes one of the boundary markers at index >= prev_tail.size().
    static bool detect_boundary_marker(
            const std::string & prev_tail,
            const std::string & added_piece,
            std::string       & new_tail) {
        static constexpr size_t MAX_TAIL_BYTES = 64;
        static constexpr const char * MARKERS[] = {
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<|call|>",
            "<|channel|>",
        };

        const size_t prev_len = prev_tail.size();
        std::string combined = prev_tail;
        combined.append(added_piece);

        bool matched = false;
        for (const char * marker : MARKERS) {
            const std::string m(marker);
            size_t search_from = prev_len >= m.size() ? (prev_len - m.size() + 1) : 0;
            const size_t found = combined.find(m, search_from);
            if (found != std::string::npos && found + m.size() > prev_len) {
                matched = true;
                break;
            }
        }

        if (combined.size() > MAX_TAIL_BYTES) {
            new_tail.assign(combined, combined.size() - MAX_TAIL_BYTES, MAX_TAIL_BYTES);
        } else {
            new_tail = std::move(combined);
        }

        return matched;
    }

    // Evaluate generation-time checkpoint policy after decoded tokens reach `cur_n_tokens`.
    server_gen_ckpt_action on_tokens(
            int64_t                        cur_n_tokens,
            const std::string            & added_text,
            const server_gen_ckpt_config & cfg) {
        server_gen_ckpt_action act;
        if (!active || !cfg.enabled() || cur_n_tokens <= gen_start_tokens) {
            return act;
        }

        const int64_t gen_decoded = cur_n_tokens - gen_start_tokens;

        // 1. Periodic generation checkpoint every N generated tokens (handles speculative multi-token jumps)
        if (cfg.interval > 0 && cur_n_tokens >= next_periodic_at) {
            act.save_permanent = true;
            act.is_periodic    = true;
            const int64_t next_bucket = (gen_decoded / cfg.interval) + 1;
            next_periodic_at = gen_start_tokens + next_bucket * cfg.interval;
        }

        // 2. Structural assistant/reasoning/tool boundary checkpoint
        if (cfg.boundaries && !added_text.empty()) {
            std::string next_tail;
            const bool hit = detect_boundary_marker(tail_text, added_text, next_tail);
            tail_text = std::move(next_tail);
            if (hit && (last_boundary_at < 0 || cur_n_tokens >= last_boundary_at + cfg.boundary_min_gap)) {
                act.save_permanent = true;
                act.is_boundary    = true;
                last_boundary_at   = cur_n_tokens;
            }
        }

        // 3. Causal rolling template-stable-end checkpoint every M generated tokens
        if (cfg.tail_margin > 0 && (cur_n_tokens - last_tail_at) >= cfg.tail_margin) {
            act.save_tail_roll = true;
            last_tail_at       = cur_n_tokens;
        }

        return act;
    }

    void record_tail_roll(std::shared_ptr<const common_prompt_checkpoint> ckpt) {
        if (!ckpt) {
            return;
        }
        rolling_tail_prev = std::move(rolling_tail_curr);
        rolling_tail_curr = std::move(ckpt);
    }

    // Promote the best causal template-stable-end checkpoint sitting at least `tail_margin` tokens
    // before `end_n_tokens` (falling back to rolling_tail_prev when rolling_tail_curr is closer to end).
    // Always frees both rolling references so no extra memory is retained post-generation.
    std::shared_ptr<const common_prompt_checkpoint> finalize_template_stable_end(
            int64_t end_n_tokens,
            int32_t tail_margin) {
        std::shared_ptr<const common_prompt_checkpoint> promoted;
        if (tail_margin > 0) {
            if (rolling_tail_curr &&
                rolling_tail_curr->n_tokens > gen_start_tokens &&
                (end_n_tokens - rolling_tail_curr->n_tokens) >= tail_margin) {
                promoted = rolling_tail_curr;
            } else if (rolling_tail_prev &&
                       rolling_tail_prev->n_tokens > gen_start_tokens &&
                       rolling_tail_prev->n_tokens < end_n_tokens) {
                promoted = rolling_tail_prev;
            }
        }
        rolling_tail_prev.reset();
        rolling_tail_curr.reset();
        return promoted;
    }
};
