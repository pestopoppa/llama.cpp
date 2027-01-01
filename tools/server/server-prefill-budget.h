#pragma once

#include <algorithm>
#include <cstdint>

struct server_prefill_budget_state {
    static constexpr int32_t PREFILL_BUDGET_MIN = 64;

    double pb_ms_per_tok = 0.0;
    double pb_decode_ms  = 0.0;
    uint64_t pb_n_iter   = 0;

    // Zero means no cap beyond n_batch.
    int32_t compute_budget(int32_t n_batch, int32_t n_generating, int32_t fixed_budget, int32_t target_ms) const {
        if (n_generating == 0) {
            return 0;
        }
        int32_t budget = fixed_budget > 0 ? std::min(n_batch, fixed_budget) : n_batch;
        if (target_ms > 0 && pb_ms_per_tok > 0.0) {
            const double rem_ms = std::max(0.0, target_ms - pb_decode_ms);
            const int32_t adaptive = (int32_t) std::min<double>(rem_ms / pb_ms_per_tok, n_batch);
            budget = std::min(budget, std::max(PREFILL_BUDGET_MIN, adaptive));
        }
        return budget < n_batch ? budget : 0;
    }

    void on_iter(double t_ms, int32_t n_decode_rows, int32_t n_generating, int32_t n_prompt) {
        if (n_prompt == 0 && n_generating > 0 && n_decode_rows > 0) {
            pb_decode_ms = pb_decode_ms > 0.0 ? 0.75 * pb_decode_ms + 0.25 * t_ms : t_ms;
        }
        if (n_prompt <= 0) {
            return;
        }
        ++pb_n_iter;
        if (n_prompt < PREFILL_BUDGET_MIN) {
            return;
        }
        double prompt_ms = t_ms;
        if (n_generating > 0) {
            if (pb_decode_ms == 0.0 && pb_ms_per_tok > 0.0) {
                return;
            }
            prompt_ms -= pb_decode_ms;
            if (prompt_ms <= 0.05 * t_ms) {
                return;
            }
        }
        const double cost = prompt_ms / n_prompt;
        pb_ms_per_tok = pb_ms_per_tok > 0.0 ? 0.5 * pb_ms_per_tok + 0.5 * cost : cost;
    }
};
