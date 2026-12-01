#pragma once
// SPEC-PIT.1: per-token masses for a randomized probability integral transform (PIT).
//
// For a sampled token x with post-chain probability p_x, the PIT value
//   u = less + U * tie,   U ~ Uniform(0,1)
// is Uniform(0,1) exactly when x was drawn from the post-chain distribution. "less" is the mass of
// candidates strictly less probable than x, "tie" the mass of candidates with exactly p_x (x included).
// Both are normalised by the total candidate mass, so the result does not depend on whether the
// sampler left the candidate array normalised. Computed over the FULL post-chain candidate array, not
// just the top n_probs, so it stays exact when the support (top_p = 1, top_k = 0) is the whole vocab.
//
// Accumulated and returned in full IEEE-754 float64 precision (with separate Neumaier-compensated
// buckets for p < px, p == px, and p > px so tiny tail masses are never swamped by head mass), and
// strictly bounded so 0.0 <= less <= 1.0, 0.0 <= tie <= 1.0, and less + tie <= 1.0.
//
// Returns false (and leaves the outputs at -1.0) when x is not among the candidates, has non-positive
// or non-finite probability, or when any positive candidate probability is non-finite -- which can
// only happen if the sampled token is outside the target support or the distribution is malformed.

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace server_pit_detail {

static inline void neumaier_add(double & sum, double & comp, double x) {
    const double t = sum + x;
    if (std::fabs(sum) >= std::fabs(x)) {
        comp += (sum - t) + x;
    } else {
        comp += (x - t) + sum;
    }
    sum = t;
}

} // namespace server_pit_detail

static inline bool server_pit_masses(const llama_token_data * cands, size_t n, llama_token tok, double & less, double & tie) {
    less = -1.0;
    tie  = -1.0;
    if (cands == nullptr || n == 0) {
        return false;
    }

    double px = -1.0;
    for (size_t i = 0; i < n; ++i) {
        if (cands[i].id == tok) {
            px = (double) cands[i].p;
            break;
        }
    }
    if (!(px > 0.0) || !std::isfinite(px)) {
        return false;
    }

    double l_sum = 0.0, l_comp = 0.0;
    double t_sum = 0.0, t_comp = 0.0;
    double g_sum = 0.0, g_comp = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double p = (double) cands[i].p;
        if (!(p > 0.0)) {
            continue;
        }
        if (!std::isfinite(p)) {
            return false;
        }
        if (p < px) {
            server_pit_detail::neumaier_add(l_sum, l_comp, p);
        } else if (p == px) {
            server_pit_detail::neumaier_add(t_sum, t_comp, p);
        } else {
            server_pit_detail::neumaier_add(g_sum, g_comp, p);
        }
    }

    const double l = l_sum + l_comp;
    const double t = t_sum + t_comp;
    const double g = g_sum + g_comp;
    double tot_sum = 0.0, tot_comp = 0.0;
    server_pit_detail::neumaier_add(tot_sum, tot_comp, g);
    server_pit_detail::neumaier_add(tot_sum, tot_comp, l);
    server_pit_detail::neumaier_add(tot_sum, tot_comp, t);
    const double total = tot_sum + tot_comp;
    if (!(total > 0.0) || !std::isfinite(total)) {
        return false;
    }

    double lv = l / total;
    double tv = t / total;
    if (!std::isfinite(lv) || !std::isfinite(tv)) {
        return false;
    }
    lv = std::clamp(lv, 0.0, 1.0);
    tv = std::clamp(tv, 0.0, 1.0);
    if (lv + tv > 1.0) {
        tv = std::max(0.0, 1.0 - lv);
        if (lv + tv > 1.0) {
            tv = std::nextafter(tv, 0.0);
        }
    }

    less = lv;
    tie  = tv;
    return true;
}
