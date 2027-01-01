#pragma once

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

inline bool ggml_hip_fattn_wavefit_enabled() {
    const char * value = std::getenv("GGML_HIP_FATTN_WAVEFIT");
    return value && value[0] == '1' && value[1] == '\0';
}

inline bool ggml_hip_fattn_wavefit_inplace_enabled() {
    const char * value = std::getenv("GGML_HIP_FATTN_WAVEFIT_INPLACE");
    return ggml_hip_fattn_wavefit_enabled() && value && value[0] == '1' && value[1] == '\0';
}

struct ggml_hip_wavefit_params {
    double t_fix_us           = 3.5;
    double t_tile_us          = 0.22;
    double t_red_base_us      = 1.8;
    double t_red_per_split_us = 0.14;
    double tie_pct            = 1.5;

    static ggml_hip_wavefit_params from_env() {
        ggml_hip_wavefit_params p;
        auto read = [](const char * name, double & field) {
            const char * value = std::getenv(name);
            if (value) {
                char * end;
                const double x = std::strtod(value, &end);
                if (end != value && !*end && std::isfinite(x) && x >= 0) {
                    field = x;
                }
            }
        };
        read("GGML_HIP_WAVEFIT_T_FIX",       p.t_fix_us);
        read("GGML_HIP_WAVEFIT_T_TILE",      p.t_tile_us);
        read("GGML_HIP_WAVEFIT_T_RED_BASE",  p.t_red_base_us);
        read("GGML_HIP_WAVEFIT_T_RED_SPLIT", p.t_red_per_split_us);
        read("GGML_HIP_WAVEFIT_TIE_PCT",     p.tie_pct);
        return p;
    }
};

struct ggml_hip_wavefit_plan {
    std::vector<int> seq_splits;
    int p_max              = 0;
    int chosen_wave_budget = 1;
    int total_ctas         = 0;
    int rounded_waves      = 0;
    double est_us          = 0.0;
};

inline ggml_hip_wavefit_plan ggml_hip_wavefit_plan_mixed(
        const std::vector<int> & seq_ntiles_kv, int ntiles_per_seq, int max_blocks_per_sm, int nsm,
        const ggml_hip_wavefit_params & params) {
    if (seq_ntiles_kv.empty()) {
        return {};
    }

    const int longest = std::max(1, *std::max_element(seq_ntiles_kv.begin(), seq_ntiles_kv.end()));
    const int64_t wave = int64_t(std::max(1, nsm))*std::max(1, max_blocks_per_sm);
    const int tiles = std::max(1, ntiles_per_seq);
    auto ceil_div = [](int64_t n, int64_t d) { return 1 + (n - 1)/d; };

    // Keep only the caps during scoring, then materialize the selected split vector once.
    struct candidate {
        int budget, p, max_s;
        bool uniform;
        int64_t ctas, waves;
        double us;
    };
    constexpr int budgets[] = {1, 2, 3, 4, 6, 8};
    candidate candidates[2*sizeof(budgets)/sizeof(budgets[0])];
    int count = 0;
    double best_us = HUGE_VAL;
    for (int k : budgets) {
        const int64_t capacity = std::min<int64_t>(wave, INT64_MAX/k)*k/tiles;
        for (bool uniform : {false, true}) {
            auto splits = [&](int cap) {
                int64_t sum = 0;
                for (int length : seq_ntiles_kv) {
                    length = std::max(1, length);
                    sum += uniform ? std::min(length, cap) : ceil_div(length, cap);
                }
                return sum;
            };

            // Find the smallest feasible tile cap or the largest feasible uniform split count.
            // If one split per sequence exceeds capacity, both searches yield one split.
            int lo = 1, hi = longest;
            while (lo < hi) {
                const int mid = lo + (hi - lo + int(uniform))/2;
                if (uniform) {
                    if (splits(mid) <= capacity) {
                        lo = mid;
                    } else {
                        hi = mid - 1;
                    }
                } else if (splits(mid) <= capacity) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            const int p = uniform ? int(ceil_div(longest, lo)) : lo;
            const int max_s = uniform ? lo : int(ceil_div(longest, p));
            const int64_t ctas = splits(lo)*tiles;
            const int64_t waves = ceil_div(ctas, wave);
            const double us = params.t_fix_us + waves*(p*params.t_tile_us) +
                (max_s > 1 ? params.t_red_base_us + max_s*params.t_red_per_split_us : 0.0);
            candidates[count++] = {k, p, max_s, uniform, ctas, waves, us};
            best_us = std::min(best_us, us);
        }
    }

    const double limit = best_us*(1.0 + std::max(0.0, params.tie_pct)/100.0);
    const candidate * best = nullptr;
    for (const candidate & c : candidates) {
        if (c.us > limit) {
            continue;
        }
        if (!best || c.ctas < best->ctas || (c.ctas == best->ctas &&
                (c.us < best->us || (c.us == best->us && c.max_s < best->max_s)))) {
            best = &c;
        }
    }

    ggml_hip_wavefit_plan plan;
    plan.p_max              = best->p;
    plan.chosen_wave_budget = best->budget;
    plan.total_ctas         = int(std::min<int64_t>(INT_MAX, best->ctas));
    plan.rounded_waves      = int(std::min<int64_t>(INT_MAX, best->waves));
    plan.est_us             = best->us;
    plan.seq_splits.reserve(seq_ntiles_kv.size());
    for (int length : seq_ntiles_kv) {
        length = std::max(1, length);
        plan.seq_splits.push_back(best->uniform ? std::min(length, best->max_s) : int(ceil_div(length, best->p)));
    }
    return plan;
}

inline int ggml_hip_wavefit_parallel_blocks(int ntiles_dst, int ntiles_KV, int max_blocks_per_sm, int nsm,
                                            const ggml_hip_wavefit_params & params) {
    return ggml_hip_wavefit_plan_mixed({ntiles_KV}, ntiles_dst, max_blocks_per_sm, nsm, params).seq_splits.front();
}
