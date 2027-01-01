#pragma once

#include <algorithm>
#include <array>

namespace common_tundra {
using probabilities = std::array<double, 7>;

struct Est {
    probabilities p;
    double alpha;
    int prev = -1;

    Est(double prior = 0.6, double alpha = 0.15) : alpha(alpha) {
        p.fill(prior);
    }

    void update(int k, int acc) {
        for (int j = 0; j < k && j <= acc && j < (int) p.size(); ++j) {
            p[j] += alpha * ((acc > j ? 1.0 : 0.0) - p[j]);
        }
    }
};

inline double verify_ms(int k) { return 26.52 + 2.8 * k; }
inline double draft_ms(int k)  { return k == 0 ? 0.0 : 3.0 + 0.15 * k; }

inline double expected_tokens(const probabilities & p, int k) {
    double expected = 1.0;
    double chain = 1.0;
    for (int j = 0; j < k; ++j) {
        chain *= p[j];
        expected += chain;
    }
    return expected;
}

inline int tundra_width(const probabilities & p, int prev = -1, double transition_ms = 6.0, int max_w = 7) {
    int best = 0;
    double best_value = -1.0;
    for (int k = 0; k <= std::min(max_w, (int) p.size()); ++k) {
        const double penalty = prev >= 0 && k != prev ? transition_ms : 0.0;
        const double value = expected_tokens(p, k) / (draft_ms(k) + verify_ms(k) + penalty);
        if (value > best_value + 1e-12) {
            best = k;
            best_value = value;
        }
    }
    return best;
}
} // namespace common_tundra
