#pragma once

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace llama_hidraft {

struct config {
    static constexpr int block = 8;
    bool enabled = false;
    int budget = 2048;
    int recent = 512;
    int page = 64;

    bool valid() const {
        return budget > 0 && recent >= 0 && recent <= budget && page > 0;
    }
};

inline int env_int(const char * value, int fallback) {
    if (!value) {
        return fallback;
    }
    const char * end = value + std::strlen(value);
    int parsed;
    const auto result = std::from_chars(value, end, parsed);
    return result.ec == std::errc{} && result.ptr == end ? parsed : fallback;
}

inline config config_from_env() {
    config cfg;
    cfg.enabled = env_int(std::getenv("LLAMA_HIDRAFT_ENABLE"), 0) != 0;
    if (cfg.enabled) {
        cfg.budget = env_int(std::getenv("LLAMA_HIDRAFT_BUDGET"), cfg.budget);
        cfg.recent = env_int(std::getenv("LLAMA_HIDRAFT_RECENT"), cfg.recent);
        cfg.page = env_int(std::getenv("LLAMA_HIDRAFT_PAGE"), cfg.page);
    }
    return cfg.valid() ? cfg : config{};
}

// Match NumPy's contiguous float64 pairwise sum used by page_mask.
inline double page_sum(const double * scores, int count) {
    if (count < 8) {
        double sum = -0.0;
        for (int i = 0; i < count; ++i) {
            sum += scores[i];
        }
        return sum;
    }
    if (count > 128) {
        const int half = (count / 2) / 8 * 8;
        return page_sum(scores, half) + page_sum(scores + half, count - half);
    }
    double sums[8];
    std::copy_n(scores, 8, sums);
    const int aligned = count / 8 * 8;
    for (int i = 8; i < aligned; i += 8) {
        for (int j = 0; j < 8; ++j) {
            sums[j] += scores[i + j];
        }
    }
    double sum = ((sums[0] + sums[1]) + (sums[2] + sums[3])) +
                ((sums[4] + sums[5]) + (sums[6] + sums[7]));
    for (int i = aligned; i < count; ++i) {
        sum += scores[i];
    }
    return sum;
}

// The index is the compact slot ID and the value is its original causal position.
inline std::vector<int> select_slots(const double * scores, int t0, const config & cfg = {}) {
    if (!cfg.valid() || t0 < 0) {
        throw std::invalid_argument("invalid HiDraft selection geometry");
    }

    std::vector<int> slots;
    slots.reserve(std::min(t0, cfg.budget));
    int start = 0;
    if (t0 > cfg.budget) {
        const int n_pages = (cfg.budget - cfg.recent) / cfg.page;
        start = t0 - (cfg.budget - n_pages * cfg.page);
        if (n_pages > 0) {
            struct candidate {
                int id;
                double score;
            };
            std::vector<candidate> pages;
            pages.reserve(start / cfg.page);
            for (int id = 0; id < start / cfg.page; ++id) {
                pages.push_back({id, page_sum(scores + id * cfg.page, cfg.page)});
            }
            std::partial_sort(pages.begin(), pages.begin() + n_pages, pages.end(),
                    [](const candidate & a, const candidate & b) {
                        if (std::isnan(a.score) != std::isnan(b.score)) {
                            return !std::isnan(a.score);
                        }
                        if (a.score > b.score) {
                            return true;
                        }
                        if (a.score < b.score) {
                            return false;
                        }
                        return a.id < b.id;
                    });
            pages.resize(n_pages);
            std::sort(pages.begin(), pages.end(), [](const candidate & a, const candidate & b) {
                return a.id < b.id;
            });
            for (const auto & page : pages) {
                for (int pos = page.id * cfg.page; pos < (page.id + 1) * cfg.page; ++pos) {
                    slots.push_back(pos);
                }
            }
        }
    }
    for (int pos = start; pos < t0; ++pos) {
        slots.push_back(pos);
    }
    return slots;
}

} // namespace llama_hidraft
