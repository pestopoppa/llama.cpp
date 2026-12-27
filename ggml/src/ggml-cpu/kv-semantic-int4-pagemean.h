#pragma once

#include "ggml-lever-registry.h"
#include "ggml-quants.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace ggml_semantic_int4 {

constexpr int dimension = 256;
constexpr int page_size = 16;
constexpr int group_size = 64;
using vector = std::array<float, dimension>;

struct grp4_int4 {
    ggml_fp16_t scales[dimension / group_size];
    uint8_t qs[dimension / 2];
};

struct q4_0_pagemean {
    block_q4_0 blocks[dimension / QK4_0];
};

template<class Row>
struct page_payload {
    ggml_bf16_t mean[dimension];
    Row rows[page_size];
};

static_assert(sizeof(page_payload<grp4_int4>) == 168 * page_size);
static_assert(sizeof(page_payload<q4_0_pagemean>) == 176 * page_size);

inline bool enabled() {
    return ggml_lever_enabled(GGML_LEVER_ENV_GGML_KV_SEMANTIC_INT4_PAGEMEAN);
}

inline vector wht(vector x) {
    for (int stride = 1; stride < dimension; stride *= 2) {
        for (int i = 0; i < dimension; i += 2 * stride) {
            for (int j = i; j < i + stride; ++j) {
                const float a = x[j];
                const float b = x[j + stride];
                x[j] = a + b;
                x[j + stride] = a - b;
            }
        }
    }
    for (float & v : x) {
        v *= 1.0f / 16.0f;
    }
    return x;
}

inline void quantize(const vector & x, grp4_int4 & row) {
    for (int start = 0; start < dimension; start += group_size) {
        float amax = 0;
        for (int i = start; i < start + group_size; ++i) {
            amax = std::max(amax, std::abs(x[i]));
        }
        const float scale = amax / 7.0f;
        row.scales[start / group_size] = ggml_fp32_to_fp16(scale);
        for (int i = start; i < start + group_size; i += 2) {
            const int lo = scale ? static_cast<int>(std::round(x[i] / scale)) : 0;
            const int hi = scale ? static_cast<int>(std::round(x[i + 1] / scale)) : 0;
            row.qs[i / 2] = static_cast<uint8_t>((lo + 8) | ((hi + 8) << 4));
        }
    }
}

inline void quantize(const vector & x, q4_0_pagemean & row) {
    quantize_row_q4_0_ref(x.data(), row.blocks, dimension);
}

inline float residual(const grp4_int4 & row, int i) {
    const int code = (row.qs[i / 2] >> (4 * (i % 2))) & 15;
    return (code - 8) * ggml_fp16_to_fp32(row.scales[i / group_size]);
}

inline float residual(const q4_0_pagemean & row, int i) {
    const auto & block = row.blocks[i / QK4_0];
    const int j = i % QK4_0;
    const int code = (block.qs[j % (QK4_0 / 2)] >> (4 * (j / (QK4_0 / 2)))) & 15;
    return (code - 8) * ggml_fp16_to_fp32(block.d);
}

template<class Row>
inline vector reconstruct(const page_payload<Row> & page, int slot, bool rotate = false) {
    vector x;
    for (int i = 0; i < dimension; ++i) {
        x[i] = ggml_bf16_to_fp32(page.mean[i]) + residual(page.rows[slot], i);
    }
    return rotate ? wht(x) : x;
}

// Queries are in the same basis as the payload. Apply wht() once for rotated pages.
template<class Row>
inline double mean_dot(const vector & q, const page_payload<Row> & page) {
    double sum = 0;
    for (int i = 0; i < dimension; ++i) {
        sum += static_cast<double>(q[i]) * ggml_bf16_to_fp32(page.mean[i]);
    }
    return sum;
}

template<class Row>
inline double factored_dot(const vector & q, const Row & row, double page_dot) {
    double sum = 0;
    for (int i = 0; i < dimension; ++i) {
        sum += static_cast<double>(q[i]) * residual(row, i);
    }
    return page_dot + sum;
}

// Token indices and sizes are host-side metadata, outside the payload byte budget.
template<class Row>
struct encoded_page {
    page_payload<Row> payload{};
    std::array<size_t, page_size> tokens{};
    int size = 0;
};

template<class Row>
inline std::vector<encoded_page<Row>> encode_prefix(const vector * input, size_t prefix_size,
                                                   bool rotate = false, bool semantic = true) {
    struct open_page {
        vector sum{};
        std::array<size_t, page_size> tokens{};
        int size = 0;
    };
    constexpr size_t max_open = 8;
    std::vector<open_page> open;
    std::vector<encoded_page<Row>> result;

    const auto seal = [&](const open_page & source) {
        auto & page = result.emplace_back();
        page.tokens = source.tokens;
        page.size = source.size;
        vector mean;
        for (int i = 0; i < dimension; ++i) {
            page.payload.mean[i] = ggml_fp32_to_bf16(source.sum[i] / source.size);
            mean[i] = ggml_bf16_to_fp32(page.payload.mean[i]);
        }
        for (int slot = 0; slot < source.size; ++slot) {
            const vector & row = input[source.tokens[slot]];
            vector delta = rotate ? wht(row) : row;
            for (int i = 0; i < dimension; ++i) {
                delta[i] -= mean[i];
            }
            quantize(delta, page.payload.rows[slot]);
        }
    };

    // Full pages never change. Partial pages in this snapshot belong to this prefix only.
    for (size_t t = 0; t < prefix_size; ++t) {
        const vector x = rotate ? wht(input[t]) : input[t];
        size_t best = 0;
        if (semantic && !open.empty()) {
            double x_norm = 0;
            for (float value : x) {
                x_norm += static_cast<double>(value) * value;
            }
            double best_score = -2;
            for (size_t p = 0; p < open.size(); ++p) {
                double xy = 0;
                double norm = 0;
                for (int i = 0; i < dimension; ++i) {
                    const double v = open[p].sum[i];
                    xy += x[i] * v;
                    norm += v * v;
                }
                const double score = x_norm && norm ? xy / std::sqrt(x_norm * norm) : 0;
                if (score > best_score) {
                    best_score = score;
                    best = p;
                }
            }
            if (best_score < 0.8 && open.size() < max_open) {
                best = open.size();
            }
        }
        if (best == open.size()) {
            open.emplace_back();
        }
        auto & page = open[best];
        page.tokens[page.size++] = t;
        for (int i = 0; i < dimension; ++i) {
            page.sum[i] += x[i];
        }
        if (page.size == page_size) {
            seal(page);
            open.erase(open.begin() + best);
        }
    }
    for (const auto & page : open) {
        seal(page);
    }
    return result;
}

} // namespace ggml_semantic_int4
