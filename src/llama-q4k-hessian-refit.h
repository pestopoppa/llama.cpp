#pragma once

#include "ggml-quants.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace q4k_refit_detail {

constexpr int group_size = 32;
constexpr int groups = QK_K / group_size;
static_assert(QK_K == 256 && sizeof(block_q4_K) == 144, "unexpected Q4_K layout");

struct parameters {
    float d, dmin;
    std::array<int, groups> scales, mins;
    std::array<int, QK_K> codes;
};

inline parameters unpack(const block_q4_K & block) {
    parameters p;
    p.d = ggml_fp16_to_fp32(block.d);
    p.dmin = ggml_fp16_to_fp32(block.dmin);
    for (int j = 0; j < groups; ++j) {
        if (j < 4) {
            p.scales[j] = block.scales[j] & 63;
            p.mins[j] = block.scales[j + 4] & 63;
        } else {
            p.scales[j] = (block.scales[j + 4] & 15) | ((block.scales[j - 4] >> 6) << 4);
            p.mins[j] = (block.scales[j + 4] >> 4) | ((block.scales[j] >> 6) << 4);
        }
    }
    for (int i = 0; i < QK_K; i += 64) {
        for (int j = 0; j < group_size; ++j) {
            const uint8_t packed = block.qs[i / 2 + j];
            p.codes[i + j] = packed & 15;
            p.codes[i + j + group_size] = packed >> 4;
        }
    }
    return p;
}

inline block_q4_K pack(const parameters & p) {
    block_q4_K block{};
    block.d = ggml_fp32_to_fp16(p.d);
    block.dmin = ggml_fp32_to_fp16(p.dmin);
    for (int j = 0; j < groups; ++j) {
        const int scale = p.scales[j];
        const int min = p.mins[j];
        if (j < 4) {
            block.scales[j] = scale;
            block.scales[j + 4] = min;
        } else {
            block.scales[j + 4] = (scale & 15) | ((min & 15) << 4);
            block.scales[j - 4] |= (scale >> 4) << 6;
            block.scales[j] |= (min >> 4) << 6;
        }
    }
    for (int i = 0; i < QK_K; i += 64) {
        for (int j = 0; j < group_size; ++j) {
            block.qs[i / 2 + j] = p.codes[i + j] | (p.codes[i + j + group_size] << 4);
        }
    }
    return block;
}

inline int snap(double value, int max) {
    return static_cast<int>(std::round(std::clamp(value, 0.0, double(max))));
}

struct metric {
    const float * gram;
    const float * diagonal;
    double ridge;

    double diag(int i) const {
        return diagonal[i] + ridge;
    }

    double dot(int row, int first, int n, const double * v) const {
        if (!gram) {
            return diag(row) * v[row - first];
        }
        const float * h = gram + row * QK_K + first;
        double sum = 0;
        for (int i = 0; i < n; ++i) {
            sum += h[i] * v[i];
        }
        return sum + ridge * v[row - first];
    }

    void update(double * gradient, int first, int n, int column, double change) const {
        if (!gram) {
            gradient[column - first] -= diag(column) * change;
            return;
        }
        const float * h = gram + column * QK_K + first;
        for (int j = 0; j < n; ++j) {
            gradient[j] -= h[j] * change;
        }
        gradient[column - first] -= ridge * change;
    }
};

// Quadratic terms for a two-variable least squares update.
struct normal_equations {
    double aa = 0, ab = 0, bb = 0, ag = 0, bg = 0;

    std::array<double, 2> step() const {
        const double det = aa * bb - ab * ab;
        if (det > 1e-12 * aa * bb) {
            return { (ag * bb - bg * ab) / det, (bg * aa - ag * ab) / det };
        }
        return { 0, 0 };
    }
};

class block_refit {
public:
    block_refit(const float * weights, const metric & h, const block_q4_K & block) :
        weights(weights), h(h), current(unpack(block)) {}

    block_q4_K run(int passes) {
        for (int i = 0; i < QK_K; ++i) {
            decoded[i] = reconstruct(current, i);
        }
        refresh();
        for (int pass = 0; pass < passes; ++pass) {
            sweep_codes(current, 0, QK_K, decoded.data(), gradient.data());
            for (int group = 0; group < groups; ++group) {
                refit_group(group);
            }
            refit_superblock();
            sweep_codes(current, 0, QK_K, decoded.data(), gradient.data());
        }
        return pack(current);
    }

private:
    const float * weights;
    metric h;
    parameters current;
    std::array<float, QK_K> decoded;
    std::array<double, QK_K> gradient; // H * (weights - decoded)

    static float reconstruct(const parameters & p, int i) {
        const int group = i / group_size;
        const float scale = p.d * p.scales[group];
        const float min = p.dmin * p.mins[group];
        return scale * p.codes[i] - min;
    }

    void refresh() {
        double residual[QK_K];
        for (int i = 0; i < QK_K; ++i) {
            residual[i] = double(weights[i]) - decoded[i];
        }
        for (int i = 0; i < QK_K; ++i) {
            gradient[i] = h.dot(i, 0, QK_K, residual);
        }
    }

    void sweep_codes(parameters & p, int first, int n, float * values, double * g) const {
        for (int j = 0; j < n; ++j) {
            const int i = first + j;
            const double scale = double(p.d) * p.scales[i / group_size];
            const double curvature = h.diag(i);
            if (scale <= 0 || curvature <= 0) {
                continue;
            }
            const int code = snap(p.codes[i] + g[j] / (curvature * scale), 15);
            if (code != p.codes[i]) {
                const int old_code = p.codes[i];
                p.codes[i] = code;
                const float value = reconstruct(p, i);
                const double change = double(value) - values[j];
                if (change * (curvature * change - 2 * g[j]) < 0) {
                    values[j] = value;
                    h.update(g, first, n, i, change);
                } else {
                    p.codes[i] = old_code;
                }
            }
        }
    }

    normal_equations fit(int first, int n, const double * a, const double * b) const {
        normal_equations eq;
        for (int j = 0; j < n; ++j) {
            const int i = first + j;
            const double ha = h.dot(i, first, n, a);
            const double hb = h.dot(i, first, n, b);
            eq.aa += a[j] * ha;
            eq.ab += a[j] * hb;
            eq.bb += b[j] * hb;
            eq.ag += a[j] * gradient[i];
            eq.bg += b[j] * gradient[i];
        }
        return eq;
    }

    template<int n>
    double try_candidate(parameters & candidate, int first, std::array<float, n> & values) const {
        double change[n], g[n];
        for (int j = 0; j < n; ++j) {
            const int i = first + j;
            const int group = i / group_size;
            const double scale = double(candidate.d) * candidate.scales[group];
            const double min = double(candidate.dmin) * candidate.mins[group];
            if (scale > 0) {
                candidate.codes[i] = snap((decoded[i] + min) / scale, 15);
            }
            values[j] = reconstruct(candidate, i);
            change[j] = double(values[j]) - decoded[i];
        }
        for (int j = 0; j < n; ++j) {
            g[j] = gradient[first + j] - h.dot(first + j, first, n, change);
        }
        sweep_codes(candidate, first, n, values.data(), g);

        // The objective change is -delta_decoded^T * (old_gradient + new_gradient).
        double delta = 0;
        for (int j = 0; j < n; ++j) {
            delta -= (double(values[j]) - decoded[first + j]) * (gradient[first + j] + g[j]);
        }
        return delta;
    }

    void refit_group(int group) {
        const int first = group * group_size;
        double a[group_size], b[group_size];
        for (int j = 0; j < group_size; ++j) {
            a[j] = double(current.d) * current.codes[first + j];
            b[j] = -current.dmin;
        }
        const auto step = fit(first, group_size, a, b).step();

        std::array<int, 5 * 5 + 3 * 3> candidates;
        auto end = candidates.begin();
        const auto add_neighborhood = [&](int scale, int min, int radius) {
            for (int s = std::max(0, scale - radius); s <= std::min(63, scale + radius); ++s) {
                for (int m = std::max(0, min - radius); m <= std::min(63, min + radius); ++m) {
                    *end++ = s * 64 + m;
                }
            }
        };
        add_neighborhood(current.scales[group], current.mins[group], 2);
        add_neighborhood(snap(current.scales[group] + step[0], 63), snap(current.mins[group] + step[1], 63), 1);
        std::sort(candidates.begin(), end);
        end = std::unique(candidates.begin(), end);

        double best_delta = 0;
        parameters best = current;
        std::array<float, group_size> best_values;
        for (auto it = candidates.begin(); it != end; ++it) {
            parameters candidate = current;
            candidate.scales[group] = *it / 64;
            candidate.mins[group] = *it % 64;
            std::array<float, group_size> values;
            const double delta = try_candidate<group_size>(candidate, first, values);
            if (delta < best_delta) {
                best_delta = delta;
                best = candidate;
                best_values = values;
            }
        }
        if (best_delta < 0) {
            current = best;
            for (int j = 0; j < group_size; ++j) {
                const int i = first + j;
                h.update(gradient.data(), 0, QK_K, i, double(best_values[j]) - decoded[i]);
                decoded[i] = best_values[j];
            }
        }
    }

    void refit_superblock() {
        double a[QK_K], b[QK_K];
        for (int i = 0; i < QK_K; ++i) {
            a[i] = current.scales[i / group_size] * current.codes[i];
            b[i] = -current.mins[i / group_size];
        }
        const auto step = fit(0, QK_K, a, b).step();
        double best_delta = 0;
        parameters best = current;
        auto best_values = decoded;
        const auto try_scale = [&](double d, double dmin) {
            parameters candidate = current;
            candidate.d = ggml_fp16_to_fp32(ggml_fp32_to_fp16(std::clamp(d, 0.0, 65504.0)));
            candidate.dmin = ggml_fp16_to_fp32(ggml_fp32_to_fp16(std::clamp(dmin, 0.0, 65504.0)));
            if (candidate.d == current.d && candidate.dmin == current.dmin) {
                return;
            }
            for (int j = 0; j < groups; ++j) {
                if (candidate.d > 0) {
                    candidate.scales[j] = snap(double(current.d) * current.scales[j] / candidate.d, 63);
                }
                if (candidate.dmin > 0) {
                    candidate.mins[j] = snap(double(current.dmin) * current.mins[j] / candidate.dmin, 63);
                }
            }
            std::array<float, QK_K> values;
            const double delta = try_candidate<QK_K>(candidate, 0, values);
            if (delta < best_delta) {
                best_delta = delta;
                best = candidate;
                best_values = values;
            }
        };

        try_scale(current.d + step[0], current.dmin + step[1]);
        for (double factor : { 0.9, 0.97, 1.03, 1.1 }) {
            try_scale(current.d * factor, current.dmin);
            try_scale(current.d, current.dmin * factor);
        }
        if (best_delta < 0) {
            current = best;
            decoded = best_values;
            refresh();
        }
    }
};

inline void refit_block(const float * weights, const float * diagonal, const float * gram,
        double ridge, block_q4_K & block, int passes) {
    quantize_q4_K(weights, &block, 1, QK_K, diagonal);
    if (passes > 0 && diagonal && (block.d || block.dmin)) {
        block = block_refit(weights, { gram, diagonal, ridge }, block).run(passes);
    }
}

} // namespace q4k_refit_detail

// H_blocks holds K / 256 finite, symmetric row-major 256 x 256 activation Grams X^T X / N.
// The ridge is added here. The output is seeded with the stock diagonal-weighted quantizer.
inline void refit_row_q4_K_hessian(const float * W_row, const float * H_blocks, int64_t K, block_q4_K * blocks,
        float lambda = 0.25f, int n_passes = 3) {
    GGML_ASSERT(K >= 0 && K % QK_K == 0);
    GGML_ASSERT(std::isfinite(lambda) && lambda >= 0);
    for (int64_t b = 0; b < K / QK_K; ++b) {
        const float * gram = H_blocks + b * QK_K * QK_K;
        float diagonal[QK_K];
        double sum = 0;
        for (int i = 0; i < QK_K; ++i) {
            diagonal[i] = gram[i * QK_K + i];
            sum += diagonal[i];
        }
        q4k_refit_detail::refit_block(W_row + b * QK_K, sum > 0 ? diagonal : nullptr, gram,
                lambda * (sum / QK_K), blocks[b], n_passes);
    }
}

// imatrix holds K nonnegative activation second moments. A null pointer uses stock Q4_K.
inline void refit_row_q4_K_imatrix(const float * W_row, const float * imatrix, int64_t K, block_q4_K * blocks,
        int n_passes = 3) {
    GGML_ASSERT(K >= 0 && K % QK_K == 0);
    for (int64_t b = 0; b < K / QK_K; ++b) {
        const float * diagonal = imatrix ? imatrix + b * QK_K : nullptr;
        if (diagonal && std::none_of(diagonal, diagonal + QK_K, [](float v) { return v > 0; })) {
            diagonal = nullptr;
        }
        q4k_refit_detail::refit_block(W_row + b * QK_K, diagonal, nullptr, 0, blocks[b], n_passes);
    }
}
