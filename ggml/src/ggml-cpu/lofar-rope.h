// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace lofar {

struct layout {
    int d, rot, window, sinks, pairs;
    bool neox;

    layout(int d, int rot, int window, int sinks = 128, float keep = 0.45f, bool neox = true) :
        d(d), rot(rot), window(window), sinks(sinks), neox(neox) {
        if (rot <= 0 || rot > d || rot % 2 || window < 0 || sinks < 0 || !(keep > 0 && keep <= 1)) {
            throw std::invalid_argument("invalid LoFaR layout");
        }
        pairs = std::max(1, int(std::round(keep * (rot / 2))));
    }

    int width() const { return 2*pairs + d - rot; }

    int far_count(int m) const {
        return window > 0 ? std::max(0, m - std::min(m, sinks) - window) : 0;
    }

    bool far(int j, int m) const { return j >= sinks && j - sinks < far_count(m); }

    // Pack the lowest frequencies in complete pairs, followed by the non-rotary tail.
    void pack(const float * x, float * dst) const {
        if (neox) {
            std::copy_n(x + rot/2 - pairs, pairs, dst);
            std::copy_n(x + rot - pairs, pairs, dst + pairs);
        } else {
            std::copy_n(x + rot - 2*pairs, 2*pairs, dst);
        }
        std::copy_n(x + rot, d - rot, dst + 2*pairs);
    }

    // Per head and layer, also the payload read by one dense decode step.
    struct bytes { uint64_t full, narrow; };

    bytes traffic(int m, uint64_t key_bytes, uint64_t value_bytes) const {
        const uint64_t full = (key_bytes + value_bytes)*d*m;
        return {full, full - key_bytes*(d - width())*far_count(m)};
    }
};

// Exact rows come directly from the model's RoPE op. Far rows use pre-RoPE keys.
struct keys {
    layout spec;
    int m;
    std::vector<float> exact, narrow;

    keys(layout spec, int m) : spec(spec), m(m) {
        if (m <= 0) {
            throw std::invalid_argument("empty LoFaR context");
        }
        const int n = spec.far_count(m);
        exact.resize(size_t(m - n)*spec.d);
        narrow.resize(size_t(n)*spec.width());
    }

    void store(int j, const float * raw, const float * rotated) {
        if (spec.far(j, m)) {
            spec.pack(raw, narrow.data() + size_t(j - spec.sinks)*spec.width());
        } else {
            const int row = j < spec.sinks ? j : j - spec.far_count(m);
            std::copy_n(rotated, spec.d, exact.data() + size_t(row)*spec.d);
        }
    }
};

inline double calibration(int m, int native, double c) {
    if (native <= 1) {
        throw std::invalid_argument("invalid LoFaR native length");
    }
    return 1 + c*std::max(0.0, std::log(double(m))/std::log(double(native)) - 1);
}

template<bool simd>
inline float dot(const float * a, const float * b, int n) {
    int i = 0;
    float sum = 0;
#if defined(__AVX512F__)
    if (simd) {
        __m512 acc = _mm512_setzero_ps();
        for (; i + 16 <= n; i += 16) {
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
        }
        sum = _mm512_reduce_add_ps(acc);
    }
#endif
    for (; i < n; ++i) {
        sum += a[i]*b[i];
    }
    return sum;
}

struct pass {
    double peak = -std::numeric_limits<double>::infinity();
    double mass = 0;
    std::vector<float> sum;

    explicit pass(int d) : sum(d) {}

    template<bool simd>
    void add(double score, const float * v) {
        const double next = std::max(peak, score);
        const double rescale = std::exp(peak - next);
        const double weight = std::exp(score - next);
        mass = mass*rescale + weight;
        peak = next;
        size_t i = 0;
#if defined(__AVX512F__)
        if (simd) {
            const __m512 a = _mm512_set1_ps(float(rescale));
            const __m512 b = _mm512_set1_ps(float(weight));
            for (; i + 16 <= sum.size(); i += 16) {
                const __m512 old = _mm512_mul_ps(a, _mm512_loadu_ps(sum.data() + i));
                _mm512_storeu_ps(sum.data() + i, _mm512_fmadd_ps(b, _mm512_loadu_ps(v + i), old));
            }
        }
#endif
        for (; i < sum.size(); ++i) {
            sum[i] = sum[i]*float(rescale) + v[i]*float(weight);
        }
    }

    double lse() const { return peak + std::log(mass); }
};

struct result {
    std::vector<float> output;
    double lse, sink_max, far_max;

    double sink_gap() const { return sink_max - far_max; }
};

// rotate(q, position, dst) uses the same RoPE parameters as the exact keys.
// Values remain full width in chronological order. With no sinks use a zero pivot.
template<bool simd = true, class Rotate>
result attention(const keys & k, const float * q, const float * values, Rotate rotate,
                 int native, double c = 0.5, double delta = 0) {
    const layout & s = k.spec;
    const int n = s.far_count(k.m);
    const double scale = 1/std::sqrt(double(s.d));
    std::vector<float> query(s.d);
    rotate(q, k.m - 1, query.data());
    pass exact(s.d), far(s.d);
    double pivot = 0;
    for (int i = 0; i < k.m - n; ++i) {
        const int j = i < s.sinks ? i : i + n;
        const double score = scale*dot<simd>(query.data(), k.exact.data() + size_t(i)*s.d, s.d);
        exact.add<simd>(score, values + size_t(j)*s.d);
        if (i < s.sinks) {
            pivot = exact.peak;
        }
    }
    double lse = exact.lse();
    double far_weight = 0;
    if (n) {
        const double lambda = calibration(k.m, native, c);
        rotate(q, s.window, query.data());
        std::vector<float> low(s.width());
        s.pack(query.data(), low.data());
        for (float & x : low) {
            x *= float(lambda);
        }
        for (int i = 0; i < n; ++i) {
            const double score = scale*dot<simd>(low.data(), k.narrow.data() + size_t(i)*s.width(), s.width());
            far.add<simd>(score, values + size_t(i + s.sinks)*s.d);
        }
        const double shift = (1 - lambda)*pivot + delta;
        const double other = far.lse() + shift;
        far.peak += shift;
        lse = std::max(lse, other) + std::log1p(std::exp(-std::abs(lse - other)));
        far_weight = std::exp(other - lse)/far.mass;
    }
    const double exact_weight = std::exp(exact.lse() - lse)/exact.mass;
    for (int i = 0; i < s.d; ++i) {
        exact.sum[i] = float(exact_weight*exact.sum[i] + far_weight*far.sum[i]);
    }
    return {std::move(exact.sum), lse, pivot, far.peak};
}

} // namespace lofar
