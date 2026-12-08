#define W39_CPU_EMULATE
#include "ggml-cuda/mmvq-q4-moe-w39.cuh"
#include "ggml-cuda/mmid-compact-plan.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <map>
#include <vector>

static std::mt19937 rng(39);
static double max_dot = 0, max_glu = 0, max_down = 0;
static size_t checks = 0;

static ggml_half half(float x) {
    _Float16 f = (_Float16) x;
    ggml_half h;
    memcpy(&h, &f, sizeof(h));
    return h;
}

template <ggml_type type> struct traits;
template <> struct traits<GGML_TYPE_Q4_K> {
    using block = block_q4_K;
    static void dequant(const block * w, float * x, int K) { dequantize_row_q4_K(w, x, K); }
};
template <> struct traits<GGML_TYPE_Q5_K> {
    using block = block_q5_K;
    static void dequant(const block * w, float * x, int K) { dequantize_row_q5_K(w, x, K); }
};
template <> struct traits<GGML_TYPE_IQ4_XS> {
    using block = block_iq4_xs;
    static void dequant(const block * w, float * x, int K) { dequantize_row_iq4_xs(w, x, K); }
};

template <ggml_type type>
static std::vector<typename traits<type>::block> weights(int K, int pattern) {
    using B = typename traits<type>::block;
    std::vector<B> w(K / 256);
    for (auto & b : w) {
        auto * p = reinterpret_cast<uint8_t *>(&b);
        for (size_t i = 0; i < sizeof(B); ++i) {
            p[i] = pattern == 0 ? 0 : pattern == 1 ? 255 : pattern == 2 ? 0xaa : pattern == 3 ? 0x55 : rng();
        }
        b.d = half(std::ldexp(float(1 + rng() % 4), type == GGML_TYPE_IQ4_XS ? -22 : -18));
        if constexpr (type != GGML_TYPE_IQ4_XS) { b.dmin = half(std::ldexp(float(1 + rng() % 4), -17)); }
    }
    return w;
}

static std::vector<block_q8_1> activations(int K, int seed) {
    std::vector<block_q8_1> a(K / 32);
    for (auto & b : a) {
        b.d = half(seed == 0 ? 0.0f : std::ldexp(1.0f, -10 + seed % 4));
        int sum = 0;
        for (auto & q : b.qs) { q = seed == 0 ? 0 : seed == 1 ? 127 : seed == 2 ? -127 : int(rng() % 255) - 127; sum += q; }
        b.s = uint16_t(int16_t(sum));
    }
    return a;
}

template <ggml_type type>
static double reference(const std::vector<typename traits<type>::block> & w, const block_q8_1 * a) {
    std::vector<float> x(w.size() * 256);
    traits<type>::dequant(w.data(), x.data(), x.size());
    double v = 0;
    for (size_t i = 0; i < x.size(); ++i) { v += double(x[i]) * (w39_half(a[i / 32].d) * a[i / 32].qs[i % 32]); }
    return v;
}

template <ggml_type type>
static std::vector<float> grouped(const std::vector<typename traits<type>::block> & w,
        const std::vector<std::vector<block_q8_1>> & a, int C) {
    std::vector<std::array<float, 16>> acc(C);
    for (size_t k = 0; k < w.size(); ++k) {
        for (int j = 0; j < 2; ++j) {
            for (int lane = 0; lane < 16; ++lane) {
                const auto d = w39_decode<type>((const char *) &w[k], lane, j);
                for (int c = 0; c < C; ++c) { acc[c][lane] += w39_dot<type>(d, a[c].data() + 8 * k, lane, j); }
            }
        }
    }
    std::vector<float> v(C);
    for (int c = 0; c < C; ++c) {
        for (int mask = 8; mask; mask >>= 1) {
            const auto prev = acc[c];
            for (int lane = 0; lane < 16; ++lane) { acc[c][lane] += prev[lane ^ mask]; }
        }
        v[c] = acc[c][0];
    }
    return v;
}

static void check(double got, double expected, double & maximum) {
    const double err = std::abs(got - expected);
    maximum = std::max(maximum, err);
    ++checks;
    if (!std::isfinite(got) || err >= 1e-4) {
        std::fprintf(stderr, "FAIL got=%.12g expected=%.12g error=%.12g\n", got, expected, err);
        std::exit(1);
    }
}

template <ggml_type type>
static void run() {
    for (int T : {1, 2, 3, 4, 5, 6, 7, 8}) {
        for (int C : {1, 2, 4, 8}) {
            for (int pattern = 0; pattern < 8; ++pattern) {
                std::vector<std::vector<block_q8_1>> a;
                for (int c = 0; c < C; ++c) { a.push_back(activations(2048, pattern)); }
                for (int row = 0; row < 32; ++row) {
                    const auto wu = weights<type>(2048, pattern);
                    const auto wg = weights<type>(2048, 7 - pattern);
                    const auto u = grouped<type>(wu, a, C), g = grouped<type>(wg, a, C);
                    std::vector<std::vector<block_q8_1>> down;
                    for (int c = 0; c < C; ++c) {
                        const double ur = reference<type>(wu, a[c].data()), gr = reference<type>(wg, a[c].data());
                        check(u[c], ur, max_dot);
                        check(g[c], gr, max_dot);
                        const float glu = u[c] * (g[c] / (1.0f + std::exp(-g[c])));
                        const double glur = ur * (gr / (1.0 + std::exp(-gr)));
                        check(glu, glur, max_glu);
                        auto dq = activations(512, pattern + c);
                        // Route-specific down vectors include a quantized SwiGLU value.
                        dq[0].qs[row] = std::max(-127, std::min(127, int(std::round(glu * 16))));
                        int sum = 0;
                        for (auto q : dq[0].qs) { sum += q; }
                        dq[0].s = uint16_t(int16_t(sum));
                        down.push_back(dq);
                    }
                    const auto wd = weights<type>(512, pattern);
                    const auto d = grouped<type>(wd, down, C);
                    for (int c = 0; c < C; ++c) { check(d[c], reference<type>(wd, down[c].data()), max_down); }
                }
                // Compact descriptors retain original token/slot placement for all route overlap patterns.
                for (int token = 0; token < T; ++token) {
                    for (int slot = 0; slot < 8; ++slot) {
                        auto e = mmid_compact_pack_entry(token, slot);
                        if (mmid_compact_entry_token(e) != unsigned(token) || mmid_compact_entry_slot(e) != unsigned(slot)) { std::exit(2); }
                    }
                }
            }
        }
    }
}

template <ggml_type type>
static void routes() {
    for (int T : {1, 4, 8}) {
        for (int capacity : {1, 2, 4, 8}) {
            for (int overlap = 0; overlap < 4; ++overlap) {
                std::map<int, std::vector<uint32_t>> by_expert;
                std::vector<std::vector<block_q8_1>> input, down;
                std::vector<int> ids(T * 8);
                for (int t = 0; t < T; ++t) {
                    input.push_back(activations(2048, t + 3));
                    for (int s = 0; s < 8; ++s) {
                        const int e = overlap == 0 ? t * 8 + s : overlap == 1 ? s : overlap == 2 ? (t * 4 + s) % 16 : s / 2;
                        ids[t * 8 + s] = e;
                        if (overlap != 3 || s % 2 == 0) { by_expert[e].push_back(mmid_compact_pack_entry(t, s)); }
                        down.push_back(activations(512, t * 8 + s + 3));
                    }
                }
                std::vector<int> writes(T * 8, 0);
                std::vector<float> output(T * 8, NAN);
                for (const auto & pair : by_expert) {
                    const auto wu = weights<type>(2048, 4);
                    const auto wg = weights<type>(2048, 5);
                    const auto wd = weights<type>(512, 6);
                    // Hardware uses two existing G=4 descriptors when eight routes share an expert.
                    const int group = std::min(capacity, 4);
                    for (size_t base = 0; base < pair.second.size(); base += group) {
                        const int count = std::min(size_t(group), pair.second.size() - base);
                        if (overlap == 3) {
                            for (int c = 0; c < count; ++c) {
                                const auto entry = pair.second[base + c];
                                const int t = mmid_compact_entry_token(entry);
                                for (int s = mmid_compact_entry_slot(entry); s < 8; ++s) {
                                    if (ids[t * 8 + s] != pair.first) { continue; }
                                    const auto u = grouped<type>(wu, {input[t]}, 1);
                                    const auto g = grouped<type>(wg, {input[t]}, 1);
                                    const auto d = grouped<type>(wd, {down[t * 8 + s]}, 1);
                                    check(u[0], reference<type>(wu, input[t].data()), max_dot);
                                    check(g[0], reference<type>(wg, input[t].data()), max_dot);
                                    check(d[0], reference<type>(wd, down[t * 8 + s].data()), max_down);
                                    ++writes[t * 8 + s];
                                }
                            }
                            continue;
                        }
                        std::vector<std::vector<block_q8_1>> a, d;
                        for (int c = 0; c < count; ++c) {
                            const auto entry = pair.second[base + c];
                            const int t = mmid_compact_entry_token(entry), s = mmid_compact_entry_slot(entry);
                            a.push_back(input[t]);
                            d.push_back(down[t * 8 + s]);
                        }
                        const auto u = grouped<type>(wu, a, count), g = grouped<type>(wg, a, count);
                        const auto v = grouped<type>(wd, d, count);
                        for (int c = 0; c < count; ++c) {
                            const auto entry = pair.second[base + c];
                            const int t = mmid_compact_entry_token(entry), s = mmid_compact_entry_slot(entry);
                            check(u[c], reference<type>(wu, input[t].data()), max_dot);
                            check(g[c], reference<type>(wg, input[t].data()), max_dot);
                            output[t * 8 + s] = v[c];
                            check(output[t * 8 + s], reference<type>(wd, down[t * 8 + s].data()), max_down);
                            ++writes[t * 8 + s];
                        }
                    }
                }
                for (auto count : writes) { if (count != 1) { std::exit(3); } }
            }
        }
    }
}

int main() {
    std::array<int, 32> rows{};
    for (int r = 0; r < 2; ++r) {
        for (int w = 0; w < 4; ++w) {
            for (int g = 0; g < 4; ++g) { ++rows[r * 16 + w * 4 + g]; }
        }
    }
    for (auto count : rows) { if (count != 1) { return 4; } }
    run<GGML_TYPE_Q4_K>();
    run<GGML_TYPE_Q5_K>();
    run<GGML_TYPE_IQ4_XS>();
    routes<GGML_TYPE_Q4_K>();
    routes<GGML_TYPE_Q5_K>();
    routes<GGML_TYPE_IQ4_XS>();
    std::printf("PASS %zu comparisons; T=1..8 C=1,2,4,8; max_abs dot=%.12g swiglu=%.12g down=%.12g\n",
                checks, max_dot, max_glu, max_down);
}
