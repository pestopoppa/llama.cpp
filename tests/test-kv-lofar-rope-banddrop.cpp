// SPDX-License-Identifier: Apache-2.0
#include "arg.h"
#include "ggml-cpu.h"
#include "lofar-rope.h"

#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>

#undef NDEBUG
#include <cassert>

using row = std::vector<float>;
constexpr int d = 128;
constexpr int native = 1024;

static void test_args() {
    common_params p;
    assert(p.rope_lofar_near == 0 && p.rope_lofar_sink == 128 && p.rope_lofar_far_keep_frac == 0.45f);
    assert(p.rope_lofar_cal_c == 0.5f && p.rope_lofar_cal_delta == 0);
    std::vector<std::string> args = {"test", "-m", "unused.gguf", "--rope-lofar-near", "1024", "--rope-lofar-sink", "8",
        "--rope-lofar-far-keep-frac", "0.375", "--rope-lofar-cal-c", "1.25", "--rope-lofar-cal-delta", "-0.2"};
    std::vector<char *> argv;
    for (auto & a : args) {
        argv.push_back(&a[0]);
    }
    assert(common_params_parse(int(argv.size()), argv.data(), p, LLAMA_EXAMPLE_COMMON));
    assert(p.rope_lofar_near == native && p.rope_lofar_sink == 8 && p.rope_lofar_far_keep_frac == 0.375f);
    assert(p.rope_lofar_cal_c == 1.25f && p.rope_lofar_cal_delta == -0.2f);
}

// Cancel YaRN's magnitude factor to isolate the static 4x phase change.
static row rope(const float * src, int count, int start, const lofar::layout & s, bool yarn = false) {
    auto * ctx = ggml_init({size_t(4 << 20) + 3*count*d*sizeof(float), nullptr, false});
    assert(ctx);
    auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, 1, count);
    auto * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, count);
    std::memcpy(x->data, src, count*d*sizeof(float));
    std::iota(static_cast<int32_t *>(pos->data), static_cast<int32_t *>(pos->data) + count, start);
    auto * y = ggml_rope_ext(ctx, x, pos, nullptr, s.rot, s.neox ? GGML_ROPE_TYPE_NEOX : GGML_ROPE_TYPE_NORMAL,
                            native, 10000, yarn ? 0.25f : 1, yarn ? 1 : 0,
                            yarn ? 1/(1 + 0.1f*std::log(4.0f)) : 1, 32, 1);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    assert(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS);
    row out(ggml_get_data_f32(y), ggml_get_data_f32(y) + count*d);
    ggml_free(ctx);
    return out;
}

static double max_error(const row & a, const row & b) {
    assert(a.size() == b.size());
    double err = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        assert(std::isfinite(a[i]) && std::isfinite(b[i]));
        err = std::max(err, std::abs(double(a[i]) - b[i]));
    }
    return err;
}

static double softmax(std::vector<double> & scores) {
    const double peak = *std::max_element(scores.begin(), scores.end());
    double mass = 0;
    for (double & x : scores) {
        x = std::exp(x - peak);
        mass += x;
    }
    for (double & x : scores) {
        x /= mass;
    }
    return peak + std::log(mass);
}

static void test_attention(lofar::layout s, int m) {
    std::mt19937 gen(5242);
    row raw(m*d), values(m*d), q(d);
    for (row * data : {&raw, &values, &q}) {
        for (auto & x : *data) {
            x = std::uniform_real_distribution<float>(-1.5f, 1.5f)(gen);
        }
    }
    const row rotated = rope(raw.data(), m, 0, s);
    const row exact_q = rope(q.data(), 1, m - 1, s);
    const row fixed_q = rope(q.data(), 1, s.window, s);
    lofar::keys cache(s, m);
    for (int j = 0; j < m; ++j) {
        cache.store(j, raw.data() + j*d, rotated.data() + j*d);
    }
    assert((cache.exact.size() + cache.narrow.size() + values.size())*sizeof(float) == s.traffic(m, 4, 4).narrow);
    if (!s.far_count(m)) {
        assert(!std::memcmp(cache.exact.data(), rotated.data(), rotated.size()*sizeof(float)));
        if (m == native) {
            const double distortion = max_error(rotated, rope(raw.data(), m, 0, s, true));
            assert(distortion > 0.1);
            printf("rot=%d near max_abs=%.1f YaRN max_abs=%.6f\n", s.rot, max_error(cache.exact, rotated), distortion);
        }
    }

    // Independent dense oracle: mask by pair index in the original head layout.
    const double c = 0.5, delta = -0.23;
    const double lambda = 1 + c*std::max(0.0, std::log(double(m))/std::log(double(native)) - 1);
    const int first = s.rot/2 - int(std::round(0.45*s.rot/2));
    std::vector<double> scores(m);
    double pivot = s.sinks ? -INFINITY : 0;
    double best = -INFINITY, error = 0;
    row scaled(s.width());
    s.pack(fixed_q.data(), scaled.data());
    for (auto & x : scaled) {
        x *= float(lofar::calibration(m, native, c));
    }
    for (int j = 0; j < m; ++j) {
        const bool far = s.window && j >= s.sinks && j < m - s.window;
        assert(s.far(j, m) == far);
        double score = 0;
        for (int i = 0; i < d; ++i) {
            const int pair = s.neox ? i % (s.rot/2) : i/2;
            if (!far || i >= s.rot || pair >= first) {
                score += double(far ? fixed_q[i] : exact_q[i])*(far ? raw : rotated)[j*d + i];
            }
        }
        score /= std::sqrt(double(d));
        if (j < s.sinks) {
            pivot = std::max(pivot, score);
        }
        if (far) {
            score = pivot + lambda*(score - pivot) + delta;
            best = std::max(best, score);
            const float * key = cache.narrow.data() + (j - s.sinks)*s.width();
            for (float dot : {lofar::dot<false>(scaled.data(), key, s.width()), lofar::dot<true>(scaled.data(), key, s.width())}) {
                const double fast = dot/std::sqrt(double(d)) + (1 - lambda)*pivot + delta;
                error = std::max(error, std::abs(fast - score));
            }
        }
        scores[j] = score;
    }
    const double lse = softmax(scores);
    row expected(d);
    for (int i = 0; i < d; ++i) {
        double total = 0;
        for (int j = 0; j < m; ++j) {
            total += scores[j]*values[j*d + i];
        }
        expected[i] = float(total);
    }
    auto rotate = [&](const float * x, int pos, float * dst) {
        const row r = rope(x, 1, pos, s);
        std::copy(r.begin(), r.end(), dst);
    };
    double merge = 0;
    for (const auto & r : {lofar::attention<false>(cache, q.data(), values.data(), rotate, native, c, delta),
                           lofar::attention<true>(cache, q.data(), values.data(), rotate, native, c, delta)}) {
        assert(std::abs(r.lse - lse) <= 1e-5 && std::abs(r.sink_max - pivot) <= 1e-5);
        if (s.far_count(m)) {
            assert(std::abs(r.sink_gap() - (pivot - best)) <= 1e-5);
        }
        merge = std::max(merge, max_error(expected, r.output));
    }
    printf("rot=%d m=%d width=%d calibration=%.9g merge=%.9g\n", s.rot, m, s.width(), error, merge);
    assert(error <= 1e-5 && merge <= 1e-5);
}

static void test_needle(int m, int rot) {
    const lofar::layout s(d, rot, native);
    const int needle = 700;
    assert(s.far(needle, m));
    row q(d), raw(m*d), values(m*d);
    q[rot/2 - s.pairs] = 1;
    auto rotate = [&](const float * x, int pos, float * dst) {
        const row r = rope(x, 1, pos, s);
        std::copy(r.begin(), r.end(), dst);
    };
    const row fixed = rope(q.data(), 1, native, s);
    const row exact = rope(q.data(), 1, m - 1, s);
    for (int i = 0; i < d; ++i) {
        raw[i] = exact[i]*2*std::sqrt(float(d));
        raw[needle*d + i] = fixed[i]*7.5f*std::sqrt(float(d));
    }
    raw[needle*d] = 100; // discarded high frequency
    values[needle*d] = 1;
    const row rotated = rope(raw.data(), m, 0, s);
    lofar::keys cache(s, m);
    for (int j = 0; j < m; ++j) {
        cache.store(j, raw.data() + j*d, rotated.data() + j*d);
    }
    const row yarn_q = rope(q.data(), 1, m - 1, s, true);
    const row yarn_k = rope(raw.data(), m, 0, s, true);
    std::vector<double> scores(m);
    for (int j = 0; j < m; ++j) {
        scores[j] = lofar::dot<false>(yarn_q.data(), yarn_k.data() + j*d, d)/std::sqrt(double(d));
    }
    softmax(scores);
    const auto base = lofar::attention(cache, q.data(), values.data(), rotate, native, 0);
    const auto cal = lofar::attention(cache, q.data(), values.data(), rotate, native);
    printf("rot=%d %dx needle YaRN=%.6f raw=%.6f cal=%.6f gap=%.6f -> %.6f\n",
           rot, m/native, scores[needle], base.output[0], cal.output[0], base.sink_gap(), cal.sink_gap());
    assert(std::abs(base.sink_gap() + 5.5) < 1e-5);
    assert(std::abs(cal.sink_gap() + 5.5*lofar::calibration(m, native, 0.5)) < 1e-5);
    assert(cal.output[0] > base.output[0] && cal.output[0] > scores[needle]);
}

int main() {
#ifdef __AVX512F__
    puts("scalar + AVX-512");
#else
    puts("scalar");
#endif
    test_args();
    for (int rot : {128, 64}) {
        const lofar::layout s(d, rot, native);
        assert(s.width() == (rot == 128 ? 58 : 92));
        test_attention(s, native);
        test_attention(s, native + s.sinks + 1);
        test_attention(s, 4*native);
        test_needle(2*native, rot);
        test_needle(4*native, rot);
        const lofar::layout budget(d, rot, 8192);
        for (int m : {32768, 65536, 131072}) {
            const auto bytes = budget.traffic(m, 2, 2);
            const double pct = 100.0*(bytes.full - bytes.narrow)/bytes.full;
            printf("rot=%d %dK FP16 %.0f -> %.0f bytes (%.4f%% saved)\n",
                   rot, m/1024, double(bytes.full), double(bytes.narrow), pct);
            assert(bytes.full == 512ULL*m);
            assert(bytes.narrow == 512ULL*8320 + 2ULL*(m - 8320)*(128 + s.width()));
            if (m == 131072 && rot == 128) {
                assert(pct >= 22 && pct <= 28);
            }
        }
    }
    test_attention({d, 128, 0}, 2048);
    test_attention({d, 64, 32, 0, 0.45f, false}, 2048);
    test_attention({d, 128, 32}, 1);
}
