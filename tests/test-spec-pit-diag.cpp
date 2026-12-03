// SPEC-PIT.1 diag: common_sampler_compute_pit() exactness + randomized-PIT uniformity (KS).
// No assert(): failures are counted by PIT_CHECK and reported through the exit code.

#include "sampling.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static int g_fail = 0;

#define PIT_CHECK(cond, ...) do {                                            \
    if (!(cond)) {                                                           \
        ++g_fail;                                                            \
        fprintf(stderr, "FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond);    \
        fprintf(stderr, __VA_ARGS__);                                        \
        fprintf(stderr, "\n");                                               \
    }                                                                        \
} while (0)

static bool near(double a, double b, double tol = 1e-6) { return std::fabs(a - b) <= tol; }

static std::vector<llama_token_data> make_probs(const std::vector<float> & p) {
    std::vector<llama_token_data> v;
    for (size_t i = 0; i < p.size(); ++i) {
        v.push_back({ (llama_token) i, std::log(p[i]), p[i] });
    }
    return v;
}

static bool pit(std::vector<llama_token_data> & v, llama_token tok, float & prob, float & smaller) {
    llama_token_data_array arr = { v.data(), v.size(), -1, false };
    return common_sampler_compute_pit(&arr, tok, &prob, &smaller);
}

// Kolmogorov asymptotic p-value for sqrt(n)*D
static double ks_pvalue(double d, size_t n) {
    const double sn = std::sqrt((double) n);
    const double t  = (sn + 0.12 + 0.11 / sn) * d;
    double sum = 0.0;
    for (int k = 1; k <= 100; ++k) {
        sum += (k % 2 ? 2.0 : -2.0) * std::exp(-2.0 * k * k * t * t);
    }
    return std::min(1.0, std::max(0.0, sum));
}

static double ks_uniform_d(std::vector<double> u) {
    std::sort(u.begin(), u.end());
    const double n = (double) u.size();
    double d = 0.0;
    for (size_t i = 0; i < u.size(); ++i) {
        d = std::max(d, std::max((i + 1) / n - u[i], u[i] - i / n));
    }
    return d;
}

// draw tokens from `draw_p`, PIT them under `model` (shuffled order, to exercise unsorted input)
static void run_ks(const std::vector<float> & model, const std::vector<float> & draw_p, uint32_t seed,
                   size_t n, double & d, double & pv) {
    std::mt19937_64 rng(seed);
    std::discrete_distribution<int> draw(draw_p.begin(), draw_p.end());
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    auto v = make_probs(model);
    std::shuffle(v.begin(), v.end(), rng);
    std::vector<double> u;
    u.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const llama_token tok = draw(rng);
        float prob = 0.0f, smaller = 0.0f;
        if (!pit(v, tok, prob, smaller)) { ++g_fail; return; }
        u.push_back(smaller + unif(rng) * prob);
    }
    d  = ks_uniform_d(u);
    pv = ks_pvalue(d, n);
}

int main() {
    float prob = 0.0f, smaller = 0.0f;

    // skewed: 0.6, 0.25, 0.1, 0.05
    {
        auto v = make_probs({ 0.6f, 0.25f, 0.1f, 0.05f });
        PIT_CHECK(pit(v, 0, prob, smaller) && near(prob, 0.6)  && near(smaller, 0.4),  "skew t0 p=%g s=%g", prob, smaller);
        PIT_CHECK(pit(v, 1, prob, smaller) && near(prob, 0.25) && near(smaller, 0.15), "skew t1 p=%g s=%g", prob, smaller);
        PIT_CHECK(pit(v, 3, prob, smaller) && near(prob, 0.05) && near(smaller, 0.0),  "skew t3 p=%g s=%g", prob, smaller);
        PIT_CHECK(!pit(v, 42, prob, smaller), "missing token must return false");
    }
    // uniform over 4: id order breaks every tie
    {
        auto v = make_probs({ 0.25f, 0.25f, 0.25f, 0.25f });
        for (int t = 0; t < 4; ++t) {
            PIT_CHECK(pit(v, t, prob, smaller) && near(prob, 0.25) && near(smaller, 0.25 * t), "unif t%d s=%g", t, smaller);
        }
    }
    // ties: {0.4, 0.2, 0.2, 0.2} -> intervals [0.6,1),[0,.2),[.2,.4),[.4,.6) partition [0,1)
    {
        auto v = make_probs({ 0.4f, 0.2f, 0.2f, 0.2f });
        std::reverse(v.begin(), v.end()); // order of the array must not matter
        const double exp_s[4] = { 0.6, 0.0, 0.2, 0.4 };
        for (int t = 0; t < 4; ++t) {
            PIT_CHECK(pit(v, t, prob, smaller) && near(smaller, exp_s[t]), "tie t%d s=%g want %g", t, smaller, exp_s[t]);
        }
    }
    // logits-only input (p unset) -> exact softmax
    {
        std::vector<llama_token_data> v = { { 0, std::log(3.0f), 0.0f }, { 1, 0.0f, 0.0f } };
        PIT_CHECK(pit(v, 1, prob, smaller) && near(prob, 0.25) && near(smaller, 0.0), "softmax t1 p=%g s=%g", prob, smaller);
        PIT_CHECK(pit(v, 0, prob, smaller) && near(prob, 0.75) && near(smaller, 0.25), "softmax t0 p=%g s=%g", prob, smaller);
    }

    // randomized PIT uniformity over 20000 draws from a skewed distribution (with ties)
    const std::vector<float> skew = { 0.40f, 0.20f, 0.12f, 0.12f, 0.08f, 0.05f, 0.03f };
    double d = 1.0, pv = 0.0;
    run_ks(skew, skew, 1234, 20000, d, pv);
    printf("matched:    D = %.5f  p = %.4g\n", d, pv);
    PIT_CHECK(d < 0.02 && pv > 0.05, "matched KS D=%g p=%g", d, pv);

    // temperature mismatch: draws at T=1.5, PIT under T=1 -> must be rejected
    std::vector<float> hot(skew.size());
    {
        double z = 0.0;
        for (size_t i = 0; i < skew.size(); ++i) { hot[i] = std::pow(skew[i], 1.0f / 1.5f); z += hot[i]; }
        for (auto & h : hot) { h = (float) (h / z); }
    }
    run_ks(skew, hot, 5678, 20000, d, pv);
    printf("mismatched: D = %.5f  p = %.4g\n", d, pv);
    PIT_CHECK(pv < 1e-5, "mismatched KS must fail: D=%g p=%g", d, pv);

    printf("%s (%d failures)\n", g_fail ? "FAILED" : "OK", g_fail);
    return g_fail ? 1 : 0;
}
