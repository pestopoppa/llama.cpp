// SPEC-PIT.1: travelling CPU unit test for server_pit_masses (tools/server/server-pit.h),
// default-off pit_probs schema & task_params wiring, and full-precision float64 JSON round-trip.

#include "common.h"
#include "server-pit.h"
#include "server-schema.h"
#include "server-task.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

static int n_check = 0;
static int n_fail  = 0;

#define CHECK(c)                                                              \
    do {                                                                      \
        ++n_check;                                                            \
        if (!(c)) {                                                           \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);      \
            ++n_fail;                                                         \
        }                                                                     \
    } while (0)

static bool near_abs(double a, double b, double tol = 1e-12) {
    return std::fabs(a - b) <= tol;
}

static bool near_rel(double a, double b, double rel_tol = 1e-12) {
    const double scale = std::max(std::fabs(a), std::fabs(b));
    return std::fabs(a - b) <= rel_tol * std::max(scale, 1e-300);
}

int main() {
    // 1. Exact masses on sorted descending candidates (plain, middle, tie group, OOS, missing).
    {
        std::vector<llama_token_data> c = {
            {7, 0.f, 0.5f},
            {3, 0.f, 0.25f},
            {9, 0.f, 0.125f},
            {1, 0.f, 0.125f},
            {4, 0.f, 0.0f},
        };
        double less = 0.0, tie = 0.0;
        CHECK(server_pit_masses(c.data(), c.size(), 7, less, tie));
        CHECK(near_abs(less, 0.5) && near_abs(tie, 0.5) && less + tie <= 1.0);

        CHECK(server_pit_masses(c.data(), c.size(), 3, less, tie));
        CHECK(near_abs(less, 0.25) && near_abs(tie, 0.25) && less + tie <= 1.0);

        CHECK(server_pit_masses(c.data(), c.size(), 9, less, tie));
        CHECK(near_abs(less, 0.0) && near_abs(tie, 0.25) && less + tie <= 1.0); // tie group 9 + 1

        CHECK(!server_pit_masses(c.data(), c.size(), 4, less, tie) && less == -1.0 && tie == -1.0); // p == 0
        CHECK(!server_pit_masses(c.data(), c.size(), 42, less, tie) && less == -1.0 && tie == -1.0); // missing
        CHECK(!server_pit_masses(nullptr, 0, 7, less, tie) && less == -1.0 && tie == -1.0);
    }

    // 2. Unsorted & unnormalized input: exact normalization & order independence.
    {
        std::vector<llama_token_data> u1 = { {0, 0.f, 2.f}, {1, 0.f, 1.f}, {2, 0.f, 1.f} };
        std::vector<llama_token_data> u2 = { {2, 0.f, 1.f}, {0, 0.f, 2.f}, {1, 0.f, 1.f} };
        double l1 = 0.0, t1 = 0.0, l2 = 0.0, t2 = 0.0;
        CHECK(server_pit_masses(u1.data(), u1.size(), 0, l1, t1));
        CHECK(server_pit_masses(u2.data(), u2.size(), 0, l2, t2));
        CHECK(near_abs(l1, 0.5) && near_abs(t1, 0.5));
        CHECK(l1 == l2 && t1 == t2);
    }

    // 3. Malformed / non-finite probabilities fail closed.
    {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float pinf = std::numeric_limits<float>::infinity();
        double less = 0.0, tie = 0.0;

        std::vector<llama_token_data> neg = { {0, 0.f, 1.f}, {1, 0.f, -0.5f} };
        CHECK(!server_pit_masses(neg.data(), neg.size(), 1, less, tie) && less == -1.0 && tie == -1.0);

        std::vector<llama_token_data> nan_tok = { {0, 0.f, 1.f}, {1, 0.f, qnan} };
        CHECK(!server_pit_masses(nan_tok.data(), nan_tok.size(), 1, less, tie) && less == -1.0 && tie == -1.0);

        std::vector<llama_token_data> inf_other = { {0, 0.f, pinf}, {1, 0.f, 0.5f} };
        CHECK(!server_pit_masses(inf_other.data(), inf_other.size(), 1, less, tie) && less == -1.0 && tie == -1.0);
    }

    // 4. Full float64 precision on small tail probabilities (1e-12, 1e-20, 1e-30) + Neumaier buckets.
    {
        const float p_head = 1.0f;
        const float p_tok  = 1e-12f;
        const float p_tiny = 1e-14f;
        std::vector<llama_token_data> tail;
        tail.push_back({0, 0.f, p_head});
        tail.push_back({1, 0.f, p_tok});
        for (int i = 0; i < 100; ++i) {
            tail.push_back({2 + i, 0.f, p_tiny});
        }

        double less = 0.0, tie = 0.0;
        CHECK(server_pit_masses(tail.data(), tail.size(), 1, less, tie));
        const double expected_total = (double) p_head + (double) p_tok + 100.0 * (double) p_tiny;
        const double expected_less  = (100.0 * (double) p_tiny) / expected_total;
        const double expected_tie   = ((double) p_tok) / expected_total;
        CHECK(near_rel(less, expected_less, 1e-14));
        CHECK(near_rel(tie, expected_tie, 1e-14));
        CHECK(less > 0.0 && tie > 0.0 && less + tie <= 1.0);

        // Even deeper tail: 1e-20 and 1e-30 remain exact and non-zero in float64.
        std::vector<llama_token_data> deep = {
            {0, 0.f, 1.0f},
            {1, 0.f, 1e-20f},
            {2, 0.f, 1e-30f},
        };
        CHECK(server_pit_masses(deep.data(), deep.size(), 1, less, tie));
        CHECK(near_rel(less, (double) 1e-30f, 1e-14));
        CHECK(near_rel(tie,  (double) 1e-20f, 1e-14));
        CHECK(less + tie <= 1.0);

        CHECK(server_pit_masses(deep.data(), deep.size(), 2, less, tie));
        CHECK(less == 0.0 && near_rel(tie, (double) 1e-30f, 1e-14) && less + tie <= 1.0);
    }

    // 5. Strict IEEE-754 invariant (0 <= less <= 1, 0 <= tie <= 1, less + tie <= 1) under
    //    large vocabularies where float32 storage loses precision or violates less + tie <= 1.0.
    {
        const int n_small = 100000;
        const float p_base = 1.0f;
        const float p_top  = std::nextafter(1.0f, 2.0f);
        std::vector<llama_token_data> big;
        big.reserve(n_small + 1);
        big.push_back({0, 0.f, p_top});
        for (int i = 1; i <= n_small; ++i) {
            big.push_back({i, 0.f, p_base});
        }
        double less = 0.0, tie = 0.0;
        CHECK(server_pit_masses(big.data(), big.size(), 0, less, tie));
        const double exact_total = (double) p_top + (double) n_small * (double) p_base;
        CHECK(near_rel(less, ((double) n_small * (double) p_base) / exact_total, 1e-13));
        CHECK(near_rel(tie, ((double) p_top) / exact_total, 1e-13));
        CHECK(less >= 0.0 && less <= 1.0);
        CHECK(tie > 0.0 && tie <= 1.0);
        CHECK(less + tie <= 1.0);

        // Stress sweep across 2,000 random non-trivial distributions (Zipf, ties, extreme scales).
        std::mt19937_64 rng(20261201ULL);
        std::uniform_real_distribution<double> u_exp(-30.0, 2.0);
        for (int trial = 0; trial < 2000; ++trial) {
            const int m = 2 + (int) (rng() % 64);
            std::vector<llama_token_data> dist;
            dist.reserve(m);
            for (int i = 0; i < m; ++i) {
                float p = (trial % 5 == 0 && i > 0 && (i % 3 == 0))
                    ? dist[i - 1].p
                    : (float) std::pow(10.0, u_exp(rng));
                if (!(p > 0.0f) || !std::isfinite(p)) {
                    p = 1e-30f;
                }
                dist.push_back({i, 0.f, p});
            }
            const int pick = (int) (rng() % (uint64_t) m);
            double lv = -1.0, tv = -1.0;
            CHECK(server_pit_masses(dist.data(), dist.size(), pick, lv, tv));
            CHECK(std::isfinite(lv) && std::isfinite(tv));
            CHECK(lv >= 0.0 && lv <= 1.0);
            CHECK(tv >= 0.0 && tv <= 1.0);
            CHECK(lv + tv <= 1.0);
        }
    }

    // 6. Statistical uniformity check: randomized PIT u = pit_less + U * pit_tie ~ Uniform(0, 1).
    double ks_d = 0.0;
    {
        std::mt19937_64 rng(123);
        std::vector<llama_token_data> d;
        std::vector<double> w;
        for (int i = 0; i < 200; ++i) {
            const float p = std::exp(-0.05f * i);
            d.push_back({i, 0.f, p});
            w.push_back((double) p);
        }
        std::discrete_distribution<int> pick(w.begin(), w.end());
        std::uniform_real_distribution<double> U(0.0, 1.0);
        const int N = 20000;
        std::vector<double> pit;
        pit.reserve(N);
        for (int k = 0; k < N; ++k) {
            const int t = pick(rng);
            double less = 0.0, tie = 0.0;
            CHECK(server_pit_masses(d.data(), d.size(), t, less, tie));
            CHECK(less + tie <= 1.0);
            const double u = less + U(rng) * tie;
            CHECK(u >= 0.0 && u <= 1.0);
            pit.push_back(u);
        }
        std::sort(pit.begin(), pit.end());
        for (int i = 0; i < N; ++i) {
            ks_d = std::max(ks_d, std::max((i + 1.0) / N - pit[i], pit[i] - (double) i / N));
        }
        CHECK(ks_d < 1.63 / std::sqrt((double) N)); // KS 1% critical value

        // Biased draw (always the top token) must sit far above uniform center.
        double top_less = 0.0, top_tie = 0.0;
        CHECK(server_pit_masses(d.data(), d.size(), 0, top_less, top_tie));
        CHECK(top_less > 0.9 && top_less + top_tie <= 1.0);
    }

    // 7. Default-OFF zero-overhead schema, task_params, and JSON serialization contract.
    {
        common_params params_base;
        task_params params_default;
        CHECK(!params_default.pit_probs);

        // Schema with empty payload leaves pit_probs == false (default OFF).
        {
            task_params p;
            server_schema::field_eval_context ctx(p);
            auto schema = server_schema::make_llama_cmpl_schema(params_base, p);
            const nlohmann::ordered_json empty_req = nlohmann::ordered_json::object();
            for (const auto & f : schema) {
                f->eval(ctx, empty_req);
            }
            CHECK(!p.pit_probs);
            CHECK(p.to_json(false).at("pit_probs").get<bool>() == false);
            CHECK(p.to_json(true).at("pit_probs").get<bool>() == false);
        }

        // Schema with pit_probs=true enables it cleanly.
        {
            task_params p;
            server_schema::field_eval_context ctx(p);
            auto schema = server_schema::make_llama_cmpl_schema(params_base, p);
            const nlohmann::ordered_json req = { {"pit_probs", true} };
            for (const auto & f : schema) {
                f->eval(ctx, req);
            }
            CHECK(p.pit_probs);
            CHECK(p.to_json(false).at("pit_probs").get<bool>() == true);
            CHECK(p.to_json(true).at("pit_probs").get<bool>() == true);
        }

        // completion_token_output default-OFF omits pit_less/pit_tie completely.
        completion_token_output tok_off;
        tok_off.tok          = 7;
        tok_off.prob         = 0.5f;
        tok_off.text_to_send = "hi";
        CHECK(tok_off.pit_less == -1.0 && tok_off.pit_tie == -1.0);

        const auto j_off = completion_token_output::probs_vector_to_json({tok_off}, true);
        CHECK(j_off.size() == 1);
        CHECK(!j_off[0].contains("pit_less"));
        CHECK(!j_off[0].contains("pit_tie"));

        // Enabled completion_token_output round-trips exact float64 tail precision via JSON.
        completion_token_output tok_on;
        tok_on.tok          = 1;
        tok_on.prob         = 1e-12f;
        tok_on.text_to_send = "x";
        tok_on.pit_less     = 1.234567890123456e-12;
        tok_on.pit_tie      = 1e-12;
        CHECK(tok_on.pit_less + tok_on.pit_tie <= 1.0);

        const auto j_on = completion_token_output::probs_vector_to_json({tok_on}, true);
        CHECK(j_on.size() == 1);
        CHECK(j_on[0].contains("pit_less"));
        CHECK(j_on[0].contains("pit_tie"));

        const std::string dumped = j_on.dump();
        const auto parsed = nlohmann::ordered_json::parse(dumped);
        const double rt_less = parsed[0].at("pit_less").get<double>();
        const double rt_tie  = parsed[0].at("pit_tie").get<double>();
        CHECK(rt_less == tok_on.pit_less);
        CHECK(rt_tie  == tok_on.pit_tie);
        CHECK(rt_less + rt_tie <= 1.0);

        // Near-unity float64 round-trip preserves pit_less + pit_tie <= 1.0 without float32 overshoot.
        completion_token_output tok_near1;
        tok_near1.tok          = 0;
        tok_near1.prob         = 5e-8f;
        tok_near1.text_to_send = "y";
        tok_near1.pit_less     = 1.0 - 5e-8;
        tok_near1.pit_tie      = 5e-8;
        const auto parsed_near1 = nlohmann::ordered_json::parse(
            completion_token_output::probs_vector_to_json({tok_near1}, true).dump());
        const double rt_n1_less = parsed_near1[0].at("pit_less").get<double>();
        const double rt_n1_tie  = parsed_near1[0].at("pit_tie").get<double>();
        CHECK(rt_n1_less == tok_near1.pit_less);
        CHECK(rt_n1_tie  == tok_near1.pit_tie);
        CHECK(rt_n1_less + rt_n1_tie <= 1.0);
    }

    if (n_fail) {
        fprintf(stderr, "test-spec-pit-probs: %d failure(s) out of %d checks\n", n_fail, n_check);
        return 1;
    }
    printf("test-spec-pit-probs: PASS (%d checks, KS D = %.4f)\n", n_check, ks_d);
    return 0;
}
