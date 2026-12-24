#include "rng-poskey.h"
#include "speculative-tree.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <set>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

using path = std::vector<llama_token>;

static void check_rng() {
    // Seeds hitting the first and last FP32 midpoint bins.
    CHECK(llama_rng_ze_u01(9559831, 0, 0) == 1.0f / 16777216);
    CHECK(llama_rng_ze_u01(38897170, 0, 0) == 1.0f - 1.0f / 16777216);
    const uint64_t edges[] = { 0, 1, UINT64_MAX >> 1, UINT64_MAX - 1, UINT64_MAX };
    for (auto seed : edges) {
        for (auto pos : edges) {
            for (uint32_t id : { 0u, 1u, 0x7fffffffu, UINT32_MAX }) {
                const float u = llama_rng_ze_u01(seed, pos, id);
                CHECK(u > 0 && u < 1 && std::isfinite(std::log(u)));
                double prev = 1;
                for (float beta : { 0.1f, 0.25f, 0.5f }) {
                    const double phi = std::exp(common_ze_log_phi(u, 0.25f, beta));
                    CHECK(phi < prev && std::abs(phi - std::pow(double(u), beta / 0.25)) < 1e-6);
                    prev = phi;
                }
            }
        }
    }
}

static void check_distribution(int k, float temp) {
    common_ze_row row;
    double sum = 0;
    for (int i = 0; i < k; ++i) {
        const float logit = -0.8f * i / k;
        sum += std::exp(double(logit) / temp);
        row.push_back({ 17 + 3*i, logit, std::exp(logit / temp) });
    }
    for (auto & c : row) {
        c.p /= sum;
    }
    constexpr int n = 200000;
    std::vector<int> counts(k);
    for (int seed = 0; seed < n; ++seed) {
        const auto id = common_ze_sample(seed, 123, row);
        CHECK(id >= 17 && id < 17 + 3*k && (id - 17) % 3 == 0);
        ++counts[(id - 17) / 3];
    }
    double chi = 0, l1 = 0;
    for (int i = 0; i < k; ++i) {
        const double expected = n * std::exp(double(row[i].logit) / temp) / sum;
        const double delta = counts[i] - expected;
        chi += delta * delta / expected;
        l1 += std::abs(delta) / n;
    }
    printf("k=%d T=%.1f chi2=%.3f L1=%.5f\n", k, temp, chi, l1);
    CHECK(chi < (k == 64 ? 104 : 16) && l1 < 0.025);
}

static void check_tree(uint64_t seed) {
    const common_ze_row q = { { 71, 0, 0.5f }, { 9, 0, 0.3f }, { 33, 0, 0.2f } };
    auto draft = [&](const path & p) { return p.size() < 3 ? q : common_ze_row{}; };
    // Exhaustively rank all 39 prefixes by products of Phi, independently of the heap.
    std::vector<std::pair<double, path>> all = { { 1, {} } };
    for (size_t i = 0; i < all.size(); ++i) {
        for (auto c : draft(all[i].second)) {
            path p = all[i].second;
            const double u = llama_rng_ze_u01(seed, 77 + p.size(), c.id);
            p.push_back(c.id);
            all.emplace_back(all[i].first * std::pow(u, 0.25 / c.p), p);
        }
    }
    std::sort(all.rbegin(), all.rend());
    std::set<path> expected;
    for (int i = 1; i < 16; ++i) {
        expected.insert(all[i].second);
    }
    const auto paths = common_dtree_build_ze(seed, 77, 0.25f, 16, draft);
    CHECK(common_dtree_n_columns(paths) == 16);
    for (float beta : { 0.1f, 0.25f, 0.5f }) {
        CHECK(paths == common_dtree_build_ze(seed, 77, beta, 16, draft));
    }
    std::vector<const path *> leaves, rows;
    std::vector<path> storage(paths.size());
    std::set<path> actual;
    for (size_t i = 0; i < paths.size(); ++i) {
        leaves.push_back(&paths[i]);
        rows.push_back(&storage[i]);
        storage[i].push_back(0);
        path prefix;
        for (auto id : paths[i]) {
            prefix.push_back(id);
            actual.insert(prefix);
            storage[i].push_back((int32_t) prefix.size());
        }
    }
    CHECK(actual == expected);
    common_ze_row target(q.rbegin(), q.rend());
    path accepted;
    llama_token bonus = LLAMA_TOKEN_NULL;
    auto sample = [&](int32_t d) {
        bonus = common_ze_sample(seed, 77 + d, target);
        return bonus;
    };
    auto accept = [&](llama_token id) { accepted.push_back(id); };
    const int n = common_dtree_sampled_walk(rows, leaves, sample, accept, nullptr);
    CHECK(n >= 1 && n == (int) accepted.size());
    accepted.push_back(bonus);
    for (int d = 0; d <= n; ++d) {
        CHECK(accepted[d] == common_ze_sample(seed, 77 + d, q));
    }
    target = { { 71, 0, 0 }, { 999, 0, 1 } };
    CHECK(common_dtree_sampled_walk(rows, leaves, sample, accept, nullptr) == 0 && bonus == 999);
}

int main() {
    const float logits[] = { 0, 1 };
    auto scores = [&](int32_t, int32_t) { return logits; };
    const std::vector<path> baseline = { { 1, 1 } };
    CHECK(common_dtree_build_paths(2, 2, scores, 3, 3) == baseline);
    check_rng();
    CHECK(common_ze_sample(0, 0, common_ze_row(65, { 1, 0, 1 })) == LLAMA_TOKEN_NULL);
    for (float t : { 0.2f, 0.7f, 1.0f }) {
        check_distribution(2, t);
        check_distribution(64, t);
    }
    for (int seed = 0; seed < 100; ++seed) {
        check_tree(seed);
    }
    CHECK(common_dtree_build_paths(2, 2, scores, 3, 3) == baseline);
    puts("PASS test-spec-ze-tree");
}
