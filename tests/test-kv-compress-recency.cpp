// S8-c: recency reservation in the Expected-Attention KV eviction selection
#include "llama-kv-compress.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static int n_fail = 0;

#define CHECK(x) do { if (!(x)) { printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); n_fail++; } } while (0)

// the selection exactly as it was in db4588bf2
static std::vector<bool> prior_select(const std::vector<float> & scores, const llama_kv_compress_params & params) {
    const int n_kv = (int) scores.size();
    std::vector<bool> evict(n_kv, false);
    std::vector<float> sorted(scores.begin() + params.n_sink, scores.end());
    std::sort(sorted.begin(), sorted.end());
    const int n_evict = (int)(sorted.size() * params.compression_ratio);
    if (n_evict <= 0) return evict;
    const float threshold = sorted[std::min(n_evict, (int) sorted.size() - 1)];
    for (int p = params.n_sink; p < n_kv; p++) evict[p] = scores[p] < threshold;
    return evict;
}

static int count(const std::vector<bool> & v, int i0, int i1) {
    return (int) std::count(v.begin() + i0, v.begin() + i1, true);
}

// scores rising with age: the tail has the lowest scores
static std::vector<float> descending(int n) {
    std::vector<float> s(n);
    for (int i = 0; i < n; i++) s[i] = (float)(n - i);
    return s;
}

int main() {
    auto p = llama_kv_compress_default_params();
    CHECK(p.keep_recent == 0 && p.recency_ratio == 0.0f);

    // default == prior pure-score selection (incl. ties and extreme ratios)
    std::mt19937 rng(1);
    for (int it = 0; it < 2000; it++) {
        const int n = 1 + rng() % 200;
        std::vector<float> s(n);
        for (auto & v : s) v = (float)(rng() % (it % 2 ? 10 : 100000));
        p = llama_kv_compress_default_params();
        p.n_sink = rng() % (n + 1);
        p.compression_ratio = (float)(rng() % 11) / 10.0f;
        CHECK(llama_kv_compress_select(s, {}, p) == prior_select(s, p));
    }

    p = llama_kv_compress_default_params();
    p.n_sink = 4;
    p.compression_ratio = 0.5f;
    const auto s = descending(100); // 48 evicted, 52 kept

    // explicit keep_recent
    p.keep_recent = 10;
    auto e = llama_kv_compress_select(s, {}, p);
    CHECK(count(e, 0, 4) == 0);
    CHECK(count(e, 90, 100) == 0);
    CHECK(count(e, 0, 100) == 48);
    CHECK(e[89]);

    // ratio: 25% of 52 kept = 13
    p.keep_recent = 0;
    p.recency_ratio = 0.25f;
    CHECK(llama_kv_compress_n_recent(100, 4, 52, p) == 13);
    e = llama_kv_compress_select(s, {}, p);
    CHECK(count(e, 87, 100) == 0 && e[86] && count(e, 0, 100) == 48);

    // max(keep_recent, ratio)
    p.keep_recent = 20;
    CHECK(llama_kv_compress_n_recent(100, 4, 52, p) == 20);

    // n_sink + n_recent >= target_keep: the whole middle goes
    p.keep_recent = 1000;
    CHECK(llama_kv_compress_n_recent(100, 4, 52, p) == 48);
    e = llama_kv_compress_select(s, {}, p);
    CHECK(count(e, 0, 4) == 0 && count(e, 4, 52) == 48 && count(e, 52, 100) == 0);
    CHECK(llama_kv_compress_n_recent(100, 60, 52, p) == 0);

    // recency_ratio > 1
    p.keep_recent = 0;
    p.recency_ratio = 7.0f;
    CHECK(llama_kv_compress_n_recent(100, 4, 52, p) == 48);

    // negative and NaN values are OFF
    p.keep_recent = -5;
    p.recency_ratio = -1.0f;
    CHECK(llama_kv_compress_n_recent(100, 4, 52, p) == 0);
    CHECK(llama_kv_compress_select(s, {}, p) == prior_select(s, p));
    p.recency_ratio = NAN;
    CHECK(llama_kv_compress_select(s, {}, p) == prior_select(s, p));

    // n_kv <= target_keep (nothing to evict), n_sink >= n_kv, empty input
    p = llama_kv_compress_default_params();
    p.keep_recent = 5;
    p.compression_ratio = 0.0f;
    CHECK(count(llama_kv_compress_select(s, {}, p), 0, 100) == 0);
    p.compression_ratio = 0.5f;
    p.n_sink = 200;
    CHECK(count(llama_kv_compress_select(s, {}, p), 0, 100) == 0);
    CHECK(llama_kv_compress_select({}, {}, p).empty());

    // non-contiguous positions: the tail is the last N valid positions, holes are never selected
    p = llama_kv_compress_default_params();
    p.n_sink = 4;
    p.keep_recent = 10;
    std::vector<bool> valid(100, true);
    for (int i = 20; i < 100; i += 2) valid[i] = false; // 40 holes, 60 valid, 28 evicted
    valid[99] = false;                                  // 59 valid, 27 evicted
    e = llama_kv_compress_select(s, valid, p);
    int n_tail = 0, n_ev = 0;
    for (int i = 99; i >= 0; i--) {
        if (!valid[i]) { CHECK(!e[i]); continue; }
        if (n_tail < 10) { CHECK(!e[i]); n_tail++; }
        n_ev += e[i];
    }
    CHECK(n_ev == 27);

    printf("%s (%d failures)\n", n_fail ? "FAIL" : "PASS", n_fail);
    return n_fail ? 1 : 0;
}
