// DTREE-UNIFIED-GRAPH-AND-TOPK-D2H-1: (a) canonical chain-parent unification predicate,
// (b) PR #34666 compact top-9 D2H greedy pick with tie / rounding guard (bit-exact vs full-row argmax or fallback).
#include "llama.h"
#include "speculative-tree.h"
#include "../src/llama-dtree-unified.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

int main() {
    // (a)
    const int32_t chain[5] = { -1, 0, 1, 2, 3 };
    const int32_t tree[5]  = { -1, 0, 0, 1, 2 };
    CHECK(llama_dtree_is_canonical_chain(chain, 5));
    CHECK(!llama_dtree_is_canonical_chain(tree, 5));
    CHECK(llama_dtree_keep_chain_parents(true, false, 1, 5, chain));
    CHECK(!llama_dtree_keep_chain_parents(false, false, 1, 5, chain)); // default off: zero drift
    CHECK(!llama_dtree_keep_chain_parents(true, false, 1, 1, chain));  // single-token path untouched
    CHECK(!llama_dtree_keep_chain_parents(true, false, 2, 5, chain));  // multi-seq sets untouched
    CHECK(!llama_dtree_keep_chain_parents(true, true, 1, 5, tree));
    const int32_t cont[3] = { -1, -1, 1 };                              // chain continuing from earlier ubatch
    CHECK(!llama_dtree_keep_chain_parents(true, false, 1, 3, cont));

    // (b)
    const int32_t K = COMMON_DTREE_TOPK_D2H;
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> du(-8.0f, 8.0f);
    int64_t n_fast = 0, n_fb = 0, n_fb_benign = 0;
    for (int it = 0; it < 4000; ++it) {
        const int32_t nv = 16 + (int32_t) (rng() % 2000);
        std::vector<float> row(nv);
        for (auto & v : row) v = du(rng);
        const float mx = 9.0f;
        switch (it % 6) {
            case 0: break;                                               // unique max
            case 1: row[nv - 1] = mx; row[3] = mx; break;               // exact tie inside window
            case 2: for (int j = 0; j < K + 1; ++j) row[(j * 7) % nv] = mx; break; // ties overflow window
            case 3: row[5] = mx; row[nv / 2] = std::nextafter(mx, 0.0f); break;   // rounding near-tie
            case 4: for (int j = 0; j < K; ++j) row[(j * 11) % nv] = mx; break;   // exactly K ties
            case 5: for (auto & v : row) v = -INFINITY; row[2] = mx; break;       // -inf tail
        }
        llama_token ids[K]; float vals[K];
        common_dtree_topk_compact(row.data(), nv, K, ids, vals);
        const llama_token ref = common_dtree_row_argmax(row.data(), nv);
        const llama_token got = common_dtree_topk_argmax(ids, vals, K, 1e-6f * std::fabs(vals[0]));
        if (got == LLAMA_TOKEN_NULL) { if (it % 6 <= 1) fprintf(stderr, "fallback case %d: v0=%.9g v1=%.9g\n", it % 6, vals[0], vals[1]);
            ++n_fb;
            if (it % 6 <= 1) { ++n_fb_benign; CHECK(n_fb_benign <= 4); } // random near-ties (<=eps) may legitimately fall back
        } else {
            ++n_fast;
            CHECK(got == ref); // never a wrong pick
        }
    }
    // explicit fallbacks
    { llama_token ids[K]; float vals[K]; for (int j = 0; j < K; ++j) { ids[j] = j; vals[j] = NAN; }
      CHECK(common_dtree_topk_argmax(ids, vals, K, 0.0f) == LLAMA_TOKEN_NULL); }
    CHECK(n_fast > 0 && n_fb > 0);
    printf("test-dtree-unified-topk: OK fast=%lld fallback=%lld\n", (long long) n_fast, (long long) n_fb);
    return 0;
}
