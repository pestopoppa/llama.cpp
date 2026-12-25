// DTREE-UNIFIED-GRAPH-AND-TOPK-D2H-1 (a): canonical chain-parent unification predicate.
#include "../src/llama-dtree-unified.h"

#include <cstdio>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

int main() {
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
    printf("test-dtree-unified-topk: OK\n");
    return 0;
}
