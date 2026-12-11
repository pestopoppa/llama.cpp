// [TAG_QSA_MULTI_SEQ] --kv-unified keeps the cells of every slot in one stream, at overlapping positions. The QSA
// indexer inputs built for it (llama_qsa_seq_map) must never mix the slots: a block may pool only the cells of the
// sequence that scores it, carry that sequence's position, and be closed to the others.

#include "../src/llama-memory-hybrid-idx.h"

#include <cmath>
#include <cstdio>
#include <map>
#include <set>
#include <vector>

static int g_fail = 0;

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); g_fail++; } } while (0)

static const float TAIL = 1e9f;

using ids  = std::vector<int32_t>;
using seqs = std::vector<llama_seq_id>;
using poss = std::vector<llama_pos>;

static void put(llama_kv_cells & cells, uint32_t j, llama_pos p, const seqs & ss) {
    cells.pos_set(j, p);
    for (const auto s : ss) {
        cells.seq_add(j, s);
    }
}

static llama_qsa_seq_map make(const llama_kv_cells & cells, uint32_t r, uint32_t n_kv, const seqs & q_seq, const poss & q_pos) {
    llama_qsa_seq_map map;
    map.build(cells, r, n_kv, q_seq, q_pos, false);
    return map;
}

// bias of every block for query q of sequence s
static std::vector<float> bias_row(const llama_qsa_seq_map & map, llama_seq_id s, llama_pos q) {
    const size_t k = map.seq_index(s);
    std::vector<float> res;
    for (uint32_t b = 0; b < map.n_blocks; ++b) {
        res.push_back(map.bias(k, b, map.tail_start(k, q)));
    }
    return res;
}

// compare every (query, cell) pair with the per-sequence definition. returns the number of cells forced visible by a fork
static size_t verify(const llama_kv_cells & cells, uint32_t r, uint32_t n_kv, const seqs & q_seq, const poss & q_pos) {
    const auto map = make(cells, r, n_kv, q_seq, q_pos);
    CHECK(map.n_blocks == (n_kv + r - 1)/r);

    size_t forced = 0;
    for (size_t i = 0; i < q_seq.size(); ++i) {
        const auto s    = q_seq[i];
        const auto q    = q_pos[i];
        const auto bias = bias_row(map, s, q);
        const llama_pos tail = (q + 1)/(llama_pos) r*(llama_pos) r;

        std::map<llama_pos, uint32_t> count;
        for (uint32_t j = 0; j < n_kv; ++j) {
            if (!cells.is_empty(j) && cells.seq_has(j, s)) {
                count[cells.pos_get(j)/(llama_pos) r]++;
            }
        }

        std::set<int32_t> own;
        for (uint32_t j = 0; j < n_kv; ++j) {
            const int32_t id = map.cell_blk[j];
            CHECK(id >= 0 && id < (int32_t) map.n_blocks);
            if (cells.is_empty(j) || !cells.seq_has(j, s)) {
                continue; // dropped by the attention mask
            }
            own.insert(id);

            const llama_pos p = cells.pos_get(j);
            const llama_pos b = p/(llama_pos) r;
            if (p > q) {
                continue; // dropped by the attention mask
            }

            const float want = p >= tail ? TAIL : (count[b] < r ? -INFINITY : 0.0f);
            if (bias[id] != want) {
                CHECK(bias[id] == TAIL); // never hidden, never scored with a foreign key
                forced++;
            }
            if (bias[id] == 0.0f) {
                CHECK(map.blk_pos[id] == b*(llama_pos) r);
                for (uint32_t t = 0; t < r; ++t) {
                    const int32_t c = map.blk_cells[id*r + t];
                    CHECK(cells.seq_has(c, s) && cells.pos_get(c) == b*(llama_pos) r + (llama_pos) t);
                }
            }
        }
        for (uint32_t b = 0; b < map.n_blocks; ++b) {
            CHECK(own.count((int32_t) b) || bias[b] == -INFINITY);
        }
    }
    return forced;
}

static void test_exact() {
    llama_kv_cells cells;
    cells.resize(16);
    for (int j = 0; j < 6; ++j) {
        put(cells, j, j, { 0 });
    }
    CHECK(!llama_qsa_multi_seq(cells));
    for (int j = 0; j < 8; ++j) {
        put(cells, 6 + j, j, { 1 });
    }
    CHECK(llama_qsa_multi_seq(cells));

    const auto map = make(cells, 4, 16, { 0, 1 }, { 5, 7 });
    CHECK(map.cell_blk  == (ids { 0, 0, 0, 0, 3, 3, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0 }));
    CHECK(map.blk_cells == (ids { 0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 4, 5, 4, 4 }));
    CHECK(map.blk_pos   == (ids { 0, 0, 4, 4 }));
    CHECK(bias_row(map, 0, 5) == (std::vector<float> { 0.0f, -INFINITY, -INFINITY, TAIL }));
    CHECK(bias_row(map, 1, 7) == (std::vector<float> { -INFINITY, 0.0f, 0.0f, -INFINITY }));
    CHECK(verify(cells, 4, 16, { 0, 1 }, { 5, 7 }) == 0);
}

// slots 0 and 1 both hold positions 0..4095, in alternating runs of cells
static void test_overlap() {
    const uint32_t r = 4, n = 4096;
    for (const uint32_t run : { 1u, 3u, 512u, 4096u }) {
        const uint32_t n_kv = 2*n + 256;
        llama_kv_cells cells;
        cells.resize(n_kv);
        uint32_t j = 0;
        for (uint32_t p0 = 0; p0 < n; p0 += run) {
            for (llama_seq_id s = 0; s < 2; ++s) {
                for (uint32_t p = p0; p < std::min(n, p0 + run); ++p) {
                    put(cells, j++, p, { s });
                }
            }
        }

        const auto map = make(cells, r, n_kv, { 0, 1 }, { (llama_pos) n - 1, (llama_pos) n - 1 });
        std::set<int32_t> blk[2], members[2];
        for (uint32_t c = 0; c < j; ++c) {
            const int32_t id = map.cell_blk[c];
            const auto    s  = cells.seq_get(c);
            blk[s].insert(id);
            for (uint32_t t = 0; t < r; ++t) {
                members[s].insert(map.blk_cells[id*r + t]);
            }
        }
        CHECK(blk[0].size() == n/r && blk[1].size() == n/r);
        CHECK(members[0].size() == n && members[1].size() == n);
        for (const auto id : blk[0])     { CHECK(!blk[1].count(id)); }
        for (const auto c  : members[0]) { CHECK(!members[1].count(c)); }

        // decode, and a prefill batch of slot 1 with slot 0 decoding
        CHECK(verify(cells, r, n_kv, { 0, 1 }, { (llama_pos) n - 1, (llama_pos) n - 1 }) == 0);
        CHECK(verify(cells, r, n_kv, { 0, 1, 1, 1, 1, 1 }, { (llama_pos) n - 1, 1024, 1025, 1026, 1027, 2047 }) == 0);
        // a slot decoding alone, the other one idle
        CHECK(verify(cells, r, n_kv, { 1 }, { (llama_pos) n - 1 }) == 0);

        // negative control: a map keyed on position alone gives slot 0 the keys of slot 1
        std::vector<llama_pos> pos(n_kv, -1);
        for (uint32_t c = 0; c < j; ++c) {
            pos[c] = cells.pos_get(c);
        }
        const uint32_t n_blocks = (n_kv + r - 1)/r;
        ids blk_cells(r*n_blocks), filled(n_blocks);
        CHECK(llama_qsa_idxk_map(r, n_blocks, pos.data(), n_kv, blk_cells.data(), filled.data()));
        size_t foreign = 0;
        for (uint32_t p = 0; p < n; ++p) {
            foreign += !cells.seq_has(blk_cells[p], 0);
        }
        CHECK(foreign == n);
    }
}

static void test_fork() {
    // both slots share positions 0..5, the fork is inside block 1
    {
        llama_kv_cells cells;
        cells.resize(16);
        for (int j = 0; j < 6; ++j) { put(cells, j,     j,     { 0, 1 }); }
        for (int j = 0; j < 2; ++j) { put(cells, 6 + j, 6 + j, { 0 }); }
        for (int j = 0; j < 4; ++j) { put(cells, 8 + j, 6 + j, { 1 }); }

        const auto map = make(cells, 4, 16, { 0, 1 }, { 7, 9 });
        CHECK(map.cell_blk  == (ids { 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 0, 0, 0, 0 }));
        CHECK(map.blk_cells == (ids { 0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 8, 9, 10, 11, 10, 10 }));
        CHECK(map.blk_pos   == (ids { 0, 4, 4, 8 }));
        CHECK(bias_row(map, 0, 7) == (std::vector<float> { 0.0f, 0.0f, -INFINITY, -INFINITY }));
        CHECK(bias_row(map, 1, 9) == (std::vector<float> { 0.0f, TAIL, 0.0f, TAIL }));
        CHECK(verify(cells, 4, 16, { 0, 1 }, { 7, 9 }) == 2); // the two shared cells of block 1

        // nothing is approximated when one of them runs alone
        CHECK(verify(cells, 4, 16, { 0 }, { 7 }) == 0);
        CHECK(verify(cells, 4, 16, { 1 }, { 9 }) == 0);
    }
    // slot 0 stops inside block 1, slot 1 completes it
    {
        llama_kv_cells cells;
        cells.resize(16);
        for (int j = 0; j < 6; ++j) { put(cells, j,     j,     { 0, 1 }); }
        for (int j = 0; j < 4; ++j) { put(cells, 6 + j, 6 + j, { 1 }); }

        const auto map = make(cells, 4, 16, { 0, 1 }, { 5, 9 });
        CHECK(map.cell_blk[4] == map.cell_blk[6]);
        CHECK(verify(cells, 4, 16, { 0, 1 }, { 5, 9 }) == 0);
    }
    // a fork on a block boundary: the prefix is stored once
    {
        const uint32_t n = 1024, n_kv = 2048;
        llama_kv_cells cells;
        cells.resize(n_kv);
        uint32_t j = 0;
        for (; j < n; ++j) {
            put(cells, j, j, { 0, 1, 2, 3 });
        }
        for (llama_seq_id s = 0; s < 4; ++s) {
            for (int p = 0; p < 101 + s; ++p) {
                put(cells, j++, n + p, { s });
            }
        }
        const seqs q_seq = { 0, 1, 2, 3 };
        const poss q_pos = { 1124, 1125, 1126, 1127 };
        CHECK(verify(cells, 4, n_kv, q_seq, q_pos) == 0);

        const auto map = make(cells, 4, n_kv, q_seq, q_pos);
        for (uint32_t c = 0; c < n; ++c) {
            CHECK(map.cell_blk[c] == (int32_t) c/4);
        }
    }
}

// more blocks than indices: the tails share the last one and stay separate through the mask
static void test_full() {
    llama_kv_cells cells;
    cells.resize(16);
    seqs q_seq;
    poss q_pos;
    for (llama_seq_id s = 0; s < 8; ++s) {
        put(cells, 2*s + 0, 0, { s });
        put(cells, 2*s + 1, 1, { s });
        q_seq.push_back(s);
        q_pos.push_back(1);
    }
    CHECK(verify(cells, 4, 16, q_seq, q_pos) == 0);

    // a full cache: complete blocks keep their own index
    cells.reset();
    const uint32_t len[] = { 5, 6, 5 };
    uint32_t j = 0;
    for (llama_seq_id s = 0; s < 3; ++s) {
        for (uint32_t p = 0; p < len[s]; ++p) {
            put(cells, j++, p, { s });
        }
    }
    CHECK(j == 16);
    CHECK(verify(cells, 4, 16, { 0, 1, 2 }, { 4, 5, 4 }) == 0);
}

int main() {
    test_exact();
    test_overlap();
    test_fork();
    test_full();

    printf("%s\n", g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}
