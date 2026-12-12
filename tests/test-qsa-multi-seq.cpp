// [TAG_QSA_MULTI_SEQ] --kv-unified keeps the cells of every slot in one stream, at overlapping positions. The QSA
// indexer inputs built for it (llama_qsa_seq_map) must never mix the slots: a block may pool only the cells of the
// sequence that scores it, carry that sequence's position, and be closed to the others.

#include "../src/llama-memory-hybrid-idx.h"

#include "ggml-cpu.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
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

//
// [TAG_QSA_MULTI_SEQ_IDXK] llama_qsa_ms_cache: the cached map against the uncached build()
//

// a stream of cells plus everything llama_memory_hybrid_idx tells the cache about it
struct sim {
    uint32_t r;
    uint32_t n_kv;
    llama_kv_cells cells;
    llama_qsa_ms_log log;
    std::vector<uint64_t> kver;   // [n_kv] content version of the raw indexer key of each cell
    uint64_t n_writes = 0;

    // two caches fed the same events: A may patch, B always rebuilds; plus the pooled-row store of A
    llama_qsa_ms_cache a, b;
    std::vector<uint64_t> rows;   // [n_blocks] the "pooled row" the store holds at each index
    uint32_t gran = 1;
    uint64_t n_steps = 0, n_reused = 0;

    sim(uint32_t r, uint32_t n_kv) : r(r), n_kv(n_kv) {
        cells.resize(n_kv);
        kver.assign(n_kv, 0);
        rows.assign((n_kv + r - 1)/r, 0);
    }

    int32_t find_empty(uint32_t from = 0) const {
        for (uint32_t j = from; j < n_kv; ++j) {
            if (cells.is_empty(j)) {
                return (int32_t) j;
            }
        }
        return -1;
    }

    // one ubatch: token t of sequence q_seq[t] at position q_pos[t]; writes cells, logs them
    void write(const seqs & q_seq, const poss & q_pos, std::vector<uint32_t> idxs = {}) {
        if (idxs.empty()) {
            uint32_t from = 0;
            for (size_t i = 0; i < q_seq.size(); ++i) {
                const int32_t j = find_empty(from);
                CHECK(j >= 0);
                idxs.push_back((uint32_t) j);
                from = (uint32_t) j + 1;
            }
        }
        for (size_t i = 0; i < q_seq.size(); ++i) {
            const uint32_t j = idxs[i];
            if (!cells.is_empty(j)) {
                cells.rm(j);
            }
            put(cells, j, q_pos[i], { q_seq[i] });
            kver[j] = ++n_writes;
        }
        log.written(idxs.data(), idxs.size());
    }

    void seq_rm(llama_seq_id s, llama_pos p0, llama_pos p1) {
        if (p0 < 0) { p0 = 0; }
        if (p1 < 0) { p1 = INT_MAX; }
        for (uint32_t j = 0; j < n_kv; ++j) {
            if (!cells.is_empty(j) && cells.seq_has(j, s) && cells.pos_get(j) >= p0 && cells.pos_get(j) < p1) {
                cells.seq_rm(j, s);
            }
        }
        ++log.meta;
    }

    void seq_cp(llama_seq_id src, llama_seq_id dst) {
        for (uint32_t j = 0; j < n_kv; ++j) {
            if (!cells.is_empty(j) && cells.seq_has(j, src) && !cells.seq_has(j, dst)) {
                cells.seq_add(j, dst);
            }
        }
        ++log.meta;
    }

    // seq_add: positions move and the K is re-roped in place, so the memory resets the caches
    void seq_add(llama_seq_id s, llama_pos p0, llama_pos shift) {
        for (uint32_t j = 0; j < n_kv; ++j) {
            if (!cells.is_empty(j) && cells.seq_has(j, s) && cells.pos_get(j) >= p0) {
                cells.pos_add(j, shift);
                kver[j] = ++n_writes;
            }
        }
        ++log.data;
        a.reset();
        b.reset();
    }

    void clear() {
        cells.reset();
        ++log.data;
        a.reset();
        b.reset();
    }

    uint64_t row_of(const llama_qsa_seq_map & m, uint32_t id) const {
        uint64_t h = 1469598103934665603ull ^ (uint64_t) m.blk_pos[id];
        for (uint32_t t = 0; t < r; ++t) {
            const int32_t c = m.blk_cells[(size_t) id*r + t];
            h = (h ^ (uint64_t) c) * 1099511628211ull;
            h = (h ^ kver[c]) * 1099511628211ull;
        }
        return h;
    }

    // one query step: update the caches, run the "graph" on the store, check everything
    void step(const seqs & q_seq, const poss & q_pos, bool tree = false) {
        a.update(cells, log, r, n_kv, q_seq, q_pos, tree, true);
        b.update(cells, log, r, n_kv, q_seq, q_pos, tree, false);
        ++n_steps;

        // patching and rebuilding agree bit for bit
        CHECK(a.map.cell_blk  == b.map.cell_blk);
        CHECK(a.map.blk_cells == b.map.blk_cells);
        CHECK(a.map.blk_pos   == b.map.blk_pos);
        CHECK(a.map.rel       == b.map.rel);
        CHECK(a.map.seqs == b.map.seqs && a.map.cut == b.map.cut && a.map.n_blocks == b.map.n_blocks);
        CHECK(a.n_full == b.n_full && a.n_list == b.n_list && a.spill == b.spill && a.n_valid == b.n_valid);

        // with nothing kept, the layout is build()'s bit for bit
        llama_qsa_ms_cache fresh;
        fresh.update(cells, log, r, n_kv, q_seq, q_pos, tree);
        llama_qsa_seq_map ref;
        ref.build(cells, r, n_kv, q_seq, q_pos, tree);
        CHECK(fresh.map.cell_blk == ref.cell_blk && fresh.map.blk_cells == ref.blk_cells &&
              fresh.map.blk_pos == ref.blk_pos && fresh.map.rel == ref.rel);

        // Every cached row has build()'s index, cells, position and bias.
        CHECK(a.map.cell_blk == ref.cell_blk && a.map.blk_cells == ref.blk_cells &&
              a.map.blk_pos == ref.blk_pos && a.map.rel == ref.rel);
        const auto & m = a.map;
        for (size_t i = 0; i < q_seq.size(); ++i) {
            const size_t kr = ref.seq_index(q_seq[i]);
            const size_t km = m.seq_index(q_seq[i]);
            const llama_pos tr = ref.tail_start(kr, q_pos[i]);
            const llama_pos tm = m.tail_start(km, q_pos[i]);
            CHECK(tr == tm);
            for (uint32_t j = 0; j < n_kv; ++j) {
                if (cells.is_empty(j) || !cells.seq_has(j, q_seq[i])) {
                    continue;
                }
                const int32_t ir = ref.cell_blk[j], im = m.cell_blk[j];
                const float br = ref.bias(kr, (uint32_t) ir, tr), bm = m.bias(km, (uint32_t) im, tm);
                CHECK(br == bm);
                if (br != -INFINITY && bm != -INFINITY) {
                    CHECK(ref.blk_pos[ir] == m.blk_pos[im]);
                    CHECK(std::equal(ref.blk_cells.begin() + (size_t) ir*r, ref.blk_cells.begin() + (size_t) (ir + 1)*r,
                                     m.blk_cells.begin() + (size_t) im*r));
                }
            }
        }
        if (!tree) {
            verify(cells, r, n_kv, q_seq, q_pos); // build() itself stays exact
        }

        // the graph: rows [0, c) from the store, [c, n_blocks) recomputed and written back
        const uint32_t nb = m.n_blocks;
        rows.resize(nb, 0);
        const uint32_t c = a.spill ? 0 : llama_qsa_idxk_split(a.n_valid, nb, gran);
        for (uint32_t id = c; id < nb; ++id) {
            rows[id] = row_of(m, id);
        }
        n_reused += c;

        // SEV-1: every block some querying sequence can see carries the pooled key of its current cells, never a stale one
        for (uint32_t id = 0; id < nb; ++id) {
            bool seen = false;
            for (size_t k = 0; k < m.seqs.size(); ++k) {
                seen = seen || m.rel[k*nb + id] != llama_qsa_seq_map::FOREIGN;
            }
            if (seen) {
                CHECK(rows[id] == row_of(m, id));
                // and its cells are all of one sequence that sees it
                for (size_t k = 0; k < m.seqs.size(); ++k) {
                    if (m.rel[k*nb + id] == llama_qsa_seq_map::POOLED) {
                        for (uint32_t t = 0; t < r; ++t) {
                            CHECK(cells.seq_has(m.blk_cells[(size_t) id*r + t], m.seqs[k]));
                        }
                    }
                }
            } else {
                for (size_t k = 0; k < m.seqs.size(); ++k) {
                    CHECK(m.bias(k, id, INT_MAX) == -INFINITY);
                }
            }
        }

        a.commit(a.build);
        b.commit(b.build);

        // the memory trims the log to what the caches still need
        log.trim(std::min({ log.gen, a.need(), b.need() }));
    }

    // every sequence of ss appends one token at its next position
    void decode(const seqs & ss) {
        poss ps;
        for (const auto s : ss) {
            ps.push_back(cells.seq_pos_max(s) + 1);
        }
        write(ss, ps);
        step(ss, ps);
    }
};

static void test_cache_steady() {
    for (const uint32_t gran : { 1u, 4u }) {
        sim m(4, 1024);
        m.gran = gran;
        // 4 prompts of different lengths, prefilled one ubatch each, then decoded together
        const int len[4] = { 37, 64, 5, 90 };
        for (llama_seq_id s = 0; s < 4; ++s) {
            seqs ss;
            poss ps;
            for (int p = 0; p < len[s]; ++p) {
                ss.push_back(s);
                ps.push_back(p);
            }
            m.write(ss, ps);
            m.step(ss, ps);
        }
        for (int t = 0; t < 120; ++t) {
            m.decode({ 0, 1, 2, 3 });
        }
        CHECK(m.a.n_patch >= 100);
        CHECK(m.a.n_valid > 0);
        CHECK(m.n_reused > 0);
        printf("steady (gran %u): %llu patches, %llu rebuilds, %llu rows reused over %llu steps\n", gran,
                (unsigned long long) m.a.n_patch, (unsigned long long) m.a.n_rebuild,
                (unsigned long long) m.n_reused, (unsigned long long) m.n_steps);

        // An idle slot leaves the layout; unchanged leading blocks remain reusable.
        for (int t = 0; t < 20; ++t) {
            m.decode({ 0, 2, 3 });
        }
        CHECK(m.a.n_valid > 0);
        for (int t = 0; t < 20; ++t) {
            m.decode({ 0, 1, 2, 3 });
        }
        // a prefill ubatch of slot 1 with the others decoding (mixed queries)
        {
            seqs ss = { 0, 2, 3 };
            poss ps;
            for (const auto s : ss) { ps.push_back(m.cells.seq_pos_max(s) + 1); }
            const llama_pos p1 = m.cells.seq_pos_max(1) + 1;
            for (int i = 0; i < 9; ++i) { ss.push_back(1); ps.push_back(p1 + i); }
            m.write(ss, ps);
            m.step(ss, ps);
        }
        for (int t = 0; t < 10; ++t) {
            m.decode({ 0, 1, 2, 3 });
        }
    }
}

static void test_cache_fork() {
    for (const int n_prefix : { 37, 40 }) {   // a fork inside a block, then on a block boundary
        sim m(4, 512);
        seqs ss;
        poss ps;
        for (int p = 0; p < n_prefix; ++p) { ss.push_back(0); ps.push_back(p); }
        m.write(ss, ps);
        m.step(ss, ps);
        for (int t = 0; t < 3; ++t) {
            m.decode({ 0 });
        }
        // seq_cp the prefix to three more slots, then they diverge
        m.seq_rm(0, n_prefix, -1);
        for (llama_seq_id s = 1; s < 4; ++s) {
            m.seq_cp(0, s);
        }
        m.step({ 0, 1, 2, 3 }, { n_prefix - 1, n_prefix - 1, n_prefix - 1, n_prefix - 1 });
        for (int t = 0; t < 40; ++t) {
            m.decode({ 0, 1, 2, 3 });
        }
        // the shared prefix blocks are pooled once and stay POOLED for every slot
        const auto & mm = m.a.map;
        for (int32_t c = 0; c < n_prefix/4*4; c += 4) {
            const int32_t id = mm.cell_blk[c];
            for (size_t k = 0; k < mm.seqs.size(); ++k) {
                CHECK(mm.rel[k*mm.n_blocks + id] == llama_qsa_seq_map::POOLED);
            }
        }
        // a fork of a fork, mid decode
        m.seq_cp(2, 5);
        for (int t = 0; t < 10; ++t) {
            m.decode({ 0, 1, 2, 3, 5 });
        }
        CHECK(m.a.n_valid > 0);
    }
}

static void test_cache_evict() {
    sim m(4, 640);
    for (llama_seq_id s = 0; s < 4; ++s) {
        seqs ss;
        poss ps;
        for (int p = 0; p < 30 + 7*s; ++p) { ss.push_back(s); ps.push_back(p); }
        m.write(ss, ps);
        m.step(ss, ps);
    }
    for (int t = 0; t < 30; ++t) {
        m.decode({ 0, 1, 2, 3 });
    }

    // slot 1 finishes and is evicted; its freed cells are reused by a new request in slot 4
    m.seq_rm(1, -1, -1);
    for (int t = 0; t < 5; ++t) {
        m.decode({ 0, 2, 3 });
    }
    CHECK(m.a.n_valid > 0);
    {
        seqs ss;
        poss ps;
        for (int p = 0; p < 50; ++p) { ss.push_back(4); ps.push_back(p); }
        m.write(ss, ps); // first empty cells: the ones slot 1 left
        m.step(ss, ps);
    }
    for (int t = 0; t < 30; ++t) {
        m.decode({ 0, 2, 3, 4 });
    }

    // MTP-style rollback: slot 2 drops its last 6 tokens and re-decodes the same positions into the same cells
    {
        const llama_pos pm = m.cells.seq_pos_max(2);
        std::vector<uint32_t> idxs;
        poss ps;
        seqs ss;
        for (uint32_t j = 0; j < m.n_kv; ++j) {
            if (!m.cells.is_empty(j) && m.cells.seq_has(j, 2) && m.cells.pos_get(j) > pm - 6) {
                idxs.push_back(j);
                ps.push_back(m.cells.pos_get(j));
                ss.push_back(2);
            }
        }
        m.seq_rm(2, pm - 5, -1);
        m.step({ 0, 3 }, { m.cells.seq_pos_max(0), m.cells.seq_pos_max(3) });
        m.write(ss, ps, idxs);   // same cells, same positions, new keys
        m.step(ss, ps);
    }
    for (int t = 0; t < 10; ++t) {
        m.decode({ 0, 2, 3, 4 });
    }

    // a cell overwritten in place without a seq_rm (apply_ubatch over an occupied cell)
    {
        uint32_t j = 0;
        while (m.cells.is_empty(j) || !m.cells.seq_has(j, 0) || m.cells.pos_get(j) != 8) { ++j; }
        m.write({ 0 }, { 8 }, { j });
        m.step({ 0, 2, 3, 4 }, { m.cells.seq_pos_max(0), m.cells.seq_pos_max(2), m.cells.seq_pos_max(3), m.cells.seq_pos_max(4) });
    }

    // a full cache: the blocks run out of indices and the layout is compacted, then spills
    auto n_empty = [&]() {
        uint32_t n = 0;
        for (uint32_t j = 0; j < m.n_kv; ++j) { n += m.cells.is_empty(j); }
        return n;
    };
    while (n_empty() >= 4) {
        m.decode({ 0, 2, 3, 4 });
    }
    while (n_empty() >= 1) {
        m.decode({ 0 });
    }
    for (llama_seq_id s : { 0, 2, 3 }) {
        m.seq_rm(s, m.cells.seq_pos_max(s) - 2, -1);
    }
    m.step({ 0, 2, 3, 4 }, { m.cells.seq_pos_max(0), m.cells.seq_pos_max(2), m.cells.seq_pos_max(3), m.cells.seq_pos_max(4) });
    printf("evict: %llu patches, %llu rebuilds, %llu rows reused over %llu steps\n",
            (unsigned long long) m.a.n_patch, (unsigned long long) m.a.n_rebuild,
            (unsigned long long) m.n_reused, (unsigned long long) m.n_steps);
}

static void test_cache_shift_clear() {
    sim m(4, 512);
    for (llama_seq_id s = 0; s < 3; ++s) {
        seqs ss;
        poss ps;
        for (int p = 0; p < 41 + s; ++p) { ss.push_back(s); ps.push_back(p); }
        m.write(ss, ps);
        m.step(ss, ps);
    }
    for (int t = 0; t < 20; ++t) {
        m.decode({ 0, 1, 2 });
    }

    // context shift of slot 1: drop [4, 20), move the rest down by 16
    m.seq_rm(1, 4, 20);
    m.seq_add(1, 20, -16);
    CHECK(m.a.n_valid == 0);
    for (int t = 0; t < 20; ++t) {
        m.decode({ 0, 1, 2 });
    }
    CHECK(m.a.n_valid > 0);

    // an unlogged K rewrite (K-shift, stream copy, state read) drops every row but no layout
    ++m.log.data;
    m.decode({ 0, 1, 2 });
    for (int t = 0; t < 5; ++t) {
        m.decode({ 0, 1, 2 });
    }

    // a tree batch of slot 0 next to the others
    {
        const llama_pos p0 = m.cells.seq_pos_max(0) + 1;
        const seqs ss = { 0, 0, 0, 1, 2 };
        const poss ps = { p0, p0 + 1, p0 + 1, m.cells.seq_pos_max(1) + 1, m.cells.seq_pos_max(2) + 1 };
        m.write(ss, ps);
        m.step(ss, ps, true);
        m.seq_rm(0, p0 + 1, -1); // tree_accept drops a column
        m.decode({ 0, 1, 2 });
    }

    // clear, and start again
    m.clear();
    CHECK(m.a.n_valid == 0 && !m.a.have);
    for (llama_seq_id s = 0; s < 2; ++s) {
        seqs ss;
        poss ps;
        for (int p = 0; p < 13; ++p) { ss.push_back(s); ps.push_back(p); }
        m.write(ss, ps);
        m.step(ss, ps);
    }
    for (int t = 0; t < 30; ++t) {
        m.decode({ 0, 1 });
    }
    CHECK(m.a.n_valid > 0);
}

// The same pooling, norm, RoPE and copy operations as qwen4exp, using only the CPU.
static ggml_tensor * lifecycle_pool(ggml_context * ctx, const llama_qsa_seq_map & m,
        ggml_tensor * raw, ggml_tensor * weight, uint32_t c) {
    const uint32_t nr = m.n_blocks - c;
    ggml_tensor * bc = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, (int64_t) m.r*nr, 1);
    ggml_tensor * bp = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4*nr);
    std::copy(m.blk_cells.begin() + (size_t) c*m.r, m.blk_cells.end(), (int32_t *) bc->data);
    for (uint32_t sec = 0; sec < 4; ++sec) {
        std::copy(m.blk_pos.begin() + c, m.blk_pos.end(), (int32_t *) bp->data + sec*nr);
    }
    ggml_tensor * members = ggml_get_rows(ctx, raw, bc);
    members = ggml_reshape_4d(ctx, members, raw->ne[0], m.r, nr, 1);
    ggml_tensor * pooled = nullptr;
    for (uint32_t t = 0; t < m.r; ++t) {
        ggml_tensor * slice = ggml_cont(ctx, ggml_view_3d(ctx, members, raw->ne[0], nr, 1,
                members->nb[2], members->nb[3], t*members->nb[1]));
        pooled = pooled ? ggml_add(ctx, pooled, slice) : slice;
    }
    pooled = ggml_scale(ctx, pooled, 1.0f/m.r);
    pooled = ggml_reshape_3d(ctx, pooled, raw->ne[0], 1, nr);
    pooled = ggml_mul(ctx, ggml_rms_norm(ctx, pooled, 1e-6f), weight);
    int sections[4] = { 2, 1, 1, 0 };
    pooled = ggml_rope_multi(ctx, pooled, bp, nullptr, 8, sections, GGML_ROPE_TYPE_MROPE, 262144,
            10000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    return ggml_reshape_3d(ctx, pooled, raw->ne[0], nr, 1);
}

// Model the persistent idxk_rows buffer and the runtime's single/multi/short-skip dispatch.
struct lifecycle_sim : sim {
    static constexpr uint32_t dim = 8;
    std::vector<float> idxk_rows;
    llama_qsa_idxk_validity position;
    uint64_t checked = 0, skips = 0, single = 0, multi = 0;
    uint32_t last_nk = 0;
    bool grew = false, shrank = false;

    lifecycle_sim(uint32_t r, uint32_t capacity) : sim(r, capacity), idxk_rows((size_t) dim*capacity/r, 0) {
        gran = 64;
        position.r = r;
    }

    void compute(const llama_qsa_seq_map & m, const llama_qsa_seq_map & ref, uint32_t c, uint32_t nk) {
        ggml_context_ptr ctx(ggml_init({ 48*1024*1024, nullptr, false }));
        CHECK(ctx != nullptr);
        ggml_tensor * raw = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, dim, nk, 1);
        ggml_tensor * weight = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, dim);
        ggml_tensor * store = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, dim, m.n_blocks, 1);
        for (uint32_t j = 0; j < nk; ++j) {
            for (uint32_t d = 0; d < dim; ++d) {
                ((float *) raw->data)[(size_t) j*dim + d] =
                    ((int32_t) ((kver[j]*17 + d*31)%257) - 128)*0.03125f;
            }
        }
        for (uint32_t d = 0; d < dim; ++d) { ((float *) weight->data)[d] = 0.5f + d*0.125f; }
        std::memcpy(store->data, idxk_rows.data(), ggml_nbytes(store));
        ggml_cgraph * graph = ggml_new_graph(ctx.get());
        ggml_tensor * tail = lifecycle_pool(ctx.get(), m, raw, weight, c);
        ggml_tensor * dst = ggml_view_3d(ctx.get(), store, dim, m.n_blocks - c, 1,
                store->nb[1], store->nb[2], c*store->nb[1]);
        ggml_build_forward_expand(graph, ggml_cpy(ctx.get(), tail, dst));
        ggml_tensor * full = lifecycle_pool(ctx.get(), ref, raw, weight, 0);
        ggml_build_forward_expand(graph, full);
        CHECK(ggml_graph_compute_with_ctx(ctx.get(), graph, 1) == GGML_STATUS_SUCCESS);
        std::memcpy(idxk_rows.data(), store->data, ggml_nbytes(store));
        for (uint32_t id = 0; id < m.n_blocks; ++id) {
            CHECK(std::memcmp(idxk_rows.data() + (size_t) id*dim,
                    (const float *) full->data + (size_t) id*dim, dim*sizeof(float)) == 0);
            ++checked;
        }
        n_reused += c;
    }

    void run(const seqs & ss, const poss & ps) {
        const uint32_t high = cells.used_max_p1();
        const uint32_t nk = std::min(n_kv, std::max(256u, (high + 255)/256*256));
        grew = grew || nk > last_nk;
        shrank = shrank || nk < last_nk;
        last_nk = nk;
        const llama_pos min_pos = *std::min_element(ps.begin(), ps.end());
        position.on_write(min_pos);
        if (nk <= 2048) { ++skips; return; } // no pooled-row copy or commit
        if (!llama_qsa_multi_seq(cells)) {
            ++single;
            a.drop_rows();
            llama_qsa_seq_map m;
            m.r = r;
            m.n_blocks = (nk + r - 1)/r;
            m.blk_cells.resize((size_t) r*m.n_blocks);
            m.blk_pos.resize(m.n_blocks);
            ids filled(m.n_blocks);
            poss cp(nk, -1);
            for (uint32_t j = 0; j < nk; ++j) {
                if (!cells.is_empty(j)) { cp[j] = cells.pos_get(j); }
            }
            CHECK(llama_qsa_idxk_map(r, m.n_blocks, cp.data(), nk, m.blk_cells.data(), filled.data()));
            for (uint32_t id = 0; id < m.n_blocks; ++id) { m.blk_pos[id] = id*r; }
            const uint32_t c = llama_qsa_idxk_split(
                    position.n_reusable(m.blk_cells.data(), filled.data(), m.n_blocks), m.n_blocks, gran);
            compute(m, m, c, nk);
            position.commit(m.blk_cells.data(), filled.data(), m.n_blocks, min_pos);
            return;
        }
        ++multi;
        a.update(cells, log, r, nk, ss, ps, false);
        const auto & m = a.map;
        const uint64_t build = a.build;
        const uint32_t c = a.spill ? 0 : llama_qsa_idxk_split(a.n_valid, m.n_blocks, gran);
        position.reset();
        // set_input_qsa calls update again after get_idxk_plan, without changing its build or split.
        a.update(cells, log, r, nk, ss, ps, false);
        CHECK(build == a.build);
        llama_qsa_seq_map ref;
        ref.build(cells, r, nk, ss, ps, false);
        CHECK(m.cell_blk == ref.cell_blk && m.blk_cells == ref.blk_cells &&
              m.blk_pos == ref.blk_pos && m.rel == ref.rel);
        compute(m, ref, c, nk);
        a.commit(build);
        log.trim(std::min(log.gen, a.need()));
    }

    void append(llama_seq_id seq, uint32_t n) {
        seqs ss(n, seq);
        poss ps;
        const llama_pos start = cells.seq_pos_max(seq) + 1;
        for (uint32_t i = 0; i < n; ++i) { ps.push_back(start + i); }
        write(ss, ps);
        run(ss, ps);
    }

    void concurrent(uint32_t ns) {
        seqs ss;
        poss ps;
        for (uint32_t seq = 0; seq < ns; ++seq) {
            ss.push_back(seq);
            ps.push_back(cells.seq_pos_max(seq) + 1);
        }
        write(ss, ps);
        run(ss, ps);
    }

    void steady(uint32_t ns) {
        const uint64_t before = n_reused, rows_before = checked;
        for (int i = 0; i < 32; ++i) { concurrent(ns); }
        CHECK((n_reused - before)*100 > (checked - rows_before)*90);
        CHECK(a.n_patch > 0);
    }
};

static void test_cache_live_lifecycles() {
    for (const uint32_t r : { 4u, 16u }) {
        lifecycle_sim fresh(r, 16384);
        for (llama_seq_id seq = 0; seq < 2; ++seq) {
            for (int i = 0; i < 12; ++i) { fresh.append(seq, 512); }
            fresh.append(seq, 1);
            CHECK(seq ? llama_qsa_multi_seq(fresh.cells) : !llama_qsa_multi_seq(fresh.cells));
        }
        fresh.concurrent(2);
        fresh.steady(2);
        CHECK(fresh.skips > 0 && fresh.single > 0 && fresh.multi > 0 && fresh.grew);
        printf("fresh 2x6144 (ratio %u): %llu F32 rows bit-exact, %llu reused\n", r,
                (unsigned long long) fresh.checked, (unsigned long long) fresh.n_reused);

        for (const bool remove_all : { false, true }) {
            lifecycle_sim replace(r, 73728);
            for (llama_seq_id seq = 0; seq < 4; ++seq) {
                for (int i = 0; i < 16; ++i) { replace.append(seq, 512); }
                replace.append(seq, 1);
            }
            replace.concurrent(4);
            if (remove_all) {
                for (llama_seq_id seq = 0; seq < 4; ++seq) { replace.seq_rm(seq, -1, -1); }
            }
            for (llama_seq_id seq = 0; seq < 4; ++seq) {
                if (!remove_all) { replace.seq_rm(seq, -1, -1); }
                for (int i = 0; i < 32; ++i) { replace.append(seq, 512); }
                replace.append(seq, 1);
            }
            replace.concurrent(4);
            replace.steady(4);
            CHECK(replace.grew && (!remove_all || replace.shrank));
            printf("replace 4x8192 -> 4x16384 (%s, ratio %u): %llu F32 rows bit-exact, %llu reused\n",
                    remove_all ? "remove all" : "per slot", r,
                    (unsigned long long) replace.checked, (unsigned long long) replace.n_reused);
        }
    }
}

static void test_cache_row_order() {
    sim m(4, 256);
    m.write({ 0, 0, 0, 1, 1, 1, 1 }, { 0, 1, 2, 0, 1, 2, 3 });
    m.step({ 0, 1 }, { 2, 3 });
    CHECK(m.a.map.blk_cells[0] == 3);
    // Completing an earlier partial block inserts it before the old complete prefix.
    m.write({ 0 }, { 3 });
    m.step({ 0, 1 }, { 3, 3 });
    CHECK(m.a.map.blk_cells[0] == 0 && m.a.n_fixed == 0);

    // An intervening position-keyed copy must prevent an old multi-sequence plan from committing.
    const uint64_t build = m.a.build;
    m.a.drop_rows();
    m.b.drop_rows();
    m.a.commit(build);
    CHECK(m.a.n_valid == 0);
    m.a.update(m.cells, m.log, m.r, m.n_kv, { 0, 1 }, { 3, 3 }, false);
    CHECK(m.a.build != build);
    m.step({ 0, 1 }, { 3, 3 });

    // A replacement may reuse exactly the same physical cells, positions and layout with different keys.
    lifecycle_sim rewrite(4, 8192);
    for (llama_seq_id seq = 0; seq < 2; ++seq) {
        for (int i = 0; i < 6; ++i) { rewrite.append(seq, 512); }
    }
    rewrite.concurrent(2);
    std::vector<uint32_t> idxs;
    seqs ss;
    poss ps;
    for (uint32_t j = 0; j < rewrite.n_kv; ++j) {
        if (!rewrite.cells.is_empty(j) && rewrite.cells.seq_has(j, 1) && rewrite.cells.pos_get(j) < 512) {
            idxs.push_back(j);
            ss.push_back(1);
            ps.push_back(rewrite.cells.pos_get(j));
        }
    }
    const auto old_cells = rewrite.a.map.blk_cells;
    const auto old_pos = rewrite.a.map.blk_pos;
    rewrite.seq_rm(1, 0, 512);
    rewrite.write(ss, ps, idxs);
    rewrite.run({ 0, 1 }, { rewrite.cells.seq_pos_max(0), rewrite.cells.seq_pos_max(1) });
    CHECK(old_cells == rewrite.a.map.blk_cells && old_pos == rewrite.a.map.blk_pos);
    printf("same-cell replacement: %llu F32 rows bit-exact\n", (unsigned long long) rewrite.checked);
}

// the log keeps exactly what the caches need, and says so when it cannot
static void test_log() {
    llama_qsa_ms_log log;
    const uint32_t a[] = { 1, 2 }, b[] = { 3 };
    log.written(a, 2);
    log.written(b, 1);
    std::vector<int32_t> got;
    CHECK(log.since(0, [&](int32_t c) { got.push_back(c); }) && got == (ids { 1, 2, 3 }));
    got.clear();
    CHECK(log.since(1, [&](int32_t c) { got.push_back(c); }) && got == (ids { 3 }));
    log.trim(1);
    CHECK(!log.since(0, [](int32_t) {}));
    got.clear();
    CHECK(log.since(1, [&](int32_t c) { got.push_back(c); }) && got == (ids { 3 }));
}

int main() {
    test_exact();
    test_overlap();
    test_fork();
    test_full();
    test_cache_live_lifecycles();
    test_cache_row_order();
    test_log();
    test_cache_steady();
    test_cache_fork();
    test_cache_evict();
    test_cache_shift_clear();

    printf("%s\n", g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}
