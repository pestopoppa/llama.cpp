#pragma once

#include "llama-kv-cells.h"
#include "llama-memory-hybrid.h"
#include "llama-qsa-idxk-cache.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <memory>
#include <vector>

// [TAG_QSA_IDXK_CACHE] persistent pooled indexer keys (LLAMA_QSA_IDXK_CACHE=1), see llama-qsa-idxk-cache.h
struct llama_qsa_idxk_store {
    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> ctxs_bufs;

    std::map<int32_t, ggml_tensor *> rows;   // il -> F32 [idx_dim, ceil(kv_size/ratio), n_stream], post-rope rows
    std::map<uint32_t, int32_t>      n_layers;   // ratio -> layers holding rows for it
    std::map<uint32_t, std::vector<llama_qsa_idxk_validity>> state;   // ratio -> per absolute stream

    void reset_all() {
        for (auto & it : state) {
            for (auto & v : it.second) {
                v.reset();
            }
        }
    }

    // positions >= p_min of stream strm (every stream if strm < 0) were written or removed
    void on_write(int32_t strm, llama_pos p_min) {
        for (auto & it : state) {
            for (size_t s = 0; s < it.second.size(); ++s) {
                if (strm < 0 || (size_t) strm == s) {
                    it.second[s].on_write(p_min);
                }
            }
        }
    }
};

// [TAG_QSA_MULTI_SEQ] true if the cells of one stream hold more than one sequence (--kv-unified with several live slots)
static inline bool llama_qsa_multi_seq(const llama_kv_cells & cells) {
    int n = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (cells.seq_pos_max(s) >= 0 && ++n > 1) {
            return true;
        }
    }
    return false;
}

// [TAG_QSA_MULTI_SEQ] QSA block map of a stream shared by several sequences. Positions repeat across the sequences, so a
// block is a (sequence, position/ratio) pair and gets an index of its own; its position goes in blk_pos.
//   - only the sequences that query in this ubatch get blocks. Cells of the others stay at index 0: the attention mask
//     makes them -inf for every query.
//   - a block made of the same cells in several sequences (a shared prefix) is stored once.
//   - a fork inside a block leaves shared cells in blocks with different members, but a cell has one index. The cell goes
//     with the first sequence whose block is complete; the others always see it, as they see the incomplete tail.
//   - at most floor(n_kv/ratio) blocks are complete unless forks split them, so those fit. If the incomplete ones do not,
//     they share the last index, always visible: exact for tails, and the mask still separates the sequences.
struct llama_qsa_seq_map {
    enum relation : uint8_t {
        FOREIGN = 0, // the sequence has no cell at this index
        POOLED,      // the pooled key is the sequence's own block
        PARTIAL,     // the block is incomplete for the sequence
        FORCED,      // always visible to the sequence: split by a fork, or the shared last index
    };

    uint32_t r        = 0;
    uint32_t n_blocks = 0;

    std::vector<llama_seq_id> seqs;      // the querying sequences
    std::vector<llama_pos>    cut;       // [seqs] first unpooled position of a tree batch, INT_MAX otherwise
    std::vector<int32_t>      cell_blk;  // [n_kv]
    std::vector<int32_t>      blk_cells; // [r*n_blocks]
    std::vector<int32_t>      blk_pos;   // [n_blocks] position of the first token
    std::vector<uint8_t>      rel;       // [seqs*n_blocks]

    void build(const llama_kv_cells & cells, uint32_t ratio, uint32_t n_kv,
            const std::vector<llama_seq_id> & q_seq, const std::vector<llama_pos> & q_pos, bool tree) {
        r        = ratio;
        n_blocks = (n_kv + r - 1)/r;

        seqs.clear();
        cut.clear();
        for (size_t i = 0; i < q_seq.size(); ++i) {
            const size_t k = seq_index(q_seq[i]);
            if (k == seqs.size()) {
                seqs.push_back(q_seq[i]);
                cut.push_back(INT_MAX);
            }
            if (tree) {
                cut[k] = std::min<llama_pos>(cut[k], q_pos[i]/(llama_pos) r*(llama_pos) r);
            }
        }

        cell_blk .assign(n_kv, 0);
        blk_cells.assign((size_t) r*n_blocks, 0);
        blk_pos  .assign(n_blocks, 0);
        rel      .assign(seqs.size()*n_blocks, FOREIGN);

        // every sequence's own view: the cell in each slot of each of its blocks
        struct view {
            std::vector<int32_t> slots; // [r*n] -1 where there is no cell
            std::vector<int32_t> count; // [n]
            std::vector<int32_t> id;    // [n] block index, -1 if unused
        };
        std::vector<view> views(seqs.size());
        for (size_t k = 0; k < seqs.size(); ++k) {
            const size_t n = (size_t) std::max<llama_pos>(cells.seq_pos_max(seqs[k]), 0)/r + 1;
            views[k].slots.assign(n*r, -1);
            views[k].count.assign(n, 0);
            views[k].id   .assign(n, -1);
        }
        for (uint32_t j = 0; j < n_kv; ++j) {
            if (cells.is_empty(j)) {
                continue;
            }
            const llama_pos p = cells.pos_get(j);
            for (size_t k = 0; k < seqs.size(); ++k) {
                if (p < cut[k] && cells.seq_has(j, seqs[k])) {
                    views[k].slots[p]    = (int32_t) j; // slot p%r of block p/r
                    views[k].count[p/r] += 1;
                }
            }
        }

        // the sequence each cell is indexed under, and the blocks that takes
        struct block {
            size_t  k;
            int32_t b;
            int32_t j; // one of its cells
        };
        std::vector<block>   full, part;
        std::vector<int32_t> home(n_kv, -1);
        for (uint32_t j = 0; j < n_kv; ++j) {
            if (cells.is_empty(j)) {
                continue;
            }
            const int32_t b = cells.pos_get(j)/(llama_pos) r;
            for (size_t k = 0; k < seqs.size(); ++k) {
                if (!cells.seq_has(j, seqs[k])) {
                    continue;
                }
                const bool complete = views[k].count[b] >= (int32_t) r;
                if (home[j] < 0 || complete) {
                    home[j] = (int32_t) k;
                }
                if (complete) {
                    break;
                }
            }
            if (home[j] < 0) {
                continue;
            }
            view & v = views[home[j]];
            if (v.id[b] < 0) {
                v.id[b] = 0; // listed, numbered below
                (v.count[b] >= (int32_t) r ? full : part).push_back({ (size_t) home[j], b, (int32_t) j });
            }
        }

        // complete blocks first: they are the ones that need an index of their own
        full.insert(full.end(), part.begin(), part.end());
        const bool spill = full.size() > n_blocks;
        for (size_t i = 0; i < full.size(); ++i) {
            const block & e = full[i];
            view & v = views[e.k];

            const bool last = spill && i >= n_blocks - 1;
            const uint32_t id = last ? n_blocks - 1 : (uint32_t) i;
            v.id[e.b] = (int32_t) id;
            if (last && i != n_blocks - 1) {
                continue;
            }
            blk_pos[id] = e.b*(int32_t) r;
            for (uint32_t t = 0; t < r; ++t) {
                const int32_t c = v.slots[(size_t) e.b*r + t];
                blk_cells[(size_t) id*r + t] = c < 0 || last ? e.j : c; // never a cell of another sequence
            }
        }

        for (uint32_t j = 0; j < n_kv; ++j) {
            if (home[j] < 0) {
                continue;
            }
            const int32_t b  = cells.pos_get(j)/(llama_pos) r;
            const view &  h  = views[home[j]];
            const int32_t id = h.id[b];
            cell_blk[j] = id;
            for (size_t k = 0; k < seqs.size(); ++k) {
                uint8_t & x = rel[k*n_blocks + id];
                if (x != FOREIGN || !cells.seq_has(j, seqs[k])) {
                    continue;
                }
                const view & v = views[k];
                if (spill && id == (int32_t) n_blocks - 1) {
                    x = FORCED;
                } else if (v.count[b] < (int32_t) r) {
                    x = PARTIAL;
                } else if (v.count[b] == h.count[b] && std::equal(v.slots.begin() + (size_t) b*r,
                            v.slots.begin() + (size_t) (b + 1)*r, h.slots.begin() + (size_t) b*r)) {
                    x = POOLED;
                } else {
                    x = FORCED;
                }
            }
        }
    }

    // index of a sequence in seqs, seqs.size() if it is not there
    size_t seq_index(llama_seq_id seq) const {
        return std::find(seqs.begin(), seqs.end(), seq) - seqs.begin();
    }

    // first position that is always visible to a query at q of sequence seqs[k]
    llama_pos tail_start(size_t k, llama_pos q) const {
        return std::min<llama_pos>((q + 1)/(llama_pos) r*(llama_pos) r, cut[k]);
    }

    // bias of block b, for a query of sequence seqs[k] whose tail starts at tail
    // finite where visible, so it can never meet a -inf and produce a nan
    float bias(size_t k, uint32_t b, llama_pos tail) const {
        const uint8_t x = rel[k*n_blocks + b];
        if (x == FOREIGN) {
            return -INFINITY;
        }
        if (x == FORCED || blk_pos[b] >= tail) {
            return 1e9f;
        }
        return x == POOLED ? 0.0f : -INFINITY;
    }
};

// [TAG_QSA_MULTI_SEQ_IDXK] LLAMA_QSA_MULTI_SEQ_IDXK_CACHE (default 1; 0 = the uncached multi-sequence path: a full
// llama_qsa_seq_map::build per ubatch and ratio, and no pooled-key reuse while a stream holds several sequences)
static inline bool llama_qsa_multi_seq_idxk_cache_enabled() {
    static const bool enabled = [] {
        const char * e = std::getenv("LLAMA_QSA_MULTI_SEQ_IDXK_CACHE");
        return e == nullptr || e[0] == 0 || std::atoi(e) != 0;
    }();
    return enabled;
}

// [TAG_QSA_MULTI_SEQ_IDXK] what happened to the indexer cells of the stream since some point:
//   - every K write of a ubatch is logged cell by cell (llama_kv_cache::write_observer::on_cells_written)
//   - data: K rewritten in place without a log entry (clear, K-shift, stream copy, cell rewrite, state read)
//   - meta: cell metadata changed without a K write (seq_rm, seq_cp, tree_accept)
struct llama_qsa_ms_log {
    uint64_t gen   = 0;   // last logged write
    uint64_t floor = 0;   // every write after floor is in entries
    uint64_t data  = 0;
    uint64_t meta  = 0;
    std::vector<std::pair<uint64_t, int32_t>> entries;   // (gen, cell), in gen order

    static constexpr size_t cap = (size_t) 1 << 20;

    void written(const uint32_t * idxs, size_t n) {
        ++gen;
        if (entries.size() + n > cap) {
            entries.clear();
            floor = gen - 1;
        }
        if (n > cap) {
            floor = gen;
            return;
        }
        for (size_t i = 0; i < n; ++i) {
            entries.emplace_back(gen, (int32_t) idxs[i]);
        }
    }

    // f(cell) for every cell written after g; false if the log no longer reaches back to g
    template<typename F>
    bool since(uint64_t g, F && f) const {
        if (g < floor) {
            return false;
        }
        auto it = std::upper_bound(entries.begin(), entries.end(), g,
                [](uint64_t v, const std::pair<uint64_t, int32_t> & e) { return v < e.first; });
        for (; it != entries.end(); ++it) {
            f(it->second);
        }
        return true;
    }

    // nobody needs the writes up to g any more
    void trim(uint64_t g) {
        if (g <= floor) {
            return;
        }
        auto it = std::upper_bound(entries.begin(), entries.end(), g,
                [](uint64_t v, const std::pair<uint64_t, int32_t> & e) { return v < e.first; });
        entries.erase(entries.begin(), it);
        floor = g;
    }
};

// [TAG_QSA_MULTI_SEQ_IDXK] llama_qsa_seq_map kept across ubatches, for one ratio of a stream shared by several sequences.
//
// Keep build()'s complete-block-first cell order, including across changes of querying sequences and KV window size.
// A cached prefix survives only while every row has the same cells and position at the same index.
//
// Two ways to update:
//   - patch: when only appends happened (every logged cell was empty, now holds one querying sequence, and lands in a
//     block with no shared cell), only the new cells and the blocks past n_full are touched;
//   - rebuild: anything else, the full scan of build() and validation of the cached prefix.
// Both produce build()'s layout (tests/test-qsa-multi-seq.cpp checks that bit for bit).
//
// Pooled rows: rows [0, n_valid) of the idxk store hold the pooled key of the block at that index, computed after
// every K write up to valid_gen. A row stays valid while its block keeps its index and none of its cells is
// written again; a reset, an unlogged K rewrite (log.data) or a position-keyed write of the store drops them all.
struct llama_qsa_ms_cache {
    static constexpr int32_t UNUSED = -1;

    llama_qsa_seq_map map;

    bool     have  = false;
    bool     spill = false;
    uint64_t build = 0;            // changes with every new layout
    uint64_t gen = 0, data = 0, meta = 0;   // log state the layout reflects
    uint32_t n_kv   = 0;
    uint32_t n_fixed = 0;
    uint32_t n_full = 0;
    uint32_t n_list = 0;

    std::vector<std::vector<int32_t>> slots;   // [seqs][r*n] cell of each position of each block, -1 where none
    std::vector<std::vector<int32_t>> count;   // [seqs][n]
    std::vector<std::vector<int32_t>> vid;     // [seqs][n] index of the sequence's own listed block, -1 if none
    std::vector<int32_t>   home;    // [n_kv] the sequence a cell is indexed under, -1 if none
    std::vector<llama_pos> cpos;    // [n_kv] position at the last update, -1 for an empty cell
    std::vector<uint8_t>   shared;  // [n_kv] the cell is in more than one querying sequence
    std::vector<int32_t>   blk_k;   // [n_blocks] home sequence of the block at an index, or UNUSED
    std::vector<int32_t>   blk_b;   // [n_blocks]
    std::vector<int32_t>   blk_j;   // [n_blocks] the cell it was listed at (the filler of an incomplete block)

    uint32_t n_valid   = 0;
    uint64_t valid_gen = 0;

    uint64_t n_patch = 0, n_rebuild = 0;   // stats

    void reset() {
        have    = false;
        n_valid = 0;
        ++build;
    }

    void drop_rows() {
        n_valid = 0;
        ++build;
    }

    // the rows the step of layout b computed are in the store now
    void commit(uint64_t b) {
        if (have && b == build && !spill) {
            n_valid   = n_full;
            valid_gen = gen;
        }
    }

    // the earliest log entry this cache still needs
    uint64_t need() const {
        uint64_t g = UINT64_MAX;
        if (have) {
            g = gen;
        }
        if (n_valid > 0) {
            g = std::min(g, valid_gen);
        }
        return g;
    }

    void update(const llama_kv_cells & cells, const llama_qsa_ms_log & log, uint32_t r, uint32_t n_kv_cur,
            const std::vector<llama_seq_id> & q_seq, const std::vector<llama_pos> & q_pos, bool tree, bool fast = true) {
        std::vector<llama_seq_id> seqs;
        std::vector<llama_pos>    cut;
        for (size_t i = 0; i < q_seq.size(); ++i) {
            const size_t k = std::find(seqs.begin(), seqs.end(), q_seq[i]) - seqs.begin();
            if (k == seqs.size()) {
                seqs.push_back(q_seq[i]);
                cut.push_back(INT_MAX);
            }
            if (tree) {
                cut[k] = std::min<llama_pos>(cut[k], q_pos[i]/(llama_pos) r*(llama_pos) r);
            }
        }

        const bool same = have && map.r == r && n_kv == n_kv_cur && map.seqs == seqs && map.cut == cut &&
            data == log.data && meta == log.meta;
        if (same && gen == log.gen) {
            return; // nothing changed since the last update
        }

        if (!have || data != log.data) {
            n_valid = 0;
        }

        if (!(fast && same && !tree && !spill && patch(cells, log))) {
            rebuild(cells, r, n_kv_cur, seqs, cut);
        }

        // a row whose cells were written after it was computed is stale, and so is every row after it
        if (n_valid > 0) {
            const bool ok = log.since(valid_gen, [&](int32_t c) {
                if (c < 0 || (uint32_t) c >= n_kv || cells.is_empty(c)) {
                    return;
                }
                const llama_pos p = cells.pos_get(c);
                for (size_t k = 0; k < map.seqs.size(); ++k) {
                    if (p >= map.cut[k] || !cells.seq_has(c, map.seqs[k])) {
                        continue;
                    }
                    const size_t b = (size_t) (p/(llama_pos) r);
                    if (b < vid[k].size() && vid[k][b] >= 0) {
                        n_valid = std::min<uint32_t>(n_valid, (uint32_t) vid[k][b]);
                    }
                }
            });
            if (!ok) {
                n_valid = 0;
            }
        }

        have = true;
        gen  = log.gen;
        data = log.data;
        meta = log.meta;
        ++build;
    }

private:
    struct block {
        size_t  k;
        int32_t b;
        int32_t j;
    };

    // See llama_qsa_seq_map::build; retain the state needed to patch appends and validate cached rows.
    void rebuild(const llama_kv_cells & cells, uint32_t r, uint32_t n_kv_cur,
            const std::vector<llama_seq_id> & seqs, const std::vector<llama_pos> & cut) {
        ++n_rebuild;

        const uint32_t n_blocks = (n_kv_cur + r - 1)/r;

        // Retain row identities only to validate the unchanged prefix of the canonical layout.
        uint32_t n_pin = 0;
        std::vector<int32_t> old_cells, old_pos;
        if (have && !spill && map.r == r) {
            n_pin = std::min(n_full, n_blocks);
            old_cells.assign(map.blk_cells.begin(), map.blk_cells.begin() + (size_t) r*n_pin);
            old_pos  .assign(map.blk_pos.begin(),   map.blk_pos.begin() + n_pin);
        }

        n_kv         = n_kv_cur;
        map.r        = r;
        map.n_blocks = n_blocks;
        map.seqs     = seqs;
        map.cut      = cut;

        map.cell_blk .assign(n_kv, 0);
        map.blk_cells.assign((size_t) r*n_blocks, 0);
        map.blk_pos  .assign(n_blocks, 0);
        map.rel      .assign(seqs.size()*n_blocks, llama_qsa_seq_map::FOREIGN);
        blk_k.assign(n_blocks, UNUSED);
        blk_b.assign(n_blocks, 0);
        blk_j.assign(n_blocks, 0);

        slots.assign(seqs.size(), {});
        count.assign(seqs.size(), {});
        vid  .assign(seqs.size(), {});
        for (size_t k = 0; k < seqs.size(); ++k) {
            const size_t n = (size_t) std::max<llama_pos>(cells.seq_pos_max(seqs[k]), 0)/r + 1;
            slots[k].assign(n*r, -1);
            count[k].assign(n, 0);
            vid  [k].assign(n, -1);
        }
        cpos  .assign(n_kv, -1);
        shared.assign(n_kv, 0);
        home  .assign(n_kv, -1);
        for (uint32_t j = 0; j < n_kv; ++j) {
            if (cells.is_empty(j)) {
                continue;
            }
            const llama_pos p = cells.pos_get(j);
            cpos[j] = p;
            int n_in = 0;
            for (size_t k = 0; k < seqs.size(); ++k) {
                if (!cells.seq_has(j, seqs[k])) {
                    continue;
                }
                n_in++;
                if (p < cut[k]) {
                    slots[k][p] = (int32_t) j;
                    count[k][p/r] += 1;
                }
            }
            shared[j] = n_in > 1;
        }

        std::vector<block> full, part;
        for (uint32_t j = 0; j < n_kv; ++j) {
            if (cells.is_empty(j)) {
                continue;
            }
            const int32_t b = cells.pos_get(j)/(llama_pos) r;
            for (size_t k = 0; k < seqs.size(); ++k) {
                if (!cells.seq_has(j, seqs[k])) {
                    continue;
                }
                const bool complete = count[k][b] >= (int32_t) r;
                if (home[j] < 0 || complete) {
                    home[j] = (int32_t) k;
                }
                if (complete) {
                    break;
                }
            }
            if (home[j] < 0) {
                continue;
            }
            if (vid[home[j]][b] < 0) {
                vid[home[j]][b] = 0; // listed, numbered below
                (count[home[j]][b] >= (int32_t) r ? full : part).push_back({ (size_t) home[j], b, (int32_t) j });
            }
        }

        spill = full.size() + part.size() > n_blocks;

        uint32_t fixed = 0;
        while (!spill && fixed < n_pin && fixed < full.size()) {
            const block & e = full[fixed];
            const int32_t * s = slots[e.k].data() + (size_t) e.b*r;
            if (old_pos[fixed] != e.b*(int32_t) r ||
                    !std::equal(s, s + r, old_cells.begin() + (size_t) fixed*r)) {
                break;
            }
            ++fixed;
        }
        const uint32_t n_full_new = (uint32_t) full.size();
        full.insert(full.end(), part.begin(), part.end());
        for (size_t i = 0; i < full.size(); ++i) {
            const block & e = full[i];
            const std::vector<int32_t> & s = slots[e.k];
            const bool last = spill && i >= n_blocks - 1;
            const uint32_t id = last ? n_blocks - 1 : (uint32_t) i;
            vid[e.k][e.b] = (int32_t) id;
            if (last && i != n_blocks - 1) {
                continue;
            }
            map.blk_pos[id] = e.b*(int32_t) r;
            for (uint32_t t = 0; t < r; ++t) {
                const int32_t c = s[(size_t) e.b*r + t];
                map.blk_cells[(size_t) id*r + t] = c < 0 || last ? e.j : c; // never a cell of another sequence
            }
            blk_k[id] = (int32_t) e.k;
            blk_b[id] = e.b;
            blk_j[id] = e.j;
        }
        for (uint32_t j = 0; j < n_kv; ++j) {
            if (home[j] < 0) {
                continue;
            }
            const int32_t b  = cells.pos_get(j)/(llama_pos) r;
            const size_t  h  = (size_t) home[j];
            const int32_t id = vid[h][b];
            map.cell_blk[j] = id;
            for (size_t k = 0; k < seqs.size(); ++k) {
                uint8_t & x = map.rel[k*n_blocks + id];
                if (x != llama_qsa_seq_map::FOREIGN || !cells.seq_has(j, seqs[k])) {
                    continue;
                }
                if (spill && id == (int32_t) n_blocks - 1) {
                    x = llama_qsa_seq_map::FORCED;
                } else if (count[k][b] < (int32_t) r) {
                    x = llama_qsa_seq_map::PARTIAL;
                } else if (count[k][b] == count[h][b] && std::equal(slots[k].begin() + (size_t) b*r,
                            slots[k].begin() + (size_t) (b + 1)*r, slots[h].begin() + (size_t) b*r)) {
                    x = llama_qsa_seq_map::POOLED;
                } else {
                    x = llama_qsa_seq_map::FORCED;
                }
            }
        }

        n_fixed = spill ? 0 : fixed;
        n_full  = spill ? 0 : n_full_new;
        n_list  = spill ? n_blocks : (uint32_t) full.size();
        n_valid = std::min(n_valid, n_fixed);
    }

    // appends only: place the new cells and renumber the blocks past n_full. false (nothing changed) if it cannot
    bool patch(const llama_kv_cells & cells, const llama_qsa_ms_log & log) {
        const uint32_t r = map.r;

        std::vector<int32_t> fresh;
        if (!log.since(gen, [&](int32_t j) { fresh.push_back(j); })) {
            return false;
        }

        // check everything first: a refusal must leave the previous layout intact for rebuild()
        struct cell_add {
            int32_t   j;
            size_t    k;
            llama_pos p;
        };
        std::vector<cell_add> add;
        add.reserve(fresh.size());
        for (const int32_t j : fresh) {
            if (j < 0 || (uint32_t) j >= n_kv || cpos[j] != -1 || cells.is_empty(j) || cells.seq_count(j) != 1) {
                return false;
            }
            const llama_pos p = cells.pos_get(j);
            const size_t    k = map.seq_index(cells.seq_get(j));
            if (k == map.seqs.size() || p < 0) {
                return false;
            }
            const size_t b = (size_t) p/r;
            if (b < count[k].size()) {
                if (slots[k][p] != -1) {
                    return false;
                }
                for (uint32_t t = 0; t < r; ++t) {
                    const int32_t c = slots[k][b*r + t];
                    if (c >= 0 && shared[c]) {
                        return false;
                    }
                }
            }
            add.push_back({ j, k, p });
        }
        std::sort(add.begin(), add.end(), [](const cell_add & a, const cell_add & b) {
            return a.k != b.k ? a.k < b.k : a.p != b.p ? a.p < b.p : a.j < b.j;
        });
        for (size_t i = 1; i < add.size(); ++i) {
            if (add[i].j == add[i - 1].j || (add[i].k == add[i - 1].k && add[i].p == add[i - 1].p)) {
                return false;
            }
        }

        // the blocks past n_full, with the touched ones
        struct entry {
            size_t  k;
            int32_t b;
            int32_t j;      // first cell
            int32_t old;    // previous index, -1 if new
            bool    touched;
        };
        std::vector<entry> es;
        for (uint32_t id = n_full; id < n_list; ++id) {
            es.push_back({ (size_t) blk_k[id], blk_b[id], blk_j[id], (int32_t) id, false });
        }
        std::vector<int32_t> cnt_new;   // the counts after the appends, per touched entry
        for (const auto & a : add) {
            const int32_t b = a.p/(llama_pos) r;
            const int32_t id = (size_t) b < vid[a.k].size() ? vid[a.k][b] : -1;
            size_t e = es.size();
            if (id >= 0) {
                if ((uint32_t) id < n_full) {
                    return false; // cannot happen: a complete block has no free slot
                }
                e = (size_t) id - n_full;
            } else {
                for (size_t i = 0; i < es.size(); ++i) {
                    if (es[i].old < 0 && es[i].k == a.k && es[i].b == b) {
                        e = i;
                        break;
                    }
                }
                if (e == es.size()) {
                    es.push_back({ a.k, b, a.j, -1, false });
                }
            }
            es[e].touched = true;
            es[e].j = std::min(es[e].j, a.j);
        }

        // the counts the touched blocks end with
        std::vector<uint8_t> complete(es.size(), 0);
        for (size_t e = 0; e < es.size(); ++e) {
            if (!es[e].touched) {
                continue;
            }
            int32_t n = (size_t) es[e].b < count[es[e].k].size() ? count[es[e].k][es[e].b] : 0;
            for (const auto & a : add) {
                n += a.k == es[e].k && a.p/(llama_pos) r == es[e].b;
            }
            complete[e] = n >= (int32_t) r;
        }

        std::vector<size_t> fulls, parts;
        for (size_t e = 0; e < es.size(); ++e) {
            (complete[e] ? fulls : parts).push_back(e);
        }
        auto by_cell = [&](size_t a, size_t b) { return es[a].j < es[b].j; };
        std::sort(fulls.begin(), fulls.end(), by_cell);
        std::sort(parts.begin(), parts.end(), by_cell);
        // A newly complete block can precede an old one after an idle slot resumes or freed cells are reused.
        if (n_full > 0 && !fulls.empty() && es[fulls.front()].j < blk_j[n_full - 1]) {
            return false;
        }
        if (n_full + es.size() > map.n_blocks) {
            return false;
        }

        // commit the appends to the views
        for (const auto & a : add) {
            const size_t b = (size_t) a.p/r;
            if (b >= count[a.k].size()) {
                slots[a.k].resize((b + 1)*r, -1);
                count[a.k].resize(b + 1, 0);
                vid  [a.k].resize(b + 1, -1);
            }
            slots[a.k][a.p] = a.j;
            count[a.k][b]  += 1;
            cpos [a.j]      = a.p;
            home [a.j]      = (int32_t) a.k;
        }

        // the relation rows of the blocks that move but are not touched
        const size_t   ns = map.seqs.size();
        const uint32_t nb = map.n_blocks;
        std::vector<uint8_t> rel_old(es.size()*ns, llama_qsa_seq_map::FOREIGN);
        for (size_t e = 0; e < es.size(); ++e) {
            for (size_t k = 0; es[e].old >= 0 && k < ns; ++k) {
                rel_old[e*ns + k] = map.rel[k*nb + es[e].old];
            }
        }

        for (uint32_t id = n_full; id < n_list; ++id) {
            std::fill(map.blk_cells.begin() + (size_t) id*r, map.blk_cells.begin() + (size_t) (id + 1)*r, 0);
            map.blk_pos[id] = 0;
            for (size_t k = 0; k < ns; ++k) {
                map.rel[k*nb + id] = llama_qsa_seq_map::FOREIGN;
            }
            blk_k[id] = UNUSED;
            blk_b[id] = 0;
            blk_j[id] = 0;
        }

        uint32_t nxt = n_full;
        for (const auto * list : { &fulls, &parts }) {
            for (const size_t e : *list) {
                const entry & en = es[e];
                const uint32_t id = nxt++;
                const int32_t * s = slots[en.k].data() + (size_t) en.b*r;
                vid[en.k][en.b] = (int32_t) id;
                map.blk_pos[id] = en.b*(int32_t) r;
                for (uint32_t t = 0; t < r; ++t) {
                    map.blk_cells[(size_t) id*r + t] = s[t] < 0 ? en.j : s[t];
                    if (s[t] >= 0 && home[s[t]] == (int32_t) en.k) {
                        map.cell_blk[s[t]] = (int32_t) id;
                    }
                }
                blk_k[id] = (int32_t) en.k;
                blk_b[id] = en.b;
                blk_j[id] = en.j;
                for (size_t k = 0; k < ns; ++k) {
                    uint8_t x = rel_old[e*ns + k];
                    if (en.touched) {
                        // no cell of a touched block is shared: it is its own sequence's alone
                        x = k != en.k ? (uint8_t) llama_qsa_seq_map::FOREIGN :
                            complete[e] ? (uint8_t) llama_qsa_seq_map::POOLED : (uint8_t) llama_qsa_seq_map::PARTIAL;
                    }
                    map.rel[k*nb + id] = x;
                }
            }
        }
        n_full += (uint32_t) fulls.size();
        n_list  = nxt;

        ++n_patch;
        return true;
    }
};

//
// llama_memory_hybrid_idx
//

// llama_memory_hybrid plus a third cache with one indexer key per token, for block-sparse attention (qwen4exp QSA)
// the indexer is a side buffer over the attention cells: same size, padding, streams and slots, so cell j is one token in both

class llama_memory_hybrid_idx : public llama_memory_hybrid {
public:
    llama_memory_hybrid_idx(
        const llama_model & model,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_pad,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
                            /* the indexer cache exists only if this is given */
    const layer_filter_cb & filter_idx);

    ~llama_memory_hybrid_idx();

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    void clear(bool data) override;

    bool tree_accept(llama_seq_id seq_id, const int32_t * cols, int32_t n_cols) override; // [AK-DTREE-2]

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0)       override;

    //
    // llama_memory_hybrid_idx specific API
    //

    llama_kv_cache * get_mem_idx() const;   // nullptr when the model carries no indexer

    // [TAG_QSA_IDXK_CACHE] nullptr unless LLAMA_QSA_IDXK_CACHE=1 and every precondition held at construction
    llama_qsa_idxk_store * get_idxk() const { return idxk.get(); }
    uint64_t get_qsa_input_epoch() const { return qsa_input_epoch; }
    uint32_t get_indexer_top_k() const { return hparams_idx.indexer_top_k; }

    // [TAG_QSA_MULTI_SEQ_IDXK] false: LLAMA_QSA_MULTI_SEQ_IDXK_CACHE=0, no indexer, or a cache that cannot hold several
    // sequences in one stream (then multi-sequence streams take the uncached path)
    bool qsa_ms_enabled() const { return qsa_ms_obs != nullptr; }

    // the multi-sequence block map of ubatch ub for this ratio, brought up to date
    const llama_qsa_ms_cache & qsa_ms_update(uint32_t ratio, uint32_t n_kv, const llama_ubatch & ub) const;

    // the step of layout `build` wrote its pooled rows
    void qsa_ms_commit(uint32_t ratio, uint64_t build) const;

    // the pooled rows of this ratio are about to be written by position (a single-sequence step)
    void qsa_ms_drop_rows(uint32_t ratio) const;

private:
    // [TAG_QSA_IDXK_CACHE]
    void idxk_init(const llama_model & model, bool unified, uint32_t n_seq_max);
    void idxk_reset();

    // forget seq_id (all of it if seq_id < 0) in every cache at once, so a failed restore cannot leave the caches out of step
    // seq_id < 0 drops the whole context, as the caches themselves do on a failed restore
    void state_drop(llama_seq_id seq_id);

    // the indexer cache holds one key head per layer, so it needs its own hparams:
    // llama_kv_cache keeps a reference to what it is given
    llama_hparams hparams_idx;

    const std::unique_ptr<llama_kv_cache> mem_idx;

    uint64_t qsa_input_epoch = 0;

    std::unique_ptr<llama_qsa_idxk_store> idxk;   // [TAG_QSA_IDXK_CACHE]

    // [TAG_QSA_MULTI_SEQ_IDXK] the indexer cache reports its K writes here
    struct qsa_ms_observer : llama_kv_cache::write_observer {
        llama_qsa_ms_log * log = nullptr;
        void on_cells_written(uint32_t /*strm*/, const uint32_t * idxs, size_t n) override { log->written(idxs, n); }
        void on_invalidate_all() override { ++log->data; }
    };

    mutable llama_qsa_ms_log qsa_ms_log;
    mutable std::map<uint32_t, llama_qsa_ms_cache> qsa_ms;   // ratio -> map
    std::unique_ptr<qsa_ms_observer> qsa_ms_obs;

    void qsa_ms_reset();   // forget every layout and row
    void qsa_ms_meta();    // cell metadata changed without a K write
};

class llama_memory_hybrid_idx_context : public llama_memory_hybrid_context {
public:
    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // used for errors
    explicit llama_memory_hybrid_idx_context(llama_memory_status status);

    // used to create a full-cache context
    explicit llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem);

    // used to create an update context
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                      llama_context * lctx,
                               bool   optimize);

    // used to create a batch processing context from a batch
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                    slot_info_vec_t   sinfos_attn,
                    slot_info_vec_t   sinfos_idx,
          std::vector<llama_ubatch>   ubatches);

    ~llama_memory_hybrid_idx_context() = default;

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    //
    // llama_memory_hybrid_idx_context specific API
    //

    // nullptr with no indexer, and for the update context, which builds no sparse graph
    const llama_kv_cache_context * get_idx() const;

    // streams in the current slot info, the `ns` of get_k/get_v; 1 if unified
    uint32_t get_n_stream() const;

    // block-compressed sparse attention (qwen4exp QSA) over the cells of the indexer cache.
    // Blocks cut the position line, not the cell array, so no caller assumes a contiguous layout:
    //   cell_blk  I32 [n_kv, ns]           block each cell belongs to
    //   blk_cells I32 [ratio*n_blocks, ns] cells making up each block
    //   blk_pos   I32 [4*n_blocks*ns]      mrope position rows of each block's first token
    //   bias      F32 [n_kv, n_tokens/ns, ns] -inf where invisible, large where always visible
    // [TAG_QSA_MULTI_SEQ] the position line is per sequence: a stream shared by several sequences uses llama_qsa_seq_map
    // blk_bias asks for the bias per block instead: [n_blocks, n_tokens/ns, ns]
    // the caller then adds the attention mask, the only part of the bias that varies within a block
    // [TAG_QSA_IDXK_CACHE] blk_pos may hold only blocks [blk0, blk0 + blk_pos->ne[0]/(4*ns)) (default: all)
    struct qsa_input_state {
        const llama_memory_hybrid_idx * owner = nullptr;
        uint64_t epoch = 0;
        uint32_t n = 0;
        uint32_t blk0 = 0;
        uint32_t ratio = 0;
        uint32_t s0 = 0;
        std::vector<uint32_t> counts;
        std::vector<uint64_t> revisions;
        std::vector<llama_seq_id> seqs;
        std::vector<llama_pos> queries;
        std::vector<std::vector<int32_t>> filled;
        std::vector<ggml_backend_input_range> ranges[4];
        ggml_tensor * tensors[4] = {};
        ggml_backend_buffer_t buffers[4] = {};
        void * data[4] = {};
        size_t bytes[4] = {};
        int64_t ne[4][GGML_MAX_DIMS] = {};
        size_t nb[4][GGML_MAX_DIMS] = {};
    };

    void set_input_qsa(ggml_tensor * cell_blk, ggml_tensor * blk_cells, ggml_tensor * blk_pos,
                       ggml_tensor * bias, const llama_ubatch * ubatch, uint32_t ratio,
                       bool blk_bias, uint32_t blk0 = 0, qsa_input_state * input_state = nullptr) const;

    // [TAG_QSA_IDXK_CACHE] the pooled-key split for the current ubatch and ratio: blocks [0, c) come from
    // the persistent rows, blocks [c, n_blocks) are recomputed and written back. on == false: full recompute.
    struct idxk_plan {
        bool     on       = false;
        bool     batch    = false;   // a real ubatch (commit allowed), not the reservation context
        std::vector<uint32_t> dense_ns;
        uint32_t c        = 0;
        uint32_t n_blocks = 0;
        uint32_t s0       = 0;
        std::vector<uint32_t> streams;
        int32_t  n_written = 0;      // layers whose rows the executed graph writes (set_input)
        std::vector<std::vector<int32_t>> blk_cells;   // [ns][r*n_blocks]
        std::vector<std::vector<int32_t>> filled;      // [ns][n_blocks]
        std::vector<llama_pos>            min_pos;     // [ns] lowest position the ubatch writes per stream
        bool     multi    = false;   // [TAG_QSA_MULTI_SEQ_IDXK] rows keyed by the multi-sequence layout
        uint64_t ms_build = 0;       // the layout the plan was made for
    };

    const idxk_plan & get_idxk_plan(uint32_t ratio) const;

    // persistent rows of layer il, nullptr if the cache is off
    ggml_tensor * get_idxk_rows(int32_t il) const;

    // the executed graph (plan c) writes the rows of n_layers layers of this ratio
    void idxk_mark_written(uint32_t ratio, uint32_t c, int32_t n_layers) const;

private:
    std::vector<uint32_t> qsa_dense_ns(const llama_ubatch & ub) const;

    const llama_memory_hybrid_idx * mem = nullptr;

    // streams per ubatch, read from the slot infos before ctx_idx takes them
    // declared first, so it is initialised while sinfos_idx is still intact
    const std::vector<uint32_t> ns_ubatch;

    // null unless the model has an indexer and this is a batch or full context
    const llama_memory_context_ptr ctx_idx;

    // mirrors the base class's ubatch cursor, which is private there
    size_t i_cur = 0;

    // [TAG_QSA_IDXK_CACHE]
    const bool idxk_batch = false;
    mutable std::map<uint32_t, idxk_plan> idxk_plans;   // ratio -> plan of the current ubatch
};
