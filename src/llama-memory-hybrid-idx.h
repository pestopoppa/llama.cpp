#pragma once

#include "llama-kv-cells.h"
#include "llama-memory-hybrid.h"
#include "llama-qsa-idxk-cache.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <climits>
#include <cmath>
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

    ~llama_memory_hybrid_idx() = default;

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
