#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-kv-cells.h"
#include "llama-kv-prev-tokens.h"
#include "llama-lsa-cpu.h"
#include "llama-memory.h"

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

struct ggml_bifocal_kv_view;
struct llama_cparams;
struct llama_hparams;
struct llama_model;
struct llama_context;

//
// KPF-32: sequence-affine KV cell allocator (header-only so it can be unit-tested on a bare llama_kv_cells)
//
// each sequence owns an N-cell chunk aligned to N (head) and appends at a cursor inside it; when the chunk is
// exhausted a fresh, completely empty aligned chunk (not owned by another sequence) is claimed. find() only
// ever hands out empty cells and only commits state on success; on failure the caller falls back to first-fit.
//

struct llama_kv_affine {
    static constexpr uint32_t NONE = UINT32_MAX;

    uint32_t chunk = 0; // N (cells), 0 = off

    std::vector<uint32_t> head;   // [LLAMA_MAX_SEQ] start cell of the sequence's current chunk (NONE = unset)
    std::vector<uint32_t> cursor; // [LLAMA_MAX_SEQ] next cell to try inside that chunk

    void init(uint32_t n) {
        chunk = n;
        head  .assign(LLAMA_MAX_SEQ, NONE);
        cursor.assign(LLAMA_MAX_SEQ, NONE);
    }

    bool enabled() const { return chunk > 0; }

    void reset_all() {
        std::fill(head.begin(),   head.end(),   NONE);
        std::fill(cursor.begin(), cursor.end(), NONE);
    }

    void reset(llama_seq_id s) {
        if (s >= 0 && (size_t) s < head.size()) {
            head[s] = cursor[s] = NONE;
        }
    }

    // cells inside the chunk were freed (partial seq_rm): rescan the chunk from its start
    void rewind(llama_seq_id s) {
        if (s >= 0 && (size_t) s < head.size() && head[s] != NONE) {
            cursor[s] = head[s];
        }
    }

    void rewind_all() {
        for (size_t s = 0; s < head.size(); ++s) {
            cursor[s] = head[s];
        }
    }

    // every sequence but s was removed
    void keep(llama_seq_id s) {
        for (size_t o = 0; o < head.size(); ++o) {
            if ((llama_seq_id) o != s) {
                head[o] = cursor[o] = NONE;
            }
        }
        rewind(s);
    }

    // collect n empty cells from [from, end) into out (cont: a contiguous run); returns true when n were found
    static bool take(const llama_kv_cells & cells, uint32_t from, uint32_t end, uint32_t n, bool cont, std::vector<uint32_t> & out) {
        if (cont) {
            uint32_t run = 0;
            for (uint32_t i = from; i < end; ++i) {
                run = cells.is_empty(i) ? run + 1 : 0;
                if (run == n) {
                    for (uint32_t j = i + 1 - n; j <= i; ++j) {
                        out.push_back(j);
                    }
                    return true;
                }
            }
            return false;
        }
        for (uint32_t i = from; i < end && out.size() < n; ++i) {
            if (cells.is_empty(i)) {
                out.push_back(i);
            }
        }
        return out.size() == n;
    }

    // place n_tokens of sequence s; out is cleared and holds the cells on success
    bool find(const llama_kv_cells & cells, llama_seq_id s, uint32_t n_tokens, bool cont, std::vector<uint32_t> & out) {
        out.clear();

        const uint32_t N    = chunk;
        const uint32_t size = cells.size();

        if (N == 0 || s < 0 || (size_t) s >= head.size() || n_tokens == 0 || n_tokens > N || size < N) {
            return false;
        }

        const uint32_t h = head[s];

        // 1) the sequence's current chunk, from its cursor
        if (h != NONE && h + N <= size) {
            const uint32_t c = cursor[s] == NONE || cursor[s] < h || cursor[s] > h + N ? h : cursor[s];
            if (take(cells, c, h + N, n_tokens, cont, out)) {
                cursor[s] = out.back() + 1;
                return true;
            }
            if (cont) {
                out.clear(); // a contiguous run cannot straddle two chunks
            }
        }

        // 2) claim the first completely empty aligned chunk that no other sequence owns
        const uint32_t n_chunks = size / N;

        std::vector<bool> owned(n_chunks, false);
        for (size_t o = 0; o < head.size(); ++o) {
            if (head[o] != NONE && head[o] % N == 0 && head[o] / N < n_chunks) {
                owned[head[o] / N] = true;
            }
        }

        for (uint32_t k = 0; k < n_chunks; ++k) {
            if (owned[k]) {
                continue;
            }
            const uint32_t c0 = k*N;
            bool empty = true;
            for (uint32_t i = c0; i < c0 + N; ++i) {
                if (!cells.is_empty(i)) {
                    empty = false;
                    break;
                }
            }
            if (!empty) {
                continue;
            }

            const size_t have = out.size(); // non-cont: tail of the old chunk already taken
            if (take(cells, c0, c0 + N, n_tokens, cont, out)) {
                head[s]   = c0;
                cursor[s] = out.back() + 1;
                return true;
            }
            out.resize(have);
        }

        // 3) fragmented / near capacity: no state change, caller falls back to first-fit
        out.clear();
        return false;
    }

    // non-cont unified-KV ubatch mixing several sequences (one seq_id per token): place each sequence's tokens
    // in its own chunk; out[i] is the cell of token i. all-or-nothing: on failure the state is restored
    bool find_multi(const llama_kv_cells & cells, const llama_ubatch & ubatch, std::vector<uint32_t> & out) {
        out.clear();

        const uint32_t n_tokens = ubatch.n_tokens;

        std::vector<llama_seq_id> seqs; // order of first appearance
        std::vector<std::vector<uint32_t>> toks;

        for (uint32_t i = 0; i < n_tokens; ++i) {
            if (ubatch.n_seq_id[i] != 1) {
                return false;
            }
            const llama_seq_id s = ubatch.seq_id[i][0];
            const size_t k = std::find(seqs.begin(), seqs.end(), s) - seqs.begin();
            if (k == seqs.size()) {
                seqs.push_back(s);
                toks.emplace_back();
            }
            toks[k].push_back(i);
        }

        const auto head0   = head;
        const auto cursor0 = cursor;

        std::vector<bool> used(cells.size(), false);
        std::vector<uint32_t> tmp;

        out.resize(n_tokens);

        for (size_t k = 0; k < seqs.size(); ++k) {
            bool ok = find(cells, seqs[k], (uint32_t) toks[k].size(), false, tmp);

            // the cells are not applied yet: a chunk left behind by an earlier sequence of this call can look empty
            for (size_t j = 0; ok && j < tmp.size(); ++j) {
                ok = !used[tmp[j]];
                used[tmp[j]] = true;
                out[toks[k][j]] = tmp[j];
            }

            if (!ok) {
                head   = head0;
                cursor = cursor0;
                out.clear();
                return false;
            }
        }

        return n_tokens > 0;
    }
};

//
// llama_kv_cache
//

class llama_kv_cache : public llama_memory_i {
public:
    struct kv_accounting { size_t reserved_bytes; size_t live_cell_bytes; };
    kv_accounting get_kv_accounting() const;

    struct stream_copy_info {
        bool empty() const {
            assert(ssrc.size() == sdst.size());
            return ssrc.empty();
        }

        std::vector<uint32_t> ssrc;
        std::vector<uint32_t> sdst;
    };

    // for each ubatch, create a slot_info that contains information about where the ubatch should be inserted in the
    //   KV cells. for example, cell indices for each token, such that: token[i] -> goes to cells[idxs[i]]
    struct slot_info {
        // data for ggml_set_rows
        using idx_vec_t = std::vector<uint32_t>;

        // number of streams: ns = s1 - s0 + 1
        uint32_t s0;
        uint32_t s1;

        std::vector<llama_seq_id> strm; // [ns]
        std::vector<idx_vec_t>    idxs; // [ns]

        uint32_t head() const {
            GGML_ASSERT(idxs.size() == 1);
            GGML_ASSERT(!idxs[0].empty());

            return idxs[0][0];
        }

        void resize(size_t n) {
            strm.resize(n);
            idxs.resize(n);
        }

        size_t size() const {
            GGML_ASSERT(idxs.size() == strm.size());
            GGML_ASSERT(!idxs.empty());

            return idxs[0].size();
        }

        size_t n_stream() const {
            return strm.size();
        }

        bool empty() const {
            return idxs.empty();
        }

        void clear() {
            idxs.clear();
        }

        // check if indices are contiguous starting from head()
        bool is_contiguous() const {
            if (idxs.empty() || idxs[0].empty()) {
                return true;
            }
            if (idxs.size() > 1) {
                return false;
            }
            const uint32_t h = idxs[0][0];
            for (size_t i = 0; i < idxs[0].size(); ++i) {
                if (idxs[0][i] != h + i) {
                    return false;
                }
            }
            return true;
        }
    };

    using slot_info_vec_t = std::vector<slot_info>;

    // TODO: refactor the memory instances to not depend on `llama_model`
    //       instead pass all necessary info (e.g. hparams, dev layers, arch, etc.) directly
    //       likely through `struct llama_memory_params`
    llama_kv_cache(
            const llama_model & model,
          const llama_hparams & hparams,
                    ggml_type   type_k,
                    ggml_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_pad,
                     uint32_t   n_swa,
               llama_swa_type   swa_type,
               llama_memory_t   mem_other,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse,
        const  layer_share_cb & share,
        // a model can hold more than one cache, so the tensor names have to stay unique
                 const char *   name_tag = "");

    ~llama_kv_cache() = default;

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    bool get_can_shift() const override;

    void clear(bool data) override;

    // LSA-CPU-SPARSE state of model layer il, nullptr when not active
    llama_lsa_cpu::layer_state * get_lsa(int32_t il) const;

    // KVQ-KMEAN-STATIC-SUB-1: static per-channel post-RoPE K mean [head_dim, n_head_kv] F32 (nullptr when OFF)
    ggml_tensor * get_k_mean(int32_t il) const;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    bool seq_cp_attn(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    bool cell_stats(int64_t & n_size, int64_t & n_used, int64_t & n_shared,
                    int32_t n_seq, int64_t * seq_private, int64_t * seq_shared) const override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    bool set_beta(llama_seq_id seq_id, llama_pos pos, float beta) override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    //
    // llama_kv_cache specific API
    //

    uint32_t get_size()     const;
    uint32_t get_n_stream() const;

    bool get_has_shift() const;

    ggml_type type_k() const;
    ggml_type type_v() const;

    // raw tensor access for KV compression scorers (Expected Attention, etc.)
    ggml_tensor * get_k_layer_raw(int32_t il) const;
    ggml_tensor * get_v_layer_raw(int32_t il) const;
    bool has_layer(int32_t il) const;

    std::vector<uint32_t> get_layer_ids() const;
    ggml_tensor * get_k_storage(int32_t il) const;

    const llama_kv_cells & get_cells(llama_seq_id seq_id) const;
    bool seq_has_unique_full_prefix(llama_seq_id seq_id, llama_pos end) const;

    // post-prefill pooling (llama-kv-compress.cpp). Rows are [n_embd_gqa] in cache type, for both the standard and the
    // head-major layout. nullptr if the cells of seq_id can be rewritten in place, else the reason they cannot.
    const char * rewrite_unsupported(llama_seq_id seq_id) const;

    // true if the cached K/V are the model's own post-RoPE rows (no rotation, no K-mean subtraction)
    bool has_plain_kv_basis() const;

    void rows_get(const ggml_tensor * t, int32_t il, uint32_t strm, const std::vector<uint32_t> & idxs, std::vector<uint8_t> & out) const;
    void rows_set(      ggml_tensor * t, int32_t il, uint32_t strm, const std::vector<uint32_t> & idxs, const std::vector<uint8_t> & in);

    // metadata half of the rewrite: seq_id ends up owning exactly cells dst[i], with the position and ext of src[i] and
    // the bias beta[i]. The K/V rows must have been written by the caller. Only touches cells owned by seq_id.
    void seq_rewrite_cells(llama_seq_id seq_id, const std::vector<uint32_t> & src, const std::vector<uint32_t> & dst, const std::vector<float> & beta);

    // [TAG_QSA_IDXK_CACHE] stream index of a sequence (0 when unified)
    uint32_t get_seq_stream(llama_seq_id seq_id) const { return seq_to_stream.at(seq_id); }

    // HSF-5.P host KV mirror (experimental). With no observer set (the default) nothing below changes behaviour.
    struct write_observer {
        virtual ~write_observer() = default;
        // cells `idxs` of stream `strm` were (re)written in every K/V layer
        virtual void on_cells_written(uint32_t strm, const uint32_t * idxs, size_t n) = 0;
        // the whole cache content changed in place (K-shift, stream copy, clear with data)
        virtual void on_invalidate_all() = 0;
    };

    void set_write_observer(write_observer * obs) { observer = obs; }

    // the per-layer base K and V tensors ([n_embd, kv_size, n_stream], null layers skipped)
    void get_mirror_tensors(std::vector<ggml_tensor *> & out) const;

    bool get_v_trans()      const { return v_trans; }

    // RF6-E: LLAMA_KV_HEAD_MAJOR=1 -> each stream of k_l/v_l is stored per-head contiguous,
    // i.e. the [n_embd_gqa, kv_size] storage is laid out as [n_embd_head, kv_size, n_head_kv]
    bool get_head_major()   const { return head_major; }
    bool get_shares_cells() const { return other != nullptr; }

    // state_write() keeps only cells with pos <= cap when cap >= 0 (a lag-mode mirror save); -1 = all cells
    mutable llama_pos state_write_pos_cap = -1;

    // state_read, plus the cells the restored tokens were placed in
    // a cache that mirrors another one (the qwen4exp indexer) must not search for its own cells: two searches agree only by luck
    //   sinfos_out: if set, filled with the layout used; a stream with no cells leaves an empty entry
    //   sinfos_in : if set, the layout to use instead of searching. one entry per stream, cell count must match the blob
    void state_read_sinfo(
            llama_io_read_i & io,
               llama_seq_id   seq_id,
      llama_state_seq_flags   flags,
          slot_info_vec_t *   sinfos_out,
    const slot_info_vec_t *   sinfos_in);

    //
    // chunk-KV reuse (experimental; nothing here runs unless a caller invokes it)
    //

    // true when this cache can take part in chunk export/inject: a plain (non-SWA, non-mirrored) attention cache whose
    // K can be re-rotated. On false, *why (if given) says which condition failed.
    bool chunk_supported(std::string * why = nullptr) const;

    // write the cells of seq_id with pos in [p0, p1) (p1 < 0: up to the sequence end). The positions must be exactly
    // p0..p1-1, each once. Returns false and writes NOTHING when unsupported or the range has holes.
    bool chunk_export(llama_io_write_i & io, llama_seq_id seq_id, llama_pos p0, llama_pos p1) const;

    // read a blob written by chunk_export into seq_id, placing its positions at pos + delta. Existing cells of the
    // sequence are kept; a clash with positions already present is refused. K is re-rotated by delta by the ordinary
    // K-shift graph at the next update (delta == 0: no rotation). Returns false and leaves the cache unchanged on refusal.
    bool chunk_inject(llama_io_read_i & io, llama_seq_id seq_id, llama_pos delta);

    // test/diagnostic read-back of the cells of seq_id at positions [p0, p1), converted to f32: layer-major,
    // [layer][pos][n_embd_{k,v}_gqa]. Returns the number of K floats (0 on refusal or a missing position); with
    // k_out/v_out null it only counts. Does NOT apply a pending K-shift: call the update first.
    size_t chunk_read_f32(llama_seq_id seq_id, llama_pos p0, llama_pos p1, float * k_out, float * v_out, size_t * n_v_out = nullptr) const;

    // Diagnostic, exact layer identity and caller capacity; 0 on missing layer/range/insufficient capacity.
    size_t chunk_read_layer_k_f32(llama_seq_id seq_id, llama_pos p0, llama_pos p1, uint32_t il, float * out, size_t capacity) const;

    // V15-BIFOCAL M1: K and V of ONE layer for seq_id positions [p0, p1) as f32, position-major [pos][n_embd_{k,v}_gqa].
    // Reads only that layer (no chunk-KV restrictions besides a standard row layout). Returns the number of K floats
    // (0 on refusal, a missing position or insufficient capacity); null outputs only count. capacity is per output.
    size_t read_layer_f32(llama_seq_id seq_id, llama_pos p0, llama_pos p1, uint32_t il,
                          float * k_out, float * v_out, size_t capacity) const;

    bool get_layer_device_view(llama_seq_id seq_id, uint32_t il, ggml_bifocal_kv_view & view) const;
    bool read_layer_pos_cells(llama_seq_id seq_id, llama_pos length, std::vector<int32_t> & pos_to_cell,
                              int32_t & dirty_start) const;

    // startup self-check of the K re-rotation: rotate random K by +d then -d through the same graph the shift uses, for
    // every distinct rope configuration of the model. nmse_out = worst NMSE over configurations (f64 accumulation).
    bool chunk_rope_selfcheck(llama_context * lctx, llama_pos delta, double * nmse_out);

    // true when seq_id holds no cell with pos in [p0, p1) (sparse recompute fills such a hole)
    bool chunk_range_free(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const;

    //
    // graph_build API
    //

    uint32_t get_n_kv(const slot_info & sinfo) const;

    // Upper bound for the K/V cont and concat tensors of a non-contiguous slot.
    size_t get_slot_pack_scratch_size(const slot_info & sinfo) const;

    // active cell count when position p lives in physical cell p; 0 for any non-contiguous layout
    uint32_t get_n_kv_pos_contiguous(const slot_info & sinfo, const llama_ubatch & ubatch) const;

    // row count (padded) of the cells of the ubatch's sequence gathered in position order when
    // physical cell != position (a wrapped SWA ring, interleaved unified sequences); 0 if the ubatch
    // is not the monotonic tail of a single sequence or a position of its attention window is missing
    uint32_t get_n_kv_pos_gather(const slot_info & sinfo, const llama_ubatch & ubatch) const;

    // whether the cells can stop being position-contiguous at runtime: SWA pruning reuses cells, unified sequences interleave
    bool can_pos_gather() const;

    // the cells of positions [p_lo, ubatch tail] of the ubatch's sequence, in position order; false if any is missing
    bool get_pos_gather_cells(const llama_ubatch & ubatch, std::vector<int32_t> & res) const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;

    // store k_cur and v_cur in the cache based on the provided head location
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const;

    //
    // preparation API
    //

    // find places for the provided ubatches in the cache, returns the slot infos
    // return empty vector on failure
    slot_info_vec_t prepare(const std::vector<llama_ubatch> & ubatches);

    bool update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info);

    // find a slot of kv cells that can hold the ubatch
    // if cont == true, then the slot must be continuous
    // return empty slot_info on failure
    slot_info find_slot(const llama_ubatch & ubatch, bool cont) const;

    // KPF-32: enable the affine chunk allocator (n cells, 0 = off); takes effect only for n_stream == 1 && n_seq_max > 1
    void set_affine_chunk(uint32_t n);
    uint32_t get_affine_chunk() const { return affine.chunk; }

    static bool exact_type(ggml_type t) { return t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q8_0; }
    void set_exact_tail(uint32_t n);
    uint32_t get_exact_tail() const { return tail_len; }
    bool tail_needs_split(const llama_batch & batch) const;
    bool tail_advance(const slot_info & sinfo, const llama_ubatch & ubatch);
    ggml_tensor * tail_view(ggml_context * ctx, int32_t il, bool key, ggml_tensor * base,
                            ggml_tensor * cur, ggml_tensor * idxs) const;

    // emplace the ubatch context into slot: [sinfo.idxs[0...ubatch.n_tokens - 1]]
    void apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch);

    // V15-OARSKV-PACKED-2P5BIT-KV-1: packed 2/4-bit K + 2-bit V with an exact FP16 ring (default off)
    bool get_oarskv() const { return oars; }
    bool is_oars_layer(int32_t il) const;
    bool oars_advance(const slot_info & sinfo);
    // key: restore -> set_rows(ring) -> pack; returns the pack node, ring_out = the written ring
    ggml_tensor * oars_cpy(ggml_context * ctx, int32_t il, bool key, ggml_tensor * cur, ggml_tensor * idxs,
                           ggml_tensor ** ring_out) const;
    ggml_tensor * oars_get(ggml_context * ctx, int32_t il, bool key, uint32_t n_kv, ggml_tensor * idxs,
                           ggml_tensor * packed, ggml_tensor * ring) const;

    //
    // input API
    //

    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    ggml_tensor * build_input_k_rot(ggml_context * ctx) const;
    ggml_tensor * build_input_v_rot(ggml_context * ctx) const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;

    void set_input_k_shift(ggml_tensor * dst) const;

    void set_input_kq_mask   (ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, bool block_uniform = false) const;

    // [TAG_MTP_DRAFT_WINDOW] draft-only sink+window attention mask (0 = off, dense). Only the MTP draft
    // context's cache sets it; cells are never evicted, only masked, so the trunk and rollback are unaffected.
    void set_draft_window(uint32_t window, uint32_t sink, uint32_t min_pos = 0) {
        draft_window = window; draft_sink = sink; draft_min_pos = min_pos;
    }
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const;

    // idx: I32 [n_kv_g] cell of each gathered row; mask: F16 [n_kv_g, n_tokens]; leading rows are masked padding
    // optional rel_pos: I32 [n_kv_g, n_tokens] relative distances for the gathered rows
    void set_input_pos_gather(
            ggml_tensor * idx,
            ggml_tensor * mask,
            const llama_ubatch * ubatch,
            ggml_tensor * rel_pos = nullptr,
            uint32_t extent = 0) const;
    void set_input_k_idxs_pos_gather(
            ggml_tensor * idx,
            ggml_tensor * mask,
            const llama_ubatch * ubatch,
            ggml_tensor * rel_pos = nullptr,
            uint32_t extent = 0) const;

    // UP-FAROWS-HIP: per-sequence K/V row lists for FLASH_ATTN_EXT (ggml_flash_attn_ext_set_rows_key) over the first
    // n_kv cells of a unified cache. The ubatch is split into n_slices equal runs of single-sequence tokens when it is
    // made of such runs (np slots, draft verify), else one slice over the union of the cells of its sequences. Each
    // list holds the slice's cells in ascending cell order, padded with -1 to n_rows (a multiple of 256). Returns
    // false (rows untouched or empty) for a non-unified cache, or when the lists would not be shorter than n_kv.
    bool get_kv_rows(const llama_ubatch & ubatch, uint32_t n_kv, std::vector<int32_t> & rows, int64_t & n_rows, int64_t & n_slices) const;

    // UP-FAROWS-HIP C13: process-unique, stable non-zero key of this cache's row list in the backend registry
    int32_t get_fa_rows_key() const;
    // [AK-DTREE-2] tree ubatch: re-mask the cells written by this ubatch so token i sees only its ancestors
    void set_input_kq_mask_tree(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;

    // [AK-DTREE-2] keep only the accepted root path of the last tree ubatch of seq_id
    bool tree_accept(llama_seq_id seq_id, const int32_t * cols, int32_t n_cols) override;
    bool set_state_write_pos_cap(llama_pos cap) override { if (other) { return false; } state_write_pos_cap = cap; return true; } // [KPF-64-SNAPSLOT-COPY]

    // Dual Chunk Attention: dst is F32 [n_kv, n_tps, n_stream, 3]; slice 0/1/2 is 1 where the
    // key cell lies in the query's chunk / the previous chunk / an earlier chunk, else 0
    // (chunk = pos / chunk_len). Cells the KQ mask drops get 0 in all three slices.
    void set_input_dca_sel(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t chunk_len) const;

    void set_input_k_rot(ggml_tensor * dst) const;
    void set_input_v_rot(ggml_tensor * dst) const;

    // true if llama_kv_cell_ext holds information that has to survive a state save/restore
    bool has_cell_ext() const;

    // for every token of the ubatch, the ids of the n tokens that precede it in its sequence
    // example for M-RoPE image case: tokens A B X X X C, where X is a 3-token image at pos 2 spanning positions 2..4:
    //   tok: A B X X X C
    //   pos: 0 1 2 2 2 5
    //   prev, n=2: A -> [NULL, NULL], B -> [NULL, A], 3rd X -> [X, X], C -> [X, X]
    // note: used by n-gram input embeddings
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

private:
    void set_input_pos_gather_host_direct(
            ggml_tensor * idx,
            ggml_tensor * mask,
            const llama_ubatch * ubatch,
            ggml_tensor * rel_pos,
            uint32_t extent) const;

    mutable int32_t fa_rows_key = 0; // UP-FAROWS-HIP C13: see get_fa_rows_key
    // [AK-DTREE-2] cells (stream, idx) of the last tree ubatch per seq, in tree column order
    std::unordered_map<llama_seq_id, std::vector<std::pair<uint32_t, uint32_t>>> tree_cells;

    // Wave 31F: per-seq ring of the last cells apply_ubatch() wrote, probed by get_prev_tokens() (validated, never trusted blindly)
    std::vector<llama_kv_prev_hint_ring> prev_hints = std::vector<llama_kv_prev_hint_ring>(LLAMA_MAX_SEQ);

    const llama_model & model;
    const llama_hparams & hparams;

    struct kv_layer {
        // layer index in the model
        // note: can be different from the layer index in the KV cache
        uint32_t il;

        ggml_tensor * k;
        ggml_tensor * v;

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;

        // KVQ-KMEAN-STATIC-SUB-1: static per-channel post-RoPE K mean [head_dim, n_head_kv] F32 (nullptr unless LLAMA_KVQ_KMEAN_FILE enabled)
        ggml_tensor * k_mean = nullptr;
        ggml_tensor * tail_k = nullptr;
        ggml_tensor * tail_v = nullptr;

        // OARSKV (k == v == nullptr when set)
        ggml_tensor * oars_k_pack  = nullptr; // I8  [k_group_bytes, n_groups]
        ggml_tensor * oars_v_pack  = nullptr; // I8  [96*n_head, 32*n_groups]
        ggml_tensor * oars_k_ring  = nullptr; // F16 [256*n_head, n_ring]
        ggml_tensor * oars_v_ring  = nullptr; // F16 [256*n_head, n_ring]
        ggml_tensor * oars_order   = nullptr; // I32 [2 + 2*256, n_head], persistent
    };

    bool     oars          = false;
    uint32_t oars_tail     = 0;
    uint32_t oars_ring     = 0;
    uint32_t oars_n_sealed = 0;        // groups [0, n_sealed) live in the packed buffers
    int32_t  oars_pend_g   = -1;       // pending rollback restore (group, rows) for the next graph
    int32_t  oars_pend_n   = 0;
    // controls of the ubatch being applied: read n_sealed, restore (g, n), groups to pack
    int32_t              oars_cur_sealed = 0;
    int32_t              oars_cur_rg     = -1;
    int32_t              oars_cur_rn     = 0;
    std::vector<int32_t> oars_cur_pack;
    void oars_cells_changed();
    void oars_fill_idxs(ggml_tensor * dst, const slot_info & sinfo) const;
    void oars_state_write(llama_io_write_i & io, const kv_layer & layer) const;
    bool oars_state_read (llama_io_read_i  & io, const kv_layer & layer, const slot_info & sinfo);

    struct tail_slot {
        uint32_t cell = 0;
        llama_pos pos = -1;
    };
    struct tail_ring {
        std::vector<tail_slot> slots;
        uint32_t next = 0;
        std::vector<uint32_t> written;
    };
    uint32_t tail_len = 0;
    std::vector<tail_ring> tails;
    uint32_t tail_claim(uint32_t stream, uint32_t cell);
    void tail_indices(ggml_tensor * dst, const llama_ubatch & ubatch, const slot_info & sinfo) const;

    bool v_trans = true;  // the value tensor is transposed

    // RF6-E: per-head contiguous K/V (opt-in, LLAMA_KV_HEAD_MAJOR=1). The tensors keep their
    // [n_embd_gqa, kv_size, n_stream] shape (same bytes); only the in-stream layout changes to
    // [n_embd_head, kv_size, n_head_kv]. Requires !v_trans, n_stream == 1 and !MLA.
    bool head_major = false;

    const uint32_t n_seq_max = 1;
    const uint32_t n_stream  = 1;

    // required padding
    const uint32_t n_pad = 1;

    // SWA
    const uint32_t n_swa = 0;

    uint32_t draft_window = 0; // [TAG_MTP_DRAFT_WINDOW]
    uint32_t draft_sink   = 0;
    uint32_t draft_min_pos = 0; // [TAG_MTP_DRAFT_WINDOW_ADAPT] window only for query positions >= this (0 = always)

    // env: LLAMA_ATTN_ROT_DISABLE, LLAMA_ATTN_ROT_K, LLAMA_ATTN_ROT_V (M4 KVQ-ROT-SPLIT-KV-1)
    bool attn_rot_k = false;
    bool attn_rot_v = false;

    // if all layers participating in the cache have constant head size, the value is stored here
    // otherwise the value is -1
    int32_t n_embd_head_k_all = 0;
    int32_t n_embd_head_v_all = 0;

    // pre-computed hadamard martrices
    std::unordered_map<int64_t, std::vector<float>> attn_rot_hadamard;

    // env: LLAMA_KV_CACHE_DEBUG
    int debug = 0;

    // this is the SWA type of the cache - not to be confused with the model SWA type
    const llama_swa_type swa_type = LLAMA_SWA_TYPE_NONE;

    // ggml contexts for the KV cache along with the allocated backend buffers:
    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> ctxs_bufs;

    // Persistent static per-channel post-RoPE K-mean buffers (NOT cleared by llama_kv_cache::clear(true)):
    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> kmean_ctxs_bufs;

    // the current index from where we start searching for a free slot in the ring buffer of KV cells (see find_slot())
    // note: this is not part of the KV state and it's only used to speed-up the find_slot() method
    std::vector<uint32_t> v_heads;

    // KPF-32: per-sequence chunk head/cursor; like v_heads, not part of the KV state (find_slot is const)
    mutable llama_kv_affine affine;
    struct recent_cell {
        uint32_t idx;
        llama_pos pos;
    };
    std::unordered_map<llama_seq_id, std::vector<recent_cell>> recent_cells;

    // TODO: temporary until we refactor to be able to share the same cells between 2 kv caches [TAG_KV_CACHE_SHARE_CELLS]
    llama_kv_cache * other;

    std::shared_ptr<llama_kv_cells_vec> v_cells_impl;

    llama_kv_cells_vec & v_cells;

    // maps from a sequence id to a stream id
    std::vector<uint32_t> seq_to_stream;

    // pending stream copies that will be applied during the next update
    stream_copy_info sc_info;

    std::vector<kv_layer> layers;

    // HSF-5.P: null unless a host KV mirror is enabled
    write_observer * observer = nullptr;

    // model layer id -> KV cache layer id
    std::unordered_map<int32_t, int32_t> map_layer_ids;

    // LSA-CPU-SPARSE: per global layer index-key cache state (empty unless LLAMA_LSA_CPU=1 + map)
    std::map<int32_t, std::unique_ptr<llama_lsa_cpu::layer_state>> lsa_states;

    size_t total_size() const;

    size_t size_k_bytes() const;
    size_t size_v_bytes() const;

    ggml_tensor * build_rope_shift(
            const llama_cparams & cparams,
                   ggml_context * ctx,
                    ggml_tensor * cur,
                    ggml_tensor * shift,
                    ggml_tensor * rot,
                    ggml_tensor * factors,
                          float   freq_base,
                          float   freq_scale,
                       uint32_t   il,
                           bool   inplace = true) const;

    ggml_cgraph * build_graph_shift(
               llm_graph_result * res,
                  llama_context * lctx) const;

    struct cell_ranges_t {
        uint32_t strm;

        std::vector<std::pair<uint32_t, uint32_t>> data; // ranges, from inclusive, to exclusive
    };

    void tail_save(llama_io_write_i & io, const cell_ranges_t & cr) const;
    void tail_load(llama_io_read_i & io, uint32_t stream, const slot_info & sinfo);
    void state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id = -1) const;
    void state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const;
    void state_write_rows_head_major(llama_io_write_i & io, ggml_tensor * t, uint32_t n_head_kv, uint32_t c0, uint32_t c1) const;
    void state_read_rows_head_major (llama_io_read_i  & io, ggml_tensor * t, uint32_t n_head_kv, uint32_t cell_count, const slot_info & sinfo) const;

    // sinfo_in, when set, replaces the find_slot call: the cells are given by the caller
    bool state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count,       slot_info & sinfo, llama_seq_id dest_seq_id = -1, const slot_info * sinfo_in = nullptr, bool cont = false);
    bool state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo);
};

class llama_kv_cache_context : public llama_memory_context_i {
public:
    // some shorthands
    using slot_info_vec_t  = llama_kv_cache::slot_info_vec_t;
    using stream_copy_info = llama_kv_cache::stream_copy_info;

    // used for errors
    llama_kv_cache_context(llama_memory_status status);

    // used to create a full-cache context
    llama_kv_cache_context(
            llama_kv_cache * kv);

    // used to create an update context
    llama_kv_cache_context(
            llama_kv_cache * kv,
            llama_context * lctx,
            bool do_shift,
            stream_copy_info sc_info);

    // used to create a batch processing context from a batch
    llama_kv_cache_context(
            llama_kv_cache * kv,
            slot_info_vec_t sinfos,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_kv_cache_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_kv_cache_context specific API
    //

    uint32_t get_n_kv() const;
    uint32_t get_n_kv_pos_contiguous() const;
    uint32_t get_n_kv_pos_gather() const;

    ggml_type type_k() const;
    ggml_type type_v() const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il) const;

    llama_lsa_cpu::layer_state * get_lsa(int32_t il) const;

    // KVQ-KMEAN-STATIC-SUB-1: static per-channel post-RoPE K mean [head_dim, n_head_kv] F32 (nullptr when OFF)
    ggml_tensor * get_k_mean(int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    // note: the heads in k_cur and v_cur should be laid out contiguously in memory
    //   - k_cur  [n_embd_head_k, n_head_k, n_tokens]
    //   - k_idxs [n_tokens]
    //   - v_cur  [n_embd_head_v, n_head_v, n_tokens]
    //   - v_idxs [n_tokens] or [n_tokens*n_embd_v_gqa] depending if V cache is transposed
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const;

    // create destination indices for each head of the current batch for where it would be written in the KV cache
    // the indices address the global KV cache (not per stream) - this is not relevant for the user of this API, but
    //   helps understand the implementation logic of cpy_k and cpy_v
    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    ggml_tensor * build_input_k_rot(ggml_context * ctx) const;
    ggml_tensor * build_input_v_rot(ggml_context * ctx) const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    void set_input_k_shift   (ggml_tensor * dst) const;
    void set_input_kq_mask   (ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, bool block_uniform = false) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const;

    // idx: I32 [n_kv_g] cell of each gathered row; mask: F16 [n_kv_g, n_tokens]; leading rows are masked padding
    // optional rel_pos: I32 [n_kv_g, n_tokens] relative distances for the gathered rows
    void set_input_pos_gather(
            ggml_tensor * idx,
            ggml_tensor * mask,
            const llama_ubatch * ubatch,
            ggml_tensor * rel_pos = nullptr,
            uint32_t extent = 0) const;
    void set_input_k_idxs_pos_gather(
            ggml_tensor * idx,
            ggml_tensor * mask,
            const llama_ubatch * ubatch,
            ggml_tensor * rel_pos = nullptr,
            uint32_t extent = 0) const;
    void set_input_dca_sel   (ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t chunk_len) const;

    // UP-FAROWS-HIP: see llama_kv_cache::get_kv_rows
    bool get_kv_rows(const llama_ubatch & ubatch, std::vector<int32_t> & rows, int64_t & n_rows, int64_t & n_slices) const;
    int32_t get_fa_rows_key() const;

    void set_input_k_rot(ggml_tensor * dst) const;
    void set_input_v_rot(ggml_tensor * dst) const;

    // see llama_kv_cache::get_prev_tokens()
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

    // the used cells of a sequence (the fused decode fast path reads the cell
    // positions to compute the visible set and the current write cell)
    const llama_kv_cells & get_cells(llama_seq_id seq_id) const {
        return kv->get_cells(seq_id);
    }

    // [TAG_QSA_IDXK_CACHE] first stream of the current ubatch (get_k/get_v view streams [s0, s1])
    uint32_t get_s0() const { return sinfos.empty() ? 0 : sinfos[i_cur].s0; }
    uint32_t get_stream(uint32_t s) const { return sinfos.empty() ? s : sinfos[i_cur].strm.at(s); }

private:
    llama_memory_status status;

    llama_kv_cache * kv   = nullptr;
    llama_context  * lctx = nullptr;

    //
    // update context
    //

    bool do_shift = false;

    stream_copy_info sc_info;

    //
    // batch processing context
    //

    // the index of the cur ubatch to process
    size_t i_cur = 0;

    slot_info_vec_t sinfos;

    std::vector<llama_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    //

    // a heuristic, to avoid attending the full cache if it is not yet utilized
    // as the cache gets filled, the benefit from this heuristic disappears
    int32_t n_kv = 0;

    // Graph construction only. Each attention layer builds its writes before its reads.
    struct tail_input {
        ggml_tensor * cur = nullptr;
        ggml_tensor * idxs = nullptr;
        int32_t il = -1;
    };
    mutable tail_input tail_k, tail_v;

    struct oars_input {
        int32_t       il     = -1;
        ggml_tensor * packed = nullptr;
        ggml_tensor * ring   = nullptr;
        ggml_tensor * idxs   = nullptr;
    };
    mutable oars_input oars_k, oars_v;
};
