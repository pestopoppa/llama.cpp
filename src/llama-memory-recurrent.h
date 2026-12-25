#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-memory.h"
#include "llama-gdn-kvbuffer.h"

#include <atomic>
#include <map>
#include <set>
#include <unordered_map>
#include <cstddef>
#include <cstdint>
#include <vector>

bool llama_gdn_snap_inplace_enabled();

// KPF-DASC: opt-in host-only compression of recurrent S-state checkpoints (LLAMA_RS_CKPT_COMP=bf16|int8)
enum llama_rs_ckpt_comp_mode { LLAMA_RS_CKPT_COMP_OFF = 0, LLAMA_RS_CKPT_COMP_BF16 = 1, LLAMA_RS_CKPT_COMP_INT8 = 2 };
llama_rs_ckpt_comp_mode llama_rs_ckpt_comp_from_env();
bool llama_rs_ckpt_compress_f32(const float * src, size_t n_rows, size_t row_len, llama_rs_ckpt_comp_mode mode, std::vector<uint8_t> & out);
bool llama_rs_ckpt_decompress_f32(const uint8_t * data, size_t len, size_t expected_floats, std::vector<float> & out);

// [GDN-DELTALOG] control header at the start of the log row of each cache_s tensor, read by the CPU gated_delta_net op.
// Keep in sync with ggml_gdn_deltalog_hdr (ggml-cpu/ops.cpp), which also documents the log layout
struct llama_gdn_deltalog_hdr {
    int32_t magic;
    int32_t mode;     // 0: regular op, 1: replay + forward, 2: replay src -> dst only
    int32_t n_rep;    // logged tokens to replay on the src slot first
    int32_t src;      // slot of the input state
    int32_t dst;      // slot of the final state (== src: in place, nothing is logged)
    int32_t bank_rd;
    int32_t bank_wr;
    int32_t cap;      // tokens per bank
};
static constexpr int32_t LLAMA_GDN_DELTALOG_MAGIC = 0x474C4C44;

//
// llama_memory_recurrent
//

// TODO: extract the cache state used for graph computation into llama_memory_recurrent_context_i
//       see the implementation of llama_kv_cache_context_i for an example how to do it
class llama_memory_recurrent : public llama_memory_i {
public:
    llama_memory_recurrent(
            const llama_model & model,
                    ggml_type   type_r,
                    ggml_type   type_s,
                         bool   offload,
                     uint32_t   mem_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_rs_seq,
                         bool   rs_replay,
        const layer_filter_cb & filter);

    ~llama_memory_recurrent() = default;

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

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    bool tree_accept(llama_seq_id seq_id, const int32_t * cols, int32_t n_cols) override; // [AK-DTREE-2]
    uint64_t rs_refused_rollbacks() const override { return n_rs_refused; } // [KPF-RS-1-REFUSED-CTR]
    bool seq_snap_begin(llama_seq_id seq_id, uint32_t n_back) override; // [KPF-64-SNAPSLOT-COPY]
    void seq_snap_end  (llama_seq_id seq_id)                  override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_clear_rollback(llama_seq_id seq_id)                                                override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    // INK2-V3: true when any cell belonging to an inactive sequence (not in balloc) holds live rollback
    // snapshots, OR when active sequences have unequal token counts (so an earlier ubatch could leave a
    // finished sequence with live rollback snapshots before a later ubatch swaps its cell).
    bool needs_sequential_rs_split(const llama_batch_allocr & balloc) const;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    bool prepare(const std::vector<llama_ubatch> & ubatches);

    // find a contiguous slot of memory cells and emplace the ubatch there
    bool find_slot(const llama_ubatch & ubatch);

    bool get_can_shift() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    uint32_t head = 0; // the location where the batch will be placed in the cache (see find_slot())
    uint32_t size = 0; // total number of cells, shared across all sequences
    uint32_t used = 0; // used cells (i.e. at least one seq_id)

    // number of recurrent-state snapshots per seq for rollback; tensors are widened to (1 + n_rs_seq) groups
    uint32_t n_rs_seq = 0;

    // per-seq rollback index
    std::vector<uint32_t> rs_idx;

    // [KPF-RS-1-REFUSED-CTR] partial seq_rm rollbacks refused by the shared-cell / rollback-bound / pending guards
    uint64_t n_rs_refused = 0;

    // [AK-DTREE-2] per-seq positions of the columns of the last tree ubatch (tree column order)
    std::unordered_map<llama_seq_id, std::vector<llama_pos>> tree_pos;
    // deferred commit: keep one state plane plus the inputs of the last ubatch, replay the accepted part in the next ubatch
    bool rs_replay = false;

    void set_rs_idx(llama_seq_id seq_id, uint32_t idx);

    // CAFE-4 diagnostic state, per memory instance (llama_cafe4_target_configure)
    std::atomic<int>      cafe4_mode     {0};
    std::atomic<uint64_t> cafe4_selected {0};
    std::atomic<uint64_t> cafe4_faulted  {0};

    // [KPF-64-SNAPSLOT-COPY] live (pos, rs_idx) saved by seq_snap_begin, keyed by seq
    struct snap_saved { int32_t cell_id; llama_pos pos; };
    std::unordered_map<llama_seq_id, snap_saved> snap_active;

    // [GDN-DELTALOG] LLAMA_GDN_DELTALOG=1, single-sequence CPU contexts: a verify ubatch keeps its input state in slot
    // `base`, writes the final state to slot `live` and logs the rank-1 factors of its tokens. The slot of S is tracked
    // here, separately from rs_idx, which still selects the snapshot of R (and P).
    struct deltalog {
        uint32_t row   = 0; // row of the header and the log in s_l, 0 = disabled
        uint32_t live  = 0; // slot of the current state (before the replay of n_rep tokens)
        uint32_t base  = 0; // slot of the input state of the last ubatch, if n_log > 0
        uint32_t n_log = 0; // tokens of the last ubatch in the log
        uint32_t n_rep = 0; // logged tokens the next ubatch has to replay on `live`
        uint32_t bank  = 0; // bank of the last log
        int32_t  snap  = -1; // slot exposed by seq_snap_begin
    };
    deltalog dl;

    void dl_begin_ubatch(const llama_ubatch & ubatch, bool fresh);

    // computed before each graph build
    uint32_t n = 0;

    // first zero-ed state
    int32_t rs_z = -1;

    // TODO: optimize for recurrent state needs
    struct mem_cell {
        llama_pos pos  = -1;
        int32_t   src  = -1; // used to know where states should be copied from
        int32_t   src0 = -1; // like src, but only used when setting the inputs (allowing to copy once)
        int32_t   tail = -1;

        // largest rollback whose snapshot the last ubatch guarantees: a ubatch of n <= n_rs_seq + 1 tokens
        // writes snapshots 0..n-1, a longer one only guarantees the final state (ggml_gated_delta_net)
        uint32_t rs_max = 0;

        // rs_replay: valid tokens in the pending rows, and the pending tokens the current ubatch replays
        uint32_t rs_pend = 0;
        uint32_t rs_rep  = 0;
        // [KPF-64-SNAPSLOT-COPY] highest snapshot slot the last ubatch wrote: min(n_seq_tokens, n_rs_seq + 1) - 1.
        // Unlike rs_max this is also valid for long ubatches (the op always writes the last min(n, K) states);
        // it is a READ bound for checkpoints, not a rollback bound (a long ubatch's attention rows are not
        // rolled back by it). Reset with rs_max.
        uint32_t snap_valid = 0;

        std::set<llama_seq_id> seq_id;

        bool has_seq_id(const llama_seq_id & id) const {
            return seq_id.find(id) != seq_id.end();
        }

        bool is_empty() const {
            return seq_id.empty();
        }

        bool is_same_seq(const mem_cell & other) const {
            return seq_id == other.seq_id;
        }
    };

    std::vector<mem_cell> cells;

    // per layer
    std::vector<ggml_tensor *> r_l;
    std::vector<ggml_tensor *> s_l;
    // a second conv history that must stay replicated across devices, so it cannot share the r row
    std::vector<ggml_tensor *> p_l;
    // rs_replay pending gdn inputs: k, v, and the gates then the betas
    std::vector<ggml_tensor *> spk_l;
    std::vector<ggml_tensor *> spv_l;
    std::vector<ggml_tensor *> spgb_l;

    // [GDN-KVBUFFER-VERIFY-AND-FOLD-1] opt-in (LLAMA_GDN_KVBUFFER=1) host factor-buffer pools, one per GDN layer
    // (nullptr for non-GDN layers), one slot per cell. Empty when OFF: no behavior change.
    std::vector<std::unique_ptr<llama_gdn_kvbuffer>> gdn_kvb;
    llama_gdn_kvbuffer * gdn_kvbuffer(int32_t il) const {
        return il >= 0 && (size_t) il < gdn_kvb.size() ? gdn_kvb[il].get() : nullptr;
    }

private:
    //const llama_model & model;
    const llama_hparams & hparams;

    const uint32_t n_seq_max = 1;

    // ggml contexts for the KV cache along with the allocated backend buffers:
    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> ctxs_bufs;

    ggml_backend_ptr dl_backend; // runs dl_replay, created on first use

    void dl_reset();
    void dl_rollback(uint32_t n_back);
    void dl_set_hdr(const llama_gdn_deltalog_hdr & hdr);
    void dl_replay(uint32_t src, uint32_t n_rep, uint32_t dst); // outside of a decode
    void dl_materialize();                                      // apply a pending replay

    // true if no layers - can happen if the layer filter removes all layers
    bool is_empty() const;

    size_t total_size() const;

    size_t size_r_bytes() const;
    size_t size_s_bytes() const;
    size_t size_p_bytes() const;

    void state_write_meta(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, llama_seq_id seq_id = -1) const;
    void state_write_data(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, llama_state_seq_flags flags = 0) const;

    bool state_read_meta(llama_io_read_i & io, uint32_t cell_count, llama_seq_id dest_seq_id = -1);
    bool state_read_data(llama_io_read_i & io, uint32_t cell_count, llama_state_seq_flags flags = 0);
};

class llama_memory_recurrent_context : public llama_memory_context_i {
public:
    // used for errors
    llama_memory_recurrent_context(llama_memory_status status);

    // used to create a full-cache or update context
    llama_memory_recurrent_context(
            llama_memory_recurrent * mem);

    // used to create a batch processing context from a batch
    llama_memory_recurrent_context(
            llama_memory_recurrent * mem,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_memory_recurrent_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_memory_recurrent_context specific API
    //

    uint32_t get_n_rs() const;
    uint32_t get_head() const;
    int32_t  get_rs_z() const;
    uint32_t get_size() const;

    ggml_tensor * get_r_l(int32_t il) const;
    ggml_tensor * get_s_l(int32_t il) const;
    ggml_tensor * get_p_l(int32_t il) const;
    ggml_tensor * get_spk_l (int32_t il) const;
    ggml_tensor * get_spv_l (int32_t il) const;
    ggml_tensor * get_spgb_l(int32_t il) const;

    uint32_t get_deltalog_row() const; // [GDN-DELTALOG] 0 = disabled

    int32_t s_copy(int i) const;
    bool s_copy_is_identity(uint32_t n_seqs) const;

    bool     get_rs_replay() const;
    uint32_t get_rs_rep(int i) const; // pending tokens replayed by ubatch seq i

private:
    const llama_memory_status status;

    llama_memory_recurrent * mem;

    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    // TODO: extract all the state like `head` and `n` here
    //

    const bool is_full = false;
};
