#include "llama-memory-hybrid.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-context.h"

#include <cstdlib>
#include <cstring>

//
// llama_memory_hybrid
//

llama_memory_hybrid::llama_memory_hybrid(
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
    const layer_filter_cb & filter_recr) :
    hparams(model.hparams),
    mem_attn(new llama_kv_cache(
        model,
        model.hparams,
        type_k,
        type_v,
        v_trans,
        offload,
        unified,
        kv_size,
        n_seq_max,
        n_pad,
        n_swa,
        swa_type,
        nullptr,
        filter_attn == nullptr ?
            [&](int32_t il) { return !hparams.is_recr(il); }
            : filter_attn,
        nullptr,
        nullptr
    )),
    mem_recr(new llama_memory_recurrent(
        model,
        type_r,
        type_s,
        offload,
        rs_size,
        n_seq_max,
        n_rs_seq,
        rs_replay,
        filter_recr == nullptr ?
            [&](int32_t il) { return hparams.is_recr(il); }
            : filter_recr
    )) {}

llama_memory_context_ptr llama_memory_hybrid::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    do {
        balloc.split_reset();

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;
        llama_kv_cache::slot_info_vec_t heads_attn;

        const char * pack_env = std::getenv("LLAMA_HYBRID_MIXED_SLOT_PACK");
        const bool pack = (pack_env == nullptr || std::strcmp(pack_env, "0") != 0) && !embd_all && // Wave 34B/33B: default ON (=0 disables)
            mem_attn->get_n_stream() > 1 && !mem_recr->rs_replay &&
            !mem_recr->needs_sequential_rs_split(balloc) && [&] {
                const char * cpu_fwd = std::getenv("GGML_CPU_GDN_STATE_FWD");
                if (!cpu_fwd || std::atoi(cpu_fwd) != 0) {
                    for (const auto * t : mem_recr->s_l) {
                        // CPU forwarding can alias reordered snapshot destinations.
                        if (t && ggml_backend_buft_is_host(ggml_backend_buffer_get_type(t->buffer))) {
                            return false;
                        }
                    }
                }
                const auto & batch = balloc.get_batch();
                if (!batch.token || batch.embd || batch.parent || batch.n_tokens <= 0 ||
                    (uint32_t) batch.n_tokens > n_ubatch) {
                    return false;
                }
                llama_seq_id previous = -1;
                uint32_t width = 0;
                uint32_t count = 0;
                for (int32_t i = 0; i < batch.n_tokens; ++i) {
                    if (batch.n_seq_id[i] != 1) {
                        return false;
                    }
                    const llama_seq_id seq = batch.seq_id[i][0];
                    if (seq != previous) {
                        if (seq <= previous || (width && count != width)) {
                            return false;
                        }
                        if (count) {
                            width = count;
                        }
                        previous = seq;
                        count = 0;
                    }
                    ++count;
                }
                return (!width || count == width) && count <= mem_recr->n_rs_seq + 1;
            }();

        if (pack) {
            auto ubatch = balloc.split_equal(n_ubatch, false, 0);
            heads_attn = mem_attn->prepare({ubatch});
            if (heads_attn.size() == 1 &&
                mem_attn->get_slot_pack_scratch_size(heads_attn.front()) <= 128u*1024*1024) {
                ubatch.rs_no_inplace = ubatch.n_seq_tokens > 1;
                ubatches.push_back(std::move(ubatch));
            } else {
                heads_attn.clear();
                balloc.split_reset();
            }
        }

        while (heads_attn.empty()) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (mem_attn->get_n_stream() == 1);

                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_rs_seq = mem_recr->n_rs_seq;

                ubatch = balloc.// rollback snapshots are per-row: a non-sequential split reorders cells and breaks them (C8-NP4-GARBAGE)
                split_equal(n_ubatch, !unified || n_rs_seq > 0, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // prepare the recurrent batches first
        if (!mem_recr->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache
        if (heads_attn.empty()) {
            heads_attn = mem_attn->prepare(ubatches);
        }
        if (heads_attn.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        return std::make_unique<llama_memory_hybrid_context>(
                this, std::move(heads_attn), std::move(ubatches));
    } while(false);

    return std::make_unique<llama_memory_hybrid_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid::init_full() {
    return std::make_unique<llama_memory_hybrid_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_context>(this, lctx, optimize);
}

bool llama_memory_hybrid::get_can_shift() const {
    // the recurrent part cannot be shifted (its state is not position-addressable), so the hybrid memory
    // can only shift if BOTH parts can; ANDing keeps this correct even if the recurrent answer changes
    return mem_attn->get_can_shift() && mem_recr->get_can_shift();
}

void llama_memory_hybrid::clear(bool data) {
    mem_attn->clear(data);
    mem_recr->clear(data);
}

bool llama_memory_hybrid::tree_accept(llama_seq_id seq_id, const int32_t * cols, int32_t n_cols) {
    if (!mem_recr->tree_accept(seq_id, cols, n_cols)) {
        return false;
    }
    return mem_attn->tree_accept(seq_id, cols, n_cols);
}

uint64_t llama_memory_hybrid::rs_refused_rollbacks() const {
    return mem_recr->rs_refused_rollbacks();
}

bool llama_memory_hybrid::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // Try removing from the recurrent cache first since it may fail. If it does
    // fail, the cache will not have been mutated.
    if (!mem_recr->seq_rm(seq_id, p0, p1)) {
        return false;
    }
    return mem_attn->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    mem_attn->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    mem_recr->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

// [KPF-12] attention half only. The recurrent half is never aliased: llama_memory_recurrent::seq_cp would make
// dst share src's CURRENT tail cell (it ignores p0/p1), so the caller restores dst's recurrent state from a
// checkpoint instead (state_read into dst allocates dst's own cell, see llama_memory_recurrent::state_read_meta)
bool llama_memory_hybrid::seq_cp_attn(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    return mem_attn->seq_cp_attn(seq_id_src, seq_id_dst, p0, p1);
}

bool llama_memory_hybrid::cell_stats(int64_t & n_size, int64_t & n_used, int64_t & n_shared,
                                     int32_t n_seq, int64_t * seq_private, int64_t * seq_shared) const {
    return mem_attn->cell_stats(n_size, n_used, n_shared, n_seq, seq_private, seq_shared);
}

void llama_memory_hybrid::seq_keep(llama_seq_id seq_id) {
    mem_attn->seq_keep(seq_id);
    mem_recr->seq_keep(seq_id);
}

void llama_memory_hybrid::seq_clear_rollback(llama_seq_id seq_id) {
    mem_recr->seq_clear_rollback(seq_id);
}

void llama_memory_hybrid::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    mem_attn->seq_add(seq_id, p0, p1, shift);
    mem_recr->seq_add(seq_id, p0, p1, shift);
}

void llama_memory_hybrid::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    mem_attn->seq_div(seq_id, p0, p1, d);
    mem_recr->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_hybrid::seq_pos_min(llama_seq_id seq_id) const {
    // the min of the total cache is the max of the two caches' min values
    return std::max(mem_attn->seq_pos_min(seq_id), mem_recr->seq_pos_min(seq_id));
}

llama_pos llama_memory_hybrid::seq_pos_max(llama_seq_id seq_id) const {
    // the max of the total cache is the min of the two caches' max values
    return std::min(mem_attn->seq_pos_max(seq_id), mem_recr->seq_pos_max(seq_id));
}

bool llama_memory_hybrid::set_beta(llama_seq_id seq_id, llama_pos pos, float beta) {
    // only the attention cache carries KV rows; the recurrent cache has no per-position bias
    return mem_attn->set_beta(seq_id, pos, beta);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = mem_attn->memory_breakdown();
    for (const auto & buft_size : mem_recr->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    return mb;
}

void llama_memory_hybrid::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
        mem_attn->state_write(io, seq_id, flags);
    }
    mem_recr->state_write(io, seq_id, flags);
}

void llama_memory_hybrid::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    try {
        if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
            mem_attn->state_read(io, seq_id, flags);
        }
        mem_recr->state_read(io, seq_id, flags);
    } catch (...) {
        if (seq_id == -1) {
            clear(true);
        } else {
            if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
                mem_attn->seq_rm(seq_id, -1, -1);
            }
            mem_recr->seq_rm(seq_id, -1, -1);
        }
        throw;
    }
}

llama_kv_cache * llama_memory_hybrid::get_mem_attn() const {
    return mem_attn.get();
}

llama_memory_recurrent * llama_memory_hybrid::get_mem_recr() const {
    return mem_recr.get();
}

llama_memory_hybrid_context::llama_memory_hybrid_context(llama_memory_status status) : status(status) {}

llama_memory_hybrid_context::llama_memory_hybrid_context(llama_memory_hybrid * mem) :
    ctx_attn(mem->get_mem_attn()->init_full()),
    ctx_recr(mem->get_mem_recr()->init_full()),
    status(llama_memory_status_combine(ctx_attn->get_status(), ctx_recr->get_status())) {
}

llama_memory_hybrid_context::llama_memory_hybrid_context(
        llama_memory_hybrid * mem,
              llama_context * lctx,
                       bool   optimize) :
    ctx_attn(mem->get_mem_attn()->init_update(lctx, optimize)),
    ctx_recr(mem->get_mem_recr()->init_update(lctx, optimize)),
    status(llama_memory_status_combine(ctx_attn->get_status(), ctx_recr->get_status())) {
}

llama_memory_hybrid_context::llama_memory_hybrid_context(
              llama_memory_hybrid * mem,
                  slot_info_vec_t   sinfos_attn,
        std::vector<llama_ubatch>   ubatches) :
    ubatches(std::move(ubatches)),
    // note: here we copy the ubatches. not sure if this is ideal
    ctx_attn(new llama_kv_cache_context(mem->get_mem_attn(), std::move(sinfos_attn), this->ubatches)),
    ctx_recr(new llama_memory_recurrent_context(mem->get_mem_recr(), this->ubatches)),
    status(llama_memory_status_combine(ctx_attn->get_status(), ctx_recr->get_status())) {
}

bool llama_memory_hybrid_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    ctx_attn->next();
    ctx_recr->next();

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_memory_hybrid_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    bool res = true;

    res = res & ctx_attn->apply();
    res = res & ctx_recr->apply();

    return res;
}

llama_memory_status llama_memory_hybrid_context::get_status() const {
    return status;
}

const llama_ubatch & llama_memory_hybrid_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);
    return ubatches[i_next];
}

const llama_kv_cache_context * llama_memory_hybrid_context::get_attn() const {
    return static_cast<const llama_kv_cache_context *>(ctx_attn.get());
}

const llama_memory_recurrent_context * llama_memory_hybrid_context::get_recr() const {
    return static_cast<const llama_memory_recurrent_context *>(ctx_recr.get());
}
