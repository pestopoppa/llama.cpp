#include "llama-memory-hybrid-idx.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-model.h"

#include "ggml-cpu.h"

#include <algorithm>
#include <cassert>
#include <bitset>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <stdexcept>

//
// llama_memory_hybrid_idx
//

llama_memory_hybrid_idx::llama_memory_hybrid_idx(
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
    const layer_filter_cb & filter_idx) :
    llama_memory_hybrid(
        model,
        type_k, type_v, v_trans, kv_size, n_pad, n_swa, swa_type,
        type_r, type_s, rs_size,
        n_seq_max, n_rs_seq, rs_replay, offload, unified,
        filter_attn, filter_recr),
    hparams_idx(model.hparams),
    mem_idx(filter_idx == nullptr ? nullptr : [&] {
        // MQA with a single key head of indexer_head_size, as llama_kv_cache_dsa shapes its own
        std::fill(hparams_idx.n_head_kv_arr.begin(), hparams_idx.n_head_kv_arr.end(), 1);
        hparams_idx.n_embd_head_k_full = model.hparams.indexer_head_size;
        // the indexer only reads K: allocate no V tensor
        hparams_idx.n_embd_head_v_full = 0;
        hparams_idx.n_embd_head_v_swa  = 0;

        LLAMA_LOG_INFO("%s: creating indexer KV cache, size = %u cells\n", __func__, kv_size);

        return new llama_kv_cache(
            model, hparams_idx, type_k, type_v, v_trans, offload, unified,
            kv_size, n_seq_max, n_pad, n_swa, swa_type,
            nullptr, filter_idx, nullptr, nullptr, "idx_");
    }()) {
    // [TAG_QSA_MULTI_SEQ_IDXK] several sequences per stream: log the indexer K writes for the multi-sequence map
    if (mem_idx && unified && n_seq_max > 1 && llama_qsa_multi_seq_idxk_cache_enabled()) {
        qsa_ms_obs = std::make_unique<qsa_ms_observer>();
        qsa_ms_obs->log = &qsa_ms_log;
        mem_idx->set_write_observer(qsa_ms_obs.get());
    }

    // [TAG_QSA_IDXK_CACHE] default ON; LLAMA_QSA_IDXK_CACHE=0 disables
    const char * e = getenv("LLAMA_QSA_IDXK_CACHE");
    const bool on = (e == nullptr || e[0] == 0) ? true : (atoi(e) != 0);
    if (mem_idx && on) {
        idxk_init(model, unified, n_seq_max);
    }
}

// GPU reuse is opt-in until backend parity is validated; LLAMA_QSA_IDXK_CACHE=0 disables both paths.
void llama_memory_hybrid_idx::idxk_init(const llama_model & model, bool unified, uint32_t n_seq_max) {
    const auto & hp = model.hparams;

    auto fail = [](const char * why) {
        LLAMA_LOG_DEBUG("%s: LLAMA_QSA_IDXK_CACHE ignored (%s); full indexer-key recompute\n", "idxk_init", why);
    };

    const bool gpu = model.n_devices() > 0;
    const char * e_gpu = getenv("LLAMA_QSA_IDXK_CACHE_GPU");
    if (gpu && e_gpu != nullptr && atoi(e_gpu) == 0) {
        return fail("GPU reuse requires LLAMA_QSA_IDXK_CACHE_GPU=1");
    }
    if (hp.no_alloc) {
        return fail("model tensors are not allocated");
    }
    // [TAG_QSA_MULTI_SEQ_IDXK] rows keyed on position alone would mix the sequences of a shared stream
    if (unified && n_seq_max > 1 && !qsa_ms_enabled()) {
        return fail("unified KV with several sequences per stream (LLAMA_QSA_MULTI_SEQ_IDXK_CACHE=0)");
    }

    // the meta device of LLAMA_SPLIT_MODE_TENSOR has no backend reg, so look at the devices that it wraps
    // its rows are mirrored, as are the indexer cache and projections (see llama_meta_device_get_split_state)
    auto is_rocm = [](ggml_backend_dev_t dev) {
        const size_t n_devs = ggml_backend_meta_dev_n_devs(dev); // 0: not a meta device
        for (size_t i = 0; i < std::max<size_t>(n_devs, 1); ++i) {
            const auto reg = ggml_backend_dev_backend_reg(n_devs == 0 ? dev : ggml_backend_meta_dev_simple_dev(dev, i));
            if (reg == nullptr || strcmp(ggml_backend_reg_name(reg), "ROCm") != 0) {
                return false;
            }
        }
        return true;
    };

    std::vector<int32_t> layers;
    for (int32_t il = 0; il < (int32_t) hp.n_layer(); ++il) {
        if (!mem_idx->has_layer(il) || hp.dsv4_compress_ratios[il] == 0) {
            continue;
        }
        const ggml_tensor * w = model.layers[il].index_k_norm;
        const ggml_tensor * k = mem_idx->get_k_storage(il);
        if (w == nullptr || w->buffer == nullptr || k == nullptr || k->buffer == nullptr) {
            return fail("indexer tensors are not allocated");
        }
        if (gpu) {
            const auto kb = ggml_backend_buffer_get_type(k->buffer);
            const auto wb = ggml_backend_buffer_get_type(w->buffer);
            const auto dev = ggml_backend_buft_get_device(kb);
            if (ggml_backend_buft_is_host(kb) || ggml_backend_buft_is_host(wb) || dev == nullptr ||
                ggml_backend_buft_get_device(wb) != dev || !is_rocm(dev)) {
                return fail("GPU indexer K and index_k_norm must share a ROCm device");
            }
            // the meta buffer reserves 16 views per tensor and graph, the store takes up to 3 per stream
            if (ggml_backend_meta_dev_n_devs(dev) > 0 && mem_idx->get_n_stream() > 5) {
                return fail("tensor split with more than 5 streams");
            }
        } else if (!ggml_backend_buffer_is_host(k->buffer) || !ggml_backend_buffer_is_host(w->buffer)) {
            return fail("CPU indexer tensors are not in host memory");
        }
        layers.push_back(il);
    }
    if (layers.empty()) {
        return fail("no QSA layer");
    }

    auto st = std::make_unique<llama_qsa_idxk_store>();

    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctxs;
    for (int32_t il : layers) {
        const auto buft = gpu ? ggml_backend_buffer_get_type(mem_idx->get_k_storage(il)->buffer) :
                               ggml_backend_cpu_buffer_type();
        if (ctxs.find(buft) == ctxs.end()) {
            ggml_init_params ip = { layers.size()*ggml_tensor_overhead(), nullptr, true };
            ggml_context_ptr ctx(ggml_init(ip));
            if (!ctx) {
                return fail("context allocation failed");
            }
            ctxs.emplace(buft, std::move(ctx));
        }
    }

    const uint32_t kv_size  = mem_idx->get_size();
    const uint32_t n_stream = mem_idx->get_n_stream();

    for (int32_t il : layers) {
        const uint32_t r = hp.dsv4_compress_ratios[il];
        const auto buft = gpu ? ggml_backend_buffer_get_type(mem_idx->get_k_storage(il)->buffer) :
                               ggml_backend_cpu_buffer_type();
        ggml_tensor * t = ggml_new_tensor_3d(ctxs.at(buft).get(), GGML_TYPE_F32,
                hp.indexer_head_size, (kv_size + r - 1)/r, n_stream);
        ggml_format_name(t, "idxk_cache_l%d", il);
        st->rows[il] = t;
        st->n_layers[r]++;
        if (st->state.find(r) == st->state.end()) {
            llama_qsa_idxk_validity v;
            v.r = r;
            st->state[r] = std::vector<llama_qsa_idxk_validity>(n_stream, v);
        }
    }

    size_t size = 0;
    for (auto & entry : ctxs) {
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(entry.second.get(), entry.first));
        if (!buf) {
            return fail("buffer allocation failed");
        }
        ggml_backend_buffer_clear(buf.get(), 0);
        size += ggml_backend_buffer_get_size(buf.get());
        st->ctxs_bufs.emplace_back(std::move(entry.second), std::move(buf));
    }

    LLAMA_LOG_INFO("%s: LLAMA_QSA_IDXK_CACHE=1: caching post-rope pooled indexer keys on %s, %zu layers, %u streams, %.2f MiB\n",
            __func__, gpu ? "GPU (experimental)" : "CPU", layers.size(), n_stream, size/1024.0/1024.0);

    idxk = std::move(st);
}

void llama_memory_hybrid_idx::idxk_reset() {
    ++qsa_input_epoch;
    if (idxk) {
        idxk->reset_all();
    }
    qsa_ms_reset();
}

llama_memory_hybrid_idx::~llama_memory_hybrid_idx() {
    if (mem_idx && qsa_ms_obs) {
        mem_idx->set_write_observer(nullptr);
    }
}

// [TAG_QSA_MULTI_SEQ_IDXK]
void llama_memory_hybrid_idx::qsa_ms_reset() {
    for (auto & it : qsa_ms) {
        it.second.reset();
    }
}

void llama_memory_hybrid_idx::qsa_ms_meta() {
    ++qsa_ms_log.meta;
}

const llama_qsa_ms_cache & llama_memory_hybrid_idx::qsa_ms_update(uint32_t ratio, uint32_t n_kv, const llama_ubatch & ub) const {
    GGML_ASSERT(qsa_ms_enabled() && ub.n_tokens > 0);

    std::vector<llama_seq_id> q_seq(ub.n_tokens);
    for (uint32_t i = 0; i < ub.n_tokens; ++i) {
        q_seq[i] = ub.seq_id[i][0];
    }

    auto & c = qsa_ms[ratio];
    c.update(mem_idx->get_cells(ub.seq_id[0][0]), qsa_ms_log, ratio, n_kv, q_seq,
            std::vector<llama_pos>(ub.pos, ub.pos + ub.n_tokens), ub.parent != nullptr);

    uint64_t g = qsa_ms_log.gen;
    for (const auto & it : qsa_ms) {
        g = std::min(g, it.second.need());
    }
    qsa_ms_log.trim(g);

    return c;
}

void llama_memory_hybrid_idx::qsa_ms_commit(uint32_t ratio, uint64_t build) const {
    auto it = qsa_ms.find(ratio);
    if (it != qsa_ms.end()) {
        it->second.commit(build);
    }
}

void llama_memory_hybrid_idx::qsa_ms_drop_rows(uint32_t ratio) const {
    auto it = qsa_ms.find(ratio);
    if (it != qsa_ms.end()) {
        it->second.drop_rows();
    }
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // note: repeats llama_memory_hybrid::init_batch, as the indexer needs the attention slot infos that the base context hides
    do {
        balloc.split_reset();

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;

        // Pack single-token streams only when recurrent snapshot rows can be moved safely.
        const bool packed_decode = !embd_all && !get_mem_recr()->rs_replay &&
            !get_mem_recr()->needs_sequential_rs_split(balloc) && [&] {
            const auto & batch = balloc.get_batch();
            if (!batch.token || batch.embd || batch.parent || (uint32_t) batch.n_tokens > n_ubatch) {
                return false;
            }
            llama_seq_id previous = -1;
            for (int32_t i = 0; i < batch.n_tokens; ++i) {
                if (batch.n_seq_id[i] != 1 || batch.seq_id[i][0] <= previous) {
                    return false;
                }
                previous = batch.seq_id[i][0];
            }
            return true;
        }();

        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (get_mem_attn()->get_n_stream() == 1);

                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_rs_seq = get_mem_recr()->n_rs_seq;

                ubatch = balloc.// rollback snapshots are per-row: a non-sequential split reorders cells and breaks them (C8-NP4-GARBAGE)
                split_equal(n_ubatch, !packed_decode && (!unified || n_rs_seq > 0), n_rs_seq > 0 ? n_rs_seq + 1 : 0);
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
        if (!get_mem_recr()->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache
        auto heads_attn = get_mem_attn()->prepare(ubatches);
        if (heads_attn.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // the indexer uses the attention cache's slot layout; a separate one can drift from it
        llama_kv_cache::slot_info_vec_t heads_idx;
        if (mem_idx) {
            heads_idx = heads_attn;
        }

        return std::make_unique<llama_memory_hybrid_idx_context>(
                this, std::move(heads_attn), std::move(heads_idx), std::move(ubatches));
    } while(false);

    return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_full() {
    return std::make_unique<llama_memory_hybrid_idx_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_update(llama_context * lctx, bool optimize) {
    auto context = std::make_unique<llama_memory_hybrid_idx_context>(this, lctx, optimize);
    if (context->get_status() != LLAMA_MEMORY_STATUS_NO_UPDATE) {
        idxk_reset();
    }
    return context;
}

void llama_memory_hybrid_idx::clear(bool data) {
    idxk_reset();   // [TAG_QSA_IDXK_CACHE]

    llama_memory_hybrid::clear(data);

    if (mem_idx) {
        mem_idx->clear(data);
    }
}

bool llama_memory_hybrid_idx::tree_accept(llama_seq_id seq_id, const int32_t * cols, int32_t n_cols) {
    ++qsa_input_epoch;
    qsa_ms_meta();   // [TAG_QSA_MULTI_SEQ_IDXK] drops cells, writes no K
    // [TAG_QSA_IDXK_CACHE] invalidate cached pooled blocks overlapping the accepted/dropped tree tail
    if (idxk && mem_idx) {
        const uint32_t  strm  = mem_idx->get_seq_stream(seq_id);
        const llama_pos p_max = mem_idx->seq_pos_max(seq_id);
        idxk->on_write((int32_t) strm, std::max<llama_pos>(0, p_max - 64));
    }

    if (!llama_memory_hybrid::tree_accept(seq_id, cols, n_cols)) {
        return false;
    }

    if (mem_idx) {
        return mem_idx->tree_accept(seq_id, cols, n_cols);
    }

    return true;
}

bool llama_memory_hybrid_idx::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    ++qsa_input_epoch;
    qsa_ms_meta();   // [TAG_QSA_MULTI_SEQ_IDXK] drops cells, writes no K: kept blocks are matched on their cells again
    // [TAG_QSA_IDXK_CACHE] before the removal, and even if it is refused: a rollback then re-decodes
    // these positions, possibly into the same cells with other tokens
    if (idxk) {
        idxk->on_write(seq_id < 0 ? -1 : (int32_t) mem_idx->get_seq_stream(seq_id), p0);
    }

    // same order as llama_memory_hybrid::seq_rm: the recurrent cache can refuse, so try it first
    if (!get_mem_recr()->seq_rm(seq_id, p0, p1)) {
        return false;
    }

    if (mem_idx) {
        mem_idx->seq_rm(seq_id, p0, p1);
    }

    return get_mem_attn()->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid_idx::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // [TAG_QSA_IDXK_CACHE] rare: forget every position-keyed row
    ++qsa_input_epoch;
    if (idxk) {
        idxk->reset_all();
    }
    if (mem_idx && mem_idx->get_n_stream() == 1) {
        qsa_ms_meta();   // [TAG_QSA_MULTI_SEQ_IDXK] one stream: seq_cp only adds sequences to cells, no K moves
    } else {
        qsa_ms_reset();
    }

    llama_memory_hybrid::seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (mem_idx) {
        mem_idx->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    }
}

void llama_memory_hybrid_idx::seq_keep(llama_seq_id seq_id) {
    idxk_reset();   // [TAG_QSA_IDXK_CACHE] rare: forget everything

    llama_memory_hybrid::seq_keep(seq_id);

    if (mem_idx) {
        mem_idx->seq_keep(seq_id);
    }
}

void llama_memory_hybrid_idx::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    idxk_reset();   // [TAG_QSA_IDXK_CACHE] rare: forget everything

    llama_memory_hybrid::seq_add(seq_id, p0, p1, shift);

    if (mem_idx) {
        mem_idx->seq_add(seq_id, p0, p1, shift);
    }
}

void llama_memory_hybrid_idx::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    idxk_reset();   // [TAG_QSA_IDXK_CACHE] rare: forget everything

    llama_memory_hybrid::seq_div(seq_id, p0, p1, d);

    if (mem_idx) {
        mem_idx->seq_div(seq_id, p0, p1, d);
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = llama_memory_hybrid::memory_breakdown();

    if (mem_idx) {
        for (const auto & buft_size : mem_idx->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }

    if (idxk) {
        for (const auto & entry : idxk->ctxs_bufs) {
            mb[ggml_backend_buffer_get_type(entry.second.get())] += ggml_backend_buffer_get_size(entry.second.get());
        }
    }

    return mb;
}

void llama_memory_hybrid_idx::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    llama_memory_hybrid::state_write(io, seq_id, flags);

    // [TAG_HYBRID_IDX_STATE] the indexer section goes last, so it is a pure suffix: an old reader stops early instead of misparsing it
    // The indexer mirrors the context-sized attention cache, not a separate 8K raw-key ring.
    // PARTIAL_ONLY omits both: restore requires their live prefix cells to remain intact.
    // Full state includes indexer keys; derived pooled idxk rows are invalidated on read.
    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
        if (mem_idx) {
            mem_idx->state_write(io, seq_id, flags);
        }
    }

}

void llama_memory_hybrid_idx::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    // note: repeats llama_memory_hybrid::state_read
    // the indexer needs the attention cache's cells, and a half-failed restore must leave all three caches alike

    // [TAG_HYBRID_IDX_SINFO]
    // the indexer restore adopts the attention cache's layout instead of searching for cells of its own
    // two find_slot calls agree only while both caches see the same occupancy, which a restore cannot promise
    llama_kv_cache::slot_info_vec_t sinfos_attn;

    idxk_reset();   // [TAG_QSA_IDXK_CACHE]

    try {
        if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
            get_mem_attn()->state_read_sinfo(io, seq_id, flags, mem_idx ? &sinfos_attn : nullptr, nullptr);
        }

        get_mem_recr()->state_read(io, seq_id, flags);

        // [TAG_HYBRID_IDX_STATE] must mirror the write order in state_write
        if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
            if (mem_idx) {
                mem_idx->state_read_sinfo(io, seq_id, flags, nullptr, &sinfos_attn);
            }
        }

    } catch (...) {
        // a half-restored context is the one state the indexer cannot fix by itself: attention holds new cells, the indexer old ones
        // drop what was being restored from all of them, which is a state they do agree on.
        state_drop(seq_id);

        throw;
    }
}

void llama_memory_hybrid_idx::state_drop(llama_seq_id seq_id) {
    idxk_reset();   // [TAG_QSA_IDXK_CACHE]

    // dropped directly, not via seq_rm: the recurrent cache may refuse it and then only the other two get cleared
    if (seq_id < 0) {
        clear(true);

        return;
    }

    get_mem_attn()->seq_rm(seq_id, -1, -1);
    get_mem_recr()->seq_rm(seq_id, -1, -1);

    if (mem_idx) {
        mem_idx->seq_rm(seq_id, -1, -1);
    }
}

llama_kv_cache * llama_memory_hybrid_idx::get_mem_idx() const {
    return mem_idx.get();
}

//
// llama_memory_hybrid_idx_context
//

// streams in each ubatch's slot info, matching get_k/get_v's `ns`
static std::vector<uint32_t> llama_memory_hybrid_idx_ns(const llama_kv_cache::slot_info_vec_t & sinfos) {
    std::vector<uint32_t> res;
    res.reserve(sinfos.size());

    for (const auto & sinfo : sinfos) {
        res.push_back(sinfo.n_stream());
    }

    return res;
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_status status) :
    llama_memory_hybrid_context(status) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem) :
    llama_memory_hybrid_context(mem),
    mem(mem),
    // graph reservation walks a full context, and qwen4exp builds the sparse attention only when this is set
    // without it the reserved worst case is the dense graph, so ggml-alloc must grow the buffer on the first decode
    ns_ubatch(mem->get_mem_idx() == nullptr ?
        std::vector<uint32_t>() : std::vector<uint32_t>{ mem->get_mem_idx()->get_n_stream() }),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx())) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                  llama_context * lctx,
                           bool   optimize) :
    llama_memory_hybrid_context(mem, lctx, optimize),
    mem(mem) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                slot_info_vec_t   sinfos_attn,
                slot_info_vec_t   sinfos_idx,
      std::vector<llama_ubatch>   ubatches) :
    // note: the base copies the ubatches; ctx_idx gets a copy of its own
    llama_memory_hybrid_context(mem, std::move(sinfos_attn), ubatches),
    mem(mem),
    ns_ubatch(llama_memory_hybrid_idx_ns(sinfos_idx)),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx(), std::move(sinfos_idx), ubatches)),
    idxk_batch(true) {}

bool llama_memory_hybrid_idx_context::next() {
    // [TAG_QSA_IDXK_CACHE] next() is reached only after the ubatch computed successfully, so this is
    // where the rows its graph wrote become valid. A plan whose graph did not write every layer's rows
    // (fallback graph, fused decode, a partial graph) commits nothing.
    if (auto * st = mem ? mem->get_idxk() : nullptr) {
        for (const auto & it : idxk_plans) {
            const idxk_plan & pl = it.second;
            const auto nl = st->n_layers.find(it.first);
            if (!pl.on || !pl.batch || nl == st->n_layers.end() || pl.n_written != nl->second) {
                continue;
            }
            if (pl.multi) {
                mem->qsa_ms_commit(it.first, pl.ms_build);   // [TAG_QSA_MULTI_SEQ_IDXK]
                continue;
            }
            auto & vs = st->state.at(it.first);
            for (size_t s = 0; s < pl.dense_ns.size(); ++s) {
                vs.at(pl.streams.at(s)).commit_dense(pl.dense_ns[s], (llama_pos) pl.dense_ns[s] - 1);
            }
            for (size_t s = 0; s < pl.blk_cells.size(); ++s) {
                vs.at(pl.streams.at(s)).commit(pl.blk_cells[s].data(), pl.filled[s].data(), pl.n_blocks, pl.min_pos[s]);
            }
        }
    }
    idxk_plans.clear();

    if (ctx_idx) {
        ctx_idx->next();
    }

    ++i_cur;

    return llama_memory_hybrid_context::next();
}

bool llama_memory_hybrid_idx_context::apply() {
    bool res = llama_memory_hybrid_context::apply();

    if (ctx_idx) {
        res = res & ctx_idx->apply();
    }

    // [TAG_QSA_IDXK_CACHE] this ubatch (re)writes its positions in every stream it touches: every cached
    // block reaching the lowest of them is stale from here on, whatever happens to the compute
    idxk_plans.clear();
    if (auto * st = mem ? mem->get_idxk() : nullptr) {
        if (idxk_batch && ctx_idx) {
            const llama_ubatch & ub = get_ubatch();
            std::map<uint32_t, llama_pos> min_pos;
            for (uint32_t i = 0; i < ub.n_tokens; ++i) {
                for (int32_t k = 0; k < ub.n_seq_id[i]; ++k) {
                    const uint32_t strm = mem->get_mem_idx()->get_seq_stream(ub.seq_id[i][k]);
                    auto mp = min_pos.find(strm);
                    if (mp == min_pos.end() || ub.pos[i] < mp->second) {
                        min_pos[strm] = ub.pos[i];
                    }
                }
            }
            for (const auto & mp : min_pos) {
                st->on_write((int32_t) mp.first, mp.second);
            }
        }
    }

    return res;
}

std::vector<uint32_t> llama_memory_hybrid_idx_context::qsa_dense_ns(const llama_ubatch & ub) const {
    const uint32_t ns = get_n_stream();
    if (!llama_qsa_incr_input_enabled() || !idxk_batch || !ctx_idx || ns > 16 ||
        ub.n_tokens != ns || ub.n_seqs_unq != ns || ub.parent || ub.has_2d_pos()) {
        return {};
    }
    std::vector<uint32_t> counts;
    for (uint32_t s = 0; s < ns; ++s) {
        if (ub.n_seq_id[s] != 1 || ub.pos[s] < 0) { return {}; }
        const auto seq = ub.seq_id[s][0];
        if (get_idx()->get_stream(s) != mem->get_mem_idx()->get_seq_stream(seq)) { return {}; }
        const uint32_t n = get_idx()->get_cells(seq).qsa_dense_prefix(seq);
        if (!n || n > get_idx()->get_n_kv() || ub.pos[s] != (llama_pos) n - 1) { return {}; }
        counts.push_back(n);
    }
    return counts;
}

// [TAG_QSA_IDXK_CACHE]
const llama_memory_hybrid_idx_context::idxk_plan & llama_memory_hybrid_idx_context::get_idxk_plan(uint32_t ratio) const {
    auto found = idxk_plans.find(ratio);
    if (found != idxk_plans.end()) {
        return found->second;
    }

    idxk_plan & pl = idxk_plans[ratio];   // starts off: every early return below is the full recompute

    auto * st = mem ? mem->get_idxk() : nullptr;
    const auto * kvc = get_idx();
    if (st == nullptr || kvc == nullptr || st->state.find(ratio) == st->state.end()) {
        return pl;
    }

    const uint32_t r        = ratio;
    const uint32_t n_kv     = kvc->get_n_kv();
    static const bool short_skip_enabled = [] {
        const char * v = getenv("LLAMA_Q4_QSA_SHORT_SKIP");
        return v == nullptr || atoi(v) != 0;
    }();
    if (idxk_batch && short_skip_enabled && n_kv <= mem->get_indexer_top_k()) {
        return pl;
    }
    // [TAG_QSA_MULTI_SEQ] the position-keyed rows cannot hold a stream shared by several sequences
    // [TAG_QSA_MULTI_SEQ_IDXK] the multi-sequence layout can, unless LLAMA_QSA_MULTI_SEQ_IDXK_CACHE=0 (tree batches: off)
    const bool multi = idxk_batch && mem->get_mem_idx()->get_n_stream() == 1 && get_ubatch().n_tokens > 0 &&
            llama_qsa_multi_seq(kvc->get_cells(get_ubatch().seq_id[0][0]));
    if (multi && (!mem->qsa_ms_enabled() || get_ubatch().parent != nullptr)) {
        return pl;
    }
    const uint32_t n_blocks = (n_kv + r - 1)/r;
    const uint32_t s0       = kvc->get_s0();
    const uint32_t ns       = get_n_stream();

    const auto & vs = st->state.at(ratio);
    if (n_blocks == 0 || ns == 0) {
        return pl;
    }

    pl.n_blocks = n_blocks;
    pl.s0       = s0;
    for (uint32_t s = 0; s < ns; ++s) {
        const uint32_t stream = kvc->get_stream(s);
        if (stream >= vs.size()) { return pl; }
        pl.streams.push_back(stream);
    }

    if (!idxk_batch) {
        // the reservation graph: recompute everything, the worst case, and commit nothing
        mem->qsa_ms_drop_rows(ratio);
        pl.on = true;
        return pl;
    }

    if (multi) {
        // [TAG_QSA_MULTI_SEQ_IDXK] rows [0, n_valid) of the canonical layout are exact; the position-keyed ones go
        const auto & ms = mem->qsa_ms_update(ratio, n_kv, get_ubatch());
        if (ms.spill || ns != 1 || ms.map.n_blocks != n_blocks) {
            pl.streams.clear();
            return pl;
        }
        st->state.at(ratio).at(pl.streams[0]).reset();
        pl.multi    = true;
        pl.ms_build = ms.build;
        pl.c        = llama_qsa_idxk_split(ms.n_valid, n_blocks, 64);
        pl.batch    = true;
        pl.on       = true;
        return pl;
    }
    mem->qsa_ms_drop_rows(ratio);   // [TAG_QSA_MULTI_SEQ_IDXK] the step below writes rows by position

    const llama_ubatch & ub = get_ubatch();
    if (ub.n_tokens == 0 || ub.n_tokens % ns != 0) {
        return pl;
    }
    const uint32_t n_tps = ub.n_tokens/ns;

    if (auto counts = qsa_dense_ns(ub); !counts.empty()) {
        uint32_t reuse = UINT32_MAX;
        for (uint32_t s = 0; s < ns; ++s) {
            const auto & v = vs[pl.streams[s]];
            reuse = std::min(reuse, v.dense ? std::min(v.n_valid, counts[s]/r) : 0);
        }
        pl.dense_ns = std::move(counts);
        pl.c = llama_qsa_idxk_split(reuse, n_blocks, 64);
        pl.batch = true;
        pl.on = true;
        return pl;
    }

    pl.blk_cells.assign(ns, std::vector<int32_t>((size_t) r*n_blocks));
    pl.filled   .assign(ns, std::vector<int32_t>(n_blocks));
    pl.min_pos  .assign(ns, INT_MAX);

    std::vector<llama_pos> cell_pos(n_kv);
    uint32_t n_reuse = UINT32_MAX;

    for (uint32_t s = 0; s < ns; ++s) {
        // the same stream -> cells resolution set_input_qsa uses
        const llama_seq_id seq = ub.seq_id[s*n_tps][0];
        if (kvc->get_stream(s) != mem->get_mem_idx()->get_seq_stream(seq)) {
            return pl;
        }
        for (uint32_t ii = 0; ii < n_tps; ++ii) {
            pl.min_pos[s] = std::min(pl.min_pos[s], ub.pos[s*n_tps + ii]);
        }
        const llama_pos tree_cut = ub.parent ? (pl.min_pos[s] / (llama_pos) r) * (llama_pos) r : INT_MAX;
        const auto & cells = kvc->get_cells(seq);
        for (uint32_t j = 0; j < n_kv; ++j) {
            const llama_pos p = cells.is_empty(j) ? -1 : cells.pos_get(j);
            // [AK-DTREE-2] tree siblings share positions >= min_pos; leave tail blocks overlapping the tree unpooled
            cell_pos[j] = (p >= tree_cut) ? -1 : p;
        }
        if (!llama_qsa_idxk_map(r, n_blocks, cell_pos.data(), n_kv, pl.blk_cells[s].data(), pl.filled[s].data())) {
            return pl;   // a position past the block window
        }
        n_reuse = std::min(n_reuse, vs[pl.streams[s]].n_reusable(pl.blk_cells[s].data(), pl.filled[s].data(), n_blocks));
    }

    // 64 blocks of slack: the split moves once every 64*ratio tokens, so most decode steps reuse the graph
    pl.c     = llama_qsa_idxk_split(n_reuse, n_blocks, 64);
    pl.batch = true;
    pl.on    = true;

    return pl;
}

ggml_tensor * llama_memory_hybrid_idx_context::get_idxk_rows(int32_t il) const {
    auto * st = mem ? mem->get_idxk() : nullptr;
    if (st == nullptr) {
        return nullptr;
    }
    const auto it = st->rows.find(il);
    return it == st->rows.end() ? nullptr : it->second;
}

void llama_memory_hybrid_idx_context::idxk_mark_written(uint32_t ratio, uint32_t c, int32_t n_layers) const {
    auto it = idxk_plans.find(ratio);
    // a graph built for another split must never run against this plan
    GGML_ASSERT(it != idxk_plans.end() && it->second.on && it->second.c == c && "qsa idxk: graph/plan split mismatch");
    it->second.n_written = n_layers;
}

const llama_kv_cache_context * llama_memory_hybrid_idx_context::get_idx() const {
    return static_cast<const llama_kv_cache_context *>(ctx_idx.get());
}

uint32_t llama_memory_hybrid_idx_context::get_n_stream() const {
    GGML_ASSERT(i_cur < ns_ubatch.size());

    return ns_ubatch[i_cur];
}

void llama_memory_hybrid_idx_context::set_input_qsa(
        ggml_tensor * cell_blk,
        ggml_tensor * blk_cells,
        ggml_tensor * blk_pos,
        ggml_tensor * bias,
        const llama_ubatch * ubatch,
        uint32_t ratio,
        bool blk_bias,
        uint32_t blk0,
        qsa_input_state * input_state) const {
    GGML_ASSERT(ratio > 0);
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);

    const bool has_cell_blk  = cell_blk->buffer  != nullptr;
    const bool has_blk_cells = blk_cells->buffer != nullptr;
    const bool has_blk_pos   = blk_pos->buffer   != nullptr;
    const bool has_bias      = bias->buffer      != nullptr;

    GGML_ASSERT(!has_cell_blk  || ggml_backend_buffer_is_host(cell_blk->buffer));
    GGML_ASSERT(!has_blk_cells || ggml_backend_buffer_is_host(blk_cells->buffer));
    GGML_ASSERT(!has_blk_pos   || ggml_backend_buffer_is_host(blk_pos->buffer));
    GGML_ASSERT(!has_bias      || ggml_backend_buffer_is_host(bias->buffer));

    const int64_t n_kv     = cell_blk->ne[0];
    const int64_t n_ns     = cell_blk->ne[1];        // streams in this ubatch
    const int64_t n_blocks = (n_kv + ratio - 1)/ratio;
    const int64_t n_bc     = blk_cells->ne[0]/ratio;    // [TAG_W37B_P1] blk_cells holds blocks [bc0, n_blocks)
    const int64_t bc0      = n_blocks - n_bc;
    const int64_t n_pb     = blk_pos->ne[0]/(4*n_ns);   // [TAG_QSA_IDXK_CACHE] == n_blocks unless the cache splits
    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t r        = ratio;

    GGML_ASSERT(n_tokens % n_ns == 0);
    GGML_ASSERT(bc0 == 0 || bc0 == (int64_t) blk0);
    const int64_t n_tps = n_tokens/n_ns;             // tokens per stream

    int32_t * dst_cell_blk  = has_cell_blk  ? (int32_t *) cell_blk->data  : nullptr;
    int32_t * dst_blk_cells = has_blk_cells ? (int32_t *) blk_cells->data : nullptr;
    int32_t * dst_blk_pos   = has_blk_pos   ? (int32_t *) blk_pos->data   : nullptr;
    float   * dst_bias      = has_bias      ? (float   *) bias->data      : nullptr;

    // [TAG_QSA_MULTI_SEQ] with --kv-unified all slots share one stream, and a position no longer names one cell
    const bool multi_seq = mem->get_mem_idx()->get_n_stream() == 1 &&
        llama_qsa_multi_seq(mem->get_mem_idx()->get_cells(ubatch->seq_id[0][0]));

    ggml_tensor * tensors[] = { cell_blk, blk_cells, blk_pos, bias };
    bool eligible = !multi_seq && llama_qsa_incr_input_enabled() && blk_bias && input_state && idxk_batch &&
        !ubatch->parent && !ubatch->has_2d_pos() && n_tokens >= 1 && n_tokens <= 16 &&
        (n_ns == 1 || n_tps == 1) && ubatch->n_seqs_unq == n_tokens &&
        (cell_blk->flags & GGML_TENSOR_FLAG_INPUT_INCREMENTAL);
    std::vector<llama_seq_id> seqs;
    std::vector<llama_pos> queries;
    std::bitset<LLAMA_MAX_SEQ> seen;
    for (int64_t i = 0; eligible && i < n_tokens; ++i) {
        eligible = ubatch->n_seq_id[i] == 1 && ubatch->pos[i] >= 0;
        if (!eligible) { break; }
        const auto id = ubatch->seq_id[i][0];
        eligible = id >= 0 && id < LLAMA_MAX_SEQ && !seen.test(id);
        if (!eligible) { break; }
        seen.set(id);
        seqs.push_back(id);
        queries.push_back(ubatch->pos[i]);
    }
    std::vector<uint32_t> counts;
    std::vector<uint64_t> revisions;
    for (int64_t s = 0; eligible && s < n_ns; ++s) {
        const auto id = seqs[s*n_tps];
        eligible = get_idx()->get_stream(s) == mem->get_mem_idx()->get_seq_stream(id);
        const auto & cells = get_idx()->get_cells(id);
        const auto n = cells.qsa_append_prefix();
        eligible = eligible && n && n <= (uint32_t) n_kv;
        for (int64_t t = 0; eligible && t < n_tps; ++t) {
            eligible = cells.seq_pos_max(seqs[s*n_tps + t]) == queries[s*n_tps + t];
        }
        counts.push_back(n);
        revisions.push_back(cells.qsa_append_revision());
    }
    if (eligible) {
        auto & state = *input_state;
        bool append = state.owner == mem && state.n && state.epoch == mem->get_qsa_input_epoch() &&
            state.blk0 == blk0 && state.ratio == ratio && state.s0 == get_idx()->get_s0() &&
            state.seqs == seqs && state.revisions == revisions && state.counts.size() == counts.size();
        for (size_t k = 0; k < 4; ++k) {
            append = append && state.tensors[k] == tensors[k] && state.buffers[k] == tensors[k]->buffer &&
                state.data[k] == tensors[k]->data && state.bytes[k] == ggml_nbytes(tensors[k]);
            for (size_t d = 0; d < GGML_MAX_DIMS; ++d) {
                append = append && state.ne[k][d] == tensors[k]->ne[d] && state.nb[k][d] == tensors[k]->nb[d];
            }
            state.ranges[k].clear();
        }
        for (size_t i = 0; append && i < queries.size(); ++i) {
            append = queries[i] == state.queries[i] + 1;
        }
        for (size_t s = 0; append && s < counts.size(); ++s) {
            append = counts[s] == state.counts[s] + (uint32_t) n_tps;
        }
        state.filled.resize(n_ns);
        if (!append && dst_blk_pos) {
            for (int64_t sec = 0; sec < 4; ++sec)
                for (int64_t s = 0; s < n_ns; ++s)
                    for (int64_t b = 0; b < n_pb; ++b)
                        dst_blk_pos[sec*n_ns*n_pb + s*n_pb + b] = (blk0 + b)*ratio;
        }
        for (int64_t s = 0; s < n_ns; ++s) {
            const auto & cells = get_idx()->get_cells(seqs[s*n_tps]);
            std::vector<llama_pos> q(queries.begin() + s*n_tps, queries.begin() + (s + 1)*n_tps);
            std::vector<llama_pos> old_q;
            if (append) { old_q.assign(state.queries.begin() + s*n_tps, state.queries.begin() + (s + 1)*n_tps); }
            auto publish = [&](size_t k, size_t element) {
                if (!append) { return; }
                const size_t stride = k == 0 ? n_kv : k == 1 ? ratio*n_bc : n_tps*n_blocks;
                state.ranges[k].push_back({ (s*stride + element)*sizeof(int32_t), sizeof(int32_t) });
            };
            llama_qsa_append_input(ratio, n_kv, counts[s], append ? state.counts[s] : 0, q, old_q,
                    state.filled[s], [&](uint32_t j) { return cells.pos_get(j); }, publish,
                    dst_cell_blk ? dst_cell_blk + s*n_kv : nullptr,
                    dst_blk_cells ? dst_blk_cells + s*ratio*n_bc : nullptr,
                    dst_bias ? dst_bias + s*n_tps*n_blocks : nullptr, (uint32_t) bc0);
        }
        for (size_t k = 0; k < 4; ++k) {
            if (tensors[k]->buffer) {
                auto & ranges = state.ranges[k];
                std::sort(ranges.begin(), ranges.end(), [](const auto & a, const auto & b) { return a.offset < b.offset; });
                size_t used = 0;
                for (const auto range : ranges) {
                    if (used && range.offset <= ranges[used - 1].offset + ranges[used - 1].size) {
                        auto & prev = ranges[used - 1];
                        prev.size = std::max(prev.offset + prev.size, range.offset + range.size) - prev.offset;
                    } else { ranges[used++] = range; }
                }
                ranges.resize(used);
                if (append) { ggml_backend_tensor_set_input_dirty_ranges(tensors[k], ranges.data(), ranges.size()); }
                else { ggml_backend_tensor_set_input_dirty(tensors[k], 0, ggml_nbytes(tensors[k])); }
            }
            state.tensors[k] = tensors[k];
            state.buffers[k] = tensors[k]->buffer;
            state.data[k] = tensors[k]->data;
            state.bytes[k] = ggml_nbytes(tensors[k]);
            std::copy(tensors[k]->ne, tensors[k]->ne + GGML_MAX_DIMS, state.ne[k]);
            std::copy(tensors[k]->nb, tensors[k]->nb + GGML_MAX_DIMS, state.nb[k]);
        }
        state.owner = mem;
        state.n = 1;
        state.epoch = mem->get_qsa_input_epoch();
        state.blk0 = blk0;
        state.ratio = ratio;
        state.s0 = get_idx()->get_s0();
        state.counts = std::move(counts);
        state.revisions = std::move(revisions);
        state.seqs = std::move(seqs);
        state.queries = std::move(queries);
        return;
    }
    if (input_state) {
        input_state->n = 0;
    }
    for (auto * t : tensors) {
        if (t->flags & GGML_TENSOR_FLAG_INPUT_INCREMENTAL) {
            ggml_backend_tensor_set_input_dirty(t, 0, ggml_nbytes(t));
        }
    }

    if (multi_seq) {
        // [TAG_QSA_MULTI_SEQ_IDXK] with the cache, blocks [blk0, n_blocks) are recomputed (get_idxk_plan); without it, all
        GGML_ASSERT(n_ns == 1 && (bc0 == 0 || bc0 == (int64_t) blk0) && n_pb == n_blocks - (int64_t) blk0);
        GGML_ASSERT(blk0 == 0 || mem->qsa_ms_enabled());

        const auto & cells = mem->get_mem_idx()->get_cells(ubatch->seq_id[0][0]);

        std::vector<llama_seq_id> q_seq(n_tokens);
        for (int64_t i = 0; i < n_tokens; ++i) {
            q_seq[i] = ubatch->seq_id[i][0];
        }

        llama_qsa_seq_map built;
        if (!mem->qsa_ms_enabled()) {
            built.build(cells, ratio, (uint32_t) n_kv, q_seq,
                    std::vector<llama_pos>(ubatch->pos, ubatch->pos + n_tokens), ubatch->parent != nullptr);
        }
        const llama_qsa_seq_map & map = mem->qsa_ms_enabled() ?
            mem->qsa_ms_update(ratio, (uint32_t) n_kv, *ubatch).map : built;
        GGML_ASSERT(map.n_blocks == (uint32_t) n_blocks);

        if (dst_cell_blk) {
            std::copy(map.cell_blk.begin(), map.cell_blk.end(), dst_cell_blk);
        }
        if (dst_blk_cells) {
            std::copy(map.blk_cells.begin() + bc0*r, map.blk_cells.end(), dst_blk_cells);
        }
        for (int64_t sec = 0; dst_blk_pos && sec < 4; ++sec) {
            std::copy(map.blk_pos.begin() + blk0, map.blk_pos.end(), dst_blk_pos + sec*n_pb);
        }
        for (int64_t i = 0; dst_bias && i < n_tokens; ++i) {
            const size_t    k    = map.seq_index(q_seq[i]);
            const llama_pos q    = ubatch->pos[i];
            const llama_pos tail = map.tail_start(k, q);
            if (blk_bias) {
                for (int64_t b = 0; b < n_blocks; ++b) {
                    dst_bias[i*n_blocks + b] = map.bias(k, (uint32_t) b, tail);
                }
                continue;
            }
            for (int64_t j = 0; j < n_kv; ++j) {
                const bool visible = !cells.is_empty(j) && cells.seq_has(j, q_seq[i]) && cells.pos_get(j) <= q;
                dst_bias[i*n_kv + j] = visible ? map.bias(k, (uint32_t) map.cell_blk[j], tail) : -INFINITY;
            }
        }

        return;
    }

    // block b covers [b*ratio, (b+1)*ratio), so its first token is at b*ratio
    // all mrope sections carry it: exact for text, approximate for images
    if (dst_blk_pos != nullptr) {
        for (int64_t sec = 0; sec < 4; ++sec) {
            for (int64_t s = 0; s < n_ns; ++s) {
                for (int64_t b = 0; b < n_pb; ++b) {
                    dst_blk_pos[sec*(n_pb*n_ns) + s*n_pb + b] = (int32_t) ((blk0 + b)*r);
                }
            }
        }
    }

    if (dst_cell_blk == nullptr && dst_blk_cells == nullptr && dst_bias == nullptr) {
        return;
    }

    // one pass per stream: cell j is a different token in each, so no mapping is shared
    std::vector<int32_t> blk_of(n_kv);
    std::vector<int32_t> filled(n_blocks);

    for (int64_t s = 0; s < n_ns; ++s) {
        // ubatch index s*n_tps belongs to this stream; ask which cells array it uses
        const llama_seq_id seq_of_stream = ubatch->seq_id[s*n_tps][0];
        const auto & cells = mem->get_mem_idx()->get_cells(seq_of_stream);

        int32_t * cur_cell_blk  = dst_cell_blk  ? dst_cell_blk  + s*n_kv           : nullptr;
        int32_t * cur_blk_cells = dst_blk_cells ? dst_blk_cells + s*(r*n_bc)       : nullptr;

        // an incomplete block cannot be pooled; the bias below forces those tail cells in
        // -1 means no usable block, and block 0 only keeps the gather in range
        std::fill(blk_of.begin(),  blk_of.end(),  -1);
        std::fill(filled.begin(),  filled.end(),   0);
        if (cur_blk_cells != nullptr) {
            std::fill(cur_blk_cells, cur_blk_cells + r*n_bc, 0);
        }

        // [AK-DTREE-2] in a tree batch, sibling columns share positions >= tree_p0; keep all blocks
        // starting at tree_p0/r unpooled and always in the QSA tail (causal tree kq_mask filters siblings)
        llama_pos tree_cut = INT_MAX;
        if (ubatch->parent != nullptr) {
            llama_pos tree_p0 = INT_MAX;
            for (int64_t ii = 0; ii < n_tps; ++ii) {
                tree_p0 = std::min(tree_p0, ubatch->pos[s*n_tps + ii]);
            }
            if (tree_p0 >= 0 && tree_p0 < INT_MAX) {
                tree_cut = (tree_p0 / r) * r;
            }
        }

        // a cell no block covers needs its own -inf, which a per-block bias cannot carry
        // every cache path keeps the position below the cell window, so this stays false
        bool oor = false;

        for (int64_t j = 0; j < n_kv; ++j) {
            if (cells.is_empty(j)) {
                continue;
            }

            const llama_pos p = cells.pos_get(j);
            const int64_t   b = p/r;

            if (b >= n_blocks) {
                oor = true;
                continue;
            }

            blk_of[j] = (int32_t) b;
            if (p < tree_cut) {
                if (cur_blk_cells != nullptr && b >= bc0) {
                    cur_blk_cells[(b - bc0)*r + (p%r)] = (int32_t) j;
                }
                filled[b]++;
            }
        }

        GGML_ASSERT((!blk_bias || !oor) && "qsa: cell position runs past the cell window");

        // per-block mode keeps an unpooled cell's real block, so the block's own -inf reaches it
        // per-cell mode carries that -inf itself and only needs the gather in range
        if (cur_cell_blk != nullptr) {
            for (int64_t j = 0; j < n_kv; ++j) {
                if (blk_of[j] >= 0 && filled[blk_of[j]] < r && !blk_bias) {
                    blk_of[j] = -1;
                }
                cur_cell_blk[j] = blk_of[j] < 0 ? 0 : blk_of[j];
            }
        }

        if (dst_bias == nullptr) {
            continue;
        }

        for (int64_t ii = 0; ii < n_tps; ++ii) {
            const int64_t      i      = s*n_tps + ii;
            const llama_seq_id seq_id = ubatch->seq_id[i][0];
            const llama_pos    q      = ubatch->pos[i];

            // the tail is an incomplete block and is always visible, as in the reference
            const llama_pos tail_start = std::min<llama_pos>((q + 1)/r*r, tree_cut);

            if (blk_bias) {
                // a block sits wholly inside or outside the tail, so one value covers it
                // the caller adds the attention mask, which drops empty, foreign and future cells
                float * cur_blk_bias = dst_bias + i*n_blocks;

                for (int64_t b = 0; b < n_blocks; ++b) {
                    // finite, so it can never meet a -inf and produce a nan
                    cur_blk_bias[b] = b*r >= tail_start ? 1e9f : (filled[b] < r ? -INFINITY : 0.0f);
                }

                continue;
            }

            float * cur_bias = dst_bias + i*n_kv;

            for (int64_t j = 0; j < n_kv; ++j) {
                float v = -INFINITY;

                if (!cells.is_empty(j) && cells.seq_has(j, seq_id) && cells.pos_get(j) <= q) {
                    // finite, so it can never meet a -inf and produce a nan
                    v = cells.pos_get(j) >= tail_start ? 1e9f : (blk_of[j] < 0 ? -INFINITY : 0.0f);
                }

                cur_bias[j] = v;
            }
        }
    }
}
