// [TAG_QSA_IDXK_CACHE] LLAMA_QSA_IDXK_CACHE=1: the qwen4exp QSA indexer keeps its pooled, normed, roped block
// keys across decode steps (src/llama-qsa-idxk-cache.h). Two things must hold for greedy output to stay
// identical, and this test checks both on the selected backend:
//   1. validity: a cached row is reused only while its inputs are unchanged. Named scenarios (append,
//      MTP rollback rewriting the same cell at the same position, prompt-cache suffix seq_rm, incomplete
//      tail) plus a randomized simulation where every reused row is checked against a content hash of
//      its block. A negative control with the write watermark disabled must catch a stale reuse.
//   2. bit identity: the graph the cache path builds (recompute blocks [c, n_blocks), write them into a
//      persistent store, read [0, n_blocks) back) produces rows and indexer scores bitwise equal to the
//      full recompute, across thread counts and after the cache content was produced by an earlier step.

#include "../src/llama-qsa-idxk-cache.h"
#include "../src/llama-kv-cells.h"
#include "../ggml/src/ggml-backend-impl.h"

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <vector>

static int g_fail = 0;

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); g_fail++; } } while (0)

//
// part 1: validity
//

// one stream of cells. a cell holds a token at a position, or is empty (pos < 0).
struct sim_stream {
    uint32_t r;
    std::vector<llama_pos> pos;
    std::vector<int32_t>   tok;

    sim_stream(uint32_t r, uint32_t n_kv) : r(r), pos(n_kv, -1), tok(n_kv, 0) {}

    // lowest empty cell first, so a rollback hands the SAME cell back to the re-decode
    void write(llama_pos p, int32_t t) {
        for (size_t j = 0; j < pos.size(); ++j) {
            if (pos[j] < 0) {
                pos[j] = p;
                tok[j] = t;
                return;
            }
        }
        abort();
    }

    void rm(llama_pos p0) {
        for (size_t j = 0; j < pos.size(); ++j) {
            if (pos[j] >= p0) {
                pos[j] = -1;
            }
        }
    }

    llama_pos n_past() const {
        llama_pos m = -1;
        for (llama_pos p : pos) m = std::max(m, p);
        return m + 1;
    }
};

// stands in for the pooled+normed+roped row: a function of exactly the inputs the real row depends on
// (the raw keys, i.e. tokens, of the block's cells in slot order, and the block index)
static uint64_t row_of(const sim_stream & st, const int32_t * blk_cells, const int32_t * filled, uint32_t b) {
    uint64_t h = 1469598103934665603ull ^ (uint64_t) b;
    for (uint32_t i = 0; i < st.r; ++i) {
        const int32_t j = blk_cells[(size_t) b*st.r + i];
        // an incomplete block gathers cell 0 for its holes, exactly like set_input_qsa
        const uint64_t v = (uint64_t) (uint32_t) st.tok[j] * 1000003ull + (uint64_t) (uint32_t) st.pos[j < 0 ? 0 : j];
        h = (h ^ v) * 1099511628211ull;
    }
    return h ^ ((uint64_t) filled[b] << 56);
}

struct sim_cache {
    llama_qsa_idxk_validity v;
    std::vector<uint64_t>   store;   // the persistent rows
    uint32_t gran;
    bool     watermark = true;       // false = negative control
    int64_t  reused = 0, stale = 0, steps = 0;

    sim_cache(uint32_t r, uint32_t n_blk_max, uint32_t gran) : store(n_blk_max, 0), gran(gran) { v.r = r; }

    // one ubatch: apply (watermark), write cells, plan, compute, optionally commit
    void ubatch(sim_stream & st, const std::vector<std::pair<llama_pos, int32_t>> & toks, bool succeed = true) {
        llama_pos min_pos = toks[0].first;
        for (auto & t : toks) min_pos = std::min(min_pos, t.first);
        if (watermark) {
            v.on_write(min_pos);
        }
        for (auto & t : toks) st.write(t.first, t.second);

        const uint32_t n_kv     = (uint32_t) st.pos.size();
        const uint32_t n_blocks = (n_kv + v.r - 1)/v.r;
        std::vector<int32_t> blk_cells((size_t) v.r*n_blocks), filled(n_blocks);
        CHECK(llama_qsa_idxk_map(v.r, n_blocks, st.pos.data(), n_kv, blk_cells.data(), filled.data()));

        const uint32_t c = llama_qsa_idxk_split(v.n_reusable(blk_cells.data(), filled.data(), n_blocks), n_blocks, gran);
        for (uint32_t b = 0; b < c; ++b) {
            reused++;
            if (store[b] != row_of(st, blk_cells.data(), filled.data(), b)) {
                stale++;
            }
        }
        if (!succeed) {
            return;   // compute failed: no write-back, no commit
        }
        for (uint32_t b = c; b < n_blocks; ++b) {
            store[b] = row_of(st, blk_cells.data(), filled.data(), b);
        }
        v.commit(blk_cells.data(), filled.data(), n_blocks, min_pos);
        steps++;
    }

    void seq_rm(sim_stream & st, llama_pos p0) {
        if (watermark) {
            v.on_write(p0);
        }
        st.rm(p0);
    }
};

static std::vector<std::pair<llama_pos, int32_t>> run(llama_pos p0, int n, int32_t t0) {
    std::vector<std::pair<llama_pos, int32_t>> v;
    for (int i = 0; i < n; ++i) v.push_back({ p0 + i, t0 + i });
    return v;
}


static void test_multiseq_input() {
    for (uint32_t np : { 2u, 4u, 8u, 16u }) {
        for (bool unified : { false, true }) {
            for (uint32_t total : { 32768u, 65536u, 131072u, 262144u }) {
                const uint32_t ns = unified ? 1 : np, nt = unified ? np : 1;
                const uint32_t nk = total/ns, r = 4, nb = nk/r;
                for (uint32_t stream = 0; stream < ns; ++stream) {
                    llama_kv_cells cells;
                    cells.resize(nk);
                    std::vector<llama_pos> pos(nk, -1), q(nt), old_q;
                    std::vector<int32_t> cb(nk), bc(nk), filled, ref_bc(nk), ref_filled(nb), ref_cb(nk);
                    std::vector<float> bias(nt*nb), ref_bias(nt*nb);
                    std::vector<int32_t> tail_bc, tail_filled;
                    // Unequal sequence lengths expose repeated-position gather and bias semantics.
                    std::vector<uint32_t> lengths(nt);
                    uint32_t n = 0;
                    for (uint32_t t = 0; t < nt; ++t) {
                        lengths[t] = nk/nt - 64 - 2*t;
                        for (uint32_t j = 0; j < lengths[t]; ++j) {
                            pos[n] = j;
                            cells.pos_set(n, j);
                            cells.seq_add(n++, stream*nt + t);
                        }
                        q[t] = lengths[t] - 1;
                    }
                    CHECK(cells.qsa_append_prefix() == n);
                    const auto revision = cells.qsa_append_revision();
                    for (uint32_t step = 0; step < 20; ++step) {
                        const uint32_t old_n = step ? n : 0;
                        if (step) {
                            old_q = q;
                            for (uint32_t t = 0; t < nt; ++t) {
                                pos[n] = ++q[t];
                                cells.pos_set(n, q[t]);
                                cells.seq_add(n++, stream*nt + t);
                            }
                            CHECK(cells.qsa_append_revision() == revision);
                            CHECK(cells.qsa_append_prefix() == n);
                        }
                        size_t reads = 0;
                        std::vector<std::pair<size_t, size_t>> dirty;
                        llama_qsa_append_input(r, nk, n, old_n, q, old_q, filled,
                            [&](uint32_t j) { ++reads; return pos[j]; },
                            [&](size_t k, size_t j) { dirty.push_back({k, j}); }, cb.data(), bc.data(), bias.data());
                        CHECK(!step || reads <= nt*(nt + 1));
                        {
                            // the split stays fixed over the appends, as idxk_c does for a reused graph
                            const uint32_t blk0 = (lengths[nt - 1]/r) & ~1u;
                            if (!step) { tail_bc.assign(r*(nb - blk0), -1); tail_filled.clear(); }
                            std::vector<int32_t> tcb(cb);
                            std::vector<float> tbias(bias);
                            llama_qsa_append_input(r, nk, n, old_n, q, old_q, tail_filled,
                                [&](uint32_t j) { return pos[j]; },
                                [&](size_t k, size_t j) { if (k == 1) { CHECK(j < tail_bc.size()); } },
                                tcb.data(), tail_bc.data(), tbias.data(), blk0);
                            CHECK(std::equal(tail_bc.begin(), tail_bc.end(), bc.begin() + r*blk0));
                            CHECK(tail_filled == filled);
                        }
                        CHECK(llama_qsa_idxk_map(r, nb, pos.data(), nk, ref_bc.data(), ref_filled.data()));
                        for (uint32_t j = 0; j < nk; ++j) { ref_cb[j] = pos[j] < 0 ? 0 : pos[j]/r; }
                        for (uint32_t t = 0; t < nt; ++t) {
                            const uint32_t tail = (q[t] + 1)/r;
                            for (uint32_t b = 0; b < nb; ++b) {
                                ref_bias[t*nb + b] = b >= tail ? 1e9f : (ref_filled[b] < (int32_t) r ? -INFINITY : 0.0f);
                            }
                        }
                        CHECK(cb == ref_cb && bc == ref_bc && filled == ref_filled);
                        CHECK(memcmp(bias.data(), ref_bias.data(), bias.size()*sizeof(float)) == 0);
                        if (step) { CHECK(dirty.size() <= 2*nt + nt*(nt + 1)); }
                    }
                    const auto original = cells;
                    cells.seq_rm(0, stream*nt);
                    CHECK(cells.qsa_append_revision() != revision && cells.qsa_append_prefix() == 0);
                    cells = original;
                    cells.seq_add(0, 100);
                    CHECK(cells.qsa_append_revision() != revision && cells.qsa_append_prefix() == 0);
                    cells = original;
                    cells.pos_add(0, 1);
                    CHECK(cells.qsa_append_revision() != revision && cells.qsa_append_prefix() == 0);
                    cells = original;
                    cells.mark_shift(0, 1);
                    CHECK(cells.qsa_append_revision() != revision && cells.qsa_append_prefix() == 0);
                    cells = original;
                    cells.rm(n - 1);
                    CHECK(cells.qsa_append_revision() != revision);
                    cells.reset();
                    CHECK(cells.qsa_append_prefix() == 0);
                }
            }
        }
    }
    printf("multi-sequence inputs: np=2/4/8/16, unified/separate, byte exact through 256k total cells\n");
}

static void test_dense_input() {
    for (uint32_t r : { 1u, 2u, 4u, 7u, 16u }) {
        const uint32_t nk = 259, nb = (nk + r - 1)/r;
        std::vector<int32_t> cb(nk), bc(r*nb), bp(4*nb), reference(r*nb), filled(nb);
        std::vector<float> bias(nb);
        std::vector<llama_pos> pos(nk, -1);
        llama_qsa_idxk_validity v, full;
        v.r = full.r = r;
        for (uint32_t n = 1; n <= nk; ++n) {
            pos[n - 1] = n - 1;
            const bool append = n > 1;
            llama_qsa_dense_input(r, nk, n, 0, nb, append, cb.data(), bc.data(), bp.data(), bias.data());
            CHECK(llama_qsa_idxk_map(r, nb, pos.data(), nk, reference.data(), filled.data()));
            CHECK(bc == reference);
            for (uint32_t j = 0; j < nk; ++j) CHECK(cb[j] == (j < n ? (int32_t) (j/r) : 0));
            const uint32_t tail_start = n/r*r;
            for (uint32_t b = 0; b < nb; ++b) {
                const float expected = b*r >= tail_start ? 1e9f : (filled[b] < (int32_t) r ? -INFINITY : 0.0f);
                CHECK(memcmp(&expected, &bias[b], sizeof(float)) == 0);
                for (uint32_t sec = 0; sec < 4; ++sec) CHECK(bp[sec*nb + b] == (int32_t) (b*r));
            }
            v.on_write(n - 1);
            full.on_write(n - 1);
            CHECK(v.n_reusable(reference.data(), filled.data(), nb) == full.n_reusable(reference.data(), filled.data(), nb));
            v.commit_dense(n, n - 1);
            full.commit(reference.data(), filled.data(), nb, n - 1);
            CHECK(v.n_valid == full.n_valid && v.cells == full.cells);
        }
        // Rollback and switching from a noncanonical map cannot retain canonical validity.
        v.on_write(13);
        CHECK(v.n_valid == 13/r);
        v.reset();
        CHECK(!v.dense && v.n_valid == 0);
        v.commit(reference.data(), filled.data(), nb, nk - 1);
        CHECK(v.dense);
        auto swapped = reference;
        std::swap(swapped[0], swapped[1]);
        v.commit(swapped.data(), filled.data(), nb, nk - 1);
        CHECK(!v.dense);
        v.commit_dense(23, 22);
        for (size_t j = 0; j < v.cells.size(); ++j) CHECK(v.cells[j] == (int32_t) j);
        // Split position rows use their own packed stride, including at a changed split.
        const uint32_t b0 = nb/2, np = nb - b0;
        std::fill(bp.begin(), bp.end(), -999);
        llama_qsa_dense_input(r, nk, 23, b0, np, false, nullptr, nullptr, bp.data(), nullptr);
        for (uint32_t sec = 0; sec < 4; ++sec)
            for (uint32_t b = 0; b < np; ++b) CHECK(bp[sec*np + b] == (int32_t) ((b0 + b)*r));
        CHECK(bp[4*np] == -999);
    }
    // Large padded windows: compare every byte after one incremental decode step.
    for (uint32_t nk : { 32768u, 131072u, 1048576u }) {
        const uint32_t r = 4, nb = nk/r, n = nk - 7;
        std::vector<int32_t> cb(nk), bc(nk), bp(4*nb), cb_full(nk), bc_full(nk), bp_full(4*nb);
        std::vector<float> bias(nb), bias_full(nb);
        llama_qsa_dense_input(r, nk, n, 0, nb, false, cb.data(), bc.data(), bp.data(), bias.data());
        llama_qsa_dense_input(r, nk, n + 1, 0, nb, true, cb.data(), bc.data(), bp.data(), bias.data());
        llama_qsa_dense_input(r, nk, n + 1, 0, nb, false, cb_full.data(), bc_full.data(), bp_full.data(), bias_full.data());
        CHECK(cb == cb_full && bc == bc_full && bp == bp_full && bias == bias_full);
    }
    printf("incremental dense inputs: exact through 1M cells\n");
}

static void test_dense_cells() {
    llama_kv_cells c;
    c.resize(64);
    auto append = [&](uint32_t i, llama_seq_id seq = 0) {
        c.pos_set(i, i);
        c.seq_add(i, seq);
    };
    for (uint32_t n = 1; n <= 40; ++n) {
        append(n - 1);
        CHECK(c.qsa_dense_prefix(0) == n);
    }
    auto original = c;
    c.seq_add(2, 1);
    CHECK(c.qsa_dense_prefix(0) == 0);
    c.seq_rm(2, 1);
    CHECK(c.qsa_dense_prefix(0) == 40);
    c.rm(10);
    CHECK(c.qsa_dense_prefix(0) == 0);
    append(10);
    CHECK(c.qsa_dense_prefix(0) == 40);
    c.pos_add(3, 10);
    CHECK(c.qsa_dense_prefix(0) == 0);
    c = original;
    c.pos_div(3, 2);
    CHECK(c.qsa_dense_prefix(0) == 0);
    c = original;
    c.seq_keep(3, 1);
    CHECK(c.qsa_dense_prefix(0) == 0);
    c = original;
    c.seq_rm(39, 0);
    CHECK(c.qsa_dense_prefix(0) == 39);
    append(39, 1);
    CHECK(c.qsa_dense_prefix(0) == 0);
    c = original;
    llama_kv_cells other;
    other.resize(1);
    other.pos_set(0, 7);
    other.seq_add(0, 0);
    c.set(2, other);
    CHECK(c.qsa_dense_prefix(0) == 0);
    c = original;
    c.set(std::vector<uint32_t>{ 2 }, other);
    CHECK(c.qsa_dense_prefix(0) == 0);
    c.reset();
    CHECK(c.qsa_dense_prefix(0) == 0);
    append(0);
    CHECK(c.qsa_dense_prefix(0) == 1);
    c.resize(16);
    CHECK(c.qsa_dense_prefix(0) == 0);
    c.resize(64);
    c.reset();
    for (uint32_t i = 0; i < 8; ++i) { append(i); }
    CHECK(c.qsa_dense_prefix(0) == 8 && c.qsa_append_prefix() == 8);
    for (uint32_t n = 8; n > 0; --n) {
        const auto revision = c.qsa_append_revision();
        c.seq_rm(n - 1, 0);
        CHECK(c.qsa_append_revision() != revision);
        CHECK(c.qsa_dense_prefix(0) == n - 1 && c.qsa_append_prefix() == n - 1);
    }
    for (uint32_t i = 0; i < 8; ++i) { append(i); }
    CHECK(c.qsa_dense_prefix(0) == 8 && c.qsa_append_prefix() == 8);
    c.seq_rm(3, 0); // a hole
    CHECK(c.qsa_dense_prefix(0) == 0 && c.qsa_append_prefix() == 0);
    printf("canonical cell proof: mutation invalidation passed\n");
}

// A CPU-backed device with a distinct buffer type exercises real scheduler copies without a GPU.
static ggml_backend_buffer_type test_buft;
static size_t test_uploaded = 0;
static void (*test_cpu_set)(ggml_backend_buffer_t, ggml_tensor *, const void *, size_t, size_t);

static void test_counted_set(ggml_backend_buffer_t buffer, ggml_tensor * t, const void * data, size_t off, size_t size) {
    test_uploaded += size;
    test_cpu_set(buffer, t, data, off, size);
}

static ggml_backend_buffer_t test_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    auto * buffer = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    test_cpu_set = buffer->iface.set_tensor;
    buffer->iface.set_tensor = test_counted_set;
    buffer->buft = buft;
    return buffer;
}

static bool test_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
    return buft == &test_buft;
}

static ggml_backend_buffer_type_t test_get_buft(ggml_backend_dev_t) { return &test_buft; }

static bool test_async_accept = true;
static size_t test_async_bytes = 0;

static bool test_cpy_async(ggml_backend_t, ggml_backend_t, const ggml_tensor * src, ggml_tensor * dst) {
    if (!test_async_accept || ggml_nbytes(src) > 64) {
        return false;
    }
    CHECK(ggml_nbytes(src) == ggml_nbytes(dst));
    memcpy(dst->data, src->data, ggml_nbytes(src));
    test_async_bytes += ggml_nbytes(src);
    return true;
}

static void test_incremental_upload() {
    auto * host = ggml_backend_cpu_init();
    auto * device = ggml_backend_cpu_init();
    ggml_backend_device dev = *device->device;
    test_buft = *ggml_backend_cpu_buffer_type();
    test_buft.iface.alloc_buffer = test_alloc;
    test_buft.device = &dev;
    dev.iface.supports_buft = test_supports_buft;
    dev.iface.get_buffer_type = test_get_buft;
    device->device = &dev;
    ggml_backend_t backends[] = { device, host };
    ggml_backend_buffer_type_t bufts[] = { &test_buft, ggml_backend_cpu_buffer_type() };
    auto * sched = ggml_backend_sched_new(backends, bufts, 2, 128, false, false);
    ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead_custom(128, false), nullptr, true };
    auto * ctx = ggml_init(ip);
    auto * input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1024);
    ggml_set_input(input);
    ggml_backend_tensor_set_input_dirty(input, 0, ggml_nbytes(input));
    auto * host_buffer = ggml_backend_alloc_ctx_tensors(ctx, host);
    auto * output = ggml_scale(ctx, input, 2.0f);
    ggml_set_output(output);
    auto * graph = ggml_new_graph_custom(ctx, 128, false);
    ggml_build_forward_expand(graph, output);
    ggml_backend_sched_set_tensor_backend(sched, output, device);
    CHECK(ggml_backend_sched_alloc_graph(sched, graph));
    std::vector<float> values(1024, 3.0f), result(1024);
    int step = 0;
    auto run = [&](size_t expected_bytes) {
        ++step;
        test_uploaded = 0;
        CHECK(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS);
        if (test_uploaded != expected_bytes) {
            fprintf(stderr, "scheduler step %d: uploaded %zu, expected %zu\n", step, test_uploaded, expected_bytes);
        }
        CHECK(test_uploaded == expected_bytes);
        ggml_backend_tensor_get(output, result.data(), 0, ggml_nbytes(output));
        for (size_t j = 0; j < values.size(); ++j) CHECK(result[j] == 2*values[j]);
    };
    ggml_backend_tensor_set(input, values.data(), 0, ggml_nbytes(input));
    run(4096);
    values[1000] = 9;
    ggml_backend_tensor_set(input, &values[1000], 4000, 4);
    ggml_backend_tensor_set_input_dirty(input, 4000, 4);
    run(4);
    ggml_backend_tensor_set_input_dirty(input, 0, 0);
    run(0);
    run(0);
    ggml_backend_input_range ranges[16];
    for (size_t j = 0; j < 16; ++j) {
        const size_t index = 16 + 61*j;
        values[index] += j + 1;
        ggml_backend_tensor_set(input, &values[index], index*4, 4);
        ranges[j] = { index*4, 4 };
    }
    ggml_backend_tensor_set_input_dirty_ranges(input, ranges, 16);
    run(64);
    run(0);

    device->iface.cpy_tensor_async = test_cpy_async;
    for (bool accept : { true, false }) {
        test_async_accept = accept;
        test_async_bytes = 0;
        for (size_t j = 0; j < 16; ++j) {
            values[16 + 61*j] += 1;
            ggml_backend_tensor_set(input, &values[16 + 61*j], ranges[j].offset, 4);
        }
        ggml_backend_tensor_set_input_dirty_ranges(input, ranges, 16);
        run(accept ? 0 : 64);
        CHECK(test_async_bytes == (accept ? 64u : 0u));
    }
    device->iface.cpy_tensor_async = nullptr;

    // Missing a publication forces a full copy rather than losing an earlier dirty range.
    values[1] = 11;
    ggml_backend_tensor_set(input, &values[1], 4, 4);
    ggml_backend_tensor_set_input_dirty(input, 4, 4);
    values[2] = 13;
    ggml_backend_tensor_set(input, &values[2], 8, 4);
    ggml_backend_tensor_set_input_dirty(input, 8, 4);
    run(4096);
    // A changed source address forces a full upload, even for an empty update.
    void * original_data = input->data;
    auto * alternate = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 4096);
    memcpy(ggml_backend_buffer_get_base(alternate), values.data(), 4096);
    auto * original_buffer = input->buffer;
    input->data = ggml_backend_buffer_get_base(alternate);
    input->buffer = alternate;
    ggml_backend_tensor_set_input_dirty(input, 0, 0);
    run(4096);
    input->data = original_data;
    input->buffer = original_buffer;
    ggml_backend_buffer_free(alternate);
    ggml_backend_tensor_set_input_dirty(input, 0, 0);
    run(4096);
    auto * copied = output->src[0];
    CHECK(copied != input && copied->buffer->buft == &test_buft);
    auto * copied_buffer = copied->buffer;
    void * copied_data = copied->data;
    auto * replacement = ggml_backend_buft_alloc_buffer(&test_buft, 4096);
    copied->buffer = replacement;
    copied->data = ggml_backend_buffer_get_base(replacement);
    ggml_backend_tensor_set_input_dirty(input, 0, 0);
    run(4096);
    copied->buffer = copied_buffer;
    copied->data = copied_data;
    ggml_backend_buffer_free(replacement);
    ggml_backend_tensor_set_input_dirty(input, 0, 0);
    run(4096);
    ggml_backend_sched_reset(sched);
    output->src[0] = input; // splitting rewrites cross-backend edges
    ggml_backend_sched_set_tensor_backend(sched, output, device);
    CHECK(ggml_backend_sched_alloc_graph(sched, graph));
    ggml_backend_tensor_set_input_dirty(input, 0, 0);
    run(4096);
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(host_buffer);
    ggml_free(ctx);
    ggml_backend_free(device);
    ggml_backend_free(host);
    printf("incremental scheduler copies: full, partial, unchanged and invalidation passed\n");
}

static void test_named() {
    const uint32_t r = 4, n_kv = 64;

    // append: blocks become valid only after a LATER ubatch starts past them
    {
        // a block is cacheable only when all of its positions are below the ubatch's min position
        CHECK(llama_qsa_idxk_validity::n_cacheable(r, std::vector<int32_t>{4, 4, 2}.data(), 3, 0) == 0);
        CHECK(llama_qsa_idxk_validity::n_cacheable(r, std::vector<int32_t>{4, 4, 2}.data(), 3, 8) == 2);
        CHECK(llama_qsa_idxk_validity::n_cacheable(r, std::vector<int32_t>{4, 4, 2}.data(), 3, 7) == 1);
        CHECK(llama_qsa_idxk_validity::n_cacheable(r, std::vector<int32_t>{4, 4, 4}.data(), 3, 100) == 3);
        CHECK(llama_qsa_idxk_validity::n_cacheable(r, std::vector<int32_t>{4, 3, 4}.data(), 3, 100) == 1);   // hole stops the prefix
    }
    {
        sim_stream st(r, n_kv);
        sim_cache  sc(r, n_kv/r, 1);
        sc.ubatch(st, run(0, 10, 100));        // prefill
        CHECK(sc.v.n_valid == 0);              // min pos 0
        sc.ubatch(st, run(10, 1, 200));        // decode pos 10: blocks 0,1 (pos 0..7) are below it
        CHECK(sc.v.n_valid == 2);
        sc.ubatch(st, run(11, 1, 201));
        CHECK(sc.v.n_valid == 2);              // block 2 (8..11) was just completed by this ubatch: not yet
        sc.ubatch(st, run(12, 1, 202));
        CHECK(sc.v.n_valid == 3);              // now block 2 lies wholly below pos 12
        CHECK(sc.stale == 0 && sc.reused > 0);
    }
    // incomplete tail: never cacheable, however old
    {
        sim_stream st(r, n_kv);
        sim_cache  sc(r, n_kv/r, 1);
        sc.ubatch(st, run(0, 6, 100));         // block 1 holds 4,5 only
        sc.ubatch(st, run(40, 1, 1));          // a far position: block 1 still incomplete
        CHECK(sc.v.n_valid == 1);
        CHECK(sc.stale == 0);
    }
    // MTP rollback: drafts at 13..15 rejected, positions re-decoded into the SAME cells with other tokens
    {
        sim_stream st(r, n_kv);
        sim_cache  sc(r, n_kv/r, 1);
        sc.ubatch(st, run(0, 12, 100));
        sc.ubatch(st, run(12, 4, 300));        // target token 12 + drafts 13,14,15 (block 3 complete)
        CHECK(sc.v.n_valid == 3);
        sc.ubatch(st, run(16, 1, 400));        // block 3 (12..15) now below 16: cached
        CHECK(sc.v.n_valid == 4);
        const auto cells_before = st.pos;
        sc.seq_rm(st, 13);                     // reject 13..16
        CHECK(sc.v.n_valid == 3);              // block 3 holds 13: dropped
        sc.ubatch(st, run(13, 3, 900));        // same positions, same cells, DIFFERENT tokens
        CHECK(st.pos[13] == cells_before[13]); // the cell index and position really did come back unchanged
        sc.ubatch(st, run(16, 1, 901));
        CHECK(sc.stale == 0);
    }
    // the watermark alone catches a same-cell rewrite even if the seq_rm hook were bypassed: the re-decode
    // ubatch's own min position truncates validity in apply()
    {
        sim_stream st(r, n_kv);
        sim_cache  sc(r, n_kv/r, 1);
        sc.ubatch(st, run(0, 16, 100));
        sc.ubatch(st, run(16, 1, 1));
        CHECK(sc.v.n_valid == 4);
        st.rm(13);                             // removal without telling the cache
        sc.ubatch(st, run(13, 4, 777));
        CHECK(sc.stale == 0);
        CHECK(sc.v.n_valid == 3);
    }
    // prompt-cache reuse: seq_rm a suffix, re-decode the suffix with a different continuation
    {
        sim_stream st(r, n_kv);
        sim_cache  sc(r, n_kv/r, 1);
        sc.ubatch(st, run(0, 40, 100));
        sc.ubatch(st, run(40, 1, 1));
        CHECK(sc.v.n_valid == 10);
        sc.seq_rm(st, 21);
        CHECK(sc.v.n_valid == 5);              // blocks 0..4 end at 19 < 21
        sc.ubatch(st, run(21, 19, 5000));
        sc.ubatch(st, run(40, 1, 2));
        CHECK(sc.stale == 0);
        CHECK(sc.v.n_valid == 10);
    }
    // a failed compute commits nothing
    {
        sim_stream st(r, n_kv);
        sim_cache  sc(r, n_kv/r, 1);
        sc.ubatch(st, run(0, 16, 100));
        sc.ubatch(st, run(16, 1, 1), /*succeed=*/false);
        CHECK(sc.v.n_valid == 0);
    }
    // split: never the last block, rounded down to the granularity
    CHECK(llama_qsa_idxk_split(10, 10, 1) == 9);
    CHECK(llama_qsa_idxk_split(10, 20, 4) == 8);
    CHECK(llama_qsa_idxk_split(3, 20, 4) == 0);
    CHECK(llama_qsa_idxk_split(0, 0, 4) == 0);
    // mapping: a position past the window is refused
    {
        std::vector<llama_pos> pos = { 0, 1, 2, 3, 9 };
        std::vector<int32_t> bc(8), f(2);
        CHECK(!llama_qsa_idxk_map(4, 2, pos.data(), 5, bc.data(), f.data()));
    }
}

// random decode traffic: plain decode, MTP draft+rollback, prompt-cache suffix reuse, failed computes
static void test_random(bool watermark, int64_t & reused, int64_t & stale) {
    std::mt19937 rng(1234);
    reused = stale = 0;
    for (uint32_t r : { 1u, 2u, 4u, 8u }) {
        for (uint32_t gran : { 1u, 4u }) {
            const uint32_t n_kv = 512;
            sim_stream st(r, n_kv);
            sim_cache  sc(r, (n_kv + r - 1)/r, gran);
            sc.watermark = watermark;
            int32_t tok = 1;
            sc.ubatch(st, run(0, 1 + rng() % 40, tok)); tok += 64;
            for (int it = 0; it < 3000; ++it) {
                const llama_pos np = st.n_past();
                if (np > (llama_pos) n_kv - 24) {
                    sc.seq_rm(st, rng() % (np/2));        // prompt-cache style truncation
                    continue;
                }
                switch (rng() % 6) {
                    case 0: case 1: sc.ubatch(st, run(np, 1, tok++)); break;
                    case 2: {                             // MTP: target + k drafts, reject a suffix, re-decode
                        const int k = 1 + rng() % 4;
                        sc.ubatch(st, run(np, 1 + k, tok)); tok += 8;
                        const int acc = rng() % (k + 1);
                        sc.seq_rm(st, np + 1 + acc);
                        sc.ubatch(st, run(np + 1 + acc, 1, tok++));
                        break;
                    }
                    case 3: {                             // suffix seq_rm, re-decode with another continuation
                        const llama_pos p0 = np - std::min<llama_pos>(np, 1 + rng() % 20);
                        sc.seq_rm(st, p0);
                        sc.ubatch(st, run(p0, 1 + rng() % 24, tok)); tok += 32;
                        break;
                    }
                    case 4: sc.ubatch(st, run(np, 1, tok++), rng() % 2 == 0); break;
                    case 5: sc.ubatch(st, run(np, 1 + rng() % 16, tok)); tok += 16; break;
                }
            }
            reused += sc.reused;
            stale  += sc.stale;
        }
    }
}

//
// part 2: bit identity of the cache graph against the full recompute (selected backend)
//

struct ident_cfg {
    int64_t idx_dim = 128, r = 4, n_kv = 1024, n_idx_h = 8, n_tps = 1;
    int64_t n_stream = 1, s0 = 0;
    int     n_rot = 64;
    int     sections[4] = { 11, 11, 10, 0 };
    float   eps = 1e-6f;
};

// the pooled -> norm -> rope chain of build_qsa_top_k, on blocks [c, c + n_rc) of the given cells
static ggml_tensor * build_chain(ggml_context * ctx, const ident_cfg & cfg, ggml_tensor * k_all, ggml_tensor * blk_cells,
                                 ggml_tensor * blk_pos, ggml_tensor * w_norm, int64_t c, int64_t n_rc) {
    const int64_t r = cfg.r, idx_dim = cfg.idx_dim;
    ggml_tensor * bc = c > 0 || blk_cells->ne[0] != r*n_rc ?
        ggml_view_2d(ctx, blk_cells, r*n_rc, cfg.n_stream, blk_cells->nb[1], r*c*ggml_element_size(blk_cells)) : blk_cells;
    ggml_tensor * members = ggml_get_rows(ctx, k_all, bc);
    members = ggml_reshape_4d(ctx, members, idx_dim, r, n_rc, cfg.n_stream);
    ggml_tensor * pooled = nullptr;
    for (int64_t i = 0; i < r; ++i) {
        ggml_tensor * slice = ggml_cont(ctx, ggml_view_3d(ctx, members, idx_dim, n_rc, cfg.n_stream, members->nb[2], members->nb[3], i*members->nb[1]));
        pooled = pooled ? ggml_add(ctx, pooled, slice) : slice;
    }
    pooled = ggml_scale(ctx, pooled, 1.0f/(float) r);
    pooled = ggml_reshape_3d(ctx, pooled, idx_dim, 1, n_rc*cfg.n_stream);
    pooled = ggml_rms_norm(ctx, pooled, cfg.eps);
    pooled = ggml_mul(ctx, pooled, w_norm);
    int sec[4] = { cfg.sections[0], cfg.sections[1], cfg.sections[2], cfg.sections[3] };
    pooled = ggml_rope_multi(ctx, pooled, blk_pos, nullptr, cfg.n_rot, sec, GGML_ROPE_TYPE_MROPE, 262144,
            10000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    return ggml_reshape_3d(ctx, pooled, idx_dim, n_rc, cfg.n_stream);
}

static ggml_tensor * build_score(ggml_context * ctx, const ident_cfg & cfg, ggml_tensor * keys, ggml_tensor * q, int64_t n_blocks) {
    ggml_tensor * score = ggml_mul_mat(ctx, keys, q);
    score = ggml_reshape_4d(ctx, score, n_blocks, cfg.n_idx_h, cfg.n_tps, cfg.n_stream);
    score = ggml_relu(ctx, score);
    score = ggml_cont(ctx, ggml_permute(ctx, score, 1, 0, 2, 3));
    return ggml_sum_rows(ctx, score);
}

struct ident_inputs {
    std::vector<uint16_t> k_raw;      // F16 [idx_dim, n_kv, n_stream]
    std::vector<int32_t>  cell_of;    // position -> cell (a shuffled layout, so blocks are not contiguous)
    std::vector<float>    w, q;
};

// n_valid_pos tokens at positions 0..n_valid_pos-1; returns {rows, scores} for blocks [0, n_blocks)
// cache mode: recompute [c, n_blocks) into `store` and read [0, n_blocks) back
static void run_ident(const ident_cfg & cfg, const ident_inputs & in, int64_t n_pos, bool cache, int64_t c,
                      std::vector<float> & store, ggml_backend_t backend, int nth,
                      std::vector<float> & rows, std::vector<float> & scores) {
    const int64_t r = cfg.r, idx_dim = cfg.idx_dim, n_kv = cfg.n_kv, n_blocks = (n_kv + r - 1)/r;
    const int64_t ns = cfg.n_stream;
    const int64_t n_rc = cache ? n_blocks - c : n_blocks;
    if (ggml_backend_is_cpu(backend)) {
        ggml_backend_cpu_set_n_threads(backend, nth);
    }

    ggml_init_params ip = { 256*ggml_tensor_overhead() + ggml_graph_overhead_custom(4096, false), nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * k_all = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, idx_dim, n_kv, ns);
    ggml_tensor * blk_cells = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, r*n_blocks, ns);
    std::vector<llama_pos> cell_pos(n_kv, -1);
    for (int64_t p = 0; p < n_pos; ++p) cell_pos[in.cell_of[p]] = (llama_pos) p;
    std::vector<int32_t> bc(r*n_blocks*ns), filled(n_blocks);
    for (int64_t s = 0; s < ns; ++s) {
        CHECK(llama_qsa_idxk_map((uint32_t) r, (uint32_t) n_blocks, cell_pos.data(), (uint32_t) n_kv,
                bc.data() + s*r*n_blocks, filled.data()));
    }

    ggml_tensor * blk_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4*n_rc*ns);
    const int64_t blk0 = cache ? c : 0;
    std::vector<int32_t> pos(4*n_rc*ns);
    for (int64_t sec = 0; sec < 4; ++sec)
        for (int64_t s = 0; s < ns; ++s)
            for (int64_t b = 0; b < n_rc; ++b) pos[(sec*ns + s)*n_rc + b] = (int32_t) ((blk0 + b)*r);

    ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, idx_dim);
    ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, idx_dim, cfg.n_idx_h*cfg.n_tps, ns);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4096, false);
    ggml_tensor * keys = build_chain(ctx, cfg, k_all, blk_cells, blk_pos, w, blk0, n_rc);
    ggml_tensor * st = nullptr;
    if (cache) {
        st = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, idx_dim, n_blocks + 7, cfg.s0 + ns + 1);
        ggml_tensor * dst = ggml_view_3d(ctx, st, idx_dim, n_rc, ns, st->nb[1], st->nb[2], c*st->nb[1] + cfg.s0*st->nb[2]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, keys, dst));
        keys = ggml_view_3d(ctx, st, idx_dim, n_blocks, ns, st->nb[1], st->nb[2], cfg.s0*st->nb[2]);
        if (!ggml_is_contiguous(keys)) keys = ggml_cont(ctx, keys);
    }
    ggml_tensor * sc = build_score(ctx, cfg, keys, q, n_blocks);
    ggml_build_forward_expand(gf, sc);
    ggml_build_forward_expand(gf, keys);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf != nullptr);
    ggml_backend_tensor_set(k_all, in.k_raw.data(), 0, ggml_nbytes(k_all));
    ggml_backend_tensor_set(blk_cells, bc.data(), 0, ggml_nbytes(blk_cells));
    ggml_backend_tensor_set(blk_pos, pos.data(), 0, ggml_nbytes(blk_pos));
    ggml_backend_tensor_set(w, in.w.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(q, in.q.data(), 0, ggml_nbytes(q));
    if (st) ggml_backend_tensor_set(st, store.data(), 0, ggml_nbytes(st));

    // Repeated evaluation also exercises capture/replay on graph-enabled backends.
    const int repeats = ggml_backend_is_cpu(backend) ? 1 : 4;
    for (int i = 0; i < repeats; ++i) {
        CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    }
    rows.resize(ggml_nelements(keys));
    scores.resize(ggml_nelements(sc));
    ggml_backend_tensor_get(keys, rows.data(), 0, ggml_nbytes(keys));
    ggml_backend_tensor_get(sc, scores.data(), 0, ggml_nbytes(sc));
    if (st) {
        std::vector<float> after(store.size());
        ggml_backend_tensor_get(st, after.data(), 0, ggml_nbytes(st));
        // Prefix rows, other streams, and capacity padding must survive the suffix write.
        for (int64_t s = 0; s < st->ne[2]; ++s) {
            for (int64_t b = 0; b < st->ne[1]; ++b) {
                if (s >= cfg.s0 && s < cfg.s0 + ns && b >= c && b < n_blocks) continue;
                const size_t off = (s*st->ne[1] + b)*idx_dim;
                CHECK(memcmp(store.data() + off, after.data() + off, idx_dim*sizeof(float)) == 0);
            }
        }
        store.swap(after);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static bool bit_equal(const std::vector<float> & a, const std::vector<float> & b, int64_t n) {
    return (int64_t) a.size() >= n && (int64_t) b.size() >= n && memcmp(a.data(), b.data(), n*sizeof(float)) == 0;
}

static void test_identity(ggml_backend_t backend, int64_t ns, int64_t n_kv, int n_rot) {
    ident_cfg cfg;
    cfg.n_stream = ns;
    cfg.s0 = ns == 1 ? 0 : 2;
    cfg.n_kv = n_kv;
    cfg.n_idx_h = 4;
    cfg.n_rot = n_rot;
    if (n_rot == 128) {
        cfg.sections[0] = 16;
        cfg.sections[1] = cfg.sections[2] = 24;
    }
    const int64_t n_blocks = cfg.n_kv/cfg.r;
    const int64_t initial_pos = cfg.n_kv - 424;

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    ident_inputs in;
    in.k_raw.resize(cfg.idx_dim*cfg.n_kv*ns);
    for (auto & x : in.k_raw) x = ggml_fp32_to_fp16(nd(rng) * 3.0f);
    in.cell_of.resize(cfg.n_kv);
    for (int64_t i = 0; i < cfg.n_kv; ++i) in.cell_of[i] = (int32_t) i;
    std::shuffle(in.cell_of.begin(), in.cell_of.end(), rng);
    in.w.resize(cfg.idx_dim);
    for (auto & x : in.w) x = 1.0f + 0.1f*nd(rng);
    in.q.resize(cfg.idx_dim*cfg.n_idx_h*cfg.n_tps*ns);
    for (auto & x : in.q) x = nd(rng);

    for (int64_t n_tps : { 1, 4 }) {
        cfg.n_tps = n_tps;
        in.q.resize(cfg.idx_dim*cfg.n_idx_h*cfg.n_tps*ns);
        for (auto & x : in.q) x = nd(rng);

        std::vector<float> store(cfg.idx_dim*(n_blocks + 7)*(cfg.s0 + ns + 1), -17.0f);
        std::vector<float> ra, sa, rb, sb, rc, scc;

        // Fill the prefix; leave incomplete/empty blocks at the end.
        run_ident(cfg, in, initial_pos, false, 0, store, backend, 1, ra, sa);
        run_ident(cfg, in, initial_pos, false, 0, store, backend, 8, rb, sb);
        CHECK(bit_equal(ra, rb, cfg.idx_dim*n_blocks*ns) && bit_equal(sa, sb, (int64_t) sa.size()));   // threads do not matter
        run_ident(cfg, in, initial_pos, true, 0, store, backend, 4, rc, scc);     // the cache's first step: c = 0, fills the store
        CHECK(bit_equal(ra, rc, cfg.idx_dim*n_blocks*ns));
        CHECK(bit_equal(sa, scc, (int64_t) sa.size()));

        // steps 2..: more tokens; reuse store rows [0, c) produced by an EARLIER graph, recompute the rest
        int nth = 3;
        for (int64_t n_pos : { initial_pos + 37, initial_pos + 40, initial_pos + 100 }) {
            for (int64_t c : { int64_t(64), initial_pos/cfg.r/64*64, initial_pos/cfg.r - 1 }) {
                std::vector<float> st = store;
                run_ident(cfg, in, n_pos, false, 0, store, backend, 8, ra, sa);
                run_ident(cfg, in, n_pos, true, c, st, backend, nth, rc, scc);
                nth = nth % 7 + 1;
                const bool ok_rows = bit_equal(ra, rc, cfg.idx_dim*n_blocks*ns);
                const bool ok_scr  = bit_equal(sa, scc, (int64_t) sa.size());
                CHECK(ok_rows);
                CHECK(ok_scr);
                printf("identity n_rot=%d ns=%" PRId64 " n_tps=%" PRId64 " n_pos=%" PRId64 " c=%3" PRId64 ": rows %s, scores %s\n",
                        n_rot, ns, n_tps, n_pos, c, ok_rows ? "bit-identical" : "DIFFER", ok_scr ? "bit-identical" : "DIFFER");
            }
        }

        // negative control: a store row left over from different keys must be detected as different
        {
            std::vector<float> st(store.size(), 0.0f);
            run_ident(cfg, in, initial_pos + 100, false, 0, store, backend, 8, ra, sa);
            run_ident(cfg, in, initial_pos + 100, true, 64, st, backend, 4, rc, scc);
            CHECK(!bit_equal(ra, rc, cfg.idx_dim*n_blocks*ns));
        }
    }
}

int main(int argc, char ** argv) {
    const char * backend_name = "CPU";
    int64_t n_kv = 1024;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) {
            backend_name = argv[++i];
        } else if (strcmp(argv[i], "--n-kv") == 0 && i + 1 < argc) {
            n_kv = strtoll(argv[++i], nullptr, 10);
        } else {
            fprintf(stderr, "usage: %s [--backend CPU|ROCm0] [--n-kv N]\n", argv[0]);
            return 1;
        }
    }
    if (n_kv < 1024 || n_kv % 4 != 0) return 1;
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(backend_name);
    if (!dev) {
        fprintf(stderr, "backend device %s is unavailable\n", backend_name);
        return 1;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (!backend) return 1;
    printf("identity backend: %s, n_kv=%" PRId64 "\n", ggml_backend_name(backend), n_kv);
    test_multiseq_input();
    test_dense_input();
    test_dense_cells();
    test_incremental_upload();
    test_named();

    int64_t reused = 0, stale = 0;
    test_random(true, reused, stale);
    printf("random traffic, watermark on : reused rows %" PRId64 ", stale reuses %" PRId64 "\n", reused, stale);
    CHECK(stale == 0);
    CHECK(reused > 10000);

    test_random(false, reused, stale);
    printf("negative control, watermark off: reused rows %" PRId64 ", stale reuses %" PRId64 " (must be > 0)\n", reused, stale);
    CHECK(stale > 0);

    for (int64_t ns : { 1, 4, 8 }) {
        for (int n_rot : { 64, 128 }) {
            test_identity(backend, ns, n_kv, n_rot);
        }
    }
    ggml_backend_free(backend);

    if (g_fail) {
        printf("FAILED: %d check(s)\n", g_fail);
        return 1;
    }
    printf("OK\n");
    return 0;
}
