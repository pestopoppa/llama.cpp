// [KPF-32] sequence-affine KV chunk allocator unit test (no model, no GGUF).
//
// Drives llama_kv_affine (src/llama-kv-cache.h) on a bare llama_kv_cells exactly the way
// llama_kv_cache::find_slot() does: affine placement first, then the legacy first-fit search as fallback.
//   1. 4 interleaved sequences x 512 single-token appends, n_ctx = 4096, n_seq_max = 4:
//      kv_affine_chunk = 0   -> every 256-cell block holding tokens is mixed (~100%)
//      kv_affine_chunk = 256 -> 0% mixed blocks
//   2. 95%-full fragmented cache (no empty aligned chunk): affine find() fails without touching its state,
//      first-fit fallback still places tokens, and only into previously empty cells.
//   3. seq_rm(seq, -1, -1) resets the sequence's chunk, and the freed chunk is reclaimed by the next sequence.
//   4. cont = true ubatches land contiguously inside one chunk.

#include "llama-kv-cache.h"

#include <cstdio>
#include <set>
#include <vector>

static int g_fail = 0;

#define KPF32_CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "KPF32_CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); \
        ++g_fail; \
    } \
} while (0)

// mirror of the legacy find_slot first-fit for a non-SWA unified cache (cont = false)
struct sim_cache {
    llama_kv_cells  cells;
    llama_kv_affine affine;
    uint32_t        head = 0;
    uint32_t        n_fallback = 0;

    sim_cache(uint32_t size, uint32_t chunk) {
        cells.resize(size);
        affine.init(chunk);
    }

    bool first_fit(uint32_t n_tokens, std::vector<uint32_t> & out) {
        out.clear();
        uint32_t head_cur = head;
        if (head_cur > cells.get_used() + 2*n_tokens) {
            head_cur = 0;
        }
        uint32_t n_tested = 0;
        while (out.size() < n_tokens && n_tested < cells.size()) {
            if (head_cur >= cells.size()) {
                head_cur = 0;
            }
            if (cells.is_empty(head_cur)) {
                out.push_back(head_cur);
            }
            ++head_cur;
            ++n_tested;
        }
        return out.size() == n_tokens;
    }

    // find_slot + apply_ubatch for n_tokens of one sequence
    bool append(llama_seq_id s, llama_pos p0, uint32_t n_tokens, bool cont = false) {
        std::vector<uint32_t> idxs;
        if (!(affine.enabled() && affine.find(cells, s, n_tokens, cont, idxs))) {
            if (affine.enabled()) {
                ++n_fallback;
            }
            if (!first_fit(n_tokens, idxs)) {
                return false;
            }
        }
        for (uint32_t i = 0; i < idxs.size(); ++i) {
            if (!cells.is_empty(idxs[i])) {
                return false; // must never hand out an occupied cell
            }
            cells.pos_set(idxs[i], p0 + (llama_pos) i);
            cells.seq_add(idxs[i], s);
        }
        head = idxs.back() + 1;
        return true;
    }

    // one find_slot(cont = false) + apply_ubatch for n_per tokens of each of n_seq interleaved sequences
    bool append_multi(uint32_t n_seq, llama_pos p0, uint32_t n_per) {
        const uint32_t n = n_seq*n_per;

        std::vector<llama_seq_id>   ids(n);
        std::vector<llama_seq_id *> id_ptrs(n);
        std::vector<int32_t>        n_ids(n, 1);
        for (uint32_t i = 0; i < n; ++i) {
            ids[i]     = (llama_seq_id) (i % n_seq);
            id_ptrs[i] = &ids[i];
        }

        llama_ubatch ubatch = {};
        ubatch.n_tokens   = n;
        ubatch.n_seqs_unq = n_seq;
        ubatch.n_seq_id   = n_ids.data();
        ubatch.seq_id     = id_ptrs.data();

        std::vector<uint32_t> idxs;
        if (!affine.find_multi(cells, ubatch, idxs)) {
            ++n_fallback;
            if (!first_fit(n, idxs)) {
                return false;
            }
        }
        if (idxs.size() != n) {
            return false;
        }
        for (uint32_t i = 0; i < n; ++i) {
            if (!cells.is_empty(idxs[i])) {
                return false;
            }
            cells.pos_set(idxs[i], p0 + (llama_pos) (i/n_seq));
            cells.seq_add(idxs[i], ids[i]);
        }
        head = idxs.back() + 1;
        return true;
    }

    // llama_kv_cache::seq_rm(s, -1, -1)
    void seq_rm_all(llama_seq_id s) {
        affine.reset(s);
        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.is_empty(i) && cells.seq_has(i, s) && cells.seq_rm(i, s) && i < head) {
                head = i;
            }
        }
    }

    // fraction of 256-cell blocks holding tokens that hold tokens of more than one sequence
    double mixed_fraction(uint32_t block = 256) const {
        uint32_t n_used = 0, n_mixed = 0;
        for (uint32_t b = 0; b + block <= cells.size(); b += block) {
            std::set<llama_seq_id> seqs;
            for (uint32_t i = b; i < b + block; ++i) {
                if (!cells.is_empty(i)) {
                    seqs.insert(cells.seq_get(i));
                }
            }
            n_used  += !seqs.empty();
            n_mixed += seqs.size() > 1;
        }
        return n_used ? (double) n_mixed / n_used : 0.0;
    }
};

static double run_interleaved(uint32_t chunk, uint32_t * n_fallback) {
    sim_cache c(4096, chunk);
    for (llama_pos p = 0; p < 512; ++p) {
        for (llama_seq_id s = 0; s < 4; ++s) {
            KPF32_CHECK(c.append(s, p, 1));
        }
    }
    KPF32_CHECK(c.cells.get_used() == 4*512);
    *n_fallback = c.n_fallback;
    return c.mixed_fraction();
}

int main() {
    // 1. mixing: off vs on
    {
        uint32_t fb_off = 0, fb_on = 0;
        const double mix_off = run_interleaved(0,   &fb_off);
        const double mix_on  = run_interleaved(256, &fb_on);
        printf("KPF-32 interleaved 4x512: mixed 256-blocks off = %.1f%%, affine256 = %.1f%% (fallbacks %u)\n",
                100.0*mix_off, 100.0*mix_on, fb_on);
        KPF32_CHECK(mix_off >= 0.99);
        KPF32_CHECK(mix_on  == 0.0);
        KPF32_CHECK(fb_on   == 0);
    }

    // 2. 95% full and fragmented: no empty aligned chunk -> clean fallback to first-fit
    {
        sim_cache c(4096, 256);
        // every 20th cell left empty (205 holes ~ 5%), filled by sequences 0..3 round-robin
        llama_pos pos[4] = {0, 0, 0, 0};
        for (uint32_t i = 0; i < 4096; ++i) {
            if (i % 20 == 0) {
                continue;
            }
            const llama_seq_id s = (llama_seq_id) (i % 4);
            c.cells.pos_set(i, pos[s]++);
            c.cells.seq_add(i, s);
        }
        const uint32_t used0 = c.cells.get_used();
        KPF32_CHECK(used0 >= (uint32_t) (0.95*4096));

        std::vector<uint32_t> idxs;
        KPF32_CHECK(!c.affine.find(c.cells, 2, 1, false, idxs));
        KPF32_CHECK(idxs.empty());
        KPF32_CHECK(c.affine.head[2] == llama_kv_affine::NONE); // failure leaves no state behind

        for (int k = 0; k < 16; ++k) {
            KPF32_CHECK(c.append(2, pos[2]++, 1));
        }
        KPF32_CHECK(c.n_fallback == 16);
        KPF32_CHECK(c.cells.get_used() == used0 + 16);

        // fill every remaining hole, then the next append must fail (pool full), not corrupt anything
        while (c.cells.get_used() < 4096) {
            KPF32_CHECK(c.append(3, pos[3]++, 1));
        }
        KPF32_CHECK(!c.append(3, pos[3]++, 1));
    }

    // 3. seq_rm reuse
    {
        sim_cache c(1024, 256); // 4 chunks
        for (llama_pos p = 0; p < 256; ++p) {
            for (llama_seq_id s = 0; s < 4; ++s) {
                KPF32_CHECK(c.append(s, p, 1));
            }
        }
        KPF32_CHECK(c.mixed_fraction() == 0.0);
        const uint32_t h1 = c.affine.head[1];
        KPF32_CHECK(h1 != llama_kv_affine::NONE && h1 % 256 == 0);

        c.seq_rm_all(1);
        KPF32_CHECK(c.affine.head[1] == llama_kv_affine::NONE);
        KPF32_CHECK(c.cells.get_used() == 768);

        // a new sequence takes over the freed chunk in full, still unmixed
        for (llama_pos p = 0; p < 256; ++p) {
            KPF32_CHECK(c.append(5, p, 1));
        }
        KPF32_CHECK(c.affine.head[5] == h1);
        KPF32_CHECK(c.n_fallback == 0);
        KPF32_CHECK(c.mixed_fraction() == 0.0);

        // clear(): everything resets
        c.affine.reset_all();
        for (llama_seq_id s = 0; s < 8; ++s) {
            KPF32_CHECK(c.affine.head[s] == llama_kv_affine::NONE);
        }
    }

    // 4. contiguous ubatches stay inside one chunk and open a new one when they do not fit
    {
        sim_cache c(1024, 256);
        KPF32_CHECK(c.append(0, 0,   200, true));
        KPF32_CHECK(c.append(1, 0,   200, true));
        KPF32_CHECK(c.append(0, 200, 100, true)); // 56 left in seq 0's chunk -> new chunk
        KPF32_CHECK(c.n_fallback == 0);
        KPF32_CHECK(c.mixed_fraction() == 0.0);
        KPF32_CHECK(c.affine.head[0] % 256 == 0 && c.affine.head[0] != c.affine.head[1]);
        std::vector<uint32_t> idxs;
        KPF32_CHECK(!c.affine.find(c.cells, 0, 257, true, idxs)); // larger than a chunk -> first-fit
    }

    // 5. one ubatch holding 4 sequences: 4x1 decode and 4x8 verify, across chunk boundaries
    for (const uint32_t n_per : { 1u, 8u }) {
        sim_cache c(4096, 256);
        llama_pos p = 0;
        KPF32_CHECK(c.append_multi(4, p, 3)); // misalign so that 8-token groups straddle chunks
        for (p = 3; p + n_per <= 515; p += n_per) {
            KPF32_CHECK(c.append_multi(4, p, n_per));
        }
        KPF32_CHECK(c.n_fallback == 0);
        KPF32_CHECK(c.cells.get_used() == 4u*p);
        KPF32_CHECK(c.mixed_fraction() == 0.0);
    }

    // 6. find_multi is all-or-nothing: 2 free chunks for 4 sequences leaves no state behind
    {
        sim_cache c(512, 256);
        KPF32_CHECK(c.append_multi(4, 0, 1));
        KPF32_CHECK(c.n_fallback == 1);
        for (llama_seq_id s = 0; s < 4; ++s) {
            KPF32_CHECK(c.affine.head[s]   == llama_kv_affine::NONE);
            KPF32_CHECK(c.affine.cursor[s] == llama_kv_affine::NONE);
        }
    }

    if (g_fail) {
        fprintf(stderr, "test-kpf32-affine-chunk: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    printf("test-kpf32-affine-chunk: OK\n");
    return 0;
}
