#include "../src/llama-kv-find-slot-bitmap.h"

#include <cstdio>
#include <cstdlib>
#include <numeric>

static void check(bool ok) {
    if (!ok) {
        std::fprintf(stderr, "KV bitmap regression failed\n");
        std::abort();
    }
}

static void check_cells(const llama_kv_cells & cells) {
    if (!cells.bitmap_on()) {
        return;
    }
    for (uint32_t i = 0; i <= cells.size(); ++i) {
        uint32_t empty = i, used = i;
        while (empty < cells.size() && !cells.is_empty(empty)) { ++empty; }
        while (used < cells.size() && cells.is_empty(used)) { ++used; }
        check(cells.next_empty(i, cells.size()) == empty);
        check(cells.next_used(i, cells.size()) == used);
    }
}

static bool oracle(const llama_kv_cells & cells, uint32_t head, uint32_t n_tokens, bool cont,
                   uint32_t n_swa, llama_swa_type swa_type, std::vector<uint32_t> & idxs) {
    idxs.clear();
    uint32_t n_tested = 0;
    const uint32_t n_test = cont ? n_tokens : 1;
    while (true) {
        if (head + n_test > cells.size()) {
            n_tested += cells.size() - head;
            head = 0;
            continue;
        }
        for (uint32_t i = 0; i < n_test; ++i) {
            const auto idx = head++;
            ++n_tested;
            bool can_use = cells.is_empty(idx);
            if (!can_use && cells.seq_count(idx) == 1) {
                can_use = llama_hparams::is_masked_swa(n_swa, swa_type, cells.pos_get(idx),
                                                       cells.seq_pos_max(cells.seq_get(idx)) + 1);
            }
            if (can_use) {
                idxs.push_back(idx);
            } else if (cont) {
                break;
            }
        }
        if (idxs.size() == n_tokens) {
            return true;
        }
        if (cont) {
            idxs.clear();
        }
        if (n_tested >= cells.size()) {
            return false;
        }
    }
}

int main() {
    const bool enabled = llama_kv_find_slot_bitmap_enabled();
    uint64_t comparisons = 0;
    for (uint32_t size : {1u, 2u, 3u, 7u, 63u, 64u, 65u, 127u, 129u}) {
        llama_kv_cells cells;
        cells.resize(size);
        check(cells.bitmap_on() == enabled);
        const uint32_t layouts = size <= 7 ? 1u << size : 8;
        for (uint32_t layout = 0; layout < layouts; ++layout) {
            cells.reset();
            for (uint32_t i = 0; i < size; ++i) {
                const bool occupied = size <= 7 ? (layout >> i) & 1 : (i + layout) % 8 != 0;
                if (occupied) {
                    cells.pos_set(i, i);
                    cells.seq_add(i, i % 2);
                    if (i % 3 == 0) { cells.seq_add(i, 2); }
                }
            }
            check_cells(cells);
            auto range = cells.cp(0, size);
            check_cells(range);
            std::vector<uint32_t> indices(size);
            std::iota(indices.begin(), indices.end(), 0);
            std::reverse(indices.begin(), indices.end());
            auto scattered = cells.cp(indices);
            check_cells(scattered);
            for (uint32_t head = 0; enabled && head <= size; ++head) {
                for (uint32_t n = 1; n <= size; ++n) {
                    for (bool cont : {false, true}) {
                        for (auto swa : {LLAMA_SWA_TYPE_NONE, LLAMA_SWA_TYPE_STANDARD,
                                         LLAMA_SWA_TYPE_CHUNKED, LLAMA_SWA_TYPE_SYMMETRIC}) {
                            std::vector<uint32_t> a, b;
                            const bool ra = oracle(cells, head, n, cont, 4, swa, a);
                            const bool rb = llama_kv_find_slot_bitmap(cells, head, n, cont, 4, swa, b);
                            check(ra == rb && (!ra || a == b));
                            ++comparisons;
                        }
                    }
                }
            }
            for (uint32_t i = 0; i < size; ++i) {
                if (cells.is_empty(i)) { continue; }
                cells.pos_div(i, 2);
                check_cells(cells);
                cells.pos_add(i, -(int) size);
                check_cells(cells);
            }
            cells.reset_shift();
            cells.set(0, range);
            check_cells(cells);
            for (uint32_t i = 0; i < size; ++i) {
                if (!cells.is_empty(i) && cells.seq_has(i, 2)) {
                    cells.seq_rm(i, 2);
                    check_cells(cells);
                }
                cells.seq_keep(i, 0);
                check_cells(cells);
                if (!cells.is_empty(i)) { cells.rm(i); }
                check_cells(cells);
            }
            cells.set(indices, scattered);
            check_cells(cells);
            auto copied = cells;
            check_cells(copied);
            copied.resize(size + 1);
            check_cells(copied);
        }
    }
    std::printf("bitmap=%d comparisons=%llu: PASS\n", enabled, (unsigned long long) comparisons);
}
