#pragma once

// OPT-288: LLAMA_KV_FIND_SLOT_BITMAP=1 bitmap-accelerated find_slot search.
// Reproduces EXACTLY the circular first-fit order (incl. the n_tested give-up accounting)
// of the scalar loop in llama_kv_cache::find_slot():
//  - non-SWA caches: usable <=> empty, so occupied runs are skipped with ctz on the occupancy bitmap
//  - SWA caches: exact scalar fallback (empty cells accepted immediately), occupied cells use the scalar
//    SWA test (seq_pos_max cached per sequence for the duration of the call; cells are not mutated)

#include "llama-kv-cells.h"
#include "llama-hparams.h"

#include <algorithm>
#include <bitset>
#include <cstdint>
#include <vector>

// returns true and fills idxs (n_tokens entries) on success, false if the scalar loop would fail
static inline bool llama_kv_find_slot_bitmap(
        const llama_kv_cells  & cells,
        uint32_t                head_cur,
        uint32_t                n_tokens,
        bool                    cont,
        uint32_t                n_swa,
        llama_swa_type          swa_type,
        std::vector<uint32_t> & idxs) {
    const uint32_t size   = cells.size();
    const uint32_t n_test = cont ? n_tokens : 1;

    idxs.clear();

    uint32_t n_tested = 0;

    if (swa_type == LLAMA_SWA_TYPE_NONE) {
        if (cont) {
            const uint32_t lim = size - n_test + 1; // window starts c < lim satisfy c + n_test <= size
            while (true) {
                if (head_cur + n_test > size) {
                    n_tested += size - head_cur;
                    head_cur = 0;
                    continue;
                }

                const uint32_t end = head_cur + n_test;
                const uint32_t j   = cells.next_used(head_cur, end);
                if (j == end) {
                    for (uint32_t k = head_cur; k < end; ++k) {
                        idxs.push_back(k);
                    }
                    return true;
                }

                // scalar: tests cells [head_cur, j], fails at j
                n_tested += j - head_cur + 1;
                head_cur  = j + 1;
                if (n_tested >= size) {
                    return false;
                }

                // scalar: every window starting on an occupied cell c (c + n_test <= size) fails after testing c only
                if (head_cur < lim) {
                    const uint32_t e = cells.next_empty(head_cur, lim);
                    const uint32_t k = e - head_cur;
                    if (k > 0) {
                        if (n_tested + k >= size) {
                            return false;
                        }
                        n_tested += k;
                        head_cur  = e;
                    }
                }
            }
        }

        while (true) {
            if (head_cur >= size) {
                head_cur = 0;
                continue;
            }

            if (!cells.is_empty(head_cur)) {
                const uint32_t e = cells.next_empty(head_cur, size);
                // scalar: each skipped occupied cell is tested and counted, without being usable
                const uint32_t k = e - head_cur;
                if (n_tested + k >= size) {
                    return false;
                }
                n_tested += k;
                head_cur  = e;
                continue;
            }

            // accept the whole empty run [head_cur, e2), bounded by the tokens still needed and by the
            // scalar give-up point (n_tested reaching size); success is checked before give-up as in scalar
            uint32_t lim2 = std::min<uint32_t>(size - head_cur, n_tokens - (uint32_t) idxs.size());
            lim2 = std::min<uint32_t>(lim2, size - n_tested);
            const uint32_t m = lim2 == 1 ? 1 : cells.next_used(head_cur, head_cur + lim2) - head_cur; // head_cur is empty -> m >= 1
            for (uint32_t k = 0; k < m; ++k) {
                idxs.push_back(head_cur + k);
            }
            head_cur += m;
            n_tested += m;

            if (idxs.size() == n_tokens) {
                return true;
            }
            if (n_tested >= size) {
                return false;
            }
        }
    }

    // SWA: exact scalar structure, cheaper per-cell test
    llama_pos                     pmax_cache[LLAMA_MAX_SEQ];
    std::bitset<LLAMA_MAX_SEQ>    pmax_valid;

    while (true) {
        if (head_cur + n_test > size) {
            n_tested += size - head_cur;
            head_cur = 0;
            continue;
        }

        for (uint32_t i = 0; i < n_test; i++) {
            const auto idx = head_cur;

            head_cur++;
            n_tested++;

            bool can_use = cells.is_empty(idx);

            if (!can_use && cells.seq_count(idx) == 1) {
                const llama_pos    pos_cell    = cells.pos_get(idx);
                const llama_seq_id seq_id_cell = cells.seq_get(idx);

                if (!pmax_valid.test(seq_id_cell)) {
                    pmax_cache[seq_id_cell] = cells.seq_pos_max(seq_id_cell);
                    pmax_valid.set(seq_id_cell);
                }

                if (llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, pmax_cache[seq_id_cell] + 1)) {
                    can_use = true;
                }
            }

            if (can_use) {
                idxs.push_back(idx);
            } else {
                if (cont) {
                    break;
                }
            }
        }

        if (idxs.size() == n_tokens) {
            return true;
        }

        if (cont) {
            idxs.clear();
        }

        if (n_tested >= size) {
            return false;
        }
    }
}
