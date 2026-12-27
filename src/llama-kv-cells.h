#pragma once

#include "llama.h"
#include "llama-cparams.h"

#include <atomic>
#include <bitset>
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <vector>

struct llama_kv_cell_ext {
    // 2D spatial positions, typically used for M-RoPE
    llama_pos x = 0;
    llama_pos y = 0;

    // when tok = LLAMA_TOKEN_NULL when the cell is produced by embedding input (i.e. multimodal)
    // use case: n-gram embeddings hash
    llama_token tok = LLAMA_TOKEN_NULL;

    // Attention Matching (arxiv:2602.16284) per-cell additive attention bias. Consumed by the KQ mask
    // only when LLAMA_KV_AM_BETA=1 (default OFF); never serialized, so it MUST stay the last member
    // (state files carry the first LLAMA_KV_CELL_EXT_WIRE_SIZE bytes only).
    float beta = 0.0f;

    // return true if the current 2D spatial position is greater than other
    bool is_2d_gt(llama_pos ox, llama_pos oy) const {
        return (y > oy) || (y == oy && x > ox);
    }

    void reset() {
        static_assert(std::is_trivially_copyable_v<llama_kv_cell_ext>);

        *this = llama_kv_cell_ext{};
    }
};

// OPT-288: LLAMA_KV_FIND_SLOT_BITMAP=1 maintains a 64-bit-word occupancy bitmap (bit = 1 <=> cell used)
// mirroring the "used" set, so find_slot can skip occupied runs with ctz. default OFF: no bitmap is kept
static inline bool llama_kv_find_slot_bitmap_enabled() {
    static std::atomic<int> enabled {-1};
    int value = enabled.load(std::memory_order_relaxed);
    if (value < 0) {
        const char * env = std::getenv("LLAMA_KV_FIND_SLOT_BITMAP");
        value = (env == nullptr || std::strcmp(env, "0") != 0) ? 1 : 0;
        enabled.store(value, std::memory_order_relaxed);
    }
    return value == 1;
}

// bytes of llama_kv_cell_ext written to / read from state buffers (everything before `beta`)
static constexpr size_t LLAMA_KV_CELL_EXT_WIRE_SIZE = offsetof(llama_kv_cell_ext, beta);

// default-off knob: inject llama_kv_cell_ext::beta into the KQ mask (read per mask build, not cached)
static inline bool llama_kv_am_beta_enabled() {
    const char * e = getenv("LLAMA_KV_AM_BETA");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
}

// value written into the KQ mask for a kept (unmasked) cell
static inline float llama_kv_am_mask_value(const llama_kv_cell_ext & ext, bool am_beta) {
    return am_beta ? ext.beta : 0.0f;
}

// meta information about KV cells that can be part of multiple sequences at the same time
// TODO: add unit tests
class llama_kv_cells {
public:
    void reset() {
        qsa_dense_valid = false;
        qsa_append_valid = false;
        ++qsa_revision;
        for (uint32_t i = 0; i < pos.size(); ++i) {
            pos[i]   = -1;
            ext[i].reset();
            shift[i] =  0;
            seq[i].reset();
        }

        has_shift = false;

        used.clear();

        occ_on = llama_kv_find_slot_bitmap_enabled();
        if (occ_on) {
            occ.assign((pos.size() + 63)/64, 0);
        } else {
            occ.clear();
        }

        for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
            seq_pos[s].clear();
            seq_ncells[s] = 0;
        }
    }

    void reset_shift() {
        has_shift = false;

        for (uint32_t i = 0; i < shift.size(); ++i) {
            shift[i] = 0;
        }
    }

    uint32_t size() const {
        return pos.size();
    }

    void resize(uint32_t n) {
        pos.resize(n);
        ext.resize(n);
        shift.resize(n);
        seq.resize(n);

        reset();
    }

    bool is_empty(uint32_t i) const {
        assert(i < pos.size());
        assert((pos[i] < 0 && pos[i] == -1) || pos[i] >= 0);

        return pos[i] == -1;
    }

    // OPT-288: occupancy bitmap queries (valid only when bitmap_on())
    bool bitmap_on() const {
        return occ_on;
    }

    // first empty cell in [i, end), or end if none (end <= size())
    uint32_t next_empty(uint32_t i, uint32_t end) const {
        assert(occ_on && end <= pos.size());
        if (i >= end) {
            return end;
        }
        uint32_t w = i >> 6;
        uint64_t bits = ~occ[w] & (~0ULL << (i & 63));
        const uint32_t w_end = (end + 63) >> 6;
        while (true) {
            if (bits) {
                const uint32_t r = (w << 6) + occ_ctz(bits);
                return r < end ? r : end;
            }
            if (++w >= w_end) {
                return end;
            }
            bits = ~occ[w];
        }
    }

    // first used cell in [i, end), or end if none (end <= size())
    uint32_t next_used(uint32_t i, uint32_t end) const {
        assert(occ_on && end <= pos.size());
        if (i >= end) {
            return end;
        }
        uint32_t w = i >> 6;
        uint64_t bits = occ[w] & (~0ULL << (i & 63));
        const uint32_t w_end = (end + 63) >> 6;
        while (true) {
            if (bits) {
                const uint32_t r = (w << 6) + occ_ctz(bits);
                return r < end ? r : end;
            }
            if (++w >= w_end) {
                return end;
            }
            bits = occ[w];
        }
    }

    uint32_t get_used() const {
        return used.size();
    }

    // the index of the first cell that is used
    // return 0 if no cells are used
    uint32_t used_min() const {
        return used.empty() ? 0 : *used.begin();
    }

    // the index of the last cell that is used + 1
    // return 0 if no cells are used
    uint32_t used_max_p1() const {
        return used.empty() ? 0 : *used.rbegin() + 1;
    }

    bool get_has_shift() const {
        return has_shift;
    }

    const llama_pos * get_shift_data() const {
        return shift.data();
    }

    // move cell isrc to idst (used during defrag)
    //void mv(uint32_t isrc, uint32_t idst) {
    //    assert(isrc < pos.size());
    //    assert(idst < pos.size());

    //    assert(pos[idst] == -1);
    //    assert(pos[isrc] != -1);

    //    pos  [idst] = pos  [isrc];
    //    shift[idst] = shift[isrc];
    //    seq  [idst] = seq  [isrc];

    //    pos  [isrc] = -1;
    //    shift[isrc] =  0;
    //    seq  [isrc].reset();

    //    used.erase (isrc);
    //    used.insert(idst); occ_set(idst);
    //}

    // copy the state of cells [i, i + n) (used for save/restore the state of the cells)
    llama_kv_cells cp(uint32_t i, uint32_t n) const {
        assert(i + n <= pos.size());

        llama_kv_cells res;

        res.resize(n);

        for (uint32_t j = 0; j < n; ++j) {
            const auto idx = i + j;

            res.pos[j] = pos[idx];
            res.ext[j] = ext[idx];
            res.seq[j] = seq[idx];

            if (res.pos[j] != -1) {
                res.occ_set(j);
            }

            assert(shift[idx] == 0);
        }

        return res;
    }

    // copy the state of cells [idxs[0], idxs[1], ..., idxs[idxs.size() - 1])
    llama_kv_cells cp(const std::vector<uint32_t> & idxs) const {
        llama_kv_cells res;

        res.resize(idxs.size());

        for (uint32_t j = 0; j < idxs.size(); ++j) {
            const auto idx = idxs[j];

            res.pos[j] = pos[idx];
            res.ext[j] = ext[idx];
            res.seq[j] = seq[idx];

            if (res.pos[j] != -1) {
                res.occ_set(j);
            }

            assert(shift[idx] == 0);
        }

        return res;
    }

    // set the state of cells [i, i + other.pos.size()) (used for save/restore the state of the cells)
    void set(uint32_t i, const llama_kv_cells & other) {
        qsa_dense_valid = false;
        qsa_append_valid = false;
        ++qsa_revision;
        assert(i + other.pos.size() <= pos.size());

        for (uint32_t j = 0; j < other.pos.size(); ++j) {
            const auto idx = i + j;

            if (pos[idx] == -1 && other.pos[j] != -1) {
                used.insert(i + j); occ_set(i + j);
            }

            if (pos[idx] != -1 && other.pos[j] == -1) {
                used.erase(i + j); occ_clr(i + j);
            }

            if (pos[idx] != -1) {
                seq_pos_rm(i + j);
            }

            pos[idx] = other.pos[j];
            ext[idx] = other.ext[j];
            seq[idx] = other.seq[j];

            if (pos[idx] != -1) {
                seq_pos_add(i + j);
            }

            assert(shift[idx] == 0);
        }
    }

    // set the state of cells [idxs[0], idxs[1], ..., idxs[idxs.size() - 1])
    void set(const std::vector<uint32_t> & idxs, const llama_kv_cells & other) {
        qsa_dense_valid = false;
        qsa_append_valid = false;
        ++qsa_revision;
        assert(idxs.size() == other.pos.size());

        for (uint32_t j = 0; j < other.pos.size(); ++j) {
            const auto idx = idxs[j];

            if (pos[idx] == -1 && other.pos[j] != -1) {
                used.insert(idx); occ_set(idx);
            }

            if (pos[idx] != -1 && other.pos[j] == -1) {
                used.erase(idx); occ_clr(idx);
            }

            if (pos[idx] != -1) {
                seq_pos_rm(idx);
            }

            pos[idx] = other.pos[j];
            ext[idx] = other.ext[j];
            seq[idx] = other.seq[j];

            if (pos[idx] != -1) {
                seq_pos_add(idx);
            }

            assert(shift[idx] == 0);
        }
    }

    // clear a non-empty cell
    void rm(uint32_t i) {
        qsa_dense_valid = false;
        qsa_append_valid = false;
        ++qsa_revision;
        assert(i < pos.size());
        assert(pos[i] != -1);

        seq_pos_rm(i);
        seq[i].reset();

        pos[i] = -1;
        ext[i].reset();
        shift[i] = 0;

        used.erase(i); occ_clr(i);
    }

    // note: call only if the cell has seq_id
    // return true if the cell becomes empty
    bool seq_rm(uint32_t i, llama_seq_id seq_id) {
        assert(i < pos.size());
        assert(seq[i].test(seq_id));
        assert(pos[i] != -1);
        assert(seq_id >= 0);

        // [TAG_W37B_B2] both proofs describe a prefix, so removing its last cell keeps them true
        const bool only = (qsa_dense_valid || qsa_append_valid) && seq[i].count() == 1;
        if (qsa_dense_valid && only && i + 1 == qsa_dense_count && seq_id == qsa_dense_seq) {
            qsa_dense_valid = --qsa_dense_count != 0;
        } else {
            qsa_dense_valid = false;
        }
        if (qsa_append_valid && only && i + 1 == qsa_append_count) {
            qsa_append_valid = --qsa_append_count != 0;
        } else {
            qsa_append_valid = false;
        }
        ++qsa_revision; // uploaded inputs are stale either way

        seq[i].reset(seq_id);
        seq_pos_dec(seq_id, pos[i]);

        if (seq[i].none()) {
            pos[i] = -1;
            ext[i].reset();
            shift[i] = 0;

            used.erase(i); occ_clr(i);

            return true;
        }

        return false;
    }

    // return true if the cell becomes empty (i.e. it did not contain seq_id before the call)
    bool seq_keep(uint32_t i, llama_seq_id seq_id) {
        qsa_dense_valid = false;
        qsa_append_valid = false;
        ++qsa_revision;
        assert(i < pos.size());

        if (seq[i].test(seq_id)) {
            seq_pos_rm(i);
            seq[i].reset();

            seq[i].set(seq_id);
            seq_pos_inc(seq_id, pos[i]);

            return false;
        }

        if (seq[i].any()) {
            seq_pos_rm(i);
            seq[i].reset();

            pos[i] = -1;
            ext[i].reset();
            shift[i] = 0;

            used.erase(i); occ_clr(i);

            return true;
        }

        assert(pos[i] == -1);

        return false;
    }

    // number of different sequences in the cell
    int seq_count(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return seq[i].count();
    }

    // check if the cell contains seq_id
    bool seq_has(uint32_t i, llama_seq_id seq_id) const {
        assert(i < pos.size());
        assert(seq_id >= 0);

        return seq[i].test(seq_id);
    }

    // gather the token ids of the cells in `seqs` with position in [p0, p1)
    // the callback receives (seq_id, pos, token) for every such (cell, seq) pair
    // note: used by n-gram input embeddings to recover the tokens preceding a ubatch
    template<typename F>
    void for_each_token_in(const std::bitset<LLAMA_MAX_SEQ> & seqs, llama_pos p0, llama_pos p1, F && f) const {
        for (const auto & i : used) {
            if (pos[i] < p0 || pos[i] >= p1) {
                continue;
            }

            const auto m = seq[i] & seqs;
            if (m.none()) {
                continue;
            }

            for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (m.test(s)) {
                    f(s, pos[i], ext[i].tok);
                }
            }
        }
    }

    // as for_each_token_in, but visits the used cells in REVERSE cell order and stops as soon as f returns true
    // (Q38FN-CPU-HOST-DEPTH-1: the newest predecessors sit in the highest cells, so a decode step stops after O(n) cells)
    template<typename F>
    bool for_each_token_in_rev(const std::bitset<LLAMA_MAX_SEQ> & seqs, llama_pos p0, llama_pos p1, F && f) const {
        for (auto it = used.rbegin(); it != used.rend(); ++it) {
            const uint32_t i = *it;
            if (pos[i] < p0 || pos[i] >= p1) {
                continue;
            }

            const auto m = seq[i] & seqs;
            if (m.none()) {
                continue;
            }

            for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (m.test(s) && f(s, pos[i], ext[i].tok)) {
                    return true;
                }
            }
        }
        return false;
    }

    // note: call only if the cell is not empty and the seq_id is not in the cell
    void seq_add(uint32_t i, llama_seq_id seq_id) {
        assert(i < pos.size());
        assert(pos[i] != -1);
        assert(!seq[i].test(seq_id));

        if (qsa_dense_valid && (i + 1 != qsa_dense_count || seq_id != qsa_dense_seq || seq[i].any())) {
            qsa_dense_valid = false;
        }
        if (qsa_append_valid && (i + 1 != qsa_append_count || seq[i].any() ||
            pos[i] != seq_pos_max(seq_id) + 1)) {
            qsa_append_valid = false;
            ++qsa_revision;
        }
        seq[i].set(seq_id);
        seq_pos_inc(seq_id, pos[i]);
    }

    // return the sequence id of this cell
    // note: call only for cells with exactly one sequence
    llama_seq_id seq_get(uint32_t i) const {
        assert(seq[i].count() == 1);

        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (seq[i].test(s)) {
                return s;
            }
        }

        return -1;
    }

    // Prove that every integer position in [p0, p1) occurs exactly once for this sequence.
    // This is occupancy only: it does not prove token provenance or safe rollback.
    bool seq_pos_covers_unique(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const {
        if (seq_id < 0 || seq_id >= LLAMA_MAX_SEQ || p0 < 0 || p1 < p0) {
            return false;
        }
        const auto & positions = seq_pos[seq_id];
        auto it = positions.lower_bound(p0);
        for (llama_pos p = p0; p < p1; ++p) {
            if (it == positions.end() || it->first != p || it->second != 1) {
                return false;
            }
            ++it;
        }
        return true;
    }

    // the minimum position of sequence seq_id currently present in any of the cells
    // return -1 if the sequence is not present
    llama_pos seq_pos_min(llama_seq_id seq_id) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        if (seq_pos[seq_id].empty()) {
            return -1;
        }

        assert(seq_pos[seq_id].begin()->second > 0);

        return seq_pos[seq_id].begin()->first;
    }

    // the maximum position of sequence seq_id currently present in any of the cells
    // return -1 if the sequence is not present
    llama_pos seq_pos_max(llama_seq_id seq_id) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        if (seq_pos[seq_id].empty()) {
            return -1;
        }

        assert(seq_pos[seq_id].rbegin()->second > 0);

        return seq_pos[seq_id].rbegin()->first;
    }

    // number of cells holding (seq_id, p); 0 if none (Wave 31F: lets get_prev_tokens() prove a probed cell is the only one)
    int seq_pos_count(llama_seq_id seq_id, llama_pos p) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        const auto it = seq_pos[seq_id].find(p);
        return it == seq_pos[seq_id].end() ? 0 : it->second;
    }

    // note: call only if the cell is not empty
    llama_pos pos_get(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return pos[i];
    }

    // OPT-244: raw read-only views for the flat KQ mask builder (pos == -1 marks an empty cell)
    const llama_pos * pos_data() const { return pos.data(); }
    const std::bitset<LLAMA_MAX_SEQ> * seq_data() const { return seq.data(); }

    // OPT-244: number of non-empty cells holding seq_id (== sum of the seq_pos[seq_id] counts, maintained with them)
    // when it equals get_used(), every non-empty cell holds seq_id and the seq bitsets need not be read
    uint32_t seq_n_cells(llama_seq_id seq_id) const {
        assert(seq_id >= 0 && seq_id < LLAMA_MAX_SEQ);
        return seq_ncells[seq_id];
    }

    const llama_kv_cell_ext & ext_get(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return ext[i];
    }

    // note: call only if the cell is not empty
    llama_pos get_shift(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return shift[i];
    }

    // check if a cell is not empty and its position is within [p0, p1)
    bool pos_in(uint32_t i, llama_pos p0, llama_pos p1) const {
        assert(i < pos.size());

        return pos[i] >= p0 && pos[i] < p1;
    }

    // set the position of an empty cell
    // does not modify "has_shift"
    // note: call only if the cell is empty
    void pos_set(uint32_t i, llama_pos p) {
        assert(i < pos.size());
        assert(pos[i] == -1);
        assert(seq[i].none());

        if (qsa_dense_valid && i == qsa_dense_count && p == (llama_pos) i) {
            ++qsa_dense_count;
        } else {
            qsa_dense_valid = false;
        }
        if (qsa_append_valid && i == qsa_append_count) {
            ++qsa_append_count;
        } else {
            qsa_append_valid = false;
            ++qsa_revision;
        }
        pos[i] = p;

        used.insert(i); occ_set(i);
    }

    void ext_set(uint32_t i, llama_kv_cell_ext p) {
        assert(i < ext.size());
        ext[i] = p;
    }

    // pos[i] = pos[i] + d
    // sets "has_shift" to true
    // note: call only if the cell is not empty
    bool pos_add(uint32_t i, llama_pos d) {
        qsa_dense_valid = false;
        qsa_append_valid = false;
        ++qsa_revision;
        assert(i < pos.size());
        assert(pos[i] != -1);

        seq_pos_rm(i);

        pos[i]   += d;
        shift[i] += d;

        has_shift = true;

        if (pos[i] < 0) {
            seq[i].reset();
            pos[i] = -1;
            shift[i] = 0;

            used.erase(i); occ_clr(i);

            return true;
        }

        seq_pos_add(i);

        return false;
    }

    // record that the K stored in cell i was rotated for position (pos[i] - d) and must be re-rotated by d
    // does NOT touch pos[i]; used by chunk-KV inject, which writes the cell directly at its final position
    // sets "has_shift" to true
    // note: call only if the cell is not empty
    void mark_shift(uint32_t i, llama_pos d) {
        qsa_dense_valid = false;
        qsa_append_valid = false;
        ++qsa_revision;
        assert(i < pos.size());
        assert(pos[i] != -1);

        shift[i] += d;

        has_shift = true;
    }

    // pos[i] = pos[i] / d
    // sets "has_shift" to true
    // note: call only if the cell is not empty
    void pos_div(uint32_t i, int d) {
        qsa_dense_valid = false;
        qsa_append_valid = false;
        ++qsa_revision;
        assert(i < pos.size());
        assert(pos[i] != -1);

        const llama_pos p_old = pos[i];

        seq_pos_rm(i);

        pos[i]   /= d;
        shift[i] += pos[i] - p_old; // delta to ADD to the cached position (new - old), same sign convention as pos_add

        seq_pos_add(i);

        has_shift = true;
    }

    // A verified, single-sequence position == cell prefix; tail appends preserve the proof.
    uint32_t qsa_dense_prefix(llama_seq_id seq_id) const {
        if (qsa_dense_valid && qsa_dense_seq == seq_id && qsa_dense_count &&
            seq[qsa_dense_count - 1].count() == 1 && seq[qsa_dense_count - 1].test(seq_id)) {
            return qsa_dense_count;
        }
        const uint32_t n = get_used();
        if (n == 0 || used_max_p1() != n) {
            return 0;
        }
        for (uint32_t i = 0; i < n; ++i) {
            if (pos[i] != (llama_pos) i || seq[i].count() != 1 || !seq[i].test(seq_id)) {
                return 0;
            }
        }
        qsa_dense_valid = true;
        qsa_dense_seq = seq_id;
        return qsa_dense_count = n;
    }

    uint64_t qsa_append_revision() const { return qsa_revision; }

    uint32_t qsa_append_prefix() const {
        if (qsa_append_valid) {
            return qsa_append_count;
        }
        const uint32_t n = get_used();
        if (!n || used_max_p1() != n || has_shift) {
            return 0;
        }
        std::vector<llama_pos> next(LLAMA_MAX_SEQ, 0);
        for (uint32_t j = 0; j < n; ++j) {
            if (seq[j].count() != 1) {
                return 0;
            }
            const auto id = seq_get(j);
            if (pos[j] != next[id]++) {
                return 0;
            }
        }
        qsa_append_valid = true;
        return qsa_append_count = n;
    }

private:
    mutable bool qsa_append_valid = false;
    mutable uint32_t qsa_append_count = 0;
    uint64_t qsa_revision = 0;
    mutable bool qsa_dense_valid = false;
    mutable llama_seq_id qsa_dense_seq = -1;
    mutable uint32_t qsa_dense_count = 0;

    bool has_shift = false;

    // OPT-288: occupancy bitmap (bit i = 1 <=> pos[i] != -1), only maintained when occ_on
    bool occ_on = false;
    std::vector<uint64_t> occ;

    static uint32_t occ_ctz(uint64_t bits) {
        assert(bits != 0);
#if defined(__GNUC__) || defined(__clang__)
        return (uint32_t) __builtin_ctzll(bits);
#else
        uint32_t n = 0;
        while ((bits & 1) == 0) {
            bits >>= 1;
            ++n;
        }
        return n;
#endif
    }

    void occ_set(uint32_t i) {
        if (occ_on) {
            occ[i >> 6] |= 1ULL << (i & 63);
        }
    }

    void occ_clr(uint32_t i) {
        if (occ_on) {
            occ[i >> 6] &= ~(1ULL << (i & 63));
        }
    }

    // set of indices of used cells (i.e. pos[i] != -1, allowed to not have any seq_id)
    std::set<uint32_t> used;

    std::vector<llama_pos> pos;

    // stores extra info per cell
    std::vector<llama_kv_cell_ext> ext;

    // this array accumulates any applied shifts to the pos array since the last reset_shift() call
    // this is used to queue multiple updates to the pos array, which in the end can be applied in one go:
    //
    //   cells.pos_add(x, shift_x);
    //   cells.pos_div(y, shift_y);
    //   ...
    //
    //   if (cells.has_shift()) {
    //      for (int i = 0; i < n; ++i) {
    //          auto shift_i = cells.get_shift(i);
    //          ...
    //      }
    //      cells.reset_shift();
    //   }
    //
    std::vector<llama_pos> shift;

    using seq_set_t = std::bitset<LLAMA_MAX_SEQ>;

    // the bitset seq[i] tells us which sequences are currently occupying the i-th cell
    std::vector<seq_set_t> seq;

    // the set seq_pos[s][p] tells us how many times the position p is currently present for sequence s
    // if the position p is not present, seq_pos[s][p] is not set
    // this way seq_pos[s].begin() and seq_pos[s].rbegin() give us the min/max positions currently in the cache
    //
    // note that we cannot a use an std::set because in some cases a position can occur more than once for the same seq:
    //  - during performing a cache reuse via (rm + add)
    //  - some vision models have input embeddings with repeating positions
    //
    std::map<llama_pos, int> seq_pos[LLAMA_MAX_SEQ];

    // OPT-244: seq_ncells[s] == sum of seq_pos[s] counts (updated only in seq_pos_inc/seq_pos_dec/reset)
    uint32_t seq_ncells[LLAMA_MAX_SEQ] = {};

    // helper functions for updating `seq_pos`, once cell at a time:

    void seq_pos_dec(llama_seq_id s, llama_pos p) {
        auto it = seq_pos[s].find(p);
        assert(it != seq_pos[s].end());

        if (--it->second == 0) {
            seq_pos[s].erase(it);
        }
        seq_ncells[s]--;
    }

    void seq_pos_inc(llama_seq_id s, llama_pos p) {
        seq_pos[s][p]++;
        seq_ncells[s]++;
    }

    // remove cell i
    void seq_pos_rm(uint32_t i) {
        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (seq[i].test(s)) {
                seq_pos_dec(s, pos[i]);
            }
        }
    }

    // add cell i
    void seq_pos_add(uint32_t i) {
        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (seq[i].test(s)) {
                seq_pos_inc(s, pos[i]);
            }
        }
    }
};

using llama_kv_cells_vec = std::vector<llama_kv_cells>;
