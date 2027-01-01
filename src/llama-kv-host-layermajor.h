#pragma once

// KV-HOST-LAYERMAJOR-COALESCE-AND-ARCHIVE-1: header-only, plain-C++ host-RAM layer-major slab layout, pin-boundary-safe
// run coalescer, whole-vs-chunked restore planner, async store-ticket splitter and a CPU planning microbench.
// Independent of llama-kv-host-mirror.{h,cpp}; touches no libllama internals.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace llama_kvm_lm {

constexpr size_t TICKET_CAP_DEFAULT = size_t(64) << 20; // 64 MiB

inline size_t align_up(size_t v, size_t a) { return a ? (v + a - 1) / a * a : v; }

// One per-layer, per-kind (0 = K, 1 = V) contiguous slab.
struct slab {
    uint32_t layer        = 0;
    uint32_t kind         = 0;   // 0 = K, 1 = V
    uint32_t pin_reg_id   = 0;   // pin-registration region id
    int      numa_node    = -1;
    uint8_t * base_ptr    = nullptr;
    size_t   byte_len     = 0;   // page-aligned allocation length
    size_t   row_bytes    = 0;   // bytes per cell row
    uint32_t n_cells      = 0;
    size_t   pin_piece    = 0;   // >0: pin registration is done in pieces of this size (page multiple) inside the slab
};

// Page-safe geometry for one slab. The slab length is a page multiple; g = gcd(page, row) tells how often rows
// re-align with pages (every page/g rows, row boundaries coincide with a page boundary).
struct slab_geom {
    size_t   row_bytes;
    size_t   byte_len;        // page aligned
    size_t   gcd_page_row;
    size_t   rows_per_period; // lcm(page,row)/row
};

inline slab_geom make_geom(uint32_t n_cells, size_t row_bytes, size_t page) {
    slab_geom g{};
    g.row_bytes       = row_bytes;
    g.byte_len        = align_up(size_t(n_cells) * row_bytes, page);
    g.gcd_page_row    = std::gcd(page, row_bytes);
    g.rows_per_period = row_bytes ? page / g.gcd_page_row : 0;
    return g;
}

inline bool slab_invariants_ok(const slab & s, size_t page) {
    return s.base_ptr && s.row_bytes > 0 &&
           (reinterpret_cast<uintptr_t>(s.base_ptr) % page) == 0 &&
           (s.byte_len % page) == 0 &&
           size_t(s.n_cells) * s.row_bytes <= s.byte_len &&
           (s.pin_piece == 0 || (s.pin_piece % page) == 0);
}

// Region table: layer-major slab order (layer 0 K, layer 0 V, layer 1 K ...).
struct slab_table {
    std::vector<slab> slabs;
    uint32_t find(uint32_t layer, uint32_t kind) const {
        for (uint32_t i = 0; i < slabs.size(); ++i) if (slabs[i].layer == layer && slabs[i].kind == kind) return i;
        return UINT32_MAX;
    }
};

// Lay slabs contiguously in [arena, arena+len); each slab gets page-aligned base. One pin_reg_id per `slabs_per_pin`
// consecutive slabs. Returns false if the arena is too small / misaligned.
inline bool build_table(slab_table & t, uint8_t * arena, size_t arena_len, size_t page, uint32_t n_layers,
                        uint32_t n_cells, size_t k_row, size_t v_row, uint32_t slabs_per_pin, int numa) {
    t.slabs.clear();
    if ((reinterpret_cast<uintptr_t>(arena) % page) != 0) return false;
    size_t off = 0;
    for (uint32_t l = 0; l < n_layers; ++l) {
        for (uint32_t kind = 0; kind < 2; ++kind) {
            slab s;
            const size_t row = kind ? v_row : k_row;
            const slab_geom g = make_geom(n_cells, row, page);
            if (off + g.byte_len > arena_len) return false;
            s.layer = l; s.kind = kind;
            s.pin_reg_id = slabs_per_pin ? uint32_t(t.slabs.size()) / slabs_per_pin : 0;
            s.numa_node = numa; s.base_ptr = arena + off; s.byte_len = g.byte_len;
            s.row_bytes = row; s.n_cells = n_cells;
            t.slabs.push_back(s);
            off += g.byte_len;
        }
    }
    return true;
}

// Optional NUMA bind. Raw mbind syscall (no libnuma). Never fatal: returns a status, callers continue either way.
enum class bind_status { ok, skipped_no_node, unaligned, unsupported, failed };

inline bind_status try_mbind(void * addr, size_t len, int node, size_t page) {
    if (node < 0 || node >= 64) return bind_status::skipped_no_node;
    if ((reinterpret_cast<uintptr_t>(addr) % page) != 0 || (len % page) != 0) return bind_status::unaligned;
#if defined(__linux__) && defined(SYS_mbind)
    unsigned long mask = 1ul << node;
    long r = syscall(SYS_mbind, addr, len, 2 /*MPOL_BIND*/, &mask, 64ul, 0u);
    return r == 0 ? bind_status::ok : bind_status::failed; // EPERM/ENOSYS/EINVAL -> graceful fallback
#else
    return bind_status::unsupported;
#endif
}

// A requested transfer: cells [first, first+count) of slab `slab_idx`.
struct cell_range { uint32_t slab_idx; uint32_t first; uint32_t count; };

// A coalesced run: contiguous bytes inside ONE slab and ONE pin piece.
struct run {
    uint32_t slab_idx;
    uint32_t pin_reg_id;
    uint32_t pin_piece_idx;
    size_t   byte_off;   // offset within the slab
    size_t   byte_len;
};

// Coalesce (sorted or not, possibly overlapping) cell ranges into minimal runs. Never merges across slabs
// (layer / K-V kind) nor pin_reg_id, nor pin pieces, even when virtual addresses are adjacent.
inline std::vector<run> coalesce(const slab_table & t, std::vector<cell_range> req) {
    std::vector<run> out;
    std::sort(req.begin(), req.end(), [](const cell_range & a, const cell_range & b) {
        return a.slab_idx != b.slab_idx ? a.slab_idx < b.slab_idx : a.first < b.first;
    });
    auto push = [&](uint32_t si, size_t b0, size_t b1) { // byte range [b0,b1) in slab si
        const slab & s = t.slabs[si];
        while (b0 < b1) {
            size_t piece = s.pin_piece ? b0 / s.pin_piece : 0;
            size_t end   = s.pin_piece ? std::min(b1, (piece + 1) * s.pin_piece) : b1;
            if (!out.empty()) {
                run & r = out.back();
                if (r.slab_idx == si && r.pin_reg_id == s.pin_reg_id && r.pin_piece_idx == piece &&
                    r.byte_off + r.byte_len == b0) { r.byte_len += end - b0; b0 = end; continue; }
            }
            out.push_back({si, s.pin_reg_id, uint32_t(piece), b0, end - b0});
            b0 = end;
        }
    };
    // per-slab union of ranges first, then emit
    size_t i = 0;
    while (i < req.size()) {
        const uint32_t si = req[i].slab_idx;
        const slab & s = t.slabs[si];
        uint64_t cur0 = 0, cur1 = 0; bool have = false;
        for (; i < req.size() && req[i].slab_idx == si; ++i) {
            if (req[i].count == 0) continue;
            uint64_t a = req[i].first, b = a + req[i].count;
            if (b > s.n_cells) b = s.n_cells;
            if (a >= b) continue;
            if (have && a <= cur1) { cur1 = std::max(cur1, b); continue; }
            if (have) push(si, cur0 * s.row_bytes, cur1 * s.row_bytes);
            cur0 = a; cur1 = b; have = true;
        }
        if (have) push(si, cur0 * s.row_bytes, cur1 * s.row_bytes);
    }
    return out;
}

inline size_t runs_bytes(const std::vector<run> & r) { size_t n = 0; for (auto & x : r) n += x.byte_len; return n; }

// Count adjacent run pairs that are byte-adjacent in virtual address but differ in pin id/slab/piece: these must
// exist as separate runs. Returns violations = runs that span more than one pin piece/slab (always 0 by construction
// if validated against the table).
inline size_t count_pin_violations(const slab_table & t, const std::vector<run> & runs) {
    size_t v = 0;
    for (auto & r : runs) {
        const slab & s = t.slabs[r.slab_idx];
        if (r.pin_reg_id != s.pin_reg_id) ++v;
        if (r.byte_off + r.byte_len > s.byte_len) ++v;
        if (s.pin_piece && r.byte_len &&
            (r.byte_off / s.pin_piece) != ((r.byte_off + r.byte_len - 1) / s.pin_piece)) ++v;
    }
    return v;
}

// gather: pack runs into staging (returns bytes). scatter: inverse.
inline size_t gather_runs(const slab_table & t, const std::vector<run> & runs, uint8_t * staging) {
    size_t o = 0;
    for (auto & r : runs) { memcpy(staging + o, t.slabs[r.slab_idx].base_ptr + r.byte_off, r.byte_len); o += r.byte_len; }
    return o;
}
inline size_t scatter_runs(const slab_table & t, const std::vector<run> & runs, const uint8_t * staging) {
    size_t o = 0;
    for (auto & r : runs) { memcpy(t.slabs[r.slab_idx].base_ptr + r.byte_off, staging + o, r.byte_len); o += r.byte_len; }
    return o;
}

// Per-cell reference in canonical order (slab, cell ascending, duplicates removed).
inline std::vector<std::pair<uint32_t,uint32_t>> unique_cells(const slab_table & t, const std::vector<cell_range> & req) {
    std::vector<std::pair<uint32_t,uint32_t>> c;
    for (auto & q : req) for (uint32_t k = 0; k < q.count; ++k)
        if (q.first + k < t.slabs[q.slab_idx].n_cells) c.emplace_back(q.slab_idx, q.first + k);
    std::sort(c.begin(), c.end()); c.erase(std::unique(c.begin(), c.end()), c.end());
    return c;
}
inline size_t gather_per_cell(const slab_table & t, const std::vector<cell_range> & req, uint8_t * staging) {
    size_t o = 0;
    for (auto & [si, ci] : unique_cells(t, req)) {
        const slab & s = t.slabs[si];
        memcpy(staging + o, s.base_ptr + size_t(ci) * s.row_bytes, s.row_bytes); o += s.row_bytes;
    }
    return o;
}
inline size_t scatter_per_cell(const slab_table & t, const std::vector<cell_range> & req, const uint8_t * staging) {
    size_t o = 0;
    for (auto & [si, ci] : unique_cells(t, req)) {
        const slab & s = t.slabs[si];
        memcpy(s.base_ptr + size_t(ci) * s.row_bytes, staging + o, s.row_bytes); o += s.row_bytes;
    }
    return o;
}

// Whole-vs-chunked restore planner.
struct restore_policy {
    double   whole_occupancy = 0.75;     // occupancy >= this -> whole slab
    size_t   run_overhead_bytes = 64 << 10; // per-run fixed cost expressed in equivalent bytes
};
enum class restore_mode { whole, chunked, empty };

inline restore_mode plan_restore(size_t live_bytes, size_t slab_bytes, size_t n_runs, const restore_policy & p = {}) {
    if (live_bytes == 0 || slab_bytes == 0) return restore_mode::empty;
    const double occ = double(live_bytes) / double(slab_bytes);
    if (occ >= p.whole_occupancy) return restore_mode::whole;
    // fragmentation: chunked cost = bytes + runs * overhead; whole cost = slab bytes
    if (double(live_bytes) + double(n_runs) * double(p.run_overhead_bytes) >= double(slab_bytes)) return restore_mode::whole;
    return restore_mode::chunked;
}

// Async store-ticket splitter.
struct ticket { uint32_t pin_reg_id; size_t offset; size_t bytes; };

inline std::vector<ticket> split_ticket(const ticket & t, size_t cap = TICKET_CAP_DEFAULT) {
    std::vector<ticket> out;
    if (cap == 0) cap = TICKET_CAP_DEFAULT;
    for (size_t o = 0; o < t.bytes; o += cap) out.push_back({t.pin_reg_id, t.offset + o, std::min(cap, t.bytes - o)});
    return out;
}

// Planning microbench: n_regions slabs each with `runs` fragmented runs (deterministic LCG). Returns checksum.
struct bench_result { uint64_t checksum; size_t total_runs; double ms; };

inline bench_result bench_plan(uint32_t n_regions, uint32_t runs_per_region, uint64_t seed) {
    slab_table t;
    const uint32_t n_cells = runs_per_region * 4 + 8;
    t.slabs.resize(n_regions);
    for (uint32_t i = 0; i < n_regions; ++i) {
        t.slabs[i].layer = i / 2; t.slabs[i].kind = i & 1; t.slabs[i].pin_reg_id = i / 4;
        t.slabs[i].row_bytes = 256; t.slabs[i].n_cells = n_cells; t.slabs[i].byte_len = size_t(n_cells) * 256;
    }
    auto t0 = std::chrono::steady_clock::now();
    uint64_t x = seed * 6364136223846793005ull + 1442695040888963407ull, ck = 0;
    size_t total = 0;
    std::vector<cell_range> req;
    for (uint32_t i = 0; i < n_regions; ++i) {
        req.clear();
        for (uint32_t r = 0; r < runs_per_region; ++r) {
            x = x * 6364136223846793005ull + 1442695040888963407ull;
            req.push_back({i, uint32_t((x >> 33) % (n_cells - 2)), 1 + uint32_t((x >> 20) & 1)});
        }
        auto runs = coalesce(t, req);
        total += runs.size();
        size_t live = runs_bytes(runs);
        ck = ck * 1315423911ull + live + uint64_t(plan_restore(live, t.slabs[i].byte_len, runs.size())) * 7 + runs.size();
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return {ck, total, ms};
}

} // namespace llama_kvm_lm
