#include "../src/llama-kv-host-layermajor.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>

using namespace llama_kvm_lm;

static int g_fail = 0, g_checks = 0;
#define CHECK(c) do { ++g_checks; if (!(c)) { ++g_fail; fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); } } while (0)

static const size_t PAGE = 4096;

struct arena {
    uint8_t * p = nullptr; size_t len = 0;
    arena(size_t n) : len(n) { p = (uint8_t *) aligned_alloc(PAGE, n); }
    ~arena() { free(p); }
};

static std::vector<cell_range> random_req(std::mt19937 & rng, const slab_table & t, int n, int maxlen) {
    std::vector<cell_range> r;
    for (int i = 0; i < n; ++i) {
        uint32_t s = rng() % t.slabs.size();
        uint32_t c = rng() % t.slabs[s].n_cells;
        r.push_back({s, c, 1 + uint32_t(rng() % maxlen)});
    }
    return r;
}

int main(int argc, char ** argv) {
    bool bench48 = argc > 1 && std::string(argv[1]) == "--bench-48t";

    // --- layout / alignment
    const uint32_t L = 4, NC = 300; const size_t KR = 192, VR = 100; // odd row sizes
    arena A(size_t(L) * 2 * align_up(NC * 192, PAGE) + PAGE);
    slab_table T;
    CHECK(build_table(T, A.p, A.len, PAGE, L, NC, KR, VR, 2, -1));
    CHECK(T.slabs.size() == 8);
    for (auto & s : T.slabs) CHECK(slab_invariants_ok(s, PAGE));
    for (size_t i = 1; i < T.slabs.size(); ++i) CHECK(T.slabs[i].base_ptr == T.slabs[i-1].base_ptr + T.slabs[i-1].byte_len); // adjacent VAs
    CHECK(T.slabs[1].pin_reg_id != T.slabs[2].pin_reg_id); // adjacent slabs, different pin ids
    CHECK(T.slabs[0].pin_reg_id == T.slabs[1].pin_reg_id);
    { auto g = make_geom(NC, 192, PAGE); CHECK(g.gcd_page_row == 64 && g.rows_per_period == 64 && g.byte_len % PAGE == 0); }
    { auto g = make_geom(NC, 4096, PAGE); CHECK(g.gcd_page_row == 4096 && g.rows_per_period == 1); }
    CHECK(T.find(2, 1) == 5 && T.find(9, 0) == UINT32_MAX);
    CHECK(try_mbind(A.p + 1, PAGE, 0, PAGE) == bind_status::unaligned);
    CHECK(try_mbind(A.p, PAGE, -1, PAGE) == bind_status::skipped_no_node);
    { auto st = try_mbind(A.p, PAGE, 0, PAGE); CHECK(st == bind_status::ok || st == bind_status::failed || st == bind_status::unsupported); }

    // --- pin-boundary: request spanning end of slab 1 and start of slab 2 (adjacent VAs, different pin ids)
    size_t pin_violations = 0, boundary_cases = 0;
    {
        std::vector<cell_range> req = {{1, NC - 3, 3}, {2, 0, 3}};
        auto runs = coalesce(T, req);
        CHECK(runs.size() == 2 && runs[0].pin_reg_id != runs[1].pin_reg_id);
        CHECK(runs[0].byte_off + runs[0].byte_len == size_t(NC) * VR && runs[1].byte_off == 0);
        pin_violations += count_pin_violations(T, runs); ++boundary_cases;
        // same pin id, different kind (slab 0 K / 1 V) also must not merge
        runs = coalesce(T, {{0, NC - 1, 1}, {1, 0, 1}}); CHECK(runs.size() == 2); ++boundary_cases;
        // same pin, same kind, adjacent layers? slab 0 & 2 differ in pin; slab 2 & 3 same pin different kind
        runs = coalesce(T, {{2, NC - 1, 1}, {3, 0, 1}}); CHECK(runs.size() == 2); ++boundary_cases;
    }
    // pin pieces within a slab: piece = 2 pages, run crossing piece boundary must split
    {
        slab_table P = T; P.slabs[0].pin_piece = 2 * PAGE; // 8192 B; row 192 -> cell 42 straddles
        auto runs = coalesce(P, {{0, 0, 60}});
        CHECK(runs.size() == 2 && runs[0].byte_off + runs[0].byte_len == 2 * PAGE && runs[1].pin_piece_idx == 1);
        pin_violations += count_pin_violations(P, runs); ++boundary_cases;
    }

    // --- memcmp parity: fill, gather by coalesced vs per-cell, scatter into clones, compare
    std::mt19937 rng(1234);
    int parity = 0, parity_cases = 0;
    arena B(A.len), stagA(A.len), stagB(A.len);
    auto patterns = [&](int kind) {
        std::vector<cell_range> r;
        switch (kind) {
            case 0: r = random_req(rng, T, 40, 9); break;                                           // fragmented
            case 1: for (int c = NC - 1; c >= 0; c -= 3) r.push_back({3, uint32_t(c), 1}); break;   // reverse
            case 2: r = {{5, 17, 1}}; break;                                                         // single
            case 3: r = {{4, 0, NC}}; break;                                                         // full slab
            case 4: for (uint32_t s = 0; s < 8; ++s) r.push_back({s, 0, NC}); break;                 // all pins
            case 5: r = random_req(rng, T, 100, 40); break;                                          // overlapping
        }
        return r;
    };
    for (int rep = 0; rep < 20; ++rep) for (int kind = 0; kind < 6; ++kind) {
        for (size_t i = 0; i < A.len; ++i) A.p[i] = uint8_t(rng());
        auto req = patterns(kind);
        auto runs = coalesce(T, req);
        pin_violations += count_pin_violations(T, runs);
        size_t n1 = gather_runs(T, runs, stagA.p), n2 = gather_per_cell(T, req, stagB.p);
        bool ok = n1 == n2 && n1 == runs_bytes(runs) && memcmp(stagA.p, stagB.p, n1) == 0;
        // restore parity into two zeroed clones
        slab_table TB = T, TC = T;
        arena C(A.len);
        memset(B.p, 0, B.len); memset(C.p, 0, C.len);
        for (size_t i = 0; i < T.slabs.size(); ++i) { TB.slabs[i].base_ptr = B.p + (T.slabs[i].base_ptr - A.p); TC.slabs[i].base_ptr = C.p + (T.slabs[i].base_ptr - A.p); }
        scatter_runs(TB, runs, stagA.p); scatter_per_cell(TC, req, stagB.p);
        ok = ok && memcmp(B.p, C.p, B.len) == 0;
        // and restored cells equal source
        size_t o = 0; for (auto & [si, ci] : unique_cells(T, req)) { auto & s = T.slabs[si];
            ok = ok && memcmp(B.p + (s.base_ptr - A.p) + size_t(ci) * s.row_bytes, s.base_ptr + size_t(ci) * s.row_bytes, s.row_bytes) == 0; o += s.row_bytes; }
        ++parity_cases; parity += ok; CHECK(ok);
    }
    CHECK(pin_violations == 0);
    // full-slab coalesces to exactly 1 run; reverse pattern never merges spaced cells
    CHECK(coalesce(T, {{4, 0, NC}}).size() == 1);
    CHECK(coalesce(T, {{4, 10, 5}, {4, 0, 10}}).size() == 1); // unsorted adjacent merges

    // --- restore planner thresholds
    const size_t SB = 100u << 20;
    CHECK(plan_restore(0, SB, 0) == restore_mode::empty);
    CHECK(plan_restore(SB * 3 / 4, SB, 1) == restore_mode::whole);
    CHECK(plan_restore(SB / 10, SB, 4) == restore_mode::chunked);
    CHECK(plan_restore(SB / 10, SB, 2000) == restore_mode::whole);  // fragmentation
    CHECK(plan_restore(SB / 2, SB, 1) == restore_mode::chunked);
    CHECK(plan_restore(SB * 74 / 100, SB, 1) == restore_mode::chunked);

    // --- ticket splitter
    int split_checks = 0;
    for (size_t mib : {size_t(0), size_t(1), size_t(63), size_t(64), size_t(65), size_t(128), size_t(200), size_t(512)}) {
        size_t bytes = (mib << 20) + (mib == 1 ? 17 : 0);
        ticket t{7, 4096, bytes};
        auto v = split_ticket(t);
        size_t tot = 0, off = t.offset; bool ok = true;
        for (auto & s : v) { ok = ok && s.bytes <= TICKET_CAP_DEFAULT && s.bytes > 0 && s.offset == off && s.pin_reg_id == 7; off += s.bytes; tot += s.bytes; }
        ok = ok && tot == bytes && v.size() == (bytes + TICKET_CAP_DEFAULT - 1) / TICKET_CAP_DEFAULT;
        CHECK(ok); split_checks += ok;
    }
    CHECK(split_ticket({1, 0, 512u << 20}).size() == 8);
    CHECK(TICKET_CAP_DEFAULT == 67108864);
    CHECK(split_ticket({1, 0, 100}, 30).size() == 4);

    // --- planning sanity: 64 regions x 1..8192 runs + A/A control
    double sanity_ms = 0; bool aa = true;
    for (uint32_t runs = 1; runs <= 8192; runs *= 2) {
        auto r1 = bench_plan(64, runs, 42), r2 = bench_plan(64, runs, 42);
        aa = aa && r1.checksum == r2.checksum && r1.total_runs == r2.total_runs;
        sanity_ms += r1.ms + r2.ms;
        if (bench48) printf("bench regions=64 runs=%u out_runs=%zu A=%.3fms A'=%.3fms ratio=%.3f\n", runs, r1.total_runs, r1.ms, r2.ms, r2.ms / (r1.ms > 0 ? r1.ms : 1e-9));
    }
    CHECK(aa);
    if (bench48) {
        for (uint32_t regions : {36u, 48u, 64u}) for (uint32_t runs : {1u, 64u, 1024u, 8192u}) {
            double best = 1e30; bench_result r{};
            for (int i = 0; i < 5; ++i) { r = bench_plan(regions, runs, 7); best = std::min(best, r.ms); }
            printf("bench48 regions=%u runs=%u out_runs=%zu best=%.3fms\n", regions, runs, r.total_runs, best);
        }
    }

    printf("layermajor-coalesce: checks=%d fail=%d pin_boundary_cases=%zu pin_violations=%zu memcmp_parity=%d/%d split_ok=%d/8 planning_sanity=%.1fms AA=%d\n",
           g_checks, g_fail, boundary_cases, pin_violations, parity, parity_cases, split_checks, sanity_ms, (int)aa);
    return g_fail ? 1 : 0;
}
