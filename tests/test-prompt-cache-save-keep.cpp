// KV-PROMPTCACHE-SAVE-AND-KEEP-RESTORE-1 (PR #35898 save + PR #34873 keep-restore) offline test of the REAL
// server_prompt_cache: protected restore entry survives the outgoing save, framed disk spill + disk->RAM reload with
// fail-closed validation, and the single-protected-entry tight-cap direct-to-disk spill. No model, CPU only.
#undef NDEBUG
#include "server-task.h"

#include "common.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

static int n_check = 0;
static int n_fail  = 0;
#define CHECK(c) do { n_check++; if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); n_fail++; } } while (0)

static llama_tokens make_toks(int base, int n) {
    llama_tokens t(n);
    for (int i = 0; i < n; i++) { t[i] = base + i; }
    return t;
}

static server_prompt make_prompt(int base, int n) {
    server_prompt p;
    p.tokens = server_tokens(make_toks(base, n), false);
    return p;
}

static void fill(common_state_data & d, size_t n, uint8_t v) {
    uint8_t * p = d.resize_for_overwrite(n);
    for (size_t i = 0; i < n; i++) { p[i] = (uint8_t) (v + i * 31); }
}

static bool same(const common_state_data & d, size_t n, uint8_t v) {
    if (d.size() != n) { return false; }
    for (size_t i = 0; i < n; i++) { if (d[i] != (uint8_t) (v + i * 31)) { return false; } }
    return true;
}

// alloc() + fill, as server_slot::prompt_save does; returns false when not stored in RAM
static bool save_ram(server_prompt_cache & c, const server_prompt & p, size_t tgt, size_t dft, uint8_t v, const server_prompt_cache_state * protect) {
    auto * s = c.alloc(p, tgt, dft, protect);
    if (!s) { return false; }
    fill(s->data.main, tgt, v);
    fill(s->data.drft, dft, (uint8_t) (v + 1));
    return true;
}

struct restored {
    common_state_data tgt, dft;
    int n_calls = 0;
};

static void hook(server_prompt_cache & c, restored & r) {
    c.restore_hook = [&r](bool is_dft, const common_state_data & d) {
        (is_dft ? r.dft : r.tgt) = d; r.n_calls++;
        return d.size();
    };
}

static std::string make_dir() {
    char tmpl[] = "/tmp/kvpc-test-XXXXXX";
    const char * d = mkdtemp(tmpl);
    return d ? std::string(d) + "/" : std::string();
}

static bool has_state(const server_prompt_cache & c, const server_prompt & p) {
    for (const auto & s : c.states) {
        if (s.prompt.tokens.get_common_prefix(p.tokens) == p.tokens.size() && s.prompt.tokens.size() == p.tokens.size()) { return true; }
    }
    return false;
}

static server_tokens req(int base, int n, int extra) {
    return server_tokens(make_toks(base, n + extra), false);
}

static void test_prompt_cache_save_keeps_the_state_to_restore() {
    server_prompt_cache c(0, 0);
    c.limit_size = 1000;

    server_prompt A = make_prompt(1000, 100), B = make_prompt(2000, 100), O = make_prompt(3000, 100);
    CHECK(save_ram(c, A, 200, 100, 1, nullptr));   // 300
    CHECK(save_ram(c, B, 200, 100, 2, nullptr));   // 600

    server_prompt slot; // empty slot: the request matching A selects A to restore
    const auto toks = req(1000, 100, 10);
    const auto * keep = c.find_restore(slot, toks);
    CHECK(keep != nullptr && has_state(c, A));

    // outgoing 500 -> 1100 > 1000: the oldest UNPROTECTED entry (B) goes, A (the oldest overall) stays
    CHECK(save_ram(c, O, 300, 200, 3, keep));
    CHECK(has_state(c, A));
    CHECK(!has_state(c, B));
    CHECK(has_state(c, O));
    CHECK(c.size() <= c.limit_size);

    // tight: only protected A left (300) + outgoing 800 > 1000, no disk dir -> skip cleanly
    server_prompt_cache c2(0, 0);
    c2.limit_size = 1000;
    CHECK(save_ram(c2, A, 200, 100, 1, nullptr));
    const auto * keep2 = c2.find_restore(slot, toks);
    CHECK(keep2 != nullptr);
    CHECK(!save_ram(c2, O, 500, 300, 3, keep2));
    CHECK(!c2.spill_requested);
    CHECK(has_state(c2, A) && c2.states.size() == 1);
    CHECK(c2.size() == 300 && c2.size() <= c2.limit_size);
}

static void test_disk_spill_roundtrip_and_fail_closed() {
    const std::string dir = make_dir();
    CHECK(!dir.empty());

    server_prompt_cache c(0, 0);
    c.limit_size = 1000;
    c.disk_dir   = dir;
    restored r;
    hook(c, r);

    server_prompt A = make_prompt(1000, 100), B = make_prompt(2000, 80), D = make_prompt(4000, 60);
    CHECK(save_ram(c, A, 300, 100, 10, nullptr));  // 400
    CHECK(save_ram(c, B, 300, 100, 20, nullptr));  // 800
    CHECK(save_ram(c, D, 300, 100, 40, nullptr));  // needs room: A evicted -> spilled
    CHECK(c.disk.size() == 1 && c.size() <= c.limit_size);
    CHECK(!has_state(c, A));
    CHECK(c.disk_size() == 400);
    CHECK(c.best_lcp(server_prompt(), req(1000, 100, 5)) == 100); // sees the disk entry

    // disk -> RAM restore of A: exact bytes, RAM stays within the limit, B (oldest unprotected) is spilled, D is kept
    server_prompt slot;
    const auto * keep = c.find_restore(slot, req(4000, 60, 5));
    CHECK(keep != nullptr);
    CHECK(c.load(slot, req(1000, 100, 5), nullptr, nullptr, 0, keep));
    CHECK(r.n_calls == 2 && same(r.tgt, 300, 10) && same(r.dft, 100, 11));
    CHECK(slot.tokens.size() == 100 && slot.tokens.get_common_prefix(A.tokens) == 100);
    CHECK(c.size() <= c.limit_size);
    CHECK(has_state(c, D));
    CHECK(c.disk.size() == 1); // B now on disk, A's file consumed

    // fail-closed 1: truncated file
    {
        const std::string path = c.disk.front().path;
        std::ofstream(path, std::ios::binary | std::ios::trunc).write("KVPCSPL1", 8);
        server_prompt s2;
        r.n_calls = 0;
        CHECK(c.load(s2, req(2000, 80, 5), nullptr, nullptr, 0));
        CHECK(r.n_calls == 0 && s2.tokens.size() == 0);
        CHECK(c.disk.empty());
        CHECK(access(path.c_str(), F_OK) != 0);
        CHECK(c.size() <= c.limit_size);
    }
    // fail-closed 2: missing file, and 3: bad magic
    {
        server_prompt_cache c3(0, 0);
        c3.limit_size = 1000;
        c3.disk_dir   = dir;
        restored r3;
        hook(c3, r3);
        CHECK(c3.spill_state(B, [&]{ common_state_data d; fill(d, 300, 5); return d; }(), [&]{ common_state_data d; fill(d, 100, 6); return d; }()));
        CHECK(c3.spill_state(A, [&]{ common_state_data d; fill(d, 300, 7); return d; }(), common_state_data()));
        CHECK(c3.disk.size() == 2);
        std::remove(c3.disk.front().path.c_str());
        { // flip the magic of the second
            std::fstream f(c3.disk.back().path, std::ios::in | std::ios::out | std::ios::binary);
            f.write("XXXXXXXX", 8);
        }
        server_prompt s3;
        CHECK(c3.load(s3, req(2000, 80, 5), nullptr, nullptr, 0));
        CHECK(c3.load(s3, req(1000, 100, 5), nullptr, nullptr, 0));
        CHECK(r3.n_calls == 0 && s3.tokens.size() == 0 && c3.disk.empty() && c3.states.empty());
    }
    // good file with an empty draft state restores target only
    {
        server_prompt_cache c4(0, 0);
        c4.limit_size = 1000;
        c4.disk_dir   = dir;
        restored r4;
        hook(c4, r4);
        common_state_data t; fill(t, 300, 9);
        CHECK(c4.spill_state(A, t, common_state_data()));
        server_prompt s4;
        CHECK(c4.load(s4, req(1000, 100, 5), nullptr, nullptr, 0));
        CHECK(r4.n_calls == 1 && same(r4.tgt, 300, 9) && c4.disk.empty());
    }
}

static void test_single_protected_entry_tight_cap_spills_to_disk() {
    const std::string dir = make_dir();
    server_prompt_cache c(0, 0);
    c.limit_size = 1000;
    c.disk_dir   = dir;
    restored r;
    hook(c, r);

    server_prompt A = make_prompt(1000, 100), O = make_prompt(3000, 100);
    CHECK(save_ram(c, A, 400, 200, 1, nullptr)); // 600

    server_prompt slot;
    const auto * keep = c.find_restore(slot, req(1000, 100, 5));
    CHECK(keep != nullptr);

    // outgoing 600: only protected A left -> request direct spill, RAM untouched
    CHECK(!save_ram(c, O, 400, 200, 3, keep));
    CHECK(c.spill_requested);
    common_state_data t, d;
    fill(t, 400, 3); fill(d, 200, 4);
    CHECK(c.spill_state(O, t, d));
    CHECK(c.size() == 600 && c.size() <= c.limit_size);
    CHECK(has_state(c, A) && c.states.size() == 1);
    CHECK(c.disk.size() == 1 && c.disk_size() == 600);

    // while A is protected the spilled O cannot be reloaded (would need to evict A) - fail closed, nothing lost
    server_prompt s0;
    CHECK(!c.load(s0, req(3000, 100, 5), nullptr, nullptr, 0, keep));
    CHECK(has_state(c, A) && c.disk.size() == 1);

    // later, unprotected: O reloads exactly, A is spilled instead
    server_prompt s1;
    CHECK(c.load(s1, req(3000, 100, 5), nullptr, nullptr, 0));
    CHECK(same(r.tgt, 400, 3) && same(r.dft, 200, 4));
    CHECK(s1.tokens.get_common_prefix(O.tokens) == 100);
    CHECK(c.size() <= c.limit_size && c.states.empty());
    CHECK(c.disk.size() == 1 && c.disk.front().tokens.get_common_prefix(A.tokens) == 100);
}

int main() {
    test_prompt_cache_save_keeps_the_state_to_restore();
    test_disk_spill_roundtrip_and_fail_closed();
    test_single_protected_entry_tight_cap_spills_to_disk();
    fprintf(stderr, "test-prompt-cache-save-keep: %d checks, %d failed\n", n_check, n_fail);
    return n_fail == 0 ? 0 : 1;
}
