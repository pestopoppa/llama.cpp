// KV-PROMPTCACHE-SAVE-AND-KEEP-RESTORE-1 (PR #35898 save + PR #34873 keep-restore) offline test of the REAL
// server_prompt_cache: protected restore entry survives the outgoing save, framed disk spill + disk->RAM reload with
// fail-closed validation, and the single-protected-entry tight-cap direct-to-disk spill. No model, CPU only.
#undef NDEBUG
#include "server-task.h"

#include "common.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <sys/stat.h>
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
    CHECK(c.disk_size() == std::filesystem::file_size(c.disk.front().path));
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
    CHECK(c.disk.size() == 1 && c.disk_size() == std::filesystem::file_size(c.disk.front().path));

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

static server_prompt make_prompt_ckpts(int base, int n) {
    server_prompt p = make_prompt(base, n);
    for (int i = 0; i < 3; i++) {
        common_prompt_checkpoint ck;
        ck.n_tokens = 10 * (i + 1);
        ck.id_task  = 7 + i;
        ck.pos_min  = i;
        ck.pos_max  = 10 * (i + 1) - 1;
        ck.pinned   = i == 1;
        ck.snapslot = i == 2;
        fill(ck.data_tgt, 50 + i * 10, (uint8_t) (100 + i));
        if (i != 1) { fill(ck.data_dft, 20 + i, (uint8_t) (60 + i)); }
        if (i == 2) { ck.data_spec = {1, 2, 3, 4, 5}; }
        p.checkpoints.push_back(std::move(ck));
    }
    return p;
}

static void test_checkpoints_survive_spill_and_corruption_is_rejected() {
    const std::string dir = make_dir();
    CHECK(!dir.empty());
    server_prompt A = make_prompt_ckpts(1000, 100);
    common_state_data t, d;
    fill(t, 300, 10); fill(d, 100, 11);

    {   // (a) exact round trip
        server_prompt_cache c(0, 0);
        c.limit_size = 100000;
        c.disk_dir   = dir;
        restored r;
        hook(c, r);
        CHECK(c.spill_state(A, t, d));
        CHECK(c.disk.size() == 1);
        const size_t ram = 400 + 50 + 60 + 70 + 20 + 22 + 5;
        CHECK(c.disk.front().size_ckpt > ram - 400);
        CHECK(c.disk_size() == std::filesystem::file_size(c.disk.front().path));
        server_prompt slot;
        CHECK(c.load(slot, req(1000, 100, 5), nullptr, nullptr, 0));
        CHECK(r.n_calls == 2 && same(r.tgt, 300, 10) && same(r.dft, 100, 11));
        CHECK(c.disk.empty());
        CHECK(c.states.empty());
        // the restored slot prompt is 100% faithful to the original
        const auto & got = slot.checkpoints;
        CHECK(got.size() == 3);
        auto a = A.checkpoints.begin(); auto b = got.begin();
        for (; a != A.checkpoints.end() && b != got.end(); ++a, ++b) {
            CHECK(a->n_tokens == b->n_tokens && a->id_task == b->id_task);
            CHECK(a->pos_min == b->pos_min && a->pos_max == b->pos_max);
            CHECK(a->pinned == b->pinned && a->snapslot == b->snapslot);
            CHECK(a->data_tgt.size() == b->data_tgt.size() && memcmp(a->data_tgt.data(), b->data_tgt.data(), a->data_tgt.size()) == 0);
            CHECK(a->data_dft.size() == b->data_dft.size() && (a->data_dft.size() == 0 || memcmp(a->data_dft.data(), b->data_dft.data(), a->data_dft.size()) == 0));
            CHECK(a->data_spec == b->data_spec);
        }
        size_t ck_bytes = 0;
        for (const auto & ck : got) {
            ck_bytes += ck.data_tgt.size() + ck.data_dft.size() + ck.data_spec.size();
        }
        CHECK(ck_bytes == 50 + 60 + 70 + 20 + 22 + 5);
    }

    // (b) truncated and corrupt checkpoint payloads are dropped cleanly
    for (int mode = 0; mode < 3; mode++) {
        server_prompt_cache c(0, 0);
        c.limit_size = 100000;
        c.disk_dir   = dir;
        restored r;
        hook(c, r);
        CHECK(c.spill_state(A, t, d));
        const std::string path = c.disk.front().path;
        if (mode == 0) {         // truncate inside the checkpoint region
            std::ifstream in(path, std::ios::binary);
            std::string all((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            in.close();
            all.resize(all.size() - 40);
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            out.write(all.data(), all.size());
        } else if (mode == 1) {  // corrupt the first checkpoint's payload size to a huge value
            std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
            f.seekp(8 + 5 * 8 + 4 + 400 + 8 + 3 * 4 + 2);
            const uint64_t huge = ~0ull;
            f.write((const char *) &huge, 8);
        } else {                 // corrupt the checkpoint count
            std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
            f.seekp(8 + 4 * 8);
            const uint64_t huge = 1ull << 60;
            f.write((const char *) &huge, 8);
        }
        server_prompt s;
        CHECK(c.load(s, req(1000, 100, 5), nullptr, nullptr, 0));
        CHECK(r.n_calls == 0 && s.tokens.size() == 0 && c.disk.empty() && c.states.empty());
    }
}

static void test_disk_spill_negative_paths() {
    namespace fs = std::filesystem;
    const auto dir = make_dir();
    const auto outside = make_dir();
    CHECK(!dir.empty() && !outside.empty());
    if (dir.empty() || outside.empty()) {
        return;
    }

    constexpr size_t header_size = 8 + 5 * sizeof(uint64_t) + sizeof(int32_t);
    const auto prompt = make_prompt_ckpts(1000, 100);
    const auto retained = make_prompt(2000, 10);
    common_state_data tgt, dft;
    fill(tgt, 300, 10);
    fill(dft, 100, 11);

    for (const std::string name : {"short header", "short payload", "short EOF", "trailing byte",
            "bad magic", "bad token count", "bad target length", "bad checkpoint count", "bad last user end",
            "bad EOF", "symlink", "outside symlink", "FIFO"}) {
        fprintf(stderr, "Case: %s\n", name.c_str());
        server_prompt_cache cache(0, 0);
        cache.disk_dir = dir;
        if (!save_ram(cache, retained, 32, 16, 20, nullptr) || !cache.spill_state(prompt, tgt, dft)) {
            CHECK(false);
            break;
        }
        const auto & indexed = cache.disk.front();
        server_prompt_disk_entry entry = {indexed.tokens.clone(), indexed.last_user_end, indexed.size_tgt,
                                          indexed.size_dft, indexed.size_ckpt, indexed.path, indexed.last_used};
        const fs::path path = entry.path;
        const fs::path link_target = fs::path(name == "outside symlink" ? outside : dir) / "valid.kvpc";
        const bool link = name == "symlink" || name == "outside symlink";
        if (link) {
            fs::rename(path, link_target);
            fs::create_symlink(link_target, path);
        } else if (name == "FIFO") {
            fs::remove(path);
            if (mkfifo(path.c_str(), 0600) != 0) {
                CHECK(false);
                break;
            }
        } else {
            std::vector<char> data;
            {
                std::ifstream in(path, std::ios::binary);
                data.assign(std::istreambuf_iterator<char>(in), {});
            }
            if (data.size() != entry.file_bytes()) {
                CHECK(false);
                break;
            }
            if (name == "short header") {
                data.resize(header_size - 1);
            } else if (name == "short payload") {
                data.resize(header_size + tgt.size() / 2);
            } else if (name == "short EOF") {
                data.pop_back();
            } else if (name == "trailing byte") {
                data.push_back('x');
            } else if (name == "bad magic") {
                data.front() ^= 1;
            } else if (name == "bad token count") {
                data[8] ^= 1;
            } else if (name == "bad target length") {
                data[8 + sizeof(uint64_t)] ^= 1;
            } else if (name == "bad checkpoint count") {
                memset(data.data() + 8 + 4 * sizeof(uint64_t), 0xff, sizeof(uint64_t));
            } else if (name == "bad last user end") {
                data[header_size - 1] ^= 1;
            } else if (name == "bad EOF") {
                data.back() ^= 1;
            }
            CHECK(std::ofstream(path, std::ios::binary).write(data.data(), data.size()).good());
        }

        common_state_data read_tgt, read_dft;
        fill(read_tgt, 11, 80);
        fill(read_dft, 12, 81);
        auto read_ckpts = retained.checkpoints;
        read_ckpts.emplace_back().n_tokens = 123;
        CHECK(!server_prompt_cache::read_spill(entry, read_tgt, read_dft, &read_ckpts));
        CHECK((read_tgt.size() == 0 && read_dft.size() == 0 && read_ckpts.empty()) ||
              (same(read_tgt, 11, 80) && same(read_dft, 12, 81) &&
               read_ckpts.size() == 1 && read_ckpts.front().n_tokens == 123));

        restored r;
        hook(cache, r);
        auto slot = make_prompt(3000, 8);
        slot.checkpoints.emplace_back().n_tokens = 42;
        // load() drops a rejected disk entry and falls back to a cache miss.
        CHECK(cache.load(slot, req(1000, 100, 5), nullptr, nullptr, 0));
        CHECK(r.n_calls == 0 && slot.tokens.get_common_prefix(make_prompt(3000, 8).tokens) == 8 &&
              slot.tokens.size() == 8 && slot.checkpoints.size() == 1 && slot.checkpoints.front().n_tokens == 42);
        CHECK(cache.disk.empty() && !fs::exists(fs::symlink_status(path)));
        CHECK(cache.states.size() == 1 && has_state(cache, retained) &&
              same(cache.states.front().data.main, 32, 20) && same(cache.states.front().data.drft, 16, 21));

        if (link) {
            entry.path = link_target.string();
            CHECK(server_prompt_cache::read_spill(entry, read_tgt, read_dft, &read_ckpts));
            CHECK(same(read_tgt, 300, 10) && same(read_dft, 100, 11) && read_ckpts.size() == 3);
            fs::remove(link_target);
        }
    }
    fs::remove_all(dir);
    fs::remove_all(outside);
}

static void test_disk_spill_cap() {
    namespace fs = std::filesystem;
    server_prompt_cache c(0, 0);
    c.disk_dir = make_dir();
    CHECK(!c.disk_dir.empty());
    if (c.disk_dir.empty()) {
        return;
    }
    CHECK(c.limit_disk_size == std::min<uint64_t>(16ULL * 1024 * 1024 * 1024, SIZE_MAX - 1));

    common_state_data t;
    fill(t, 400, 1);
    const bool saved = c.spill_state(make_prompt(1000, 20), t, {});
    CHECK(saved);
    if (!saved) {
        fs::remove_all(c.disk_dir);
        return;
    }
    CHECK(c.disk.size() == 1);
    const auto oldest = c.disk.front().path;
    c.limit_disk_size = 2 * fs::file_size(oldest);
    CHECK(c.spill_state(make_prompt(2000, 20), t, {}));
    const auto second = c.disk.back().path;
    CHECK(c.disk_size() == c.limit_disk_size && fs::exists(oldest));
    CHECK(c.spill_state(make_prompt(3000, 20), t, {}));
    CHECK(!fs::exists(oldest) && fs::exists(second));
    CHECK(c.disk.size() == 2);

    fill(t, c.limit_disk_size, 1);
    CHECK(!c.spill_state(make_prompt(4000, 20), t, {}));
    CHECK(fs::exists(second));

    size_t files = 0;
    uintmax_t bytes = 0;
    for (const auto & file : fs::directory_iterator(c.disk_dir)) {
        ++files;
        bytes += file.file_size();
        CHECK(file.path().extension() == ".kvpc");
    }
    CHECK(files == 2 && bytes == c.disk_size() && bytes <= c.limit_disk_size);
    fs::remove_all(c.disk_dir);
}

static void test_disk_spill_disabled() {
    namespace fs = std::filesystem;
    server_prompt_cache c(0, 0);
    c.limit_size = 1000;
    c.limit_disk_size = 0;
    c.disk_dir = make_dir();
    CHECK(!c.disk_dir.empty());
    if (c.disk_dir.empty()) {
        return;
    }

    const auto a = make_prompt(1000, 20);
    const auto b = make_prompt(2000, 20);
    common_state_data t;
    fill(t, 600, 1);
    CHECK(!c.spill_state(a, t, {}));
    CHECK(save_ram(c, a, 600, 0, 1, nullptr));
    const auto * keep = c.find_restore(server_prompt(), req(1000, 20, 1));
    CHECK(keep != nullptr);
    CHECK(!save_ram(c, b, 600, 0, 1, keep));
    CHECK(!c.spill_requested && has_state(c, a));
    CHECK(save_ram(c, b, 600, 0, 1, nullptr));
    CHECK(!has_state(c, a) && c.disk.empty() && fs::is_empty(c.disk_dir));
    fs::remove_all(c.disk_dir);
}

static void test_disk_spill_unlimited() {
    namespace fs = std::filesystem;
    server_prompt_cache c(0, 0);
    c.limit_disk_size = SIZE_MAX;
    c.disk_dir = make_dir();
    CHECK(!c.disk_dir.empty());
    if (c.disk_dir.empty()) {
        return;
    }

    common_state_data t;
    fill(t, 400, 1);
    for (int i = 0; i < 3; ++i) {
        CHECK(c.spill_state(make_prompt(1000 * (i + 1), 20), t, {}));
    }
    CHECK(c.disk.size() == 3);
    for (const auto & entry : c.disk) {
        CHECK(fs::exists(entry.path));
    }
    fs::remove_all(c.disk_dir);
}

static void test_cleanup_orphan_spills() {
    namespace fs = std::filesystem;
    const fs::path dir = make_dir();
    CHECK(!dir.empty());
    if (dir.empty()) {
        return;
    }

    const char * stale[] = {"promptcache-spill-stale.kvpc", "promptcache-spill-stale.kvpc.tmp"};
    const char * keep[] = {"slot0.bin", "other.kvpc", "promptcache-spill-slot.bin", "promptcache-spill-keep.kvpc.bak",
                          "promptcache-spill-dir.kvpc/promptcache-spill-nested.kvpc"};
    fs::create_directory(dir / "promptcache-spill-dir.kvpc");
    for (const auto * name : stale) {
        CHECK(std::ofstream(dir / name).put('x').good());
    }
    for (const auto * name : keep) {
        CHECK(std::ofstream(dir / name).put('x').good());
    }
    const auto link = dir / "promptcache-spill-link.kvpc";
    fs::create_symlink("slot0.bin", link);

    CHECK(server_prompt_cache::cleanup_orphan_spills(dir.string()));
    for (const auto * name : stale) {
        CHECK(!fs::exists(dir / name));
    }
    for (const auto * name : keep) {
        CHECK(std::ifstream(dir / name).get() == 'x');
    }
    CHECK(fs::is_symlink(link));
    fs::remove_all(dir);
}

int main() {
    test_prompt_cache_save_keeps_the_state_to_restore();
    test_disk_spill_roundtrip_and_fail_closed();
    test_single_protected_entry_tight_cap_spills_to_disk();
    test_checkpoints_survive_spill_and_corruption_is_rejected();
    test_disk_spill_negative_paths();
    test_disk_spill_cap();
    test_disk_spill_disabled();
    test_disk_spill_unlimited();
    test_cleanup_orphan_spills();
    fprintf(stderr, "test-prompt-cache-save-keep: %d checks, %d failed\n", n_check, n_fail);
    return n_fail == 0 ? 0 : 1;
}
