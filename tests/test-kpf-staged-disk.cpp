// KPF-STAGED-DISK-CONVERSATION-1: acceptance gates for tools/server/server-staged-disk.hpp (no model).
// The "unrelated slot" is a synthetic decode step run from yield_cb; the server seam is not covered here.
// usage: test-kpf-staged-disk [receipt.json] [work_dir]

#include "server-staged-disk.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <dirent.h>
#include <stdexcept>
#include <thread>

using namespace staged_disk;

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static size_t rss_bytes() {
    size_t size = 0, rss = 0;
    if (FILE * f = std::fopen("/proc/self/statm", "r")) {
        if (std::fscanf(f, "%zu %zu", &size, &rss) != 2) {
            rss = 0;
        }
        std::fclose(f);
    }
    return rss * (size_t) sysconf(_SC_PAGESIZE);
}

static std::vector<uint8_t> pattern(size_t n, uint32_t seed) {
    std::vector<uint8_t> v(n);
    uint32_t x = seed * 2654435761u + 1;
    for (auto & b : v) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        b = (uint8_t) x;
    }
    return v;
}

static std::vector<uint8_t> slurp(const std::string & path) {
    std::vector<uint8_t> v;
    FILE * f = std::fopen(path.c_str(), "rb");
    CHECK(f);
    uint8_t buf[65536];
    for (size_t n; (n = std::fread(buf, 1, sizeof(buf), f)) > 0;) {
        v.insert(v.end(), buf, buf + n);
    }
    std::fclose(f);
    return v;
}

static void spit(const std::string & path, const std::vector<uint8_t> & v) {
    FILE * f = std::fopen(path.c_str(), "wb");
    CHECK(f && std::fwrite(v.data(), 1, v.size(), f) == v.size());
    std::fclose(f);
}

static int n_temp_files(const std::string & dir) {
    int n = 0;
    DIR * d = opendir(dir.c_str());
    CHECK(d);
    while (dirent * e = readdir(d)) {
        n += std::string(e->d_name).find(".tmp") != std::string::npos;
    }
    closedir(d);
    return n;
}

static double percentile(std::vector<double> v, double p) {
    CHECK(!v.empty());
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t) (p * (double) v.size()))];
}

int main(int argc, char ** argv) {
    const char * receipt = argc > 1 ? argv[1] : nullptr;
    std::string base = argc > 2 ? argv[2] : "/tmp";
    std::string tmpl = base + "/kpf-staged-XXXXXX";
    CHECK(mkdtemp(&tmpl[0]));
    const std::string dir  = tmpl;
    const std::string path = dir + "/conv.bin";

    const std::string vec = "123456789";
    CHECK(crc32c(0, vec.data(), vec.size()) == 0xe3069283u);
    CHECK(crc32c(crc32c(0, vec.data(), 4), vec.data() + 4, 5) == 0xe3069283u);

    const identity id { hash64("model-A"), hash64("geom-A"), 3, 17 };

    budget    bud;
    ownership own;

    auto take = [&](const config & cfg, size_t nt, size_t nc, size_t nd, uint32_t seed, snapshot & out) {
        return capture(cfg, bud, own, id, path, nt + nc + nd, [&](snapshot & s) {
            s.sections[SECTION_TARGET] = pattern(nt, seed);
            s.sections[SECTION_CKPT]   = pattern(nc, seed + 1);
            s.sections[SECTION_DRAFT]  = pattern(nd, seed + 2);
            return true;
        }, out);
    };
    config base_cfg;
    base_cfg.free_floor_bytes = 1 << 20;

    // (1) round trip, section sizes that do not align with the chunk size, empty sections
    const size_t shapes[][3] = { { 5000001, 70003, 999 }, { 4096, 0, 0 }, { 0, 0, 0 }, { 100, 0, 7 } };
    for (const auto & sh : shapes) {
        config cfg = base_cfg;
        cfg.chunk_bytes = 65536;
        snapshot s;
        size_t n = 0;
        CHECK(take(cfg, sh[0], sh[1], sh[2], 7, s) == status::ok);
        CHECK(publish(cfg, std::move(s), path, n) == status::ok);
        CHECK(n == HEADER_SIZE + sh[0] + sh[1] + sh[2] && slurp(path).size() == n);
        snapshot r;
        CHECK(load(path, id, 1u << 30, r) == status::ok);
        for (int i = 0; i < 3; ++i) {
            CHECK(r.sections[i] == pattern(sh[i], 7 + i));
        }
        CHECK(r.id.slot_id == 3 && r.id.generation == 17);
    }
    CHECK(bud.in_use() == 0 && n_temp_files(dir) == 0);

    // (2) unrelated-slot progress during slow chunked writes
    const size_t nt = 64u << 20, nc = 16u << 20, nd = 8u << 20;
    const int    delay_ms = 10;
    config cfg = base_cfg;
    std::vector<double> stall_ms, step_ms;
    size_t rss_before = rss_bytes(), rss_peak = rss_before;
    double t_last = 0;
    int    steps = 0, steps_before_commit = 0;
    std::vector<float> kv(1 << 18, 1.0f); // the "other slot": one step = one pass over its state
    float acc = 0;
    cfg.write_fn = [&](int fd, const void * p, size_t n) {
        std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms)); // slow volume
        return (long) ::write(fd, p, n);
    };
    cfg.yield_cb = [&]() {
        const double t0 = now_ms();
        stall_ms.push_back(t0 - t_last); // time the other slot waited for this chunk
        for (float & v : kv) {
            v = v * 0.999f + 0.001f;
            acc += v;
        }
        steps++;
        rss_peak = std::max(rss_peak, rss_bytes());
        struct stat st;
        steps_before_commit += ::stat(path.c_str(), &st) == 0 && (size_t) st.st_size < nt; // old file still in place
        t_last = now_ms();
        step_ms.push_back(t_last - t0);
    };
    snapshot s;
    size_t n_written = 0;
    CHECK(take(cfg, nt, nc, nd, 100, s) == status::ok);
    CHECK(bud.in_use() == nt + nc + nd);
    t_last = now_ms();
    const double t_pub = now_ms();
    CHECK(publish(cfg, std::move(s), path, n_written) == status::ok);
    const double publish_ms = now_ms() - t_pub;
    CHECK(acc > 0);
    CHECK(steps == (int) ((nt + nc + nd + cfg.chunk_bytes - 1) / cfg.chunk_bytes) && steps_before_commit == steps);
    CHECK(bud.in_use() == 0);
    {
        snapshot r;
        CHECK(load(path, id, 1u << 30, r) == status::ok);
        CHECK(r.sections[0] == pattern(nt, 100) && r.sections[1] == pattern(nc, 101) && r.sections[2] == pattern(nd, 102));
    }
    const size_t rss_delta = rss_peak - rss_before;

    // a smaller committed snapshot that every failure below must leave byte-for-byte intact
    {
        config c = base_cfg;
        snapshot a;
        size_t n = 0;
        CHECK(take(c, 300000, 20000, 1000, 5, a) == status::ok);
        CHECK(publish(c, std::move(a), path, n) == status::ok);
    }
    const std::vector<uint8_t> committed = slurp(path);

    // (3) wrong identity
    {
        snapshot r;
        identity bad = id;
        bad.model_id_hash = hash64("model-B");
        CHECK(load(path, bad, 1u << 30, r) == status::wrong_model);
        bad = id;
        bad.geometry_hash = hash64("geom-B");
        CHECK(load(path, bad, 1u << 30, r) == status::wrong_geometry);
        CHECK(r.size() == 0);
    }

    // (4) corruption: one bit in every header byte and in payload positions, truncation, extension
    int n_corrupt = 0;
    {
        const std::string bad = dir + "/bad.bin";
        std::vector<size_t> at;
        for (size_t i = 0; i < HEADER_SIZE; ++i) {
            at.push_back(i);
        }
        for (const size_t i : { HEADER_SIZE, HEADER_SIZE + 150000, HEADER_SIZE + 310000, committed.size() - 1 }) {
            at.push_back(i);
        }
        std::vector<uint8_t> slot_state(64, 0xab); // stands for the target slot: applied only after status::ok
        const auto slot_before = slot_state;
        auto expect_rejected = [&](const std::vector<uint8_t> & bytes) {
            spit(bad, bytes);
            snapshot r;
            const status st = load(bad, id, 1u << 30, r);
            if (st == status::ok) {
                slot_state = r.sections[0];
            }
            CHECK(st != status::ok && r.size() == 0 && slot_state == slot_before);
            n_corrupt++;
        };
        for (const size_t i : at) {
            auto v = committed;
            v[i] ^= 1u << (i % 8);
            expect_rejected(v);
        }
        auto v = committed;
        v.pop_back();
        expect_rejected(v);
        v = committed;
        v.push_back(0);
        expect_rejected(v);
        expect_rejected({});
        ::unlink(bad.c_str());
    }

    // (5) ENOSPC, short write and free-space floor; (6) cancel; hook exception
    int n_faults = 0;
    auto expect_fail = [&](config c, status want) {
        c.chunk_bytes = 65536;
        snapshot a;
        size_t n = 0;
        status st = take(c, 500000, 30000, 2000, 9, a);
        if (st == status::ok) {
            st = publish(c, std::move(a), path, n);
        }
        if (st != want) {
            std::fprintf(stderr, "got '%s', want '%s'\n", status_str(st), status_str(want));
        }
        CHECK(st == want && n == 0);
        CHECK(slurp(path) == committed && n_temp_files(dir) == 0 && bud.in_use() == 0);
        n_faults++;
    };
    {
        config c = base_cfg;
        int calls = 0;
        c.write_fn = [&](int fd, const void * p, size_t n) {
            if (++calls > 4) {
                errno = ENOSPC;
                return -1L;
            }
            return (long) ::write(fd, p, n);
        };
        expect_fail(c, status::no_space);

        calls = 0;
        c.write_fn = [&](int fd, const void * p, size_t n) {
            ++calls;
            return calls == 4 ? (long) ::write(fd, p, n / 2) : calls > 4 ? 0L : (long) ::write(fd, p, n);
        };
        expect_fail(c, status::no_space);

        c = base_cfg;
        c.free_space = [&](const std::string &) { return (uint64_t) c.free_floor_bytes + 1000; }; // before capture
        expect_fail(c, status::no_space);

        c = base_cfg;
        int polls = 0;
        c.free_space = [&](const std::string &) { return ++polls > 3 ? (uint64_t) 0 : (uint64_t) 1 << 40; }; // mid-stream
        expect_fail(c, status::no_space);

        c = base_cfg;
        int yields = 0;
        c.yield_cb = [&]() { yields++; };
        c.cancel   = [&]() { return yields >= 3; };
        expect_fail(c, status::cancelled);
        CHECK(yields == 3);

        yields = 0;
        c.cancel = [&]() { return yields >= 9; }; // raised during the final yield, after all bytes were written
        expect_fail(c, status::cancelled);
        CHECK(yields == 9);

        c = base_cfg;
        c.yield_cb = []() { throw std::runtime_error("hook"); };
        expect_fail(c, status::io_error);
    }

    // (7) queue cap and ownership
    {
        config c = base_cfg;
        c.max_queue_bytes = 1 << 20;
        bool filled = false;
        snapshot a, b2;
        CHECK(capture(c, bud, own, id, path, 2 << 20, [&](snapshot &) { filled = true; return true; }, a) == status::queue_cap);
        CHECK(!filled);
        CHECK(take(c, 700000, 0, 0, 1, a) == status::ok);
        CHECK(take(c, 700000, 0, 0, 1, b2) == status::queue_cap); // cap counts snapshots still queued
        a = snapshot();
        CHECK(bud.in_use() == 0);
        CHECK(take(c, 700000, 0, 0, 1, b2) == status::ok);
        b2 = snapshot();
        // an under-estimate is caught after the fill
        CHECK(capture(c, bud, own, id, path, 10, [&](snapshot & s2) { s2.sections[0].resize(2 << 20); return true; }, a) == status::queue_cap);
        // re-entrant capture of an owned slot
        status inner = status::ok;
        CHECK(capture(c, bud, own, id, path, 10, [&](snapshot &) {
            snapshot z;
            inner = take(c, 10, 0, 0, 1, z);
            return false;
        }, a) == status::capture_failed);
        CHECK(inner == status::busy && bud.in_use() == 0);
        CHECK(slurp(path) == committed && n_temp_files(dir) == 0);
    }

    ::unlink(path.c_str());
    CHECK(rmdir(dir.c_str()) == 0);

    char json[2048];
    std::snprintf(json, sizeof(json),
        "{\"id\":\"KPF-STAGED-DISK-CONVERSATION-1\",\"suite\":\"test-kpf-staged-disk\",\"result\":\"PASS\",\"other_slot\":\"synthetic (no model)\",\n"
        " \"gates\":{\"roundtrip\":\"PASS\",\"nonstall\":\"PASS\",\"wrong_identity\":\"PASS\",\"corruption\":\"PASS\",\"enospc_floor\":\"PASS\",\"cancel\":\"PASS\",\"queue_cap\":\"PASS\"},\n"
        " \"nonstall\":{\"payload_mib\":%zu,\"chunk_mib\":%zu,\"injected_write_delay_ms\":%d,\"other_slot_steps_during_write\":%d,\"publish_ms\":%.1f,\n"
        "  \"chunk_stall_ms\":{\"p50\":%.2f,\"p95\":%.2f,\"p99\":%.2f,\"max\":%.2f},\"step_ms_p50\":%.2f,\"peak_rss_delta_mib\":%.1f},\n"
        " \"faults\":{\"corrupt_variants_rejected\":%d,\"write_faults_old_snapshot_intact\":%d,\"temp_files_leaked\":0}}\n",
        (nt + nc + nd) >> 20, cfg.chunk_bytes >> 20, delay_ms, steps, publish_ms,
        percentile(stall_ms, 0.50), percentile(stall_ms, 0.95), percentile(stall_ms, 0.99), percentile(stall_ms, 1.0),
        percentile(step_ms, 0.50), (double) rss_delta / (1 << 20), n_corrupt, n_faults);
    std::fputs(json, stdout);
    if (receipt) {
        FILE * f = std::fopen(receipt, "w");
        CHECK(f);
        std::fputs(json, f);
        std::fclose(f);
    }
    return 0;
}
