// [KPF-CKPT-THINNING-25592] deterministic tests for the server checkpoint policy (tools/server/server-ckpt-policy.h),
// the exact functions server-context.cpp calls in create_checkpoint() and in the prompt-cache restore path:
//   #28302 unpinned same-n_tokens supersede + KPF-15 pinned identity
//   #36375 forward min-step thinning (current task, pinned, PFXC-A2 anchor, KPF-64 snapslot, recent window)
//   #25592 exact-position hybrid/recurrent restore selection + invalidation (no #24797 trimming)
// No model needed.

#include "server-ckpt-policy.h"
#include "../common/checkpoint-policy.h"
#include "../common/common.h"
#include "../src/llama-memory-hybrid-idx.h"
#include "../src/llama-memory-recurrent.h"
#include "../src/llama-model.h"
#include "../src/llama-io.h"
#include <cstring>
#include <stdexcept>

#include <cstdio>
#include <list>
#include <vector>

static int n_check = 0;
static int n_fail  = 0;
#define CHECK(c) do { n_check++; if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); n_fail++; } } while (0)

using metas_t = std::vector<server_ckpt_meta>;

// text prompt checkpoint: n_tokens tokens, exact state at pos n_tokens-1
static server_ckpt_meta mk(int64_t n, int task, bool pinned = false, bool snap = false) {
    server_ckpt_meta m;
    m.n_tokens = n;
    m.pos_min  = (int32_t) n - 1;
    m.pos_max  = (int32_t) n - 1;
    m.id_task  = task;
    m.pinned   = pinned;
    m.snapslot = snap;
    return m;
}

static bool has(const metas_t & v, int64_t n) {
    for (const auto & m : v) {
        if (m.n_tokens == n) {
            return true;
        }
    }
    return false;
}

static const server_ckpt_meta * find(const metas_t & v, int64_t n) {
    for (const auto & m : v) {
        if (m.n_tokens == n) {
            return &m;
        }
    }
    return nullptr;
}

// what create_checkpoint() does with the plan (the server applies the erase list to a std::list)
static server_ckpt_plan create(metas_t & v, int64_t n, int task, int64_t min_step, int32_t n_max, bool pinned = false, bool snap = false) {
    server_ckpt_new nw;
    nw.n_tokens = n;
    nw.pos_max  = (int32_t) n - 1;
    nw.id_task  = task;
    nw.pinned   = pinned;
    const auto plan = server_ckpt_plan_create(v, nw, min_step, n_max);
    if (plan.action == SERVER_CKPT_PIN_EXISTS) {
        v[plan.existing].pinned = true;
    } else if (plan.action == SERVER_CKPT_INSERT) {
        std::list<server_ckpt_meta> l(v.begin(), v.end());
        server_ckpt_apply_erase(l, plan.erase);
        server_ckpt_apply_erase(v, plan.erase);
        CHECK(l.size() == v.size());
        v.insert(plan.insert_front ? v.begin() : v.end(), mk(n, task, pinned, snap));
    }
    return plan;
}

// the restore path of server-context.cpp (text prompt: pos == token index, n_swa = 0)
struct reuse_res {
    int     i_ckpt   = -1;
    bool    searched = false;
    int64_t n_past   = 0;  // after [TAG_PROMPT_LOGITS]
    int32_t pos_next = 0;
    int32_t restored_pos_max = -1;
};

static reuse_res reuse(metas_t & v, bool exact, int64_t n_common, int64_t n_task, int32_t live_pos_min, int32_t n_swa = 0) {
    reuse_res r;
    int64_t n_past   = n_common;
    int32_t pos_next = (int32_t) n_past;
    const bool has_new_tokens = n_past < n_task;
    const int32_t thold = pos_next - n_swa - (has_new_tokens ? 0 : 1) < 0 ? 0 : pos_next - n_swa - (has_new_tokens ? 0 : 1);
    if (n_past > 0) {
        if (server_ckpt_need_restore(exact, live_pos_min, pos_next, has_new_tokens, thold)) {
            r.searched = true;
            r.i_ckpt = server_ckpt_select(v, exact, n_past, pos_next, has_new_tokens, thold);
            if (r.i_ckpt >= 0) {
                const auto & c = v[r.i_ckpt];
                r.restored_pos_max = c.pos_max;
                pos_next = server_ckpt_restore_pos_next(c, exact, pos_next);
                n_past   = server_ckpt_restore_n_past(c, pos_next); // size_up_to_pos(p) == p for text
            } else {
                pos_next = 0;
                n_past   = 0;
            }
        }
    }
    metas_t kept;
    for (const auto & c : v) {
        if (!server_ckpt_invalidated(c, exact, n_past, pos_next)) {
            kept.push_back(c);
        }
    }
    v = kept;
    if (n_past == n_task && n_past > 0) {
        n_past--;
    }
    r.n_past   = n_past;
    r.pos_next = pos_next;
    return r;
}

// the hybrid invariant: a restored state is never later than the position it stands for
static void check_exact_invariant(const reuse_res & r, int64_t n_common) {
    if (r.i_ckpt >= 0) {
        CHECK(r.restored_pos_max < n_common);
        CHECK(r.pos_next == r.restored_pos_max + 1);
        CHECK(r.n_past == r.restored_pos_max + 1 || r.n_past == r.restored_pos_max);
    }
}

static void test_identical() {
    // a) identical prompt: N = 1000, checkpoints at 500, 996 (KPF-64 n-4) and 999 (end-1)
    {
        metas_t v = { mk(500, 1), mk(996, 1, false, true), mk(999, 1) };
        auto r = reuse(v, true, 1000, 1000, 999);
        CHECK(r.searched);
        CHECK(r.i_ckpt == 2);
        CHECK(r.n_past == 999); // exactly one token (the tail) re-processed
        CHECK(v.size() == 3);
        check_exact_invariant(r, 1000);
    }
    // the end checkpoint (n == N) cannot be used: it already holds the last token [TAG_PROMPT_LOGITS]
    {
        metas_t v = { mk(500, 1), mk(996, 1, false, true), mk(1000, 1, true) };
        auto r = reuse(v, true, 1000, 1000, 999);
        CHECK(r.i_ckpt == 1);
        CHECK(r.n_past == 996); // n-4 tail
        CHECK(!has(v, 1000));   // beyond the restored position 996 (same as the legacy pos_max > pos_next rule)
        check_exact_invariant(r, 999);
    }
}

static void test_extended() {
    // b) extended: live state at 999 serves 1000 shared tokens directly, no restore
    {
        metas_t v = { mk(500, 1), mk(996, 1, false, true) };
        auto r = reuse(v, true, 1000, 1200, 999);
        CHECK(!r.searched);
        CHECK(r.n_past == 1000);
        CHECK(v.size() == 2);
    }
    // the live state went past the shared prefix (generated turn re-rendered): exact hit at the saved position
    {
        metas_t v = { mk(500, 1), mk(996, 1, false, true), mk(1000, 1) };
        auto r = reuse(v, true, 1020, 1300, 1049);
        CHECK(r.searched);
        CHECK(r.i_ckpt == 2);
        CHECK(r.n_past == 1000); // only the suffix [1000, 1300) processed
        check_exact_invariant(r, 1020);
    }
}

static void test_edited() {
    const metas_t base = { mk(100, 1), mk(2000, 1), mk(3000, 2), mk(3996, 2, false, true) };
    // earlier edit (token 1500 changed)
    {
        metas_t v = base;
        auto r = reuse(v, true, 1500, 4000, 3999);
        CHECK(r.i_ckpt == 0 && r.n_past == 100);
        CHECK(v.size() == 1 && has(v, 100)); // diverged checkpoints invalidated
        check_exact_invariant(r, 1500);
    }
    // recent edit (token 3998 changed)
    {
        metas_t v = base;
        auto r = reuse(v, true, 3998, 4000, 3999);
        CHECK(r.i_ckpt == 3 && r.n_past == 3996);
        CHECK(v.size() == 4);
        check_exact_invariant(r, 3998);
    }
    // exact boundary: the state at 2999 serves a 3000-token shared prefix with 0 replay
    {
        metas_t v = base;
        auto r = reuse(v, true, 3000, 4000, 3999);
        CHECK(r.i_ckpt == 2 && r.n_past == 3000);
        CHECK(!has(v, 3996));
        check_exact_invariant(r, 3000);
    }
    // one before the boundary: the 3000 state holds the edited token 2999 -> never used, fall back to 2000
    {
        metas_t v = base;
        auto r = reuse(v, true, 2999, 4000, 3999);
        CHECK(r.i_ckpt == 1 && r.n_past == 2000);
        CHECK(!has(v, 3000) && !has(v, 3996));
        check_exact_invariant(r, 2999);

        // the legacy range rule with the un-normalized hybrid pos_min (attention min = 0) restores the later
        // recurrent state onto an earlier position - the bug #25592 fixes
        server_ckpt_meta bad = mk(3000, 2);
        bad.pos_min = 0;
        CHECK(server_ckpt_usable(bad, false, 2999, 2999, true, 2999));
        CHECK(!server_ckpt_usable(bad, true, 2999, 2999, true, 2999));
    }
    // shortened prompt (prefix of the old one, 2500 tokens)
    {
        metas_t v = base;
        auto r = reuse(v, true, 2500, 2500, 3999);
        CHECK(r.i_ckpt == 1 && r.n_past == 2000);
        check_exact_invariant(r, 2499);
    }
    // no eligible state: clean full re-processing, every checkpoint invalidated
    {
        metas_t v = { mk(2000, 1), mk(3000, 1) };
        auto r = reuse(v, true, 50, 4000, 3999);
        CHECK(r.searched && r.i_ckpt == -1);
        CHECK(r.n_past == 0 && r.pos_next == 0);
        CHECK(v.empty());
    }
    // exhaustive: for every shared-prefix length the chosen state is the newest one strictly inside it
    for (int64_t nc = 1; nc <= 4000; ++nc) {
        metas_t v = base;
        auto r = reuse(v, true, nc, 4000, 3999);
        int64_t want = 0;
        for (const auto & c : base) {
            if (c.pos_max < nc - (nc == 4000 ? 1 : 0)) {
                want = c.n_tokens;
            }
        }
        if (want == 0) {
            CHECK(r.i_ckpt == -1 && r.n_past == 0);
        } else {
            CHECK(r.n_past == want);
        }
        check_exact_invariant(r, nc);
        for (const auto & c : v) {
            CHECK(c.pos_max < r.pos_next && c.n_tokens <= r.n_past + 1);
        }
    }
    // non-exact (SWA) keeps the legacy range rule unchanged
    {
        server_ckpt_meta c;
        c.n_tokens = 100; c.pos_min = 92; c.pos_max = 99;
        CHECK(server_ckpt_usable(c, false, 104, 104, true, 97));
        CHECK(server_ckpt_restore_pos_next(c, false, 104) == 99);
        CHECK(!server_ckpt_invalidated(c, false, 99, 99));
        CHECK(server_ckpt_invalidated(c, true, 99, 99));
    }
}

static void test_pinned_anchor() {
    const int64_t step = 1024;
    // Superseding the anchor must not move it behind a later checkpoint.
    {
        metas_t v = { mk(100, 1, false, true), mk(500, 1) };
        auto p = create(v, 100, 2, step, 2);
        CHECK(p.insert_front && v.front().n_tokens == 100);
        CHECK(!v.front().snapslot); // replacement is an ordinary checkpoint
        create(v, 9000, 3, step, 2);
        CHECK(v.size() == 2 && v.front().n_tokens == 100 && !has(v, 500));
    }
    // Pinned end state is usable for extension, but cannot replay its own last token.
    {
        metas_t v = { mk(1024, 1, true), mk(2048, 1, true) };
        auto extended = v;
        auto r = reuse(extended, true, 2048, 2304, 2063);
        CHECK(r.i_ckpt == 1 && r.n_past == 2048 && r.pos_next == 2048);
        auto identical = v;
        r = reuse(identical, true, 2048, 2048, 2063);
        CHECK(r.i_ckpt == 0 && r.n_past == 1024 && r.pos_next == 1024);
        auto shortened = v;
        r = reuse(shortened, true, 1536, 1536, 2063);
        CHECK(r.i_ckpt == 0 && r.n_past == 1024 && r.pos_next == 1024);
    }
    // KPF-15 identity
    {
        metas_t v = { mk(100, 1), mk(500, 1) };
        auto p = create(v, 500, 2, step, 32, true);
        CHECK(p.action == SERVER_CKPT_PIN_EXISTS && v.size() == 2 && v[1].pinned);
        p = create(v, 500, 3, step, 32, false);
        CHECK(p.action == SERVER_CKPT_SKIP && v.size() == 2 && v[1].pinned);
    }
    // same n_tokens, different pos_max (mtmd): the pinned one is never superseded by an unpinned insert
    {
        metas_t v = { mk(100, 1), mk(500, 1, true) };
        server_ckpt_new nw; nw.n_tokens = 500; nw.pos_max = 520; nw.id_task = 2;
        auto p = server_ckpt_plan_create(v, nw, step, 32);
        CHECK(p.action == SERVER_CKPT_INSERT && p.erase.empty());
        // ... but a pinned insert supersedes an unpinned one at the same n_tokens
        metas_t w = { mk(100, 1), mk(500, 1) };
        nw.pinned = true;
        p = server_ckpt_plan_create(w, nw, step, 32);
        CHECK(p.action == SERVER_CKPT_INSERT && p.n_superseded == 1 && p.erase.size() == 1 && p.erase[0] == 1);
    }
    // #34101 thinning + capacity never drop the pinned junction or the PFXC-A2 anchor
    {
        metas_t v;
        int task = 1;
        for (int64_t n = 300; n <= 30000; n += 300) {
            create(v, n, task++, step, 8, n == 4500);
            CHECK(has(v, 300));
            if (n >= 4500) {
                CHECK(has(v, 4500) && find(v, 4500)->pinned);
            }
            CHECK(v.size() <= 8);
        }
        CHECK(v.front().n_tokens == 300);
    }
    // only pinned + anchor left: capacity may exceed nominally, never evicts them
    {
        metas_t v = { mk(100, 1), mk(2000, 1, true), mk(4000, 1, true) };
        auto p = create(v, 6000, 2, step, 2);
        CHECK(p.n_evicted == 0 && v.size() == 4 && has(v, 100) && has(v, 2000) && has(v, 4000));
        // n_ctx_checkpoints == 1: the anchor is an ordinary victim
        metas_t w = { mk(100, 1) };
        p = create(w, 6000, 2, step, 1);
        CHECK(w.size() == 1 && w[0].n_tokens == 6000);
    }
}

static void test_snapslot() {
    const int64_t step = 1024;
    // KPF-64: the n-4 checkpoint position (live pos_max = N-1 -> saved N-5) is exact for hybrid memory
    {
        int32_t pos_max = 5999;
        int32_t lo = 0, hi = pos_max - 4;
        lo = lo < hi ? lo : hi;
        server_ckpt_normalize_pos(true, lo, hi);
        CHECK(lo == 5995 && hi == 5995);
        int32_t lo2 = 3000, hi2 = 5995; // attention-only / SWA: the range is kept
        server_ckpt_normalize_pos(false, lo2, hi2);
        CHECK(lo2 == 3000 && hi2 == 5995);
        CHECK(server_ckpt_state_exact(2) && server_ckpt_state_exact(3) && !server_ckpt_state_exact(1) && !server_ckpt_state_exact(0));
    }
    // Keep the following checkpoint one step beyond the snapslot, so only 5996 depends on the flag.
    for (int flag = 0; flag <= 1; ++flag) {
        metas_t v = { mk(100, 1), mk(5000, 1), mk(5996, 1, false, flag == 1), mk(7100, 1) };
        create(v, 9000, 2, step, 32);
        CHECK(has(v, 5996) == (flag == 1));
        CHECK(has(v, 100) && has(v, 7100));
        if (flag == 1) {
            // edit at 6000: exact restore at N-4
            auto r = reuse(v, true, 6000, 7000, 8999);
            CHECK(r.n_past == 5996 && r.restored_pos_max == 5995);
            check_exact_invariant(r, 6000);
        }
    }
}

static void test_spec_and_history() {
    const int64_t step = 1024;
    // f) MTP/DFlash: generation accepted up to 2100, the post-generation checkpoint (PFXC-A1) sits at 2100;
    // the live memory still carries unaccepted draft positions (2103). The next request shares 2050 tokens.
    {
        metas_t v = { mk(100, 1), mk(1996, 1, false, true), mk(2100, 1) };
        auto r = reuse(v, true, 2050, 2400, 2103);
        CHECK(r.searched);
        CHECK(r.i_ckpt == 1 && r.n_past == 1996 && r.pos_next == 1996);
        // the draft KV of the snapslot checkpoint is capped at N-5 = its pos_max: draft and target agree
        CHECK(r.restored_pos_max + 1 == r.pos_next);
        CHECK(!has(v, 2100));
        check_exact_invariant(r, 2050);
    }
    // a draft rollback that leaves the live state exactly at the shared prefix needs no restore
    {
        metas_t v = { mk(100, 1), mk(1996, 1, false, true) };
        auto r = reuse(v, true, 2100, 2400, 2099);
        CHECK(!r.searched && r.n_past == 2100);
    }
    // #28302: same position from a later task supersedes, never duplicates
    {
        metas_t v = { mk(100, 1), mk(500, 1) };
        auto p = create(v, 500, 2, step, 32);
        CHECK(p.action == SERVER_CKPT_INSERT && p.n_superseded == 1);
        CHECK(v.size() == 2 && v[1].n_tokens == 500 && v[1].id_task == 2);
    }
    // #34101 source example: min_step 8192, old [100,200,300] + new 400 -> all four kept
    {
        metas_t v = { mk(100, 1), mk(200, 1), mk(300, 1) };
        create(v, 400, 2, 8192, 32);
        CHECK(v.size() == 4);
    }
    // current-task checkpoints are never thinned
    {
        metas_t v = { mk(100, 1), mk(1200, 7), mk(1300, 7), mk(1400, 7) };
        create(v, 9000, 7, step, 32);
        CHECK(v.size() == 5);
    }
    // long history: 100 checkpoints every 128 tokens by distinct tasks, capacity 32
    {
        metas_t v, legacy;
        int task = 1;
        for (int64_t n = 128; n <= 12800; n += 128, ++task) {
            create(v, n, task, step, 32);
            // capacity-only reference (no thinning): oldest-but-anchor eviction
            if (legacy.size() >= 32) {
                legacy.erase(legacy.begin() + 1);
            }
            legacy.push_back(mk(n, task));
        }
        const int64_t last = 12800;
        CHECK(v.size() < legacy.size());
        // equal-size recurrent states: logical bytes scale with the count
        printf("  long history: %zu checkpoints (capacity-only reference %zu)\n", v.size(), legacy.size());
        // the recent min_step window is intact
        for (int64_t n = 128; n <= last; n += 128) {
            if (n + step >= last) {
                CHECK(has(v, n));
            }
        }
        // older checkpoints: at most one per min_step span, anchor kept
        CHECK(v.front().n_tokens == 128);
        for (size_t i = 1; i + 1 < v.size(); ++i) {
            if (v[i].n_tokens + step < last && v[i + 1].n_tokens + step < last) {
                CHECK(v[i].n_tokens + step <= v[i + 1].n_tokens);
            }
        }
        // a short rewind inside the recent window still lands within 128 tokens
        auto r = reuse(v, true, last - 300, last + 100, (int32_t) last - 1);
        CHECK(r.n_past >= last - 300 - 128);
        check_exact_invariant(r, last - 300);
    }
}

struct checkpoint_writer : llama_io_write_i {
    std::vector<uint8_t> data;
    void write(const void * src, size_t n) override {
        const auto * p = (const uint8_t *) src;
        data.insert(data.end(), p, p + n);
    }
    void write_tensor(ggml_tensor * t, size_t off, size_t n) override {
        const size_t start = data.size();
        data.resize(start + n);
        ggml_backend_tensor_get(t, data.data() + start, off, n);
    }
    size_t n_bytes() override { return data.size(); }
};

struct checkpoint_reader : llama_io_read_i {
    const std::vector<uint8_t> & data;
    size_t pos = 0;
    checkpoint_reader(const std::vector<uint8_t> & data) : data(data) {}
    void read(void * dst, size_t n) override {
        if (n > data.size() - pos) {
            throw std::runtime_error("truncated checkpoint");
        }
        std::memcpy(dst, data.data() + pos, n);
        pos += n;
    }
    void read_tensor(ggml_tensor * t, size_t off, size_t n) override {
        std::vector<uint8_t> tmp(n);
        read(tmp.data(), n);
        ggml_backend_tensor_set(t, tmp.data(), off, n);
    }
    size_t n_bytes() override { return pos; }
};

static void test_rollback_fallback() {
    // The callbacks are the same transaction used by the prompt-cache server path.
    for (bool target_ok : { false, true }) {
        for (bool draft_ok : { false, true }) {
            int target = 9000, draft = 9000, tokens = 8192, resets = 0;
            const bool ok = common_checkpoint_try_rollback([&]() {
                if (target_ok) { target = 8191; }
                return target_ok;
            }, [&]() {
                if (draft_ok) { draft = 8191; }
                return draft_ok;
            }, [&]() { target = draft = -1; tokens = 0; ++resets; });
            CHECK(ok == (target_ok && draft_ok));
            CHECK(resets == (ok ? 0 : 1));
            CHECK(ok ? (target == 8191 && draft == 8191 && tokens == 8192) :
                       (target == -1 && draft == -1 && tokens == 0));
        }
    }
    // Missing target/draft, a failed loader, and exceptions after target mutation.
    for (int failure = 0; failure < 5; ++failure) {
        int target = 9000, draft = 9000, resets = 0;
        const bool ok = common_checkpoint_try_restore([&]() {
            if (failure == 0) { return false; }
            target = 8191;
            if (failure == 1) { return false; }
            if (failure == 2) { throw std::runtime_error("corrupt target"); }
            draft = 8191;
            if (failure == 3) { throw std::runtime_error("corrupt draft"); }
            return true;
        }, [&]() { target = draft = -1; ++resets; });
        CHECK(ok == (failure == 4));
        CHECK(resets == (ok ? 0 : 1));
        CHECK(target == draft && target == (ok ? 8191 : -1));
    }
}

static void test_byte_budget() {
    common_state_data data;
    data.resize_for_overwrite(1024);
    data.truncate(128);
    CHECK(data.capacity() == 1024 && data.size() == 128);
    common_checkpoint_bytes bytes;
    bytes.live = data.size();
    bytes.retained = data.capacity() - data.size();
    bytes.in_flight = 512;
    CHECK(bytes.fits(1536) && !bytes.fits(1535));
    CHECK(bytes.fits(0));
    CHECK(!common_checkpoint_admit(1024, bytes, false, false, false));
    CHECK(common_checkpoint_admit(1024, bytes, true, false, false));
    CHECK(common_checkpoint_admit(1024, bytes, false, true, false));
    CHECK(common_checkpoint_admit(1024, bytes, false, false, true));
    common_checkpoint_allocations allocations;
    allocations.observe(data);
    auto held = data;
    allocations.observe(held);
    CHECK(allocations.allocated() == 1024);
    data.clear();
    CHECK(held.capacity() == 1024 && held.size() == 128);
    CHECK(allocations.allocated() == 1024);
    bytes.live = 0;
    bytes.retained = held.capacity();
    CHECK(!bytes.fits(1024)); // a retained copy still consumes the allocation
    held = common_state_data();
    CHECK(allocations.allocated() == 0);
    const size_t max = std::numeric_limits<size_t>::max();
    bytes.live = max; bytes.retained = 1; bytes.in_flight = 0;
    CHECK(!bytes.fits(max));
    CHECK(common_checkpoint_bytes::add(max, 1) == max);
    metas_t pins = { mk(512, 1), mk(2048, 1, true), mk(8192, 1, false, true) };
    const metas_t original = pins;
    for (int i = 0; i < 10; ++i) {
        if (common_checkpoint_admit(1, bytes, false, false, false)) {
            create(pins, 10000 + i, 2, 1024, 2);
        }
    }
    CHECK(pins.size() == original.size());
    CHECK(pins[0].n_tokens == 512 && pins[1].pinned && pins[2].snapslot);
    // Even an accepted required insertion cannot apply a capacity/supersede erase to an anchor.
    server_ckpt_new nw;
    nw.n_tokens = 12000; nw.pos_max = 11999; nw.id_task = 2; nw.pinned = true;
    auto plan = server_ckpt_plan_create(pins, nw, 1024, 2);
    plan.erase.erase(std::remove_if(plan.erase.begin(), plan.erase.end(), [&](size_t i) {
        return common_checkpoint_required(i, pins[i].pinned, pins[i].snapslot);
    }), plan.erase.end());
    CHECK(plan.erase.empty());
    CHECK(common_checkpoint_admit(1, bytes, true, false, false));
    server_ckpt_apply_erase(pins, plan.erase);
    CHECK(pins.size() == 3 && pins[1].pinned && pins[2].snapslot);

}

static void test_full_prefix_boundaries() {
    // checkpoint_at pins the complete system/tools span; there is no 512-token cap or block rounding.
    for (int64_t n : { 513, 2047, 2048, 2049 }) {
        metas_t v = { mk(n, 1, true) };
        auto r = reuse(v, true, n, n + 200, (int32_t) n + 31);
        CHECK(r.i_ckpt == 0 && r.n_past == n);
        v = { mk(n, 1, true) };
        r = reuse(v, true, n - 1, n + 200, (int32_t) n + 31);
        CHECK(r.i_ckpt == -1 && r.n_past == 0 && v.empty());
        v = { mk(n, 1, true) };
        r = reuse(v, true, n, n, (int32_t) n + 31);
        CHECK(r.i_ckpt == -1 && r.n_past == 0); // need a token for logits
    }
}

static void test_indexer_storage() {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params()));
    CHECK(model != nullptr);
    if (!model) { return; }
    auto & hp = model->hparams;
    hp = {};
    hp.n_layer_all = 2;
    hp.n_embd = 8;
    hp.n_head_arr.fill(1);
    hp.n_head_kv_arr.fill(1);
    hp.n_embd_head_k_full = hp.n_embd_head_v_full = 8;
    hp.indexer_head_size = 8;
    hp.is_recr_impl[1] = 1;
    hp.ssm_d_conv = 4;
    hp.ssm_d_state = 8;
    hp.ssm_d_inner = 16;
    hp.ssm_n_group = 1;
    auto make = [&]() {
        return std::unique_ptr<llama_memory_hybrid_idx>(new llama_memory_hybrid_idx(
            *model, GGML_TYPE_F32, GGML_TYPE_F32, false, 12288, 1, 0, LLAMA_SWA_TYPE_NONE,
            GGML_TYPE_F32, GGML_TYPE_F32, 1, 1, 0, false, false, true,
            [](uint32_t il) { return il == 0; }, [](uint32_t il) { return il == 1; },
            [](uint32_t il) { return il == 0; }));
    };
    auto mem = make();
    auto fill = [&](llama_memory_hybrid_idx & m) {
        for (auto * cache : { m.get_mem_attn(), m.get_mem_idx() }) {
            auto & cells = const_cast<llama_kv_cells &>(cache->get_cells(0));
            for (int p = 0; p < 10000; ++p) {
                cells.pos_set(p, p);
                cells.seq_add(p, 0);
            }
            std::vector<ggml_tensor *> tensors;
            cache->get_mirror_tensors(tensors);
            for (auto * t : tensors) {
                std::vector<float> values(ggml_nelements(t));
                for (size_t j = 0; j < values.size(); ++j) { values[j] = (float) (j % 16381); }
                ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
            }
        }
        auto * r = m.get_mem_recr();
        auto & c = r->cells[0];
        c.pos = 9999; c.src = c.src0 = c.tail = 0; c.seq_id.insert(0);
        r->used = 1;
        for (auto * t : { r->r_l[1], r->s_l[1] }) {
            std::vector<float> values(ggml_nelements(t), 0.125f);
            ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
        }
    };
    fill(*mem);
    CHECK(mem->get_mem_idx()->get_size() == 12288);
    CHECK(mem->get_mem_idx()->seq_pos_min(0) == 0);
    CHECK(mem->get_mem_idx()->seq_pos_max(0) == 9999);
    checkpoint_writer full, partial;
    mem->state_write(full, 0, 0);
    mem->state_write(partial, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    CHECK(full.data.size() > partial.data.size() + 10000 * 8 * sizeof(float));
    auto restored = make();
    checkpoint_reader reader(full.data);
    restored->state_read(reader, 0, 0);
    CHECK(reader.pos == full.data.size());
    checkpoint_writer again;
    restored->state_write(again, 0, 0);
    CHECK(again.data == full.data);
    for (int n : { 8191, 8192, 8193, 9000 }) {
        CHECK(!mem->seq_rm(0, n, -1));
        CHECK(mem->get_mem_idx()->seq_pos_max(0) == 9999);
        CHECK(mem->get_mem_attn()->seq_pos_max(0) == 9999);
    }
    // Partial restore changes recurrent state only; it relies on the live full indexer prefix.
    checkpoint_reader partial_reader(partial.data);
    restored->state_read(partial_reader, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    CHECK(restored->get_mem_idx()->seq_pos_min(0) == 0);
    CHECK(restored->get_mem_idx()->seq_pos_max(0) == 9999);
    for (int n : { 8191, 8192, 8193, 9000, 28971 }) {
        metas_t v = { mk(8192, 1, true), mk(10000, 1) };
        auto r = reuse(v, true, n, n + 1000, 30000);
        CHECK(r.n_past == (n < 8192 ? 0 : n < 10000 ? 8192 : 10000));
    }
    // A partial checkpoint at 8192 can trim the intact live indexer prefix exactly.
    auto endpoint = make();
    fill(*endpoint);
    endpoint->get_mem_recr()->cells[0].pos = 8191;
    checkpoint_writer boundary;
    endpoint->state_write(boundary, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    endpoint->get_mem_recr()->cells[0].pos = 9999;
    checkpoint_reader boundary_reader(boundary.data);
    endpoint->state_read(boundary_reader, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    CHECK(endpoint->seq_rm(0, 8192, -1));
    CHECK(endpoint->get_mem_idx()->seq_pos_min(0) == 0);
    CHECK(endpoint->get_mem_idx()->seq_pos_max(0) == 8191);
    CHECK(endpoint->get_mem_attn()->seq_pos_max(0) == 8191);
    // Loading only recurrent state into empty memory cannot recreate an indexer prefix.
    auto empty = make();
    checkpoint_reader empty_reader(boundary.data);
    empty->state_read(empty_reader, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    CHECK(empty->get_mem_idx()->seq_pos_max(0) == -1);
    // Draft-only refusal clears both actual memories. Rebuilding matches fresh full state bytes.
    auto target = make();
    fill(*target);
    bool reset = false;
    CHECK(!common_checkpoint_try_rollback([&]() { return true; }, [&]() {
        return mem->seq_rm(0, 8192, -1);
    }, [&]() {
        CHECK(target->seq_rm(0, -1, -1));
        CHECK(mem->seq_rm(0, -1, -1));
        reset = true;
    }));
    CHECK(reset && mem->seq_pos_max(0) == -1 && target->seq_pos_max(0) == -1);
    fill(*mem);
    checkpoint_writer rebuilt;
    mem->state_write(rebuilt, 0, 0);
    CHECK(rebuilt.data == full.data);
    // Truncated partial read may mutate memory: reset all three components on failure.
    auto corrupt = partial.data;
    corrupt.resize(corrupt.size() / 2);
    CHECK(!common_checkpoint_try_restore([&]() {
        checkpoint_reader bad(corrupt);
        mem->state_read(bad, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        return true;
    }, [&]() { CHECK(mem->seq_rm(0, -1, -1)); }));
    CHECK(mem->seq_pos_max(0) == -1);
    CHECK(mem->get_mem_idx()->seq_pos_max(0) == -1);
}

int main() {
    test_rollback_fallback();
    test_byte_budget();
    test_full_prefix_boundaries();
    test_indexer_storage();
    test_identical();
    test_extended();
    test_edited();
    test_pinned_anchor();
    test_snapslot();
    test_spec_and_history();
    printf("test-kpf-ckpt-thinning-25592: %d checks, %d failed\n", n_check, n_fail);
    return n_fail == 0 ? 0 : 1;
}
