// Reference-counted state buffers (upstream llama.cpp #30137) and the --cache-ram accounting on top of them:
//  - common_state_data: copies share the buffer, writes never reach another holder, new buffers are not zero-filled
//  - cloning a prompt / saving it to the prompt cache does not copy the checkpoint states
//  - the cache counts a shared buffer once, and without sharing it admits and evicts exactly like plain summation
#undef NDEBUG
#include "server-task.h"

#include "common.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <new>
#include <random>
#include <vector>

static int n_check = 0;
static int n_fail  = 0;
#define CHECK(c) do { n_check++; if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); n_fail++; } } while (0)

static constexpr size_t  KiB       = 1024;
static constexpr size_t  N_BIG     = 16*KiB;
static constexpr uint8_t FILL_HEAP = 0xA5;

// fresh heap memory holds a known pattern, so a zero-fill is visible; large allocations are counted
static size_t n_big_allocs = 0;

static void * alloc_pattern(size_t n) {
    void * p = malloc(n ? n : 1);
    if (!p) {
        throw std::bad_alloc();
    }
    memset(p, FILL_HEAP, n);
    n_big_allocs += n >= N_BIG;
    return p;
}

void * operator new  (size_t n) { return alloc_pattern(n); }
void * operator new[](size_t n) { return alloc_pattern(n); }
void operator delete  (void * p) noexcept { free(p); }
void operator delete[](void * p) noexcept { free(p); }
void operator delete  (void * p, size_t) noexcept { free(p); }
void operator delete[](void * p, size_t) noexcept { free(p); }

static bool all_equal(const common_state_data & d, uint8_t v) {
    for (size_t i = 0; i < d.size(); i++) {
        if (d[i] != v) {
            return false;
        }
    }
    return true;
}

static void fill(common_state_data & d, size_t n, uint8_t v) {
    uint8_t * p = d.resize_for_overwrite(n);
    if (n > 0) {
        memset(p, v, n);
    }
}

static common_prompt_checkpoint make_ckpt(int64_t n_tokens, size_t n_tgt, size_t n_dft, size_t n_spec, uint8_t v) {
    common_prompt_checkpoint res;
    res.update_pos(n_tokens, 0, n_tokens - 1);
    fill(res.data_tgt, n_tgt, v);
    fill(res.data_dft, n_dft, v ^ 0xFF);
    res.data_spec.assign(n_spec, v);
    return res;
}

static server_prompt make_prompt(const llama_tokens & toks, std::list<common_prompt_checkpoint> ckpts) {
    server_prompt res;
    res.tokens      = server_tokens(toks, false);
    res.checkpoints = std::move(ckpts);
    return res;
}

static void test_state_data() {
    common_state_data a;
    CHECK(a.empty() && a.size() == 0 && !a.shared());

    // no zero-fill: the bytes are whatever the heap returned
    a.resize_for_overwrite(64*KiB);
    CHECK(a.size() == 64*KiB);
    CHECK(all_equal(a, FILL_HEAP));

    // an exclusive buffer is reused, also after clear(), and is not zero-filled then either
    fill(a, 64*KiB, 1);
    const uint8_t * ptr = a.data();
    a.clear();
    CHECK(a.empty());
    CHECK(a.resize_for_overwrite(32*KiB) == ptr);
    CHECK(a.resize_for_overwrite(64*KiB) == ptr);
    CHECK(all_equal(a, 1));
    a.truncate(60*KiB);
    CHECK(a.size() == 60*KiB && a.data() == ptr);

    // a copy shares the buffer, writing through either side leaves the other one alone
    common_state_data b = a;
    CHECK(b.data() == ptr && b.size() == a.size());
    CHECK(a.shared() && b.shared());
    fill(b, 60*KiB, 2);
    CHECK(b.data() != ptr && a.data() == ptr);
    CHECK(!a.shared() && !b.shared());
    CHECK(all_equal(a, 1) && all_equal(b, 2));
    CHECK(!(a == b));

    // clearing one holder does not touch the other
    common_state_data c = a;
    c.clear();
    CHECK(c.empty() && !a.shared() && all_equal(a, 1) && a.size() == 60*KiB);
    CHECK(c.resize_for_overwrite(16) != ptr);

    // the last holder keeps the buffer alive
    c = a;
    a = {};
    CHECK(a.empty() && a.data() == nullptr);
    CHECK(c.data() == ptr && !c.shared() && all_equal(c, 1));

    // a moved-from object is empty
    a = std::move(c);
    CHECK(a.data() == ptr && a.size() == 60*KiB);
    CHECK(c.empty() && c.data() == nullptr); // NOLINT

    // content comparison and the deep copy from a vector
    const std::vector<uint8_t> v(60*KiB, 1);
    const common_state_data d = v;
    CHECK(d == a && d == v && d.data() != a.data() && d.data() != v.data());
    CHECK(common_state_data() == common_state_data(std::vector<uint8_t>()));
}

static void test_sharing() {
    server_prompt slot = make_prompt({ 1, 2, 3, 4 }, { make_ckpt(2, 256*KiB, 32*KiB, 8, 1), make_ckpt(3, 256*KiB, 32*KiB, 8, 2) });
    const uint8_t * p_tgt = slot.checkpoints.front().data_tgt.data();
    const uint8_t * p_dft = slot.checkpoints.front().data_dft.data();

    n_big_allocs = 0;
    server_prompt clone = slot.clone();
    CHECK(n_big_allocs == 0);
    CHECK(clone.checkpoints.size() == 2);
    CHECK(clone.checkpoints.front().data_tgt.data() == p_tgt);
    CHECK(clone.checkpoints.front().data_dft.data() == p_dft);

    // saving allocates the state of the new entry and nothing else
    server_prompt_cache cache(0, 0);
    auto * entry = cache.alloc(slot, 64*KiB, 32*KiB);
    CHECK(entry != nullptr);
    CHECK(n_big_allocs == 2);
    CHECK(entry->data.main.size() == 64*KiB && all_equal(entry->data.main, FILL_HEAP));
    CHECK(entry->data.drft.size() == 32*KiB && all_equal(entry->data.drft, FILL_HEAP));
    CHECK(entry->prompt.checkpoints.front().data_tgt.data() == p_tgt);
    CHECK(entry->prompt.checkpoints.front().data_dft.data() == p_dft);

    // the metadata is not shared: pinning the slot's checkpoint [KPF-15] does not pin the cached one
    slot.checkpoints.front().pinned = true;
    CHECK(!clone.checkpoints.front().pinned && !entry->prompt.checkpoints.front().pinned);

    // dropping the draft state or the whole prompt in one place leaves the others intact
    clone.checkpoints.front().clear_dft();
    CHECK(slot.checkpoints.front().data_dft.data() == p_dft && slot.checkpoints.front().data_dft.size() == 32*KiB);
    slot.clear();
    clone.clear();
    const auto & ckpt = entry->prompt.checkpoints.front();
    CHECK(!ckpt.data_tgt.shared() && !ckpt.data_dft.shared());
    CHECK(ckpt.data_tgt.data() == p_tgt && ckpt.data_tgt.size() == 256*KiB && all_equal(ckpt.data_tgt, 1));
    CHECK(ckpt.data_dft.data() == p_dft && ckpt.data_dft.size() ==  32*KiB && all_equal(ckpt.data_dft, 0xFE));
}

static void test_shared_accounting() {
    const auto c1 = make_ckpt(1, 256*KiB, 0, 16, 1);
    const auto c2 = make_ckpt(2, 200*KiB, 56*KiB, 0, 2);
    const auto c3 = make_ckpt(3, 256*KiB, 0, 0, 3);

    server_prompt_cache cache(1, 0); // 1 MiB

    CHECK(cache.alloc(make_prompt({ 1, 2, 3, 10 }, { c1, c2 }), 64*KiB, 0) != nullptr);
    CHECK(cache.size() == 576*KiB + 16);

    // shares c1 and c2: 64 + 256 KiB on top, where counting per entry would need 1408 KiB and evict the first one
    CHECK(cache.alloc(make_prompt({ 1, 2, 3, 20 }, { c1, c2, c3 }), 64*KiB, 0) != nullptr);
    cache.update();
    CHECK(cache.states.size() == 2);
    CHECK(cache.size() == 896*KiB + 2*16); // data_spec is copied, so it counts twice
    CHECK(cache.states.front().size() == 576*KiB + 16);
    CHECK(cache.states.back() .size() == 832*KiB + 16);

    // evicting an entry releases only what no other entry holds: 64 KiB here
    CHECK(cache.alloc(make_prompt({ 1, 2, 3, 30 }, { c3 }), 160*KiB, 0) != nullptr);
    CHECK(cache.states.size() == 2);
    CHECK(cache.states.front().prompt.tokens[3] == 20);
    CHECK(cache.size() == 992*KiB + 16);

    // an entry that cannot fit by itself is refused and does not disturb the cache
    CHECK(cache.alloc(make_prompt({ 7, 8 }, { c1, c2, c3 }), 300*KiB, 0) == nullptr);
    CHECK(cache.states.size() == 2);

    // dropping an entry whose state could not be written
    const size_t size_prev = cache.size();
    auto * entry = cache.alloc(make_prompt({ 8, 9 }, { c1 }), 16*KiB, 0);
    CHECK(entry != nullptr && cache.states.size() == 3);
    CHECK(cache.size() == size_prev + 16*KiB + 16);
    cache.erase(entry);
    CHECK(cache.states.size() == 2 && cache.size() == size_prev);
}

// the cache policy before the buffers were shared: every entry is the plain sum of its parts
struct ref_cache {
    struct entry { llama_tokens toks; size_t size; };

    std::list<entry> states;
    size_t limit_size;
    size_t limit_tokens;

    static size_t lcp(const llama_tokens & a, const llama_tokens & b) {
        size_t i = 0;
        while (i < a.size() && i < b.size() && a[i] == b[i]) { i++; }
        return i;
    }

    size_t size()     const { size_t r = 0; for (const auto & s : states) { r += s.size;        } return r; }
    size_t n_tokens() const { size_t r = 0; for (const auto & s : states) { r += s.toks.size(); } return r; }

    bool alloc(const llama_tokens & toks, size_t size_new) {
        for (const auto & s : states) {
            if (lcp(s.toks, toks) == toks.size()) { return false; }
        }
        if (size_new > limit_size) { return false; }
        states.remove_if([&](const entry & s) { return lcp(s.toks, toks) == s.toks.size(); });
        while (!states.empty() && size() + size_new > limit_size) { states.pop_front(); }
        states.push_back({ toks, size_new });
        return true;
    }

    void update() {
        while (!states.empty() && size() > limit_size) { states.pop_front(); }
        const float  size_per_token = std::max<float>(1.0f, float(size()) / (std::max<size_t>(1, n_tokens())));
        const size_t limit_cur      = std::max<size_t>(limit_tokens, limit_size/size_per_token);
        while (!states.empty() && n_tokens() > limit_cur) { states.pop_front(); }
    }
};

static void test_no_sharing_admission() {
    std::mt19937 rng(1234);
    const auto rnd = [&](size_t lo, size_t hi) { return lo + rng() % (hi - lo + 1); };

    server_prompt_cache cache(1, 64);
    ref_cache ref { {}, cache.limit_size, cache.limit_tokens };

    int  n_admit = 0, n_refuse = 0, n_evict = 0;
    bool same = true;

    for (int step = 0; step < 2000; step++) {
        // few distinct tokens, so that prefixes, duplicates and unrelated prompts all occur
        llama_tokens toks(rnd(1, 12));
        for (auto & t : toks) { t = rnd(1, 2); }

        const size_t n_tgt = rnd(1, rnd(0, 9) == 0 ? 1200*KiB : 150*KiB);
        const size_t n_dft = rnd(0, 1) * rnd(1, 20*KiB);
        size_t size_new = n_tgt + n_dft;

        std::list<common_prompt_checkpoint> ckpts;
        for (size_t i = rnd(0, 4); i > 0; i--) {
            ckpts.push_back(make_ckpt(i, rnd(1, 40*KiB), rnd(0, 1) * rnd(1, 8*KiB), rnd(0, 64), i));
            const auto & c = ckpts.back();
            size_new += c.data_tgt.size() + c.data_dft.size() + c.data_spec.size();
        }

        const size_t n_prev = ref.states.size();
        const bool ok_ref = ref.alloc(toks, size_new);
        const bool ok     = cache.alloc(make_prompt(toks, std::move(ckpts)), n_tgt, n_dft) != nullptr;
        ref.update();
        cache.update();

        (ok_ref ? n_admit : n_refuse)++;
        n_evict += n_prev + ok_ref - ref.states.size();

        same = same && ok == ok_ref && cache.size() == ref.size() && cache.states.size() == ref.states.size();
        auto it = cache.states.begin();
        for (auto ir = ref.states.begin(); same && ir != ref.states.end(); ++ir, ++it) {
            same = it->prompt.tokens.get_tokens() == ir->toks && it->size() == ir->size;
        }
        if (!same) {
            fprintf(stderr, "no-sharing workload differs at step %d\n", step);
            break;
        }
    }
    CHECK(same);
    CHECK(n_admit > 100 && n_refuse > 100 && n_evict > 100);
    fprintf(stderr, "no-sharing workload: %d admitted, %d refused, %d removed\n", n_admit, n_refuse, n_evict);
}

int main() {
    common_init();
    common_log_set_verbosity_thold(-1);

    test_state_data();
    test_sharing();
    test_shared_accounting();
    test_no_sharing_admission();

    fprintf(stderr, "%s: %d/%d checks passed\n", n_fail ? "FAILED" : "OK", n_check - n_fail, n_check);
    return n_fail ? 1 : 0;
}
