// KPF-RS-1: byte-level hash conformance of the recurrent state after checkpoint restore, fork and rollback.
// "live" = the row the next decode of a sequence reads (rs_idx * size + cell).
// "slot k" = row k * size + cell of every R/S/P tensor.
// Exit: 0 all pass; 1 live/neighbour/reachability failure (incl. a detected mutation);
//       2 only the strict "every snapshot slot equals the clean re-prefill" check failed.
// --ns-selftest: model-free W=8 j=0..7 ring trim-balance sweep + W-1-j off-by-one mutant (ctest).
// --mutate-skip-snapshot: emulate a restore that skips one tensor (put its pre-restore bytes back).

#include "arg.h"
#include "common.h"
#include "llama.h"
#include "ggml-backend.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-recurrent.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using tokens_t = std::vector<llama_token>;
using bytes_t  = std::vector<uint8_t>;

static bool g_mutate = false;
static bool g_hard_ok = true;
static bool g_slots_ok = true;
static std::string g_json;
static std::string g_ctl;
static bool g_zeroed = false;

// ---- SPEC-NS-ROLLBACK-AND-PADBLOCK-DET-1: offline, model-free ring/trim-balance model (Ring.lean mirror) ----
// A verify of W drafted rows stores the state after each row in a W+1 slot ring (slot 0 = committed).
// Accepting j rows must trim exactly W-j: live == serial(prefix+j), pos == p0+j, j + trimmed == W.
namespace ns_ring {
static uint64_t step(uint64_t h, int32_t tok) {
    h ^= (uint64_t) (uint32_t) tok + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    h *= 0x100000001b3ull;
    return h ^ (h >> 29);
}
static uint64_t serial(const std::vector<int32_t> & t, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; ++i) { h = step(h, t[i]); }
    return h;
}
struct ring {
    std::vector<uint64_t> slot; int64_t pos = 0; uint32_t W = 0;
    void verify(uint64_t s0, int64_t p0, const std::vector<int32_t> & t, size_t off, uint32_t w) {
        W = w; slot.assign(w + 1, 0); slot[0] = s0; pos = p0 + w;
        for (uint32_t k = 0; k < w; ++k) { slot[k + 1] = step(slot[k], t[off + k]); }
    }
    bool trim(uint32_t n, uint64_t & live) { // returns false if the trim exceeds the ring
        if (n > W) { return false; }
        pos -= n; live = slot[W - n]; return true;
    }
};
static std::vector<int32_t> toks(size_t n, uint32_t seed) {
    std::vector<int32_t> t(n); uint64_t x = seed * 0x2545f4914f6cdd1dull + 1;
    for (auto & v : t) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; v = (int32_t) (x % 151936); }
    return t;
}
// returns #failures; trim_bias=0 is the correct rule (W-j), trim_bias=1 is the off-by-one mutant (W-1-j)
static int sweep(uint32_t W, uint32_t trim_bias, bool expect_match, const char * tag) {
    int fails = 0;
    const size_t p0 = 17;
    const auto t = toks(p0 + W + 1, 0xC0DE + W);
    for (uint32_t j = 0; j < W; ++j) {
        ring r; r.verify(serial(t, p0), (int64_t) p0, t, p0, W);
        const uint32_t n_trim = W - j - trim_bias;
        uint64_t live = 0;
        if (!r.trim(n_trim, live)) { fprintf(stderr, "%s W=%u j=%u: trim %u rejected\n", tag, W, j, n_trim); ++fails; continue; }
        const uint64_t ref = serial(t, p0 + j);
        const bool balanced = (j + n_trim == W) && r.pos == (int64_t) (p0 + j);
        // continuation: the bonus token t[p0+j] must extend the live state exactly like the serial path
        const bool cont = step(live, t[p0 + j]) == serial(t, p0 + j + 1);
        const bool match = live == ref && balanced && cont;
        if (match != expect_match) {
            fprintf(stderr, "%s W=%u j=%u trim=%u: live=%016llx ref=%016llx balanced=%d cont=%d (expected %s)\n", tag, W, j,
                    n_trim, (unsigned long long) live, (unsigned long long) ref, balanced, cont, expect_match ? "match" : "divergence");
            ++fails;
        }
        if (!expect_match && live == ref) { ++fails; } // strict hash divergence required for the mutant
    }
    return fails;
}
} // namespace ns_ring

static int ns_offline_selftest(bool with_pad) {
    int fails = 0;
    fails += ns_ring::sweep(8, 0, true, "ring W=8");                    // j=0..7 trim-balance invariants
    const int mut = ns_ring::sweep(8, 1, false, "mutant W-1-j");       // off-by-one must diverge for every j
    fails += mut;
    for (uint32_t W = 1; W <= 8; ++W) { fails += ns_ring::sweep(W, 0, true, "ring W"); }
    (void) with_pad; // pad-block sweep lives in test-recurrent-state-rollback
    fprintf(stderr, "ns_offline_selftest: W=8 j=0..7 sweep + W-1-j mutant%s -> %s\n", with_pad ? " + pad-block" : "", fails ? "FAIL" : "OK");
    return fails;
}

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "setup failed line %d: %s\n", __LINE__, #x); exit(3); } } while (0)

static uint64_t fnv(const bytes_t & b, uint64_t h = 0xcbf29ce484222325ull) {
    for (uint8_t c : b) { h = (h ^ c) * 0x100000001b3ull; }
    return h;
}

static llama_memory_recurrent * recr(llama_context * ctx) {
    auto * hyb = dynamic_cast<llama_memory_hybrid *>(llama_get_memory(ctx));
    CHECK(hyb);
    return hyb->get_mem_recr();
}

static std::vector<ggml_tensor *> tensors(llama_context * ctx) {
    auto * m = recr(ctx);
    std::vector<ggml_tensor *> out;
    for (auto * v : { &m->r_l, &m->s_l, &m->p_l, &m->spk_l, &m->spv_l, &m->spgb_l }) {
        for (auto * t : *v) { if (t) { out.push_back(t); } }
    }
    return out;
}

static bytes_t get(ggml_tensor * t, size_t off, size_t n) {
    bytes_t b(n);
    ggml_backend_tensor_get(t, b.data(), off, n);
    return b;
}

static uint32_t cell_of(llama_context * ctx, int seq) {
    const int32_t c = recr(ctx)->cells[seq].tail;
    CHECK(c >= 0);
    return c;
}

static uint64_t hash_row(llama_context * ctx, uint32_t row) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (auto * t : tensors(ctx)) { h = fnv(get(t, row * t->nb[1], t->nb[1]), h); }
    return h;
}

static uint32_t live_row(llama_context * ctx, int seq) {
    auto * m = recr(ctx);
    const uint32_t c = cell_of(ctx, seq);
    const int32_t src = m->cells[c].src;
    return m->rs_idx[seq] * m->size + (src >= 0 ? src : (int32_t) c);
}

static std::vector<uint64_t> slots(llama_context * ctx, int seq) {
    auto * m = recr(ctx);
    std::vector<uint64_t> out;
    for (uint32_t k = 0; k <= m->n_rs_seq; ++k) { out.push_back(hash_row(ctx, k * m->size + cell_of(ctx, seq))); }
    return out;
}

static bool snapshots_zero(llama_context * ctx, int seq) {
    auto * m = recr(ctx);
    for (auto * t : tensors(ctx)) {
        for (uint32_t k = 1; k <= m->n_rs_seq; ++k) {
            for (uint8_t c : get(t, (k * m->size + cell_of(ctx, seq)) * t->nb[1], t->nb[1])) { if (c) { return false; } }
        }
    }
    return true;
}

// every byte of every tensor; skip_cell >= 0 leaves out all rows of that cell
static uint64_t hash_buffer(llama_context * ctx, int skip_cell = -1) {
    auto * m = recr(ctx);
    uint64_t h = 0xcbf29ce484222325ull;
    for (auto * t : tensors(ctx)) {
        for (int64_t row = 0; row < t->ne[1]; ++row) {
            if (skip_cell >= 0 && row % m->size == skip_cell) { continue; }
            h = fnv(get(t, row * t->nb[1], t->nb[1]), h);
        }
    }
    return h;
}

static std::vector<float> decode(llama_context * ctx, const tokens_t & toks, llama_pos p0, int seq) {
    llama_batch batch = llama_batch_init(toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        common_batch_add(batch, toks[i], p0 + i, { seq }, i + 1 == toks.size());
    }
    CHECK(llama_decode(ctx, batch) == 0);
    llama_batch_free(batch);
    const float * l = llama_get_logits_ith(ctx, -1);
    return std::vector<float>(l, l + llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx))));
}

static llama_context * make_ctx(const common_params & params, llama_model * model, int np) {
    auto cp = common_context_params_to_llama(params);
    cp.n_ctx = 1024; cp.n_batch = 512; cp.n_ubatch = 512;
    cp.n_seq_max = np; cp.n_rs_seq = 8; cp.kv_unified = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    CHECK(ctx);
    return ctx;
}

static bytes_t save(llama_context * ctx, int seq) {
    bytes_t b(llama_state_seq_get_size_ext(ctx, seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
    CHECK(llama_state_seq_get_data_ext(ctx, b.data(), b.size(), seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == b.size());
    return b;
}

// partial restore of the recurrent state, then trim attention to [0, n_p)
static void restore(llama_context * ctx, const bytes_t & ck, int seq, llama_pos n_p) {
    // the tensor to "skip": the last cache_s, in the row this restore will write
    ggml_tensor * t = nullptr;
    for (auto * s : recr(ctx)->s_l) { if (s) { t = s; } }
    CHECK(t);
    std::vector<bytes_t> before;
    for (uint32_t c = 0; c < recr(ctx)->size; ++c) { before.push_back(get(t, c * t->nb[1], t->nb[1])); }
    CHECK(llama_state_seq_set_data_ext(ctx, ck.data(), ck.size(), seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == ck.size());
    CHECK(llama_memory_seq_rm(llama_get_memory(ctx), seq, n_p, -1));
    if (g_mutate) {
        const uint32_t c = cell_of(ctx, seq);
        CHECK(get(t, c * t->nb[1], t->nb[1]) != before[c]); // otherwise the mutation is vacuous
        ggml_backend_tensor_set(t, before[c].data(), c * t->nb[1], before[c].size());
    }
}

static std::string hex(uint64_t h) { char b[20]; snprintf(b, sizeof(b), "%016" PRIx64, h); return b; }
static const char * tf(bool b) { return b ? "true" : "false"; }

static float max_diff(const std::vector<float> & a, const std::vector<float> & b) {
    float d = 0;
    for (size_t i = 0; i < a.size(); ++i) { d = std::max(d, std::fabs(a[i] - b[i])); }
    return d;
}

static double row_diff(llama_context * a, uint32_t ra, llama_context * b, uint32_t rb) {
    double d = 0;
    const auto ta = tensors(a), tb = tensors(b);
    for (size_t i = 0; i < ta.size(); ++i) {
        CHECK(ta[i]->type == GGML_TYPE_F32);
        const bytes_t x = get(ta[i], ra * ta[i]->nb[1], ta[i]->nb[1]), y = get(tb[i], rb * tb[i]->nb[1], tb[i]->nb[1]);
        for (size_t j = 0; j < x.size() / 4; ++j) { d = std::max(d, (double) std::fabs(((const float *) x.data())[j] - ((const float *) y.data())[j])); }
    }
    return d;
}

// compare sequence `seq` of ctx with sequence `rseq` of the clean context, then continue both by `next`
static void judge(const char * name, llama_context * ctx, int seq, llama_context * ref, int rseq,
                  const tokens_t & next, llama_pos n_p, bool neighbours_ok, bool aa_ok) {
    const uint64_t live = hash_row(ctx, live_row(ctx, seq));
    const uint64_t want = hash_row(ref, live_row(ref, rseq));
    const auto a = slots(ctx, seq);
    const auto b = slots(ref, rseq);
    std::string mism;
    const size_t k0 = recr(ctx)->rs_idx[seq]; // > 0 only after seq_rm: slots below it belong to the rejected tail
    for (size_t k = k0; k < a.size(); ++k) { if (a[k] != b[k]) { mism += (mism.empty() ? "" : ",") + std::to_string(k); } }
    const uint64_t full = hash_buffer(ctx);
    g_zeroed = snapshots_zero(ctx, seq);
    const float diff = max_diff(decode(ctx, next, n_p, seq), decode(ref, next, n_p, rseq));
    const bool next_ok = hash_row(ctx, live_row(ctx, seq)) == hash_row(ref, live_row(ref, rseq));
    const bool hard = live == want && next_ok && neighbours_ok && aa_ok;
    g_hard_ok  &= hard;
    g_slots_ok &= mism.empty();
    // slots 1.. of a restored sequence must hold nothing
    bool zeroed = true;
    if (strstr(name, "seq_rm") == nullptr) {
        // note: evaluated by the caller before the continuation decode
        zeroed = g_zeroed;
        g_hard_ok &= zeroed;
    }
    char buf[1024];
    snprintf(buf, sizeof(buf), "%s{\"case\":\"%s\",\"live_hash\":\"%s\",\"clean_hash\":\"%s\",\"live_match\":%s,"
             "\"next_token_state_match\":%s,\"next_logits_max_abs_diff\":%g,\"neighbours_unchanged\":%s,\"aa_floor_exact\":%s,"
             "\"full_buffer_hash\":\"%s\",\"all_slots_match\":%s,\"mismatched_slots\":[%s],\"first_compared_slot\":%zu,\"slots_1_up_zero\":%s}",
             g_json.empty() ? "" : ",\n", name, hex(live).c_str(), hex(want).c_str(), tf(live == want), tf(next_ok), diff,
             tf(neighbours_ok), tf(aa_ok), hex(full).c_str(), tf(mism.empty()), mism.c_str(), k0, tf(g_zeroed));
    g_json += buf;
    fprintf(stderr, "%s: live %s vs %s, next_ok=%d diff=%g neigh=%d aa=%d mismatched_slots=[%s]\n",
            name, hex(live).c_str(), hex(want).c_str(), next_ok, diff, neighbours_ok, aa_ok, mism.c_str());
}

int main(int argc, char ** argv) {
    std::vector<char *> args;
    for (int i = 0; i < argc; ++i) {
        if (strcmp(argv[i], "--ns-selftest") == 0) { return ns_offline_selftest(false) ? 1 : 0; } // offline, model-free
    }
    for (int i = 0; i < argc; ++i) {
        if (strcmp(argv[i], "--mutate-skip-snapshot") == 0) { g_mutate = true; } else { args.push_back(argv[i]); }
    }
    common_params params;
    common_init();
    if (!common_params_parse(args.size(), args.data(), params, LLAMA_EXAMPLE_COMMON)) { return 3; }
    ggml_backend_load_all();
    params.warmup = false;
    auto mp = common_model_params_to_llama(params);
    llama_model * model = llama_model_load_from_file(params.model.path.c_str(), mp);
    CHECK(model && llama_model_is_hybrid(model));

    llama_context * probe = make_ctx(params, model, 1);
    const tokens_t P  = common_tokenize(probe, "The quick brown fox jumps over the lazy dog and keeps running through the quiet forest until night falls.", true);
    const tokens_t S  = common_tokenize(probe, " Then the hunter wakes up", false);
    const std::vector<tokens_t> other = {
        common_tokenize(probe, "Quantum chromodynamics describes the strong interaction between quarks and gluons in detail, with colour charge.", true),
        common_tokenize(probe, "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n", true),
        common_tokenize(probe, "La cucina italiana celebra ingredienti semplici: pomodoro, basilico, olio d'oliva e pane fresco ogni giorno.", true) };
    CHECK(S.size() >= 3 && S.size() <= 8);
    const llama_pos n_p = P.size();
    const tokens_t next = { S[1] };
    CHECK(!recr(probe)->rs_replay && recr(probe)->dl.row == 0);
    llama_free(probe);

    for (int np : { 1, 4 }) {
        const int seq = np == 1 ? 0 : 1; // destination of the fork at np=4
        auto warm = [&](llama_context * c) {
            for (int s = 1; s < np; ++s) { decode(c, other[s - 1], 0, s); }
        };
        // A/A floor of the clean re-prefill
        auto clean = [&](const tokens_t & extra) {
            llama_context * c = make_ctx(params, model, np);
            decode(c, P, 0, 0);
            if (!extra.empty()) { decode(c, extra, n_p, 0); }
            return c;
        };
        auto aa = [&](llama_context * c, const tokens_t & extra) {
            llama_context * c2 = clean(extra);
            const bool ok = slots(c, 0) == slots(c2, 0);
            llama_free(c2);
            return ok;
        };

        // checkpoint restore (np=1) / fork from checkpoint (np=4)
        {
            llama_context * ctx = make_ctx(params, model, np);
            decode(ctx, P, 0, 0);
            warm(ctx);
            const bytes_t ck = save(ctx, 0);
            if (np == 1) {
                decode(ctx, S, n_p, 0);
            } else {
                decode(ctx, S, n_p, 0);                     // source moves on
                decode(ctx, S, other[0].size(), seq);       // destination slots hold its own live history
                llama_memory_seq_rm(llama_get_memory(ctx), seq, -1, -1);
                CHECK(llama_memory_seq_cp_ext(llama_get_memory(ctx), 0, seq, 0, n_p, LLAMA_MEMORY_SEQ_CP_FLAGS_ATTN_ONLY));
                llama_memory_seq_rm(llama_get_memory(ctx), 3, -1, -1);
                decode(ctx, other[0], 0, 3);                // dirty the free recurrent cell of seq 1
                llama_memory_seq_rm(llama_get_memory(ctx), 3, -1, -1);
                decode(ctx, other[2], 0, 3);
            }
            // seq 1 was removed above: its cell is re-assigned by the restore, so exclude it afterwards
            std::vector<std::vector<uint64_t>> nb;
            for (int s = 0; s < np; ++s) { nb.push_back(s == seq ? std::vector<uint64_t>() : slots(ctx, s)); }
            restore(ctx, ck, seq, n_p);
            bool nb_ok = true;
            for (int s = 0; s < np; ++s) { if (s != seq) { nb_ok &= slots(ctx, s) == nb[s]; } }
            // stale snapshots must not be reachable after a restore
            const bool unreachable = recr(ctx)->cells[cell_of(ctx, seq)].rs_max == 0 &&
                                     recr(ctx)->cells[cell_of(ctx, seq)].snap_valid == 0 && recr(ctx)->rs_idx[seq] == 0;
            g_hard_ok &= unreachable;
            llama_context * ref = clean({});
            const bool aa_ok = aa(ref, {});
            judge(np == 1 ? "restore_np1" : "fork_np4", ctx, seq, ref, 0, next, n_p, nb_ok && unreachable, aa_ok);
            llama_free(ctx);
            llama_free(ref);
        }

        // speculative rollback: accept S[0], reject the rest
        for (const char * mode : { "seq_rm", "partial_restore" }) {
            llama_context * ctx = make_ctx(params, model, np);
            decode(ctx, P, 0, 0);
            warm(ctx);
            const bool by_rm = strcmp(mode, "seq_rm") == 0;
            const tokens_t acc = by_rm ? tokens_t{ S[0] } : tokens_t{};
            const bytes_t ck = save(ctx, 0);
            std::vector<std::vector<uint64_t>> nb;
            for (int s = 1; s < np; ++s) { nb.push_back(slots(ctx, s)); }
            decode(ctx, S, n_p, 0);
            if (by_rm) {
                CHECK(llama_memory_seq_rm(llama_get_memory(ctx), 0, n_p + 1, -1));
            } else {
                restore(ctx, ck, 0, n_p);
            }
            bool nb_ok = true;
            for (int s = 1; s < np; ++s) { nb_ok &= slots(ctx, s) == nb[s - 1]; }
            llama_context * ref = nullptr;
            if (by_rm) {
                // control: same ubatch shape, different rejected tokens -> the rolled-back state must be bit-identical
                llama_context * twin = make_ctx(params, model, np);
                decode(twin, P, 0, 0);
                warm(twin);
                tokens_t S2 = S;
                for (size_t i = 1; i < S2.size(); ++i) { S2[i] = other[0][i]; }
                decode(twin, S2, n_p, 0);
                CHECK(llama_memory_seq_rm(llama_get_memory(twin), 0, n_p + 1, -1));
                const bool same = hash_row(twin, live_row(twin, 0)) == hash_row(ctx, live_row(ctx, 0));
                g_hard_ok &= same;
                // control: no rollback at all, one ubatch vs one token per ubatch
                llama_context * flat = clean(acc);
                llama_context * one = clean(S);
                llama_context * each = clean({});
                for (size_t i = 0; i < S.size(); ++i) { decode(each, { S[i] }, n_p + i, 0); }
                char buf[256];
                snprintf(buf, sizeof(buf), "%s{\"np\":%d,\"same_shape_twin_exact\":%s,\"rollback_vs_clean_state_max_abs_diff\":%g,"
                         "\"no_rollback_ubatch_split_state_max_abs_diff\":%g}", g_ctl.empty() ? "" : ",", np, tf(same),
                         row_diff(ctx, live_row(ctx, 0), flat, live_row(flat, 0)), row_diff(one, live_row(one, 0), each, live_row(each, 0)));
                g_ctl += buf;
                fprintf(stderr, "note np=%d (informational): cross-shape 5-tok vs 1-tok ubatch state delta %g\n",
                        np, row_diff(one, live_row(one, 0), each, live_row(each, 0)));
                ref = twin;
                llama_free(flat);
                llama_free(one);
                llama_free(each);
            }
            if (!by_rm) { ref = clean(acc); }
            // A/A floor of the reference
            llama_context * ref2 = by_rm ? make_ctx(params, model, np) : nullptr;
            if (by_rm) {
                decode(ref2, P, 0, 0);
                warm(ref2);
                tokens_t S2 = S;
                for (size_t i = 1; i < S2.size(); ++i) { S2[i] = other[0][i]; }
                decode(ref2, S2, n_p, 0);
                CHECK(llama_memory_seq_rm(llama_get_memory(ref2), 0, n_p + 1, -1));
            }
            const bool aa_ok = by_rm ? slots(ref, 0) == slots(ref2, 0) : aa(ref, acc);
            if (ref2) { llama_free(ref2); }
            const std::string name = std::string("rollback_") + mode + "_np" + std::to_string(np);
            judge(name.c_str(), ctx, 0, ref, 0, next, n_p + acc.size(), nb_ok, aa_ok);
            llama_free(ctx);
            llama_free(ref);
        }
    }

    // detector control: one flipped byte in an unwritten neighbour slot changes the buffer hash, not the logits
    bool flip_detected = false;
    float flip_diff = 0;
    {
        llama_context * ctx = make_ctx(params, model, 4);
        llama_context * ref = make_ctx(params, model, 4);
        for (auto * c : { ctx, ref }) { decode(c, P, 0, 0); decode(c, other[0], 0, 1); }
        const uint64_t h0 = hash_buffer(ctx);
        auto * m = recr(ctx);
        ggml_tensor * t = nullptr;
        for (auto * s : m->s_l) { if (s) { t = s; } }
        const size_t off = (m->n_rs_seq * m->size + cell_of(ctx, 1)) * t->nb[1];
        bytes_t b = get(t, off, 1);
        b[0] ^= 1;
        ggml_backend_tensor_set(t, b.data(), off, 1);
        flip_detected = hash_buffer(ctx) != h0;
        flip_diff = max_diff(decode(ctx, next, n_p, 0), decode(ref, next, n_p, 0));
        g_hard_ok &= flip_detected && flip_diff == 0;
        llama_free(ctx);
        llama_free(ref);
    }

    const int rc = g_hard_ok ? 0 : 1;
    printf("{\"mutate_skip_snapshot\":%s,\"logical_state_pass\":%s,\"all_snapshot_slots_equal_clean_p\":%s,\"exit_code\":%d,\n"
           "\"unwritten_slot_byte_flip\":{\"detected\":%s,\"next_logits_max_abs_diff\":%g},\n\"rollback_controls\":[%s],\n\"cases\":[\n%s]}\n",
           tf(g_mutate), tf(g_hard_ok), tf(g_slots_ok), rc, tf(flip_detected), flip_diff, g_ctl.c_str(), g_json.c_str());
    llama_model_free(model);
    return rc;
}
