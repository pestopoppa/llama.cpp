// CAFE-7 / SeqMoE (DS41-VERIFY-3-HYBRID-STATIC-PARITY-1, P4) offline host-only unit test. ZERO GPU execution.
// Must be compiled with -ffp-contract=off (set in tests/CMakeLists.txt).
//
//  (i)   direct-packed MXFP4 arithmetic parity: the host/device-shared CAFE-7 primitives vs ggml's CPU reference
//        (quantize_row_q8_0_ref, ggml_vec_dot_mxfp4_q8_0_generic order) bit-for-bit, plus the one-time witness flag
//  (ii)  fixed top-6 merge order invariance under arbitrary CPU/GPU split + arrival permutations
//  (iii) free-route KLD divergence calculator + route flip rate + gate
//  (iv)  SeqMoE fixed-address slot pool: pointer/table address invariance across epoch swaps + epoch-boundary guard

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"
#include "ggml-impl.h"

#include "../ggml/src/ggml-cuda/cafe7-mxfp4.cuh"
#include "llama-seqmoe-pool.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

static int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { ++g_fail; fprintf(stderr, "FAIL %s:%d: %s | ", __FILE__, __LINE__, #cond); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } while (0)

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

// transcription of ggml_vec_dot_mxfp4_q8_0_generic (ggml/src/ggml-cpu/quants.c) using ggml's own conversions
static const int8_t k_kvalues_mxfp4[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
static float ref_vec_dot_mxfp4_q8_0_generic(int n, const block_mxfp4 * x, const block_q8_0 * y) {
    const int nb = n / QK_MXFP4;
    float sumf = 0;
    for (int ib = 0; ib < nb; ++ib) {
        const float d = GGML_FP16_TO_FP32(y[ib].d)*GGML_E8M0_TO_FP32_HALF(x[ib].e);
        int sumi1 = 0;
        int sumi2 = 0;
        for (int j = 0; j < QK_MXFP4/2; ++j) {
            sumi1 += y[ib].qs[j +           0] * k_kvalues_mxfp4[x[ib].qs[j] & 0xf];
            sumi2 += y[ib].qs[j + QK_MXFP4/2] * k_kvalues_mxfp4[x[ib].qs[j] >>  4];
        }
        sumf += d * (sumi1 + sumi2);
    }
    return sumf;
}

static void test_mxfp4_parity() {
    std::mt19937 rng(0xCAFE7);

    // scalar conversions
    for (int i = 0; i < 16; ++i) {
        CHECK(cafe7_kvalue_mxfp4(i) == k_kvalues_mxfp4[i], "nib=%d", i);
    }
    for (int e = 0; e < 256; ++e) {
        CHECK(f2u(cafe7_e8m0_to_fp32_half((uint8_t) e)) == f2u(GGML_E8M0_TO_FP32_HALF((uint8_t) e)), "e8m0=%d", e);
    }
    int n_h_bad = 0;
    for (uint32_t h = 0; h < 65536; ++h) {
        const float a = cafe7_fp16_to_fp32((uint16_t) h);
        const float b = ggml_fp16_to_fp32((ggml_fp16_t) h);
        n_h_bad += !(f2u(a) == f2u(b) || (std::isnan(a) && std::isnan(b)));
    }
    CHECK(n_h_bad == 0, "fp16->fp32 mismatches=%d", n_h_bad);
    {
        std::uniform_real_distribution<float> u(-70000.0f, 70000.0f);
        std::uniform_int_distribution<uint32_t> bits(0, 0x7F7FFFFFu);
        int n_bad = 0;
        for (int i = 0; i < 1000000; ++i) {
            float f;
            if (i & 1) { f = u(rng); } else { uint32_t b = bits(rng) | ((i & 2) ? 0x80000000u : 0); memcpy(&f, &b, 4); }
            n_bad += cafe7_fp32_to_fp16(f) != ggml_fp32_to_fp16(f);
        }
        CHECK(n_bad == 0, "fp32->fp16 mismatches=%d", n_bad);
    }

    // rows / activations: realistic DS41 widths, mixed magnitudes incl. tiny scales (E8M0 denormal branch)
    const int ncols = 4096, nb = ncols / 32, nrows = 64, nvec = 6;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> wf((size_t) nrows * ncols), xf((size_t) nvec * ncols);
    for (int r = 0; r < nrows; ++r) {
        const float scale = r % 8 == 7 ? 1e-38f : (r % 8 == 6 ? 1e3f : 0.02f);
        for (int c = 0; c < ncols; ++c) { wf[(size_t) r*ncols + c] = nd(rng) * scale; }
    }
    for (auto & v : xf) { v = nd(rng) * 3.0f; }
    for (int c = 0; c < 32; ++c) { xf[c] = 0.0f; } // all-zero q8_0 block (d == 0 branch)

    // packed MXFP4 weights placed at an odd byte offset inside a raw byte buffer (direct-packed read, no staging)
    std::vector<uint8_t> raw(1 + (size_t) nrows * nb * sizeof(block_mxfp4));
    block_mxfp4 * wq = reinterpret_cast<block_mxfp4 *>(raw.data() + 1);
    std::vector<block_mxfp4> wq_aligned((size_t) nrows * nb);
    quantize_row_mxfp4_ref(wf.data(), wq_aligned.data(), (int64_t) nrows * ncols);
    memcpy(raw.data() + 1, wq_aligned.data(), wq_aligned.size() * sizeof(block_mxfp4));

    std::vector<block_q8_0> yq_ref((size_t) nvec * nb);
    std::vector<cafe7_block_q8_0> yq_c7((size_t) nvec * nb);
    quantize_row_q8_0_ref(xf.data(), yq_ref.data(), (int64_t) nvec * ncols);
    for (size_t i = 0; i < yq_c7.size(); ++i) {
        cafe7_quantize_q8_0_block(xf.data() + i * 32, &yq_c7[i]);
    }
    CHECK(memcmp(yq_ref.data(), yq_c7.data(), yq_c7.size() * sizeof(cafe7_block_q8_0)) == 0, "q8_0 quantization differs");

    // production CPU vec_dot (SIMD, different float accumulation order) for an informational tolerance check
    ggml_cpu_init();
    const auto * tt = ggml_get_type_traits_cpu(GGML_TYPE_MXFP4);
    CHECK(tt->vec_dot_type == GGML_TYPE_Q8_0, "mxfp4 vec_dot_type=%d", (int) tt->vec_dot_type);

    int n_exact = 0, n_total = 0;
    double max_rel_simd = 0.0;
    for (int v = 0; v < nvec; ++v) {
        for (int r = 0; r < nrows; ++r) {
            const block_mxfp4 * wrow = wq + (size_t) r * nb;
            const float ref = ref_vec_dot_mxfp4_q8_0_generic(ncols, wrow, yq_ref.data() + (size_t) v * nb);
            const float got = cafe7_mxfp4_q8_0_row_dot(reinterpret_cast<const cafe7_block_mxfp4 *>(wrow),
                                                       yq_c7.data() + (size_t) v * nb, nb);
            n_exact += f2u(ref) == f2u(got);
            ++n_total;
            float simd = 0.0f;
            tt->vec_dot(ncols, &simd, 0, wrow, 0, yq_ref.data() + (size_t) v * nb, 0, 1);
            const double den = std::max(1e-30, (double) std::fabs(ref));
            max_rel_simd = std::max(max_rel_simd, std::fabs((double) simd - (double) ref) / den);
        }
    }
    CHECK(n_exact == n_total, "route-pinned exact rows %d/%d", n_exact, n_total);
    CHECK(max_rel_simd < 1e-4, "SIMD vs generic rel diff %.3g", max_rel_simd);
    printf("  (i)   MXFP4 exact parity: %d/%d rows bit-exact vs generic CPU order; SIMD-vs-generic max rel %.3g (info)\n",
           n_exact, n_total, max_rel_simd);

    // witness + opt-in gate
    CHECK(!cafe7_mxfp4_witness_flag().load(), "witness fired early");
    CHECK(cafe7_mxfp4_log_witness_once(), "first witness call must emit");
    CHECK(!cafe7_mxfp4_log_witness_once(), "second witness call must not emit");
    CHECK(cafe7_mxfp4_witness_flag().load(), "witness flag not set");
    const char * env = getenv("GGML_CUDA_CAFE7_MXFP4_EXACT");
    CHECK(cafe7_mxfp4_exact_enabled() == (env != nullptr && atoi(env) != 0), "env gate mismatch");
}

static void test_fixed_merge_order() {
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int K = llama_seqmoe::FIXED_TOP_K, n_embd = 512;
    std::vector<std::vector<float>> e(K, std::vector<float>(n_embd));
    float w[K];
    for (int k = 0; k < K; ++k) {
        w[k] = std::fabs(nd(rng)) * 0.3f;
        for (auto & v : e[k]) { v = nd(rng) * std::pow(10.0f, (float) (k % 3) - 1.0f); }
    }
    // ggml graph order: t_k = e_k * w_k ; out = ((t0 + t1) + t2) + ...
    std::vector<float> ref(n_embd);
    for (int j = 0; j < n_embd; ++j) {
        float acc = e[0][j] * w[0];
        for (int k = 1; k < K; ++k) { const float t = e[k][j] * w[k]; acc = acc + t; }
        ref[j] = acc;
    }

    std::vector<int> perm(K);
    std::iota(perm.begin(), perm.end(), 0);
    int n_cases = 0, n_bad = 0, n_naive_diff = 0;
    std::vector<float> out(n_embd), naive(n_embd);
    do {
        for (int split = 0; split < (1 << K); ++split) { // bit k set => route k computed on GPU hot slot
            // arrival order: GPU parts (in perm order) then CPU parts (reverse perm order)
            std::vector<llama_seqmoe::route_part> parts;
            for (int i = 0; i < K; ++i)      { if ( (split >> perm[i]) & 1) parts.push_back({ perm[i], w[perm[i]], e[perm[i]].data() }); }
            for (int i = K - 1; i >= 0; --i) { if (!((split >> perm[i]) & 1)) parts.push_back({ perm[i], w[perm[i]], e[perm[i]].data() }); }
            const bool ok = llama_seqmoe::merge_fixed_order(parts.data(), (int) parts.size(), K, n_embd, out.data());
            n_bad += !ok || memcmp(out.data(), ref.data(), n_embd * sizeof(float)) != 0;
            // naive arrival-order accumulation (what an unpinned split would do)
            for (int j = 0; j < n_embd; ++j) {
                float acc = parts[0].out[j] * parts[0].weight;
                for (size_t p = 1; p < parts.size(); ++p) { const float t = parts[p].out[j] * parts[p].weight; acc = acc + t; }
                naive[j] = acc;
            }
            n_naive_diff += memcmp(naive.data(), ref.data(), n_embd * sizeof(float)) != 0;
            ++n_cases;
        }
    } while (std::next_permutation(perm.begin(), perm.end()));
    CHECK(n_bad == 0, "fixed-order merge mismatches %d/%d", n_bad, n_cases);
    CHECK(n_naive_diff > 0, "expected arrival-order sums to differ somewhere");

    // malformed part sets are rejected
    llama_seqmoe::route_part dup[K];
    for (int k = 0; k < K; ++k) { dup[k] = { k, w[k], e[k].data() }; }
    dup[3].route_k = 2;
    CHECK(!llama_seqmoe::merge_fixed_order(dup, K, K, n_embd, out.data()), "duplicate route accepted");
    CHECK(!llama_seqmoe::merge_fixed_order(dup, K - 1, K, n_embd, out.data()), "missing route accepted");
    printf("  (ii)  fixed top-%d merge: %d split x permutation cases bit-identical; naive arrival order differs in %d\n",
           K, n_cases, n_naive_diff);
}

static void test_free_route_kld() {
    const int n = 8;
    float p[n] = { 1, 2, 3, 4, -1, 0, 0.5f, 7 };
    float q[n];
    for (int i = 0; i < n; ++i) { q[i] = p[i] + 123.0f; } // shift invariance
    CHECK(llama_seqmoe::kld_from_logits(p, p, n) == 0.0, "self KLD");
    CHECK(llama_seqmoe::kld_from_logits(p, q, n) < 1e-12, "shift KLD %.3g", llama_seqmoe::kld_from_logits(p, q, n));

    // analytic 2-class: P = (a, 1-a), Q = (b, 1-b)
    const double a = 0.8, b = 0.6;
    const float pl[2] = { (float) std::log(a), (float) std::log(1 - a) };
    const float ql[2] = { (float) std::log(b), (float) std::log(1 - b) };
    const double expect = a * std::log(a / b) + (1 - a) * std::log((1 - a) / (1 - b));
    const double got = llama_seqmoe::kld_from_logits(pl, ql, 2);
    CHECK(std::fabs(got - expect) < 1e-6, "kld %.9f expect %.9f", got, expect);
    CHECK(llama_seqmoe::kld_from_logits(ql, pl, 2) != got, "KLD must be asymmetric here");

    // route flip rate
    const int32_t r0[6] = { 1, 5, 9, 13, 200, 383 };
    const int32_t r1[6] = { 383, 200, 13, 9, 5, 1 };  // same set, different order -> no flip
    const int32_t r2[6] = { 1, 5, 9, 13, 200, 382 };  // one expert differs -> flip
    llama_seqmoe::free_route_stats st;
    st.add_route(r0, r1, 6);
    st.add_route(r0, r2, 6);
    st.add_route(r0, r0, 6);
    st.add_route(r1, r2, 6);
    CHECK(st.n_flipped == 2 && std::fabs(st.flip_rate() - 0.5) < 1e-12, "flip rate %.3f", st.flip_rate());
    st.add_token(p, q, n);
    st.add_token(pl, ql, 2);
    CHECK(std::fabs(st.mean_kld() - expect / 2) < 1e-6 && std::fabs(st.max_kld - expect) < 1e-6, "kld agg");
    CHECK(st.pass(0.05, 0.1) && !st.pass(0.01, 0.1) && !st.pass(0.05, 0.01), "gate");
    printf("  (iii) free-route KLD: 2-class %.6f (analytic %.6f), flip rate %.2f, gate ok\n", got, expect, st.flip_rate());
}

static void test_slot_pool() {
    using llama_seqmoe::slot_pool;
    const int n_slots = 8, n_ids = 384;
    const size_t slot_bytes = 4096;
    std::vector<uint8_t> hbm(n_slots * slot_bytes, 0);   // stands in for the fixed HBM allocation
    std::vector<int32_t> table(n_ids, 0x7eadbeef);       // stands in for the fixed device ID->slot table

    slot_pool pool;
    CHECK(!pool.init(nullptr, slot_bytes, n_slots, table.data(), n_ids), "init null base accepted");
    CHECK(pool.init(hbm.data(), slot_bytes, n_slots, table.data(), n_ids), "init");

    std::vector<void *> addr0(n_slots);
    for (int s = 0; s < n_slots; ++s) { addr0[s] = pool.slot_ptr(s); CHECK(addr0[s] == hbm.data() + s * slot_bytes, "slot addr"); }
    const int32_t * table_addr0 = pool.table();

    std::vector<std::string> events;
    auto sync   = [&]() { events.push_back("sync"); };
    auto fill   = [&](int id, void * dst, size_t nbytes) {
        events.push_back("fill");
        CHECK(!events.empty() && events.front() == "sync", "fill before sync");
        memset(dst, id & 0xFF, nbytes);
    };
    auto upload = [&](int32_t * dst, const int32_t * src, size_t n) {
        events.push_back("upload");
        CHECK(dst == table_addr0, "upload target moved");
        memcpy(dst, src, n * sizeof(int32_t));
    };

    std::mt19937 rng(7);
    std::uniform_int_distribution<int> did(0, n_ids - 1), dslot(0, n_slots - 1);
    int n_epochs = 0, n_guard = 0;
    for (int epoch = 0; epoch < 200; ++epoch) {
        // stage a hot-set update; staging must not mutate the committed table
        const std::vector<int32_t> before(table);
        const uint64_t ep_before = pool.epoch();
        for (int i = 0; i < 4; ++i) {
            if (i == 3 && epoch % 3 == 0) {
                CHECK(pool.stage_evict(did(rng)), "evict");
            } else {
                CHECK(pool.stage_assign(did(rng), dslot(rng)), "assign");
            }
        }
        CHECK(table == before, "staging mutated table");

        // epoch-boundary guard: a graph in flight blocks the commit
        pool.begin_compute();
        events.clear();
        CHECK(!pool.commit_epoch(sync, fill, upload), "commit while in flight accepted");
        CHECK(events.empty() && table == before && pool.epoch() == ep_before && pool.n_pending() > 0, "guarded commit had effects");
        ++n_guard;
        pool.end_compute();

        events.clear();
        CHECK(pool.commit_epoch(sync, fill, upload), "commit");
        CHECK(!events.empty() && events.front() == "sync" && events.back() == "upload", "epoch ordering");
        CHECK(pool.epoch() == ep_before + 1 && pool.n_pending() == 0, "epoch bump");
        ++n_epochs;

        // address invariance
        for (int s = 0; s < n_slots; ++s) { CHECK(pool.slot_ptr(s) == addr0[s], "slot %d moved", s); }
        CHECK(pool.table() == table_addr0, "table moved");

        // table/mirror consistency: injective id->slot, payload matches owner
        std::vector<int> owner(n_slots, -1);
        int n_mapped = 0;
        for (int id = 0; id < n_ids; ++id) {
            const int32_t s = table[id];
            CHECK(s == pool.lookup(id), "mirror/table mismatch id=%d", id);
            if (s != slot_pool::NO_SLOT) {
                CHECK(s >= 0 && s < n_slots && owner[s] == -1, "slot %d double-mapped", s);
                owner[s] = id;
                ++n_mapped;
                CHECK(hbm[s * slot_bytes] == (uint8_t) (id & 0xFF), "slot %d payload not expert %d", s, id);
            }
        }
        CHECK(n_mapped <= n_slots, "over-mapped");
    }
    CHECK(pool.slot_ptr(-1) == nullptr && pool.slot_ptr(n_slots) == nullptr, "oob slot");
    CHECK(!pool.stage_assign(n_ids, 0) && !pool.stage_assign(0, n_slots), "oob staging");
    printf("  (iv)  SeqMoE slot pool: %d epoch swaps, %d slot + 1 table addresses invariant, %d in-flight commits refused\n",
           n_epochs, n_slots, n_guard);
}

int main() {
    printf("test-cafe7-seqmoe (host-only, no GPU)\n");
    test_mxfp4_parity();
    test_fixed_merge_order();
    test_free_route_kld();
    test_slot_pool();
    if (g_fail) {
        fprintf(stderr, "test-cafe7-seqmoe: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    printf("test-cafe7-seqmoe: OK\n");
    return 0;
}
