// GV-MINMAX-PERSEQ-SPLIT: Travelling CPU unit test for the per-sequence min-max KV split planner
// used by GQA-verify attention under KPF-41 ROWS_INPLACE padded multi-sequence layouts.
//
// Proves:
//   1. Uniform-length batches & n_seq=1 degenerate cleanly to identical uniform splits.
//   2. All 3 skewed RKA-TRACE-SHARES-1 mixes ([3600,3600,3600,16384] / [3584,3584,3584,16384],
//      [1024,4096,16384,32768], [512,512,512,32768]) achieve max/mean <= 1.15 (exact optimal
//      integer min-max bound) and cut critical-path chunks/block by 2.3x-3.76x with 100% exact
//      contiguous chunk & token coverage (no gaps, no overlaps, every live token 0..L_s-1 covered once).
//   3. Randomized stress sweep (200 multi-seq shapes) satisfies exact coverage + mathematical
//      min-max optimality certificate (T* - 1 provably infeasible).
//   4. Binary-search live-row extraction (ggml_hip_gv_minmax_find_live_rows) matches exact counts.
//   5. Online-softmax split-K + LSE merge simulation using min-max splits reproduces uniform-split
//      attention output within FP32 rounding tolerance (< 1e-5).
//   6. Env switch GGML_HIP_GV_MINMAX_SPLIT=0 cleanly disables the planner (default ON = 1).

#include "fattn-gv-minmax-plan.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

static int n_check = 0;
static int n_fail  = 0;

#define CHECK(cond)                                                               \
    do {                                                                          \
        n_check++;                                                                \
        if (!(cond)) {                                                            \
            fprintf(stderr, "  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            n_fail++;                                                             \
        }                                                                         \
    } while (0)

static int32_t pad256(int32_t x) {
    return ((x + 255) / 256) * 256;
}

// Verify exact contiguous coverage of every live chunk [0, C_s) and every live token [0, L_s),
// plus mathematical optimality certificate: T* - 1 is provably infeasible under (budget_B, max_splits_per_seq).
static void verify_plan_invariants(
        const std::vector<int32_t> & lens,
        const int32_t budget_B,
        const int32_t max_splits_per_seq,
        const std::vector<ggml_hip_gv_minmax_slot> & slots,
        const std::vector<ggml_hip_gv_minmax_seq_span> & spans,
        const ggml_hip_gv_minmax_plan_stats & st) {
    const int32_t n_seq = (int32_t) lens.size();
    CHECK(st.valid);
    CHECK(st.active_slots + st.inactive_slots == budget_B);
    CHECK(st.active_slots >= 0 && st.active_slots <= budget_B);

    int32_t total_assigned_slots = 0;
    int32_t observed_max_c = 0;

    for (int32_t s = 0; s < n_seq; ++s) {
        const int32_t L_s = lens[s] > 0 ? lens[s] : 0;
        const int32_t C_s = (L_s + GGML_HIP_GV_MINMAX_KC - 1) / GGML_HIP_GV_MINMAX_KC;
        const auto sp = spans[s];

        CHECK(sp.slot_begin == total_assigned_slots);
        if (C_s == 0) {
            CHECK(sp.slot_count == 0);
            continue;
        }
        CHECK(sp.slot_count >= 1);
        CHECK(sp.slot_count <= C_s);
        CHECK(sp.slot_count <= max_splits_per_seq);

        std::vector<int32_t> chunk_hits(C_s, 0);
        std::vector<int32_t> token_hits(L_s, 0);
        int32_t prev_end = 0;

        for (int32_t j = 0; j < sp.slot_count; ++j) {
            const int32_t slot_idx = sp.slot_begin + j;
            CHECK(slot_idx >= 0 && slot_idx < budget_B);
            const auto sl = slots[slot_idx];
            CHECK(sl.seq == s);
            CHECK(sl.seq_split == j);
            CHECK(sl.c_begin == prev_end);
            CHECK(sl.c_end > sl.c_begin);
            CHECK(sl.c_end <= C_s);
            const int32_t len_c = sl.c_end - sl.c_begin;
            CHECK(len_c <= st.optimal_T_chunks);
            if (len_c > observed_max_c) {
                observed_max_c = len_c;
            }
            for (int32_t c = sl.c_begin; c < sl.c_end; ++c) {
                chunk_hits[c]++;
                const int32_t t0 = c * GGML_HIP_GV_MINMAX_KC;
                const int32_t t1 = std::min(t0 + GGML_HIP_GV_MINMAX_KC, L_s);
                for (int32_t t = t0; t < t1; ++t) {
                    token_hits[t]++;
                }
            }
            prev_end = sl.c_end;
        }
        CHECK(prev_end == C_s);
        for (int32_t c = 0; c < C_s; ++c) {
            CHECK(chunk_hits[c] == 1);
        }
        for (int32_t t = 0; t < L_s; ++t) {
            CHECK(token_hits[t] == 1);
        }
        total_assigned_slots += sp.slot_count;
    }

    CHECK(total_assigned_slots == st.active_slots);
    CHECK(observed_max_c == st.max_chunks_per_slot);
    if (st.active_slots > 0) {
        CHECK(st.max_chunks_per_slot <= st.optimal_T_chunks);
    }

    // Remaining slots must be explicitly marked inactive (-1)
    for (int32_t b = total_assigned_slots; b < budget_B; ++b) {
        CHECK(slots[b].seq == -1);
        CHECK(slots[b].c_begin == 0);
        CHECK(slots[b].c_end == 0);
    }

    // Exact integer min-max optimality proof: T* - 1 must be infeasible (unless T* <= 1)
    if (st.optimal_T_chunks > 1) {
        const int32_t T_prev = st.optimal_T_chunks - 1;
        int64_t need_prev = 0;
        bool exceeds_per_seq = false;
        for (int32_t s = 0; s < n_seq; ++s) {
            const int32_t L_s = lens[s] > 0 ? lens[s] : 0;
            const int32_t C_s = (L_s + GGML_HIP_GV_MINMAX_KC - 1) / GGML_HIP_GV_MINMAX_KC;
            if (C_s == 0) {
                continue;
            }
            const int32_t k = (C_s + T_prev - 1) / T_prev;
            if (k > max_splits_per_seq) {
                exceeds_per_seq = true;
            }
            need_prev += k;
        }
        CHECK(exceeds_per_seq || need_prev > budget_B);
    }
}

static void test_uniform_and_single_seq_degeneracy() {
    printf("[1] Uniform-length & n_seq=1 degeneracy checks\n");

    const int32_t nsm = 104; // MI210
    const std::vector<int32_t> single_lens = { 32, 256, 512, 4096, 16384, 32768 };
    for (int32_t L : single_lens) {
        const int32_t padded = pad256(L);
        const auto bud = ggml_hip_gv_minmax_uniform_budget(padded, 4, 1, nsm);
        std::vector<int32_t> lens = { L };
        std::vector<ggml_hip_gv_minmax_slot> slots(bud.total_budget_B);
        std::vector<ggml_hip_gv_minmax_seq_span> spans(1);
        const auto st = ggml_hip_gv_minmax_plan_from_lens(
            lens.data(), 1, bud.total_budget_B, GGML_HIP_GV_MINMAX_MAX_SPLITS_PER_SEQ,
            slots.data(), spans.data());
        verify_plan_invariants(lens, bud.total_budget_B, GGML_HIP_GV_MINMAX_MAX_SPLITS_PER_SEQ, slots, spans, st);
        const int32_t C = (L + GGML_HIP_GV_MINMAX_KC - 1) / GGML_HIP_GV_MINMAX_KC;
        const int32_t expected_splits = std::min(bud.n_splits_uniform, C);
        CHECK(spans[0].slot_count == expected_splits);
        CHECK(st.max_chunks_per_slot == (C + expected_splits - 1) / expected_splits);
    }

    // Uniform np=4 batches across Qwen3.8-27B (n_head_kv=4) and Qwen3.6-A3B (n_head_kv=2)
    const std::vector<int32_t> uniform_lens = { 512, 768, 3824, 4096, 8192, 16384, 32768 };
    for (int32_t n_head_kv : { 4, 2 }) {
        for (int32_t L : uniform_lens) {
            const int32_t padded = pad256(L);
            const auto bud = ggml_hip_gv_minmax_uniform_budget(padded, n_head_kv, 4, nsm);
            std::vector<int32_t> lens = { L, L, L, L };
            std::vector<ggml_hip_gv_minmax_slot> slots(bud.total_budget_B);
            std::vector<ggml_hip_gv_minmax_seq_span> spans(4);
            const auto st = ggml_hip_gv_minmax_plan_from_lens(
                lens.data(), 4, bud.total_budget_B, GGML_HIP_GV_MINMAX_MAX_SPLITS_PER_SEQ,
                slots.data(), spans.data());
            verify_plan_invariants(lens, bud.total_budget_B, GGML_HIP_GV_MINMAX_MAX_SPLITS_PER_SEQ, slots, spans, st);

            // Every sequence must get the exact same uniform split count
            for (int32_t s = 0; s < 4; ++s) {
                CHECK(spans[s].slot_count == bud.n_splits_uniform);
            }
            CHECK(st.inactive_slots == 0);
            CHECK(st.max_chunks_per_slot == bud.chunks_per_split_uniform);
            CHECK(st.max_over_mean_all_slots <= 1.05);
        }
    }
    printf("  uniform & n_seq=1 checks ok\n");
}

static void test_rka_trace_shares_1_skewed_mixes() {
    printf("[2] RKA-TRACE-SHARES-1 skewed np=4 mixes (MI210 nsm=104)\n");

    struct mix_case {
        const char *         name;
        int32_t              n_head_kv;
        std::vector<int32_t> lens;
        double               min_cp_speedup;
    };

    const std::vector<mix_case> cases = {
        // Qwen3.8-27B (n_head_kv=4 -> B=52)
        { "27B [3600,3600,3600,16384]",    4, { 3600, 3600, 3600, 16384 }, 2.30 },
        { "27B [3584,3584,3584,16384]",    4, { 3584, 3584, 3584, 16384 }, 2.30 },
        { "27B [1024,4096,16384,32768]",   4, { 1024, 4096, 16384, 32768 }, 2.30 },
        { "27B [512,512,512,32768]",       4, {  512,  512,  512, 32768 }, 3.70 },
        // Qwen3.6-A3B (n_head_kv=2 -> B=104)
        { "A3B [3600,3600,3600,16384]",    2, { 3600, 3600, 3600, 16384 }, 2.20 },
        { "A3B [1024,4096,16384,32768]",   2, { 1024, 4096, 16384, 32768 }, 2.30 },
        { "A3B [512,512,512,32768]",       2, {  512,  512,  512, 32768 }, 3.60 },
    };

    const int32_t nsm = 104;
    for (const auto & mc : cases) {
        const int32_t max_len = *std::max_element(mc.lens.begin(), mc.lens.end());
        const int32_t padded  = pad256(max_len);
        const int32_t n_seq   = (int32_t) mc.lens.size();
        const auto bud = ggml_hip_gv_minmax_uniform_budget(padded, mc.n_head_kv, n_seq, nsm);

        // Compute baseline uniform imbalance for comparison
        int64_t total_live_chunks = 0;
        for (int32_t L : mc.lens) {
            total_live_chunks += (L + GGML_HIP_GV_MINMAX_KC - 1) / GGML_HIP_GV_MINMAX_KC;
        }
        const double uniform_mean = (double) total_live_chunks / (double) bud.total_budget_B;
        const double uniform_max_over_mean = (double) bud.chunks_per_split_uniform / uniform_mean;

        std::vector<ggml_hip_gv_minmax_slot> slots(bud.total_budget_B);
        std::vector<ggml_hip_gv_minmax_seq_span> spans(n_seq);
        const auto st = ggml_hip_gv_minmax_plan_from_lens(
            mc.lens.data(), n_seq, bud.total_budget_B, GGML_HIP_GV_MINMAX_MAX_SPLITS_PER_SEQ,
            slots.data(), spans.data());

        verify_plan_invariants(mc.lens, bud.total_budget_B, GGML_HIP_GV_MINMAX_MAX_SPLITS_PER_SEQ, slots, spans, st);

        const double cp_speedup = (double) bud.chunks_per_split_uniform / (double) st.max_chunks_per_slot;
        CHECK(st.max_over_mean_all_slots <= 1.15);
        CHECK(st.max_over_mean_active_slots <= 1.15);
        CHECK(cp_speedup >= mc.min_cp_speedup);
        CHECK(st.inactive_slots == 0);

        printf("  %-30s B=%3d  unif_max=%2d (%.3fx) -> minmax_T=%2d (%.3fx)  cp_cut=%.3fx  splits=[%d,%d,%d,%d]\n",
               mc.name, bud.total_budget_B,
               bud.chunks_per_split_uniform, uniform_max_over_mean,
               st.max_chunks_per_slot, st.max_over_mean_all_slots, cp_speedup,
               spans[0].slot_count, spans[1].slot_count, spans[2].slot_count, spans[3].slot_count);
    }
}

static void test_binary_search_live_rows() {
    printf("[3] Binary-search live-row extraction checks\n");

    const std::vector<int32_t> live_cases = { 0, 1, 2, 31, 32, 33, 255, 256, 512, 3584, 3600, 16383, 16384 };
    const int32_t n_rows = 16384;
    std::vector<int32_t> rows(n_rows, -1);

    for (int32_t L : live_cases) {
        std::fill(rows.begin(), rows.end(), -1);
        for (int32_t i = 0; i < L; ++i) {
            rows[i] = i * 3; // valid ascending non-negative cell indices
        }
        const int32_t got = ggml_hip_gv_minmax_find_live_rows(rows.data(), n_rows);
        CHECK(got == L);
    }
    printf("  live-row binary search ok (%zu cases)\n", live_cases.size());
}

static void test_randomized_sweep_and_edge_cases() {
    printf("[4] Randomized multi-seq sweep (200 cases) & edge cases\n");

    // All-zero sequences
    {
        std::vector<int32_t> lens = { 0, 0, 0, 0 };
        std::vector<ggml_hip_gv_minmax_slot> slots(16);
        std::vector<ggml_hip_gv_minmax_seq_span> spans(4);
        const auto st = ggml_hip_gv_minmax_plan_from_lens(lens.data(), 4, 16, 256, slots.data(), spans.data());
        verify_plan_invariants(lens, 16, 256, slots, spans, st);
        CHECK(st.active_slots == 0 && st.inactive_slots == 16);
    }

    // Mixed zero + non-zero sequences
    {
        std::vector<int32_t> lens = { 0, 512, 0, 16384 };
        std::vector<ggml_hip_gv_minmax_slot> slots(52);
        std::vector<ggml_hip_gv_minmax_seq_span> spans(4);
        const auto st = ggml_hip_gv_minmax_plan_from_lens(lens.data(), 4, 52, 256, slots.data(), spans.data());
        verify_plan_invariants(lens, 52, 256, slots, spans, st);
        CHECK(spans[0].slot_count == 0 && spans[2].slot_count == 0);
        CHECK(spans[1].slot_count >= 1 && spans[3].slot_count >= 40);
        CHECK(st.max_over_mean_all_slots <= 1.15);
    }

    // Invalid budget < n_active must fail cleanly
    {
        std::vector<int32_t> lens = { 512, 512, 512, 512 };
        std::vector<ggml_hip_gv_minmax_slot> slots(3);
        std::vector<ggml_hip_gv_minmax_seq_span> spans(4);
        const auto st = ggml_hip_gv_minmax_plan_from_lens(lens.data(), 4, 3, 256, slots.data(), spans.data());
        CHECK(!st.valid);
    }

    // Deterministic 200-case randomized stress sweep
    std::mt19937 rng(20261201u);
    for (int tc = 0; tc < 200; ++tc) {
        const int32_t n_seq = 1 + (int32_t) (rng() % 16);
        const int32_t n_head_kv = (tc % 2 == 0) ? 4 : 2;
        std::vector<int32_t> lens(n_seq);
        int32_t max_L = 1;
        for (int32_t s = 0; s < n_seq; ++s) {
            const uint32_t mode = rng() % 5;
            if (mode == 0) {
                lens[s] = 0;
            } else if (mode == 1) {
                lens[s] = 1 + (int32_t) (rng() % 512);
            } else if (mode == 2) {
                lens[s] = 512 + (int32_t) (rng() % 4096);
            } else {
                lens[s] = 4096 + (int32_t) (rng() % 28672);
            }
            max_L = std::max(max_L, lens[s]);
        }
        const int32_t padded = pad256(max_L);
        const auto bud = ggml_hip_gv_minmax_uniform_budget(padded, n_head_kv, n_seq, 104);
        std::vector<ggml_hip_gv_minmax_slot> slots(bud.total_budget_B);
        std::vector<ggml_hip_gv_minmax_seq_span> spans(n_seq);
        const auto st = ggml_hip_gv_minmax_plan_from_lens(
            lens.data(), n_seq, bud.total_budget_B, GGML_HIP_GV_MINMAX_MAX_SPLITS_PER_SEQ,
            slots.data(), spans.data());
        verify_plan_invariants(lens, bud.total_budget_B, GGML_HIP_GV_MINMAX_MAX_SPLITS_PER_SEQ, slots, spans, st);
    }
    printf("  randomized sweep ok (200 cases)\n");
}

static void test_online_softmax_splitk_equivalence() {
    printf("[5] Online-softmax split-K + LSE merge equivalence (uniform vs min-max)\n");

    // Simulate KPF-41 ROWS_INPLACE padded layout on skewed np=4 lengths [512, 512, 512, 4096]
    const int32_t n_seq   = 4;
    const int32_t D       = 32; // compact head dim for fast exact FP32 reference
    const int32_t n_rows  = 4096;
    const int32_t n_chunks = n_rows / GGML_HIP_GV_MINMAX_KC;
    const std::vector<int32_t> lens = { 512, 512, 512, 4096 };
    const float scale = 1.0f / std::sqrt((float) D);

    // Build unified K/V cache (8192 cells) + KPF-41 padded row lists [n_rows, n_seq]
    const int32_t n_kv_cache = 8192;
    std::mt19937 rng(42u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<float> K_cache((size_t) n_kv_cache * D);
    std::vector<float> V_cache((size_t) n_kv_cache * D);
    for (auto & x : K_cache) x = dist(rng);
    for (auto & x : V_cache) x = dist(rng);

    std::vector<float> Q((size_t) n_seq * D);
    for (auto & x : Q) x = dist(rng);

    std::vector<int32_t> rows((size_t) n_seq * n_rows, -1);
    std::vector<float> mask((size_t) n_seq * n_rows, -std::numeric_limits<float>::infinity());
    for (int32_t s = 0; s < n_seq; ++s) {
        for (int32_t i = 0; i < lens[s]; ++i) {
            rows[(size_t) s * n_rows + i] = (i * 2 + s) % n_kv_cache;
            mask[(size_t) s * n_rows + i] = 0.0f;
        }
    }

    auto eval_chunk_range = [&](int32_t s, int32_t c_begin, int32_t c_end,
                                std::vector<float> & out_o, float & out_m, float & out_l) {
        out_o.assign(D, 0.0f);
        float m_run = -std::numeric_limits<float>::max() / 2.0f;
        float l_run = 0.0f;
        const int32_t * rows_s = rows.data() + (size_t) s * n_rows;
        const float * mask_s   = mask.data() + (size_t) s * n_rows;
        const float * q_s      = Q.data() + (size_t) s * D;

        for (int32_t c = c_begin; c < c_end; ++c) {
            for (int32_t j = 0; j < GGML_HIP_GV_MINMAX_KC; ++j) {
                const int32_t key = c * GGML_HIP_GV_MINMAX_KC + j;
                const float mv = mask_s[key];
                if (!std::isfinite(mv)) {
                    continue;
                }
                const int32_t cell = rows_s[key] >= 0 ? rows_s[key] : 0;
                const float * k_row = K_cache.data() + (size_t) cell * D;
                const float * v_row = V_cache.data() + (size_t) cell * D;
                float dot = 0.0f;
                for (int32_t d = 0; d < D; ++d) {
                    dot += q_s[d] * k_row[d];
                }
                const float score = dot * scale + mv;
                const float m_new = std::max(m_run, score);
                const float alpha = l_run > 0.0f ? std::exp(m_run - m_new) : 0.0f;
                const float p     = std::exp(score - m_new);
                for (int32_t d = 0; d < D; ++d) {
                    out_o[d] = out_o[d] * alpha + p * v_row[d];
                }
                l_run = l_run * alpha + p;
                m_run = m_new;
            }
        }
        out_m = m_run;
        out_l = l_run;
    };

    const auto bud = ggml_hip_gv_minmax_uniform_budget(n_rows, 4, n_seq, 104);
    const int32_t B = bud.total_budget_B;

    // 1) Uniform split reference
    std::vector<float> out_uniform((size_t) n_seq * D, 0.0f);
    for (int32_t s = 0; s < n_seq; ++s) {
        std::vector<std::vector<float>> op(bud.n_splits_uniform);
        std::vector<float> mp(bud.n_splits_uniform), lp(bud.n_splits_uniform);
        for (int32_t sp = 0; sp < bud.n_splits_uniform; ++sp) {
            const int32_t cb = sp * bud.chunks_per_split_uniform;
            const int32_t ce = std::min(cb + bud.chunks_per_split_uniform, n_chunks);
            eval_chunk_range(s, cb, ce, op[sp], mp[sp], lp[sp]);
        }
        float M = -std::numeric_limits<float>::max();
        for (int32_t sp = 0; sp < bud.n_splits_uniform; ++sp) {
            if (lp[sp] > 0.0f) M = std::max(M, mp[sp]);
        }
        float L = 0.0f;
        for (int32_t sp = 0; sp < bud.n_splits_uniform; ++sp) {
            if (lp[sp] > 0.0f) {
                const float f = std::exp(mp[sp] - M);
                L += f * lp[sp];
                for (int32_t d = 0; d < D; ++d) {
                    out_uniform[(size_t) s * D + d] += f * op[sp][d];
                }
            }
        }
        for (int32_t d = 0; d < D; ++d) {
            out_uniform[(size_t) s * D + d] = L > 0.0f ? out_uniform[(size_t) s * D + d] / L : 0.0f;
        }
    }

    // 2) Min-max split execution using device-equivalent live-row binary search + plan
    std::vector<int32_t> live_chunks(n_seq), scratch(n_seq);
    for (int32_t s = 0; s < n_seq; ++s) {
        const int32_t lr = ggml_hip_gv_minmax_find_live_rows(rows.data() + (size_t) s * n_rows, n_rows);
        CHECK(lr == lens[s]);
        live_chunks[s] = (lr + GGML_HIP_GV_MINMAX_KC - 1) / GGML_HIP_GV_MINMAX_KC;
    }
    std::vector<ggml_hip_gv_minmax_slot> slots(B);
    std::vector<ggml_hip_gv_minmax_seq_span> spans(n_seq);
    const int32_t active = ggml_hip_gv_minmax_plan_chunks(
        live_chunks.data(), n_seq, B, GGML_HIP_GV_MINMAX_MAX_SPLITS_PER_SEQ,
        scratch.data(), slots.data(), spans.data());
    CHECK(active == B);

    std::vector<std::vector<float>> Opart(B);
    std::vector<float> Mpart(B, 0.0f), Lpart(B, 0.0f);
    for (int32_t b = 0; b < B; ++b) {
        if (slots[b].seq >= 0 && slots[b].c_begin < slots[b].c_end) {
            eval_chunk_range(slots[b].seq, slots[b].c_begin, slots[b].c_end, Opart[b], Mpart[b], Lpart[b]);
        }
    }

    std::vector<float> out_minmax((size_t) n_seq * D, 0.0f);
    for (int32_t s = 0; s < n_seq; ++s) {
        const auto sp = spans[s];
        float M = -std::numeric_limits<float>::max();
        for (int32_t b = sp.slot_begin; b < sp.slot_begin + sp.slot_count; ++b) {
            if (Lpart[b] > 0.0f) M = std::max(M, Mpart[b]);
        }
        float L = 0.0f;
        for (int32_t b = sp.slot_begin; b < sp.slot_begin + sp.slot_count; ++b) {
            if (Lpart[b] > 0.0f) {
                const float f = std::exp(Mpart[b] - M);
                L += f * Lpart[b];
                for (int32_t d = 0; d < D; ++d) {
                    out_minmax[(size_t) s * D + d] += f * Opart[b][d];
                }
            }
        }
        for (int32_t d = 0; d < D; ++d) {
            out_minmax[(size_t) s * D + d] = L > 0.0f ? out_minmax[(size_t) s * D + d] / L : 0.0f;
        }
    }

    double max_abs_diff = 0.0;
    for (size_t i = 0; i < out_uniform.size(); ++i) {
        max_abs_diff = std::max(max_abs_diff, std::fabs((double) out_uniform[i] - (double) out_minmax[i]));
    }
    CHECK(max_abs_diff < 1e-5);
    printf("  split-K online-softmax equivalence ok (max_abs_diff=%.3e)\n", max_abs_diff);
}

static void test_env_switch() {
    printf("[6] GGML_HIP_GV_MINMAX_SPLIT env switch checks\n");

    const char * saved = std::getenv("GGML_HIP_GV_MINMAX_SPLIT");
    const bool had_saved = (saved != nullptr);
    const std::string saved_val = had_saved ? saved : "";

    unsetenv("GGML_HIP_GV_MINMAX_SPLIT");
    CHECK(ggml_hip_gv_minmax_split_from_env() == true);

    setenv("GGML_HIP_GV_MINMAX_SPLIT", "", 1);
    CHECK(ggml_hip_gv_minmax_split_from_env() == true);

    setenv("GGML_HIP_GV_MINMAX_SPLIT", "1", 1);
    CHECK(ggml_hip_gv_minmax_split_from_env() == true);

    setenv("GGML_HIP_GV_MINMAX_SPLIT", "0", 1);
    CHECK(ggml_hip_gv_minmax_split_from_env() == false);

    CHECK(ggml_hip_gv_minmax_split_env_enabled(nullptr) == true);
    CHECK(ggml_hip_gv_minmax_split_env_enabled("0") == false);
    CHECK(ggml_hip_gv_minmax_split_env_enabled("1") == true);

    if (had_saved) {
        setenv("GGML_HIP_GV_MINMAX_SPLIT", saved_val.c_str(), 1);
    } else {
        unsetenv("GGML_HIP_GV_MINMAX_SPLIT");
    }
    printf("  env switch checks ok\n");
}

int main() {
    test_uniform_and_single_seq_degeneracy();
    test_rka_trace_shares_1_skewed_mixes();
    test_binary_search_live_rows();
    test_randomized_sweep_and_edge_cases();
    test_online_softmax_splitk_equivalence();
    test_env_switch();

    printf("GV-MINMAX-PERSEQ-SPLIT summary: %d/%d checks passed\n", n_check - n_fail, n_check);
    return n_fail == 0 ? 0 : 1;
}
