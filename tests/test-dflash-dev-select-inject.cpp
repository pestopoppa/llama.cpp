// test-dflash-dev-select-inject.cpp
// Travelling CPU-only unit test for Q8-SERVED-IDLE-1-DFLASH-DEV-SELECT-AND-INJECT:
//   - Verifies LLAMA_DFLASH_DEV_SELECT env-default logic (unset/""/"auto" -> AUTO default ON when
//     selector_on_gpu && greedy && p_min<=0 && !tree_alts; =0 -> OFF kill-switch; =1 -> FORCE ON).
//   - Verifies dynamic fallback to host lattice in AUTO mode when temperature > 0, p_min > 0,
//     tree_alts/tree_nodes > 0, selector_on_gpu == false, or non-DFlash2 drafters (LiLiCorr/DSpark).
//   - Verifies LLAMA_DFLASH_DEV_INJECT & LLAMA_DFLASH_DEV_INJECT_MULTI env-default logic
//     (MULTI default ON = 1, =0 restricts DFlash2 dev_inject to n_seq == 1; DSpark41 preserves explicit =1).
//   - Verifies multi-ubatch dev_inject slice & seq-contiguity invariants (strict bounds checks and
//     zero cross-slot aliasing across np=1, np=4, partial-slot subsets, and rejected interleaved batches).
//   - Verifies compact nextn output packing across single-ubatch AND multi-ubatch (split_seq np=4)
//     decodes, plus live CPU ggml graph parity of llama_dflash2_dev_select vs host argmax chain
//     across np=1 and np=4 multi-ubatch packing (including heavy tie lattices).
// Runs 100% on CPU (HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="", zero GPU calls).

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama-dflash-select.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond) \
    do { \
        if (cond) { \
            ++g_passed; \
        } else { \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failed; \
        } \
    } while (0)

namespace {

static void test_dev_select_env_and_policy() {
    CHECK(llama_dflash_parse_dev_select_env(nullptr) == LLAMA_DFLASH_DEV_SELECT_AUTO);
    CHECK(llama_dflash_parse_dev_select_env("")      == LLAMA_DFLASH_DEV_SELECT_AUTO);
    CHECK(llama_dflash_parse_dev_select_env("auto")  == LLAMA_DFLASH_DEV_SELECT_AUTO);
    CHECK(llama_dflash_parse_dev_select_env("AUTO")  == LLAMA_DFLASH_DEV_SELECT_AUTO);
    CHECK(llama_dflash_parse_dev_select_env("0")     == LLAMA_DFLASH_DEV_SELECT_OFF);
    CHECK(llama_dflash_parse_dev_select_env("1")     == LLAMA_DFLASH_DEV_SELECT_FORCE);
    CHECK(llama_dflash_parse_dev_select_env("2")     == LLAMA_DFLASH_DEV_SELECT_FORCE);

    // AUTO + selector_on_gpu + greedy + no p_min + no tree -> ON!
    CHECK(llama_dflash_should_dev_select(
            LLAMA_DFLASH_DEV_SELECT_AUTO, true,  true, false, false, 8, 0.0f, 0.0f, false) == true);
    // AUTO + selector on CPU (e.g. GGML_HIP_GET_ROWS_Q4K=0 or CPU-only) -> OFF
    CHECK(llama_dflash_should_dev_select(
            LLAMA_DFLASH_DEV_SELECT_AUTO, false, true, false, false, 8, 0.0f, 0.0f, false) == false);
    // AUTO + sampled temperature > 0 -> safe dynamic fallback to host lattice (no abort!)
    CHECK(llama_dflash_should_dev_select(
            LLAMA_DFLASH_DEV_SELECT_AUTO, true,  true, false, false, 8, 0.6f, 0.0f, false) == false);
    // AUTO + p_min > 0 -> safe dynamic fallback
    CHECK(llama_dflash_should_dev_select(
            LLAMA_DFLASH_DEV_SELECT_AUTO, true,  true, false, false, 8, 0.0f, 0.1f, false) == false);
    // AUTO + tree_alts -> safe dynamic fallback
    CHECK(llama_dflash_should_dev_select(
            LLAMA_DFLASH_DEV_SELECT_AUTO, true,  true, false, false, 8, 0.0f, 0.0f, true)  == false);
    // Explicit OFF kill-switch (=0) -> ALWAYS OFF even when selector_on_gpu
    CHECK(llama_dflash_should_dev_select(
            LLAMA_DFLASH_DEV_SELECT_OFF,  true,  true, false, false, 8, 0.0f, 0.0f, false) == false);
    // Explicit FORCE (=1) -> ON even if selector_on_gpu == false
    CHECK(llama_dflash_should_dev_select(
            LLAMA_DFLASH_DEV_SELECT_FORCE, false, true, false, false, 8, 0.0f, 0.0f, false) == true);
    // Block size <= 1 or non-DFlash2 (LiLiCorr / DSpark) -> ALWAYS OFF
    CHECK(llama_dflash_should_dev_select(
            LLAMA_DFLASH_DEV_SELECT_FORCE, true,  true,  false, false, 1, 0.0f, 0.0f, false) == false);
    CHECK(llama_dflash_should_dev_select(
            LLAMA_DFLASH_DEV_SELECT_FORCE, true,  false, false, false, 8, 0.0f, 0.0f, false) == false);
    CHECK(llama_dflash_should_dev_select(
            LLAMA_DFLASH_DEV_SELECT_FORCE, true,  true,  true,  false, 8, 0.0f, 0.0f, false) == false);
    CHECK(llama_dflash_should_dev_select(
            LLAMA_DFLASH_DEV_SELECT_FORCE, true,  true,  false, true,  8, 0.0f, 0.0f, false) == false);
}

static void test_dev_inject_env_and_multi_policy() {
    CHECK(llama_dflash_parse_dev_inject_env(nullptr) == LLAMA_DFLASH_DEV_INJECT_AUTO);
    CHECK(llama_dflash_parse_dev_inject_env("")      == LLAMA_DFLASH_DEV_INJECT_AUTO);
    CHECK(llama_dflash_parse_dev_inject_env("auto")  == LLAMA_DFLASH_DEV_INJECT_AUTO);
    CHECK(llama_dflash_parse_dev_inject_env("0")     == LLAMA_DFLASH_DEV_INJECT_OFF);
    CHECK(llama_dflash_parse_dev_inject_env("1")     == LLAMA_DFLASH_DEV_INJECT_FORCE);

    // LLAMA_DFLASH_DEV_INJECT_MULTI: default ON (=1), kill-switch =0
    CHECK(llama_dflash_parse_dev_inject_multi_env(nullptr) == true);
    CHECK(llama_dflash_parse_dev_inject_multi_env("")      == true);
    CHECK(llama_dflash_parse_dev_inject_multi_env("1")     == true);
    CHECK(llama_dflash_parse_dev_inject_multi_env("0")     == false);

    // DFlash2 AUTO + selector_on_gpu: ON for np=1 and np=4 (when MULTI=1)
    CHECK(llama_dflash_should_dev_inject(
            LLAMA_DFLASH_DEV_INJECT_AUTO, true, true, true, false, false, false, 1) == true);
    CHECK(llama_dflash_should_dev_inject(
            LLAMA_DFLASH_DEV_INJECT_AUTO, true, true, true, false, false, false, 4) == true);
    // DFlash2 AUTO + selector_on_gpu + MULTI=0 kill-switch: ON for np=1, OFF for np=4
    CHECK(llama_dflash_should_dev_inject(
            LLAMA_DFLASH_DEV_INJECT_AUTO, false, true, true, false, false, false, 1) == true);
    CHECK(llama_dflash_should_dev_inject(
            LLAMA_DFLASH_DEV_INJECT_AUTO, false, true, true, false, false, false, 4) == false);
    // DFlash2 AUTO + selector_on_gpu=false (CPU-only): OFF
    CHECK(llama_dflash_should_dev_inject(
            LLAMA_DFLASH_DEV_INJECT_AUTO, true, false, true, false, false, false, 1) == false);
    CHECK(llama_dflash_should_dev_inject(
            LLAMA_DFLASH_DEV_INJECT_AUTO, true, false, true, false, false, false, 4) == false);
    // DFlash2 OFF (=0): ALWAYS OFF
    CHECK(llama_dflash_should_dev_inject(
            LLAMA_DFLASH_DEV_INJECT_OFF,  true, true, true, false, false, false, 1) == false);
    CHECK(llama_dflash_should_dev_inject(
            LLAMA_DFLASH_DEV_INJECT_OFF,  true, true, true, false, false, false, 4) == false);
    // DFlash2 FORCE (=1): ON for np=1; ON for np=4 iff MULTI=1
    CHECK(llama_dflash_should_dev_inject(
            LLAMA_DFLASH_DEV_INJECT_FORCE, true,  false, true, false, false, false, 1) == true);
    CHECK(llama_dflash_should_dev_inject(
            LLAMA_DFLASH_DEV_INJECT_FORCE, true,  false, true, false, false, false, 4) == true);
    CHECK(llama_dflash_should_dev_inject(
            LLAMA_DFLASH_DEV_INJECT_FORCE, false, false, true, false, false, false, 4) == false);
    // DSpark41 DF2-SINGLE-SYNC-RING-1: AUTO enables single-slot (and multi-slot when MULTI=1),
    // OFF (=0) cleanly disables, FORCE (=1) enables regardless.
    CHECK(llama_dflash_should_dev_inject(
            LLAMA_DFLASH_DEV_INJECT_AUTO,  true,  true, false, false, true, true, 1) == true);
    CHECK(llama_dflash_should_dev_inject(
            LLAMA_DFLASH_DEV_INJECT_AUTO,  true,  true, false, false, true, true, 4) == true);
    CHECK(llama_dflash_should_dev_inject(
            LLAMA_DFLASH_DEV_INJECT_AUTO,  false, true, false, false, true, true, 4) == false);
    CHECK(llama_dflash_should_dev_inject(
            LLAMA_DFLASH_DEV_INJECT_OFF,   true,  true, false, false, true, true, 1) == false);
    CHECK(llama_dflash_should_dev_inject(
            LLAMA_DFLASH_DEV_INJECT_FORCE, true,  true, false, false, true, true, 4) == true);
    // LiLiCorr -> ALWAYS OFF
    CHECK(llama_dflash_should_dev_inject(
            LLAMA_DFLASH_DEV_INJECT_FORCE, true, true, true, true, false, false, 1) == false);
}

static void test_multi_slot_offset_and_bounds() {
    // 1. Valid contiguous multi-slot slices (4 slots with unequal accepted counts: 3, 8, 2, 5 => 18 rows)
    const int64_t encoded = 18;
    const int64_t cap     = 512;
    const int64_t slot_lens[4] = { 3, 8, 2, 5 };
    int64_t prev = 0;
    for (int s = 0; s < 4; ++s) {
        int64_t row_off = -1;
        CHECK(llama_dflash_dev_inject_ubatch_slice(prev, slot_lens[s], encoded, cap, row_off) == true);
        CHECK(row_off == prev);
        prev += slot_lens[s];
    }
    CHECK(prev == encoded);

    // 2. Out-of-bounds ubatch slice -> rejected
    int64_t bad_off = -1;
    CHECK(llama_dflash_dev_inject_ubatch_slice(18, 1, encoded, cap, bad_off) == false);
    CHECK(llama_dflash_dev_inject_ubatch_slice(15, 4, encoded, cap, bad_off) == false);
    CHECK(llama_dflash_dev_inject_ubatch_slice(-1, 1, encoded, cap, bad_off) == false);
    CHECK(llama_dflash_dev_inject_ubatch_slice(0,  0, encoded, cap, bad_off) == false);
    CHECK(llama_dflash_dev_inject_ubatch_slice(0,  8, 600,     cap, bad_off) == false);

    // 3. Seq-contiguity validator (prevents split_seq reordering / cross-slot aliasing)
    const int32_t seq_contig_full[]    = { 0, 0, 0, 1, 1, 2, 3, 3, 3 };
    const int32_t seq_contig_sparse[]  = { 0, 0, 2, 2, 2, 3 }; // slot 1 inactive
    const int32_t seq_contig_single[]  = { 2, 2, 2, 2 };
    const int32_t seq_interleaved_a[]  = { 0, 1, 0 };
    const int32_t seq_interleaved_b[]  = { 0, 0, 1, 2, 2, 1 };
    CHECK(llama_dflash_dev_inject_seq_contiguous(seq_contig_full,   9) == true);
    CHECK(llama_dflash_dev_inject_seq_contiguous(seq_contig_sparse, 6) == true);
    CHECK(llama_dflash_dev_inject_seq_contiguous(seq_contig_single, 4) == true);
    CHECK(llama_dflash_dev_inject_seq_contiguous(nullptr,           0) == true);
    CHECK(llama_dflash_dev_inject_seq_contiguous(seq_interleaved_a, 3) == false);
    CHECK(llama_dflash_dev_inject_seq_contiguous(seq_interleaved_b, 6) == false);
    CHECK(llama_dflash_dev_inject_seq_contiguous(nullptr,           2) == false);

    // 4. Compact nextn offset math: multi-ubatch split_seq (np=4, bs=8, n_embd=5120) vs full lattice
    const uint32_t n_embd = 5120;
    const size_t buf_floats = static_cast<size_t>(n_embd) * 32; // n_batch=32
    size_t prev_f = 0;
    for (int blk = 0; blk < 4; ++blk) {
        size_t dst_off = 999999;
        size_t copy_f  = 0;
        const size_t compact_bytes = 7u * sizeof(float); // [block_size-1=7, n_blocks=1]
        CHECK(llama_dflash_dev_select_nextn_offset(
                prev_f, blk * 8, n_embd, 8, compact_bytes, buf_floats, dst_off, copy_f) == true);
        CHECK(dst_off == static_cast<size_t>(blk) * 7u);
        CHECK(copy_f  == 7u);
        prev_f += copy_f;
    }
    CHECK(prev_f == 28u);

    // Single-ubatch np=4 compact ([7, 4] = 28 floats)
    {
        size_t dst_off = 999999;
        size_t copy_f  = 0;
        CHECK(llama_dflash_dev_select_nextn_offset(
                0, 0, n_embd, 32, 28u * sizeof(float), buf_floats, dst_off, copy_f) == true);
        CHECK(dst_off == 0u);
        CHECK(copy_f  == 28u);
    }

    // Full-width lattice across 4 ubatches: offset stays token_offset * n_embd
    for (int blk = 0; blk < 4; ++blk) {
        size_t dst_off = 999999;
        size_t copy_f  = 0;
        const size_t full_bytes = 8u * n_embd * sizeof(float);
        CHECK(llama_dflash_dev_select_nextn_offset(
                static_cast<size_t>(blk) * 8u * n_embd, blk * 8, n_embd, 8, full_bytes, buf_floats, dst_off, copy_f) == true);
        CHECK(dst_off == static_cast<size_t>(blk) * 8u * n_embd);
        CHECK(copy_f  == 8u * n_embd);
    }

    // Out-of-bounds compact copy rejected
    {
        size_t dst_off = 0, copy_f = 0;
        CHECK(llama_dflash_dev_select_nextn_offset(
                buf_floats - 3, 0, n_embd, 8, 7u * sizeof(float), buf_floats, dst_off, copy_f) == false);
    }
}

static std::vector<int> host_chain_ref(const std::vector<float> & lat, int n_embd, int top_k, int bs, int blk) {
    std::vector<int> out;
    int predecessor = 0;
    for (int i = 1; i < bs; ++i) {
        const float * row    = lat.data() + static_cast<size_t>(blk * bs + i) * n_embd;
        const float * scores = row + top_k + static_cast<size_t>(predecessor) * top_k;
        predecessor = static_cast<int>(std::distance(scores, std::max_element(scores, scores + top_k)));
        out.push_back(static_cast<int>(row[predecessor]));
    }
    return out;
}

static void test_dev_select_multi_ubatch_cpu_parity() {
    ggml_backend_t be = ggml_backend_cpu_init();
    CHECK(be != nullptr);

    const int n_embd = 256;
    const int top_k  = 8;
    const int bs     = 8;
    const int nb     = 4; // np=4

    std::mt19937 rng(20261201u);
    std::uniform_int_distribution<int> tid(0, 248319);
    std::uniform_int_distribution<int> lv(0, 2); // induces ties to exercise lowest-index tie-breaking

    std::vector<float> lat(static_cast<size_t>(n_embd) * bs * nb, 0.0f);
    for (int r = 0; r < bs * nb; ++r) {
        if (r % bs == 0) continue;
        float * row = lat.data() + static_cast<size_t>(r) * n_embd;
        for (int k = 0; k < top_k; ++k) row[k] = static_cast<float>(tid(rng));
        for (int k = 0; k < top_k * top_k; ++k) row[top_k + k] = static_cast<float>(lv(rng)) - 1.0f;
    }

    // 1. Single-ubatch np=4 (kv_unified=true)
    std::vector<float> single_out(static_cast<size_t>(nb * (bs - 1)), -1.0f);
    {
        ggml_init_params ip = { ggml_tensor_overhead() * 512 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * t   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, bs * nb);
        ggml_tensor * out = llama_dflash2_dev_select(ctx, t, top_k, bs, nb);
        ggml_cgraph * gf  = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        ggml_backend_tensor_set(t, lat.data(), 0, ggml_nbytes(t));
        CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out, single_out.data(), 0, ggml_nbytes(out));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // 2. Multi-ubatch split_seq np=4 (kv_unified=false): 4 ubatches of 1 block packed via nextn offset helper
    std::vector<float> embd_nextn(static_cast<size_t>(n_embd) * bs * nb, -999.0f);
    size_t prev_f = 0;
    for (int blk = 0; blk < nb; ++blk) {
        ggml_init_params ip = { ggml_tensor_overhead() * 512 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * t   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, bs);
        ggml_tensor * out = llama_dflash2_dev_select(ctx, t, top_k, bs, 1);
        ggml_cgraph * gf  = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        ggml_backend_tensor_set(t, lat.data() + static_cast<size_t>(blk * bs) * n_embd, 0, ggml_nbytes(t));
        CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);

        size_t dst_off = 0, copy_f = 0;
        CHECK(llama_dflash_dev_select_nextn_offset(
                prev_f, blk * bs, n_embd, bs, ggml_nbytes(out), embd_nextn.size(), dst_off, copy_f) == true);
        ggml_backend_tensor_get(out, embd_nextn.data() + dst_off, 0, copy_f * sizeof(float));
        prev_f += copy_f;

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // Both single-ubatch and multi-ubatch packed outputs must match host_chain_ref bit-for-bit!
    for (int blk = 0; blk < nb; ++blk) {
        const auto ref = host_chain_ref(lat, n_embd, top_k, bs, blk);
        for (int i = 0; i < bs - 1; ++i) {
            const size_t idx = static_cast<size_t>(blk) * (bs - 1) + i;
            CHECK(static_cast<int>(single_out[idx]) == ref[static_cast<size_t>(i)]);
            CHECK(static_cast<int>(embd_nextn[idx]) == ref[static_cast<size_t>(i)]);
        }
    }

    ggml_backend_free(be);
}

} // namespace

int main() {
    test_dev_select_env_and_policy();
    test_dev_inject_env_and_multi_policy();
    test_multi_slot_offset_and_bounds();
    test_dev_select_multi_ubatch_cpu_parity();

    printf("test-dflash-dev-select-inject: passed=%d failed=%d\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
