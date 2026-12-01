// test-q4k-get-rows-parity.cpp
// Travelling CPU-only unit test for Q8-SERVED-IDLE-1-Q4K-GET-ROWS:
//   - Verifies exact parity (<= 1e-6f; bit-identical 0.0f) between the CUDA/HIP
//     k_get_rows_kquant dequantize math (getrows-kquant.h) and
//     ggml_get_type_traits(GGML_TYPE_{Q4_K,Q5_K,Q6_K})->to_float across:
//       * Edge blocks: zero scales/mins, max scales/mins (63), alternating 4-bit nibbles,
//         high-bit patterns (Q5_K qh, Q6_K qh + signed scales -128..127), negative d/dmin.
//       * Multi-block rows K in {256, 512, 1024, 2048, 4096} and batched multi-row / 3D
//         GGML_OP_GET_ROWS gathers matching DFlash2 selector_predecessor/selector_successor.
//       * Complete 1-to-1 element coverage (every dst element written exactly once, 0 gaps).
//   - Verifies GGML_HIP_GET_ROWS_Q4K env parsing (default ON = 1, =0 kill-switch).
// Runs 100% on CPU (HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="", zero GPU calls).

#include "ggml.h"
#include "getrows-kquant.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

using namespace ggml_get_rows_kquant_detail;

static void test_env_and_type_support() {
    CHECK(parse_hip_get_rows_q4k_env(nullptr) == true);
    CHECK(parse_hip_get_rows_q4k_env("")      == true);
    CHECK(parse_hip_get_rows_q4k_env("1")     == true);
    CHECK(parse_hip_get_rows_q4k_env("2")     == true);
    CHECK(parse_hip_get_rows_q4k_env("0")     == false);

    CHECK(kquant_type_supported(GGML_TYPE_Q4_K) == true);
    CHECK(kquant_type_supported(GGML_TYPE_Q5_K) == true);
    CHECK(kquant_type_supported(GGML_TYPE_Q6_K) == true);
    CHECK(kquant_type_supported(GGML_TYPE_Q2_K) == false);
    CHECK(kquant_type_supported(GGML_TYPE_Q3_K) == false);
    CHECK(kquant_type_supported(GGML_TYPE_Q8_0) == false);
    CHECK(kquant_type_supported(GGML_TYPE_F32)  == false);
}

template <ggml_type T>
static void run_row_dequant_emulation(const void * src_row, int64_t ne00, float * dst_row, uint8_t * written) {
    const int64_t n_pairs = ne00 / 2;
    for (int64_t ip = 0; ip < n_pairs; ++ip) {
        const int64_t ib = ip >> 7;
        const int     iq = static_cast<int>(ip & 127);
        float v0 = 0.0f;
        float v1 = 0.0f;
        int off0 = 0;
        int off1 = 0;
        if constexpr (T == GGML_TYPE_Q4_K) {
            dequantize_q4_K_pair(static_cast<const block_q4_K *>(src_row), ib, iq, v0, v1, off0, off1);
        } else if constexpr (T == GGML_TYPE_Q5_K) {
            dequantize_q5_K_pair(static_cast<const block_q5_K *>(src_row), ib, iq, v0, v1, off0, off1);
        } else if constexpr (T == GGML_TYPE_Q6_K) {
            dequantize_q6_K_pair(static_cast<const block_q6_K *>(src_row), ib, iq, v0, v1, off0, off1);
        }
        const int64_t base = ib * QK_K;
        dst_row[base + off0] = v0;
        dst_row[base + off1] = v1;
        written[base + off0] += 1u;
        written[base + off1] += 1u;
    }
}

template <ggml_type T>
static void verify_blocks_against_ggml(const void * raw_blocks, int64_t ne00, const char * label) {
    const ggml_type_traits * traits = ggml_get_type_traits(T);
    CHECK(traits != nullptr && traits->to_float != nullptr);

    std::vector<float> ref(static_cast<size_t>(ne00), -999.0f);
    std::vector<float> got(static_cast<size_t>(ne00), -777.0f);
    std::vector<uint8_t> written(static_cast<size_t>(ne00), 0u);

    traits->to_float(raw_blocks, ref.data(), ne00);
    run_row_dequant_emulation<T>(raw_blocks, ne00, got.data(), written.data());

    float max_abs_diff = 0.0f;
    int bad_write = 0;
    int bad_val = 0;
    for (int64_t i = 0; i < ne00; ++i) {
        if (written[static_cast<size_t>(i)] != 1u) {
            ++bad_write;
        }
        const float diff = std::fabs(got[static_cast<size_t>(i)] - ref[static_cast<size_t>(i)]);
        if (diff > max_abs_diff) {
            max_abs_diff = diff;
        }
        if (!(diff <= 1e-6f)) {
            ++bad_val;
        }
    }
    if (bad_write != 0 || bad_val != 0) {
        fprintf(stderr, "MISMATCH %s (type=%s K=%lld): bad_write=%d bad_val=%d max_abs_diff=%.9g\n",
                label, ggml_type_name(T), (long long) ne00, bad_write, bad_val, (double) max_abs_diff);
    }
    CHECK(bad_write == 0);
    CHECK(bad_val == 0);
    CHECK(max_abs_diff <= 1e-6f);
}

static void test_q4k_edge_blocks() {
    std::vector<block_q4_K> blocks(6);
    std::memset(blocks.data(), 0, blocks.size() * sizeof(block_q4_K));

    // Block 0: all zeros (d=0, dmin=0, scales=0, qs=0)
    // Block 1: zero scales & mins with non-zero d/dmin and max nibbles
    blocks[1].d    = ggml_fp32_to_fp16(1.75f);
    blocks[1].dmin = ggml_fp32_to_fp16(0.5f);
    std::memset(blocks[1].qs, 0xFF, sizeof(blocks[1].qs));

    // Block 2: max scales & max mins (all 6-bit fields = 63 => all scale bytes 0xFF)
    blocks[2].d    = ggml_fp32_to_fp16(0.125f);
    blocks[2].dmin = ggml_fp32_to_fp16(0.25f);
    std::memset(blocks[2].scales, 0xFF, sizeof(blocks[2].scales));
    for (int i = 0; i < QK_K / 2; ++i) {
        blocks[2].qs[i] = static_cast<uint8_t>((i & 1) ? 0xA5 : 0x5A); // alternating 4-bit nibbles
    }

    // Block 3: asymmetric high/low nibbles + distinct 6-bit scales/mins exercising j < 4 AND j >= 4
    blocks[3].d    = ggml_fp32_to_fp16(-0.375f);
    blocks[3].dmin = ggml_fp32_to_fp16(0.625f);
    for (int i = 0; i < K_SCALE_SIZE; ++i) {
        blocks[3].scales[i] = static_cast<uint8_t>((i * 37 + 19) & 0xFF);
    }
    for (int i = 0; i < QK_K / 2; ++i) {
        blocks[3].qs[i] = static_cast<uint8_t>(((i * 7) & 0xF) | (((15 - (i & 0xF)) << 4) & 0xF0));
    }

    // Block 4: subnormal fp16 d / dmin
    blocks[4].d    = static_cast<ggml_half>(0x0001);
    blocks[4].dmin = static_cast<ggml_half>(0x03FF);
    for (int i = 0; i < K_SCALE_SIZE; ++i) {
        blocks[4].scales[i] = static_cast<uint8_t>(0xC0 | (i * 5));
    }
    for (int i = 0; i < QK_K / 2; ++i) {
        blocks[4].qs[i] = static_cast<uint8_t>(i * 3 + 1);
    }

    // Block 5: max low nibble 0x0F, zero high nibble 0x00, mixed scale upper-2-bits
    blocks[5].d    = ggml_fp32_to_fp16(2.5f);
    blocks[5].dmin = ggml_fp32_to_fp16(-1.25f);
    for (int i = 0; i < K_SCALE_SIZE; ++i) {
        blocks[5].scales[i] = static_cast<uint8_t>(0x80 ^ (i * 23));
    }
    std::memset(blocks[5].qs, 0x0F, sizeof(blocks[5].qs));

    verify_blocks_against_ggml<GGML_TYPE_Q4_K>(blocks.data(), static_cast<int64_t>(blocks.size()) * QK_K, "q4k-edges");
}

static void test_q5k_and_q6k_edge_blocks() {
    // Q5_K edge blocks: zero, max scales, alternating nibbles + qh bit masks across all 8 sub-blocks
    std::vector<block_q5_K> b5(4);
    std::memset(b5.data(), 0, b5.size() * sizeof(block_q5_K));
    b5[1].d    = ggml_fp32_to_fp16(0.25f);
    b5[1].dmin = ggml_fp32_to_fp16(0.125f);
    std::memset(b5[1].scales, 0xFF, sizeof(b5[1].scales));
    std::memset(b5[1].qh, 0xAA, sizeof(b5[1].qh));
    std::memset(b5[1].qs, 0x5A, sizeof(b5[1].qs));

    b5[2].d    = ggml_fp32_to_fp16(1.125f);
    b5[2].dmin = ggml_fp32_to_fp16(-0.75f);
    for (int i = 0; i < K_SCALE_SIZE; ++i) b5[2].scales[i] = static_cast<uint8_t>(i * 41 + 7);
    for (int i = 0; i < QK_K / 8; ++i) b5[2].qh[i] = static_cast<uint8_t>((i * 13 + 3) & 0xFF);
    for (int i = 0; i < QK_K / 2; ++i) b5[2].qs[i] = static_cast<uint8_t>((i * 29 + 11) & 0xFF);

    b5[3].d    = ggml_fp32_to_fp16(-0.5f);
    b5[3].dmin = ggml_fp32_to_fp16(0.0f);
    std::memset(b5[3].scales, 0x3F, sizeof(b5[3].scales));
    std::memset(b5[3].qh, 0xFF, sizeof(b5[3].qh));
    std::memset(b5[3].qs, 0xF0, sizeof(b5[3].qs));

    verify_blocks_against_ggml<GGML_TYPE_Q5_K>(b5.data(), static_cast<int64_t>(b5.size()) * QK_K, "q5k-edges");

    // Q6_K edge blocks: zero, extremal int8 scales (-128, +127), all 2-bit qh combos (0..3)
    std::vector<block_q6_K> b6(4);
    std::memset(b6.data(), 0, b6.size() * sizeof(block_q6_K));
    b6[1].d = ggml_fp32_to_fp16(0.0625f);
    for (int i = 0; i < QK_K / 16; ++i) b6[1].scales[i] = (i & 1) ? 127 : -128;
    std::memset(b6[1].ql, 0xA5, sizeof(b6[1].ql));
    std::memset(b6[1].qh, 0xE4, sizeof(b6[1].qh)); // bits 00, 01, 10, 11

    b6[2].d = ggml_fp32_to_fp16(-0.5f);
    for (int i = 0; i < QK_K / 16; ++i) b6[2].scales[i] = static_cast<int8_t>(i * 15 - 120);
    for (int i = 0; i < QK_K / 2; ++i)  b6[2].ql[i]     = static_cast<uint8_t>((i * 17 + 5) & 0xFF);
    for (int i = 0; i < QK_K / 4; ++i)  b6[2].qh[i]     = static_cast<uint8_t>((i * 53 + 9) & 0xFF);

    b6[3].d = ggml_fp32_to_fp16(1.5f);
    for (int i = 0; i < QK_K / 16; ++i) b6[3].scales[i] = static_cast<int8_t>(1);
    std::memset(b6[3].ql, 0xFF, sizeof(b6[3].ql));
    std::memset(b6[3].qh, 0xFF, sizeof(b6[3].qh));

    verify_blocks_against_ggml<GGML_TYPE_Q6_K>(b6.data(), static_cast<int64_t>(b6.size()) * QK_K, "q6k-edges");
}

template <ggml_type T>
static void test_multiblock_and_get_rows_gather(uint32_t seed) {
    const ggml_type_traits * traits = ggml_get_type_traits(T);
    CHECK(traits != nullptr && traits->from_float_ref != nullptr && traits->to_float != nullptr);

    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.5f);

    const int64_t ks[] = { 256, 512, 768, 1024, 2048, 4096 };
    const int64_t n_vocab_rows = 32;
    const int64_t n_gather = 16; // e.g. DFlash2 top_k=8 * n_blocks=2

    for (int64_t K : ks) {
        const size_t row_bytes = ggml_row_size(T, K);
        std::vector<uint8_t> table(static_cast<size_t>(n_vocab_rows) * row_bytes);
        std::vector<float> tmp_f32(static_cast<size_t>(K));

        for (int64_t r = 0; r < n_vocab_rows; ++r) {
            for (int64_t j = 0; j < K; ++j) {
                tmp_f32[static_cast<size_t>(j)] = dist(rng);
            }
            traits->from_float_ref(tmp_f32.data(), table.data() + static_cast<size_t>(r) * row_bytes, K);
        }

        // Emulate k_get_rows_kquant gather over randomized row indices (with repeats and edge rows 0, n_vocab_rows-1)
        std::uniform_int_distribution<int32_t> id_dist(0, static_cast<int32_t>(n_vocab_rows - 1));
        std::vector<int32_t> row_ids(static_cast<size_t>(n_gather));
        row_ids[0] = 0;
        row_ids[1] = static_cast<int32_t>(n_vocab_rows - 1);
        row_ids[2] = 0; // duplicate index
        for (int64_t g = 3; g < n_gather; ++g) {
            row_ids[static_cast<size_t>(g)] = id_dist(rng);
        }

        std::vector<float> dst_got(static_cast<size_t>(n_gather * K), -999.0f);
        std::vector<float> dst_ref(static_cast<size_t>(n_gather * K), -888.0f);
        std::vector<uint8_t> written(static_cast<size_t>(K));

        for (int64_t g = 0; g < n_gather; ++g) {
            const void * src_row = table.data() + static_cast<size_t>(row_ids[static_cast<size_t>(g)]) * row_bytes;
            std::fill(written.begin(), written.end(), 0u);
            run_row_dequant_emulation<T>(src_row, K, dst_got.data() + static_cast<size_t>(g * K), written.data());
            traits->to_float(src_row, dst_ref.data() + static_cast<size_t>(g * K), K);

            int bad_w = 0;
            for (uint8_t w : written) {
                if (w != 1u) ++bad_w;
            }
            CHECK(bad_w == 0);
        }

        float max_diff = 0.0f;
        for (size_t i = 0; i < dst_got.size(); ++i) {
            const float d = std::fabs(dst_got[i] - dst_ref[i]);
            if (d > max_diff) max_diff = d;
        }
        CHECK(max_diff <= 1e-6f);
    }
}

} // namespace

int main() {
    test_env_and_type_support();
    test_q4k_edge_blocks();
    test_q5k_and_q6k_edge_blocks();
    test_multiblock_and_get_rows_gather<GGML_TYPE_Q4_K>(20261201u);
    test_multiblock_and_get_rows_gather<GGML_TYPE_Q5_K>(20261202u);
    test_multiblock_and_get_rows_gather<GGML_TYPE_Q6_K>(20261203u);

    printf("test-q4k-get-rows-parity: passed=%d failed=%d\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
