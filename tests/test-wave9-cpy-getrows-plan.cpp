// Travelling CPU unit test for CUDA-CPY-STRIDED-TRANSPOSE-AND-GETROWS-SMALLROW (Stage-4 Wave 9):
// Verifies:
//   1. Strided 2D transpose eligibility (cpy_can_be_transposed_strided) on classic packed tensors,
//      Inkling-2 dynamic conv window [1024, 512, 1, 1] with strided nb00=2060 & nb02=2109440,
//      multi-matrix strided nb02 (ne02 > 1), and fail-closed guards (unaligned, non-contiguous dst,
//      ne03 > 1, nb01 != elem_sz, nb02 < ne00*ne01*elem_sz).
//   2. Bit-exact CPU emulation of strided cpy_scalar_transpose vs ggml 3D stride indexing.
//   3. Small-row get_rows packing planner (plan_getrows_smallrow) for ne00 <= 64:
//      - float4 aligned path (ne00=24 -> cols=8, rows=32 -> 75% util; ne00=16/32/64 -> 100% util)
//      - scalar unaligned / non-multiple-of-4 / non-F32 path (ne00=24 -> cols=32, rows=8 -> 75% util)
//      - ne00 > 64 or ne10 <= 1 stays on existing path
//   4. Bit-exact CPU emulation of k_get_rows_float_small (both float4 and scalar paths).

#include "wave9-cpy-getrows-plan.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace ggml_wave9_cpy_getrows_detail;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do {                                                \
    if (cond) {                                                              \
        ++g_pass;                                                            \
    } else {                                                                 \
        ++g_fail;                                                            \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
    }                                                                        \
} while (0)

static void test_cpy_strided_transpose_eligibility() {
    // 1. Classic packed transpose: ne=[1024, 512, 4, 1], nb=[2048, 4, 2097152]
    CHECK(cpy_can_be_transposed_strided(1024, 512, 4, 1, 2048, 4, 2097152, 4, true),
          "classic packed F32 transpose allowed");

    // 2. Inkling-2 dynamic conv window (RC2): ne=[1024, 512, 1, 1], nb=[2060, 4, 2109440]
    CHECK(cpy_can_be_transposed_strided(1024, 512, 1, 1, 2060, 4, 2109440, 4, true),
          "Inkling-2 strided dynamic conv window allowed");

    // 3. Multi-matrix strided nb02: ne=[64, 32, 4, 1], nb00=36*4=144, nb02=64*36*4=9216
    CHECK(cpy_can_be_transposed_strided(64, 32, 4, 1, 144, 4, 9216, 4, true),
          "multi-matrix strided nb00/nb02 allowed");

    // 4. Fail-closed guards
    CHECK(!cpy_can_be_transposed_strided(1024, 512, 1, 1, 2060, 4, 2109440, 4, false),
          "non-contiguous dst rejected");
    CHECK(!cpy_can_be_transposed_strided(1024, 512, 1, 2, 2060, 4, 2109440, 4, true),
          "ne03 > 1 rejected");
    CHECK(!cpy_can_be_transposed_strided(1024, 512, 1, 1, 2060, 8, 2109440, 4, true),
          "nb01 != elem_sz rejected");
    CHECK(!cpy_can_be_transposed_strided(1024, 512, 1, 1, 2062, 4, 2109440, 4, true),
          "nb00 not multiple of elem_sz rejected");
    CHECK(!cpy_can_be_transposed_strided(1024, 512, 1, 1, 2060, 4, 2109442, 4, true),
          "nb02 not multiple of elem_sz rejected");
    CHECK(!cpy_can_be_transposed_strided(1024, 512, 1, 1, 2044, 4, 2109440, 4, true),
          "nb00 < ne01*elem_sz rejected");
    CHECK(!cpy_can_be_transposed_strided(1024, 512, 1, 1, 2060, 4, 2097148, 4, true),
          "nb02 < ne00*ne01*elem_sz rejected");
    CHECK(!cpy_can_be_transposed_strided(64, 32, 4, 1, 9216, 4, 8192, 4, true),
          "ne02 > 1 with nb00 > nb02 strided rejected");
}

static void test_cpy_strided_transpose_parity() {
    // Emulate strided cpy_scalar_transpose on ne=[37, 29, 3, 1] with padded row stride 33 and matrix stride 37*33+17
    const int64_t ne00 = 37, ne01 = 29, ne02 = 3;
    const int64_t src_s0 = 33;
    const int64_t src_s2 = ne00 * src_s0 + 17;
    const int64_t nb00 = src_s0 * (int64_t) sizeof(float);
    const int64_t nb02 = src_s2 * (int64_t) sizeof(float);
    CHECK(cpy_can_be_transposed_strided(ne00, ne01, ne02, 1, nb00, sizeof(float), nb02, sizeof(float), true),
          "strided parity test shape eligible");

    std::vector<float> src((size_t) (ne02 * src_s2), 0.0f);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = (float) ((int) i * 13 - 7) * 0.01f;
    }

    const int64_t n = ne00 * ne01;
    std::vector<float> dst_kernel((size_t) (ne02 * n), -1.0f);
    std::vector<float> dst_ref((size_t) (ne02 * n), -2.0f);

    // Kernel indexing: dst[imat*n + x*ne00 + y] = src[imat*src_s2 + y*src_s0 + x]
    for (int64_t imat = 0; imat < ne02; ++imat) {
        for (int64_t y = 0; y < ne00; ++y) {
            for (int64_t x = 0; x < ne01; ++x) {
                dst_kernel[imat * n + x * ne00 + y] = src[imat * src_s2 + y * src_s0 + x];
            }
        }
    }
    // Reference ggml indexing: flat dst index idx -> (i00, i01, i02)
    for (int64_t idx = 0; idx < ne02 * n; ++idx) {
        const int64_t i02 = idx / (ne00 * ne01);
        const int64_t rem = idx % (ne00 * ne01);
        const int64_t i01 = rem / ne00;
        const int64_t i00 = rem % ne00;
        dst_ref[idx] = src[i02 * src_s2 + i00 * src_s0 + i01];
    }

    bool exact = (dst_kernel == dst_ref);
    CHECK(exact, "strided cpy_scalar_transpose is bit-exact with ggml 3D stride indexing");
}

static void test_getrows_smallrow_plan() {
    // 1. Inkling-2 rel_bias shape: ne00=24, F32->F32, 16-byte aligned (nb01=96)
    {
        auto p = plan_getrows_smallrow(24, 16640, true, 0x1000, 0x2000, 96, 98400, 98400, 96, 1597440, 1597440);
        CHECK(p.use_smallrow && p.use_float4, "ne00=24 aligned F32 uses smallrow float4");
        CHECK(p.cols_per_row == 8 && p.rows_per_block == 32, "ne00=24 float4 -> (8, 32, 1) = 75% util");
        CHECK(p.cols_per_row * p.rows_per_block == 256, "block size == 256");
    }

    // 2. Power-of-two aligned F32: ne00=16, 32, 64 -> 100% utilization
    for (int64_t ne00 : { 16, 32, 64 }) {
        const size_t nb = (size_t) ne00 * 4;
        auto p = plan_getrows_smallrow(ne00, 1024, true, 0x1000, 0x2000, nb, nb * 16, nb * 16, nb, nb * 16, nb * 16);
        CHECK(p.use_smallrow && p.use_float4, "ne00=16/32/64 aligned F32 uses float4");
        CHECK(p.cols_per_row == (int) (ne00 / 4) && p.cols_per_row * p.rows_per_block == 256,
              "ne00=16/32/64 achieves 100% thread utilization");
    }

    // 3. Unaligned F32 (e.g. dst_addr not 16B aligned) -> scalar smallrow path
    {
        auto p = plan_getrows_smallrow(24, 1024, true, 0x1000, 0x2004, 96, 960, 960, 96, 960, 960);
        CHECK(p.use_smallrow && !p.use_float4, "unaligned dst falls back to scalar smallrow");
        CHECK(p.cols_per_row == 32 && p.rows_per_block == 8, "ne00=24 scalar -> (32, 8, 1) = 75% util");
    }

    // 4. Non-multiple-of-4 ne00=20 vs ne00=22
    {
        auto p = plan_getrows_smallrow(22, 512, true, 0x1000, 0x2000, 88, 880, 880, 88, 880, 880);
        CHECK(p.use_smallrow && !p.use_float4, "ne00=22 uses scalar smallrow");
        CHECK(p.cols_per_row == 32 && p.rows_per_block == 8, "ne00=22 scalar -> (32, 8, 1)");
    }

    // 5. Non-F32 (e.g. F16->F32) with ne00=64 -> scalar smallrow (64, 4, 1) = 100% util
    {
        auto p = plan_getrows_smallrow(64, 512, false, 0x1000, 0x2000, 128, 1280, 1280, 256, 2560, 2560);
        CHECK(p.use_smallrow && !p.use_float4, "F16->F32 uses scalar smallrow");
        CHECK(p.cols_per_row == 64 && p.rows_per_block == 4, "ne00=64 scalar -> (64, 4, 1) = 100% util");
    }

    // 6. Out-of-scope: ne00 > 64 or ne10 <= 1 -> default path
    {
        auto p1 = plan_getrows_smallrow(65, 512, true, 0x1000, 0x2000, 260, 2600, 2600, 260, 2600, 2600);
        auto p2 = plan_getrows_smallrow(24, 1,   true, 0x1000, 0x2000,  96,  960,  960,  96,  960,  960);
        CHECK(!p1.use_smallrow, "ne00=65 stays on standard k_get_rows_float");
        CHECK(!p2.use_smallrow, "ne10=1 stays on standard k_get_rows_float");
    }
}

static void test_getrows_smallrow_parity() {
    // Verify bit-exact parity of smallrow packed indexing for ne00=24 (float4) and ne00=19 (scalar)
    const int64_t ne01 = 64, ne10 = 137, ne11 = 5, ne12 = 2;
    for (int64_t ne00 : { 24, 19 }) {
        std::vector<float> src0((size_t) (ne12 * ne11 * ne01 * ne00));
        for (size_t i = 0; i < src0.size(); ++i) src0[i] = (float) (i % 997) * 0.125f - 3.0f;

        std::vector<int32_t> src1((size_t) (ne12 * ne11 * ne10));
        for (size_t i = 0; i < src1.size(); ++i) src1[i] = (int32_t) ((i * 37 + 11) % ne01);

        std::vector<float> dst_sm((size_t) (ne12 * ne11 * ne10 * ne00), 0.0f);
        std::vector<float> dst_ref((size_t) (ne12 * ne11 * ne10 * ne00), -1.0f);

        const auto p = plan_getrows_smallrow(
            ne00, ne10, true, 0x1000, 0x2000,
            (size_t) ne00 * 4, (size_t) ne01 * ne00 * 4, (size_t) ne11 * ne01 * ne00 * 4,
            (size_t) ne00 * 4, (size_t) ne10 * ne00 * 4, (size_t) ne11 * ne10 * ne00 * 4);
        CHECK(p.use_smallrow, "parity test uses smallrow");

        const int64_t grid_x = (ne10 + p.rows_per_block - 1) / p.rows_per_block;
        for (int64_t bx = 0; bx < grid_x; ++bx) {
            for (int ty = 0; ty < p.rows_per_block; ++ty) {
                const int64_t i10 = bx * p.rows_per_block + ty;
                if (i10 >= ne10) continue;
                for (int tx = 0; tx < p.cols_per_row; ++tx) {
                    if (p.use_float4 ? (tx * 4 >= ne00) : (tx >= ne00)) continue;
                    for (int64_t z = 0; z < ne11 * ne12; ++z) {
                        const int64_t i11 = z / ne12;
                        const int64_t i12 = z % ne12;
                        const int64_t i01 = src1[(i12 * ne11 + i11) * ne10 + i10];
                        const size_t d_base = (size_t) (((i12 * ne11 + i11) * ne10 + i10) * ne00);
                        const size_t s_base = (size_t) (((i12 * ne11 + i11) * ne01 + i01) * ne00);
                        if (p.use_float4) {
                            for (int k = 0; k < 4; ++k) dst_sm[d_base + tx * 4 + k] = src0[s_base + tx * 4 + k];
                        } else {
                            dst_sm[d_base + tx] = src0[s_base + tx];
                        }
                    }
                }
            }
        }

        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            for (int64_t i11 = 0; i11 < ne11; ++i11) {
                for (int64_t i10 = 0; i10 < ne10; ++i10) {
                    const int64_t i01 = src1[(i12 * ne11 + i11) * ne10 + i10];
                    const size_t d_base = (size_t) (((i12 * ne11 + i11) * ne10 + i10) * ne00);
                    const size_t s_base = (size_t) (((i12 * ne11 + i11) * ne01 + i01) * ne00);
                    for (int64_t c = 0; c < ne00; ++c) {
                        dst_ref[d_base + c] = src0[s_base + c];
                    }
                }
            }
        }

        CHECK(dst_sm == dst_ref, "k_get_rows_float_small bit-exact with reference");
    }
}

int main() {
    test_cpy_strided_transpose_eligibility();
    test_cpy_strided_transpose_parity();
    test_getrows_smallrow_plan();
    test_getrows_smallrow_parity();
    std::printf("test-wave9-cpy-getrows-plan: passed=%d failed=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
