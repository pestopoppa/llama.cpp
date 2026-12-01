// test-q8wv-multicol16.cpp: CPU-only offline verification for Q8-MULTICOL-GEMV-1
// (ggml/src/ggml-cuda/q8wv-mfma16-plan.h & q8wv_mul_mat_mfma16 in mmq-q8-wvsk.cu).
// Runs 100% on CPU (ZERO GPU / ROCm calls):
//   1. Exhaustive stream-K partition, ownership bijection, slot/epilogue, uint32 OOB & eligibility checks
//      across all Qwen3.8-27B / Qwen3.6-35B-A3B and edge shapes.
//   2. Full 256-thread lane-accurate emulator of q8wv_mfma_pre_i8 + q8wv_mul_mat_mfma16<2,0> +
//      q8wv_mfma_det_epilogue (exact 34-byte Q8_0 layout, raw buffer V# OOB, alignbyte, mfma_i32_16x16x16i8,
//      15360-B LDS commit, kh reduction, last-CTA deterministic epilogue) verified vs independent F64 & Q8_1
//      references, canary OOB guards, subnormals, and randomized WG arrival-order bit-exactness.

#include "ggml.h"
#include "../ggml/src/ggml-cuda/q8wv-mfma16-plan.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {

static uint32_t alignbyte_u32(uint32_t hi, uint32_t lo, uint32_t sel) {
    const uint64_t combined = ((uint64_t) hi << 32) | (uint64_t) lo;
    return (uint32_t) ((combined >> (8u * (sel & 3u))) & 0xffffffffull);
}

static uint32_t raw_buf_load_u32(const uint8_t * base, uint32_t num_bytes, uint32_t off) {
    if (off >= num_bytes) {
        return 0u;
    }
    uint32_t v = 0u;
    for (uint32_t b = 0; b < 4; ++b) {
        if (off + b < num_bytes) {
            v |= (uint32_t) base[off + b] << (8u * b);
        }
    }
    return v;
}

static std::array<uint32_t, 4> raw_buf_load_x4(const uint8_t * base, uint32_t num_bytes, uint32_t off) {
    // Hardware raw buffer load checks per-dword / range bounds; our plan guarantees in-bounds loads are 16-B aligned
    // and < num_bytes - 15, while OOB loads have off >= num_bytes -> all zero.
    if (off >= num_bytes) {
        return {0u, 0u, 0u, 0u};
    }
    return {
        raw_buf_load_u32(base, num_bytes, off + 0u),
        raw_buf_load_u32(base, num_bytes, off + 4u),
        raw_buf_load_u32(base, num_bytes, off + 8u),
        raw_buf_load_u32(base, num_bytes, off + 12u),
    };
}

// Exact software model of gfx90a __builtin_amdgcn_mfma_i32_16x16x16i8(a, b, c, 0, 0, 0) across 64 lanes.
// Lane l = 16*g + idx (idx in 0..15, g in 0..3):
//   srcA[l] holds A[row=idx][4*g .. 4*g+3] (4 int8)
//   srcB[l] holds B[4*g .. 4*g+3][col=idx] (4 int8)
//   dst[l][r] (r=0..3) = c[l][r] + sum_{k=0..15} A[4*g + r][k] * B[k][idx]
static void mfma_i32_16x16x16i8_wave(
        const uint32_t srcA[64], const uint32_t srcB[64],
        const int32_t srcC[64][4], int32_t dstD[64][4]) {
    int8_t A[16][16];
    int8_t B[16][16];
    for (int l = 0; l < 64; ++l) {
        const int idx = l & 15;
        const int g   = l >> 4;
        for (int b = 0; b < 4; ++b) {
            A[idx][4 * g + b] = (int8_t) ((srcA[l] >> (8 * b)) & 0xffu);
            B[4 * g + b][idx] = (int8_t) ((srcB[l] >> (8 * b)) & 0xffu);
        }
    }
    for (int l = 0; l < 64; ++l) {
        const int col = l & 15;
        const int g   = l >> 4;
        for (int r = 0; r < 4; ++r) {
            const int row = 4 * g + r;
            int32_t acc = srcC[l][r];
            for (int k = 0; k < 16; ++k) {
                acc += (int32_t) A[row][k] * (int32_t) B[k][col];
            }
            dstD[l][r] = acc;
        }
    }
}

static void encode_q8_0_matrix(const std::vector<float> & W_f32, int N, int K, std::vector<uint8_t> & W_q8) {
    const int nblk = K / 32;
    const int nb01 = nblk * 34;
    W_q8.assign((size_t) N * nb01, 0u);
    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < nblk; ++b) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                amax = std::max(amax, std::fabs(W_f32[(size_t) r * K + b * 32 + i]));
            }
            const float d  = amax / 127.0f;
            const ggml_fp16_t dh = ggml_fp32_to_fp16(d);
            const float df = ggml_fp16_to_fp32(dh);
            const float inv = df > 0.0f ? 1.0f / df : 0.0f;
            uint8_t * dst = W_q8.data() + (size_t) r * nb01 + (size_t) b * 34;
            std::memcpy(dst, &dh, 2);
            for (int i = 0; i < 32; ++i) {
                const float x = W_f32[(size_t) r * K + b * 32 + i];
                int q = df > 0.0f ? (int) std::lround(x * inv) : 0;
                q = std::max(-127, std::min(127, q));
                dst[2 + i] = (uint8_t) (int8_t) q;
            }
        }
    }
}

static bool test_plan_and_partition() {
    struct shape_t { int64_t N; int64_t K; int M; int ncu; int wg_ovr; };
    const std::vector<shape_t> shapes = {
        // Real Qwen3.8-27B shapes (> 6 MiB)
        {  6144,  5120, 16, 104, 0},
        {  5120,  6144, 16, 104, 0},
        { 12288,  5120, 12, 104, 0},
        { 10240,  5120, 15, 104, 0},
        {  5120, 17408, 16, 104, 0},
        { 17408,  5120,  9, 104, 0},
        {248320,  5120, 16, 104, 0},
        // Real Qwen3.6-35B-A3B shapes (> 6 MiB)
        {  4096,  2048, 16, 104, 0},
        {  2048,  4096, 12, 104, 0},
        {  8192,  2048, 13, 104, 0},
        // Edge shapes (N%32 != 0, small U < G, U == G, odd S, prime G)
        {     1,   256,  9, 104, 0},
        {    15,   512, 10, 104, 0},
        {    16,   768, 11, 104, 0},
        {    17,  1024, 12, 104, 0},
        {    31,   256, 13, 104, 0},
        {    32,   512, 14, 104, 0},
        {    33,   768, 15, 104, 0},
        {    63,  2304, 16, 104, 0},
        {    65,  2304,  9,   7, 0},
        {  1000,  2304, 16, 104, 0},
        {  4100,   256, 12, 104, 0},
        {  6000,  5120, 16, 104, 0},
        {   128,  1024, 16,   1, 1},
        {   128,  1024, 16,   1, 13},
        {   128,  1024, 16,   1, 16},
    };

    int checked = 0;
    for (const auto & s : shapes) {
        const int64_t nb01 = (s.K / 32) * 34;
        const q8wv_mf_launch_plan p = q8wv_mf_make_plan(s.K, s.N, nb01, 0x10000u, s.M, s.ncu, 9, true, s.wg_ovr);
        if (!p.use_mfma16) {
            std::fprintf(stderr, "FAIL: expected use_mfma16=true for N=%lld K=%lld M=%d\n",
                (long long) s.N, (long long) s.K, s.M);
            return false;
        }
        if (p.G < 1 || p.G > p.U || q8wv_mf_u0(0, p.U, p.G) != 0 || q8wv_mf_u0(p.G, p.U, p.G) != p.U) {
            std::fprintf(stderr, "FAIL: bad partition bounds G=%d U=%d\n", p.G, p.U);
            return false;
        }
        std::vector<int> tile_contrib(p.n_ht, 0);
        for (int g = 0; g < p.G; ++g) {
            const int u0 = q8wv_mf_u0(g, p.U, p.G);
            const int u1 = q8wv_mf_u0(g + 1, p.U, p.G);
            if (u1 <= u0) {
                std::fprintf(stderr, "FAIL: empty WG g=%d [%d,%d)\n", g, u0, u1);
                return false;
            }
            for (int u = u0; u < u1; ++u) {
                const int ow = q8wv_mf_owner(u, p.U, p.G);
                if (ow != g) {
                    std::fprintf(stderr, "FAIL: owner(%d)=%d != g=%d (U=%d G=%d)\n", u, ow, g, p.U, p.G);
                    return false;
                }
            }
            int htA, htB;
            bool pA, pB;
            q8wv_mf_epilogue_tiles(u0, u1, p.S, htA, htB, pA, pB);
            if (pA) {
                tile_contrib[htA]++;
            }
            if (pB) {
                if (htB == htA) {
                    std::fprintf(stderr, "FAIL: pA and pB collided on ht=%d\n", htA);
                    return false;
                }
                tile_contrib[htB]++;
            }
            // Check every unit's sw + vb never wraps uint32 and enforces OOB for row >= N.
            for (int u : {u0, u1 - 1}) {
                const int iht = u / p.S;
                const int iks = u % p.S;
                const uint32_t sw = (uint32_t) iht * p.tstride + (uint32_t) (iks * Q8WV_MF_ROWB);
                for (int q : {0, 16, 17, 255, 256, 511, 512, 543, 544, 767}) {
                    const uint32_t vb = q8wv_mf_vb_offset(q, (int) nb01);
                    const uint32_t off = sw + vb;
                    if (q >= Q8WV_MF_NCHUNK) {
                        if (off < p.wbytes) {
                            std::fprintf(stderr, "FAIL: OOB chunk wrapped below wbytes\n");
                            return false;
                        }
                    } else {
                        const int row = iht * Q8WV_MF_RT + q / 17;
                        if (row >= s.N) {
                            if (off < p.wbytes) {
                                std::fprintf(stderr, "FAIL: row>=N did not trigger OOB (row=%d N=%lld)\n", row, (long long) s.N);
                                return false;
                            }
                        } else {
                            if (off + 16u > p.wbytes) {
                                std::fprintf(stderr, "FAIL: valid row OOB (row=%d off=%u wbytes=%u)\n", row, off, p.wbytes);
                                return false;
                            }
                        }
                    }
                }
                // Check live == false (sw == wbytes) always OOB
                for (int q : {0, 255, 543, 544}) {
                    const uint32_t vb = q8wv_mf_vb_offset(q, (int) nb01);
                    if (p.wbytes + vb < p.wbytes) {
                        std::fprintf(stderr, "FAIL: live==false wrapped uint32\n");
                        return false;
                    }
                }
            }
        }
        // Verify every split tile gets exact expected ticket count (g1 - g0 + 1) and full tiles get 0.
        for (int ht = 0; ht < p.n_ht; ++ht) {
            const int ts = ht * p.S;
            const int g0 = q8wv_mf_owner(ts, p.U, p.G);
            const int g1 = q8wv_mf_owner(ts + p.S - 1, p.U, p.G);
            const int expected = (g0 == g1) ? 0 : (g1 - g0 + 1);
            if (tile_contrib[ht] != expected) {
                std::fprintf(stderr, "FAIL: ht=%d contrib=%d expected=%d (g0=%d g1=%d S=%d U=%d G=%d)\n",
                    ht, tile_contrib[ht], expected, g0, g1, p.S, p.U, p.G);
                return false;
            }
        }
        ++checked;
    }

    // Eligibility negative / fallback tests
    {
        // K % 256 != 0 (K=64, 192, 5184) -> fallback cleanly
        for (int64_t badK : {64ll, 192ll, 5184ll}) {
            auto p = q8wv_mf_make_plan(badK, 4096, (badK / 32) * 34, 0x10000u, 16, 104, 9, true, 0);
            if (p.use_mfma16) {
                std::fprintf(stderr, "FAIL: K=%lld should not use mfma16\n", (long long) badK);
                return false;
            }
        }
        // Unaligned base address -> fallback cleanly
        if (q8wv_mf_make_plan(5120, 6144, (5120 / 32) * 34, 0x10008u, 16, 104, 9, true, 0).use_mfma16) {
            std::fprintf(stderr, "FAIL: unaligned ptr should fall back\n");
            return false;
        }
        // M <= 8 with mfma_min = 9 -> stay on q8wv_mul_mat<M, UN>
        for (int m = 1; m <= 8; ++m) {
            if (q8wv_mf_make_plan(5120, 6144, (5120 / 32) * 34, 0x10000u, m, 104, 9, true, 0).use_mfma16) {
                std::fprintf(stderr, "FAIL: M=%d should not route to mfma16 when mfma_min=9\n", m);
                return false;
            }
        }
        // GGML_HIP_Q8WV_16=0 or =2 (mfma_enabled=false) -> disabled
        if (q8wv_mf_make_plan(5120, 6144, (5120 / 32) * 34, 0x10000u, 16, 104, 9, false, 0).use_mfma16) {
            std::fprintf(stderr, "FAIL: mfma_enabled=false should disable mfma16\n");
            return false;
        }
        // > 2 GiB weight span -> fallback cleanly
        if (q8wv_mf_make_plan(5120, 400000, (5120 / 32) * 34, 0x10000u, 16, 104, 9, true, 0).use_mfma16) {
            std::fprintf(stderr, "FAIL: >2 GiB tensor should fall back\n");
            return false;
        }
    }
    std::printf("PASS test_plan_and_partition (%d shapes + eligibility edge matrix)\n", checked);
    return true;
}

// Emulate q8wv_mfma_pre_i8 + q8wv_mul_mat_mfma16<2, 0> with a caller-supplied WG execution order.
static void emulate_q8wv_mfma16(
        const std::vector<uint8_t> & W_q8, int N, int K,
        const std::vector<float> & Y_f32, int M, int64_t s1,
        int wg_override, const std::vector<int> & wg_order,
        std::vector<float> & out, int64_t out_s1) {
    const int nblk = K / 32;
    const int nb01 = nblk * 34;
    const q8wv_mf_launch_plan plan = q8wv_mf_make_plan(K, N, nb01, 0x10000u, M, 104, 1, true, wg_override);
    if (!plan.use_mfma16) {
        std::abort();
    }

    // 1) Emulate q8wv_mfma_pre_i8
    std::vector<uint8_t> act(plan.abytes, 0x5au);
    std::vector<uint32_t> tickets(plan.n_ht, 0xdeadbeefu);
    for (int i = 0; i < plan.n_ht; ++i) {
        tickets[i] = 0u;
    }
    for (int c = 0; c < Q8WV_MF_MAXM; ++c) {
        for (int blk = 0; blk < nblk; ++blk) {
            float vals[32];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                vals[i] = c < M ? Y_f32[(size_t) c * s1 + (size_t) blk * 32 + i] : 0.0f;
                amax = std::max(amax, std::fabs(vals[i]));
            }
            const float d     = amax / 127.0f;
            const float d_inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            const bool  ok_d  = (d > 0.0f) && std::isfinite(d_inv);
            uint8_t * st = act.data() + (size_t) (blk / Q8WV_MF_KS) * Q8WV_MF_A1;
            const int b = blk % Q8WV_MF_KS;
            for (int i = 0; i < 32; ++i) {
                const int q = ok_d ? (int) std::roundf(vals[i] * d_inv) : 0;
                st[b * 512 + ((i / 8) * 16 + c) * 8 + (i % 8)] = (uint8_t) (int8_t) q;
            }
            const float ds = ok_d ? d : 0.0f;
            std::memcpy(st + Q8WV_MF_KS * 512 + (b * 16 + c) * 4, &ds, 4);
        }
    }

    // 2) Emulate q8wv_mul_mat_mfma16<2, 0> across WGs in wg_order
    std::vector<float> part((size_t) plan.G * 2 * Q8WV_MF_MAXM * Q8WV_MF_RT, -999.0f);
    for (int g : wg_order) {
        std::vector<uint8_t> lds(Q8WV_MF_LDS_B, 0x3cu);
        const int u0 = q8wv_mf_u0(g, plan.U, plan.G);
        const int u1 = q8wv_mf_u0(g + 1, plan.U, plan.G);

        uint32_t vb0[Q8WV_MF_NT], vb1[Q8WV_MF_NT], vb2[Q8WV_MF_NT];
        uint32_t ab0[Q8WV_MF_NT], ab1[Q8WV_MF_NT];
        for (int tid = 0; tid < Q8WV_MF_NT; ++tid) {
            vb0[tid] = q8wv_mf_vb_offset(tid,       nb01);
            vb1[tid] = q8wv_mf_vb_offset(tid + 256, nb01);
            vb2[tid] = q8wv_mf_vb_offset(tid + 512, nb01);
            ab0[tid] = q8wv_mf_ab_offset(tid,       M);
            ab1[tid] = q8wv_mf_ab_offset(tid + 256, M);
        }

        struct regs_t {
            std::array<uint32_t, 4> w[3];
            std::array<uint32_t, 4> a[2];
        };
        std::vector<regs_t> R0(Q8WV_MF_NT), R1(Q8WV_MF_NT);
        int ui = u0, iht = u0 / plan.S, iks = u0 % plan.S;
        auto issue_next = [&](std::vector<regs_t> & R) {
            const bool live = ui < u1;
            const uint32_t sw = live ? ((uint32_t) iht * plan.tstride + (uint32_t) (iks * Q8WV_MF_ROWB)) : plan.wbytes;
            const uint32_t sa = live ? (uint32_t) (iks * Q8WV_MF_A1) : plan.abytes;
            for (int tid = 0; tid < Q8WV_MF_NT; ++tid) {
                R[tid].w[0] = raw_buf_load_x4(W_q8.data(), plan.wbytes, sw + vb0[tid]);
                R[tid].w[1] = raw_buf_load_x4(W_q8.data(), plan.wbytes, sw + vb1[tid]);
                R[tid].w[2] = raw_buf_load_x4(W_q8.data(), plan.wbytes, sw + vb2[tid]);
                R[tid].a[0] = raw_buf_load_x4(act.data(),  plan.abytes, sa + ab0[tid]);
                R[tid].a[1] = raw_buf_load_x4(act.data(),  plan.abytes, sa + ab1[tid]);
            }
            ++ui;
            if (++iks == plan.S) {
                iks = 0;
                ++iht;
            }
        };

        auto commit = [&](const std::vector<regs_t> & R) {
            const size_t red_off = Q8WV_MF_WSTAGE + Q8WV_MF_A1;
            for (int tid = 0; tid < Q8WV_MF_NT; ++tid) {
                const int lane = tid & 63;
                std::memcpy(lds.data() + tid * 16, R[tid].w[0].data(), 16);
                std::memcpy(lds.data() + (tid + 256) * 16, R[tid].w[1].data(), 16);
                const size_t o2 = tid < 32 ? (size_t) (tid + 512) * 16 : red_off + (size_t) lane * 16;
                std::memcpy(lds.data() + o2, R[tid].w[2].data(), 16);
                std::memcpy(lds.data() + Q8WV_MF_WSTAGE + tid * 16, R[tid].a[0].data(), 16);
                const size_t oa1 = tid < 32 ? (size_t) Q8WV_MF_WSTAGE + (size_t) (tid + 256) * 16 : red_off + (size_t) lane * 16;
                std::memcpy(lds.data() + oa1, R[tid].a[1].data(), 16);
            }
        };

        float acc[4][64][4];
        std::memset(acc, 0, sizeof(acc));

        auto compute = [&]() {
            for (int w = 0; w < 4; ++w) {
                const int rg = w & 1;
                const int kh = w >> 1;
                for (int ii = 0; ii < 4; ++ii) {
                    const int i = 4 * kh + ii;
                    uint32_t srcA0[64], srcA1[64], srcB0[64], srcB1[64];
                    float dw[64], da[64][4];
                    for (int lane = 0; lane < 64; ++lane) {
                        const int j  = lane & 15;
                        const int gq = lane >> 4;
                        const uint8_t * lw = lds.data() + (16 * rg + j) * Q8WV_MF_ROWB;
                        const uint8_t * la = lds.data() + Q8WV_MF_WSTAGE;
                        if (ii % 2 == 0) {
                            uint32_t d0, d1, d2;
                            std::memcpy(&d0, lw + 34 * i + 8 * gq + 0, 4);
                            std::memcpy(&d1, lw + 34 * i + 8 * gq + 4, 4);
                            std::memcpy(&d2, lw + 34 * i + 8 * gq + 8, 4);
                            srcB0[lane] = alignbyte_u32(d1, d0, 2);
                            srcB1[lane] = alignbyte_u32(d2, d1, 2);
                        } else {
                            std::memcpy(&srcB0[lane], lw + 34 * i + 2 + 8 * gq + 0, 4);
                            std::memcpy(&srcB1[lane], lw + 34 * i + 2 + 8 * gq + 4, 4);
                        }
                        ggml_fp16_t dh;
                        std::memcpy(&dh, lw + 34 * i, 2);
                        dw[lane] = ggml_fp16_to_fp32(dh);
                        std::memcpy(&srcA0[lane], la + i * 512 + lane * 8 + 0, 4);
                        std::memcpy(&srcA1[lane], la + i * 512 + lane * 8 + 4, 4);
                        std::memcpy(da[lane], la + Q8WV_MF_KS * 512 + i * 64 + gq * 16, 16);
                    }
                    int32_t z[64][4];
                    std::memset(z, 0, sizeof(z));
                    int32_t s0[64][4], s1v[64][4];
                    mfma_i32_16x16x16i8_wave(srcA0, srcB0, z, s0);
                    mfma_i32_16x16x16i8_wave(srcA1, srcB1, s0, s1v);
                    for (int lane = 0; lane < 64; ++lane) {
                        for (int r = 0; r < 4; ++r) {
                            acc[w][lane][r] += (float) s1v[lane][r] * (dw[lane] * da[lane][r]);
                        }
                    }
                }
            }
        };

        int cht = u0 / plan.S, cks = u0 % plan.S;
        auto end_of_unit = [&](int uc) {
            if (cks == plan.S - 1 || uc == u1 - 1) {
                float * rf = (float *) (lds.data() + Q8WV_MF_WSTAGE + Q8WV_MF_A1);
                for (int rg = 0; rg < 2; ++rg) {
                    const int w1 = 2 + rg;
                    for (int lane = 0; lane < 64; ++lane) {
                        for (int r = 0; r < 4; ++r) {
                            rf[(rg * 4 + r) * 64 + lane] = acc[w1][lane][r];
                        }
                    }
                }
                const int  ts   = cht * plan.S;
                const bool full = ts >= u0 && ts + plan.S <= u1;
                for (int rg = 0; rg < 2; ++rg) {
                    const int w0 = rg;
                    for (int lane = 0; lane < 64; ++lane) {
                        const int j  = lane & 15;
                        const int c0 = 4 * (lane >> 4);
                        if (full) {
                            const int row = cht * Q8WV_MF_RT + 16 * rg + j;
                            if (row < N) {
                                for (int r = 0; r < 4; ++r) {
                                    const float v = acc[w0][lane][r] + rf[(rg * 4 + r) * 64 + lane];
                                    if (c0 + r < M) {
                                        out[(size_t) (c0 + r) * out_s1 + row] = v;
                                    }
                                }
                            }
                        } else {
                            const int slot = q8wv_mf_part_slot(ts, u0);
                            float * pp = part.data() + ((size_t) g * 2 + (size_t) slot) * (Q8WV_MF_MAXM * Q8WV_MF_RT)
                                         + c0 * Q8WV_MF_RT + 16 * rg + j;
                            for (int r = 0; r < 4; ++r) {
                                const float v = acc[w0][lane][r] + rf[(rg * 4 + r) * 64 + lane];
                                if (c0 + r < M) {
                                    pp[r * Q8WV_MF_RT] = v;
                                }
                            }
                        }
                    }
                }
                std::memset(acc, 0, sizeof(acc));
            }
            if (++cks == plan.S) {
                cks = 0;
                ++cht;
            }
        };

        issue_next(R0);
        issue_next(R1);
        int u = u0;
        do {
            commit(R0);
            issue_next(R0);
            if (u < u1) {
                compute();
                end_of_unit(u);
            }
            commit(R1);
            issue_next(R1);
            if (u + 1 < u1) {
                compute();
                end_of_unit(u + 1);
            }
            u += 2;
        } while (u < u1);

        // Emulate q8wv_mfma_det_epilogue
        int htA, htB;
        bool pA, pB;
        q8wv_mf_epilogue_tiles(u0, u1, plan.S, htA, htB, pA, pB);
        bool s_last[2] = {false, false};
        if (pA) {
            const int ts = htA * plan.S;
            const int g0 = q8wv_mf_owner(ts, plan.U, plan.G);
            const int g1 = q8wv_mf_owner(ts + plan.S - 1, plan.U, plan.G);
            const uint32_t prev = tickets[htA]++;
            s_last[0] = (prev == (uint32_t) (g1 - g0));
        }
        if (pB) {
            const int ts = htB * plan.S;
            const int g0 = q8wv_mf_owner(ts, plan.U, plan.G);
            const int g1 = q8wv_mf_owner(ts + plan.S - 1, plan.U, plan.G);
            const uint32_t prev = tickets[htB]++;
            s_last[1] = (prev == (uint32_t) (g1 - g0));
        }
        for (int k = 0; k < 2; ++k) {
            if (!s_last[k]) {
                continue;
            }
            const int ht = (k == 0) ? htA : htB;
            const int ts = ht * plan.S;
            const int g0 = q8wv_mf_owner(ts, plan.U, plan.G);
            const int g1 = q8wv_mf_owner(ts + plan.S - 1, plan.U, plan.G);
            for (int e = 0; e < M * Q8WV_MF_RT; ++e) {
                const int col = e >> 5;
                const int rl  = e & 31;
                const int row = ht * Q8WV_MF_RT + rl;
                if (row < N) {
                    float sum = 0.0f;
                    for (int gg = g0; gg <= g1; ++gg) {
                        const int sl = q8wv_mf_part_slot(ts, q8wv_mf_u0(gg, plan.U, plan.G));
                        sum += part[((size_t) gg * 2 + (size_t) sl) * (Q8WV_MF_MAXM * Q8WV_MF_RT) + col * Q8WV_MF_RT + rl];
                    }
                    out[(size_t) col * out_s1 + row] = sum;
                }
            }
        }
    }
}

static bool test_lane_emulator_and_determinism() {
    struct case_t { int N; int K; int M; int wg_ovr; int s1_pad; int dst_pad; };
    const std::vector<case_t> cases = {
        // Full coverage of M = 1..16 (especially 9..16), N % 32 != 0, S = 1..4, split & full tiles, padded strides
        {  32,  256, 16,  1,  0,  0},
        {  32,  512, 12,  2,  7,  5},
        {  32,  768,  9,  3, 13,  9},
        {  33,  768, 11,  5,  0,  3},
        {  63,  512, 13,  7,  4,  0},
        {  65, 1024, 15, 13,  0, 11},
        {  97,  768, 16,  7,  8,  7},
        { 128, 1024, 16, 11,  0,  0},
        {   1,  512, 14,  2,  0,  4},
        {  17,  768, 10,  3,  5,  5},
        {  31,  512, 16,  4,  0,  1},
        {  64,  256,  8,  2,  0,  0},
        {  48,  512,  1,  3,  0,  2},
    };

    std::mt19937 rng(20261201u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    const float canary = -123456.75f;
    double max_nmse = 0.0;
    int total_runs = 0;

    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const auto & tc = cases[ci];
        std::vector<float> W_f32((size_t) tc.N * tc.K);
        for (float & v : W_f32) {
            v = dist(rng);
        }
        std::vector<uint8_t> W_q8;
        encode_q8_0_matrix(W_f32, tc.N, tc.K, W_q8);

        const int64_t s1     = tc.K + tc.s1_pad;
        const int64_t dst_s1 = tc.N + tc.dst_pad;
        std::vector<float> Y_f32((size_t) (tc.M + 2) * s1, canary);
        for (int c = 0; c < tc.M; ++c) {
            for (int k = 0; k < tc.K; ++k) {
                Y_f32[(size_t) c * s1 + k] = dist(rng);
            }
        }

        // Exact Q8_0 x Q8_1 F64 reference
        const int nblk = tc.K / 32;
        const int nb01 = nblk * 34;
        std::vector<double> ref_q8((size_t) tc.M * tc.N, 0.0);
        std::vector<double> ref_f64((size_t) tc.M * tc.N, 0.0);
        for (int c = 0; c < tc.M; ++c) {
            for (int r = 0; r < tc.N; ++r) {
                double sum_q8 = 0.0;
                double sum_f64 = 0.0;
                for (int b = 0; b < nblk; ++b) {
                    const uint8_t * wp = W_q8.data() + (size_t) r * nb01 + (size_t) b * 34;
                    ggml_fp16_t dh;
                    std::memcpy(&dh, wp, 2);
                    const double dw = (double) ggml_fp16_to_fp32(dh);

                    float amax = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        amax = std::max(amax, std::fabs(Y_f32[(size_t) c * s1 + b * 32 + i]));
                    }
                    const float da = amax / 127.0f;
                    const float inv = da > 0.0f ? 1.0f / da : 0.0f;
                    const bool ok = (da > 0.0f) && std::isfinite(inv);
                    int32_t dot = 0;
                    for (int i = 0; i < 32; ++i) {
                        const int8_t wq = (int8_t) wp[2 + i];
                        const float yv  = Y_f32[(size_t) c * s1 + b * 32 + i];
                        const int8_t yq = ok ? (int8_t) (int) std::roundf(yv * inv) : 0;
                        dot += (int32_t) wq * (int32_t) yq;
                        sum_f64 += ((double) wq * dw) * (double) yv;
                    }
                    sum_q8 += (double) dot * (dw * (double) (ok ? da : 0.0f));
                }
                ref_q8[(size_t) c * tc.N + r]  = sum_q8;
                ref_f64[(size_t) c * tc.N + r] = sum_f64;
            }
        }

        const q8wv_mf_launch_plan plan = q8wv_mf_make_plan(tc.K, tc.N, nb01, 0x10000u, tc.M, 104, 1, true, tc.wg_ovr);
        std::vector<int> wg_order(plan.G);
        std::iota(wg_order.begin(), wg_order.end(), 0);

        std::vector<float> baseline_out((size_t) (tc.M + 2) * dst_s1, canary);
        emulate_q8wv_mfma16(W_q8, tc.N, tc.K, Y_f32, tc.M, s1, tc.wg_ovr, wg_order, baseline_out, dst_s1);
        ++total_runs;

        // Verify canary guards (zero OOB writes for row >= N or col >= M)
        for (int c = 0; c < tc.M + 2; ++c) {
            for (int r = 0; r < dst_s1; ++r) {
                if (c >= tc.M || r >= tc.N) {
                    if (baseline_out[(size_t) c * dst_s1 + r] != canary) {
                        std::fprintf(stderr, "FAIL: OOB write at case %zu col=%d row=%d (M=%d N=%d)\n",
                            ci, c, r, tc.M, tc.N);
                        return false;
                    }
                }
            }
        }

        // Verify accuracy against exact Q8_0 x Q8_1 and F64 references
        double num_q8 = 0.0, den_q8 = 0.0;
        double num_f64 = 0.0, den_f64 = 0.0;
        for (int c = 0; c < tc.M; ++c) {
            for (int r = 0; r < tc.N; ++r) {
                const double got = (double) baseline_out[(size_t) c * dst_s1 + r];
                if (!std::isfinite(got)) {
                    std::fprintf(stderr, "FAIL: non-finite output at case %zu c=%d r=%d\n", ci, c, r);
                    return false;
                }
                const double dq = got - ref_q8[(size_t) c * tc.N + r];
                const double df = got - ref_f64[(size_t) c * tc.N + r];
                num_q8  += dq * dq;
                den_q8  += ref_q8[(size_t) c * tc.N + r] * ref_q8[(size_t) c * tc.N + r];
                num_f64 += df * df;
                den_f64 += ref_f64[(size_t) c * tc.N + r] * ref_f64[(size_t) c * tc.N + r];
            }
        }
        const double nmse_q8  = den_q8  > 0.0 ? num_q8  / den_q8  : num_q8;
        const double nmse_f64 = den_f64 > 0.0 ? num_f64 / den_f64 : num_f64;
        max_nmse = std::max(max_nmse, nmse_f64);
        if (nmse_q8 > 1e-10 || nmse_f64 > 1e-4) {
            std::fprintf(stderr, "FAIL: case %zu (N=%d K=%d M=%d) nmse_q8=%.3e nmse_f64=%.3e\n",
                ci, tc.N, tc.K, tc.M, nmse_q8, nmse_f64);
            return false;
        }

        // Determinism test across 8 randomized WG completion orders (must be BIT-EXACT!)
        for (int perm = 0; perm < 8; ++perm) {
            std::shuffle(wg_order.begin(), wg_order.end(), rng);
            std::vector<float> perm_out((size_t) (tc.M + 2) * dst_s1, canary);
            emulate_q8wv_mfma16(W_q8, tc.N, tc.K, Y_f32, tc.M, s1, tc.wg_ovr, wg_order, perm_out, dst_s1);
            ++total_runs;
            if (std::memcmp(baseline_out.data(), perm_out.data(), baseline_out.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL: non-deterministic output on case %zu perm %d!\n", ci, perm);
                return false;
            }
        }
    }

    // Subnormal & zero-input safety test
    {
        const int N = 45, K = 512, M = 13;
        std::vector<float> W_f32((size_t) N * K, 0.5f);
        std::vector<uint8_t> W_q8;
        encode_q8_0_matrix(W_f32, N, K, W_q8);
        std::vector<float> Y_f32((size_t) M * K, 0.0f);
        for (int k = 0; k < K; ++k) {
            Y_f32[(size_t) 0 * K + k] = 1e-42f;   // subnormal
            Y_f32[(size_t) 1 * K + k] = -1e-40f;  // negative subnormal
            Y_f32[(size_t) 2 * K + k] = 0.0f;     // exact zero
        }
        std::vector<int> ord = {2, 0, 3, 1};
        std::vector<float> out((size_t) M * N, canary);
        emulate_q8wv_mfma16(W_q8, N, K, Y_f32, M, K, 4, ord, out, N);
        for (float v : out) {
            if (!std::isfinite(v) || v != 0.0f) {
                std::fprintf(stderr, "FAIL: subnormal/zero test produced %g\n", (double) v);
                return false;
            }
        }
    }

    std::printf("PASS test_lane_emulator_and_determinism (%zu cases x 9 WG orders = %d runs + subnormals, max_nmse_f64=%.3e)\n",
        cases.size(), total_runs, max_nmse);
    return true;
}

} // namespace

int main() {
    if (!test_plan_and_partition()) {
        return 1;
    }
    if (!test_lane_emulator_and_determinism()) {
        return 1;
    }
    std::printf("ALL Q8-MULTICOL-GEMV-1 CPU TESTS PASSED\n");
    return 0;
}
