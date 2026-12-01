// Q8-BW-ROOFLINE-M1-8 (2026-12-01): 100% CPU-only travelling verification test for:
//   1) M=2..8 4-WG/CU 13KB-LDS natural-Q8_0 MFMA8 kernel (q8wv-mfma-smallm-plan.h / mmq-q8-wvsk.cu)
//   2) M=1 8-WG/CU fused-quantize full-coalesced Q8_0 GEMV + SwiGLU (q8m1-gemv-plan.h / mmq-q8-m1.cu)
//
// Proves 100% offline (zero GPU / ROCm calls):
//   - Planner eligibility, shape/alignment/K%256/K%64 fallbacks, and uint32 OOB non-wrap safety.
//   - Exact 32-bit fastdiv stream-K partition equivalence vs 64-bit ground truth + ticket arrival counts.
//   - Exact 68-B pair quad-lane byte coverage (1.000x zero-overfetch, zero gaps, 4-B alignment).
//   - Lane-accurate 256-thread hardware emulators with poisoned pools + canary OOB guards.
//   - Bit-exact determinism across randomized WG arrival/execution orders (memcmp == 0).
//   - Numerical accuracy (NMSE < 1e-4) vs F64 reference across M=1..8, N%32!=0, K%256!=0, multi-page K,
//     subnormals, zeros, and fused SwiGLU.

#include "ggml.h"
#include "../ggml/src/ggml-cuda/q8wv-mfma-smallm-plan.h"
#include "../ggml/src/ggml-cuda/q8m1-gemv-plan.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#define CHECK(cond, ...) do {                                                   \
    if (!(cond)) {                                                              \
        std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);             \
        std::fprintf(stderr, __VA_ARGS__);                                      \
        std::fprintf(stderr, "\n");                                             \
        std::exit(1);                                                           \
    }                                                                           \
} while (0)

// Deterministic PRNG (SplitMix64) so test runs are 100% reproducible.
struct rng64 {
    uint64_t s;
    explicit rng64(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    float next_f32(float lo = -1.0f, float hi = 1.0f) {
        const double u = (double) (next_u64() >> 11) * (1.0 / (double) (1ull << 53));
        return (float) (lo + (hi - lo) * u);
    }
};

// Exact mirror of ggml-cuda/common.cuh init_fastdiv_values / fastdiv (uint32 divisor d >= 1).
struct host_fastdiv {
    uint32_t m;
    uint32_t s;
    uint32_t d;
};

static host_fastdiv make_fastdiv(uint32_t d) {
    CHECK(d >= 1u, "fastdiv d=0");
    if (d == 1u) {
        return {0u, 0u, 1u};
    }
    uint32_t l = 0;
    while ((1ull << l) < (uint64_t) d) {
        ++l;
    }
    const uint64_t m64 = (((1ull << 32) * ((1ull << l) - d)) / d) + 1ull;
    return {(uint32_t) m64, l, d};
}

static uint32_t run_fastdiv(uint32_t n, const host_fastdiv & fd) {
    if (fd.d == 1u) {
        return n;
    }
    const uint32_t t = (uint32_t) (((uint64_t) n * (uint64_t) fd.m) >> 32);
    return (t + ((n - t) >> 1)) >> (fd.s - 1u);
}

static uint32_t alignbyte_u32(uint32_t hi, uint32_t lo, uint32_t shift) {
    const uint64_t v = ((uint64_t) hi << 32) | (uint64_t) lo;
    return (uint32_t) (v >> ((shift & 3u) * 8u));
}

static int32_t dp4a_i8(uint32_t a, uint32_t b, int32_t c) {
    int32_t acc = c;
    for (int i = 0; i < 4; ++i) {
        const int8_t sa = (int8_t) ((a >> (i * 8)) & 0xffu);
        const int8_t sb = (int8_t) ((b >> (i * 8)) & 0xffu);
        acc += (int32_t) sa * (int32_t) sb;
    }
    return acc;
}

// Quantize f32 matrix W [N][K] into natural Q8_0 (34 B per 32-element block) with front/back canaries.
struct q8_0_buf {
    static constexpr size_t CANARY = 4096;
    std::vector<uint8_t> raw;
    std::vector<float>   deq; // exact dequantized f32 values for F64 reference
    int N = 0;
    int K = 0;
    int nb01 = 0;

    uint8_t * data() { return raw.data() + CANARY; }
    const uint8_t * data() const { return raw.data() + CANARY; }

    void check_canaries(const char * tag) const {
        for (size_t i = 0; i < CANARY; ++i) {
            CHECK(raw[i] == 0xA5u, "%s: front canary corrupted at %zu", tag, i);
            CHECK(raw[raw.size() - CANARY + i] == 0x5Au, "%s: back canary corrupted at %zu", tag, i);
        }
    }
};

static q8_0_buf make_q8_0_weights(int N, int K, uint64_t seed, bool with_zero_blocks = false) {
    CHECK(K % 32 == 0, "K must be multiple of 32");
    q8_0_buf buf;
    buf.N = N;
    buf.K = K;
    const int nblk = K / 32;
    buf.nb01 = nblk * 34;
    const size_t nbytes = (size_t) N * (size_t) buf.nb01;
    buf.raw.resize(q8_0_buf::CANARY * 2 + nbytes);
    std::memset(buf.raw.data(), 0xA5, q8_0_buf::CANARY);
    std::memset(buf.raw.data() + q8_0_buf::CANARY + nbytes, 0x5A, q8_0_buf::CANARY);
    buf.deq.resize((size_t) N * (size_t) K, 0.0f);

    rng64 r(seed);
    for (int row = 0; row < N; ++row) {
        for (int b = 0; b < nblk; ++b) {
            uint8_t * bp = buf.data() + (size_t) row * buf.nb01 + (size_t) b * 34;
            const bool zero_blk = with_zero_blocks && ((row + b) % 11 == 0);
            const float scale_f = zero_blk ? 0.0f : (0.004f + 0.03f * std::fabs(r.next_f32()));
            const ggml_fp16_t d16 = ggml_fp32_to_fp16(scale_f);
            const float d32 = ggml_fp16_to_fp32(d16);
            std::memcpy(bp, &d16, 2);
            for (int i = 0; i < 32; ++i) {
                const int8_t q = zero_blk ? (int8_t) 0 : (int8_t) ((int) (r.next_u64() % 255u) - 127);
                bp[2 + i] = (uint8_t) q;
                buf.deq[(size_t) row * K + (size_t) b * 32 + i] = d32 * (float) q;
            }
        }
    }
    return buf;
}

static double compute_nmse(const std::vector<double> & ref, const std::vector<float> & got) {
    CHECK(ref.size() == got.size(), "NMSE size mismatch");
    double err2 = 0.0;
    double ref2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        CHECK(std::isfinite(got[i]), "Non-finite output at index %zu: %f", i, got[i]);
        const double diff = (double) got[i] - ref[i];
        err2 += diff * diff;
        ref2 += ref[i] * ref[i];
    }
    if (ref2 == 0.0) {
        return err2;
    }
    return err2 / ref2;
}

// Strict hardware V# raw buffer load model: returns 0 if uint32(voff + soff) + width > num_bytes,
// and aborts if an in-bounds access would somehow violate backing buffer size.
static std::array<uint32_t, 4> raw_buf_load_x4(
        const uint8_t * base, uint32_t num_bytes, uint32_t voff, uint32_t soff, bool strict_nonwrap = true) {
    const uint64_t sum64 = (uint64_t) voff + (uint64_t) soff;
    if (strict_nonwrap) {
        CHECK(sum64 <= 0xffffffffull, "V# uint32 offset wrap: voff=0x%08x soff=0x%08x", voff, soff);
    }
    const uint32_t addr = (uint32_t) sum64;
    if (addr >= num_bytes) {
        return {0u, 0u, 0u, 0u};
    }
    std::array<uint32_t, 4> out = {0u, 0u, 0u, 0u};
    // Hardware raw buffer load checks per-dword bounds (or clamps past num_bytes to 0).
    for (int d = 0; d < 4; ++d) {
        const uint64_t da = (uint64_t) addr + (uint64_t) (d * 4);
        if (da + 4u <= (uint64_t) num_bytes) {
            std::memcpy(&out[d], base + da, 4);
        } else if (da < (uint64_t) num_bytes) {
            uint32_t tmp = 0u;
            std::memcpy(&tmp, base + da, (size_t) (num_bytes - da));
            out[d] = tmp;
        }
    }
    return out;
}

static uint32_t raw_buf_load_x1(
        const uint8_t * base, uint32_t num_bytes, uint32_t voff, uint32_t soff) {
    const uint64_t sum64 = (uint64_t) voff + (uint64_t) soff;
    CHECK(sum64 <= 0xffffffffull, "V# x1 uint32 offset wrap: voff=0x%08x soff=0x%08x", voff, soff);
    const uint32_t addr = (uint32_t) sum64;
    if (addr >= num_bytes) {
        return 0u;
    }
    uint32_t out = 0u;
    const size_t n = std::min<size_t>(4u, (size_t) (num_bytes - addr));
    std::memcpy(&out, base + addr, n);
    return out;
}

// =================================================================================================
// PART 1: M=2..8 MFMA8 Planner, Fallback & Stream-K Partition Invariants
// =================================================================================================
static void test_m28_planner_and_partitions() {
    // 1. Structural LDS budget assertion (must fit 4 WGs/CU in 65,536 B LDS!).
    CHECK(Q8WV_SM_WSTAGE == 8704, "unexpected WSTAGE=%d", Q8WV_SM_WSTAGE);
    CHECK(Q8WV_SM_A1 == 2304, "unexpected A1=%d", Q8WV_SM_A1);
    CHECK(Q8WV_SM_ACHUNKS == 144 && Q8WV_SM_ACHUNKS <= Q8WV_SM_NT, "ACHUNKS must fit 1 load/thread");
    CHECK(Q8WV_SM_LDS_B == 13056, "unexpected LDS_B=%d", Q8WV_SM_LDS_B);
    CHECK(4 * Q8WV_SM_LDS_B <= 65536, "4 WGs/CU LDS budget exceeded: %d", 4 * Q8WV_SM_LDS_B);

    // 2. Qwen3.8-27B Q8_0 shapes across M=2..8.
    struct shape_t { int64_t K, N; };
    const shape_t qwen_shapes[] = {
        {5120, 5120}, {5120, 6144}, {5120, 17408}, {17408, 5120}, {5120, 248320},
        {256, 1}, {256, 17}, {256, 31}, {256, 33}, {512, 63}, {1024, 97},
    };
    for (const auto & sh : qwen_shapes) {
        const int64_t nb01 = (sh.K / 32) * 34;
        for (int M = 2; M <= 8; ++M) {
            const auto p = q8wv_sm_make_plan(sh.K, sh.N, nb01, 0x100000u, sh.K, 0x200000u, M, 104, 2, true, 0);
            CHECK(p.use_mfma8, "expected eligible for K=%lld N=%lld M=%d", (long long) sh.K, (long long) sh.N, M);
            CHECK(p.pre_cols == ((M + 3) & ~3), "pre_cols mismatch M=%d", M);
            CHECK(p.G >= 1 && p.G <= p.U && p.G <= 416, "bad G=%d U=%d", p.G, p.U);
            CHECK((int64_t) p.G * p.U <= 0x7fffffffll, "G*U overflow");
            // Verify non-wrap of OOB and max address span.
            const uint64_t max_w_oob = (uint64_t) p.wbytes + (uint64_t) Q8WV_SM_OOB;
            const uint64_t max_a_oob = (uint64_t) p.abytes + (uint64_t) Q8WV_SM_OOB;
            CHECK(max_w_oob < 0xffffffffull, "w OOB wrap");
            CHECK(max_a_oob < 0xffffffffull, "a OOB wrap");
        }
    }

    // 3. Fallbacks: toggle OFF, M out of range, K%256!=0, unaligned W/y/s1, oversized tensor.
    CHECK(!q8wv_sm_make_plan(5120, 5120, 5440, 0x100000u, 5120, 0x200000u, 8, 104, 2, false, 0).use_mfma8,
          "smallm=0 must disable");
    CHECK(!q8wv_sm_make_plan(5120, 5120, 5440, 0x100000u, 5120, 0x200000u, 1, 104, 2, true, 0).use_mfma8,
          "M=1 must reject");
    CHECK(!q8wv_sm_make_plan(5120, 5120, 5440, 0x100000u, 5120, 0x200000u, 9, 104, 2, true, 0).use_mfma8,
          "M=9 must reject");
    CHECK(!q8wv_sm_make_plan(192, 5120, 6 * 34, 0x100000u, 192, 0x200000u, 4, 104, 2, true, 0).use_mfma8,
          "K=192 (K%%256!=0) must reject");
    CHECK(!q8wv_sm_make_plan(320, 5120, 10 * 34, 0x100000u, 320, 0x200000u, 8, 104, 2, true, 0).use_mfma8,
          "K=320 (K%%256!=0) must reject");
    CHECK(!q8wv_sm_make_plan(5120, 5120, 5440, 0x100004u, 5120, 0x200000u, 8, 104, 2, true, 0).use_mfma8,
          "unaligned W must reject");
    CHECK(!q8wv_sm_make_plan(5120, 5120, 5440, 0x100000u, 5120, 0x200004u, 8, 104, 2, true, 0).use_mfma8,
          "unaligned y must reject");
    CHECK(!q8wv_sm_make_plan(5120, 5120, 5440, 0x100000u, 5121, 0x200000u, 8, 104, 2, true, 0).use_mfma8,
          "unaligned s1 must reject");
    CHECK(!q8wv_sm_make_plan(5120, 500000, 5440, 0x100000u, 5120, 0x200000u, 8, 104, 2, true, 0).use_mfma8,
          "oversized >2GiB tensor must reject");

    // 4. Exhaustive 32-bit fastdiv vs 64-bit partition equivalence & ticket accounting.
    const int test_S[] = {1, 2, 3, 5, 20, 68};
    const int test_nht[] = {1, 2, 3, 7, 160, 544};
    const int test_Gcap[] = {1, 3, 7, 64, 416};
    for (int S : test_S) {
        for (int n_ht : test_nht) {
            const int U = n_ht * S;
            for (int Gcap : test_Gcap) {
                const int G = std::min(U, Gcap);
                if ((int64_t) G * U > 0x7fffffffll) {
                    continue;
                }
                const host_fastdiv S_fd = make_fastdiv((uint32_t) S);
                const host_fastdiv U_fd = make_fastdiv((uint32_t) U);
                const host_fastdiv G_fd = make_fastdiv((uint32_t) G);

                std::vector<int> arrivals(n_ht, 0);
                int prev_u1 = 0;
                for (int g = 0; g < G; ++g) {
                    const int u0_64 = q8wv_sm_u0(g, U, G);
                    const int u1_64 = q8wv_sm_u0(g + 1, U, G);
                    const int u0_fd = (int) run_fastdiv((uint32_t) g * (uint32_t) U, G_fd);
                    const int u1_fd = (int) run_fastdiv((uint32_t) (g + 1) * (uint32_t) U, G_fd);
                    CHECK(u0_64 == u0_fd && u1_64 == u1_fd, "u0/u1 fastdiv mismatch");
                    CHECK(u0_64 == prev_u1 && u1_64 > u0_64, "partition gap/empty WG");
                    prev_u1 = u1_64;

                    int htA, htB;
                    bool pA, pB;
                    q8wv_sm_epilogue_tiles(u0_64, u1_64, S, htA, htB, pA, pB);
                    CHECK(htA == (int) run_fastdiv((uint32_t) u0_64, S_fd), "htA fastdiv mismatch");
                    CHECK(htB == (int) run_fastdiv((uint32_t) (u1_64 - 1), S_fd), "htB fastdiv mismatch");
                    if (pA) { arrivals[htA]++; }
                    if (pB) { arrivals[htB]++; }
                }
                CHECK(prev_u1 == U, "partition end != U");

                // Spot-check owner bijection and verify exact arrival counts per split tile.
                for (int ht = 0; ht < n_ht; ++ht) {
                    const uint32_t ts = (uint32_t) (ht * S);
                    const int g0_64 = q8wv_sm_owner((int) ts, U, G);
                    const int g1_64 = q8wv_sm_owner((int) (ts + S - 1), U, G);
                    const int g0_fd = (int) run_fastdiv((ts + 1u) * (uint32_t) G - 1u, U_fd);
                    const int g1_fd = (int) run_fastdiv((ts + (uint32_t) S) * (uint32_t) G - 1u, U_fd);
                    CHECK(g0_64 == g0_fd && g1_64 == g1_fd, "owner fastdiv mismatch");
                    const int expected = (g1_64 > g0_64) ? (g1_64 - g0_64 + 1) : 0;
                    CHECK(arrivals[ht] == expected, "ticket arrivals mismatch ht=%d got=%d exp=%d",
                          ht, arrivals[ht], expected);
                }
            }
        }
    }
    std::printf("[PASS] Part 1: M=2..8 MFMA8 planner, fallbacks, OOB non-wrap & 32-bit fastdiv partitions\n");
}

// =================================================================================================
// PART 2: M=2..8 Lane-Accurate 256-Thread MFMA8 Emulator (P=2 & P=3, Randomized WG Orders)
// =================================================================================================
static void emulate_q8wv_mfma8(
        const q8_0_buf & W, const std::vector<float> & y, int64_t s1,
        int M, int P, int wg_override, const std::vector<int> & wg_order,
        std::vector<float> & out, int64_t out_s1) {
    const auto smp = q8wv_sm_make_plan(W.K, W.N, W.nb01, 0x100000u, s1, 0x200000u, M, 104, 2, true, wg_override);
    CHECK(smp.use_mfma8, "emulate_q8wv_mfma8 called on ineligible shape");
    CHECK((int) wg_order.size() == smp.G, "wg_order size != G");

    const int nblk = W.K / 32;
    const host_fastdiv S_fd = make_fastdiv((uint32_t) smp.S);
    const host_fastdiv U_fd = make_fastdiv((uint32_t) smp.U);
    const host_fastdiv G_fd = make_fastdiv((uint32_t) smp.G);

    // Poison activation pool with quiet NaN (0x7fc00000) to prove pre_i8 + OOB V# never read uninitialized cols!
    std::vector<uint8_t> act(smp.abytes);
    for (size_t i = 0; i + 4 <= act.size(); i += 4) {
        const uint32_t qnan = 0x7fc00000u;
        std::memcpy(act.data() + i, &qnan, 4);
    }
    std::vector<uint32_t> tickets(smp.n_ht, 0xdeadbeefu);

    // 1. Exact q8wv_mfma8_pre_i8 emulation (grid.y = pre_cols = (M+3)&~3, 8 lanes/block).
    for (int i = 0; i < smp.n_ht; ++i) {
        tickets[i] = 0u;
    }
    for (int c = 0; c < smp.pre_cols; ++c) {
        for (int blk = 0; blk < nblk; ++blk) {
            float v[32] = {};
            float amax = 0.0f;
            if (c < M) {
                for (int i = 0; i < 32; ++i) {
                    v[i] = y[(size_t) c * (size_t) s1 + (size_t) blk * 32 + i];
                    amax = std::fmax(amax, std::fabs(v[i]));
                }
            }
            const float d     = amax * (1.0f / 127.0f);
            const float d_inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const bool  ok_d  = (d > 0.0f) && std::isfinite(d) && std::isfinite(d_inv);
            uint8_t * st = act.data() + (size_t) (blk / Q8WV_SM_KS) * Q8WV_SM_A1;
            const int b = blk % Q8WV_SM_KS;
            for (int i4 = 0; i4 < 8; ++i4) {
                uint32_t q4 = 0u;
                if (ok_d) {
                    const uint32_t b0 = (uint32_t) (int8_t) (int) std::rintf(v[i4 * 4 + 0] * d_inv) & 0xffu;
                    const uint32_t b1 = (uint32_t) (int8_t) (int) std::rintf(v[i4 * 4 + 1] * d_inv) & 0xffu;
                    const uint32_t b2 = (uint32_t) (int8_t) (int) std::rintf(v[i4 * 4 + 2] * d_inv) & 0xffu;
                    const uint32_t b3 = (uint32_t) (int8_t) (int) std::rintf(v[i4 * 4 + 3] * d_inv) & 0xffu;
                    q4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                }
                const int gq  = i4 >> 1;
                const int sub = (i4 & 1) << 2;
                std::memcpy(st + b * 256 + (gq * Q8WV_SM_MAXM + c) * 8 + sub, &q4, 4);
            }
            const float d_out = ok_d ? d : 0.0f;
            std::memcpy(st + Q8WV_SM_AQ_B + (b * Q8WV_SM_MAXM + c) * 4, &d_out, 4);
        }
    }

    // 2. Poison part buffer with quiet NaN and output buffer with sentinel.
    std::vector<float> part((size_t) smp.G * 2 * Q8WV_SM_MAXM * Q8WV_SM_RT, std::nanf(""));
    const size_t out_total = (size_t) M * (size_t) out_s1;
    out.assign(out_total, -9999.0f);

    struct regs_t {
        std::array<uint32_t, 4> w[3];
        std::array<uint32_t, 4> a;
    };

    // Execute WGs in the requested randomized arrival order!
    for (int g : wg_order) {
        std::vector<uint8_t> lds(Q8WV_SM_LDS_B, 0xCCu);
        const int u0 = (int) run_fastdiv((uint32_t) g * (uint32_t) smp.U, G_fd);
        const int u1 = (int) run_fastdiv((uint32_t) (g + 1) * (uint32_t) smp.U, G_fd);

        std::array<uint32_t, Q8WV_SM_NT> vb0, vb1, vb2, ab0;
        for (int tid = 0; tid < Q8WV_SM_NT; ++tid) {
            vb0[tid] = q8wv_sm_vb_offset(tid,       W.nb01);
            vb1[tid] = q8wv_sm_vb_offset(tid + 256, W.nb01);
            vb2[tid] = q8wv_sm_vb_offset(tid + 512, W.nb01);
            ab0[tid] = q8wv_sm_ab_offset(tid,       M);
        }

        // Per-thread pipeline registers R[P][256]
        std::vector<std::array<regs_t, Q8WV_SM_NT>> R(P);
        int ui  = u0;
        int iht = (int) run_fastdiv((uint32_t) u0, S_fd);
        int iks = u0 - iht * smp.S;

        auto issue_next = [&](std::array<regs_t, Q8WV_SM_NT> & slot) {
            const bool live = ui < u1;
            const uint32_t sw = live ? ((uint32_t) iht * smp.tstride + (uint32_t) (iks * Q8WV_SM_ROWB)) : smp.wbytes;
            const uint32_t sa = live ? (uint32_t) (iks * Q8WV_SM_A1) : smp.abytes;
            for (int tid = 0; tid < Q8WV_SM_NT; ++tid) {
                slot[tid].w[0] = raw_buf_load_x4(W.data(), smp.wbytes, sw + vb0[tid], 0u);
                slot[tid].w[1] = raw_buf_load_x4(W.data(), smp.wbytes, sw + vb1[tid], 0u);
                slot[tid].w[2] = raw_buf_load_x4(W.data(), smp.wbytes, sw + vb2[tid], 0u);
                slot[tid].a    = raw_buf_load_x4(act.data(), smp.abytes, sa + ab0[tid], 0u);
            }
            ++ui;
            if (++iks == smp.S) {
                iks = 0;
                ++iht;
            }
        };

        auto commit = [&](const std::array<regs_t, Q8WV_SM_NT> & slot) {
            uint8_t * red = lds.data() + Q8WV_SM_WSTAGE + Q8WV_SM_A1;
            for (int tid = 0; tid < Q8WV_SM_NT; ++tid) {
                const int lane = tid & 63;
                std::memcpy(lds.data() + tid * 16, slot[tid].w[0].data(), 16);
                std::memcpy(lds.data() + (tid + 256) * 16, slot[tid].w[1].data(), 16);
                uint8_t * dst2 = tid < 32 ? (lds.data() + (tid + 512) * 16) : (red + lane * 16);
                std::memcpy(dst2, slot[tid].w[2].data(), 16);
                uint8_t * dsta = tid < Q8WV_SM_ACHUNKS ? (lds.data() + Q8WV_SM_WSTAGE + tid * 16) : (red + lane * 16);
                std::memcpy(dsta, slot[tid].a.data(), 16);
            }
        };

        // Per-thread accumulators acc[256][4]
        std::array<std::array<float, 4>, Q8WV_SM_NT> acc{};
        auto compute = [&]() {
            // Exact wave-level v_mfma_i32_16x16x16i8 emulation for each of the 4 waves (rg=w&1, kh=w>>1).
            for (int w = 0; w < 4; ++w) {
                const int rg = w & 1;
                const int kh = w >> 1;
                for (int ii = 0; ii < 4; ++ii) {
                    // Build srcA[16 rows][16 bytes] (from activation columns j&7, gq) and srcB[16 cols][16 bytes] (from weights).
                    uint32_t srcA_lo[64], srcA_hi[64], srcB_lo[64], srcB_hi[64];
                    float dw_l[64];
                    float da_l[64][4];
                    for (int lane = 0; lane < 64; ++lane) {
                        const int j  = lane & 15;
                        const int gq = lane >> 4;
                        const uint8_t * lw = lds.data() + (16 * rg + j) * Q8WV_SM_ROWB + (4 * kh) * 34;
                        const uint8_t * la = lds.data() + Q8WV_SM_WSTAGE + (4 * kh) * 256 + (gq * Q8WV_SM_MAXM + (j & 7)) * 8;
                        const uint8_t * ld = lds.data() + Q8WV_SM_WSTAGE + Q8WV_SM_AQ_B + (4 * kh) * 32 + (gq & 1) * 16;

                        uint32_t w0, w1;
                        if (ii % 2 == 0) {
                            uint32_t d0, d1, d2;
                            std::memcpy(&d0, lw + 34 * ii + 8 * gq + 0, 4);
                            std::memcpy(&d1, lw + 34 * ii + 8 * gq + 4, 4);
                            std::memcpy(&d2, lw + 34 * ii + 8 * gq + 8, 4);
                            w0 = alignbyte_u32(d1, d0, 2);
                            w1 = alignbyte_u32(d2, d1, 2);
                        } else {
                            std::memcpy(&w0, lw + 34 * ii + 2 + 8 * gq + 0, 4);
                            std::memcpy(&w1, lw + 34 * ii + 2 + 8 * gq + 4, 4);
                        }
                        ggml_fp16_t d16;
                        std::memcpy(&d16, lw + 34 * ii, 2);
                        dw_l[lane] = ggml_fp16_to_fp32(d16);
                        std::memcpy(&srcA_lo[lane], la + ii * 256 + 0, 4);
                        std::memcpy(&srcA_hi[lane], la + ii * 256 + 4, 4);
                        std::memcpy(da_l[lane], ld + ii * 32, 16);
                        srcB_lo[lane] = w0;
                        srcB_hi[lane] = w1;
                    }
                    // v_mfma_i32_16x16x16i8 semantics on gfx90a:
                    // D[row = 4*gq + r][col = j] = sum_{k_grp=0..3} dp4a(srcA[lane = 16*k_grp + row], srcB[lane = 16*k_grp + col])
                    for (int lane = 0; lane < 64; ++lane) {
                        const int tid = w * 64 + lane;
                        const int j   = lane & 15;
                        const int gq  = lane >> 4;
                        for (int r = 0; r < 4; ++r) {
                            const int mrow = 4 * gq + r;
                            int32_t s = 0;
                            for (int kg = 0; kg < 4; ++kg) {
                                s = dp4a_i8(srcA_lo[16 * kg + mrow], srcB_lo[16 * kg + j], s);
                                s = dp4a_i8(srcA_hi[16 * kg + mrow], srcB_hi[16 * kg + j], s);
                            }
                            CHECK(std::isfinite(dw_l[lane]) && std::isfinite(da_l[lane][r]),
                                  "non-finite scale in mfma8 compute lane=%d r=%d", lane, r);
                            acc[tid][r] += (float) s * (dw_l[lane] * da_l[lane][r]);
                        }
                    }
                }
            }
        };

        int cht = (int) run_fastdiv((uint32_t) u0, S_fd);
        int cks = u0 - cht * smp.S;
        auto end_of_unit = [&](int uc) {
            if (cks == smp.S - 1 || uc == u1 - 1) {
                float * rf = reinterpret_cast<float *>(lds.data() + Q8WV_SM_WSTAGE + Q8WV_SM_A1);
                for (int w = 0; w < 4; ++w) {
                    const int rg = w & 1;
                    const int kh = w >> 1;
                    if (kh == 1) {
                        for (int lane = 0; lane < 32; ++lane) {
                            const int tid = w * 64 + lane;
                            for (int r = 0; r < 4; ++r) {
                                rf[(rg * 4 + r) * 32 + lane] = acc[tid][r];
                            }
                        }
                    }
                }
                for (int w = 0; w < 4; ++w) {
                    const int rg = w & 1;
                    const int kh = w >> 1;
                    if (kh == 0) {
                        for (int lane = 0; lane < 32; ++lane) {
                            const int tid  = w * 64 + lane;
                            const int j    = lane & 15;
                            const int c0_f = 4 * (lane >> 4);
                            const int ts   = cht * smp.S;
                            const bool full = ts >= u0 && ts + smp.S <= u1;
                            if (full) {
                                const int row = cht * Q8WV_SM_RT + 16 * rg + j;
                                if (row < W.N) {
                                    for (int r = 0; r < 4; ++r) {
                                        const float v = acc[tid][r] + rf[(rg * 4 + r) * 32 + lane];
                                        if (c0_f + r < M) {
                                            out[(size_t) (c0_f + r) * (size_t) out_s1 + row] = v;
                                        }
                                    }
                                }
                            } else {
                                const int slot = q8wv_sm_part_slot(ts, u0);
                                float * pp = part.data() + ((size_t) g * 2 + (size_t) slot) * (Q8WV_SM_MAXM * Q8WV_SM_RT)
                                             + c0_f * Q8WV_SM_RT + 16 * rg + j;
                                for (int r = 0; r < 4; ++r) {
                                    const float v = acc[tid][r] + rf[(rg * 4 + r) * 32 + lane];
                                    if (c0_f + r < M) {
                                        pp[r * Q8WV_SM_RT] = v;
                                    }
                                }
                            }
                        }
                    }
                }
                for (int tid = 0; tid < Q8WV_SM_NT; ++tid) {
                    acc[tid] = {0.0f, 0.0f, 0.0f, 0.0f};
                }
            }
            if (++cks == smp.S) {
                cks = 0;
                ++cht;
            }
        };

        for (int jj = 0; jj < P; ++jj) {
            issue_next(R[jj]);
        }
        int u = u0;
        do {
            for (int jj = 0; jj < P; ++jj) {
                commit(R[jj]);
                issue_next(R[jj]);
                if (u + jj < u1) {
                    compute();
                    end_of_unit(u + jj);
                }
            }
            u += P;
        } while (u < u1);

        // Non-blocking last-CTA deterministic ticket epilogue (exact mirror of q8wv_mfma8_det_epilogue).
        int htA, htB;
        bool pA, pB;
        q8wv_sm_epilogue_tiles(u0, u1, smp.S, htA, htB, pA, pB);
        if (pA || pB) {
            uint32_t s_last[2] = {0u, 0u};
            if (pA) {
                const uint32_t ts = (uint32_t) (htA * smp.S);
                const uint32_t g0 = run_fastdiv((ts + 1u) * (uint32_t) smp.G - 1u, U_fd);
                const uint32_t g1 = run_fastdiv((ts + (uint32_t) smp.S) * (uint32_t) smp.G - 1u, U_fd);
                const uint32_t prev = tickets[htA]++;
                s_last[0] = (prev == (g1 - g0)) ? 1u : 0u;
            }
            if (pB) {
                const uint32_t ts = (uint32_t) (htB * smp.S);
                const uint32_t g0 = run_fastdiv((ts + 1u) * (uint32_t) smp.G - 1u, U_fd);
                const uint32_t g1 = run_fastdiv((ts + (uint32_t) smp.S) * (uint32_t) smp.G - 1u, U_fd);
                const uint32_t prev = tickets[htB]++;
                s_last[1] = (prev == (g1 - g0)) ? 1u : 0u;
            }
            for (int k = 0; k < 2; ++k) {
                if (!s_last[k]) {
                    continue;
                }
                const int ht = (k == 0) ? htA : htB;
                const uint32_t ts = (uint32_t) (ht * smp.S);
                const int g0 = (int) run_fastdiv((ts + 1u) * (uint32_t) smp.G - 1u, U_fd);
                const int g1 = (int) run_fastdiv((ts + (uint32_t) smp.S) * (uint32_t) smp.G - 1u, U_fd);
                for (int tid = 0; tid < M * Q8WV_SM_RT; ++tid) {
                    const int col = tid >> 5;
                    const int rl  = tid & 31;
                    const int row = ht * Q8WV_SM_RT + rl;
                    if (row < W.N) {
                        float sum = 0.0f;
                        for (int gg = g0; gg <= g1; ++gg) {
                            const int u0_gg = (int) run_fastdiv((uint32_t) gg * (uint32_t) smp.U, G_fd);
                            const int sl    = q8wv_sm_part_slot((int) ts, u0_gg);
                            const float v   = part[((size_t) gg * 2 + (size_t) sl) * (Q8WV_SM_MAXM * Q8WV_SM_RT)
                                                   + col * Q8WV_SM_RT + rl];
                            CHECK(std::isfinite(v), "unwritten partial read gg=%d sl=%d", gg, sl);
                            sum += v;
                        }
                        out[(size_t) col * (size_t) out_s1 + row] = sum;
                    }
                }
            }
        }
    }

    W.check_canaries("q8wv_mfma8");
    // Verify padding between N and out_s1 was NEVER touched!
    for (int col = 0; col < M; ++col) {
        for (int64_t r = W.N; r < out_s1; ++r) {
            CHECK(out[(size_t) col * (size_t) out_s1 + r] == -9999.0f,
                  "OOB write into out padding col=%d r=%lld", col, (long long) r);
        }
    }
}

static void test_m28_emulator() {
    struct case_t {
        int N, K, M, wg_override;
        int s1_pad, out_pad;
        bool special;
    };
    const case_t cases[] = {
        {1,   256, 2, 1,  0,  3, false},
        {17,  512, 3, 2,  16, 5, false},
        {31,  768, 4, 3,  0,  7, false},
        {33,  512, 5, 4,  8,  1, false},
        {63,  768, 6, 5,  0,  9, false},
        {64, 1024, 7, 7,  12, 4, false},
        {97, 1280, 8, 13, 0, 11, false},
        {35,  512, 8, 9,  4,  2, true},  // zeros + subnormals + split-K across 4+ WGs!
    };

    double worst_nmse = 0.0;
    double worst_q_nmse = 0.0;
    int total_runs = 0;
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const auto & c = cases[ci];
        const q8_0_buf W = make_q8_0_weights(c.N, c.K, 0x1000ull + ci * 97ull, c.special);
        const int64_t s1 = c.K + c.s1_pad;
        const int64_t out_s1 = c.N + c.out_pad;
        std::vector<float> y((size_t) c.M * (size_t) s1, std::nanf("")); // NaN in padding to catch OOB reads!
        rng64 r(0x2000ull + ci * 131ull);
        for (int col = 0; col < c.M; ++col) {
            for (int k = 0; k < c.K; ++k) {
                float val = r.next_f32(-1.5f, 1.5f);
                if (c.special) {
                    if (col == 0) {
                        val = 0.0f; // entire zero column
                    } else if ((k / 32) == 1) {
                        val = (k & 1) ? 1e-40f : -1e-39f; // subnormals!
                    } else if ((k / 32) == 3) {
                        val = 0.0f; // zero block
                    }
                }
                y[(size_t) col * (size_t) s1 + k] = val;
            }
        }

        // Exact F64 reference over unquantized y AND exact F64 reference over Q8-quantized y.
        std::vector<double> y_q((size_t) c.M * (size_t) c.K, 0.0);
        for (int col = 0; col < c.M; ++col) {
            for (int b = 0; b < c.K / 32; ++b) {
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    amax = std::fmax(amax, std::fabs(y[(size_t) col * (size_t) s1 + b * 32 + i]));
                }
                const float d     = amax * (1.0f / 127.0f);
                const float d_inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                const bool  ok_d  = (d > 0.0f) && std::isfinite(d) && std::isfinite(d_inv);
                for (int i = 0; i < 32; ++i) {
                    const int8_t q = ok_d ? (int8_t) (int) std::rintf(y[(size_t) col * (size_t) s1 + b * 32 + i] * d_inv) : (int8_t) 0;
                    y_q[(size_t) col * c.K + b * 32 + i] = ok_d ? ((double) d * (double) q) : 0.0;
                }
            }
        }
        std::vector<double> ref((size_t) c.M * (size_t) c.N, 0.0);
        std::vector<double> q_ref((size_t) c.M * (size_t) c.N, 0.0);
        for (int col = 0; col < c.M; ++col) {
            for (int row = 0; row < c.N; ++row) {
                double sum = 0.0, qsum = 0.0;
                for (int k = 0; k < c.K; ++k) {
                    const double w = (double) W.deq[(size_t) row * c.K + k];
                    sum  += w * (double) y[(size_t) col * (size_t) s1 + k];
                    qsum += w * y_q[(size_t) col * c.K + k];
                }
                ref[(size_t) col * c.N + row]   = sum;
                q_ref[(size_t) col * c.N + row] = qsum;
            }
        }

        const auto smp = q8wv_sm_make_plan(c.K, c.N, W.nb01, 0x100000u, s1, 0x200000u, c.M, 104, 2, true, c.wg_override);
        std::vector<int> order(smp.G);
        std::iota(order.begin(), order.end(), 0);

        std::vector<float> out_p2_ref, out_p3_ref;
        emulate_q8wv_mfma8(W, y, s1, c.M, 2, c.wg_override, order, out_p2_ref, out_s1);
        emulate_q8wv_mfma8(W, y, s1, c.M, 3, c.wg_override, order, out_p3_ref, out_s1);
        CHECK(std::memcmp(out_p2_ref.data(), out_p3_ref.data(), out_p2_ref.size() * sizeof(float)) == 0,
              "P=2 vs P=3 NOT bit-exact on case %zu", ci);

        // Extract valid [M][N] outputs and check q_NMSE < 1e-11 AND NMSE < 1e-4.
        std::vector<float> compact((size_t) c.M * (size_t) c.N);
        for (int col = 0; col < c.M; ++col) {
            for (int row = 0; row < c.N; ++row) {
                compact[(size_t) col * c.N + row] = out_p3_ref[(size_t) col * (size_t) out_s1 + row];
            }
        }
        const double q_nmse = compute_nmse(q_ref, compact);
        worst_q_nmse = std::max(worst_q_nmse, q_nmse);
        CHECK(q_nmse < 1e-11, "M=2..8 case %zu quantized-F64 parity failed: q_nmse=%g >= 1e-11", ci, q_nmse);

        const double nmse = compute_nmse(ref, compact);
        worst_nmse = std::max(worst_nmse, nmse);
        CHECK(nmse < 1e-4, "M=2..8 case %zu (N=%d K=%d M=%d) NMSE=%g >= 1e-4", ci, c.N, c.K, c.M, nmse);

        // Bit-exact determinism across 12 randomized WG arrival orders (reverse + 11 Fisher-Yates shuffles).
        rng64 sr(0x9000ull + ci * 17ull);
        for (int trial = 0; trial < 12; ++trial) {
            std::vector<int> shuf = order;
            if (trial == 0) {
                std::reverse(shuf.begin(), shuf.end());
            } else {
                for (int i = smp.G - 1; i > 0; --i) {
                    const int j = (int) (sr.next_u64() % (uint64_t) (i + 1));
                    std::swap(shuf[i], shuf[j]);
                }
            }
            std::vector<float> out_shuf;
            emulate_q8wv_mfma8(W, y, s1, c.M, (trial & 1) ? 3 : 2, c.wg_override, shuf, out_shuf, out_s1);
            CHECK(std::memcmp(out_p3_ref.data(), out_shuf.data(), out_p3_ref.size() * sizeof(float)) == 0,
                  "M=2..8 non-deterministic across WG arrival order! case=%zu trial=%d", ci, trial);
            ++total_runs;
        }
    }
    std::printf("[PASS] Part 2: M=2..8 MFMA8 256T emulator (P=2/P=3 bit-exact, %d shuffled WG runs, worst q_NMSE=%.3e < 1e-11, worst NMSE=%.3e < 1e-4)\n",
                total_runs, worst_q_nmse, worst_nmse);
}

// =================================================================================================
// PART 3: M=1 Fused-Quantize Coalesced GEMV + SwiGLU Planner, Byte Coverage & 256T Emulator
// =================================================================================================
static void test_m1_planner_and_layout() {
    // 1. LDS budget (<= 8,192 B -> 8 WGs/CU = 32 waves/CU on gfx90a).
    CHECK(Q8M1_LDS_B == 8064 && Q8M1_LDS_B <= 8192, "unexpected Q8M1_LDS_B=%d", Q8M1_LDS_B);

    // 2. Exact 68-B pair quad-lane byte coverage proof across 32 Q8_0 blocks (1,088 B).
    int cover[1088] = {};
    for (int lane = 0; lane < 64; ++lane) {
        const uint32_t x4 = q8m1_lane_x4_off(lane);
        const uint32_t x1 = q8m1_lane_x1_off(lane);
        CHECK((x4 & 3u) == 0u && x4 + 16u <= 1088u, "bad x4_off lane=%d off=%u", lane, x4);
        for (uint32_t b = 0; b < 16u; ++b) {
            cover[x4 + b]++;
        }
        if ((lane & 3) == 1) {
            CHECK(x1 == x4 + 16u && (x1 & 3u) == 0u && x1 + 4u <= 1088u,
                  "bad x1_off lane=%d x1=%u x4=%u", lane, x1, x4);
            for (uint32_t b = 0; b < 4u; ++b) {
                cover[x1 + b]++;
            }
        } else {
            CHECK(x1 == Q8M1_OOB, "non-q1 lane must have OOB x1_off");
        }
    }
    for (int b = 0; b < 1088; ++b) {
        CHECK(cover[b] == 1, "byte %d covered %d times (expected exact 1 = 1.000x zero-overfetch)", b, cover[b]);
    }

    // 3. Planner checks across Qwen3.8-27B shapes + fallbacks.
    {
        const auto p_qkv = q8m1_make_plan(5120, 5120, 5440, 0x100000u, 0u, false, 0x200000u, 104, true, 0);
        CHECK(p_qkv.eligible && p_qkv.yt == 2 && p_qkv.G == 640 && p_qkv.n_rnd == 1, "bad QKV plan");
        const auto p_gu  = q8m1_make_plan(5120, 17408, 5440, 0x100000u, 0x300000u, true, 0x200000u, 104, true, 0);
        CHECK(p_gu.eligible && p_gu.yt == 2 && p_gu.G == 2176 && p_gu.n_rnd == 1, "bad gate+up plan");
        const auto p_dn  = q8m1_make_plan(17408, 5120, 18496, 0x100000u, 0u, false, 0x200000u, 104, true, 0);
        CHECK(p_dn.eligible && p_dn.yt == 2 && p_dn.G == 640 && p_dn.n_rnd == 1, "bad down plan");
        const auto p_lm  = q8m1_make_plan(5120, 248320, 5440, 0x100000u, 0u, false, 0x200000u, 104, true, 0);
        CHECK(p_lm.eligible && p_lm.yt == 4 && p_lm.G == 624 && p_lm.n_rnd == 25, "bad lm_head plan");
    }
    // Fallbacks
    CHECK(!q8m1_make_plan(5120, 5120, 5440, 0x100000u, 0u, false, 0x200000u, 104, false, 0).eligible, "OPT=0 must disable");
    CHECK(!q8m1_make_plan(32,   5120, 34,   0x100000u, 0u, false, 0x200000u, 104, true, 0).eligible,  "K=32 must reject");
    CHECK(!q8m1_make_plan(96,   5120, 102,  0x100000u, 0u, false, 0x200000u, 104, true, 0).eligible,  "K=96 (K%%64!=0) must reject");
    CHECK(!q8m1_make_plan(5120, 5120, 5440, 0x100002u, 0u, false, 0x200000u, 104, true, 0).eligible,  "unaligned W must reject");
    CHECK(!q8m1_make_plan(5120, 5120, 5440, 0x100000u, 0x300002u, true, 0x200000u, 104, true, 0).eligible, "unaligned gate must reject");
    CHECK(!q8m1_make_plan(5120, 5120, 5440, 0x100000u, 0u, false, 0x200004u, 104, true, 0).eligible,  "unaligned y must reject");
    CHECK(!q8m1_make_plan(5120, 500000, 5440, 0x100000u, 0u, false, 0x200000u, 104, true, 0).eligible, "oversized >2GiB must reject");
    std::printf("[PASS] Part 3a: M=1 planner, fallbacks & exact 1.000x 68-B quad-pair coverage\n");
}

static float host_silu(float x) {
    return x / (1.0f + std::exp(-x));
}

// Exact 64-lane DPP reduction mirror of q8m1_dpp_reduce2 / q8m1_dpp_reduce4.
static float dpp_reduce_wave64(const std::array<float, 64> & in) {
    std::array<float, 64> v = in;
    std::array<float, 64> next{};
    // 1) quad_perm:[1,0,3,2]
    for (int l = 0; l < 64; ++l) { next[l] = v[l] + v[l ^ 1]; }
    v = next;
    // 2) quad_perm:[2,3,0,1]
    for (int l = 0; l < 64; ++l) { next[l] = v[l] + v[l ^ 2]; }
    v = next;
    // 3) row_shr:4 (within 16-lane row, lanes 0..3 add 0 via bound_ctrl:0)
    for (int l = 0; l < 64; ++l) {
        const int r = l & 15;
        next[l] = v[l] + (r >= 4 ? v[l - 4] : 0.0f);
    }
    v = next;
    // 4) row_shr:8
    for (int l = 0; l < 64; ++l) {
        const int r = l & 15;
        next[l] = v[l] + (r >= 8 ? v[l - 8] : 0.0f);
    }
    v = next;
    // 5) row_bcast:15 row_mask:0xa (rows 1 and 3 receive lane 15 of rows 0 and 2)
    next = v;
    for (int l = 0; l < 64; ++l) {
        const int row = l >> 4;
        if (row == 1 || row == 3) {
            next[l] = v[l] + v[(row - 1) * 16 + 15];
        }
    }
    v = next;
    // 6) row_bcast:31 row_mask:0xc (rows 2 and 3 receive lane 31)
    next = v;
    for (int l = 0; l < 64; ++l) {
        const int row = l >> 4;
        if (row == 2 || row == 3) {
            next[l] = v[l] + v[31];
        }
    }
    return next[63];
}

static void emulate_q8m1_gemv(
        const q8_0_buf & W, const q8_0_buf * W_gate, const std::vector<float> & y,
        int yt, int ncu, const std::vector<int> & wg_order, std::vector<float> & dst,
        const std::vector<float> * x_bias = nullptr, bool inplace_bias = false) {
    const bool fused = (W_gate != nullptr);
    const auto plan = q8m1_make_plan(W.K, W.N, W.nb01, 0x100000u,
                                     fused ? 0x300000u : 0u, fused, 0x200000u, ncu, true, fused ? 0 : yt);
    CHECK(plan.eligible, "emulate_q8m1_gemv called on ineligible shape");
    CHECK((int) wg_order.size() == plan.G, "wg_order size != G");
    const int YT = plan.yt;
    const int NROW = fused ? (2 * YT) : YT;

    const size_t pad = 17;
    dst.assign((size_t) W.N + pad, -7777.0f);
    if (x_bias != nullptr && inplace_bias) {
        CHECK((int) x_bias->size() == W.N, "x_bias size != N");
        std::copy(x_bias->begin(), x_bias->end(), dst.begin());
    }
    const float * bias_ptr = (x_bias == nullptr) ? nullptr : (inplace_bias ? dst.data() : x_bias->data());

    for (int bidx : wg_order) {
        std::array<uint32_t, Q8M1_KPAGE * 8> s_yq;
        std::array<float, Q8M1_KPAGE>        s_yd;
        // Poison LDS with NaNs before execution!
        s_yq.fill(0xdeadbeefu);
        s_yd.fill(std::nanf(""));
        int cur_page = -1;

        for (int rnd = 0; rnd < plan.n_rnd; ++rnd) {
            const int wg_tile = rnd * plan.G + bidx;
            if (wg_tile >= plan.n_wg_tiles) {
                break;
            }
            // Per-thread accumulators [4 waves][64 lanes][NROW]
            std::array<std::array<std::array<float, 4>, 64>, 4> acc{};

            for (int page_b0 = 0; page_b0 < plan.nblk; page_b0 += Q8M1_KPAGE) {
                const int page_blks = std::min(Q8M1_KPAGE, plan.nblk - page_b0);
                const int n_steps   = (page_blks + 31) >> 5;

                if (cur_page != page_b0) {
                    // Exact q8m1_quantize_page_lds across 256 threads (32 blocks/pass).
                    for (int b_off = 0; b_off < page_blks; b_off += 32) {
                        for (int b_tid = 0; b_tid < 32; ++b_tid) {
                            const int bl = b_off + b_tid;
                            const int bg = page_b0 + bl;
                            float v[32] = {};
                            float amax = 0.0f;
                            if (bg < plan.nblk) {
                                for (int i = 0; i < 32; ++i) {
                                    v[i] = y[(size_t) bg * 32 + i];
                                    amax = std::fmax(amax, std::fabs(v[i]));
                                }
                            }
                            const float d     = amax * (1.0f / 127.0f);
                            const float d_inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                            const bool  ok_d  = (d > 0.0f) && std::isfinite(d) && std::isfinite(d_inv);
                            for (int i4 = 0; i4 < 8; ++i4) {
                                uint32_t q4 = 0u;
                                if (ok_d) {
                                    const uint32_t b0 = (uint32_t) (int8_t) (int) std::rintf(v[i4 * 4 + 0] * d_inv) & 0xffu;
                                    const uint32_t b1 = (uint32_t) (int8_t) (int) std::rintf(v[i4 * 4 + 1] * d_inv) & 0xffu;
                                    const uint32_t b2 = (uint32_t) (int8_t) (int) std::rintf(v[i4 * 4 + 2] * d_inv) & 0xffu;
                                    const uint32_t b3 = (uint32_t) (int8_t) (int) std::rintf(v[i4 * 4 + 3] * d_inv) & 0xffu;
                                    q4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                                }
                                s_yq[bl * 8 + i4] = q4;
                            }
                            s_yd[bl] = ok_d ? d : 0.0f;
                        }
                    }
                    cur_page = page_b0;
                }

                // Stream steps s = 0 .. n_steps-1 with exact quad-lane 68-B load + DPP quad_perm + alignbyte + dp4a.
                for (int w = 0; w < 4; ++w) {
                    const int row0 = (wg_tile * Q8M1_NWAVES + w) * YT;
                    uint32_t voff_x4[64][4];
                    for (int lane = 0; lane < 64; ++lane) {
                        const uint32_t x4_off = q8m1_lane_x4_off(lane);
                        for (int yi = 0; yi < YT; ++yi) {
                            const int row = row0 + yi;
                            voff_x4[lane][yi] = (row < W.N) ? ((uint32_t) row * (uint32_t) W.nb01 + x4_off) : Q8M1_OOB;
                        }
                    }
                    for (int s = 0; s < n_steps; ++s) {
                        const int k0 = page_b0 + s * 32;
                        const uint32_t soff = (uint32_t) (k0 * 34);
                        const uint32_t soff_x1 = soff + 16u;

                        std::array<uint32_t, 4> wv[4][64];
                        uint32_t w4[4][64];
                        for (int lane = 0; lane < 64; ++lane) {
                            const int m = lane >> 2;
                            const int q = lane & 3;
                            const bool pair_ok = (k0 + 2 * m) < plan.nblk;
                            const bool x1_ok   = pair_ok && (q == 1);
                            for (int yi = 0; yi < YT; ++yi) {
                                const uint32_t vx4 = pair_ok ? voff_x4[lane][yi] : Q8M1_OOB;
                                const uint32_t vx1 = x1_ok   ? voff_x4[lane][yi] : Q8M1_OOB;
                                wv[yi][lane] = raw_buf_load_x4(W.data(), plan.wbytes, vx4, soff);
                                w4[yi][lane] = raw_buf_load_x1(W.data(), plan.wbytes, vx1, soff_x1);
                                if (fused) {
                                    wv[YT + yi][lane] = raw_buf_load_x4(W_gate->data(), plan.wbytes, vx4, soff);
                                    w4[YT + yi][lane] = raw_buf_load_x1(W_gate->data(), plan.wbytes, vx1, soff_x1);
                                }
                            }
                        }

                        // Exact q8m1_dot_row per lane & row.
                        for (int r = 0; r < NROW; ++r) {
                            // Precompute quad_perm:[1,1,1,1] (0x55) and quad_perm:[0,0,1,1] (0x50) per quad.
                            for (int lane = 0; lane < 64; ++lane) {
                                const int base = lane & ~3;
                                const int q    = lane & 3;
                                const int hb   = lane & 1;
                                const int bl   = s * 32 + (lane >> 1);
                                const uint32_t sh = (q & 2) ? 0u : 2u;

                                const uint32_t w0 = wv[r][lane][0];
                                const uint32_t w1 = wv[r][lane][1];
                                const uint32_t w2 = wv[r][lane][2];
                                const uint32_t w3 = wv[r][lane][3];
                                const uint32_t b4 = w4[r][lane];

                                const uint32_t q1_w0 = wv[r][base + 1][0];
                                const uint32_t tail  = (q == 0) ? q1_w0 : b4;

                                // src_d on lane 0 is w0, on lane 1 is b4; quad_perm:[0,0,1,1] gives q=0,1 -> lane 0, q=2,3 -> lane 1.
                                const uint32_t d_w  = (q < 2) ? wv[r][base + 0][0] : w4[r][base + 1];
                                const uint16_t dw16 = (uint16_t) ((q & 2) ? (d_w >> 16) : (d_w & 0xffffu));
                                const float dw = ggml_fp16_to_fp32((ggml_fp16_t) dw16);
                                const float da = s_yd[bl];
                                CHECK(std::isfinite(dw) && std::isfinite(da), "non-finite scale in q8m1");

                                const uint32_t qw0 = alignbyte_u32(w1,   w0, sh);
                                const uint32_t qw1 = alignbyte_u32(w2,   w1, sh);
                                const uint32_t qw2 = alignbyte_u32(w3,   w2, sh);
                                const uint32_t qw3 = alignbyte_u32(tail, w3, sh);

                                int32_t dp = dp4a_i8(qw0, s_yq[bl * 8 + hb * 4 + 0], 0);
                                dp         = dp4a_i8(qw1, s_yq[bl * 8 + hb * 4 + 1], dp);
                                dp         = dp4a_i8(qw2, s_yq[bl * 8 + hb * 4 + 2], dp);
                                dp         = dp4a_i8(qw3, s_yq[bl * 8 + hb * 4 + 3], dp);
                                acc[w][lane][r] += (float) dp * (dw * da);
                            }
                        }
                    }
                }
            }

            // Interleaved 64-lane DPP reduction & writeback.
            for (int w = 0; w < 4; ++w) {
                const int row0 = (wg_tile * Q8M1_NWAVES + w) * YT;
                float tot[4] = {};
                for (int r = 0; r < NROW; ++r) {
                    std::array<float, 64> lanes{};
                    for (int l = 0; l < 64; ++l) {
                        lanes[l] = acc[w][l][r];
                    }
                    tot[r] = dpp_reduce_wave64(lanes);
                }
                for (int yi = 0; yi < YT; ++yi) {
                    const int row = row0 + yi;
                    if (row < W.N) {
                        if (fused) {
                            dst[row] = tot[yi] * host_silu(tot[YT + yi]);
                        } else {
                            float val = tot[yi];
                            if (bias_ptr != nullptr) {
                                val += bias_ptr[row];
                            }
                            dst[row] = val;
                        }
                    }
                }
            }
        }
    }

    W.check_canaries("q8m1_W");
    if (W_gate) {
        W_gate->check_canaries("q8m1_W_gate");
    }
    for (size_t r = (size_t) W.N; r < dst.size(); ++r) {
        CHECK(dst[r] == -7777.0f, "OOB write past N in q8m1 dst[%zu]", r);
    }
}

static void test_m1_emulator() {
    struct case_t {
        int N, K, yt, ncu;
        bool fused, special;
    };
    const case_t cases[] = {
        {1,   64,    2, 104, false, false}, // minimum K=64 (2 blocks), N=1 boundary
        {17,  64,    2, 104, false, false}, // minimum K=64 (2 blocks), N=17 statistical NMSE
        {3,   192,   2, 104, false, false}, // K%256!=0, N=3
        {17,  1088,  2, 104, false, false}, // 2 steps with partial 2nd step (34 blocks)
        {31,  5120,  2, 104, false, false}, // 1 full Qwen hidden size, N%32!=0
        {63,  5120,  4, 104, false, false}, // YT=4 explicit
        {65,  7168,  2, 1,   false, false}, // exact 1 full LDS page + multi-round persistent (ncu=1 -> G=8, n_rnd=2)
        {37,  7232,  2, 1,   false, true},  // 2 LDS pages (224 + 2 blocks) + multi-round + zeros/subnormals!
        {19,  14400, 2, 104, false, false}, // 3 LDS pages (224 + 224 + 2 blocks)
        {33,  192,   2, 104, true,  false}, // fused SwiGLU K%256!=0, N=33
        {75,  5120,  2, 1,   true,  false}, // fused SwiGLU persistent multi-round (ncu=1 -> G=6, n_rnd=2)
        {29,  7232,  2, 1,   true,  true},  // fused SwiGLU 2 LDS pages + multi-round + subnormals/zeros!
    };

    double worst_nmse = 0.0;
    double worst_q_nmse = 0.0;
    int total_runs = 0;
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const auto & c = cases[ci];
        const q8_0_buf W = make_q8_0_weights(c.N, c.K, 0x3000ull + ci * 101ull, c.special);
        q8_0_buf Wg;
        if (c.fused) {
            Wg = make_q8_0_weights(c.N, c.K, 0x4000ull + ci * 103ull, c.special);
        }
        std::vector<float> y(c.K);
        rng64 r(0x5000ull + ci * 107ull);
        for (int k = 0; k < c.K; ++k) {
            float val = r.next_f32(-1.2f, 1.2f);
            if (c.special) {
                if ((k / 32) == 0) { val = 0.0f; }
                else if ((k / 32) == 1) { val = (k & 1) ? 1e-40f : -1e-39f; }
            }
            y[k] = val;
        }

        // Exact F64 reference over unquantized y AND exact F64 reference over Q8-quantized y (proves 0 lane/DPP/align errors).
        std::vector<double> y_q(c.K, 0.0);
        for (int b = 0; b < c.K / 32; ++b) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                amax = std::fmax(amax, std::fabs(y[b * 32 + i]));
            }
            const float d     = amax * (1.0f / 127.0f);
            const float d_inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const bool  ok_d  = (d > 0.0f) && std::isfinite(d) && std::isfinite(d_inv);
            for (int i = 0; i < 32; ++i) {
                const int8_t q = ok_d ? (int8_t) (int) std::rintf(y[b * 32 + i] * d_inv) : (int8_t) 0;
                y_q[b * 32 + i] = ok_d ? ((double) d * (double) q) : 0.0;
            }
        }
        std::vector<double> ref(c.N, 0.0);
        std::vector<double> q_ref(c.N, 0.0);
        for (int row = 0; row < c.N; ++row) {
            double su = 0.0, sg = 0.0, qsu = 0.0, qsg = 0.0;
            for (int k = 0; k < c.K; ++k) {
                const double wu = (double) W.deq[(size_t) row * c.K + k];
                su  += wu * (double) y[k];
                qsu += wu * y_q[k];
                if (c.fused) {
                    const double wg = (double) Wg.deq[(size_t) row * c.K + k];
                    sg  += wg * (double) y[k];
                    qsg += wg * y_q[k];
                }
            }
            ref[row]   = c.fused ? (su * (sg / (1.0 + std::exp(-sg)))) : su;
            q_ref[row] = c.fused ? (qsu * (qsg / (1.0 + std::exp(-qsg)))) : qsu;
        }

        const auto plan = q8m1_make_plan(c.K, c.N, W.nb01, 0x100000u,
                                         c.fused ? 0x300000u : 0u, c.fused, 0x200000u, c.ncu, true, c.fused ? 0 : c.yt);
        std::vector<int> order(plan.G);
        std::iota(order.begin(), order.end(), 0);

        std::vector<float> dst_ref;
        emulate_q8m1_gemv(W, c.fused ? &Wg : nullptr, y, c.yt, c.ncu, order, dst_ref);

        std::vector<float> compact(dst_ref.begin(), dst_ref.begin() + c.N);
        const double q_nmse = compute_nmse(q_ref, compact);
        worst_q_nmse = std::max(worst_q_nmse, q_nmse);
        CHECK(q_nmse < 1e-11, "M=1 case %zu quantized-F64 parity failed: q_nmse=%g >= 1e-11", ci, q_nmse);

        const double nmse = compute_nmse(ref, compact);
        if (c.N > 1) {
            worst_nmse = std::max(worst_nmse, nmse);
            CHECK(nmse < 1e-4, "M=1 case %zu (N=%d K=%d yt=%d fused=%d) NMSE=%g >= 1e-4",
                  ci, c.N, c.K, c.yt, c.fused ? 1 : 0, nmse);
        } else {
            CHECK(nmse < 1e-3, "M=1 single-scalar N=1 case %zu NMSE=%g >= 1e-3", ci, nmse);
        }

        // Bit-exact determinism across 12 randomized WG orders.
        rng64 sr(0x7000ull + ci * 29ull);
        for (int trial = 0; trial < 12; ++trial) {
            std::vector<int> shuf = order;
            if (trial == 0) {
                std::reverse(shuf.begin(), shuf.end());
            } else {
                for (int i = plan.G - 1; i > 0; --i) {
                    const int j = (int) (sr.next_u64() % (uint64_t) (i + 1));
                    std::swap(shuf[i], shuf[j]);
                }
            }
            std::vector<float> dst_shuf;
            emulate_q8m1_gemv(W, c.fused ? &Wg : nullptr, y, c.yt, c.ncu, shuf, dst_shuf);
            CHECK(std::memcmp(dst_ref.data(), dst_shuf.data(), dst_ref.size() * sizeof(float)) == 0,
                  "M=1 non-deterministic across WG order! case=%zu trial=%d", ci, trial);
            ++total_runs;
        }
    }
    std::printf("[PASS] Part 3b: M=1 fused-quantize GEMV+SwiGLU 256T emulator (%d shuffled WG runs, worst q_NMSE=%.3e < 1e-11, worst NMSE=%.3e < 1e-4)\n",
                total_runs, worst_q_nmse, worst_nmse);
}

static void test_m1_v2_bias_fusion() {
    // Eligibility guard truth table (Q8-BW-ROOFLINE-M1-V2-BIAS)
    CHECK( q8m1_bias_fusion_eligible(true,  false, false, false, 0u,      false), "no bias + no other must be eligible");
    CHECK( q8m1_bias_fusion_eligible(false, false, false, false, 0u,      false), "bias=0 must still allow plain GEMV");
    CHECK( q8m1_bias_fusion_eligible(false, true,  false, false, 0u,      false), "bias=0 must still allow SwiGLU");
    CHECK( q8m1_bias_fusion_eligible(true,  false, true,  true,  0x4000u, false), "bias=1 + valid 1D F32 bias must be eligible");
    CHECK(!q8m1_bias_fusion_eligible(false, false, true,  true,  0x4000u, false), "GGML_HIP_Q8_M1_BIAS=0 kill-switch must reject bias");
    CHECK(!q8m1_bias_fusion_eligible(true,  true,  true,  true,  0x4000u, false), "gate + x_bias must fall back cleanly");
    CHECK(!q8m1_bias_fusion_eligible(true,  false, true,  false, 0x4000u, false), "wrong bias type/shape/cont must fall back");
    CHECK(!q8m1_bias_fusion_eligible(true,  false, true,  true,  0x4002u, false), "unaligned x_bias must fall back");
    CHECK(!q8m1_bias_fusion_eligible(true,  false, true,  true,  0x4000u, true),  "scale/gate_bias fusion must fall back");
    CHECK(!q8m1_bias_fusion_eligible(true,  false, false, false, 0u,      true),  "any_other without x_bias must fall back");

    // 27B-representative residual-add shapes (ffn_down 17408->N 3-page & attn_out 6144->N 1-page, YT=2 & YT=4)
    struct bcase_t { int N, K, yt, ncu; bool special; };
    const bcase_t cases[] = {
        {31,  5120,  2, 104, false},
        {63,  6144,  2, 104, false}, // 27B attn_out K=6144
        {37,  17408, 2, 104, false}, // 27B ffn_down K=17408 (3 LDS pages!)
        {65,  7232,  4, 1,   true},  // YT=4 persistent multi-round + 2 LDS pages + subnormals
    };

    double worst_q_nmse = 0.0;
    double worst_nmse   = 0.0;
    int total_runs      = 0;

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const auto & c = cases[ci];
        const q8_0_buf W = make_q8_0_weights(c.N, c.K, 0x9100ull + ci * 131ull, c.special);
        std::vector<float> y(c.K);
        std::vector<float> bias(c.N);
        rng64 r(0x9500ull + ci * 137ull);
        for (int k = 0; k < c.K; ++k) {
            float val = r.next_f32(-1.2f, 1.2f);
            if (c.special && (k / 32) == 0) { val = 0.0f; }
            y[k] = val;
        }
        for (int row = 0; row < c.N; ++row) {
            bias[row] = r.next_f32(-4.0f, 4.0f);
        }

        std::vector<double> y_q(c.K, 0.0);
        for (int b = 0; b < c.K / 32; ++b) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) { amax = std::fmax(amax, std::fabs(y[b * 32 + i])); }
            const float d     = amax * (1.0f / 127.0f);
            const float d_inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const bool  ok_d  = (d > 0.0f) && std::isfinite(d) && std::isfinite(d_inv);
            for (int i = 0; i < 32; ++i) {
                const int8_t q = ok_d ? (int8_t) (int) std::rintf(y[b * 32 + i] * d_inv) : (int8_t) 0;
                y_q[b * 32 + i] = ok_d ? ((double) d * (double) q) : 0.0;
            }
        }
        std::vector<double> ref(c.N, 0.0), q_ref(c.N, 0.0);
        for (int row = 0; row < c.N; ++row) {
            double s = 0.0, qs = 0.0;
            for (int k = 0; k < c.K; ++k) {
                const double wu = (double) W.deq[(size_t) row * c.K + k];
                s  += wu * (double) y[k];
                qs += wu * y_q[k];
            }
            ref[row]   = s  + (double) bias[row];
            q_ref[row] = qs + (double) bias[row];
        }

        const auto plan = q8m1_make_plan(c.K, c.N, W.nb01, 0x100000u, 0u, false, 0x200000u, c.ncu, true, c.yt);
        std::vector<int> order(plan.G);
        std::iota(order.begin(), order.end(), 0);

        std::vector<float> dst_oop, dst_inp;
        emulate_q8m1_gemv(W, nullptr, y, c.yt, c.ncu, order, dst_oop, &bias, false);
        emulate_q8m1_gemv(W, nullptr, y, c.yt, c.ncu, order, dst_inp, &bias, true);
        CHECK(std::memcmp(dst_oop.data(), dst_inp.data(), dst_oop.size() * sizeof(float)) == 0,
              "M=1 V2 bias in-place aliasing mismatch on case %zu", ci);

        std::vector<float> compact(dst_oop.begin(), dst_oop.begin() + c.N);
        const double q_nmse = compute_nmse(q_ref, compact);
        const double nmse   = compute_nmse(ref, compact);
        worst_q_nmse = std::max(worst_q_nmse, q_nmse);
        worst_nmse   = std::max(worst_nmse, nmse);
        CHECK(q_nmse < 1e-11, "M=1 V2 bias case %zu q_nmse=%g >= 1e-11", ci, q_nmse);
        CHECK(nmse   < 1e-4,  "M=1 V2 bias case %zu nmse=%g >= 1e-4",   ci, nmse);

        std::vector<int> rev(order.rbegin(), order.rend());
        std::vector<float> dst_rev;
        emulate_q8m1_gemv(W, nullptr, y, c.yt, c.ncu, rev, dst_rev, &bias, false);
        CHECK(std::memcmp(dst_oop.data(), dst_rev.data(), dst_oop.size() * sizeof(float)) == 0,
              "M=1 V2 bias non-deterministic on reversed WG order case %zu", ci);
        total_runs += 3;
    }
    std::printf("[PASS] Part 3c: M=1 V2 MUL_MAT+ADD x_bias fusion (%d runs incl. in-place alias & K=17408, worst q_NMSE=%.3e, worst NMSE=%.3e)\n",
                total_runs, worst_q_nmse, worst_nmse);
}

static void test_m1_before_mf_precedence() {
    // Q8-BW-HYBRID-M1-MF6: verify M==1 q8m1_gemv precedence ahead of Q8_MF=1..6 and M=2..16 handoff.
    CHECK( q8m1_should_dispatch_before_mf(1, true,  true,  true,  false), "M=1 CDNA2 natural + M1_OPT=1 + BEFORE_MF=1 must prefer q8m1_gemv");
    CHECK(!q8m1_should_dispatch_before_mf(1, true,  false, true,  false), "GGML_HIP_Q8_M1_BEFORE_MF=0 must restore exact C27-r4 order");
    CHECK(!q8m1_should_dispatch_before_mf(1, false, true,  true,  false), "GGML_HIP_Q8_M1_OPT=0 must disable pre-MF dispatch");
    CHECK(!q8m1_should_dispatch_before_mf(1, false, false, true,  false), "both disabled must not prefer q8m1_gemv");
    CHECK(!q8m1_should_dispatch_before_mf(1, true,  true,  false, false), "non-CDNA2 must not take CDNA2 q8m1_gemv path");
    CHECK(!q8m1_should_dispatch_before_mf(1, true,  true,  true,  true),  "in-place stage-packed q8ip weights must stay on packed Q8_MF");
    CHECK(!q8m1_should_dispatch_before_mf(0, true,  true,  true,  false), "M=0 must not dispatch");
    for (int64_t m = 2; m <= 16; ++m) {
        CHECK(!q8m1_should_dispatch_before_mf(m, true, true, true, false),
              "M=%lld must continue routing to Q8_MF / Q8_WVSK", (long long) m);
    }
    // Verify combined M=1 + MUL_MAT+ADD x_bias eligibility remains intact under hybrid precedence.
    CHECK(q8m1_should_dispatch_before_mf(1, true, true, true, false) &&
          q8m1_bias_fusion_eligible(true, false, true, true, 0x4000u, false),
          "M=1 fused MUL_MAT+ADD x_bias must stay eligible under Q8-BW-HYBRID-M1-MF6");
    std::printf("[PASS] Part 3d: Q8-BW-HYBRID-M1-MF6 precedence truth table (M=1->q8m1_gemv, M=2..16->Q8_MF, BEFORE_MF=0/OPT=0/q8ip guards)\n");
}

int main() {
    test_m28_planner_and_partitions();
    test_m28_emulator();
    test_m1_planner_and_layout();
    test_m1_emulator();
    test_m1_v2_bias_fusion();
    test_m1_before_mf_precedence();
    std::printf("ALL Q8-BW-ROOFLINE-M1-8 CPU TESTS PASSED!\n");
    return 0;
}
