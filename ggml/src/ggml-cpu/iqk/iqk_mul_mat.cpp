// -*- mode:c++;indent-tabs-mode:nil;c-basic-offset:4;coding:utf-8 -*-
// vi: set et ft=cpp fenc=utf-8 :vi
//
//
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#include "iqk_config.h"

#if defined IQK_IMPLEMENT

#include <atomic>
#include <cstring>
#include <cstdlib>
#include <type_traits>
#include <vector>
#include <algorithm>
#include <atomic>

#include "ggml-impl.h"
#include "ggml-cpu-impl.h"
#include "ggml-quants.h"
#include "iqk_mul_mat.h"
#include "iqk_quantize.h"
#include "iqk_flash_impl.h"
#include "iqk_gemm_floats.h"
#include "iqk_gemm_kquants.h"
#include "iqk_gemm_ktquants.h"
#include "iqk_gemm_iquants.h"
#include "iqk_gemm_iqk_quants.h"
#include "iqk_gemm_1bit.h"
#include "iqk_gemm_legacy_quants.h"
#include "iqk_utils.h"

#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

// clang-format off

// This matrix - vector and matrix - matrix multiplication implementation
// for k-quants, i-quants, and legacy quants, makes prompt processing
// 150-350% faster (depending on quantization type) compared to mainline llama.cpp.
// It is AVX2 and ARM_NEON only for now.
// There are also implementations for fp16/32 x fp16/32 matrix multiplications
// on AVX2 and fp16 x fp16 on ARM_NEON.
//
// Main idea is that unpacking the quants and the block scales to
// be ready for dot products with the corresponding Q8_X quants
// takes time. Hence, if we are performing a QX x Q8_X matrix matrix
// multiplication (as needed for prompt processing), we can get
// a significant speedup by reusing the unpacked QX quants and scales
// for multiplication with several Q8_X columns.
//
// For fp16/fp32 matri multiplications tiling is used to improve
// performance.

#if defined(__AVX512F__) && defined(HAVE_FANCY_SIMD)
void iqk_nvfp4_panel(int n, const void * vx, size_t bx, const DataInfo& info, int nx, int ny);

static bool iqk_nvfp4_panel_enabled() {
    static std::atomic<int> enabled{-1};
    int value = enabled.load(std::memory_order_relaxed);
    if (value < 0) {
        const char * s = std::getenv("GGML_IQK_NVFP4_PANEL");
        value = (s == nullptr || strcmp(s, "0") != 0);
        enabled.store(value, std::memory_order_relaxed);
    }
    return value != 0;
}

// OPT-241: GGML_IQK_NVFP4_PREFILL_TILE=1 decode-once NVFP4 prefill tile (ny >= 16). Default OFF.
void iqk_nvfp4_prefill_tile(int n, const void * vx, size_t bx, const DataInfo& info, int nx, int ny);

static bool iqk_nvfp4_prefill_tile_enabled() {
    static std::atomic<int> enabled{-1};
    int value = enabled.load(std::memory_order_relaxed);
    if (value < 0) {
        const char * s = std::getenv("GGML_IQK_NVFP4_PREFILL_TILE");
        value = (s == nullptr || strcmp(s, "0") != 0);
        enabled.store(value, std::memory_order_relaxed);
    }
    return value != 0;
}
#endif

namespace {

// OPT-95: GGML_IQK_Q6_K_R16U_ZMM=1 repacks Q6_K (ny >= 64) to Q8_0_R16U via a direct ZMM converter
// instead of the YMM Q8_0_R8 path. Default OFF.
static bool iqk_q6_k_r16u_enabled() {
#if defined(__AVX512F__) && defined(HAVE_FANCY_SIMD)
    static std::atomic<int> enabled{-1};
    int value = enabled.load(std::memory_order_relaxed);
    if (value < 0) {
        const char * s = std::getenv("GGML_IQK_Q6_K_R16U_ZMM");
        value = (s == nullptr || strcmp(s, "0") != 0);
        enabled.store(value, std::memory_order_relaxed);
    }
    return value != 0;
#else
    return false;
#endif
}

static bool iqk_iq4_nl_r16u_enabled() {
#if defined(__AVX512F__) && defined(HAVE_FANCY_SIMD)
    static std::atomic<int> enabled{-1};
    int value = enabled.load(std::memory_order_relaxed);
    if (value < 0) {
        const char * s = std::getenv("GGML_IQK_IQ4_NL_R16U");
        value = (s == nullptr || strcmp(s, "0") != 0);
        enabled.store(value, std::memory_order_relaxed);
    }
    return value != 0;
#else
    return false;
#endif
}

// INF-70 GDN-ROWEXACT: small-batch row-exact mode. For 1 < Ny <= N the Ny activation rows are
// multiplied one at a time with the Ny=1 kernel (funcs[0]) inside the existing 64-row x tiles, so
// every output element is produced by exactly the instruction sequence the single-token decode
// uses (bit-equal to n separate GEMVs) while each weight tile is streamed from memory once and
// re-read from cache Ny-1 times. Ny > N keeps the ny-specialised GEMM kernels.
// GGML_ROWEXACT_N overrides the threshold (0 disables).
static inline int iqk_rowexact_n() { return ggml_cpu_rowexact_n(); }

// GGML_IQK_DEQUANT=0 keeps every type on its direct kernel (no weight requantisation to Q8 at
// large Ny). Diagnostic/serving knob; default on (upstream behaviour) except for the types
// excluded below.
static inline bool iqk_dequant_enabled() {
    static std::atomic<int> f{-1};
    int value = f.load(std::memory_order_relaxed);
    if (value < 0) {
        const char * s = getenv("GGML_IQK_DEQUANT");
        value = (s == nullptr || atoi(s) != 0) ? 1 : 0;
        f.store(value, std::memory_order_relaxed);
    }
    return value != 0;
}

static inline bool iqk_iq23_repack_enabled() {
    static const bool enabled = []() {
        const char * s = std::getenv("GGML_IQK_IQ23_REPACK");
        return s && std::atoi(s) != 0;
    }();
    return enabled;
}

// OPT-79: opt-in Q8_K_R16 repack for IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS at Ny >= 32 (default OFF).
static inline bool iqk_iq2xxs_repack_enabled() {
    static std::atomic<int> enabled{-1};
    int value = enabled.load(std::memory_order_relaxed);
    if (value < 0) {
        const char * s = std::getenv("GGML_IQK_IQ2XXS_REPACK");
        value = (s == nullptr || strcmp(s, "0") != 0);
        enabled.store(value, std::memory_order_relaxed);
    }
    return value != 0;
}
// OPT-79: opt-in Q4_0/Q5_0 -> Q8_0_R16U (ZMM) repack at Ny >= 32 (default OFF).
static inline bool iqk_q4_0_r16u_enabled() {
    static std::atomic<int> enabled{-1};
    int value = enabled.load(std::memory_order_relaxed);
    if (value < 0) {
        const char * s = std::getenv("GGML_IQK_Q4_0_R16U");
        value = (s == nullptr || strcmp(s, "0") != 0);
        enabled.store(value, std::memory_order_relaxed);
    }
    return value != 0;
}
#ifdef __AVX512F__
static inline bool iqk_kq_prefill_r16u_enabled() {
    static std::atomic<int> enabled{-1};
    int value = enabled.load(std::memory_order_relaxed);
    if (value < 0) {
        const char * s = std::getenv("GGML_IQK_KQ_PREFILL_R16U");
        value = (s == nullptr || strcmp(s, "0") != 0);
        enabled.store(value, std::memory_order_relaxed);
    }
    return value != 0;
}
#endif

// CPU-NT-WEIGHT-STREAM (autokernel-akx-program.md, triage 2026-11-24): GGML_IQK_PREFETCH_NTA=<bytes>
// issues prefetchnta over the decode-path weight stream <bytes> ahead of the rows about to be
// consumed, so single-use weight lines are not allocated into L3 and stop evicting the reused
// KV / GDN-state / activation working set. Unset or 0 = off (bit-identical upstream path).
// Loads only: the kernels and their per-row instruction sequence are unchanged, so numerics are
// unchanged; the decode GEMV is just called in k_nta_rows-row chunks instead of one call.
static inline long iqk_prefetch_nta_distance() {
    static std::atomic<long> d{-1};
    long value = d.load(std::memory_order_relaxed);
    if (value < 0) {
        const char * s = getenv("GGML_IQK_PREFETCH_NTA");
        long v = s ? atol(s) : 0;
        value = v > 0 ? v : 0;
        d.store(value, std::memory_order_relaxed);
    }
    return value;
}
static inline void iqk_prefetch_nta_range(const char * base, size_t total, size_t beg, size_t end) {
#if defined(__x86_64__) || defined(_M_X64)
    if (beg >= total) return;
    if (end > total) end = total;
    for (size_t off = beg & ~size_t(63); off < end; off += 64) {
        _mm_prefetch(base + off, _MM_HINT_NTA);
    }
#else
    (void)base; (void)total; (void)beg; (void)end;
#endif
}

struct MulMat {
    std::array<mul_mat_t, IQK_MAX_NY> funcs = {};
    mul_mat_t func16 = nullptr;
#if defined(__AVX512F__) && defined(HAVE_FANCY_SIMD)
    bool nvfp4_panel = false;
    bool nvfp4_prefill_tile = false;
#endif
    inline void mul_mat_NxM(int n, const void * vx, size_t bx, DataInfo& info, int nrc_x, int nrc_y) {
#ifdef __aarch64__
        constexpr int k_x_step = 64; //8192; // Tiling does not seem to help on my M2 Max (but difference to tiling is small)
#else
        constexpr int k_x_step = 64; // This works best on my Ryzen-7950X (but differences to other tile size are small)
#endif
        if (const int n_y = nrc_y - info.cur_y;
                info.allow_rowexact && n_y > 1 && n_y <= iqk_rowexact_n() && funcs[0]) {
            for (int ix = 0; ix < nrc_x; ix += k_x_step) {
                auto this_info = info;
                this_info.s += ix;
                int this_nrc_x = ix + k_x_step <= nrc_x ? k_x_step : nrc_x - ix;
                for (int iy = 0; iy < n_y; ++iy) {
                    funcs[0](n, (const void *)((const char *)vx + ix*bx), bx, this_info, this_nrc_x);
                    this_info.cur_y += 1;
                }
            }
            info.cur_y = nrc_y;
            return;
        }
#if defined(__AVX512F__) && defined(HAVE_FANCY_SIMD)
        const int panel_ny = nrc_y - info.cur_y;
        if (nvfp4_prefill_tile && panel_ny >= 16 && n > 0 && n % 128 == 0) {
            iqk_nvfp4_prefill_tile(n, vx, bx, info, nrc_x, panel_ny);
            info.cur_y = nrc_y;
            return;
        }
        if (nvfp4_panel && panel_ny >= 16 && panel_ny % 8 == 0 && n % 128 == 0) {
            iqk_nvfp4_panel(n, vx, bx, info, nrc_x, panel_ny);
            info.cur_y = nrc_y;
            return;
        }
#endif
        if (func16 && nrc_y >= 16) {
            int n_step = (nrc_y - info.cur_y)/16;
            for (int ix = 0; ix < nrc_x; ix += k_x_step) {
                auto this_info = info;
                this_info.s += ix;
                int this_nrc_x = ix + k_x_step <= nrc_x ? k_x_step : nrc_x - ix;
                for (int iy = 0; iy < n_step; ++iy) {
                    func16(n, (const void *)((const char *)vx + ix*bx), bx, this_info, this_nrc_x);
                    this_info.cur_y += 16;
                }
            }
            info.cur_y += 16 * n_step;
            if (info.cur_y == nrc_y) return;
        }
        int ny = funcs.size();
        while (!funcs[ny-1] && ny > 0) --ny;
        int n_left = nrc_y - info.cur_y;
        int n_step = n_left/ny;
        if (n_step > 0) {
            if (n_step*ny != n_left) {
                ++n_step;
                int ny1 = n_left/n_step;
                int ny2 = ny1 + 1;
                int my1 = n_step*ny2 - n_left;
                int my2 = n_step - my1;
                for (int ix = 0; ix < nrc_x; ix += k_x_step) {
                    auto this_info = info;
                    this_info.s += ix;
                    int this_nrc_x = ix + k_x_step <= nrc_x ? k_x_step : nrc_x - ix;
                    for (int iy = 0; iy < my1; ++iy) {
                        funcs[ny1-1](n, (const void *)((const char *)vx + ix*bx), bx, this_info, this_nrc_x);
                        this_info.cur_y += ny1;
                    }
                    for (int iy = 0; iy < my2; ++iy) {
                        funcs[ny2-1](n, (const void *)((const char *)vx + ix*bx), bx, this_info, this_nrc_x);
                        this_info.cur_y += ny2;
                    }
                }
                info.cur_y += n_left;
            }
            else {
                for (int ix = 0; ix < nrc_x; ix += k_x_step) {
                    auto this_info = info;
                    this_info.s += ix;
                    int this_nrc_x = ix + k_x_step <= nrc_x ? k_x_step : nrc_x - ix;
                    for (int iy = 0; iy < n_step; ++iy) {
                        funcs[ny-1](n, (const void *)((const char *)vx + ix*bx), bx, this_info, this_nrc_x);
                        this_info.cur_y += ny;
                    }
                }
                info.cur_y += ny * n_step;
            }
        }
        n_left = nrc_y - info.cur_y;
        if (n_left > 0) {
            if (const long nta = iqk_prefetch_nta_distance(); nta > 0 && nrc_x > k_nta_rows) {
                const char * cx = (const char *)vx;
                const size_t total = (size_t)nrc_x*bx;
                for (int ix = 0; ix < nrc_x; ix += k_nta_rows) {
                    const int this_nrc_x = ix + k_nta_rows <= nrc_x ? k_nta_rows : nrc_x - ix;
                    const size_t beg = (size_t)ix*bx, end = beg + (size_t)this_nrc_x*bx;
                    iqk_prefetch_nta_range(cx, total, beg + (size_t)nta, end + (size_t)nta);
                    auto this_info = info;
                    this_info.s += ix;
                    funcs[n_left-1](n, (const void *)(cx + beg), bx, this_info, this_nrc_x);
                }
            } else {
                funcs[n_left-1](n, vx, bx, info, nrc_x);
            }
        }
    }
    static constexpr int k_nta_rows = 16;
    inline static void gelu(int n, const float * src, float * dst);
    inline static void relu(int n, const float * src, float * dst);
    inline static void silu(int n, const float * src, float * dst);
    inline static void swiglu_oai(int n, const float * src, float * dst);
    inline static void clamp_oai(int n, float *x);
    inline static void activate(ggml_unary_op op, int n, const float * src, float * dst) {
        if      (op == GGML_UNARY_OP_GELU) gelu(n, src, dst);
        else if (op == GGML_UNARY_OP_RELU) relu(n, src, dst);
        else if (op == GGML_UNARY_OP_SILU) silu(n, src, dst);
        else if (op == GGML_UNARY_OP_SWIGLU_OAI) swiglu_oai(n, src, dst);
        else GGML_ABORT("fatal error");
    }
    inline void mul_mat_up_gate_NxM(int n, const void * vx_up, const void * vx_gate, size_t bx,
            const float * up_b, const float * gate_b,
            DataInfo& info, int nrc_x, int nrc_y, int unary_op, float limit) {
#ifdef __aarch64__
        constexpr int k_x_step = 64; //8192; // Tiling does not seem to help on my M2 Max (but difference to tiling is small)
#else
        constexpr int k_x_step = 64; // This works best on my Ryzen-7950X (but differences to other tile size are small)
#endif
        auto op = ggml_unary_op(unary_op);
        float tmp[k_x_step*16];
        auto process = [&tmp, n, op, vx_gate, vx_up, gate_b, up_b, bx, xstep = k_x_step, limit] (mul_mat_t func, const DataInfo& this_info, int ix, int this_nrc_x, int ny) {
            func(n, (const void *)((const char *)vx_gate + ix*bx), bx, this_info, this_nrc_x);
            for (int ky = 0; ky < ny; ++ky) {
                if (gate_b) {
                    auto b = gate_b + ix;
                    auto x = this_info.dst_row(ky);
                    for (int j = 0; j < this_nrc_x; ++j) x[j] += b[j];
                }
                if (limit > 1e-6f) {
                    auto x = this_info.dst_row(ky);
                    for (int j = 0; j < this_nrc_x; ++j) x[j] = std::min(x[j], limit);
                }
                activate(op, this_nrc_x, this_info.dst_row(ky), tmp + ky*xstep);
            }
            func(n, (const void *)((const char *)vx_up + ix*bx), bx, this_info, this_nrc_x);
            for (int ky = 0; ky < ny; ++ky) {
                auto result = this_info.dst_row(ky);
                if (up_b) {
                    auto b = up_b + ix;
                    for (int j = 0; j < this_nrc_x; ++j) result[j] += b[j];
                }
                if (op == GGML_UNARY_OP_SWIGLU_OAI) {
                    clamp_oai(this_nrc_x, result);
                } else if (limit > 1e-6f) {
                    for (int j = 0; j < this_nrc_x; ++j) result[j] = std::max(-limit, std::min(limit, result[j]));
                }
                for (int j = 0; j < this_nrc_x; ++j) result[j] *= tmp[ky*xstep + j];
            }
        };
        if (const int n_y = nrc_y - info.cur_y; n_y > 1 && n_y <= iqk_rowexact_n() && funcs[0]) {
            for (int ix = 0; ix < nrc_x; ix += k_x_step) {
                auto this_info = info;
                this_info.s += ix;
                int this_nrc_x = ix + k_x_step <= nrc_x ? k_x_step : nrc_x - ix;
                for (int iy = 0; iy < n_y; ++iy) {
                    process(funcs[0], this_info, ix, this_nrc_x, 1);
                    this_info.cur_y += 1;
                }
            }
            info.cur_y = nrc_y;
            return;
        }
        if (func16 && nrc_y >= 16) {
            int n_step = (nrc_y - info.cur_y)/16;
            for (int ix = 0; ix < nrc_x; ix += k_x_step) {
                auto this_info = info;
                this_info.s += ix;
                int this_nrc_x = ix + k_x_step <= nrc_x ? k_x_step : nrc_x - ix;
                for (int iy = 0; iy < n_step; ++iy) {
                    process(func16, this_info, ix, this_nrc_x, 16);
                    this_info.cur_y += 16;
                }
            }
            info.cur_y += 16 * n_step;
            if (info.cur_y == nrc_y) return;
        }
        int ny = funcs.size();
        while (!funcs[ny-1] && ny > 0) --ny;
        int n_left = nrc_y - info.cur_y;
        int n_step = n_left/ny;
        if (n_step > 0) {
            if (n_step*ny != n_left) {
                ++n_step;
                int ny1 = n_left/n_step;
                int ny2 = ny1 + 1;
                int my1 = n_step*ny2 - n_left;
                int my2 = n_step - my1;
                for (int ix = 0; ix < nrc_x; ix += k_x_step) {
                    auto this_info = info;
                    this_info.s += ix;
                    int this_nrc_x = ix + k_x_step <= nrc_x ? k_x_step : nrc_x - ix;
                    for (int iy = 0; iy < my1; ++iy) {
                        process(funcs[ny1-1], this_info, ix, this_nrc_x, ny1);
                        this_info.cur_y += ny1;
                    }
                    for (int iy = 0; iy < my2; ++iy) {
                        process(funcs[ny2-1], this_info, ix, this_nrc_x, ny2);
                        this_info.cur_y += ny2;
                    }
                }
                info.cur_y += n_left;
            }
            else {
                for (int ix = 0; ix < nrc_x; ix += k_x_step) {
                    auto this_info = info;
                    this_info.s += ix;
                    int this_nrc_x = ix + k_x_step <= nrc_x ? k_x_step : nrc_x - ix;
                    for (int iy = 0; iy < n_step; ++iy) {
                        process(funcs[ny-1], this_info, ix, this_nrc_x, ny);
                        this_info.cur_y += ny;
                    }
                }
                info.cur_y += ny * n_step;
            }
        }
        n_left = nrc_y - info.cur_y;
        if (n_left > 0) {
            for (int ix = 0; ix < nrc_x; ix += k_x_step) {
                auto this_info = info;
                this_info.s += ix;
                int this_nrc_x = ix + k_x_step <= nrc_x ? k_x_step : nrc_x - ix;
                process(funcs[n_left-1], this_info, ix, this_nrc_x, n_left);
            }
        }
    }
    static bool prepare(int typeA, int typeB, int ne00, MulMat& mm, int Ny);
    static inline ggml_type is_dequant_better(ggml_type type, int nrc_y, int typeB = GGML_TYPE_Q8_2_X4) {
        // INF-70: the GGML_IQK_DEQUANT=0 kill-switch must gate BOTH SIMD arms, not just
        // __AVX2__. Lifted above the #ifdef so there is exactly one guard, no duplication.
        if (!iqk_dequant_enabled()) return type;
#ifdef __AVX2__
#ifdef HAVE_FANCY_SIMD
        auto q8_k_type = GGML_TYPE_Q8_K_R16;
#else
        auto q8_k_type = GGML_TYPE_Q8_K_R8;
#endif
#if defined(__AVX512F__) && defined(HAVE_FANCY_SIMD)
        // OPT-79: Q4_0 1.18-1.60x at ny >= 32; Q5_0 0.94-1.10x at ny = 32 -> threshold 64 (1.12-1.53x).
        if (((type == GGML_TYPE_Q4_0 && nrc_y >= 32) || (type == GGML_TYPE_Q5_0 && nrc_y >= 64)) &&
            (typeB == GGML_TYPE_Q8_2_X4 || typeB == GGML_TYPE_Q8_2_X4_H) && iqk_q4_0_r16u_enabled()) {
            return GGML_TYPE_Q8_0_R16U;
        }
        // Requantization only amortizes at large batches; Q6_K already has a fast R8 converter.
        if (typeB == GGML_TYPE_Q8_2_X4 && nrc_y >= 256 && iqk_kq_prefill_r16u_enabled() &&
            (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) {
            return GGML_TYPE_Q8_0_R16U;
        }
#endif
        switch (int(type)) {
            // The native iquant-to-repacked-Q8 converters produce incorrect
            // results for some large-Ny dense and MoE shapes on Zen 4. Keep
            // these five newly enabled families on their direct IQK kernels.
            // INF-70 GDN-ROWEXACT: IQ4_XS joins them — its Q8_K_R16 repack at Ny >= 32
            // returns garbage (attn_gate/ssm_out on qwen4exp: max abs error ~1e3 on
            // every element; prompts >= ~32 tokens degenerate to token salad).
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_IQ3_S: {
                // Wave9A: fixed iqk_block_q8_K_sum missing * b.d bug (iqk_ext_blocks.h:238) that caused ~1e3 error.
                // Wave18: promoted to default-ON (=0 kill-switch) after 48T Q38FN A/B verified pp512 +10.27% (458.8->505.9),
                // pp2048 +6.36% (456.1->485.1), and 4-chunk PPL 2.6054 vs 2.6425.
                static const bool repack_on = []() {
                    const char * s = std::getenv("GGML_IQK_IQ4XS_REPACK");
                    return (s == nullptr || s[0] == '\0' || std::atoi(s) != 0);
                }();
                return (repack_on && nrc_y >= 32) ? q8_k_type : type;
            }
            // OPT-79 (GGML_IQK_IQ2XXS_REPACK=1): Q8_K_R16 now matches direct (NMSE vs fp32 <= 1e-4);
            // Zen-5 1T 1.5-3.5x at ny >= 64; IQ2_XXS/XS/S only ~0.9-1.2x at ny = 32 -> threshold 64.
            case GGML_TYPE_IQ2_XXS:
            case GGML_TYPE_IQ2_XS:
            case GGML_TYPE_IQ2_S:
                return (iqk_iq23_repack_enabled() && nrc_y >= 32) || (iqk_iq2xxs_repack_enabled() && nrc_y >= 64) ? q8_k_type : type;
            case GGML_TYPE_IQ3_XXS:
                return ((iqk_iq23_repack_enabled() || iqk_iq2xxs_repack_enabled()) && nrc_y >= 32) ? q8_k_type : type;
            case GGML_TYPE_IQ1_S  : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ1_M  : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_Q2_K   : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_Q3_K   : return nrc_y >= 32 ? q8_k_type : type;
            // iqk port: dequant/repack path RE-ENABLED — the crash was an OOB type_traits[]
            // read from passing these ik-only dequant targets to v6's ggml_row_size; fixed
            // by routing the dequant row-size through iqk_row_size() (see call sites below).
            // These converters emit Q8_1, not Q8_K repack storage.
            case GGML_TYPE_Q4_K   : return nrc_y >= 32 && typeB == GGML_TYPE_Q8_2_X4 ? GGML_TYPE_Q8_1 : type;
            case GGML_TYPE_Q5_K   : return nrc_y >= 32 && typeB == GGML_TYPE_Q8_2_X4 ? GGML_TYPE_Q8_1 : type;
            case GGML_TYPE_Q6_K   : return nrc_y >= 64
                                           ? ((iqk_q6_k_r16u_enabled() && (typeB == GGML_TYPE_Q8_2_X4 || typeB == GGML_TYPE_Q8_2_X4_H))
                                              ? GGML_TYPE_Q8_0_R16U : GGML_TYPE_Q8_0_R8)
                                           : type;
            case GGML_TYPE_IQ2_KS : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ2_K  : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ2_KL : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ3_KS : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ3_K  : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ4_KS : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ4_KSS: return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ4_K  : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ5_KS : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ5_K  : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ6_K  : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_Q4_0   : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_Q4_1   : return nrc_y >= 32 ? GGML_TYPE_Q8_1    : type;
            case GGML_TYPE_Q5_0   : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_Q5_1   : return nrc_y >= 32 ? GGML_TYPE_Q8_1    : type;
            case GGML_TYPE_Q6_0   : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ4_NL : return (iqk_iq4_nl_r16u_enabled() && typeB == GGML_TYPE_Q8_2_X4_H && nrc_y >= 32)
                                           ? GGML_TYPE_Q8_0_R16U : (nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type);
            case GGML_TYPE_MXFP4  : return (iqk_mxfp4_zmm_enabled() && nrc_y >= 32) ? GGML_TYPE_Q8_0_R16U
                                           : (nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type);
            case GGML_TYPE_NVFP4  : return type; // Wave16: 16-elem UE4M3 sub-blocks stay direct (zero-spill ZMM nyN<8>)
            case GGML_TYPE_Q8_0   : return iqk_q8_0_zmm_enabled()
                                               ? (nrc_y >= iqk_q8_0_zmm_repack_min_ny() ? GGML_TYPE_Q8_0_R16U : type)
                                               : (nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type);
            case GGML_TYPE_IQ1_KT : return nrc_y >= 16 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ2_KT : return nrc_y >= 16 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ3_KT : return nrc_y >= 16 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ4_KT : return nrc_y >= 24 ? GGML_TYPE_Q8_0_R8 : type;
            default: break;
        }
#else
        switch (int(type)) {
            case GGML_TYPE_Q2_K   : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_Q3_K   : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            // iqk port: dequant/repack path RE-ENABLED — the crash was an OOB type_traits[]
            // read from passing these ik-only dequant targets to v6's ggml_row_size; fixed
            // by routing the dequant row-size through iqk_row_size() (see call sites below).
            case GGML_TYPE_Q4_K   : return nrc_y >= 32 ? GGML_TYPE_Q8_1    : type;
            case GGML_TYPE_Q5_K   : return nrc_y >= 32 ? GGML_TYPE_Q8_1    : type;
            case GGML_TYPE_Q6_K   : return nrc_y >= 64 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ1_S  : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ1_M  : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ2_XXS: return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ2_XS : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ2_S  : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ3_XXS: return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ3_S  : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ4_XS : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_Q4_0   : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_Q4_1   : return nrc_y >= 32 ? GGML_TYPE_Q8_1    : type;
            case GGML_TYPE_Q5_0   : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_Q5_1   : return nrc_y >= 32 ? GGML_TYPE_Q8_1    : type;
            case GGML_TYPE_Q6_0   : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_Q8_0   : return iqk_q8_0_zmm_enabled()
                                               ? (nrc_y >= iqk_q8_0_zmm_repack_min_ny() ? GGML_TYPE_Q8_0_R16U : type)
                                               : (nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type);
            case GGML_TYPE_IQ4_NL : return (iqk_iq4_nl_r16u_enabled() && typeB == GGML_TYPE_Q8_2_X4_H && nrc_y >= 32)
                                           ? GGML_TYPE_Q8_0_R16U : (nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type);
            case GGML_TYPE_MXFP4  : return (iqk_mxfp4_zmm_enabled() && nrc_y >= 32) ? GGML_TYPE_Q8_0_R16U
                                           : (nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type);
            case GGML_TYPE_NVFP4  : return type; // Wave16: 16-elem UE4M3 sub-blocks stay direct (zero-spill ZMM nyN<8>)
            case GGML_TYPE_IQ1_KT : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ2_KT : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ3_KT : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ4_KT : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ2_KS : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ2_KL : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ3_KS : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ4_KSS: return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ4_KS : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ5_KS : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ2_K  : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ3_K  : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ4_K  : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ5_K  : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ6_K  : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            default: break;
        }
#endif
        return type;
    }
    static inline int num_rows([[maybe_unused]] ggml_type type) {
#ifdef HAVE_FANCY_SIMD
        switch (int(type)) {
            case GGML_TYPE_Q2_K_R4:
            case GGML_TYPE_Q3_K_R4:
            case GGML_TYPE_Q6_K_R4:
            case GGML_TYPE_IQ2_K_R4:
            case GGML_TYPE_IQ3_K_R4:
            case GGML_TYPE_IQ4_K_R4:
            case GGML_TYPE_IQ5_K_R4:
            case GGML_TYPE_IQ4_KS_R4:
            case GGML_TYPE_IQ5_KS_R4:
            case GGML_TYPE_IQ2_XXS_R4:
            case GGML_TYPE_IQ2_XS_R4:
            case GGML_TYPE_IQ2_S_R4:
            case GGML_TYPE_IQ3_XXS_R4:
            case GGML_TYPE_IQ1_S_R4:
            case GGML_TYPE_IQ1_M_R4:
            case GGML_TYPE_IQ3_S_R4: return 4;
            case GGML_TYPE_IQ4_NL_R4:
            case GGML_TYPE_Q5_0_R4:
            case GGML_TYPE_Q6_0_R4:
            case GGML_TYPE_IQ2_BN_R4:
            case GGML_TYPE_IQ4_XS_R8:
            case GGML_TYPE_Q4_K_R4:
            case GGML_TYPE_Q5_K_R4:
            case GGML_TYPE_Q8_KV:
            case GGML_TYPE_Q8_KV_R8:
            case GGML_TYPE_Q8_K_R8: return 8;
            case GGML_TYPE_Q4_0_R8:
            case GGML_TYPE_Q8_0_R8:
            case GGML_TYPE_Q8_0_R16U:
            case GGML_TYPE_Q8_1:
            case GGML_TYPE_Q8_K_R16:
            case GGML_TYPE_BF16_R16: return 16;
            default: return 1;
        }
#else
        switch (int(type)) {
            case GGML_TYPE_Q2_K_R4:
            case GGML_TYPE_Q3_K_R4:
            case GGML_TYPE_Q4_K_R4:
            case GGML_TYPE_Q5_K_R4:
            case GGML_TYPE_Q6_K_R4:
            case GGML_TYPE_Q5_0_R4:
            case GGML_TYPE_Q6_0_R4:
            case GGML_TYPE_IQ4_NL_R4:
            case GGML_TYPE_IQ2_K_R4:
            case GGML_TYPE_IQ3_K_R4:
            case GGML_TYPE_IQ4_K_R4:
            case GGML_TYPE_IQ5_K_R4:
            case GGML_TYPE_IQ4_KS_R4:
            case GGML_TYPE_IQ5_KS_R4:
            case GGML_TYPE_IQ2_XXS_R4:
            case GGML_TYPE_IQ2_XS_R4:
            case GGML_TYPE_IQ2_S_R4:
            case GGML_TYPE_IQ3_XXS_R4:
            case GGML_TYPE_IQ3_S_R4:
            case GGML_TYPE_IQ1_S_R4:
            case GGML_TYPE_IQ1_M_R4:
            case GGML_TYPE_IQ2_BN_R4: return 4;
            case GGML_TYPE_IQ4_XS_R8:
            case GGML_TYPE_Q4_0_R8:
            case GGML_TYPE_Q8_0_R8:
            case GGML_TYPE_Q8_KV:
            case GGML_TYPE_Q8_KV_R8:
            case GGML_TYPE_Q8_1:
            case GGML_TYPE_Q8_K_R8: return 8;
            case GGML_TYPE_Q8_K_R16:
            case GGML_TYPE_BF16_R16: return 16;
            default: return 1;
        }
#endif
    }
};

static std::vector<char> & thread_local_work_buffer() {
    thread_local std::vector<char> f;
    return f;
}

// iqk port: row size for ik-only repacked dequant types (Q8_0_R8=208 / Q8_K_R8=399 /
// Q8_K_R16=397) that v6's ggml_row_size() CANNOT handle — they are out-of-enum #defines
// that index far past v6's 42-entry type_traits[] (the dequant-path crash root cause;
// ASAN: global-buffer-overflow READ at ggml.c:1309 via ggml_type_size). Mirrors
// ik_llama's type_traits {blck_size, type_size} for these IDs; defers to v6's
// ggml_row_size() for any in-enum type (incl. Q8_1=9). Aborts loudly on an unknown
// out-of-enum type instead of silently reading OOB.
static inline size_t iqk_row_size(int t, int64_t ne) {
    switch (t) {
        case GGML_TYPE_Q8_0_R8:
        case GGML_TYPE_Q8_0_R16U: return (size_t)(ne / QK8_0) *  sizeof(block_q8_0);            // ik: blck=QK8_0, type=sizeof(block_q8_0)
        case GGML_TYPE_Q8_K_R8:   return (size_t)(ne / QK_K)  * (sizeof(block_q8_k_r8)  / 8);   // ik: blck=QK_K, type=sizeof(block_q8_k_r8)/8
        case GGML_TYPE_Q8_K_R16:  return (size_t)(ne / QK_K)  * (sizeof(block_q8_k_r16) / 16);  // ik: blck=QK_K, type=sizeof(block_q8_k_r16)/16
        default:
            if (t >= 0 && t < GGML_TYPE_COUNT) return ggml_row_size((ggml_type) t, ne);
            GGML_ABORT("iqk_row_size: unhandled ik-only quant type %d (add its ik row-size here)", t);
    }
}

bool iqk_convert_repack(int typeA, int dequant_type, int n, const void * vx, size_t bx, void * vy, size_t stride_y, int nrc_x) {
    if (dequant_type == GGML_TYPE_Q8_0_R16U && typeA == GGML_TYPE_Q8_0) {
        iqk_convert_q80_q80_r16u(n, vx, bx, vy, nrc_x);
        return true;
    }
    if (dequant_type == GGML_TYPE_Q8_0_R16U && typeA == GGML_TYPE_MXFP4) {
        iqk_convert_mxfp4_q80_r16u(n, vx, bx, vy, nrc_x);
        return true;
    }

#if defined(__AVX512F__) && defined(HAVE_FANCY_SIMD)
    // OPT-79: Q4_0/Q5_0 codes are exact in int8 with the same fp16 scale -> lossless Q8_0.
    if (dequant_type == GGML_TYPE_Q8_0_R16U && (typeA == GGML_TYPE_Q4_0 || typeA == GGML_TYPE_Q5_0)) {
        GGML_ASSERT(nrc_x % 16 == 0 && n % QK8_0 == 0);
        const int nb = n / QK8_0;
        const size_t row_size = ggml_row_size(GGML_TYPE_Q8_0, n);
        std::vector<block_q8_0> q8(16 * nb);
        for (int ix = 0; ix < nrc_x; ix += 16) {
            for (int r = 0; r < 16; ++r) {
                const char * src = (const char *) vx + (ix + r) * bx;
                block_q8_0 * dst = q8.data() + r * nb;
                if (typeA == GGML_TYPE_Q4_0) {
                    const block_q4_0 * x = (const block_q4_0 *) src;
                    for (int ib = 0; ib < nb; ++ib) {
                        dst[ib].d = x[ib].d;
                        for (int j = 0; j < QK4_0/2; ++j) {
                            dst[ib].qs[j]           = int8_t(x[ib].qs[j] & 0x0F) - 8;
                            dst[ib].qs[j + QK4_0/2] = int8_t(x[ib].qs[j] >>   4) - 8;
                        }
                    }
                } else {
                    const block_q5_0 * x = (const block_q5_0 *) src;
                    for (int ib = 0; ib < nb; ++ib) {
                        uint32_t qh; std::memcpy(&qh, x[ib].qh, sizeof(qh));
                        dst[ib].d = x[ib].d;
                        for (int j = 0; j < QK5_0/2; ++j) {
                            const int h0 = ((qh >> j) << 4) & 0x10;
                            const int h1 = (qh >> (j + 12)) & 0x10;
                            dst[ib].qs[j]           = int8_t(((x[ib].qs[j] & 0x0F) | h0) - 16);
                            dst[ib].qs[j + QK5_0/2] = int8_t(((x[ib].qs[j] >>   4) | h1) - 16);
                        }
                    }
                }
            }
            iqk_convert_q80_q80_r16u(n, q8.data(), row_size, (char *) vy + ix * row_size, 16);
        }
        return true;
    }
    if (dequant_type == GGML_TYPE_Q8_0_R16U &&
        (typeA == GGML_TYPE_Q4_K || typeA == GGML_TYPE_Q5_K)) {
        GGML_ASSERT(nrc_x % 16 == 0);
        std::vector<float> row(n);
        const size_t row_size = ggml_row_size(GGML_TYPE_Q8_0, n);
        std::vector<block_q8_0> q8(16 * (n / QK8_0));
        const auto dequantize = ggml_get_type_traits(ggml_type(typeA))->to_float;
        for (int ix = 0; ix < nrc_x; ix += 16) {
            for (int r = 0; r < 16; ++r) {
                dequantize((const char *) vx + (ix + r) * bx, row.data(), n);
                quantize_row_q8_0(row.data(), q8.data() + r * (n / QK8_0), n);
            }
            iqk_convert_q80_q80_r16u(n, q8.data(), row_size,
                (char *) vy + ix * row_size, 16);
        }
        return true;
    }
    if (dequant_type == GGML_TYPE_Q8_0_R16U && typeA == GGML_TYPE_IQ4_NL) {
        iqk_convert_iq4_nl_q80_r16u(n, vx, bx, vy, nrc_x);
        return true;
    }
    if (dequant_type == GGML_TYPE_Q8_0_R16U && typeA == GGML_TYPE_Q6_K) {
        iqk_convert_q6_k_q80_r16u(n, vx, bx, vy, nrc_x);
        return true;
    }
#endif

    switch (typeA) {
        //case GGML_TYPE_F16:
        //case GGML_TYPE_F32:
        //case GGML_TYPE_BF16:
        //case GGML_TYPE_BF16_R16:
        //    return iqk_set_kernels_float(ne00, typeA, typeB, mm.funcs);
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS:
        //case GGML_TYPE_Q2_K_R4:
        //case GGML_TYPE_Q3_K_R4:
        //case GGML_TYPE_Q4_K_R4:
        //case GGML_TYPE_Q5_K_R4:
        //case GGML_TYPE_Q6_K_R4:
        //case GGML_TYPE_IQ4_XS_R8:
        //case GGML_TYPE_Q8_K_R8:
        //case GGML_TYPE_Q8_KV:
        //case GGML_TYPE_Q8_KV_R8:
            return iqk_convert_kquants_q8X_r8(typeA, n, vx, bx, vy, nrc_x);
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_XXS_R4:
        case GGML_TYPE_IQ2_XS_R4:
        case GGML_TYPE_IQ2_S_R4:
        case GGML_TYPE_IQ3_XXS_R4:
        case GGML_TYPE_IQ3_S_R4:
            return iqk_convert_iquants_q80_r8(typeA, n, vx, bx, vy, nrc_x);
        case GGML_TYPE_IQ2_KS:
        case GGML_TYPE_IQ2_K:
        case GGML_TYPE_IQ2_KL:
        case GGML_TYPE_IQ3_KS:
        case GGML_TYPE_IQ3_K:
        case GGML_TYPE_IQ4_KSS:
        case GGML_TYPE_IQ4_KS:
        case GGML_TYPE_IQ4_K:
        case GGML_TYPE_IQ5_KS:
        case GGML_TYPE_IQ5_K:
        case GGML_TYPE_IQ6_K:
        //case GGML_TYPE_IQ2_K_R4:
        //case GGML_TYPE_IQ3_K_R4:
        //case GGML_TYPE_IQ4_K_R4:
        //case GGML_TYPE_IQ5_K_R4:
        //case GGML_TYPE_IQ4_KS_R4:
        //case GGML_TYPE_IQ5_KS_R4:
            return iqk_convert_iqk_quants_q80_r8(typeA, n, vx, bx, vy, nrc_x);
        case GGML_TYPE_IQ1_KT:
        case GGML_TYPE_IQ2_KT:
        case GGML_TYPE_IQ3_KT:
        case GGML_TYPE_IQ4_KT:
            return iqk_dequantize_ktquants(typeA, n, vx, bx, vy, stride_y, nrc_x);
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q6_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_MXFP4:
        //case GGML_TYPE_Q4_0_R8:
        //case GGML_TYPE_Q5_0_R4:
        //case GGML_TYPE_Q6_0_R4:
        //case GGML_TYPE_Q8_0_R8:
        //case GGML_TYPE_IQ4_NL_R4:
            return iqk_convert_legacy_quants_q8_r8(typeA, n, vx, bx, vy, nrc_x);
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        //case GGML_TYPE_IQ1_S_R4:
        //case GGML_TYPE_IQ1_M_R4:
        //case GGML_TYPE_IQ1_BN:
        //case GGML_TYPE_IQ2_BN:
        //case GGML_TYPE_IQ2_BN_R4:
            return iqk_convert_1bit_q80_r8(typeA, n, vx, bx, vy, nrc_x);

        default:
            break;
    }

    return false;
}

}

extern "C" IQK_API int iqk_dequant_type(int type, int Ny) {
    return MulMat::is_dequant_better(ggml_type(type), Ny);
}

static bool iqk_skinny_balance_enabled() {
    static const bool e = []() {
        const char * v = getenv("GGML_IQK_SKINNY_BALANCE");
        return v && atoi(v) != 0;
    }();
    return e;
}

// OPT-238 (GGML_IQK_PREFILL_Y_BLOCK=1, default OFF): in the dense dequant/repack prefill GEMM,
// repack a larger weight panel and sweep Ny in L2-resident column blocks so each activation block
// is fetched from L3 once per panel. Per-output dot products are unchanged.
// Tuning: GGML_IQK_PREFILL_Y_BLOCK_XSTEP (panel rows, default 128), _NY (y block, default 64).
static int iqk_prefill_y_block_enabled() {
    static const std::atomic<int> enabled{[]() {
        const char * s = std::getenv("GGML_IQK_PREFILL_Y_BLOCK");
        return (s == nullptr || std::strcmp(s, "0") != 0) ? 1 : 0;
    }()};
    return enabled.load(std::memory_order_relaxed);
}
static int iqk_prefill_y_block_param(const char * name, int def, int mult) {
    const char * s = std::getenv(name);
    if (!s || !*s) return def;
    constexpr int limit = 4096;
    int v = 0;
    for (; *s; ++s) {
        if (*s < '0' || *s > '9') return def;
        v = std::min(limit, v * 10 + (*s - '0'));
    }
    return (std::max(v, mult) / mult) * mult;
}

static bool iqk_skinny_repack_reuse_enabled() {
    static std::atomic<int> enabled{-1};
    int value = enabled.load(std::memory_order_relaxed);
    if (value < 0) {
        const char * s = std::getenv("GGML_IQK_SKINNY_REPACK_REUSE");
        value = (s == nullptr || strcmp(s, "0") != 0);
        enabled.store(value, std::memory_order_relaxed);
    }
    return value != 0;
}

// GGML_IQK_Q8_0_ZMM_VERIFY_OPT (default ON, =0 disables): balanced row split for short-batch
// (Ny = 2..8) Q8_0 in the skinny branch, where 16-row tiles leave threads idle (Nx=320 at 48T:
// 20 busy). Only for the K-paired kernels, whose per-row arithmetic does not depend on the slice;
// the legacy 16-row kernel (GGML_IQK_Q8_0_ZMM_ROWS / _4ROW selection) does, so it is left alone.
static bool iqk_q8_0_zmm_verify_balance(int typeA, int typeB, long Ny) {
#ifdef HAVE_FANCY_SIMD
    static const bool on = []() {
        const char * v = std::getenv("GGML_IQK_Q8_0_ZMM_VERIFY_OPT");
        if (v != nullptr && v[0] != '\0' && std::atoi(v) == 0) return false;
        // mirrors the kernel selection in iqk_set_kernels_legacy_quants()
        const char * r = std::getenv("GGML_IQK_Q8_0_ZMM_ROWS");
        if (r != nullptr && r[0] != '\0') {
            const int m = std::atoi(r);
            return m == 1 || m == 2 || m == 4;
        }
        const char * s = std::getenv("GGML_IQK_Q8_0_ZMM_4ROW");
        return s == nullptr || s[0] == '\0' || std::atoi(s) != 0;
    }();
    return on && typeA == GGML_TYPE_Q8_0 && typeB == GGML_TYPE_Q8_2_X4_H &&
        Ny >= 2 && Ny <= 8 && iqk_q8_0_zmm_enabled();
#else
    (void) typeA; (void) typeB; (void) Ny;
    return false;
#endif
}

static bool iqk_mul_mat_impl(long Nx, long Ny, long ne00,
        int typeA, const void * A, long strideA,
        int typeB, const void * B, long strideB,
        float * C, long stride_C, bool allow_rowexact, int ith, int nth) {

    constexpr int k_min_step = 32;

    MulMat mm;

    size_t row_size_qx = strideA; //*ggml_type_size(ggml_type(typeA));
    size_t row_size_qy = strideB; //*ggml_type_size(ggml_type(typeB));
    const bool rowexact = allow_rowexact && Ny > 1 && Ny <= iqk_rowexact_n();

    if (Nx/nth < k_min_step) {
        if (!MulMat::prepare(typeA, typeB, ne00, mm, Ny)) {
            return false;
        }
        // AK Q38FN-CPU-MOE-GEMV-1 lever 2: GGML_IQK_SKINNY_BALANCE (default OFF). The stock skinny
        // branch below deals 16-row tiles round-robin, so an Nx-row GEMV keeps only ceil(Nx/16)
        // threads busy: Q38FN hc_{attn,ffn}_down (Nx=320) runs on 20 of 72/96 threads, shexp
        // gate/up (Nx=640) on 40, shexp down (Nx=2560) at 96 threads is 160 tiles = 1.67 rounds.
        // ON: for a single y-tile (Ny <= 16) give every thread one contiguous, balanced run of
        // whole kernel-row units. Same kernel, same rows, rows accumulate independently ->
        // bit-identical output; only the row->thread assignment changes.
        if ((Ny <= 16 && iqk_skinny_balance_enabled()) || iqk_q8_0_zmm_verify_balance(typeA, typeB, Ny)) {
            const int num_rows = MulMat::num_rows(ggml_type(typeA));
            if (num_rows > 0 && Nx % num_rows == 0) {
                const long units = Nx / num_rows;
                const long u0 = units * ith / nth;
                const long u1 = units * (ith + 1) / nth;
                if (u1 > u0) {
                    const long ix = u0 * num_rows;
                    DataInfo info{C + ix, (const char *)B, (size_t)stride_C, row_size_qy, 0, 1, nullptr, 0};
                    info.allow_rowexact = rowexact;
                    mm.mul_mat_NxM(ne00, (const char *)A + ix*row_size_qx, row_size_qx, info, (int) ((u1 - u0) * num_rows), Ny);
                }
                return true;
            }
        }
        const int min_step = Ny <= 16 ? 16 : 32;
        int ntile_x = (Nx + min_step - 1)/min_step;
        int ntile_y = (Ny + min_step - 1)/min_step;
        int ntile   = ntile_x * ntile_y;
        MulMat mm_r16u;
        const bool r16u_q8_ok    = (typeA == GGML_TYPE_Q8_0  && iqk_q8_0_zmm_enabled()  && Ny >= iqk_q8_0_zmm_repack_min_ny());
        const bool r16u_mxfp4_ok = (typeA == GGML_TYPE_MXFP4 && iqk_mxfp4_zmm_enabled() && Ny >= 32);
        const bool r16u_iq4_nl_ok = typeA == GGML_TYPE_IQ4_NL && iqk_iq4_nl_r16u_enabled() &&
            iqk_dequant_enabled() && typeB == GGML_TYPE_Q8_2_X4_H && Ny >= 32;
        const bool use_r16u_skinny = !rowexact && (r16u_q8_ok || r16u_mxfp4_ok || r16u_iq4_nl_ok) &&
            MulMat::prepare(GGML_TYPE_Q8_0_R16U, typeB, ne00, mm_r16u, Ny);
        const int    r16u_min_ny = (r16u_mxfp4_ok || r16u_iq4_nl_ok) ? 32 : iqk_q8_0_zmm_repack_min_ny();
        const size_t r16u_row_sz = use_r16u_skinny ? iqk_row_size(GGML_TYPE_Q8_0_R16U, ne00) : 0;

        // Wave 19C: Skinny-branch Q8_K_R16 (or Q8_K_R8) repack for IQ4_XS and IQ3_S when Nx/nth < 32
        // (e.g., Q38FN wo/ssm_out/shexp_down Nx=2560 at 96T or shexp_gate/up Nx=640 at 48T during prefill).
        static const bool q8k_skinny_on = []() {
            const char * s1 = std::getenv("GGML_IQK_IQ4XS_REPACK");
            const char * s2 = std::getenv("GGML_IQK_IQ4XS_SKINNY_REPACK");
            const bool r_on = (s1 == nullptr || s1[0] == '\0' || std::atoi(s1) != 0);
            const bool k_on = (s2 == nullptr || s2[0] == '\0' || std::atoi(s2) != 0);
            return r_on && k_on;
        }();
        static const int q8k_skinny_min_ny_iq4xs = []() {
            const char * s = std::getenv("GGML_IQK_IQ4XS_SKINNY_MIN_NY");
            return (s != nullptr && s[0] != '\0') ? std::max(1, std::atoi(s)) : 16;
        }();
#ifdef HAVE_FANCY_SIMD
        constexpr int q8k_skinny_type = GGML_TYPE_Q8_K_R16;
        constexpr int q8k_skinny_nr   = 16;
#else
        constexpr int q8k_skinny_type = GGML_TYPE_Q8_K_R8;
        constexpr int q8k_skinny_nr   = 8;
#endif
        MulMat mm_q8k_skinny;
        const int  q8k_skinny_min_ny = (typeA == GGML_TYPE_IQ3_S) ? 4 : q8k_skinny_min_ny_iq4xs;
        const bool use_q8k_skinny = !use_r16u_skinny && !rowexact && q8k_skinny_on &&
            iqk_dequant_enabled() &&
            (typeA == GGML_TYPE_IQ4_XS || typeA == GGML_TYPE_IQ3_S) &&
            typeB == GGML_TYPE_Q8_K && (ne00 % QK_K == 0) && Ny >= q8k_skinny_min_ny &&
            MulMat::prepare(q8k_skinny_type, typeB, ne00, mm_q8k_skinny, Ny);
        const size_t q8k_skinny_row_sz = use_q8k_skinny ? iqk_row_size(q8k_skinny_type, ne00) : 0;

        int y_group = 1;
        if (use_r16u_skinny && r16u_min_ny <= min_step && iqk_skinny_repack_reuse_enabled()) {
            // Keep every worker busy; retain two tasks each on larger grids.
            const int min_tasks = std::min<int64_t>(ntile, ntile >= 4LL * nth ? 2LL * nth : nth);
            for (int g = 2; g <= std::min(8, ntile_y); ++g) {
                if (ntile_x * ((ntile_y + g - 1) / g) >= min_tasks) y_group = g;
            }
        }
        const int ngroup_y = (ntile_y + y_group - 1) / y_group;
        const int ntask = ntile_x * ngroup_y;
        for (int itile = ith; itile < ntask; itile += nth) {
            const int first_y = (itile / ntile_x) * y_group;
            bool repacked = false;
            int ix = (itile % ntile_x) * min_step;
            int nrc_x = std::min<int>(min_step, Nx - ix);
            for (int iy_tile = first_y; iy_tile < std::min(first_y + y_group, ntile_y); ++iy_tile) {
                int iy = iy_tile * min_step;
                int nrc_y = std::min<int>(min_step, Ny - iy);
                DataInfo info{C + ix, (const char *)B, (size_t)stride_C, row_size_qy, iy, 1, nullptr, 0};
                info.allow_rowexact = rowexact;
                if (use_r16u_skinny && (nrc_x & 15) == 0 && nrc_y >= r16u_min_ny) {
                    auto & f = thread_local_work_buffer();
                    if (!repacked) {
                        if (f.size() < r16u_row_sz * (size_t) nrc_x) f.resize(r16u_row_sz * (size_t) nrc_x);
#if defined(__AVX512F__) && defined(HAVE_FANCY_SIMD)
                        if (r16u_iq4_nl_ok) {
                            iqk_convert_iq4_nl_q80_r16u(ne00, (const char *)A + ix*row_size_qx, row_size_qx, f.data(), nrc_x);
                        } else
#endif
                        if (r16u_mxfp4_ok) {
                            iqk_convert_mxfp4_q80_r16u(ne00, (const char *)A + ix*row_size_qx, row_size_qx, f.data(), nrc_x);
                        } else {
                            iqk_convert_q80_q80_r16u(ne00, (const char *)A + ix*row_size_qx, row_size_qx, f.data(), nrc_x);
                        }
                        repacked = true;
                    }
                    mm_r16u.mul_mat_NxM(ne00, f.data(), r16u_row_sz, info, nrc_x, iy + nrc_y);
                } else if (use_q8k_skinny && (nrc_x % q8k_skinny_nr) == 0 && nrc_y >= q8k_skinny_min_ny) {
                    auto & f = thread_local_work_buffer();
                    if (f.size() < q8k_skinny_row_sz * (size_t) nrc_x) f.resize(q8k_skinny_row_sz * (size_t) nrc_x);
                    if (iqk_convert_repack(typeA, q8k_skinny_type, ne00, (const char *)A + ix*row_size_qx, row_size_qx, f.data(), ne00, nrc_x)) {
                        mm_q8k_skinny.mul_mat_NxM(ne00, f.data(), q8k_skinny_row_sz, info, nrc_x, iy + nrc_y);
                    } else {
                        mm.mul_mat_NxM(ne00, (const char *)A + ix*row_size_qx, row_size_qx, info, nrc_x, iy + nrc_y);
                    }
                } else {
                    mm.mul_mat_NxM(ne00, (const char *)A + ix*row_size_qx, row_size_qx, info, nrc_x, iy + nrc_y);
                }
            }
        }
        return true;
    }

    int npt = (Nx + nth - 1)/nth;

    auto etypeA = ggml_type(typeA);
    if (auto dequant_type = MulMat::is_dequant_better(etypeA, Ny, typeB); !rowexact && npt >= 16 &&
             dequant_type != etypeA && MulMat::prepare(dequant_type, typeB, ne00, mm, Ny) &&
             Nx%MulMat::num_rows(ggml_type(dequant_type)) == 0) {

        constexpr int k_x_step = 32;

        auto num_rows = MulMat::num_rows(ggml_type(dequant_type));
        GGML_ASSERT(Nx%num_rows == 0);
        auto nrc_x = (Nx/num_rows + nth - 1)/nth;
        auto first_x = ith*nrc_x;
        if (first_x + nrc_x > Nx/num_rows) nrc_x = Nx/num_rows - first_x;
        first_x *= num_rows;
        nrc_x   *= num_rows;
        if (nrc_x <= 0) return true;

        size_t row_size_qx = iqk_row_size(dequant_type, ne00); // iqk port: ik-only-type-safe row size (was ggml_row_size -> OOB)
        size_t row_size_qy = strideB;

        DataInfo info{C + first_x, (const char *)B, (size_t)stride_C, row_size_qy, 0, 1, nullptr, 0};
        info.allow_rowexact = rowexact;

        auto& f = thread_local_work_buffer();

        if (iqk_prefill_y_block_enabled()) {
            static const int yb_x  = iqk_prefill_y_block_param("GGML_IQK_PREFILL_Y_BLOCK_XSTEP", 128, 32);
            static const int yb_ny = iqk_prefill_y_block_param("GGML_IQK_PREFILL_Y_BLOCK_NY",     64, 16);
            // Ragged y dimensions must retain the original kernel-width partition.
            const long y_step = Ny % 16 == 0 && dequant_type != GGML_TYPE_Q8_0_R16U ? yb_ny : Ny;
            for (long ix = 0; ix < nrc_x;) {
                int this_nrc_x = std::min<long>(yb_x, nrc_x - ix);
                GGML_ASSERT(row_size_qx <= f.max_size() / this_nrc_x);
                if (f.size() < row_size_qx*this_nrc_x) f.resize(row_size_qx*this_nrc_x);
                if (!iqk_convert_repack(typeA, dequant_type, ne00, (const char *)A + (first_x + ix)*strideA, strideA, f.data(), ne00, this_nrc_x)) {
                    GGML_ABORT("Fatal error");
                }
                for (long iy = 0; iy < Ny;) {
                    const long y_end = iy + std::min(y_step, Ny - iy);
                    auto this_info = info;
                    this_info.s += ix;
                    this_info.cur_y = iy;
                    mm.mul_mat_NxM(ne00, f.data(), row_size_qx, this_info, this_nrc_x, y_end);
                    iy = y_end;
                }
                ix += this_nrc_x;
            }
            return true;
        }

        for (int ix = 0; ix < nrc_x; ix += k_x_step) {
            auto this_info = info;
            this_info.s += ix;
            int this_nrc_x = ix + k_x_step <= nrc_x ? k_x_step : nrc_x - ix;
            if (f.size() < row_size_qx*this_nrc_x) f.resize(row_size_qx*this_nrc_x);
            if (!iqk_convert_repack(typeA, dequant_type, ne00, (const char *)A + (first_x + ix)*strideA, strideA, f.data(), ne00, this_nrc_x)) {
                GGML_ABORT("Fatal error");
            }
            mm.mul_mat_NxM(ne00, f.data(), row_size_qx, this_info, this_nrc_x, Ny);
        }

        return true;

    }

    if (!MulMat::prepare(typeA, typeB, ne00, mm, Ny)) {
        return false;
    }

    auto num_rows = MulMat::num_rows(ggml_type(typeA));
    if (Nx%num_rows) {
        fprintf(stderr, "%s: Nx = %d, Ny = %d, ne00 = %d, num_rows = %d, types = %s, %s\n", __func__, (int)Nx, (int)Ny,
                (int)ne00, num_rows, ggml_type_name(ggml_type(typeA)), ggml_type_name(ggml_type(typeB)));
        GGML_ASSERT(false);
    }
    GGML_ASSERT(Nx%num_rows == 0);

    if (npt <= 16 && nth%2 == 0 && Ny >= 16 && Ny%2 == 0) {
        int nth_new = nth/2;
        auto nrc_x = num_rows*((Nx/num_rows + nth_new - 1)/nth_new);
        if (ith < nth_new) {
            auto first_x = ith*nrc_x;
            nrc_x = std::min(nrc_x, Nx - first_x);
            DataInfo info{C + first_x, (const char *)B, (size_t)stride_C, row_size_qy, 0, 1, nullptr, 0};
            info.allow_rowexact = rowexact;
            mm.mul_mat_NxM(ne00, (const char *)A + row_size_qx*first_x, row_size_qx, info, nrc_x, Ny/2);
        } else {
            ith -= nth_new;
            auto first_x = ith*nrc_x;
            nrc_x = std::min(nrc_x, Nx - first_x);
            DataInfo info{C + first_x + (Ny/2)*stride_C, (const char *)B + (Ny/2)*row_size_qy, (size_t)stride_C, row_size_qy, 0, 1, nullptr, 0};
            info.allow_rowexact = rowexact;
            mm.mul_mat_NxM(ne00, (const char *)A + row_size_qx*first_x, row_size_qx, info, nrc_x, Ny/2);
        }
        return true;
    }

    const long n_blocks = Nx / num_rows;
    const long first_x  = (n_blocks * ith) / nth;
    const long end_x    = (n_blocks * (ith + 1)) / nth;
    const long nrc_x    = end_x - first_x;
    if (nrc_x <= 0) {
        return true;
    }

    DataInfo info{C + first_x*num_rows, (const char *)B, (size_t)stride_C, row_size_qy, 0, 1, nullptr, 0};
    info.allow_rowexact = rowexact;

    mm.mul_mat_NxM(ne00, (const char *)A + row_size_qx*first_x*num_rows, row_size_qx, info, nrc_x*num_rows, Ny);

    return true;
}

extern "C" IQK_API bool iqk_mul_mat(long Nx, long Ny, long ne00,
        int typeA, const void * A, long strideA,
        int typeB, const void * B, long strideB,
        float * C, long stride_C, int ith, int nth) {
    return iqk_mul_mat_impl(Nx, Ny, ne00, typeA, A, strideA, typeB, B, strideB,
            C, stride_C, true, ith, nth);
}

// OPT-219 (GGML_CPU_QKV_SHARED_QUANT_FUSE): the direct-kernel body of iqk_mul_mat_impl over an
// explicit row range, no thread split (the caller partitions the concatenated rows of several
// sibling projections). iqk_mul_mat_rows_granularity() returns the row multiple the range must
// respect, or 0 when the stock iqk_mul_mat_impl(Nx, Ny, ...) could take any other branch for
// this (typeA, typeB, ne00, Ny) at ANY thread count (dequant/repack, R16U skinny, Q8_K skinny,
// Ny >= 16 y-split): then the caller keeps the stock node. For Ny <= 8 the branches it admits
// (direct split, skinny 16-row tiles, skinny balance) all call the same mm.mul_mat_NxM with the
// same DataInfo per row, and rows accumulate independently -> bit-identical.
extern "C" IQK_API int iqk_mul_mat_rows_granularity(long Ny, long ne00, int typeA, int typeB, bool allow_rowexact) {
    if (Ny < 1 || Ny > 8) {
        return 0;
    }
    const bool rowexact = allow_rowexact && Ny > 1 && Ny <= iqk_rowexact_n();
    const auto etypeA = ggml_type(typeA);
    if (!rowexact) {
        if (MulMat::is_dequant_better(etypeA, (int) Ny, typeB) != etypeA) {
            return 0;
        }
        if (typeA == GGML_TYPE_Q8_0 && iqk_q8_0_zmm_enabled() && Ny >= iqk_q8_0_zmm_repack_min_ny()) {
            return 0;
        }
        if (typeA == GGML_TYPE_IQ4_XS || typeA == GGML_TYPE_IQ3_S) {
            return 0;   // skinny Q8_K_R16 repack threshold is env-tunable down to Ny = 1
        }
    }
    MulMat mm;
    if (!MulMat::prepare(typeA, typeB, (int) ne00, mm, (int) Ny)) {
        return 0;
    }
    const int num_rows = MulMat::num_rows(etypeA);
    return num_rows > 0 ? num_rows : 0;
}

extern "C" IQK_API bool iqk_mul_mat_rows(long Ny, long ne00,
        int typeA, const void * A, long strideA,
        int typeB, const void * B, long strideB,
        float * C, long stride_C, bool allow_rowexact, long first_x, long nrc_x) {
    if (nrc_x <= 0) {
        return true;
    }
    MulMat mm;
    if (!MulMat::prepare(typeA, typeB, (int) ne00, mm, (int) Ny)) {
        return false;
    }
    const bool rowexact = allow_rowexact && Ny > 1 && Ny <= iqk_rowexact_n();
    DataInfo info{C + first_x, (const char *)B, (size_t)stride_C, (size_t)strideB, 0, 1, nullptr, 0};
    info.allow_rowexact = rowexact;
    mm.mul_mat_NxM((int) ne00, (const char *)A + (size_t)strideA*first_x, (size_t)strideA, info, (int) nrc_x, (int) Ny);
    return true;
}

namespace {
inline uint32_t simple_gcd(uint32_t a, uint32_t b) {
    while (a != b) {
        if (a > b) a -= b;
        else b -= a;
    }
    return a;
}
}

extern "C" IQK_API bool iqk_mul_mat_4d(long Nx, long Ny, long ne00,
        long ne02, long ne03, long ne12, long ne13,
        long nb02, long nb03, long nb12, long nb13, long nb2, long nb3,
        int typeA, const void * A, long strideA,
        int typeB, const void * B, long strideB,
        float * C, long stride_C, bool allow_rowexact, int ith, int nth) {

    auto r2 = ne12 / ne02;
    auto r3 = ne13 / ne03;

    if (ne13 == 1 && Ny == 1 && r2 > 1) {
        if (Nx >= 256 && Nx%32 == 0) {
            int nx32 = Nx/32;
            int nchunk = nx32*ne02;
            if (r2 <= IQK_MAX_NY) {
                MulMat mm;
                if (!MulMat::prepare(typeA, typeB, ne00, mm, r2)) return false;
                int ny = mm.funcs.size();
                while (ny > 0 && !mm.funcs[ny-1]) --ny;
                if (ny >= r2) {
                    nchunk = nx32*ne02;
                    for (int ichunk = ith; ichunk < nchunk; ichunk += nth) {
                        int i02 = ichunk/nx32;
                        int ix = 32*(ichunk - i02*nx32);
                        DataInfo info{C + ix + r2*i02*nb2, (const char *)B + r2*i02*nb12, (size_t)nb2, (size_t)nb12, 0, 1, nullptr, 0};
                        info.allow_rowexact = allow_rowexact;
                        mm.funcs[r2-1](ne00, (const void *)((const char *)A + ix*strideA + i02*nb02), strideA, info, 32);
                    }
                    return true;
                }
            }
            for (int ichunk = ith; ichunk < nchunk; ichunk += nth) {
                int i02 = ichunk/nx32;
                int ix = ichunk - i02*nx32;
                if (!iqk_mul_mat_impl(32, r2, ne00,
                            typeA, (const char *)A + 32*ix*strideA + i02*nb02, strideA,
                            typeB, (const char *)B + i02*r2*nb12, nb12,
                            C + 32*ix + r2*i02*nb2, nb2, allow_rowexact, 0, 1)) return false;

            }
            return true;
        }
        int gcd = simple_gcd(ne02, nth);
        int counter = 0;
        for (int64_t i12 = 0; i12 < ne02; i12++) {
            if ((counter++ % gcd) == (ith%gcd)) {
                if (!iqk_mul_mat_impl(Nx, r2, ne00,
                            typeA, (const char *)A + i12*nb02, strideA,
                            typeB, (const char *)B + i12*r2*nb12, nb12,
                            C + r2*i12*nb2, nb2,
                            allow_rowexact, ith/gcd, nth/gcd)) return false;
            }
        }
        return true;
    }

    if (ne13 == 1 && ne12 > 1 && ne12 == ne02 && Ny == 1 && nb02 < strideA) {
        MulMat mm;
        if (!MulMat::prepare(typeA, typeB, ne00, mm, Ny)) {
            return false;
        }
        int n_per_thread = (Nx + nth - 1)/nth;
        int first = ith*n_per_thread;
        if (first >= Nx) return true;
        int last = first + n_per_thread <= Nx ? first + n_per_thread : Nx;
        for (int ix = first; ix < last; ++ix) {
            for (int i02 = 0; i02 < ne02; ++i02) {
                DataInfo info{C + ix + i02*nb2, (const char *)B + i02*nb12, (size_t)nb2, (size_t)nb12, 0, 1, nullptr, 0};
                info.allow_rowexact = allow_rowexact;
                mm.funcs[0](ne00, (const void *)((const char *)A + ix*strideA + i02*nb02), nb02, info, 1);
            }
        }
        return true;
    }

    int gcd = simple_gcd(ne12*ne13, nth);
    int counter = 0;
    for (int64_t i13 = 0; i13 < ne13; i13++) {
        for (int64_t i12 = 0; i12 < ne12; i12++) {
            if ((counter++ % gcd) == (ith%gcd)) {
                if (!iqk_mul_mat_impl(Nx, Ny, ne00,
                            typeA, (const char *)A + i12/r2*nb02 + i13/r3*nb03, strideA,
                            typeB, (const char *)B + i12*nb12 + i13*nb13, strideB,
                            C + i12*nb2 + i13*nb3, stride_C,
                            allow_rowexact, ith/gcd, nth/gcd)) return false;
            }
        }
    }
    return true;
}

// OPT-49: the per-expert MoE GEMM body over an explicit row range [first_x, first_x + nrc_x),
// both paths (direct kernel and dequant/repack). iqk_mul_mat_moe is now just its 1/nth row
// partitioner, so the default path executes exactly the same code as before. Kernel selection
// (prepare) runs before the empty-range return so every thread sees the same verdict.
// first_x/nrc_x must be multiples of iqk_mul_mat_moe_granularity_ny(typeA, Ny, allow_rowexact).
extern "C" IQK_API int iqk_mul_mat_moe_granularity_ny(int typeA, long Ny, bool allow_rowexact) {
    auto etypeA = ggml_type(typeA);
    auto dequant_type = allow_rowexact ? etypeA : MulMat::is_dequant_better(etypeA, (int) Ny);
    return MulMat::num_rows(ggml_type(dequant_type));
}

extern "C" IQK_API bool iqk_mul_mat_moe_range(long Nx, long Ny, long ne00, int ne11,
        int typeA, const void * A, long strideA,
        int typeB, const void * B, long strideB,
        float * C, long nb1, long nb2, const void * vrow_mapping,
        bool allow_rowexact, long first_x, long nrc_x) {
    const mmid_row_mapping * row_mapping = (const mmid_row_mapping *)vrow_mapping;
    assert(row_mapping != nullptr);
    GGML_ASSERT(nrc_x <= 0 || (first_x >= 0 && first_x + nrc_x <= Nx));

    MulMat mm;

    auto etypeA = ggml_type(typeA);
    // INF-70 GDN-ROWEXACT: the small-batch exact mode stays on the direct-kernel (Ny=1) path
    auto dequant_type = allow_rowexact ? etypeA : MulMat::is_dequant_better(etypeA, Ny, typeB);
    if (dequant_type != etypeA) {
        const auto nr = MulMat::num_rows(ggml_type(dequant_type));
        if (Nx % nr != 0 || first_x % nr != 0 || nrc_x % nr != 0) {
            dequant_type = etypeA;
        }
    }
    if (dequant_type != etypeA) {
        if (!MulMat::prepare(dequant_type, typeB, ne00, mm, Ny)) {
            return false;
        }
        if (nrc_x <= 0) return true;

        constexpr int k_x_step = 32;


        size_t row_size_qx = iqk_row_size(dequant_type, ne00); // iqk port: ik-only-type-safe row size (was ggml_row_size -> OOB)
        size_t row_size_qy = strideB;

        DataInfo info{C + first_x, (const char *)B, nb1/sizeof(float), row_size_qy, 0, ne11, row_mapping, nb2/sizeof(float)};
        info.allow_rowexact = allow_rowexact;

        auto& f = thread_local_work_buffer();

        for (int ix = 0; ix < nrc_x; ix += k_x_step) {
            auto this_info = info;
            this_info.s += ix;
            int this_nrc_x = ix + k_x_step <= nrc_x ? k_x_step : nrc_x - ix;
            if (f.size() < row_size_qx*this_nrc_x) f.resize(row_size_qx*this_nrc_x);
            if (!iqk_convert_repack(typeA, dequant_type, ne00, (const char *)A + (first_x + ix)*strideA, strideA, f.data(), ne00, this_nrc_x)) {
                GGML_ABORT("Fatal error");
            }
            mm.mul_mat_NxM(ne00, f.data(), row_size_qx, this_info, this_nrc_x, Ny);
        }

        return true;

    }

    if (!MulMat::prepare(typeA, typeB, ne00, mm, Ny)) {
        return false;
    }
    if (nrc_x <= 0) return true;
    size_t row_size_qx = strideA;
    size_t row_size_qy = strideB;
    DataInfo info{C + first_x, (const char *)B, nb1/sizeof(float),
        row_size_qy, 0, ne11, row_mapping, nb2/sizeof(float)};
    info.allow_rowexact = allow_rowexact;
    mm.mul_mat_NxM(ne00, (const char *)A + row_size_qx*first_x, row_size_qx, info, nrc_x, Ny);
    return true;
}

extern "C" IQK_API bool iqk_mul_mat_moe(long Nx, long Ny, long ne00, int ne11,
        int typeA, const void * A, long strideA,
        int typeB, const void * B, long strideB,
        float * C, long nb1, long nb2, const void * vrow_mapping,
        bool allow_rowexact, int ith, int nth) {
    const long num_rows = iqk_mul_mat_moe_granularity_ny(typeA, Ny, allow_rowexact);
    if (Nx%num_rows != 0) {
        // historical order: a kernel-selection failure returns false before the row assert
        if (!iqk_mul_mat_moe_range(Nx, Ny, ne00, ne11, typeA, A, strideA, typeB, B, strideB,
                C, nb1, nb2, vrow_mapping, allow_rowexact, 0, 0)) return false;
        GGML_ASSERT(Nx%num_rows == 0);
    }
    long nrc_x = (Nx/num_rows + nth - 1)/nth;
    long first_x = ith*nrc_x;
    if (first_x >= Nx/num_rows) {
        nrc_x = 0;      // still selects the kernel (prepare) as before
        first_x = 0;
    } else if (first_x + nrc_x > Nx/num_rows) {
        nrc_x = Nx/num_rows - first_x;
    }
    return iqk_mul_mat_moe_range(Nx, Ny, ne00, ne11, typeA, A, strideA, typeB, B, strideB,
            C, nb1, nb2, vrow_mapping, allow_rowexact, first_x*num_rows, nrc_x*num_rows);
}

// INF-70 B3-k: one contiguous row range [first_x, first_x + nrc_x) of ONE expert, with no
// thread split — the caller partitions the flat (expert, row) space so that each thread
// streams one long contiguous run of an expert slab instead of a thin 1/nth stripe of
// every expert. Bit-identical to iqk_mul_mat_moe over the same rows: the same kernel is
// selected (same typeA/typeB/ne00/Ny) and every kernel reachable here accumulates each
// output row independently (per-row accumulators, the same block order), so which thread
// computes a row, and where the 64-row tile boundaries fall, cannot change its value.
// Only the direct-kernel path is served: callers check iqk_dequant_type(typeA, Ny) ==
// typeA first; the dequant/repack path (Ny >= 32) keeps using iqk_mul_mat_moe.
extern "C" IQK_API int iqk_mul_mat_moe_row_granularity(int typeA) {
    return MulMat::num_rows(ggml_type(typeA));
}

extern "C" IQK_API bool iqk_mul_mat_moe_rows(long Nx, long Ny, long ne00, int ne11,
        int typeA, const void * A, long strideA,
        int typeB, const void * B, long strideB,
        float * C, long nb1, long nb2, const void * vrow_mapping, long first_x, long nrc_x) {
    const mmid_row_mapping * row_mapping = (const mmid_row_mapping *)vrow_mapping;
    assert(row_mapping != nullptr);

    auto etypeA = ggml_type(typeA);
    auto dequant_type = MulMat::is_dequant_better(etypeA, Ny, typeB);
    if (dequant_type != etypeA && Nx % MulMat::num_rows(dequant_type) == 0) {
        return false;
    }

    // kernel selection first, before the empty-range return, so that every thread of a
    // partition observes the same verdict for the same (typeA, typeB, ne00, Ny)
    MulMat mm;
    if (!MulMat::prepare(typeA, typeB, ne00, mm, Ny)) {
        return false;
    }

    const auto num_rows = MulMat::num_rows(etypeA);
    GGML_ASSERT(Nx % num_rows == 0 && first_x % num_rows == 0 && nrc_x % num_rows == 0);
    GGML_ASSERT(first_x >= 0 && nrc_x >= 0 && first_x + nrc_x <= Nx);
    if (nrc_x == 0) {
        return true;
    }

    const size_t row_size_qx = strideA;
    const size_t row_size_qy = strideB;
    DataInfo info{C + first_x, (const char *)B, nb1/sizeof(float),
        row_size_qy, 0, ne11, row_mapping, nb2/sizeof(float)};
    mm.mul_mat_NxM(ne00, (const char *)A + row_size_qx*first_x, row_size_qx, info, (int) nrc_x, (int) Ny);
    return true;
}

extern "C" IQK_API bool iqk_moe_fused_up_gate(long Nx, long Ny, long ne00, int ne11, int unary_op,
        int typeA, const void * Aup, const void * Agate, long strideA,
        int typeB, const void * B, long strideB,
        const char * up_b_c, const char * gate_b_c,
        float * C, long nb1, long nb2, const void * vrow_mapping, float limit, int ith, int nth) {

    const mmid_row_mapping * row_mapping = (const mmid_row_mapping *)vrow_mapping;
    //assert(row_mapping != nullptr);
    size_t row_size_qx = strideA;
    size_t row_size_qy = strideB;

    MulMat mm;

    auto etypeA = ggml_type(typeA);
    if (auto dequant_type = (Ny > 1 && Ny <= iqk_rowexact_n()) ? etypeA : MulMat::is_dequant_better(etypeA, Ny, typeB); dequant_type != etypeA) {
        if (MulMat::prepare(dequant_type, typeB, ne00, mm, Ny)) {

            constexpr int k_x_step = 64;

            auto num_rows = MulMat::num_rows(ggml_type(dequant_type));
            GGML_ASSERT(Nx%num_rows == 0);
            auto nrc_x = (Nx/num_rows + nth - 1)/nth;
            auto first_x = ith*nrc_x;
            if (first_x + nrc_x > Nx/num_rows) nrc_x = Nx/num_rows - first_x;
            first_x *= num_rows;
            nrc_x   *= num_rows;

            size_t row_size_qx = iqk_row_size(dequant_type, ne00); // iqk port: ik-only-type-safe row size (was ggml_row_size -> OOB)
            size_t row_size_qy = strideB;

            DataInfo info{C + first_x, (const char *)B, nb1/sizeof(float), row_size_qy, 0, ne11, row_mapping, nb2/sizeof(float)};

            auto& f = thread_local_work_buffer();

            for (int ix = 0; ix < nrc_x; ix += k_x_step) {
                auto this_info = info;
                this_info.s += ix;
                int this_nrc_x = ix + k_x_step <= nrc_x ? k_x_step : nrc_x - ix;
                if (f.size() < 2*row_size_qx*this_nrc_x) f.resize(2*row_size_qx*this_nrc_x);
                auto Xu = f.data();
                auto Xg = f.data() + row_size_qx*this_nrc_x;
                if (!iqk_convert_repack(typeA, dequant_type, ne00, (const char *)Aup   + (first_x + ix)*strideA, strideA, Xu, ne00, this_nrc_x)) {
                    GGML_ABORT("Fatal error");
                }
                if (!iqk_convert_repack(typeA, dequant_type, ne00, (const char *)Agate + (first_x + ix)*strideA, strideA, Xg, ne00, this_nrc_x)) {
                    GGML_ABORT("Fatal error");
                }
                auto up_b   = up_b_c   ? (const float *)up_b_c + first_x + ix : nullptr;
                auto gate_b = gate_b_c ? (const float *)gate_b_c + first_x + ix : nullptr;
                mm.mul_mat_up_gate_NxM(ne00, Xu, Xg, row_size_qx, up_b, gate_b, this_info, this_nrc_x, Ny, unary_op, limit);
            }

            return true;
        }

    }

    if (!MulMat::prepare(typeA, typeB, ne00, mm, Ny)) {
        return false;
    }
    auto num_rows = MulMat::num_rows(ggml_type(typeA));
    GGML_ASSERT(Nx%num_rows == 0);
    auto nrc_x = (Nx/num_rows + nth - 1)/nth;
    auto first_x = ith*nrc_x;
    if (first_x + nrc_x > Nx/num_rows) nrc_x = Nx/num_rows - first_x;
    first_x *= num_rows;
    nrc_x *= num_rows;
    DataInfo info{C + first_x, (const char *)B, nb1/sizeof(float),
        row_size_qy, 0, ne11, row_mapping, nb2/sizeof(float)};
    auto up_b   = up_b_c   ? (const float *)up_b_c + first_x : nullptr;
    auto gate_b = gate_b_c ? (const float *)gate_b_c + first_x : nullptr;
    mm.mul_mat_up_gate_NxM(ne00, (const char *)Aup + row_size_qx*first_x, (const char *)Agate + row_size_qx*first_x, row_size_qx,
            up_b, gate_b, info, nrc_x, Ny, unary_op, limit);
    return true;
}

extern "C" IQK_API bool iqk_mxfp4_zmm_up_gate_rows(
        long Nx, long Ny, long ne00, int ne11,
        const void * Aup, const void * Agate, long strideA,
        const void * B, long strideB,
        float * C, long nb1, long nb2,
        const void * vrow_mapping, float limit,
        long first_x, long nrc_x);

extern "C" IQK_API bool iqk_nvfp4_zmm_up_gate_rows(
        long Nx, long Ny, long ne00, int ne11,
        const void * Aup, const void * Agate, long strideA,
        const void * B, long strideB,
        float * C, long nb1, long nb2,
        const void * vrow_mapping, float limit,
        long first_x, long nrc_x);

extern "C" IQK_API bool iqk_q8_0_zmm_up_gate_rows(
        long Nx, long Ny, long ne00, int ne11,
        const void * Aup, const void * Agate, long strideA,
        const void * B, long strideB,
        float * C, long nb1, long nb2,
        const void * vrow_mapping, float limit,
        long first_x, long nrc_x);

extern "C" IQK_API bool iqk_iq4_xs_zmm_up_gate_rows(
        long Nx, long Ny, long ne00, int ne11,
        const void * Aup, const void * Agate, long strideA,
        const void * B, long strideB,
        float * C, long nb1, long nb2,
        const void * vrow_mapping, float limit,
        long first_x, long nrc_x);

extern "C" IQK_API bool iqk_q4_k_zmm_up_gate_rows(
        long Nx, long Ny, long ne00, int ne11,
        const void * Aup, const void * Agate, long strideA,
        const void * B, long strideB,
        float * C, long nb1, long nb2,
        const void * vrow_mapping, float limit,
        long first_x, long nrc_x);

// OPT-66-HYBRID: GGML_IQK_MXFP4_FUSED_HYBRID=1 (default OFF) routes MXFP4 up+gate rows with
// Ny in {1,3,4,5} away from the 1-pass lockstep kernel to the 2-pass mul_mat_up_gate_NxM fallback
// (gate GEMV -> clamp/SiLU, up GEMV -> clamp/mul) which streams fewer concurrent weight rows and is
// 1.2-1.5x faster on cold DRAM on Zen 5. Ny in {2,6,7,8} keep the 1-pass kernel (1.2-1.5x faster
// there). Both arms produce bit-identical output (same ZMM MXFP4 dot kernels).
static inline bool iqk_mxfp4_fused_hybrid_two_pass(long Ny) {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * s = getenv("GGML_IQK_MXFP4_FUSED_HYBRID");
        v = (s != nullptr && strcmp(s, "0") != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v != 0 && (Ny == 1 || Ny == 3 || Ny == 4 || Ny == 5);
}

// OPT-228: GGML_IQK_IQ4NL_FUSED_UPGATE_NY1=1 (default OFF) enables the lockstep 1-pass IQ4_NL
// m=1 up+gate kernel in iqk_moe_fused_up_gate_rows.
[[maybe_unused]] static inline bool iqk_iq4nl_fused_upgate_ny1_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * s = getenv("GGML_IQK_IQ4NL_FUSED_UPGATE_NY1");
        v = (s == nullptr || strcmp(s, "0") != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

// DS41F-C26 #35g + CPU-35G-FUSED-UPGATE-SWIGLU-QUANTS: flat-slab row-range fused MoE/dense
// up+gate+clamp+SwiGLU for contiguous rows [first_x, first_x + nrc_x), no internal thread split.
// Uses lockstep AVX-512 ZMM kernels for MXFP4 / Q8_0 / IQ4_XS / Q4_K when available (vrow_mapping
// may be nullptr for dense MUL_MAT FFN), otherwise falls back to direct IQK kernels.
extern "C" IQK_API bool iqk_moe_fused_up_gate_rows(
        long Nx, long Ny, long ne00, int ne11, int unary_op,
        int typeA, const void * Aup, const void * Agate, long strideA,
        int typeB, const void * B, long strideB,
        float * C, long nb1, long nb2, const void * vrow_mapping, float limit,
        long first_x, long nrc_x) {
    const mmid_row_mapping * row_mapping = (const mmid_row_mapping *)vrow_mapping;

    if (unary_op == GGML_UNARY_OP_SILU && Ny >= 1 && Ny <= 8) {
        const bool is_moe     = (vrow_mapping != nullptr);
        const int  fused_mode = iqk_cpu_fused_upgate_quants_mode();
        if (typeA == GGML_TYPE_MXFP4 && typeB == GGML_TYPE_Q8_2_X4_H && iqk_mxfp4_zmm_enabled()) {
            if (!iqk_mxfp4_fused_hybrid_two_pass(Ny) && iqk_mxfp4_zmm_up_gate_rows(Nx, Ny, ne00, ne11, Aup, Agate, strideA,
                    B, strideB, C, nb1, nb2, vrow_mapping, limit, first_x, nrc_x)) {
                return true;
            }
        } else if (typeA == GGML_TYPE_NVFP4 && typeB == GGML_TYPE_Q8_2_X4_H && iqk_nvfp4_enabled()) {
            if (iqk_nvfp4_zmm_up_gate_rows(Nx, Ny, ne00, ne11, Aup, Agate, strideA,
                    B, strideB, C, nb1, nb2, vrow_mapping, limit, first_x, nrc_x)) {
                return true;
            }
        } else if (typeA == GGML_TYPE_Q8_0 && typeB == GGML_TYPE_Q8_2_X4_H &&
                (iqk_cpu_fused_upgate_allows(fused_mode, is_moe, GGML_TYPE_Q8_0) ||
                    (!is_moe && iqk_cpu_q8_0_dense_upgate_enabled())) && iqk_q8_0_zmm_enabled()) {
            if (iqk_q8_0_zmm_up_gate_rows(Nx, Ny, ne00, ne11, Aup, Agate, strideA,
                    B, strideB, C, nb1, nb2, vrow_mapping, limit, first_x, nrc_x)) {
                return true;
            }
        } else if (typeA == GGML_TYPE_IQ4_XS && typeB == GGML_TYPE_Q8_K &&
                iqk_cpu_fused_upgate_allows(fused_mode, is_moe, GGML_TYPE_IQ4_XS)) {
            if (iqk_iq4_xs_zmm_up_gate_rows(Nx, Ny, ne00, ne11, Aup, Agate, strideA,
                    B, strideB, C, nb1, nb2, vrow_mapping, limit, first_x, nrc_x)) {
                return true;
            }
        } else if (typeA == GGML_TYPE_Q4_K && typeB == GGML_TYPE_Q8_2_X4 &&
                iqk_cpu_fused_upgate_allows(fused_mode, is_moe, GGML_TYPE_Q4_K)) {
            if (iqk_q4_k_zmm_up_gate_rows(Nx, Ny, ne00, ne11, Aup, Agate, strideA,
                    B, strideB, C, nb1, nb2, vrow_mapping, limit, first_x, nrc_x)) {
                return true;
            }
        }
    }

#if defined(__AVX512F__) && defined(HAVE_FANCY_SIMD)
    // OPT-228: GGML_IQK_IQ4NL_FUSED_UPGATE_NY1=1 (default OFF; needs GGML_IQK_IQ4NL_ZMM=1) routes IQ4_NL
    // m=1 up+gate through a lockstep 1-pass ZMM kernel (gate+up rows streamed together, activations
    // read once) with the same clamp/activation epilogue as mul_mat_up_gate_NxM -> bit-identical.
    if (Ny == 1 && typeA == GGML_TYPE_IQ4_NL && typeB == GGML_TYPE_Q8_2_X4_H && ne00 % QK4_NL == 0 &&
            iqk_iq4nl_fused_upgate_ny1_enabled() && first_x >= 0 && nrc_x >= 0 && first_x + nrc_x <= Nx) {
        DataInfo info{C + first_x, (const char *)B, nb1/sizeof(float),
            (size_t)strideB, 0, ne11, row_mapping, nb2/sizeof(float)};
        const auto op = ggml_unary_op(unary_op);
        const void * y = info.src1_row(0);
        float * dst = info.dst_row(0);
        constexpr int k_x_step = 64;
        float up[k_x_step], gate[k_x_step];
        for (long ix = 0; ix < nrc_x; ix += k_x_step) {
            const int nx = (int) std::min<long>(k_x_step, nrc_x - ix);
            if (!iqk_iq4_nl_zmm_up_gate_ny1_dots((int) ne00,
                    (const char *)Aup   + strideA*(first_x + ix),
                    (const char *)Agate + strideA*(first_x + ix), strideA, y, up, gate, nx)) {
                GGML_ASSERT(ix == 0);
                goto iq4nl_two_pass;
            }
            if (limit > 1e-6f) {
                for (int j = 0; j < nx; ++j) gate[j] = std::min(gate[j], limit);
            }
            float * out = dst + ix;
            MulMat::activate(op, nx, gate, out);
            if (op == GGML_UNARY_OP_SWIGLU_OAI) {
                MulMat::clamp_oai(nx, up);
            } else if (limit > 1e-6f) {
                for (int j = 0; j < nx; ++j) up[j] = std::max(-limit, std::min(limit, up[j]));
            }
            for (int j = 0; j < nx; ++j) out[j] *= up[j];
        }
        return true;
    }
iq4nl_two_pass:
#endif

    auto etypeA = ggml_type(typeA);
    if (MulMat::is_dequant_better(etypeA, Ny, typeB) != etypeA) {
        return false;
    }

    MulMat mm;
    if (!MulMat::prepare(typeA, typeB, ne00, mm, Ny)) {
        return false;
    }

    const auto num_rows = MulMat::num_rows(etypeA);
    if (num_rows <= 0 || Nx % num_rows != 0 || first_x % num_rows != 0 || nrc_x % num_rows != 0) {
        return false;
    }
    if (first_x < 0 || nrc_x < 0 || first_x + nrc_x > Nx) {
        return false;
    }
    if (nrc_x == 0) {
        return true;
    }

    const size_t row_size_qx = strideA;
    const size_t row_size_qy = strideB;
    DataInfo info{C + first_x, (const char *)B, nb1/sizeof(float),
        row_size_qy, 0, ne11, row_mapping, nb2/sizeof(float)};
    mm.mul_mat_up_gate_NxM(ne00,
            (const char *)Aup + row_size_qx*first_x,
            (const char *)Agate + row_size_qx*first_x,
            row_size_qx, nullptr, nullptr, info, (int) nrc_x, (int) Ny, unary_op, limit);
    return true;
}

#if defined __x86_64__

namespace {

bool MulMat::prepare(int typeA, int typeB, int ne00, MulMat& mm, int Ny) {

    (void)Ny;

#if defined(__AVX512F__) && defined(HAVE_FANCY_SIMD)
    mm.nvfp4_panel = typeA == GGML_TYPE_NVFP4 && typeB == GGML_TYPE_Q8_2_X4_H &&
        iqk_nvfp4_enabled() && iqk_nvfp4_panel_enabled();
    mm.nvfp4_prefill_tile = typeA == GGML_TYPE_NVFP4 && typeB == GGML_TYPE_Q8_2_X4_H &&
        iqk_nvfp4_enabled() && iqk_nvfp4_prefill_tile_enabled();
#endif
    switch (typeA) {
        case GGML_TYPE_F16:
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
        case GGML_TYPE_BF16_R16:
            return iqk_set_kernels_float(ne00, typeA, typeB, mm.funcs);
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q2_K_R4:
        case GGML_TYPE_Q3_K_R4:
        case GGML_TYPE_Q4_K_R4:
        case GGML_TYPE_Q5_K_R4:
        case GGML_TYPE_Q6_K_R4:
        case GGML_TYPE_IQ4_XS_R8:
        case GGML_TYPE_Q8_K_R8:
        case GGML_TYPE_Q8_KV:
        case GGML_TYPE_Q8_KV_R8:
        case GGML_TYPE_Q8_K_R16:
            return iqk_set_kernels_kquants(ne00, typeA, typeB, mm.funcs, mm.func16);
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_XXS_R4:
        case GGML_TYPE_IQ2_XS_R4:
        case GGML_TYPE_IQ2_S_R4:
        case GGML_TYPE_IQ3_XXS_R4:
        case GGML_TYPE_IQ3_S_R4:
            return iqk_set_kernels_iquants(ne00, typeA, typeB, mm.funcs, mm.func16);
        case GGML_TYPE_IQ2_KS:
        case GGML_TYPE_IQ2_K:
        case GGML_TYPE_IQ2_KL:
        case GGML_TYPE_IQ3_KS:
        case GGML_TYPE_IQ3_K:
        case GGML_TYPE_IQ4_KSS:
        case GGML_TYPE_IQ4_KS:
        case GGML_TYPE_IQ4_K:
        case GGML_TYPE_IQ5_KS:
        case GGML_TYPE_IQ5_K:
        case GGML_TYPE_IQ6_K:
        case GGML_TYPE_IQ2_K_R4:
        case GGML_TYPE_IQ3_K_R4:
        case GGML_TYPE_IQ4_K_R4:
        case GGML_TYPE_IQ5_K_R4:
        case GGML_TYPE_IQ4_KS_R4:
        case GGML_TYPE_IQ5_KS_R4:
            return iqk_set_kernels_iqk_quants(ne00, typeA, typeB, mm.funcs, mm.func16);
        case GGML_TYPE_IQ1_KT:
        case GGML_TYPE_IQ2_KT:
        case GGML_TYPE_IQ3_KT:
        case GGML_TYPE_IQ4_KT:
            return iqk_set_kernels_ktquants(ne00, typeA, typeB, mm.funcs, mm.func16);
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q6_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q4_0_R8:
        case GGML_TYPE_Q5_0_R4:
        case GGML_TYPE_Q6_0_R4:
        case GGML_TYPE_Q8_0_R8:
        case GGML_TYPE_Q8_0_R16U:
        case GGML_TYPE_IQ4_NL_R4:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            return iqk_set_kernels_legacy_quants(ne00, typeA, typeB, mm.funcs, mm.func16);
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ1_S_R4:
        case GGML_TYPE_IQ1_M_R4:
        case GGML_TYPE_IQ1_BN:
        case GGML_TYPE_IQ2_BN:
        case GGML_TYPE_IQ2_BN_R4:
        case GGML_TYPE_Q1_0_G128:
            return iqk_set_kernels_1bit(ne00, typeA, typeB, mm.funcs, mm.func16);

        default:
            return false;
    }

    return false;
}

} // namespace


#else   // __aarch64__

namespace {

bool MulMat::prepare(int typeA, int typeB, int ne00, MulMat& m, int /*Ny*/) {

    switch (typeA) {
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F32:
            return iqk_set_kernels_float(ne00, typeA, typeB, m.funcs);
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q2_K_R4:
        case GGML_TYPE_Q3_K_R4:
        case GGML_TYPE_Q4_K_R4:
        case GGML_TYPE_Q5_K_R4:
        case GGML_TYPE_Q6_K_R4:
        case GGML_TYPE_IQ4_XS_R8:
        case GGML_TYPE_Q8_K_R8:
        case GGML_TYPE_Q8_KV:
        case GGML_TYPE_Q8_KV_R8:
        case GGML_TYPE_Q8_K_R16:
            return iqk_set_kernels_kquants(ne00, typeA, typeB, m.funcs, m.func16);
        case GGML_TYPE_IQ2_KS:
        case GGML_TYPE_IQ2_K:
        case GGML_TYPE_IQ2_KL:
        case GGML_TYPE_IQ3_KS:
        case GGML_TYPE_IQ3_K:
        case GGML_TYPE_IQ4_KSS:
        case GGML_TYPE_IQ4_KS:
        case GGML_TYPE_IQ4_K:
        case GGML_TYPE_IQ5_KS:
        case GGML_TYPE_IQ5_K:
        case GGML_TYPE_IQ6_K:
        case GGML_TYPE_IQ2_K_R4:
        case GGML_TYPE_IQ3_K_R4:
        case GGML_TYPE_IQ4_K_R4:
        case GGML_TYPE_IQ5_K_R4:
        case GGML_TYPE_IQ4_KS_R4:
        case GGML_TYPE_IQ5_KS_R4:
            return iqk_set_kernels_iqk_quants(ne00, typeA, typeB, m.funcs, m.func16);
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_XXS_R4:
        case GGML_TYPE_IQ2_XS_R4:
        case GGML_TYPE_IQ2_S_R4:
        case GGML_TYPE_IQ3_XXS_R4:
        case GGML_TYPE_IQ3_S_R4:
            return iqk_set_kernels_iquants(ne00, typeA, typeB, m.funcs, m.func16);
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q6_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q4_0_R8:
        case GGML_TYPE_Q5_0_R4:
        case GGML_TYPE_Q6_0_R4:
        case GGML_TYPE_Q8_0_R8:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_IQ4_NL_R4:
        case GGML_TYPE_MXFP4:
            return iqk_set_kernels_legacy_quants(ne00, typeA, typeB, m.funcs, m.func16);
        case GGML_TYPE_IQ1_BN:
        case GGML_TYPE_IQ2_BN:
        case GGML_TYPE_IQ2_BN_R4:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ1_S_R4:
        case GGML_TYPE_IQ1_M_R4:
        case GGML_TYPE_Q1_0_G128:
            return iqk_set_kernels_1bit(ne00, typeA, typeB, m.funcs, m.func16);
        case GGML_TYPE_IQ1_KT:
        case GGML_TYPE_IQ2_KT:
        case GGML_TYPE_IQ3_KT:
        case GGML_TYPE_IQ4_KT:
            return iqk_set_kernels_ktquants(ne00, typeA, typeB, m.funcs, m.func16);
        default:
            return false;
    }

}

}

#endif // __aarch64__

namespace {

// TODO: these swiglu_oai constants shouldn't be hard coded
constexpr float k_swiglu_oai_alpha = 1.702f;
constexpr float k_swiglu_oai_limit = 7.f;

void MulMat::swiglu_oai(int n, const float * x, float * y) {
//    int i = 0;
//#if defined __AVX512F__ && defined __AVX512DQ__
//    {
//        auto max = _mm512_set1_ps(k_swiglu_oai_limit);
//        auto alpha = _mm512_set1_ps(-k_swiglu_oai_alpha);
//        for (; i + 15 < n; i += 16) {
//            auto xc = v_clamp_max(_mm512_loadu_ps(x + i), max);
//            _mm512_storeu_ps(y + i, v_silu_oai(xc, alpha));
//        }
//    }
//#endif
//#if defined __AVX2__ && defined __FMA__
//    if (i + 7 < n) {
//        auto max = _mm256_set1_ps(k_swiglu_oai_limit);
//        auto alpha = _mm256_set1_ps(-k_swiglu_oai_alpha);
//        for (; i + 7 < n; i += 8) {
//            auto xc = v_clamp_max(_mm256_loadu_ps(x + i), max);
//            _mm256_storeu_ps(y + i, v_silu_oai(xc, alpha));
//        }
//    }
//#endif
//    for (; i < n; ++i) {
//        auto xi = std::min(x[i], k_swiglu_oai_limit);
//        y[i] = xi / (1.0f + expf(-xi * k_swiglu_oai_alpha));
//    }
    for (int i = 0; i < n; ++i) {
        auto xi = std::min(x[i], k_swiglu_oai_limit);
        y[i] = xi / (1.0f + expf(-xi * k_swiglu_oai_alpha));
    }
}

void MulMat::clamp_oai(int n, float * x) {
    for (int i = 0; i < n; ++i) x[i] = 1.f + std::max(std::min(x[i], k_swiglu_oai_limit), -k_swiglu_oai_limit);
}

#if defined(__ARM_NEON) && defined(__aarch64__)
void MulMat::gelu(int n, const float * x, float * y) {
    constexpr float GELU_COEF_A = 0.044715f;
    constexpr float SQRT_2_OVER_PI  = 0.79788456080286535587989211986876f;
    int i = 0;
    auto c1 = vdupq_n_f32(GELU_COEF_A);
    auto c2 = vdupq_n_f32(2.f*SQRT_2_OVER_PI);
    for (; i + 3 < n; i += 4) {
        vst1q_f32(y + i, v_gelu(vld1q_f32(x + i), c1, c2));
    }
    for (; i < n; ++i) y[i] = 0.5f*x[i]*(1.0f + tanhf(SQRT_2_OVER_PI*x[i]*(1.0f + GELU_COEF_A*x[i]*x[i])));
}
void MulMat::silu(int n, const float * x, float * y) {
    int i = 0;
    for (; i + 3 < n; i += 4) vst1q_f32(y + i, v_silu(vld1q_f32(x + i)));
    for (; i < n; ++i) y[i] = x[i]/(1.0f + expf(-x[i]));
}
void MulMat::relu(int n, const float * x, float * y) {
    for (int j = 0; j < n; ++j) y[j] = x[j] > 0 ? x[j] : 0;
}
#endif

#if defined(__AVX2__) && defined(__FMA__)

void MulMat::gelu(int n, const float * x, float * y) {
    constexpr float GELU_COEF_A = 0.044715f;
    constexpr float SQRT_2_OVER_PI  = 0.79788456080286535587989211986876f;
    //GGML_ASSERT(n%8 == 0);
    int i = 0;
#if defined __AVX512F__ && defined __AVX512DQ__
    {
        __m512 c1 = _mm512_set1_ps(GELU_COEF_A);
        __m512 c2 = _mm512_set1_ps(2.f*SQRT_2_OVER_PI);
        for (; i + 15 < n; i += 16) _mm512_storeu_ps(y + i, v_gelu(_mm512_loadu_ps(x + i), c1, c2));
    }
#endif
#if defined __AVX2__ && defined __FMA__
    if (i + 7 < n) {
        __m256 c1 = _mm256_set1_ps(GELU_COEF_A);
        __m256 c2 = _mm256_set1_ps(2.f*SQRT_2_OVER_PI);
        for (; i + 7 < n; i += 8) _mm256_storeu_ps(y + i, v_gelu(_mm256_loadu_ps(x + i), c1, c2));

    }
#endif
    for (; i < n; ++i) y[i] = 0.5f*x[i]*(1.0f + tanhf(SQRT_2_OVER_PI*x[i]*(1.0f + GELU_COEF_A*x[i]*x[i])));
}

//void MulMat::swiglu_oai(int n, const float * x, float * y) {
//    int i = 0;
//#if defined __AVX512F__ && defined __AVX512DQ__
//    {
//        auto limit = _mm512_set1_ps(k_swiglu_oai_limit);
//        auto alpha = _mm512_set1_ps(k_swiglu_oai_alpha);
//        for (; i + 15 < n; i += 16) {
//            auto xi = _mm512_loadu_ps(x + i);
//            auto mask = _mm512_cmp
//
//        }
//        __m512 c1 = _mm512_set1_ps(GELU_COEF_A);
//        __m512 c2 = _mm512_set1_ps(2.f*SQRT_2_OVER_PI);
//        for (; i + 15 < n; i += 16) _mm512_storeu_ps(y + i, v_gelu(_mm512_loadu_ps(x + i), c1, c2));
//    }
//#endif
//#if defined __AVX2__ && defined __FMA__
//    if (i + 7 < n) {
//        __m256 c1 = _mm256_set1_ps(GELU_COEF_A);
//        __m256 c2 = _mm256_set1_ps(2.f*SQRT_2_OVER_PI);
//        for (; i + 7 < n; i += 8) _mm256_storeu_ps(y + i, v_gelu(_mm256_loadu_ps(x + i), c1, c2));
//
//    }
//#endif
//    for (; i < n; ++i) {
//        auto xi = std::min(x[i], k_swiglu_oai_limit);
//        y[i] = xi / (1.0f + expf(-xi * k_swiglu_oai_alpha));
//    }
//}


void MulMat::silu(int n, const float * x, float * y) {
    int i = 0;
#if defined __AVX512F__ && defined __AVX512DQ__
    for (; i + 15 < n; i += 16) _mm512_storeu_ps(y + i, v_silu(_mm512_loadu_ps(x + i)));
#endif
#if defined __AVX2__ && defined __FMA__
    for (; i + 7 < n; i += 8) _mm256_storeu_ps(y + i, v_silu(_mm256_loadu_ps(x + i)));
#endif
    for (; i < n; ++i) y[i] = x[i]/(1.0f + expf(-x[i]));
}

void MulMat::relu(int n, const float * x, float * y) {
    for (int j = 0; j < n; ++j) y[j] = x[j] > 0 ? x[j] : 0;
}

#endif
} // namespace

namespace {
void iqk_topk_moe(int n_experts, int n_experts_used, const float * logits,
        float * weights, int32_t * ids, void * work) {

    if (work) {
        auto sorted = (std::pair<float, int> *)work;
        for (int j = 0; j < n_experts; ++j) sorted[j] = {logits[j], j};

        std::partial_sort(sorted, sorted + n_experts_used, sorted + n_experts, std::greater<std::pair<float,int>>{});

        float max = sorted[0].first;
        float sum = 0;
        for (int j = 0; j < n_experts; ++j) {
            float p = expf(sorted[j].first - max);
            weights[j] = p;
            ids[j] = sorted[j].second;
            sum += p;
        }
        float norm = 1/sum;
        for (int j = 0; j < n_experts; ++j) weights[j] *= norm;
    } else {
        for (int j = 0; j < n_experts; ++j) ids[j] = j;

        std::partial_sort(ids, ids + n_experts_used, ids + n_experts,
                [logits] (int i1, int i2) {
                    return logits[i1] > logits[i2];
                });

        float max = logits[ids[0]];
        float sum = 0;
        for (int j = 0; j < n_experts_used; ++j) {
            float p = expf(logits[ids[j]] - max);
            weights[j] = p;
            sum += p;
        }
        for (int j = n_experts_used; j < n_experts; ++j) {
            sum += expf(logits[ids[j]] - max);
        }
        float norm = 1/sum;
        for (int j = 0; j < n_experts_used; ++j) weights[j] *= norm;
    }
}
}

void iqk_topk_moe(int n_experts, int n_experts_used, int nrows, const float * logits,
        float * weights, int32_t * ids, int ith, int nth) {

    int npt = (nrows + nth - 1)/nth;
    int first = ith*npt;
    int last  = std::min(nrows, first + npt);
    for (int row = first; row < last; ++row) {
        auto row_logits  = logits  + row*n_experts;
        auto row_weights = weights + row*n_experts_used;
        auto row_ids     = ids     + row*n_experts;
        iqk_topk_moe(n_experts, n_experts_used, row_logits, row_weights, row_ids, nullptr);
    }
}

#ifdef GGML_IQK_FLASH_ATTENTION

void * iqk_repack_k(int int_type_k, int nek0, int nek1, int nek2, int nek3, long nbk1, long nbk2, long nbk3,
        const void * data, void * work, int ith, int nth, int& repacked_type, uint64_t& row_size) {
    repacked_type = int_type_k;
    auto type_k = ggml_type(int_type_k);
    if (type_k != GGML_TYPE_Q8_0 || nek0%QK8_0 != 0) return work;
    int nrows = nek1*nek2*nek3;
    if (nrows%8 != 0) return work;
    repacked_type = int(GGML_TYPE_Q8_0_R8);
    row_size = ggml_row_size(GGML_TYPE_Q8_0, nek0);
    void * result = (char *)work + nrows*row_size;
    int npt = 8*((nrows/8 + nth - 1)/nth);
    int first = npt*ith;
    if (first >= nrows) return result;
    int last = std::min(first + npt, nrows);
    const block_q8_0 * x8[8];
    auto y = (block_q8_0_r8 *)((char *)work + first*row_size);
    int nblock = nek0/QK8_0;
#ifdef __ARM_NEON
    int8x16x2_t m0, m1, m2, m3;
#endif
    for (int row = first; row < last; row += 8) {
        int ik3 = row/(nek1*nek2);
        int ik2 = (row - ik3*nek1*nek2)/nek1;
        int ik1 = row - ik3*nek1*nek2 - ik2*nek1;
        auto this_data = (const char *)data + ik1*nbk1 + ik2*nbk2 + ik3*nbk3;
        for (int k = 0; k < 8; ++k) x8[k] = (const block_q8_0 *)(this_data + k*nbk1);
        for (int ib = 0; ib < nblock; ++ib) {
            for (int k = 0; k < 8; ++k) y[ib].d[k] = x8[k][ib].d;
#ifdef __AVX2__
            auto m0 = MM256_SET_M128I(_mm_loadu_si128((const __m128i *)x8[4][ib].qs), _mm_loadu_si128((const __m128i *)x8[0][ib].qs));
            auto m1 = MM256_SET_M128I(_mm_loadu_si128((const __m128i *)x8[5][ib].qs), _mm_loadu_si128((const __m128i *)x8[1][ib].qs));
            auto m2 = MM256_SET_M128I(_mm_loadu_si128((const __m128i *)x8[6][ib].qs), _mm_loadu_si128((const __m128i *)x8[2][ib].qs));
            auto m3 = MM256_SET_M128I(_mm_loadu_si128((const __m128i *)x8[7][ib].qs), _mm_loadu_si128((const __m128i *)x8[3][ib].qs));
            auto t0 = _mm256_unpacklo_epi32(m0, m1);
            auto t1 = _mm256_unpacklo_epi32(m2, m3);
            auto t2 = _mm256_unpackhi_epi32(m0, m1);
            auto t3 = _mm256_unpackhi_epi32(m2, m3);
            m0 = _mm256_unpacklo_epi64(t0, t1);
            m1 = _mm256_unpackhi_epi64(t0, t1);
            m2 = _mm256_unpacklo_epi64(t2, t3);
            m3 = _mm256_unpackhi_epi64(t2, t3);
            //#ifdef HAVE_FANCY_SIMD
            //                m0 = _mm256_add_epi8(m0, _mm256_set1_epi8(127));
            //                m1 = _mm256_add_epi8(m1, _mm256_set1_epi8(127));
            //                m2 = _mm256_add_epi8(m2, _mm256_set1_epi8(127));
            //                m3 = _mm256_add_epi8(m3, _mm256_set1_epi8(127));
            //#endif
            _mm256_storeu_si256((__m256i *)y[ib].qs + 0, m0);
            _mm256_storeu_si256((__m256i *)y[ib].qs + 1, m1);
            _mm256_storeu_si256((__m256i *)y[ib].qs + 2, m2);
            _mm256_storeu_si256((__m256i *)y[ib].qs + 3, m3);
            m0 = MM256_SET_M128I(_mm_loadu_si128((const __m128i *)x8[4][ib].qs+1), _mm_loadu_si128((const __m128i *)x8[0][ib].qs+1));
            m1 = MM256_SET_M128I(_mm_loadu_si128((const __m128i *)x8[5][ib].qs+1), _mm_loadu_si128((const __m128i *)x8[1][ib].qs+1));
            m2 = MM256_SET_M128I(_mm_loadu_si128((const __m128i *)x8[6][ib].qs+1), _mm_loadu_si128((const __m128i *)x8[2][ib].qs+1));
            m3 = MM256_SET_M128I(_mm_loadu_si128((const __m128i *)x8[7][ib].qs+1), _mm_loadu_si128((const __m128i *)x8[3][ib].qs+1));
            t0 = _mm256_unpacklo_epi32(m0, m1);
            t1 = _mm256_unpacklo_epi32(m2, m3);
            t2 = _mm256_unpackhi_epi32(m0, m1);
            t3 = _mm256_unpackhi_epi32(m2, m3);
            m0 = _mm256_unpacklo_epi64(t0, t1);
            m1 = _mm256_unpackhi_epi64(t0, t1);
            m2 = _mm256_unpacklo_epi64(t2, t3);
            m3 = _mm256_unpackhi_epi64(t2, t3);
            //#ifdef HAVE_FANCY_SIMD
            //                m0 = _mm256_add_epi8(m0, _mm256_set1_epi8(127));
            //                m1 = _mm256_add_epi8(m1, _mm256_set1_epi8(127));
            //                m2 = _mm256_add_epi8(m2, _mm256_set1_epi8(127));
            //                m3 = _mm256_add_epi8(m3, _mm256_set1_epi8(127));
            //#endif
            _mm256_storeu_si256((__m256i *)y[ib].qs + 4, m0);
            _mm256_storeu_si256((__m256i *)y[ib].qs + 5, m1);
            _mm256_storeu_si256((__m256i *)y[ib].qs + 6, m2);
            _mm256_storeu_si256((__m256i *)y[ib].qs + 7, m3);
#elif defined __ARM_NEON
            for (int l = 0; l < 2; ++l) {
                m0.val[0] = vld1q_s8(x8[0][ib].qs+16*l); m0.val[1] = vld1q_s8(x8[4][ib].qs+16*l);
                m1.val[0] = vld1q_s8(x8[1][ib].qs+16*l); m1.val[1] = vld1q_s8(x8[5][ib].qs+16*l);
                m2.val[0] = vld1q_s8(x8[2][ib].qs+16*l); m2.val[1] = vld1q_s8(x8[6][ib].qs+16*l);
                m3.val[0] = vld1q_s8(x8[3][ib].qs+16*l); m3.val[1] = vld1q_s8(x8[7][ib].qs+16*l);
                auto row01 = vtrnq_s32(vreinterpretq_s32_s8(m0.val[0]), vreinterpretq_s32_s8(m1.val[0]));
                auto row23 = vtrnq_s32(vreinterpretq_s32_s8(m2.val[0]), vreinterpretq_s32_s8(m3.val[0]));
                m0.val[0] = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s32(row01.val[0]), vreinterpretq_s64_s32(row23.val[0])));
                m1.val[0] = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s32(row01.val[1]), vreinterpretq_s64_s32(row23.val[1])));
                m2.val[0] = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s32(row01.val[0]), vreinterpretq_s64_s32(row23.val[0])));
                m3.val[0] = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s32(row01.val[1]), vreinterpretq_s64_s32(row23.val[1])));
                row01 = vtrnq_s32(vreinterpretq_s32_s8(m0.val[1]), vreinterpretq_s32_s8(m1.val[1]));
                row23 = vtrnq_s32(vreinterpretq_s32_s8(m2.val[1]), vreinterpretq_s32_s8(m3.val[1]));
                m0.val[1] = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s32(row01.val[0]), vreinterpretq_s64_s32(row23.val[0])));
                m1.val[1] = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s32(row01.val[1]), vreinterpretq_s64_s32(row23.val[1])));
                m2.val[1] = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s32(row01.val[0]), vreinterpretq_s64_s32(row23.val[0])));
                m3.val[1] = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s32(row01.val[1]), vreinterpretq_s64_s32(row23.val[1])));
                vst1q_s8_x2(y[ib].qs +  0 + 128*l, m0);
                vst1q_s8_x2(y[ib].qs + 32 + 128*l, m1);
                vst1q_s8_x2(y[ib].qs + 64 + 128*l, m2);
                vst1q_s8_x2(y[ib].qs + 96 + 128*l, m3);
            }
#else
            for (int l = 0; l < 4; ++l) {
                for (int k = 0; k < 8; ++k) for (int i = 0; i < 4; ++i) {
                    y[ib].qs[32*l+4*k+i+  0] = x8[k][ib].qs[i+4*l+ 0];
                    y[ib].qs[32*l+4*k+i+128] = x8[k][ib].qs[i+4*l+16];
                }
            }
#endif
        }
        y += nblock;
    }
    return result;
}

#if defined(GGML_IQK_FLASH_ATTENTION)  // AKX-ALL-LB4: fa/ templates vendored (ik_llama d48241315); was "#if 0" in the Stage-1 port
#include "iqk_flash_impl.h"
#include "fa/iqk_fa_templates.h"

// OPT-236 (see iqk_flash_impl.h).
thread_local iqk_fa_preq_t iqk_fa_preq;

int iqk_fa_preq_row_size(int Dk) {
#ifdef __AVX2__
    static_assert(std::is_same_v<HelperQ80::block_q8, block_q8_2>);
    if (Dk <= 0 || Dk%QK8_2 != 0) return 0;
    return int(Dk/QK8_2*sizeof(block_q8_2));
#else
    (void)Dk;
    return 0;
#endif
}

void iqk_fa_preq_convert(int Dk, int i0, int i1, int stride_q, const float * q, char * dst) {
    const int row_size = iqk_fa_preq_row_size(Dk);
    for (int i = i0; i < i1; ++i) {
        quantize_row_q8_2_x4(q + int64_t(i)*stride_q, dst + int64_t(i)*row_size, Dk); // == HelperQ80::convert, one row
    }
}

bool iqk_flash_attn_impl(int int_type_k,         // type of k
                         int int_type_v,         // type of v
                         int Dk,                 // K head size
                         int Dv,                 // V head size
                         int nq1,                // number of columns in q
                         int nk1,                // number of rows in k
                         int stride_q,           // distance between q columns in bytes
                         int stride_k,           // distance between k rows in bytes
                         int stride_v,           // distance between v rows in bytes
                         int stride_m,           // distance between mask rows (in bytes
                         int stride_qkv,         // distance between rows in mask (in bytes)
                         const float * q,        // q matrix.
                         const void  * k,        // k matrix. Assumed to be fp16, nq x nk elements
                         const void  * v,        // v matrix. Assumed to be fp16, nq x nk elements
                         const void  * mask,     // mask. If not null, assumed to be fp16. nq x nk elements
                         const float * sinksf,   // mask. If not null, assumed to be fp16. nq x nk elements
                         [[maybe_unused]] int nsinks,
                         float         scale,    // scale applied before softmax
                         float         softcap,  // if > 0, a "soft-cap" operation is applied before softmax
                         float       * qkv,      // v*softmax(scale*(k*q))
                         float * M, float * S) {

    if (!mask || nk1%32 != 0) return false; // the implementation assumes mask is not null and nk is a multiple of 32

    if (Dk == 576 && Dv == 512) {
        return iqk_fa_576_512(int_type_k, int_type_v, nq1, nk1, stride_q, stride_k, stride_v, stride_m, stride_qkv,
                q, k, v, mask, scale, softcap, qkv, sinksf, M, S);
    }
    if (Dk == 512 && Dv == 512) {
        return iqk_fa_512_512(int_type_k, int_type_v, nq1, nk1, stride_q, stride_k, stride_v, stride_m, stride_qkv,
                q, k, v, mask, scale, softcap, qkv, sinksf, M, S);
    }
    if (Dk == 320 && Dv == 256) {
        return iqk_fa_320_256(int_type_k, int_type_v, nq1, nk1, stride_q, stride_k, stride_v, stride_m, stride_qkv,
                q, k, v, mask, scale, softcap, qkv, sinksf, M, S);
    }

    if (Dk == 192 && Dv == 128) {
        return iqk_fa_192_128(int_type_k, int_type_v, nq1, nk1, stride_q, stride_k, stride_v, stride_m, stride_qkv,
                q, k, v, mask, scale, softcap, qkv, sinksf, M, S);
    }

    if (Dk == 192 && Dv == 192) {
        return iqk_fa_192_192(int_type_k, int_type_v, nq1, nk1, stride_q, stride_k, stride_v, stride_m, stride_qkv,
                q, k, v, mask, scale, softcap, qkv, sinksf, M, S);
    }

    if (Dk == 256 && Dv == 256) {
        return iqk_fa_256_256(int_type_k, int_type_v, nq1, nk1, stride_q, stride_k, stride_v, stride_m, stride_qkv,
                q, k, v, mask, scale, softcap, qkv, sinksf, M, S);
    }

    if (Dk == 128 && Dv == 128) {
        return iqk_fa_128_128(int_type_k, int_type_v, nq1, nk1, stride_q, stride_k, stride_v, stride_m, stride_qkv,
                q, k, v, mask, scale, softcap, qkv, sinksf, M, S);
    }

    if (Dk == 96 && Dv == 96) {
        return iqk_fa_96_96(int_type_k, int_type_v, nq1, nk1, stride_q, stride_k, stride_v, stride_m, stride_qkv,
                q, k, v, mask, scale, softcap, qkv, sinksf, M, S);
    }

    if (Dk == 64 && Dv == 64) {
        return iqk_fa_64_64(int_type_k, int_type_v, nq1, nk1, stride_q, stride_k, stride_v, stride_m, stride_qkv,
                q, k, v, mask, scale, softcap, qkv, sinksf, M, S);
    }

    return false;
}
#endif

namespace {
#ifdef __ARM_NEON
template <int head_dim>
void iqk_fused_delta_net_neon_impl(int n_heads, int gqa_ratio, int repeat_type, int n_tokens, int n_seqs,
        size_t vnb1, size_t vnb2, size_t vnb3,
        const float * q_data, const float * k_data, const float * v_data, const float * g_data, const float * beta_data,
        const float * state_in, float * out_data, float * state_out, int save_all_steps, int state_step_stride, int ith, int nth) {
    const int total_heads = n_heads * n_seqs;
    const int heads_per_thread = (total_heads + nth - 1) / nth;
    const int h_start = ith * heads_per_thread;
    const int h_end = (h_start + heads_per_thread < total_heads) ? h_start + heads_per_thread : total_heads;

    static_assert(head_dim % 4 == 0);

    const float scale = 1.0f / sqrtf((float) head_dim);

    float v_new_buf[head_dim];
    float v_prime[head_dim], out_val[head_dim];

    float32x4x4_t vs4[4];

    for (int h_idx = h_start; h_idx < h_end; ++h_idx) {
        const int batch_idx = h_idx / n_heads;
        const int head_idx  = h_idx % n_heads;
        const int head_idx_kq = repeat_type == 0 ? head_idx / gqa_ratio : head_idx % (n_heads/gqa_ratio);

        const int qkv_head_offset_kq  = batch_idx * (head_dim * n_tokens * n_heads/gqa_ratio) + head_idx_kq * (head_dim * n_tokens);
        const int qkv_token_stride    = head_dim;
        const int g_batch_offset      = batch_idx * n_tokens * n_heads;
        const int state_head_offset   = batch_idx * (head_dim * head_dim * n_heads) + head_idx * (head_dim * head_dim);
        const int out_head_offset     = batch_idx * (head_dim * n_heads * n_tokens) + head_idx * head_dim;
        const int out_token_stride    = head_dim * n_heads;

        float * state = state_out + state_head_offset;
        for (int i = 0; i < head_dim * head_dim; ++i) {
            state[i] = state_in[state_head_offset + i];
        }

        for (int t = 0; t < n_tokens; ++t) {
            const float * q_t = q_data + qkv_head_offset_kq + t * qkv_token_stride;
            const float * k_t = k_data + qkv_head_offset_kq + t * qkv_token_stride;
            const float * v_t = v_data + batch_idx * vnb3 + head_idx * vnb2 + t * vnb1;

            const float g_val    = g_data[g_batch_offset + t * n_heads + head_idx];
            const float beta_raw = beta_data[g_batch_offset + t * n_heads + head_idx];

            float kq_sum    = 0.0f;
            auto vqksum = vdupq_n_f32(0.0f);
            for (int i = 0; i < head_dim; i += 4) {
                auto vq = vld1q_f32(q_t + i);
                auto vk = vld1q_f32(k_t + i);
                vqksum = vfmaq_f32(vqksum, vq, vk);
            }
            kq_sum = vaddvq_f32(vqksum);

            const float beta_val = 1.0f / (1.0f + expf(-beta_raw));
            const float decay    = expf(fminf(g_val, 50.0f));

            float attn_score = kq_sum * scale;

            float * out_t = out_data + out_head_offset + t * out_token_stride;

            std::memset(v_prime, 0, head_dim*sizeof(float));
            std::memset(out_val, 0, head_dim*sizeof(float));
            for (int col = 0; col < head_dim; ++col) {
                const float k_col = k_t[col];
                const float q_col = q_t[col];
                for (int row = 0; row < head_dim; ++row) {
                    const float s = state[row + col * head_dim];
                    v_prime[row] += s * k_col;
                    out_val[row] += s * q_col;
                }
            }
            for (int row = 0; row < head_dim; ++row) {
                const float v_new = v_t[row] * beta_val - v_prime[row] * beta_val * decay;
                v_new_buf[row] = v_new;
                out_t[row] = out_val[row] * decay * scale + v_new * attn_score;
            }

            auto vd = vdupq_n_f32(decay);
            auto vmin = vdupq_n_f32(-1e6f);
            auto vmax = vdupq_n_f32( 1e6f);
            for (int col = 0; col < head_dim; col += 4) {
                auto vk = vld1q_f32(k_t + col);
                for (int row = 0; row < head_dim; row += 16) {
                    for (int k = 0; k < 4; ++k) {
                        vs4[k] = vld1q_f32_x4(state + (col + k)*head_dim + row);
                        for (int j = 0; j < 4; ++j) vs4[k].val[j] = vmulq_f32(vs4[k].val[j], vd);
                    }
                    auto vn = vld1q_f32_x4(v_new_buf + row);
                    for (int j = 0; j < 4; ++j) {
                        vs4[0].val[j] = vfmaq_laneq_f32(vs4[0].val[j], vn.val[j], vk, 0);
                        vs4[1].val[j] = vfmaq_laneq_f32(vs4[1].val[j], vn.val[j], vk, 1);
                        vs4[2].val[j] = vfmaq_laneq_f32(vs4[2].val[j], vn.val[j], vk, 2);
                        vs4[3].val[j] = vfmaq_laneq_f32(vs4[3].val[j], vn.val[j], vk, 3);
                    }
                    for (int k = 0; k < 4; ++k) {
                        for (int j = 0; j < 4; ++j) {
                            vs4[k].val[j] = vmaxq_f32(vminq_f32(vs4[k].val[j], vmax), vmin);
                        }
                        vst1q_f32_x4(state + (col + k)*head_dim + row, vs4[k]);
                    }
                }
            }

            if (save_all_steps && t + 1 < n_tokens) {
                float * next_state = state_out + (t + 1) * state_step_stride + state_head_offset;
                std::memcpy(next_state, state, head_dim * head_dim * sizeof(float));
                state = next_state;
            }
        }
    }
}
#endif
template <int head_dim>
void iqk_fused_delta_net_impl(int n_heads, int gqa_ratio, int repeat_type, int n_tokens, int n_seqs,
        size_t vnb1, size_t vnb2, size_t vnb3,
        const float * q_data, const float * k_data, const float * v_data, const float * g_data, const float * beta_data,
        const float * state_in, float * out_data, float * state_out, int save_all_steps, int state_step_stride, int ith, int nth) {
#ifdef __ARM_NEON
    iqk_fused_delta_net_neon_impl<head_dim>(n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs, vnb1, vnb2, vnb3,
            q_data, k_data, v_data, g_data, beta_data, state_in, out_data, state_out, save_all_steps, state_step_stride, ith, nth);
    return;
#endif
    const int total_heads = n_heads * n_seqs;
    const int heads_per_thread = (total_heads + nth - 1) / nth;
    const int h_start = ith * heads_per_thread;
    const int h_end = (h_start + heads_per_thread < total_heads) ? h_start + heads_per_thread : total_heads;

#ifdef __AVX2__
    static_assert(head_dim % 8 == 0);
#endif

    const float scale = 1.0f / sqrtf((float) head_dim);

#ifdef __AVX512F__
    __m512 v_prime[head_dim/16], out_val[head_dim/16];
#else
    float v_new_buf[head_dim];
    float v_prime[head_dim], out_val[head_dim];
#endif

    for (int h_idx = h_start; h_idx < h_end; ++h_idx) {
        const int batch_idx = h_idx / n_heads;
        const int head_idx  = h_idx % n_heads;
        const int head_idx_kq = repeat_type == 0 ? head_idx / gqa_ratio : head_idx % (n_heads/gqa_ratio);

        const int qkv_head_offset_kq  = batch_idx * (head_dim * n_tokens * n_heads/gqa_ratio) + head_idx_kq * (head_dim * n_tokens);
        const int qkv_token_stride = head_dim;
        const int g_batch_offset   = batch_idx * n_tokens * n_heads;
        const int state_head_offset = batch_idx * (head_dim * head_dim * n_heads) + head_idx * (head_dim * head_dim);
        const int out_head_offset  = batch_idx * (head_dim * n_heads * n_tokens) + head_idx * head_dim;
        const int out_token_stride = head_dim * n_heads;

        float * state = state_out + state_head_offset;
        for (int i = 0; i < head_dim * head_dim; ++i) {
            state[i] = state_in[state_head_offset + i];
        }

        for (int t = 0; t < n_tokens; ++t) {
            const float * q_t = q_data + qkv_head_offset_kq + t * qkv_token_stride;
            const float * k_t = k_data + qkv_head_offset_kq + t * qkv_token_stride;
            const float * v_t = v_data + batch_idx * vnb3 + head_idx * vnb2 + t * vnb1;

            const float g_val    = g_data[g_batch_offset + t * n_heads + head_idx];
            const float beta_raw = beta_data[g_batch_offset + t * n_heads + head_idx];

            float kq_sum    = 0.0f;
#if defined __AVX512F__
            auto vqksum = _mm512_setzero_ps();
            for (int i = 0; i < head_dim; i += 16) {
                auto vq = _mm512_loadu_ps(q_t + i);
                auto vk = _mm512_loadu_ps(k_t + i);
                vqksum = _mm512_fmadd_ps(vk, vq, vqksum);
            }
            kq_sum = _mm512_reduce_add_ps(vqksum);
#elif defined __AVX2__
            auto vqksum = _mm256_setzero_ps();
            for (int i = 0; i < head_dim; i += 8) {
                auto vq = _mm256_loadu_ps(q_t + i);
                auto vk = _mm256_loadu_ps(k_t + i);
                vqksum = _mm256_fmadd_ps(vk, vq, vqksum);
            }
            kq_sum = hsum_float_8(vqksum);
#else
            for (int i = 0; i < head_dim; ++i) {
                kq_sum += k_t[i] * q_t[i];
            }
#endif

            const float beta_val = 1.0f / (1.0f + expf(-beta_raw));
            const float decay    = expf(fminf(g_val, 50.0f));

            float attn_score = kq_sum * scale;

            float * out_t = out_data + out_head_offset + t * out_token_stride;

#ifdef __AVX512F__
            for (int j = 0; j < head_dim/16; ++j) {
                v_prime[j] = out_val[j] = _mm512_setzero_ps();
            }
            for (int col = 0; col < head_dim; ++col) {
                auto k_col = _mm512_set1_ps(k_t[col]);
                auto q_col = _mm512_set1_ps(q_t[col]);
                for (int j = 0; j < head_dim/16; ++j) {
                    auto s = _mm512_loadu_ps(state + col * head_dim + 16*j);
                    v_prime[j] = _mm512_fmadd_ps(s, k_col, v_prime[j]);
                    out_val[j] = _mm512_fmadd_ps(s, q_col, out_val[j]);
                }
            }
            auto c1 = _mm512_set1_ps(beta_val);
            auto c2 = _mm512_set1_ps(beta_val*decay);
            auto c3 = _mm512_set1_ps(decay*scale);
            auto c4 = _mm512_set1_ps(attn_score);
            for (int j = 0; j < head_dim/16; ++j) {
                auto v = _mm512_loadu_ps(v_t + 16*j);
                v_prime[j] = _mm512_sub_ps(_mm512_mul_ps(v, c1), _mm512_mul_ps(v_prime[j], c2));
                auto oval = _mm512_fmadd_ps(v_prime[j], c4, _mm512_mul_ps(out_val[j], c3));
                _mm512_storeu_ps(out_t + 16*j, oval);
            }
            auto vmin = _mm512_set1_ps(-1e6f);
            auto vmax = _mm512_set1_ps( 1e6f);
            auto vd   = _mm512_set1_ps(decay);
            for (int col = 0; col < head_dim; ++col) {
                auto vk = _mm512_set1_ps(k_t[col]);
                for (int j = 0; j < head_dim/16; ++j) {
                    auto vs = _mm512_loadu_ps(state + col * head_dim + 16*j);
                    vs = _mm512_fmadd_ps(v_prime[j], vk, _mm512_mul_ps(vs, vd));
                    vs = _mm512_max_ps(vmin, _mm512_min_ps(vmax, vs));
                    _mm512_storeu_ps(state + col * head_dim + 16*j, vs);
                }
            }
#else
            std::memset(v_prime, 0, head_dim*sizeof(float));
            std::memset(out_val, 0, head_dim*sizeof(float));
            for (int col = 0; col < head_dim; ++col) {
                const float k_col = k_t[col];
                const float q_col = q_t[col];
                for (int row = 0; row < head_dim; ++row) {
                    const float s = state[row + col * head_dim];
                    v_prime[row] += s * k_col;
                    out_val[row] += s * q_col;
                }
            }
            for (int row = 0; row < head_dim; ++row) {
                const float v_new = v_t[row] * beta_val - v_prime[row] * beta_val * decay;
                v_new_buf[row] = v_new;
                out_t[row] = out_val[row] * decay * scale + v_new * attn_score;
            }

#ifdef __AVX2__
            auto vd = _mm256_set1_ps(decay);
            auto vmin = _mm256_set1_ps(-1e6f);
            auto vmax = _mm256_set1_ps( 1e6f);
            for (int col = 0; col < head_dim; ++col) {
                auto vk = _mm256_set1_ps(k_t[col]);
                for (int row = 0; row < head_dim; row += 8) {
                    auto vs = _mm256_loadu_ps(state + col * head_dim + row);
                    auto vn = _mm256_loadu_ps(v_new_buf + row);
                    vs = _mm256_fmadd_ps(vn, vk, _mm256_mul_ps(vs, vd));
                    auto mask_l = _mm256_cmp_ps(vs, vmin, _CMP_LT_OQ);
                    auto mask_u = _mm256_cmp_ps(vs, vmax, _CMP_GT_OQ);
                    vs = _mm256_or_ps(_mm256_and_ps(mask_l, vmin), _mm256_andnot_ps(mask_l, vs));
                    vs = _mm256_or_ps(_mm256_and_ps(mask_u, vmax), _mm256_andnot_ps(mask_u, vs));
                    _mm256_storeu_ps(state + col * head_dim + row, vs);
                }
            }
#else
            for (int col = 0; col < head_dim; ++col) {
                const float k_col = k_t[col];
                for (int row = 0; row < head_dim; ++row) {
                    float s = state[row + col * head_dim];
                    s = decay * s + v_new_buf[row] * k_col;
                    state[row + col * head_dim] = fminf(fmaxf(s, -1e6f), 1e6f);
                }
            }
#endif
#endif

            if (save_all_steps && t + 1 < n_tokens) {
                float * next_state = state_out + (t + 1) * state_step_stride + state_head_offset;
                std::memcpy(next_state, state, head_dim * head_dim * sizeof(float));
                state = next_state;
            }
        }
    }
}
}

bool iqk_fused_delta_net(int head_dim, int n_heads, int gqa_ratio, int repeat_type, int n_tokens, int n_seqs,
        size_t vnb1, size_t vnb2, size_t vnb3,
        const float * q_data, const float * k_data, const float * v_data, const float * g_data, const float * beta_data,
        const float * state_in, float * out_data, float * state_out, int save_all_steps, int state_step_stride, int ith, int nth) {
    if (head_dim != 64 && head_dim != 128) {
        return false;
    }
    if (head_dim == 64) {
        iqk_fused_delta_net_impl<64>(n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs, vnb1, vnb2, vnb3, q_data, k_data, v_data, g_data, beta_data, state_in,
                out_data, state_out, save_all_steps, state_step_stride, ith, nth);
    } else {
        iqk_fused_delta_net_impl<128>(n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs, vnb1, vnb2, vnb3, q_data, k_data, v_data, g_data, beta_data, state_in,
                out_data, state_out, save_all_steps, state_step_stride, ith, nth);
    }
    return true;
}
#endif // iqk port: flash/delta-net guard

#else  // IQK_IMPLEMENT

#include "ggml-impl.h"

extern "C" IQK_API bool iqk_mul_mat(int, long, long, long, int, const void *, long, int, const void *, long, float *, long, int, int) {
    GGML_ABORT("Unsupported CPU. You may need to manually set compilation flags\n");
    return false;
}

extern "C" IQK_API bool iqk_mul_mat_4d(long /*Nx*/, long /*Ny*/, long /*ne00*/,
        long /*ne02*/, long /*ne03*/, long /*ne12*/, long /*ne13*/,
        long /*nb02*/, long /*nb03*/, long /*nb12*/, long /*nb13*/, long /*nb2*/, long /*nb3*/,
        int /*typeA*/, const void * /*A*/, long /*strideA*/,
        int /*typeB*/, const void * /*B*/, long /*strideB*/,
        float * /*C*/, long /*stride_C*/, bool /*allow_rowexact*/, int /*ith*/, int /*nth*/) {
    GGML_ABORT("Unsupported CPU. You may need to manually set compilation flags\n");
    return false;
}

extern "C" IQK_API bool iqk_mul_mat_moe(long, long, long, int, int, const void *, long, int, const void *, long, float *, long, long,
        const void *, bool, int, int) {
    GGML_ABORT("Unsupported CPU. You may need to manually set compilation flags\n");
    return false;
}

extern "C" IQK_API int iqk_mul_mat_moe_granularity_ny(int, long, bool) {
    GGML_ABORT("Unsupported CPU. You may need to manually set compilation flags\n");
    return 1;
}

extern "C" IQK_API bool iqk_mul_mat_moe_range(long, long, long, int, int, const void *, long, int, const void *, long, float *, long, long,
        const void *, bool, long, long) {
    GGML_ABORT("Unsupported CPU. You may need to manually set compilation flags\n");
    return false;
}

extern "C" IQK_API int iqk_mul_mat_rows_granularity(long, long, int, int, bool) {
    return 0;
}

extern "C" IQK_API bool iqk_mul_mat_rows(long, long, int, const void *, long, int, const void *, long, float *, long, bool, long, long) {
    return false;
}

extern "C" IQK_API int iqk_mul_mat_moe_row_granularity(int) {
    GGML_ABORT("Unsupported CPU. You may need to manually set compilation flags\n");
    return 1;
}

extern "C" IQK_API bool iqk_mul_mat_moe_rows(long, long, long, int, int, const void *, long, int, const void *, long, float *, long, long,
        const void *, long, long) {
    GGML_ABORT("Unsupported CPU. You may need to manually set compilation flags\n");
    return false;
}

extern "C" IQK_API bool iqk_moe_fused_up_gate(long /*Nx*/, long /*Ny*/, long /*ne00*/, int /*ne11*/, int /*unary_op*/,
        int /*typeA*/, const void * /*Aup*/, const void * /*Agate*/, long /*strideA*/,
        int /*typeB*/, const void * /*B*/, long /*strideB*/,
        float * /*C*/, long /*nb1*/, long /*nb2*/, const void * /*vrow_mapping*/, float, int /*ith*/, int /*nth*/) {
    GGML_ABORT("Unsupported CPU. You may need to manually set compilation flags\n");
    return false;
}

extern "C" IQK_API bool iqk_moe_fused_up_gate_rows(long /*Nx*/, long /*Ny*/, long /*ne00*/, int /*ne11*/, int /*unary_op*/,
        int /*typeA*/, const void * /*Aup*/, const void * /*Agate*/, long /*strideA*/,
        int /*typeB*/, const void * /*B*/, long /*strideB*/,
        float * /*C*/, long /*nb1*/, long /*nb2*/, const void * /*vrow_mapping*/, float /*limit*/,
        long /*first_x*/, long /*nrc_x*/) {
    return false;
}

bool iqk_fused_delta_net(int, int, int, int, int, int,
        size_t, size_t, size_t,
        const float *, const float *, const float *, const float *, const float *,
        const float *, float *, float *, int, int, int, int) {
    return false;
}


#endif
