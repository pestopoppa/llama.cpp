#pragma once

// OPT-56: fused DS41F Engram gate (GGML_CPU_DS41_ENGRAM_GATE_FUSED=1).
//
// Replaces the ~21-node chain in llama_model_deepseek4::graph::build_engram
//   cont(key), cont(val), rms_norm(h), rms_norm(key), mul(q_w,k_w), mul, mul, sum_rows, scale,
//   abs, clamp, sqrt, neg, step, scale_bias, mul, sigmoid, mul(mask), repeat, mul, add
// with ONE GGML_OP_CUSTOM node:
//   out[:, s, t] = h[:, s, t] + val[:, t] * gate(s, t)
// srcs: [0] h [n_embd, hc, T] f32 (nb0 == 4), [1] kv [n_embd*(hc+1), T] f32 (nb0 == 4),
//       [2] q_w [n_embd, hc] f32 contig, [3] k_w [n_embd, hc] f32 contig, [4] gate_mask [1, 1, T] f32.
// userdata carries the eps float bit pattern (no lifetime issues).
//
// Per-element float rounding mirrors the baseline ops exactly (x*scale, hn*kn, *(q*k), v*g, h+);
// the AVX-512 path also mirrors the reduction order of the default CPU row paths (rms_norm 8x double
// accumulators, sum_rows 4x16 float accumulators), so it is bit-identical to the 1-thread baseline.
// Threads partition the hc*T independent (stream, token) rows; dst never aliases a src (a new
// tensor that gallocr cannot place in-place since GGML_OP_CUSTOM is not in ggml_op_can_inplace).

#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define DS41_ENGRAM_GATE_X86 1
#endif

// Every mul/add below is a separate rounding in the baseline graph: forbid FMA contraction.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif

static inline float ds41_engram_gate_finish(double dot_sum, float inv_sqrt_n, float mask) {
    float d = (float) dot_sum;                          // sum_rows
    d = d * inv_sqrt_n;                                 // ggml_scale
    // abs -> clamp(1e-6, inf) -> sqrt. Spelled exactly like ggml_compute_forward_clamp_f32
    // (MAX(MIN(x, max), min); _mm512_max_ps(_mm512_min_ps(x, max), min) returns the same), not
    // fmaxf: identical for every non-NaN dot, and a NaN dot clamps to +inf (gate 1) on both paths
    // instead of fmaxf's 1e-6 (DS41-B3.1 edge-case parity with the unfused graph).
    float c = fabsf(d);
    c = (c < INFINITY) ? c : INFINITY;
    c = (c > 1e-6f) ? c : 1e-6f;
    const float mag = sqrtf(c);
    // step(neg(dot)) -> scale_bias(-2, 1): +1 at dot == +0.0 (torch.copysign semantics, DS41-B3.1),
    // exactly -1/+1 for every non-zero dot; -0.0 and NaN also give +1 (see deepseek41.cpp build_engram)
    const float stp = (-d > 0.0f) ? 1.0f : 0.0f;
    const float sgn = stp * -2.0f + 1.0f;               // scale_bias(-2, 1)
    const float g   = 1.f / (1.f + expf(-(mag * sgn))); // sigmoid
    return g * mask;                                    // * gate_mask
}

// rms_norm row-path order (ops.cpp ggml_compute_forward_rms_norm_f32): float squares, 8 interleaved
// double accumulators, folded sequentially, then mean -> float, scale = 1/sqrtf(mean + eps).
static inline float ds41_engram_gate_rms_scale(const float * x, int64_t n, float eps) {
    double a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int64_t i = 0;
    for (; i + 7 < n; i += 8) {
        for (int j = 0; j < 8; ++j) {
            a[j] += (double) (x[i + j] * x[i + j]);
        }
    }
    double sum = a[0];
    for (int j = 1; j < 8; ++j) {
        sum += a[j];
    }
    for (; i < n; ++i) {
        sum += (double) (x[i] * x[i]);
    }
    const float mean = (float) (sum / n);
    return 1.0f/sqrtf(mean + eps);
}

static inline void ds41_engram_gate_row_scalar(
        const float * h, const float * k, const float * v, const float * qw, const float * kw,
        float * y, int64_t n, float eps, float inv_sqrt_n, float mask) {
    const float sh = ds41_engram_gate_rms_scale(h, n, eps);
    const float sk = ds41_engram_gate_rms_scale(k, n, eps);
    double dot = 0.0; // ggml_vec_sum_f32 order
    for (int64_t i = 0; i < n; ++i) {
        dot += (double) (((h[i] * sh) * (k[i] * sk)) * (qw[i] * kw[i]));
    }
    const float g = ds41_engram_gate_finish(dot, inv_sqrt_n, mask);
    for (int64_t i = 0; i < n; ++i) {
        y[i] = h[i] + v[i] * g;
    }
}

#if defined(DS41_ENGRAM_GATE_X86)
__attribute__((target("avx512f")))
static inline float ds41_engram_gate_rms_scale_avx512(const float * x, int64_t n, float eps) {
    // same 8 accumulators as the scalar row path: lane j holds elements i == j (mod 8), added in order
    __m512d acc = _mm512_setzero_pd();
    int64_t i = 0;
    for (; i + 15 < n; i += 16) {
        const __m512 vx = _mm512_loadu_ps(x + i);
        const __m512 sq = _mm512_mul_ps(vx, vx);
        acc = _mm512_add_pd(acc, _mm512_cvtps_pd(_mm512_castps512_ps256(sq)));
        acc = _mm512_add_pd(acc, _mm512_cvtps_pd(_mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(sq), 1))));
    }
    for (; i + 7 < n; i += 8) {
        const __m256 vx = _mm256_loadu_ps(x + i);
        acc = _mm512_add_pd(acc, _mm512_cvtps_pd(_mm256_mul_ps(vx, vx)));
    }
    alignas(64) double a[8];
    _mm512_store_pd(a, acc);
    double sum = a[0];
    for (int j = 1; j < 8; ++j) {
        sum += a[j];
    }
    for (; i < n; ++i) {
        sum += (double) (x[i] * x[i]);
    }
    const float mean = (float) (sum / n);
    return 1.0f/sqrtf(mean + eps);
}

__attribute__((target("avx512f")))
static inline __m512 ds41_engram_gate_prod16(
        const float * h, const float * k, const float * qw, const float * kw,
        __m512 vsh, __m512 vsk, int64_t i, __mmask16 m) {
    const __m512 hn = _mm512_mul_ps(_mm512_maskz_loadu_ps(m, h + i), vsh);
    const __m512 kn = _mm512_mul_ps(_mm512_maskz_loadu_ps(m, k + i), vsk);
    const __m512 w  = _mm512_mul_ps(_mm512_maskz_loadu_ps(m, qw + i), _mm512_maskz_loadu_ps(m, kw + i));
    return _mm512_mul_ps(_mm512_mul_ps(hn, kn), w); // masked-off lanes are (+0*s)*(+0*s)*(+0*+0) = +0
}

__attribute__((target("avx512f")))
static void ds41_engram_gate_row_avx512(
        const float * h, const float * k, const float * v, const float * qw, const float * kw,
        float * y, int64_t n, float eps, float inv_sqrt_n, float mask) {
    const float sh = ds41_engram_gate_rms_scale_avx512(h, n, eps);
    const float sk = ds41_engram_gate_rms_scale_avx512(k, n, eps);
    const __m512 vsh = _mm512_set1_ps(sh);
    const __m512 vsk = _mm512_set1_ps(sk);

    // products exactly as mul(mul(hn, kn), mul(q_w, k_w)); reduction exactly as the default
    // sum_rows path (ops.cpp ggml_sum_row_f32_avx512: 4x16 float accumulators, 16-wide, masked tail)
    __m512 acc0 = _mm512_setzero_ps();
    int64_t i = 0;
    if (n >= 64) {
        __m512 acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps();
        __m512 acc3 = _mm512_setzero_ps();
        for (; i + 64 <= n; i += 64) {
            acc0 = _mm512_add_ps(acc0, ds41_engram_gate_prod16(h, k, qw, kw, vsh, vsk, i +  0, 0xFFFF));
            acc1 = _mm512_add_ps(acc1, ds41_engram_gate_prod16(h, k, qw, kw, vsh, vsk, i + 16, 0xFFFF));
            acc2 = _mm512_add_ps(acc2, ds41_engram_gate_prod16(h, k, qw, kw, vsh, vsk, i + 32, 0xFFFF));
            acc3 = _mm512_add_ps(acc3, ds41_engram_gate_prod16(h, k, qw, kw, vsh, vsk, i + 48, 0xFFFF));
        }
        acc0 = _mm512_add_ps(acc0, acc1);
        acc2 = _mm512_add_ps(acc2, acc3);
        acc0 = _mm512_add_ps(acc0, acc2);
    }
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm512_add_ps(acc0, ds41_engram_gate_prod16(h, k, qw, kw, vsh, vsk, i, 0xFFFF));
    }
    if (i < n) {
        acc0 = _mm512_add_ps(acc0, ds41_engram_gate_prod16(h, k, qw, kw, vsh, vsk, i, (__mmask16) ((1u << (unsigned) (n - i)) - 1u)));
    }
    const float g = ds41_engram_gate_finish((double) _mm512_reduce_add_ps(acc0), inv_sqrt_n, mask);

    const __m512 vg = _mm512_set1_ps(g);
    i = 0;
    for (; i + 15 < n; i += 16) {
        // no FMA: baseline rounds v*g before the add
        _mm512_storeu_ps(y + i, _mm512_add_ps(_mm512_loadu_ps(h + i), _mm512_mul_ps(_mm512_loadu_ps(v + i), vg)));
    }
    for (; i < n; ++i) {
        y[i] = h[i] + v[i] * g;
    }
}

static inline bool ds41_engram_gate_has_avx512() {
    static const bool ok = __builtin_cpu_supports("avx512f");
    return ok;
}
#endif

// ggml_custom_op_t
static void ds41_engram_gate_fused_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const ggml_tensor * h    = dst->src[0];
    const ggml_tensor * kv   = dst->src[1];
    const ggml_tensor * qw   = dst->src[2];
    const ggml_tensor * kw   = dst->src[3];
    const ggml_tensor * mask = dst->src[4];

    const int64_t n  = h->ne[0];
    const int64_t hc = h->ne[1];
    const int64_t nt = h->ne[2];

    float eps;
    {
        const uint32_t bits = (uint32_t) (uintptr_t) userdata;
        memcpy(&eps, &bits, sizeof(eps));
    }
    const float inv_sqrt_n = 1.0f/sqrtf((float) n);

    const int64_t nr  = hc*nt;
    const int64_t ir0 = (nr*ith)/nth;
    const int64_t ir1 = (nr*(ith + 1))/nth;

#if defined(DS41_ENGRAM_GATE_X86)
    const bool use_avx512 = ds41_engram_gate_has_avx512();
#endif

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t t = ir / hc;
        const int64_t s = ir - t*hc;

        const float * hr  = (const float *) ((const char *) h->data  + s*h->nb[1] + t*h->nb[2]);
        const char  * kvt = (const char *) kv->data + t*kv->nb[1];
        const float * kr  = (const float *) kvt + s*n;
        const float * vr  = (const float *) kvt + hc*n;
        const float * qr  = (const float *) qw->data + s*n;
        const float * kwr = (const float *) kw->data + s*n;
        const float   m   = *(const float *) ((const char *) mask->data + t*mask->nb[2]);
        float       * yr  = (float *) ((char *) dst->data + s*dst->nb[1] + t*dst->nb[2]);

#if defined(DS41_ENGRAM_GATE_X86)
        if (use_avx512) {
            ds41_engram_gate_row_avx512(hr, kr, vr, qr, kwr, yr, n, eps, inv_sqrt_n, m);
            continue;
        }
#endif
        ds41_engram_gate_row_scalar(hr, kr, vr, qr, kwr, yr, n, eps, inv_sqrt_n, m);
    }
}

// Builds the fused node, or returns nullptr when the inputs are not in the supported layout
// (caller then keeps the baseline chain).
static inline ggml_tensor * ds41_engram_gate_fused_build(
        ggml_context * ctx, ggml_tensor * h, ggml_tensor * kv, ggml_tensor * qw, ggml_tensor * kw,
        ggml_tensor * gate_mask, float eps) {
    const int64_t n  = h->ne[0];
    const int64_t hc = h->ne[1];
    const int64_t nt = h->ne[2];
    const bool ok =
        h->type == GGML_TYPE_F32 && h->nb[0] == sizeof(float) && h->ne[3] == 1 &&
        kv->type == GGML_TYPE_F32 && kv->nb[0] == sizeof(float) && kv->ne[0] == n*(hc + 1) && kv->ne[1] == nt &&
        qw->type == GGML_TYPE_F32 && ggml_is_contiguous(qw) && qw->ne[0] == n && qw->ne[1] == hc &&
        kw->type == GGML_TYPE_F32 && ggml_is_contiguous(kw) && kw->ne[0] == n && kw->ne[1] == hc &&
        gate_mask->type == GGML_TYPE_F32 && gate_mask->ne[0] == 1 && gate_mask->ne[1] == 1 && gate_mask->ne[2] == nt;
    if (!ok) {
        return nullptr;
    }
    uint32_t bits;
    memcpy(&bits, &eps, sizeof(bits));
    ggml_tensor * args[5] = { h, kv, qw, kw, gate_mask };
    const int64_t nr = hc*nt;
    return ggml_custom_4d(ctx, GGML_TYPE_F32, n, hc, nt, 1, args, 5, ds41_engram_gate_fused_op,
            nr < 0x7fffffff ? (int) nr : GGML_N_TASKS_MAX, (void *) (uintptr_t) bits);
}

#if !defined(__clang__) && defined(__GNUC__)
#pragma GCC pop_options
#endif
