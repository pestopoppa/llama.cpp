//
// Copyright (C) 2024-2025 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

// AKX-ALL-LB4.9 test-only route witness: tests/test-iqk-fa-sinks.cpp checks each case took the merge it targets.
#ifdef LB49_TEST_ROUTE_COUNTERS
#include <atomic>
static std::atomic<unsigned long long> g_lb49_routes[4];
extern "C" unsigned long long lb49_route_count(int z) { return g_lb49_routes[z].load(); }
#define LB49_ROUTE(z) do { if (ith == 0) g_lb49_routes[z].fetch_add(1); } while (0)
#else
#define LB49_ROUTE(z) do {} while (0)
#endif

#include "iqk_config.h"
#include "iqk_mul_mat.h"
#include "iqk_flash_impl.h"
#include "iqk_flash_attn.h"
#include "ggml.h"

#include <atomic>
#include <cstdlib>

// IQK-FA-MULTI-STREAM: process-wide switch, default ON; GGML_IQK_FA_MULTI_STREAM=0 disables both the
// ops.cpp mask->ne[3] == q->ne[3] lift and the per-slice decode path below (exact A/B and rollback).
static std::atomic<int> g_iqk_fa_ms_override{-1};
static std::atomic<unsigned long long> g_iqk_fa_ms_n_calls{0};

extern "C" void iqk_fa_set_multi_stream(int on) {
    g_iqk_fa_ms_override.store(on < 0 ? -1 : (on ? 1 : 0), std::memory_order_relaxed);
}

extern "C" bool iqk_fa_multi_stream_enabled(void) {
    const int ov = g_iqk_fa_ms_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    static const bool env_default = []() {
        const char * e = getenv("GGML_IQK_FA_MULTI_STREAM");
        return e == nullptr || *e == '\0' || atoi(e) != 0;
    }();
    return env_default;
}

extern "C" unsigned long long iqk_fa_multi_stream_n_calls(void) {
    return g_iqk_fa_ms_n_calls.load(std::memory_order_relaxed);
}

#if defined IQK_IMPLEMENT && defined GGML_IQK_FLASH_ATTENTION

#include <algorithm>
#include <cstdio>
#include <vector>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <unordered_set>
#include <atomic>
#include <cstdlib>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace {
inline bool iqk_fa_pp_opt_enabled() {
    const char * e = std::getenv("GGML_IQK_FA_PP_OPT");
    return e == nullptr || std::atoi(e) != 0;
}

inline uint32_t simple_gcd(uint32_t a, uint32_t b) {
    while (a != b) {
        if (a > b) a -= b;
        else b -= a;
    }
    return a;
}
inline void accumulate_qkv(int Dv, float& M, float& S, float Mj, float Sj, float * Racc, const float * R) {
    if (Mj == -INFINITY) return;
    if (Mj > M) {
        if (M == -INFINITY) {
            std::memcpy(Racc, R, Dv*sizeof(float));
            S = Sj;
        } else {
            float c = exp(M - Mj);
            S = c*S + Sj;
            for (int i = 0; i < Dv; ++i) Racc[i] = c*Racc[i] + R[i];
        }
        M = Mj;
    } else {
        float c = exp(Mj - M);
        S += c*Sj;
        for (int i = 0; i < Dv; ++i) Racc[i] += c*R[i];
    }
}
}

// OPT-38: env-gated GGML_IQK_FA_BALANCED_SPLIT=1 (default OFF). Decode GQA split-KV (P3) partitions the
// flattened nek2 x ceil(nek1/32) block space into nth contiguous ranges (floor(t*B/nth)), so every thread
// gets floor or ceil of B/nth 32-row blocks, cut at head boundaries. The partials ("pieces") are numbered
// in kv order, slot = t + h - ov(h) (ov(h) = head starts 1..h that coincide with a thread start): exactly
// 0..P-1 with P <= min(B, nth + nek2 - 1), inside the existing sizer's min(nek2*ceil(nek1/32), 4*nth + nek2).
static bool iqk_fa_balanced_split_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_IQK_FA_BALANCED_SPLIT");
        v = (e == nullptr || strcmp(e, "0") != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

// OPT-235: env-gated GGML_IQK_FA_MLA_MERGE_AVX512=1 (default OFF). MLA (nek2 == 1) decode split-KV:
// (a) the post-barrier merge of the nth partials is sharded over (head, 16-col chunk) tiles instead of
// heads (rk2=128 over 48T left a 3-vs-2 head straggler), with one global max per head, one expf weight
// per live shard (M == -inf / S == 0 shards skipped) and a single AVX-512 FMA pass (scalar fallback);
// (b) the split-KV gate drops from >= 4 to >= 2 KV blocks per thread (kv 4096..6143 at 48T).
// The partial slot count stays nth. Slots get kMlaMergeSlotPad extra bytes (sized for in
// iqk_fa_work_buffer_size under the same flag): (512+16)*128*4 is a multiple of 4 KiB, so the 48 partials
// a merge tile reads at the same offset alias to the same cache sets (1.7x slower merge, synthetic).
static constexpr size_t kMlaMergeSlotPad = 64;
static bool iqk_fa_mla_merge_avx512_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_IQK_FA_MLA_MERGE_AVX512");
        v = (e == nullptr || strcmp(e, "0") != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

namespace {
// Partial layout per shard (size_thread bytes): R[rk2][Dv], M[rk2], S[rk2]; R is unnormalized.
// Fills the live shards of head j with w = exp(M_s - Mt), Mt = max(max_s M_s, sink); returns false
// when every shard is fully masked (the caller then writes zeros, as the head-strided merge does).
inline bool mla_merge_weights(const char * rb, size_t size_thread, int Dv, int rk2, int nth, int j,
                              const float * sinks, int * act, float * w, int & nact, float & norm) {
    float Mmax = -INFINITY;
    for (int s = 0; s < nth; ++s) {
        const float * Ms = (const float *)(rb + s*size_thread) + Dv*rk2;
        if (Ms[j] > Mmax) Mmax = Ms[j];
    }
    nact = 0;
    if (Mmax == -INFINITY) return false;
    float Mt = Mmax;
    if (sinks && sinks[j] > Mt) Mt = sinks[j];
    float S = 0;
    for (int s = 0; s < nth; ++s) {
        const float * Ms = (const float *)(rb + s*size_thread) + Dv*rk2;
        float Sj = Ms[rk2 + j];
        if (Ms[j] == -INFINITY || Sj == 0) continue;
        float ws = expf(Ms[j] - Mt);
        if (ws == 0) continue;
        act[nact] = s; w[nact] = ws; ++nact;
        S += ws*Sj;
    }
    if (sinks) S += expf(sinks[j] - Mt);
    norm = S > 0 ? 1/S : 1;
    return true;
}
// out[c0..c1) = norm * sum_a w[a] * R_{act[a]}[j][c0..c1)
inline void mla_merge_cols(const char * rb, size_t size_thread, int Dv, int j, const int * act, const float * w,
                           int nact, float norm, int c0, int c1, float * out) {
    int c = c0;
#if defined(__AVX512F__)
    const __m512 vn = _mm512_set1_ps(norm);
    for (; c + 64 <= c1; c += 64) {
        // two shard-parity accumulator sets: 8 independent FMA chains over the nact shards
        __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
        int a = 0;
        for (; a + 1 < nact; a += 2) {
            const float * R = (const float *)(rb + act[a+0]*size_thread) + j*Dv + c;
            const float * Q = (const float *)(rb + act[a+1]*size_thread) + j*Dv + c;
            __m512 vw = _mm512_set1_ps(w[a+0]);
            __m512 vu = _mm512_set1_ps(w[a+1]);
            a0 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(R +  0), a0);
            a1 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(R + 16), a1);
            a2 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(R + 32), a2);
            a3 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(R + 48), a3);
            b0 = _mm512_fmadd_ps(vu, _mm512_loadu_ps(Q +  0), b0);
            b1 = _mm512_fmadd_ps(vu, _mm512_loadu_ps(Q + 16), b1);
            b2 = _mm512_fmadd_ps(vu, _mm512_loadu_ps(Q + 32), b2);
            b3 = _mm512_fmadd_ps(vu, _mm512_loadu_ps(Q + 48), b3);
        }
        if (a < nact) {
            const float * R = (const float *)(rb + act[a]*size_thread) + j*Dv + c;
            __m512 vw = _mm512_set1_ps(w[a]);
            a0 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(R +  0), a0);
            a1 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(R + 16), a1);
            a2 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(R + 32), a2);
            a3 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(R + 48), a3);
        }
        a0 = _mm512_add_ps(a0, b0); a1 = _mm512_add_ps(a1, b1);
        a2 = _mm512_add_ps(a2, b2); a3 = _mm512_add_ps(a3, b3);
        _mm512_storeu_ps(out + c +  0, _mm512_mul_ps(a0, vn));
        _mm512_storeu_ps(out + c + 16, _mm512_mul_ps(a1, vn));
        _mm512_storeu_ps(out + c + 32, _mm512_mul_ps(a2, vn));
        _mm512_storeu_ps(out + c + 48, _mm512_mul_ps(a3, vn));
    }
    for (; c < c1; c += 16) {
        const __mmask16 m = c + 16 <= c1 ? (__mmask16)0xffff : (__mmask16)((1u << (c1 - c)) - 1);
        __m512 a0 = _mm512_setzero_ps();
        for (int a = 0; a < nact; ++a) {
            const float * R = (const float *)(rb + act[a]*size_thread) + j*Dv + c;
            a0 = _mm512_fmadd_ps(_mm512_set1_ps(w[a]), _mm512_maskz_loadu_ps(m, R), a0);
        }
        _mm512_mask_storeu_ps(out + c, m, _mm512_mul_ps(a0, vn));
    }
#else
    for (int i = c; i < c1; ++i) out[i] = 0;
    for (int a = 0; a < nact; ++a) {
        const float * R = (const float *)(rb + act[a]*size_thread) + j*Dv;
        const float wa = w[a];
        for (int i = c; i < c1; ++i) out[i] += wa*R[i];
    }
    for (int i = c; i < c1; ++i) out[i] *= norm;
#endif
}
// Thread ith of nth merges a contiguous range of the rk2 x ceil(Dv/16) (head, 16-col) tiles.
inline void mla_merge_tiles(const char * rb, size_t size_thread, int Dv, int rk2, int nth, int ith,
                            const float * sinks, float * qkv, long nb1) {
    thread_local std::vector<int>   act;
    thread_local std::vector<float> w;
    if ((int)act.size() < nth) { act.resize(nth); w.resize(nth); }
    const int64_t nch = (Dv + 15)/16;
    const int64_t ntiles = nch*rk2;
    int64_t t  = ntiles*ith/nth;
    int64_t t1 = ntiles*(ith + 1)/nth;
    while (t < t1) {
        const int j = int(t/nch);
        const int64_t te = std::min<int64_t>(t1, (j + 1)*nch);
        const int c0 = int(t - j*nch)*16;
        const int c1 = std::min<int>(Dv, int(te - j*nch)*16);
        float * out = qkv + j*nb1/sizeof(float);
        int nact; float norm;
        if (!mla_merge_weights(rb, size_thread, Dv, rk2, nth, j, sinks, act.data(), w.data(), nact, norm)) {
            std::memset(out + c0, 0, (c1 - c0)*sizeof(float));
        } else {
            mla_merge_cols(rb, size_thread, Dv, j, act.data(), w.data(), nact, norm, c0, c1, out);
        }
        t = te;
    }
}
}

// OPT-236: env-gated GGML_IQK_FA_SHARED_Q_QUANT=1 (default OFF). MLA split-KV decode (P1, nek2 == 1,
// Q8_0 K): the rk2 Q rows are quantized once, ith-strided, into the work buffer after the nth partial
// slots, then a barrier, and every KV shard reads them (iqk_fa_preq) instead of re-converting all rk2 rows.
static bool iqk_fa_shared_q_quant_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_IQK_FA_SHARED_Q_QUANT");
        v = (e == nullptr || strcmp(e, "0") != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v == 1;
}
// Shared-Q region: 64-aligned, after nth P1 slots; the sizer reserves its bytes + 64 alignment slack.
static inline size_t iqk_fa_shared_q_bytes(int Dk, int rk2) {
    int row_size = iqk_fa_preq_row_size(Dk);
    return row_size > 0 ? size_t(row_size)*rk2 + 64 : 0;
}

// Pair early and late query chunks to balance causal prefill work (opt-in).
static bool iqk_fa_causal_pair_balance_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_IQK_FA_CAUSAL_PAIR_BALANCE");
        v = (e == nullptr || strcmp(e, "0") != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

// AKX-ALL-LB4.6: ik_llama #2442 (GQA, nek2 > 1) + #2710 (MLA/MQA, nek2 == 1) verbatim, i.e. ik master
// c12b5ac L50-L90 without the ik-only indexer pre-block. The old formula sized the split-KV partials
// from the untrimmed K->ne[1], while the kernel re-partitions on the nek1 the -inf range trim leaves
// (and P2/P3 can use more slots than nth): the graph plan reserved too little. Gate:
// tests/test-iqk-fa-worksize.cpp (consumer-vs-sizer enumeration over nth, n_kv and every trim).
size_t iqk_fa_work_buffer_size(const struct ggml_tensor * dst, int nth) {
    auto Q = dst->src[0];
    auto K = dst->src[1];
    auto V = dst->src[2];
    int rk2 = Q->ne[2]/K->ne[2];
    size_t size = 0;
    if (Q->ne[1] >= 8 && K->type == GGML_TYPE_Q8_0) {
        size = ggml_row_size(GGML_TYPE_Q8_0, K->ne[0]) * K->ne[1]*K->ne[2]*K->ne[3];
    }
    // IQK-FA-MULTI-STREAM: a small multi-row / multi-stream GQA batch runs as one neq1 = neq3 = 1 decode
    // per (iq1, iq3) slice on the same work_buffer (barrier between slices): reserve the single-row size.
    // Shape-only (not the runtime switch), so the plan never under-reserves if the switch flips.
    const bool decode_slices = Q->ne[1] <= 16 && Q->ne[1]*Q->ne[3] <= 32 && Q->ne[3] % K->ne[3] == 0;
    if (decode_slices && Q->ne[2]/K->ne[2] > 1 && nth >= 1 && K->ne[1] >= 32) {
        if (K->ne[2] > 1) {
            // Cover any nek1 that iqk_flash_attn_noalibi narrows to at run time.
            int nstep_k = K->ne[2]*((K->ne[1] + 31)/32);
            if (nstep_k > 4*nth + K->ne[2]) nstep_k = 4*nth + K->ne[2];
            size_t result_size = (V->ne[0] + 16)*Q->ne[2]/K->ne[2]*sizeof(float);
            size += nstep_k*result_size;
            return size;
        }
        // With nth >= rk2 the consumer can fall through to the chunked loop, which uses up to 4*nth slots.
        int nstep_k = nth;
        if (nth >= rk2) {
            nstep_k = (K->ne[1] + 31)/32;
            if (nstep_k > 4*nth) nstep_k = 4*nth;
            if (nstep_k < nth) nstep_k = nth;
        }
        size_t result_size = (V->ne[0] + 16)*rk2*sizeof(float);
        if (iqk_fa_mla_merge_avx512_enabled()) result_size += kMlaMergeSlotPad; // OPT-235 consumer pad
        size += nstep_k*result_size;
        // OPT-236: nstep_k >= nth slots, so the shared Q rows placed after nth slots stay inside.
        if (K->type == GGML_TYPE_Q8_0 && iqk_fa_shared_q_quant_enabled()) {
            size += iqk_fa_shared_q_bytes(int(K->ne[0]), rk2);
        }
        return size;
    }
    return size;
}

static inline const std::unordered_set<ggml_type> & supported_kv_types() {
    // AKX-ALL-LB4: GGML_TYPE_Q8_KV and GGML_TYPE_Q6_0 are ik_llama-only KV-cache types, absent from
    // mainline ggml.h (a mainline KV cache can never hold them), so they are dropped from the set.
    // The ops.cpp hook only routes f16/q8_0 (and bf16/bf16) K/V here anyway.
#ifdef GGML_IQK_FA_ALL_QUANTS
    static std::unordered_set<ggml_type> k_supported = {
        GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_IQ4_NL
    };
#else
    static std::unordered_set<ggml_type> k_supported = {
        GGML_TYPE_F16, GGML_TYPE_Q8_0,
    };
#endif
    return k_supported;
}

static inline bool are_kv_types_supported(ggml_type type_k, ggml_type type_v) {
    if (type_k == GGML_TYPE_BF16) {
        if (type_v != type_k) {
            return false;
        }
#ifdef __AVX512BF16__
        return true;
#else
        return false;
#endif
    }
    auto & supported = supported_kv_types();
    auto it_k = supported.find(type_k);
    auto it_v = supported.find(type_v);
    return it_k != supported.end() && it_v != supported.end();
}

// TODO: get the ggml_type enum here without polution
//
extern "C" IQK_API bool iqk_flash_attn_noalibi_ms(int type_q, int type_mask, float max_bias,
                            int neq3, int neq2, long nbq3, long nbq2,
                            int nek3, int nek2, long nbk3, long nbk2,
                            int nev3, int nev2, long nbv3, long nbv2,
                            int ne2,  int ne1,  long nb1,
                            int int_type_k_in,      // type of k
                            int int_type_v,         // type of v
                            int Dk,                 // K head size
                            int Dv,                 // V head size
                            int neq1,               // number of columns in q
                            int nek1,               // number of rows in k
                            int stride_q,           // distance between q columns in bytes
                            int stride_k,           // distance between k rows in bytes
                            int stride_v,           // distance between v rows in bytes
                            int stride_m,           // distance between mask rows (in bytes
                            const void  * q,        // q matrix.
                            const void  * k,        // k matrix. Assumed to be fp16, nq x nk elements
                            const void  * v,        // v matrix. Assumed to be fp16, nq x nk elements
                            const void  * mask,     // mask. If not null, assumed to be fp16. nq x nk elements
                            const void  * sinks,    // mask. If not null, assumed to be fp16. nq x nk elements
                            float         scale,    // scale applied before softmax
                            float         softcap,  // if > 0, a "soft-cap" operation is applied before softmax
                            float       * qkv,      // v*softmax(scale*(k*q))
                            [[maybe_unused]] void * work_buffer_in, [[maybe_unused]] barrier_t barrier, [[maybe_unused]] void * barrier_data,
                            int ith, int nth, int n_swa,
                            long mask_nb3) {        // IQK-FA-MULTI-STREAM: bytes between mask streams, 0 = broadcast

    if (type_q != 0 || type_mask != 1 || max_bias > 0) return false;

    // AKX-ALL-LB4 iqk port: ik_llama prints the supported list and GGML_ABORTs here. In this tree the
    // caller (ops.cpp FLASH_ATTN_EXT hook) pre-filters K/V types, and an unsupported pair must fall
    // back to the ggml CPU kernel, never abort. The check depends only on the types, so every thread
    // returns false together and no barrier is needed.
    if (auto type_k = ggml_type(int_type_k_in), type_v = ggml_type(int_type_v); !are_kv_types_supported(type_k, type_v)) {
        return false;
    }

    if (n_swa > 0 && mask) {
        constexpr int kMinBatch = 256;
        int ntokens = std::max(kMinBatch, neq1);
        int nblock  = (ntokens + n_swa + kMinBatch - 1)/kMinBatch;
        int first   = nek1 - nblock*kMinBatch;
        if (first > 0) {
            k = (const char *)k + int64_t(first)*stride_k;
            v = (const char *)v + int64_t(first)*stride_v;
            mask = (const uint16_t *)mask + first;
            nek1 -= first;
        }
    }

    int rk2 = neq2/nek2;
    int rv2 = neq2/nev2;
    int rk3 = neq3/nek3;
    int rv3 = neq3/nev3;

    // IQK-FA-MULTI-STREAM: a small multi-row (unified KV, neq1 = n_parallel) or multi-stream (split KV,
    // neq3 = n_stream) GQA decode batch fell through to the generic per-head path below: no -inf range
    // trim, no split-KV threading, no K/V reuse across the rk2 heads of a KV head. Run it instead as one
    // neq1 = neq3 = 1 decode per (iq1, iq3) slice, each with its own q row, K/V stream, mask row and dst
    // rows, so every slice gets the trim (on its own mask row), the GQA merge paths and all nth threads.
    // The slice paths write their split-KV partials to work_buffer from offset 0 and read them back after
    // their internal barrier, so slice s+1 must not start writing before every thread has finished the
    // merge of slice s: barrier between slices. Workspace = the single-row size (iqk_fa_work_buffer_size).
    // Every condition is shape-only (or the process-wide switch), so all threads take the same branch.
    // Large prefill (neq1 > 16) keeps the existing path.
    if (mask && (neq1 > 1 || neq3 > 1) && neq1 <= 16 && neq1*neq3 <= 32 && rk2 > 1 &&
        (nek2 == 1 || rk2 == rv2) && neq3 % nek3 == 0 && neq3 % nev3 == 0 && iqk_fa_multi_stream_enabled()) {
        if (ith == 0) g_iqk_fa_ms_n_calls.fetch_add(1, std::memory_order_relaxed);
        int islice = 0;
        for (int iq3 = 0; iq3 < neq3; ++iq3) {
            for (int iq1 = 0; iq1 < neq1; ++iq1) {
                if (islice++ > 0) barrier(barrier_data);
                auto q_s = (const char *)q    + int64_t(iq3)*nbq3 + int64_t(iq1)*stride_q;
                auto k_s = (const char *)k    + int64_t(iq3/rk3)*nbk3;
                auto v_s = (const char *)v    + int64_t(iq3/rv3)*nbv3;
                auto m_s = (const char *)mask + int64_t(iq3)*mask_nb3 + int64_t(iq1)*stride_m;
                // dst is [Dv, ne1 = heads, ne2 = rows, ne3]: row (iq1, iq2, iq3) at (iq3*ne2*ne1 + iq1*ne1 + iq2)*nb1
                auto d_s = (float *)((char *)qkv + (int64_t(iq3)*ne2*ne1 + int64_t(iq1)*ne1)*nb1);
                if (!iqk_flash_attn_noalibi_ms(type_q, type_mask, max_bias,
                            1, neq2, nbq3, nbq2, 1, nek2, nbk3, nbk2, 1, nev2, nbv3, nbv2,
                            ne2, ne1, nb1, int_type_k_in, int_type_v, Dk, Dv,
                            1, nek1, stride_q, stride_k, stride_v, stride_m,
                            q_s, k_s, v_s, m_s, sinks, scale, softcap, d_s,
                            work_buffer_in, barrier, barrier_data, ith, nth, /*n_swa =*/ 0, /*mask_nb3 =*/ 0)) return false;
            }
        }
        return true;
    }

    int first_k = 0, last_k = nek1;
    if (neq3 == 1 && rk2 > 1 && neq1 == 1 && nek1 > 256 && mask) {
        // This is a quick hack for SWA models.
        // Given that the mask is the same for all layers, ideally we should determine the
        // cache bounds once, and reuse for the whole graph. But even with this simple hack
        // we get non-negligible performance gains for SWA models and long context.
        // AKX-ALL-LB4: the mask is additive, so a cell is masked only when it is -inf (fp16 0xfc00);
        // ik_llama trimmed every cell != +0.0, dropping visible cells of a non-binary mask
        constexpr uint16_t kMaskNegInf = 0xfc00;
        auto umask = (const uint16_t *)mask;
        for (; first_k < last_k; ++first_k) {
            if (umask[first_k] != kMaskNegInf) break;
        }
        for (; last_k > first_k; --last_k) {
            if (umask[last_k-1] != kMaskNegInf) break;
        }
        int non = 32*((last_k - first_k + 31)/32);
        first_k = std::max(0, last_k - non);
        last_k = std::min(first_k + non, nek1);
        //printf("nek1 = %d, first = %d, last = %d\n", nek1, first, last);
        if (last_k - first_k <= 3*nek1/4 && (last_k - first_k)%32 == 0) {
            //printf("Reducing from %d to %d\n", nek1, last_k - first_k);
            k = (const void *)((const char *)k + first_k*stride_k);
            v = (const void *)((const char *)v + first_k*stride_v);
            mask = (const void *)((const uint16_t *)mask + first_k);
            nek1 = last_k - first_k;
        }
    }

    int int_type_k = int_type_k_in;
    auto work_buffer = work_buffer_in;
    if (neq1 >= 8) {
        uint64_t row_size = 0;
        work_buffer = iqk_repack_k(int_type_k, Dk, nek1, nek2, nek3, stride_k, nbk2, nbk3, k, work_buffer_in, ith, nth, int_type_k, row_size);
        if (int_type_k != int_type_k_in) {
            stride_k = row_size;
            nbk2 = stride_k*nek1;
            nbk3 = nbk2*nek2;
            k = work_buffer_in;
            barrier(barrier_data);
        }
    }
    //uint64_t row_size = 0;
    //auto work_buffer = iqk_repack_k(int_type_k, Dk, nek1, nek2, nek3, stride_k, nbk2, nbk3, k, work_buffer_in, ith, nth, int_type_k, row_size);
    //if (int_type_k != int_type_k_in) {
    //    stride_k = row_size;
    //    nbk2 = stride_k*nek1;
    //    nbk3 = nbk2*nek2;
    //    k = work_buffer_in;
    //    barrier(barrier_data);
    //}

    // Getting confused all the time about where to load data from and store the results to
    // (especially when combining the results from the threads).
    // So, for now, making it work just for MLA (nek2 = 1).
    // I think it would also speed up things for GQA, but I'm leaving this for another day.
    if (neq3 == 1 && rk2 > 1 && neq1 == 1 && nth >= 1 && nek1/32 > 1 && nek2 == 1) {
        int nstep_k = nek1/32;
        const bool mla_merge = iqk_fa_mla_merge_avx512_enabled();
        if (nstep_k >= (mla_merge ? 2 : 4)*nth) {
            LB49_ROUTE(0);
            int nstep_k_per_thread = (nstep_k + nth - 1)/nth;
            int ith_mid = nth;
            int nstep_k_this_thread = nstep_k_per_thread;
            if (nstep_k_per_thread*nth > nstep_k) {
                ith_mid = nstep_k - nth*(nstep_k_per_thread - 1);
                if (ith >= ith_mid) --nstep_k_this_thread;
            }
            //if (ith == 0) fprintf(stderr, "nstep_k = %d, nstep_k_per_thread = %d, ith_mid = %d\n", nstep_k, nstep_k_per_thread, ith_mid);
            nstep_k_per_thread *= 32;
            nstep_k_this_thread *= 32;

            auto kv_offset = ith <= ith_mid ? ith*nstep_k_per_thread
                                           : ith_mid*nstep_k_per_thread + (ith - ith_mid)*nstep_k_this_thread;
            auto kth = (const char *)k + kv_offset*stride_k;
            auto vth = (const char *)v + kv_offset*stride_v;
            auto qth = (const char *)q;
            auto mth = mask ? (const char *)mask + kv_offset*sizeof(uint16_t) : nullptr; // we don't have ggml_half available here

            auto work = (char *)work_buffer;
            auto size_thread = (Dv + 16)*rk2*sizeof(float);
            if (mla_merge) size_thread += kMlaMergeSlotPad;
            auto result_buffer = work;
            auto work_this_thread = (float *)(result_buffer + ith*size_thread);
            // OPT-236: nbq2 is the Q row stride here (the rows are the rk2 heads); every thread takes the
            // same decision (it depends only on shapes, types and the cached env), so the barrier is uniform.
            const bool shared_q = int_type_k == int(GGML_TYPE_Q8_0) && iqk_fa_shared_q_quant_enabled() &&
                                  iqk_fa_shared_q_bytes(Dk, rk2) > 0 && nbq2 % sizeof(float) == 0;
            if (shared_q) {
                auto q8 = (char *)(((uintptr_t)(result_buffer + nth*size_thread) + 63) & ~uintptr_t(63));
                const int stride_qf = int(nbq2/sizeof(float));
                const int per = (rk2 + nth - 1)/nth;
                const int i0  = std::min(rk2, ith*per), i1 = std::min(rk2, i0 + per);
                iqk_fa_preq_convert(Dk, i0, i1, stride_qf, (const float *)qth, q8);
                barrier(barrier_data);
                iqk_fa_preq = { (const float *)qth, q8, rk2, stride_qf, iqk_fa_preq_row_size(Dk) };
            }
            const bool ok = iqk_flash_attn_impl(int_type_k, int_type_v,
                     Dk, Dv, rk2, nstep_k_this_thread, nbq2, stride_k, stride_v, 0, Dv, //Dk*sizeof(uint16_t), Dv,
                     (const float *)qth, (const void *)kth, (const void *)vth, (const void *)mth, nullptr, 0,
                     scale, softcap,
                     work_this_thread, work_this_thread + (Dv+0)*rk2, work_this_thread + (Dv+1)*rk2);
            iqk_fa_preq = {};
            if (!ok) return false;

            barrier(barrier_data);

            if (mla_merge) {
                mla_merge_tiles(result_buffer, size_thread, Dv, rk2, nth, ith, (const float *)sinks, qkv, nb1);
                return true;
            }

            for (int j = ith; j < rk2; j += nth) {
                auto Racc = qkv + j*nb1/sizeof(float);
                float M = -INFINITY, S = 0;
                for (int jth = 0; jth < nth; ++jth) {
                    auto R = (const float *)(result_buffer + jth*size_thread);
                    auto Mj = R + Dv*rk2;
                    auto Sj = Mj + rk2;
                    R += j*Dv;
                    accumulate_qkv(Dv, M, S, Mj[j], Sj[j], Racc, R);
                }
                // AKX-ALL-LB4.7: every partial was fully masked, accumulate_qkv never wrote Racc: zeros
                if (M == -INFINITY) {
                    std::memset(Racc, 0, Dv*sizeof(float));
                    continue;
                }
                // AKX-ALL-LB4.9: fold this head's sink into the nek2 == 1 merge; same block as the GQA merge.
                if (sinks) {
                    float s = ((const float *)sinks)[j];
                    if (s > M) {
                        float m = expf(M - s);
                        for (int i = 0; i < Dv; ++i) Racc[i] *= m;
                        S = S*m + 1;
                    } else {
                        S += expf(s - M);
                    }
                }
                float norm = S > 0 ? 1/S : 1;
                for (int i = 0; i < Dv; ++i) Racc[i] *= norm;
            }
            return true;
        }
        int gcd_k   = simple_gcd(nstep_k, nth);
        if (gcd_k >= 1) {
            int nth_k = nth/gcd_k;
            int ith_k = ith%gcd_k;
            int ith_q = ith/gcd_k;
            int nq_per_thread = (rk2 + nth_k - 1)/nth_k;
            if (nq_per_thread > 1) {
                LB49_ROUTE(1);
                int ith_mid = nth_k;
                int nq_this_thread = nq_per_thread;
                if (nq_per_thread*nth_k > rk2) {
                    ith_mid = rk2 - nth_k*(nq_per_thread - 1);
                    if (ith_q >= ith_mid) --nq_this_thread;
                }
                int j_mid = ith_mid*nq_per_thread;
                auto work = (char *)work_buffer;
                auto size_thread = (Dv + 16)*nq_per_thread*sizeof(float);
                auto result_buffer = work;

                auto kth = (const char *)k + ith_k*(nek1/gcd_k)*stride_k;
                auto vth = (const char *)v + ith_k*(nek1/gcd_k)*stride_v;
                auto q_offset = ith_q < ith_mid ? ith_q*nq_per_thread*nbq2 : (ith_mid*nq_per_thread + (ith_q - ith_mid)*nq_this_thread)*nbq2;
                auto qth = (const char *)q + q_offset;
                auto mth = mask ? (const char *)mask + ith_k*(nek1/gcd_k)*sizeof(uint16_t) : nullptr; // we don't have ggml_half available here

                // Each thread will produce a result of size Dv*nq_this_thread*sizeof(float)
                // In addition, we need M, S for the nq_this_thread rows the thread is processing
                // => (Dv + 2)*nq_per_thread*sizeof(float). We use (Dv + 16) instead to make sure threads are not
                // writing onto the same cache line.
                auto work_this_thread = (float *)(result_buffer + ith*size_thread);
                if (!iqk_flash_attn_impl(int_type_k, int_type_v,
                            Dk, Dv, nq_this_thread, nek1/gcd_k, nbq2, stride_k, stride_v, 0, Dv, //Dk*sizeof(uint16_t), Dv,
                            (const float *)qth, (const void *)kth, (const void *)vth, (const void *)mth, nullptr, 0,
                            scale, softcap,
                            work_this_thread, work_this_thread + (Dv+0)*nq_this_thread, work_this_thread + (Dv+1)*nq_this_thread)) return false;

                barrier(barrier_data);

                // There are nek1/gcd_k contributions for each j that we need to sum up
                // Thread i computed k/v (i%gcd_k)*(nek1/gcd_k) for j (i/gcd_k)*(rk2/nth_k)...((i/gcd_k)+1)*(rk2/nth_k) and results at offset i*size_thread

                // TODO: simdify this
                // TODO: if nth > rk2, have threads process portions of the rows instead of entire rows as it is now
                for (int j = ith; j < rk2; j += nth) {
                    auto Racc = qkv + j*nb1/sizeof(float);
                    float M = -INFINITY, S = 0;
                    int jth_first, jj, nq_this_j;
                    if (j < j_mid) {
                        jth_first = j/nq_per_thread;
                        jj = j%nq_per_thread;
                        nq_this_j = nq_per_thread;
                    } else {
                        jth_first = ith_mid + (j - j_mid)/(nq_per_thread-1);
                        jj = (j - j_mid)%(nq_per_thread-1);
                        nq_this_j = nq_per_thread - 1;
                    }
                    jth_first *= gcd_k;
                    for (int jth = jth_first; jth < jth_first + gcd_k; ++jth) {
                        auto R = (const float *)(result_buffer + jth*size_thread);
                        auto Mj = R + Dv*nq_this_j;
                        auto Sj = Mj + nq_this_j;
                        R += jj*Dv;
                        accumulate_qkv(Dv, M, S, Mj[jj], Sj[jj], Racc, R);
                    }
                    // AKX-ALL-LB4.7: every partial was fully masked, accumulate_qkv never wrote Racc: zeros
                    if (M == -INFINITY) {
                        std::memset(Racc, 0, Dv*sizeof(float));
                        continue;
                    }
                    // AKX-ALL-LB4.9: fold this head's sink into the nek2 == 1 merge; same block as the GQA merge.
                    if (sinks) {
                        float s = ((const float *)sinks)[j];
                        if (s > M) {
                            float m = expf(M - s);
                            for (int i = 0; i < Dv; ++i) Racc[i] *= m;
                            S = S*m + 1;
                        } else {
                            S += expf(s - M);
                        }
                    }
                    float norm = S > 0 ? 1/S : 1;
                    for (int i = 0; i < Dv; ++i) Racc[i] *= norm;
                }
                return true;
            }
        }
    }

    if (neq3 == 1 && rk2 > 1 && rk2 == rv2 && neq1 == 1 && nth >= 1 && nek2*nek1 >= 32*nth) {
        LB49_ROUTE(2);
        auto result_size = (Dv + 16)*rk2*sizeof(float);
        if (iqk_fa_balanced_split_enabled()) {
            // B >= nth here (nek2*nek1 >= 32*nth), so every thread owns >= 1 block and hits the barrier once.
            const int     nb = (nek1 + 31)/32;
            const int64_t B  = int64_t(nek2)*nb;
            auto tstart = [B, nth](int64_t t) { return t*B/nth; };
            auto owner  = [B, nth](int64_t b) { return int(((b + 1)*nth - 1)/B); };
            auto ov     = [&](int h) {
                int c = 0;
                for (int hh = 1; hh <= h; ++hh) {
                    const int64_t H = int64_t(hh)*nb;
                    if (tstart(owner(H)) == H) ++c;
                }
                return c;
            };
            const int64_t b1 = tstart(ith + 1);
            for (int64_t b = tstart(ith); b < b1; ) {
                const int     h  = int(b/nb);
                const int64_t be = std::min(b1, int64_t(h + 1)*nb);
                const int ik01    = int(32*(b - int64_t(h)*nb));
                const int this_nk = std::min(nek1, int(32*(be - int64_t(h)*nb))) - ik01;
                const int slot    = ith + h - ov(h);
                auto this_result = (float *)((char *)work_buffer + size_t(slot)*result_size);
                auto this_q = (const float *)((const char *)q + h*rk2*nbq2);
                auto this_k = (const char *)k + ik01*stride_k + h*nbk2;
                auto this_v = (const char *)v + ik01*stride_v + h*nbv2;
                auto this_m = mask ? (const char *)mask + ik01*sizeof(uint16_t) : nullptr;
                if (!iqk_flash_attn_impl(int_type_k, int_type_v,
                         Dk, Dv, rk2, this_nk, nbq2, stride_k, stride_v, 0, Dv,
                         this_q, (const void *)this_k, (const void *)this_v, (const void *)this_m, nullptr, 0,
                         scale, softcap, this_result, this_result + (Dv+0)*rk2, this_result + (Dv+1)*rk2)) return false;
                b = be;
            }

            barrier(barrier_data);

            for (int iq2 = ith; iq2 < neq2; iq2 += nth) {
                const int ik02 = iq2/rk2;
                const int il   = iq2 - ik02*rk2;
                const int t0   = owner(int64_t(ik02)*nb);
                const int t1   = owner(int64_t(ik02 + 1)*nb - 1);
                const int base = ik02 - ov(ik02);
                auto Racc = qkv + iq2*nb1/sizeof(float);
                float M = -INFINITY, S = 0;
                for (int t = t0; t <= t1; ++t) {
                    auto this_result = (const float *)((const char *)work_buffer + size_t(t + base)*result_size);
                    const float * R  = this_result + il*Dv;
                    const float * Mj = this_result + Dv*rk2;
                    const float * Sj = Mj + rk2;
                    accumulate_qkv(Dv, M, S, Mj[il], Sj[il], Racc, R);
                }
                if (M == -INFINITY) {
                    std::memset(Racc, 0, Dv*sizeof(float));
                    continue;
                }
                if (sinks) {
                    float s = ((const float *)sinks)[iq2];
                    if (s > M) {
                        float m = expf(M - s);
                        for (int i = 0; i < Dv; ++i) Racc[i] *= m;
                        S = S*m + 1;
                    } else {
                        S += expf(s - M);
                    }
                }
                float norm = S > 0 ? 1/S : 1;
                for (int i = 0; i < Dv; ++i) Racc[i] *= norm;
            }
            return true;
        }
        int gcd = simple_gcd(nek2, nth);
        int nth_k  = nth/gcd;
        int nek2_k = nek2/gcd;
        int nchunk = nek2_k*nek1/32;
        int npt = (nchunk + nth_k - 1)/nth_k;
        int nk;
        if (npt*nth_k == nchunk) {
            nk = 32 * (nek2*nek1/(32*nth));
        } else {
            //int nm = std::max(1, npt/8);
            int nm = 1;
            while (true) {
                if (nm*4 >= npt) break;
                nm *= 2;
            }
            nk = 32*nm;
        }
        //int nk = 32 * (nek2*nek1/(32*nth));
        int nkk = (nek1 + nk - 1)/nk;
        int nstep_k = nek2*nkk;
        //if (ith == 0) printf("rk2 = %d, nek1 = %d, nek2 = %d, nk = %d, nkk = %d, nstep_k = %d\n", (int)rk2, (int)nek1, (int)nek2, nk, nkk, nstep_k);
        for (int istep_k = ith; istep_k < nstep_k; istep_k += nth) {
            int ik02 = istep_k/nkk;
            int ik01 = nk*(istep_k - ik02*nkk);
            int this_nk = ik01 + nk <= nek1 ? nk : nek1 - ik01;
            if (this_nk <= 0) break;
            auto this_result = (float *)((char *)work_buffer + istep_k*result_size);
            auto this_q = (const float *)((const char *)q + ik02*rk2*nbq2);
            auto this_k = (const char *)k + ik01*stride_k + ik02*nbk2;
            auto this_v = (const char *)v + ik01*stride_v + ik02*nbv2;
            auto this_m = mask ? (const char *)mask + ik01*sizeof(uint16_t) : nullptr; // we don't have ggml_half available here
            if (!iqk_flash_attn_impl(int_type_k, int_type_v,
                     Dk, Dv, rk2, this_nk, nbq2, stride_k, stride_v, 0, Dv,
                     this_q, (const void *)this_k, (const void *)this_v, (const void *)this_m, nullptr, 0,
                     scale, softcap, this_result, this_result + (Dv+0)*rk2, this_result + (Dv+1)*rk2)) return false;
        }

        barrier(barrier_data);

        // We have nkk results for each head
        for (int iq2 = ith; iq2 < neq2; iq2 += nth) {
            // ik02*rk2 + il = iq2 (il = 0...rk2-1) => ik02 = iq2/rk2, il = iq2%rk2;
            int ik02 = iq2/rk2;
            int il = iq2 - ik02*rk2;
            auto Racc = qkv + iq2*nb1/sizeof(float);
            //std::memset(Racc, 0, Dv*sizeof(float));
            float M = -INFINITY, S = 0;
            for (int ikk = 0; ikk < nkk; ++ikk) {
                int istep_k = ik02*nkk + ikk;
                auto this_result = (float *)((char *)work_buffer + istep_k*result_size);
                const float * R  = this_result + il*Dv;
                const float * Mj = this_result + Dv*rk2;
                const float * Sj = Mj + rk2;
                accumulate_qkv(Dv, M, S, Mj[il], Sj[il], Racc, R);
            }
            // AKX-ALL-LB4.7: every partial was fully masked, accumulate_qkv never wrote Racc, so it still
            // held whatever dst held before (the sinks branch below would only scale it by 0, and NaN*0
            // stays NaN). Mainline FA writes zeros for a fully-masked row, with or without sinks (a sink
            // only adds to the denominator), as the unsplit path does since dd756036a.
            if (M == -INFINITY) {
                std::memset(Racc, 0, Dv*sizeof(float));
                continue;
            }
            if (sinks) {
                float s = ((const float *)sinks)[iq2];
                if (s > M) {
                    float m = expf(M - s);
                    for (int i = 0; i < Dv; ++i) Racc[i] *= m;
                    S = S*m + 1;
                } else {
                    S += expf(s - M);
                }
            }
            float norm = S > 0 ? 1/S : 1;
            for (int i = 0; i < Dv; ++i) Racc[i] *= norm;
        }
        return true;
    }

    if (Dk == 512 && Dv == 512 && neq1 >= 32 && neq1 % 32 == 0 &&
        nek1 >= 512 && int_type_k_in == GGML_TYPE_Q8_0 && int_type_v == GGML_TYPE_Q8_0 &&
        mask && (neq2*neq3) % nth != 0 && iqk_fa_pp_opt_enabled()) {
        constexpr int tile_q = 32;
        const int ntiles = neq1/tile_q;
        const int64_t nheads = int64_t(neq2)*neq3;
        // Rotate early/late tile pairs across heads, retaining KV locality and each row's reduction.
        for (int64_t task = ith; task < nheads*ntiles; task += nth) {
            const int64_t head = task/ntiles;
            const int tile = (task % ntiles + head) % ntiles;
            const int iq1 = tile_q*(tile % 2 == 0 ? tile/2 : ntiles - 1 - tile/2);
            const int64_t iq2 = head % neq2;
            const int64_t iq3 = head/neq2;
            if (!iqk_flash_attn_impl(int_type_k, int_type_v,
                    Dk, Dv, tile_q, nek1, stride_q, stride_k, stride_v, stride_m, ne1*nb1/sizeof(float),
                    (const float *)((const char *)q + iq2*nbq2 + iq3*nbq3 + int64_t(iq1)*stride_q),
                    (const char *)k + iq2/rk2*nbk2 + iq3/rk3*nbk3,
                    (const char *)v + iq2/rv2*nbv2 + iq3/rv3*nbv3,
                    (const char *)mask + iq3*mask_nb3 + int64_t(iq1)*stride_m,
                    sinks ? (const float *)sinks + iq2 : nullptr, 1, scale, softcap,
                    (float *)((char *)qkv + (iq3*ne2*ne1 + iq2 + iq1*ne1)*nb1), nullptr, nullptr)) return false;
        }
        return true;
    }

    // I keep changing my mind what is the best strategy to split the threads when processing
    // multiple heads. This is my current thinking, the commented out code below was the previous.
    int ntg = nth/simple_gcd(neq2*neq3, nth);
    int neq1g = (neq1 + ntg - 1)/ntg;
    //int64_t work_per_slice = D*nek1*neq1;
    //int ntg = 1;
    //
    // When neq1 is large, it is better to have more than one thread process one (iq2,iq3) matrix
    // But we also want each thread to process the same amount of rows, so neq1 must be a multiple of
    // the number of threads processing the (iq2, iq3) matrix.
    //
    //if (neq1 >= 8*nth) {
    //    if      (nth%8 == 0 && neq1%8 == 0 && work_per_slice >= (1 << 23)) ntg = 8;
    //    else if (nth%4 == 0 && neq1%4 == 0 && work_per_slice >= (1 << 21)) ntg = 4;
    //    else if (nth%2 == 0 && neq1%2 == 0 && work_per_slice >= (1 << 19)) ntg = 2;
    //}
    LB49_ROUTE(3);
    const bool pair_balance = mask != nullptr && ntg > 1 && neq1 >= 2*ntg && iqk_fa_causal_pair_balance_enabled();
    int counter = 0;
    for (int64_t iq3 = 0; iq3 < neq3; iq3++) {
        for (int64_t iq2 = 0; iq2 < neq2; iq2++) {
            auto sinksf = sinks ? (const float *)sinks + iq2 : nullptr;
            if (counter++ % (nth/ntg) == ith/ntg) {
                auto run_rows = [&](int iq1, int this_neq1) {
                    if (this_neq1 <= 0) return true;
                    return iqk_flash_attn_impl(int_type_k, int_type_v,
                        Dk, Dv, this_neq1, nek1, stride_q, stride_k, stride_v, stride_m, ne1*nb1/sizeof(float),
                        (const float *)((const char *)q + iq2*nbq2 + iq3*nbq3 + iq1*stride_q),
                        (const void  *)((const char *)k + iq2/rk2*nbk2 + iq3/rk3*nbk3),
                        (const void  *)((const char *)v + iq2/rv2*nbv2 + iq3/rv3*nbv3),
                        mask ? (const void  *)((const char *)mask + iq3*mask_nb3 + int64_t(iq1)*stride_m) : nullptr, sinksf, 1,
                        scale, softcap,
                        (float *)((char *)qkv + (iq3*ne2*ne1 + iq2 + iq1*ne1)*nb1), nullptr, nullptr);
                };
                if (pair_balance) {
                    // Floor boundaries cover every row once for uneven query counts.
                    const int nc = 2*ntg, r = ith%ntg;
                    for (int c : {r, nc - 1 - r}) {
                        const int b0 = (int)((int64_t)c*neq1/nc), b1 = (int)((int64_t)(c + 1)*neq1/nc);
                        if (!run_rows(b0, b1 - b0)) return false;
                    }
                } else {
                    int iq1 = (ith%ntg)*neq1g;
                    if (!run_rows(iq1, std::min(neq1g, neq1-iq1))) return false;
                }
            }
        }
    }

    return true;
}

// Source-compatible entry point: one mask shared by every q->ne[3] stream.
extern "C" IQK_API bool iqk_flash_attn_noalibi(int type_q, int type_mask, float max_bias,
                            int neq3, int neq2, long nbq3, long nbq2,
                            int nek3, int nek2, long nbk3, long nbk2,
                            int nev3, int nev2, long nbv3, long nbv2,
                            int ne2,  int ne1,  long nb1,
                            int type_k, int type_v, int Dk, int Dv, int neq1, int nek1,
                            int stride_q, int stride_k, int stride_v, int stride_m,
                            const void * q, const void * k, const void * v, const void * mask, const void * sinks,
                            float scale, float softcap, float * qkv,
                            void * work_buffer, barrier_t barrier, void * barrier_data,
                            int ith, int nth, int n_swa) {
    return iqk_flash_attn_noalibi_ms(type_q, type_mask, max_bias, neq3, neq2, nbq3, nbq2, nek3, nek2, nbk3, nbk2,
            nev3, nev2, nbv3, nbv2, ne2, ne1, nb1, type_k, type_v, Dk, Dv, neq1, nek1,
            stride_q, stride_k, stride_v, stride_m, q, k, v, mask, sinks, scale, softcap, qkv,
            work_buffer, barrier, barrier_data, ith, nth, n_swa, /*mask_nb3 =*/ 0);
}

#else

bool iqk_flash_attn_noalibi_ms([[maybe_unused]] int type_q, [[maybe_unused]] int type_mask, [[maybe_unused]] float max_bias,
                            [[maybe_unused]] int neq3, [[maybe_unused]] int neq2, [[maybe_unused]] long nbq3, [[maybe_unused]] long nbq2,
                            [[maybe_unused]] int nek3, [[maybe_unused]] int nek2, [[maybe_unused]] long nbk3, [[maybe_unused]] long nbk2,
                            [[maybe_unused]] int nev3, [[maybe_unused]] int nev2, [[maybe_unused]] long nbv3, [[maybe_unused]] long nbv2,
                            [[maybe_unused]] int ne2,  [[maybe_unused]] int ne1,  [[maybe_unused]] long nb1,
                            [[maybe_unused]] int type_k, [[maybe_unused]] int type_v, [[maybe_unused]] int Dk, [[maybe_unused]] int Dv,
                            [[maybe_unused]] int nq, [[maybe_unused]] int nk,
                            [[maybe_unused]] int stride_q, [[maybe_unused]] int stride_k, [[maybe_unused]] int stride_v, [[maybe_unused]] int stride_m,
                            [[maybe_unused]] const void * q, [[maybe_unused]] const void * k, [[maybe_unused]] const void * v,
                            [[maybe_unused]] const void * mask, [[maybe_unused]] const void * sinks,
                            [[maybe_unused]] float scale, [[maybe_unused]] float softcap, [[maybe_unused]] float * qkv,
                            [[maybe_unused]] void * work_buffer, [[maybe_unused]] barrier_t barrier, [[maybe_unused]] void * barrier_data,
                            [[maybe_unused]] int ith, [[maybe_unused]] int nth, [[maybe_unused]] int n_swa,
                            [[maybe_unused]] long mask_nb3) {
    return false;
}

bool iqk_flash_attn_noalibi([[maybe_unused]] int type_q, [[maybe_unused]] int type_mask, [[maybe_unused]] float max_bias,
                            [[maybe_unused]] int neq3, [[maybe_unused]] int neq2, [[maybe_unused]] long nbq3, [[maybe_unused]] long nbq2,
                            [[maybe_unused]] int nek3, [[maybe_unused]] int nek2, [[maybe_unused]] long nbk3, [[maybe_unused]] long nbk2,
                            [[maybe_unused]] int nev3, [[maybe_unused]] int nev2, [[maybe_unused]] long nbv3, [[maybe_unused]] long nbv2,
                            [[maybe_unused]] int ne2,  [[maybe_unused]] int ne1,  [[maybe_unused]] long nb1,
                            [[maybe_unused]] int type_k,             // type of k
                            [[maybe_unused]] int type_v,             // type of v
                            [[maybe_unused]] int Dk,                 // K head size
                            [[maybe_unused]] int Dv,                 // V head size
                            [[maybe_unused]] int nq,                 // number of columns in q
                            [[maybe_unused]] int nk,                 // number of rows in k
                            [[maybe_unused]] int stride_q,           // distance between q columns in bytes
                            [[maybe_unused]] int stride_k,           // distance between k rows in bytes
                            [[maybe_unused]] int stride_v,           // distance between v rows in bytes
                            [[maybe_unused]] int stride_m,           // distance between mask rows (in bytes
                            [[maybe_unused]] const void  * q,        // q matrix.
                            [[maybe_unused]] const void  * k,        // k matrix. Assumed to be fp16, nq x nk elements
                            [[maybe_unused]] const void  * v,        // v matrix. Assumed to be fp16, nq x nk elements
                            [[maybe_unused]] const void  * mask,     // mask. If not null, assumed to be fp16. nq x nk elements
                            [[maybe_unused]] const void  * sinks,    // AKX-ALL-LB4: was missing, so the stub did not match the header
                            [[maybe_unused]] float         scale,    // scale applied before softmax
                            [[maybe_unused]] float         softcap,  // if > 0, a "soft-cap" operation is applied before softmax
                            [[maybe_unused]] float       * qkv,      // v*softmax(scale*(k*q))
                            [[maybe_unused]] void * work_buffer, [[maybe_unused]] barrier_t barrier, [[maybe_unused]] void * barrier_data,
                            [[maybe_unused]] int ith, [[maybe_unused]] int nth, [[maybe_unused]] int n_swa) {
    return false;
}

// AKX-ALL-LB4: the real definition is inside the IQK_IMPLEMENT branch; without it (no AVX2 / no
// dotprod) the CPU graph plan still calls this, so provide the no-work-buffer answer.
size_t iqk_fa_work_buffer_size([[maybe_unused]] const struct ggml_tensor * dst, [[maybe_unused]] int nth) {
    return 0;
}

#endif

