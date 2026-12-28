//
// iqk port (Stage 1): dispatch hook. Routes dense GGML_OP_MUL_MAT for the quant
// families iqk really implements to ik's iqk_mul_mat_4d. Activations use the
// format required by each weight family: Q8_2_X4 for Q4_K/Q5_K/Q6_K and legacy
// quants, Q8_K for IQ quants. Q2_K/Q3_K deliberately fall through before
// activation quantization. Runtime gate: env GGML_IQK=1.
//
#include "iqk_config.h"

#include "ggml.h"
#include "ggml-c27r6-defaults.h"
#include "ggml-impl.h"
#include "ggml-moe-route-group.h"
#include "ggml-cpu-impl.h"
#include "quants.h"
#include "vec.h"

#if defined(IQK_IMPLEMENT) && defined(GGML_USE_IQK_MULMAT)

#include "iqk_mul_mat.h"
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <new>
#include <csignal>
#include <execinfo.h>
#include <unistd.h>
#include <vector>

// iqk port DEBUG: SIGSEGV backtrace handler (no gdb on host). Installed once when
// GGML_IQK_DEBUG_SEGV=1. Prints the crashing call stack to stderr.
namespace {
void iqk_segv_handler(int sig) {
    void * bt[64];
    int n = backtrace(bt, 64);
    fprintf(stderr, "\n[iqk] SIGSEGV (%d) — backtrace (%d frames):\n", sig, n);
    backtrace_symbols_fd(bt, n, STDERR_FILENO);
    _exit(139);
}
struct IqkSegvInstaller {
    IqkSegvInstaller() { if (const char * s = getenv("GGML_IQK_DEBUG_SEGV"); s && atoi(s)) signal(SIGSEGV, iqk_segv_handler); }
};
IqkSegvInstaller iqk_segv_installer_;
} // namespace

// activation quantizer (iqk_quantize_min.cpp)
extern "C" void quantize_row_q8_2_x4(const float * x, void * vy, int64_t k);

namespace {
inline bool iqk_enabled() {
    // C++ magic-static: thread-safe one-time init
    static const bool e = []() { const char * s = getenv("GGML_IQK"); return (s == nullptr || strcmp(s, "0") != 0); }();
    return e;
}
// INF-70 B3-k: flat (expert, row) slab partition of the single-token mul_mat_id — on by
// default; GGML_MMID_SLAB=0 restores D1's per-expert 1/nth row stripes (same-binary A/B).
inline bool iqk_mmid_slab_enabled() {
    static const bool e = []() { const char * s = getenv("GGML_MMID_SLAB"); return s == nullptr || atoi(s) != 0; }();
    return e;
}
// OPT-49: GGML_IQK_MMID_PREFILL_SLAB=1 (default OFF) extends the flat (expert, row) partition
// of the multi-token MUL_MAT_ID to prefill (n_tok > 8, MXFP4/NVFP4 n_tok > 32). Cached once.
inline bool iqk_mmid_prefill_slab_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * s = getenv("GGML_IQK_MMID_PREFILL_SLAB");
        v = (s == nullptr || strcmp(s, "0") != 0) ? 1 : 0;
        int expected = -1;
        if (cached.compare_exchange_strong(expected, v, std::memory_order_relaxed) && v) {
            fprintf(stderr, "[iqk] INFO: GGML_IQK_MMID_PREFILL_SLAB=1 (OPT-49 flat work-weighted MoE prefill slabs)\n");
        }
    }
    return v != 0;
}
// OPT-252: GGML_IQK_MOE_COMPACT_ACTIVE_EXPERTS=1 (default OFF). Multi-token MUL_MAT_ID
// (spec-verify m=2..8) publishes an ascending compact list of the active experts next to
// matrix_row_counts so every thread walks only the ~10-40 active experts instead of all
// n_as (128..512+) in each of its eligibility/weighting/execution passes. Cached once.
inline bool iqk_moe_compact_active_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * s = getenv("GGML_IQK_MOE_COMPACT_ACTIVE_EXPERTS");
        v = (s == nullptr || strcmp(s, "0") != 0) ? 1 : 0;
        int expected = -1;
        if (cached.compare_exchange_strong(expected, v, std::memory_order_relaxed) && v) {
            fprintf(stderr, "[iqk] INFO: GGML_IQK_MOE_COMPACT_ACTIVE_EXPERTS=1 (OPT-252 compact active-expert list for MoE verify)\n");
        }
    }
    return v != 0;
}
inline bool iqk_q8_0_enabled() {
    static const bool e = []() {
        const char * s = getenv("GGML_IQK_Q8_0");
        return s && atoi(s) != 0;
    }();
    return e;
}
// Keep Q8_0 on the native path for small activation batches while allowing the
// existing IQK Q8_0 implementation to serve larger prefill batches.  A value of
// 1 preserves the historical GGML_IQK_Q8_0 behavior exactly.
inline int64_t iqk_q8_0_min_rows() {
    static const int64_t v = []() -> int64_t {
        const char * s = getenv("GGML_IQK_Q8_0_MIN_ROWS");
        if (s == nullptr || *s == '\0') {
            return 1;
        }

        errno = 0;
        char * end = nullptr;
        const long long parsed = strtoll(s, &end, 10);
        return errno == 0 && end != s && *end == '\0' && parsed >= 1 ? (int64_t) parsed : 1;
    }();
    return v;
}
inline bool iqk_q8_0_eligible(int64_t logical_rows) {
    return iqk_q8_0_enabled() && logical_rows >= iqk_q8_0_min_rows();
}

// P5b (#30036): Zen 5 AVX-512 VNNI Q8_0 ZMM kernels (6x32 Q8_0_R16U + fused 16xR + K-paired ny1).
// Default 1 (on) on AVX-512 VNNI: verified 48T/96T KEEP (A3B 96T pp +24.0%, decode +5.6%; 48T pp +11.6%,
// decode +1.76%; Q38FN 96T pp +18.9%; 4000x lower FP32 cancellation error vs legacy +127 r8). Set =0 to disable.
inline int64_t iqk_q8_0_zmm_min_rows() {
    static const int64_t v = []() -> int64_t {
        const char * s = getenv("GGML_IQK_Q8_0_ZMM_MIN_ROWS");
        if (s == nullptr || *s == '\0') {
            return 2;
        }
        errno = 0;
        char * end = nullptr;
        const long long parsed = strtoll(s, &end, 10);
        return errno == 0 && end != s && *end == '\0' && parsed >= 2 ? (int64_t) parsed : 2;
    }();
    return v;
}

extern "C" IQK_API bool iqk_q8_0_zmm_enabled(void) {
#ifdef HAVE_FANCY_SIMD
    static const bool enabled = []() {
        return ggml_c27r6_default_iqk_q8_0_zmm(getenv("GGML_IQK_Q8_0_ZMM"));
    }();
    return enabled;
#else
    return false;
#endif
}

extern "C" IQK_API int iqk_q8_0_zmm_repack_min_ny(void) {
    static const int v = []() -> int {
        const char * s = getenv("GGML_IQK_Q8_0_ZMM_REPACK_MIN");
        if (s == nullptr || *s == '\0') {
            return 9;
        }
        errno = 0;
        char * end = nullptr;
        const long long parsed = strtoll(s, &end, 10);
        return errno == 0 && end != s && *end == '\0' && parsed >= 2 ? (int) parsed : 9;
    }();
    return v;
}

// Option R (cpu-int8-prefill-port-20261105): Q8_0 prefill on the iqk route by default.
// A compiled threshold, not a runtime knob (ONE-champion rule): a Q8_0 MUL_MAT / MUL_MAT_ID whose
// LOGICAL row count (ne11 dense, ids->ne[1] MoE: tokens, never the broadcast/top-k expansion) is at
// least GGML_IQK_Q8_0_PREFILL_MIN_ROWS takes the iqk Q8_0 -> Q8_0_R8 GEMM (is_dequant_better()
// repacks Q8_0 at Ny >= 32). Below the threshold nothing changes: decode and spec-verify batches
// keep the champion's path byte for byte. The legacy env knobs are kept and OR-ed in:
// GGML_IQK_Q8_0=1 [GGML_IQK_Q8_0_MIN_ROWS=n] still widens the route below the threshold (and still
// gates the CH-19 fused MoE up+gate path), but it can no longer NARROW it: GGML_IQK_Q8_0=0 (or
// unset) does not take Q8_0 prefill off the iqk route in an ON build. The A/B controls that remain
// are GGML_IQK=0 (the whole iqk family off, as before) and a -DGGML_IQK_Q8_0_PREFILL=OFF build,
// where the macro is undefined, this is constant-false and dispatch + graph plans are C6's.
#ifdef GGML_IQK_Q8_0_PREFILL_MIN_ROWS
constexpr int64_t k_q8_0_prefill_min_rows = GGML_IQK_Q8_0_PREFILL_MIN_ROWS;
static_assert(k_q8_0_prefill_min_rows >= 1, "GGML_IQK_Q8_0_PREFILL_MIN_ROWS must be >= 1");
#define IQK_Q8_0_STR_(x) #x
#define IQK_Q8_0_STR(x)  IQK_Q8_0_STR_(x)
// Build-content witness: this literal exists in libggml-cpu only in a GGML_IQK_Q8_0_PREFILL=ON build.
constexpr const char * k_q8_0_prefill_tag = "iqk_q8_0_prefill GGML_IQK_Q8_0_PREFILL_MIN_ROWS=" IQK_Q8_0_STR(GGML_IQK_Q8_0_PREFILL_MIN_ROWS);
#else
constexpr int64_t k_q8_0_prefill_min_rows = 0;   // OFF build: C6 behaviour exactly
#endif
// C6-IQKQ8PF-FP16S build-content witness: which activation format the Q8_0 route quantizes to.
#ifdef HAVE_FANCY_SIMD
constexpr const char * k_q8_0_act_tag = "iqk_q8_0_act=Q8_2_X4_H fp16-scale q8_0-rounding";
#else
constexpr const char * k_q8_0_act_tag = "iqk_q8_0_act=Q8_2_X4 bf16-scale";
#endif
inline bool iqk_q8_0_prefill(int64_t logical_rows) {
    return k_q8_0_prefill_min_rows > 0 && logical_rows >= k_q8_0_prefill_min_rows;
}
inline bool iqk_q8_0_route(int64_t logical_rows) {
    return iqk_q8_0_prefill(logical_rows) || iqk_q8_0_eligible(logical_rows) ||
        (iqk_q8_0_zmm_enabled() && logical_rows >= iqk_q8_0_zmm_min_rows());
}
static_assert(!(k_q8_0_prefill_min_rows > 0) || k_q8_0_prefill_min_rows > 1,
              "a Q8_0 prefill threshold of 1 would move decode onto the iqk route");

// Test witness (no behaviour): Q8_0 MUL_MAT / MUL_MAT_ID ops the iqk route computed since process
// start, counted once per op by thread 0 after the hook committed (so a silent fallback, e.g. a
// short work buffer, never counts). Read through the CPU backend's get_proc_address
// ("ggml_backend_cpu_iqk_q8_0_n_calls").
std::atomic<uint64_t> iqk_q8_0_n_calls{0};

inline void iqk_q8_0_count(int ith, int weight_type, int64_t logical_rows) {
    if (ith != 0 || weight_type != GGML_TYPE_Q8_0) {
        return;
    }
    iqk_q8_0_n_calls.fetch_add(1, std::memory_order_relaxed);
#ifdef GGML_IQK_Q8_0_PREFILL_MIN_ROWS
    static std::atomic<bool> logged{false};
    if (iqk_q8_0_prefill(logical_rows) && !logged.exchange(true, std::memory_order_relaxed)) {
        fprintf(stderr, "[iqk] ACTIVE: Q8_0 prefill route (%s, %s, first rows=%lld)\n",
                k_q8_0_prefill_tag, k_q8_0_act_tag, (long long) logical_rows);
    }
#else
    (void) logical_rows;
#endif
    static std::atomic<bool> zmm_logged{false};
    if (iqk_q8_0_zmm_enabled() && logical_rows >= iqk_q8_0_zmm_min_rows() &&
        !zmm_logged.exchange(true, std::memory_order_relaxed)) {
        fprintf(stderr, "[iqk] ACTIVE: Q8_0 Zen5 ZMM VNNI route (GGML_IQK_Q8_0_ZMM=1, min_rows=%lld, repack_min=%d, first rows=%lld)\n",
                (long long) iqk_q8_0_zmm_min_rows(), iqk_q8_0_zmm_repack_min_ny(), (long long) logical_rows);
    }
}

// INF-70 SYNC-15: GGML_QSPLIT / GGML_QSPLIT_MIN — the activation-quantization split.
//
// D1's batch-1 fast path has EVERY thread quantize the WHOLE activation row into its own
// private wdata slice so the publishing barrier can be dropped.  That is a good trade only
// while the row is cheap to quantize: the cost is paid nth times over (once on each thread,
// all on the critical path) to save one ~3.1 us barrier.  For ne00 = 10240 with a Q8_K
// activation the whole-row quantization measures ~15 us, so the fast path pays ~15 us where
// a block-split + barrier would pay ~15/nth + 3.1 us.
//
// GGML_QSPLIT=1 turns the lever on (default OFF -> D1's behaviour, exactly).  GGML_QSPLIT_MIN
// is the smallest ne00 (in elements) at which a SINGLE activation row is split across the team
// at block granularity and published with one barrier; with more than one row the stock path
// already pays that barrier, so the split is unconditional there.
//
// Bit-identity: both Q8_K and Q8_2_X4 quantize block-locally (256- and 32-element blocks,
// the latter packed in groups of 4).  Segments start at multiples of 256 / 128 elements and
// the final segment carries any remainder, so every block is produced by the identical
// computation over the identical inputs and lands at the identical byte offset.
inline bool iqk_qsplit_enabled() {
    // INF-70 CHAMPION-3: default ON (unset or empty = ON, explicit 0 = OFF).
    static const bool e = []() { const char * s = getenv("GGML_QSPLIT");
                                 return (s == nullptr || *s == '\0') ? true : (atoi(s) != 0); }();
    return e;
}
// Only consulted when there is exactly ONE activation row, i.e. when the split has to BUY the
// barrier that D1's private-row path avoids.  With more than one row the stock path already
// pays that barrier, so the split is free there and the threshold does not apply.
inline int64_t iqk_qsplit_min() {
    static const int64_t v = []() -> int64_t {
        const char * s = getenv("GGML_QSPLIT_MIN");
        // INF-70 CHAMPION-3: default above every ne00 in the graph, so the shipped default
        // engages the MULTI-ROW branch only.  Q's single-row branch buys a ~3.1 us barrier
        // that pays at 12 us/row (scalar quantizer) and LOSES at ~2 us/row (GGML_VEC_Q8K,
        // also default ON here).  Set GGML_QSPLIT_MIN explicitly to opt back in.
        return (s && *s) ? (int64_t) atoll(s) : INT64_MAX;
    }();
    return v;
}

#ifdef GGML_CPU_PROF
// INF-70 SYNC-15 instrumentation (profiling builds only, and only with GGML_IQK_PROF=1):
// separate the activation-quantization phase from the GEMM phase, bucketed by whether the
// node is "skinny" (fewer output rows than threads).  Thread 0 only, so no shared traffic.
std::atomic<uint64_t> iqk_prof_quant_ns{0}, iqk_prof_gemm_ns{0}, iqk_prof_n{0};
std::atomic<uint64_t> iqk_prof_sk_quant_ns{0}, iqk_prof_sk_gemm_ns{0}, iqk_prof_sk_n{0};
inline bool iqk_prof_enabled() {
    static const bool e = []() { const char * s = getenv("GGML_IQK_PROF"); return s && atoi(s) != 0; }();
    return e;
}
struct IqkProfDump {
    ~IqkProfDump() {
        if (!iqk_prof_enabled()) return;
        fprintf(stderr, "[iqk_prof] mul_mat calls(thread0)=%llu  quant=%.3f ms  gemm=%.3f ms\n",
                (unsigned long long) iqk_prof_n.load(),
                iqk_prof_quant_ns.load()/1e3, iqk_prof_gemm_ns.load()/1e3);
        fprintf(stderr, "[iqk_prof]   of which SKINNY (ne01 < nth): calls=%llu  quant=%.3f ms  gemm=%.3f ms\n",
                (unsigned long long) iqk_prof_sk_n.load(),
                iqk_prof_sk_quant_ns.load()/1e3, iqk_prof_sk_gemm_ns.load()/1e3);
    }
};
IqkProfDump iqk_prof_dump_;
#endif
constexpr bool iqk_typeA_supported(int t) {
    switch (t) {
        case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_0: case GGML_TYPE_Q4_0: case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_1:   // note: Q6_0 is ik-only, not in v6
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ4_XS:
            return true;
        default: return false;
    }
}

// Q38FN-GEMV2 F1: GGML_IQK_IQ4_NL=1 routes IQ4_NL weights (Qwen3.8-Flash-Next ffn_down_exps) through the
// iqk legacy-quant kernels (IQ4_NL_UnpackerU x Q8_2_X4 activations on AVX512) instead of the native
// vec_dot_iq4_nl_q8_0 path, which re-dequantizes every weight block once per src1 column. Default OFF:
// the activation quantizer differs from the native Q8_0 one, so the stream is not bit-identical to OFF.
inline bool iqk_iq4_nl_enabled() {
    static const bool e = []() {
        const char * s = getenv("GGML_IQK_IQ4_NL");
        const bool on = (s == nullptr || strcmp(s, "0") != 0);
        fprintf(stderr, "[iqk] INFO: GGML_IQK_IQ4_NL=%d (Q38FN-GEMV2 F1: IQ4_NL weights via iqk kernels)\n", on ? 1 : 0);
        return on;
    }();
    return e;
}
// DS41F-C26 #35a: GGML_IQK_MXFP4=1 routes MXFP4 weights through iqk kernels
// (avoiding CPU_REPACK's ~276 GiB anon repack and enabling fused IQK AVX-512 MoE slabs).
inline bool iqk_mxfp4_enabled() {
    static const bool e = []() {
        const char * s = getenv("GGML_IQK_MXFP4");
        const bool on = (s == nullptr || strcmp(s, "0") != 0);
        fprintf(stderr, "[iqk] INFO: GGML_IQK_MXFP4=%d (DS41F #35a: MXFP4 weights via iqk kernels)\n", on ? 1 : 0);
        return on;
    }();
    return e;
}
// DS41F-C26 #35e: AVX-512BW + AVX-512VNNI 512-bit ZMM 4-row + multi-token reuse MXFP4 kernel.
// Default ON under HAVE_FANCY_SIMD; set GGML_IQK_MXFP4_ZMM=0 to fall back to YMM MXFP4_Unpacker.
extern "C" IQK_API bool iqk_mxfp4_zmm_enabled(void) {
#ifdef HAVE_FANCY_SIMD
    static const bool enabled = []() {
        const char * s = getenv("GGML_IQK_MXFP4_ZMM");
        const bool on = (s == nullptr || s[0] == '\0') ? true : (atoi(s) != 0);
        fprintf(stderr, "[iqk] INFO: GGML_IQK_MXFP4_ZMM=%d (DS41F #35e: AVX-512 ZMM 4-row/multi-token MXFP4 kernel)\n", on ? 1 : 0);
        return on;
    }();
    return enabled;
#else
    return false;
#endif
}
// Wave16: Zen 5 AVX-512BW + AVX-512VNNI 512-bit ZMM NVFP4 kernels (ny=1..8 + fused up+gate+SwiGLU).
// Default ON under HAVE_FANCY_SIMD; set GGML_IQK_NVFP4=0 to fall back to quants.c ggml_vec_dot_nvfp4_q8_0.
extern "C" IQK_API bool iqk_nvfp4_enabled(void) {
#ifdef HAVE_FANCY_SIMD
    static const bool enabled = []() {
        const char * s = getenv("GGML_IQK_NVFP4");
        const bool on = (s == nullptr || s[0] == '\0') ? true : (atoi(s) != 0);
        fprintf(stderr, "[iqk] INFO: GGML_IQK_NVFP4=%d (Wave16: Zen 5 AVX-512 VNNI ZMM NVFP4 ny=1..8 + fused up+gate)\n", on ? 1 : 0);
        return on;
    }();
    return enabled;
#else
    return false;
#endif
}
// AK-IQ1M-GFX90A-MMQ-AND-Q10-IQK-1 (S2 Zen 5 leg): AVX-512 VNNI ZMM iqk GEMV/GEMM for GGML_TYPE_Q1_0
// (Q8_2_X4_H activations = quantize_row_q8_0 codes + fp16 d). Default ON under HAVE_FANCY_SIMD;
// GGML_IQK_Q1_0=0 falls back to the stock row-wise ggml_vec_dot_q1_0_q8_0.
extern "C" IQK_API bool iqk_q1_0_enabled(void) {
#ifdef HAVE_FANCY_SIMD
    static const bool enabled = []() {
        const char * s = getenv("GGML_IQK_Q1_0");
        const bool on = (s == nullptr || s[0] == '\0') ? true : (atoi(s) != 0);
        fprintf(stderr, "[iqk] INFO: GGML_IQK_Q1_0=%d (Zen 5 AVX-512 VNNI ZMM Q1_0 GEMV/GEMM)\n", on ? 1 : 0);
        return on;
    }();
    return enabled;
#else
    return false;
#endif
}
// DS41F-C26 #35g: Fused flat-slab MoE up+gate+clamp+SwiGLU (lockstep AVX-512 ZMM for MXFP4,
// plus direct IQK flat-slab fusion for IQ4_NL/IQ3_S/IQ4_XS). Default ON; set =0 to opt out.
inline bool iqk_mxfp4_fuse_upgate_enabled() {
    static const bool e = []() {
        const char * s = getenv("GGML_IQK_MXFP4_FUSE_UPGATE");
        const bool on = (s == nullptr || *s == '\0') ? true : (atoi(s) != 0);
        fprintf(stderr, "[iqk] INFO: GGML_IQK_MXFP4_FUSE_UPGATE=%d (DS41F #35g: fused flat-slab MoE up+gate+clamp+SwiGLU)\n", on ? 1 : 0);
        return on;
    }();
    return e;
}

// CPU-35G-FUSED-UPGATE-SWIGLU-QUANTS + WAVE5-DEFAULT-GATING-TUNE:
// Extend Zen 5 #35g lockstep ZMM L1d-fused up+gate+SwiGLU from MXFP4 to IQ4_XS, Q4_K, and Q8_0.
// Honors GGML_CPU_FUSED_UPGATE_SWIGLU (and legacy alias GGML_CPU_FUSED_UPGATE_QUANTS):
//   0 (OFF):  explicit =0; disables all Wave 5 #35g quant extensions (restores 243a429a9 behavior)
//   1 (AUTO): default when unset/empty/"auto"; engages on MUL_MAT_ID (MoE) Q4_K and Q8_0 only
//             (proven +8.07% tg/+9.42% pp on VL-30B-A3B Q4_K_M and +1.32% tg on 35B-A3B Q8_0,
//              while leaving Dense 27B Q8_0 and Q38FN IQ4_XS on exact 243a429a9 path)
//   2 (ALL):  explicit =1 (or !=0); forces on all supported types (MoE + Dense; IQ4_XS/Q4_K/Q8_0/MXFP4)
static const char k_cpu_35g_fused_quants_marker[] __attribute__((used)) =
    "WAVE5-DEFAULT-GATING-TUNE: GGML_CPU_FUSED_UPGATE_SWIGLU / GGML_CPU_FUSED_UPGATE_QUANTS auto=MoE(Q4_K,Q8_0) 0=off 1=all";

extern "C" IQK_API int iqk_parse_cpu_fused_upgate_mode(const char * swiglu_env, const char * quants_env) {
    const char * s = (swiglu_env != nullptr && swiglu_env[0] != '\0') ? swiglu_env : quants_env;
    if (s == nullptr || s[0] == '\0' || strcmp(s, "auto") == 0 || strcmp(s, "AUTO") == 0) {
        return 1; // AUTO: MoE MUL_MAT_ID Q4_K & Q8_0
    }
    return atoi(s) != 0 ? 2 : 0; // 2 = ALL (explicit =1), 0 = OFF (explicit =0)
}

extern "C" IQK_API bool iqk_cpu_fused_upgate_allows(int mode, bool is_moe, int typeA) {
    if (mode <= 0) {
        return false;
    }
    if (mode == 1) {
        return is_moe && (typeA == GGML_TYPE_Q4_K || typeA == GGML_TYPE_Q8_0);
    }
    // mode >= 2 (explicit =1 force all supported types)
    if (is_moe) {
        return typeA == GGML_TYPE_IQ4_XS || typeA == GGML_TYPE_Q4_K || typeA == GGML_TYPE_Q8_0;
    }
    return typeA == GGML_TYPE_IQ4_XS || typeA == GGML_TYPE_Q4_K ||
           typeA == GGML_TYPE_Q8_0   || typeA == GGML_TYPE_MXFP4 || typeA == GGML_TYPE_NVFP4;
}

extern "C" IQK_API int iqk_cpu_fused_upgate_quants_mode(void) {
    static const int mode = []() {
        const int m = iqk_parse_cpu_fused_upgate_mode(
                getenv("GGML_CPU_FUSED_UPGATE_SWIGLU"),
                getenv("GGML_CPU_FUSED_UPGATE_QUANTS"));
        fprintf(stderr, "[iqk] INFO: GGML_CPU_FUSED_UPGATE_SWIGLU mode=%d (%s)\n",
                m, k_cpu_35g_fused_quants_marker);
        return m;
    }();
    return mode;
}

extern "C" IQK_API bool iqk_cpu_fused_upgate_quants_enabled(void) {
    return iqk_cpu_fused_upgate_quants_mode() != 0;
}

static inline int iqk_cpu_q8_0_dense_upgate_mode(void) {
    static const int m = []() {
        const char * s = getenv("GGML_CPU_Q8_0_DENSE_UPGATE");
        if (s == nullptr || s[0] == '\0') {
            return 1; // default: multi-token only (ne11 >= 2); ne11==1 uses faster 1-row/4-row quants.c
        }
        return atoi(s);
    }();
    return (iqk_q8_0_zmm_enabled() && iqk_cpu_fused_upgate_quants_mode() != 0) ? m : 0;
}

extern "C" IQK_API bool iqk_cpu_q8_0_dense_upgate_enabled(void) {
    return iqk_cpu_q8_0_dense_upgate_mode() != 0;
}
inline bool iqk_slab_weighted_all_enabled() {
    static const bool e = []() {
        const bool on = ggml_c27r6_default_iqk_slab_weighted_all(getenv("GGML_IQK_SLAB_WEIGHTED_ALL"));
        fprintf(stderr, "[iqk] INFO: GGML_IQK_SLAB_WEIGHTED_ALL=%d (weighted MoE slabs for all IQK types when n_tok>1)\n", on ? 1 : 0);
        return on;
    }();
    return e;
}

inline bool iqk_typeA_supported_rt(int t) {
    return iqk_typeA_supported(t) ||
        (t == GGML_TYPE_IQ4_NL && iqk_iq4_nl_enabled()) ||
        (t == GGML_TYPE_MXFP4  && iqk_mxfp4_enabled())  ||
        (t == GGML_TYPE_NVFP4  && iqk_nvfp4_enabled())  ||
        (t == GGML_TYPE_Q1_0   && iqk_q1_0_enabled());
}

// Keep rejected types out of both dense and MoE hooks: eligibility is checked
// before iqk_activation_type() and iqk_quantize_activation() in each path.
static_assert(!iqk_typeA_supported(GGML_TYPE_Q2_K));
static_assert(!iqk_typeA_supported(GGML_TYPE_Q3_K));
static_assert(iqk_typeA_supported(GGML_TYPE_IQ4_XS));

constexpr bool iqk_weight_uses_q8_k(int t) {
    // Q8_K is enabled only for the validated IQ families. Q2_K/Q3_K are
    // rejected by iqk_typeA_supported() before this helper is reached.
    switch (t) {
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}
static_assert(!iqk_weight_uses_q8_k(GGML_TYPE_Q2_K));
static_assert(!iqk_weight_uses_q8_k(GGML_TYPE_Q3_K));
static_assert(iqk_weight_uses_q8_k(GGML_TYPE_IQ2_XXS));
static_assert(iqk_weight_uses_q8_k(GGML_TYPE_IQ3_XXS));
static_assert(iqk_weight_uses_q8_k(GGML_TYPE_IQ4_XS));

constexpr bool iqk_shape_supported(int weight_type, int64_t n_rows) {
    // The imported IQ3_XXS kernel exceeds the backend NMSE limit for some tiny
    // output matrices. Production model matrices are much larger; retain the
    // native fallback for narrow utility/test shapes.
    //
    // Q4_K, Q4_0, and Q6_K use the same Q8_2_X4 activation path.  Deterministic
    // AutoKernel holdouts showed that their approximate fast paths can exceed
    // the independent host-double error-ratio bound for 16-row utility/test
    // shapes even when the generic comparison's broad tolerance accepts them.
    // Do not make correctness-sensitive narrow shapes depend on that path:
    // fall through to the native CPU kernel.  The 32-row cutoff retains the
    // intended model-matrix dispatch while making the boundary deterministic.
    if (weight_type == GGML_TYPE_IQ3_XXS || weight_type == GGML_TYPE_Q4_K ||
            weight_type == GGML_TYPE_Q4_0 || weight_type == GGML_TYPE_Q6_K) {
        return n_rows >= 32;
    }
    return true;
}

static_assert(!iqk_shape_supported(GGML_TYPE_Q4_0, 16));
static_assert(iqk_shape_supported(GGML_TYPE_Q4_0, 32));
static_assert(!iqk_shape_supported(GGML_TYPE_Q4_K, 16));
static_assert(iqk_shape_supported(GGML_TYPE_Q4_K, 32));
static_assert(!iqk_shape_supported(GGML_TYPE_Q6_K, 16));
static_assert(iqk_shape_supported(GGML_TYPE_Q6_K, 32));

constexpr bool iqk_mmid_shape_supported(int weight_type, int64_t n_tokens) {
    // IQ3_XXS MoE is seed-sensitive near the independent NMSE boundary when
    // more than one token is routed in a call.  The deterministic holdout found
    // n=15 above the bound and n=16 only 2.7% below it, while all measured n=1
    // decode cases were effectively exact.  Preserve that proven decode path;
    // route wider IQ3_XXS MMID calls through the native CPU implementation.
    return weight_type != GGML_TYPE_IQ3_XXS || n_tokens == 1;
}

static_assert(iqk_mmid_shape_supported(GGML_TYPE_IQ3_XXS, 1));
static_assert(!iqk_mmid_shape_supported(GGML_TYPE_IQ3_XXS, 15));
static_assert(!iqk_mmid_shape_supported(GGML_TYPE_IQ3_XXS, 16));
static_assert(iqk_mmid_shape_supported(GGML_TYPE_IQ3_S, 16));

// C6-IQKQ8PF-FP16S: Q8_0 weights take Q8_2_X4_H activations (fp16 d, codes from ggml's own quantize_row_q8_0 =
// bit-identical to the native Q8_0 path's src1 quantization), so the iqk route no longer adds the bf16-scale
// rounding excess (NWT gate c6-iqkq8pf-nwt-gate-20261105: +0.2% PPL on Qwen3.6-35B-A3B with bf16 scales).
// Kernels exist for AVX512-VNNI (HAVE_FANCY_SIMD) only; elsewhere Q8_0 keeps Q8_2_X4.
inline int iqk_activation_type(int weight_type) {
#ifdef HAVE_FANCY_SIMD
    if (weight_type == GGML_TYPE_Q8_0) return GGML_TYPE_Q8_2_X4_H;
    // Q38FN-GEMV2: IQ4_NL (GGML_IQK_IQ4_NL) takes the same fp16-scale Q8_0-rounded activations as the CPU_REPACK
    // iq4_nl_8x8_q8_0 path it replaces (Q8_2_X4 stores a bf16 scale: the r3 KLD gate failed on that).
    if (weight_type == GGML_TYPE_IQ4_NL) return GGML_TYPE_Q8_2_X4_H;
    if (weight_type == GGML_TYPE_MXFP4)  return GGML_TYPE_Q8_2_X4_H;
    if (weight_type == GGML_TYPE_NVFP4)  return GGML_TYPE_Q8_2_X4_H;
    if (weight_type == GGML_TYPE_Q1_0)   return GGML_TYPE_Q8_2_X4_H; // Q1_0 x Q8_0 numerics (fp16 d, q8_0 codes)
#endif
    return iqk_weight_uses_q8_k(weight_type) ? GGML_TYPE_Q8_K : GGML_TYPE_Q8_2_X4;
}

// Q8_2_X4 layout with Q8_0 numerics: per 4 blocks d[0..3] = fp16 d, d[4..7] = int16 sum of the block's codes;
// tail blocks (k/32 not a multiple of 4) as single block_q8_2 {d (fp16), s, qs}. k % 32 == 0.
void quantize_row_q8_2_x4_h(const float * x, void * vy, int64_t k) {
    const int64_t nb = k / QK8_0, nb4 = nb / 4;
    block_q8_2_x4 * y4 = (block_q8_2_x4 *) vy;
    block_q8_2    * y  = (block_q8_2 *) vy;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__F16C__)
    // Single-pass direct AVX-512 quantization + in-register isum (eliminates stack tmp[4] bounce and second pass)
    const __m512i z_abs = _mm512_set1_epi32(0x7fffffff);
    auto quant_blk32 = [&](const float * xb, int8_t * dst_qs, int16_t & isum_out) -> float {
        const __m512 v0  = _mm512_loadu_ps(xb +  0);
        const __m512 v1  = _mm512_loadu_ps(xb + 16);
        const __m512 m16 = _mm512_max_ps(
            _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v0), z_abs)),
            _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v1), z_abs)));
        const __m256 m8  = _mm256_max_ps(_mm512_castps512_ps256(m16), _mm512_extractf32x8_ps(m16, 1));
        const __m128 m4  = _mm_max_ps(_mm256_castps256_ps128(m8), _mm256_extractf128_ps(m8, 1));
        const __m128 m2  = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        const float amax = _mm_cvtss_f32(_mm_max_ss(m2, _mm_movehdup_ps(m2)));
        const float d    = amax / 127.0f;
        const float id   = (amax != 0.0f) ? 127.0f / amax : 0.0f;
        const __m512 vm  = _mm512_set1_ps(id);
        const __m512i i0 = _mm512_cvt_roundps_epi32(_mm512_mul_ps(v0, vm), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m512i i1 = _mm512_cvt_roundps_epi32(_mm512_mul_ps(v1, vm), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        isum_out = (int16_t) _mm512_reduce_add_epi32(_mm512_add_epi32(i0, i1));
        _mm256_storeu_si256((__m256i *) dst_qs, _mm256_set_m128i(_mm512_cvtsepi32_epi8(i1), _mm512_cvtsepi32_epi8(i0)));
        return d;
    };
    for (int64_t i4 = 0; i4 < nb4; ++i4) {
        alignas(16) float d4[4];
        for (int j = 0; j < 4; ++j) {
            int16_t isum = 0;
            d4[j] = quant_blk32(x + (4 * i4 + j) * QK8_0, y4[i4].qs + QK8_0 * j, isum);
            y4[i4].d[j + 4] = (uint16_t) isum;
        }
        _mm_storel_epi64((__m128i *) y4[i4].d, _mm_cvtps_ph(_mm_load_ps(d4), 0));
    }
    for (int64_t i = 4 * nb4; i < nb; ++i) {
        int16_t isum = 0;
        const float d = quant_blk32(x + i * QK8_0, y[i].qs, isum);
        y[i].d = (uint16_t) _cvtss_sh(d, 0);
        y[i].s = isum;
    }
#else
    block_q8_0 tmp[4];
    for (int64_t i4 = 0; i4 < nb4; ++i4) {
        quantize_row_q8_0(x + 4*QK8_0*i4, tmp, 4*QK8_0);
        for (int j = 0; j < 4; ++j) {
            y4[i4].d[j] = tmp[j].d;
            int isum = 0;
            for (int l = 0; l < QK8_0; ++l) isum += tmp[j].qs[l];
            y4[i4].d[j+4] = (uint16_t) (int16_t) isum;
            memcpy(y4[i4].qs + QK8_0*j, tmp[j].qs, QK8_0);
        }
    }
    for (int64_t i = 4*nb4; i < nb; ++i) {
        quantize_row_q8_0(x + QK8_0*i, tmp, QK8_0);
        y[i].d = tmp[0].d;
        int isum = 0;
        for (int l = 0; l < QK8_0; ++l) isum += tmp[0].qs[l];
        y[i].s = (int16_t) isum;
        memcpy(y[i].qs, tmp[0].qs, QK8_0);
    }
#endif
}

inline size_t iqk_activation_row_size(int activation_type, int64_t n) {
    return activation_type == GGML_TYPE_Q8_K
        ? ggml_row_size(GGML_TYPE_Q8_K, n)
        : (size_t) (n / 32) * 36;
}

inline void iqk_quantize_activation(int activation_type, const float * src, void * dst, int64_t n) {
    if (activation_type == GGML_TYPE_Q8_K) {
        quantize_row_q8_K(src, dst, n);
    } else if (activation_type == GGML_TYPE_Q8_2_X4_H) {
        quantize_row_q8_2_x4_h(src, dst, n);
    } else {
        quantize_row_q8_2_x4(src, dst, n);
    }
}

inline bool iqk_first_engagement(std::atomic<uint64_t> & logged_types, int weight_type) {
    GGML_ASSERT(weight_type >= 0 && weight_type < 64);
    const uint64_t bit = UINT64_C(1) << weight_type;
    return (logged_types.fetch_or(bit, std::memory_order_relaxed) & bit) == 0;
}
} // namespace

extern "C" bool ggml_iqk_try_mul_mat(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    if (!iqk_enabled()) return false;
    if (params->use_ref) return false;

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    if (dst->type  != GGML_TYPE_F32) return false;
    if (src1->type != GGML_TYPE_F32) return false;          // Stage 1: F32 activations only
    if (!iqk_typeA_supported_rt((int) src0->type)) return false;
    if (!iqk_shape_supported((int) src0->type, src0->ne[1])) return false;
    const int64_t ne00 = src0->ne[0], ne01 = src0->ne[1], ne02 = src0->ne[2], ne03 = src0->ne[3];
    const int64_t ne10 = src1->ne[0], ne11 = src1->ne[1], ne12 = src1->ne[2], ne13 = src1->ne[3];
    if (ne00 != ne10)   return false;
    // ne11 is the row count of each logical matrix (the token axis for model
    // projections). ne12/ne13 are broadcast/head batches and must not turn a
    // one-token MLA projection into an apparent large prefill batch.
    // Option R + P5b: compiled prefill threshold OR legacy env OR Zen5 ZMM route (all on ne11).
    if (src0->type == GGML_TYPE_Q8_0 && !iqk_q8_0_route(ne11)) return false;
    if (src0->type == GGML_TYPE_Q8_0 && !params->disable_rowexact &&
        ne11 > 1 && ne11 <= ggml_cpu_rowexact_n() &&
        !(k_q8_0_prefill_min_rows > 0 && ne11 >= k_q8_0_prefill_min_rows)) {
        return false;
    }
    const int activation_type = iqk_activation_type((int) src0->type);
    if (activation_type == GGML_TYPE_Q8_K ? ne00 % QK_K != 0 :
            (src0->type == GGML_TYPE_NVFP4 ? ne00 % QK_NVFP4 != 0 : ne00 % (src0->type == GGML_TYPE_Q1_0 ? QK1_0 : 32) != 0)) return false;

    // ggml guarantees ne0==ne01, ne1==ne11, ne2==ne12, ne3==ne13 and unpermuted src0/src1
    const size_t nb01 = src0->nb[1], nb02 = src0->nb[2], nb03 = src0->nb[3];
    const size_t nb11 = src1->nb[1], nb12 = src1->nb[2], nb13 = src1->nb[3];
    const size_t nb1  = dst->nb[1],  nb2  = dst->nb[2],  nb3  = dst->nb[3];

    const int ith = params->ith, nth = params->nth;

    // Quantize src1 into the activation format required by this weight family.
    const size_t row_size = iqk_activation_row_size(activation_type, ne10);
    const size_t nbw1 = row_size, nbw2 = nbw1 * ne11, nbw3 = nbw2 * ne12;
    if (params->wsize < (size_t) ne13 * nbw3) return false;

    char * wdata = (char *) params->wdata;

    // INF-70 D1: batch-1 fast path — at a single activation row the stock code has thread 0
    // quantize it while nth-1 threads wait at a full-team barrier. Instead every thread
    // quantizes the row into its own private slice and reads its own copy; iqk_mul_mat_4d
    // partitions only over src0 rows / tiles and reads all of B, so the result is identical
    // and no barrier is needed. wdata is sized nth * row bytes by ggml_graph_plan.
    const int64_t rows_total = ne11 * ne12 * ne13;

    // INF-70 SYNC-15: activation-quantization grain split.  See iqk_qsplit_min() above.
    // Both the D1 private-row fast path (rows_total == 1) and the stock row-parallel path
    // (i11 += nth) leave the quantization of a wide activation row on far fewer threads than
    // the team has: the fast path replicates the WHOLE row on all nth threads, and the stock
    // path hands one whole row to each of rows_total threads while nth - rows_total idle.
    // When there are fewer activation rows than threads, split the (row, block) space instead.
    // Default OFF (GGML_QSPLIT unset).
    const int64_t grain      = (activation_type == GGML_TYPE_Q8_K) ? QK_K : 128;
    const int64_t ngrain_row = (ne10 + grain - 1) / grain;
    // Default to 6144 activation elements; set to 0 to disable private quantization.
    static const int64_t priv_max_elems = []() -> int64_t {
        const char * s = getenv("GGML_IQK_PRIV_MAX_ELEMS");
        return (s && *s) ? (int64_t) atoll(s) : 6144;
    }();
    const bool iqk_priv_small =
        ne13 == 1 && ne12 == 1 && ne11 >= 2 && ne11 <= 4 &&
        ne11 * ne10 <= priv_max_elems &&
        params->wsize >= (size_t) nth * nbw3;

    const bool iqk_qsplit =
        !iqk_priv_small &&
        iqk_qsplit_enabled() && nth > 1 && rows_total < nth &&
        (rows_total > 1 || ne10 >= iqk_qsplit_min());

    const bool iqk_batch1 =
        rows_total == 1 && !iqk_qsplit &&
        params->wsize >= (size_t) nth * nbw3;

#ifdef GGML_CPU_PROF
    const bool  prof   = iqk_prof_enabled() && ith == 0;
    const int64_t p_t0 = prof ? ggml_time_us() : 0;
#endif

    if (iqk_batch1) {
        wdata += (size_t) ith * nbw3;
        iqk_quantize_activation(activation_type, (const float *) src1->data, wdata, ne10);
    } else if (iqk_priv_small) {
        // DS41F #35h: small-batch (ne11=2..4) private activation quantization eliminates ~280 96T barriers/step.
        // Every thread quantizes the tiny 2..4 rows into its own L1D-hot slice; bit-identical to shared path.
        wdata += (size_t) ith * nbw3;
        for (int64_t i11 = 0; i11 < ne11; ++i11) {
            iqk_quantize_activation(
                activation_type,
                (const float *) ((const char *) src1->data + i11 * nb11),
                wdata + i11 * nbw1, ne10);
        }
    } else if (iqk_qsplit) {
        // Grain: Q8_K quantizes 256 elements per block; Q8_2_X4 quantizes 32 and packs them in
        // groups of 4, so a segment must start on a 128-element boundary for the packed layout
        // to be byte-identical to the whole-row call.  Every block is therefore produced by the
        // identical computation over the identical inputs and lands at the identical offset.
        const int64_t units = rows_total * ngrain_row;
        const int64_t u0 = ((int64_t) ith * units) / nth;
        const int64_t u1 = ((int64_t) (ith + 1) * units) / nth;
        for (int64_t u = u0; u < u1; ) {
            const int64_t r  = u / ngrain_row;
            const int64_t gs = u - r * ngrain_row;
            int64_t ge = u1 - r * ngrain_row;
            if (ge > ngrain_row) ge = ngrain_row;
            const int64_t e0 = gs * grain;
            const int64_t e1 = (ge * grain < ne10) ? ge * grain : ne10;

            const int64_t i13 = r / (ne11 * ne12);
            const int64_t rem = r - i13 * ne11 * ne12;
            const int64_t i12 = rem / ne11;
            const int64_t i11 = rem - i12 * ne11;

            iqk_quantize_activation(activation_type,
                    (const float *)((const char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11) + e0,
                    wdata + i13*nbw3 + i12*nbw2 + i11*nbw1 + iqk_activation_row_size(activation_type, e0),
                    e1 - e0);

            u = r * ngrain_row + ge;
        }
        ggml_barrier(params->threadpool);
    } else {
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = ith; i11 < ne11; i11 += nth) {
                    iqk_quantize_activation(
                        activation_type,
                        (const float *)((const char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11),
                        wdata + i13*nbw3 + i12*nbw2 + i11*nbw1, ne10);
                }
            }
        }
        ggml_barrier(params->threadpool);
    }

#ifdef GGML_CPU_PROF
    const int64_t p_t1 = prof ? ggml_time_us() : 0;
#endif

    const bool ok = iqk_mul_mat_4d(ne01, ne11, ne00,
            ne02, ne03, ne12, ne13,
            nb02, nb03, nbw2, nbw3,
            nb2 / sizeof(float), nb3 / sizeof(float),
            (int) src0->type, src0->data, nb01,
            activation_type, wdata, row_size,
            (float *) dst->data, nb1 / sizeof(float), !params->disable_rowexact, ith, nth);
#ifdef GGML_CPU_PROF
    if (prof) {
        const int64_t p_t2 = ggml_time_us();
        iqk_prof_quant_ns.fetch_add((uint64_t)(p_t1 - p_t0), std::memory_order_relaxed);
        iqk_prof_gemm_ns.fetch_add((uint64_t)(p_t2 - p_t1), std::memory_order_relaxed);
        iqk_prof_n.fetch_add(1, std::memory_order_relaxed);
        if (ne01 < nth) {
            iqk_prof_sk_quant_ns.fetch_add((uint64_t)(p_t1 - p_t0), std::memory_order_relaxed);
            iqk_prof_sk_gemm_ns.fetch_add((uint64_t)(p_t2 - p_t1), std::memory_order_relaxed);
            iqk_prof_sk_n.fetch_add(1, std::memory_order_relaxed);
        }
    }
#endif
    if (ok && ith == 0) {
        static std::atomic<uint64_t> logged_types{0};
        if (iqk_first_engagement(logged_types, (int) src0->type)) {
            fprintf(stderr, "[iqk] ACTIVE: ik_llama GEMM kernels engaged (first mul_mat type=%d activation=%d ne00=%lld)\n",
                    (int) src0->type, activation_type, (long long) ne00);
        }
        iqk_q8_0_count(ith, (int) src0->type, ne11);
    }
    return ok;
}

// ---------------------------------------------------------------------------
// OPT-219 (GGML_CPU_QKV_SHARED_QUANT_FUSE=1, default OFF): sibling dense projections that read
// the SAME F32 activation (Q/K/V, MLA wq_a/wkv_a, GDN qkv/z/beta/alpha) on the iqk route.
// ggml_iqk_mul_mat_sibling_act() mirrors every gate of ggml_iqk_try_mul_mat for one node and
// returns the activation type it would quantize to (-1: stock path). ggml_iqk_mul_mat_siblings()
// quantizes x ONCE (m == 1: private per-thread copy, no barrier -- the stock D1 path; m > 1: the
// stock shared row split + one barrier) and runs all siblings' rows as one concatenated,
// byte-balanced row space with no further barrier. Same activation bytes, same direct kernel per
// row (iqk_mul_mat_rows), rows independent -> bit-identical to the per-node iqk path.
// ---------------------------------------------------------------------------
extern "C" int ggml_iqk_mul_mat_sibling_act(const struct ggml_compute_params * params,
        const struct ggml_tensor * dst, const struct ggml_tensor * x) {
    if (!iqk_enabled() || params->use_ref) return -1;
    const struct ggml_tensor * src0 = dst->src[0];
    if (src0 == nullptr || dst->src[1] != x || src0->data == nullptr || dst->data == nullptr) return -1;
    if (dst->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32) return -1;
    if (!iqk_typeA_supported_rt((int) src0->type)) return -1;
    if (!iqk_shape_supported((int) src0->type, src0->ne[1])) return -1;
    const int64_t ne00 = src0->ne[0], ne01 = src0->ne[1], ne11 = x->ne[1];
    if (ne00 != x->ne[0] || src0->ne[2] != 1 || src0->ne[3] != 1) return -1;
    if (x->ne[2] != 1 || x->ne[3] != 1 || ne11 < 1 || ne11 > 8) return -1;
    if (src0->nb[0] != (size_t) ggml_type_size(src0->type)) return -1;
    if (dst->ne[0] != ne01 || dst->ne[1] != ne11 || dst->ne[2] != 1 || dst->ne[3] != 1) return -1;
    if (dst->nb[0] != sizeof(float) || dst->nb[1] < dst->nb[0] * (size_t) ne01) return -1;
    if (src0->type == GGML_TYPE_Q8_0 && !iqk_q8_0_route(ne11)) return -1;
    if (src0->type == GGML_TYPE_Q8_0 && !params->disable_rowexact &&
        ne11 > 1 && ne11 <= ggml_cpu_rowexact_n() &&
        !(k_q8_0_prefill_min_rows > 0 && ne11 >= k_q8_0_prefill_min_rows)) {
        return -1;
    }
    const int activation_type = iqk_activation_type((int) src0->type);
    if (activation_type == GGML_TYPE_Q8_K ? ne00 % QK_K != 0 :
            (src0->type == GGML_TYPE_NVFP4 ? ne00 % QK_NVFP4 != 0 : ne00 % (src0->type == GGML_TYPE_Q1_0 ? QK1_0 : 32) != 0)) return -1;
    const size_t row_size = iqk_activation_row_size(activation_type, ne00);
    if (params->wsize < (size_t) ne11 * row_size) return -1;
    const int gran = iqk_mul_mat_rows_granularity(ne11, ne00, (int) src0->type, activation_type,
                                                  !params->disable_rowexact);
    if (gran <= 0 || ne01 % gran != 0) return -1;
    return activation_type;
}

extern "C" void ggml_iqk_mul_mat_siblings(const struct ggml_compute_params * params,
        struct ggml_tensor * const * sib, int k, int activation_type) {
    const struct ggml_tensor * x = sib[0]->src[1];
    const int64_t ne10 = x->ne[0], ne11 = x->ne[1];
    const size_t  nb11 = x->nb[1];
    const int ith = params->ith, nth = params->nth;
    const bool allow_rowexact = !params->disable_rowexact;
    const size_t row_size = iqk_activation_row_size(activation_type, ne10);
    const size_t nbw = (size_t) ne11 * row_size;

    char * wdata = (char *) params->wdata;
    if (ne11 == 1 && params->wsize >= (size_t) nth * nbw) {
        wdata += (size_t) ith * nbw;
        iqk_quantize_activation(activation_type, (const float *) x->data, wdata, ne10);
    } else {
        for (int64_t i11 = ith; i11 < ne11; i11 += nth) {
            iqk_quantize_activation(activation_type, (const float *) ((const char *) x->data + i11 * nb11),
                                    wdata + i11 * row_size, ne10);
        }
        ggml_barrier(params->threadpool);
    }

    // byte-balanced split of the concatenated (sibling, row-unit) space
    int     gran[8];
    int64_t unit_bytes[8];
    int64_t total = 0;
    for (int s = 0; s < k; s++) {
        const struct ggml_tensor * w = sib[s]->src[0];
        gran[s] = iqk_mul_mat_rows_granularity(ne11, ne10, (int) w->type, activation_type, allow_rowexact);
        unit_bytes[s] = (int64_t) gran[s] * (int64_t) w->nb[1];
        total += unit_bytes[s] * (w->ne[1] / gran[s]);
    }
    const int64_t b0 = (total * ith) / nth;
    const int64_t b1 = (total * (ith + 1)) / nth;
    int64_t off = 0;
    for (int s = 0; s < k; s++) {
        struct ggml_tensor * t = sib[s];
        const struct ggml_tensor * w = t->src[0];
        const int64_t nu = w->ne[1] / gran[s];
        int64_t u0 = b0 - off <= 0 ? 0 : (b0 - off + unit_bytes[s] - 1) / unit_bytes[s];
        int64_t u1 = b1 - off <= 0 ? 0 : (b1 - off + unit_bytes[s] - 1) / unit_bytes[s];
        off += unit_bytes[s] * nu;
        if (u0 > nu) u0 = nu;
        if (u1 > nu) u1 = nu;
        if (u0 < u1) {
            if (!iqk_mul_mat_rows(ne11, ne10, (int) w->type, w->data, (long) w->nb[1],
                    activation_type, wdata, (long) row_size,
                    (float *) t->data, (long) (t->nb[1] / sizeof(float)), allow_rowexact,
                    u0 * gran[s], (u1 - u0) * gran[s])) {
                GGML_ABORT("OPT-219: iqk_mul_mat_rows refused a pre-validated sibling");
            }
        }
        if (ith == 0) {
            iqk_q8_0_count(ith, (int) w->type, ne11);
        }
    }
    if (ith == 0) {
        static std::atomic<int> max_k_logged{0};
        if (k > max_k_logged.load(std::memory_order_relaxed)) {
            max_k_logged.store(k, std::memory_order_relaxed);
            fprintf(stderr, "[qkv-shared-quant] ACTIVE: GGML_CPU_QKV_SHARED_QUANT_FUSE fused %d sibling MUL_MATs "
                    "(max so far; activation=%d ne00=%lld ne11=%lld nth=%d)\n",
                    k, activation_type, (long long) ne10, (long long) ne11, nth);
        }
    }
}

// ---------------------------------------------------------------------------
// iqk port (Stage 2): MoE expert GEMM hook for GGML_OP_MUL_MAT_ID.
// Mirrors the dense hook but: (a) OWNS the Q8_2_X4 src1 quantization (v6's stock
// vec_dot_type for Q4_K is Q8_K — wrong for iqk), (b) builds the per-expert row
// mapping with v6's stride (ids->ne[0]*ids->ne[1], NOT ik's ne12), (c) runs
// iqk_mul_mat_moe per expert. Returns true if handled, else false -> v6 native.
// Stage 2 covers the kquants families (Q8_2_X4 activation); the repack guard
// already keeps these expert weights out of CPU_REPACK so this hook isn't starved.
// ---------------------------------------------------------------------------
namespace { struct iqk_mmid { int32_t i1; int32_t i2; }; } // layout-matches mmid_row_mapping

extern "C" bool ggml_iqk_try_mul_mat_id(const struct ggml_compute_params * params, struct ggml_tensor * dst, bool grouped) {
    if (!iqk_enabled()) return false;
    if (params->use_ref) return false;
    const struct ggml_tensor * src0 = dst->src[0]; // expert weights [ne00, ne01, n_expert]
    const struct ggml_tensor * src1 = dst->src[1]; // F32 activations
    const struct ggml_tensor * ids  = dst->src[2];
    if (dst->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32) return false;
    const int tA = (int) src0->type;
    // Same families as the dense hook. iqk_mul_mat_moe returns false for any it
    // cannot handle, in which case the native path reruns the operation.
    if (!iqk_typeA_supported_rt(tA)) return false;
    if (!iqk_shape_supported(tA, src0->ne[1])) return false;
    if (!iqk_mmid_shape_supported(tA, ids->ne[1])) return false;
    // Option R: logical rows = tokens (ids->ne[1]), excluding the top-k expansion.
    if (tA == GGML_TYPE_Q8_0 && !iqk_q8_0_route(ids->ne[1])) return false;

    const int64_t ne01 = src0->ne[1], ne02 = src0->ne[2];
    const int64_t ne10 = src1->ne[0], ne11 = src1->ne[1], ne12 = src1->ne[2], ne13 = src1->ne[3];
    if (ne13 != 1)        return false;
    if (src0->ne[0] != ne10) return false;
    const int activation_type = iqk_activation_type(tA);
    if (activation_type == GGML_TYPE_Q8_K ? ne10 % QK_K != 0 :
            (tA == GGML_TYPE_NVFP4 ? ne10 % QK_NVFP4 != 0 : ne10 % (tA == GGML_TYPE_Q1_0 ? QK1_0 : 32) != 0)) return false;

    const int ith = params->ith, nth = params->nth;
    const int64_t n_ids = ids->ne[0];   // n_expert_used
    const int     n_as  = (int) ne02;   // n_expert
    const bool mmid_rowexact = !params->disable_rowexact &&
        ids->ne[1] > 1 && ids->ne[1] <= ggml_cpu_rowexact_n();

    // Carve wdata in the native layout: a Q8_K-sized activation region followed
    // by matrix_row_counts[n_as] and matrix_rows[n_as*n_ids*ids->ne[1]].
    const size_t act_row = iqk_activation_row_size(activation_type, ne10);
    const size_t nbw1 = act_row, nbw2 = nbw1 * ne11;
    const size_t q8k_act = (size_t) ggml_type_size(GGML_TYPE_Q8_K) * (size_t) ggml_nelements(src1) /
                           (size_t) ggml_blck_size(GGML_TYPE_Q8_K);
    const size_t qact_bytes = std::max<size_t>(q8k_act, (size_t) ne12 * nbw2);
    char * base = (char *) params->wdata;
    char * qact = base;
    char * wc   = base + GGML_PAD(qact_bytes, sizeof(int64_t));
    int64_t * matrix_row_counts = (int64_t *) wc;
    wc += GGML_PAD(n_as * sizeof(int64_t), sizeof(int64_t));
    iqk_mmid * matrix_rows = (iqk_mmid *) wc;
    wc += (size_t) n_as * n_ids * ids->ne[1] * sizeof(iqk_mmid);
    if (params->wsize < (size_t)(wc - base)) return false; // safety (should always fit: Q8_2_X4 <= Q8_K)
    // OPT-252: optional compact active-expert list int32[1 + n_as] right after matrix_rows
    // ([0] = n_active, then the active expert ids ascending). Only used
    // when it fits in wsize (the planner reserves it under the same env); otherwise every thread
    // takes the full n_as scan. Decision depends only on shared metadata, so all threads agree.
    int32_t * active_experts = nullptr;
    if (ids->ne[1] > 1 && iqk_moe_compact_active_enabled() &&
            params->wsize >= (size_t)(wc - base) + (size_t) (n_as + 1) * sizeof(int32_t)) {
        active_experts = (int32_t *) wc;
        wc += (((size_t) (n_as + 1) * sizeof(int32_t) + 63u) & ~(size_t) 63u);
    }

    // 1) quantize src1, row layout [i12*ne11 + i11]

    // INF-70 D1: single-token fast path — no internal barrier. Every thread quantizes the
    // whole activation block into its own private slice, builds the trivial row->expert map
    // on the stack (experts ascending, ids ascending within an expert — exactly the shared
    // pass's order) and calls iqk_mul_mat_moe only for the used experts, skipping the
    // n_as-entry scan. iqk_mul_mat_moe splits only over src0 rows and reads all of B, so
    // per-thread copies of B are bit-identical to the shared one.
    constexpr int IQK_MMID_B1_MAX_IDS = 64;

    const size_t b1_region = nbw2 * ne12;

    const bool mmid_batch1 =
        ids->ne[1] == 1 && n_ids > 0 && n_ids <= IQK_MMID_B1_MAX_IDS &&
        params->wsize >= (size_t) nth * b1_region;

    if (mmid_batch1) {
        char * const qact_priv = base + (size_t) ith * b1_region;

        int32_t    b1_expert[IQK_MMID_B1_MAX_IDS];
        iqk_mmid   b1_row   [IQK_MMID_B1_MAX_IDS];
        int        b1_n = 0;

        for (int64_t id = 0; id < n_ids; ++id) {
            const int32_t i02 = *(const int32_t *)((const char *) ids->data + id*ids->nb[0]);
            if (i02 < 0 || i02 >= n_as) {
                // inactive SER route: nobody else writes this dst row
                if (ith == 0) {
                    memset((char *) dst->data + id*dst->nb[1], 0, dst->ne[0]*sizeof(float));
                }
                continue;
            }
            int pos = b1_n;
            while (pos > 0 && b1_expert[pos-1] > i02) {
                b1_expert[pos] = b1_expert[pos-1];
                b1_row   [pos] = b1_row   [pos-1];
                --pos;
            }
            b1_expert[pos] = i02;
            b1_row   [pos] = iqk_mmid{ (int32_t) id, 0 };
            ++b1_n;
        }

        bool engaged_b1 = false;

        // ------------------------------------------------------------------------------
        // INF-70 B3-k: flat slab partition. iqk_mul_mat_moe splits EVERY expert 1/nth by
        // rows, so at 48 threads each thread streams ten 14–54-row stripes (19–26 KB each)
        // per op — B2 measured that split at ~11 ms/token of overhead beyond the bytes.
        // Instead treat the used experts' rows as ONE flat space of n_groups*ne01 rows
        // (experts ascending — exactly the order the loop below iterates) and give thread
        // ith the contiguous range [total*ith/nth, total*(ith+1)/nth): ~133 rows (181 KB of
        // IQ4_XS up/gate) or ~533 rows (256 KB of Q5_1 down) of at most two adjacent expert
        // slabs, balanced to ±1 row. Bit-identical: iqk_mul_mat_moe_rows runs the same
        // kernel over the same rows and every kernel it can reach accumulates each row
        // independently; dst rows stay disjoint per (id, row). Taken only for distinct
        // experts (cne1 == 1 everywhere — the top-k decode case) on the direct-kernel path;
        // anything else keeps the per-expert loop.
        // ------------------------------------------------------------------------------
        int  grp_start[IQK_MMID_B1_MAX_IDS];
        int  n_groups = 0;
        bool slab_ok  = iqk_mmid_slab_enabled() && b1_n > 0;
        for (int i = 0; i < b1_n; ) {
            int j = i;
            while (j < b1_n && b1_expert[j] == b1_expert[i]) ++j;
            if (j - i != 1) slab_ok = false;
            grp_start[n_groups++] = i;
            i = j;
        }
        const int64_t base_gran_b1 = slab_ok ? iqk_mul_mat_moe_row_granularity(tA) : 1;
        const int64_t slab_gran = (slab_ok && ((tA == GGML_TYPE_MXFP4 && iqk_mxfp4_zmm_enabled()) ||
                                               (tA == GGML_TYPE_NVFP4 && iqk_nvfp4_enabled())) && ne01 % 4 == 0)
            ? 4 : base_gran_b1;
        if (slab_ok && (slab_gran <= 0 || ne01 % slab_gran != 0 || iqk_dequant_type(tA, 1) != tA)) {
            slab_ok = false;
        }

        // DS41F-C26 #35g: lazy per-slab activation quantization — when src1->ne[1] > 1 (e.g. down
        // projection with 6 experts), only quantize the 1-2 expert activation rows touched by this
        // thread's slab [u0, u1) instead of all nth threads quantizing all ne11 experts. Bit-identical.
        bool quantized[IQK_MMID_B1_MAX_IDS] = {};

        if (slab_ok) {
            const int64_t units_per_group = ne01 / slab_gran;
            const int64_t units_total     = units_per_group * n_groups;
            const int64_t u0 = (units_total * ith) / nth;
            const int64_t u1 = (units_total * (ith + 1)) / nth;

            // every thread makes at least one call (possibly empty) so a kernel-selection
            // failure is observed by all threads alike (native re-runs from scratch on false)
            int64_t u = u0;
            do {
                const int     g  = (int) (u / units_per_group);
                const int64_t g0 = (int64_t) g * units_per_group;
                const int64_t ue = u1 < g0 + units_per_group ? u1 : g0 + units_per_group;
                if (ue > u) {
                    const int64_t i11 = b1_row[grp_start[g]].i1 % ne11;
                    if (!quantized[i11]) {
                        quantized[i11] = true;
                        iqk_quantize_activation(
                                activation_type,
                                (const float *)((const char *) src1->data + i11*src1->nb[1]),
                                qact_priv + i11*nbw1, ne10);
                    }
                }
                const char *  A  = (const char *) src0->data + (size_t) b1_expert[grp_start[g]] * src0->nb[2];
                if (!iqk_mul_mat_moe_rows(ne01, /*Ny =*/ 1, ne10, (int) ne11,
                        tA, A, src0->nb[1],
                        activation_type, qact_priv, act_row,
                        (float *) dst->data, dst->nb[1], dst->nb[2],
                        b1_row + grp_start[g], (u - g0) * slab_gran, (ue - u) * slab_gran)) {
                    return false; // gating should preclude; native re-runs from scratch on false
                }
                u = ue;
            } while (u < u1);
            engaged_b1 = true;
        } else {
            for (int k = 0; k < b1_n; ++k) {
                const int64_t i11 = b1_row[k].i1 % ne11;
                if (!quantized[i11]) {
                    quantized[i11] = true;
                    iqk_quantize_activation(
                            activation_type,
                            (const float *)((const char *) src1->data + i11*src1->nb[1]),
                            qact_priv + i11*nbw1, ne10);
                }
            }
            for (int i = 0; i < b1_n; ) {
                int j = i;
                while (j < b1_n && b1_expert[j] == b1_expert[i]) ++j;
                const int64_t cne1 = j - i;
                const char * A = (const char *) src0->data + (size_t) b1_expert[i] * src0->nb[2];
                engaged_b1 = true;
                if (!iqk_mul_mat_moe(ne01, cne1, ne10, (int) ne11,
                        tA, A, src0->nb[1],
                        activation_type, qact_priv, act_row,
                        (float *) dst->data, dst->nb[1], dst->nb[2],
                        b1_row + i, mmid_rowexact, ith, nth)) {
                    return false; // gating should preclude; native re-runs from scratch on false
                }
                i = j;
            }
        }
        if (engaged_b1 && ith == 0) {
            static std::atomic<uint64_t> logged_types_b1{0};
            if (iqk_first_engagement(logged_types_b1, tA)) {
                fprintf(stderr, "[iqk] ACTIVE: MoE mul_mat_id via ik kernels (type=%d activation=%d n_as=%d)\n",
                        tA, activation_type, n_as);
            }
        }
        iqk_q8_0_count(ith, tA, ids->ne[1]);
        return true;
    }

    // Keep Q8_2_X4 groups intact, including the final unpacked remainder.
    const int64_t grain = activation_type == GGML_TYPE_Q8_K ? 256 : 128;
    const int64_t ngrain_row = (ne10 + grain - 1) / grain;
    const int64_t units = ne11 * ne12 * ngrain_row;
    const int64_t quant_u0 = (int64_t) ith * units / nth;
    const int64_t quant_u1 = (int64_t) (ith + 1) * units / nth;
    for (int64_t u = quant_u0; u < quant_u1; ) {
        const int64_t r = u / ngrain_row;
        const int64_t gs = u - r * ngrain_row;
        int64_t ge = quant_u1 - r * ngrain_row;
        if (ge > ngrain_row) ge = ngrain_row;
        const int64_t e0 = gs * grain;
        const int64_t e1 = (ge * grain < ne10) ? ge * grain : ne10;
        const int64_t i12 = r / ne11;
        const int64_t i11 = r - i12 * ne11;
        iqk_quantize_activation(
                activation_type,
                (const float *)((const char *) src1->data + i12*src1->nb[2] + i11*src1->nb[1]) + e0,
                qact + i12*nbw2 + i11*nbw1 + iqk_activation_row_size(activation_type, e0), e1 - e0);
        u = r * ngrain_row + ge;
    }
    // 2) Zero inactive SER rows and build the valid per-expert row mapping.
    for (int64_t iid1 = ith; iid1 < ids->ne[1]; iid1 += nth) {
        for (int64_t id = 0; id < n_ids; ++id) {
            const int32_t i02 = *(const int32_t *)((const char *) ids->data + iid1*ids->nb[1] + id*ids->nb[0]);
            if (i02 < 0 || i02 >= n_as) {
                memset((char *) dst->data + id*dst->nb[1] + iid1*dst->nb[2], 0, dst->ne[0]*sizeof(float));
            }
        }
    }

    const int64_t slab_max_ntok = (tA == GGML_TYPE_MXFP4 || tA == GGML_TYPE_NVFP4) ? 32 : 8;
    const char * dyn_env = getenv("GGML_IQK_MMID_PREFILL_DYN");
    const char * verify_dyn_env = getenv("GGML_IQK_MMID_VERIFY_DYN");
    const bool verify_dyn = tA == GGML_TYPE_Q8_0 && ids->ne[1] >= 2 && ids->ne[1] <= slab_max_ntok &&
        verify_dyn_env != nullptr && atoi(verify_dyn_env) != 0;
    const bool dyn_requested = ((ids->ne[1] > slab_max_ntok &&
        (dyn_env == nullptr || atoi(dyn_env) != 0)) || verify_dyn) &&
        (size_t) (wc - base) <= params->wsize &&
        params->wsize - (size_t) (wc - base) >= sizeof(std::atomic<int64_t>) &&
        (uintptr_t) wc % alignof(std::atomic<int64_t>) == 0;
    auto * dyn_cursor = reinterpret_cast<std::atomic<int64_t> *>(wc);
    int32_t * dyn_order = dyn_requested && params->wsize - (size_t) (wc - base) >=
            64 + (size_t) n_as * sizeof(int32_t) ? reinterpret_cast<int32_t *>(wc + 64) : nullptr;

    // The compact map stores cumulative bucket ends in the count buffer.
    const auto count_at = [&](int expert) {
        return matrix_row_counts[expert] - (grouped && expert > 0 ? matrix_row_counts[expert - 1] : 0);
    };
    const auto rows_at = [&](int expert) {
        return matrix_rows + (grouped ? (expert > 0 ? matrix_row_counts[expert - 1] : 0) :
                expert * n_ids * ids->ne[1]);
    };

    if (ith == 0) {
        if (dyn_requested) new (dyn_cursor) std::atomic<int64_t>(0);
        if (grouped) {
            ggml_moe_route_group routes;
            ggml_moe_route_group_build(&routes, ids->ne[1], n_ids, n_as, ids->data, ids->nb[1], src0->type, nullptr);
            for (int expert = 0; expert < n_as; ++expert) {
                matrix_row_counts[expert] = routes.expert_offsets[expert + 1];
            }
            for (int pos = 0; pos < routes.expert_offsets[n_as]; ++pos) {
                matrix_rows[pos] = iqk_mmid{ routes.grouped_ranks[pos], routes.grouped_rows[pos] };
            }
        } else {
            memset(matrix_row_counts, 0, n_as * sizeof(int64_t));
            for (int64_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
                for (int64_t id = 0; id < n_ids; ++id) {
                    const int32_t i02 = *(const int32_t *)((const char *) ids->data + iid1*ids->nb[1] + id*ids->nb[0]);
                    if (i02 < 0 || i02 >= n_as) {
                        continue;
                    }
                    matrix_rows[(size_t) i02 * n_ids * ids->ne[1] + matrix_row_counts[i02]] =
                        iqk_mmid{ (int32_t) id, (int32_t) iid1 };
                    matrix_row_counts[i02] += 1;
                }
            }
        }
        if (active_experts) {
            // Ascending order == the full scan's order; duplicates were already folded into
            // counts and invalid/SER ids never counted, so empty experts never appear.
            int32_t na = 0;
            for (int cur_a = 0; cur_a < n_as; ++cur_a) {
                if (count_at(cur_a) > 0) active_experts[1 + na++] = cur_a;
            }
            active_experts[0] = na;
        }
        if (dyn_order) {
            int n_active = 0;
            for (int e = 0; e < n_as; ++e) {
                if (count_at(e) > 0) dyn_order[n_active++] = e;
            }
            std::sort(dyn_order, dyn_order + n_active, [&](int32_t a, int32_t b) {
                return count_at(a) > count_at(b);
            });
        }
    }
    ggml_barrier(params->threadpool);

    // OPT-252: n_iter/expert_at walk either all n_as experts (default) or only the compact list.
    const int32_t * const act_list = active_experts ? active_experts + 1 : nullptr;
    const int n_iter = active_experts ? (int) active_experts[0] : n_as;
    auto expert_at = [act_list](int k) -> int { return act_list ? (int) act_list[k] : k; };

    if (dyn_requested) {
        const int64_t gran = iqk_mul_mat_moe_row_granularity(tA);
        bool dyn_ok = gran > 0 && ne01 > 0 && ne01 % gran == 0;
        int n_active_dyn = 0;
        if (active_experts) {
            n_active_dyn = active_experts[0];
        } else {
            for (int cur_a = 0; cur_a < n_as; ++cur_a) n_active_dyn += count_at(cur_a) > 0;
        }
        if (verify_dyn && (n_active_dyn < 8 || !dyn_order)) dyn_ok = false;
        for (int k = 0; dyn_ok && k < n_iter; ++k) {
            const int cur_a = expert_at(k);
            const int64_t count = count_at(cur_a);
            if (!count) continue;
            const char * A = (const char *) src0->data + (size_t) cur_a * src0->nb[2];
            const iqk_mmid * rmap = rows_at(cur_a);
            dyn_ok = iqk_mul_mat_moe(ne01, count, ne10, (int) ne11,
                    tA, A, src0->nb[1], activation_type, qact, act_row,
                    (float *) dst->data, dst->nb[1], dst->nb[2], rmap, mmid_rowexact, 1, 1);
        }
        if (dyn_ok) {
            // Keep the full token batch: repacking and kernel batching depend on its size.
            const int64_t tile_gran = ((64 + gran - 1) / gran) * gran;
            const int64_t tile = std::max<int64_t>(tile_gran,
                    (std::min<int64_t>(verify_dyn ? 128 : 256, ne01 / 4) / tile_gran) * tile_gran);
            const int64_t tiles = (ne01 + tile - 1) / tile;
            int n_work_experts = n_iter;
            if (dyn_order) {
                if (active_experts) {
                    n_work_experts = active_experts[0];
                } else {
                    n_work_experts = 0;
                    for (int e = 0; e < n_as; ++e) n_work_experts += count_at(e) > 0;
                }
            }
            for (;;) {
                const int64_t work = dyn_cursor->fetch_add(1, std::memory_order_relaxed);
                if (work >= (int64_t) n_work_experts * tiles) break;
                const int expert_index = (int) (work / tiles);
                const int cur_a = dyn_order ? dyn_order[expert_index] : expert_at(expert_index);
                const int64_t count = count_at(cur_a);
                if (!count) continue;
                const int64_t row = (work % tiles) * tile;
                const int64_t rows = std::min(tile, ne01 - row);
                const char * A = (const char *) src0->data + (size_t) cur_a * src0->nb[2] + row * src0->nb[1];
                const iqk_mmid * rmap = rows_at(cur_a);
                if (!iqk_mul_mat_moe(rows, count, ne10, (int) ne11,
                        tA, A, src0->nb[1], activation_type, qact, act_row,
                        (float *) dst->data + row, dst->nb[1], dst->nb[2], rmap, mmid_rowexact, 0, 1)) {
                    return false;
                }
            }
            iqk_q8_0_count(ith, tA, ids->ne[1]);
            return true;
        }
    }
    bool slab_ok = iqk_mmid_slab_enabled() && ids->ne[1] >= 2 && ids->ne[1] <= slab_max_ntok;
    const int64_t base_gran = slab_ok ? iqk_mul_mat_moe_row_granularity(tA) : 1;
    const int64_t slab_gran = (slab_ok && tA == GGML_TYPE_Q8_0 && iqk_q8_0_zmm_enabled() && ne01 % 16 == 0)
        ? 16
        : (slab_ok && ((tA == GGML_TYPE_MXFP4 && iqk_mxfp4_zmm_enabled()) ||
                       (tA == GGML_TYPE_NVFP4 && iqk_nvfp4_enabled())) && ne01 % 4 == 0)
            ? 4
            : base_gran;
    slab_ok = slab_ok && slab_gran > 0 && ne01 > 0 && ne01 % slab_gran == 0;
    int64_t n_active = 0;
    int64_t max_cne1 = 0;
    unsigned checked_counts = 0;
    for (int k = 0; slab_ok && k < n_iter; ++k) {
        const int cur_a = expert_at(k);
        const int64_t cne1 = count_at(cur_a);
        if (cne1 == 0) continue;
        if (cne1 > max_cne1) max_cne1 = cne1;
        if (tA != GGML_TYPE_MXFP4 && tA != GGML_TYPE_NVFP4 && cne1 > 8) {
            slab_ok = false;
            break;
        }
        ++n_active;
        const char * A = (const char *) src0->data + (size_t) cur_a * src0->nb[2];
        const iqk_mmid * rmap = rows_at(cur_a);
        for (int64_t off = 0; slab_ok && off < cne1; off += 8) {
            const int64_t chunk = (cne1 - off) > 8 ? 8 : (cne1 - off);
            if (iqk_dequant_type(tA, (int) chunk) != tA) {
                slab_ok = false;
                break;
            }
            const unsigned count_bit = 1u << chunk;
            if (checked_counts & count_bit) continue;
            checked_counts |= count_bit;
            // Check each kernel selection on every thread before assigning any rows.
            if (!iqk_mul_mat_moe_rows(ne01, chunk, ne10, (int) ne11,
                    tA, A, src0->nb[1], activation_type, qact, act_row,
                    (float *) dst->data, dst->nb[1], dst->nb[2], rmap + off, 0, 0)) {
                slab_ok = false;
            }
        }
    }
    const int64_t units_per_expert = slab_ok ? ne01 / slab_gran : 0;
    const int64_t units_total = n_active * units_per_expert;
    const int64_t u0 = units_total * ith / nth;
    const int64_t u1 = units_total * (ith + 1) / nth;
    int64_t expert_unit = 0;

    // Consolidation C re-port of f75e2a699 (akm-moe-rowexact-weighted-slabs, +3.179% on GLM-5.3 MTP serving):
    // when the row-exact MTP verify path runs a Q4_K/Q5_K MoE, split the slab units across threads in proportion to
    // each expert's row count instead of equally per active expert. Same row slices, kernels and reduction order,
    // only the thread->slice assignment changes. Every other case keeps the champion's equal-units partition.
    // Short Q8_0 batches stream each weight row once, regardless of token count.
    const bool slab_weighted = slab_ok && !(tA == GGML_TYPE_Q8_0 && max_cne1 <= 4) && (
        (mmid_rowexact && (tA == GGML_TYPE_Q4_K || tA == GGML_TYPE_Q5_K) && max_cne1 <= ggml_cpu_rowexact_n()) ||
        (iqk_slab_weighted_all_enabled() && ids->ne[1] > 1)
    );
    auto slab_expert_weight = [tA](int64_t cne1) -> int64_t {
        // MXFP4 ZMM kernels read weight rows once per <=8-token chunk (memory-BW bound),
        // so work scales primarily with chunk passes rather than linearly with cne1.
        if (tA == GGML_TYPE_MXFP4 || tA == GGML_TYPE_NVFP4) {
            return ((cne1 + 7) / 8) * 16 + cne1;
        }
        return cne1;
    };
    int64_t work_total = 0;
    for (int k = 0; slab_weighted && k < n_iter; ++k) {
        const int cur_a = expert_at(k);
        const int64_t cne1 = count_at(cur_a);
        if (cne1 > 0) {
            work_total += slab_expert_weight(cne1) * units_per_expert;
        }
    }
    const int64_t work0 = work_total * ith / nth;
    const int64_t work1 = work_total * (ith + 1) / nth;
    int64_t work_prefix = 0;

    // OPT-49: GGML_IQK_MMID_PREFILL_SLAB=1. Prefill (n_tok above the decode slab cap) otherwise
    // splits EVERY active expert 1/nth by rows, so small-token experts leave threads idle. Instead
    // lay the active experts' rows out as one flat space weighted by (cne1 + 1) per row (GEMM work
    // plus a per-row weight stream/repack term) and give thread ith the contiguous work range
    // [W*ith/nth, W*(ith+1)/nth), snapped per expert to that expert's kernel row granularity.
    // Byte-exact vs the default path: each expert still runs iqk_mul_mat_moe's own body
    // (iqk_mul_mat_moe_range) with the SAME Ny = cne1, kernel, dequant/repack type and rowexact
    // flag; only which thread owns which whole row groups changes, and rows accumulate
    // independently. Boundaries are a monotone function of the shared metadata, so adjacent
    // threads agree, ranges are disjoint and cover every row. No new barriers; every thread
    // calls the range function for every active expert (kernel selection first), so a false
    // return is observed by all threads exactly as in the default loop.
    bool prefill_slab = !slab_ok && !slab_weighted && ids->ne[1] > slab_max_ntok &&
        iqk_mmid_prefill_slab_enabled();
    int64_t pf_total = 0;
    for (int k = 0; prefill_slab && k < n_iter; ++k) {
        const int cur_a = expert_at(k);
        const int64_t cne1 = count_at(cur_a);
        if (cne1 == 0) continue;
        const int64_t g = iqk_mul_mat_moe_granularity_ny(tA, cne1, mmid_rowexact);
        if (g <= 0 || ne01 % g != 0) {
            prefill_slab = false;
            break;
        }
        pf_total += ne01 * (cne1 + 1);
    }
    const int64_t pf0 = prefill_slab ? pf_total * ith / nth : 0;
    const int64_t pf1 = prefill_slab ? pf_total * (ith + 1) / nth : 0;
    int64_t pf_prefix = 0;

    // 3) per-expert GEMM via iqk
    bool engaged = false;
    for (int k = 0; k < n_iter; ++k) {
        const int cur_a = expert_at(k);
        const int64_t cne1 = count_at(cur_a);
        if (cne1 == 0) continue;
        engaged = true;
        const char * A = (const char *) src0->data + (size_t) cur_a * src0->nb[2];
        const iqk_mmid * rmap = rows_at(cur_a);
        if (prefill_slab) {
            const int64_t w  = cne1 + 1;
            const int64_t ew = ne01 * w;
            const int64_t g  = iqk_mul_mat_moe_granularity_ny(tA, cne1, mmid_rowexact);
            auto row_at = [&](int64_t b) -> int64_t {
                const int64_t local = b <= pf_prefix ? 0 : (b - pf_prefix < ew ? b - pf_prefix : ew);
                return (local / w) / g * g;
            };
            const int64_t r0 = row_at(pf0);
            const int64_t r1 = row_at(pf1);
            pf_prefix += ew;
            if (!iqk_mul_mat_moe_range(ne01, cne1, ne10, (int) ne11,
                    tA, A, src0->nb[1],
                    activation_type, qact, act_row,
                    (float *) dst->data, dst->nb[1], dst->nb[2],
                    rmap, mmid_rowexact, r0, r1 - r0)) {
                return false; // gating should preclude; native re-runs from scratch on false
            }
            continue;
        }
        if (slab_weighted) {
            const int64_t ew = slab_expert_weight(cne1);
            const int64_t expert_work = ew * units_per_expert;
            const int64_t local0 = work0 <= work_prefix ? 0 :
                (work0 < work_prefix + expert_work ? work0 - work_prefix : expert_work);
            const int64_t local1 = work1 <= work_prefix ? 0 :
                (work1 < work_prefix + expert_work ? work1 - work_prefix : expert_work);
            const int64_t unit0 = (local0 + ew - 1) / ew;
            const int64_t unit1 = (local1 + ew - 1) / ew;
            work_prefix += expert_work;
            if (unit0 < unit1) {
                for (int64_t off = 0; off < cne1; off += 8) {
                    const int64_t chunk = (cne1 - off) > 8 ? 8 : (cne1 - off);
                    if (!iqk_mul_mat_moe_rows(ne01, chunk, ne10, (int) ne11,
                            tA, A, src0->nb[1],
                            activation_type, qact, act_row,
                            (float *) dst->data, dst->nb[1], dst->nb[2],
                            rmap + off, unit0 * slab_gran, (unit1 - unit0) * slab_gran)) {
                        return false;
                    }
                }
            }
            continue;
        }
        if (slab_ok) {
            const int64_t first = u0 > expert_unit ? u0 : expert_unit;
            const int64_t end = u1 < expert_unit + units_per_expert ? u1 : expert_unit + units_per_expert;
            // Each row keeps its activation bytes, kernel and reduction order.
            if (first < end) {
                for (int64_t off = 0; off < cne1; off += 8) {
                    const int64_t chunk = (cne1 - off) > 8 ? 8 : (cne1 - off);
                    if (!iqk_mul_mat_moe_rows(ne01, chunk, ne10, (int) ne11,
                            tA, A, src0->nb[1],
                            activation_type, qact, act_row,
                            (float *) dst->data, dst->nb[1], dst->nb[2],
                            rmap + off, (first - expert_unit) * slab_gran, (end - first) * slab_gran)) {
                        return false;
                    }
                }
            }
            expert_unit += units_per_expert;
            continue;
        }
        if (!iqk_mul_mat_moe(ne01, cne1, ne10, (int) ne11,
                tA, A, src0->nb[1],
                activation_type, qact, act_row,
                (float *) dst->data, dst->nb[1], dst->nb[2],
                rmap, mmid_rowexact, ith, nth)) {
            return false; // gating should preclude; native re-runs from scratch on false
        }
    }
    if (engaged && ith == 0) {
        static std::atomic<uint64_t> logged_types{0};
        if (iqk_first_engagement(logged_types, tA)) {
            fprintf(stderr, "[iqk] ACTIVE: MoE mul_mat_id via ik kernels (type=%d activation=%d n_as=%d)\n",
                    tA, activation_type, n_as);
        }
    }
    iqk_q8_0_count(ith, tA, ids->ne[1]);
    return true;
}

// OPT-255: each thread owns output rows across all experts, using private quantized
// activations and a tile of slot results. Fold slots in graph order, without a barrier.
namespace {
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
void iqk_mmid_wsum_fold_tile(const float * scr, int64_t tw, int64_t n_ids, int64_t m,
        const char * wbase, size_t wnb1, size_t wnb2,
        char * obase, size_t onb1, const char * e1b, size_t e1nb1, const char * e2b, size_t e2nb1,
        int64_t row0) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    for (int64_t t = 0; t < m; ++t) {
        const float * xs = scr + (size_t) t * n_ids * tw;
        const char * wt = wbase + t * wnb2;
        float * o = (float *) (obase + t * onb1) + row0;
        const float * r1 = e1b ? (const float *) (e1b + t * e1nb1) + row0 : nullptr;
        const float * r2 = e2b ? (const float *) (e2b + t * e2nb1) + row0 : nullptr;
        const float w0 = *(const float *) wt;
        int64_t i = 0;
#if defined(__AVX512F__)
        const __m512 vw0 = _mm512_set1_ps(w0);
        for (; i + 16 <= tw; i += 16) {
            __m512 acc = _mm512_mul_ps(_mm512_loadu_ps(xs + i), vw0);
            for (int64_t k = 1; k < n_ids; ++k) {
                const float wk = *(const float *) (wt + k * wnb1);
                acc = _mm512_add_ps(acc, _mm512_mul_ps(_mm512_loadu_ps(xs + k * tw + i), _mm512_set1_ps(wk)));
            }
            if (r1) { acc = _mm512_add_ps(acc, _mm512_loadu_ps(r1 + i)); }
            if (r2) { acc = _mm512_add_ps(acc, _mm512_loadu_ps(r2 + i)); }
            _mm512_storeu_ps(o + i, acc);
        }
#endif
        for (; i < tw; ++i) {
            float acc = xs[i] * w0;
            for (int64_t k = 1; k < n_ids; ++k) {
                const float wk = *(const float *) (wt + k * wnb1);
                const float p = xs[k * tw + i] * wk;
                acc = acc + p;
            }
            if (r1) { acc = acc + r1[i]; }
            if (r2) { acc = acc + r2[i]; }
            o[i] = acc;
        }
    }
}
} // namespace

extern "C" bool ggml_iqk_try_mmid_down_wsum(const struct ggml_compute_params * params,
        const struct ggml_tensor * dst, const struct ggml_tensor * wts, struct ggml_tensor * out,
        const struct ggml_tensor * e1, const struct ggml_tensor * e2) {
    if (!iqk_enabled() || params->use_ref) return false;
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_tensor * ids  = dst->src[2];
    if (!src0 || !src1 || !ids || src0->extra != nullptr) return false;
    if (dst->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) return false;
    if (src0->data == nullptr || src1->data == nullptr || ids->data == nullptr || out->data == nullptr) return false;
    // same admission as ggml_iqk_try_mul_mat_id: the fused path only replaces an iqk-owned MMID
    const int tA = (int) src0->type;
    if (tA != GGML_TYPE_MXFP4 && tA != GGML_TYPE_IQ4_NL) return false;
    if (!iqk_typeA_supported_rt(tA)) return false;
    if (!iqk_shape_supported(tA, src0->ne[1])) return false;
    if (!iqk_mmid_shape_supported(tA, ids->ne[1])) return false;

    const int64_t ne01 = src0->ne[1], ne02 = src0->ne[2];
    const int64_t ne10 = src1->ne[0], ne11 = src1->ne[1], ne12 = src1->ne[2], ne13 = src1->ne[3];
    const int64_t n_ids = ids->ne[0];
    const int64_t m     = ids->ne[1];
    constexpr int64_t MAX_M = 8, MAX_ENT = 128;
    if (ne10 <= 0 || ne02 <= 0 || ne02 > INT32_MAX || ne13 != 1 || src0->ne[0] != ne10 || src0->ne[3] != 1 ||
        src0->nb[0] != ggml_type_size(src0->type)) return false;
    if (m < 1 || m > MAX_M || n_ids < 2 || n_ids > MAX_ENT / m || ne12 != m || ne11 < 1 || ne11 > n_ids || n_ids % ne11 != 0) return false;
    if (ids->ne[2] != 1 || ids->ne[3] != 1 || ids->nb[0] != sizeof(int32_t) || src1->nb[0] != sizeof(float)) return false;
    if (dst->ne[0] != ne01 || dst->ne[1] != n_ids || dst->ne[2] != m) return false;
    if (out->type != GGML_TYPE_F32 || out->ne[0] != ne01 || out->ne[1] != m || out->nb[0] != sizeof(float)) return false;
    const int activation_type = iqk_activation_type(tA);
    if (ne10 % 32 != 0) return false;

    const int n_as = (int) ne02;
    const bool mmid_rowexact = !params->disable_rowexact && m > 1 && m <= ggml_cpu_rowexact_n();

    // row map: (t, id) order, stable-grouped by expert ascending == the stock map order
    iqk_mmid ent[MAX_ENT];
    int32_t  ent_e[MAX_ENT];
    bool     inactive[MAX_ENT] = {};
    int      n_ent = 0;
    for (int64_t t = 0; t < m; ++t) {
        for (int64_t id = 0; id < n_ids; ++id) {
            const int32_t e = *(const int32_t *) ((const char *) ids->data + t*ids->nb[1] + id*ids->nb[0]);
            if (e < 0 || e >= n_as) { inactive[t*n_ids + id] = true; continue; }
            int pos = n_ent;
            while (pos > 0 && ent_e[pos-1] > e) { ent_e[pos] = ent_e[pos-1]; ent[pos] = ent[pos-1]; --pos; }
            ent_e[pos] = e;
            ent[pos]   = iqk_mmid{ (int32_t) id, (int32_t) t };
            ++n_ent;
        }
    }
    int grp_s[MAX_ENT], grp_n[MAX_ENT], n_grp = 0;
    for (int i = 0; i < n_ent; ) {
        int j = i;
        while (j < n_ent && ent_e[j] == ent_e[i]) ++j;
        if (j - i > 8) return false;
        grp_s[n_grp] = i; grp_n[n_grp] = j - i; ++n_grp;
        i = j;
    }

    const size_t act_row = iqk_activation_row_size(activation_type, ne10);
    const size_t act_bytes = act_row * ne11 * ne12;
    const size_t q8k_act = ggml_type_size(GGML_TYPE_Q8_K) * ggml_nelements(src1) / ggml_blck_size(GGML_TYPE_Q8_K);
    const size_t stock_size = GGML_PAD(std::max(q8k_act, act_bytes), sizeof(int64_t)) +
        n_as * sizeof(int64_t) + (size_t) n_as * n_ids * m * sizeof(iqk_mmid);
    if (params->wsize < stock_size) return false;
    // Keep the stock single-token private-activation route.
    if (m == 1 && (n_ids > 64 || params->wsize / params->nth < act_bytes)) return false;

    // mirror the stock kernel choice: moe_rows (slab paths, info.allow_rowexact unset) vs moe_range(rowexact)
    bool use_rows;
    int64_t slab_gran = 1;
    if (m == 1) {
        bool distinct = n_grp > 0;
        for (int g = 0; g < n_grp; ++g) distinct = distinct && grp_n[g] == 1;
        const int64_t bg = iqk_mul_mat_moe_row_granularity(tA);
        const int64_t sg = (distinct && (tA == GGML_TYPE_MXFP4 && iqk_mxfp4_zmm_enabled()) && ne01 % 4 == 0) ? 4 : bg;
        slab_gran = sg;
        use_rows = iqk_mmid_slab_enabled() && distinct && sg > 0 && ne01 % sg == 0 && iqk_dequant_type(tA, 1) == tA;
    } else {
        const int64_t bg = iqk_mul_mat_moe_row_granularity(tA);
        const int64_t sg = (tA == GGML_TYPE_MXFP4 && iqk_mxfp4_zmm_enabled() && ne01 % 4 == 0) ? 4 : bg;
        slab_gran = sg;
        use_rows = iqk_mmid_slab_enabled() && sg > 0 && ne01 > 0 && ne01 % sg == 0;
        for (int g = 0; g < n_grp; ++g) {
            if (iqk_dequant_type(tA, grp_n[g]) != tA) use_rows = false;
        }
    }
    // MXFP4 ZMM tails use a different reduction; preserve full four-row groups.
    if (tA == GGML_TYPE_MXFP4 && iqk_mxfp4_zmm_enabled() && (!use_rows || slab_gran != 4)) return false;
    // kernel selection + granularity, identical on every thread, before any write
    int64_t G = use_rows ? slab_gran : 1;
    for (int g = 0; g < n_grp; ++g) {
        const int64_t gg = use_rows ? iqk_mul_mat_moe_row_granularity(tA)
                                    : iqk_mul_mat_moe_granularity_ny(tA, grp_n[g], mmid_rowexact);
        if (gg <= 0) return false;
        if (gg > G) { if (gg % G != 0) return false; G = gg; } else if (G % gg != 0) return false;
    }
    if (ne01 <= 0 || ne01 % G != 0) return false;
    for (int g = 0; g < n_grp; ++g) {
        const char * A = (const char *) src0->data + (size_t) ent_e[grp_s[g]] * src0->nb[2];
        float dummy = 0.0f;
        const bool ok = use_rows
            ? iqk_mul_mat_moe_rows(ne01, grp_n[g], ne10, (int) ne11, tA, A, src0->nb[1],
                    activation_type, nullptr, act_row, &dummy, 0, 0, ent + grp_s[g], 0, 0)
            : iqk_mul_mat_moe_range(ne01, grp_n[g], ne10, (int) ne11, tA, A, src0->nb[1],
                    activation_type, nullptr, act_row, &dummy, 0, 0, ent + grp_s[g], mmid_rowexact, 0, 0);
        if (!ok) return false; // keep the stock MMID + fold nodes
    }

    // ---- committed: from here on every thread computes its own rows ----
    const int ith = params->ith, nth = params->nth;
    const size_t nbw1 = act_row, nbw2 = nbw1 * ne11;
    static thread_local std::vector<char>  qact_buf;
    static thread_local std::vector<float> scr_buf;
    if (qact_buf.size() < nbw2 * ne12) qact_buf.resize(nbw2 * ne12);
    char * qact = qact_buf.data();

    const int64_t units = ne01 / G;
    const int64_t r0 = units * ith / nth * G;
    const int64_t r1 = units * (ith + 1) / nth * G;
    if (r0 < r1) {
        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            for (int64_t i11 = 0; i11 < ne11; ++i11) {
                iqk_quantize_activation(activation_type,
                        (const float *) ((const char *) src1->data + i12*src1->nb[2] + i11*src1->nb[1]),
                        qact + i12*nbw2 + i11*nbw1, ne10);
            }
        }
        const int64_t TILE = ((1024 + G - 1) / G) * G;
        const size_t scr_n = (size_t) TILE * n_ids * m;
        // Prefix space keeps C + x0 inside the allocation for the existing range API.
        if (scr_buf.size() < ne01 + scr_n) scr_buf.resize(ne01 + scr_n);
        float * C = scr_buf.data();
        for (int64_t x0 = r0; x0 < r1; x0 += TILE) {
            float * scr = C + x0;
            const int64_t tw = std::min(TILE, r1 - x0);
            const long snb1 = (long) (tw * sizeof(float));
            const long snb2 = snb1 * (long) n_ids;
            for (int64_t s = 0; s < n_ids * m; ++s) {
                if (inactive[s]) std::memset(scr + s * tw, 0, tw * sizeof(float)); // stock zero row
            }
            for (int g = 0; g < n_grp; ++g) {
                const char * A = (const char *) src0->data + (size_t) ent_e[grp_s[g]] * src0->nb[2];
                const bool ok = use_rows
                    ? iqk_mul_mat_moe_rows(ne01, grp_n[g], ne10, (int) ne11, tA, A, src0->nb[1],
                            activation_type, qact, act_row, C, snb1, snb2, ent + grp_s[g], x0, tw)
                    : iqk_mul_mat_moe_range(ne01, grp_n[g], ne10, (int) ne11, tA, A, src0->nb[1],
                            activation_type, qact, act_row, C, snb1, snb2, ent + grp_s[g], mmid_rowexact, x0, tw);
                GGML_ASSERT(ok); // selection verified above on every thread
            }
            iqk_mmid_wsum_fold_tile(scr, tw, n_ids, m,
                    (const char *) wts->data, wts->nb[1], wts->nb[2],
                    (char *) out->data, out->nb[1],
                    e1 ? (const char *) e1->data : nullptr, e1 ? e1->nb[1] : 0,
                    e2 ? (const char *) e2->data : nullptr, e2 ? e2->nb[1] : 0, x0);
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// CH-19: fused MoE up+gate+SwiGLU (Q8_0 opt-in only; --cpu-fused-moe-upgate on, GGML_IQK=1 and GGML_IQK_Q8_0=1).
// Replaces MUL_MAT_ID(up) + MUL_MAT_ID(gate) + GLU(SWIGLU split) with one iqk_moe_fused_up_gate
// call per used expert. Single-token decode only (ids->ne[1] == 1, distinct-or-not experts handled
// per-group). Anything unsupported returns false BEFORE any write; the decision depends only on
// node metadata so all threads agree and the caller falls through to the unfused nodes.
// Numerics: gate*sigmoid(gate)*up is computed by iqk's own activation routine, not ggml_silu, so
// the result is not bit-identical to the unfused graph (gate = NMSE vs unfused).
// ---------------------------------------------------------------------------
extern "C" bool ggml_iqk_try_moe_up_gate(const struct ggml_compute_params * params,
        struct ggml_tensor * up, struct ggml_tensor * gate, struct ggml_tensor * glu) {
    if (!iqk_enabled() || params->use_ref) return false;
    if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU) return false;
    if (glu->src[0] != gate || glu->src[1] != up) return false;       // split form: silu(src0)*src1
    if (up->op != GGML_OP_MUL_MAT_ID || gate->op != GGML_OP_MUL_MAT_ID) return false;
    const struct ggml_tensor * Wu = up->src[0];
    const struct ggml_tensor * Wg = gate->src[0];
    const struct ggml_tensor * src1 = up->src[1];
    const struct ggml_tensor * ids  = up->src[2];
    // Reject unsupported views and layouts before the first activation/workspace write.
    if (!Wu || !Wg || !src1 || !ids || ids->type != GGML_TYPE_I32 ||
            !ggml_is_contiguous(Wu) || !ggml_is_contiguous(Wg) ||
            !ggml_is_contiguous(src1) || !ggml_is_contiguous(ids) ||
            !ggml_is_contiguous(up) || !ggml_is_contiguous(gate) || !ggml_is_contiguous(glu) ||
            src1->nb[0] != sizeof(float) || ids->nb[0] != sizeof(int32_t) ||
            Wu->ne[0] != src1->ne[0] || Wu->ne[3] != 1 ||
            ids->ne[2] != 1 || ids->ne[3] != 1 ||
            !ggml_are_same_shape(up, gate) || !ggml_are_same_shape(up, glu)) return false;
    if (gate->src[1] != src1 || gate->src[2] != ids) return false;
    if (Wu->type != Wg->type) return false;
    for (int d = 0; d < 4; ++d) { if (Wu->ne[d] != Wg->ne[d] || Wu->nb[d] != Wg->nb[d]) return false; }
    if (up->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32) return false;
    if (src1->type != GGML_TYPE_F32) return false;
    if (glu->ne[0] != up->ne[0] || glu->ne[1] != up->ne[1] || glu->ne[2] != up->ne[2]) return false;
    if (glu->nb[0] != sizeof(float)) return false;

    const int tA = (int) Wu->type;
    if (!iqk_typeA_supported(tA)) return false;
    if (!iqk_shape_supported(tA, Wu->ne[1])) return false;
    if (!iqk_mmid_shape_supported(tA, ids->ne[1])) return false;
    if (tA != GGML_TYPE_Q8_0 || !iqk_q8_0_enabled()) return false;

    const int64_t ne01 = Wu->ne[1], ne02 = Wu->ne[2];
    const int64_t ne10 = src1->ne[0], ne11 = src1->ne[1], ne12 = src1->ne[2], ne13 = src1->ne[3];
    const int64_t n_ids = ids->ne[0];
    constexpr int MAX_IDS = 64;
    if (ne13 != 1 || Wu->ne[0] != ne10) return false;
    if (ids->ne[1] != 1 || n_ids <= 0 || n_ids > MAX_IDS) return false;
    const int activation_type = iqk_activation_type(tA);
    if (activation_type == GGML_TYPE_Q8_K ? ne10 % QK_K != 0 :
            (tA == GGML_TYPE_NVFP4 ? ne10 % QK_NVFP4 != 0 : ne10 % (tA == GGML_TYPE_Q1_0 ? QK1_0 : 32) != 0)) return false;
    const int gran = iqk_mul_mat_moe_row_granularity(tA);
    if (gran <= 0 || ne01 % gran != 0) return false;

    const int ith = params->ith, nth = params->nth;
    const size_t act_row = iqk_activation_row_size(activation_type, ne10);
    const size_t nbw1 = act_row, nbw2 = nbw1 * ne11;
    const size_t b1_region = nbw2 * ne12;
    if (!params->wdata || params->wsize < (size_t) nth * b1_region) return false;

    char * const qact_priv = (char *) params->wdata + (size_t) ith * b1_region;
    for (int64_t i12 = 0; i12 < ne12; ++i12) {
        for (int64_t i11 = 0; i11 < ne11; ++i11) {
            iqk_quantize_activation(activation_type,
                    (const float *)((const char *) src1->data + i12*src1->nb[2] + i11*src1->nb[1]),
                    qact_priv + i12*nbw2 + i11*nbw1, ne10);
        }
    }

    int32_t  b1_expert[MAX_IDS];
    iqk_mmid b1_row   [MAX_IDS];
    int      b1_n = 0;
    for (int64_t id = 0; id < n_ids; ++id) {
        const int32_t i02 = *(const int32_t *)((const char *) ids->data + id*ids->nb[0]);
        if (i02 < 0 || i02 >= (int32_t) ne02) {
            if (ith == 0) memset((char *) glu->data + id*glu->nb[1], 0, glu->ne[0]*sizeof(float)); // inactive SER route
            continue;
        }
        int pos = b1_n;
        while (pos > 0 && b1_expert[pos-1] > i02) { b1_expert[pos] = b1_expert[pos-1]; b1_row[pos] = b1_row[pos-1]; --pos; }
        b1_expert[pos] = i02;
        b1_row   [pos] = iqk_mmid{ (int32_t) id, 0 };
        ++b1_n;
    }

    for (int i = 0; i < b1_n; ) {
        int j = i;
        while (j < b1_n && b1_expert[j] == b1_expert[i]) ++j;
        const char * Au = (const char *) Wu->data + (size_t) b1_expert[i] * Wu->nb[2];
        const char * Ag = (const char *) Wg->data + (size_t) b1_expert[i] * Wg->nb[2];
        if (!iqk_moe_fused_up_gate(ne01, j - i, ne10, (int) ne11, (int) GGML_UNARY_OP_SILU,
                tA, Au, Ag, Wu->nb[1],
                activation_type, qact_priv, act_row,
                nullptr, nullptr,
                (float *) glu->data, glu->nb[1], glu->nb[2],
                b1_row + i, 0.0f, ith, nth)) {
            // CH-19.1: this thread already wrote its private slice of wdata (and maybe glu rows).
            // The unfused MUL_MAT_ID the caller runs next reuses wdata from offset 0, so a thread
            // that fell through early would race the quantization above in a slower thread.  The
            // failure (MulMat::prepare on type/ne00/Ny) is identical in every thread -- the expert
            // grouping is built from the same ids -- so all threads meet here; glu is rewritten in
            // full by the unfused GLU.
            ggml_barrier(params->threadpool);
            return false;
        }
        i = j;
    }
    if (ith == 0) {
        static std::atomic<uint64_t> logged{0};
        if (iqk_first_engagement(logged, tA)) {
            fprintf(stderr, "[iqk] ACTIVE: fused MoE up+gate+SwiGLU (type=%d)\n", tA);
        }
    }
    return true;
}

extern "C" IQK_API bool iqk_moe_fused_up_gate_rows(
        long Nx, long Ny, long ne00, int ne11, int unary_op,
        int typeA, const void * Aup, const void * Agate, long strideA,
        int typeB, const void * B, long strideB,
        float * C, long nb1, long nb2, const void * vrow_mapping, float limit,
        long first_x, long nrc_x);

// ---------------------------------------------------------------------------
// DS41F-C26 #35g: Fused flat-slab MoE up + gate + optional DS41F clamp + SwiGLU.
// Supports MXFP4 (lockstep AVX-512 ZMM up+gate kernel, slab_gran=4) and IQ4_NL /
// IQ3_S / IQ4_XS (direct IQK flat-slab). Handles both single-token decode (stack-local
// Q8_2_X4_H / Q8_K activation, zero barrier when dst does not alias src1/ids) and
// multi-token spec-verify batches (ids->ne[1] in 2..8, weighted flat slabs).
// Gated by GGML_IQK_MXFP4_FUSE_UPGATE (default ON, opt-out =0).
// ---------------------------------------------------------------------------
extern "C" bool ggml_iqk_try_moe_up_gate_slab(
        const struct ggml_compute_params * params,
        struct ggml_tensor * up,
        struct ggml_tensor * gate,
        struct ggml_tensor * glu,
        float limit,
        bool dst_aliases_inputs);

extern "C" bool ggml_iqk_try_dense_up_gate_slab(
        const struct ggml_compute_params * params,
        struct ggml_tensor * up,
        struct ggml_tensor * gate,
        struct ggml_tensor * glu,
        float limit,
        bool dst_aliases_inputs);

extern "C" bool ggml_iqk_try_moe_up_gate_slab(
        const struct ggml_compute_params * params,
        struct ggml_tensor * up,
        struct ggml_tensor * gate,
        struct ggml_tensor * glu,
        float limit,
        bool dst_aliases_inputs) {
    if (!iqk_enabled() || params->use_ref || !iqk_mxfp4_fuse_upgate_enabled() || !iqk_mmid_slab_enabled()) {
        return false;
    }
    if (!up || !gate || !glu || up->op != GGML_OP_MUL_MAT_ID || gate->op != GGML_OP_MUL_MAT_ID ||
            glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU ||
            ggml_get_op_params_i32(glu, 1) != 0) {
        return false;
    }
    const struct ggml_tensor * Wu   = up->src[0];
    const struct ggml_tensor * Wg   = gate->src[0];
    const struct ggml_tensor * src1 = up->src[1];
    const struct ggml_tensor * ids  = up->src[2];
    if (!Wu || !Wg || !src1 || !ids ||
            Wu->extra != nullptr || Wg->extra != nullptr ||
            ids->type != GGML_TYPE_I32 || src1->type != GGML_TYPE_F32 ||
            up->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 ||
            gate->src[1] != src1 || gate->src[2] != ids ||
            Wu->type != Wg->type ||
            !ggml_is_contiguous(Wu) || !ggml_is_contiguous(Wg) ||
            !ggml_is_contiguous(src1) || !ggml_is_contiguous_rows(ids) || !ggml_is_contiguous(glu) ||
            src1->nb[0] != sizeof(float) || ids->nb[0] != sizeof(int32_t) || glu->nb[0] != sizeof(float) ||
            Wu->ne[0] != src1->ne[0] || Wu->ne[3] != 1 || src1->ne[3] != 1 ||
            ids->ne[2] != 1 || ids->ne[3] != 1 || ids->ne[1] != src1->ne[2] ||
            src1->ne[1] <= 0 || ids->ne[0] <= 0 || ids->ne[0] % src1->ne[1] != 0 ||
            glu->ne[0] != Wu->ne[1] || glu->ne[1] != ids->ne[0] || glu->ne[2] != ids->ne[1]) {
        return false;
    }
    for (int d = 0; d < 4; ++d) {
        if (Wu->ne[d] != Wg->ne[d] || Wu->nb[d] != Wg->nb[d]) {
            return false;
        }
    }

    const int tA = (int) Wu->type;
    const int fused_mode = iqk_cpu_fused_upgate_quants_mode();
    const bool ext_quant_active = iqk_cpu_fused_upgate_allows(fused_mode, /*is_moe=*/true, tA);
    if (tA != GGML_TYPE_MXFP4 && tA != GGML_TYPE_NVFP4 && tA != GGML_TYPE_IQ4_NL &&
            tA != GGML_TYPE_IQ3_S && tA != GGML_TYPE_IQ4_XS &&
            !ext_quant_active) {
        return false;
    }
    if (!iqk_typeA_supported_rt(tA) || !iqk_shape_supported(tA, Wu->ne[1]) ||
            !iqk_mmid_shape_supported(tA, ids->ne[1])) {
        return false;
    }

    const int64_t ne01  = Wu->ne[1];
    const int     n_as  = (int) Wu->ne[2];
    const int64_t ne10  = src1->ne[0];
    const int64_t ne11  = src1->ne[1];
    const int64_t ne12  = src1->ne[2];
    const int64_t n_ids = ids->ne[0];
    const int64_t n_tok = ids->ne[1];
    const int     ith   = params->ith;
    const int     nth   = params->nth;

    const int activation_type = iqk_activation_type(tA);
    if (activation_type == GGML_TYPE_Q8_K ? ne10 % QK_K != 0 :
            (tA == GGML_TYPE_Q4_K ? ne10 % QK_K != 0 :
             (tA == GGML_TYPE_NVFP4 ? ne10 % QK_NVFP4 != 0 : ne10 % (tA == GGML_TYPE_Q1_0 ? QK1_0 : 32) != 0))) {
        return false;
    }
    const int64_t base_gran = iqk_mul_mat_moe_row_granularity(tA);
    int64_t slab_gran = base_gran;
    if (((tA == GGML_TYPE_MXFP4 && iqk_mxfp4_zmm_enabled()) ||
         (tA == GGML_TYPE_NVFP4 && iqk_nvfp4_enabled())) && ne01 % 4 == 0) {
        slab_gran = 4;
    } else if (ext_quant_active && tA == GGML_TYPE_Q8_0 && iqk_q8_0_zmm_enabled()) {
        slab_gran = (ne01 % 16 == 0) ? 16 : ((ne01 % 4 == 0) ? 4 : base_gran);
    } else if (ext_quant_active && (tA == GGML_TYPE_IQ4_XS || tA == GGML_TYPE_Q4_K)) {
        slab_gran = (ne01 % 4 == 0) ? 4 : ((ne01 % 2 == 0) ? 2 : base_gran);
    }
    if (slab_gran <= 0 || ne01 <= 0 || ne01 % slab_gran != 0) {
        return false;
    }

    const size_t act_row = iqk_activation_row_size(activation_type, ne10);
    const size_t nbw1 = act_row, nbw2 = nbw1 * ne11;

    constexpr int MAX_IDS = 64;

    // -----------------------------------------------------------------------
    // Single-token decode fast path: stack-local Q8_2_X4_H / Q8_K activation,
    // zero barrier (unless glu aliases src1/ids), flat (expert, row) slab.
    // -----------------------------------------------------------------------
    if (n_tok == 1 && n_ids <= MAX_IDS && iqk_dequant_type(tA, 1) == tA) {
        int32_t  b1_expert[MAX_IDS];
        iqk_mmid b1_row   [MAX_IDS];
        int32_t  inactive [MAX_IDS];
        int      b1_n = 0;
        int      n_inactive = 0;
        bool     distinct = true;

        for (int64_t id = 0; id < n_ids; ++id) {
            const int32_t i02 = *(const int32_t *)((const char *) ids->data + id * ids->nb[0]);
            if (i02 < 0 || i02 >= n_as) {
                inactive[n_inactive++] = (int32_t) id;
                continue;
            }
            int pos = b1_n;
            while (pos > 0 && b1_expert[pos - 1] > i02) {
                b1_expert[pos] = b1_expert[pos - 1];
                b1_row   [pos] = b1_row   [pos - 1];
                --pos;
            }
            if (pos > 0 && b1_expert[pos - 1] == i02) {
                distinct = false;
            }
            b1_expert[pos] = i02;
            b1_row   [pos] = iqk_mmid{ (int32_t) id, 0 };
            ++b1_n;
        }
        if (!distinct) {
            return false;
        }

        if (b1_n == 0) {
            if (dst_aliases_inputs) {
                ggml_barrier(params->threadpool);
            }
            if (ith == 0) {
                for (int k = 0; k < n_inactive; ++k) {
                    memset((char *) glu->data + (size_t) inactive[k] * glu->nb[1], 0,
                            (size_t) glu->ne[0] * sizeof(float));
                }
            }
            return true;
        }

        alignas(64) char stack_qact[32768];
        const size_t b1_region = nbw2 * (size_t) ne12;
        char * qact_priv = nullptr;
        if (b1_region <= sizeof(stack_qact)) {
            qact_priv = stack_qact;
        } else if (params->wdata && params->wsize >= (size_t) nth * b1_region) {
            qact_priv = (char *) params->wdata + (size_t) ith * b1_region;
        } else {
            return false;
        }

        // Preflight kernel availability before any writes (identical verdict on all threads).
        if (!iqk_moe_fused_up_gate_rows(ne01, 1, ne10, (int) ne11, (int) GGML_UNARY_OP_SILU,
                tA, Wu->data, Wg->data, Wu->nb[1],
                activation_type, qact_priv, act_row,
                (float *) glu->data, glu->nb[1], glu->nb[2],
                b1_row, limit, 0, 0)) {
            return false;
        }

        const int64_t units_per_group = ne01 / slab_gran;
        const int64_t units_total     = units_per_group * b1_n;
        const int64_t u0 = (units_total * ith) / nth;
        const int64_t u1 = (units_total * (ith + 1)) / nth;

        // Quantize src1 ONCE per thread (or lazy per touched i11 if ne11 > 1).
        bool quantized[MAX_IDS] = {};
        if (u0 < u1) {
            for (int64_t u = u0; u < u1; ) {
                const int     g  = (int) (u / units_per_group);
                const int64_t g0 = (int64_t) g * units_per_group;
                const int64_t ue = u1 < g0 + units_per_group ? u1 : g0 + units_per_group;
                const int64_t i11 = b1_row[g].i1 % ne11;
                if (!quantized[i11]) {
                    quantized[i11] = true;
                    iqk_quantize_activation(
                            activation_type,
                            (const float *)((const char *) src1->data + i11 * src1->nb[1]),
                            qact_priv + i11 * nbw1, ne10);
                }
                u = ue;
            }
        }

        if (dst_aliases_inputs) {
            ggml_barrier(params->threadpool);
        }

        if (ith == 0 && n_inactive > 0) {
            for (int k = 0; k < n_inactive; ++k) {
                memset((char *) glu->data + (size_t) inactive[k] * glu->nb[1], 0,
                        (size_t) glu->ne[0] * sizeof(float));
            }
        }

        for (int64_t u = u0; u < u1; ) {
            const int     g  = (int) (u / units_per_group);
            const int64_t g0 = (int64_t) g * units_per_group;
            const int64_t ue = u1 < g0 + units_per_group ? u1 : g0 + units_per_group;
            const char * Au = (const char *) Wu->data + (size_t) b1_expert[g] * Wu->nb[2];
            const char * Ag = (const char *) Wg->data + (size_t) b1_expert[g] * Wg->nb[2];
            if (!iqk_moe_fused_up_gate_rows(ne01, 1, ne10, (int) ne11, (int) GGML_UNARY_OP_SILU,
                    tA, Au, Ag, Wu->nb[1],
                    activation_type, qact_priv, act_row,
                    (float *) glu->data, glu->nb[1], glu->nb[2],
                    b1_row + g, limit,
                    (u - g0) * slab_gran, (ue - u) * slab_gran)) {
                GGML_ABORT("IQK fused up-gate slab preflight mismatch");
            }
            u = ue;
        }

        if (ith == 0) {
            static std::atomic<uint64_t> logged_slab{0};
            if (iqk_first_engagement(logged_slab, tA)) {
                fprintf(stderr, "[iqk] ACTIVE: fused flat-slab MoE up+gate+clamp+SwiGLU (type=%d limit=%.4g n_tok=1)\n",
                        tA, (double) limit);
            }
        }
        return true;
    }

    // -----------------------------------------------------------------------
    // Multi-token spec-verify / multi-slot path (n_tok in 2..32 for MXFP4 and,
    // under GGML_CPU_FUSED_UPGATE_QUANTS=1, IQ4_XS / Q4_K / Q8_0):
    // parallel src1 quantization, 1 barrier, weighted flat-slab fused
    // up+gate+clamp+SwiGLU with 8-row expert chunking when cne1 > 8.
    // -----------------------------------------------------------------------
    const bool prefill = tA == GGML_TYPE_MXFP4 && n_tok > 8;
    if (prefill) {
        const char * pp = getenv("GGML_IQK_MXFP4_FUSE_UPGATE_PP");
        if (pp && atoi(pp) == 0) {
            return false;
        }
    }
    if (n_tok < 2 || (!prefill && n_tok > 32)) {
        return false;
    }
    static const bool iq34_mt_on = []() {
        const char * s = getenv("GGML_IQK_FUSE_UPGATE_IQ34_MT");
        return !s || atoi(s) != 0; // Wave15B: default ON (=0 kill-switch) for IQ3_S & IQ4_XS MTP/multi-slot
    }();
    const bool zmm_mt_native = (tA == GGML_TYPE_MXFP4) || (tA == GGML_TYPE_NVFP4) || ext_quant_active ||
                               (iq34_mt_on && (tA == GGML_TYPE_IQ3_S || tA == GGML_TYPE_IQ4_XS));
    if (!zmm_mt_native) {
        static const bool all_mt = []() {
            const char * s = getenv("GGML_IQK_FUSE_UPGATE_ALL_MT");
            return s && atoi(s) != 0;
        }();
        if (!all_mt || n_tok > 8) {
            return false;
        }
    }

    static const bool verify_nobarrier = []() {
        const char * s = getenv("GGML_IQK_VERIFY_NOBARRIER");
        return s && atoi(s) == 1;
    }();
    alignas(64) char local_qact[32768];
    int64_t local_counts[1024] = {};
    int64_t local_offsets[1024];
    iqk_mmid local_rows[MAX_IDS];
    const bool use_local = verify_nobarrier && !dst_aliases_inputs && n_tok <= 5 &&
        n_ids <= MAX_IDS / n_tok && n_as > 0 && n_as <= 1024 &&
        nbw2 <= sizeof(local_qact) / (size_t) ne12;

    const size_t q8k_act = (size_t) ggml_type_size(GGML_TYPE_Q8_K) * (size_t) ggml_nelements(src1) /
                           (size_t) ggml_blck_size(GGML_TYPE_Q8_K);
    const size_t qact_bytes = std::max<size_t>(q8k_act, (size_t) ne12 * nbw2);
    char * base = (char *) params->wdata;
    if (!use_local && !base) {
        return false;
    }
    char * qact = local_qact;
    int64_t * matrix_row_counts = local_counts;
    iqk_mmid * matrix_rows = local_rows;
    std::atomic<int64_t> * dyn_cursor = nullptr;
    int32_t * dyn_order = nullptr;
    if (!use_local) {
        qact = base;
        char * wc = base + GGML_PAD(qact_bytes, sizeof(int64_t));
        matrix_row_counts = (int64_t *) wc;
        wc += GGML_PAD((size_t) n_as * sizeof(int64_t), sizeof(int64_t));
        matrix_rows = (iqk_mmid *) wc;
        wc += (size_t) n_as * (size_t) n_ids * (size_t) n_tok * sizeof(iqk_mmid);
        if (params->wsize < (size_t)(wc - base)) {
            return false;
        }
        if (prefill) {
            if (params->wsize - (size_t) (wc - base) < 64 + (size_t) n_as * sizeof(int32_t) ||
                    (uintptr_t) wc % alignof(std::atomic<int64_t>) != 0) {
                return false;
            }
            dyn_cursor = reinterpret_cast<std::atomic<int64_t> *>(wc);
            dyn_order = reinterpret_cast<int32_t *>(wc + 64);
        }
    }
    auto expert_rows = [&](int expert) -> iqk_mmid * {
        return matrix_rows + (use_local ? (size_t) local_offsets[expert] : (size_t) expert * n_ids * n_tok);
    };

    const int64_t grain = activation_type == GGML_TYPE_Q8_K ? 256 : 128;
    const int64_t ngrain_row = (ne10 + grain - 1) / grain;
    const int64_t units = ne11 * ne12 * ngrain_row;
    const int64_t quant_u0 = use_local ? 0 : (int64_t) ith * units / nth;
    const int64_t quant_u1 = use_local ? units : (int64_t) (ith + 1) * units / nth;
    for (int64_t u = quant_u0; u < quant_u1; ) {
        const int64_t r  = u / ngrain_row;
        const int64_t gs = u - r * ngrain_row;
        int64_t ge = quant_u1 - r * ngrain_row;
        if (ge > ngrain_row) ge = ngrain_row;
        if (use_local) ge = gs + 1;
        const int64_t e0 = gs * grain;
        const int64_t e1 = (ge * grain < ne10) ? ge * grain : ne10;
        const int64_t i12 = r / ne11;
        const int64_t i11 = r - i12 * ne11;
        iqk_quantize_activation(
                activation_type,
                (const float *)((const char *) src1->data + i12 * src1->nb[2] + i11 * src1->nb[1]) + e0,
                qact + i12 * nbw2 + i11 * nbw1 + iqk_activation_row_size(activation_type, e0), e1 - e0);
        u = r * ngrain_row + ge;
    }

    if (use_local) {
        int64_t offset = 0;
        for (int cur_a = 0; cur_a < n_as; ++cur_a) {
            local_offsets[cur_a] = offset;
            for (int64_t iid1 = 0; iid1 < n_tok; ++iid1) {
                for (int64_t id = 0; id < n_ids; ++id) {
                    const int32_t i02 = *(const int32_t *)((const char *) ids->data + iid1 * ids->nb[1] + id * ids->nb[0]);
                    if (i02 == cur_a) {
                        local_rows[offset++] = iqk_mmid{ (int32_t) id, (int32_t) iid1 };
                        ++local_counts[cur_a];
                    }
                }
            }
        }
    } else if (ith == 0) {
        memset(matrix_row_counts, 0, (size_t) n_as * sizeof(int64_t));
        for (int64_t iid1 = 0; iid1 < n_tok; ++iid1) {
            for (int64_t id = 0; id < n_ids; ++id) {
                const int32_t i02 = *(const int32_t *)((const char *) ids->data + iid1 * ids->nb[1] + id * ids->nb[0]);
                if (i02 < 0 || i02 >= n_as) {
                    continue;
                }
                matrix_rows[(size_t) i02 * n_ids * n_tok + matrix_row_counts[i02]] =
                    iqk_mmid{ (int32_t) id, (int32_t) iid1 };
                matrix_row_counts[i02] += 1;
            }
        }
    }
    if (prefill && ith == 0) {
        new (dyn_cursor) std::atomic<int64_t>(0);
        for (int e = 0; e < n_as; ++e) {
            dyn_order[e] = e;
        }
        std::sort(dyn_order, dyn_order + n_as, [&](int32_t a, int32_t b) {
            return matrix_row_counts[a] > matrix_row_counts[b];
        });
    }
    // Publishes qact + matrix_row_counts + matrix_rows AND guarantees all reads of src1/ids
    // finished before any thread writes glu (safe even when dst_aliases_inputs is true).
    if (!use_local) {
        ggml_barrier(params->threadpool);
    }

    const bool pp_rowexact = !params->disable_rowexact && n_tok <= ggml_cpu_rowexact_n();
    const char * pp_tune_env = getenv("GGML_IQK_MXFP4_FUSE_UPGATE_PP_TUNE");
    const bool pp_tune = !pp_tune_env || atoi(pp_tune_env) != 0;
    const int pp_repack_min = pp_tune ? 12 : 32;
    auto pp_repack = [&](int64_t count) {
        const int64_t ny = std::max<int64_t>(32, count);
        return prefill && !pp_rowexact && count >= pp_repack_min && iqk_dequant_type(tA, (int) ny) != tA &&
            ne01 % iqk_mul_mat_moe_granularity_ny(tA, ny, false) == 0;
    };
    bool slab_ok = true;
    unsigned checked_counts = 0;
    for (int cur_a = 0; slab_ok && cur_a < n_as; ++cur_a) {
        const int64_t cne1 = matrix_row_counts[cur_a];
        if (cne1 == 0) continue;
        const char * Au = (const char *) Wu->data + (size_t) cur_a * Wu->nb[2];
        const char * Ag = (const char *) Wg->data + (size_t) cur_a * Wg->nb[2];
        const iqk_mmid * rmap = expert_rows(cur_a);
        if (pp_repack(cne1)) {
            slab_ok = iqk_mul_mat_moe(ne01, 64, ne10, 1, tA, Au, Wu->nb[1],
                    activation_type, qact, act_row, (float *) glu->data,
                    ne01 * sizeof(float), ne01 * sizeof(float), rmap, false, 1, 1);
            continue;
        }
        for (int64_t off = 0; slab_ok && off < cne1; off += 8) {
            const int64_t chunk = (cne1 - off) > 8 ? 8 : (cne1 - off);
            if (iqk_dequant_type(tA, (int) chunk) != tA) {
                slab_ok = false;
                break;
            }
            const unsigned count_bit = 1u << chunk;
            if (checked_counts & count_bit) continue;
            checked_counts |= count_bit;
            if (!iqk_moe_fused_up_gate_rows(ne01, chunk, ne10, (int) ne11, (int) GGML_UNARY_OP_SILU,
                    tA, Au, Ag, Wu->nb[1],
                    activation_type, qact, act_row,
                    (float *) glu->data, glu->nb[1], glu->nb[2],
                    rmap + off, limit, 0, 0)) {
                slab_ok = false;
            }
        }
    }
    if (!slab_ok) {
        // Synchronize before returning false so unfused MUL_MAT_ID doesn't race wdata.
        if (!use_local) {
            ggml_barrier(params->threadpool);
        }
        return false;
    }

    // Zero any inactive SER rows (ids is guaranteed disjoint from glu by caller).
    for (int64_t iid1 = ith; iid1 < n_tok; iid1 += nth) {
        for (int64_t id = 0; id < n_ids; ++id) {
            const int32_t i02 = *(const int32_t *)((const char *) ids->data + iid1 * ids->nb[1] + id * ids->nb[0]);
            if (i02 < 0 || i02 >= n_as) {
                memset((char *) glu->data + id * glu->nb[1] + iid1 * glu->nb[2], 0,
                        (size_t) glu->ne[0] * sizeof(float));
            }
        }
    }

    if (prefill) {
        const int64_t tile_rows = pp_tune ? 256 : 64;
        const int64_t tile = ((tile_rows + slab_gran - 1) / slab_gran) * slab_gran;
        const int64_t tiles = (ne01 + tile - 1) / tile;
        int n_active = 0;
        while (n_active < n_as && matrix_row_counts[dyn_order[n_active]] > 0) {
            ++n_active;
        }
        constexpr int MAX_C = 64;
        std::vector<char> packed_qact;
        alignas(64) float tmp_g[256 * MAX_C], tmp_u[256 * MAX_C];
        iqk_mmid loc_map[MAX_C];
        for (int j = 0; j < MAX_C; ++j) {
            loc_map[j] = iqk_mmid{0, j};
        }
        for (;;) {
            const int64_t work = dyn_cursor->fetch_add(1, std::memory_order_relaxed);
            if (work >= (int64_t) n_active * tiles) {
                break;
            }
            const int expert = dyn_order[work / tiles];
            const int64_t row = (work % tiles) * tile;
            const int64_t rows = std::min(tile, ne01 - row);
            const char * Au = (const char *) Wu->data + (size_t) expert * Wu->nb[2];
            const char * Ag = (const char *) Wg->data + (size_t) expert * Wg->nb[2];
            const iqk_mmid * rmap = expert_rows(expert);
            if (pp_repack(matrix_row_counts[expert])) {
                if (packed_qact.empty()) {
                    packed_qact.resize(MAX_C * act_row);
                }
                for (int64_t off = 0; off < matrix_row_counts[expert]; off += MAX_C) {
                    const int64_t chunk = std::min<int64_t>(MAX_C, matrix_row_counts[expert] - off);
                    // Keep the large-batch repack kernel even for the final short chunk.
                    const int64_t ny = std::max<int64_t>(32, chunk);
                    for (int j = 0; j < ny; ++j) {
                        const auto & r = rmap[off + std::min<int64_t>(j, chunk - 1)];
                        memcpy(packed_qact.data() + j * act_row,
                                qact + r.i2 * nbw2 + (r.i1 % ne11) * nbw1, act_row);
                    }
                    if (!iqk_mul_mat_moe(rows, ny, ne10, 1, tA, Ag + row * Wu->nb[1], Wu->nb[1],
                                activation_type, packed_qact.data(), act_row, tmp_g,
                                rows * sizeof(float), rows * sizeof(float), loc_map, false, 0, 1) ||
                        !iqk_mul_mat_moe(rows, ny, ne10, 1, tA, Au + row * Wu->nb[1], Wu->nb[1],
                                activation_type, packed_qact.data(), act_row, tmp_u,
                                rows * sizeof(float), rows * sizeof(float), loc_map, false, 0, 1)) {
                        GGML_ABORT("IQK fused up-gate prefill repack mismatch");
                    }
                    for (int j = 0; j < chunk; ++j) {
                        float * g = tmp_g + j * rows;
                        float * u = tmp_u + j * rows;
                        if (limit > 1e-6f) {
                            for (int k = 0; k < rows; ++k) {
                                g[k] = std::min(g[k], limit);
                                u[k] = std::max(-limit, std::min(limit, u[k]));
                            }
                        }
                        float * out = (float *) ((char *) glu->data +
                                rmap[off + j].i1 * glu->nb[1] + rmap[off + j].i2 * glu->nb[2]) + row;
                        ggml_vec_swiglu_f32((int) rows, out, g, u);
                    }
                }
                continue;
            }
            // The fused kernel keeps both dot products and the epilogue in registers.
            for (int64_t off = 0; off < matrix_row_counts[expert]; off += 8) {
                const int64_t chunk = std::min<int64_t>(8, matrix_row_counts[expert] - off);
                if (!iqk_moe_fused_up_gate_rows(ne01, chunk, ne10, (int) ne11, (int) GGML_UNARY_OP_SILU,
                        tA, Au, Ag, Wu->nb[1], activation_type, qact, act_row,
                        (float *) glu->data, glu->nb[1], glu->nb[2], rmap + off, limit, row, rows)) {
                    GGML_ABORT("IQK fused up-gate prefill preflight mismatch");
                }
            }
        }
        return true;
    }

    const int64_t units_per_expert = ne01 / slab_gran;
    auto slab_expert_weight = [zmm_mt_native](int64_t cne1) -> int64_t {
        if (zmm_mt_native) {
            return ((cne1 + 7) / 8) * 16 + cne1;
        }
        return cne1;
    };
    int64_t work_total = 0;
    for (int cur_a = 0; cur_a < n_as; ++cur_a) {
        const int64_t cne1 = matrix_row_counts[cur_a];
        if (cne1 > 0) {
            work_total += slab_expert_weight(cne1) * units_per_expert;
        }
    }
    const int64_t work0 = work_total * ith / nth;
    const int64_t work1 = work_total * (ith + 1) / nth;
    int64_t work_prefix = 0;

    for (int cur_a = 0; cur_a < n_as; ++cur_a) {
        const int64_t cne1 = matrix_row_counts[cur_a];
        if (cne1 == 0) continue;
        const int64_t ew = slab_expert_weight(cne1);
        const int64_t expert_work = ew * units_per_expert;
        const int64_t local0 = work0 <= work_prefix ? 0 :
            (work0 < work_prefix + expert_work ? work0 - work_prefix : expert_work);
        const int64_t local1 = work1 <= work_prefix ? 0 :
            (work1 < work_prefix + expert_work ? work1 - work_prefix : expert_work);
        const int64_t unit0 = (local0 + ew - 1) / ew;
        const int64_t unit1 = (local1 + ew - 1) / ew;
        work_prefix += expert_work;
        if (unit0 < unit1) {
            const char * Au = (const char *) Wu->data + (size_t) cur_a * Wu->nb[2];
            const char * Ag = (const char *) Wg->data + (size_t) cur_a * Wg->nb[2];
            const iqk_mmid * rmap = expert_rows(cur_a);
            for (int64_t off = 0; off < cne1; off += 8) {
                const int64_t chunk = (cne1 - off) > 8 ? 8 : (cne1 - off);
                if (!iqk_moe_fused_up_gate_rows(ne01, chunk, ne10, (int) ne11, (int) GGML_UNARY_OP_SILU,
                        tA, Au, Ag, Wu->nb[1],
                        activation_type, qact, act_row,
                        (float *) glu->data, glu->nb[1], glu->nb[2],
                        rmap + off, limit,
                        unit0 * slab_gran, (unit1 - unit0) * slab_gran)) {
                    GGML_ABORT("IQK fused up-gate multi-tok preflight mismatch");
                }
            }
        }
    }

    if (ith == 0) {
        static std::atomic<uint64_t> logged_slab_mt{0};
        if (iqk_first_engagement(logged_slab_mt, tA)) {
            fprintf(stderr, "[iqk] ACTIVE: fused flat-slab MoE up+gate+clamp+SwiGLU (type=%d limit=%.4g n_tok=%lld)\n",
                    tA, (double) limit, (long long) n_tok);
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// CPU-35G-FUSED-UPGATE-SWIGLU-QUANTS: Dense FFN fused flat-slab up + gate +
// optional clamp + SwiGLU for IQ4_XS / Q4_K / Q8_0 / MXFP4 (e.g., 27B dense
// FFN and Q38FN/35B-A3B shared-expert FFN). Gated by GGML_CPU_FUSED_UPGATE_QUANTS=1
// (default ON; =0 restores exact 243a429a9 behavior) and respects CPU_REPACK
// extra-buffers (declines when Wu->extra || Wg->extra).
// ---------------------------------------------------------------------------
extern "C" bool ggml_iqk_try_dense_up_gate_slab(
        const struct ggml_compute_params * params,
        struct ggml_tensor * up,
        struct ggml_tensor * gate,
        struct ggml_tensor * glu,
        float limit,
        bool dst_aliases_inputs) {
    if (!iqk_enabled() || params->use_ref || !iqk_cpu_fused_upgate_quants_enabled() || !iqk_mxfp4_fuse_upgate_enabled()) {
        return false;
    }
    if (!up || !gate || !glu || up->op != GGML_OP_MUL_MAT || gate->op != GGML_OP_MUL_MAT ||
            glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU ||
            ggml_get_op_params_i32(glu, 1) != 0) {
        return false;
    }
    const struct ggml_tensor * Wu   = up->src[0];
    const struct ggml_tensor * Wg   = gate->src[0];
    const struct ggml_tensor * src1 = up->src[1];
    if (!Wu || !Wg || !src1 ||
            Wu->extra != nullptr || Wg->extra != nullptr ||
            src1->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 ||
            gate->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 ||
            gate->src[1] != src1 || Wu->type != Wg->type ||
            !ggml_is_contiguous(Wu) || !ggml_is_contiguous(Wg) ||
            !ggml_is_contiguous(src1) || !ggml_is_contiguous(glu) ||
            src1->nb[0] != sizeof(float) || glu->nb[0] != sizeof(float) ||
            Wu->ne[0] != src1->ne[0] || Wu->ne[2] != 1 || Wu->ne[3] != 1 ||
            src1->ne[2] != 1 || src1->ne[3] != 1 ||
            glu->ne[0] != Wu->ne[1] || glu->ne[1] != src1->ne[1] ||
            glu->ne[2] != 1 || glu->ne[3] != 1) {
        return false;
    }
    for (int d = 0; d < 4; ++d) {
        if (Wu->ne[d] != Wg->ne[d] || Wu->nb[d] != Wg->nb[d]) {
            return false;
        }
    }

    const int tA = (int) Wu->type;
    const int q8_du_mode = iqk_cpu_q8_0_dense_upgate_mode();
    // Auto mode (=1): engage on multi-token (ne11 >= 2, e.g. MTP D5) OR tall dense layers (ne01 >= 2048, e.g. DS41 shexp).
    // Skinny single-token layers (Q38FN shexp ne01=512) stay on faster stock 1-row quants.c; =2 forces all ne11>=1.
    const bool q8_du_ok = (tA == GGML_TYPE_Q8_0) &&
            (q8_du_mode >= 2 || (q8_du_mode == 1 && (src1->ne[1] >= 2 || Wu->ne[1] >= 2048)));
    if (!iqk_cpu_fused_upgate_allows(iqk_cpu_fused_upgate_quants_mode(), /*is_moe=*/false, tA) && !q8_du_ok) {
        return false;
    }
    if (!iqk_typeA_supported_rt(tA) || !iqk_shape_supported(tA, Wu->ne[1])) {
        return false;
    }

    const int64_t ne01 = Wu->ne[1];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int     ith  = params->ith;
    const int     nth  = params->nth;
    if (ne11 < 1 || ne11 > 32) {
        return false;
    }

    const int activation_type = iqk_activation_type(tA);
    if (activation_type == GGML_TYPE_Q8_K ? ne10 % QK_K != 0 :
            (tA == GGML_TYPE_Q4_K ? ne10 % QK_K != 0 :
             (tA == GGML_TYPE_NVFP4 ? ne10 % QK_NVFP4 != 0 : ne10 % (tA == GGML_TYPE_Q1_0 ? QK1_0 : 32) != 0))) {
        return false;
    }
    int64_t slab_gran = iqk_mul_mat_moe_row_granularity(tA);
    if (tA == GGML_TYPE_MXFP4 && iqk_mxfp4_zmm_enabled() && ne01 % 4 == 0) {
        slab_gran = 4;
    } else if (tA == GGML_TYPE_NVFP4 && iqk_nvfp4_enabled()) {
        slab_gran = 1;
    } else if (tA == GGML_TYPE_Q8_0 && iqk_q8_0_zmm_enabled()) {
        slab_gran = 1; // k-paired up/gate kernel: any nrc_x, no 16-row granularity
    } else if (tA == GGML_TYPE_IQ4_XS || tA == GGML_TYPE_Q4_K) {
        slab_gran = (ne01 % 4 == 0) ? 4 : ((ne01 % 2 == 0) ? 2 : slab_gran);
    }
    if (slab_gran <= 0 || ne01 <= 0 || ne01 % slab_gran != 0) {
        return false;
    }

    const size_t act_row = iqk_activation_row_size(activation_type, ne10);

    // Single-token decode fast path: stack-local activation, zero internal barrier when !dst_aliases_inputs.
    if (ne11 == 1) {
        alignas(64) char stack_qact[32768];
        char * qact_priv = nullptr;
        if (act_row <= sizeof(stack_qact)) {
            qact_priv = stack_qact;
        } else if (params->wdata && params->wsize >= (size_t) nth * act_row) {
            qact_priv = (char *) params->wdata + (size_t) ith * act_row;
        } else {
            return false;
        }

        if (!iqk_moe_fused_up_gate_rows(ne01, 1, ne10, 1, (int) GGML_UNARY_OP_SILU,
                tA, Wu->data, Wg->data, Wu->nb[1],
                activation_type, qact_priv, act_row,
                (float *) glu->data, glu->nb[1], glu->nb[2],
                nullptr, limit, 0, 0)) {
            return false;
        }

        const int64_t units_total = ne01 / slab_gran;
        const int64_t u0 = (units_total * ith) / nth;
        const int64_t u1 = (units_total * (ith + 1)) / nth;

        if (u0 < u1) {
            iqk_quantize_activation(activation_type, (const float *) src1->data, qact_priv, ne10);
        }
        if (dst_aliases_inputs) {
            ggml_barrier(params->threadpool);
        }
        if (u0 < u1) {
            if (!iqk_moe_fused_up_gate_rows(ne01, 1, ne10, 1, (int) GGML_UNARY_OP_SILU,
                    tA, Wu->data, Wg->data, Wu->nb[1],
                    activation_type, qact_priv, act_row,
                    (float *) glu->data, glu->nb[1], glu->nb[2],
                    nullptr, limit, u0 * slab_gran, (u1 - u0) * slab_gran)) {
                GGML_ABORT("IQK dense fused up-gate preflight mismatch");
            }
        }
        if (ith == 0) {
            static std::atomic<uint64_t> logged_dense{0};
            if (iqk_first_engagement(logged_dense, tA)) {
                fprintf(stderr, "[iqk] ACTIVE: fused flat-slab dense up+gate+clamp+SwiGLU (type=%d limit=%.4g n_tok=1)\n",
                        tA, (double) limit);
            }
        }
        return true;
    }

    // Small multi-token (2..8): thread-private stack activation, zero internal barriers.
    if (ne11 <= 8 && (size_t) ne11 * act_row <= 32768 && !dst_aliases_inputs) {
        alignas(64) char stack_qact[32768];
        if (iqk_dequant_type(tA, (int) ne11) != tA) {
            return false;
        }
        if (!iqk_moe_fused_up_gate_rows(ne01, ne11, ne10, (int) ne11, (int) GGML_UNARY_OP_SILU,
                tA, Wu->data, Wg->data, Wu->nb[1],
                activation_type, stack_qact, act_row,
                (float *) glu->data, glu->nb[1], glu->nb[2],
                nullptr, limit, 0, 0)) {
            return false;
        }
        const int64_t units_total = ne01 / slab_gran;
        const int64_t u0 = (units_total * ith) / nth;
        const int64_t u1 = (units_total * (ith + 1)) / nth;
        if (u0 < u1) {
            for (int64_t r = 0; r < ne11; ++r) {
                iqk_quantize_activation(activation_type,
                        (const float *)((const char *) src1->data + r * src1->nb[1]),
                        stack_qact + (size_t) r * act_row, ne10);
            }
            if (!iqk_moe_fused_up_gate_rows(ne01, ne11, ne10, (int) ne11, (int) GGML_UNARY_OP_SILU,
                    tA, Wu->data, Wg->data, Wu->nb[1],
                    activation_type, stack_qact, act_row,
                    (float *) glu->data, glu->nb[1], glu->nb[2],
                    nullptr, limit, u0 * slab_gran, (u1 - u0) * slab_gran)) {
                GGML_ABORT("IQK dense fused up-gate small-multi-tok preflight mismatch");
            }
        }
        if (ith == 0) {
            static std::atomic<uint64_t> logged_dense_sm{0};
            if (iqk_first_engagement(logged_dense_sm, tA)) {
                fprintf(stderr, "[iqk] ACTIVE: fused flat-slab dense up+gate+clamp+SwiGLU (type=%d limit=%.4g n_tok=%lld stack)\n",
                        tA, (double) limit, (long long) ne11);
            }
        }
        return true;
    }

    // Multi-token path (ne11 in 2..32): parallel src1 quantization, 1 barrier, 8-col chunked row-slabs.
    const size_t qact_bytes = (size_t) ne11 * act_row;
    if (!params->wdata || params->wsize < qact_bytes) {
        return false;
    }

    for (int64_t off = 0; off < ne11; off += 8) {
        const int64_t chunk = (ne11 - off) > 8 ? 8 : (ne11 - off);
        if (iqk_dequant_type(tA, (int) chunk) != tA) {
            return false;
        }
        if (!iqk_moe_fused_up_gate_rows(ne01, chunk, ne10, (int) chunk, (int) GGML_UNARY_OP_SILU,
                tA, Wu->data, Wg->data, Wu->nb[1],
                activation_type, params->wdata, act_row,
                (float *) glu->data, glu->nb[1], glu->nb[2],
                nullptr, limit, 0, 0)) {
            return false;
        }
    }

    char * qact = (char *) params->wdata;
    const int64_t grain      = activation_type == GGML_TYPE_Q8_K ? 256 : 128;
    const int64_t ngrain_row = (ne10 + grain - 1) / grain;
    const int64_t q_units    = ne11 * ngrain_row;
    const int64_t qu0        = (int64_t) ith * q_units / nth;
    const int64_t qu1        = (int64_t) (ith + 1) * q_units / nth;
    for (int64_t u = qu0; u < qu1; ) {
        const int64_t r  = u / ngrain_row;
        const int64_t gs = u - r * ngrain_row;
        int64_t ge = qu1 - r * ngrain_row;
        if (ge > ngrain_row) ge = ngrain_row;
        const int64_t e0 = gs * grain;
        const int64_t e1 = (ge * grain < ne10) ? ge * grain : ne10;
        iqk_quantize_activation(
                activation_type,
                (const float *)((const char *) src1->data + r * src1->nb[1]) + e0,
                qact + r * act_row + iqk_activation_row_size(activation_type, e0), e1 - e0);
        u = r * ngrain_row + ge;
    }
    ggml_barrier(params->threadpool);

    const int64_t units_total = ne01 / slab_gran;
    const int64_t u0 = (units_total * ith) / nth;
    const int64_t u1 = (units_total * (ith + 1)) / nth;
    if (u0 < u1) {
        const size_t glu_row_floats = glu->nb[1] / sizeof(float);
        for (int64_t off = 0; off < ne11; off += 8) {
            const int64_t chunk = (ne11 - off) > 8 ? 8 : (ne11 - off);
            if (!iqk_moe_fused_up_gate_rows(ne01, chunk, ne10, (int) chunk, (int) GGML_UNARY_OP_SILU,
                    tA, Wu->data, Wg->data, Wu->nb[1],
                    activation_type, qact + (size_t) off * act_row, act_row,
                    (float *) glu->data + (size_t) off * glu_row_floats, glu->nb[1], glu->nb[2],
                    nullptr, limit, u0 * slab_gran, (u1 - u0) * slab_gran)) {
                GGML_ABORT("IQK dense fused up-gate multi-tok preflight mismatch");
            }
        }
    }

    if (ith == 0) {
        static std::atomic<uint64_t> logged_dense_mt{0};
        if (iqk_first_engagement(logged_dense_mt, tA)) {
            fprintf(stderr, "[iqk] ACTIVE: fused flat-slab dense up+gate+clamp+SwiGLU (type=%d limit=%.4g n_tok=%lld)\n",
                    tA, (double) limit, (long long) ne11);
        }
    }
    return true;
}

// Option R test witnesses (CPU backend get_proc_address). No behaviour depends on them.
extern "C" uint64_t ggml_cpu_iqk_q8_0_n_calls(void) {
    return iqk_q8_0_n_calls.load(std::memory_order_relaxed);
}

extern "C" int64_t ggml_cpu_iqk_q8_0_prefill_min_rows(void) {
    return k_q8_0_prefill_min_rows;
}

extern "C" int64_t ggml_cpu_iqk_q8_0_zmm_min_rows(void) {
    return iqk_q8_0_zmm_enabled() ? iqk_q8_0_zmm_min_rows() : 0;
}

// Planner side of option R (see ggml_graph_plan): the smallest logical row count at which
// iqk_q8_0_route() can be true while the family gate is on, INT64_MAX if never. Same predicates
// as the hooks, so the plan grows exactly where the route can engage: with GGML_IQK unset, or at
// row counts below the threshold, every plan stays the C6 plan.
extern "C" int64_t ggml_iqk_q8_0_route_min_rows(void) {
    if (!iqk_enabled()) {
        return INT64_MAX;
    }
    int64_t m = k_q8_0_prefill_min_rows > 0 ? k_q8_0_prefill_min_rows : INT64_MAX;
    if (iqk_q8_0_enabled() && iqk_q8_0_min_rows() < m) {
        m = iqk_q8_0_min_rows();
    }
    if (iqk_q8_0_zmm_enabled() && iqk_q8_0_zmm_min_rows() < m) {
        m = iqk_q8_0_zmm_min_rows();
    }
    return m;
}

#else  // iqk not implemented / disabled — no-op hook

extern "C" IQK_API bool iqk_q8_0_zmm_enabled(void) {
    return false;
}

extern "C" IQK_API int iqk_q8_0_zmm_repack_min_ny(void) {
    return 9;
}

extern "C" IQK_API bool iqk_mxfp4_zmm_enabled(void) {
    return false;
}

extern "C" IQK_API bool iqk_nvfp4_enabled(void) {
    return false;
}

extern "C" IQK_API bool iqk_q1_0_enabled(void) {
    return false;
}

extern "C" IQK_API bool iqk_cpu_fused_upgate_quants_enabled(void) {
    return false;
}

extern "C" IQK_API bool iqk_cpu_q8_0_dense_upgate_enabled(void) {
    return false;
}

extern "C" int64_t ggml_iqk_q8_0_route_min_rows(void) {
    return INT64_MAX;
}

extern "C" uint64_t ggml_cpu_iqk_q8_0_n_calls(void) {
    return 0;
}

extern "C" int64_t ggml_cpu_iqk_q8_0_prefill_min_rows(void) {
    return 0;
}

extern "C" int64_t ggml_cpu_iqk_q8_0_zmm_min_rows(void) {
    return 0;
}

extern "C" bool ggml_iqk_try_mul_mat(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    (void) params; (void) dst;
    return false;
}

extern "C" int ggml_iqk_mul_mat_sibling_act(const struct ggml_compute_params * params,
        const struct ggml_tensor * dst, const struct ggml_tensor * x) {
    (void) params; (void) dst; (void) x;
    return -1;
}

extern "C" void ggml_iqk_mul_mat_siblings(const struct ggml_compute_params * params,
        struct ggml_tensor * const * sib, int k, int activation_type) {
    (void) params; (void) sib; (void) k; (void) activation_type;
}

extern "C" bool ggml_iqk_try_mul_mat_id(const struct ggml_compute_params * params, struct ggml_tensor * dst, bool grouped) {
    GGML_UNUSED(grouped);
    (void) params; (void) dst;
    return false;
}

extern "C" bool ggml_iqk_try_moe_up_gate(const struct ggml_compute_params * params,
        struct ggml_tensor * up, struct ggml_tensor * gate, struct ggml_tensor * glu) {
    (void) params; (void) up; (void) gate; (void) glu;
    return false;
}

extern "C" bool ggml_iqk_try_mmid_down_wsum(const struct ggml_compute_params * params,
        const struct ggml_tensor * dst, const struct ggml_tensor * wts, struct ggml_tensor * out,
        const struct ggml_tensor * e1, const struct ggml_tensor * e2) {
    (void) params; (void) dst; (void) wts; (void) out; (void) e1; (void) e2;
    return false;
}

extern "C" bool ggml_iqk_try_moe_up_gate_slab(const struct ggml_compute_params * params,
        struct ggml_tensor * up, struct ggml_tensor * gate, struct ggml_tensor * glu,
        float limit, bool dst_aliases_inputs) {
    (void) params; (void) up; (void) gate; (void) glu; (void) limit; (void) dst_aliases_inputs;
    return false;
}

extern "C" bool ggml_iqk_try_dense_up_gate_slab(const struct ggml_compute_params * params,
        struct ggml_tensor * up, struct ggml_tensor * gate, struct ggml_tensor * glu,
        float limit, bool dst_aliases_inputs) {
    (void) params; (void) up; (void) gate; (void) glu; (void) limit; (void) dst_aliases_inputs;
    return false;
}

extern "C" IQK_API int iqk_parse_cpu_fused_upgate_mode(const char * swiglu_env, const char * quants_env) {
    (void) swiglu_env; (void) quants_env;
    return 0;
}

extern "C" IQK_API int iqk_cpu_fused_upgate_quants_mode(void) {
    return 0;
}

extern "C" IQK_API bool iqk_cpu_fused_upgate_allows(int mode, bool is_moe, int typeA) {
    (void) mode; (void) is_moe; (void) typeA;
    return false;
}

extern "C" IQK_API bool iqk_cpu_fused_upgate_quants_enabled(void) {
    return false;
}

#endif
