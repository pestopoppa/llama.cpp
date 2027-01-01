#define _CRT_SECURE_NO_DEPRECATE // Disables "unsafe" warnings on Windows

#define _USE_MATH_DEFINES // For M_PI on MSVC

#include "ggml-backend-impl.h"
#include "ggml-lever-registry.h"
#include "ggml-backend.h"
#include "traits.h"
#include "ggml-cpu-impl.h"


#include "ggml-impl.h"
#include "quants.h"
#include "ggml-threading.h"
#include "unary-ops.h"
#include "binary-ops.h"
#include "vec.h"
#include "ops.h"
#include "ggml.h"
#include "ggml-c27r6-defaults.h"
#if defined(__linux__)
#include <sys/mman.h>
#endif
#include "gdn-conv-l2-fuse.h"
#include "common.h"

static const char k_c27r6_wave8_cpu_defaults_marker[] __attribute__((used)) =
    GGML_C27R6_WAVE8_CHAMPION_DEFAULTS_MARKER;
#include "exl3.h"

int ggml_cpu_topk_select_enabled(void); // [Q38FN-TOPK-SELECT] defined in ops.cpp

#if defined(GGML_USE_IQK_MULMAT)
#include "iqk/iqk_config.h"
#if defined(IQK_IMPLEMENT)
#include "iqk/iqk_mul_mat.h"
#include "iqk/iqk_quantize.h"
#endif
#endif

#if defined(_MSC_VER) || defined(__MINGW32__)
#include <malloc.h> // using malloc.h with MSC/MINGW
#elif !defined(__FreeBSD__) && !defined(__NetBSD__) && !defined(__OpenBSD__)
#include <alloca.h>
#endif

#include <assert.h>
#include <errno.h>
#include <time.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <float.h>
#include <limits.h>
#include <stdarg.h>
#include <signal.h>
#if defined(__gnu_linux__)
#include <syscall.h>
#endif

#ifdef GGML_USE_OPENMP
#include <omp.h>
#endif

#if defined(__ARM_FEATURE_SVE) || defined(__ARM_FEATURE_MATMUL_INT8)
#undef GGML_USE_LLAMAFILE
#endif

#ifdef GGML_USE_LLAMAFILE
#include "llamafile/sgemm.h"
#endif

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
#    include "spacemit/ime.h"
#endif

// Note: once we move threading into a separate C++ file
// will use std::hardware_destructive_interference_size instead of hardcoding it here
// and we'll use C++ attribute syntax.
#define GGML_CACHE_LINE  64

#if defined(__clang__) || defined(__GNUC__)
#define GGML_CACHE_ALIGN __attribute__((aligned(GGML_CACHE_LINE)))
#endif

#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define GGML_TSAN_ENABLED 1
#endif
#else  // __has_feature
#if defined(__SANITIZE_THREAD__)
#define GGML_TSAN_ENABLED 1
#endif
#endif // __has_feature

#define UNUSED GGML_UNUSED
#define SWAP(x, y, T) do { T SWAP = x; (x) = y; (y) = SWAP; } while (0)

#ifdef GGML_CPU_PROF
// INF-70: the per-call [mm_prof]/[mmid_prof] lines are extremely noisy (797 + 144 lines per
// decode token) and their fprintf cost dominates the measurement.  They now have their own
// env switch, separate from the aggregate profiler.
static int ggml_cpu_prof_mm_flag = -1;
// INF-70 D0-b: sync events per token, MEASURED rather than derived from the node table.
// Only thread 0 increments, so there is no shared-cacheline traffic on the barrier path.
static uint64_t ggml_cpu_prof_barriers   = 0;   // ggml_barrier() calls seen by thread 0
static uint64_t ggml_cpu_prof_solo_runs  = 0;   // INF-70 SYNC-2 collapsed tiny-op runs
static uint64_t ggml_cpu_prof_solo_nodes = 0;   // nodes inside those runs
static uint64_t ggml_cpu_prof_empty_skipped = 0; // zero-element nodes skipped with their barrier
static int      ggml_cpu_prof_barrier_on = 0;   // set by thread 0 for accumulated graphs only
static inline int ggml_cpu_prof_mm_enabled(void) {
    if (ggml_cpu_prof_mm_flag < 0) {
        ggml_cpu_prof_mm_flag = getenv("GGML_CPU_PROF_MM") != NULL ? 1 : 0;
    }
    return ggml_cpu_prof_mm_flag;
}
#endif

// precomputed f32 table for f16 (256 KB) (simd-mappings.h)
float ggml_table_f32_f16[1 << 16];

// precomputed f32 table for e8m0 half (1 KB) (simd-mappings.h)
float ggml_table_f32_e8m0_half[1 << 8];

// precomputed f32 table for ue4m3 (1 KB) (simd-mappings.h)
float ggml_table_f32_ue4m3[1 << 8];

#if defined(__ARM_ARCH)
struct ggml_arm_arch_features_type {
    int sve_cnt;
} ggml_arm_arch_features = { 0 };
#endif

#if defined(__riscv)
struct ggml_riscv_arch_features_type {
    int rvv_vlen;
} ggml_riscv_arch_features = { 0 };
#endif

#if defined(_WIN32)

#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
    #define NOMINMAX
#endif
#include <windows.h>

#if defined(_MSC_VER) && !defined(__clang__)
#define GGML_CACHE_ALIGN __declspec(align(GGML_CACHE_LINE))

typedef volatile LONG atomic_int;
typedef atomic_int atomic_bool;
typedef atomic_int atomic_flag;

#define ATOMIC_FLAG_INIT 0

typedef enum {
    memory_order_relaxed,
    memory_order_consume,
    memory_order_acquire,
    memory_order_release,
    memory_order_acq_rel,
    memory_order_seq_cst
} memory_order;

static void atomic_store(atomic_int * ptr, LONG val) {
    InterlockedExchange(ptr, val);
}
static void atomic_store_explicit(atomic_int * ptr, LONG val, memory_order mo) {
    // TODO: add support for explicit memory order
    InterlockedExchange(ptr, val);
}
static LONG atomic_load(atomic_int * ptr) {
    return InterlockedCompareExchange(ptr, 0, 0);
}
static LONG atomic_load_explicit(atomic_int * ptr, memory_order mo) {
    // TODO: add support for explicit memory order
    return InterlockedCompareExchange(ptr, 0, 0);
}
static LONG atomic_fetch_add(atomic_int * ptr, LONG inc) {
    return InterlockedExchangeAdd(ptr, inc);
}
static LONG atomic_fetch_add_explicit(atomic_int * ptr, LONG inc, memory_order mo) {
    // TODO: add support for explicit memory order
    return InterlockedExchangeAdd(ptr, inc);
}
static atomic_bool atomic_flag_test_and_set(atomic_flag * ptr) {
    return InterlockedExchange(ptr, 1);
}
static void atomic_flag_clear(atomic_flag * ptr) {
    InterlockedExchange(ptr, 0);
}
static void atomic_thread_fence(memory_order mo) {
    MemoryBarrier();
}
#else // clang
#include <stdatomic.h>
#endif

typedef HANDLE pthread_t;

typedef DWORD thread_ret_t;
static int pthread_create(pthread_t * out, void * unused, thread_ret_t(*func)(void *), void * arg) {
    (void) unused;
    HANDLE handle = CreateThread(NULL, 0, (LPTHREAD_START_ROUTINE) func, arg, 0, NULL);
    if (handle == NULL)
    {
        return EAGAIN;
    }

    *out = handle;
    return 0;
}

static int pthread_join(pthread_t thread, void * unused) {
    (void) unused;
    int ret = (int) WaitForSingleObject(thread, INFINITE);
    CloseHandle(thread);
    return ret;
}

static int sched_yield (void) {
    Sleep (0);
    return 0;
}
#else

#include <pthread.h>
#include <stdatomic.h>
#include <sched.h>
#if defined(__FreeBSD__)
#include <pthread_np.h>
#endif

typedef void * thread_ret_t;

#include <sys/types.h>
#include <sys/stat.h>
#include <unistd.h>

#endif

typedef pthread_t ggml_thread_t;

#define GGML_THREADPOOL_N_THREADS_MASK (0xffffU)
#define GGML_THREADPOOL_N_THREADS_BITS (16)

#if defined(__APPLE__)
#include <unistd.h>
#include <mach/mach.h>
#include <TargetConditionals.h>


#endif

static const struct ggml_type_traits_cpu type_traits_cpu[GGML_TYPE_COUNT] = {
    [GGML_TYPE_F32] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_fp32,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_F16] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_fp16,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_f16,
        .vec_dot_type             = GGML_TYPE_F16,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q1_0] = {
        .from_float               = quantize_row_q1_0,
        .vec_dot                  = ggml_vec_dot_q1_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q2_0] = {
        .from_float               = quantize_row_q2_0,
        .vec_dot                  = ggml_vec_dot_q2_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q4_0] = {
        .from_float               = quantize_row_q4_0,
        .vec_dot                  = ggml_vec_dot_q4_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q4_1] = {
        .from_float               = quantize_row_q4_1,
        .vec_dot                  = ggml_vec_dot_q4_1_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q5_0] = {
        .from_float               = quantize_row_q5_0,
        .vec_dot                  = ggml_vec_dot_q5_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q5_1] = {
        .from_float               = quantize_row_q5_1,
        .vec_dot                  = ggml_vec_dot_q5_1_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q8_0] = {
        .from_float               = quantize_row_q8_0,
        .vec_dot                  = ggml_vec_dot_q8_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
#if defined (__ARM_FEATURE_MATMUL_INT8) || defined(__AVX2__)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q8_1] = {
        .from_float               = quantize_row_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
        .nrows                    = 1,
    },
    [GGML_TYPE_MXFP4] = {
        .from_float               = quantize_row_mxfp4,
        .vec_dot                  = ggml_vec_dot_mxfp4_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_NVFP4] = {
        .from_float               = quantize_row_nvfp4,
        .vec_dot                  = ggml_vec_dot_nvfp4_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q2_K] = {
        .from_float               = quantize_row_q2_K,
        .vec_dot                  = ggml_vec_dot_q2_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q3_K] = {
        .from_float               = quantize_row_q3_K,
        .vec_dot                  = ggml_vec_dot_q3_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q4_K] = {
        .from_float               = quantize_row_q4_K,
        .vec_dot                  = ggml_vec_dot_q4_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q5_K] = {
        .from_float               = quantize_row_q5_K,
        .vec_dot                  = ggml_vec_dot_q5_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q6_K] = {
        .from_float               = quantize_row_q6_K,
        .vec_dot                  = ggml_vec_dot_q6_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_IQ2_XXS] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq2_xxs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ2_XS] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq2_xs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ3_XXS] = {
        // NOTE: from_float for iq3 and iq2_s was removed because these quants require initialization in ggml_quantize_init
        //.from_float               = quantize_row_iq3_xxs,
        .vec_dot                  = ggml_vec_dot_iq3_xxs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ3_S] = {
        //.from_float               = quantize_row_iq3_s,
        .vec_dot                  = ggml_vec_dot_iq3_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ2_S] = {
        //.from_float               = quantize_row_iq2_s,
        .vec_dot                  = ggml_vec_dot_iq2_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ1_S] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq1_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ1_M] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq1_m_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ4_NL] = {
        .from_float               = quantize_row_iq4_nl,
        .vec_dot                  = ggml_vec_dot_iq4_nl_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ4_XS] = {
        .from_float               = quantize_row_iq4_xs,
        .vec_dot                  = ggml_vec_dot_iq4_xs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q8_K] = {
        .from_float               = quantize_row_q8_K,
    },
    [GGML_TYPE_BF16] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_bf16,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_bf16,
        .vec_dot_type             = GGML_TYPE_BF16,
        .nrows                    = 1,
    },
    [GGML_TYPE_TQ1_0] = {
        .from_float               = quantize_row_tq1_0,
        .vec_dot                  = ggml_vec_dot_tq1_0_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_TQ2_0] = {
        .from_float               = quantize_row_tq2_0,
        .vec_dot                  = ggml_vec_dot_tq2_0_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_I32] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_i32,
    },
    [GGML_TYPE_EXL3_1] = {
        .from_float               = NULL,
        .vec_dot                  = NULL,   // matrix executor only (exl3.cpp)
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_EXL3_2] = {
        .from_float               = NULL,
        .vec_dot                  = NULL,   // matrix executor only (exl3.cpp)
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_EXL3_3] = {
        .from_float               = NULL,
        .vec_dot                  = NULL,   // matrix executor only (exl3.cpp)
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_EXL3_4] = {
        .from_float               = NULL,
        .vec_dot                  = NULL,   // matrix executor only (exl3.cpp)
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_EXL3_5] = {
        .from_float               = NULL,
        .vec_dot                  = NULL,   // matrix executor only (exl3.cpp)
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_EXL3_6] = {
        .from_float               = NULL,
        .vec_dot                  = NULL,   // matrix executor only (exl3.cpp)
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_EXL3_7] = {
        .from_float               = NULL,
        .vec_dot                  = NULL,   // matrix executor only (exl3.cpp)
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_EXL3_8] = {
        .from_float               = NULL,
        .vec_dot                  = NULL,   // matrix executor only (exl3.cpp)
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_EXL3M_1] = {
        .from_float               = NULL,
        .vec_dot                  = NULL,   // matrix executor only (exl3.cpp)
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_EXL3M_2] = {
        .from_float               = NULL,
        .vec_dot                  = NULL,   // matrix executor only (exl3.cpp)
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_EXL3M_3] = {
        .from_float               = NULL,
        .vec_dot                  = NULL,   // matrix executor only (exl3.cpp)
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_EXL3M_4] = {
        .from_float               = NULL,
        .vec_dot                  = NULL,   // matrix executor only (exl3.cpp)
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_EXL3M_5] = {
        .from_float               = NULL,
        .vec_dot                  = NULL,   // matrix executor only (exl3.cpp)
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_EXL3M_6] = {
        .from_float               = NULL,
        .vec_dot                  = NULL,   // matrix executor only (exl3.cpp)
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_EXL3M_7] = {
        .from_float               = NULL,
        .vec_dot                  = NULL,   // matrix executor only (exl3.cpp)
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_EXL3M_8] = {
        .from_float               = NULL,
        .vec_dot                  = NULL,   // matrix executor only (exl3.cpp)
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
};

const struct ggml_type_traits_cpu * ggml_get_type_traits_cpu(enum ggml_type type) {
    return &type_traits_cpu[type];
}

//
// Threading defs
//

typedef pthread_t          ggml_thread_t;

#if defined(_WIN32)

typedef CONDITION_VARIABLE ggml_cond_t;
typedef SRWLOCK            ggml_mutex_t;

#define ggml_mutex_init(m)   InitializeSRWLock(m)
#define ggml_mutex_destroy(m)
#define ggml_mutex_lock(m)   AcquireSRWLockExclusive(m)
#define ggml_mutex_unlock(m) ReleaseSRWLockExclusive(m)
#define ggml_mutex_lock_shared(m)   AcquireSRWLockShared(m)
#define ggml_mutex_unlock_shared(m) ReleaseSRWLockShared(m)

#define ggml_cond_init(c)    InitializeConditionVariable(c)
#define ggml_cond_destroy(c)
#define ggml_cond_wait(c, m) SleepConditionVariableSRW(c, m, INFINITE, CONDITION_VARIABLE_LOCKMODE_SHARED)
#define ggml_cond_broadcast(c) WakeAllConditionVariable(c)

#define ggml_thread_create pthread_create
#define ggml_thread_join   pthread_join

#else

typedef pthread_cond_t     ggml_cond_t;
typedef pthread_mutex_t    ggml_mutex_t;

#define ggml_mutex_init(m)          pthread_mutex_init(m, NULL)
#define ggml_mutex_destroy(m)       pthread_mutex_destroy(m)
#define ggml_mutex_lock(m)          pthread_mutex_lock(m)
#define ggml_mutex_unlock(m)        pthread_mutex_unlock(m)
#define ggml_mutex_lock_shared(m)   pthread_mutex_lock(m)
#define ggml_mutex_unlock_shared(m) pthread_mutex_unlock(m)

#define ggml_lock_init(x)    UNUSED(x)
#define ggml_lock_destroy(x) UNUSED(x)
#if defined(__x86_64__) || (defined(_MSC_VER) && defined(_M_AMD64))
#define ggml_lock_lock(x)    _mm_pause()
#else
#define ggml_lock_lock(x)    UNUSED(x)
#endif
#define ggml_lock_unlock(x)  UNUSED(x)

#define GGML_LOCK_INITIALIZER 0
#define ggml_cond_init(c)      pthread_cond_init(c, NULL)
#define ggml_cond_destroy(c)   pthread_cond_destroy(c)
#define ggml_cond_wait(c, m)   pthread_cond_wait(c, m)
#define ggml_cond_broadcast(c) pthread_cond_broadcast(c)

#define ggml_thread_create pthread_create
#define ggml_thread_join   pthread_join

#endif

// Threadpool def
#define GGML_CONV_FWD_MAX 256

// OPT-3: per-CCD group of the hierarchical barrier (8 threads = one Zen CCD).
#define GGML_CCD_BAR_GROUP      8
#define GGML_CCD_BAR_MIN_THREADS 16   // n_threads <= this always uses the stock barrier
#define GGML_CCD_BAR_MAX_GROUPS ((GGML_MAX_N_THREADS + GGML_CCD_BAR_GROUP - 1) / GGML_CCD_BAR_GROUP)
struct ggml_ccd_bar_grp {
    atomic_int GGML_CACHE_ALIGN count; // arrivals this round (written by group members only)
    atomic_int GGML_CACHE_ALIGN gen;   // generation; group peers spin here (L3-local line)
};

#if defined(_MSC_VER) && !defined(__clang__)
#define GGML_CCD_TLS __declspec(thread)
#else
#define GGML_CCD_TLS _Thread_local
#endif
// compute-thread index for the current graph; set on entry to ggml_graph_compute_thread
static GGML_CCD_TLS int ggml_ccd_bar_tid = -1;
struct ggml_threadpool {
    ggml_mutex_t mutex;       // mutex for cond.var
    ggml_cond_t  cond;        // cond.var for waiting for new work

    struct ggml_cgraph * cgraph;
    struct ggml_cplan  * cplan;

    // synchronization primitives
    atomic_int n_graph;       // updated when there is work to be done (i.e each graph) holds graph and active thread counts.
    atomic_int GGML_CACHE_ALIGN n_barrier;
    atomic_int GGML_CACHE_ALIGN n_barrier_passed;
    atomic_int GGML_CACHE_ALIGN current_chunk; // currently processing chunk during Mat_Mul, shared between all the threads.

    // OPT-3 (GGML_CPU_CCD_BARRIER=1): 2-level per-CCD barrier state; each field on its own 64B line
    int ccd_barrier;          // 0 = stock barrier (default), 1 = hierarchical for n_threads > 16
    atomic_int GGML_CACHE_ALIGN ccd_root_count;
    atomic_int GGML_CACHE_ALIGN ccd_root_gen;
    struct ggml_ccd_bar_grp ccd_grp[GGML_CCD_BAR_MAX_GROUPS];

    // these are atomic as an annotation for thread-sanitizer
    atomic_bool stop;         // Used for stopping the threadpool altogether
    atomic_bool pause;        // Used for pausing the threadpool or individual threads
    atomic_int  abort;        // Used for aborting processing of a graph

    struct ggml_compute_state * workers;   // per thread state
    int          n_threads;   // Number of threads in the pool
    int32_t      prio;        // Scheduling priority
    uint32_t     poll;        // Polling level (0 - no polling)

    enum ggml_status ec;

    // AK-CPU-CONV-STATE-FWD: forwarded (CONCAT, GET_ROWS) pairs for the graph being computed
    int n_conv_fwd;
    struct { struct ggml_tensor * concat, * R; } conv_fwd[GGML_CONV_FWD_MAX];
    // Wave 20A (GGML_CPU_GDN_STATE_FWD): forwarded (GDN, GET_ROWS, CPY) tuples for ssm_states_all
    int n_gdn_fwd;
    struct {
        struct ggml_tensor * gdn;
        struct ggml_tensor * R_in;
        struct ggml_tensor * C_out;
        const struct ggml_tensor * dst_out;
    } gdn_fwd[128];
    // OPT-131 (GGML_CPU_MAMBA2_STATE_FWD=1): forwarded (SSM_SCAN, CPY) pairs writing state into the cache
    int n_ssm_fwd;
    struct {
        struct ggml_tensor * scan;
        struct ggml_tensor * cpy;
        const struct ggml_tensor * dst_out;
    } ssm_fwd[128];
    // Wave10: elided dead QSA sparse mask ops (FILL(-inf), FILL(0), SET_ROWS, ADD) under FA_SPARSE_TOPK
    int n_qsa_skip;
    struct ggml_tensor * qsa_skip[256];
    // C25-CPU-HC-FUSE: opaque non-owning ggml_cpu_hc_entry* active for this graph evaluation
    void * hc_plan;
    // OPT-242 (GGML_CPU_GRAPH_DISPATCH_PLAN=1): per-node dispatch flag bytes, rebuilt every evaluation
    uint8_t * dplan;          // active plan for this evaluation; NULL = live predicates (knob off / use_ref)
    uint8_t * dplan_buf;      // owned storage, dplan_cap bytes
    int       dplan_cap;
    // DS41 OPT-2 HiNa-MoE (GGML_CPU_HINA_MOE=1): immutable ith -> (cpu, NUMA node) table,
    // filled once at threadpool creation (single-threaded) so every worker derives the SAME
    // row partition. hina_ok == false => stock partition.
    bool    hina_ok;
    int8_t  hina_tnode [GGML_MAX_N_THREADS];
    int16_t hina_tcpu  [GGML_MAX_N_THREADS];
    bool    hina_tpinned[GGML_MAX_N_THREADS];
};

// Per-thread state
struct ggml_compute_state {
#ifndef GGML_USE_OPENMP
    ggml_thread_t thrd;
    int  last_graph;
    bool pending;
#endif
    bool cpumask[GGML_MAX_N_THREADS];
    struct ggml_threadpool * threadpool;
    int ith;
};

// Helpers for polling loops
#if defined(__aarch64__) && ( defined(__clang__) || defined(__GNUC__) )
static inline void ggml_thread_cpu_relax(void) {
    __asm__ volatile("yield" ::: "memory");
}
#elif defined(__x86_64__)
static inline void ggml_thread_cpu_relax(void) {
    _mm_pause();
}
#elif defined(__riscv)
static inline void ggml_thread_cpu_relax(void) {
    #ifdef __riscv_zihintpause
        __asm__ __volatile__ ("pause");
    #else
        /* Encoding of the pause instruction */
        __asm__ __volatile__ (".4byte 0x100000F");
    #endif
}
#else
static inline void ggml_thread_cpu_relax(void) {;}
#endif

//
// NUMA support
//

#define GGML_NUMA_MAX_NODES 8
#define GGML_NUMA_MAX_CPUS 512

struct ggml_numa_node {
    uint32_t cpus[GGML_NUMA_MAX_CPUS]; // hardware threads on this node
    uint32_t n_cpus;
};

struct ggml_numa_nodes {
    enum ggml_numa_strategy numa_strategy;
    struct ggml_numa_node nodes[GGML_NUMA_MAX_NODES];
    uint32_t n_nodes;
    uint32_t total_cpus; // hardware threads on system
    uint32_t current_node; // node on which main process is execting
#if defined(__gnu_linux__)
    cpu_set_t cpuset; // cpuset from numactl
#else
    uint32_t cpuset; // no NUMA support outside of Linux at this time. Use a portable datatype
#endif
};

//
// ggml state
//

struct ggml_state {
    struct ggml_numa_nodes numa;
};

static struct ggml_state g_state = {0};

// OPT-3: 2-level hierarchical sense-reversing (generation) barrier.
// Threads [8g, 8g+8) form group g.  Each thread snapshots its group gen, then arrives on the
// group counter.  The LAST arriver of a group (not a fixed leader: avoids an extra handoff wait)
// is the group's representative: it resets the group counter, snapshots root gen, and arrives on
// the root counter.  The last representative resets the root counter and bumps root gen; every
// other representative spins on root gen.  Each representative then bumps its group gen, which
// releases the <=7 peers spinning on that CCD-local line.  Counters are reset (relaxed) strictly
// before the seq_cst gen bump that releases anyone who could re-arrive, so the next round always
// sees count == 0.  Gens only need to differ from the snapshot (no ABA): a gen cannot advance
// again until every member of that group -- including the spinner -- has arrived once more.
static void ggml_barrier_ccd(struct ggml_threadpool * tp, int n_threads) {
    const int tid = ggml_ccd_bar_tid;
    GGML_ASSERT(tid >= 0 && tid < n_threads);

    const int g        = tid / GGML_CCD_BAR_GROUP;
    const int n_groups = (n_threads + GGML_CCD_BAR_GROUP - 1) / GGML_CCD_BAR_GROUP;
    const int g_size   = MIN(GGML_CCD_BAR_GROUP, n_threads - g * GGML_CCD_BAR_GROUP);
    struct ggml_ccd_bar_grp * grp = &tp->ccd_grp[g];

    const int g_gen = atomic_load_explicit(&grp->gen, memory_order_relaxed);

    // level 1: arrive on the CCD-local counter (full seq-cst fence)
    if (atomic_fetch_add_explicit(&grp->count, 1, memory_order_seq_cst) == g_size - 1) {
        atomic_store_explicit(&grp->count, 0, memory_order_relaxed);

        // level 2: group representative arrives on the root
        const int r_gen = atomic_load_explicit(&tp->ccd_root_gen, memory_order_relaxed);
        if (atomic_fetch_add_explicit(&tp->ccd_root_count, 1, memory_order_seq_cst) == n_groups - 1) {
            atomic_store_explicit(&tp->ccd_root_count, 0, memory_order_relaxed);
            atomic_fetch_add_explicit(&tp->ccd_root_gen, 1, memory_order_seq_cst);
        } else {
            while (atomic_load_explicit(&tp->ccd_root_gen, memory_order_relaxed) == r_gen) {
                ggml_thread_cpu_relax();
            }
            #ifdef GGML_TSAN_ENABLED
            atomic_fetch_add_explicit(&tp->ccd_root_gen, 0, memory_order_seq_cst);
            #else
            atomic_thread_fence(memory_order_seq_cst);
            #endif
        }

        // release the CCD-local peers (full seq-cst fence)
        atomic_fetch_add_explicit(&grp->gen, 1, memory_order_seq_cst);
        return;
    }

    while (atomic_load_explicit(&grp->gen, memory_order_relaxed) == g_gen) {
        ggml_thread_cpu_relax();
    }
    #ifdef GGML_TSAN_ENABLED
    atomic_fetch_add_explicit(&grp->gen, 0, memory_order_seq_cst);
    #else
    atomic_thread_fence(memory_order_seq_cst);
    #endif
}

void ggml_barrier(struct ggml_threadpool * tp) {
    int n_threads = atomic_load_explicit(&tp->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK;
#ifdef GGML_CPU_PROF
#ifdef GGML_USE_OPENMP
    if (ggml_cpu_prof_barrier_on && omp_get_thread_num() == 0) {
        ggml_cpu_prof_barriers++;
    }
#endif
#endif
    if (n_threads == 1) {
        return;
    }

#ifndef GGML_USE_OPENMP
    if (tp->ccd_barrier && n_threads > GGML_CCD_BAR_MIN_THREADS && n_threads <= GGML_MAX_N_THREADS) {
        ggml_barrier_ccd(tp, n_threads);
        return;
    }
#endif

#ifdef GGML_USE_OPENMP
    // Let the runtime park oversubscribed workers and perform its barrier task scheduling.
    #pragma omp barrier
#else
    int n_passed = atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed);

    // enter barrier (full seq-cst fence)
    int n_barrier = atomic_fetch_add_explicit(&tp->n_barrier, 1, memory_order_seq_cst);

    if (n_barrier == (n_threads - 1)) {
        // last thread
        atomic_store_explicit(&tp->n_barrier, 0, memory_order_relaxed);

        // exit barrier (full seq-cst fence)
        atomic_fetch_add_explicit(&tp->n_barrier_passed, 1, memory_order_seq_cst);
        return;
    }

    // wait for other threads
    while (atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed) == n_passed) {
        ggml_thread_cpu_relax();
    }

    // exit barrier (full seq-cst fence)
    // TSAN doesn't support standalone fence yet, we use a dummy read-modify-write instead
    #ifdef GGML_TSAN_ENABLED
    atomic_fetch_add_explicit(&tp->n_barrier_passed, 0, memory_order_seq_cst);
    #else
    atomic_thread_fence(memory_order_seq_cst);
    #endif
#endif
}

void ggml_threadpool_chunk_set(struct ggml_threadpool * tp, int value) {
    atomic_store_explicit(&tp->current_chunk, value, memory_order_relaxed);
}

int ggml_threadpool_chunk_add(struct ggml_threadpool * tp, int value) {
    return atomic_fetch_add_explicit(&tp->current_chunk, value, memory_order_relaxed);
}

#if defined(__gnu_linux__)
static cpu_set_t ggml_get_numa_affinity(void) {
    cpu_set_t cpuset;
    pthread_t thread;
    thread = pthread_self();
    CPU_ZERO(&cpuset);
    pthread_getaffinity_np(thread, sizeof(cpu_set_t), &cpuset);
    return cpuset;
}
#else
static uint32_t ggml_get_numa_affinity(void) {
    return 0; // no NUMA support
}
#endif

void ggml_numa_init(enum ggml_numa_strategy numa_flag) {
    if (g_state.numa.n_nodes > 0) {
        fprintf(stderr, "ggml_numa_init: NUMA already initialized\n");

        return;
    }

#if defined(__gnu_linux__)
    struct stat st;
    char path[256];
    int rv;

    // set numa scheme
    g_state.numa.numa_strategy = numa_flag;

    GGML_PRINT_DEBUG("numa strategy %u\n",g_state.numa.numa_strategy);

    g_state.numa.cpuset = ggml_get_numa_affinity();

    // enumerate nodes
    while (g_state.numa.n_nodes < GGML_NUMA_MAX_NODES) {
        rv = snprintf(path, sizeof(path), "/sys/devices/system/node/node%u", g_state.numa.n_nodes);
        GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
        if (stat(path, &st) != 0) { break; }
        ++g_state.numa.n_nodes;
    }

    // enumerate CPUs
    while (g_state.numa.total_cpus < GGML_NUMA_MAX_CPUS) {
        rv = snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u", g_state.numa.total_cpus);
        GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
        if (stat(path, &st) != 0) { break; }
        ++g_state.numa.total_cpus;
    }

    GGML_PRINT_DEBUG("found %u numa nodes, %u CPUs\n", g_state.numa.n_nodes, g_state.numa.total_cpus);

    // figure out which node we're on
    uint current_cpu;
    int getcpu_ret = 0;
#if __GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ > 33) || defined(__COSMOPOLITAN__)
    getcpu_ret = getcpu(&current_cpu, &g_state.numa.current_node);
#else
    // old glibc doesn't have a wrapper for this call. Fall back on direct syscall
#   if !defined(SYS_getcpu) && defined(SYS_get_cpu)
#       define SYS_getcpu SYS_get_cpu // some older glibc versions use this name
#   endif
    getcpu_ret = syscall(SYS_getcpu, &current_cpu, &g_state.numa.current_node);
#endif

    if (g_state.numa.n_nodes < 1 || g_state.numa.total_cpus < 1 || getcpu_ret != 0) {
        g_state.numa.n_nodes = 0;
        return;
    }

    GGML_PRINT_DEBUG("found our process on numa node %u, CPU %u\n", g_state.numa.current_node, current_cpu);

    for (uint32_t n = 0; n < g_state.numa.n_nodes; ++n) {
        struct ggml_numa_node * node = &g_state.numa.nodes[n];
        GGML_PRINT_DEBUG("CPUs on node %u:", n);
        node->n_cpus = 0;
        for (uint32_t c = 0; c < g_state.numa.total_cpus; ++c) {
            rv = snprintf(path, sizeof(path), "/sys/devices/system/node/node%u/cpu%u", n, c);
            GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
            if (stat(path, &st) == 0) {
                node->cpus[node->n_cpus++] = c;
                GGML_PRINT_DEBUG(" %u", c);
            }
        }
        GGML_PRINT_DEBUG("\n");
    }

    if (ggml_is_numa()) {
        FILE *fptr = fopen("/proc/sys/kernel/numa_balancing", "r");
        if (fptr != NULL) {
            char buf[42];
            if (fgets(buf, sizeof(buf), fptr) && strncmp(buf, "0\n", sizeof(buf)) != 0) {
                GGML_LOG_WARN("/proc/sys/kernel/numa_balancing is enabled, this has been observed to impair performance\n");
            }
            fclose(fptr);
        }
    }
#else
    UNUSED(numa_flag);
    // TODO
#endif
}

bool ggml_is_numa(void) {
    return g_state.numa.n_nodes > 1;
}

#if defined(__ARM_ARCH)
#if defined(__aarch64__) && defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
static void ggml_init_arm_arch_features(void) {
    ggml_arm_arch_features.sve_cnt = svcntb();
}
#else
static void ggml_init_arm_arch_features(void) {}
#endif
#endif // __ARM_ARCH

#if defined(__riscv) && defined(__riscv_v_intrinsic)
#include <riscv_vector.h>
static void ggml_init_riscv_arch_features(void) {
    ggml_riscv_arch_features.rvv_vlen = __riscv_vlenb();
}
#else
static void ggml_init_riscv_arch_features(void) {}
#endif

struct ggml_tensor * ggml_new_i32(struct ggml_context * ctx, int32_t value) {
    GGML_ASSERT(!ggml_get_no_alloc(ctx));

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);

    ggml_set_i32(result, value);

    return result;
}

struct ggml_tensor * ggml_new_f32(struct ggml_context * ctx, float value) {
    GGML_ASSERT(!ggml_get_no_alloc(ctx));

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);

    ggml_set_f32(result, value);

    return result;
}

struct ggml_tensor * ggml_set_i32 (struct ggml_tensor * tensor, int32_t value) {
    const int n     = ggml_nrows(tensor);
    const int nc    = tensor->ne[0];
    const size_t n1 = tensor->nb[1];

    char * const data = tensor->data;

    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                assert(tensor->nb[0] == sizeof(int8_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i8(nc, (int8_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I16:
            {
                assert(tensor->nb[0] == sizeof(int16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i16(nc, (int16_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I32:
            {
                assert(tensor->nb[0] == sizeof(int32_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i32(nc, (int32_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_F16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f16(nc, (ggml_fp16_t *)(data + i*n1), GGML_CPU_FP32_TO_FP16(value));
                }
            } break;
        case GGML_TYPE_BF16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_bf16(nc, (ggml_bf16_t *)(data + i*n1), GGML_FP32_TO_BF16(value));
                }
            } break;
        case GGML_TYPE_F32:
            {
                assert(tensor->nb[0] == sizeof(float));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f32(nc, (float *)(data + i*n1), value);
                }
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    return tensor;
}

struct ggml_tensor * ggml_set_f32(struct ggml_tensor * tensor, float value) {
    const int n     = ggml_nrows(tensor);
    const int nc    = tensor->ne[0];
    const size_t n1 = tensor->nb[1];

    char * const data = tensor->data;

    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                assert(tensor->nb[0] == sizeof(int8_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i8(nc, (int8_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I16:
            {
                assert(tensor->nb[0] == sizeof(int16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i16(nc, (int16_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I32:
            {
                assert(tensor->nb[0] == sizeof(int32_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i32(nc, (int32_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_F16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f16(nc, (ggml_fp16_t *)(data + i*n1), GGML_CPU_FP32_TO_FP16(value));
                }
            } break;
        case GGML_TYPE_BF16:
            {
                assert(tensor->nb[0] == sizeof(ggml_bf16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_bf16(nc, (ggml_bf16_t *)(data + i*n1), GGML_FP32_TO_BF16(value));
                }
            } break;
        case GGML_TYPE_F32:
            {
                assert(tensor->nb[0] == sizeof(float));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f32(nc, (float *)(data + i*n1), value);
                }
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    return tensor;
}

int32_t ggml_get_i32_1d(const struct ggml_tensor * tensor, int i) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        return ggml_get_i32_nd(tensor, id[0], id[1], id[2], id[3]);
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int8_t));
                return ((int8_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int16_t));
                return ((int16_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int32_t));
                return ((int32_t *)(tensor->data))[i];
            }
        case GGML_TYPE_F16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_fp16_t));
                return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_BF16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_bf16_t));
                return GGML_BF16_TO_FP32(((ggml_bf16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_F32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(float));
                return ((float *)(tensor->data))[i];
            }
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

void ggml_set_i32_1d(const struct ggml_tensor * tensor, int i, int32_t value) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        ggml_set_i32_nd(tensor, id[0], id[1], id[2], id[3], value);
        return;
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int8_t));
                ((int8_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int16_t));
                ((int16_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int32_t));
                ((int32_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_F16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_fp16_t));
                ((ggml_fp16_t *)(tensor->data))[i] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_bf16_t));
                ((ggml_bf16_t *)(tensor->data))[i] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(float));
                ((float *)(tensor->data))[i] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

int32_t ggml_get_i32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            return ((int8_t *) data)[0];
        case GGML_TYPE_I16:
            return ((int16_t *) data)[0];
        case GGML_TYPE_I32:
            return ((int32_t *) data)[0];
        case GGML_TYPE_F16:
            return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *) data)[0]);
        case GGML_TYPE_BF16:
            return GGML_BF16_TO_FP32(((ggml_bf16_t *) data)[0]);
        case GGML_TYPE_F32:
            return ((float *) data)[0];
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_set_i32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3, int32_t value) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(data))[0] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(data))[0] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(data))[0] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

float ggml_get_f32_1d(const struct ggml_tensor * tensor, int i) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        return ggml_get_f32_nd(tensor, id[0], id[1], id[2], id[3]);
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                return ((int8_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I16:
            {
                return ((int16_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I32:
            {
                return ((int32_t *)(tensor->data))[i];
            }
        case GGML_TYPE_F16:
            {
                return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_BF16:
            {
                return GGML_BF16_TO_FP32(((ggml_bf16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_F32:
            {
                return ((float *)(tensor->data))[i];
            }
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

void ggml_set_f32_1d(const struct ggml_tensor * tensor, int i, float value) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        ggml_set_f32_nd(tensor, id[0], id[1], id[2], id[3], value);
        return;
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(tensor->data))[i] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(tensor->data))[i] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(tensor->data))[i] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

float ggml_get_f32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            return ((int8_t *) data)[0];
        case GGML_TYPE_I16:
            return ((int16_t *) data)[0];
        case GGML_TYPE_I32:
            return ((int32_t *) data)[0];
        case GGML_TYPE_F16:
            return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *) data)[0]);
        case GGML_TYPE_BF16:
            return GGML_BF16_TO_FP32(((ggml_bf16_t *) data)[0]);
        case GGML_TYPE_F32:
            return ((float *) data)[0];
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_set_f32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3, float value) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(data))[0] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(data))[0] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(data))[0] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

////////////////////////////////////////////////////////////////////////////////

// ggml_compute_forward_mul_mat

// INF-70 D1: the mul_mat chunk plan, factored out unchanged so the batch-1 fast path
// can decide *before* quantizing src1 whether the shared chunk counter is ever read.
static inline void ggml_mul_mat_chunk_plan(
        const int64_t nr0, const int64_t nr1, const int nth,
        int64_t * nchunk0, int64_t * nchunk1) {

    // Now select a reasonable chunk size.
    int chunk_size = 16;

    // We need to step up the size if it's small
    if (nr0 == 1 || nr1 == 1) {
        chunk_size = 64;
    }

    // distribute the work across the inner or outer loop based on which one is larger
    // The number of chunks in the 0/1 dim.
    // CEIL(nr0/chunk_size)
    int64_t c0 = (nr0 + chunk_size - 1) / chunk_size;
    int64_t c1 = (nr1 + chunk_size - 1) / chunk_size;

    // If the chunking is poor for the number of threads on this setup, scrap the whole plan.  Re-chunk it by thread.
    //   Also, chunking by thread was measured to have perform better on NUMA systems.  See https://github.com/ggml-org/llama.cpp/pull/6915
    //   In theory, chunking should be just as useful on NUMA and non NUMA systems, but testing disagreed with that.
    if (c0 * c1 < nth * 4 || ggml_is_numa()) {
        // distribute the thread work across the inner or outer loop based on which one is larger
        c0 = nr0 > nr1 ? nth : 1; // parallelize by src0 rows
        c1 = nr0 > nr1 ? 1 : nth; // parallelize by src1 rows
    }

    *nchunk0 = c0;
    *nchunk1 = c1;
}

// GGML_CPU_D1_MAX_K: widest single-row src1 (in elements) that D1 quantizes privately on every
// thread. Wider rows are quantized once, split by K across the team into shared wdata, at the cost
// of one ggml_barrier. 0 = always share, a huge value = always private. Bit-identical either way.
static int64_t ggml_cpu_d1_max_k = 4096; // set once in ggml_cpu_init(), read-only after

static inline bool ggml_cpu_rowexact_batch(const struct ggml_compute_params * params, int64_t ne11);

// Zen5 AVX-512 VNNI Q8_0 GEMV gate:
//   default / 1 = auto (4-row for nth <= 32, 1-row streaming ZMM for nth > 32)
//   2           = force 4-row for any thread count
//   3           = force 2-row for any thread count (96 streams at 48T)
//   4           = force 1-row for any thread count (48 streams at 48T)
//   0           = disabled everywhere (stock ggml_vec_dot_q8_0_q8_0)
static inline int ggml_cpu_q8_0_zmm_rows(int nth) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX512F__) && defined(__F16C__)
    static int mode = -1;
    if (mode < 0) {
        const char * e = getenv("GGML_CPU_Q8_0_4ROW_ZMM");
        if (e == NULL || e[0] == '\0') {
            mode = 1;
        } else {
            mode = atoi(e);
        }
    }
    if (mode == 4) {
        return 1;
    }
    if (mode == 3) {
        return 2;
    }
    if (mode == 2) {
        return 4;
    }
    if (mode == 1) {
        return (nth <= 32) ? 4 : 1;
    }
    return 0;
#else
    GGML_UNUSED(nth);
    return 0;
#endif
}

// D6 small dense GEMV (ds41-verify d6_small_gemv_audit OPT-1/2/4), opt-in GGML_CPU_D6_SMALL_GEMV=1:
//   a) byte-capped active threads for batch-1 dense MUL_MAT:
//      nth_eff = clamp(ceil(weight_bytes / GGML_CPU_D6_BYTES_PER_THREAD [1 MiB]), GGML_CPU_D6_MIN_THREADS [4], nth)
//   b) Q8_0 ZMM kernel chosen by rows-per-thread (<=256 -> 4-row, else 2-row) instead of 1-row at nth>32
//   c) chunk rows rounded up to a multiple of 16 (64B dst line); a <16-row tail chunk is merged into the
//      previous one so every chunk is >=16 rows and 4-aligned -> each row sees the same Q8_0 kernel path
//      (4-row group vs tail) for any nth_eff, i.e. output is invariant to the byte cap / thread count.
static int ggml_cpu_d6_small_gemv_enabled(void) {
    static int mode = -1;
    if (mode < 0) {
        const char * e = getenv("GGML_CPU_D6_SMALL_GEMV");
        mode = (e != NULL && atoi(e) > 0) ? 1 : 0;
    }
    return mode;
}

static int64_t ggml_cpu_d6_env_i64(const char * name, int64_t def, int64_t lo) {
    const char * e = getenv(name);
    if (e == NULL || e[0] == '\0') {
        return def;
    }
    const long long v = atoll(e);
    return v < lo ? lo : (int64_t) v;
}

// Returns true (and fills the plan) when the D6 plan applies to this batch-1 dense MUL_MAT.
static bool ggml_cpu_d6_small_gemv_plan(const struct ggml_tensor * src0, int64_t nr0, int64_t nr1, int nth,
        int64_t * nchunk0, int64_t * dr0_out, int * zmm_rows) {
    if (!ggml_cpu_d6_small_gemv_enabled() || nr1 != 1 || nr0 < 64 || nth < 1 ||
        src0->ne[2] != 1 || src0->ne[3] != 1) {
        return false;
    }
    static int64_t bytes_per_thread = -1;
    static int64_t min_threads      = -1;
    if (bytes_per_thread < 0) {
        bytes_per_thread = ggml_cpu_d6_env_i64("GGML_CPU_D6_BYTES_PER_THREAD", (int64_t) 1 << 20, 4096);
        min_threads      = ggml_cpu_d6_env_i64("GGML_CPU_D6_MIN_THREADS", 4, 1);
    }
    const int64_t wbytes = (int64_t) ggml_nbytes(src0);
    int64_t nth_eff = (wbytes + bytes_per_thread - 1) / bytes_per_thread;
    nth_eff = MAX(nth_eff, min_threads);
    nth_eff = MIN(nth_eff, (int64_t) nth);
    nth_eff = MIN(nth_eff, nr0 / 16);   // >=16 rows per chunk
    nth_eff = MAX(nth_eff, (int64_t) 1);

    int64_t dr0 = (nr0 + nth_eff - 1) / nth_eff;
    dr0 = (dr0 + 15) & ~(int64_t) 15;
    int64_t nc0 = (nr0 + dr0 - 1) / dr0;
    if (nc0 > 1 && nr0 - (nc0 - 1) * dr0 < 16) {
        nc0 -= 1;   // last chunk absorbs the short tail (ir0_end = nr0)
    }
    *nchunk0 = nc0;
    *dr0_out = dr0;

    int zr = 0;
    if (src0->type == GGML_TYPE_Q8_0) {
        const char * e = getenv("GGML_CPU_Q8_0_4ROW_ZMM");
        if (e != NULL && e[0] != '\0' && atoi(e) != 1) {
            zr = -1;   // explicit A/B override wins: keep ggml_cpu_q8_0_zmm_rows(nth)
        } else {
            zr = (ggml_cpu_q8_0_zmm_rows(nth) > 0 && ggml_lever_enabled(GGML_LEVER_C1_AVX512_ZMM_REPACK)) ? (dr0 <= 256 ? 4 : 2) : 0;
            if (zr > 0) { ggml_lever_record_fire(GGML_LEVER_C1_AVX512_ZMM_REPACK, 0); }
        }
    }
    *zmm_rows = zr;
    return true;
}

static inline bool ggml_cpu_bf16_zmm_enabled(void) {
#if defined(__AVX512BF16__) && defined(__AVX512F__)
    const char * e = getenv("GGML_CPU_BF16_ZMM");
    return e == NULL || e[0] == '\0' || atoi(e) != 0;
#else
    return false;
#endif
}

// Narrow Q8_0 MUL_MAT (few rows per thread, or few blocks per row). Decided from the weight shape only, so
// every thread count and row split runs the same bit-exact kernel. GGML_CPU_Q8_0_NARROW=0 disables it.
// Defined in arch/x86/quants.c.
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX512F__) && defined(__F16C__)
bool ggml_cpu_q8_0_narrow_enabled(void);
void ggml_gemv_q8_0_q8_0_narrow_avx512(int n, int nrows, float * GGML_RESTRICT dst, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy);
#endif

static inline bool ggml_cpu_q8_0_narrow(const struct ggml_compute_params * params, const struct ggml_tensor * src0) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX512F__) && defined(__F16C__)
    return src0->type == GGML_TYPE_Q8_0 && !params->use_ref &&
        (src0->ne[0] <= 512 || src0->ne[1] <= 512) && ggml_cpu_q8_0_narrow_enabled();
#else
    GGML_UNUSED(params);
    GGML_UNUSED(src0);
    return false;
#endif
}

static void ggml_compute_forward_mul_mat_one_chunk(
    const struct ggml_compute_params * params,
    struct ggml_tensor * dst,
    const enum ggml_type type,
    const int64_t num_rows_per_vec_dot,
    const int64_t ir0_start,
    const int64_t ir0_end,
    const int64_t ir1_start,
    const int64_t ir1_end,
    const void * src1_wdata,
    const int d6_zmm_rows,
    const bool vnni4) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const bool src1_cont = ggml_is_contiguous(src1);

    ggml_vec_dot_t const vec_dot      = type_traits_cpu[type].vec_dot;
    enum ggml_type const vec_dot_type = type_traits_cpu[type].vec_dot_type;

    // broadcast factors
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    //printf("ir0_start = %6lld, ir0_end = %6lld, ir1_start = %6lld, ir1_end = %6lld\n", ir0_start, ir0_end, ir1_start, ir1_end);

    // threads with no work simply yield (not sure if it helps)
    if (ir0_start >= ir0_end || ir1_start >= ir1_end) {
        return;
    }

    // INF-70 D1: src1_wdata is params->wdata on the shared path and this thread's private
    // slice on the batch-1 path; identical bytes either way.
    const void * wdata = (src1->type == vec_dot_type) ? src1->data : src1_wdata;
    const size_t row_size = ggml_row_size(vec_dot_type, ne10);

    assert(ne12 % ne02 == 0);
    assert(ne13 % ne03 == 0);

    ggml_vec_dot_t const float_dot_4 = !params->use_ref && num_rows_per_vec_dot == 1 && ne11 <= 8
        ? ggml_vec_dot_float_multirow(type) : NULL;

    // block-tiling attempt
    const int64_t blck_0 = 16;
    const int64_t blck_1 = 16;

    const size_t src1_col_stride = src1_cont || src1->type != vec_dot_type ? row_size : nb11;

    // attempt to reduce false-sharing (does not seem to make a difference)
    // 16 * 2, accounting for mmla kernels
    float tmp[32];

#if defined(__AVX512BF16__) && defined(__AVX512F__)
    if (type == GGML_TYPE_BF16 && num_rows_per_vec_dot == 1 && !params->use_ref &&
            ne11 <= 8 && ggml_cpu_bf16_zmm_enabled()) {
        const int rows = ne00 <= 256 || (params->nth > 32 && ne00 >= 4096) ? 1 :
            ne00 >= 4096 ? 2 : 4;
        for (int64_t ir1 = ir1_start; ir1 < ir1_end;) {
            const int64_t i13 = ir1 / (ne12 * ne1);
            const int64_t i12 = (ir1 - i13 * ne12 * ne1) / ne1;
            const int64_t i11 = ir1 % ne1;
            const char * x = (const char *) src0->data + (i12 / r2) * nb02 + (i13 / r3) * nb03;
            const char * y = (const char *) wdata +
                (src1_cont || src1->type != vec_dot_type
                    ? (i11 + i12 * ne11 + i13 * ne12 * ne11) * row_size
                    : i11 * nb11 + i12 * nb12 + i13 * nb13);
            float * d = (float *) ((char *) dst->data + i11 * nb1 + i12 * nb2 + i13 * nb3);
            const int nc = (int) MIN(ir1_end - ir1, ne11 - i11);
            if (nc > 1) {
                ggml_gemm_bf16_bf16_avx512(ne00, (int) (ir0_end - ir0_start), nc, d + ir0_start, nb1,
                        x + ir0_start * nb01, nb01, (const ggml_bf16_t *) y, src1_col_stride);
            } else {
                ggml_gemv_bf16_bf16_avx512(ne00, (int) (ir0_end - ir0_start), d + ir0_start,
                        x + ir0_start * nb01, nb01, (const ggml_bf16_t *) y, rows);
            }
            ir1 += nc;
        }
        return;
    }
#endif

#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX512F__) && defined(__F16C__)
    // Q8_0 multi-row zmm GEMV: pack y once per (column, chunk) instead of once per 16 rows. Used for
    // single-column chunks (decode) and whenever rowexact batching is on, so every column of a
    // small batch goes through the identical kernel (bit-equal to n=1 decode).
    const int q8_zmm_rows = (type == GGML_TYPE_Q8_0 && num_rows_per_vec_dot == 1 && !params->use_ref &&
        (ir1_end - ir1_start == 1 || ggml_cpu_rowexact_batch(params, ne11)))
        ? (d6_zmm_rows >= 0 ? d6_zmm_rows : ggml_cpu_q8_0_zmm_rows(params->nth)) : 0;
    const bool q8_narrow = q8_zmm_rows > 0 && d6_zmm_rows < 0 && ggml_cpu_q8_0_narrow(params, src0);
    // The packed ZMM kernels use a different reduction. Replace only their vec_dot fallbacks.
    const int packed_min = q8_zmm_rows == 1 ? 96 : q8_zmm_rows == 2 ? 8 : 16;
    const bool packed = !q8_narrow && ir0_end - ir0_start >= packed_min && ne00/QK8_0 <= 1024;
    if (q8_zmm_rows > 0 && (!vnni4 || packed)) {
        for (int64_t ir1 = ir1_start; ir1 < ir1_end; ++ir1) {
            const int64_t i13 = (ir1 / (ne12 * ne1));
            const int64_t i12 = (ir1 - i13 * ne12 * ne1) / ne1;
            const int64_t i11 = (ir1 - i13 * ne12 * ne1 - i12 * ne1);
            const int64_t i03 = i13 / r3;
            const int64_t i02 = i12 / r2;
            const char * src0_row = (const char *) src0->data + (i02 * nb02 + i03 * nb03);
            const char * src1_col = (const char *) wdata +
                (src1_cont || src1->type != vec_dot_type
                    ? (i11 + i12 * ne11 + i13 * ne12 * ne11) * row_size
                    : (i11 * nb11 + i12 * nb12 + i13 * nb13));
            float * dst_col = (float *) ((char *) dst->data + (i11 * nb1 + i12 * nb2 + i13 * nb3));
            if (q8_narrow) {
                ggml_gemv_q8_0_q8_0_narrow_avx512(ne00, (int) (ir0_end - ir0_start), &dst_col[ir0_start],
                        src0_row + ir0_start * nb01, nb01, src1_col);
            } else if (q8_zmm_rows == 1) {
                ggml_gemv_q8_0_q8_0_1row_avx512(ne00, (int) (ir0_end - ir0_start), &dst_col[ir0_start],
                        src0_row + ir0_start * nb01, nb01, src1_col);
            } else if (q8_zmm_rows == 2) {
                ggml_gemv_q8_0_q8_0_2row_avx512(ne00, (int) (ir0_end - ir0_start), &dst_col[ir0_start],
                        src0_row + ir0_start * nb01, nb01, src1_col);
            } else {
                ggml_gemv_q8_0_q8_0_avx512(ne00, (int) (ir0_end - ir0_start), &dst_col[ir0_start],
                        src0_row + ir0_start * nb01, nb01, src1_col);
            }
        }
        return;
    }
#endif

    for (int64_t iir1 = ir1_start; iir1 < ir1_end; iir1 += blck_1) {
        for (int64_t iir0 = ir0_start; iir0 < ir0_end; iir0 += blck_0) {
            for (int64_t ir1 = iir1; ir1 < iir1 + blck_1 && ir1 < ir1_end; ir1 += num_rows_per_vec_dot) {
                const int64_t i13 = (ir1 / (ne12 * ne1));
                const int64_t i12 = (ir1 - i13 * ne12 * ne1) / ne1;
                const int64_t i11 = (ir1 - i13 * ne12 * ne1 - i12 * ne1);

                // broadcast src0 into src1
                const int64_t i03 = i13 / r3;
                const int64_t i02 = i12 / r2;

                const int64_t i1 = i11;
                const int64_t i2 = i12;
                const int64_t i3 = i13;

                const char * src0_row = (const char*)src0->data + (0 + i02 * nb02 + i03 * nb03);

                // desc: when src1 is not a contiguous memory block we have to calculate the offset using the strides
                //       if it is, then we have either copied the data to params->wdata and made it contiguous or we are using
                //       the original src1 data pointer, so we should index using the indices directly
                // TODO: this is a bit of a hack, we should probably have a better way to handle this
                const char * src1_col = (const char*)wdata +
                    (src1_cont || src1->type != vec_dot_type
                        ? (i11 + i12 * ne11 + i13 * ne12 * ne11) * row_size
                        : (i11 * nb11 + i12 * nb12 + i13 * nb13));
                float * dst_col = (float*)((char*)dst->data + (i1 * nb1 + i2 * nb2 + i3 * nb3));

                //for (int64_t ir0 = iir0; ir0 < iir0 + blck_0 && ir0 < ir0_end; ++ir0) {
                //    vec_dot(ne00, &dst_col[ir0], src0_row + ir0*nb01, src1_col);
                //}

                if (type == GGML_TYPE_Q8_0 && num_rows_per_vec_dot == 2) {
                    for (int64_t ir0 = iir0; ir0 < iir0 + blck_0 && ir0 < ir0_end; ir0 += 2) {
                        ggml_vec_dot_q8_0_q8_0(ne00, &dst_col[ir0], nb1 / sizeof(float),
                                src0_row + ir0 * nb01, nb01, src1_col, src1_col_stride, 2);
                    }
                } else {
                    int64_t ir0 = iir0;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
                    if (vnni4) {
                        for (; ir0 + 4 <= MIN(iir0 + blck_0, ir0_end); ir0 += 4) {
                            if (!ggml_vec_dot_q8_0_q8_0_4row_vnni512(ne00, tmp + (ir0 - iir0),
                                    src0_row + ir0*nb01, nb01, src1_col)) {
                                for (int r = 0; r < 4; ++r) {
                                    vec_dot(ne00, tmp + (ir0 - iir0) + r, 0, src0_row + (ir0 + r)*nb01, 0, src1_col, 0, 1);
                                }
                            }
                        }
                    }
#else
                    GGML_UNUSED(vnni4);
#endif
                    if (float_dot_4) {
                        for (; ir0 + 4 <= MIN(iir0 + blck_0, ir0_end); ir0 += 4) {
                            float_dot_4(ne00, &tmp[ir0 - iir0], 0, src0_row + ir0 * nb01, nb01, src1_col, 0, 4);
                        }
                    }
                    for (; ir0 < iir0 + blck_0 && ir0 < ir0_end; ir0 += num_rows_per_vec_dot) {
                        vec_dot(ne00, &tmp[ir0 - iir0], (num_rows_per_vec_dot > 1 ? 16 : 0), src0_row + ir0 * nb01, (num_rows_per_vec_dot > 1 ? nb01 : 0), src1_col, (num_rows_per_vec_dot > 1 ? src1_col_stride : 0), num_rows_per_vec_dot);
                    }

                    for (int cn = 0; cn < num_rows_per_vec_dot; ++cn) {
                        memcpy(&dst_col[iir0 + cn * nb1 / nb0], tmp + (cn * 16), (MIN(iir0 + blck_0, ir0_end) - iir0) * sizeof(float));
                    }
                }
            }
        }
    }
}

// INF-70 BE-1: true when this mul_mat is a small batch that must be computed row-exactly,
// i.e. every output row bit-equal to the corresponding single-token (ne11 == 1) decode.
static inline bool ggml_cpu_rowexact_batch(const struct ggml_compute_params * params, int64_t ne11) {
    return !params->disable_rowexact && ne11 > 1 && ne11 <= ggml_cpu_rowexact_n();
}

// AK-CPU-C22 levers: one stderr witness line when an engagement counter reaches 1, 1e3, 1e6, ...
// (non-PROF builds; the row harness greps it). <tag>_QUIET silences it.
static void ggml_cpu_lever_witness(const char * tag, const char * quiet_env, long long n) {
    if (n == 1 || n == 1000 || n == 1000000 || n == 1000000000) {
        if (getenv(quiet_env) == NULL) {
            fprintf(stderr, "[%s] engaged: %lld\n", tag, n);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// AK-CPU-ROUTER-BF16 (GGML_ROUTER_BF16, default OFF). The MoE router ffn_gate_inp is stored F32 but
// every value is exactly a BF16 (RPF:1713). With the knob on, each F32 *weight* matrix that a
// single-token MUL_MAT reads is checked once: if all its values are exact BF16 a BF16 shadow is kept
// and the decode GEMV reads the shadow (half the bytes), widening to F32 in-register and running the
// identical ggml_vec_dot_f32 accumulation -> bit-identical. Non-exact matrices keep the F32 path.
// The shadow table is keyed by (tensor, data, nbytes) and built single-threaded before the team
// starts; it is append-only and published with a release store, so readers need no lock.
// ---------------------------------------------------------------------------------------------
#define GGML_ROUTER_BF16_MAX 1024
static bool ggml_cpu_router_bf16 = false;            // set once in ggml_cpu_init()
static atomic_llong ggml_cpu_router_bf16_hits = 0;   // MUL_MATs served from a BF16 shadow
static atomic_int   ggml_cpu_router_bf16_n    = 0;   // published shadow-table entries
static size_t       ggml_cpu_router_bf16_min_bytes = (size_t) 1 << 20; // set in ggml_cpu_init(); smaller weights are L3-hot, skipped
static bool         ggml_cpu_router_bf16_verbose   = false;            // GGML_ROUTER_BF16_VERBOSE=1: per-tensor stderr line
static struct {
    const struct ggml_tensor * t;
    const void * data;
    size_t       nbytes;
    uint32_t     spot[4]; // O(1) spot-check words (w[0], w[n/3], w[2n/3], w[n-1]): a recycled address with new data is a new entry
    ggml_bf16_t * shadow; // NULL: matrix is not exactly BF16, keep F32
} ggml_cpu_router_bf16_tab[GGML_ROUTER_BF16_MAX];

// 4 loads instead of the former 4097 strided reads per tensor per eval (a single-core DRAM-miss storm)
static void ggml_cpu_router_bf16_spot(const struct ggml_tensor * t, uint32_t out[4]) {
    const uint32_t * w = (const uint32_t *) t->data;
    const int64_t n = ggml_nelements(t);
    out[0] = w[0];
    out[1] = w[n / 3];
    out[2] = w[2 * (n / 3)];
    out[3] = w[n - 1];
}

static bool ggml_cpu_router_bf16_eligible(const struct ggml_tensor * node) {
    if (node->op != GGML_OP_MUL_MAT || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return false;
    }
    const struct ggml_tensor * src0 = node->src[0];
    const struct ggml_tensor * src1 = node->src[1];
    return src0 && src1 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
           node->type == GGML_TYPE_F32 && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) &&
           ggml_is_contiguous(node) && src0->ne[2] == 1 && src0->ne[3] == 1 &&
           src0->data != NULL && src0->buffer != NULL &&
           ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
           src1->ne[1] >= 1 && src1->ne[1] <= 32 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
           // no scalar leftovers: a K = 100 case differed from ggml_vec_dot_f32 in its leftover loop (FP
           // contraction is decided per loop by the compiler), so only whole GGML_F32_STEP rows are served
           src0->ne[0] % 64 == 0 &&
           // tiny routers ([2560x1], [2560x48]) stay L3-hot in F32: a shadow only adds table/read overhead
           ggml_nbytes(src0) >= ggml_cpu_router_bf16_min_bytes;
}

static int ggml_cpu_router_bf16_slot(const struct ggml_tensor * src0, bool * found) {
    const int n = atomic_load_explicit(&ggml_cpu_router_bf16_n, memory_order_acquire);
    const size_t nb = ggml_nbytes(src0);
    for (int i = n - 1; i >= 0; i--) {
        if (ggml_cpu_router_bf16_tab[i].t == src0 && ggml_cpu_router_bf16_tab[i].data == src0->data &&
            ggml_cpu_router_bf16_tab[i].nbytes == nb) {
            *found = true;
            return i;
        }
    }
    *found = false;
    return -1;
}

static const ggml_bf16_t * ggml_cpu_router_bf16_find(const struct ggml_tensor * src0, bool * found) {
    const int i = ggml_cpu_router_bf16_slot(src0, found);
    return *found ? ggml_cpu_router_bf16_tab[i].shadow : NULL;
}

// single-threaded, before the compute team starts
static void ggml_cpu_router_bf16_setup(const struct ggml_cgraph * g) {
    if (!ggml_cpu_router_bf16 || !ggml_vec_dot_bf16_f32_exact_supported()) {
        return;
    }
    for (int i = 0; i < g->n_nodes; i++) {
        const struct ggml_tensor * node = g->nodes[i];
        if (!ggml_cpu_router_bf16_eligible(node)) {
            continue;
        }
        const struct ggml_tensor * src0 = node->src[0];
        uint32_t spot[4];
        ggml_cpu_router_bf16_spot(src0, spot);
        bool found = false;
        int  slot  = ggml_cpu_router_bf16_slot(src0, &found);
        if (found && memcmp(ggml_cpu_router_bf16_tab[slot].spot, spot, sizeof(spot)) == 0) {
            continue;
        }
        ggml_critical_section_start();
        slot = ggml_cpu_router_bf16_slot(src0, &found);
        if (found && memcmp(ggml_cpu_router_bf16_tab[slot].spot, spot, sizeof(spot)) != 0) {
            // same address, different contents (freed and reused): retire the entry (its shadow leaks)
            ggml_cpu_router_bf16_tab[slot].t = NULL;
            found = false;
        }
        const int n = atomic_load_explicit(&ggml_cpu_router_bf16_n, memory_order_relaxed);
        if (!found && n < GGML_ROUTER_BF16_MAX) {
            const int64_t ne = ggml_nelements(src0);
            const uint32_t * w = (const uint32_t *) src0->data;
            bool exact = true;
            for (int64_t k = 0; k < ne; k++) {
                if ((w[k] & 0xFFFFu) != 0) { exact = false; break; }
            }
            ggml_bf16_t * sh = NULL;
            if (exact) {
                const size_t sh_bytes = (size_t) ne * sizeof(ggml_bf16_t);
#if defined(__linux__)
                // anonymous mmap inherits the process memory policy (numactl --interleave=all) page by page,
                // unlike malloc, which would reuse thread 0's local heap arena (single NUMA node)
                void * mp = mmap(NULL, sh_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                sh = (mp == MAP_FAILED) ? NULL : (ggml_bf16_t *) mp;
#endif
                if (sh == NULL) {
                    sh = (ggml_bf16_t *) ggml_aligned_malloc(sh_bytes);
                }
                if (sh != NULL) {
                    for (int64_t k = 0; k < ne; k++) {
                        sh[k].bits = (uint16_t) (w[k] >> 16);
                    }
                }
            }
            ggml_cpu_router_bf16_tab[n].t      = src0;
            ggml_cpu_router_bf16_tab[n].data   = src0->data;
            ggml_cpu_router_bf16_tab[n].nbytes = ggml_nbytes(src0);
            memcpy(ggml_cpu_router_bf16_tab[n].spot, spot, sizeof(spot));
            ggml_cpu_router_bf16_tab[n].shadow = sh;
            atomic_store_explicit(&ggml_cpu_router_bf16_n, n + 1, memory_order_release);
            if (ggml_cpu_router_bf16_verbose && getenv("GGML_ROUTER_BF16_QUIET") == NULL) {
                fprintf(stderr, "[router-bf16] %s %s [%" PRId64 " x %" PRId64 "]\n", src0->name,
                        sh ? "-> bf16 shadow" : "not exact bf16, keeps f32", src0->ne[0], src0->ne[1]);
            }
        }
        ggml_critical_section_end();
    }
}

// Default-off work partitioning for router, SCALE and GET_ROWS kernels.
static _Atomic int ggml_cpu_router_cacheline_own_state = -1;
bool ggml_cpu_router_cacheline_own_enabled(void) {
    int v = atomic_load_explicit(&ggml_cpu_router_cacheline_own_state, memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_ROUTER_CACHELINE_OWN");
        v = (e != NULL && e[0] == '1' && e[1] == '\0') ? 1 : 0;
        atomic_store_explicit(&ggml_cpu_router_cacheline_own_state, v, memory_order_relaxed);
    }
    return v != 0;
}

// returns true when the decode GEMV was served from the BF16 shadow
static bool ggml_cpu_router_bf16_mul_mat(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    if (!ggml_cpu_router_bf16 || params->use_ref || !ggml_cpu_router_bf16_eligible(dst)) {
        return false;
    }
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    bool found = false;
    const ggml_bf16_t * sh = ggml_cpu_router_bf16_find(src0, &found);
    if (sh == NULL) {
        return false;
    }
    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne11 = src1->ne[1];
    const int64_t dr = (ne01 + params->nth - 1) / params->nth;
    int64_t ir0 = dr * params->ith;
    int64_t ir1 = MIN(ir0 + dr, ne01);
    if (ne01 <= 512 && ggml_cpu_router_cacheline_own_enabled()) {
        if (((uintptr_t) dst->data % 64) == 0 && ne01 % 16 == 0) {
            // Each worker owns complete output cache lines in every column.
            const int64_t groups = ne01 / 16;
            ir0 = (groups * params->ith / params->nth) * 16;
            ir1 = (groups * (params->ith + 1) / params->nth) * 16;
        } else {
            // Unaligned columns can share their first and last cache lines.
            ir0 = params->ith == 0 ? 0 : ne01;
            ir1 = ne01;
        }
    }
    const float * y    = (const float *) src1->data;
    float * d          = (float *) dst->data;
    // Reuse each BF16 shadow row in L1 across all ne11 columns (covers single-token decode and MTP verify)
    for (int64_t ir = ir0; ir < ir1; ir++) {
        const ggml_bf16_t * sr = sh + ir * ne00;
        for (int64_t ic = 0; ic < ne11; ic++) {
            ggml_vec_dot_bf16_f32_exact((int) ne00, d + ic * ne01 + ir, sr, y + ic * ne00);
        }
    }
    if (params->ith == 0) {
        const long long n = atomic_fetch_add_explicit(&ggml_cpu_router_bf16_hits, 1, memory_order_relaxed) + 1;
        ggml_cpu_lever_witness("router-bf16", "GGML_ROUTER_BF16_QUIET", n);
    }
    return true;
}

// W13-A: BF16 shadow lookup for the multi-column AVX512 tile kernel (NULL when knob off / not exact / not shadowed)
const ggml_bf16_t * ggml_cpu_router_bf16_lookup(const struct ggml_tensor * src0) {
    if (!ggml_cpu_router_bf16) {
        return NULL;
    }
    bool found = false;
    return ggml_cpu_router_bf16_find(src0, &found);
}

void ggml_cpu_router_bf16_record_hit(void) {
    const long long n = atomic_fetch_add_explicit(&ggml_cpu_router_bf16_hits, 1, memory_order_relaxed) + 1;
    ggml_cpu_lever_witness("router-bf16", "GGML_ROUTER_BF16_QUIET", n);
}

long long ggml_cpu_router_bf16_count(void) {
    return atomic_load_explicit(&ggml_cpu_router_bf16_hits, memory_order_relaxed);
}

// OPT-4 (GGML_CPU_SIBLING_GEMV=1, default OFF): sibling-GEMV src1 quant cache.
//
// Decode (ne[1]==1) wq/wk/wv and ffn_up/ffn_gate are consecutive MUL_MAT nodes reading the
// SAME F32 activation. On the INF-70 D1 batch-1 path every thread converts the whole row into
// its private slice wdata + ith*nbw1, so the sibling re-quantizes an identical row into the
// identical slot. This per-thread cache lets the sibling reuse it.
//
// Safety: a hit requires that the ONLY thing this thread executed since the cached quantize
// was that one MUL_MAT node. ggml_cpu_sib_seq is bumped (a) at every graph-eval entry, (b) at
// every executed node / fused group / solo run in the graph loop -- by EVERY thread, including
// the ones idling through a solo run whose thread 0 may have scribbled over all of wdata. NOPs
// (VIEW/RESHAPE/...) and zero-element skips write neither wdata nor tensor data, so they do not
// bump. The record is only taken when dst is the top-level node of the current seq (not a
// mul_mat nested in a fused op / HC anchor / extra-buffer op) and only after the generic
// vec_dot path returned normally. Key: src1 ptr, src1->data, ne[0..3], nb[1..3], vec_dot_type,
// wdata, wsize, ith, nth. The cached node's dst range must not overlap src1's bytes.
static bool ggml_cpu_sibling_gemv = false;   // set once in ggml_cpu_init(), read-only after

#if defined(_MSC_VER)
#define GGML_CPU_TLS_ATTR __declspec(thread)
#else
#define GGML_CPU_TLS_ATTR _Thread_local
#endif

static GGML_CPU_TLS_ATTR uint64_t                   ggml_cpu_sib_seq      = 1;
static GGML_CPU_TLS_ATTR const struct ggml_tensor * ggml_cpu_sib_top_node = NULL;

typedef struct {
    uint64_t                   seq;     // ggml_cpu_sib_seq of the node that quantized; 0 = invalid
    const struct ggml_tensor * src1;
    const void *               data;
    int64_t                    ne[4];
    size_t                     nb[4];
    enum ggml_type             vdt;
    const void *               wdata;
    size_t                     wsize;
    int                        ith, nth;
} ggml_cpu_sib_cache_t;

static GGML_CPU_TLS_ATTR ggml_cpu_sib_cache_t ggml_cpu_sib_cache;

static inline void ggml_cpu_sib_next(const struct ggml_tensor * top) {
    ggml_cpu_sib_seq++;
    ggml_cpu_sib_top_node = top;
}

static inline bool ggml_cpu_sib_ranges_overlap(const void * a, size_t na, const void * b, size_t nb) {
    const uintptr_t a0 = (uintptr_t) a, b0 = (uintptr_t) b;
    return a0 < b0 + nb && b0 < a0 + na;
}

static bool ggml_cpu_sib_hit(const struct ggml_compute_params * params, const struct ggml_tensor * dst,
                             const struct ggml_tensor * src1, enum ggml_type vdt) {
    const ggml_cpu_sib_cache_t * c = &ggml_cpu_sib_cache;
    return ggml_cpu_sibling_gemv && dst == ggml_cpu_sib_top_node &&
           c->seq != 0 && c->seq + 1 == ggml_cpu_sib_seq &&
           c->src1 == src1 && c->data == src1->data && c->vdt == vdt &&
           c->ne[0] == src1->ne[0] && c->ne[1] == src1->ne[1] && c->ne[2] == src1->ne[2] && c->ne[3] == src1->ne[3] &&
           c->nb[1] == src1->nb[1] && c->nb[2] == src1->nb[2] && c->nb[3] == src1->nb[3] && c->nb[0] == src1->nb[0] &&
           c->wdata == params->wdata && c->wsize == params->wsize &&
           c->ith == params->ith && c->nth == params->nth;
}

static void ggml_cpu_sib_record(const struct ggml_compute_params * params, const struct ggml_tensor * dst,
                                const struct ggml_tensor * src1, enum ggml_type vdt) {
    ggml_cpu_sib_cache_t * c = &ggml_cpu_sib_cache;
    c->seq = 0;
    if (!ggml_cpu_sibling_gemv || dst != ggml_cpu_sib_top_node ||
        ggml_cpu_sib_ranges_overlap(dst->data, ggml_nbytes(dst), src1->data, ggml_nbytes(src1))) {
        return;
    }
    c->src1 = src1; c->data = src1->data; c->vdt = vdt;
    for (int i = 0; i < 4; i++) { c->ne[i] = src1->ne[i]; c->nb[i] = src1->nb[i]; }
    c->wdata = params->wdata; c->wsize = params->wsize;
    c->ith = params->ith; c->nth = params->nth;
    c->seq = ggml_cpu_sib_seq;
}

static _Atomic long long ggml_cpu_sib_hits = 0;

// Narrow-M large-K F32 x F32 MUL_MAT: split K over the whole team instead of the (few) rows.
// GGML_CPU_F32_KSPLIT_MM, default OFF (=1 enables). Adds a team barrier that regresses Q38FN tg64
// (-3%) and shifts greedy SHAs on hc_inject [10240,4] without net 3-node pp4 gain.
#define GGML_CPU_F32_KSPLIT_SLOT 128 // floats per thread: 16 rows * 8 cols

static bool ggml_cpu_f32_ksplit_shape(const struct ggml_tensor * dst, int nth) {
#if defined(__AVX512F__)
    static int enabled = -1;
    if (enabled < 0) {
        const char * e = getenv("GGML_CPU_F32_KSPLIT_MM");
        enabled = (e != NULL && atoi(e) != 0) ? 1 : 0;
    }
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    return enabled && nth >= 8 &&
        src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src0->ne[0] >= 2048 && src0->ne[1] <= 16 && src0->ne[0] * src0->ne[1] >= 16384 && src1->ne[1] <= 8 &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(src1);
#else
    GGML_UNUSED(dst);
    GGML_UNUSED(nth);
    return false;
#endif
}

#if defined(__AVX512F__)
// nr (1 or 2) rows x nc (<= 8) cols over [k0, k1); out is [row][8]
static inline __attribute__((always_inline)) void ggml_cpu_f32_ksplit_kernel(
        const int nr, const int nc, const float * a, const float * b, int64_t K,
        int64_t k0, int64_t k1, float * out) {
    __m512 acc[2][8];
    for (int r = 0; r < nr; r++) {
        for (int c = 0; c < nc; c++) {
            acc[r][c] = _mm512_setzero_ps();
        }
    }
    for (int64_t k = k0; k < k1; k += 16) {
        const __mmask16 m = k1 - k >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << (k1 - k)) - 1);
        __m512 va[2];
        for (int r = 0; r < nr; r++) {
            va[r] = _mm512_maskz_loadu_ps(m, a + r*K + k);
        }
        for (int c = 0; c < nc; c++) {
            const __m512 vb = _mm512_maskz_loadu_ps(m, b + c*K + k);
            for (int r = 0; r < nr; r++) {
                acc[r][c] = _mm512_fmadd_ps(va[r], vb, acc[r][c]);
            }
        }
    }
    for (int r = 0; r < nr; r++) {
        for (int c = 0; c < nc; c++) {
            out[r*8 + c] = _mm512_reduce_add_ps(acc[r][c]);
        }
    }
}

static void ggml_cpu_f32_ksplit_mul_mat(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    const int64_t K   = src0->ne[0];
    const int     nr0 = (int) src0->ne[1];
    const int     nr1 = (int) src1->ne[1];
    const int     ith = params->ith;
    const int     nth = params->nth;

    const int64_t nblk = (K + 15) / 16;
    const int64_t k0   = ((nblk * ith) / nth) * 16;
    const int64_t k1   = MIN(((nblk * (ith + 1)) / nth) * 16, K);

    const float * a = (const float *) src0->data;
    const float * b = (const float *) src1->data;
    float * partials = (float *) params->wdata;
    float * slot     = partials + (size_t) ith * GGML_CPU_F32_KSPLIT_SLOT;

    #define KSPLIT_CASE(NC)                                                                          \
        case NC: {                                                                                   \
            int r = 0;                                                                               \
            for (; r + 2 <= nr0; r += 2) {                                                           \
                ggml_cpu_f32_ksplit_kernel(2, NC, a + r*K, b, K, k0, k1, slot + r*8);                \
            }                                                                                        \
            if (r < nr0) {                                                                           \
                ggml_cpu_f32_ksplit_kernel(1, NC, a + r*K, b, K, k0, k1, slot + r*8);                \
            }                                                                                        \
        } break;

    switch (nr1) {
        KSPLIT_CASE(1) KSPLIT_CASE(2) KSPLIT_CASE(3) KSPLIT_CASE(4)
        KSPLIT_CASE(5) KSPLIT_CASE(6) KSPLIT_CASE(7) KSPLIT_CASE(8)
        default: GGML_ABORT("fatal error");
    }
    #undef KSPLIT_CASE

    ggml_barrier(params->threadpool);

    if (ith == 0) {
        for (int c = 0; c < nr1; c++) {
            float * out = (float *) ((char *) dst->data + c*dst->nb[1]);
            for (int r = 0; r < nr0; r++) {
                float sum = 0.0f;
                for (int t = 0; t < nth; t++) {
                    sum += partials[(size_t) t * GGML_CPU_F32_KSPLIT_SLOT + r*8 + c];
                }
                out[r] = sum;
            }
        }
    }
}
#endif

void ggml_compute_forward_mul_mat(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    if (ggml_type_is_exl3(src0->type)) {
        ggml_cpu_exl3_compute(params, dst);
        return;
    }

    const int32_t hint = ggml_get_op_params_i32(dst, 1);
    if (hint == GGML_HINT_SRC0_IS_HADAMARD && !params->use_ref) {
        ggml_compute_forward_fwht(params, dst);
        return;
    }

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    enum ggml_type           const vec_dot_type         = type_traits_cpu[src0->type].vec_dot_type;
    const bool bf16_gemv = src0->type == GGML_TYPE_BF16 && ne11 <= 8 &&
        !params->use_ref && ggml_cpu_bf16_zmm_enabled();
    ggml_from_float_t              from_float           = type_traits_cpu[vec_dot_type].from_float;
#if defined(__AVX512BF16__) && defined(__AVX512F__)
    if (bf16_gemv) {
        from_float = (ggml_from_float_t) ggml_fp32_to_bf16_row_avx512;
    }
#endif
    int64_t                  const vec_dot_num_rows     = type_traits_cpu[src0->type].nrows;

    GGML_ASSERT(ne0 == ne01);
    GGML_ASSERT(ne1 == ne11);
    GGML_ASSERT(ne2 == ne12);
    GGML_ASSERT(ne3 == ne13);

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == ggml_type_size(src0->type));
    GGML_ASSERT(nb10 == ggml_type_size(src1->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    // nb01 >= nb00 - src0 is not transposed
    //   compute by src0 rows

#ifdef GGML_CPU_PROF
    const int64_t mm_t0 = ggml_cpu_prof_mm_enabled() ? ggml_time_us() : 0;
#endif

#if defined(__AVX512F__)
    // must run before the row-split fast paths below, which leave all but ne01 threads idle
    if (!params->use_ref && ggml_cpu_f32_ksplit_shape(dst, nth) &&
            params->wsize >= (size_t) nth * GGML_CPU_F32_KSPLIT_SLOT * sizeof(float)) {
        ggml_cpu_f32_ksplit_mul_mat(params, dst);
        return;
    }
#endif

    // DS41F #35h: AVX-512 multi-column F32 and K-split F16 MUL_MAT fast paths
    // (must run before iqk/llamafile, which otherwise claim skinny ne01<=64 F16/F32 shapes with <=24 active threads)
    if (!params->use_ref && !ggml_cpu_rowexact_batch(params, ne11) && ggml_cpu_try_mul_mat_float_avx512(params, dst)) {
        return;
    }

#if defined(GGML_USE_IQK_MULMAT)
    // iqk port: fast quantized GEMM (ik_llama kernels) for supported quant types.
    // Runtime-gated by env GGML_IQK=1; returns false (falls through) otherwise or
    // for unsupported types/dims. Handles its own src1 quantization + barrier.
    // Q8_0 small-n: tinyBLAS_Q0_AVX (+TAIL_FOLD) beats iqk at pp~5..12 (+14.8%..+19.8% at pp5..6, 0 reg).
    // Env-gated (default ON: 5..12): GGML_IQK_Q8_TINYBLAS_MAX_N (0=off, default 12), GGML_IQK_Q8_TINYBLAS_MIN_N (default 5).
    // Only bypasses iqk when the llamafile Q8_0 route (second block below) will accept the op.
    bool q8_tb_skip_iqk = false;
#if GGML_USE_LLAMAFILE && defined(__AVX2__)
    {
        static int q8_tb_min = -1, q8_tb_max = 0;
        if (q8_tb_min < 0) {
            const char * mx = getenv("GGML_IQK_Q8_TINYBLAS_MAX_N");
            const char * mn = getenv("GGML_IQK_Q8_TINYBLAS_MIN_N");
            q8_tb_max = mx ? atoi(mx) : 12;
            q8_tb_min = mn ? atoi(mn) : 5;
            if (q8_tb_min < 2) q8_tb_min = 2; // llamafile_sgemm refuses n < 2
        }
        q8_tb_skip_iqk = q8_tb_max > 0 && src0->type == GGML_TYPE_Q8_0 && src1->type == GGML_TYPE_F32 &&
            dst->type == GGML_TYPE_F32 && ne11 >= q8_tb_min && ne11 <= q8_tb_max &&
            (ne00 % 32) == 0 && !ggml_cpu_rowexact_batch(params, ne11);
    }
#endif
    if (!q8_tb_skip_iqk && ggml_iqk_try_mul_mat(params, dst)) {
        return;
    }
#endif

    // TODO: extract to "extra_op"
#if GGML_USE_LLAMAFILE
    // broadcast factors
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    const bool src1_cont = ggml_is_contiguous(src1);

    // INF-70 GDN-ROWEXACT / BE-1: for 1 < ne11 <= GGML_ROWEXACT_N every output row must be
    // bit-equal to the corresponding ne11 == 1 single-token decode (the tiled kernels pick a
    // different accumulation order per tile shape, a 1-ulp difference that MoE top-k amplifies
    // into different expert selections).
    //
    // The original attempt ran the tinyBLAS GEMM one src1 column at a time. That could never
    // work: llamafile_sgemm hard-refuses n < 2 ("only enable sgemm for prompt processing",
    // llamafile/sgemm.cpp), so the loop failed on its FIRST column and fell straight through
    // into the full-batch tinyBLAS GEMM below -- GGML_ROWEXACT_N was a silent no-op for every
    // tinyBLAS mul_mat, including the F32 MoE router ffn_gate_inp (INF-70 batch-envelope).
    //
    // The correct answer is to skip the tinyBLAS section entirely: the single-token decode is
    // refused by llamafile_sgemm for exactly these shapes too and runs the generic vec_dot
    // mul_mat below, so the generic path IS the row-exact reference, not an approximation of it.
    if (src1_cont && (bf16_gemv || ggml_cpu_rowexact_batch(params, ne11))) {
        goto UseGgmlGemm1;
    }

    if (src1_cont) {
        for (int64_t i13 = 0; i13 < ne13; i13++)
            for (int64_t i12 = 0; i12 < ne12; i12++)
                if (!llamafile_sgemm(params,
                                     ne01, ne11, ne00/ggml_blck_size(src0->type),
                                     (const char *)src0->data + i12/r2*nb02 + i13/r3*nb03,
                                     nb01/ggml_type_size(src0->type),
                                     (const char *)src1->data + i12*nb12 + i13*nb13,
                                     nb11/ggml_type_size(src1->type),
                                     (char *)dst->data + i12*nb2 + i13*nb3,
                                     nb1/ggml_type_size(dst->type),
                                     src0->type,
                                     src1->type,
                                     dst->type))
                    goto UseGgmlGemm1;
        return;
    }
UseGgmlGemm1:;
#endif

    // AK-CPU-ROUTER-BF16: single-token F32-weight GEMV from an exact BF16 shadow (bit-identical)
    if (ggml_cpu_router_bf16_mul_mat(params, dst)) {
        return;
    }

    // INF-70 D1: batch-1 fast path — drop the internal barrier.
    //
    // With a single src1 row the stock code splits that row's blocks across all nth
    // threads (10 Q8_K blocks for 48 threads: 38 threads quantize nothing) and then pays
    // a full-team ggml_barrier. Instead every thread converts the WHOLE row into its own
    // private slice of wdata and reads its own copy in the dot loop, so nothing has to be
    // published between threads and the barrier disappears.
    //
    // The barrier also publishes threadpool->current_chunk, initialised by ith==0. It is
    // only ever *read* when nth < nchunk0*nchunk1 (otherwise the chunk loop breaks after
    // the first chunk), so the fast path additionally requires nth >= nchunk0*nchunk1 —
    // then the counter is provably dead and needs no initialisation. Bit-exactness: same
    // from_float over the same whole row, same chunk plan, same vec_dot call order.
    //
    // Rows wider than GGML_CPU_D1_MAX_K take the shared path instead: there nth full reads of
    // the F32 row can cost more than the barrier. No conversion needed -> always barrier-free.
    const int64_t src1_nrows_total = ne11*ne12*ne13;

    int64_t nchunk0 = 0, nchunk1 = 0;
    ggml_mul_mat_chunk_plan(ne0, ne1*ne2*ne3, nth, &nchunk0, &nchunk1);

    // D6 small dense GEMV (opt-in): byte-capped, 16-row aligned one-chunk-per-thread plan.
    int64_t d6_dr0 = 0;
    int     d6_zmm_rows = -1;
    const bool d6 = src1_nrows_total == 1 &&
        ggml_cpu_d6_small_gemv_plan(src0, ne0, ne1*ne2*ne3, nth, &nchunk0, &d6_dr0, &d6_zmm_rows);
    if (d6) {
        nchunk1 = 1;
    }

    const bool mm_batch1 =
        src1_nrows_total == 1 &&
        nth >= nchunk0*nchunk1 &&
        (src1->type == vec_dot_type ||
         ((nth == 1 || ne10 <= ggml_cpu_d1_max_k) &&
          params->wsize >= (size_t) nth * ggml_row_size(vec_dot_type, ne10)));

    const void * src1_wdata = params->wdata;
    bool sib_quantized = false;   // OPT-4: this thread's private slice holds from_float(src1)

    if (src1->type != vec_dot_type) {
        char * wdata = params->wdata;

        const size_t nbw0 = ggml_type_size(vec_dot_type);
        const size_t nbw1 = ggml_row_size(vec_dot_type, ne10);
        const size_t nbw2 = nbw1*ne11;
        const size_t nbw3 = nbw2*ne12;

        assert(params->wsize >= ne13*nbw3);
        GGML_ASSERT(src1->type == GGML_TYPE_F32);

        if (mm_batch1 && ith >= nchunk0*nchunk1) {
            // idle thread (D6 byte cap): owns no chunk, never reads src1_wdata.
        } else if (mm_batch1) {
            // ne11 == ne12 == ne13 == 1, so the whole of src1 is one row at offset 0.
            char * wdata_priv = wdata + (size_t) ith * nbw1;
            if (ggml_cpu_sib_hit(params, dst, src1, vec_dot_type)) {
                // OPT-4: this thread's slice already holds from_float(src1) from the sibling node.
                if (ith == 0) {
                    atomic_fetch_add_explicit(&ggml_cpu_sib_hits, 1, memory_order_relaxed);
                }
            } else {
                from_float((const float *) src1->data, (void *) wdata_priv, ne10);
            }
            sib_quantized = true;
            src1_wdata = wdata_priv;
        } else {

    #if 0
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = ith; i11 < ne11; i11 += nth) {
                    from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11),
                               (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1),
                                ne10);
                }
            }
        }
    #else
        const int64_t bs = ggml_blck_size(vec_dot_type);
        const int64_t blocks_per_row = ne10 / bs;
        const int64_t nblocks = src1_nrows_total * blocks_per_row;
        // A wide single row of an unblocked type (BF16, F16) is split in 32-element units, so slices
        // stay SIMD-sized and BF16/F16 slices do not share output cache lines.
        const int64_t grain = (src1_nrows_total == 1 && ne10 >= 1024 && bs < 32) ? 32 / bs : 1;
        const int64_t ngrains = (nblocks + grain - 1) / grain;
        const int64_t block_end = MIN((((ith + 1) * ngrains) / nth) * grain, nblocks);

        for (int64_t block = ((ith * ngrains) / nth) * grain; block < block_end;) {
            const int64_t row = block / blocks_per_row;
            const int64_t i11 = row % ne11;
            const int64_t i12 = (row / ne11) % ne12;
            const int64_t i13 = row / (ne11 * ne12);
            const int64_t ne10_block_start = block % blocks_per_row;
            const int64_t count = MIN(block_end - block, blocks_per_row - ne10_block_start);
            from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11 + ne10_block_start*bs*nb10),
                       (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1 + ne10_block_start*nbw0),
                       count * bs);
            block += count;
        }
    #endif
        } // !mm_batch1
    }

    if (!mm_batch1) {
        if (ith == 0) {
            // Every thread starts at ith, so the first unprocessed chunk is nth.  This save a bit of coordination right at the start.
            atomic_store_explicit(&params->threadpool->current_chunk, nth, memory_order_relaxed);
        }

        ggml_barrier(params->threadpool);
    }

#if GGML_USE_LLAMAFILE
    // INF-70 BE-1: same row-exactness guard as the first tinyBLAS block above.
    if (src1->type != vec_dot_type && !bf16_gemv && !ggml_cpu_rowexact_batch(params, ne11)) {
        const void* wdata = (src1->type == vec_dot_type) ? src1->data : src1_wdata;
        const size_t row_size = ggml_row_size(vec_dot_type, ne10);

        for (int64_t i13 = 0; i13 < ne13; i13++)
            for (int64_t i12 = 0; i12 < ne12; i12++)
                if (!llamafile_sgemm(params,
                                     ne01, ne11, ne00/ggml_blck_size(src0->type),
                                     (const char *)src0->data + i12/r2*nb02 + i13/r3*nb03,
                                     nb01/ggml_type_size(src0->type),
                                     (const char *)wdata + (i12*ne11 + i13*ne12*ne11)*row_size,
                                     row_size/ggml_type_size(vec_dot_type),
                                     (char *)dst->data + i12*nb2 + i13*nb3,
                                     nb1/ggml_type_size(dst->type),
                                     src0->type,
                                     vec_dot_type,
                                     dst->type))
                    goto UseGgmlGemm2;
        return;
    }
UseGgmlGemm2:;
#endif

    // This is the size of the first dimension of the result, so we can iterate that way. (see the ASSERT above, these are the same numbers)
    const int64_t nr0 = ne0;

    // This is the size of the rest of the dimensions of the result
    const int64_t nr1 = ne1 * ne2 * ne3;

    // INF-70 D1: nchunk0/nchunk1 were computed above by ggml_mul_mat_chunk_plan(ne0, ne1*ne2*ne3, nth)
    // — the identical formula, hoisted so the batch-1 decision can be made before quantizing.
    GGML_ASSERT(nchunk0 > 0 && nchunk1 > 0);

    // The number of elements in each chunk
    const int64_t dr0 = d6 ? d6_dr0 : (nr0 + nchunk0 - 1) / nchunk0;
    const int64_t dr1 = (nr1 + nchunk1 - 1) / nchunk1;

    const bool bf16_balanced = !d6 && nchunk1 == 1 &&
        nchunk0 == nth && vec_dot_num_rows == 1 && bf16_gemv;
    const bool balanced = bf16_balanced || (!d6 && nr1 == 1 && ggml_cpu_q8_0_narrow(params, src0));

    bool vnni4 = false;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    if (!params->use_ref && nr1 == 1 && src0->type == GGML_TYPE_Q8_0 && vec_dot_type == GGML_TYPE_Q8_0) {
        const char * e = getenv("GGML_CPU_Q8_0_VNNI4");
        vnni4 = e && strcmp(e, "1") == 0;
    }
#endif

    // The first chunk comes from our thread_id, the rest will get auto-assigned.
    int current_chunk = ith;

    while (current_chunk < nchunk0 * nchunk1) {
        const int64_t ith0 = current_chunk % nchunk0;
        const int64_t ith1 = current_chunk / nchunk0;

        int64_t ir0_start = balanced ? (nr0 * ith0) / nchunk0 : dr0 * ith0;
        int64_t ir0_end   = balanced ? (nr0 * (ith0 + 1)) / nchunk0 : ((d6 && ith0 == nchunk0 - 1) ? nr0 : MIN(ir0_start + dr0, nr0));

        if (vnni4 && balanced) {
            // Split full groups between workers, with the tail on the last chunk.
            ir0_start = 4*((nr0/4)*ith0/nchunk0);
            ir0_end = ith0 + 1 == nchunk0 ? nr0 : 4*((nr0/4)*(ith0 + 1)/nchunk0);
        }

        const int64_t ir1_start = dr1 * ith1;
        const int64_t ir1_end = MIN(ir1_start + dr1, nr1);

        // dot kernels can handle 1 row and col at a time, but mmla kernels can process 2 rows and cols
        int64_t num_rows_per_vec_dot = vec_dot_num_rows;

        // these checks are needed to avoid crossing dim1 boundaries
        // can be optimized, but the logic would become more complicated, so keeping it like this for simplicity
        if ((nr0 % 2 != 0) || (ne11 % 2 != 0) || ((ir0_end - ir0_start) % 2 != 0) || ((ir1_end - ir1_start) % 2 != 0)) {
            num_rows_per_vec_dot = 1;
        }
        ggml_compute_forward_mul_mat_one_chunk(params, dst, src0->type, num_rows_per_vec_dot, ir0_start, ir0_end, ir1_start, ir1_end, src1_wdata, d6 ? d6_zmm_rows : -1, vnni4);

        if (nth >= nchunk0 * nchunk1) {
            break;
        }

        current_chunk = atomic_fetch_add_explicit(&params->threadpool->current_chunk, 1, memory_order_relaxed);
    }
    if (sib_quantized) {
        ggml_cpu_sib_record(params, dst, src1, vec_dot_type);
    } else {
        ggml_cpu_sib_cache.seq = 0;
    }
#ifdef GGML_CPU_PROF
    if (mm_t0 != 0 && ith == 0) {
        fprintf(stderr, "[mm_prof] type=%-8s ne00=%lld ne01=%lld ne11=%lld total=%.0fus\n",
                ggml_type_name(src0->type), (long long) ne00, (long long) ne01, (long long) ne11,
                (double)(ggml_time_us() - mm_t0));
    }
#endif
}

// ggml_compute_forward_mul_mat_id

#define MMID_MATRIX_ROW(row_id, i1) matrix_rows[(row_id)*ids->ne[0]*ids->ne[1] + (i1)]

// INF-70 B3-k: flat (expert, row) slab partition of the single-token mul_mat_id — on by
// default; GGML_MMID_SLAB=0 restores D1's per-expert 1/nth row stripes (same-binary A/B).
// Same knob as the iqk dispatch hook, which is what GGML_IQK=1 actually runs.
// INF-70 GDN-ROWEXACT: batches of up to this many src1 rows are computed with the
// single-row kernels, one row at a time (bit-equal to single-token decode); GGML_ROWEXACT_N
// overrides the compiled default, 0 disables. Shared with the iqk dispatch (same env name).
// INF-70 BE-1: the compiled default is 0 (OFF). Row-exactness is a LOSSLESSNESS feature,
// not a speed feature: it costs 4-6% of decode on the MTP arms and buys no throughput, so
// it must not be switched on silently. Measured on the 24-prompt production mix:
// plain 12.484 (N=0) vs 12.516 (N=8) -- free on the trunk; MTP n-max 4 22.93 (N=0) vs
// 21.56 (N=8) -- a real cost. It is opt-in.
//
// CHOOSING A VALUE. ne11 is NOT the token count for every node. Qwen3.8 Flash Next has
// 12 F32 [128x64] mul_mat nodes per graph whose ne11 is 4*n_tokens (measured: ne11=4
// on a single-token decode, ne11=12 on a 3-token batch; INF-70 batch-envelope trace).
// For that architecture:
//   * any N >= 4 changes SINGLE-TOKEN decode numerics, because those nodes present ne11=4
//     at batch 1 -- so the served stream moves even with no batching anywhere;
//   * a value that covers the router (ne11 = n_tokens) can still MISS those nodes on the
//     verify batch. N=8 is exactly this trap: it catches ne11=4 at batch 1 but not the
//     ne11=20 of a 5-row verify batch, so it perturbs single decodes AND leaves the batch
//     non-row-exact. It is the worst of both and must not be used.
// For Qwen batch <= T rows to be row-exact, use N >= 4*T, i.e. N >= 4*(n_max+1)
// for MTP (n_max=4 -> N >= 20; 24 or 32 is a safe setting).
//
// MUL_MAT_ID needs a second distinction: its IQK implementation partitions the global
// logical batch into per-expert buckets. A large prefill can contain a small expert bucket,
// so applying this threshold to the local bucket alone changes prefill arithmetic. The IQK
// dispatcher therefore decides row-exact eligibility from the global logical row count and
// only then uses single-row kernels inside eligible expert buckets. This keeps an opt-in
// decode threshold from silently changing larger prefills.
#ifndef GGML_ROWEXACT_DEFAULT_N
#define GGML_ROWEXACT_DEFAULT_N 0
#endif
int ggml_cpu_rowexact_n(void) {
    static int n = -1;
    if (n < 0) {
        const char * s = getenv("GGML_ROWEXACT_N");
        n = s ? atoi(s) : GGML_ROWEXACT_DEFAULT_N;
        if (n < 0) n = 0;
    }
    return n;
}

static int ggml_mmid_slab_enabled(void) {
    static int flag = -1;
    if (flag < 0) {
        const char * s = getenv("GGML_MMID_SLAB");
        flag = (s == NULL || atoi(s) != 0) ? 1 : 0;
    }
    return flag;
}

struct mmid_row_mapping {
    int32_t i1;
    int32_t i2;
};

static bool ggml_mmid_csr_enabled(void) {
    const char * e = getenv("GGML_CPU_MMID_CSR");
    return e == NULL || strcmp(e, "0") != 0;
}

static size_t ggml_mmid_map_size(size_t n_as, size_t routes, bool csr) {
    return (n_as + csr) * sizeof(int64_t) + (csr ? 1 : n_as) * routes * sizeof(struct mmid_row_mapping);
}

static void ggml_compute_forward_mul_mat_id_one_chunk(
    struct ggml_tensor * dst,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * ids,
    const int64_t cur_a,
    const int64_t ir0_start,
    const int64_t ir0_end,
    const int64_t ir1_start,
    const int64_t ir1_end,
    const char * src0_cur,
    const struct mmid_row_mapping * matrix_rows,
    const size_t row_size,
    const bool src1_cont,
    const void * wdata,
    const int q8_zmm_rows) {

    GGML_TENSOR_BINARY_OP_LOCALS

    const enum ggml_type type = src0->type;

    ggml_vec_dot_t    const vec_dot      = type_traits_cpu[type].vec_dot;
    enum ggml_type    const vec_dot_type = type_traits_cpu[type].vec_dot_type;

    const int64_t blck_0 = 16;
    const int64_t blck_1 = 16;

#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX512F__) && defined(__F16C__)
    if (type == GGML_TYPE_Q8_0 && q8_zmm_rows > 0 &&
        (ir1_end - ir1_start == 1 || ggml_cpu_rowexact_n() > 0)) {
        for (int64_t ir1 = ir1_start; ir1 < ir1_end; ++ir1) {
            struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, ir1);
            const int id = row_mapping.i1;
            const int64_t i11 = id % ne11;
            const int64_t i12 = row_mapping.i2;
            const char * src1_col = (const char *) wdata +
                (src1_cont || src1->type != vec_dot_type
                ? (i11      + i12*ne11)*row_size
                : (i11*nb11 + i12*nb12));
            float * dst_col = (float *) ((char *) dst->data + (id*nb1 + i12*nb2));
            if (q8_zmm_rows == 1) {
                ggml_gemv_q8_0_q8_0_1row_avx512(ne00, (int) (ir0_end - ir0_start), &dst_col[ir0_start],
                        src0_cur + ir0_start*nb01, nb01, src1_col);
            } else if (q8_zmm_rows == 2) {
                ggml_gemv_q8_0_q8_0_2row_avx512(ne00, (int) (ir0_end - ir0_start), &dst_col[ir0_start],
                        src0_cur + ir0_start*nb01, nb01, src1_col);
            } else {
                ggml_gemv_q8_0_q8_0_avx512(ne00, (int) (ir0_end - ir0_start), &dst_col[ir0_start],
                        src0_cur + ir0_start*nb01, nb01, src1_col);
            }
        }
        return;
    }
#endif
    float tmp[16];

    for (int64_t iir1 = ir1_start; iir1 < ir1_end; iir1 += blck_1) {
        for (int64_t iir0 = ir0_start; iir0 < ir0_end; iir0 += blck_0) {
            for (int64_t ir1 = iir1; ir1 < iir1 + blck_1 && ir1 < ir1_end; ++ir1) {
                const int64_t _i12 = ir1; // logical row index for this expert

                struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, _i12);
                const int id       = row_mapping.i1; // selected expert index

                const int64_t  i11 = id % ne11;
                const int64_t  i12 = row_mapping.i2; // row index in src1

                const int64_t  i1 = id;  // selected expert index
                const int64_t  i2 = i12; // row

                // desc: when src1 is not a contiguous memory block we have to calculate the offset using the strides
                //       if it is, then we have either copied the data to params->wdata and made it contiguous or we are using
                //       the original src1 data pointer, so we should index using the indices directly
                // TODO: this is a bit of a hack, we should probably have a better way to handle this
                const char * src1_col = (const char *) wdata +
                    (src1_cont || src1->type != vec_dot_type
                    ? (i11      + i12*ne11)*row_size
                    : (i11*nb11 + i12*nb12));

                float * dst_col = (float *) ((char *) dst->data + (i1*nb1 + i2*nb2));

                for (int64_t ir0 = iir0; ir0 < iir0 + blck_0 && ir0 < ir0_end; ++ir0) {
                    vec_dot(ne00, &tmp[ir0 - iir0], 0, src0_cur + ir0*nb01, 0, src1_col, 0, 1);
                }

                memcpy(&dst_col[iir0], tmp, (MIN(iir0 + blck_0, ir0_end) - iir0)*sizeof(float));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// DS41 OPT-2 HiNa-MoE: zero-copy local-page-affinity dispatch for the batch-1 B3-k slab.
//
// GGML_CPU_HINA_MOE=1 (default OFF). No weight copy / repack: the page -> node placement
// of each expert slab is QUERIED (move_pages(2) status mode, nodes == NULL — never moves a
// page), run-length encoded per row, cached immutably per slab base address, and used to
// hand each row to a thread on the node holding it. Pure re-partition: every output row is
// still produced by the same single _one_chunk call path (per-row vec_dot, nrc == 1), so
// values are bit-identical to the stock slab. Fail-closed => stock partition when: env off,
// < 2 active nodes among threads, no topology, move_pages unavailable, any slab fragmented
// (avg run < GGML_CPU_HINA_MOE_MIN_RUN rows, default 8), cache full, shape mismatch, or
// Q8_0 with the AVX-512 multi-row gemv (its numerics depend on chunk bounds).
// Every input to the "handled" decision is either constant or an immutable published cache
// entry, so all threads of an op take the same branch (no barrier needed).
// Knobs: GGML_CPU_HINA_MOE_PIN=1 pins each unpinned worker to its mapped CPU once;
//        GGML_CPU_HINA_MOE_CHECK=1 makes thread 0 verify exact-once row coverage per op.
// NOTE: GGML_IQK=1 intercepts MUL_MAT_ID earlier (ggml_iqk_try_mul_mat_id); not covered.
// ---------------------------------------------------------------------------------------
#define GGML_HINA_LBL_UNK   15
#define GGML_HINA_NLBL      16
#define GGML_HINA_MAX_IDS   64
#define GGML_HINA_CACHE_LOG 17
#define GGML_HINA_CACHE_CAP (1u << GGML_HINA_CACHE_LOG)

static int ggml_hina_env_int(const char * name, int def) {
    const char * s = getenv(name);
    return s ? atoi(s) : def;
}
static int ggml_hina_moe_enabled(void) { static int f = -1; if (f < 0) f = ggml_hina_env_int("GGML_CPU_HINA_MOE", 1) != 0; return f; }
static int ggml_hina_moe_pin(void)     { static int f = -1; if (f < 0) f = ggml_hina_env_int("GGML_CPU_HINA_MOE_PIN", 0) != 0; return f; }
static int ggml_hina_moe_check(void)   { static int f = -1; if (f < 0) f = ggml_hina_env_int("GGML_CPU_HINA_MOE_CHECK", 0) != 0; return f; }
static int ggml_hina_moe_min_run(void) {
    static int f = -1;
    if (f < 0) { int v = ggml_hina_env_int("GGML_CPU_HINA_MOE_MIN_RUN", 8); f = v < 1 ? 1 : v; }
    return f;
}

struct ggml_hina_slab {
    int       ok;
    int64_t   ne01;
    size_t    nb01;
    int       n_runs;
    int64_t   cnt[GGML_HINA_NLBL]; // rows per label
    int32_t * run_end;             // exclusive row end of each run
    int8_t  * run_lbl;             // node id or GGML_HINA_LBL_UNK
};

static struct ggml_hina_slab g_hina_failed; // ok == 0

#if defined(__gnu_linux__) && defined(SYS_move_pages)
#define GGML_HINA_SUPPORTED 1

static atomic_int g_hina_topo_state;  // 0 = none, 1 = building, 2 = ready
static int8_t     g_hina_cpu_node[GGML_NUMA_MAX_CPUS];
static atomic_int g_hina_mp_broken;   // move_pages refused (seccomp/ENOSYS): build fails fast

static struct {
    _Atomic uintptr_t                       key;
    _Atomic(struct ggml_hina_slab *)        val;
} g_hina_cache[GGML_HINA_CACHE_CAP];

static void ggml_hina_topo_init(void) {
    int expected = 0;
    if (atomic_compare_exchange_strong(&g_hina_topo_state, &expected, 1)) {
        memset(g_hina_cpu_node, -1, sizeof(g_hina_cpu_node));
        char path[96];
        struct stat st;
        for (unsigned n = 0; n < GGML_NUMA_MAX_NODES; ++n) {
            snprintf(path, sizeof(path), "/sys/devices/system/node/node%u", n);
            if (stat(path, &st) != 0) {
                break;
            }
            for (unsigned c = 0; c < GGML_NUMA_MAX_CPUS; ++c) {
                snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u", c);
                if (stat(path, &st) != 0) {
                    break;
                }
                snprintf(path, sizeof(path), "/sys/devices/system/node/node%u/cpu%u", n, c);
                if (stat(path, &st) == 0) {
                    g_hina_cpu_node[c] = (int8_t) n;
                }
            }
        }
        atomic_store(&g_hina_topo_state, 2);
    } else {
        while (atomic_load(&g_hina_topo_state) != 2) {
            ggml_thread_cpu_relax();
        }
    }
}

// Called single-threaded from ggml_threadpool_new_impl after all worker cpumasks are set.
// aff/n_aff: the creating thread's CPU list (used for workers without a 1-CPU mask).
static void ggml_hina_threadpool_init(struct ggml_threadpool * tp, const int * aff, int n_aff) {
    tp->hina_ok = false;
    if (!ggml_hina_moe_enabled()) {
        return;
    }
    ggml_hina_topo_init();
    for (int j = 0; j < tp->n_threads; ++j) {
        int first = -1, nbits = 0;
        for (int c = 0; c < GGML_MAX_N_THREADS; ++c) {
            if (tp->workers[j].cpumask[c]) {
                if (nbits == 0) first = c;
                ++nbits;
            }
        }
        const int cpu = nbits == 1 ? first : (n_aff > 0 ? aff[j % n_aff] : -1);
        const int node = (cpu >= 0 && cpu < GGML_NUMA_MAX_CPUS) ? g_hina_cpu_node[cpu] : -1;
        if (node < 0 || node >= GGML_NUMA_MAX_NODES) {
            return; // unknown topology => stock partition for the life of this pool
        }
        tp->hina_tcpu[j]    = (int16_t) cpu;
        tp->hina_tnode[j]   = (int8_t) node;
        tp->hina_tpinned[j] = nbits == 1;
    }
    tp->hina_ok = true;
}

// Builds the immutable row->node run table of one expert slab. Queries placement with
// move_pages(pid=0, nodes=NULL) — status only, nothing is migrated. Not-yet-faulted pages
// (mmap'd weights) are read-touched once and re-queried; still-unknown pages => UNK label.
static struct ggml_hina_slab * ggml_hina_build(const char * base, int64_t ne01, size_t nb01) {
    if (atomic_load_explicit(&g_hina_mp_broken, memory_order_relaxed)) {
        return &g_hina_failed;
    }
    const long pgl = sysconf(_SC_PAGESIZE);
    const uintptr_t pg = pgl > 0 ? (uintptr_t) pgl : 4096;
    const uintptr_t b0 = (uintptr_t) base & ~(pg - 1);
    const uintptr_t e  = (uintptr_t) base + (uintptr_t) ne01 * nb01;
    const size_t npages = (size_t) ((e - b0 + pg - 1) / pg);

    void  ** pages  = (void **) malloc(npages * sizeof(void *));
    int    * status = (int *)   malloc(npages * sizeof(int));
    int32_t * rend  = NULL;
    int8_t  * rlbl  = NULL;
    struct ggml_hina_slab * s = NULL;
    if (!pages || !status) goto fail;

    for (size_t i = 0; i < npages; ++i) {
        pages[i]  = (void *) (b0 + i*pg);
        status[i] = -1;
    }
    for (int pass = 0; pass < 2; ++pass) {
        size_t nmiss = 0;
        for (size_t off = 0; off < npages; off += 16384) {
            const size_t cnt = MIN((size_t) 16384, npages - off);
            const long rc = syscall(SYS_move_pages, 0, (unsigned long) cnt, pages + off, NULL, status + off, 0);
            if (rc < 0) {
                atomic_store(&g_hina_mp_broken, 1);
                goto fail;
            }
        }
        for (size_t i = 0; i < npages; ++i) {
            if (status[i] < 0) {
                ++nmiss;
                if (pass == 0) {
                    (void) *(volatile const char *) pages[i]; // fault in (read-only touch)
                }
            }
        }
        if (nmiss == 0) break;
    }

    // run-length encode rows by the node of the page holding the row's first byte
    int cap = 64, n_runs = 0;
    rend = (int32_t *) malloc(cap * sizeof(int32_t));
    rlbl = (int8_t  *) malloc(cap * sizeof(int8_t));
    if (!rend || !rlbl) goto fail;
    int64_t cnt[GGML_HINA_NLBL] = {0};
    for (int64_t r = 0; r < ne01; ++r) {
        const size_t p = (size_t) (((uintptr_t) base + (uintptr_t) r*nb01 - b0) / pg);
        const int st = status[p];
        const int8_t lbl = (st >= 0 && st < GGML_NUMA_MAX_NODES) ? (int8_t) st : (int8_t) GGML_HINA_LBL_UNK;
        cnt[lbl]++;
        if (n_runs > 0 && rlbl[n_runs - 1] == lbl) {
            rend[n_runs - 1] = (int32_t) (r + 1);
            continue;
        }
        if (n_runs == cap) {
            cap *= 2;
            int32_t * ne_ = (int32_t *) realloc(rend, cap * sizeof(int32_t));
            if (!ne_) goto fail;
            rend = ne_;
            int8_t * nl_ = (int8_t *) realloc(rlbl, cap * sizeof(int8_t));
            if (!nl_) goto fail;
            rlbl = nl_;
        }
        rend[n_runs] = (int32_t) (r + 1);
        rlbl[n_runs] = lbl;
        ++n_runs;
    }
    if ((int64_t) n_runs * ggml_hina_moe_min_run() > ne01) {
        goto fail; // too fragmented (e.g. 4 KiB interleave): tiny chunks would cost more than locality gains
    }

    s = (struct ggml_hina_slab *) calloc(1, sizeof(*s));
    if (!s) goto fail;
    s->ok = 1; s->ne01 = ne01; s->nb01 = nb01; s->n_runs = n_runs;
    memcpy(s->cnt, cnt, sizeof(cnt));
    s->run_end = rend; s->run_lbl = rlbl;
    free(pages); free(status);
    return s;

fail:
    free(pages); free(status); free(rend); free(rlbl);
    return &g_hina_failed;
}

// Lock-free insert-once cache. All threads of an op look up the same keys in the same order;
// the CAS winner builds and publishes, others wait for the (immutable) pointer.
static const struct ggml_hina_slab * ggml_hina_get(const char * base, int64_t ne01, size_t nb01) {
    const uintptr_t key = (uintptr_t) base;
    if (key == 0) return &g_hina_failed;
    size_t idx = (size_t) (((uint64_t) (key >> 6) * 0x9E3779B97F4A7C15ull) >> (64 - GGML_HINA_CACHE_LOG));
    for (int probe = 0; probe < 64; ++probe, idx = (idx + 1) & (GGML_HINA_CACHE_CAP - 1)) {
        uintptr_t k = atomic_load_explicit(&g_hina_cache[idx].key, memory_order_acquire);
        if (k == 0) {
            uintptr_t expected = 0;
            if (atomic_compare_exchange_strong(&g_hina_cache[idx].key, &expected, key)) {
                struct ggml_hina_slab * s = ggml_hina_build(base, ne01, nb01);
                atomic_store_explicit(&g_hina_cache[idx].val, s, memory_order_release);
                return s;
            }
            k = expected;
        }
        if (k == key) {
            struct ggml_hina_slab * s;
            while ((s = atomic_load_explicit(&g_hina_cache[idx].val, memory_order_acquire)) == NULL) {
                ggml_thread_cpu_relax();
            }
            return s;
        }
    }
    return &g_hina_failed; // probe window full: consistent for every thread (slots only fill)
}
#else
#define GGML_HINA_SUPPORTED 0
static void ggml_hina_threadpool_init(struct ggml_threadpool * tp, const int * aff, int n_aff) {
    tp->hina_ok = false; UNUSED(aff); UNUSED(n_aff);
}
static const struct ggml_hina_slab * ggml_hina_get(const char * base, int64_t ne01, size_t nb01) {
    UNUSED(base); UNUSED(ne01); UNUSED(nb01);
    return &g_hina_failed;
}
#endif

struct ggml_hina_plan {
    int     n_groups;
    const struct ggml_hina_slab * S[GGML_HINA_MAX_IDS];
    int     T[GGML_NUMA_MAX_NODES];
    int64_t keep[GGML_NUMA_MAX_NODES];
    int64_t need[GGML_NUMA_MAX_NODES];
    int64_t sp  [GGML_NUMA_MAX_NODES];
    int64_t Q   [GGML_NUMA_MAX_NODES];
};

// Walks the plan for thread t (node m, rank k on that node) and reports its owned row ranges
// [r0, r1) of group g via emit(), merged and ascending. Ownership: node n's list is
// (its first keep[n] own-label rows in scan order) ++ (spill[sp[n] .. sp[n]+need[n])), split
// contiguously over the T[n] threads of n. Spill = every row not kept (other/unknown nodes,
// node-less labels, own-label excess beyond keep) in scan order. Disjoint + exhaustive.
typedef void (*ggml_hina_emit_t)(void * ud, int g, int64_t r0, int64_t r1);

static void ggml_hina_walk(const struct ggml_hina_plan * P, int m, int k,
                           ggml_hina_emit_t emit, void * ud) {
    const int64_t a = P->Q[m] *  k      / P->T[m];
    const int64_t b = P->Q[m] * (k + 1) / P->T[m];
    const int64_t mo0 = MIN(a, P->keep[m]), mo1 = MIN(b, P->keep[m]);
    const int64_t ms0 = P->sp[m] + MAX(a, P->keep[m]) - P->keep[m];
    const int64_t ms1 = P->sp[m] + MAX(b, P->keep[m]) - P->keep[m];

    int64_t seen[GGML_NUMA_MAX_NODES] = {0};
    int64_t spill = 0;
    int pg = -1; int64_t pr0 = 0, pr1 = 0;

#define HINA_EMIT(g_, x0_, x1_) do {                                              \
        if (pg == (g_) && pr1 == (x0_)) { pr1 = (x1_); }                          \
        else { if (pg >= 0) emit(ud, pg, pr0, pr1); pg = (g_); pr0 = (x0_); pr1 = (x1_); } \
    } while (0)

    for (int g = 0; g < P->n_groups; ++g) {
        if (seen[m] >= mo1 && spill >= ms1) break;
        const struct ggml_hina_slab * s = P->S[g];
        int64_t r = 0;
        for (int i = 0; i < s->n_runs; ++i) {
            const int64_t r1  = s->run_end[i];
            const int64_t len = r1 - r;
            const int     lbl = s->run_lbl[i];
            int64_t own = 0;
            if (lbl < GGML_NUMA_MAX_NODES && P->T[lbl] > 0) {
                own = MIN(len, MAX((int64_t) 0, P->keep[lbl] - seen[lbl]));
                if (lbl == m && own > 0) {
                    const int64_t x0 = MAX(seen[m], mo0), x1 = MIN(seen[m] + own, mo1);
                    if (x0 < x1) HINA_EMIT(g, r + (x0 - seen[m]), r + (x1 - seen[m]));
                }
                seen[lbl] += len;
            }
            const int64_t sl = len - own;
            if (sl > 0) {
                const int64_t x0 = MAX(spill, ms0), x1 = MIN(spill + sl, ms1);
                if (x0 < x1) HINA_EMIT(g, r + own + (x0 - spill), r + own + (x1 - spill));
                spill += sl;
            }
            r = r1;
        }
    }
    if (pg >= 0) emit(ud, pg, pr0, pr1);
#undef HINA_EMIT
}

struct ggml_hina_run_ctx {
    struct ggml_tensor * dst;
    const struct ggml_tensor * src0, * src1, * ids;
    const int32_t * b1_expert; const int * grp_start; const struct mmid_row_mapping * b1_row;
    size_t row_size; bool src1_cont; const void * wdata; int q8zmm;
};

static void ggml_hina_emit_compute(void * ud, int g, int64_t r0, int64_t r1) {
    const struct ggml_hina_run_ctx * c = (const struct ggml_hina_run_ctx *) ud;
    const char * src0_cur = (const char *) c->src0->data + (size_t) c->b1_expert[c->grp_start[g]] * c->src0->nb[2];
    ggml_compute_forward_mul_mat_id_one_chunk(
        c->dst, c->src0, c->src1, c->ids, /*cur_a =*/ 0, r0, r1, 0, 1,
        src0_cur, c->b1_row + c->grp_start[g], c->row_size, c->src1_cont, c->wdata, c->q8zmm);
}

struct ggml_hina_check_ctx { uint8_t * hit; int64_t ne01; int64_t assigned; };

static void ggml_hina_emit_check(void * ud, int g, int64_t r0, int64_t r1) {
    struct ggml_hina_check_ctx * c = (struct ggml_hina_check_ctx *) ud;
    for (int64_t r = r0; r < r1; ++r) {
        c->hit[g*c->ne01 + r]++;
    }
    c->assigned += r1 - r0;
}

static bool ggml_hina_moe_b1_slab(
        const struct ggml_compute_params * params, struct ggml_tensor * dst,
        const struct ggml_tensor * src0, const struct ggml_tensor * src1, const struct ggml_tensor * ids,
        int n_groups, const int32_t * b1_expert, const int * grp_start,
        const struct mmid_row_mapping * b1_row, size_t row_size, bool src1_cont, const void * wdata) {
    struct ggml_threadpool * tp = params->threadpool;
    if (!GGML_HINA_SUPPORTED || !ggml_hina_moe_enabled() || tp == NULL || !tp->hina_ok) {
        return false;
    }
    const int ith = params->ith;
    const int nth = params->nth;
    if (nth < 2 || nth > tp->n_threads || n_groups < 1 || n_groups > GGML_HINA_MAX_IDS) {
        return false;
    }
    const int q8zmm = !params->use_ref ? ggml_cpu_q8_0_zmm_rows(nth) : 0;
    if (src0->type == GGML_TYPE_Q8_0 && q8zmm > 0) {
        return false; // multi-row AVX-512 gemv numerics depend on chunk bounds
    }
    const int64_t ne01 = src0->ne[1];
    const size_t  nb01 = src0->nb[1];
    if (ne01 <= 0 || ne01 > INT32_MAX) {
        return false;
    }

    struct ggml_hina_plan P;
    memset(&P, 0, sizeof(P));
    P.n_groups = n_groups;
    const int m = tp->hina_tnode[ith];
    int k = 0;
    for (int t = 0; t < nth; ++t) {
        const int n = tp->hina_tnode[t];
        if (t < ith && n == m) ++k;
        P.T[n]++;
    }
    int n_active = 0;
    for (int n = 0; n < GGML_NUMA_MAX_NODES; ++n) n_active += P.T[n] > 0;
    if (n_active < 2) {
        return false; // single node: nothing to gain
    }

    int64_t c[GGML_NUMA_MAX_NODES] = {0};
    for (int g = 0; g < n_groups; ++g) {
        const char * base = (const char *) src0->data + (size_t) b1_expert[grp_start[g]] * src0->nb[2];
        const struct ggml_hina_slab * s = ggml_hina_get(base, ne01, nb01);
        if (!s->ok || s->ne01 != ne01 || s->nb01 != nb01) {
            return false;
        }
        P.S[g] = s;
        for (int n = 0; n < GGML_NUMA_MAX_NODES; ++n) c[n] += s->cnt[n];
    }

    // node quotas (balanced to +-1 row per thread-share), kept own rows, spill offsets
    const int64_t R = (int64_t) n_groups * ne01;
    int cumT = 0; int64_t spc = 0;
    for (int n = 0; n < GGML_NUMA_MAX_NODES; ++n) {
        const int64_t lo = R * cumT / nth;
        cumT += P.T[n];
        const int64_t hi = R * cumT / nth;
        P.Q[n]    = hi - lo;
        P.keep[n] = P.T[n] > 0 ? MIN(c[n], P.Q[n]) : 0;
        P.need[n] = P.Q[n] - P.keep[n];
        P.sp[n]   = spc;
        spc      += P.need[n];
    }

    if (ggml_hina_moe_check() && ith == 0) {
        struct ggml_hina_check_ctx cc = { (uint8_t *) calloc((size_t) R, 1), ne01, 0 };
        GGML_ASSERT(cc.hit != NULL);
        int rank[GGML_NUMA_MAX_NODES] = {0};
        for (int t = 0; t < nth; ++t) {
            const int n = tp->hina_tnode[t];
            ggml_hina_walk(&P, n, rank[n]++, ggml_hina_emit_check, &cc);
        }
        for (int64_t i = 0; i < R; ++i) {
            if (cc.hit[i] != 1) {
                GGML_ABORT("HiNa-MoE: row %lld covered %d times (R=%lld)", (long long) i, cc.hit[i], (long long) R);
            }
        }
        free(cc.hit);
    }

    const int hina_pin = ggml_hina_moe_pin();
#if !GGML_HINA_SUPPORTED
    UNUSED(hina_pin);
#else
    if (hina_pin && !tp->hina_tpinned[ith]) {
        static _Thread_local const void * pinned_tp = NULL;
        if (pinned_tp != tp) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(tp->hina_tcpu[ith], &set);
            pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
            pinned_tp = tp;
        }
    }
#endif

    {
        static atomic_int logged;
        if (ith == 0 && atomic_exchange(&logged, 1) == 0) {
            GGML_LOG_INFO("HiNa-MoE: active nth=%d nodes:", nth);
            for (int n = 0; n < GGML_NUMA_MAX_NODES; ++n) {
                if (P.T[n] > 0 || c[n] > 0) {
                    GGML_LOG_CONT(" n%d(T=%d rows=%lld keep=%lld)", n, P.T[n], (long long) c[n], (long long) P.keep[n]);
                }
            }
            GGML_LOG_CONT(" spill=%lld/%lld\n", (long long) spc, (long long) R);
        }
    }

    struct ggml_hina_run_ctx rc = {
        dst, src0, src1, ids, b1_expert, grp_start, b1_row, row_size, src1_cont, wdata, q8zmm,
    };
    ggml_hina_walk(&P, m, k, ggml_hina_emit_compute, &rc);
    return true;
}

static void * incr_ptr_aligned(void ** p, size_t size, size_t align) {

    void * ptr = *p;
    ptr = (void *) GGML_PAD((uintptr_t) ptr, align);
    *p = (void *) ((char *) ptr + size);
    return ptr;
}

static inline bool ggml_mmid_row_active(const struct ggml_tensor * ids, int64_t n_as,
                                        int64_t ne11, int64_t i12, int64_t i11) {
    // The dot kernel maps route id to activation row id % ne11.
    const char * row = (const char *) ids->data + i12*ids->nb[1];
    for (int64_t id = i11; id < ids->ne[0]; id += ne11) {
        const int32_t expert = *(const int32_t *) (row + id*ids->nb[0]);
        if (expert >= 0 && expert < n_as) {
            return true;
        }
    }
    return false;
}

static void ggml_compute_forward_mul_mat_id(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_tensor * ids = dst->src[2];

    if (ggml_type_is_exl3(src0->type)) {
        ggml_cpu_exl3_compute(params, dst);
        return;
    }

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const enum ggml_type type = src0->type;

    const bool src1_cont = ggml_is_contiguous(src1);

    enum ggml_type    const vec_dot_type    = type_traits_cpu[type].vec_dot_type;
    ggml_from_float_t const from_float      = type_traits_cpu[vec_dot_type].from_float;

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == ggml_type_size(type));
    GGML_ASSERT(nb10 == ggml_type_size(src1->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

#if defined(GGML_USE_IQK_MULMAT)
    // iqk port (Stage 2): MoE expert GEMM fast path (ik_llama kernels). Runtime-gated by
    // env GGML_IQK=1; owns its own Q8_2_X4 src1 quantization + row-mapping + per-expert
    // iqk_mul_mat_moe. Returns true if handled (then we're done), false to fall through.
    if (ggml_iqk_try_mul_mat_id(params, dst)) {
        return;
    }
#endif

    const char * skip_env = getenv("GGML_CPU_MMID_SKIP_INACTIVE");
    const bool skip_inactive = skip_env == NULL || strcmp(skip_env, "0") != 0;

    // row groups
    const int n_ids = ids->ne[0]; // n_expert_used
    const int n_as  = ne02;       // n_expert

    // ---------------------------------------------------------------------------
    // INF-70 D1: single-token fast path — no internal barrier.
    //
    // At n_tokens == 1 the row->expert map is trivial (one row per used id), so every
    // thread builds it itself in a few dozen bytes of stack, quantizes the activations
    // into its own private slice of wdata, and iterates ONLY the used experts. That
    // deletes, per call: the serial grouping pass by thread 0, the n_as-entry (512 here)
    // scan by every thread, and the ggml_barrier that published them.
    //
    // Bit-exactness: the local insertion sort is stable and orders experts ascending,
    // reproducing exactly the (cur_a ascending, row ascending-by-id) iteration of the
    // shared path; the same from_float runs over the same whole rows; the chunk plan and
    // the vec_dot call order inside each chunk are unchanged. dst rows are disjoint per
    // id, so no accumulation is shared between experts.
    //
    // The per-expert chunk counter is only *read* when nth < nchunk0*nchunk1; the
    // eligibility test below rejects the fast path in that case, so the counter (whose
    // initialiser the barrier used to publish) is provably dead here.
    // ---------------------------------------------------------------------------
    #define GGML_MMID_B1_MAX_IDS 64

    bool mmid_batch1 = ids->ne[1] == 1 && ne13 == 1 && n_ids > 0 && n_ids <= GGML_MMID_B1_MAX_IDS;

    const size_t mmid_b1_region = ggml_row_size(vec_dot_type, ne10)*ne11*ne12*ne13;

    if (mmid_batch1 && src1->type != vec_dot_type && params->wsize < (size_t) nth * mmid_b1_region) {
        mmid_batch1 = false;
    }
    for (int64_t c = 1; mmid_batch1 && c <= n_ids; ++c) {
        int64_t c0, c1;
        ggml_mul_mat_chunk_plan(ne01, c, nth, &c0, &c1);
        if (nth < c0*c1) {
            mmid_batch1 = false;
        }
    }

    if (mmid_batch1) {
        const size_t row_size = ggml_row_size(vec_dot_type, ne10);

        const void * wdata_used = src1->data;

        if (src1->type != vec_dot_type) {
            GGML_ASSERT(src1->type == GGML_TYPE_F32);

            char * const wdata_priv = (char *) params->wdata + (size_t) ith * mmid_b1_region;

            const size_t nbw1 = row_size;
            const size_t nbw2 = nbw1*ne11;

            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    if (skip_inactive && !ggml_mmid_row_active(ids, n_as, ne11, i12, i11)) {
                        continue;
                    }
                    from_float((const float *)((const char *) src1->data + i12*nb12 + i11*nb11),
                               (void *)               (wdata_priv      + i12*nbw2 + i11*nbw1),
                               ne10);
                }
            }

            wdata_used = wdata_priv;
        }

        // build the trivial row map locally, experts ascending, ids ascending within an expert
        int32_t                   b1_expert[GGML_MMID_B1_MAX_IDS];
        struct mmid_row_mapping   b1_row   [GGML_MMID_B1_MAX_IDS];
        int                       b1_n = 0;

        for (int id = 0; id < n_ids; ++id) {
            const int32_t i02 = *(const int32_t *) ((const char *) ids->data + id*ids->nb[0]);

            // Invalid expert IDs are inactive SER routes.  The output row is written by
            // nobody else, so a single thread may zero it without synchronisation.
            if (i02 < 0 || i02 >= n_as) {
                if (ith == 0) {
                    memset((char *) dst->data + id*nb1, 0, ne0*sizeof(float));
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
            b1_row   [pos] = (struct mmid_row_mapping) { id, 0 };
            ++b1_n;
        }

        // ------------------------------------------------------------------------------
        // INF-70 B3-k: flat slab partition. The per-expert chunk plan below gives every
        // thread a 1/nth row stripe of EVERY used expert (14–54 rows, 19–26 KB, ten short
        // streams per op at 48 threads). Instead treat the used experts' rows as ONE flat
        // space of n_groups*ne01 rows (experts ascending — the order the loop below
        // iterates) and give thread ith the contiguous range [total*ith/nth,
        // total*(ith+1)/nth): one long run of at most two adjacent expert slabs, balanced
        // to ±1 row. Bit-identical: _one_chunk computes each output row with one vec_dot
        // over the whole row whatever the chunk bounds, and dst rows stay disjoint per
        // (id, row). Taken only for distinct experts (cne1 == 1 everywhere — the top-k
        // decode case); anything else keeps the per-expert chunk plan.
        // ------------------------------------------------------------------------------
        {
            int  grp_start[GGML_MMID_B1_MAX_IDS];
            int  n_groups = 0;
            bool slab_ok  = ggml_mmid_slab_enabled() && b1_n > 0;
            for (int i = 0; i < b1_n; ) {
                int j = i;
                while (j < b1_n && b1_expert[j] == b1_expert[i]) {
                    ++j;
                }
                if (j - i != 1) {
                    slab_ok = false;
                }
                grp_start[n_groups++] = i;
                i = j;
            }

            // DS41 OPT-2 HiNa-MoE: same flat row space, but rows are handed to threads whose
            // NUMA node holds the backing pages. Returns false (all threads agree) => stock.
            if (slab_ok && ggml_hina_moe_b1_slab(params, dst, src0, src1, ids, n_groups,
                                                 b1_expert, grp_start, b1_row, row_size,
                                                 src1_cont, wdata_used)) {
                return;
            }

            if (slab_ok) {
                const int64_t rows_total = (int64_t) n_groups * ne01;
                const int64_t r0 = (rows_total * ith) / nth;
                const int64_t r1 = (rows_total * (ith + 1)) / nth;

                for (int64_t r = r0; r < r1; ) {
                    const int     g  = (int) (r / ne01);
                    const int64_t g0 = (int64_t) g * ne01;
                    const int64_t re = MIN(r1, g0 + ne01);

                    const char * src0_cur = (const char *) src0->data + b1_expert[grp_start[g]]*nb02;

                    // cur_a == 0 with a base pointing at this expert's rows and at its
                    // single row-map entry reproduces MMID_MATRIX_ROW(cur_a, 0) exactly.
                    ggml_compute_forward_mul_mat_id_one_chunk(
                        dst, src0, src1, ids, /*cur_a =*/ 0,
                        r - g0, re - g0, /*ir1_start =*/ 0, /*ir1_end =*/ 1,
                        src0_cur, b1_row + grp_start[g], row_size, src1_cont, wdata_used,
                        !params->use_ref ? ggml_cpu_q8_0_zmm_rows(params->nth) : 0
                    );

                    r = re;
                }

                return;
            }
        }

        for (int i = 0; i < b1_n; ) {
            int j = i;
            while (j < b1_n && b1_expert[j] == b1_expert[i]) {
                ++j;
            }

            const int64_t cur_a = b1_expert[i];
            const int64_t cne1  = j - i;

            const char * src0_cur = (const char *) src0->data + cur_a*nb02;

            int64_t nchunk0, nchunk1;
            ggml_mul_mat_chunk_plan(ne01, cne1, nth, &nchunk0, &nchunk1);
            GGML_ASSERT(nth >= nchunk0*nchunk1);

            const int64_t dr0 = (ne01 + nchunk0 - 1) / nchunk0;
            const int64_t dr1 = (cne1 + nchunk1 - 1) / nchunk1;

            if (ith < nchunk0*nchunk1) {
                const int64_t ith0 = ith % nchunk0;
                const int64_t ith1 = ith / nchunk0;

                const int64_t ir0_start = dr0 * ith0;
                const int64_t ir0_end   = MIN(ir0_start + dr0, ne01);

                const int64_t ir1_start = dr1 * ith1;
                const int64_t ir1_end   = MIN(ir1_start + dr1, cne1);

                // cur_a == 0 with a base pointing at this expert's rows reproduces
                // MMID_MATRIX_ROW(cur_a, i1) of the shared map exactly.
                ggml_compute_forward_mul_mat_id_one_chunk(
                    dst, src0, src1, ids, /*cur_a =*/ 0,
                    ir0_start, ir0_end, ir1_start, ir1_end,
                    src0_cur, b1_row + i, row_size, src1_cont, wdata_used,
                    !params->use_ref ? ggml_cpu_q8_0_zmm_rows(params->nth) : 0
                );
            }

            i = j;
        }

        return;
    }

#ifdef GGML_CPU_PROF
    const int64_t mmid_t0 = ggml_cpu_prof_mm_enabled() ? ggml_time_us() : 0;
    int64_t mmid_t_quant = 0, mmid_t_map = 0, mmid_t_dots = 0;
#endif

    void * wdata_cur = params->wdata;

    if (src1->type != vec_dot_type) {
        incr_ptr_aligned(&wdata_cur, ggml_row_size(vec_dot_type, ggml_nelements(src1)), sizeof(int64_t));
    }

    const char * steal_env = getenv("GGML_CPU_MMID_WORKSTEAL");
    const bool steal = steal_env && strcmp(steal_env, "1") == 0;
    const size_t routes = (size_t) n_ids * ids->ne[1];
    // A cached compact plan may still be in use after the switch is turned off.
    const size_t used = (char *) wdata_cur - (char *) params->wdata;
    const bool csr = ggml_mmid_csr_enabled() ||
        params->wsize < used + ggml_mmid_map_size(n_as, routes, false) + (size_t) (n_as + 1)*CACHE_LINE_SIZE + sizeof(int64_t);
    int64_t * matrix_row_counts = incr_ptr_aligned(&wdata_cur, ggml_mmid_map_size(n_as, routes, csr), sizeof(int64_t));
    struct mmid_row_mapping * matrix_rows = (struct mmid_row_mapping *) (matrix_row_counts + n_as + csr);

    char (*atomic_current_chunk)[CACHE_LINE_SIZE] = // [n_as]
        incr_ptr_aligned(&wdata_cur, CACHE_LINE_SIZE * n_as, CACHE_LINE_SIZE);

    GGML_ASSERT(params->wsize >= (size_t)((char *) wdata_cur - (char *) params->wdata));

    if (src1->type != vec_dot_type) {
        char * wdata = params->wdata;

        const size_t nbw0 = ggml_type_size(vec_dot_type);
        const size_t nbw1 = ggml_row_size(vec_dot_type, ne10);
        const size_t nbw2 = nbw1*ne11;
        const size_t nbw3 = nbw2*ne12;

        assert(params->wsize >= ne13*nbw3);
        GGML_ASSERT(src1->type == GGML_TYPE_F32);

#if 0
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = ith; i12 < ne12; i12 += nth) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11),
                               (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1),
                               ne10);
                }
            }
        }
#else
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    if (skip_inactive && !ggml_mmid_row_active(ids, n_as, ne11, i12, i11)) {
                        continue;
                    }
                    size_t bs = ggml_blck_size(vec_dot_type);
                    int64_t ne10_block_start = (ith * ne10/bs) / nth;
                    int64_t ne10_block_end   = ((ith + 1) * ne10/bs) / nth;
                    from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11 + ne10_block_start*bs*nb10),
                               (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1 + ne10_block_start*nbw0),
                               (ne10_block_end - ne10_block_start) * bs);
                }
            }
        }
#endif
    }
#ifdef GGML_CPU_PROF
    if (mmid_t0 != 0) mmid_t_quant = ggml_time_us();
#endif

    if (ith == 0) {
        // initialize matrix_row_counts
        memset(matrix_row_counts, 0, n_as*sizeof(int64_t));

        // group rows by src0 matrix
        for (int64_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
            for (int id = 0; id < n_ids; ++id) {
                const int32_t i02 = *(const int32_t *) ((const char *) ids->data + iid1*ids->nb[1] + id*ids->nb[0]);

                // Invalid expert IDs are inactive SER routes.  Do not rely on
                // assert here: NDEBUG builds must neither write outside the
                // row map nor leave the corresponding output row stale.
                if (i02 < 0 || i02 >= n_as) {
                    memset((char *) dst->data + id*nb1 + iid1*nb2, 0, ne0*sizeof(float));
                    continue;
                }

                if (!csr) {
                    MMID_MATRIX_ROW(i02, matrix_row_counts[i02]) = (struct mmid_row_mapping) {id, iid1};
                }
                ++matrix_row_counts[i02];
            }
        }

        if (csr) {
            // Scatter backwards from exclusive ends, leaving stable starts in the same array.
            for (int a = 1; a < n_as; ++a) {
                matrix_row_counts[a] += matrix_row_counts[a - 1];
            }
            matrix_row_counts[n_as] = matrix_row_counts[n_as - 1];
            for (int64_t t = ids->ne[1]; t-- > 0;) {
                const char * row = (const char *) ids->data + t*ids->nb[1];
                for (int id = n_ids; id-- > 0;) {
                    const int32_t a = *(const int32_t *) (row + id*ids->nb[0]);
                    if (a >= 0 && a < n_as) {
                        matrix_rows[--matrix_row_counts[a]] = (struct mmid_row_mapping) {id, t};
                    }
                }
            }
        }
    }

    // reset current_chunk
    for (int cur_a = ith; cur_a < n_as; cur_a += nth) {
        atomic_int * current_chunk_ctr = (atomic_int *)(atomic_current_chunk + cur_a);
        atomic_store_explicit(current_chunk_ctr, steal ? 0 : nth, memory_order_relaxed);
    }

#ifdef GGML_CPU_PROF
    if (mmid_t0 != 0) mmid_t_map = ggml_time_us();
#endif
    ggml_barrier(params->threadpool);

    for (int cur_a = 0; cur_a < n_as; ++cur_a) {
        const int64_t start = csr ? matrix_row_counts[cur_a] : 0;
        const int64_t cne1 = csr ? matrix_row_counts[cur_a + 1] - start : matrix_row_counts[cur_a];

        if (cne1 == 0) {
            continue;
        }

        const char * src0_cur = (const char *) src0->data + cur_a * nb02;
        const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
        const size_t row_size = ggml_row_size(vec_dot_type, ne10);

        const int64_t nr0 = ne01;
        const int64_t nr1 = cne1;

        int64_t nchunk0, nchunk1;
        ggml_mul_mat_chunk_plan(nr0, nr1, nth, &nchunk0, &nchunk1);

        const int64_t dr0 = (nr0 + nchunk0 - 1) / nchunk0;
        const int64_t dr1 = (nr1 + nchunk1 - 1) / nchunk1;

        atomic_int * current_chunk_ctr = (atomic_int *)(atomic_current_chunk + cur_a);
        int current_chunk = steal ? atomic_fetch_add_explicit(current_chunk_ctr, 1, memory_order_relaxed) : ith;

        while (current_chunk < nchunk0 * nchunk1) {
            const int64_t ith0 = current_chunk % nchunk0;
            const int64_t ith1 = current_chunk / nchunk0;

            const int64_t ir0_start = dr0 * ith0;
            const int64_t ir0_end = MIN(ir0_start + dr0, nr0);

            const int64_t ir1_start = dr1 * ith1;
            const int64_t ir1_end = MIN(ir1_start + dr1, nr1);

            ggml_compute_forward_mul_mat_id_one_chunk(
                dst, src0, src1, ids, csr ? 0 : cur_a,
                ir0_start, ir0_end, ir1_start, ir1_end,
                src0_cur, matrix_rows + start, row_size, src1_cont, wdata,
                !params->use_ref ? ggml_cpu_q8_0_zmm_rows(params->nth) : 0
            );

            if (!steal && nth >= nchunk0 * nchunk1) {
                break;
            }

            current_chunk = atomic_fetch_add_explicit(current_chunk_ctr, 1, memory_order_relaxed);
        }
    }
#ifdef GGML_CPU_PROF
    if (mmid_t0 != 0 && ith == 0) {
        mmid_t_dots = ggml_time_us();
        fprintf(stderr, "[mmid_prof] type=%-8s ne11=%lld n_as=%d quant=%.0fus map=%.0fus dots=%.0fus total=%.0fus\n",
                ggml_type_name(type), (long long) ne11, n_as,
                (double)(mmid_t_quant - mmid_t0), (double)(mmid_t_map - mmid_t_quant),
                (double)(mmid_t_dots - mmid_t_map), (double)(mmid_t_dots - mmid_t0));
    }
#endif
}

/////////////////////////////////

static void ggml_compute_forward(struct ggml_compute_params * params, struct ggml_tensor * tensor) {
    GGML_ASSERT(params);

    if (tensor->op == GGML_OP_NONE || ggml_is_empty(tensor)) {
        return;
    }

    if ((tensor->flags & GGML_CPU_TFLAG_HC_ANCHOR) != 0) {
        ggml_cpu_hc_fuse_run(params, tensor, params->threadpool ? params->threadpool->hc_plan : NULL);
        return;
    }

    // extra_buffer op?
    if (ggml_cpu_extra_compute_forward(params, tensor)) {
        return;
    }

    switch (tensor->op) {
        case GGML_OP_DUP:
            {
                ggml_compute_forward_dup(params, tensor);
            } break;
        case GGML_OP_ADD:
            {
                ggml_compute_forward_add(params, tensor);
            } break;
        case GGML_OP_ADD_ID:
            {
                ggml_compute_forward_add_id(params, tensor);
            } break;
        case GGML_OP_ADD1:
            {
                ggml_compute_forward_add1(params, tensor);
            } break;
        case GGML_OP_ACC:
            {
                ggml_compute_forward_acc(params, tensor);
            } break;
        case GGML_OP_SUB:
            {
                ggml_compute_forward_sub(params, tensor);
            } break;
        case GGML_OP_MUL:
            {
                ggml_compute_forward_mul(params, tensor);
            } break;
        case GGML_OP_DIV:
            {
                ggml_compute_forward_div(params, tensor);
            } break;
        case GGML_OP_SQR:
            {
                ggml_compute_forward_sqr(params, tensor);
            } break;
        case GGML_OP_SQRT:
            {
                ggml_compute_forward_sqrt(params, tensor);
            } break;
        case GGML_OP_LOG:
            {
                ggml_compute_forward_log(params, tensor);
            } break;
        case GGML_OP_SIN:
            {
                ggml_compute_forward_sin(params, tensor);
            } break;
        case GGML_OP_COS:
            {
                ggml_compute_forward_cos(params, tensor);
            } break;
        case GGML_OP_SUM:
            {
                ggml_compute_forward_sum(params, tensor);
            } break;
        case GGML_OP_SUM_ROWS:
            {
                ggml_compute_forward_sum_rows(params, tensor);
            } break;
        case GGML_OP_CUMSUM:
            {
                ggml_compute_forward_cumsum(params, tensor);
            } break;
        case GGML_OP_MEAN:
            {
                ggml_compute_forward_mean(params, tensor);
            } break;
        case GGML_OP_MEAN_D1:
            {
                ggml_compute_forward_mean_d1(params, tensor);
            } break;
        case GGML_OP_MOE_TOPK_NORM:
            {
                ggml_compute_forward_moe_topk_norm(params, tensor);
            } break;
        case GGML_OP_ARGMAX:
            {
                ggml_compute_forward_argmax(params, tensor);
            } break;
        case GGML_OP_COUNT_EQUAL:
            {
                ggml_compute_forward_count_equal(params, tensor);
            } break;
        case GGML_OP_REPEAT:
            {
                ggml_compute_forward_repeat(params, tensor);
            } break;
        case GGML_OP_REPEAT_BACK:
            {
                ggml_compute_forward_repeat_back(params, tensor);
            } break;
        case GGML_OP_CONCAT:
            {
                ggml_compute_forward_concat(params, tensor);
            } break;
        case GGML_OP_SILU_BACK:
            {
                ggml_compute_forward_silu_back(params, tensor);
            } break;
        case GGML_OP_NORM:
            {
                ggml_compute_forward_norm(params, tensor);
            } break;
        case GGML_OP_RMS_NORM:
            {
                ggml_compute_forward_rms_norm(params, tensor);
            } break;
        case GGML_OP_RMS_NORM_BACK:
            {
                ggml_compute_forward_rms_norm_back(params, tensor);
            } break;
        case GGML_OP_GROUP_NORM:
            {
                ggml_compute_forward_group_norm(params, tensor);
            } break;
        case GGML_OP_L2_NORM:
            {
                ggml_compute_forward_l2_norm(params, tensor);
            } break;
        case GGML_OP_MUL_MAT:
            {
                ggml_compute_forward_mul_mat(params, tensor);
            } break;
        case GGML_OP_MUL_MAT_ID:
            {
                ggml_compute_forward_mul_mat_id(params, tensor);
            } break;
        case GGML_OP_OUT_PROD:
            {
                ggml_compute_forward_out_prod(params, tensor);
            } break;
        case GGML_OP_SCALE:
            {
                ggml_compute_forward_scale(params, tensor);
            } break;
        case GGML_OP_SET:
            {
                ggml_compute_forward_set(params, tensor);
            } break;
        case GGML_OP_CPY:
            {
                ggml_compute_forward_cpy(params, tensor);
            } break;
        case GGML_OP_CONT:
            {
                ggml_compute_forward_cont(params, tensor);
            } break;
        case GGML_OP_GET_ROWS:
            {
                ggml_compute_forward_get_rows(params, tensor);
            } break;
        case GGML_OP_GET_ROWS_BACK:
            {
                ggml_compute_forward_get_rows_back(params, tensor);
            } break;
        case GGML_OP_SET_ROWS:
            {
                ggml_compute_forward_set_rows(params, tensor);
            } break;
        case GGML_OP_DIAG:
            {
                ggml_compute_forward_diag(params, tensor);
            } break;
        case GGML_OP_DIAG_MASK_INF:
            {
                ggml_compute_forward_diag_mask_inf(params, tensor);
            } break;
        case GGML_OP_DIAG_MASK_ZERO:
            {
                ggml_compute_forward_diag_mask_zero(params, tensor);
            } break;
        case GGML_OP_SOFT_MAX:
            {
                ggml_compute_forward_soft_max(params, tensor);
            } break;
        case GGML_OP_SOFT_MAX_BACK:
            {
                ggml_compute_forward_soft_max_ext_back(params, tensor);
            } break;
        case GGML_OP_ROPE:
            {
                ggml_compute_forward_rope(params, tensor);
            } break;
        case GGML_OP_ROPE_BACK:
            {
                ggml_compute_forward_rope_back(params, tensor);
            } break;
        case GGML_OP_CLAMP:
            {
                ggml_compute_forward_clamp(params, tensor);
            } break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_compute_forward_conv_transpose_1d(params, tensor);
            } break;
        case GGML_OP_IM2COL:
            {
                ggml_compute_forward_im2col(params, tensor);
            } break;
        case GGML_OP_IM2COL_BACK:
            {
                ggml_compute_forward_im2col_back_f32(params, tensor);
            } break;
        case GGML_OP_IM2COL_3D:
            {
                ggml_compute_forward_im2col_3d(params, tensor);
            } break;
        case GGML_OP_COL2IM_1D:
            {
                ggml_compute_forward_col2im_1d(params, tensor);
            } break;
        case GGML_OP_CONV_2D:
            {
                ggml_compute_forward_conv_2d(params, tensor);
            } break;
        case GGML_OP_CONV_3D:
            {
                ggml_compute_forward_conv_3d(params, tensor);
            } break;
        case GGML_OP_CONV_2D_DW:
            {
                ggml_compute_forward_conv_2d_dw(params, tensor);
            } break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            {
                ggml_compute_forward_conv_transpose_2d(params, tensor);
            } break;
        case GGML_OP_POOL_1D:
            {
                ggml_compute_forward_pool_1d(params, tensor);
            } break;
        case GGML_OP_POOL_2D:
            {
                ggml_compute_forward_pool_2d(params, tensor);
            } break;
        case GGML_OP_POOL_2D_BACK:
            {
                ggml_compute_forward_pool_2d_back(params, tensor);
            } break;
        case GGML_OP_UPSCALE:
            {
                ggml_compute_forward_upscale(params, tensor);
            } break;
        case GGML_OP_PAD:
            {
                ggml_compute_forward_pad(params, tensor);
            } break;
        case GGML_OP_PAD_REFLECT_1D:
            {
                ggml_compute_forward_pad_reflect_1d(params, tensor);
            } break;
        case GGML_OP_ROLL:
            {
                ggml_compute_forward_roll(params, tensor);
            } break;
        case GGML_OP_ARANGE:
            {
                ggml_compute_forward_arange(params, tensor);
            } break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            {
                ggml_compute_forward_timestep_embedding(params, tensor);
            } break;
        case GGML_OP_ARGSORT:
            {
                ggml_compute_forward_argsort(params, tensor);
            } break;
        case GGML_OP_TOP_K:
            {
                ggml_compute_forward_top_k(params, tensor);
            } break;
        case GGML_OP_LEAKY_RELU:
            {
                ggml_compute_forward_leaky_relu(params, tensor);
            } break;
        case GGML_OP_TRI:
            {
                ggml_compute_forward_tri(params, tensor);
            } break;
        case GGML_OP_FILL:
            {
                ggml_compute_forward_fill(params, tensor);
            } break;
        case GGML_OP_FLASH_ATTN_EXT:
            {
                ggml_compute_forward_flash_attn_ext(params, tensor);
            } break;
        case GGML_OP_FLASH_ATTN_BACK:
            {
                int32_t t = ggml_get_op_params_i32(tensor, 0);
                GGML_ASSERT(t == 0 || t == 1);
                bool masked = t != 0;
                ggml_compute_forward_flash_attn_back(params, masked, tensor);
            } break;
        case GGML_OP_SSM_CONV:
            {
                ggml_compute_forward_ssm_conv(params, tensor);
            } break;
        case GGML_OP_SSM_SCAN:
            {
                ggml_compute_forward_ssm_scan(params, tensor);
            } break;
        case GGML_OP_WIN_PART:
            {
                ggml_compute_forward_win_part(params, tensor);
            } break;
        case GGML_OP_WIN_UNPART:
            {
                ggml_compute_forward_win_unpart(params, tensor);
            } break;
        case GGML_OP_UNARY:
            {
                ggml_compute_forward_unary(params, tensor);
            } break;
        case GGML_OP_GLU:
            {
                ggml_compute_forward_glu(params, tensor);
            } break;
        case GGML_OP_GET_REL_POS:
            {
                ggml_compute_forward_get_rel_pos(params, tensor);
            } break;
        case GGML_OP_ADD_REL_POS:
            {
                ggml_compute_forward_add_rel_pos(params, tensor);
            } break;
        case GGML_OP_RWKV_WKV6:
            {
                ggml_compute_forward_rwkv_wkv6(params, tensor);
            } break;
        case GGML_OP_GATED_LINEAR_ATTN:
            {
                ggml_compute_forward_gla(params, tensor);
            } break;
        case GGML_OP_RWKV_WKV7:
            {
                ggml_compute_forward_rwkv_wkv7(params, tensor);
            } break;
        case GGML_OP_SOLVE_TRI:
            {
                ggml_compute_forward_solve_tri(params, tensor);
            } break;
        case GGML_OP_GATED_DELTA_NET:
            {
                ggml_compute_forward_gated_delta_net(params, tensor);
            } break;
        case GGML_OP_LIGHTNING_INDEXER:
            {
                ggml_compute_forward_lightning_indexer(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_COMB:
            {
                ggml_compute_forward_dsv4_hc_comb(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_PRE:
            {
                ggml_compute_forward_dsv4_hc_pre(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_POST:
            {
                ggml_compute_forward_dsv4_hc_post(params, tensor);
            } break;
        case GGML_OP_GATHER_ROWS_E4M3_E8M0:
            {
                ggml_compute_forward_gather_rows_e4m3_e8m0(params, tensor);
            } break;
        case GGML_OP_OARSKV:
            {
                ggml_compute_forward_oarskv(params, tensor);
            } break;
        case GGML_OP_MAP_CUSTOM1:
            {
                ggml_compute_forward_map_custom1(params, tensor);
            }
            break;
        case GGML_OP_MAP_CUSTOM2:
            {
                ggml_compute_forward_map_custom2(params, tensor);
            }
            break;
        case GGML_OP_MAP_CUSTOM3:
            {
                ggml_compute_forward_map_custom3(params, tensor);
            }
            break;
        case GGML_OP_CUSTOM:
            {
                ggml_compute_forward_custom(params, tensor);
            }
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            {
                ggml_compute_forward_cross_entropy_loss(params, tensor);
            }
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            {
                ggml_compute_forward_cross_entropy_loss_back(params, tensor);
            }
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            {
                ggml_compute_forward_opt_step_adamw(params, tensor);
            }
            break;
        case GGML_OP_OPT_STEP_SGD:
            {
                ggml_compute_forward_opt_step_sgd(params, tensor);
            }
            break;
        case GGML_OP_NONE:
            {
                // nop
            } break;
        case GGML_OP_RESHAPE:
            {
                // nop
            } break;
        case GGML_OP_PERMUTE:
            {
                // nop
            } break;
        case GGML_OP_VIEW:
            {
                // nop
            } break;
        case GGML_OP_TRANSPOSE:
            {
                // nop
            } break;
        case GGML_OP_COUNT:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// Android's libc implementation "bionic" does not support setting affinity
#if defined(__gnu_linux__)
// OPT-246: GGML_CPU_NUMA_PIN_ONCE=1 caches the last applied NUMA pin per thread
// (key: thread_n, strategy, n_nodes, current_node) and skips the idempotent
// pthread_setaffinity_np on subsequent graph computes.  The cache is invalidated
// whenever the thread's affinity is changed elsewhere (clear/apply_affinity).
static int ggml_cpu_numa_pin_once_enabled(void) {
    static _Atomic int cached = -1;
    int v = atomic_load_explicit(&cached, memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_NUMA_PIN_ONCE");
        v = (e == NULL || strcmp(e, "0") != 0) ? 1 : 0;
        atomic_store_explicit(&cached, v, memory_order_relaxed);
    }
    return v;
}
static _Thread_local uint64_t ggml_numa_pin_key = 0; // 0 = not pinned / invalid

static void set_numa_thread_affinity(int thread_n) {
    if (!ggml_is_numa()) {
        return;
    }

    uint64_t key = 0;
    if (ggml_cpu_numa_pin_once_enabled()) {
        key = 1ull
            | ((uint64_t)(uint32_t)thread_n & 0xffffu) << 1
            | ((uint64_t)g_state.numa.numa_strategy & 0xffu) << 17
            | ((uint64_t)g_state.numa.n_nodes & 0xffffu) << 25
            | ((uint64_t)g_state.numa.current_node & 0xffffu) << 41;
        if (ggml_numa_pin_key == key) {
            return;
        }
    }

    int node_num;
    int rv;
    size_t setsize = CPU_ALLOC_SIZE(g_state.numa.total_cpus);

    switch(g_state.numa.numa_strategy) {
        case GGML_NUMA_STRATEGY_DISTRIBUTE:
            // run thread on node_num thread_n / (threads per node)
            node_num = thread_n % g_state.numa.n_nodes;
            break;
        case GGML_NUMA_STRATEGY_ISOLATE:
            // run thread on current_node
            node_num = g_state.numa.current_node;
            break;
        case GGML_NUMA_STRATEGY_NUMACTL:
            // use the cpuset that numactl gave us
            rv = pthread_setaffinity_np(pthread_self(), setsize, &g_state.numa.cpuset);
            if (rv) {
                fprintf(stderr, "warning: pthread_setaffinity_np() failed: %s\n",strerror(rv));
            } else if (key) {
                ggml_numa_pin_key = key;
            }
            return;
        default:
            return;
    }

    struct ggml_numa_node * node = &g_state.numa.nodes[node_num];

    cpu_set_t * cpus = CPU_ALLOC(g_state.numa.total_cpus);
    CPU_ZERO_S(setsize, cpus);
    for (size_t i = 0; i < node->n_cpus; ++i) {
        CPU_SET_S(node->cpus[i], setsize, cpus);
    }

    rv = pthread_setaffinity_np(pthread_self(), setsize, cpus);
    if (rv) {
            fprintf(stderr, "warning: pthread_setaffinity_np() failed: %s\n", strerror(rv));
    } else if (key) {
        ggml_numa_pin_key = key;
    }

    CPU_FREE(cpus);
}

static void clear_numa_thread_affinity(void) {
    if (!ggml_is_numa()) {
        return;
    }
    ggml_numa_pin_key = 0; // OPT-246: invalidate cached pin

    size_t setsize = CPU_ALLOC_SIZE(g_state.numa.total_cpus);

    cpu_set_t * cpus = CPU_ALLOC(g_state.numa.total_cpus);
    CPU_ZERO_S(setsize, cpus);
    for (unsigned i = 0; i < g_state.numa.total_cpus; ++i) {
        CPU_SET_S(i, setsize, cpus);
    }

    int rv = pthread_setaffinity_np(pthread_self(), setsize, cpus);
    if (rv) {
        fprintf(stderr, "warning: pthread_setaffinity_np() failed: %s\n", strerror(rv));
    }

    CPU_FREE(cpus);
}
#else
// TODO: Windows etc.
// (the linux implementation may also work on BSD, someone should test)
static void set_numa_thread_affinity(int thread_n) { UNUSED(thread_n);  }
static void clear_numa_thread_affinity(void) {}
#endif

extern int64_t ggml_cpu_set_rows_colsplit_chunks(const struct ggml_tensor * dst);

// minimum dst bytes for a multi-threaded get_rows; overridable for testing / tuning
static int64_t ggml_get_rows_min_bytes(void) {
    static int64_t v = -1;
    if (v < 0) {
        const char * s = getenv("GGML_GET_ROWS_MIN_BYTES");
        v = s ? atoll(s) : (64*1024);
        if (v < 0) {
            v = 0;
        }
    }
    return v;
}


// ---------------------------------------------------------------------------
// INF-70 SYNC-2: tiny-op barrier elision ("solo runs").
//
// The CPU graph loop pays ONE ggml_barrier() per executed node, unconditionally and
// independently of ggml_get_n_tasks() -- every thread walks every node, and threads with no
// work still arrive at the barrier.  Measured on qwen4exp at t48: ~2.4 us per node of
// barrier+straggler, so 1,631 nodes of the small-op family (ADD/SCALE/CONT/MEAN_D1/RMS_NORM/
// SET_ROWS/L2_NORM) burn 4.34 ms of a 96.3 ms token while computing ~0.7 ms.
//
// A barrier after node k exists to publish k's writes to the threads that read them.  If node k
// is executed by thread 0 ALONE, and node k+1 is also executed by thread 0 alone, no other
// thread can observe either result before the next barrier, so the barrier between them is
// dead.  We therefore detect maximal runs of "solo" nodes, run the whole run on thread 0 with
// (ith=0, nth=1), and emit a single barrier at the end of the run.
//
// Solo eligibility is deliberately narrow so that this is BIT-IDENTICAL by construction rather
// than by argument: the whitelisted kernels all partition by rows via get_thread_range(), and
// we require ggml_nrows(dst) == 1, which means thread 0 was already doing 100% of the work with
// nth=48.  Passing nth=1 therefore changes neither the arithmetic nor its order, and adds no
// work.  Column-partitioned ops (MEAN_D1) and ops that call ggml_barrier() internally (SET,
// ACC, OUT_PROD, FLASH_ATTN_EXT, GATED_DELTA_NET, MUL_MAT*, ...) are excluded -- running the
// latter on one thread would deadlock.
//
// Zero-element nodes (219/token here: the recurrent-state rollback SCALE/GET_ROWS/CPY triples)
// write nothing at all, so they are solo-eligible for any op and also serve as run glue.
//
// INF-70 CHAMPION-1: both DEFAULT ON (bit-identical; +3.86% and +0.87% plain).
// Escape hatches: GGML_TINY_SOLO=0 / GGML_EMPTY_SKIP=0 restore upstream barrier behaviour
// with no rebuild.  GGML_TINY_SOLO_MAX caps dst elements.
static bool    ggml_cpu_tiny_solo     = true;   // set once in ggml_cpu_init(), read-only after
static bool    ggml_cpu_empty_skip    = true;   // INF-70 SYNC-9: drop zero-element nodes + their barrier
static int64_t ggml_cpu_tiny_solo_max = 4096;   // keep big single-row nodes available to GGML_ROWCOL_SPLIT

// INF-70 SYNC-15: GGML_TINY_SOLO_ROWS — the largest ggml_nrows() a node may have and still be
// solo-eligible.  1 (the default) is the champion's batch-1-only behaviour.
//
// The champion's predicate is gated on nrows == 1 because at one row thread 0 was ALREADY
// doing 100% of the work under the row-range split, so nth=1 adds no work at all.  On the MTP
// trunk graph the tensors carry ~4 tokens, nrows is 4, and the gate never fires -- the whole
// lever is inert exactly where the serving config spends its time.
//
// Widening it is still bit-identical (the whitelisted kernels partition by rows, and running
// all R rows on thread 0 performs the identical per-element arithmetic in the identical order),
// and it is still correct to elide the barrier (only thread 0 writes inside a solo run, and no
// other thread reads any of it before the run's closing barrier).  What it is NOT is free: at
// R rows the run serialises R times the per-row work onto thread 0 to save one ~3.1 us barrier.
// GGML_TINY_SOLO_MAX still caps total dst elements, so the serialised work stays bounded.
static int64_t ggml_cpu_tiny_solo_rows = 1;
// Element cap applied ONLY to multi-row solo candidates (nrows > 1).  At one row the solo run
// is free -- thread 0 was doing all of it anyway -- but at R rows GGML_ROWCOL_SPLIT was already
// spreading the node over the whole team, so the run really does serialise work.  This cap is
// what bounds that; GGML_TINY_SOLO_ROWS_MAX overrides it.
static int64_t ggml_cpu_tiny_solo_rows_max = 4096;

// INF-70 CHAMPION-1 build marker (see ggml.c).
__attribute__((used)) static const char ggml_inf70_champion_cpu_marker[] =
    "INF70_CHAMPION_CPU_DEFAULT_ON=GGML_ROWCOL_SPLIT,GGML_TINY_SOLO,GGML_EMPTY_SKIP"
    ";DEFAULT_OFF=GGML_VEC_SIGMOID";

// INF-70 SYNC-15 build marker: both new levers default OFF (GGML_TINY_SOLO_ROWS=1 is the
// champion's batch-1-only predicate; GGML_QSPLIT_MIN=0 disables the split entirely).
// INF-70 CHAMPION-3 build marker: GGML_QSPLIT is now default ON, with GGML_QSPLIT_MIN
// defaulting to INT64_MAX so only the multi-row branch is live (see iqk_dispatch.cpp).
// GGML_TINY_SOLO_ROWS stays at 1 -- the code is kept, inert, at the champion's behaviour.
__attribute__((used)) static const char ggml_inf70_champion3_marker[] =
    "INF70_CHAMPION3_CPU_DEFAULT_ON=GGML_QSPLIT(multi-row-only,GGML_QSPLIT_MIN=INT64_MAX)"
    ";DEFAULT_INERT=GGML_TINY_SOLO_ROWS=1,GGML_TINY_SOLO_ROWS_MAX";

// OPT-227 (GGML_CPU_TINY_SOLO_VERIFY=1, default OFF, ignored under use_ref): widen the tiny_solo row bound from
// 5 to 8 rows and the multi-row element cap to 8192, so speculative-verify (m=2..8) tiny elementwise/norm nodes
// run on thread 0 without a team barrier. Same op whitelist; per-row arithmetic unchanged -> bit-identical.
static _Atomic int ggml_cpu_tiny_solo_verify_cached = -1;
static inline bool ggml_cpu_tiny_solo_verify_enabled(void) {
    int v = atomic_load_explicit(&ggml_cpu_tiny_solo_verify_cached, memory_order_relaxed);
    if (v < 0) {
        const char * s = getenv("GGML_CPU_TINY_SOLO_VERIFY");
        v = (s == NULL || strcmp(s, "0") != 0) ? 1 : 0;
        atomic_store_explicit(&ggml_cpu_tiny_solo_verify_cached, v, memory_order_relaxed);
    }
    return v != 0;
}

static bool ggml_cpu_node_is_solo_impl(const struct ggml_tensor * node, bool use_ref) {
    const bool verify = !use_ref && ggml_cpu_tiny_solo_verify_enabled();
    const int64_t max_rows = verify ? 8 : 5;
    const int64_t rows_max = verify && ggml_cpu_tiny_solo_rows_max < 8192 ? 8192 : ggml_cpu_tiny_solo_rows_max;
    // a node with no elements writes nothing: no publication, no barrier needed
    if (ggml_nelements(node) == 0) {
        return true;
    }
    if ((node->flags & GGML_CPU_TFLAG_HC_ANCHOR) != 0) {
        return false;
    }

    // Wave 24B (GGML_CPU_SOLO_EXT, default ON, =0 kill-switch): allow already-single-task or
    // bit-exact tiny barrier-free ops (ARGSORT nr==1, MOE_TOPK_NORM nr==1, SET_ROWS <=16KB,
    // GET_ROWS <=16KB, MEAN_D1, REPEAT) to coalesce into tiny_solo runs without breaking barrier elision.
    static _Atomic int solo_ext_cached = -1;
    int solo_ext = atomic_load_explicit(&solo_ext_cached, memory_order_relaxed);
    if (solo_ext < 0) {
        const char * s = getenv("GGML_CPU_SOLO_EXT");
        solo_ext = (s == NULL || atoi(s) != 0) ? 1 : 0;
        atomic_store_explicit(&solo_ext_cached, solo_ext, memory_order_relaxed);
    }
    if (solo_ext) {
        if (node->op == GGML_OP_SOFT_MAX && node->src[0] &&
            node->src[1] == NULL && node->src[2] == NULL &&
            node->src[0]->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
            ggml_nrows(node->src[0]) == 1 && node->src[0]->ne[0] <= 1024) {
            return true;
        }
        if (node->op == GGML_OP_ARGSORT && node->src[0] &&
            node->src[0]->type == GGML_TYPE_F32 && node->type == GGML_TYPE_I32 &&
            ggml_nrows(node->src[0]) == 1 && node->src[0]->ne[0] <= 1024) {
            return true;
        }
        if (node->op == GGML_OP_MOE_TOPK_NORM && node->src[0] &&
            node->src[0]->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
            node->src[0]->ne[1] == 1 && ggml_nelements(node) <= 1024) {
            return true;
        }
        if (node->op == GGML_OP_SET_ROWS && node->src[0] && node->src[1] &&
            ggml_nbytes(node->src[0]) <= 16384) {
            return true;
        }
        if (node->op == GGML_OP_GET_ROWS && node->src[0] && node->src[1] &&
            node->type == GGML_TYPE_F32 && ggml_nbytes(node) <= 16384) {
            return true;
        }
    }

    if (node->type != GGML_TYPE_F32) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (node->src[i] && node->src[i]->type != GGML_TYPE_F32) {
            return false;
        }
    }

    // Serializing up to five rows preserves each element's arithmetic and each row's reduction order
    // (consolidation C: 51c375478 widened the champion's three-row bound to five; SUM_ROWS small-case rule kept).
    // Check both tensors: binary/unary/scale/dup/glu partition src[0], while fill partitions dst.
    const bool small_sum_rows = node->op == GGML_OP_SUM_ROWS && node->src[0] &&
        ggml_nelements(node) <= 4096 && ggml_nelements(node->src[0]) <= 4096;
    const bool small_hc_comb = node->op == GGML_OP_DSV4_HC_COMB &&
        ggml_nelements(node) <= 1024;
    if (!small_sum_rows && !small_hc_comb && ggml_nrows(node) > max_rows) {
        return false;
    }
    if (!small_sum_rows && !small_hc_comb && node->src[0] && ggml_nrows(node->src[0]) > max_rows) {
        return false;
    }
    if (ggml_nelements(node) > (verify && ggml_nrows(node) > 1 && ggml_cpu_tiny_solo_max < 8192 ? 8192 : ggml_cpu_tiny_solo_max)) {
        return false;
    }
    if (!small_hc_comb && ggml_nrows(node) > 1 && ggml_nelements(node) > rows_max) {
        return false;
    }

    switch (node->op) {
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_SCALE:
        case GGML_OP_CLAMP:
        case GGML_OP_FILL:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_SUM_ROWS:   // kernel is already ith==0 only
        case GGML_OP_DSV4_HC_COMB:
        case GGML_OP_UNARY:
        case GGML_OP_GLU:
            return true;
        case GGML_OP_MEAN_D1:
        case GGML_OP_REPEAT:
            return solo_ext != 0;
        case GGML_OP_CONCAT:
            return node->src[1] && ggml_nrows(node->src[1]) <= max_rows;
        case GGML_OP_CPY:
        case GGML_OP_CONT:
        case GGML_OP_DUP:
            return ggml_is_contiguous(node) && node->src[0] && ggml_is_contiguous(node->src[0]);
        default:
            return false;
    }
}

#define ggml_cpu_node_is_solo(node) ggml_cpu_node_is_solo_impl((node), params->use_ref)

// ---------------------------------------------------------------------------------------------
// AK-CPU-CONV-STATE-FWD (GGML_CONV_STATE_FWD, default ON, =0 disables). The recurrent conv path is
//   R = GET_ROWS(conv_states_all, s_copy) -> T = RESHAPE(R) [d_conv-1, ch, n_seqs] ->
//   C = CONCAT(T, transpose(x), dim 0) -> SSM_CONV ... ; CPY(view(C, last d_conv-1), cache row)
// R is a pure copy of whole cache rows that only C reads. With the knob on, R is skipped (no compute,
// no barrier) and C reads each sequence's rows straight from the cache row named by the index.
// The values C copies are the same bytes -> bit-identical. Guards: R and T are sole-consumer, the
// index is in range, and no compute node between R and C writes into any indexed cache row (the
// conv-state CPY write-back depends on C, so it always runs after C has read the rows).
// ---------------------------------------------------------------------------------------------
static bool ggml_cpu_conv_state_fwd = true;        // default ON; set once in ggml_cpu_init()
static atomic_llong ggml_cpu_conv_fwd_total = 0;   // forwarded CONCAT nodes, process lifetime

static inline bool ggml_cpu_node_conv_skipped(const struct ggml_tensor * t) {
    return (t->flags & (GGML_CPU_TFLAG_CONV_SKIP | GGML_CPU_TFLAG_HC_SKIP)) != 0;
}

static int ggml_cpu_graph_find_back(const struct ggml_cgraph * g, int from, const struct ggml_tensor * t, int window) {
    for (int j = from; j >= 0 && j >= from - window; j--) {
        if (g->nodes[j] == t) {
            return j;
        }
    }
    return -1;
}

// OPT-243 (GGML_CPU_GRAPH_SETUP_FUSE=1, default OFF): one pre-pass over g->nodes collects, in graph order,
// the indices of the only ops each serial setup pass can act on (CONCAT, GATED_DELTA_NET, SSM_SCAN,
// FLASH_ATTN_EXT) plus MEAN_D1 presence (the HC planner's precondition). Each setup then visits just its
// list (same order, same per-node body) and hc_fuse_setup is skipped when no MEAN_D1 exists (its planner
// returns no anchors then, so *plan_slot stays NULL either way). Rebuilt every compute: no cached state.
// A list that overflows its cap falls back to the full scan (list == NULL).
#define GGML_CPU_SETUP_SCAN_CAP 1024
struct ggml_cpu_setup_scan {
    int  n_concat, n_gdn, n_ssm, n_fa;
    bool has_mean_d1;
    int  concat[GGML_CPU_SETUP_SCAN_CAP];
    int  gdn   [GGML_CPU_SETUP_SCAN_CAP];
    int  ssm   [GGML_CPU_SETUP_SCAN_CAP];
    int  fa    [GGML_CPU_SETUP_SCAN_CAP];
};

static int ggml_cpu_graph_setup_fuse_enabled(void) {
    static atomic_int cached = -1;
    int v = atomic_load_explicit(&cached, memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_GRAPH_SETUP_FUSE");
        v = (e == NULL || strcmp(e, "0") != 0) ? 1 : 0;
        atomic_store_explicit(&cached, v, memory_order_relaxed);
    }
    return v;
}

static void ggml_cpu_setup_scan_build(struct ggml_cpu_setup_scan * sc, const struct ggml_cgraph * g) {
    int nc = 0, ng = 0, ns = 0, nf = 0;
    bool md = false;
    for (int i = 0; i < g->n_nodes; i++) {
        switch (g->nodes[i]->op) {
            case GGML_OP_CONCAT:          if (nc < GGML_CPU_SETUP_SCAN_CAP) { sc->concat[nc] = i; } nc++; break;
            case GGML_OP_GATED_DELTA_NET: if (ng < GGML_CPU_SETUP_SCAN_CAP) { sc->gdn[ng]    = i; } ng++; break;
            case GGML_OP_SSM_SCAN:        if (ns < GGML_CPU_SETUP_SCAN_CAP) { sc->ssm[ns]    = i; } ns++; break;
            case GGML_OP_FLASH_ATTN_EXT:  if (nf < GGML_CPU_SETUP_SCAN_CAP) { sc->fa[nf]     = i; } nf++; break;
            case GGML_OP_MEAN_D1:         md = true; break;
            default: break;
        }
    }
    sc->n_concat = nc; sc->n_gdn = ng; sc->n_ssm = ns; sc->n_fa = nf;
    sc->has_mean_d1 = md;
}

// loop helpers: ix == NULL -> full scan (original behaviour); else visit listed node indices in order
#define GGML_CPU_SETUP_N(ix, n_ix, g)    ((ix) ? (n_ix) : (g)->n_nodes)
#define GGML_CPU_SETUP_I(ix, k)          ((ix) ? (ix)[k] : (k))
#define GGML_CPU_SETUP_LIST(sc, arr, n)  ((sc) && (sc)->n <= GGML_CPU_SETUP_SCAN_CAP ? (sc)->arr : NULL)

static void ggml_cpu_conv_fwd_setup(struct ggml_threadpool * tp, struct ggml_cgraph * g, const int * sidx, int n_sidx) {
    tp->n_conv_fwd = 0;
    if (!ggml_cpu_conv_state_fwd) {
        return;
    }
    for (int k_ = 0; k_ < GGML_CPU_SETUP_N(sidx, n_sidx, g) && tp->n_conv_fwd < GGML_CONV_FWD_MAX; k_++) {
        const int i = GGML_CPU_SETUP_I(sidx, k_);
        struct ggml_tensor * C = g->nodes[i];
        if (C->op != GGML_OP_CONCAT || (C->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_get_op_params_i32(C, 0) != 0 ||
            C->type != GGML_TYPE_F32 || C->src[0] == NULL || C->src[1] == NULL || C->src[1]->type != GGML_TYPE_F32) {
            continue;
        }
        struct ggml_tensor * T = C->src[0];
        if (T->type != GGML_TYPE_F32 || T->view_src == NULL || T->view_offs != 0 || !ggml_is_contiguous(T) ||
            (T->op != GGML_OP_RESHAPE && T->op != GGML_OP_VIEW) || T->ne[3] != 1 || (T->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            continue;
        }
        struct ggml_tensor * R = T->view_src;
        if (R->op != GGML_OP_GET_ROWS || R->type != GGML_TYPE_F32 || !ggml_is_contiguous(R) || R->view_src != NULL ||
            (R->flags & GGML_TENSOR_FLAG_OUTPUT) || (R->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            R->ne[2] != 1 || R->ne[3] != 1 || T->ne[2] != R->ne[1] || T->ne[0] * T->ne[1] != R->ne[0] ||
            T->nb[2] != R->nb[1]) {
            continue;
        }
        const struct ggml_tensor * rs = R->src[0];
        const struct ggml_tensor * ri = R->src[1];
        const int64_t ns = R->ne[1];
        if (rs == NULL || ri == NULL || rs->type != GGML_TYPE_F32 || rs->nb[0] != sizeof(float) ||
            rs->ne[0] != R->ne[0] || rs->ne[2] != 1 || rs->ne[3] != 1 || ri->type != GGML_TYPE_I32 || ri->ne[0] != ns ||
            ri->ne[1] != 1 || !ggml_is_contiguous(ri) || rs->data == NULL || ri->data == NULL) {
            continue;
        }
        const int tpos = ggml_cpu_graph_find_back(g, i - 1, T, 4096);
        const int rpos = tpos >= 0 ? ggml_cpu_graph_find_back(g, tpos - 1, R, 4096) : -1;
        if (tpos < 0 || rpos < 0 || ggml_node_get_use_count(g, rpos) != 1 || ggml_node_get_use_count(g, tpos) != 1) {
            continue;
        }
        // run-time: index in range; no compute node in (R, C) writes an indexed cache row
        const int32_t * idx = (const int32_t *) ri->data;
        bool ok = true;
        for (int64_t s = 0; s < ns && ok; s++) {
            ok = idx[s] >= 0 && idx[s] < rs->ne[1];
        }
        for (int j = rpos + 1; ok && j < i; j++) {
            const struct ggml_tensor * m = g->nodes[j];
            if (ggml_op_is_empty(m->op) || (m->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || m->data == NULL ||
                ggml_nelements(m) == 0) {
                continue;
            }
            const char * lo = (const char *) m->data;
            const char * hi = lo + ggml_nbytes(m);
            for (int64_t s = 0; s < ns && ok; s++) {
                const char * row = (const char *) rs->data + (size_t) idx[s] * rs->nb[1];
                ok = !(lo < row + rs->nb[1] && row < hi);
            }
        }
        if (!ok) {
            continue;
        }
        tp->conv_fwd[tp->n_conv_fwd].concat = C;
        tp->conv_fwd[tp->n_conv_fwd].R      = R;
        tp->n_conv_fwd++;
        R->flags |= GGML_CPU_TFLAG_CONV_SKIP;
        C->flags |= GGML_CPU_TFLAG_CONV_FWD;
    }
    if (tp->n_conv_fwd > 0) {
        const long long n0 = atomic_fetch_add_explicit(&ggml_cpu_conv_fwd_total, tp->n_conv_fwd, memory_order_relaxed);
        for (long long n = n0 + 1; n <= n0 + tp->n_conv_fwd; n++) {
            ggml_cpu_lever_witness("conv-state-fwd", "GGML_CONV_STATE_FWD_QUIET", n);
        }
    }
}

static void ggml_cpu_conv_fwd_teardown(struct ggml_threadpool * tp) {
    for (int k = 0; k < tp->n_conv_fwd; k++) {
        tp->conv_fwd[k].R->flags      &= ~GGML_CPU_TFLAG_CONV_SKIP;
        tp->conv_fwd[k].concat->flags &= ~GGML_CPU_TFLAG_CONV_FWD;
    }
    tp->n_conv_fwd = 0;
}

extern int ggml_cpu_fa_sparse_topk_enabled_c(void);
extern int ggml_cpu_fa_sp_prefill_enabled_c(void);
extern int ggml_cpu_fa_sparse_topk_kv_types_ok_c(enum ggml_type k_type, enum ggml_type v_type);

// [Wave28C] GGML_CPU_QSA_MASK_ELIDE_PREFILL (default 1; =0 restores the rows<=64 cap). Safe because ops.cpp
// re-materialises the exact elided mask if sparse FA ever declines to the dense path (see ops.cpp Wave28C).
static int ggml_cpu_qsa_mask_elide_prefill_enabled(void) {
    static int v = -1;
    if (v < 0) {
        const char * e = getenv("GGML_CPU_QSA_MASK_ELIDE_PREFILL");
        v = (e == NULL || *e == '\0') ? 1 : (atoi(e) != 0 ? 1 : 0);
    }
    return v;
}

static struct ggml_tensor * ggml_cpu_strip_views(struct ggml_tensor * t) {
    while (t != NULL && (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE)) {
        t = t->src[0];
    }
    return t;
}

// Wave10: When FA_SPARSE_TOPK handles a QSA FLASH_ATTN_EXT node (reading src[5]=top_k and src[6]=base_mask
// directly), the 4-op O(n_kv) dense mask build chain FILL(-inf) -> SET_ROWS(FILL(0), top_k) -> ADD(base_mask)
// feeding src[3] is completely dead. Elide those 4 nodes (48 ops + 48 barriers/tok on Q38FN) safely.
static void ggml_cpu_qsa_mask_elide_setup(struct ggml_threadpool * tp, struct ggml_cgraph * g, const struct ggml_cplan * cplan,
                                          const int * sidx, int n_sidx) {
    tp->n_qsa_skip = 0;
    if (!cplan || cplan->use_ref || !ggml_cpu_fa_sparse_topk_enabled_c()) {
        return;
    }
    for (int k_ = 0; k_ < GGML_CPU_SETUP_N(sidx, n_sidx, g); k_++) {
        const int i = GGML_CPU_SETUP_I(sidx, k_);
        const struct ggml_tensor * fa = g->nodes[i];
        if (fa->op != GGML_OP_FLASH_ATTN_EXT) continue;
        const struct ggml_tensor * q    = fa->src[0];
        const struct ggml_tensor * k    = fa->src[1];
        const struct ggml_tensor * v    = fa->src[2];
        struct ggml_tensor * add_n      = fa->src[3];
        const struct ggml_tensor * tk   = fa->src[5];
        const struct ggml_tensor * bm   = fa->src[6];
        if (!q || !k || !v || !add_n || !tk || !bm) continue;
        if (q->type != GGML_TYPE_F32 || fa->type != GGML_TYPE_F32 || !ggml_is_contiguous(fa)) continue;
        if (bm->type != GGML_TYPE_F16 || bm->nb[0] != sizeof(ggml_fp16_t)) continue;
        if (tk->type != GGML_TYPE_I32 || tk->nb[0] != sizeof(int32_t)) continue;
        // K and V types may differ (e.g. q8_0/q4_0): same predicate as the sparse path itself
        if (!ggml_cpu_fa_sparse_topk_kv_types_ok_c(k->type, v->type) || k->ne[0] != v->ne[0]) continue;
        if (k->type != v->type) {
            if (!ggml_lever_enabled(GGML_LEVER_C5_QSA_ELIDE_ASYM)) continue;
            ggml_lever_record_fire(GGML_LEVER_C5_QSA_ELIDE_ASYM, 0);
        }
        const int64_t rows = q->ne[1] * q->ne[3];
        const int rows_cap_lifted = ggml_cpu_fa_sp_prefill_enabled_c() && ggml_cpu_qsa_mask_elide_prefill_enabled();
        // [Wave28C] mirror ops.cpp static declines so elision only happens where sparse FA will engage
        if (tk->ne[1] != q->ne[1] || tk->ne[2] != q->ne[3] || k->ne[2] <= 0 || k->ne[3] <= 0 ||
            q->ne[2] % k->ne[2] != 0 || q->ne[2] % v->ne[2] != 0 || q->ne[3] % k->ne[3] != 0 || q->ne[3] % v->ne[3] != 0) continue;
        if (rows < 1 || (rows > 64 && !rows_cap_lifted) || tk->ne[0] <= 0 || tk->ne[0] >= k->ne[1] || tk->ne[0] > 16384) continue;
        float max_bias = 0.0f, logit_softcap = 0.0f;
        memcpy(&max_bias,      (const float *) fa->op_params + 1, sizeof(float));
        memcpy(&logit_softcap, (const float *) fa->op_params + 2, sizeof(float));
        if (max_bias != 0.0f || logit_softcap != 0.0f) continue;

        // Match exact QSA mask build chain: add_n = ADD(view(SET_ROWS(view(FILL(-inf)), FILL(0), tk)), bm)
        if (add_n->op != GGML_OP_ADD || (add_n->flags & GGML_TENSOR_FLAG_OUTPUT)) continue;
        const int add_pos = ggml_cpu_graph_find_back(g, i - 1, add_n, 64);
        if (add_pos < 0 || ggml_node_get_use_count(g, add_pos) != 1) continue;
        struct ggml_tensor * other = (add_n->src[0] == bm) ? add_n->src[1] : (add_n->src[1] == bm ? add_n->src[0] : NULL);
        if (!other) continue;
        struct ggml_tensor * sr = ggml_cpu_strip_views(other);
        if (!sr || sr->op != GGML_OP_SET_ROWS || (sr->flags & GGML_TENSOR_FLAG_OUTPUT)) continue;
        // ggml_set_rows(ctx, dst=kq_mask_all, src=zeros, idxs=top_k_3d): src[0]=zeros, src[1]=top_k_3d, src[2]=kq_mask_all
        if (sr->src[1] != tk) continue;
        struct ggml_tensor * zeros    = sr->src[0];
        struct ggml_tensor * fill_inf = ggml_cpu_strip_views(sr->src[2]);
        if (!zeros || zeros->op != GGML_OP_FILL || (zeros->flags & GGML_TENSOR_FLAG_OUTPUT)) continue;
        if (!fill_inf || fill_inf->op != GGML_OP_FILL || (fill_inf->flags & GGML_TENSOR_FLAG_OUTPUT)) continue;

        const int sr_pos = ggml_cpu_graph_find_back(g, add_pos - 1, sr, 64);
        const int z_pos  = sr_pos >= 0 ? ggml_cpu_graph_find_back(g, sr_pos - 1, zeros, 64) : -1;
        const int f_pos  = sr_pos >= 0 ? ggml_cpu_graph_find_back(g, sr_pos - 1, fill_inf, 64) : -1;
        if (sr_pos < 0 || z_pos < 0 || f_pos < 0) continue;
        if (ggml_node_get_use_count(g, sr_pos) != 1 || ggml_node_get_use_count(g, z_pos) != 1 ||
            ggml_node_get_use_count(g, f_pos)  != 1) continue;
        if (tp->n_qsa_skip + 4 > 256) break;

        struct ggml_tensor * dead[4] = { fill_inf, zeros, sr, add_n };
        for (int j = 0; j < 4; j++) {
            dead[j]->flags |= GGML_CPU_TFLAG_CONV_SKIP;
            tp->qsa_skip[tp->n_qsa_skip++] = dead[j];
        }
    }
}

static void ggml_cpu_qsa_mask_elide_teardown(struct ggml_threadpool * tp) {
    for (int k = 0; k < tp->n_qsa_skip; k++) {
        tp->qsa_skip[k]->flags &= ~GGML_CPU_TFLAG_CONV_SKIP;
    }
    tp->n_qsa_skip = 0;
}

bool ggml_cpu_conv_fwd_lookup(const struct ggml_compute_params * params, const struct ggml_tensor * concat,
                              const struct ggml_tensor ** R) {
    const struct ggml_threadpool * tp = params->threadpool;
    if (tp == NULL || (concat->flags & GGML_CPU_TFLAG_CONV_FWD) == 0) {
        return false;
    }
    for (int k = 0; k < tp->n_conv_fwd; k++) {
        if (tp->conv_fwd[k].concat == concat) {
            *R = tp->conv_fwd[k].R;
            return true;
        }
    }
    return false;
}

long long ggml_cpu_conv_state_fwd_count(void) {
    return atomic_load_explicit(&ggml_cpu_conv_fwd_total, memory_order_relaxed);
}

// Wave 20A (GGML_CPU_GDN_STATE_FWD, default ON, =0 disables):
//   1) Forward GDN input state read straight from ssm_states_all (eliding GET_ROWS, -216 MiB/tok & -36 bar/tok)
//   2) On K==1 (!keep, !replay, !src_snap), write GDN output state directly to ssm_states_all (eliding CPY, -216 MiB/tok & -36 bar/tok)
static void ggml_cpu_gdn_fwd_setup(struct ggml_threadpool * tp, struct ggml_cgraph * g, const struct ggml_cplan * cplan,
                                   const int * sidx, int n_sidx) {
    tp->n_gdn_fwd = 0;
    static int gdn_state_fwd_cached = -1;
    if (gdn_state_fwd_cached < 0) {
        const char * env = getenv("GGML_CPU_GDN_STATE_FWD");
        gdn_state_fwd_cached = (!env || atoi(env) != 0) ? 1 : 0;
    }
    if (!gdn_state_fwd_cached || (cplan && cplan->use_ref)) {
        return;
    }
    for (int k_ = 0; k_ < GGML_CPU_SETUP_N(sidx, n_sidx, g) && tp->n_gdn_fwd < 128; k_++) {
        const int i = GGML_CPU_SETUP_I(sidx, k_);
        struct ggml_tensor * G = g->nodes[i];
        if (G->op != GGML_OP_GATED_DELTA_NET || (G->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            G->type != GGML_TYPE_F32 || G->src[0] == NULL || G->src[2] == NULL || G->src[5] == NULL) {
            continue;
        }
        if (G->extra != NULL) {
            ggml_gdn_kvbuffer_hook_t hook = ggml_gated_delta_net_kvbuffer_hook(G);
            if (hook && hook(-1, G, G->extra)) {
                continue;
            }
        }
        const struct ggml_tensor * T = G->src[5];
        if (T->type != GGML_TYPE_F32 || !ggml_is_contiguous(T)) {
            continue;
        }
        const int64_t S_v      = T->ne[0];
        const int64_t H        = T->ne[2];
        const int64_t n_seqs   = T->ne[3];
        const int64_t n_tokens = G->src[2]->ne[2];
        const int64_t state_per_seq = S_v * S_v * H;

        // 1) Check input GET_ROWS -> RESHAPE -> GDN.src[5] forwarding
        struct ggml_tensor * R_in = NULL;
        if (T->view_src != NULL && T->view_offs == 0 &&
            (T->op == GGML_OP_RESHAPE || T->op == GGML_OP_VIEW) &&
            (T->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
            struct ggml_tensor * R = T->view_src;
            if (R->op == GGML_OP_GET_ROWS && R->type == GGML_TYPE_F32 && ggml_is_contiguous(R) &&
                R->view_src == NULL && (R->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                (R->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && (R->flags & GGML_CPU_TFLAG_CONV_SKIP) == 0 &&
                R->ne[2] == 1 && R->ne[3] == 1 && R->ne[1] == n_seqs && R->ne[0] == state_per_seq &&
                T->nb[3] == R->nb[1]) {
                const struct ggml_tensor * rs = R->src[0];
                const struct ggml_tensor * ri = R->src[1];
                if (rs != NULL && ri != NULL && rs->type == GGML_TYPE_F32 && rs->nb[0] == sizeof(float) &&
                    rs->ne[0] == state_per_seq && rs->ne[2] == 1 && rs->ne[3] == 1 &&
                    ri->type == GGML_TYPE_I32 && ri->ne[0] == n_seqs && ri->ne[1] == 1 &&
                    ggml_is_contiguous(ri) && rs->data != NULL && ri->data != NULL) {
                    const int tpos = ggml_cpu_graph_find_back(g, i - 1, T, 4096);
                    const int rpos = tpos >= 0 ? ggml_cpu_graph_find_back(g, tpos - 1, R, 4096) : -1;
                    if (tpos >= 0 && rpos >= 0 &&
                        ggml_node_get_use_count(g, rpos) == 1 &&
                        ggml_node_get_use_count(g, tpos) == 1) {
                        const int32_t * idx = (const int32_t *) ri->data;
                        bool ok = true;
                        for (int64_t s = 0; s < n_seqs && ok; s++) {
                            ok = idx[s] >= 0 && idx[s] < rs->ne[1];
                            for (int64_t p = 0; p < s && ok; p++) {
                                if (idx[p] == idx[s]) {
                                    ok = false;
                                }
                            }
                        }
                        for (int j = rpos + 1; ok && j < i; j++) {
                            const struct ggml_tensor * m = g->nodes[j];
                            if (ggml_op_is_empty(m->op) || (m->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                                m->data == NULL || ggml_nelements(m) == 0) {
                                continue;
                            }
                            const char * lo = (const char *) m->data;
                            const char * hi = lo + ggml_nbytes(m);
                            for (int64_t s = 0; s < n_seqs && ok; s++) {
                                const char * row = (const char *) rs->data + (size_t) idx[s] * rs->nb[1];
                                ok = !(lo < row + rs->nb[1] && row < hi);
                            }
                        }
                        if (ok) {
                            R_in = R;
                        }
                    }
                }
            }
        }

        // 2) Check K==1 direct output write-back forwarding (elide VIEW(new_state) -> CPY(dst_view))
        struct ggml_tensor * C_out = NULL;
        const struct ggml_tensor * dst_out = NULL;
        const int32_t K         = ggml_get_op_params_i32(G, 0);
        const int32_t replay_np = ggml_get_op_params_i32(G, 1);
        const int32_t snap_flag = ggml_get_op_params_i32(G, 3);
        const int64_t attn_score_elems = S_v * H * n_tokens * n_seqs;
        const size_t  state_offs_bytes = (size_t) attn_score_elems * sizeof(float);
        const size_t  row_bytes        = (size_t) state_per_seq * sizeof(float);
        if (K == 1 && replay_np == 0 && snap_flag == 0 && G->src[6] == NULL &&
            (G->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            ggml_node_get_use_count(g, i) == 2) {
            const int j_end = (i + 16 < g->n_nodes) ? (i + 16) : g->n_nodes;
            for (int j = i + 1; j < j_end; j++) {
                struct ggml_tensor * C = g->nodes[j];
                if (C->op != GGML_OP_CPY || (C->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                    (C->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || (C->flags & GGML_CPU_TFLAG_CONV_SKIP) != 0 ||
                    ggml_node_get_use_count(g, j) != 0) {
                    continue;
                }
                const struct ggml_tensor * V = C->src[0];
                const struct ggml_tensor * D = C->src[1];
                if (V == NULL || D == NULL || V->op != GGML_OP_VIEW || V->view_src != G ||
                    V->type != GGML_TYPE_F32 || !ggml_is_contiguous(V) ||
                    V->view_offs != state_offs_bytes || ggml_nelements(V) != state_per_seq * n_seqs ||
                    (V->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                    D->type != GGML_TYPE_F32 || D->nb[0] != sizeof(float) ||
                    D->ne[0] != state_per_seq || D->ne[1] != n_seqs || D->ne[2] != 1 || D->ne[3] != 1 ||
                    D->data == NULL || D->nb[1] < row_bytes) {
                    continue;
                }
                const int vpos = ggml_cpu_graph_find_back(g, j - 1, V, 16);
                if (vpos <= i || ggml_node_get_use_count(g, vpos) != 1) {
                    continue;
                }
                // Ensure the only other consumer of G is a view strictly inside [0, state_offs_bytes)
                bool other_ok = false;
                for (int u = i + 1; u < g->n_nodes; u++) {
                    if (u == vpos) {
                        continue;
                    }
                    const struct ggml_tensor * un = g->nodes[u];
                    bool uses_g = (un->view_src == G);
                    for (int si = 0; si < GGML_MAX_SRC && !uses_g; si++) {
                        if (un->src[si] == G) {
                            uses_g = true;
                        }
                    }
                    if (uses_g) {
                        other_ok = (un->op == GGML_OP_VIEW && un->view_src == G &&
                                    un->view_offs == 0 && ggml_nbytes(un) <= state_offs_bytes);
                        break;
                    }
                }
                if (!other_ok) {
                    continue;
                }
                // Ensure no compute node in (i, j) accesses D
                bool clean = true;
                for (int k = i + 1; k < j && clean; k++) {
                    const struct ggml_tensor * m = g->nodes[k];
                    if (ggml_op_is_empty(m->op) || (m->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || m->data == NULL) {
                        continue;
                    }
                    const char * lo = (const char *) m->data;
                    const char * hi = lo + ggml_nbytes(m);
                    for (int64_t s = 0; s < n_seqs && clean; s++) {
                        const char * drow = (const char *) D->data + (size_t) s * D->nb[1];
                        if (lo < drow + row_bytes && drow < hi) {
                            clean = false;
                        }
                    }
                    for (int si = 0; si < GGML_MAX_SRC && clean; si++) {
                        const struct ggml_tensor * ms = m->src[si];
                        if (ms == NULL || ms->data == NULL) {
                            continue;
                        }
                        const char * slo = (const char *) ms->data;
                        const char * shi = slo + ggml_nbytes(ms);
                        for (int64_t s = 0; s < n_seqs && clean; s++) {
                            const char * drow = (const char *) D->data + (size_t) s * D->nb[1];
                            if (slo < drow + row_bytes && drow < shi) {
                                clean = false;
                            }
                        }
                    }
                }
                // Check D rows do not overlap different sequences' input rows (same-seq exact match is in-place safe)
                if (clean) {
                    for (int64_t s1 = 0; s1 < n_seqs && clean; s1++) {
                        const char * d1 = (const char *) D->data + (size_t) s1 * D->nb[1];
                        for (int64_t s2 = 0; s2 < n_seqs && clean; s2++) {
                            const char * i2 = R_in != NULL
                                ? (const char *) R_in->src[0]->data + (size_t) ((const int32_t *) R_in->src[1]->data)[s2] * R_in->src[0]->nb[1]
                                : (const char *) T->data + (size_t) s2 * T->nb[3];
                            if (s1 == s2) {
                                if (d1 != i2 && (d1 < i2 + row_bytes && i2 < d1 + row_bytes)) {
                                    clean = false;
                                }
                            } else {
                                if (d1 < i2 + row_bytes && i2 < d1 + row_bytes) {
                                    clean = false;
                                }
                            }
                        }
                    }
                }
                if (clean) {
                    C_out = C;
                    dst_out = D;
                    break;
                }
            }
        }

        if (R_in != NULL || C_out != NULL) {
            const int idx = tp->n_gdn_fwd++;
            tp->gdn_fwd[idx].gdn     = G;
            tp->gdn_fwd[idx].R_in    = R_in;
            tp->gdn_fwd[idx].C_out   = C_out;
            tp->gdn_fwd[idx].dst_out = dst_out;
            G->flags |= GGML_CPU_TFLAG_GDN_FWD;
            if (R_in  != NULL) R_in->flags  |= GGML_CPU_TFLAG_CONV_SKIP;
            if (C_out != NULL) C_out->flags |= GGML_CPU_TFLAG_CONV_SKIP;
        }
    }
}

static void ggml_cpu_gdn_fwd_teardown(struct ggml_threadpool * tp) {
    for (int k = 0; k < tp->n_gdn_fwd; k++) {
        tp->gdn_fwd[k].gdn->flags &= ~GGML_CPU_TFLAG_GDN_FWD;
        if (tp->gdn_fwd[k].R_in  != NULL) tp->gdn_fwd[k].R_in->flags  &= ~GGML_CPU_TFLAG_CONV_SKIP;
        if (tp->gdn_fwd[k].C_out != NULL) tp->gdn_fwd[k].C_out->flags &= ~GGML_CPU_TFLAG_CONV_SKIP;
    }
    tp->n_gdn_fwd = 0;
}

bool ggml_cpu_gdn_fwd_lookup(const struct ggml_compute_params * params, const struct ggml_tensor * gdn,
                             const struct ggml_tensor ** R_in, const struct ggml_tensor ** dst_out) {
    const struct ggml_threadpool * tp = params->threadpool;
    if (tp == NULL || (gdn->flags & GGML_CPU_TFLAG_GDN_FWD) == 0) {
        return false;
    }
    for (int k = 0; k < tp->n_gdn_fwd; k++) {
        if (tp->gdn_fwd[k].gdn == gdn) {
            *R_in    = tp->gdn_fwd[k].R_in;
            *dst_out = tp->gdn_fwd[k].dst_out;
            return true;
        }
    }
    return false;
}

// OPT-131 (GGML_CPU_MAMBA2_STATE_FWD=1, default OFF): forward the SSM_SCAN output state(s) straight into the
// recurrent state cache. mamba-base.cpp emits SSM_SCAN -> VIEW(y_ssm, state region) -> CPY(view, ssm_states_all
// rows {kv_head + s + k*mem_size}); with the knob on, SSM_SCAN writes slot k of seq s directly to the CPY
// destination row and the CPY is skipped (no full-state DRAM round trip, one fewer barrier per layer).
// Same floats are written -> bit-identical. Guards: exact F32 shapes; the state view is the sole consumer of
// the state region; destination rows do not overlap each other, another sequence's source row (same-seq slot 0
// may be exactly in place), any other SSM_SCAN input/output, or any byte touched by a compute node scheduled
// between SSM_SCAN and the CPY (GET_ROWS is checked per indexed row).
static inline bool ggml_cpu_ssm_fwd_ovl(const char * a, size_t na, const char * b, size_t nb) {
    return na != 0 && nb != 0 && a < b + nb && b < a + na;
}

// true if [lo, lo+n) overlaps any destination row
static bool ggml_cpu_ssm_fwd_hits(const struct ggml_tensor * D, int64_t ns, int64_t nw, size_t row_bytes,
                                  const char * lo, size_t n) {
    for (int64_t k = 0; k < nw; k++) {
        for (int64_t s = 0; s < ns; s++) {
            const char * r = (const char *) D->data + (size_t) s * D->nb[1] + (size_t) k * D->nb[2];
            if (ggml_cpu_ssm_fwd_ovl(r, row_bytes, lo, n)) {
                return true;
            }
        }
    }
    return false;
}

// true if t's contents may be produced/overwritten by graph nodes [0, upto): setup-time reads of t->data
// (ids / GET_ROWS indices) would then see stale values -> caller must be conservative
static bool ggml_cpu_ssm_fwd_dynamic(const struct ggml_threadpool * tp, const struct ggml_cgraph * g, int upto, const struct ggml_tensor * t) {
    const struct ggml_tensor * b = t->view_src ? t->view_src : t;
    if (t->op != GGML_OP_NONE || b->op != GGML_OP_NONE) {
        return true;
    }
    for (int k = 0; k < upto && k < g->n_nodes; k++) {
        const struct ggml_tensor * m = g->nodes[k];
        if (m == t || m == b || (m->view_src != NULL && m->view_src == b)) {
            return true;
        }
        if (m->data != NULL && !ggml_op_is_empty(m->op) &&
            ggml_cpu_ssm_fwd_ovl((const char *) m->data, ggml_nbytes(m), (const char *) t->data, ggml_nbytes(t))) {
            return true;
        }
        // forwarded GDN_FWD / SSM_FWD nodes write straight to their dst_out (their CPY is skipped)
        const char * td = (const char *) t->data;
        const size_t tn = ggml_nbytes(t);
        if ((m->flags & GGML_CPU_TFLAG_GDN_FWD) != 0) {
            const struct ggml_tensor * DO = NULL;
            for (int q = 0; tp != NULL && q < tp->n_gdn_fwd; q++) {
                if (tp->gdn_fwd[q].gdn == m) { DO = tp->gdn_fwd[q].dst_out; break; }
            }
            if (DO == NULL || DO->data == NULL || ggml_cpu_ssm_fwd_ovl((const char *) DO->data, ggml_nbytes(DO), td, tn)) {
                return true;
            }
        }
        if ((m->flags & GGML_CPU_TFLAG_SSM_FWD) != 0) {
            const struct ggml_tensor * DO = NULL;
            for (int q = 0; tp != NULL && q < tp->n_ssm_fwd; q++) {
                if (tp->ssm_fwd[q].scan == m) { DO = tp->ssm_fwd[q].dst_out; break; }
            }
            if (DO == NULL || DO->data == NULL || ggml_cpu_ssm_fwd_ovl((const char *) DO->data, ggml_nbytes(DO), td, tn)) {
                return true;
            }
        }
    }
    return false;
}

// true if tensor t (as read by a compute node) may touch a destination row
static bool ggml_cpu_ssm_fwd_reads(const struct ggml_threadpool * tp, const struct ggml_cgraph * g, int pos, const struct ggml_tensor * m, int si,
                                   const struct ggml_tensor * D, int64_t ns, int64_t nw, size_t row_bytes) {
    const struct ggml_tensor * t = m->src[si];
    if (t == NULL || t->data == NULL || ggml_nelements(t) == 0) {
        return false;
    }
    // GET_ROWS reads only the indexed rows of src0: check them precisely
    if (m->op == GGML_OP_GET_ROWS && si == 0 && m->src[1] != NULL && m->src[1]->type == GGML_TYPE_I32 &&
        m->src[1]->data != NULL && ggml_is_contiguous(m->src[1]) && m->src[1]->ne[1] == 1 &&
        m->src[1]->ne[2] == 1 && m->src[1]->ne[3] == 1 && t->ne[2] == 1 && t->ne[3] == 1 &&
        !ggml_cpu_ssm_fwd_dynamic(tp, g, pos, m->src[1])) {
        const int32_t * idx = (const int32_t *) m->src[1]->data;
        const size_t rb = (size_t) t->ne[0] * t->nb[0];
        for (int64_t r = 0; r < m->src[1]->ne[0]; r++) {
            if (idx[r] < 0 || idx[r] >= t->ne[1] ||
                ggml_cpu_ssm_fwd_hits(D, ns, nw, row_bytes, (const char *) t->data + (size_t) idx[r] * t->nb[1], rb)) {
                return true;
            }
        }
        return false;
    }
    return ggml_cpu_ssm_fwd_hits(D, ns, nw, row_bytes, (const char *) t->data, ggml_nbytes(t));
}

static atomic_llong ggml_cpu_ssm_fwd_total = 0; // forwarded SSM_SCAN nodes, process lifetime

long long ggml_cpu_ssm_state_fwd_count(void) {
    return atomic_load_explicit(&ggml_cpu_ssm_fwd_total, memory_order_relaxed);
}

static void ggml_cpu_ssm_fwd_setup(struct ggml_threadpool * tp, struct ggml_cgraph * g, const struct ggml_cplan * cplan,
                                   const int * sidx, int n_sidx) {
    tp->n_ssm_fwd = 0;
    static atomic_int ssm_state_fwd_cached = -1;
    int en = atomic_load_explicit(&ssm_state_fwd_cached, memory_order_relaxed);
    if (en < 0) {
        const char * env = getenv("GGML_CPU_MAMBA2_STATE_FWD");
        en = (env == NULL || strcmp(env, "0") != 0) ? 1 : 0;
        atomic_store_explicit(&ssm_state_fwd_cached, en, memory_order_relaxed);
    }
    if (!en || (cplan && cplan->use_ref)) {
        return;
    }
    const uint32_t skipf = GGML_CPU_TFLAG_CONV_SKIP | GGML_CPU_TFLAG_HC_SKIP | GGML_CPU_TFLAG_HC_ANCHOR;
    for (int k_ = 0; k_ < GGML_CPU_SETUP_N(sidx, n_sidx, g) && tp->n_ssm_fwd < 128; k_++) {
        const int i = GGML_CPU_SETUP_I(sidx, k_);
        struct ggml_tensor * G = g->nodes[i];
        if (G->op != GGML_OP_SSM_SCAN || (G->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            (G->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || (G->flags & skipf) != 0 ||
            G->type != GGML_TYPE_F32 || G->data == NULL || G->view_src != NULL) {
            continue;
        }
        const struct ggml_tensor * s0  = G->src[0];
        const struct ggml_tensor * x   = G->src[1];
        const struct ggml_tensor * ids = G->src[6];
        if (s0 == NULL || x == NULL || ids == NULL || s0->type != GGML_TYPE_F32 || !ggml_is_contiguous(s0) ||
            s0->data == NULL || ids->type != GGML_TYPE_I32 || ids->data == NULL || !ggml_is_contiguous(ids)) {
            continue;
        }
        const int64_t ns = x->ne[3];
        const int64_t nt = x->ne[2];
        const int64_t K  = ggml_get_op_params_i32(G, 0);
        const int64_t nw = nt < K ? nt : K;
        const size_t  row_bytes = s0->nb[3];
        const int64_t Dn = s0->ne[0] * s0->ne[1] * s0->ne[2];
        const size_t  s_off = (size_t) ggml_nelements(x) * sizeof(float);
        if (K < 1 || nw < 1 || ids->ne[0] != ns || row_bytes != (size_t) Dn * sizeof(float) ||
            ggml_nelements(G) != ggml_nelements(x) + K * Dn * ns) {
            continue;
        }
        const int32_t * id = (const int32_t *) ids->data;
        bool ids_ok = true;
        for (int64_t s = 0; s < ns && ids_ok; s++) {
            ids_ok = id[s] >= 0 && id[s] < s0->ne[3];
        }
        if (!ids_ok || ggml_cpu_ssm_fwd_dynamic(tp, g, i, ids)) {
            continue; // ids produced/overwritten in-graph: setup-time values may be stale
        }

        const int j_end = (i + 64 < g->n_nodes) ? (i + 64) : g->n_nodes;
        for (int j = i + 1; j < j_end; j++) {
            struct ggml_tensor * C = g->nodes[j];
            if (C->op != GGML_OP_CPY || (C->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                (C->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || (C->flags & skipf) != 0 ||
                ggml_node_get_use_count(g, j) != 0) {
                continue;
            }
            const struct ggml_tensor * V = C->src[0];
            const struct ggml_tensor * D = C->src[1];
            if (V == NULL || D == NULL || V->op != GGML_OP_VIEW || V->view_src != G || V->type != GGML_TYPE_F32 ||
                (V->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || V->view_offs != s_off || !ggml_is_contiguous(V) ||
                V->ne[0] != Dn || V->ne[1] != ns || V->ne[2] != nw || V->ne[3] != 1 ||
                D->type != GGML_TYPE_F32 || D->data == NULL || C->data != D->data || D->nb[0] != sizeof(float) ||
                D->ne[0] != Dn || D->ne[1] != ns || D->ne[2] != nw || D->ne[3] != 1 ||
                (ns > 1 && D->nb[1] < row_bytes) || (nw > 1 && D->nb[2] < row_bytes)) {
                continue;
            }
            const int vpos = ggml_cpu_graph_find_back(g, j - 1, V, 64);
            if (vpos <= i || ggml_node_get_use_count(g, vpos) != 1) {
                continue;
            }
            // every other consumer of G must be a pure view strictly inside the y region [0, s_off)
            bool ok = true;
            for (int u = i + 1; u < g->n_nodes && ok; u++) {
                const struct ggml_tensor * un = g->nodes[u];
                if (u == vpos) {
                    continue;
                }
                if (un->view_src == G) {
                    ok = (un->op == GGML_OP_VIEW || un->op == GGML_OP_RESHAPE) &&
                         (un->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                         un->view_offs + ggml_nbytes(un) <= s_off;
                    continue;
                }
                for (int si = 0; si < GGML_MAX_SRC && ok; si++) {
                    if (un->src[si] == G) {
                        ok = false;
                    }
                }
            }
            for (int l = 0; l < g->n_leafs && ok; l++) {
                ok = g->leafs[l]->view_src != G;
            }
            // destination rows: pairwise disjoint, never another seq's source row, disjoint from other inputs/G
            for (int64_t k1 = 0; k1 < nw && ok; k1++) {
                for (int64_t s1 = 0; s1 < ns && ok; s1++) {
                    const char * d1 = (const char *) D->data + (size_t) s1 * D->nb[1] + (size_t) k1 * D->nb[2];
                    for (int64_t k2 = 0; k2 < nw && ok; k2++) {
                        for (int64_t s2 = 0; s2 < ns && ok; s2++) {
                            if (k1 == k2 && s1 == s2) {
                                continue;
                            }
                            const char * d2 = (const char *) D->data + (size_t) s2 * D->nb[1] + (size_t) k2 * D->nb[2];
                            ok = !ggml_cpu_ssm_fwd_ovl(d1, row_bytes, d2, row_bytes);
                        }
                    }
                    for (int64_t s2 = 0; s2 < ns && ok; s2++) {
                        const char * r2 = (const char *) s0->data + (size_t) id[s2] * s0->nb[3];
                        if (k1 == 0 && s1 == s2 && d1 == r2) {
                            continue; // exact in-place update of the sequence's own state row
                        }
                        ok = !ggml_cpu_ssm_fwd_ovl(d1, row_bytes, r2, row_bytes);
                    }
                    ok = ok && !ggml_cpu_ssm_fwd_ovl(d1, row_bytes, (const char *) G->data, ggml_nbytes(G));
                    for (int si = 1; si < GGML_MAX_SRC && ok; si++) {
                        const struct ggml_tensor * t = G->src[si];
                        if (t != NULL && t->data != NULL) {
                            ok = !ggml_cpu_ssm_fwd_ovl(d1, row_bytes, (const char *) t->data, ggml_nbytes(t));
                        }
                    }
                }
            }
            // no compute node between SSM_SCAN and the CPY may read or write any destination row
            for (int k = i + 1; k < j && ok; k++) {
                const struct ggml_tensor * m = g->nodes[k];
                // zero-element nodes are never computed (ggml_compute_forward returns on ggml_is_empty)
                if (ggml_op_is_empty(m->op) || (m->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_is_empty(m)) {
                    continue;
                }
                if (m->data != NULL && ggml_cpu_ssm_fwd_hits(D, ns, nw, row_bytes, (const char *) m->data, ggml_nbytes(m))) {
                    ok = false;
                }
                for (int si = 0; si < GGML_MAX_SRC && ok; si++) {
                    ok = !ggml_cpu_ssm_fwd_reads(tp, g, k, m, si, D, ns, nw, row_bytes);
                }
                // a conv_fwd CONCAT reads its src0 rows straight from the cache via the skipped GET_ROWS R
                if (ok && (m->flags & GGML_CPU_TFLAG_CONV_FWD) != 0) {
                    ok = false;
                    for (int q = 0; q < tp->n_conv_fwd; q++) {
                        if (tp->conv_fwd[q].concat == m) {
                            const struct ggml_tensor * R = tp->conv_fwd[q].R;
                            ok = R != NULL && R->src[0] != NULL &&
                                 !ggml_cpu_ssm_fwd_reads(tp, g, k, R, 0, D, ns, nw, row_bytes) &&
                                 !ggml_cpu_ssm_fwd_reads(tp, g, k, R, 1, D, ns, nw, row_bytes);
                            break;
                        }
                    }
                }
                // a GDN_FWD node reads cache rows via its skipped GET_ROWS R_in and writes straight to dst_out
                if (ok && (m->flags & GGML_CPU_TFLAG_GDN_FWD) != 0) {
                    ok = false;
                    for (int q = 0; q < tp->n_gdn_fwd; q++) {
                        if (tp->gdn_fwd[q].gdn == m) {
                            const struct ggml_tensor * R  = tp->gdn_fwd[q].R_in;
                            const struct ggml_tensor * DO = tp->gdn_fwd[q].dst_out;
                            ok = R != NULL && R->src[0] != NULL && DO != NULL && DO->data != NULL &&
                                 !ggml_cpu_ssm_fwd_reads(tp, g, k, R, 0, D, ns, nw, row_bytes) &&
                                 !ggml_cpu_ssm_fwd_reads(tp, g, k, R, 1, D, ns, nw, row_bytes) &&
                                 !ggml_cpu_ssm_fwd_hits(D, ns, nw, row_bytes, (const char *) DO->data, ggml_nbytes(DO));
                            break;
                        }
                    }
                }
            }
            if (ok) {
                const int idx = tp->n_ssm_fwd++;
                tp->ssm_fwd[idx].scan    = G;
                tp->ssm_fwd[idx].cpy     = C;
                tp->ssm_fwd[idx].dst_out = D;
                G->flags |= GGML_CPU_TFLAG_SSM_FWD;
                C->flags |= GGML_CPU_TFLAG_CONV_SKIP;
                atomic_fetch_add_explicit(&ggml_cpu_ssm_fwd_total, 1, memory_order_relaxed);
            }
            break; // only the first matching state CPY candidate is considered
        }
    }
}

static void ggml_cpu_ssm_fwd_teardown(struct ggml_threadpool * tp) {
    for (int k = 0; k < tp->n_ssm_fwd; k++) {
        tp->ssm_fwd[k].scan->flags &= ~GGML_CPU_TFLAG_SSM_FWD;
        tp->ssm_fwd[k].cpy->flags  &= ~GGML_CPU_TFLAG_CONV_SKIP;
    }
    tp->n_ssm_fwd = 0;
}

const struct ggml_tensor * ggml_cpu_ssm_fwd_lookup(const struct ggml_compute_params * params, const struct ggml_tensor * scan) {
    const struct ggml_threadpool * tp = params->threadpool;
    if (tp == NULL || (scan->flags & GGML_CPU_TFLAG_SSM_FWD) == 0) {
        return NULL;
    }
    for (int k = 0; k < tp->n_ssm_fwd; k++) {
        if (tp->ssm_fwd[k].scan == scan) {
            return tp->ssm_fwd[k].dst_out;
        }
    }
    return NULL;
}

// OPT-91 (GGML_CPU_SOLO_EXT2=1, default OFF): extra tiny ops admitted to tiny_solo runs. Each kernel below is
// row-partitioned with a per-row reduction order independent of nth (RMS_NORM's nth-dependent K-split needs
// ne00 >= 4096, so ne00 < 4096 is required; RMS_NORM/SOFT_MAX limited to 1 row: multi-row nth=2 bench regressed 0.6-0.75x), or is a pure per-element copy/convert -> nth=1 is bit-identical.
static int ggml_cpu_solo_ext2_enabled(void) {
    static atomic_int cached = -1;
    int v = atomic_load_explicit(&cached, memory_order_relaxed);
    if (v < 0) {
        const char * s = getenv("GGML_CPU_SOLO_EXT2");
        v = (s == NULL || strcmp(s, "0") != 0) ? 1 : 0;
        atomic_store_explicit(&cached, v, memory_order_relaxed);
    }
    return v;
}

static bool ggml_cpu_node_is_solo_ext2(const struct ggml_tensor * node) {
    if ((node->flags & GGML_CPU_TFLAG_HC_ANCHOR) != 0 || node->src[0] == NULL) {
        return false;
    }
    const struct ggml_tensor * s0 = node->src[0];
    switch (node->op) {
        case GGML_OP_L2_NORM:
            return node->type == GGML_TYPE_F32 && s0->type == GGML_TYPE_F32 && ggml_nelements(node) <= 4096 &&
                   ggml_nrows(node) <= 5;
        case GGML_OP_RMS_NORM:
            return node->type == GGML_TYPE_F32 && s0->type == GGML_TYPE_F32 && ggml_nelements(node) <= 4096 &&
                   s0->ne[0] < 4096 && ggml_nrows(node) == 1;
        case GGML_OP_PAD:
            return node->type == GGML_TYPE_F32 && s0->type == GGML_TYPE_F32 && ggml_nelements(node) <= 4096;
        case GGML_OP_SOFT_MAX:
            return node->src[1] == NULL && node->src[2] == NULL && node->type == GGML_TYPE_F32 &&
                   s0->type == GGML_TYPE_F32 && ggml_nrows(s0) == 1 && s0->ne[0] <= 1024;
        case GGML_OP_CPY:
        case GGML_OP_CONT:
        {
            const struct ggml_tensor * d = node->op == GGML_OP_CPY ? node->src[1] : node;
            if (d == NULL || !ggml_is_contiguous(node) || !ggml_is_contiguous(s0) || !ggml_is_contiguous(d) ||
                ggml_nbytes(node) > 16384 || ggml_nbytes(s0) > 16384) {
                return false;
            }
            const enum ggml_type a = s0->type, b = node->type;
            if (a == GGML_TYPE_I32 || b == GGML_TYPE_I32) {
                return a == b;
            }
            return (a == GGML_TYPE_F16 || b == GGML_TYPE_F16) &&
                   (a == GGML_TYPE_F16 || a == GGML_TYPE_F32) && (b == GGML_TYPE_F16 || b == GGML_TYPE_F32);
        }
        default:
            return false;
    }
}

// index of the next node the graph loop would actually execute and barrier on, or n_nodes.
// Nodes the loop skips -- empty ops, non-COMPUTE nodes, and (with the knob on) zero-element
// nodes -- are transparent, so a solo run may span them.
static int ggml_cpu_next_exec_node(const struct ggml_cgraph * cgraph, int from) {
    int i = from;
    while (i < cgraph->n_nodes &&
           (ggml_op_is_empty(cgraph->nodes[i]->op) ||
            (cgraph->nodes[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            (ggml_cpu_empty_skip && ggml_nelements(cgraph->nodes[i]) == 0) ||
            ggml_cpu_node_conv_skipped(cgraph->nodes[i]))) {
        i++;
    }
    return i;
}

static bool ggml_cpu_node_consumes(const struct ggml_tensor * c, const struct ggml_tensor * t) {
    for (int k = 0; k < GGML_MAX_SRC; k++) {
        if (c->src[k] == t) {
            return true;
        }
    }
    return false;
}

// OPT-91: is node i solo for the graph loop?  Base predicate, or (EXT2 on) an EXT2 op that cannot be the
// head of a fusion: with fusion live, any EXT2 node directly consumed by the next node is refused, so
// RMS_NORM+MUL / RMS_NORM+MUL_MAT / CONT chains always reach ggml_cpu_try_fuse_ops unchanged.
static bool ggml_cpu_loop_node_is_solo(const struct ggml_cgraph * cgraph, int i, bool fusion_live, bool use_ref) {
    const struct ggml_tensor * node = cgraph->nodes[i];
    if (ggml_cpu_node_is_solo_impl(node, use_ref)) {
        return true;
    }
    if (use_ref || !ggml_cpu_solo_ext2_enabled() || !ggml_cpu_node_is_solo_ext2(node)) {
        return false;
    }
    if (fusion_live) {
        if (i + 1 < cgraph->n_nodes && ggml_cpu_node_consumes(cgraph->nodes[i + 1], node)) {
            return false;
        }
        const int nx = ggml_cpu_next_exec_node(cgraph, i + 1);
        if (nx < cgraph->n_nodes && ggml_cpu_node_consumes(cgraph->nodes[nx], node)) {
            return false;
        }
    }
    return true;
}

// OPT-91: barrier needed after node i?  Without EXT2: whenever i is not the last node (legacy).  With EXT2:
// only if a later node will actually execute -- trailing VIEW/RESHAPE/PERMUTE/TRANSPOSE/NONE/non-COMPUTE
// nodes run nothing, and the unconditional end-of-graph barrier already orders all writes and the abort.
static inline bool ggml_cpu_need_barrier_after(const struct ggml_cgraph * cgraph, int i, bool use_ref) {
    if (i + 1 >= cgraph->n_nodes) {
        return false;
    }
    if (use_ref || !ggml_cpu_solo_ext2_enabled()) {
        return true;
    }
    return ggml_cpu_next_exec_node(cgraph, i + 1) < cgraph->n_nodes;
}

static int ggml_get_n_tasks(struct ggml_tensor * node, int n_threads, bool use_ref) {
    int n_tasks = 0;

    if (ggml_is_empty(node)) {
        // no need to multi-thread a no-op
        n_tasks = 1;
        return n_tasks;
    }

    if ((node->flags & GGML_CPU_TFLAG_HC_ANCHOR) != 0) {
        return n_threads;
    }

    switch (node->op) {
        case GGML_OP_CPY:
        case GGML_OP_DUP:
        case GGML_OP_CONT:
        case GGML_OP_ADD:
        case GGML_OP_ADD_ID:
        case GGML_OP_ADD1:
        case GGML_OP_ACC:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
        case GGML_OP_FILL:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_SUB:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_SUM:
        case GGML_OP_MEAN:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_SUM_ROWS:
            {
                const char * env = getenv("GGML_CPU_SUM_ROWS_MT");
                const bool mt_on = (env == NULL || atoi(env) != 0);
                const int64_t nrows = ggml_nrows(node->src[0]);
                const int64_t nelem = ggml_nelements(node->src[0]);
                if (!mt_on || nrows <= 1 || nelem < 4096) {
                    n_tasks = 1;
                } else {
                    const int64_t work_tasks = MAX((int64_t) 1, nelem / 4096);
                    const int64_t max_tasks  = MIN(nrows, work_tasks);
                    n_tasks = MIN(n_threads, (int) MIN((int64_t) n_threads, max_tasks));
                }
            } break;
        case GGML_OP_ARGMAX:
            {
                // Wave 23B: parallel AVX-512 argmax for single-row wide tensors (e.g. 248,320 logits).
                // Must use n_tasks = n_threads when calling ggml_barrier inside ggml_compute_forward_argmax_f32.
                const char * env = getenv("GGML_CPU_ARGMAX_FAST");
                const bool fast_on = (env == NULL || atoi(env) != 0);
                if (fast_on && node->src[0]->type == GGML_TYPE_F32 &&
                    node->src[0]->ne[1] == 1 && node->src[0]->ne[0] >= 16384 && n_threads > 1) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(n_threads, MAX(1, (int) node->src[0]->ne[1]));
                }
            } break;
        case GGML_OP_MEAN_D1:
            {
                // parallel over ne0; give it real threads when there are rows to share
                n_tasks = MIN(n_threads, MAX(1, (int) node->src[0]->ne[0] / 32));
            } break;
        case GGML_OP_MOE_TOPK_NORM:
            {
                // parallel over tokens (ne1)
                n_tasks = MIN(n_threads, MAX(1, (int) node->src[0]->ne[1]));
            } break;
        case GGML_OP_COUNT_EQUAL:
        case GGML_OP_SOLVE_TRI:
        case GGML_OP_GATED_DELTA_NET:
        case GGML_OP_DSV4_HC_COMB:
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST:
        case GGML_OP_GATHER_ROWS_E4M3_E8M0:
        case GGML_OP_OARSKV:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_REPEAT:
        case GGML_OP_REPEAT_BACK:
        case GGML_OP_LEAKY_RELU:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(node)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    {
                        n_tasks = 1;
                    } break;

                case GGML_UNARY_OP_SIGMOID:
                    {
                        // apply_unary_op / rowfn split over (row, column-chunk) by ith/nth (INF-70 SYNC-10): safe to thread
                        n_tasks = (ggml_nrows(node->src[0]) > 1 && ggml_nelements(node) >= 16384) ? n_threads : 1;
                    } break;

                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_XIELU:
                    {
                        n_tasks = n_threads;
                    } break;
                default:
                    GGML_ABORT("fatal error");
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(node)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                    {
                        n_tasks = n_threads;
                    } break;
                default:
                    GGML_ABORT("fatal error");
            }
            break;
        case GGML_OP_SILU_BACK:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_RMS_NORM_BACK:
        case GGML_OP_L2_NORM:
        case GGML_OP_GROUP_NORM:
        case GGML_OP_CONCAT:
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_OUT_PROD:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_GET_ROWS:
            {
                // the CPU get_rows kernels split the work over (row, column-chunk) pairs, so they
                // are correct for any n_tasks and bit-identical to the single-threaded result.
                // Small gathers stay single-task: below ~64 KB of output the barrier and the
                // thread wake-up cost more than the copy (this is what the old FIXME was about).
                // INF-70 D8: 175 GET_ROWS/token cost 9.34 ms on one thread, 8.9 ms of it in 72
                // nodes that gather a single 3 MB / 120 KB f32 row.
                n_tasks = ggml_nbytes(node) >= (size_t) ggml_get_rows_min_bytes() ? n_threads : 1;
                if (n_tasks > 1 && !use_ref && ggml_cpu_router_cacheline_own_enabled()) {
                    // At most one task per 32 KiB of gathered output.
                    const int64_t useful = (int64_t) (ggml_nbytes(node) / (32*1024));
                    n_tasks = (int) MAX(1, MIN((int64_t) n_tasks, useful));
                }
            } break;
        case GGML_OP_SET_ROWS:
            {
                // Column/head owners preserve sequential ordering for duplicate row indices.
                n_tasks = MIN(n_threads, ggml_cpu_set_rows_colsplit_chunks(node));
            } break;
        case GGML_OP_SCALE:
            {
                // Wave10: ggml_compute_forward_scale_f32 partitions rows across nth threads,
                // or elements within rows when there are fewer rows than threads
                n_tasks = (ggml_nrows(node->src[0]) > 1 && ggml_nelements(node) >= 16384) ||
                          (ggml_is_contiguous(node) && ggml_is_contiguous(node->src[0]) &&
                           ggml_nrows(node->src[0]) < n_threads && ggml_nelements(node) >= 8192) ? n_threads : 1;
                if (!use_ref && ggml_cpu_router_cacheline_own_enabled() && ggml_cpu_scale_split_eligible(node)) {
                    // The flat split kernel can share a single row, with at least 16 KiB per task.
                    const int64_t useful = (int64_t) (ggml_nbytes(node) / (16*1024));
                    n_tasks = (int) MAX(1, MIN((int64_t) n_threads, useful));
                }
            } break;
        case GGML_OP_SET:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_GET_ROWS_BACK:
        case GGML_OP_DIAG:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_DIAG_MASK_ZERO:
        case GGML_OP_DIAG_MASK_INF:
        case GGML_OP_SOFT_MAX_BACK:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
        case GGML_OP_ADD_REL_POS:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_CLAMP:
            {
                // both kernels (f32 row+col split, f16 row stride) partition by ith/nth
                n_tasks = ggml_nelements(node) >= 8192 ? n_threads : 1;
            } break;
        case GGML_OP_SOFT_MAX:
            {
                n_tasks = MIN(n_threads, ggml_nrows(node->src[0]));
            } break;
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_BACK:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_CONV_2D:
        case GGML_OP_CONV_3D:
        case GGML_OP_CONV_2D_DW:
        case GGML_OP_COL2IM_1D:
        case GGML_OP_CONV_TRANSPOSE_1D:
        case GGML_OP_CONV_TRANSPOSE_2D:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
        case GGML_OP_POOL_2D_BACK:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ROLL:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_TOP_K:
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_FLASH_ATTN_BACK:
        case GGML_OP_SSM_CONV:
        case GGML_OP_SSM_SCAN:
        case GGML_OP_LIGHTNING_INDEXER:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_ARGSORT:
            {
                // Wave 23C: ARGSORT splits over rows; avoid waking n_threads-1 idle workers when nr == 1 (decode).
                n_tasks = MIN(n_threads, MAX(1, (int) ggml_nrows(node->src[0])));
            } break;
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            {
                const int64_t n_heads = node->src[1]->ne[1];
                n_tasks = MIN(n_threads, n_heads);
            } break;
        case GGML_OP_WIN_PART:
        case GGML_OP_WIN_UNPART:
        case GGML_OP_GET_REL_POS:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_MAP_CUSTOM1:
            {
                struct ggml_map_custom1_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_MAP_CUSTOM2:
            {
                struct ggml_map_custom2_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_MAP_CUSTOM3:
            {
                struct ggml_map_custom3_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_CUSTOM:
            {
                struct ggml_custom_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_NONE:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_COUNT:
            {
                GGML_ABORT("fatal error");
            }
        default:
            {
                fprintf(stderr, "%s: op not implemented: ", __func__);
                if (node->op < GGML_OP_COUNT) {
                    fprintf(stderr, "%s\n", ggml_op_name(node->op));
                } else {
                    fprintf(stderr, "%d\n", node->op);
                }
                GGML_ABORT("fatal error");
            }
    }

    assert(n_tasks > 0);

    return n_tasks;
}

static thread_ret_t ggml_graph_compute_secondary_thread(void* data);

#if defined(_WIN32)
#include "windows.h"

// TODO: support > 64 CPUs
static bool ggml_thread_apply_affinity(bool * mask) {
    HANDLE    h = GetCurrentThread();
    uint64_t  bitmask = 0ULL;

    assert(GGML_MAX_N_THREADS >= 64);

    for (int32_t i = 0; i < 8; i++) {
        int32_t idx = i * 8;
        uint8_t val = 0;
        val |= mask[idx + 0] << 0;
        val |= mask[idx + 1] << 1;
        val |= mask[idx + 2] << 2;
        val |= mask[idx + 3] << 3;
        val |= mask[idx + 4] << 4;
        val |= mask[idx + 5] << 5;
        val |= mask[idx + 6] << 6;
        val |= mask[idx + 7] << 7;
        bitmask |= (uint64_t)val << idx;
    }

    for (int32_t i = 64; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) {
            fprintf(stderr, "warn: setting thread-affinity for > 64 CPUs isn't supported on windows!\n");
            break;
        }
    }

    DWORD_PTR m = (DWORD_PTR)bitmask;

    m = SetThreadAffinityMask(h, m);

    return m != 0;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    // Note that on Windows the Process Priority Class must be updated in order to set Thread priority.
    // This is up to the applications.
    DWORD p = THREAD_PRIORITY_NORMAL;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      p = THREAD_PRIORITY_BELOW_NORMAL;  break;
        case GGML_SCHED_PRIO_NORMAL:   p = THREAD_PRIORITY_NORMAL;        break;
        case GGML_SCHED_PRIO_MEDIUM:   p = THREAD_PRIORITY_ABOVE_NORMAL;  break;
        case GGML_SCHED_PRIO_HIGH:     p = THREAD_PRIORITY_HIGHEST;       break;
        case GGML_SCHED_PRIO_REALTIME: p = THREAD_PRIORITY_TIME_CRITICAL; break;
    }

    if (prio != GGML_SCHED_PRIO_LOW) {
        // Tell Windows that this thread should not be throttled (needs its own CPU core).
        // Newer Windows 11 versions aggressively park (offline) CPU cores and often place
        // all our threads onto the first 4 cores which results in terrible performance with
        // n_threads > 4
        #if _WIN32_WINNT >= 0x0602
        THREAD_POWER_THROTTLING_STATE t;
        ZeroMemory(&t, sizeof(t));
        t.Version     = THREAD_POWER_THROTTLING_CURRENT_VERSION;
        t.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED;
        t.StateMask   = 0;

        if (!SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &t, sizeof(t))) {
            GGML_LOG_DEBUG("failed to disable thread power throttling %d : (%d)\n", prio, (int) GetLastError());
            return false;
        }
        #endif
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    if (!SetThreadPriority(GetCurrentThread(), p)) {
        fprintf(stderr, "warn: failed to set thread priority %d : (%d)\n", prio, (int) GetLastError());
        return false;
    }

    return true;
}

#elif defined(__APPLE__)
#include <sys/types.h>
#include <sys/resource.h>

static bool ggml_thread_apply_affinity(const bool * mask) {
    // Not supported on Apple platforms
    UNUSED(mask);
    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    struct sched_param p;
    int32_t policy = SCHED_OTHER;
    switch (prio) {
        // TODO: there seems to be no way to set lower prio on Apple platforms
        case GGML_SCHED_PRIO_LOW:      policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_NORMAL:   policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_MEDIUM:   policy = SCHED_FIFO;  p.sched_priority = 40; break;
        case GGML_SCHED_PRIO_HIGH:     policy = SCHED_FIFO;  p.sched_priority = 80; break;
        case GGML_SCHED_PRIO_REALTIME: policy = SCHED_FIFO;  p.sched_priority = 90; break;
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    int32_t err = pthread_setschedparam(pthread_self(), policy, &p);
    if (err != 0) {
        fprintf(stderr, "warn: failed to set thread priority %d : %s (%d)\n", prio, strerror(err), err);
        return false;
    }

    return true;
}

#elif defined(__gnu_linux__)
// TODO: this may not work on BSD, to be verified

static bool ggml_thread_apply_affinity(const bool * mask) {
    cpu_set_t cpuset;
    int err;

    ggml_numa_pin_key = 0; // OPT-246: affinity changed, invalidate cached NUMA pin

    CPU_ZERO(&cpuset);

    for (uint32_t i = 0; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) {
            GGML_PRINT_DEBUG("Thread %lx: adding %d to cpuset\n", pthread_self(), i);
            CPU_SET(i, &cpuset);
        }
    }

#ifdef __ANDROID__
    err = sched_setaffinity(0, sizeof(cpuset), &cpuset);
    if (err < 0) {
        err = errno;
    }
#else
    err = pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);
#endif
    if (err != 0) {
        fprintf(stderr, "warn: failed to set affinity mask 0x%llx : %s (%d)\n", (unsigned long long)mask, strerror(err), err);
        return false;
    }

    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    struct sched_param p;
    int32_t policy = SCHED_OTHER;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      policy = SCHED_BATCH; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_NORMAL:   policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_MEDIUM:   policy = SCHED_FIFO;  p.sched_priority = 40; break;
        case GGML_SCHED_PRIO_HIGH:     policy = SCHED_FIFO;  p.sched_priority = 80; break;
        case GGML_SCHED_PRIO_REALTIME: policy = SCHED_FIFO;  p.sched_priority = 90; break;
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    int32_t err = pthread_setschedparam(pthread_self(), policy, &p);
    if (err != 0) {
        fprintf(stderr, "warn: failed to set thread priority %d : %s (%d)\n", prio, strerror(err), err);
        return false;
    }

    return true;
}

#else // unsupported platforms

static bool ggml_thread_apply_affinity(const bool * mask) {
    UNUSED(mask);
    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    UNUSED(prio);
    return true;
}

#endif

static bool ggml_thread_cpumask_is_valid(const bool * mask) {
    for (int i = 0; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) { return true; }
    }
    return false;
}

static void ggml_thread_cpumask_next(const bool * global_mask, bool * local_mask, bool strict, int32_t* iter) {
    if (!strict) {
        memcpy(local_mask, global_mask, GGML_MAX_N_THREADS);
        return;
    } else {
        memset(local_mask, 0, GGML_MAX_N_THREADS);
        int32_t base_idx = *iter;
        for (int32_t i = 0; i < GGML_MAX_N_THREADS; i++) {
            int32_t idx = base_idx + i;
            if (idx >= GGML_MAX_N_THREADS) {
                // Just a cheaper modulo
                idx -= GGML_MAX_N_THREADS;
            }
            if (global_mask[idx]) {
                local_mask[idx] = 1;
                *iter = idx + 1;
                return;
            }
        }
    }
}

void ggml_threadpool_free(struct ggml_threadpool* threadpool) {
    if (!threadpool) return;

    const int n_threads = threadpool->n_threads;

#ifndef GGML_USE_OPENMP
    struct ggml_compute_state* workers = threadpool->workers;

    ggml_mutex_lock(&threadpool->mutex);

    threadpool->stop = true;
    threadpool->pause = false;

    ggml_cond_broadcast(&threadpool->cond);
    ggml_mutex_unlock(&threadpool->mutex);

    for (int j = 1; j < n_threads; j++) {
        int32_t rc = ggml_thread_join(workers[j].thrd, NULL);
        GGML_ASSERT(rc == GGML_EXIT_SUCCESS || rc == GGML_EXIT_ABORTED);
        UNUSED(rc);
    }

    ggml_mutex_destroy(&threadpool->mutex);
    ggml_cond_destroy(&threadpool->cond);
#endif // GGML_USE_OPENMP

    ggml_cpu_hc_fuse_free(threadpool->hc_plan);
    threadpool->hc_plan = NULL;
    free(threadpool->dplan_buf);
    threadpool->dplan_buf = NULL;
    threadpool->dplan     = NULL;

    const size_t workers_size = sizeof(struct ggml_compute_state) * n_threads;
    ggml_aligned_free(threadpool->workers, workers_size);
    ggml_aligned_free(threadpool, sizeof(struct ggml_threadpool));
}

#ifndef GGML_USE_OPENMP
// pause/resume must be called under mutex
static void ggml_threadpool_pause_locked(struct ggml_threadpool * threadpool) {
    GGML_PRINT_DEBUG("Pausing threadpool\n");
    threadpool->pause = true;
    ggml_cond_broadcast(&threadpool->cond);
}

static void ggml_threadpool_resume_locked(struct ggml_threadpool * threadpool) {
    GGML_PRINT_DEBUG("Resuming threadpool\n");
    threadpool->pause = false;
    ggml_cond_broadcast(&threadpool->cond);
}
#endif

void ggml_threadpool_pause(struct ggml_threadpool * threadpool) {
#ifndef GGML_USE_OPENMP
    ggml_mutex_lock(&threadpool->mutex);
    if (!threadpool->pause) {
       ggml_threadpool_pause_locked(threadpool);
    }
    ggml_mutex_unlock(&threadpool->mutex);
#else
    UNUSED(threadpool);
#endif
}

void ggml_threadpool_resume(struct ggml_threadpool * threadpool) {
#ifndef GGML_USE_OPENMP
    ggml_mutex_lock(&threadpool->mutex);
    if (threadpool->pause) {
       ggml_threadpool_resume_locked(threadpool);
    }
    ggml_mutex_unlock(&threadpool->mutex);
#else
    UNUSED(threadpool);
#endif
}

static bool ggml_cpu_rms_pad_partials_enabled(void) {
    static atomic_int cached = -1;
    int v = atomic_load_explicit(&cached, memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_RMS_PAD_PARTIALS");
        v = (e == NULL || strcmp(e, "0") != 0) ? 1 : 0;
        atomic_store_explicit(&cached, v, memory_order_relaxed);
    }
    return v != 0;
}

struct ggml_cplan ggml_graph_plan_impl(
          const struct ggml_cgraph * cgraph,
                               int   n_threads,
            struct ggml_threadpool * threadpool,
                              bool   use_ref) {

    if (threadpool == NULL) {
        //GGML_PRINT_DEBUG("Threadpool is not specified. Will create a disposable threadpool : n_threads %d\n", n_threads);
    }
    if (n_threads <= 0) {
        n_threads = threadpool ? threadpool->n_threads : GGML_DEFAULT_N_THREADS;
    }

#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
    // Emscripten without pthreads support can only use a single thread
    n_threads = 1;
#endif

    size_t work_size = 0;

    struct ggml_cplan cplan;
    memset(&cplan, 0, sizeof(struct ggml_cplan));

    int max_tasks = 1;

    // thread scheduling for the different operations + work buffer size estimation
    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];

        const int n_tasks = ggml_get_n_tasks(node, n_threads, use_ref);

        max_tasks = MAX(max_tasks, n_tasks);

        size_t cur = 0;

        if (!ggml_cpu_extra_work_size(n_threads, node, &cur)) {
            switch (node->op) {
                case GGML_OP_CPY:
                case GGML_OP_DUP:
                    {
                        if (ggml_is_quantized(node->type) ||
                            // F16 -> BF16 and BF16 -> F16 copies go through intermediate F32
                            (node->src[0]->type == GGML_TYPE_F16  && node->src[1] && node->src[1]->type == GGML_TYPE_BF16) ||
                            (node->src[0]->type == GGML_TYPE_BF16 && node->src[1] && node->src[1]->type == GGML_TYPE_F16) ||
                            // conversion between F32 and I32
                            (node->src[0]->type == GGML_TYPE_F32 && node->src[1] && node->src[1]->type == GGML_TYPE_I32) ||
                            (node->src[0]->type == GGML_TYPE_I32 && node->src[1] && node->src[1]->type == GGML_TYPE_F32)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_ADD:
                case GGML_OP_ADD_ID:
                case GGML_OP_ADD1:
                    {
                        if (ggml_is_quantized(node->src[0]->type)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_ACC:
                    {
                        if (ggml_is_quantized(node->src[0]->type)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[1]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_RMS_NORM:
                    {
                        cur = (ggml_cpu_rms_pad_partials_enabled() ? (size_t) 64 : sizeof(double)) * (size_t) n_tasks;
                    } break;
                case GGML_OP_COUNT_EQUAL:
                    {
                        cur = ggml_type_size(node->type)*n_tasks;
                    } break;
                case GGML_OP_MUL_MAT:
                    if (ggml_type_is_exl3(node->src[0]->type)) {
                        cur = ggml_cpu_exl3_work_size(node, n_tasks);
                    } else
                    {
                        const enum ggml_type vec_dot_type = type_traits_cpu[node->src[0]->type].vec_dot_type;

                        if (node->src[1]->type != vec_dot_type) {
                            cur = ggml_row_size(vec_dot_type, ggml_nelements(node->src[1]));
                            // INF-70 D1: at a single src1 row every thread quantizes the whole row
                            // into its own private slice (no internal barrier), so the buffer holds
                            // n_tasks copies of it. This is a superset of the runtime predicate:
                            // the forward falls back to the shared path if wsize is short.
                            if (node->src[1]->ne[1]*node->src[1]->ne[2]*node->src[1]->ne[3] == 1) {
                                cur *= n_tasks;
                            }
                        }
                        if (node->src[0]->type == GGML_TYPE_Q8_0 && node->src[1]->type == GGML_TYPE_F32 &&
                                node->src[1]->ne[1] <= 32 && node->src[0]->ne[0] % QK8_0 == 0) {
                            // hc_mixes RMS_NORM+Q8_0 fused path: q8 src1 + 64B pad + nth*nt partial sums
                            const size_t q8b = ggml_row_size(GGML_TYPE_Q8_0, ggml_nelements(node->src[1]));
                            cur = MAX(cur, ((q8b + 63) & ~(size_t) 63) + (size_t) n_tasks * node->src[1]->ne[1] * sizeof(double));
                        }
                        if (ggml_cpu_f32_ksplit_shape(node, n_tasks)) {
                            cur = MAX(cur, (size_t) n_tasks * GGML_CPU_F32_KSPLIT_SLOT * sizeof(float));
                        }
                        if (node->src[0]->type == GGML_TYPE_F16 && node->src[1]->type == GGML_TYPE_F32 &&
                                node->src[0]->ne[1] < n_tasks && node->src[1]->ne[1] <= 32) {
                            const size_t ksplit_bytes = sizeof(float) * (size_t) n_tasks * (size_t) node->src[1]->ne[1];
                            if (ksplit_bytes > cur) {
                                cur = ksplit_bytes;
                            }
                        }
#if defined(GGML_USE_IQK_MULMAT)
                        // Option R planner fix: the iqk Q8_0 route quantizes src1 to Q8_2_X4
                        // (36 B / 32), not Q8_0 (34 B / 32), and silently fell back to the native
                        // path when wsize was short (ggml_iqk_try_mul_mat: wsize < ne13*nbw3).
                        // Enlarge only where the route can engage (same logical-row predicate,
                        // ne11): plans below the threshold, or with GGML_IQK unset, stay the C6
                        // plans byte for byte. Applied after the D1 n_tasks multiply, so a
                        // single-row plan is never shrunk. Scratch size only, no numerics.
                        if (node->src[0]->type == GGML_TYPE_Q8_0 && node->src[1]->type == GGML_TYPE_F32 &&
                                node->src[1]->ne[0] % 32 == 0 &&
                                node->src[1]->ne[1] >= ggml_iqk_q8_0_route_min_rows()) {
                            size_t iqk_act = (size_t) (node->src[1]->ne[0]/32) * 36 *
                                (size_t) (node->src[1]->ne[1]*node->src[1]->ne[2]*node->src[1]->ne[3]);
                            if (node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1 &&
                                    node->src[1]->ne[1] <= 4 &&
                                    node->src[1]->ne[0] * node->src[1]->ne[1] <= 32768) {
                                iqk_act *= (size_t) n_tasks;
                            }
                            cur = MAX(cur, iqk_act);
                        }
                        if (node->src[0]->type == GGML_TYPE_MXFP4 && node->src[1]->type == GGML_TYPE_F32 &&
                                node->src[1]->ne[0] % 32 == 0) {
                            const char * e = getenv("GGML_IQK_MXFP4");
                            if (e == NULL || strcmp(e, "0") != 0) {
                                size_t iqk_act = (size_t) (node->src[1]->ne[0]/32) * 36 *
                                    (size_t) (node->src[1]->ne[1]*node->src[1]->ne[2]*node->src[1]->ne[3]);
                                // P3: also cover the DS41F #35h ne11=2..4 private-quant path
                                // (iqk_priv_small, opt-in via GGML_IQK_PRIV_MAX_ELEMS); scratch only.
                                if (node->src[1]->ne[1]*node->src[1]->ne[2]*node->src[1]->ne[3] == 1 ||
                                        (node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1 &&
                                         node->src[1]->ne[1] <= 4 &&
                                         node->src[1]->ne[0] * node->src[1]->ne[1] <= 32768)) {
                                    iqk_act *= (size_t) n_tasks;
                                }
                                cur = MAX(cur, iqk_act);
                            }
                        }
                        if (node->src[0]->type == GGML_TYPE_NVFP4 && node->src[1]->type == GGML_TYPE_F32 &&
                                node->src[1]->ne[0] % 64 == 0) {
                            const char * e = getenv("GGML_IQK_NVFP4");
                            if (e == NULL || e[0] == '\0' || atoi(e) != 0) {
                                size_t iqk_act = (size_t) (node->src[1]->ne[0]/32) * 36 *
                                    (size_t) (node->src[1]->ne[1]*node->src[1]->ne[2]*node->src[1]->ne[3]);
                                if (node->src[1]->ne[1]*node->src[1]->ne[2]*node->src[1]->ne[3] == 1 ||
                                        (node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1 &&
                                         node->src[1]->ne[1] <= 4 &&
                                         node->src[1]->ne[0] * node->src[1]->ne[1] <= 32768)) {
                                    iqk_act *= (size_t) n_tasks;
                                }
                                cur = MAX(cur, iqk_act);
                            }
                        }
                        // AK-IQ1M-...-Q10-IQK-1: GGML_IQK_Q1_0 (default ON) quantizes src1 to Q8_2_X4_H (36 B / 32).
                        if (node->src[0]->type == GGML_TYPE_Q1_0 && node->src[1]->type == GGML_TYPE_F32 &&
                                node->src[1]->ne[0] % QK1_0 == 0) {
                            const char * e = getenv("GGML_IQK_Q1_0");
                            if (e == NULL || e[0] == '\0' || atoi(e) != 0) {
                                size_t iqk_act = (size_t) (node->src[1]->ne[0]/32) * 36 *
                                    (size_t) (node->src[1]->ne[1]*node->src[1]->ne[2]*node->src[1]->ne[3]);
                                if (node->src[1]->ne[1]*node->src[1]->ne[2]*node->src[1]->ne[3] == 1 ||
                                        (node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1 &&
                                         node->src[1]->ne[1] <= 4 &&
                                         node->src[1]->ne[0] * node->src[1]->ne[1] <= 32768)) {
                                    iqk_act *= (size_t) n_tasks;
                                }
                                cur = MAX(cur, iqk_act);
                            }
                        }
                        if (node->src[0]->type == GGML_TYPE_IQ4_NL && node->src[1]->type == GGML_TYPE_F32 &&
                                node->src[1]->ne[0] % 32 == 0) {
                            const char * e = getenv("GGML_IQK_IQ4_NL");
                            if (e == NULL || strcmp(e, "0") != 0) {
                                size_t iqk_act = (size_t) (node->src[1]->ne[0]/32) * 36 *
                                    (size_t) (node->src[1]->ne[1]*node->src[1]->ne[2]*node->src[1]->ne[3]);
                                if (node->src[1]->ne[1]*node->src[1]->ne[2]*node->src[1]->ne[3] == 1) {
                                    iqk_act *= n_tasks;
                                }
                                cur = MAX(cur, iqk_act);
                            }
                        }
#endif
                    } break;
                case GGML_OP_MUL_MAT_ID:
                    if (ggml_type_is_exl3(node->src[0]->type)) {
                        cur = ggml_cpu_exl3_work_size(node, n_tasks);
                    } else
                    {
                        cur = 0;
                        const struct ggml_tensor * src0 = node->src[0];
                        const struct ggml_tensor * src1 = node->src[1];
                        const struct ggml_tensor * ids = node->src[2];
                        const enum ggml_type vec_dot_type = type_traits_cpu[src0->type].vec_dot_type;
                        const int n_as = src0->ne[2];
                        // src1
                        if (src1->type != vec_dot_type) {
                            cur += ggml_row_size(vec_dot_type, ggml_nelements(src1)) + sizeof(int64_t);
                            // INF-70 D1: at a single token every thread quantizes the activations
                            // into its own private slice (no internal barrier). Superset of the
                            // runtime predicate: the forward falls back if wsize is short.
                            if (ids->ne[1] == 1) {
                                cur += (size_t) (n_tasks - 1) * ggml_row_size(vec_dot_type, ggml_nelements(src1));
                            }
                        }
                        bool csr = ggml_mmid_csr_enabled();
#if defined(GGML_USE_IQK_MULMAT)
                        // IQK has its own dense map. Keep its original reservation for F32 inputs.
                        const char * iqk = getenv("GGML_IQK");
                        const bool plan_iqk = !use_ref && src1->type == GGML_TYPE_F32 &&
                            (iqk == NULL || strcmp(iqk, "0") != 0);
                        if (plan_iqk && (vec_dot_type == GGML_TYPE_Q8_K || vec_dot_type == GGML_TYPE_Q8_1 ||
                                src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q5_0)) {
                            csr = false;
                        }
#endif
                        cur += ggml_mmid_map_size(n_as, (size_t) ids->ne[0]*ids->ne[1], csr) + 2*sizeof(int64_t);
                        cur += CACHE_LINE_SIZE*n_as + CACHE_LINE_SIZE;
#if defined(GGML_USE_IQK_MULMAT)
                        if (!plan_iqk) {
                            break;
                        }
                        // Option R planner fix: ggml_iqk_try_mul_mat_id carves a Q8_K-sized
                        // activation region (36.5 B / 32) + row counts + row map from wdata and
                        // fell back when that exceeded the Q8_0-sized (34 B / 32) reservation.
                        // Reserve the hook's exact carve (iqk_dispatch.cpp, "Carve wdata"), only
                        // where the route can engage (logical rows = tokens = ids->ne[1]).
                        if (src0->type == GGML_TYPE_Q8_0 && src1->type == GGML_TYPE_F32 &&
                                ids->ne[1] >= ggml_iqk_q8_0_route_min_rows()) {
                            const size_t q8k_act = ggml_type_size(GGML_TYPE_Q8_K) * (size_t) ggml_nelements(src1) /
                                                   (size_t) ggml_blck_size(GGML_TYPE_Q8_K);
                            const size_t iqk_carve = GGML_PAD(q8k_act, sizeof(int64_t)) +
                                GGML_PAD((size_t) n_as * sizeof(int64_t), sizeof(int64_t)) +
                                (size_t) n_as * ids->ne[0] * ids->ne[1] * sizeof(struct mmid_row_mapping);
                            cur = MAX(cur, iqk_carve);
                        }
                        // Q38FN-GEMV2 F1: GGML_IQK_IQ4_NL=1 sends IQ4_NL experts through the same hook. Reserve its
                        // carve; at one token (D1 fast path) every thread needs a private activation slice.
                        if (src0->type == GGML_TYPE_IQ4_NL && src1->type == GGML_TYPE_F32) {
                            const char * e = getenv("GGML_IQK_IQ4_NL");
                            if (e == NULL || strcmp(e, "0") != 0) {
                                const size_t q8k_act = ggml_type_size(GGML_TYPE_Q8_K) * (size_t) ggml_nelements(src1) /
                                                       (size_t) ggml_blck_size(GGML_TYPE_Q8_K);
                                const size_t n_act = ids->ne[1] == 1 ? (size_t) n_tasks : 1;
                                const size_t iqk_carve = n_act * GGML_PAD(q8k_act, sizeof(int64_t)) +
                                    GGML_PAD((size_t) n_as * sizeof(int64_t), sizeof(int64_t)) +
                                    (size_t) n_as * ids->ne[0] * ids->ne[1] * sizeof(struct mmid_row_mapping);
                                cur = MAX(cur, iqk_carve);
                            }
                        }
                        if (src0->type == GGML_TYPE_MXFP4 && src1->type == GGML_TYPE_F32) {
                            const char * e = getenv("GGML_IQK_MXFP4");
                            if (e == NULL || strcmp(e, "0") != 0) {
                                const size_t q8k_act = ggml_type_size(GGML_TYPE_Q8_K) * (size_t) ggml_nelements(src1) /
                                                       (size_t) ggml_blck_size(GGML_TYPE_Q8_K);
                                const size_t n_act = ids->ne[1] == 1 ? (size_t) n_tasks : 1;
                                const size_t iqk_carve = n_act * GGML_PAD(q8k_act, sizeof(int64_t)) +
                                    GGML_PAD((size_t) n_as * sizeof(int64_t), sizeof(int64_t)) +
                                    (size_t) n_as * ids->ne[0] * ids->ne[1] * sizeof(struct mmid_row_mapping);
                                cur = MAX(cur, iqk_carve);
                            }
                        }
                        if (src0->type == GGML_TYPE_Q1_0 && src1->type == GGML_TYPE_F32 && src1->ne[0] % QK1_0 == 0) {
                            const char * e = getenv("GGML_IQK_Q1_0");
                            if (e == NULL || e[0] == '\0' || atoi(e) != 0) {
                                const size_t q8k_act = ggml_type_size(GGML_TYPE_Q8_K) * (size_t) ggml_nelements(src1) /
                                                       (size_t) ggml_blck_size(GGML_TYPE_Q8_K);
                                const size_t n_act = ids->ne[1] == 1 ? (size_t) n_tasks : 1;
                                const size_t iqk_carve = n_act * GGML_PAD(q8k_act, sizeof(int64_t)) +
                                    GGML_PAD((size_t) n_as * sizeof(int64_t), sizeof(int64_t)) +
                                    (size_t) n_as * ids->ne[0] * ids->ne[1] * sizeof(struct mmid_row_mapping);
                                cur = MAX(cur, iqk_carve);
                            }
                        }
                        if (src0->type == GGML_TYPE_NVFP4 && src1->type == GGML_TYPE_F32 && src1->ne[0] % 64 == 0) {
                            const char * e = getenv("GGML_IQK_NVFP4");
                            if (e == NULL || e[0] == '\0' || atoi(e) != 0) {
                                const size_t q8k_act = ggml_type_size(GGML_TYPE_Q8_K) * (size_t) ggml_nelements(src1) /
                                                       (size_t) ggml_blck_size(GGML_TYPE_Q8_K);
                                const size_t n_act = ids->ne[1] == 1 ? (size_t) n_tasks : 1;
                                const size_t iqk_carve = n_act * GGML_PAD(q8k_act, sizeof(int64_t)) +
                                    GGML_PAD((size_t) n_as * sizeof(int64_t), sizeof(int64_t)) +
                                    (size_t) n_as * ids->ne[0] * ids->ne[1] * sizeof(struct mmid_row_mapping);
                                cur = MAX(cur, iqk_carve);
                            }
                        }
                        // OPT-252: GGML_IQK_MOE_COMPACT_ACTIVE_EXPERTS=1 appends an int32[1 + n_as] compact
                        // active-expert list after the iqk carve (multi-token only). cur >= every carve, so
                        // adding it on top covers whichever carve applies. No change when the env is unset.
                        if (ids->ne[1] > 1) {
                            const char * e = getenv("GGML_IQK_MOE_COMPACT_ACTIVE_EXPERTS");
                            if (e == NULL || strcmp(e, "0") != 0) {
                                cur += (size_t) (n_as + 1) * sizeof(int32_t) + sizeof(int64_t);
                            }
                        }
#endif
                    } break;
                case GGML_OP_OUT_PROD:
                    {
                        if (ggml_is_quantized(node->src[0]->type) ||
                            node->src[0]->type == GGML_TYPE_F16) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_SET_ROWS:
                    {
                        if (node->src[0]->type == GGML_TYPE_F16 && node->type != GGML_TYPE_F16) {
                            cur = (ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] + CACHE_LINE_SIZE) * n_tasks;
                        }
                    } break;
                case GGML_OP_SOFT_MAX:
                case GGML_OP_ROPE:
                case GGML_OP_ROPE_BACK:
                    {
                        cur = ggml_type_size(GGML_TYPE_F32) * node->ne[0] * n_tasks;
                    } break;
                case GGML_OP_CONV_TRANSPOSE_1D:
                    {
                        GGML_ASSERT(node->src[0]->ne[3] == 1);
                        GGML_ASSERT(node->src[1]->ne[2] == 1);
                        GGML_ASSERT(node->src[1]->ne[3] == 1);

                        const int64_t ne00 = node->src[0]->ne[0];  // K
                        const int64_t ne01 = node->src[0]->ne[1];  // Cout
                        const int64_t ne02 = node->src[0]->ne[2];  // Cin
                        const int64_t ne10 = node->src[1]->ne[0];  // L
                        const int64_t ne11 = node->src[1]->ne[1];  // Cin

                        if ((node->src[0]->type == GGML_TYPE_F16 ||
                             node->src[0]->type == GGML_TYPE_BF16) &&
                            node->src[1]->type == GGML_TYPE_F32) {
                            cur += sizeof(ggml_fp16_t)*ne00*ne01*ne02;
                            cur += sizeof(ggml_fp16_t)*ne10*ne11;
                        } else if (node->src[0]->type == GGML_TYPE_F32 &&
                                   node->src[1]->type == GGML_TYPE_F32) {
                            cur += sizeof(float)*ne00*ne01*ne02;
                            cur += sizeof(float)*ne10*ne11;
                        } else {
                            GGML_ABORT("fatal error");
                        }
                    } break;
                case GGML_OP_CONV_2D:
                case GGML_OP_CONV_3D:
                    {
                        cur = GGML_IM2COL_WORK_SIZE;
                    } break;
                case GGML_OP_CONV_TRANSPOSE_2D:
                    {
                        const int64_t ne00 = node->src[0]->ne[0]; // W
                        const int64_t ne01 = node->src[0]->ne[1]; // H
                        const int64_t ne02 = node->src[0]->ne[2]; // Channels Out
                        const int64_t ne03 = node->src[0]->ne[3]; // Channels In

                        const int64_t ne10 = node->src[1]->ne[0]; // W
                        const int64_t ne11 = node->src[1]->ne[1]; // H
                        const int64_t ne12 = node->src[1]->ne[2]; // Channels In

                        GGML_ASSERT(node->src[0]->type == GGML_TYPE_F16 || node->src[0]->type == GGML_TYPE_F32);
                        GGML_ASSERT(node->src[1]->type == GGML_TYPE_F32);

                        cur += ggml_type_size(node->src[0]->type) * ne00 * ne01 * ne02 * ne03;
                        cur += ggml_type_size(node->src[0]->type) * ne10 * ne11 * ne12;

                    } break;
                case GGML_OP_ARGMAX:
                    {
                        // Wave 23B: per-thread {float val, int32_t idx} reduction slot (64B padded, zero false sharing).
                        cur += (size_t) 64 * (size_t) n_tasks;
                    } break;
                case GGML_OP_TOP_K:
                    {
                        // [Q38FN-TOPK-SELECT / TOPK-EXACT-V2] reserve 2 int32 per element per task (+ pad)
                        extern int ggml_cpu_topk_exact_enabled(void);
                        cur += (ggml_cpu_topk_select_enabled() || ggml_cpu_topk_exact_enabled())
                            ? sizeof(int32_t)*(2*node->src[0]->ne[0] + CACHE_LINE_SIZE_F32)*n_tasks
                            : sizeof(int32_t)*node->src[0]->ne[0]*n_tasks;
                    } break;
                case GGML_OP_FLASH_ATTN_EXT:
                    {
                        const int64_t neq2 = node->src[0]->ne[2]; // number of query heads
                        const int64_t DK = node->src[1]->ne[0];
                        const int64_t DV = node->src[2]->ne[0];

                        // Tiled flash attention scratch (tile sizes defined in common.h)
                        // Per-thread: Q_q + KQ + mask + VKQ32 + V32 + K_f32 + k_tmp + padding
                        // k_tmp (#33664): only a tiled node (>= GGML_FA_TILE_Q query rows) whose K is neither F16 nor F32
                        const enum ggml_type k_type = node->src[1]->type;
                        const int64_t k_tmp = node->src[0]->ne[1] >= GGML_FA_TILE_Q && k_type != GGML_TYPE_F16 && k_type != GGML_TYPE_F32 ? DK : 0;
                        size_t prefill  = sizeof(float)*(GGML_FA_TILE_Q*DK + 2*GGML_FA_TILE_Q*GGML_FA_TILE_KV + GGML_FA_TILE_Q*DV + GGML_FA_TILE_KV*DV + GGML_FA_TILE_KV*DK + k_tmp)*n_tasks;

                        // Decode path: up to 192 fixed KV chunks (CPU-FA-SPLITKV-NTH-INVARIANT-1), or n_tasks in legacy mode
                        // Per-thread: VKQ accmulator (DV), partial M, partial S + intra-thread scratch for V, Q and VKQ
                        // AKX-ALL-24: under GGML_CPU_FA_SPLIT_KV=1 the split path also takes verify batches of up to
                        // GGML_CPU_FA_SPLIT_KV_MAX_N rows, one partial per (head, row, chunk); sized unconditionally.
                        const int64_t neq1   = node->src[0]->ne[1];
                        const int64_t neq3   = node->src[0]->ne[3];
                        const int64_t nq_tot = neq1 * neq3;
                        const int64_t nrows  = neq2 * ((nq_tot >= 1 && nq_tot <= GGML_CPU_FA_SPLIT_KV_MAX_N) ? nq_tot : 1);
                        size_t n_chunks = MAX(n_tasks, 192);
                        size_t decode   = sizeof(float)*(nrows*n_chunks*(2+DV) + n_tasks*(DK + 2*DV + CACHE_LINE_SIZE_F32));

                        size_t fa_work = MAX(prefill, decode);
#if defined(GGML_IQK_FLASH_ATTENTION)
                        // AKX-ALL-LB4: the iqk kernel uses wdata from offset 0 (K repack, split-KV partials)
                        fa_work = MAX(fa_work, iqk_fa_work_buffer_size(node, n_tasks));
#endif
                        cur += fa_work;
                    } break;
                case GGML_OP_FLASH_ATTN_BACK:
                    {
                        const int64_t    D = node->src[0]->ne[0];
                        const int64_t ne11 = ggml_up(node->src[1]->ne[1], GGML_SOFT_MAX_UNROLL);
                        const int64_t mxDn = MAX(D, ne11) * 2; // *2 because of S and SM in ggml_compute_forward_flash_attn_back
                        if (node->src[1]->type == GGML_TYPE_F32) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        } else if (node->src[1]->type == GGML_TYPE_F16) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        } else if (node->src[1]->type == GGML_TYPE_BF16) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        }
                    } break;

                case GGML_OP_CROSS_ENTROPY_LOSS:
                    {
                        cur = ggml_type_size(node->type)*(n_tasks + node->src[0]->ne[0]*n_tasks);
                    } break;
                case GGML_OP_GATED_DELTA_NET:
                    {
                        const int64_t S_v  = node->src[2]->ne[0];
                        const int64_t K    = ggml_get_op_params_i32(node, 0);
                        const bool    keep = ggml_get_op_params_i32(node, 1) > 0 && ggml_get_op_params_i32(node, 2) != 0;
                        const int64_t per_thread = S_v + (K > 1 || keep ? S_v * S_v : 0);
                        cur = per_thread * sizeof(float) * n_tasks;
                    } break;
                case GGML_OP_COUNT:
                    {
                        GGML_ABORT("fatal error");
                    }
                case GGML_OP_LIGHTNING_INDEXER:
                    {
                        // temp buffer for dequantizing lightning indexer keys
                        const int64_t ne10 = node->src[1]->ne[0];
                        cur += sizeof(float)*ne10*n_tasks;
                    } break;
                default:
                    break;
            }
        }

        if (node->op == GGML_OP_SUM_ROWS && node->type == GGML_TYPE_F32 && ggml_cpu_csa2_softpool_enabled()) {
            cur = MAX(cur, ggml_nbytes(node));   // OPT-24 CSA2-SOFTPOOL staging when the output aliases an input
        }
        work_size = MAX(work_size, cur);
    }

    if (work_size > 0) {
        work_size += CACHE_LINE_SIZE*(n_threads);
    }

    cplan.threadpool      = threadpool;
    cplan.n_threads       = MIN(max_tasks, n_threads);
    cplan.work_size       = work_size;
    cplan.work_data       = NULL;
    cplan.use_ref         = use_ref;
    cplan.disable_rowexact = false;
    cplan.fused_moe_upgate_q8 = false;

    return cplan;
}


struct ggml_cplan ggml_graph_plan(
          const struct ggml_cgraph * cgraph,
                               int   n_threads,
            struct ggml_threadpool * threadpool) {
    return ggml_graph_plan_impl(cgraph, n_threads, threadpool, false);
}

// Try to fuse the current node with subsequent nodes for better performance.
// Returns the number of nodes skipped by fusion (>=1), or 0 if no fusion was applied.
static bool ggml_cpu_disable_fusion = false;  // initialized once in ggml_cpu_init(), read-only afterwards

// AK-Q38FN-CPU-GDNPROJ-FUSE: single-row sibling MUL_MAT fusion, opt-in via GGML_Q38FN_GDNPROJ_FUSE=1
// (default OFF; initialized once in ggml_cpu_init(), read-only afterwards).
static bool ggml_cpu_mm_sibling_fuse = false;
// test witness: fused sibling groups computed since process start (thread 0, once per group)
static uint64_t ggml_cpu_mm_sibling_fuse_calls = 0;

uint64_t ggml_cpu_mm_sibling_fuse_n_calls(void) {
    return ggml_cpu_mm_sibling_fuse_calls;
}

#ifdef GGML_CPU_PROF
// per-op wall-time profiling, profiling build only; enabled via GGML_CPU_PROF=1
//
// INF-70 D0-b/c + B1 extension (2026-09-02):
//   The original profiler timed ONLY thread-0's compute call, which sits BEFORE the graph
//   barrier at the bottom of the node loop -- so it could not see barrier wait or straggler
//   imbalance.  We now take three thread-0 timestamps per node: before compute, after compute,
//   and AFTER the graph barrier.  compute = t1-t0, wall = t2-t0, (wall-compute) = barrier +
//   imbalance.  Sums are kept per op type, per node index (decode graphs are shape-stable, so
//   node index is a stable identity across tokens) and per weight path (dense mul_mat /
//   expert mul_mat_id / lm_head).  Everything is accumulated across graph evaluations and
//   dumped once at exit, so prefill can be excluded with GGML_CPU_PROF_SKIP.
//
// Env:
//   GGML_CPU_PROF            enable (any value)
//   GGML_CPU_PROF_SKIP=N     do not accumulate the first N graph evaluations (prefill/warmup)
//   GGML_CPU_PROF_NODES      dump the node table (ALL nodes, no 260 cap)
//   GGML_CPU_PROF_NODES_FILE path for the node table (default stderr)
//   GGML_CPU_PROF_MM         per-call [mm_prof]/[mmid_prof] in-function lines (very noisy)
static uint64_t ggml_cpu_prof_ns[GGML_OP_COUNT];
static uint64_t ggml_cpu_prof_cnt[GGML_OP_COUNT];
static uint64_t ggml_cpu_prof_wall_ns[GGML_OP_COUNT];
static uint64_t ggml_cpu_prof_t1_cnt[GGML_OP_COUNT];   // nodes of this op with n_tasks == 1
// METH-1 occupancy census: per profiled node invocation, active = min(n_tasks, team) (1 for
// n_tasks==1 / SOLO-collapsed), team = threadpool n_threads.  occ = active/team.
static uint64_t ggml_cpu_prof_active_threads[GGML_OP_COUNT];
static uint64_t ggml_cpu_prof_team_threads[GGML_OP_COUNT];
static uint64_t ggml_cpu_prof_fused_ns = 0;
static uint64_t ggml_cpu_prof_fused_wall_ns = 0;
static uint64_t ggml_cpu_prof_fused_cnt = 0;
static uint64_t ggml_cpu_prof_total_ns = 0;
static uint64_t ggml_cpu_prof_total_wall_ns = 0;
static int      ggml_cpu_prof_enabled = -1;

// per-node-index accumulators (stable across shape-identical decode graphs)
static uint64_t * ggml_cpu_prof_node_ns      = NULL;
static uint64_t * ggml_cpu_prof_node_wall_ns = NULL;
static uint64_t * ggml_cpu_prof_node_cnt     = NULL;
static int        ggml_cpu_prof_node_cap     = 0;

// INF-70 SYNC-1 additions.
//  (a) per-node wall MAX + the eval index it happened on + a spike counter.  A node whose
//      per-token MEAN is huge is either uniformly slow (real structural defect) or was hit
//      once by a multi-ms stall that the mean amortised (artefact).  max/argmax separates them.
//  (b) optional per-(node,thread) compute accumulation (GGML_CPU_PROF_THREADS=1).  thread 0's
//      compute is not the node's compute: dead = wall(t0) - compute(t0) mixes the barrier with
//      straggler imbalance.  With per-thread compute we can split it:
//         imbalance = max_over_threads(compute) - mean_over_threads(compute)
//         barrier   = wall(t0) - max_over_threads(compute)   (approx; ignores t0 skew)
static uint64_t * ggml_cpu_prof_node_wall_max  = NULL;   // us
static uint64_t * ggml_cpu_prof_node_wall_max_ev = NULL; // accumulated-eval index of the max
static uint64_t * ggml_cpu_prof_node_spikes    = NULL;   // evals with wall > spike threshold
static uint64_t * ggml_cpu_prof_nt_ns          = NULL;   // [node*nth + ith] compute us
static int        ggml_cpu_prof_nt_nth         = 0;
static int        ggml_cpu_prof_threads        = -1;
static int        ggml_cpu_prof_spike_us       = -1;

static int ggml_cpu_prof_threads_on(void) {
    if (ggml_cpu_prof_threads < 0) {
        ggml_cpu_prof_threads = getenv("GGML_CPU_PROF_THREADS") != NULL ? 1 : 0;
    }
    return ggml_cpu_prof_threads;
}
// SYNC-1: with speculative decoding two graph SHAPES interleave (the ~144-node MTP draft graph
// and the trunk graph at batch 1+n_draft).  Per-node-index accumulators are only meaningful
// within one shape, so GGML_CPU_PROF_NNODES_EQ=N restricts accumulation to graphs of exactly
// N nodes.  The per-eval "[cpu_prof] graph_eval" stderr line still reports every shape seen.
static int ggml_cpu_prof_nnodes_eq  = -2;
static int ggml_cpu_prof_nnodes_min = -2;
static int ggml_cpu_prof_nnodes_max = -2;
static int ggml_cpu_prof_envint(const char * name, int * cache, int dflt) {
    if (*cache == -2) {
        const char * e = getenv(name);
        *cache = e ? atoi(e) : dflt;
    }
    return *cache;
}
// true if this graph's shape passes the accumulate filter
static int ggml_cpu_prof_shape_ok(int n_nodes) {
    const int eq = ggml_cpu_prof_envint("GGML_CPU_PROF_NNODES_EQ",  &ggml_cpu_prof_nnodes_eq,  -1);
    const int lo = ggml_cpu_prof_envint("GGML_CPU_PROF_NNODES_MIN", &ggml_cpu_prof_nnodes_min, -1);
    const int hi = ggml_cpu_prof_envint("GGML_CPU_PROF_NNODES_MAX", &ggml_cpu_prof_nnodes_max, -1);
    if (eq >= 0 && n_nodes != eq) return 0;
    if (lo >= 0 && n_nodes <  lo) return 0;
    if (hi >= 0 && n_nodes >  hi) return 0;
    return 1;
}
static int ggml_cpu_prof_spike_thresh(void) {
    if (ggml_cpu_prof_spike_us < 0) {
        const char * e = getenv("GGML_CPU_PROF_SPIKE_US");
        ggml_cpu_prof_spike_us = e ? atoi(e) : 500;
    }
    return ggml_cpu_prof_spike_us;
}

// weight-path totals: 0 = dense mul_mat, 1 = expert mul_mat_id, 2 = lm_head mul_mat
#define GGML_CPU_PROF_NPATH 3
static uint64_t ggml_cpu_prof_path_ns[GGML_CPU_PROF_NPATH];
static uint64_t ggml_cpu_prof_path_wall_ns[GGML_CPU_PROF_NPATH];
static uint64_t ggml_cpu_prof_path_bytes[GGML_CPU_PROF_NPATH];
static uint64_t ggml_cpu_prof_path_cnt[GGML_CPU_PROF_NPATH];

// INF-70 C2: the atexit dump must NEVER dereference the cgraph -- by then llama_free has
// released the sched's context and the tensors are freed memory (this is the campaign's
// "post-compute dump of freed memory" failure class, and it did segfault the first run).
// Snapshot everything the dump needs, once, at setup time.
struct ggml_cpu_prof_meta {
    int     op;
    int     s0_type;
    int64_t s0_ne[3];
    int64_t ne[3];
    char    name[GGML_MAX_NAME];
    // DS41-C4: a synthesized label for nodes whose own name is useless.  See
    // ggml_cpu_prof_name_is_opaque() and ggml_cpu_prof_snapshot_meta().
    char    label[GGML_MAX_NAME + 24];
};
static struct ggml_cpu_prof_meta * ggml_cpu_prof_meta = NULL;
static int                         ggml_cpu_prof_meta_n = 0;
// Wave26 P1: per-node rows are only meaningful for graphs shaped like the snapshot graph.
// Without this, node index i of EVERY graph (main + MTP) was summed under the snapshot's
// node-i label (e.g. a 35-node MTP RESHAPE reported 26 us). GGML_CPU_PROF_NODE_ALIAS=1 restores old behavior.
static int                         ggml_cpu_prof_node_match = 1;

static uint64_t ggml_cpu_prof_graph_idx     = 0; static void ggml_cpu_prof_eval_open(const struct ggml_cgraph * cgraph, uint64_t gi, int nth, int acc); static int64_t ggml_cpu_prof_eval_t_last = 0;   // graph evaluations seen; AKX-ALL-LB3.2a per-eval record: see end of file
static uint64_t ggml_cpu_prof_graphs_acc    = 0;   // graph evaluations accumulated
static int      ggml_cpu_prof_skip          = -1;
static int      ggml_cpu_prof_nodes_written = 0;
static int      ggml_cpu_prof_atexit_done   = 0;
static int ggml_cpu_prof_last_nnodes = 0;
static int ggml_cpu_prof_last_nth    = 0;

// DS41-C4: verbosity gate for the per-eval stderr line (see its use site).
static int ggml_cpu_prof_verbose = -1;
static int ggml_cpu_prof_verbose_on(void) {
    if (ggml_cpu_prof_verbose < 0) {
        ggml_cpu_prof_verbose = getenv("GGML_CPU_PROF_VERBOSE") != NULL ? 1 : 0;
    }
    return ggml_cpu_prof_verbose;
}

// DS41-C4: shape census.  Per-node-index accumulators are only meaningful within ONE graph
// shape, and with speculative decoding at least two shapes interleave (draft and trunk).  The
// census records every shape SEEN and how many evals of it were ACCUMULATED, so a reader can
// see at a glance that the node table describes one shape and how much of the run it covers.
// Thread 0 only, at graph start, outside compute.
#define GGML_CPU_PROF_NSHAPE 16
static int      ggml_cpu_prof_shape_nn[GGML_CPU_PROF_NSHAPE];
static uint64_t ggml_cpu_prof_shape_seen_cnt[GGML_CPU_PROF_NSHAPE];
static uint64_t ggml_cpu_prof_shape_acc_cnt[GGML_CPU_PROF_NSHAPE];
static int      ggml_cpu_prof_shape_n = 0;
static void ggml_cpu_prof_shape_seen(int n_nodes, int acc) {
    for (int i = 0; i < ggml_cpu_prof_shape_n; i++) {
        if (ggml_cpu_prof_shape_nn[i] == n_nodes) {
            ggml_cpu_prof_shape_seen_cnt[i]++;
            if (acc) ggml_cpu_prof_shape_acc_cnt[i]++;
            return;
        }
    }
    if (ggml_cpu_prof_shape_n < GGML_CPU_PROF_NSHAPE) {
        const int i = ggml_cpu_prof_shape_n++;
        ggml_cpu_prof_shape_nn[i]       = n_nodes;
        ggml_cpu_prof_shape_seen_cnt[i] = 1;
        ggml_cpu_prof_shape_acc_cnt[i]  = acc ? 1 : 0;
    }
}

// lm_head identification: the MUL_MAT whose src0 has ne[1] == the vocab size.  We do not
// hardcode 248320: the widest MUL_MAT src0 ne[1] in the graph is the output projection.
static int64_t ggml_cpu_prof_lm_head_ne1 = 0;

static bool ggml_cpu_prof_is_enabled(void) {
    if (ggml_cpu_prof_enabled < 0) {
        ggml_cpu_prof_enabled = getenv("GGML_CPU_PROF") != NULL ? 1 : 0;
    }
    return ggml_cpu_prof_enabled != 0;
}

static void ggml_cpu_prof_reset(void) __attribute__((unused));
static void ggml_cpu_prof_reset(void) {
    memset(ggml_cpu_prof_ns, 0, sizeof(ggml_cpu_prof_ns));
    memset(ggml_cpu_prof_cnt, 0, sizeof(ggml_cpu_prof_cnt));
    memset(ggml_cpu_prof_wall_ns, 0, sizeof(ggml_cpu_prof_wall_ns));
    memset(ggml_cpu_prof_t1_cnt, 0, sizeof(ggml_cpu_prof_t1_cnt));
    memset(ggml_cpu_prof_active_threads, 0, sizeof(ggml_cpu_prof_active_threads));
    memset(ggml_cpu_prof_team_threads, 0, sizeof(ggml_cpu_prof_team_threads));
    memset(ggml_cpu_prof_path_ns, 0, sizeof(ggml_cpu_prof_path_ns));
    memset(ggml_cpu_prof_path_wall_ns, 0, sizeof(ggml_cpu_prof_path_wall_ns));
    memset(ggml_cpu_prof_path_bytes, 0, sizeof(ggml_cpu_prof_path_bytes));
    memset(ggml_cpu_prof_path_cnt, 0, sizeof(ggml_cpu_prof_path_cnt));
    if (ggml_cpu_prof_node_cap > 0) {
        memset(ggml_cpu_prof_node_ns,      0, ggml_cpu_prof_node_cap*sizeof(uint64_t));
        memset(ggml_cpu_prof_node_wall_ns, 0, ggml_cpu_prof_node_cap*sizeof(uint64_t));
        memset(ggml_cpu_prof_node_cnt,     0, ggml_cpu_prof_node_cap*sizeof(uint64_t));
    }
    ggml_cpu_prof_fused_ns = 0;
    ggml_cpu_prof_fused_wall_ns = 0;
    ggml_cpu_prof_fused_cnt = 0;
    ggml_cpu_prof_total_ns = 0;
    ggml_cpu_prof_total_wall_ns = 0;
    ggml_cpu_prof_graphs_acc = 0;
}

static int ggml_cpu_prof_skip_graphs(void) {
    if (ggml_cpu_prof_skip < 0) {
        const char * e = getenv("GGML_CPU_PROF_SKIP");
        ggml_cpu_prof_skip = e ? atoi(e) : 0;
    }
    return ggml_cpu_prof_skip;
}

static void ggml_cpu_prof_ensure_nodes(int n) {
    if (n <= ggml_cpu_prof_node_cap) {
        return;
    }
    const int cap = n;
    ggml_cpu_prof_node_ns      = (uint64_t *) realloc(ggml_cpu_prof_node_ns,      cap*sizeof(uint64_t));
    ggml_cpu_prof_node_wall_ns = (uint64_t *) realloc(ggml_cpu_prof_node_wall_ns, cap*sizeof(uint64_t));
    ggml_cpu_prof_node_cnt     = (uint64_t *) realloc(ggml_cpu_prof_node_cnt,     cap*sizeof(uint64_t));
    memset(ggml_cpu_prof_node_ns      + ggml_cpu_prof_node_cap, 0, (cap - ggml_cpu_prof_node_cap)*sizeof(uint64_t));
    memset(ggml_cpu_prof_node_wall_ns + ggml_cpu_prof_node_cap, 0, (cap - ggml_cpu_prof_node_cap)*sizeof(uint64_t));
    memset(ggml_cpu_prof_node_cnt     + ggml_cpu_prof_node_cap, 0, (cap - ggml_cpu_prof_node_cap)*sizeof(uint64_t));
    ggml_cpu_prof_node_wall_max    = (uint64_t *) realloc(ggml_cpu_prof_node_wall_max,    cap*sizeof(uint64_t));
    ggml_cpu_prof_node_wall_max_ev = (uint64_t *) realloc(ggml_cpu_prof_node_wall_max_ev, cap*sizeof(uint64_t));
    ggml_cpu_prof_node_spikes      = (uint64_t *) realloc(ggml_cpu_prof_node_spikes,      cap*sizeof(uint64_t));
    memset(ggml_cpu_prof_node_wall_max    + ggml_cpu_prof_node_cap, 0, (cap - ggml_cpu_prof_node_cap)*sizeof(uint64_t));
    memset(ggml_cpu_prof_node_wall_max_ev + ggml_cpu_prof_node_cap, 0, (cap - ggml_cpu_prof_node_cap)*sizeof(uint64_t));
    memset(ggml_cpu_prof_node_spikes      + ggml_cpu_prof_node_cap, 0, (cap - ggml_cpu_prof_node_cap)*sizeof(uint64_t));
    ggml_cpu_prof_node_cap = cap;
}

// per-(node,thread) compute accumulator; allocated once, thread 0 only, before any use
static void ggml_cpu_prof_ensure_nt(int n_nodes, int nth) {
    if (!ggml_cpu_prof_threads_on() || ggml_cpu_prof_nt_ns != NULL) {
        return;
    }
    ggml_cpu_prof_nt_nth = nth;
    ggml_cpu_prof_nt_ns  = (uint64_t *) calloc((size_t) n_nodes * (size_t) nth, sizeof(uint64_t));
}

// DS41-C4: a node's OWN name is not enough to identify it.
//
// Measured on the DeepSeek-V4.1 graph: the hottest nodes in several stages carry no usable
// name.  ggml only names a tensor when the model code calls cb()/ggml_set_name; everything else
// is either empty ("") or a name ggml derived from its source ("x (permuted) (cont)"), which is
// neither unique nor informative.  Whole stages are affected -- the fused hyper-connection ops,
// the flash-attention node, every KV-cache cpy/get_rows/set_rows, the candidate-block max-pool
// chain, and the entire DSpark Markov and confidence head.  Worse, names COLLIDE: llama.cpp's
// build_norm() names every RMS_NORM it makes "norm", so a layer has 4-7 nodes called "norm-14",
// and build_v41_compressed_kv_from_state names three different tensors "comp_latent-<il>".
//
// The accumulators are keyed by node INDEX, so none of this loses a measurement -- but a reader
// (or an AutoKernel planner) cannot tell what an unnamed hot node IS.  So each node also gets a
// label: its own name when that name is usable, otherwise the nearest preceding usable name
// plus the distance to it, e.g. "after:ffn_norm-14+3".  That localizes an anonymous node to the
// stage it belongs to without the profiler needing to know anything about the model.
//
// Cost: once per process, at the meta snapshot.  Zero per-token cost.
static int ggml_cpu_prof_name_is_opaque(const char * nm) {
    if (nm == NULL || nm[0] == '\0') {
        return 1;
    }
    // ggml's derived names all end in a parenthesised suffix: "(view)", "(cont)", "(permuted)",
    // "(reshaped)", "(transposed)", "(copy)".  They carry no identity of their own.
    const size_t n = strlen(nm);
    if (n > 0 && nm[n-1] == ')') {
        return 1;
    }
    return 0;
}

static void ggml_cpu_prof_snapshot_meta(const struct ggml_cgraph * cgraph) {
    free(ggml_cpu_prof_meta);
    ggml_cpu_prof_meta   = (struct ggml_cpu_prof_meta *) calloc(cgraph->n_nodes, sizeof(struct ggml_cpu_prof_meta));
    ggml_cpu_prof_meta_n = ggml_cpu_prof_meta ? cgraph->n_nodes : 0;
    for (int i = 0; i < ggml_cpu_prof_meta_n; i++) {
        const struct ggml_tensor * nd = cgraph->nodes[i];
        const struct ggml_tensor * s0 = nd->src[0];
        struct ggml_cpu_prof_meta * m = &ggml_cpu_prof_meta[i];
        m->op      = (int) nd->op;
        m->s0_type = s0 ? (int) s0->type : -1;
        for (int k = 0; k < 3; k++) {
            m->s0_ne[k] = s0 ? s0->ne[k] : 0;
            m->ne[k]    = nd->ne[k];
        }
        snprintf(m->name, sizeof(m->name), "%s", nd->name);
    }

    // second pass: synthesize a label for every node whose own name is opaque
    for (int i = 0; i < ggml_cpu_prof_meta_n; i++) {
        struct ggml_cpu_prof_meta * m = &ggml_cpu_prof_meta[i];
        if (!ggml_cpu_prof_name_is_opaque(m->name)) {
            snprintf(m->label, sizeof(m->label), "%s", m->name);
            continue;
        }
        int anchor = -1;
        for (int j = i - 1; j >= 0; j--) {
            if (!ggml_cpu_prof_name_is_opaque(ggml_cpu_prof_meta[j].name)) {
                anchor = j;
                break;
            }
        }
        if (anchor >= 0) {
            snprintf(m->label, sizeof(m->label), "after:%s+%d", ggml_cpu_prof_meta[anchor].name, i - anchor);
        } else {
            snprintf(m->label, sizeof(m->label), "anon:%s@%d", ggml_op_name((enum ggml_op) m->op), i);
        }
    }
}

// bytes of weight streamed by one node, 0 for ops that do not stream a weight slab
static uint64_t ggml_cpu_prof_node_bytes(const struct ggml_tensor * node) {
    if (node->op == GGML_OP_MUL_MAT) {
        return (uint64_t) ggml_nbytes(node->src[0]);
    }
    if (node->op == GGML_OP_MUL_MAT_ID) {
        const struct ggml_tensor * ids = node->src[2];
        if (!ids) {
            return 0;
        }
        // only the used experts' slabs are touched: n_expert_used * n_tokens * nb02
        return (uint64_t) ids->ne[0] * (uint64_t) ids->ne[1] * (uint64_t) node->src[0]->nb[2];
    }
    return 0;
}

// path index for a node, or -1
static int ggml_cpu_prof_node_path(const struct ggml_tensor * node) {
    if (node->op == GGML_OP_MUL_MAT_ID) {
        return 1;
    }
    if (node->op == GGML_OP_MUL_MAT) {
        if (ggml_cpu_prof_lm_head_ne1 != 0 && node->src[0]->ne[1] == ggml_cpu_prof_lm_head_ne1) {
            return 2;
        }
        return 0;
    }
    return -1;
}

static void ggml_cpu_prof_write_nodes(const struct ggml_cgraph * cgraph, int n_threads, bool use_ref) {
    if (getenv("GGML_CPU_PROF_NODES") == NULL || ggml_cpu_prof_nodes_written) {
        return;
    }
    ggml_cpu_prof_nodes_written = 1;

    const char * path = getenv("GGML_CPU_PROF_NODES_FILE");
    FILE * f = stderr;
    if (path) {
        f = fopen(path, "w");
        if (!f) { f = stderr; }
    }

    fprintf(f, "# INF-70 node table: one line per graph node, n_nodes=%d n_threads=%d\n", cgraph->n_nodes, n_threads);
    fprintf(f, "# idx\top\tempty\tcompute\tn_tasks\tdst_type\tdst_ne\t"
               "src0_op\tsrc0_type\tsrc0_ne\tsrc0_view\tsrc0_cont\t"
               "src1_op\tsrc1_type\tsrc1_ne\tsrc1_view\tsrc1_cont\t"
               "src2_ne0\tsrc2_ne1\tbytes\tname\n");
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const struct ggml_tensor * n = cgraph->nodes[i];
        const struct ggml_tensor * s0 = n->src[0];
        const struct ggml_tensor * s1 = n->src[1];
        const struct ggml_tensor * s2 = n->src[2];
        const int empty   = ggml_op_is_empty(n->op) ? 1 : 0;
        const int compute = (n->flags & GGML_TENSOR_FLAG_COMPUTE) ? 1 : 0;
        fprintf(f,
            "%d\t%s\t%d\t%d\t%d\t%s\t%lld,%lld,%lld,%lld\t"
            "%s\t%s\t%lld,%lld,%lld,%lld\t%d\t%d\t"
            "%s\t%s\t%lld,%lld,%lld,%lld\t%d\t%d\t"
            "%lld\t%lld\t%llu\t%s\n",
            i, ggml_op_name(n->op), empty, compute,
            ggml_get_n_tasks((struct ggml_tensor *) n, n_threads, use_ref),
            ggml_type_name(n->type),
            (long long) n->ne[0], (long long) n->ne[1], (long long) n->ne[2], (long long) n->ne[3],
            s0 ? ggml_op_name(s0->op) : "-", s0 ? ggml_type_name(s0->type) : "-",
            s0 ? (long long) s0->ne[0] : 0, s0 ? (long long) s0->ne[1] : 0,
            s0 ? (long long) s0->ne[2] : 0, s0 ? (long long) s0->ne[3] : 0,
            s0 ? (s0->view_src != NULL) : 0, s0 ? ggml_is_contiguous(s0) : 0,
            s1 ? ggml_op_name(s1->op) : "-", s1 ? ggml_type_name(s1->type) : "-",
            s1 ? (long long) s1->ne[0] : 0, s1 ? (long long) s1->ne[1] : 0,
            s1 ? (long long) s1->ne[2] : 0, s1 ? (long long) s1->ne[3] : 0,
            s1 ? (s1->view_src != NULL) : 0, s1 ? ggml_is_contiguous(s1) : 0,
            s2 ? (long long) s2->ne[0] : 0, s2 ? (long long) s2->ne[1] : 0,
            (unsigned long long) ggml_cpu_prof_node_bytes(n),
            n->name);
    }
    fflush(f);
    if (f != stderr) {
        fclose(f);
    }
}

// DS41-C4: machine-readable per-run dump.
//
// The stderr OPTABLE/PATHTABLE/NODETABLE are for a human reading a terminal.  An AutoKernel
// planner/critic loop needs a file it can parse without scraping a log that is interleaved with
// llama-server output, so GGML_CPU_PROF_JSON_FILE writes ONE json object per process, at exit,
// carrying exactly the same accumulators.
//
// Everything is per accumulated graph evaluation unless the key says otherwise.  Times are
// microseconds (ggml_time_us).  "wall" includes this node's barrier wait and straggler
// imbalance as seen by thread 0; "compute" is thread 0's own compute call.  Their difference is
// reported as "dead_us" and is NOT a per-node property -- it is where the thread-0 view charges
// imbalance created by other nodes' stragglers.
//
// Node identity is the node INDEX, which is stable only within one graph shape; "shapes" says
// which shapes were seen and which were accumulated, so a reader can tell whether the node
// table describes the whole run or one arm of it.
static void ggml_cpu_prof_json_escape(FILE * f, const char * str) {
    for (const char * c = str; *c; c++) {
        switch (*c) {
            case '"':  fputs("\\\"", f); break;
            case '\\': fputs("\\\\", f); break;
            case '\n': fputs("\\n",  f); break;
            case '\r': fputs("\\r",  f); break;
            case '\t': fputs("\\t",  f); break;
            default:
                if ((unsigned char) *c < 0x20) {
                    fprintf(f, "\\u%04x", (unsigned) (unsigned char) *c);
                } else {
                    fputc(*c, f);
                }
        }
    }
}

static void ggml_cpu_prof_write_json(void) {
    const char * path = getenv("GGML_CPU_PROF_JSON_FILE");
    if (!path) {
        return;
    }
    const uint64_t G = ggml_cpu_prof_graphs_acc;
    if (G == 0) {
        return;
    }
    FILE * f = fopen(path, "w");
    if (!f) {
        fprintf(stderr, "[cpu_prof] could not open GGML_CPU_PROF_JSON_FILE=%s\n", path);
        return;
    }
    const double g = (double) G;

    fprintf(f, "{\n");
    fprintf(f, "  \"schema\": \"ggml-cpu-prof/1\",\n");
    fprintf(f, "  \"units\": {\"time\": \"us\", \"per\": \"accumulated_graph_eval\"},\n");
    fprintf(f, "  \"graph_evals_seen\": %llu,\n",        (unsigned long long) ggml_cpu_prof_graph_idx);
    fprintf(f, "  \"graph_evals_accumulated\": %llu,\n", (unsigned long long) G);
    fprintf(f, "  \"skip_graphs\": %d,\n",               ggml_cpu_prof_skip_graphs());
    fprintf(f, "  \"n_nodes\": %d,\n",                   ggml_cpu_prof_last_nnodes);
    fprintf(f, "  \"n_threads\": %d,\n",                 ggml_cpu_prof_last_nth);
    fprintf(f, "  \"per_thread_compute\": %s,\n",        ggml_cpu_prof_nt_ns ? "true" : "false");
    fprintf(f, "  \"total_compute_us\": %.3f,\n",        ggml_cpu_prof_total_ns/g);
    fprintf(f, "  \"total_wall_us\": %.3f,\n",           ggml_cpu_prof_total_wall_ns/g);
    fprintf(f, "  \"barriers\": %.3f,\n",                ggml_cpu_prof_barriers/g);
    fprintf(f, "  \"solo_runs\": %.3f,\n",               ggml_cpu_prof_solo_runs/g);
    fprintf(f, "  \"solo_nodes\": %.3f,\n",              ggml_cpu_prof_solo_nodes/g);
    fprintf(f, "  \"empty_skipped\": %.3f,\n",           ggml_cpu_prof_empty_skipped/g);
    fprintf(f, "  \"fused\": {\"count\": %.3f, \"compute_us\": %.3f, \"wall_us\": %.3f},\n",
            ggml_cpu_prof_fused_cnt/g, ggml_cpu_prof_fused_ns/g, ggml_cpu_prof_fused_wall_ns/g);

    fprintf(f, "  \"shapes\": [");
    for (int i = 0; i < ggml_cpu_prof_shape_n; i++) {
        fprintf(f, "%s\n    {\"n_nodes\": %d, \"seen\": %llu, \"accumulated\": %llu}",
                i ? "," : "", ggml_cpu_prof_shape_nn[i],
                (unsigned long long) ggml_cpu_prof_shape_seen_cnt[i],
                (unsigned long long) ggml_cpu_prof_shape_acc_cnt[i]);
    }
    fprintf(f, "\n  ],\n");

    fprintf(f, "  \"ops\": [");
    {
        int first = 1;
        for (int i = 0; i < GGML_OP_COUNT; i++) {
            if (ggml_cpu_prof_cnt[i] == 0) {
                continue;
            }
            const double pctw = ggml_cpu_prof_total_wall_ns ? 100.0*ggml_cpu_prof_wall_ns[i]/ggml_cpu_prof_total_wall_ns : 0.0;
            const double occ  = ggml_cpu_prof_team_threads[i] ? (double) ggml_cpu_prof_active_threads[i]/ggml_cpu_prof_team_threads[i] : 1.0;
            fprintf(f, "%s\n    {\"op\": \"%s\", \"count\": %.3f, \"compute_us\": %.3f, "
                       "\"wall_us\": %.3f, \"pct_wall\": %.4f, \"n_tasks1_count\": %.3f, "
                       "\"active_threads\": %.3f, \"team_threads\": %.3f, \"occ_pct\": %.4f, \"occ_loss_pct\": %.4f}",
                    first ? "" : ",", ggml_op_name((enum ggml_op) i),
                    ggml_cpu_prof_cnt[i]/g, ggml_cpu_prof_ns[i]/g, ggml_cpu_prof_wall_ns[i]/g,
                    pctw,
                    ggml_cpu_prof_t1_cnt[i]/g,
                    ggml_cpu_prof_active_threads[i]/g, ggml_cpu_prof_team_threads[i]/g,
                    100.0*occ, (1.0 - occ)*pctw);
            first = 0;
        }
    }
    fprintf(f, "\n  ],\n");

    fprintf(f, "  \"paths\": [");
    {
        static const char * pname[GGML_CPU_PROF_NPATH] = { "dense_mul_mat", "expert_mul_mat_id", "lm_head" };
        int first = 1;
        for (int i = 0; i < GGML_CPU_PROF_NPATH; i++) {
            if (ggml_cpu_prof_path_cnt[i] == 0) {
                continue;
            }
            const double bytes = ggml_cpu_prof_path_bytes[i]/g;
            const double cus   = ggml_cpu_prof_path_ns[i]/g;
            const double wus   = ggml_cpu_prof_path_wall_ns[i]/g;
            fprintf(f, "%s\n    {\"path\": \"%s\", \"calls\": %.3f, \"compute_us\": %.3f, "
                       "\"wall_us\": %.3f, \"bytes\": %.0f, \"GBs_on_compute\": %.3f, \"GBs_on_wall\": %.3f}",
                    first ? "" : ",", pname[i], ggml_cpu_prof_path_cnt[i]/g, cus, wus, bytes,
                    cus > 0 ? bytes/1e3/cus : 0.0, wus > 0 ? bytes/1e3/wus : 0.0);
            first = 0;
        }
    }
    fprintf(f, "\n  ],\n");

    fprintf(f, "  \"nodes\": [");
    if (ggml_cpu_prof_meta_n > 0 && ggml_cpu_prof_node_cap > 0) {
        const int n = ggml_cpu_prof_meta_n < ggml_cpu_prof_node_cap ? ggml_cpu_prof_meta_n : ggml_cpu_prof_node_cap;
        int first = 1;
        for (int i = 0; i < n; i++) {
            if (ggml_cpu_prof_node_cnt[i] == 0) {
                continue;
            }
            const struct ggml_cpu_prof_meta * md = &ggml_cpu_prof_meta[i];
            double thr_max = 0, thr_mean = 0, thr_min = 0;
            if (ggml_cpu_prof_nt_ns && ggml_cpu_prof_nt_nth > 0) {
                const uint64_t * row = &ggml_cpu_prof_nt_ns[(size_t) i * (size_t) ggml_cpu_prof_nt_nth];
                uint64_t mx = 0, mn = UINT64_MAX, sm = 0;
                for (int t = 0; t < ggml_cpu_prof_nt_nth; t++) {
                    if (row[t] > mx) mx = row[t];
                    if (row[t] < mn) mn = row[t];
                    sm += row[t];
                }
                const double gg = (double) ggml_cpu_prof_node_cnt[i];
                thr_max  = mx/gg;
                thr_min  = (mn == UINT64_MAX ? 0 : mn)/gg;
                thr_mean = (double) sm / (double) ggml_cpu_prof_nt_nth / gg;
            }
            fprintf(f, "%s\n    {\"idx\": %d, \"op\": \"%s\", \"name\": \"", first ? "" : ",",
                    i, ggml_op_name((enum ggml_op) md->op));
            ggml_cpu_prof_json_escape(f, md->name);
            fprintf(f, "\", \"label\": \"");
            ggml_cpu_prof_json_escape(f, md->label);
            fprintf(f, "\", \"src0_type\": \"%s\", \"src0_ne\": [%lld,%lld,%lld], "
                       "\"dst_ne\": [%lld,%lld,%lld], \"compute_us\": %.3f, \"wall_us\": %.3f, "
                       "\"dead_us\": %.3f, \"evals\": %llu, \"wall_max_us\": %llu, "
                       "\"wall_max_eval\": %llu, \"spikes\": %llu, "
                       "\"thr_max_us\": %.3f, \"thr_mean_us\": %.3f, \"thr_min_us\": %.3f}",
                    md->s0_type >= 0 ? ggml_type_name((enum ggml_type) md->s0_type) : "-",
                    (long long) md->s0_ne[0], (long long) md->s0_ne[1], (long long) md->s0_ne[2],
                    (long long) md->ne[0], (long long) md->ne[1], (long long) md->ne[2],
                    ggml_cpu_prof_node_ns[i]/g, ggml_cpu_prof_node_wall_ns[i]/g,
                    (double)(ggml_cpu_prof_node_wall_ns[i] - ggml_cpu_prof_node_ns[i])/g,
                    (unsigned long long) ggml_cpu_prof_node_cnt[i],
                    (unsigned long long) ggml_cpu_prof_node_wall_max[i],
                    (unsigned long long) ggml_cpu_prof_node_wall_max_ev[i],
                    (unsigned long long) ggml_cpu_prof_node_spikes[i],
                    thr_max, thr_mean, thr_min);
            first = 0;
        }
    }
    fprintf(f, "\n  ]\n}\n");
    fclose(f);
    fprintf(stderr, "[cpu_prof] wrote %s\n", path);
}

static void ggml_cpu_prof_dump(void) {
    const uint64_t G = ggml_cpu_prof_graphs_acc;
    if (G == 0 || ggml_cpu_prof_total_wall_ns == 0) {
        return;
    }
    const double g = (double) G;

    fprintf(stderr, "\n[cpu_prof] ==== INF-70 profile: %llu graph evals accumulated (skipped first %d) ====\n",
            (unsigned long long) G, ggml_cpu_prof_skip_graphs());
    fprintf(stderr, "[cpu_prof] per graph eval: thread0_compute %.3f ms | wall(compute+barrier) %.3f ms | n_nodes %d\n",
            ggml_cpu_prof_total_ns/1e3/g, ggml_cpu_prof_total_wall_ns/1e3/g,
            ggml_cpu_prof_last_nnodes);
    fprintf(stderr, "[cpu_prof] fused (RMS_NORM+MUL): %.1f ops/eval  compute %.3f ms  wall %.3f ms\n",
            ggml_cpu_prof_fused_cnt/g, ggml_cpu_prof_fused_ns/1e3/g, ggml_cpu_prof_fused_wall_ns/1e3/g);
    fprintf(stderr, "[cpu_prof] SOLO (INF-70 SYNC-2): %.1f runs/eval covering %.1f nodes/eval\n",
            ggml_cpu_prof_solo_runs/g, ggml_cpu_prof_solo_nodes/g);
    fprintf(stderr, "[cpu_prof] EMPTY-SKIP (INF-70 SYNC-2): %.1f zero-element nodes+barriers dropped/eval\n",
            ggml_cpu_prof_empty_skipped/g);
    fprintf(stderr, "[cpu_prof] SYNC measured ggml_barrier() calls per graph eval: %.1f\n",
            ggml_cpu_prof_barriers/g);

    // ---- per op type, sorted by wall ----
    struct { int op; uint64_t ns; uint64_t wall; uint64_t cnt; uint64_t t1; uint64_t act; uint64_t team; } rows[GGML_OP_COUNT];
    int n_rows = 0;
    for (int i = 0; i < GGML_OP_COUNT; i++) {
        if (ggml_cpu_prof_cnt[i] > 0) {
            rows[n_rows].op   = i;
            rows[n_rows].ns   = ggml_cpu_prof_ns[i];
            rows[n_rows].wall = ggml_cpu_prof_wall_ns[i];
            rows[n_rows].cnt  = ggml_cpu_prof_cnt[i];
            rows[n_rows].t1   = ggml_cpu_prof_t1_cnt[i];
            rows[n_rows].act  = ggml_cpu_prof_active_threads[i];
            rows[n_rows].team = ggml_cpu_prof_team_threads[i];
            n_rows++;
        }
    }
    for (int i = 0; i < n_rows; i++) {
        for (int j = i + 1; j < n_rows; j++) {
            if (rows[j].wall > rows[i].wall) {
                typeof(rows[0]) tmp = rows[i]; rows[i] = rows[j]; rows[j] = tmp;
            }
        }
    }
    fprintf(stderr, "[cpu_prof] OPTABLE\top\tcount_per_eval\tcompute_ms\twall_ms\tdelta_ms\tpct_wall\tn_tasks1_count\tavg_wall_us\tactive_threads\tteam_threads\tocc_pct\tocc_loss_pct\n");
    for (int i = 0; i < n_rows; i++) {
        const double pctw = ggml_cpu_prof_total_wall_ns ? 100.0*rows[i].wall/ggml_cpu_prof_total_wall_ns : 0.0;
        const double occ  = rows[i].team ? (double) rows[i].act/rows[i].team : 1.0;
        fprintf(stderr, "[cpu_prof] OPROW\t%s\t%.1f\t%.4f\t%.4f\t%.4f\t%.2f\t%.1f\t%.2f\t%.1f\t%.1f\t%.2f\t%.4f\n",
                ggml_op_name(rows[i].op), rows[i].cnt/g,
                rows[i].ns/1e3/g,   /* ggml_time_us() -> counters are microseconds */
                rows[i].wall/1e3/g,
                (double)(rows[i].wall - rows[i].ns)/1e3/g,
                pctw,
                rows[i].t1/g,
                (double) rows[i].wall / rows[i].cnt,
                rows[i].act/g, rows[i].team/g,
                100.0*occ, (1.0 - occ)*pctw);
    }

    // ---- per weight path ----
    static const char * pname[GGML_CPU_PROF_NPATH] = { "dense_mul_mat", "expert_mul_mat_id", "lm_head" };
    fprintf(stderr, "[cpu_prof] PATHTABLE\tpath\tcalls_per_eval\tcompute_ms\twall_ms\tbytes_per_eval\tGBs_on_compute\tGBs_on_wall\n");
    for (int i = 0; i < GGML_CPU_PROF_NPATH; i++) {
        if (ggml_cpu_prof_path_cnt[i] == 0) continue;
        const double bytes = ggml_cpu_prof_path_bytes[i]/g;
        const double cms   = ggml_cpu_prof_path_ns[i]/1e3/g;
        const double wms   = ggml_cpu_prof_path_wall_ns[i]/1e3/g;
        fprintf(stderr, "[cpu_prof] PATHROW\t%s\t%.1f\t%.4f\t%.4f\t%.0f\t%.2f\t%.2f\n",
                pname[i], ggml_cpu_prof_path_cnt[i]/g, cms, wms, bytes,
                cms > 0 ? bytes/1e9/(cms/1e3) : 0.0,
                wms > 0 ? bytes/1e9/(wms/1e3) : 0.0);
    }

    // ---- per node index, sorted by wall, top 64 (from the SNAPSHOT, never the cgraph) ----
    if (ggml_cpu_prof_meta_n > 0 && ggml_cpu_prof_node_cap > 0) {
        int n = ggml_cpu_prof_meta_n < ggml_cpu_prof_node_cap ? ggml_cpu_prof_meta_n : ggml_cpu_prof_node_cap;
        int * idx = (int *) malloc(n*sizeof(int));
        int m = 0;
        for (int i = 0; i < n; i++) {
            if (ggml_cpu_prof_node_cnt[i] > 0) idx[m++] = i;
        }
        for (int i = 0; i < m; i++) {
            for (int j = i + 1; j < m; j++) {
                if (ggml_cpu_prof_node_wall_ns[idx[j]] > ggml_cpu_prof_node_wall_ns[idx[i]]) {
                    int t = idx[i]; idx[i] = idx[j]; idx[j] = t;
                }
            }
        }
        fprintf(stderr, "[cpu_prof] NODETABLE\tidx\top\tname\tsrc0_type\tsrc0_ne\tdst_ne\tcompute_us\twall_us\tdelta_us\n");
        for (int i = 0; i < m && i < 64; i++) {
            const int k = idx[i];
            const struct ggml_cpu_prof_meta * md = &ggml_cpu_prof_meta[k];
            fprintf(stderr, "[cpu_prof] NODEROW\t%d\t%s\t%s\t%s\t%lld,%lld,%lld\t%lld,%lld,%lld\t%.2f\t%.2f\t%.2f\n",
                    k, ggml_op_name((enum ggml_op) md->op), md->label,
                    md->s0_type >= 0 ? ggml_type_name((enum ggml_type) md->s0_type) : "-",
                    (long long) md->s0_ne[0], (long long) md->s0_ne[1], (long long) md->s0_ne[2],
                    (long long) md->ne[0], (long long) md->ne[1], (long long) md->ne[2],
                    ggml_cpu_prof_node_ns[k]/g, ggml_cpu_prof_node_wall_ns[k]/g,
                    (double)(ggml_cpu_prof_node_wall_ns[k] - ggml_cpu_prof_node_ns[k])/g);
        }
        const char * pf = getenv("GGML_CPU_PROF_PERNODE_FILE");
        if (pf) {
            FILE * f = fopen(pf, "w");
            if (f) {
                fprintf(f, "idx\top\tname\tlabel\tsrc0_type\tsrc0_ne0\tsrc0_ne1\tsrc0_ne2\tdst_ne0\tdst_ne1\tdst_ne2\tcompute_us\twall_us\tevals"
                           "\twall_max_us\twall_max_ev\tspikes\tthr_max_us\tthr_mean_us\tthr_min_us\n");
                for (int i = 0; i < n; i++) {
                    if (ggml_cpu_prof_node_cnt[i] == 0) continue;
                    const struct ggml_cpu_prof_meta * md = &ggml_cpu_prof_meta[i];
                    double thr_max = 0, thr_sum = 0, thr_min = 0;
                    if (ggml_cpu_prof_nt_ns && ggml_cpu_prof_nt_nth > 0) {
                        const uint64_t * row = &ggml_cpu_prof_nt_ns[(size_t) i * (size_t) ggml_cpu_prof_nt_nth];
                        uint64_t mx = 0, mn = UINT64_MAX, sm = 0;
                        for (int t = 0; t < ggml_cpu_prof_nt_nth; t++) {
                            if (row[t] > mx) mx = row[t];
                            if (row[t] < mn) mn = row[t];
                            sm += row[t];
                        }
                        const double gg = (double) ggml_cpu_prof_node_cnt[i];
                        thr_max = mx/gg; thr_min = (mn==UINT64_MAX?0:mn)/gg;
                        thr_sum = (double) sm / (double) ggml_cpu_prof_nt_nth / gg;
                    }
                    fprintf(f, "%d\t%s\t%s\t%s\t%s\t%lld\t%lld\t%lld\t%lld\t%lld\t%lld\t%.3f\t%.3f\t%llu"
                               "\t%llu\t%llu\t%llu\t%.3f\t%.3f\t%.3f\n",
                            i, ggml_op_name((enum ggml_op) md->op), md->name, md->label,
                            md->s0_type >= 0 ? ggml_type_name((enum ggml_type) md->s0_type) : "-",
                            (long long) md->s0_ne[0], (long long) md->s0_ne[1], (long long) md->s0_ne[2],
                            (long long) md->ne[0], (long long) md->ne[1], (long long) md->ne[2],
                            ggml_cpu_prof_node_ns[i]/g, ggml_cpu_prof_node_wall_ns[i]/g,
                            (unsigned long long) ggml_cpu_prof_node_cnt[i],
                            (unsigned long long) ggml_cpu_prof_node_wall_max[i],
                            (unsigned long long) ggml_cpu_prof_node_wall_max_ev[i],
                            (unsigned long long) ggml_cpu_prof_node_spikes[i],
                            thr_max, thr_sum, thr_min);
                }
                fclose(f);
            }
        }
        free(idx);
    }
    fflush(stderr);

    ggml_cpu_prof_write_json();
}

static void ggml_cpu_prof_atexit(void) {
    ggml_cpu_prof_dump();
}
#endif

#if defined(GGML_USE_IQK_MULMAT) && defined(IQK_IMPLEMENT)
// CH-19.1: predicate for the fused MoE up+gate+SwiGLU node at nodes [node_n, node_n+2].
// The up and gate MUL_MAT_IDs are SIBLINGS (both read the same src1 and expert ids; only the GLU
// consumes them), not a chain, so ggml_can_fuse() -- which requires node i to consume node i-1 --
// was always false here and the fused path never ran.  ggml_can_fuse_subgraph() checks the op
// sequence, the COMPUTE flags, and that every use of the two MUL_MAT_IDs lies inside the subgraph
// (no OUTPUT flag, no external view); the rest pins the exact form the fused kernel implements:
//   - the two MUL_MAT_IDs are adjacent (either order), each used exactly once, and only by the GLU;
//   - GLU = SWIGLU split form, not swapped: glu = silu(src[0]) * src[1], src[0] = gate, src[1] = up;
//   - up and gate share src1 (the activations) and src[2] (the expert ids), and have identical shapes.
// Graph metadata only, so every thread reaches the same answer.  On false nothing has been written.
static bool ggml_cpu_can_fuse_moe_up_gate(
        const struct ggml_cgraph * cgraph,
        const int node_n,
        struct ggml_tensor ** up_out,
        struct ggml_tensor ** gate_out) {
    static const enum ggml_op ops[3] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    const int outputs[1] = { node_n + 2 };
    if (!ggml_can_fuse_subgraph(cgraph, node_n, 3, ops, outputs, 1)) {
        return false;
    }
    struct ggml_tensor * a   = cgraph->nodes[node_n];
    struct ggml_tensor * b   = cgraph->nodes[node_n + 1];
    struct ggml_tensor * glu = cgraph->nodes[node_n + 2];

    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0) {
        return false;
    }
    struct ggml_tensor * gate = glu->src[0];
    struct ggml_tensor * up   = glu->src[1];
    if (!((gate == a && up == b) || (gate == b && up == a))) {
        return false;
    }
    if (ggml_node_get_use_count(cgraph, node_n) != 1 || ggml_node_get_use_count(cgraph, node_n + 1) != 1) {
        return false;
    }
    if (a->view_src || b->view_src) {
        return false;
    }
    if (up->src[1] != gate->src[1] || up->src[2] != gate->src[2]) {
        return false;
    }
    if (!ggml_are_same_shape(up, gate) || !ggml_are_same_shape(glu, up)) {
        return false;
    }
    *up_out   = up;
    *gate_out = gate;
    return true;
}

extern bool ggml_iqk_try_moe_up_gate_slab(
        const struct ggml_compute_params * params,
        struct ggml_tensor * up,
        struct ggml_tensor * gate,
        struct ggml_tensor * glu,
        float limit,
        bool dst_aliases_inputs);

extern bool ggml_iqk_try_dense_up_gate_slab(
        const struct ggml_compute_params * params,
        struct ggml_tensor * up,
        struct ggml_tensor * gate,
        struct ggml_tensor * glu,
        float limit,
        bool dst_aliases_inputs);

extern bool iqk_cpu_fused_upgate_quants_enabled(void);
extern int  iqk_cpu_fused_upgate_quants_mode(void);
extern bool iqk_cpu_fused_upgate_allows(int mode, bool is_moe, int typeA);
extern bool iqk_cpu_q8_0_dense_upgate_enabled(void);

// CPU-35G-FUSED-UPGATE-SWIGLU-QUANTS: match dense FFN MUL_MAT up + gate + optional clamp + SwiGLU
// (5-node clamped -> returns 4, 3-node unclamped -> returns 2, otherwise 0).
static int ggml_cpu_match_dense_up_gate_clamp(
        const struct ggml_cgraph * cgraph,
        const int node_n,
        struct ggml_tensor ** up_out,
        struct ggml_tensor ** gate_out,
        struct ggml_tensor ** glu_out,
        float * limit_out) {
    if (node_n + 4 < cgraph->n_nodes && cgraph->nodes[node_n + 4]->op == GGML_OP_GLU) {
        static const enum ggml_op ops_interleaved[5] = {
            GGML_OP_MUL_MAT, GGML_OP_CLAMP, GGML_OP_MUL_MAT, GGML_OP_CLAMP, GGML_OP_GLU
        };
        static const enum ggml_op ops_grouped[5] = {
            GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_CLAMP, GGML_OP_CLAMP, GGML_OP_GLU
        };
        const int outputs5[1] = { node_n + 4 };
        if (ggml_can_fuse_subgraph(cgraph, node_n, 5, ops_interleaved, outputs5, 1) ||
                ggml_can_fuse_subgraph(cgraph, node_n, 5, ops_grouped, outputs5, 1)) {
            bool hc_blocked = false;
            for (int k = 0; k < 5; ++k) {
                if ((cgraph->nodes[node_n + k]->flags & (GGML_CPU_TFLAG_HC_SKIP | GGML_CPU_TFLAG_HC_ANCHOR)) != 0) {
                    hc_blocked = true;
                    break;
                }
            }
            struct ggml_tensor * glu = cgraph->nodes[node_n + 4];
            if (!hc_blocked &&
                    ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
                    ggml_get_op_params_i32(glu, 1) == 0) {
                struct ggml_tensor * gate_c = glu->src[0];
                struct ggml_tensor * up_c   = glu->src[1];
                if (gate_c && up_c && gate_c != up_c &&
                        gate_c->op == GGML_OP_CLAMP && up_c->op == GGML_OP_CLAMP) {
                    struct ggml_tensor * gate = gate_c->src[0];
                    struct ggml_tensor * up   = up_c->src[0];
                    if (gate && up && gate != up &&
                            gate->op == GGML_OP_MUL_MAT && up->op == GGML_OP_MUL_MAT &&
                            gate->view_src == NULL && up->view_src == NULL &&
                            up->src[1] == gate->src[1] &&
                            ggml_are_same_shape(up, gate) &&
                            ggml_are_same_shape(up, up_c) &&
                            ggml_are_same_shape(up, gate_c) &&
                            ggml_are_same_shape(up, glu)) {
                        unsigned seen = 0;
                        for (int k = 0; k < 4; ++k) {
                            const struct ggml_tensor * t = cgraph->nodes[node_n + k];
                            if      (t == up)     seen |= 1u;
                            else if (t == gate)   seen |= 2u;
                            else if (t == up_c)   seen |= 4u;
                            else if (t == gate_c) seen |= 8u;
                        }
                        const float up_min   = ggml_get_op_params_f32(up_c,   0);
                        const float up_max   = ggml_get_op_params_f32(up_c,   1);
                        const float gate_min = ggml_get_op_params_f32(gate_c, 0);
                        const float gate_max = ggml_get_op_params_f32(gate_c, 1);
                        if (seen == 0xFu &&
                                up_max > 1e-6f && isfinite(up_max) && up_min == -up_max &&
                                gate_max == up_max && isinf(gate_min) && gate_min < 0.0f) {
                            *up_out    = up;
                            *gate_out  = gate;
                            *glu_out   = glu;
                            *limit_out = up_max;
                            return 4;
                        }
                    }
                }
            }
        }
    }

    static const enum ggml_op ops3[3] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs3[1] = { node_n + 2 };
    if (node_n + 2 < cgraph->n_nodes && ggml_can_fuse_subgraph(cgraph, node_n, 3, ops3, outputs3, 1)) {
        for (int k = 0; k < 3; ++k) {
            if ((cgraph->nodes[node_n + k]->flags & (GGML_CPU_TFLAG_HC_SKIP | GGML_CPU_TFLAG_HC_ANCHOR)) != 0) {
                return 0;
            }
        }
        struct ggml_tensor * a   = cgraph->nodes[node_n];
        struct ggml_tensor * b   = cgraph->nodes[node_n + 1];
        struct ggml_tensor * glu = cgraph->nodes[node_n + 2];
        if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU && ggml_get_op_params_i32(glu, 1) == 0) {
            struct ggml_tensor * gate = glu->src[0];
            struct ggml_tensor * up   = glu->src[1];
            if (((gate == a && up == b) || (gate == b && up == a)) &&
                    ggml_node_get_use_count(cgraph, node_n) == 1 &&
                    ggml_node_get_use_count(cgraph, node_n + 1) == 1 &&
                    a->view_src == NULL && b->view_src == NULL &&
                    up->src[1] == gate->src[1] &&
                    ggml_are_same_shape(up, gate) && ggml_are_same_shape(glu, up)) {
                *up_out    = up;
                *gate_out  = gate;
                *glu_out   = glu;
                *limit_out = 0.0f;
                return 2;
            }
        }
    }
    return 0;
}

// DS41F-C26 #35g: match either:
//  - 5-node clamped DS41F pattern (any valid topological order of {up, gate, clamp(up,-L,L), clamp(gate,-inf,L)} + SWIGLU): returns 4
//  - 3-node unclamped pattern ({up, gate} + SWIGLU): returns 2
//  - otherwise: returns 0.
static int ggml_cpu_match_moe_up_gate_clamp(
        const struct ggml_cgraph * cgraph,
        const int node_n,
        struct ggml_tensor ** up_out,
        struct ggml_tensor ** gate_out,
        struct ggml_tensor ** glu_out,
        float * limit_out) {
    if (node_n + 4 < cgraph->n_nodes && cgraph->nodes[node_n + 4]->op == GGML_OP_GLU) {
        static const enum ggml_op ops_interleaved[5] = {
            GGML_OP_MUL_MAT_ID, GGML_OP_CLAMP, GGML_OP_MUL_MAT_ID, GGML_OP_CLAMP, GGML_OP_GLU
        };
        static const enum ggml_op ops_grouped[5] = {
            GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_CLAMP, GGML_OP_CLAMP, GGML_OP_GLU
        };
        const int outputs5[1] = { node_n + 4 };
        if (ggml_can_fuse_subgraph(cgraph, node_n, 5, ops_interleaved, outputs5, 1) ||
                ggml_can_fuse_subgraph(cgraph, node_n, 5, ops_grouped, outputs5, 1)) {
            bool hc_blocked = false;
            for (int k = 0; k < 5; ++k) {
                if ((cgraph->nodes[node_n + k]->flags & (GGML_CPU_TFLAG_HC_SKIP | GGML_CPU_TFLAG_HC_ANCHOR)) != 0) {
                    hc_blocked = true;
                    break;
                }
            }
            struct ggml_tensor * glu = cgraph->nodes[node_n + 4];
            if (!hc_blocked &&
                    ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
                    ggml_get_op_params_i32(glu, 1) == 0) {
                struct ggml_tensor * gate_c = glu->src[0];
                struct ggml_tensor * up_c   = glu->src[1];
                if (gate_c && up_c && gate_c != up_c &&
                        gate_c->op == GGML_OP_CLAMP && up_c->op == GGML_OP_CLAMP) {
                    struct ggml_tensor * gate = gate_c->src[0];
                    struct ggml_tensor * up   = up_c->src[0];
                    if (gate && up && gate != up &&
                            gate->op == GGML_OP_MUL_MAT_ID && up->op == GGML_OP_MUL_MAT_ID &&
                            gate->view_src == NULL && up->view_src == NULL &&
                            up->src[1] == gate->src[1] && up->src[2] == gate->src[2] &&
                            ggml_are_same_shape(up, gate) &&
                            ggml_are_same_shape(up, up_c) &&
                            ggml_are_same_shape(up, gate_c) &&
                            ggml_are_same_shape(up, glu)) {
                        unsigned seen = 0;
                        for (int k = 0; k < 4; ++k) {
                            const struct ggml_tensor * t = cgraph->nodes[node_n + k];
                            if      (t == up)     seen |= 1u;
                            else if (t == gate)   seen |= 2u;
                            else if (t == up_c)   seen |= 4u;
                            else if (t == gate_c) seen |= 8u;
                        }
                        const float up_min   = ggml_get_op_params_f32(up_c,   0);
                        const float up_max   = ggml_get_op_params_f32(up_c,   1);
                        const float gate_min = ggml_get_op_params_f32(gate_c, 0);
                        const float gate_max = ggml_get_op_params_f32(gate_c, 1);
                        if (seen == 0xFu &&
                                up_max > 1e-6f && isfinite(up_max) && up_min == -up_max &&
                                gate_max == up_max && isinf(gate_min) && gate_min < 0.0f) {
                            *up_out    = up;
                            *gate_out  = gate;
                            *glu_out   = glu;
                            *limit_out = up_max;
                            return 4;
                        }
                    }
                }
            }
        }
    }

    struct ggml_tensor * up = NULL;
    struct ggml_tensor * gate = NULL;
    if (ggml_cpu_can_fuse_moe_up_gate(cgraph, node_n, &up, &gate)) {
        bool hc_blocked = false;
        for (int k = 0; k < 3; ++k) {
            if ((cgraph->nodes[node_n + k]->flags & (GGML_CPU_TFLAG_HC_SKIP | GGML_CPU_TFLAG_HC_ANCHOR)) != 0) {
                hc_blocked = true;
                break;
            }
        }
        if (!hc_blocked) {
            *up_out    = up;
            *gate_out  = gate;
            *glu_out   = cgraph->nodes[node_n + 2];
            *limit_out = 0.0f;
            return 2;
        }
    }
    return 0;
}
#endif

// CH-19 Q8_0 only: reserve the 36-byte Q8_2_X4 activation rows used by the optional
// helper. The ordinary Q8_0 MUL_MAT_ID planner reserves 34 bytes/32 elements and may
// leave too little room when K or thread count grows. Called only with the option ON
// by the CPU backend; OFF plans keep their original work_size and ABI behaviour.
size_t ggml_cpu_fused_moe_upgate_q8_work_size(const struct ggml_cgraph * cgraph, int n_threads) {
    size_t required = 0;
#if defined(GGML_USE_IQK_MULMAT) && defined(IQK_IMPLEMENT)
    if (n_threads <= 0) return 0;
    for (int i = 0; i + 2 < cgraph->n_nodes; ++i) {
        struct ggml_tensor * up = NULL;
        struct ggml_tensor * gate = NULL;
        if (!ggml_cpu_can_fuse_moe_up_gate(cgraph, i, &up, &gate) ||
                !up->src[0] || up->src[0]->type != GGML_TYPE_Q8_0) continue;
        const struct ggml_tensor * src = up->src[1];
        const struct ggml_tensor * ids = up->src[2];
        if (!src || !ids || ids->ne[1] != 1 || src->ne[3] != 1 ||
                src->ne[0] <= 0 || src->ne[0] % 32 != 0 ||
                src->ne[1] <= 0 || src->ne[2] <= 0) continue;
        const size_t blocks = (size_t) src->ne[0] / 32;
        if (blocks > SIZE_MAX / 36) continue;
        size_t bytes = blocks * 36;
        if ((size_t) src->ne[1] > SIZE_MAX / bytes) continue;
        bytes *= (size_t) src->ne[1];
        if ((size_t) src->ne[2] > SIZE_MAX / bytes) continue;
        bytes *= (size_t) src->ne[2];
        if ((size_t) n_threads > SIZE_MAX / bytes) continue;
        bytes *= (size_t) n_threads;
        required = MAX(required, bytes);
    }
#else
    GGML_UNUSED(cgraph);
    GGML_UNUSED(n_threads);
#endif
    return required;
}

// AK-Q38FN-CPU-GDNPROJ-FUSE: single-row sibling MUL_MAT fusion.
//
// A Qwen3.8-Flash-Next GDN layer projects the same activation through four weights (attn_qkv Q8_0
// 10240 rows, attn_gate Q8_0 6144, ssm_beta / ssm_alpha F32 48 each). At decode each is its own
// node: its own activation quantization and its own graph barrier, each thread a 1/nth row
// stripe of that weight only. When the graph places such siblings back to back (the qwen4exp
// builder does under the same env knob), this computes the whole run in ONE pass: one Q8_0
// activation quantization per thread, one barrier, and the rows of all siblings split across the
// team as one concatenated byte range (byte-balanced, so the 48-row F32 tails ride inside a
// stripe instead of costing a barrier each).
//
// Bit-exactness: only nodes the stock path computes with the generic per-row vec_dot are taken
// (Q8_0 below the iqk Q8_0 route, F32 at ne11 == 1 which tinyBLAS refuses, single-row vec_dot
// calls since ne11 == 1 is odd, no extra/repack traits). Each output element is the same vec_dot over the same quantized activation
// (D1's batch-1 path quantizes the whole row with the same from_float), so the result is
// bit-identical to the unfused graph; only the row-to-thread assignment changes.
#define GGML_CPU_MM_SIBLING_MAX 8

static bool ggml_cpu_mm_sibling_ok(const struct ggml_tensor * t, const struct ggml_tensor * x) {
    if (t->op != GGML_OP_MUL_MAT || (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return false;
    }
    const struct ggml_tensor * w = t->src[0];
    if (t->src[1] != x || w == NULL || w->extra != NULL || w->data == NULL || t->data == NULL) {
        return false;
    }
    if (w->type != GGML_TYPE_Q8_0 && w->type != GGML_TYPE_F32) {
        return false;
    }
    // nrows may be 2 (Q8_0 on AVX2/i8mm), but the stock path drops to single-row vec_dot calls
    // whenever ne11 is odd, i.e. always at ne11 == 1 -- the only case taken here
    if (type_traits_cpu[w->type].vec_dot == NULL) {
        return false;
    }
    if (ggml_get_op_params_i32(t, 1) != 0) {   // hadamard / other hints take their own path
        return false;
    }
    if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
        return false;
    }
    if (w->ne[0] != x->ne[0] || w->ne[2] != 1 || w->ne[3] != 1 || w->nb[0] != ggml_type_size(w->type)) {
        return false;
    }
    if (t->ne[0] != w->ne[1] || t->ne[1] != x->ne[1] || t->ne[2] != 1 || t->ne[3] != 1 || t->ne[0] <= 0) {
        return false;
    }
    if (w->type == GGML_TYPE_Q8_0) {
        if (x->ne[0] % QK8_0 != 0) {
            return false;
        }
#if defined(GGML_USE_IQK_MULMAT)
        // the iqk Q8_0 route would compute this node with a different kernel: keep it stock
        if (ggml_iqk_q8_0_route_min_rows() <= x->ne[1]) {
            return false;
        }
#endif
    }
    return true;
}

static bool ggml_cpu_mm_ranges_overlap(const struct ggml_tensor * a, const struct ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const char * a1 = a0 + ggml_nbytes(a);
    const char * b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

// OPT-204: fused RMS_NORM+MUL(w)+SILU|SIGMOID(z)+MUL (default ON, GGML_CPU_GDN_GATED_RMSNORM_FUSE=0 disables).
static _Atomic int ggml_cpu_gdn_gated_rmsnorm_fuse_cached = -1;
static inline bool ggml_cpu_gdn_gated_rmsnorm_fuse_enabled(void) {
    int v = atomic_load_explicit(&ggml_cpu_gdn_gated_rmsnorm_fuse_cached, memory_order_relaxed);
    if (v < 0) {
        const char * env = getenv("GGML_CPU_GDN_GATED_RMSNORM_FUSE");
        v = (env == NULL || strcmp(env, "0") != 0) ? 1 : 0;
        atomic_store_explicit(&ggml_cpu_gdn_gated_rmsnorm_fuse_cached, v, memory_order_relaxed);
    }
    return v != 0;
}

// GGML_CPU_GDN_GATED_RMSNORM_VERBOSE=1: one-shot report of the matches executed by the first graph that has any.
static atomic_int ggml_cpu_gdn_gated_rmsnorm_n_silu;
static atomic_int ggml_cpu_gdn_gated_rmsnorm_n_sigmoid;
static atomic_int ggml_cpu_gdn_gated_rmsnorm_n_empty;

static bool ggml_cpu_gdn_gated_rmsnorm_verbose(void) {
    static atomic_int v = -1;
    int r = atomic_load_explicit(&v, memory_order_relaxed);
    if (r < 0) {
        const char * env = getenv("GGML_CPU_GDN_GATED_RMSNORM_VERBOSE");
        r = (env != NULL && atoi(env) != 0) ? 1 : 0;
        atomic_store_explicit(&v, r, memory_order_relaxed);
    }
    return r != 0;
}

static void ggml_cpu_gdn_gated_rmsnorm_report(void) {
    static atomic_int done;
    const int n_silu    = atomic_load(&ggml_cpu_gdn_gated_rmsnorm_n_silu);
    const int n_sigmoid = atomic_load(&ggml_cpu_gdn_gated_rmsnorm_n_sigmoid);
    if (n_silu + n_sigmoid > 0 && atomic_exchange(&done, 1) == 0) {
        fprintf(stderr, "[gdn-gated-rmsnorm-cpu] fused %d chains (silu=%d, sigmoid=%d, empty_nodes_skipped=%d)\n",
                n_silu + n_sigmoid, n_silu, n_sigmoid, atomic_load(&ggml_cpu_gdn_gated_rmsnorm_n_empty));
    }
}

#define GGML_CPU_GDN_GATED_MAX_EMPTY 4

// Matches RMS_NORM -> MUL(w) -> [0..4 empty nodes] -> UNARY(SILU|SIGMOID, z) -> MUL. Returns the number of
// extra nodes consumed (3 + empty nodes) and the matched nodes, or 0. Pure graph metadata.
static int ggml_cpu_match_gdn_gated_rmsnorm(const struct ggml_cgraph * cgraph, int node_n,
        struct ggml_tensor ** p_mw, struct ggml_tensor ** p_gate, struct ggml_tensor ** p_mg) {
    const struct ggml_tensor * rms = cgraph->nodes[node_n];
    if (rms->op != GGML_OP_RMS_NORM || node_n + 3 >= cgraph->n_nodes) {
        return 0;
    }
    struct ggml_tensor * mw = cgraph->nodes[node_n + 1];
    if (mw->op != GGML_OP_MUL || (mw->src[0] != rms && mw->src[1] != rms)) {
        return 0;
    }
    const int cf    = GGML_TENSOR_FLAG_COMPUTE;
    const int skipf = GGML_CPU_TFLAG_HC_SKIP | GGML_CPU_TFLAG_HC_ANCHOR;
    int skip = 0;
    while (skip < GGML_CPU_GDN_GATED_MAX_EMPTY && node_n + 3 + skip < cgraph->n_nodes &&
            ggml_op_is_empty(cgraph->nodes[node_n + 2 + skip]->op)) {
        const struct ggml_tensor * e = cgraph->nodes[node_n + 2 + skip];
        if ((e->flags & cf) == 0 || (e->flags & skipf) != 0) {
            return 0;
        }
        skip++;
    }
    if (node_n + 3 + skip >= cgraph->n_nodes) {
        return 0;
    }
    struct ggml_tensor * silu = cgraph->nodes[node_n + 2 + skip]; // the gate: SILU or SIGMOID
    struct ggml_tensor * mg   = cgraph->nodes[node_n + 3 + skip];
    if (silu->op != GGML_OP_UNARY ||
        (ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU && ggml_get_unary_op(silu) != GGML_UNARY_OP_SIGMOID) ||
        mg->op != GGML_OP_MUL ||
        !((mg->src[0] == mw && mg->src[1] == silu) || (mg->src[0] == silu && mg->src[1] == mw))) {
        return 0;
    }
    const struct ggml_tensor * x = rms->src[0];
    const struct ggml_tensor * w = (mw->src[0] == rms) ? mw->src[1] : mw->src[0];
    const struct ggml_tensor * z = silu->src[0];
    if (!x || !w || !z || w == rms || w == mw || z == mw || z == rms) {
        return 0;
    }
    // every consumed node must be computed and must have no consumer outside the fused chain
    if ((rms->flags & cf) == 0 || (mw->flags & cf) == 0 || (silu->flags & cf) == 0 || (mg->flags & cf) == 0 ||
        ((rms->flags | mw->flags | silu->flags | mg->flags) & skipf) != 0 ||
        ggml_cpu_node_conv_skipped(rms) || ggml_cpu_node_conv_skipped(mw) ||
        ggml_cpu_node_conv_skipped(silu) || ggml_cpu_node_conv_skipped(mg) ||
        ((rms->flags | mw->flags | silu->flags) & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ggml_node_get_use_count(cgraph, node_n)            != 1 ||
        ggml_node_get_use_count(cgraph, node_n + 1)        != 1 ||
        ggml_node_get_use_count(cgraph, node_n + 2 + skip) != 1) {
        return 0;
    }
    // types / layout / shapes
    if (x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || z->type != GGML_TYPE_F32 ||
        rms->type != GGML_TYPE_F32 || mw->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32 ||
        mg->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(x, rms) || !ggml_are_same_shape(x, mw) || !ggml_are_same_shape(x, silu) ||
        !ggml_are_same_shape(x, z)   || !ggml_are_same_shape(x, mg) ||
        !ggml_can_repeat(w, x) || w->ne[0] != x->ne[0] ||
        x->nb[0] != sizeof(float) || w->nb[0] != sizeof(float) || z->nb[0] != sizeof(float) ||
        mg->nb[0] != sizeof(float)) {
        return 0;
    }
    // intermediates must be fresh buffers; dst may only alias x / z exactly (row-wise read-before-write)
    if (rms->view_src != NULL || mw->view_src != NULL || silu->view_src != NULL ||
        ggml_cpu_mm_ranges_overlap(rms, x) || ggml_cpu_mm_ranges_overlap(rms, z) ||
        ggml_cpu_mm_ranges_overlap(silu, x) || ggml_cpu_mm_ranges_overlap(silu, z) ||
        ggml_cpu_mm_ranges_overlap(mw, x) || ggml_cpu_mm_ranges_overlap(mw, z) ||
        ggml_cpu_mm_ranges_overlap(mg, w) ||
        (ggml_cpu_mm_ranges_overlap(mg, x) && !(mg->data == x->data && ggml_are_same_stride(mg, x))) ||
        (ggml_cpu_mm_ranges_overlap(mg, z) && !(mg->data == z->data && ggml_are_same_stride(mg, z)))) {
        return 0;
    }
    *p_mw   = mw;
    *p_gate = silu;
    *p_mg   = mg;
    return 3 + skip;
}

#if defined(GGML_USE_IQK_MULMAT)
// OPT-219 (GGML_CPU_QKV_SHARED_QUANT_FUSE=1, default OFF): adjacent MUL_MATs reading the SAME F32
// activation that the stock path sends to ggml_iqk_try_mul_mat (Q4_K Q/K/V, MXFP4/Q8_0 MLA wq_a /
// wkv_a, ...) with the same activation type: quantize x once, one barrier (none at m == 1), all
// siblings' rows as one byte-balanced row space. Bit-identical (same quantized bytes, same direct
// kernel per row, rows independent); ggml_iqk_mul_mat_sibling_act() refuses anything else.
static bool ggml_cpu_qkv_shared_quant_enabled(void) {
    static atomic_int v = -1;
    int r = atomic_load_explicit(&v, memory_order_relaxed);
    if (r < 0) {
        const char * e = getenv("GGML_CPU_QKV_SHARED_QUANT_FUSE");
        r = (e == NULL || strcmp(e, "0") != 0) ? 1 : 0;
        atomic_store_explicit(&v, r, memory_order_relaxed);
    }
    return r != 0;
}

static bool ggml_cpu_qkv_sib_node_ok(const struct ggml_tensor * t, const struct ggml_tensor * x) {
    if (t->op != GGML_OP_MUL_MAT || (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        (t->flags & (GGML_CPU_TFLAG_HC_SKIP | GGML_CPU_TFLAG_HC_ANCHOR)) != 0 || t->src[1] != x) {
        return false;
    }
    const struct ggml_tensor * w = t->src[0];
    if (w == NULL || w->extra != NULL || ggml_type_is_exl3(w->type) || ggml_get_op_params_i32(t, 1) != 0 ||
        w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16) {
        return false;
    }
    return true;
}

// returns k >= 2 siblings starting at node_n (fills sib[], *act), 0 otherwise. Graph metadata +
// params only -> every thread agrees.
static int ggml_cpu_qkv_sib_group(const struct ggml_cgraph * cgraph, int node_n,
        const struct ggml_compute_params * params, struct ggml_tensor ** sib, int * act) {
    struct ggml_tensor * first = cgraph->nodes[node_n];
    const struct ggml_tensor * x = first->src[1];
    if (x == NULL || x->data == NULL || !ggml_is_contiguous(x) || !ggml_cpu_qkv_sib_node_ok(first, x)) {
        return 0;
    }
    const int a0 = ggml_iqk_mul_mat_sibling_act(params, first, x);
    if (a0 < 0) {
        return 0;
    }
    int k = 0;
    sib[k++] = first;
    while (k < GGML_CPU_MM_SIBLING_MAX && node_n + k < cgraph->n_nodes) {
        struct ggml_tensor * t = cgraph->nodes[node_n + k];
        if (!ggml_cpu_qkv_sib_node_ok(t, x) || ggml_iqk_mul_mat_sibling_act(params, t, x) != a0) {
            break;
        }
        sib[k++] = t;
    }
    if (k < 2) {
        return 0;
    }
    for (int i = 0; i < k; i++) {
        if (ggml_cpu_mm_ranges_overlap(sib[i], x)) {
            return 0;
        }
        for (int j = 0; j < k; j++) {
            if ((j != i && (sib[j]->src[0] == sib[i] || ggml_cpu_mm_ranges_overlap(sib[i], sib[j]))) ||
                ggml_cpu_mm_ranges_overlap(sib[i], sib[j]->src[0])) {
                return 0;
            }
        }
    }
    *act = a0;
    return k;
}
#endif

// OPT-290: GGML_CPU_LOGIT_SOFTCAP_FUSE=1 (default OFF) final-logit softcap SCALE(1/cap) -> TANH -> SCALE(cap).
static _Atomic int ggml_cpu_logit_softcap_fuse_cached = -1;
static inline bool ggml_cpu_logit_softcap_fuse_enabled(void) {
    int v = atomic_load_explicit(&ggml_cpu_logit_softcap_fuse_cached, memory_order_relaxed);
    if (v < 0) {
        const char * env = getenv("GGML_CPU_LOGIT_SOFTCAP_FUSE");
        v = (env == NULL || strcmp(env, "0") != 0) ? 1 : 0;
        atomic_store_explicit(&ggml_cpu_logit_softcap_fuse_cached, v, memory_order_relaxed);
    }
    return v != 0;
}

// OPT-297: GGML_CPU_POST_SILU_CLAMP_GLU_FUSE=1 (default OFF) non-DeepSeek limited parallel-SiLU FFN:
//   {CLAMP(up), SILU(gate), CLAMP(silu)} (any topological order, consecutive) -> MUL(clamp_g, clamp_up)
static _Atomic int ggml_cpu_post_silu_clamp_glu_fuse_cached = -1;
static inline bool ggml_cpu_post_silu_clamp_glu_fuse_enabled(void) {
    int v = atomic_load_explicit(&ggml_cpu_post_silu_clamp_glu_fuse_cached, memory_order_relaxed);
    if (v < 0) {
        const char * env = getenv("GGML_CPU_POST_SILU_CLAMP_GLU_FUSE");
        v = (env == NULL || strcmp(env, "0") != 0) ? 1 : 0;
        atomic_store_explicit(&ggml_cpu_post_silu_clamp_glu_fuse_cached, v, memory_order_relaxed);
    }
    return v != 0;
}

static bool ggml_cpu_softcap_f32c(const struct ggml_tensor * t) {
    return t != NULL && t->type == GGML_TYPE_F32 && t->data != NULL && ggml_is_contiguous(t);
}

// Returns 2 (two extra nodes consumed) or 0. Pure graph metadata -> every thread agrees.
static int ggml_cpu_match_logit_softcap(const struct ggml_cgraph * cgraph, int node_n, float * inv_cap, float * cap) {
    const struct ggml_tensor * s1 = cgraph->nodes[node_n];
    if (s1->op != GGML_OP_SCALE || node_n + 2 >= cgraph->n_nodes) {
        return 0;
    }
    const struct ggml_tensor * th = cgraph->nodes[node_n + 1];
    const struct ggml_tensor * s2 = cgraph->nodes[node_n + 2];
    const struct ggml_tensor * x  = s1->src[0];
    if (th->op != GGML_OP_UNARY || ggml_get_unary_op(th) != GGML_UNARY_OP_TANH || th->src[0] != s1 ||
        s2->op != GGML_OP_SCALE || s2->src[0] != th || x == NULL) {
        return 0;
    }
    float sc1, b1, sc2, b2;
    memcpy(&sc1, (const float *) s1->op_params + 0, sizeof(float));
    memcpy(&b1,  (const float *) s1->op_params + 1, sizeof(float));
    memcpy(&sc2, (const float *) s2->op_params + 0, sizeof(float));
    memcpy(&b2,  (const float *) s2->op_params + 1, sizeof(float));
    if (b1 != 0.0f || b2 != 0.0f) {
        return 0;
    }
    // intermediates: computed, no consumer outside the chain, not graph outputs
    const int cf    = GGML_TENSOR_FLAG_COMPUTE;
    const int skipf = GGML_CPU_TFLAG_HC_SKIP | GGML_CPU_TFLAG_HC_ANCHOR;
    if ((s1->flags & cf) == 0 || (th->flags & cf) == 0 || (s2->flags & cf) == 0 ||
        ((s1->flags | th->flags | s2->flags) & skipf) != 0 ||
        ggml_cpu_node_conv_skipped(s1) || ggml_cpu_node_conv_skipped(th) || ggml_cpu_node_conv_skipped(s2) ||
        ((s1->flags | th->flags) & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ggml_node_get_use_count(cgraph, node_n)     != 1 ||
        ggml_node_get_use_count(cgraph, node_n + 1) != 1) {
        return 0;
    }
    if (!ggml_cpu_softcap_f32c(x) || !ggml_cpu_softcap_f32c(s1) || !ggml_cpu_softcap_f32c(th) ||
        !ggml_cpu_softcap_f32c(s2) ||
        !ggml_are_same_shape(x, s1) || !ggml_are_same_shape(x, th) || !ggml_are_same_shape(x, s2)) {
        return 0;
    }
    // Skipped writes through views can be observed through aliases outside the chain.
    if (s1->view_src != NULL || th->view_src != NULL ||
        ggml_cpu_mm_ranges_overlap(s1, x) || ggml_cpu_mm_ranges_overlap(th, x) ||
        (ggml_cpu_mm_ranges_overlap(s2, x) && s2->data != x->data) ||
        (ggml_cpu_mm_ranges_overlap(th, s1) && th->data != s1->data) ||
        (ggml_cpu_mm_ranges_overlap(s2, th) && s2->data != th->data)) {
        return 0;
    }
    *inv_cap = sc1;
    *cap     = sc2;
    return 2;
}


// Returns 3 (extra nodes consumed) on match, else 0. Outputs up / gate sources and the 3 intermediates.
static int ggml_cpu_match_post_silu_clamp_glu(const struct ggml_cgraph * cgraph, int node_n,
        struct ggml_tensor ** up_c_out, struct ggml_tensor ** silu_out, struct ggml_tensor ** gate_c_out) {
    if (node_n + 3 >= cgraph->n_nodes) {
        return 0;
    }
    struct ggml_tensor * mul = cgraph->nodes[node_n + 3];
    if (mul->op != GGML_OP_MUL) {
        return 0;
    }
    struct ggml_tensor * a = mul->src[0];
    struct ggml_tensor * b = mul->src[1];
    if (!a || !b || a == b || a->op != GGML_OP_CLAMP || b->op != GGML_OP_CLAMP) {
        return 0;
    }
    // identify which clamp follows the SILU
    struct ggml_tensor * gate_c = NULL, * up_c = NULL;
    if (a->src[0] && a->src[0]->op == GGML_OP_UNARY && ggml_get_unary_op(a->src[0]) == GGML_UNARY_OP_SILU) {
        gate_c = a; up_c = b;
    } else if (b->src[0] && b->src[0]->op == GGML_OP_UNARY && ggml_get_unary_op(b->src[0]) == GGML_UNARY_OP_SILU) {
        gate_c = b; up_c = a;
    } else {
        return 0;
    }
    struct ggml_tensor * silu = gate_c->src[0];
    const struct ggml_tensor * up   = up_c->src[0];
    const struct ggml_tensor * gate = silu->src[0];
    if (!up || !gate || up == gate || up == silu || gate == up_c) {
        return 0;
    }
    // nodes n..n+2 must be exactly {up_c, silu, gate_c} with silu before gate_c
    int pos_up = -1, pos_s = -1, pos_g = -1;
    for (int k = 0; k < 3; ++k) {
        const struct ggml_tensor * t = cgraph->nodes[node_n + k];
        if      (t == up_c)   pos_up = k;
        else if (t == silu)   pos_s  = k;
        else if (t == gate_c) pos_g  = k;
    }
    if (pos_up < 0 || pos_s < 0 || pos_g < 0 || pos_s > pos_g) {
        return 0;
    }
    const int cf    = GGML_TENSOR_FLAG_COMPUTE;
    const int skipf = GGML_CPU_TFLAG_HC_SKIP | GGML_CPU_TFLAG_HC_ANCHOR;
    if ((up_c->flags & cf) == 0 || (silu->flags & cf) == 0 || (gate_c->flags & cf) == 0 || (mul->flags & cf) == 0 ||
        ((up_c->flags | silu->flags | gate_c->flags | mul->flags) & skipf) != 0 ||
        ((up_c->flags | silu->flags | gate_c->flags) & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ggml_cpu_node_conv_skipped(up_c) || ggml_cpu_node_conv_skipped(silu) ||
        ggml_cpu_node_conv_skipped(gate_c) || ggml_cpu_node_conv_skipped(mul) ||
        ggml_node_get_use_count(cgraph, node_n + pos_up) != 1 ||
        ggml_node_get_use_count(cgraph, node_n + pos_s)  != 1 ||
        ggml_node_get_use_count(cgraph, node_n + pos_g)  != 1) {
        return 0;
    }
    const struct ggml_tensor * all[6] = { up, gate, up_c, silu, gate_c, mul };
    for (int k = 0; k < 6; ++k) {
        if (all[k]->type != GGML_TYPE_F32 || !ggml_are_same_shape(all[k], mul) || !ggml_is_contiguous(all[k])) {
            return 0;
        }
    }
    // CLAMP mutates up before or after SILU, so their storage must be independent.
    if (silu->view_src != NULL ||
        ggml_cpu_mm_ranges_overlap(up, gate) ||
        ggml_cpu_mm_ranges_overlap(silu, up) || ggml_cpu_mm_ranges_overlap(silu, gate) ||
        up_c->view_src != up     || up_c->data != up->data     || !ggml_are_same_stride(up_c, up) ||
        gate_c->view_src != silu || gate_c->data != silu->data || !ggml_are_same_stride(gate_c, silu) ||
        (gate->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        (ggml_cpu_mm_ranges_overlap(mul, silu) &&
            !(mul->data == silu->data && ggml_are_same_stride(mul, silu))) ||
        // dst may alias up / gate only exactly (element-wise read-before-write at the same index)
        (ggml_cpu_mm_ranges_overlap(mul, up)   && !(mul->data == up->data   && ggml_are_same_stride(mul, up))) ||
        (ggml_cpu_mm_ranges_overlap(mul, gate) && !(mul->data == gate->data && ggml_are_same_stride(mul, gate)))) {
        return 0;
    }
    *up_c_out = up_c; *silu_out = silu; *gate_c_out = gate_c;
    return 3;
}
// OPT-29: GGML_CPU_ADD_RMS_NORM_FUSE=1 (default OFF) residual ADD(a, b) -> RMS_NORM(add) -> [MUL(gamma)] fusion.
// add stays materialized (any use_count, may be OUTPUT); rms (3-node form) must be use_count==1 and not OUTPUT.
static bool ggml_cpu_add_rms_norm_fuse_enabled(void) {
    static atomic_int v = -1;
    int c = (int) atomic_load(&v);
    if (c < 0) {
        const char * env = getenv("GGML_CPU_ADD_RMS_NORM_FUSE");
        c = (env == NULL || strcmp(env, "0") != 0) ? 1 : 0;
        atomic_store(&v, c);
    }
    return c == 1;
}

// dst may alias src only as an exact same-start alias (identical contiguous shape -> element-wise in-place).
static bool ggml_cpu_add_rms_alias_ok(const struct ggml_tensor * dst, const struct ggml_tensor * src) {
    return dst->data == src->data || !ggml_cpu_mm_ranges_overlap(dst, src);
}

static bool ggml_cpu_add_rms_f32c(const struct ggml_tensor * t) {
    return t != NULL && t->type == GGML_TYPE_F32 && t->data != NULL && ggml_is_contiguous(t) &&
        (t->flags & (GGML_CPU_TFLAG_HC_SKIP | GGML_CPU_TFLAG_HC_ANCHOR)) == 0;
}

// returns 3 (ADD+RMS_NORM+MUL), 2 (ADD+RMS_NORM) or 0. Pure graph metadata -> every thread agrees.
static int ggml_cpu_add_rms_norm_match(const struct ggml_cgraph * cgraph, int node_n) {
    const struct ggml_tensor * add = cgraph->nodes[node_n];
    if (add->op != GGML_OP_ADD || node_n + 1 >= cgraph->n_nodes) {
        return 0;
    }
    const struct ggml_tensor * rms = cgraph->nodes[node_n + 1];
    const struct ggml_tensor * a   = add->src[0];
    const struct ggml_tensor * b   = add->src[1];
    if (rms->op != GGML_OP_RMS_NORM || rms->src[0] != add ||
        (rms->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        !ggml_cpu_add_rms_f32c(add) || !ggml_cpu_add_rms_f32c(rms) ||
        !ggml_cpu_add_rms_f32c(a) || !ggml_cpu_add_rms_f32c(b) ||
        !ggml_are_same_shape(a, add) || !ggml_are_same_shape(b, add) || !ggml_are_same_shape(rms, add) ||
        !ggml_cpu_add_rms_alias_ok(add, a) || !ggml_cpu_add_rms_alias_ok(add, b)) {
        return 0;
    }
    if (node_n + 2 < cgraph->n_nodes) {
        const struct ggml_tensor * mul = cgraph->nodes[node_n + 2];
        if (mul->op == GGML_OP_MUL && ((mul->src[0] == rms) != (mul->src[1] == rms))) {
            const struct ggml_tensor * gamma = (mul->src[0] == rms) ? mul->src[1] : mul->src[0];
            if (ggml_node_get_use_count(cgraph, node_n + 1) == 1 &&
                (rms->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                (mul->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                !ggml_cpu_mm_ranges_overlap(rms, add) &&
                ggml_cpu_add_rms_f32c(mul) && ggml_cpu_add_rms_f32c(gamma) &&
                ggml_are_same_shape(mul, add) &&
                gamma->ne[0] == add->ne[0] && ggml_nrows(gamma) == 1 &&
                ggml_cpu_add_rms_alias_ok(mul, a) && ggml_cpu_add_rms_alias_ok(mul, b) &&
                ggml_cpu_add_rms_alias_ok(mul, add) &&
                !ggml_cpu_mm_ranges_overlap(mul, gamma) && !ggml_cpu_mm_ranges_overlap(add, gamma)) {
                return 3;
            }
        }
    }
    if (ggml_cpu_add_rms_alias_ok(rms, a) && ggml_cpu_add_rms_alias_ok(rms, b) &&
        ggml_cpu_add_rms_alias_ok(rms, add)) {
        return 2;
    }
    return 0;
}

// number of adjacent sibling MUL_MAT nodes starting at node_n (>= 2 to fuse), 0 otherwise.
// Every thread evaluates the same predicate on the same graph metadata, so the team agrees.
static int ggml_cpu_mm_sibling_group(
        const struct ggml_cgraph * cgraph, int node_n, const struct ggml_compute_params * params) {
    const struct ggml_tensor * first = cgraph->nodes[node_n];
    const struct ggml_tensor * x     = first->src[1];
    if (x == NULL || x->type != GGML_TYPE_F32 || x->data == NULL || !ggml_is_contiguous(x) ||
        x->ne[1] < 1 || x->ne[1] > 8 || x->ne[2] != 1 || x->ne[3] != 1) {
        return 0;
    }
    if (!ggml_cpu_mm_sibling_ok(first, x)) {
        return 0;
    }
    int k = 1;
    bool any_q8 = first->src[0]->type == GGML_TYPE_Q8_0;
    while (k < GGML_CPU_MM_SIBLING_MAX && node_n + k < cgraph->n_nodes) {
        const struct ggml_tensor * t = cgraph->nodes[node_n + k];
        if (!ggml_cpu_mm_sibling_ok(t, x)) {
            break;
        }
        any_q8 = any_q8 || t->src[0]->type == GGML_TYPE_Q8_0;
        k++;
    }
    if (k < 2) {
        return 0;
    }
    // the allocator never aliases live tensors; verify anyway, the fused pass reads x while
    // writing every sibling's dst
    for (int i = 0; i < k; i++) {
        const struct ggml_tensor * ti = cgraph->nodes[node_n + i];
        if (ggml_cpu_mm_ranges_overlap(ti, x)) {
            return 0;
        }
        for (int j = i + 1; j < k; j++) {
            if (ggml_cpu_mm_ranges_overlap(ti, cgraph->nodes[node_n + j])) {
                return 0;
            }
        }
    }
    const size_t q8_need = (size_t) x->ne[1] * ggml_row_size(GGML_TYPE_Q8_0, x->ne[0]);
    if (any_q8 && q8_need > 65536u &&
        (params->wdata == NULL || params->wsize < (size_t) params->nth * q8_need)) {
        return 0;
    }
    return k;
}

static inline int64_t ggml_cpu_mm_ceil_div_nonneg(int64_t a, int64_t b) {
    return a <= 0 ? 0 : (a + b - 1) / b;
}

static void ggml_compute_forward_mul_mat_siblings(
        const struct ggml_compute_params * params,
        const struct ggml_cgraph         * cgraph,
        int node_n, int k) {
    const struct ggml_tensor * x = cgraph->nodes[node_n]->src[1];
    const int64_t ne10 = x->ne[0];
    const int64_t ne11 = x->ne[1];
    const int ith = params->ith;
    const int nth = params->nth;

    // byte-balanced split of the concatenated weight rows
    int64_t row_bytes[GGML_CPU_MM_SIBLING_MAX];
    int64_t total = 0;
    for (int s = 0; s < k; s++) {
        const struct ggml_tensor * w = cgraph->nodes[node_n + s]->src[0];
        row_bytes[s] = (int64_t) ggml_row_size(w->type, w->ne[0]);
        total += row_bytes[s] * w->ne[1];
    }
    const int64_t b0 = (total * ith) / nth;
    const int64_t b1 = (total * (ith + 1)) / nth;

    // private Q8_0 activation (stack-resident <=64 KiB for zero wdata limit & private L1, else wdata)
    const size_t q8_row_bytes = ggml_row_size(GGML_TYPE_Q8_0, ne10);
    const size_t q8_need = (size_t) ne11 * q8_row_bytes;
    _Alignas(64) char stack_xq[65536];
    const void * xq = NULL;
    int64_t off = 0;
    for (int s = 0; s < k; s++) {
        struct ggml_tensor * t = cgraph->nodes[node_n + s];
        const struct ggml_tensor * w = t->src[0];
        const int64_t nr = w->ne[1];
        int64_t r0 = ggml_cpu_mm_ceil_div_nonneg(b0 - off, row_bytes[s]);
        int64_t r1 = ggml_cpu_mm_ceil_div_nonneg(b1 - off, row_bytes[s]);
        off += row_bytes[s] * nr;
        if (r0 > nr) r0 = nr;
        if (r1 > nr) r1 = nr;
        if (r0 >= r1) {
            continue;
        }
        const enum ggml_type vdt = type_traits_cpu[w->type].vec_dot_type;
        const char * xr = (const char *) x->data;
        size_t x_row_bytes = (size_t) ne10 * sizeof(float);
        if (vdt != x->type) {
            GGML_ASSERT(vdt == GGML_TYPE_Q8_0);
            if (xq == NULL) {
                char * wp = (q8_need <= sizeof(stack_xq))
                    ? stack_xq
                    : ((char *) params->wdata + (size_t) ith * q8_need);
                for (int64_t c = 0; c < ne11; c++) {
                    type_traits_cpu[vdt].from_float((const float *) x->data + c * ne10, wp + c * q8_row_bytes, ne10);
                }
                xq = wp;
            }
            xr = (const char *) xq;
            x_row_bytes = q8_row_bytes;
        }
        ggml_vec_dot_t const vec_dot = type_traits_cpu[w->type].vec_dot;
        const char * wrow = (const char *) w->data;
        const size_t nb01 = w->nb[1];
        float * dst = (float *) t->data;
        const size_t dst_col_stride = t->nb[1] / sizeof(float);
        if (ne11 == 1) {
            for (int64_t r = r0; r < r1; r++) {
                vec_dot((int) ne10, &dst[r], 0, wrow + r * nb01, 0, xr, 0, 1);
            }
        } else {
            // Reuse each weight row in L1 across all ne11 MTP-verify columns (row-exact with ne11==1)
            for (int64_t r = r0; r < r1; r++) {
                const char * wr = wrow + r * nb01;
                for (int64_t c = 0; c < ne11; c++) {
                    vec_dot((int) ne10, &dst[r + c * dst_col_stride], 0, wr, 0, xr + c * x_row_bytes, 0, 1);
                }
            }
        }
    }

    if (ith == 0) {
        // log every NEW maximum group size, not only the first group in time: the first fused
        // group of a run can be a 2-sibling pair (e.g. shared-expert gate/up) while the GDN
        // in-projections fuse as 4 in the same graphs. Thread 0 only, so no race.
        static int max_k_logged = 0;
        ggml_cpu_mm_sibling_fuse_calls++;
        if (k > max_k_logged) {
            max_k_logged = k;
            fprintf(stderr, "[mm-sibling] ACTIVE: GGML_Q38FN_GDNPROJ_FUSE fused %d sibling MUL_MATs (max so far; ne00=%lld total_bytes=%lld nth=%d)\n",
                    k, (long long) ne10, (long long) total, nth);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// AK-CPU-MOE-WSUM-FOLD (GGML_MOE_WSUM_FOLD, default ON; =0 disables). The MoE tail is
//   X = MUL_MAT_ID(down)  [n_embd, n_used, n_tok]
//   M = MUL(X, w)         w = [1, n_used, n_tok]   ("ffn_moe_weighted")
//   V_k = VIEW(M, expert k), A_1 = ADD(V_0, V_1), A_k = ADD(A_{k-1}, V_k)  ("ffn_moe_out" = A_{n_used-1})
// i.e. 1 + (n_used - 1) nodes and as many full passes. With the knob on, the MUL node computes the
// final sum directly into A_{n_used-1} and the views/ADDs are consumed by the fusion (one pass, one
// barrier). Per element the arithmetic is the stock one in the stock order -- p_k = x_k * w_k rounded
// to F32, then ((p_0 + p_1) + p_2) + ... -- with FP contraction disabled so no FMA can merge a product
// into the running sum -> bit-identical. The MUL_MAT_ID itself is not touched (iqk owns it).
// Any extra consumer of M, a view or an intermediate sum, an OUTPUT flag, or a non-adjacent node
// sequence keeps the stock nodes.
// ---------------------------------------------------------------------------------------------
static bool ggml_cpu_moe_wsum_fold = false;          // set once in ggml_cpu_init()
static atomic_llong ggml_cpu_moe_wsum_fold_hits = 0; // fused MoE tails executed

long long ggml_cpu_moe_wsum_fold_count(void) {
    return atomic_load_explicit(&ggml_cpu_moe_wsum_fold_hits, memory_order_relaxed);
}

// returns the index of the final ADD when nodes[node_n] heads a foldable MoE tail, else -1
static int ggml_cpu_moe_wsum_match(const struct ggml_cgraph * cgraph, int node_n) {
    const struct ggml_tensor * M = cgraph->nodes[node_n];
    if (M->op != GGML_OP_MUL || M->type != GGML_TYPE_F32 || (M->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return -1;
    }
    const struct ggml_tensor * X = M->src[0];
    const struct ggml_tensor * w = M->src[1];
    if (X == NULL || w == NULL || X->op != GGML_OP_MUL_MAT_ID || X->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(X) || !ggml_is_contiguous(M) || !ggml_are_same_shape(X, M) || X->ne[3] != 1) {
        return -1;
    }
    const int64_t n_embd = X->ne[0], n_used = X->ne[1], n_tok = X->ne[2];
    if (n_used < 2 || w->ne[0] != 1 || w->ne[1] != n_used || w->ne[2] != n_tok || w->ne[3] != 1) {
        return -1;
    }
    if (!ggml_node_has_n_uses(cgraph, node_n, (int32_t) n_used)) {
        return -1;
    }
    const struct ggml_tensor * views[512];
    if (n_used > (int64_t) (sizeof(views) / sizeof(views[0]))) {
        return -1;
    }
    int j = node_n + 1;
    int nv = 0;
    // the n_used views of M, in expert order
    for (; j < cgraph->n_nodes && nv < n_used; j++, nv++) {
        const struct ggml_tensor * v = cgraph->nodes[j];
        if (v->op != GGML_OP_VIEW || v->view_src != M || v->src[0] != M || v->type != GGML_TYPE_F32 ||
            v->view_offs != (size_t) nv * M->nb[1] || v->ne[0] != n_embd || v->ne[1] != n_tok ||
            v->ne[2] != 1 || v->ne[3] != 1 || v->nb[0] != sizeof(float) || v->nb[1] != M->nb[2] ||
            (v->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, j) != 1) {
            return -1;
        }
        views[nv] = v;
    }
    if (nv != n_used) {
        return -1;
    }
    // the ADD chain
    const struct ggml_tensor * prev = views[0];
    for (int64_t k = 1; k < n_used; k++, j++) {
        if (j >= cgraph->n_nodes) {
            return -1;
        }
        const struct ggml_tensor * a = cgraph->nodes[j];
        if (a->op != GGML_OP_ADD || a->type != GGML_TYPE_F32 || (a->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            !((a->src[0] == prev && a->src[1] == views[k]) || (a->src[0] == views[k] && a->src[1] == prev)) ||
            a->ne[0] != n_embd || a->ne[1] != n_tok || a->ne[2] != 1 || a->ne[3] != 1 || !ggml_is_contiguous(a) ||
            a->data == NULL || a->view_src != NULL) {
            return -1;
        }
        if (k < n_used - 1 && ((a->flags & GGML_TENSOR_FLAG_OUTPUT) || !ggml_node_has_n_uses(cgraph, j, 1))) {
            return -1;
        }
        prev = a;
    }
    // Buffer-lifetime safety guard: in the unfused graph ggml-gallocr frees X and w after M,
    // so the final ADD `prev` (`out`) can be allocated overlapping X or w! Writing `out` while
    // reading X/w across threads corrupts unread expert/token slices. Refuse overlapping cases.
    if (ggml_cpu_mm_ranges_overlap(prev, X) || ggml_cpu_mm_ranges_overlap(prev, w)) {
        return -1;
    }
    return j - 1;
}

// OPT-165 (GGML_CPU_MOE_WSUM_RESIDUAL_FUSE=1, default OFF): fold up to 2 trailing F32 ADD(prev, extra)
// nodes (shared-expert / residual) into the MOE_WSUM_FOLD epilogue: ((moe_sum + e1) + e2), same order as
// stock -> bit-identical. Intermediate must have exactly one consumer, not OUTPUT, not a view; extra must
// match shape, be contiguous, not be a fused node, and not overlap the final dst. Saves 1-2 barriers.
static atomic_llong ggml_cpu_moe_wsum_resid_hits = 0; // fused executions with >= 1 trailing ADD
static atomic_llong ggml_cpu_moe_wsum_resid_adds = 0; // trailing ADD nodes folded (== barriers saved)

long long ggml_cpu_moe_wsum_resid_count(void) {
    return atomic_load_explicit(&ggml_cpu_moe_wsum_resid_hits, memory_order_relaxed);
}
long long ggml_cpu_moe_wsum_resid_adds_count(void) {
    return atomic_load_explicit(&ggml_cpu_moe_wsum_resid_adds, memory_order_relaxed);
}

static bool ggml_cpu_moe_wsum_resid_enabled(void) {
    static atomic_int v = -1;
    int r = atomic_load_explicit(&v, memory_order_relaxed);
    if (r < 0) {
        const char * e = getenv("GGML_CPU_MOE_WSUM_RESIDUAL_FUSE");
        r = (e == NULL || strcmp(e, "0") != 0) ? 1 : 0;
        atomic_store_explicit(&v, r, memory_order_relaxed);
    }
    return r != 0;
}

// returns number of trailing ADDs (0..2) foldable after the fold ending at nodes[last]; fills e[]
static int ggml_cpu_moe_wsum_resid_match(const struct ggml_cgraph * cgraph, int node_n, int last,
                                         const struct ggml_tensor * e[2]) {
    const struct ggml_tensor * M = cgraph->nodes[node_n];
    const struct ggml_tensor * X = M->src[0];
    const struct ggml_tensor * w = M->src[1];
    const struct ggml_tensor * prev = cgraph->nodes[last];
    int n = 0;
    for (int j = last + 1; j < cgraph->n_nodes && n < 2; j++) {
        const struct ggml_tensor * a = cgraph->nodes[j];
        if ((prev->flags & GGML_TENSOR_FLAG_OUTPUT) || !ggml_node_has_n_uses(cgraph, j - 1, 1)) {
            break;
        }
        if (a->op != GGML_OP_ADD || a->type != GGML_TYPE_F32 || (a->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            !ggml_are_same_shape(a, prev) || !ggml_is_contiguous(a) || a->data == NULL || a->view_src != NULL) {
            break;
        }
        const struct ggml_tensor * x = a->src[0] == prev ? a->src[1] : (a->src[1] == prev ? a->src[0] : NULL);
        if (x == NULL || x == prev || x->type != GGML_TYPE_F32 || x->data == NULL || !ggml_are_same_shape(x, a) ||
            !ggml_is_contiguous(x)) {
            break;
        }
        bool bad = false;
        for (int q = node_n; q <= j && !bad; q++) {
            const struct ggml_tensor * f = cgraph->nodes[q];
            bad = (x == f) || (x->view_src != NULL && x->view_src == f);
        }
        // dst must not overlap any input read during the fused pass (X, w, all extras)
        if (bad || ggml_cpu_mm_ranges_overlap(a, x) || ggml_cpu_mm_ranges_overlap(a, X) ||
            ggml_cpu_mm_ranges_overlap(a, w) || (n == 1 && ggml_cpu_mm_ranges_overlap(a, e[0]))) {
            break;
        }
        e[n++] = x;
        prev = a;
    }
    return n;
}

// OPT-207 (GGML_CPU_ADD3_RESIDUAL_FUSE=1, default OFF): ADD(ADD(a,b),c) -> one pass (a+b)+c, bit-exact.
// MoE tail moe_out + shared_expert + residual (DS41F deepseek2.cpp:412-416, Nemotron-H). Saves 1 barrier and
// the intermediate write/read. Guards: both ADDs COMPUTE, F32, contiguous, same shape, adjacent; intermediate
// has exactly 1 use, not OUTPUT, not a view, and c is not (a view of) it; dst == or disjoint from a/b/c.
static atomic_llong ggml_cpu_add3_resid_hits = 0;

long long ggml_cpu_add3_resid_count(void) {
    return atomic_load_explicit(&ggml_cpu_add3_resid_hits, memory_order_relaxed);
}

static bool ggml_cpu_add3_resid_enabled(void) {
    static atomic_int v = -1;
    int r = atomic_load_explicit(&v, memory_order_relaxed);
    if (r < 0) {
        const char * e = getenv("GGML_CPU_ADD3_RESIDUAL_FUSE");
        r = (e == NULL || strcmp(e, "0") != 0) ? 1 : 0;
        atomic_store_explicit(&v, r, memory_order_relaxed);
    }
    return r != 0;
}

static bool ggml_cpu_add3_f32_ok(const struct ggml_tensor * t, const struct ggml_tensor * ref) {
    return t != NULL && t->type == GGML_TYPE_F32 && t->data != NULL && ggml_is_contiguous(t) &&
           ggml_are_same_shape(t, ref);
}

static bool ggml_cpu_add3_alias_ok(const struct ggml_tensor * dst, const struct ggml_tensor * x) {
    return dst->data == x->data || !ggml_cpu_mm_ranges_overlap(dst, x);
}

// returns the fused dst (nodes[node_n+1]) and fills *c, or NULL
static struct ggml_tensor * ggml_cpu_add3_resid_match(const struct ggml_cgraph * cgraph, int node_n,
                                                      const struct ggml_tensor ** c) {
    const struct ggml_tensor * A = cgraph->nodes[node_n];
    if (A->op != GGML_OP_ADD || node_n + 1 >= cgraph->n_nodes) {
        return NULL;
    }
    struct ggml_tensor * B = cgraph->nodes[node_n + 1];
    if (B->op != GGML_OP_ADD || (A->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        (B->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (A->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        A->view_src != NULL || B->view_src != NULL || !ggml_node_has_n_uses(cgraph, node_n, 1)) {
        return NULL;
    }
    const struct ggml_tensor * x = B->src[0] == A ? B->src[1] : (B->src[1] == A ? B->src[0] : NULL);
    if (x == NULL || x == A || x->view_src == A || !ggml_cpu_add3_f32_ok(A, A) || !ggml_cpu_add3_f32_ok(B, A) ||
        !ggml_cpu_add3_f32_ok(A->src[0], A) || !ggml_cpu_add3_f32_ok(A->src[1], A) || !ggml_cpu_add3_f32_ok(x, A)) {
        return NULL;
    }
    if (ggml_cpu_mm_ranges_overlap(x, A) || ggml_cpu_mm_ranges_overlap(A->src[0], A) ||
        ggml_cpu_mm_ranges_overlap(A->src[1], A) ||
        !ggml_cpu_add3_alias_ok(B, A->src[0]) || !ggml_cpu_add3_alias_ok(B, A->src[1]) ||
        !ggml_cpu_add3_alias_ok(B, x)) {
        return NULL;
    }
    // do not steal B from an OPT-29 ADD->RMS_NORM fusion
    if (ggml_cpu_add_rms_norm_fuse_enabled() && ggml_cpu_add_rms_norm_match(cgraph, node_n + 1) > 0) {
        return NULL;
    }
    *c = x;
    return B;
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
static void ggml_cpu_moe_wsum_compute(const struct ggml_compute_params * params, const struct ggml_tensor * M,
                                      struct ggml_tensor * out, const struct ggml_tensor * e1,
                                      const struct ggml_tensor * e2) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const struct ggml_tensor * X = M->src[0];
    const struct ggml_tensor * w = M->src[1];
    const int64_t n_embd = X->ne[0], n_used = X->ne[1], n_tok = X->ne[2];

    // partition (token, 64-element block) work items across the team; order within an element is fixed
    const int64_t nblk  = (n_embd + 63) / 64;
    const int64_t items = nblk * n_tok;
    const int64_t per   = (items + params->nth - 1) / params->nth;
    const int64_t it0   = per * params->ith;
    const int64_t it1   = MIN(it0 + per, items);

    for (int64_t it = it0; it < it1; it++) {
        const int64_t t  = it / nblk;
        const int64_t i0 = (it % nblk) * 64;
        const int64_t i1 = MIN(i0 + 64, n_embd);
        const float * wt = (const float *) ((const char *) w->data + t * w->nb[2]);
        float * o = (float *) ((char *) out->data + t * out->nb[1]);
        const float * x0 = (const float *) ((const char *) X->data + t * X->nb[2]);
        const float w0 = *wt;
        const float * r1 = e1 ? (const float *) ((const char *) e1->data + t * e1->nb[1]) : NULL;
        const float * r2 = e2 ? (const float *) ((const char *) e2->data + t * e2->nb[1]) : NULL;
        int64_t i = i0;
#if defined(__AVX512F__)
        {
            const __m512 vw0 = _mm512_set1_ps(w0);
            for (; i + 16 <= i1; i += 16) {
                __m512 acc = _mm512_mul_ps(_mm512_loadu_ps(x0 + i), vw0);
                for (int64_t k = 1; k < n_used; k++) {
                    const float * xk = (const float *) ((const char *) X->data + k * X->nb[1] + t * X->nb[2]);
                    const float wk = *(const float *) ((const char *) wt + k * w->nb[1]);
                    acc = _mm512_add_ps(acc, _mm512_mul_ps(_mm512_loadu_ps(xk + i), _mm512_set1_ps(wk)));
                }
                if (r1) { acc = _mm512_add_ps(acc, _mm512_loadu_ps(r1 + i)); }
                if (r2) { acc = _mm512_add_ps(acc, _mm512_loadu_ps(r2 + i)); }
                _mm512_storeu_ps(o + i, acc);
            }
        }
#endif
        for (; i < i1; i++) {
            float acc = x0[i] * w0;
            for (int64_t k = 1; k < n_used; k++) {
                const float * xk = (const float *) ((const char *) X->data + k * X->nb[1] + t * X->nb[2]);
                const float wk = *(const float *) ((const char *) wt + k * w->nb[1]);
                const float p = xk[i] * wk;
                acc = acc + p;
            }
            if (r1) { acc = acc + r1[i]; }
            if (r2) { acc = acc + r2[i]; }
            o[i] = acc;
        }
    }
    if (params->ith == 0) {
        const long long n = atomic_fetch_add_explicit(&ggml_cpu_moe_wsum_fold_hits, 1, memory_order_relaxed) + 1;
        ggml_cpu_lever_witness("moe-wsum-fold", "GGML_MOE_WSUM_FOLD_QUIET", n);
        if (e1) {
            atomic_fetch_add_explicit(&ggml_cpu_moe_wsum_resid_hits, 1, memory_order_relaxed);
            atomic_fetch_add_explicit(&ggml_cpu_moe_wsum_resid_adds, e2 ? 2 : 1, memory_order_relaxed);
        }
    }
}

// OPT-205 (GGML_CPU_GDN_DT_SIGMOID_FUSE=1, default OFF; never under use_ref):
//  (W48-4 ADD->SOFTPLUS->MUL dropped: scalar fused pass measured 3-24x slower than stock vectorized ops)
//  (W48-3) SIGMOID(z) -> MUL(a, sig) incl. row-broadcast sig (shared-expert gate [1,T]) -> 1 pass, saves 1 barrier
// Every consumed node must be COMPUTE-flagged, intermediates must have exactly one use (no view / OUTPUT), all
// tensors F32, chain nodes contiguous, broadcast operands with nb0 == 4, dst never partially overlapping an input.
static atomic_llong ggml_cpu_opt205_sig_hits = 0;
long long ggml_cpu_gdn_dt_fuse_count(void)     { return 0; }  // W48-4 dropped
long long ggml_cpu_sigmoid_bmul_fuse_count(void) { return atomic_load_explicit(&ggml_cpu_opt205_sig_hits, memory_order_relaxed); }

static bool ggml_cpu_opt205_enabled(void) {
    static _Atomic int v = -1;
    int r = atomic_load_explicit(&v, memory_order_relaxed);
    if (r < 0) {
        const char * e = getenv("GGML_CPU_GDN_DT_SIGMOID_FUSE");
        const char * vec = getenv("GGML_VEC_SIGMOID");
        r = ((e == NULL || strcmp(e, "0") != 0) && (vec == NULL || atoi(vec) == 0) &&
             !ggml_cpu_gelu_erf_sigmoid_avx512_enabled()) ? 1 : 0;
        atomic_store_explicit(&v, r, memory_order_relaxed);
    }
    return r != 0;
}

static inline bool ggml_cpu_opt205_f32c(const struct ggml_tensor * t) {
    return t != NULL && t->type == GGML_TYPE_F32 && t->data != NULL && ggml_is_contiguous(t);
}
static inline bool ggml_cpu_opt205_bcast(const struct ggml_tensor * b, const struct ggml_tensor * d) {
    return b != NULL && b->type == GGML_TYPE_F32 && b->data != NULL && b->nb[0] == sizeof(float) &&
           ggml_can_repeat(b, d) && (b->ne[0] == 1 || b->ne[0] == d->ne[0]);
}
// dst may only alias src exactly (same data, same shape, both contiguous) or not at all
static inline bool ggml_cpu_opt205_alias_ok(const struct ggml_tensor * dst, const struct ggml_tensor * s) {
    if (!ggml_cpu_mm_ranges_overlap(dst, s)) {
        return true;
    }
    return dst->data == s->data && ggml_are_same_shape(dst, s) && ggml_is_contiguous(s);
}
static inline bool ggml_cpu_opt205_in_chain(const struct ggml_tensor * t, const struct ggml_tensor * const * c, int n) {
    for (int k = 0; k < n; k++) {
        if (t == c[k] || (t->view_src != NULL && t->view_src == c[k])) {
            return true;
        }
    }
    return false;
}

// returns 1 on SIGMOID->MUL match at node_n, else 0
static int ggml_cpu_opt205_sig_match(const struct ggml_cgraph * cgraph, int node_n) {
    if (node_n + 1 >= cgraph->n_nodes) return 0;
    const struct ggml_tensor * sig = cgraph->nodes[node_n];
    const struct ggml_tensor * mul = cgraph->nodes[node_n + 1];
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || mul->op != GGML_OP_MUL) return 0;
    if ((sig->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (mul->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) return 0;
    if (!ggml_node_has_n_uses(cgraph, node_n, 1)) return 0;
    const struct ggml_tensor * z = sig->src[0];
    const struct ggml_tensor * a = NULL;
    if (mul->src[1] == sig && mul->src[0] != sig) {
        a = mul->src[0];
    } else if (mul->src[0] == sig && mul->src[1] != sig && mul->src[1] && ggml_are_same_shape(mul->src[1], sig)) {
        a = mul->src[1];
    } else {
        return 0;
    }
    if (!ggml_cpu_opt205_f32c(z) || !ggml_cpu_opt205_f32c(sig) || !ggml_cpu_opt205_f32c(a) ||
        !ggml_cpu_opt205_f32c(mul) || !ggml_are_same_shape(z, sig) || !ggml_are_same_shape(mul, a) ||
        !ggml_cpu_opt205_bcast(sig, a)) return 0;
    const struct ggml_tensor * chain[2] = { sig, mul };
    if (ggml_cpu_opt205_in_chain(z, chain, 2) || ggml_cpu_opt205_in_chain(a, chain, 2)) return 0;
    if (ggml_cpu_mm_ranges_overlap(sig, a) || ggml_cpu_mm_ranges_overlap(sig, mul) ||
        ggml_cpu_mm_ranges_overlap(sig, z)) return 0;
    if (!ggml_cpu_opt205_alias_ok(mul, a)) return 0;
    // z is re-read across broadcast rows: dst must never overlap it then; same shape allows exact alias only
    if (ggml_are_same_shape(sig, mul) ? !ggml_cpu_opt205_alias_ok(mul, z) : ggml_cpu_mm_ranges_overlap(mul, z)) return 0;
    return 1;
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
static void ggml_cpu_opt205_sig_compute(const struct ggml_compute_params * params, const struct ggml_tensor * sig,
                                        const struct ggml_tensor * mul) {
    const struct ggml_tensor * z = sig->src[0];
    const struct ggml_tensor * a = mul->src[0] == sig ? mul->src[1] : mul->src[0];
    const bool sig_first = mul->src[0] == sig;
    const int64_t ne0 = mul->ne[0], ne1 = mul->ne[1], ne2 = mul->ne[2];
    const int64_t nr  = ggml_nrows(mul);
    const int64_t per = (nr + params->nth - 1) / params->nth;
    const int64_t r0  = per * params->ith, r1 = MIN(r0 + per, nr);
    for (int64_t r = r0; r < r1; r++) {
        const int64_t i3 = r / (ne1 * ne2), i2 = (r / ne1) % ne2, i1 = r % ne1;
        const float * ap = (const float *) a->data + r * ne0;
        float * op = (float *) mul->data + r * ne0;
        const int64_t zr = (i1 % sig->ne[1]) + (i2 % sig->ne[2]) * sig->ne[1] + (i3 % sig->ne[3]) * sig->ne[1] * sig->ne[2];
        const float * zp = (const float *) z->data + zr * sig->ne[0];
        if (sig->ne[0] == 1) {
            const float s = 1.f / (1.f + expf(-zp[0]));
            for (int64_t i = 0; i < ne0; i++) {
                op[i] = sig_first ? s * ap[i] : ap[i] * s;
            }
        } else {
            for (int64_t i = 0; i < ne0; i++) {
                const float s = 1.f / (1.f + expf(-zp[i]));
                op[i] = sig_first ? s * ap[i] : ap[i] * s;
            }
        }
    }
    if (params->ith == 0) {
        atomic_fetch_add_explicit(&ggml_cpu_opt205_sig_hits, 1, memory_order_relaxed);
    }
}
#if defined(GGML_USE_IQK_MULMAT)
static bool ggml_cpu_mmid_down_wsum_enabled(void) {
    static atomic_int cached = -1;
    int v = atomic_load_explicit(&cached, memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_MMID_DOWN_WSUM_FUSE");
        v = (e == NULL || strcmp(e, "0") != 0);
        atomic_store_explicit(&cached, v, memory_order_relaxed);
    }
    return v != 0;
}

static int ggml_cpu_try_mmid_down_wsum(const struct ggml_cgraph * g, int n,
                                      const struct ggml_compute_params * params) {
    const struct ggml_tensor * x = g->nodes[n];
    if (params->use_ref || !ggml_cpu_moe_wsum_fold || x->op != GGML_OP_MUL_MAT_ID ||
        !ggml_cpu_mmid_down_wsum_enabled() || n + 1 >= g->n_nodes ||
        (x->flags & GGML_TENSOR_FLAG_OUTPUT) || x->view_src || !ggml_node_has_n_uses(g, n, 1)) {
        return 0;
    }
    const struct ggml_tensor * mul = g->nodes[n + 1];
    if (mul->src[0] != x) {
        return 0;
    }
    const int last = ggml_cpu_moe_wsum_match(g, n + 1);
    if (last < 0) {
        return 0;
    }
    const struct ggml_tensor * e[2] = { NULL, NULL };
    const int nr = ggml_cpu_moe_wsum_resid_enabled() ? ggml_cpu_moe_wsum_resid_match(g, n + 1, last, e) : 0;
    struct ggml_tensor * out = g->nodes[last + nr];
    for (int j = n; j <= last + nr; ++j) {
        const struct ggml_tensor * t = g->nodes[j];
        if (!(t->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            (t->flags & (GGML_CPU_TFLAG_HC_SKIP | GGML_CPU_TFLAG_HC_ANCHOR))) {
            return 0;
        }
    }
    const struct ggml_tensor * inputs[] = { x->src[0], x->src[1], x->src[2], mul->src[1], e[0], e[1] };
    for (size_t j = 0; j < sizeof(inputs) / sizeof(inputs[0]); ++j) {
        const struct ggml_tensor * t = inputs[j];
        if (t && (!t->data || ggml_cpu_mm_ranges_overlap(out, t))) {
            return 0;
        }
        // Every external input must already exist at the MMID node.
        for (int k = n; t && k <= last + nr; ++k) {
            if (t == g->nodes[k] || t->view_src == g->nodes[k]) {
                return 0;
            }
        }
    }
    if (!ggml_iqk_try_mmid_down_wsum(params, x, mul->src[1], out, e[0], e[1])) {
        return 0;
    }
    return last + nr - n;
}
#endif

static atomic_llong ggml_cpu_bcast_sigmoid_mul_add_hits[2];

long long ggml_cpu_bcast_sigmoid_mul_add_count(int add);
long long ggml_cpu_bcast_sigmoid_mul_add_count(int add) {
    return atomic_load_explicit(&ggml_cpu_bcast_sigmoid_mul_add_hits[add != 0], memory_order_relaxed);
}

static bool ggml_cpu_bcast_sigmoid_mul_add_enabled(void) {
    static atomic_int cached = -1;
    int v = atomic_load_explicit(&cached, memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_BCAST_SIGMOID_MUL_ADD_FUSE");
        // Default OFF (=1 opts in): Chain #138 bisect showed Qwen3.6 SHA drift (-7.3%).
        v = e != NULL && strcmp(e, "0") != 0 && e[0] != '\0';
        atomic_store_explicit(&cached, v, memory_order_relaxed);
    }
    return v != 0;
}

static bool ggml_cpu_bcast_sigmoid_mul_add_head(const struct ggml_cgraph * g, int n) {
    const struct ggml_tensor * sig = g->nodes[n];
    return ggml_cpu_bcast_sigmoid_mul_add_enabled() && n + 1 < g->n_nodes &&
        sig->op == GGML_OP_UNARY && ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID &&
        sig->ne[0] == 1 && g->nodes[n + 1]->op == GGML_OP_MUL &&
        (g->nodes[n + 1]->src[0] == sig || g->nodes[n + 1]->src[1] == sig);
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
static int ggml_cpu_bcast_sigmoid_mul_add(const struct ggml_cgraph * g, int n, const struct ggml_compute_params * p) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (p->use_ref || n + 1 >= g->n_nodes || !ggml_cpu_bcast_sigmoid_mul_add_enabled()) return 0;
    struct ggml_tensor * sig = g->nodes[n];
    struct ggml_tensor * mul = g->nodes[n + 1];
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || mul->op != GGML_OP_MUL ||
        !(sig->flags & GGML_TENSOR_FLAG_COMPUTE) || !(mul->flags & GGML_TENSOR_FLAG_COMPUTE) ||
        (sig->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(g, n) != 1) return 0;
    const struct ggml_tensor * z = sig->src[0];
    const struct ggml_tensor * a = mul->src[0] == sig ? mul->src[1] : (mul->src[1] == sig ? mul->src[0] : NULL);
    if (!ggml_cpu_opt205_f32c(z) || !ggml_cpu_opt205_f32c(sig) || !ggml_cpu_opt205_f32c(a) ||
        !ggml_cpu_opt205_f32c(mul) || !ggml_are_same_shape(z, sig) || !ggml_are_same_shape(a, mul) ||
        z->ne[0] != 1 || z->ne[1] < 1 || z->ne[1] > 64 || z->ne[2] != 1 || z->ne[3] != 1 ||
        a->ne[0] < 1 || a->ne[1] != z->ne[1] || a->ne[2] != 1 || a->ne[3] != 1 ||
        ggml_cpu_mm_ranges_overlap(sig, z) || ggml_cpu_mm_ranges_overlap(sig, a) ||
        ggml_cpu_mm_ranges_overlap(sig, mul) || ggml_cpu_mm_ranges_overlap(mul, z) ||
        !ggml_cpu_opt205_alias_ok(mul, a)) return 0;
    const struct ggml_tensor * b = NULL;
    struct ggml_tensor * dst = mul;
    int skip = 1;
    if (n + 2 < g->n_nodes && !(mul->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(g, n + 1) == 1) {
        struct ggml_tensor * add = g->nodes[n + 2];
        const struct ggml_tensor * candidate = add->src[0] == mul ? add->src[1] : (add->src[1] == mul ? add->src[0] : NULL);
        if (add->op == GGML_OP_ADD && (add->flags & GGML_TENSOR_FLAG_COMPUTE) &&
            ggml_cpu_opt205_f32c(candidate) && ggml_cpu_opt205_f32c(add) &&
            ggml_are_same_shape(candidate, mul) && ggml_are_same_shape(add, mul) &&
            !ggml_cpu_mm_ranges_overlap(candidate, mul) && !ggml_cpu_mm_ranges_overlap(candidate, sig) &&
            !ggml_cpu_mm_ranges_overlap(add, sig) && !ggml_cpu_mm_ranges_overlap(add, z) &&
            ggml_cpu_opt205_alias_ok(add, a) && ggml_cpu_opt205_alias_ok(add, candidate)) {
            b = candidate; dst = add; skip = 2;
        }
    }
    const int64_t width = a->ne[0], blocks = (width + 63) / 64, total = blocks * z->ne[1];
    const int64_t per = (total + p->nth - 1) / p->nth;
    int64_t last_t = -1;
    float s = 0;
    for (int64_t k = per * p->ith; k < MIN(total, per * (p->ith + 1)); ++k) {
        const int64_t t = k / blocks, begin = (k % blocks) * 64, end = MIN(begin + 64, width);
        if (t != last_t) {
            s = 1.f / (1.f + expf(-((const float *) z->data)[t]));
            last_t = t;
        }
        const float * ap = (const float *) a->data + t * width;
        const float * bp = b ? (const float *) b->data + t * width : NULL;
        float * dp = (float *) dst->data + t * width;
        int64_t j = begin;
#if defined(__AVX512F__)
        const __m512 vs = _mm512_set1_ps(s);
        for (; j + 16 <= end; j += 16) {
            const __m512 va = _mm512_loadu_ps(ap + j);
            __m512 v = mul->src[0] == sig ? _mm512_mul_ps(vs, va) : _mm512_mul_ps(va, vs);
            if (bp) v = dst->src[0] == mul ? _mm512_add_ps(v, _mm512_loadu_ps(bp + j)) : _mm512_add_ps(_mm512_loadu_ps(bp + j), v);
            _mm512_storeu_ps(dp + j, v);
        }
#endif
        for (; j < end; ++j) {
            const float v = mul->src[0] == sig ? s * ap[j] : ap[j] * s;
            dp[j] = bp ? (dst->src[0] == mul ? v + bp[j] : bp[j] + v) : v;
        }
    }
    if (p->ith == 0) atomic_fetch_add_explicit(&ggml_cpu_bcast_sigmoid_mul_add_hits[skip - 1], 1, memory_order_relaxed);
    return skip;
}

static bool ggml_cpu_sigmoid_mul_fuse_enabled(void) {
    static int v = -1;
    if (v < 0) {
        v = ggml_c27r6_env_bool_default_on(getenv("GGML_CPU_SIGMOID_MUL_FUSE")) ? 1 : 0;
    }
    return v == 1;
}

// [OPT-24 CSA2-SOFTPOOL] GGML_CPU_CSA2_SOFTPOOL=1 (default OFF).  DS41F CSA2 compressor (deepseek41.cpp:679-685):
//   values = CONT(PERMUTE(kv)) .. [GET_ROWS(score) RESHAPE PERMUTE] .. CONT(PERMUTE(score)) -> SOFT_MAX -> MUL(values, w)
//   -> SUM_ROWS -> PERMUTE -> CONT.  `js` is the CONT(scores) index.  Returns 0 (no match), 1 (fuse at js reading the
//   materialised `values`) or 2 (also skip CONT(values): the fused pass reads kv in its native layout).  Pure function of
//   graph metadata + cached env, so every thread and both call sites (CONT(values), CONT(scores)) agree.
static int ggml_cpu_csa2_softpool_match(
        const struct ggml_cgraph * cgraph, const int js, const struct ggml_compute_params * params,
        const struct ggml_cplan * cplan, int * iv_out, int * stage_out, int * sum_nth_out) {
    const uint32_t hc = GGML_CPU_TFLAG_HC_SKIP | GGML_CPU_TFLAG_HC_ANCHOR;
    if (js < 1 || js + 5 >= cgraph->n_nodes) {
        return 0;
    }
    struct ggml_tensor * cs = cgraph->nodes[js + 0];
    struct ggml_tensor * sm = cgraph->nodes[js + 1];
    struct ggml_tensor * mu = cgraph->nodes[js + 2];
    struct ggml_tensor * sr = cgraph->nodes[js + 3];
    struct ggml_tensor * pm = cgraph->nodes[js + 4];
    struct ggml_tensor * co = cgraph->nodes[js + 5];
    if (cs->op != GGML_OP_CONT || sm->op != GGML_OP_SOFT_MAX || mu->op != GGML_OP_MUL ||
        sr->op != GGML_OP_SUM_ROWS || pm->op != GGML_OP_PERMUTE || co->op != GGML_OP_CONT) {
        return 0;
    }
    struct ggml_tensor * va = mu->src[0];
    struct ggml_tensor * ps = cs->src[0];
    if (va == NULL || va->op != GGML_OP_CONT || ps == NULL || ps->op != GGML_OP_PERMUTE ||
        sm->src[0] != cs || sm->src[1] != NULL || sm->src[2] != NULL || mu->src[1] != sm ||
        sr->src[0] != mu || pm->src[0] != sr || co->src[0] != pm) {
        return 0;
    }
    struct ggml_tensor * pv = va->src[0];
    if (pv == NULL || pv->op != GGML_OP_PERMUTE) {
        return 0;
    }
    float scale = 1.0f, max_bias = 0.0f;
    memcpy(&scale,    (const float *) sm->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) sm->op_params + 1, sizeof(float));
    if (scale != 1.0f || max_bias != 0.0f) {
        return 0;
    }
    const int64_t R = ps->ne[0], C = ps->ne[1], NB = ps->ne[2];
    const struct ggml_tensor * f32s[] = { cs, sm, mu, sr, pm, co, va, ps, pv };
    for (size_t k = 0; k < sizeof(f32s)/sizeof(f32s[0]); ++k) {
        if (f32s[k]->type != GGML_TYPE_F32 || f32s[k]->data == NULL || f32s[k]->ne[3] != 1) {
            return 0;
        }
    }
    if (R < 2 || R > GGML_CSA2_SOFTPOOL_MAX_RATIO || C < 1 || NB < 1 ||
        !ggml_are_same_shape(pv, ps) || !ggml_are_same_shape(cs, ps) || !ggml_are_same_shape(va, ps) ||
        ps->nb[1] != sizeof(float) || pv->nb[1] != sizeof(float) ||
        !ggml_is_contiguous(cs) || !ggml_is_contiguous(va) || !ggml_is_contiguous(sm) || !ggml_is_contiguous(mu) ||
        !ggml_are_same_shape(mu, ps) || !ggml_are_same_shape(sm, ps) ||
        sr->ne[0] != 1 || sr->ne[1] != C || sr->ne[2] != NB ||
        pm->ne[0] != C || pm->ne[1] != 1 || pm->ne[2] != NB || pm->nb[0] != sr->nb[1] ||
        co->ne[0] != C || co->ne[1] != 1 || co->ne[2] != NB || !ggml_is_contiguous(co) ||
        (int64_t) va->nb[1] * 15 > INT32_MAX) {
        return 0;
    }
    // locate CONT(values): must precede js closely
    int iv = -1;
    for (int k = js - 1; k >= 0 && k >= js - 16; --k) {
        if (cgraph->nodes[k] == va) {
            iv = k;
            break;
        }
    }
    if (iv < 0) {
        return 0;
    }
    if (ggml_node_get_use_count(cgraph, iv)     != 1 || ggml_node_get_use_count(cgraph, js + 0) != 1 ||
        ggml_node_get_use_count(cgraph, js + 1) != 1 || ggml_node_get_use_count(cgraph, js + 2) != 1 ||
        ggml_node_get_use_count(cgraph, js + 3) != 1 || ggml_node_get_use_count(cgraph, js + 4) != 1) {
        return 0;
    }
    const struct ggml_tensor * inner[] = { va, cs, sm, mu, sr, pm };
    for (size_t k = 0; k < sizeof(inner)/sizeof(inner[0]); ++k) {
        if ((inner[k]->flags & (GGML_TENSOR_FLAG_OUTPUT | hc)) != 0 || (inner[k]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return 0;
        }
    }
    if ((co->flags & hc) != 0 || (co->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return 0;
    }
    // the fused head must actually reach ggml_cpu_try_fuse_ops (not be swallowed by a tiny_solo run)
    const bool solo_on = ggml_cpu_tiny_solo && params->nth > 1;
    if (solo_on && ggml_cpu_node_is_solo(cs)) {
        return 0;
    }
    // SUM_ROWS reduction order depends on its thread split; mirror tiny_solo's nth=1 serialization
    int sum_nth = params->nth;
    if (solo_on && ggml_cpu_node_is_solo(sr)) {
        const int nx = ggml_cpu_next_exec_node(cgraph, js + 4);
        if (ggml_cpu_node_is_solo(mu) || (nx < cgraph->n_nodes && ggml_cpu_node_is_solo(cgraph->nodes[nx]))) {
            sum_nth = 1;
        }
    }

    // mode 2: kv is read in place, so nothing written between CONT(values) and the fused head may alias it
    int mode = 2;
    for (int k = iv + 1; k < js; ++k) {
        const struct ggml_tensor * t = cgraph->nodes[k];
        if (ggml_op_is_empty(t->op)) {
            continue;
        }
        if (t->op != GGML_OP_GET_ROWS || ggml_cpu_mm_ranges_overlap(t, pv)) {
            mode = 1;
            break;
        }
    }
    if (mode == 2 && solo_on && ggml_cpu_node_is_solo(va)) {
        mode = 1;   // tiny_solo would compute CONT(values) anyway
    }
    const struct ggml_tensor * kvsrc = mode == 2 ? pv : va;
    const int stage = ggml_cpu_mm_ranges_overlap(co, kvsrc) || ggml_cpu_mm_ranges_overlap(co, ps);
    if (stage && (cplan->work_data == NULL || cplan->work_size < ggml_nbytes(co))) {
        return 0;
    }
    *iv_out      = iv;
    *stage_out   = stage;
    *sum_nth_out = sum_nth;
    return mode;
}

static bool ggml_cpu_mamba2_private(const struct ggml_cgraph * g, int first, int count) {
    for (int i = first; i < first + count; ++i) {
        if (g->nodes[i]->type != GGML_TYPE_F32 || ggml_node_get_use_count(g, i) != 1 ||
                (g->nodes[i]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return false;
        }
    }
    return true;
}

static bool ggml_cpu_mamba2_disjoint(const struct ggml_tensor * out, const struct ggml_tensor * input) {
    return input && input->type == GGML_TYPE_F32 && !ggml_cpu_mm_ranges_overlap(out, input);
}

static int ggml_cpu_try_mamba2(const struct ggml_cgraph * g, int i, const struct ggml_compute_params * params) {
    struct ggml_tensor * n = g->nodes[i];
    if (!ggml_cpu_mamba2_fuse_enabled() || n->type != GGML_TYPE_F32) {
        return 0;
    }
    if (n->op == GGML_OP_SSM_CONV && i + 2 < g->n_nodes && !n->src[2] &&
            ggml_get_op_params_i32(n, 0) == 0 && ggml_is_contiguous(n)) {
        struct ggml_tensor * add = g->nodes[i + 1];
        struct ggml_tensor * act = g->nodes[i + 2];
        const struct ggml_tensor * b = add->src[1];
        if (add->op == GGML_OP_ADD && add->src[0] == n &&
                act->op == GGML_OP_UNARY && ggml_get_unary_op(act) == GGML_UNARY_OP_SILU && act->src[0] == add &&
                ggml_cpu_mamba2_private(g, i, 2) && ggml_is_contiguous(act) && act->type == GGML_TYPE_F32 &&
                ggml_are_same_shape(n, add) && ggml_are_same_shape(n, act) &&
                b && ggml_is_vector(b) && ggml_is_contiguous(b) && b->ne[0] == n->ne[0] &&
                ggml_cpu_mamba2_disjoint(act, n->src[0]) && ggml_cpu_mamba2_disjoint(act, n->src[1]) &&
                ggml_cpu_mamba2_disjoint(act, b)) {
            ggml_compute_forward_mamba2_conv(params, n, b, act);
            return 2;
        }
    }
    if (n->op == GGML_OP_MUL && i + 5 < g->n_nodes && ggml_cpu_mamba2_private(g, i, 5)) {
        struct ggml_tensor * add = g->nodes[i + 1];
        struct ggml_tensor * gate = g->nodes[i + 2];
        struct ggml_tensor * view = g->nodes[i + 3];
        struct ggml_tensor * rms = g->nodes[i + 4];
        struct ggml_tensor * out = g->nodes[i + 5];
        const struct ggml_tensor * x = n->src[0];
        const struct ggml_tensor * d = n->src[1];
        const struct ggml_tensor * z = gate->src[0];
        const struct ggml_tensor * w = out->src[1];
        if (add->op != GGML_OP_ADD || add->src[1] != n || gate->op != GGML_OP_GLU ||
                ggml_get_glu_op(gate) != GGML_GLU_OP_SWIGLU || gate->src[1] != add ||
                ggml_get_op_params_i32(gate, 1) != 0 ||
                view->op != GGML_OP_RESHAPE || view->src[0] != gate ||
                rms->op != GGML_OP_RMS_NORM || rms->src[0] != view ||
                out->op != GGML_OP_MUL || out->src[0] != rms || !w || !z ||
                x->ne[0] != 64 || x->ne[1] != 128 || rms->ne[0] != 1024 || rms->ne[1] != 8 ||
                d->ne[0] != 1 || d->ne[1] != x->ne[1] || d->ne[2] != 1 || d->ne[3] != 1 ||
                w->ne[0] != rms->ne[0] || w->ne[1] != rms->ne[1] || w->ne[2] != 1 || w->ne[3] != 1 ||
                rms->ne[2] != x->ne[2] || rms->ne[3] != x->ne[3] ||
                !ggml_are_same_shape(x, n) || !ggml_are_same_shape(x, add) || !ggml_are_same_shape(x, gate) ||
                !ggml_are_same_shape(x, add->src[0]) || !ggml_are_same_shape(x, z) ||
                out->type != GGML_TYPE_F32 || !ggml_are_same_shape(rms, out) || !ggml_is_contiguous(out) || !ggml_is_contiguous(w) ||
                !ggml_is_contiguous(x) || !ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous(z) ||
                !ggml_cpu_mamba2_disjoint(gate, x) || !ggml_cpu_mamba2_disjoint(gate, d) ||
                !ggml_cpu_mamba2_disjoint(gate, add->src[0]) || !ggml_cpu_mamba2_disjoint(gate, z) ||
                !ggml_cpu_mamba2_disjoint(gate, w) || !ggml_cpu_mamba2_disjoint(out, gate) ||
                !ggml_cpu_mamba2_disjoint(out, w) || !ggml_is_contiguous(gate) ||
                view->data != gate->data) {
            return 0;
        }
        ggml_compute_forward_mamba2_tail(params, n, add, gate, rms, out);
        return 5;
    }
    return 0;
}

// OPT-28: GGML_CPU_SIGMOID_MUL_AVX512=1 (default OFF) vectorizes the SIGMOID->MUL fusion body via ggml_v_sigmoid
static bool ggml_cpu_sigmoid_mul_avx512_enabled(void) {
    static atomic_int v = -1;
    int c = atomic_load_explicit(&v, memory_order_relaxed);
    if (c < 0) {
        const char * e = getenv("GGML_CPU_SIGMOID_MUL_AVX512");
        c = (e == NULL || strcmp(e, "0") != 0) ? 1 : 0;
        atomic_store_explicit(&v, c, memory_order_relaxed);
    }
    return c == 1;
}

// Optional [CONT] -> SIGMOID -> RESHAPE* -> MUL fusion, reading the gate rows directly.
static _Atomic int ggml_cpu_sigmoid_mul_strided_cached = -1;
static inline bool ggml_cpu_sigmoid_mul_strided_enabled(void) {
    int v = atomic_load_explicit(&ggml_cpu_sigmoid_mul_strided_cached, memory_order_relaxed);
    if (v < 0) {
        const char * env = getenv("GGML_CPU_SIGMOID_MUL_STRIDED_AVX512");
        v = env && env[0] == '1' && env[1] == '\0';
        atomic_store_explicit(&ggml_cpu_sigmoid_mul_strided_cached, v, memory_order_relaxed);
    }
    return v == 1;
}

static int ggml_cpu_sigmoid_mul_strided_match(const struct ggml_cgraph * g, const int node_n,
                                              const struct ggml_tensor ** z_out, const struct ggml_tensor ** a_out) {
    const struct ggml_tensor * head = g->nodes[node_n];
    const struct ggml_tensor * sig  = head;
    const struct ggml_tensor * z    = NULL;
    int is = node_n;
    if (head->op == GGML_OP_CONT) {
        if (head->type != GGML_TYPE_F32 || head->view_src != NULL || head->src[0] == NULL || head->src[0]->type != GGML_TYPE_F32 ||
                ggml_node_get_use_count(g, node_n) != 1 || (head->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return 0;
        }
        is = node_n + 1;
        while (is < g->n_nodes && (ggml_op_is_empty(g->nodes[is]->op) ||
                (g->nodes[is]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0)) {
            if (ggml_cpu_node_consumes(g->nodes[is], head)) {
                return 0;
            }
            is++;
        }
        if (is >= g->n_nodes) {
            return 0;
        }
        sig = g->nodes[is];
        if (sig->src[0] != head) {
            return 0;
        }
        z = head->src[0];
    } else {
        z = head->src[0];
    }
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || z == NULL ||
            sig->type != GGML_TYPE_F32 || sig->view_src != NULL || !ggml_is_contiguous(sig) || z->type != GGML_TYPE_F32 || z->data == NULL ||
            z->nb[0] != sizeof(float) || ggml_node_get_use_count(g, is) != 1 ||
            (sig->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return 0;
    }
    // follow single-use RESHAPE views of the (contiguous) sigmoid output; skip non-executing unrelated nodes
    const struct ggml_tensor * cur = sig;
    int j = is + 1;
    for (; j < g->n_nodes; j++) {
        const struct ggml_tensor * t = g->nodes[j];
        if (t->op == GGML_OP_RESHAPE && t->src[0] == cur) {
            if (ggml_node_get_use_count(g, j) != 1 || (t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                return 0;
            }
            cur = t;
            continue;
        }
        if (ggml_op_is_empty(t->op) || (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            if (ggml_cpu_node_consumes(t, cur)) {
                return 0;
            }
            continue;
        }
        break;
    }
    if (j >= g->n_nodes) {
        return 0;
    }
    const struct ggml_tensor * mul = g->nodes[j];
    if (mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_F32 || mul->data == NULL || mul->src[0] == mul->src[1]) {
        return 0;
    }
    const struct ggml_tensor * a = mul->src[0] == cur ? mul->src[1] : (mul->src[1] == cur ? mul->src[0] : NULL);
    if (a == NULL || a->type != GGML_TYPE_F32 || a->data == NULL ||
            !ggml_are_same_shape(cur, mul) || !ggml_are_same_shape(a, mul) ||
            !ggml_is_contiguous(a) || !ggml_is_contiguous(mul) || ggml_nelements(z) != ggml_nelements(mul)) {
        return 0;
    }
    // mul may alias sig/cont/reshape freely (no other reader); it may alias a only exactly (elementwise in place),
    // and z only exactly when z is contiguous (same flat index); never partially.
    const char * mp = (const char *) mul->data;
    if (ggml_cpu_mm_ranges_overlap(mul, a) && mp != (const char *) a->data) {
        return 0;
    }
    if (ggml_cpu_mm_ranges_overlap(mul, z) && !(mp == (const char *) z->data && ggml_is_contiguous(z))) {
        return 0;
    }
    if (ggml_nelements(mul) == 0) {
        return 0;
    }
    const uint32_t skip = GGML_CPU_TFLAG_HC_SKIP | GGML_CPU_TFLAG_HC_ANCHOR | GGML_CPU_TFLAG_CONV_SKIP;
    for (int k = node_n; k <= j; k++) {
        if ((g->nodes[k]->flags & skip) != 0) {
            return 0;
        }
    }
    *z_out = z;
    *a_out = a;
    return j;
}

// OPT-87: GGML_CPU_INKLING_FUSE=1 (default OFF) Inkling-2-Mini convolve() dynamic-conv tap chain:
//   CONT(transpose(win_l)) -> MUL(reshape(cont), tap_l) -> ADD(out, reshape(mul))  x n_lags
//   -> ADD(cur, out) -> SCALE(s)  ==> one dispatch (3*K+1 barriers -> 1; K=4: -13/call).
static bool ggml_cpu_inkling_fuse_enabled(void) {
    static atomic_int v = -1;
    int c = atomic_load_explicit(&v, memory_order_relaxed);
    if (c < 0) {
        const char * e = getenv("GGML_CPU_INKLING_FUSE");
        c = (e == NULL || strcmp(e, "0") != 0) ? 1 : 0;
        atomic_store_explicit(&v, c, memory_order_relaxed);
    }
    return c == 1;
}

static int ggml_cpu_ink_next_ne(const struct ggml_cgraph * cgraph, int i) {
    for (++i; i < cgraph->n_nodes; ++i) {
        if (!ggml_op_is_empty(cgraph->nodes[i]->op)) {
            return i;
        }
    }
    return cgraph->n_nodes;
}

static bool ggml_cpu_ink_inner_ok(const struct ggml_cgraph * cgraph, int i) {
    const struct ggml_tensor * t = cgraph->nodes[i];
    return ggml_node_get_use_count(cgraph, i) == 1 && (t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
           (t->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && t->type == GGML_TYPE_F32 &&
           (t->flags & (GGML_CPU_TFLAG_HC_SKIP | GGML_CPU_TFLAG_HC_ANCHOR | GGML_CPU_TFLAG_CONV_SKIP)) == 0;
}

// OPT-128: GGML_CPU_INKLING_RELBIAS_FA=1 (default OFF) Inkling-2-Mini FA relative-position bias + mask:
//   GET_ROWS(table[nh,n_bucket,T], dist[n_kv,T]) -> CONT(PERMUTE(RESHAPE)) -> [CPY(mask->F32)] -> ADD(mask)
//   -> CPY(F16)  ==> one pass writing the F16 per-head FA mask directly (no F32 intermediates, 4-5 -> 1 dispatch).
static bool ggml_cpu_inkling_relbias_fa_enabled(void) {
    static atomic_int v = -1;
    int c = atomic_load_explicit(&v, memory_order_relaxed);
    if (c < 0) {
        const char * e = getenv("GGML_CPU_INKLING_RELBIAS_FA");
        c = (e == NULL || strcmp(e, "0") != 0) ? 1 : 0;
        atomic_store_explicit(&v, c, memory_order_relaxed);
    }
    return c == 1;
}

static int ggml_cpu_try_fuse_inkling_relbias(
        const struct ggml_cgraph * cgraph, const int node_n,
        const struct ggml_compute_params * params) {
    const struct ggml_tensor * g = cgraph->nodes[node_n];
    if (g->op != GGML_OP_GET_ROWS || (ggml_cpu_tiny_solo && params->nth > 1 && ggml_cpu_node_is_solo(g)) ||
        !ggml_cpu_ink_inner_ok(cgraph, node_n) || !ggml_is_contiguous(g)) {
        return 0;
    }
    const struct ggml_tensor * table = g->src[0];
    const struct ggml_tensor * idx   = g->src[1];
    if (!table || !idx || table->type != GGML_TYPE_F32 || idx->type != GGML_TYPE_I32 ||
        table->nb[0] != sizeof(float) || idx->nb[0] != sizeof(int32_t) ||
        table->ne[3] != 1 || idx->ne[2] != 1 || idx->ne[3] != 1 || idx->ne[1] != table->ne[2] ||
        table->ne[1] < 1 || table->nb[1] % sizeof(float) != 0) {
        return 0;
    }
    const int64_t nh = g->ne[0], n_kv = g->ne[1], T = g->ne[2];
    const int jc = ggml_cpu_ink_next_ne(cgraph, node_n);
    if (jc >= cgraph->n_nodes) return 0;
    const struct ggml_tensor * c = cgraph->nodes[jc];
    const struct ggml_tensor * p = c->src[0];
    const struct ggml_tensor * r = p ? p->src[0] : NULL;
    if (c->op != GGML_OP_CONT || !ggml_cpu_ink_inner_ok(cgraph, jc) || !ggml_is_contiguous(c) ||
        !p || p->op != GGML_OP_PERMUTE || !r || r->op != GGML_OP_RESHAPE || r->src[0] != g ||
        p->data != g->data || c->ne[0] != n_kv || c->ne[2] != nh || c->ne[1] * c->ne[3] != T ||
        p->nb[0] != g->nb[1] || p->nb[1] != g->nb[2] || p->nb[2] != g->nb[0] ||
        p->nb[3] != g->nb[2] * c->ne[1]) {
        return 0;
    }
    int ja = ggml_cpu_ink_next_ne(cgraph, jc);
    if (ja >= cgraph->n_nodes) return 0;
    const struct ggml_tensor * cm = NULL;
    if (cgraph->nodes[ja]->op == GGML_OP_CPY) {
        cm = cgraph->nodes[ja];
        // ggml_cast has a self-reference in src[1], counted along with the ADD consumer.
        if (cm->src[1] != cm || ggml_node_get_use_count(cgraph, ja) != 2 ||
            cm->type != GGML_TYPE_F32 || (cm->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            (cm->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            (cm->flags & (GGML_CPU_TFLAG_HC_SKIP | GGML_CPU_TFLAG_HC_ANCHOR | GGML_CPU_TFLAG_CONV_SKIP)) != 0 ||
            !cm->src[0] || cm->src[0]->type != GGML_TYPE_F16 ||
            !ggml_is_contiguous(cm) || !ggml_are_same_shape(cm, cm->src[0])) {
            return 0;
        }
        ja = ggml_cpu_ink_next_ne(cgraph, ja);
        if (ja >= cgraph->n_nodes) return 0;
    }
    const struct ggml_tensor * a = cgraph->nodes[ja];
    if (a->op != GGML_OP_ADD || !ggml_cpu_ink_inner_ok(cgraph, ja) || a->src[0] != c || !a->src[1] ||
        (cm && a->src[1] != cm) || (!cm && a->src[1]->type != GGML_TYPE_F32) ||
        !ggml_is_contiguous(a) || !ggml_are_same_shape(a, c)) {
        return 0;
    }
    const struct ggml_tensor * m = cm ? cm->src[0] : a->src[1];
    if (m->ne[0] != n_kv || m->ne[1] != c->ne[1] || c->ne[2] % m->ne[2] != 0 || c->ne[3] % m->ne[3] != 0 ||
        m->nb[0] != ggml_type_size(m->type)) {
        return 0;
    }
    const int jo = ggml_cpu_ink_next_ne(cgraph, ja);
    if (jo >= cgraph->n_nodes) return 0;
    struct ggml_tensor * o = cgraph->nodes[jo];
    if (o->op != GGML_OP_CPY || o->src[0] != a || o->type != GGML_TYPE_F16 || !ggml_is_contiguous(o) ||
        !ggml_are_same_shape(o, a) || (o->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_cpu_node_conv_skipped(o) ||
        (o->flags & (GGML_CPU_TFLAG_HC_SKIP | GGML_CPU_TFLAG_HC_ANCHOR | GGML_CPU_TFLAG_CONV_SKIP)) != 0) {
        return 0;
    }
    // empty views of fused intermediates must have no consumer outside the chain
    const struct ggml_tensor * inner[4] = { g, c, a, cm };
    for (int k = node_n; k < jo; ++k) {
        const struct ggml_tensor * t = cgraph->nodes[k];
        if ((t->flags & (GGML_CPU_TFLAG_HC_SKIP | GGML_CPU_TFLAG_HC_ANCHOR | GGML_CPU_TFLAG_CONV_SKIP)) != 0) {
            return 0;
        }
        if (!ggml_op_is_empty(t->op)) continue;
        for (int q = 0; q < 4; ++q) {
            if (inner[q] && (t->src[0] == inner[q] || t->view_src == inner[q])) {
                if (ggml_node_get_use_count(cgraph, k) != 1 || (t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                    return 0;
                }
            }
        }
    }
    if (ggml_cpu_mm_ranges_overlap(o, table) || ggml_cpu_mm_ranges_overlap(o, idx) ||
        ggml_cpu_mm_ranges_overlap(o, m)) {
        return 0;
    }
    ggml_compute_forward_ink2_relbias_mask_fused(params, table, idx, m, o);
    return jo - node_n;
}

#define GGML_CPU_INK_MAX_LAGS 8

static int ggml_cpu_try_fuse_inkling_dynconv(
        const struct ggml_cgraph * cgraph, const int node_n,
        const struct ggml_compute_params * params) {
    const struct ggml_tensor * head = cgraph->nodes[node_n];
    if (head->op != GGML_OP_CONT || (ggml_cpu_tiny_solo && params->nth > 1 && ggml_cpu_node_is_solo(head))) {
        return 0;
    }
    const struct ggml_tensor * wins[GGML_CPU_INK_MAX_LAGS];
    const struct ggml_tensor * taps[GGML_CPU_INK_MAX_LAGS];
    const struct ggml_tensor * inner[3*GGML_CPU_INK_MAX_LAGS + 1];
    int n_inner = 0;
    const struct ggml_tensor * out0 = NULL;
    const struct ggml_tensor * prev = NULL;
    int n_lags = 0;
    int j = node_n;
    int64_t C = 0, N = 0;
    while (true) {
        const struct ggml_tensor * cont = cgraph->nodes[j];
        if (n_lags >= GGML_CPU_INK_MAX_LAGS || cont->op != GGML_OP_CONT || !ggml_cpu_ink_inner_ok(cgraph, j) ||
            !cont->src[0] || cont->src[0]->type != GGML_TYPE_F32 || !ggml_is_contiguous(cont) ||
            !ggml_are_same_shape(cont, cont->src[0]) || cont->ne[3] != 1) {
            return 0;
        }
        const int jm = ggml_cpu_ink_next_ne(cgraph, j);
        if (jm >= cgraph->n_nodes) return 0;
        const struct ggml_tensor * mul = cgraph->nodes[jm];
        const struct ggml_tensor * tap = mul->src[1];
        if (mul->op != GGML_OP_MUL || !ggml_cpu_ink_inner_ok(cgraph, jm) ||
            !mul->src[0] || mul->src[0]->op != GGML_OP_RESHAPE || mul->src[0]->src[0] != cont ||
            !tap || tap->type != GGML_TYPE_F32 || tap->ne[0] != 1 || tap->ne[1] != mul->ne[1] ||
            tap->ne[2] != mul->ne[2] || tap->ne[3] != 1 || mul->ne[3] != 1 ||
            mul->ne[0] * mul->ne[1] != cont->ne[0] || mul->ne[2] != cont->ne[1] * cont->ne[2]) {
            return 0;
        }
        const int ja = ggml_cpu_ink_next_ne(cgraph, jm);
        if (ja >= cgraph->n_nodes) return 0;
        const struct ggml_tensor * add = cgraph->nodes[ja];
        if (add->op != GGML_OP_ADD || !ggml_cpu_ink_inner_ok(cgraph, ja) ||
            !add->src[1] || add->src[1]->op != GGML_OP_RESHAPE || add->src[1]->src[0] != mul ||
            !add->src[0] || add->ne[0] != cont->ne[0] || add->ne[1] != mul->ne[2] || add->ne[2] != 1 || add->ne[3] != 1) {
            return 0;
        }
        if (n_lags == 0) {
            out0 = add->src[0];
            C = add->ne[0];
            N = add->ne[1];
            if (out0->type != GGML_TYPE_F32 || !ggml_is_contiguous(out0) || !ggml_are_same_shape(out0, add) ||
                C % mul->ne[1] != 0) {
                return 0;
            }
        } else if (add->src[0] != prev || cont->ne[1] != wins[0]->ne[1] || tap->ne[1] != taps[0]->ne[1]) {
            return 0;
        }
        wins[n_lags] = cont->src[0];
        taps[n_lags] = tap;
        inner[n_inner++] = cont;
        inner[n_inner++] = mul;
        inner[n_inner++] = add;
        prev = add;
        n_lags++;
        j = ggml_cpu_ink_next_ne(cgraph, ja);
        if (j >= cgraph->n_nodes) return 0;
        if (cgraph->nodes[j]->op != GGML_OP_CONT) {
            break;
        }
    }
    const struct ggml_tensor * fa = cgraph->nodes[j];
    if (n_lags < 2 || fa->op != GGML_OP_ADD || !ggml_cpu_ink_inner_ok(cgraph, j) ||
        !(fa->src[0] == prev || fa->src[1] == prev) || fa->src[0] == fa->src[1] ||
        !ggml_are_same_shape(prev, fa)) {
        return 0;
    }
    const struct ggml_tensor * cur = fa->src[0] == prev ? fa->src[1] : fa->src[0];
    const int js = ggml_cpu_ink_next_ne(cgraph, j);
    if (js >= cgraph->n_nodes) return 0;
    struct ggml_tensor * sc = cgraph->nodes[js];
    float s = 1.0f, bias = 0.0f;
    if (sc->op != GGML_OP_SCALE || sc->src[0] != fa || sc->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(sc) || !ggml_are_same_shape(sc, fa) ||
        !cur || cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) || !ggml_are_same_shape(cur, fa) ||
        (sc->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        (sc->flags & (GGML_CPU_TFLAG_HC_SKIP | GGML_CPU_TFLAG_HC_ANCHOR | GGML_CPU_TFLAG_CONV_SKIP)) != 0 ||
        !ggml_are_same_shape(prev, cur)) {
        return 0;
    }
    memcpy(&s,    (const float *) sc->op_params + 0, sizeof(float));
    memcpy(&bias, (const float *) sc->op_params + 1, sizeof(float));
    if (bias != 0.0f) {
        return 0;
    }
    inner[n_inner++] = fa;
    // empty views of fused intermediates must have no consumer outside the chain
    for (int k = node_n; k < js; ++k) {
        const struct ggml_tensor * t = cgraph->nodes[k];
        if ((t->flags & (GGML_CPU_TFLAG_HC_SKIP | GGML_CPU_TFLAG_HC_ANCHOR | GGML_CPU_TFLAG_CONV_SKIP)) != 0) {
            return 0;
        }
        if (!ggml_op_is_empty(t->op)) continue;
        for (int q = 0; q < n_inner; ++q) {
            if (t->src[0] == inner[q] || t->view_src == inner[q]) {
                if (ggml_node_get_use_count(cgraph, k) != 1 || (t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                    return 0;
                }
            }
        }
    }
    // aliasing: windows/taps are read across rows -> strictly disjoint from dst; out0/cur elementwise
    for (int l = 0; l < n_lags; ++l) {
        if (ggml_cpu_mm_ranges_overlap(sc, wins[l]) || ggml_cpu_mm_ranges_overlap(sc, taps[l])) {
            return 0;
        }
    }
    if ((sc->data != out0->data && ggml_cpu_mm_ranges_overlap(sc, out0)) ||
        (sc->data != cur->data  && ggml_cpu_mm_ranges_overlap(sc, cur))) {
        return 0;
    }
    GGML_UNUSED(C); GGML_UNUSED(N);
    ggml_compute_forward_ink2_dynconv_fused(params, out0, cur, wins, taps, n_lags, sc, s);
    return js - node_n;
}

// OPT-119: GGML_CPU_RMS_ROPE_FUSE=1 (default OFF) fused QK-norm RMS_NORM -> MUL(w) -> ROPE.
static bool ggml_cpu_rms_rope_fuse_enabled(void) {
    static atomic_int enabled = ATOMIC_VAR_INIT(-1);
    int v = atomic_load_explicit(&enabled, memory_order_relaxed);
    if (v < 0) {
        const char * env = getenv("GGML_CPU_RMS_ROPE_FUSE");
        v = (env == NULL || strcmp(env, "0") != 0);
        atomic_store_explicit(&enabled, v, memory_order_relaxed);
    }
    return v != 0;
}

// OPT-163: GGML_CPU_ROPE_SET_ROWS_FUSE=1 (default OFF) ROPE(K) -> [<=2 pure-metadata views] -> SET_ROWS(K cache).
// Fires only if K_roped and its views have exactly one consumer (the chain), none is OUTPUT, the cache does
// not overlap any input, every index is in range, and nth > 1.  Returns the number of extra nodes consumed.
static bool ggml_cpu_rope_set_rows_fuse_enabled(void) {
    static atomic_int v = -1;
    int c = (int) atomic_load(&v);
    if (c < 0) {
        const char * env = getenv("GGML_CPU_ROPE_SET_ROWS_FUSE");
        c = (env == NULL || strcmp(env, "0") != 0) ? 1 : 0;
        atomic_store(&v, c);
    }
    return c == 1;
}

static int ggml_cpu_try_fuse_rope_set_rows(const struct ggml_cgraph * cgraph, int node_n,
                                           const struct ggml_compute_params * params) {
    struct ggml_tensor * rope = cgraph->nodes[node_n];
    const struct ggml_tensor * x   = rope->src[0];
    const struct ggml_tensor * pos = rope->src[1];
    const struct ggml_tensor * ff  = rope->src[2];
    if ((rope->flags & GGML_TENSOR_FLAG_OUTPUT) || rope->view_src != NULL || rope->type != GGML_TYPE_F32 ||
        !x || !pos || x->type != GGML_TYPE_F32 || pos->type != GGML_TYPE_I32 || x->nb[0] != sizeof(float) ||
        (ff && (ff->type != GGML_TYPE_F32 || !ggml_is_contiguous(ff))) || !ggml_is_contiguous(rope) ||
        !ggml_is_contiguous(pos) || rope->ne[0] > 1024 || rope->data == NULL ||
        ggml_node_get_use_count(cgraph, node_n) != 1) {
        return 0;
    }
    const int n_dims = ((const int32_t *) rope->op_params)[1];
    const int mode   = ((const int32_t *) rope->op_params)[2];
    if ((mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
         mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) ||
        n_dims <= 0 || n_dims > rope->ne[0] || (n_dims & 1) || (ff && ff->ne[0] < n_dims/2)) {
        return 0;
    }
    if (mode & GGML_ROPE_TYPE_MROPE) {
        int sec[4];
        memcpy(sec, (const int32_t *) rope->op_params + 11, sizeof(sec));
        if ((sec[0] <= 0 && sec[1] <= 0 && sec[2] <= 0) || sec[0] + sec[1] + sec[2] + sec[3] > n_dims ||
            ggml_nelements(pos) < 4*rope->ne[2]) {
            return 0;
        }
    } else if (ggml_nelements(pos) < rope->ne[2]) {
        return 0;
    }

    int j = node_n + 1;
    for (; j < cgraph->n_nodes && j <= node_n + 4; j++) {
        if (cgraph->nodes[j]->op == GGML_OP_SET_ROWS) {
            break;
        }
        if (!ggml_op_is_empty(cgraph->nodes[j]->op)) {
            return 0;
        }
    }
    if (j >= cgraph->n_nodes || j > node_n + 4) {
        return 0;
    }
    struct ggml_tensor * sr = cgraph->nodes[j];
    const struct ggml_tensor * s0 = sr->src[0];
    const struct ggml_tensor * ix = sr->src[1];

    // the SET_ROWS source must be rope itself or a <=2-deep VIEW/RESHAPE/PERMUTE/TRANSPOSE chain of it
    const struct ggml_tensor * c = s0;
    for (int depth = 0; c != rope; depth++) {
        if (depth >= 2 || c == NULL || c->src[0] == NULL || (c->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            (c->op != GGML_OP_VIEW && c->op != GGML_OP_RESHAPE && c->op != GGML_OP_PERMUTE && c->op != GGML_OP_TRANSPOSE)) {
            return 0;
        }
        int ci = -1;
        for (int k = node_n + 1; k < j; k++) {
            if (cgraph->nodes[k] == c) {
                ci = k;
            }
        }
        if (ci < 0 || ggml_node_get_use_count(cgraph, ci) != 1) {
            return 0;
        }
        c = c->src[0];
    }

    const enum ggml_type dt = sr->type;
    if ((dt != GGML_TYPE_F32 && dt != GGML_TYPE_F16 && dt != GGML_TYPE_BF16 && dt != GGML_TYPE_Q8_0) ||
        s0->type != GGML_TYPE_F32 || s0->nb[0] != sizeof(float) || sr->data == NULL || ix == NULL ||
        (ix->type != GGML_TYPE_I64 && ix->type != GGML_TYPE_I32) || ix->nb[0] != ggml_type_size(ix->type) ||
        sr->nb[0] != ggml_type_size(dt) || !(sr->flags & GGML_TENSOR_FLAG_COMPUTE) ||
        // disjoint destination rows (matches SET_ROWS column-split guard)
        sr->nb[1] < ggml_row_size(dt, sr->ne[0]) || sr->nb[2] < (size_t) sr->ne[1]*sr->nb[1] ||
        sr->nb[3] < (size_t) sr->ne[2]*sr->nb[2]) {
        return 0;
    }
    const int64_t d = rope->ne[0];
    if (s0->ne[0] % d != 0 || d % ggml_blck_size(dt) != 0 || sr->ne[0] != s0->ne[0] ||
        sr->ne[2] != s0->ne[2] || sr->ne[3] != s0->ne[3] || ix->ne[0] != s0->ne[1] ||
        s0->ne[2] % ix->ne[1] != 0 || s0->ne[3] % ix->ne[2] != 0 || ix->ne[3] != 1) {
        return 0;
    }
    // every SET_ROWS source row must be whole, in-bounds rope rows
    const size_t rnb1 = rope->nb[1];
    if ((const char *) s0->data < (const char *) rope->data) {
        return 0;
    }
    const size_t base = (size_t) ((const char *) s0->data - (const char *) rope->data);
    if (base % rnb1 || s0->nb[1] % rnb1 || s0->nb[2] % rnb1 || s0->nb[3] % rnb1) {
        return 0;
    }
    const size_t max_off = base + (size_t) (s0->ne[1] - 1)*s0->nb[1] + (size_t) (s0->ne[2] - 1)*s0->nb[2] +
                           (size_t) (s0->ne[3] - 1)*s0->nb[3] + (size_t) s0->ne[0]*sizeof(float);
    if (max_off > ggml_nbytes(rope)) {
        return 0;
    }
    if (ggml_cpu_mm_ranges_overlap(sr, x) || ggml_cpu_mm_ranges_overlap(sr, pos) ||
        (ff && ggml_cpu_mm_ranges_overlap(sr, ff)) || ggml_cpu_mm_ranges_overlap(sr, ix) ||
        ggml_cpu_mm_ranges_overlap(sr, rope)) {
        return 0;
    }
    // indices: all in range (else leave the asserting unfused path); strictly increasing per row -> uniq
    int uniq = 1;
    for (int64_t i12 = 0; i12 < ix->ne[2]; i12++) {
        for (int64_t i11 = 0; i11 < ix->ne[1]; i11++) {
            int64_t prev = -1;
            for (int64_t i10 = 0; i10 < ix->ne[0]; i10++) {
                const char * p = (const char *) ix->data + i10*ix->nb[0] + i11*ix->nb[1] + i12*ix->nb[2];
                const int64_t v = ix->type == GGML_TYPE_I64 ? *(const int64_t *) p : (int64_t) *(const int32_t *) p;
                if (v < 0 || v >= sr->ne[1]) {
                    return 0;
                }
                if (v <= prev) {
                    uniq = 0;
                }
                prev = v;
            }
        }
    }

    ggml_compute_forward_rope_set_rows_fused(params, rope, sr, uniq);
    return j - node_n;
}

// OPT-162 (GGML_CPU_MOE_SIGMOID_ROUTER_FUSE=1, default OFF): SIGMOID-headed MoE router chain emitted by
// build_moe_ffn for LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID (Nemotron-H MoE, Inkling-2), which Wave 21A
// (SOFTPLUS-headed only) never matched:
//   SIGMOID(logits) -> [ADD(probs, bias)] -> ARGSORT(DESC) -> VIEW(K) -> GET_ROWS(RESHAPE_3d(probs), ids) ->
//   [RESHAPE_2d -> SUM_ROWS -> CLAMP | SCALE(1, eps) -> DIV -> [RESHAPE_3d]] -> [SCALE(w_scale, 0)]
// (RESHAPE_3d(probs) may sit anywhere before GET_ROWS.)  Every intermediate must be consecutive in the node
// list, single-consumer (sigmoid: exactly sel + reshape), non-OUTPUT, non-view-of-other, F32/I32 contiguous,
// and the written ids/weights must not alias logits/bias/each other.  Zero internal barriers.
static int ggml_cpu_moe_sig_route_enabled(void) {
    static _Atomic int cached = -1;
    int v = atomic_load_explicit(&cached, memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_MOE_SIGMOID_ROUTER_FUSE");
        v = (e != NULL && atoi(e) == 1) ? 1 : 0;
        atomic_store_explicit(&cached, v, memory_order_relaxed);
    }
    return v;
}

static atomic_llong ggml_cpu_moe_sig_route_hits = 0;   // fused chains executed (thread 0 counts)
long long ggml_cpu_moe_sig_route_count(void);
long long ggml_cpu_moe_sig_route_count(void) {
    return atomic_load_explicit(&ggml_cpu_moe_sig_route_hits, memory_order_relaxed);
}

struct ggml_cpu_moe_sig_route_m {
    const struct ggml_tensor * logits;
    const struct ggml_tensor * bias;
    struct ggml_tensor * ids;
    struct ggml_tensor * out;
    int   norm_mode;          // 0 none, 1 CLAMP, 2 SCALE(1, eps)
    float cmin, cmax, eps, w_scale;
    int   last;
};

static bool ggml_cpu_msr_inner_ok(const struct ggml_cgraph * g, int i, int uses) {
    const struct ggml_tensor * t = g->nodes[i];
    return (t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && (uses < 0 || ggml_node_get_use_count(g, i) == uses);
}

static bool ggml_cpu_moe_sig_route_match(const struct ggml_cgraph * g, int node_n, struct ggml_cpu_moe_sig_route_m * m) {
    const struct ggml_tensor * sig = g->nodes[node_n];
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || node_n + 4 >= g->n_nodes) {
        return false;
    }
    const struct ggml_tensor * lg = sig->src[0];
    if (!lg || lg->type != GGML_TYPE_F32 || sig->type != GGML_TYPE_F32 || sig->view_src != NULL ||
        !ggml_is_contiguous(lg) || !ggml_is_contiguous(sig) || !ggml_are_same_shape(lg, sig) ||
        lg->ne[0] < 2 || lg->ne[0] > 1024 || lg->ne[1] < 1 || lg->ne[2] != 1 || lg->ne[3] != 1 ||
        !ggml_cpu_msr_inner_ok(g, node_n, 2)) {
        return false;
    }
    const int64_t E = lg->ne[0], T = lg->ne[1];
    int cur = node_n + 1;
    const struct ggml_tensor * p3 = NULL;
#define MSR_TAKE_P3() \
    if (!p3 && cur < g->n_nodes && g->nodes[cur]->op == GGML_OP_RESHAPE && g->nodes[cur]->src[0] == sig && \
        ggml_cpu_msr_inner_ok(g, cur, 1)) { p3 = g->nodes[cur]; cur++; }
    MSR_TAKE_P3();
    const struct ggml_tensor * bias = NULL;
    const struct ggml_tensor * sel = sig;
    if (cur < g->n_nodes && g->nodes[cur]->op == GGML_OP_ADD && g->nodes[cur]->src[0] == sig) {
        const struct ggml_tensor * add = g->nodes[cur];
        bias = add->src[1];
        if (!bias || bias == sig || bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias) ||
            bias->ne[0] != E || bias->ne[1] != 1 || bias->ne[2] != 1 || bias->ne[3] != 1 ||
            add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add) || !ggml_are_same_shape(add, sig) ||
            add->view_src != NULL || !ggml_cpu_msr_inner_ok(g, cur, 1)) {
            return false;
        }
        sel = add;
        cur++;
    }
    MSR_TAKE_P3();
    if (cur + 2 >= g->n_nodes) {
        return false;
    }
    const struct ggml_tensor * srt = g->nodes[cur];
    if (srt->op != GGML_OP_ARGSORT || srt->src[0] != sel || srt->type != GGML_TYPE_I32 ||
        ggml_get_op_params_i32(srt, 0) != GGML_SORT_ORDER_DESC || !ggml_is_contiguous(srt) ||
        srt->ne[0] != E || srt->ne[1] != T || srt->view_src != NULL || !ggml_cpu_msr_inner_ok(g, cur, 1)) {
        return false;
    }
    cur++;
    struct ggml_tensor * ids = g->nodes[cur];
    if (ids->op != GGML_OP_VIEW || ids->view_src != srt || ids->src[0] != srt || ids->view_offs != 0 ||
        ids->type != GGML_TYPE_I32 || ids->ne[0] < 1 || ids->ne[0] > 64 || ids->ne[0] > E ||
        ids->ne[1] != T || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        ids->nb[0] != sizeof(int32_t) || ids->nb[1] != srt->nb[1] || (ids->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return false;
    }
    const int64_t K = ids->ne[0];
    cur++;
    MSR_TAKE_P3();
#undef MSR_TAKE_P3
    if (!p3 || p3->ne[0] != 1 || p3->ne[1] != E || p3->ne[2] != T || p3->ne[3] != 1 || cur >= g->n_nodes) {
        return false;
    }
    struct ggml_tensor * gr = g->nodes[cur];
    if (gr->op != GGML_OP_GET_ROWS || gr->src[0] != p3 || gr->src[1] != ids || gr->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(gr) || gr->view_src != NULL ||
        gr->ne[0] != 1 || gr->ne[1] != K || gr->ne[2] != T || gr->ne[3] != 1) {
        return false;
    }
    struct ggml_tensor * out = gr;
    int last = cur;
    int norm_mode = 0;
    float cmin = 0.0f, cmax = 0.0f, eps = 0.0f, w_scale = 1.0f;

    // optional normalization: RESHAPE_2d(gr) [uses 2] -> SUM_ROWS -> CLAMP|SCALE(1,eps) -> DIV(w1, den) -> [RESHAPE_3d]
    if (cur + 4 < g->n_nodes && g->nodes[cur + 1]->op == GGML_OP_RESHAPE && g->nodes[cur + 1]->src[0] == gr &&
        g->nodes[cur + 2]->op == GGML_OP_SUM_ROWS) {
        const struct ggml_tensor * w1  = g->nodes[cur + 1];
        const struct ggml_tensor * sum = g->nodes[cur + 2];
        const struct ggml_tensor * den = g->nodes[cur + 3];
        if (!ggml_cpu_msr_inner_ok(g, cur, 1) || !ggml_cpu_msr_inner_ok(g, cur + 1, 2) ||
            w1->ne[0] != K || w1->ne[1] != T || sum->src[0] != w1 || sum->type != GGML_TYPE_F32 ||
            !ggml_cpu_msr_inner_ok(g, cur + 2, 1)) {
            return false;
        }
        int di = cur + 3;
        if (den->op == GGML_OP_CLAMP && den->src[0] == sum && den->type == GGML_TYPE_F32) {
            norm_mode = 1;
            memcpy(&cmin, (const char *) den->op_params + 0, sizeof(float));
            memcpy(&cmax, (const char *) den->op_params + sizeof(float), sizeof(float));
        } else if (den->op == GGML_OP_SCALE && den->src[0] == sum && den->type == GGML_TYPE_F32) {
            float s0 = 0.0f;
            memcpy(&s0, (const char *) den->op_params + 0, sizeof(float));
            memcpy(&eps, (const char *) den->op_params + sizeof(float), sizeof(float));
            if (s0 != 1.0f) {
                return false;
            }
            norm_mode = 2;
        } else {
            return false;
        }
        if (!ggml_cpu_msr_inner_ok(g, di, 1)) {
            return false;
        }
        di++;
        struct ggml_tensor * dv = g->nodes[di];
        if (dv->op != GGML_OP_DIV || dv->src[0] != w1 || dv->src[1] != den || dv->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(dv) || dv->view_src != NULL || dv->ne[0] != K || dv->ne[1] != T) {
            return false;
        }
        out = dv;
        last = di;
        if (di + 1 < g->n_nodes && g->nodes[di + 1]->op == GGML_OP_RESHAPE && g->nodes[di + 1]->src[0] == dv) {
            if (!ggml_cpu_msr_inner_ok(g, di, 1)) {
                return false;
            }
            out = g->nodes[di + 1];
            last = di + 1;
        }
    }
    // optional SCALE(w_scale, 0)
    if (last + 1 < g->n_nodes && g->nodes[last + 1]->op == GGML_OP_SCALE && g->nodes[last + 1]->src[0] == out &&
        (out->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_node_get_use_count(g, last) == 1) {
        float s1 = 1.0f, b1 = 0.0f;
        memcpy(&s1, (const char *) g->nodes[last + 1]->op_params + 0, sizeof(float));
        memcpy(&b1, (const char *) g->nodes[last + 1]->op_params + sizeof(float), sizeof(float));
        if (b1 == 0.0f && g->nodes[last + 1]->type == GGML_TYPE_F32 && g->nodes[last + 1]->view_src == NULL) {
            w_scale = s1;
            out = g->nodes[last + 1];
            last++;
        }
    }
    // Sol audit P2: never fuse unselected conditional branches (ggml_build_forward_select).
    for (int i = node_n; i <= last; ++i) {
        if ((g->nodes[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
    }
    if (out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out) || ggml_nelements(out) != K * T ||
        ggml_cpu_mm_ranges_overlap(ids, lg) || ggml_cpu_mm_ranges_overlap(out, lg) ||
        ggml_cpu_mm_ranges_overlap(ids, out) ||
        (bias && (ggml_cpu_mm_ranges_overlap(ids, bias) || ggml_cpu_mm_ranges_overlap(out, bias)))) {
        return false;
    }
    if (m) {
        m->logits = lg; m->bias = bias; m->ids = ids; m->out = out;
        m->norm_mode = norm_mode; m->cmin = cmin; m->cmax = cmax; m->eps = eps; m->w_scale = w_scale;
        m->last = last;
    }
    return true;
}

// OPT-251: default-off ARGSORT -> VIEW(K) -> MOE_TOPK_NORM fusion.
static int ggml_cpu_moe_smx_topk_enabled(void) {
    static _Atomic int cached = -1;
    int v = atomic_load_explicit(&cached, memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_MOE_SOFTMAX_TOPK_FUSE");
        v = (e == NULL || strcmp(e, "0") != 0) ? 1 : 0;
        atomic_store_explicit(&cached, v, memory_order_relaxed);
    }
    return v;
}

static atomic_llong ggml_cpu_moe_smx_topk_hits = 0;
long long ggml_cpu_moe_smx_topk_count(void);
long long ggml_cpu_moe_smx_topk_count(void) {
    return atomic_load_explicit(&ggml_cpu_moe_smx_topk_hits, memory_order_relaxed);
}

static void ggml_cpu_moe_smx_topk_views(const struct ggml_cgraph * g, bool setup) {
    // Nested views can expose the unwritten sort tail, even outside this graph slice.
    const struct ggml_hash_set * visited = &g->visited_hash_set;
    for (size_t word = 0; word < ggml_bitset_size(visited->size); ++word) {
        const ggml_bitset_t used = visited->used[word];
        if (used == 0) {
            continue;
        }
        for (size_t bit = 0; bit <= BITSET_MASK; ++bit) {
            if ((used & (1u << bit)) == 0) {
                continue;
            }
            const struct ggml_tensor * t = visited->keys[(word << BITSET_SHR) + bit];
            struct ggml_tensor * base = t->view_src;
            if (base && base->op == GGML_OP_ARGSORT && t->src[0] != base) {
                if (setup) {
                    base->flags |= GGML_CPU_TFLAG_MOE_SORT_TAIL;
                } else {
                    base->flags &= ~GGML_CPU_TFLAG_MOE_SORT_TAIL;
                }
            }
        }
    }
}

static bool ggml_cpu_moe_smx_topk_match(const struct ggml_cgraph * g, int node_n) {
    const struct ggml_tensor * srt = g->nodes[node_n];
    if (srt->op != GGML_OP_ARGSORT || node_n + 2 >= g->n_nodes) {
        return false;
    }
    const struct ggml_tensor * lg = srt->src[0];
    if (!lg || lg->type != GGML_TYPE_F32 || srt->type != GGML_TYPE_I32 ||
        ggml_get_op_params_i32(srt, 0) != GGML_SORT_ORDER_DESC ||
        !ggml_is_contiguous(lg) || !ggml_is_contiguous(srt) || srt->view_src != NULL ||
        (srt->flags & GGML_CPU_TFLAG_MOE_SORT_TAIL) != 0 ||
        lg->ne[0] < 2 || lg->ne[1] < 1 || lg->ne[2] != 1 || lg->ne[3] != 1 || !ggml_are_same_shape(lg, srt) ||
        !ggml_cpu_msr_inner_ok(g, node_n, 1)) {
        return false;
    }
    const struct ggml_tensor * ids = g->nodes[node_n + 1];
    if (ids->op != GGML_OP_VIEW || ids->view_src != srt || ids->src[0] != srt || ids->view_offs != 0 ||
        ids->type != GGML_TYPE_I32 || ids->ne[0] < 1 || ids->ne[0] > 64 || ids->ne[0] > lg->ne[0] ||
        ids->ne[1] != lg->ne[1] || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        ids->nb[0] != sizeof(int32_t) || ids->nb[1] != srt->nb[1] || ids->data != srt->data) {
        return false;
    }
    const struct ggml_tensor * w = g->nodes[node_n + 2];
    if (w->op != GGML_OP_MOE_TOPK_NORM || w->src[0] != lg || w->src[1] != ids || w->type != GGML_TYPE_F32 ||
        w->view_src != NULL || !ggml_is_contiguous(w) ||
        w->ne[0] != 1 || w->ne[1] != ids->ne[0] || w->ne[2] != lg->ne[1] || w->ne[3] != 1) {
        return false;
    }
    for (int i = node_n; i <= node_n + 2; ++i) {
        if ((g->nodes[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
    }
    if (ggml_cpu_mm_ranges_overlap(srt, lg) || ggml_cpu_mm_ranges_overlap(w, lg) ||
        ggml_cpu_mm_ranges_overlap(w, srt)) {
        return false;
    }
    return true;
}

static inline bool ggml_cpu_moe_smx_topk_head(const struct ggml_cgraph * g, int node_n, bool use_ref) {
    return g->nodes[node_n]->op == GGML_OP_ARGSORT && !use_ref && !ggml_cpu_disable_fusion &&
        ggml_cpu_moe_smx_topk_enabled() && ggml_cpu_moe_smx_topk_match(g, node_n);
}

static inline bool ggml_cpu_moe_sig_route_head(const struct ggml_cgraph * g, int node_n, bool use_ref) {
    const struct ggml_tensor * n = g->nodes[node_n];
    return n->op == GGML_OP_UNARY && ggml_get_unary_op(n) == GGML_UNARY_OP_SIGMOID && !use_ref &&
        !ggml_cpu_disable_fusion && ggml_cpu_moe_sig_route_enabled() && ggml_cpu_moe_sig_route_match(g, node_n, NULL);
}

// OPT-164 (GGML_CPU_DS41_MLA_STORE_FUSE=1, default OFF): extend the Wave 21B ROPE+CONCAT match with the
// trailing [VIEW/RESHAPE]* -> SET_ROWS(K_cache, cat_rows, idx) of the DS41 MLA compressed-latent store
// (src/models/deepseek41.cpp comp_ctx->cpy_k, k_rot off).  The concat must have no consumer other than the
// view chain (use_count 1, not OUTPUT), the chain must be a flat row-preserving alias of the contiguous
// concat, and K_cache must not overlap any input.  Returns the SET_ROWS node index, or 0 for no match.
static bool ggml_cpu_ds41_mla_store_fuse_enabled(void) {
    static atomic_int v = -1;
    int c = (int) atomic_load_explicit(&v, memory_order_relaxed);
    if (c < 0) {
        const char * env = getenv("GGML_CPU_DS41_MLA_STORE_FUSE");
        c = (env == NULL || strcmp(env, "0") != 0) ? 1 : 0;
        atomic_store_explicit(&v, c, memory_order_relaxed);
    }
    return c != 0;
}

static int ggml_cpu_ds41_mla_store_match(const struct ggml_cgraph * cgraph, const struct ggml_tensor * rope,
        const struct ggml_tensor * nope, int c_idx) {
    if (!ggml_cpu_ds41_mla_store_fuse_enabled()) {
        return 0;
    }
    const struct ggml_tensor * cat = cgraph->nodes[c_idx];
    if ((rope->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (cat->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return 0;
    }
    if (ggml_cpu_mm_ranges_overlap(cat, nope) || ggml_cpu_mm_ranges_overlap(cat, rope->src[0]) ||
        ggml_cpu_mm_ranges_overlap(cat, rope->src[1]) ||
        (rope->src[2] && ggml_cpu_mm_ranges_overlap(cat, rope->src[2]))) {
        return 0;
    }
    if (ggml_node_get_use_count(cgraph, c_idx) != 1 ||
        (cat->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        !ggml_is_contiguous(cat) || cat->ne[0] > 1024) {
        return 0;
    }
    const struct ggml_tensor * prev = cat;
    int k = c_idx + 1;
    for (; k < cgraph->n_nodes; ++k) {
        const struct ggml_tensor * n = cgraph->nodes[k];
        if (!ggml_op_is_empty(n->op)) {
            break;
        }
        if (n->src[0] != prev) {
            continue;   // unrelated no-op node (e.g. the K_cache reshape): nothing to compute
        }
        if ((n->op != GGML_OP_VIEW && n->op != GGML_OP_RESHAPE) ||
            ggml_node_get_use_count(cgraph, k) != 1 || (n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            n->data != cat->data || !ggml_is_contiguous(n) ||
            n->ne[0] != cat->ne[0] || ggml_nelements(n) != ggml_nelements(cat)) {
            return 0;
        }
        prev = n;
    }
    if (k >= cgraph->n_nodes) {
        return 0;
    }
    struct ggml_tensor * sr = cgraph->nodes[k];
    const struct ggml_tensor * idx = sr->src[1];
    const int64_t nr = ggml_nrows(cat);
    if (sr->op != GGML_OP_SET_ROWS || sr->src[0] != prev || idx == NULL ||
        (sr->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || (sr->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return 0;
    }
    if (prev->type != GGML_TYPE_F32 || prev->ne[1] != nr || prev->ne[2] != 1 || prev->ne[3] != 1 ||
        (idx->type != GGML_TYPE_I64 && idx->type != GGML_TYPE_I32) || !ggml_is_contiguous(idx) ||
        idx->ne[0] != nr || idx->ne[1] != 1 || idx->ne[2] != 1 || idx->ne[3] != 1) {
        return 0;
    }
    if ((sr->type != GGML_TYPE_F32 && sr->type != GGML_TYPE_F16 &&
         sr->type != GGML_TYPE_BF16 && sr->type != GGML_TYPE_Q8_0) ||
        sr->ne[0] != cat->ne[0] || sr->ne[2] != 1 || sr->ne[3] != 1 ||
        sr->ne[0] % ggml_blck_size(sr->type) != 0 || sr->nb[0] != ggml_type_size(sr->type) ||
        sr->nb[1] < ggml_row_size(sr->type, sr->ne[0])) {
        return 0;
    }
    if (ggml_cpu_mm_ranges_overlap(sr, nope) || ggml_cpu_mm_ranges_overlap(sr, rope->src[0]) ||
        ggml_cpu_mm_ranges_overlap(sr, rope->src[1]) || ggml_cpu_mm_ranges_overlap(sr, idx) ||
        ggml_cpu_mm_ranges_overlap(sr, cat) ||
        (rope->src[2] && ggml_cpu_mm_ranges_overlap(sr, rope->src[2]))) {
        return 0;
    }
    return k;
}

// OPT-208 (GGML_CPU_GEMMA4_POST_FUSE=1, default OFF): Gemma-4 per-layer-embedding GELU -> MUL(inp_this_layer).
static atomic_llong ggml_cpu_gemma4_post_hits = 0;
long long ggml_cpu_gemma4_post_fuse_count(void) {
    return atomic_load_explicit(&ggml_cpu_gemma4_post_hits, memory_order_relaxed);
}
static bool ggml_cpu_gemma4_post_fuse_enabled(void) {
    static _Atomic int cached = -1;
    int r = atomic_load_explicit(&cached, memory_order_relaxed);
    if (r < 0) {
        const char * e = getenv("GGML_CPU_GEMMA4_POST_FUSE");
        r = (e == NULL || strcmp(e, "0") != 0) ? 1 : 0;
        atomic_store_explicit(&cached, r, memory_order_relaxed);
    }
    return r != 0;
}
// returns k > 0 if nodes[node_n] (GELU) and nodes[node_n + k] (MUL) form a safe fusable pair; nodes strictly
// between them must be non-executing (VIEW/RESHAPE/... e.g. the per-layer-input slice view), never views of GELU.
static int ggml_cpu_gemma4_post_match(const struct ggml_cgraph * cgraph, int node_n) {
    const struct ggml_tensor * g = cgraph->nodes[node_n];
    int k = node_n + 1;
    for (; k < cgraph->n_nodes && k <= node_n + 4; k++) {
        const struct ggml_tensor * v = cgraph->nodes[k];
        if (!ggml_op_is_empty(v->op)) {
            break;
        }
        if (v->view_src == g || v->src[0] == g) {
            return 0;
        }
    }
    if (k >= cgraph->n_nodes || ggml_op_is_empty(cgraph->nodes[k]->op)) {
        return 0;
    }
    const struct ggml_tensor * m = cgraph->nodes[k];
    if (g->op != GGML_OP_UNARY || ggml_get_unary_op(g) != GGML_UNARY_OP_GELU || m->op != GGML_OP_MUL) {
        return 0;
    }
    const struct ggml_tensor * x = g->src[0];
    const struct ggml_tensor * b = m->src[0] == g ? m->src[1] : (m->src[1] == g ? m->src[0] : NULL);
    if (x == NULL || b == NULL || b == g || m->src[0] == m->src[1] ||
        (g->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (m->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        (g->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || !ggml_node_has_n_uses(cgraph, node_n, 1) ||
        ((g->flags | m->flags) & (GGML_CPU_TFLAG_HC_SKIP | GGML_CPU_TFLAG_HC_ANCHOR)) != 0 ||
        ggml_cpu_node_conv_skipped(g) || ggml_cpu_node_conv_skipped(m) ||
        x->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 || m->type != GGML_TYPE_F32 ||
        x->data == NULL || b->data == NULL || g->data == NULL || m->data == NULL ||
        g->view_src != NULL ||
        !ggml_are_same_shape(x, m) || !ggml_are_same_shape(g, m) || !ggml_can_repeat(b, m) || b->ne[0] != m->ne[0] ||
        x->nb[0] != sizeof(float) || b->nb[0] != sizeof(float) || m->nb[0] != sizeof(float) ||
        !ggml_is_contiguous_rows(x) || !ggml_is_contiguous_rows(g) || !ggml_is_contiguous_rows(m) ||
        !ggml_cpu_add_rms_alias_ok(g, x) || ggml_cpu_mm_ranges_overlap(g, b) ||
        !ggml_cpu_add_rms_alias_ok(g, m) || !ggml_cpu_add_rms_alias_ok(m, x) || ggml_cpu_mm_ranges_overlap(m, b)) {
        return 0;
    }
    if ((g->data == x->data && memcmp(g->nb, x->nb, sizeof(g->nb)) != 0) ||
        (g->data == m->data && memcmp(g->nb, m->nb, sizeof(g->nb)) != 0) ||
        (m->data == x->data && memcmp(m->nb, x->nb, sizeof(m->nb)) != 0)) {
        return 0;
    }
    return k - node_n;
}

// GGML_CPU_HC_MIXES_NORM_PP (default ON, =0 disables): extends the hc_mixes RMS_NORM -> MUL_MAT fusion to
// prompt batches (33..4096 tokens) with a token-parallel kernel for F16/F32 weights.
static bool ggml_cpu_hc_mixes_norm_pp_ok(
        const struct ggml_tensor * x, const struct ggml_tensor * w, const struct ggml_tensor * mm) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    static atomic_int enabled = ATOMIC_VAR_INIT(-1);
    int on = atomic_load_explicit(&enabled, memory_order_relaxed);
    if (on < 0) {
        const char * env = getenv("GGML_CPU_HC_MIXES_NORM_PP");
        on = (env == NULL || strcmp(env, "0") != 0);
        atomic_store_explicit(&enabled, on, memory_order_relaxed);
    }
    return on && x->ne[1] > 32 && x->ne[1] <= 4096 && x->ne[0] % 16 == 0 &&
        (w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_F32) && !ggml_cpu_node_conv_skipped(mm);
#else
    GGML_UNUSED(x);
    GGML_UNUSED(w);
    GGML_UNUSED(mm);
    return false;
#endif
}

static int ggml_cpu_try_fuse_ops(
        const struct ggml_cgraph * cgraph,
        const int node_n,
        const struct ggml_compute_params * params,
        const struct ggml_cplan * cplan) {

    if (ggml_cpu_disable_fusion || cplan->use_ref) {
        return 0;
    }

    struct ggml_tensor * node = cgraph->nodes[node_n];

    if ((node->flags & (GGML_CPU_TFLAG_HC_SKIP | GGML_CPU_TFLAG_HC_ANCHOR)) != 0) {
        return 0;
    }

    // OPT-297 (GGML_CPU_POST_SILU_CLAMP_GLU_FUSE=1, default OFF): CLAMP(up)+SILU(gate)+CLAMP(silu)+MUL in one pass.
    if ((node->op == GGML_OP_CLAMP || node->op == GGML_OP_UNARY) &&
            ggml_cpu_post_silu_clamp_glu_fuse_enabled() && !cplan->use_ref && node_n + 3 < cgraph->n_nodes) {
        struct ggml_tensor * up_c = NULL, * silu = NULL, * gate_c = NULL;
        const int n_fused = ggml_cpu_match_post_silu_clamp_glu(cgraph, node_n, &up_c, &silu, &gate_c);
        if (n_fused > 0) {
            ggml_compute_forward_post_silu_clamp_glu_fused(params, up_c->src[0], silu->src[0],
                ggml_get_op_params_f32(up_c, 0),   ggml_get_op_params_f32(up_c, 1),
                ggml_get_op_params_f32(gate_c, 0), ggml_get_op_params_f32(gate_c, 1),
                cgraph->nodes[node_n + 3]);
            return n_fused;
        }
    }

    // OPT-128: Inkling-2-Mini FA relative-position bias + mask (GGML_CPU_INKLING_RELBIAS_FA=1, default OFF)
    if (node->op == GGML_OP_GET_ROWS && ggml_cpu_inkling_relbias_fa_enabled()) {
        const int n = ggml_cpu_try_fuse_inkling_relbias(cgraph, node_n, params);
        if (n > 0) {
            return n;
        }
    }

    // OPT-208: Gemma-4 GELU -> MUL(per-layer input) (GGML_CPU_GEMMA4_POST_FUSE=1, default OFF)
    int g4k = 0;
    if (node->op == GGML_OP_UNARY && !params->use_ref && ggml_cpu_gemma4_post_fuse_enabled() &&
        (g4k = ggml_cpu_gemma4_post_match(cgraph, node_n)) > 0) {
        ggml_compute_forward_gelu_mul_fused(params, node, cgraph->nodes[node_n + g4k]);
        if (params->ith == 0) {
            atomic_fetch_add_explicit(&ggml_cpu_gemma4_post_hits, 1, memory_order_relaxed);
        }
        return g4k;
    }

    // OPT-290 (GGML_CPU_LOGIT_SOFTCAP_FUSE=1, default OFF): Gemma/Inkling final logit softcap
    //   SCALE(x, 1/cap) -> UNARY(TANH) -> SCALE(cap) in one 16-wide pass (2 barriers + 2 full logit passes saved).
    if (node->op == GGML_OP_SCALE && !params->use_ref && ggml_cpu_logit_softcap_fuse_enabled()) {
        float inv_cap = 0.0f, cap = 0.0f;
        if (ggml_cpu_match_logit_softcap(cgraph, node_n, &inv_cap, &cap) == 2) {
            ggml_compute_forward_logit_softcap_fused(params, node->src[0], cgraph->nodes[node_n + 2], inv_cap, cap);
            return 2;
        }
    }

    const int mamba2 = ggml_cpu_try_mamba2(cgraph, node_n, params);
    if (mamba2) {
        return mamba2;
    }

#if defined(__AVX512F__)
    // OPT-23: GGML_CPU_HC_PRE_NORM_FUSE=1 (default OFF): DS41F DSV4_HC_PRE -> RMS_NORM -> MUL(gamma).
    // Bit-exact; drops 2 graph barriers (+1 internal K-split barrier kept) and 2 F32 round-trips per site.
    if (node->op == GGML_OP_DSV4_HC_PRE && node_n + 2 < cgraph->n_nodes &&
        ggml_cpu_hc_pre_norm_fuse_enabled()) {
        struct ggml_tensor * rms = cgraph->nodes[node_n + 1];
        struct ggml_tensor * mul = cgraph->nodes[node_n + 2];
        const struct ggml_tensor * x  = node->src[0];
        const struct ggml_tensor * hw = node->src[1];
        const struct ggml_tensor * gm = (mul->op == GGML_OP_MUL && mul->src[0] == rms) ? mul->src[1] :
                                        (mul->op == GGML_OP_MUL && mul->src[1] == rms) ? mul->src[0] : NULL;
        if (rms->op == GGML_OP_RMS_NORM && rms->src[0] == node && gm != NULL && gm != rms &&
            ggml_node_get_use_count(cgraph, node_n)     == 1 &&
            ggml_node_get_use_count(cgraph, node_n + 1) == 1 &&
            (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            (rms->flags  & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            (rms->flags  & (GGML_CPU_TFLAG_HC_SKIP | GGML_CPU_TFLAG_HC_ANCHOR)) == 0 &&
            (mul->flags  & (GGML_CPU_TFLAG_HC_SKIP | GGML_CPU_TFLAG_HC_ANCHOR)) == 0 &&
            (rms->flags  & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
            (mul->flags  & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
            !ggml_cpu_node_conv_skipped(rms) && !ggml_cpu_node_conv_skipped(mul) &&
            x && hw &&
            x->type == GGML_TYPE_F32 && hw->type == GGML_TYPE_F32 && gm->type == GGML_TYPE_F32 &&
            node->type == GGML_TYPE_F32 && rms->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 &&
            x->ne[1] == 4 && x->ne[3] == 1 && x->ne[0] >= 1 && x->ne[2] >= 1 &&
            x->nb[0] == sizeof(float) && hw->nb[0] == sizeof(float) &&
            ggml_is_contiguous(node) && ggml_is_contiguous(mul) && ggml_is_contiguous(gm) &&
            ggml_are_same_shape(node, rms) && ggml_are_same_shape(node, mul) &&
            gm->ne[0] == node->ne[0] && ggml_nrows(gm) == 1 &&
            !ggml_cpu_mm_ranges_overlap(mul, x) && !ggml_cpu_mm_ranges_overlap(mul, hw) &&
            !ggml_cpu_mm_ranges_overlap(mul, gm)) {
            ggml_compute_forward_dsv4_hc_pre_rms_norm_mul_fused(params, node, rms, mul);
            return 2;
        }
    }
#endif

    // [OPT-24 CSA2-SOFTPOOL] head = CONT(scores): fuse 6 nodes; CONT(values) (mode 2) is skipped: return -1
    if (node->op == GGML_OP_CONT && ggml_cpu_csa2_softpool_enabled()) {
        int iv = -1, stage = 0, sum_nth = 1;
        const int mode = ggml_cpu_csa2_softpool_match(cgraph, node_n, params, cplan, &iv, &stage, &sum_nth);
        if (mode > 0) {
            struct ggml_tensor * va = cgraph->nodes[node_n + 2]->src[0];
            ggml_compute_forward_csa2_softpool(params, cgraph->nodes[node_n]->src[0], mode == 2 ? va->src[0] : va,
                                               cgraph->nodes[node_n + 5], sum_nth, stage);
            return 5;
        }
        for (int js = node_n + 1; js < cgraph->n_nodes && js <= node_n + 16; ++js) {
            if (cgraph->nodes[js]->op == GGML_OP_CONT &&
                ggml_cpu_csa2_softpool_match(cgraph, js, params, cplan, &iv, &stage, &sum_nth) == 2 && iv == node_n) {
                return -1;
            }
        }
    }

    if (node->op == GGML_OP_RMS_NORM && node_n + 1 < cgraph->n_nodes &&
            ggml_cpu_hc_mixes_norm_fuse_enabled()) {
        struct ggml_tensor * mm = cgraph->nodes[node_n + 1];
        const struct ggml_tensor * x = node->src[0];
        const struct ggml_tensor * w = mm->src[0];
        const int skip = GGML_CPU_TFLAG_HC_SKIP | GGML_CPU_TFLAG_HC_ANCHOR;
        if (mm->op == GGML_OP_MUL_MAT && mm->src[1] == node && w && x && w->extra == NULL &&
                (mm->flags & skip) == 0 && (mm->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_node_get_use_count(cgraph, node_n) == 1 &&
                x->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 && mm->type == GGML_TYPE_F32 &&
                (w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_F16 ||
                 w->type == GGML_TYPE_BF16 || w->type == GGML_TYPE_Q8_0) &&
                ggml_is_contiguous(x) && ggml_is_contiguous(node) && ggml_is_contiguous(w) && ggml_is_contiguous(mm) &&
                ggml_are_same_shape(x, node) && x->ne[0] == w->ne[0] &&
                x->ne[0] > 0 && x->ne[1] > 0 && (x->ne[1] <= 32 || ggml_cpu_hc_mixes_norm_pp_ok(x, w, mm)) &&
                x->ne[2] == 1 && x->ne[3] == 1 && w->ne[2] == 1 && w->ne[3] == 1 &&
                w->ne[1] > 0 && w->ne[1] <= 64 &&
                ggml_get_op_params_i32(mm, 0) == GGML_PREC_DEFAULT && ggml_get_op_params_i32(mm, 1) == 0 &&
                !ggml_cpu_mm_ranges_overlap(node, x) && !ggml_cpu_mm_ranges_overlap(node, w) &&
                !ggml_cpu_mm_ranges_overlap(mm, x) && !ggml_cpu_mm_ranges_overlap(mm, w) &&
                !ggml_cpu_mm_ranges_overlap(mm, node)) {
            ggml_compute_forward_hc_mixes_norm_fused(params, node, mm);
            return 1;
        }
    }

    if (node->op == GGML_OP_ADD && node_n + 1 < cgraph->n_nodes) {
        static atomic_int enabled = ATOMIC_VAR_INIT(-1);
        int fuse = atomic_load_explicit(&enabled, memory_order_relaxed);
        if (fuse < 0) {
            const char * env = getenv("GGML_CPU_HC_POST_ADD_FUSE");
            fuse = (env == NULL || strcmp(env, "0") != 0);
            atomic_store_explicit(&enabled, fuse, memory_order_relaxed);
        }
        struct ggml_tensor * out = cgraph->nodes[node_n + 1];
        const struct ggml_tensor * a = node->src[0];
        const struct ggml_tensor * b = node->src[1];
        if (fuse && out->op == GGML_OP_DSV4_HC_POST && out->src[0] == node &&
                (out->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && !ggml_cpu_node_conv_skipped(out) && !ggml_is_empty(out) &&
                !(out->flags & (GGML_CPU_TFLAG_HC_SKIP | GGML_CPU_TFLAG_HC_ANCHOR)) &&
                !(node->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(cgraph, node_n) == 1 &&
                node->type == GGML_TYPE_F32 && a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(node) && ggml_is_contiguous(a) && ggml_is_contiguous(b) &&
                ggml_are_same_shape(node, a) && ggml_are_same_shape(node, b) &&
                !ggml_cpu_mm_ranges_overlap(node, a) && !ggml_cpu_mm_ranges_overlap(node, b) &&
                !ggml_cpu_mm_ranges_overlap(out, node) && !ggml_cpu_mm_ranges_overlap(out, a) &&
                !ggml_cpu_mm_ranges_overlap(out, b) &&
                !ggml_cpu_mm_ranges_overlap(out, out->src[1]) && !ggml_cpu_mm_ranges_overlap(out, out->src[2]) &&
                !ggml_cpu_mm_ranges_overlap(out, out->src[3]) &&
                !ggml_cpu_mm_ranges_overlap(node, out->src[1]) && !ggml_cpu_mm_ranges_overlap(node, out->src[2]) &&
                !ggml_cpu_mm_ranges_overlap(node, out->src[3])) {
            ggml_compute_forward_dsv4_hc_post_add(params, out);
            return 1;
        }
    }

    // OPT-87: Inkling-2-Mini dynamic-conv tap chain (GGML_CPU_INKLING_FUSE=1, default OFF)
    if (node->op == GGML_OP_CONT && ggml_cpu_inkling_fuse_enabled()) {
        const int n = ggml_cpu_try_fuse_inkling_dynconv(cgraph, node_n, params);
        if (n > 0) {
            return n;
        }
    }

    // Wave17B: Inkling-2-Mini pure-CPU clip() & LLM_FFN_SITU fusions (GGML_CPU_INK2_FUSE=1 default ON, =0 disables)
    {
        static int ink2_fuse_cached = -1;
        if (ink2_fuse_cached < 0) {
            const char * env = getenv("GGML_CPU_INK2_FUSE");
            ink2_fuse_cached = (!env || atoi(env) != 0) ? 1 : 0;
        }
        if (ink2_fuse_cached && !cplan->use_ref) {
            // (1) clip(): [MUL(x, scale)] -> SQR -> SUM_ROWS -> SQRT -> SCALE(s,b) -> FILL(thr) -> DIV -> CLAMP -> MUL(cur, clamp)
            const bool clip_with_scale = (node->op == GGML_OP_MUL && node_n + 8 < cgraph->n_nodes &&
                                          cgraph->nodes[node_n + 1]->op == GGML_OP_SQR &&
                                          cgraph->nodes[node_n + 1]->src[0] == node);
            const bool clip_no_scale   = (node->op == GGML_OP_SQR && node_n + 7 < cgraph->n_nodes);
            if (clip_with_scale || clip_no_scale) {
                const int off = clip_with_scale ? 1 : 0;
                struct ggml_tensor * cur_t  = clip_with_scale ? node : node->src[0];
                struct ggml_tensor * sqr_t  = cgraph->nodes[node_n + off + 0];
                struct ggml_tensor * sum_t  = cgraph->nodes[node_n + off + 1];
                struct ggml_tensor * sqrt_t = cgraph->nodes[node_n + off + 2];
                struct ggml_tensor * sc_t   = cgraph->nodes[node_n + off + 3];
                struct ggml_tensor * fill_t = cgraph->nodes[node_n + off + 4];
                struct ggml_tensor * div_t  = cgraph->nodes[node_n + off + 5];
                struct ggml_tensor * clp_t  = cgraph->nodes[node_n + off + 6];
                struct ggml_tensor * out_t  = cgraph->nodes[node_n + off + 7];
                const bool use_ok =
                    (!clip_with_scale || (ggml_node_get_use_count(cgraph, node_n) == 2 && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0)) &&
                    ggml_node_get_use_count(cgraph, node_n + off + 0) == 1 && (sqr_t->flags  & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    ggml_node_get_use_count(cgraph, node_n + off + 1) == 1 && (sum_t->flags  & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    ggml_node_get_use_count(cgraph, node_n + off + 2) == 1 && (sqrt_t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    ggml_node_get_use_count(cgraph, node_n + off + 3) == 2 && (sc_t->flags   & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    ggml_node_get_use_count(cgraph, node_n + off + 4) == 1 && (fill_t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    ggml_node_get_use_count(cgraph, node_n + off + 5) == 1 && (div_t->flags  & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    ggml_node_get_use_count(cgraph, node_n + off + 6) == 1 && (clp_t->flags  & GGML_TENSOR_FLAG_OUTPUT) == 0;
                if (use_ok && cur_t &&
                    sqr_t->op  == GGML_OP_SQR      && sqr_t->src[0]  == cur_t  &&
                    sum_t->op  == GGML_OP_SUM_ROWS && sum_t->src[0]  == sqr_t  &&
                    sqrt_t->op == GGML_OP_SQRT     && sqrt_t->src[0] == sum_t  &&
                    sc_t->op   == GGML_OP_SCALE    && sc_t->src[0]   == sqrt_t &&
                    fill_t->op == GGML_OP_FILL     && fill_t->src[0] == sc_t   &&
                    div_t->op  == GGML_OP_DIV      && div_t->src[0]  == fill_t && div_t->src[1] == sc_t &&
                    clp_t->op  == GGML_OP_CLAMP    && clp_t->src[0]  == div_t  &&
                    out_t->op  == GGML_OP_MUL      &&
                    ((out_t->src[0] == cur_t && out_t->src[1] == clp_t) ||
                     (out_t->src[0] == clp_t && out_t->src[1] == cur_t))) {
                    const struct ggml_tensor * src_x  = clip_with_scale ? node->src[0] : cur_t;
                    const struct ggml_tensor * src_sc = clip_with_scale ? node->src[1] : NULL;
                    if (src_x && src_x->type == GGML_TYPE_F32 && out_t->type == GGML_TYPE_F32 &&
                        src_x->nb[0] == sizeof(float) && out_t->nb[0] == sizeof(float) &&
                        ggml_are_same_shape(src_x, out_t) &&
                        (!src_sc || (src_sc->type == GGML_TYPE_F32 && src_sc->nb[0] == sizeof(float) &&
                                     src_sc->ne[0] == src_x->ne[0] &&
                                     (src_x->ne[1] % src_sc->ne[1]) == 0 &&
                                     (src_x->ne[2] % src_sc->ne[2]) == 0 &&
                                     (src_x->ne[3] % src_sc->ne[3]) == 0 &&
                                     !ggml_cpu_mm_ranges_overlap(out_t, src_sc))) &&
                        (!ggml_cpu_mm_ranges_overlap(out_t, src_x) ||
                         (out_t->data == src_x->data && ggml_are_same_stride(out_t, src_x)))) {
                        float scale_s = 1.0f, scale_b = 0.0f, thr = 1.0f, cmin = 0.0f, cmax = 1.0f;
                        memcpy(&scale_s, (const float *) sc_t->op_params + 0, sizeof(float));
                        memcpy(&scale_b, (const float *) sc_t->op_params + 1, sizeof(float));
                        memcpy(&thr,     (const float *) fill_t->op_params + 0, sizeof(float));
                        memcpy(&cmin,    (const float *) clp_t->op_params + 0, sizeof(float));
                        memcpy(&cmax,    (const float *) clp_t->op_params + 1, sizeof(float));
                        ggml_compute_forward_ink2_clip_fused(params, src_x, src_sc, out_t, scale_s, scale_b, thr, cmin, cmax);
                        return 7 + off;
                    }
                }
            }

            // (2) LLM_FFN_SITU: CONT(view_g) -> SCALE(1/b) -> TANH -> SCALE(b) -> SIGMOID(cont_g) -> MUL
            //                   -> [0..1 empty VIEW(view_u)] -> CONT(view_u) -> SCALE(1/lb) -> TANH -> SCALE(lb) -> MUL
            if (node->op == GGML_OP_CONT && node_n + 10 < cgraph->n_nodes &&
                ggml_node_get_use_count(cgraph, node_n) == 2 && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                struct ggml_tensor * g_sc1 = cgraph->nodes[node_n + 1];
                struct ggml_tensor * g_th  = cgraph->nodes[node_n + 2];
                struct ggml_tensor * g_sc2 = cgraph->nodes[node_n + 3];
                struct ggml_tensor * g_sig = cgraph->nodes[node_n + 4];
                struct ggml_tensor * act_t = cgraph->nodes[node_n + 5];
                const int skip_v = (node_n + 11 < cgraph->n_nodes && ggml_op_is_empty(cgraph->nodes[node_n + 6]->op)) ? 1 : 0;
                if (node_n + 10 + skip_v < cgraph->n_nodes) {
                    struct ggml_tensor * u_cnt = cgraph->nodes[node_n + 6 + skip_v];
                    struct ggml_tensor * u_sc1 = cgraph->nodes[node_n + 7 + skip_v];
                    struct ggml_tensor * u_th  = cgraph->nodes[node_n + 8 + skip_v];
                    struct ggml_tensor * u_sc2 = cgraph->nodes[node_n + 9 + skip_v];
                    struct ggml_tensor * out_t = cgraph->nodes[node_n + 10 + skip_v];
                    const bool situ_use_ok =
                        ggml_node_get_use_count(cgraph, node_n + 1) == 1 && (g_sc1->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        ggml_node_get_use_count(cgraph, node_n + 2) == 1 && (g_th->flags  & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        ggml_node_get_use_count(cgraph, node_n + 3) == 1 && (g_sc2->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        ggml_node_get_use_count(cgraph, node_n + 4) == 1 && (g_sig->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        ggml_node_get_use_count(cgraph, node_n + 5) == 1 && (act_t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        ggml_node_get_use_count(cgraph, node_n + 6 + skip_v) == 1 && (u_cnt->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        ggml_node_get_use_count(cgraph, node_n + 7 + skip_v) == 1 && (u_sc1->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        ggml_node_get_use_count(cgraph, node_n + 8 + skip_v) == 1 && (u_th->flags  & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        ggml_node_get_use_count(cgraph, node_n + 9 + skip_v) == 1 && (u_sc2->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
                    if (situ_use_ok &&
                        g_sc1->op == GGML_OP_SCALE && g_sc1->src[0] == node &&
                        g_th->op  == GGML_OP_UNARY && ggml_get_unary_op(g_th) == GGML_UNARY_OP_TANH && g_th->src[0] == g_sc1 &&
                        g_sc2->op == GGML_OP_SCALE && g_sc2->src[0] == g_th &&
                        g_sig->op == GGML_OP_UNARY && ggml_get_unary_op(g_sig) == GGML_UNARY_OP_SIGMOID && g_sig->src[0] == node &&
                        act_t->op == GGML_OP_MUL   && ((act_t->src[0] == g_sc2 && act_t->src[1] == g_sig) || (act_t->src[0] == g_sig && act_t->src[1] == g_sc2)) &&
                        u_cnt->op == GGML_OP_CONT  &&
                        u_sc1->op == GGML_OP_SCALE && u_sc1->src[0] == u_cnt &&
                        u_th->op  == GGML_OP_UNARY && ggml_get_unary_op(u_th) == GGML_UNARY_OP_TANH && u_th->src[0] == u_sc1 &&
                        u_sc2->op == GGML_OP_SCALE && u_sc2->src[0] == u_th &&
                        out_t->op == GGML_OP_MUL   && ((out_t->src[0] == act_t && out_t->src[1] == u_sc2) || (out_t->src[0] == u_sc2 && out_t->src[1] == act_t))) {
                        const struct ggml_tensor * vg = node->src[0];
                        const struct ggml_tensor * vu = u_cnt->src[0];
                        float inv_b = 1.0f, b_bias = 0.0f, b = 1.0f, b2_bias = 0.0f;
                        float inv_lb = 1.0f, lb_bias = 0.0f, lb = 1.0f, lb2_bias = 0.0f;
                        memcpy(&inv_b,    (const float *) g_sc1->op_params + 0, sizeof(float));
                        memcpy(&b_bias,   (const float *) g_sc1->op_params + 1, sizeof(float));
                        memcpy(&b,        (const float *) g_sc2->op_params + 0, sizeof(float));
                        memcpy(&b2_bias,  (const float *) g_sc2->op_params + 1, sizeof(float));
                        memcpy(&inv_lb,   (const float *) u_sc1->op_params + 0, sizeof(float));
                        memcpy(&lb_bias,  (const float *) u_sc1->op_params + 1, sizeof(float));
                        memcpy(&lb,       (const float *) u_sc2->op_params + 0, sizeof(float));
                        memcpy(&lb2_bias, (const float *) u_sc2->op_params + 1, sizeof(float));
                        if (vg && vu && b_bias == 0.0f && b2_bias == 0.0f && lb_bias == 0.0f && lb2_bias == 0.0f &&
                            vg->type == GGML_TYPE_F32 && vu->type == GGML_TYPE_F32 && out_t->type == GGML_TYPE_F32 &&
                            vg->nb[0] == sizeof(float) && vu->nb[0] == sizeof(float) && out_t->nb[0] == sizeof(float) &&
                            ggml_are_same_shape(vg, out_t) && ggml_are_same_shape(vu, out_t) &&
                            !ggml_cpu_mm_ranges_overlap(out_t, vg) && !ggml_cpu_mm_ranges_overlap(out_t, vu)) {
                            ggml_compute_forward_ink2_situ_fused(params, vg, vu, out_t, inv_b, b, inv_lb, lb);
                            return 10 + skip_v;
                        }
                    }
                }
            }

            // (3) Wave18B control() tails: UNARY(TANH, raw) -> MUL(tanh, x) -> SUB(acc, mul) or ADD(acc, mul)
            // Eliminates 2 barriers/call (~384 barriers/tok on Inkling-2-Mini).
            if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_TANH &&
                node_n + 2 < cgraph->n_nodes &&
                ggml_node_get_use_count(cgraph, node_n)     == 1 && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                ggml_node_get_use_count(cgraph, node_n + 1) == 1 && (cgraph->nodes[node_n + 1]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                struct ggml_tensor * mul_t = cgraph->nodes[node_n + 1];
                struct ggml_tensor * fin_t = cgraph->nodes[node_n + 2];
                if (mul_t->op == GGML_OP_MUL && (mul_t->src[0] == node || mul_t->src[1] == node) &&
                    mul_t->src[0] != mul_t->src[1] &&
                    ((fin_t->op == GGML_OP_SUB && fin_t->src[1] == mul_t && fin_t->src[0] != mul_t) ||
                     (fin_t->op == GGML_OP_ADD && (fin_t->src[0] == mul_t || fin_t->src[1] == mul_t) && fin_t->src[0] != fin_t->src[1]))) {
                    const struct ggml_tensor * raw_t = node->src[0];
                    const struct ggml_tensor * x_t   = (mul_t->src[0] == node) ? mul_t->src[1] : mul_t->src[0];
                    const struct ggml_tensor * acc_t = (fin_t->src[0] == mul_t) ? fin_t->src[1] : fin_t->src[0];
                    if (raw_t && x_t && acc_t &&
                        raw_t->type == GGML_TYPE_F32 && x_t->type == GGML_TYPE_F32 &&
                        acc_t->type == GGML_TYPE_F32 && fin_t->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(raw_t) && ggml_is_contiguous(x_t) &&
                        ggml_is_contiguous(acc_t) && ggml_is_contiguous(fin_t) &&
                        ggml_are_same_shape(raw_t, fin_t) && ggml_are_same_shape(x_t, fin_t) && ggml_are_same_shape(acc_t, fin_t) &&
                        (fin_t->data == raw_t->data || !ggml_cpu_mm_ranges_overlap(fin_t, raw_t)) &&
                        (fin_t->data == x_t->data   || !ggml_cpu_mm_ranges_overlap(fin_t, x_t)) &&
                        (fin_t->data == acc_t->data || !ggml_cpu_mm_ranges_overlap(fin_t, acc_t))) {
                        ggml_compute_forward_ink2_tanh_mul_addsub_fused(params, raw_t, x_t, acc_t, fin_t, fin_t->op == GGML_OP_SUB ? 1 : 0);
                        return 2;
                    }
                }
            }

            // (4) Wave18B convolve() tail: ADD(a, b) -> SCALE(add, s, bias) (-192 barriers/tok on Inkling-2-Mini).
            if (node->op == GGML_OP_ADD && node_n + 1 < cgraph->n_nodes &&
                ggml_node_get_use_count(cgraph, node_n) == 1 && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                struct ggml_tensor * sc_t = cgraph->nodes[node_n + 1];
                if (sc_t->op == GGML_OP_SCALE && sc_t->src[0] == node &&
                    node->src[0] && node->src[1] &&
                    node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32 && sc_t->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(node->src[1]) && ggml_is_contiguous(sc_t) &&
                    ggml_are_same_shape(node->src[0], sc_t) && ggml_are_same_shape(node->src[1], sc_t) &&
                    (sc_t->data == node->src[0]->data || !ggml_cpu_mm_ranges_overlap(sc_t, node->src[0])) &&
                    (sc_t->data == node->src[1]->data || !ggml_cpu_mm_ranges_overlap(sc_t, node->src[1]))) {
                    float s = 1.0f, bias = 0.0f;
                    memcpy(&s,    (const float *) sc_t->op_params + 0, sizeof(float));
                    memcpy(&bias, (const float *) sc_t->op_params + 1, sizeof(float));
                    ggml_compute_forward_add_scale_fused(params, node->src[0], node->src[1], sc_t, s, bias);
                    return 1;
                }
            }

            // (5) Wave18B mix() CONCAT(dim=1) chain -> RMS_NORM fusion (~700-1000 barriers/tok + zero concat copies).
            if (node->op == GGML_OP_CONCAT && node_n + 1 < cgraph->n_nodes) {
                int32_t dim0 = -1;
                memcpy(&dim0, node->op_params, sizeof(int32_t));
                if (dim0 == 1 && node->src[0] && node->src[1] &&
                    node->src[0]->ne[1] == 1 && node->src[1]->ne[1] == 1 &&
                    ggml_node_get_use_count(cgraph, node_n) == 1 && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                    const struct ggml_tensor * rev_srcs[16];
                    int n_cat = 1;
                    rev_srcs[0] = node->src[1];
                    rev_srcs[1] = node->src[0];
                    struct ggml_tensor * prev_cat = node;
                    bool chain_ok = true;
                    while (n_cat < 15 && node_n + n_cat < cgraph->n_nodes) {
                        struct ggml_tensor * nxt = cgraph->nodes[node_n + n_cat];
                        if (nxt->op != GGML_OP_CONCAT) break;
                        int32_t d = -1;
                        memcpy(&d, nxt->op_params, sizeof(int32_t));
                        if (d != 1 || nxt->src[1] != prev_cat || !nxt->src[0] || nxt->src[0]->ne[1] != 1 ||
                            ggml_node_get_use_count(cgraph, node_n + n_cat) != 1 ||
                            (nxt->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                            chain_ok = false;
                            break;
                        }
                        rev_srcs[n_cat + 1] = nxt->src[0];
                        prev_cat = nxt;
                        n_cat++;
                    }
                    if (chain_ok && node_n + n_cat < cgraph->n_nodes) {
                        struct ggml_tensor * rms_t = cgraph->nodes[node_n + n_cat];
                        const int n_srcs = n_cat + 1;
                        if (rms_t->op == GGML_OP_RMS_NORM && rms_t->src[0] == prev_cat &&
                            rms_t->type == GGML_TYPE_F32 && rms_t->nb[0] == sizeof(float) &&
                            rms_t->ne[1] == n_srcs && rms_t->ne[3] == 1) {
                            const struct ggml_tensor * srcs[16];
                            bool all_ok = true;
                            for (int k = 0; k < n_srcs; ++k) {
                                const struct ggml_tensor * s = rev_srcs[n_srcs - 1 - k];
                                if (!s || s->type != GGML_TYPE_F32 || s->nb[0] != sizeof(float) ||
                                    s->ne[0] != rms_t->ne[0] || s->ne[1] != 1 ||
                                    s->ne[2] != rms_t->ne[2] || s->ne[3] != 1 ||
                                    ggml_cpu_mm_ranges_overlap(rms_t, s)) {
                                    all_ok = false;
                                    break;
                                }
                                srcs[k] = s;
                            }
                            if (all_ok) {
                                float eps = 0.0f;
                                memcpy(&eps, rms_t->op_params, sizeof(float));
                                ggml_compute_forward_concat_dim1_rms_norm_fused(params, srcs, n_srcs, rms_t, eps);
                                return n_cat;
                            }
                        }
                    }
                }
            }
        }
    }

    if (node->op == GGML_OP_UNARY) {
        const int skip = ggml_cpu_bcast_sigmoid_mul_add(cgraph, node_n, params);
        if (skip) return skip;
    }

    // OPT-205: GDN dt ADD->SOFTPLUS->MUL and (broadcast) SIGMOID->MUL, env-gated, never under use_ref
    if (!params->use_ref && node->op == GGML_OP_UNARY && ggml_cpu_opt205_enabled()) {
        if (node->op == GGML_OP_UNARY && ggml_cpu_opt205_sig_match(cgraph, node_n) == 1) {
            ggml_cpu_opt205_sig_compute(params, node, cgraph->nodes[node_n + 1]);
            return 1;
        }
    }

    // OPT-304: GGML_CPU_SIGMOID_MUL_STRIDED_AVX512=1 (default OFF) [CONT] -> SIGMOID -> RESHAPE* -> MUL, one pass.
    if (!params->use_ref && (node->op == GGML_OP_CONT ||
            (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID)) &&
            ggml_cpu_sigmoid_mul_strided_enabled()) {
        const struct ggml_tensor * z = NULL;
        const struct ggml_tensor * a = NULL;
        const int jm = ggml_cpu_sigmoid_mul_strided_match(cgraph, node_n, &z, &a);
        if (jm > node_n) {
            ggml_compute_forward_sigmoid_mul_strided_f32(params, z, a, cgraph->nodes[jm]);
            return jm - node_n;
        }
    }

    // GGML_CPU_SIGMOID_MUL_FUSE (default ON, =0 disables): UNARY(SIGMOID, z) -> MUL(a, sig), elementwise,
    // bit-identical to scalar 1/(1+expf(-z)) * a (skipped when GGML_VEC_SIGMOID selects the SIMD approximation)
    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID &&
            node_n + 1 < cgraph->n_nodes && ggml_cpu_sigmoid_mul_fuse_enabled()) {
        struct ggml_tensor * mul = cgraph->nodes[node_n + 1];
        const struct ggml_tensor * z = node->src[0];
        const struct ggml_tensor * a = NULL;
        if (mul->op == GGML_OP_MUL) {
            a = (mul->src[0] == node) ? mul->src[1] : (mul->src[1] == node ? mul->src[0] : NULL);
        }
        if (a && mul->src[0] != mul->src[1] && z->type == GGML_TYPE_F32 && a->type == GGML_TYPE_F32 &&
                node->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 &&
                ggml_node_get_use_count(cgraph, node_n) == 1 &&
                (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && node->data != NULL &&
                ggml_are_same_shape(a, z) && ggml_are_same_shape(mul, z) &&
                ggml_is_contiguous(a) && ggml_is_contiguous(z) && ggml_is_contiguous(mul) &&
                !ggml_cpu_mm_ranges_overlap(node, a) && !ggml_cpu_mm_ranges_overlap(node, mul)) {
            const bool sole = true;
            // mul may only alias a or z exactly (in place), never partially
            const float * zp = (const float *) z->data;
            const float * ap = (const float *) a->data;
            float * mp = (float *) mul->data;
            const bool alias_ok = (mp == ap || !ggml_cpu_mm_ranges_overlap(mul, a)) &&
                                  (mp == zp || !ggml_cpu_mm_ranges_overlap(mul, z));
            if (sole && alias_ok) {
                const int64_t N     = ggml_nelements(mul);
                const int64_t nchk  = (N + 15) / 16;
                const int64_t per   = (nchk + params->nth - 1) / params->nth;
                const int64_t i0    = MIN(N, per * params->ith * 16);
                const int64_t i1    = MIN(N, (per * params->ith + per) * 16);
                int64_t i = i0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                if (ggml_cpu_sigmoid_mul_avx512_enabled()) {
                    for (; i + 16 <= i1; i += 16) {
                        const __m512 s = ggml_v_sigmoid(_mm512_loadu_ps(zp + i));
                        _mm512_storeu_ps(mp + i, _mm512_mul_ps(_mm512_loadu_ps(ap + i), s));
                    }
                }
#endif
                for (; i < i1; i++) {
                    const float s = 1.f / (1.f + expf(-zp[i]));
                    mp[i] = ap[i] * s;
                }
                return 1;
            }
        }
    }

    // OPT-207: ADD(ADD(a,b),c) -> one bit-exact pass
    if (node->op == GGML_OP_ADD && !params->use_ref && ggml_cpu_add3_resid_enabled()) {
        const struct ggml_tensor * c3 = NULL;
        struct ggml_tensor * B = ggml_cpu_add3_resid_match(cgraph, node_n, &c3);
        if (B != NULL) {
            ggml_compute_forward_add3_f32_fused(params, B, node->src[0], node->src[1], c3);
            if (params->ith == 0) {
                atomic_fetch_add_explicit(&ggml_cpu_add3_resid_hits, 1, memory_order_relaxed);
            }
            return 1;
        }
    }
#if defined(GGML_USE_IQK_MULMAT)
    if (!cplan->abort_callback) {
        const int skip = ggml_cpu_try_mmid_down_wsum(cgraph, node_n, params);
        if (skip > 0) {
            return skip;
        }
    }
#endif

    // AK-CPU-MOE-WSUM-FOLD: MUL(experts, weights) + the expert-sum ADD chain -> one pass, one barrier
    if (ggml_cpu_moe_wsum_fold && node->op == GGML_OP_MUL) {
        const int last = ggml_cpu_moe_wsum_match(cgraph, node_n);
        if (last > node_n) {
            const struct ggml_tensor * e[2] = { NULL, NULL };
            const int nr = (!params->use_ref && ggml_cpu_moe_wsum_resid_enabled())
                               ? ggml_cpu_moe_wsum_resid_match(cgraph, node_n, last, e) : 0;
            ggml_cpu_moe_wsum_compute(params, node, cgraph->nodes[last + nr], e[0], e[1]);
            return last + nr - node_n;
        }
    }

#if defined(GGML_USE_IQK_MULMAT) && defined(IQK_IMPLEMENT)
    // DS41F-C26 #35g + CPU-35G-FUSED-UPGATE-SWIGLU-QUANTS: Fused flat-slab MoE up + gate +
    // optional clamp + SwiGLU for MXFP4 / IQ4_NL / IQ3_S / IQ4_XS and (under
    // GGML_CPU_FUSED_UPGATE_QUANTS=1) Q4_K / Q8_0. Checked before the legacy 2-barrier Q4_K
    // cohort path so Q4_K/Q8_0 take the lockstep ZMM flat-slab kernel first, and fall back
    // cleanly when GGML_CPU_FUSED_UPGATE_QUANTS=0 or n_tok > 32.
    if (node->op == GGML_OP_MUL_MAT_ID && node_n + 2 < cgraph->n_nodes) {
        struct ggml_tensor * up = NULL;
        struct ggml_tensor * gate = NULL;
        struct ggml_tensor * glu = NULL;
        float limit = 0.0f;
        const int skip = ggml_cpu_match_moe_up_gate_clamp(cgraph, node_n, &up, &gate, &glu, &limit);
        if (skip > 0 && up->src[0] && gate->src[0] && up->src[1] && up->src[2] &&
                up->src[0]->extra == NULL && gate->src[0]->extra == NULL &&
                glu->data != NULL && up->src[1]->data != NULL && up->src[2]->data != NULL &&
                (up->src[0]->type == GGML_TYPE_MXFP4  ||
                 up->src[0]->type == GGML_TYPE_NVFP4  ||
                 up->src[0]->type == GGML_TYPE_IQ4_NL ||
                 up->src[0]->type == GGML_TYPE_IQ3_S  ||
                 up->src[0]->type == GGML_TYPE_IQ4_XS ||
                 (iqk_cpu_fused_upgate_allows(iqk_cpu_fused_upgate_quants_mode(), true, (int) up->src[0]->type))) &&
                !ggml_cpu_mm_ranges_overlap(glu, up->src[2]->view_src ? up->src[2]->view_src : up->src[2])) {
            const bool aliases_src1 = ggml_cpu_mm_ranges_overlap(glu, up->src[1]);
            if (ggml_iqk_try_moe_up_gate_slab(params, up, gate, glu, limit, aliases_src1)) {
                return skip;
            }
        }
    }
    if (node->op == GGML_OP_MUL_MAT_ID && node_n + 2 < cgraph->n_nodes) {
        struct ggml_tensor * up   = node;
        struct ggml_tensor * gate = cgraph->nodes[node_n + 1];
        struct ggml_tensor * glu  = cgraph->nodes[node_n + 2];

        const struct ggml_tensor * up_w   = up->src[0];
        const struct ggml_tensor * gate_w = gate->src[0];
        const struct ggml_tensor * src    = up->src[1];
        const struct ggml_tensor * ids    = up->src[2];

        const char * iqk = getenv("GGML_IQK");
        const bool qtype = up_w && (up_w->type == GGML_TYPE_Q4_K || up_w->type == GGML_TYPE_Q5_K);
        const bool same_weights = qtype && gate_w && gate_w->type == up_w->type &&
            memcmp(gate_w->ne, up_w->ne, sizeof(up_w->ne)) == 0 &&
            memcmp(gate_w->nb, up_w->nb, sizeof(up_w->nb)) == 0;

        if ((iqk == NULL || strcmp(iqk, "0") != 0) &&
            gate->op == GGML_OP_MUL_MAT_ID && glu->op == GGML_OP_GLU &&
            (gate->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
            (glu->flags  & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
            ggml_node_has_n_uses(cgraph, node_n,     1) &&
            ggml_node_has_n_uses(cgraph, node_n + 1, 1) &&
            glu->src[0] == gate && glu->src[1] == up &&
            ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
            gate->src[1] == src && gate->src[2] == ids &&
            src && ids && src->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 &&
            up->type == GGML_TYPE_F32 && gate->type == GGML_TYPE_F32 && glu->type == GGML_TYPE_F32 &&
            same_weights && up_w->ne[0] == src->ne[0] && up_w->ne[1] >= 32 && up_w->ne[3] == 1 &&
            up_w->ne[2] > 0 && src->ne[0] > 0 && src->ne[1] > 0 && src->ne[3] == 1 &&
            ids->ne[0] > 0 && ids->ne[1] > 0 &&
            ids->ne[2] == 1 && ids->ne[3] == 1 && ids->ne[1] == src->ne[2] &&
            ids->ne[0] % src->ne[1] == 0 &&
            ggml_are_same_shape(up, gate) && ggml_are_same_shape(up, glu) &&
            ggml_is_contiguous(up_w) && ggml_is_contiguous(gate_w) &&
            ggml_is_contiguous(src) && ggml_is_contiguous(ids) &&
            ggml_is_contiguous(up) && ggml_is_contiguous(gate) && ggml_is_contiguous(glu) &&
            up_w->ne[0] % QK_K == 0 &&
            up_w->nb[0] == ggml_type_size(up_w->type) &&
            up_w->nb[1] == ggml_row_size(up_w->type, up_w->ne[0]) &&
            up_w->nb[2] == up_w->nb[1] * up_w->ne[1] &&
            src->nb[0] == sizeof(float) && ids->nb[0] == sizeof(int32_t) &&
            up->ne[0] == up_w->ne[1] && up->ne[1] == ids->ne[0] && up->ne[2] == ids->ne[1] &&
            params->wdata != NULL) {

            struct iqk_moe_row_mapping {
                int32_t i1;
                int32_t i2;
            };

            const int64_t ne10  = src->ne[0];
            const int64_t ne11  = src->ne[1];
            const int64_t ne12  = src->ne[2];
            const int64_t n_ids = ids->ne[0];
            const int64_t n_as  = up_w->ne[2];
            const size_t act_row = (size_t) (ne10 / 32) * 36;
            const size_t act_size = act_row * ne11 * ne12;

            char * base = (char *) params->wdata;
            char * cursor = base + GGML_PAD(act_size, sizeof(int64_t));
            int64_t * row_counts = (int64_t *) cursor;
            int64_t * direct = row_counts + n_as;
            cursor += GGML_PAD((size_t) (n_as + 1) * sizeof(int64_t), sizeof(int64_t));
            struct iqk_moe_row_mapping * rows = (struct iqk_moe_row_mapping *) cursor;
            cursor += (size_t) n_as * n_ids * ids->ne[1] * sizeof(*rows);

            if (params->wdata && params->wsize >= (size_t) (cursor - base)) {
                if (params->ith == 0) {
                    memset(row_counts, 0, (size_t) n_as * sizeof(*row_counts));
                    for (int64_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
                        for (int64_t id = 0; id < n_ids; ++id) {
                            const int32_t expert = *(const int32_t *)
                                ((const char *) ids->data + iid1 * ids->nb[1] + id * ids->nb[0]);
                            if (expert < 0 || expert >= n_as) {
                                continue;
                            }
                            const size_t offset = (size_t) expert * n_ids * ids->ne[1] + row_counts[expert]++;
                            rows[offset].i1 = (int32_t) id;
                            rows[offset].i2 = (int32_t) iid1;
                        }
                    }

                    *direct = 1;
                    const int rowexact_n = ggml_cpu_rowexact_n();
                    const bool global_rowexact = !params->disable_rowexact &&
                        ids->ne[1] > 1 && ids->ne[1] <= rowexact_n;
                    for (int64_t expert = 0; expert < n_as; ++expert) {
                        const int64_t nr = row_counts[expert];
                        if (nr == 0) {
                            continue;
                        }
                        const size_t map_offset = (size_t) expert * n_ids * ids->ne[1];
                        const bool local_rowexact = nr > 1 && nr <= rowexact_n;
                        if (local_rowexact != global_rowexact) {
                            *direct = 0;
                        }
                        const bool up_direct = iqk_mul_mat_moe_rows(
                                up_w->ne[1], nr, up_w->ne[0], (int) ne11,
                                (int) up_w->type,
                                (const char *) up_w->data + (size_t) expert * up_w->nb[2], up_w->nb[1],
                                GGML_TYPE_Q8_2_X4, base, act_row,
                                (float *) glu->data, glu->nb[1], glu->nb[2], rows + map_offset, 0, 0);
                        const bool gate_direct = iqk_mul_mat_moe_rows(
                                gate_w->ne[1], nr, gate_w->ne[0], (int) ne11,
                                (int) gate_w->type,
                                (const char *) gate_w->data + (size_t) expert * gate_w->nb[2], gate_w->nb[1],
                                GGML_TYPE_Q8_2_X4, base, act_row,
                                (float *) glu->data, glu->nb[1], glu->nb[2], rows + map_offset, 0, 0);
                        if (!up_direct || !gate_direct) {
                            *direct = 0;
                        }
                    }
                }

                ggml_barrier(params->threadpool);

                if (*direct) {
                    for (int64_t ir = params->ith; ir < ne11 * ne12; ir += params->nth) {
                        const int64_t i12 = ir / ne11;
                        const int64_t i11 = ir % ne11;
                        quantize_row_q8_2_x4(
                                (const float *) ((const char *) src->data + i12 * src->nb[2] + i11 * src->nb[1]),
                                base + (size_t) ir * act_row, ne10);
                    }

                    if (params->ith == 0) {
                        for (int64_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
                            for (int64_t id = 0; id < n_ids; ++id) {
                                const int32_t expert = *(const int32_t *)
                                    ((const char *) ids->data + iid1 * ids->nb[1] + id * ids->nb[0]);
                                if (expert < 0 || expert >= n_as) {
                                    memset((char *) glu->data + id * glu->nb[1] + iid1 * glu->nb[2],
                                            0, (size_t) glu->ne[0] * sizeof(float));
                                }
                            }
                        }
                    }

                    ggml_barrier(params->threadpool);

                    int64_t active_experts = 0;
                    int64_t total_rows = 0;
                    for (int64_t expert = 0; expert < n_as; ++expert) {
                        if (row_counts[expert] > 0) {
                            ++active_experts;
                            total_rows += row_counts[expert];
                        }
                    }

                    int64_t expert_begin = 0;
                    int64_t expert_end = n_as;
                    int cohort_ith = params->ith;
                    int cohort_nth = params->nth;
                    if (active_experts > 1 && active_experts <= params->nth) {
                        const int64_t extra_workers = params->nth - active_experts;
                        int64_t active_before = 0;
                        int64_t rows_before = 0;

                        expert_begin = n_as;
                        for (int64_t expert = 0; expert < n_as; ++expert) {
                            const int64_t nr = row_counts[expert];
                            if (nr == 0) {
                                continue;
                            }

                            const int64_t cohort_begin = active_before + extra_workers * rows_before / total_rows;
                            ++active_before;
                            rows_before += nr;
                            const int64_t cohort_end = active_before + extra_workers * rows_before / total_rows;
                            if (params->ith >= cohort_begin && params->ith < cohort_end) {
                                expert_begin = expert;
                                expert_end = expert + 1;
                                cohort_ith = params->ith - cohort_begin;
                                cohort_nth = cohort_end - cohort_begin;
                                break;
                            }
                        }
                        GGML_ASSERT(expert_begin < n_as);
                    }

                    for (int64_t expert = expert_begin; expert < expert_end; ++expert) {
                        const int64_t nr = row_counts[expert];
                        if (nr == 0) {
                            continue;
                        }
                        const size_t map_offset = (size_t) expert * n_ids * ids->ne[1];
                        const bool ok = iqk_moe_fused_up_gate(
                                up_w->ne[1], nr, up_w->ne[0], (int) ne11, GGML_UNARY_OP_SILU,
                                (int) up_w->type,
                                (const char *) up_w->data   + (size_t) expert * up_w->nb[2],
                                (const char *) gate_w->data + (size_t) expert * gate_w->nb[2],
                                up_w->nb[1], GGML_TYPE_Q8_2_X4, base, act_row,
                                NULL, NULL, (float *) glu->data, glu->nb[1], glu->nb[2],
                                rows + map_offset, 0.0f, cohort_ith, cohort_nth);
                        if (!ok) {
                            GGML_ABORT("IQK fused up-gate preflight mismatch");
                        }
                    }
                    return 2;
                }
            }
        }
    }
    // CH-19 Q8_0 extension: leave the established Q4_K/Q5_K block above unchanged.
    // The argv switch enables only this disjoint Q8_0 route; the helper also requires
    // GGML_IQK=1 and GGML_IQK_Q8_0=1 and declines unsupported shapes before fusion.
    if (node->op == GGML_OP_MUL_MAT_ID && cplan->fused_moe_upgate_q8 &&
            node_n + 2 < cgraph->n_nodes) {
        struct ggml_tensor * up = NULL;
        struct ggml_tensor * gate = NULL;
        if (ggml_cpu_can_fuse_moe_up_gate(cgraph, node_n, &up, &gate) &&
                up->src[0] && up->src[0]->type == GGML_TYPE_Q8_0 &&
                ggml_iqk_try_moe_up_gate(params, up, gate, cgraph->nodes[node_n + 2])) {
            return 2;
        }
    }
    // CPU-35G-FUSED-UPGATE-SWIGLU-QUANTS + WAVE5-DEFAULT-GATING-TUNE: Fused flat-slab dense FFN up + gate +
    // optional clamp + SwiGLU (off in default auto mode; engaged under explicit GGML_CPU_FUSED_UPGATE_SWIGLU=1
    // or GGML_CPU_FUSED_UPGATE_QUANTS=1; respects CPU_REPACK extra-buffers).
    if (node->op == GGML_OP_MUL_MAT && node_n + 2 < cgraph->n_nodes &&
        (iqk_cpu_fused_upgate_quants_mode() >= 2 || iqk_cpu_q8_0_dense_upgate_enabled())) {
        struct ggml_tensor * up = NULL;
        struct ggml_tensor * gate = NULL;
        struct ggml_tensor * glu = NULL;
        float limit = 0.0f;
        const int skip = ggml_cpu_match_dense_up_gate_clamp(cgraph, node_n, &up, &gate, &glu, &limit);
        if (skip > 0 && up->src[0] && gate->src[0] && up->src[1] &&
                up->src[0]->extra == NULL && gate->src[0]->extra == NULL &&
                glu->data != NULL && up->src[1]->data != NULL &&
                (iqk_cpu_fused_upgate_allows(iqk_cpu_fused_upgate_quants_mode(), false, (int) up->src[0]->type) ||
                 (up->src[0]->type == GGML_TYPE_Q8_0 && iqk_cpu_q8_0_dense_upgate_enabled()))) {
            const bool aliases_src1 = ggml_cpu_mm_ranges_overlap(glu, up->src[1]);
            if (ggml_iqk_try_dense_up_gate_slab(params, up, gate, glu, limit, aliases_src1)) {
                return skip;
            }
        }
    }
#endif

    // [OPT-19 LID-TOPK-FUSED] GGML_CPU_LID_TOPK_FUSED=1 (default OFF): LIGHTNING_INDEXER -> TOP_K [-> CONT]
    if (node->op == GGML_OP_LIGHTNING_INDEXER && node_n + 1 < cgraph->n_nodes && ggml_cpu_lid_topk_fused_enabled()) {
        const uint32_t skip_f = GGML_CPU_TFLAG_HC_SKIP | GGML_CPU_TFLAG_HC_ANCHOR;
        struct ggml_tensor * topk = cgraph->nodes[node_n + 1];
        if (topk->op == GGML_OP_TOP_K && topk->src[0] == node && topk->type == GGML_TYPE_I32 && topk->ne[0] > 0 &&
                (topk->flags & skip_f) == 0 && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                ggml_node_get_use_count(cgraph, node_n) == 1 &&
                ggml_is_contiguous(node) && ggml_is_contiguous(topk) && !ggml_cpu_mm_ranges_overlap(topk, node)) {
            struct ggml_tensor * out = topk;
            int n = 1;
            if (node_n + 2 < cgraph->n_nodes) {
                struct ggml_tensor * cont = cgraph->nodes[node_n + 2];
                if (cont->op == GGML_OP_CONT && cont->src[0] == topk && cont->type == GGML_TYPE_I32 &&
                        (cont->flags & skip_f) == 0 && (topk->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        ggml_node_get_use_count(cgraph, node_n + 1) == 1 &&
                        ggml_is_contiguous(cont) && ggml_are_same_shape(cont, topk) &&
                        !ggml_cpu_mm_ranges_overlap(cont, node)) {
                    out = cont;
                    n = 2;
                }
            }
            ggml_compute_forward_lid_topk_fused(params, node, topk, out);
            return n;
        }
    }

#if defined(GGML_USE_IQK_MULMAT)
    // OPT-219: adjacent iqk-route MUL_MATs sharing src1 -> one activation quantization, <= 1 barrier
    if (node->op == GGML_OP_MUL_MAT && node_n + 1 < cgraph->n_nodes && ggml_cpu_qkv_shared_quant_enabled()) {
        struct ggml_tensor * sib[GGML_CPU_MM_SIBLING_MAX];
        int act = -1;
        const int k = ggml_cpu_qkv_sib_group(cgraph, node_n, params, sib, &act);
        if (k >= 2) {
            ggml_iqk_mul_mat_siblings(params, sib, k, act);
            return k - 1;
        }
    }
#endif

    // AK-Q38FN-CPU-GDNPROJ-FUSE: adjacent single-row MUL_MATs sharing src1 -> one pass, one barrier
    if (node->op == GGML_OP_MUL_MAT && ggml_cpu_mm_sibling_fuse && node_n + 1 < cgraph->n_nodes) {
        const int k = ggml_cpu_mm_sibling_group(cgraph, node_n, params);
        if (k >= 2) {
            ggml_compute_forward_mul_mat_siblings(params, cgraph, node_n, k);
            return k - 1;
        }
    }

    // [Wave13 GDN-CONV-L2-FUSE]: fuse SSM_CONV -> SILU -> VIEW(q) -> L2_NORM(q) -> VIEW(k) -> L2_NORM(k)
    if (node->op == GGML_OP_SSM_CONV && !cplan->use_ref && node_n + 5 < cgraph->n_nodes) {
        const int n = ggml_cpu_try_fuse_gdn_conv_l2(
            params, cgraph, node_n,
            ggml_node_get_use_count(cgraph, node_n + 0),
            ggml_node_get_use_count(cgraph, node_n + 1),
            ggml_node_get_use_count(cgraph, node_n + 2),
            ggml_node_get_use_count(cgraph, node_n + 4));
        if (n > 0) {
            return n;
        }
    }

    // [Wave10 QSA-IDX-REDUCE-FUSE]: fuse RELU(x [B, H, T, S]) -> PERMUTE(1,0,2,3) -> CONT -> SUM_ROWS
    // into one unit-stride AVX-512 vertical ReLU+sum pass across all threads (no 1T RELU, no 4B memcpy transpose).
    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_RELU &&
            node_n + 3 < cgraph->n_nodes &&
            cgraph->nodes[node_n + 1]->op == GGML_OP_PERMUTE &&
            cgraph->nodes[node_n + 2]->op == GGML_OP_CONT &&
            cgraph->nodes[node_n + 3]->op == GGML_OP_SUM_ROWS) {
        struct ggml_tensor * relu_n = node;
        struct ggml_tensor * perm_n = cgraph->nodes[node_n + 1];
        struct ggml_tensor * cont_n = cgraph->nodes[node_n + 2];
        struct ggml_tensor * sum_n  = cgraph->nodes[node_n + 3];
        const struct ggml_tensor * src = relu_n->src[0];
        if (src && src->type == GGML_TYPE_F32 && sum_n->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(src) && ggml_is_contiguous(sum_n) &&
                perm_n->src[0] == relu_n && cont_n->src[0] == perm_n && sum_n->src[0] == cont_n &&
                ggml_node_get_use_count(cgraph, node_n)     == 1 &&
                ggml_node_get_use_count(cgraph, node_n + 1) == 1 &&
                ggml_node_get_use_count(cgraph, node_n + 2) == 1 &&
                (relu_n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                (perm_n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                (cont_n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                perm_n->ne[0] == src->ne[1] && perm_n->ne[1] == src->ne[0] &&
                perm_n->ne[2] == src->ne[2] && perm_n->ne[3] == src->ne[3] &&
                perm_n->nb[0] == src->nb[1] && perm_n->nb[1] == src->nb[0] &&
                sum_n->ne[0] == 1 && sum_n->ne[1] == src->ne[0] &&
                sum_n->ne[2] == src->ne[2] && sum_n->ne[3] == src->ne[3] &&
                !ggml_cpu_mm_ranges_overlap(sum_n, src)) {
            const int64_t B  = src->ne[0];
            const int64_t H  = src->ne[1];
            const int64_t TS = src->ne[2] * src->ne[3];
            const int64_t N  = B * TS;
            const int64_t n16 = (N + 15) / 16;
            const int64_t i0 = MIN(N, ((n16 * params->ith) / params->nth) * 16);
            const int64_t i1 = MIN(N, ((n16 * (params->ith + 1)) / params->nth) * 16);
            const float * sp = (const float *) src->data;
            float       * dp = (float *)       sum_n->data;
            int64_t pos = i0;
            while (pos < i1) {
                const int64_t ts  = pos / B;
                const int64_t b0  = pos - ts * B;
                const int64_t len = MIN(B - b0, i1 - pos);
                const float * base = sp + ts * H * B + b0;
                float       * out  = dp + pos;
                int64_t j = 0;
#if defined(__AVX512F__)
                if (!params->use_ref) {
                    const __m512 vzero = _mm512_setzero_ps();
                    for (; j + 16 <= len; j += 16) {
                        __m512 acc = _mm512_max_ps(_mm512_loadu_ps(base + j), vzero);
                        for (int64_t h = 1; h < H; ++h) {
                            acc = _mm512_add_ps(acc, _mm512_max_ps(_mm512_loadu_ps(base + h * B + j), vzero));
                        }
                        _mm512_storeu_ps(out + j, acc);
                    }
                }
#endif
                for (; j < len; ++j) {
                    float acc = base[j] > 0.0f ? base[j] : 0.0f;
                    for (int64_t h = 1; h < H; ++h) {
                        const float v = base[h * B + j];
                        acc += (v > 0.0f ? v : 0.0f);
                    }
                    out[j] = acc;
                }
                pos += len;
            }
            return 3;
        }
    }

    if (node->op == GGML_OP_RMS_NORM) {
        // Wave17B: Inkling-2-Mini control() RMS_NORM(cur) -> RMS_NORM(msg) -> CONCAT(dim=0) fusion
        // Eliminates 2 barriers/call (~192 barriers/tok on Inkling-2-Mini, GGML_CPU_INK2_FUSE=0 disables).
        static int ink2_fuse_cached_rms = -1;
        if (ink2_fuse_cached_rms < 0) {
            const char * env = getenv("GGML_CPU_INK2_FUSE");
            ink2_fuse_cached_rms = (!env || atoi(env) != 0) ? 1 : 0;
        }
        if (ink2_fuse_cached_rms && !cplan->use_ref && node_n + 2 < cgraph->n_nodes) {
            struct ggml_tensor * rms1 = cgraph->nodes[node_n + 1];
            struct ggml_tensor * cat  = cgraph->nodes[node_n + 2];
            int32_t cat_dim = -1;
            if (cat->op == GGML_OP_CONCAT) {
                memcpy(&cat_dim, cat->op_params, sizeof(int32_t));
            }
            if (rms1->op == GGML_OP_RMS_NORM && cat->op == GGML_OP_CONCAT && cat_dim == 0 &&
                cat->src[0] == node && cat->src[1] == rms1 &&
                ggml_node_get_use_count(cgraph, node_n)     == 1 &&
                ggml_node_get_use_count(cgraph, node_n + 1) == 1 &&
                (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                (rms1->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                node->src[0] && rms1->src[0] &&
                node->src[0]->type == GGML_TYPE_F32 && rms1->src[0]->type == GGML_TYPE_F32 &&
                cat->type == GGML_TYPE_F32 &&
                node->src[0]->nb[0] == sizeof(float) && rms1->src[0]->nb[0] == sizeof(float) &&
                cat->nb[0] == sizeof(float) &&
                node->ne[1] == rms1->ne[1] && node->ne[2] == rms1->ne[2] && node->ne[3] == rms1->ne[3] &&
                cat->ne[0] == node->ne[0] + rms1->ne[0] &&
                !ggml_cpu_mm_ranges_overlap(cat, node->src[0]) &&
                !ggml_cpu_mm_ranges_overlap(cat, rms1->src[0])) {
                ggml_compute_forward_rms_norm_concat2_fused(params, node, rms1, cat);
                return 2;
            }
        }

        // OPT-204 (default ON, GGML_CPU_GDN_GATED_RMSNORM_FUSE=0 disables): GDN build_norm_gated
        //   RMS_NORM(x) -> MUL(rms, w) -> [0..4 empty nodes] -> UNARY(SILU|SIGMOID, z) -> MUL(norm_w, gate_z)
        // in one row pass (3 barriers + 3 intermediate writes saved per GDN layer). Falls through when unmatched.
        if (ggml_cpu_gdn_gated_rmsnorm_fuse_enabled() && !cplan->use_ref && node_n + 3 < cgraph->n_nodes) {
            struct ggml_tensor * mul_w_node = NULL;
            struct ggml_tensor * gate_node  = NULL;
            struct ggml_tensor * mul_g_node = NULL;
            const int n_fused = ggml_cpu_match_gdn_gated_rmsnorm(cgraph, node_n, &mul_w_node, &gate_node, &mul_g_node);
            if (n_fused > 0) {
                const bool is_silu = ggml_get_unary_op(gate_node) == GGML_UNARY_OP_SILU;
                if (params->ith == 0 && ggml_cpu_gdn_gated_rmsnorm_verbose()) {
                    atomic_fetch_add(is_silu ? &ggml_cpu_gdn_gated_rmsnorm_n_silu : &ggml_cpu_gdn_gated_rmsnorm_n_sigmoid, 1);
                    atomic_fetch_add(&ggml_cpu_gdn_gated_rmsnorm_n_empty, n_fused - 3);
                }
                if (is_silu) {
                    ggml_compute_forward_rms_norm_mul_silu_mul_fused(params, node, mul_w_node, gate_node->src[0], mul_g_node);
                } else {
                    ggml_compute_forward_rms_norm_mul_sigmoid_mul_fused(params, node, mul_w_node, gate_node->src[0], mul_g_node);
                }
                return n_fused;
            }
        }

        // Wave15C: 4-op GDN build_norm_gated fusion:
        //   RMS_NORM(x) -> MUL(rms, w) -> [0..1 empty RESHAPE/VIEW] -> UNARY(SIGMOID, z) -> MUL(norm_w, sig_z)
        // Strictly O(1) via ggml_node_get_use_count; 100% bit-exact to RMS_NORM+MUL followed by SIGMOID+MUL.
        static int rms_gated_fuse_cached = -1;
        if (rms_gated_fuse_cached < 0) {
            const char * env = getenv("GGML_CPU_RMS_NORM_GATED_FUSE");
            rms_gated_fuse_cached = (!env || atoi(env) != 0) ? 1 : 0;
        }
        if (rms_gated_fuse_cached && !cplan->use_ref && node_n + 3 < cgraph->n_nodes) {
            struct ggml_tensor * mul_w_node = cgraph->nodes[node_n + 1];
            if (mul_w_node->op == GGML_OP_MUL &&
                (mul_w_node->src[0] == node || mul_w_node->src[1] == node) &&
                ggml_node_get_use_count(cgraph, node_n)     == 1 &&
                ggml_node_get_use_count(cgraph, node_n + 1) == 1 &&
                (node->flags       & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                (mul_w_node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                const int skip_empty = (node_n + 4 < cgraph->n_nodes &&
                                        ggml_op_is_empty(cgraph->nodes[node_n + 2]->op)) ? 1 : 0;
                if (node_n + 3 + skip_empty < cgraph->n_nodes) {
                    struct ggml_tensor * sig_node   = cgraph->nodes[node_n + 2 + skip_empty];
                    struct ggml_tensor * mul_g_node = cgraph->nodes[node_n + 3 + skip_empty];
                    const struct ggml_tensor * src0 = node->src[0];
                    const struct ggml_tensor * mul_w = (mul_w_node->src[0] == node)
                        ? mul_w_node->src[1] : mul_w_node->src[0];
                    if (sig_node->op == GGML_OP_UNARY &&
                        ggml_get_unary_op(sig_node) == GGML_UNARY_OP_SIGMOID &&
                        mul_g_node->op == GGML_OP_MUL &&
                        ((mul_g_node->src[0] == mul_w_node && mul_g_node->src[1] == sig_node) ||
                         (mul_g_node->src[0] == sig_node   && mul_g_node->src[1] == mul_w_node)) &&
                        ggml_node_get_use_count(cgraph, node_n + 2 + skip_empty) == 1 &&
                        (sig_node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        src0 && mul_w && sig_node->src[0] &&
                        src0->type == GGML_TYPE_F32 &&
                        mul_w->type == GGML_TYPE_F32 &&
                        sig_node->src[0]->type == GGML_TYPE_F32 &&
                        mul_g_node->type == GGML_TYPE_F32 &&
                        ggml_are_same_shape(src0, mul_w_node) &&
                        ggml_are_same_shape(src0, sig_node->src[0]) &&
                        ggml_are_same_shape(src0, mul_g_node) &&
                        mul_w->ne[0] == src0->ne[0] &&
                        src0->nb[0] == sizeof(float) &&
                        mul_w->nb[0] == sizeof(float) &&
                        sig_node->src[0]->nb[0] == sizeof(float) &&
                        mul_g_node->nb[0] == sizeof(float) &&
                        !ggml_cpu_mm_ranges_overlap(mul_g_node, mul_w) &&
                        (!ggml_cpu_mm_ranges_overlap(mul_g_node, src0) ||
                         (mul_g_node->data == src0->data && ggml_are_same_stride(mul_g_node, src0))) &&
                        (!ggml_cpu_mm_ranges_overlap(mul_g_node, sig_node->src[0]) ||
                         (mul_g_node->data == sig_node->src[0]->data && ggml_are_same_stride(mul_g_node, sig_node->src[0])))) {
                        ggml_compute_forward_rms_norm_mul_sigmoid_mul_fused(
                            params, node, mul_w_node, sig_node->src[0], mul_g_node);
                        return 3 + skip_empty;
                    }
                }
            }
        }

        // OPT-119 (GGML_CPU_RMS_ROPE_FUSE=1, default OFF): QK-norm RMS_NORM -> MUL(w) -> ROPE(NORMAL/NEOX) per head
        // in one dispatch (bit-exact; drops the barrier between the fused norm*w and ROPE, MUL never written).
        if (ggml_cpu_rms_rope_fuse_enabled() && node_n + 2 < cgraph->n_nodes) {
            const enum ggml_op ops3[] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
            struct ggml_tensor * mul  = cgraph->nodes[node_n + 1];
            struct ggml_tensor * rope = cgraph->nodes[node_n + 2];
            if (ggml_can_fuse(cgraph, node_n, ops3, 3) && rope->src[0] == mul) {
                const struct ggml_tensor * x  = node->src[0];
                const struct ggml_tensor * w  = (mul->src[0] == node) ? mul->src[1] : mul->src[0];
                const struct ggml_tensor * ps = rope->src[1];
                const struct ggml_tensor * ff = rope->src[2];
                const int32_t * rp = (const int32_t *) rope->op_params;
                const int n_dims = rp[1];
                const int mode   = rp[2];
                const int skip   = GGML_CPU_TFLAG_HC_SKIP | GGML_CPU_TFLAG_HC_ANCHOR;
                const bool x_ok  = !ggml_cpu_mm_ranges_overlap(rope, x) ||
                                   (rope->data == x->data && ggml_are_same_stride(rope, x));
                if (x && w && ps && w != node &&
                    ((mul->flags | rope->flags) & skip) == 0 &&
                    (mul->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && (rope->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                    !ggml_cpu_node_conv_skipped(mul) && !ggml_cpu_node_conv_skipped(rope) &&
                    x->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                    mul->type == GGML_TYPE_F32 && rope->type == GGML_TYPE_F32 && ps->type == GGML_TYPE_I32 &&
                    (ff == NULL || (ff->type == GGML_TYPE_F32 && ff->ne[0] >= n_dims/2 &&
                                    !ggml_cpu_mm_ranges_overlap(rope, ff))) &&
                    ggml_are_same_shape(x, node) && ggml_are_same_shape(x, mul) && ggml_are_same_shape(x, rope) &&
                    ggml_can_repeat(w, mul) && w->ne[0] == x->ne[0] &&
                    x->nb[0] == sizeof(float) && w->nb[0] == sizeof(float) && rope->nb[0] == sizeof(float) &&
                    x->ne[0] <= 512 && (x->ne[0] % 2) == 0 && ps->ne[0] >= x->ne[2] &&
                    (mode == GGML_ROPE_TYPE_NORMAL || mode == GGML_ROPE_TYPE_NEOX) &&
                    n_dims > 0 && n_dims <= x->ne[0] && (n_dims % 2) == 0 &&
                    x_ok && !ggml_cpu_mm_ranges_overlap(rope, w) && !ggml_cpu_mm_ranges_overlap(rope, ps) &&
                    // Terra P2: intermediates must be fresh non-view buffers disjoint from every fused input
                    // (e.g. rms_norm_inplace(x) -> mul(rms, x) must stay unfused: unfused RMS overwrites x first).
                    node->view_src == NULL && mul->view_src == NULL &&
                    !ggml_cpu_mm_ranges_overlap(node, x) && !ggml_cpu_mm_ranges_overlap(node, w) &&
                    !ggml_cpu_mm_ranges_overlap(node, ps) && !ggml_cpu_mm_ranges_overlap(mul, x) &&
                    !ggml_cpu_mm_ranges_overlap(mul, w) && !ggml_cpu_mm_ranges_overlap(mul, ps) &&
                    (ff == NULL || (!ggml_cpu_mm_ranges_overlap(node, ff) && !ggml_cpu_mm_ranges_overlap(mul, ff)))) {
                    ggml_compute_forward_rms_norm_mul_rope_fused(params, node, mul, rope);
                    return 2;
                }
            }
        }

        // RMS_NORM + MUL fusion
        const enum ggml_op fuse_ops[] = { GGML_OP_RMS_NORM, GGML_OP_MUL };
        if (ggml_can_fuse(cgraph, node_n, fuse_ops, 2)) {
            struct ggml_tensor * mul_node = cgraph->nodes[node_n + 1];
            const struct ggml_tensor * mul_w = (mul_node->src[0] == node)
                ? mul_node->src[1] : mul_node->src[0];
            if (node->src[0]->type  == GGML_TYPE_F32 &&
                mul_node->type      == GGML_TYPE_F32 &&
                mul_w->type         == GGML_TYPE_F32 &&
                mul_w->ne[0]        == node->ne[0]   &&
                mul_w->nb[0]        == sizeof(float)) {

                ggml_compute_forward_rms_norm_mul_fused(params, node, mul_node);
                return 1;
            }
        }
    }

    // OPT-29: residual ADD -> RMS_NORM -> [MUL(gamma)] (GGML_CPU_ADD_RMS_NORM_FUSE=1, default OFF; bit-exact add & mul).
    if (node->op == GGML_OP_ADD && ggml_cpu_add_rms_norm_fuse_enabled()) {
        const int m = ggml_cpu_add_rms_norm_match(cgraph, node_n);
        if (m > 0) {
            ggml_compute_forward_add_rms_norm_mul_fused(params, node, cgraph->nodes[node_n + 1],
                                                        m == 3 ? cgraph->nodes[node_n + 2] : NULL);
            return m - 1;
        }
    }

    // Wave 19A: Pure-CPU Q38FN GDN gate 3-op AVX-512 fusion:
    //   ADD(alpha, ssm_dt) -> SOFTPLUS -> MUL(ssm_a)
    if (node->op == GGML_OP_ADD && !cplan->use_ref && node_n + 2 < cgraph->n_nodes) {
        static int gdn_gate_fuse_cached = -1;
        if (gdn_gate_fuse_cached < 0) {
            const char * env = getenv("GGML_CPU_GDN_GATE_FUSE");
            gdn_gate_fuse_cached = (!env || atoi(env) != 0) ? 1 : 0;
        }
        if (gdn_gate_fuse_cached) {
            struct ggml_tensor * sp  = cgraph->nodes[node_n + 1];
            struct ggml_tensor * mul = cgraph->nodes[node_n + 2];
            if (sp->op == GGML_OP_UNARY && ggml_get_unary_op(sp) == GGML_UNARY_OP_SOFTPLUS &&
                sp->src[0] == node &&
                mul->op == GGML_OP_MUL &&
                ((mul->src[0] == sp && mul->src[1] != sp) ||
                 (mul->src[1] == sp && mul->src[0] != sp)) &&
                ggml_node_get_use_count(cgraph, node_n)     == 1 &&
                ggml_node_get_use_count(cgraph, node_n + 1) == 1 &&
                ((node->flags | sp->flags) & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                const struct ggml_tensor * a = node->src[0];
                const struct ggml_tensor * b = node->src[1];
                const struct ggml_tensor * w = (mul->src[0] == sp) ? mul->src[1] : mul->src[0];
                if (a && b && w &&
                    a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 &&
                    w->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(a) && ggml_is_contiguous(b) &&
                    ggml_is_contiguous(w) && ggml_is_contiguous(mul) &&
                    ggml_are_same_shape(a, mul) &&
                    b->ne[0] == a->ne[0] &&
                    ((b->ne[1] == 1 && b->ne[2] == 1 && b->ne[3] == 1) || ggml_are_same_shape(a, b)) &&
                    w->ne[0] == a->ne[0] &&
                    ((w->ne[1] == 1 && w->ne[2] == 1 && w->ne[3] == 1) || ggml_are_same_shape(a, w)) &&
                    !ggml_cpu_mm_ranges_overlap(mul, b) &&
                    !ggml_cpu_mm_ranges_overlap(mul, w) &&
                    (mul->data == a->data || !ggml_cpu_mm_ranges_overlap(mul, a))) {
                    ggml_compute_forward_gdn_gate_fused(params, a, b, w, mul);
                    return 2;
                }
            }
        }
    }

    // Wave 19B: Pure-CPU DS41 29-node candidate-mask block-8 max-pool fusion:
    //   CONT(VIEW_0(s)) + 7x {[VIEW_j], CONT(VIEW_j(s)), SUB(CONT_j, prev), RELU(SUB_j), ADD(prev, RELU_j)}
    if (node->op == GGML_OP_CONT && !cplan->use_ref && node_n + 28 < cgraph->n_nodes) {
        static int blk8_maxpool_fuse_cached = -1;
        if (blk8_maxpool_fuse_cached < 0) {
            const char * env = getenv("GGML_CPU_BLOCK8_MAXPOOL_FUSE");
            blk8_maxpool_fuse_cached = (!env || atoi(env) != 0) ? 1 : 0;
        }
        const struct ggml_tensor * v0 = node->src[0];
        if (blk8_maxpool_fuse_cached &&
            v0 && v0->op == GGML_OP_VIEW && v0->view_src && v0->view_offs == 0 &&
            v0->view_src->type == GGML_TYPE_F32 && ggml_is_contiguous(v0->view_src) &&
            v0->view_src->ne[0] == 8 &&
            v0->ne[0] == 1 && v0->ne[1] == v0->view_src->ne[1] &&
            v0->ne[2] == v0->view_src->ne[2] && v0->ne[3] == v0->view_src->ne[3] &&
            v0->nb[1] == v0->view_src->nb[1] && v0->nb[2] == v0->view_src->nb[2] &&
            v0->nb[3] == v0->view_src->nb[3] &&
            ggml_node_get_use_count(cgraph, node_n) == 2 &&
            (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
            const struct ggml_tensor * s = v0->view_src;
            struct ggml_tensor * prev = node;
            int cur = node_n + 1;
            bool ok = true;
            for (int j = 1; j <= 7 && ok; ++j) {
                if (cur < cgraph->n_nodes && cgraph->nodes[cur]->op == GGML_OP_VIEW) {
                    if ((cgraph->nodes[cur]->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                        ok = false;
                        break;
                    }
                    ++cur;
                }
                if (cur + 3 >= cgraph->n_nodes) {
                    ok = false;
                    break;
                }
                struct ggml_tensor * cj   = cgraph->nodes[cur + 0];
                struct ggml_tensor * subj = cgraph->nodes[cur + 1];
                struct ggml_tensor * relj = cgraph->nodes[cur + 2];
                struct ggml_tensor * addj = cgraph->nodes[cur + 3];
                const struct ggml_tensor * vj = (cj->op == GGML_OP_CONT) ? cj->src[0] : NULL;
                if (!vj || vj->op != GGML_OP_VIEW || vj->view_src != s ||
                    vj->view_offs != (size_t) j * sizeof(float) ||
                    vj->ne[0] != 1 || vj->ne[1] != s->ne[1] || vj->ne[2] != s->ne[2] || vj->ne[3] != s->ne[3] ||
                    vj->nb[1] != s->nb[1] || vj->nb[2] != s->nb[2] || vj->nb[3] != s->nb[3] ||
                    subj->op != GGML_OP_SUB || subj->src[0] != cj || subj->src[1] != prev ||
                    relj->op != GGML_OP_UNARY || ggml_get_unary_op(relj) != GGML_UNARY_OP_RELU || relj->src[0] != subj ||
                    addj->op != GGML_OP_ADD ||
                    !((addj->src[0] == prev && addj->src[1] == relj) ||
                      (addj->src[0] == relj && addj->src[1] == prev)) ||
                    ggml_node_get_use_count(cgraph, cur + 0) != 1 ||
                    ggml_node_get_use_count(cgraph, cur + 1) != 1 ||
                    ggml_node_get_use_count(cgraph, cur + 2) != 1 ||
                    ((cj->flags | subj->flags | relj->flags) & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                    ok = false;
                    break;
                }
                if (j < 7 && (ggml_node_get_use_count(cgraph, cur + 3) != 2 ||
                              (addj->flags & GGML_TENSOR_FLAG_OUTPUT) != 0)) {
                    ok = false;
                    break;
                }
                prev = addj;
                cur += 4;
            }
            if (ok && prev->type == GGML_TYPE_F32 && ggml_is_contiguous(prev) &&
                !ggml_cpu_mm_ranges_overlap(prev, s)) {
                ggml_compute_forward_block8_maxpool_fused(params, s, prev);
                return (cur - 1) - node_n;
            }
        }
    }

    // Wave 20B (GGML_CPU_GDN_CONV_SCATTER_FUSE, default ON, =0 disables):
    //   1..16 consecutive { CONT(VIEW_3D(conv_input, state_cols, ch, n_seqs, offs_s)), [VIEW dst], CPY(cont, dst) }
    if (node->op == GGML_OP_CONT && !cplan->use_ref && node_n + 1 < cgraph->n_nodes) {
        static int gdn_conv_scatter_cached = -1;
        if (gdn_conv_scatter_cached < 0) {
            const char * env = getenv("GGML_CPU_GDN_CONV_SCATTER_FUSE");
            gdn_conv_scatter_cached = (!env || atoi(env) != 0) ? 1 : 0;
        }
        const struct ggml_tensor * v0 = node->src[0];
        if (gdn_conv_scatter_cached &&
            v0 && v0->op == GGML_OP_VIEW && v0->view_src &&
            v0->view_src->type == GGML_TYPE_F32 && ggml_is_contiguous(v0->view_src) &&
            v0->ne[3] == 1 && v0->view_src->ne[3] == 1 &&
            v0->ne[0] >= 1 && v0->ne[0] <= 8 &&
            v0->ne[1] == v0->view_src->ne[1] && v0->ne[2] == v0->view_src->ne[2] &&
            v0->nb[0] == sizeof(float) &&
            v0->nb[1] == v0->view_src->nb[1] && v0->nb[2] == v0->view_src->nb[2]) {
            const struct ggml_tensor * ci = v0->view_src;
            const int64_t state_cols = v0->ne[0];
            const int64_t channels   = ci->ne[1];
            const int64_t n_seqs     = ci->ne[2];
            size_t src_offs[16];
            struct ggml_tensor * dsts[16];
            int n_slots = 0;
            int cur = node_n;
            int last_cpy = -1;
            while (n_slots < 16 && cur < cgraph->n_nodes) {
                int p = cur;
                if (n_slots > 0 && p < cgraph->n_nodes && cgraph->nodes[p]->op == GGML_OP_VIEW &&
                    (cgraph->nodes[p]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                    p++;
                }
                if (p >= cgraph->n_nodes) {
                    break;
                }
                struct ggml_tensor * cont_n = cgraph->nodes[p];
                if (cont_n->op != GGML_OP_CONT || (cont_n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                    ggml_node_get_use_count(cgraph, p) != 1) {
                    break;
                }
                const struct ggml_tensor * tv = cont_n->src[0];
                if (!tv || tv->op != GGML_OP_VIEW || tv->view_src != ci ||
                    tv->ne[0] != state_cols || tv->ne[1] != channels || tv->ne[2] != n_seqs || tv->ne[3] != 1 ||
                    tv->nb[0] != sizeof(float) || tv->nb[1] != ci->nb[1] || tv->nb[2] != ci->nb[2] ||
                    tv->view_offs + (size_t) state_cols * sizeof(float) > ci->nb[1]) {
                    break;
                }
                int q = p + 1;
                if (q < cgraph->n_nodes && cgraph->nodes[q]->op == GGML_OP_VIEW &&
                    (cgraph->nodes[q]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                    q++;
                }
                if (q >= cgraph->n_nodes) {
                    break;
                }
                struct ggml_tensor * cpy_n = cgraph->nodes[q];
                if (cpy_n->op != GGML_OP_CPY || cpy_n->src[0] != cont_n || cpy_n->src[1] == NULL ||
                    (cpy_n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                    ggml_node_get_use_count(cgraph, q) != 0) {
                    break;
                }
                struct ggml_tensor * dst_n = cpy_n->src[1];
                if (dst_n->type != GGML_TYPE_F32 || dst_n->nb[0] != sizeof(float) ||
                    dst_n->ne[0] != state_cols * channels || dst_n->ne[1] != n_seqs ||
                    dst_n->ne[2] != 1 || dst_n->ne[3] != 1 || dst_n->data == NULL ||
                    ggml_cpu_mm_ranges_overlap(dst_n, ci)) {
                    break;
                }
                bool dup_dst = false;
                for (int k = 0; k < n_slots; ++k) {
                    if (ggml_cpu_mm_ranges_overlap(dst_n, dsts[k])) {
                        dup_dst = true;
                        break;
                    }
                }
                if (dup_dst) {
                    break;
                }
                src_offs[n_slots] = tv->view_offs;
                dsts[n_slots]     = dst_n;
                n_slots++;
                last_cpy = q;
                cur = q + 1;
            }
            if (n_slots >= 1 && last_cpy > node_n) {
                ggml_compute_forward_gdn_conv_scatter_fused(params, ci, state_cols, src_offs, dsts, n_slots);
                return last_cpy - node_n;
            }
        }
    }

    // Wave 20D (GGML_CPU_QSA_IDXK_POOL_FUSE, default ON, =0 disables):
    //   CONT(VIEW_0(members)) + (r-1)x { [VIEW_k], CONT(VIEW_k(members)), ADD(prev, cont_k) } + SCALE(1/r)
    if (node->op == GGML_OP_CONT && !cplan->use_ref && node_n + 4 < cgraph->n_nodes) {
        static int qsa_idxk_pool_cached = -1;
        if (qsa_idxk_pool_cached < 0) {
            const char * env = getenv("GGML_CPU_QSA_IDXK_POOL_FUSE");
            qsa_idxk_pool_cached = (!env || atoi(env) != 0) ? 1 : 0;
        }
        const struct ggml_tensor * v0 = node->src[0];
        if (qsa_idxk_pool_cached &&
            v0 && v0->op == GGML_OP_VIEW && v0->view_src && v0->view_offs == 0 &&
            v0->view_src->type == GGML_TYPE_F32 && ggml_is_contiguous(v0->view_src) &&
            v0->view_src->ne[1] >= 2 && v0->view_src->ne[1] <= 8 &&
            v0->ne[0] == v0->view_src->ne[0] && v0->ne[1] == v0->view_src->ne[2] &&
            v0->ne[2] == v0->view_src->ne[3] && v0->ne[3] == 1 &&
            v0->nb[0] == sizeof(float) &&
            v0->nb[1] == v0->view_src->nb[2] && v0->nb[2] == v0->view_src->nb[3] &&
            ggml_node_get_use_count(cgraph, node_n) == 1 &&
            (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
            const struct ggml_tensor * mem = v0->view_src;
            const int r = (int) mem->ne[1];
            struct ggml_tensor * prev = node;
            int cur = node_n + 1;
            bool ok = true;
            for (int k = 1; k < r && ok; ++k) {
                if (cur < cgraph->n_nodes && cgraph->nodes[cur]->op == GGML_OP_VIEW) {
                    if ((cgraph->nodes[cur]->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                        ok = false;
                        break;
                    }
                    cur++;
                }
                if (cur + 1 >= cgraph->n_nodes) {
                    ok = false;
                    break;
                }
                struct ggml_tensor * ck   = cgraph->nodes[cur + 0];
                struct ggml_tensor * addk = cgraph->nodes[cur + 1];
                const struct ggml_tensor * vk = (ck->op == GGML_OP_CONT) ? ck->src[0] : NULL;
                if (!vk || vk->op != GGML_OP_VIEW || vk->view_src != mem ||
                    vk->view_offs != (size_t) k * mem->nb[1] ||
                    vk->ne[0] != mem->ne[0] || vk->ne[1] != mem->ne[2] || vk->ne[2] != mem->ne[3] || vk->ne[3] != 1 ||
                    vk->nb[1] != mem->nb[2] || vk->nb[2] != mem->nb[3] ||
                    addk->op != GGML_OP_ADD ||
                    !((addk->src[0] == prev && addk->src[1] == ck) ||
                      (addk->src[0] == ck   && addk->src[1] == prev)) ||
                    ggml_node_get_use_count(cgraph, cur + 0) != 1 ||
                    ggml_node_get_use_count(cgraph, cur + 1) != 1 ||
                    ((ck->flags | addk->flags) & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                    ok = false;
                    break;
                }
                prev = addk;
                cur += 2;
            }
            if (ok && cur < cgraph->n_nodes && cgraph->nodes[cur]->op == GGML_OP_SCALE &&
                cgraph->nodes[cur]->src[0] == prev) {
                struct ggml_tensor * sc = cgraph->nodes[cur];
                float scale_s = 0.0f, scale_b = 0.0f;
                memcpy(&scale_s, (const char *) sc->op_params + 0, sizeof(float));
                memcpy(&scale_b, (const char *) sc->op_params + sizeof(float), sizeof(float));
                if (scale_b == 0.0f && sc->type == GGML_TYPE_F32 && ggml_is_contiguous(sc) &&
                    sc->ne[0] == mem->ne[0] && sc->ne[1] == mem->ne[2] && sc->ne[2] == mem->ne[3] &&
                    !ggml_cpu_mm_ranges_overlap(sc, mem)) {
                    ggml_compute_forward_qsa_idxk_pool_fused(params, mem, sc, r, scale_s);
                    return cur - node_n;
                }
            }
        }
    }

    // Wave 20C (GGML_CPU_SHEXP_GATE_ADD_FUSE, default ON, =0 disables):
    //   SIGMOID(z [1, T, ...]) -> MUL(a [D, T, ...], sig) -> ADD(b [D, T, ...], mul)
    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID &&
        !cplan->use_ref && node_n + 2 < cgraph->n_nodes) {
        static int shexp_gate_add_cached = -1;
        if (shexp_gate_add_cached < 0) {
            const char * env = getenv("GGML_CPU_SHEXP_GATE_ADD_FUSE");
            shexp_gate_add_cached = (!env || atoi(env) != 0) ? 1 : 0;
        }
        if (shexp_gate_add_cached) {
            struct ggml_tensor * mul_n = cgraph->nodes[node_n + 1];
            struct ggml_tensor * add_n = cgraph->nodes[node_n + 2];
            if (mul_n->op == GGML_OP_MUL &&
                ((mul_n->src[0] == node && mul_n->src[1] != node) ||
                 (mul_n->src[1] == node && mul_n->src[0] != node)) &&
                add_n->op == GGML_OP_ADD &&
                ((add_n->src[0] == mul_n && add_n->src[1] != mul_n) ||
                 (add_n->src[1] == mul_n && add_n->src[0] != mul_n)) &&
                ggml_node_get_use_count(cgraph, node_n)     == 1 &&
                ggml_node_get_use_count(cgraph, node_n + 1) == 1 &&
                ((node->flags | mul_n->flags) & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                const struct ggml_tensor * z = node->src[0];
                const struct ggml_tensor * a = (mul_n->src[0] == node) ? mul_n->src[1] : mul_n->src[0];
                const struct ggml_tensor * b = (add_n->src[0] == mul_n) ? add_n->src[1] : add_n->src[0];
                if (z && a && b &&
                    z->type == GGML_TYPE_F32 && a->type == GGML_TYPE_F32 &&
                    b->type == GGML_TYPE_F32 && add_n->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(z) && ggml_is_contiguous(a) &&
                    ggml_is_contiguous(b) && ggml_is_contiguous(add_n) &&
                    z->ne[0] == 1 && z->ne[1] == a->ne[1] && z->ne[2] == a->ne[2] && z->ne[3] == a->ne[3] &&
                    ggml_are_same_shape(a, b) && ggml_are_same_shape(a, add_n) &&
                    !ggml_cpu_mm_ranges_overlap(add_n, z) &&
                    (add_n->data == a->data || !ggml_cpu_mm_ranges_overlap(add_n, a)) &&
                    (add_n->data == b->data || !ggml_cpu_mm_ranges_overlap(add_n, b))) {
                    ggml_compute_forward_shexp_gate_add_fused(params, z, a, b, add_n);
                    return 2;
                }
            }
        }
    }

    // nth == 1: no barrier to save and the per-head from_float split is slower -> keep the unfused pair
    if (node->op == GGML_OP_ROPE && !cplan->use_ref && params->nth > 1 && ggml_cpu_rope_set_rows_fuse_enabled()) {
        const int n = ggml_cpu_try_fuse_rope_set_rows(cgraph, node_n, params);
        if (n > 0) {
            return n;
        }
    }

    // Wave 21B (GGML_CPU_DS41_ROPE_CONCAT_FUSE, default ON, =0 disables):
    //   ROPE[_BACK](pe) -> [empty views] -> CONCAT(nope, rope, dim=0)
    if ((node->op == GGML_OP_ROPE || node->op == GGML_OP_ROPE_BACK) && !cplan->use_ref) {
        static int ds41_rope_concat_cached = -1;
        if (ds41_rope_concat_cached < 0) {
            const char * env = getenv("GGML_CPU_DS41_ROPE_CONCAT_FUSE");
            ds41_rope_concat_cached = (!env || atoi(env) != 0) ? 1 : 0;
        }
        if (ds41_rope_concat_cached &&
            ggml_node_get_use_count(cgraph, node_n) == 1 &&
            (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            node->src[0] && node->src[1] &&
            node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_I32 &&
            node->type == GGML_TYPE_F32 &&
            node->src[0]->nb[0] == sizeof(float) && node->ne[0] <= 512) {
            const int r_mode = ((const int32_t *) node->op_params)[2];
            const int r_dims = ((const int32_t *) node->op_params)[1];
            if ((r_mode == GGML_ROPE_TYPE_NORMAL || r_mode == GGML_ROPE_TYPE_NEOX) &&
                r_dims > 0 && r_dims <= node->ne[0] && (r_dims & 1) == 0) {
                int c_idx = node_n + 1;
                while (c_idx < cgraph->n_nodes && ggml_op_is_empty(cgraph->nodes[c_idx]->op)) {
                    if ((cgraph->nodes[c_idx]->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                        c_idx = cgraph->n_nodes;
                        break;
                    }
                    c_idx++;
                }
                if (c_idx < cgraph->n_nodes && cgraph->nodes[c_idx]->op == GGML_OP_CONCAT) {
                    struct ggml_tensor * cat = cgraph->nodes[c_idx];
                    int32_t cat_dim = -1;
                    memcpy(&cat_dim, cat->op_params, sizeof(int32_t));
                    const struct ggml_tensor * nope = cat->src[0];
                    if (cat_dim == 0 && cat->src[1] == node && nope != NULL &&
                        nope->type == GGML_TYPE_F32 && cat->type == GGML_TYPE_F32 &&
                        nope->nb[0] == sizeof(float) && cat->nb[0] == sizeof(float) &&
                        nope->ne[1] == node->ne[1] && nope->ne[2] == node->ne[2] && nope->ne[3] == node->ne[3] &&
                        cat->ne[0] == nope->ne[0] + node->ne[0] &&
                        cat->ne[1] == node->ne[1] && cat->ne[2] == node->ne[2] && cat->ne[3] == node->ne[3] &&
                        !ggml_cpu_mm_ranges_overlap(cat, nope) &&
                        !ggml_cpu_mm_ranges_overlap(cat, node->src[0])) {
                        const int s_idx = ggml_cpu_ds41_mla_store_match(cgraph, node, nope, c_idx);
                        if (s_idx > 0) {
                            struct ggml_tensor * sr = cgraph->nodes[s_idx];
                            ggml_compute_forward_rope_concat_set_rows_fused(
                                params, node, nope, cat, sr, sr->src[1], node->op == GGML_OP_ROPE ? 1 : 0);
                            return s_idx - node_n;
                        }
                        ggml_compute_forward_rope_concat_fused(
                            params, node, nope, cat, node->op == GGML_OP_ROPE ? 1 : 0);
                        return c_idx - node_n;
                    }
                }
            }
        }
    }

    // OPT-251: ARGSORT -> VIEW(K) -> MOE_TOPK_NORM SOFTMAX router -> one fused pass.
    if (node->op == GGML_OP_ARGSORT && !params->use_ref && ggml_cpu_moe_smx_topk_enabled() &&
        ggml_cpu_moe_smx_topk_match(cgraph, node_n)) {
        ggml_compute_forward_moe_softmax_topk_fused(params, node, cgraph->nodes[node_n + 1], cgraph->nodes[node_n + 2]);
        if (params->ith == 0) {
            atomic_fetch_add_explicit(&ggml_cpu_moe_smx_topk_hits, 1, memory_order_relaxed);
        }
        return 2;
    }

    // OPT-162: SIGMOID(+bias) MoE router chain -> one fused pass (see ggml_cpu_moe_sig_route_match).
    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID &&
        !params->use_ref && ggml_cpu_moe_sig_route_enabled()) {
        struct ggml_cpu_moe_sig_route_m m;
        if (ggml_cpu_moe_sig_route_match(cgraph, node_n, &m)) {
            ggml_compute_forward_moe_sigmoid_route_fused(params, m.logits, m.bias, m.ids, m.out,
                m.norm_mode, m.cmin, m.cmax, m.eps, m.w_scale);
            if (params->ith == 0) {
                atomic_fetch_add_explicit(&ggml_cpu_moe_sig_route_hits, 1, memory_order_relaxed);
            }
            return m.last - node_n;
        }
    }

    // Wave 21A (GGML_CPU_DS41_MOE_ROUTE_FUSE, default ON, =0 disables):
    //   SOFTPLUS(logits) -> SQRT -> [RESHAPE] -> [ADD(bias)] -> ARGSORT(DESC) -> VIEW(K) -> GET_ROWS ->
    //   [RESHAPE] -> SUM_ROWS -> CLAMP/SCALE -> DIV -> [RESHAPE] -> [SCALE(w_scale)]
    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SOFTPLUS &&
        !cplan->use_ref && node_n + 8 < cgraph->n_nodes) {
        static int ds41_moe_route_cached = -1;
        if (ds41_moe_route_cached < 0) {
            const char * env = getenv("GGML_CPU_DS41_MOE_ROUTE_FUSE");
            ds41_moe_route_cached = (!env || atoi(env) != 0) ? 1 : 0;
        }
        if (ds41_moe_route_cached &&
            node->src[0] && node->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(node->src[0]) &&
            node->src[0]->ne[0] >= 2 && node->src[0]->ne[0] <= 1024 &&
            ggml_node_get_use_count(cgraph, node_n) == 1 &&
            (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
            const struct ggml_tensor * logits = node->src[0];
            int cur = node_n + 1;
            struct ggml_tensor * sq_n = (cur < cgraph->n_nodes) ? cgraph->nodes[cur] : NULL;
            if (sq_n && sq_n->op == GGML_OP_SQRT && sq_n->src[0] == node &&
                (sq_n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                const int sq_use = ggml_node_get_use_count(cgraph, cur);
                cur++;
                struct ggml_tensor * probs_3d = NULL;
                if (cur < cgraph->n_nodes && cgraph->nodes[cur]->op == GGML_OP_RESHAPE &&
                    cgraph->nodes[cur]->src[0] == sq_n &&
                    ggml_node_get_use_count(cgraph, cur) == 1 &&
                    (cgraph->nodes[cur]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                    probs_3d = cgraph->nodes[cur];
                    cur++;
                }
                const struct ggml_tensor * bias = NULL;
                struct ggml_tensor * sel_n = sq_n;
                if (cur < cgraph->n_nodes && cgraph->nodes[cur]->op == GGML_OP_ADD &&
                    (cgraph->nodes[cur]->src[0] == sq_n || cgraph->nodes[cur]->src[1] == sq_n) &&
                    ggml_node_get_use_count(cgraph, cur) == 1 &&
                    (cgraph->nodes[cur]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                    struct ggml_tensor * add_n = cgraph->nodes[cur];
                    bias = (add_n->src[0] == sq_n) ? add_n->src[1] : add_n->src[0];
                    sel_n = add_n;
                    cur++;
                }
                if (!probs_3d && cur < cgraph->n_nodes && cgraph->nodes[cur]->op == GGML_OP_RESHAPE &&
                    cgraph->nodes[cur]->src[0] == sq_n &&
                    ggml_node_get_use_count(cgraph, cur) == 1 &&
                    (cgraph->nodes[cur]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                    probs_3d = cgraph->nodes[cur];
                    cur++;
                }
                const bool bias_ok = (!bias) ||
                    (bias->type == GGML_TYPE_F32 && ggml_is_contiguous(bias) &&
                     bias->ne[0] == logits->ne[0] && bias->ne[1] == 1 && bias->ne[2] == 1 && bias->ne[3] == 1);
                const int expect_sq_use = (bias ? 1 : 0) + 1;
                if (bias_ok && sq_use == expect_sq_use && cur + 5 < cgraph->n_nodes) {
                    struct ggml_tensor * sort_n = cgraph->nodes[cur];
                    int32_t sort_ord = -1;
                    if (sort_n->op == GGML_OP_ARGSORT) {
                        memcpy(&sort_ord, sort_n->op_params, sizeof(int32_t));
                    }
                    if (sort_n->op == GGML_OP_ARGSORT && sort_n->src[0] == sel_n &&
                        sort_ord == GGML_SORT_ORDER_DESC &&
                        ggml_node_get_use_count(cgraph, cur) == 1 &&
                        (sort_n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                        cur++;
                        struct ggml_tensor * ids_n = (cur < cgraph->n_nodes) ? cgraph->nodes[cur] : NULL;
                        if (ids_n && ids_n->op == GGML_OP_VIEW && ids_n->view_src == sort_n &&
                            ids_n->view_offs == 0 && ids_n->type == GGML_TYPE_I32 &&
                            ids_n->ne[0] >= 1 && ids_n->ne[0] <= 32 && ids_n->ne[0] <= logits->ne[0] &&
                            ids_n->ne[1] == logits->ne[1] && ids_n->ne[2] == logits->ne[2] && ids_n->ne[3] == logits->ne[3]) {
                            cur++;
                            if (!probs_3d && cur < cgraph->n_nodes && cgraph->nodes[cur]->op == GGML_OP_RESHAPE &&
                                cgraph->nodes[cur]->src[0] == sq_n &&
                                ggml_node_get_use_count(cgraph, cur) == 1 &&
                                (cgraph->nodes[cur]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                                probs_3d = cgraph->nodes[cur];
                                cur++;
                            }
                            struct ggml_tensor * gr_n = (cur < cgraph->n_nodes) ? cgraph->nodes[cur] : NULL;
                            if (gr_n && gr_n->op == GGML_OP_GET_ROWS &&
                                gr_n->src[0] == (probs_3d ? probs_3d : sq_n) && gr_n->src[1] == ids_n &&
                                ggml_node_get_use_count(cgraph, cur) == 1 &&
                                (gr_n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                                cur++;
                                struct ggml_tensor * w1 = gr_n;
                                if (cur < cgraph->n_nodes && cgraph->nodes[cur]->op == GGML_OP_RESHAPE &&
                                    cgraph->nodes[cur]->src[0] == gr_n &&
                                    ggml_node_get_use_count(cgraph, cur) == 2 &&
                                    (cgraph->nodes[cur]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                                    w1 = cgraph->nodes[cur];
                                    cur++;
                                }
                                if (cur + 2 < cgraph->n_nodes &&
                                    cgraph->nodes[cur]->op == GGML_OP_SUM_ROWS && cgraph->nodes[cur]->src[0] == w1 &&
                                    ggml_node_get_use_count(cgraph, cur) == 1 &&
                                    (cgraph->nodes[cur]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                                    struct ggml_tensor * sum_n = cgraph->nodes[cur];
                                    cur++;
                                    struct ggml_tensor * cl_n = cgraph->nodes[cur];
                                    int clamp_mode = 0;
                                    float cmin = 0.0f, cmax = 0.0f, eps_sc = 0.0f;
                                    if (cl_n->op == GGML_OP_CLAMP && cl_n->src[0] == sum_n &&
                                        ggml_node_get_use_count(cgraph, cur) == 1 &&
                                        (cl_n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                                        clamp_mode = 1;
                                        memcpy(&cmin, (const char *) cl_n->op_params + 0, sizeof(float));
                                        memcpy(&cmax, (const char *) cl_n->op_params + sizeof(float), sizeof(float));
                                        cur++;
                                    } else if (cl_n->op == GGML_OP_SCALE && cl_n->src[0] == sum_n &&
                                               ggml_node_get_use_count(cgraph, cur) == 1 &&
                                               (cl_n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                                        float s0 = 0.0f, b0 = 0.0f;
                                        memcpy(&s0, (const char *) cl_n->op_params + 0, sizeof(float));
                                        memcpy(&b0, (const char *) cl_n->op_params + sizeof(float), sizeof(float));
                                        if (s0 == 1.0f) {
                                            clamp_mode = 2;
                                            eps_sc = b0;
                                            cur++;
                                        }
                                    }
                                    struct ggml_tensor * denom_n = (clamp_mode > 0) ? cl_n : sum_n;
                                    if (cur < cgraph->n_nodes &&
                                        cgraph->nodes[cur]->op == GGML_OP_DIV &&
                                        cgraph->nodes[cur]->src[0] == w1 && cgraph->nodes[cur]->src[1] == denom_n) {
                                        struct ggml_tensor * div_n = cgraph->nodes[cur];
                                        struct ggml_tensor * out_n = div_n;
                                        float w_scale = 1.0f;
                                        int last_idx = cur;
                                        if (cur + 1 < cgraph->n_nodes &&
                                            cgraph->nodes[cur + 1]->op == GGML_OP_RESHAPE &&
                                            cgraph->nodes[cur + 1]->src[0] == div_n &&
                                            ggml_node_get_use_count(cgraph, cur) == 1 &&
                                            (div_n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                                            out_n = cgraph->nodes[cur + 1];
                                            last_idx = cur + 1;
                                            if (last_idx + 1 < cgraph->n_nodes &&
                                                cgraph->nodes[last_idx + 1]->op == GGML_OP_SCALE &&
                                                cgraph->nodes[last_idx + 1]->src[0] == out_n &&
                                                ggml_node_get_use_count(cgraph, last_idx) == 1 &&
                                                (out_n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                                                float s1 = 1.0f, b1 = 0.0f;
                                                memcpy(&s1, (const char *) cgraph->nodes[last_idx + 1]->op_params + 0, sizeof(float));
                                                memcpy(&b1, (const char *) cgraph->nodes[last_idx + 1]->op_params + sizeof(float), sizeof(float));
                                                if (b1 == 0.0f) {
                                                    w_scale = s1;
                                                    out_n = cgraph->nodes[last_idx + 1];
                                                    last_idx++;
                                                }
                                            }
                                        }
                                        if (out_n->type == GGML_TYPE_F32 && ggml_is_contiguous(out_n) &&
                                            !ggml_cpu_mm_ranges_overlap(ids_n, logits) &&
                                            !ggml_cpu_mm_ranges_overlap(out_n, logits) &&
                                            !ggml_cpu_mm_ranges_overlap(ids_n, out_n) &&
                                            (!bias || (!ggml_cpu_mm_ranges_overlap(ids_n, bias) &&
                                                       !ggml_cpu_mm_ranges_overlap(out_n, bias)))) {
                                            ggml_compute_forward_ds41_moe_route_fused(
                                                params, logits, bias, ids_n, out_n,
                                                clamp_mode, cmin, cmax, eps_sc, w_scale);
                                            return last_idx - node_n;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    return 0;
}

// OPT-71: only overlap scratch-free kernels with disjoint read/write ranges.
// Every worker derives the same decision from immutable graph metadata.
static int ggml_cpu_dep_barrier_elide_on(void) {
    static _Atomic int cached = -1;
    int v = atomic_load_explicit(&cached, memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_DEP_BARRIER_ELIDE");
        v = (e == NULL || strcmp(e, "0") != 0) ? 1 : 0;
        atomic_store_explicit(&cached, v, memory_order_relaxed);
    }
    return v;
}

static atomic_llong ggml_cpu_dbe_elided   = 0;   // graph barriers elided between A -> B (thread 0 counts)
static atomic_llong ggml_cpu_dbe_kept     = 0;   // graph barriers issued in-loop while the knob is on

void ggml_cpu_dep_barrier_stats(long long * elided, long long * kept, long long * trailing);
void ggml_cpu_dep_barrier_stats_reset(void);

void ggml_cpu_dep_barrier_stats(long long * elided, long long * kept, long long * trailing) {
    if (elided)   { *elided   = atomic_load_explicit(&ggml_cpu_dbe_elided,   memory_order_relaxed); }
    if (kept)     { *kept     = atomic_load_explicit(&ggml_cpu_dbe_kept,     memory_order_relaxed); }
    if (trailing) { *trailing = 0; }
}

void ggml_cpu_dep_barrier_stats_reset(void) {
    atomic_store_explicit(&ggml_cpu_dbe_elided,   0, memory_order_relaxed);
    atomic_store_explicit(&ggml_cpu_dbe_kept,     0, memory_order_relaxed);
}

static void ggml_cpu_dbe_atexit(void) {
    long long e, k;
    ggml_cpu_dep_barrier_stats(&e, &k, NULL);
    fprintf(stderr, "[OPT-71] dep_barrier_elide: elided=%lld kept=%lld (%.6f%% of in-loop barriers elided)\n",
            e, k, (e + k) > 0 ? 100.0 * (double) e / (double) (e + k) : 0.0);
}

#define GGML_CPU_DBE_CHAIN_MAX 16

static bool ggml_cpu_dbe_range(const struct ggml_tensor * t, uintptr_t * lo, uintptr_t * hi) {
    if (t->data == NULL || t->view_src != NULL || ggml_nelements(t) <= 0 ||
        (ggml_op_is_empty(t->op) && t->op != GGML_OP_NONE)) {
        return false;
    }
    const uintptr_t a = (uintptr_t) t->data;
    const size_t size = ggml_nbytes(t);
    if (size == 0 || size > UINTPTR_MAX - a || a + size > UINTPTR_MAX - 63) {
        return false;
    }
    *lo = a & ~(uintptr_t) 63;
    *hi = (a + size + 63) & ~(uintptr_t) 63;
    return true;
}

static bool ggml_cpu_dbe_overlap(const struct ggml_tensor * x, const struct ggml_tensor * y) {
    uintptr_t xl, xh, yl, yh;
    if (!ggml_cpu_dbe_range(x, &xl, &xh) || !ggml_cpu_dbe_range(y, &yl, &yh)) {
        return true;
    }
    return xl < yh && yl < xh;
}

static bool ggml_cpu_dbe_eligible(struct ggml_tensor * n, const struct ggml_cplan * cplan, int nth) {
    uintptr_t lo, hi;
    if (!ggml_cpu_dbe_range(n, &lo, &hi) || n->extra != NULL ||
        !ggml_is_contiguous(n) ||
        (n->flags & ~(GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT | GGML_TENSOR_FLAG_COMPUTE | GGML_TENSOR_FLAG_PARAM)) != 0 ||
        (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_get_n_tasks(n, nth, cplan->use_ref) != nth) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        const struct ggml_tensor * s = n->src[i];
        if (s && (!ggml_cpu_dbe_range(s, &lo, &hi) || s->extra != NULL ||
                  !ggml_is_contiguous(s) || ggml_cpu_dbe_overlap(n, s))) {
            return false;
        }
    }
    if (n->src[0] == NULL) {
        return false;
    }
    const bool fusion_off = ggml_cpu_disable_fusion || cplan->use_ref;
    switch (n->op) {
        // These paths never use wdata, internal barriers, or shared chunk counters.
        case GGML_OP_SCALE:
        case GGML_OP_DIV:
        case GGML_OP_GLU:
            break;
        case GGML_OP_DUP:
        case GGML_OP_CONT:
        case GGML_OP_ADD:
        case GGML_OP_MUL:
        case GGML_OP_UNARY:
            if (!fusion_off) {
                return false;
            }
            break;
        default:
            return false;
    }
    if (n->type != GGML_TYPE_F32) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (n->src[i] && n->src[i]->type != GGML_TYPE_F32) {
            return false;
        }
    }
    return true;
}

// true if B (eligible) may run concurrently with every node of the chain (all eligible)
static bool ggml_cpu_dbe_independent(const struct ggml_tensor * b, const struct ggml_tensor * const * chain, int n_chain) {
    for (int c = 0; c < n_chain; c++) {
        const struct ggml_tensor * a = chain[c];
        if (ggml_cpu_dbe_overlap(b, a)) {                       // WAW
            return false;
        }
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (a->src[i] && ggml_cpu_dbe_overlap(b, a->src[i])) {   // WAR: B writes what A reads
                return false;
            }
            if (b->src[i] && ggml_cpu_dbe_overlap(b->src[i], a)) {   // RAW: B reads what A writes
                return false;
            }
        }
    }
    return true;
}

// Rebuilt each evaluation after forwarding setup; fusion and dependency checks stay live.
enum {
    GGML_CPU_DP_SKIP       = 1,   // top-of-loop skip (== ggml_cpu_next_exec_node transparency)
    GGML_CPU_DP_SKIP_EMPTY = 2,   // skipped by the empty_skip rule only (profiler counter)
    GGML_CPU_DP_SOLO_RUN   = 4,   // loop_node_is_solo && !ds41/add_rms/moe_sig fusion head (tiny_solo && nth>1 only)
    GGML_CPU_DP_LOOP_SOLO  = 8,   // raw ggml_cpu_loop_node_is_solo (tiny_solo && nth>1 only)
    GGML_CPU_DP_BARRIER    = 16,  // ggml_cpu_need_barrier_after
};

static int ggml_cpu_graph_dispatch_plan_enabled(void) {
    static _Atomic int cached = -1;
    int v = atomic_load_explicit(&cached, memory_order_relaxed);
    if (v < 0) {
        const char * s = getenv("GGML_CPU_GRAPH_DISPATCH_PLAN");
        v = (s == NULL || strcmp(s, "0") != 0) ? 1 : 0;
        atomic_store_explicit(&cached, v, memory_order_relaxed);
    }
    return v;
}

static void ggml_cpu_dplan_fill(uint8_t * dp, const struct ggml_cgraph * cgraph, const struct ggml_cplan * cplan,
        int i0, int i1, bool solo_live) {
    const bool use_ref          = cplan->use_ref;
    const bool solo_fusion_live = !ggml_cpu_disable_fusion && !use_ref;
    const bool add_rms_live     = ggml_cpu_add_rms_norm_fuse_enabled() && !ggml_cpu_disable_fusion && !use_ref;
    for (int i = i0; i < i1; i++) {
        const struct ggml_tensor * node = cgraph->nodes[i];
        uint8_t f = 0;
        if (ggml_op_is_empty(node->op) || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            ggml_cpu_node_conv_skipped(node)) {
            f |= GGML_CPU_DP_SKIP;
        } else if (ggml_cpu_empty_skip && ggml_nelements(node) == 0) {
            f |= GGML_CPU_DP_SKIP | GGML_CPU_DP_SKIP_EMPTY;
        }
        if (solo_live && ggml_cpu_loop_node_is_solo(cgraph, i, solo_fusion_live, use_ref)) {
            f |= GGML_CPU_DP_LOOP_SOLO;
            const bool ds41 = node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SOFTPLUS &&
                i + 1 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_SQRT;
            const bool add_rms = node->op == GGML_OP_ADD && add_rms_live && ggml_cpu_add_rms_norm_match(cgraph, i) > 0;
            const bool opt205 = solo_fusion_live && ggml_cpu_opt205_enabled() && ggml_cpu_opt205_sig_match(cgraph, i);
            const bool add3 = node->op == GGML_OP_ADD && solo_fusion_live && ggml_cpu_add3_resid_enabled() &&
                ggml_cpu_add3_resid_match(cgraph, i, &(const struct ggml_tensor *){NULL}) != NULL;
            const bool g4_post = node->op == GGML_OP_UNARY && solo_fusion_live &&
                ggml_cpu_gemma4_post_fuse_enabled() && ggml_cpu_gemma4_post_match(cgraph, i) > 0;
            if (!ds41 && !add_rms && !opt205 && !add3 && !g4_post &&
                !(solo_fusion_live && ggml_cpu_bcast_sigmoid_mul_add_head(cgraph, i)) && !ggml_cpu_moe_sig_route_head(cgraph, i, use_ref)) {
                f |= GGML_CPU_DP_SOLO_RUN;
            }
        }
        if (ggml_cpu_need_barrier_after(cgraph, i, use_ref)) {
            f |= GGML_CPU_DP_BARRIER;
        }
        dp[i] = f;
    }
}

static thread_ret_t ggml_graph_compute_thread(void * data) {
    struct ggml_compute_state * state = (struct ggml_compute_state *) data;
    struct ggml_threadpool    * tp    = state->threadpool;

    const struct ggml_cgraph * cgraph = tp->cgraph;
    const struct ggml_cplan  * cplan  = tp->cplan;

    ggml_ccd_bar_tid = state->ith; // OPT-3: thread index for ggml_barrier_ccd

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
    ggml_backend_cpu_riscv64_spacemit_set_numa_thread_affinity(state->ith);
#else
    set_numa_thread_affinity(state->ith);
#endif

    struct ggml_compute_params params = {
        /*.ith        =*/ state->ith,
        /*.nth        =*/ atomic_load_explicit(&tp->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK,
        /*.wsize      =*/ cplan->work_size,
        /*.wdata      =*/ cplan->work_data,
        /*.threadpool =*/ tp,
        /*.use_ref    =*/ cplan->use_ref,
        /*.disable_rowexact =*/ cplan->disable_rowexact,
    };

    // OPT-4: new graph evaluation = new generation; nothing quantized before survives.
    ggml_cpu_sib_next(NULL);
    ggml_cpu_sib_cache.seq = 0;

#ifdef GGML_USE_OPENMP
    GGML_PRINT_DEBUG("thread #%d compute-start cplan %p\n", state->ith, (const void *)cplan);
#else
    GGML_PRINT_DEBUG("thread #%d compute-start cplan %p last-graph %d\n", state->ith, (const void *)cplan, state->last_graph);
#endif

#ifdef GGML_CPU_PROF
    // INF-70: one-time-per-graph-eval setup, thread 0 only.  prof_acc says whether this
    // evaluation is accumulated (GGML_CPU_PROF_SKIP excludes prefill/warmup graphs).
    int prof_acc = 0;
    if (state->ith == 0 && ggml_cpu_prof_is_enabled()) {
        const uint64_t gi = ggml_cpu_prof_graph_idx++;
        prof_acc = (gi >= (uint64_t) ggml_cpu_prof_skip_graphs()) ? 1 : 0;
        if (!ggml_cpu_prof_shape_ok(cgraph->n_nodes)) {
            prof_acc = 0;
        }
        ggml_cpu_prof_barrier_on = prof_acc;
        if (prof_acc) {
            if (ggml_cpu_prof_graphs_acc == 0) {
                // widest MUL_MAT src0 ne[1] in the graph == the output projection (lm_head)
                for (int i = 0; i < cgraph->n_nodes; i++) {
                    const struct ggml_tensor * nd = cgraph->nodes[i];
                    if (nd->op == GGML_OP_MUL_MAT && nd->src[0] &&
                        nd->src[0]->ne[1] > ggml_cpu_prof_lm_head_ne1) {
                        ggml_cpu_prof_lm_head_ne1 = nd->src[0]->ne[1];
                    }
                }
                ggml_cpu_prof_snapshot_meta(cgraph);
                ggml_cpu_prof_write_nodes(cgraph, params.nth, params.use_ref);
                if (!ggml_cpu_prof_atexit_done) {
                    ggml_cpu_prof_atexit_done = 1;
                    atexit(ggml_cpu_prof_atexit);
                }
            }
            ggml_cpu_prof_ensure_nodes(cgraph->n_nodes);
            ggml_cpu_prof_node_match = (cgraph->n_nodes == ggml_cpu_prof_meta_n) ||
                                       getenv("GGML_CPU_PROF_NODE_ALIAS") != NULL;
            ggml_cpu_prof_ensure_nt(cgraph->n_nodes, params.nth);
            ggml_cpu_prof_graphs_acc++;
            ggml_cpu_prof_last_nnodes = cgraph->n_nodes;
        }
        // DS41-C4: one stderr write per graph evaluation is one write per decode token.  It
        // is useful when discovering graph shapes and is pure overhead afterwards, so it is
        // now opt-in.  The shape census it provided is in the JSON dump's "shapes" array.
        if (ggml_cpu_prof_verbose_on()) {
            fprintf(stderr, "[cpu_prof] graph_eval idx=%llu n_nodes=%d nth=%d acc=%d\n",
                    (unsigned long long) gi, cgraph->n_nodes, params.nth, prof_acc);
        }
        ggml_cpu_prof_shape_seen(cgraph->n_nodes, prof_acc);
        ggml_cpu_prof_last_nth = params.nth; ggml_cpu_prof_eval_open(cgraph, gi, params.nth, prof_acc);
    }
#endif

    // OPT-71: every input here is identical across the team (process constants + cplan), so all
    // threads take the same elision decisions.
    const bool dbe = ggml_cpu_dep_barrier_elide_on() && params.nth > 1 && cplan->abort_callback == NULL;
    const struct ggml_tensor * dbe_chain[GGML_CPU_DBE_CHAIN_MAX];
    int  dbe_n          = 0;       // executed nodes since the last graph barrier (all eligible)

    // OPT-242: tp->dplan is set (or NULL) by ggml_graph_compute before kickoff -> same for every thread.
    const uint8_t * dp = tp->dplan;
    if (dp != NULL) {
        const int nn  = cgraph->n_nodes;
        const int i0 = (int) ((int64_t) nn * params.ith / params.nth);
        const int i1 = (int) ((int64_t) nn * (params.ith + 1) / params.nth);
        ggml_cpu_dplan_fill(tp->dplan, cgraph, cplan, i0, i1, ggml_cpu_tiny_solo && params.nth > 1);
        if (params.nth > 1) {
            ggml_barrier(state->threadpool);
        }
    }

    for (int node_n = 0; node_n < cgraph->n_nodes && atomic_load_explicit(&tp->abort, memory_order_relaxed) != node_n; node_n++) {
        struct ggml_tensor * node = cgraph->nodes[node_n];

        const bool solo_fusion_live = !ggml_cpu_disable_fusion && !cplan->use_ref;
        bool solo_head;
        if (dp != NULL) {
            // OPT-242: one flag byte replaces the skip / solo-head predicates below (same values).
            const uint8_t f = dp[node_n];
            if (f & GGML_CPU_DP_SKIP) {
#ifdef GGML_CPU_PROF
                if ((f & GGML_CPU_DP_SKIP_EMPTY) && state->ith == 0 && ggml_cpu_prof_is_enabled() && prof_acc) {
                    ggml_cpu_prof_empty_skipped++;
                }
#endif
                continue;
            }
            solo_head = ggml_cpu_tiny_solo && params.nth > 1 && (f & GGML_CPU_DP_SOLO_RUN) != 0;
        } else {
            if (ggml_op_is_empty(node->op)) {
                // skip NOPs
                continue;
            }

            if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                continue;
            }

            // AK-CPU-CONV-STATE-FWD: a forwarded conv-state GET_ROWS -- the CONCAT reads the cache rows itself.
            // The flag is set before the team starts, so every thread skips it (and its barrier) alike.
            if (ggml_cpu_node_conv_skipped(node)) {
                continue;
            }

            // INF-70 SYNC-2: a node with zero elements writes nothing at all -- ggml_compute_forward()
            // already returns immediately on ggml_is_empty() -- yet it still pays a full graph barrier.
            // 219/token here (the recurrent-state rollback SCALE/GET_ROWS/CPY triples and SYNC-3's 72
            // zero-sized build_rs nodes), ~2.4 us each.  There is no publication to order, so drop the
            // barrier outright.  Every thread evaluates the same predicate, so the team stays in step.
            if (ggml_cpu_empty_skip && ggml_nelements(node) == 0) {
#ifdef GGML_CPU_PROF
                if (state->ith == 0 && ggml_cpu_prof_is_enabled() && prof_acc) {
                    ggml_cpu_prof_empty_skipped++;
                }
#endif
                continue;
            }

            // INF-70 SYNC-2: collapse a maximal run of solo nodes into ONE barrier.  Every thread
            // computes the same run bounds from graph metadata, so the number of ggml_barrier()
            // calls stays identical across the team.
            // Wave 21A: do not let tiny_solo intercept SOFTPLUS->SQRT DS41 MoE routing before ggml_cpu_try_fuse_ops.
            const bool is_ds41_route_head = (node->op == GGML_OP_UNARY &&
                ggml_get_unary_op(node) == GGML_UNARY_OP_SOFTPLUS &&
                node_n + 1 < cgraph->n_nodes && cgraph->nodes[node_n + 1]->op == GGML_OP_SQRT);
            // OPT-29: keep an ADD->RMS_NORM fusion head out of tiny_solo so ggml_cpu_try_fuse_ops sees it.
            // OPT-162: keep a SIGMOID MoE router head out of tiny_solo so ggml_cpu_try_fuse_ops sees it.
            const bool is_moe_sig_head = ggml_cpu_moe_sig_route_head(cgraph, node_n, cplan->use_ref);
            const bool is_add_rms_head = (node->op == GGML_OP_ADD && ggml_cpu_add_rms_norm_fuse_enabled() &&
                !ggml_cpu_disable_fusion && !cplan->use_ref && ggml_cpu_add_rms_norm_match(cgraph, node_n) > 0);
            // OPT-205: keep GDN dt / sigmoid-mul fusion heads out of tiny_solo
            const bool is_opt205_head = solo_fusion_live && ggml_cpu_opt205_enabled() &&
                ggml_cpu_opt205_sig_match(cgraph, node_n);
            const bool is_add3_head = (node->op == GGML_OP_ADD && solo_fusion_live && ggml_cpu_add3_resid_enabled() &&
                ggml_cpu_add3_resid_match(cgraph, node_n, &(const struct ggml_tensor *){NULL}) != NULL);
            // OPT-208: keep a GELU->MUL fusion head out of tiny_solo.
            const bool is_g4_post_head = (node->op == GGML_OP_UNARY && solo_fusion_live &&
                ggml_cpu_gemma4_post_fuse_enabled() && ggml_cpu_gemma4_post_match(cgraph, node_n) > 0);
            solo_head = ggml_cpu_tiny_solo && params.nth > 1 && ggml_cpu_loop_node_is_solo(cgraph, node_n, solo_fusion_live, cplan->use_ref) && !is_ds41_route_head && !is_add_rms_head && !is_moe_sig_head && !is_opt205_head && !is_add3_head && !is_g4_post_head && !(solo_fusion_live && ggml_cpu_bcast_sigmoid_mul_add_head(cgraph, node_n));
        }
        if (solo_head) {
            ggml_cpu_sib_next(NULL);   // OPT-4: solo run (possibly multi-node, thread 0 only) -> no reuse across it
            int last = node_n;
            for (;;) {
                if (dp != NULL) {
                    int nx = last + 1;
                    while (nx < cgraph->n_nodes && (dp[nx] & GGML_CPU_DP_SKIP)) {
                        nx++;
                    }
                    if (nx >= cgraph->n_nodes || !(dp[nx] & GGML_CPU_DP_SOLO_RUN)) {
                        break;
                    }
                    last = nx;
                    continue;
                }
                const int nx = ggml_cpu_next_exec_node(cgraph, last + 1);
                if (nx >= cgraph->n_nodes || !ggml_cpu_loop_node_is_solo(cgraph, nx, solo_fusion_live, cplan->use_ref)) {
                    break;
                }
                if (cgraph->nodes[nx]->op == GGML_OP_UNARY &&
                    ggml_get_unary_op(cgraph->nodes[nx]) == GGML_UNARY_OP_SOFTPLUS &&
                    nx + 1 < cgraph->n_nodes && cgraph->nodes[nx + 1]->op == GGML_OP_SQRT) {
                    break;
                }
                if (solo_fusion_live && ggml_cpu_opt205_enabled() &&
                    ggml_cpu_opt205_sig_match(cgraph, nx)) {
                    break;
                }
                if (solo_fusion_live && ggml_cpu_bcast_sigmoid_mul_add_head(cgraph, nx)) {
                    break;
                }
                if (cgraph->nodes[nx]->op == GGML_OP_UNARY && solo_fusion_live &&
                    ggml_cpu_gemma4_post_fuse_enabled() && ggml_cpu_gemma4_post_match(cgraph, nx) > 0) {
                    break;
                }
                if (cgraph->nodes[nx]->op == GGML_OP_ADD && ggml_cpu_add_rms_norm_fuse_enabled() &&
                    !ggml_cpu_disable_fusion && !cplan->use_ref && ggml_cpu_add_rms_norm_match(cgraph, nx) > 0) {
                    break;
                }
                if (ggml_cpu_moe_sig_route_head(cgraph, nx, cplan->use_ref)) {
                    break;
                }
                last = nx;
            }

            if (last > node_n) {
#ifdef GGML_CPU_PROF
                const int64_t st0 = (state->ith == 0 && ggml_cpu_prof_is_enabled() && prof_acc) ? ggml_time_us() : 0;
                int solo_n = 0;
#endif
                if (state->ith == 0) {
                    struct ggml_compute_params sp = params;
                    sp.ith = 0;
                    sp.nth = 1;
                    for (int k = node_n; k <= last; k++) {
                        struct ggml_tensor * nk = cgraph->nodes[k];
                        const bool skip_k = dp != NULL ? (dp[k] & GGML_CPU_DP_SKIP) != 0 :
                            (ggml_op_is_empty(nk->op) || (nk->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                             (ggml_cpu_empty_skip && ggml_nelements(nk) == 0) || ggml_cpu_node_conv_skipped(nk));
                        if (skip_k) {
                            continue;
                        }
                        if (k + 2 <= last && nk->op == GGML_OP_ARGSORT &&
                            ggml_cpu_moe_smx_topk_head(cgraph, k, cplan->use_ref)) {
                            ggml_compute_forward_moe_softmax_topk_fused(&sp, nk, cgraph->nodes[k + 1], cgraph->nodes[k + 2]);
                            atomic_fetch_add_explicit(&ggml_cpu_moe_smx_topk_hits, 1, memory_order_relaxed);
#ifdef GGML_CPU_PROF
                            solo_n++;
#endif
                            k += 2;
                            continue;
                        }
                        ggml_compute_forward(&sp, nk);
#ifdef GGML_CPU_PROF
                        solo_n++;
#endif
                    }
                }
#ifdef GGML_CPU_PROF
                const int64_t st1 = (st0 != 0) ? ggml_time_us() : 0;
#endif
                if (state->ith == 0 && cplan->abort_callback &&
                        cplan->abort_callback(cplan->abort_callback_data)) {
                    atomic_store_explicit(&tp->abort, last + 1, memory_order_relaxed);
                    tp->ec    = GGML_STATUS_ABORTED;
                }

                node_n = last;

                if (dp != NULL ? (dp[node_n] & GGML_CPU_DP_BARRIER) != 0 : ggml_cpu_need_barrier_after(cgraph, node_n, cplan->use_ref)) {
                    if (dbe) {
                        dbe_n = 0;
                        if (state->ith == 0) {
                            atomic_fetch_add_explicit(&ggml_cpu_dbe_kept, 1, memory_order_relaxed);
                        }
                    }
                    ggml_barrier(state->threadpool);
                }
#ifdef GGML_CPU_PROF
                if (st0 != 0) {
                    const uint64_t dt   = (uint64_t)(st1 - st0);
                    const uint64_t wall = (uint64_t)(ggml_time_us() - st0); ggml_cpu_prof_eval_t_last = st0 + (int64_t) wall;
                    ggml_cpu_prof_total_ns      += dt;
                    ggml_cpu_prof_total_wall_ns += wall;
                    ggml_cpu_prof_ns[node->op]      += dt;
                    ggml_cpu_prof_wall_ns[node->op] += wall;
                    ggml_cpu_prof_cnt[node->op]     += solo_n;
                    ggml_cpu_prof_active_threads[node->op] += (uint64_t) solo_n;
                    ggml_cpu_prof_team_threads[node->op]   += (uint64_t) solo_n * (uint64_t) params.nth;
                    ggml_cpu_prof_solo_runs++;
                    ggml_cpu_prof_solo_nodes += solo_n;
                }
#endif
                continue;
            }
        }

#ifdef GGML_CPU_PROF
        const int64_t t0 = (state->ith == 0 && ggml_cpu_prof_is_enabled() && prof_acc) ? ggml_time_us() : 0;
        // SYNC-1: every thread times its own compute when GGML_CPU_PROF_THREADS is set.
        // ggml_cpu_prof_barrier_on is thread 0's prof_acc, published at graph start; a
        // one-eval race at a graph boundary is possible and is <= 1.5% of a 69-eval run.
        const int64_t tt0 = (ggml_cpu_prof_nt_ns != NULL && ggml_cpu_prof_barrier_on) ? ggml_time_us() : 0;
#endif

#ifdef GGML_CPU_PROF
        const int prof_node_idx = node_n;
#endif

        // TODO: move fused-op detection into ggml_graph_plan so fusion decisions are made once at planning time
        // Try fused ops, fall back to normal compute
        ggml_cpu_sib_next(NULL);   // OPT-4: fused group is never a cache producer/consumer
        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);
        if (n_fused < 0) {
            if (dbe && dbe_n > 0) {
                // OPT-71: an elided barrier must not carry across a skipped node.
                dbe_n = 0;
                ggml_barrier(state->threadpool);
            }
            continue;   // OPT-24: node consumed by a later fused group (nothing written, no barrier needed)
        }
        if (n_fused > 0) {
            node_n += n_fused;
        } else {
            ggml_cpu_sib_top_node = node;   // same seq: try_fuse_ops returned 0 and computed nothing
            ggml_compute_forward(&params, node);
            ggml_cpu_sib_top_node = NULL;
        }

#ifdef GGML_CPU_PROF
        const int64_t t1 = (t0 != 0) ? ggml_time_us() : 0;
        if (tt0 != 0 && node_n < ggml_cpu_prof_node_cap && state->ith < ggml_cpu_prof_nt_nth) {
            ggml_cpu_prof_nt_ns[(size_t) node_n * (size_t) ggml_cpu_prof_nt_nth + state->ith] +=
                (uint64_t)(ggml_time_us() - tt0);
        }
#endif

        if (state->ith == 0 && cplan->abort_callback &&
                cplan->abort_callback(cplan->abort_callback_data)) {
            atomic_store_explicit(&tp->abort, node_n + 1, memory_order_relaxed);
            tp->ec    = GGML_STATUS_ABORTED;
        }

        if (dp != NULL ? (dp[node_n] & GGML_CPU_DP_BARRIER) != 0 : ggml_cpu_need_barrier_after(cgraph, node_n, cplan->use_ref)) {
            bool elide = false;
            if (dbe) {
                // Do not carry chains across skipped nodes, views, or fusion groups.
                if (n_fused == 0 && dbe_n < GGML_CPU_DBE_CHAIN_MAX && ggml_cpu_dbe_eligible(node, cplan, params.nth)) {
                    dbe_chain[dbe_n++] = node;
                    struct ggml_tensor * nb = cgraph->nodes[node_n + 1];
                    elide = ggml_cpu_dbe_eligible(nb, cplan, params.nth) &&
                            !(ggml_cpu_tiny_solo && params.nth > 1 &&
                              (dp != NULL ? (dp[node_n + 1] & GGML_CPU_DP_LOOP_SOLO) != 0 :
                                            ggml_cpu_loop_node_is_solo(cgraph, node_n + 1, solo_fusion_live, cplan->use_ref))) &&
                            ggml_cpu_dbe_independent(nb, dbe_chain, dbe_n);
                }
                if (state->ith == 0) {
                    atomic_fetch_add_explicit(elide ? &ggml_cpu_dbe_elided : &ggml_cpu_dbe_kept, 1, memory_order_relaxed);
                }
                if (!elide) {
                    dbe_n = 0;
                }
            }
            if (!elide) {
                ggml_barrier(state->threadpool);
            }
        }

#ifdef GGML_CPU_PROF
        // INF-70 D0-c: t2 is taken AFTER the graph barrier, so (t2-t0) is this node's
        // wall cost including straggler wait and the barrier itself.  (t1-t0) is thread-0
        // compute only -- what the pre-2026-09-02 profiler could see.
        if (t0 != 0) {
            const uint64_t dt   = (uint64_t)(t1 - t0);
            const uint64_t wall = (uint64_t)(ggml_time_us() - t0); ggml_cpu_prof_eval_t_last = t0 + (int64_t) wall;
            ggml_cpu_prof_total_ns      += dt;
            ggml_cpu_prof_total_wall_ns += wall;
            if (ggml_cpu_prof_node_match && prof_node_idx < ggml_cpu_prof_node_cap) {
                ggml_cpu_prof_node_ns[prof_node_idx]      += dt;
                ggml_cpu_prof_node_wall_ns[prof_node_idx] += wall;
                ggml_cpu_prof_node_cnt[prof_node_idx]     += 1;
                if (wall > ggml_cpu_prof_node_wall_max[prof_node_idx]) {
                    ggml_cpu_prof_node_wall_max[prof_node_idx]    = wall;
                    ggml_cpu_prof_node_wall_max_ev[prof_node_idx] = ggml_cpu_prof_graphs_acc;
                }
                if (wall > (uint64_t) ggml_cpu_prof_spike_thresh()) {
                    ggml_cpu_prof_node_spikes[prof_node_idx] += 1;
                }
            }
            if (n_fused > 0) {
                ggml_cpu_prof_fused_ns      += dt;
                ggml_cpu_prof_fused_wall_ns += wall;
                ggml_cpu_prof_fused_cnt++;
            } else {
                ggml_cpu_prof_ns[node->op]      += dt;
                ggml_cpu_prof_wall_ns[node->op] += wall;
                ggml_cpu_prof_cnt[node->op]++;
                const int prof_nt = ggml_get_n_tasks(node, params.nth, params.use_ref);
                if (prof_nt == 1) {
                    ggml_cpu_prof_t1_cnt[node->op]++;
                }
                ggml_cpu_prof_active_threads[node->op] += (uint64_t) (prof_nt < 1 ? 1 : (prof_nt < params.nth ? prof_nt : params.nth));
                ggml_cpu_prof_team_threads[node->op]   += (uint64_t) params.nth;
                const int path = ggml_cpu_prof_node_path(node);
                if (path >= 0) {
                    ggml_cpu_prof_path_ns[path]      += dt;
                    ggml_cpu_prof_path_wall_ns[path] += wall;
                    ggml_cpu_prof_path_bytes[path]   += ggml_cpu_prof_node_bytes(node);
                    ggml_cpu_prof_path_cnt[path]++;
                }
            }
        }
#endif
    }


#ifdef GGML_USE_OPENMP
    GGML_PRINT_DEBUG("thread #%d compute-done cplan %p\n", state->ith, (const void *)cplan);
#else
    GGML_PRINT_DEBUG("thread #%d compute-done cplan %p last-graph %d\n", state->ith, (const void *)cplan, state->last_graph);
#endif

    ggml_barrier(state->threadpool);

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
    ggml_backend_cpu_riscv64_spacemit_clear_numa_thread_affinity_threaded(state->ith);
#endif

    return 0;
}

#ifndef GGML_USE_OPENMP

// check if thread is ready to proceed (exit from polling or sleeping)
// returns true if loops should exit, sets state->pending to indicate new work
static inline bool ggml_graph_compute_thread_ready(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    if (state->pending || threadpool->stop || threadpool->pause) { return true; }

    // check for new graph/work
    int n_graph   = atomic_load_explicit(&threadpool->n_graph, memory_order_relaxed);
    int n_threads = n_graph & GGML_THREADPOOL_N_THREADS_MASK;
    if (n_graph != state->last_graph) {
        state->pending    = (state->ith < n_threads);
        state->last_graph = n_graph;
        return true;
    }

    return false;
}

// sync thread state after polling
static inline void ggml_graph_compute_thread_sync(struct ggml_compute_state * state) {
    // TSAN doesn't support standalone fence yet, we use a dummy read-modify-write instead
    #ifdef GGML_TSAN_ENABLED
    atomic_fetch_add_explicit(&state->threadpool->n_graph, 0, memory_order_seq_cst);
    #else
    atomic_thread_fence(memory_order_seq_cst);
    #endif
    UNUSED(state);
}

static inline bool ggml_graph_compute_poll_for_work(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    // This seems to make 0 ... 100 a decent range for polling level across modern processors.
    // Perhaps, we can adjust it dynamically based on load and things.
    const uint64_t n_rounds = 1024UL * 128 * threadpool->poll;

    for (uint64_t i=0; !ggml_graph_compute_thread_ready(state) && i < n_rounds; i++) {
        // No new work. Keep polling.
        ggml_thread_cpu_relax();
    }

    return state->pending;
}

static inline bool ggml_graph_compute_check_for_work(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    if (ggml_graph_compute_poll_for_work(state)) {
        ggml_graph_compute_thread_sync(state);
        return state->pending;
    }

    ggml_mutex_lock_shared(&threadpool->mutex);
    while (!ggml_graph_compute_thread_ready(state)) {
        // No new work. Wait for the signal.
        GGML_PRINT_DEBUG("thread #%d waiting for work (sleeping)\n", state->ith);
        ggml_cond_wait(&threadpool->cond, &threadpool->mutex);
    }
    ggml_mutex_unlock_shared(&threadpool->mutex);

    return state->pending;
}

static thread_ret_t ggml_graph_compute_secondary_thread(void* data) {
    struct ggml_compute_state * state = (struct ggml_compute_state *) data;
    struct ggml_threadpool * threadpool = state->threadpool;

    ggml_thread_apply_priority(threadpool->prio);
    if (ggml_thread_cpumask_is_valid(state->cpumask)) {
        ggml_thread_apply_affinity(state->cpumask);
    }

    while (true) {
        // Check if we need to sleep
        while (threadpool->pause) {
            GGML_PRINT_DEBUG("thread #%d inside pause loop\n", state->ith);
            ggml_mutex_lock_shared(&threadpool->mutex);
            if (threadpool->pause) {
                ggml_cond_wait(&threadpool->cond, &threadpool->mutex);
            }
            GGML_PRINT_DEBUG("thread #%d resuming after wait\n", state->ith);
            ggml_mutex_unlock_shared(&threadpool->mutex);
        }

        // This needs to be checked for after the cond_wait
        if (threadpool->stop) break;

        // Check if there is new work
        // The main thread is the only one that can dispatch new work

        ggml_graph_compute_check_for_work(state);
        if (state->pending) {
            state->pending = false;
            ggml_graph_compute_thread(state);
        }
    }

    return (thread_ret_t) 0;
}

// Start processing new graph
static void ggml_graph_compute_kickoff(struct ggml_threadpool * threadpool, int n_threads)
{
    // Always take the mutex here because the worker threads are doing hybrid poll/wait

    ggml_mutex_lock(&threadpool->mutex);

    // Update the number of active threads and the graph count
    int n_graph = atomic_load_explicit(&threadpool->n_graph, memory_order_relaxed) >> GGML_THREADPOOL_N_THREADS_BITS;
    n_graph = ((n_graph + 1) << GGML_THREADPOOL_N_THREADS_BITS) | (n_threads & GGML_THREADPOOL_N_THREADS_MASK);

    GGML_PRINT_DEBUG("compute-kickoff: n_threads %d n_graph %d\n", n_threads, n_graph);

    // Indicate the graph is ready to be processed
    // We need the full seq-cst fence here because of the polling threads (used in thread_sync)
    atomic_store_explicit(&threadpool->n_graph, n_graph, memory_order_seq_cst);

    if (threadpool->pause) {
       // Update main thread prio and affinity to match the threadpool settings
       ggml_thread_apply_priority(threadpool->prio);
       if (ggml_thread_cpumask_is_valid(threadpool->workers[0].cpumask)) {
           ggml_thread_apply_affinity(threadpool->workers[0].cpumask);
       }

       // resume does cond broadcast
       ggml_threadpool_resume_locked(threadpool);
    } else {
       ggml_cond_broadcast(&threadpool->cond);
    }

    ggml_mutex_unlock(&threadpool->mutex);
}

#endif // GGML_USE_OPENMP

static struct ggml_threadpool * ggml_threadpool_new_impl(
    struct ggml_threadpool_params * tpp,
               struct ggml_cgraph * cgraph,
                struct ggml_cplan * cplan) {

    struct ggml_threadpool * threadpool =
        ggml_aligned_malloc(sizeof(struct ggml_threadpool));

    // DS41 OPT-2 HiNa-MoE: creating thread's CPU list, captured before any worker affinity
    // is applied (fallback ith -> cpu map for workers without a single-CPU mask).
    int hina_aff[GGML_MAX_N_THREADS];
    int hina_n_aff = 0;
#if GGML_HINA_SUPPORTED
    if (ggml_hina_moe_enabled()) {
        cpu_set_t set;
        CPU_ZERO(&set);
        if (pthread_getaffinity_np(pthread_self(), sizeof(set), &set) == 0) {
            for (int c = 0; c < CPU_SETSIZE && hina_n_aff < GGML_MAX_N_THREADS; ++c) {
                if (CPU_ISSET(c, &set)) hina_aff[hina_n_aff++] = c;
            }
        }
    }
#endif
    {
        threadpool->cgraph           = cgraph;
        threadpool->cplan            = cplan;
        threadpool->dplan            = NULL;
        threadpool->dplan_buf        = NULL;
        threadpool->dplan_cap        = 0;
        threadpool->n_graph          = 0;
        threadpool->n_barrier        = 0;
        threadpool->n_barrier_passed = 0;
        {
            const char * env = getenv("GGML_CPU_CCD_BARRIER");
            threadpool->ccd_barrier = (env && atoi(env) != 0) ? 1 : 0;
            atomic_store_explicit(&threadpool->ccd_root_count, 0, memory_order_relaxed);
            atomic_store_explicit(&threadpool->ccd_root_gen,   0, memory_order_relaxed);
            for (int i = 0; i < GGML_CCD_BAR_MAX_GROUPS; i++) {
                atomic_store_explicit(&threadpool->ccd_grp[i].count, 0, memory_order_relaxed);
                atomic_store_explicit(&threadpool->ccd_grp[i].gen,   0, memory_order_relaxed);
            }
        }
        threadpool->current_chunk    = 0;
        threadpool->stop             = false;
        threadpool->pause            = tpp->paused;
        threadpool->abort            = -1;
        threadpool->workers          = NULL;
        threadpool->n_threads        = tpp->n_threads;
        threadpool->poll             = tpp->poll;
        threadpool->prio             = tpp->prio;
        threadpool->ec               = GGML_STATUS_SUCCESS;
        threadpool->n_conv_fwd       = 0;
        threadpool->n_gdn_fwd        = 0;
        threadpool->n_ssm_fwd        = 0;
        threadpool->hc_plan          = NULL;
    }

    // Allocate and init workers state
    const size_t workers_size = sizeof(struct ggml_compute_state) * tpp->n_threads;
    struct ggml_compute_state * workers = ggml_aligned_malloc(workers_size);

    memset(workers, 0, workers_size);
    for (int j = 0; j < tpp->n_threads; j++) {
        workers[j].threadpool = threadpool;
        workers[j].ith        = j;
    }

    threadpool->workers = workers;
    threadpool->hina_ok = false;

#ifdef GGML_USE_OPENMP
    int32_t cpumask_iter = 0;

    // Compute CPU masks for each thread
    for (int j = 0; j < tpp->n_threads; j++) {
        ggml_thread_cpumask_next(tpp->cpumask, workers[j].cpumask, tpp->strict_cpu, &cpumask_iter);
    }
    ggml_hina_threadpool_init(threadpool, hina_aff, hina_n_aff);
#else // GGML_USE_OPENMP
    ggml_mutex_init(&threadpool->mutex);
    ggml_cond_init(&threadpool->cond);

    // Spin the threads for all workers, and update CPU placements.
    // Place the main thread last (towards the higher numbered CPU cores).

    int32_t cpumask_iter = 0;

    for (int j = 1; j < tpp->n_threads; j++) {
        ggml_thread_cpumask_next(tpp->cpumask, workers[j].cpumask, tpp->strict_cpu, &cpumask_iter);

        int32_t rc = ggml_thread_create(&workers[j].thrd, NULL, ggml_graph_compute_secondary_thread, &workers[j]);
        GGML_ASSERT(rc == 0);
    }

    ggml_thread_cpumask_next(tpp->cpumask, workers[0].cpumask, tpp->strict_cpu, &cpumask_iter);

    // all worker cpumasks are final here; workers only read hina_* inside graph compute,
    // which is published to them by the threadpool kick (mutex/cond + n_graph).
    ggml_hina_threadpool_init(threadpool, hina_aff, hina_n_aff);

    if (!threadpool->pause) {
        // Update main thread prio and affinity at the start, otherwise we'll do it in resume
        ggml_thread_apply_priority(threadpool->prio);
        if (ggml_thread_cpumask_is_valid(threadpool->workers[0].cpumask)) {
            ggml_thread_apply_affinity(threadpool->workers[0].cpumask);
        }
    }
#endif // GGML_USE_OPENMP

    return threadpool;
}

struct ggml_threadpool * ggml_threadpool_new(struct ggml_threadpool_params * tpp) {
    return ggml_threadpool_new_impl(tpp, NULL, NULL);
}

enum ggml_status ggml_graph_compute(struct ggml_cgraph * cgraph, struct ggml_cplan * cplan) {
    ggml_cpu_init();

    GGML_ASSERT(cplan);
    GGML_ASSERT(cplan->n_threads > 0);

    // AK-CPU-ROUTER-BF16: build BF16 shadows of exact-BF16 F32 weights (no-op with the knob off)
    ggml_cpu_router_bf16_setup(cgraph);
    GGML_ASSERT(cplan->work_size == 0 || cplan->work_data != NULL);

    int n_threads                               = cplan->n_threads;
    struct ggml_threadpool * threadpool = cplan->threadpool;

    bool disposable_threadpool = false;

    if (threadpool == NULL) {
        //GGML_PRINT_DEBUG("Threadpool is not specified. Will create a disposable threadpool : n_threads %d\n", n_threads);
        disposable_threadpool = true;

        struct ggml_threadpool_params ttp = ggml_threadpool_params_default(n_threads);
        threadpool = ggml_threadpool_new_impl(&ttp, cgraph, cplan);
    } else {
        // Reset some of the parameters that need resetting
        // No worker threads should be accessing the parameters below at this stage
        threadpool->cgraph           = cgraph;
        threadpool->cplan            = cplan;
        threadpool->current_chunk    = 0;
        threadpool->abort            = -1;
        threadpool->ec               = GGML_STATUS_SUCCESS;
    }

    // OPT-243 (GGML_CPU_GRAPH_SETUP_FUSE=1): single op-index pre-pass feeding the setup passes below
    struct ggml_cpu_setup_scan * sc = NULL;
    if (!cplan->use_ref && ggml_cpu_graph_setup_fuse_enabled()) {
        static _Thread_local struct ggml_cpu_setup_scan sc_tls;
        sc = &sc_tls;
        ggml_cpu_setup_scan_build(sc, cgraph);
    }

    // AK-CPU-CONV-STATE-FWD: single-threaded plan-time forwarding analysis (no-op with the knob off)
    ggml_cpu_conv_fwd_setup(threadpool, cgraph, GGML_CPU_SETUP_LIST(sc, concat, n_concat), sc ? sc->n_concat : 0);
    // Wave 20A (GGML_CPU_GDN_STATE_FWD): direct ssm_states_all read & K=1 write-back
    ggml_cpu_gdn_fwd_setup(threadpool, cgraph, cplan, GGML_CPU_SETUP_LIST(sc, gdn, n_gdn), sc ? sc->n_gdn : 0);
    // OPT-131 (GGML_CPU_MAMBA2_STATE_FWD=1): SSM_SCAN writes its output state straight into the cache
    ggml_cpu_ssm_fwd_setup(threadpool, cgraph, cplan, GGML_CPU_SETUP_LIST(sc, ssm, n_ssm), sc ? sc->n_ssm : 0);
    // Wave10: elide dead QSA FILL/SET_ROWS/ADD mask chains when FA_SPARSE_TOPK consumes src[5]/src[6]
    ggml_cpu_qsa_mask_elide_setup(threadpool, cgraph, cplan, GGML_CPU_SETUP_LIST(sc, fa, n_fa), sc ? sc->n_fa : 0);
    // C25-CPU-HC-FUSE: single-threaded hyper-connection seam fusion plan (no-op with the knob off)
    if (sc && !sc->has_mean_d1) {
        threadpool->hc_plan = NULL; // HC planner needs a MEAN_D1 node: no anchors possible -> identical NULL plan
    } else {
        ggml_cpu_hc_fuse_setup(&threadpool->hc_plan, cgraph);
    }
    if (!cplan->use_ref && !ggml_cpu_disable_fusion) {
        ggml_cpu_gdn_conv_2src_setup(cgraph, 1);
    }
    // Workers rebuild the dispatch flags after all forwarding and fusion setup scans.
    threadpool->dplan = NULL;
    if (ggml_cpu_graph_dispatch_plan_enabled() && !cplan->use_ref && cgraph->n_nodes > 0) {
        if (threadpool->dplan_cap < cgraph->n_nodes) {
            uint8_t * nb = (uint8_t *) realloc(threadpool->dplan_buf, (size_t) cgraph->n_nodes);
            if (nb != NULL) {
                threadpool->dplan_buf = nb;
                threadpool->dplan_cap = cgraph->n_nodes;
            }
        }
        if (threadpool->dplan_cap >= cgraph->n_nodes) {
            threadpool->dplan = threadpool->dplan_buf;
        }
    }

    const bool moe_smx_topk = !cplan->use_ref && !ggml_cpu_disable_fusion && ggml_cpu_moe_smx_topk_enabled();
    if (moe_smx_topk) {
        ggml_cpu_moe_smx_topk_views(cgraph, true);
    }

#ifdef GGML_USE_OPENMP
    if (n_threads > 1) {
        #pragma omp parallel num_threads(n_threads)
        {
            #pragma omp single
            {
                // update the number of threads from the actual number of threads that we got from OpenMP
                n_threads = omp_get_num_threads();
                atomic_store_explicit(&threadpool->n_graph, n_threads, memory_order_relaxed);
            }

            // Apply thread CPU mask and priority
            int ith = omp_get_thread_num();

            ggml_thread_apply_priority(threadpool->prio);
            if (ggml_thread_cpumask_is_valid(threadpool->workers[ith].cpumask)) {
                ggml_thread_apply_affinity(threadpool->workers[ith].cpumask);
            }
            ggml_graph_compute_thread(&threadpool->workers[ith]);
        }
    } else {
        atomic_store_explicit(&threadpool->n_graph, 1, memory_order_relaxed);
        ggml_graph_compute_thread(&threadpool->workers[0]);
    }
#else
    if (n_threads > threadpool->n_threads) {
        GGML_LOG_WARN("cplan requested more threads (%d) than available (%d)\n", n_threads, threadpool->n_threads);
        n_threads = threadpool->n_threads;
    }

    // Kick all threads to start the new graph
    ggml_graph_compute_kickoff(threadpool, n_threads);

    // This is a work thread too
    ggml_graph_compute_thread(&threadpool->workers[0]);
#endif

    // don't leave affinity set on the main thread
    clear_numa_thread_affinity();

    if (moe_smx_topk) {
        ggml_cpu_moe_smx_topk_views(cgraph, false);
    }

    if (ggml_cpu_gdn_gated_rmsnorm_verbose()) {
        ggml_cpu_gdn_gated_rmsnorm_report();
    }

    ggml_cpu_hc_fuse_teardown(threadpool->hc_plan);
    threadpool->hc_plan = NULL;
    threadpool->dplan   = NULL;
    ggml_cpu_qsa_mask_elide_teardown(threadpool);
    ggml_cpu_ssm_fwd_teardown(threadpool);
    ggml_cpu_gdn_fwd_teardown(threadpool);
    ggml_cpu_gdn_conv_2src_setup(cgraph, 0);
    ggml_cpu_conv_fwd_teardown(threadpool);

    enum ggml_status ret = threadpool->ec;

    if (disposable_threadpool) {
        ggml_threadpool_free(threadpool);
    }

    return ret;
}

enum ggml_status ggml_graph_compute_with_ctx(struct ggml_context * ctx, struct ggml_cgraph * cgraph, int n_threads) {
    struct ggml_cplan cplan = ggml_graph_plan(cgraph, n_threads, NULL);

    cplan.work_data = (uint8_t *)ggml_new_buffer(ctx, cplan.work_size);

    return ggml_graph_compute(cgraph, &cplan);
}

void ggml_cpu_fp32_to_fp32(const float * x, float * y, int64_t n) {
    memcpy(y, x, n * sizeof(float));
}

void ggml_cpu_fp32_to_fp16(const float * x, ggml_fp16_t * y, int64_t n) {
    int64_t i = 0;
#if defined(__F16C__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        __m512 x_vec = _mm512_loadu_ps(x + i);
        __m256i y_vec = _mm512_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm256_storeu_si256((__m256i *)(y + i), y_vec);
    }
#endif
    for (; i + 7 < n; i += 8) {
        __m256 x_vec = _mm256_loadu_ps(x + i);
        __m128i y_vec = _mm256_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i *)(y + i), y_vec);
    }
    for (; i + 3 < n; i += 4) {
        __m128 x_vec = _mm_loadu_ps(x + i);
        __m128i y_vec = _mm_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm_storel_epi64((__m128i *)(y + i), y_vec);
    }
#elif defined(__riscv_zvfh)
    for (int vl; i < n; i += vl) {
        vl = __riscv_vsetvl_e32m2(n - i);
        vfloat32m2_t vx = __riscv_vle32_v_f32m2(&x[i], vl);
        vfloat16m1_t vy = __riscv_vfncvt_f_f_w_f16m1(vx, vl);
        __riscv_vse16_v_f16m1((_Float16 *)&y[i], vy, vl);
    }
#endif
    for (; i < n; ++i) {
        y[i] = GGML_CPU_FP32_TO_FP16(x[i]);
    }
}

void ggml_cpu_fp16_to_fp32(const ggml_fp16_t * x, float * y, int64_t n) {
    int64_t i = 0;
#if defined(__F16C__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        __m256i x_vec = _mm256_loadu_si256((const __m256i *)(x + i));
        __m512 y_vec = _mm512_cvtph_ps(x_vec);
        _mm512_storeu_ps(y + i, y_vec);
    }
#endif
    for (; i + 7 < n; i += 8) {
        __m128i x_vec = _mm_loadu_si128((const __m128i *)(x + i));
        __m256 y_vec = _mm256_cvtph_ps(x_vec);
        _mm256_storeu_ps(y + i, y_vec);
    }
    for (; i + 3 < n; i += 4) {
        __m128i x_vec = _mm_loadl_epi64((const __m128i *)(x + i));
        __m128 y_vec = _mm_cvtph_ps(x_vec);
        _mm_storeu_ps(y + i, y_vec);
    }

#elif defined(__riscv_v_intrinsic) && defined(__riscv_zvfhmin)
    // calculate step size
    const int epr = __riscv_vsetvlmax_e16m2();
    const int step = epr * 2;
    const int np = (n & ~(step - 1));

    // unroll by 2
    for (; i < np; i += step) {
        vfloat16m2_t ax0 = __riscv_vle16_v_f16m2((const _Float16*)x + i, epr);
        vfloat32m4_t ay0 = __riscv_vfwcvt_f_f_v_f32m4(ax0, epr);
        __riscv_vse32_v_f32m4(y + i, ay0, epr);

        vfloat16m2_t ax1 = __riscv_vle16_v_f16m2((const _Float16*)x + i + epr, epr);
        vfloat32m4_t ay1 = __riscv_vfwcvt_f_f_v_f32m4(ax1, epr);
        __riscv_vse32_v_f32m4(y + i + epr, ay1, epr);
    }

    // leftovers
    int vl;
    for (i = np; i < n; i += vl) {
        vl = __riscv_vsetvl_e16m2(n - i);
        vfloat16m2_t ax0 = __riscv_vle16_v_f16m2((const _Float16*)x + i, vl);
        vfloat32m4_t ay0 = __riscv_vfwcvt_f_f_v_f32m4(ax0, vl);
        __riscv_vse32_v_f32m4(y + i, ay0, vl);
    }

#endif

    for (; i < n; ++i) {
        y[i] = GGML_CPU_FP16_TO_FP32(x[i]);
    }
}

void ggml_cpu_fp32_to_bf16(const float * x, ggml_bf16_t * y, int64_t n) {
    int64_t i = 0;
    for (; i < n; ++i) {
        y[i] = GGML_FP32_TO_BF16(x[i]);
    }
}

void ggml_cpu_fp32_to_i32(const float * x, int32_t * y, int64_t n) {
    int64_t i = 0;
    for (; i < n; ++i) {
        y[i] = x[i];
    }
}

void ggml_cpu_bf16_to_fp32(const ggml_bf16_t * x, float * y, int64_t n) {
    int64_t i = 0;
#if defined(__AVX2__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        _mm512_storeu_ps(y + i,
                        _mm512_castsi512_ps(
                            _mm512_slli_epi32(
                                _mm512_cvtepu16_epi32(
                                    _mm256_loadu_si256(
                                        (const __m256i *)(x + i))),
                                16)));
    }
#endif
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(y + i,
                        _mm256_castsi256_ps(
                            _mm256_slli_epi32(
                                _mm256_cvtepu16_epi32(
                                    _mm_loadu_si128(
                                        (const __m128i *)(x + i))),
                                16)));
    }
#elif defined(__riscv_v_intrinsic) && defined(__riscv_zvfbfmin)
    // calculate step size
    const int epr = __riscv_vsetvlmax_e16m2();
    const int step = epr * 2;
    const int np = (n & ~(step - 1));

    // unroll by 2
    for (; i < np; i += step) {
        vbfloat16m2_t ax0 = __riscv_vle16_v_bf16m2((const __bf16*)x + i, epr);
        vfloat32m4_t ay0 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax0, epr);
        __riscv_vse32_v_f32m4(y + i, ay0, epr);

        vbfloat16m2_t ax1 = __riscv_vle16_v_bf16m2((const __bf16*)x + i + epr, epr);
        vfloat32m4_t ay1 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax1, epr);
        __riscv_vse32_v_f32m4(y + i + epr, ay1, epr);
    }

    // leftovers
    int vl;
    for (i = np; i < n; i += vl) {
        vl = __riscv_vsetvl_e16m2(n - i);
        vbfloat16m2_t ax0 = __riscv_vle16_v_bf16m2((const __bf16*)x + i, vl);
        vfloat32m4_t ay0 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax0, vl);
        __riscv_vse32_v_f32m4(y + i, ay0, vl);
    }
#endif
    for (; i < n; i++) {
        y[i] = GGML_BF16_TO_FP32(x[i]);
    }
}

int ggml_cpu_has_avx(void) {
#if defined(__AVX__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx_vnni(void) {
#if defined(__AVXVNNI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx2(void) {
#if defined(__AVX2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512(void) {
#if defined(__AVX512F__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_vbmi(void) {
#if defined(__AVX512VBMI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_vnni(void) {
#if defined(__AVX512VNNI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_bf16(void) {
#if defined(__AVX512BF16__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_amx_int8(void) {
#if defined(__AMX_INT8__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_bmi2(void) {
#if defined(__BMI2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_fma(void) {
#if defined(__FMA__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_arm_fma(void) {
#if defined(__ARM_FEATURE_FMA)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_riscv_v(void) {
#if defined(__riscv_v_intrinsic)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_get_rvv_vlen(void) {
#if defined(__riscv) && defined(__riscv_v_intrinsic)
    return ggml_riscv_arch_features.rvv_vlen;
#else
    return 0;
#endif
}

int ggml_cpu_has_f16c(void) {
#if defined(__F16C__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_fp16_va(void) {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_wasm_simd(void) {
#if defined(__wasm_simd128__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_llamafile(void) {
#if defined(GGML_USE_LLAMAFILE)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sse3(void) {
#if defined(__SSE3__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_ssse3(void) {
#if defined(__SSSE3__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_vsx(void) {
#if defined(__POWER9_VECTOR__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_vxe(void) {
#if defined(__VXE__) || defined(__VXE2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_neon(void) {
#if defined(__ARM_ARCH) && defined(__ARM_NEON)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_dotprod(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_DOTPROD)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sve(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SVE)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_matmul_int8(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_MATMUL_INT8)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_get_sve_cnt(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SVE)
    return ggml_arm_arch_features.sve_cnt;
#else
    return 0;
#endif
}

int ggml_cpu_has_sme(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SME)
    return 1;
#else
    return 0;
#endif
}

void ggml_cpu_init(void) {
    // needed to initialize ggml_time
    {
        struct ggml_init_params params = { 0, NULL, false };
        struct ggml_context * ctx = ggml_init(params);
        ggml_free(ctx);
    }

    ggml_critical_section_start();

    static bool is_first_call = true;

    if (is_first_call) {
        // initialize GELU, Quick GELU, SILU and EXP F32 tables
        {
            const uint64_t t_start = ggml_time_us(); UNUSED(t_start);

            for (int i = 0; i < (1 << 16); ++i) {
                union {
                    uint16_t u16;
                    ggml_fp16_t fp16;
                } u = {i};
                float f = GGML_COMPUTE_FP16_TO_FP32(u.fp16);
                ggml_table_f32_f16[i] = f;
                ggml_table_gelu_f16[i] = GGML_CPU_FP32_TO_FP16(ggml_gelu_f32(f));
                ggml_table_gelu_quick_f16[i] = GGML_CPU_FP32_TO_FP16(ggml_gelu_quick_f32(f));
            }

            // initialize E8M0 half table (256 entries)
            for (int i = 0; i < (1 << 8); ++i) {
                ggml_table_f32_e8m0_half[i] = GGML_E8M0_TO_FP32_HALF(i);
            }

            // initialize UE4M3 table (256 entries)
            for (int i = 0; i < (1 << 8); ++i) {
                ggml_table_f32_ue4m3[i] = ggml_ue4m3_to_fp32(i);
            }

            const uint64_t t_end = ggml_time_us(); UNUSED(t_end);

            GGML_PRINT_DEBUG("%s: GELU, Quick GELU, SILU and EXP tables initialized in %f ms\n", __func__, (t_end - t_start)/1000.0);

#ifdef GGML_USE_OPENMP
            //if (!getenv("OMP_WAIT_POLICY")) {
            //    // set the wait policy to active, so that OpenMP threads don't sleep
            //    setenv("OMP_WAIT_POLICY", "active", 0)
            //}

            if (!getenv("KMP_BLOCKTIME")) {
                // set the time to wait before sleeping a thread
                // this is less aggressive than setting the wait policy to active, but should achieve similar results in most cases
#ifdef _WIN32
                _putenv_s("KMP_BLOCKTIME", "200"); // 200ms
#else
                setenv("KMP_BLOCKTIME", "200", 0); // 200ms
#endif
            }
#endif
        }

#if defined(__ARM_ARCH)
        ggml_init_arm_arch_features();
#endif

#if defined(__riscv)
        ggml_init_riscv_arch_features();
#endif

        {
            const char * env = getenv("GGML_CPU_DISABLE_FUSION");
            ggml_cpu_disable_fusion = (env != NULL && atoi(env) == 1);
        }

        {
            // OPT-71: GGML_CPU_DEP_BARRIER_ELIDE_STATS=1 prints elided/kept barrier counts at exit
            const char * env = getenv("GGML_CPU_DEP_BARRIER_ELIDE_STATS");
            if (env != NULL && atoi(env) == 1) {
                atexit(ggml_cpu_dbe_atexit);
            }
        }

        {
            const char * env = getenv("GGML_CPU_D1_MAX_K");
            if (env != NULL && *env != '\0') {
                ggml_cpu_d1_max_k = atoll(env);
            }
        }

        {
            // AK-CPU-ROUTER-BF16 (Wave 14A): default ON (O(1) 4-word check, >=1 MiB floor, mmap interleaved; =0 disables)
            const char * env = getenv("GGML_ROUTER_BF16");
            ggml_cpu_router_bf16 = ggml_c27r6_default_router_bf16(env);
            // =1: shadow only weights >= 1 MiB; =2, GGML_ROUTER_BF16_ALL=1 or GGML_ROUTER_BF16_MIN_BYTES=<n> lower/remove the floor
            const char * mb  = getenv("GGML_ROUTER_BF16_MIN_BYTES");
            const char * all = getenv("GGML_ROUTER_BF16_ALL");
            if (mb != NULL && mb[0] != '\0') {
                ggml_cpu_router_bf16_min_bytes = (size_t) strtoull(mb, NULL, 10);
            } else if ((env != NULL && atoi(env) >= 2) || (all != NULL && atoi(all) != 0)) {
                ggml_cpu_router_bf16_min_bytes = 0;
            }
            const char * vb = getenv("GGML_ROUTER_BF16_VERBOSE");
            ggml_cpu_router_bf16_verbose = (vb != NULL && atoi(vb) != 0);
            if (ggml_cpu_router_bf16 && ggml_cpu_router_bf16_verbose && getenv("GGML_ROUTER_BF16_QUIET") == NULL) {
                fprintf(stderr, "[router-bf16] ROUTER_BF16 enabled\n");
            }
        }

        {
            // AK-CPU-CONV-STATE-FWD: default ON (bit-identical); GGML_CONV_STATE_FWD=0 disables
            const char * env = getenv("GGML_CONV_STATE_FWD");
            ggml_cpu_conv_state_fwd = ggml_c27r6_default_conv_state_fwd(env);
            if (ggml_cpu_conv_state_fwd) {
                GGML_LOG_DEBUG("[conv-state-fwd] CONV_STATE_FWD enabled\n");
            }
        }

        {
            // AK-CPU-MOE-WSUM-FOLD: default ON (bit-identical, fp-contract=off, overlap-guarded);
            // set GGML_MOE_WSUM_FOLD=0 or GGML_CPU_MOE_WSUM_FOLD=0 to disable.
            ggml_cpu_moe_wsum_fold = ggml_c27r6_default_moe_wsum_fold(
                getenv("GGML_MOE_WSUM_FOLD"), getenv("GGML_CPU_MOE_WSUM_FOLD"));
            if (ggml_cpu_moe_wsum_fold && getenv("GGML_MOE_WSUM_FOLD_QUIET") == NULL &&
                getenv("GGML_CPU_MOE_WSUM_FOLD_QUIET") == NULL) {
                fprintf(stderr, "[moe-wsum-fold] MOE_WSUM_FOLD enabled\n");
            }
        }

        {
            // AK-Q38FN-CPU-GDNPROJ-FUSE: default OFF; =1 fuses adjacent single-row MUL_MATs sharing src1
            const char * env = getenv("GGML_Q38FN_GDNPROJ_FUSE");
            ggml_cpu_mm_sibling_fuse = (env != NULL && atoi(env) != 0);
        }

        {
            // INF-70 CHAMPION-1: tiny-op barrier elision, DEFAULT ON; set the var to 0 to disable
            const char * env = getenv("GGML_TINY_SOLO");
            ggml_cpu_tiny_solo = ((env == NULL || *env == '\0') ? true : (atoi(env) != 0)) && ggml_lever_enabled(GGML_LEVER_C2_BARRIER_ELISION);
            if (ggml_cpu_tiny_solo) { ggml_lever_record_fire(GGML_LEVER_C2_BARRIER_ELISION, 0); }

            const char * envs = getenv("GGML_CPU_SIBLING_GEMV");
            ggml_cpu_sibling_gemv = (envs == NULL || strcmp(envs, "0") != 0);   // OPT-4, default ON
            if (ggml_cpu_sibling_gemv) {
                fprintf(stderr, "[ggml-cpu] OPT-4 GGML_CPU_SIBLING_GEMV=1: sibling GEMV src1 quant cache ON\n");
            }

            const char * enve = getenv("GGML_EMPTY_SKIP");
            ggml_cpu_empty_skip = (enve == NULL || *enve == '\0') ? true : (atoi(enve) != 0);

            const char * envm = getenv("GGML_TINY_SOLO_MAX");
            if (envm != NULL) {
                const long long v = atoll(envm);
                if (v > 0) {
                    ggml_cpu_tiny_solo_max = (int64_t) v;
                }
            }

            // INF-70 SYNC-15: widen the solo predicate past batch 1 (default 1 = champion).
            const char * envr = getenv("GGML_TINY_SOLO_ROWS");
            if (envr != NULL) {
                const long long v = atoll(envr);
                if (v > 0) {
                    ggml_cpu_tiny_solo_rows = (int64_t) v;
                }
            }
            const char * envrm = getenv("GGML_TINY_SOLO_ROWS_MAX");
            if (envrm != NULL) {
                const long long v = atoll(envrm);
                if (v > 0) {
                    ggml_cpu_tiny_solo_rows_max = (int64_t) v;
                }
            }
        }

        is_first_call = false;
    }

    ggml_critical_section_end();
}

#ifdef GGML_CPU_PROF
// AKX-ALL-LB3.2a (2026-10-24): per-EVALUATION record of the INF-70 per-node profile.
//
// The INF-70 accumulators are summed over every accumulated graph evaluation of the process and dumped once at exit,
// so a llama-bench process that runs a 64k depth prefill, warmups and several (n_prompt, n_depth) tests cannot be
// split into its timed phases.  This keeps, per graph evaluation, the DELTA of the per-node wall/compute
// accumulators (thread 0, wall measured after the graph barrier, i.e. the critical path including barrier wait and
// straggler imbalance) together with the evaluation index `gi` (the same number the GGML_CPU_PROF_VERBOSE
// "[cpu_prof] graph_eval idx=" line prints) and CLOCK_MONOTONIC open/last-node timestamps (ggml_time_us).  A
// reader assigns evaluations to llama-bench's timed `prompt run` phases from the stderr order of those lines.
//
//   GGML_CPU_PROF_EVAL_FILE=<path>  enable (requires GGML_CPU_PROF); written ONCE at exit, nothing is written while
//                                   the process runs.  Without it this code returns at its first test.
//
// File format (tab separated):
//   S <key-hex> <n_nodes>                                      one per distinct graph topology (op+name sequence)
//   N <idx> <op> <name> <src0-name> <src1-name> <ne0> <ne1> <ne2> <ne3>   node table of the preceding S
//   E <gi> <acc> <key-hex> <n_nodes> <nth> <t_open_us> <t_last_us> <tot_wall_us> <tot_compute_us>
//   W <idx>:<wall_us>:<compute_us> ...                         nodes with a non-zero delta of the preceding E
//   T <truncated 0|1> <n_evals>                                trailer
// tot_wall_us includes INF-70 SYNC-2 solo runs, which are charged to no node index: solo = tot_wall - sum(W wall).
// Cost: thread 0, at graph start, one FNV-1a pass over the node names plus a copy of two uint64 arrays.
struct ggml_cpu_prof_eval_rec {
    uint64_t gi;
    int      acc;
    int      n_nodes;
    int      nth;
    uint64_t key;
    int64_t  t_open;
    int64_t  t_last;
    uint64_t tot_wall;
    uint64_t tot_comp;
    size_t   off;      // into ggml_cpu_prof_eval_buf, 2*n_nodes uint32 (wall, compute); SIZE_MAX = no node data
};
struct ggml_cpu_prof_eval_shape {
    uint64_t key;
    int      n_nodes;
    char *   text;     // pre-formatted N lines
};
static int                               ggml_cpu_prof_eval_state  = -1;  // -1 unknown, 0 off, 1 on
static struct ggml_cpu_prof_eval_rec *   ggml_cpu_prof_evals       = NULL;
static size_t                            ggml_cpu_prof_evals_n     = 0;
static size_t                            ggml_cpu_prof_evals_cap   = 0;
static uint32_t *                        ggml_cpu_prof_eval_buf    = NULL;
static size_t                            ggml_cpu_prof_eval_buf_n  = 0;
static size_t                            ggml_cpu_prof_eval_buf_cap = 0;
static uint64_t *                        ggml_cpu_prof_eval_prev_w = NULL;
static uint64_t *                        ggml_cpu_prof_eval_prev_c = NULL;
static int                               ggml_cpu_prof_eval_prev_cap = 0;
static uint64_t                          ggml_cpu_prof_eval_prev_tw = 0;
static uint64_t                          ggml_cpu_prof_eval_prev_tc = 0;
static int                               ggml_cpu_prof_eval_is_open = 0;
static int                               ggml_cpu_prof_eval_truncated = 0;
static struct ggml_cpu_prof_eval_shape * ggml_cpu_prof_eval_shapes = NULL;
static int                               ggml_cpu_prof_eval_shapes_n = 0;
#define GGML_CPU_PROF_EVAL_MAX_U32 ((size_t) 1 << 28)   // 1 GiB of node deltas, then stop recording (T line says so)

static uint64_t ggml_cpu_prof_eval_key(const struct ggml_cgraph * cgraph) {
    uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const struct ggml_tensor * nd = cgraph->nodes[i];
        h = (h ^ (uint64_t) (nd->op + 1)) * 1099511628211ULL;
        for (const char * c = nd->name; *c; c++) {
            h = (h ^ (uint64_t) (unsigned char) *c) * 1099511628211ULL;
        }
        h = (h ^ 0xffu) * 1099511628211ULL;
    }
    return h ^ (uint64_t) cgraph->n_nodes;
}

static void ggml_cpu_prof_eval_note_shape(const struct ggml_cgraph * cgraph, uint64_t key) {
    for (int i = 0; i < ggml_cpu_prof_eval_shapes_n; i++) {
        if (ggml_cpu_prof_eval_shapes[i].key == key) {
            return;
        }
    }
    struct ggml_cpu_prof_eval_shape * ns = (struct ggml_cpu_prof_eval_shape *) realloc(ggml_cpu_prof_eval_shapes,
        (size_t) (ggml_cpu_prof_eval_shapes_n + 1) * sizeof(struct ggml_cpu_prof_eval_shape));
    if (ns == NULL) {
        ggml_cpu_prof_eval_truncated = 1;
        return;
    }
    ggml_cpu_prof_eval_shapes = ns;
    const size_t per = 64 + 3*GGML_MAX_NAME + 4*24;
    char * text = (char *) malloc((size_t) cgraph->n_nodes * per + 1);
    if (text == NULL) {
        ggml_cpu_prof_eval_truncated = 1;
        return;
    }
    size_t len = 0;
    text[0] = '\0';
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const struct ggml_tensor * nd = cgraph->nodes[i];
        const int w = snprintf(text + len, per, "N\t%d\t%s\t%s\t%s\t%s\t%lld\t%lld\t%lld\t%lld\n", i,
                               ggml_op_name(nd->op), nd->name,
                               nd->src[0] ? nd->src[0]->name : "-", nd->src[1] ? nd->src[1]->name : "-",
                               (long long) nd->ne[0], (long long) nd->ne[1], (long long) nd->ne[2], (long long) nd->ne[3]);
        if (w > 0) {
            len += ((size_t) w < per) ? (size_t) w : per - 1;
        }
    }
    struct ggml_cpu_prof_eval_shape * s = &ggml_cpu_prof_eval_shapes[ggml_cpu_prof_eval_shapes_n++];
    s->key     = key;
    s->n_nodes = cgraph->n_nodes;
    s->text    = text;
}

static void ggml_cpu_prof_eval_close(void) {
    if (!ggml_cpu_prof_eval_is_open) {
        return;
    }
    ggml_cpu_prof_eval_is_open = 0;
    struct ggml_cpu_prof_eval_rec * r = &ggml_cpu_prof_evals[ggml_cpu_prof_evals_n - 1];
    r->t_last   = ggml_cpu_prof_eval_t_last;
    r->tot_wall = ggml_cpu_prof_total_wall_ns - ggml_cpu_prof_eval_prev_tw;
    r->tot_comp = ggml_cpu_prof_total_ns      - ggml_cpu_prof_eval_prev_tc;
    if (r->off != SIZE_MAX) {
        uint32_t * b = ggml_cpu_prof_eval_buf + r->off;
        for (int i = 0; i < r->n_nodes; i++) {
            const int in = i < ggml_cpu_prof_node_cap && i < ggml_cpu_prof_eval_prev_cap;
            b[2*i + 0] = in ? (uint32_t) (ggml_cpu_prof_node_wall_ns[i] - ggml_cpu_prof_eval_prev_w[i]) : 0;
            b[2*i + 1] = in ? (uint32_t) (ggml_cpu_prof_node_ns[i]      - ggml_cpu_prof_eval_prev_c[i]) : 0;
        }
    }
}

static void ggml_cpu_prof_eval_write(void) {
    ggml_cpu_prof_eval_close();
    const char * path = getenv("GGML_CPU_PROF_EVAL_FILE");
    if (path == NULL) {
        return;
    }
    FILE * f = fopen(path, "w");
    if (f == NULL) {
        fprintf(stderr, "[cpu_prof] could not open GGML_CPU_PROF_EVAL_FILE=%s\n", path);
        return;
    }
    fprintf(f, "# ggml-cpu-prof-eval/1 units=us clock=CLOCK_MONOTONIC\n");
    for (int i = 0; i < ggml_cpu_prof_eval_shapes_n; i++) {
        fprintf(f, "S\t%016llx\t%d\n", (unsigned long long) ggml_cpu_prof_eval_shapes[i].key, ggml_cpu_prof_eval_shapes[i].n_nodes);
        fputs(ggml_cpu_prof_eval_shapes[i].text, f);
    }
    for (size_t e = 0; e < ggml_cpu_prof_evals_n; e++) {
        const struct ggml_cpu_prof_eval_rec * r = &ggml_cpu_prof_evals[e];
        fprintf(f, "E\t%llu\t%d\t%016llx\t%d\t%d\t%lld\t%lld\t%llu\t%llu\n", (unsigned long long) r->gi, r->acc,
                (unsigned long long) r->key, r->n_nodes, r->nth, (long long) r->t_open, (long long) r->t_last,
                (unsigned long long) r->tot_wall, (unsigned long long) r->tot_comp);
        if (r->off != SIZE_MAX) {
            fputs("W", f);
            const uint32_t * b = ggml_cpu_prof_eval_buf + r->off;
            for (int i = 0; i < r->n_nodes; i++) {
                if (b[2*i] != 0 || b[2*i + 1] != 0) {
                    fprintf(f, "\t%d:%u:%u", i, b[2*i], b[2*i + 1]);
                }
            }
            fputs("\n", f);
        }
    }
    fprintf(f, "T\t%d\t%llu\n", ggml_cpu_prof_eval_truncated, (unsigned long long) ggml_cpu_prof_evals_n);
    fclose(f);
    fprintf(stderr, "[cpu_prof] wrote %s (%llu evals)\n", path, (unsigned long long) ggml_cpu_prof_evals_n);
}

// thread 0, at graph start, right after the INF-70 setup (so the node accumulators already cover n_nodes when acc)
static void ggml_cpu_prof_eval_open(const struct ggml_cgraph * cgraph, uint64_t gi, int nth, int acc) {
    if (ggml_cpu_prof_eval_state < 0) {
        ggml_cpu_prof_eval_state = getenv("GGML_CPU_PROF_EVAL_FILE") != NULL ? 1 : 0;
        if (ggml_cpu_prof_eval_state) {
            atexit(ggml_cpu_prof_eval_write);
        }
    }
    if (ggml_cpu_prof_eval_state == 0) {
        return;
    }
    ggml_cpu_prof_eval_close();
    const int64_t t_open = ggml_time_us();
    if (ggml_cpu_prof_eval_truncated) {
        return;
    }
    if (ggml_cpu_prof_evals_n == ggml_cpu_prof_evals_cap) {
        const size_t cap = ggml_cpu_prof_evals_cap ? 2*ggml_cpu_prof_evals_cap : 1024;
        struct ggml_cpu_prof_eval_rec * ne = (struct ggml_cpu_prof_eval_rec *) realloc(ggml_cpu_prof_evals, cap*sizeof(*ne));
        if (ne == NULL) {
            ggml_cpu_prof_eval_truncated = 1;
            return;
        }
        ggml_cpu_prof_evals     = ne;
        ggml_cpu_prof_evals_cap = cap;
    }
    const uint64_t key = ggml_cpu_prof_eval_key(cgraph);
    ggml_cpu_prof_eval_note_shape(cgraph, key);
    struct ggml_cpu_prof_eval_rec * r = &ggml_cpu_prof_evals[ggml_cpu_prof_evals_n];
    r->gi = gi; r->acc = acc; r->n_nodes = cgraph->n_nodes; r->nth = nth; r->key = key;
    r->t_open = t_open; r->t_last = t_open; r->tot_wall = 0; r->tot_comp = 0; r->off = SIZE_MAX;
    if (acc && cgraph->n_nodes <= ggml_cpu_prof_node_cap) {
        const size_t need = 2*(size_t) cgraph->n_nodes;
        if (ggml_cpu_prof_eval_buf_n + need > GGML_CPU_PROF_EVAL_MAX_U32) {
            ggml_cpu_prof_eval_truncated = 1;
            return;
        }
        if (ggml_cpu_prof_eval_buf_n + need > ggml_cpu_prof_eval_buf_cap) {
            size_t cap = ggml_cpu_prof_eval_buf_cap ? 2*ggml_cpu_prof_eval_buf_cap : ((size_t) 1 << 22);
            while (cap < ggml_cpu_prof_eval_buf_n + need) {
                cap *= 2;
            }
            uint32_t * nb = (uint32_t *) realloc(ggml_cpu_prof_eval_buf, cap*sizeof(uint32_t));
            if (nb == NULL) {
                ggml_cpu_prof_eval_truncated = 1;
                return;
            }
            ggml_cpu_prof_eval_buf     = nb;
            ggml_cpu_prof_eval_buf_cap = cap;
        }
        if (ggml_cpu_prof_eval_prev_cap < ggml_cpu_prof_node_cap) {
            uint64_t * pw = (uint64_t *) realloc(ggml_cpu_prof_eval_prev_w, (size_t) ggml_cpu_prof_node_cap*sizeof(uint64_t));
            uint64_t * pc = pw ? (uint64_t *) realloc(ggml_cpu_prof_eval_prev_c, (size_t) ggml_cpu_prof_node_cap*sizeof(uint64_t)) : NULL;
            if (pw) {
                ggml_cpu_prof_eval_prev_w = pw;
            }
            if (pw == NULL || pc == NULL) {
                ggml_cpu_prof_eval_truncated = 1;
                return;
            }
            ggml_cpu_prof_eval_prev_c   = pc;
            ggml_cpu_prof_eval_prev_cap = ggml_cpu_prof_node_cap;
        }
        memcpy(ggml_cpu_prof_eval_prev_w, ggml_cpu_prof_node_wall_ns, (size_t) cgraph->n_nodes*sizeof(uint64_t));
        memcpy(ggml_cpu_prof_eval_prev_c, ggml_cpu_prof_node_ns,      (size_t) cgraph->n_nodes*sizeof(uint64_t));
        r->off = ggml_cpu_prof_eval_buf_n;
        ggml_cpu_prof_eval_buf_n += need;
    }
    ggml_cpu_prof_eval_prev_tw = ggml_cpu_prof_total_wall_ns;
    ggml_cpu_prof_eval_prev_tc = ggml_cpu_prof_total_ns;
    ggml_cpu_prof_eval_t_last  = t_open;
    ggml_cpu_prof_evals_n++;
    ggml_cpu_prof_eval_is_open = 1;
}
#endif // GGML_CPU_PROF
