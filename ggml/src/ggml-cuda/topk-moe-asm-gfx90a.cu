// AK-ASM-H11: topk-moe fusion fast path on gfx90a via the retargeted AITER topksoftmax asm kernels.
//
// What the kernel computes (AITER csrc/py_itfs_cu/asm_topksoftmax.cu, hsa/gfx942/topksoftmax/topksoftmax.csv):
//   for every token row t of fp32 logits [T, E]: p = softmax(logits[t]); the k largest p by value -> ids[t, 0:k]
//   (int32) and weights[t, 0:k] (fp32), optionally renormalized to sum 1. Rows are written at t * out_stride bytes
//   for BOTH outputs. Kernarg blob: 8 x 16-byte slots (pointer + p2 / uint32 + p3), 128 bytes, matching the
//   code objects' .kernarg_segment_size. Block 256 (4 wave64), grid ceil(T / 4) ("4x" = 4 tokens per workgroup).
//
// ggml's fused topk-moe node (ggml-cuda.cu ggml_cuda_topk_moe_fusion, softmax branch) maps onto it when:
//   - no prob bias, no scale (or scale == 1), not sigmoid / sqrt-softplus / delayed softmax;
//   - with norm: ggml divides by clamp(sum, clamp_min). The top-k sum of a softmax is >= k / E, so the clamp is
//     inactive whenever clamp_min <= k / E (llama.cpp uses 6.1e-5) and the asm renormalize is the same op.
//   - ids is the argsort node viewed to k columns: row stride E * 4, while weights is contiguous (row stride k * 4).
//     One row (decode): the stride is never used, both are written in place. More rows: weights in place, ids into a
//     pool scratch [T, k] then one strided D2D copy into the argsort rows.
//
// Env:
//   GGML_HIP_TOPK_ASM=0       disable the fast path at run time (default: enabled when compiled in)
//   GGML_HIP_TOPK_FUSED_W32Q=0  run asm + topk_asm_unique_ids for every row count (default: up to 32 rows of
//                             128 / 256 experts run k_topk_moe_fused_w32q, same arithmetic, one launch)
//   GGML_HIP_TOPK_ASM_LOG=1   log every fast-path call (default: one line at first use, one per new reject reason)
//
// Graph capture: hipModuleLaunchKernel is captured and replayed correctly on ROCm 6.2 (AK-ASM-T0). Code objects are
// loaded lazily outside capture (graph warmup runs the graph uncaptured first); while capturing with nothing loaded
// the call falls back.

#include "topk-moe.cuh"
#include "topk-moe-asm-gfx90a.cuh"

#ifdef GGML_CUDA_TOPK_ASM_GFX90A_AVAILABLE

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>

extern "C" {
#define TOPK_ASM_BLOB(v)                                   \
    extern const unsigned char ggml_hip_topk_asm_##v[];   \
    extern const char          ggml_hip_topk_asm_##v##_sha256[];
TOPK_ASM_BLOB(4x128x4)
TOPK_ASM_BLOB(4x128x6)
TOPK_ASM_BLOB(4x128x8)
TOPK_ASM_BLOB(4x256x6)
TOPK_ASM_BLOB(4x256x8)
TOPK_ASM_BLOB(4x384x8)
TOPK_ASM_BLOB(4x640x8)
#undef TOPK_ASM_BLOB
}

namespace {

constexpr int    TOPK_ASM_SUBM  = 4;    // tokens per workgroup of the "4x" kernels
constexpr int    TOPK_ASM_BLOCK = 256;  // asm_topksoftmax.cu: bdx = 256 (4 wv64)
constexpr size_t TOPK_ASM_KARGS = 128;  // .kernarg_segment_size

struct topk_asm_variant {
    int                   n_expert;
    int                   k;
    const char *          sym;
    const unsigned char * image;
    const char *          sha;
};

#define TOPK_ASM_V(E, K) { E, K, "_ZN5aiter19topksoftmax_4x" #E "x" #K "E", \
                           ggml_hip_topk_asm_4x##E##x##K, ggml_hip_topk_asm_4x##E##x##K##_sha256 }
const topk_asm_variant k_variants[] = {
    TOPK_ASM_V(128, 4), TOPK_ASM_V(128, 6), TOPK_ASM_V(128, 8), TOPK_ASM_V(256, 6),
    TOPK_ASM_V(256, 8), TOPK_ASM_V(384, 8), TOPK_ASM_V(640, 8),
};
#undef TOPK_ASM_V
constexpr int N_VARIANTS = (int) (sizeof(k_variants) / sizeof(k_variants[0]));

struct __attribute__((packed)) topk_asm_args {
    void *   ptr_T;  uint64_t _p0;   // ids    int32 [T, k] at out_stride
    void *   ptr_W;  uint64_t _p1;   // weights fp32 [T, k] at out_stride
    const void * ptr_A; uint64_t _p2; // logits fp32 [T, E] contiguous
    uint32_t batch;       uint32_t _p3[3];
    uint32_t expert;      uint32_t _p4[3];
    uint32_t topk;        uint32_t _p5[3];
    uint32_t renormalize; uint32_t _p6[3];
    uint32_t out_stride;  uint32_t _p7[3];  // bytes
};
static_assert(sizeof(topk_asm_args) == TOPK_ASM_KARGS, "topksoftmax kernarg size");

bool topk_asm_env_flag(const char * name, bool def) {
    const char * e = getenv(name);
    return e ? atoi(e) != 0 : def;
}

bool topk_asm_enabled() {
    static const bool v = topk_asm_env_flag("GGML_HIP_TOPK_ASM", true);
    return v;
}

bool topk_asm_log_all() {
    static const bool v = topk_asm_env_flag("GGML_HIP_TOPK_ASM_LOG", false);
    return v;
}

std::atomic<uint64_t> g_topk_asm_n_calls{0};

struct topk_asm_module {
    std::once_flag    once;
    std::atomic<bool> done{false};
    bool              ok = false;
    hipModule_t       mod[N_VARIANTS] = {};
    hipFunction_t     fn[N_VARIANTS]  = {};
};

topk_asm_module g_modules[GGML_CUDA_MAX_DEVICES];

bool topk_asm_load(int device) {
    topk_asm_module & m = g_modules[device];
    std::call_once(m.once, [&] {
        bool ok = true;
        for (int i = 0; i < N_VARIANTS && ok; ++i) {
            hipError_t err = hipModuleLoadData(&m.mod[i], k_variants[i].image);
            if (err == hipSuccess) {
                err = hipModuleGetFunction(&m.fn[i], m.mod[i], k_variants[i].sym);
            }
            if (err != hipSuccess) {
                GGML_LOG_WARN("%s: device %d: loading %s failed: %s; topk-moe keeps the existing kernel\n",
                              __func__, device, k_variants[i].sym, hipGetErrorString(err));
                (void) hipGetLastError();
                ok = false;
            }
        }
        if (!ok) {
            for (int i = 0; i < N_VARIANTS; ++i) {
                if (m.mod[i] != nullptr) {
                    (void) hipModuleUnload(m.mod[i]);
                }
                m.mod[i] = nullptr;
                m.fn[i]  = nullptr;
            }
        } else {
            GGML_LOG_INFO("%s: device %d: loaded %d topksoftmax code objects (4x256x8 sha256 %s)\n",
                          __func__, device, N_VARIANTS, ggml_hip_topk_asm_4x256x8_sha256);
        }
        m.ok = ok;
        m.done.store(true, std::memory_order_release);
    });
    return m.ok;
}

void topk_asm_log_reject(const char * why, const ggml_tensor * logits, int k) {
    static std::mutex    mtx;
    static const char *  seen[16] = {};
    static int           n_seen   = 0;
    std::lock_guard<std::mutex> lock(mtx);
    if (!topk_asm_log_all()) {
        for (int i = 0; i < n_seen; ++i) {
            if (seen[i] == why) {
                return;
            }
        }
        if (n_seen < 16) {
            seen[n_seen++] = why;
        }
    }
    GGML_LOG_INFO("ggml_cuda_topk_asm: fallback (%s) logits=[%lld,%lld] k=%d\n", why, (long long) logits->ne[0],
                  (long long) logits->ne[1], k);
}

} // namespace

uint64_t ggml_cuda_topk_moe_asm_gfx90a_n_calls() {
    return g_topk_asm_n_calls.load(std::memory_order_relaxed);
}

// AK-ASM-H11-UNIQ-FIX: the asm picks by value equality with the row max (ff1 over v_cmp_eq), so a NaN row (all -inf
// logits -> softmax NaN) matches no lane and every round falls through to the last index (ids 127,127,... / 255 x 8).
// The code objects cannot take a compare fix, so this pass enforces the HIP kernel's contract on the asm output: k
// distinct ids in [0, n_expert) for more than one row. A row that already satisfies it (every finite row) is copied unchanged; in a bad row
// the first occurrence of each valid id is kept and every duplicate / out-of-range slot takes the lowest unused index
// in ascending order (the CPU argsort order for an all-tie row). One thread per row; it replaces the strided D2D copy
// for more rows, so it adds no launch there.
static __global__ void topk_asm_unique_ids(const int32_t * src, const int64_t src_stride, int32_t * dst,
                                           const int64_t dst_stride, const int n_rows, const int k, const int n_expert) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_rows) {
        return;
    }
    int32_t v[16];
    bool    bad = false;
    for (int j = 0; j < k; ++j) {
        v[j] = src[row * src_stride + j];
        bool keep = v[j] >= 0 && v[j] < n_expert;
        for (int i = 0; keep && i < j; ++i) {
            keep = v[i] != v[j];
        }
        if (!keep) {
            v[j] = -1;
            bad  = true;
        }
    }
    if (bad) {
        int next = 0;
        for (int j = 0; j < k; ++j) {
            if (v[j] >= 0) {
                continue;
            }
            for (;; ++next) {
                bool used = false;
                for (int i = 0; i < k; ++i) {
                    used |= v[i] == next;
                }
                if (!used) {
                    break;
                }
            }
            v[j] = next++;
        }
    }
    for (int j = 0; j < k; ++j) {
        dst[row * dst_stride + j] = v[j];
    }
}

// Wave 32Q: asm topksoftmax + topk_asm_unique_ids in one launch, one wave64 per row, registers only.
//
// The outputs must be the asm's bits, so this repeats the asm's arithmetic. topk_moe_wave64 (and Wave 31E) round
// differently: they subtract the row max, call expf, divide, and keep denormals.
//   - e = v_exp_f32(x * 0x3fb8aa3b): no max subtraction, no expf range reduction;
//   - row sum: lane l adds experts l, l + 64, ... in that order, then an ascending 1, 2, 4, ..., 32 tree;
//   - p = e * v_rcp_f32(sum), w = p * v_rcp_f32(p_0 + p_1 + ...) added in rank order: raw rcp, not a division;
//   - MODE as in the .co descriptor: f32 denormals flushed, IEEE and DX10_CLAMP off (HIP kernels start with all on).
// All f32 arithmetic is inline asm on bit patterns, so compiler flags cannot contract, reorder or canonicalize it.
// Rank order is (p desc, expert asc); a picked expert becomes +0, also as in the asm. While the round max is > 0 every
// pick is therefore new. Otherwise (p underflow, NaN row) the asm repeats ids, and the cold branch applies the
// topk_asm_unique_ids rule.
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx90a__)
// DPP reads need 2 wait states after the VALU write. The last lane ends up with the reduction of all 64 lanes.
#define TOPK_W32Q_REDUCE(op, t, src)                                                  \
    "s_nop 1\n\t" op " " t ", " src ", " src " quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t" \
    "s_nop 1\n\t" op " " t ", " t ", " t " quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"     \
    "s_nop 1\n\t" op " " t ", " t ", " t " row_shr:4 row_mask:0xf bank_mask:0xf\n\t"               \
    "s_nop 1\n\t" op " " t ", " t ", " t " row_shr:8 row_mask:0xf bank_mask:0xf\n\t"               \
    "s_nop 1\n\t" op " " t ", " t ", " t " row_bcast:15 row_mask:0xf bank_mask:0xf\n\t"            \
    "s_nop 1\n\t" op " " t ", " t ", " t " row_bcast:31 row_mask:0xf bank_mask:0xf\n\t"            \
    "s_nop 0\n\t"

static __device__ __forceinline__ uint32_t topk_w32q_exp(uint32_t x) {
    asm volatile("v_mul_f32_e32 %0, 0x3fb8aa3b, %0\n\tv_exp_f32_e32 %0, %0\n\ts_nop 0" : "+v"(x));
    return x;
}

static __device__ __forceinline__ uint32_t topk_w32q_add(uint32_t a, const uint32_t b) {
    asm volatile("v_add_f32_e32 %0, %0, %1" : "+v"(a) : "v"(b));
    return a;
}

static __device__ __forceinline__ uint32_t topk_w32q_mul(uint32_t a, const uint32_t b) {
    asm volatile("v_mul_f32_e32 %0, %0, %1" : "+v"(a) : "v"(b));
    return a;
}

static __device__ __forceinline__ uint32_t topk_w32q_rcp(const uint32_t a) {
    uint32_t r;
    asm volatile("v_rcp_f32_e32 %0, %1\n\ts_nop 0" : "=v"(r) : "v"(a));
    return r;
}

// SALU pick: s_ff1 gives -1 for an empty mask, so the unsigned min is the lowest matching expert, or ~0 without a match
// (then no register is cleared and the id is n_expert - 1, as in the asm).
#define TOPK_W32Q_FF1(eq, base) "s_ff1_i32_b64 %[t], " eq "\n\ts_or_b32 %[t], %[t], " base "\n\ts_min_u32 %[e], %[e], %[t]\n\t"
#define TOPK_W32Q_CLEAR(p, i)                                                                  \
    "s_cmp_eq_u32 %[t], " i "\n\ts_cselect_b64 %[c], %[bit], 0\n\t"                            \
    "v_cndmask_b32_e64 " p ", " p ", 0, %[c]\n\t"

#endif

template <int n_expert, int k>
__launch_bounds__(64, 1)
static __global__ void k_topk_moe_fused_w32q(const uint32_t * logits, uint32_t * weights, int32_t * ids,
                                             const int renormalize) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx90a__)
    static_assert(n_expert == 128 || n_expert == 256, "2 or 4 experts per lane");
    static_assert(k <= 8, "k <= 8");
    constexpr int EPT = n_expert / 64;

    const int row  = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    logits  += (int64_t) n_expert * row;
    weights += (int64_t) k * row;
    ids     += (int64_t) n_expert * row;

    // the whole row is in registers before anything is written: for one row the outputs may overlap the logits
    uint32_t p[EPT];
#pragma unroll
    for (int i = 0; i < EPT; ++i) {
        p[i] = logits[i * 64 + lane];
    }

    // MODE[9:4] = IEEE 0, DX10_CLAMP 0, denorm_16_64 3, denorm_32 0. No compiler-generated f32 op follows.
    asm volatile("s_setreg_imm32_b32 hwreg(HW_REG_MODE, 4, 6), 0xc\n\ts_nop 1");

#pragma unroll
    for (int i = 0; i < EPT; ++i) {
        p[i] = topk_w32q_exp(p[i]);
    }
    uint32_t part = 0;
#pragma unroll
    for (int i = 0; i < EPT; ++i) {
        part = topk_w32q_add(part, p[i]);
    }
    uint32_t sum;
    uint32_t tmp;
    asm volatile(TOPK_W32Q_REDUCE("v_add_f32_dpp", "%1", "%2") "v_readlane_b32 %0, %1, 63"
                 : "=s"(sum), "=&v"(tmp) : "v"(part));
    const uint32_t inv = topk_w32q_rcp(sum);
#pragma unroll
    for (int i = 0; i < EPT; ++i) {
        p[i] = topk_w32q_mul(p[i], inv);
    }

    uint32_t w      = 0;   // lane r = p of rank r
    uint32_t out_id = 0;   // lane r = expert of rank r
    uint32_t w_sum  = 0;
    uint32_t m      = 0;   // max of the current round, the same in every lane
#pragma unroll
    for (int r = 0; r < k; ++r) {
        uint32_t h;
        if constexpr (EPT == 4) {
            asm volatile("v_max_f32_e32 %0, %1, %2\n\tv_max3_f32 %0, %0, %3, %4"
                         : "=&v"(h) : "v"(p[0]), "v"(p[1]), "v"(p[2]), "v"(p[3]));
        } else {
            asm volatile("v_max_f32_e32 %0, %1, %2" : "=v"(h) : "v"(p[0]), "v"(p[1]));
        }
        uint32_t e, t;
        uint64_t c, bit;
        asm volatile(TOPK_W32Q_REDUCE("v_max_f32_dpp", "%[v]", "%[h]")
                     "v_readlane_b32 %[m], %[v], 63\n\t"
                     "v_add_f32_e32 %[ws], %[m], %[ws]\n\t"
                     "v_writelane_b32 %[w], %[m], %[r]"
                     : [m] "=&s"(m), [v] "=&v"(tmp), [ws] "+&v"(w_sum), [w] "+&v"(w)
                     : [h] "v"(h), [r] "n"(r));
        if constexpr (EPT == 4) {
            uint64_t c1, c2;
            asm volatile("v_cmp_eq_f32_e64 %[c], %[m], %[p0]\n\t"
                         "v_cmp_eq_f32_e64 %[c1], %[m], %[p1]\n\t"
                         "v_cmp_eq_f32_e64 %[c2], %[m], %[p2]\n\t"
                         "v_cmp_eq_f32_e64 %[bit], %[m], %[p3]\n\t"
                         "s_ff1_i32_b64 %[e], %[c]\n\t"
                         TOPK_W32Q_FF1("%[c1]", "64") TOPK_W32Q_FF1("%[c2]", "0x80") TOPK_W32Q_FF1("%[bit]", "0xc0")
                         "s_lshl_b64 %[bit], 1, %[e]\n\t"
                         "s_lshr_b32 %[t], %[e], 6\n\t"
                         TOPK_W32Q_CLEAR("%[p0]", "0") TOPK_W32Q_CLEAR("%[p1]", "1")
                         TOPK_W32Q_CLEAR("%[p2]", "2") TOPK_W32Q_CLEAR("%[p3]", "3")
                         "s_min_u32 %[e], %[e], 0xff\n\t"
                         "v_writelane_b32 %[id], %[e], %[r]"
                         : [p0] "+&v"(p[0]), [p1] "+&v"(p[1]), [p2] "+&v"(p[2]), [p3] "+&v"(p[3]), [id] "+&v"(out_id),
                           [e] "=&s"(e), [t] "=&s"(t), [c] "=&s"(c), [c1] "=&s"(c1), [c2] "=&s"(c2), [bit] "=&s"(bit)
                         : [m] "s"(m), [r] "n"(r) : "scc");
        } else {
            asm volatile("v_cmp_eq_f32_e64 %[c], %[m], %[p0]\n\t"
                         "v_cmp_eq_f32_e64 %[bit], %[m], %[p1]\n\t"
                         "s_ff1_i32_b64 %[e], %[c]\n\t"
                         TOPK_W32Q_FF1("%[bit]", "64")
                         "s_lshl_b64 %[bit], 1, %[e]\n\t"
                         "s_lshr_b32 %[t], %[e], 6\n\t"
                         TOPK_W32Q_CLEAR("%[p0]", "0") TOPK_W32Q_CLEAR("%[p1]", "1")
                         "s_min_u32 %[e], %[e], 0x7f\n\t"
                         "v_writelane_b32 %[id], %[e], %[r]"
                         : [p0] "+&v"(p[0]), [p1] "+&v"(p[1]), [id] "+&v"(out_id),
                           [e] "=&s"(e), [t] "=&s"(t), [c] "=&s"(c), [bit] "=&s"(bit)
                         : [m] "s"(m), [r] "n"(r) : "scc");
        }
    }

    // The round maxima never increase, so a last one in (0, +inf] means k distinct picks.
    if (__builtin_expect(__builtin_amdgcn_readfirstlane(m) - 1u >= 0x7f800000u, 0)) {
        uint32_t id[k];
        uint32_t keep = 0;
        uint32_t used = 0;  // at most 8 ids are in use, so the free ones needed are all below 16
#pragma unroll
        for (int j = 0; j < k; ++j) {
            id[j] = __builtin_amdgcn_readlane(out_id, j);
            bool first = true;
#pragma unroll
            for (int i = 0; i < j; ++i) {
                first = first && id[i] != id[j];
            }
            if (first) {
                keep |= 1u << j;
                used |= id[j] < 32 ? 1u << id[j] : 0u;
            }
        }
#pragma unroll
        for (int j = 0; j < k; ++j) {
            if (!((keep >> j) & 1u)) {
                id[j] = __builtin_ctz(~used);
                used |= used + 1u;
            }
            out_id = lane == j ? id[j] : out_id;
        }
    }

    if (renormalize) {
        w = topk_w32q_mul(w, topk_w32q_rcp(w_sum));
    }
    if (lane < k) {
        ids[lane]     = (int32_t) out_id;
        weights[lane] = w;
    }
#else
    GGML_UNUSED_VARS(logits, weights, ids, renormalize);
    NO_DEVICE_CODE;
#endif
}

static bool topk_fused_w32q_enabled() {
    static const bool v = topk_asm_env_flag("GGML_HIP_TOPK_FUSED_W32Q", true);
    return v;
}

// Returns false, with nothing enqueued, for a shape it does not cover.
static bool topk_fused_w32q_launch(const ggml_tensor * logits, ggml_tensor * weights, ggml_tensor * ids,
                                   const int n_expert, const int k, const int n_rows, const bool renormalize,
                                   cudaStream_t stream) {
    constexpr int MAX_ROWS = 32;
    if (!topk_fused_w32q_enabled() || n_rows > MAX_ROWS) {
        return false;
    }
#define TOPK_W32Q_CASE(E, K)                                                                                     \
    if (n_expert == E && k == K) {                                                                               \
        k_topk_moe_fused_w32q<E, K><<<(unsigned) n_rows, 64, 0, stream>>>(                                       \
            (const uint32_t *) logits->data, (uint32_t *) weights->data, (int32_t *) ids->data, renormalize);    \
        CUDA_CHECK(cudaGetLastError());                                                                          \
        return true;                                                                                             \
    }
    TOPK_W32Q_CASE(256, 8)
    TOPK_W32Q_CASE(256, 6)
    TOPK_W32Q_CASE(128, 8)
    TOPK_W32Q_CASE(128, 6)
    TOPK_W32Q_CASE(128, 4)
#undef TOPK_W32Q_CASE
    return false;
}

bool ggml_cuda_topk_moe_asm_gfx90a_try(ggml_backend_cuda_context & ctx,
                                       const ggml_tensor *         logits,
                                       ggml_tensor *               weights,
                                       ggml_tensor *               ids,
                                       const ggml_tensor *         clamp,
                                       const ggml_tensor *         scale,
                                       const ggml_tensor *         bias,
                                       const ggml_cuda_topk_moe_args & args) {
    if (!topk_asm_enabled()) {
        return false;
    }
    const int device = ctx.device;
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || ggml_cuda_info().devices[device].cc != GGML_CUDA_CC_CDNA2) {
        return false;
    }

    const int64_t n_expert = logits->ne[0];
    const int64_t n_rows   = logits->ne[1];
    const int     k        = (int) weights->ne[1];

#define TOPK_ASM_REQUIRE(cond, why) do { if (!(cond)) { topk_asm_log_reject(why, logits, k); return false; } } while (0)
    TOPK_ASM_REQUIRE(args.softmax && !args.sigmoid && !args.sqrt_softplus && !args.delayed_softmax, "gating not plain softmax");
    TOPK_ASM_REQUIRE(!args.prob_bias && bias == nullptr, "prob bias");
    TOPK_ASM_REQUIRE(!args.norm_eps, "norm eps");
    TOPK_ASM_REQUIRE(scale == nullptr || ggml_get_op_params_f32(scale, 0) == 1.0f, "weight scale != 1");
    TOPK_ASM_REQUIRE(logits->type == GGML_TYPE_F32 && ggml_is_contiguous(logits), "logits not contiguous f32");
    TOPK_ASM_REQUIRE(ggml_nrows(logits) == n_rows, "logits not 2-D");
    TOPK_ASM_REQUIRE(weights->type == GGML_TYPE_F32 && ggml_is_contiguous(weights) &&
                     ggml_nelements(weights) == (int64_t) k * n_rows, "weights not contiguous f32 [k, rows]");
    TOPK_ASM_REQUIRE(ids->nb[0] == sizeof(int32_t) && ids->nb[1] == (size_t) n_expert * sizeof(int32_t), "ids layout");
    TOPK_ASM_REQUIRE(n_rows > 0 && n_rows < (1ll << 28), "row count");
    if (clamp != nullptr) {
        TOPK_ASM_REQUIRE(ggml_get_op_params_f32(clamp, 0) <= (float) k / (float) n_expert, "norm clamp may be active");
    }
    int vi = -1;
    for (int i = 0; i < N_VARIANTS; ++i) {
        if (k_variants[i].n_expert == n_expert && k_variants[i].k == k) {
            vi = i;
        }
    }
    TOPK_ASM_REQUIRE(vi >= 0, "no code object for (n_expert, k)");

    cudaStream_t stream = ctx.stream();
    topk_asm_module & m = g_modules[device];
    if (!m.done.load(std::memory_order_acquire)) {
        hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
        TOPK_ASM_REQUIRE(hipStreamIsCapturing(stream, &st) == hipSuccess && st == hipStreamCaptureStatusNone,
                         "code objects not loaded yet and the stream is capturing");
    }
    TOPK_ASM_REQUIRE(topk_asm_load(device), "code objects failed to load");
#undef TOPK_ASM_REQUIRE

    // After the code-object load on purpose: a later large batch may be the first one inside a graph capture, where the
    // modules can no longer be loaded and it would fall back to a kernel with different rounding.
    if (topk_fused_w32q_launch(logits, weights, ids, (int) n_expert, k, (int) n_rows, clamp != nullptr, stream)) {
        const uint64_t n = g_topk_asm_n_calls.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n == 1 || topk_asm_log_all()) {
            GGML_LOG_INFO("ggml_cuda_topk_asm: k_topk_moe_fused_w32q ran (call %llu) n_expert=%d k=%d rows=%d norm=%d\n",
                          (unsigned long long) n, (int) n_expert, k, (int) n_rows, clamp != nullptr ? 1 : 0);
        }
        return true;
    }

    // one row: write ids in place (the stride is never applied); more rows: ids via scratch + strided copy
    ggml_cuda_pool_alloc<int32_t> ids_tmp(ctx.pool());
    int32_t * ids_out = (int32_t *) ids->data;
    if (n_rows > 1) {
        ids_out = ids_tmp.alloc(n_rows * k);
    }

    topk_asm_args a;
    memset(&a, 0, sizeof(a));
    a.ptr_T       = ids_out;
    a.ptr_W       = weights->data;
    a.ptr_A       = logits->data;
    a.batch       = (uint32_t) n_rows;
    a.expert      = (uint32_t) n_expert;
    a.topk        = (uint32_t) k;
    a.renormalize = clamp != nullptr ? 1u : 0u;
    a.out_stride  = (uint32_t) (k * sizeof(float));

    size_t arg_size = TOPK_ASM_KARGS;
    void * config[] = {
        HIP_LAUNCH_PARAM_BUFFER_POINTER, &a,
        HIP_LAUNCH_PARAM_BUFFER_SIZE,    &arg_size,
        HIP_LAUNCH_PARAM_END,
    };
    const unsigned gdx = (unsigned) ((n_rows + TOPK_ASM_SUBM - 1) / TOPK_ASM_SUBM);
    const hipError_t err = hipModuleLaunchKernel(m.fn[vi], gdx, 1, 1, TOPK_ASM_BLOCK, 1, 1, 0, stream, nullptr, config);
    if (err != hipSuccess) {
        GGML_LOG_WARN("ggml_cuda_topk_asm: hipModuleLaunchKernel failed: %s\n", hipGetErrorString(err));
        (void) hipGetLastError();
        return false; // nothing written yet
    }
    if (n_rows > 1) {
        // unique-id pass (see topk_asm_unique_ids): scratch -> strided ids rows, in place of the strided D2D copy.
        // One row (decode) is left to the asm alone: an extra launch there cost 3.3% A3B decode (row
        // ak-h11-uniqfix-gpu-20261121-r3, ratio 0.967), and the only one-row failure is an all-NaN router row, which
        // means the model state is already NaN. Kept as a documented gap; GGML_HIP_TOPK_ASM=0 closes it.
        const int threads = 64;
        topk_asm_unique_ids<<<(unsigned) ((n_rows + threads - 1) / threads), threads, 0, stream>>>(
            ids_out, k, (int32_t *) ids->data, (int64_t) (ids->nb[1] / sizeof(int32_t)), (int) n_rows, k, (int) n_expert);
        CUDA_CHECK(cudaGetLastError());
    }

    const uint64_t n = g_topk_asm_n_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n == 1 || topk_asm_log_all()) {
        GGML_LOG_INFO("ggml_cuda_topk_asm: gfx90a topksoftmax asm path ran (call %llu) %s rows=%lld norm=%d\n",
                      (unsigned long long) n, k_variants[vi].sym, (long long) n_rows, clamp != nullptr ? 1 : 0);
    }
    return true;
}

#endif // GGML_CUDA_TOPK_ASM_GFX90A_AVAILABLE
