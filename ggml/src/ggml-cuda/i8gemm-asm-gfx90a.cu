// Wave 32A (AITER rank 3b): I8PC Q8_0 MUL_MAT through the retargeted AITER I8gemm_bf16_perTokenI8_BpreShuffle asm.
//
// out[M, N] (bf16) = (A_i8[M, K] @ B_i8[N, K]^T) * sa[M] * sb[N]   (asm_gemm_a8w8.cu; bias = zeroed buffer, never nullptr)
// ggml MUL_MAT(src0 [K, N], src1 [K, M]) -> dst [N, M] is dst[m, n] = sum_k src1[m, k] src0[n, k], i.e. the same
// product with A = src1 (quantized per token), B = src0 (I8PC int8, sb = the f32 row scales stored at data + N*K).
// Per call: (1) BpreShuffle(16,16) B from the VRAM cache (filled once per weight) or, on a cache miss that cannot be
// filled (capture / reserve / disabled), a q8pc -> BpreShuffle repack into pool scratch (N*K bytes), (2) per-token A quantization,
// (3) [memset C if ks > 1] + asm GEMM into bf16 scratch, (4) bf16 -> f32 into dst.
//
// Env: GGML_HIP_I8GEMM_ASM=1 enables (default 0); GGML_HIP_I8GEMM_ASM_MIN_M (default 33, clamped to [16, 129]);
//      GGML_HIP_I8GEMM_ASM_FORCE_SPLITK (default 0 = heuristic); GGML_HIP_I8GEMM_ASM_LOG=1 logs every call;
//      GGML_HIP_I8GEMM_ASM_MAX_K (default 0 = no limit): K > MAX_K keeps the existing path (e.g. 5120 excludes ffn_down);
//      GGML_HIP_I8GEMM_ASM_FORCE_TILE=<tile_m>x<tile_n> pins the tile (ks from FORCE_SPLITK, else 1; diagnostic/ABBA);
//      GGML_HIP_I8GEMM_ASM_CACHE_B (default 1; 0 = per-call repack) caches BpreShuffle B per registered weight in a
//      dedicated hipMalloc, never during stream capture, only while hipMemGetInfo free >= entry + CACHE_RESERVE_MB
//      (default 4096). Entries are dropped by ggml_cuda_i8gemm_asm_invalidate (called from the q8ip write/free hooks).

#include "i8gemm-asm-gfx90a.cuh"

#ifdef GGML_CUDA_I8GEMM_ASM_GFX90A_AVAILABLE

#include "mmq-q8-mf.cuh"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <map>
#include <mutex>

extern "C" {
#define I8GEMM_ASM_BLOB(v) extern const unsigned char ggml_hip_i8gemm_asm_##v[]; \
                           extern const char          ggml_hip_i8gemm_asm_##v##_sha256[];
I8GEMM_ASM_BLOB(112x256)
I8GEMM_ASM_BLOB(32x128)
I8GEMM_ASM_BLOB(48x128)
I8GEMM_ASM_BLOB(128x128)
I8GEMM_ASM_BLOB(160x128)
I8GEMM_ASM_BLOB(64x128)
I8GEMM_ASM_BLOB(80x128)
I8GEMM_ASM_BLOB(96x128)
I8GEMM_ASM_BLOB(16x128)
#undef I8GEMM_ASM_BLOB
}

namespace {

using namespace ggml_i8gemm_asm;

// same order as k_cfgs
const unsigned char * const k_images[N_CFGS] = {
    ggml_hip_i8gemm_asm_112x256, ggml_hip_i8gemm_asm_32x128, ggml_hip_i8gemm_asm_48x128,
    ggml_hip_i8gemm_asm_128x128, ggml_hip_i8gemm_asm_160x128, ggml_hip_i8gemm_asm_64x128,
    ggml_hip_i8gemm_asm_80x128,  ggml_hip_i8gemm_asm_96x128,  ggml_hip_i8gemm_asm_16x128,
};

int env_int(const char * name, int def) {
    const char * e = getenv(name);
    return e && *e ? atoi(e) : def;
}

bool enabled() {
    static const bool v = env_int("GGML_HIP_I8GEMM_ASM", 0) == 1;
    return v;
}

int min_m() {
    static const int v = std::min(129, std::max(16, env_int("GGML_HIP_I8GEMM_ASM_MIN_M", 33)));
    return v;
}

int force_splitk() {
    static const int v = std::max(0, std::min(16, env_int("GGML_HIP_I8GEMM_ASM_FORCE_SPLITK", 0)));
    return v;
}

int max_k() {
    static const int v = std::max(0, env_int("GGML_HIP_I8GEMM_ASM_MAX_K", 0));
    return v;
}

// -1 = heuristic
int force_tile() {
    static const int v = [] {
        const char * e = getenv("GGML_HIP_I8GEMM_ASM_FORCE_TILE");
        if (!e || !*e) {
            return -1;
        }
        for (int i = 0; i < N_CFGS; ++i) {
            if (strcmp(e, k_cfgs[i].name) == 0) {
                return i;
            }
        }
        GGML_LOG_WARN("ggml_cuda_i8gemm_asm: GGML_HIP_I8GEMM_ASM_FORCE_TILE=%s unknown; heuristic\n", e);
        return -1;
    }();
    return v;
}

bool cache_b_on() {
    static const bool v = env_int("GGML_HIP_I8GEMM_ASM_CACHE_B", 1) != 0;
    return v;
}

size_t cache_reserve_bytes() {
    static const size_t v = (size_t) std::max(0, env_int("GGML_HIP_I8GEMM_ASM_CACHE_RESERVE_MB", 4096)) << 20;
    return v;
}

bool log_all() {
    static const bool v = env_int("GGML_HIP_I8GEMM_ASM_LOG", 0) != 0;
    return v;
}

std::atomic<uint64_t> g_n_calls{0};

struct asm_module {
    std::once_flag    once;
    std::atomic<bool> done{false};
    bool              ok = false;
    hipModule_t       mod[N_CFGS] = {};
    hipFunction_t     fn[N_CFGS]  = {};
    float *           zero_bias   = nullptr;  // ZERO_BIAS_CAP zeroed floats: the asm reads BIAS unconditionally
};
constexpr int64_t ZERO_BIAS_CAP = 65536;
asm_module g_modules[GGML_CUDA_MAX_DEVICES];

bool load(int device) {
    asm_module & m = g_modules[device];
    std::call_once(m.once, [&] {
        bool ok = true;
        for (int i = 0; i < N_CFGS && ok; ++i) {
            hipError_t err = hipModuleLoadData(&m.mod[i], k_images[i]);
            if (err == hipSuccess) {
                err = hipModuleGetFunction(&m.fn[i], m.mod[i], k_cfgs[i].sym);
            }
            if (err != hipSuccess) {
                GGML_LOG_WARN("%s: device %d: loading %s failed: %s; I8PC MUL_MAT keeps the existing path\n",
                              __func__, device, k_cfgs[i].sym, hipGetErrorString(err));
                (void) hipGetLastError();
                ok = false;
            }
        }
        if (ok) {
            hipError_t err = hipMalloc((void **) &m.zero_bias, ZERO_BIAS_CAP * sizeof(float));
            if (err == hipSuccess) {
                err = hipMemset(m.zero_bias, 0, ZERO_BIAS_CAP * sizeof(float));
            }
            if (err != hipSuccess) {
                GGML_LOG_WARN("%s: device %d: zero bias alloc failed: %s\n", __func__, device, hipGetErrorString(err));
                (void) hipGetLastError();
                if (m.zero_bias) { (void) hipFree(m.zero_bias); m.zero_bias = nullptr; }
                ok = false;
            }
        }
        if (!ok) {
            for (int i = 0; i < N_CFGS; ++i) {
                if (m.mod[i] != nullptr) {
                    (void) hipModuleUnload(m.mod[i]);
                }
                m.mod[i] = nullptr;
                m.fn[i]  = nullptr;
            }
        } else {
            GGML_LOG_INFO("%s: device %d: loaded %d i8gemm code objects (16x128 sha256 %s)\n", __func__, device,
                          N_CFGS, ggml_hip_i8gemm_asm_16x128_sha256);
        }
        m.ok = ok;
        m.done.store(true, std::memory_order_release);
    });
    return m.ok;
}

// ---- BpreShuffle B cache -------------------------------------------------------------------------------------------
// Key (data, buffer, N, K) per device. Validity: an entry is only looked up after ggml_cuda_q8pc_is_registered_base(src0)
// passed (same data/buffer/rows/K registered now); every path that changes or frees registered bytes (set_tensor /
// memset / cpy into the range -> ggml_cuda_q8ip_before_write; buffer free/clear -> ggml_cuda_q8ip_forget_range) calls
// ggml_cuda_i8gemm_asm_invalidate first, so a reused address/buffer handle can never hit a stale entry.
struct bkey {
    const void *          data;
    ggml_backend_buffer_t buffer;
    int64_t               n, k;
    bool operator<(const bkey & o) const {
        if (data != o.data) return (uintptr_t) data < (uintptr_t) o.data;
        if (buffer != o.buffer) return (uintptr_t) buffer < (uintptr_t) o.buffer;
        if (n != o.n) return n < o.n;
        return k < o.k;
    }
};
struct bcache {
    std::mutex                     mu;
    std::map<bkey, int8_t *>       ent;
    std::map<bkey, bool>           denied;   // reserve hit once: do not retry hipMemGetInfo every call
    size_t                         bytes = 0;
    bool                           logged_full = false;
};
bcache g_bcache[GGML_CUDA_MAX_DEVICES];

bool overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const uintptr_t lhs = (uintptr_t) a->data;
    const uintptr_t rhs = (uintptr_t) b->data;
    return lhs <= rhs ? rhs - lhs < ggml_nbytes(a) : lhs - rhs < ggml_nbytes(b);
}

} // namespace

// One thread per 16-byte destination chunk (fully coalesced uint4 stores); the source chunk is the 16 contiguous
// bytes q8pc_off(n, k0 .. k0+15) (k0 % 16 == 0 never crosses a 256-wide k block).
static __global__ void __launch_bounds__(256, 4)
k_q8pc_to_bpreshuffle16x16(const int8_t * __restrict__ src, int8_t * __restrict__ dst, const int64_t n_chunks,
                           const int K) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_chunks) {
        return;
    }
    const int     KB = K / 32;
    const int64_t b  = c >> 5;          // [N/16][K/32] block of 512 bytes
    const int     j  = (int) (c & 31);  // [2][16] chunk within the block
    const int64_t n  = (b / KB) * 16 + (j & 15);
    const int64_t k  = (b % KB) * 32 + (j >> 4) * 16;
    const int     S  = K / 256;
    const int64_t so = (((n / 64) * S + k / 256) * 64 + n % 64) * 256 + k % 256;
    *(uint4 *) (dst + c * 16) = *(const uint4 *) (src + so);
}

// One block per token row: amax over K (float4), then q = clamp(rint(x / s), -127, 127), s = amax / 127.
static __global__ void __launch_bounds__(256, 4)
k_i8gemm_quant_a_f32_to_i8(const float * __restrict__ x, const int64_t sx, int8_t * __restrict__ q,
                           float * __restrict__ sa, const int K) {
    __shared__ float red[256 / 64];
    const int64_t row = blockIdx.x;
    const float4 * xr = (const float4 *) (x + row * sx);
    const int K4 = K / 4;
    float amax = 0.0f;
    for (int i = threadIdx.x; i < K4; i += blockDim.x) {
        const float4 v = xr[i];
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, o, 64));
    }
    if ((threadIdx.x & 63) == 0) {
        red[threadIdx.x >> 6] = amax;
    }
    __syncthreads();
    amax = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    const float s   = amax / 127.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    if (threadIdx.x == 0) {
        sa[row] = amax > 0.0f ? s : 0.0f;
    }
    char4 * qr = (char4 *) (q + row * (int64_t) K);
    for (int i = threadIdx.x; i < K4; i += blockDim.x) {
        const float4 v = xr[i];
        char4 o;
        o.x = (signed char) fminf(127.0f, fmaxf(-127.0f, rintf(v.x * inv)));
        o.y = (signed char) fminf(127.0f, fmaxf(-127.0f, rintf(v.y * inv)));
        o.z = (signed char) fminf(127.0f, fmaxf(-127.0f, rintf(v.z * inv)));
        o.w = (signed char) fminf(127.0f, fmaxf(-127.0f, rintf(v.w * inv)));
        qr[i] = o;
    }
}

// 8 bf16 per thread (uint4 load, 2 x float4 store); scalar tail for n % 8.
static __global__ void __launch_bounds__(256, 4)
k_i8gemm_bf16_to_f32(const uint16_t * __restrict__ src, float * __restrict__ dst, const int64_t n) {
    const int64_t i8 = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i8 + 8 <= n) {
        const uint4 v = *(const uint4 *) (src + i8);
        float4 a, b;
        a.x = __uint_as_float(v.x << 16); a.y = __uint_as_float(v.x & 0xffff0000u);
        a.z = __uint_as_float(v.y << 16); a.w = __uint_as_float(v.y & 0xffff0000u);
        b.x = __uint_as_float(v.z << 16); b.y = __uint_as_float(v.z & 0xffff0000u);
        b.z = __uint_as_float(v.w << 16); b.w = __uint_as_float(v.w & 0xffff0000u);
        *(float4 *) (dst + i8)     = a;
        *(float4 *) (dst + i8 + 4) = b;
    } else {
        for (int64_t i = i8; i < n; ++i) {
            dst[i] = __uint_as_float((uint32_t) src[i] << 16);
        }
    }
}

static void launch_repack(const int8_t * w, int8_t * dst, const int64_t N, const int64_t K, cudaStream_t stream) {
    const int64_t n_chunks = N * K / 16;
    k_q8pc_to_bpreshuffle16x16<<<(unsigned) ((n_chunks + 255) / 256), 256, 0, stream>>>(w, dst, n_chunks, (int) K);
}

// cached BpreShuffle B for src0 or nullptr (caller repacks into pool scratch). Fills synchronously (once per weight).
static const int8_t * bcache_get(int device, const ggml_tensor * src0, int64_t N, int64_t K, cudaStream_t stream) {
    if (!cache_b_on()) {
        return nullptr;
    }
    bcache & bc = g_bcache[device];
    const bkey key{ src0->data, src0->buffer, N, K };
    std::lock_guard<std::mutex> lk(bc.mu);
    const auto it = bc.ent.find(key);
    if (it != bc.ent.end()) {
        return it->second;
    }
    if (bc.denied.count(key)) {
        return nullptr;
    }
    hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &st) != hipSuccess || st != hipStreamCaptureStatusNone) {
        (void) hipGetLastError();
        return nullptr;   // never allocate / sync during capture; this call uses pool scratch
    }
    const size_t need = (size_t) (N * K);
    size_t free_b = 0, total_b = 0;
    if (hipMemGetInfo(&free_b, &total_b) != hipSuccess || free_b < need + cache_reserve_bytes()) {
        (void) hipGetLastError();
        bc.denied[key] = true;
        if (!bc.logged_full) {
            bc.logged_full = true;
            GGML_LOG_INFO("ggml_cuda_i8gemm_asm: device %d: B cache reserve reached (%zu MiB cached, %zu MiB free, "
                          "reserve %zu MiB); remaining weights repack per call\n", device, bc.bytes >> 20,
                          free_b >> 20, cache_reserve_bytes() >> 20);
        }
        return nullptr;
    }
    int8_t * p = nullptr;
    if (hipMalloc((void **) &p, need) != hipSuccess || p == nullptr) {
        (void) hipGetLastError();
        bc.denied[key] = true;
        return nullptr;
    }
    launch_repack((const int8_t *) src0->data, p, N, K, stream);
    // other streams / contexts may read the entry next: make it complete before publishing
    if (hipGetLastError() != hipSuccess || hipStreamSynchronize(stream) != hipSuccess) {
        (void) hipGetLastError();
        (void) hipFree(p);
        bc.denied[key] = true;
        return nullptr;
    }
    bc.ent[key] = p;
    bc.bytes += need;
    if (log_all() || bc.ent.size() == 1) {
        GGML_LOG_INFO("ggml_cuda_i8gemm_asm: device %d: cached BpreShuffle %s N=%lld K=%lld (%zu entries, %zu MiB)\n",
                      device, src0->name, (long long) N, (long long) K, bc.ent.size(), bc.bytes >> 20);
    }
    return p;
}

void ggml_cuda_i8gemm_asm_invalidate(const void * base, size_t size) {
    const char * lo = (const char *) base;
    const char * hi = lo + size;
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
        bcache & bc = g_bcache[d];
        std::lock_guard<std::mutex> lk(bc.mu);
        for (auto it = bc.ent.begin(); it != bc.ent.end(); ) {
            const char * p = (const char *) it->first.data;   // weight span: N*K int8 + N f32 scales
            if (p < hi && lo < p + it->first.n * (it->first.k + 4)) {
                (void) hipDeviceSynchronize();   // an in-flight GEMM may still read the entry (hipFree is not ordered on our stream)
                (void) hipFree(it->second);
                bc.bytes -= (size_t) (it->first.n * it->first.k);
                it = bc.ent.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = bc.denied.begin(); it != bc.denied.end(); ) {
            const char * p = (const char *) it->first.data;
            it = (p < hi && lo < p + it->first.n * (it->first.k + 4)) ? bc.denied.erase(it) : std::next(it);
        }
    }
}

uint64_t ggml_cuda_i8gemm_asm_gfx90a_n_calls() {
    return g_n_calls.load(std::memory_order_relaxed);
}

bool ggml_cuda_try_i8gemm_asm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!enabled() || dst->op != GGML_OP_MUL_MAT || ctx.curr_stream_no != 0) {
        return false;
    }
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    if (!src0 || !src1 || src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            ggml_get_op_params_i32(dst, 0) != GGML_PREC_DEFAULT || ggml_get_op_params_i32(dst, 1) != 0 ||
            std::any_of(dst->src + 2, dst->src + GGML_MAX_SRC, [](const ggml_tensor * s) { return s != nullptr; })) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    const int64_t M = src1->ne[1];
    if ((max_k() > 0 && K > max_k()) || K <= 0 || K % 256 != 0 || K > INT_MAX / 2 || N <= 0 || N % 128 != 0 || N > INT_MAX / 2 || M < min_m() ||
            M > INT_MAX / 2 || src1->ne[0] != K || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            src1->nb[0] != sizeof(float) || src1->nb[1] % 16 != 0 || (uintptr_t) src1->data % 16 != 0 ||
            dst->ne[0] != N || dst->ne[1] != M || dst->ne[2] != 1 || dst->ne[3] != 1 || !ggml_is_contiguous(dst) ||
            (uintptr_t) dst->data % 16 != 0) {
        return false;
    }
    const int device = ctx.device;
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || ggml_cuda_info().devices[device].cc != GGML_CUDA_CC_CDNA2 ||
            ggml_cuda_get_device() != device) {
        return false;
    }
    if (!src0->buffer || ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            !ggml_cuda_q8pc_is_registered_base(src0) || overlap(src0, src1) || overlap(src0, dst) ||
            overlap(src1, dst)) {
        return false;
    }
    selection sel;
    if (force_tile() >= 0) {
        const cfg & ft = k_cfgs[force_tile()];
        if (N % ft.tile_n != 0 || (force_splitk() > 1 && !ft.splitk)) {
            return false;
        }
        sel.idx    = force_tile();
        sel.splitk = force_splitk() > 0 ? force_splitk() : 1;
    } else {
        sel = select((int) M, (int) N, (int) K, ggml_cuda_info().devices[device].nsm, force_splitk());
    }
    if (sel.idx < 0) {
        return false;
    }
    const cudaStream_t stream = ctx.stream();
    asm_module & mod = g_modules[device];
    if (!mod.done.load(std::memory_order_acquire)) {
        hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(stream, &st) != hipSuccess || st != hipStreamCaptureStatusNone) {
            return false;
        }
    }
    if (!load(device)) {
        return false;
    }

    const cfg & c = k_cfgs[sel.idx];
    const int64_t M_pad = ((M + c.tile_m - 1) / c.tile_m) * c.tile_m;
    const int8_t * w = (const int8_t *) src0->data;
    const int8_t * b_cached = bcache_get(device, src0, N, K, stream);
    ggml_cuda_pool_alloc<int8_t>   b_shuf;   // only on a cache miss
    if (b_cached == nullptr) {
        b_shuf.alloc(ctx.pool(), N * K);
    }
    ggml_cuda_pool_alloc<int8_t>   a_q(ctx.pool(), M_pad * K);
    ggml_cuda_pool_alloc<float>    a_s(ctx.pool(), M_pad);
    ggml_cuda_pool_alloc<uint16_t> c_bf16(ctx.pool(), M_pad * N);
    ggml_cuda_pool_alloc<float>    bias_big;  // only when N > ZERO_BIAS_CAP
    float * bias = mod.zero_bias;
    if (N > ZERO_BIAS_CAP) {
        bias = bias_big.alloc(ctx.pool(), N);
        CUDA_CHECK(hipMemsetAsync(bias, 0, (size_t) N * sizeof(float), stream));
    }
    const int8_t * b_ptr = b_cached ? b_cached : b_shuf.get();
    if ((uintptr_t) b_ptr % 16 || (uintptr_t) a_q.get() % 16 || (uintptr_t) c_bf16.get() % 16) {
        return false;
    }

    const float *  sb = (const float *) (w + N * K);   // registered base (no view / offset): scales follow the int8
    if (b_cached == nullptr) {
        launch_repack(w, b_shuf.get(), N, K, stream);
    }
    k_i8gemm_quant_a_f32_to_i8<<<(unsigned) M, 256, 0, stream>>>(
        (const float *) src1->data, (int64_t) (src1->nb[1] / sizeof(float)), a_q.get(), a_s.get(), (int) K);
    if (M_pad > M) {
        CUDA_CHECK(hipMemsetAsync(a_s.get() + M, 0, (size_t) (M_pad - M) * sizeof(float), stream));
    }
    CUDA_CHECK(cudaGetLastError());

    if (sel.splitk > 1) {
        CUDA_CHECK(hipMemsetAsync(c_bf16.get(), 0, (size_t) (M_pad * N) * sizeof(uint16_t), stream));
    }
    kargs a;
    memset(&a, 0, sizeof(a));
    a.ptr_c    = c_bf16.get();
    a.ptr_a    = a_q.get();
    a.ptr_b    = (void *) b_ptr;
    a.ptr_sa   = a_s.get();
    a.ptr_sb   = (void *) sb;
    a.ptr_bias = bias;  // kernarg 0x50 -> buffer rsrc s[28:31], buffer_load_dwordx4 with no null check
    a.m   = (uint32_t) M;
    a.n   = (uint32_t) N;
    a.k   = (uint32_t) K;
    a.lda = (uint32_t) K;                       // elements (int8)
    a.ldb = (uint32_t) K;                       // elements (int8)
    a.ldc = (uint32_t) (N * sizeof(uint16_t));  // bytes
    a.ks  = (uint32_t) sel.splitk;
    size_t arg_size = KARGS;
    void * config[] = {
        HIP_LAUNCH_PARAM_BUFFER_POINTER, &a,
        HIP_LAUNCH_PARAM_BUFFER_SIZE,    &arg_size,
        HIP_LAUNCH_PARAM_END,
    };
    const unsigned gdx = (unsigned) ((N / c.tile_n) * sel.splitk);
    const unsigned gdy = (unsigned) ((M + c.tile_m - 1) / c.tile_m);
    // the repack/quant launches are already enqueued; a launch failure here is not recoverable by falling back
    CUDA_CHECK(hipModuleLaunchKernel(mod.fn[sel.idx], gdx, gdy, 1, BLOCK, 1, 1, 0, stream, nullptr, config));

    const int64_t nc = M * N;
    k_i8gemm_bf16_to_f32<<<(unsigned) ((nc / 8 + 1 + 255) / 256), 256, 0, stream>>>(c_bf16.get(), (float *) dst->data, nc);
    CUDA_CHECK(cudaGetLastError());

    const uint64_t n = g_n_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n == 1 || log_all()) {
        GGML_LOG_INFO("ggml_cuda_i8gemm_asm: gfx90a i8gemm asm ran (call %llu) %s ks=%d M=%lld N=%lld K=%lld B=%s %s\n",
                      (unsigned long long) n, c.name, sel.splitk, (long long) M, (long long) N, (long long) K,
                      b_cached ? "cached" : "repack", src0->name);
    }
    return true;
}

#endif // GGML_CUDA_I8GEMM_ASM_GFX90A_AVAILABLE
