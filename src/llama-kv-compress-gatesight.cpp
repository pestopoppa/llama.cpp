#include "llama-kv-compress-gatesight.h"
#include "llama-batch.h"
#include "llama-impl.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <chrono>
#include <cstdlib>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>

static float f16_to_f32(uint16_t h) {
    uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, r;
    if (e == 0) {
        if (m == 0) { r = s; }
        else { e = 127 - 15 + 1; while (!(m & 0x400)) { m <<= 1; e--; } m &= 0x3ff; r = s | (e << 23) | (m << 13); }
    } else if (e == 31) { r = s | 0x7f800000u | (m << 13); }
    else { r = s | ((e + 112) << 23) | (m << 13); }
    float f; memcpy(&f, &r, 4); return f;
}

bool llama_gatesight_load(const char * path, llama_gatesight_model & o) {
    FILE * f = fopen(path, "rb");
    if (!f) return false;
    bool ok = true;
    auto rd = [&](void * p, size_t n) { if (ok && fread(p, 1, n, f) != n) ok = false; };
    char magic[8]; rd(magic, 8);
    if (!ok || memcmp(magic, "GSKV0001", 8) != 0) { fclose(f); return false; }
    int32_t h[6]; rd(h, sizeof h);
    if (!ok || h[0] <= 0 || h[0] > 256 || h[1] <= 0 || h[1] > 64 || h[2] <= 0 || h[2] > 256 || h[3] <= 0 || h[3] > 256 || h[4] <= 0 || h[5] <= 0 || h[5] > 4096) { fclose(f); return false; }
    o.n_full = h[0]; o.n_kv = h[1]; o.n_gdn = h[2]; o.n_heads = h[3]; o.window = h[4]; o.hidden = h[5];
    o.linear_layers.resize(o.n_gdn); o.full_layers.resize(o.n_full);
    rd(o.linear_layers.data(), 4 * o.n_gdn); rd(o.full_layers.data(), 4 * o.n_full);
    o.gate_weights.resize(o.n_full * o.n_kv); rd(o.gate_weights.data(), 4 * o.gate_weights.size());
    o.prev.assign(o.n_full, {}); o.W1s.assign(o.n_full, {}); o.b1f.assign(o.n_full, {}); o.W2.assign(o.n_full, {}); o.b2.assign(o.n_full, {});
    const int H = o.hidden;
    for (int fi = 0; fi < o.n_full && ok; fi++) {
        for (int j = 0; j < o.n_gdn; j++) if (o.linear_layers[j] < o.full_layers[fi]) o.prev[fi].push_back(j);
        if ((int) o.prev[fi].size() > o.window) o.prev[fi].erase(o.prev[fi].begin(), o.prev[fi].end() - o.window);
        const int d_in = (int) o.prev[fi].size() * o.n_heads * 3;
        o.W1s[fi].resize((size_t) o.n_kv * H * d_in); o.b1f[fi].resize(o.n_kv * H);
        o.W2[fi].resize(o.n_kv * H); o.b2[fi].resize(o.n_kv);
        std::vector<float> isd(d_in), mu(d_in), W1((size_t) H * d_in), b1(H);
        for (int k = 0; k < o.n_kv; k++) {
            rd(isd.data(), 4 * d_in); rd(mu.data(), 4 * d_in); rd(W1.data(), 4 * W1.size()); rd(b1.data(), 4 * H);
            rd(&o.W2[fi][k * H], 4 * H); rd(&o.b2[fi][k], 4);
            if (!ok) break;
            for (int r = 0; r < H; r++) {
                double acc = b1[r];
                float * dst = &o.W1s[fi][((size_t) k * H + r) * d_in];
                for (int i = 0; i < d_in; i++) {
                    float w = W1[(size_t) r * d_in + i] * isd[i];
                    dst[i] = w; acc -= (double) w * mu[i];
                }
                o.b1f[fi][k * H + r] = (float) acc;
            }
        }
    }
    fclose(f);
    return ok;
}

#if defined(__AVX512F__)
#include <immintrin.h>
// 4 tokens x 4 weight rows dot-product tile (16 zmm accumulators), tail via mask
static inline void dot4x4(const float * x, const float * w, int d_in, int xs, int ws, float * o /*[4][4]*/) {
    __m512 a[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) a[i][j] = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= d_in; i += 16) {
        __m512 xv[4], wv[4];
        for (int t = 0; t < 4; t++) xv[t] = _mm512_loadu_ps(x + (size_t) t * xs + i);
        for (int r = 0; r < 4; r++) wv[r] = _mm512_loadu_ps(w + (size_t) r * ws + i);
        for (int t = 0; t < 4; t++) for (int r = 0; r < 4; r++) a[t][r] = _mm512_fmadd_ps(xv[t], wv[r], a[t][r]);
    }
    if (i < d_in) {
        const __mmask16 mk = (__mmask16) ((1u << (d_in - i)) - 1u);
        __m512 xv[4], wv[4];
        for (int t = 0; t < 4; t++) xv[t] = _mm512_maskz_loadu_ps(mk, x + (size_t) t * xs + i);
        for (int r = 0; r < 4; r++) wv[r] = _mm512_maskz_loadu_ps(mk, w + (size_t) r * ws + i);
        for (int t = 0; t < 4; t++) for (int r = 0; r < 4; r++) a[t][r] = _mm512_fmadd_ps(xv[t], wv[r], a[t][r]);
    }
    for (int t = 0; t < 4; t++) for (int r = 0; r < 4; r++) o[t * 4 + r] = _mm512_reduce_add_ps(a[t][r]);
}
#else
static inline void dot4x4(const float * x, const float * w, int d_in, int xs, int ws, float * o) {
    for (int t = 0; t < 4; t++) for (int r = 0; r < 4; r++) {
        float s = 0;
        #pragma omp simd reduction(+:s)
        for (int i = 0; i < d_in; i++) s += x[(size_t) t * xs + i] * w[(size_t) r * ws + i];
        o[t * 4 + r] = s;
    }
}
#endif

// ---- optional full-GPU path (dlopen libamdhip64 + librocblas + libhiprtc; no link-time dependency) ----
#include <dlfcn.h>
#include <mutex>
namespace {
static const char * GS_KSRC = R"HIP(
__device__ __forceinline__ float gs_h2f(unsigned short h) {
    unsigned s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, r;
    if (e == 0) { if (m == 0) r = s; else { e = 113; while (!(m & 0x400)) { m <<= 1; e--; } m &= 0x3ff; r = s | (e << 23) | (m << 13); } }
    else if (e == 31) r = s | 0x7f800000u | (m << 13);
    else r = s | ((e + 112) << 23) | (m << 13);
    return __uint_as_float(r);
}
extern "C" __global__ void gs_unpack_clamp_f16(const unsigned short * __restrict__ feats_f16, float * __restrict__ X,
        const int * __restrict__ prev_layers, const int * __restrict__ perm, int n_prev, int n_tok, int tok_stride, int c0, int nb, int NH) {
    long idx = (long) blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long) nb * n_prev * NH;
    if (idx >= total) return;
    int j = (int) (idx % NH); long r = idx / NH; int w = (int) (r % n_prev); int t = (int) (r / n_prev);
    const unsigned short * p = feats_f16 + ((((long) prev_layers[w] * tok_stride + c0 + t) * NH) + perm[j]) * 3;
    float * xd = X + (long) t * n_prev * NH * 3 + ((long) w * NH + j) * 3;
    xd[0] = fminf(fmaxf(gs_h2f(p[0]), 0.0f), 1.0f);
    xd[1] = fminf(gs_h2f(p[1]), 0.0f);
    xd[2] = fmaxf(gs_h2f(p[2]), 0.0f);
}
extern "C" __global__ void gs_gelu_w2_gate_accum(const float * __restrict__ H, const float * __restrict__ b1f, const float * __restrict__ W2,
        const float * __restrict__ b2, const float * __restrict__ gw, float * __restrict__ out, int nb, int NK, int HID) {
    __shared__ float sh[64];
    int t = blockIdx.x, k = threadIdx.x;
    if (t >= nb) return;
    float lg = 0.0f;
    if (k < NK) {
        const float * z = H + (long) t * NK * HID + (long) k * HID;
        const float * bb = b1f + (long) k * HID, * w2 = W2 + (long) k * HID;
        for (int r = 0; r < HID; r++) { float zz = z[r] + bb[r]; lg += w2[r] * (0.5f * zz * (1.0f + erff(zz * 0.70710678118654752f))); }
        sh[k] = gw[k] * 0.5f * (1.0f + tanhf(0.5f * (lg + b2[k])));
    }
    __syncthreads();
    if (k == 0) { float a = 0.0f; for (int i = 0; i < NK; i++) a += sh[i]; out[t] += a; }
}
)HIP";

struct gs_gpu {
    void *hip = nullptr, *rb = nullptr, *rtc = nullptr, *handle = nullptr, *mod = nullptr, *k_unpack = nullptr, *k_gelu = nullptr;
    int (*Malloc)(void **, size_t) = nullptr; int (*Free)(void *) = nullptr;
    int (*Memcpy)(void *, const void *, size_t, int) = nullptr; int (*Count)(int *) = nullptr;
    int (*Memset)(void *, int, size_t) = nullptr; int (*Sync)() = nullptr;
    int (*ModLoad)(void **, const void *) = nullptr; int (*ModFn)(void **, void *, const char *) = nullptr;
    int (*Launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **) = nullptr;
    int (*Sgemm)(void *, int, int, int, int, int, const float *, const float *, int, const float *, int, const float *, float *, int) = nullptr;
    int (*Destroy)(void *) = nullptr;
    bool ok = false, tried = false, dbg = false;
    const void * cached_model = nullptr;      // weight cache owner
    std::vector<void *> dW1, dB1, dW2, dB2, dGw, dPrev; void * dX = nullptr, * dH = nullptr; size_t cap_x = 0, cap_h = 0;
    std::mutex mu;
    static void fr(int (*F)(void *), std::vector<void *> & v) { for (void * p : v) if (p) F(p); v.clear(); }
    void release_w() { fr(Free, dW1); fr(Free, dB1); fr(Free, dW2); fr(Free, dB2); fr(Free, dGw); fr(Free, dPrev); cached_model = nullptr; }
};
gs_gpu & gs_g() { static gs_gpu * g = new gs_gpu(); return *g; }   // leaked on purpose (no teardown-order issues)
constexpr int GS_B = 8192;
#define GS_DBG(...) do { if (g.dbg) fprintf(stderr, __VA_ARGS__); } while (0)
bool gs_gpu_init(gs_gpu & g) {
    if (g.tried) return g.ok;
    g.tried = true;
    g.dbg = std::getenv("LLAMA_GATESIGHT_DEBUG") != nullptr;
    const char * e = std::getenv("LLAMA_GATESIGHT_GPU");
    if (e && strcmp(e, "1") != 0) { GS_DBG("[gatesight] backend=CPU (LLAMA_GATESIGHT_GPU=%s)\n", e); return false; }
    const char * hv = std::getenv("HIP_VISIBLE_DEVICES");
    if (hv && strcmp(hv, "-1") == 0) { GS_DBG("[gatesight] backend=CPU (HIP_VISIBLE_DEVICES=-1)\n"); return false; }
    g.hip = dlopen("libamdhip64.so", RTLD_NOW | RTLD_GLOBAL);
    if (!g.hip) { GS_DBG("[gatesight] backend=CPU (dlopen libamdhip64: %s)\n", dlerror()); return false; }
    g.rb = dlopen("librocblas.so", RTLD_NOW | RTLD_LOCAL);
    if (!g.rb) { GS_DBG("[gatesight] backend=CPU (dlopen librocblas: %s)\n", dlerror()); return false; }
    g.rtc = dlopen("libhiprtc.so", RTLD_NOW | RTLD_LOCAL);
    if (!g.rtc) { GS_DBG("[gatesight] backend=CPU (dlopen libhiprtc: %s)\n", dlerror()); return false; }
    g.Malloc = (decltype(g.Malloc)) dlsym(g.hip, "hipMalloc");  g.Free = (decltype(g.Free)) dlsym(g.hip, "hipFree");
    g.Memcpy = (decltype(g.Memcpy)) dlsym(g.hip, "hipMemcpy"); g.Count = (decltype(g.Count)) dlsym(g.hip, "hipGetDeviceCount");
    g.Memset = (decltype(g.Memset)) dlsym(g.hip, "hipMemset"); g.Sync = (decltype(g.Sync)) dlsym(g.hip, "hipDeviceSynchronize");
    g.ModLoad = (decltype(g.ModLoad)) dlsym(g.hip, "hipModuleLoadData"); g.ModFn = (decltype(g.ModFn)) dlsym(g.hip, "hipModuleGetFunction");
    g.Launch = (decltype(g.Launch)) dlsym(g.hip, "hipModuleLaunchKernel");
    auto create = (int (*)(void **)) dlsym(g.rb, "rocblas_create_handle");
    g.Destroy = (decltype(g.Destroy)) dlsym(g.rb, "rocblas_destroy_handle");
    g.Sgemm = (decltype(g.Sgemm)) dlsym(g.rb, "rocblas_sgemm");
    auto rCreate = (int (*)(void **, const char *, const char *, int, const char **, const char **)) dlsym(g.rtc, "hiprtcCreateProgram");
    auto rCompile = (int (*)(void *, int, const char **)) dlsym(g.rtc, "hiprtcCompileProgram");
    auto rCSize = (int (*)(void *, size_t *)) dlsym(g.rtc, "hiprtcGetCodeSize");
    auto rCode = (int (*)(void *, char *)) dlsym(g.rtc, "hiprtcGetCode");
    auto rDestroy = (int (*)(void **)) dlsym(g.rtc, "hiprtcDestroyProgram");
    auto rLSize = (int (*)(void *, size_t *)) dlsym(g.rtc, "hiprtcGetProgramLogSize");
    auto rLog = (int (*)(void *, char *)) dlsym(g.rtc, "hiprtcGetProgramLog");
    if (!g.Malloc || !g.Free || !g.Memcpy || !g.Count || !g.Memset || !g.Sync || !g.ModLoad || !g.ModFn || !g.Launch || !create || !g.Sgemm ||
        !rCreate || !rCompile || !rCSize || !rCode || !rDestroy || !rLSize || !rLog) { GS_DBG("[gatesight] backend=CPU (symbols missing)\n"); return false; }
    int n = 0;
    if (g.Count(&n) != 0 || n <= 0) { GS_DBG("[gatesight] backend=CPU (no HIP device)\n"); return false; }
    void * prog = nullptr;
    if (rCreate(&prog, GS_KSRC, "gatesight.hip", 0, nullptr, nullptr) != 0) { GS_DBG("[gatesight] backend=CPU (hiprtcCreateProgram failed)\n"); return false; }
    const int crc = rCompile(prog, 0, nullptr);
    if (crc != 0 || g.dbg) {
        size_t ls = 0; rLSize(prog, &ls);
        if (ls > 1) { std::vector<char> lg(ls + 1, 0); rLog(prog, lg.data()); GS_DBG("[gatesight] hiprtc log: %s\n", lg.data()); }
    }
    if (crc != 0) { rDestroy(&prog); GS_DBG("[gatesight] backend=CPU (hiprtc compile failed)\n"); return false; }
    size_t cs = 0; rCSize(prog, &cs);
    std::vector<char> code(cs); rCode(prog, code.data()); rDestroy(&prog);
    if (g.ModLoad(&g.mod, code.data()) != 0 || g.ModFn(&g.k_unpack, g.mod, "gs_unpack_clamp_f16") != 0 || g.ModFn(&g.k_gelu, g.mod, "gs_gelu_w2_gate_accum") != 0) {
        GS_DBG("[gatesight] backend=CPU (module load failed)\n"); return false;
    }
    if (create(&g.handle) != 0) { GS_DBG("[gatesight] backend=CPU (rocblas_create_handle failed)\n"); g.handle = nullptr; return false; }
    g.ok = true;
    LLAMA_LOG_INFO("gatesight: full-GPU path enabled (%d device(s))\n", n);
    return true;
}
bool gs_up(gs_gpu & g, std::vector<void *> & v, const void * src, size_t bytes) {
    void * p = nullptr;
    if (g.Malloc(&p, bytes) != 0) return false;
    v.push_back(p);
    return g.Memcpy(p, src, bytes, 1) == 0;
}
bool gs_gpu_prepare(gs_gpu & g, const llama_gatesight_model & m) {
    if (g.cached_model == &m && (int) g.dW1.size() == m.n_full) return true;
    g.release_w();
    size_t max_d = 0; const size_t NR = (size_t) m.n_kv * m.hidden;
    for (int fi = 0; fi < m.n_full; fi++) max_d = std::max(max_d, m.prev[fi].size() * m.n_heads * 3);
    for (int fi = 0; fi < m.n_full; fi++) {
        if (!gs_up(g, g.dW1, m.W1s[fi].data(), m.W1s[fi].size() * 4) || !gs_up(g, g.dB1, m.b1f[fi].data(), m.b1f[fi].size() * 4) ||
            !gs_up(g, g.dW2, m.W2[fi].data(), m.W2[fi].size() * 4) || !gs_up(g, g.dB2, m.b2[fi].data(), m.b2[fi].size() * 4) ||
            !gs_up(g, g.dGw, &m.gate_weights[(size_t) fi * m.n_kv], (size_t) m.n_kv * 4) ||
            !gs_up(g, g.dPrev, m.prev[fi].data(), m.prev[fi].size() * 4)) { g.release_w(); return false; }
    }
    const size_t need_x = (size_t) GS_B * max_d * 4, need_h = (size_t) GS_B * NR * 4;
    if (need_x > g.cap_x) { if (g.dX) g.Free(g.dX); g.dX = nullptr; g.cap_x = 0; if (g.Malloc(&g.dX, need_x) != 0) { g.dX = nullptr; g.release_w(); return false; } g.cap_x = need_x; }
    if (need_h > g.cap_h) { if (g.dH) g.Free(g.dH); g.dH = nullptr; g.cap_h = 0; if (g.Malloc(&g.dH, need_h) != 0) { g.dH = nullptr; g.release_w(); return false; } g.cap_h = need_h; }
    g.cached_model = &m;
    return true;
}
} // namespace

static bool gs_score_gpu(const llama_gatesight_model & m, const uint16_t * feats, int n_tok, const std::vector<int> & perm,
                         int tok_stride, int /*n_threads*/, const float * /*lut*/, std::vector<float> & out) {
    gs_gpu & g = gs_g();
    std::lock_guard<std::mutex> lk(g.mu);
    if (!gs_gpu_init(g) || !gs_gpu_prepare(g, m)) { if (g.tried && !g.ok) {} else GS_DBG("[gatesight] backend=CPU (prepare failed)\n"); return false; }
    const int NH = m.n_heads, H = m.hidden, NK = m.n_kv, NR = NK * H;
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    const auto t0 = clk::now();
    void * dF = nullptr, * dPerm = nullptr, * dOut = nullptr;
    auto cleanup = [&] { if (dF) g.Free(dF); if (dPerm) g.Free(dPerm); if (dOut) g.Free(dOut); };
    const size_t layer_bytes = (size_t) n_tok * NH * 3 * 2;
    const size_t fbytes = (size_t) m.n_gdn * layer_bytes;
    bool ok = g.Malloc(&dF, fbytes) == 0 && g.Malloc(&dPerm, perm.size() * 4) == 0 && g.Malloc(&dOut, (size_t) n_tok * 4) == 0;
    if (ok) {
        if (tok_stride == n_tok) {
            ok = g.Memcpy(dF, feats, fbytes, 1) == 0;
        } else {
            for (int il = 0; ok && il < m.n_gdn; il++) {
                ok = g.Memcpy((char *) dF + (size_t) il * layer_bytes, feats + (size_t) il * tok_stride * NH * 3, layer_bytes, 1) == 0;
            }
        }
        ok = ok && g.Memcpy(dPerm, perm.data(), perm.size() * 4, 1) == 0 && g.Memset(dOut, 0, (size_t) n_tok * 4) == 0 && g.Sync() == 0;
    }
    const auto t1 = clk::now();
    const float one = 1.0f, zero = 0.0f;
    for (int fi = 0; ok && fi < m.n_full; fi++) {
        const int n_prev = (int) m.prev[fi].size(), d_in = n_prev * NH * 3;
        for (int c0 = 0; ok && c0 < n_tok; c0 += GS_B) {
            const int nb = std::min(GS_B, n_tok - c0);
            void * prevp = g.dPrev[fi]; void * Xp = g.dX; int a_nprev = n_prev, a_ntok = n_tok, a_ts = n_tok, a_c0 = c0, a_nb = nb, a_nh = NH;
            void * args[] = { &dF, &Xp, &prevp, &dPerm, &a_nprev, &a_ntok, &a_ts, &a_c0, &a_nb, &a_nh };
            const long total = (long) nb * n_prev * NH;
            ok = g.Launch(g.k_unpack, (unsigned) ((total + 255) / 256), 1, 1, 256, 1, 1, 0, nullptr, args, nullptr) == 0;
            if (!ok) break;
            // H[B,NR] = X[B,d_in] @ W1s[NR,d_in]^T (row-major): transA=T(112), transB=N(111)
            ok = g.Sgemm(g.handle, 112, 111, NR, nb, d_in, &one, (const float *) g.dW1[fi], d_in, (const float *) g.dX, d_in, &zero, (float *) g.dH, NR) == 0;
            if (!ok) break;
            void * Hp = g.dH; void * outp = (float *) dOut + c0; int a_nk = NK, a_hid = H;
            void * args2[] = { &Hp, &g.dB1[fi], &g.dW2[fi], &g.dB2[fi], &g.dGw[fi], &outp, &a_nb, &a_nk, &a_hid };
            ok = g.Launch(g.k_gelu, (unsigned) nb, 1, 1, 64, 1, 1, 0, nullptr, args2, nullptr) == 0;
        }
    }
    ok = ok && g.Sync() == 0;
    const auto t2 = clk::now();
    ok = ok && g.Memcpy(out.data(), dOut, (size_t) n_tok * 4, 2) == 0;
    const auto t3 = clk::now();
    cleanup();
    if (!ok) { LLAMA_LOG_WARN("gatesight: GPU path failed, falling back to CPU permanently\n"); g.release_w(); g.ok = false; return false; }
    GS_DBG("[gatesight] backend=GPU n_tok=%d h2d_ms=%.2f compute_ms=%.2f d2h_ms=%.2f\n", n_tok, ms(t0, t1), ms(t1, t2), ms(t2, t3));
    return true;
}

std::vector<float> llama_gatesight_score_global(const llama_gatesight_model & m, const uint16_t * feats, int n_tok,
                                                bool gguf_head_order, int n_threads, int tok_stride) {
    std::vector<float> out(n_tok, 0.0f);
    if (n_tok <= 0) return out;
    if (tok_stride < n_tok) tok_stride = n_tok;
    static float lut[65536]; static std::atomic<bool> lut_ok{false};
    if (!lut_ok.load()) { for (int i = 0; i < 65536; i++) lut[i] = f16_to_f32((uint16_t) i); lut_ok.store(true); }
    const int NH = m.n_heads, H = m.hidden, NK = m.n_kv;
    const int NR = NK * H;
    std::vector<int> perm(NH);   // HF head j <- GGUF head perm[j]; GGUF layout [3,16] -> HF [16,3]
    for (int j = 0; j < NH; j++) perm[j] = gguf_head_order ? (j % 3) * (NH / 3) + j / 3 : j;
    if (gs_score_gpu(m, feats, n_tok, perm, tok_stride, n_threads, lut, out)) return out;
    const float inv_sqrt2 = 0.70710678118654752f;
    constexpr int TB = 8;   // tokens per block (2 x 4-token tiles)
    const int blk = 64;
    std::atomic<int> next{0};
    auto worker = [&]() {
        size_t max_d = 0;
        for (int fi = 0; fi < m.n_full; fi++) max_d = std::max(max_d, m.prev[fi].size() * NH * 3);
        std::vector<float> xs(TB * max_d), z((size_t) TB * NR);
        for (;;) {
            int t0 = next.fetch_add(blk);
            if (t0 >= n_tok) break;
            int t1 = std::min(n_tok, t0 + blk);
            for (int tb = t0; tb < t1; tb += TB) {
                const int nt = std::min(TB, t1 - tb);
                float acc[TB] = {0};
                for (int fi = 0; fi < m.n_full; fi++) {
                    const int d_in = (int) m.prev[fi].size() * NH * 3;
                    for (int t = 0; t < TB; t++) {
                        float * x = &xs[(size_t) t * d_in];
                        if (t >= nt) { std::fill(x, x + d_in, 0.0f); continue; }
                        for (size_t w = 0; w < m.prev[fi].size(); w++) {
                            const uint16_t * src = feats + (((size_t) m.prev[fi][w] * tok_stride + tb + t) * NH) * 3;
                            for (int j = 0; j < NH; j++) {
                                const uint16_t * p = src + perm[j] * 3;
                                float * xd = x + ((size_t) w * NH + j) * 3;
                                xd[0] = std::min(std::max(lut[p[0]], 0.0f), 1.0f);
                                xd[1] = std::min(lut[p[1]], 0.0f);
                                xd[2] = std::max(lut[p[2]], 0.0f);
                            }
                        }
                    }
                    const float * W1 = m.W1s[fi].data();
                    // Z[t][row] = x_t . W1s[row]
                    for (int row = 0; row < NR; row += 4) {
                        float o[16];
                        if (row + 4 <= NR) {
                            for (int tg = 0; tg < TB; tg += 4) {
                                dot4x4(&xs[(size_t) tg * d_in], W1 + (size_t) row * d_in, d_in, d_in, d_in, o);
                                for (int t = 0; t < 4; t++) for (int r = 0; r < 4; r++) z[(size_t) (tg + t) * NR + row + r] = o[t * 4 + r];
                            }
                        } else {
                            for (int r = 0; r < NR - row; r++) for (int t = 0; t < TB; t++) {
                                const float * x = &xs[(size_t) t * d_in], * w = W1 + (size_t) (row + r) * d_in; float s = 0;
                                for (int i = 0; i < d_in; i++) s += x[i] * w[i];
                                z[(size_t) t * NR + row + r] = s;
                            }
                        }
                    }
                    for (int t = 0; t < nt; t++) {
                        const float * zt = &z[(size_t) t * NR];
                        for (int k = 0; k < NK; k++) {
                            const float * b = &m.b1f[fi][(size_t) k * H], * w2 = &m.W2[fi][(size_t) k * H];
                            float lg = 0;
                            #pragma omp simd reduction(+:lg)
                            for (int r = 0; r < H; r++) {
                                float zz = zt[(size_t) k * H + r] + b[r];
                                lg += w2[r] * (0.5f * zz * (1.0f + erff(zz * inv_sqrt2)));
                            }
                            acc[t] += m.gate_weights[fi * NK + k] * 0.5f * (1.0f + tanhf(0.5f * (lg + m.b2[fi][k])));
                        }
                    }
                }
                for (int t = 0; t < nt; t++) out[tb + t] = acc[t];
            }
        }
    };
    n_threads = std::max(1, n_threads);
    std::vector<std::thread> th;
    for (int i = 1; i < n_threads; i++) th.emplace_back(worker);
    worker();
    for (auto & t : th) t.join();
    return out;
}

// ---- in-context capture ----
int llama_gatesight_capture::parse_min_capture_tokens(const char * env_val) {
    if (!env_val || !*env_val) return 16;
    char * end = nullptr;
    const long v = strtol(env_val, &end, 10);
    if (end == env_val || *end != '\0') return 16;
    if (v < 0) return 0;
    return v > 1000000000L ? 1000000000 : (int) v;
}

std::unique_ptr<llama_gatesight_capture> llama_gatesight_capture::create_from_env(int n_ctx, uint32_t model_n_layer, uint32_t model_ssm_d_inner,
                                                                                  bool (*prev_cb)(ggml_tensor *, bool, void *), void * prev_ud) {
    const char * path = std::getenv("LLAMA_GATESIGHT_MODEL");
    if (!path || !*path) return nullptr;
    auto c = std::make_unique<llama_gatesight_capture>();
    if (!llama_gatesight_load(path, c->model)) {
        LLAMA_LOG_ERROR("%s: failed to load LLAMA_GATESIGHT_MODEL=%s\n", __func__, path);
        return nullptr;
    }
    bool bad = model_ssm_d_inner == 0;
    for (int il : c->model.linear_layers) if (il < 0 || il >= (int) model_n_layer) bad = true;
    for (int il : c->model.full_layers)   if (il < 0 || il >= (int) model_n_layer) bad = true;
    if (bad) {
        LLAMA_LOG_INFO("%s: skipping non-matching model (n_layer=%u ssm_d_inner=%u)\n", __func__, model_n_layer, model_ssm_d_inner);
        return nullptr;
    }
    setenv("LLAMA_CAFE5_RAW_GATES", "0", 1);  // explicit beta_sigmoid/gate/v_conv graph nodes
    c->cap_tok = n_ctx; c->prev_cb = prev_cb; c->prev_ud = prev_ud;
    c->min_capture_tokens = parse_min_capture_tokens(std::getenv("LLAMA_GATESIGHT_MIN_CAPTURE_TOKENS"));
    LLAMA_LOG_INFO("%s: gatesight capture enabled (n_gdn=%d heads=%d min_capture_tokens=%d)\n", __func__, c->model.n_gdn, c->model.n_heads, c->min_capture_tokens);
    return c;
}

void llama_gatesight_capture::on_ubatch_begin(const llama_ubatch & ub) {
    int max_per_seq = 0;
    if (ub.equal_seqs()) {
        max_per_seq = (int) ub.n_seq_tokens;
    } else if (ub.n_seq_id && ub.seq_id) {
        std::map<int, int> cnt;
        for (uint32_t i = 0; i < ub.n_tokens; i++) {
            if (ub.n_seq_id[i] == 1) max_per_seq = std::max(max_per_seq, ++cnt[ub.seq_id[i][0]]);
        }
    }
    active_ubatch = max_per_seq > min_capture_tokens;
    if (!bufs.empty() && ub.pos && ub.n_seq_id && ub.seq_id) {
        for (uint32_t i = 0; i < ub.n_tokens; i++) {
            if (ub.n_seq_id[i] != 1) continue;
            auto it = bufs.find(ub.seq_id[i][0]);
            const int pos = (int) ub.pos[i];
            if (it != bufs.end() && pos >= 0 && pos < cap_tok && pos < (int) it->second.nseen.size()) it->second.nseen[pos] = 0;
        }
    }
    if (active_ubatch) {
        cur_pos.assign(ub.n_tokens, -1); cur_seq.assign(ub.n_tokens, -1);
        for (uint32_t i = 0; i < ub.n_tokens; i++) {
            cur_pos[i] = ub.pos[i];
            cur_seq[i] = ub.n_seq_id[i] == 1 ? ub.seq_id[i][0] : -1;
        }
    } else {
        cur_pos.clear(); cur_seq.clear();
    }
}

static int gs_layer_of(const char * name, const char * base) {
    const size_t n = strlen(base);
    if (strncmp(name, base, n) != 0 || name[n] != '-') return -1;
    return atoi(name + n + 1);
}

bool llama_gatesight_capture::eval_callback(ggml_tensor * t, bool ask, void * ud) {
    auto * c = (llama_gatesight_capture *) ud;
    const auto & M = c->model;
    bool we_want = false;
    int il = -1, kind = -1, gi = -1;
    if (c->active_ubatch) {
        const char * nm = t->name;
        if      ((il = gs_layer_of(nm, "beta_sigmoid")) >= 0) kind = 0;
        else if ((il = gs_layer_of(nm, "gate")) >= 0) kind = 1;
        else if ((il = gs_layer_of(nm, "v_conv_predelta")) >= 0) kind = 2;
        else if ((il = gs_layer_of(nm, "v_conv")) >= 0) kind = 2;
        if (kind >= 0 && t->type == GGML_TYPE_F32 && (kind < 2 ? t->ne[0] == 1 : t->ne[0] > 1)) {
            for (int j = 0; j < M.n_gdn; j++) if (M.linear_layers[j] == il) { gi = j; break; }
            we_want = gi >= 0 && t->ne[1] == M.n_heads && t->ne[2] > 0 && t->ne[3] > 0 &&
                      t->ne[2] * t->ne[3] == (int64_t) c->cur_pos.size();
        }
    }
    if (ask) {
        const bool prev_wants = c->prev_cb ? c->prev_cb(t, true, c->prev_ud) : false;
        c->last_asked = t; c->last_prev_wants = prev_wants;
        return we_want || prev_wants;
    }
    if (we_want) {
        const int64_t ne0 = t->ne[0], ne1 = t->ne[1], ne2 = t->ne[2], ne3 = t->ne[3];
        const int nh = (int) ne1;
        const size_t span = (size_t) (ne3 - 1) * t->nb[3] + (size_t) (ne2 - 1) * t->nb[2] + (size_t) (ne1 - 1) * t->nb[1] + (size_t) ne0 * sizeof(float);
        static thread_local std::vector<uint8_t> raw;
        raw.resize(span);
        ggml_backend_tensor_get(t, raw.data(), 0, span);
        for (int64_t s = 0; s < ne3; s++) for (int64_t i2 = 0; i2 < ne2; i2++) {
            const int64_t idx = s * ne2 + i2;
            const int seq = c->cur_seq[idx], pos = c->cur_pos[idx];
            if (seq < 0 || pos < 0 || pos >= c->cap_tok) continue;
            auto & b = c->bufs[seq];
            if (b.data.empty()) {
                b.data.assign((size_t) M.n_gdn * c->cap_tok * nh * 3, 0);
                b.nseen.assign(c->cap_tok, 0); b.valid.assign(c->cap_tok, 0);
            }
            for (int h = 0; h < nh; h++) {
                const float * row = (const float *) (raw.data() + (size_t) s * t->nb[3] + (size_t) i2 * t->nb[2] + (size_t) h * t->nb[1]);
                float v;
                if (kind == 2) { double a = 0; for (int64_t k = 0; k < ne0; k++) a += (double) row[k] * row[k]; v = (float) std::sqrt(a); }
                else v = row[0];
                b.data[(((size_t) gi * c->cap_tok + pos) * nh + h) * 3 + kind] = ggml_fp32_to_fp16(v);
            }
            b.nseen[pos] |= (uint8_t) (1u << kind);
        }
    }
    if (c->prev_cb && c->last_asked == t && c->last_prev_wants) return c->prev_cb(t, false, c->prev_ud);
    return true;
}

const uint16_t * llama_gatesight_capture::get(int seq, int n_pos) const {
    auto it = bufs.find(seq);
    if (it == bufs.end() || n_pos > cap_tok) return nullptr;
    for (int p = 0; p < n_pos; p++) if ((it->second.nseen[p] & 7) != 7) return nullptr;
    return it->second.data.data();
}

const uint16_t * llama_gatesight_capture::get_partial(int seq, int n_pos, std::vector<uint8_t> & captured_out, int & n_captured_out) const {
    captured_out.clear(); n_captured_out = 0;
    auto it = bufs.find(seq);
    if (it == bufs.end() || it->second.data.empty() || n_pos <= 0 || n_pos > cap_tok || n_pos > (int) it->second.nseen.size()) return nullptr;
    captured_out.assign(n_pos, 0);
    for (int p = 0; p < n_pos; p++) if ((it->second.nseen[p] & 7) == 7) { captured_out[p] = 1; n_captured_out++; }
    return it->second.data.data();
}

std::vector<float> llama_gatesight_capture_score(const llama_gatesight_capture & c, int seq, int n_pos, int n_threads, double * ms,
                                                 std::vector<uint8_t> * captured_out) {
    std::vector<uint8_t> mask; int n_cap = 0;
    const uint16_t * f = c.get_partial(seq, n_pos, mask, n_cap);
    if (!f || n_pos <= 0 || n_cap <= 0 || n_cap * 2 < n_pos) return {};
    auto t0 = std::chrono::steady_clock::now();
    auto s = llama_gatesight_score_global(c.model, f, n_pos, true, n_threads, c.cap_tok);
    if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (captured_out) *captured_out = std::move(mask);
    return s;
}
