// AK-ASM-H12: fused QSA sparse attention (see qsa-sparse.cuh).
//
// Semantics. The composition in qwen4exp build_attn_qsa computes, per query token t, head h:
//   out = softmax_j( scale * q.k_j + base_mask[t, j] + (j in top_k[t] ? 0 : -inf) ) . V
// i.e. attention restricted to the cells named by top_k[t], with the ordinary KQ mask added. top_k
// rows hold distinct cell indices (ggml_top_k), so iterating over them is exactly the same sum.
//
// Kernel. One workgroup of D threads per (query token, kv head, stream[, split]). The G = n_head/n_head_kv
// q heads that share the kv head are processed together, so every gathered K/V row is read once for
// all G heads (GQA packing, after AITER qsa.py _qsa_sparse_paged_gqa_kernel). Cells are processed in
// chunks of D: score phase (thread = cell: gather K row, G dot products), online-softmax phase
// (wave = head), value phase (thread = output dim: gather V row element, G FMAs). Decode/verify
// (few query tokens) splits the chunk loop across workgroups and merges partials in a second kernel.

#include "qsa-sparse.cuh"
#include "qsa-sparse-plan.h"
#include "fattn.cuh"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <type_traits>
#include <mutex>
#include <vector>

// ---------------------------------------------------------------------------------------------
// env

static int qsa_env_int(const char * name, int def) {
    const char * s = getenv(name);
    return s ? atoi(s) : def;
}

static bool qsa_enabled() {
    static const bool v = qsa_env_int("GGML_CUDA_QSA_SPARSE", 1) != 0;
    return v;
}

// 0 = no limit. lets the gate keep the dense FA for big prefill ubatches if those lose
static int qsa_max_tokens() {
    static const int v = qsa_env_int("GGML_CUDA_QSA_SPARSE_MAX_TOKENS", 0);
    return v;
}

// fuse only when n_kv >= ratio * width. Gate r4 (MI210): at n_kv/width = 4 (8k ctx) the fused path lost at
// n_tokens 1 and 16 (0.78-0.94x) and won 1.0-1.4x elsewhere; at 16 (32k ctx) it won 2.2-4.6x in every cell.
static int qsa_min_kv_ratio(const ggml_tensor * dst) {
    static const int legacy = qsa_env_int("GGML_CUDA_QSA_SPARSE_MIN_KV_RATIO", 8);
#if defined(GGML_USE_HIP)
    static const int ratio = std::max(1, qsa_env_int("GGML_HIP_QSA_SPARSE_MIN_RATIO", legacy));
    static const int prefill_ratio = std::max(1, qsa_env_int("GGML_HIP_QSA_SPARSE_PREFILL_MIN_RATIO", ratio));
    if (dst->src[0] && dst->src[0]->ne[1] >= 16) {
        return prefill_ratio;
    }
    return ratio;
#else
    GGML_UNUSED(dst);
    return legacy;
#endif
}

// W23C: cell-granular split sizing for decode/verify (default ON, GGML_HIP_QSA_W23C=0 restores
// chunk-granular splits). Old sizing split only on D-cell chunk boundaries, so width=2051 at np=1 gave
// 9 splits x 2 kv heads = 18 WGs on 104 CUs (split 9: 3 cells). Same math per cell; only the
// partition of the softmax sum across splits changes (fp32 reassociation, merged by the combine kernel).
static bool qsa_w23c() {
    static const bool v = qsa_env_int("GGML_HIP_QSA_W23C", 1) != 0;
    return v;
}

// minimum cells per split (keeps per-WG work >= one wave of gathers)
static int qsa_w23c_min_cells() {
    static const int v = std::max(1, qsa_env_int("GGML_HIP_QSA_W23C_MIN_CELLS", 32));
    return v;
}

static bool qsa_debug() {
    static const bool v = qsa_env_int("GGML_CUDA_QSA_SPARSE_DEBUG", 0) != 0;
    return v;
}

// GGML_HIP_QSA_TOPK_DUMP is the append-only binary output path. Use with graphs disabled.
static void qsa_top_k_dump(ggml_backend_cuda_context & ctx, const ggml_tensor * tk, const int n_kv) {
    static const char * path = getenv("GGML_HIP_QSA_TOPK_DUMP");
    if (path == nullptr || path[0] == '\0') {
        return;
    }
    static std::mutex mutex;
    const std::lock_guard<std::mutex> lock(mutex);
    static int32_t calls = 0;
    static size_t bytes = 0;
    const size_t record_bytes = (3 + (size_t) tk->ne[0])*sizeof(int32_t);
    if (calls >= 512 || record_bytes > 5000000 - bytes) {
        return;
    }
    cudaStreamCaptureStatus capture;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
    if (capture != cudaStreamCaptureStatusNone
#ifdef USE_CUDA_GRAPH
        || ctx.any_cuda_graph_enabled()
#endif
    ) {
        GGML_ABORT("GGML_HIP_QSA_TOPK_DUMP requires GGML_CUDA_DISABLE_GRAPHS=1");
    }
    std::vector<int32_t> record(3 + tk->ne[0]);
    record[0] = calls;
    record[1] = n_kv;
    record[2] = (int32_t) tk->ne[0];
    CUDA_CHECK(cudaMemcpyAsync(record.data() + 3, tk->data, tk->ne[0]*sizeof(int32_t),
                               cudaMemcpyDeviceToHost, ctx.stream()));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    FILE * file = fopen(path, "ab");
    if (file == nullptr) {
        GGML_ABORT("cannot open GGML_HIP_QSA_TOPK_DUMP output: %s", path);
    }
    const bool written = fwrite(record.data(), 1, record_bytes, file) == record_bytes;
    const int closed = fclose(file);
    if (!written || closed != 0) {
        GGML_ABORT("cannot append GGML_HIP_QSA_TOPK_DUMP output: %s", path);
    }
    ++calls;
    bytes += record_bytes;
}

// ---------------------------------------------------------------------------------------------
// pattern match (shared with CPU fold-guard unit test via qsa-sparse-plan.h)

// why the last FA node was not fused (GGML_CUDA_QSA_SPARSE_DEBUG=1 prints it)
static void qsa_reject(const ggml_tensor * fa, const char * why) {
    if (qsa_debug()) {
        static int n_logged = 0;
        if (n_logged++ < 16) {
            GGML_LOG_INFO("ggml_cuda_qsa_sparse: no match at %s: %s\n", fa->name, why);
        }
    }
}

static bool qsa_strict_guard() {
    static const bool v = qsa_env_int("GGML_CUDA_QSA_SPARSE_STRICT", 1) != 0;
    return v;
}

// ---------------------------------------------------------------------------------------------
// kernels

struct qsa_sigmoid_params {
    const float * gate;
    int64_t s1, s2;
    int n_head;
};

static __device__ __forceinline__ void qsa_sigmoid_apply(float4 & o, const qsa_sigmoid_params & p,
                                                        int64_t row, int d) {
    const float * gate = p.gate + (row % p.n_head)*p.s1 + (row / p.n_head)*p.s2 + d;
    o.x *= 1.0f / (1.0f + expf(-gate[0]));
    o.y *= 1.0f / (1.0f + expf(-gate[1]));
    o.z *= 1.0f / (1.0f + expf(-gate[2]));
    o.w *= 1.0f / (1.0f + expf(-gate[3]));
}

struct qsa_params {
    const char * q;      // F32 [D, n_tps, n_head, n_stream]
    const char * k;      // [D, n_kv, n_head_kv, n_stream]
    const char * v;
    const char * mask;   // F16
    const char * top_k;  // I32
    qsa_sigmoid_params sigmoid;
    float      * dst;    // F32 [D, n_head, n_tps, n_stream]
    float      * part_o; // F32 [n_split][rows][D]
    float2     * part_ml;// [n_split][rows]

    int     width;
    int     n_kv;
    int     n_tps;
    int     n_head;
    int     n_head_kv;
    int     n_stream;
    int     n_split;
    int     cells_per_split; // multiple of D unless W23C
    int     mask_ne3;
    float   scale;

    int64_t nbq1, nbq2, nbq3;
    int64_t nbk1, nbk2, nbk3;
    int64_t nbv1, nbv2, nbv3;
    int64_t nbm1, nbm3;
    int64_t nbt1, nbt2;
};

template <int D, int G, ggml_type type>
static __device__ __forceinline__ void qsa_score_row(const char * row, const float (*sq)[D], float * s) {
    if constexpr (type == GGML_TYPE_F16) {
        const float4 * r4 = (const float4 *) row; // 8 halves per load
#pragma unroll 2
        for (int i = 0; i < D/8; ++i) {
            const float4 raw = r4[i];
            const half2 * h2 = (const half2 *) &raw;
            float kf[8];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = __half22float2(h2[e]);
                kf[2*e + 0] = f.x;
                kf[2*e + 1] = f.y;
            }
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float4 qa = *(const float4 *) &sq[g][8*i + 0];
                const float4 qb = *(const float4 *) &sq[g][8*i + 4];
                s[g] += qa.x*kf[0] + qa.y*kf[1] + qa.z*kf[2] + qa.w*kf[3]
                      + qb.x*kf[4] + qb.y*kf[5] + qb.z*kf[6] + qb.w*kf[7];
            }
        }
    } else { // Q8_0: 34-byte blocks {half d; int8 qs[32]}, 2-byte aligned
#pragma unroll 1
        for (int b = 0; b < D/QK8_0; ++b) {
            const block_q8_0 * blk = (const block_q8_0 *) (row + b*sizeof(block_q8_0));
            const float d = __half2float(blk->d);
            float sb[G];
#pragma unroll
            for (int g = 0; g < G; ++g) {
                sb[g] = 0.0f;
            }
            const uint16_t * qs16 = (const uint16_t *) blk->qs;
#pragma unroll 2
            for (int i = 0; i < QK8_0/4; ++i) {
                const uint16_t lo = qs16[2*i + 0];
                const uint16_t hi = qs16[2*i + 1];
                const float k0 = (float) (int8_t) (lo & 0xFF);
                const float k1 = (float) (int8_t) (lo >> 8);
                const float k2 = (float) (int8_t) (hi & 0xFF);
                const float k3 = (float) (int8_t) (hi >> 8);
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    const float4 qa = *(const float4 *) &sq[g][b*QK8_0 + 4*i];
                    sb[g] += qa.x*k0 + qa.y*k1 + qa.z*k2 + qa.w*k3;
                }
            }
#pragma unroll
            for (int g = 0; g < G; ++g) {
                s[g] += d*sb[g];
            }
        }
    }
}

// Q4_0: 18-byte blocks {half d; uint8 qs[16]}, 2-byte aligned. Byte qs[j] holds elements j (low nibble) and
// j + 16 (high nibble), value d*(nibble - 8). Returns byte b of x (nibbles already isolated) dequantized; the
// fma is exact: d*(nibble - 8) fits in 15 significant bits.
static __device__ __forceinline__ float qsa_q4_deq(const uint32_t x, const int b, const float d, const float dm8) {
    return fmaf((float) ((x >> (8*b)) & 0xFFu), d, dm8);
}

// 2 bytes of qs[]. Q4_0 qs is only 2-byte aligned (in even blocks of a row): the empty asm keeps LLVM from combining
// neighbouring loads into a misaligned 32/64-bit one, which it does when the nibbles are extracted from the pair.
static __device__ __forceinline__ uint32_t qsa_q4_load2(const uint8_t * qs) {
    uint32_t x = *(const uint16_t *) qs;
#if defined(GGML_USE_HIP) && defined(__HIP_DEVICE_COMPILE__)
    __asm__ ("" : "+v" (x));
#endif
    return x;
}

template <int D, ggml_type type>
static __device__ __forceinline__ float qsa_v_elem(const char * row, const int t) {
    if constexpr (type == GGML_TYPE_F16) {
        return __half2float(((const half *) row)[t]);
    } else if constexpr (type == GGML_TYPE_Q4_0) {
        const block_q4_0 * blk = (const block_q4_0 *) row + t/QK4_0;
        const int e = t % QK4_0;
        const uint32_t x = ((uint32_t) blk->qs[e % 16] >> (e >= 16 ? 4 : 0)) & 0xFu;
        const float d = __half2float(blk->d);
        return qsa_q4_deq(x, 0, d, -8.0f*d);
    } else {
        const block_q8_0 * blk = (const block_q8_0 *) row + t/QK8_0;
        return __half2float(blk->d) * (float) blk->qs[t % QK8_0];
    }
}

template <int D, int G, ggml_type k_type, ggml_type v_type>
// min 2 workgroups (8 waves) per CU: <= 128 VGPRs, so a second workgroup hides the gather latency
static __global__ void __launch_bounds__(D, 2) k_qsa_sparse_attn(const qsa_params p) {
    constexpr int WS = ggml_cuda_get_physical_warp_size();
    constexpr int NW = D/WS;

    __shared__ __align__(16) float sq[G][D];
    __shared__ float sp[G][D];
    __shared__ int   sidx[D];
    __shared__ float sM[G];
    __shared__ float sL[G];
    __shared__ float salpha[G];

    const int t     = threadIdx.x;
    const int lane  = t % WS;
    const int warp  = t / WS;
    const int token = blockIdx.x;
    const int kvh   = blockIdx.y;
    const int st    = blockIdx.z / p.n_split;
    const int split = blockIdx.z % p.n_split;

    const char * kbase = p.k + kvh*p.nbk2 + st*p.nbk3;
    const char * vbase = p.v + kvh*p.nbv2 + st*p.nbv3;
    const half * mrow  = (const half *) (p.mask + token*p.nbm1 + (st % p.mask_ne3)*p.nbm3);
    const int  * trow  = (const int  *) (p.top_k + token*p.nbt1 + st*p.nbt2);

#pragma unroll
    for (int g = 0; g < G; ++g) {
        sq[g][t] = *(const float *) (p.q + token*p.nbq1 + (kvh*G + g)*p.nbq2 + st*p.nbq3 + t*sizeof(float));
    }
    if (t < G) {
        sM[t] = -INFINITY;
        sL[t] = 0.0f;
    }

    float acc[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        acc[g] = 0.0f;
    }

    __syncthreads();

    const int c_begin = split*p.cells_per_split;
    const int c_end   = min(p.width, c_begin + p.cells_per_split);

    for (int c0 = c_begin; c0 < c_end; c0 += D) {
        // ---- score: thread = cell
        {
            const int c = c0 + t;
            float s[G];
#pragma unroll
            for (int g = 0; g < G; ++g) {
                s[g] = 0.0f;
            }
            int j = -1;
            if (c < c_end) {
                j = trow[c];
                const float m = (j >= 0 && j < p.n_kv) ? __half2float(mrow[j]) : -INFINITY;
                if (m == -INFINITY) {
                    j = -1; // masked by the base KQ mask: no K read needed
                } else {
                    qsa_score_row<D, G, k_type>(kbase + (int64_t) j*p.nbk1, sq, s);
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        s[g] = s[g]*p.scale + m;
                    }
                }
            }
#pragma unroll
            for (int g = 0; g < G; ++g) {
                sp[g][t] = j >= 0 ? s[g] : -INFINITY;
            }
            sidx[t] = j;
        }
        __syncthreads();

        // ---- online softmax: wave = head
        for (int g = warp; g < G; g += NW) {
            float mx = -INFINITY;
            for (int i = lane; i < D; i += WS) {
                mx = fmaxf(mx, sp[g][i]);
            }
            mx = warp_reduce_max<WS>(mx);
            const float mold = sM[g];
            const float mnew = fmaxf(mold, mx);
            float alpha = 1.0f;
            float sum   = 0.0f;
            if (mnew == -INFINITY) {
                for (int i = lane; i < D; i += WS) {
                    sp[g][i] = 0.0f;
                }
            } else {
                alpha = expf(mold - mnew);
                for (int i = lane; i < D; i += WS) {
                    const float e = expf(sp[g][i] - mnew);
                    sp[g][i] = e;
                    sum += e;
                }
            }
            sum = warp_reduce_sum<WS>(sum);
            if (lane == 0) {
                sM[g]     = mnew;
                sL[g]     = sL[g]*alpha + sum;
                salpha[g] = alpha;
            }
        }
        __syncthreads();

        // ---- value: thread = output dim
#pragma unroll
        for (int g = 0; g < G; ++g) {
            acc[g] *= salpha[g];
        }
        const int nc = min(D, c_end - c0);
        for (int i = 0; i < nc; ++i) {
            const int j = sidx[i]; // uniform across the workgroup
            if (j < 0) {
                continue;
            }
            const float vv = qsa_v_elem<D, v_type>(vbase + (int64_t) j*p.nbv1, t);
#pragma unroll
            for (int g = 0; g < G; ++g) {
                acc[g] += sp[g][i]*vv;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int g = 0; g < G; ++g) {
        const int h   = kvh*G + g;
        const int64_t row = h + (int64_t) p.n_head*(token + (int64_t) p.n_tps*st);
        if (p.n_split == 1) {
            const float L = sL[g];
            p.dst[row*D + t] = L > 0.0f ? acc[g]/L : 0.0f;
        } else {
            const int64_t n_rows = (int64_t) p.n_head*p.n_tps*p.n_stream;
            p.part_o[(split*n_rows + row)*D + t] = acc[g];
            if (t == 0) {
                p.part_ml[split*n_rows + row] = make_float2(sM[g], sL[g]);
            }
        }
    }
}

template <int D>
static __global__ void __launch_bounds__(D, 1) k_qsa_sparse_combine(
        const float * part_o, const float2 * part_ml, float * dst, const int n_split, const int64_t n_rows) {
    const int64_t row = blockIdx.x;
    const int     t   = threadIdx.x;

    float M = -INFINITY;
    for (int s = 0; s < n_split; ++s) {
        M = fmaxf(M, part_ml[s*n_rows + row].x);
    }
    float L = 0.0f;
    float o = 0.0f;
    if (M != -INFINITY) {
        for (int s = 0; s < n_split; ++s) {
            const float2 ml = part_ml[s*n_rows + row];
            if (ml.x == -INFINITY) {
                continue;
            }
            const float w = expf(ml.x - M);
            L += w*ml.y;
            o += w*part_o[(s*n_rows + row)*D + t];
        }
    }
    dst[row*D + t] = L > 0.0f ? o/L : 0.0f;
}

// ---------------------------------------------------------------------------------------------
// W25D: latency-hiding redesign of both kernels (default ON; GGML_HIP_QSA_W25D=0 -> kernels above).
//
// Profile (MI210, d=23.8k, W23C 130 WGs): attn 47.2 us + combine 26.4 us per layer for ~4 MB of K/V.
// Neither kernel is bandwidth-bound; both are serial dependent-latency chains:
//   attn score:  one thread per cell does a 256-dim x G-head dot alone (32 x 16 B loads + 2048 FMA +
//                512 LDS reads serially) while ~224 of 256 threads idle (32-cell splits);
//   attn value:  `for i < nc` gather loop, one 2-byte V load per iteration behind an LDS index load and a
//                data-dependent `continue` -> ~32 back-to-back HBM round trips per split;
//   combine:     16 WGs x 256 threads, two serial loops over 65 splits (one L2 round trip each).
// Redesign:
//   attn: a workgroup = NW independent waves, no LDS, no __syncthreads. Wave w owns q heads
//         g = w, w+NW, ... (GW of them) and walks every cell of the split (the NW waves gather the same
//         rows: L1/L2 hits, HBM bytes unchanged). Per 64 cells: lane = cell prefetch of top-k index +
//         mask (one round trip). Per batch of 8 cells: score with 8 lanes per K row (4 x 16 B coalesced
//         loads per lane, q in VGPRs, 3-step xor reduce), online softmax across the 8 row slots, value
//         with lane = 4 dims (8 B loads, one 512 B row per wave instruction) and all 8 V gathers issued
//         branch-free (row index clamped, contribution zeroed) before any FMA.
//   combine: grid (rows, D/64); 16 split groups x 16 float4 dims, unrolled -> ~1 round trip per row.
// Math per cell unchanged; softmax/combine summation order differs (fp32 reassociation).

static bool qsa_w25d() {
    static const bool v = qsa_env_int("GGML_HIP_QSA_W25D", 1) != 0;
    return v;
}

// dim of element i (0..31) of score lane `sub` (0..7): F16 interleaves 16 B pieces so each load
// instruction covers 128 contiguous bytes of the row; Q8_0 gives a lane one whole 34-byte block.
template <ggml_type type>
static __device__ __forceinline__ int qsa_w25d_qdim(const int sub, const int i) {
    if constexpr (type == GGML_TYPE_F16) {
        return 8*(sub + 8*(i/8)) + i%8;
    } else {
        return QK8_0*sub + i;
    }
}

// Lane 0 of every quad, broadcast to the quad (one DPP mov, no LDS). Needs all lanes of the wave active.
static __device__ __forceinline__ uint32_t qsa_w25d_quad0(const uint32_t x) {
#if defined(GGML_USE_HIP) && defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    return __builtin_amdgcn_mov_dpp(x, 0x00 /* quad_perm:[0,0,0,0] */, 0xF, 0xF, 0);
#else
    const uint32_t lane = threadIdx.x % ggml_cuda_get_physical_warp_size();
    return __shfl_sync(0xffffffff, x, lane & ~3u, ggml_cuda_get_physical_warp_size());
#endif
}

// x of one wave-uniform lane, as a uniform value (SGPR): V row addresses and weights then cost no VGPRs and no LDS op
static __device__ __forceinline__ int qsa_w25d_readlane(const int x, const int lane) {
#if defined(GGML_USE_HIP) && defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_readlane(x, lane);
#else
    return __shfl_sync(0xffffffff, x, lane, ggml_cuda_get_physical_warp_size());
#endif
}

// GGML_HIP_QSA_W25D_Q8V2=0 -> Q8_0/Q8_0 rows go through the v_al4 = false kernel (same result)
static bool qsa_w25d_q8v2() {
    static const bool v = qsa_env_int("GGML_HIP_QSA_W25D_Q8V2", 1) != 0;
    return v;
}

// __shfl_xor_sync(x, off) for x that is bit-identical within aligned groups of `off` lanes (every step of an xor
// reduction): off <= 8 is one DPP mov (mirrors reach the other group, whichever lane of it is read). Full exec only.
static __device__ __forceinline__ float qsa_w25d_xor(const float x, const int off) {
#if defined(GGML_USE_HIP) && defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    const int i = __float_as_int(x);
    switch (off) {
        case 1: return __int_as_float(__builtin_amdgcn_mov_dpp(i, 0xB1  /* quad_perm:[1,0,3,2] */, 0xF, 0xF, 0));
        case 2: return __int_as_float(__builtin_amdgcn_mov_dpp(i, 0x4E  /* quad_perm:[2,3,0,1] */, 0xF, 0xF, 0));
        case 4: return __int_as_float(__builtin_amdgcn_mov_dpp(i, 0x141 /* row_half_mirror     */, 0xF, 0xF, 0));
        case 8: return __int_as_float(__builtin_amdgcn_mov_dpp(i, 0x140 /* row_mirror          */, 0xF, 0xF, 0));
    }
#endif
    return __shfl_xor_sync(0xffffffff, x, off, ggml_cuda_get_physical_warp_size());
}

// Lane 0 of every 8 lanes, broadcast to the 8 (two DPP movs). Full exec only.
static __device__ __forceinline__ uint32_t qsa_w25d_oct0(const uint32_t x) {
#if defined(GGML_USE_HIP) && defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    const uint32_t q = __builtin_amdgcn_mov_dpp(x, 0x00 /* quad_perm:[0,0,0,0] */, 0xF, 0xF, 0);
    return __builtin_amdgcn_update_dpp(q, q, 0x141 /* row_half_mirror */, 0xF, 0xA /* lanes 4..7 of 8 */, 0);
#else
    const uint32_t lane = threadIdx.x % ggml_cuda_get_physical_warp_size();
    return __shfl_sync(0xffffffff, x, lane & ~7u, ggml_cuda_get_physical_warp_size());
#endif
}

#if defined(GGML_USE_HIP) && defined(__HIP_DEVICE_COMPILE__)
typedef const __attribute__((address_space(1))) char * qsa_gptr;
#else
typedef const char * qsa_gptr;
#endif
// Opaque uniform global pointer: keeps LLVM from reassociating (base + row) + lane offset into a 64-bit VGPR mad per row,
// so the load takes {SGPR base, 32-bit VGPR offset}. The offset must be opaque too, or LICM hoists its zext out of reach.
static __device__ __forceinline__ qsa_gptr qsa_w25d_sgpr(const char * ptr) {
    qsa_gptr g = (qsa_gptr) ptr;
#if defined(GGML_USE_HIP) && defined(__HIP_DEVICE_COMPILE__)
    __asm__("" : "+s"(g));
#endif
    return g;
}

// 4 bytes of the 8-byte {lo, hi} picked by sel (byte indices 0..7, one per result byte)
static __device__ __forceinline__ uint32_t qsa_w25d_bytes(const uint32_t lo, const uint32_t hi, const uint32_t sel) {
#if defined(GGML_USE_HIP) && defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(hi, lo, sel);
#else
    const uint64_t x = ((uint64_t) hi << 32) | lo;
    return (uint32_t) (x >> (8*(sel & 7)));
#endif
}
// (float) (int8_t) of byte e of x, as one SDWA conversion
static __device__ __forceinline__ float qsa_w25d_i8f(const uint32_t x, const int e) {
#if defined(GGML_USE_HIP) && defined(__HIP_DEVICE_COMPILE__)
    return (float) (int) __builtin_amdgcn_sbfe((int) x, 8*e, 8);
#else
    return (float) (int8_t) (x >> (8*e));
#endif
}
#define QSA_W25D_SEL_B2 0x05040302u // qs at byte 2 (even Q8_0 block of a pair)
#define QSA_W25D_SEL_B4 0x07060504u // qs at byte 4 (odd block)

// v_al4, Q8_0 K and V: a pair of 34-byte blocks is 17 dwords, {d0 q..} = dwords 0..8 and {.. d1 | q..} = dwords 8..16,
// so a block is 9 dwords, with qs at byte 2 (even) / 4 (odd) and d in the low (even) / high (odd) half of the first.
// K: one lane loads the 9 dwords of its block. V: lane m of 8 loads dwords m, m+1; m = 0 has d.
// v_al4, Q4_0 V: dword-aligned Q4_0 V rows. 16 lanes share a 36-byte block pair; a lane's 4 qs bytes (m = lane % 4) and, for
// m = 0, the block scale lie in the 2 aligned dwords at 4*m (even block: {d, qs...}, qs from byte 2) or 16 + 4*m (odd
// block: d = high half of dword 0, qs from byte 4). One 8-byte load per lane and row; m = 0 is quad lane 0.
template <int D, int G, ggml_type k_type, ggml_type v_type, bool sigmoid = false, bool v_al4 = false>
// v_al4, G = 8: 3 waves/SIMD needs <= 168 VGPRs
static __global__ void __launch_bounds__(D, v_al4 && G == 8 ? 3 : 2) k_qsa_sparse_attn_w25d(const qsa_params p) {
    constexpr int WS    = ggml_cuda_get_physical_warp_size();
    constexpr int NW    = D/WS;
    constexpr int GW    = (G + NW - 1)/NW; // heads per wave
    constexpr int LPR   = 8;               // lanes per K row (score)
    constexpr int NSLOT = WS/LPR;          // K rows per score batch
    constexpr int KPL   = D/LPR;           // K elements per score lane
    constexpr int VPL   = D/WS;            // V dims per value lane
    if constexpr (WS != 64 || D != 256) {
        NO_DEVICE_CODE; // wave32 targets never launch W25D (host checks warp_size == 64)
    } else {
    static_assert(KPL == QK8_0 && VPL == 4, "W25D layout");
    static_assert(G < NW || G % NW == 0, "W25D: heads must split evenly across waves");
    static_assert(!v_al4 || (k_type == GGML_TYPE_Q8_0 && v_type != GGML_TYPE_F16), "W25D: v_al4 is Q8_0 K and Q4_0/Q8_0 V only");
    constexpr bool q8v2 = v_al4 && v_type == GGML_TYPE_Q8_0; // dword K/V loads, DPP reductions

    const int lane = threadIdx.x % WS;
    const int w    = threadIdx.x / WS;
    if (w >= G) {
        return; // G < NW: spare waves. No barriers in this kernel, so early exit is safe.
    }
    const int sub   = lane % LPR;
    const int slot  = lane / LPR;
    const int token = blockIdx.x;
    const int kvh   = blockIdx.y;
    const int st    = blockIdx.z / p.n_split;
    const int split = blockIdx.z % p.n_split;

    const char * kbase = p.k + kvh*p.nbk2 + st*p.nbk3;
    const char * vbase = p.v + kvh*p.nbv2 + st*p.nbv3;
    const half * mrow  = (const half *) (p.mask + token*p.nbm1 + (st % p.mask_ne3)*p.nbm3);
    const int  * trow  = (const int  *) (p.top_k + token*p.nbt1 + st*p.nbt2);

    float qr[GW][KPL];
#pragma unroll
    for (int gi = 0; gi < GW; ++gi) {
        const int g = w + NW*gi;
        const float * qrow = (const float *) (p.q + token*p.nbq1 + (kvh*G + g)*p.nbq2 + st*p.nbq3);
#pragma unroll
        for (int i4 = 0; i4 < KPL/4; ++i4) {
            const float4 v = *(const float4 *) (qrow + qsa_w25d_qdim<k_type>(sub, 4*i4));
            qr[gi][4*i4 + 0] = v.x;
            qr[gi][4*i4 + 1] = v.y;
            qr[gi][4*i4 + 2] = v.z;
            qr[gi][4*i4 + 3] = v.w;
        }
    }

    float acc[GW][VPL];
    float M[GW];
    float L[GW];
#pragma unroll
    for (int gi = 0; gi < GW; ++gi) {
        M[gi] = -INFINITY;
        L[gi] = 0.0f;
#pragma unroll
        for (int e = 0; e < VPL; ++e) {
            acc[gi][e] = 0.0f;
        }
    }

    const int c_begin = split*p.cells_per_split;
    const int c_end   = min(p.width, c_begin + p.cells_per_split);

    for (int c0 = c_begin; c0 < c_end; c0 += WS) {
        // ---- prefetch: lane = cell (masked / out-of-range cells -> j = -1)
        int   jl = -1;
        float ml = -INFINITY;
        if (c0 + lane < c_end) {
            const int j = trow[c0 + lane];
            if (j >= 0 && j < p.n_kv) {
                const float m = __half2float(mrow[j]);
                if (m != -INFINITY) {
                    jl = j;
                    ml = m;
                }
            }
        }
        const int nb = (min(WS, c_end - c0) + NSLOT - 1)/NSLOT;

        for (int b = 0; b < nb; ++b) {
            const int   jb = __shfl_sync(0xffffffff, jl, b*NSLOT + slot, WS);
            const float mb = __shfl_sync(0xffffffff, ml, b*NSLOT + slot, WS);
            if (!__any_sync(0xffffffff, jb >= 0)) {
                continue; // whole batch masked (wave-uniform)
            }

            // ---- issue all gathers first: K piece for this lane's row slot, 8 V rows for this lane's dims
            const char * krow = kbase + (int64_t) max(jb, 0)*p.nbk1;
            float    vv[NSLOT][VPL];
            uint32_t vq[v_al4 ? NSLOT : 1][2]; // v_al4: raw dwords, decoded at the use so the score hides the latency
            bool     vok[v_al4 ? NSLOT : 1];
            uint32_t voff = 68*(lane/16) + 4*(lane & 15); // q8v2
#if defined(GGML_USE_HIP) && defined(__HIP_DEVICE_COMPILE__)
            if constexpr (q8v2) {
                __asm__("" : "+v"(voff)); // see qsa_w25d_sgpr
            }
#endif
            uint32_t kq[q8v2 ? QK8_0/4 + 1 : 1];
            if constexpr (q8v2) {
                const uint32_t * k4 = (const uint32_t *) (krow + (uint32_t) (68*(sub/2) + 32*(sub & 1)));
#pragma unroll
                for (int i = 0; i < QK8_0/4 + 1; ++i) {
                    kq[i] = k4[i];
                }
            }
#pragma unroll
            for (int i = 0; i < NSLOT; ++i) {
                const int ji = v_al4 ? qsa_w25d_readlane(jl, b*NSLOT + i) : __shfl_sync(0xffffffff, jl, b*NSLOT + i, WS);
                const char * vrow = vbase + (int64_t) max(ji, 0)*p.nbv1;
                if constexpr (q8v2) {
                    const uint32_t * v4 = (const uint32_t *) (const char *) (qsa_w25d_sgpr(vrow) + voff);
                    vq[i][0] = v4[0];
                    vq[i][1] = v4[1];
                    vok[i]   = ji >= 0;
                    continue;
                } else if constexpr (v_al4) {
                    const uint32_t * v4 = (const uint32_t *) (vrow + (uint32_t) (36*(lane/16) + 2*(lane & 8) + 4*(lane & 3)));
                    vq[i][0] = v4[0];
                    vq[i][1] = v4[1];
                    vok[i]   = ji >= 0;
                    continue;
                } else if constexpr (v_type == GGML_TYPE_F16) {
                    const uint2 raw = *(const uint2 *) (vrow + lane*VPL*sizeof(half));
                    const float2 f0 = __half22float2(*(const half2 *) &raw.x);
                    const float2 f1 = __half22float2(*(const half2 *) &raw.y);
                    vv[i][0] = f0.x; vv[i][1] = f0.y; vv[i][2] = f1.x; vv[i][3] = f1.y;
                } else if constexpr (v_type == GGML_TYPE_Q4_0) {
                    const block_q4_0 * blk = (const block_q4_0 *) vrow + (lane*VPL)/QK4_0;
                    const int          off = (lane*VPL) % QK4_0;
                    const uint8_t    * qs  = blk->qs + off % 16;
                    const float d = __half2float(blk->d);
                    const uint32_t lo = qsa_q4_load2(qs + 0);
                    const uint32_t hi = qsa_q4_load2(qs + 2);
                    const uint32_t x  = ((lo | (hi << 16)) >> (off >= 16 ? 4 : 0)) & 0x0F0F0F0Fu;
#pragma unroll
                    for (int e = 0; e < VPL; ++e) {
                        vv[i][e] = qsa_q4_deq(x, e, d, -8.0f*d);
                    }
                } else {
                    const block_q8_0 * blk = (const block_q8_0 *) vrow + (lane*VPL)/QK8_0;
                    const int          off = (lane*VPL) % QK8_0;
                    const float d = __half2float(blk->d);
                    const uint16_t lo = *(const uint16_t *) (blk->qs + off + 0);
                    const uint16_t hi = *(const uint16_t *) (blk->qs + off + 2);
                    vv[i][0] = d*(float) (int8_t) (lo & 0xFF);
                    vv[i][1] = d*(float) (int8_t) (lo >> 8);
                    vv[i][2] = d*(float) (int8_t) (hi & 0xFF);
                    vv[i][3] = d*(float) (int8_t) (hi >> 8);
                }
                if (ji < 0) {
#pragma unroll
                    for (int e = 0; e < VPL; ++e) {
                        vv[i][e] = 0.0f;
                    }
                }
            }

            uint32_t ksel = (sub & 1) != 0 ? QSA_W25D_SEL_B4 : QSA_W25D_SEL_B2; // q8v2
#if defined(GGML_USE_HIP) && defined(__HIP_DEVICE_COMPILE__)
            if constexpr (q8v2) {
                // no instruction: stays below the V loads (volatile) and above the score (which needs ksel), else the
                // scheduler sinks the V loads past the score to save registers and their latency is not hidden
                __asm__ volatile("" : "+v"(ksel));
            }
#endif

            // ---- score
            float s[GW];
#pragma unroll
            for (int gi = 0; gi < GW; ++gi) {
                s[gi] = 0.0f;
            }
            if constexpr (k_type == GGML_TYPE_F16) {
                const float4 * r4 = (const float4 *) krow;
                float4 raw[KPL/8];
#pragma unroll
                for (int k = 0; k < KPL/8; ++k) {
                    raw[k] = r4[sub + LPR*k];
                }
#pragma unroll
                for (int k = 0; k < KPL/8; ++k) {
                    const half2 * h2 = (const half2 *) &raw[k];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float2 f = __half22float2(h2[e]);
#pragma unroll
                        for (int gi = 0; gi < GW; ++gi) {
                            s[gi] += qr[gi][8*k + 2*e + 0]*f.x + qr[gi][8*k + 2*e + 1]*f.y;
                        }
                    }
                }
            } else if constexpr (q8v2) {
                const bool       odd = (sub & 1) != 0;
                const uint32_t dw  = kq[0] >> (odd ? 16 : 0);
                const float    d   = __half2float(*(const half *) &dw);
                float sb[GW];
#pragma unroll
                for (int gi = 0; gi < GW; ++gi) {
                    sb[gi] = 0.0f;
                }
#pragma unroll
                for (int i = 0; i < QK8_0/4; ++i) {
                    const uint32_t x = qsa_w25d_bytes(kq[i], kq[i + 1], ksel);
#pragma unroll
                    for (int h = 0; h < 2; ++h) { // same pairs, same order as below
                        const float k0 = qsa_w25d_i8f(x, 2*h + 0);
                        const float k1 = qsa_w25d_i8f(x, 2*h + 1);
#pragma unroll
                        for (int gi = 0; gi < GW; ++gi) {
                            sb[gi] += qr[gi][4*i + 2*h + 0]*k0 + qr[gi][4*i + 2*h + 1]*k1;
                        }
                    }
                }
#pragma unroll
                for (int gi = 0; gi < GW; ++gi) {
                    s[gi] = d*sb[gi];
                }
            } else {
                const block_q8_0 * blk = (const block_q8_0 *) krow + sub;
                const float d = __half2float(blk->d);
                const uint16_t * qs16 = (const uint16_t *) blk->qs;
                uint16_t q16[QK8_0/2];
#pragma unroll
                for (int i = 0; i < QK8_0/2; ++i) {
                    q16[i] = qs16[i];
                }
                float sb[GW];
#pragma unroll
                for (int gi = 0; gi < GW; ++gi) {
                    sb[gi] = 0.0f;
                }
#pragma unroll
                for (int i = 0; i < QK8_0/2; ++i) {
                    const float k0 = (float) (int8_t) (q16[i] & 0xFF);
                    const float k1 = (float) (int8_t) (q16[i] >> 8);
#pragma unroll
                    for (int gi = 0; gi < GW; ++gi) {
                        sb[gi] += qr[gi][2*i + 0]*k0 + qr[gi][2*i + 1]*k1;
                    }
                }
#pragma unroll
                for (int gi = 0; gi < GW; ++gi) {
                    s[gi] = d*sb[gi];
                }
            }
#pragma unroll
            for (int gi = 0; gi < GW; ++gi) {
#pragma unroll
                for (int off = 1; off < LPR; off <<= 1) {
                    s[gi] += q8v2 ? qsa_w25d_xor(s[gi], off) : __shfl_xor_sync(0xffffffff, s[gi], off, WS);
                }
                s[gi] = jb >= 0 ? s[gi]*p.scale + mb : -INFINITY;
            }

            // ---- online softmax over the NSLOT cells of the batch (all LPR lanes of a slot agree)
            float pe[GW];
#pragma unroll
            for (int gi = 0; gi < GW; ++gi) {
                float bm = s[gi];
#pragma unroll
                for (int off = LPR; off < WS; off <<= 1) {
                    bm = fmaxf(bm, q8v2 ? qsa_w25d_xor(bm, off) : __shfl_xor_sync(0xffffffff, bm, off, WS));
                }
                const float mnew = fmaxf(M[gi], bm);
                float alpha = 1.0f;
                pe[gi] = 0.0f;
                if (mnew != -INFINITY) { // wave-uniform
                    alpha  = expf(M[gi] - mnew);
                    pe[gi] = expf(s[gi] - mnew);
                }
                float bs = pe[gi];
#pragma unroll
                for (int off = LPR; off < WS; off <<= 1) {
                    bs += q8v2 ? qsa_w25d_xor(bs, off) : __shfl_xor_sync(0xffffffff, bs, off, WS);
                }
                L[gi] = L[gi]*alpha + bs;
                M[gi] = mnew;
#pragma unroll
                for (int e = 0; e < VPL; ++e) {
                    acc[gi][e] *= alpha;
                }
            }

            // ---- value
#pragma unroll
            for (int i = 0; i < NSLOT; ++i) {
                if constexpr (q8v2) {
                    const bool     odd = (lane & 8) != 0;
                    const uint32_t dw  = qsa_w25d_oct0(vq[i][0]) >> (odd ? 16 : 0);
                    const float    d   = vok[i] ? __half2float(*(const half *) &dw) : 0.0f;
                    const uint32_t xv  = qsa_w25d_bytes(vq[i][0], vq[i][1], odd ? QSA_W25D_SEL_B4 : QSA_W25D_SEL_B2);
                    const uint32_t x   = vok[i] ? xv : 0; // +0 for a masked cell, as below
#pragma unroll
                    for (int e = 0; e < VPL; ++e) {
                        vv[i][e] = d*qsa_w25d_i8f(x, e);
                    }
                } else if constexpr (v_al4) {
                    const bool     odd = (lane & 8) != 0;
                    const uint32_t dw  = qsa_w25d_quad0(vq[i][0]) >> (odd ? 16 : 0);
                    const float    d   = vok[i] ? __half2float(*(const half *) &dw) : 0.0f;
                    const uint32_t x   = odd ? vq[i][1] : ((vq[i][0] >> 16) | (vq[i][1] << 16));
                    const uint32_t n   = (x >> (lane & 4)) & 0x0F0F0F0Fu;
#pragma unroll
                    for (int e = 0; e < VPL; ++e) {
                        vv[i][e] = qsa_q4_deq(n, e, d, -8.0f*d);
                    }
                }
#pragma unroll
                for (int gi = 0; gi < GW; ++gi) {
                    const float pi = v_al4 ? __int_as_float(qsa_w25d_readlane(__float_as_int(pe[gi]), i*LPR)) :
                        __shfl_sync(0xffffffff, pe[gi], i*LPR, WS);
#pragma unroll
                    for (int e = 0; e < VPL; ++e) {
                        acc[gi][e] += pi*vv[i][e];
                    }
                }
            }
        }
    }

    const int64_t n_rows = (int64_t) p.n_head*p.n_tps*p.n_stream;
#pragma unroll
    for (int gi = 0; gi < GW; ++gi) {
        const int h = kvh*G + w + NW*gi;
        const int64_t row = h + (int64_t) p.n_head*(token + (int64_t) p.n_tps*st);
        float4 o = make_float4(acc[gi][0], acc[gi][1], acc[gi][2], acc[gi][3]);
        if (p.n_split == 1) {
            const float inv = L[gi] > 0.0f ? 1.0f/L[gi] : 0.0f;
            o.x *= inv; o.y *= inv; o.z *= inv; o.w *= inv;
            if constexpr (sigmoid) qsa_sigmoid_apply(o, p.sigmoid, row, lane*VPL);
            *(float4 *) (p.dst + row*D + lane*VPL) = o;
        } else {
            *(float4 *) (p.part_o + (split*n_rows + row)*D + lane*VPL) = o;
            if (lane == 0) {
                p.part_ml[split*n_rows + row] = make_float2(M[gi], L[gi]);
            }
        }
    }
    } // WS == 64
}

// grid (n_rows, D/CD), 256 threads = NG split groups x NQ float4 dims
template <int D, bool sigmoid = false>
static __global__ void __launch_bounds__(256, 1) k_qsa_sparse_combine_w25d(
        const float * part_o, const float2 * part_ml, float * dst, const int n_split, const int64_t n_rows,
        const qsa_sigmoid_params sig = {}) {
    constexpr int WS = ggml_cuda_get_physical_warp_size();
    constexpr int NT = 256;
    constexpr int CD = 64;
    constexpr int NQ = CD/4;
    constexpr int NG = NT/NQ;
    static_assert(D % CD == 0, "W25D combine");

    __shared__ float  sred[NT/WS];
    __shared__ float4 so[NG][NQ];
    __shared__ float  sl[NG];

    const int64_t row = blockIdx.x;
    const int     d0  = blockIdx.y*CD;
    const int     t   = threadIdx.x;
    const int     q   = t % NQ;
    const int     sg  = t / NQ;

    float M = -INFINITY;
    for (int s = t; s < n_split; s += NT) {
        M = fmaxf(M, part_ml[s*n_rows + row].x);
    }
    M = warp_reduce_max<WS>(M);
    if (t % WS == 0) {
        sred[t/WS] = M;
    }
    __syncthreads();
    M = sred[0];
#pragma unroll
    for (int i = 1; i < NT/WS; ++i) {
        M = fmaxf(M, sred[i]);
    }

    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float  L = 0.0f;
    if (M != -INFINITY) {
#pragma unroll 4
        for (int s = sg; s < n_split; s += NG) {
            const float2 ml = part_ml[s*n_rows + row];
            const float4 v  = *(const float4 *) (part_o + (s*n_rows + row)*D + d0 + 4*q);
            const float  wt = ml.x == -INFINITY ? 0.0f : expf(ml.x - M);
            L   += wt*ml.y;
            o.x += wt*v.x; o.y += wt*v.y; o.z += wt*v.z; o.w += wt*v.w;
        }
    }
    so[sg][q] = o;
    if (q == 0) {
        sl[sg] = L;
    }
    __syncthreads();

    if (t < NQ) {
        float4 r  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float  Ls = 0.0f;
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            const float4 v = so[g][t];
            r.x += v.x; r.y += v.y; r.z += v.z; r.w += v.w;
            Ls  += sl[g];
        }
        const float inv = Ls > 0.0f ? 1.0f/Ls : 0.0f;
        r.x *= inv; r.y *= inv; r.z *= inv; r.w *= inv;
        if constexpr (sigmoid) qsa_sigmoid_apply(r, sig, row, d0 + 4*t);
        *(float4 *) (dst + row*D + d0 + 4*t) = r;
    }
}

// ---------------------------------------------------------------------------------------------
// W29B: prefill path (default ON for >= 16 query tokens; GGML_HIP_QSA_PREFILL_W29B=0 -> W25D).
//
// Profile (MI210, Qwen4 pp24k, F16 K/V, n_tps = 2048, G = 8, width = 2051): W25D attn 11.9 ms per call,
// n_split = 1 (no combine). Not HBM bound (~2.3 GB of unique K/V per call) and not FMA bound (34 GFMA =
// 3 ms at the vector peak): issue bound. Of ~1000 static instructions in the W25D loop only ~90 are
// FMAs. The rest is overhead that every wave repeats for every 8-cell batch:
//   - 44 ds_bpermute shuffles (each with lane-index math and an LDS round trip) for jb/mb/ji, the
//     pe broadcasts and the xor reductions;
//   - 8 V row gathers per lane: 64-bit address math, a load and an f16/int8 convert per row;
//   - the same K/V rows gathered and converted again by every one of the NW = 4 waves (G = 8: 2 heads
//     per wave), so 4x the conversion and address work.
// W29B keeps W25D's per-lane arithmetic as it is (same lane = (slot, sub) layout, same expressions in
// the same order, same xor pairings), so the result is bit-identical to W25D, partials and combine
// included. What changes is where the operands come from:
//   - staging: the 256 threads of the workgroup gather one 8-cell batch together (thread = (cell,
//     8 dims): one 16 B F16 load or one d + 4 x 2 B Q8_0 loads per K and per V row piece), convert it
//     once to fp32 (exact: f16->f32 and int8->f32; Q8_0 V is d*q, the same single rounding W25D does)
//     and write it to LDS. Each wave then reads its K piece and V dims with ds_read_b128 only.
//     Pipelined: indices load two batches ahead, K/V/mask one batch ahead, behind the compute;
//   - jb/mb come from LDS, the pe broadcasts are v_readlane (exact value of lane i*LPR), and the xor
//     reductions use DPP quad_perm (xor 1, 2), ds_swizzle (xor 4, 16), DPP row_ror:8 (xor 8) and one
//     ds_bpermute (xor 32): the same lane pairings as __shfl_xor_sync, so the same bits.
// LDS 17.7 KB per workgroup (fp32 K padded to 36 floats per 32-dim piece: conflict-free ds_read_b128).

static bool qsa_w29b() {
    static const bool v = qsa_env_int("GGML_HIP_QSA_PREFILL_W29B", 1) != 0;
    return v;
}

// minimum query tokens (n_tps*n_stream) for W29B; below this W25D (decode / MTP verify) is used
static int qsa_w29b_min_tokens() {
    static const int v = std::max(1, qsa_env_int("GGML_HIP_QSA_PREFILL_W29B_MIN_TOKENS", 16));
    return v;
}

// v from lane (lane ^ OFF), OFF in {1, 2, 4, 8, 16, 32}: the value __shfl_xor_sync(v, OFF, 64) returns
template <int OFF>
static __device__ __forceinline__ float qsa_w29b_xor(const float v) {
    const int x = __float_as_int(v);
    int r;
    if constexpr (OFF == 1) {
        r = __builtin_amdgcn_update_dpp(0, x, 0xB1, 0xF, 0xF, false);  // quad_perm:[1,0,3,2]
    } else if constexpr (OFF == 2) {
        r = __builtin_amdgcn_update_dpp(0, x, 0x4E, 0xF, 0xF, false);  // quad_perm:[2,3,0,1]
    } else if constexpr (OFF == 4) {
        r = __builtin_amdgcn_ds_swizzle(x, (4 << 10) | 0x1F);          // bitmask: and 0x1F, xor 4
    } else if constexpr (OFF == 8) {
        r = __builtin_amdgcn_update_dpp(0, x, 0x128, 0xF, 0xF, false); // row_ror:8 (== xor 8 in a row of 16)
    } else if constexpr (OFF == 16) {
        r = __builtin_amdgcn_ds_swizzle(x, (16 << 10) | 0x1F);         // bitmask: and 0x1F, xor 16
    } else {
        static_assert(OFF == 32, "W29B xor");
        r = __builtin_amdgcn_ds_bpermute((int) ((__lane_id() ^ 32) << 2), x);
    }
    return __int_as_float(r);
}

template <int D, int G, ggml_type k_type, ggml_type v_type, bool sigmoid = false>
// G <= 8 fits 168 VGPRs (3 waves/SIMD) spill-free; G = 12 needs 230 (2 waves/SIMD)
static __global__ void __launch_bounds__(D, G <= 8 ? 3 : 2) k_qsa_sparse_attn_w29b(const qsa_params p) {
    constexpr int WS    = ggml_cuda_get_physical_warp_size();
    constexpr int NW    = D/WS;
    constexpr int GW    = (G + NW - 1)/NW; // heads per wave
    constexpr int LPR   = 8;               // lanes per K row (score)
    constexpr int NSLOT = WS/LPR;          // K rows per batch
    constexpr int KPL   = D/LPR;           // K elements per score lane
    constexpr int VPL   = D/WS;            // V dims per value lane
    constexpr int KPAD  = KPL + 4;         // LDS stride of a K piece (floats)
    constexpr int SPT   = 8;               // dims per staging thread
    constexpr int TPC   = D/SPT;           // staging threads per cell
    if constexpr (WS != 64 || D != 256) {
        NO_DEVICE_CODE; // wave32 targets never launch W29B (host checks warp_size == 64)
    } else {
    static_assert(KPL == QK8_0 && VPL == 4 && TPC*NSLOT == D && QK8_0 % SPT == 0, "W29B layout");
    static_assert(G < NW || G % NW == 0, "W29B: heads must split evenly across waves");

    __shared__ __align__(16) float sK [NSLOT][LPR][KPAD];
    __shared__ __align__(16) float sV [NSLOT][D];
    __shared__               float sKd[NSLOT][LPR];
    __shared__               int   sJ [NSLOT];
    __shared__               float sM [NSLOT];

    const int lane   = threadIdx.x % WS;
    const int w      = threadIdx.x / WS;
    const bool active = w < G;             // G < NW: spare waves only stage
    const int sub    = lane % LPR;
    const int slot   = lane / LPR;
    const int token  = blockIdx.x;
    const int kvh    = blockIdx.y;
    const int st     = blockIdx.z / p.n_split;
    const int split  = blockIdx.z % p.n_split;

    // staging role: cell scell of the batch, dims [SPT*sq, SPT*sq + SPT)
    const int scell  = threadIdx.x / TPC;
    const int sq     = threadIdx.x % TPC;

    const char * kbase = p.k + kvh*p.nbk2 + st*p.nbk3;
    const char * vbase = p.v + kvh*p.nbv2 + st*p.nbv3;
    const half * mrow  = (const half *) (p.mask + token*p.nbm1 + (st % p.mask_ne3)*p.nbm3);
    const int  * trow  = (const int  *) (p.top_k + token*p.nbt1 + st*p.nbt2);

    float qr[GW][KPL];
#pragma unroll
    for (int gi = 0; gi < GW; ++gi) {
        const int g = active ? w + NW*gi : 0;
        const float * qrow = (const float *) (p.q + token*p.nbq1 + (kvh*G + g)*p.nbq2 + st*p.nbq3);
#pragma unroll
        for (int i4 = 0; i4 < KPL/4; ++i4) {
            const float4 v = *(const float4 *) (qrow + qsa_w25d_qdim<k_type>(sub, 4*i4));
            qr[gi][4*i4 + 0] = v.x;
            qr[gi][4*i4 + 1] = v.y;
            qr[gi][4*i4 + 2] = v.z;
            qr[gi][4*i4 + 3] = v.w;
        }
    }

    float acc[GW][VPL];
    float M[GW];
    float L[GW];
#pragma unroll
    for (int gi = 0; gi < GW; ++gi) {
        M[gi] = -INFINITY;
        L[gi] = 0.0f;
#pragma unroll
        for (int e = 0; e < VPL; ++e) {
            acc[gi][e] = 0.0f;
        }
    }

    const int c_begin = split*p.cells_per_split;
    const int c_end   = min(p.width, c_begin + p.cells_per_split);
    // W25D batches: cells c_begin + NSLOT*m + slot, cells >= c_end masked
    const int nbatch  = c_end > c_begin ? (c_end - c_begin + NSLOT - 1)/NSLOT : 0;

    // raw top-k index of this thread's staging cell in batch m (-1: past the split)
    auto load_idx = [&](const int m) -> int {
        const int c = c_begin + NSLOT*m + scell;
        return (m < nbatch && c < c_end) ? trow[c] : -1;
    };

    // staging registers for one batch
    int   r_j = -1;           // in-range row index or -1
    half  r_m = __float2half(0.0f);
    float4 r_k4, r_v4;        // F16: 8 halves of K / V
    half  r_kd, r_vd;         // Q8_0: block scales
    uint16_t r_kq[SPT/2], r_vq[SPT/2];

    auto load_kv = [&](const int jraw) {
        r_j = (jraw >= 0 && jraw < p.n_kv) ? jraw : -1;
        const int jc = max(r_j, 0);
        const char * krow = kbase + (int64_t) jc*p.nbk1;
        const char * vrow = vbase + (int64_t) jc*p.nbv1;
        if (r_j >= 0) {
            r_m = mrow[r_j];
        }
        if constexpr (k_type == GGML_TYPE_F16) {
            r_k4 = ((const float4 *) krow)[sq];
            r_v4 = ((const float4 *) vrow)[sq];
        } else {
            const block_q8_0 * kb = (const block_q8_0 *) krow + (SPT*sq)/QK8_0;
            using v_block = std::conditional_t<v_type == GGML_TYPE_Q4_0, block_q4_0, block_q8_0>;
            const v_block * vb = (const v_block *) vrow + (SPT*sq)/QK8_0;
            const int off  = (SPT*sq) % QK8_0;
            const int voff = v_type == GGML_TYPE_Q4_0 ? off % 16 : off; // Q4_0: byte j holds elements j and j + 16
            r_kd = kb->d;
            r_vd = vb->d;
#pragma unroll
            for (int u = 0; u < SPT/2; ++u) {
                r_kq[u] = *(const uint16_t *) (kb->qs + off + 2*u);
                if constexpr (v_type == GGML_TYPE_Q4_0) {
                    r_vq[u] = (uint16_t) qsa_q4_load2(vb->qs + voff + 2*u);
                } else {
                    r_vq[u] = *(const uint16_t *) (vb->qs + voff + 2*u);
                }
            }
        }
    };

    auto store_stage = [&]() {
        const float m     = r_j >= 0 ? __half2float(r_m) : -INFINITY;
        const bool  valid = r_j >= 0 && m != -INFINITY; // == W25D's jl >= 0
        if (sq == 0) {
            sJ[scell] = valid ? r_j : -1;
            sM[scell] = valid ? m : -INFINITY;
        }
        float kf[SPT];
        float vf[SPT];
        int   ksub, ki0;
        if constexpr (k_type == GGML_TYPE_F16) {
            const half2 * kh = (const half2 *) &r_k4;
            const half2 * vh = (const half2 *) &r_v4;
#pragma unroll
            for (int e = 0; e < SPT/2; ++e) {
                const float2 a = __half22float2(kh[e]);
                const float2 b = __half22float2(vh[e]);
                kf[2*e + 0] = a.x; kf[2*e + 1] = a.y;
                vf[2*e + 0] = b.x; vf[2*e + 1] = b.y;
            }
            // 16 B piece sq is read by score lane sub = sq % LPR as elements [SPT*(sq/LPR), +SPT) (qsa_w25d_qdim)
            ksub = sq % LPR;
            ki0  = SPT*(sq / LPR);
        } else {
            const float kd = __half2float(r_kd);
            const float vd = __half2float(r_vd);
#pragma unroll
            for (int u = 0; u < SPT/2; ++u) {
                kf[2*u + 0] = (float) (int8_t) (r_kq[u] & 0xFF);
                kf[2*u + 1] = (float) (int8_t) (r_kq[u] >> 8);
                if constexpr (v_type == GGML_TYPE_Q4_0) {
                    const uint32_t x = ((uint32_t) r_vq[u] >> ((SPT*sq) % QK4_0 >= 16 ? 4 : 0)) & 0x0F0Fu;
                    vf[2*u + 0] = qsa_q4_deq(x, 0, vd, -8.0f*vd);
                    vf[2*u + 1] = qsa_q4_deq(x, 1, vd, -8.0f*vd);
                } else {
                    vf[2*u + 0] = vd*(float) (int8_t) (r_vq[u] & 0xFF);
                    vf[2*u + 1] = vd*(float) (int8_t) (r_vq[u] >> 8);
                }
            }
            // block sq/(QK8_0/SPT) is score lane sub's whole piece
            ksub = sq / (QK8_0/SPT);
            ki0  = SPT*(sq % (QK8_0/SPT));
            if (ki0 == 0) {
                sKd[scell][ksub] = kd;
            }
        }
        if (!valid) {
#pragma unroll
            for (int e = 0; e < SPT; ++e) {
                vf[e] = 0.0f; // W25D zeroes the V of masked cells
            }
        }
        float4 * kd4 = (float4 *) &sK[scell][ksub][ki0];
        float4 * vd4 = (float4 *) &sV[scell][SPT*sq];
        kd4[0] = make_float4(kf[0], kf[1], kf[2], kf[3]);
        kd4[1] = make_float4(kf[4], kf[5], kf[6], kf[7]);
        vd4[0] = make_float4(vf[0], vf[1], vf[2], vf[3]);
        vd4[1] = make_float4(vf[4], vf[5], vf[6], vf[7]);
    };

    int j_ahead = load_idx(1);
    load_kv(load_idx(0));

    for (int m = 0; m < nbatch; ++m) {
        __syncthreads(); // batch m-1 compute done with LDS
        store_stage();
        __syncthreads();

        // prefetch behind the compute: indices of batch m+2, K/V/mask of batch m+1
        const int j_next = load_idx(m + 2);
        if (m + 1 < nbatch) {
            load_kv(j_ahead);
        }
        j_ahead = j_next;

        if (!active) {
            continue;
        }

        const int   jb = sJ[slot];
        const float mb = sM[slot];
        if (!__any(jb >= 0)) {
            continue; // whole batch masked (workgroup-uniform)
        }

        // ---- operands (fp32, already converted by the staging)
        // K piece: Q8_0 preloads it, F16 reads 8 floats per k step in the score loop (fewer live VGPRs)
        float kf[k_type == GGML_TYPE_F16 ? 1 : KPL];
        if constexpr (k_type != GGML_TYPE_F16) {
#pragma unroll
            for (int i4 = 0; i4 < KPL/4; ++i4) {
                const float4 v = *(const float4 *) &sK[slot][sub][4*i4];
                kf[4*i4 + 0] = v.x; kf[4*i4 + 1] = v.y; kf[4*i4 + 2] = v.z; kf[4*i4 + 3] = v.w;
            }
        }
        // GW = 1: preload all NSLOT V rows (latency hidden by the score); GW >= 2: read each row at its
        // use in the value loop (saves 28 live VGPRs: G = 8 occupancy 2 -> 3, G = 12 Q8_0 spill-free)
        constexpr bool VPRE = GW == 1;
        float vv[VPRE ? NSLOT : 1][VPL];
        if constexpr (VPRE) {
#pragma unroll
            for (int i = 0; i < NSLOT; ++i) {
                const float4 v = *(const float4 *) &sV[i][lane*VPL];
                vv[i][0] = v.x; vv[i][1] = v.y; vv[i][2] = v.z; vv[i][3] = v.w;
            }
        }

        // ---- score (W25D expressions, same order)
        float s[GW];
#pragma unroll
        for (int gi = 0; gi < GW; ++gi) {
            s[gi] = 0.0f;
        }
        if constexpr (k_type == GGML_TYPE_F16) {
#pragma unroll
            for (int k = 0; k < KPL/8; ++k) {
                const float4 k0 = *(const float4 *) &sK[slot][sub][8*k + 0];
                const float4 k1 = *(const float4 *) &sK[slot][sub][8*k + 4];
                const float kk[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    float2 f;
                    f.x = kk[2*e + 0];
                    f.y = kk[2*e + 1];
#pragma unroll
                    for (int gi = 0; gi < GW; ++gi) {
                        s[gi] += qr[gi][8*k + 2*e + 0]*f.x + qr[gi][8*k + 2*e + 1]*f.y;
                    }
                }
            }
        } else {
            const float d = sKd[slot][sub];
            float sb[GW];
#pragma unroll
            for (int gi = 0; gi < GW; ++gi) {
                sb[gi] = 0.0f;
            }
#pragma unroll
            for (int i = 0; i < QK8_0/2; ++i) {
                const float k0 = kf[2*i + 0];
                const float k1 = kf[2*i + 1];
#pragma unroll
                for (int gi = 0; gi < GW; ++gi) {
                    sb[gi] += qr[gi][2*i + 0]*k0 + qr[gi][2*i + 1]*k1;
                }
            }
#pragma unroll
            for (int gi = 0; gi < GW; ++gi) {
                s[gi] = d*sb[gi];
            }
        }
#pragma unroll
        for (int gi = 0; gi < GW; ++gi) {
            s[gi] += qsa_w29b_xor<1>(s[gi]);
            s[gi] += qsa_w29b_xor<2>(s[gi]);
            s[gi] += qsa_w29b_xor<4>(s[gi]);
            s[gi] = jb >= 0 ? s[gi]*p.scale + mb : -INFINITY;
        }

        // ---- online softmax over the NSLOT cells of the batch
        float pe[GW];
#pragma unroll
        for (int gi = 0; gi < GW; ++gi) {
            float bm = s[gi];
            bm = fmaxf(bm, qsa_w29b_xor< 8>(bm));
            bm = fmaxf(bm, qsa_w29b_xor<16>(bm));
            bm = fmaxf(bm, qsa_w29b_xor<32>(bm));
            const float mnew = fmaxf(M[gi], bm);
            float alpha = 1.0f;
            pe[gi] = 0.0f;
            if (mnew != -INFINITY) { // wave-uniform
                alpha  = expf(M[gi] - mnew);
                pe[gi] = expf(s[gi] - mnew);
            }
            float bs = pe[gi];
            bs += qsa_w29b_xor< 8>(bs);
            bs += qsa_w29b_xor<16>(bs);
            bs += qsa_w29b_xor<32>(bs);
            L[gi] = L[gi]*alpha + bs;
            M[gi] = mnew;
#pragma unroll
            for (int e = 0; e < VPL; ++e) {
                acc[gi][e] *= alpha;
            }
        }

        // ---- value
#pragma unroll
        for (int i = 0; i < NSLOT; ++i) {
            float vi[VPL];
            if constexpr (VPRE) {
#pragma unroll
                for (int e = 0; e < VPL; ++e) {
                    vi[e] = vv[i][e];
                }
            } else {
                const float4 v = *(const float4 *) &sV[i][lane*VPL];
                vi[0] = v.x; vi[1] = v.y; vi[2] = v.z; vi[3] = v.w;
            }
#pragma unroll
            for (int gi = 0; gi < GW; ++gi) {
                const float pi = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(pe[gi]), i*LPR));
#pragma unroll
                for (int e = 0; e < VPL; ++e) {
                    acc[gi][e] += pi*vi[e];
                }
            }
        }
    }

    if (!active) {
        return;
    }
    const int64_t n_rows = (int64_t) p.n_head*p.n_tps*p.n_stream;
#pragma unroll
    for (int gi = 0; gi < GW; ++gi) {
        const int h = kvh*G + w + NW*gi;
        const int64_t row = h + (int64_t) p.n_head*(token + (int64_t) p.n_tps*st);
        float4 o = make_float4(acc[gi][0], acc[gi][1], acc[gi][2], acc[gi][3]);
        if (p.n_split == 1) {
            const float inv = L[gi] > 0.0f ? 1.0f/L[gi] : 0.0f;
            o.x *= inv; o.y *= inv; o.z *= inv; o.w *= inv;
            if constexpr (sigmoid) qsa_sigmoid_apply(o, p.sigmoid, row, lane*VPL);
            *(float4 *) (p.dst + row*D + lane*VPL) = o;
        } else {
            *(float4 *) (p.part_o + (split*n_rows + row)*D + lane*VPL) = o;
            if (lane == 0) {
                p.part_ml[split*n_rows + row] = make_float2(M[gi], L[gi]);
            }
        }
    }
    } // WS == 64
}

#if defined(GGML_USE_HIP)
#include "qsa-sparse-w32x.cuh"
#endif

// ---------------------------------------------------------------------------------------------
// host

template <int D, int G, ggml_type k_type, ggml_type v_type>
static void qsa_launch(ggml_backend_cuda_context & ctx, qsa_params p, const int n_chunks) {
    cudaStream_t stream = ctx.stream();

    // V follows K: F16 with F16, Q8_0 or Q4_0 (both 2 B aligned) with Q8_0
    static_assert(k_type == v_type || (k_type == GGML_TYPE_Q8_0 && v_type == GGML_TYPE_Q4_0), "QSA K/V types");
    // W25D needs wave64 (gfx9 CDNA) and 16 B aligned q rows / F16 K rows, 8 B aligned F16 V rows
    const bool aligned = ((uintptr_t) p.q % 16 == 0) && p.nbq1 % 16 == 0 && p.nbq2 % 16 == 0 && p.nbq3 % 16 == 0 &&
        (k_type != GGML_TYPE_F16 || (((uintptr_t) p.k % 16 == 0) && p.nbk1 % 16 == 0 && p.nbk2 % 16 == 0 && p.nbk3 % 16 == 0 &&
                                   ((uintptr_t) p.v %  8 == 0) && p.nbv1 %  8 == 0 && p.nbv2 %  8 == 0 && p.nbv3 %  8 == 0)) &&
        (k_type != GGML_TYPE_Q8_0 || (((uintptr_t) p.k % 2 == 0) && p.nbk1 % 2 == 0 && p.nbk2 % 2 == 0 && p.nbk3 % 2 == 0 &&
                                    ((uintptr_t) p.v % 2 == 0) && p.nbv1 % 2 == 0 && p.nbv2 % 2 == 0 && p.nbv3 % 2 == 0));
    const bool w25d = qsa_w25d() && D == 256 && G <= 12 && ggml_cuda_info().devices[ctx.device].warp_size == 64 && aligned;
    // W29B stages F16 V with 16 B loads as well
    const bool w29b = w25d && qsa_w29b() && (int64_t) p.n_tps*p.n_stream >= qsa_w29b_min_tokens() &&
        (k_type != GGML_TYPE_F16 || (((uintptr_t) p.v % 16 == 0) && p.nbv1 % 16 == 0 && p.nbv2 % 16 == 0 && p.nbv3 % 16 == 0));

    const int nsm         = ggml_cuda_info().devices[ctx.device].nsm;
    const int64_t n_base  = (int64_t) p.n_tps*p.n_head_kv*p.n_stream;
    const int64_t target  = 4*(int64_t) nsm;
    int n_split = 1;
    bool round16 = false; // W37C
#if defined(GGML_USE_HIP)
    // W36B: MIN_ROWS > 0 can only widen the W32X route (W32X needs 4 B K/V alignment, checked in qsa_w32x_ok)
    const bool w32x_rows = w25d && qsa_w29b() && qsa_w32x_min_rows() > 0 &&
        (int64_t) p.n_tps*p.n_stream >= qsa_w32x_min_rows();
    // a gated split without SPLIT_SIG falls back to W25D/W29B: keep their split
    round16 = qsa_w32x_split_round() && (w29b || w32x_rows) && qsa_w32x_ok<D, G>(ctx, p) &&
        (p.sigmoid.gate == nullptr || qsa_w32x_split_sig());
#endif
    if (qsa_w23c()) {
        // cell-granular: aim for >= target WGs, each split >= min_cells cells, balanced
        const int min_cells = qsa_w23c_min_cells();
        const int max_split = std::max(1, (p.width + min_cells - 1)/min_cells);
        if (n_base < target) {
            const int64_t want = round16 ? std::max<int64_t>(1, target/n_base) : (target + n_base - 1)/n_base;
            n_split = (int) std::min<int64_t>(max_split, want);
        }
        p.cells_per_split = (p.width + n_split - 1)/n_split;
        if (round16 && n_split > 1) {
            p.cells_per_split = GGML_PAD(p.cells_per_split, 16);
        }
        n_split = (p.width + p.cells_per_split - 1)/p.cells_per_split;
    } else {
        if (n_base < target) {
            n_split = (int) std::min<int64_t>(n_chunks, (target + n_base - 1)/n_base);
        }
        const int chunks_per_split = (n_chunks + n_split - 1)/n_split;
        n_split = (n_chunks + chunks_per_split - 1)/chunks_per_split;
        p.cells_per_split = chunks_per_split*D;
    }
    p.n_split = n_split;

    const int64_t n_rows = (int64_t) p.n_head*p.n_tps*p.n_stream;

    ggml_cuda_pool_alloc<float>  part_o (ctx.pool());
    ggml_cuda_pool_alloc<float2> part_ml(ctx.pool());
    if (n_split > 1) {
        part_o.alloc(n_split*n_rows*D);
        part_ml.alloc(n_split*n_rows);
        p.part_o  = part_o.get();
        p.part_ml = part_ml.get();
    }

#if defined(GGML_USE_HIP)
    if ((w29b || w32x_rows) && qsa_w32x_try<D, G, k_type, v_type>(ctx, p)) {
        return;
    }
#endif

    const dim3 grid(p.n_tps, p.n_head_kv, p.n_stream*n_split);
    // G = 16 keeps 128 q floats per lane in VGPRs and spills (~90 VGPRs): stays on the W23C kernel
    if constexpr (G <= 12) {
        if (w25d) {
            ggml_cuda_fa_sigmoid_epi & epi = g_fa_sigmoid_epi;
            const bool sigmoid = p.sigmoid.gate != nullptr;
            if (sigmoid) {
                p.dst = epi.out;
                ctx.q8_m1_preq_invalidate_if_overlap(p.dst, n_rows*D*sizeof(float));
                epi.consumed = true;
            }
            // whole 36-byte Q4_0 / 68-byte Q8_0 block pairs on dword boundaries: dword loads
            constexpr bool v_q4 = v_type == GGML_TYPE_Q4_0;
            constexpr bool v_q8 = v_type == GGML_TYPE_Q8_0;
            constexpr bool v_q  = v_q4 || v_q8;
            const bool v_al4 = v_q && (uintptr_t) p.v % 4 == 0 && p.nbv1 % 4 == 0 && p.nbv2 % 4 == 0 && p.nbv3 % 4 == 0 &&
                (!v_q8 || (qsa_w25d_q8v2() && (uintptr_t) p.k % 4 == 0 && p.nbk1 % 4 == 0 && p.nbk2 % 4 == 0 && p.nbk3 % 4 == 0));
            if (w29b && sigmoid && n_split == 1) {
                k_qsa_sparse_attn_w29b<D, G, k_type, v_type, true><<<grid, D, 0, stream>>>(p);
            } else if (w29b) {
                k_qsa_sparse_attn_w29b<D, G, k_type, v_type><<<grid, D, 0, stream>>>(p);
            } else if (v_al4 && sigmoid && n_split == 1) {
                k_qsa_sparse_attn_w25d<D, G, k_type, v_type, true, v_q><<<grid, D, 0, stream>>>(p);
            } else if (v_al4) {
                k_qsa_sparse_attn_w25d<D, G, k_type, v_type, false, v_q><<<grid, D, 0, stream>>>(p);
            } else if (sigmoid && n_split == 1) {
                k_qsa_sparse_attn_w25d<D, G, k_type, v_type, true><<<grid, D, 0, stream>>>(p);
            } else {
                k_qsa_sparse_attn_w25d<D, G, k_type, v_type><<<grid, D, 0, stream>>>(p);
            }
            if (n_split > 1) {
                const dim3 grid_c(n_rows, D/64);
                if (sigmoid) {
                    k_qsa_sparse_combine_w25d<D, true><<<grid_c, 256, 0, stream>>>(
                        p.part_o, p.part_ml, p.dst, n_split, n_rows, p.sigmoid);
                } else {
                    k_qsa_sparse_combine_w25d<D><<<grid_c, 256, 0, stream>>>(p.part_o, p.part_ml, p.dst, n_split, n_rows);
                }
            }
            return;
        }
    }
    k_qsa_sparse_attn<D, G, k_type, v_type><<<grid, D, 0, stream>>>(p);

    if (n_split > 1) {
        k_qsa_sparse_combine<D><<<n_rows, D, 0, stream>>>(p.part_o, p.part_ml, p.dst, n_split, n_rows);
    }
}

template <int D, ggml_type k_type, ggml_type v_type>
static bool qsa_dispatch_g(ggml_backend_cuda_context & ctx, const qsa_params & p, const int G, const int n_chunks) {
    switch (G) {
        case  1: qsa_launch<D,  1, k_type, v_type>(ctx, p, n_chunks); return true;
        case  2: qsa_launch<D,  2, k_type, v_type>(ctx, p, n_chunks); return true;
        case  4: qsa_launch<D,  4, k_type, v_type>(ctx, p, n_chunks); return true;
        case  8: qsa_launch<D,  8, k_type, v_type>(ctx, p, n_chunks); return true;
        case 12: qsa_launch<D, 12, k_type, v_type>(ctx, p, n_chunks); return true;
        case 16: qsa_launch<D, 16, k_type, v_type>(ctx, p, n_chunks); return true;
        default: return false; // caller reports the reject
    }
}

bool ggml_cuda_qsa_sparse_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    // [TAG_QSA_DIRECT_SPARSE] direct graphs carry no -inf top-k mask: the dense fallback would be silently wrong
    const bool direct = dst->op == GGML_OP_FLASH_ATTN_EXT && dst->src[6] && dst->src[3] == dst->src[6] &&
        dst->src[5] && dst->op_params[GGML_FLASH_ATTN_EXT_OP_PARAM_N_KV_MAX] == dst->src[5]->ne[0];
    if (!qsa_enabled()) {
        if (direct) GGML_ABORT("QSA direct-sparse graph but qsa sparse is disabled (set LLAMA_QSA_DIRECT_SPARSE=0)");
        return false;
    }

    // [FOLD-GUARD-H12] Shared H12 fusion predicate + loud slot-4 clobber / mask-mismatch guard
    const ggml_qsa_h12_plan_result plan = ggml_qsa_h12_plan(
            dst, qsa_min_kv_ratio(dst), qsa_max_tokens(), /*require_device_mem=*/ true);
    if (plan.status == GGML_QSA_H12_ERROR_SLOT4_CLOBBER) {
        GGML_ABORT("FOLD-GUARD-H12: %s at %s (op_params[4]=%d, op_params[5]=%d)",
                   plan.why, dst->name, plan.n_kv_max, plan.n_seq);
    }
    if (plan.status == GGML_QSA_H12_ERROR_MASK_MISMATCH) {
        if (qsa_strict_guard()) {
            GGML_ABORT("FOLD-GUARD-H12: %s at %s (op_params[4]=%d, op_params[5]=%d)",
                       plan.why, dst->name, plan.n_kv_max, plan.n_seq);
        }
        qsa_reject(dst, plan.why);
        return false;
    }
    if (plan.status != GGML_QSA_H12_FUSE) {
        if (direct) GGML_ABORT("QSA direct-sparse graph cannot fuse at %s: %s (set LLAMA_QSA_DIRECT_SPARSE=0)", dst->name, plan.why ? plan.why : "?");
        if (plan.why) {
            qsa_reject(dst, plan.why);
        }
        return false;
    }

    const ggml_tensor * q    = dst->src[0];
    const ggml_tensor * k    = dst->src[1];
    const ggml_tensor * v    = dst->src[2];
    const ggml_tensor * tk   = plan.top_k;
    const ggml_tensor * mask = plan.mask;

    float scale = 0.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    const int64_t D         = q->ne[0];
    const int64_t n_tps     = q->ne[1];
    const int64_t n_head    = q->ne[2];
    const int64_t n_stream  = q->ne[3];
    const int64_t n_kv      = k->ne[1];
    const int64_t n_head_kv = k->ne[2];
    const int64_t width     = tk->ne[0];

    qsa_params p = {};
    p.q        = (const char *) q->data;
    p.k        = (const char *) k->data;
    p.v        = (const char *) v->data;
    p.mask     = (const char *) mask->data;
    p.top_k    = (const char *) tk->data;
    p.dst      = (float *) dst->data;
    p.width    = (int) width;
    p.n_kv     = (int) n_kv;
    p.n_tps    = (int) n_tps;
    p.n_head   = (int) n_head;
    p.n_head_kv = (int) n_head_kv;
    p.n_stream = (int) n_stream;
    p.mask_ne3 = (int) mask->ne[3];
    p.scale    = scale;
    p.nbq1 = q->nb[1];    p.nbq2 = q->nb[2];    p.nbq3 = q->nb[3];
    p.nbk1 = k->nb[1];    p.nbk2 = k->nb[2];    p.nbk3 = k->nb[3];
    p.nbv1 = v->nb[1];    p.nbv2 = v->nb[2];    p.nbv3 = v->nb[3];
    p.nbm1 = mask->nb[1]; p.nbm3 = mask->nb[3];
    p.nbt1 = tk->nb[1];   p.nbt2 = tk->nb[2];

#if defined(GGML_USE_HIP)
    const ggml_cuda_fa_sigmoid_epi & epi = g_fa_sigmoid_epi;
    if (ggml_qsa_sigmoid_w32f_enabled() && epi.fa == dst && !epi.consumed && epi.gate && epi.out &&
            epi.ne0 == D && epi.ne1 == n_head && epi.ne2 == n_tps*n_stream &&
            epi.s1 >= D && epi.s2 >= D && (uintptr_t) epi.out % 16 == 0) {
        const uintptr_t lo = (uintptr_t) epi.out, hi = lo + ggml_nbytes(dst);
        const auto disjoint = [lo, hi](const void * data, size_t size) {
            const uintptr_t begin = (uintptr_t) data;
            return hi <= begin || begin + size <= lo;
        };
        const size_t gate_bytes = sizeof(float)*(D + (n_head - 1)*epi.s1 + (n_tps*n_stream - 1)*epi.s2);
        if (disjoint(epi.gate, gate_bytes) && disjoint(q->data, ggml_nbytes(q)) &&
                disjoint(k->data, ggml_nbytes(k)) && disjoint(v->data, ggml_nbytes(v)) &&
                disjoint(tk->data, ggml_nbytes(tk)) && disjoint(mask->data, ggml_nbytes(mask))) {
            p.sigmoid = { epi.gate, epi.s1, epi.s2, (int) n_head };
        }
    }
#endif

    const int G        = (int) (n_head/n_head_kv);
    const int n_chunks = (int) ((width + D - 1)/D);

    bool ok;
    if (G != 1 && G != 2 && G != 4 && G != 8 && G != 12 && G != 16) {
        qsa_reject(dst, "unsupported GQA group size"); return false;
    }
    if (n_tps == 1 && n_stream == 1) {
        qsa_top_k_dump(ctx, tk, (int) n_kv);
    }
    if (k->type == GGML_TYPE_F16) {
        ok = qsa_dispatch_g<256, GGML_TYPE_F16, GGML_TYPE_F16>(ctx, p, G, n_chunks);
    } else if (v->type == GGML_TYPE_Q4_0) {
        ok = qsa_dispatch_g<256, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0>(ctx, p, G, n_chunks);
    } else {
        ok = qsa_dispatch_g<256, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(ctx, p, G, n_chunks);
    }

    if (ok) {
        // path witness for the gate: emitted once per process, on the first fused call
        static int n_calls = 0;
        if (n_calls++ == 0) {
            GGML_LOG_INFO("ggml_cuda_qsa_sparse: fused QSA sparse attention ran (call 1)\n");
        }
        static int n_calls_q8q4 = 0;
        if (k->type == GGML_TYPE_Q8_0 && v->type == GGML_TYPE_Q4_0 && n_calls_q8q4++ == 0) {
            // WARN: visible without -v
            GGML_LOG_WARN("ggml_cuda_qsa_sparse: fused QSA sparse attention ran with K=q8_0 V=q4_0 (call 1): "
                "G=%d n_tps=%lld n_stream=%lld n_kv=%lld width=%lld\n",
                G, (long long) n_tps, (long long) n_stream, (long long) n_kv, (long long) width);
        }
        if (qsa_debug() && n_calls <= 8) {
            GGML_LOG_INFO("%s: %s n_tps=%lld n_head=%lld/%lld n_kv=%lld width=%lld n_stream=%lld type_k=%s type_v=%s\n",
                __func__, dst->name, (long long) n_tps, (long long) n_head, (long long) n_head_kv, (long long) n_kv,
                (long long) width, (long long) n_stream, ggml_type_name(k->type), ggml_type_name(v->type));
        }
    }
    if (ok) {
        CUDA_CHECK(cudaGetLastError());
    }
    return ok;
}
