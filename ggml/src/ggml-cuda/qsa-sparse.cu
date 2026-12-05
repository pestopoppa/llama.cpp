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

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>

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
static int qsa_min_kv_ratio() {
    static const int v = qsa_env_int("GGML_CUDA_QSA_SPARSE_MIN_KV_RATIO", 8);
    return v;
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

struct qsa_params {
    const char * q;      // F32 [D, n_tps, n_head, n_stream]
    const char * k;      // [D, n_kv, n_head_kv, n_stream]
    const char * v;
    const char * mask;   // F16
    const char * top_k;  // I32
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

template <int D, ggml_type type>
static __device__ __forceinline__ float qsa_v_elem(const char * row, const int t) {
    if constexpr (type == GGML_TYPE_F16) {
        return __half2float(((const half *) row)[t]);
    } else {
        const block_q8_0 * blk = (const block_q8_0 *) row + t/QK8_0;
        return __half2float(blk->d) * (float) blk->qs[t % QK8_0];
    }
}

template <int D, int G, ggml_type type>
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
                    qsa_score_row<D, G, type>(kbase + (int64_t) j*p.nbk1, sq, s);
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
            const float vv = qsa_v_elem<D, type>(vbase + (int64_t) j*p.nbv1, t);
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

template <int D, int G, ggml_type type>
static __global__ void __launch_bounds__(D, 2) k_qsa_sparse_attn_w25d(const qsa_params p) {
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
            const float4 v = *(const float4 *) (qrow + qsa_w25d_qdim<type>(sub, 4*i4));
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
            float vv[NSLOT][VPL];
#pragma unroll
            for (int i = 0; i < NSLOT; ++i) {
                const int ji = __shfl_sync(0xffffffff, jl, b*NSLOT + i, WS);
                const char * vrow = vbase + (int64_t) max(ji, 0)*p.nbv1;
                if constexpr (type == GGML_TYPE_F16) {
                    const uint2 raw = *(const uint2 *) (vrow + lane*VPL*sizeof(half));
                    const float2 f0 = __half22float2(*(const half2 *) &raw.x);
                    const float2 f1 = __half22float2(*(const half2 *) &raw.y);
                    vv[i][0] = f0.x; vv[i][1] = f0.y; vv[i][2] = f1.x; vv[i][3] = f1.y;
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

            // ---- score
            float s[GW];
#pragma unroll
            for (int gi = 0; gi < GW; ++gi) {
                s[gi] = 0.0f;
            }
            if constexpr (type == GGML_TYPE_F16) {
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
                    s[gi] += __shfl_xor_sync(0xffffffff, s[gi], off, WS);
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
                    bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, off, WS));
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
                    bs += __shfl_xor_sync(0xffffffff, bs, off, WS);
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
#pragma unroll
                for (int gi = 0; gi < GW; ++gi) {
                    const float pi = __shfl_sync(0xffffffff, pe[gi], i*LPR, WS);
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
template <int D>
static __global__ void __launch_bounds__(256, 1) k_qsa_sparse_combine_w25d(
        const float * part_o, const float2 * part_ml, float * dst, const int n_split, const int64_t n_rows) {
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
        *(float4 *) (dst + row*D + d0 + 4*t) = r;
    }
}

// ---------------------------------------------------------------------------------------------
// host

template <int D, int G, ggml_type type>
static void qsa_launch(ggml_backend_cuda_context & ctx, qsa_params p, const int n_chunks) {
    cudaStream_t stream = ctx.stream();

    // W25D needs wave64 (gfx9 CDNA) and 16 B aligned q rows / F16 K rows, 8 B aligned F16 V rows
    const bool aligned = ((uintptr_t) p.q % 16 == 0) && p.nbq1 % 16 == 0 && p.nbq2 % 16 == 0 && p.nbq3 % 16 == 0 &&
        (type != GGML_TYPE_F16 || (((uintptr_t) p.k % 16 == 0) && p.nbk1 % 16 == 0 && p.nbk2 % 16 == 0 && p.nbk3 % 16 == 0 &&
                                   ((uintptr_t) p.v %  8 == 0) && p.nbv1 %  8 == 0 && p.nbv2 %  8 == 0 && p.nbv3 %  8 == 0)) &&
        (type != GGML_TYPE_Q8_0 || (((uintptr_t) p.k % 2 == 0) && p.nbk1 % 2 == 0 && p.nbk2 % 2 == 0 && p.nbk3 % 2 == 0 &&
                                    ((uintptr_t) p.v % 2 == 0) && p.nbv1 % 2 == 0 && p.nbv2 % 2 == 0 && p.nbv3 % 2 == 0));
    const bool w25d = qsa_w25d() && D == 256 && G <= 12 && ggml_cuda_info().devices[ctx.device].warp_size == 64 && aligned;

    const int nsm         = ggml_cuda_info().devices[ctx.device].nsm;
    const int64_t n_base  = (int64_t) p.n_tps*p.n_head_kv*p.n_stream;
    const int64_t target  = 4*(int64_t) nsm;
    int n_split = 1;
    if (qsa_w23c()) {
        // cell-granular: aim for >= target WGs, each split >= min_cells cells, balanced
        const int min_cells = qsa_w23c_min_cells();
        const int max_split = std::max(1, (p.width + min_cells - 1)/min_cells);
        if (n_base < target) {
            n_split = (int) std::min<int64_t>(max_split, (target + n_base - 1)/n_base);
        }
        p.cells_per_split = (p.width + n_split - 1)/n_split;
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

    const dim3 grid(p.n_tps, p.n_head_kv, p.n_stream*n_split);
    // G = 16 keeps 128 q floats per lane in VGPRs and spills (~90 VGPRs): stays on the W23C kernel
    if constexpr (G <= 12) {
        if (w25d) {
            k_qsa_sparse_attn_w25d<D, G, type><<<grid, D, 0, stream>>>(p);
            if (n_split > 1) {
                const dim3 grid_c(n_rows, D/64);
                k_qsa_sparse_combine_w25d<D><<<grid_c, 256, 0, stream>>>(p.part_o, p.part_ml, p.dst, n_split, n_rows);
            }
            return;
        }
    }
    k_qsa_sparse_attn<D, G, type><<<grid, D, 0, stream>>>(p);

    if (n_split > 1) {
        k_qsa_sparse_combine<D><<<n_rows, D, 0, stream>>>(p.part_o, p.part_ml, p.dst, n_split, n_rows);
    }
}

template <int D, ggml_type type>
static bool qsa_dispatch_g(ggml_backend_cuda_context & ctx, const qsa_params & p, const int G, const int n_chunks) {
    switch (G) {
        case  1: qsa_launch<D,  1, type>(ctx, p, n_chunks); return true;
        case  2: qsa_launch<D,  2, type>(ctx, p, n_chunks); return true;
        case  4: qsa_launch<D,  4, type>(ctx, p, n_chunks); return true;
        case  8: qsa_launch<D,  8, type>(ctx, p, n_chunks); return true;
        case 12: qsa_launch<D, 12, type>(ctx, p, n_chunks); return true;
        case 16: qsa_launch<D, 16, type>(ctx, p, n_chunks); return true;
        default: return false; // caller reports the reject
    }
}

bool ggml_cuda_qsa_sparse_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!qsa_enabled()) {
        return false;
    }

    // [FOLD-GUARD-H12] Shared H12 fusion predicate + loud slot-4 clobber / mask-mismatch guard
    const ggml_qsa_h12_plan_result plan = ggml_qsa_h12_plan(
            dst, qsa_min_kv_ratio(), qsa_max_tokens(), /*require_device_mem=*/ true);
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

    const int G        = (int) (n_head/n_head_kv);
    const int n_chunks = (int) ((width + D - 1)/D);

    bool ok;
    if (G != 1 && G != 2 && G != 4 && G != 8 && G != 12 && G != 16) {
        qsa_reject(dst, "unsupported GQA group size"); return false;
    }
    if (k->type == GGML_TYPE_F16) {
        ok = qsa_dispatch_g<256, GGML_TYPE_F16>(ctx, p, G, n_chunks);
    } else {
        ok = qsa_dispatch_g<256, GGML_TYPE_Q8_0>(ctx, p, G, n_chunks);
    }

    if (ok) {
        // path witness for the gate: emitted once per process, on the first fused call
        static int n_calls = 0;
        if (n_calls++ == 0) {
            GGML_LOG_INFO("ggml_cuda_qsa_sparse: fused QSA sparse attention ran (call 1)\n");
        }
        if (qsa_debug() && n_calls <= 8) {
            GGML_LOG_INFO("%s: %s n_tps=%lld n_head=%lld/%lld n_kv=%lld width=%lld n_stream=%lld type=%s\n",
                __func__, dst->name, (long long) n_tps, (long long) n_head, (long long) n_head_kv, (long long) n_kv,
                (long long) width, (long long) n_stream, ggml_type_name(k->type));
        }
    }
    if (ok) {
        CUDA_CHECK(cudaGetLastError());
    }
    return ok;
}
