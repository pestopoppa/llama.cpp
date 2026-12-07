#pragma once

// LLAMA_DEVICE_SAMPLED_ACCEPT=1 (default OFF): sampled speculative verify on the device.
//
// The verify logits stay in the compute buffer (the deferred download of LLAMA_DEVICE_ACCEPT). Five small kernels
// select the top-k of every verify row, run the rest of the sampler chain and the accept walk, and one 64-byte
// ssa_result comes back instead of n_rows x n_vocab floats.
//
// The arithmetic below is shared by the kernels (spec-sample-accept.cu) and by host tests, and copies the host code
// operation by operation:
//   chain         llama_sampler_{top_k,top_p,min_p,temp_ext,dist}_apply on a sorted candidate array
//   reject step   common_sampler_spec_reject_step (incl. libstdc++ std::discrete_distribution)
//   walk          common_sampler_sample_and_accept_n, both overloads
// The host owns the RNGs: it peeks the uniforms, passes them in, and advances its state by the counts in ssa_result.
// Whatever cannot be decided exactly like the host (NaN, logit ties among the top k + 1, -inf inside the top k, a top-p
// cut within SSA_TOP_P_EPS of the threshold, too many candidates) is reported as SSA_FALLBACK and the host path runs.
//
// This header has no CUDA/HIP or ggml dependency: src/llama-context.cpp and common/sampling.cpp include it for the
// request/result structs.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP__)
#define SSA_HD __host__ __device__ inline
#define SSA_GPU_TU
#else
#define SSA_HD inline
#endif

#if defined(__clang__)
#define SSA_NO_CONTRACT _Pragma("clang fp contract(off)")
#else
#define SSA_NO_CONTRACT
#endif

enum {
    SSA_MAX_ROWS   = 16,    // draft tokens + bonus
    SSA_MAX_K      = 128,
    SSA_MAX_BAN    = 32,    // logit_bias entries with bias == -inf (ignore_eos)
    SSA_MAX_OPS    = 8,
    SSA_MAX_Q      = 64,    // draft distribution entries per row
    SSA_N_BLOCKS   = 512,   // block maxima per row; must be >= SSA_MAX_K + 1 + SSA_MAX_BAN
    SSA_MAX_CAND   = 512,   // collected candidates per row
    SSA_MIN_VOCAB  = 16384,
};

static_assert(SSA_N_BLOCKS >= SSA_MAX_K + 1 + SSA_MAX_BAN, "threshold rank must exist among the block maxima");

// larger than the rounding difference between the scalar and the AVX-512 host softmax on <= SSA_MAX_K terms
#define SSA_TOP_P_EPS 2e-5f

enum ssa_op_type : int32_t {
    SSA_OP_TOP_P = 1, // val = p       (< 1)
    SSA_OP_MIN_P = 2, // val = logf(p) (p > 0), computed on the host
    SSA_OP_TEMP  = 3, // val = temp    (> 0)
};

enum ssa_status : int32_t {
    SSA_OK       = 1,
    SSA_FALLBACK = 2,
};

struct ssa_request {
    int32_t  n_rows;             // n_draft + 1
    int32_t  n_vocab;
    int32_t  top_k;
    int32_t  min_keep;
    int32_t  n_ops;
    int32_t  n_ban;
    int32_t  use_q;              // 0: sample and compare, 1: rejection sampling against q
    int32_t  poskey;             // 1: position-keyed uniforms (common/rng-poskey.h)
    int32_t  eog_stop;           // first draft index that is EOG and not the last draft token, else -1
    int32_t  reserved;
    int32_t  op_type[SSA_MAX_OPS];
    float    op_val [SSA_MAX_OPS];
    int32_t  ban    [SSA_MAX_BAN];
    int32_t  row    [SSA_MAX_ROWS]; // logits tensor row of verify row r
    int32_t  draft  [SSA_MAX_ROWS];
    double   u_dist [SSA_MAX_ROWS]; // d-th next draw of the dist sampler (poskey: draw of row d)
    double   u_res  [SSA_MAX_ROWS]; // residual draw if the walk stops at row r
    float    u_acc  [SSA_MAX_ROWS];
    float    q_draft[SSA_MAX_ROWS];
    int32_t  n_q    [SSA_MAX_ROWS];
    // only uploaded when use_q
    int32_t  q_id   [SSA_MAX_ROWS][SSA_MAX_Q];
    float    q_p    [SSA_MAX_ROWS][SSA_MAX_Q];
};

struct ssa_result {
    int32_t  status;       // ssa_status
    int32_t  n_accepted;   // accepted draft tokens
    int32_t  token;        // token after the accepted prefix, -1 when the walk stopped at an accepted EOG
    uint32_t accept_mask;
    int32_t  n_rows_eval;  // rows the host loop would have sampled
    int32_t  n_dist_draws; // uniforms the dist sampler would have consumed
    int32_t  res_draw;     // 1: the residual draw consumed a uniform
    int32_t  bad_row;      // SSA_FALLBACK: the row that could not be decided
    int32_t  reserved[8];
};

static_assert(sizeof(ssa_result) == 64, "ssa_result is the whole device -> host transfer");

// per-row decision, device side only
struct ssa_row {
    int32_t ok;
    int32_t n;          // candidates after the chain
    int32_t accept;
    int32_t res_token;  // -1: residual mass is zero, the host uses the dist pick
    int32_t res_draw;
    int32_t pick[SSA_MAX_ROWS]; // dist pick for uniform d
};

struct ssa_cand {
    float   logit;
    int32_t id;
};

SSA_HD int32_t ssa_block_size(int32_t n_vocab) {
    return (n_vocab + SSA_N_BLOCKS - 1) / SSA_N_BLOCKS;
}

// The K-th largest block maximum is a lower bound of the K-th largest logit, so {x >= it} contains the top K. One extra
// rank for the tie check at the cut, n_ban extra ranks because the block maxima include the banned tokens.
SSA_HD int32_t ssa_threshold_rank(const ssa_request & rq) {
    return rq.top_k + rq.n_ban; // 0-based
}

SSA_HD bool ssa_before(const ssa_cand & a, const ssa_cand & b) {
    return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
}

// glibc expf (sysdeps/ieee754/flt-32/e_expf.c) for x <= 0, with the fused operations of its x86 FMA variant, so that the
// probabilities match the host bit by bit
#define SSA_EXPF_TAB \
    0x3ff0000000000000ull, 0x3fefd9b0d3158574ull, 0x3fefb5586cf9890full, 0x3fef9301d0125b51ull,\
    0x3fef72b83c7d517bull, 0x3fef54873168b9aaull, 0x3fef387a6e756238ull, 0x3fef1e9df51fdee1ull,\
    0x3fef06fe0a31b715ull, 0x3feef1a7373aa9cbull, 0x3feedea64c123422ull, 0x3feece086061892dull,\
    0x3feebfdad5362a27ull, 0x3feeb42b569d4f82ull, 0x3feeab07dd485429ull, 0x3feea47eb03a5585ull,\
    0x3feea09e667f3bcdull, 0x3fee9f75e8ec5f74ull, 0x3feea11473eb0187ull, 0x3feea589994cce13ull,\
    0x3feeace5422aa0dbull, 0x3feeb737b0cdc5e5ull, 0x3feec49182a3f090ull, 0x3feed503b23e255dull,\
    0x3feee89f995ad3adull, 0x3feeff76f2fb5e47ull, 0x3fef199bdd85529cull, 0x3fef3720dcef9069ull,\
    0x3fef5818dcfba487ull, 0x3fef7c97337b9b5full, 0x3fefa4afa2a490daull, 0x3fefd0765b6e4540ull

static const uint64_t ssa_expf_tab_host[32] = { SSA_EXPF_TAB };
#ifdef SSA_GPU_TU
static const __device__ uint64_t ssa_expf_tab_dev[32] = { SSA_EXPF_TAB };
#endif

SSA_HD float ssa_expf(float x) {
    SSA_NO_CONTRACT
#if defined(__CUDA_ARCH__) || (defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__)
    const uint64_t * tab = ssa_expf_tab_dev;
#else
    const uint64_t * tab = ssa_expf_tab_host;
#endif
    if (!(x >= -0x1.9fe368p6f)) { // below log(2^-150), -inf (NaN never gets here)
        return 0.0f;
    }
    const double z     = (0x1.71547652b82fep+0 * 32) * (double) x;
    const double kd0   = z + 0x1.8p+52;
    uint64_t ki;
    memcpy(&ki, &kd0, sizeof(ki));
    const double kd    = kd0 - 0x1.8p+52;
    const double r     = fma(0x1.71547652b82fep+0 * 32, (double) x, -kd);
    const uint64_t t   = tab[ki % 32] + (ki << 47);
    double s;
    memcpy(&s, &t, sizeof(s));
    const double c0    = 0x1.c6af84b912394p-5 / 32 / 32 / 32;
    const double c1    = 0x1.ebfce50fac4f3p-3 / 32 / 32;
    const double c2    = 0x1.62e42ff0c52d6p-1 / 32;
    const double a     = fma(c0, r, c1);
    const double r2    = r * r;
    const double b     = fma(c2, r, 1.0);
    const double y     = fma(a, r2, b);
    return (float) (y * s);
}

// Runs the chain after top-k on the sorted top-k logits `l` (modified in place), then the dist sampler's softmax:
// w = unnormalized weights, *sum = their sum. Returns the number of candidates left, 0 = undecidable here.
SSA_HD int32_t ssa_chain(const ssa_request & rq, float * l, float * w, double * sum) {
    SSA_NO_CONTRACT
    int32_t n = rq.top_k;
    for (int32_t o = 0; o < rq.n_ops; ++o) {
        const float v = rq.op_val[o];
        if (rq.op_type[o] == SSA_OP_TOP_P) {
            float tot = 0.0f;
            for (int32_t i = 0; i < n; ++i) {
                w[i] = ssa_expf(l[i] - l[0]);
                tot += w[i];
            }
            float cum = 0.0f;
            for (int32_t i = 0; i < n; ++i) {
                cum += w[i] / tot;
                if (i + 1 < rq.min_keep) {
                    continue;
                }
                if (fabsf(cum - v) <= SSA_TOP_P_EPS && i + 1 < n) {
                    return 0;
                }
                if (cum >= v) {
                    n = i + 1;
                    break;
                }
            }
        } else if (rq.op_type[o] == SSA_OP_MIN_P) {
            const float min_logit = l[0] + v;
            int32_t i = 1;
            for (; i < n; ++i) {
                if (l[i] < min_logit && i >= rq.min_keep) {
                    break;
                }
            }
            n = i;
        } else {
            for (int32_t i = 0; i < n; ++i) {
                l[i] /= v;
            }
        }
    }
    double s = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        w[i] = ssa_expf(l[i] - l[0]);
        s += w[i];
    }
    *sum = s;
    return n;
}

// llama_sampler_dist_apply: index of the candidate selected by the uniform u
SSA_HD int32_t ssa_dist_pick(const float * w, int32_t n, double sum, double u) {
    SSA_NO_CONTRACT
    if (n == 1) {
        return 0;
    }
    const double tgt = sum * u;
    double run = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        run += w[i];
        if (run >= tgt) {
            return i;
        }
    }
    return n - 1;
}

// common_sampler_spec_reject_step for verify row r, without the dist pick. res = scratch [n]
SSA_HD void ssa_reject_step(const ssa_request & rq, int32_t r, const int32_t * id, const float * w, int32_t n, double sum,
                            float * res, ssa_row & out) {
    SSA_NO_CONTRACT
    out.accept    = 0;
    out.res_token = -1;
    out.res_draw  = 0;

    float p_draft = 0.0f;
    for (int32_t i = 0; i < n; ++i) {
        if (id[i] == rq.draft[r]) {
            p_draft = n == 1 ? 1.0f : (float) (w[i] / sum);
            break;
        }
    }
    if (rq.q_draft[r] > 0.0f && rq.u_acc[r] * rq.q_draft[r] <= p_draft) {
        out.accept = 1;
        return;
    }

    float  res_sum  = 0.0f;
    double res_sumd = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        float q = 0.0f;
        for (int32_t j = 0; j < rq.n_q[r]; ++j) {
            if (rq.q_id[r][j] == id[i]) {
                q += rq.q_p[r][j];
            }
        }
        const float d = (n == 1 ? 1.0f : (float) (w[i] / sum)) - q;
        res[i] = d > 0.0f ? d : 0.0f;
        res_sum  += res[i];
        res_sumd += res[i];
    }
    if (!(res_sum > 0.0f)) {
        return;
    }

    int32_t pick = n - 1;
    if (rq.poskey) {
        const double tgt = rq.u_res[r] * (double) res_sum;
        double run = 0.0;
        for (int32_t i = 0; i < n; ++i) {
            run += res[i];
            if (res[i] > 0.0f && run > tgt) {
                pick = i;
                break;
            }
        }
    } else if (n >= 2) {
        // std::discrete_distribution: normalized partial sums with the last one forced to 1, lower_bound(u)
        double cp = 0.0;
        for (int32_t i = 0; i < n - 1; ++i) {
            cp += (double) res[i] / res_sumd;
            if (cp >= rq.u_res[r]) {
                pick = i;
                break;
            }
        }
        out.res_draw = 1;
    }
    out.res_token = id[pick];
}

// common_sampler_sample_and_accept_n over the per-row decisions
SSA_HD void ssa_walk(const ssa_request & rq, const ssa_row * rows, ssa_result & out) {
    out.status       = SSA_OK;
    out.n_accepted   = 0;
    out.token        = -1;
    out.accept_mask  = 0;
    out.n_rows_eval  = 0;
    out.n_dist_draws = 0;
    out.res_draw     = 0;
    out.bad_row      = -1;
    for (int32_t i = 0; i < 8; ++i) {
        out.reserved[i] = 0;
    }

    const int32_t n_draft = rq.n_rows - 1;
    for (int32_t r = 0; r <= n_draft; ++r) {
        const ssa_row & rr = rows[r];
        if (!rr.ok) {
            out.status  = SSA_FALLBACK;
            out.bad_row = r;
            return;
        }
        const int32_t pick = rr.pick[rq.poskey ? r : out.n_dist_draws];
        out.n_rows_eval++;
        if (!rq.poskey && rr.n > 1) {
            out.n_dist_draws++; // the dist sampler does not draw for a single candidate
        }
        if (r == n_draft) {
            out.token = pick;
            return;
        }
        if (rq.use_q ? rr.accept != 0 : pick == rq.draft[r]) {
            out.accept_mask |= 1u << r;
            out.n_accepted++;
            if (r == rq.eog_stop) {
                return;
            }
            continue;
        }
        if (rq.use_q && rr.res_token >= 0) {
            out.token    = rr.res_token;
            out.res_draw = rr.res_draw;
        } else {
            out.token = pick;
        }
        return;
    }
}

// ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_spec_sample_accept"); blocks until *res is on the host.
// logits: contiguous F32 [n_vocab, >= max(row) + 1] in this backend's device memory. false = not run, *res untouched.
struct ggml_backend;
struct ggml_tensor;
typedef bool (*ggml_backend_spec_sample_accept_t)(ggml_backend * backend, const ggml_tensor * logits, const ssa_request * rq, ssa_result * res);

#ifdef SSA_GPU_TU
bool ggml_cuda_spec_sample_accept(ggml_backend * backend, const ggml_tensor * logits, const ssa_request * rq, ssa_result * res);
#endif
