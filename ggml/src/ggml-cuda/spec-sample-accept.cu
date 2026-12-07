#include "ggml-backend-impl.h"
#include "common.cuh"
#include "spec-sample-accept.cuh"

#include <mutex>

// Device side of LLAMA_DEVICE_SAMPLED_ACCEPT, see spec-sample-accept.cuh. Dispatch order on the backend's stream:
//   1 block_max   [rows x SSA_N_BLOCKS groups]  maximum of each block of the row (NaN if the block has one)
//   2 threshold   [rows groups]                 rank select on the block maxima
//   3 collect     [rows x n groups]             append every token with logit >= threshold
//   4 row         [rows groups]                 sort, sampler chain, dist picks, reject step
//   5 walk        [1 thread]                    accept walk -> ssa_result

struct ssa_dev {
    ssa_request rq;
    ssa_result  res;
    float       block_max[SSA_MAX_ROWS][SSA_N_BLOCKS];
    float       thr      [SSA_MAX_ROWS];
    int32_t     n_cand   [SSA_MAX_ROWS];
    ssa_cand    cand     [SSA_MAX_ROWS][SSA_MAX_CAND];
    ssa_row     rows     [SSA_MAX_ROWS];
};

static constexpr int SSA_NT_BLOCK   = 64;
static constexpr int SSA_NT_GROUP   = 256;
static constexpr int SSA_COLLECT_IT = 8; // logits per thread and group in the collect pass

static __device__ __forceinline__ float ssa_max_nan(const float a, const float b) {
    return (a != a || b != b) ? NAN : (a > b ? a : b);
}

static __global__ void __launch_bounds__(SSA_NT_BLOCK) k_ssa_block_max(const float * __restrict__ logits, ssa_dev * __restrict__ d) {
    __shared__ float s_max[SSA_NT_BLOCK];

    const int     t     = threadIdx.x;
    const int     b     = blockIdx.x;
    const int     r     = blockIdx.y;
    const int     n     = d->rq.n_vocab;
    const int     bs    = ssa_block_size(n);
    const int     i_end = min((b + 1)*bs, n);
    const float * x     = logits + (int64_t) d->rq.row[r]*n;

    float m = -INFINITY;
    for (int i = b*bs + t; i < i_end; i += SSA_NT_BLOCK) {
        m = ssa_max_nan(m, x[i]);
    }
    s_max[t] = m;
    for (int off = SSA_NT_BLOCK/2; off > 0; off >>= 1) {
        __syncthreads();
        if (t < off) {
            s_max[t] = ssa_max_nan(s_max[t], s_max[t + off]);
        }
    }
    if (t == 0) {
        d->block_max[r][b] = s_max[0];
    }
}

static __global__ void __launch_bounds__(SSA_NT_GROUP) k_ssa_threshold(ssa_dev * __restrict__ d) {
    __shared__ float s_m[SSA_N_BLOCKS];
    __shared__ float s_thr;

    const int t    = threadIdx.x;
    const int r    = blockIdx.x;
    const int rank = ssa_threshold_rank(d->rq);

    for (int i = t; i < SSA_N_BLOCKS; i += SSA_NT_GROUP) {
        s_m[i] = d->block_max[r][i];
    }
    if (t == 0) {
        s_thr = NAN; // collects nothing -> the row is undecidable
    }
    __syncthreads();

    for (int i = t; i < SSA_N_BLOCKS; i += SSA_NT_GROUP) {
        const float v = s_m[i];
        int  n_before = 0;
        bool bad      = !(v > -INFINITY);
        for (int j = 0; j < SSA_N_BLOCKS; ++j) {
            const float w = s_m[j];
            n_before += w > v || (w == v && j < i);
            bad      |= w != w;
        }
        if (!bad && n_before == rank) {
            s_thr = v; // exactly one block has this rank
        }
    }
    __syncthreads();
    if (t == 0) {
        d->thr[r]    = s_thr;
        d->n_cand[r] = 0;
    }
}

static __global__ void __launch_bounds__(SSA_NT_GROUP) k_ssa_collect(const float * __restrict__ logits, ssa_dev * __restrict__ d) {
    const int     r   = blockIdx.y;
    const int     n   = d->rq.n_vocab;
    const float   thr = d->thr[r];
    const float * x   = logits + (int64_t) d->rq.row[r]*n;

    int i = blockIdx.x*SSA_NT_GROUP*SSA_COLLECT_IT + threadIdx.x;
    for (int it = 0; it < SSA_COLLECT_IT && i < n; ++it, i += SSA_NT_GROUP) {
        const float v = x[i];
        if (!(v >= thr)) {
            continue;
        }
        bool banned = false;
        for (int b = 0; b < d->rq.n_ban; ++b) {
            banned |= d->rq.ban[b] == i;
        }
        if (banned) {
            continue;
        }
        const int c = atomicAdd(&d->n_cand[r], 1);
        if (c < SSA_MAX_CAND) {
            d->cand[r][c].logit = v;
            d->cand[r][c].id    = i;
        }
    }
}

static __global__ void __launch_bounds__(SSA_NT_GROUP) k_ssa_row(ssa_dev * __restrict__ d) {
    __shared__ ssa_cand s_c[SSA_MAX_CAND];
    __shared__ float    s_l[SSA_MAX_K + 1]; // sorted logits, one past the cut
    __shared__ int32_t  s_id[SSA_MAX_K + 1];
    __shared__ float    s_w[SSA_MAX_K];
    __shared__ float    s_res[SSA_MAX_K];
    __shared__ double   s_sum;
    __shared__ int32_t  s_n;

    const int           t  = threadIdx.x;
    const int           r  = blockIdx.x;
    const ssa_request & rq = d->rq;
    ssa_row           & rr = d->rows[r];
    const int           k  = rq.top_k;
    const int           nc = d->n_cand[r];

    if (nc < k + 1 || nc > SSA_MAX_CAND) {
        if (t == 0) {
            rr.ok = 0;
        }
        return;
    }

    for (int i = t; i < nc; i += SSA_NT_GROUP) {
        s_c[i] = d->cand[r][i];
    }
    __syncthreads();

    // rank sort: (logit desc, id asc) is a strict total order, so every rank has exactly one owner
    for (int i = t; i < nc; i += SSA_NT_GROUP) {
        const ssa_cand c = s_c[i];
        int rank = 0;
        for (int j = 0; j < nc; ++j) {
            rank += ssa_before(s_c[j], c);
        }
        if (rank <= k) {
            s_l [rank] = c.logit;
            s_id[rank] = c.id;
        }
    }
    __syncthreads();

    if (t == 0) {
        bool ok = s_l[0] < INFINITY;
        for (int i = 0; i < k; ++i) {
            ok = ok && s_l[i] > s_l[i + 1];
        }
        double sum = 0.0;
        s_n   = ok ? ssa_chain(rq, s_l, s_w, &sum) : 0;
        s_sum = sum;
        rr.ok = s_n > 0;
        rr.n  = s_n;
    }
    __syncthreads();

    const int n = s_n;
    if (n == 0) {
        return;
    }

    // thread d: the pick for uniform d (which one row r consumes is only known in the walk)
    if (t < rq.n_rows) {
        rr.pick[t] = s_id[ssa_dist_pick(s_w, n, s_sum, rq.u_dist[t])];
    }
    if (t == 0 && rq.use_q && r < rq.n_rows - 1) {
        ssa_reject_step(rq, r, s_id, s_w, n, s_sum, s_res, rr);
    }
}

static __global__ void k_ssa_walk(ssa_dev * __restrict__ d) {
    ssa_walk(d->rq, d->rows, d->res);
}

// scratch is per device and shared by every context on it; the lock covers launch -> result on the host
struct ssa_scratch {
    std::mutex    mutex;
    ssa_dev     * dev   = nullptr;
    ssa_request * h_rq  = nullptr; // pinned
    ssa_result  * h_res = nullptr; // pinned
};

bool ggml_cuda_spec_sample_accept(ggml_backend * backend, const ggml_tensor * logits, const ssa_request * rq, ssa_result * res) {
    if (!ggml_backend_is_cuda(backend) || logits == nullptr || logits->data == nullptr || logits->buffer == nullptr ||
        ggml_backend_buffer_is_host(logits->buffer) || logits->type != GGML_TYPE_F32 || !ggml_is_contiguous(logits) ||
        logits->ne[0] != rq->n_vocab) {
        return false;
    }
    if (rq->n_rows < 1 || rq->n_rows > SSA_MAX_ROWS || rq->top_k < 1 || rq->top_k > SSA_MAX_K || rq->n_vocab < SSA_MIN_VOCAB ||
        rq->n_ban < 0 || rq->n_ban > SSA_MAX_BAN || rq->n_ops < 0 || rq->n_ops > SSA_MAX_OPS) {
        return false;
    }
    for (int r = 0; r < rq->n_rows; ++r) {
        if (rq->row[r] < 0 || rq->row[r] >= ggml_nrows(logits) || (rq->use_q && (rq->n_q[r] < 0 || rq->n_q[r] > SSA_MAX_Q))) {
            return false;
        }
    }

    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    static ssa_scratch scratch[GGML_CUDA_MAX_DEVICES];
    ssa_scratch & s = scratch[cuda_ctx->device];
    std::lock_guard<std::mutex> lock(s.mutex);

    ggml_cuda_set_device(cuda_ctx->device);
    if (s.dev == nullptr) {
        CUDA_CHECK(cudaMallocHost((void **) &s.h_rq,  sizeof(ssa_request)));
        CUDA_CHECK(cudaMallocHost((void **) &s.h_res, sizeof(ssa_result)));
        CUDA_CHECK(cudaMalloc((void **) &s.dev, sizeof(ssa_dev)));
    }

    const size_t rq_size = rq->use_q ? sizeof(ssa_request) : offsetof(ssa_request, q_id);
    memcpy(s.h_rq, rq, rq_size);

    const cudaStream_t stream = cuda_ctx->stream();
    const float      * x      = (const float *) logits->data;
    const int          n_coll = (rq->n_vocab + SSA_NT_GROUP*SSA_COLLECT_IT - 1)/(SSA_NT_GROUP*SSA_COLLECT_IT);

    CUDA_CHECK(cudaMemcpyAsync(&s.dev->rq, s.h_rq, rq_size, cudaMemcpyHostToDevice, stream));
    k_ssa_block_max<<<dim3(SSA_N_BLOCKS, rq->n_rows, 1), SSA_NT_BLOCK, 0, stream>>>(x, s.dev);
    k_ssa_threshold<<<rq->n_rows, SSA_NT_GROUP, 0, stream>>>(s.dev);
    k_ssa_collect<<<dim3(n_coll, rq->n_rows, 1), SSA_NT_GROUP, 0, stream>>>(x, s.dev);
    k_ssa_row<<<rq->n_rows, SSA_NT_GROUP, 0, stream>>>(s.dev);
    k_ssa_walk<<<1, 1, 0, stream>>>(s.dev);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(s.h_res, &s.dev->res, sizeof(ssa_result), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    *res = *s.h_res;
    return true;
}
