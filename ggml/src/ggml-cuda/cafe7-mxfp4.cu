// CAFE-7 direct-packed MXFP4 exact-parity kernel (DS41-VERIFY-3-HYBRID-STATIC-PARITY-1, P4).
// Default OFF; opt-in GGML_CUDA_CAFE7_MXFP4_EXACT=1. See cafe7-mxfp4.cuh for the arithmetic contract.
//
// This is a parity path, not a throughput path: one thread per output element walks its row's packed MXFP4
// blocks in ascending order straight from the weight tensor (no BF16/F16 dequant staging buffer) and accumulates
// with __fmul_rn/__fadd_rn, mirroring ggml_vec_dot_mxfp4_q8_0_generic bit-for-bit.

#include "common.cuh"
#include "cafe7-mxfp4.cuh"

static_assert(sizeof(cafe7_block_mxfp4) == sizeof(block_mxfp4), "cafe7/block_mxfp4 layout mismatch");
static_assert(offsetof(block_mxfp4, qs) == 1, "block_mxfp4.qs offset");
static_assert(sizeof(cafe7_block_q8_0) == sizeof(block_q8_0), "cafe7/block_q8_0 layout mismatch");
static_assert(offsetof(block_q8_0, qs) == 2, "block_q8_0.qs offset");
static_assert(QK_MXFP4 == CAFE7_QK && QK8_0 == CAFE7_QK, "block size mismatch");

#define CAFE7_BLOCK_SIZE 128

// one thread per (q8_0 block, src1 row): exact quantize_row_q8_0_ref
static __global__ void cafe7_quantize_q8_0_kernel(
        const char * __restrict__ x, cafe7_block_q8_0 * __restrict__ y,
        const int64_t nb, const int64_t ne11, const int64_t ne12, const int64_t ne13,
        const int64_t nb11, const int64_t nb12, const int64_t nb13) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t n = nb * ne11 * ne12 * ne13;
    if (i >= n) {
        return;
    }
    const int64_t ib  = i % nb;
    const int64_t row = i / nb;
    const int64_t i11 = row % ne11;
    const int64_t i12 = (row / ne11) % ne12;
    const int64_t i13 = row / (ne11 * ne12);
    const float * src = (const float *) (x + i11*nb11 + i12*nb12 + i13*nb13) + ib*CAFE7_QK;
    cafe7_quantize_q8_0_block(src, y + i);
}

// one thread per dst element. ids == nullptr: MUL_MAT (with ne02/ne03 broadcast); else MUL_MAT_ID.
static __global__ void cafe7_mxfp4_exact_kernel(
        const char * __restrict__ w, const cafe7_block_q8_0 * __restrict__ yq, const char * __restrict__ ids,
        float * __restrict__ dst, const int nb,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3,
        const int64_t nb1, const int64_t nb2, const int64_t nb3,
        const int64_t nb01, const int64_t nb02, const int64_t nb03,
        const int64_t ne11, const int64_t ne12, const int64_t r2, const int64_t r3,
        const int64_t nbi0, const int64_t nbi1) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0*ne1*ne2*ne3) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t i1 = (i / ne0) % ne1;
    const int64_t i2 = (i / (ne0*ne1)) % ne2;
    const int64_t i3 = i / (ne0*ne1*ne2);

    const char * wrow;
    int64_t yrow;
    if (ids == nullptr) {
        wrow = w + i0*nb01 + (i2/r2)*nb02 + (i3/r3)*nb03;
        yrow = (i3*ne12 + i2)*ne11 + i1;
    } else {
        const int32_t e = *(const int32_t *) (ids + i1*nbi0 + i2*nbi1);
        wrow = w + i0*nb01 + (int64_t) e*nb02;
        yrow = i2*ne11 + (i1 % ne11);
    }
    const float v = cafe7_mxfp4_q8_0_row_dot((const cafe7_block_mxfp4 *) wrow, yq + yrow*nb, nb);
    *(float *) ((char *) dst + i0*sizeof(float) + i1*nb1 + i2*nb2 + i3*nb3) = v;
}

bool ggml_cuda_cafe7_mxfp4_exact_applies(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
                                         const ggml_tensor * dst) {
    if (!cafe7_mxfp4_exact_enabled()) {
        return false;
    }
    if (src0->type != GGML_TYPE_MXFP4 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[0] % CAFE7_QK != 0 || src0->nb[0] != sizeof(block_mxfp4) || src1->nb[0] != sizeof(float) ||
        dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (ids != nullptr) {
        return ids->type == GGML_TYPE_I32 && src0->ne[3] == 1 && src1->ne[3] == 1 && dst->ne[3] == 1;
    }
    return src1->ne[2] % src0->ne[2] == 0 && src1->ne[3] % src0->ne[3] == 0;
}

void ggml_cuda_cafe7_mxfp4_exact_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                                         const ggml_tensor * ids, ggml_tensor * dst) {
    cafe7_mxfp4_log_witness_once();

    cudaStream_t stream = ctx.stream();
    const int64_t nb = src0->ne[0] / CAFE7_QK;
    const int64_t n_q = nb * src1->ne[1] * src1->ne[2] * src1->ne[3];

    ggml_cuda_pool_alloc<cafe7_block_q8_0> yq(ctx.pool(), n_q);
    cafe7_quantize_q8_0_kernel<<<(n_q + CAFE7_BLOCK_SIZE - 1) / CAFE7_BLOCK_SIZE, CAFE7_BLOCK_SIZE, 0, stream>>>(
        (const char *) src1->data, yq.get(), nb, src1->ne[1], src1->ne[2], src1->ne[3],
        src1->nb[1], src1->nb[2], src1->nb[3]);
    CUDA_CHECK(cudaGetLastError());

    const int64_t n_dst = ggml_nelements(dst);
    const int64_t r2 = ids ? 1 : dst->ne[2] / src0->ne[2];
    const int64_t r3 = ids ? 1 : dst->ne[3] / src0->ne[3];
    cafe7_mxfp4_exact_kernel<<<(n_dst + CAFE7_BLOCK_SIZE - 1) / CAFE7_BLOCK_SIZE, CAFE7_BLOCK_SIZE, 0, stream>>>(
        (const char *) src0->data, yq.get(), ids ? (const char *) ids->data : nullptr, (float *) dst->data, (int) nb,
        dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3], dst->nb[1], dst->nb[2], dst->nb[3],
        src0->nb[1], src0->nb[2], src0->nb[3], src1->ne[1], src1->ne[2], r2, r3,
        ids ? ids->nb[0] : 0, ids ? ids->nb[1] : 0);
    CUDA_CHECK(cudaGetLastError());
}

int ggml_cuda_cafe7_mxfp4_exact_verify(int device, const void * w, const float * x, int nrows, int ncols, int n_vec, float * out) {
    if (w == nullptr || x == nullptr || out == nullptr || nrows <= 0 || n_vec <= 0 || ncols <= 0 || ncols % CAFE7_QK != 0) {
        return 1;
    }
    cafe7_mxfp4_log_witness_once();

    const int64_t nb      = ncols / CAFE7_QK;
    const size_t  w_bytes = (size_t) nrows * nb * sizeof(cafe7_block_mxfp4);
    const size_t  x_bytes = (size_t) n_vec * ncols * sizeof(float);
    const size_t  q_bytes = (size_t) n_vec * nb * sizeof(cafe7_block_q8_0);
    const size_t  o_bytes = (size_t) n_vec * nrows * sizeof(float);

    char * w_d = nullptr; float * x_d = nullptr; cafe7_block_q8_0 * q_d = nullptr; float * o_d = nullptr;
    int rc = 0;
#define CAFE7_TRY(expr) do { if ((expr) != cudaSuccess) { rc = 2; goto done; } } while (0)
    CAFE7_TRY(cudaSetDevice(device));
    CAFE7_TRY(cudaMalloc((void **) &w_d, w_bytes));
    CAFE7_TRY(cudaMalloc((void **) &x_d, x_bytes));
    CAFE7_TRY(cudaMalloc((void **) &q_d, q_bytes));
    CAFE7_TRY(cudaMalloc((void **) &o_d, o_bytes));
    CAFE7_TRY(cudaMemcpy(w_d, w, w_bytes, cudaMemcpyHostToDevice)); // packed bytes as-is: no staging/repack
    CAFE7_TRY(cudaMemcpy(x_d, x, x_bytes, cudaMemcpyHostToDevice));
    {
        const int64_t n_q = nb * n_vec;
        cafe7_quantize_q8_0_kernel<<<(n_q + CAFE7_BLOCK_SIZE - 1) / CAFE7_BLOCK_SIZE, CAFE7_BLOCK_SIZE>>>(
            (const char *) x_d, q_d, nb, n_vec, 1, 1, (int64_t) ncols*sizeof(float), 0, 0);
        CAFE7_TRY(cudaGetLastError());
        const int64_t n_o = (int64_t) nrows * n_vec;
        const int64_t row_bytes = nb * (int64_t) sizeof(cafe7_block_mxfp4);
        cafe7_mxfp4_exact_kernel<<<(n_o + CAFE7_BLOCK_SIZE - 1) / CAFE7_BLOCK_SIZE, CAFE7_BLOCK_SIZE>>>(
            w_d, q_d, nullptr, o_d, (int) nb,
            nrows, n_vec, 1, 1, (int64_t) nrows*sizeof(float), 0, 0,
            row_bytes, 0, 0, n_vec, 1, 1, 1, 0, 0);
        CAFE7_TRY(cudaGetLastError());
    }
    CAFE7_TRY(cudaMemcpy(out, o_d, o_bytes, cudaMemcpyDeviceToHost));
#undef CAFE7_TRY
done:
    if (o_d) { cudaFree(o_d); }
    if (q_d) { cudaFree(q_d); }
    if (x_d) { cudaFree(x_d); }
    if (w_d) { cudaFree(w_d); }
    return rc;
}
