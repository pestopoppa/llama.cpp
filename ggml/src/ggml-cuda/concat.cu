#include "concat.cuh"

#include <stdint.h>
#include <atomic>
#include <cstdlib>

// contiguous kernels
template <typename T, int dim>
static __global__ void __launch_bounds__(CUDA_CONCAT_BLOCK_SIZE) concat_cont(const T * x,
                                                                             const T * y,
                                                                             T *       dst,
                                                                             int64_t   ne00,
                                                                             int64_t   ne01,
                                                                             int64_t   ne02,
                                                                             int64_t   ne0,
                                                                             int64_t   ne1,
                                                                             int64_t   ne2) {
    static_assert(dim >= 0 && dim <= 2, "dim must be in [0, 2]");

    const int64_t n = ne0 * ne1 * ne2;

    ggml_cuda_pdl_sync();
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) blockDim.x * gridDim.x) {
        if constexpr (dim == 0) {
            const int64_t row = i / ne0;
            const int64_t i0  = i - row * ne0;

            if (i0 < ne00) {
                dst[i] = x[row * ne00 + i0];
            } else {
                dst[i] = y[row * (ne0 - ne00) + (i0 - ne00)];
            }
        } else if constexpr (dim == 1) {
            const int64_t dst_plane  = ne0 * ne1;
            const int64_t src0_plane = ne0 * ne01;
            const int64_t src1_plane = dst_plane - src0_plane;
            const int64_t i2         = i / dst_plane;
            const int64_t i01        = i - i2 * dst_plane;

            if (i01 < src0_plane) {
                dst[i] = x[i2 * src0_plane + i01];
            } else {
                dst[i] = y[i2 * src1_plane + (i01 - src0_plane)];
            }
        } else {
            const int64_t src0_size = ne0 * ne1 * ne02;

            if (i < src0_size) {
                dst[i] = x[i];
            } else {
                dst[i] = y[i - src0_size];
            }
        }
    }
}

template <typename T>
static void concat_cont_cuda(const T * x,
                             const T * y,
                             T *       dst,
                             int64_t   ne00,
                             int64_t   ne01,
                             int64_t   ne02,
                             int64_t   ne0,
                             int64_t   ne1,
                             int64_t   ne2,
                             int       dim,
                             cudaStream_t stream) {
    const int64_t n          = ne0 * ne1 * ne2;
    const int     num_blocks = (n + CUDA_CONCAT_BLOCK_SIZE - 1) / CUDA_CONCAT_BLOCK_SIZE;

    if (dim == 0) {
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, CUDA_CONCAT_BLOCK_SIZE, 0, stream);
        ggml_cuda_kernel_launch(concat_cont<T, 0>, launch_params, x, y, dst, ne00, ne01, ne02, ne0, ne1, ne2);
        return;
    }
    if (dim == 1) {
        concat_cont<T, 1><<<num_blocks, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(x, y, dst, ne00, ne01, ne02, ne0, ne1, ne2);
        return;
    }
    concat_cont<T, 2><<<num_blocks, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(x, y, dst, ne00, ne01, ne02, ne0, ne1, ne2);
}

// non-contiguous kernel (slow)
template <typename T, int dim>
static __global__ void __launch_bounds__(CUDA_CONCAT_BLOCK_SIZE)
    concat_non_cont(
        const char * src0,
        const char * src1,
              char * dst,
           int64_t   ne00,
           int64_t   ne01,
           int64_t   ne02,
           int64_t   ne03,
          uint64_t   nb00,
          uint64_t   nb01,
          uint64_t   nb02,
          uint64_t   nb03,
           int64_t /*ne10*/,
           int64_t /*ne11*/,
           int64_t /*ne12*/,
           int64_t /*ne13*/,
          uint64_t   nb10,
          uint64_t   nb11,
          uint64_t   nb12,
          uint64_t   nb13,
           int64_t   ne0,
           int64_t /*ne1*/,
           int64_t /*ne2*/,
           int64_t /*ne3*/,
          uint64_t   nb0,
          uint64_t   nb1,
          uint64_t   nb2,
          uint64_t   nb3) {
    static_assert(dim >= 0 && dim <= 3, "dim must be in [0, 3]");

    const int64_t i3 = blockIdx.z;
    const int64_t i2 = blockIdx.y;
    const int64_t i1 = blockIdx.x;

    const T * x;

    for (int64_t i0 = threadIdx.x; i0 < ne0; i0 += blockDim.x) {
        if (i0 < ne00 && i1 < ne01 && i2 < ne02 && i3 < ne03) {
            x = (const T *)(src0 + i3*nb03 + i2*nb02 + i1*nb01 + i0*nb00);
        } else {
            if constexpr (dim == 0) {
                x = (const T *)(src1 + i3*nb13 + i2*nb12 + i1*nb11 + (i0 - ne00)*nb10);
            } else if constexpr (dim == 1) {
                x = (const T *)(src1 + i3*nb13 + i2*nb12 + (i1 - ne01)*nb11 + i0*nb10);
            } else if constexpr (dim == 2) {
                x = (const T *)(src1 + i3*nb13 + (i2 - ne02)*nb12 + i1*nb11 + i0*nb10);
            } else if constexpr (dim == 3) {
                x = (const T *)(src1 + (i3 - ne03)*nb13 + i2*nb12 + i1*nb11 + i0*nb10);
            }
        }

        T * y = (T *)(dst + i3*nb3 + i2*nb2 + i1*nb1 + i0*nb0);

        *y = *x;
    }
}

// AK-C22-SMALLOP-FUSE-2 C2A (GGML_CUDA_AK_CONCAT_FLAT=1, default off): the non-contiguous kernel above runs one
// block of CUDA_CONCAT_BLOCK_SIZE threads per dst row, so a short row (the GDN conv input concat(conv_states, qkv^T),
// ne0 = d_conv - 1 + n_tokens = 11 at verify width 8, 10240 rows) idles ~95 % of every block. This variant maps one
// thread to one dst element over the flattened dst and copies the same bytes (bit-identical by construction).
template <typename T, int dim>
static __global__ void __launch_bounds__(CUDA_CONCAT_BLOCK_SIZE)
    concat_non_cont_flat(
        const char * src0, const char * src1, char * dst,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const uint64_t nb00, const uint64_t nb01, const uint64_t nb02, const uint64_t nb03,
        const uint64_t nb10, const uint64_t nb11, const uint64_t nb12, const uint64_t nb13,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3,
        const uint64_t nb0, const uint64_t nb1, const uint64_t nb2, const uint64_t nb3) {
    const int64_t n = ne0*ne1*ne2*ne3;
    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < n; i += (int64_t) blockDim.x*gridDim.x) {
        int64_t r = i;
        const int64_t i0 = r % ne0; r /= ne0;
        const int64_t i1 = r % ne1; r /= ne1;
        const int64_t i2 = r % ne2;
        const int64_t i3 = r / ne2;
        const T * x;
        if (i0 < ne00 && i1 < ne01 && i2 < ne02 && i3 < ne03) {
            x = (const T *)(src0 + i3*nb03 + i2*nb02 + i1*nb01 + i0*nb00);
        } else if constexpr (dim == 0) {
            x = (const T *)(src1 + i3*nb13 + i2*nb12 + i1*nb11 + (i0 - ne00)*nb10);
        } else if constexpr (dim == 1) {
            x = (const T *)(src1 + i3*nb13 + i2*nb12 + (i1 - ne01)*nb11 + i0*nb10);
        } else if constexpr (dim == 2) {
            x = (const T *)(src1 + i3*nb13 + (i2 - ne02)*nb12 + i1*nb11 + i0*nb10);
        } else {
            x = (const T *)(src1 + (i3 - ne03)*nb13 + i2*nb12 + i1*nb11 + i0*nb10);
        }
        *(T *)(dst + i3*nb3 + i2*nb2 + i1*nb1 + i0*nb0) = *x;
    }
}

// Wave 29G (GGML_HIP_CONCAT_FAST_W29G, default on; =0 disables): LDS-tiled dim-0 concat for the GDN conv input
// concat(conv_states [K-1, C, S], transpose(qkv [C, T, S]), 0). There src1->nb[1] == sizeof(T) while
// src1->nb[0] == C*sizeof(T), so concat_non_cont (one block per dst row, lanes along i0) issues one 4-byte load per
// lane at a stride of C*4 bytes: every lane hits its own cache line and the copy runs at ~50-100 GB/s. Here each
// block owns a 64 (i0) x 64 (i1) dst tile: the load phase maps lanes to i1 (coalesced src1 reads), the store phase
// maps lanes to i0 (coalesced dst writes), with a padded LDS tile in between. Pure copy: bit-identical by construction.
#define W29G_TILE 64
#define W29G_ROWS (CUDA_CONCAT_BLOCK_SIZE / W29G_TILE)

template <typename T>
static __global__ void __launch_bounds__(CUDA_CONCAT_BLOCK_SIZE)
    concat_dim0_tiled_w29g(
        const char * __restrict__ src0, const char * __restrict__ src1, char * __restrict__ dst,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const uint64_t nb00, const uint64_t nb01, const uint64_t nb02, const uint64_t nb03,
        const uint64_t nb10, const uint64_t nb11, const uint64_t nb12, const uint64_t nb13,
        const int64_t ne0, const int64_t ne1, const int64_t ne2,
        const uint64_t nb0, const uint64_t nb1, const uint64_t nb2, const uint64_t nb3) {
    __shared__ T tile[W29G_TILE][W29G_TILE + 1];

    const int64_t i0b = (int64_t) blockIdx.x * W29G_TILE;
    const int64_t i1b = (int64_t) blockIdx.y * W29G_TILE;
    const int64_t i2  = (int64_t) blockIdx.z % ne2;
    const int64_t i3  = (int64_t) blockIdx.z / ne2;

    const int tx = threadIdx.x % W29G_TILE;
    const int ty = threadIdx.x / W29G_TILE;

    ggml_cuda_pdl_sync();

    // load: lanes along i1
    {
        const int64_t i1 = i1b + tx;
        if (i1 < ne1) {
            const bool in0_12 = i1 < ne01 && i2 < ne02 && i3 < ne03;
            const char * s0 = src0 + i3*nb03 + i2*nb02 + i1*nb01;
            const char * s1 = src1 + i3*nb13 + i2*nb12 + i1*nb11;
#pragma unroll 4
            for (int r = ty; r < W29G_TILE; r += W29G_ROWS) {
                const int64_t i0 = i0b + r;
                if (i0 < ne0) {
                    const T * x = (i0 < ne00 && in0_12) ? (const T *)(s0 + i0*nb00)
                                                       : (const T *)(s1 + (i0 - ne00)*nb10);
                    tile[r][tx] = *x;
                }
            }
        }
    }
    __syncthreads();
    // store: lanes along i0
    {
        const int64_t i0 = i0b + tx;
        if (i0 < ne0) {
            char * d = dst + i3*nb3 + i2*nb2 + i0*nb0;
#pragma unroll 4
            for (int r = ty; r < W29G_TILE; r += W29G_ROWS) {
                const int64_t i1 = i1b + r;
                if (i1 < ne1) {
                    *(T *)(d + i1*nb1) = tile[tx][r];
                }
            }
        }
    }
}

static bool w29g_concat_fast_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_CONCAT_FAST_W29G");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

static std::atomic<uint64_t> g_w29g_concat_fast_n_calls{0};

static std::atomic<uint64_t> g_ak_concat_flat_n_calls{0};

uint64_t ggml_cuda_ak_concat_flat_n_calls() {
    return g_ak_concat_flat_n_calls.load();
}

static bool ak_concat_flat_enabled() {
    static const bool on = [] {
        return ggml_c27r6_default_cuda_ak_concat_flat(getenv("GGML_CUDA_AK_CONCAT_FLAT"));
    }();
    return on;
}

template <typename T>
static void concat_cuda(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, int dim, cudaStream_t stream) {
    if (dim != 3 && ggml_is_contiguous_to_3(src0) && ggml_is_contiguous_to_3(src1)) {
        const T * src0_d = (const T *) src0->data;
        const T * src1_d = (const T *) src1->data;
        T *       dst_d  = (T *) dst->data;

        for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
            concat_cont_cuda(
                    src0_d + i3*(src0->nb[3] / sizeof(T)),
                    src1_d + i3*(src1->nb[3] / sizeof(T)),
                    dst_d  + i3*( dst->nb[3] / sizeof(T)),
                    ggml_row_size(src0->type, src0->ne[0])/sizeof(T), src0->ne[1], src0->ne[2],
                    ggml_row_size(dst->type, dst->ne[0])/sizeof(T),  dst->ne[1],  dst->ne[2], dim, stream);
        }
    } else if (dim == 3 && ggml_is_contiguous(src0) && ggml_is_contiguous(src1)) {
        const size_t size0 = ggml_nbytes(src0);
        const size_t size1 = ggml_nbytes(src1);

        CUDA_CHECK(cudaMemcpyAsync((char *) dst->data,         src0->data, size0, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync((char *) dst->data + size0, src1->data, size1, cudaMemcpyDeviceToDevice, stream));
    } else {
        GGML_ASSERT(!ggml_is_quantized(src0->type));

        // Wave 29G: transposed (i1-contiguous) src1 in a dim-0 concat -> LDS-tiled transpose-copy
        if (dim == 0 && sizeof(T) <= 4 && w29g_concat_fast_enabled() && src1->nb[1] == sizeof(T) && src1->nb[0] != sizeof(T) &&
                dst->ne[0] >= 32 && dst->ne[1] >= 32 &&
                (dst->ne[1] + W29G_TILE - 1)/W29G_TILE <= 65535 && dst->ne[2]*dst->ne[3] <= 65535) {
            const dim3 grid((unsigned) ((dst->ne[0] + W29G_TILE - 1)/W29G_TILE),
                            (unsigned) ((dst->ne[1] + W29G_TILE - 1)/W29G_TILE),
                            (unsigned) (dst->ne[2]*dst->ne[3]));
            concat_dim0_tiled_w29g<T><<<grid, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(
                (const char *) src0->data, (const char *) src1->data, (char *) dst->data,
                src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
                src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
                dst->ne[0], dst->ne[1], dst->ne[2],
                dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
            if (g_w29g_concat_fast_n_calls.fetch_add(1) == 0) {
                GGML_LOG_INFO("ggml_cuda_concat: Wave 29G tiled dim-0 concat path ran (dst %lld x %lld x %lld x %lld)\n",
                              (long long) dst->ne[0], (long long) dst->ne[1], (long long) dst->ne[2], (long long) dst->ne[3]);
            }
            return;
        }

        if (ak_concat_flat_enabled() && dst->ne[0] < CUDA_CONCAT_BLOCK_SIZE/2) {
            const int64_t n    = ggml_nelements(dst);
            const int     grid = (int) std::min<int64_t>((n + CUDA_CONCAT_BLOCK_SIZE - 1)/CUDA_CONCAT_BLOCK_SIZE, 65535);
            auto launch_flat = [&](auto dim) {
                concat_non_cont_flat<T, dim><<<grid, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(
                    (const char *) src0->data, (const char *) src1->data, (char *) dst->data,
                    src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
                    src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                    src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
                    dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
                    dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
            };
            switch (dim) {
                case 0: launch_flat(std::integral_constant<int, 0>{}); break;
                case 1: launch_flat(std::integral_constant<int, 1>{}); break;
                case 2: launch_flat(std::integral_constant<int, 2>{}); break;
                case 3: launch_flat(std::integral_constant<int, 3>{}); break;
                default: GGML_ABORT("Invalid dim: %d", dim);
            }
            const uint64_t c = g_ak_concat_flat_n_calls.fetch_add(1);
            if (c == 0) {
                GGML_LOG_INFO("ggml_cuda_ak_concat_flat: AK-C22-SMALLOP-FUSE-2 C2A flat non-contiguous concat path ran "
                              "(dim %d, dst %lld x %lld x %lld x %lld)\n", dim, (long long) dst->ne[0], (long long) dst->ne[1],
                              (long long) dst->ne[2], (long long) dst->ne[3]);
            }
            return;
        }

        dim3 grid_dim(dst->ne[1], dst->ne[2], dst->ne[3]);
        auto launch_kernel = [&](auto dim) {
            concat_non_cont<T, dim><<<grid_dim, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(
                (const char *) src0->data, (const char *) src1->data, (char *) dst->data,
                src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
                src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
                dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
                dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
        };
        switch (dim) {
            case 0:
                launch_kernel(std::integral_constant<int, 0>{});
                break;
            case 1:
                launch_kernel(std::integral_constant<int, 1>{});
                break;
            case 2:
                launch_kernel(std::integral_constant<int, 2>{});
                break;
            case 3:
                launch_kernel(std::integral_constant<int, 3>{});
                break;
            default:
                GGML_ABORT("Invalid dim: %d", dim);
                break;
        }
    }
}

void ggml_cuda_op_concat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    cudaStream_t stream = ctx.stream();

    const int32_t dim = ((int32_t *) dst->op_params)[0];

    GGML_ASSERT(src0->type == src1->type);
    GGML_ASSERT(dst->type  == src0->type);

    if (ggml_is_quantized(src0->type)) {
        if (dim == 3) {
            GGML_ASSERT(ggml_is_contiguous(src0));
            GGML_ASSERT(ggml_is_contiguous(src1));
        } else {
            GGML_ASSERT(ggml_is_contiguous_to_3(src0));
            GGML_ASSERT(ggml_is_contiguous_to_3(src1));
        }
        GGML_ASSERT(src0->ne[0] % ggml_blck_size(src0->type) == 0);
        GGML_ASSERT(src1->ne[0] % ggml_blck_size(src1->type) == 0);

        // if first 3 dimensions are contiguous and ne[0] is multiple of the block size we can concat both tensors as byte tensors
        concat_cuda<uint8_t>(src0, src1, dst, dim, stream);
    } else {
        GGML_ASSERT(ggml_blck_size(src0->type) == 1);

        switch (ggml_type_size(src0->type)) {
            case 1:
                concat_cuda<uint8_t>(src0, src1, dst, dim, stream);
                break;
            case 2:
                concat_cuda<uint16_t>(src0, src1, dst, dim, stream);
                break;
            case 4:
                concat_cuda<uint32_t>(src0, src1, dst, dim, stream);
                break;
            case 8:
                concat_cuda<uint64_t>(src0, src1, dst, dim, stream);
                break;
            default:
                GGML_ABORT("Unsupported type size: %zu", ggml_type_size(src0->type));
                break;
        }
    }
}
