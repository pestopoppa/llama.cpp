#include "ops.h"

#include "ggml-cpu-impl.h"
#include "ggml-cpu.h"
#include "ggml-c27r6-defaults.h"
#include "ggml-impl.h"
#include "binary-ops.h"
#include "simd-gemm.h"
#include "ggml.h"
#include "unary-ops.h"
#include "vec.h"
#include "get-rows-iq-avx512.h" // OPT-92
#include "argsort-avx512.h" // OPT-155
#include "opt168-avx512.h"
#ifdef GGML_IQK_FLASH_ATTENTION
#include "iqk/iqk_mul_mat.h" // AKX-ALL-LB4: iqk_flash_attn_noalibi
#include <functional>
#include <climits>
#endif

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

// INF-70 WRAP-8: GGML_STATIC_CHUNKS=1 gives the FA_EXT prefill and GATED_DELTA_NET chunkers one static chunk per
// thread (the chunker subset of ggml_is_numa(), without the affinity/loader family that disqualifies --numa).
// Default off; read once. Must stay declared before its two users below.
static bool ggml_static_chunks(void) {
    static int v = -1;
    if (v < 0) {
        const char * s = getenv("GGML_STATIC_CHUNKS");
        v = (s && s[0] && s[0] != '0') ? 1 : 0;
    }
    return v == 1;
}

// The gather_rows_e4m3_e8m0 profiler, and everything it needs, exists only in a profiling
// build (-DGGML_CPU_PROF, cmake option GGML_CPU_PROF).  The measured build must carry none of
// it -- not the counters, not their headers, not their strings.
#ifdef GGML_CPU_PROF
#include <atomic>
#include <functional>
#include <mutex>

// gather_rows_e4m3_e8m0 level-2 profiling attributes page faults to the op through per-thread
// rusage. Everything else in that profiler is portable; this is the one piece that is not.
#if defined(__linux__)
#include <sys/resource.h>
#if defined(RUSAGE_THREAD)
#define GGML_GATHER_PROF_RUSAGE 1
#endif
#endif
#endif // GGML_CPU_PROF

static bool ggml_opt_enabled(std::atomic<int> & cached, const char * name) {
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * s = getenv(name);
        v = s && s[0] == '1' && s[1] == '\0';
        cached.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

static bool ggml_disjoint(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || !a->data || !b->data) return true;
    const uintptr_t x = (uintptr_t) a->data, y = (uintptr_t) b->data;
    return x <= y ? y - x >= ggml_nbytes(a) : x - y >= ggml_nbytes(b);
}

static bool ggml_regular_rows(const ggml_tensor * t) {
    return t->nb[1] >= ggml_row_size(t->type, t->ne[0]) &&
           t->nb[2] >= t->nb[1]*(size_t)t->ne[1] &&
           t->nb[3] >= t->nb[2]*(size_t)t->ne[2];
}

static size_t ggml_row_offset(const ggml_tensor * t, int64_t row) {
    const int64_t i1 = row % t->ne[1];
    const int64_t i2 = (row / t->ne[1]) % t->ne[2];
    const int64_t i3 = row / (t->ne[1]*t->ne[2]);
    return i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3];
}

// ggml_compute_forward_dup

// C11-CPU-SSM-CPY: balanced row copy, default ON (champion C11 fold); GGML_CPY_BALANCE=0 disables.
// The row-structured copy paths below split work over ne01 only. The recurrent-state
// snapshot write (delta-net-base.cpp: ggml_cpy(view(gdn_out), view(ssm_states_all)),
// ne = {n_embd_s, n_seqs=1, n_written<=K, 1}) has ne01 = 1, so ONE thread copies every
// multi-MB snapshot while the other nth-1 wait at the barrier. With the balance on, when
// ne01 < nth the flattened (row, byte) space is cut into nth equal 64-byte-aligned byte
// ranges and each thread memcpys the row segments that fall in its range. Every byte of
// dst is written exactly once from the same src byte -> byte-identical by construction.
static bool ggml_cpy_balance_enabled(void) {
    static const bool v = [] {
        const char * s = getenv("GGML_CPY_BALANCE");
        return s == NULL || atoi(s) != 0; // default ON; GGML_CPY_BALANCE=0 disables
    }();
    return v;
}

static int64_t ggml_cpy_balance_min_bytes(void) {
    static const int64_t v = []() -> int64_t {
        const char * s = getenv("GGML_CPY_BALANCE_MIN_BYTES");
        const int64_t d = s ? atoll(s) : 65536;
        return d < 0 ? 0 : d;
    }();
    return v;
}

// rows are (i01, i02, i03) with identical row structure in src0 and dst; each row is rs bytes,
// contiguous in both. Returns true if it handled the copy for this thread.
static bool ggml_cpy_rows_balanced(const ggml_compute_params * params, ggml_tensor * dst, size_t rs) {
    const ggml_tensor * src0 = dst->src[0];
    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t ne01 = src0->ne[1], ne02 = src0->ne[2], ne03 = src0->ne[3];
    if (nth <= 1 || ne01 >= nth || !ggml_cpy_balance_enabled()) {
        return false;
    }
    const int64_t nrows = ne01*ne02*ne03;
    const size_t  total = (size_t) nrows * rs;
    if (rs == 0 || (int64_t) total < ggml_cpy_balance_min_bytes()) {
        return false;
    }

    const size_t align = 64;
    size_t chunk = (total + nth - 1) / nth;
    chunk = (chunk + align - 1) / align * align;
    size_t b0 = MIN(chunk * (size_t) ith, total);
    const size_t b1 = MIN(b0 + chunk, total);

    while (b0 < b1) {
        const int64_t r   = (int64_t) (b0 / rs);
        const size_t  off = b0 % rs;
        const size_t  n   = MIN(rs - off, b1 - b0);
        const int64_t i01 = r % ne01;
        const int64_t i02 = (r / ne01) % ne02;
        const int64_t i03 = r / (ne01*ne02);
        memcpy(
            ((char *)  dst->data + i01*dst->nb[1]  + i02*dst->nb[2]  + i03*dst->nb[3]  + off),
            ((char *) src0->data + i01*src0->nb[1] + i02*src0->nb[2] + i03*src0->nb[3] + off),
            n);
        b0 += n;
    }
    return true;
}

static void ggml_compute_forward_dup_same_cont(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(src0));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(src0));
    GGML_ASSERT(src0->type == dst->type);

    const size_t nb0 = ggml_type_size(src0->type);

    const int ith = params->ith; // thread index
    const int nth = params->nth; // number of threads

    // parallelize by blocks
    const int nk = ggml_nelements(src0)/ggml_blck_size(src0->type);
    const int dr = (nk + nth - 1) / nth;
    const int k0 = dr * ith;
    const int k1 = MIN(k0 + dr, nk);

    if (k0 < k1) {
        memcpy(
            ((char *)  dst->data + k0*nb0),
            ((char *) src0->data + k0*nb0),
            (k1 - k0) * nb0);
    }
}

#if defined(__AVX512F__)
static void ggml_dup_transpose_16x16(const char * src, size_t stride, float * dst, size_t dst_stride) {
    __m512 r[16];
    for (int i = 0; i < 16; ++i) {
        r[i] = _mm512_loadu_ps((const float *) (src + i*stride));
    }
    const __m512i lo0 = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    const __m512i hi0 = _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
    const __m512 a0_0 = _mm512_permutex2var_ps(r[0], lo0, r[1]);
    r[1] = _mm512_permutex2var_ps(r[0], hi0, r[1]);
    r[0] = a0_0;
    const __m512 a0_2 = _mm512_permutex2var_ps(r[2], lo0, r[3]);
    r[3] = _mm512_permutex2var_ps(r[2], hi0, r[3]);
    r[2] = a0_2;
    const __m512 a0_4 = _mm512_permutex2var_ps(r[4], lo0, r[5]);
    r[5] = _mm512_permutex2var_ps(r[4], hi0, r[5]);
    r[4] = a0_4;
    const __m512 a0_6 = _mm512_permutex2var_ps(r[6], lo0, r[7]);
    r[7] = _mm512_permutex2var_ps(r[6], hi0, r[7]);
    r[6] = a0_6;
    const __m512 a0_8 = _mm512_permutex2var_ps(r[8], lo0, r[9]);
    r[9] = _mm512_permutex2var_ps(r[8], hi0, r[9]);
    r[8] = a0_8;
    const __m512 a0_10 = _mm512_permutex2var_ps(r[10], lo0, r[11]);
    r[11] = _mm512_permutex2var_ps(r[10], hi0, r[11]);
    r[10] = a0_10;
    const __m512 a0_12 = _mm512_permutex2var_ps(r[12], lo0, r[13]);
    r[13] = _mm512_permutex2var_ps(r[12], hi0, r[13]);
    r[12] = a0_12;
    const __m512 a0_14 = _mm512_permutex2var_ps(r[14], lo0, r[15]);
    r[15] = _mm512_permutex2var_ps(r[14], hi0, r[15]);
    r[14] = a0_14;
    const __m512i lo1 = _mm512_setr_epi32(0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23);
    const __m512i hi1 = _mm512_setr_epi32(8, 9, 24, 25, 10, 11, 26, 27, 12, 13, 28, 29, 14, 15, 30, 31);
    const __m512 a1_0 = _mm512_permutex2var_ps(r[0], lo1, r[2]);
    r[2] = _mm512_permutex2var_ps(r[0], hi1, r[2]);
    r[0] = a1_0;
    const __m512 a1_1 = _mm512_permutex2var_ps(r[1], lo1, r[3]);
    r[3] = _mm512_permutex2var_ps(r[1], hi1, r[3]);
    r[1] = a1_1;
    const __m512 a1_4 = _mm512_permutex2var_ps(r[4], lo1, r[6]);
    r[6] = _mm512_permutex2var_ps(r[4], hi1, r[6]);
    r[4] = a1_4;
    const __m512 a1_5 = _mm512_permutex2var_ps(r[5], lo1, r[7]);
    r[7] = _mm512_permutex2var_ps(r[5], hi1, r[7]);
    r[5] = a1_5;
    const __m512 a1_8 = _mm512_permutex2var_ps(r[8], lo1, r[10]);
    r[10] = _mm512_permutex2var_ps(r[8], hi1, r[10]);
    r[8] = a1_8;
    const __m512 a1_9 = _mm512_permutex2var_ps(r[9], lo1, r[11]);
    r[11] = _mm512_permutex2var_ps(r[9], hi1, r[11]);
    r[9] = a1_9;
    const __m512 a1_12 = _mm512_permutex2var_ps(r[12], lo1, r[14]);
    r[14] = _mm512_permutex2var_ps(r[12], hi1, r[14]);
    r[12] = a1_12;
    const __m512 a1_13 = _mm512_permutex2var_ps(r[13], lo1, r[15]);
    r[15] = _mm512_permutex2var_ps(r[13], hi1, r[15]);
    r[13] = a1_13;
    const __m512i lo2 = _mm512_setr_epi32(0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23);
    const __m512i hi2 = _mm512_setr_epi32(8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31);
    const __m512 a2_0 = _mm512_permutex2var_ps(r[0], lo2, r[4]);
    r[4] = _mm512_permutex2var_ps(r[0], hi2, r[4]);
    r[0] = a2_0;
    const __m512 a2_1 = _mm512_permutex2var_ps(r[1], lo2, r[5]);
    r[5] = _mm512_permutex2var_ps(r[1], hi2, r[5]);
    r[1] = a2_1;
    const __m512 a2_2 = _mm512_permutex2var_ps(r[2], lo2, r[6]);
    r[6] = _mm512_permutex2var_ps(r[2], hi2, r[6]);
    r[2] = a2_2;
    const __m512 a2_3 = _mm512_permutex2var_ps(r[3], lo2, r[7]);
    r[7] = _mm512_permutex2var_ps(r[3], hi2, r[7]);
    r[3] = a2_3;
    const __m512 a2_8 = _mm512_permutex2var_ps(r[8], lo2, r[12]);
    r[12] = _mm512_permutex2var_ps(r[8], hi2, r[12]);
    r[8] = a2_8;
    const __m512 a2_9 = _mm512_permutex2var_ps(r[9], lo2, r[13]);
    r[13] = _mm512_permutex2var_ps(r[9], hi2, r[13]);
    r[9] = a2_9;
    const __m512 a2_10 = _mm512_permutex2var_ps(r[10], lo2, r[14]);
    r[14] = _mm512_permutex2var_ps(r[10], hi2, r[14]);
    r[10] = a2_10;
    const __m512 a2_11 = _mm512_permutex2var_ps(r[11], lo2, r[15]);
    r[15] = _mm512_permutex2var_ps(r[11], hi2, r[15]);
    r[11] = a2_11;
    const __m512i lo3 = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23);
    const __m512i hi3 = _mm512_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31);
    const __m512 a3_0 = _mm512_permutex2var_ps(r[0], lo3, r[8]);
    r[8] = _mm512_permutex2var_ps(r[0], hi3, r[8]);
    r[0] = a3_0;
    const __m512 a3_1 = _mm512_permutex2var_ps(r[1], lo3, r[9]);
    r[9] = _mm512_permutex2var_ps(r[1], hi3, r[9]);
    r[1] = a3_1;
    const __m512 a3_2 = _mm512_permutex2var_ps(r[2], lo3, r[10]);
    r[10] = _mm512_permutex2var_ps(r[2], hi3, r[10]);
    r[2] = a3_2;
    const __m512 a3_3 = _mm512_permutex2var_ps(r[3], lo3, r[11]);
    r[11] = _mm512_permutex2var_ps(r[3], hi3, r[11]);
    r[3] = a3_3;
    const __m512 a3_4 = _mm512_permutex2var_ps(r[4], lo3, r[12]);
    r[12] = _mm512_permutex2var_ps(r[4], hi3, r[12]);
    r[4] = a3_4;
    const __m512 a3_5 = _mm512_permutex2var_ps(r[5], lo3, r[13]);
    r[13] = _mm512_permutex2var_ps(r[5], hi3, r[13]);
    r[5] = a3_5;
    const __m512 a3_6 = _mm512_permutex2var_ps(r[6], lo3, r[14]);
    r[14] = _mm512_permutex2var_ps(r[6], hi3, r[14]);
    r[6] = a3_6;
    const __m512 a3_7 = _mm512_permutex2var_ps(r[7], lo3, r[15]);
    r[15] = _mm512_permutex2var_ps(r[7], hi3, r[15]);
    r[7] = a3_7;
    _mm512_storeu_ps(dst + 0*dst_stride, r[0]);
    _mm512_storeu_ps(dst + 1*dst_stride, r[8]);
    _mm512_storeu_ps(dst + 2*dst_stride, r[4]);
    _mm512_storeu_ps(dst + 3*dst_stride, r[12]);
    _mm512_storeu_ps(dst + 4*dst_stride, r[2]);
    _mm512_storeu_ps(dst + 5*dst_stride, r[10]);
    _mm512_storeu_ps(dst + 6*dst_stride, r[6]);
    _mm512_storeu_ps(dst + 7*dst_stride, r[14]);
    _mm512_storeu_ps(dst + 8*dst_stride, r[1]);
    _mm512_storeu_ps(dst + 9*dst_stride, r[9]);
    _mm512_storeu_ps(dst + 10*dst_stride, r[5]);
    _mm512_storeu_ps(dst + 11*dst_stride, r[13]);
    _mm512_storeu_ps(dst + 12*dst_stride, r[3]);
    _mm512_storeu_ps(dst + 13*dst_stride, r[11]);
    _mm512_storeu_ps(dst + 14*dst_stride, r[7]);
    _mm512_storeu_ps(dst + 15*dst_stride, r[15]);
}

#endif

template<typename src_t, typename dst_t>
static void ggml_compute_forward_dup_flt(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(src0));
    GGML_ASSERT(!ggml_is_quantized(src0->type) && !ggml_is_quantized(dst->type));

    GGML_TENSOR_UNARY_OP_LOCALS

    const int ith = params->ith; // thread index
    const int nth = params->nth; // number of threads

    // parallelize by rows
    const int nr = ne01;
    // number of rows per thread
    const int dr = (nr + nth - 1) / nth;
    // row range for this thread
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    // case: type & row size equal
    if (src0->type == dst->type &&
        ne00 == ne0 &&
        nb00 == ggml_type_size(src0->type) && nb0 == ggml_type_size(dst->type)) {
        // copy by rows
        const size_t rs = ne00*nb00;
        if (ggml_cpy_rows_balanced(params, dst, rs)) {
            return;
        }
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = ir0; i01 < ir1; i01++) {
                    memcpy(
                        ((char *)  dst->data + i01*nb1  + i02*nb2  + i03*nb3),
                        ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03),
                        rs);
                }
            }
        }
        return;
    }

    // case: dst tensor is contiguous
    if (ggml_is_contiguous(dst)) {
        if (nb00 == sizeof(src_t)) {
            if constexpr (std::is_same_v<dst_t, src_t>) {
                // same type
                size_t id = 0;
                const size_t rs = ne00 * nb00;
                char * dst_ptr = (char *) dst->data;

                for (int i03 = 0; i03 < ne03; i03++) {
                    for (int i02 = 0; i02 < ne02; i02++) {
                        id += rs * ir0;
                        for (int i01 = ir0; i01 < ir1; i01++) {
                            const char * src0_ptr = (char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;
                            memcpy(dst_ptr + id, src0_ptr, rs);
                            id += rs;
                        }
                        id += rs * (ne01 - ir1);
                    }
                }
            } else {
                // casting between non-quantized types
                if constexpr (std::is_same_v<src_t, ggml_fp16_t> && std::is_same_v<dst_t, float>) {
                    // Wave10: Multi-threaded AVX-512 F16->F32 cast even when ne01 == 1 (e.g. kq_mask [n_kv, 1])
                    if (ggml_is_contiguous(src0)) {
                        const int64_t ne  = ggml_nelements(src0);
                        const int64_t n16 = (ne + 15) / 16;
                        const int64_t c0  = MIN(ne, ((n16 * ith) / nth) * 16);
                        const int64_t c1  = MIN(ne, ((n16 * (ith + 1)) / nth) * 16);
                        if (c0 < c1) {
                            ggml_cpu_fp16_to_fp32((const ggml_fp16_t *) src0->data + c0, (float *) dst->data + c0, c1 - c0);
                        }
                        return;
                    }
                }
                if constexpr (std::is_same_v<src_t, float> && std::is_same_v<dst_t, ggml_fp16_t>) {
                    // Wave11: Multi-threaded AVX-512 F32->F16 cast regardless of ne01 (e.g. DS41 comp_k/k_cand)
                    if (ggml_is_contiguous(src0)) {
                        const int64_t ne  = ggml_nelements(src0);
                        const int64_t n16 = (ne + 15) / 16;
                        const int64_t c0  = MIN(ne, ((n16 * ith) / nth) * 16);
                        const int64_t c1  = MIN(ne, ((n16 * (ith + 1)) / nth) * 16);
                        if (c0 < c1) {
                            ggml_cpu_fp32_to_fp16((const float *) src0->data + c0, (ggml_fp16_t *) dst->data + c0, c1 - c0);
                        }
                        return;
                    }
                }
                size_t id = 0;
                dst_t * dst_ptr = (dst_t *) dst->data;

                for (int i03 = 0; i03 < ne03; i03++) {
                    for (int i02 = 0; i02 < ne02; i02++) {
                        id += ne00 * ir0;
                        for (int i01 = ir0; i01 < ir1; i01++) {
                            const src_t * src0_ptr = (src_t *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
                            for (int i00 = 0; i00 < ne00; i00++) {
                                float tmp = type_conversion_table<src_t>::to_f32(src0_ptr[i00]);
                                dst_ptr[id] = type_conversion_table<dst_t>::from_f32(tmp);
                                id++;
                            }
                        }
                        id += ne00 * (ne01 - ir1);
                    }
                }
            }
        } else {
            //printf("%s: this is not optimal - fix me\n", __func__);

            size_t id = 0;
            dst_t * dst_ptr = (dst_t *) dst->data;

            for (int i03 = 0; i03 < ne03; i03++) {
                for (int i02 = 0; i02 < ne02; i02++) {
                    id += ne00 * ir0;
                    for (int i01 = ir0; i01 < ir1; i01++) {
                        for (int i00 = 0; i00 < ne00; i00++) {
                            const src_t * src0_ptr = (src_t *) ((char *) src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);

                            float tmp = type_conversion_table<src_t>::to_f32(*src0_ptr);
                            dst_ptr[id] = type_conversion_table<dst_t>::from_f32(tmp);
                            id++;
                        }
                    }
                    id += ne00 * (ne01 - ir1);
                }
            }
        }
        return;
    }

    // dst counters
    int64_t i10 = 0;
    int64_t i11 = 0;
    int64_t i12 = 0;
    int64_t i13 = 0;

    if constexpr (std::is_same_v<dst_t, src_t>) {
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                i10 += ne00 * ir0;
                while (i10 >= ne0) {
                    i10 -= ne0;
                    if (++i11 == ne1) {
                        i11 = 0;
                        if (++i12 == ne2) {
                            i12 = 0;
                            if (++i13 == ne3) {
                                i13 = 0;
                            }
                        }
                    }
                }
                for (int64_t i01 = ir0; i01 < ir1; i01++) {
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        const char * src0_ptr = ((char *) src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
                              char * dst_ptr  = ((char *)  dst->data + i10*nb0  + i11*nb1  + i12*nb2  + i13*nb3);

                        memcpy(dst_ptr, src0_ptr, sizeof(dst_t));

                        if (++i10 == ne00) {
                            i10 = 0;
                            if (++i11 == ne01) {
                                i11 = 0;
                                if (++i12 == ne02) {
                                    i12 = 0;
                                    if (++i13 == ne03) {
                                        i13 = 0;
                                    }
                                }
                            }
                        }
                    }
                }
                i10 += ne00 * (ne01 - ir1);
                while (i10 >= ne0) {
                    i10 -= ne0;
                    if (++i11 == ne1) {
                        i11 = 0;
                        if (++i12 == ne2) {
                            i12 = 0;
                            if (++i13 == ne3) {
                                i13 = 0;
                            }
                        }
                    }
                }
            }
        }

    } else {
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                i10 += ne00 * ir0;
                while (i10 >= ne0) {
                    i10 -= ne0;
                    if (++i11 == ne1) {
                        i11 = 0;
                        if (++i12 == ne2) {
                            i12 = 0;
                            if (++i13 == ne3) {
                                i13 = 0;
                            }
                        }
                    }
                }
                for (int64_t i01 = ir0; i01 < ir1; i01++) {
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        const char * src0_ptr = ((char *) src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
                              char * dst_ptr  = ((char *)  dst->data + i10*nb0  + i11*nb1  + i12*nb2  + i13*nb3);

                        float tmp = type_conversion_table<src_t>::to_f32(*(const src_t *) src0_ptr);
                        *(dst_t *) dst_ptr = type_conversion_table<dst_t>::from_f32(tmp);

                        if (++i10 == ne0) {
                            i10 = 0;
                            if (++i11 == ne1) {
                                i11 = 0;
                                if (++i12 == ne2) {
                                    i12 = 0;
                                    if (++i13 == ne3) {
                                        i13 = 0;
                                    }
                                }
                            }
                        }
                    }
                }
                i10 += ne00 * (ne01 - ir1);
                while (i10 >= ne0) {
                    i10 -= ne0;
                    if (++i11 == ne1) {
                        i11 = 0;
                        if (++i12 == ne2) {
                            i12 = 0;
                            if (++i13 == ne3) {
                                i13 = 0;
                            }
                        }
                    }
                }
            }
        }
    }
}


template<typename src_t>
static void ggml_compute_forward_dup_to_q(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(src0));
    GGML_ASSERT(!ggml_is_quantized(src0->type));

    GGML_TENSOR_UNARY_OP_LOCALS

    const int ith = params->ith; // thread index
    const int nth = params->nth; // number of threads

    // parallelize by rows
    const int nr = ne01;
    // number of rows per thread
    const int dr = (nr + nth - 1) / nth;
    // row range for this thread
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    if (ggml_is_contiguous(dst) &&
            nb00 == sizeof(src_t) &&
            ggml_get_type_traits_cpu(dst->type)->from_float) {
        // casting non-quantized types --> intermediate f32 --> quantized
        ggml_from_float_t const quantize_row_q = ggml_get_type_traits_cpu(dst->type)->from_float;
        float * src0_f32 = (float *) params->wdata + (ne00 + CACHE_LINE_SIZE_F32) * ith;

        size_t id = 0;
        size_t rs = nb0 * (ne00 / ggml_blck_size(dst->type));
        char * dst_ptr = (char *) dst->data;

        for (int i03 = 0; i03 < ne03; i03++) {
            for (int i02 = 0; i02 < ne02; i02++) {
                id += rs * ir0;
                for (int i01 = ir0; i01 < ir1; i01++) {
                    const src_t * src0_ptr = (src_t *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);

                    for (int i00 = 0; i00 < ne00; i00++) {
                        src0_f32[i00] = type_conversion_table<src_t>::to_f32(src0_ptr[i00]);
                    }

                    quantize_row_q(src0_f32, dst_ptr + id, ne00);
                    id += rs;
                }
                id += rs * (ne01 - ir1);
            }
        }
    } else {
        // printf("%s %s\n", ggml_type_name(src0->type), ggml_type_name(dst->type));
        GGML_ABORT("not implemented");
    }
}

// A simplified version of ggml_compute_forward_dup that doesn't do float upcasting, and just plain old memcpy.
static void ggml_compute_forward_dup_bytes(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(src0));
    GGML_ASSERT(src0->type == dst->type);

    GGML_TENSOR_UNARY_OP_LOCALS;

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(dst)) {
        ggml_compute_forward_dup_same_cont(params, dst);
        return;
    }

    const size_t type_size = ggml_type_size(src0->type);

    const int ith = params->ith; // thread index
    const int nth = params->nth; // number of threads

    // parallelize by rows
    const int nr = ne01;
    // number of rows per thread
    const int dr = (nr + nth - 1) / nth;
    // row range for this thread
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    if (src0->type == dst->type &&
        ggml_are_same_shape(src0, dst) &&
        nb00 == type_size && nb0 == type_size) {
        // copy by rows
        const size_t rs = ggml_row_size(src0->type, ne00);
        if (ggml_cpy_rows_balanced(params, dst, rs)) {
            return;
        }
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = ir0; i01 < ir1; i01++) {
                    memcpy(
                        ((char *)  dst->data + i01*nb1  + i02*nb2  + i03*nb3),
                        ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03),
                        rs);
                }
            }
        }
        return;
    }

    if (ggml_is_contiguous(dst)) {
        size_t id = 0;
        char * dst_ptr = (char *) dst->data;
        const size_t rs = ne00 * type_size;

        if (nb00 == type_size) {
            // src0 is contiguous on first dimension, copy by rows
            for (int64_t i03 = 0; i03 < ne03; i03++) {
                for (int64_t i02 = 0; i02 < ne02; i02++) {
                    id += rs * ir0;
                    for (int64_t i01 = ir0; i01 < ir1; i01++) {
                        const char * src0_ptr = (char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;
                        memcpy(dst_ptr + id, src0_ptr, rs);
                        id += rs;
                    }
                    id += rs * (ne01 - ir1);
                }
            }
        } else {
#if defined(__AVX512F__)
            static std::atomic<int> enabled{-1};
            if (src0->type == GGML_TYPE_F32 && !params->use_ref && nb01 == sizeof(float) && nb0 == sizeof(float) &&
                dst != src0 && ggml_disjoint(dst, src0) &&
                ggml_opt_enabled(enabled, "GGML_CPU_DUP_TRANSPOSE_AVX512")) {
                for (int64_t i03 = 0; i03 < ne03; ++i03) {
                    for (int64_t i02 = 0; i02 < ne02; ++i02) {
                        const char * src = (const char *) src0->data + i02*nb02 + i03*nb03;
                        float * out = (float *) dst->data + (i03*ne02 + i02)*ne01*ne00;
                        int64_t y = ir0;
                        for (; y + 16 <= ir1; y += 16) {
                            int64_t x = 0;
                            for (; x + 16 <= ne00; x += 16) {
                                ggml_dup_transpose_16x16(src + x*nb00 + y*nb01, nb00, out + y*ne00 + x, ne00);
                            }
                            for (int64_t j = y; j < y + 16; ++j) {
                                for (int64_t i = x; i < ne00; ++i) {
                                    memcpy(out + j*ne00 + i, src + i*nb00 + j*nb01, sizeof(float));
                                }
                            }
                        }
                        for (; y < ir1; ++y) {
                            for (int64_t x = 0; x < ne00; ++x) {
                                memcpy(out + y*ne00 + x, src + x*nb00 + y*nb01, sizeof(float));
                            }
                        }
                    }
                }
                return;
            }
#endif
            //printf("%s: this is not optimal - fix me\n", __func__);

            for (int64_t i03 = 0; i03 < ne03; i03++) {
                for (int64_t i02 = 0; i02 < ne02; i02++) {
                    id += rs * ir0;
                    for (int64_t i01 = ir0; i01 < ir1; i01++) {
                        for (int64_t i00 = 0; i00 < ne00; i00++) {
                            const char * src0_ptr = (char *) src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03;
                            memcpy(dst_ptr + id, src0_ptr, type_size);

                            id += type_size;
                        }
                    }
                    id += rs * (ne01 - ir1);
                }
            }
        }

        return;
    }

    // dst counters
    int64_t k10 = 0;
    int64_t i11 = 0;
    int64_t i12 = 0;
    int64_t i13 = 0;

    // number of blocks in a row
    const int64_t nk00 = ne00 / ggml_blck_size(src0->type);
    const int64_t nk0  = ne0  / ggml_blck_size(dst->type);

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            k10 += nk00 * ir0;
            while (k10 >= nk0) {
                k10 -= nk0;
                if (++i11 == ne1) {
                    i11 = 0;
                    if (++i12 == ne2) {
                        i12 = 0;
                        if (++i13 == ne3) {
                            i13 = 0;
                        }
                    }
                }
            }
            for (int64_t i01 = ir0; i01 < ir1; i01++) {
                for (int64_t k00 = 0; k00 < nk00; k00++) {
                    const char * src0_ptr = ((char *) src0->data + k00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
                          char * dst_ptr  = ((char *)  dst->data + k10*nb0  + i11*nb1  + i12*nb2  + i13*nb3);

                    memcpy(dst_ptr, src0_ptr, type_size);

                    if (++k10 == nk0) {
                        k10 = 0;
                        if (++i11 == ne1) {
                            i11 = 0;
                            if (++i12 == ne2) {
                                i12 = 0;
                                if (++i13 == ne3) {
                                    i13 = 0;
                                }
                            }
                        }
                    }
                }
            }
            k10 += nk00 * (ne01 - ir1);
            while (k10 >= nk0) {
                k10 -= nk0;
                if (++i11 == ne1) {
                    i11 = 0;
                    if (++i12 == ne2) {
                        i12 = 0;
                        if (++i13 == ne3) {
                            i13 = 0;
                        }
                    }
                }
            }
        }
    }
}

static void ggml_compute_forward_dup_from_q(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const ggml_type type = src0->type;
    ggml_to_float_t const dequantize_row_q = ggml_get_type_traits(type)->to_float;

    size_t qk = ggml_blck_size(type);
    const int64_t nr = ggml_nelements(src1) / qk;

    // destination must be contiguous in the first dimension
    GGML_ASSERT(nb10 == ggml_type_size(dst->type));
    // must either have first dimension large enough to hold a row, or fully contiguous
    GGML_ASSERT((ne10 % qk) == 0 || ggml_is_contiguous(dst));

    const int ith = params->ith;
    const int nth = params->nth;

    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {

        uint32_t i = ir * qk;

        const int64_t i03 = i/(ne00 * ne01 * ne02);
        const int64_t i02 = (i - i03*ne00*ne01*ne02 )/ (ne00*ne01);
        const int64_t i01 = (i - i03*ne00*ne01*ne02  -  i02*ne01*ne00) / ne00;
        const int64_t i00 = i - i03*ne00*ne01*ne02 - i02*ne01*ne00 - i01*ne00;
        const int64_t x_offset = (i00/qk)*nb00 + i01*nb01 + i02*nb02 + i03 * nb03;

        const int64_t i13 = i/(ne10 * ne11 * ne12);
        const int64_t i12 = (i - i13*ne10*ne11*ne12) / (ne10*ne11);
        const int64_t i11 = (i - i13*ne10*ne11*ne12 - i12*ne10*ne11) / ne10;
        const int64_t i10 = i - i13*ne10*ne11*ne12 - i12*ne10*ne11 - i11*ne10;
        const int64_t dst_offset = i10*nb10 + i11*nb11 + i12*nb12 + i13*nb13;

        dequantize_row_q(
                (const void *) ((char *) src0->data + x_offset),
                     (float *) ((char *)  dst->data + dst_offset), qk);
    }
}

void ggml_compute_forward_dup(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (src0->type == dst->type) {
        ggml_compute_forward_dup_bytes(params, dst);
        return;
    }

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                /**/ if (dst->type == GGML_TYPE_F16)  ggml_compute_forward_dup_flt<ggml_fp16_t, ggml_fp16_t>(params, dst);
                else if (dst->type == GGML_TYPE_BF16) ggml_compute_forward_dup_flt<ggml_fp16_t, ggml_bf16_t>(params, dst);
                else if (dst->type == GGML_TYPE_F32)  ggml_compute_forward_dup_flt<ggml_fp16_t, float      >(params, dst);
                else ggml_compute_forward_dup_to_q<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                /**/ if (dst->type == GGML_TYPE_F16)  ggml_compute_forward_dup_flt<ggml_bf16_t, ggml_fp16_t>(params, dst);
                else if (dst->type == GGML_TYPE_BF16) ggml_compute_forward_dup_flt<ggml_bf16_t, ggml_bf16_t>(params, dst);
                else if (dst->type == GGML_TYPE_F32)  ggml_compute_forward_dup_flt<ggml_bf16_t, float      >(params, dst);
                else ggml_compute_forward_dup_to_q<ggml_bf16_t>(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                /**/ if (dst->type == GGML_TYPE_F16)  ggml_compute_forward_dup_flt<float, ggml_fp16_t>(params, dst);
                else if (dst->type == GGML_TYPE_BF16) ggml_compute_forward_dup_flt<float, ggml_bf16_t>(params, dst);
                else if (dst->type == GGML_TYPE_F32)  ggml_compute_forward_dup_flt<float, float      >(params, dst);
                else if (dst->type == GGML_TYPE_I32)  ggml_compute_forward_dup_flt<float, int32_t    >(params, dst);
                else ggml_compute_forward_dup_to_q<float>(params, dst);
            } break;
        case GGML_TYPE_I32:
            {
                if (dst->type == GGML_TYPE_F32) ggml_compute_forward_dup_flt<int32_t, float>(params, dst);
                else GGML_ABORT("not implemented");
            } break;
        default:
            {
                if (ggml_is_quantized(src0->type) && dst->type == GGML_TYPE_F32) {
                    ggml_compute_forward_dup_from_q(params, dst);
                    break;
                }
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_add

static void ggml_compute_forward_add_q_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, src1) && ggml_are_same_shape(src0, dst));

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const ggml_type type = src0->type;
    const ggml_type dtype = dst->type;
    ggml_to_float_t const dequantize_row_q = ggml_get_type_traits(type)->to_float;
    ggml_from_float_t const quantize_row_q = ggml_get_type_traits_cpu(dtype)->from_float;

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == ggml_type_size(type));
    GGML_ASSERT(nb10 == sizeof(float));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    GGML_ASSERT(ggml_is_quantized(src0->type));
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    float * wdata = (float *) params->wdata + (ne00 + CACHE_LINE_SIZE_F32) * ith;

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 indices
        const int i03 = ir/(ne02*ne01);
        const int i02 = (ir - i03*ne02*ne01)/ne01;
        const int i01 = (ir - i03*ne02*ne01 - i02*ne01);

        // src1 and dst are same shape as src0 => same indices
        const int i13 = i03;
        const int i12 = i02;
        const int i11 = i01;

        const int i3 = i03;
        const int i2 = i02;
        const int i1 = i01;

        void  * src0_row = (void *) ((char *) src0->data + (i01*nb01 + i02*nb02 + i03*nb03));
        float * src1_row = (float *)((char *) src1->data + (i11*nb11 + i12*nb12 + i13*nb13));
        void  * dst_row  = (void *) ((char *)  dst->data + ( i1*nb1  +  i2*nb2  +  i3*nb3));

        assert(ne00 % 32 == 0);

        // unquantize row from src0 to temp buffer
        dequantize_row_q(src0_row, wdata, ne00);
        // add src1
        ggml_vec_acc_f32(ne00, wdata, src1_row);
        // quantize row to dst
        if (quantize_row_q != NULL) {
            quantize_row_q(wdata, dst_row, ne00);
        } else {
            memcpy(dst_row, wdata, ne0*nb0);
        }
    }
}

void ggml_compute_forward_add(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_add_non_quantized(params, dst);
            } break;
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
            {
                ggml_compute_forward_add_q_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_add_id

static void ggml_compute_forward_add_id_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(src2->type == GGML_TYPE_I32);

    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_TERNARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(float));
    GGML_ASSERT(nb10 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        // src1 indices
        const int i11 = *(int32_t *) ((char *) src2->data + i1*nb20 + i2*nb21);

        GGML_ASSERT(i11 == -1 || (i11 >= 0 && i11 < ne11));

        float       * dst_row  = (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 );
        const float * src0_row = (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);

        if (i11 == -1) {
            memcpy(dst_row, src0_row, ne0*sizeof(float));
            continue;
        }

        ggml_vec_add_f32(ne0, dst_row, src0_row, (float *) ((char *) src1->data + i11*nb11));
    }
}

void ggml_compute_forward_add_id(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_add_id_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("unsupported type for ggml_compute_forward_add_id: %s", ggml_type_name(src0->type));
            }
    }
}

// ggml_compute_forward_add1

static void ggml_compute_forward_add1_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(float));
    GGML_ASSERT(nb00 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

#ifdef GGML_USE_ACCELERATE
        GGML_UNUSED(ggml_vec_add1_f32);

        vDSP_vadd(
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01), 1,
                (float *) ((char *) src1->data), 0,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 ), 1,
                ne0);
#else
        ggml_vec_add1_f32(ne0,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 ),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01),
               *(float *) src1->data);
#endif
    }
}

static void ggml_compute_forward_add1_f16_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    // scalar to add
    const float v = *(float *) src1->data;

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F16);

    GGML_ASSERT( nb0 == sizeof(ggml_fp16_t));
    GGML_ASSERT(nb00 == sizeof(ggml_fp16_t));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        ggml_fp16_t * dst_ptr  = (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 );
        ggml_fp16_t * src0_ptr = (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);
        for (int i = 0; i < ne0; i++) {
            dst_ptr[i] = GGML_CPU_FP32_TO_FP16(GGML_CPU_FP16_TO_FP32(src0_ptr[i]) + v);
        }
    }
}

static void ggml_compute_forward_add1_f16_f16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    // scalar to add
    const float v = GGML_CPU_FP16_TO_FP32(*(ggml_fp16_t *) src1->data);

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F16);
    GGML_ASSERT(dst->type  == GGML_TYPE_F16);

    GGML_ASSERT( nb0 == sizeof(ggml_fp16_t));
    GGML_ASSERT(nb00 == sizeof(ggml_fp16_t));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        ggml_fp16_t * dst_ptr  = (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 );
        ggml_fp16_t * src0_ptr = (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);
        for (int i = 0; i < ne0; i++) {
            dst_ptr[i] = GGML_CPU_FP32_TO_FP16(GGML_CPU_FP16_TO_FP32(src0_ptr[i]) + v);
        }
    }
}

static void ggml_compute_forward_add1_q_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    // scalar to add
    const float v = *(float *) src1->data;

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    const ggml_type type = src0->type;
    ggml_to_float_t const dequantize_row_q = ggml_get_type_traits(type)->to_float;
    ggml_from_float_t const quantize_row_q = ggml_get_type_traits_cpu(type)->from_float;

    // we don't support permuted src0
    GGML_ASSERT(nb00 == ggml_type_size(type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    GGML_ASSERT(ggml_is_quantized(src0->type));
    GGML_ASSERT(dst->type == src0->type);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    float * wdata = (float *) params->wdata + (ne0 + CACHE_LINE_SIZE_F32) * ith;

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        void  * src0_row = (void *) ((char *) src0->data + (i1*nb01 + i2*nb02 + i3*nb03));
        void  * dst_row  = (void *) ((char *)  dst->data + (i1*nb1  + i2*nb2  + i3*nb0 ));

        assert(ne0 % 32 == 0);

        // unquantize row from src0 to temp buffer
        dequantize_row_q(src0_row, wdata, ne0);
        // add src1
        ggml_vec_acc1_f32(ne0, wdata, v);
        // quantize row to dst
        quantize_row_q(wdata, dst_row, ne0);
    }
}

static void ggml_compute_forward_add1_bf16_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    // scalar to add
    const float v = *(float *) src1->data;

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_BF16);

    GGML_ASSERT( nb0 == sizeof(ggml_bf16_t));
    GGML_ASSERT(nb00 == sizeof(ggml_bf16_t));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        ggml_bf16_t * dst_ptr  = (ggml_bf16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 );
        ggml_bf16_t * src0_ptr = (ggml_bf16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);
        for (int i = 0; i < ne0; i++) {
            dst_ptr[i] = GGML_FP32_TO_BF16(GGML_BF16_TO_FP32(src0_ptr[i]) + v);
        }
    }
}

static void ggml_compute_forward_add1_bf16_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    // scalar to add
    const float v = GGML_BF16_TO_FP32(*(ggml_bf16_t *) src1->data);

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type  == GGML_TYPE_BF16);

    GGML_ASSERT( nb0 == sizeof(ggml_bf16_t));
    GGML_ASSERT(nb00 == sizeof(ggml_bf16_t));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        ggml_bf16_t * dst_ptr  = (ggml_bf16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 );
        ggml_bf16_t * src0_ptr = (ggml_bf16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);
        for (int i = 0; i < ne0; i++) {
            dst_ptr[i] = GGML_FP32_TO_BF16(GGML_BF16_TO_FP32(src0_ptr[i]) + v);
        }
    }
}

void ggml_compute_forward_add1(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_add1_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                if (src1->type == GGML_TYPE_F16) {
                    ggml_compute_forward_add1_f16_f16(params, dst);
                }
                else if (src1->type == GGML_TYPE_F32) {
                    ggml_compute_forward_add1_f16_f32(params, dst);
                }
                else {
                    GGML_ABORT("fatal error");
                }
            } break;
        case GGML_TYPE_BF16:
            {
                if (src1->type == GGML_TYPE_BF16) {
                    ggml_compute_forward_add1_bf16_bf16(params, dst);
                }
                else if (src1->type == GGML_TYPE_F32) {
                    ggml_compute_forward_add1_bf16_f32(params, dst);
                }
                else {
                    GGML_ABORT("fatal error");
                }
            } break;
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
            {
                ggml_compute_forward_add1_q_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_acc

static void ggml_compute_forward_acc_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(src0));

    // view src0 and dst with these strides and data offset inbytes during acc
    // nb0 is implicitly element_size because src0 and dst are contiguous
    size_t nb1     = ((int32_t *) dst->op_params)[0];
    size_t nb2     = ((int32_t *) dst->op_params)[1];
    size_t nb3     = ((int32_t *) dst->op_params)[2];
    size_t offset  = ((int32_t *) dst->op_params)[3];
    bool   inplace = (bool) ((int32_t *) dst->op_params)[4];

    if (!inplace) {
        if (params->ith == 0) {
            // memcpy needs to be synchronized across threads to avoid race conditions.
            // => do it in INIT phase
            memcpy(
                ((char *)  dst->data),
                ((char *) src0->data),
                ggml_nbytes(dst));
        }
        ggml_barrier(params->threadpool);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr = ggml_nrows(src1);
    const int nc = src1->ne[0];

    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne)
    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb)

    // src0 and dst as viewed during acc
    const size_t nb0 = ggml_element_size(src0);

    const size_t nb00 = nb0;
    const size_t nb01 = nb1;
    const size_t nb02 = nb2;
    const size_t nb03 = nb3;

    GGML_ASSERT(offset + (ne10 == 0 ? 0 : ne10-1)*nb0  + (ne11 == 0 ? 0 : ne11-1)*nb1  + (ne12 == 0 ? 0 : ne12-1)*nb2  + (ne13 == 0 ? 0 : ne13-1)*nb3  < ggml_nbytes(dst));
    GGML_ASSERT(offset + (ne10 == 0 ? 0 : ne10-1)*nb00 + (ne11 == 0 ? 0 : ne11-1)*nb01 + (ne12 == 0 ? 0 : ne12-1)*nb02 + (ne13 == 0 ? 0 : ne13-1)*nb03 < ggml_nbytes(src0));

    GGML_ASSERT(nb10 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are viewed with shape of src1 and offset
        // => same indices
        const int i3 = ir/(ne12*ne11);
        const int i2 = (ir - i3*ne12*ne11)/ne11;
        const int i1 = (ir - i3*ne12*ne11 - i2*ne11);

#ifdef GGML_USE_ACCELERATE
        vDSP_vadd(
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01 + offset), 1,
                (float *) ((char *) src1->data + i3*nb13 + i2*nb12 + i1*nb11), 1,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1  + offset), 1, nc);
#else
        ggml_vec_add_f32(nc,
                (float *) ((char *)  dst->data + i3*nb3  + i2*nb2  + i1*nb1  + offset),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01 + offset),
                (float *) ((char *) src1->data + i3*nb13 + i2*nb12 + i1*nb11));
#endif
    }
}

void ggml_compute_forward_acc(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_acc_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_sum

static void ggml_compute_forward_sum_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(ggml_is_scalar(dst));
    assert(src0->nb[0] == sizeof(float));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)

    ggml_float sum     = 0;
    ggml_float row_sum = 0;

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = 0; i01 < ne01; i01++) {
                ggml_vec_sum_f32_ggf(ne00,
                        &row_sum,
                        (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03));
                sum += row_sum;
            }
        }
    }
    ((float *) dst->data)[0] = sum;
}

static void ggml_compute_forward_sum_f16(
    const ggml_compute_params * params,
          ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(ggml_is_scalar(dst));

    assert(src0->nb[0] == sizeof(ggml_fp16_t));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)

    float sum = 0;
    float row_sum = 0;

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = 0; i01 < ne01; i01++) {
                ggml_vec_sum_f16_ggf(ne00,
                    &row_sum,
                    (ggml_fp16_t *) ((char *) src0->data + i01 * nb01 + i02 * nb02 + i03 * nb03));
                sum += row_sum;
            }
        }
    }
    ((ggml_fp16_t *) dst->data)[0] = GGML_CPU_FP32_TO_FP16(sum);
}

static void ggml_compute_forward_sum_bf16(
    const ggml_compute_params * params,
          ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(ggml_is_scalar(dst));

    assert(src0->nb[0] == sizeof(ggml_bf16_t));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)

    float sum = 0;
    float row_sum = 0;

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = 0; i01 < ne01; i01++) {
                ggml_vec_sum_bf16_ggf(ne00,
                    &row_sum,
                    (ggml_bf16_t *) ((char *) src0->data + i01 * nb01 + i02 * nb02 + i03 * nb03));
                sum += row_sum;
            }
        }
    }
    ((ggml_bf16_t *) dst->data)[0] = GGML_FP32_TO_BF16(sum);
}

void ggml_compute_forward_sum(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_sum_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_sum_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_sum_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_cumsum

#if defined(__AVX512F__)
static inline void ggml_cumsum_f32_avx512(const int64_t n, float * dst, const float * src) {
    const __m512i idx1 = _mm512_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14);
    const __m512i idx2 = _mm512_setr_epi32(0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13);
    const __m512i idx4 = _mm512_setr_epi32(0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
    const __m512i idx8 = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7);
    __m512 carry = _mm512_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 v = _mm512_loadu_ps(src + i);
        v = _mm512_mask_add_ps(v, 0xfffe, v, _mm512_permutexvar_ps(idx1, v));
        v = _mm512_mask_add_ps(v, 0xfffc, v, _mm512_permutexvar_ps(idx2, v));
        v = _mm512_mask_add_ps(v, 0xfff0, v, _mm512_permutexvar_ps(idx4, v));
        v = _mm512_mask_add_ps(v, 0xff00, v, _mm512_permutexvar_ps(idx8, v));
        v = _mm512_add_ps(v, carry);
        _mm512_storeu_ps(dst + i, v);
        carry = _mm512_permutexvar_ps(_mm512_set1_epi32(15), v);
    }
    float sum = _mm_cvtss_f32(_mm512_castps512_ps128(carry));
    for (; i < n; ++i) {
        sum += src[i];
        dst[i] = sum;
    }
}
#endif

static void ggml_compute_forward_cumsum_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(dst->nb[0] == sizeof(float));

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne1 == ne01);
    GGML_ASSERT(ne2 == ne02);
    GGML_ASSERT(ne3 == ne03);

    const auto [ir0, ir1] = get_thread_range(params, src0);

#if defined(__AVX512F__)
    static std::atomic<int> cached{-1};
    const bool avx512 = ne00 >= 32 && !params->use_ref && ggml_opt_enabled(cached, "GGML_CPU_CUMSUM_AVX512");
#endif
    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*ne01);
        const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
        const int64_t i01 = (ir - i03*ne02*ne01 - i02*ne01);

        float * src_row = (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
        float * dst_row = (float *) ((char *) dst->data  + i01*nb1  + i02*nb2  + i03*nb3);

#if defined(__AVX512F__)
        if (avx512) {
            ggml_cumsum_f32_avx512(ne00, dst_row, src_row);
        } else
#endif
        {
            ggml_vec_cumsum_f32(ne00, dst_row, src_row);
        }
    }
}

void ggml_compute_forward_cumsum(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_cumsum_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_sum_rows

// CPU-SUMROWS-MT-AVX512-1: multi-threaded + AVX-512 row sum (default ON; GGML_CPU_SUM_ROWS_MT=0 restores legacy scalar ith==0 path).
static const char ggml_cpu_sum_rows_mt_marker[] __attribute__((used)) =
    "GGML_CPU_SUM_ROWS_MT_AVX512_V1";

static inline bool ggml_cpu_sum_rows_mt_enabled(void) {
    const char * env = getenv("GGML_CPU_SUM_ROWS_MT");
    return env == nullptr || atoi(env) != 0;
}

#if defined(__AVX512F__)
static inline float ggml_sum_row_f32_avx512(const int64_t n, const float * x) {
    __m512 acc0 = _mm512_setzero_ps();
    int64_t i = 0;

    if (n >= 64) {
        __m512 acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps();
        __m512 acc3 = _mm512_setzero_ps();
        for (; i + 64 <= n; i += 64) {
            acc0 = _mm512_add_ps(acc0, _mm512_loadu_ps(x + i +  0));
            acc1 = _mm512_add_ps(acc1, _mm512_loadu_ps(x + i + 16));
            acc2 = _mm512_add_ps(acc2, _mm512_loadu_ps(x + i + 32));
            acc3 = _mm512_add_ps(acc3, _mm512_loadu_ps(x + i + 48));
        }
        acc0 = _mm512_add_ps(acc0, acc1);
        acc2 = _mm512_add_ps(acc2, acc3);
        acc0 = _mm512_add_ps(acc0, acc2);
    }

    for (; i + 16 <= n; i += 16) {
        acc0 = _mm512_add_ps(acc0, _mm512_loadu_ps(x + i));
    }

    if (i < n) {
        const __mmask16 tail_mask = (__mmask16) ((1u << (unsigned) (n - i)) - 1u);
        acc0 = _mm512_add_ps(acc0, _mm512_maskz_loadu_ps(tail_mask, x + i));
    }

    return _mm512_reduce_add_ps(acc0);
}

// Horizontally reduce 16 rows of 4 floats stored across 4 ZMMs:
//   r0 = [row0(4f), row1(4f), row2(4f), row3(4f)], ..., r3 = [row12(4f) .. row15(4f)]
// Returns 1 ZMM = [sum(row0), sum(row1), ..., sum(row15)].
static inline __m512 ggml_sum_16rows_4col_avx512(
        const __m512 r0, const __m512 r1, const __m512 r2, const __m512 r3) {
    const __m512 s01 = _mm512_add_ps(
        _mm512_shuffle_ps(r0, r1, _MM_SHUFFLE(2, 0, 2, 0)),
        _mm512_shuffle_ps(r0, r1, _MM_SHUFFLE(3, 1, 3, 1)));
    const __m512 s23 = _mm512_add_ps(
        _mm512_shuffle_ps(r2, r3, _MM_SHUFFLE(2, 0, 2, 0)),
        _mm512_shuffle_ps(r2, r3, _MM_SHUFFLE(3, 1, 3, 1)));
    const __m512 v = _mm512_add_ps(
        _mm512_shuffle_ps(s01, s23, _MM_SHUFFLE(2, 0, 2, 0)),
        _mm512_shuffle_ps(s01, s23, _MM_SHUFFLE(3, 1, 3, 1)));
    const __m512i idx = _mm512_setr_epi32(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    return _mm512_permutexvar_ps(idx, v);
}

// Horizontally reduce 16 rows of 8 floats stored across 8 ZMMs (2 rows per ZMM).
static inline __m512 ggml_sum_16rows_8col_avx512(
        const __m512 a0, const __m512 a1, const __m512 a2, const __m512 a3,
        const __m512 a4, const __m512 a5, const __m512 a6, const __m512 a7) {
    const __m512 r0 = _mm512_add_ps(
        _mm512_shuffle_f32x4(a0, a1, _MM_SHUFFLE(2, 0, 2, 0)),
        _mm512_shuffle_f32x4(a0, a1, _MM_SHUFFLE(3, 1, 3, 1)));
    const __m512 r1 = _mm512_add_ps(
        _mm512_shuffle_f32x4(a2, a3, _MM_SHUFFLE(2, 0, 2, 0)),
        _mm512_shuffle_f32x4(a2, a3, _MM_SHUFFLE(3, 1, 3, 1)));
    const __m512 r2 = _mm512_add_ps(
        _mm512_shuffle_f32x4(a4, a5, _MM_SHUFFLE(2, 0, 2, 0)),
        _mm512_shuffle_f32x4(a4, a5, _MM_SHUFFLE(3, 1, 3, 1)));
    const __m512 r3 = _mm512_add_ps(
        _mm512_shuffle_f32x4(a6, a7, _MM_SHUFFLE(2, 0, 2, 0)),
        _mm512_shuffle_f32x4(a6, a7, _MM_SHUFFLE(3, 1, 3, 1)));
    return ggml_sum_16rows_4col_avx512(r0, r1, r2, r3);
}

// Horizontally reduce 16 rows of up to 16 floats stored across 16 ZMMs (1 row per ZMM).
static inline __m512 ggml_sum_16rows_16col_avx512(const __m512 z[16]) {
    const __m512 a0 = _mm512_add_ps(_mm512_shuffle_f32x4(z[ 0], z[ 1], 0x44), _mm512_shuffle_f32x4(z[ 0], z[ 1], 0xEE));
    const __m512 a1 = _mm512_add_ps(_mm512_shuffle_f32x4(z[ 2], z[ 3], 0x44), _mm512_shuffle_f32x4(z[ 2], z[ 3], 0xEE));
    const __m512 a2 = _mm512_add_ps(_mm512_shuffle_f32x4(z[ 4], z[ 5], 0x44), _mm512_shuffle_f32x4(z[ 4], z[ 5], 0xEE));
    const __m512 a3 = _mm512_add_ps(_mm512_shuffle_f32x4(z[ 6], z[ 7], 0x44), _mm512_shuffle_f32x4(z[ 6], z[ 7], 0xEE));
    const __m512 a4 = _mm512_add_ps(_mm512_shuffle_f32x4(z[ 8], z[ 9], 0x44), _mm512_shuffle_f32x4(z[ 8], z[ 9], 0xEE));
    const __m512 a5 = _mm512_add_ps(_mm512_shuffle_f32x4(z[10], z[11], 0x44), _mm512_shuffle_f32x4(z[10], z[11], 0xEE));
    const __m512 a6 = _mm512_add_ps(_mm512_shuffle_f32x4(z[12], z[13], 0x44), _mm512_shuffle_f32x4(z[12], z[13], 0xEE));
    const __m512 a7 = _mm512_add_ps(_mm512_shuffle_f32x4(z[14], z[15], 0x44), _mm512_shuffle_f32x4(z[14], z[15], 0xEE));
    return ggml_sum_16rows_8col_avx512(a0, a1, a2, a3, a4, a5, a6, a7);
}

static inline void ggml_sum_rows_short_contig_avx512(
        const int64_t ncols, const int64_t nrows, const float * src, float * dst) {
    int64_t ir = 0;

    if (ncols == 1) {
        for (; ir + 16 <= nrows; ir += 16) {
            _mm512_storeu_ps(dst + ir, _mm512_loadu_ps(src + ir));
        }
        for (; ir < nrows; ++ir) {
            dst[ir] = src[ir];
        }
        return;
    }

    if (ncols == 2) {
        const __m512i even_idx = _mm512_setr_epi32(
            0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        const __m512i odd_idx  = _mm512_setr_epi32(
            1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
        for (; ir + 16 <= nrows; ir += 16) {
            const float * p = src + ir * 2;
            const __m512 z0 = _mm512_loadu_ps(p);
            const __m512 z1 = _mm512_loadu_ps(p + 16);
            const __m512 ev = _mm512_permutex2var_ps(z0, even_idx, z1);
            const __m512 od = _mm512_permutex2var_ps(z0, odd_idx,  z1);
            _mm512_storeu_ps(dst + ir, _mm512_add_ps(ev, od));
        }
    } else if (ncols == 4) {
        for (; ir + 16 <= nrows; ir += 16) {
            const float * p = src + ir * 4;
            const __m512 r0 = _mm512_loadu_ps(p +  0);
            const __m512 r1 = _mm512_loadu_ps(p + 16);
            const __m512 r2 = _mm512_loadu_ps(p + 32);
            const __m512 r3 = _mm512_loadu_ps(p + 48);
            _mm512_storeu_ps(dst + ir, ggml_sum_16rows_4col_avx512(r0, r1, r2, r3));
        }
    } else if (ncols == 8) {
        for (; ir + 16 <= nrows; ir += 16) {
            const float * p = src + ir * 8;
            const __m512 a0 = _mm512_loadu_ps(p +   0);
            const __m512 a1 = _mm512_loadu_ps(p +  16);
            const __m512 a2 = _mm512_loadu_ps(p +  32);
            const __m512 a3 = _mm512_loadu_ps(p +  48);
            const __m512 a4 = _mm512_loadu_ps(p +  64);
            const __m512 a5 = _mm512_loadu_ps(p +  80);
            const __m512 a6 = _mm512_loadu_ps(p +  96);
            const __m512 a7 = _mm512_loadu_ps(p + 112);
            _mm512_storeu_ps(dst + ir, ggml_sum_16rows_8col_avx512(a0, a1, a2, a3, a4, a5, a6, a7));
        }
    } else if (ncols == 16) {
        for (; ir + 16 <= nrows; ir += 16) {
            const float * p = src + ir * 16;
            __m512 z[16];
            for (int k = 0; k < 16; ++k) {
                z[k] = _mm512_loadu_ps(p + k * 16);
            }
            _mm512_storeu_ps(dst + ir, ggml_sum_16rows_16col_avx512(z));
        }
    } else if (ncols > 0 && ncols < 16) {
        const __mmask16 mask = (__mmask16) ((1u << (unsigned) ncols) - 1u);
        for (; ir + 16 <= nrows; ir += 16) {
            const float * p = src + ir * ncols;
            __m512 z[16];
            for (int k = 0; k < 16; ++k) {
                z[k] = _mm512_maskz_loadu_ps(mask, p + k * ncols);
            }
            _mm512_storeu_ps(dst + ir, ggml_sum_16rows_16col_avx512(z));
        }
    }

    for (; ir < nrows; ++ir) {
        dst[ir] = ggml_sum_row_f32_avx512(ncols, src + ir * ncols);
    }
}
#elif defined(__AVX2__)
static inline float ggml_sum_row_f32_avx2(const int64_t n, const float * x) {
    __m256 acc0 = _mm256_setzero_ps();
    int64_t i = 0;
    if (n >= 32) {
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        for (; i + 32 <= n; i += 32) {
            acc0 = _mm256_add_ps(acc0, _mm256_loadu_ps(x + i +  0));
            acc1 = _mm256_add_ps(acc1, _mm256_loadu_ps(x + i +  8));
            acc2 = _mm256_add_ps(acc2, _mm256_loadu_ps(x + i + 16));
            acc3 = _mm256_add_ps(acc3, _mm256_loadu_ps(x + i + 24));
        }
        acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    }
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_add_ps(acc0, _mm256_loadu_ps(x + i));
    }
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    float sum = _mm_cvtss_f32(s1);
    for (; i < n; ++i) {
        sum += x[i];
    }
    return sum;
}
#endif

static inline float ggml_sum_row_f32_fast(const int64_t n, const float * x) {
    if (n <= 0) {
        return 0.0f;
    }
#if defined(__AVX512F__)
    return ggml_sum_row_f32_avx512(n, x);
#elif defined(__AVX2__)
    return ggml_sum_row_f32_avx2(n, x);
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += x[i + 0];
        s1 += x[i + 1];
        s2 += x[i + 2];
        s3 += x[i + 3];
    }
    float sum = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) {
        sum += x[i];
    }
    return sum;
#endif
}

static void ggml_compute_forward_sum_rows_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(dst->nb[0] == sizeof(float));

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(ne0 == 1);
    GGML_ASSERT(ne1 == ne01);
    GGML_ASSERT(ne2 == ne02);
    GGML_ASSERT(ne3 == ne03);

    if (params->use_ref || !ggml_cpu_sum_rows_mt_enabled()) {
        if (params->ith != 0) {
            return;
        }
        for (int64_t i3 = 0; i3 < ne03; i3++) {
            for (int64_t i2 = 0; i2 < ne02; i2++) {
                for (int64_t i1 = 0; i1 < ne01; i1++) {
                    float * src_row = (float *) ((char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03);
                    float * dst_row = (float *) ((char *) dst->data  + i1*nb1  + i2*nb2  + i3*nb3);
                    float row_sum = 0;
                    ggml_vec_sum_f32(ne00, &row_sum, src_row);
                    dst_row[0] = row_sum;
                }
            }
        }
        return;
    }

    const int64_t nr = ne01 * ne02 * ne03;
    if (nr == 0) {
        return;
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t dr  = (nr + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    if (ir0 >= ir1) {
        return;
    }

    const bool contiguous =
        nb01 == (size_t) ne00 * sizeof(float) &&
        nb02 == (size_t) ne01 * nb01 &&
        nb03 == (size_t) ne02 * nb02 &&
        nb1  == sizeof(float) &&
        nb2  == (size_t) ne1 * nb1 &&
        nb3  == (size_t) ne2 * nb2;

    if (contiguous) {
        const float * src_base = (const float *) src0->data + ir0 * ne00;
        float       * dst_base = (float *) dst->data + ir0;
        const int64_t n_rows_th = ir1 - ir0;
#if defined(__AVX512F__)
        if (ne00 <= 16) {
            ggml_sum_rows_short_contig_avx512(ne00, n_rows_th, src_base, dst_base);
            return;
        }
#endif
        for (int64_t ir = 0; ir < n_rows_th; ++ir) {
            dst_base[ir] = ggml_sum_row_f32_fast(ne00, src_base + ir * ne00);
        }
        return;
    }

    int64_t i1 = ir0 % ne01;
    int64_t t  = ir0 / ne01;
    int64_t i2 = t % ne02;
    int64_t i3 = t / ne02;

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const float * src_row = (const float *) ((const char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03);
        float       * dst_row = (float *)       ((char *)       dst->data  + i1*nb1  + i2*nb2  + i3*nb3);
        dst_row[0] = ggml_sum_row_f32_fast(ne00, src_row);

        if (++i1 == ne01) {
            i1 = 0;
            if (++i2 == ne02) {
                i2 = 0;
                ++i3;
            }
        }
    }
}

void ggml_compute_forward_sum_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_sum_rows_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// [OPT-24 CSA2-SOFTPOOL] GGML_CPU_CSA2_SOFTPOOL=1 (default OFF): DS41F CSA2 compressor softmax-pool
//   CONT(perm(score)) -> SOFT_MAX -> MUL(values, .) -> SUM_ROWS -> PERMUTE -> CONT  in one pass that reads the
//   native [C, ratio, nb] layout 16 channels at a time.  Bit-exact w.r.t. the unfused chain: same per-lane max,
//   ggml_v_expf on the 16-aligned prefix of each row / scalar expf on the tail (ggml_vec_soft_max_f32), the same
//   _mm512_reduce_add_ps tree + double accumulation, (float)(1.0/sum) scale, and SUM_ROWS's own reduction helpers
//   chosen per row exactly as the MT/short-tree/legacy paths would for `sum_nth` threads.
extern "C" int ggml_cpu_csa2_softpool_enabled(void) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_CSA2_SOFTPOOL");
        v = (e != nullptr && atoi(e) == 1) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v;
#else
    return 0;
#endif
}

#if defined(__AVX512F__) && defined(__AVX512DQ__)
static inline __m512 ggml_csa2_load16(const char * p, size_t stride, __mmask16 m, __m512i vidx) {
    if (stride == sizeof(float)) {
        return _mm512_maskz_loadu_ps(m, p);
    }
    return _mm512_mask_i32gather_ps(_mm512_setzero_ps(), m, vidx, p, 1);
}
#endif

void ggml_compute_forward_csa2_softpool(
        const ggml_compute_params * params,
        const ggml_tensor * sv,
        const ggml_tensor * kvv,
        ggml_tensor * dst,
        int sum_nth,
        int stage) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    const int64_t R  = sv->ne[0];
    const int64_t C  = sv->ne[1];
    const int64_t NB = sv->ne[2];
    GGML_ASSERT(R >= 2 && R <= GGML_CSA2_SOFTPOOL_MAX_RATIO);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nch   = (C + 15) / 16;
    const int64_t ntask = nch * NB;
    const int64_t t0 = (ntask * ith) / nth;
    const int64_t t1 = (ntask * (ith + 1)) / nth;

    const bool    mt = ggml_cpu_sum_rows_mt_enabled();
    const int64_t nr = C * NB;
    const int64_t dr = (nr + sum_nth - 1) / sum_nth;
    const int64_t rv = (R / 16) * 16;

    const size_t s_nb0 = sv->nb[0],  s_nb1 = sv->nb[1],  s_nb2 = sv->nb[2];
    const size_t k_nb0 = kvv->nb[0], k_nb1 = kvv->nb[1], k_nb2 = kvv->nb[2];
    const __m512i lane = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m512i s_idx = _mm512_mullo_epi32(lane, _mm512_set1_epi32((int) s_nb1));
    const __m512i k_idx = _mm512_mullo_epi32(lane, _mm512_set1_epi32((int) k_nb1));

    float * stage_buf = (float *) params->wdata;

    alignas(64) float E[GGML_CSA2_SOFTPOOL_MAX_RATIO * 16];
    alignas(64) float T[GGML_CSA2_SOFTPOOL_MAX_RATIO * 16];
    alignas(64) float tmp[16];
    alignas(64) float tree[16];

    for (int64_t task = t0; task < t1; ++task) {
        const int64_t b  = task / nch;
        const int64_t c0 = (task % nch) * 16;
        const int     nl = (int) MIN((int64_t) 16, C - c0);
        const __mmask16 m = (__mmask16) ((1u << nl) - 1u);

        const char * sb = (const char *) sv->data  + c0 * s_nb1 + b * s_nb2;
        const char * kb = (const char *) kvv->data + c0 * k_nb1 + b * k_nb2;

        // max over r (MAX(max, x) == _mm512_max_ps(max, x), incl. NaN/equal cases)
        __m512 vmax = _mm512_set1_ps(-INFINITY);
        for (int64_t r = 0; r < R; ++r) {
            const __m512 s = ggml_csa2_load16(sb + r * s_nb0, s_nb1, m, s_idx);
            _mm512_store_ps(E + r * 16, s);
            vmax = _mm512_max_ps(vmax, s);
        }

        // exp: vector ggml_v_expf for the 16-aligned prefix, scalar expf for the tail (ggml_vec_soft_max_f32)
        for (int64_t r = 0; r < rv; ++r) {
            _mm512_store_ps(E + r * 16, ggml_v_expf(_mm512_sub_ps(_mm512_load_ps(E + r * 16), vmax)));
        }
        for (int64_t r = rv; r < R; ++r) {
            _mm512_store_ps(tmp, _mm512_sub_ps(_mm512_load_ps(E + r * 16), vmax));
            for (int l = 0; l < 16; ++l) {
                tmp[l] = expf(tmp[l]);
            }
            _mm512_store_ps(E + r * 16, _mm512_load_ps(tmp));
        }

        // sum: per 16-block the _mm512_reduce_add_ps tree (hi+lo halves), accumulated in double
        __m512d slo = _mm512_setzero_pd();
        __m512d shi = _mm512_setzero_pd();
        for (int64_t r = 0; r < rv; r += 16) {
            const float * e = E + r * 16;
            __m512 s1[8];
            for (int i = 0; i < 8; ++i) {
                s1[i] = _mm512_add_ps(_mm512_load_ps(e + (i + 8) * 16), _mm512_load_ps(e + i * 16));
            }
            __m512 s2[4];
            for (int i = 0; i < 4; ++i) {
                s2[i] = _mm512_add_ps(s1[i + 4], s1[i]);
            }
            const __m512 s30 = _mm512_add_ps(s2[0], s2[2]);
            const __m512 s31 = _mm512_add_ps(s2[1], s2[3]);
            const __m512 s4  = _mm512_add_ps(s30, s31);
            slo = _mm512_add_pd(slo, _mm512_cvtps_pd(_mm512_castps512_ps256(s4)));
            shi = _mm512_add_pd(shi, _mm512_cvtps_pd(_mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s4), 1))));
        }
        for (int64_t r = rv; r < R; ++r) {
            const __m512 e = _mm512_load_ps(E + r * 16);
            slo = _mm512_add_pd(slo, _mm512_cvtps_pd(_mm512_castps512_ps256(e)));
            shi = _mm512_add_pd(shi, _mm512_cvtps_pd(_mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(e), 1))));
        }
        const __m512d one = _mm512_set1_pd(1.0);
        const __m256  ilo = _mm512_cvtpd_ps(_mm512_div_pd(one, slo));
        const __m256  ihi = _mm512_cvtpd_ps(_mm512_div_pd(one, shi));
        const __m512  vf  = _mm512_insertf32x8(_mm512_castps256_ps512(ilo), ihi, 1);

        // weights * values, transposed to T[l][r] (SUM_ROWS row layout)
        for (int64_t r = 0; r < R; ++r) {
            const __m512 w = _mm512_mul_ps(_mm512_load_ps(E + r * 16), vf);
            const __m512 v = ggml_csa2_load16(kb + r * k_nb0, k_nb1, m, k_idx);
            _mm512_store_ps(tmp, _mm512_mul_ps(v, w));
            for (int l = 0; l < 16; ++l) {
                T[l * R + r] = tmp[l];
            }
        }

        // SUM_ROWS emulation, per row exactly as ggml_compute_forward_sum_rows_f32 with sum_nth threads
        bool tree_done = false;
        for (int l = 0; l < nl; ++l) {
            const float * row = T + l * R;
            float res;
            if (!mt) {
                float rs = 0;
                ggml_vec_sum_f32((int) R, &rs, row);
                res = rs;
            } else {
                const int64_t ir   = (c0 + l) + C * b;
                const int64_t ir0  = (ir / dr) * dr;
                const int64_t nrt  = MIN(ir0 + dr, nr) - ir0;
                const bool    is_t = R <= 16 && (ir - ir0) < (nrt / 16) * 16;
                if (is_t) {
                    if (!tree_done) {
                        ggml_sum_rows_short_contig_avx512(R, 16, T, tree);
                        tree_done = true;
                    }
                    res = tree[l];
                } else {
                    res = ggml_sum_row_f32_avx512(R, row);
                }
            }
            if (stage) {
                stage_buf[b * C + c0 + l] = res;
            } else {
                *(float *) ((char *) dst->data + (c0 + l) * dst->nb[0] + b * dst->nb[2]) = res;
            }
        }
    }

    if (stage) {
        // dst overlaps an input of some other task: publish only after every task has read its inputs
        ggml_barrier(params->threadpool);
        const int64_t n  = C * NB;
        const int64_t e0 = (n * ith) / nth;
        const int64_t e1 = (n * (ith + 1)) / nth;
        if (e1 > e0) {
            memcpy((float *) dst->data + e0, stage_buf + e0, (size_t) (e1 - e0) * sizeof(float));
        }
    }
#else
    GGML_UNUSED(params); GGML_UNUSED(sv); GGML_UNUSED(kvv); GGML_UNUSED(dst); GGML_UNUSED(sum_nth); GGML_UNUSED(stage);
    GGML_ABORT("csa2_softpool requires AVX512F+DQ");
#endif
}

// ggml_compute_forward_mean

static void ggml_compute_forward_mean_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_TENSOR_UNARY_OP_LOCALS

    assert(ne0 == 1);
    assert(ne1 == ne01);
    assert(ne2 == ne02);
    assert(ne3 == ne03);

    GGML_UNUSED(ne0);
    GGML_UNUSED(ne1);
    GGML_UNUSED(ne2);
    GGML_UNUSED(ne3);

    // parallel over rows (i01), strided source reads (nb00) so transposed
    // views work; each row still accumulates ne00 sequentially in f32
    const int64_t dr = (ne01 + params->nth - 1) / params->nth;
    const int64_t ir0 = dr * params->ith;
    const int64_t ir1 = MIN(ir0 + dr, ne01);

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ir0; i01 < ir1; i01++) {
                const char * src = (const char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;
                float sum = 0.0f;
                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    sum += *(const float *) (src + i00*nb00);
                }
                *(float *) ((char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3) = sum / (float) ne00;
            }
        }
    }
}

void ggml_compute_forward_mean(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_mean_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// mean over ne1 (columns); strided nb01 reads so stream-blocked layouts work
static void ggml_compute_forward_mean_d1_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_TENSOR_UNARY_OP_LOCALS

    assert(ne1 == 1);
    assert(ne0 == ne00);
    assert(ne2 == ne02);
    assert(ne3 == ne03);

    GGML_UNUSED(ne1);

    const int64_t dn = (ne0 + params->nth - 1) / params->nth;
    const int64_t i0_start = dn * params->ith;
    const int64_t i0_end   = MIN(i0_start + dn, ne0);

#if defined(__AVX512F__)
    static const bool mean_d1_avx512 = []() {
        const char * s = getenv("GGML_CPU_MEAN_D1_AVX512");
        return s == nullptr || atoi(s) != 0;
    }();
    if (mean_d1_avx512 && nb00 == sizeof(float) && nb0 == sizeof(float) && ne01 > 0) {
        const __m512 vdiv = _mm512_set1_ps((float) ne01);
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                const char * src_plane = (const char *) src0->data + i02*nb02 + i03*nb03;
                float * dst_row = (float *) ((char *) dst->data + i02*nb2 + i03*nb3);
                int64_t i00 = i0_start;
                for (; i00 + 16 <= i0_end; i00 += 16) {
                    __m512 vsum = _mm512_setzero_ps();
                    const char * sp = src_plane + i00 * sizeof(float);
                    for (int64_t i01 = 0; i01 < ne01; i01++) {
                        vsum = _mm512_add_ps(vsum, _mm512_loadu_ps((const float *) (sp + i01*nb01)));
                    }
                    _mm512_storeu_ps(dst_row + i00, _mm512_div_ps(vsum, vdiv));
                }
                for (; i00 < i0_end; i00++) {
                    const char * sp = src_plane + i00 * sizeof(float);
                    float sum = 0.0f;
                    for (int64_t i01 = 0; i01 < ne01; i01++) {
                        sum += *(const float *) (sp + i01*nb01);
                    }
                    dst_row[i00] = sum / (float) ne01;
                }
            }
        }
        return;
    }
#endif

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i00 = i0_start; i00 < i0_end; i00++) {
                const char * src = (const char *) src0->data + i00*nb00 + i02*nb02 + i03*nb03;
                float sum = 0.0f;
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    sum += *(const float *) (src + i01*nb01);
                }
                *(float *) ((char *) dst->data + i00*nb0 + i02*nb2 + i03*nb3) = sum / (float) ne01;
            }
        }
    }
}

void ggml_compute_forward_mean_d1(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_mean_d1_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// top-k softmax weights: logits [n_expert, n_tokens] x indices [n_used, n_tokens]
// -> weights [1, n_used, n_tokens], renormalized over the selected entries with
// the sum clamped at 6.103515625e-5 (F16 min). Matches the decomposed
// soft_max -> get_rows -> sum_rows -> clamp -> div chain bit for bit:
// same max, same sequential exp/sum accumulation, same exact /.
static void ggml_compute_forward_moe_topk_norm_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * logits  = dst->src[0];
    const ggml_tensor * indices = dst->src[1];

    GGML_ASSERT(logits->type  == GGML_TYPE_F32);
    GGML_ASSERT(indices->type == GGML_TYPE_I32);
    GGML_ASSERT(logits->nb[0] == sizeof(float));
    GGML_ASSERT(indices->nb[0] == sizeof(int32_t));

    const int64_t n_expert = logits->ne[0];
    const int64_t n_used   = indices->ne[0];
    const int64_t n_tokens = logits->ne[1];

    GGML_ASSERT(dst->ne[0] == 1);
    GGML_ASSERT(dst->ne[1] == n_used);
    GGML_ASSERT(dst->ne[2] == n_tokens);

    const size_t nb1_logits  = logits->nb[1];
    const size_t nb1_indices = indices->nb[1];
    const size_t nb1_dst     = dst->nb[1];
    const size_t nb2_dst     = dst->nb[2];

    const int64_t dt = (n_tokens + params->nth - 1) / params->nth;
    const int64_t t0 = dt * params->ith;
    const int64_t t1 = MIN(t0 + dt, n_tokens);

    for (int64_t it = t0; it < t1; it++) {
        const float   * lp = (const float *) ((const char *) logits->data  + it*nb1_logits);
        const int32_t * ip = (const int32_t *) ((const char *) indices->data + it*nb1_indices);

        float maxv = -INFINITY;
        int64_t e0 = 0;
#if defined(__AVX512F__)
        // max is order-independent => vectorizing it is bit-exact
        if (n_expert >= 16) {
            __m512 vm = _mm512_set1_ps(-INFINITY);
            for (; e0 + 16 <= n_expert; e0 += 16) {
                vm = _mm512_max_ps(vm, _mm512_loadu_ps(lp + e0));
            }
            maxv = _mm512_reduce_max_ps(vm);
        }
#endif
        for (int64_t e = e0; e < n_expert; e++) {
            maxv = MAX(maxv, lp[e]);
        }

        // exp is computed once per expert (same expf, same sequential sum order => bit-identical) and reused
        // for the selected entries instead of calling expf again.
        constexpr int64_t EXP_CACHE_MAX = 1024;
        float exp_cache[EXP_CACHE_MAX];
        const bool use_cache = n_expert <= EXP_CACHE_MAX;

        float sum = 0.0f;
        if (use_cache) {
            for (int64_t e = 0; e < n_expert; e++) {
                const float x = expf(lp[e] - maxv);
                exp_cache[e] = x;
                sum += x;
            }
        } else {
            for (int64_t e = 0; e < n_expert; e++) {
                sum += expf(lp[e] - maxv);
            }
        }

        float wsum = 0.0f;
        for (int64_t j = 0; j < n_used; j++) {
            const float ex = use_cache ? exp_cache[ip[j]] : expf(lp[ip[j]] - maxv);
            const float w = ex / sum;
            *(float *) ((char *) dst->data + j*nb1_dst + it*nb2_dst) = w;
            wsum += w;
        }

        const float s = MAX(wsum, 6.103515625e-5f);
        for (int64_t j = 0; j < n_used; j++) {
            float * wj = (float *) ((char *) dst->data + j*nb1_dst + it*nb2_dst);
            *wj /= s;
        }
    }
}

void ggml_compute_forward_moe_topk_norm(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_moe_topk_norm_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_argmax

static bool ggml_cpu_argmax_fast_enabled(void) {
    static const bool on = []() {
        const char * s = getenv("GGML_CPU_ARGMAX_FAST");
        return s == nullptr || atoi(s) != 0;
    }();
    return on;
}

static void ggml_compute_forward_argmax_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(src0->nb[0] == sizeof(float));
    assert(dst->nb[0] == sizeof(float));

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];

    const size_t nb01 = src0->nb[1];
    const size_t nb0 = dst->nb[0];

    // Wave 23B: parallel AVX-512 argmax across ne00 for single-row decode (e.g. 248,320 logits).
    // All params->nth threads participate in the barrier; up to 16 threads scan disjoint slices.
    if (ne01 == 1 && ne00 >= 16384 && params->nth > 1 &&
        params->wdata != nullptr && params->wsize >= (size_t) params->nth * 64 &&
        ggml_cpu_argmax_fast_enabled()) {
        struct argmax_slot { float val; int32_t idx; };
        const int ith = params->ith;
        const int n_active = MIN(params->nth, 16);
        if (ith < n_active) {
            const float * src = (const float *) src0->data;
            const int64_t chunk = (((ne00 + n_active - 1) / n_active + 15) / 16) * 16;
            const int64_t i0 = MIN((int64_t) ith * chunk, ne00);
            const int64_t i1 = MIN(i0 + chunk, ne00);
            float lv = -INFINITY;
            int li = 0;
            if (i0 < i1) {
                ggml_vec_argmax_f32_val((int)(i1 - i0), &lv, &li, src + i0);
                li += (int) i0;
            }
            argmax_slot * slot = (argmax_slot *) ((char *) params->wdata + (size_t) ith * 64);
            slot->val = lv;
            slot->idx = (int32_t) li;
        }
        ggml_barrier(params->threadpool);
        if (ith == 0) {
            float best_v = -INFINITY;
            int32_t best_i = 0;
            for (int t = 0; t < n_active; ++t) {
                const argmax_slot * slot = (const argmax_slot *) ((const char *) params->wdata + (size_t) t * 64);
                // Slices are strictly increasing in index order, so strict '>' preserves lowest index on ties.
                if (slot->val > best_v) {
                    best_v = slot->val;
                    best_i = slot->idx;
                }
            }
            ((int32_t *) dst->data)[0] = best_i;
        }
        return;
    }

    for (int64_t i1 = params->ith; i1 < ne01; i1 += params->nth) {
        float * src = (float *) ((char *) src0->data + i1*nb01);
        int32_t * dst_ = (int32_t *) ((char *)  dst->data + i1*nb0);
        int v = 0;
        ggml_vec_argmax_f32(ne00, &v, src);
        dst_[0] = v;
    }
}

void ggml_compute_forward_argmax(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_argmax_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_count_equal

static void ggml_compute_forward_count_equal_i32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS;

    GGML_ASSERT(src0->type == GGML_TYPE_I32);
    GGML_ASSERT(src1->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_are_same_shape(src0, src1));
    GGML_ASSERT(ggml_is_scalar(dst));
    GGML_ASSERT(dst->type == GGML_TYPE_I64);

    const int64_t nr = ggml_nrows(src0);

    const int ith = params->ith;
    const int nth = params->nth;

    int64_t * sums = (int64_t *) params->wdata;
    int64_t sum_thread = 0;

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 =  ir                        / (ne02*ne01);
        const int64_t i02 = (ir - i03*ne03)            /       ne01;
        const int64_t i01 =  ir - i03*ne03 - i02*ne02;

        const char * data0 = (const char *) src0->data + i03*nb03 + i02*nb02 + i01*nb01;
        const char * data1 = (const char *) src1->data + i03*nb13 + i02*nb12 + i01*nb11;

        for (int64_t i00 = 0; i00 < ne00; ++i00) {
            const int32_t val0 = *((const int32_t *) (data0 + i00*nb00));
            const int32_t val1 = *((const int32_t *) (data1 + i00*nb10));

            sum_thread += val0 == val1;
        }
    }
    if (ith != 0) {
        sums[ith] = sum_thread;
    }
    ggml_barrier(params->threadpool);

    if (ith != 0) {
        return;
    }

    for (int ith_other = 1; ith_other < nth; ++ith_other) {
        sum_thread += sums[ith_other];
    }
    *((int64_t *) dst->data) = sum_thread;
}

void ggml_compute_forward_count_equal(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_I32:
            {
                ggml_compute_forward_count_equal_i32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_repeat

// OPT-101: GGML_CPU_REPEAT_CONCAT_MT=1 (default OFF) multi-threads repeat_f16
// and concat_any. Pure byte copies into disjoint destinations -> bit-identical to the legacy paths.
static bool ggml_repeat_concat_mt_enabled(const ggml_compute_params * params) {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_REPEAT_CONCAT_MT");
        v = (e != nullptr && atoi(e) == 1) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v == 1 && !params->use_ref;
}

// rows = all (i3,k3,i2,k2,i1,k1) destination rows, split contiguously; each row = nr0 memcpys of ne00*ts bytes
static void ggml_repeat_rows_mt(const ggml_compute_params * params, const ggml_tensor * src0, ggml_tensor * dst, size_t ts) {
    GGML_TENSOR_UNARY_OP_LOCALS
    const int64_t nr0 = ne0/ne00, nr1 = ne1/ne01, nr2 = ne2/ne02, nr3 = ne3/ne03;
    const int64_t nrows = nr3*ne03*nr2*ne02*nr1*ne01;
    const int64_t dr = (nrows + params->nth - 1)/params->nth;
    const int64_t r0 = dr*params->ith;
    const int64_t r1 = MIN(r0 + dr, nrows);
    const size_t  rb = (size_t) ne00*ts;
    for (int64_t r = r0; r < r1; ++r) {
        int64_t u = r;
        const int64_t k1 = u % ne01; u /= ne01;
        const int64_t i1 = u % nr1;  u /= nr1;
        const int64_t k2 = u % ne02; u /= ne02;
        const int64_t i2 = u % nr2;  u /= nr2;
        const int64_t k3 = u % ne03; u /= ne03;
        const int64_t i3 = u;
        const char * x = (const char *) src0->data + k3*nb03 + k2*nb02 + k1*nb01;
        char * y = (char *) dst->data + (i3*ne03 + k3)*nb3 + (i2*ne02 + k2)*nb2 + (i1*ne01 + k1)*nb1;
        for (int64_t i0 = 0; i0 < nr0; ++i0) {
            memcpy(y + i0*rb, x, rb);
        }
    }
}

static void ggml_compute_forward_repeat_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_can_repeat(src0, dst));

    GGML_TENSOR_UNARY_OP_LOCALS

    // guaranteed to be an integer due to the check in ggml_can_repeat
    const int nr0 = (int)(ne0/ne00);
    const int nr1 = (int)(ne1/ne01);
    const int nr2 = (int)(ne2/ne02);
    const int nr3 = (int)(ne3/ne03);

    // TODO: support for transposed / permuted tensors
    GGML_ASSERT(nb0  == sizeof(float));
    GGML_ASSERT(nb00 == sizeof(float));

    // INF-70 SYNC-10: this kernel was single-threaded outright (`if (ith != 0) return;`).
    // Every destination copy is disjoint, so dealing the (copy, column-chunk) pairs out to
    // the threads is bit-identical. Gated by GGML_ROWCOL_SPLIT; when it is off the original
    // thread-0-only path below runs unchanged.
    if (ggml_rowcol_split_enabled()) {
        const int64_t nu = (int64_t) nr3*ne03*nr2*ne02*nr1*ne01*nr0;
        const ggml_rowcol_split split = get_rowcol_split(params, nu, ne00, sizeof(float));

        for (int64_t t = split.t0; t < split.t1; ++t) {
            int64_t u, c0, c1;
            split.unpack(t, ne00, u, c0, c1);
            if (c0 >= c1) {
                continue;
            }

            const int64_t i0 =  u % nr0;  u /= nr0;
            const int64_t k1 =  u % ne01; u /= ne01;
            const int64_t i1 =  u % nr1;  u /= nr1;
            const int64_t k2 =  u % ne02; u /= ne02;
            const int64_t i2 =  u % nr2;  u /= nr2;
            const int64_t k3 =  u % ne03; u /= ne03;
            const int64_t i3 =  u;

            ggml_vec_cpy_f32(c1 - c0,
                    (float *) ((char *)  dst->data + (i3*ne03 + k3)*nb3  + (i2*ne02 + k2)*nb2  + (i1*ne01 + k1)*nb1  + (i0*ne00)*nb0) + c0,
                    (float *) ((char *) src0->data + (          k3)*nb03 + (          k2)*nb02 + (          k1)*nb01) + c0);
        }

        return;
    }

    if (params->ith != 0) {
        return;
    }

    // TODO: maybe this is not optimal?
    for                         (int i3 = 0; i3 < nr3;  i3++) {
        for                     (int k3 = 0; k3 < ne03; k3++) {
            for                 (int i2 = 0; i2 < nr2;  i2++) {
                for             (int k2 = 0; k2 < ne02; k2++) {
                    for         (int i1 = 0; i1 < nr1;  i1++) {
                        for     (int k1 = 0; k1 < ne01; k1++) {
                            for (int i0 = 0; i0 < nr0;  i0++) {
                                ggml_vec_cpy_f32(ne00,
                                        (float *) ((char *)  dst->data + (i3*ne03 + k3)*nb3  + (i2*ne02 + k2)*nb2  + (i1*ne01 + k1)*nb1  + (i0*ne00)*nb0),
                                        (float *) ((char *) src0->data + (          k3)*nb03 + (          k2)*nb02 + (          k1)*nb01));
                            }
                        }
                    }
                }
            }
        }
    }
}

static void ggml_compute_forward_repeat_f16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (ggml_repeat_concat_mt_enabled(params) &&
        src0->nb[0] == sizeof(ggml_fp16_t) && dst->nb[0] == sizeof(ggml_fp16_t)) {
        GGML_ASSERT(ggml_can_repeat(src0, dst));
        ggml_repeat_rows_mt(params, src0, dst, sizeof(ggml_fp16_t));
        return;
    }

    if (params->ith != 0) {
        return;
    }

    GGML_ASSERT(ggml_can_repeat(src0, dst));

    GGML_TENSOR_UNARY_OP_LOCALS

    // guaranteed to be an integer due to the check in ggml_can_repeat
    const int nr0 = (int)(ne0/ne00);
    const int nr1 = (int)(ne1/ne01);
    const int nr2 = (int)(ne2/ne02);
    const int nr3 = (int)(ne3/ne03);

    // TODO: support for transposed / permuted tensors
    GGML_ASSERT(nb0  == sizeof(ggml_fp16_t));
    GGML_ASSERT(nb00 == sizeof(ggml_fp16_t));

    // TODO: maybe this is not optimal?
    for                         (int i3 = 0; i3 < nr3;  i3++) {
        for                     (int k3 = 0; k3 < ne03; k3++) {
            for                 (int i2 = 0; i2 < nr2;  i2++) {
                for             (int k2 = 0; k2 < ne02; k2++) {
                    for         (int i1 = 0; i1 < nr1;  i1++) {
                        for     (int k1 = 0; k1 < ne01; k1++) {
                            for (int i0 = 0; i0 < nr0;  i0++) {
                                ggml_fp16_t * y = (ggml_fp16_t *) ((char *)  dst->data + (i3*ne03 + k3)*nb3  + (i2*ne02 + k2)*nb2  + (i1*ne01 + k1)*nb1  + (i0*ne00)*nb0);
                                ggml_fp16_t * x = (ggml_fp16_t *) ((char *) src0->data + (          k3)*nb03 + (          k2)*nb02 + (          k1)*nb01);
                                // ggml_vec_cpy_f16(ne00, y, x)
                                for (int i = 0; i < ne00; ++i) {
                                    y[i]  = x[i];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_repeat(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_I16:
            {
                ggml_compute_forward_repeat_f16(params, dst);
            } break;
        case GGML_TYPE_F32:
        case GGML_TYPE_I32:
            {
                ggml_compute_forward_repeat_f32(params, dst);
            } break;
        // TODO: templateify the implementation and support for I64
        //       ref https://github.com/ggml-org/llama.cpp/pull/14274#discussion_r2169492225
        //case GGML_TYPE_I64:
        //    {
        //        ggml_compute_forward_repeat_i64(params, dst);
        //    } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_repeat_back

static void ggml_compute_forward_repeat_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    GGML_ASSERT(ggml_can_repeat(dst, src0));

    GGML_TENSOR_UNARY_OP_LOCALS

    // guaranteed to be an integer due to the check in ggml_can_repeat
    const int nr0 = (int)(ne00/ne0);
    const int nr1 = (int)(ne01/ne1);
    const int nr2 = (int)(ne02/ne2);
    const int nr3 = (int)(ne03/ne3);

    // TODO: support for transposed / permuted tensors
    GGML_ASSERT(nb0  == sizeof(float));
    GGML_ASSERT(nb00 == sizeof(float));

    if (ggml_is_contiguous(dst)) {
        ggml_vec_set_f32(ne0*ne1*ne2*ne3, (float *)dst->data, 0);
    } else {
        for         (int k3 = 0; k3 < ne3; k3++) {
            for     (int k2 = 0; k2 < ne2; k2++) {
                for (int k1 = 0; k1 < ne1; k1++) {
                    ggml_vec_set_f32(ne0,
                        (float *) ((char *) dst->data + k1*nb1 + k2*nb2 + k3*nb3),
                        0);
                }
            }
        }
    }

    // TODO: maybe this is not optimal?
    for                         (int i3 = 0; i3 < nr3; i3++) {
        for                     (int k3 = 0; k3 < ne3; k3++) {
            for                 (int i2 = 0; i2 < nr2; i2++) {
                for             (int k2 = 0; k2 < ne2; k2++) {
                    for         (int i1 = 0; i1 < nr1; i1++) {
                        for     (int k1 = 0; k1 < ne1; k1++) {
                            for (int i0 = 0; i0 < nr0; i0++) {
                                ggml_vec_acc_f32(ne0,
                                        (float *) ((char *)  dst->data + (         k3)*nb3  + (         k2)*nb2  + (         k1)*nb1),
                                        (float *) ((char *) src0->data + (i3*ne3 + k3)*nb03 + (i2*ne2 + k2)*nb02 + (i1*ne1 + k1)*nb01 + (i0*ne0)*nb00));
                            }
                        }
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_repeat_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_repeat_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_concat

// Dim-0 concat row partition. Default ON since INF-70 D7a (2026-09-02): the stock concat kernels
// shard over ne2, so a dim-0 concat with a small ne2 runs entirely on thread 0. qwen4exp's GDN conv
// concat is [4, 10240, 1] (ne2 == 1), 37 nodes/token, and serializing it cost 1.318 ms/token at 48
// threads versus 0.112 ms/token partitioned. The partition is bit-exact (it only changes which worker
// copies which row), and greedy output was verified identical with it on and off.
//
// GGML_CPU_CONCAT_DIM0_ROWS is now an explicit opt-OUT, kept for bisecting:
//   unset            -> enabled  (default)
//   =0 / =false / "" -> disabled (falls back to the stock ne2-sharded kernels)
//   any other value  -> enabled
static bool ggml_cpu_concat_dim0_rows_enabled(void) {
    static const bool enabled = []() {
        const char * env = getenv("GGML_CPU_CONCAT_DIM0_ROWS");
        if (env == nullptr) {
            return true;
        }
        if (env[0] == '\0' || strcmp(env, "0") == 0 || strcmp(env, "false") == 0) {
            return false;
        }
        return true;
    }();

    return enabled;
}

static bool ggml_compute_forward_concat_dim0_rows_supported(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (!ggml_cpu_concat_dim0_rows_enabled() || ggml_get_op_params_i32(dst, 0) != 0) {
        return false;
    }

    if (src1->type != src0->type || dst->type != src0->type) {
        return false;
    }

    const int64_t bs = ggml_blck_size(src0->type);

    return src0->ne[0] % bs == 0 &&
           src1->ne[0] % bs == 0 &&
           dst->ne[0]  % bs == 0;
}

static void ggml_compute_forward_concat_dim0_rows(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    const size_t len = ggml_type_size(src0->type);

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_BINARY_OP_LOCALS

    const int32_t dim = ggml_get_op_params_i32(dst, 0);
    GGML_ASSERT(dim == 0);

    const int64_t bs = ggml_blck_size(src0->type);
    GGML_ASSERT(src1->type == src0->type);
    GGML_ASSERT(dst->type == src0->type);
    GGML_ASSERT(ne0  % bs == 0);
    GGML_ASSERT(ne00 % bs == 0);
    GGML_ASSERT(ne10 % bs == 0);

    const int64_t ne0b  = ne0  / bs;
    const int64_t ne00b = ne00 / bs;
    const int64_t ne10b = ne10 / bs;
    GGML_ASSERT(ne0b == ne00b + ne10b);

    // Shard complete logical rows across workers. The default concat kernels
    // shard dim2, which serializes dim0 concat when dim2 is small.
    const int64_t n_rows = ne1 * ne2 * ne3;
    const int64_t r0     = (n_rows * ith) / nth;
    const int64_t r1     = (n_rows * (ith + 1)) / nth;

    if (nb0 == len && nb00 == len && nb10 == len) {
        const size_t bytes0 = (size_t) ne00b * len;
        const size_t bytes1 = (size_t) ne10b * len;
        for (int64_t r = r0; r < r1; ++r) {
            const int64_t i1 = r % ne1;
            const int64_t i2 = (r / ne1) % ne2;
            const int64_t i3 = r / (ne1 * ne2);
            char * y = (char *) dst->data + i1*nb1 + i2*nb2 + i3*nb3;
            if (bytes0 > 0) {
                memcpy(y, (const char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03, bytes0);
            }
            if (bytes1 > 0) {
                memcpy(y + bytes0, (const char *) src1->data + i1*nb11 + i2*nb12 + i3*nb13, bytes1);
            }
        }
        return;
    }

    const char * x;

    for (int64_t r = r0; r < r1; ++r) {
        const int64_t i1 = r % ne1;
        const int64_t i2 = (r / ne1) % ne2;
        const int64_t i3 = r / (ne1 * ne2);

        for (int64_t i0 = 0; i0 < ne0b; ++i0) {
            if (i0 < ne00b) {
                x = (const char *) src0->data + i0*nb00 + i1*nb01 + i2*nb02 + i3*nb03;
            } else {
                x = (const char *) src1->data + (i0 - ne00b)*nb10 + i1*nb11 + i2*nb12 + i3*nb13;
            }

            char * y = (char *) dst->data + i0*nb0 + i1*nb1 + i2*nb2 + i3*nb3;

            memcpy(y, x, len);
        }
    }
}

static void ggml_compute_forward_concat_any(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    const size_t len = ggml_type_size(src0->type);

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_BINARY_OP_LOCALS

    const int32_t dim = ggml_get_op_params_i32(dst, 0);

    GGML_ASSERT(dim >= 0 && dim < 4);

    int64_t o[4] = {0, 0, 0, 0};
    if (dim == 0) {
        o[dim] = src0->ne[dim]/ggml_blck_size(src0->type);
    } else {
        o[dim] = src0->ne[dim];
    }

    if (ggml_repeat_concat_mt_enabled(params)) {
        // OPT-101: flatten (i1,i2,i3) rows across threads; copy contiguous runs with a single memcpy
        const int64_t ne0b  = ne0/ggml_blck_size(dst->type);
        const int64_t ne00b = ne00/ggml_blck_size(src0->type);
        const int64_t nrows = ne1*ne2*ne3;
        const int64_t dr = (nrows + nth - 1)/nth;
        const int64_t r0 = dr*ith;
        const int64_t r1 = MIN(r0 + dr, nrows);
        for (int64_t r = r0; r < r1; ++r) {
            const int64_t i1 = r % ne1;
            const int64_t i2 = (r / ne1) % ne2;
            const int64_t i3 = r / (ne1*ne2);
            char * y = (char *) dst->data + i1*nb1 + i2*nb2 + i3*nb3;
            int64_t a = 0; // elements [0,a) come from src0
            if (i1 < ne01 && i2 < ne02 && i3 < ne03) {
                a = ne00b;
                const char * x = (const char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03;
                if (nb0 == len && nb00 == len) {
                    memcpy(y, x, a*len);
                } else {
                    for (int64_t i0 = 0; i0 < a; ++i0) memcpy(y + i0*nb0, x + i0*nb00, len);
                }
            }
            if (a < ne0b) {
                const char * x = (const char *) src1->data + (a - o[0])*nb10 + (i1 - o[1])*nb11 + (i2 - o[2])*nb12 + (i3 - o[3])*nb13;
                if (nb0 == len && nb10 == len) {
                    memcpy(y + a*len, x, (ne0b - a)*len);
                } else {
                    for (int64_t i0 = 0; i0 < ne0b - a; ++i0) memcpy(y + (a + i0)*nb0, x + i0*nb10, len);
                }
            }
        }
        return;
    }

    const char * x;

    // TODO: smarter multi-theading
    for (int i3 = 0; i3 < ne3; i3++) {
        for (int i2 = ith; i2 < ne2; i2 += nth) {
            for (int i1 = 0; i1 < ne1; i1++) {
                for (int i0 = 0; i0 < ne0/ggml_blck_size(dst->type); i0++) {
                    if (i0 < ne00/ggml_blck_size(src0->type) && i1 < ne01 && i2 < ne02 && i3 < ne03) {
                        x = (const char *)src0->data + (i0       )*nb00 + (i1       )*nb01 + (i2       )*nb02 + (i3       )*nb03;
                    } else {
                        x = (const char *)src1->data + (i0 - o[0])*nb10 + (i1 - o[1])*nb11 + (i2 - o[2])*nb12 + (i3 - o[3])*nb13;
                    }

                    char * y = (char *)dst->data + i0*nb0 + i1*nb1 + i2*nb2 + i3*nb3;

                    memcpy(y, x, len);
                }
            }
        }
    }
}

static void ggml_compute_forward_concat_i8(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_type_size(src0->type) == sizeof(int8_t));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_BINARY_OP_LOCALS

    const int32_t dim = ggml_get_op_params_i32(dst, 0);

    GGML_ASSERT(dim >= 0 && dim < 4);

    int64_t o[4] = {0, 0, 0, 0};
    o[dim] = src0->ne[dim];

    const int8_t * x;

    // TODO: smarter multi-theading
    for (int i3 = 0; i3 < ne3; i3++) {
        for (int i2 = ith; i2 < ne2; i2 += nth) {
            for (int i1 = 0; i1 < ne1; i1++) {
                for (int i0 = 0; i0 < ne0; i0++) {
                    if (i0 < ne00 && i1 < ne01 && i2 < ne02 && i3 < ne03) {
                        x = (const int8_t *) ((const char *)src0->data + (i0       )*nb00 + (i1       )*nb01 + (i2       )*nb02 + (i3       )*nb03);
                    } else {
                        x = (const int8_t *) ((const char *)src1->data + (i0 - o[0])*nb10 + (i1 - o[1])*nb11 + (i2 - o[2])*nb12 + (i3 - o[3])*nb13);
                    }

                    int8_t * y = (int8_t *)((char *)dst->data + i0*nb0 + i1*nb1 + i2*nb2 + i3*nb3);

                    *y = *x;
                }
            }
        }
    }
}

static void ggml_compute_forward_concat_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_type_size(src0->type) == sizeof(ggml_fp16_t));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_BINARY_OP_LOCALS

    const int32_t dim = ggml_get_op_params_i32(dst, 0);

    GGML_ASSERT(dim >= 0 && dim < 4);

    int64_t o[4] = {0, 0, 0, 0};
    o[dim] = src0->ne[dim];

    const ggml_fp16_t * x;

    // TODO: smarter multi-theading
    for (int i3 = 0; i3 < ne3; i3++) {
        for (int i2 = ith; i2 < ne2; i2 += nth) {
            for (int i1 = 0; i1 < ne1; i1++) {
                for (int i0 = 0; i0 < ne0; i0++) {
                    if (i0 < ne00 && i1 < ne01 && i2 < ne02 && i3 < ne03) {
                        x = (const ggml_fp16_t *) ((const char *)src0->data + (i0       )*nb00 + (i1       )*nb01 + (i2       )*nb02 + (i3       )*nb03);
                    } else {
                        x = (const ggml_fp16_t *) ((const char *)src1->data + (i0 - o[0])*nb10 + (i1 - o[1])*nb11 + (i2 - o[2])*nb12 + (i3 - o[3])*nb13);
                    }

                    ggml_fp16_t * y = (ggml_fp16_t *)((char *)dst->data + i0*nb0 + i1*nb1 + i2*nb2 + i3*nb3);

                    *y = *x;
                }
            }
        }
    }
}

static void ggml_compute_forward_concat_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_type_size(src0->type) == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_BINARY_OP_LOCALS

    const int32_t dim = ggml_get_op_params_i32(dst, 0);

    GGML_ASSERT(dim >= 0 && dim < 4);

    int64_t o[4] = {0, 0, 0, 0};
    o[dim] = src0->ne[dim];

    const float * x;

    // TODO: smarter multi-theading
    for (int i3 = 0; i3 < ne3; i3++) {
        for (int i2 = ith; i2 < ne2; i2 += nth) {
            for (int i1 = 0; i1 < ne1; i1++) {
                for (int i0 = 0; i0 < ne0; i0++) {
                    if (i0 < ne00 && i1 < ne01 && i2 < ne02 && i3 < ne03) {
                        x = (const float *) ((const char *)src0->data + (i0       )*nb00 + (i1       )*nb01 + (i2       )*nb02 + (i3       )*nb03);
                    } else {
                        x = (const float *) ((const char *)src1->data + (i0 - o[0])*nb10 + (i1 - o[1])*nb11 + (i2 - o[2])*nb12 + (i3 - o[3])*nb13);
                    }

                    float * y = (float *)((char *)dst->data + i0*nb0 + i1*nb1 + i2*nb2 + i3*nb3);

                    *y = *x;
                }
            }
        }
    }
}

// AK-CPU-CONV-STATE-FWD: dim-0 concat whose src0 GET_ROWS was skipped -- src0 row (i1, i2) is read from
// cache row idx[i2] of the GET_ROWS source at the same in-row offset. Same bytes, same row partition.
static void ggml_compute_forward_concat_conv_fwd(
    const ggml_compute_params * params,
    ggml_tensor * dst,
    const ggml_tensor * R) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * rs   = R->src[0];
    const int32_t     * idx  = (const int32_t *) R->src[1]->data;

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_BINARY_OP_LOCALS

    GGML_ASSERT(ne03 == 1 && ne3 == 1);
    GGML_ASSERT(nb00 == sizeof(float) && nb0 == sizeof(float)); // src1 may be transposed (strided nb10)

    const int64_t n_rows = ne1 * ne2;
    const int64_t dr     = (n_rows + nth - 1) / nth;
    const int64_t r0     = dr * ith;
    const int64_t r1     = std::min(r0 + dr, n_rows);

    for (int64_t r = r0; r < r1; ++r) {
        const int64_t i1 = r % ne1;
        const int64_t i2 = r / ne1;
        char * y = (char *) dst->data + i1*nb1 + i2*nb2;
        const char * x0 = (const char *) rs->data + (size_t) idx[i2] * rs->nb[1] + i1*nb01;
        memcpy(y, x0, ne00 * sizeof(float));
        const char * x1 = (const char *) src1->data + i1*nb11 + i2*nb12;
        for (int64_t i0 = 0; i0 < ne10; ++i0) {
            memcpy(y + (ne00 + i0)*nb0, x1 + i0*nb10, sizeof(float));
        }
    }
}

void ggml_compute_forward_concat(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    {
        const ggml_tensor * fwd_R = nullptr;
        if ((dst->flags & GGML_CPU_TFLAG_CONV_FWD) && ggml_cpu_conv_fwd_lookup(params, dst, &fwd_R)) {
            ggml_compute_forward_concat_conv_fwd(params, dst, fwd_R);
            return;
        }
    }

    if (ggml_is_quantized(src0->type)) {
        GGML_ASSERT(ggml_is_contiguous_rows(src0));
        GGML_ASSERT(ggml_is_contiguous_rows(src1));
        GGML_ASSERT(src0->ne[0] % ggml_blck_size(src0->type) == 0);
        GGML_ASSERT(src1->ne[0] % ggml_blck_size(src1->type) == 0);
    }

    if (ggml_compute_forward_concat_dim0_rows_supported(dst)) {
        ggml_compute_forward_concat_dim0_rows(params, dst);
        return;
    }

    // DS41F #35h: contiguous-row memcpy path for dim >= 1 CONCAT (e.g. v41_k_all dim=2 F16 [512, 1, nek1, nt])
    // Flattens (ne1, ne2, ne3) across all threads instead of element-by-element branched copies on dim2 only.
    {
        const int32_t dim = ggml_get_op_params_i32(dst, 0);
        const size_t  len = ggml_type_size(src0->type);
        const int64_t bs  = ggml_blck_size(src0->type);
        if (dim >= 1 && dim < 4 &&
                src0->type == src1->type && dst->type == src0->type &&
                dst->nb[0] == len && src0->nb[0] == len && src1->nb[0] == len &&
                dst->ne[0] % bs == 0) {
            GGML_TENSOR_BINARY_OP_LOCALS
            const size_t row_bytes = (size_t) (ne0 / bs) * len;
            int64_t o[4] = {0, 0, 0, 0};
            o[dim] = src0->ne[dim];
            const int64_t n_rows = ne1 * ne2 * ne3;
            const int64_t r0 = (n_rows * params->ith) / params->nth;
            const int64_t r1 = (n_rows * (params->ith + 1)) / params->nth;
            for (int64_t r = r0; r < r1; ++r) {
                const int64_t i1 = r % ne1;
                const int64_t i2 = (r / ne1) % ne2;
                const int64_t i3 = r / (ne1 * ne2);
                const char * x = (i1 < ne01 && i2 < ne02 && i3 < ne03)
                    ? ((const char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03)
                    : ((const char *) src1->data + (i1 - o[1])*nb11 + (i2 - o[2])*nb12 + (i3 - o[3])*nb13);
                char * y = (char *) dst->data + i1*nb1 + i2*nb2 + i3*nb3;
                memcpy(y, x, row_bytes);
            }
            return;
        }
    }

    switch (src0->type) {
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_I16:
            {
                ggml_compute_forward_concat_f16(params, dst);
            } break;
        case GGML_TYPE_I8:
            {
                ggml_compute_forward_concat_i8(params, dst);
            } break;
        case GGML_TYPE_F32:
        case GGML_TYPE_I32:
            {
                ggml_compute_forward_concat_f32(params, dst);
            } break;
        default:
            {
                ggml_compute_forward_concat_any(params, dst);
            }
    }
}

// ggml_compute_forward_gelu

#if defined(__AVX512F__) && defined(GGML_GELU_FP16) && defined(GGML_GELU_QUICK_FP16)
// OPT-103: AVX-512 vectorized FP16-table GELU / GELU_QUICK (GGML_CPU_GELU_AVX512=1).
// Bit-exact with the default GGML_GELU_FP16 / GGML_GELU_QUICK_FP16 scalar paths:
// vcvtps2ph (RNE, same as _cvtss_sh(x,0)) -> 16-bit table gather -> vcvtph2ps.
// The gather reads aligned 32-bit words (index>>1) so it never touches past the table end.
static inline __m512 ggml_gelu_table_lookup_avx512(const ggml_fp16_t * table, __m512 vx) {
    const __m512i idx  = _mm512_cvtepu16_epi32(_mm512_cvtps_ph(vx, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m512i word = _mm512_i32gather_epi32(_mm512_srli_epi32(idx, 1), (const void *) table, 4);
    const __m512i sh   = _mm512_slli_epi32(_mm512_and_si512(idx, _mm512_set1_epi32(1)), 4);
    const __m512i h    = _mm512_and_si512(_mm512_srlv_epi32(word, sh), _mm512_set1_epi32(0xFFFF));
    return _mm512_cvtph_ps(_mm512_cvtepi32_epi16(h));
}

static void ggml_vec_gelu_f32_avx512(const int n, float * y, const float * x) {
    int i = 0;
    const __m512 lo = _mm512_set1_ps(-10.0f);
    const __m512 hi = _mm512_set1_ps( 10.0f);
    for (; i <= n - 16; i += 16) {
        const __m512 vx = _mm512_loadu_ps(x + i);
        __m512 r = ggml_gelu_table_lookup_avx512(ggml_table_gelu_f16, vx);
        r = _mm512_mask_mov_ps(r, _mm512_cmp_ps_mask(vx, hi, _CMP_GE_OQ), vx);
        r = _mm512_mask_mov_ps(r, _mm512_cmp_ps_mask(vx, lo, _CMP_LE_OQ), _mm512_setzero_ps());
        _mm512_storeu_ps(y + i, r);
    }
    if (i < n) {
        ggml_vec_gelu_f32(n - i, y + i, x + i);
    }
}

static void ggml_vec_gelu_quick_f32_avx512(const int n, float * y, const float * x) {
    int i = 0;
    for (; i <= n - 16; i += 16) {
        _mm512_storeu_ps(y + i, ggml_gelu_table_lookup_avx512(ggml_table_gelu_quick_f16, _mm512_loadu_ps(x + i)));
    }
    if (i < n) {
        ggml_vec_gelu_quick_f32(n - i, y + i, x + i);
    }
}
#endif

static void ggml_compute_forward_gelu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

#if defined(__AVX512F__) && defined(GGML_GELU_FP16) && defined(GGML_GELU_QUICK_FP16)
    static std::atomic<int> cached{-1};
    const bool avx512 = !params->use_ref && ggml_opt_enabled(cached, "GGML_CPU_GELU_AVX512");
#endif

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

#if defined(__AVX512F__) && defined(GGML_GELU_FP16) && defined(GGML_GELU_QUICK_FP16)
        if (avx512) {
            ggml_vec_gelu_f32_avx512(nc,
                    (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                    (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));
        } else
#endif
        {
            ggml_vec_gelu_f32(nc,
                    (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                    (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));
        }

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*(dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_gelu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_gelu_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_fill

static void ggml_compute_forward_fill_f32(const ggml_compute_params * params, ggml_tensor * dst) {
    const float c = ggml_get_op_params_f32(dst, 0);

    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne);
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb);

    const auto [ir0, ir1] = get_thread_range(params, dst);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne2*ne1);
        const int64_t i02 = (ir - i03*ne2*ne1)/ne1;
        const int64_t i01 = (ir - i03*ne2*ne1 - i02*ne1);

        float * dst_ptr  = (float *) ((char *) dst->data + i03*nb3 + i02*nb2 + i01*nb1);

        ggml_vec_set_f32(ne0, dst_ptr, c);
    }
}

static void ggml_compute_forward_fill_f16(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_fp16_t c = GGML_CPU_FP32_TO_FP16(ggml_get_op_params_f32(dst, 0));

    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne);
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb);

    const auto [ir0, ir1] = get_thread_range(params, dst);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne2*ne1);
        const int64_t i02 = (ir - i03*ne2*ne1)/ne1;
        const int64_t i01 = (ir - i03*ne2*ne1 - i02*ne1);

        ggml_fp16_t * dst_ptr  = (ggml_fp16_t *) ((char *) dst->data + i03*nb3 + i02*nb2 + i01*nb1);

        ggml_vec_set_f16(ne0, dst_ptr, c);
    }
}

void ggml_compute_forward_fill(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_fill_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_fill_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("unsupported type for ggml_compute_forward_fill: %s", ggml_type_name(src0->type));
            }
    }
}

// ggml_compute_tri

static void ggml_compute_forward_tri_f32(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    const ggml_tri_type ttype = (ggml_tri_type) ggml_get_op_params_i32(dst, 0);

    GGML_ASSERT(ggml_is_contiguous(src0));

    GGML_TENSOR_UNARY_OP_LOCALS

    const auto [ir0, ir1] = get_thread_range(params, src0);

    bool (*bipred)(int, int);

    switch (ttype) {
        case GGML_TRI_TYPE_LOWER:      bipred = [](int i, int r) { return i <  r; }; break;
        case GGML_TRI_TYPE_LOWER_DIAG: bipred = [](int i, int r) { return i <= r; }; break;
        case GGML_TRI_TYPE_UPPER:      bipred = [](int i, int r) { return i >  r; }; break;
        case GGML_TRI_TYPE_UPPER_DIAG: bipred = [](int i, int r) { return i >= r; }; break;
        default: GGML_ABORT("invalid tri type");
    }

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*ne01);
        const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
        const int64_t i01 = (ir - i03*ne02*ne01 - i02*ne01);

        const float * src_ptr = (const float  *) ((const char *) src0->data + i03*nb03 + i02*nb02 + i01*nb01);
              float * dst_ptr = (      float  *) ((      char *) dst->data  + i03*nb3  + i02*nb2  + i01*nb1);

        for (int i0 = 0; i0 < ne0; ++i0) {
            dst_ptr[i0] = bipred(i0, i01) ? src_ptr[i0] : 0.0f;
        }
    }
}

void ggml_compute_forward_tri(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_tri_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_gelu_erf

static void ggml_compute_forward_gelu_erf_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    // OPT-105: GGML_CPU_GELU_ERF_SIGMOID_AVX512=1 (default OFF)
    const bool use_opt105 = !params->use_ref && ggml_cpu_gelu_erf_sigmoid_avx512_enabled();

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        (use_opt105 ? ggml_vec_gelu_erf_f32_opt105 : ggml_vec_gelu_erf_f32)(nc,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*(dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_erf_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_erf_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_erf(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_gelu_erf_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_gelu_erf_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_gelu_quick

static void ggml_compute_forward_gelu_quick_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

#if defined(__AVX512F__) && defined(GGML_GELU_FP16) && defined(GGML_GELU_QUICK_FP16)
    static std::atomic<int> cached{-1};
    const bool avx512 = !params->use_ref && ggml_opt_enabled(cached, "GGML_CPU_GELU_AVX512");
#endif

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

#if defined(__AVX512F__) && defined(GGML_GELU_FP16) && defined(GGML_GELU_QUICK_FP16)
        if (avx512) {
            ggml_vec_gelu_quick_f32_avx512(nc,
                    (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                    (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));
        } else
#endif
        {
            ggml_vec_gelu_quick_f32(nc,
                    (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                    (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));
        }

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*(dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_quick_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_quick_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_quick(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_gelu_quick_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_gelu_quick_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_silu

static void ggml_compute_forward_silu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_silu_f32(nc,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*(dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_silu_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_silu_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_silu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_silu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_silu_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}
// ggml_compute_forward_leaky_relu

static void ggml_compute_forward_leaky_relu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(ggml_is_contiguous_1(src0));
    assert(ggml_is_contiguous_1(dst));
    assert(ggml_are_same_shape(src0, dst));

    const int n  = ggml_nrows(src0);
    const int nc = src0->ne[0];

    float negative_slope;
    memcpy(&negative_slope, dst->op_params, sizeof(float));

    assert(dst->nb[0]  == sizeof(float));
    assert(src0->nb[0] == sizeof(float));

    for (int i = 0; i < n; i++) {
        ggml_vec_leaky_relu_f32(nc,
                (float *) ((char *) dst->data  + i*( dst->nb[1])),
                (float *) ((char *) src0->data + i*(src0->nb[1])), negative_slope);
    }
}

static void ggml_compute_forward_leaky_relu_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(ggml_is_contiguous_1(src0));
    assert(ggml_is_contiguous_1(dst));
    assert(ggml_are_same_shape(src0, dst));

    const int n  = ggml_nrows(src0);
    const int nc = src0->ne[0];

    float negative_slope;
    memcpy(&negative_slope, dst->op_params, sizeof(float));

    assert(dst->nb[0]  == sizeof(ggml_fp16_t));
    assert(src0->nb[0] == sizeof(ggml_fp16_t));

    for (int i = 0; i < n; i++) {
        ggml_vec_leaky_relu_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i*( dst->nb[1])),
                (ggml_fp16_t *) ((char *) src0->data + i*(src0->nb[1])), negative_slope);
    }
}

void ggml_compute_forward_leaky_relu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_leaky_relu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_leaky_relu_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_silu_back

static void ggml_compute_forward_silu_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * grad = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    assert(ggml_is_contiguous_1(grad));
    assert(ggml_is_contiguous_1(src1));
    assert(ggml_is_contiguous_1(dst));
    assert(ggml_are_same_shape(src1, dst));
    assert(ggml_are_same_shape(src1, grad));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1->ne[0];
    const int nr = ggml_nrows(src1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_vec_silu_backward_f32(nc,
                (float *) ((char *) dst->data  + i1*( dst->nb[1])),
                (float *) ((char *) src1->data + i1*(src1->nb[1])),
                (float *) ((char *) grad->data + i1*(grad->nb[1])));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_silu_back_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * grad = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    assert(ggml_is_contiguous_1(grad));
    assert(ggml_is_contiguous_1(src1));
    assert(ggml_is_contiguous_1(dst));
    assert(ggml_are_same_shape(src1, dst));
    assert(ggml_are_same_shape(src1, grad));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1->ne[0];
    const int nr = ggml_nrows(src1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_vec_silu_backward_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i1*( dst->nb[1])),
                (ggml_fp16_t *) ((char *) src1->data + i1*(src1->nb[1])),
                (ggml_fp16_t *) ((char *) grad->data + i1*(grad->nb[1])));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

void ggml_compute_forward_silu_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_silu_back_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_silu_back_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_reglu

// OPT-96: env-gated GGML_CPU_GEGLU_REGLU_AVX512=1 (default OFF) AVX-512 F32 GEGLU / GEGLU_QUICK row kernels.
static bool ggml_cpu_geglu_reglu_avx512_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_GEGLU_REGLU_AVX512");
        v = (e && atoi(e) != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

// true when the OPT-96 vector path may be used: env on, !use_ref, dst does not overlap any input.
static bool ggml_glu_opt96_use(const ggml_compute_params * params, const ggml_tensor * dst) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (params->use_ref || !ggml_cpu_geglu_reglu_avx512_enabled()) {
        return false;
    }
    for (int i = 0; i < 2; ++i) {
        if (!ggml_disjoint(dst, dst->src[i])) return false;
    }
    return true;
#else
    GGML_UNUSED(params);
    GGML_UNUSED(dst);
    return false;
#endif
}

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#define GGML_OPT96_MASK(nc, k) ((nc) - (k) >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << ((nc) - (k))) - 1u))

// y = x*sigmoid(1.702x)*g = x/(1+exp(-1.702x))*g
static inline void ggml_geglu_quick_row_avx512(int nc, float * y, const float * x, const float * g) {
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 c   = _mm512_set1_ps(GELU_QUICK_COEF);
    for (int k = 0; k < nc; k += 16) {
        const __mmask16 m = GGML_OPT96_MASK(nc, k);
        const __m512 vx = _mm512_maskz_loadu_ps(m, x + k);
        const __m512 vg = _mm512_maskz_loadu_ps(m, g + k);
        const __m512 e  = ggml_v_expf(_mm512_mul_ps(c, vx));
        const __m512 r  = _mm512_div_ps(vx, _mm512_add_ps(one, e));
        _mm512_mask_storeu_ps(y + k, m, _mm512_mul_ps(r, vg));
#ifdef GGML_GELU_QUICK_FP16
        const __mmask16 exceptional = m & (_mm512_cmp_ps_mask(_mm512_abs_ps(vx), _mm512_set1_ps(65520.0f), _CMP_GE_OQ) |
                                           _mm512_cmp_ps_mask(_mm512_abs_ps(vg), _mm512_set1_ps(INFINITY), _CMP_NLT_UQ));
        if (exceptional) {
            for (int lane = 0; lane < 16; ++lane) {
                if (exceptional & (1u << lane)) {
                    ggml_vec_geglu_quick_f32(1, y + k + lane, x + k + lane, g + k + lane);
                }
            }
        }
#endif
    }
}

// y = 0.5x(1+tanh(z))*g = x/(1+exp(-2z))*g, z = sqrt(2/pi)*x*(1+0.044715x^2);
// x <= -10 -> 0, x >= 10 -> x*g (same saturation as scalar table path; keeps +/-inf finite-safe), NaN propagates.
static inline void ggml_geglu_row_avx512(int nc, float * y, const float * x, const float * g) {
    const __m512 one  = _mm512_set1_ps(1.0f);
    const __m512 ca   = _mm512_set1_ps(GELU_COEF_A);
    const __m512 cs   = _mm512_set1_ps(-2.0f*SQRT_2_OVER_PI);
    const __m512 lo   = _mm512_set1_ps(-10.0f);
    const __m512 hi   = _mm512_set1_ps(10.0f);
    for (int k = 0; k < nc; k += 16) {
        const __mmask16 m = GGML_OPT96_MASK(nc, k);
        const __m512 vx = _mm512_maskz_loadu_ps(m, x + k);
        const __m512 vg = _mm512_maskz_loadu_ps(m, g + k);
        const __m512 x2 = _mm512_mul_ps(vx, vx);
        const __m512 t  = _mm512_mul_ps(_mm512_mul_ps(cs, vx), _mm512_fmadd_ps(ca, x2, one));
        const __m512 e  = ggml_v_expf(t);
        __m512 r = _mm512_div_ps(vx, _mm512_add_ps(one, e));
        r = _mm512_mask_mov_ps(r, _mm512_cmp_ps_mask(vx, hi, _CMP_GE_OQ), vx);
        r = _mm512_mask_mul_ps(r, ~_mm512_cmp_ps_mask(vx, lo, _CMP_LE_OQ), r, vg);
        r = _mm512_mask_mov_ps(r, _mm512_cmp_ps_mask(vx, lo, _CMP_LE_OQ), _mm512_setzero_ps());
        _mm512_mask_storeu_ps(y + k, m, r);
#ifdef GGML_GELU_FP16
        const __mmask16 exceptional = m & _mm512_cmp_ps_mask(_mm512_abs_ps(vg), _mm512_set1_ps(INFINITY), _CMP_NLT_UQ);
#else
        const __mmask16 exceptional = m & (_mm512_cmp_ps_mask(vx, lo, _CMP_LE_OQ) |
                                           _mm512_cmp_ps_mask(_mm512_abs_ps(vg), _mm512_set1_ps(INFINITY), _CMP_NLT_UQ));
#endif
        if (exceptional) {
            for (int lane = 0; lane < 16; ++lane) {
                if (exceptional & (1u << lane)) {
                    ggml_vec_geglu_f32(1, y + k + lane, x + k + lane, g + k + lane);
                }
            }
        }
    }
}
#undef GGML_OPT96_MASK
#endif

static void ggml_compute_forward_reglu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_reglu_f32(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_reglu_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_fp16_t * src0_p = (ggml_fp16_t *) (src0_d + i1*src0_o);
        ggml_fp16_t * src1_p = (ggml_fp16_t *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_reglu_f16(nc, (ggml_fp16_t *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_reglu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_reglu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_reglu_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_geglu

static void ggml_compute_forward_geglu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const bool use_opt96 = ggml_glu_opt96_use(params, dst);
    GGML_UNUSED(use_opt96);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

#if defined(__AVX512F__) && defined(__AVX512DQ__)
        if (use_opt96) {
            ggml_geglu_row_avx512(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);
        } else
#endif
        {
            ggml_vec_geglu_f32(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);
        }

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_fp16_t * src0_p = (ggml_fp16_t *) (src0_d + i1*src0_o);
        ggml_fp16_t * src1_p = (ggml_fp16_t *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_f16(nc, (ggml_fp16_t *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_geglu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_geglu_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_swiglu

static void ggml_compute_forward_swiglu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_swiglu_f32(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_swiglu_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_fp16_t * src0_p = (ggml_fp16_t *) (src0_d + i1*src0_o);
        ggml_fp16_t * src1_p = (ggml_fp16_t *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_swiglu_f16(nc, (ggml_fp16_t *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_swiglu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_swiglu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_swiglu_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_swiglu_oai

// OPT-63: env-gated GGML_CPU_GLU_AVX512=1 (default OFF) AVX-512 SWIGLU_OAI row kernel.
static bool ggml_cpu_glu_avx512_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_GLU_AVX512");
        v = (e && atoi(e) != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

#if defined(__AVX512F__) && defined(__AVX512DQ__)
// NaN semantics match scalar std::min(x, limit) / std::clamp(y, -limit, limit) (NaN propagates).
static inline void ggml_swiglu_oai_row_avx512(int nc, float * dst, const float * a, const float * b,
                                              float alpha, float limit) {
    const __m512 vlim  = _mm512_set1_ps(limit);
    const __m512 vnlim = _mm512_set1_ps(-limit);
    const __m512 vnalp = _mm512_set1_ps(-alpha);
    const __m512 one   = _mm512_set1_ps(1.0f);
    for (int k = 0; k < nc; k += 16) {
        const int rem = nc - k;
        const __mmask16 m = rem >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << rem) - 1u);
        const __m512 x0 = _mm512_maskz_loadu_ps(m, a + k);
        const __m512 y0 = _mm512_maskz_loadu_ps(m, b + k);
        const __m512 x  = _mm512_min_ps(vlim, x0);                       // NaN x -> x
        const __m512 y  = _mm512_min_ps(vlim, _mm512_max_ps(vnlim, y0)); // NaN y -> y
        const __m512 e  = ggml_v_expf(_mm512_mul_ps(vnalp, x));
        const __m512 g  = _mm512_div_ps(x, _mm512_add_ps(one, e));
        _mm512_mask_storeu_ps(dst + k, m, _mm512_mul_ps(g, _mm512_add_ps(y, one)));
    }
}
#endif

static void ggml_compute_forward_swiglu_oai_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float alpha = ggml_get_op_params_f32(dst, 2);
    const float limit = ggml_get_op_params_f32(dst, 3);

    // OPT-63: vector path only when dst does not overlap any input (conservative in-place hazard guard).
    bool use_avx512 = false;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (!params->use_ref && std::isfinite(alpha) && std::isfinite(limit) && ggml_cpu_glu_avx512_enabled()) {
        const char * d0 = (const char *) dst->data;
        const char * d1 = d0 + ggml_nbytes(dst);
        auto ok = [&](const ggml_tensor * t) {
            if (!t) return true;
            const char * s0 = (const char *) t->data;
            const char * s1 = s0 + ggml_nbytes(t);
            return d1 <= s0 || s1 <= d0;
        };
        use_avx512 = ok(src0) && ok(src1);
    }
#endif
    GGML_UNUSED(use_avx512);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);
        float * dst_p  = (float *) ((char *) dst->data + i1*(dst->nb[1]));

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

#if defined(__AVX512F__) && defined(__AVX512DQ__)
        if (use_avx512) {
            ggml_swiglu_oai_row_avx512(nc, dst_p, src0_p, src1_p, alpha, limit);
        } else
#endif
        for (int k = 0; k < nc; k++) {
            const float x = std::min(src0_p[k], limit);
            const float y = std::clamp(src1_p[k], -limit, limit);
            const float out_glu = x / (1.f + expf(alpha * (-x)));
            dst_p[k] = out_glu * (y + 1.f);
        }

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = dst_p[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_swiglu_oai(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_swiglu_oai_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_geglu_erf

static void ggml_compute_forward_geglu_erf_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_erf_f32(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_erf_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_fp16_t * src0_p = (ggml_fp16_t *) (src0_d + i1*src0_o);
        ggml_fp16_t * src1_p = (ggml_fp16_t *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_erf_f16(nc, (ggml_fp16_t *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_erf(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_geglu_erf_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_geglu_erf_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_geglu_quick

static void ggml_compute_forward_geglu_quick_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const bool use_opt96 = ggml_glu_opt96_use(params, dst);
    GGML_UNUSED(use_opt96);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

#if defined(__AVX512F__) && defined(__AVX512DQ__)
        if (use_opt96) {
            ggml_geglu_quick_row_avx512(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);
        } else
#endif
        {
            ggml_vec_geglu_quick_f32(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);
        }

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_quick_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_fp16_t * src0_p = (ggml_fp16_t *) (src0_d + i1*src0_o);
        ggml_fp16_t * src1_p = (ggml_fp16_t *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_quick_f16(nc, (ggml_fp16_t *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_quick(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_geglu_quick_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_geglu_quick_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_norm

#if defined(__AVX512F__)
// OPT-126: 4-way ZMM LayerNorm row: mean pass, centered variance pass, single write pass.
// Reads x fully before writing y, so dst==src0 (in-place) is safe. Masked tails.
static void ggml_layer_norm_row_avx512(const int64_t n, float * y, const float * x, const float eps) {
    __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    int64_t i = 0;
    for (; i + 63 < n; i += 64) {
        a0 = _mm512_add_ps(a0, _mm512_loadu_ps(x + i));
        a1 = _mm512_add_ps(a1, _mm512_loadu_ps(x + i + 16));
        a2 = _mm512_add_ps(a2, _mm512_loadu_ps(x + i + 32));
        a3 = _mm512_add_ps(a3, _mm512_loadu_ps(x + i + 48));
    }
    for (; i + 15 < n; i += 16) {
        a0 = _mm512_add_ps(a0, _mm512_loadu_ps(x + i));
    }
    if (i < n) {
        const __mmask16 m = (__mmask16) ((1u << (n - i)) - 1);
        a1 = _mm512_add_ps(a1, _mm512_maskz_loadu_ps(m, x + i));
    }
    const float mean = (float) (((double) _mm512_reduce_add_ps(_mm512_add_ps(a0, a1)) +
                                 (double) _mm512_reduce_add_ps(_mm512_add_ps(a2, a3))) / (double) n);
    const __m512 vm = _mm512_set1_ps(mean);
    a0 = _mm512_setzero_ps(); a1 = a0; a2 = a0; a3 = a0;
    i = 0;
    for (; i + 63 < n; i += 64) {
        const __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(x + i),      vm);
        const __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(x + i + 16), vm);
        const __m512 d2 = _mm512_sub_ps(_mm512_loadu_ps(x + i + 32), vm);
        const __m512 d3 = _mm512_sub_ps(_mm512_loadu_ps(x + i + 48), vm);
        a0 = _mm512_fmadd_ps(d0, d0, a0);
        a1 = _mm512_fmadd_ps(d1, d1, a1);
        a2 = _mm512_fmadd_ps(d2, d2, a2);
        a3 = _mm512_fmadd_ps(d3, d3, a3);
    }
    for (; i + 15 < n; i += 16) {
        const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(x + i), vm);
        a0 = _mm512_fmadd_ps(d, d, a0);
    }
    if (i < n) {
        const __mmask16 m = (__mmask16) ((1u << (n - i)) - 1);
        const __m512 d = _mm512_maskz_sub_ps(m, _mm512_maskz_loadu_ps(m, x + i), vm);
        a1 = _mm512_fmadd_ps(d, d, a1);
    }
    const double var = ((double) _mm512_reduce_add_ps(_mm512_add_ps(a0, a1)) +
                        (double) _mm512_reduce_add_ps(_mm512_add_ps(a2, a3))) / (double) n;
    const float scale = 1.0f/sqrtf((float) var + eps);
    const __m512 vs = _mm512_set1_ps(scale);
    i = 0;
    for (; i + 15 < n; i += 16) {
        _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(x + i), vm), vs));
    }
    if (i < n) {
        const __mmask16 m = (__mmask16) ((1u << (n - i)) - 1);
        _mm512_mask_storeu_ps(y + i, m, _mm512_mul_ps(_mm512_sub_ps(_mm512_maskz_loadu_ps(m, x + i), vm), vs));
    }
}
#endif

static void ggml_compute_forward_norm_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));

    GGML_ASSERT(eps >= 0.0f);

#if defined(__AVX512F__)
    static std::atomic<int> opt126_cached{-1};
    const bool use_ln_zmm = !params->use_ref && ne00 >= 64 &&
        ggml_opt_enabled(opt126_cached, "GGML_CPU_LAYER_NORM_AVX512");
#endif

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                const char * x = (const char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;
                char * y = (char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3;

#if defined(__AVX512F__)
                if (use_ln_zmm && nb00 == sizeof(float) && nb0 == sizeof(float)) {
                    ggml_layer_norm_row_avx512(ne00, (float *) y, (const float *) x, eps);
                    continue;
                }
#endif
                if (nb00 == sizeof(float) && nb0 == sizeof(float)) {
                    const float * xf = (const float *) x;

                    float sum = 0.0;
                    ggml_vec_sum_f32(ne00, &sum, xf);
                    float mean = sum/ne00;

                    float * yf = (float *) y;
                    float variance = 0;

#ifdef GGML_USE_ACCELERATE
                    mean = -mean;
                    vDSP_vsadd(xf, 1, &mean, yf, 1, ne00);
                    vDSP_measqv(yf, 1, &variance, ne00);
#else
                    variance = ggml_vec_cvar_f32(ne00, yf, xf, mean);
#endif //GGML_USE_ACCELERATE

                    const float scale = 1.0f/sqrtf(variance + eps);
                    ggml_vec_scale_f32(ne00, yf, scale);
                } else {
                    float sum = 0.0;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        sum += *(const float *) (x + i00*nb00);
                    }
                    const float mean = sum/ne00;

                    float variance = 0.0f;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        const float v = *(const float *) (x + i00*nb00) - mean;
                        *(float *) (y + i00*nb0) = v;
                        variance += v * v;
                    }
                    variance /= ne00;

                    const float scale = 1.0f/sqrtf(variance + eps);
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        *(float *) (y + i00*nb0) *= scale;
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_norm(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_norm_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_group_rms_norm

// fusion kinds that can be combined with the rms_norm computation in a single pass.
// extend this enum when adding new fused variants (e.g. FUSE_ADD, FUSE_MUL_ADD, ...).
// OPT-31b: env-gated GGML_CPU_FUSE_EXPF_AVX512=1 (default OFF) AVX-512 sigmoid in fused RMS_NORM*MUL*SIGMOID*MUL.
static bool ggml_cpu_fuse_expf_avx512_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_FUSE_EXPF_AVX512");
        v = (e && atoi(e) != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

// OPT-76: GGML_CPU_RMS_NORM_ZMM=1 enables explicit AVX-512 sum-of-squares/scale in the
// standalone RMS_NORM row loop (NONE/MUL). Products are rounded in FP32 like the scalar path and
// accumulated in FP64, so output matches the default path (bit-exact in /tmp/opt76_bench).
static bool ggml_cpu_rms_norm_zmm_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_RMS_NORM_ZMM");
        v = (e && atoi(e) != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

enum ggml_rms_norm_fuse_op {
    GGML_RMS_NORM_FUSE_OP_NONE,
    GGML_RMS_NORM_FUSE_OP_MUL,
    GGML_RMS_NORM_FUSE_OP_MUL_SIGMOID_MUL,
    GGML_RMS_NORM_FUSE_OP_MUL_SILU_MUL,   // OPT-204
};

template <ggml_rms_norm_fuse_op FUSE_OP>
static void ggml_compute_forward_rms_norm_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst_rms_norm,
        ggml_tensor * dst_fused = nullptr,
        const ggml_tensor * gate_z = nullptr,
        ggml_tensor * dst_gated = nullptr) {

    const ggml_tensor * src0 = dst_rms_norm->src[0];
    const ggml_tensor * src1 = nullptr;
    ggml_tensor       * dst  = dst_rms_norm;

    if constexpr (FUSE_OP == GGML_RMS_NORM_FUSE_OP_MUL) {
        src1 = (dst_fused->src[0] == dst_rms_norm) ? dst_fused->src[1] : dst_fused->src[0];
        dst  = dst_fused;
    } else if constexpr (FUSE_OP == GGML_RMS_NORM_FUSE_OP_MUL_SIGMOID_MUL || FUSE_OP == GGML_RMS_NORM_FUSE_OP_MUL_SILU_MUL) {
        src1 = (dst_fused->src[0] == dst_rms_norm) ? dst_fused->src[1] : dst_fused->src[0];
        dst  = dst_gated;
    }

    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    GGML_ASSERT(src0->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_BINARY_OP_LOCALS

    float eps;
    memcpy(&eps, dst_rms_norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    // Flatten (ne01, ne02, ne03) across threads so shapes with ne01==1, ne02>>1 (e.g. Q38FN indexer
    // [128, 1, N] / QK-norm) parallelize across all threads with contiguous cache-line ranges (bit-identical).
    const int64_t nr  = ne01 * ne02 * ne03;
    const int64_t ne01_ne02 = ne01 * ne02;

#if defined(__AVX512F__)
    // DS41F #35h: K-split wide RMS_NORM (e.g. hc_mixes 20480x4) across all nth cores with AVX-512 FP64 reduction.
    if constexpr (FUSE_OP != GGML_RMS_NORM_FUSE_OP_MUL_SIGMOID_MUL && FUSE_OP != GGML_RMS_NORM_FUSE_OP_MUL_SILU_MUL)
    if (!params->use_ref && ne00 >= 4096 && nr > 0 && nr <= 16 && nth >= 2 * nr &&
            params->wdata != nullptr && params->wsize >= (size_t) nth * sizeof(double)) {
        const int64_t k_splits = nth / nr;
        const int64_t n_active = nr * k_splits;
        double * partials = (double *) params->wdata;
        if (ith < n_active) {
            const int64_t ir  = ith / k_splits;
            const int64_t ks  = ith % k_splits;
            const int64_t i03 = ir / ne01_ne02;
            const int64_t rem = ir - i03 * ne01_ne02;
            const int64_t i02 = rem / ne01;
            const int64_t i01 = rem - i02 * ne01;
            const float * x = (const float *) ((const char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);

            const int64_t k0 = (ne00 * ks) / k_splits;
            const int64_t k1 = (ne00 * (ks + 1)) / k_splits;
            __m512d vsum0 = _mm512_setzero_pd();
            __m512d vsum1 = _mm512_setzero_pd();
            int64_t k = k0;
            for (; k + 15 < k1; k += 16) {
                __m256 lo = _mm256_loadu_ps(x + k);
                __m256 hi = _mm256_loadu_ps(x + k + 8);
                __m512d d0 = _mm512_cvtps_pd(lo);
                __m512d d1 = _mm512_cvtps_pd(hi);
                vsum0 = _mm512_fmadd_pd(d0, d0, vsum0);
                vsum1 = _mm512_fmadd_pd(d1, d1, vsum1);
            }
            double sum_local = _mm512_reduce_add_pd(_mm512_add_pd(vsum0, vsum1));
            for (; k < k1; ++k) {
                sum_local += (double) x[k] * (double) x[k];
            }
            partials[ith] = sum_local;
        }
        ggml_barrier(params->threadpool);
        if (ith < n_active) {
            const int64_t ir  = ith / k_splits;
            const int64_t ks  = ith % k_splits;
            const int64_t i03 = ir / ne01_ne02;
            const int64_t rem = ir - i03 * ne01_ne02;
            const int64_t i02 = rem / ne01;
            const int64_t i01 = rem - i02 * ne01;
            const float * x = (const float *) ((const char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
            float       * y = (float *)       ((char *)       dst->data  + i01*nb1  + i02*nb2  + i03*nb3);

            double sum = 0.0;
            for (int64_t s = 0; s < k_splits; ++s) {
                sum += partials[ir * k_splits + s];
            }
            const float mean  = (float) (sum / ne00);
            const float scale = 1.0f / sqrtf(mean + eps);
            assert(scale > 0.0f);

            const int64_t k0 = (ne00 * ks) / k_splits;
            const int64_t k1 = (ne00 * (ks + 1)) / k_splits;
            const __m512 vscale = _mm512_set1_ps(scale);
            if constexpr (FUSE_OP == GGML_RMS_NORM_FUSE_OP_MUL) {
                const int64_t i11 = i01 % ne11;
                const int64_t i12 = i02 % ne12;
                const int64_t i13 = i03 % ne13;
                const float * w = (const float *) ((const char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13);
                int64_t k = k0;
                for (; k + 15 < k1; k += 16) {
                    __m512 vx = _mm512_loadu_ps(x + k);
                    __m512 vw = _mm512_loadu_ps(w + k);
                    _mm512_storeu_ps(y + k, _mm512_mul_ps(_mm512_mul_ps(vx, vscale), vw));
                }
                for (; k < k1; ++k) {
                    y[k] = x[k] * scale * w[k];
                }
            } else {
                int64_t k = k0;
                for (; k + 15 < k1; k += 16) {
                    __m512 vx = _mm512_loadu_ps(x + k);
                    _mm512_storeu_ps(y + k, _mm512_mul_ps(vx, vscale));
                }
                for (; k < k1; ++k) {
                    y[k] = x[k] * scale;
                }
            }
        }
        return;
    }
#endif

    const int64_t ir0 = (nr * ith) / nth;
    const int64_t ir1 = (nr * (ith + 1)) / nth;
    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir / ne01_ne02;
        const int64_t rem = ir - i03 * ne01_ne02;
        const int64_t i02 = rem / ne01;
        const int64_t i01 = rem - i02 * ne01;
        const float * x = (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);

#if defined(__AVX512F__) && defined(__AVX512DQ__)
        if constexpr (FUSE_OP == GGML_RMS_NORM_FUSE_OP_NONE || FUSE_OP == GGML_RMS_NORM_FUSE_OP_MUL) {
            if (!params->use_ref && ggml_cpu_rms_norm_zmm_enabled()) {
                __m512d a0 = _mm512_setzero_pd(), a1 = a0, a2 = a0, a3 = a0;
                int64_t i = 0;
                for (; i + 32 <= ne00; i += 32) {
                    __m512 v = _mm512_loadu_ps(x + i);
                    __m512 u = _mm512_loadu_ps(x + i + 16);
                    v = _mm512_mul_ps(v, v);
                    u = _mm512_mul_ps(u, u);
                    a0 = _mm512_add_pd(a0, _mm512_cvtps_pd(_mm512_castps512_ps256(v)));
                    a1 = _mm512_add_pd(a1, _mm512_cvtps_pd(_mm512_extractf32x8_ps(v, 1)));
                    a2 = _mm512_add_pd(a2, _mm512_cvtps_pd(_mm512_castps512_ps256(u)));
                    a3 = _mm512_add_pd(a3, _mm512_cvtps_pd(_mm512_extractf32x8_ps(u, 1)));
                }
                for (; i + 8 <= ne00; i += 8) {
                    const __m256 q = _mm256_loadu_ps(x + i);
                    a0 = _mm512_add_pd(a0, _mm512_cvtps_pd(_mm256_mul_ps(q, q)));
                }
                ggml_float sum = _mm512_reduce_add_pd(_mm512_add_pd(_mm512_add_pd(a0, a1), _mm512_add_pd(a2, a3)));
                for (; i < ne00; ++i) {
                    sum += (ggml_float)(x[i] * x[i]);
                }
                const float mean  = sum/ne00;
                const float scale = 1.0f/sqrtf(mean + eps);
                assert(scale > 0.0f);
                float * y = (float *) ((char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3);
                const __m512 vs = _mm512_set1_ps(scale);
                int64_t k = 0;
                if constexpr (FUSE_OP == GGML_RMS_NORM_FUSE_OP_MUL) {
                    const float * w = (float *) ((char *) src1->data + (i01 % ne11)*nb11 + (i02 % ne12)*nb12 + (i03 % ne13)*nb13);
                    for (; k + 16 <= ne00; k += 16) {
                        _mm512_storeu_ps(y + k, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + k), vs), _mm512_loadu_ps(w + k)));
                    }
                    for (; k < ne00; ++k) {
                        y[k] = x[k] * scale * w[k];
                    }
                } else {
                    for (; k + 16 <= ne00; k += 16) {
                        _mm512_storeu_ps(y + k, _mm512_mul_ps(_mm512_loadu_ps(x + k), vs));
                    }
                    for (; k < ne00; ++k) {
                        y[k] = x[k] * scale;
                    }
                }
                continue;
            }
        }
#endif
        double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0, sum3 = 0.0;
        double sum4 = 0.0, sum5 = 0.0, sum6 = 0.0, sum7 = 0.0;
        int64_t i00 = 0;
        for (; i00 + 7 < ne00; i00 += 8) {
            sum0 += (double)(x[i00 + 0] * x[i00 + 0]);
            sum1 += (double)(x[i00 + 1] * x[i00 + 1]);
            sum2 += (double)(x[i00 + 2] * x[i00 + 2]);
            sum3 += (double)(x[i00 + 3] * x[i00 + 3]);
            sum4 += (double)(x[i00 + 4] * x[i00 + 4]);
            sum5 += (double)(x[i00 + 5] * x[i00 + 5]);
            sum6 += (double)(x[i00 + 6] * x[i00 + 6]);
            sum7 += (double)(x[i00 + 7] * x[i00 + 7]);
        }
        ggml_float sum = sum0;
        sum += sum1;
        sum += sum2;
        sum += sum3;
        sum += sum4;
        sum += sum5;
        sum += sum6;
        sum += sum7;
        for (; i00 < ne00; i00++) {
            sum += (ggml_float)(x[i00] * x[i00]);
        }

        const float mean  = sum/ne00;
        const float scale = 1.0f/sqrtf(mean + eps);

        // if you hit this, likely you got an inf somewhere earlier
        assert(scale > 0.0f);

        float * y = (float *) ((char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3);

        if constexpr (FUSE_OP == GGML_RMS_NORM_FUSE_OP_MUL) {
            const int64_t i11 = i01 % ne11;
            const int64_t i12 = i02 % ne12;
            const int64_t i13 = i03 % ne13;
            const float * w = (float *) ((char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13);

            for (int64_t i00 = 0; i00 < ne00; i00++) {
                y[i00] = x[i00] * scale * w[i00];
            }
        } else if constexpr (FUSE_OP == GGML_RMS_NORM_FUSE_OP_MUL_SIGMOID_MUL) {
            const int64_t i11 = i01 % ne11;
            const int64_t i12 = i02 % ne12;
            const int64_t i13 = i03 % ne13;
            const float * w = (float *) ((char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13);
            const float * z = (const float *) ((const char *) gate_z->data + i01*gate_z->nb[1] + i02*gate_z->nb[2] + i03*gate_z->nb[3]);

            int64_t i00 = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            if (ggml_cpu_fuse_expf_avx512_enabled()) {
                const __m512 vscale = _mm512_set1_ps(scale);
                for (; i00 + 16 <= ne00; i00 += 16) {
                    const __m512 nw = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i00), vscale), _mm512_loadu_ps(w + i00));
                    _mm512_storeu_ps(y + i00, _mm512_mul_ps(nw, ggml_v_sigmoid(_mm512_loadu_ps(z + i00))));
                }
            }
#endif
            for (; i00 < ne00; i00++) {
                const float norm_w = x[i00] * scale * w[i00];
                const float sig_z  = 1.0f / (1.0f + expf(-z[i00]));
                y[i00] = norm_w * sig_z;
            }
        } else if constexpr (FUSE_OP == GGML_RMS_NORM_FUSE_OP_MUL_SILU_MUL) {
            // OPT-204: y = (x*scale*w) * silu(z), single pass, z read once.
            const int64_t i11 = i01 % ne11;
            const int64_t i12 = i02 % ne12;
            const int64_t i13 = i03 % ne13;
            const float * w = (float *) ((char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13);
            const float * z = (const float *) ((const char *) gate_z->data + i01*gate_z->nb[1] + i02*gate_z->nb[2] + i03*gate_z->nb[3]);
            int64_t i00 = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            {
                const __m512 vscale = _mm512_set1_ps(scale);
                for (; i00 + 16 <= ne00; i00 += 16) {
                    const __m512 nw = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i00), vscale), _mm512_loadu_ps(w + i00));
                    _mm512_storeu_ps(y + i00, _mm512_mul_ps(nw, ggml_v_silu(_mm512_loadu_ps(z + i00))));
                }
            }
#endif
            for (; i00 < ne00; i00++) {
                y[i00] = (x[i00] * scale * w[i00]) * ggml_silu_f32(z[i00]);
            }
        } else {
            for (int64_t i00 = 0; i00 < ne00; i00++) {
                y[i00] = x[i00] * scale;
            }
        }
    }
}

void ggml_compute_forward_rms_norm(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rms_norm_f32<GGML_RMS_NORM_FUSE_OP_NONE>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// Fused RMS_NORM + MUL: computes dst = rms_norm(src0) * src1 in a single pass.
// This avoids materializing the intermediate rms_norm result in memory.
void ggml_compute_forward_rms_norm_mul_fused(
        const ggml_compute_params * params,
        ggml_tensor * dst_rms_norm,
        ggml_tensor * dst_mul) {

    GGML_ASSERT(dst_mul != nullptr);
    GGML_ASSERT(dst_mul->src[0] == dst_rms_norm || dst_mul->src[1] == dst_rms_norm);

    const ggml_tensor * src0 = dst_rms_norm->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rms_norm_f32<GGML_RMS_NORM_FUSE_OP_MUL>(params, dst_rms_norm, dst_mul);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// Wave15C: Fused RMS_NORM + MUL(w) + SIGMOID(z) + MUL (Q38FN GDN build_norm_gated, 100% bit-exact).
void ggml_compute_forward_rms_norm_mul_sigmoid_mul_fused(
        const ggml_compute_params * params,
        ggml_tensor * dst_rms_norm,
        ggml_tensor * dst_mul_w,
        const ggml_tensor * gate_z,
        ggml_tensor * dst_mul_g) {

    GGML_ASSERT(dst_mul_w != nullptr && gate_z != nullptr && dst_mul_g != nullptr);
    GGML_ASSERT(dst_mul_w->src[0] == dst_rms_norm || dst_mul_w->src[1] == dst_rms_norm);

    const ggml_tensor * src0 = dst_rms_norm->src[0];
    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rms_norm_f32<GGML_RMS_NORM_FUSE_OP_MUL_SIGMOID_MUL>(
                    params, dst_rms_norm, dst_mul_w, gate_z, dst_mul_g);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// OPT-204: Fused RMS_NORM + MUL(w) + SILU(z) + MUL (Qwen3.5/3.8 GDN build_norm_gated).
void ggml_compute_forward_rms_norm_mul_silu_mul_fused(
        const ggml_compute_params * params,
        ggml_tensor * dst_rms_norm,
        ggml_tensor * dst_mul_w,
        const ggml_tensor * gate_z,
        ggml_tensor * dst_mul_g) {
    GGML_ASSERT(dst_mul_w != nullptr && gate_z != nullptr && dst_mul_g != nullptr);
    GGML_ASSERT(dst_mul_w->src[0] == dst_rms_norm || dst_mul_w->src[1] == dst_rms_norm);
    GGML_ASSERT(dst_rms_norm->src[0]->type == GGML_TYPE_F32);
    ggml_compute_forward_rms_norm_f32<GGML_RMS_NORM_FUSE_OP_MUL_SILU_MUL>(
        params, dst_rms_norm, dst_mul_w, gate_z, dst_mul_g);
}

// OPT-29: fused multi-output residual ADD(a, b) -> RMS_NORM(add) -> [MUL(gamma)].
// add is still materialized (residual skip), rms is never written (dst = mul), or dst = rms when mul == nullptr.
// Reproduces ggml_compute_forward_rms_norm_f32 bit-for-bit: same K-split predicate/order (AVX-512 FP64 FMA of
// exact float squares, per-split partials summed in order) and same row-path 8-lane (double)(x*x) accumulation.
// a/b/add/dst are contiguous F32 with identical shapes; gamma (if any) is a contiguous [ne0] F32 row.
void ggml_compute_forward_add_rms_norm_mul_fused(
        const ggml_compute_params * params,
        ggml_tensor * dst_add,
        ggml_tensor * dst_rms_norm,
        ggml_tensor * dst_mul) {

    const ggml_tensor * srca = dst_add->src[0];
    const ggml_tensor * srcb = dst_add->src[1];
    const ggml_tensor * gamma = nullptr;
    ggml_tensor       * dst   = dst_rms_norm;
    if (dst_mul != nullptr) {
        gamma = (dst_mul->src[0] == dst_rms_norm) ? dst_mul->src[1] : dst_mul->src[0];
        dst   = dst_mul;
    }
    GGML_ASSERT(dst_rms_norm->src[0] == dst_add);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t ne00 = dst_add->ne[0];
    const int64_t nr   = ggml_nrows(dst_add);

    float eps;
    memcpy(&eps, dst_rms_norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const float * A = (const float *) srca->data;
    const float * B = (const float *) srcb->data;
    float       * S = (float *) dst_add->data;
    float       * Y = (float *) dst->data;
    const float * W = gamma ? (const float *) gamma->data : nullptr;

#if defined(__AVX512F__)
    if (!params->use_ref && ne00 >= 4096 && nr > 0 && nr <= 16 && nth >= 2 * nr &&
            params->wdata != nullptr && params->wsize >= (size_t) nth * sizeof(double)) {
        const int64_t k_splits = nth / nr;
        const int64_t n_active = nr * k_splits;
        double * partials = (double *) params->wdata;
        if (ith < n_active) {
            const int64_t ir = ith / k_splits;
            const int64_t ks = ith % k_splits;
            const float * a = A + ir * ne00;
            const float * b = B + ir * ne00;
            float       * s = S + ir * ne00;
            const int64_t k0 = (ne00 * ks) / k_splits;
            const int64_t k1 = (ne00 * (ks + 1)) / k_splits;
            __m512d vsum0 = _mm512_setzero_pd();
            __m512d vsum1 = _mm512_setzero_pd();
            int64_t k = k0;
            for (; k + 15 < k1; k += 16) {
                const __m256 lo = _mm256_add_ps(_mm256_loadu_ps(a + k),     _mm256_loadu_ps(b + k));
                const __m256 hi = _mm256_add_ps(_mm256_loadu_ps(a + k + 8), _mm256_loadu_ps(b + k + 8));
                _mm256_storeu_ps(s + k,     lo);
                _mm256_storeu_ps(s + k + 8, hi);
                const __m512d d0 = _mm512_cvtps_pd(lo);
                const __m512d d1 = _mm512_cvtps_pd(hi);
                vsum0 = _mm512_fmadd_pd(d0, d0, vsum0);
                vsum1 = _mm512_fmadd_pd(d1, d1, vsum1);
            }
            double sum_local = _mm512_reduce_add_pd(_mm512_add_pd(vsum0, vsum1));
            for (; k < k1; ++k) {
                const float x = a[k] + b[k];
                s[k] = x;
                sum_local += (double) x * (double) x;
            }
            partials[ith] = sum_local;
        }
        ggml_barrier(params->threadpool);
        if (ith < n_active) {
            const int64_t ir = ith / k_splits;
            const int64_t ks = ith % k_splits;
            const float * x = S + ir * ne00;
            float       * y = Y + ir * ne00;
            double sum = 0.0;
            for (int64_t sp = 0; sp < k_splits; ++sp) {
                sum += partials[ir * k_splits + sp];
            }
            const float mean  = (float) (sum / ne00);
            const float scale = 1.0f / sqrtf(mean + eps);
            assert(scale > 0.0f);
            const int64_t k0 = (ne00 * ks) / k_splits;
            const int64_t k1 = (ne00 * (ks + 1)) / k_splits;
            const __m512 vscale = _mm512_set1_ps(scale);
            int64_t k = k0;
            if (W) {
                for (; k + 15 < k1; k += 16) {
                    const __m512 vx = _mm512_loadu_ps(x + k);
                    _mm512_storeu_ps(y + k, _mm512_mul_ps(_mm512_mul_ps(vx, vscale), _mm512_loadu_ps(W + k)));
                }
                for (; k < k1; ++k) {
                    y[k] = x[k] * scale * W[k];
                }
            } else {
                for (; k + 15 < k1; k += 16) {
                    _mm512_storeu_ps(y + k, _mm512_mul_ps(_mm512_loadu_ps(x + k), vscale));
                }
                for (; k < k1; ++k) {
                    y[k] = x[k] * scale;
                }
            }
        }
        return;
    }
#endif

    // row-parallel: 0 internal barriers; per-row arithmetic identical to the rms_norm_f32 row path.
    const int64_t ir0 = (nr * ith) / nth;
    const int64_t ir1 = (nr * (ith + 1)) / nth;
    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const float * a = A + ir * ne00;
        const float * b = B + ir * ne00;
        float       * x = S + ir * ne00;
        float       * y = Y + ir * ne00;

        // lane j of the 8 FP64 accumulators == sum<j> of rms_norm_f32 (elements i00 + j, in order).
        double lane[8] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
        int64_t i00 = 0;
#if defined(__AVX512F__)
        {
            __m512d acc = _mm512_setzero_pd();
            for (; i00 + 15 < ne00; i00 += 16) {
                const __m256 lo = _mm256_add_ps(_mm256_loadu_ps(a + i00),     _mm256_loadu_ps(b + i00));
                const __m256 hi = _mm256_add_ps(_mm256_loadu_ps(a + i00 + 8), _mm256_loadu_ps(b + i00 + 8));
                _mm256_storeu_ps(x + i00,     lo);
                _mm256_storeu_ps(x + i00 + 8, hi);
                acc = _mm512_add_pd(acc, _mm512_cvtps_pd(_mm256_mul_ps(lo, lo)));
                acc = _mm512_add_pd(acc, _mm512_cvtps_pd(_mm256_mul_ps(hi, hi)));
            }
            _mm512_storeu_pd(lane, acc);
        }
#endif
        for (; i00 + 7 < ne00; i00 += 8) {
            for (int j = 0; j < 8; ++j) {
                const float v = a[i00 + j] + b[i00 + j];
                x[i00 + j] = v;
                lane[j] += (double)(v * v);
            }
        }
        ggml_float sum = lane[0];
        sum += lane[1];
        sum += lane[2];
        sum += lane[3];
        sum += lane[4];
        sum += lane[5];
        sum += lane[6];
        sum += lane[7];
        for (; i00 < ne00; i00++) {
            const float v = a[i00] + b[i00];
            x[i00] = v;
            sum += (ggml_float)(v * v);
        }

        const float mean  = sum/ne00;
        const float scale = 1.0f/sqrtf(mean + eps);
        assert(scale > 0.0f);

        int64_t k = 0;
#if defined(__AVX512F__)
        {
            const __m512 vscale = _mm512_set1_ps(scale);
            if (W) {
                for (; k + 15 < ne00; k += 16) {
                    _mm512_storeu_ps(y + k, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + k), vscale), _mm512_loadu_ps(W + k)));
                }
            } else {
                for (; k + 15 < ne00; k += 16) {
                    _mm512_storeu_ps(y + k, _mm512_mul_ps(_mm512_loadu_ps(x + k), vscale));
                }
            }
        }
#endif
        if (W) {
            for (; k < ne00; k++) {
                y[k] = x[k] * scale * W[k];
            }
        } else {
            for (; k < ne00; k++) {
                y[k] = x[k] * scale;
            }
        }
    }
}

// Wave 17B: Pure-CPU Inkling-2-Mini clip() fusion:
//   [MUL(x, scale)] -> SQR -> SUM_ROWS -> SQRT -> SCALE(s, b) -> FILL(thr) -> DIV -> CLAMP(cmin, cmax) -> MUL(cur, clamp)
// Eliminates 7-8 OMP barriers per call (~960 barriers/tok across 48 looped layer visits).
void ggml_compute_forward_ink2_clip_fused(
        const ggml_compute_params * params,
        const ggml_tensor * src_x,
        const ggml_tensor * src_scale,
        ggml_tensor * dst,
        float scale_s,
        float scale_b,
        float thr,
        float cmin,
        float cmax) {

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t ne0 = dst->ne[0];
    const int64_t ne1 = dst->ne[1];
    const int64_t ne2 = dst->ne[2];
    const int64_t ne3 = dst->ne[3];
    const int64_t nrows = ne1 * ne2 * ne3;

    const size_t nb01 = src_x->nb[1], nb02 = src_x->nb[2], nb03 = src_x->nb[3];
    const size_t nb1  = dst->nb[1],   nb2  = dst->nb[2],   nb3  = dst->nb[3];

    for (int64_t r = ith; r < nrows; r += nth) {
        const int64_t i3  = r / (ne2 * ne1);
        const int64_t rem = r - i3 * ne2 * ne1;
        const int64_t i2  = rem / ne1;
        const int64_t i1  = rem - i2 * ne1;

        const float * x_ptr = (const float *) ((const char *) src_x->data + i3 * nb03 + i2 * nb02 + i1 * nb01);
        float       * y_ptr = (float *)       ((char *)       dst->data   + i3 * nb3  + i2 * nb2  + i1 * nb1);
        const float * s_ptr = nullptr;
        if (src_scale != nullptr) {
            const int64_t s3 = i3 % src_scale->ne[3];
            const int64_t s2 = i2 % src_scale->ne[2];
            const int64_t s1 = i1 % src_scale->ne[1];
            s_ptr = (const float *) ((const char *) src_scale->data + s3 * src_scale->nb[3] + s2 * src_scale->nb[2] + s1 * src_scale->nb[1]);
        }

        float sum_sq = 0.0f;
#if defined(__AVX512F__)
        if (ne0 <= 128 && (ne0 & 15) == 0) {
            const int nvec = (int) (ne0 >> 4);
            __m512 tv[8];
            __m512 vsum = _mm512_setzero_ps();
            if (s_ptr != nullptr) {
                for (int v = 0; v < nvec; ++v) {
                    __m512 t = _mm512_mul_ps(_mm512_loadu_ps(x_ptr + v * 16), _mm512_loadu_ps(s_ptr + v * 16));
                    tv[v] = t;
                    vsum = _mm512_fmadd_ps(t, t, vsum);
                }
            } else {
                for (int v = 0; v < nvec; ++v) {
                    __m512 t = _mm512_loadu_ps(x_ptr + v * 16);
                    tv[v] = t;
                    vsum = _mm512_fmadd_ps(t, t, vsum);
                }
            }
            sum_sq = _mm512_reduce_add_ps(vsum);
            float f = thr / (sqrtf(sum_sq) * scale_s + scale_b);
            if (f > cmax) f = cmax;
            if (f < cmin) f = cmin;
            const __m512 vf = _mm512_set1_ps(f);
            for (int v = 0; v < nvec; ++v) {
                _mm512_storeu_ps(y_ptr + v * 16, _mm512_mul_ps(tv[v], vf));
            }
            continue;
        }
        {
            __m512 vsum = _mm512_setzero_ps();
            int64_t i = 0;
            if (s_ptr != nullptr) {
                for (; i + 15 < ne0; i += 16) {
                    __m512 t = _mm512_mul_ps(_mm512_loadu_ps(x_ptr + i), _mm512_loadu_ps(s_ptr + i));
                    vsum = _mm512_fmadd_ps(t, t, vsum);
                }
                sum_sq = _mm512_reduce_add_ps(vsum);
                for (; i < ne0; ++i) {
                    const float t = x_ptr[i] * s_ptr[i];
                    sum_sq += t * t;
                }
            } else {
                for (; i + 15 < ne0; i += 16) {
                    __m512 t = _mm512_loadu_ps(x_ptr + i);
                    vsum = _mm512_fmadd_ps(t, t, vsum);
                }
                sum_sq = _mm512_reduce_add_ps(vsum);
                for (; i < ne0; ++i) {
                    const float t = x_ptr[i];
                    sum_sq += t * t;
                }
            }
            float f = thr / (sqrtf(sum_sq) * scale_s + scale_b);
            if (f > cmax) f = cmax;
            if (f < cmin) f = cmin;
            const __m512 vf = _mm512_set1_ps(f);
            i = 0;
            if (s_ptr != nullptr) {
                for (; i + 15 < ne0; i += 16) {
                    __m512 t = _mm512_mul_ps(_mm512_loadu_ps(x_ptr + i), _mm512_loadu_ps(s_ptr + i));
                    _mm512_storeu_ps(y_ptr + i, _mm512_mul_ps(t, vf));
                }
                for (; i < ne0; ++i) y_ptr[i] = (x_ptr[i] * s_ptr[i]) * f;
            } else {
                for (; i + 15 < ne0; i += 16) {
                    _mm512_storeu_ps(y_ptr + i, _mm512_mul_ps(_mm512_loadu_ps(x_ptr + i), vf));
                }
                for (; i < ne0; ++i) y_ptr[i] = x_ptr[i] * f;
            }
        }
#else
        if (s_ptr != nullptr) {
            for (int64_t i = 0; i < ne0; ++i) { const float t = x_ptr[i] * s_ptr[i]; sum_sq += t * t; }
        } else {
            for (int64_t i = 0; i < ne0; ++i) { const float t = x_ptr[i]; sum_sq += t * t; }
        }
        float f = thr / (sqrtf(sum_sq) * scale_s + scale_b);
        if (f > cmax) f = cmax;
        if (f < cmin) f = cmin;
        if (s_ptr != nullptr) {
            for (int64_t i = 0; i < ne0; ++i) y_ptr[i] = (x_ptr[i] * s_ptr[i]) * f;
        } else {
            for (int64_t i = 0; i < ne0; ++i) y_ptr[i] = x_ptr[i] * f;
        }
#endif
    }
}

// Wave 17B: Pure-CPU Inkling-2-Mini LLM_FFN_SITU fusion:
//   CONT(view_g) -> SCALE(1/b) -> TANH -> SCALE(b) -> SIGMOID -> MUL -> [VIEW] -> CONT(view_u) -> SCALE(1/lb) -> TANH -> SCALE(lb) -> MUL
// Reads strided gate/up views directly (eliminating 2 CONT copies + 10 OMP barriers per layer = 480 barriers/tok).
void ggml_compute_forward_ink2_situ_fused(
        const ggml_compute_params * params,
        const ggml_tensor * view_g,
        const ggml_tensor * view_u,
        ggml_tensor * dst,
        float inv_b,
        float b,
        float inv_lb,
        float lb) {

    const int64_t ne0 = dst->ne[0];
    const int64_t ne1 = dst->ne[1];
    const int64_t ne2 = dst->ne[2];
    const int64_t nrows = ggml_nrows(dst);
    const ggml_rowcol_split split = get_rowcol_split(params, nrows, ne0, sizeof(float));

#if defined(__AVX512F__) && defined(__AVX512DQ__)
    const __m512 v_inv_b  = _mm512_set1_ps(inv_b);
    const __m512 v_b      = _mm512_set1_ps(b);
    const __m512 v_inv_lb = _mm512_set1_ps(inv_lb);
    const __m512 v_lb     = _mm512_set1_ps(lb);
#endif
    for (int64_t t = split.t0; t < split.t1; ++t) {
        int64_t ir, c0, c1;
        split.unpack(t, ne0, ir, c0, c1);
        if (c0 >= c1) continue;

        const int64_t i3  = ir / (ne2 * ne1);
        const int64_t rem = ir - i3 * ne2 * ne1;
        const int64_t i2  = rem / ne1;
        const int64_t i1  = rem - i2 * ne1;

        const float * g_ptr = (const float *) ((const char *) view_g->data + i3 * view_g->nb[3] + i2 * view_g->nb[2] + i1 * view_g->nb[1]);
        const float * u_ptr = (const float *) ((const char *) view_u->data + i3 * view_u->nb[3] + i2 * view_u->nb[2] + i1 * view_u->nb[1]);
        float       * y_ptr = (float *)       ((char *)       dst->data    + i3 * dst->nb[3]    + i2 * dst->nb[2]    + i1 * dst->nb[1]);

        int64_t i = c0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
        for (; i + 15 < c1; i += 16) {
            const __m512 g   = _mm512_loadu_ps(g_ptr + i);
            const __m512 u   = _mm512_loadu_ps(u_ptr + i);
            const __m512 act = _mm512_mul_ps(_mm512_mul_ps(ggml_v_tanh(_mm512_mul_ps(g, v_inv_b)), v_b), ggml_v_sigmoid(g));
            const __m512 upv = _mm512_mul_ps(ggml_v_tanh(_mm512_mul_ps(u, v_inv_lb)), v_lb);
            _mm512_storeu_ps(y_ptr + i, _mm512_mul_ps(act, upv));
        }
#endif
        for (; i < c1; ++i) {
            const float g   = g_ptr[i];
            const float u   = u_ptr[i];
            const float act = (tanhf(g * inv_b) * b) * (1.0f / (1.0f + expf(-g)));
            const float upv = tanhf(u * inv_lb) * lb;
            y_ptr[i] = act * upv;
        }
    }
}

// Wave 17B: Pure-CPU Inkling-2-Mini control() RMS_NORM(cur) + RMS_NORM(msg) + CONCAT(dim=0) fusion.
// Parallelizes across 2*nrows half-rows so even nt=1 runs both RMS norms concurrently on 2 threads (-192 barriers/tok).
void ggml_compute_forward_rms_norm_concat2_fused(
        const ggml_compute_params * params,
        const ggml_tensor * rms0,
        const ggml_tensor * rms1,
        ggml_tensor * dst) {

    const ggml_tensor * x0 = rms0->src[0];
    const ggml_tensor * x1 = rms1->src[0];

    float eps0 = 0.0f, eps1 = 0.0f;
    memcpy(&eps0, rms0->op_params, sizeof(float));
    memcpy(&eps1, rms1->op_params, sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t ne0_a = x0->ne[0];
    const int64_t ne0_b = x1->ne[0];
    const int64_t ne1   = dst->ne[1];
    const int64_t ne2   = dst->ne[2];
    const int64_t nrows = ggml_nrows(dst);
    const int64_t total_tasks = 2 * nrows;

    for (int64_t task = ith; task < total_tasks; task += nth) {
        const int64_t ir   = task >> 1;
        const int     half = (int) (task & 1);
        const int64_t i3   = ir / (ne2 * ne1);
        const int64_t rem  = ir - i3 * ne2 * ne1;
        const int64_t i2   = rem / ne1;
        const int64_t i1   = rem - i2 * ne1;

        const ggml_tensor * x = (half == 0) ? x0 : x1;
        const int64_t ne0     = (half == 0) ? ne0_a : ne0_b;
        const float eps       = (half == 0) ? eps0 : eps1;
        const float * x_ptr   = (const float *) ((const char *) x->data + i3 * x->nb[3] + i2 * x->nb[2] + i1 * x->nb[1]);
        float       * y_ptr   = (float *)       ((char *) dst->data + i3 * dst->nb[3] + i2 * dst->nb[2] + i1 * dst->nb[1]) + (half == 0 ? 0 : ne0_a);

        ggml_float sum_sq = 0.0;
        {
            float s_f32 = 0.0f;
            ggml_vec_dot_f32((int) ne0, &s_f32, 0, x_ptr, 0, x_ptr, 0, 1);
            sum_sq = (ggml_float) s_f32;
        }
        const float mean  = (float) (sum_sq / ne0);
        const float scale = 1.0f / sqrtf(mean + eps);
        int64_t i = 0;
#if defined(__AVX512F__)
        const __m512 vscale = _mm512_set1_ps(scale);
        for (; i + 15 < ne0; i += 16) {
            _mm512_storeu_ps(y_ptr + i, _mm512_mul_ps(_mm512_loadu_ps(x_ptr + i), vscale));
        }
#endif
        for (; i < ne0; ++i) {
            y_ptr[i] = x_ptr[i] * scale;
        }
    }
}

// Wave 18B: Pure-CPU Inkling-2-Mini control() tail fusion:
//   UNARY(TANH, raw) -> MUL(tanh, x) -> SUB(acc_src, mul) [is_sub=1] or ADD(acc_src, mul) [is_sub=0]
void ggml_compute_forward_ink2_tanh_mul_addsub_fused(
        const ggml_compute_params * params,
        const ggml_tensor * raw,
        const ggml_tensor * x,
        const ggml_tensor * acc_src,
        ggml_tensor * dst,
        int is_sub) {

    const int64_t N    = ggml_nelements(dst);
    const int64_t nchk = (N + 15) / 16;
    const int64_t per  = (nchk + params->nth - 1) / params->nth;
    const int64_t i0   = MIN(N, per * params->ith * 16);
    const int64_t i1   = MIN(N, (per * params->ith + per) * 16);

    const float * rp = (const float *) raw->data;
    const float * xp = (const float *) x->data;
    const float * ap = (const float *) acc_src->data;
    float       * yp = (float *)       dst->data;

    int64_t i = i0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (is_sub) {
        for (; i + 15 < i1; i += 16) {
            const __m512 t = ggml_v_tanh(_mm512_loadu_ps(rp + i));
            const __m512 a = _mm512_loadu_ps(ap + i);
            const __m512 v = _mm512_loadu_ps(xp + i);
            _mm512_storeu_ps(yp + i, _mm512_fnmadd_ps(t, v, a));
        }
    } else {
        for (; i + 15 < i1; i += 16) {
            const __m512 t = ggml_v_tanh(_mm512_loadu_ps(rp + i));
            const __m512 a = _mm512_loadu_ps(ap + i);
            const __m512 v = _mm512_loadu_ps(xp + i);
            _mm512_storeu_ps(yp + i, _mm512_fmadd_ps(t, v, a));
        }
    }
#endif
    if (is_sub) {
        for (; i < i1; ++i) yp[i] = ap[i] - tanhf(rp[i]) * xp[i];
    } else {
        for (; i < i1; ++i) yp[i] = ap[i] + tanhf(rp[i]) * xp[i];
    }
}

// Wave 18B: Pure-CPU ADD(a, b) -> SCALE(s, bias) fusion (-192 barriers/tok on Inkling-2-Mini convolve()).
void ggml_compute_forward_add_scale_fused(
        const ggml_compute_params * params,
        const ggml_tensor * a,
        const ggml_tensor * b,
        ggml_tensor * dst,
        float s,
        float bias) {

    const int64_t N    = ggml_nelements(dst);
    const int64_t nchk = (N + 15) / 16;
    const int64_t per  = (nchk + params->nth - 1) / params->nth;
    const int64_t i0   = MIN(N, per * params->ith * 16);
    const int64_t i1   = MIN(N, (per * params->ith + per) * 16);

    const float * ap = (const float *) a->data;
    const float * bp = (const float *) b->data;
    float       * yp = (float *)       dst->data;

    int64_t i = i0;
#if defined(__AVX512F__)
    const __m512 vs = _mm512_set1_ps(s);
    if (bias == 0.0f) {
        for (; i + 15 < i1; i += 16) {
            _mm512_storeu_ps(yp + i, _mm512_mul_ps(_mm512_add_ps(_mm512_loadu_ps(ap + i), _mm512_loadu_ps(bp + i)), vs));
        }
    } else {
        const __m512 vb = _mm512_set1_ps(bias);
        for (; i + 15 < i1; i += 16) {
            _mm512_storeu_ps(yp + i, _mm512_fmadd_ps(_mm512_add_ps(_mm512_loadu_ps(ap + i), _mm512_loadu_ps(bp + i)), vs, vb));
        }
    }
#endif
    for (; i < i1; ++i) {
        yp[i] = (ap[i] + bp[i]) * s + bias;
    }
}

// Wave 18B: Pure-CPU Inkling-2-Mini mix() CONCAT(dim=1) chain -> RMS_NORM fusion (~700-1000 barriers/tok + zero copies).
void ggml_compute_forward_concat_dim1_rms_norm_fused(
        const ggml_compute_params * params,
        const ggml_tensor * const * srcs,
        int n_srcs,
        ggml_tensor * dst,
        float eps) {

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t ne0   = dst->ne[0];
    const int64_t ne2   = dst->ne[2];
    const int64_t total = (int64_t) n_srcs * ne2;

    for (int64_t r = ith; r < total; r += nth) {
        const int64_t i2 = r / n_srcs;
        const int     i1 = (int) (r - i2 * n_srcs);
        const ggml_tensor * s = srcs[i1];
        const float * x_ptr = (const float *) ((const char *) s->data   + i2 * s->nb[2]);
        float       * y_ptr = (float *)       ((char *)       dst->data + i2 * dst->nb[2] + (size_t) i1 * dst->nb[1]);

        float s_f32 = 0.0f;
        ggml_vec_dot_f32((int) ne0, &s_f32, 0, x_ptr, 0, x_ptr, 0, 1);
        const float mean  = (float) ((ggml_float) s_f32 / ne0);
        const float scale = 1.0f / sqrtf(mean + eps);
        int64_t i = 0;
#if defined(__AVX512F__)
        const __m512 vscale = _mm512_set1_ps(scale);
        for (; i + 15 < ne0; i += 16) {
            _mm512_storeu_ps(y_ptr + i, _mm512_mul_ps(_mm512_loadu_ps(x_ptr + i), vscale));
        }
#endif
        for (; i < ne0; ++i) {
            y_ptr[i] = x_ptr[i] * scale;
        }
    }
}

// Wave 19A: Pure-CPU Q38FN GDN gate 3-op AVX-512 fusion:
//   ADD(alpha, ssm_dt) -> SOFTPLUS -> MUL(ssm_a)
// Eliminates 2 barriers/layer (72 barriers/eval across 36 GDN layers) and vectorizes scalar log1p(exp(x)).
void ggml_compute_forward_gdn_gate_fused(
        const ggml_compute_params * params,
        const ggml_tensor * src_a,
        const ggml_tensor * src_b,
        const ggml_tensor * src_w,
        ggml_tensor * dst) {

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t ne0   = dst->ne[0];
    const int64_t nrows = ggml_nrows(dst);
    const bool b_1d = (src_b->ne[1] == 1 && src_b->ne[2] == 1 && src_b->ne[3] == 1);
    const bool w_1d = (src_w->ne[1] == 1 && src_w->ne[2] == 1 && src_w->ne[3] == 1);

    const float * a_base = (const float *) src_a->data;
    const float * b_base = (const float *) src_b->data;
    const float * w_base = (const float *) src_w->data;
    float       * d_base = (float *)       dst->data;

    auto run_range = [&](const float * ap, const float * bp, const float * wp, float * dp, int64_t i0, int64_t i1) {
        int64_t i = i0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
        const __m512 vzero = _mm512_setzero_ps();
        const __m512 vtwo  = _mm512_set1_ps(2.0f);
        const __m512 vone  = _mm512_set1_ps(1.0f);
        const __m512 vc3   = _mm512_set1_ps(1.0f / 3.0f);
        const __m512 vc5   = _mm512_set1_ps(1.0f / 5.0f);
        const __m512 vc7   = _mm512_set1_ps(1.0f / 7.0f);
        const __m512 vc9   = _mm512_set1_ps(1.0f / 9.0f);
        const __m512 vc11  = _mm512_set1_ps(1.0f / 11.0f);
        const __m512 vabs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
        const __m512 vneg_zero = _mm512_set1_ps(-0.0f);
        for (; i + 16 <= i1; i += 16) {
            const __m512 vx = _mm512_add_ps(_mm512_loadu_ps(ap + i), _mm512_loadu_ps(bp + i));
            const __m512 vw = _mm512_loadu_ps(wp + i);
            // softplus(x) = max(x, 0) + log1p(exp(-|x|))
            const __m512 vax   = _mm512_and_ps(vx, vabs_mask);
            const __m512 vnax  = _mm512_xor_ps(vax, vneg_zero);
            const __m512 vu    = ggml_v_expf(vnax); // in [0, 1]
            const __m512 vz    = _mm512_div_ps(vu, _mm512_add_ps(vtwo, vu)); // in [0, 1/3]
            const __m512 vz2   = _mm512_mul_ps(vz, vz);
            __m512 vp = _mm512_fmadd_ps(vz2, vc11, vc9);
            vp = _mm512_fmadd_ps(vz2, vp, vc7);
            vp = _mm512_fmadd_ps(vz2, vp, vc5);
            vp = _mm512_fmadd_ps(vz2, vp, vc3);
            vp = _mm512_fmadd_ps(vz2, vp, vone);
            const __m512 vlog1p = _mm512_mul_ps(_mm512_mul_ps(vtwo, vz), vp);
            const __m512 vsp    = _mm512_add_ps(_mm512_max_ps(vx, vzero), vlog1p);
            _mm512_storeu_ps(dp + i, _mm512_mul_ps(vsp, vw));
        }
#endif
        for (; i < i1; ++i) {
            const float x = ap[i] + bp[i];
            const float sp = (x > 20.0f) ? x : logf(1.0f + expf(x));
            dp[i] = sp * wp[i];
        }
    };

    if (nrows == 1) {
        if (ne0 < 32) {
            if (ith == 0) {
                run_range(a_base, b_base, w_base, d_base, 0, ne0);
            }
            return;
        }
        const int64_t n16 = (ne0 + 15) / 16;
        const int64_t i0  = std::min(ne0, ((n16 * ith) / nth) * 16);
        const int64_t i1  = std::min(ne0, ((n16 * (ith + 1)) / nth) * 16);
        if (i0 < i1) {
            run_range(a_base, b_base, w_base, d_base, i0, i1);
        }
        return;
    }

    const int64_t r0 = (nrows * ith) / nth;
    const int64_t r1 = (nrows * (ith + 1)) / nth;
    for (int64_t r = r0; r < r1; ++r) {
        const size_t off = (size_t) r * (size_t) ne0;
        const float * ap = a_base + off;
        const float * bp = b_1d ? b_base : (b_base + off);
        const float * wp = w_1d ? w_base : (w_base + off);
        float       * dp = d_base + off;
        run_range(ap, bp, wp, dp, 0, ne0);
    }
}

// Wave 19B: Pure-CPU DS41 29-node candidate-mask block-8 max-pool fusion:
//   CONT(VIEW_0(s)) + 7x {CONT(VIEW_j(s)), SUB, RELU, ADD}  for contiguous s[8, N] -> dst[1, N]
// Eliminates 28 barriers + 8 strided copies + 21 intermediate passes per call.
void ggml_compute_forward_block8_maxpool_fused(
        const ggml_compute_params * params,
        const ggml_tensor * src,
        ggml_tensor * dst) {

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t N = src->ne[1] * src->ne[2] * src->ne[3];
    const int64_t n0 = (N * ith) / nth;
    const int64_t n1 = (N * (ith + 1)) / nth;
    if (n0 >= n1) {
        return;
    }

    const float * sp = (const float *) src->data;
    float       * dp = (float *)       dst->data;

    int64_t i = n0;
#if defined(__AVX512F__)
    for (; i + 2 <= n1; i += 2) {
        __m512 v = _mm512_loadu_ps(sp + i * 8);
        v = _mm512_max_ps(v, _mm512_permute_ps(v, 0x4E));
        v = _mm512_max_ps(v, _mm512_permute_ps(v, 0xB1));
        v = _mm512_max_ps(v, _mm512_shuffle_f32x4(v, v, 0xB1));
        dp[i + 0] = _mm_cvtss_f32(_mm512_castps512_ps128(v));
        dp[i + 1] = _mm_cvtss_f32(_mm512_extractf32x4_ps(v, 2));
    }
#endif
    for (; i < n1; ++i) {
        const float * p = sp + i * 8;
        float m = p[0];
        for (int j = 1; j < 8; ++j) {
            if (p[j] > m) {
                m = p[j];
            }
        }
        dp[i] = m;
    }
}

// Wave 20B: Pure-CPU Q38FN GDN build_conv_state_at multi-slot scatter fusion:
//   n_slots x { CONT(VIEW_3D(conv_input, state_cols, channels, n_seqs, offs_s)), CPY(cont, dst_s) }
// Scatters all rollback slots directly from conv_input into conv_states_all in one parallel pass.
void ggml_compute_forward_gdn_conv_scatter_fused(
        const ggml_compute_params * params,
        const ggml_tensor * conv_input,
        int64_t state_cols,
        const size_t * src_offs,
        ggml_tensor * const * dsts,
        int n_slots) {

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t channels = conv_input->ne[1];
    const int64_t n_seqs   = conv_input->ne[2];
    const int64_t total    = channels * n_seqs;

    const int64_t r0 = (total * ith) / nth;
    const int64_t r1 = (total * (ith + 1)) / nth;
    if (r0 >= r1) {
        return;
    }

    const size_t nb1 = conv_input->nb[1];
    const size_t nb2 = conv_input->nb[2];
    const char * src_base = (const char *) conv_input->data;
    const size_t copy_bytes = (size_t) state_cols * sizeof(float);

    for (int s = 0; s < n_slots; ++s) {
        const char * slot_src = src_base + src_offs[s];
        char       * slot_dst = (char *) dsts[s]->data;
        const size_t dst_nb1  = dsts[s]->nb[1];
        for (int64_t r = r0; r < r1; ++r) {
            const int64_t seq = r / channels;
            const int64_t ch  = r - seq * channels;
            const char * sp = slot_src + (size_t) seq * nb2 + (size_t) ch * nb1;
            char       * dp = slot_dst + (size_t) seq * dst_nb1 + (size_t) ch * copy_bytes;
            if (state_cols == 3) {
                const float * sf = (const float *) sp;
                float       * df = (float *)       dp;
                df[0] = sf[0];
                df[1] = sf[1];
                df[2] = sf[2];
            } else {
                memcpy(dp, sp, copy_bytes);
            }
        }
    }
}

// Wave 20C: Pure-CPU Q38FN shared-expert broadcast gate + residual add fusion:
//   SIGMOID(z [1, T, ...]) -> MUL(a [D, T, ...], sig) -> ADD(b [D, T, ...], mul)
// Computes dst[r, i] = b[r, i] + a[r, i] * sigmoid(z[r]) in one AVX-512 FMA pass.
void ggml_compute_forward_shexp_gate_add_fused(
        const ggml_compute_params * params,
        const ggml_tensor * src_z,
        const ggml_tensor * src_a,
        const ggml_tensor * src_b,
        ggml_tensor * dst) {

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t ne0   = dst->ne[0];
    const int64_t nrows = ggml_nrows(dst);
    const float * zp = (const float *) src_z->data;
    const float * ap = (const float *) src_a->data;
    const float * bp = (const float *) src_b->data;
    float       * dp = (float *)       dst->data;

    const int64_t total_chunks = (nrows * ((ne0 + 15) / 16));
    if (nrows >= nth) {
        const int64_t r0 = (nrows * ith) / nth;
        const int64_t r1 = (nrows * (ith + 1)) / nth;
        for (int64_t r = r0; r < r1; ++r) {
            const float g = 1.0f / (1.0f + expf(-zp[r]));
            const size_t off = (size_t) r * (size_t) ne0;
            const float * ar = ap + off;
            const float * br = bp + off;
            float       * dr = dp + off;
            int64_t i = 0;
#if defined(__AVX512F__)
            const __m512 vg = _mm512_set1_ps(g);
            for (; i + 16 <= ne0; i += 16) {
                _mm512_storeu_ps(dr + i, _mm512_fmadd_ps(_mm512_loadu_ps(ar + i), vg, _mm512_loadu_ps(br + i)));
            }
#endif
            for (; i < ne0; ++i) {
                dr[i] = br[i] + ar[i] * g;
            }
        }
        return;
    }

    const int64_t c0 = (total_chunks * ith) / nth;
    const int64_t c1 = (total_chunks * (ith + 1)) / nth;
    const int64_t chunks_per_row = (ne0 + 15) / 16;
    for (int64_t c = c0; c < c1; ) {
        const int64_t r   = c / chunks_per_row;
        const int64_t ci0 = c - r * chunks_per_row;
        const int64_t ci1 = std::min(chunks_per_row, ci0 + (c1 - c));
        const int64_t i0  = ci0 * 16;
        const int64_t i1  = std::min(ne0, ci1 * 16);
        const float g = 1.0f / (1.0f + expf(-zp[r]));
        const size_t off = (size_t) r * (size_t) ne0;
        const float * ar = ap + off;
        const float * br = bp + off;
        float       * dr = dp + off;
        int64_t i = i0;
#if defined(__AVX512F__)
        const __m512 vg = _mm512_set1_ps(g);
        for (; i + 16 <= i1; i += 16) {
            _mm512_storeu_ps(dr + i, _mm512_fmadd_ps(_mm512_loadu_ps(ar + i), vg, _mm512_loadu_ps(br + i)));
        }
#endif
        for (; i < i1; ++i) {
            dr[i] = br[i] + ar[i] * g;
        }
        c += (ci1 - ci0);
    }
}

// Wave 20D: Pure-CPU Q38FN QSA indexer r-way member mean pooling fusion:
//   CONT(VIEW_0(members)) + (r-1)x { CONT(VIEW_i(members)), ADD } + SCALE(1/r)
// For contiguous members [D, r, n_rc, n_stream] -> dst [D, n_rc, n_stream].
void ggml_compute_forward_qsa_idxk_pool_fused(
        const ggml_compute_params * params,
        const ggml_tensor * members,
        ggml_tensor * dst,
        int r,
        float scale) {

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t D = members->ne[0];
    const int64_t N = members->ne[2] * members->ne[3];
    const int64_t n0 = (N * ith) / nth;
    const int64_t n1 = (N * (ith + 1)) / nth;
    if (n0 >= n1) {
        return;
    }

    const float * mp = (const float *) members->data;
    float       * dp = (float *)       dst->data;
    const int64_t block_stride = (int64_t) r * D;

    for (int64_t b = n0; b < n1; ++b) {
        const float * base = mp + b * block_stride;
        float       * out  = dp + b * D;
        int64_t i = 0;
#if defined(__AVX512F__)
        const __m512 vscale = _mm512_set1_ps(scale);
        for (; i + 16 <= D; i += 16) {
            __m512 acc = _mm512_loadu_ps(base + i);
            for (int k = 1; k < r; ++k) {
                acc = _mm512_add_ps(acc, _mm512_loadu_ps(base + k * D + i));
            }
            _mm512_storeu_ps(out + i, _mm512_mul_ps(acc, vscale));
        }
#endif
        for (; i < D; ++i) {
            float acc = base[i];
            for (int k = 1; k < r; ++k) {
                acc += base[k * D + i];
            }
            out[i] = acc * scale;
        }
    }
}

// Wave 21A (GGML_CPU_DS41_MOE_ROUTE_FUSE): Pure-CPU DS41 SQRT_SOFTPLUS 12-13 op MoE routing fusion:
//   SOFTPLUS(logits) -> SQRT -> [RESHAPE] -> [ADD(bias)] -> ARGSORT(DESC) -> VIEW(K) -> GET_ROWS ->
//   [RESHAPE] -> SUM_ROWS -> CLAMP/SCALE -> DIV -> [RESHAPE] -> [SCALE(w_scale)]
// Writes top-K expert indices into ids_dst and normalized/scaled weights into w_dst in one pass.
// OPT-36 (GGML_CPU_DS41_MOE_ROUTE_AVX512=1, default OFF): AVX-512 softplus+sqrt (OPT-31b kernel, x > 20 -> x)
// 16 lanes at a time + scalar tail, and insertion top-K (K <= 16) with identical DESC/index-ascending tie order.
static bool ggml_ds41_moe_route_avx512_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_DS41_MOE_ROUTE_AVX512");
        v = (e && strcmp(e, "1") == 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

#if defined(__AVX512F__) && defined(__AVX512DQ__)
static void ggml_ds41_route_probs_avx512(const int64_t E, const float * lp, const float * bias, float * probs, float * sel) {
    const __m512 vzero = _mm512_setzero_ps(), vtwo = _mm512_set1_ps(2.0f), vone = _mm512_set1_ps(1.0f);
    const __m512 c3 = _mm512_set1_ps(1.0f/3), c5 = _mm512_set1_ps(1.0f/5), c7 = _mm512_set1_ps(1.0f/7);
    const __m512 c9 = _mm512_set1_ps(1.0f/9), c11 = _mm512_set1_ps(1.0f/11), c20 = _mm512_set1_ps(20.0f);
    int64_t e = 0;
    for (; e + 16 <= E; e += 16) {
        const __m512 vx = _mm512_loadu_ps(lp + e);
        const __m512 vu = ggml_v_expf(_mm512_sub_ps(vzero, _mm512_abs_ps(vx)));
        const __m512 vz = _mm512_div_ps(vu, _mm512_add_ps(vtwo, vu));
        const __m512 z2 = _mm512_mul_ps(vz, vz);
        __m512 p = _mm512_fmadd_ps(z2, c11, c9);
        p = _mm512_fmadd_ps(z2, p, c7);
        p = _mm512_fmadd_ps(z2, p, c5);
        p = _mm512_fmadd_ps(z2, p, c3);
        p = _mm512_fmadd_ps(z2, p, vone);
        __m512 sp = _mm512_add_ps(_mm512_max_ps(vx, vzero), _mm512_mul_ps(_mm512_mul_ps(vtwo, vz), p));
        sp = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(vx, c20, _CMP_GT_OQ), sp, vx);
        const __m512 pr = _mm512_sqrt_ps(sp);
        _mm512_storeu_ps(probs + e, pr);
        _mm512_storeu_ps(sel + e, bias ? _mm512_add_ps(pr, _mm512_loadu_ps(bias + e)) : pr);
    }
    for (; e < E; ++e) {
        const float x  = lp[e];
        const float pr = sqrtf((x > 20.0f) ? x : logf(1.0f + expf(x)));
        probs[e] = pr;
        sel[e]   = bias ? (pr + bias[e]) : pr;
    }
}
#endif

void ggml_compute_forward_ds41_moe_route_fused(
        const ggml_compute_params * params,
        const ggml_tensor * logits,
        const ggml_tensor * bias,
        ggml_tensor * ids_dst,
        ggml_tensor * w_dst,
        int clamp_mode,
        float clamp_min,
        float clamp_max,
        float eps_scale,
        float w_scale) {

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t E = logits->ne[0];
    const int64_t T = logits->ne[1] * logits->ne[2] * logits->ne[3];
    const int64_t K = ids_dst->ne[0];

    const float * log_base  = (const float *) logits->data;
    const float * bias_base = bias ? (const float *) bias->data : nullptr;

    float   probs[1024];
    float   sel[1024];
    int32_t idx[1024];

#if defined(__AVX512F__) && defined(__AVX512DQ__)
    const bool route_avx512 = ggml_ds41_moe_route_avx512_enabled();
#else
    const bool route_avx512 = false;
#endif

    for (int64_t t = ith; t < T; t += nth) {
        const float * lp = log_base + (size_t) t * (size_t) E;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
        if (route_avx512 && K <= 16 && K <= E) {
            ggml_ds41_route_probs_avx512(E, lp, bias_base, probs, sel);
            // insertion top-K: scan ascending e, insert after all entries with value >= v
            // (== partial_sort with sel DESC, index ASC tie-break)
            float   tv[16];
            int64_t cnt = 0;
            for (int64_t e = 0; e < E; ++e) {
                const float v = sel[e];
                if (cnt == K && !(v > tv[K - 1])) {
                    continue;
                }
                int64_t j = cnt < K ? cnt++ : K - 1;
                while (j > 0 && tv[j - 1] < v) {
                    tv[j] = tv[j - 1]; idx[j] = idx[j - 1]; --j;
                }
                tv[j] = v; idx[j] = (int32_t) e;
            }
        } else
#endif
        {
        for (int64_t e = 0; e < E; ++e) {
            const float x  = lp[e];
            const float sp = (x > 20.0f) ? x : logf(1.0f + expf(x));
            const float pr = sqrtf(sp);
            probs[e] = pr;
            sel[e]   = bias_base ? (pr + bias_base[e]) : pr;
            idx[e]   = (int32_t) e;
        }

        // Exact match to GGML_SORT_ORDER_DESC (descending by sel[a] > sel[b], stable tie-break by index)
        auto cmp_desc = [&](int32_t a, int32_t b) {
            if (sel[a] != sel[b]) {
                return sel[a] > sel[b];
            }
            return a < b;
        };
        if (K < E) {
            std::partial_sort(idx, idx + K, idx + E, cmp_desc);
        } else {
            std::sort(idx, idx + E, cmp_desc);
        }
        }

        int32_t * id_out = (int32_t *) ((char *) ids_dst->data + (size_t) t * ids_dst->nb[1]);
        float wsum = 0.0f;
        for (int64_t j = 0; j < K; ++j) {
            id_out[j] = idx[j];
            wsum += probs[idx[j]];
        }

        float denom = wsum;
        if (clamp_mode == 1) {
            if (denom < clamp_min) denom = clamp_min;
            if (denom > clamp_max) denom = clamp_max;
        } else if (clamp_mode == 2) {
            denom = denom + eps_scale;
        }

        const size_t w_stride = (w_dst->ne[0] == 1 && w_dst->ne[1] == K) ? w_dst->nb[2] : w_dst->nb[1];
        float * w_out = (float *) ((char *) w_dst->data + (size_t) t * w_stride);
        for (int64_t j = 0; j < K; ++j) {
            w_out[j] = (probs[idx[j]] / denom) * w_scale;
        }
    }
}

static void ggml_compute_forward_rms_norm_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0]; // gradients from forward pass output
    const ggml_tensor * src1 = dst->src[1]; // src1 from forward pass

    GGML_ASSERT(ggml_are_same_shape(src0, dst) && ggml_are_same_shape(src0, src1));

    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_BINARY_OP_LOCALS

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));

    // TODO: optimize
    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                // src1 is same shape as src0 => same indices
                const int64_t i11 = i01;
                const int64_t i12 = i02;
                const int64_t i13 = i03;

                const float * dz = (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
                const float * x  = (float *) ((char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13);

                ggml_float sum_xx  = 0.0;
                ggml_float sum_xdz = 0.0;

                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    sum_xx  += (ggml_float)(x[i00] * x[i00]);
                    sum_xdz += (ggml_float)(x[i00] * dz[i00]);
                }

                //const float mean     = (float)(sum_xx)/ne00;
                const float mean_eps = (float)(sum_xx)/ne00 + eps;
                const float sum_eps  = (float)(sum_xx) + eps*ne00;
                //const float mean_xdz = (float)(sum_xdz)/ne00;
                // we could cache rms from forward pass to improve performance.
                // to do this implement ggml_rms and compose ggml_rms_norm using ggml_rms.
                //const float rms      = sqrtf(mean_eps);
                const float rrms     = 1.0f / sqrtf(mean_eps);
                //const float scale    = -rrms/(ne00 * mean_eps); // -1/(n*rms**3)

                {
                    // z = rms_norm(x)
                    //
                    // rms_norm(src1) =
                    //     scale(
                    //         src1,
                    //         div(
                    //             1,
                    //             sqrt(
                    //                 add(
                    //                     scale(
                    //                         sum(
                    //                             sqr(
                    //                                 src1)),
                    //                         (1.0/N)),
                    //                     eps))));

                    // postorder:
                    // ## op    args         grad
                    // 00 param src1         grad[#00]
                    // 01 const 1
                    // 02 sqr   (#00)        grad[#02]
                    // 03 sum   (#02)        grad[#03]
                    // 04 const 1/N
                    // 05 scale (#03, #04)   grad[#05]
                    // 06 const eps
                    // 07 add   (#05, #06)   grad[#07]
                    // 08 sqrt  (#07)        grad[#08]
                    // 09 div   (#01,#08)    grad[#09]
                    // 10 scale (#00,#09)    grad[#10]
                    //
                    // backward pass, given grad[#10]
                    // #10: scale
                    // grad[#00] += scale(grad[#10],#09)
                    // grad[#09] += sum(mul(grad[#10],#00))
                    // #09: div
                    // grad[#08] += neg(mul(grad[#09], div(#09,#08)))
                    // #08: sqrt
                    // grad[#07] += mul(grad[#08], div(0.5, #08))
                    // #07: add
                    // grad[#05] += grad[#07]
                    // #05: scale
                    // grad[#03] += scale(grad[#05],#04)
                    // #03: sum
                    // grad[#02] += repeat(grad[#03], #02)
                    // #02:
                    // grad[#00] += scale(mul(#00, grad[#02]), 2.0)
                    //
                    // substitute and simplify:
                    // grad[#00] = scale(grad(#10), #09) + scale(mul(#00, grad[#02]), 2.0)
                    // grad[#02] = repeat(grad[#03], #02)
                    // grad[#02] = repeat(scale(grad[#05],#04), #02)
                    // grad[#02] = repeat(scale(grad[#07],#04), #02)
                    // grad[#02] = repeat(scale(mul(grad[#08], div(0.5, #08)),#04), #02)
                    // grad[#02] = repeat(scale(mul(neg(mul(grad[#09], div(#09,#08))), div(0.5, #08)),#04), #02)
                    // grad[#02] = repeat(scale(mul(neg(mul(sum(mul(grad[#10],#00)), div(#09,#08))), div(0.5, #08)),#04), #02)
                    // grad[#02] = repeat(-(sum(mul(grad[#10],#00)) * div(#09,#08) * div(0.5, #08) * (1/N)), #02)
                    // grad[#02] = repeat(-(sum(mul(grad[#10],#00)) * div(div(#01,#08),#08) * div(0.5, #08) * (1/N)), #02)
                    // grad[#02] = repeat(-(sum(mul(grad[#10],#00)) * div(1,#08*#08) * div(0.5, #08) * (1/N)), #02)
                    // grad[#02] = repeat(-(sum(mul(grad[#10],#00)) * div(1,#07) * div(0.5, #08) * (1/N)), #02)
                    // grad[#00] = scale(grad(#10), #09) + scale(mul(#00, grad[#02]), 2.0)
                    // grad[#00] = scale(grad(#10), #09) + scale(mul(#00, repeat(-(sum(mul(grad[#10],#00)) * div(1,#07) * div(0.5, #08) * (1/N)), #02)), 2.0)
                    // grad[#00] = scale(grad(#10), #09) + scale(scale(#00, -(sum(mul(grad[#10],#00)) * div(1,#07) * div(0.5, #08) * (1/N))), 2.0)
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, -(sum(mul(grad[#10],#00)) * div(1,#07) * div(1,#08) * (1/N)))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(1,#07*#08) * (-1/N))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(1,#07*#08) * (-1/N))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(1,mean_eps*rms) * (-1/N))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(-1,rms*N*mean_eps))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(-1,rms*N*(sum_xx/N+eps)))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(-1,rms*N*sum_xx+rms*N*eps))
                    // grad[#00] = scale(dz, rrms) + scale(x, sum(mul(dz,x)) * div(-1,rms*N*mean_eps))
                    // grad[#00] = scale(dz, rrms) + scale(x, sum_xdz * div(-1,rms*N*mean_eps))
                    // a = b*c + d*e
                    // a = b*c*f/f + d*e*f/f
                    // a = (b*c*f + d*e*f)*(1/f)
                    // a = (b*c*(1/c) + d*e*(1/c))*(1/(1/c))
                    // a = (b + d*e/c)*c
                    // b = dz, c = rrms, d = x, e = sum_xdz * div(-1,rms*N*mean_eps)
                    // a = (dz + x*sum_xdz * div(-1,rms*N*mean_eps)/rrms)*rrms
                    // a = (dz + x*sum_xdz * div(-1,rms*N*mean_eps)*rms)*rrms
                    // a = (dz + x*sum_xdz * div(-rms,rms*N*mean_eps))*rrms
                    // a = (dz + x*sum_xdz * div(-1,N*mean_eps))*rrms
                    // a = (dz + x*div(-sum_xdz,N*mean_eps))*rrms
                    // a = (dz + x*div(-mean_xdz,mean_eps))*rrms
                    // grad[#00] = scale(dz + scale(x, div(-mean_xdz,mean_eps)),rrms)
                    // grad[#00] = scale(dz + scale(x, -mean_xdz/mean_eps),rrms)
                    // dx = scale(dz + scale(x, -mean_xdz/mean_eps),rrms)
                }
                // dx = scale(dz + scale(x, -mean_xdz/mean_eps),rrms)
                // post-order:
                // dx := x
                // dx := scale(dx,-mean_xdz/mean_eps)
                // dx := add(dx, dz)
                // dx := scale(dx, rrms)
                float * dx = (float *) ((char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3);

                // dx[i00] = (dz + x*(-sum_xdz/sum_eps)) * rrms
                // note: https://github.com/ggml-org/ggml/issues/1491
                const float scale_x = (float) (-sum_xdz) / sum_eps;
                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    dx[i00] = (dz[i00] + x[i00] * scale_x) * rrms;
                }
            }
        }
    }
}

void ggml_compute_forward_rms_norm_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rms_norm_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_group_norm

static void ggml_compute_forward_group_norm_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    GGML_ASSERT(src0->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

#if defined(__AVX512F__) && defined(__AVX512DQ__)
    static std::atomic<int> cached{-1};
    const bool avx512 = ne00 >= 16 && !params->use_ref && ggml_opt_enabled(cached, "GGML_CPU_GROUP_NORM_AVX512");
#endif

    float eps;
    memcpy(&eps, dst->op_params + 1, sizeof(float));

    int n_channels = src0->ne[2];
    int n_groups = dst->op_params[0];
    int n_channels_per_group = (n_channels + n_groups - 1) / n_groups;
    for (int i = ith; i < n_groups; i += nth) {
        int start = i * n_channels_per_group;
        int end = start + n_channels_per_group;
        if (end > n_channels) {
            end = n_channels;
        }
        int step = end - start;

        for (int64_t i03 = 0; i03 < ne03; i03++) {
            ggml_float sum = 0.0;
            for (int64_t i02 = start; i02 < end; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    const float * x = (float *)((char *) src0->data + i01 * nb01 + i02 * nb02 + i03 * nb03);

                    ggml_float sumr = 0.0;
                    int64_t i00 = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                    if (avx512) {
                        __m512d lo = _mm512_setzero_pd(), hi = _mm512_setzero_pd();
                        for (; i00 + 16 <= ne00; i00 += 16) {
                            const __m512 v = _mm512_loadu_ps(x + i00);
                            lo = _mm512_add_pd(lo, _mm512_cvtps_pd(_mm512_castps512_ps256(v)));
                            hi = _mm512_add_pd(hi, _mm512_cvtps_pd(_mm512_extractf32x8_ps(v, 1)));
                        }
                        sumr = _mm512_reduce_add_pd(_mm512_add_pd(lo, hi));
                    }
#endif
                    for (; i00 < ne00; i00++) {
                        sumr += (ggml_float)x[i00];
                    }
                    sum += sumr;
                }
            }
            const float mean = sum / (ne00 * ne01 * step);

            ggml_float sum2 = 0.0;
            for (int64_t i02 = start; i02 < end; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    const float * x = (float *)((char *) src0->data + i01 * nb01 + i02 * nb02 + i03 * nb03);

                    float * y = (float *)((char *) dst->data + i01 * nb1 + i02 * nb2 + i03 * nb3);

                    ggml_float sumr = 0.0;
                    int64_t i00 = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                    if (avx512) {
                        __m512d lo = _mm512_setzero_pd(), hi = _mm512_setzero_pd();
                        const __m512 vm = _mm512_set1_ps(mean);
                        for (; i00 + 16 <= ne00; i00 += 16) {
                            const __m512 v = _mm512_sub_ps(_mm512_loadu_ps(x + i00), vm);
                            _mm512_storeu_ps(y + i00, v);
                            const __m512 sq = _mm512_mul_ps(v, v);
                            lo = _mm512_add_pd(lo, _mm512_cvtps_pd(_mm512_castps512_ps256(sq)));
                            hi = _mm512_add_pd(hi, _mm512_cvtps_pd(_mm512_extractf32x8_ps(sq, 1)));
                        }
                        sumr = _mm512_reduce_add_pd(_mm512_add_pd(lo, hi));
                    }
#endif
                    for (; i00 < ne00; i00++) {
                        float v = x[i00] - mean;
                        y[i00] = v;
                        sumr += (ggml_float)(v * v);
                    }
                    sum2 += sumr;
                }
            }
            const float variance = sum2 / (ne00 * ne01 * step);
            const float scale = 1.0f / sqrtf(variance + eps);

            for (int64_t i02 = start; i02 < end; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    float * y = (float *)((char *) dst->data + i01 * nb1 + i02 * nb2 + i03 * nb3);
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                    if (avx512) {
                        const __m512 vs = _mm512_set1_ps(scale);
                        int64_t i00 = 0;
                        for (; i00 + 16 <= ne00; i00 += 16) {
                            _mm512_storeu_ps(y + i00, _mm512_mul_ps(_mm512_loadu_ps(y + i00), vs));
                        }
                        for (; i00 < ne00; i00++) {
                            y[i00] *= scale;
                        }
                    } else
#endif
                    ggml_vec_scale_f32(ne00, y, scale);
                }
            }
        }
    }
}

void ggml_compute_forward_group_norm(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_group_norm_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_l2_norm

static void ggml_compute_forward_l2_norm_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));

    GGML_ASSERT(eps >= 0.0f);

    // Wave 18A: flatten (ne01*ne02*ne03) across threads + AVX-512 sum-of-squares + 1-pass scale (no memcpy).
    const int64_t nrows = ne01 * ne02 * ne03;
    const bool contig_x = (nb00 == sizeof(float) && nb0 == sizeof(float));
    for (int64_t r = ith; r < nrows; r += nth) {
        const int64_t i03 = r / (ne02 * ne01);
        const int64_t rem = r - i03 * ne02 * ne01;
        const int64_t i02 = rem / ne01;
        const int64_t i01 = rem - i02 * ne01;

        const char * x = (const char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;
        char       * y = (char *)       dst->data  + i01*nb1  + i02*nb2  + i03*nb3;

        if (contig_x) {
            const float * xf = (const float *) x;
            float       * yf = (float *) y;
            ggml_float sum = 0.0;
            int64_t i00 = 0;
#if defined(__AVX512F__)
            __m512 vsum = _mm512_setzero_ps();
            for (; i00 + 15 < ne00; i00 += 16) {
                const __m512 vx = _mm512_loadu_ps(xf + i00);
                vsum = _mm512_fmadd_ps(vx, vx, vsum);
            }
            sum = (ggml_float) _mm512_reduce_add_ps(vsum);
#endif
            for (; i00 < ne00; i00++) {
                const float xi = xf[i00];
                sum += (ggml_float)(xi * xi);
            }
            const float scale = 1.0f / fmaxf(sqrtf(sum), eps);
            i00 = 0;
#if defined(__AVX512F__)
            const __m512 vscale = _mm512_set1_ps(scale);
            for (; i00 + 15 < ne00; i00 += 16) {
                _mm512_storeu_ps(yf + i00, _mm512_mul_ps(_mm512_loadu_ps(xf + i00), vscale));
            }
#endif
            for (; i00 < ne00; i00++) {
                yf[i00] = xf[i00] * scale;
            }
        } else {
            ggml_float sum = 0.0;
            for (int64_t i00 = 0; i00 < ne00; i00++) {
                const float xi = *(const float *) (x + i00*nb00);
                sum += (ggml_float)(xi * xi);
            }
            const float scale = 1.0f / fmaxf(sqrtf(sum), eps);
            for (int64_t i00 = 0; i00 < ne00; i00++) {
                const float xi = *(const float *) (x + i00*nb00);
                *(float *) (y + i00*nb0) = xi * scale;
            }
        }
    }
}

void ggml_compute_forward_l2_norm(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_l2_norm_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_out_prod

static void ggml_compute_forward_out_prod_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne1 == ne10);
    GGML_ASSERT(ne2 == ne12);
    GGML_ASSERT(ne3 == ne13);

    GGML_ASSERT(ne2 % ne02 == 0);
    GGML_ASSERT(ne3 % ne03 == 0);

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == sizeof(float));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    // GGML_ASSERT(nb0 <= nb1);
    // GGML_ASSERT(nb1 <= nb2);
    // GGML_ASSERT(nb2 <= nb3);

    // nb01 >= nb00 - src0 is not transposed
    //   compute by src0 rows

    if (ith == 0) {
        ggml_vec_set_f32(ne0*ne1*ne2*ne3, (float *)dst->data, 0);
    }
    ggml_barrier(params->threadpool);

    // dst[:,:,:,:] = 0
    // for i2,i3:
    //   for i1:
    //     for i01:
    //       for i0:
    //         dst[i0,i1,i2,i3] += src0[i0,i01,i2,i3] * src1[i1,i01,i2,i3]

    // parallelize by last three dimensions

    // total rows in dst
    const int64_t nr = ne1*ne2*ne3;

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    // block-tiling attempt
    const int64_t blck_0 = MAX(GGML_VEC_MAD_UNROLL, 32);
    const int64_t blck_1 = 16;

    // dps == dst per src0, used for group query attention
    const int64_t dps2 = ne2 / ne02;
    const int64_t dps3 = ne3 / ne03;

    for (int64_t bir = ir0; bir < ir1; bir += blck_1) {
        const int64_t bir1 = MIN(bir + blck_1, ir1);
        for (int64_t bi01 = 0; bi01 < ne01; bi01 += blck_0) {
            const int64_t bne01 = MIN(bi01 + blck_0, ne01);
            for (int64_t ir = bir; ir < bir1; ++ir) {
                // dst indices
                const int64_t i3 = ir/(ne2*ne1);
                const int64_t i2 = (ir - i3*ne2*ne1)/ne1;
                const int64_t i1 = (ir - i3*ne2*ne1 - i2*ne1);

                const int64_t i02 = i2 / dps2;
                const int64_t i03 = i3 / dps3;

                //const int64_t i10 = i1;
                const int64_t i12 = i2;
                const int64_t i13 = i3;

#if GGML_VEC_MAD_UNROLL > 2
                const int64_t bne01_unroll = bne01 - (bne01 % GGML_VEC_MAD_UNROLL);
                for (int64_t i01 = bi01; i01 < bne01_unroll; i01 += GGML_VEC_MAD_UNROLL) {
                    const int64_t i11 = i01;

                    float * s0 = (float *) ((char *) src0->data + (          i01*nb01 + i02*nb02 + i03*nb03));
                    float * s1 = (float *) ((char *) src1->data + (i1*nb10 + i11*nb11 + i12*nb12 + i13*nb13));
                    float * d  = (float *) ((char *)  dst->data + (          i1*nb1   + i2*nb2   + i3*nb3));

                    ggml_vec_mad_f32_unroll(ne0, nb01, nb11, d, s0, s1);
                }
                for (int64_t i01 = bne01_unroll; i01 < bne01; ++i01) {
                    const int64_t i11 = i01;

                    float * s0 = (float *) ((char *) src0->data + (          i01*nb01 + i02*nb02 + i03*nb03));
                    float * s1 = (float *) ((char *) src1->data + (i1*nb10 + i11*nb11 + i12*nb12 + i13*nb13));
                    float * d  = (float *) ((char *)  dst->data + (          i1*nb1   + i2*nb2   + i3*nb3));

                    ggml_vec_mad_f32(ne0, d, s0, *s1);
                }
#else
                for (int64_t i01 = bi01; i01 < bne01; ++i01) {
                    const int64_t i11 = i01;

                    float * s0 = (float *) ((char *) src0->data + (          i01*nb01 + i02*nb02 + i03*nb03));
                    float * s1 = (float *) ((char *) src1->data + (i1*nb10 + i11*nb11 + i12*nb12 + i13*nb13));
                    float * d  = (float *) ((char *)  dst->data + (          i1*nb1 + i2*nb2 + i3*nb3));

                    ggml_vec_mad_f32(ne0, d, s0, *s1);
                }
#endif
            }
        }
    }
}

static void ggml_compute_forward_out_prod_q_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int ith = params->ith;
    const int nth = params->nth;

    const ggml_type type = src0->type;
    ggml_to_float_t const dequantize_row_q = ggml_get_type_traits(type)->to_float;

    GGML_ASSERT(ne02 == ne12);
    GGML_ASSERT(ne03 == ne13);
    GGML_ASSERT(ne2  == ne12);
    GGML_ASSERT(ne3  == ne13);

    // we don't support permuted src0 dim0
    GGML_ASSERT(nb00 == ggml_type_size(type));

    // dst dim0 cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    // GGML_ASSERT(nb0 <= nb1);
    // GGML_ASSERT(nb1 <= nb2);
    // GGML_ASSERT(nb2 <= nb3);

    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne1 == ne10);
    GGML_ASSERT(ne2 == ne02);
    GGML_ASSERT(ne3 == ne03);

    // nb01 >= nb00 - src0 is not transposed
    //   compute by src0 rows

    if (ith == 0) {
        ggml_vec_set_f32(ne0*ne1*ne2*ne3, (float *)dst->data, 0);
    }
    ggml_barrier(params->threadpool);

    // parallelize by last three dimensions

    // total rows in dst
    const int64_t nr = ne1*ne2*ne3;

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    // dst[:,:,:,:] = 0
    // for i2,i3:
    //   for i1:
    //     for i01:
    //       for i0:
    //         dst[i0,i1,i2,i3] += src0[i0,i01,i2,i3] * src1[i1,i01,i2,i3]

    float * wdata = (float *) params->wdata + (ne0 + CACHE_LINE_SIZE_F32) * ith;

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        // dst indices
        const int64_t i3 = ir/(ne2*ne1);
        const int64_t i2 = (ir - i3*ne2*ne1)/ne1;
        const int64_t i1 = (ir - i3*ne2*ne1 - i2*ne1);

        const int64_t i02 = i2;
        const int64_t i03 = i3;

        //const int64_t i10 = i1;
        const int64_t i12 = i2;
        const int64_t i13 = i3;

        for (int64_t i01 = 0; i01 < ne01; ++i01) {
            const int64_t i11 = i01;

            float * s0 = (float *) ((char *) src0->data + (          i01*nb01 + i02*nb02 + i03*nb03));
            float * s1 = (float *) ((char *) src1->data + (i1*nb10 + i11*nb11 + i12*nb12 + i13*nb13));
            float * d  = (float *) ((char *)  dst->data + (          i1*nb1 + i2*nb2 + i3*nb3));

            dequantize_row_q(s0, wdata, ne0);
            ggml_vec_mad_f32(ne0, d, wdata, *s1);
        }
    }
}

static void ggml_compute_forward_out_prod_f16_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_ASSERT(ne02 == ne12);
    GGML_ASSERT(ne03 == ne13);
    GGML_ASSERT(ne2  == ne12);
    GGML_ASSERT(ne3  == ne13);

    GGML_ASSERT(nb00 == sizeof(ggml_fp16_t));
    GGML_ASSERT(nb0  == sizeof(float));

    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne1 == ne10);
    GGML_ASSERT(ne2 == ne02);
    GGML_ASSERT(ne3 == ne03);

    if (ith == 0) {
        ggml_vec_set_f32(ne0*ne1*ne2*ne3, (float *)dst->data, 0);
    }
    ggml_barrier(params->threadpool);

    const int64_t nr = ne1*ne2*ne3;
    const int64_t dr = (nr + nth - 1)/nth;
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    float * wdata = (float *) params->wdata + (ne0 + CACHE_LINE_SIZE_F32) * ith;

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i3 = ir/(ne2*ne1);
        const int64_t i2 = (ir - i3*ne2*ne1)/ne1;
        const int64_t i1 = (ir - i3*ne2*ne1 - i2*ne1);

        const int64_t i02 = i2;
        const int64_t i03 = i3;

        const int64_t i12 = i2;
        const int64_t i13 = i3;

        float * d = (float *) ((char *) dst->data + (i1*nb1 + i2*nb2 + i3*nb3));

        for (int64_t i01 = 0; i01 < ne01; ++i01) {
            const int64_t i11 = i01;
            ggml_fp16_t * s0 = (ggml_fp16_t *) ((char *) src0->data + (i01*nb01 + i02*nb02 + i03*nb03));
            float * s1 = (float *) ((char *) src1->data + (i1*nb10 + i11*nb11 + i12*nb12 + i13*nb13));
            ggml_fp16_to_fp32_row(s0, wdata, ne0);
            ggml_vec_mad_f32(ne0, d, wdata, *s1);
        }
    }
}

void ggml_compute_forward_out_prod(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
            {
                ggml_compute_forward_out_prod_q_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_out_prod_f16_f32(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_out_prod_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_scale

static void ggml_compute_forward_scale_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    float s; // scale factor
    float b; // bias

    memcpy(&s, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&b, (float *) dst->op_params + 1, sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

#if defined(__AVX512F__) && !defined(GGML_USE_ACCELERATE)
    static std::atomic<int> scale_split{-1};
    const int64_t count = ggml_nelements(src0);
    if (b == 0.0f && count >= 4096 && ((uintptr_t) dst->data % 64) == 0 &&
        ggml_disjoint(src0, dst) && ggml_opt_enabled(scale_split, "GGML_CPU_SCALE_SPLIT")) {
        const int64_t blocks = (count + 15)/16;
        int64_t start = MIN(count, blocks*ith/nth*16);
        const int64_t end = MIN(count, blocks*(ith + 1)/nth*16);
        const float * x = (const float *) src0->data;
        float * y = (float *) dst->data;
        const __m512 factor = _mm512_set1_ps(s);
        for (; start + 16 <= end; start += 16) {
            _mm512_storeu_ps(y + start, _mm512_mul_ps(_mm512_loadu_ps(x + start), factor));
        }
        for (; start < end; ++start) y[start] = x[start]*s;
        return;
    }
#endif

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    const size_t nb01 = src0->nb[1];

    const size_t nb1 = dst->nb[1];

    if (b == 0.0f) {
        for (int i1 = ir0; i1 < ir1; i1++) {
            if (dst->data != src0->data) {
                // src0 is same shape as dst => same indices
                // TODO: add x parameter to ggml_vec_scale_f32 and remove this memcpy
                memcpy((char *)dst->data + i1*nb1, (char *)src0->data + i1*nb01, nc * sizeof(float));
            }
            ggml_vec_scale_f32(nc, (float *) ((char *) dst->data + i1*nb1), s);
        }
    } else {
        for (int i1 = ir0; i1 < ir1; i1++) {
            ggml_vec_mad1_f32(nc,
                (float *) ((char *) dst->data  + i1*nb1),
                (float *) ((char *) src0->data + i1*nb1),
                s, b);
        }
    }
}

void ggml_compute_forward_scale(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_scale_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_set

static void ggml_compute_forward_set_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(src0));

    // view src0 and dst with these strides and data offset inbytes during set
    // nb0 is implicitly element_size because src0 and dst are contiguous
    size_t nb1     = ((int32_t *) dst->op_params)[0];
    size_t nb2     = ((int32_t *) dst->op_params)[1];
    size_t nb3     = ((int32_t *) dst->op_params)[2];
    size_t offset  = ((int32_t *) dst->op_params)[3];
    bool   inplace = (bool) ((int32_t *) dst->op_params)[4];

    if (!inplace) {
        if (params->ith == 0) {
            // memcpy needs to be synchronized across threads to avoid race conditions.
            // => do it in INIT phase
            memcpy(
                ((char *)  dst->data),
                ((char *) src0->data),
                ggml_nbytes(dst));
        }
        ggml_barrier(params->threadpool);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr = ggml_nrows(src1);
    const int nc = src1->ne[0];

    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne)
    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb)

    // src0 and dst as viewed during set
    const size_t nb0 = ggml_element_size(src0);

    const int im0 = (ne10 == 0 ? 0 : ne10-1);
    const int im1 = (ne11 == 0 ? 0 : ne11-1);
    const int im2 = (ne12 == 0 ? 0 : ne12-1);
    const int im3 = (ne13 == 0 ? 0 : ne13-1);

    GGML_ASSERT(offset + im0*nb0  + im1*nb1  + im2*nb2  + im3*nb3  <= ggml_nbytes(dst));

    GGML_ASSERT(nb10 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are viewed with shape of src1 and offset
        // => same indices
        const int i3 = ir/(ne12*ne11);
        const int i2 = (ir - i3*ne12*ne11)/ne11;
        const int i1 = (ir - i3*ne12*ne11 - i2*ne11);

        ggml_vec_cpy_f32(nc,
                (float *) ((char *)  dst->data + i3*nb3  + i2*nb2  + i1*nb1  + offset),
                (float *) ((char *) src1->data + i3*nb13 + i2*nb12 + i1*nb11));
    }
}

static void ggml_compute_forward_set_i32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(src0));

    // view src0 and dst with these strides and data offset inbytes during set
    // nb0 is implicitly element_size because src0 and dst are contiguous
    size_t nb1     = ((int32_t *) dst->op_params)[0];
    size_t nb2     = ((int32_t *) dst->op_params)[1];
    size_t nb3     = ((int32_t *) dst->op_params)[2];
    size_t offset  = ((int32_t *) dst->op_params)[3];
    bool   inplace = (bool) ((int32_t *) dst->op_params)[4];

    if (!inplace) {
        if (params->ith == 0) {
            // memcpy needs to be synchronized across threads to avoid race conditions.
            // => do it in INIT phase
            memcpy(
                ((char *)  dst->data),
                ((char *) src0->data),
                ggml_nbytes(dst));
        }
        ggml_barrier(params->threadpool);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr = ggml_nrows(src1);
    const int nc = src1->ne[0];

    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne)
    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb)

    // src0 and dst as viewed during set
    const size_t nb0 = ggml_element_size(src0);

    const int im0 = (ne10 == 0 ? 0 : ne10-1);
    const int im1 = (ne11 == 0 ? 0 : ne11-1);
    const int im2 = (ne12 == 0 ? 0 : ne12-1);
    const int im3 = (ne13 == 0 ? 0 : ne13-1);

    GGML_ASSERT(offset + im0*nb0  + im1*nb1  + im2*nb2  + im3*nb3  <= ggml_nbytes(dst));

    GGML_ASSERT(nb10 == sizeof(int32_t));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are viewed with shape of src1 and offset
        // => same indices
        const int i3 = ir/(ne12*ne11);
        const int i2 = (ir - i3*ne12*ne11)/ne11;
        const int i1 = (ir - i3*ne12*ne11 - i2*ne11);

        ggml_vec_cpy_i32(nc,
                (int32_t *) ((char *)  dst->data + i3*nb3  + i2*nb2  + i1*nb1  + offset),
                (int32_t *) ((char *) src1->data + i3*nb13 + i2*nb12 + i1*nb11));
    }
}

void ggml_compute_forward_set(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_set_f32(params, dst);
            } break;
        case GGML_TYPE_I32:
            {
                ggml_compute_forward_set_i32(params, dst);
            } break;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_cpy

void ggml_compute_forward_cpy(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src = dst->src[0];
    static std::atomic<int> q8_split{-1};
    static std::atomic<int> f16_split{-1};
    if (src->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_Q8_0 &&
        ggml_opt_enabled(q8_split, "GGML_CPU_CPY_Q8_SPLIT") && ggml_nelements(src) > 0 &&
        src->nb[0] == sizeof(float) && ggml_is_contiguous(dst) && src->ne[0] % 32 == 0 &&
        ggml_regular_rows(src) && ggml_disjoint(src, dst) && ggml_disjoint(src, dst->src[1])) {
        const int64_t per_row = src->ne[0]/32;
        const int64_t blocks = ggml_nelements(src)/32;
        int64_t begin = blocks*params->ith/params->nth;
        const int64_t end = blocks*(params->ith + 1)/params->nth;
        auto quantize = ggml_get_type_traits_cpu(dst->type)->from_float;
        while (begin < end) {
            const int64_t row = begin/per_row, col = begin%per_row;
            const int64_t n = MIN(end - begin, per_row - col);
            quantize((const float *) ((const char *) src->data + ggml_row_offset(src, row)) + 32*col,
                     (char *) dst->data + begin*ggml_type_size(dst->type), n*32);
            begin += n;
        }
        return;
    }
#if defined(__AVX512F__)
    if (((src->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16) ||
         (src->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F32)) &&
        ggml_opt_enabled(f16_split, "GGML_CPU_CPY_STRIDED_F16") && ggml_nelements(src) > 0 &&
        !(ggml_is_contiguous(src) && ggml_is_contiguous(dst)) && ggml_are_same_shape(src, dst) &&
        src->nb[0] == ggml_type_size(src->type) && dst->nb[0] == ggml_type_size(dst->type) &&
        ggml_regular_rows(src) && ggml_regular_rows(dst) && ggml_disjoint(src, dst) &&
        ggml_disjoint(src, dst->src[1])) {
        const int64_t rows = ggml_nrows(src);
        const int64_t desired = rows < params->nth ? (params->nth + rows - 1)/rows : 1;
        const int64_t span = ((src->ne[0] + desired - 1)/desired + 15)/16*16;
        const int64_t chunks = (src->ne[0] + span - 1)/span;
        const int64_t tasks = rows*chunks;
        const int64_t first = tasks*params->ith/params->nth;
        const int64_t last = tasks*(params->ith + 1)/params->nth;
        for (int64_t task = first; task < last; ++task) {
            const int64_t row = task/chunks, chunk = task%chunks;
            const int64_t start = chunk*span;
            const int64_t n = MIN(span, src->ne[0] - start);
            const char * x = (const char *) src->data + ggml_row_offset(src, row) + start*src->nb[0];
            char * y = (char *) dst->data + ggml_row_offset(dst, row) + start*dst->nb[0];
            if (src->type == GGML_TYPE_F32) {
                ggml_cpu_fp32_to_fp16((const float *) x, (ggml_fp16_t *) y, n);
                const float * values = (const float *) x;
                ggml_fp16_t * result = (ggml_fp16_t *) y;
                int64_t i = 0;
                for (; i + 16 <= n; i += 16) {
                    const __m512 v = _mm512_loadu_ps(values + i);
                    unsigned mask = _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q);
                    if (mask) {
                        for (int bit = 0; bit < 16; ++bit) {
                            if (mask & (1u << bit)) {
                                result[i + bit] = type_conversion_table<ggml_fp16_t>::from_f32(values[i + bit]);
                            }
                        }
                    }
                }
                for (; i < n; ++i) {
                    if (std::isnan(values[i])) result[i] = type_conversion_table<ggml_fp16_t>::from_f32(values[i]);
                }
            } else {
                ggml_cpu_fp16_to_fp32((const ggml_fp16_t *) x, (float *) y, n);
            }
        }
        return;
    }
#endif
    ggml_compute_forward_dup(params, dst);
}

// ggml_compute_forward_cont

void ggml_compute_forward_cont(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_dup(params, dst);
}

// ggml_compute_forward_get_rows

// Work split for get_rows.
//
// The kernels below used to split only over the gathered rows. The hot get_rows nodes in
// decode gather ONE very long row (e.g. 786432 f32 = 3 MB, the PLE n-gram table), so a
// row-only split leaves the whole copy on thread 0 (measured: 9.34 ms/token, 9.7%, INF-70 D0).
// Here the work is enumerated as (row, column-chunk) pairs and dealt out to the threads, so
// every output element is written by exactly one thread from the same source bytes as the
// single-threaded version -> bit-identical by construction (pure copies / per-row dequant).
//
// `align` is the element granularity a column chunk must respect (the block size for
// quantized sources, so a chunk always starts on a block boundary).

struct ggml_get_rows_split {
    int64_t ncc;    // column chunks per row
    int64_t cstep;  // elements per column chunk
    int64_t t0;     // first (row, chunk) task of this thread
    int64_t t1;     // one past the last
};

static struct ggml_get_rows_split ggml_get_rows_split_init(
        int64_t nr, int64_t nc, int ith, int nth, int64_t align) {

    // minimum useful chunk, in elements
    const int64_t min_chunk = 64;

    int64_t ncc   = 1;
    int64_t cstep = nc;

    if (nth > 1 && nr < nth && nc > min_chunk && align > 0) {
        ncc = (nth + nr - 1)/nr;                              // enough chunks to occupy every thread
        cstep = (nc + ncc - 1)/ncc;
        cstep = ((cstep + align - 1)/align)*align;            // keep chunks block-aligned
        if (cstep < align) {
            cstep = align;
        }
        ncc = (nc + cstep - 1)/cstep;                         // drop chunks the rounding emptied
        if (ncc < 1) {
            ncc = 1;
            cstep = nc;
        }
    }

    const int64_t nt = nr*ncc;
    const int64_t dt = (nt + nth - 1)/nth;

    struct ggml_get_rows_split split;
    split.ncc   = ncc;
    split.cstep = cstep;
    split.t0    = dt*ith;
    split.t1    = MIN(split.t0 + dt, nt);

    return split;
}

// OPT-21: env-gated GGML_CPU_GET_ROWS_Q8_AVX512=1 (default OFF) -- AVX-512 Q8_0 dequant +
// software prefetch of rows t+1/t+2 for Q8_0/F16/F32 GET_ROWS. Bit-exact (int8->f32 exact, single mul).
// OPT-92: GGML_CPU_GET_ROWS_IQ_AVX512=1 (default OFF)
static bool ggml_get_rows_iq_avx512_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_GET_ROWS_IQ_AVX512");
        v = (e && atoi(e) != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

static bool ggml_get_rows_q8_avx512_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_GET_ROWS_Q8_AVX512");
        v = (e && atoi(e) != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

// Returns source byte pointer of slice t (column offset in bytes = ic0*esz/blck), or nullptr if empty.
static inline const char * ggml_get_rows_src_ptr(const ggml_tensor * src0, const ggml_tensor * src1,
        const struct ggml_get_rows_split & split, int64_t t, int64_t nc, int64_t col_bytes_num, int64_t col_bytes_den,
        int64_t * nbytes) {
    const int64_t i   = t/split.ncc;
    const int64_t ic0 = (t - i*split.ncc)*split.cstep;
    const int64_t ic1 = MIN(ic0 + split.cstep, nc);
    if (ic0 >= ic1) {
        return nullptr;
    }
    const int64_t ne10 = src1->ne[0], ne11 = src1->ne[1];
    const int64_t i12 = i/(ne11*ne10);
    const int64_t i11 = (i - i12*ne11*ne10)/ne10;
    const int64_t i10 = (i - i12*ne11*ne10 - i11*ne10);
    const int64_t i01 = *(const int32_t *) ((const char *) src1->data + i10*src1->nb[0] + i11*src1->nb[1] + i12*src1->nb[2]);
    if (i01 < 0 || i01 >= src0->ne[1]) {
        return nullptr;
    }
    *nbytes = ((ic1 - ic0)*col_bytes_num)/col_bytes_den;
    return (const char *) src0->data + i01*src0->nb[1] + i11*src0->nb[2] + i12*src0->nb[3] + (ic0*col_bytes_num)/col_bytes_den;
}

static inline void ggml_get_rows_prefetch_next(const ggml_tensor * src0, const ggml_tensor * src1,
        const struct ggml_get_rows_split & split, int64_t t, int64_t nc, int64_t cbn, int64_t cbd) {
#if defined(__SSE__) || defined(__AVX512F__)
    int64_t nb = 0;
    if (t + 1 < split.t1) {
        const char * p = ggml_get_rows_src_ptr(src0, src1, split, t + 1, nc, cbn, cbd, &nb);
        if (p) {
            const int64_t lim = MIN(nb, (int64_t) 4096);
            for (int64_t o = 0; o < lim; o += 64) {
                _mm_prefetch(p + o, _MM_HINT_T0);
            }
        }
    }
    if (t + 2 < split.t1) {
        const char * p = ggml_get_rows_src_ptr(src0, src1, split, t + 2, nc, cbn, cbd, &nb);
        if (p) {
            const int64_t lim = MIN(nb, (int64_t) 512);
            for (int64_t o = 0; o < lim; o += 64) {
                _mm_prefetch(p + o, _MM_HINT_T1);
            }
        }
    }
#else
    GGML_UNUSED(src0); GGML_UNUSED(src1); GGML_UNUSED(split); GGML_UNUSED(t);
    GGML_UNUSED(nc); GGML_UNUSED(cbn); GGML_UNUSED(cbd);
#endif
}

#if defined(__AVX512F__)
// Q8_0 block layout: ggml_fp16_t d; int8_t qs[32]  (34 bytes, matches block_q8_0)
static inline void ggml_get_rows_dequant_q8_0_avx512(const char * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    const int64_t nb = k / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const char * blk = x + b*34;
        ggml_fp16_t dh;
        memcpy(&dh, blk, sizeof(dh));
        const __m512 d  = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(dh));
        const __m128i q0 = _mm_loadu_si128((const __m128i *) (blk + 2));
        const __m128i q1 = _mm_loadu_si128((const __m128i *) (blk + 18));
        _mm512_storeu_ps(y + b*32,      _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0)), d));
        _mm512_storeu_ps(y + b*32 + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)), d));
    }
}
#endif

// OPT-90: env-gated GGML_CPU_GET_ROWS_Q_AVX512=1 (default OFF) AVX-512 dequant for MXFP4/IQ4_NL/Q4_K/Q6_K.
#define GROWS_Q_FP16_TO_FP32(x) GGML_CPU_FP16_TO_FP32(x)
#include "get-rows-q-avx512.h"

static bool ggml_get_rows_q_avx512_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_GET_ROWS_Q_AVX512");
        v = (e && atoi(e) != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

static void ggml_compute_forward_get_rows_q(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ggml_nelements(src1);

    const ggml_type type = src0->type;
    ggml_to_float_t const dequantize_row_q = ggml_get_type_traits(type)->to_float;

    assert(ne0  == nc);
    assert(ne02 == ne11);
    assert(nb00 == ggml_type_size(type));
    assert(ggml_nrows(dst) == nr);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t blck = ggml_blck_size(type);

    const struct ggml_get_rows_split split = ggml_get_rows_split_init(nr, nc, ith, nth, blck);

    const bool opt21 = ggml_get_rows_q8_avx512_enabled();
    const int64_t tsz = (int64_t) ggml_type_size(type);
#if defined(__AVX512F__)
    const bool opt21_q8 = opt21 && type == GGML_TYPE_Q8_0 && ggml_type_size(type) == 34 && blck == 32;
#endif
#if defined(GGML_GET_ROWS_Q_AVX512_AVAILABLE)
    typedef void (*grq_fn_t)(const char *, float *, int64_t);
    grq_fn_t opt90_fn = nullptr;
    if (!params->use_ref && ggml_get_rows_q_avx512_enabled()) {
        switch (type) {
            case GGML_TYPE_MXFP4:  opt90_fn = ggml_get_rows_dequant_mxfp4_avx512;  break;
            case GGML_TYPE_IQ4_NL: opt90_fn = ggml_get_rows_dequant_iq4_nl_avx512; break;
            case GGML_TYPE_Q4_K:   opt90_fn = ggml_get_rows_dequant_q4_K_avx512;   break;
            case GGML_TYPE_Q6_K:   opt90_fn = ggml_get_rows_dequant_q6_K_avx512;   break;
            default: break;
        }
    }
#endif
#if defined(GGML_GET_ROWS_IQ_AVX512)
    const bool opt92 = !params->use_ref && ggml_get_rows_iq_avx512_enabled() &&
        (type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_NVFP4);
#endif

    for (int64_t t = split.t0; t < split.t1; ++t) {
        if (opt21) {
            ggml_get_rows_prefetch_next(src0, src1, split, t, nc, tsz, blck);
        }
        const int64_t i  = t/split.ncc;
        const int64_t ic0 = (t - i*split.ncc)*split.cstep;
        const int64_t ic1 = MIN(ic0 + split.cstep, nc);

        if (ic0 >= ic1) {
            continue;
        }

        const int64_t i12 = i/(ne11*ne10);
        const int64_t i11 = (i - i12*ne11*ne10)/ne10;
        const int64_t i10 = (i - i12*ne11*ne10 - i11*ne10);
        const int64_t i01 = *(int32_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

        GGML_ASSERT(i01 >= 0 && i01 < ne01);

#if defined(__AVX512F__)
        if (opt21_q8) {
            ggml_get_rows_dequant_q8_0_avx512(
                (const char *) ((char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03 + (ic0/blck)*nb00),
                           (float *) ((char *)  dst->data + i10*nb1  + i11*nb2  + i12*nb3) + ic0, ic1 - ic0);
            continue;
        }
#endif
#if defined(GGML_GET_ROWS_Q_AVX512_AVAILABLE)
        if (opt90_fn && (ic1 - ic0) % blck == 0) {
            opt90_fn((const char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03 + (ic0/blck)*nb00,
                     (float *) ((char *) dst->data + i10*nb1 + i11*nb2 + i12*nb3) + ic0, ic1 - ic0);
            continue;
        }
#endif
#if defined(GGML_GET_ROWS_IQ_AVX512)
        if (opt92 && ggml_get_rows_dequant_iq_avx512(type,
                (const void *) ((char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03 + (ic0/blck)*nb00),
                     (float *) ((char *)  dst->data + i10*nb1  + i11*nb2  + i12*nb3) + ic0, ic1 - ic0)) {
            continue;
        }
#endif
        dequantize_row_q(
                (const void *) ((char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03 + (ic0/blck)*nb00),
                     (float *) ((char *)  dst->data + i10*nb1  + i11*nb2  + i12*nb3) + ic0, ic1 - ic0);
    }
}

static void ggml_compute_forward_get_rows_f16(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ggml_nelements(src1);

    assert(ne0  == nc);
    assert(ne02 == ne11);
    assert(nb00 == sizeof(ggml_fp16_t));
    assert(ggml_nrows(dst) == nr);

    const int ith = params->ith;
    const int nth = params->nth;

    const struct ggml_get_rows_split split = ggml_get_rows_split_init(nr, nc, ith, nth, 16);

    const bool opt21 = ggml_get_rows_q8_avx512_enabled();

    for (int64_t t = split.t0; t < split.t1; ++t) {
        if (opt21) {
            ggml_get_rows_prefetch_next(src0, src1, split, t, nc, (int64_t) sizeof(ggml_fp16_t), 1);
        }
        const int64_t i  = t/split.ncc;
        const int64_t ic0 = (t - i*split.ncc)*split.cstep;
        const int64_t ic1 = MIN(ic0 + split.cstep, nc);

        if (ic0 >= ic1) {
            continue;
        }

        const int64_t i12 = i/(ne11*ne10);
        const int64_t i11 = (i - i12*ne11*ne10)/ne10;
        const int64_t i10 = (i - i12*ne11*ne10 - i11*ne10);
        const int64_t i01 = *(int32_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

        GGML_ASSERT(i01 >= 0 && i01 < ne01);

        ggml_cpu_fp16_to_fp32(
            (const ggml_fp16_t*) ((char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03) + ic0,
                       (float *) ((char *)  dst->data + i10*nb1  + i11*nb2  + i12*nb3) + ic0, ic1 - ic0);
    }
}

static void ggml_compute_forward_get_rows_bf16(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ggml_nelements(src1);

    assert(ne0  == nc);
    assert(ne02 == ne11);
    assert(nb00 == sizeof(ggml_bf16_t));
    assert(ggml_nrows(dst) == nr);

    const int ith = params->ith;
    const int nth = params->nth;

    const struct ggml_get_rows_split split = ggml_get_rows_split_init(nr, nc, ith, nth, 16);

    for (int64_t t = split.t0; t < split.t1; ++t) {
        const int64_t i  = t/split.ncc;
        const int64_t ic0 = (t - i*split.ncc)*split.cstep;
        const int64_t ic1 = MIN(ic0 + split.cstep, nc);

        if (ic0 >= ic1) {
            continue;
        }

        const int64_t i12 = i/(ne11*ne10);
        const int64_t i11 = (i - i12*ne11*ne10)/ne10;
        const int64_t i10 = (i - i12*ne11*ne10 - i11*ne10);
        const int64_t i01 = *(int32_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

        GGML_ASSERT(i01 >= 0 && i01 < ne01);

        ggml_cpu_bf16_to_fp32(
            (const ggml_bf16_t *) ((char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03) + ic0,
                        (float *) ((char *)  dst->data + i10*nb1  + i11*nb2  + i12*nb3) + ic0, ic1 - ic0);
    }
}

static void ggml_compute_forward_get_rows_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ggml_nelements(src1);

    assert(ne0  == nc);
    assert(ne02 == ne11);
    assert(nb00 == sizeof(float));
    assert(ggml_nrows(dst) == nr);

    const int ith = params->ith;
    const int nth = params->nth;

    const struct ggml_get_rows_split split = ggml_get_rows_split_init(nr, nc, ith, nth, 16);

    const bool opt21 = ggml_get_rows_q8_avx512_enabled();

    for (int64_t t = split.t0; t < split.t1; ++t) {
        if (opt21) {
            ggml_get_rows_prefetch_next(src0, src1, split, t, nc, (int64_t) sizeof(float), 1);
        }
        const int64_t i  = t/split.ncc;
        const int64_t ic0 = (t - i*split.ncc)*split.cstep;
        const int64_t ic1 = MIN(ic0 + split.cstep, nc);

        if (ic0 >= ic1) {
            continue;
        }

        const int64_t i12 = i/(ne11*ne10);
        const int64_t i11 = (i - i12*ne11*ne10)/ne10;
        const int64_t i10 = (i - i12*ne11*ne10 - i11*ne10);
        const int64_t i01 = *(int32_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

        GGML_ASSERT(i01 >= 0 && i01 < ne01);

        ggml_vec_cpy_f32(ic1 - ic0,
                (float *) ((char *)  dst->data + i10*nb1  + i11*nb2  + i12*nb3) + ic0,
                (float *) ((char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03) + ic0);
    }
}

void ggml_compute_forward_get_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
            {
                ggml_compute_forward_get_rows_q(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_get_rows_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_get_rows_bf16(params, dst);
            } break;
        case GGML_TYPE_F32:
        case GGML_TYPE_I32:
            {
                ggml_compute_forward_get_rows_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    //static bool first = true;
    //printf("ne0 = %d, ne1 = %d, ne2 = %d\n", dst->ne[0], dst->ne[1], dst->ne[2]);
    //if (first) {
    //    first = false;
    //} else {
    //    for (int k = 0; k < dst->ne[1]; ++k) {
    //        for (int j = 0; j < dst->ne[0]/16; ++j) {
    //            for (int i = 0; i < 16; ++i) {
    //                printf("%8.4f ", ((float *) dst->data)[k*dst->ne[0] + j*16 + i]);
    //            }
    //            printf("\n");
    //        }
    //        printf("\n");
    //    }
    //    printf("\n");
    //    exit(0);
    //}
}

// ggml_compute_forward_gather_rows_e4m3_e8m0

// One E4M3 code byte (OCP FP8 E4M3: 1 sign, 4 exponent bits with bias 7, 3 mantissa
// bits, no infinities) to f32. The caller filters the two NaN patterns (0x7F, 0xFF)
// before calling, so this handles only finite codes.
static inline float ggml_cpu_e4m3_to_fp32(uint8_t x) {
    const int exp = (x >> 3) & 0x0F;
    const int man =  x       & 0x07;

    // magnitude: subnormal 2^-6 * man/8 == man * 2^-9, normal (1 + man/8) * 2^(exp-7)
    const float mag = exp == 0
        ? ldexpf((float) man, -9)
        : ldexpf(1.0f + (float) man*0.125f, exp - 7);

    // graft the sign bit on, so code 0x80 gives -0.0f
    uint32_t bits;
    memcpy(&bits, &mag, sizeof(bits));
    bits |= (uint32_t)(x & 0x80) << 24;

    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}


#if defined(__AVX512F__)
static bool ggml_cpu_engram_avx512_enabled() {
    static const bool enabled = [] { const char * s = getenv("GGML_CPU_ENGRAM_AVX512"); return s && strcmp(s, "1") == 0; }();
    return enabled;
}

struct ggml_cpu_e4m3_lut {
    float values[256];
    ggml_cpu_e4m3_lut() {
        for (int i = 0; i < 256; ++i) {
            values[i] = (i & 0x7f) == 0x7f ? 0.0f : ggml_cpu_e4m3_to_fp32((uint8_t) i);
        }
    }
};
#endif

#ifdef GGML_CPU_PROF
//
// gather_rows_e4m3_e8m0 profiling. Contract and levels: ggml-cpu.h.
//
// Compiled ONLY into a profiling build (cmake -DGGML_CPU_PROF=ON), the same gate the INF-70
// per-node profiler in ggml-cpu.c uses. With the option off, none of the code below, and none
// of its strings, reaches the binary -- which is what makes the measured build provably
// uninstrumented.
//
// Kept entirely inside this op rather than in the ggml_graph_compute_thread choke point,
// because the questions this answers -- rows, packed bytes, faults attributable to the
// gather -- are properties of the gather and not of a node index, and because the generic
// per-node profiler in ggml-cpu.c is behind a -DGGML_CPU_PROF macro that no CMakeLists
// defines, so it is not a surface anything can rely on being compiled in.
//

namespace {

struct gather_prof_slot {
    std::atomic<const void *> table;
    std::atomic<int64_t> n_table_rows;
    std::atomic<int64_t> row_bytes;
    std::atomic<int64_t> n_calls;
    std::atomic<int64_t> n_rows;
    std::atomic<int64_t> n_bytes_src;
    std::atomic<int64_t> us_span_ith0;
    std::atomic<int64_t> us_cpu;
    std::atomic<int64_t> n_thread_spans;
    std::atomic<int64_t> minflt;
    std::atomic<int64_t> majflt;
    std::atomic<int64_t> us_hist[GGML_GATHER_E4M3_PROF_NBUCKET];
};

// namespace-scope atomics are zero-initialized before any dynamic initialization runs, so
// there is no ordering hazard between a first gather and the profiler's own construction.
gather_prof_slot     g_gather_prof_slots[GGML_GATHER_E4M3_PROF_MAX_TABLES];
std::atomic<int>     g_gather_prof_n_tables;
std::atomic<int64_t> g_gather_prof_unattributed;
std::atomic<int>     g_gather_prof_level;      // -1 = not yet read from the environment
std::mutex           g_gather_prof_claim_mutex;

int gather_prof_level() {
    int lvl = g_gather_prof_level.load(std::memory_order_relaxed);

    if (lvl < 0) {
        const char * s = getenv("GGML_GATHER_PROF");

        lvl = s ? atoi(s) : 0;

        if (lvl < 0) {
            lvl = 0;
        }

        // benign race: two threads may both read the environment and store the same value
        g_gather_prof_level.store(lvl, std::memory_order_relaxed);
    }

    return lvl;
}

// bucket 0 is exactly 0 us; bucket b > 0 covers [2^((b-1)/4), 2^(b/4)) us
int gather_prof_bucket(int64_t us) {
    if (us <= 0) {
        return 0;
    }

    int b = 1 + (int) (4.0*std::log2((double) us));

    if (b < 1) {
        b = 1;
    }

    if (b >= GGML_GATHER_E4M3_PROF_NBUCKET) {
        b = GGML_GATHER_E4M3_PROF_NBUCKET - 1;
    }

    return b;
}

// a slot is keyed by the table's data pointer, so the caller's own notion of which table is
// which (a layer, a shard, anything) never enters this file
int gather_prof_slot_for(const void * table, int64_t n_table_rows, int64_t row_bytes) {
    const int n = g_gather_prof_n_tables.load(std::memory_order_acquire);

    for (int i = 0; i < n; ++i) {
        if (g_gather_prof_slots[i].table.load(std::memory_order_relaxed) == table) {
            return i;
        }
    }

    std::lock_guard<std::mutex> lock(g_gather_prof_claim_mutex);

    const int n2 = g_gather_prof_n_tables.load(std::memory_order_relaxed);

    for (int i = 0; i < n2; ++i) {
        if (g_gather_prof_slots[i].table.load(std::memory_order_relaxed) == table) {
            return i;
        }
    }

    if (n2 >= GGML_GATHER_E4M3_PROF_MAX_TABLES) {
        return -1;
    }

    g_gather_prof_slots[n2].table       .store(table,        std::memory_order_relaxed);
    g_gather_prof_slots[n2].n_table_rows.store(n_table_rows, std::memory_order_relaxed);
    g_gather_prof_slots[n2].row_bytes   .store(row_bytes,    std::memory_order_relaxed);

    g_gather_prof_n_tables.store(n2 + 1, std::memory_order_release);

    return n2;
}

// One of these per thread per node execution. At level 0 it does nothing but load one int.
struct gather_prof_scope {
    int     level     = 0;
    int     slot      = -1;
    int     ith       = 0;
    int64_t t0        = 0;
    int64_t n_rows    = 0;
    int64_t row_bytes = 0;

#ifdef GGML_GATHER_PROF_RUSAGE
    struct rusage ru0;
#endif

    gather_prof_scope(const void * table, int64_t n_table_rows, int64_t row_bytes_,
                      int64_t n_rows_, int ith_) {
        level = gather_prof_level();

        if (level <= 0) {
            return;
        }

        ith       = ith_;
        n_rows    = n_rows_;
        row_bytes = row_bytes_;
        slot      = gather_prof_slot_for(table, n_table_rows, row_bytes_);

        if (slot < 0) {
            if (ith == 0) {
                g_gather_prof_unattributed.fetch_add(1, std::memory_order_relaxed);
            }

            return;
        }

#ifdef GGML_GATHER_PROF_RUSAGE
        if (level >= 2) {
            getrusage(RUSAGE_THREAD, &ru0);
        }
#endif

        t0 = ggml_time_us();
    }

    ~gather_prof_scope() {
        if (level <= 0 || slot < 0) {
            return;
        }

        const int64_t dt = ggml_time_us() - t0;

        gather_prof_slot & s = g_gather_prof_slots[slot];

        s.us_cpu        .fetch_add(dt, std::memory_order_relaxed);
        s.n_thread_spans.fetch_add(1,  std::memory_order_relaxed);

#ifdef GGML_GATHER_PROF_RUSAGE
        if (level >= 2) {
            struct rusage ru1;

            getrusage(RUSAGE_THREAD, &ru1);

            s.minflt.fetch_add((int64_t) (ru1.ru_minflt - ru0.ru_minflt), std::memory_order_relaxed);
            s.majflt.fetch_add((int64_t) (ru1.ru_majflt - ru0.ru_majflt), std::memory_order_relaxed);
        }
#endif

        // Per-CALL aggregates are thread 0's alone -- the same discipline the per-node
        // profiler in ggml-cpu.c uses. dt for ith == 0 is a node-wall PROXY, not the node
        // wall: every thread enters at the same barrier, but thread 0 may finish ahead of a
        // straggler. us_cpu/n_thread_spans bounds the skew.
        if (ith == 0) {
            s.n_calls     .fetch_add(1,                 std::memory_order_relaxed);
            s.n_rows      .fetch_add(n_rows,            std::memory_order_relaxed);
            s.n_bytes_src .fetch_add(n_rows*row_bytes,  std::memory_order_relaxed);
            s.us_span_ith0.fetch_add(dt,                std::memory_order_relaxed);

            s.us_hist[gather_prof_bucket(dt)].fetch_add(1, std::memory_order_relaxed);
        }
    }
};

} // namespace

void ggml_gather_rows_e4m3_e8m0_prof_set_level(int level) {
    g_gather_prof_level.store(level < 0 ? 0 : level, std::memory_order_relaxed);
}

int ggml_gather_rows_e4m3_e8m0_prof_get_level(void) {
    return gather_prof_level();
}

void ggml_gather_rows_e4m3_e8m0_prof_read(struct ggml_gather_e4m3_prof * out) {
    memset(out, 0, sizeof(*out));

    out->level = gather_prof_level();

#ifdef GGML_GATHER_PROF_RUSAGE
    out->fault_source = 1;
#else
    out->fault_source = 0;
#endif

    const int n = g_gather_prof_n_tables.load(std::memory_order_acquire);

    out->n_tables             = n;
    out->n_calls_unattributed = g_gather_prof_unattributed.load(std::memory_order_relaxed);

    for (int i = 0; i < n; ++i) {
        const gather_prof_slot & s = g_gather_prof_slots[i];

        struct ggml_gather_e4m3_prof_table & d = out->tables[i];

        d.table          = s.table         .load(std::memory_order_relaxed);
        d.n_table_rows   = s.n_table_rows  .load(std::memory_order_relaxed);
        d.row_bytes      = s.row_bytes     .load(std::memory_order_relaxed);
        d.n_calls        = s.n_calls       .load(std::memory_order_relaxed);
        d.n_rows         = s.n_rows        .load(std::memory_order_relaxed);
        d.n_bytes_src    = s.n_bytes_src   .load(std::memory_order_relaxed);
        d.us_span_ith0   = s.us_span_ith0  .load(std::memory_order_relaxed);
        d.us_cpu         = s.us_cpu        .load(std::memory_order_relaxed);
        d.n_thread_spans = s.n_thread_spans.load(std::memory_order_relaxed);
        d.minflt         = s.minflt        .load(std::memory_order_relaxed);
        d.majflt         = s.majflt        .load(std::memory_order_relaxed);

        for (int b = 0; b < GGML_GATHER_E4M3_PROF_NBUCKET; ++b) {
            d.us_hist[b] = s.us_hist[b].load(std::memory_order_relaxed);
        }
    }
}

void ggml_gather_rows_e4m3_e8m0_prof_reset(void) {
    // The table identities are kept: resetting between phases must not renumber the slots a
    // caller has already mapped to its own layers.
    const int n = g_gather_prof_n_tables.load(std::memory_order_acquire);

    for (int i = 0; i < n; ++i) {
        gather_prof_slot & s = g_gather_prof_slots[i];

        s.n_calls       .store(0, std::memory_order_relaxed);
        s.n_rows        .store(0, std::memory_order_relaxed);
        s.n_bytes_src   .store(0, std::memory_order_relaxed);
        s.us_span_ith0  .store(0, std::memory_order_relaxed);
        s.us_cpu        .store(0, std::memory_order_relaxed);
        s.n_thread_spans.store(0, std::memory_order_relaxed);
        s.minflt        .store(0, std::memory_order_relaxed);
        s.majflt        .store(0, std::memory_order_relaxed);

        for (int b = 0; b < GGML_GATHER_E4M3_PROF_NBUCKET; ++b) {
            s.us_hist[b].store(0, std::memory_order_relaxed);
        }
    }

    g_gather_prof_unattributed.store(0, std::memory_order_relaxed);
}
#endif // GGML_CPU_PROF

// Gather rows out of a packed FP8 table and dequantize them (see ggml.h).
//
// Row layout, 33 bytes per group of 32 values: [32*k code bytes][k scale bytes].
// Work is split over (row, column-chunk) pairs with the same helper get_rows uses,
// because the hot node here gathers few rows (tens) of a fixed width, so a row-only
// split would idle most threads. Every output element is written by exactly one
// thread from the same source bytes as a single-threaded pass, so the result is
// bit-identical to it by construction.
//
// Only the gathered rows are dereferenced: the table is never scanned, so a lazily
// mapped table stays as resident as the access pattern makes it and no more.
void ggml_compute_forward_gather_rows_e4m3_e8m0(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];  // table, I8  [33*k, n_rows]
    const ggml_tensor * src1 = dst->src[1];  // ids,   I32 [n_ids, n_seq]

    GGML_TENSOR_BINARY_OP_LOCALS

    GGML_ASSERT(src0->type == GGML_TYPE_I8);
    GGML_ASSERT(src1->type == GGML_TYPE_I32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_ASSERT(nb00 == sizeof(int8_t));
    GGML_ASSERT(nb0  == sizeof(float));
    GGML_ASSERT(ne02 == 1 && ne03 == 1);
    GGML_ASSERT(ne12 == 1 && ne13 == 1);
    GGML_ASSERT(ne00 % 33 == 0);

    const int64_t nbk = ne00/33;   // groups of 32 values per row
    const int64_t nc  = nbk*32;    // dequantized values per row
    const int64_t nr  = ne10*ne11; // rows gathered

    GGML_ASSERT(ne0 == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int ith = params->ith;
    const int nth = params->nth;

#ifdef GGML_CPU_PROF
    // Profiling build only. A no-op at level 0 beyond one relaxed int load. Scoped so that the
    // span it times is exactly this thread's share of this node, including its page faults.
    const gather_prof_scope prof(src0->data, ne01, ne00, nr, ith);
#endif

    // chunk granularity 32: a chunk covers whole scale groups, so [ic0, ic1) is
    // always a range of complete groups
    const struct ggml_get_rows_split split = ggml_get_rows_split_init(nr, nc, ith, nth, 32);

    for (int64_t t = split.t0; t < split.t1; ++t) {
        const int64_t i   = t/split.ncc;
        const int64_t ic0 = (t - i*split.ncc)*split.cstep;
        const int64_t ic1 = MIN(ic0 + split.cstep, nc);

        if (ic0 >= ic1) {
            continue;
        }

        const int64_t i11 = i/ne10;
        const int64_t i10 = i - i11*ne10;
        const int64_t i01 = *(const int32_t *) ((const char *) src1->data + i10*nb10 + i11*nb11);

        GGML_ASSERT(i01 >= 0 && i01 < ne01);

        const uint8_t * row    = (const uint8_t *) ((const char *) src0->data + i01*nb01);
        const uint8_t * codes  = row;
        const uint8_t * scales = row + nc;

        float * out = (float *) ((char *) dst->data + i10*nb1 + i11*nb2) + ic0;

        for (int64_t ib = ic0/32; ib < ic1/32; ++ib) {
            float * o = out + (ib*32 - ic0);

            const uint8_t s = scales[ib];

            // NaN guard: an all-ones E8M0 scale kills its whole group
            if (s == 0xFF) {
                for (int j = 0; j < 32; ++j) {
                    o[j] = 0.0f;
                }
                continue;
            }

            // exact power of two: 2^(s-127), s in [0, 254]. Multiplying by it is
            // one correctly-rounded operation, identical to ldexpf(mag, s - 127).
            const float d = ldexpf(1.0f, (int) s - 127);

            const uint8_t * c = codes + ib*32;

#if defined(__AVX512F__)
            if (ggml_cpu_engram_avx512_enabled()) {
                static const ggml_cpu_e4m3_lut lut;
                const __m512 scale = _mm512_set1_ps(d);
                for (int j = 0; j < 32; j += 16) {
                    const __m512i idx = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) (c + j)));
                    const __m512 values = _mm512_i32gather_ps(idx, lut.values, 4);
                    const __mmask16 valid = _mm512_cmpneq_epi32_mask(_mm512_and_si512(idx, _mm512_set1_epi32(0x7f)), _mm512_set1_epi32(0x7f));
                    _mm512_storeu_ps(o + j, _mm512_maskz_mov_ps(valid, _mm512_mul_ps(values, scale)));
                }
                continue;
            }
#endif
            for (int j = 0; j < 32; ++j) {
                // NaN guard: E4M3 codes 0x7F and 0xFF are the only NaN patterns
                o[j] = (c[j] & 0x7F) == 0x7F ? 0.0f : ggml_cpu_e4m3_to_fp32(c[j])*d;
            }
        }
    }
}

// Shared with the C scheduler; keep eligibility and the kernel partition identical.
extern "C" int64_t ggml_cpu_set_rows_colsplit_chunks(const ggml_tensor * dst);

extern "C" int64_t ggml_cpu_set_rows_colsplit_chunks(const ggml_tensor * dst) {
    static std::atomic<int> enabled{-1};
    int value = enabled.load(std::memory_order_relaxed);
    if (value < 0) {
        const char * env = getenv("GGML_CPU_SET_ROWS_COLSPLIT");
        value = env && strcmp(env, "1") == 0;
        enabled.store(value, std::memory_order_relaxed);
    }
    const ggml_tensor * src = dst->src[0];
    if (!value || ggml_nelements(src) < 65536) {
        return 1;
    }
    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16 &&
        dst->type != GGML_TYPE_BF16 && dst->type != GGML_TYPE_Q8_0) {
        return 1;
    }
    const int64_t block = ggml_blck_size(dst->type);
    const size_t bytes = ggml_type_size(dst->type);
    const size_t row = ggml_row_size(dst->type, dst->ne[0]);
    if (dst->ne[0] % block || dst->nb[0] != bytes ||
        src->nb[0] != ggml_type_size(src->type) ||
        dst->nb[1] < row || dst->nb[2] < dst->nb[1]*dst->ne[1] ||
        dst->nb[3] < dst->nb[2]*dst->ne[2] ||
        (uintptr_t) dst->data % 64 ||
        (dst->ne[2] > 1 && dst->nb[2] % 64) ||
        (dst->ne[3] > 1 && dst->nb[3] % 64)) {
        return 1;
    }
    // Aliased inputs can depend on earlier writes even when output slices are disjoint.
    const uintptr_t dst_begin = (uintptr_t) dst->data;
    const uintptr_t dst_end = dst_begin + ggml_nbytes(dst);
    const ggml_tensor * inputs[] = {src, dst->src[1]};
    for (const ggml_tensor * input : inputs) {
        const uintptr_t begin = (uintptr_t) input->data;
        if (input->data && dst->data && begin < dst_end && dst_begin < begin + ggml_nbytes(input)) {
            return 1;
        }
    }
    // Whole heads remain safe even when individual quantized rows are unaligned.
    int64_t blocks = 1;
    while ((blocks*bytes) % 64) {
        ++blocks;
    }
    const int64_t cols = dst->nb[1] % 64 == 0 ?
        std::max<int64_t>(1, dst->ne[0]/(blocks*block)) : 1;
    return cols*dst->ne[2]*dst->ne[3];
}

template<typename src_t, typename idx_t>
static void ggml_compute_forward_set_rows_impl(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ne01;

    assert(ne0  == nc);
    assert(ne2  == ne02);
    assert(ne3  == ne03);
    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    assert(ne02 % ne11 == 0);
    assert(ne03 % ne12 == 0);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t chunks = ggml_cpu_set_rows_colsplit_chunks(dst);
    const int64_t ncols = chunks/(ne02*ne03);
    const bool split = chunks > 1 && nth > 1;
    if (!split && ith != 0) {
        return;
    }
    const int64_t begin = split ? chunks*ith/nth : 0;
    const int64_t end = split ? chunks*(ith + 1)/nth : ne02*ne03;
    int64_t col_align = ggml_blck_size(dst->type);
    while (split && ggml_row_size(dst->type, col_align) % 64) {
        col_align += ggml_blck_size(dst->type);
    }

    ggml_from_float_t const from_float = ggml_get_type_traits_cpu(dst->type)->from_float;

    for (int64_t chunk = begin; chunk < end;) {
        const int64_t head = split ? chunk/ncols : chunk;
        const int64_t i03 = head/ne02;
        const int64_t i02 = head%ne02;
        const int64_t col = split ? chunk%ncols : 0;
        const int64_t next = split ? std::min(end, (head + 1)*ncols) : chunk + 1;
        const int64_t c0 = split ? col*col_align : 0;
        const int64_t c1 = split && next < (head + 1)*ncols ? (next%ncols)*col_align : nc;
        chunk = next;
        const int64_t count = c1 - c0;
        const size_t src_off = c0*sizeof(src_t);
        const size_t dst_off = c0/ggml_blck_size(dst->type)*ggml_type_size(dst->type);
        // Every owner visits all source rows in order, preserving duplicate-index writes.
        for (int64_t i = 0; i < nr; ++i) {
            const int64_t i12 = i03%ne12;
            const int64_t i11 = i02%ne11;
            const int64_t i10 = i;

            const int64_t i1 = *(idx_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

            GGML_ASSERT(i1 >= 0 && i1 < ne1);

            if constexpr (std::is_same_v<src_t, float>) {
                from_float(
                        (const float *) ((char *) src0->data +  i*nb01 + i02*nb02 + i03*nb03 + src_off),
                                        ((char *)  dst->data + i1*nb1  + i02*nb2  + i03*nb3 + dst_off), count);
            } else if constexpr (std::is_same_v<src_t, ggml_fp16_t>) {
                if (dst->type == GGML_TYPE_F16) {
                    memcpy(
                                        ((char *)  dst->data + i1*nb1  + i02*nb2  + i03*nb3 + dst_off),
                                        ((char *) src0->data +  i*nb01 + i02*nb02 + i03*nb03 + src_off),
                                        count*sizeof(src_t));
                } else {
                    float * wdata = (float *) params->wdata + (nc + CACHE_LINE_SIZE_F32) * ith;
                    ggml_fp16_to_fp32_row(
                            (const ggml_fp16_t *) ((char *) src0->data + i*nb01 + i02*nb02 + i03*nb03 + src_off),
                            wdata, count);
                    from_float(wdata,
                            ((char *) dst->data + i1*nb1 + i02*nb2 + i03*nb3 + dst_off), count);
                }
            } else {
                GGML_ABORT("src0->type = %d (%s) not supported", src0->type, ggml_type_name(src0->type));
            }
        }
    }
}

void ggml_compute_forward_set_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                if (src1->type == GGML_TYPE_I64) {
                    ggml_compute_forward_set_rows_impl<float, int64_t>(params, dst);
                } else if (src1->type == GGML_TYPE_I32) {
                    ggml_compute_forward_set_rows_impl<float, int32_t>(params, dst);
                } else {
                    GGML_ABORT("src1->type = %d (%s) not supported", src1->type, ggml_type_name(src1->type));
                }
            } break;
        case GGML_TYPE_F16:
            {
                if (src1->type == GGML_TYPE_I64) {
                    ggml_compute_forward_set_rows_impl<ggml_fp16_t, int64_t>(params, dst);
                } else if (src1->type == GGML_TYPE_I32) {
                    ggml_compute_forward_set_rows_impl<ggml_fp16_t, int32_t>(params, dst);
                } else {
                    GGML_ABORT("src1->type = %d (%s) not supported", src1->type, ggml_type_name(src1->type));
                }
            } break;
        default:
            {
                GGML_ABORT("src0->type = %d (%s) not supported", src0->type, ggml_type_name(src0->type));
            }
    }
}

// ggml_compute_forward_get_rows_back

static void ggml_compute_forward_get_rows_back_f32_f16(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (params->ith != 0) {
        return;
    }

    GGML_ASSERT(ggml_is_contiguous(dst));

    // ggml_compute_forward_dup_same_cont(params, opt0, dst);

    memset(dst->data, 0, ggml_nbytes(dst));

    const int nc = src0->ne[0];
    const int nr = ggml_nelements(src1);

    GGML_ASSERT( dst->ne[0] == nc);
    GGML_ASSERT(src0->nb[0] == sizeof(ggml_fp16_t));

    for (int i = 0; i < nr; ++i) {
        const int r = ((int32_t *) src1->data)[i];

        for (int j = 0; j < nc; ++j) {
            ggml_fp16_t v = ((ggml_fp16_t *) ((char *) src0->data + i*src0->nb[1]))[j];
            ((float *) ((char *) dst->data + r*dst->nb[1]))[j] += GGML_CPU_FP16_TO_FP32(v);
        }
    }
}

static void ggml_compute_forward_get_rows_back_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (params->ith != 0) {
        return;
    }

    GGML_ASSERT(ggml_is_contiguous(dst));

    // ggml_compute_forward_dup_same_cont(params, opt0, dst);

    memset(dst->data, 0, ggml_nbytes(dst));

    const int nc = src0->ne[0];
    const int nr = ggml_nelements(src1);

    GGML_ASSERT( dst->ne[0] == nc);
    GGML_ASSERT(src0->nb[0] == sizeof(float));

    for (int i = 0; i < nr; ++i) {
        const int r = ((int32_t *) src1->data)[i];

        ggml_vec_add_f32(nc,
                (float *) ((char *)  dst->data + r*dst->nb[1]),
                (float *) ((char *)  dst->data + r*dst->nb[1]),
                (float *) ((char *) src0->data + i*src0->nb[1]));
    }
}

void ggml_compute_forward_get_rows_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_get_rows_back_f32_f16(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_get_rows_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    //static bool first = true;
    //printf("ne0 = %d, ne1 = %d, ne2 = %d\n", dst->ne[0], dst->ne[1], dst->ne[2]);
    //if (first) {
    //    first = false;
    //} else {
    //    for (int k = 0; k < dst->ne[1]; ++k) {
    //        for (int j = 0; j < dst->ne[0]/16; ++j) {
    //            for (int i = 0; i < 16; ++i) {
    //                printf("%8.4f ", ((float *) dst->data)[k*dst->ne[0] + j*16 + i]);
    //            }
    //            printf("\n");
    //        }
    //        printf("\n");
    //    }
    //    printf("\n");
    //    exit(0);
    //}
}

// ggml_compute_forward_diag

static void ggml_compute_forward_diag_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    // TODO: handle transposed/permuted matrices

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(ne00 == ne0);
    GGML_ASSERT(ne00 == ne1);
    GGML_ASSERT(ne01 == 1);
    GGML_ASSERT(ne02 == ne2);
    GGML_ASSERT(ne03 == ne3);

    GGML_ASSERT(nb00 == sizeof(float));
    GGML_ASSERT(nb0  == sizeof(float));

    for (int i3 = 0; i3 < ne3; i3++) {
        for (int i2 = 0; i2 < ne2; i2++) {
            for (int i1 = 0; i1 < ne1; i1++) {
                float * d = (float *)((char *)  dst->data + i3*nb3  + i2*nb2 + i1*nb1);
                float * s = (float *)((char *) src0->data + i3*nb03 + i2*nb02);
                for (int i0 = 0; i0 < i1; i0++) {
                    d[i0] = 0;
                }
                d[i1] = s[i1];
                for (int i0 = i1+1; i0 < ne0; i0++) {
                    d[i0] = 0;
                }
            }
        }
    }
}

void ggml_compute_forward_diag(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_diag_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_diag_mask_inf

static void ggml_compute_forward_diag_mask_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        const float value) {

    const ggml_tensor * src0 = dst->src[0];

    const int ith = params->ith;
    const int nth = params->nth;

    const int  n_past  = ((int32_t *) dst->op_params)[0];
    const bool inplace = src0->data == dst->data;

    GGML_ASSERT(n_past >= 0);

#if defined(__AVX512F__)
    static std::atomic<int> opt156_dm_cached{-1};
    if (!params->use_ref && ggml_opt_enabled(opt156_dm_cached, "GGML_CPU_DIAG_MASK_PAD_AVX512") &&
        src0->ne[1] >= 32 &&
        dst->nb[0] == sizeof(float) && src0->nb[0] == sizeof(float) &&
        (inplace || (2*(int64_t) n_past < src0->ne[0] && ggml_is_contiguous(dst) && ggml_is_contiguous(src0) &&
                     ggml_nelements(dst) == ggml_nelements(src0) &&
                     ((const char *) dst->data + ggml_nbytes(dst) <= (const char *) src0->data ||
                      (const char *) src0->data + ggml_nbytes(src0) <= (const char *) dst->data)))) {
        // OPT-156: per-row (thread-owned, no barrier) copy of the unmasked prefix, then
        // fill [max(n_past, n_past+j+1), nc) with value using 16-wide stores + masked tail.
        const int64_t nc_ = src0->ne[0];
        const int64_t nr_ = src0->ne[1];
        const int64_t nz_ = ggml_nrows(src0)/nr_;
        const __m512 vv = _mm512_set1_ps(value);
        for (int64_t k = 0; k < nz_; k++) {
            for (int64_t j = ith; j < nr_; j += nth) {
                float * row = (float *)((char *) dst->data + k*dst->nb[2] + j*dst->nb[1]);
                const int64_t i0 = MIN(nc_, (int64_t) n_past + j + 1);
                if (!inplace) {
                    memcpy(row, (const char *) src0->data + (k*nr_ + j)*nc_*sizeof(float), (size_t) i0*sizeof(float));
                }
                int64_t i = i0;
                for (; i + 16 <= nc_; i += 16) {
                    _mm512_storeu_ps(row + i, vv);
                }
                if (i < nc_) {
                    _mm512_mask_storeu_ps(row + i, (__mmask16) ((1u << (nc_ - i)) - 1u), vv);
                }
            }
        }
        return;
    }
#endif

    if (!inplace) {
        if (ith == 0) {
            // memcpy needs to be synchronized across threads to avoid race conditions.
            // => do it in INIT phase
            GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(src0));
            GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(src0));
            memcpy(
                ((char *)  dst->data),
                ((char *) src0->data),
                ggml_nbytes(dst));
        }
        ggml_barrier(params->threadpool);
    }

    // TODO: handle transposed/permuted matrices

    const int n  = ggml_nrows(src0);
    const int nc = src0->ne[0];
    const int nr = src0->ne[1];
    const int nz = n/nr;

    GGML_ASSERT( dst->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[0] == sizeof(float));

    for (int k = 0; k < nz; k++) {
        for (int j = ith; j < nr; j += nth) {
            for (int i = n_past; i < nc; i++) {
                if (i > n_past + j) {
                    *(float *)((char *) dst->data + k*dst->nb[2] + j*dst->nb[1] + i*dst->nb[0]) = value;
                }
            }
        }
    }
}

void ggml_compute_forward_diag_mask_inf(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_diag_mask_f32(params, dst, -INFINITY);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

void ggml_compute_forward_diag_mask_zero(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_diag_mask_f32(params, dst, 0);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_soft_max

#if defined(__AVX512F__) && defined(__AVX512DQ__)
static bool ggml_softmax_fused_enabled() {
    static std::atomic<int> cached{-1};
    int enabled = cached.load(std::memory_order_relaxed);
    if (enabled < 0) {
        const char * env = getenv("GGML_CPU_SOFTMAX_FUSED");
        enabled = env && strcmp(env, "1") == 0;
        cached.store(enabled, std::memory_order_relaxed);
    }
    return enabled != 0;
}
#endif

static void ggml_compute_forward_soft_max_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    assert(ggml_is_contiguous(dst));
    assert(ggml_are_same_shape(src0, dst));

    float scale    = 1.0f;
    float max_bias = 0.0f;

    memcpy(&scale,    (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (float *) dst->op_params + 1, sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    const int64_t nb11 = src1 ? src1->nb[1] : 1;
    const int64_t nb12 = src1 ? src1->nb[2] : 1;
    const int64_t nb13 = src1 ? src1->nb[3] : 1;

    const int64_t ne12 = src1 ? src1->ne[2] : 1;
    const int64_t ne13 = src1 ? src1->ne[3] : 1;

    // TODO: is this supposed to be ceil instead of floor?
    //       https://huggingface.co/mosaicml/mpt-7b/blob/main/attention.py#L370
    const uint32_t n_head      = ne02;
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    float * wp = (float *) params->wdata + (ne00 + CACHE_LINE_SIZE_F32) * ith;

    const bool use_f16 = (src1 && src1->type == GGML_TYPE_F16);
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    const bool fused = !params->use_ref && ggml_softmax_fused_enabled();
#endif

    // sinks
    const float * sk = src2 ? (float *)((char *) src2->data) : nullptr;

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                const int64_t i11 = i01;
                const int64_t i12 = i02%ne12;
                const int64_t i13 = i03%ne13;

                // ALiBi
                const uint32_t h = i02; // head
                const float slope = (max_bias > 0.0f) ? h < n_head_log2 ? powf(m0, h + 1) : powf(m1, 2*(h - n_head_log2) + 1) : 1.0f;

                float * sp = (float *)((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
                float * dp = (float *)((char *)  dst->data + i01*nb1  + i02*nb2  + i03*nb3);

                // broadcast the mask across rows
                ggml_fp16_t * mp_f16 = src1 ? (ggml_fp16_t *)((char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13) : NULL;
                float       * mp_f32 = src1 ? (float       *)((char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13) : NULL;

                float max = -INFINITY;
                float * values = wp;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                if (fused) {
                    values = dp;
                    const __m512 vscale = _mm512_set1_ps(scale);
                    const __m512 vslope = _mm512_set1_ps(slope);
                    __m512 vmax = _mm512_set1_ps(-INFINITY);
                    bool has_nan = false;
                    int64_t i = 0;
                    for (; i + 15 < ne00; i += 16) {
                        __m512 v = _mm512_mul_ps(_mm512_loadu_ps(sp + i), vscale);
                        if (mp_f32) {
                            const __m512 mask = use_f16
                                ? _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (mp_f16 + i)))
                                : _mm512_loadu_ps(mp_f32 + i);
                            v = _mm512_fmadd_ps(mask, vslope, v);
                        }
                        _mm512_storeu_ps(dp + i, v);
                        has_nan |= _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q) != 0;
                        vmax = _mm512_max_ps(vmax, v);
                    }
                    max = _mm512_reduce_max_ps(vmax);
                    for (; i < ne00; ++i) {
                        float v = sp[i]*scale;
                        if (mp_f32) {
                            v = fmaf(slope, use_f16 ? GGML_CPU_FP16_TO_FP32(mp_f16[i]) : mp_f32[i], v);
                        }
                        dp[i] = v;
                        has_nan |= isnan(v);
                        max = MAX(max, v);
                    }
                    // Preserve the reference maximum and assertions for exceptional rows.
                    if (has_nan) {
                        ggml_vec_max_f32(ne00, &max, dp);
                    }
                } else
#endif
                {
                    ggml_vec_cpy_f32  (ne00, wp, sp);
                    ggml_vec_scale_f32(ne00, wp, scale);
                    if (mp_f32) {
                        if (use_f16) {
                            for (int i = 0; i < ne00; ++i) {
                                wp[i] += slope*GGML_CPU_FP16_TO_FP32(mp_f16[i]);
                            }
                        } else {
                            for (int i = 0; i < ne00; ++i) {
                                wp[i] += slope*mp_f32[i];
                            }
                        }
                    }
                    ggml_vec_max_f32(ne00, &max, wp);
                }

#ifndef NDEBUG
                for (int i = 0; i < ne00; ++i) {
                    //printf("p[%d] = %f\n", i, p[i]);
                    assert(!isnan(values[i]));
                }
#endif // NDEBUG

                // if we have sinks, make a correction as if they were included in the softmax
                if (sk) {
                    max = MAX(max, sk[i02]);
                }

                ggml_float sum = 0.0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                if (fused && std::isfinite(max)) {
                    const __m512 vmax = _mm512_set1_ps(max);
                    const __m512 cutoff = _mm512_set1_ps(-88.0f);
                    __m512d vsum = _mm512_setzero_pd();
                    int64_t i = 0;
                    for (; i + 15 < ne00; i += 16) {
                        const __m512 v = _mm512_sub_ps(_mm512_loadu_ps(dp + i), vmax);
                        const __mmask16 active = _mm512_cmp_ps_mask(v, cutoff, _CMP_NLT_UQ);
                        const __m512 e = _mm512_maskz_mov_ps(active, ggml_v_expf(_mm512_maskz_mov_ps(active, v)));
                        _mm512_storeu_ps(dp + i, e);
                        vsum = _mm512_add_pd(vsum, _mm512_cvtps_pd(_mm512_castps512_ps256(e)));
                        vsum = _mm512_add_pd(vsum, _mm512_cvtps_pd(_mm512_extractf32x8_ps(e, 1)));
                    }
                    sum = _mm512_reduce_add_pd(vsum);
                    for (; i < ne00; ++i) {
                        const float v = dp[i] - max;
                        dp[i] = v < -88.0f ? 0.0f : expf(v);
                        sum += (ggml_float) dp[i];
                    }
                } else
#endif
                {
                    sum = ggml_vec_soft_max_f32(ne00, dp, values, max);
                }
                if (sk) {
                    sum += (ggml_float) expf(sk[i02] - max);
                }
                assert(sum > 0.0);

                sum = 1.0/sum;
                ggml_vec_scale_f32(ne00, dp, sum);

#ifndef NDEBUG
                for (int i = 0; i < ne00; ++i) {
                    assert(!isnan(dp[i]));
                    assert(!isinf(dp[i]));
                }
#endif // NDEBUG
            }
        }
    }
}

void ggml_compute_forward_soft_max(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_soft_max_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}


// ggml_compute_forward_soft_max_ext_back

static void ggml_compute_forward_soft_max_ext_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(src1));
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_are_same_shape(src1, dst));

    float scale    = 1.0f;
    float max_bias = 0.0f;

    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));

    GGML_ASSERT(max_bias == 0.0f);

    // TODO: handle transposed/permuted matrices

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float *dy = (float *)((char *) src0->data + i1*src0->nb[1]);
        float *y  = (float *)((char *) src1->data + i1*src1->nb[1]);
        float *dx = (float *)((char *) dst->data  + i1*dst->nb[1]);

#ifndef NDEBUG
        for (int i = 0; i < nc; ++i) {
            //printf("p[%d] = %f\n", i, p[i]);
            assert(!isnan(dy[i]));
            assert(!isnan(y[i]));
        }
#endif // NDEBUG
        // Jii = yi - yi*yi
        // Jij = -yi*yj
        // J = diag(y)-y.T*y
        // dx = J * dy
        // dxk = sum_i(Jki * dyi)
        // dxk = sum_i(-yk*yi * dyi) - (-yk*yk)*dyk + (yk - yk*yk)*dyk
        // dxk = sum_i(-yk*yi * dyi) + yk*yk*dyk + yk*dyk - yk*yk*dyk
        // dxk = sum_i(-yk*yi * dyi) + yk*dyk
        // dxk = -yk * sum_i(yi * dyi) + yk*dyk
        // dxk = -yk * dot(y, dy) + yk*dyk
        // dxk = yk * (- dot(y, dy) + dyk)
        // dxk = yk * (dyk - dot(y, dy))
        //
        // post-order:
        // dot_y_dy := dot(y, dy)
        // dx := dy
        // dx := dx - dot_y_dy
        // dx := dx * y

        // linear runtime, no additional memory
        float dot_y_dy = 0;
        ggml_vec_dot_f32  (nc, &dot_y_dy, 0, y, 0, dy, 0, 1);
        ggml_vec_cpy_f32  (nc, dx, dy);
        ggml_vec_acc1_f32 (nc, dx, -dot_y_dy);
        ggml_vec_mul_f32  (nc, dx, dx, y);
        ggml_vec_scale_f32(nc, dx, scale);

#ifndef NDEBUG
        for (int i = 0; i < nc; ++i) {
            assert(!isnan(dx[i]));
            assert(!isinf(dx[i]));
        }
#endif // NDEBUG
    }
}

void ggml_compute_forward_soft_max_ext_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_soft_max_ext_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_clamp

static void ggml_compute_forward_clamp_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    float min;
    float max;
    memcpy(&min, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max, (float *) dst->op_params + 1, sizeof(float));

    const int64_t n  = ggml_nrows(src0);
    const int64_t nc = src0->ne[0];

    const size_t nb00 = src0->nb[0];
    const size_t nb01 = src0->nb[1];

    const size_t nb0 = dst->nb[0];
    const size_t nb1 = dst->nb[1];

    GGML_ASSERT( nb0 == sizeof(float));
    GGML_ASSERT(nb00 == sizeof(float));

    // Wave 17A: row+col split + AVX-512 16-wide clamp (fixes 1T scalar bottleneck on DS41 & Ink2).
    const ggml_rowcol_split split = get_rowcol_split(params, n, nc, sizeof(float));
#if defined(__AVX512F__)
    const __m512 vmin = _mm512_set1_ps(min);
    const __m512 vmax = _mm512_set1_ps(max);
#endif
    for (int64_t t = split.t0; t < split.t1; ++t) {
        int64_t j, c0, c1;
        split.unpack(t, nc, j, c0, c1);
        if (c0 >= c1) {
            continue;
        }
        float * dst_ptr  = (float *) ((char *)  dst->data + j*nb1);
        float * src0_ptr = (float *) ((char *) src0->data + j*nb01);
        int64_t i = c0;
#if defined(__AVX512F__)
        for (; i + 15 < c1; i += 16) {
            const __m512 v = _mm512_loadu_ps(src0_ptr + i);
            _mm512_storeu_ps(dst_ptr + i, _mm512_max_ps(_mm512_min_ps(v, vmax), vmin));
        }
#endif
        for (; i < c1; i++) {
            dst_ptr[i] = MAX(MIN(src0_ptr[i], max), min);
        }
    }
}

static void ggml_compute_forward_clamp_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    float min;
    float max;
    memcpy(&min, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max, (float *) dst->op_params + 1, sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int n  = ggml_nrows(src0);
    const int nc = src0->ne[0];

    const size_t nb00 = src0->nb[0];
    const size_t nb01 = src0->nb[1];

    const size_t nb0 = dst->nb[0];
    const size_t nb1 = dst->nb[1];

    GGML_ASSERT( nb0 == sizeof(ggml_fp16_t));
    GGML_ASSERT(nb00 == sizeof(ggml_fp16_t));

#if defined(GGML_OPT168_CLAMP_F16)
    if (!params->use_ref && opt168_enabled()) {
        for (int j = ith; j < n; j += nth) {
            opt168_clamp_f16(nc, (ggml_fp16_t *) ((char *) dst->data + j*nb1),
                             (const ggml_fp16_t *) ((const char *) src0->data + j*nb01), min, max);
        }
        return;
    }
#endif

    for (int j = ith; j < n; j += nth) {
        ggml_fp16_t * dst_ptr  = (ggml_fp16_t *) ((char *)  dst->data + j*nb1);
        ggml_fp16_t * src0_ptr = (ggml_fp16_t *) ((char *) src0->data + j*nb01);

        for (int i = 0; i < nc; i++) {
            float v = GGML_CPU_FP16_TO_FP32(src0_ptr[i]);
            dst_ptr[i] = GGML_CPU_FP32_TO_FP16(MAX(MIN(v, max), min));
        }
    }
}

void ggml_compute_forward_clamp(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_clamp_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_clamp_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_Q8_K:
        case GGML_TYPE_I8:
        case GGML_TYPE_I16:
        case GGML_TYPE_I32:
        case GGML_TYPE_I64:
        case GGML_TYPE_F64:
        case GGML_TYPE_COUNT:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_rope

static float rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / MAX(0.001f, high - low);
    return 1 - MIN(1, MAX(0, y));
}

// YaRN algorithm based on LlamaYaRNScaledRotaryEmbedding.py from https://github.com/jquesnelle/yarn
// MIT licensed. Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng.
static void rope_yarn(
    float theta_extrap, float freq_scale, float corr_dims[2], int64_t i0, float ext_factor, float mscale,
    float * cos_theta, float * sin_theta) {
    // Get n-d rotational scaling corrected for extrapolation
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = rope_yarn_ramp(corr_dims[0], corr_dims[1], i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        // Get n-d magnitude scaling corrected for interpolation
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    *cos_theta = cosf(theta) * mscale;
    *sin_theta = sinf(theta) * mscale;
}

static void ggml_rope_cache_init(
     float theta_base, float freq_scale, const float * freq_factors, float corr_dims[2], int64_t ne0, float ext_factor, float mscale,
     float * cache, float sin_sign, float theta_scale) {
    // ref: https://github.com/jquesnelle/yarn/blob/master/scaled_rope/LlamaYaRNScaledRotaryEmbedding.py
    float theta = theta_base;
    for (int64_t i0 = 0; i0 < ne0; i0 += 2) {
        const float ff = freq_factors ? freq_factors[i0/2] : 1.0f;
        rope_yarn(
            theta/ff, freq_scale, corr_dims, i0, ext_factor, mscale, &cache[i0 + 0], &cache[i0 + 1]
        );
        cache[i0 + 1] *= sin_sign;

        theta *= theta_scale;
    }
}

static void ggml_mrope_cache_init(
     float theta_base_t, float theta_base_h, float theta_base_w, float theta_base_e, int sections[4], bool is_imrope, bool indep_sects,
     float freq_scale, const float * freq_factors, float corr_dims[2], int64_t ne0, float ext_factor, float mscale,
     float * cache, float sin_sign, float theta_scale) {
    // ref: https://github.com/jquesnelle/yarn/blob/master/scaled_rope/LlamaYaRNScaledRotaryEmbedding.py
    float theta_t = theta_base_t;
    float theta_h = theta_base_h;
    float theta_w = theta_base_w;
    float theta_e = theta_base_e;  // extra position id for vision encoder
    int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
    int sec_w = sections[1] + sections[0];
    int sec_e = sections[2] + sec_w;
    GGML_ASSERT(sect_dims <= ne0);

    for (int64_t i0 = 0; i0 < ne0; i0 += 2) {
        const float ff = freq_factors ? freq_factors[i0/2] : 1.0f;

        int sector = (i0 / 2) % sect_dims;
        if (indep_sects) {
            // compute theta independently for each dim sections
            // (i.e. reset corresponding theta when `i0` go from one section to another)
            if (sector == 0) {
                theta_t = theta_base_t;
            }
            else if (sector == sections[0]) {
                theta_h = theta_base_h;;
            }
            else if (sector == sec_w) {
                theta_w = theta_base_w;
            }
            else if (sector == sec_e) {
                theta_e = theta_base_e;
            }
        }

        float theta = theta_t;
        if (is_imrope) { // qwen3vl apply interleaved mrope
            if (sector % 3 == 1 && sector < 3 * sections[1]) {
                theta = theta_h;
            } else if (sector % 3 == 2 && sector < 3 * sections[2]) {
                theta = theta_w;
            } else if (sector % 3 == 0 && sector < 3 * sections[0]) {
                theta = theta_t;
            } else {
                theta = theta_e;
            }
        } else {
            if (sector >= sections[0] && sector < sec_w) {
                theta = theta_h;
            }
            else if (sector >= sec_w && sector < sec_w + sections[2]) {
                theta = theta_w;
            }
            else if (sector >= sec_w + sections[2]) {
                theta = theta_e;
            }
        }

        rope_yarn(
            theta/ff, freq_scale, corr_dims, i0, ext_factor, mscale, &cache[i0 + 0], &cache[i0 + 1]
        );
        cache[i0 + 1] *= sin_sign;

        theta_t *= theta_scale;
        theta_w *= theta_scale;
        theta_h *= theta_scale;
        theta_e *= theta_scale;
    }
}


static bool ggml_rope_avx512_enabled() {
    static std::atomic<int> enabled{-1};
    int value = enabled.load(std::memory_order_relaxed);
    if (value < 0) {
        const char * env = getenv("GGML_CPU_ROPE_AVX512");
        value = env && strcmp(env, "1") == 0;
        enabled.store(value, std::memory_order_relaxed);
    }
    return value != 0;
}

template<typename T>
static void rotate_pairs(const int64_t n, const int64_t n_offset, const float * cache, const T * src_data, T * dst_data, const int scale = 2) {
  for (int64_t i0 = 0; i0 < n; i0 += 2) {
    const int64_t ic = i0/scale; // hack for GGML_ROPE_TYPE_NORMAL, where we need ic = i0; for all other cases, ic = i0/2

    const float cos_theta = cache[i0 + 0];
    const float sin_theta = cache[i0 + 1];

    const T * const src = src_data + ic;
    T * dst             = dst_data + ic;

    const float x0 = type_conversion_table<T>::to_f32(src[0]);
    const float x1 = type_conversion_table<T>::to_f32(src[n_offset]);

    dst[0]        = type_conversion_table<T>::from_f32(x0*cos_theta - x1*sin_theta);
    dst[n_offset] = type_conversion_table<T>::from_f32(x0*sin_theta + x1*cos_theta);
  }
}

#if defined(__AVX512F__)
static bool ggml_rope_f16_avx512_enabled() {
    static std::atomic<int> cached{-1};
    return ggml_opt_enabled(cached, "GGML_CPU_ROPE_F16_AVX512");
}

static void rotate_pairs_f16_avx512(const int64_t n, const int64_t n_offset, const float * cache,
                                    const ggml_fp16_t * src, ggml_fp16_t * dst, const int scale) {
    const __m512i even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i odd  = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    const __m512i lo   = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    const __m512i hi   = _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m512 c0 = _mm512_loadu_ps(cache + i);
        const __m512 c1 = _mm512_loadu_ps(cache + i + 16);
        const __m512 c = _mm512_permutex2var_ps(c0, even, c1);
        const __m512 s = _mm512_permutex2var_ps(c0, odd, c1);
        __m512 x0, x1;
        if (scale == 1) {
            const __m512 a = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (src + i)));
            const __m512 b = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (src + i + 16)));
            x0 = _mm512_permutex2var_ps(a, even, b);
            x1 = _mm512_permutex2var_ps(a, odd, b);
        } else {
            x0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (src + i/2)));
            x1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (src + i/2 + n_offset)));
        }
        const __m512 y0 = _mm512_fmsub_ps(x0, c, _mm512_mul_ps(x1, s));
        const __m512 y1 = _mm512_fmadd_ps(x0, s, _mm512_mul_ps(x1, c));
        const __m512 a = scale == 1 ? _mm512_permutex2var_ps(y0, lo, y1) : y0;
        const __m512 b = scale == 1 ? _mm512_permutex2var_ps(y0, hi, y1) : y1;
        _mm256_storeu_si256((__m256i *) (dst + i/scale), _mm512_cvtps_ph(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        _mm256_storeu_si256((__m256i *) (dst + i/scale + (scale == 1 ? 16 : n_offset)), _mm512_cvtps_ph(b, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
    rotate_pairs<ggml_fp16_t>(n - i, n_offset, cache + i, src + i/scale, dst + i/scale, scale);
}

static void rotate_pairs_f32_avx512(const int64_t n, const int64_t n_offset, const float * cache,
                                    const float * src, float * dst, const int scale) {
    const __m512i even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i odd  = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    const __m512i lo   = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    const __m512i hi   = _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m512 c0 = _mm512_loadu_ps(cache + i);
        const __m512 c1 = _mm512_loadu_ps(cache + i + 16);
        const __m512 c = _mm512_permutex2var_ps(c0, even, c1);
        const __m512 s = _mm512_permutex2var_ps(c0, odd, c1);
        __m512 x0, x1;
        if (scale == 1) {
            const __m512 a = _mm512_loadu_ps(src + i);
            const __m512 b = _mm512_loadu_ps(src + i + 16);
            x0 = _mm512_permutex2var_ps(a, even, b);
            x1 = _mm512_permutex2var_ps(a, odd, b);
        } else {
            x0 = _mm512_loadu_ps(src + i/2);
            x1 = _mm512_loadu_ps(src + i/2 + n_offset);
        }
        const __m512 y0 = _mm512_fmsub_ps(x0, c, _mm512_mul_ps(x1, s));
        const __m512 y1 = _mm512_fmadd_ps(x0, s, _mm512_mul_ps(x1, c));
        if (scale == 1) {
            _mm512_storeu_ps(dst + i,      _mm512_permutex2var_ps(y0, lo, y1));
            _mm512_storeu_ps(dst + i + 16, _mm512_permutex2var_ps(y0, hi, y1));
        } else {
            _mm512_storeu_ps(dst + i/2, y0);
            _mm512_storeu_ps(dst + i/2 + n_offset, y1);
        }
    }
    rotate_pairs<float>(n - i, n_offset, cache + i, src + i/scale, dst + i/scale, scale);
}
#endif

template<typename T> //float or ggml_fp16_t
static void ggml_compute_forward_rope_flt(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        const bool forward) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_I32);

    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    int sections[4];

    //const int n_past     = ((int32_t *) dst->op_params)[0];
    const int n_dims     = ((int32_t *) dst->op_params)[1];
    const int mode       = ((int32_t *) dst->op_params)[2];
    //const int n_ctx      = ((int32_t *) dst->op_params)[3];
    const int n_ctx_orig = ((int32_t *) dst->op_params)[4];

    memcpy(&freq_base,   (int32_t *) dst->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (int32_t *) dst->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (int32_t *) dst->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (int32_t *) dst->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (int32_t *) dst->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (int32_t *) dst->op_params + 10, sizeof(float));
    memcpy(&sections,    (int32_t *) dst->op_params + 11, sizeof(int)*4);

    GGML_TENSOR_UNARY_OP_LOCALS

    //printf("ne0: %d, ne1: %d, ne2: %d, ne3: %d\n", ne0, ne1, ne2, ne3);
    //printf("n_past = %d, ne2 = %d\n", n_past, ne2);

    GGML_ASSERT(nb0 == nb00);
    GGML_ASSERT(nb0 == sizeof(T));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr = ggml_nrows(dst);

    GGML_ASSERT(n_dims <= ne0);
    GGML_ASSERT(n_dims % 2 == 0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    // row index used to determine which thread to use
    int ir = 0;

    const float theta_scale = powf(freq_base, -2.0f/n_dims);

    float corr_dims[2];
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, corr_dims);

    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE; // qwen3vl apply interleaved mrope
    const bool mrope_used = mode & GGML_ROPE_TYPE_MROPE;  // ggml_rope_multi, note: also true for vision (24 & 8 == true) and for imrope
    const bool is_vision = mode == GGML_ROPE_TYPE_VISION;
    const bool rope_avx512 = ggml_rope_avx512_enabled();
#if defined(__AVX512F__)
    const bool rope_f16_avx512 = src0->type == GGML_TYPE_F16 && !params->use_ref && ggml_rope_f16_avx512_enabled();
    static std::atomic<int> vision_cached{-1};
    const bool vision_avx512 = is_vision && src0->type == GGML_TYPE_F16 && !params->use_ref &&
        ggml_opt_enabled(vision_cached, "GGML_CPU_ROPE_VISION_AVX512");
#endif

    if (mrope_used) {
        GGML_ASSERT(sections[0] > 0 || sections[1] > 0 || sections[2] > 0);
    }

    if (is_vision) {
        GGML_ASSERT(n_dims == ne0/2);
    }

    const float * freq_factors = NULL;
    if (src2 != NULL) {
        GGML_ASSERT(src2->type == GGML_TYPE_F32);
        GGML_ASSERT(src2->ne[0] >= n_dims / 2);
        freq_factors = (const float *) src2->data;
    }

    // backward process uses inverse rotation by cos and sin.
    // cos and sin build a rotation matrix, where the inverse is the transpose.
    // this essentially just switches the sign of sin.
    const float sin_sign = forward ? 1.0f : -1.0f;

    const int32_t * pos = (const int32_t *) src1->data;

    int64_t last_i2 = -1;

    for (int64_t i3 = 0; i3 < ne3; i3++) { // batch
        for (int64_t i2 = 0; i2 < ne2; i2++) { // seq-len
            for (int64_t i1 = 0; i1 < ne1; i1++) { // attn-heads
                if (ir++ < ir0) continue; // skip rows mapped to other threads
                if (ir   > ir1) break;

                float * cache = (float *) params->wdata + (ne0 + CACHE_LINE_SIZE_F32)*ith;
                if (last_i2 != i2) {
                    if (!mrope_used) {
                        const int64_t p = pos[i2];
                        ggml_rope_cache_init(p, freq_scale, freq_factors, corr_dims, rope_avx512 ? MIN(ne0, n_dims) : ne0, ext_factor, attn_factor, cache, sin_sign, theta_scale);
                    }
                    else {
                        const int64_t p_t = pos[i2];
                        const int64_t p_h = pos[i2 + ne2];
                        const int64_t p_w = pos[i2 + ne2 * 2];
                        const int64_t p_e = pos[i2 + ne2 * 3];
                        const int64_t cache_dims = is_vision ? ne0 : n_dims;
                        ggml_mrope_cache_init(
                            p_t, p_h, p_w, p_e, sections, is_imrope, is_vision,
                            freq_scale, freq_factors, corr_dims, cache_dims, ext_factor, attn_factor, cache, sin_sign, theta_scale);
                    }

                    last_i2 = i2;
                }

                T * src = (T *)((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);
                T * dst_data  = (T *)((char *)  dst->data + i3*nb3  + i2*nb2  + i1*nb1);

#if defined(__AVX512F__)
                if (vision_avx512) {
                    rotate_pairs_f16_avx512(ne0, n_dims, cache, (const ggml_fp16_t *) src, (ggml_fp16_t *) dst_data, 2);
                } else if (rope_f16_avx512 &&
                    (mode == GGML_ROPE_TYPE_NORMAL || mode == GGML_ROPE_TYPE_NEOX ||
                     mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE)) {
                    const int scale = mode == GGML_ROPE_TYPE_NORMAL ? 1 : 2;
                    rotate_pairs_f16_avx512(n_dims, scale == 1 ? 1 : n_dims/2, cache,
                                            (const ggml_fp16_t *) src, (ggml_fp16_t *) dst_data, scale);
                } else if (rope_avx512 && (mode == GGML_ROPE_TYPE_NORMAL || mode == GGML_ROPE_TYPE_NEOX ||
                                    mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE) &&
                    src0->type == GGML_TYPE_F32) {
                    const int scale = mode == GGML_ROPE_TYPE_NORMAL ? 1 : 2;
                    rotate_pairs_f32_avx512(n_dims, scale == 1 ? 1 : n_dims/2, cache,
                                            (const float *) src, (float *) dst_data, scale);
                } else
#endif
                switch (mode) {
                    case GGML_ROPE_TYPE_NORMAL:
                        rotate_pairs<T>(n_dims, 1, cache, src, dst_data, 1);
                        break;
                    case GGML_ROPE_TYPE_NEOX:
                    case GGML_ROPE_TYPE_MROPE:
                    case GGML_ROPE_TYPE_IMROPE:
                        rotate_pairs<T>(n_dims, n_dims/2, cache, src, dst_data);
                        break;
                    case GGML_ROPE_TYPE_VISION:
                        rotate_pairs<T>(ne0, n_dims, cache, src, dst_data);
                        break;
                    default:
                        GGML_ABORT("rope type not supported");
                }

                if (!is_vision) {
                    // fill the remain channels with data from src tensor
                    if (rope_avx512 && nb00 == sizeof(T) && nb0 == sizeof(T)) {
                        if (src != dst_data && ne0 > n_dims) {
                            memcpy(dst_data + n_dims, src + n_dims, (ne0 - n_dims)*sizeof(T));
                        }
                    } else for (int64_t i0 = n_dims; i0 < ne0; i0 += 2) {
                        const T * const src = (T *)((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01 + i0*nb00);
                        T * dst_data  = (T *)((char *)  dst->data + i3*nb3  + i2*nb2  + i1*nb1  + i0*nb0);

                        dst_data[0] = src[0];
                        dst_data[1] = src[1];
                    }
                }
            } //attn-heads
        }
    }
}

void ggml_compute_forward_rope(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_rope_flt<ggml_fp16_t>(params, dst, true);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rope_flt<float>(params, dst, true);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// OPT-119 (GGML_CPU_RMS_ROPE_FUSE=1): fused QK-norm RMS_NORM(x) -> MUL(w) -> ROPE (NORMAL/NEOX, F32).
// Each head row is normalized into an L1 scratch row with the exact arithmetic of
// ggml_compute_forward_rms_norm_f32<MUL> (row path; ne00 <= 512 never takes the K-split path) and rotated with
// the exact cache/rotate code of ggml_compute_forward_rope_flt<float>, so the result is bit-identical while the
// intermediate MUL tensor is never written and one graph barrier is dropped.  Caller guarantees: same shapes,
// F32, ne0 <= 512, src/dst rows either disjoint or identical (same data & strides), w/pos/ff disjoint from dst.
void ggml_compute_forward_rms_norm_mul_rope_fused(
        const ggml_compute_params * params,
        const ggml_tensor * rms,
        const ggml_tensor * mul,
        ggml_tensor * rope) {
    const ggml_tensor * x0 = rms->src[0];
    const ggml_tensor * w0 = (mul->src[0] == rms) ? mul->src[1] : mul->src[0];
    const ggml_tensor * ps = rope->src[1];
    const ggml_tensor * ff = rope->src[2];

    float eps;
    memcpy(&eps, rms->op_params, sizeof(float));

    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    const int n_dims     = ((const int32_t *) rope->op_params)[1];
    const int mode       = ((const int32_t *) rope->op_params)[2];
    const int n_ctx_orig = ((const int32_t *) rope->op_params)[4];
    memcpy(&freq_base,   (const int32_t *) rope->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) rope->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) rope->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (const int32_t *) rope->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) rope->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) rope->op_params + 10, sizeof(float));

    GGML_ASSERT(mode == GGML_ROPE_TYPE_NORMAL || mode == GGML_ROPE_TYPE_NEOX);
    GGML_ASSERT(n_dims <= rope->ne[0] && n_dims % 2 == 0 && rope->ne[0] <= 512);

    const int64_t ne0 = x0->ne[0], ne1 = x0->ne[1], ne2 = x0->ne[2], ne3 = x0->ne[3];
    const int64_t ne11 = w0->ne[1], ne12 = w0->ne[2], ne13 = w0->ne[3];
    const int64_t nr = ne1 * ne2 * ne3;
    const int ith = params->ith;
    const int nth = params->nth;
    const int64_t ir0 = (nr * ith) / nth;
    const int64_t ir1 = (nr * (ith + 1)) / nth;

    const float theta_scale = powf(freq_base, -2.0f/n_dims);
    float corr_dims[2];
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, corr_dims);
    const bool rope_avx512 = ggml_rope_avx512_enabled();
    const float * freq_factors = ff ? (const float *) ff->data : NULL;
    const int32_t * pos = (const int32_t *) ps->data;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    const bool zmm = !params->use_ref && ggml_cpu_rms_norm_zmm_enabled();
#endif

    alignas(64) float tmp[512];
    alignas(64) float cache[512];
    int64_t last_i2 = -1;

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i3  = ir / (ne1 * ne2);
        const int64_t rem = ir - i3 * ne1 * ne2;
        const int64_t i2  = rem / ne1;
        const int64_t i1  = rem - i2 * ne1;
        const float * x = (const float *) ((const char *) x0->data + i1*x0->nb[1] + i2*x0->nb[2] + i3*x0->nb[3]);
        const float * w = (const float *) ((const char *) w0->data + (i1 % ne11)*w0->nb[1] + (i2 % ne12)*w0->nb[2] + (i3 % ne13)*w0->nb[3]);
        float * y = (float *) ((char *) rope->data + i1*rope->nb[1] + i2*rope->nb[2] + i3*rope->nb[3]);

        // ---- RMS_NORM * w (bit-identical to ggml_compute_forward_rms_norm_f32<MUL> row path) ----
#if defined(__AVX512F__) && defined(__AVX512DQ__)
        if (zmm) {
            __m512d a0 = _mm512_setzero_pd(), a1 = a0, a2 = a0, a3 = a0;
            int64_t i = 0;
            for (; i + 32 <= ne0; i += 32) {
                __m512 v = _mm512_loadu_ps(x + i);
                __m512 u = _mm512_loadu_ps(x + i + 16);
                v = _mm512_mul_ps(v, v);
                u = _mm512_mul_ps(u, u);
                a0 = _mm512_add_pd(a0, _mm512_cvtps_pd(_mm512_castps512_ps256(v)));
                a1 = _mm512_add_pd(a1, _mm512_cvtps_pd(_mm512_extractf32x8_ps(v, 1)));
                a2 = _mm512_add_pd(a2, _mm512_cvtps_pd(_mm512_castps512_ps256(u)));
                a3 = _mm512_add_pd(a3, _mm512_cvtps_pd(_mm512_extractf32x8_ps(u, 1)));
            }
            for (; i + 8 <= ne0; i += 8) {
                const __m256 q = _mm256_loadu_ps(x + i);
                a0 = _mm512_add_pd(a0, _mm512_cvtps_pd(_mm256_mul_ps(q, q)));
            }
            ggml_float sum = _mm512_reduce_add_pd(_mm512_add_pd(_mm512_add_pd(a0, a1), _mm512_add_pd(a2, a3)));
            for (; i < ne0; ++i) {
                sum += (ggml_float)(x[i] * x[i]);
            }
            const float mean  = sum/ne0;
            const float scale = 1.0f/sqrtf(mean + eps);
            const __m512 vs = _mm512_set1_ps(scale);
            int64_t k = 0;
            for (; k + 16 <= ne0; k += 16) {
                _mm512_store_ps(tmp + k, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + k), vs), _mm512_loadu_ps(w + k)));
            }
            for (; k < ne0; ++k) {
                tmp[k] = x[k] * scale * w[k];
            }
        } else
#endif
        {
            double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0, sum3 = 0.0;
            double sum4 = 0.0, sum5 = 0.0, sum6 = 0.0, sum7 = 0.0;
            int64_t i00 = 0;
            for (; i00 + 7 < ne0; i00 += 8) {
                sum0 += (double)(x[i00 + 0] * x[i00 + 0]);
                sum1 += (double)(x[i00 + 1] * x[i00 + 1]);
                sum2 += (double)(x[i00 + 2] * x[i00 + 2]);
                sum3 += (double)(x[i00 + 3] * x[i00 + 3]);
                sum4 += (double)(x[i00 + 4] * x[i00 + 4]);
                sum5 += (double)(x[i00 + 5] * x[i00 + 5]);
                sum6 += (double)(x[i00 + 6] * x[i00 + 6]);
                sum7 += (double)(x[i00 + 7] * x[i00 + 7]);
            }
            ggml_float sum = sum0;
            sum += sum1; sum += sum2; sum += sum3; sum += sum4; sum += sum5; sum += sum6; sum += sum7;
            for (; i00 < ne0; i00++) {
                sum += (ggml_float)(x[i00] * x[i00]);
            }
            const float mean  = sum/ne0;
            const float scale = 1.0f/sqrtf(mean + eps);
            for (int64_t k = 0; k < ne0; k++) {
                tmp[k] = x[k] * scale * w[k];
            }
        }

        // ---- ROPE (bit-identical to ggml_compute_forward_rope_flt<float>, forward) ----
        if (last_i2 != i2) {
            ggml_rope_cache_init(pos[i2], freq_scale, freq_factors, corr_dims, rope_avx512 ? MIN(ne0, n_dims) : ne0,
                                 ext_factor, attn_factor, cache, 1.0f, theta_scale);
            last_i2 = i2;
        }
#if defined(__AVX512F__)
        if (rope_avx512) {
            const int scale = mode == GGML_ROPE_TYPE_NORMAL ? 1 : 2;
            rotate_pairs_f32_avx512(n_dims, scale == 1 ? 1 : n_dims/2, cache, tmp, y, scale);
        } else
#endif
        if (mode == GGML_ROPE_TYPE_NORMAL) {
            rotate_pairs<float>(n_dims, 1, cache, tmp, y, 1);
        } else {
            rotate_pairs<float>(n_dims, n_dims/2, cache, tmp, y);
        }
        if (ne0 > n_dims) {
            memcpy(y + n_dims, tmp + n_dims, (ne0 - n_dims)*sizeof(float));
        }
    }
}

// ggml_compute_forward_rope_back

void ggml_compute_forward_rope_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_rope_flt<ggml_fp16_t>(params, dst, false);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rope_flt<float>(params, dst, false);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// OPT-35 (GGML_CPU_ROPE_CONCAT_AVX512=1, default OFF): OPT-20 AVX-512 rotate + cache bounded to MIN(ne0, n_dims)
// (cache entries >= n_dims are never read: the tail is memcpy'd).
static bool ggml_rope_concat_avx512_enabled() {
#if defined(__AVX512F__)
    static std::atomic<int> rc_avx512_cached{-1};
    int rc_v = rc_avx512_cached.load(std::memory_order_relaxed);
    if (rc_v < 0) {
        const char * e = getenv("GGML_CPU_ROPE_CONCAT_AVX512");
        rc_v = (e && strcmp(e, "1") == 0) ? 1 : 0;
        rc_avx512_cached.store(rc_v, std::memory_order_relaxed);
    }
    return rc_v != 0;
#else
    return false;
#endif
}

struct ggml_rope_concat_setup {
    float freq_scale, ext_factor, attn_factor, theta_scale, sin_sign;
    float corr_dims[2];
    int n_dims, mode;
    int64_t pe_ne0, nope_ne0, cache_ne0;
    const float * freq_factors;
    const int32_t * pos;
    bool avx512;
};

static void ggml_rope_concat_setup_init(ggml_rope_concat_setup & st, const ggml_tensor * rope_node,
        const ggml_tensor * nope_src, int forward) {
    float freq_base, beta_fast, beta_slow;
    st.n_dims            = ((const int32_t *) rope_node->op_params)[1];
    st.mode              = ((const int32_t *) rope_node->op_params)[2];
    const int n_ctx_orig = ((const int32_t *) rope_node->op_params)[4];
    memcpy(&freq_base,      (const int32_t *) rope_node->op_params +  5, sizeof(float));
    memcpy(&st.freq_scale,  (const int32_t *) rope_node->op_params +  6, sizeof(float));
    memcpy(&st.ext_factor,  (const int32_t *) rope_node->op_params +  7, sizeof(float));
    memcpy(&st.attn_factor, (const int32_t *) rope_node->op_params +  8, sizeof(float));
    memcpy(&beta_fast,      (const int32_t *) rope_node->op_params +  9, sizeof(float));
    memcpy(&beta_slow,      (const int32_t *) rope_node->op_params + 10, sizeof(float));
    st.pe_ne0      = rope_node->ne[0];
    st.nope_ne0    = nope_src->ne[0];
    st.theta_scale = powf(freq_base, -2.0f / st.n_dims);
    ggml_rope_yarn_corr_dims(st.n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, st.corr_dims);
    st.freq_factors = rope_node->src[2] ? (const float *) rope_node->src[2]->data : nullptr;
    st.sin_sign     = forward ? 1.0f : -1.0f;
    st.pos          = (const int32_t *) rope_node->src[1]->data;
    st.avx512       = ggml_rope_concat_avx512_enabled();
    st.cache_ne0    = st.avx512 ? MIN(st.pe_ne0, (int64_t) st.n_dims) : st.pe_ne0;
}

static inline void ggml_rope_concat_cache(const ggml_rope_concat_setup & st, int64_t i2, float * cache) {
    float corr_dims[2] = { st.corr_dims[0], st.corr_dims[1] };
    ggml_rope_cache_init(st.pos[i2], st.freq_scale, st.freq_factors, corr_dims, st.cache_ne0,
            st.ext_factor, st.attn_factor, cache, st.sin_sign, st.theta_scale);
}

// One output row: [nope_row | rope(pe_row)] -> dst_row (nope_ne0 + pe_ne0 floats).
static inline void ggml_rope_concat_row(const ggml_rope_concat_setup & st, const float * cache,
        const float * nope_row, const float * pe_row, float * dst_row) {
    memcpy(dst_row, nope_row, (size_t) st.nope_ne0 * sizeof(float));
    float * dst_pe = dst_row + st.nope_ne0;
    const int n_dims = st.n_dims;
#if defined(__AVX512F__)
    if (st.avx512) {
        if (st.mode == GGML_ROPE_TYPE_NORMAL) {
            rotate_pairs_f32_avx512(n_dims, 1, cache, pe_row, dst_pe, 1);
        } else {
            rotate_pairs_f32_avx512(n_dims, n_dims / 2, cache, pe_row, dst_pe, 2);
        }
    } else
#endif
    if (st.mode == GGML_ROPE_TYPE_NORMAL) {
        rotate_pairs<float>(n_dims, 1, cache, pe_row, dst_pe, 1);
    } else {
        rotate_pairs<float>(n_dims, n_dims / 2, cache, pe_row, dst_pe);
    }
    if (n_dims < st.pe_ne0) {
        memcpy(dst_pe + n_dims, pe_row + n_dims, (size_t) (st.pe_ne0 - n_dims) * sizeof(float));
    }
}

// Wave 21B (GGML_CPU_DS41_ROPE_CONCAT_FUSE): Pure-CPU fused ROPE[_BACK](pe) + CONCAT(nope, rope, dim=0)
// Eliminates intermediate rope buffer R+W and 1 barrier per call (~128 barriers/tok on DS41).
void ggml_compute_forward_rope_concat_fused(
        const ggml_compute_params * params,
        const ggml_tensor * rope_node,
        const ggml_tensor * nope_src,
        ggml_tensor * concat_dst,
        int forward) {

    const ggml_tensor * src0 = rope_node->src[0];

    ggml_rope_concat_setup st;
    ggml_rope_concat_setup_init(st, rope_node, nope_src, forward);

    const int64_t ne1 = concat_dst->ne[1];
    const int64_t ne2 = concat_dst->ne[2];
    const int64_t ne3 = concat_dst->ne[3];

    const int ith = params->ith;
    const int nth = params->nth;
    const int nr  = (int) (ne1 * ne2 * ne3);
    const int dr  = (nr + nth - 1) / nth;
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    float cache[512];
    int64_t last_i2 = -1;

    for (int ir = ir0; ir < ir1; ++ir) {
        const int64_t i3  = ir / (ne2 * ne1);
        const int64_t rem = ir - i3 * (ne2 * ne1);
        const int64_t i2  = rem / ne1;
        const int64_t i1  = rem - i2 * ne1;

        if (last_i2 != i2) {
            ggml_rope_concat_cache(st, i2, cache);
            last_i2 = i2;
        }

        const float * nope_row = (const float *) ((const char *) nope_src->data + i3 * nope_src->nb[3] + i2 * nope_src->nb[2] + i1 * nope_src->nb[1]);
        const float * pe_row   = (const float *) ((const char *) src0->data     + i3 * src0->nb[3]     + i2 * src0->nb[2]     + i1 * src0->nb[1]);
        float       * dst_row  = (float *)       ((char *)       concat_dst->data + i3 * concat_dst->nb[3] + i2 * concat_dst->nb[2] + i1 * concat_dst->nb[1]);

        ggml_rope_concat_row(st, cache, nope_row, pe_row, dst_row);
    }
}

// OPT-164 (GGML_CPU_DS41_MLA_STORE_FUSE=1, default OFF): ROPE + CONCAT + [VIEW/RESHAPE] + SET_ROWS(K_cache).
// Each flattened concat row r is built in a stack buffer (same per-row code as Wave 21B) and stored with
// from_float into K_cache row idx[r] -- bit-identical to the unfused SET_ROWS (from_float is block/element-local).
// Rows are owned by destination (idx % nth): every thread scans rows in order, so duplicate indices keep
// sequential last-writer-wins semantics with no barrier and no concat scratch round-trip.
void ggml_compute_forward_rope_concat_set_rows_fused(
        const ggml_compute_params * params,
        const ggml_tensor * rope_node,
        const ggml_tensor * nope_src,
        const ggml_tensor * concat_shape,
        ggml_tensor * set_rows_dst,
        const ggml_tensor * idxs,
        int forward) {

    const ggml_tensor * src0 = rope_node->src[0];

    ggml_rope_concat_setup st;
    ggml_rope_concat_setup_init(st, rope_node, nope_src, forward);

    const int64_t ne1 = concat_shape->ne[1];
    const int64_t ne2 = concat_shape->ne[2];
    const int64_t ne3 = concat_shape->ne[3];
    const int64_t nr  = ne1 * ne2 * ne3;
    const int64_t nc  = set_rows_dst->ne[0];
    const int64_t n_dst_rows = set_rows_dst->ne[1];

    GGML_ASSERT(nc == st.nope_ne0 + st.pe_ne0 && nc <= 1024);

    const int64_t ith = params->ith;
    const int64_t nth = params->nth;
    const bool idx64 = idxs->type == GGML_TYPE_I64;

    ggml_from_float_t const from_float = ggml_get_type_traits_cpu(set_rows_dst->type)->from_float;

    alignas(64) float row[1024 + 16];
    float cache[512];
    int64_t last_i2 = -1;

    for (int64_t ir = 0; ir < nr; ++ir) {
        const int64_t d = idx64 ? ((const int64_t *) idxs->data)[ir] : (int64_t) ((const int32_t *) idxs->data)[ir];
        GGML_ASSERT(d >= 0 && d < n_dst_rows);
        if (d % nth != ith) {
            continue;
        }

        const int64_t i3  = ir / (ne2 * ne1);
        const int64_t rem = ir - i3 * (ne2 * ne1);
        const int64_t i2  = rem / ne1;
        const int64_t i1  = rem - i2 * ne1;

        if (last_i2 != i2) {
            ggml_rope_concat_cache(st, i2, cache);
            last_i2 = i2;
        }

        const float * nope_row = (const float *) ((const char *) nope_src->data + i3 * nope_src->nb[3] + i2 * nope_src->nb[2] + i1 * nope_src->nb[1]);
        const float * pe_row   = (const float *) ((const char *) src0->data     + i3 * src0->nb[3]     + i2 * src0->nb[2]     + i1 * src0->nb[1]);

        ggml_rope_concat_row(st, cache, nope_row, pe_row, row);
        from_float(row, (char *) set_rows_dst->data + d * set_rows_dst->nb[1], nc);
    }
}

// OPT-163 (GGML_CPU_ROPE_SET_ROWS_FUSE=1, default OFF): fused ROPE(K, F32) -> [views] -> SET_ROWS(K cache).
// Each rope row is rotated into an L1 scratch row and stored straight into its cache row via from_float:
// no K_roped round-trip, no barrier between the two ops.  Bit-exact: identical cache values, identical
// rotate kernel selection (GGML_CPU_ROPE_AVX512), identical per-block from_float (slots are block-aligned).
// uniq != 0 (indices strictly increasing per idx row) -> token-major split like ROPE; otherwise every
// thread owns a set of columns and visits all tokens in order (duplicate-index last-writer semantics kept).
void ggml_compute_forward_rope_set_rows_fused(
        const ggml_compute_params * params,
        const ggml_tensor * rope,
        ggml_tensor * sr,
        int uniq) {

    const ggml_tensor * x   = rope->src[0];
    const ggml_tensor * pt  = rope->src[1];
    const ggml_tensor * fft = rope->src[2];
    const ggml_tensor * s0  = sr->src[0];
    const ggml_tensor * ix  = sr->src[1];

    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    int sections[4];
    const int n_dims     = ((const int32_t *) rope->op_params)[1];
    const int mode       = ((const int32_t *) rope->op_params)[2];
    const int n_ctx_orig = ((const int32_t *) rope->op_params)[4];
    memcpy(&freq_base,   (const int32_t *) rope->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) rope->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) rope->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (const int32_t *) rope->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) rope->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) rope->op_params + 10, sizeof(float));
    memcpy(&sections,    (const int32_t *) rope->op_params + 11, sizeof(int)*4);

    const float theta_scale = powf(freq_base, -2.0f/n_dims);
    float corr_dims[2];
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, corr_dims);

    const bool is_imrope  = mode == GGML_ROPE_TYPE_IMROPE;
    const bool mrope_used = mode & GGML_ROPE_TYPE_MROPE;
    const bool rope_avx512 = ggml_rope_avx512_enabled();
    GGML_UNUSED(rope_avx512);
    const float * freq_factors = fft ? (const float *) fft->data : nullptr;
    const int32_t * pos = (const int32_t *) pt->data;

    const int64_t d    = rope->ne[0];
    const int64_t rne1 = rope->ne[1];
    const int64_t rne2 = rope->ne[2];
    const size_t  rnb1 = rope->nb[1];
    const int64_t S    = s0->ne[0]/d;
    const int64_t T    = s0->ne[1];
    const int64_t P2   = s0->ne[2];
    const int64_t P    = s0->ne[2]*s0->ne[3];
    const size_t  base = (size_t) ((const char *) s0->data - (const char *) rope->data);
    const size_t  slot_bytes = ggml_row_size(sr->type, d);
    const bool    idx64 = ix->type == GGML_TYPE_I64;
    ggml_from_float_t const from_float = ggml_get_type_traits_cpu(sr->type)->from_float;
    const int64_t cache_ne0 = MIN(d, (int64_t) n_dims);

    alignas(64) float cache[1024];
    alignas(64) float row[1024];
    int64_t last_i2 = -1;

    // span(i, p, k0, k1): slots k0..k1-1 of SET_ROWS source row (i, p); the rope rows behind consecutive slots
    // are consecutive, so (i1, i2, i3) are decoded once per span and then carry-incremented.
    auto span = [&](int64_t i, int64_t p, int64_t k0, int64_t k1) {
        const int64_t i02 = p % P2;
        const int64_t i03 = p / P2;
        const size_t off = base + i*s0->nb[1] + i02*s0->nb[2] + i03*s0->nb[3];
        const int64_t r  = (int64_t) (off/rnb1) + k0;
        int64_t i1 = r % rne1;
        int64_t i2 = (r / rne1) % rne2;
        int64_t i3 = r / (rne1*rne2);
        const char * ip = (const char *) ix->data + i*ix->nb[0] + (i02 % ix->ne[1])*ix->nb[1] + (i03 % ix->ne[2])*ix->nb[2];
        const int64_t i1d = idx64 ? *(const int64_t *) ip : (int64_t) *(const int32_t *) ip;
        char * dst = (char *) sr->data + i1d*sr->nb[1] + i02*sr->nb[2] + i03*sr->nb[3] + k0*slot_bytes;
        for (int64_t k = k0; k < k1; ++k, dst += slot_bytes) {
            if (i2 != last_i2) {
                if (!mrope_used) {
                    ggml_rope_cache_init(pos[i2], freq_scale, freq_factors, corr_dims, cache_ne0, ext_factor, attn_factor,
                                         cache, 1.0f, theta_scale);
                } else {
                    ggml_mrope_cache_init(pos[i2], pos[i2 + rne2], pos[i2 + rne2*2], pos[i2 + rne2*3], sections, is_imrope, false,
                                          freq_scale, freq_factors, corr_dims, n_dims, ext_factor, attn_factor, cache, 1.0f, theta_scale);
                }
                last_i2 = i2;
            }
            const float * src = (const float *) ((const char *) x->data + i1*x->nb[1] + i2*x->nb[2] + i3*x->nb[3]);
#if defined(__AVX512F__)
            if (rope_avx512) {
                if (mode == GGML_ROPE_TYPE_NORMAL) {
                    rotate_pairs_f32_avx512(n_dims, 1, cache, src, row, 1);
                } else {
                    rotate_pairs_f32_avx512(n_dims, n_dims/2, cache, src, row, 2);
                }
            } else
#endif
            if (mode == GGML_ROPE_TYPE_NORMAL) {
                rotate_pairs<float>(n_dims, 1, cache, src, row, 1);
            } else {
                rotate_pairs<float>(n_dims, n_dims/2, cache, src, row);
            }
            if (d > n_dims) {
                memcpy(row + n_dims, src + n_dims, (size_t) (d - n_dims)*sizeof(float));
            }
            from_float(row, dst, d);
            if (++i1 == rne1) {
                i1 = 0;
                if (++i2 == rne2) {
                    i2 = 0;
                    ++i3;
                }
            }
        }
    };

    const int ith = params->ith;
    const int nth = params->nth;
    if (uniq) {
        // token-major split over U = T*P*S slots, walked span by span
        const int64_t PS = P*S;
        const int64_t U  = T*PS;
        const int64_t du = (U + nth - 1)/nth;
        const int64_t u0 = MIN(U, du*ith);
        const int64_t u1 = MIN(U, u0 + du);
        int64_t u = u0;
        while (u < u1) {
            const int64_t i   = u / PS;
            const int64_t rem = u % PS;
            const int64_t p   = rem / S;
            const int64_t k0  = rem % S;
            const int64_t k1  = MIN(S, k0 + (u1 - u));
            span(i, p, k0, k1);
            u += k1 - k0;
        }
    } else {
        // column split (column = (p, k)); every thread visits all tokens in order -> last-writer semantics kept
        const int64_t C  = P*S;
        const int64_t dc = (C + nth - 1)/nth;
        const int64_t c0 = MIN(C, dc*ith);
        const int64_t c1 = MIN(C, c0 + dc);
        for (int64_t i = 0; i < T && c0 < c1; ++i) {
            int64_t c = c0;
            while (c < c1) {
                const int64_t p  = c / S;
                const int64_t k0 = c % S;
                const int64_t k1 = MIN(S, k0 + (c1 - c));
                span(i, p, k0, k1);
                c += k1 - k0;
            }
        }
    }
}

// ggml_compute_forward_conv_transpose_1d

#if defined(__AVX512F__)
// OPT-109: out[i10*s0+k] += sum_c W[k][c] * X[c][i10]; 16 input positions per ZMM, KB taps in registers.
template <int KB>
static inline void conv_t1d_f32_avx512_blk(const float * wk, int64_t cin, const char * x, size_t nbx,
        int64_t i10, __mmask16 m, int64_t s0, float * dst_data) {
    __m512 acc[KB];
    _Pragma("GCC unroll 16")
    for (int k = 0; k < KB; k++) acc[k] = _mm512_setzero_ps();
    for (int64_t c = 0; c < cin; c++) {
        const __m512 xv = _mm512_maskz_loadu_ps(m, (const float *)(x + c*nbx) + i10);
        _Pragma("GCC unroll 16")
        for (int k = 0; k < KB; k++) {
            acc[k] = _mm512_fmadd_ps(_mm512_set1_ps(wk[k*cin + c]), xv, acc[k]);
        }
    }
    alignas(64) float tmp[KB][16];
    _Pragma("GCC unroll 16")
    for (int k = 0; k < KB; k++) _mm512_store_ps(tmp[k], acc[k]);
    const int n = __builtin_popcount((unsigned) m);
    for (int j = 0; j < n; j++) {
        float * d = dst_data + (i10 + j)*s0;
        _Pragma("GCC unroll 16")
        for (int k = 0; k < KB; k++) d[k] += tmp[k][j];
    }
}

static void conv_t1d_f32_avx512_row(const float * wrow, int64_t K, int64_t cin, const char * x, size_t nbx,
        int64_t L, int64_t s0, float * dst_data) {
    for (int64_t i10 = 0; i10 < L; i10 += 16) {
        const int64_t rem = L - i10;
        const __mmask16 m = rem >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << rem) - 1);
        for (int64_t k = 0; k < K; k += 16) {
            const float * w = wrow + k*cin;
            float * d = dst_data + k;
            switch ((int) (K - k < 16 ? K - k : 16)) {
                case 1: conv_t1d_f32_avx512_blk<1>(w, cin, x, nbx, i10, m, s0, d); break;
                case 2: conv_t1d_f32_avx512_blk<2>(w, cin, x, nbx, i10, m, s0, d); break;
                case 3: conv_t1d_f32_avx512_blk<3>(w, cin, x, nbx, i10, m, s0, d); break;
                case 4: conv_t1d_f32_avx512_blk<4>(w, cin, x, nbx, i10, m, s0, d); break;
                case 5: conv_t1d_f32_avx512_blk<5>(w, cin, x, nbx, i10, m, s0, d); break;
                case 6: conv_t1d_f32_avx512_blk<6>(w, cin, x, nbx, i10, m, s0, d); break;
                case 7: conv_t1d_f32_avx512_blk<7>(w, cin, x, nbx, i10, m, s0, d); break;
                case 8: conv_t1d_f32_avx512_blk<8>(w, cin, x, nbx, i10, m, s0, d); break;
                case 9: conv_t1d_f32_avx512_blk<9>(w, cin, x, nbx, i10, m, s0, d); break;
                case 10: conv_t1d_f32_avx512_blk<10>(w, cin, x, nbx, i10, m, s0, d); break;
                case 11: conv_t1d_f32_avx512_blk<11>(w, cin, x, nbx, i10, m, s0, d); break;
                case 12: conv_t1d_f32_avx512_blk<12>(w, cin, x, nbx, i10, m, s0, d); break;
                case 13: conv_t1d_f32_avx512_blk<13>(w, cin, x, nbx, i10, m, s0, d); break;
                case 14: conv_t1d_f32_avx512_blk<14>(w, cin, x, nbx, i10, m, s0, d); break;
                case 15: conv_t1d_f32_avx512_blk<15>(w, cin, x, nbx, i10, m, s0, d); break;
                case 16: conv_t1d_f32_avx512_blk<16>(w, cin, x, nbx, i10, m, s0, d); break;
            }
        }
    }
}
#endif

static void ggml_compute_forward_conv_transpose_1d_f16_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const int nk = ne00*ne01*ne02;

    GGML_ASSERT(nb00 == sizeof(ggml_fp16_t));
    GGML_ASSERT(nb10 == sizeof(float));

    if (ith == 0) {
        memset(params->wdata, 0, params->wsize);

        // permute kernel data (src0) from (K x Cout x Cin) to (Cin x K x Cout)
        {
            ggml_fp16_t * const wdata = (ggml_fp16_t *) params->wdata + 0;

            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    const ggml_fp16_t * const src = (ggml_fp16_t *)((char *) src0->data + i02*nb02 + i01*nb01);
                    ggml_fp16_t * dst_data = wdata + i01*ne00*ne02;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        dst_data[i00*ne02 + i02] = src[i00];
                    }
                }
            }
        }

        // permute source data (src1) from (L x Cin) to (Cin x L)
        {
            ggml_fp16_t * const wdata = (ggml_fp16_t *) params->wdata + nk;
            ggml_fp16_t * dst_data = wdata;

            for (int64_t i11 = 0; i11 < ne11; i11++) {
                const float * const src = (float *)((char *) src1->data + i11*nb11);
                for (int64_t i10 = 0; i10 < ne10; i10++) {
                    dst_data[i10*ne11 + i11] = GGML_CPU_FP32_TO_FP16(src[i10]);
                }
            }
        }

        // need to zero dst since we are accumulating into it
        memset(dst->data, 0, ggml_nbytes(dst));
    }
    ggml_barrier(params->threadpool);

    const int32_t s0 = ((const int32_t*)(dst->op_params))[0];

    // total rows in dst
    const int nr = ne1;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    ggml_fp16_t * const wdata     = (ggml_fp16_t *) params->wdata + 0;
    ggml_fp16_t * const wdata_src = wdata + nk;

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * dst_data = (float *)((char *) dst->data + i1*nb1);
        ggml_fp16_t * wdata_kernel = wdata + i1*ne02*ne00;
        for (int i10 = 0; i10 < ne10; i10++) {
            const int i1n = i10*ne11;
            for (int i00 = 0; i00 < ne00; i00++) {
                float v = 0;
                ggml_vec_dot_f16(ne02, &v, 0,
                        (ggml_fp16_t *)    wdata_src + i1n, 0,
                        (ggml_fp16_t *) wdata_kernel + i00*ne02, 0, 1);
                dst_data[i10*s0 + i00] += v;
            }
        }
    }
}

static void ggml_compute_forward_conv_transpose_1d_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const int nk = ne00*ne01*ne02;

    GGML_ASSERT(nb00 == sizeof(float));
    GGML_ASSERT(nb10 == sizeof(float));

    if (ith == 0) {
        memset(params->wdata, 0, params->wsize);

        // prepare kernel data (src0) from (K x Cout x Cin) to (Cin x K x Cout)
        {
            float * const wdata = (float *) params->wdata + 0;

            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    const float * const src = (float *)((char *) src0->data + i02*nb02 + i01*nb01);
                    float * dst_data = wdata + i01*ne00*ne02;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        dst_data[i00*ne02 + i02] = src[i00];
                    }
                }
            }
        }

        // prepare source data (src1)
        {
            float * const wdata = (float *) params->wdata + nk;
            float * dst_data = wdata;

            for (int64_t i11 = 0; i11 < ne11; i11++) {
                const float * const src = (float *)((char *) src1->data + i11*nb11);
                for (int64_t i10 = 0; i10 < ne10; i10++) {
                    dst_data[i10*ne11 + i11] = src[i10];
                }
            }
        }

        // need to zero dst since we are accumulating into it
        memset(dst->data, 0, ggml_nbytes(dst));
    }
    ggml_barrier(params->threadpool);

    const int32_t s0 = ((const int32_t*)(dst->op_params))[0];

    // total rows in dst
    const int nr = ne1;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    float * const wdata     = (float *) params->wdata + 0;
    float * const wdata_src = wdata + nk;

    // OPT-109 (GGML_CPU_CONV_TRANSPOSE_1D_AVX512=1, default OFF): 16 input positions per ZMM x up to 16 taps in
    // registers, reading src1 rows directly (contiguous along L) instead of per-tap ggml_vec_dot_f32.
#if defined(__AVX512F__)
    {
        static std::atomic<int> ct1d_avx512_cached{-1};
        int ct_v = ct1d_avx512_cached.load(std::memory_order_relaxed);
        if (ct_v < 0) {
            const char * e = getenv("GGML_CPU_CONV_TRANSPOSE_1D_AVX512");
            ct_v = (e && strcmp(e, "1") == 0) ? 1 : 0;
            ct1d_avx512_cached.store(ct_v, std::memory_order_relaxed);
        }
        if (ct_v && !params->use_ref) {
            for (int i1 = ir0; i1 < ir1; i1++) {
                float * dst_data = (float *)((char *) dst->data + i1*nb1);
                conv_t1d_f32_avx512_row(wdata + (int64_t) i1*ne02*ne00, ne00, ne02,
                        (const char *) src1->data, nb11, ne10, s0, dst_data);
            }
            return;
        }
    }
#endif

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * dst_data = (float *)((char *) dst->data + i1*nb1);
        float * wdata_kernel = wdata + i1*ne02*ne00;
        for (int i10 = 0; i10 < ne10; i10++) {
            const int i1n = i10*ne11;
            for (int i00 = 0; i00 < ne00; i00++) {
                float v = 0;
                ggml_vec_dot_f32(ne02, &v, 0,
                        wdata_src + i1n, 0,
                        wdata_kernel + i00*ne02, 0, 1);
                dst_data[i10*s0 + i00] += v;
            }
        }
    }
}

void ggml_compute_forward_conv_transpose_1d(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_conv_transpose_1d_f16_f32(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_conv_transpose_1d_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_im2col_f32
// src0: kernel [OC, IC, KH, KW]
// src1: image [N, IC, IH, IW]
// dst:  result [N, OH, OW, IC*KH*KW]
static void ggml_compute_forward_im2col_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t s1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[2];
    const int32_t p1 = ((const int32_t *)(dst->op_params))[3];
    const int32_t d0 = ((const int32_t *)(dst->op_params))[4];
    const int32_t d1 = ((const int32_t *)(dst->op_params))[5];
    const bool is_2D = ((const int32_t *)(dst->op_params))[6] == 1;

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t N  = is_2D ? ne13 : ne12;
    const int64_t IC = is_2D ? ne12 : ne11;
    const int64_t IH = is_2D ? ne11 : 1;
    const int64_t IW = ne10;

    const int64_t KH = is_2D ? ne01 : 1;
    const int64_t KW = ne00;

    const int64_t OH = is_2D ? ne2 : 1;
    const int64_t OW = ne1;

    int ofs0 = is_2D ? nb13 : nb12;
    int ofs1 = is_2D ? nb12 : nb11;

    GGML_ASSERT(nb10 == sizeof(float));

    // im2col: [N, IC, IH, IW] => [N, OH, OW, IC*KH*KW]
    {
        float * const wdata = (float *) dst->data;

        for (int64_t in = 0; in < N; in++) {
            for (int64_t ioh = 0; ioh < OH; ioh++) { // 1
                for (int64_t iow = 0; iow < OW; iow++) {
                    for (int64_t iic = ith; iic < IC; iic += nth) {

                        // micro kernel
                        float * dst_data = wdata + (in*OH*OW + ioh*OW + iow)*(IC*KH*KW); // [IC, KH, KW]
                        const float * const src_data = (float *)((char *) src1->data + in*ofs0 + iic*ofs1); // [IH, IW]

                        for (int64_t ikh = 0; ikh < KH; ikh++) {  // 1
                            for (int64_t ikw = 0; ikw < KW; ikw++) {
                                const int64_t iiw = iow*s0 + ikw*d0 - p0;
                                const int64_t iih = ioh*s1 + ikh*d1 - p1;

                                if (iih < 0 || iih >= IH || iiw < 0 || iiw >= IW) {
                                    dst_data[iic*(KH*KW) + ikh*KW + ikw] = 0;
                                } else {
                                    dst_data[iic*(KH*KW) + ikh*KW + ikw] = (src_data[iih*IW + iiw]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}


// ggml_compute_forward_im2col_f16
// src0: kernel [OC, IC, KH, KW]
// src1: image [N, IC, IH, IW]
// dst:  result [N, OH, OW, IC*KH*KW]
static void ggml_compute_forward_im2col_f16(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src1->type == GGML_TYPE_F16 || src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F16);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t s1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[2];
    const int32_t p1 = ((const int32_t *)(dst->op_params))[3];
    const int32_t d0 = ((const int32_t *)(dst->op_params))[4];
    const int32_t d1 = ((const int32_t *)(dst->op_params))[5];
    const bool is_2D = ((const int32_t *)(dst->op_params))[6] == 1;

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t N  = is_2D ? ne13 : ne12;
    const int64_t IC = is_2D ? ne12 : ne11;
    const int64_t IH = is_2D ? ne11 : 1;
    const int64_t IW = ne10;

    const int64_t KH = is_2D ? ne01 : 1;
    const int64_t KW = ne00;

    const int64_t OH = is_2D ? ne2 : 1;
    const int64_t OW = ne1;

    int ofs0 = is_2D ? nb13 : nb12;
    int ofs1 = is_2D ? nb12 : nb11;

    GGML_ASSERT(nb10 == ggml_type_size(src1->type));

    // im2col: [N, IC, IH, IW] => [N, OH, OW, IC*KH*KW]
    {
        ggml_fp16_t * const wdata = (ggml_fp16_t *) dst->data;

        for (int64_t in = 0; in < N; in++) {
            for (int64_t ioh = 0; ioh < OH; ioh++) { // 1
                for (int64_t iow = 0; iow < OW; iow++) {
                    for (int64_t iic = ith; iic < IC; iic += nth) {

                        // micro kernel
                        ggml_fp16_t * dst_data = wdata + (in*OH*OW + ioh*OW + iow)*(IC*KH*KW); // [IC, KH, KW]
                        const float * const src_data_f32 = src1->type == GGML_TYPE_F32
                            ? (const float *)((const char *) src1->data + in*ofs0 + iic*ofs1)
                            : nullptr; // [IH, IW]
                        const ggml_fp16_t * const src_data_f16 = src1->type == GGML_TYPE_F16
                            ? (const ggml_fp16_t *)((const char *) src1->data + in*ofs0 + iic*ofs1)
                            : nullptr; // [IH, IW]

                        for (int64_t ikh = 0; ikh < KH; ikh++) {  // 1
                            for (int64_t ikw = 0; ikw < KW; ikw++) {
                                const int64_t iiw = iow*s0 + ikw*d0 - p0;
                                const int64_t iih = ioh*s1 + ikh*d1 - p1;

                                if (iih < 0 || iih >= IH || iiw < 0 || iiw >= IW) {
                                    dst_data[iic*(KH*KW) + ikh*KW + ikw] = 0;
                                } else {
                                    if (src_data_f32 != nullptr) {
                                        dst_data[iic*(KH*KW) + ikh*KW + ikw] = GGML_CPU_FP32_TO_FP16(src_data_f32[iih*IW + iiw]);
                                    } else {
                                        dst_data[iic*(KH*KW) + ikh*KW + ikw] = src_data_f16[iih*IW + iiw];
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

void ggml_compute_forward_im2col(
        const ggml_compute_params * params,
              ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_im2col_f16(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_im2col_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_im2col_back_f32

void ggml_compute_forward_im2col_back_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0]; // gradients of forward pass output
    const ggml_tensor * src1 = dst->src[1]; // convolution kernel

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t s1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[2];
    const int32_t p1 = ((const int32_t *)(dst->op_params))[3];
    const int32_t d0 = ((const int32_t *)(dst->op_params))[4];
    const int32_t d1 = ((const int32_t *)(dst->op_params))[5];
    const bool is_2D = ((const int32_t *)(dst->op_params))[6] == 1;

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t N  = is_2D ? ne3 : ne2;
    const int64_t IC = is_2D ? ne2 : ne1;
    const int64_t IH = is_2D ? ne1 : 1;
    const int64_t IW = ne0;

    const int64_t KH = is_2D ? ne11 : 1;
    const int64_t KW = ne10;

    const int64_t OH = is_2D ? ne02 : 1;
    const int64_t OW = ne01;

    int ofs0 = is_2D ? nb3 : nb2;
    int ofs1 = is_2D ? nb2 : nb1;

    GGML_ASSERT(nb0  == sizeof(float));

    // im2col: [N, IC, IH, IW] => [N, OH, OW, IC*KH*KW]
    {
        float * const wdata = (float *) dst->data;

        for (int64_t in = 0; in < N; in++) {
            for (int64_t iic = ith; iic < IC; iic += nth) {
                for (int64_t iih = 0; iih < IH; iih++) {
                    for (int64_t iiw = 0; iiw < IW; iiw++) {

                        // micro kernel
                        float grad = 0.0f;
                        for (int64_t ikh = 0; ikh < KH; ikh++) {
                            for (int64_t ikw = 0; ikw < KW; ikw++) {
                                // For s0 > 1 some values were skipped over in the forward pass.
                                // These values have tmpw % s0 != 0 and need to be skipped in the backwards pass as well.
                                const int64_t tmpw = (iiw + p0 - ikw*d0);
                                if (tmpw % s0 != 0) {
                                    continue;
                                }
                                const int64_t iow = tmpw / s0;

                                // Equivalent logic as above except for s1.
                                int64_t ioh;
                                if (is_2D) {
                                    const int64_t tmph = iih + p1 - ikh*d1;

                                    if (tmph % s1 != 0) {
                                        continue;
                                    }

                                    ioh = tmph / s1;
                                } else {
                                    ioh = 0;
                                }

                                if (iow < 0 || iow >= OW || ioh < 0 || ioh >= OH) {
                                    continue;
                                }

                                const float * const grad_in = (const float *) src0->data
                                    + (in*OH*OW + ioh*OW + iow)*(IC*KH*KW); // [IC, KH, KW]
                                grad += grad_in[iic*(KH*KW) + ikh*KW + ikw];
                            }
                        }
                        float * dst_data = (float *)((char *) wdata + (in*ofs0 + iic*ofs1)); // [IH, IW]
                        dst_data[iih*IW + iiw] = grad;
                    }
                }
            }
        }
    }
}


// ggml_compute_forward_im2col_3d_f16
// src0: kernel [OC*IC, KD, KH, KW]
// src1: image [N*IC, ID, IH, IW]
// dst:  result [N*OD, OH, OW, IC * KD * KH * KW]
static void ggml_compute_forward_im2col_3d_f16(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F16);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t s1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t s2 = ((const int32_t *)(dst->op_params))[2];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[3];
    const int32_t p1 = ((const int32_t *)(dst->op_params))[4];
    const int32_t p2 = ((const int32_t *)(dst->op_params))[5];
    const int32_t d0 = ((const int32_t *)(dst->op_params))[6];
    const int32_t d1 = ((const int32_t *)(dst->op_params))[7];
    const int32_t d2 = ((const int32_t *)(dst->op_params))[8];
    const int32_t IC = ((const int32_t *)(dst->op_params))[9];


    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t N  = ne13 / IC;
    const int64_t ID = ne12;
    const int64_t IH = ne11;
    const int64_t IW = ne10;

    const int64_t OC = ne03 / IC;
    GGML_UNUSED(OC);
    const int64_t KD = ne02;
    const int64_t KH = ne01;
    const int64_t KW = ne00;

    const int64_t OD = ne3 / N;
    const int64_t OH = ne2;
    const int64_t OW = ne1;
    const int64_t OH_OW = OH*OW;
    const int64_t KD_KH_KW = KD*KH*KW;
    const int64_t KH_KW = KH*KW;
    const int64_t IC_KD_KH_KW = IC*KD*KH*KW;

    GGML_ASSERT(nb10 == sizeof(float));

    // im2col: [N*IC, ID, IH, IW] => [N*OD, OH, OW, IC * KD * KH * KW]
    {
        ggml_fp16_t * const wdata = (ggml_fp16_t *) dst->data;

        for (int64_t in = 0; in < N; in++) {
            for (int64_t iod = 0; iod < OD; iod++) {
                for (int64_t ioh = 0; ioh < OH; ioh++) {
                    for (int64_t iow = 0; iow < OW; iow++) {
                        for (int64_t iic = ith; iic < IC; iic += nth) {

                            // micro kernel
                            ggml_fp16_t * dst_data = wdata + (in*OD*OH_OW + iod*OH_OW + ioh*OW + iow)*IC_KD_KH_KW; // [IC, KD, KH, KW]
                            const float * const src_data = (const float *) ((const char *)src1->data + (in*IC + iic)*nb13); // [ID, IH, IW]

                            for (int64_t ikd = 0; ikd < KD; ikd++) {
                                for (int64_t ikh = 0; ikh < KH; ikh++) {
                                    for (int64_t ikw = 0; ikw < KW; ikw++) {
                                        const int64_t iiw = iow*s0 + ikw*d0 - p0;
                                        const int64_t iih = ioh*s1 + ikh*d1 - p1;
                                        const int64_t iid = iod*s2 + ikd*d2 - p2;

                                        if (iid < 0 || iid >= ID || iih < 0 || iih >= IH || iiw < 0 || iiw >= IW) {
                                            dst_data[iic*KD_KH_KW + ikd * KH_KW + ikh*KW + ikw] = 0;
                                        } else {
                                            const float * const s = (const float *) ((const char *)src_data + iid*nb12 + iih*nb11 + iiw*nb10); // [ID, IH, IW]
                                            dst_data[iic*KD_KH_KW + ikd * KH_KW + ikh*KW + ikw] = GGML_CPU_FP32_TO_FP16(*s);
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
}

// ggml_compute_forward_im2col_3d_f32
// src0: kernel [OC*IC, KD, KH, KW]
// src1: image [N*IC, ID, IH, IW]
// dst:  result [N*OD, OH, OW, IC * KD * KH * KW]
static void ggml_compute_forward_im2col_3d_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t s1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t s2 = ((const int32_t *)(dst->op_params))[2];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[3];
    const int32_t p1 = ((const int32_t *)(dst->op_params))[4];
    const int32_t p2 = ((const int32_t *)(dst->op_params))[5];
    const int32_t d0 = ((const int32_t *)(dst->op_params))[6];
    const int32_t d1 = ((const int32_t *)(dst->op_params))[7];
    const int32_t d2 = ((const int32_t *)(dst->op_params))[8];
    const int32_t IC = ((const int32_t *)(dst->op_params))[9];


    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t N  = ne13 / IC;
    const int64_t ID = ne12;
    const int64_t IH = ne11;
    const int64_t IW = ne10;

    const int64_t OC = ne03 / IC;
    GGML_UNUSED(OC);
    const int64_t KD = ne02;
    const int64_t KH = ne01;
    const int64_t KW = ne00;

    const int64_t OD = ne3 / N;
    const int64_t OH = ne2;
    const int64_t OW = ne1;

    const int64_t OH_OW = OH*OW;
    const int64_t KD_KH_KW = KD*KH*KW;
    const int64_t KH_KW = KH*KW;
    const int64_t IC_KD_KH_KW = IC*KD*KH*KW;

    GGML_ASSERT(nb10 == sizeof(float));

    // im2col: [N*IC, ID, IH, IW] => [N*OD, OH, OW, IC * KD * KH * KW]
    {
        float * const wdata = (float *) dst->data;

        for (int64_t in = 0; in < N; in++) {
            for (int64_t iod = 0; iod < OD; iod++) {
                for (int64_t ioh = 0; ioh < OH; ioh++) {
                    for (int64_t iow = 0; iow < OW; iow++) {
                        for (int64_t iic = ith; iic < IC; iic += nth) {

                            // micro kernel
                            float * dst_data = wdata + (in*OD*OH_OW + iod*OH_OW + ioh*OW + iow)*IC_KD_KH_KW; // [IC, KD, KH, KW]
                            const float * const src_data = (const float *) ((const char *)src1->data + (in*IC + iic)*nb13); // [ID, IH, IW]

                            for (int64_t ikd = 0; ikd < KD; ikd++) {
                                for (int64_t ikh = 0; ikh < KH; ikh++) {
                                    for (int64_t ikw = 0; ikw < KW; ikw++) {
                                        const int64_t iiw = iow*s0 + ikw*d0 - p0;
                                        const int64_t iih = ioh*s1 + ikh*d1 - p1;
                                        const int64_t iid = iod*s2 + ikd*d2 - p2;

                                        if (iid < 0 || iid >= ID || iih < 0 || iih >= IH || iiw < 0 || iiw >= IW || iid < 0 || iid >= ID) {
                                            dst_data[iic*KD_KH_KW + ikd * KH_KW + ikh*KW + ikw] = 0;
                                        } else {
                                            const float * const s = (const float *) ((const char *)src_data + iid*nb12 + iih*nb11 + iiw*nb10); // [ID, IH, IW]
                                            dst_data[iic*KD_KH_KW + ikd * KH_KW + ikh*KW + ikw] = *s;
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
}


void ggml_compute_forward_im2col_3d(
        const ggml_compute_params * params,
              ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_im2col_3d_f16(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_im2col_3d_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_call_mul_mat(ggml_type type, const ggml_compute_params * params, int64_t m, int64_t n, int64_t k,
                              void * a, void * b, float * c) {
    const ggml_type_traits * traits = ggml_get_type_traits(type);
    struct ggml_tensor src1 = {};
    src1.type  = type;
    src1.ne[0] = k;
    src1.ne[1] = m;
    src1.ne[2] = 1;
    src1.ne[3] = 1;
    src1.nb[0] = traits->type_size;
    src1.nb[1] = k * traits->type_size;
    src1.nb[2] = src1.nb[1];
    src1.nb[3] = src1.nb[2];
    src1.data  = a;

    struct ggml_tensor src0 = {};
    src0.type  = type;
    src0.ne[0] = k;
    src0.ne[1] = n;
    src0.ne[2] = 1;
    src0.ne[3] = 1;
    src0.nb[0] = traits->type_size;
    src0.nb[1] = k * traits->type_size;
    src0.nb[2] = src0.nb[1];
    src0.nb[3] = src0.nb[2];
    src0.data  = b;

    struct ggml_tensor dst = {};
    dst.ne[0] = n;
    dst.ne[1] = m;
    dst.ne[2] = 1;
    dst.ne[3] = 1;
    dst.nb[0] = sizeof(float);
    dst.nb[1] = n * sizeof(float);
    dst.nb[2] = dst.nb[1];
    dst.nb[3] = dst.nb[2];
    dst.data  = c;
    dst.src[0] = &src0;
    dst.src[1] = &src1;

    ggml_compute_forward_mul_mat(params, &dst);
}

static inline int64_t ggml_wrap_around(int64_t coord, int64_t size) {
    return (coord  + size) % size; // adding size avoids negative number weirdness
}

// ggml_compute_forward_col2im_1d
//
// Scatter-add columns [K*OC, T_in] -> signal [T_out, OC]
// where T_out = (T_in - 1)*s + K - 2*p.  Gather approach: each output reads ceil(K/s) inputs.
// Parallelized over the time axis so the split stays balanced whatever OC is.
// Supports F32, F16, BF16 input/output (same type), F32 accumulator.

template <typename elem_t>
static void ggml_compute_forward_col2im_1d_impl(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src = dst->src[0];  // [K*OC, T_in]

    GGML_ASSERT(ggml_is_contiguous(src));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t OC = ((const int32_t *)(dst->op_params))[1];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[2];

    const int64_t K_OC = src->ne[0];
    const int64_t T_in = src->ne[1];
    const int64_t K    = K_OC / OC;
    const int64_t T_out = dst->ne[0];

    const elem_t * col_data = (const elem_t *) src->data;
    elem_t       * dst_data = (elem_t *) dst->data;

    const int ith = params->ith;
    const int nth = params->nth;

    // Parallelize over the time axis: the split stays balanced whatever OC is,
    // down to OC = 1 for mono audio, and threads read disjoint column bands
    const int64_t dr = (T_out + nth - 1) / nth;
    const int64_t it0 = dr * ith;
    const int64_t it1 = it0 + dr < T_out ? it0 + dr : T_out;

    for (int64_t oc = 0; oc < OC; oc++) {
        for (int64_t t_out = it0; t_out < it1; t_out++) {
            const int64_t t_abs = t_out + p0;  // absolute position in uncropped signal
            // Gather: find all (t_in, k) where t_in * s + k == t_abs, 0 <= k < K
            int64_t t_in_min = (t_abs - K + 1 + s0 - 1) / s0;  // ceil((t_abs-K+1)/s)
            if (t_in_min < 0) t_in_min = 0;
            int64_t t_in_max = t_abs / s0;
            if (t_in_max >= T_in) t_in_max = T_in - 1;

            float sum = 0.0f;
            for (int64_t t_in = t_in_min; t_in <= t_in_max; t_in++) {
                int64_t k = t_abs - t_in * s0;
                if (k >= 0 && k < K) {
                    // col layout: [K*OC, T_in], element (oc*K+k, t_in)
                    sum += type_conversion_table<elem_t>::to_f32(col_data[(oc * K + k) + t_in * K_OC]);
                }
            }
            // dst layout: [T_out, OC], element (t_out, oc)
            dst_data[t_out + oc * T_out] = type_conversion_table<elem_t>::from_f32(sum);
        }
    }
}

void ggml_compute_forward_col2im_1d(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:  ggml_compute_forward_col2im_1d_impl<float>      (params, dst); break;
        case GGML_TYPE_F16:  ggml_compute_forward_col2im_1d_impl<ggml_fp16_t>(params, dst); break;
        case GGML_TYPE_BF16: ggml_compute_forward_col2im_1d_impl<ggml_bf16_t>(params, dst); break;
        default: GGML_ABORT("col2im_1d: unsupported type %d", dst->src[0]->type);
    }
}

// ggml_compute_forward_conv_2d


static void ggml_compute_forward_conv_2d_impl(const ggml_compute_params * params,
                                              const ggml_tensor *         kernel,  // [KW, KH, IC, OC]
                                              const ggml_tensor *         src,     // [W, H, C, N]
                                              ggml_tensor *               dst,     // [OW, OH, OC, N]
                                              ggml_type                   kernel_type) {

    GGML_ASSERT(ggml_is_contiguous(kernel));
    GGML_ASSERT(kernel_type == GGML_TYPE_F16 || kernel_type == GGML_TYPE_F32);
    GGML_ASSERT(kernel->type == kernel_type);

    const ggml_type_traits * traits = ggml_get_type_traits(kernel_type);

    const int32_t stride_x   = dst->op_params[0];
    const int32_t stride_y   = dst->op_params[1];
    const int32_t pad_x      = dst->op_params[2];
    const int32_t pad_y      = dst->op_params[3];
    const int32_t dilation_x = dst->op_params[4];
    const int32_t dilation_y = dst->op_params[5];

    const int64_t c_in  = src->ne[2];
    const int64_t c_out = kernel->ne[3];
    GGML_ASSERT(c_in == kernel->ne[2]);

    const int64_t src_w = src->ne[0];
    const int64_t src_h = src->ne[1];
    const int64_t knl_w = kernel->ne[0];
    const int64_t knl_h = kernel->ne[1];
    const int64_t dst_w = dst->ne[0];
    const int64_t dst_h = dst->ne[1];

    const float * src_data = (float *) src->data;
    void  * knl_data       = kernel->data;
    float * dst_data       = (float *) dst->data;

    const int64_t knl_n           = knl_w * knl_h * c_in;
    const int64_t patch_total     = dst->ne[3] * dst_w * dst_h;

    const int64_t space_per_patch   = knl_n * traits->type_size + c_out * sizeof(float);
    const int64_t batch_size        = params->wsize / space_per_patch;
    const int64_t patches_per_batch = batch_size > 8 ? (batch_size / 8) * 8 : batch_size;
    const int64_t batch_n           = (patch_total + patches_per_batch - 1) / patches_per_batch;

    GGML_ASSERT(patches_per_batch > 0 && batch_size >= 1);

    void * tmp = params->wdata;

    for (int64_t batch_i = 0; batch_i < batch_n; ++batch_i) {

        const int64_t patch_start_batch = batch_i * patches_per_batch;
        const int64_t patch_end_batch   = std::min(patch_start_batch + patches_per_batch,
                                              patch_total);
        const int64_t patch_n           = patch_end_batch - patch_start_batch;

        const int64_t patch_per_thread  = (patch_n + params->nth - 1) / params->nth;
        const int64_t patch_start       = patch_start_batch + params->ith * patch_per_thread;
        const int64_t patch_end         = std::min(patch_start + patch_per_thread, patch_end_batch);

        //im2col for a patch
        for (int64_t p = patch_start; p < patch_end; ++p) {
            const int64_t  batch_n     =  p / (dst_w * dst_h);
            const int64_t  src_x       = (p / dst_w) % dst_h;
            const int64_t  src_y       =  p % dst_w;

            const float * src_base = (const float *)((const char *)src_data + batch_n * src->nb[3]);
            char *        dst_row  = (char *) tmp + (p % patches_per_batch) * knl_n * traits->type_size;

            for (int64_t ic = 0; ic < c_in; ++ic) {
                for (int64_t ky = 0; ky < knl_h; ++ky) {
                    for (int64_t kx = 0; kx < knl_w; ++kx) {
                        const int64_t sy = src_x * stride_y + ky * dilation_y - pad_y;
                        const int64_t sx = src_y * stride_x + kx * dilation_x - pad_x;

                        int64_t dst_idx = ic * (knl_h * knl_w) + ky * knl_w + kx;

                        float src_val;
                        if (sy < 0 || sy >= src_h || sx < 0 || sx >= src_w) {
                            src_val = 0.0f;
                        } else {
                            const float * src_ptr = (const float *)((const char *)src_base + sx * src->nb[0] + sy * src->nb[1] + ic * src->nb[2]);
                            src_val               = *src_ptr;
                        }

                        char * element_ptr = dst_row + dst_idx * traits->type_size;
                        if (kernel_type == GGML_TYPE_F32) {
                            *(float *) element_ptr = src_val;
                        } else if (kernel_type == GGML_TYPE_F16) {
                            *(ggml_fp16_t *) element_ptr = GGML_CPU_FP32_TO_FP16(src_val);
                        }
                    }
                }
            }
        }   // patches handled by this thread

        ggml_barrier(params->threadpool);

        float * gemm_output = (float *) ((char *) tmp + patches_per_batch * knl_n * traits->type_size);

        GGML_ASSERT(gemm_output + patch_n * c_out <= (float*)tmp + params->wsize);

        // GEMM: patches[patch_n, knl_n] × kernel[knl_n, c_out] = output[patch_n, c_out]
        ggml_call_mul_mat(kernel_type, params, patch_n, c_out, knl_n, tmp, knl_data, gemm_output);

        ggml_barrier(params->threadpool);


        //permute back [OC, N, OH, OW] to [N, OC, OH, OW]
        const int64_t permute_per_thread = (patch_n + params->nth - 1) / params->nth;
        const int64_t permute_start = params->ith * permute_per_thread;
        const int64_t permute_end = std::min(permute_start + permute_per_thread, patch_n);

        for (int64_t i = permute_start; i < permute_end; ++i) {
            const int64_t p       = patch_start_batch + i;
            const int64_t batch_n = p / (dst_w * dst_h);
            const int64_t dst_y   = (p / dst_w) % dst_h;
            const int64_t dst_x   = p % dst_w;

            for (int64_t oc = 0; oc < c_out; ++oc) {
                const float value = gemm_output[i * c_out + oc];
                float * dst_ptr = (float *)((char *)dst_data + dst_x * dst->nb[0] + dst_y * dst->nb[1] + oc * dst->nb[2] + batch_n * dst->nb[3]);
                *dst_ptr = value;
            }
        }
    }
}

void ggml_compute_forward_conv_2d(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    ggml_compute_forward_conv_2d_impl(params, src0, src1, dst, src0->type);
}

// ggml_compute_forward_conv_3d

static void ggml_compute_forward_conv_3d_impl(const ggml_compute_params * params,
                                              const ggml_tensor *         kernel,
                                              const ggml_tensor *         src,
                                              ggml_tensor *               dst,
                                              ggml_type                   kernel_type) {

    GGML_ASSERT(ggml_is_contiguous(kernel));
    GGML_ASSERT(kernel_type == GGML_TYPE_F16 || kernel_type == GGML_TYPE_F32);
    GGML_ASSERT(kernel->type == kernel_type);

    const ggml_type_traits * traits = ggml_get_type_traits(kernel_type);

    const int32_t s0 = dst->op_params[0];
    const int32_t s1 = dst->op_params[1];
    const int32_t s2 = dst->op_params[2];
    const int32_t p0 = dst->op_params[3];
    const int32_t p1 = dst->op_params[4];
    const int32_t p2 = dst->op_params[5];
    const int32_t d0 = dst->op_params[6];
    const int32_t d1 = dst->op_params[7];
    const int32_t d2 = dst->op_params[8];
    const int32_t c  = dst->op_params[9];
    const int32_t n  = dst->op_params[10];
    const int32_t oc = dst->op_params[11];

    const int64_t src_w = src->ne[0];
    const int64_t src_h = src->ne[1];
    const int64_t src_d = src->ne[2];
    const int64_t knl_w = kernel->ne[0];
    const int64_t knl_h = kernel->ne[1];
    const int64_t knl_d = kernel->ne[2];
    const int64_t dst_w = dst->ne[0];
    const int64_t dst_h = dst->ne[1];
    const int64_t dst_d = dst->ne[2];

    const float * src_data = (float *) src->data;
    void  * knl_data       = kernel->data;
    float * dst_data       = (float *) dst->data;

    const int64_t knl_n_per_channel = knl_w * knl_h * knl_d;
    const int64_t knl_n_total       = knl_n_per_channel * c;
    const int64_t patch_total       = n * dst_w * dst_h * dst_d;

    const int64_t space_per_patch   = knl_n_total * traits->type_size + oc * sizeof(float);
    const int64_t batch_size        = params->wsize / space_per_patch;
    const int64_t patches_per_batch = batch_size > 8 ? (batch_size / 8) * 8 : batch_size;
    const int64_t batch_n           = (patch_total + patches_per_batch - 1) / patches_per_batch;

    GGML_ASSERT(patches_per_batch > 0 && batch_size >= 1);

    void * tmp = params->wdata;

    for (int64_t batch_i = 0; batch_i < batch_n; ++batch_i) {
        const int64_t patch_start_batch = batch_i * patches_per_batch;
        const int64_t patch_end_batch   = std::min(patch_start_batch + patches_per_batch, patch_total);
        const int64_t patch_n_in_batch  = patch_end_batch - patch_start_batch;

        const int64_t patch_per_thread  = (patch_n_in_batch + params->nth - 1) / params->nth;
        const int64_t patch_start       = patch_start_batch + params->ith * patch_per_thread;
        const int64_t patch_end         = std::min(patch_start + patch_per_thread, patch_end_batch);

        for (int64_t p = patch_start; p < patch_end; ++p) {
            const int64_t p_in_batch = p % (dst_w * dst_h * dst_d);
            const int64_t p_in_depth = p_in_batch % (dst_w * dst_h);
            const int64_t batch_idx  = p / (dst_w * dst_h * dst_d);
            const int64_t dst_z      = p_in_batch / (dst_w * dst_h);
            const int64_t dst_y      = p_in_depth / dst_w;
            const int64_t dst_x      = p_in_depth % dst_w;

            char * dst_row = (char *) tmp + (p % patches_per_batch) * knl_n_total * traits->type_size;

            for (int64_t ic = 0; ic < c; ++ic) {
                for (int64_t kz = 0; kz < knl_d; ++kz) {
                    for (int64_t ky = 0; ky < knl_h; ++ky) {
                        for (int64_t kx = 0; kx < knl_w; ++kx) {
                            const int64_t sz = dst_z * s2 + kz * d2 - p2;
                            const int64_t sy = dst_y * s1 + ky * d1 - p1;
                            const int64_t sx = dst_x * s0 + kx * d0 - p0;

                            int64_t dst_idx = ic * knl_n_per_channel + kz * (knl_h * knl_w) + ky * knl_w + kx;

                            float src_val;
                            if (sz < 0 || sz >= src_d || sy < 0 || sy >= src_h || sx < 0 || sx >= src_w) {
                                src_val = 0.0f;
                            } else {
                                const int64_t cn_idx = batch_idx * c + ic;
                                const float * src_ptr = (const float *)((const char *)src_data + sx*src->nb[0] + sy*src->nb[1] + sz*src->nb[2] + cn_idx*src->nb[3]);
                                src_val = *src_ptr;
                            }

                            char * element_ptr = dst_row + dst_idx * traits->type_size;
                            if (kernel_type == GGML_TYPE_F32) {
                                *(float *)element_ptr = src_val;
                            } else if (kernel_type == GGML_TYPE_F16) {
                                *(ggml_fp16_t *)element_ptr = GGML_CPU_FP32_TO_FP16(src_val);
                            }
                        }
                    }
                }
            }
        }

        ggml_barrier(params->threadpool);

        float * gemm_output = (float *) ((char *) tmp + patches_per_batch * knl_n_total * traits->type_size);
        ggml_call_mul_mat(kernel_type, params, patch_n_in_batch, oc, knl_n_total, tmp, knl_data, gemm_output);

        ggml_barrier(params->threadpool);

        const int64_t permute_per_thread = (patch_n_in_batch + params->nth - 1) / params->nth;
        const int64_t permute_start = params->ith * permute_per_thread;
        const int64_t permute_end = std::min(permute_start + permute_per_thread, patch_n_in_batch);

        for (int64_t i = permute_start; i < permute_end; ++i) {
            const int64_t p = patch_start_batch + i;
            const int64_t p_in_batch = p % (dst_w * dst_h * dst_d);
            const int64_t p_in_depth = p_in_batch % (dst_w * dst_h);
            const int64_t batch_idx  = p / (dst_w * dst_h * dst_d);
            const int64_t dst_z      = p_in_batch / (dst_w * dst_h);
            const int64_t dst_y      = p_in_depth / dst_w;
            const int64_t dst_x      = p_in_depth % dst_w;

            for (int64_t ioc = 0; ioc < oc; ++ioc) {
                const float value = gemm_output[i * oc + ioc];
                const int64_t ocn_idx = batch_idx * oc + ioc;
                float * dst_ptr = (float *)((char *)dst_data + dst_x*dst->nb[0] + dst_y*dst->nb[1] + dst_z*dst->nb[2] + ocn_idx*dst->nb[3]);
                *dst_ptr = value;
            }
        }
    }
}

void ggml_compute_forward_conv_3d(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    ggml_compute_forward_conv_3d_impl(params, src0, src1, dst, src0->type);
}

// OPT-199: env-gated GGML_CPU_CONV_TRANSPOSE_2D_GEMM=1 -- thread-sharded prologue
// (kernel/src permute + per-thread dst zeroing) and a register-blocked inner kernel
// that computes up to 8 taps per src pixel while streaming Cin once. Same wdata layout/wsize.
static bool ggml_conv_t2d_fast_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_CONV_TRANSPOSE_2D_GEMM");
        v = (e && atoi(e) != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

template <typename kernel_t>
static inline float conv_t2d_ld(const kernel_t * p) {
    if constexpr (std::is_same_v<kernel_t, ggml_fp16_t>) { return GGML_CPU_FP16_TO_FP32(*p); } else { return *p; }
}

#if defined(__AVX512F__)
template <typename kernel_t>
static inline __m512 conv_t2d_ld16(const kernel_t * p) {
    if constexpr (std::is_same_v<kernel_t, ggml_fp16_t>) {
        return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) p));
    } else {
        return _mm512_loadu_ps((const float *) p);
    }
}
#endif

// out[p*4 + t] = dot(s + p*n, k + t*n) for p < np_ (<=4), t < nt (<=4)
template <typename kernel_t>
static inline void conv_t2d_tile(const kernel_t * s, const kernel_t * k, int64_t n, int np_, int nt, float * out) {
    int64_t i = 0;
    float acc[16] = {0};
#if defined(__AVX512F__)
    if (np_ == 4 && nt == 4) {
        __m512 a[16];
        for (int j = 0; j < 16; j++) a[j] = _mm512_setzero_ps();
        for (; i + 16 <= n; i += 16) {
            const __m512 k0 = conv_t2d_ld16(k + 0*n + i);
            const __m512 k1 = conv_t2d_ld16(k + 1*n + i);
            const __m512 k2 = conv_t2d_ld16(k + 2*n + i);
            const __m512 k3 = conv_t2d_ld16(k + 3*n + i);
            for (int p = 0; p < 4; p++) {
                const __m512 vs = conv_t2d_ld16(s + p*n + i);
                a[p*4+0] = _mm512_fmadd_ps(vs, k0, a[p*4+0]);
                a[p*4+1] = _mm512_fmadd_ps(vs, k1, a[p*4+1]);
                a[p*4+2] = _mm512_fmadd_ps(vs, k2, a[p*4+2]);
                a[p*4+3] = _mm512_fmadd_ps(vs, k3, a[p*4+3]);
            }
        }
        for (int j = 0; j < 16; j++) acc[j] = _mm512_reduce_add_ps(a[j]);
    } else {
        __m512 a[16];
        for (int j = 0; j < 16; j++) a[j] = _mm512_setzero_ps();
        for (; i + 16 <= n; i += 16) {
            for (int p = 0; p < np_; p++) {
                const __m512 vs = conv_t2d_ld16(s + p*n + i);
                for (int t = 0; t < nt; t++) {
                    a[p*4+t] = _mm512_fmadd_ps(vs, conv_t2d_ld16(k + t*n + i), a[p*4+t]);
                }
            }
        }
        for (int p = 0; p < np_; p++) for (int t = 0; t < nt; t++) acc[p*4+t] = _mm512_reduce_add_ps(a[p*4+t]);
    }
#endif
    for (; i < n; i++) {
        for (int p = 0; p < np_; p++) {
            const float vs = conv_t2d_ld(s + p*n + i);
            for (int t = 0; t < nt; t++) acc[p*4+t] += vs*conv_t2d_ld(k + t*n + i);
        }
    }
    for (int j = 0; j < 16; j++) out[j] = acc[j];
}

template <typename kernel_t>
static void ggml_compute_forward_conv_transpose_2d_fast(
    const ggml_compute_params * params,
          ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    GGML_TENSOR_BINARY_OP_LOCALS
    const int ith = params->ith;
    const int nth = params->nth;
    const int64_t nk = ne00*ne01*ne02*ne03;

    kernel_t * const wdata     = (kernel_t *) params->wdata;
    kernel_t * const wdata_src = wdata + nk;

    // kernel permute (Kw x Kh x Cout x Cin) -> (Cout x Kh x Kw x Cin), sharded over Cout
    for (int64_t i02 = ith; i02 < ne02; i02 += nth) {
        kernel_t * dd = wdata + i02*ne01*ne00*ne03;
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            const kernel_t * src = (const kernel_t *)((const char *) src0->data + i03*nb03 + i02*nb02);
            for (int64_t i01 = 0; i01 < ne01; i01++) {
                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    dd[i01*ne00*ne03 + i00*ne03 + i03] = src[i01*ne00 + i00];
                }
            }
        }
    }
    // src permute (W x H x Cin) -> (H x W x Cin), sharded over H rows
    for (int64_t i11 = ith; i11 < ne11; i11 += nth) {
        kernel_t * dd = wdata_src + i11*ne10*ne12;
        for (int64_t i12 = 0; i12 < ne12; i12++) {
            const float * src = (const float *)((const char *) src1->data + i12*nb12 + i11*nb11);
            for (int64_t i10 = 0; i10 < ne10; i10++) {
                if constexpr (std::is_same_v<kernel_t, ggml_fp16_t>) {
                    dd[i10*ne12 + i12] = GGML_CPU_FP32_TO_FP16(src[i10]);
                } else {
                    dd[i10*ne12 + i12] = src[i10];
                }
            }
        }
    }

    const int32_t stride = ggml_get_op_params_i32(dst, 0);
    const int64_t np  = ne2;
    const int64_t dp  = (np + nth - 1)/nth;
    const int64_t ip0 = dp*ith;
    const int64_t ip1 = MIN(ip0 + dp, np);

    // each thread zeroes only the dst planes it owns
    for (int64_t i2 = ip0; i2 < ip1; i2++) {
        memset((char *) dst->data + i2*nb2, 0, nb2);
    }
    ggml_barrier(params->threadpool);

    const int64_t ntap = ne00*ne01;
    float v[16];
    for (int64_t i2 = ip0; i2 < ip1; i2++) {
        float * dst_data = (float *)((char *) dst->data + i2*nb2);
        const kernel_t * wk = wdata + i2*ntap*ne03;
        for (int64_t i11 = 0; i11 < ne11; i11++) {
            for (int64_t i10 = 0; i10 < ne10; i10 += 4) {
                const int np_ = (int) MIN((int64_t) 4, ne10 - i10);
                const kernel_t * s = wdata_src + (i11*ne10 + i10)*ne12;
                for (int64_t t0 = 0; t0 < ntap; t0 += 4) {
                    const int nt = (int) MIN((int64_t) 4, ntap - t0);
                    conv_t2d_tile(s, wk + t0*ne03, ne03, np_, nt, v);
                    for (int p = 0; p < np_; p++) {
                        for (int t = 0; t < nt; t++) {
                            const int64_t i01 = (t0 + t) / ne00;
                            const int64_t i00 = (t0 + t) % ne00;
                            dst_data[(i11*stride + i01)*ne0 + (i10 + p)*stride + i00] += v[p*4 + t];
                        }
                    }
                }
            }
        }
    }
}

template <typename kernel_t>
static void ggml_compute_forward_conv_transpose_2d_impl(
    const ggml_compute_params * params,
          ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const int nk = ne00*ne01*ne02*ne03;

    GGML_ASSERT(nb00 == ggml_type_size(src0->type));
    GGML_ASSERT(nb10 == sizeof(float));

    if (!params->use_ref && ggml_conv_t2d_fast_enabled() && dst->ne[3] == 1 &&
        ggml_disjoint(dst, src0) && ggml_disjoint(dst, src1)) {
        ggml_compute_forward_conv_transpose_2d_fast<kernel_t>(params, dst);
        return;
    }

    if (ith == 0) {
        memset(params->wdata, 0, params->wsize);

        // permute kernel data (src0) from (Kw x Kh x Cout x Cin) to (Cin x Kw x Kh x Cout)
        {
            kernel_t * const wdata = (kernel_t *) params->wdata + 0;

            for (int64_t i03 = 0; i03 < ne03; i03++) {
                for (int64_t i02 = 0; i02 < ne02; i02++) {
                    const kernel_t * const src = (kernel_t *)((char *) src0->data + i03*nb03 + i02*nb02);
                    kernel_t * dst_data = wdata + i02*ne01*ne00*ne03;
                    for (int64_t i01 = 0; i01 < ne01; i01++) {
                        for (int64_t i00 = 0; i00 < ne00; i00++) {
                            dst_data[i01*ne00*ne03 + i00*ne03 + i03] = src[i01 * ne00 + i00];
                        }
                    }
                }
            }
        }

        // permute source data (src1) from (Sw x Sh x Cin) to (Cin x Sw x Sh)
        {
            kernel_t * const wdata = (kernel_t *) params->wdata + nk;
            for (int i12 = 0; i12 < ne12; i12++) {
                for (int i11 = 0; i11 < ne11; i11++) {
                    const float * const src = (float *)((char *) src1->data + i12*nb12 + i11*nb11);
                    kernel_t * dst_data = wdata + i11*ne10*ne12;
                    for (int i10 = 0; i10 < ne10; i10++) {
                        if constexpr (std::is_same_v<kernel_t, ggml_fp16_t>) {
                            dst_data[i10*ne12 + i12] = GGML_CPU_FP32_TO_FP16(src[i10]);
                        } else {
                            dst_data[i10*ne12 + i12] = src[i10];
                        }
                    }
                }
            }
        }

        memset(dst->data, 0, ggml_nbytes(dst));
    }
    ggml_barrier(params->threadpool);

    const int32_t stride = ggml_get_op_params_i32(dst, 0);

    // total patches in dst
    const int np = ne2;

    // patches per thread
    const int dp = (np + nth - 1)/nth;

    // patch range for this thread
    const int ip0 = dp*ith;
    const int ip1 = MIN(ip0 + dp, np);

    kernel_t * const wdata = (kernel_t *) params->wdata + 0;
    kernel_t * const wdata_src = wdata + nk;

    for (int i2 = ip0; i2 < ip1; i2++) { // Cout
        float * dst_data = (float *)((char *) dst->data + i2*nb2);
        kernel_t * wdata_kernel = wdata + i2*ne01*ne00*ne03;
        for (int i11 = 0; i11 < ne11; i11++) {
            for (int i10 = 0; i10 < ne10; i10++) {
                const int i1n = i11*ne10*ne12 + i10*ne12;
                for (int i01 = 0; i01 < ne01; i01++) {
                    for (int i00 = 0; i00 < ne00; i00++) {
                        float v = 0;
                        if constexpr (std::is_same_v<kernel_t, ggml_fp16_t>) {
                            ggml_vec_dot_f16(ne03, &v, 0,
                                    wdata_src + i1n, 0,
                                    wdata_kernel + i01*ne00*ne03 + i00*ne03, 0, 1);
                        } else {
                            ggml_vec_dot_f32(ne03, &v, 0,
                                    wdata_src + i1n, 0,
                                    wdata_kernel + i01*ne00*ne03 + i00*ne03, 0, 1);
                        }
                        dst_data[(i11*stride + i01)*ne0 + i10*stride + i00] += v;
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_conv_transpose_2d(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_conv_transpose_2d_impl<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_conv_transpose_2d_impl<float>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_conv_2d_dw

struct ggml_conv_2d_dw_params {
    int64_t channels;
    int64_t batch;
    int64_t src_w;
    int64_t src_h;
    int64_t dst_w;
    int64_t dst_h;
    int64_t knl_w;
    int64_t knl_h;
    int stride_x;
    int stride_y;
    int pad_x;
    int pad_y;
    int dilation_x;
    int dilation_y;
};

static inline float ggml_conv_2d_dw_knl_f32(const char * data, int64_t i, ggml_type type) {
    if (type == GGML_TYPE_F16) {
        return GGML_FP16_TO_FP32(((const ggml_fp16_t *)data)[i]);
    }
    return ((const float *)data)[i];
}

static void ggml_compute_forward_conv_2d_dw_cwhn(
        const ggml_compute_params * params,
        const ggml_tensor * src,
        const ggml_tensor * kernel,
        ggml_tensor * dst,
        const ggml_conv_2d_dw_params & p) {

    const int64_t c = p.channels;
    const char * knl_data = (const char *)kernel->data;
    const ggml_type knl_type = kernel->type;

    const int64_t rows_total = p.dst_h * p.batch;
    const int64_t rows_per_thread = (rows_total + params->nth - 1) / params->nth;
    const int64_t row_start = params->ith * rows_per_thread;
    const int64_t row_end = MIN(row_start + rows_per_thread, rows_total);

#ifdef GGML_SIMD
    int64_t c_pkg_end = 0;
    int64_t pkg_size = GGML_F32_EPR;
    if (knl_type == GGML_TYPE_F32) {
    #if defined(__ARM_FEATURE_SVE)
        pkg_size = svcntw();
    #else
        pkg_size = GGML_F32_EPR;
    #endif
        c_pkg_end = (c / pkg_size) * pkg_size;
    }
#else
    const int64_t c_pkg_end = 0;
#endif

    for (int64_t row = row_start; row < row_end; ++row) {
        const int64_t dst_y = row % p.dst_h;
        const float * src_data = (const float *)src->data + (row / p.dst_h) * p.src_w * p.src_h * c;
        for (int64_t dst_x = 0; dst_x < p.dst_w; ++dst_x) {
            float * dst_data = (float *)dst->data + (row * p.dst_w + dst_x) * c;
            const int64_t src_y_base = dst_y * p.stride_y - p.pad_y;
            const int64_t src_x_base = dst_x * p.stride_x - p.pad_x;

#ifdef GGML_SIMD
            for (int64_t c_i = 0; c_i < c_pkg_end; c_i += pkg_size) {
                GGML_F32_VEC sum = GGML_F32_VEC_ZERO;
                for (int64_t knl_y = 0; knl_y < p.knl_h; ++knl_y) {
                    const int64_t src_y = src_y_base + knl_y * p.dilation_y;
                    if (src_y < 0 || src_y >= p.src_h) {
                        continue;
                    }
                    for (int64_t knl_x = 0; knl_x < p.knl_w; ++knl_x) {
                        const int64_t src_x = src_x_base + knl_x * p.dilation_x;
                        if (src_x < 0 || src_x >= p.src_w) {
                            continue;
                        }
                        const float * kp = (const float *)knl_data + (knl_y * p.knl_w + knl_x) * c + c_i;
                        GGML_F32_VEC k = GGML_F32_VEC_LOAD(kp);
                        GGML_F32_VEC s = GGML_F32_VEC_LOAD(src_data + (src_y * p.src_w + src_x) * c + c_i);
                        sum = GGML_F32_VEC_FMA(sum, k, s);
                    }
                }
                GGML_F32_VEC_STORE(dst_data + c_i, sum);
            }
#endif
            for (int64_t c_i = c_pkg_end; c_i < c; ++c_i) {
                float sum = 0.0f;
                for (int64_t knl_y = 0; knl_y < p.knl_h; ++knl_y) {
                    const int64_t src_y = src_y_base + knl_y * p.dilation_y;
                    if (src_y < 0 || src_y >= p.src_h) {
                        continue;
                    }
                    for (int64_t knl_x = 0; knl_x < p.knl_w; ++knl_x) {
                        const int64_t src_x = src_x_base + knl_x * p.dilation_x;
                        if (src_x < 0 || src_x >= p.src_w) {
                            continue;
                        }
                        sum += ggml_conv_2d_dw_knl_f32(knl_data, (knl_y * p.knl_w + knl_x) * c + c_i, knl_type)
                             * src_data[(src_y * p.src_w + src_x) * c + c_i];
                    }
                }
                dst_data[c_i] = sum;
            }
        }
    }
}

#if defined(__AVX512F__)
// OPT-169: env-gated GGML_CPU_CONV_DW_AVX512=1 (default OFF) AVX-512 paths for
// conv_2d_dw (WHCN layout, previously scalar). im2col_3d_f32 measured ~1.0x (memory-bound copy), left as-is.
static int ggml_cpu_conv_dw_avx512_enabled(void) {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_CONV_DW_AVX512");
        v = (e != nullptr && atoi(e) == 1) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v;
}
#endif

static void ggml_compute_forward_conv_2d_dw_whcn(
        const ggml_compute_params * params,
        const ggml_tensor * src,
        const ggml_tensor * kernel,
        ggml_tensor * dst,
        const ggml_conv_2d_dw_params & p) {

    const int64_t n = p.channels * p.batch;
    const int64_t per_thread = (n + params->nth - 1) / params->nth;
    const int64_t start = params->ith * per_thread;
    const int64_t end = MIN(start + per_thread, n);
    const char * knl_base = (const char *)kernel->data;
    const ggml_type knl_type = kernel->type;

    for (int64_t i = start; i < end; ++i) {
        const int64_t knl_offset = (i % p.channels) * p.knl_w * p.knl_h;
        const float * src_data = (const float *)src->data + i * p.src_w * p.src_h;
        float * dst_data = (float *)dst->data + i * p.dst_w * p.dst_h;

#if defined(__AVX512F__)
        // OPT-169: vectorize 16 dst_x lanes over the interior (all knl_x taps in-bounds), stride_x == 1.
        if (!params->use_ref && p.stride_x == 1 && p.knl_w * p.knl_h <= 1024 && ggml_cpu_conv_dw_avx512_enabled()) {
            float kv[1024];
            for (int64_t k = 0; k < p.knl_w * p.knl_h; ++k) {
                kv[k] = ggml_conv_2d_dw_knl_f32(knl_base, knl_offset + k, knl_type);
            }
            const int64_t x_lo = std::min<int64_t>(p.dst_w, std::max<int64_t>(0, (int64_t)p.pad_x));
            const int64_t x_hi = std::max<int64_t>(x_lo, std::min<int64_t>(p.dst_w,
                    (int64_t)p.src_w + p.pad_x - (int64_t)(p.knl_w - 1) * p.dilation_x));
            for (int64_t dst_y = 0; dst_y < p.dst_h; ++dst_y) {
                float * drow = dst_data + dst_y * p.dst_w;
                auto scalar_px = [&](int64_t dst_x) {
                    float sum = 0.0f;
                    for (int64_t knl_y = 0; knl_y < p.knl_h; ++knl_y) {
                        const int64_t src_y = dst_y * p.stride_y + knl_y * p.dilation_y - p.pad_y;
                        if (src_y < 0 || src_y >= p.src_h) continue;
                        for (int64_t knl_x = 0; knl_x < p.knl_w; ++knl_x) {
                            const int64_t src_x = dst_x + knl_x * p.dilation_x - p.pad_x;
                            if (src_x < 0 || src_x >= p.src_w) continue;
                            sum += kv[knl_y * p.knl_w + knl_x] * src_data[src_y * p.src_w + src_x];
                        }
                    }
                    drow[dst_x] = sum;
                };
                for (int64_t x = 0; x < x_lo; ++x) scalar_px(x);
                for (int64_t x = x_lo; x < x_hi; x += 16) {
                    const int64_t rem = x_hi - x;
                    const __mmask16 m = rem >= 16 ? (__mmask16)0xFFFF : (__mmask16)((1u << rem) - 1u);
                    __m512 acc = _mm512_setzero_ps();
                    for (int64_t knl_y = 0; knl_y < p.knl_h; ++knl_y) {
                        const int64_t src_y = dst_y * p.stride_y + knl_y * p.dilation_y - p.pad_y;
                        if (src_y < 0 || src_y >= p.src_h) continue;
                        const float * sr = src_data + src_y * p.src_w + x - p.pad_x;
                        const float * kr = kv + knl_y * p.knl_w;
                        for (int64_t knl_x = 0; knl_x < p.knl_w; ++knl_x) {
                            acc = _mm512_fmadd_ps(_mm512_set1_ps(kr[knl_x]),
                                    _mm512_maskz_loadu_ps(m, sr + knl_x * p.dilation_x), acc);
                        }
                    }
                    _mm512_mask_storeu_ps(drow + x, m, acc);
                }
                for (int64_t x = x_hi; x < p.dst_w; ++x) scalar_px(x);
            }
            continue;
        }
#endif
        for (int64_t dst_y = 0; dst_y < p.dst_h; ++dst_y) {
            for (int64_t dst_x = 0; dst_x < p.dst_w; ++dst_x) {

                float sum = 0.0f;
                for (int64_t knl_y = 0; knl_y < p.knl_h; ++knl_y) {
                    const int64_t src_y = dst_y * p.stride_y + knl_y * p.dilation_y - p.pad_y;
                    if (src_y < 0 || src_y >= p.src_h) {
                        continue;
                    }
                    for (int64_t knl_x = 0; knl_x < p.knl_w; ++knl_x) {
                        const int64_t src_x = dst_x * p.stride_x + knl_x * p.dilation_x - p.pad_x;
                        if (src_x < 0 || src_x >= p.src_w) {
                            continue;
                        }
                        sum += ggml_conv_2d_dw_knl_f32(knl_base, knl_offset + knl_y * p.knl_w + knl_x, knl_type)
                             * src_data[src_y * p.src_w + src_x];
                    }
                }
                dst_data[dst_y * p.dst_w + dst_x] = sum;
            }
        }
    }
}

void ggml_compute_forward_conv_2d_dw(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * kernel = dst->src[0];
    const ggml_tensor * src = dst->src[1];
    ggml_conv_2d_dw_params p;
    p.channels = src->ne[2];
    p.batch = src->ne[3];
    p.src_w = src->ne[0];
    p.src_h = src->ne[1];
    p.dst_w = dst->ne[0];
    p.dst_h = dst->ne[1];
    p.knl_w = kernel->ne[0];
    p.knl_h = kernel->ne[1];
    p.stride_x = dst->op_params[0];
    p.stride_y = dst->op_params[1];
    p.pad_x = dst->op_params[2];
    p.pad_y = dst->op_params[3];
    p.dilation_x = dst->op_params[4];
    p.dilation_y = dst->op_params[5];

    GGML_ASSERT(kernel->type == GGML_TYPE_F32 || kernel->type == GGML_TYPE_F16);
    GGML_ASSERT(kernel->ne[3] == p.channels);
    GGML_ASSERT(dst->ne[3] == p.batch);

    if (ggml_is_contiguous(src)) {
        ggml_compute_forward_conv_2d_dw_whcn(params, src, kernel, dst, p);
    } else if (ggml_is_contiguous_channels(src)) {
        GGML_ASSERT(kernel->nb[0] >= kernel->nb[2] && kernel->nb[1] >= kernel->nb[0]);
        ggml_compute_forward_conv_2d_dw_cwhn(params, src, kernel, dst, p);
    } else {
        GGML_ABORT("non-contiguous memory layout not supported");
    }
}


// OPT-178: env-gated GGML_CPU_POOL1D_TSTEP_AVX512=1 (default OFF) AVX-512 pool_1d F32 avg/max (bit-exact).
static std::atomic<int> opt178_cached{-1};

// ggml_compute_forward_pool_1d_ksp
static void ggml_compute_forward_pool_1d_ksp(
        const ggml_compute_params * params,
        const ggml_op_pool op,
        const int k,
        const int s,
        const int p,
        ggml_tensor * dst) {

    const ggml_tensor * src = dst->src[0];

    assert(src->type == GGML_TYPE_F32 || src->type == GGML_TYPE_F16);

    if (params->ith != 0) {
        return;
    }

    const int64_t IW = src->ne[0];
    const int64_t OW = dst->ne[0];

    const int64_t nr = ggml_nrows(src);

#if defined(__AVX512F__)
    if (src->type == GGML_TYPE_F32 && !params->use_ref && op != GGML_OP_POOL_COUNT &&
        ggml_opt_enabled(opt178_cached, "GGML_CPU_POOL1D_TSTEP_AVX512") &&
        p >= 0 && s > 0 && k > 0 && IW <= INT32_MAX && OW <= INT32_MAX &&
        (int64_t)(OW - 1) * s + k <= INT32_MAX && (int64_t)(OW + 15) * s + k <= INT32_MAX &&
        // non-overlapping src/dst byte ranges
        ((const char *) dst->data + ggml_nbytes(dst) <= (const char *) src->data ||
         (const char *) src->data + ggml_nbytes(src) <= (const char *) dst->data)) {
        const bool avg = op == GGML_OP_POOL_AVG;
        const __m512i lane = _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
        for (int64_t ir = 0; ir < nr; ++ir) {
            const float * srow = (const float *) ((const char *) src->data + ir * src->nb[1]);
            float       * drow = (float *) ((char *) dst->data + ir * dst->nb[1]);
            for (int64_t ow0 = 0; ow0 < OW; ow0 += 16) {
                const int64_t rem = OW - ow0;
                const __mmask16 om = rem >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << rem) - 1);
                const __m512i base = _mm512_sub_epi32(_mm512_mullo_epi32(_mm512_add_epi32(_mm512_set1_epi32((int) ow0), lane), _mm512_set1_epi32(s)), _mm512_set1_epi32(p));
                __m512 res = avg ? _mm512_setzero_ps() : _mm512_set1_ps(-FLT_MAX);
                __m512i cnt = _mm512_setzero_si512();
                for (int ki = 0; ki < k; ++ki) {
                    const __m512i j = _mm512_add_epi32(base, _mm512_set1_epi32(ki));
                    const __mmask16 m = om & _mm512_cmpge_epi32_mask(j, _mm512_setzero_si512()) & _mm512_cmplt_epi32_mask(j, _mm512_set1_epi32((int) IW));
                    __m512 v;
                    // only form srow+off when the whole loaded span is inside [0, IW); else masked gather
                    const int64_t off = (int64_t) s * ow0 - p + ki;
                    if (s == 1 && off >= 0 && off + 16 <= IW) {
                        v = _mm512_maskz_loadu_ps(m, srow + off);
                    } else if (s == 2 && off >= 0 && off + 32 <= IW) {
                        const __m512 lo = _mm512_loadu_ps(srow + off);
                        const __m512 hi = _mm512_loadu_ps(srow + off + 16);
                        const __m512i ev = _mm512_setr_epi32(0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30);
                        v = _mm512_maskz_mov_ps(m, _mm512_permutex2var_ps(lo, ev, hi));
                    } else {
                        const __m512i jc = _mm512_min_epi32(_mm512_max_epi32(j, _mm512_setzero_si512()), _mm512_set1_epi32((int) (IW > 0 ? IW - 1 : 0)));
                        v = _mm512_mask_i32gather_ps(_mm512_setzero_ps(), m, jc, srow, 4);
                    }
                    if (!avg) {
                        // scalar: res = std::max(v, res) == (v < res) ? res : v  (NaN/-0 parity)
                        const __mmask16 keep = _mm512_cmp_ps_mask(v, res, _CMP_LT_OQ);
                        res = _mm512_mask_mov_ps(res, m & (__mmask16) ~keep, v);
                    } else {
                        res = _mm512_mask_add_ps(res, m, res, v);
                    }
                    cnt = _mm512_mask_add_epi32(cnt, m, cnt, _mm512_set1_epi32(1));
                }
                if (avg) {
                    const __mmask16 nz = _mm512_cmpgt_epi32_mask(cnt, _mm512_setzero_si512());
                    res = _mm512_maskz_div_ps(nz, res, _mm512_cvtepi32_ps(cnt));
                }
                _mm512_mask_storeu_ps(drow + ow0, om, res);
            }
        }
        return;
    }
#endif

    for (int64_t ir = 0; ir < nr; ++ir) {
        const char * srow_bytes =            (const char *) src->data + ir * src->nb[1];
        float      * drow       = (float *) ((      char *) dst->data + ir * dst->nb[1]);

        for (int64_t ow = 0; ow < OW; ++ow) {
            float res = 0;
            switch (op) {
                case GGML_OP_POOL_AVG: res = 0.0f;     break;
                case GGML_OP_POOL_MAX: res = -FLT_MAX; break;
                case GGML_OP_POOL_COUNT: GGML_ABORT("fatal error");
            }

            int count = 0;
            const int base = (int) ow * s - p;

            for (int ki = 0; ki < k; ++ki) {
                const int j = base + ki;
                if (j < 0 || j >= (int) IW) {
                    continue;
                }

                float v;
                if (src->type == GGML_TYPE_F32) {
                    v = ((const float *) srow_bytes)[j];
                } else {
                    v = GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t *) srow_bytes)[j]);
                }

                switch (op) {
                    case GGML_OP_POOL_AVG: res += v;                break;
                    case GGML_OP_POOL_MAX: res =  std::max(v, res); break;
                    case GGML_OP_POOL_COUNT: GGML_ABORT("fatal error");
                }

                ++count;
            }

            switch (op) {
                case GGML_OP_POOL_AVG: res = (count > 0) ? (res / count) : 0.0f; break;
                case GGML_OP_POOL_MAX:                                           break;
                case GGML_OP_POOL_COUNT: GGML_ABORT("fatal error");
            }

            drow[ow] = res;
        }
    }
}

// ggml_compute_forward_pool_1d

void ggml_compute_forward_pool_1d(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const int32_t * opts = (const int32_t *)dst->op_params;
    ggml_op_pool op = static_cast<ggml_op_pool>(opts[0]);
    const int k0 = opts[1];
    const int s0 = opts[2];
    const int p0 = opts[3];

    ggml_compute_forward_pool_1d_ksp(params, op, k0, s0, p0, dst);
}

#if defined(__AVX512F__)
// gather-free AVX-512 POOL_2D for k0 == s0 in {2, 4}, p0 == p1 == 0, k1 == s1.
// contiguous ZMM loads + permutex2var deinterleave; accumulation order (ky outer, kx inner)
// and max semantics (_mm512_max_ps(res, v) == std::max(v, res)) match the scalar path bit-exactly.
template <bool avg, int K0>
static void ggml_pool_2d_avx512(const ggml_tensor * src, ggml_tensor * dst, int k1) {
    static_assert(K0 == 2 || K0 == 4, "K0 must be 2 or 4");
    const int64_t px = dst->ne[0];
    const int64_t py = dst->ne[1];
    const char * cdata = (const char *) src->data;
    const char * const end = cdata + ggml_nbytes(src);
    float * dplane = (float *) dst->data;
    const __m512i ev = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i od = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    const float ka = (float) (K0 * k1);
    const __m512 divisor = _mm512_set1_ps(ka);
    auto acc = [](__m512 r, __m512 v) { return avg ? _mm512_add_ps(r, v) : _mm512_max_ps(r, v); };
    while (cdata < end) {
        for (int64_t oy = 0; oy < py; ++oy) {
            float * out = dplane + oy * px;
            const char * rows = cdata + src->nb[1] * (oy * k1);
            int64_t ox = 0;
            for (; ox + 16 <= px; ox += 16) {
                __m512 res = _mm512_set1_ps(avg ? 0.0f : -FLT_MAX);
                for (int ky = 0; ky < k1; ++ky) {
                    const float * row = (const float *) (rows + src->nb[1] * ky) + ox * K0;
                    if constexpr (K0 == 2) {
                        const __m512 a = _mm512_loadu_ps(row);
                        const __m512 b = _mm512_loadu_ps(row + 16);
                        res = acc(res, _mm512_permutex2var_ps(a, ev, b));
                        res = acc(res, _mm512_permutex2var_ps(a, od, b));
                    } else {
                        const __m512 a = _mm512_loadu_ps(row);
                        const __m512 b = _mm512_loadu_ps(row + 16);
                        const __m512 c = _mm512_loadu_ps(row + 32);
                        const __m512 d = _mm512_loadu_ps(row + 48);
                        const __m512 abe = _mm512_permutex2var_ps(a, ev, b);
                        const __m512 abo = _mm512_permutex2var_ps(a, od, b);
                        const __m512 cde = _mm512_permutex2var_ps(c, ev, d);
                        const __m512 cdo = _mm512_permutex2var_ps(c, od, d);
                        res = acc(res, _mm512_permutex2var_ps(abe, ev, cde));
                        res = acc(res, _mm512_permutex2var_ps(abo, ev, cdo));
                        res = acc(res, _mm512_permutex2var_ps(abe, od, cde));
                        res = acc(res, _mm512_permutex2var_ps(abo, od, cdo));
                    }
                }
                if (avg) res = _mm512_div_ps(res, divisor);
                _mm512_storeu_ps(out + ox, res);
            }
            for (; ox < px; ++ox) {
                float res = avg ? 0.0f : -FLT_MAX;
                for (int ky = 0; ky < k1; ++ky) {
                    const float * row = (const float *) (rows + src->nb[1] * ky) + ox * K0;
                    for (int kx = 0; kx < K0; ++kx) {
                        res = avg ? res + row[kx] : std::max(row[kx], res);
                    }
                }
                out[ox] = avg ? res / ka : res;
            }
        }
        cdata += src->nb[2];
        dplane += px * py;
    }
}
#endif

// ggml_compute_forward_pool_2d

void ggml_compute_forward_pool_2d(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src = dst->src[0];

    assert(src->type == GGML_TYPE_F32 || src->type == GGML_TYPE_F16);

    if (params->ith != 0) {
        return;
    }

    const int32_t * opts = (const int32_t *)dst->op_params;

    ggml_op_pool op = static_cast<ggml_op_pool>(opts[0]);
    const int k0 = opts[1];
    const int k1 = opts[2];
    const int s0 = opts[3];
    const int s1 = opts[4];
    const int p0 = opts[5];
    const int p1 = opts[6];
    const char * cdata = (const char*)src->data;
    const char * const data_end = cdata + ggml_nbytes(src);

    const int64_t px = dst->ne[0];
    const int64_t py = dst->ne[1];
    const int64_t pa = px * py;

    float * dplane = (float *)dst->data;

    const int ka = k0 * k1;
    const int offset0 = -p0;
    const int offset1 = -p1;

#if defined(__AVX512F__)
    static std::atomic<int> pool2d_avx512{-1};
    if (!params->use_ref && src->type == GGML_TYPE_F32 && p0 == 0 && p1 == 0 &&
        (k0 == 2 || k0 == 4) && k0 == s0 && k1 > 0 && k1 == s1 &&
        src->nb[0] == sizeof(float) && px <= src->ne[0] / k0 && py <= src->ne[1] / k1 &&
        ggml_opt_enabled(pool2d_avx512, "GGML_CPU_POOL2D_AVX512")) {
        const bool avg = op == GGML_OP_POOL_AVG;
        if (op == GGML_OP_POOL_AVG || op == GGML_OP_POOL_MAX) {
            if (k0 == 2) { avg ? ggml_pool_2d_avx512<true, 2>(src, dst, k1) : ggml_pool_2d_avx512<false, 2>(src, dst, k1); }
            else         { avg ? ggml_pool_2d_avx512<true, 4>(src, dst, k1) : ggml_pool_2d_avx512<false, 4>(src, dst, k1); }
            return;
        }
    }
#endif

    while (cdata < data_end) {
        for (int oy = 0; oy < py; ++oy) {
            float * const drow = dplane + oy * px;
            float * const out  = drow;

            for (int ox = 0; ox < px; ++ox) {
                float res = 0;
                switch (op) {
                    case GGML_OP_POOL_AVG: res = 0;        break;
                    case GGML_OP_POOL_MAX: res = -FLT_MAX; break;
                    case GGML_OP_POOL_COUNT: GGML_ABORT("fatal error");
                }

                const int ix = offset0 + ox * s0;
                const int iy = offset1 + oy * s1;

                for (int ky = 0; ky < k1; ++ky) {
                    if (iy + ky < 0 || iy + ky >= src->ne[1]) {
                        continue;
                    }

                    const void * srow = (const void *)(cdata + src->nb[1] * (iy + ky));
                    for (int kx = 0; kx < k0; ++kx) {
                        int j = ix + kx;
                        if (j < 0 || j >= src->ne[0]) {
                            continue;
                        }

                        const float srow_j = (src->type == GGML_TYPE_F32) ? ((const float*)srow)[j] : GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t*)srow)[j]);
                        switch (op) {
                            case GGML_OP_POOL_AVG: res += srow_j;                break;
                            case GGML_OP_POOL_MAX: res =  std::max(srow_j, res); break;
                            case GGML_OP_POOL_COUNT:               GGML_ABORT("fatal error");
                        }
                    }
                }
                switch (op) {
                    case GGML_OP_POOL_AVG:           res /= ka; break;
                    case GGML_OP_POOL_MAX:                      break;
                    case GGML_OP_POOL_COUNT: GGML_ABORT("fatal error");
                }

                out[ox] = res;
            }
        }

        cdata  += src->nb[2];
        dplane += pa;
    }
}

// ggml_compute_forward_pool_2d_back

void ggml_compute_forward_pool_2d_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src  = dst->src[0];
    const ggml_tensor * dstf = dst->src[1]; // forward tensor of dst

    assert(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16);

    if (params->ith != 0) {
        return;
    }

    const int32_t * opts = (const int32_t *)dst->op_params;
    ggml_op_pool op = static_cast<ggml_op_pool>(opts[0]);
    const int k0 = opts[1];
    const int k1 = opts[2];
    const int s0 = opts[3];
    const int s1 = opts[4];
    const int p0 = opts[5];
    const int p1 = opts[6];

    char       * cdata  = (char       *) dst->data;
    const char * cdataf = (const char *) dstf->data;
    const char * const data_end = cdata + ggml_nbytes(dst);

    GGML_ASSERT(params->ith == 0);
    memset(cdata, 0, ggml_nbytes(dst));

    const int64_t px = src->ne[0];
    const int64_t py = src->ne[1];
    const int64_t pa = px * py;

    const float * splane = (const float *) src->data;

    const int ka = k0 * k1;
    const int offset0 = -p0;
    const int offset1 = -p1;

    while (cdata < data_end) {
        for (int oy = 0; oy < py; ++oy) {
            const float * const srow = splane + oy * px;
            for (int ox = 0; ox < px; ++ox) {
                const float grad0 = srow[ox];

                const int ix = offset0 + ox * s0;
                const int iy = offset1 + oy * s1;

                if (op == GGML_OP_POOL_MAX) {
                    float maxval = -FLT_MAX;
                    int kxmax = -1;
                    int kymax = -1;

                    for (int ky = 0; ky < k1; ++ky) {
                        if (iy + ky < 0 || iy + ky >= dst->ne[1]) {
                            continue;
                        }
                        const void * drowf = (const void *)(cdataf + dst->nb[1] * (iy + ky));
                        for (int kx = 0; kx < k0; ++kx) {
                            int j = ix + kx;
                            if (j < 0 || j >= dst->ne[0]) {
                                continue;
                            }

                            const float val = dst->type == GGML_TYPE_F32 ?
                                ((const float *) drowf)[j] : GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t *) drowf)[j]);
                            if (val <= maxval) {
                                continue;
                            }

                            maxval = val;
                            kxmax = kx;
                            kymax = ky;
                        }
                    }

                    if (kxmax == -1 || kymax == -1) {
                        continue;
                    }

                    void * drow = (void *)(cdata + dst->nb[1] * (iy + kymax));
                    const int j = ix + kxmax;
                    if (dst->type == GGML_TYPE_F32) {
                        ((float *) drow)[j] += grad0;
                    } else {
                        ((ggml_fp16_t *) drow)[j] = GGML_CPU_FP32_TO_FP16(grad0 + GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t *) drow)[j]));
                    }
                } else if (op == GGML_OP_POOL_AVG) {
                    const float grad = grad0 / ka;

                    for (int ky = 0; ky < k1; ++ky) {
                        if (iy + ky < 0 || iy + ky >= dst->ne[1]) {
                            continue;
                        }
                        void * drow = (void *)(cdata + dst->nb[1] * (iy + ky));
                        for (int kx = 0; kx < k0; ++kx) {
                            int j = ix + kx;
                            if (j < 0 || j >= dst->ne[0]) {
                                continue;
                            }

                            if (dst->type == GGML_TYPE_F32) {
                                ((float *) drow)[j] += grad;
                            } else {
                                ((ggml_fp16_t *) drow)[j] += GGML_CPU_FP32_TO_FP16(grad);
                            }
                        }
                    }
                } else {
                    GGML_ASSERT(false);
                }
            }
        }

        cdata  += dst->nb[2];
        cdataf += dst->nb[2];
        splane += pa;
    }
}

// ggml_compute_forward_upscale

// OPT107-BEGIN
#if defined(__AVX512F__)
// AVX-512 bilinear (non-antialias) / bicubic upscale for one (i2,i3) plane.
// Requires contiguous rows in src (nb00 == 4) and dst (nb0 == 4). x-indices/weights precomputed once per call.
static void ggml_upscale_plane_avx512(const char * src, int64_t nb01, int64_t ne00, int64_t ne01,
                                      float * dst, int64_t nb1, int64_t ne0, int64_t ne1,
                                      float sf0, float sf1, float pixel_offset, bool bicubic,
                                      const int32_t * xi, const float * xw) {
    if (!bicubic) {
        // xi: [x0[ne0], x1[ne0]], xw: [dx[ne0]]
        for (int64_t i1 = 0; i1 < ne1; i1++) {
            const float y = ((float)i1 + pixel_offset) / sf1 - pixel_offset;
            int64_t y0 = (int64_t)floorf(y);
            int64_t y1 = y0 + 1;
            y0 = std::max(int64_t(0), std::min(y0, ne01 - 1));
            y1 = std::max(int64_t(0), std::min(y1, ne01 - 1));
            float dy = y - (float)y0;
            dy = std::max(0.0f, std::min(dy, 1.0f));
            const float * r0 = (const float *)(src + y0*nb01);
            const float * r1 = (const float *)(src + y1*nb01);
            float * out = (float *)((char *)dst + i1*nb1);
            const __m512 vdy  = _mm512_set1_ps(dy);
            const __m512 vdy1 = _mm512_set1_ps(1.0f - dy);
            const __m512 one  = _mm512_set1_ps(1.0f);
            int64_t i0 = 0;
            for (; i0 < ne0; i0 += 16) {
                const __mmask16 m = ne0 - i0 >= 16 ? (__mmask16)0xFFFF : (__mmask16)((1u << (ne0 - i0)) - 1);
                const __m512i ix0 = _mm512_maskz_loadu_epi32(m, xi + i0);
                const __m512i ix1 = _mm512_maskz_loadu_epi32(m, xi + ne0 + i0);
                const __m512  dx  = _mm512_maskz_loadu_ps(m, xw + i0);
                const __m512  dx1 = _mm512_sub_ps(one, dx);
                const __m512 a = _mm512_mask_i32gather_ps(_mm512_setzero_ps(), m, ix0, r0, 4);
                const __m512 b = _mm512_mask_i32gather_ps(_mm512_setzero_ps(), m, ix1, r0, 4);
                const __m512 c = _mm512_mask_i32gather_ps(_mm512_setzero_ps(), m, ix0, r1, 4);
                const __m512 d = _mm512_mask_i32gather_ps(_mm512_setzero_ps(), m, ix1, r1, 4);
                __m512 v = _mm512_mul_ps(_mm512_mul_ps(a, dx1), vdy1);
                v = _mm512_add_ps(v, _mm512_mul_ps(_mm512_mul_ps(b, dx), vdy1));
                v = _mm512_add_ps(v, _mm512_mul_ps(_mm512_mul_ps(c, dx1), vdy));
                v = _mm512_add_ps(v, _mm512_mul_ps(_mm512_mul_ps(d, dx), vdy));
                _mm512_mask_storeu_ps(out + i0, m, v);
            }
        }
    } else {
        // xi: 4 planes of clamped indices [k*ne0 + i0], xw: 4 planes of weights
        const float a = -0.75f;
        auto weight1 = [a](float x) { return ((a + 2) * x - (a + 3)) * x * x + 1; };
        auto weight2 = [a](float x) { return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a; };
        for (int64_t i1 = 0; i1 < ne1; i1++) {
            const float y = ((float)i1 + pixel_offset) / sf1 - pixel_offset;
            const int64_t y0 = (int64_t)floorf(y);
            const float dy = y - (float)y0;
            const float wy[4] = { weight2(dy + 1), weight1(dy), weight1(1 - dy), weight2(2 - dy) };
            const float * r[4];
            for (int k = 0; k < 4; k++) {
                const int64_t yy = std::max(int64_t(0), std::min(y0 - 1 + k, ne01 - 1));
                r[k] = (const float *)(src + yy*nb01);
            }
            float * out = (float *)((char *)dst + i1*nb1);
            for (int64_t i0 = 0; i0 < ne0; i0 += 16) {
                const __mmask16 m = ne0 - i0 >= 16 ? (__mmask16)0xFFFF : (__mmask16)((1u << (ne0 - i0)) - 1);
                __m512i ix[4]; __m512 w[4];
                for (int k = 0; k < 4; k++) {
                    ix[k] = _mm512_maskz_loadu_epi32(m, xi + k*ne0 + i0);
                    w[k]  = _mm512_maskz_loadu_ps(m, xw + k*ne0 + i0);
                }
                __m512 acc = _mm512_setzero_ps();
                for (int j = 0; j < 4; j++) {
                    __m512 h = _mm512_mul_ps(_mm512_mask_i32gather_ps(_mm512_setzero_ps(), m, ix[0], r[j], 4), w[0]);
                    for (int k = 1; k < 4; k++) {
                        h = _mm512_add_ps(h, _mm512_mul_ps(_mm512_mask_i32gather_ps(_mm512_setzero_ps(), m, ix[k], r[j], 4), w[k]));
                    }
                    acc = j == 0 ? _mm512_mul_ps(h, _mm512_set1_ps(wy[0])) : _mm512_add_ps(acc, _mm512_mul_ps(h, _mm512_set1_ps(wy[j])));
                }
                _mm512_mask_storeu_ps(out + i0, m, acc);
            }
        }
    }
}

// Fill x tables. Returns false if indices won't fit int32.
static bool ggml_upscale_xtables(int64_t ne0, int64_t ne00, float sf0, float pixel_offset, bool bicubic,
                                 std::vector<int32_t> & xi, std::vector<float> & xw) {
    if (ne00 > INT32_MAX / 4) return false;
    const float a = -0.75f;
    auto weight1 = [a](float x) { return ((a + 2) * x - (a + 3)) * x * x + 1; };
    auto weight2 = [a](float x) { return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a; };
    if (!bicubic) {
        xi.resize(2*ne0); xw.resize(ne0);
        for (int64_t i0 = 0; i0 < ne0; i0++) {
            const float x = ((float)i0 + pixel_offset) / sf0 - pixel_offset;
            int64_t x0 = (int64_t)floorf(x);
            int64_t x1 = x0 + 1;
            x0 = std::max(int64_t(0), std::min(x0, ne00 - 1));
            x1 = std::max(int64_t(0), std::min(x1, ne00 - 1));
            float dx = x - (float)x0;
            dx = std::max(0.0f, std::min(dx, 1.0f));
            xi[i0] = (int32_t)x0; xi[ne0 + i0] = (int32_t)x1; xw[i0] = dx;
        }
    } else {
        xi.resize(4*ne0); xw.resize(4*ne0);
        for (int64_t i0 = 0; i0 < ne0; i0++) {
            const float x = ((float)i0 + pixel_offset) / sf0 - pixel_offset;
            const int64_t x0 = (int64_t)floorf(x);
            const float dx = x - (float)x0;
            const float w[4] = { weight2(dx + 1), weight1(dx), weight1(1 - dx), weight2(2 - dx) };
            for (int k = 0; k < 4; k++) {
                xi[k*ne0 + i0] = (int32_t)std::max(int64_t(0), std::min(x0 - 1 + k, ne00 - 1));
                xw[k*ne0 + i0] = w[k];
            }
        }
    }
    return true;
}
#endif
// OPT107-END

static void ggml_compute_forward_upscale_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    float sf0 = (float)ne0/src0->ne[0];
    float sf1 = (float)ne1/src0->ne[1];
    float sf2 = (float)ne2/src0->ne[2];
    float sf3 = (float)ne3/src0->ne[3];
    float pixel_offset = 0.5f;

    const int32_t mode_flags = ggml_get_op_params_i32(dst, 0);
    const ggml_scale_mode mode = (ggml_scale_mode) (mode_flags & 0xFF);

    if (mode_flags & GGML_SCALE_FLAG_ALIGN_CORNERS) {
        pixel_offset = 0.0f;
        sf0 = ne0 > 1 && ne00 > 1 ? (float)(ne0 - 1) / (ne00 - 1) : sf0;
        sf1 = ne1 > 1 && ne01 > 1 ? (float)(ne1 - 1) / (ne01 - 1) : sf1;
    }

#if defined(__AVX512F__)
    {
        static std::atomic<int> cached{-1};
        const bool bic = mode == GGML_SCALE_MODE_BICUBIC;
        const bool bil = mode == GGML_SCALE_MODE_BILINEAR && !(mode_flags & GGML_SCALE_FLAG_ANTIALIAS);
        if ((bic || bil) && !params->use_ref && nb00 == sizeof(float) && nb0 == sizeof(float) &&
            ggml_opt_enabled(cached, "GGML_CPU_UPSCALE_AVX512")) {
            // planes are distributed as i2 = ith, ith+nth, ... : idle threads own none -> no allocation
            if (ith >= ne2) {
                return;
            }
            std::vector<int32_t> xi; std::vector<float> xw;
            if (ggml_upscale_xtables(ne0, ne00, sf0, pixel_offset, bic, xi, xw)) {
            for (int64_t i3 = 0; i3 < ne3; i3++) {
                const int64_t i03 = i3 / sf3;
                for (int64_t i2 = ith; i2 < ne2; i2 += nth) {
                    const int64_t i02 = i2 / sf2;
                    ggml_upscale_plane_avx512((const char *)src0->data + i02*nb02 + i03*nb03, nb01, ne00, ne01,
                                              (float *)((char *)dst->data + i2*nb2 + i3*nb3), nb1, ne0, ne1,
                                              sf0, sf1, pixel_offset, bic, xi.data(), xw.data());
                }
            }
            return;
            }
        }
    }
#endif

    if (mode == GGML_SCALE_MODE_NEAREST) {
        for (int64_t i3 = 0; i3 < ne3; i3++) {
            const int64_t i03 = i3 / sf3;
            for (int64_t i2 = ith; i2 < ne2; i2 += nth) {
                const int64_t i02 = i2 / sf2;
                for (int64_t i1 = 0; i1 < ne1; i1++) {
                    const int64_t i01 = i1 / sf1;
                    for (int64_t i0 = 0; i0 < ne0; i0++) {
                        const int64_t i00 = i0 / sf0;

                        const float * x = (float *)((char *) src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
                              float * y = (float *)((char *)  dst->data +  i0*nb0  +  i1*nb1  +  i2*nb2  +  i3*nb3);

                        *y = *x;
                    }
                }
            }
        }
    } else if (mode == GGML_SCALE_MODE_BILINEAR && (mode_flags & GGML_SCALE_FLAG_ANTIALIAS)) {
        // Similar to F.interpolate(..., mode="bilinear", align_corners=False, antialias=True)
        // https://github.com/pytorch/pytorch/blob/8871ff29b743948d1225389d5b7068f37b22750b/aten/src/ATen/native/cpu/UpSampleKernel.cpp
        auto triangle_filter = [](float x) -> float {
            return std::max(1.0f - fabsf(x), 0.0f);
        };

        // support and invscale, minimum 1 pixel for bilinear
        const float support1  = std::max(1.0f, 1.0f / sf1);
        const float invscale1 = 1.0f / support1;
        const float support0  = std::max(1.0f, 1.0f / sf0);
        const float invscale0 = 1.0f / support0;

        for (int64_t i3 = 0; i3 < ne3; i3++) {
            const int64_t i03 = i3 / sf3;
            for (int64_t i2 = ith; i2 < ne2; i2 += nth) {
                const int64_t i02 = i2 / sf2;
                for (int64_t i1 = 0; i1 < ne1; i1++) {
                    const float y = ((float) i1 + pixel_offset) / sf1;
                    for (int64_t i0 = 0; i0 < ne0; i0++) {
                        const float x = ((float) i0 + pixel_offset) / sf0;

                        // the range of source pixels that contribute
                        const int64_t x_min = std::max<int64_t>(x - support0 + pixel_offset, 0);
                        const int64_t x_max = std::min<int64_t>(x + support0 + pixel_offset, ne00);
                        const int64_t y_min = std::max<int64_t>(y - support1 + pixel_offset, 0);
                        const int64_t y_max = std::min<int64_t>(y + support1 + pixel_offset, ne01);

                        // bilinear filter with antialiasing
                        float val = 0.0f;
                        float total_weight = 0.0f;

                        for (int64_t sy = y_min; sy < y_max; sy++) {
                            const float weight_y = triangle_filter((sy - y + pixel_offset) * invscale1);

                            for (int64_t sx = x_min; sx < x_max; sx++) {
                                const float weight_x = triangle_filter((sx - x + pixel_offset) * invscale0);
                                const float weight = weight_x * weight_y;

                                if (weight <= 0.0f) {
                                    continue;
                                }

                                const float pixel = *(const float *)((const char *)src0->data + sx*nb00 + sy*nb01 + i02*nb02 + i03*nb03);
                                val += pixel * weight;
                                total_weight += weight;
                            }
                        }

                        if (total_weight > 0.0f) {
                            val /= total_weight;
                        }

                        float * dst_ptr = (float *)((char *)dst->data + i0*nb0 + i1*nb1 + i2*nb2 + i3*nb3);
                        *dst_ptr = val;
                    }
                }
            }
        }
    } else if (mode == GGML_SCALE_MODE_BILINEAR) {
        for (int64_t i3 = 0; i3 < ne3; i3++) {
            const int64_t i03 = i3 / sf3;
            for (int64_t i2 = ith; i2 < ne2; i2 += nth) {
                const int64_t i02 = i2 / sf2;
                for (int64_t i1 = 0; i1 < ne1; i1++) {
                    const float y = ((float)i1 + pixel_offset) / sf1 - pixel_offset;
                    int64_t y0 = (int64_t)floorf(y);
                    int64_t y1 = y0 + 1;

                    y0 = std::max(int64_t(0), std::min(y0, ne01 - 1));
                    y1 = std::max(int64_t(0), std::min(y1, ne01 - 1));

                    float dy = y - (float)y0;
                    dy = std::max(0.0f, std::min(dy, 1.0f));

                    for (int64_t i0 = 0; i0 < ne0; i0++) {
                        const float x = ((float)i0 + pixel_offset) / sf0 - pixel_offset;
                        int64_t x0 = (int64_t)floorf(x);
                        int64_t x1 = x0 + 1;

                        x0 = std::max(int64_t(0), std::min(x0, ne00 - 1));
                        x1 = std::max(int64_t(0), std::min(x1, ne00 - 1));

                        float dx = x - (float)x0;
                        dx = std::max(0.0f, std::min(dx, 1.0f));

                        // fetch the four surrounding pixel values and interpolate
                        const float a = *(const float *)((const char *)src0->data + x0*nb00 + y0*nb01 + i02*nb02 + i03*nb03);
                        const float b = *(const float *)((const char *)src0->data + x1*nb00 + y0*nb01 + i02*nb02 + i03*nb03);
                        const float c = *(const float *)((const char *)src0->data + x0*nb00 + y1*nb01 + i02*nb02 + i03*nb03);
                        const float d = *(const float *)((const char *)src0->data + x1*nb00 + y1*nb01 + i02*nb02 + i03*nb03);

                        const float val = a*(1 - dx)*(1 - dy) + b*dx*(1 - dy) + c*(1 - dx)*dy + d*dx*dy;

                        float * y_dst = (float *)((char *)dst->data + i0*nb0 + i1*nb1 + i2*nb2 + i3*nb3);
                        *y_dst = val;
                    }
                }
            }
        }
    } else if (mode == GGML_SCALE_MODE_BICUBIC) {
        // https://en.wikipedia.org/wiki/Bicubic_interpolation#Bicubic_convolution_algorithm
        const float a = -0.75f; // use alpha = -0.75 (same as PyTorch)
        auto weight1 = [a](float x) { return ((a + 2) * x - (a + 3)) * x * x + 1; };
        auto weight2 = [a](float x) { return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a; };
        auto bicubic = [=](float p0, float p1, float p2, float p3, float x) {
            const float w0 = weight2(x + 1);
            const float w1 = weight1(x + 0);
            const float w2 = weight1(1 - x);
            const float w3 = weight2(2 - x);
            return p0*w0 + p1*w1 + p2*w2 + p3*w3;
        };

        for (int64_t i3 = 0; i3 < ne3; i3++) {
            const int64_t i03 = i3 / sf3;
            for (int64_t i2 = ith; i2 < ne2; i2 += nth) {
                const int64_t i02 = i2 / sf2;
                for (int64_t i1 = 0; i1 < ne1; i1++) {
                    const float y = ((float)i1 + pixel_offset) / sf1 - pixel_offset;
                    const int64_t y0 = (int64_t)floorf(y);
                    const float dy = y - (float)y0;

                    for (int64_t i0 = 0; i0 < ne0; i0++) {
                        const float x = ((float)i0 + pixel_offset) / sf0 - pixel_offset;
                        const int64_t x0 = (int64_t)floorf(x);
                        const float dx = x - (float)x0;

                        auto p = [=](int64_t x_off, int64_t y_off) -> float {
                            int64_t i00 = std::max(int64_t(0), std::min(x0 + x_off, ne00 - 1));
                            int64_t i01 = std::max(int64_t(0), std::min(y0 + y_off, ne01 - 1));
                            return *(const float *)((const char *)src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
                        };

                        const float val = bicubic(
                            bicubic(p(-1,-1), p(0,-1), p(1,-1), p(2,-1), dx),
                            bicubic(p(-1, 0), p(0, 0), p(1, 0), p(2, 0), dx),
                            bicubic(p(-1, 1), p(0, 1), p(1, 1), p(2, 1), dx),
                            bicubic(p(-1, 2), p(0, 2), p(1, 2), p(2, 2), dx), dy);

                        float * y_dst = (float *)((char *)dst->data + i0*nb0 + i1*nb1 + i2*nb2 + i3*nb3);
                        *y_dst = val;
                    }
                }
            }
        }
    } else {
        GGML_ABORT("unsupported upscale mode");
    }
}

void ggml_compute_forward_upscale(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_upscale_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}


// ggml_compute_forward_pad

template<bool circular_t>
static void ggml_compute_forward_pad_f32(
    const ggml_compute_params * params,
          ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(dst->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    float * dst_ptr = (float *) dst->data;
    const int32_t lp0 = ggml_get_op_params_i32(dst, 0);
    const int32_t rp0 = ggml_get_op_params_i32(dst, 1);
    const int32_t lp1 = ggml_get_op_params_i32(dst, 2);
    const int32_t rp1 = ggml_get_op_params_i32(dst, 3);
    const int32_t lp2 = ggml_get_op_params_i32(dst, 4);
    const int32_t rp2 = ggml_get_op_params_i32(dst, 5);
    const int32_t lp3 = ggml_get_op_params_i32(dst, 6);
    const int32_t rp3 = ggml_get_op_params_i32(dst, 7);

    // Wave 23A: fast parallel memset/memcpy path for non-circular F32 pad (e.g. 248k-wide t_logits pad).
    if constexpr (!circular_t) {
        static const bool pad_fast_on = []() {
            const char * s = getenv("GGML_CPU_PAD_FAST");
            return s == nullptr || atoi(s) != 0;
        }();
        if (pad_fast_on && nb00 == sizeof(float) &&
            lp0 >= 0 && rp0 >= 0 && lp1 >= 0 && rp1 >= 0 &&
            lp2 >= 0 && rp2 >= 0 && lp3 >= 0 && rp3 >= 0 &&
            ne0 >= lp0 + rp0 && ne1 >= lp1 + rp1 && ne2 >= lp2 + rp2 && ne3 >= lp3 + rp3) {
            const int64_t nrows = ne1 * ne2 * ne3;
            const int64_t body0 = lp0;
            const int64_t body1 = ne0 - rp0;
            if (nth > 1 && nrows < nth && ne0 >= 4096) {
                const int64_t ncc_raw = (nth + nrows - 1) / nrows;
                const int64_t cstep = MAX((int64_t) 64, (((ne0 + ncc_raw - 1) / ncc_raw + 15) / 16) * 16);
                const int64_t ncc = (ne0 + cstep - 1) / cstep;
                const int64_t nt = nrows * ncc;
                const int64_t dt = (nt + nth - 1) / nth;
                const int64_t t0 = dt * ith;
                const int64_t t1 = MIN(t0 + dt, nt);
                for (int64_t t = t0; t < t1; ++t) {
                    const int64_t r  = t / ncc;
                    const int64_t cc = t % ncc;
                    const int64_t c0 = cc * cstep;
                    const int64_t c1 = MIN(c0 + cstep, ne0);
                    const int64_t i1 = r % ne1;
                    const int64_t i2 = (r / ne1) % ne2;
                    const int64_t i3 = r / (ne1 * ne2);
                    float * drow = dst_ptr + r * ne0;
                    if (i1 < lp1 || i1 >= ne1 - rp1 || i2 < lp2 || i2 >= ne2 - rp2 || i3 < lp3 || i3 >= ne3 - rp3) {
                        memset(drow + c0, 0, (size_t)(c1 - c0) * sizeof(float));
                    } else {
                        const char * srow = (const char *) src0->data + (i3 - lp3)*nb03 + (i2 - lp2)*nb02 + (i1 - lp1)*nb01;
                        if (c0 < body0) {
                            const int64_t z1 = MIN(c1, body0);
                            memset(drow + c0, 0, (size_t)(z1 - c0) * sizeof(float));
                        }
                        const int64_t b0 = MAX(c0, body0);
                        const int64_t b1 = MIN(c1, body1);
                        if (b0 < b1) {
                            memcpy(drow + b0, srow + (size_t)(b0 - lp0) * sizeof(float), (size_t)(b1 - b0) * sizeof(float));
                        }
                        if (c1 > body1) {
                            const int64_t z0 = MAX(c0, body1);
                            memset(drow + z0, 0, (size_t)(c1 - z0) * sizeof(float));
                        }
                    }
                }
                return;
            }
            for (int64_t r = ith; r < nrows; r += nth) {
                const int64_t i1 = r % ne1;
                const int64_t i2 = (r / ne1) % ne2;
                const int64_t i3 = r / (ne1 * ne2);
                float * drow = dst_ptr + r * ne0;
                if (i1 < lp1 || i1 >= ne1 - rp1 || i2 < lp2 || i2 >= ne2 - rp2 || i3 < lp3 || i3 >= ne3 - rp3) {
                    memset(drow, 0, (size_t) ne0 * sizeof(float));
                } else {
                    const char * srow = (const char *) src0->data + (i3 - lp3)*nb03 + (i2 - lp2)*nb02 + (i1 - lp1)*nb01;
                    if (lp0 > 0) {
                        memset(drow, 0, (size_t) lp0 * sizeof(float));
                    }
                    if (body1 > body0) {
                        memcpy(drow + body0, srow, (size_t)(body1 - body0) * sizeof(float));
                    }
                    if (rp0 > 0) {
                        memset(drow + body1, 0, (size_t) rp0 * sizeof(float));
                    }
                }
            }
            return;
        }
    }

    if constexpr (circular_t) {
        // OPT-156: circular pad as contiguous wrapped-run memcpy per dst row (bit-exact copy).
        static std::atomic<int> opt156_pad_cached{-1};
        if (!params->use_ref && nb00 == sizeof(float) &&
            ((const char *) dst->data + ggml_nbytes(dst) <= (const char *) src0->data ||
             (const char *) src0->data + ggml_nbytes(src0) <= (const char *) dst->data) &&
            ggml_opt_enabled(opt156_pad_cached, "GGML_CPU_DIAG_MASK_PAD_AVX512")) {
            const int64_t si0 = ggml_wrap_around(0 - lp0, ne00);
            for (int64_t i3 = 0; i3 < ne3; ++i3) {
                for (int64_t i2 = 0; i2 < ne2; ++i2) {
                    for (int64_t i1 = ith; i1 < ne1; i1 += nth) {
                        float * drow = dst_ptr + i3*(ne0*ne1*ne2) + i2*(ne0*ne1) + i1*ne0;
                        const float * srow = (const float *)((const char *) src0->data +
                            ggml_wrap_around(i3 - lp3, ne03)*nb03 +
                            ggml_wrap_around(i2 - lp2, ne02)*nb02 +
                            ggml_wrap_around(i1 - lp1, ne01)*nb01);
                        int64_t i0 = 0;
                        int64_t s  = si0;
                        while (i0 < ne0) {
                            const int64_t run = MIN(ne0 - i0, ne00 - s);
                            memcpy(drow + i0, srow + s, (size_t) run * sizeof(float));
                            i0 += run;
                            s = 0;
                        }
                    }
                }
            }
            return;
        }
    }

    // TODO: optimize

    for (int64_t i2 = 0; i2 < ne2; ++i2) {
        for (int64_t i1 = ith; i1 < ne1; i1 += nth) {
            for (int64_t i0 = 0; i0 < ne0; ++i0) {
                for (int64_t i3 = 0; i3 < ne3; ++i3) {
                    // circular means wrap around on a torus, so x and y loop around
                    if constexpr (circular_t) {
                        const int64_t dst_idx = i3*(ne0*ne1*ne2) + i2*(ne0*ne1) + i1*ne0 + i0;
                        const int64_t src_i0 = ggml_wrap_around(i0 - lp0, ne00);
                        const int64_t src_i1 = ggml_wrap_around(i1 - lp1, ne01);
                        const int64_t src_i2 = ggml_wrap_around(i2 - lp2, ne02);
                        const int64_t src_i3 = ggml_wrap_around(i3 - lp3, ne03);

                        const int64_t src_idx =
                            src_i3*nb03 +
                            src_i2*nb02 +
                            src_i1*nb01 +
                            src_i0*nb00;

                        const float * src_ptr = (const float *)((char *) src0->data + src_idx);
                        dst_ptr[dst_idx] = *src_ptr;
                    } else {
                        const int64_t dst_idx = i3*(ne0*ne1*ne2) + i2*(ne0*ne1) + i1*ne0 + i0;
                        if ((i0 >= lp0 && i0 < ne0 - rp0) \
                            && (i1 >= lp1 && i1 < ne1 - rp1) \
                            && (i2 >= lp2 && i2 < ne2 - rp2) \
                            && (i3 >= lp3 && i3 < ne3 - rp3)) {
                            const int64_t src_idx = (i3 - lp3)*nb03 + (i2 - lp2)*nb02 + (i1 - lp1)*nb01 + (i0 - lp0)*nb00;
                            const float * src_ptr = (const float *)((char *) src0->data + src_idx);
                            dst_ptr[dst_idx] = *src_ptr;
                        } else {
                            dst_ptr[dst_idx] = 0;
                        }
                    }
                }
            }
        }
    }
}


void ggml_compute_forward_pad(
    const ggml_compute_params * params,
    ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const bool circular = (bool) ggml_get_op_params_i32(dst, 8);
    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                if (circular) {
                    ggml_compute_forward_pad_f32<true>(params, dst);
                } else {
                    ggml_compute_forward_pad_f32<false>(params, dst);
                }
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_pad_reflect_1d

void ggml_compute_forward_pad_reflect_1d(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    const int ith = params->ith;
    const int nth = params->nth;

    const int32_t * opts = (const int32_t *) dst->op_params;
    const int p0 = opts[0];
    const int p1 = opts[1];

    GGML_TENSOR_UNARY_OP_LOCALS

    for (int64_t i3 = 0; i3 < ne3; i3++) {
        for (int64_t i2 = 0; i2 < ne2; i2++) {
            for (int64_t i1 = ith; i1 < ne1; i1 += nth) {
                float * left  = (float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*nb1 +         p0*nb0);
                float * right = (float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*nb1 + (ne0-p1-1)*nb0);

                ggml_vec_cpy_f32(ne00, left, (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

                for (int i0 = 1; i0 <= p0; i0++) { left[-i0] = left[i0];   }
                for (int i0 = 1; i0 <= p1; i0++) { right[i0] = right[-i0]; }
            }
        }
    }
}

// ggml_compute_forward_roll

static int64_t ggml_wrap_index(int64_t i, int64_t ne) {
    if (i < 0) {
        return i + ne;
    } else if (i >= ne) {
        return i - ne;
    }
    return i;
}

static void ggml_compute_forward_roll_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const float * src_data = (const float *) src0->data;
    float * dst_data = (float *) dst->data;

    GGML_TENSOR_UNARY_OP_LOCALS

    const int s0 = ggml_get_op_params_i32(dst, 0);
    const int s1 = ggml_get_op_params_i32(dst, 1);
    const int s2 = ggml_get_op_params_i32(dst, 2);
    const int s3 = ggml_get_op_params_i32(dst, 3);

    const int64_t total = ne1 * ne2 * ne3;
    const int64_t per_thread = (total + params->nth) / params->nth;
    const int64_t start = params->ith * per_thread;
    const int64_t end   = std::min(start + per_thread, total);

    for (int64_t i = start; i < end; ++i) {
        const int64_t i1 = i % ne1;
        const int64_t i2 = (i / ne1) % ne2;
        const int64_t i3 = i / (ne2 * ne1);
        float * dst_row = dst_data + (i3*nb3 + i2*nb2 + i1*nb1) / sizeof(float);

        const int64_t i01 = ggml_wrap_index(i1 - s1, ne01);
        const int64_t i02 = ggml_wrap_index(i2 - s2, ne02);
        const int64_t i03 = ggml_wrap_index(i3 - s3, ne03);
        const float * src_row = src_data + (i03*nb03 + i02*nb02 + i01*nb01) / sizeof(float);

        const int64_t s = ggml_wrap_index(-s0, ne00);
        const int64_t n = ne00 - s;
        ggml_vec_cpy_f32(n, dst_row,     src_row + s);
        ggml_vec_cpy_f32(s, dst_row + n, src_row);
    }
}

void ggml_compute_forward_roll(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_roll_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_arange

static void ggml_compute_forward_arange_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    GGML_ASSERT(dst->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const float start = ggml_get_op_params_f32(dst, 0);
    const float stop  = ggml_get_op_params_f32(dst, 1);
    const float step  = ggml_get_op_params_f32(dst, 2);

    const int64_t steps = (int64_t) ceilf((stop - start) / step);

    GGML_ASSERT(ggml_nelements(dst) == steps);

    for (int64_t i = ith; i < steps; i+= nth) {
        float value = start + step * i;
        ((float *)dst->data)[i] = value;
    }
}

void ggml_compute_forward_arange(
    const ggml_compute_params * params,
    ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_arange_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_compute_forward_timestep_embedding_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    const int dim = ggml_get_op_params_i32(dst, 0);
    const int max_period = ggml_get_op_params_i32(dst, 1);

    int half = dim / 2;

    for (int64_t i = 0; i < ne00; i++) {
        float * embed_data = (float *)((char *)  dst->data +  i*nb1);
        for (int64_t j = ith; j < half; j += nth) {
            float timestep = ((float *)src0->data)[i];
            float freq = (float)expf(-logf(max_period) * j / half);
            float arg = timestep * freq;
            embed_data[j] = cosf(arg);
            embed_data[j + half] = sinf(arg);
        }
        if (dim % 2 != 0 && ith == 0) {
            embed_data[2 * half] = 0.f;
        }
    }
}

void ggml_compute_forward_timestep_embedding(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_timestep_embedding_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_argsort

template<enum ggml_sort_order order>
struct cmp_argsort {
    const float * data;
    bool operator()(int32_t a, int32_t b) const {
        if constexpr (order == GGML_SORT_ORDER_ASC) {
            return data[a] < data[b];
        } else {
            return data[a] > data[b];
        }
    }
};

static void ggml_compute_forward_argsort_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(nb0 == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nr = ggml_nrows(src0);

    ggml_sort_order order = (ggml_sort_order) ggml_get_op_params_i32(dst, 0);

    static const bool argsort_radix_on = []() {
        const char * s = getenv("GGML_CPU_ARGSORT_RADIX");
        return s == nullptr || atoi(s) != 0;
    }();

#if defined(__AVX512F__)
    // OPT-155: AVX-512 bitonic network on (key<<32|idx) u64; bit-identical to the stable radix path.
    static std::atomic<int> argsort_avx512_cached{-1};
    const bool argsort_avx512 = ne0 <= 512 && !params->use_ref &&
        (order == GGML_SORT_ORDER_ASC || order == GGML_SORT_ORDER_DESC) &&
        ggml_opt_enabled(argsort_avx512_cached, "GGML_CPU_ARGSORT_AVX512");
#endif

    for (int64_t i = ith; i < nr; i += nth) {
        const float * src_data = (float *)((char *) src0->data + i*nb01);

        int32_t * dst_data = (int32_t *)((char *) dst->data + i*nb1);

#if defined(__AVX512F__)
        if (argsort_avx512 &&
            ggml_argsort_f32_avx512(src_data, dst_data, ne0, order == GGML_SORT_ORDER_DESC)) {
            continue;
        }
#endif

        // Wave 23C: branchless 8-bit LSB radix sort on (order_preserving_f32_key, idx) for router-sized rows (32..1024).
        if (argsort_radix_on && ne0 >= 32 && ne0 <= 1024 &&
            (order == GGML_SORT_ORDER_ASC || order == GGML_SORT_ORDER_DESC)) {
            uint64_t buf0[1024];
            uint64_t buf1[1024];
            bool has_nan = false;
            uint32_t k_or  = 0u;
            uint32_t k_and = 0xFFFFFFFFu;
            const uint32_t desc_mask = (order == GGML_SORT_ORDER_DESC) ? 0xFFFFFFFFu : 0u;
            for (int64_t j = 0; j < ne0; ++j) {
                uint32_t u;
                memcpy(&u, src_data + j, sizeof(uint32_t));
                if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
                    has_nan = true;
                    break;
                }
                if (u == 0x80000000u) {
                    u = 0u; // canonicalize -0.0f to +0.0f
                }
                const uint32_t flip = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
                const uint32_t key  = flip ^ desc_mask;
                k_or  |= key;
                k_and &= key;
                buf0[j] = ((uint64_t) key << 32) | (uint32_t) j;
            }
            if (!has_nan) {
                const uint32_t k_diff = k_or ^ k_and;
                uint64_t * src_buf = buf0;
                uint64_t * dst_buf = buf1;
                for (int p = 0; p < 4; ++p) {
                    const int shift = 32 + p * 8;
                    if (((k_diff >> (p * 8)) & 0xFFu) == 0u) {
                        continue;
                    }
                    uint16_t cnt[256] = {};
                    for (int64_t j = 0; j < ne0; ++j) {
                        cnt[(src_buf[j] >> shift) & 0xFFu]++;
                    }
                    uint16_t sum = 0;
                    for (int b = 0; b < 256; ++b) {
                        const uint16_t c = cnt[b];
                        cnt[b] = sum;
                        sum += c;
                    }
                    for (int64_t j = 0; j < ne0; ++j) {
                        const uint64_t v = src_buf[j];
                        dst_buf[cnt[(v >> shift) & 0xFFu]++] = v;
                    }
                    uint64_t * tmp = src_buf;
                    src_buf = dst_buf;
                    dst_buf = tmp;
                }
                for (int64_t j = 0; j < ne0; ++j) {
                    dst_data[j] = (int32_t) (src_buf[j] & 0xFFFFFFFFu);
                }
                continue;
            }
        }

        for (int64_t j = 0; j < ne0; j++) {
            dst_data[j] = j;
        }

        switch (order) {
            case GGML_SORT_ORDER_ASC:
                std::sort(dst_data, dst_data + ne0, cmp_argsort<GGML_SORT_ORDER_ASC>{src_data});
                break;

            case GGML_SORT_ORDER_DESC:
                std::sort(dst_data, dst_data + ne0, cmp_argsort<GGML_SORT_ORDER_DESC>{src_data});
                break;

            default:
                GGML_ABORT("invalid sort order");
        }
    }
}

void ggml_compute_forward_argsort(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_argsort_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// OPT-162 (GGML_CPU_MOE_SIGMOID_ROUTER_FUSE=1, default OFF): SIGMOID MoE router chain (Nemotron-H MoE, Inkling-2):
//   SIGMOID(logits) -> [ADD(bias)] -> ARGSORT(DESC) -> VIEW(K) -> RESHAPE -> GET_ROWS ->
//   [RESHAPE -> SUM_ROWS -> CLAMP|SCALE_BIAS -> DIV -> [RESHAPE]] -> [SCALE(w_scale)]
// One pass per token row, rows split across threads, zero internal barriers.  Expert IDs identical to the
// unfused graph, weights within 1 ulp (normalize/scale tail): same sigmoid implementation, identical ADD,
// argsort order reproduced exactly (radix path =
// value DESC / index ASC with -0 == +0; NaN / E < 32 / E > 1024 / radix off -> the very same std::sort
// call on the full row), SUM_ROWS via ggml_vec_sum_f32, then CLAMP|SCALE_BIAS, DIV, SCALE.
void ggml_compute_forward_moe_sigmoid_route_fused(
        const ggml_compute_params * params,
        const ggml_tensor * logits,
        const ggml_tensor * bias,
        ggml_tensor * ids_dst,
        ggml_tensor * w_dst,
        int norm_mode,
        float clamp_min,
        float clamp_max,
        float eps_scale,
        float w_scale) {

    static const bool argsort_radix_on = []() {
        const char * s = getenv("GGML_CPU_ARGSORT_RADIX");
        return s == nullptr || atoi(s) != 0;
    }();

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t E = logits->ne[0];
    const int64_t T = logits->ne[1];
    const int64_t K = ids_dst->ne[0];

    const float * bias_base = bias ? (const float *) bias->data : nullptr;

    float   probs[1024];
    float   sel[1024];
    int32_t idx[1024];
    float   wk[64];

    for (int64_t t = ith; t < T; t += nth) {
        const float * lp = (const float *) ((const char *) logits->data + (size_t) t * logits->nb[1]);
        ggml_cpu_sigmoid_row_f32((int) E, probs, lp);
        const float * sv = probs;
        if (bias_base) {
            for (int64_t e = 0; e < E; ++e) {
                sel[e] = probs[e] + bias_base[e];
            }
            sv = sel;
        }

        bool has_nan = false;
        for (int64_t e = 0; e < E; ++e) {
            has_nan |= (sv[e] != sv[e]);
        }

        if (argsort_radix_on && E >= 32 && !has_nan) {
            // stable top-K == radix argsort prefix: value DESC, index ASC on ties (-0.0f == +0.0f)
            float   tv[64];
            int64_t cnt = 0;
            for (int64_t e = 0; e < E; ++e) {
                const float v = sv[e];
                if (cnt == K && !(v > tv[K - 1])) {
                    continue;
                }
                int64_t j = cnt < K ? cnt++ : K - 1;
                while (j > 0 && tv[j - 1] < v) {
                    tv[j] = tv[j - 1]; idx[j] = idx[j - 1]; --j;
                }
                tv[j] = v; idx[j] = (int32_t) e;
            }
        } else {
            for (int64_t e = 0; e < E; ++e) {
                idx[e] = (int32_t) e;
            }
            std::sort(idx, idx + E, cmp_argsort<GGML_SORT_ORDER_DESC>{sv});
        }

        int32_t * id_out = (int32_t *) ((char *) ids_dst->data + (size_t) t * ids_dst->nb[1]);
        for (int64_t j = 0; j < K; ++j) {
            id_out[j] = idx[j];
            wk[j]     = probs[idx[j]];
        }

        float denom = 1.0f;
        if (norm_mode != 0) {
            ggml_vec_sum_f32((int) K, &denom, wk);
            if (norm_mode == 1) {
                denom = MAX(MIN(denom, clamp_max), clamp_min);
            } else if (norm_mode == 2) {
                denom = denom * 1.0f + eps_scale;
            }
        }

        float * w_out = (float *) w_dst->data + (size_t) t * (size_t) K;
        for (int64_t j = 0; j < K; ++j) {
            float w = norm_mode != 0 ? wk[j] / denom : wk[j];
            if (w_scale != 1.0f) {
                w *= w_scale;
            }
            w_out[j] = w;
        }
    }
}

// ggml_compute_forward_top_k

// Wave26 P2: threads-per-row cap for the exact radix TOP_K (default 16 = previous behavior).
static int64_t ggml_cpu_topk_tpr_max(void) {
    static const int64_t v = [] {
        const char * e = getenv("GGML_TOPK_TPR_MAX");
        const long long n = e ? atoll(e) : 16;
        return (int64_t) (n < 2 ? 2 : (n > 96 ? 96 : n));
    }();
    return v;
}

struct cmp_top_k {
    const float * data;
    bool operator()(int32_t a, int32_t b) const {
        return data[a] > data[b];
    }
};

// [Q38FN-TOPK-SELECT] GGML_CPU_TOPK_SELECT replaces the reference indirect std::partial_sort:
//   1 = EXACT (default ON): the libstdc++ __heap_select + __sort_heap steps replayed on contiguous (value, index)
//       pairs, with a branch-free skip over runs that cannot enter the heap. Every comparison the reference makes
//       is made here on the same values in the same order, so dst is bit-identical, ties included.
//   0 = reference std::partial_sort (opt-out kill-switch).
//   C22 fold: the lossy mode 2 (packed-key nth_element select) failed quality and is NOT carried; any value
//       other than 1 selects the reference path.
extern "C" int ggml_cpu_topk_select_enabled(void) {
    static const int mode = [] {
        const char * e = getenv("GGML_CPU_TOPK_SELECT");
        int v = (e == nullptr || *e == '\0') ? 1 : atoi(e);
        if (v != 1) {
            v = 0;
        }
        GGML_LOG_INFO("ggml_cpu: GGML_CPU_TOPK_SELECT = %d (%s)\n", v,
                v == 1 ? "top_k exact heap replay on contiguous pairs" :
                "reference std::partial_sort top_k");
        return v;
    }();
    return mode;
}

// ---- mode 1: the libstdc++ heap algorithms (bits/stl_heap.h), comparator a.v > b.v ----
struct ggml_topk_pair { float v; int32_t i; };

static inline void ggml_topk_push_heap(ggml_topk_pair * first, int64_t hole, int64_t top, ggml_topk_pair value) {
    int64_t parent = (hole - 1) / 2;
    while (hole > top && first[parent].v > value.v) {
        first[hole] = first[parent];
        hole   = parent;
        parent = (hole - 1) / 2;
    }
    first[hole] = value;
}

static inline void ggml_topk_adjust_heap(ggml_topk_pair * first, int64_t hole, int64_t len, ggml_topk_pair value) {
    const int64_t top = hole;
    int64_t second = hole;
    while (second < (len - 1) / 2) {
        second = 2 * (second + 1);
        if (first[second].v > first[second - 1].v) {
            second--;
        }
        first[hole] = first[second];
        hole = second;
    }
    if ((len & 1) == 0 && second == (len - 2) / 2) {
        second = 2 * (second + 1);
        first[hole] = first[second - 1];
        hole = second - 1;
    }
    ggml_topk_push_heap(first, hole, top, value);
}

static void ggml_topk_exact_row(const float * src, int64_t n, int64_t k, ggml_topk_pair * h, int32_t * dst) {
    for (int64_t j = 0; j < k; ++j) {
        h[j] = { src[j], (int32_t) j };
    }
    // __make_heap
    if (k >= 2) {
        for (int64_t parent = (k - 2) / 2; ; --parent) {
            ggml_topk_adjust_heap(h, parent, k, h[parent]);
            if (parent == 0) {
                break;
            }
        }
    }
    // __heap_select: element j enters iff src[j] > top (the evicted top's store into the tail is never read)
    int64_t j = k;
    float top = h[0].v;
    while (j < n) {
        // skip 16 at a time while none can enter; the scalar test below is the reference's own test
        while (j + 16 <= n) {
            int any = 0;
            for (int u = 0; u < 16; ++u) {
                any |= src[j + u] > top;
            }
            if (any) {
                break;
            }
            j += 16;
        }
        const int64_t end = std::min<int64_t>(n, j + 16);
        for (; j < end; ++j) {
            if (src[j] > top) {
                ggml_topk_adjust_heap(h, 0, k, { src[j], (int32_t) j });
                top = h[0].v;
            }
        }
    }
    // __sort_heap
    for (int64_t last = k; last > 1; ) {
        --last;
        const ggml_topk_pair value = h[last];
        h[last] = h[0];
        ggml_topk_adjust_heap(h, 0, last, value);
    }
    for (int64_t t = 0; t < k; ++t) {
        dst[t] = h[t].i;
    }
}

static void ggml_compute_forward_top_k_f32_select(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(ne00 <= (int64_t) INT32_MAX);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nr    = ggml_nrows(src0);
    const int64_t top_k = ne0;

    // the planner reserves 2 int32 per element per task (one (value, index) pair per cell)
    uint64_t * keys = (uint64_t *) ((int32_t *) params->wdata + (2*ne00 + CACHE_LINE_SIZE_F32) * ith);

    for (int64_t i = ith; i < nr; i += nth) {
        const float * src_data = (const float *)((const char *) src0->data + i*nb01);
        int32_t * dst_data = (int32_t *)((char *) dst->data + i*nb1);
        ggml_topk_exact_row(src_data, ne00, top_k, (ggml_topk_pair *) keys, dst_data);
        // same convention as the reference: the order is not important
        if (top_k > 1) {
            std::swap(dst_data[0], dst_data[1]);
        }
    }
}

extern "C" int ggml_cpu_topk_exact_enabled(void) {
    static const int mode = [] {
        const char * e = getenv("GGML_CPU_TOPK_EXACT");
        return (e != nullptr && *e != '\0') ? atoi(e) : 2;
    }();
    return mode;
}

static inline uint32_t ggml_topk_f32_to_ord(float f) {
    if (f == 0.0f) f = 0.0f; // normalize -0.0f to +0.0f so radix ordering matches IEEE-754 ==
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

#if defined(__AVX512F__)
static inline __m512i ggml_topk_f32_to_ord_512(__m512 vf) {
    // vf + +0.0f maps -0.0f -> +0.0f without affecting any other finite/inf float
    const __m512i u    = _mm512_castps_si512(_mm512_add_ps(vf, _mm512_setzero_ps()));
    const __m512i sign = _mm512_set1_epi32((int) 0x80000000u);
    const __m512i neg  = _mm512_srai_epi32(u, 31);
    const __m512i mask = _mm512_or_si512(neg, sign);
    return _mm512_xor_si512(u, mask);
}
#endif

static bool ggml_topk_prefill_radix_row(const float * src, int64_t n, int64_t k,
                                        ggml_topk_pair * heap, int32_t * dst) {
    alignas(64) int32_t hist[2048] = {};
    int64_t j = 0;
#if defined(__AVX512F__)
    alignas(64) uint32_t bins[16];
    for (; j + 16 <= n; j += 16) {
        const __m512 v = _mm512_loadu_ps(src + j);
        if (_mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q)) return false;
        _mm512_store_si512((__m512i *) bins, _mm512_srli_epi32(ggml_topk_f32_to_ord_512(v), 21));
        for (int u = 0; u < 16; ++u) ++hist[bins[u]];
    }
#endif
    for (; j < n; ++j) {
        if (std::isnan(src[j])) return false;
        ++hist[ggml_topk_f32_to_ord(src[j]) >> 21];
    }
    int64_t count = 0;
    int bucket = 2047;
    for (; bucket > 0 && count + hist[bucket] < k; --bucket) count += hist[bucket];
    if (hist[bucket] > 4 * k) return false;

    for (j = 0; j < k; ++j) heap[j] = { src[j], (int32_t) j };
    for (int64_t parent = (k - 2) / 2; ; --parent) {
        ggml_topk_adjust_heap(heap, parent, k, heap[parent]);
        if (parent == 0) break;
    }
    float top = heap[0].v;
    for (j = k; j < n && (ggml_topk_f32_to_ord(top) >> 21) < (uint32_t) bucket; ++j) {
        if (src[j] > top) {
            ggml_topk_adjust_heap(heap, 0, k, { src[j], (int32_t) j });
            top = heap[0].v;
        }
    }
#if defined(__AVX512F__)
    const __m512i vb = _mm512_set1_epi32(bucket);
    const __m512i step = _mm512_set1_epi32(16);
    __m512i idx = _mm512_add_epi32(_mm512_set1_epi32((int32_t) j),
            _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
    alignas(64) int32_t candidates[16];
    for (; j + 16 <= n; j += 16) {
        const __m512i hi = _mm512_srli_epi32(ggml_topk_f32_to_ord_512(_mm512_loadu_ps(src + j)), 21);
        const __mmask16 mask = _mm512_cmp_epu32_mask(hi, vb, _MM_CMPINT_NLT);
        _mm512_mask_compressstoreu_epi32(candidates, mask, idx);
        const int nc = __builtin_popcount((unsigned) mask);
        for (int c = 0; c < nc; ++c) {
            const int32_t i = candidates[c];
            if (src[i] > top) {
                ggml_topk_adjust_heap(heap, 0, k, { src[i], i });
                top = heap[0].v;
            }
        }
        idx = _mm512_add_epi32(idx, step);
    }
#endif
    for (; j < n; ++j) {
        if (src[j] > top) {
            ggml_topk_adjust_heap(heap, 0, k, { src[j], (int32_t) j });
            top = heap[0].v;
        }
    }
    for (int64_t last = k; last > 1; ) {
        --last;
        const ggml_topk_pair value = heap[last];
        heap[last] = heap[0];
        ggml_topk_adjust_heap(heap, 0, last, value);
    }
    for (int64_t i = 0; i < k; ++i) dst[i] = heap[i].i;
    return true;
}

static inline float ggml_topk_ord_to_f32(uint32_t o) {
    const uint32_t u = (o & 0x80000000u) ? (o & 0x7fffffffu) : ~o;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static void ggml_compute_forward_top_k_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(nb0 == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nr = ggml_nrows(src0);

    const int top_k = ne0;

    static const bool prefill_radix = [] {
        const char * e = getenv("GGML_CPU_TOPK_PREFILL_RADIX");
        return e != nullptr && strcmp(e, "1") == 0;
    }();
    if (prefill_radix && nr >= nth && ne00 >= 4096 && ne00 <= INT32_MAX &&
        top_k >= 64 && top_k <= 2048 && top_k < ne00 &&
        (size_t) nth * (size_t) top_k * sizeof(ggml_topk_pair) <= params->wsize) {
        ggml_topk_pair * heap = (ggml_topk_pair *) params->wdata + (int64_t) top_k * ith;
        for (int64_t i = ith; i < nr; i += nth) {
            const float * src_data = (const float *) ((const char *) src0->data + i*nb01);
            int32_t * dst_data = (int32_t *) ((char *) dst->data + i*nb1);
            if (!ggml_topk_prefill_radix_row(src_data, ne00, top_k, heap, dst_data)) {
                ggml_topk_exact_row(src_data, ne00, top_k, heap, dst_data);
            }
            std::swap(dst_data[0], dst_data[1]);
        }
        return;
    }

    // [Wave8 TOPK_EXACT=2] Parallel 2-pass 11-bit radix histogram + AVX-512 compressstore.
    // Eliminates single-threaded O(N) heap scan at nr=1 (~15-20 us vs ~300-750 us @ d64k, k=2048).
    // Exact index set (ascending-index tie-break, -0.0f normalized to +0.0f); falls back on NaN.
    const int64_t tpr_avail = nr > 0 ? nth / nr : 0;
    const int64_t tpr = std::min<int64_t>(tpr_avail, ggml_cpu_topk_tpr_max());
    const int64_t k   = top_k;
    const int exact_mode = ggml_cpu_topk_exact_enabled();
    if (exact_mode == 2 && tpr >= 2 && ne00 >= 4096 && top_k > 0 && top_k < ne00 &&
        ne00 <= (int64_t) INT32_MAX) {
        constexpr int64_t BINS = 2048;
        const int64_t row_i32_h = tpr * BINS + 2 * (ne00 + 16) + 2 * tpr + 32;
        const size_t  need_b_h  = (size_t) nr * (size_t) row_i32_h * sizeof(int32_t);
        if (need_b_h <= params->wsize) {
            const int64_t row = ith / tpr;
            const int64_t sub = ith % tpr;
            int32_t * hist_all = nullptr;
            int32_t * cand_gt  = nullptr;
            int32_t * cand_eq  = nullptr;
            int32_t * cnt_gt   = nullptr;
            int32_t * cnt_eq   = nullptr;
            const float * src_data = nullptr;
            int64_t c0 = 0, c1 = 0;
            bool has_nan = false;

            if (row < nr) {
                int32_t * base = (int32_t *) params->wdata + row * row_i32_h;
                hist_all = base;
                cand_gt  = hist_all + tpr * BINS;
                cand_eq  = cand_gt  + (ne00 + 16);
                cnt_gt   = cand_eq  + (ne00 + 16);
                cnt_eq   = cnt_gt   + tpr;
                src_data = (const float *) ((const char *) src0->data + row * nb01);
                c0 = (ne00 * sub) / tpr;
                c1 = (ne00 * (sub + 1)) / tpr;

                int32_t * h = hist_all + sub * BINS;
                memset(h, 0, BINS * sizeof(int32_t));
                int64_t j = c0;
#if defined(__AVX512F__)
                alignas(64) uint32_t obuf[16];
                for (; j + 16 <= c1; j += 16) {
                    const __m512 vx = _mm512_loadu_ps(src_data + j);
                    if (_mm512_cmp_ps_mask(vx, vx, _CMP_UNORD_Q)) { has_nan = true; break; }
                    _mm512_store_si512((__m512i *) obuf, _mm512_srli_epi32(ggml_topk_f32_to_ord_512(vx), 21));
                    for (int u = 0; u < 16; ++u) h[obuf[u]]++;
                }
#endif
                if (!has_nan) {
                    for (; j < c1; ++j) {
                        if (std::isnan(src_data[j])) { has_nan = true; break; }
                        h[ggml_topk_f32_to_ord(src_data[j]) >> 21]++;
                    }
                }
                cnt_gt[sub] = has_nan ? -1 : 0;
            }
            ggml_barrier(params->threadpool);

            bool row_nan = false;
            uint32_t b1 = 0;
            if (row < nr) {
                for (int64_t t = 0; t < tpr; ++t) if (cnt_gt[t] < 0) { row_nan = true; break; }
                if (!row_nan) {
                    int64_t acc = 0;
                    for (int64_t b = BINS - 1; b >= 0; --b) {
                        int64_t s = 0;
                        for (int64_t t = 0; t < tpr; ++t) s += hist_all[t * BINS + b];
                        if (acc + s >= k) { b1 = (uint32_t) b; break; }
                        acc += s;
                    }
                }
            }
            ggml_barrier(params->threadpool);

            if (row < nr && !row_nan) {
                int32_t * h2   = hist_all + sub * BINS;
                int32_t * o_gt = cand_gt + c0;
                int32_t * o_eq = cand_eq + c0;
                memset(h2, 0, BINS * sizeof(int32_t));
                int32_t ng = 0, ne = 0;
                int64_t j = c0;
#if defined(__AVX512F__)
                const __m512i vb1  = _mm512_set1_epi32((int) b1);
                const __m512i v16  = _mm512_set1_epi32(16);
                __m512i vidx = _mm512_add_epi32(_mm512_set1_epi32((int32_t) c0),
                        _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15));
                for (; j + 16 <= c1; j += 16) {
                    const __m512i vo  = ggml_topk_f32_to_ord_512(_mm512_loadu_ps(src_data + j));
                    const __m512i vhi = _mm512_srli_epi32(vo, 21);
                    const __mmask16 m_gt = _mm512_cmpgt_epu32_mask(vhi, vb1);
                    const __mmask16 m_eq = _mm512_cmpeq_epi32_mask(vhi, vb1);
                    if (m_gt) {
                        _mm512_mask_compressstoreu_epi32(o_gt + ng, m_gt, vidx);
                        ng += __builtin_popcount((unsigned) m_gt);
                    }
                    if (m_eq) {
                        _mm512_mask_compressstoreu_epi32(o_eq + ne, m_eq, vidx);
                        uint32_t eq_m = (uint32_t) m_eq;
                        alignas(64) uint32_t obuf[16];
                        _mm512_store_si512((__m512i *) obuf, vo);
                        while (eq_m) {
                            const int lane = __builtin_ctz(eq_m);
                            h2[(obuf[lane] >> 10) & 0x7ffu]++;
                            eq_m &= eq_m - 1;
                        }
                        ne += __builtin_popcount((unsigned) m_eq);
                    }
                    vidx = _mm512_add_epi32(vidx, v16);
                }
#endif
                for (; j < c1; ++j) {
                    const uint32_t o  = ggml_topk_f32_to_ord(src_data[j]);
                    const uint32_t hi = o >> 21;
                    if (hi > b1)       o_gt[ng++] = (int32_t) j;
                    else if (hi == b1) { o_eq[ne++] = (int32_t) j; h2[(o >> 10) & 0x7ffu]++; }
                }
                cnt_gt[sub] = ng;
                cnt_eq[sub] = ne;
            }
            ggml_barrier(params->threadpool);

            if (row < nr && sub == 0) {
                int32_t * dst_data = (int32_t *) ((char *) dst->data + row * nb1);
                if (row_nan) {
                    ggml_topk_exact_row(src_data, ne00, k, (ggml_topk_pair *) cand_gt, dst_data);
                } else {
                    int64_t out_n = 0;
                    for (int64_t t = 0; t < tpr; ++t) {
                        const int64_t t0 = (ne00 * t) / tpr;
                        memcpy(dst_data + out_n, cand_gt + t0, (size_t) cnt_gt[t] * sizeof(int32_t));
                        out_n += cnt_gt[t];
                    }
                    if (out_n < k) {
                        const int64_t rem = k - out_n;
                        uint32_t b2 = 0;
                        int64_t acc2 = 0;
                        for (int64_t b = BINS - 1; b >= 0; --b) {
                            int64_t s = 0;
                            for (int64_t t = 0; t < tpr; ++t) s += hist_all[t * BINS + b];
                            if (acc2 + s >= rem) { b2 = (uint32_t) b; break; }
                            acc2 += s;
                        }
                        int32_t * res = cand_gt;
                        int64_t n_res = 0;
                        for (int64_t t = 0; t < tpr; ++t) {
                            const int64_t t0 = (ne00 * t) / tpr;
                            const int32_t * eq = cand_eq + t0;
                            const int32_t   en = cnt_eq[t];
                            for (int32_t i = 0; i < en; ++i) {
                                const int32_t idx = eq[i];
                                const uint32_t mid = (ggml_topk_f32_to_ord(src_data[idx]) >> 10) & 0x7ffu;
                                if (mid > b2)       dst_data[out_n++] = idx;
                                else if (mid == b2) res[n_res++] = idx;
                            }
                        }
                        if (out_n < k) {
                            const int64_t need = k - out_n;
                            if (n_res > need) {
                                std::nth_element(res, res + need, res + n_res,
                                    [src_data](int32_t a, int32_t b) {
                                        return src_data[a] != src_data[b] ? (src_data[a] > src_data[b]) : (a < b);
                                    });
                            }
                            memcpy(dst_data + out_n, res, (size_t) need * sizeof(int32_t));
                        }
                    }
                }
            }
            return;
        }
    }

    // [TAG_TOPK_EXACT_V2] GGML_CPU_TOPK_EXACT=1: exact row-split TOP_K with 32-step IEEE-754 threshold
    // search over sorted chunk tops, AVX-512 _mm512_mask_compressstoreu_epi32 candidate compaction, and
    // contiguous (value, index) heap replay. Bit-for-bit identical to std::partial_sort (set AND order).
    const int64_t row_i32 = (ne00 + 16) + (tpr + 1) * k + (tpr + 1) + 2 * k + 32;
    const size_t  need_bytes = (size_t) nr * (size_t) row_i32 * sizeof(int32_t);
    if (exact_mode == 1 && tpr >= 2 && ne00 >= 4096 && top_k > 0 && top_k < ne00 &&
        ne00 <= (int64_t) INT32_MAX && need_bytes <= params->wsize) {
        const int64_t row  = ith / tpr;
        const int64_t sub  = ith % tpr;
        const int64_t span = ne00 - k;
        int32_t * ra  = nullptr;
        float   * rb  = nullptr;
        int32_t * cnt = nullptr;
        ggml_topk_pair * heap_buf = nullptr;
        const float * src_data = nullptr;
        int64_t c0 = 0, c1 = 0;
        if (row < nr) {
            int32_t * row_base = (int32_t *) params->wdata + row * row_i32;
            ra       = row_base;
            rb       = (float *) (ra + ne00 + 16);
            cnt      = (int32_t *) (rb + (tpr + 1) * k);
            // align heap_buf to 8 bytes
            uintptr_t hp = ((uintptr_t) (cnt + tpr + 1) + 7u) & ~(uintptr_t) 7u;
            heap_buf = (ggml_topk_pair *) hp;
            src_data = (const float *)((const char *) src0->data + row*nb01);
            c0 = k + (span * sub) / tpr;
            c1 = k + (span * (sub + 1)) / tpr;
            float * fs = (float *) (ra + c0);
            const int64_t len = c1 - c0;
            std::copy(src_data + c0, src_data + c1, fs);
            const int64_t m = std::min<int64_t>(k, len);
            if (len > m) {
                std::nth_element(fs, fs + m, fs + len, std::greater<float>());
            }
            std::sort(fs, fs + m, std::greater<float>());
            float * slot = rb + sub * k;
            std::copy(fs, fs + m, slot);
            cnt[sub] = (int32_t) m;
            if (sub == 0) {
                float * s0 = rb + tpr * k;
                std::copy(src_data, src_data + k, s0);
                std::sort(s0, s0 + k, std::greater<float>());
            }
        }
        ggml_barrier(params->threadpool);
        if (row < nr) {
            // Exact k-th largest value L of [0, c0) via 32-step IEEE-754 threshold search across
            // the (sub + 1) descending sorted lists (O(32 * (sub+1) * log k) vs O(k * sub)).
            const int64_t nl = sub + 1;
            bool has_nan = false;
            float lo_f = INFINITY, hi_f = -INFINITY;
            for (int64_t l = 0; l < nl; ++l) {
                const int64_t sl  = l == 0 ? tpr : l - 1;
                const int64_t lim = sl == tpr ? k : cnt[sl];
                if (lim > 0) {
                    const float * arr = rb + sl * k;
                    if (std::isnan(arr[0]) || std::isnan(arr[lim - 1])) {
                        has_nan = true;
                        break;
                    }
                    if (arr[0] > hi_f)       hi_f = arr[0];
                    if (arr[lim - 1] < lo_f) lo_f = arr[lim - 1];
                }
            }
            float L = -INFINITY;
            if (!has_nan && lo_f <= hi_f) {
                uint32_t lo = ggml_topk_f32_to_ord(lo_f);
                uint32_t hi = ggml_topk_f32_to_ord(hi_f);
                while (lo < hi) {
                    const uint32_t mid_o = lo + ((hi - lo + 1u) >> 1);
                    const float mid = ggml_topk_ord_to_f32(mid_o);
                    int64_t cnt_ge = 0;
                    for (int64_t l = 0; l < nl; ++l) {
                        const int64_t sl  = l == 0 ? tpr : l - 1;
                        const int64_t lim = sl == tpr ? k : cnt[sl];
                        const float * arr = rb + sl * k;
                        int64_t a = 0, b = lim;
                        while (a < b) {
                            const int64_t mid_i = (a + b) >> 1;
                            if (arr[mid_i] >= mid) a = mid_i + 1;
                            else                   b = mid_i;
                        }
                        cnt_ge += a;
                    }
                    if (cnt_ge >= k) lo = mid_o;
                    else             hi = mid_o - 1u;
                }
                L = ggml_topk_ord_to_f32(lo);
            }
            ggml_barrier(params->threadpool); // all threads done reading cnt[] before overwriting
            int32_t * cand_out = ra + c0;
            int32_t n = 0;
            int64_t j = c0;
#if defined(__AVX512F__)
            {
                const __m512  vL  = _mm512_set1_ps(L);
                const __m512i v16 = _mm512_set1_epi32(16);
                __m512i vidx = _mm512_add_epi32(
                    _mm512_set1_epi32((int32_t) c0),
                    _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
                for (; j + 16 <= c1; j += 16) {
                    const __m512 vx = _mm512_loadu_ps(src_data + j);
                    const __mmask16 mask = _mm512_cmp_ps_mask(vx, vL, _CMP_GT_OQ);
                    if (mask) {
                        _mm512_mask_compressstoreu_epi32(cand_out + n, mask, vidx);
                        n += __builtin_popcount((unsigned) mask);
                    }
                    vidx = _mm512_add_epi32(vidx, v16);
                }
            }
#endif
            for (; j < c1; ++j) {
                if (src_data[j] > L) {
                    cand_out[n++] = (int32_t) j;
                }
            }
            cnt[sub] = n;
        } else {
            ggml_barrier(params->threadpool);
        }
        ggml_barrier(params->threadpool);
        if (row < nr && sub == 0) {
            // Replay exact libstdc++ heap select + sort on contiguous (value, index) pairs
            for (int64_t j = 0; j < k; ++j) {
                heap_buf[j] = { src_data[j], (int32_t) j };
            }
            if (k >= 2) {
                for (int64_t parent = (k - 2) / 2; ; --parent) {
                    ggml_topk_adjust_heap(heap_buf, parent, k, heap_buf[parent]);
                    if (parent == 0) {
                        break;
                    }
                }
            }
            float top = heap_buf[0].v;
            for (int64_t t = 0; t < tpr; ++t) {
                const int64_t t0 = k + (span * t) / tpr;
                const int32_t * cand = ra + t0;
                const int32_t cn = cnt[t];
                for (int32_t ci = 0; ci < cn; ++ci) {
                    const int32_t idx = cand[ci];
                    const float   val = src_data[idx];
                    if (val > top) {
                        ggml_topk_adjust_heap(heap_buf, 0, k, { val, idx });
                        top = heap_buf[0].v;
                    }
                }
            }
            for (int64_t last = k; last > 1; ) {
                --last;
                const ggml_topk_pair value = heap_buf[last];
                heap_buf[last] = heap_buf[0];
                ggml_topk_adjust_heap(heap_buf, 0, last, value);
            }
            int32_t * dst_data = (int32_t *)((char *) dst->data + row*nb1);
            for (int64_t t = 0; t < k; ++t) {
                dst_data[t] = heap_buf[t].i;
            }
            if (top_k > 1) {
                std::swap(dst_data[0], dst_data[1]);
            }
        }
        return;
    }

    if (ggml_cpu_topk_select_enabled()) {
        ggml_compute_forward_top_k_f32_select(params, dst);
        return;
    }
    int32_t * tmp = (int32_t *) params->wdata + (ne00 + CACHE_LINE_SIZE_F32) * ith;

    for (int64_t i = ith; i < nr; i += nth) {
        const float * src_data = (float *)((char *) src0->data + i*nb01);

        for (int64_t j = 0; j < ne00; j++) {
            tmp[j] = j;
        }

        std::partial_sort(tmp, tmp + top_k, tmp + ne00, cmp_top_k{src_data});

        int32_t * dst_data = (int32_t *)((char *) dst->data + i*nb1);

        std::copy(tmp, tmp + top_k, dst_data);

        // emphasize that the order is not important
        if (top_k > 1) {
            std::swap(dst_data[0], dst_data[1]);
        }
    }
}

void ggml_compute_forward_top_k(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_top_k_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// Masked KV skip: with a unified KV cache the mask of a query row is -INF over long runs of cells that belong to other
// sequences. Test a run of mask values for -INF with wide integer compares instead of one fp16->fp32 conversion and
// compare per cell. Skipping these cells is exact: the per-cell paths skip -INF cells already.
static constexpr int64_t GGML_FA_MASK_RUN = 64;

static inline bool ggml_fa_mask_run_is_neginf(const ggml_fp16_t * mp, const int64_t n) {
    static_assert(sizeof(ggml_fp16_t) == 2, "unexpected ggml_fp16_t size");
    constexpr uint64_t neginf4 = 0xFC00FC00FC00FC00ull; // 4x fp16 -INF
    int64_t i = 0;
    uint64_t diff = 0;
    for (; i + 4 <= n; i += 4) {
        uint64_t w;
        memcpy(&w, mp + i, sizeof(w));
        diff |= w ^ neginf4;
    }
    for (; i < n; ++i) {
        uint16_t h;
        memcpy(&h, mp + i, sizeof(h));
        diff |= h ^ 0xFC00u;
    }
    return diff == 0;
}

#if defined(__AVX512F__)
// workspace-ec Option A: register-resident FP32 VKQ accumulator for F16 V, DV <= 256 (NR = DV/16 zmm registers); DV = 512 as two
// halves of 16 registers (fa_vacc_f16_block_x2).
// acc = acc*ms + sum_j w[j] * v_j over one block of cells; the accumulator is loaded and stored once per block,
// and the loop body has no calls, so it stays in registers for the whole block.
template <int NR>
static void fa_vacc_f16_block(float * GGML_RESTRICT acc, const float ms, const char * const * vrows, const float * w, const int n) {
    __m512 r[NR];
    const __m512 vms = _mm512_set1_ps(ms);
    for (int i = 0; i < NR; ++i) {
        r[i] = _mm512_mul_ps(_mm512_loadu_ps(acc + 16*i), vms);
    }
    for (int j = 0; j < n; ++j) {
        const ggml_fp16_t * vp = (const ggml_fp16_t *) vrows[j];
        const __m512 wj = _mm512_set1_ps(w[j]);
        for (int i = 0; i < NR; ++i) {
            r[i] = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vp + 16*i))), wj, r[i]);
        }
    }
    for (int i = 0; i < NR; ++i) {
        _mm512_storeu_ps(acc + 16*i, r[i]);
    }
}

typedef void (*fa_vacc_f16_block_t)(float *, float, const char * const *, const float *, int);

// Largest block of cells fa_vacc_f16_block* is called with (accumulate_reg's BLK).
static constexpr int GGML_FA_REG_BLK = 64;

// DV = 2*16*NR (D512): 2*NR zmm accumulators would fill all 32 zmm registers and spill, so the row is accumulated as two
// independent halves of NR registers each. Every output lane has its own accumulator, so the two halves together are
// exactly what a 2*NR-wide block would compute (same weights, same order of V rows per lane); only the w[] loop runs twice.
template <int NR>
static void fa_vacc_f16_block_x2(float * GGML_RESTRICT acc, const float ms, const char * const * vrows, const float * w, const int n) {
    const char * vhi[GGML_FA_REG_BLK];
    for (int j = 0; j < n; ++j) {
        vhi[j] = vrows[j] + NR*16*sizeof(ggml_fp16_t);
    }
    fa_vacc_f16_block<NR>(acc,         ms, vrows, w, n);
    fa_vacc_f16_block<NR>(acc + NR*16, ms, vhi,   w, n);
}

static fa_vacc_f16_block_t fa_vacc_f16_select(const int64_t DV) {
    if (DV % 16 != 0) {
        return nullptr;
    }
    switch (DV / 16) {
        case  1: return fa_vacc_f16_block< 1>;
        case  2: return fa_vacc_f16_block< 2>;
        case  3: return fa_vacc_f16_block< 3>;
        case  4: return fa_vacc_f16_block< 4>;
        case  5: return fa_vacc_f16_block< 5>;
        case  6: return fa_vacc_f16_block< 6>;
        case  7: return fa_vacc_f16_block< 7>;
        case  8: return fa_vacc_f16_block< 8>;
        case  9: return fa_vacc_f16_block< 9>;
        case 10: return fa_vacc_f16_block<10>;
        case 11: return fa_vacc_f16_block<11>;
        case 12: return fa_vacc_f16_block<12>;
        case 13: return fa_vacc_f16_block<13>;
        case 14: return fa_vacc_f16_block<14>;
        case 15: return fa_vacc_f16_block<15>;
        case 16: return fa_vacc_f16_block<16>;
        case 32: return fa_vacc_f16_block_x2<16>; // DV = 512
        default: return nullptr;
    }
}
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__)
// OPT-123: fused Q8_0 dequant + scaled FMA into an FP32 accumulator (no V32 round-trip). n % QK8_0 == 0.
static inline void ggml_fa_vec_mad_f32_q8_0_avx512(const int64_t n, float * GGML_RESTRICT y, const block_q8_0 * GGML_RESTRICT x, const float v) {
    // (q*d) then fma(., v, y): same rounding as dequantize_row_q8_0 + ggml_vec_mad_f32 -> bit-identical.
    const int64_t nb = n / QK8_0;
    const __m512  sc = _mm512_set1_ps(v);
    for (int64_t ib = 0; ib < nb; ++ib) {
        const __m512 sd = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(x[ib].d));
        const __m512 q0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *) (x[ib].qs +  0)))), sd);
        const __m512 q1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *) (x[ib].qs + 16)))), sd);
        float * yb = y + ib*QK8_0;
        _mm512_storeu_ps(yb,      _mm512_fmadd_ps(q0, sc, _mm512_loadu_ps(yb)));
        _mm512_storeu_ps(yb + 16, _mm512_fmadd_ps(q1, sc, _mm512_loadu_ps(yb + 16)));
    }
}
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__)
// OPT-137: fused Q4_0 dequant + scaled FMA into an FP32 accumulator (no V32 round-trip). n % QK4_0 == 0.
static inline void ggml_fa_vec_mad_f32_q4_0_avx512(const int64_t n, float * GGML_RESTRICT y, const block_q4_0 * GGML_RESTRICT x, const float v) {
    // ((q-8)*d) then fma(., v, y): same rounding as dequantize_row_q4_0 + ggml_vec_mad_f32 -> bit-identical.
    const int64_t nb = n / QK4_0;
    const __m512  sc = _mm512_set1_ps(v);
    const __m512i m4 = _mm512_set1_epi32(0xF);
    const __m512i o8 = _mm512_set1_epi32(8);
    for (int64_t ib = 0; ib < nb; ++ib) {
        const __m512  sd = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(x[ib].d));
        const __m512i b  = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) x[ib].qs));
        const __m512  q0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(b, m4), o8)), sd);
        const __m512  q1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(b, 4), o8)), sd);
        float * yb = y + ib*QK4_0;
        _mm512_storeu_ps(yb,      _mm512_fmadd_ps(q0, sc, _mm512_loadu_ps(yb)));
        _mm512_storeu_ps(yb + 16, _mm512_fmadd_ps(q1, sc, _mm512_loadu_ps(yb + 16)));
    }
}
// OPT-140: fused Q4_1/Q5_0/Q5_1 dequant + scaled FMA into an FP32 accumulator (no V32 round-trip). n % 32 == 0.
// q*d and +m use explicit-rounding intrinsics so the compiler cannot contract them into an FMA: same
// rounding as dequantize_row_* (ggml-base, no FMA) followed by fma(., v, y) in ggml_vec_mad_f32 -> bit-identical.
#define FA_RN (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)
static inline void ggml_fa_vacc_store2(float * GGML_RESTRICT yb, __m512 a, __m512 b, __m512 sc) {
    _mm512_storeu_ps(yb,      _mm512_fmadd_ps(a, sc, _mm512_loadu_ps(yb)));
    _mm512_storeu_ps(yb + 16, _mm512_fmadd_ps(b, sc, _mm512_loadu_ps(yb + 16)));
}
static inline void ggml_fa_nibbles(const uint8_t * qs, __m512i & lo, __m512i & hi) {
    const __m512i q = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) qs));
    lo = _mm512_and_si512(q, _mm512_set1_epi32(0x0F));
    hi = _mm512_srli_epi32(q, 4);
}
static inline void ggml_fa_vec_mad_f32_q4_1_avx512(const int64_t n, float * GGML_RESTRICT y, const block_q4_1 * GGML_RESTRICT x, const float v) {
    const __m512 sc = _mm512_set1_ps(v);
    for (int64_t ib = 0; ib < n / QK4_1; ++ib) {
        const __m512 sd = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(x[ib].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d));
        const __m512 sm = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(x[ib].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.m));
        __m512i lo, hi; ggml_fa_nibbles(x[ib].qs, lo, hi);
        const __m512 a = _mm512_add_round_ps(_mm512_mul_round_ps(_mm512_cvtepi32_ps(lo), sd, FA_RN), sm, FA_RN);
        const __m512 b = _mm512_add_round_ps(_mm512_mul_round_ps(_mm512_cvtepi32_ps(hi), sd, FA_RN), sm, FA_RN);
        ggml_fa_vacc_store2(y + ib*QK4_1, a, b, sc);
    }
}
static inline void ggml_fa_vec_mad_f32_q5_0_avx512(const int64_t n, float * GGML_RESTRICT y, const block_q5_0 * GGML_RESTRICT x, const float v) {
    const __m512  sc  = _mm512_set1_ps(v);
    const __m512i b16 = _mm512_set1_epi32(16);
    for (int64_t ib = 0; ib < n / QK5_0; ++ib) {
        const __m512 sd = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(x[ib].d));
        uint32_t qh; memcpy(&qh, x[ib].qh, sizeof(qh));
        __m512i lo, hi; ggml_fa_nibbles(x[ib].qs, lo, hi);
        // element k takes high bit k of qh: (q | 16*bit) - 16 == bit ? q : q - 16
        lo = _mm512_mask_sub_epi32(lo, (__mmask16) ~(qh & 0xFFFF), lo, b16);
        hi = _mm512_mask_sub_epi32(hi, (__mmask16) ~(qh >> 16),    hi, b16);
        ggml_fa_vacc_store2(y + ib*QK5_0, _mm512_mul_round_ps(_mm512_cvtepi32_ps(lo), sd, FA_RN),
                                           _mm512_mul_round_ps(_mm512_cvtepi32_ps(hi), sd, FA_RN), sc);
    }
}
static inline void ggml_fa_vec_mad_f32_q5_1_avx512(const int64_t n, float * GGML_RESTRICT y, const block_q5_1 * GGML_RESTRICT x, const float v) {
    const __m512  sc  = _mm512_set1_ps(v);
    const __m512i b16 = _mm512_set1_epi32(16);
    for (int64_t ib = 0; ib < n / QK5_1; ++ib) {
        const __m512 sd = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(x[ib].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d));
        const __m512 sm = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(x[ib].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.m));
        uint32_t qh; memcpy(&qh, x[ib].qh, sizeof(qh));
        __m512i lo, hi; ggml_fa_nibbles(x[ib].qs, lo, hi);
        lo = _mm512_mask_or_epi32(lo, (__mmask16) (qh & 0xFFFF), lo, b16);
        hi = _mm512_mask_or_epi32(hi, (__mmask16) (qh >> 16),    hi, b16);
        const __m512 a = _mm512_add_round_ps(_mm512_mul_round_ps(_mm512_cvtepi32_ps(lo), sd, FA_RN), sm, FA_RN);
        const __m512 b = _mm512_add_round_ps(_mm512_mul_round_ps(_mm512_cvtepi32_ps(hi), sd, FA_RN), sm, FA_RN);
        ggml_fa_vacc_store2(y + ib*QK5_1, a, b, sc);
    }
}
#undef FA_RN
#endif

// OPT-184: GGML_CPU_FA_K_4ROW_AVX512=1 (default OFF, never under use_ref) -- non-IQK FA K-dot over 4 KV rows per
// call instead of one indirect kq_vec_dot per row: Q is loaded once per block for 4 rows, two rows share a zmm
// (row r in the low 256 bits, row r+1 in the high 256 bits) and the next K rows are prefetched. Every lane runs the
// same int8 dot / FP32 FMA sequence as the per-row x86 kernel it replaces (ggml_vec_dot_q8_0_q8_0 VNNI path,
// ggml_vec_dot_q4_0_q8_0 nb < 16 path, ggml_vec_dot_f16 non-FP16 path), and the per-row horizontal sums use the same
// op order, so every score is bit-identical to kq_vec_dot.
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512DQ__) && defined(__AVX512VNNI__) && defined(__F16C__)
#define GGML_OPT184_K4ROW 1
enum { OPT184_K_NONE = 0, OPT184_K_Q8_0 = 1, OPT184_K_Q4_0 = 2, OPT184_K_F16 = 3 };
static constexpr int     OPT184_ROWS  = 4;
static constexpr int64_t OPT184_TILE  = 16; // KV rows scored per fill (multiple of OPT184_ROWS)
static constexpr int64_t OPT184_PF    = 16; // prefetch distance in KV rows

// identical op order to hsum_float_8 in arch/x86/quants.c
static inline float opt184_hsum8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

static inline void opt184_hsum_pair(const __m512 acc, float * s) {
    s[0] = opt184_hsum8(_mm512_castps512_ps256(acc));
    s[1] = opt184_hsum8(_mm512_extractf32x8_ps(acc, 1));
}

// signed int8 x int8 dot of 4-byte groups (exact), as in the per-row kernels
static inline __m512 opt184_i8dot(const __m512i qx, const __m512i qy) {
    const __m512i   zero = _mm512_setzero_si512();
    const __m512i   ax   = _mm512_abs_epi8(qx);
    const __mmask64 neg  = _mm512_cmp_epi8_mask(qx, zero, _MM_CMPINT_LT);
    const __m512i   sy   = _mm512_mask_sub_epi8(qy, neg, zero, qy);
    return _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, ax, sy));
}

static inline __m512 opt184_dpair(const float da, const float db) {
    return _mm512_insertf32x8(_mm512_set1_ps(da), _mm256_set1_ps(db), 1);
}

static void opt184_kq4_q8_0(const int nb, float * GGML_RESTRICT s, const char * GGML_RESTRICT k, const size_t ks,
        const block_q8_0 * GGML_RESTRICT y) {
    const block_q8_0 * x0 = (const block_q8_0 *) (k);
    const block_q8_0 * x1 = (const block_q8_0 *) (k + ks);
    const block_q8_0 * x2 = (const block_q8_0 *) (k + 2*ks);
    const block_q8_0 * x3 = (const block_q8_0 *) (k + 3*ks);
    __m512 a01 = _mm512_setzero_ps();
    __m512 a23 = _mm512_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const __m512i qy = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *) y[ib].qs));
        const float   dy = GGML_CPU_FP16_TO_FP32(y[ib].d);
        const __m512i q01 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) x0[ib].qs)),
                                               _mm256_loadu_si256((const __m256i *) x1[ib].qs), 1);
        const __m512i q23 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) x2[ib].qs)),
                                               _mm256_loadu_si256((const __m256i *) x3[ib].qs), 1);
        a01 = _mm512_fmadd_ps(opt184_dpair(GGML_CPU_FP16_TO_FP32(x0[ib].d) * dy, GGML_CPU_FP16_TO_FP32(x1[ib].d) * dy),
                              opt184_i8dot(q01, qy), a01);
        a23 = _mm512_fmadd_ps(opt184_dpair(GGML_CPU_FP16_TO_FP32(x2[ib].d) * dy, GGML_CPU_FP16_TO_FP32(x3[ib].d) * dy),
                              opt184_i8dot(q23, qy), a23);
    }
    opt184_hsum_pair(a01, s);
    opt184_hsum_pair(a23, s + 2);
}

// two Q4_0 rows -> [lo nibbles a | hi nibbles a | lo nibbles b | hi nibbles b] - 8, the bytes_from_nibbles_32 layout
static inline __m512i opt184_q4_pair(const uint8_t * a, const uint8_t * b) {
    const __m128i la = _mm_loadu_si128((const __m128i *) a);
    const __m128i lb = _mm_loadu_si128((const __m128i *) b);
    __m512i t = _mm512_castsi128_si512(la);
    t = _mm512_inserti32x4(t, la, 1);
    t = _mm512_inserti32x4(t, lb, 2);
    t = _mm512_inserti32x4(t, lb, 3);
    t = _mm512_mask_srli_epi16(t, (__mmask32) 0xFF00FF00u, t, 4);
    return _mm512_sub_epi8(_mm512_and_si512(t, _mm512_set1_epi8(0xF)), _mm512_set1_epi8(8));
}

static void opt184_kq4_q4_0(const int nb, float * GGML_RESTRICT s, const char * GGML_RESTRICT k, const size_t ks,
        const block_q8_0 * GGML_RESTRICT y) {
    const block_q4_0 * x0 = (const block_q4_0 *) (k);
    const block_q4_0 * x1 = (const block_q4_0 *) (k + ks);
    const block_q4_0 * x2 = (const block_q4_0 *) (k + 2*ks);
    const block_q4_0 * x3 = (const block_q4_0 *) (k + 3*ks);
    __m512 a01 = _mm512_setzero_ps();
    __m512 a23 = _mm512_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const __m512i qy = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *) y[ib].qs));
        const float   dy = GGML_CPU_FP16_TO_FP32(y[ib].d);
        a01 = _mm512_fmadd_ps(opt184_dpair(GGML_CPU_FP16_TO_FP32(x0[ib].d) * dy, GGML_CPU_FP16_TO_FP32(x1[ib].d) * dy),
                              opt184_i8dot(opt184_q4_pair(x0[ib].qs, x1[ib].qs), qy), a01);
        a23 = _mm512_fmadd_ps(opt184_dpair(GGML_CPU_FP16_TO_FP32(x2[ib].d) * dy, GGML_CPU_FP16_TO_FP32(x3[ib].d) * dy),
                              opt184_i8dot(opt184_q4_pair(x2[ib].qs, x3[ib].qs), qy), a23);
    }
    opt184_hsum_pair(a01, s);
    opt184_hsum_pair(a23, s + 2);
}

#if !defined(__AVX512FP16__)
// ggml_vec_dot_f16 (GGML_F32Cx16 path, n % 64 == 0): 4 accumulators per row, REDUCE x0+=x2, x1+=x3, x0+=x1
static void opt184_kq4_f16(const int n, float * GGML_RESTRICT s, const char * GGML_RESTRICT k, const size_t ks,
        const ggml_fp16_t * GGML_RESTRICT y) {
    __m512 acc[OPT184_ROWS][4];
    for (int r = 0; r < OPT184_ROWS; ++r) {
        for (int j = 0; j < 4; ++j) {
            acc[r][j] = _mm512_setzero_ps();
        }
    }
    for (int i = 0; i < n; i += 64) {
        for (int j = 0; j < 4; ++j) {
            const __m512 ay = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (y + i + 16*j)));
            for (int r = 0; r < OPT184_ROWS; ++r) {
                const ggml_fp16_t * x = (const ggml_fp16_t *) (k + r*ks);
                const __m512 ax = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (x + i + 16*j)));
                acc[r][j] = _mm512_fmadd_ps(ax, ay, acc[r][j]);
            }
        }
    }
    for (int r = 0; r < OPT184_ROWS; ++r) {
        __m512 x0 = _mm512_add_ps(acc[r][0], acc[r][2]);
        const __m512 x1 = _mm512_add_ps(acc[r][1], acc[r][3]);
        x0 = _mm512_add_ps(x0, x1);
        const ggml_float sumf = (ggml_float) _mm512_reduce_add_ps(x0);
        s[r] = sumf;
    }
}
#endif

// K-row kind usable by the 4-row kernels for this op, OPT184_K_NONE otherwise
static inline int opt184_k_kind(const ggml_tensor * k, const int64_t DK) {
    if (k->type == GGML_TYPE_Q8_0 && DK % QK8_0 == 0) {
        return OPT184_K_Q8_0;
    }
    if (k->type == GGML_TYPE_Q4_0 && DK % QK4_0 == 0 && DK/QK4_0 < 16) { // nb >= 16 may take the q50 zmm path
        return OPT184_K_Q4_0;
    }
#if !defined(__AVX512FP16__)
    if (k->type == GGML_TYPE_F16 && DK % 64 == 0) {
        return OPT184_K_F16;
    }
#endif
    return OPT184_K_NONE;
}

// fill sc[] with the scores of KV rows [ic, ic + n), n = OPT184_TILE / OPT184_ROWS / 1 depending on the rows left
// before ic_end, and set [lo, hi)
static void __attribute__((noinline)) opt184_fill(const int kind, const int64_t ic, const int64_t ic_end,
        const char * kbase, const size_t nbk1, const void * Q_q, const int64_t DK, ggml_vec_dot_t kq_vec_dot,
        const size_t row_bytes, float * sc, int64_t & lo, int64_t & hi) {
    const char * k0 = kbase + ic*nbk1;
    lo = ic;
    if (ic + OPT184_ROWS > ic_end) {
        kq_vec_dot((int) DK, sc, 0, k0, 0, Q_q, 0, 1);
        hi = ic + 1;
        return;
    }
    const int64_t n = ic + OPT184_TILE <= ic_end ? OPT184_TILE : OPT184_ROWS;
    for (int64_t r = ic + OPT184_PF; r < std::min(ic + OPT184_PF + n, ic_end); ++r) {
        const char * p = kbase + r*nbk1;
        for (size_t o = 0; o < row_bytes; o += 64) {
            _mm_prefetch(p + o, _MM_HINT_T0);
        }
    }
    for (int64_t j = 0; j < n; j += OPT184_ROWS) {
        const char * kj = k0 + j*nbk1;
        switch (kind) {
            case OPT184_K_Q8_0: opt184_kq4_q8_0((int) (DK/QK8_0), sc + j, kj, nbk1, (const block_q8_0 *) Q_q); break;
            case OPT184_K_Q4_0: opt184_kq4_q4_0((int) (DK/QK4_0), sc + j, kj, nbk1, (const block_q8_0 *) Q_q); break;
#if !defined(__AVX512FP16__)
            case OPT184_K_F16:  opt184_kq4_f16((int) DK, sc + j, kj, nbk1, (const ggml_fp16_t *) Q_q); break;
#endif
            default: GGML_ABORT("opt184: bad kind");
        }
    }
    hi = ic + n;
}

// s = score of KV row ic_ (served from the 4-row tile, refilled on a miss)
#define OPT184_KQ(s_, ic_, k_data_)                                                                           \
    do {                                                                                                      \
        if (k4_kind != OPT184_K_NONE) {                                                                       \
            if ((ic_) >= k4_hi || (ic_) < k4_lo) {                                                            \
                opt184_fill(k4_kind, (ic_), ic_end, k4_base, nbk1, Q_q, DK, kq_vec_dot, k4_row_bytes, k4_s,   \
                            k4_lo, k4_hi);                                                                    \
            }                                                                                                 \
            (s_) = k4_s[(ic_) - k4_lo];                                                                       \
        } else {                                                                                              \
            kq_vec_dot(DK, &(s_), 0, (k_data_), 0, Q_q, 0, 1);                                                \
        }                                                                                                     \
    } while (0)
#else
#define OPT184_KQ(s_, ic_, k_data_) kq_vec_dot(DK, &(s_), 0, (k_data_), 0, Q_q, 0, 1)
#endif

static void ggml_compute_forward_flash_attn_ext_f16_one_chunk(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        int ir0, int ir1,
        int64_t ic_start, int64_t ic_end,
        float * partials, int64_t partial_stride) {

    const bool write_partials = (partials != nullptr);
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    GGML_TENSOR_LOCALS(int64_t, neq, q,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q,   nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k,   nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbv, v,   nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst, nb)

    const int64_t DK = nek0;
    const int64_t DV = nev0;
    const int64_t N  = neq1;

    GGML_ASSERT(ne0 == DV);
    GGML_ASSERT(ne2 == N);

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbv0 == ggml_type_size(v->type));

    GGML_ASSERT(neq0 == DK);
    GGML_ASSERT(nek0 == DK);
    GGML_ASSERT(nev0 == DV);

    GGML_ASSERT(neq1 == N);

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    // broadcast factors
    const int64_t rk2 = neq2/nek2;
    const int64_t rk3 = neq3/nek3;

    const int64_t rv2 = neq2/nev2;
    const int64_t rv3 = neq3/nev3;

    // parallelize by q rows using ggml_vec_dot_f32

    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;

    memcpy(&scale,         (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (float *) dst->op_params + 2, sizeof(float));

    if (logit_softcap != 0) {
        scale /= logit_softcap;
    }

    const uint32_t n_head      = neq2;
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    ggml_type         const k_vec_dot_type = ggml_get_type_traits_cpu(k->type)->vec_dot_type;
    ggml_from_float_t const q_to_vec_dot   = ggml_get_type_traits_cpu(k_vec_dot_type)->from_float;
    ggml_vec_dot_t    const kq_vec_dot     = ggml_get_type_traits_cpu(k->type)->vec_dot;
    ggml_to_float_t   const v_to_float     = ggml_get_type_traits(v->type)->to_float;

    GGML_ASSERT((                            q_to_vec_dot) && "fattn: unsupported K-type");
    GGML_ASSERT((v->type == GGML_TYPE_F32 || v_to_float  ) && "fattn: unsupported V-type");

    // workspace-ec (2026-10-04): VKQ accumulator precision for F16 V.
    // The legacy path accumulates the un-normalised VKQ = sum_i exp(s_i - M) v_i in FP16 (VKQ16 +
    // ggml_vec_mad_f16). For diffuse attention that is ~ the per-channel sum of V over the visible cells, so
    // 2048 cells x a same-sign channel of 32 exceeds FP16_MAX (65504) -> inf -> NaN in the output.
    //   default           : legacy FP16 accumulation (bit-identical output whenever nothing overflows) plus an
    //                       end-of-row non-finite check of the accumulator; only a row (or split-KV chunk) that
    //                       overflowed is recomputed with FP32 accumulation. Overflow is sticky (inf*ms stays
    //                       inf, or NaN when ms == 0), so the end-of-row check sees every overflow in the row.
    //   GGML_FA_VKQ_F32=1 : FP32 accumulation for every row (fused cvtph+FMA; more accurate, costs 3-14% decode
    //                       on FA-bound shapes).
    //   GGML_FA_VKQ_F16=1 : legacy FP16 accumulation without the check (bit-exact replay of the old binary,
    //                       NaN included). Takes precedence over GGML_FA_VKQ_F32.
    //   GGML_FA_VKQ_REG=1 : (x86 AVX512, DV <= 256 or DV == 512, DV % 16 == 0) FP32 accumulator held in zmm registers over
    //                       blocks of 64 cells (scores first, one rescale per block); falls back to the default
    //                       where unavailable. Precedence: F16 > F32 > REG > default.
    //   GGML_FA_VKQ_REG=auto: shape-gated option A: REG when DV >= 256 (any rows) or when the op has a single
    //                       query row (neq1 == 1, any DV); the default hybrid otherwise. Bench (Qwen3.5-0.8B
    //                       D=256 / Qwen3-1.7B D=128, f16 KV, 16k): REG wins tg at both D and pp5 at D=256, loses
    //                       pp5 at D=128 -- the gate keeps the wins and drops the loss.
    //   The CPU reference backend (use_ref, test-backend-ops) never takes REG, so a REG run is checked against the
    //   default hybrid instead of against itself.
    enum { FA_VKQ_HYBRID = 0, FA_VKQ_F16 = 1, FA_VKQ_F32 = 2, FA_VKQ_REG = 3, FA_VKQ_REG_AUTO = 4 };
    static const int fa_vkq_mode = [](){
        auto on = [](const char * n) { const char * e = getenv(n); return e != nullptr && atoi(e) != 0; };
        if (on("GGML_FA_VKQ_F16")) return (int) FA_VKQ_F16;
        if (on("GGML_FA_VKQ_F32")) return (int) FA_VKQ_F32;
        const char * r = getenv("GGML_FA_VKQ_REG");
        if (r != nullptr && strcmp(r, "auto") == 0) return (int) FA_VKQ_REG_AUTO;
        if (on("GGML_FA_VKQ_REG")) return (int) FA_VKQ_REG;
        return (int) FA_VKQ_HYBRID;
    }();
#if defined(__AVX512F__)
    const bool want_reg = !params->use_ref &&
        (fa_vkq_mode == FA_VKQ_REG || (fa_vkq_mode == FA_VKQ_REG_AUTO && (DV >= 256 || neq1 == 1)));
    const fa_vacc_f16_block_t vacc_reg = (v->type == GGML_TYPE_F16 && want_reg) ? fa_vacc_f16_select(DV) : nullptr;
#else
    const void * vacc_reg = nullptr;
#endif
    const bool vkq_reg       = vacc_reg != nullptr;
    // The CPU reference backend (use_ref, test-backend-ops oracle) always accumulates in FP32 whatever the knobs
    // say: an FP16-accumulating oracle disagrees with any FP32-accurate path beyond ~24k cells (V11-086).
    const bool vkq_f16_first = v->type == GGML_TYPE_F16 && fa_vkq_mode != FA_VKQ_F32 && !params->use_ref;
    const bool vkq_check     = v->type == GGML_TYPE_F16 && fa_vkq_mode != FA_VKQ_F16 && fa_vkq_mode != FA_VKQ_F32 && !params->use_ref;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    static std::atomic<int> v_q80_cached{-1};
    const bool v_q80_fused = v->type == GGML_TYPE_Q8_0 && DV % QK8_0 == 0 && !params->use_ref &&
        ggml_opt_enabled(v_q80_cached, "GGML_CPU_FA_V_Q80_FUSED_AVX512");
    static std::atomic<int> v_q40_cached{-1};
    const bool v_q40_fused = v->type == GGML_TYPE_Q4_0 && DV % QK4_0 == 0 && !params->use_ref &&
        ggml_opt_enabled(v_q40_cached, "GGML_CPU_FA_V_Q40_FUSED_AVX512");
    static std::atomic<int> v_q4x_cached{-1};
    const bool v_q4x_fused = (v->type == GGML_TYPE_Q4_1 || v->type == GGML_TYPE_Q5_0 || v->type == GGML_TYPE_Q5_1) &&
        DV % 32 == 0 && !params->use_ref && ggml_opt_enabled(v_q4x_cached, "GGML_CPU_FA_V_Q41_Q50_FUSED_AVX512");
#endif
#if defined(GGML_OPT184_K4ROW)
    static std::atomic<int> k4_cached{-1};
    const int k4_kind = params->use_ref ? (int) OPT184_K_NONE :
        (opt184_k_kind(k, DK) != OPT184_K_NONE && ggml_opt_enabled(k4_cached, "GGML_CPU_FA_K_4ROW_AVX512")) ?
        opt184_k_kind(k, DK) : (int) OPT184_K_NONE;
    const size_t k4_row_bytes = ggml_row_size(k->type, DK);
#endif

    int ith = params->ith;

    for (int ir = ir0; ir < ir1; ++ir) {
        // q indices
        const int iq3 = ir/(neq2*neq1);
        const int64_t row = ir - iq3*neq2*neq1;
        // Schedule neighboring heads together without changing each row's KV traversal.
        const bool query_major = !params->use_ref && !write_partials;
        const int iq2 = query_major ? row % neq2 : row / neq1;
        const int iq1 = query_major ? row / neq2 : row % neq1;

        const uint32_t h = iq2; // head index
        const float slope = (max_bias > 0.0f) ? h < n_head_log2 ? powf(m0, h + 1) : powf(m1, 2*(h - n_head_log2) + 1) : 1.0f;

        float S = 0.0f;      // sum
        float M = -INFINITY; // maximum KQ value

        float       * VKQ32 = (float       *) params->wdata + ith*(1*DK + 2*DV + CACHE_LINE_SIZE_F32); // FP32 VKQ accumulator
        float       * V32   =                 (VKQ32 + 1*DV); // (temporary) FP32 V buffer
        ggml_fp16_t * VKQ16 = (ggml_fp16_t *) (VKQ32 + 1*DV); // (temporary) FP16 VKQ accumulator
        ggml_fp16_t * Q_q   = (ggml_fp16_t *) (VKQ32 + 2*DV); // (temporary) buffer for Q converted to quantized/FP16

        const ggml_fp16_t * mp = mask ? (ggml_fp16_t *)((char *) mask->data + iq1*mask->nb[1] + (iq2%mask->ne[2])*mask->nb[2] + (iq3%mask->ne[3])*mask->nb[3]) : NULL;

        // k indices
        const int ik3 = iq3 / rk3;
        const int ik2 = iq2 / rk2;

        // v indices
        const int iv3 = iq3 / rv3;
        const int iv2 = iq2 / rv2;

        const float * pq = (const float *) ((char *) q->data + (iq1*nbq1 + iq2*nbq2 + iq3*nbq3));
        q_to_vec_dot(pq, Q_q, DK);

#if defined(GGML_OPT184_K4ROW)
        // OPT-184 4-row score tile, rows [k4_lo, k4_hi) (empty at the start of every row)
        const char * k4_base = (const char *) k->data + (ik2*nbk2 + ik3*nbk3);
        float   k4_s[OPT184_TILE];
        int64_t k4_lo = 0;
        int64_t k4_hi = 0;
#endif

        // online softmax / attention over [ic_start, ic_end), FP16 or FP32 VKQ accumulator; result in VKQ32
        // ref: https://arxiv.org/pdf/2112.05682.pdf
        auto accumulate = [&](const bool use_f16) __attribute__((noinline)) {
            S = 0.0f;
            M = -INFINITY;

            if (use_f16) {
                memset(VKQ16, 0, DV*sizeof(ggml_fp16_t));
            } else {
                memset(VKQ32, 0, DV*sizeof(float));
            }

            for (int64_t ic = ic_start; ic < ic_end; ++ic) {
                // skip whole aligned runs of -INF mask values (e.g. cells of other sequences in a unified KV cache)
                if (mp && ic % GGML_FA_MASK_RUN == 0 && ic + GGML_FA_MASK_RUN <= ic_end && ggml_fa_mask_run_is_neginf(mp + ic, GGML_FA_MASK_RUN)) {
                    ic += GGML_FA_MASK_RUN - 1;
                    continue;
                }

                const float mv = mp ? slope*GGML_CPU_FP16_TO_FP32(mp[ic]) : 0.0f;
                if (mv == -INFINITY) {
                    continue;
                }

                float s; // KQ value

                const char * k_data = (const char *) k->data + ( ic*nbk1 + ik2*nbk2 + ik3*nbk3);
                OPT184_KQ(s, ic, k_data);

                s = s*scale; // scale KQ value

                if (logit_softcap != 0.0f) {
                    s = logit_softcap*tanhf(s);
                }

                s += mv; // apply mask

                const float Mold = M;

                float ms = 1.0f; // upon new higher max val, scale VKQ and KQ sum with this value
                float vs = 1.0f; // post-softmax KQ value, expf(s - M)

                const char * v_data = ((const char *) v->data + (ic*nbv1 + iv2*nbv2 + iv3*nbv3));

                if (use_f16) {
                    if (s > M) {
                        // s is new maximum, ms < 1.0f, vs == expf(s - s) == 1.0f
                        M = s;
                        ms = expf(Mold - M);

                        // V = V*expf(Mold - M)
                        ggml_vec_scale_f16(DV, VKQ16, ms);
                    } else {
                        // no new maximum, ms == 1.0f, vs != 1.0f
                        vs = expf(s - M);
                    }

                    // V += v*expf(s - M)
                    ggml_vec_mad_f16(DV, VKQ16, (const ggml_fp16_t *) v_data, vs);
                } else {
                    if (s > M) {
                        // s is new maximum, ms < 1.0f, vs == expf(s - s) == 1.0f
                        M = s;
                        ms = expf(Mold - M);

                        // V = V*expf(Mold - M)
                        ggml_vec_scale_f32(DV, VKQ32, ms);
                    } else {
                        // no new maximum, ms == 1.0f, vs != 1.0f
                        vs = expf(s - M);
                    }

                    // V += v*expf(s - M)
                    if (v->type == GGML_TYPE_F16) {
                        ggml_vec_mad_f32_f16(DV, VKQ32, (const ggml_fp16_t *) v_data, vs);
#if defined(__AVX512F__) && defined(__AVX512BW__)
                    } else if (v_q80_fused) {
                        ggml_fa_vec_mad_f32_q8_0_avx512(DV, VKQ32, (const block_q8_0 *) v_data, vs);
                    } else if (v_q40_fused) {
                        ggml_fa_vec_mad_f32_q4_0_avx512(DV, VKQ32, (const block_q4_0 *) v_data, vs);
                    } else if (v_q4x_fused) {
                        if (v->type == GGML_TYPE_Q4_1) {
                            ggml_fa_vec_mad_f32_q4_1_avx512(DV, VKQ32, (const block_q4_1 *) v_data, vs);
                        } else if (v->type == GGML_TYPE_Q5_0) {
                            ggml_fa_vec_mad_f32_q5_0_avx512(DV, VKQ32, (const block_q5_0 *) v_data, vs);
                        } else {
                            ggml_fa_vec_mad_f32_q5_1_avx512(DV, VKQ32, (const block_q5_1 *) v_data, vs);
                        }
#endif
                    } else if (v_to_float) {
                        v_to_float(v_data, V32, DV);
                        ggml_vec_mad_f32(DV, VKQ32, V32, vs);
                    } else {
                        // V is F32
                        ggml_vec_mad_f32(DV, VKQ32, (const float *) v_data, vs);
                    }
                }

                S = S*ms + vs; // scale and increment sum with partial sum
            }

            if (use_f16) {
                for (int64_t d = 0; d < DV; ++d) {
                    VKQ32[d] = GGML_CPU_FP16_TO_FP32(VKQ16[d]);
                }
            }
        };

#if defined(__AVX512F__)
        // Option A: block-scored online softmax, register-resident FP32 accumulator; result in VKQ32
        auto accumulate_reg = [&]() {
            constexpr int64_t BLK = GGML_FA_REG_BLK;
            float        sb[BLK];
            float        mb[BLK];
            const char * vr[BLK];
#if defined(__AVX512DQ__)
            static std::atomic<int> sc_cached{-1};
            const bool sc_vec = !params->use_ref && ggml_opt_enabled(sc_cached, "GGML_CPU_FA_SOFTCAP_EXP_AVX512");
#else
            constexpr bool sc_vec = false;
#endif

            S = 0.0f;
            M = -INFINITY;
            memset(VKQ32, 0, DV*sizeof(float));

            for (int64_t ic0 = ic_start; ic0 < ic_end; ic0 += BLK) {
                const int64_t ic1 = std::min(ic0 + BLK, ic_end);
                int n = 0;
                for (int64_t ic = ic0; ic < ic1; ++ic) {
                    // skip whole aligned runs of -INF mask values, as the other per-cell loops do (exact)
                    if (mp && ic % GGML_FA_MASK_RUN == 0 && ic + GGML_FA_MASK_RUN <= ic1 && ggml_fa_mask_run_is_neginf(mp + ic, GGML_FA_MASK_RUN)) {
                        ic += GGML_FA_MASK_RUN - 1;
                        continue;
                    }
                    const float mv = mp ? slope*GGML_CPU_FP16_TO_FP32(mp[ic]) : 0.0f;
                    if (mv == -INFINITY) {
                        continue;
                    }
                    float s;
                    const char * k_data = (const char *) k->data + (ic*nbk1 + ik2*nbk2 + ik3*nbk3);
                    OPT184_KQ(s, ic, k_data);
                    s = s*scale;
                    if (sc_vec) {
                        sb[n] = s;
                        mb[n] = mv;
                        vr[n] = (const char *) v->data + (ic*nbv1 + iv2*nbv2 + iv3*nbv3);
                        ++n;
                        continue;
                    }
                    if (logit_softcap != 0.0f) {
                        s = logit_softcap*tanhf(s);
                    }
                    sb[n] = s + mv;
                    vr[n] = (const char *) v->data + (ic*nbv1 + iv2*nbv2 + iv3*nbv3);
                    ++n;
                }
                if (n == 0) {
                    continue;
                }
#if defined(__AVX512DQ__)
                if (sc_vec) {
                    // OPT-106: 16-wide softcap tanh + mask add (NaN scores propagate like tanhf)
                    const __m512 vcap = _mm512_set1_ps(logit_softcap);
                    for (int j = 0; j < n; j += 16) {
                        const __mmask16 km = n - j >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << (n - j)) - 1);
                        __m512 x = _mm512_maskz_loadu_ps(km, sb + j);
                        if (logit_softcap != 0.0f) {
                            const __mmask16 nan = _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q);
                            // small |x|: odd Taylor poly avoids (1-e)/(1+e) cancellation flushing to 0
                            const __mmask16 sm = _mm512_cmp_ps_mask(_mm512_abs_ps(x), _mm512_set1_ps(0.0625f), _CMP_LT_OQ);
                            const __m512 x2 = _mm512_mul_ps(x, x);
                            const __m512 tp = _mm512_mul_ps(x, _mm512_fmadd_ps(x2, _mm512_fmadd_ps(x2, _mm512_set1_ps(2.0f/15.0f), _mm512_set1_ps(-1.0f/3.0f)), _mm512_set1_ps(1.0f)));
                            const __m512 t  = _mm512_mask_blend_ps(sm, ggml_v_tanh(x), tp);
                            x = _mm512_mask_blend_ps(nan, _mm512_mul_ps(vcap, t), x);
                        }
                        x = _mm512_add_ps(x, _mm512_maskz_loadu_ps(km, mb + j));
                        _mm512_mask_storeu_ps(sb + j, km, x);
                    }
                }
#endif
                float bm = sb[0];
                for (int j = 1; j < n; ++j) {
                    bm = std::max(bm, sb[j]);
                }
                const float Mnew = std::max(M, bm);
                if (Mnew == -INFINITY) {
                    continue;
                }
                const float ms = M == -INFINITY ? 0.0f : expf(M - Mnew);
                float bs = 0.0f;
#if defined(__AVX512DQ__)
                if (sc_vec) {
                    // OPT-106: 16-wide online-softmax exp
                    const __m512 vM = _mm512_set1_ps(Mnew);
                    __m512 acc = _mm512_setzero_ps();
                    for (int j = 0; j < n; j += 16) {
                        const __mmask16 km = n - j >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << (n - j)) - 1);
                        const __m512 e = ggml_v_expf(_mm512_sub_ps(_mm512_maskz_loadu_ps(km, sb + j), vM));
                        acc = _mm512_mask_add_ps(acc, km, acc, e);
                        _mm512_mask_storeu_ps(sb + j, km, e);
                    }
                    bs = _mm512_reduce_add_ps(acc);
                } else
#endif
                for (int j = 0; j < n; ++j) {
                    sb[j] = expf(sb[j] - Mnew);
                    bs += sb[j];
                }
                S = S*ms + bs;
                M = Mnew;
                vacc_reg(VKQ32, ms, vr, sb, n);
            }
        };
#endif

        if (vkq_reg) {
#if defined(__AVX512F__)
            accumulate_reg();
#endif
        } else if (vkq_f16_first) {
            // FP16 accumulator: the legacy loop, kept inline and straight-line (an outlined lambda costs up to
            // ~15% FA time on FA-bound shapes); bit-identical to the legacy kernel
            memset(VKQ16, 0, DV*sizeof(ggml_fp16_t));

            for (int64_t ic = ic_start; ic < ic_end; ++ic) {
                // skip whole aligned runs of -INF mask values (e.g. cells of other sequences in a unified KV cache)
                if (mp && ic % GGML_FA_MASK_RUN == 0 && ic + GGML_FA_MASK_RUN <= ic_end && ggml_fa_mask_run_is_neginf(mp + ic, GGML_FA_MASK_RUN)) {
                    ic += GGML_FA_MASK_RUN - 1;
                    continue;
                }

                const float mv = mp ? slope*GGML_CPU_FP16_TO_FP32(mp[ic]) : 0.0f;
                if (mv == -INFINITY) {
                    continue;
                }

                float s; // KQ value

                const char * k_data = (const char *) k->data + ( ic*nbk1 + ik2*nbk2 + ik3*nbk3);
                OPT184_KQ(s, ic, k_data);

                s = s*scale; // scale KQ value

                if (logit_softcap != 0.0f) {
                    s = logit_softcap*tanhf(s);
                }

                s += mv; // apply mask

                const float Mold = M;

                float ms = 1.0f; // upon new higher max val, scale VKQ and KQ sum with this value
                float vs = 1.0f; // post-softmax KQ value, expf(s - M)

                const char * v_data = ((const char *) v->data + (ic*nbv1 + iv2*nbv2 + iv3*nbv3));

                if (s > M) {
                    // s is new maximum, ms < 1.0f, vs == expf(s - s) == 1.0f
                    M = s;
                    ms = expf(Mold - M);

                    // V = V*expf(Mold - M)
                    ggml_vec_scale_f16(DV, VKQ16, ms);
                } else {
                    // no new maximum, ms == 1.0f, vs != 1.0f
                    vs = expf(s - M);
                }

                // V += v*expf(s - M)
                ggml_vec_mad_f16(DV, VKQ16, (const ggml_fp16_t *) v_data, vs);

                S = S*ms + vs; // scale and increment sum with partial sum
            }

            for (int64_t d = 0; d < DV; ++d) {
                VKQ32[d] = GGML_CPU_FP16_TO_FP32(VKQ16[d]);
            }
        } else {
            accumulate(false); // FP32 accumulator (GGML_FA_VKQ_F32=1, or V not F16)
        }

        if (vkq_check && !vkq_reg) {
            // exponent all-ones <=> inf or NaN; bit test so it survives -ffinite-math-only
            uint32_t bad = 0;
            for (int64_t d = 0; d < DV; ++d) {
                uint32_t bits;
                memcpy(&bits, &VKQ32[d], sizeof(bits));
                bad |= (uint32_t) ((bits & 0x7f800000u) == 0x7f800000u);
            }
            if (bad) {
                accumulate(false);
            }
        }

        // sinks - apply only on the first kv-chunk
        if (sinks && ic_start == 0) {
            const float s = ((float *)((char *) sinks->data))[h];

            float ms = 1.0f;
            float vs = 1.0f;

            if (s > M) {
                ms = expf(M - s);
                M = s;
                ggml_vec_scale_f32(DV, VKQ32, ms);
            } else {
                vs = expf(s - M);
            }

            S = S*ms + vs;
        }

        if (write_partials) {
            // Write M, S, VKQ to partials for later reduction
            // partials layout: [M, S, VKQ[DV]] per query head
            float * partial = partials + ir * partial_stride;
            partial[0] = M;
            partial[1] = S;
            memcpy(partial + 2, VKQ32, DV * sizeof(float));
        } else {
            // V /= S
            const float S_inv = S == 0.0f ? 0.0f : 1.0f/S;
            ggml_vec_scale_f32(DV, VKQ32, S_inv);

            // dst indices
            const int i1 = iq1;
            const int i2 = iq2;
            const int i3 = iq3;

            // permute(0, 2, 1, 3)
            memcpy((char *) dst->data + (i3*ne2*ne1 + i2 + i1*ne1)*nb1, VKQ32, nb1);
        }
    }
}

#if defined(__AVX512F__) && defined(__F16C__)
static inline void ggml_flash_attn_ext_pack_k_f16_16x16(
        const char * src, size_t src_stride, float * dst, int64_t dst_stride) {
    const __m512 r0  = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (src +  0*src_stride)));
    const __m512 r1  = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (src +  1*src_stride)));
    const __m512 r2  = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (src +  2*src_stride)));
    const __m512 r3  = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (src +  3*src_stride)));
    const __m512 r4  = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (src +  4*src_stride)));
    const __m512 r5  = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (src +  5*src_stride)));
    const __m512 r6  = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (src +  6*src_stride)));
    const __m512 r7  = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (src +  7*src_stride)));
    const __m512 r8  = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (src +  8*src_stride)));
    const __m512 r9  = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (src +  9*src_stride)));
    const __m512 r10 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (src + 10*src_stride)));
    const __m512 r11 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (src + 11*src_stride)));
    const __m512 r12 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (src + 12*src_stride)));
    const __m512 r13 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (src + 13*src_stride)));
    const __m512 r14 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (src + 14*src_stride)));
    const __m512 r15 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (src + 15*src_stride)));

    const __m512 t0  = _mm512_unpacklo_ps(r0,  r1);
    const __m512 t1  = _mm512_unpackhi_ps(r0,  r1);
    const __m512 t2  = _mm512_unpacklo_ps(r2,  r3);
    const __m512 t3  = _mm512_unpackhi_ps(r2,  r3);
    const __m512 t4  = _mm512_unpacklo_ps(r4,  r5);
    const __m512 t5  = _mm512_unpackhi_ps(r4,  r5);
    const __m512 t6  = _mm512_unpacklo_ps(r6,  r7);
    const __m512 t7  = _mm512_unpackhi_ps(r6,  r7);
    const __m512 t8  = _mm512_unpacklo_ps(r8,  r9);
    const __m512 t9  = _mm512_unpackhi_ps(r8,  r9);
    const __m512 t10 = _mm512_unpacklo_ps(r10, r11);
    const __m512 t11 = _mm512_unpackhi_ps(r10, r11);
    const __m512 t12 = _mm512_unpacklo_ps(r12, r13);
    const __m512 t13 = _mm512_unpackhi_ps(r12, r13);
    const __m512 t14 = _mm512_unpacklo_ps(r14, r15);
    const __m512 t15 = _mm512_unpackhi_ps(r14, r15);

    const __m512 s0  = _mm512_shuffle_ps(t0,  t2,  0x44);
    const __m512 s1  = _mm512_shuffle_ps(t0,  t2,  0xee);
    const __m512 s2  = _mm512_shuffle_ps(t1,  t3,  0x44);
    const __m512 s3  = _mm512_shuffle_ps(t1,  t3,  0xee);
    const __m512 s4  = _mm512_shuffle_ps(t4,  t6,  0x44);
    const __m512 s5  = _mm512_shuffle_ps(t4,  t6,  0xee);
    const __m512 s6  = _mm512_shuffle_ps(t5,  t7,  0x44);
    const __m512 s7  = _mm512_shuffle_ps(t5,  t7,  0xee);
    const __m512 s8  = _mm512_shuffle_ps(t8,  t10, 0x44);
    const __m512 s9  = _mm512_shuffle_ps(t8,  t10, 0xee);
    const __m512 s10 = _mm512_shuffle_ps(t9,  t11, 0x44);
    const __m512 s11 = _mm512_shuffle_ps(t9,  t11, 0xee);
    const __m512 s12 = _mm512_shuffle_ps(t12, t14, 0x44);
    const __m512 s13 = _mm512_shuffle_ps(t12, t14, 0xee);
    const __m512 s14 = _mm512_shuffle_ps(t13, t15, 0x44);
    const __m512 s15 = _mm512_shuffle_ps(t13, t15, 0xee);

#define GGML_STORE_TRANSPOSED_16X16(i, a, b, c, d) do {                                   \
        const __m512 p0 = _mm512_shuffle_f32x4(a, b, 0x88);                               \
        const __m512 p1 = _mm512_shuffle_f32x4(c, d, 0x88);                               \
        const __m512 p2 = _mm512_shuffle_f32x4(a, b, 0xdd);                               \
        const __m512 p3 = _mm512_shuffle_f32x4(c, d, 0xdd);                               \
        _mm512_storeu_ps(dst + (i +  0)*dst_stride, _mm512_shuffle_f32x4(p0, p1, 0x88));   \
        _mm512_storeu_ps(dst + (i +  4)*dst_stride, _mm512_shuffle_f32x4(p2, p3, 0x88));   \
        _mm512_storeu_ps(dst + (i +  8)*dst_stride, _mm512_shuffle_f32x4(p0, p1, 0xdd));   \
        _mm512_storeu_ps(dst + (i + 12)*dst_stride, _mm512_shuffle_f32x4(p2, p3, 0xdd));   \
    } while (0)

    GGML_STORE_TRANSPOSED_16X16(0, s0, s4, s8,  s12);
    GGML_STORE_TRANSPOSED_16X16(1, s1, s5, s9,  s13);
    GGML_STORE_TRANSPOSED_16X16(2, s2, s6, s10, s14);
    GGML_STORE_TRANSPOSED_16X16(3, s3, s7, s11, s15);

#undef GGML_STORE_TRANSPOSED_16X16
}
#endif

static void ggml_compute_forward_flash_attn_ext_tiled(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        int ir0, int ir1) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    GGML_TENSOR_LOCALS(int64_t, neq, q,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q,   nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k,   nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbv, v,   nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst, nb)

    const int64_t DK = nek0;
    const int64_t DV = nev0;
    const int64_t N  = neq1;

    GGML_ASSERT(ne0 == DV);
    GGML_ASSERT(ne2 == N);

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbv0 == ggml_type_size(v->type));

    GGML_ASSERT(neq0 == DK);
    GGML_ASSERT(nek0 == DK);
    GGML_ASSERT(nev0 == DV);

    GGML_ASSERT(neq1 == N);

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    GGML_ASSERT(k->type == v->type);
    const ggml_type kv_type = k->type;


    // broadcast factors
    const int64_t rk2 = neq2/nek2;
    const int64_t rk3 = neq3/nek3;

    const int64_t rv2 = neq2/nev2;
    const int64_t rv3 = neq3/nev3;

    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;

    memcpy(&scale,         (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (float *) dst->op_params + 2, sizeof(float));

    if (logit_softcap != 0) {
        scale /= logit_softcap;
    }

    const uint32_t n_head      = neq2;
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    int ith = params->ith;

    static constexpr int Q_TILE_SZ  = ggml_fa_tile_config::Q;
    static constexpr int KV_TILE_SZ = ggml_fa_tile_config::KV;

    // OPT-7 (default OFF): GGML_CPU_FA_SKIP_MASKED_BLOCKS=1 compacts, per KV tile, the query rows whose mask is
    // all -INF over that tile out of both GEMMs, the softmax update and the V accumulation (dense-masked CSA2
    // prefill: most (query, 64-KV block) pairs are dead even when the 64x64 tile is not). Rows are permuted in
    // place (slot_row maps slot -> tile row); simd_gemm computes every C row independently with the same k-order,
    // so each live row is bit-identical to the un-compacted path and a dead row is left untouched instead of
    // receiving +0*V (exact for finite V).
    static const bool fa_skip_masked_blocks = []() {
        const char * e = getenv("GGML_CPU_FA_SKIP_MASKED_BLOCKS");
        return e != nullptr && atoi(e) != 0;
    }();

    int ir = ir0;
    while (ir < ir1) {
        // q indices for the start of this tile
        const int iq3 = ir/(neq2*neq1);
        const int iq2 = (ir - iq3*neq2*neq1)/neq1;
        const int iq1 = (ir - iq3*neq2*neq1 - iq2*neq1);

        // Number of valid rows in this tile:
        // - limited by tile size (Q_TILE_SZ)
        // - limited by chunk boundary (ir1 - ir)
        // - limited by head boundary (neq1 - iq1) to avoid crossing into next head
        const int tile_rows = MIN(Q_TILE_SZ, MIN((int)(ir1 - ir), (int)(neq1 - iq1)));
        GGML_ASSERT(tile_rows > 0);

        const uint32_t h = iq2; // head index
        const float slope = (max_bias > 0.0f) ? h < n_head_log2 ? powf(m0, h + 1) : powf(m1, 2*(h - n_head_log2) + 1) : 1.0f;

        float S[Q_TILE_SZ];
        float M[Q_TILE_SZ];

        for (int i = 0 ; i < Q_TILE_SZ; ++i) {
            S[i] = 0.;
            M[i] = -INFINITY;
        }

        // Per-thread scratch layout:
        // Q_q:    Q_TILE_SZ * DK (converted Q tile — F32 for GEMM, KV type for scalar)
        // KQ:     Q_TILE_SZ * KV_TILE_SZ (attention scores in float)
        // mask:   Q_TILE_SZ * KV_TILE_SZ (mask in float)
        // VKQ32:  Q_TILE_SZ * DV (FP32 output accumulator)
        // V32:    KV_TILE_SZ * DV (F32 buffer for V tile)
        // K_f32:  KV_TILE_SZ * DK (F32 buffer for K tile — GEMM path)
        float * base  = (float *) params->wdata + ith*(Q_TILE_SZ*DK + 2*Q_TILE_SZ*KV_TILE_SZ + Q_TILE_SZ*DV + KV_TILE_SZ*DV + KV_TILE_SZ*DK + CACHE_LINE_SIZE_F32);

        void  * Q_q    = base;
        float * KQ     = (float *)((char *)base + Q_TILE_SZ * DK * sizeof(float));
        float * mask32 = KQ + Q_TILE_SZ * KV_TILE_SZ;
        float * VKQ32  = mask32 + Q_TILE_SZ * KV_TILE_SZ;
        float * V32    = VKQ32 + Q_TILE_SZ * DV;
        float * K_f32  = V32 + KV_TILE_SZ * DV;

        memset(VKQ32, 0, Q_TILE_SZ * DV * sizeof(float));
        memset(mask32, 0, Q_TILE_SZ * KV_TILE_SZ * sizeof(float));

        // k indices
        const int ik3 = iq3 / rk3;
        const int ik2 = iq2 / rk2;

        // v indices
        const int iv3 = iq3 / rv3;
        const int iv2 = iq2 / rv2;

        {
            float * Q_f32 = (float *)Q_q;
            for (int tq = 0; tq < tile_rows; tq++) {
                const float * pq = (const float *) ((char *) q->data + ((iq1 + tq)*nbq1 + iq2*nbq2 + iq3*nbq3));
                memcpy(Q_f32 + tq * DK, pq, DK * sizeof(float));
            }
            for (int tq = tile_rows; tq < Q_TILE_SZ; tq++) {
                memset(Q_f32 + tq * DK, 0, DK * sizeof(float));
            }
        }

        memset(K_f32, 0, DK * KV_TILE_SZ * sizeof(float));
        memset(V32,   0, KV_TILE_SZ * DV * sizeof(float));

        // OPT-7 slot permutation (identity unless fa_skip_masked_blocks compacts rows)
        int slot_row[Q_TILE_SZ];
        for (int s = 0; s < Q_TILE_SZ; ++s) {
            slot_row[s] = s;
        }
        const bool compact_rows = fa_skip_masked_blocks && mask != nullptr;

        for (int64_t ic = 0; ic < nek1; ic += KV_TILE_SZ) {
            const int kv_tile = (int)std::min((int64_t)KV_TILE_SZ, nek1 - ic);

            int gemm_rows = Q_TILE_SZ;  // rows (slots) fed to the GEMMs / softmax
            int mask_rows = tile_rows;  // rows (slots) the mask is added to

            if (compact_rows) {
                // partition slots so rows with >= 1 non -INF mask value in [ic, ic + kv_tile) come first
                int n_live = 0;
                for (int s = 0; s < Q_TILE_SZ; ++s) {
                    const int tq = slot_row[s];
                    if (tq >= tile_rows) {
                        continue;
                    }
                    const ggml_fp16_t * mp_row = (const ggml_fp16_t *)((const char *) mask->data + (iq1 + tq)*mask->nb[1] + (iq2%mask->ne[2])*mask->nb[2] + (iq3%mask->ne[3])*mask->nb[3]);
                    if (ggml_fa_mask_run_is_neginf(mp_row + ic, kv_tile)) {
                        continue;
                    }
                    if (s != n_live) {
                        float * Qf = (float *) Q_q;
                        std::swap_ranges(Qf + s * DK, Qf + (s + 1) * DK, Qf + n_live * DK);
                        std::swap_ranges(VKQ32 + s * DV, VKQ32 + (s + 1) * DV, VKQ32 + n_live * DV);
                        std::swap(M[s], M[n_live]);
                        std::swap(S[s], S[n_live]);
                        std::swap(slot_row[s], slot_row[n_live]);
                    }
                    ++n_live;
                }
                if (n_live == 0) {
                    continue;
                }
                for (int s = 0; s < n_live; ++s) {
                    const ggml_fp16_t * mp_row = (const ggml_fp16_t *)((const char *) mask->data + (iq1 + slot_row[s])*mask->nb[1] + (iq2%mask->ne[2])*mask->nb[2] + (iq3%mask->ne[3])*mask->nb[3]);
                    for (int tk = 0; tk < kv_tile; tk++) {
                        mask32[s * KV_TILE_SZ + tk] = slope * GGML_CPU_FP16_TO_FP32(mp_row[ic + tk]);
                    }
                    for (int tk = kv_tile; tk < KV_TILE_SZ; tk++) {
                        mask32[s * KV_TILE_SZ + tk] = -INFINITY;
                    }
                }
                gemm_rows = n_live;
                mask_rows = n_live;
            } else
            // skip the tile entirely if all the masks are -inf
            if (mask) {
                // fast check on the raw fp16 values first (e.g. cells of other sequences in a unified KV cache)
                bool all_neginf = true;
                for (int tq = 0; tq < tile_rows && all_neginf; tq++) {
                    const ggml_fp16_t * mp_row = (const ggml_fp16_t *)((const char *) mask->data + (iq1 + tq)*mask->nb[1] + (iq2%mask->ne[2])*mask->nb[2] + (iq3%mask->ne[3])*mask->nb[3]);
                    all_neginf = ggml_fa_mask_run_is_neginf(mp_row + ic, kv_tile);
                }
                if (all_neginf) {
                    continue;
                }

                bool can_skip = true;
                for (int tq = 0; tq < tile_rows; tq++) {
                    const ggml_fp16_t * mp_row = (const ggml_fp16_t *)((const char *) mask->data + (iq1 + tq)*mask->nb[1] + (iq2%mask->ne[2])*mask->nb[2] + (iq3%mask->ne[3])*mask->nb[3]);
                    for (int tk = 0; tk < kv_tile; tk++) {
                        mask32[tq * KV_TILE_SZ + tk] = slope * GGML_CPU_FP16_TO_FP32(mp_row[ic + tk]);
                        if (mask32[tq * KV_TILE_SZ + tk] != -INFINITY) {
                            can_skip = false;
                        }
                    }
                    // Pad remaining mask entries with -inf
                    for (int tk = kv_tile; tk < KV_TILE_SZ; tk++) {
                        mask32[tq * KV_TILE_SZ + tk] = -INFINITY;
                    }
                }

                if (can_skip) {
                    continue;
                }
            }

            // Pack K tile transposed: K_f32[dk][kv] so KV_TILE is contiguous (SIMD dim)
            // Zero-pad the last tile so the GEMM always operates on KV_TILE_SZ columns
            if (kv_type == GGML_TYPE_F16) {
                int tk = 0;
#if defined(__AVX512F__) && defined(__F16C__)
                for (; tk + 16 <= kv_tile; tk += 16) {
                    int64_t dk = 0;
                    for (; dk + 16 <= DK; dk += 16) {
                        const char * k_data = (const char *) k->data + (ic + tk)*nbk1 + ik2*nbk2 + ik3*nbk3 + dk*nbk0;
                        ggml_flash_attn_ext_pack_k_f16_16x16(
                            k_data, nbk1, K_f32 + dk*KV_TILE_SZ + tk, KV_TILE_SZ);
                    }
                    for (; dk < DK; dk++) {
                        for (int i = 0; i < 16; i++) {
                            const char * k_data = (const char *) k->data + (ic + tk + i)*nbk1 + ik2*nbk2 + ik3*nbk3;
                            K_f32[dk * KV_TILE_SZ + tk + i] = GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t *) k_data)[dk]);
                        }
                    }
                }
#endif
                for (; tk < kv_tile; tk++) {
                    const char * k_data = (const char *) k->data + (ic + tk)*nbk1 + ik2*nbk2 + ik3*nbk3;
                    const ggml_fp16_t * k_f16 = (const ggml_fp16_t *)k_data;
                    for (int64_t dk = 0; dk < DK; dk++) {
                        K_f32[dk * KV_TILE_SZ + tk] = GGML_CPU_FP16_TO_FP32(k_f16[dk]);
                    }
                }
            } else {
                for (int tk = 0; tk < kv_tile; tk++) {
                    const char * k_data = (const char *) k->data + (ic + tk)*nbk1 + ik2*nbk2 + ik3*nbk3;
                    const float * k_f32_src = (const float *)k_data;
                    for (int64_t dk = 0; dk < DK; dk++) {
                        K_f32[dk * KV_TILE_SZ + tk] = k_f32_src[dk];
                    }
                }
            }
            memset(KQ, 0, Q_TILE_SZ * KV_TILE_SZ * sizeof(float));
            simd_gemm(KQ, (const float *)Q_q, K_f32, gemm_rows, DK, KV_TILE_SZ);
            ggml_vec_scale_f32(gemm_rows * KV_TILE_SZ, KQ, scale);

            // Set padded KQ entries to -inf so softmax gives them zero weight
            if (kv_tile < KV_TILE_SZ) {
                for (int tq = 0; tq < gemm_rows; tq++) {
                    for (int tk = kv_tile; tk < KV_TILE_SZ; tk++) {
                        KQ[tq * KV_TILE_SZ + tk] = -INFINITY;
                    }
                }
            }

            if (logit_softcap != 0.0f) {
                ggml_vec_tanh_f32(gemm_rows * KV_TILE_SZ, KQ, KQ);
                ggml_vec_scale_f32(gemm_rows * KV_TILE_SZ, KQ, logit_softcap);
            }

            if (mask) {
                ggml_vec_add_f32(mask_rows * KV_TILE_SZ, KQ, KQ, mask32);
            }

            bool skip[Q_TILE_SZ] = {};

            for (int tq = 0; tq < gemm_rows; tq++) {
                float * kq_row = KQ + tq * KV_TILE_SZ;

                float tile_max;
                ggml_vec_max_f32(KV_TILE_SZ, &tile_max, kq_row);

                if (tile_max == -INFINITY) {
                    skip[tq] = true;
                    continue;
                }

                const float Mold = M[tq];
                const float Mnew = fmaxf(Mold, tile_max);

                if (Mnew > Mold) {
                    const float ms = expf(Mold - Mnew);
                    ggml_vec_scale_f32(DV, VKQ32 + tq * DV, ms);
                    S[tq] *= ms;
                }
                M[tq] = Mnew;


                S[tq] += ggml_vec_soft_max_f32(KV_TILE_SZ, kq_row, kq_row, Mnew);
            }

            // V accumulation: VKQ32 += softmax(KQ) * V
            // Pack V tile to contiguous F32, zero-padded
            for (int tk = 0; tk < kv_tile; tk++) {
                const char * v_data = (const char *)v->data + (ic + tk)*nbv1 + iv2*nbv2 + iv3*nbv3;
                if (kv_type == GGML_TYPE_F16) {
                    ggml_fp16_to_fp32_row((const ggml_fp16_t *)v_data, V32 + tk * DV, DV);
                } else {
                    memcpy(V32 + tk * DV, v_data, DV * sizeof(float));
                }
            }
            for (int tq = 0; tq < gemm_rows; tq++) {
                if (skip[tq]) {
                    memset(KQ + tq * KV_TILE_SZ, 0, KV_TILE_SZ * sizeof(float));
                }
            }
            simd_gemm(VKQ32, KQ, V32, gemm_rows, KV_TILE_SZ, DV);
        }

        // sinks (apply only to valid rows in the tile); tq indexes slots, slot_row[tq] the tile row
        if (sinks) {
            const float s = ((float *)((char *) sinks->data))[h];

            for (int tq = 0; tq < Q_TILE_SZ; tq++) {
                if (slot_row[tq] >= tile_rows) {
                    continue;
                }
                float ms = 1.0f;
                float vs = 1.0f;

                if (s > M[tq]) {
                    ms = expf(M[tq] - s);
                    ggml_vec_scale_f32(DV, VKQ32 + tq * DV, ms);
                } else {
                    vs = expf(s - M[tq]);
                }

                S[tq] = S[tq] * ms + vs;
            }
        }

        for (int tq = 0; tq < Q_TILE_SZ; tq++) {
            if (slot_row[tq] >= tile_rows) {
                continue;
            }
            // V /= S
            const float S_inv = S[tq] == 0.0f ? 0.0f : 1.0f / S[tq];
            ggml_vec_scale_f32(DV, VKQ32 + tq * DV, S_inv);

            // dst indices
            const int i1 = iq1 + slot_row[tq];
            const int i2 = iq2;
            const int i3 = iq3;

            // permute(0, 2, 1, 3)
            memcpy((char *) dst->data + (i3*ne2*ne1 + i2 + i1*ne1)*nb1, VKQ32 + tq * DV, nb1);
        }

        ir += tile_rows;
    }
}

// Reduction function: combines partial results across KV chunks
// Partials layout in wdata: [n_q_heads][n_chunks][2 + DV]
static void ggml_flash_attn_ext_reduce_partials(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        const int64_t n_chunks,
        const int64_t chunk_size) {

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];

    const int64_t DK        = k->ne[0];
    const int64_t DV        = v->ne[0];
    const int64_t nek1      = k->ne[1];
    const int64_t n_q_heads = q->ne[2];

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t wdata_per_thread = DK + 2*DV + CACHE_LINE_SIZE_F32;
    float *       thread_wdata     = (float *) params->wdata + ith * wdata_per_thread;

    const int64_t partials_offset  = nth * (DK + 2*DV + CACHE_LINE_SIZE_F32);
    const int64_t partial_size     = 2 + DV;
    const float * partials_base    = (const float *) params->wdata + partials_offset;

    // Output layout
    const int64_t ne1 = dst->ne[1];
    const int64_t ne2 = dst->ne[2];
    const size_t  nb1 = dst->nb[1];

    // Each thread reduces a subset of (query head, query row) pairs. Row r of the partials buffer is
    // iq2 = r / neq1, iq1 = r % neq1 (the write_partials order of _one_chunk). neq1 == 1 is the
    // single-row decode path; neq1 > 1 only under GGML_CPU_FA_SPLIT_KV=1 (AKX-ALL-24). The merge walks
    // chunks 0..n_chunks-1 in a fixed order, so for a fixed nth the result is deterministic.
    const int64_t neq1   = q->ne[1];
    const int64_t n_rows = n_q_heads * neq1;
    for (int64_t q_row = ith; q_row < n_rows; q_row += nth) {
        const int64_t q_head = q_row / neq1;
        const int64_t iq1    = q_row % neq1;
        float   M_final   = -INFINITY;
        float   S_final   = 0.0f;
        float * VKQ_final = thread_wdata;
        memset(VKQ_final, 0, DV * sizeof(float));

        // Combine partials from all chunks
        for (int64_t chunk_idx = 0; chunk_idx < n_chunks; ++chunk_idx) {
            const int64_t ic_start = chunk_idx * chunk_size;
            if (ic_start >= nek1) continue;

            const float * partial   = partials_base + (q_row * n_chunks + chunk_idx) * partial_size;
            const float   M_chunk   = partial[0];
            const float   S_chunk   = partial[1];
            const float * VKQ_chunk = partial + 2;

            if (S_chunk == 0.0f) continue;

            const float M_new     = fmaxf(M_final, M_chunk);
            const float scale_old = expf(M_final - M_new);
            const float scale_new = expf(M_chunk - M_new);

            for (int64_t d = 0; d < DV; ++d) {
                VKQ_final[d] = VKQ_final[d] * scale_old + VKQ_chunk[d] * scale_new;
            }
            S_final = S_final * scale_old + S_chunk * scale_new;
            M_final = M_new;
        }

        // Normalize and write to output
        if (S_final != 0.0f) {
            const float S_inv = 1.0f / S_final;
            ggml_vec_scale_f32(DV, VKQ_final, S_inv);
        }
        // iq3=0; permute(0, 2, 1, 3) as in _one_chunk
        memcpy((char *) dst->data + (0*ne2*ne1 + q_head + iq1*ne1)*nb1, VKQ_final, nb1);
    }
}

#ifdef GGML_IQK_FLASH_ATTENTION
// AKX-ALL-LB4 (intake-2425): iqk CPU flash attention, the ik_llama fa/ templates vendored under
// iqk/fa/. Compiled only with -DGGML_IQK_FLASH_ATTENTION=ON (OFF by default). Experimental.

static void ggml_iqk_fa_barrier(void * tp) {
    ggml_barrier((struct ggml_threadpool *) tp);
}

// AKX-ALL-LB4.5 + C27R6-CHAMPION-DEFAULTS-ON:
// Process-wide switch, default ON when compiled with -DGGML_IQK_FLASH_ATTENTION=ON.
// Explicit argv (--cpu-iqk-fa on|off -> ggml_cpu_iqk_fa_set_enabled) takes precedence;
// otherwise GGML_IQK_FA=0 cleanly acts as an env kill-switch (unset/empty/!=0 -> ON).
static std::atomic<int>      g_iqk_fa_override{-1};
static std::atomic<uint64_t> g_iqk_fa_n_calls{0};

void ggml_cpu_iqk_fa_set_enabled(bool enabled) {
    g_iqk_fa_override.store(enabled ? 1 : 0, std::memory_order_relaxed);
}

bool ggml_cpu_iqk_fa_get_enabled(void) {
    const int ov = g_iqk_fa_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    static const bool env_default = ggml_c27r6_default_iqk_fa(getenv("GGML_IQK_FA"));
    return env_default;
}

uint64_t ggml_cpu_iqk_fa_n_calls(void) {
    return g_iqk_fa_n_calls.load(std::memory_order_relaxed);
}

static bool ggml_iqk_fa_enabled() {
    return ggml_cpu_iqk_fa_get_enabled();
}

static bool ggml_iqk_fa_kv_types_ok(ggml_type tk, ggml_type tv) {
    const auto ok = [](ggml_type t) { return t == GGML_TYPE_F16 || t == GGML_TYPE_Q8_0; };
    if (ok(tk) && ok(tv)) {
        return true;
    }
#ifdef __AVX512BF16__
    if (tk == GGML_TYPE_BF16 && tv == GGML_TYPE_BF16) {
        return true;
    }
#endif
    return false;
}

static bool ggml_iqk_fa_head_sizes_ok(int64_t dk, int64_t dv) {
    // the (Dk, Dv) pairs that have a vendored fa/iqk_fa_<Dk>_<Dv>.cpp instantiation
    return (dk ==  64 && dv ==  64) || (dk ==  96 && dv ==  96) || (dk == 128 && dv == 128) ||
           (dk == 192 && dv == 128) || (dk == 192 && dv == 192) || (dk == 256 && dv == 256) ||
           (dk == 320 && dv == 256) || (dk == 512 && dv == 512) || (dk == 576 && dv == 512);
}

// Returns true when the iqk kernel computed dst, false to run the ggml kernel. Every condition
// below is a function of the op's types, shapes and params only, so all threads take the same
// branch: the iqk kernel has internal barriers and returns false only for inputs filtered here.
static bool ggml_iqk_try_flash_attn_ext(const ggml_compute_params * params, ggml_tensor * dst) {
    // use_ref = the test-backend-ops CPU reference: it must stay the ggml kernel
    if (params->use_ref || !ggml_iqk_fa_enabled()) {
        return false;
    }
#if !defined(__AVX2__)
    // the NEON load_apply_mask_and_scale in iqk/fa/ still reads the mask as binary {0, -inf};
    // only the x86 path applies the additive mask of GGML_OP_FLASH_ATTN_EXT: ggml kernel
    return false;
#endif

    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    // Two-segment zero-concat FA (src[7]=seg1 K/V, src[8]=seg1 mask) is handled only by mqa512.
    if (dst->src[7] != nullptr || dst->src[8] != nullptr) {
        return false;
    }
    if (q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    // iqk needs a mask (it also trims KV by scanning it) shared by all heads and sequences
    if (mask == nullptr || mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->ne[3] != 1) {
        return false;
    }
    // AKX-ALL-LB4.9: the iqk merges fold per-head sinks, but sinks still decline to the ggml kernel
    // unless GGML_IQK_FA_SINKS=1, until the op-case gate has passed on this build.
    static const bool sinks_on = []() { const char * e = getenv("GGML_IQK_FA_SINKS"); return e != nullptr && atoi(e) != 0; }();
    if (sinks != nullptr && (!sinks_on || sinks->type != GGML_TYPE_F32 || ggml_nelements(sinks) < q->ne[2])) {
        return false;
    }
    if (!ggml_iqk_fa_kv_types_ok(k->type, v->type) || !ggml_iqk_fa_head_sizes_ok(k->ne[0], v->ne[0])) {
        return false;
    }
    if (k->ne[1] % 32 != 0) {
        return false;
    }
    // strides are passed as int and the kernel forms row offsets as int*int (e.g. iq1*stride_m,
    // first_k*stride_k): decline anything whose largest such offset passes 2^31 [FA-INT64-OFFSET]
    const int64_t int_max = INT_MAX;
    if ((int64_t) mask->nb[1] * q->ne[1] > int_max ||
        (int64_t) k->nb[1]    * k->ne[1] > int_max ||
        (int64_t) v->nb[1]    * v->ne[1] > int_max ||
        (int64_t) q->nb[1]    * q->ne[1] > int_max) {
        return false;
    }

    float scale    = 1.0f;
    float max_bias = 0.0f;
    float softcap  = 0.0f;
    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f) {
        return false;
    }
    if (softcap != 0.0f) {
        scale /= softcap; // same convention as the ggml kernel and ik_llama
    }

    // [FOLD-GUARD-H12] op_params[5] in this tree is the kv-unified n_seq hint (op_params[4] is clear for upstream
    // n_kv_max), neither is ik_llama's n_swa: pass n_swa = 0
    const bool done = iqk_flash_attn_noalibi(q->type, mask->type, max_bias,
            (int) q->ne[3], (int) q->ne[2], (long) q->nb[3], (long) q->nb[2],
            (int) k->ne[3], (int) k->ne[2], (long) k->nb[3], (long) k->nb[2],
            (int) v->ne[3], (int) v->ne[2], (long) v->nb[3], (long) v->nb[2],
            (int) dst->ne[2], (int) dst->ne[1], (long) dst->nb[1],
            k->type, v->type, (int) k->ne[0], (int) v->ne[0], (int) q->ne[1], (int) k->ne[1],
            (int) q->nb[1], (int) k->nb[1], (int) v->nb[1], (int) mask->nb[1],
            q->data, k->data, v->data, mask->data, sinks != nullptr ? sinks->data : nullptr,
            scale, softcap, (float *) dst->data,
            params->wdata, ggml_iqk_fa_barrier, params->threadpool,
            params->ith, params->nth, /*n_swa =*/ 0);
    if (done && params->ith == 0) {
        g_iqk_fa_n_calls.fetch_add(1, std::memory_order_relaxed);
    }
    return done;
}
#endif // GGML_IQK_FLASH_ATTENTION

// [C25-CPU-FA-SPARSE-TOPK] Constant O(n_top_k) CPU FlashAttention path consuming dst->src[5] (top_k_3d)
// attached by qwen4exp QSA sparse attention and by LSA-CPU decode (build_decode_sparse). Walks only the
// n_top_k selected KV cells instead of scanning all nek1 (32k-256k) masked-out cells.
// GQA-grouped: the query heads sharing one KV head are processed together (K/V rows loaded and converted once
// per group, up to 12 heads), with split-KV across threads when there are fewer groups than threads.
// Default ON; GGML_CPU_FA_SPARSE_TOPK=0 disables. Only engages when src[5] && src[6] are attached and n_top_k < n_kv.
static std::atomic<int> g_fa_sparse_topk{-1};

extern "C" void ggml_cpu_set_fa_sparse_topk(int on) {
    g_fa_sparse_topk.store(on ? 1 : 0, std::memory_order_relaxed);
}

static bool ggml_cpu_fa_sparse_topk_enabled(void) {
    int v = g_fa_sparse_topk.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_FA_SPARSE_TOPK");
        v = (e == nullptr || *e == '\0') ? 1 : (atoi(e) != 0 ? 1 : 0);
        g_fa_sparse_topk.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

extern "C" int ggml_cpu_fa_sparse_topk_enabled_c(void) {
    return ggml_cpu_fa_sparse_topk_enabled() ? 1 : 0;
}

static constexpr int FA_SP_MAXGH = 12;
static constexpr int FA_SP_BLK   = 32;
static constexpr int64_t FA_SP_MAX_TOPK = 16384;
static constexpr int64_t FA_SP_MAX_ROWS = 64;

// [Wave28B] Prefill tiling: neq1*neq3 > FA_SP_MAX_ROWS is processed in query-row tiles of <= 64 rows instead of
// falling back to the dense O(n_kv) scan. Default ON; GGML_CPU_FA_SP_PREFILL=0 restores the old decline.
static bool ggml_cpu_fa_sp_prefill_enabled(void) {
    static const int v = [] {
        const char * e = getenv("GGML_CPU_FA_SP_PREFILL");
        return (e == nullptr || *e == '\0') ? 1 : (atoi(e) != 0 ? 1 : 0);
    }();
    return v != 0;
}

extern "C" int ggml_cpu_fa_sp_prefill_enabled_c(void) {
    return ggml_cpu_fa_sp_prefill_enabled() ? 1 : 0;
}

struct fa_sp_q8blk { ggml_fp16_t d; int8_t qs[32]; };

#if defined(__AVX512F__)
// scores of GH query heads against one F16 K row (K row loaded/converted once)
template <int GH>
static inline void fa_sp_scores_f16(const char * krow, const float * const * pq, int64_t DK, float * s) {
    const ggml_fp16_t * kp = (const ggml_fp16_t *) krow;
    __m512 acc[GH];
    for (int h = 0; h < GH; ++h) acc[h] = _mm512_setzero_ps();
    int64_t d = 0;
    for (; d + 16 <= DK; d += 16) {
        const __m512 kf = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(kp + d)));
        for (int h = 0; h < GH; ++h) acc[h] = _mm512_fmadd_ps(kf, _mm512_loadu_ps(pq[h] + d), acc[h]);
    }
    for (int h = 0; h < GH; ++h) {
        float r = _mm512_reduce_add_ps(acc[h]);
        for (int64_t dd = d; dd < DK; ++dd) r += GGML_CPU_FP16_TO_FP32(kp[dd]) * pq[h][dd];
        s[h] = r;
    }
}

// 16-wide AVX-512 FP32 exp(x) for online softmax (x <= 0; < 1.5e-7 rel err, hardware scalef underflow->0)
static inline __m512 fa_sp_exp_ps(__m512 x) {
    const __m512 x_clamp = _mm512_max_ps(x, _mm512_set1_ps(-103.972077f));
    const __m512 k = _mm512_roundscale_ps(_mm512_mul_ps(x_clamp, _mm512_set1_ps(1.44269504088896341f)),
                                          _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(k, _mm512_set1_ps(0.693359375f), x_clamp);
    r = _mm512_fnmadd_ps(k, _mm512_set1_ps(-2.12194440e-4f), r);
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), r);
    p = _mm512_add_ps(p, _mm512_set1_ps(1.0f));
    return _mm512_scalef_ps(p, k);
}

// VKQ[h] = VKQ[h]*ms[h] + sum_m w[h][m] * V[m]  for F16 V rows (each V row loaded/converted once).
// Unrolled 32 elements (1 full 64B cache line of F16) per strip so GH<=12 uses 24 ZMM accumulators with zero spills
// and halves scattered pointer visits over vrows[0..nv-1].
template <int GH>
static inline void fa_sp_vacc_f16(float * VKQ, int64_t DV, const char * const * vrows, const float * ms,
                                  const float (*w)[FA_SP_BLK], int nv) {
    int64_t d = 0;
    for (; d + 32 <= DV; d += 32) {
        __m512 a0[GH], a1[GH];
        for (int h = 0; h < GH; ++h) {
            const __m512 sc = _mm512_set1_ps(ms[h]);
            a0[h] = _mm512_mul_ps(_mm512_loadu_ps(VKQ + h*DV + d),      sc);
            a1[h] = _mm512_mul_ps(_mm512_loadu_ps(VKQ + h*DV + d + 16), sc);
        }
        for (int m = 0; m < nv; ++m) {
            const ggml_fp16_t * vp = (const ggml_fp16_t *) vrows[m] + d;
            const __m512 vf0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) vp));
            const __m512 vf1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (vp + 16)));
            for (int h = 0; h < GH; ++h) {
                const __m512 wh = _mm512_set1_ps(w[h][m]);
                a0[h] = _mm512_fmadd_ps(vf0, wh, a0[h]);
                a1[h] = _mm512_fmadd_ps(vf1, wh, a1[h]);
            }
        }
        for (int h = 0; h < GH; ++h) {
            _mm512_storeu_ps(VKQ + h*DV + d,      a0[h]);
            _mm512_storeu_ps(VKQ + h*DV + d + 16, a1[h]);
        }
    }
    for (; d + 16 <= DV; d += 16) {
        __m512 acc[GH];
        for (int h = 0; h < GH; ++h) acc[h] = _mm512_mul_ps(_mm512_loadu_ps(VKQ + h*DV + d), _mm512_set1_ps(ms[h]));
        for (int m = 0; m < nv; ++m) {
            const __m512 vf = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)((const ggml_fp16_t *) vrows[m] + d)));
            for (int h = 0; h < GH; ++h) acc[h] = _mm512_fmadd_ps(vf, _mm512_set1_ps(w[h][m]), acc[h]);
        }
        for (int h = 0; h < GH; ++h) _mm512_storeu_ps(VKQ + h*DV + d, acc[h]);
    }
    for (; d < DV; ++d) {
        for (int h = 0; h < GH; ++h) {
            float a = VKQ[h*DV + d] * ms[h];
            for (int m = 0; m < nv; ++m) a += w[h][m] * GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t *) vrows[m])[d]);
            VKQ[h*DV + d] = a;
        }
    }
}

// VKQ[h] = VKQ[h]*ms[h] + sum_m w[h][m] * V[m]  for Q8_0 V rows (DV % 32 == 0)
template <int GH>
static inline void fa_sp_vacc_q8(float * VKQ, int64_t DV, const char * const * vrows, const float * ms,
                                 const float (*w)[FA_SP_BLK], int nv) {
    const int64_t nb = DV / 32;
    for (int64_t b = 0; b < nb; ++b) {
        __m512 a0[GH], a1[GH];
        for (int h = 0; h < GH; ++h) {
            const __m512 sc = _mm512_set1_ps(ms[h]);
            a0[h] = _mm512_mul_ps(_mm512_loadu_ps(VKQ + h*DV + b*32),      sc);
            a1[h] = _mm512_mul_ps(_mm512_loadu_ps(VKQ + h*DV + b*32 + 16), sc);
        }
        for (int m = 0; m < nv; ++m) {
            if (m + 2 < nv) {
                __builtin_prefetch((const fa_sp_q8blk *) vrows[m + 2] + b, 0, 1);
            }
            const fa_sp_q8blk * vb = (const fa_sp_q8blk *) vrows[m] + b;
            const float dv = GGML_CPU_FP16_TO_FP32(vb->d);
            const __m512 i0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *) vb->qs)));
            const __m512 i1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *) (vb->qs + 16))));
            for (int h = 0; h < GH; ++h) {
                const __m512 sc = _mm512_set1_ps(w[h][m] * dv);
                a0[h] = _mm512_fmadd_ps(i0, sc, a0[h]);
                a1[h] = _mm512_fmadd_ps(i1, sc, a1[h]);
            }
        }
        for (int h = 0; h < GH; ++h) {
            _mm512_storeu_ps(VKQ + h*DV + b*32,      a0[h]);
            _mm512_storeu_ps(VKQ + h*DV + b*32 + 16, a1[h]);
        }
    }
}
#endif

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512VL__)
// scores of GH quantized query heads against one Q8_0 K row (each K block loaded once)
template <int GH>
static inline void fa_sp_scores_q8(const char * krow, const char * qq, size_t q_row_bytes, int64_t DK, float * s) {
    const fa_sp_q8blk * kb = (const fa_sp_q8blk *) krow;
    const int64_t nb = DK / 32;
    __m256 acc[GH];
    for (int h = 0; h < GH; ++h) acc[h] = _mm256_setzero_ps();
    for (int64_t b = 0; b < nb; ++b) {
        const __m256i k  = _mm256_loadu_si256((const __m256i *) kb[b].qs);
        const __m256i ak = _mm256_sign_epi8(k, k);
        const float   dk = GGML_CPU_FP16_TO_FP32(kb[b].d);
        for (int h = 0; h < GH; ++h) {
            const fa_sp_q8blk * qb = (const fa_sp_q8blk *) (qq + h*q_row_bytes) + b;
            const __m256i q   = _mm256_loadu_si256((const __m256i *) qb->qs);
            const __m256i sq  = _mm256_sign_epi8(q, k);
            const __m256i dot = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ak, sq);
            acc[h] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(dk * GGML_CPU_FP16_TO_FP32(qb->d)), acc[h]);
        }
    }
    for (int h = 0; h < GH; ++h) {
        __m128 lo = _mm256_castps256_ps128(acc[h]);
        __m128 hi = _mm256_extractf128_ps(acc[h], 1);
        lo = _mm_add_ps(lo, hi);
        lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
        lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
        s[h] = _mm_cvtss_f32(lo);
    }
}
#define FA_SP_HAVE_Q8_SCORES 1
#endif

#define FA_SP_DISPATCH(GHV, FN, ...) \
    switch (GHV) { \
        case 1:  FN<1>(__VA_ARGS__);  break; case 2:  FN<2>(__VA_ARGS__);  break; \
        case 3:  FN<3>(__VA_ARGS__);  break; case 4:  FN<4>(__VA_ARGS__);  break; \
        case 5:  FN<5>(__VA_ARGS__);  break; case 6:  FN<6>(__VA_ARGS__);  break; \
        case 7:  FN<7>(__VA_ARGS__);  break; case 8:  FN<8>(__VA_ARGS__);  break; \
        case 9:  FN<9>(__VA_ARGS__);  break; case 10: FN<10>(__VA_ARGS__); break; \
        case 11: FN<11>(__VA_ARGS__); break; default: FN<12>(__VA_ARGS__); break; }

// [Wave28C] Rebuild an elided QSA mask (src[3]) bit-exactly: mask = (top_k ? 0 : -inf) + base_mask, mirroring
// FILL(-inf) + SET_ROWS(FILL(0), top_k) + ADD(base_mask). Out-of-range/sentinel indices (-1, -2) are skipped
// (the graph path's SET_ROWS would assert on them). Unsupported layouts abort: never a silent read of garbage.
static void ggml_cpu_qsa_mask_materialize_if_elided(const ggml_compute_params * params, const ggml_tensor * dst) {
    ggml_tensor * mask = dst->src[3];
    if (mask == nullptr || (mask->flags & GGML_CPU_TFLAG_CONV_SKIP) == 0) {
        return;
    }
    const ggml_tensor * tk = dst->src[5];
    const ggml_tensor * bm = dst->src[6];
    if (tk == nullptr || bm == nullptr || tk->type != GGML_TYPE_I32 || bm->type != GGML_TYPE_F16 ||
        (mask->type != GGML_TYPE_F32 && mask->type != GGML_TYPE_F16) || mask->nb[0] != ggml_type_size(mask->type) ||
        tk->ne[1] != mask->ne[1] || tk->ne[2] != mask->ne[3] || bm->ne[0] != mask->ne[0]) {
        GGML_ABORT("[Wave28C] elided QSA mask cannot be materialised (layout mismatch)");
    }
    static std::atomic<long long> n_mat{0};
    if (params->ith == 0 && n_mat.fetch_add(1, std::memory_order_relaxed) == 0) {
        fprintf(stderr, "[GGML_CPU_QSA_MASK_ELIDE] sparse FA declined on elided mask: materialising (n_kv=%lld rows=%lld)\n",
            (long long) mask->ne[0], (long long) (mask->ne[1] * mask->ne[2] * mask->ne[3]));
    }
    const int64_t n_kv   = mask->ne[0];
    const int64_t n_topk = tk->ne[0];
    const int64_t nrows  = mask->ne[1] * mask->ne[2] * mask->ne[3];
    const bool    m_f32  = mask->type == GGML_TYPE_F32;
    for (int64_t r = params->ith; r < nrows; r += params->nth) {
        const int64_t i1 = r % mask->ne[1];
        const int64_t i2 = (r / mask->ne[1]) % mask->ne[2];
        const int64_t i3 = r / (mask->ne[1] * mask->ne[2]);
        char * mrow = (char *) mask->data + i1*mask->nb[1] + i2*mask->nb[2] + i3*mask->nb[3];
        const ggml_fp16_t * brow = (const ggml_fp16_t *) ((const char *) bm->data + (i1 % bm->ne[1])*bm->nb[1] +
            (i2 % bm->ne[2])*bm->nb[2] + (i3 % bm->ne[3])*bm->nb[3]);
        const int32_t * trow = (const int32_t *) ((const char *) tk->data + i1*tk->nb[1] + i3*tk->nb[2]);
        // FILL(-inf) + ADD(base): -inf + b == -inf for every finite/-inf b (base mask never holds +inf/NaN)
        if (m_f32) {
            float * m = (float *) mrow;
            for (int64_t c = 0; c < n_kv; ++c) m[c] = -INFINITY;
            for (int64_t t = 0; t < n_topk; ++t) {
                const int32_t ic = trow[t];
                if (ic >= 0 && ic < n_kv) m[ic] = 0.0f + GGML_CPU_FP16_TO_FP32(brow[ic]);
            }
        } else {
            ggml_fp16_t * m = (ggml_fp16_t *) mrow;
            const ggml_fp16_t ninf = GGML_CPU_FP32_TO_FP16(-INFINITY);
            for (int64_t c = 0; c < n_kv; ++c) m[c] = ninf;
            for (int64_t t = 0; t < n_topk; ++t) {
                const int32_t ic = trow[t];
                if (ic >= 0 && ic < n_kv) m[ic] = GGML_CPU_FP32_TO_FP16(0.0f + GGML_CPU_FP16_TO_FP32(brow[ic]));
            }
        }
    }
    ggml_barrier(params->threadpool);
}

static bool ggml_cpu_try_flash_attn_ext_sparse_topk(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    if (params->use_ref || !ggml_cpu_fa_sparse_topk_enabled()) {
        return false;
    }
    const ggml_tensor * q         = dst->src[0];
    const ggml_tensor * k         = dst->src[1];
    const ggml_tensor * v         = dst->src[2];
    const ggml_tensor * mask      = dst->src[3];
    const ggml_tensor * sinks     = dst->src[4];
    const ggml_tensor * tk        = dst->src[5];
    const ggml_tensor * base_mask = dst->src[6];

    if (tk == nullptr || base_mask == nullptr || mask == nullptr) {
        return false;
    }
    if (q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
        base_mask->type != GGML_TYPE_F16 || tk->type != GGML_TYPE_I32 || tk->nb[0] != sizeof(int32_t) ||
        q->nb[0] != sizeof(float) || base_mask->nb[0] != sizeof(ggml_fp16_t)) {
        return false;
    }

    float scale = 1.0f, max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    GGML_TENSOR_LOCALS(int64_t, neq, q,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q,   nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k,   nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbv, v,   nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst, nb)

    const int64_t n_top_k = tk->ne[0];
    if (n_top_k <= 0 || n_top_k >= nek1 || n_top_k > FA_SP_MAX_TOPK || tk->ne[1] != neq1 || tk->ne[2] != neq3 ||
        (neq1 * neq3 > FA_SP_MAX_ROWS && !ggml_cpu_fa_sp_prefill_enabled()) || neq2 % nek2 != 0 || neq2 % nev2 != 0 || neq3 % nek3 != 0 || neq3 % nev3 != 0) {
        return false;
    }

    const int64_t DK = nek0;
    const int64_t DV = nev0;
    const int64_t rk2 = neq2 / nek2;
    const int64_t rk3 = neq3 / nek3;
    const int64_t rv2 = neq2 / nev2;
    const int64_t rv3 = neq3 / nev3;

    ggml_type         const k_vec_dot_type = ggml_get_type_traits_cpu(k->type)->vec_dot_type;
    ggml_from_float_t const q_to_vec_dot   = ggml_get_type_traits_cpu(k_vec_dot_type)->from_float;
    ggml_vec_dot_t    const kq_vec_dot     = ggml_get_type_traits_cpu(k->type)->vec_dot;
    ggml_to_float_t   const v_to_float     = ggml_get_type_traits(v->type)->to_float;
    const bool k_f16 = k->type == GGML_TYPE_F16;
    if ((!k_f16 && (!q_to_vec_dot || !kq_vec_dot)) || (v->type != GGML_TYPE_F32 && !v_to_float)) {
        return false;
    }

    const int ith = params->ith;
    const int nth = params->nth;
    const int64_t rows_all = neq1 * neq3;
    const bool    tiled    = rows_all > FA_SP_MAX_ROWS;

    // [Wave28B] uniform decline on the overflow sentinel BEFORE any tile writes dst (identical on every thread)
    if (tiled) {
        for (int64_t r = 0; r < rows_all; ++r) {
            const int32_t * raw = (const int32_t *) ((const char *) tk->data + (r % neq1)*tk->nb[1] + (r / neq1)*tk->nb[2]);
            if (raw[0] == -2) {
                return false;
            }
        }
    }

    // ---- GQA grouping (row-count independent) ----
    const bool grouped = rk2 == rv2 && nek2 == nev2 && nek3 == nev3 && rk2 > 1 && base_mask->ne[2] == 1;
    const int64_t strip     = grouped ? (rk2 <= FA_SP_MAXGH ? rk2 : 8) : 1;
    const int64_t n_strips  = grouped ? (rk2 + strip - 1) / strip : 1;
    const int64_t blk_per_row = grouped ? nek2 * n_strips : neq2;
    const int64_t GHmax     = strip;

    const size_t q_row_bytes = k_f16 ? 0 : ggml_row_size(k_vec_dot_type, DK);
    const size_t q_row_f32   = (q_row_bytes + sizeof(float) - 1) / sizeof(float);
    const int64_t tstride    = GHmax*DV + DV + GHmax*q_row_f32 + CACHE_LINE_SIZE_F32;
    const int64_t partial_size = 2 + DV;
    const size_t base_bytes = (size_t) nth * tstride * sizeof(float);

    // [Wave28B] tile height: <= 64 rows, shrunk until base + worst-case sort scratch fits the existing wsize
    // (zero extra workspace; ggml-cpu.c untouched). Tiled tiles never split KV: 64 rows * blk_per_row >= nth.
    int64_t tile_rows = rows_all;
    if (tiled) {
        tile_rows = FA_SP_MAX_ROWS;
        while (tile_rows >= 1 && base_bytes + (size_t) tile_rows * (n_top_k + 1) * sizeof(int32_t) > params->wsize) {
            tile_rows /= 2;
        }
        if (tile_rows < 1) {
            return false;
        }
    }

    float * wbase = (float *) params->wdata;
    float * partials_base = wbase + nth * tstride;
    float * VKQ   = wbase + ith * tstride;           // [GHmax][DV]
    float * V32   = VKQ + GHmax*DV;
    char  * Q_q   = (char *) (V32 + DV);             // [GHmax][q_row_bytes]

    for (int64_t rt0 = 0; rt0 < rows_all; rt0 += tile_rows) {
    const int64_t rows = std::min<int64_t>(tile_rows, rows_all - rt0);
    const int64_t nr   = rows * neq2;

    // ---- decline on overflow sentinel / classify pre-sorted rows (identical decision on every thread) ----
    const int32_t * row_ptr[FA_SP_MAX_ROWS];
    int64_t         row_len[FA_SP_MAX_ROWS];
    bool            need_sort = false;
    for (int64_t rr = 0; rr < rows; ++rr) {
        {
            const int64_t iq1 = (rt0 + rr) % neq1;
            const int64_t iq3 = (rt0 + rr) / neq1;
            const int32_t * raw = (const int32_t *) ((const char *) tk->data + iq1*tk->nb[1] + iq3*tk->nb[2]);
            if (raw[0] == -2) {
                return false;
            }
            const int64_t r = rr;
            int64_t cnt = 0;
            bool sorted = true;
            int32_t prev = -1;
            while (cnt < n_top_k && raw[cnt] != -1) {
                const int32_t ic = raw[cnt];
                if ((uint32_t) ic >= (uint32_t) nek1 || ic <= prev) { sorted = false; break; }
                prev = ic;
                ++cnt;
            }
            if (sorted) {
                for (int64_t t = cnt; t < n_top_k; ++t) {
                    if (raw[t] != -1) { sorted = false; break; }
                }
            }
            row_ptr[r] = raw;
            row_len[r] = cnt;
            need_sort |= !sorted;
        }
    }

    const int64_t n_groups  = rows * blk_per_row;

    const size_t tail_bytes = need_sort ? (size_t) rows * (n_top_k + 1) * sizeof(int32_t) : 0;
    if (base_bytes + tail_bytes > params->wsize) {
        return false; // non-tiled only: tiled tile_rows was sized above so this cannot fire mid-loop
    }

    int64_t n_splits = 1;
    if (!tiled && n_groups < nth && n_top_k >= 128) {
        int64_t cand = std::min<int64_t>(nth / n_groups, 64);
        while (cand >= 2 && base_bytes + (size_t) nr * cand * partial_size * sizeof(float) + tail_bytes > params->wsize) {
            --cand;
        }
        if (cand >= 2) {
            n_splits = cand;
        }
    }

    if (ith == 0) {
        static std::atomic<int> n_log{0};
        if (n_log.fetch_add(1, std::memory_order_relaxed) == 0) {
            fprintf(stderr, "[GGML_CPU_FA_SPARSE_TOPK] engaged (n_top_k=%lld / n_kv=%lld, nr=%lld, groups=%lld x GH<=%lld, splits=%lld, sort=%d, k_type=%d, v_type=%d)\n",
                (long long) n_top_k, (long long) nek1, (long long) nr, (long long) n_groups, (long long) GHmax,
                (long long) n_splits, (int) need_sort, (int) k->type, (int) v->type);
        }
        static std::atomic<int> n_log_t{0};
        if (tiled && n_log_t.fetch_add(1, std::memory_order_relaxed) == 0) {
            fprintf(stderr, "[GGML_CPU_FA_SP_PREFILL] tiled (rows=%lld, tile_rows=%lld, n_tiles=%lld)\n",
                (long long) rows_all, (long long) tile_rows, (long long) ((rows_all + tile_rows - 1) / tile_rows));
        }
    }

    int32_t * tail = (int32_t *) (partials_base + (n_splits > 1 ? nr * n_splits * partial_size : 0));

    if (need_sort) {
        int32_t * lens = tail + rows * n_top_k;
        for (int64_t r = ith; r < rows; r += nth) {
            const int32_t * raw = row_ptr[r];
            int32_t * buf = tail + r * n_top_k;
            int64_t cnt = 0;
            if (nek1 <= 131072) {
                // L1-resident bitset sort + deduplicate (~20x faster than std::sort + std::unique at d32k/d64k)
                constexpr int64_t MAX_WORDS = 131072 / 64;
                const int64_t nwords = (nek1 + 63) >> 6;
                uint64_t bits[MAX_WORDS];
                memset(bits, 0, (size_t) nwords * sizeof(uint64_t));
                for (int64_t t = 0; t < n_top_k; ++t) {
                    const uint32_t ic = (uint32_t) raw[t];
                    if (ic < (uint32_t) nek1) {
                        bits[ic >> 6] |= (UINT64_C(1) << (ic & 63));
                    }
                }
                for (int64_t w = 0; w < nwords; ++w) {
                    uint64_t mask = bits[w];
                    const int32_t base = (int32_t) (w << 6);
                    while (mask) {
                        buf[cnt++] = base + __builtin_ctzll(mask);
                        mask &= mask - 1;
                    }
                }
            } else {
                for (int64_t t = 0; t < n_top_k; ++t) {
                    const int32_t ic = raw[t];
                    if ((uint32_t) ic < (uint32_t) nek1) buf[cnt++] = ic;
                }
                std::sort(buf, buf + cnt);
                cnt = std::unique(buf, buf + cnt) - buf;
            }
            lens[r] = (int32_t) cnt;
        }
        ggml_barrier(params->threadpool);
        for (int64_t r = 0; r < rows; ++r) {
            row_ptr[r] = tail + r * n_top_k;
            row_len[r] = lens[r];
        }
    }

    auto run_group = [&](int64_t g, int64_t sp_idx, int64_t sp_cnt, float * Mh, float * Sh,
                         int64_t & o_iq1, int64_t & o_iq2, int64_t & o_iq3, int & o_gh) {
        const int64_t blk = g % blk_per_row;
        const int64_t rl  = g / blk_per_row;         // tile-local row
        const int64_t r0  = rt0 + rl;                // global row
        const int64_t iq1 = r0 % neq1;
        const int64_t iq3 = r0 / neq1;
        int64_t iq2b; int GH;
        if (grouped) {
            const int64_t ik2g = blk / n_strips;
            const int64_t s    = blk % n_strips;
            iq2b = ik2g*rk2 + s*strip;
            GH   = (int) std::min<int64_t>(strip, rk2 - s*strip);
        } else {
            iq2b = blk;
            GH   = 1;
        }
        o_iq1 = iq1; o_iq2 = iq2b; o_iq3 = iq3; o_gh = GH;

        const int64_t ik3 = iq3 / rk3;
        const int64_t iv3 = iq3 / rv3;
        const int64_t ik2 = iq2b / rk2;
        const int64_t iv2 = iq2b / rv2;

        const float * pq[FA_SP_MAXGH];
        for (int h = 0; h < GH; ++h) {
            pq[h] = (const float *) ((const char *) q->data + iq1*nbq1 + (iq2b + h)*nbq2 + iq3*nbq3);
            if (!k_f16) {
                q_to_vec_dot(pq[h], Q_q + h*q_row_bytes, DK);
            }
        }

        const int32_t * tk_row = row_ptr[rl];
        const int64_t   tk_len = row_len[rl];
        const int64_t   t0     = (tk_len * sp_idx) / sp_cnt;
        const int64_t   t1     = (tk_len * (sp_idx + 1)) / sp_cnt;

        // Wave10: read base_mask (src[6]) directly so the dead QSA FILL/SET_ROWS/ADD mask chain can be elided.
        const ggml_fp16_t * mp = (const ggml_fp16_t *) ((const char *) base_mask->data +
            iq1*base_mask->nb[1] + (iq2b % base_mask->ne[2])*base_mask->nb[2] + (iq3 % base_mask->ne[3])*base_mask->nb[3]);

        const char * k_base = (const char *) k->data + ik2*nbk2 + ik3*nbk3;
        const char * v_base = (const char *) v->data + iv2*nbv2 + iv3*nbv3;

        memset(VKQ, 0, (size_t) GH * DV * sizeof(float));
        for (int h = 0; h < GH; ++h) { Mh[h] = -INFINITY; Sh[h] = 0.0f; }

        float        mv_[FA_SP_BLK];
        float        scores[FA_SP_MAXGH][FA_SP_BLK];
        float        weights[FA_SP_MAXGH][FA_SP_BLK];
        const char * vrows[FA_SP_BLK];
        const char * krows[FA_SP_BLK];

        const bool v_f16 = v->type == GGML_TYPE_F16;
        const bool v_q8  = v->type == GGML_TYPE_Q8_0 && DV % 32 == 0;
        const bool k_q8  = k->type == GGML_TYPE_Q8_0 && DK % 32 == 0;
        GGML_UNUSED(v_f16); GGML_UNUSED(v_q8); GGML_UNUSED(k_q8);

        for (int64_t tb = t0; tb < t1; tb += FA_SP_BLK) {
            const int64_t tend = std::min<int64_t>(tb + FA_SP_BLK, t1);
            int nv = 0;
            for (int64_t t = tb; t < tend; ++t) {
                if (t + 4 < tend) {
                    const int32_t pic = tk_row[t + 4];
                    __builtin_prefetch(k_base + (int64_t) pic * nbk1, 0, 1);
                    __builtin_prefetch(v_base + (int64_t) pic * nbv1, 0, 1);
                }
                const int32_t ic = tk_row[t];
                if ((uint32_t) ic >= (uint32_t) nek1) {
                    continue;
                }
                uint16_t mh;
                memcpy(&mh, mp + ic, sizeof(mh));
                if (mh == 0xFC00u) {
                    continue;
                }
                const float mv = (mh == 0x0000u) ? 0.0f : GGML_CPU_FP16_TO_FP32(mp[ic]);
                if (mv == -INFINITY) {
                    continue;
                }
                mv_[nv]    = mv;
                krows[nv]  = k_base + (int64_t) ic * nbk1;
                vrows[nv]  = v_base + (int64_t) ic * nbv1;
                ++nv;
            }
            if (nv == 0) {
                continue;
            }

            // ---- scores[h][m] ----
            for (int m = 0; m < nv; ++m) {
                float s[FA_SP_MAXGH];
                bool done = false;
#if defined(__AVX512F__)
                if (k_f16) {
                    FA_SP_DISPATCH(GH, fa_sp_scores_f16, krows[m], pq, DK, s);
                    done = true;
                }
#endif
#if defined(FA_SP_HAVE_Q8_SCORES)
                if (!done && k_q8) {
                    FA_SP_DISPATCH(GH, fa_sp_scores_q8, krows[m], Q_q, q_row_bytes, DK, s);
                    done = true;
                }
#endif
                if (!done) {
                    for (int h = 0; h < GH; ++h) {
                        if (k_f16) {
                            const ggml_fp16_t * kp = (const ggml_fp16_t *) krows[m];
                            float a = 0.0f;
                            for (int64_t d = 0; d < DK; ++d) a += GGML_CPU_FP16_TO_FP32(kp[d]) * pq[h][d];
                            s[h] = a;
                        } else {
                            kq_vec_dot(DK, &s[h], 0, krows[m], 0, Q_q + h*q_row_bytes, 0, 1);
                        }
                    }
                }
                for (int h = 0; h < GH; ++h) {
                    scores[h][m] = s[h] * scale + mv_[m];
                }
            }

            // ---- online softmax per head ----
            float ms[FA_SP_MAXGH];
            for (int h = 0; h < GH; ++h) {
                float bmax = -INFINITY;
                for (int m = 0; m < nv; ++m) bmax = std::max(bmax, scores[h][m]);
                const float Mnew = fmaxf(Mh[h], bmax);
                ms[h] = (Mh[h] == -INFINITY) ? 0.0f : expf(Mh[h] - Mnew);
                Mh[h] = Mnew;
                float bsum = 0.0f;
                int m = 0;
#if defined(__AVX512F__)
                const __m512 vMnew = _mm512_set1_ps(Mnew);
                __m512 vsum = _mm512_setzero_ps();
                for (; m + 16 <= nv; m += 16) {
                    const __m512 vw = fa_sp_exp_ps(_mm512_sub_ps(_mm512_loadu_ps(scores[h] + m), vMnew));
                    _mm512_storeu_ps(weights[h] + m, vw);
                    vsum = _mm512_add_ps(vsum, vw);
                }
                bsum = _mm512_reduce_add_ps(vsum);
#endif
                for (; m < nv; ++m) {
                    const float w = expf(scores[h][m] - Mnew);
                    weights[h][m] = w;
                    bsum += w;
                }
                Sh[h] = Sh[h] * ms[h] + bsum;
            }

            // ---- V accumulation ----
            bool vdone = false;
#if defined(__AVX512F__)
            if (v_f16) {
                FA_SP_DISPATCH(GH, fa_sp_vacc_f16, VKQ, DV, vrows, ms, weights, nv);
                vdone = true;
            } else if (v_q8) {
                FA_SP_DISPATCH(GH, fa_sp_vacc_q8, VKQ, DV, vrows, ms, weights, nv);
                vdone = true;
            }
#endif
            if (!vdone) {
                for (int h = 0; h < GH; ++h) {
                    if (ms[h] != 1.0f) {
                        ggml_vec_scale_f32(DV, VKQ + h*DV, ms[h]);
                    }
                }
                for (int m = 0; m < nv; ++m) {
                    const float * vf = (const float *) vrows[m];
                    if (v->type != GGML_TYPE_F32) {
                        v_to_float(vrows[m], V32, DV);
                        vf = V32;
                    }
                    for (int h = 0; h < GH; ++h) {
                        ggml_vec_mad_f32(DV, VKQ + h*DV, vf, weights[h][m]);
                    }
                }
            }
        }
    };

    auto write_out = [&](int64_t iq1, int64_t iq2, int64_t iq3, float M, float S, float * vkq) {
        if (sinks) {
            const float s = ((const float *) sinks->data)[iq2];
            float ms = 1.0f, vs = 1.0f;
            if (s > M) {
                ms = (M == -INFINITY) ? 0.0f : expf(M - s);
                ggml_vec_scale_f32(DV, vkq, ms);
            } else {
                vs = expf(s - M);
            }
            S = S * ms + vs;
        }
        const float S_inv = S == 0.0f ? 0.0f : 1.0f / S;
        ggml_vec_scale_f32(DV, vkq, S_inv);
        memcpy((char *) dst->data + (iq3*ne2*ne1 + iq2 + iq1*ne1)*nb1, vkq, nb1);
    };

    if (n_splits == 1) {
        const int64_t g0 = (n_groups * ith) / nth;
        const int64_t g1 = (n_groups * (ith + 1)) / nth;
        for (int64_t g = g0; g < g1; ++g) {
            float Mh[FA_SP_MAXGH], Sh[FA_SP_MAXGH];
            int64_t iq1, iq2, iq3; int GH;
            run_group(g, 0, 1, Mh, Sh, iq1, iq2, iq3, GH);
            for (int h = 0; h < GH; ++h) {
                write_out(iq1, iq2 + h, iq3, Mh[h], Sh[h], VKQ + h*DV);
            }
        }
    } else {
        if (ith < n_groups * n_splits) {
            const int64_t g  = ith / n_splits;
            const int64_t sp = ith % n_splits;
            float Mh[FA_SP_MAXGH], Sh[FA_SP_MAXGH];
            int64_t iq1, iq2, iq3; int GH;
            run_group(g, sp, n_splits, Mh, Sh, iq1, iq2, iq3, GH);
            for (int h = 0; h < GH; ++h) {
                const int64_t ir = (iq3*neq1 + iq1)*neq2 + iq2 + h;
                float * p = partials_base + (ir * n_splits + sp) * partial_size;
                p[0] = Mh[h];
                p[1] = Sh[h];
                memcpy(p + 2, VKQ + h*DV, DV * sizeof(float));
            }
        }
        ggml_barrier(params->threadpool);
        for (int64_t ir = ith; ir < nr; ir += nth) {
            float M_final = -INFINITY;
            for (int64_t sp = 0; sp < n_splits; ++sp) {
                const float * p = partials_base + (ir * n_splits + sp) * partial_size;
                if (p[1] > 0.0f && p[0] > M_final) {
                    M_final = p[0];
                }
            }
            memset(VKQ, 0, DV * sizeof(float));
            float S_final = 0.0f;
            for (int64_t sp = 0; sp < n_splits; ++sp) {
                const float * p = partials_base + (ir * n_splits + sp) * partial_size;
                if (p[1] > 0.0f) {
                    const float sc = expf(p[0] - M_final);
                    S_final += p[1] * sc;
                    ggml_vec_mad_f32(DV, VKQ, p + 2, sc);
                }
            }
            const int64_t iq2 = ir % neq2;
            const int64_t iq1 = (ir / neq2) % neq1;
            const int64_t iq3 = ir / (neq2 * neq1);
            write_out(iq1, iq2, iq3, M_final, S_final, VKQ);
        }
    }
    // [Wave28B] the sort tail is reused by the next tile: no thread may overwrite it while others still read it
    if (need_sort && rt0 + tile_rows < rows_all) {
        ggml_barrier(params->threadpool);
    }
    } // tile loop
    return true;
}

#if defined(__AVX512F__) && defined(__F16C__)
// DS41F #35h: AVX-512 8-head-grouped MQA/GQA-8+ FlashAttention for F16 KV, DK=512, DV=512.
// Shares each F16 K load + cvtph across 8 query heads and each F16 V load + cvtph across 8 query heads
// (16 ZMM accumulators per 32-dim strip, zero spills), scans the shared mask once per 8 heads,
// and balances (head_group, active_kv_split) evenly across all threads. Default ON (GGML_FA_MQA512=0 disables).
static bool ggml_cpu_try_flash_attn_ext_mqa512_f16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    static const bool enabled = []() {
        const char * e = getenv("GGML_FA_MQA512");
        return (e == nullptr || *e == '\0') ? true : (atoi(e) != 0);
    }();
    if (!enabled || params->use_ref) {
        return false;
    }

    static const bool k2tile = []() {
        const char * e = getenv("GGML_CPU_MQA512_K2TILE");
        return e != nullptr && strcmp(e, "1") == 0;
    }();

#if defined(FA_SP_HAVE_Q8_SCORES)
    static const bool q8_k2tile = []() {
        const char * e = getenv("GGML_CPU_MQA512_Q8_K2TILE");
        return e != nullptr && strcmp(e, "1") == 0;
    }();
#endif

    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    const ggml_tensor * k1    = dst->src[7];
    const ggml_tensor * m1    = dst->src[8];

    const bool is_f16 = (k->type == GGML_TYPE_F16  && v->type == GGML_TYPE_F16);
#if defined(FA_SP_HAVE_Q8_SCORES)
    const bool is_q8  = (k->type == GGML_TYPE_Q8_0 && v->type == GGML_TYPE_Q8_0);
#else
    const bool is_q8  = false;
#endif
    if (q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || (!is_f16 && !is_q8)) {
        return false;
    }
    if (k->ne[0] != 512 || v->ne[0] != 512 || k->ne[1] <= 0 || q->ne[1] < 1 || q->ne[1] > 32) {
        return false;
    }
    if (q->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
        k->nb[0] != ggml_type_size(k->type) || v->nb[0] != ggml_type_size(v->type)) {
        return false;
    }
    if (mask != nullptr && (mask->type != GGML_TYPE_F16 || mask->nb[0] != sizeof(ggml_fp16_t) ||
            mask->ne[0] < k->ne[1] || mask->ne[2] != 1)) {
        return false;
    }
    if (sinks != nullptr && (sinks->type != GGML_TYPE_F32 || ggml_nelements(sinks) < q->ne[2])) {
        return false;
    }
    if ((k1 != nullptr) != (m1 != nullptr)) {
        return false;
    }
    if (k1 != nullptr) {
        const int64_t nt_tot = q->ne[1] * q->ne[3];
        if (k != v || k1->type != k->type || k1->ne[0] != 512 || k1->ne[1] <= 0 ||
            k1->ne[2] != k->ne[2] || k1->ne[3] != nt_tot || k1->nb[0] != k->nb[0] ||
            m1->type != GGML_TYPE_F16 || m1->nb[0] != sizeof(ggml_fp16_t) ||
            m1->ne[0] < k1->ne[1] || m1->ne[1] != nt_tot) {
            return false;
        }
    }

    float scale = 1.0f, max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f) {
        return false;
    }
    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    GGML_TENSOR_LOCALS(int64_t, neq, q,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q,   nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k,   nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbv, v,   nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst, nb)

    const int64_t rk2 = neq2 / nek2;
    const int64_t rk3 = neq3 / nek3;
    const int64_t rv2 = neq2 / nev2;
    const int64_t rv3 = neq3 / nev3;
    if (rk2 < 8 || (rk2 % 8) != 0 || rk2 != rv2 || rk3 != rv3 || (neq2 % 8) != 0) {
        return false;
    }

    const int ith = params->ith;
    const int nth = params->nth;
    const int64_t ng_head  = neq2 / 8;
    const int64_t n_groups = neq3 * neq1 * ng_head;
    constexpr int64_t DV = 512;
    constexpr int64_t PARTIAL_STRIDE = 2 + DV;

    const int64_t n1    = k1 ? k1->ne[1] : 0;
    const int64_t n_tot = nek1 + n1;
    int64_t n_splits = 1;
    if (n_groups < nth && n_tot >= 256) {
        // Use ceil(nth / n_groups) so nt = 2..11 on 48T/96T engages all cores (fallback to floor if scratch is tight)
        // OPT-7 (default OFF): GGML_CPU_FA_KV_SPLIT64=1 allows 64-row KV splits (cap 32) instead of 128 (cap 16)
        // so sparse decode/verify (n_tot = 128 + 512 = 640) fills 48T/96T: nt=1 -> 6 splits @48T, 10 @96T.
        // Changes the partial-merge grouping -> deterministic for fixed nth but NOT bit-identical to SPLIT64=0.
        static const bool kv_split64 = []() {
            const char * e = getenv("GGML_CPU_FA_KV_SPLIT64");
            return e != nullptr && atoi(e) != 0;
        }();
        const int64_t max_sp = kv_split64 ? std::min<int64_t>(32, (n_tot + 63) / 64)
                                          : std::min<int64_t>(16, (n_tot + 127) / 128);
        int64_t cand = std::min<int64_t>((nth + n_groups - 1) / n_groups, max_sp);
        size_t  need = (size_t) (n_groups * 8 * cand * PARTIAL_STRIDE) * sizeof(float);
        if (cand >= 2 && need > params->wsize) {
            cand = std::min<int64_t>(nth / n_groups, max_sp);
            need = (size_t) (n_groups * 8 * cand * PARTIAL_STRIDE) * sizeof(float);
        }
        if (cand >= 2 && need <= params->wsize) {
            n_splits = cand;
        }
    }

    auto find_active_span = [&](const ggml_fp16_t * mp, int64_t n_kv, int64_t & lo_out, int64_t & hi_out) {
        if (mp == nullptr) {
            lo_out = 0;
            hi_out = n_kv;
            return;
        }
        int64_t hi = n_kv;
        while (hi >= 64 && ggml_fa_mask_run_is_neginf(mp + hi - 64, 64)) {
            hi -= 64;
        }
        while (hi > 0) {
            uint16_t mh;
            memcpy(&mh, mp + hi - 1, sizeof(mh));
            if (mh != 0xFC00u) break;
            --hi;
        }
        int64_t lo = 0;
        while (lo + 64 <= hi && ggml_fa_mask_run_is_neginf(mp + lo, 64)) {
            lo += 64;
        }
        while (lo < hi) {
            uint16_t mh;
            memcpy(&mh, mp + lo, sizeof(mh));
            if (mh != 0xFC00u) break;
            ++lo;
        }
        lo_out = lo;
        hi_out = hi;
    };

    auto run_group_range = [&](int64_t g, int64_t sp, int64_t nsp,
                               float acc[8][512], float M[8], float S[8]) {
        const int64_t iq3 = g / (neq1 * ng_head);
        const int64_t rem = g - iq3 * neq1 * ng_head;
        const int64_t iq1 = rem / ng_head;
        const int64_t hg  = rem - iq1 * ng_head;
        const int64_t h0  = hg * 8;

        const int64_t ik2 = h0 / rk2;
        const int64_t ik3 = iq3 / rk3;

        const ggml_fp16_t * mp = mask
            ? (const ggml_fp16_t *) ((const char *) mask->data +
                iq1 * mask->nb[1] + (iq3 % mask->ne[3]) * mask->nb[3])
            : nullptr;

        const int64_t tok_idx = iq3 * neq1 + iq1;
        const ggml_fp16_t * mp1 = m1
            ? (const ggml_fp16_t *) ((const char *) m1->data + tok_idx * m1->nb[1])
            : nullptr;

        int64_t lo0 = 0, hi0 = nek1;
        find_active_span(mp, nek1, lo0, hi0);
        int64_t lo1 = 0, hi1 = 0;
        if (k1 != nullptr) {
            find_active_span(mp1, n1, lo1, hi1);
        }
        const int64_t span0 = hi0 - lo0;
        const int64_t span1 = hi1 - lo1;
        const int64_t span  = span0 + span1;
        const int64_t a_start  = (span * sp) / nsp;
        const int64_t a_end    = (span * (sp + 1)) / nsp;
        const int64_t s0_start = lo0 + std::min<int64_t>(a_start, span0);
        const int64_t s0_end   = lo0 + std::min<int64_t>(a_end,   span0);
        const int64_t s1_start = lo1 + std::max<int64_t>(0, a_start - span0);
        const int64_t s1_end   = lo1 + std::max<int64_t>(0, a_end   - span0);

        for (int h = 0; h < 8; ++h) {
            M[h] = -INFINITY;
            S[h] = 0.0f;
            memset(acc[h], 0, 512 * sizeof(float));
        }
        if (s0_start >= s0_end && s1_start >= s1_end) {
            return;
        }

        const float * pq[8];
        for (int h = 0; h < 8; ++h) {
            pq[h] = (const float *) ((const char *) q->data + iq1 * nbq1 + (h0 + h) * nbq2 + iq3 * nbq3);
        }

        const char * k_base = (const char *) k->data + ik2 * nbk2 + ik3 * nbk3;
        const char * v_base = (const char *) v->data + ik2 * nbv2 + ik3 * nbv3;

        constexpr int BLK = 32;
        float        mv_buf[BLK];
        const char * krows[BLK];
        const char * vrows[BLK];
        float        scores[8][BLK];
        float        weights[8][BLK];

#if defined(FA_SP_HAVE_Q8_SCORES)
        // Wave11+15A: pre-pack 8 Q8_0 query heads once per group into 64B-aligned qs + pre-packed
        // 512-bit ZMM paired-block scale vectors (qq_d_v) & int32 -16*sum(q) seed vectors (qq_seed_v)
        // (eliminates 64x/row seed broadcast+insert and 64x/row scale broadcast+blend in inner K loop).
        alignas(64) int8_t  qq_qs[8][512];
        alignas(64) __m512  qq_d_v[8][8];
        alignas(64) __m512i qq_seed_v[8][8];
        if (is_q8) {
            alignas(64) fa_sp_q8blk qq_tmp[16];
            const auto from_float = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
            const __m256i ones256 = _mm256_set1_epi8(1);
            const __m256i zero256 = _mm256_setzero_si256();
            for (int h = 0; h < 8; ++h) {
                from_float(pq[h], qq_tmp, 512);
                float   hd[16];
                int32_t hs[16];
                for (int b = 0; b < 16; ++b) {
                    const __m256i qv = _mm256_loadu_si256((const __m256i *) qq_tmp[b].qs);
                    _mm256_store_si256((__m256i *) (qq_qs[h] + b * 32), qv);
                    hd[b] = GGML_CPU_FP16_TO_FP32(qq_tmp[b].d);
                    const __m256i s8 = _mm256_dpbusd_epi32(zero256, ones256, qv);
                    const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s8), _mm256_extracti128_si256(s8, 1));
                    const __m128i s2 = _mm_add_epi32(s4, _mm_unpackhi_epi64(s4, s4));
                    const int sum = _mm_cvtsi128_si32(s2) + _mm_extract_epi32(s2, 1);
                    hs[b] = -16 * sum;
                }
                for (int bp = 0; bp < 8; ++bp) {
                    qq_d_v[h][bp] = _mm512_mask_blend_ps(
                        0xFF00, _mm512_set1_ps(hd[2 * bp + 0]), _mm512_set1_ps(hd[2 * bp + 1]));
                    qq_seed_v[h][bp] = _mm512_inserti32x8(
                        _mm512_castsi256_si512(_mm256_set1_epi32(hs[2 * bp + 0])),
                        _mm256_set1_epi32(hs[2 * bp + 1]), 1);
                }
            }
        }
#endif

        auto run_segment = [&](const char * seg_k_base, const char * seg_v_base,
                               size_t seg_nbk1, size_t seg_nbv1,
                               const ggml_fp16_t * seg_mp,
                               int64_t seg_start, int64_t seg_end) {
        for (int64_t ic0 = seg_start; ic0 < seg_end; ic0 += BLK) {
            const int64_t ic1 = std::min<int64_t>(ic0 + BLK, seg_end);
            int nv = 0;
            for (int64_t ic = ic0; ic < ic1; ++ic) {
                if (seg_mp) {
                    if (ic + 32 <= ic1 && ggml_fa_mask_run_is_neginf(seg_mp + ic, 32)) {
                        ic += 31;
                        continue;
                    }
                    uint16_t mh;
                    memcpy(&mh, seg_mp + ic, sizeof(mh));
                    if (mh == 0xFC00u) {
                        continue;
                    }
                    const float mv = (mh == 0x0000u) ? 0.0f : GGML_CPU_FP16_TO_FP32(seg_mp[ic]);
                    if (mv == -INFINITY) {
                        continue;
                    }
                    mv_buf[nv] = mv;
                } else {
                    mv_buf[nv] = 0.0f;
                }
                krows[nv] = seg_k_base + ic * seg_nbk1;
                vrows[nv] = seg_v_base + ic * seg_nbv1;
                ++nv;
            }
            if (nv == 0) {
                continue;
            }

            // 1) Shared K load across all 8 query heads (F16 or Q8_0 512-bit AVX-512 VNNI)
            int m = 0;
            if (k2tile && is_f16) {
                for (; m + 1 < nv; m += 2) {
                    for (int r = 0; r < 2; ++r) {
                        if (m + r + 4 < nv) {
                            const char * pf = krows[m + r + 4];
                            for (int off = 0; off < 1024; off += 128) {
                                __builtin_prefetch(pf + off, 0, 1);
                            }
                        }
                    }
                    const ggml_fp16_t * kp0 = (const ggml_fp16_t *) krows[m];
                    const ggml_fp16_t * kp1 = (const ggml_fp16_t *) krows[m + 1];
                    __m512 s00 = _mm512_setzero_ps();
                    __m512 s01 = _mm512_setzero_ps();
                    __m512 s02 = _mm512_setzero_ps();
                    __m512 s03 = _mm512_setzero_ps();
                    __m512 s04 = _mm512_setzero_ps();
                    __m512 s05 = _mm512_setzero_ps();
                    __m512 s06 = _mm512_setzero_ps();
                    __m512 s07 = _mm512_setzero_ps();
                    __m512 s10 = _mm512_setzero_ps();
                    __m512 s11 = _mm512_setzero_ps();
                    __m512 s12 = _mm512_setzero_ps();
                    __m512 s13 = _mm512_setzero_ps();
                    __m512 s14 = _mm512_setzero_ps();
                    __m512 s15 = _mm512_setzero_ps();
                    __m512 s16 = _mm512_setzero_ps();
                    __m512 s17 = _mm512_setzero_ps();
                    for (int d = 0; d < 512; d += 16) {
                        const __m512 k0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (kp0 + d)));
                        const __m512 k1v = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (kp1 + d)));
                        const __m512 q0 = _mm512_loadu_ps(pq[0] + d);
                        s00 = _mm512_fmadd_ps(k0, q0, s00);
                        s10 = _mm512_fmadd_ps(k1v, q0, s10);
                        const __m512 q1 = _mm512_loadu_ps(pq[1] + d);
                        s01 = _mm512_fmadd_ps(k0, q1, s01);
                        s11 = _mm512_fmadd_ps(k1v, q1, s11);
                        const __m512 q2 = _mm512_loadu_ps(pq[2] + d);
                        s02 = _mm512_fmadd_ps(k0, q2, s02);
                        s12 = _mm512_fmadd_ps(k1v, q2, s12);
                        const __m512 q3 = _mm512_loadu_ps(pq[3] + d);
                        s03 = _mm512_fmadd_ps(k0, q3, s03);
                        s13 = _mm512_fmadd_ps(k1v, q3, s13);
                        const __m512 q4 = _mm512_loadu_ps(pq[4] + d);
                        s04 = _mm512_fmadd_ps(k0, q4, s04);
                        s14 = _mm512_fmadd_ps(k1v, q4, s14);
                        const __m512 q5 = _mm512_loadu_ps(pq[5] + d);
                        s05 = _mm512_fmadd_ps(k0, q5, s05);
                        s15 = _mm512_fmadd_ps(k1v, q5, s15);
                        const __m512 q6 = _mm512_loadu_ps(pq[6] + d);
                        s06 = _mm512_fmadd_ps(k0, q6, s06);
                        s16 = _mm512_fmadd_ps(k1v, q6, s16);
                        const __m512 q7 = _mm512_loadu_ps(pq[7] + d);
                        s07 = _mm512_fmadd_ps(k0, q7, s07);
                        s17 = _mm512_fmadd_ps(k1v, q7, s17);
                    }
                    const __m256 a00 = _mm256_add_ps(_mm512_castps512_ps256(s00), _mm512_extractf32x8_ps(s00, 1));
                    const __m256 a01 = _mm256_add_ps(_mm512_castps512_ps256(s01), _mm512_extractf32x8_ps(s01, 1));
                    const __m256 a02 = _mm256_add_ps(_mm512_castps512_ps256(s02), _mm512_extractf32x8_ps(s02, 1));
                    const __m256 a03 = _mm256_add_ps(_mm512_castps512_ps256(s03), _mm512_extractf32x8_ps(s03, 1));
                    const __m256 a04 = _mm256_add_ps(_mm512_castps512_ps256(s04), _mm512_extractf32x8_ps(s04, 1));
                    const __m256 a05 = _mm256_add_ps(_mm512_castps512_ps256(s05), _mm512_extractf32x8_ps(s05, 1));
                    const __m256 a06 = _mm256_add_ps(_mm512_castps512_ps256(s06), _mm512_extractf32x8_ps(s06, 1));
                    const __m256 a07 = _mm256_add_ps(_mm512_castps512_ps256(s07), _mm512_extractf32x8_ps(s07, 1));
                    const __m256 q00123 = _mm256_hadd_ps(_mm256_hadd_ps(a00, a01), _mm256_hadd_ps(a02, a03));
                    const __m256 q04567 = _mm256_hadd_ps(_mm256_hadd_ps(a04, a05), _mm256_hadd_ps(a06, a07));
                    float dots0[8];
                    _mm_storeu_ps(dots0, _mm_add_ps(_mm256_castps256_ps128(q00123), _mm256_extractf128_ps(q00123, 1)));
                    _mm_storeu_ps(dots0 + 4, _mm_add_ps(_mm256_castps256_ps128(q04567), _mm256_extractf128_ps(q04567, 1)));
                    const __m256 a10 = _mm256_add_ps(_mm512_castps512_ps256(s10), _mm512_extractf32x8_ps(s10, 1));
                    const __m256 a11 = _mm256_add_ps(_mm512_castps512_ps256(s11), _mm512_extractf32x8_ps(s11, 1));
                    const __m256 a12 = _mm256_add_ps(_mm512_castps512_ps256(s12), _mm512_extractf32x8_ps(s12, 1));
                    const __m256 a13 = _mm256_add_ps(_mm512_castps512_ps256(s13), _mm512_extractf32x8_ps(s13, 1));
                    const __m256 a14 = _mm256_add_ps(_mm512_castps512_ps256(s14), _mm512_extractf32x8_ps(s14, 1));
                    const __m256 a15 = _mm256_add_ps(_mm512_castps512_ps256(s15), _mm512_extractf32x8_ps(s15, 1));
                    const __m256 a16 = _mm256_add_ps(_mm512_castps512_ps256(s16), _mm512_extractf32x8_ps(s16, 1));
                    const __m256 a17 = _mm256_add_ps(_mm512_castps512_ps256(s17), _mm512_extractf32x8_ps(s17, 1));
                    const __m256 q10123 = _mm256_hadd_ps(_mm256_hadd_ps(a10, a11), _mm256_hadd_ps(a12, a13));
                    const __m256 q14567 = _mm256_hadd_ps(_mm256_hadd_ps(a14, a15), _mm256_hadd_ps(a16, a17));
                    float dots1[8];
                    _mm_storeu_ps(dots1, _mm_add_ps(_mm256_castps256_ps128(q10123), _mm256_extractf128_ps(q10123, 1)));
                    _mm_storeu_ps(dots1 + 4, _mm_add_ps(_mm256_castps256_ps128(q14567), _mm256_extractf128_ps(q14567, 1)));
                    for (int h = 0; h < 8; ++h) {
                        if (logit_softcap != 0.0f) {
                            scores[h][m] = logit_softcap * tanhf(dots0[h] * scale) + mv_buf[m];
                            scores[h][m + 1] = logit_softcap * tanhf(dots1[h] * scale) + mv_buf[m + 1];
                        } else {
                            scores[h][m] = dots0[h] * scale + mv_buf[m];
                            scores[h][m + 1] = dots1[h] * scale + mv_buf[m + 1];
                        }
                    }
                }
            }
#if defined(FA_SP_HAVE_Q8_SCORES)
            if (q8_k2tile && is_q8) {
                for (; m + 1 < nv; m += 2) {
                    const fa_sp_q8blk * kb[2] = {
                        (const fa_sp_q8blk *) krows[m], (const fa_sp_q8blk *) krows[m + 1]
                    };
                    const __m512i v128 = _mm512_set1_epi8((char) 0x80);
                    __m512 s[2][8];
                    for (int r = 0; r < 2; ++r) {
                        for (int h = 0; h < 8; ++h) {
                            s[r][h] = _mm512_setzero_ps();
                        }
                    }
                    for (int bp = 0; bp < 8; ++bp) {
                        const int b = bp * 2;
                        __m512i uk[2];
                        __m512 dk[2];
                        for (int r = 0; r < 2; ++r) {
                            const __m512i kv = _mm512_inserti32x8(
                                _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) kb[r][b].qs)),
                                _mm256_loadu_si256((const __m256i *) kb[r][b + 1].qs), 1);
                            uk[r] = _mm512_xor_si512(kv, v128);
                            dk[r] = _mm512_mask_blend_ps(0xFF00,
                                _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(kb[r][b].d)),
                                _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(kb[r][b + 1].d)));
                        }
                        for (int h = 0; h < 8; ++h) {
                            const __m512i qv = _mm512_load_si512((const void *) (qq_qs[h] + b * 32));
                            const __m512i seed = qq_seed_v[h][bp];
                            const __m512 qd = qq_d_v[h][bp];
                            for (int r = 0; r < 2; ++r) {
                                const __m512i dot = _mm512_dpbusd_epi32(seed, uk[r], qv);
                                const __m512 sc = _mm512_mul_ps(dk[r], qd);
                                s[r][h] = _mm512_fmadd_ps(sc, _mm512_cvtepi32_ps(dot), s[r][h]);
                            }
                        }
                    }
                    float dots[2][8];
                    for (int r = 0; r < 2; ++r) {
                        const __m256 a0 = _mm256_add_ps(_mm512_castps512_ps256(s[r][0]), _mm512_extractf32x8_ps(s[r][0], 1));
                        const __m256 a1 = _mm256_add_ps(_mm512_castps512_ps256(s[r][1]), _mm512_extractf32x8_ps(s[r][1], 1));
                        const __m256 a2 = _mm256_add_ps(_mm512_castps512_ps256(s[r][2]), _mm512_extractf32x8_ps(s[r][2], 1));
                        const __m256 a3 = _mm256_add_ps(_mm512_castps512_ps256(s[r][3]), _mm512_extractf32x8_ps(s[r][3], 1));
                        const __m256 a4 = _mm256_add_ps(_mm512_castps512_ps256(s[r][4]), _mm512_extractf32x8_ps(s[r][4], 1));
                        const __m256 a5 = _mm256_add_ps(_mm512_castps512_ps256(s[r][5]), _mm512_extractf32x8_ps(s[r][5], 1));
                        const __m256 a6 = _mm256_add_ps(_mm512_castps512_ps256(s[r][6]), _mm512_extractf32x8_ps(s[r][6], 1));
                        const __m256 a7 = _mm256_add_ps(_mm512_castps512_ps256(s[r][7]), _mm512_extractf32x8_ps(s[r][7], 1));
                        const __m256 q0123 = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));
                        const __m256 q4567 = _mm256_hadd_ps(_mm256_hadd_ps(a4, a5), _mm256_hadd_ps(a6, a7));
                        _mm_storeu_ps(dots[r],     _mm_add_ps(_mm256_castps256_ps128(q0123), _mm256_extractf128_ps(q0123, 1)));
                        _mm_storeu_ps(dots[r] + 4, _mm_add_ps(_mm256_castps256_ps128(q4567), _mm256_extractf128_ps(q4567, 1)));
                    }
                    for (int h = 0; h < 8; ++h) {
                        for (int r = 0; r < 2; ++r) {
                            if (logit_softcap != 0.0f) {
                                scores[h][m + r] = logit_softcap * tanhf(dots[r][h] * scale) + mv_buf[m + r];
                            } else {
                                scores[h][m + r] = dots[r][h] * scale + mv_buf[m + r];
                            }
                        }
                    }
                }
            }
#endif
            for (; m < nv; ++m) {
                if (m + 4 < nv) {
                    const char * pf = krows[m + 4];
                    __builtin_prefetch(pf +   0, 0, 1);
                    __builtin_prefetch(pf + 128, 0, 1);
                    __builtin_prefetch(pf + 256, 0, 1);
                    __builtin_prefetch(pf + 384, 0, 1);
                    __builtin_prefetch(pf + 512, 0, 1);
                    if (!is_q8) {
                        __builtin_prefetch(pf + 640, 0, 1);
                        __builtin_prefetch(pf + 768, 0, 1);
                        __builtin_prefetch(pf + 896, 0, 1);
                    }
                }
                float dots[8];
#if defined(FA_SP_HAVE_Q8_SCORES)
                if (is_q8) {
                    const fa_sp_q8blk * kb = (const fa_sp_q8blk *) krows[m];
                    const __m512i v128 = _mm512_set1_epi8((char) 0x80);
                    __m512 s[8];
                    for (int h = 0; h < 8; ++h) {
                        s[h] = _mm512_setzero_ps();
                    }
                    for (int bp = 0; bp < 8; ++bp) {
                        const int b = bp * 2;
                        const __m512i k01 = _mm512_inserti32x8(
                            _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) kb[b + 0].qs)),
                            _mm256_loadu_si256((const __m256i *) kb[b + 1].qs), 1);
                        const __m512i uk01 = _mm512_xor_si512(k01, v128);
                        const __m512 vdk = _mm512_mask_blend_ps(
                            0xFF00,
                            _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(kb[b + 0].d)),
                            _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(kb[b + 1].d)));
                        for (int h = 0; h < 8; ++h) {
                            const __m512i q01   = _mm512_load_si512((const void *) (qq_qs[h] + b * 32));
                            const __m512i dot01 = _mm512_dpbusd_epi32(qq_seed_v[h][bp], uk01, q01);
                            const __m512  sc01  = _mm512_mul_ps(vdk, qq_d_v[h][bp]);
                            s[h] = _mm512_fmadd_ps(sc01, _mm512_cvtepi32_ps(dot01), s[h]);
                        }
                    }
                    const __m256 a0 = _mm256_add_ps(_mm512_castps512_ps256(s[0]), _mm512_extractf32x8_ps(s[0], 1));
                    const __m256 a1 = _mm256_add_ps(_mm512_castps512_ps256(s[1]), _mm512_extractf32x8_ps(s[1], 1));
                    const __m256 a2 = _mm256_add_ps(_mm512_castps512_ps256(s[2]), _mm512_extractf32x8_ps(s[2], 1));
                    const __m256 a3 = _mm256_add_ps(_mm512_castps512_ps256(s[3]), _mm512_extractf32x8_ps(s[3], 1));
                    const __m256 a4 = _mm256_add_ps(_mm512_castps512_ps256(s[4]), _mm512_extractf32x8_ps(s[4], 1));
                    const __m256 a5 = _mm256_add_ps(_mm512_castps512_ps256(s[5]), _mm512_extractf32x8_ps(s[5], 1));
                    const __m256 a6 = _mm256_add_ps(_mm512_castps512_ps256(s[6]), _mm512_extractf32x8_ps(s[6], 1));
                    const __m256 a7 = _mm256_add_ps(_mm512_castps512_ps256(s[7]), _mm512_extractf32x8_ps(s[7], 1));
                    const __m256 q0123 = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));
                    const __m256 q4567 = _mm256_hadd_ps(_mm256_hadd_ps(a4, a5), _mm256_hadd_ps(a6, a7));
                    _mm_storeu_ps(dots,     _mm_add_ps(_mm256_castps256_ps128(q0123), _mm256_extractf128_ps(q0123, 1)));
                    _mm_storeu_ps(dots + 4, _mm_add_ps(_mm256_castps256_ps128(q4567), _mm256_extractf128_ps(q4567, 1)));
                } else
#endif
                {
                    const ggml_fp16_t * kp = (const ggml_fp16_t *) krows[m];
                    __m512 s0 = _mm512_setzero_ps();
                    __m512 s1 = _mm512_setzero_ps();
                    __m512 s2 = _mm512_setzero_ps();
                    __m512 s3 = _mm512_setzero_ps();
                    __m512 s4 = _mm512_setzero_ps();
                    __m512 s5 = _mm512_setzero_ps();
                    __m512 s6 = _mm512_setzero_ps();
                    __m512 s7 = _mm512_setzero_ps();
                    for (int d = 0; d < 512; d += 16) {
                        const __m512 kv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (kp + d)));
                        s0 = _mm512_fmadd_ps(kv, _mm512_loadu_ps(pq[0] + d), s0);
                        s1 = _mm512_fmadd_ps(kv, _mm512_loadu_ps(pq[1] + d), s1);
                        s2 = _mm512_fmadd_ps(kv, _mm512_loadu_ps(pq[2] + d), s2);
                        s3 = _mm512_fmadd_ps(kv, _mm512_loadu_ps(pq[3] + d), s3);
                        s4 = _mm512_fmadd_ps(kv, _mm512_loadu_ps(pq[4] + d), s4);
                        s5 = _mm512_fmadd_ps(kv, _mm512_loadu_ps(pq[5] + d), s5);
                        s6 = _mm512_fmadd_ps(kv, _mm512_loadu_ps(pq[6] + d), s6);
                        s7 = _mm512_fmadd_ps(kv, _mm512_loadu_ps(pq[7] + d), s7);
                    }
                    // 8-way SIMD horizontal reduction (16 vector ops instead of 8x _mm512_reduce_add_ps)
                    const __m256 a0 = _mm256_add_ps(_mm512_castps512_ps256(s0), _mm512_extractf32x8_ps(s0, 1));
                    const __m256 a1 = _mm256_add_ps(_mm512_castps512_ps256(s1), _mm512_extractf32x8_ps(s1, 1));
                    const __m256 a2 = _mm256_add_ps(_mm512_castps512_ps256(s2), _mm512_extractf32x8_ps(s2, 1));
                    const __m256 a3 = _mm256_add_ps(_mm512_castps512_ps256(s3), _mm512_extractf32x8_ps(s3, 1));
                    const __m256 a4 = _mm256_add_ps(_mm512_castps512_ps256(s4), _mm512_extractf32x8_ps(s4, 1));
                    const __m256 a5 = _mm256_add_ps(_mm512_castps512_ps256(s5), _mm512_extractf32x8_ps(s5, 1));
                    const __m256 a6 = _mm256_add_ps(_mm512_castps512_ps256(s6), _mm512_extractf32x8_ps(s6, 1));
                    const __m256 a7 = _mm256_add_ps(_mm512_castps512_ps256(s7), _mm512_extractf32x8_ps(s7, 1));
                    const __m256 q0123 = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));
                    const __m256 q4567 = _mm256_hadd_ps(_mm256_hadd_ps(a4, a5), _mm256_hadd_ps(a6, a7));
                    _mm_storeu_ps(dots,     _mm_add_ps(_mm256_castps256_ps128(q0123), _mm256_extractf128_ps(q0123, 1)));
                    _mm_storeu_ps(dots + 4, _mm_add_ps(_mm256_castps256_ps128(q4567), _mm256_extractf128_ps(q4567, 1)));
                }
                const float mv = mv_buf[m];
                if (logit_softcap != 0.0f) {
                    for (int h = 0; h < 8; ++h) {
                        scores[h][m] = logit_softcap * tanhf(dots[h] * scale) + mv;
                    }
                } else {
                    for (int h = 0; h < 8; ++h) {
                        scores[h][m] = dots[h] * scale + mv;
                    }
                }
            }

            // 2) Online block softmax for all 8 heads (16-wide AVX-512 fa_sp_exp_ps)
            float ms[8];
            bool any_active = false;
            for (int h = 0; h < 8; ++h) {
                float bmax = scores[h][0];
                for (int m = 1; m < nv; ++m) {
                    if (scores[h][m] > bmax) bmax = scores[h][m];
                }
                const float Mnew = fmaxf(M[h], bmax);
                if (Mnew == -INFINITY) {
                    ms[h] = 1.0f;
                    for (int m = 0; m < nv; ++m) weights[h][m] = 0.0f;
                    continue;
                }
                any_active = true;
                ms[h] = (M[h] == -INFINITY) ? 0.0f : expf(M[h] - Mnew);
                const __m512 vMnew = _mm512_set1_ps(Mnew);
                __m512 vsum = _mm512_setzero_ps();
                int m = 0;
                for (; m + 16 <= nv; m += 16) {
                    const __m512 vw = fa_sp_exp_ps(_mm512_sub_ps(_mm512_loadu_ps(scores[h] + m), vMnew));
                    _mm512_storeu_ps(weights[h] + m, vw);
                    vsum = _mm512_add_ps(vsum, vw);
                }
                float bsum = _mm512_reduce_add_ps(vsum);
                for (; m < nv; ++m) {
                    const float w = expf(scores[h][m] - Mnew);
                    weights[h][m] = w;
                    bsum += w;
                }
                S[h] = S[h] * ms[h] + bsum;
                M[h] = Mnew;
            }
            if (!any_active) {
                continue;
            }

            // 3) Shared V load across all 8 heads (Q8_0 or F16, 16 strips of 32 dims, 16 ZMM accs)
#if defined(FA_SP_HAVE_Q8_SCORES)
            if (is_q8) {
                fa_sp_vacc_q8<8>(&acc[0][0], 512, vrows, ms, weights, nv);
            } else
#endif
            for (int d = 0; d < 512; d += 32) {
                __m512 a_lo[8], a_hi[8];
                for (int h = 0; h < 8; ++h) {
                    const __m512 vms = _mm512_set1_ps(ms[h]);
                    a_lo[h] = _mm512_mul_ps(_mm512_load_ps(acc[h] + d),      vms);
                    a_hi[h] = _mm512_mul_ps(_mm512_load_ps(acc[h] + d + 16), vms);
                }
                for (int m = 0; m < nv; ++m) {
                    if (m + 2 < nv) {
                        __builtin_prefetch((const ggml_fp16_t *) vrows[m + 2] + d, 0, 1);
                    }
                    const ggml_fp16_t * vp = (const ggml_fp16_t *) vrows[m] + d;
                    const __m512 v0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) vp));
                    const __m512 v1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (vp + 16)));
                    for (int h = 0; h < 8; ++h) {
                        const __m512 wh = _mm512_set1_ps(weights[h][m]);
                        a_lo[h] = _mm512_fmadd_ps(v0, wh, a_lo[h]);
                        a_hi[h] = _mm512_fmadd_ps(v1, wh, a_hi[h]);
                    }
                }
                for (int h = 0; h < 8; ++h) {
                    _mm512_store_ps(acc[h] + d,      a_lo[h]);
                    _mm512_store_ps(acc[h] + d + 16, a_hi[h]);
                }
            }
        }
        };

        if (s0_start < s0_end) {
            run_segment(k_base, v_base, nbk1, nbv1, mp, s0_start, s0_end);
        }
        if (k1 != nullptr && s1_start < s1_end) {
            const char * k1_base = (const char *) k1->data + ik2 * k1->nb[2] + tok_idx * k1->nb[3];
            run_segment(k1_base, k1_base, k1->nb[1], k1->nb[1], mp1, s1_start, s1_end);
        }
    };

    auto finalize_head = [&](int64_t iq3, int64_t iq1, int64_t iq2, float * acc_h, float M, float S) {
        if (sinks) {
            const float s = ((const float *) sinks->data)[iq2];
            float ms = 1.0f, vs = 1.0f;
            if (s > M) {
                ms = (M == -INFINITY) ? 0.0f : expf(M - s);
                ggml_vec_scale_f32(512, acc_h, ms);
            } else {
                vs = expf(s - M);
            }
            S = S * ms + vs;
        }
        const float S_inv = (S == 0.0f) ? 0.0f : 1.0f / S;
        ggml_vec_scale_f32(512, acc_h, S_inv);
        memcpy((char *) dst->data + (iq3 * ne2 * ne1 + iq2 + iq1 * ne1) * nb1, acc_h, nb1);
    };

    alignas(64) float acc[8][512];
    float M[8], S[8];

    if (n_splits == 1) {
        const int64_t g0 = (n_groups * ith) / nth;
        const int64_t g1 = (n_groups * (ith + 1)) / nth;
        for (int64_t g = g0; g < g1; ++g) {
            run_group_range(g, 0, 1, acc, M, S);
            const int64_t iq3 = g / (neq1 * ng_head);
            const int64_t rem = g - iq3 * neq1 * ng_head;
            const int64_t iq1 = rem / ng_head;
            const int64_t h0  = (rem - iq1 * ng_head) * 8;
            for (int h = 0; h < 8; ++h) {
                finalize_head(iq3, iq1, h0 + h, acc[h], M[h], S[h]);
            }
        }
        return true;
    }

    float * partials_base = (float *) params->wdata;
    const int64_t total_tasks = n_groups * n_splits;
    const int64_t t0 = (total_tasks * ith) / nth;
    const int64_t t1 = (total_tasks * (ith + 1)) / nth;
    // Wave15A: CCD-aligned split mapping (sp outer, g inner) so all 8 head-groups sharing KV split sp
    // run on the same 8-core CCD and share a single DRAM KV fetch in L3 (bit-exact identical partials).
    for (int64_t t = t0; t < t1; ++t) {
        const int64_t sp = t / n_groups;
        const int64_t g  = t - sp * n_groups;
        run_group_range(g, sp, n_splits, acc, M, S);
        for (int h = 0; h < 8; ++h) {
            float * p = partials_base + ((g * 8 + h) * n_splits + sp) * PARTIAL_STRIDE;
            p[0] = M[h];
            p[1] = S[h];
            memcpy(p + 2, acc[h], 512 * sizeof(float));
        }
    }
    ggml_barrier(params->threadpool);

    const int64_t total_heads = n_groups * 8;
    for (int64_t hr = ith; hr < total_heads; hr += nth) {
        const int64_t g   = hr / 8;
        const int64_t h   = hr - g * 8;
        const int64_t iq3 = g / (neq1 * ng_head);
        const int64_t rem = g - iq3 * neq1 * ng_head;
        const int64_t iq1 = rem / ng_head;
        const int64_t iq2 = (rem - iq1 * ng_head) * 8 + h;

        float M_final = -INFINITY;
        for (int64_t sp = 0; sp < n_splits; ++sp) {
            const float * p = partials_base + (hr * n_splits + sp) * PARTIAL_STRIDE;
            if (p[1] > 0.0f && p[0] > M_final) {
                M_final = p[0];
            }
        }
        memset(acc[0], 0, 512 * sizeof(float));
        float S_final = 0.0f;
        for (int64_t sp = 0; sp < n_splits; ++sp) {
            const float * p = partials_base + (hr * n_splits + sp) * PARTIAL_STRIDE;
            if (p[1] > 0.0f) {
                const float sc = expf(p[0] - M_final);
                S_final += p[1] * sc;
                ggml_vec_mad_f32(512, acc[0], p + 2, sc);
            }
        }
        finalize_head(iq3, iq1, iq2, acc[0], M_final, S_final);
    }
    return true;
}
#endif // __AVX512F__ && __F16C__

// OPT-32 (Wave 15A): env-gated GGML_CPU_FA_GQA_GROUP=1 (default OFF) GQA head-grouped split-KV FlashAttention.
// Inside the split-KV decode/verify path, every (query row, Q-head) pair that shares one KV head (rk2 = nh/nh_kv,
// up to 8 per unit) is processed as ONE work unit: each K row is loaded + cvtph'd (F16) or read (Q8_0) once per
// unit and each V row is loaded + cvtph'd (F16) or dequantized (Q8_0) once per unit, while the KV-chunk-per-thread
// split (and its fixed-order partial merge) is unchanged, so 48T/96T stay busy. Per pair the arithmetic replays
// _one_chunk exactly: the F16 K.Q dot reproduces ggml_vec_dot_f16 (AVX-512, 4 accumulators, same reduce tree),
// the Q8_0 dot calls the same vec_dot, and the online softmax / V update use the same per-element mul/FMA/cvtph
// sequence as ggml_vec_scale_{f16,f32} + ggml_vec_mad_{f16,f32_f16,f32} in the same per-cell order (incl. the
// hybrid FP16-overflow FP32 recompute, GGML_FA_VKQ_F16/F32, softcap and F16 mask).
// Bit-exact vs the default split-KV path for F16 KV. Q8_0 KV (no split-KV path today: row-parallel over full KV)
// is admitted to the split-KV path only under this flag (differs from it only by the partial-merge rounding).
// Declines (existing path runs) for sinks, REG accumulation modes, ALiBi, broadcast-per-head masks, neq3 > 1, other types.
#if defined(__AVX512F__) && defined(__F16C__)
static std::atomic<int> g_cpu_fa_gqa_group_state{-1};

static bool ggml_cpu_fa_gqa_group_enabled() {
    int s = g_cpu_fa_gqa_group_state.load(std::memory_order_relaxed);
    if (s < 0) {
        const char * e = getenv("GGML_CPU_FA_GQA_GROUP");
        s = (e != nullptr && atoi(e) != 0) ? 1 : 0;
        g_cpu_fa_gqa_group_state.store(s, std::memory_order_relaxed);
    }
    return s != 0;
}

static constexpr int     GGML_FA_GQA_MAXP = 8;   // (row, head) pairs per unit
static constexpr int64_t GGML_FA_GQA_MAXD = 512; // max DK / DV

// same env parse as fa_vkq_mode in _one_chunk: 0 hybrid, 1 F16, 2 F32, 3 REG, 4 REG auto
static int ggml_cpu_fa_gqa_vkq_mode() {
    static const int mode = [](){
        auto on = [](const char * n) { const char * e = getenv(n); return e != nullptr && atoi(e) != 0; };
        if (on("GGML_FA_VKQ_F16")) return 1;
        if (on("GGML_FA_VKQ_F32")) return 2;
        const char * r = getenv("GGML_FA_VKQ_REG");
        if (r != nullptr && strcmp(r, "auto") == 0) return 4;
        if (on("GGML_FA_VKQ_REG")) return 3;
        return 0;
    }();
    return mode;
}

static bool ggml_cpu_fa_gqa_group_supported(const ggml_compute_params * params, const ggml_tensor * dst) {
    if (params->use_ref || !ggml_cpu_fa_gqa_group_enabled()) {
        return false;
    }
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    if (q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || k->type != v->type ||
        (k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_Q8_0)) {
        return false;
    }
    if (dst->src[7] != nullptr || dst->src[8] != nullptr) {
        return false;
    }
    const int64_t DK = k->ne[0];
    const int64_t DV = v->ne[0];
    if (DK % 64 != 0 || DV % 64 != 0 || DK > GGML_FA_GQA_MAXD || DV > GGML_FA_GQA_MAXD) {
        return false;
    }
    if (q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 || k->ne[2] != v->ne[2] || k->ne[2] <= 0 ||
        q->ne[2] % k->ne[2] != 0) {
        return false;
    }
    const int64_t rk2 = q->ne[2] / k->ne[2];
    if (rk2 < 2 || rk2 > GGML_FA_GQA_MAXP) {
        return false;
    }
    if (q->nb[0] != sizeof(float) || k->nb[0] != ggml_type_size(k->type) || v->nb[0] != ggml_type_size(v->type)) {
        return false;
    }
    if (mask != nullptr && (mask->type != GGML_TYPE_F16 || mask->nb[0] != sizeof(ggml_fp16_t) ||
            mask->ne[0] < k->ne[1] || mask->ne[2] != 1 || mask->ne[3] != 1 || mask->ne[1] < q->ne[1])) {
        return false;
    }
    if (sinks != nullptr) {
        return false;
    }
    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    if (max_bias != 0.0f) {
        return false;
    }
    // REG accumulation (block-scored softmax) has a different reduction order: keep the existing path
    const int mode = ggml_cpu_fa_gqa_vkq_mode();
    if (v->type == GGML_TYPE_F16 && (mode == 3 || mode == 4)) {
        return false;
    }
    return true;
}

// NG <= 6 pairs: exact replay of ggml_vec_dot_f16 (AVX-512 F32Cx16, STEP 64, 4 accumulators) with one K cvtph
template <int NG>
static inline void ggml_fa_gqa_dot_f16(int64_t DK, const ggml_fp16_t * kr, const float * const * qf, float * s) {
    __m512 acc[NG][4];
    for (int g = 0; g < NG; ++g) {
        for (int j = 0; j < 4; ++j) {
            acc[g][j] = _mm512_setzero_ps();
        }
    }
    for (int64_t i = 0; i < DK; i += 64) {
        const __m512 k0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (kr + i +  0)));
        const __m512 k1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (kr + i + 16)));
        const __m512 k2 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (kr + i + 32)));
        const __m512 k3 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (kr + i + 48)));
        for (int g = 0; g < NG; ++g) {
            acc[g][0] = _mm512_fmadd_ps(k0, _mm512_loadu_ps(qf[g] + i +  0), acc[g][0]);
            acc[g][1] = _mm512_fmadd_ps(k1, _mm512_loadu_ps(qf[g] + i + 16), acc[g][1]);
            acc[g][2] = _mm512_fmadd_ps(k2, _mm512_loadu_ps(qf[g] + i + 32), acc[g][2]);
            acc[g][3] = _mm512_fmadd_ps(k3, _mm512_loadu_ps(qf[g] + i + 48), acc[g][3]);
        }
    }
    for (int g = 0; g < NG; ++g) {
        const __m512 a0 = _mm512_add_ps(acc[g][0], acc[g][2]);
        const __m512 a1 = _mm512_add_ps(acc[g][1], acc[g][3]);
        const ggml_float r = (ggml_float) _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
        s[g] = (float) r;
    }
}

static inline void ggml_fa_gqa_dot_f16_n(int n, int64_t DK, const ggml_fp16_t * kr, const float * const * qf, float * s) {
    while (n > 0) {
        const int m = n > 6 ? (n + 1) / 2 : n; // 7 -> 4+3, 8 -> 4+4
        switch (m) {
            case 1: ggml_fa_gqa_dot_f16<1>(DK, kr, qf, s); break;
            case 2: ggml_fa_gqa_dot_f16<2>(DK, kr, qf, s); break;
            case 3: ggml_fa_gqa_dot_f16<3>(DK, kr, qf, s); break;
            case 4: ggml_fa_gqa_dot_f16<4>(DK, kr, qf, s); break;
            case 5: ggml_fa_gqa_dot_f16<5>(DK, kr, qf, s); break;
            default: ggml_fa_gqa_dot_f16<6>(DK, kr, qf, s); break;
        }
        n -= m; qf += m; s += m;
    }
}

struct ggml_fa_gqa_pair {
    int64_t             iq1;
    int64_t             iq2;
    const ggml_fp16_t * mp;
};

// online softmax over [ic_start, ic_end) for np pairs sharing KV head ik2; outputs M, S, VKQ32 (np x DV)
// f16acc: FP16 VKQ accumulator (legacy/hybrid), else FP32
static void ggml_fa_gqa_unit(
        const ggml_compute_params * params, const ggml_tensor * dst,
        const ggml_fa_gqa_pair * pr, int np, int64_t ik2,
        int64_t ic_start, int64_t ic_end, bool f16acc,
        float * M, float * S, float * VKQ32) {
    GGML_UNUSED(params);
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];

    const int64_t DK = k->ne[0];
    const int64_t DV = v->ne[0];

    float scale = 1.0f, logit_softcap = 0.0f;
    memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (logit_softcap != 0) {
        scale /= logit_softcap;
    }

    const bool kf16 = k->type == GGML_TYPE_F16;
    ggml_type         const k_vec_dot_type = ggml_get_type_traits_cpu(k->type)->vec_dot_type;
    ggml_from_float_t const q_to_vec_dot   = ggml_get_type_traits_cpu(k_vec_dot_type)->from_float;
    ggml_vec_dot_t    const kq_vec_dot     = ggml_get_type_traits_cpu(k->type)->vec_dot;
    ggml_to_float_t   const v_to_float     = ggml_get_type_traits(v->type)->to_float;

    alignas(64) ggml_fp16_t Qh[GGML_FA_GQA_MAXP][GGML_FA_GQA_MAXD];   // Q in vec_dot type (F16 or Q8_0 blocks)
    alignas(64) float       Qf[GGML_FA_GQA_MAXP][GGML_FA_GQA_MAXD];   // F16 K: Q_q widened to F32 (exact)
    alignas(64) ggml_fp16_t VKQ16[GGML_FA_GQA_MAXP][GGML_FA_GQA_MAXD];
    alignas(64) float       V32[GGML_FA_GQA_MAXD];
    const float * qfp[GGML_FA_GQA_MAXP];

    for (int p = 0; p < np; ++p) {
        const float * pq = (const float *) ((const char *) q->data + pr[p].iq1*q->nb[1] + pr[p].iq2*q->nb[2]);
        q_to_vec_dot(pq, Qh[p], DK);
        if (kf16) {
            for (int64_t d = 0; d < DK; d += 16) {
                _mm512_storeu_ps(Qf[p] + d, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (Qh[p] + d))));
            }
        }
        qfp[p] = Qf[p];
        M[p] = -INFINITY;
        S[p] = 0.0f;
        if (f16acc) {
            memset(VKQ16[p], 0, DV*sizeof(ggml_fp16_t));
        } else {
            memset(VKQ32 + p*DV, 0, DV*sizeof(float));
        }
    }

    const size_t nbk1 = k->nb[1], nbk2 = k->nb[2];
    const size_t nbv1 = v->nb[1], nbv2 = v->nb[2];

    float s[GGML_FA_GQA_MAXP], ms[GGML_FA_GQA_MAXP], vs[GGML_FA_GQA_MAXP];
    bool  act[GGML_FA_GQA_MAXP], resc[GGML_FA_GQA_MAXP];

    for (int64_t ic = ic_start; ic < ic_end; ++ic) {
        if (ic % GGML_FA_MASK_RUN == 0 && ic + GGML_FA_MASK_RUN <= ic_end && pr[0].mp != nullptr) {
            bool all = true;
            for (int p = 0; p < np && all; ++p) {
                all = ggml_fa_mask_run_is_neginf(pr[p].mp + ic, GGML_FA_MASK_RUN);
            }
            if (all) {
                ic += GGML_FA_MASK_RUN - 1;
                continue;
            }
        }
        float mv[GGML_FA_GQA_MAXP];
        bool any = false;
        for (int p = 0; p < np; ++p) {
            mv[p]  = pr[p].mp ? GGML_CPU_FP16_TO_FP32(pr[p].mp[ic]) : 0.0f;
            act[p] = mv[p] != -INFINITY;
            any   |= act[p];
        }
        if (!any) {
            continue;
        }

        const char * k_data = (const char *) k->data + ic*nbk1 + ik2*nbk2;
        if (kf16) {
            ggml_fa_gqa_dot_f16_n(np, DK, (const ggml_fp16_t *) k_data, qfp, s);
        } else {
            for (int p = 0; p < np; ++p) {
                kq_vec_dot(DK, &s[p], 0, k_data, 0, Qh[p], 0, 1);
            }
        }

        for (int p = 0; p < np; ++p) {
            if (!act[p]) {
                continue;
            }
            float sp = s[p];
            sp = sp*scale;
            if (logit_softcap != 0.0f) {
                sp = logit_softcap*tanhf(sp);
            }
            sp += mv[p];
            const float Mold = M[p];
            ms[p] = 1.0f;
            vs[p] = 1.0f;
            resc[p] = false;
            if (sp > M[p]) {
                M[p]  = sp;
                ms[p] = expf(Mold - M[p]);
                resc[p] = true;
            } else {
                vs[p] = expf(sp - M[p]);
            }
            S[p] = S[p]*ms[p] + vs[p];
        }

        const char * v_data = (const char *) v->data + ic*nbv1 + ik2*nbv2;
        const bool vf16 = v->type == GGML_TYPE_F16;
        if (!vf16) {
            v_to_float(v_data, V32, DV); // dequantize once per unit
        }
        for (int64_t d = 0; d < DV; d += 16) {
            const __m512 xv = vf16 ? _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) ((const ggml_fp16_t *) v_data + d)))
                                   : _mm512_loadu_ps(V32 + d);
            for (int p = 0; p < np; ++p) {
                if (!act[p]) {
                    continue;
                }
                if (f16acc) {
                    __m256i * yp = (__m256i *) (VKQ16[p] + d);
                    __m512 y = _mm512_cvtph_ps(_mm256_loadu_si256(yp));
                    if (resc[p]) { // ggml_vec_scale_f16: round to F16 in between
                        y = _mm512_cvtph_ps(_mm512_cvtps_ph(_mm512_mul_ps(y, _mm512_set1_ps(ms[p])), 0));
                    }
                    y = _mm512_fmadd_ps(xv, _mm512_set1_ps(vs[p]), y);
                    _mm256_storeu_si256(yp, _mm512_cvtps_ph(y, 0));
                } else {
                    float * yp = VKQ32 + p*DV + d;
                    __m512 y = _mm512_loadu_ps(yp);
                    if (resc[p]) {
                        y = _mm512_mul_ps(y, _mm512_set1_ps(ms[p]));
                    }
                    _mm512_storeu_ps(yp, _mm512_fmadd_ps(xv, _mm512_set1_ps(vs[p]), y));
                }
            }
        }
    }

    if (f16acc) {
        for (int p = 0; p < np; ++p) {
            for (int64_t d = 0; d < DV; d += 16) {
                _mm512_storeu_ps(VKQ32 + p*DV + d, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (VKQ16[p] + d))));
            }
        }
    }
}

// One thread's KV chunk [ic_start, ic_end) for every (row, head) pair; writes the split-KV partials exactly as
// _one_chunk(write_partials) does (row q_row = iq2*neq1 + iq1 at partials + q_row*partial_stride).
static void ggml_cpu_fa_gqa_group_chunk(
        const ggml_compute_params * params, const ggml_tensor * dst,
        int64_t ic_start, int64_t ic_end, float * partials, int64_t partial_stride) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    const int64_t DV   = v->ne[0];
    const int64_t neq1 = q->ne[1];
    const int64_t nek2 = k->ne[2];
    const int64_t rk2  = q->ne[2] / nek2;

    const int  mode   = ggml_cpu_fa_gqa_vkq_mode();
    const bool vf16   = v->type == GGML_TYPE_F16;
    const bool f16acc = vf16 && mode != 2;
    const bool check  = vf16 && mode == 0;

    alignas(64) float VKQ32[GGML_FA_GQA_MAXP*GGML_FA_GQA_MAXD];
    float M[GGML_FA_GQA_MAXP], S[GGML_FA_GQA_MAXP];
    ggml_fa_gqa_pair pr[GGML_FA_GQA_MAXP];

    const int64_t n_pairs = neq1*rk2; // per KV head, row-major (iq1, g)
    for (int64_t ik2 = 0; ik2 < nek2; ++ik2) {
        for (int64_t p0 = 0; p0 < n_pairs; p0 += GGML_FA_GQA_MAXP) {
            const int np = (int) std::min<int64_t>(GGML_FA_GQA_MAXP, n_pairs - p0);
            for (int p = 0; p < np; ++p) {
                const int64_t iq1 = (p0 + p) / rk2;
                pr[p].iq1 = iq1;
                pr[p].iq2 = ik2*rk2 + (p0 + p) % rk2;
                pr[p].mp  = mask ? (const ggml_fp16_t *) ((const char *) mask->data + iq1*mask->nb[1]) : nullptr;
            }
            ggml_fa_gqa_unit(params, dst, pr, np, ik2, ic_start, ic_end, f16acc, M, S, VKQ32);

            for (int p = 0; p < np; ++p) {
                float * vkq = VKQ32 + p*DV;
                if (check) {
                    // hybrid: an overflowed FP16 accumulator is recomputed with FP32 (as _one_chunk)
                    uint32_t bad = 0;
                    for (int64_t d = 0; d < DV; ++d) {
                        uint32_t bits;
                        memcpy(&bits, &vkq[d], sizeof(bits));
                        bad |= (uint32_t) ((bits & 0x7f800000u) == 0x7f800000u);
                    }
                    if (bad) {
                        ggml_fa_gqa_unit(params, dst, &pr[p], 1, ik2, ic_start, ic_end, false, &M[p], &S[p], vkq);
                    }
                }
                if (sinks && ic_start == 0) {
                    const float sv = ((const float *) sinks->data)[pr[p].iq2];
                    float msk = 1.0f, vsk = 1.0f;
                    if (sv > M[p]) {
                        msk = expf(M[p] - sv);
                        M[p] = sv;
                        ggml_vec_scale_f32(DV, vkq, msk);
                    } else {
                        vsk = expf(sv - M[p]);
                    }
                    S[p] = S[p]*msk + vsk;
                }
                float * partial = partials + (pr[p].iq2*neq1 + pr[p].iq1)*partial_stride;
                partial[0] = M[p];
                partial[1] = S[p];
                memcpy(partial + 2, vkq, DV*sizeof(float));
            }
        }
    }
}
#endif // __AVX512F__ && __F16C__

static void ggml_compute_forward_flash_attn_ext_f16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];

    GGML_TENSOR_LOCALS(int64_t, neq, q,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q,   nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k,   nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbv, v,   nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst, nb)

    const int64_t DK = nek0;
    const int64_t DV = nev0;
    const int64_t N  = neq1;


    GGML_ASSERT(ne0 == DV);
    GGML_ASSERT(ne2 == N);

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbv0 == ggml_type_size(v->type));

    GGML_ASSERT(neq0 == DK);
    GGML_ASSERT(nek0 == DK);
    GGML_ASSERT(nev0 == DV);

    GGML_ASSERT(neq1 == N);

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    const int ith = params->ith;
    const int nth = params->nth;

    if (ggml_cpu_try_flash_attn_ext_sparse_topk(params, dst)) {
        return;
    }

    // [Wave28C] the QSA mask chain FILL(-inf) -> SET_ROWS(0 @ top_k) -> ADD(base_mask) feeding src[3] may have been
    // elided at plan time (ggml_cpu_qsa_mask_elide_setup). Sparse FA declined, so the dense path below WILL read
    // src[3]: re-materialise it exactly (all threads, then barrier). Every decline in the sparse path is uniform
    // across threads, so every thread reaches this point together.
    ggml_cpu_qsa_mask_materialize_if_elided(params, dst);

#ifdef GGML_IQK_FLASH_ATTENTION
    // AKX-ALL-LB4: iqk CPU flash attention (never under use_ref; falls back for anything it does not cover)
    // [TAG_FA_SPLIT_KV_OVERRIDE] a node forced onto the split-KV path (split_kv == 1) skips iqk so the path runs
    if (ggml_flash_attn_ext_get_split_kv(dst) != 1 && ggml_iqk_try_flash_attn_ext(params, dst)) {
        return;
    }
#endif

#if defined(__AVX512F__) && defined(__F16C__)
    if (ggml_flash_attn_ext_get_split_kv(dst) != 1 && ggml_cpu_try_flash_attn_ext_mqa512_f16(params, dst)) {
        return;
    }
#endif
    GGML_ASSERT(dst->src[7] == nullptr && dst->src[8] == nullptr &&
        "two-segment FLASH_ATTN_EXT (src[7]/src[8]) requires CPU mqa512 kernel");

    // When use_ref is set, force the vec-only reference implementation (no tiling, no KV-chunking)
    const bool use_ref = params->use_ref;

    const bool kv_is_f32_or_f16 = (k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16);

    // INF-70 be2-fa: GGML_FA_SPLIT_KV=0 disables the neq1==1 split-across-KV fast path
    // (upstream #19209). That path is taken ONLY by single-row decode at nek1 >= 512, so a
    // 1-row decode and an n-row verify batch run DIFFERENT reduction orders -> not row-exact.
    static const bool fa_split_kv_enabled = [](){
        const char * e = getenv("GGML_FA_SPLIT_KV");
        return e ? (atoi(e) != 0) : true;
    }();
    // AKX-ALL-24 (C15 candidate, default OFF): GGML_CPU_FA_SPLIT_KV=1 extends the split-across-KV path to
    // small verify batches (2 <= neq1 <= GGML_CPU_FA_SPLIT_KV_MAX_N). Without it a decode/verify step with
    // N <= 5 rows is split over the n_head*N rows only (Q38FN D=4: 120 rows on 96 threads -> 2 full-KV walks
    // on the critical thread, every thread re-reading the whole KV once per row). With it every thread walks
    // one contiguous KV chunk for ALL rows (the chunk stays cache-resident across the GQA heads that share
    // it) and the partials are merged in a fixed chunk order (deterministic for a fixed nth). The 1-row and
    // n-row paths then share the same KV chunking, so a verify row reduces like the matching decode row.
    // Process-wide, read once; it must not change while a graph runs.
    static const bool cpu_fa_split_kv_batch = [](){
        const char * e = getenv("GGML_CPU_FA_SPLIT_KV");
        return e ? (atoi(e) != 0) : true; // C16: default ON (=0 disables)
    }();
    // [TAG_FA_SPLIT_KV_OVERRIDE] per-node override (op_params[6]): 1 = force on, 2 = force off, else env
    const int32_t split_kv_mode = ggml_flash_attn_ext_get_split_kv(dst);
    const bool split_kv_rows_ok = split_kv_mode == 1
        ? (neq1 >= 1 && neq1 <= GGML_CPU_FA_SPLIT_KV_MAX_N)
        : (split_kv_mode == 2
            ? false
            : (cpu_fa_split_kv_batch
                ? (neq1 >= 1 && neq1 <= GGML_CPU_FA_SPLIT_KV_MAX_N)
                : (neq1 == 1 && fa_split_kv_enabled)));
#if defined(__AVX512F__) && defined(__F16C__)
    // OPT-32: GGML_CPU_FA_GQA_GROUP=1 groups the GQA heads per KV head inside the split-KV path (also admits Q8_0 KV)
    const bool fa_gqa_group = split_kv_rows_ok && ggml_cpu_fa_gqa_group_supported(params, dst);
#else
    const bool fa_gqa_group = false;
#endif
    const bool use_split_kv_path = split_kv_rows_ok && !use_ref && neq3 == 1 && (kv_is_f32_or_f16 || fa_gqa_group) && (k->type == v->type) && q->type == GGML_TYPE_F32 && nek1 >= 512;

    if (use_split_kv_path) {
        // C26-CPU-FA-SPLITKV-MAXN: balance KV splits over the active (non -inf) mask window [kv_start, kv_end)
        // so SWA/causal/padded KV caches distribute active cells evenly across all 48T/96T threads.
        int64_t kv_start = 0;
        int64_t kv_end   = nek1;
        const ggml_tensor * mask = dst->src[3];
        if (mask != nullptr && mask->type == GGML_TYPE_F16 &&
                mask->nb[0] == sizeof(ggml_fp16_t) && mask->ne[0] >= nek1 &&
                mask->ne[2] == 1 && mask->ne[3] == 1 && neq1 <= mask->ne[1]) {
            auto col_all_neginf = [&](int64_t ic) -> bool {
                for (int64_t r = 0; r < neq1; ++r) {
                    const uint16_t * mp = (const uint16_t *) ((const char *) mask->data + r * mask->nb[1]);
                    if (mp[ic] != 0xFC00u) {
                        return false;
                    }
                }
                return true;
            };
            // Coarse-to-fine scan (64-cell stride) for trailing/leading -inf spans (<2 us on 64k KV)
            constexpr int64_t STEP = 64;
            int64_t hi = nek1;
            while (hi > 0) {
                const int64_t blk_start = std::max<int64_t>(0, hi - STEP);
                bool any_live = false;
                for (int64_t r = 0; r < neq1 && !any_live; ++r) {
                    const uint16_t * mp = (const uint16_t *) ((const char *) mask->data + r * mask->nb[1]);
                    for (int64_t ic = hi - 1; ic >= blk_start; --ic) {
                        if (mp[ic] != 0xFC00u) {
                            any_live = true;
                            break;
                        }
                    }
                }
                if (any_live) {
                    while (hi > blk_start && col_all_neginf(hi - 1)) {
                        --hi;
                    }
                    break;
                }
                hi = blk_start;
            }
            int64_t lo = 0;
            while (lo < hi) {
                const int64_t blk_end = std::min<int64_t>(hi, lo + STEP);
                bool any_live = false;
                for (int64_t r = 0; r < neq1 && !any_live; ++r) {
                    const uint16_t * mp = (const uint16_t *) ((const char *) mask->data + r * mask->nb[1]);
                    for (int64_t ic = lo; ic < blk_end; ++ic) {
                        if (mp[ic] != 0xFC00u) {
                            any_live = true;
                            break;
                        }
                    }
                }
                if (any_live) {
                    while (lo < blk_end && col_all_neginf(lo)) {
                        ++lo;
                    }
                    break;
                }
                lo = blk_end;
            }
            kv_start = lo;
            kv_end   = hi;
        }

        const int64_t kv_active  = kv_end - kv_start;
        const int64_t chunk_size = kv_active > 0 ? (kv_active + nth - 1) / nth : 0;

        // Partials buffer layout: [q_row][kv_chunk][M, S, VKQ], q_row = iq2*neq1 + iq1
        const int64_t n_q_rows      = neq2 * neq1;
        const int64_t partial_size  = 2 + DV;
        float *       partials_base = (float *) params->wdata + nth * (DK + 2*DV + CACHE_LINE_SIZE_F32);

        const int64_t ic_start = kv_start + ith * chunk_size;
        const int64_t ic_end   = std::min(ic_start + chunk_size, kv_end);

        const int64_t partial_stride = nth * partial_size;
        float *       chunk_partials = partials_base + ith * partial_size;

        if (chunk_size > 0 && ic_start < kv_end && fa_gqa_group) {
#if defined(__AVX512F__) && defined(__F16C__)
            ggml_cpu_fa_gqa_group_chunk(params, dst, ic_start, ic_end, chunk_partials, partial_stride);
#endif
        } else if (chunk_size > 0 && ic_start < kv_end) {
            for (int64_t q_row = 0; q_row < n_q_rows; q_row++) {
                ggml_compute_forward_flash_attn_ext_f16_one_chunk(
                    params, dst, q_row, q_row + 1, ic_start, ic_end,
                    chunk_partials, partial_stride);
            }
        } else {
            for (int64_t q_row = 0; q_row < n_q_rows; q_row++) {
                float * q_partials = chunk_partials + q_row * partial_stride;
                q_partials[0] = -INFINITY;  // M
                q_partials[1] = 0.0f;       // S
            }
        }

        ggml_barrier(params->threadpool);
        ggml_flash_attn_ext_reduce_partials(params, dst, nth, chunk_size);
    } else {

        // total rows in q
        const int64_t nr = neq1*neq2*neq3;

        // disable for NUMA
        const bool disable_chunking = ggml_is_numa() || ggml_static_chunks();

        // 4x chunks per thread
        int nth_scaled = nth * 4;
        int64_t chunk_size = (nr + nth_scaled - 1) / nth_scaled;
        int64_t nchunk     = (nr + chunk_size - 1) / chunk_size;

        if (nth == 1 || nchunk < nth || disable_chunking) {
            nchunk = nth;
        }

        const bool use_static_chunks = neq1 <= 4;

        if (!use_static_chunks) {
            if (ith == 0) {
                ggml_threadpool_chunk_set(params->threadpool, nth);
            }

            ggml_barrier(params->threadpool);
        }

        const int64_t dr = (nr + nchunk - 1) / nchunk;

        static constexpr int64_t Q_TILE_SZ  = ggml_fa_tile_config::Q;
        bool use_tiled = !use_ref &&
                               (q->type == GGML_TYPE_F32 &&
                                kv_is_f32_or_f16 &&
                                k->type == v->type &&
                                neq1 >= Q_TILE_SZ);
#ifdef GGML_SIMD
#if defined(__ARM_FEATURE_SVE)
        const int64_t f32_epr = svcntw();
#else
        const int64_t f32_epr = GGML_F32_EPR;
#endif
        use_tiled &= (DV % f32_epr == 0);
#endif
        int current_chunk = ith;

        while (current_chunk < nchunk) {
            const int64_t ir0 = dr * current_chunk;
            const int64_t ir1 = MIN(ir0 + dr, nr);

            if (use_tiled) {
                ggml_compute_forward_flash_attn_ext_tiled(params, dst, ir0, ir1);
            } else {
                ggml_compute_forward_flash_attn_ext_f16_one_chunk(params, dst, ir0, ir1, 0, nek1, nullptr, 0);
            }

            if (use_static_chunks) {
                current_chunk += nth;
            } else {
                current_chunk = ggml_threadpool_chunk_add(params->threadpool, 1);
            }
        }
    }
}

void ggml_compute_forward_flash_attn_ext(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    switch (dst->op_params[3]) {
        case GGML_PREC_DEFAULT:
        case GGML_PREC_F32:
            {
                // uses F32 accumulators
                ggml_compute_forward_flash_attn_ext_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_flash_attn_back

static void ggml_compute_forward_flash_attn_back_f32(
        const ggml_compute_params * params,
        const bool masked,
              ggml_tensor * dst) {

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * d = dst->src[3];

    GGML_TENSOR_LOCALS(int64_t, neq, q,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q,   nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k,   nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbv, v,   nb)
    GGML_TENSOR_LOCALS(int64_t, ned, d,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbd, d,   nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst, nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t D = neq0;
    const int64_t N = neq1;
    const int64_t P = nek1 - N;
    const int64_t M = P + N;

    const int Mup  = ggml_up(M, GGML_SOFT_MAX_UNROLL);
    const int mxDM = MAX(D, Mup);

    // GGML_ASSERT(ne0 == D);
    // GGML_ASSERT(ne1 == N);
    GGML_ASSERT(P >= 0);

    GGML_ASSERT(nbq0 == sizeof(float));
    GGML_ASSERT(nbk0 == sizeof(float));
    GGML_ASSERT(nbv0 == sizeof(float));

    GGML_ASSERT(neq0 == D);
    GGML_ASSERT(nek0 == D);
    GGML_ASSERT(nev1 == D);
    GGML_ASSERT(ned0 == D);

    GGML_ASSERT(neq1 == N);
    GGML_ASSERT(nek1 == N + P);
    GGML_ASSERT(nev1 == D);
    GGML_ASSERT(ned1 == N);

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    if (ith == 0) {
        memset(dst->data, 0, nb0*ne0*ne1*ne2*ne3);
    }
    ggml_barrier(params->threadpool);

    const int64_t elem_q = ggml_nelements(q);
    const int64_t elem_k = ggml_nelements(k);

    ggml_type result_type = dst->type;
    GGML_ASSERT(ggml_blck_size(result_type) == 1);
    const size_t tsize = ggml_type_size(result_type);

    const size_t offs_q = 0;
    const size_t offs_k = offs_q + GGML_PAD(elem_q * tsize, GGML_MEM_ALIGN);
    const size_t offs_v = offs_k + GGML_PAD(elem_k * tsize, GGML_MEM_ALIGN);

    void * grad_q = (char *) dst->data;
    void * grad_k = (char *) dst->data + offs_k;
    void * grad_v = (char *) dst->data + offs_v;

    const size_t nbgq1 = nb0*neq0;
    const size_t nbgq2 = nb0*neq0*neq1;
    const size_t nbgq3 = nb0*neq0*neq1*neq2;

    const size_t nbgk1 = nb0*nek0;
    const size_t nbgk2 = nb0*nek0*nek1;
    const size_t nbgk3 = nb0*nek0*nek1*neq2;

    const size_t nbgv1 = nb0*nev0;
    const size_t nbgv2 = nb0*nev0*nev1;
    const size_t nbgv3 = nb0*nev0*nev1*neq2;

    // parallelize by k rows using ggml_vec_dot_f32

    // total rows in k
    const int nr = nek2*nek3;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    const float scale = 1.0f/sqrtf(D);

    //printf("P=%d N=%d D=%d ir0=%d ir1=%d scale = %f\n", P, N, D, ir0, ir1, scale);

    // how often k2 (and v2) is repeated in q2
    int nrep = neq2/nek2;

    for (int ir = ir0; ir < ir1; ++ir) {
        // q indices
        const int ik3 = ir/(nek2);
        const int ik2 = ir - ik3*nek2;

        const int iq3 = ik3;
        const int id3 = ik3;
        const int iv3 = ik3;
        const int iv2 = ik2;

        for (int irep = 0; irep < nrep; ++irep) {
            const int iq2 = ik2 + irep*nek2;
            const int id2 = iq2;

            // (ik2 + irep*nek2) % nek2 == ik2
            for (int iq1 = 0; iq1 < neq1; ++iq1) {
                const int id1 = iq1;

                // not sure about CACHE_LINE_SIZE_F32..
                // - maybe it must not be multiplied by 2 and excluded from .. in SM 1*(..) offset?
                float * S  = (float *) params->wdata + ith*2*(mxDM + CACHE_LINE_SIZE_F32) + 0*(mxDM+CACHE_LINE_SIZE_F32);
                float * SM = (float *) params->wdata + ith*2*(mxDM + CACHE_LINE_SIZE_F32) + 1*(mxDM+CACHE_LINE_SIZE_F32);

                for (int i = M; i < Mup; ++i) {
                    S[i] = -INFINITY;
                }

                const int64_t masked_begin = masked ? (P + iq1 + 1) : M;
                for (int64_t ic = 0; ic < masked_begin; ++ic) {
                    // k indices
                    const int ik1 = ic;

                    // S indices
                    const int i1 = ik1;

                    ggml_vec_dot_f32(neq0,
                            S + i1, 0,
                            (float *) ((char *) k->data + (ik1*nbk1 + ik2*nbk2 + ik3*nbk3)), 0,
                            (float *) ((char *) q->data + (iq1*nbq1 + iq2*nbq2 + iq3*nbq3)), 0, 1);
                }

                // scale
                ggml_vec_scale_f32(masked_begin, S, scale);

                for (int64_t i = masked_begin; i < M; i++) {
                    S[i] = -INFINITY;
                }

                // softmax
                // exclude known -INF S[..] values from max and loop
                // dont forget to set their SM values to zero
                {
                    float max = -INFINITY;
                    ggml_vec_max_f32(masked_begin, &max, S);

                    ggml_float sum = 0.0;
                    {
#ifdef GGML_SOFT_MAX_ACCELERATE
                        max = -max;
                        vDSP_vsadd(SM, 1, &max, SM, 1, Mup);
                        vvexpf(SM, SM, &Mup);
                        ggml_vec_sum_f32(Mup, &sum, SM);
#else
                        sum = ggml_vec_soft_max_f32(Mup, SM, S, max);
#endif
                    }

                    assert(sum > 0.0);

                    sum = 1.0/sum;
                    ggml_vec_scale_f32(masked_begin, SM, sum);

                }

                // step-by-step explanation
                {
                    // forward-process                    shape      grads from backward process
                    // parallel_for ik2,ik3:
                    //  for irep:
                    //   iq2 = ik2 + irep*nek2
                    //   k[:D,:M,:,:]                     [D,M,:,:]  grad[k][:D,:M,ik2,ik3]  += grad[kcur]
                    //   q[:D,:N,:,:]                     [D,N,:,:]  grad[q][:D,iq1,iq2,iq3] += grad[qcur]
                    //   v[:M,:D,:,:]                     [M,D,:,:]  grad[v][:M,:D,iv2,iv3]  += grad[vcur]
                    //   for iq1:
                    //    kcur   = k[:D,:M,ik2,ik3]       [D,M,1,1]  grad[kcur] = grad[S1].T @ qcur
                    //    qcur   = q[:D,iq1,iq2,iq3]      [D,1,1,1]  grad[qcur] = grad[S1]   @ kcur
                    //    vcur   = v[:M,:D,iv2,iv3]       [M,D,1,1]  grad[vcur] = grad[S5].T @ S4
                    //    S0     = -Inf                   [D,1,1,1]
                    //   ~S1[i]  = dot(kcur[:D,i], qcur)
                    //    S1     = qcur @ kcur.T          [M,1,1,1]  grad[S1]   = grad[S2] * scale
                    //    S2     = S1 * scale             [M,1,1,1]  grad[S2]   = diag_mask_zero(grad[S3], P)
                    //    S3     = diag_mask_inf(S2, P)   [M,1,1,1]  grad[S3]   = S4 * (grad[S4] - dot(S4, grad[S4]))
                    //    S4     = softmax(S3)            [M,1,1,1]  grad[S4]   = grad[S5] @ vcur
                    //   ~S5[i]  = dot(vcur[:,i], S4)
                    //    S5     = S4 @ vcur.T            [D,1,1,1]  grad[S5]   = d[:D,id1,id2,id3]
                    //   ~dst[i,iq1,iq2,iq3]  = S5[i]              ^
                    //    dst[:D,iq1,iq2,iq3] = S5                 | grad[dst[:D,iq1,iq2,iq3]] = d[:D,id1,id2,id3]
                    // dst                               backward-/ grad[dst]                 = d
                    //
                    // output gradients with their dependencies:
                    //
                    // grad[kcur] = grad[S1].T @ qcur
                    // grad[S1]   = diag_mask_zero(grad[S3], P) * scale
                    // grad[S3]   = S4 * (grad[S4] - dot(S4, grad[S4]))
                    // grad[S4]   = grad[S5] @ vcur
                    // grad[S4]   = d[:D,id1,id2,id3] @ vcur
                    // grad[qcur] = grad[S1]   @ kcur
                    // grad[vcur] = grad[S5].T @ S4
                    // grad[vcur] = d[:D,id1,id2,id3].T @ S4
                    //
                    // in post-order:
                    //
                    // S1         = qcur @ kcur.T
                    // S2         = S1 * scale
                    // S3         = diag_mask_inf(S2, P)
                    // S4         = softmax(S3)
                    // grad[S4]   = d[:D,id1,id2,id3] @ vcur
                    // grad[S3]   = S4 * (grad[S4] - dot(S4, grad[S4]))
                    // grad[S1]   = diag_mask_zero(grad[S3], P) * scale
                    // grad[qcur] = grad[S1]   @ kcur
                    // grad[kcur] = grad[S1].T @ qcur
                    // grad[vcur] = d[:D,id1,id2,id3].T @ S4
                    //
                    // using less variables (SM=S4):
                    //
                    // S             = diag_mask_inf(qcur @ kcur.T * scale, P)
                    // SM            = softmax(S)
                    // S             = d[:D,iq1,iq2,iq3] @ vcur
                    // dot_SM_gradSM = dot(SM, S)
                    // S             = SM * (S - dot(SM, S))
                    // S             = diag_mask_zero(S, P) * scale
                    //
                    // grad[q][:D,iq1,iq2,iq3] += S   @ kcur
                    // grad[k][:D,:M,ik2,ik3]  += S.T @ qcur
                    // grad[v][:M,:D,iv2,iv3]  += d[:D,id1,id2,id3].T @ SM
                }

                // S = gradSM = d[:D,id1,id2,id3] @ vcur[:,:,iv2,iv3]
                // S = d[:D,id1,id2,id3] @ vcur[:,:,iv2,iv3]
                // for ic:
                //   S[:M] += vcur[:M,ic,iv2,iv3] * d[ic,id1,id2,id3]
                // exclude known future zero S[..] values from operation
                ggml_vec_set_f32(masked_begin, S, 0);
                for (int64_t ic = 0; ic < D; ++ic) {
                    ggml_vec_mad_f32(masked_begin,
                            S,
                             (float *) ((char *) v->data + (          ic*nbv1  + iv2*nbv2 + iv3*nbv3)),
                            *(float *) ((char *) d->data + (ic*nbd0 + id1*nbd1 + id2*nbd2 + id3*nbd3)));
                }

                // S = SM * (S - dot(SM, S))
                float dot_SM_gradSM = 0;
                ggml_vec_dot_f32 (masked_begin, &dot_SM_gradSM, 0, SM, 0, S, 0, 1);
                ggml_vec_acc1_f32(M, S, -dot_SM_gradSM);
                ggml_vec_mul_f32 (masked_begin, S, S, SM);

                // S = diag_mask_zero(S, P) * scale
                // already done by above ggml_vec_set_f32

                // exclude known zero S[..] values from operation
                ggml_vec_scale_f32(masked_begin, S, scale);

                // S    shape [M,1]
                // SM   shape [M,1]
                // kcur shape [D,M]
                // qcur shape [D,1]
                // vcur shape [M,D]

                // grad[q][:D,iq1,iq2,iq3] += S @ kcur
                // grad[q][:D,iq1,iq2,iq3] += shape[M,1] @ shape[D,M]
                // for ic:
                //  grad[q][:D,iq1,iq2,iq3] += S[ic] * kcur[:D,ic,ik2,ik3]
                // exclude known zero S[..] values from loop
                for (int64_t ic = 0; ic < masked_begin; ++ic) {
                    ggml_vec_mad_f32(D,
                            (float *) ((char *) grad_q  + (iq1*nbgq1 + iq2*nbgq2  + iq3*nbgq3)),
                            (float *) ((char *) k->data + (ic*nbk1   + ik2*nbk2   + ik3*nbk3)),
                            S[ic]);
                }

                // grad[k][:D,:M,iq2,iq3] += S.T @ qcur
                // for ic:
                //  grad[k][:D,ic,iq2,iq3] += S.T[0,ic] * qcur[:D,0]
                //  grad[k][:D,ic,iq2,iq3] += S[ic]     * qcur[:D,0]
                // exclude known zero S[..] values from loop
                for (int64_t ic = 0; ic < masked_begin; ++ic) {
                    ggml_vec_mad_f32(D,
                            (float *) ((char *) grad_k  + (ic*nbgk1  + ik2*nbgk2  + ik3*nbgk3)),
                            (float *) ((char *) q->data + (iq1*nbq1  + iq2*nbq2   + iq3*nbq3)),
                            S[ic]);
                }

                // grad[v][:M,:D,iv2,iv3] += d[:D,id1,id2,id3].T       @ SM
                // for ic:
                //  grad[v][:M,ic,iv2,iv3] += d[:D,id1,id2,id3].T[0,ic] * SM[:M]
                //  grad[v][:M,ic,iv2,iv3] += d[ic,id1,id2,id3]         * SM[:M]
                // exclude known zero SM[..] values from mad
                for (int64_t ic = 0; ic < D; ++ic) {
                    ggml_vec_mad_f32(masked_begin,
                            (float *) ((char *) grad_v   + (          ic*nbgv1 + iv2*nbgv2 + iv3*nbgv3)),
                            SM,
                            *(float *) ((char *) d->data + (ic*nbd0 + id1*nbd1 + id2*nbd2  + id3*nbd3)));
                }
            }
        }
    }
}

void ggml_compute_forward_flash_attn_back(
        const ggml_compute_params * params,
        const bool masked,
        ggml_tensor * dst) {

    const ggml_tensor * q = dst->src[0];

    switch (q->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_flash_attn_back_f32(params, masked, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_ssm_conv

// [AK-DTREE-2] one token of SSM_CONV over `ir` rows: window tap i0 of row i1 is s[i0 + i1*ncs].
// Chain and tree paths share this single (non-inlined) body so their FMA contraction is identical
// and a tree path is bit-identical to the chain op.
static __attribute__((noinline)) void ggml_ssm_conv_rows_f32(
        const float * s, int ncs, const float * c, int nc, float * x, int ir) {
    int i1 = 0;
#if defined(__AVX512F__)
    if (nc == 4 && ir >= 16) {
        const __m512i idx_unperm = _mm512_set_epi32(
            15, 11, 7, 3, 14, 10, 6, 2, 13, 9, 5, 1, 12, 8, 4, 0);
        auto transpose4x4_zmm = [](__m512 z0, __m512 z1, __m512 z2, __m512 z3,
                                   __m512 & col0, __m512 & col1, __m512 & col2, __m512 & col3) {
            const __m512 t0 = _mm512_unpacklo_ps(z0, z1);
            const __m512 t1 = _mm512_unpackhi_ps(z0, z1);
            const __m512 t2 = _mm512_unpacklo_ps(z2, z3);
            const __m512 t3 = _mm512_unpackhi_ps(z2, z3);
            col0 = _mm512_shuffle_ps(t0, t2, 0x44);
            col1 = _mm512_shuffle_ps(t0, t2, 0xEE);
            col2 = _mm512_shuffle_ps(t1, t3, 0x44);
            col3 = _mm512_shuffle_ps(t1, t3, 0xEE);
        };
        auto load4_rows_s = [&](int base) -> __m512 {
            __m512 v = _mm512_castps128_ps512(_mm_loadu_ps(s + (base + 0) * ncs));
            v = _mm512_insertf32x4(v, _mm_loadu_ps(s + (base + 1) * ncs), 1);
            v = _mm512_insertf32x4(v, _mm_loadu_ps(s + (base + 2) * ncs), 2);
            v = _mm512_insertf32x4(v, _mm_loadu_ps(s + (base + 3) * ncs), 3);
            return v;
        };
        if (ncs == 4) {
            for (; i1 + 15 < ir; i1 += 16) {
                __m512 c0, c1, c2, c3, s0, s1, s2, s3;
                transpose4x4_zmm(
                    _mm512_loadu_ps(c + (i1 +  0) * 4), _mm512_loadu_ps(c + (i1 +  4) * 4),
                    _mm512_loadu_ps(c + (i1 +  8) * 4), _mm512_loadu_ps(c + (i1 + 12) * 4),
                    c0, c1, c2, c3);
                transpose4x4_zmm(
                    _mm512_loadu_ps(s + (i1 +  0) * 4), _mm512_loadu_ps(s + (i1 +  4) * 4),
                    _mm512_loadu_ps(s + (i1 +  8) * 4), _mm512_loadu_ps(s + (i1 + 12) * 4),
                    s0, s1, s2, s3);
                __m512 acc = _mm512_mul_ps(s0, c0);
                acc = _mm512_fmadd_ps(s1, c1, acc);
                acc = _mm512_fmadd_ps(s2, c2, acc);
                acc = _mm512_fmadd_ps(s3, c3, acc);
                _mm512_storeu_ps(x + i1, _mm512_permutexvar_ps(idx_unperm, acc));
            }
        } else {
            for (; i1 + 15 < ir; i1 += 16) {
                __m512 c0, c1, c2, c3, s0, s1, s2, s3;
                transpose4x4_zmm(
                    _mm512_loadu_ps(c + (i1 +  0) * 4), _mm512_loadu_ps(c + (i1 +  4) * 4),
                    _mm512_loadu_ps(c + (i1 +  8) * 4), _mm512_loadu_ps(c + (i1 + 12) * 4),
                    c0, c1, c2, c3);
                transpose4x4_zmm(
                    load4_rows_s(i1 + 0), load4_rows_s(i1 + 4),
                    load4_rows_s(i1 + 8), load4_rows_s(i1 + 12),
                    s0, s1, s2, s3);
                __m512 acc = _mm512_mul_ps(s0, c0);
                acc = _mm512_fmadd_ps(s1, c1, acc);
                acc = _mm512_fmadd_ps(s2, c2, acc);
                acc = _mm512_fmadd_ps(s3, c3, acc);
                _mm512_storeu_ps(x + i1, _mm512_permutexvar_ps(idx_unperm, acc));
            }
        }
    }
#endif
    for (; i1 < ir; ++i1) {
        // NOTE: not using ggml_vec_dot_f32, because its sum is in double precision
        float sumf = 0.0f;
        for (int i0 = 0; i0 < nc; ++i0) {
            sumf += s[i0 + i1*ncs] * c[i0 + i1*nc];
        }
        x[i1] = sumf;
    }
}

static void ggml_compute_forward_ssm_conv_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst, const ggml_tensor * bias = nullptr) {
    const ggml_tensor * src0 = dst->src[0]; // conv_x
    const ggml_tensor * src1 = dst->src[1]; // conv1d.weight

    const int ith = params->ith;
    const int nth = params->nth;

    // [DTREE-ROUND-OVERHEAD-2] fused tree layout: src0 = conv history [nc-1, nr, n_s], src3 = x [nr, n_t, n_s],
    // src4 = conv-state scatter destination [(nc-1)*nr, n_t, n_s] (column n_t-1-c = state after column c)
    if (ggml_get_op_params_i32(dst, 0) == 1) {
        const ggml_tensor * par_t = dst->src[2];
        const ggml_tensor * xs    = dst->src[3];
        const ggml_tensor * sd    = dst->src[4];
        const int nc  = src1->ne[0];
        const int nk  = nc - 1;
        const int nr  = src1->ne[1];
        const int n_t = dst->ne[1];
        const int n_s = dst->ne[2];
        GGML_ASSERT(nc <= 16);
        const int dr  = (nr + nth - 1)/nth;
        const int ir0 = dr*ith;
        const int ir1 = MIN(ir0 + dr, nr);
        const int ir  = ir1 - ir0;
        if (ir <= 0) {
            return;
        }
        // tap source of window position pos: pos < nk -> history column pos, else token pos - nk
        std::vector<float> hist((size_t) nk * ir);
        std::vector<float> win((size_t) nc * ir);
        int widx[16];
        for (int i3 = 0; i3 < n_s; ++i3) {
            const int32_t * par = (const int32_t *) ((const char *) par_t->data + i3*par_t->nb[1]);
            const float * h = (const float *) ((const char *) src0->data + i3*src0->nb[2]);
            // read the history before any state write (the scatter may alias it)
            for (int i1 = 0; i1 < ir; ++i1) {
                for (int j = 0; j < nk; ++j) {
                    hist[j + i1*nk] = h[j + (ir0 + i1)*nk];
                }
            }
            const float * c = (const float *) ((const char *) src1->data + ir0*(src1->nb[1]));
            for (int i2 = 0; i2 < n_t; ++i2) {
                int pos = i2 + nk;
                widx[nc - 1] = pos;
                for (int w = nc - 2; w >= 0; --w) {
                    if (pos >= nk) {
                        const int p = par[pos - nk];
                        GGML_ASSERT(p < pos - nk);
                        pos = p >= 0 ? p + nk : nk - 1;
                    } else {
                        pos = pos - 1;
                    }
                    widx[w] = pos;
                }
                for (int i1 = 0; i1 < ir; ++i1) {
                    for (int i0 = 0; i0 < nc; ++i0) {
                        const int q = widx[i0];
                        win[i0 + i1*nc] = q < nk ? hist[q + i1*nk]
                            : *(const float *) ((const char *) xs->data + (ir0 + i1)*sizeof(float) + (q - nk)*xs->nb[1] + i3*xs->nb[2]);
                    }
                }
                float * x = (float *) ((char *) dst->data + ir0*(dst->nb[0]) + i2*(dst->nb[1]) + i3*(dst->nb[2]));
                ggml_ssm_conv_rows_f32(win.data(), nc, c, nc, x, ir);
                float * st = (float *) ((char *) sd->data + (size_t) (n_t - 1 - i2)*sd->nb[1] + i3*sd->nb[2]);
                for (int i1 = 0; i1 < ir; ++i1) {
                    for (int j = 0; j < nk; ++j) {
                        st[j + (ir0 + i1)*nk] = win[1 + j + i1*nc];
                    }
                }
            }
        }
        return;
    }

    const int nc  = src1->ne[0]; // d_conv
    const int ncs = src0->ne[0]; // d_conv - 1 + n_t
    const int nr  = src0->ne[1]; // d_inner
    const int n_t =  dst->ne[1]; // tokens per sequence
    const int n_s =  dst->ne[2]; // number of sequences in the batch

    GGML_ASSERT( dst->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0]*sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);
    const int ir  = ir1 - ir0;

    // [AK-DTREE-2] tree mode: src[2] = parent [n_t, n_s] (I32). Window of token t = its nc-1
    // nearest ancestors (then conv history) + t, in the chain's summation order.
    const ggml_tensor * src2 = dst->src[2];
    if (src2 != nullptr) {
        GGML_ASSERT(src2->type == GGML_TYPE_I32);
        GGML_ASSERT(nc <= 16);
        int widx[16];
        for (int i3 = 0; i3 < n_s; ++i3) {
            const int32_t * par = (const int32_t *) ((const char *) src2->data + i3*src2->nb[1]);
            for (int i2 = 0; i2 < n_t; ++i2) {
                // sx column index of each window tap, oldest first
                int pos = i2 + nc - 1;
                widx[nc - 1] = pos;
                bool contiguous = true;
                for (int w = nc - 2; w >= 0; --w) {
                    if (pos >= nc - 1) {
                        const int p = par[pos - (nc - 1)];
                        GGML_ASSERT(p < pos - (nc - 1));
                        pos = p >= 0 ? p + nc - 1 : nc - 2;
                    } else {
                        pos = pos - 1;
                    }
                    widx[w] = pos;
                    if (pos + 1 != widx[w + 1]) {
                        contiguous = false;
                    }
                }
                const float * s = (const float *) ((const char *) src0->data + ir0*(src0->nb[1]) + i3*(src0->nb[2]));
                const float * c = (const float *) ((const char *) src1->data + ir0*(src1->nb[1]));
                float * x = (float *) ((char *) dst->data + ir0*(dst->nb[0]) + i2*(dst->nb[1]) + i3*(dst->nb[2]));
                if (contiguous) {
                    ggml_ssm_conv_rows_f32(s + widx[0], ncs, c, nc, x, ir);
                } else {
                    int i1 = 0;
#if defined(__AVX512F__)
                    // [OPT-93] GGML_CPU_SSM_CONV_TREE_AVX512=1: same mul + fmadd chain as ggml_ssm_conv_rows_f32 (bit-exact)
                    static std::atomic<int> opt93_env{-1};
                    int opt93 = opt93_env.load(std::memory_order_relaxed);
                    if (opt93 < 0) {
                        const char * e = getenv("GGML_CPU_SSM_CONV_TREE_AVX512");
                        opt93 = (e && atoi(e) == 1) ? 1 : 0;
                        opt93_env.store(opt93, std::memory_order_relaxed);
                    }
                    if (opt93 == 1 && !params->use_ref && nc == 4 && ncs <= 16 && ir >= 16) {
                        // per row: masked row load + permute pulls the 4 window taps into the low lane;
                        // 4x4 transposes then give tap-major vectors for s and c
                        const __m512i ix  = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29);
                        const __m512i ix2 = _mm512_add_epi32(ix, _mm512_set1_epi32(2));
                        const __m512i wv  = _mm512_setr_epi32(widx[0], widx[1], widx[2], widx[3], 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
                        const __mmask16 lm = (__mmask16) ((1u << ncs) - 1);
                        auto tr = [&](__m512 r0, __m512 r1, __m512 r2, __m512 r3,
                                      __m512 & t0, __m512 & t1, __m512 & t2, __m512 & t3) {
                            const __m512 l01 = _mm512_permutex2var_ps(r0, ix,  r1);
                            const __m512 h01 = _mm512_permutex2var_ps(r2, ix,  r3);
                            const __m512 l23 = _mm512_permutex2var_ps(r0, ix2, r1);
                            const __m512 h23 = _mm512_permutex2var_ps(r2, ix2, r3);
                            t0 = _mm512_shuffle_f32x4(l01, h01, 0x44);
                            t1 = _mm512_shuffle_f32x4(l01, h01, 0xEE);
                            t2 = _mm512_shuffle_f32x4(l23, h23, 0x44);
                            t3 = _mm512_shuffle_f32x4(l23, h23, 0xEE);
                        };
                        for (; i1 + 15 < ir; i1 += 16) {
                            const float * sb = s + (size_t) i1*ncs;
                            const float * cb = c + (size_t) i1*4;
                            __m512 r[4];
                            for (int q = 0; q < 4; ++q) {
                                __m512 z = _mm512_castps128_ps512(_mm512_castps512_ps128(
                                    _mm512_permutexvar_ps(wv, _mm512_maskz_loadu_ps(lm, sb + (size_t) (4*q + 0)*ncs))));
                                for (int u = 1; u < 4; ++u) {
                                    const __m128 w = _mm512_castps512_ps128(
                                        _mm512_permutexvar_ps(wv, _mm512_maskz_loadu_ps(lm, sb + (size_t) (4*q + u)*ncs)));
                                    z = u == 1 ? _mm512_insertf32x4(z, w, 1) : u == 2 ? _mm512_insertf32x4(z, w, 2) : _mm512_insertf32x4(z, w, 3);
                                }
                                r[q] = z;
                            }
                            __m512 c0, c1, c2, c3, s0, s1, s2, s3;
                            tr(_mm512_loadu_ps(cb), _mm512_loadu_ps(cb + 16), _mm512_loadu_ps(cb + 32), _mm512_loadu_ps(cb + 48), c0, c1, c2, c3);
                            tr(r[0], r[1], r[2], r[3], s0, s1, s2, s3);
                            __m512 acc = _mm512_mul_ps(s0, c0);
                            acc = _mm512_fmadd_ps(s1, c1, acc);
                            acc = _mm512_fmadd_ps(s2, c2, acc);
                            acc = _mm512_fmadd_ps(s3, c3, acc);
                            _mm512_storeu_ps(x + i1, acc);
                        }
                    }
#endif
                    for (; i1 < ir; ++i1) {
                        const float * si = s + i1*ncs;
                        const float * ci = c + i1*nc;
                        float sum = 0.0f;
                        for (int i0 = 0; i0 < nc; ++i0) {
                            sum += si[widx[i0]] * ci[i0];
                        }
                        x[i1] = sum;
                    }
                }
            }
        }
        return;
    }

    for (int i3 = 0; i3 < n_s; ++i3) {
        for (int i2 = 0; i2 < n_t; ++i2) {
            // {d_conv - 1 + n_t, d_inner, n_seqs}
            // sliding window
            const float * s = (const float *) ((const char *) src0->data + ir0*(src0->nb[1]) + i2*(src0->nb[0]) + i3*(src0->nb[2])); // {d_conv, d_inner, n_s}
            const float * c = (const float *) ((const char *) src1->data + ir0*(src1->nb[1])); // {d_conv, d_inner}
            float * x = (float *) ((char *) dst->data + ir0*(dst->nb[0]) + i2*(dst->nb[1]) + i3*(dst->nb[2])); // {d_inner, n_t, n_s}

            // TODO: transpose the output for smaller strides for big batches?
            ggml_ssm_conv_rows_f32(s, ncs, c, nc, x, ir);
            if (bias && ir > 0) {
                ggml_vec_add_f32(ir, x, x, (const float *) bias->data + ir0);
                ggml_vec_silu_f32(ir, x, x);
            }
        }
    }
}

void ggml_compute_forward_ssm_conv(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_ssm_conv_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

bool ggml_cpu_mamba2_fuse_enabled(void) {
    static std::atomic<int> cached{-1};
    int enabled = cached.load(std::memory_order_relaxed);
    if (enabled < 0) {
        const char * value = getenv("GGML_CPU_MAMBA2_FUSE");
        enabled = value && strcmp(value, "1") == 0;
        cached.store(enabled, std::memory_order_relaxed);
    }
    return enabled == 1;
}

void ggml_compute_forward_mamba2_conv(const ggml_compute_params * params,
        ggml_tensor * conv, const ggml_tensor * bias, ggml_tensor * out) {
    ggml_tensor dst = *conv;
    dst.data = out->data;
    ggml_compute_forward_ssm_conv_f32(params, &dst, bias);
}

void ggml_compute_forward_mamba2_tail(const ggml_compute_params * params,
        ggml_tensor * mul, ggml_tensor * add, ggml_tensor * gate,
        ggml_tensor * rms, ggml_tensor * out) {
    const ggml_tensor * x = mul->src[0];
    const ggml_tensor * d = mul->src[1];
    const ggml_tensor * scan = add->src[0];
    const ggml_tensor * z = gate->src[0];
    const int64_t rows = ggml_nrows(x);
    for (int64_t row = params->ith; row < rows; row += params->nth) {
        const int64_t head = row % x->ne[1];
        const float * xp = (const float *) x->data + row*x->ne[0];
        const float * yp = (const float *) scan->data + row*x->ne[0];
        const float * zp = (const float *) z->data + row*x->ne[0];
        const float dh = *(const float *) ((const char *) d->data + head*d->nb[1]);
        float tmp[64];
        float * dst = (float *) gate->data + row*x->ne[0];
        for (int k = 0; k < 64; ++k) { tmp[k] = xp[k] * dh; }
        ggml_vec_add_f32(64, tmp, yp, tmp);
        ggml_vec_swiglu_f32(64, dst, zp, tmp);
    }
    // The allocator may reuse z for out; finish every gate read before normalization writes.
    ggml_barrier(params->threadpool);
    ggml_compute_forward_rms_norm_mul_fused(params, rms, out);
}

// ggml_compute_forward_ssm_scan

// OPT-129: one Mamba-2 (scalar-A) state row update + y dot product.
// Arithmetic is identical (same op order / reduction tree) to the inline loop in
// ggml_compute_forward_ssm_scan_f32 so the sharded path is bit-exact.
static inline float ggml_ssm_scan_m2_row_f32(
        const float * s0r, float * sr, // may alias (s0 == s after the first token)
        const float * GGML_RESTRICT Bg, const float * GGML_RESTRICT Cg,
        const float dA, const float x_dt, const int64_t nc) {
    float sumf = 0.0f;
#if defined(GGML_SIMD)
    #if defined(__ARM_FEATURE_SVE)
    const int ggml_f32_epr = svcntw();
    const int ggml_f32_step = 1 * ggml_f32_epr;
    const int np = (nc & ~(ggml_f32_step - 1));
    GGML_F32_VEC sum = GGML_F32_VEC_ZERO;
    GGML_F32_VEC adA = GGML_F32_VEC_SET1(dA);
    GGML_F32_VEC axdt = GGML_F32_VEC_SET1(x_dt);
    for (int i = 0; i < np; i += ggml_f32_step) {
        GGML_F32_VEC t0 = GGML_F32_VEC_LOAD(s0r + i);
        GGML_F32_VEC t1 = GGML_F32_VEC_LOAD(Bg + i);
        GGML_F32_VEC t2 = GGML_F32_VEC_LOAD(Cg + i);
        t0 = GGML_F32_VEC_MUL(t0, adA);
        t1 = GGML_F32_VEC_MUL(t1, axdt);
        t0 = GGML_F32_VEC_ADD(t0, t1);
        sum = GGML_F32_VEC_FMA(sum, t0, t2);
        GGML_F32_VEC_STORE(sr + i, t0);
    }
    sumf = GGML_F32xt_REDUCE_ONE(sum);
    #elif defined(__riscv_v_intrinsic)
    const int np = 0;
    #else
    const int np = (nc & ~(GGML_F32_STEP - 1));
    GGML_F32_VEC sum[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };
    GGML_F32_VEC adA = GGML_F32_VEC_SET1(dA);
    GGML_F32_VEC axdt = GGML_F32_VEC_SET1(x_dt);
    GGML_F32_VEC ax[GGML_F32_ARR];
    GGML_F32_VEC ay[GGML_F32_ARR];
    GGML_F32_VEC az[GGML_F32_ARR];
    for (int i = 0; i < np; i += GGML_F32_STEP) {
        for (int j = 0; j < GGML_F32_ARR; j++) {
            ax[j] = GGML_F32_VEC_LOAD(s0r + i + j*GGML_F32_EPR);
            ay[j] = GGML_F32_VEC_LOAD(Bg + i + j*GGML_F32_EPR);
            az[j] = GGML_F32_VEC_LOAD(Cg + i + j*GGML_F32_EPR);
            ax[j] = GGML_F32_VEC_MUL(ax[j], adA);
            ay[j] = GGML_F32_VEC_MUL(ay[j], axdt);
            ax[j] = GGML_F32_VEC_ADD(ax[j], ay[j]);
            sum[j] = GGML_F32_VEC_FMA(sum[j], ax[j], az[j]);
            GGML_F32_VEC_STORE(sr + i + j*GGML_F32_EPR, ax[j]);
        }
    }
    GGML_F32_VEC_REDUCE(sumf, sum);
    #endif
#else
    const int np = 0;
#endif
    for (int64_t i0 = np; i0 < nc; ++i0) {
        const float state = (s0r[i0] * dA) + (Bg[i0] * x_dt);
        sumf += state * Cg[i0];
        sr[i0] = state;
    }
    return sumf;
}

// OPT-129: GGML_CPU_MAMBA2_SCAN_SHARD=1 - flatten Mamba-2 SSM_SCAN work over
// (seq, head, dim-row tile) tasks so all threads get balanced work even when
// nh < nth, and iterate tokens inside each task so the tile's state (<= 8 KiB
// for d_state=128) stays L1-resident across multi-token prefill/verify.
// Tasks are independent (each writes disjoint state rows, y elements and
// snapshot rows), so no barrier is needed - same as the head-sharded path.
static void ggml_compute_forward_ssm_scan_f32_m2_shard(
        const ggml_compute_params * params, ggml_tensor * dst,
        const int64_t nc, const int64_t nr, const int64_t nh, const int64_t ng,
        const int64_t nt, const int64_t ns, const int64_t K, const int64_t s_off) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];
    const ggml_tensor * src3 = dst->src[3];
    const ggml_tensor * src4 = dst->src[4];
    const ggml_tensor * src5 = dst->src[5];
    const int32_t * ids = (const int32_t *) dst->src[6]->data;

    const int ith = params->ith;
    const int nth = params->nth;

    // row tile: 16 rows (8 KiB state at d_state=128) for multi-token scans (whole
    // head for single-token decode, where there is no cross-token reuse), shrunk
    // to >= 4 rows until there are >= 8 tasks per thread. Tiles start at multiples
    // of tr*nc floats, i.e. 64B-aligned state rows whenever nc*4 % 64 == 0.
    int64_t tr = nt == 1 ? nr : MIN((int64_t) 16, nr);
    while (tr > 4 && ns*nh*((nr + tr - 1)/tr) < 8*(int64_t) nth) {
        tr /= 2;
    }
    const int64_t ntiles = (nr + tr - 1)/tr;
    const int64_t ntask  = ns*nh*ntiles;
    const int64_t t0 = (ntask*ith)/nth;
    const int64_t t1 = (ntask*(ith + 1))/nth;

    const float * A = (const float *) src3->data; // {1, nh}

    // OPT-131 (GGML_CPU_MAMBA2_STATE_FWD=1): the state CPY is skipped, so state slot k of seq i3 must go
    // straight to its cache row fwd_out->data + i3*nb[1] + k*nb[2] (same rows/offsets the unsharded path
    // uses). Setup guarantees the destination rows are pairwise disjoint and never alias another seq's
    // source row; the only allowed alias is exact in-place s0 == slot-0 row of the same seq, which is safe
    // here because each task reads and writes the very same [h, r0..r1) element range of that row.
    const ggml_tensor * fwd_out = ggml_cpu_ssm_fwd_lookup(params, dst);

    for (int64_t t = t0; t < t1; ++t) {
        const int64_t i3  = t/(nh*ntiles);
        const int64_t rem = t - i3*nh*ntiles;
        const int64_t h   = rem/ntiles;
        const int64_t r0  = (rem - h*ntiles)*tr;
        const int64_t r1  = MIN(r0 + tr, nr);
        const int64_t g   = h/(nh/ng);

        const float * s0 = (const float *) ((const char *) src0->data + ids[i3]*(src0->nb[3]));
              float * s  = fwd_out != nullptr
                  ? (float *) ((char *) fwd_out->data + (size_t) i3*fwd_out->nb[1])
                  : (float *) ((char *) dst->data  + i3*(src0->nb[3]) + s_off);

        for (int64_t i2 = 0; i2 < nt; ++i2) {
            const float * x  = (const float *) ((const char *) src1->data + i2*(src1->nb[2]) + i3*(src1->nb[3]));
            const float * dt = (const float *) ((const char *) src2->data + i2*(src2->nb[1]) + i3*(src2->nb[2]));
            const float * B  = (const float *) ((const char *) src4->data + i2*(src4->nb[2]) + i3*(src4->nb[3]));
            const float * C  = (const float *) ((const char *) src5->data + i2*(src5->nb[2]) + i3*(src5->nb[3]));
                  float * y  = (      float *) ((      char *) dst->data + i2*(nh*nr*sizeof(float)) + i3*(nt*nh*nr*sizeof(float)));

            const float dt_soft_plus = ggml_compute_softplus_f32(dt[h]);
            const float dA = expf(dt_soft_plus * A[h]);

            for (int64_t i1 = r0; i1 < r1; ++i1) {
                const int64_t ii = i1 + h*nr;
                const float x_dt = x[ii] * dt_soft_plus;
                y[ii] = ggml_ssm_scan_m2_row_f32(s0 + ii*nc, s + ii*nc, B + g*nc, C + g*nc, dA, x_dt, nc);
            }

            const int64_t slot = nt - 1 - i2;
            if (K > 1 && slot > 0 && slot < K) {
                char * s_snapshot = fwd_out != nullptr
                    ? (char *) fwd_out->data + (size_t) i3*fwd_out->nb[1] + (size_t) slot*fwd_out->nb[2]
                    : (char *) dst->data + s_off + (slot*ns + i3)*(src0->nb[3]);
                const size_t off = h*src0->nb[2] + r0*nc*sizeof(float);
                memcpy(s_snapshot + off, (const char *) s + off, (r1 - r0)*nc*sizeof(float));
            }
            s0 = s;
        }
    }
}

static void ggml_compute_forward_ssm_scan_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0]; // s  {d_state, dim, n_head, n_seqs+}
    const ggml_tensor * src1 = dst->src[1]; // x  {dim, n_head, n_seq_tokens, n_seqs}
    const ggml_tensor * src2 = dst->src[2]; // dt {n_head, n_seq_tokens, n_seqs}
    const ggml_tensor * src3 = dst->src[3]; // A  {d_state, n_head} or {1, n_head}
    const ggml_tensor * src4 = dst->src[4]; // B  {d_state, n_group, n_seq_tokens, n_seqs}
    const ggml_tensor * src5 = dst->src[5]; // C  {d_state, n_group, n_seq_tokens, n_seqs}
    const ggml_tensor * src6 = dst->src[6]; // ids {n_seqs}

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nc = src0->ne[0]; // d_state
    const int64_t nr = src0->ne[1]; // dim
    const int64_t nh = src1->ne[1]; // n_head
    const int64_t ng = src4->ne[1];
    const int64_t nt = src1->ne[2]; // number of tokens per sequence
    const int64_t ns = src1->ne[3]; // number of sequences in the batch
    const int64_t K  = ggml_get_op_params_i32(dst, 0);

    // can't use ggml_nbytes because src1 is not necessarily contiguous
    const int64_t s_off = ggml_nelements(src1) * ggml_element_size(src1);

    GGML_ASSERT(K >= 1);
    GGML_ASSERT(ggml_nelements(src1) + K*nc*nr*nh*ns == ggml_nelements(dst));
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src2->nb[0] == sizeof(float));
    GGML_ASSERT(src3->nb[0] == sizeof(float));
    GGML_ASSERT(src4->nb[0] == sizeof(float));
    GGML_ASSERT(src5->nb[0] == sizeof(float));
    GGML_ASSERT(src6->nb[0] == sizeof(int32_t));
    GGML_ASSERT(nh % ng == 0);
    GGML_ASSERT(src3->ne[0] == 1 || K == 1);

    // single-token decode with an already balanced head split gains nothing from tiling
    if (src3->ne[0] == 1 && !params->use_ref && !(nt == 1 && nh % nth == 0)) {
        static std::atomic<int> mamba2_shard_cached{-1};
        if (src0->nb[1] == nc*sizeof(float) && src0->nb[2] == nr*nc*sizeof(float) &&
            src3->nb[1] == sizeof(float) &&
            ggml_opt_enabled(mamba2_shard_cached, "GGML_CPU_MAMBA2_SCAN_SHARD")) {
            ggml_compute_forward_ssm_scan_f32_m2_shard(params, dst, nc, nr, nh, ng, nt, ns, K, s_off);
            return;
        }
    }

    // heads per thread
    const int dh = (nh + nth - 1)/nth;

    // head range for this thread
    const int ih0 = dh*ith;
    const int ih1 = MIN(ih0 + dh, nh);

    const int32_t * ids = (const int32_t *) src6->data;

#if defined(__AVX512F__) && defined(__AVX512DQ__) && !defined(__ARM_FEATURE_SVE)
    // OPT-112: env-gated AVX-512 Mamba-1 SSM_SCAN (vector expf + state FMA + dot)
    static std::atomic<int> ssm_scan_cached{-1};
    const bool ssm_avx512 = !params->use_ref && ggml_opt_enabled(ssm_scan_cached, "GGML_CPU_SSM_SCAN_EXPF_AVX512");
#endif

    // OPT-131 (GGML_CPU_MAMBA2_STATE_FWD=1): state slot k of seq i3 goes straight to the cache row of the
    // elided CPY (fwd_out->data + i3*nb[1] + k*nb[2]) instead of dst's state region.
    const ggml_tensor * fwd_out = ggml_cpu_ssm_fwd_lookup(params, dst);

    for (int i3 = 0; i3 < ns; ++i3) {
        const float * s0 = (const float *) ((const char *) src0->data + ids[i3]*(src0->nb[3])); // {d_state, dim, nh, ns}
              float * s  = fwd_out != nullptr
                  ? (float *) ((char *) fwd_out->data + (size_t) i3*fwd_out->nb[1])
                  : (float *) ((char *) dst->data  + i3*(src0->nb[3]) + s_off); // {d_state, dim, nh, ns}

        for (int i2 = 0; i2 < nt; ++i2) {
            const float * x  = (const float *) ((const char *) src1->data + i2*(src1->nb[2]) + i3*(src1->nb[3])); // {dim, nh, nt, ns}
            const float * dt = (const float *) ((const char *) src2->data + i2*(src2->nb[1]) + i3*(src2->nb[2])); // {nh, nt, ns}
            const float * A  = (const float *) ((const char *) src3->data); // {d_state, nh} or {1, nh}
            const float * B  = (const float *) ((const char *) src4->data + i2*(src4->nb[2]) + i3*(src4->nb[3])); // {d_state, ng, nt, ns}
            const float * C  = (const float *) ((const char *) src5->data + i2*(src5->nb[2]) + i3*(src5->nb[3])); // {d_state, ng, nt, ns}
                  float * y  = (      float *) ((      char *) dst->data + i2*(nh*nr*sizeof(float)) + i3*(nt*nh*nr*sizeof(float))); // {dim, nh, nt, ns}

            if (src3->ne[0] == 1) {
                // Mamba-2 has a scalar decay factor per head; dA can be outside the state-wise loop

                // n_head
                for (int h = ih0; h < ih1; ++h) {
                    // ref: https://github.com/state-spaces/mamba/blob/62db608da60f6fc790b8ed9f4b3225e95ca15fde/mamba_ssm/ops/triton/softplus.py#L16
                    const float dt_soft_plus = ggml_compute_softplus_f32(dt[h]);
                    const float dA = expf(dt_soft_plus * A[h]);
                    const int g = h / (nh / ng); // repeat_interleave

                    // dim
                    for (int i1 = 0; i1 < nr; ++i1) {
                        const int ii = i1 + h*nr;
                        const float x_dt = x[ii] * dt_soft_plus;
                        float sumf = 0.0f;
#if defined(GGML_SIMD)
    #if defined(__ARM_FEATURE_SVE)
                        const int ggml_f32_epr = svcntw();
                        const int ggml_f32_step = 1 * ggml_f32_epr;

                        const int np = (nc & ~(ggml_f32_step - 1));

                        GGML_F32_VEC sum = GGML_F32_VEC_ZERO;

                        GGML_F32_VEC adA = GGML_F32_VEC_SET1(dA);
                        GGML_F32_VEC axdt = GGML_F32_VEC_SET1(x_dt);

                        for (int i = 0; i < np; i += ggml_f32_step) {
                            // TODO: maybe unroll more?
                            for (int j = 0; j < 1; j++) {
                                GGML_F32_VEC t0 = GGML_F32_VEC_LOAD(s0 + i + j*ggml_f32_epr + ii*nc);
                                GGML_F32_VEC t1 = GGML_F32_VEC_LOAD(B + i + j*ggml_f32_epr + g*nc);
                                GGML_F32_VEC t2 = GGML_F32_VEC_LOAD(C + i + j*ggml_f32_epr + g*nc);

                                t0 = GGML_F32_VEC_MUL(t0, adA);
                                t1 = GGML_F32_VEC_MUL(t1, axdt);

                                t0 = GGML_F32_VEC_ADD(t0, t1);

                                sum = GGML_F32_VEC_FMA(sum, t0, t2);

                                GGML_F32_VEC_STORE(s + i + j*ggml_f32_epr + ii*nc, t0);
                            }
                        }

                        sumf = GGML_F32xt_REDUCE_ONE(sum);
    #elif defined(__riscv_v_intrinsic)
                        // todo: RVV implementation
                        const int np = 0;
    #else
                        const int np = (nc & ~(GGML_F32_STEP - 1));

                        GGML_F32_VEC sum[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };

                        GGML_F32_VEC adA = GGML_F32_VEC_SET1(dA);
                        GGML_F32_VEC axdt = GGML_F32_VEC_SET1(x_dt);

                        GGML_F32_VEC ax[GGML_F32_ARR];
                        GGML_F32_VEC ay[GGML_F32_ARR];
                        GGML_F32_VEC az[GGML_F32_ARR];

                        for (int i = 0; i < np; i += GGML_F32_STEP) {
                            for (int j = 0; j < GGML_F32_ARR; j++) {
                                ax[j] = GGML_F32_VEC_LOAD(s0 + i + j*GGML_F32_EPR + ii*nc);
                                ay[j] = GGML_F32_VEC_LOAD(B + i + j*GGML_F32_EPR + g*nc);
                                az[j] = GGML_F32_VEC_LOAD(C + i + j*GGML_F32_EPR + g*nc);

                                ax[j] = GGML_F32_VEC_MUL(ax[j], adA);
                                ay[j] = GGML_F32_VEC_MUL(ay[j], axdt);

                                ax[j] = GGML_F32_VEC_ADD(ax[j], ay[j]);

                                sum[j] = GGML_F32_VEC_FMA(sum[j], ax[j], az[j]);

                                GGML_F32_VEC_STORE(s + i + j*GGML_F32_EPR + ii*nc, ax[j]);
                            }
                        }

                        // reduce sum0..sum3 to sum0
                        GGML_F32_VEC_REDUCE(sumf, sum);
    #endif
#else
                        const int np = 0;
#endif
                        // d_state
                        for (int i0 = np; i0 < nc; ++i0) {
                            const int i = i0 + ii*nc;
                            const int ig = i0 + g*nc;
                            // state = prev_state * dA + dB * x
                            const float state = (s0[i] * dA) + (B[ig] * x_dt);
                            // y = rowwise_dotprod(state, C)
                            sumf += state * C[ig];
                            s[i] = state;
                        }
                        y[ii] = sumf;
                    }
                }
            } else {
                // Mamba-1 has an element-wise decay factor for the states

                // n_head
                for (int h = ih0; h < ih1; ++h) {
                    // ref: https://github.com/state-spaces/mamba/blob/62db608da60f6fc790b8ed9f4b3225e95ca15fde/mamba_ssm/ops/triton/softplus.py#L16
                    const float dt_soft_plus = ggml_compute_softplus_f32(dt[h]);
                    const int g = h / (nh / ng); // repeat_interleave

                    // dim
                    for (int i1 = 0; i1 < nr; ++i1) {
                        const int ii = i1 + h*nr;
                        const float x_dt = x[ii] * dt_soft_plus;
#if defined(__ARM_FEATURE_SVE)
                        svfloat32_t vx_dt = GGML_F32_VEC_SET1(x_dt);
                        svfloat32_t vdt_soft_plus = GGML_F32_VEC_SET1(dt_soft_plus);
                        svfloat32_t r1_vector = GGML_F32_VEC_ZERO;

                        // d_state
                        // TODO: what happens when (d_state % svcntw()) != 0?
                        for (int64_t k = 0; k < nc; k += svcntw()) {
                            svfloat32_t vA = GGML_F32_VEC_LOAD(&A[h*nc + k]);
                            svfloat32_t vB = GGML_F32_VEC_LOAD(&B[k + g*nc]);
                            svfloat32_t vC = GGML_F32_VEC_LOAD(&C[k + g*nc]);
                            svfloat32_t vs0 = GGML_F32_VEC_LOAD(&s0[ii*nc + k]);

                            svfloat32_t t1 = GGML_F32_VEC_MUL(vdt_soft_plus, vA);
                            t1 = exp_ps_sve(svptrue_b32(), t1);
                            svfloat32_t t2 = GGML_F32_VEC_MUL(vx_dt, vB);

                            vs0 = GGML_F32_VEC_FMA(t2, vs0, t1);
                            r1_vector = GGML_F32_VEC_ADD(GGML_F32_VEC_MUL(vs0, vC), r1_vector);

                            GGML_F32_VEC_STORE(&s[ii*nc + k], vs0);
                        }
                        y[ii] = GGML_F32xt_REDUCE_ONE(r1_vector);
#else
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                        if (ssm_avx512) {
                            const __m512 vdt  = _mm512_set1_ps(dt_soft_plus);
                            const __m512 vxdt = _mm512_set1_ps(x_dt);
                            __m512 acc = _mm512_setzero_ps();
                            for (int64_t i0 = 0; i0 < nc; i0 += 16) {
                                const __mmask16 m = nc - i0 >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << (nc - i0)) - 1);
                                const __m512 vA = _mm512_maskz_loadu_ps(m, A  + i0 + h*nc);
                                const __m512 vB = _mm512_maskz_loadu_ps(m, B  + i0 + g*nc);
                                const __m512 vC = _mm512_maskz_loadu_ps(m, C  + i0 + g*nc);
                                const __m512 vs = _mm512_maskz_loadu_ps(m, s0 + i0 + ii*nc);
                                const __m512 st = _mm512_fmadd_ps(vs, ggml_v_expf(_mm512_mul_ps(vdt, vA)), _mm512_mul_ps(vB, vxdt));
                                acc = _mm512_mask3_fmadd_ps(st, vC, acc, m);
                                _mm512_mask_storeu_ps(s + i0 + ii*nc, m, st);
                            }
                            y[ii] = _mm512_reduce_add_ps(acc);
                            continue;
                        }
#endif
                        float sumf = 0.0f;
                        // NOTE: can't really use GGML_SIMD here because d_state is usually 16
                        //       and also because expf is used within the loop.
                        // d_state
                        for (int i0 = 0; i0 < nc; ++i0) {
                            const int i = i0 + ii*nc;
                            const int ig = i0 + g*nc;
                            // state = prev_state * dA + dB * x
                            const float state = (s0[i] * expf(dt_soft_plus * A[i0 + h*nc])) + (B[ig] * x_dt);
                            // y = rowwise_dotprod(state, C)
                            sumf += state * C[ig];
                            s[i] = state;
                        }
                        y[ii] = sumf;
#endif
                    }
                }
            }
            const int64_t slot = nt - 1 - i2;
            if (K > 1 && slot > 0 && slot < K) {
                float * s_snapshot = fwd_out != nullptr
                    ? (float *) ((char *) fwd_out->data + (size_t) i3*fwd_out->nb[1] + (size_t) slot*fwd_out->nb[2])
                    : (float *) ((char *) dst->data + s_off + (slot*ns + i3)*(src0->nb[3]));
                for (int h = ih0; h < ih1; ++h) {
                    memcpy((char *) s_snapshot + h*src0->nb[2], (char *) s + h*src0->nb[2], src0->nb[2]);
                }
            }
            // use the output as the source when it's not the first token-wise iteration
            s0 = s;
        }
    }
}

void ggml_compute_forward_ssm_scan(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_ssm_scan_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_win_part

static void ggml_compute_forward_win_part_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    GGML_UNUSED(params);

    const ggml_tensor * src0 = dst->src[0];

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)

    const int32_t nep0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t nep1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t w    = ((const int32_t *)(dst->op_params))[2];

    assert(ne00 == ne0);
    assert(ne3  == nep0*nep1);

    // TODO: optimize / multi-thread
    for (int py = 0; py < nep1; ++py) {
        for (int px = 0; px < nep0; ++px) {
            const int64_t i3 = py*nep0 + px;
            for (int64_t i2 = 0; i2 < ne2; ++i2) {
                for (int64_t i1 = 0; i1 < ne1; ++i1) {
                    for (int64_t i0 = 0; i0 < ne0; ++i0) {
                        const int64_t i02 = py*w + i2;
                        const int64_t i01 = px*w + i1;
                        const int64_t i00 = i0;

                        const int64_t i = i3*ne2*ne1*ne0 + i2*ne1*ne0    + i1*ne0   + i0;
                        const int64_t j =                  i02*ne01*ne00 + i01*ne00 + i00;

                        if (py*w + i2 >= ne02 || px*w + i1 >= ne01) {
                            ((float *) dst->data)[i] = 0.0f;
                        } else {
                            ((float *) dst->data)[i] = ((float *) src0->data)[j];
                        }
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_win_part(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_win_part_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_win_unpart

static void ggml_compute_forward_win_unpart_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    GGML_UNUSED(params);

    const ggml_tensor * src0 = dst->src[0];

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)

    const int32_t w = ((const int32_t *)(dst->op_params))[0];

    // padding
    const int px = (w - ne1%w)%w;
    //const int py = (w - ne2%w)%w;

    const int npx = (px + ne1)/w;
    //const int npy = (py + ne2)/w;

    assert(ne0 == ne00);

    // TODO: optimize / multi-thread
    for (int64_t i2 = 0; i2 < ne2; ++i2) {
        for (int64_t i1 = 0; i1 < ne1; ++i1) {
            for (int64_t i0 = 0; i0 < ne0; ++i0) {
                const int ip2 = i2/w;
                const int ip1 = i1/w;

                const int64_t i02 = i2%w;
                const int64_t i01 = i1%w;
                const int64_t i00 = i0;

                const int64_t i = (ip2*npx + ip1)*ne02*ne01*ne00 + i02*ne01*ne00 + i01*ne00 + i00;
                const int64_t j =                                  i2*ne1*ne0    + i1*ne0   + i0;

                ((float *) dst->data)[j] = ((float *) src0->data)[i];
            }
        }
    }
}

void ggml_compute_forward_win_unpart(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_win_unpart_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

//ggml_compute_forward_unary

void ggml_compute_forward_unary(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_unary_op op = ggml_get_unary_op(dst);

    switch (op) {
        case GGML_UNARY_OP_ABS:
            {
                ggml_compute_forward_abs(params, dst);
            } break;
        case GGML_UNARY_OP_SGN:
            {
                ggml_compute_forward_sgn(params, dst);
            } break;
        case GGML_UNARY_OP_NEG:
            {
                ggml_compute_forward_neg(params, dst);
            } break;
        case GGML_UNARY_OP_STEP:
            {
                ggml_compute_forward_step(params, dst);
            } break;
        case GGML_UNARY_OP_TANH:
            {
                ggml_compute_forward_tanh(params, dst);
            } break;
        case GGML_UNARY_OP_ELU:
            {
                ggml_compute_forward_elu(params, dst);
            } break;
        case GGML_UNARY_OP_RELU:
            {
                ggml_compute_forward_relu(params, dst);
            } break;
        case GGML_UNARY_OP_SIGMOID:
            {
                ggml_compute_forward_sigmoid(params, dst);
            } break;
        case GGML_UNARY_OP_GELU:
            {
                ggml_compute_forward_gelu(params, dst);
            } break;
        case GGML_UNARY_OP_GELU_ERF:
            {
                ggml_compute_forward_gelu_erf(params, dst);
            } break;
        case GGML_UNARY_OP_GELU_QUICK:
            {
                ggml_compute_forward_gelu_quick(params, dst);
            } break;
        case GGML_UNARY_OP_SILU:
            {
                ggml_compute_forward_silu(params, dst);
            } break;
        case GGML_UNARY_OP_HARDSWISH:
            {
                ggml_compute_forward_hardswish(params, dst);
            } break;
        case GGML_UNARY_OP_HARDSIGMOID:
            {
                ggml_compute_forward_hardsigmoid(params, dst);
            } break;
        case GGML_UNARY_OP_EXP:
            {
                ggml_compute_forward_exp(params, dst);
            } break;
        case GGML_UNARY_OP_FLOOR:
            {
                ggml_compute_forward_floor(params, dst);
            } break;
        case GGML_UNARY_OP_CEIL:
            {
                ggml_compute_forward_ceil(params, dst);
            } break;
        case GGML_UNARY_OP_ROUND:
            {
                ggml_compute_forward_round(params, dst);
            } break;
        case GGML_UNARY_OP_TRUNC:
            {
                ggml_compute_forward_trunc(params, dst);
            } break;
        case GGML_UNARY_OP_XIELU:
            {
                ggml_compute_forward_xielu(params, dst);
            } break;
        case GGML_UNARY_OP_EXPM1:
            {
                ggml_compute_forward_expm1(params, dst);
            } break;
        case GGML_UNARY_OP_SOFTPLUS:
            {
                ggml_compute_forward_softplus(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

//ggml_compute_forward_glu

void ggml_compute_forward_glu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_glu_op op = ggml_get_glu_op(dst);

    switch (op) {
        case GGML_GLU_OP_REGLU:
            {
                ggml_compute_forward_reglu(params, dst);
            } break;
        case GGML_GLU_OP_GEGLU:
            {
                ggml_compute_forward_geglu(params, dst);
            } break;
        case GGML_GLU_OP_SWIGLU:
            {
                ggml_compute_forward_swiglu(params, dst);
            } break;
        case GGML_GLU_OP_SWIGLU_OAI:
            {
                ggml_compute_forward_swiglu_oai(params, dst);
            } break;
        case GGML_GLU_OP_GEGLU_ERF:
            {
                ggml_compute_forward_geglu_erf(params, dst);
            } break;
        case GGML_GLU_OP_GEGLU_QUICK:
            {
                ggml_compute_forward_geglu_quick(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_get_rel_pos

static void ggml_compute_forward_get_rel_pos_f16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    GGML_UNUSED(params);

    const ggml_tensor * src0 = dst->src[0];

    // ref: https://github.com/facebookresearch/segment-anything/blob/main/segment_anything/modeling/image_encoder.py#L292-L322

    GGML_TENSOR_UNARY_OP_LOCALS

    const int64_t w = ne1;

    ggml_fp16_t * src0_data = (ggml_fp16_t *) src0->data;
    ggml_fp16_t * dst_data  = (ggml_fp16_t *) dst->data;

    for (int64_t i2 = 0; i2 < ne2; ++i2) {
        for (int64_t i1 = 0; i1 < ne1; ++i1) {
            const int64_t pos = (w - i1 - 1) + i2;
            for (int64_t i0 = 0; i0 < ne0; ++i0) {
                dst_data[i2*ne1*ne0 + i1*ne0 + i0] = src0_data[pos*ne00 + i0];
            }
        }
    }
}

void ggml_compute_forward_get_rel_pos(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_get_rel_pos_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_add_rel_pos

static void ggml_compute_forward_add_rel_pos_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    const bool inplace = (bool) ((int32_t *) dst->op_params)[0];
    if (!inplace) {
        if (params->ith == 0) {
            memcpy((char *) dst->data, (char *) src0->data, ggml_nbytes(dst));
        }
        ggml_barrier(params->threadpool);
    }
    // ref: https://github.com/facebookresearch/segment-anything/blob/main/segment_anything/modeling/image_encoder.py#L357-L359

    float * src1_data = (float *) src1->data;
    float * src2_data = (float *) src2->data;
    float * dst_data  = (float *) dst->data;

    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];

    const int ith = params->ith;
    const int nth = params->nth;

    // total patches in dst
    const int np = ne13;

    // patches per thread
    const int dp = (np + nth - 1)/nth;

    // patch range for this thread
    const int ip0 = dp*ith;
    const int ip1 = MIN(ip0 + dp, np);

    for (int64_t i13 = ip0; i13 < ip1; ++i13) {
        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            for (int64_t i11 = 0; i11 < ne11; ++i11) {
                const int64_t jp1 = i13*ne12*ne11*ne10 + i12*ne11*ne10 + i11*ne10;
                for (int64_t i10 = 0; i10 < ne10; ++i10) {
                    const int64_t jp0  = jp1 + i10;
                    const float src1_e = src1_data[jp0];
                    const float src2_e = src2_data[jp0];

                    const int64_t jdh = jp0 * ne10;
                    const int64_t jdw = jdh - (ne10 - 1) * i10;

                    for (int64_t j = 0; j < ne10; ++j) {
                        dst_data[jdh + j     ] += src2_e;
                        dst_data[jdw + j*ne10] += src1_e;
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_add_rel_pos(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_add_rel_pos_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_rwkv_wkv6

// OPT-183: env-gated GGML_CPU_WKV6_GLA_COLBLOCK_AVX512=1. Work is split over
// (head, 16-column block) so the output accumulator stays in one ZMM register across
// all head_size rows: no per-row dst RMW, no serial zeroing pass, no barrier.
// Bit-exact: identical per-element FMA sequence (starting from +0.0f).
#if defined(__AVX512F__)
static bool ggml_wkv6_gla_colblock_enabled(const ggml_compute_params * params, int64_t head_size,
        int64_t HEADS, int64_t n_seqs, int64_t T) {
    static std::atomic<int> cached{-1};
    // Terra audit P1: reject zero/negative dims and non-divisible T (no div-by-zero / OOB state).
    if (params->use_ref || HEADS <= 0 || n_seqs <= 0 || T <= 0 || T % n_seqs != 0 ||
        head_size <= 0 || head_size % 16 != 0 || T / n_seqs <= 0) {
        return false;
    }
    return ggml_opt_enabled(cached, "GGML_CPU_WKV6_GLA_COLBLOCK_AVX512");
}

// is_gla: a0 = scaled q (GLA) / r (WKV6); a1 = g (GLA) / time_decay (WKV6); tf = time_faaaa (WKV6 only)
template <bool is_gla>
static void ggml_wkv6_gla_colblock_avx512(const ggml_compute_params * params, int64_t T, int64_t C, int64_t HEADS,
        int64_t n_seqs, float * dst_data, float * state, const float * state_in,
        const float * k, const float * v, const float * a0, const float * a1, const float * tf, float scale) {
    const int64_t head_size = C / HEADS;
    const int64_t nblk = head_size / 16;
    const int64_t n_items = HEADS * nblk;
    const int ith = params->ith, nth = params->nth;
    const int64_t it0 = (n_items * ith) / nth;
    const int64_t it1 = (n_items * (ith + 1)) / nth;
    const int64_t T_seq = T / n_seqs;
    for (int64_t it = it0; it < it1; ++it) {
        const int64_t h = it / nblk;
        const int64_t jb = (it % nblk) * 16;
        const int64_t h_offset = h * head_size;
        const int64_t h_2d_offset = h * head_size * head_size;
        for (int64_t t = 0; t < T; t++) {
            const int64_t t_h_offset = t * C + h_offset;
            const int64_t state_offset = head_size * C * (t / T_seq);
            float * state_cur = state + state_offset;
            const float * state_prev = (t % T_seq) ? state_cur : state_in + state_offset;
            const __m512 v_vec = _mm512_loadu_ps(v + t_h_offset + jb);
            __m512 acc = _mm512_setzero_ps();
            for (int64_t i = 0; i < head_size; i++) {
                const int64_t ti = t_h_offset + i;
                const int64_t so = h_2d_offset + i * head_size + jb;
                const __m512 k_vec = _mm512_set1_ps(k[ti]);
                const __m512 prev = _mm512_loadu_ps(state_prev + so);
                const __m512 kv = _mm512_mul_ps(v_vec, k_vec);
                if constexpr (is_gla) {
                    const __m512 q_vec = _mm512_set1_ps(a0[ti] * scale);
                    const __m512 g_vec = _mm512_set1_ps(a1[ti]);
                    const __m512 temp = _mm512_fmadd_ps(prev, g_vec, kv);
                    acc = _mm512_fmadd_ps(temp, q_vec, acc);
                    _mm512_storeu_ps(state_cur + so, temp);
                } else {
                    const __m512 r_vec  = _mm512_set1_ps(a0[ti]);
                    const __m512 tf_vec = _mm512_set1_ps(tf[h_offset + i]);
                    const __m512 td_vec = _mm512_set1_ps(a1[ti]);
                    const __m512 temp = _mm512_fmadd_ps(kv, tf_vec, prev);
                    acc = _mm512_fmadd_ps(temp, r_vec, acc);
                    _mm512_storeu_ps(state_cur + so, _mm512_fmadd_ps(prev, td_vec, kv));
                }
            }
            _mm512_storeu_ps(dst_data + t_h_offset + jb, acc);
        }
    }
}
#endif

static void ggml_compute_forward_rwkv_wkv6_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const int64_t T = dst->src[1]->ne[2];
    const int64_t C = dst->ne[0];
    const int64_t HEADS = dst->src[1]->ne[1];
    const int64_t n_seqs = dst->src[5]->ne[1];
    const int64_t head_size = C / HEADS;

    float * dst_data = (float *) dst->data;
    float * state = ((float *) dst->data) + C * T;

    const int ith = params->ith;
    const int nth = params->nth;

    const int h_start =  (HEADS * (ith    )) / nth;
    const int h_end   = ((HEADS * (ith + 1)) / nth < HEADS) ?
                         (HEADS * (ith + 1)) / nth : HEADS;

    float * k =          (float *) dst->src[0]->data;
    float * v =          (float *) dst->src[1]->data;
    float * r =          (float *) dst->src[2]->data;
    float * time_faaaa = (float *) dst->src[3]->data;
    float * time_decay = (float *) dst->src[4]->data;

    size_t t_stride = HEADS * head_size; // Same to C

    size_t h_stride = C / HEADS;
    GGML_ASSERT(C % HEADS == 0); // C must be divisible by HEADS
    size_t h_stride_2d = head_size * head_size;

#if defined(__AVX512F__)
    if (ggml_wkv6_gla_colblock_enabled(params, head_size, HEADS, n_seqs, T)) {
        ggml_wkv6_gla_colblock_avx512<false>(params, T, C, HEADS, n_seqs, dst_data, state, (const float *) dst->src[5]->data,
                k, v, r, time_decay, time_faaaa, 1.0f);
        return;
    }
#endif
    if (ith == 0) {
        memset(dst_data, 0, T * C * sizeof(float));
    }
    ggml_barrier(params->threadpool);


    #if defined(__AVX__) && !defined(__AVX512F__)
        #define GGML_F32X GGML_F32x8
        #define GGML_F32X_SET1 GGML_F32x8_SET1
        #define GGML_F32X_LOAD GGML_F32x8_LOAD
        #define GGML_F32X_STORE GGML_F32x8_STORE
        #define GGML_F32X_MUL GGML_F32x8_MUL
        #define GGML_F32X_FMA GGML_F32x8_FMA
        #define WKV_VECTOR_SIZE 8
    #elif defined(__AVX512F__)
        #define GGML_F32X GGML_F32x16
        #define GGML_F32X_SET1 GGML_F32x16_SET1
        #define GGML_F32X_LOAD GGML_F32x16_LOAD
        #define GGML_F32X_STORE GGML_F32x16_STORE
        #define GGML_F32X_MUL GGML_F32x16_MUL
        #define GGML_F32X_FMA GGML_F32x16_FMA
        #define WKV_VECTOR_SIZE 16
    #elif defined(__ARM_FEATURE_SVE) && defined(__aarch64__)
        #define GGML_F32X GGML_F32xt
        #define GGML_F32X_SET1 GGML_F32xt_SET1
        #define GGML_F32X_LOAD GGML_F32xt_LOAD
        #define GGML_F32X_STORE GGML_F32xt_STORE
        #define GGML_F32X_MUL GGML_F32xt_MUL
        #define GGML_F32X_FMA GGML_F32xt_FMA
        #define WKV_VECTOR_SIZE 8
    #elif defined(__ARM_NEON) && defined(__aarch64__)
        #define GGML_F32X GGML_F32x4
        #define GGML_F32X_SET1 GGML_F32x4_SET1
        #define GGML_F32X_LOAD GGML_F32x4_LOAD
        #define GGML_F32X_STORE GGML_F32x4_STORE
        #define GGML_F32X_MUL GGML_F32x4_MUL
        #define GGML_F32X_FMA GGML_F32x4_FMA
        #define WKV_VECTOR_SIZE 4
    #endif

    #ifdef WKV_VECTOR_SIZE
        int wkv_vector_size;
        #if defined(__ARM_FEATURE_SVE)
            wkv_vector_size = svcntw();
        #else
            wkv_vector_size = WKV_VECTOR_SIZE;
        #endif
        const int64_t vec_count = head_size / wkv_vector_size;

        for (int64_t t = 0; t < T; t++) {
            size_t t_offset = t * t_stride;
            size_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = state + state_offset;
            float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[5]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                size_t h_offset = h * h_stride;
                size_t t_h_offset = t_offset + h_offset;
                size_t h_2d_offset = h * h_stride_2d;

                for (int64_t i = 0; i < head_size; i++) {
                    size_t t_h_i_offset = t_h_offset + i;
                    size_t h_i_offset = h_offset + i;
                    size_t h_2d_i_offset = h_2d_offset + i * h_stride;

                    float k_val = k[t_h_i_offset];
                    float r_val = r[t_h_i_offset];
                    float time_faaaa_val = time_faaaa[h_i_offset];
                    float time_decay_val = time_decay[t_h_i_offset];

                    // Broadcast scalar values to vectors
                    GGML_F32X k_vec = GGML_F32X_SET1(k_val);
                    GGML_F32X r_vec = GGML_F32X_SET1(r_val);
                    GGML_F32X time_faaaa_vec = GGML_F32X_SET1(time_faaaa_val);
                    GGML_F32X time_decay_vec = GGML_F32X_SET1(time_decay_val);

                    for (int64_t j = 0; j < vec_count; j++) {
                        size_t base_j = j * wkv_vector_size;
                        size_t t_h_j_offset = t_h_offset + base_j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + base_j;

                        // Load x elements at once
                        GGML_F32X v_vec = GGML_F32X_LOAD(&v[t_h_j_offset]);
                        GGML_F32X prev_state_vec = GGML_F32X_LOAD(&state_prev[h_2d_i_j_offset]);
                        GGML_F32X dst_vec = GGML_F32X_LOAD(&dst_data[t_h_j_offset]);

                        // Compute kv = v * k
                        GGML_F32X kv_vec = GGML_F32X_MUL(v_vec, k_vec);

                        // Compute temp = kv * time_faaaa + prev_state
                        GGML_F32X temp_vec = GGML_F32X_FMA(prev_state_vec, kv_vec, time_faaaa_vec);

                        // Update dst: dst += temp * r
                        dst_vec = GGML_F32X_FMA(dst_vec, temp_vec, r_vec);
                        GGML_F32X_STORE(&dst_data[t_h_j_offset], dst_vec);

                        // Update state: state = prev_state * time_decay + kv
                        GGML_F32X new_state_vec = GGML_F32X_FMA(kv_vec, prev_state_vec, time_decay_vec);
                        GGML_F32X_STORE(&state_cur[h_2d_i_j_offset], new_state_vec);
                    }

                    // Handle remaining elements, this will not be used.
                    for (int64_t j = vec_count * wkv_vector_size; j < head_size; j++) {
                        size_t t_h_j_offset = t_h_offset + j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + j;
                        float v_val = v[t_h_j_offset];
                        float kv_val = v_val * k_val;
                        float prev_state_val = state_prev[h_2d_i_j_offset];
                        float temp_val = kv_val * time_faaaa_val + prev_state_val;
                        dst_data[t_h_j_offset] += temp_val * r_val;
                        state_cur[h_2d_i_j_offset] = prev_state_val * time_decay_val + kv_val;
                    }
                }
            }
        }

    #else
        // basically fused operations:
        // dst = r @ (time_faaaa * (k @ v) + state),
        // state = time_decay * state + (k @ v),
        // recursive through each token
        for (int64_t t = 0; t < T; t++) {
            size_t t_offset = t * t_stride;
            size_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = state + state_offset;
            float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[5]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                size_t h_offset = h * h_stride;
                size_t t_h_offset = t_offset + h_offset;
                size_t h_2d_offset = h * h_stride_2d;

                for (int64_t i = 0; i < head_size; i++) {
                    size_t t_h_i_offset = t_h_offset + i;
                    size_t h_i_offset = h_offset + i;
                    size_t h_2d_i_offset = h_2d_offset + i * h_stride;

                    float k_val = k[t_h_i_offset];
                    float r_val = r[t_h_i_offset];
                    float time_faaaa_val = time_faaaa[h_i_offset];
                    // RWKV v6: different time_decay for each token.
                    float time_decay_val = time_decay[t_h_i_offset];

                    for (int64_t j = 0; j < head_size; j++) {
                        size_t t_h_j_offset = t_h_offset + j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + j;

                        float v_val = v[t_h_j_offset];
                        float kv_val = v_val * k_val;
                        float prev_state_val = state_prev[h_2d_i_j_offset];
                        float temp_val = kv_val * time_faaaa_val + prev_state_val;
                        dst_data[t_h_j_offset] += temp_val * r_val;
                        state_cur[h_2d_i_j_offset] = prev_state_val * time_decay_val + kv_val;
                    }
                }
            }
        }
    #endif
}


void ggml_compute_forward_rwkv_wkv6(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rwkv_wkv6_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_gla

static void ggml_compute_forward_gla_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const int64_t T = dst->src[1]->ne[2];
    const int64_t C = dst->ne[0];
    const int64_t HEADS = dst->src[1]->ne[1];
    const int64_t n_seqs = dst->src[4]->ne[1];
    const int64_t head_size = C / HEADS;
    const float scale = ggml_get_op_params_f32(dst, 0);

    float * dst_data = (float *) dst->data;
    float * state = ((float *) dst->data) + C * T;

    const int ith = params->ith;
    const int nth = params->nth;

    const int h_start =  (HEADS * (ith    )) / nth;
    const int h_end   = ((HEADS * (ith + 1)) / nth < HEADS) ?
                         (HEADS * (ith + 1)) / nth : HEADS;

    float * k = (float *) dst->src[0]->data;
    float * v = (float *) dst->src[1]->data;
    float * q = (float *) dst->src[2]->data;
    float * g = (float *) dst->src[3]->data;

    size_t t_stride = HEADS * head_size; // Same to C

    size_t h_stride = C / HEADS;
    GGML_ASSERT(C % HEADS == 0); // C must be divisible by HEADS
    size_t h_stride_2d = head_size * head_size;

#if defined(__AVX512F__)
    if (ggml_wkv6_gla_colblock_enabled(params, head_size, HEADS, n_seqs, T)) {
        ggml_wkv6_gla_colblock_avx512<true>(params, T, C, HEADS, n_seqs, dst_data, state, (const float *) dst->src[4]->data,
                k, v, q, g, nullptr, scale);
        return;
    }
#endif
    if (ith == 0) {
        memset(dst_data, 0, T * C * sizeof(float));
    }
    ggml_barrier(params->threadpool);


    #if defined(__AVX__) && !defined(__AVX512F__)
        #define GGML_F32X GGML_F32x8
        #define GGML_F32X_SET1 GGML_F32x8_SET1
        #define GGML_F32X_LOAD GGML_F32x8_LOAD
        #define GGML_F32X_STORE GGML_F32x8_STORE
        #define GGML_F32X_MUL GGML_F32x8_MUL
        #define GGML_F32X_FMA GGML_F32x8_FMA
        #define GLA_VECTOR_SIZE 8
    #elif defined(__AVX512F__)
        #define GGML_F32X GGML_F32x16
        #define GGML_F32X_SET1 GGML_F32x16_SET1
        #define GGML_F32X_LOAD GGML_F32x16_LOAD
        #define GGML_F32X_STORE GGML_F32x16_STORE
        #define GGML_F32X_MUL GGML_F32x16_MUL
        #define GGML_F32X_FMA GGML_F32x16_FMA
        #define GLA_VECTOR_SIZE 16
    #elif defined(__ARM_FEATURE_SVE) && defined(__aarch64__)
        #define GGML_F32X GGML_F32xt
        #define GGML_F32X_SET1 GGML_F32xt_SET1
        #define GGML_F32X_LOAD GGML_F32xt_LOAD
        #define GGML_F32X_STORE GGML_F32xt_STORE
        #define GGML_F32X_MUL GGML_F32xt_MUL
        #define GGML_F32X_FMA GGML_F32xt_FMA
        #define GLA_VECTOR_SIZE 8
    #elif defined(__ARM_NEON) && defined(__aarch64__)
        #define GGML_F32X GGML_F32x4
        #define GGML_F32X_SET1 GGML_F32x4_SET1
        #define GGML_F32X_LOAD GGML_F32x4_LOAD
        #define GGML_F32X_STORE GGML_F32x4_STORE
        #define GGML_F32X_MUL GGML_F32x4_MUL
        #define GGML_F32X_FMA GGML_F32x4_FMA
        #define GLA_VECTOR_SIZE 4
    #endif

    #ifdef GLA_VECTOR_SIZE
        int gla_vector_size;
        #if defined(__ARM_FEATURE_SVE)
            gla_vector_size = svcntw();
        #else
            gla_vector_size = GLA_VECTOR_SIZE;
        #endif
        const int64_t vec_count = head_size / gla_vector_size;

        for (int64_t t = 0; t < T; t++) {
            size_t t_offset = t * t_stride;
            size_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = state + state_offset;
            float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[4]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                size_t h_offset = h * h_stride;
                size_t t_h_offset = t_offset + h_offset;
                size_t h_2d_offset = h * h_stride_2d;

                for (int64_t i = 0; i < head_size; i++) {
                    size_t t_h_i_offset = t_h_offset + i;
                    size_t h_2d_i_offset = h_2d_offset + i * h_stride;

                    float k_val = k[t_h_i_offset];
                    float q_val = q[t_h_i_offset] * scale;
                    float g_val = g[t_h_i_offset];

                    // Broadcast scalar values to vectors
                    GGML_F32X k_vec = GGML_F32X_SET1(k_val);
                    GGML_F32X q_vec = GGML_F32X_SET1(q_val);
                    GGML_F32X g_vec = GGML_F32X_SET1(g_val);

                    for (int64_t j = 0; j < vec_count; j++) {
                        size_t base_j = j * gla_vector_size;
                        size_t t_h_j_offset = t_h_offset + base_j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + base_j;

                        // Load x elements at once
                        GGML_F32X v_vec = GGML_F32X_LOAD(&v[t_h_j_offset]);
                        GGML_F32X prev_state_vec = GGML_F32X_LOAD(&state_prev[h_2d_i_j_offset]);
                        GGML_F32X dst_vec = GGML_F32X_LOAD(&dst_data[t_h_j_offset]);

                        // Compute kv = v * k
                        GGML_F32X kv_vec = GGML_F32X_MUL(v_vec, k_vec);

                        // Compute temp = prev_state * g + kv
                        GGML_F32X temp_vec = GGML_F32X_FMA(kv_vec, prev_state_vec, g_vec);

                        // Update dst: dst += temp * q
                        dst_vec = GGML_F32X_FMA(dst_vec, temp_vec, q_vec);
                        GGML_F32X_STORE(&dst_data[t_h_j_offset], dst_vec);

                        // Update state
                        GGML_F32X_STORE(&state_cur[h_2d_i_j_offset], temp_vec);
                    }

                    // Handle remaining elements, this will not be used.
                    for (int64_t j = vec_count * gla_vector_size; j < head_size; j++) {
                        size_t t_h_j_offset = t_h_offset + j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + j;
                        float v_val = v[t_h_j_offset];
                        float kv_val = v_val * k_val;
                        float prev_state_val = state_prev[h_2d_i_j_offset];
                        float temp_val = kv_val + prev_state_val * g_val;
                        dst_data[t_h_j_offset] += temp_val * q_val;
                        state_cur[h_2d_i_j_offset] = temp_val;
                    }
                }
            }
        }

    #else
        for (int64_t t = 0; t < T; t++) {
            size_t t_offset = t * t_stride;
            size_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = state + state_offset;
            float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[4]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                size_t h_offset = h * h_stride;
                size_t t_h_offset = t_offset + h_offset;
                size_t h_2d_offset = h * h_stride_2d;

                for (int64_t i = 0; i < head_size; i++) {
                    size_t t_h_i_offset = t_h_offset + i;
                    size_t h_2d_i_offset = h_2d_offset + i * h_stride;

                    float k_val = k[t_h_i_offset];
                    float q_val = q[t_h_i_offset] * scale;
                    float g_val = g[t_h_i_offset];

                    for (int64_t j = 0; j < head_size; j++) {
                        size_t t_h_j_offset = t_h_offset + j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + j;

                        float v_val = v[t_h_j_offset];
                        float kv_val = v_val * k_val;
                        float prev_state_val = state_prev[h_2d_i_j_offset];
                        float temp_val = prev_state_val * g_val + kv_val;
                        dst_data[t_h_j_offset] += temp_val * q_val;
                        state_cur[h_2d_i_j_offset] = temp_val;
                    }
                }
            }
        }
    #endif
}


void ggml_compute_forward_gla(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_gla_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

#if defined(__AVX512F__)
// OPT-111 KERNEL BEGIN
// Forward substitution for NS 16-column slabs of X at once (columns c0 .. c0+16*NS-1;
// the last slab is masked by tail). 4 independent accumulator chains over t for ILP,
// each A[i,t] broadcast feeds NS FMAs. X rows t<i stay hot in L1.
template <int NS>
static inline void ggml_solve_tri_avx512_slabs(const float * A, int64_t lda, const float * B, int64_t ldb,
                                               float * X, int64_t ldx, int64_t n, int64_t c0, __mmask16 tail) {
    __mmask16 m[NS];
    for (int s = 0; s < NS; ++s) {
        m[s] = s == NS - 1 ? tail : (__mmask16) 0xFFFF;
    }
    float * Xc = X + c0;
    const float * Bc = B + c0;
    for (int64_t i = 0; i < n; ++i) {
        const float * Ai = A + i*lda;
        __m512 acc[4][NS];
        for (int j = 0; j < 4; ++j) {
            for (int s = 0; s < NS; ++s) {
                acc[j][s] = _mm512_setzero_ps();
            }
        }
        int64_t t = 0;
        for (; t + 3 < i; t += 4) {
            for (int j = 0; j < 4; ++j) {
                const __m512 a = _mm512_set1_ps(Ai[t + j]);
                const float * xr = Xc + (t + j)*ldx;
                for (int s = 0; s < NS; ++s) {
                    acc[j][s] = _mm512_fmadd_ps(a, _mm512_maskz_loadu_ps(m[s], xr + 16*s), acc[j][s]);
                }
            }
        }
        for (int j = 0; t < i; ++t, ++j) {
            const __m512 a = _mm512_set1_ps(Ai[t]);
            const float * xr = Xc + t*ldx;
            for (int s = 0; s < NS; ++s) {
                acc[j][s] = _mm512_fmadd_ps(a, _mm512_maskz_loadu_ps(m[s], xr + 16*s), acc[j][s]);
            }
        }
        const __m512 diag = _mm512_set1_ps(Ai[i]);
        const float * br = Bc + i*ldb;
        float * xo = Xc + i*ldx;
        for (int s = 0; s < NS; ++s) {
            const __m512 sum = _mm512_add_ps(_mm512_add_ps(acc[0][s], acc[1][s]), _mm512_add_ps(acc[2][s], acc[3][s]));
            const __m512 x = _mm512_div_ps(_mm512_sub_ps(_mm512_maskz_loadu_ps(m[s], br + 16*s), sum), diag);
            _mm512_mask_storeu_ps(xo + 16*s, m[s], x);
        }
    }
}

// one work unit = (batch matrix, group of up to 4 slabs of 16 columns)
static void ggml_solve_tri_avx512_unit(const float * A, int64_t lda, const float * B, int64_t ldb,
                                       float * X, int64_t ldx, int64_t n, int64_t k, int64_t g) {
    const int64_t nslabs = (k + 15)/16;
    const int64_t s0 = g*4;
    const int ns = (int) MIN((int64_t) 4, nslabs - s0);
    const int64_t c0 = s0*16;
    const int64_t rem = k - (s0 + ns - 1)*16; // columns in last slab: 1..16
    const __mmask16 tail = (__mmask16) (rem >= 16 ? 0xFFFF : ((1u << rem) - 1));
    switch (ns) {
        case 1: ggml_solve_tri_avx512_slabs<1>(A, lda, B, ldb, X, ldx, n, c0, tail); break;
        case 2: ggml_solve_tri_avx512_slabs<2>(A, lda, B, ldb, X, ldx, n, c0, tail); break;
        case 3: ggml_solve_tri_avx512_slabs<3>(A, lda, B, ldb, X, ldx, n, c0, tail); break;
        default: ggml_solve_tri_avx512_slabs<4>(A, lda, B, ldb, X, ldx, n, c0, tail); break;
    }
}
// OPT-111 KERNEL END
#endif

static void ggml_compute_forward_solve_tri_f32(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // A (lower triangular)
    const struct ggml_tensor * src1 = dst->src[1];  // B (RHS)

    GGML_TENSOR_BINARY_OP_LOCALS;

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_ASSERT(ne00 == ne01); // A must be square
    GGML_ASSERT(ne0  == ne10); // solution cols == B cols
    GGML_ASSERT(ne1  == ne11); // solution rows == B rows

    GGML_ASSERT(ne02 == ne12 && ne12 == ne2);
    GGML_ASSERT(ne03 == ne13 && ne13 == ne3);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t k = ne10;   // number of RHS columns
    const int64_t n = ne11;   // A is n×n
    const int64_t nr = ne02 * ne03 * k; // we're parallelizing on columns here, so seq x token x column will be the unit

    // chunks per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // chunk range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    const float * A = (const float *) src0->data;  // [n, n, B1, B2]
    const float * B = (const float *) src1->data;  // [n, k, B1, B2]
          float * X = (      float *) dst->data;   // [n, k, B1, B2]

#if defined(__AVX512F__)
    static std::atomic<int> opt111_cached{-1};
    if (!params->use_ref && ggml_opt_enabled(opt111_cached, "GGML_CPU_SOLVE_TRI_AVX512") &&
        nb00 == sizeof(float) && nb10 == sizeof(float) && nb0 == sizeof(float)) {
        // OPT-111: parallelize over (batch, 64-column group); vectorize across columns
        const int64_t ng = ((k + 15)/16 + 3)/4;
        const int64_t nu = ne02*ne03*ng;
        const int64_t du = (nu + nth - 1)/nth;
        const int64_t iu0 = du*ith;
        const int64_t iu1 = MIN(iu0 + du, nu);
        for (int64_t iu = iu0; iu < iu1; ++iu) {
            const int64_t g   = iu % ng;
            const int64_t i02 = (iu / ng) % ne02;
            const int64_t i03 = iu / (ng*ne02);
            ggml_solve_tri_avx512_unit(
                (const float *) ((const char *) src0->data + i02*nb02 + i03*nb03), nb01/sizeof(float),
                (const float *) ((const char *) src1->data + i02*nb12 + i03*nb13), nb11/sizeof(float),
                (float *) ((char *) dst->data + i02*nb2 + i03*nb3), nb1/sizeof(float), n, k, g);
        }
        return;
    }
#endif

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*k);
        const int64_t i02 = (ir - i03*ne02*k)/k;
        const int64_t i01 = (ir - i03*ne02*k - i02*k);

        const float * A_batch = A + i02 * nb02 / sizeof(float) + i03 * nb03 / sizeof(float);
        const float * B_batch = B + i02 * nb12 / sizeof(float) + i03 * nb13 / sizeof(float);

        float * X_batch = X + i02 * nb2 / sizeof(float) + i03 * nb3 / sizeof(float);

        for (int64_t i00 = 0; i00 < n; ++i00) {
            float sum = 0.0f;
            for (int64_t t = 0; t < i00; ++t) {
                sum += A_batch[i00 * n + t] * X_batch[t * k + i01];
            }

            const float diag = A_batch[i00 * n + i00];
            assert(diag != 0.0f && "Zero diagonal in triangular matrix");

            X_batch[i00 * k + i01] = (B_batch[i00 * k + i01] - sum) / diag;
        }
    }
}

void ggml_compute_forward_solve_tri(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32) {
        ggml_compute_forward_solve_tri_f32(params, dst);
    } else {
        GGML_ABORT("fatal error");
    }
}

// ggml_compute_forward_gated_delta_net
#if defined(__AVX512F__)
static inline void ggml_vec_dot_f32_4_avx512(
        int n, float s[4], const float * rows, int64_t row_stride, const float * shared) {
    const int np = n & ~63;
    __m512 sum[4][4];

    for (int r = 0; r < 4; ++r) {
        for (int j = 0; j < 4; ++j) {
            sum[r][j] = _mm512_setzero_ps();
        }
    }

    for (int i = 0; i < np; i += 64) {
        for (int j = 0; j < 4; ++j) {
            const int offset = i + 16*j;
            const __m512 vshared = _mm512_loadu_ps(shared + offset);
            for (int r = 0; r < 4; ++r) {
                sum[r][j] = _mm512_fmadd_ps(
                    _mm512_loadu_ps(rows + r*row_stride + offset), vshared, sum[r][j]);
            }
        }
    }

    for (int r = 0; r < 4; ++r) {
        sum[r][0] = _mm512_add_ps(sum[r][0], sum[r][2]);
        sum[r][1] = _mm512_add_ps(sum[r][1], sum[r][3]);
        sum[r][0] = _mm512_add_ps(sum[r][0], sum[r][1]);
        s[r] = (float) _mm512_reduce_add_ps(sum[r][0]);
        for (int i = np; i < n; ++i) {
            s[r] += rows[r*row_stride + i]*shared[i];
        }
    }
}

static inline void ggml_vec_mad_f32_dual_store_avx512(
        int n, float * y, float * y_copy, const float * x, float v) {
    const int np = n & ~63;
    const __m512 vv = _mm512_set1_ps(v);

    for (int i = 0; i < np; i += 64) {
        for (int j = 0; j < 4; ++j) {
            const int offset = i + 16*j;
            const __m512 value = _mm512_fmadd_ps(
                _mm512_loadu_ps(x + offset), vv, _mm512_loadu_ps(y + offset));
            _mm512_storeu_ps(y + offset, value);
            _mm512_storeu_ps(y_copy + offset, value);
        }
    }

    for (int i = np; i < n; ++i) {
        const float value = y[i] + x[i]*v;
        y[i] = value;
        y_copy[i] = value;
    }
}
#endif

static void ggml_compute_forward_gated_delta_net_one_chunk(
    const ggml_compute_params * params,
    ggml_tensor * dst,
    int64_t ir0,
    int64_t ir1) {

    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    const int64_t S_v      = src_v->ne[0];
    const int64_t H        = src_v->ne[1];
    const int64_t n_tokens = src_v->ne[2];
    const int64_t n_seqs   = src_v->ne[3];

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    GGML_ASSERT(src_g->ne[0] == 1 || src_g->ne[0] == S_v);
    GGML_ASSERT(src_beta->ne[0] == 1);

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t,  nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t,  nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(int64_t, neg, src_g, ne);
    GGML_TENSOR_LOCALS(size_t,  nbg, src_g, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const bool kda = (neg0 == S_v);

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int64_t K = ggml_get_op_params_i32(dst, 0);
    GGML_ASSERT(K >= 1);
    // per-seq stride in floats (seq s starts at state + s * seq_stride)
    const int64_t state_seq_stride = src_state->nb[3] / sizeof(float);

    // replay: pending tokens to run before the new ones (see ggml_gated_delta_net)
    // [RS-REPLAY] replay is flagged by op param 1 (n_pend > 0): src[6] is also the tree parent links
    const bool    replay_op = ggml_get_op_params_i32(dst, 1) > 0;
    const ggml_tensor * src_pk    = replay_op ? dst->src[6] : nullptr;
    const ggml_tensor * src_pv    = replay_op ? dst->src[7] : nullptr;
    const ggml_tensor * src_pgb   = replay_op ? dst->src[8] : nullptr;
    const ggml_tensor * src_n_rep = replay_op ? dst->src[9] : nullptr;
    const int64_t n_pend = src_pk ? ggml_get_op_params_i32(dst, 1) : 0;
    const bool    keep   = src_pk && ggml_get_op_params_i32(dst, 2) != 0;

    const int64_t per_thread = S_v + (K > 1 || keep ? S_v * S_v : 0);
    const int ith = params->ith;

    float * delta       = (float *)params->wdata + ith * per_thread + CACHE_LINE_SIZE_F32;
    float * state_work  = K > 1 || keep ? (delta + S_v) : nullptr;

    // output layout: [attn_scores | new_states]
    // attn_scores: S_v * H * n_tokens * n_seqs    floats
    // new_states:  S_v * S_v * H * n_seqs * K     floats  (K snapshot slots; last min(n_tokens, K))
    const int64_t attn_score_elems    = S_v * H * n_tokens * n_seqs;
    const int64_t state_size_per_snap = S_v * S_v * H * n_seqs;
    float * attn_out_base  = (float *)dst->data;
    float * state_out_base = (float *)dst->data + attn_score_elems;

    // [Q38FN-GDN-SNAP] op param 3: the snapshot slots go straight to the cache view in src[7]
    const ggml_tensor * src_snap = (!replay_op && ggml_get_op_params_i32(dst, 3) != 0) ? dst->src[7] : nullptr;

    // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
    // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.

    const float * state_in_base = (const float *)src_state->data;

    // [AK-DTREE-2] optional parent links (tree verification); requires K == n_tokens.
    const ggml_tensor * src_parent = replay_op ? nullptr : dst->src[6];
    const int32_t * par_d = src_parent ? (const int32_t *) src_parent->data : nullptr;
    GGML_ASSERT(par_d == nullptr || K == n_tokens);
    // a tree reads parent snapshots back, from wherever they were written
    GGML_ASSERT(src_snap == nullptr || par_d == nullptr || src_snap->ne[2] == n_tokens);

  //const int64_t rq1 = nev1 / neq1;
  //const int64_t rk1 = nev1 / nek1;
    const int64_t rq3 = nev3 / neq3;
    const int64_t rk3 = nev3 / nek3;

    const float scale = 1.0f / sqrtf((float) S_v);

    // Wave 20A (GGML_CPU_GDN_STATE_FWD): direct cache read (elided GET_ROWS) and K=1 direct write-back (elided CPY).
    const ggml_tensor * fwd_R_in    = nullptr;
    const ggml_tensor * fwd_dst_out = nullptr;
    if ((dst->flags & GGML_CPU_TFLAG_GDN_FWD) != 0) {
        ggml_cpu_gdn_fwd_lookup(params, dst, &fwd_R_in, &fwd_dst_out);
    }

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t iv1 = ir % H; // head_index
        const int64_t iv3 = ir / H; // sequence

        const int64_t iq1 = iv1 % neq1;
        const int64_t ik1 = iv1 % nek1;

        const int64_t iq3 = iv3 / rq3;
        const int64_t ik3 = iv3 / rk3;

        // For K=1, write directly to the single output slot (or directly to ssm_states_all when fwd_dst_out != nullptr).
        // For K>1, work in scratch and copy out per-token when the slot is in range.
        float * s_out = (K > 1 || keep)
            ? state_work
            : (fwd_dst_out != nullptr
                ? (float *) ((char *) fwd_dst_out->data + (size_t) iv3 * fwd_dst_out->nb[1]) + iv1 * S_v * S_v
                : state_out_base + (iv3 * H + iv1) * S_v * S_v);

        // copy input state into the working buffer and operate in-place
        // state layout [S_v, S_v, H, n_seqs]: seq iv3 starts at iv3 * state_seq_stride.
        const float * s_in = state_in_base + iv3 * state_seq_stride + iv1 * S_v * S_v;
        if (fwd_R_in != nullptr) {
            const int32_t row_idx = ((const int32_t *) fwd_R_in->src[1]->data)[iv3];
            s_in = (const float *) ((const char *) fwd_R_in->src[0]->data + (size_t) row_idx * fwd_R_in->src[0]->nb[1]) + iv1 * S_v * S_v;
        }
#if defined(__AVX512F__)
        const bool gdn_fused_avx512 = (!kda && (S_v % 16) == 0);
        // [AK-DTREE-2] a linear chain (par_d[t] == t-1 for every t) is the chain code path: treat it like par_d == nullptr
        bool par_is_chain = (par_d == nullptr);
        if (!par_is_chain) {
            par_is_chain = true;
            for (int64_t t = 0; t < n_tokens; ++t) {
                if (par_d[iv3 * n_tokens + t] != t - 1) {
                    par_is_chain = false;
                    break;
                }
            }
        }
        const bool skip_init_copy   = (gdn_fused_avx512 && !src_pk && par_is_chain && n_tokens > 0);
#else
        const bool skip_init_copy   = false;
#endif
        if (!skip_init_copy && s_out != s_in) {
            memcpy(s_out, s_in, S_v * S_v * sizeof(float));
        }

        if (src_pk) {
            const int64_t n_r = ((const int32_t *) src_n_rep->data)[iv3];
            GGML_ASSERT(n_r >= 0 && n_r <= n_pend);

            const char * pk  = (const char *) src_pk->data  + iv3*src_pk->nb[3]  + ik1*src_pk->nb[1];
            const char * pv  = (const char *) src_pv->data  + iv3*src_pv->nb[3]  + iv1*src_pv->nb[1];
            const char * pgb = (const char *) src_pgb->data + iv3*src_pgb->nb[3] + iv1*src_pgb->nb[1];

            for (int64_t t = 0; t < n_r; t++) {
                const float * k_d    = (const float *) (pk  + t*src_pk->nb[2]);
                const float * v_d    = (const float *) (pv  + t*src_pv->nb[2]);
                const float * g_d    = (const float *) (pgb + t*src_pgb->nb[2]);
                const float beta_val = *(const float *) (pgb + (n_pend + t)*src_pgb->nb[2]);

                if (kda) {
                    for (int64_t i = 0; i < S_v; ++i) {
                        delta[i] = expf(g_d[i]);
                    }
                    for (int64_t j = 0; j < S_v; ++j) {
                        ggml_vec_mul_f32(S_v, &s_out[j * S_v], &s_out[j * S_v], delta);
                    }
                } else {
                    ggml_vec_scale_f32(S_v * S_v, s_out, expf(g_d[0]));
                }

                for (int64_t j = 0; j < S_v; ++j) {
                    float sum = 0.0f;
                    ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, k_d, 0, 1);
                    delta[j] = (v_d[j] - sum) * beta_val;
                }

                for (int64_t j = 0; j < S_v; ++j) {
                    ggml_vec_mad_f32(S_v, &s_out[j * S_v], k_d, delta[j]);
                }
            }

            // the committed state, the new tokens go on in the scratch
            if (keep) {
                memcpy(state_out_base + (iv3 * H + iv1) * S_v * S_v, s_out, S_v * S_v * sizeof(float));
            }
        }

        // attn output pointer for first token of this (head, seq)
        float * attn_data = attn_out_base + (iv3 * n_tokens * H + iv1) * S_v;

        for (int64_t t = 0; t < n_tokens; t++) {
            // [AK-DTREE-2] tree walk: column t continues from its parent's state. A chain parent
            // (t-1) keeps the working state untouched, so a chain tree is the chain code path.
            if (par_d != nullptr) {
                const int32_t p = par_d[iv3 * n_tokens + t];
                GGML_ASSERT(p >= -1 && p < t);
                if (p != t - 1) {
                    const float * src_s = p < 0 ? s_in
                        : src_snap ? (const float *) ((const char *) src_snap->data + (n_tokens - 1 - p) * src_snap->nb[2] + iv3 * src_snap->nb[1]) + iv1 * S_v * S_v
                        : state_out_base + (n_tokens - 1 - p) * state_size_per_snap + (iv3 * H + iv1) * S_v * S_v;
                    memcpy(s_out, src_s, S_v * S_v * sizeof(float));
                }
            }
            const float * q_d = (const float *)((const char *)src_q->data + iq3 * nbq3 + t * nbq2 + iq1 * nbq1);
            const float * k_d = (const float *)((const char *)src_k->data + ik3 * nbk3 + t * nbk2 + ik1 * nbk1);
            const float * v_d = (const float *)((const char *)src_v->data + iv3 * nbv3 + t * nbv2 + iv1 * nbv1);

            const float beta_val = *(const float *)((const char *)src_beta->data + iv3 * nbb3 + t * nbb2 + iv1 * nbb1);
            const float * g_d    =  (const float *)((const char *)src_g->data    + iv3 * nbg3 + t * nbg2 + iv1 * nbg1);

            // state is stored transposed: s_out[j*S_v + i] = S[i][j]
            // so row j of s_out = column j of S (contiguous access)
            float * curr_state_o = nullptr;
            if (K > 1) {
                const int64_t target_slot = n_tokens - 1 - t;
                if (target_slot >= 0 && target_slot < K) {
                    if (src_snap) {
                        // ggml_cpy(src slot i -> snap_dst slot i) of the reference path, done at the source
                        curr_state_o = target_slot < src_snap->ne[2]
                            ? (float *) ((char *) src_snap->data + target_slot * src_snap->nb[2] + iv3 * src_snap->nb[1]) + iv1 * S_v * S_v
                            : nullptr;
                    } else {
                        curr_state_o = state_out_base + target_slot * state_size_per_snap +
                                       (iv3 * H + iv1) * S_v * S_v;
                    }
                }
            }

#if defined(__AVX512F__)
            if (gdn_fused_avx512) {
                // Wave11 fused 2-pass AVX-512 state update:
                // Pass 1 (READ-ONLY): delta[j] = (v[j] - dot(s_src[j] * decay, k)) * beta
                //   Avoids 108 MiB/tok (540 MiB/step MTP) of overwritten intermediate s_out stores.
                // Pass 2: s_new = s_src * decay + delta[j] * k (stored once to s_out + optional NT-stream to curr_state_o)
                //   AND attn_out[j] = dot(s_new, q) * scale. Bit-exact with Pass1->Pass2 store/reload.
                const float * s_src = (skip_init_copy && t == 0) ? s_in : s_out;
                const __m512 vdecay = _mm512_set1_ps(expf(g_d[0]));
                for (int64_t j = 0; j < S_v; j += 4) {
                    __m512 a0 = _mm512_setzero_ps();
                    __m512 a1 = _mm512_setzero_ps();
                    __m512 a2 = _mm512_setzero_ps();
                    __m512 a3 = _mm512_setzero_ps();
                    const float * sr0 = s_src + (j + 0) * S_v;
                    const float * sr1 = s_src + (j + 1) * S_v;
                    const float * sr2 = s_src + (j + 2) * S_v;
                    const float * sr3 = s_src + (j + 3) * S_v;
                    for (int64_t i = 0; i < S_v; i += 16) {
                        const __m512 vk = _mm512_loadu_ps(k_d + i);
                        const __m512 s0 = _mm512_mul_ps(_mm512_loadu_ps(sr0 + i), vdecay);
                        const __m512 s1 = _mm512_mul_ps(_mm512_loadu_ps(sr1 + i), vdecay);
                        const __m512 s2 = _mm512_mul_ps(_mm512_loadu_ps(sr2 + i), vdecay);
                        const __m512 s3 = _mm512_mul_ps(_mm512_loadu_ps(sr3 + i), vdecay);
                        a0 = _mm512_fmadd_ps(s0, vk, a0);
                        a1 = _mm512_fmadd_ps(s1, vk, a1);
                        a2 = _mm512_fmadd_ps(s2, vk, a2);
                        a3 = _mm512_fmadd_ps(s3, vk, a3);
                    }
                    const __m256 h0 = _mm256_add_ps(_mm512_castps512_ps256(a0), _mm512_extractf32x8_ps(a0, 1));
                    const __m256 h1 = _mm256_add_ps(_mm512_castps512_ps256(a1), _mm512_extractf32x8_ps(a1, 1));
                    const __m256 h2 = _mm256_add_ps(_mm512_castps512_ps256(a2), _mm512_extractf32x8_ps(a2, 1));
                    const __m256 h3 = _mm256_add_ps(_mm512_castps512_ps256(a3), _mm512_extractf32x8_ps(a3, 1));
                    const __m256 q0123 = _mm256_hadd_ps(_mm256_hadd_ps(h0, h1), _mm256_hadd_ps(h2, h3));
                    float sum[4];
                    _mm_storeu_ps(sum, _mm_add_ps(_mm256_castps256_ps128(q0123), _mm256_extractf128_ps(q0123, 1)));
                    for (int r = 0; r < 4; ++r) {
                        delta[j + r] = (v_d[j + r] - sum[r]) * beta_val;
                    }
                }

                // Non-temporal streaming stores for write-only linear MTP snapshot buffers (par_d == nullptr)
                // eliminate 540 MiB/step of RFO DRAM reads and preserve L3 residency for weights.
                const bool do_snap = (curr_state_o != nullptr && curr_state_o != s_out);
                const bool use_nt  = (do_snap && par_is_chain && (((uintptr_t) curr_state_o & 63u) == 0));

                for (int64_t j = 0; j < S_v; j += 4) {
                    const __m512 d0 = _mm512_set1_ps(delta[j + 0]);
                    const __m512 d1 = _mm512_set1_ps(delta[j + 1]);
                    const __m512 d2 = _mm512_set1_ps(delta[j + 2]);
                    const __m512 d3 = _mm512_set1_ps(delta[j + 3]);
                    __m512 a0 = _mm512_setzero_ps();
                    __m512 a1 = _mm512_setzero_ps();
                    __m512 a2 = _mm512_setzero_ps();
                    __m512 a3 = _mm512_setzero_ps();
                    const float * sr0 = s_src + (j + 0) * S_v;
                    const float * sr1 = s_src + (j + 1) * S_v;
                    const float * sr2 = s_src + (j + 2) * S_v;
                    const float * sr3 = s_src + (j + 3) * S_v;
                    float *       so0 = s_out + (j + 0) * S_v;
                    float *       so1 = s_out + (j + 1) * S_v;
                    float *       so2 = s_out + (j + 2) * S_v;
                    float *       so3 = s_out + (j + 3) * S_v;
                    if (use_nt) {
                        float * co0 = curr_state_o + (j + 0) * S_v;
                        float * co1 = curr_state_o + (j + 1) * S_v;
                        float * co2 = curr_state_o + (j + 2) * S_v;
                        float * co3 = curr_state_o + (j + 3) * S_v;
                        for (int64_t i = 0; i < S_v; i += 16) {
                            const __m512 vk = _mm512_loadu_ps(k_d + i);
                            const __m512 vq = _mm512_loadu_ps(q_d + i);
                            const __m512 s0 = _mm512_fmadd_ps(vk, d0, _mm512_mul_ps(_mm512_loadu_ps(sr0 + i), vdecay));
                            const __m512 s1 = _mm512_fmadd_ps(vk, d1, _mm512_mul_ps(_mm512_loadu_ps(sr1 + i), vdecay));
                            const __m512 s2 = _mm512_fmadd_ps(vk, d2, _mm512_mul_ps(_mm512_loadu_ps(sr2 + i), vdecay));
                            const __m512 s3 = _mm512_fmadd_ps(vk, d3, _mm512_mul_ps(_mm512_loadu_ps(sr3 + i), vdecay));
                            _mm512_storeu_ps(so0 + i, s0); _mm512_stream_ps(co0 + i, s0);
                            _mm512_storeu_ps(so1 + i, s1); _mm512_stream_ps(co1 + i, s1);
                            _mm512_storeu_ps(so2 + i, s2); _mm512_stream_ps(co2 + i, s2);
                            _mm512_storeu_ps(so3 + i, s3); _mm512_stream_ps(co3 + i, s3);
                            a0 = _mm512_fmadd_ps(s0, vq, a0);
                            a1 = _mm512_fmadd_ps(s1, vq, a1);
                            a2 = _mm512_fmadd_ps(s2, vq, a2);
                            a3 = _mm512_fmadd_ps(s3, vq, a3);
                        }
                    } else if (do_snap) {
                        float * co0 = curr_state_o + (j + 0) * S_v;
                        float * co1 = curr_state_o + (j + 1) * S_v;
                        float * co2 = curr_state_o + (j + 2) * S_v;
                        float * co3 = curr_state_o + (j + 3) * S_v;
                        for (int64_t i = 0; i < S_v; i += 16) {
                            const __m512 vk = _mm512_loadu_ps(k_d + i);
                            const __m512 vq = _mm512_loadu_ps(q_d + i);
                            const __m512 s0 = _mm512_fmadd_ps(vk, d0, _mm512_mul_ps(_mm512_loadu_ps(sr0 + i), vdecay));
                            const __m512 s1 = _mm512_fmadd_ps(vk, d1, _mm512_mul_ps(_mm512_loadu_ps(sr1 + i), vdecay));
                            const __m512 s2 = _mm512_fmadd_ps(vk, d2, _mm512_mul_ps(_mm512_loadu_ps(sr2 + i), vdecay));
                            const __m512 s3 = _mm512_fmadd_ps(vk, d3, _mm512_mul_ps(_mm512_loadu_ps(sr3 + i), vdecay));
                            _mm512_storeu_ps(so0 + i, s0); _mm512_storeu_ps(co0 + i, s0);
                            _mm512_storeu_ps(so1 + i, s1); _mm512_storeu_ps(co1 + i, s1);
                            _mm512_storeu_ps(so2 + i, s2); _mm512_storeu_ps(co2 + i, s2);
                            _mm512_storeu_ps(so3 + i, s3); _mm512_storeu_ps(co3 + i, s3);
                            a0 = _mm512_fmadd_ps(s0, vq, a0);
                            a1 = _mm512_fmadd_ps(s1, vq, a1);
                            a2 = _mm512_fmadd_ps(s2, vq, a2);
                            a3 = _mm512_fmadd_ps(s3, vq, a3);
                        }
                    } else {
                        for (int64_t i = 0; i < S_v; i += 16) {
                            const __m512 vk = _mm512_loadu_ps(k_d + i);
                            const __m512 vq = _mm512_loadu_ps(q_d + i);
                            const __m512 s0 = _mm512_fmadd_ps(vk, d0, _mm512_mul_ps(_mm512_loadu_ps(sr0 + i), vdecay));
                            const __m512 s1 = _mm512_fmadd_ps(vk, d1, _mm512_mul_ps(_mm512_loadu_ps(sr1 + i), vdecay));
                            const __m512 s2 = _mm512_fmadd_ps(vk, d2, _mm512_mul_ps(_mm512_loadu_ps(sr2 + i), vdecay));
                            const __m512 s3 = _mm512_fmadd_ps(vk, d3, _mm512_mul_ps(_mm512_loadu_ps(sr3 + i), vdecay));
                            _mm512_storeu_ps(so0 + i, s0);
                            _mm512_storeu_ps(so1 + i, s1);
                            _mm512_storeu_ps(so2 + i, s2);
                            _mm512_storeu_ps(so3 + i, s3);
                            a0 = _mm512_fmadd_ps(s0, vq, a0);
                            a1 = _mm512_fmadd_ps(s1, vq, a1);
                            a2 = _mm512_fmadd_ps(s2, vq, a2);
                            a3 = _mm512_fmadd_ps(s3, vq, a3);
                        }
                    }
                    const __m256 h0 = _mm256_add_ps(_mm512_castps512_ps256(a0), _mm512_extractf32x8_ps(a0, 1));
                    const __m256 h1 = _mm256_add_ps(_mm512_castps512_ps256(a1), _mm512_extractf32x8_ps(a1, 1));
                    const __m256 h2 = _mm256_add_ps(_mm512_castps512_ps256(a2), _mm512_extractf32x8_ps(a2, 1));
                    const __m256 h3 = _mm256_add_ps(_mm512_castps512_ps256(a3), _mm512_extractf32x8_ps(a3, 1));
                    const __m256 q0123 = _mm256_hadd_ps(_mm256_hadd_ps(h0, h1), _mm256_hadd_ps(h2, h3));
                    float sum[4];
                    _mm_storeu_ps(sum, _mm_add_ps(_mm256_castps256_ps128(q0123), _mm256_extractf128_ps(q0123, 1)));
                    for (int r = 0; r < 4; ++r) {
                        attn_data[j + r] = sum[r] * scale;
                    }
                }
                if (use_nt) {
                    _mm_sfence();
                }
                attn_data += S_v * H; // advance to next token
                continue;
            }
#endif

            if (kda) {
                // precompute exp(g) into delta scratch (reused below)
                for (int64_t i = 0; i < S_v; ++i) {
                    delta[i] = expf(g_d[i]);
                }
                // S[i][:] *= exp(g[i]) => for each row j of M: M[j][i] *= exp(g[i])
                for (int64_t j = 0; j < S_v; ++j) {
                    ggml_vec_mul_f32(S_v, &s_out[j * S_v], &s_out[j * S_v], delta);
                }
            } else {
                ggml_vec_scale_f32(S_v * S_v, s_out, expf(g_d[0]));
            }

            // delta[j] = sum_i S[i][j] * k[i] = dot(row j of M, k)
            int64_t j = 0;
#if defined(__AVX512F__)
            for (; j + 3 < S_v; j += 4) {
                float sum[4];
                ggml_vec_dot_f32_4_avx512(S_v, sum, &s_out[j * S_v], S_v, k_d);
                for (int r = 0; r < 4; ++r) {
                    delta[j + r] = (v_d[j + r] - sum[r]) * beta_val;
                }
            }
#endif
            for (; j < S_v; ++j) {
                float sum = 0.0f;
                ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, k_d, 0, 1);
                delta[j] = (v_d[j] - sum) * beta_val;
            }

            // outer product: S[i][j] += k[i] * delta[j] => M[j][i] += delta[j] * k[i]
            for (int64_t j = 0; j < S_v; ++j) {
#if defined(__AVX512F__)
                if (curr_state_o) {
                    ggml_vec_mad_f32_dual_store_avx512(
                        S_v, &s_out[j * S_v], &curr_state_o[j * S_v], k_d, delta[j]);
                } else
#endif
                {
                    ggml_vec_mad_f32(S_v, &s_out[j * S_v], k_d, delta[j]);
                }
            }

            // attn_out[j] = sum_i S[i][j] * q[i] = dot(row j of M, q)
            j = 0;
#if defined(__AVX512F__)
            for (; j + 3 < S_v; j += 4) {
                float sum[4];
                ggml_vec_dot_f32_4_avx512(S_v, sum, &s_out[j * S_v], S_v, q_d);
                for (int r = 0; r < 4; ++r) {
                    attn_data[j + r] = sum[r] * scale;
                }
            }
#endif
            for (; j < S_v; ++j) {
                float sum = 0.0f;
                ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, q_d, 0, 1);
                attn_data[j] = sum * scale;
            }

            attn_data += S_v * H; // advance to next token

#if !defined(__AVX512F__)
            if (curr_state_o) {
                memcpy(curr_state_o, s_out, S_v * S_v * sizeof(float));
            }
#endif
        }
    }
}


#if defined(__AVX512F__)
// Wave 25 (GGML_CPU_GDN_ROW_TILE=1 default ON, =0 kill-switch):
// 1) Row-slab splitting across threads when nth > nr (e.g. 96T on Q38FN H=48 -> 2x 64-row halves, 100% core occupancy)
// 2) 4-row (2 KiB for S_v=128) L1d-resident j-outer / t-inner tiling: reads s_in once, keeps all n_tokens
//    updates 100% inside a 2 KiB stack tile (zero state_work traffic, zero L1d evictions), single sfence at end.
// Bit-exact with the AVX-512 t-outer path (identical FMA & horizontal reduction order per row j and token t).
static bool ggml_compute_forward_gated_delta_net_rowtile_avx512(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    static const int row_tile_mode = []() {
        const char * s = getenv("GGML_CPU_GDN_ROW_TILE");
        return s == nullptr ? 1 : atoi(s);
    }();
    if (row_tile_mode == 0) {
        return false;
    }

    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    const int64_t S_v      = src_v->ne[0];
    const int64_t H        = src_v->ne[1];
    const int64_t n_tokens = src_v->ne[2];
    const int64_t n_seqs   = src_v->ne[3];
    const int64_t K        = ggml_get_op_params_i32(dst, 0);
    const bool    replay_op = ggml_get_op_params_i32(dst, 1) > 0;
    const bool    kda      = (src_g->ne[0] == S_v);

    if (kda || replay_op || n_tokens <= 0 || S_v <= 0 || S_v > 256 || (S_v % 16) != 0) {
        return false;
    }
    // Mode 1 (default): engage on K==1 prefill (n_tokens>=8, +2.5-3.2% L1d win) and K==1 oversubscribed nth>H*n_seqs (96T).
    // Avoid K>1 multi-snapshot verify where j-outer cycles across K distant 3 MiB WC streams; mode=2 forces all.
    // OPT-44 (GGML_CPU_GDN_VERIFY_TILE=1, default OFF): also engage on K==1 single-snapshot spec-verify
    // T=2..7 at nth<=H*n_seqs (48T). Stack-only 4-row tile, no extra wsize, no barriers; bit-exact vs t-outer.
    static std::atomic<int> verify_tile_mode{-1};
    int vt = verify_tile_mode.load(std::memory_order_relaxed);
    if (vt < 0) {
        const char * s = getenv("GGML_CPU_GDN_VERIFY_TILE");
        vt = (s != nullptr && atoi(s) == 1) ? 1 : 0;
        verify_tile_mode.store(vt, std::memory_order_relaxed);
    }
    const bool verify_ok = vt == 1 && K == 1 && n_tokens >= 2 && n_tokens < 8;
    if (row_tile_mode == 1 && (K > 1 || (n_tokens < 8 && params->nth <= H * n_seqs && !verify_ok))) {
        return false;
    }

    const ggml_tensor * src_parent = dst->src[6];
    const int32_t * par_d = src_parent ? (const int32_t *) src_parent->data : nullptr;
    if (par_d != nullptr) {
        for (int64_t s = 0; s < n_seqs; ++s) {
            for (int64_t t = 0; t < n_tokens; ++t) {
                if (par_d[s * n_tokens + t] != t - 1) {
                    return false;
                }
            }
        }
    }

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t,  nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t,  nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbg, src_g, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t state_seq_stride    = src_state->nb[3] / sizeof(float);
    const int64_t attn_score_elems    = S_v * H * n_tokens * n_seqs;
    const int64_t state_size_per_snap = S_v * S_v * H * n_seqs;
    float * attn_out_base  = (float *) dst->data;
    float * state_out_base = (float *) dst->data + attn_score_elems;
    const float * state_in_base = (const float *) src_state->data;
    const ggml_tensor * src_snap = (ggml_get_op_params_i32(dst, 3) != 0) ? dst->src[7] : nullptr;

    const int64_t rq3 = nev3 / neq3;
    const int64_t rk3 = nev3 / nek3;
    const float scale = 1.0f / sqrtf((float) S_v);

    const ggml_tensor * fwd_R_in    = nullptr;
    const ggml_tensor * fwd_dst_out = nullptr;
    if ((dst->flags & GGML_CPU_TFLAG_GDN_FWD) != 0) {
        ggml_cpu_gdn_fwd_lookup(params, dst, &fwd_R_in, &fwd_dst_out);
    }

    const int64_t nr = H * n_seqs;
    const int64_t n_tiles_per_head = S_v / 4;
    const int nth = params->nth;
    const int ith = params->ith;

    // Split each head across row slabs when nth > nr (e.g. 96T on H=48 -> 2 halves of 64 rows each).
    int64_t n_splits = 1;
    if (nth > nr && nr > 0) {
        n_splits = MIN(n_tiles_per_head, (int64_t) (nth / nr));
        if (n_splits < 1) n_splits = 1;
    }

    const int64_t total_tasks = nr * n_splits;
    const int64_t dt = (total_tasks + nth - 1) / nth;
    const int64_t t0 = dt * ith;
    const int64_t t1 = MIN(t0 + dt, total_tasks);

    bool used_nt = false;
    alignas(64) float tile[4 * 256];

    for (int64_t task = t0; task < t1; ++task) {
        const int64_t ir = task / n_splits;
        const int64_t sp = task % n_splits;

        const int64_t iv1 = ir % H;
        const int64_t iv3 = ir / H;
        const int64_t iq1 = iv1 % neq1;
        const int64_t ik1 = iv1 % nek1;
        const int64_t iq3 = iv3 / rq3;
        const int64_t ik3 = iv3 / rk3;

        const int64_t tile_start = (sp * n_tiles_per_head) / n_splits;
        const int64_t tile_end   = ((sp + 1) * n_tiles_per_head) / n_splits;
        const int64_t j0 = tile_start * 4;
        const int64_t j1 = tile_end * 4;

        const float * s_in = state_in_base + iv3 * state_seq_stride + iv1 * S_v * S_v;
        if (fwd_R_in != nullptr) {
            const int32_t row_idx = ((const int32_t *) fwd_R_in->src[1]->data)[iv3];
            s_in = (const float *) ((const char *) fwd_R_in->src[0]->data + (size_t) row_idx * fwd_R_in->src[0]->nb[1]) + iv1 * S_v * S_v;
        }
        float * s_out_k1 = (K == 1)
            ? (fwd_dst_out != nullptr
                ? (float *) ((char *) fwd_dst_out->data + (size_t) iv3 * fwd_dst_out->nb[1]) + iv1 * S_v * S_v
                : state_out_base + (iv3 * H + iv1) * S_v * S_v)
            : nullptr;

        float * attn_head_base = attn_out_base + (iv3 * n_tokens * H + iv1) * S_v;

        // Fast path for n_tokens == 1 (plain decode): 4-row L1d tile without extra stack copy
        if (n_tokens == 1) {
            const float * q_d = (const float *)((const char *)src_q->data + iq3 * nbq3 + iq1 * nbq1);
            const float * k_d = (const float *)((const char *)src_k->data + ik3 * nbk3 + ik1 * nbk1);
            const float * v_d = (const float *)((const char *)src_v->data + iv3 * nbv3 + iv1 * nbv1);
            const float beta_val = *(const float *)((const char *)src_beta->data + iv3 * nbb3 + iv1 * nbb1);
            const float * g_d    =  (const float *)((const char *)src_g->data    + iv3 * nbg3 + iv1 * nbg1);
            const __m512 vdecay  = _mm512_set1_ps(expf(g_d[0]));

            float * dst_state = s_out_k1;
            bool do_nt = false;
            if (K > 1) {
                if (src_snap) {
                    dst_state = (0 < src_snap->ne[2])
                        ? (float *) ((char *) src_snap->data + iv3 * src_snap->nb[1]) + iv1 * S_v * S_v
                        : nullptr;
                } else {
                    dst_state = state_out_base + (iv3 * H + iv1) * S_v * S_v;
                }
                do_nt = (dst_state != nullptr && dst_state != s_in && (((uintptr_t) dst_state & 63u) == 0));
            }

            for (int64_t j = j0; j < j1; j += 4) {
                __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                const float * sr0 = s_in + (j + 0) * S_v;
                const float * sr1 = s_in + (j + 1) * S_v;
                const float * sr2 = s_in + (j + 2) * S_v;
                const float * sr3 = s_in + (j + 3) * S_v;
                for (int64_t i = 0; i < S_v; i += 16) {
                    const __m512 vk = _mm512_loadu_ps(k_d + i);
                    a0 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_loadu_ps(sr0 + i), vdecay), vk, a0);
                    a1 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_loadu_ps(sr1 + i), vdecay), vk, a1);
                    a2 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_loadu_ps(sr2 + i), vdecay), vk, a2);
                    a3 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_loadu_ps(sr3 + i), vdecay), vk, a3);
                }
                const __m256 h0 = _mm256_add_ps(_mm512_castps512_ps256(a0), _mm512_extractf32x8_ps(a0, 1));
                const __m256 h1 = _mm256_add_ps(_mm512_castps512_ps256(a1), _mm512_extractf32x8_ps(a1, 1));
                const __m256 h2 = _mm256_add_ps(_mm512_castps512_ps256(a2), _mm512_extractf32x8_ps(a2, 1));
                const __m256 h3 = _mm256_add_ps(_mm512_castps512_ps256(a3), _mm512_extractf32x8_ps(a3, 1));
                const __m256 q0123 = _mm256_hadd_ps(_mm256_hadd_ps(h0, h1), _mm256_hadd_ps(h2, h3));
                float sum[4];
                _mm_storeu_ps(sum, _mm_add_ps(_mm256_castps256_ps128(q0123), _mm256_extractf128_ps(q0123, 1)));
                const __m512 d0 = _mm512_set1_ps((v_d[j + 0] - sum[0]) * beta_val);
                const __m512 d1 = _mm512_set1_ps((v_d[j + 1] - sum[1]) * beta_val);
                const __m512 d2 = _mm512_set1_ps((v_d[j + 2] - sum[2]) * beta_val);
                const __m512 d3 = _mm512_set1_ps((v_d[j + 3] - sum[3]) * beta_val);

                a0 = _mm512_setzero_ps(); a1 = _mm512_setzero_ps(); a2 = _mm512_setzero_ps(); a3 = _mm512_setzero_ps();
                if (dst_state != nullptr) {
                    float * so0 = dst_state + (j + 0) * S_v;
                    float * so1 = dst_state + (j + 1) * S_v;
                    float * so2 = dst_state + (j + 2) * S_v;
                    float * so3 = dst_state + (j + 3) * S_v;
                    if (do_nt) {
                        used_nt = true;
                        for (int64_t i = 0; i < S_v; i += 16) {
                            const __m512 vk = _mm512_loadu_ps(k_d + i);
                            const __m512 vq = _mm512_loadu_ps(q_d + i);
                            const __m512 s0 = _mm512_fmadd_ps(vk, d0, _mm512_mul_ps(_mm512_loadu_ps(sr0 + i), vdecay));
                            const __m512 s1 = _mm512_fmadd_ps(vk, d1, _mm512_mul_ps(_mm512_loadu_ps(sr1 + i), vdecay));
                            const __m512 s2 = _mm512_fmadd_ps(vk, d2, _mm512_mul_ps(_mm512_loadu_ps(sr2 + i), vdecay));
                            const __m512 s3 = _mm512_fmadd_ps(vk, d3, _mm512_mul_ps(_mm512_loadu_ps(sr3 + i), vdecay));
                            _mm512_stream_ps(so0 + i, s0);
                            _mm512_stream_ps(so1 + i, s1);
                            _mm512_stream_ps(so2 + i, s2);
                            _mm512_stream_ps(so3 + i, s3);
                            a0 = _mm512_fmadd_ps(s0, vq, a0);
                            a1 = _mm512_fmadd_ps(s1, vq, a1);
                            a2 = _mm512_fmadd_ps(s2, vq, a2);
                            a3 = _mm512_fmadd_ps(s3, vq, a3);
                        }
                    } else {
                        for (int64_t i = 0; i < S_v; i += 16) {
                            const __m512 vk = _mm512_loadu_ps(k_d + i);
                            const __m512 vq = _mm512_loadu_ps(q_d + i);
                            const __m512 s0 = _mm512_fmadd_ps(vk, d0, _mm512_mul_ps(_mm512_loadu_ps(sr0 + i), vdecay));
                            const __m512 s1 = _mm512_fmadd_ps(vk, d1, _mm512_mul_ps(_mm512_loadu_ps(sr1 + i), vdecay));
                            const __m512 s2 = _mm512_fmadd_ps(vk, d2, _mm512_mul_ps(_mm512_loadu_ps(sr2 + i), vdecay));
                            const __m512 s3 = _mm512_fmadd_ps(vk, d3, _mm512_mul_ps(_mm512_loadu_ps(sr3 + i), vdecay));
                            _mm512_storeu_ps(so0 + i, s0);
                            _mm512_storeu_ps(so1 + i, s1);
                            _mm512_storeu_ps(so2 + i, s2);
                            _mm512_storeu_ps(so3 + i, s3);
                            a0 = _mm512_fmadd_ps(s0, vq, a0);
                            a1 = _mm512_fmadd_ps(s1, vq, a1);
                            a2 = _mm512_fmadd_ps(s2, vq, a2);
                            a3 = _mm512_fmadd_ps(s3, vq, a3);
                        }
                    }
                } else {
                    for (int64_t i = 0; i < S_v; i += 16) {
                        const __m512 vk = _mm512_loadu_ps(k_d + i);
                        const __m512 vq = _mm512_loadu_ps(q_d + i);
                        a0 = _mm512_fmadd_ps(_mm512_fmadd_ps(vk, d0, _mm512_mul_ps(_mm512_loadu_ps(sr0 + i), vdecay)), vq, a0);
                        a1 = _mm512_fmadd_ps(_mm512_fmadd_ps(vk, d1, _mm512_mul_ps(_mm512_loadu_ps(sr1 + i), vdecay)), vq, a1);
                        a2 = _mm512_fmadd_ps(_mm512_fmadd_ps(vk, d2, _mm512_mul_ps(_mm512_loadu_ps(sr2 + i), vdecay)), vq, a2);
                        a3 = _mm512_fmadd_ps(_mm512_fmadd_ps(vk, d3, _mm512_mul_ps(_mm512_loadu_ps(sr3 + i), vdecay)), vq, a3);
                    }
                }
                const __m256 o0 = _mm256_add_ps(_mm512_castps512_ps256(a0), _mm512_extractf32x8_ps(a0, 1));
                const __m256 o1 = _mm256_add_ps(_mm512_castps512_ps256(a1), _mm512_extractf32x8_ps(a1, 1));
                const __m256 o2 = _mm256_add_ps(_mm512_castps512_ps256(a2), _mm512_extractf32x8_ps(a2, 1));
                const __m256 o3 = _mm256_add_ps(_mm512_castps512_ps256(a3), _mm512_extractf32x8_ps(a3, 1));
                const __m256 r0123 = _mm256_hadd_ps(_mm256_hadd_ps(o0, o1), _mm256_hadd_ps(o2, o3));
                _mm_storeu_ps(sum, _mm_add_ps(_mm256_castps256_ps128(r0123), _mm256_extractf128_ps(r0123, 1)));
                for (int r = 0; r < 4; ++r) {
                    attn_head_base[j + r] = sum[r] * scale;
                }
            }
            continue;
        }

        // Multi-token path (MTP verify n_tokens=2..8 & prefill): j-outer, t-inner in a 2 KiB L1d stack tile!
        // Precompute expf(g_d(t)[0]) when n_tokens <= 64 to avoid recomputing across 32 tiles per head.
        float decay_cache[64];
        const bool use_decay_cache = (n_tokens <= 64);
        if (use_decay_cache) {
            for (int64_t t = 0; t < n_tokens; ++t) {
                const float * g_d = (const float *)((const char *)src_g->data + iv3 * nbg3 + t * nbg2 + iv1 * nbg1);
                decay_cache[t] = expf(g_d[0]);
            }
        }

        for (int64_t j = j0; j < j1; j += 4) {
            float * tr0 = tile + 0 * S_v;
            float * tr1 = tile + 1 * S_v;
            float * tr2 = tile + 2 * S_v;
            float * tr3 = tile + 3 * S_v;

            for (int64_t t = 0; t < n_tokens; ++t) {
                const float * q_d = (const float *)((const char *)src_q->data + iq3 * nbq3 + t * nbq2 + iq1 * nbq1);
                const float * k_d = (const float *)((const char *)src_k->data + ik3 * nbk3 + t * nbk2 + ik1 * nbk1);
                const float * v_d = (const float *)((const char *)src_v->data + iv3 * nbv3 + t * nbv2 + iv1 * nbv1);
                const float beta_val = *(const float *)((const char *)src_beta->data + iv3 * nbb3 + t * nbb2 + iv1 * nbb1);
                const float decay = use_decay_cache
                    ? decay_cache[t]
                    : expf(*(const float *)((const char *)src_g->data + iv3 * nbg3 + t * nbg2 + iv1 * nbg1));
                const __m512 vdecay = _mm512_set1_ps(decay);

                const float * sr0 = (t == 0) ? (s_in + (j + 0) * S_v) : tr0;
                const float * sr1 = (t == 0) ? (s_in + (j + 1) * S_v) : tr1;
                const float * sr2 = (t == 0) ? (s_in + (j + 2) * S_v) : tr2;
                const float * sr3 = (t == 0) ? (s_in + (j + 3) * S_v) : tr3;

                __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                for (int64_t i = 0; i < S_v; i += 16) {
                    const __m512 vk = _mm512_loadu_ps(k_d + i);
                    a0 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_loadu_ps(sr0 + i), vdecay), vk, a0);
                    a1 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_loadu_ps(sr1 + i), vdecay), vk, a1);
                    a2 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_loadu_ps(sr2 + i), vdecay), vk, a2);
                    a3 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_loadu_ps(sr3 + i), vdecay), vk, a3);
                }
                const __m256 h0 = _mm256_add_ps(_mm512_castps512_ps256(a0), _mm512_extractf32x8_ps(a0, 1));
                const __m256 h1 = _mm256_add_ps(_mm512_castps512_ps256(a1), _mm512_extractf32x8_ps(a1, 1));
                const __m256 h2 = _mm256_add_ps(_mm512_castps512_ps256(a2), _mm512_extractf32x8_ps(a2, 1));
                const __m256 h3 = _mm256_add_ps(_mm512_castps512_ps256(a3), _mm512_extractf32x8_ps(a3, 1));
                const __m256 q0123 = _mm256_hadd_ps(_mm256_hadd_ps(h0, h1), _mm256_hadd_ps(h2, h3));
                float sum[4];
                _mm_storeu_ps(sum, _mm_add_ps(_mm256_castps256_ps128(q0123), _mm256_extractf128_ps(q0123, 1)));
                const __m512 d0 = _mm512_set1_ps((v_d[j + 0] - sum[0]) * beta_val);
                const __m512 d1 = _mm512_set1_ps((v_d[j + 1] - sum[1]) * beta_val);
                const __m512 d2 = _mm512_set1_ps((v_d[j + 2] - sum[2]) * beta_val);
                const __m512 d3 = _mm512_set1_ps((v_d[j + 3] - sum[3]) * beta_val);

                float * curr_state_o = nullptr;
                if (K > 1) {
                    const int64_t target_slot = n_tokens - 1 - t;
                    if (target_slot >= 0 && target_slot < K) {
                        if (src_snap) {
                            curr_state_o = target_slot < src_snap->ne[2]
                                ? (float *) ((char *) src_snap->data + target_slot * src_snap->nb[2] + iv3 * src_snap->nb[1]) + iv1 * S_v * S_v
                                : nullptr;
                        } else {
                            curr_state_o = state_out_base + target_slot * state_size_per_snap + (iv3 * H + iv1) * S_v * S_v;
                        }
                    }
                } else if (t == n_tokens - 1) {
                    curr_state_o = s_out_k1;
                }

                const bool do_nt = (curr_state_o != nullptr && K > 1 && (((uintptr_t) curr_state_o & 63u) == 0));
                a0 = _mm512_setzero_ps(); a1 = _mm512_setzero_ps(); a2 = _mm512_setzero_ps(); a3 = _mm512_setzero_ps();

                if (do_nt) {
                    used_nt = true;
                    float * co0 = curr_state_o + (j + 0) * S_v;
                    float * co1 = curr_state_o + (j + 1) * S_v;
                    float * co2 = curr_state_o + (j + 2) * S_v;
                    float * co3 = curr_state_o + (j + 3) * S_v;
                    const bool need_tile = (t + 1 < n_tokens);
                    if (need_tile) {
                        for (int64_t i = 0; i < S_v; i += 16) {
                            const __m512 vk = _mm512_loadu_ps(k_d + i);
                            const __m512 vq = _mm512_loadu_ps(q_d + i);
                            const __m512 s0 = _mm512_fmadd_ps(vk, d0, _mm512_mul_ps(_mm512_loadu_ps(sr0 + i), vdecay));
                            const __m512 s1 = _mm512_fmadd_ps(vk, d1, _mm512_mul_ps(_mm512_loadu_ps(sr1 + i), vdecay));
                            const __m512 s2 = _mm512_fmadd_ps(vk, d2, _mm512_mul_ps(_mm512_loadu_ps(sr2 + i), vdecay));
                            const __m512 s3 = _mm512_fmadd_ps(vk, d3, _mm512_mul_ps(_mm512_loadu_ps(sr3 + i), vdecay));
                            _mm512_store_ps(tr0 + i, s0); _mm512_stream_ps(co0 + i, s0);
                            _mm512_store_ps(tr1 + i, s1); _mm512_stream_ps(co1 + i, s1);
                            _mm512_store_ps(tr2 + i, s2); _mm512_stream_ps(co2 + i, s2);
                            _mm512_store_ps(tr3 + i, s3); _mm512_stream_ps(co3 + i, s3);
                            a0 = _mm512_fmadd_ps(s0, vq, a0);
                            a1 = _mm512_fmadd_ps(s1, vq, a1);
                            a2 = _mm512_fmadd_ps(s2, vq, a2);
                            a3 = _mm512_fmadd_ps(s3, vq, a3);
                        }
                    } else {
                        for (int64_t i = 0; i < S_v; i += 16) {
                            const __m512 vk = _mm512_loadu_ps(k_d + i);
                            const __m512 vq = _mm512_loadu_ps(q_d + i);
                            const __m512 s0 = _mm512_fmadd_ps(vk, d0, _mm512_mul_ps(_mm512_loadu_ps(sr0 + i), vdecay));
                            const __m512 s1 = _mm512_fmadd_ps(vk, d1, _mm512_mul_ps(_mm512_loadu_ps(sr1 + i), vdecay));
                            const __m512 s2 = _mm512_fmadd_ps(vk, d2, _mm512_mul_ps(_mm512_loadu_ps(sr2 + i), vdecay));
                            const __m512 s3 = _mm512_fmadd_ps(vk, d3, _mm512_mul_ps(_mm512_loadu_ps(sr3 + i), vdecay));
                            _mm512_stream_ps(co0 + i, s0);
                            _mm512_stream_ps(co1 + i, s1);
                            _mm512_stream_ps(co2 + i, s2);
                            _mm512_stream_ps(co3 + i, s3);
                            a0 = _mm512_fmadd_ps(s0, vq, a0);
                            a1 = _mm512_fmadd_ps(s1, vq, a1);
                            a2 = _mm512_fmadd_ps(s2, vq, a2);
                            a3 = _mm512_fmadd_ps(s3, vq, a3);
                        }
                    }
                } else if (curr_state_o != nullptr) {
                    float * co0 = curr_state_o + (j + 0) * S_v;
                    float * co1 = curr_state_o + (j + 1) * S_v;
                    float * co2 = curr_state_o + (j + 2) * S_v;
                    float * co3 = curr_state_o + (j + 3) * S_v;
                    const bool need_tile = (t + 1 < n_tokens);
                    for (int64_t i = 0; i < S_v; i += 16) {
                        const __m512 vk = _mm512_loadu_ps(k_d + i);
                        const __m512 vq = _mm512_loadu_ps(q_d + i);
                        const __m512 s0 = _mm512_fmadd_ps(vk, d0, _mm512_mul_ps(_mm512_loadu_ps(sr0 + i), vdecay));
                        const __m512 s1 = _mm512_fmadd_ps(vk, d1, _mm512_mul_ps(_mm512_loadu_ps(sr1 + i), vdecay));
                        const __m512 s2 = _mm512_fmadd_ps(vk, d2, _mm512_mul_ps(_mm512_loadu_ps(sr2 + i), vdecay));
                        const __m512 s3 = _mm512_fmadd_ps(vk, d3, _mm512_mul_ps(_mm512_loadu_ps(sr3 + i), vdecay));
                        if (need_tile) {
                            _mm512_store_ps(tr0 + i, s0);
                            _mm512_store_ps(tr1 + i, s1);
                            _mm512_store_ps(tr2 + i, s2);
                            _mm512_store_ps(tr3 + i, s3);
                        }
                        _mm512_storeu_ps(co0 + i, s0);
                        _mm512_storeu_ps(co1 + i, s1);
                        _mm512_storeu_ps(co2 + i, s2);
                        _mm512_storeu_ps(co3 + i, s3);
                        a0 = _mm512_fmadd_ps(s0, vq, a0);
                        a1 = _mm512_fmadd_ps(s1, vq, a1);
                        a2 = _mm512_fmadd_ps(s2, vq, a2);
                        a3 = _mm512_fmadd_ps(s3, vq, a3);
                    }
                } else {
                    for (int64_t i = 0; i < S_v; i += 16) {
                        const __m512 vk = _mm512_loadu_ps(k_d + i);
                        const __m512 vq = _mm512_loadu_ps(q_d + i);
                        const __m512 s0 = _mm512_fmadd_ps(vk, d0, _mm512_mul_ps(_mm512_loadu_ps(sr0 + i), vdecay));
                        const __m512 s1 = _mm512_fmadd_ps(vk, d1, _mm512_mul_ps(_mm512_loadu_ps(sr1 + i), vdecay));
                        const __m512 s2 = _mm512_fmadd_ps(vk, d2, _mm512_mul_ps(_mm512_loadu_ps(sr2 + i), vdecay));
                        const __m512 s3 = _mm512_fmadd_ps(vk, d3, _mm512_mul_ps(_mm512_loadu_ps(sr3 + i), vdecay));
                        _mm512_store_ps(tr0 + i, s0);
                        _mm512_store_ps(tr1 + i, s1);
                        _mm512_store_ps(tr2 + i, s2);
                        _mm512_store_ps(tr3 + i, s3);
                        a0 = _mm512_fmadd_ps(s0, vq, a0);
                        a1 = _mm512_fmadd_ps(s1, vq, a1);
                        a2 = _mm512_fmadd_ps(s2, vq, a2);
                        a3 = _mm512_fmadd_ps(s3, vq, a3);
                    }
                }
                const __m256 o0 = _mm256_add_ps(_mm512_castps512_ps256(a0), _mm512_extractf32x8_ps(a0, 1));
                const __m256 o1 = _mm256_add_ps(_mm512_castps512_ps256(a1), _mm512_extractf32x8_ps(a1, 1));
                const __m256 o2 = _mm256_add_ps(_mm512_castps512_ps256(a2), _mm512_extractf32x8_ps(a2, 1));
                const __m256 o3 = _mm256_add_ps(_mm512_castps512_ps256(a3), _mm512_extractf32x8_ps(a3, 1));
                const __m256 r0123 = _mm256_hadd_ps(_mm256_hadd_ps(o0, o1), _mm256_hadd_ps(o2, o3));
                _mm_storeu_ps(sum, _mm_add_ps(_mm256_castps256_ps128(r0123), _mm256_extractf128_ps(r0123, 1)));
                float * attn_t = attn_head_base + t * (S_v * H);
                for (int r = 0; r < 4; ++r) {
                    attn_t[j + r] = sum[r] * scale;
                }
            }
        }
    }
    if (used_nt) {
        _mm_sfence();
    }
    return true;
}
#endif

static void ggml_compute_forward_gated_delta_net_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

#if defined(__AVX512F__)
    if (ggml_compute_forward_gated_delta_net_rowtile_avx512(params, dst)) {
        return;
    }
#endif

    ggml_tensor * V = dst->src[2];
    int64_t nr = V->ne[1] * V->ne[3];

    // disable for NUMA
    const bool disable_chunking = ggml_is_numa() || ggml_static_chunks();

    int nth = params->nth;
    int ith = params->ith;

    // 4x chunks per thread
    int nth_scaled = nth * 4;
    int64_t chunk_size = (nr + nth_scaled - 1) / nth_scaled;
    int64_t nchunk     = (nr + chunk_size - 1) / chunk_size;

    if (nth == 1 || nchunk < nth || disable_chunking) {
      nchunk = nth;
    }

    if (nchunk == nth) {
        // Static 1-chunk-per-thread: skip shared atomic counter and full-team barrier (36 barriers/tok saved on Q38FN)
        const int64_t dr  = (nr + nth - 1) / nth;
        const int64_t ir0 = dr * ith;
        const int64_t ir1 = MIN(ir0 + dr, nr);
        if (ir0 < ir1) {
            ggml_compute_forward_gated_delta_net_one_chunk(params, dst, ir0, ir1);
        }
        return;
    }

    if (ith == 0) {
      ggml_threadpool_chunk_set(params->threadpool, nth);
    }

    ggml_barrier(params->threadpool);

    const int64_t dr = (nr + nchunk - 1) / nchunk;

    int current_chunk = ith;

    while (current_chunk < nchunk) {
        const int64_t ir0 = dr * current_chunk;
        const int64_t ir1 = MIN(ir0 + dr, nr);

        ggml_compute_forward_gated_delta_net_one_chunk(params, dst, ir0, ir1);
        current_chunk = ggml_threadpool_chunk_add(params->threadpool, 1);
    }
}

void ggml_compute_forward_gated_delta_net(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    // [CH-LB1] the CPU kernel is F32-only for the recurrent state and for dst (which carries the
    // state region). supports_op refuses a BF16 state; this abort catches any path that bypasses it
    // (a direct ggml_graph_compute, a scheduler forced onto CPU) instead of computing garbage.
    if (dst->src[5]->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        GGML_ABORT("gated_delta_net: CPU backend supports an F32 recurrent state only (state type %s, dst type %s); "
                   "unset GGML_CUDA_GDN_STATE_BF16 for any model whose GDN layers run on CPU",
                   ggml_type_name(dst->src[5]->type), ggml_type_name(dst->type));
    }

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_gated_delta_net_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}


// ggml_compute_forward_dsv4_hc_comb

static void ggml_dsv4_hc_comb_norm_cols(float * comb, float eps) {
    constexpr int64_t hc = 4;

    for (int64_t idst = 0; idst < hc; ++idst) {
        float sum = eps;
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += comb[idst + hc*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            comb[idst + hc*isrc] *= inv_sum;
        }
    }
}

static void ggml_dsv4_hc_comb_norm_rows(float * comb, float eps) {
    constexpr int64_t hc = 4;

    for (int64_t isrc = 0; isrc < hc; ++isrc) {
        float sum = eps;
        for (int64_t idst = 0; idst < hc; ++idst) {
            sum += comb[idst + hc*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int64_t idst = 0; idst < hc; ++idst) {
            comb[idst + hc*isrc] *= inv_sum;
        }
    }
}

static void ggml_compute_forward_dsv4_hc_comb_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc = 4;
    constexpr int64_t comb_offset = 2*hc;
    constexpr int64_t hc_mix_dim = (2 + hc)*hc;

    const int64_t n_tokens = mixes->ne[1];

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == hc);
    GGML_ASSERT(dst->ne[1] == hc);
    GGML_ASSERT(dst->ne[2] == n_tokens);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);
    GGML_ASSERT(n_iter > 0);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t dr  = (n_tokens + nth - 1) / nth;
    const int64_t it0 = dr * ith;
    const int64_t it1 = MIN(it0 + dr, n_tokens);

    const float scale_comb = *(const float *) ((const char *) scale->data + 2*nbs0);

    for (int64_t it = it0; it < it1; ++it) {
        float comb[hc*hc];

        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            float max = -INFINITY;
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t idx = idst + hc*isrc;
                const float xv = *(const float *) ((const char *) mixes->data + (comb_offset + idx)*nbm0 + it*nbm1);
                const float bv = *(const float *) ((const char *) base->data  + (comb_offset + idx)*nbb0);
                const float v = xv * scale_comb + bv;
                comb[idx] = v;
                max = MAX(max, v);
            }

            float sum = 0.0f;
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t idx = idst + hc*isrc;
                const float v = expf(comb[idx] - max);
                comb[idx] = v;
                sum += v;
            }

            const float inv_sum = 1.0f / sum;
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t idx = idst + hc*isrc;
                comb[idx] = comb[idx] * inv_sum + eps;
            }
        }

        ggml_dsv4_hc_comb_norm_cols(comb, eps);
        for (int32_t i = 1; i < n_iter; ++i) {
            ggml_dsv4_hc_comb_norm_rows(comb, eps);
            ggml_dsv4_hc_comb_norm_cols(comb, eps);
        }

        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t idx = idst + hc*isrc;
                *(float *) ((char *) dst->data + idst*nbd0 + isrc*nbd1 + it*nbd2) = comb[idx];
            }
        }
    }
}

void ggml_compute_forward_dsv4_hc_comb(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_dsv4_hc_comb_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_dsv4_hc_pre

static void ggml_compute_forward_dsv4_hc_pre_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    GGML_ASSERT(dst->ne[0] == n_embd);
    GGML_ASSERT(dst->ne[1] == n_tokens);
    GGML_ASSERT(weights->ne[0] == hc);
    GGML_ASSERT(weights->ne[1] == n_tokens);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nr  = n_embd * n_tokens;
    const int64_t dr  = (nr + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    const bool contiguous = (nbx0 == sizeof(float) && nbd0 == sizeof(float));
    if (contiguous) {
        int64_t ir = ir0;
        while (ir < ir1) {
            const int64_t it       = ir / n_embd;
            const int64_t i0_start = ir - it * n_embd;
            const int64_t i0_end   = MIN(n_embd, i0_start + (ir1 - ir));
            const char *  x_base   = (const char *) x->data + it * nbx2;
            const char *  w_base   = (const char *) weights->data + it * nbw1;
            float *       dst_ptr  = (float *) ((char *) dst->data + it * nbd1);

            if (hc == 4) {
                const float * x0 = (const float *) (x_base + 0 * nbx1);
                const float * x1 = (const float *) (x_base + 1 * nbx1);
                const float * x2 = (const float *) (x_base + 2 * nbx1);
                const float * x3 = (const float *) (x_base + 3 * nbx1);
                const float w0 = *(const float *) (w_base + 0 * nbw0);
                const float w1 = *(const float *) (w_base + 1 * nbw0);
                const float w2 = *(const float *) (w_base + 2 * nbw0);
                const float w3 = *(const float *) (w_base + 3 * nbw0);
                int64_t i0 = i0_start;
#if defined(__AVX512F__)
                const __m512 vw0 = _mm512_set1_ps(w0);
                const __m512 vw1 = _mm512_set1_ps(w1);
                const __m512 vw2 = _mm512_set1_ps(w2);
                const __m512 vw3 = _mm512_set1_ps(w3);
                for (; i0 + 16 <= i0_end; i0 += 16) {
                    __m512 acc = _mm512_mul_ps(_mm512_loadu_ps(x0 + i0), vw0);
                    acc = _mm512_fmadd_ps(_mm512_loadu_ps(x1 + i0), vw1, acc);
                    acc = _mm512_fmadd_ps(_mm512_loadu_ps(x2 + i0), vw2, acc);
                    acc = _mm512_fmadd_ps(_mm512_loadu_ps(x3 + i0), vw3, acc);
                    _mm512_storeu_ps(dst_ptr + i0, acc);
                }
#endif
                for (; i0 < i0_end; ++i0) {
                    dst_ptr[i0] = x0[i0] * w0 + x1[i0] * w1 + x2[i0] * w2 + x3[i0] * w3;
                }
            } else {
                for (int64_t i0 = i0_start; i0 < i0_end; ++i0) {
                    dst_ptr[i0] = 0.0f;
                }
                for (int64_t ih = 0; ih < hc; ++ih) {
                    const float * xh = (const float *) (x_base + ih * nbx1);
                    const float   wh = *(const float *) (w_base + ih * nbw0);
                    int64_t i0 = i0_start;
#if defined(__AVX512F__)
                    const __m512 vwh = _mm512_set1_ps(wh);
                    for (; i0 + 16 <= i0_end; i0 += 16) {
                        __m512 acc = _mm512_loadu_ps(dst_ptr + i0);
                        acc = _mm512_fmadd_ps(_mm512_loadu_ps(xh + i0), vwh, acc);
                        _mm512_storeu_ps(dst_ptr + i0, acc);
                    }
#endif
                    for (; i0 < i0_end; ++i0) {
                        dst_ptr[i0] += xh[i0] * wh;
                    }
                }
            }
            ir += (i0_end - i0_start);
        }
        return;
    }

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i0 = ir % n_embd;
        const int64_t it = ir / n_embd;

        float sum = 0.0f;
        for (int64_t ih = 0; ih < hc; ++ih) {
            const float xv = *(const float *) ((const char *) x->data       + i0*nbx0 + ih*nbx1 + it*nbx2);
            const float wv = *(const float *) ((const char *) weights->data + ih*nbw0 + it*nbw1);
            sum += xv * wv;
        }

        *(float *) ((char *) dst->data + i0*nbd0 + it*nbd1) = sum;
    }
}

void ggml_compute_forward_dsv4_hc_pre(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_dsv4_hc_pre_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// OPT-23: env-gated GGML_CPU_HC_PRE_NORM_FUSE=1 (default OFF) DSV4_HC_PRE -> RMS_NORM -> MUL(gamma).
// Bit-exact to the unfused sequence at the same nth: every hc_pre element reproduces the lane/tail
// arithmetic (FMA chain vs mul/add chain) that the reference hc_pre partition would assign it, and the
// FP64 sum-of-squares mirrors rms_norm_f32's K-split (1 barrier) or row path (0 barriers) selection.
extern "C" int ggml_cpu_hc_pre_norm_fuse_enabled(void) {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_HC_PRE_NORM_FUSE");
        v = (e != nullptr && atoi(e) == 1) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v;
}

#if defined(__AVX512F__)
// y[c0..c1) = hc_pre(token it) with the per-element arithmetic of the reference nth-way hc_pre partition.
static inline void ggml_hc_pre4_cols_ref_exact(
        const char * x_base, size_t nbx1, const float * w4, float * y,
        int64_t it, int64_t n_embd, int64_t nr, int64_t dr, int64_t c0, int64_t c1) {
    const float * x0 = (const float *) (x_base + 0 * nbx1);
    const float * x1 = (const float *) (x_base + 1 * nbx1);
    const float * x2 = (const float *) (x_base + 2 * nbx1);
    const float * x3 = (const float *) (x_base + 3 * nbx1);
    const float w0 = w4[0], w1 = w4[1], w2 = w4[2], w3 = w4[3];
    const __m512 vw0 = _mm512_set1_ps(w0);
    const __m512 vw1 = _mm512_set1_ps(w1);
    const __m512 vw2 = _mm512_set1_ps(w2);
    const __m512 vw3 = _mm512_set1_ps(w3);
    const int64_t row0 = it * n_embd;
    int64_t g = row0 + c0;
    const int64_t gend = row0 + c1;
    while (g < gend) {
        const int64_t t     = g / dr;
        const int64_t seg_s = MAX(t * dr, row0);
        const int64_t seg_e = MIN(MIN((t + 1) * dr, nr), row0 + n_embd);
        const int64_t vend  = seg_s + ((seg_e - seg_s) / 16) * 16;
        const int64_t e     = MIN(gend, seg_e);
        int64_t i = g - row0;
        const int64_t iv = MIN(e, vend) - row0;
        for (; i + 16 <= iv; i += 16) {
            __m512 acc = _mm512_mul_ps(_mm512_loadu_ps(x0 + i), vw0);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(x1 + i), vw1, acc);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(x2 + i), vw2, acc);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(x3 + i), vw3, acc);
            _mm512_storeu_ps(y + i, acc);
        }
        if (i < iv) {
            const __mmask16 m = (__mmask16) ((1u << (iv - i)) - 1u);
            __m512 acc = _mm512_mul_ps(_mm512_maskz_loadu_ps(m, x0 + i), vw0);
            acc = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, x1 + i), vw1, acc);
            acc = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, x2 + i), vw2, acc);
            acc = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, x3 + i), vw3, acc);
            _mm512_mask_storeu_ps(y + i, m, acc);
            i = iv;
        }
        for (; i < e - row0; ++i) {
            y[i] = x0[i] * w0 + x1[i] * w1 + x2[i] * w2 + x3[i] * w3;
        }
        g = e;
    }
}
#endif

void ggml_compute_forward_dsv4_hc_pre_rms_norm_mul_fused(
        const ggml_compute_params * params,
        ggml_tensor * hc_pre,
        ggml_tensor * rms,
        ggml_tensor * mul) {
#if defined(__AVX512F__)
    const ggml_tensor * x       = hc_pre->src[0];
    const ggml_tensor * weights = hc_pre->src[1];
    const ggml_tensor * gamma   = (mul->src[0] == rms) ? mul->src[1] : mul->src[0];

    GGML_ASSERT(x->ne[1] == 4 && x->nb[0] == sizeof(float) && hc_pre->nb[0] == sizeof(float));
    GGML_ASSERT(mul->nb[0] == sizeof(float) && gamma->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t n_embd = x->ne[0];
    const int64_t T      = x->ne[2];
    const size_t  nbx1   = x->nb[1];
    const size_t  nbx2   = x->nb[2];
    const size_t  nbw1   = weights->nb[1];
    const size_t  nby1   = mul->nb[1];
    const float * w      = (const float *) gamma->data;

    // reference hc_pre partition (flattened n_embd*T, ceil split)
    const int64_t nr_hc = n_embd * T;
    const int64_t dr_hc = (nr_hc + nth - 1) / nth;

    float eps;
    memcpy(&eps, rms->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = n_embd;
    const int64_t nr   = T;

    if (!params->use_ref && ne00 >= 4096 && nr > 0 && nr <= 16 && nth >= 2 * nr &&
            params->wdata != nullptr && params->wsize >= (size_t) nth * sizeof(double)) {
        const int64_t k_splits = nth / nr;
        const int64_t n_active = nr * k_splits;
        double * partials = (double *) params->wdata;
        const int64_t ir = ith / k_splits;
        const int64_t ks = ith % k_splits;
        const int64_t k0 = (ne00 * ks) / k_splits;
        const int64_t k1 = (ne00 * (ks + 1)) / k_splits;
        float * y = ith < n_active ? (float *) ((char *) mul->data + ir * nby1) : nullptr;
        if (ith < n_active) {
            ggml_hc_pre4_cols_ref_exact((const char *) x->data + ir * nbx2, nbx1,
                    (const float *) ((const char *) weights->data + ir * nbw1), y,
                    ir, n_embd, nr_hc, dr_hc, k0, k1);
            __m512d vsum0 = _mm512_setzero_pd();
            __m512d vsum1 = _mm512_setzero_pd();
            int64_t k = k0;
            for (; k + 15 < k1; k += 16) {
                __m512d d0 = _mm512_cvtps_pd(_mm256_loadu_ps(y + k));
                __m512d d1 = _mm512_cvtps_pd(_mm256_loadu_ps(y + k + 8));
                vsum0 = _mm512_fmadd_pd(d0, d0, vsum0);
                vsum1 = _mm512_fmadd_pd(d1, d1, vsum1);
            }
            double sum_local = _mm512_reduce_add_pd(_mm512_add_pd(vsum0, vsum1));
            for (; k < k1; ++k) {
                sum_local += (double) y[k] * (double) y[k];
            }
            partials[ith] = sum_local;
        }
        ggml_barrier(params->threadpool);
        if (ith < n_active) {
            double sum = 0.0;
            for (int64_t s = 0; s < k_splits; ++s) {
                sum += partials[ir * k_splits + s];
            }
            const float mean  = (float) (sum / ne00);
            const float scale = 1.0f / sqrtf(mean + eps);
            const __m512 vscale = _mm512_set1_ps(scale);
            int64_t k = k0;
            for (; k + 15 < k1; k += 16) {
                __m512 vx = _mm512_loadu_ps(y + k);
                __m512 vw = _mm512_loadu_ps(w + k);
                _mm512_storeu_ps(y + k, _mm512_mul_ps(_mm512_mul_ps(vx, vscale), vw));
            }
            for (; k < k1; ++k) {
                y[k] = y[k] * scale * w[k];
            }
        }
        return;
    }

    // row path: 0 internal barriers
    const int64_t ir0 = (nr * ith) / nth;
    const int64_t ir1 = (nr * (ith + 1)) / nth;
    for (int64_t ir = ir0; ir < ir1; ++ir) {
        float * y = (float *) ((char *) mul->data + ir * nby1);
        ggml_hc_pre4_cols_ref_exact((const char *) x->data + ir * nbx2, nbx1,
                (const float *) ((const char *) weights->data + ir * nbw1), y,
                ir, n_embd, nr_hc, dr_hc, 0, n_embd);

        double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0, sum3 = 0.0;
        double sum4 = 0.0, sum5 = 0.0, sum6 = 0.0, sum7 = 0.0;
        int64_t i00 = 0;
        for (; i00 + 7 < ne00; i00 += 8) {
            sum0 += (double)(y[i00 + 0] * y[i00 + 0]);
            sum1 += (double)(y[i00 + 1] * y[i00 + 1]);
            sum2 += (double)(y[i00 + 2] * y[i00 + 2]);
            sum3 += (double)(y[i00 + 3] * y[i00 + 3]);
            sum4 += (double)(y[i00 + 4] * y[i00 + 4]);
            sum5 += (double)(y[i00 + 5] * y[i00 + 5]);
            sum6 += (double)(y[i00 + 6] * y[i00 + 6]);
            sum7 += (double)(y[i00 + 7] * y[i00 + 7]);
        }
        ggml_float sum = sum0;
        sum += sum1;
        sum += sum2;
        sum += sum3;
        sum += sum4;
        sum += sum5;
        sum += sum6;
        sum += sum7;
        for (; i00 < ne00; i00++) {
            sum += (ggml_float)(y[i00] * y[i00]);
        }

        const float mean  = sum/ne00;
        const float scale = 1.0f/sqrtf(mean + eps);

        for (int64_t i = 0; i < ne00; i++) {
            y[i] = y[i] * scale * w[i];
        }
    }
#else
    GGML_UNUSED(params); GGML_UNUSED(hc_pre); GGML_UNUSED(rms); GGML_UNUSED(mul);
    GGML_ABORT("hc_pre_rms_norm_mul fusion requires AVX-512");
#endif
}

// ggml_compute_forward_dsv4_hc_post

static void ggml_compute_forward_dsv4_hc_post_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst, const ggml_tensor * add_a, const ggml_tensor * add_b) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * post     = dst->src[2];
    const ggml_tensor * comb     = dst->src[3];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(post->type == GGML_TYPE_F32);
    GGML_ASSERT(comb->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    GGML_ASSERT(dst->ne[0] == n_embd);
    GGML_ASSERT(dst->ne[1] == hc);
    GGML_ASSERT(dst->ne[2] == n_tokens);
    GGML_ASSERT(residual->ne[0] == n_embd);
    GGML_ASSERT(residual->ne[2] == n_tokens);
    GGML_ASSERT(post->ne[0] == hc);
    GGML_ASSERT(post->ne[1] == n_tokens);
    GGML_ASSERT(comb->ne[0] == hc);
    GGML_ASSERT(comb->ne[1] == hc);
    GGML_ASSERT(comb->ne[2] == n_tokens);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbc, comb,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nr  = n_embd * hc * n_tokens;
    const int64_t dr  = (nr + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    const bool contiguous = (nbx0 == sizeof(float) && nbr0 == sizeof(float) && nbd0 == sizeof(float));
    if (contiguous) {
        int64_t ir = ir0;
        while (ir < ir1) {
            const int64_t row      = ir / n_embd;
            const int64_t it       = row / hc;
            const int64_t idst     = row - it * hc;
            const int64_t i0_start = ir - row * n_embd;
            const int64_t i0_end   = MIN(n_embd, i0_start + (ir1 - ir));
            const float * x_ptr    = (const float *) ((const char *) x->data + it * nbx1);
            const float * a_ptr    = add_a ? (const float *) ((const char *) add_a->data + it * add_a->nb[1]) : nullptr;
            const float * b_ptr    = add_b ? (const float *) ((const char *) add_b->data + it * add_b->nb[1]) : nullptr;
            const char *  r_base   = (const char *) residual->data + it * nbr2;
            const char *  c_base   = (const char *) comb->data + idst * nbc0 + it * nbc2;
            const float   pv       = *(const float *) ((const char *) post->data + idst * nbp0 + it * nbp1);
            float *       dst_ptr  = (float *) ((char *) dst->data + idst * nbd1 + it * nbd2);

            if (hc == 4) {
                const float * r0 = (const float *) (r_base + 0 * nbr1);
                const float * r1 = (const float *) (r_base + 1 * nbr1);
                const float * r2 = (const float *) (r_base + 2 * nbr1);
                const float * r3 = (const float *) (r_base + 3 * nbr1);
                const float c0 = *(const float *) (c_base + 0 * nbc1);
                const float c1 = *(const float *) (c_base + 1 * nbc1);
                const float c2 = *(const float *) (c_base + 2 * nbc1);
                const float c3 = *(const float *) (c_base + 3 * nbc1);
                int64_t i0 = i0_start;
#if defined(__AVX512F__)
                const __m512 vpv = _mm512_set1_ps(pv);
                const __m512 vc0 = _mm512_set1_ps(c0);
                const __m512 vc1 = _mm512_set1_ps(c1);
                const __m512 vc2 = _mm512_set1_ps(c2);
                const __m512 vc3 = _mm512_set1_ps(c3);
                for (; i0 + 16 <= i0_end; i0 += 16) {
                    const __m512 vx = a_ptr ? _mm512_add_ps(_mm512_loadu_ps(a_ptr + i0), _mm512_loadu_ps(b_ptr + i0)) : _mm512_loadu_ps(x_ptr + i0);
                    __m512 acc = _mm512_mul_ps(vx, vpv);
                    acc = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + i0), vc0, acc);
                    acc = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + i0), vc1, acc);
                    acc = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + i0), vc2, acc);
                    acc = _mm512_fmadd_ps(_mm512_loadu_ps(r3 + i0), vc3, acc);
                    _mm512_storeu_ps(dst_ptr + i0, acc);
                }
#endif
                for (; i0 < i0_end; ++i0) {
                    const float xv = a_ptr ? a_ptr[i0] + b_ptr[i0] : x_ptr[i0];
                    dst_ptr[i0] = xv * pv + r0[i0] * c0 + r1[i0] * c1 + r2[i0] * c2 + r3[i0] * c3;
                }
            } else {
                {
                    int64_t i0 = i0_start;
#if defined(__AVX512F__)
                    const __m512 vpv = _mm512_set1_ps(pv);
                    for (; i0 + 16 <= i0_end; i0 += 16) {
                        const __m512 vx = a_ptr ? _mm512_add_ps(_mm512_loadu_ps(a_ptr + i0), _mm512_loadu_ps(b_ptr + i0)) : _mm512_loadu_ps(x_ptr + i0);
                        _mm512_storeu_ps(dst_ptr + i0, _mm512_mul_ps(vx, vpv));
                    }
#endif
                    for (; i0 < i0_end; ++i0) {
                        const float xv = a_ptr ? a_ptr[i0] + b_ptr[i0] : x_ptr[i0];
                        dst_ptr[i0] = xv * pv;
                    }
                }
                for (int64_t isrc = 0; isrc < hc; ++isrc) {
                    const float * rs = (const float *) (r_base + isrc * nbr1);
                    const float   cv = *(const float *) (c_base + isrc * nbc1);
                    int64_t i0 = i0_start;
#if defined(__AVX512F__)
                    const __m512 vcv = _mm512_set1_ps(cv);
                    for (; i0 + 16 <= i0_end; i0 += 16) {
                        __m512 acc = _mm512_loadu_ps(dst_ptr + i0);
                        acc = _mm512_fmadd_ps(_mm512_loadu_ps(rs + i0), vcv, acc);
                        _mm512_storeu_ps(dst_ptr + i0, acc);
                    }
#endif
                    for (; i0 < i0_end; ++i0) {
                        dst_ptr[i0] += rs[i0] * cv;
                    }
                }
            }
            ir += (i0_end - i0_start);
        }
        return;
    }

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i0     = ir % n_embd;
        const int64_t idst   = (ir / n_embd) % hc;
        const int64_t it     = ir / (n_embd * hc);

        const float xv = add_a ? *(const float *) ((const char *) add_a->data + i0*add_a->nb[0] + it*add_a->nb[1]) +
                                 *(const float *) ((const char *) add_b->data + i0*add_b->nb[0] + it*add_b->nb[1]) :
                                 *(const float *) ((const char *) x->data + i0*nbx0 + it*nbx1);
        const float pv = *(const float *) ((const char *) post->data + idst*nbp0 + it*nbp1);

        float sum = xv * pv;
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            const float rv = *(const float *) ((const char *) residual->data + i0*nbr0 + isrc*nbr1 + it*nbr2);
            const float cv = *(const float *) ((const char *) comb->data     + idst*nbc0 + isrc*nbc1 + it*nbc2);
            sum += rv * cv;
        }

        *(float *) ((char *) dst->data + i0*nbd0 + idst*nbd1 + it*nbd2) = sum;
    }
}

void ggml_compute_forward_dsv4_hc_post(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_dsv4_hc_post_f32(params, dst, nullptr, nullptr);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

void ggml_compute_forward_dsv4_hc_post_add(
        const ggml_compute_params * params, ggml_tensor * dst) {
    ggml_compute_forward_dsv4_hc_post_f32(params, dst, dst->src[0]->src[0], dst->src[0]->src[1]);
}

// ggml_compute_forward_rwkv_wkv7

static void ggml_compute_forward_rwkv_wkv7_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const int64_t T = dst->src[1]->ne[2];
    const int64_t C = dst->ne[0];
    const int64_t HEADS = dst->src[1]->ne[1];
    const int64_t n_seqs = dst->src[6]->ne[1];
    const int64_t head_size = C / HEADS;

    float * dst_data = (float *) dst->data;
    float * state = ((float *) dst->data) + C * T;

    const int ith = params->ith;
    const int nth = params->nth;

    const int h_start =  (HEADS * (ith    )) / nth;
    const int h_end   = ((HEADS * (ith + 1)) / nth < HEADS) ?
                         (HEADS * (ith + 1)) / nth : HEADS;

    float * r = (float *) dst->src[0]->data;
    float * w = (float *) dst->src[1]->data;
    float * k = (float *) dst->src[2]->data;
    float * v = (float *) dst->src[3]->data;
    float * a = (float *) dst->src[4]->data;
    float * b = (float *) dst->src[5]->data;

    int64_t t_stride = HEADS * head_size; // Same to C

    int64_t h_stride = C / HEADS;
    GGML_ASSERT(C % HEADS == 0); // C must be divisible by HEADS
    int64_t h_stride_2d = head_size * head_size;

#if defined(__AVX512F__)
    // OPT-182: shard by (seq, head, 4-row tile) and keep the 4 state rows (16 ZMM)
    // resident across all tokens of the sequence; state rows are independent.
    {
        static std::atomic<int> opt182_cached{-1};
        if (head_size == 64 && !params->use_ref && T % n_seqs == 0 &&
            ggml_opt_enabled(opt182_cached, "GGML_CPU_RWKV7_REG_TILE_AVX512")) {
            const int64_t T_seq = T / n_seqs;
            const int64_t n_items = n_seqs * HEADS * 16;
            const int64_t it0 = (n_items * ith) / nth;
            const int64_t it1 = (n_items * (ith + 1)) / nth;
            const float * s_in = (const float *) dst->src[6]->data;
            for (int64_t it = it0; it < it1; it++) {
                const int64_t seq  = it / (HEADS * 16);
                const int64_t h    = (it / 16) % HEADS;
                const int64_t i0   = (it % 16) * 4;
                const int64_t soff = head_size * C * seq + h * h_stride_2d + i0 * head_size;
                __m512 S[4][4];
                for (int rr = 0; rr < 4; rr++) for (int c = 0; c < 4; c++)
                    S[rr][c] = _mm512_loadu_ps(s_in + soff + rr * 64 + c * 16);
                for (int64_t tt = 0; tt < T_seq; tt++) {
                    const int64_t o = (seq * T_seq + tt) * t_stride + h * h_stride;
                    __m512 A[4], B[4], W[4], K[4], R[4];
                    for (int c = 0; c < 4; c++) {
                        A[c] = _mm512_loadu_ps(a + o + c * 16);
                        B[c] = _mm512_loadu_ps(b + o + c * 16);
                        W[c] = _mm512_loadu_ps(w + o + c * 16);
                        K[c] = _mm512_loadu_ps(k + o + c * 16);
                        R[c] = _mm512_loadu_ps(r + o + c * 16);
                    }
                    for (int rr = 0; rr < 4; rr++) {
                        __m512 d0 = _mm512_mul_ps(A[0], S[rr][0]);
                        __m512 d1 = _mm512_mul_ps(A[1], S[rr][1]);
                        d0 = _mm512_fmadd_ps(A[2], S[rr][2], d0);
                        d1 = _mm512_fmadd_ps(A[3], S[rr][3], d1);
                        const __m512 sa = _mm512_set1_ps(_mm512_reduce_add_ps(_mm512_add_ps(d0, d1)));
                        const __m512 vv = _mm512_set1_ps(v[o + i0 + rr]);
                        __m512 P[4];
                        for (int c = 0; c < 4; c++) {
                            __m512 st = _mm512_fmadd_ps(S[rr][c], W[c], _mm512_mul_ps(vv, K[c]));
                            st = _mm512_fmadd_ps(sa, B[c], st);
                            S[rr][c] = st;
                            P[c] = _mm512_mul_ps(st, R[c]);
                        }
                        dst_data[o + i0 + rr] = _mm512_reduce_add_ps(
                            _mm512_add_ps(_mm512_add_ps(P[0], P[1]), _mm512_add_ps(P[2], P[3])));
                    }
                }
                for (int rr = 0; rr < 4; rr++) for (int c = 0; c < 4; c++)
                    _mm512_storeu_ps(state + soff + rr * 64 + c * 16, S[rr][c]);
            }
            return;
        }
    }
#endif

    #if defined(GGML_SIMD)
        #if defined(__ARM_FEATURE_SVE) || defined(__riscv_v_intrinsic)
            // scalar Route to scalar implementation       //TODO: Write SVE code and RVV code
            for (int64_t t = 0; t < T; t++) {
                int64_t t_offset = t * t_stride;
                int64_t state_offset = head_size * C * (t / (T / n_seqs));
                float * state_cur = state + state_offset;
                float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[6]->data + state_offset;

                for (int64_t h = h_start; h < h_end; h++) {
                    int64_t h_offset = h * h_stride;
                    int64_t t_h_offset = t_offset + h_offset;
                    int64_t h_2d_offset = h * h_stride_2d;

                    for (int64_t i = 0; i < head_size; i++) {
                        int64_t t_h_i_offset = t_h_offset + i;
                        int64_t h_2d_i_offset = h_2d_offset + i * h_stride;

                        float v_val = v[t_h_i_offset];

                        float sa = 0, result = 0;
                        for (int64_t j = 0; j < head_size; j++) {
                            sa += a[t_h_offset + j] * state_prev[h_2d_i_offset + j];
                        }

                        for (int64_t j = 0; j < head_size; j++) {
                            int64_t t_h_j_offset = t_h_offset + j;
                            int64_t h_2d_i_j_offset = h_2d_i_offset + j;

                            float r_val = r[t_h_j_offset];
                            float w_val = w[t_h_j_offset];
                            float k_val = k[t_h_j_offset];
                            float b_val = b[t_h_j_offset];
                            float kv_val = v_val * k_val;
                            float prev_state_val = state_prev[h_2d_i_j_offset];
                            state_cur[h_2d_i_j_offset] = prev_state_val * w_val + kv_val + sa * b_val;
                            result += state_cur[h_2d_i_j_offset] * r_val;
                        }
                        dst_data[t_h_i_offset] = result;
                    }
                }
            }
        #else
            for (int64_t t = 0; t < T; t++) {
                int64_t t_offset = t * t_stride;
                int64_t state_offset = head_size * C * (t / (T / n_seqs));
                float * state_cur = state + state_offset;
                float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[6]->data + state_offset;

                for (int64_t h = h_start; h < h_end; h++) {
                    int64_t h_offset = h * h_stride;
                    int64_t t_h_offset = t_offset + h_offset;
                    int64_t h_2d_offset = h * h_stride_2d;

                    for (int64_t ii = 0; ii < head_size; ii++) {
                        int64_t t_h_i_offset = t_h_offset + ii;
                        int64_t h_2d_i_offset = h_2d_offset + ii * h_stride;

                        GGML_F32_VEC v_vec = GGML_F32_VEC_SET1(v[t_h_i_offset]);

                        float sa = 0;
                        {
                            GGML_F32_VEC sum[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };
                            GGML_F32_VEC ax[GGML_F32_ARR];
                            GGML_F32_VEC ay[GGML_F32_ARR];
                            for (int64_t j = 0; j < head_size; j += GGML_F32_STEP) {
                                for (int64_t kk = 0; kk < GGML_F32_ARR; kk++) {
                                    ax[kk] = GGML_F32_VEC_LOAD(&a[t_h_offset + j + kk * GGML_F32_EPR]);
                                    ay[kk] = GGML_F32_VEC_LOAD(&state_prev[h_2d_i_offset + j + kk * GGML_F32_EPR]);
                                    sum[kk] = GGML_F32_VEC_FMA(sum[kk], ax[kk], ay[kk]);
                                }
                            }
                            GGML_F32_VEC_REDUCE(sa, sum);
                        }

                        GGML_F32_VEC sa_vec = GGML_F32_VEC_SET1(sa);

                        int64_t j = 0;
                        GGML_F32_VEC result_vec[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };
                        for (; j < head_size; j += GGML_F32_STEP) {
                            for (int64_t kk = 0; kk < GGML_F32_ARR; kk++) {
                                int64_t t_h_j_offset = t_h_offset + j + kk * GGML_F32_EPR;
                                int64_t h_2d_i_j_offset = h_2d_i_offset + j + kk * GGML_F32_EPR;

                                GGML_F32_VEC r_vec = GGML_F32_VEC_LOAD(&r[t_h_j_offset]);
                                GGML_F32_VEC w_vec = GGML_F32_VEC_LOAD(&w[t_h_j_offset]);
                                GGML_F32_VEC k_vec = GGML_F32_VEC_LOAD(&k[t_h_j_offset]);
                                GGML_F32_VEC b_vec = GGML_F32_VEC_LOAD(&b[t_h_j_offset]);

                                k_vec = GGML_F32_VEC_MUL(v_vec, k_vec);

                                GGML_F32_VEC state_vec = GGML_F32_VEC_LOAD(&state_prev[h_2d_i_j_offset]);
                                // kv + s * decay + sa * b
                                state_vec = GGML_F32_VEC_FMA(k_vec, state_vec, w_vec);
                                state_vec = GGML_F32_VEC_FMA(state_vec, sa_vec, b_vec);
                                GGML_F32_VEC_STORE(&state_cur[h_2d_i_j_offset], state_vec);

                                result_vec[kk] = GGML_F32_VEC_FMA(result_vec[kk], state_vec, r_vec);
                            }
                        }
                        GGML_F32_VEC_REDUCE(dst_data[t_h_i_offset], result_vec);

                        // There shouldn't be left-overs though.
                        for (; j < head_size; j++) {
                            int64_t t_h_j_offset = t_h_offset + j;
                            int64_t h_2d_i_j_offset = h_2d_i_offset + j;

                            float r_val = r[t_h_j_offset];
                            float w_val = w[t_h_j_offset];
                            float k_val = k[t_h_j_offset];
                            float b_val = b[t_h_j_offset];
                            float kv_val = v[t_h_i_offset] * k_val;

                            float prev_state_val = state_prev[h_2d_i_j_offset];
                            state_cur[h_2d_i_j_offset] = prev_state_val * w_val + kv_val + sa * b_val;
                            dst_data[t_h_i_offset] += state_cur[h_2d_i_j_offset] * r_val;
                        }
                    }
                }
            }
        #endif
    #else
        for (int64_t t = 0; t < T; t++) {
            int64_t t_offset = t * t_stride;
            int64_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = state + state_offset;
            float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[6]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                int64_t h_offset = h * h_stride;
                int64_t t_h_offset = t_offset + h_offset;
                int64_t h_2d_offset = h * h_stride_2d;

                for (int64_t i = 0; i < head_size; i++) {
                    int64_t t_h_i_offset = t_h_offset + i;
                    int64_t h_2d_i_offset = h_2d_offset + i * h_stride;

                    float v_val = v[t_h_i_offset];

                    float sa = 0, result = 0;
                    for (int64_t j = 0; j < head_size; j++) {
                        sa += a[t_h_offset + j] * state_prev[h_2d_i_offset + j];
                    }

                    for (int64_t j = 0; j < head_size; j++) {
                        int64_t t_h_j_offset = t_h_offset + j;
                        int64_t h_2d_i_j_offset = h_2d_i_offset + j;

                        float r_val = r[t_h_j_offset];
                        float w_val = w[t_h_j_offset];
                        float k_val = k[t_h_j_offset];
                        float b_val = b[t_h_j_offset];
                        float kv_val = v_val * k_val;
                        float prev_state_val = state_prev[h_2d_i_j_offset];
                        state_cur[h_2d_i_j_offset] = prev_state_val * w_val + kv_val + sa * b_val;
                        result += state_cur[h_2d_i_j_offset] * r_val;
                    }
                    dst_data[t_h_i_offset] = result;
                }
            }
        }
    #endif
}


void ggml_compute_forward_rwkv_wkv7(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rwkv_wkv7_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_map_custom1

void ggml_compute_forward_map_custom1(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * a = dst->src[0];

    struct ggml_map_custom1_op_params p;
    memcpy(&p, dst->op_params, sizeof(p));

    p.fun(dst, a, params->ith, params->nth, p.userdata);
}

// ggml_compute_forward_map_custom2

void ggml_compute_forward_map_custom2(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * a = dst->src[0];
    const ggml_tensor * b = dst->src[1];

    struct ggml_map_custom2_op_params p;
    memcpy(&p, dst->op_params, sizeof(p));

    p.fun(dst, a, b, params->ith, params->nth, p.userdata);
}

// ggml_compute_forward_map_custom3

void ggml_compute_forward_map_custom3(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * a = dst->src[0];
    const ggml_tensor * b = dst->src[1];
    const ggml_tensor * c = dst->src[2];

    struct ggml_map_custom3_op_params p;
    memcpy(&p, dst->op_params, sizeof(p));

    p.fun(dst, a, b, c, params->ith, params->nth, p.userdata);
}

// ggml_compute_forward_custom

void ggml_compute_forward_custom(
    const struct ggml_compute_params * params,
          struct ggml_tensor * dst) {

    struct ggml_custom_op_params p;
    memcpy(&p, dst->op_params, sizeof(p));

    p.fun(dst, params->ith, params->nth, p.userdata);
}

// ggml_compute_forward_cross_entropy_loss

#if defined(__AVX512F__) && defined(__AVX512DQ__)
// OPT-179: AVX-512 row kernel for cross_entropy_loss: returns sum_i (x_i - max - lse) * y_i
// (same per-element float math as the scalar path; double accumulation like ggml_vec_*).
static double ggml_opt179_xent_row(int64_t n, const float * x, const float * y) {
    __m512 vm = _mm512_set1_ps(-INFINITY);
    int64_t i = 0;
    for (; i <= n - 16; i += 16) vm = _mm512_max_ps(vm, _mm512_loadu_ps(x + i));
    float mx = _mm512_reduce_max_ps(vm);
    for (; i < n; ++i) mx = MAX(mx, x[i]);
    const __m512 vmx = _mm512_set1_ps(mx);
    __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd();
    for (i = 0; i <= n - 16; i += 16) {
        const __m512 e = ggml_v_expf(_mm512_sub_ps(_mm512_loadu_ps(x + i), vmx));
        a0 = _mm512_add_pd(a0, _mm512_cvtps_pd(_mm512_castps512_ps256(e)));
        a1 = _mm512_add_pd(a1, _mm512_cvtps_pd(_mm512_extractf32x8_ps(e, 1)));
    }
    double sum = _mm512_reduce_add_pd(_mm512_add_pd(a0, a1));
    for (; i < n; ++i) sum += (double) expf(x[i] - mx);
    const float lse = logf((float) sum); // match ggml_vec_log_soft_max_f32 + add1 (float) rounding
    const __m512 vl = _mm512_set1_ps(lse);
    a0 = _mm512_setzero_pd(); a1 = _mm512_setzero_pd();
    for (i = 0; i <= n - 16; i += 16) {
        const __m512 v = _mm512_mul_ps(_mm512_sub_ps(_mm512_sub_ps(_mm512_loadu_ps(x + i), vmx), vl), _mm512_loadu_ps(y + i));
        a0 = _mm512_add_pd(a0, _mm512_cvtps_pd(_mm512_castps512_ps256(v)));
        a1 = _mm512_add_pd(a1, _mm512_cvtps_pd(_mm512_extractf32x8_ps(v, 1)));
    }
    double r = _mm512_reduce_add_pd(_mm512_add_pd(a0, a1));
    for (; i < n; ++i) r += (double) (((x[i] - mx) - lse) * y[i]);
    return r;
}
#endif

static void ggml_compute_forward_cross_entropy_loss_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->nb[0] == ggml_type_size(src0->type));
    GGML_ASSERT(src1->nb[0] == ggml_type_size(src1->type));
    GGML_ASSERT(ggml_are_same_shape(src0, src1));
    GGML_ASSERT(ggml_is_scalar(dst));
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    // TODO: handle transposed/permuted matrices
    const int64_t nc = src0->ne[0];
    const int64_t nr = ggml_nrows(src0);

    const int ith = params->ith;
    const int nth = params->nth;

    float * sums =  (float *) params->wdata;
    float * st   = ((float *) params->wdata) + nth + ith*nc;
    float sum_thread = 0.0f;

    GGML_ASSERT(params->wsize >= sizeof(float) * (nth + nth * nc));

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

#if defined(__AVX512F__) && defined(__AVX512DQ__)
    static std::atomic<int> opt179_cached{-1};
    const bool opt179 = !params->use_ref && ggml_opt_enabled(opt179_cached, "GGML_CPU_XENT_WIN_AVX512");
#else
    const bool opt179 = false;
#endif

    for (int64_t i1 = ir0; i1 < ir1; ++i1) {
        const float * s0 = (const float *)((const char *) src0->data + i1*src0->nb[1]);
        const float * s1 = (const float *)((const char *) src1->data + i1*src1->nb[1]);

#if defined(__AVX512F__) && defined(__AVX512DQ__)
        if (opt179) {
            const double r = ggml_opt179_xent_row(nc, s0, s1);
            if (std::isfinite(r)) {
                sum_thread += (float) r;
                continue;
            }
            // non-finite (NaN / all -Inf / Inf inputs): fall through to scalar path for identical behavior + asserts
        }
#endif
        GGML_UNUSED(opt179);

#ifndef NDEBUG
        for (int64_t i = 0; i < nc; ++i) {
            //printf("p[%d] = %f\n", i, p[i]);
            assert(!isnan(s0[i]));
            assert(!isnan(s1[i]));
        }
#endif // NDEBUG

        float max = -INFINITY;
        ggml_vec_max_f32(nc, &max, s0);
        const ggml_float sum_softmax = ggml_vec_log_soft_max_f32(nc, st, s0, max);
        assert(sum_softmax >= 0.0);

        ggml_vec_add1_f32(nc, st, st, -sum_softmax);
        ggml_vec_mul_f32(nc, st, st, s1);

        float sum_st = 0.0f;
        ggml_vec_sum_f32(nc, &sum_st, st);
        sum_thread += sum_st;

#ifndef NDEBUG
        for (int64_t i = 0; i < nc; ++i) {
            assert(!isnan(st[i]));
            assert(!isinf(st[i]));
        }
#endif // NDEBUG
    }
    sums[ith] = sum_thread;
    ggml_barrier(params->threadpool);

    if (ith == 0) {
        float * dp = (float *) dst->data;
        ggml_vec_sum_f32(nth, dp, sums);
        dp[0] *= -1.0f / (float) nr;
    }
}

void ggml_compute_forward_cross_entropy_loss(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_cross_entropy_loss_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_cross_entropy_loss_back

static void ggml_compute_forward_cross_entropy_loss_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * grad  = dst->src[0]; // gradient of forward pass output
    const ggml_tensor * src0f = dst->src[1]; // src0 of forward pass
    const ggml_tensor * src1f = dst->src[2]; // src1 of forward pass

    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_is_contiguous(src0f));
    GGML_ASSERT(ggml_is_contiguous(src1f));
    GGML_ASSERT(ggml_is_contiguous(grad));
    GGML_ASSERT(ggml_are_same_shape(src0f, src1f) && ggml_are_same_shape(src0f, dst));

    const int64_t ith = params->ith;
    const int64_t nth = params->nth;

    // TODO: handle transposed/permuted matrices
    const int64_t nc = src0f->ne[0];
    const int64_t nr = ggml_nrows(src0f);

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    const float d_by_nr = ((const float *) grad->data)[0] / (float) nr;

    for (int64_t i1 = ir0; i1 < ir1; i1++) {
        float       * ds0 = (float       *)((char       *) dst->data   + i1*dst->nb[1]);
        const float * s0  = (const float *)((const char *) src0f->data + i1*src0f->nb[1]);
        const float * s1  = (const float *)((const char *) src1f->data + i1*src1f->nb[1]);

#ifndef NDEBUG
        for (int64_t i = 0; i < nc; ++i) {
            //printf("p[%d] = %f\n", i, p[i]);
            assert(!isnan(s0[i]));
            assert(!isnan(s1[i]));
        }
#endif // NDEBUG

        // soft_max
        float max = -INFINITY;
        ggml_vec_max_f32(nc, &max, s0);
        const ggml_float sum = ggml_vec_soft_max_f32(nc, ds0, s0, max);
        assert(sum > 0.0);
        ggml_vec_scale_f32(nc, ds0, 1.0/sum);

        // grad(src0f) = (softmax(src0f) - src1f) * grad(cross_entropy_loss(src0f, src1f)) / nr
        ggml_vec_sub_f32(nc, ds0, ds0, s1);
        ggml_vec_scale_f32(nc, ds0, d_by_nr);

#ifndef NDEBUG
        for (int64_t i = 0; i < nc; ++i) {
            assert(!isnan(ds0[i]));
            assert(!isinf(ds0[i]));
        }
#endif // NDEBUG
    }
}

void ggml_compute_forward_cross_entropy_loss_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_cross_entropy_loss_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// OPT-186: env-gated GGML_CPU_OPT_BACK_AVX512=1 (default OFF) AVX-512 opt_step_adamw F32.
// Exact float parity vs scalar under -ffp-contract=off (same mul/add order, IEEE sqrt/div);
// if the compiler contracts the scalar path into FMA, results differ by <= 1.4e-6 rel. Masked tail.
// Falls back to scalar if any of the w/g/m/v row buffers overlap (aliasing).
// cross_entropy_loss_back / soft_max_ext_back already use SIMD ggml_vec_* helpers (not changed).
#if defined(__AVX512F__)
static bool ggml_cpu_opt_back_avx512_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_OPT_BACK_AVX512");
        v = (e && atoi(e) != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

static inline bool ggml_opt186_disjoint(const void * a, const void * b, size_t nbytes) {
    const uintptr_t pa = (uintptr_t) a, pb = (uintptr_t) b;
    return pa + nbytes <= pb || pb + nbytes <= pa;
}

static inline bool ggml_opt186_rows_disjoint(const float * w, const float * g, const float * m, const float * v, int64_t n) {
    const size_t nb = (size_t) n * sizeof(float);
    return ggml_opt186_disjoint(w, g, nb) && ggml_opt186_disjoint(w, m, nb) && ggml_opt186_disjoint(w, v, nb) &&
           ggml_opt186_disjoint(g, m, nb) && ggml_opt186_disjoint(g, v, nb) && ggml_opt186_disjoint(m, v, nb);
}

static void ggml_opt186_adamw_row_avx512(int64_t n, float * w, const float * g, float * m, float * v,
        float alpha, float beta1, float beta2, float eps, float beta1h, float beta2h, float keep) {
    const __m512 B1 = _mm512_set1_ps(beta1), B2 = _mm512_set1_ps(beta2);
    const __m512 OB1 = _mm512_set1_ps(1.0f - beta1), OB2 = _mm512_set1_ps(1.0f - beta2);
    const __m512 B1H = _mm512_set1_ps(beta1h), B2H = _mm512_set1_ps(beta2h);
    const __m512 E = _mm512_set1_ps(eps), A = _mm512_set1_ps(alpha), K = _mm512_set1_ps(keep);
    int64_t i = 0;
    auto body = [&](__mmask16 k) {
        const __m512 gg = _mm512_maskz_loadu_ps(k, g + i);
        __m512 mm = _mm512_maskz_loadu_ps(k, m + i);
        __m512 vv = _mm512_maskz_loadu_ps(k, v + i);
        __m512 ww = _mm512_maskz_loadu_ps(k, w + i);
        mm = _mm512_add_ps(_mm512_mul_ps(mm, B1), _mm512_mul_ps(gg, OB1));
        vv = _mm512_add_ps(_mm512_mul_ps(vv, B2), _mm512_mul_ps(_mm512_mul_ps(gg, gg), OB2));
        const __m512 mh = _mm512_mul_ps(mm, B1H);
        const __m512 vh = _mm512_add_ps(_mm512_sqrt_ps(_mm512_mul_ps(vv, B2H)), E);
        ww = _mm512_sub_ps(_mm512_mul_ps(ww, K), _mm512_div_ps(_mm512_mul_ps(A, mh), vh));
        _mm512_mask_storeu_ps(m + i, k, mm);
        _mm512_mask_storeu_ps(v + i, k, vv);
        _mm512_mask_storeu_ps(w + i, k, ww);
    };
    for (; i <= n - 16; i += 16) {
        body((__mmask16) 0xFFFF);
    }
    if (i < n) {
        body((__mmask16) ((1u << (n - i)) - 1u));
    }
}
#endif

static void ggml_compute_forward_opt_step_adamw_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0         = dst->src[0];
    const ggml_tensor * src0_grad    = dst->src[1];
    const ggml_tensor * src0_grad_m  = dst->src[2];
    const ggml_tensor * src0_grad_v  = dst->src[3];
    const ggml_tensor * adamw_params = dst->src[4];

    GGML_ASSERT(ggml_are_same_shape(src0, src0_grad));
    GGML_ASSERT(ggml_are_same_shape(src0, src0_grad_m));
    GGML_ASSERT(ggml_are_same_shape(src0, src0_grad_v));
    GGML_ASSERT(ggml_nelements(adamw_params) == 7);

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS
    GGML_ASSERT(nb00 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    const float * adamw_params_ptr = ggml_get_data_f32(adamw_params);

    const float alpha  = adamw_params_ptr[0];
    const float beta1  = adamw_params_ptr[1];
    const float beta2  = adamw_params_ptr[2];
    const float eps    = adamw_params_ptr[3];
    const float wd     = adamw_params_ptr[4];
    const float beta1h = adamw_params_ptr[5];
    const float beta2h = adamw_params_ptr[6];
    const float keep   = 1.f - alpha * wd;
    for (int ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*ne01);
        const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
        const int64_t i01 = (ir - i03*ne02*ne01 - i02*ne01);

        const size_t offset = i03*nb03 + i02*nb02 + i01*nb01;

        float       * w = (float       *) ((char       *) src0->data        + offset); // weight
        const float * g = (const float *) ((const char *) src0_grad->data   + offset); // grad
        float       * m = (float       *) ((char       *) src0_grad_m->data + offset);
        float       * v = (float       *) ((char       *) src0_grad_v->data + offset);

#if defined(__AVX512F__)
        if (!params->use_ref && ggml_cpu_opt_back_avx512_enabled() &&
                ggml_opt186_rows_disjoint(w, g, m, v, ne00)) {
            ggml_opt186_adamw_row_avx512(ne00, w, g, m, v, alpha, beta1, beta2, eps, beta1h, beta2h, keep);
            continue;
        }
#endif
        for (int i00 = 0; i00 < ne00; ++i00) {
            m[i00] = m[i00]*beta1 +        g[i00]*(1.0f - beta1);
            v[i00] = v[i00]*beta2 + g[i00]*g[i00]*(1.0f - beta2);

            const float mh =       m[i00]*beta1h;
            const float vh = sqrtf(v[i00]*beta2h) + eps;

            // The weight decay is applied independently of the Adam momenta m and v.
            // This is NOT equivalent to l2 regularization that adds w[i00]*w[i00] to the loss.
            // See: https://arxiv.org/pdf/1711.05101v3.pdf
            w[i00] = w[i00] * keep - alpha * mh / vh;
        }
    }
}

void ggml_compute_forward_opt_step_adamw(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_opt_step_adamw_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_compute_forward_opt_step_sgd_f32(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0       = dst->src[0];
    const ggml_tensor * src0_grad  = dst->src[1];
    const ggml_tensor * sgd_params = dst->src[2];

    GGML_ASSERT(ggml_are_same_shape(src0, src0_grad));
    GGML_ASSERT(ggml_nelements(sgd_params) == 2);

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS
    GGML_ASSERT(nb00 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1) / nth;

    // row range for this thread
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    // using adamw param subset we care about - alpha, wd - could have a separate struct
    const float * sgd_params_ptr   = ggml_get_data_f32(sgd_params);
    const float   alpha            = sgd_params_ptr[0];
    const float   keep             = 1.f - alpha * sgd_params_ptr[1];

    for (int ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir / (ne02 * ne01);
        const int64_t i02 = (ir - i03 * ne02 * ne01) / ne01;
        const int64_t i01 = (ir - i03 * ne02 * ne01 - i02 * ne01);

        const size_t offset = i03 * nb03 + i02 * nb02 + i01 * nb01;

        float *       w = (float *) ((char *) src0->data + offset);                   // weight
        const float * g = (const float *) ((const char *) src0_grad->data + offset);  // grad

        for (int i00 = 0; i00 < ne00; ++i00) {
            w[i00] = w[i00] * keep - alpha * g[i00];
        }
    }
}

void ggml_compute_forward_opt_step_sgd(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_opt_step_sgd_f32(params, dst);
            }
            break;
        default:
            {
                GGML_ABORT("fatal error - sgd is F32 only");
            }
    }
}

static void ggml_compute_forward_fwht_f32(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t n = ne10;
    GGML_ASSERT((n & (n - 1)) == 0); // must be power of 2

    const int64_t nr = ne11 * ne12 * ne13;
    const int64_t rows_per_thread = (nr + nth - 1) / nth;
    const int64_t start_row = ith * rows_per_thread;
    const int64_t end_row = MIN(start_row + rows_per_thread, nr);

    const float scale = 1.0f / sqrtf((float)n);

#if defined(GGML_SIMD)
    const GGML_F32_VEC v_minus_one = GGML_F32_VEC_SET1(-1.0f);
#endif

    for (int64_t r = start_row; r < end_row; r++) {
        const int64_t i13 = r / (ne11 * ne12);
        const int64_t i12 = (r - i13 * ne11 * ne12) / ne11;
        const int64_t i11 = r - i13 * ne11 * ne12 - i12 * ne11;

        const float * src_row = (const float *) ((const char *) src1->data + i11 * nb11 + i12 * nb12 + i13 * nb13);
        float * dst_row = (float *) ((char *) dst->data + i11 * nb1 + i12 * nb2 + i13 * nb3);

        for (int64_t j = 0; j < n; j++) {
            dst_row[j] = src_row[j] * scale;
        }

        // Scalar passes
#if defined(GGML_SIMD)
#if defined(__ARM_FEATURE_SVE)
        const int step = svcntw();
#else
        const int step = GGML_F32_EPR;
#endif
#else
        const int step = n;
#endif
#if defined(__AVX512F__) && defined(GGML_SIMD)
        static const bool fwht_avx512 = [] { const char * s = getenv("GGML_CPU_FWHT_AVX512"); return s && strcmp(s, "1") == 0; }();
        if (fwht_avx512 && step == 16 && n >= 16) {
            const __m512i lane = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
            for (int64_t i = 0; i < n; i += 16) {
                __m512 x = _mm512_loadu_ps(dst_row + i);
                for (int bit = 1; bit <= 8; bit <<= 1) {
                    const __m512i mask = _mm512_set1_epi32(bit);
                    const __m512 u = _mm512_permutexvar_ps(_mm512_andnot_si512(mask, lane), x);
                    const __m512 v = _mm512_permutexvar_ps(_mm512_or_si512(lane, mask), x);
                    const __mmask16 upper = _mm512_test_epi32_mask(lane, mask);
                    x = _mm512_mask_sub_ps(_mm512_add_ps(u, v), upper, u, v);
                }
                _mm512_storeu_ps(dst_row + i, x);
            }
        } else
#endif
        for (int64_t len = 1; len < step && len < n; len <<= 1) {
            for (int64_t i = 0; i < n; i += 2 * len) {
                for (int64_t j = 0; j < len; j++) {
                    float u = dst_row[i + j];
                    float v = dst_row[i + len + j];
                    dst_row[i + j] = u + v;
                    dst_row[i + len + j] = u - v;
                }
            }
        }

        // SIMD passes using GGML_F32_VEC_* macros for multi-architecture support
#if defined(GGML_SIMD)
        for (int64_t len = step; len < n; len <<= 1) {
            for (int64_t i = 0; i < n; i += 2 * len) {
                for (int64_t j = 0; j < len; j += step) {
                    GGML_F32_VEC u = GGML_F32_VEC_LOAD(dst_row + i + j);
                    GGML_F32_VEC v = GGML_F32_VEC_LOAD(dst_row + i + len + j);

                    GGML_F32_VEC_STORE(dst_row + i + j,       GGML_F32_VEC_ADD(u, v));
                    GGML_F32_VEC_STORE(dst_row + i + len + j, GGML_F32_VEC_FMA(u, v, v_minus_one));
                }
            }
        }
#endif
    }
}

void ggml_compute_forward_fwht(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src1 = dst->src[1];

    switch (src1->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_fwht_f32(params, dst);
            }
            break;
        default:
            {
                GGML_ABORT("fatal error - fwht is F32 only");
            }
    }
}

// ggml_compute_forward_lightning_indexer

#if defined(__AVX512F__)
static inline void ggml_vec_dot_f32_f16_4_avx512(
        int n, float * s, const float * const q[4], const ggml_fp16_t * k) {
    const int np = n & ~63;
    __m512 sum[4][4];

    for (int h = 0; h < 4; ++h) {
        for (int j = 0; j < 4; ++j) {
            sum[h][j] = _mm512_setzero_ps();
        }
    }

    for (int i = 0; i < np; i += 64) {
        for (int j = 0; j < 4; ++j) {
            const int offset = i + 16*j;
            const __m512 vk = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (k + offset)));
            for (int h = 0; h < 4; ++h) {
                sum[h][j] = _mm512_fmadd_ps(_mm512_loadu_ps(q[h] + offset), vk, sum[h][j]);
            }
        }
    }

    for (int h = 0; h < 4; ++h) {
        sum[h][0] = _mm512_add_ps(sum[h][0], sum[h][2]);
        sum[h][1] = _mm512_add_ps(sum[h][1], sum[h][3]);
        sum[h][0] = _mm512_add_ps(sum[h][0], sum[h][1]);
        s[h] = (float) _mm512_reduce_add_ps(sum[h][0]);
        for (int i = np; i < n; ++i) {
            s[h] += q[h][i]*GGML_CPU_FP16_TO_FP32(k[i]);
        }
    }
}
#endif

void ggml_compute_forward_lightning_indexer(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(   q->type == GGML_TYPE_F32);
    GGML_ASSERT(   w->type == GGML_TYPE_F32);
    GGML_ASSERT(   m->type == GGML_TYPE_F16);

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    GGML_ASSERT( nb0 == ggml_type_size(dst->type));
    GGML_ASSERT(nbq0 == ggml_type_size(  q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(  k->type));
    GGML_ASSERT(nbw0 == ggml_type_size(  w->type));
    GGML_ASSERT(nbm0 == ggml_type_size(  m->type));

    const int n_embd    = q->ne[0];
    const int n_head    = q->ne[1];
    const int n_tokens  = q->ne[2];
    const int n_stream  = q->ne[3];
    const int n_kv      = k->ne[2];

    ggml_to_float_t const k_to_float = ggml_get_type_traits(k->type)->to_float;
    GGML_ASSERT((k->type == GGML_TYPE_F32 || k_to_float) && "lightning indexer: unsupported K-type");

    const int nr  = n_kv;
    const int ith = params->ith;
    const int nth = params->nth;

    // (temporary) buffer for K converted to float
    float * k_row_f32 = (float *) params->wdata + ith*(1*n_embd + CACHE_LINE_SIZE_F32);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int s = 0; s < n_stream; ++s) {
#if defined(__AVX512F__) && defined(__F16C__)
        // Wave 22B (GGML_CPU_LID_VNNI, default ON, =0 disables):
        // DS41 lightning_indexer Q8_0 K fast path using AVX-512 VNNI dpbusd:
        // Quantizes Q once per TBLK (amortized over all K rows in [ir0, ir1)), keeps K in 2 ZMMs
        // with zero K->F32 dequant and 4x fewer dot instructions per head.
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
        static int lid_vnni_cached = -1;
        if (lid_vnni_cached < 0) {
            const char * env = getenv("GGML_CPU_LID_VNNI");
            lid_vnni_cached = (!env || atoi(env) != 0) ? 1 : 0;
        }
        if (lid_vnni_cached && !params->use_ref && n_embd == 128 && k->type == GGML_TYPE_Q8_0 &&
            n_head <= 64 && (ir1 - ir0) >= 16) {
            // Wave 26C: min rows/thread lowered 64 -> 16: at d8192 compressed K has ~2048 rows, i.e. 21-42 rows/thread
            // at 96T/48T, which previously always missed this path. Q quantization is amortized per TBLK, so 16 rows suffice.
            constexpr int TBLK = 8;
            const auto from_float_q8 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
            const __m256i ones256 = _mm256_set1_epi8(1);
            const __m256i zero256 = _mm256_setzero_si256();
            const __m512i v80     = _mm512_set1_epi8((char) 0x80);
            alignas(64) int8_t  qq_qs[TBLK][64][128];
            alignas(64) __m512  qq_d[TBLK][64][2];
            alignas(64) __m512i qq_seed[TBLK][64][2];
            for (int t0 = 0; t0 < n_tokens; t0 += TBLK) {
                const int tn = MIN(TBLK, n_tokens - t0);
                const float       * w_rows[TBLK];
                const ggml_fp16_t * m_rows[TBLK];
                float             * d_rows[TBLK];
                for (int ti = 0; ti < tn; ++ti) {
                    const int t = t0 + ti;
                    w_rows[ti] = (const float *)       ((const char *)   w->data + t*nbw1 +        s*nbw3);
                    m_rows[ti] = (const ggml_fp16_t *) ((const char *)   m->data + t*nbm1 + (s%nem3)*nbm3);
                    d_rows[ti] = (float *)             ((char *)       dst->data + t*nb1  +        s*nb3 );
                    const char * qb_t = (const char *) q->data + t*nbq2 + s*nbq3;
                    alignas(64) fa_sp_q8blk qtmp[4];
                    for (int h = 0; h < n_head; ++h) {
                        from_float_q8((const float *) (qb_t + h * nbq1), qtmp, 128);
                        float   hd[4];
                        int32_t hs[4];
                        for (int b = 0; b < 4; ++b) {
                            const __m256i qv = _mm256_loadu_si256((const __m256i *) qtmp[b].qs);
                            _mm256_store_si256((__m256i *) (qq_qs[ti][h] + b * 32), qv);
                            hd[b] = GGML_CPU_FP16_TO_FP32(qtmp[b].d);
                            const __m256i s8 = _mm256_dpbusd_epi32(zero256, ones256, qv);
                            const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s8), _mm256_extracti128_si256(s8, 1));
                            const __m128i s2 = _mm_add_epi32(s4, _mm_unpackhi_epi64(s4, s4));
                            hs[b] = -16 * (_mm_cvtsi128_si32(s2) + _mm_extract_epi32(s2, 1));
                        }
                        for (int bp = 0; bp < 2; ++bp) {
                            qq_d[ti][h][bp] = _mm512_mask_blend_ps(
                                0xFF00, _mm512_set1_ps(hd[2*bp]), _mm512_set1_ps(hd[2*bp + 1]));
                            qq_seed[ti][h][bp] = _mm512_inserti32x8(
                                _mm512_castsi256_si512(_mm256_set1_epi32(hs[2*bp])),
                                _mm256_set1_epi32(hs[2*bp + 1]), 1);
                        }
                    }
                }
                const char * tiled_env = getenv("GGML_CPU_LIGHTNING_INDEXER_TILED");
                const bool tiled = tiled_env && strcmp(tiled_env, "1") == 0;
                int ik = ir0;
                if (tiled) {
                    for (; ik + 4 <= ir1; ik += 4) {
                        uint8_t active[4] = {};
                        float mv[4][TBLK];
                        __m512i uk0[4], uk1[4];
                        __m512 vdk0[4], vdk1[4];
                        for (int r = 0; r < 4; ++r) {
                            for (int ti = 0; ti < tn; ++ti) {
                                uint16_t mh;
                                memcpy(&mh, m_rows[ti] + ik + r, sizeof(mh));
                                if (mh == 0xFC00u) {
                                    d_rows[ti][ik + r] = -INFINITY;
                                } else {
                                    mv[r][ti] = mh == 0 ? 0.0f : GGML_CPU_FP16_TO_FP32(m_rows[ti][ik + r]);
                                    active[r] |= (uint8_t) (1u << ti);
                                }
                            }
                            if (!active[r]) continue;
                            const fa_sp_q8blk * kb = (const fa_sp_q8blk *) ((const char *) k->data + (ik + r)*nbk2 + s*nbk3);
                            uk0[r] = _mm512_xor_si512(_mm512_inserti32x8(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) kb[0].qs)), _mm256_loadu_si256((const __m256i *) kb[1].qs), 1), v80);
                            uk1[r] = _mm512_xor_si512(_mm512_inserti32x8(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) kb[2].qs)), _mm256_loadu_si256((const __m256i *) kb[3].qs), 1), v80);
                            vdk0[r] = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(kb[0].d)), _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(kb[1].d)));
                            vdk1[r] = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(kb[2].d)), _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(kb[3].d)));
                        }
                        for (int ti = 0; ti < tn; ++ti) {
                            float score[4] = {};
                            int h = 0;
                            for (; h + 4 <= n_head; h += 4) {
                                __m512 a[4][4];
                                for (int j = 0; j < 4; ++j) {
                                    const int hh = h + j;
                                    const __m512i q0 = _mm512_load_si512((const __m512i *) (qq_qs[ti][hh] + 0));
                                    const __m512i q1 = _mm512_load_si512((const __m512i *) (qq_qs[ti][hh] + 64));
                                    for (int r = 0; r < 4; ++r) {
                                        if (!(active[r] & (1u << ti))) continue;
                                        const __m512i d0 = _mm512_dpbusd_epi32(qq_seed[ti][hh][0], uk0[r], q0);
                                        const __m512i d1 = _mm512_dpbusd_epi32(qq_seed[ti][hh][1], uk1[r], q1);
                                        const __m512 acc = _mm512_mul_ps(_mm512_cvtepi32_ps(d0), _mm512_mul_ps(vdk0[r], qq_d[ti][hh][0]));
                                        a[r][j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d1), _mm512_mul_ps(vdk1[r], qq_d[ti][hh][1]), acc);
                                    }
                                }
                                for (int r = 0; r < 4; ++r) {
                                    if (!(active[r] & (1u << ti))) continue;
                                    const __m256 r0 = _mm256_add_ps(_mm512_castps512_ps256(a[r][0]), _mm512_extractf32x8_ps(a[r][0], 1));
                                    const __m256 r1 = _mm256_add_ps(_mm512_castps512_ps256(a[r][1]), _mm512_extractf32x8_ps(a[r][1], 1));
                                    const __m256 r2 = _mm256_add_ps(_mm512_castps512_ps256(a[r][2]), _mm512_extractf32x8_ps(a[r][2], 1));
                                    const __m256 r3 = _mm256_add_ps(_mm512_castps512_ps256(a[r][3]), _mm512_extractf32x8_ps(a[r][3], 1));
                                    const __m256 q0123 = _mm256_hadd_ps(_mm256_hadd_ps(r0, r1), _mm256_hadd_ps(r2, r3));
                                    float qk[4];
                                    _mm_storeu_ps(qk, _mm_add_ps(_mm256_castps256_ps128(q0123), _mm256_extractf128_ps(q0123, 1)));
                                    for (int j = 0; j < 4; ++j) score[r] += MAX(qk[j], 0.0f) * w_rows[ti][h + j];
                                }
                            }
                            for (; h < n_head; ++h) {
                                const __m512i q0 = _mm512_load_si512((const __m512i *) (qq_qs[ti][h] + 0));
                                const __m512i q1 = _mm512_load_si512((const __m512i *) (qq_qs[ti][h] + 64));
                                for (int r = 0; r < 4; ++r) {
                                    if (!(active[r] & (1u << ti))) continue;
                                    const __m512i d0 = _mm512_dpbusd_epi32(qq_seed[ti][h][0], uk0[r], q0);
                                    const __m512i d1 = _mm512_dpbusd_epi32(qq_seed[ti][h][1], uk1[r], q1);
                                    __m512 acc = _mm512_mul_ps(_mm512_cvtepi32_ps(d0), _mm512_mul_ps(vdk0[r], qq_d[ti][h][0]));
                                    acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d1), _mm512_mul_ps(vdk1[r], qq_d[ti][h][1]), acc);
                                    score[r] += MAX(_mm512_reduce_add_ps(acc), 0.0f) * w_rows[ti][h];
                                }
                            }
                            for (int r = 0; r < 4; ++r) {
                                if (active[r] & (1u << ti)) d_rows[ti][ik + r] = score[r] + mv[r][ti];
                            }
                        }
                    }
                }
                for (; ik < ir1; ++ik) {
                    uint8_t active = 0;
                    float mv[TBLK];
                    for (int ti = 0; ti < tn; ++ti) {
                        uint16_t mh;
                        memcpy(&mh, m_rows[ti] + ik, sizeof(mh));
                        if (mh == 0xFC00u) {
                            d_rows[ti][ik] = -INFINITY;
                        } else {
                            mv[ti] = (mh == 0x0000u) ? 0.0f : GGML_CPU_FP16_TO_FP32(m_rows[ti][ik]);
                            active |= (uint8_t) (1u << ti);
                        }
                    }
                    if (!active) {
                        continue;
                    }
                    const char * k_row = (const char *) k->data + ik*nbk2 + s*nbk3;
                    if (ik + 4 < ir1) {
                        __builtin_prefetch(k_row + 4*nbk2, 0, 1);
                    }
                    const fa_sp_q8blk * kb = (const fa_sp_q8blk *) k_row;
                    const __m512i uk0 = _mm512_xor_si512(
                        _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) kb[0].qs)),
                                           _mm256_loadu_si256((const __m256i *) kb[1].qs), 1), v80);
                    const __m512i uk1 = _mm512_xor_si512(
                        _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) kb[2].qs)),
                                           _mm256_loadu_si256((const __m256i *) kb[3].qs), 1), v80);
                    const __m512 vdk0 = _mm512_mask_blend_ps(
                        0xFF00, _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(kb[0].d)), _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(kb[1].d)));
                    const __m512 vdk1 = _mm512_mask_blend_ps(
                        0xFF00, _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(kb[2].d)), _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(kb[3].d)));

                    for (int ti = 0; ti < tn; ++ti) {
                        if (!(active & (1u << ti))) {
                            continue;
                        }
                        const float * w_row = w_rows[ti];
                        float score = 0.0f;
                        int h = 0;
                        for (; h + 4 <= n_head; h += 4) {
                            __m512 a[4];
                            for (int j = 0; j < 4; ++j) {
                                const int hh = h + j;
                                const __m512i d0 = _mm512_dpbusd_epi32(qq_seed[ti][hh][0], uk0, _mm512_load_si512((const __m512i *) (qq_qs[ti][hh] +  0)));
                                const __m512i d1 = _mm512_dpbusd_epi32(qq_seed[ti][hh][1], uk1, _mm512_load_si512((const __m512i *) (qq_qs[ti][hh] + 64)));
                                __m512 acc = _mm512_mul_ps(_mm512_cvtepi32_ps(d0), _mm512_mul_ps(vdk0, qq_d[ti][hh][0]));
                                a[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d1), _mm512_mul_ps(vdk1, qq_d[ti][hh][1]), acc);
                            }
                            const __m256 r0 = _mm256_add_ps(_mm512_castps512_ps256(a[0]), _mm512_extractf32x8_ps(a[0], 1));
                            const __m256 r1 = _mm256_add_ps(_mm512_castps512_ps256(a[1]), _mm512_extractf32x8_ps(a[1], 1));
                            const __m256 r2 = _mm256_add_ps(_mm512_castps512_ps256(a[2]), _mm512_extractf32x8_ps(a[2], 1));
                            const __m256 r3 = _mm256_add_ps(_mm512_castps512_ps256(a[3]), _mm512_extractf32x8_ps(a[3], 1));
                            const __m256 q0123 = _mm256_hadd_ps(_mm256_hadd_ps(r0, r1), _mm256_hadd_ps(r2, r3));
                            float qk[4];
                            _mm_storeu_ps(qk, _mm_add_ps(_mm256_castps256_ps128(q0123), _mm256_extractf128_ps(q0123, 1)));
                            for (int j = 0; j < 4; ++j) {
                                score += MAX(qk[j], 0.0f) * w_row[h + j];
                            }
                        }
                        for (; h < n_head; ++h) {
                            const __m512i d0 = _mm512_dpbusd_epi32(qq_seed[ti][h][0], uk0, _mm512_load_si512((const __m512i *) (qq_qs[ti][h] +  0)));
                            const __m512i d1 = _mm512_dpbusd_epi32(qq_seed[ti][h][1], uk1, _mm512_load_si512((const __m512i *) (qq_qs[ti][h] + 64)));
                            __m512 acc = _mm512_mul_ps(_mm512_cvtepi32_ps(d0), _mm512_mul_ps(vdk0, qq_d[ti][h][0]));
                            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d1), _mm512_mul_ps(vdk1, qq_d[ti][h][1]), acc);
                            score += MAX(_mm512_reduce_add_ps(acc), 0.0f) * w_row[h];
                        }
                        d_rows[ti][ik] = score + mv[ti];
                    }
                }
            }
            continue;
        }
#endif
        const char * f16_tiled_env = getenv("GGML_CPU_LIGHTNING_INDEXER_F16_TILED");
        if (f16_tiled_env && strcmp(f16_tiled_env, "1") == 0 && !params->use_ref &&
            n_embd == 128 && k->type == GGML_TYPE_F16) {
            for (int t = 0; t < n_tokens; ++t) {
                const float * w_row = (const float *) ((const char *) w->data + t*nbw1 + s*nbw3);
                const ggml_fp16_t * m_row = (const ggml_fp16_t *) ((const char *) m->data + t*nbm1 + (s%nem3)*nbm3);
                float * d_row = (float *) ((char *) dst->data + t*nb1 + s*nb3);
                const char * q_base = (const char *) q->data + t*nbq2 + s*nbq3;
                for (int ik = ir0; ik < ir1; ik += 4) {
                    const int count = MIN(4, ir1 - ik);
                    const ggml_fp16_t * kp[4] = {};
                    float mv[4] = {}, score[4] = {};
                    bool active[4] = {};
                    for (int r = 0; r < count; ++r) {
                        uint16_t mh;
                        memcpy(&mh, m_row + ik + r, sizeof(mh));
                        if (mh == 0xFC00u) {
                            d_row[ik + r] = -INFINITY;
                        } else {
                            active[r] = true;
                            mv[r] = mh == 0 ? 0.0f : GGML_CPU_FP16_TO_FP32(m_row[ik + r]);
                            kp[r] = (const ggml_fp16_t *) ((const char *) k->data + (ik + r)*nbk2 + s*nbk3);
                        }
                    }
                    int h = 0;
                    for (; h + 4 <= n_head; h += 4) {
                        __m512 sum[4][4];
                        for (int r = 0; r < 4; ++r) for (int j = 0; j < 4; ++j) sum[r][j] = _mm512_setzero_ps();
                        for (int c = 0; c < 8; ++c) {
                            __m512 qv[4];
                            for (int j = 0; j < 4; ++j) qv[j] = _mm512_loadu_ps((const float *) (q_base + (h + j)*nbq1) + 16*c);
                            for (int r = 0; r < count; ++r) {
                                if (!active[r]) continue;
                                const __m512 kv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (kp[r] + 16*c)));
                                for (int j = 0; j < 4; ++j) sum[r][j] = _mm512_fmadd_ps(qv[j], kv, sum[r][j]);
                            }
                        }
                        for (int r = 0; r < count; ++r) {
                            if (!active[r]) continue;
                            __m256 a[4];
                            for (int j = 0; j < 4; ++j) a[j] = _mm256_add_ps(_mm512_castps512_ps256(sum[r][j]), _mm512_extractf32x8_ps(sum[r][j], 1));
                            const __m256 v = _mm256_hadd_ps(_mm256_hadd_ps(a[0], a[1]), _mm256_hadd_ps(a[2], a[3]));
                            float qk[4];
                            _mm_storeu_ps(qk, _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)));
                            for (int j = 0; j < 4; ++j) score[r] += MAX(qk[j], 0.0f) * w_row[h + j];
                        }
                    }
                    const char * decode_env = getenv("GGML_CPU_LID_F16_AVX512");
                    if (n_tokens == 1 && (!decode_env || atoi(decode_env) != 0) && h + 2 <= n_head) {
                        __m512 sum[4][2];
                        for (int r = 0; r < 4; ++r) for (int j = 0; j < 2; ++j) sum[r][j] = _mm512_setzero_ps();
                        for (int c = 0; c < 8; ++c) {
                            const __m512 q0 = _mm512_loadu_ps((const float *) (q_base + h*nbq1) + 16*c);
                            const __m512 q1 = _mm512_loadu_ps((const float *) (q_base + (h + 1)*nbq1) + 16*c);
                            for (int r = 0; r < count; ++r) {
                                if (!active[r]) continue;
                                const __m512 kv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (kp[r] + 16*c)));
                                sum[r][0] = _mm512_fmadd_ps(q0, kv, sum[r][0]);
                                sum[r][1] = _mm512_fmadd_ps(q1, kv, sum[r][1]);
                            }
                        }
                        for (int r = 0; r < count; ++r) {
                            if (!active[r]) continue;
                            const __m256 a = _mm256_add_ps(_mm512_castps512_ps256(sum[r][0]), _mm512_extractf32x8_ps(sum[r][0], 1));
                            const __m256 b = _mm256_add_ps(_mm512_castps512_ps256(sum[r][1]), _mm512_extractf32x8_ps(sum[r][1], 1));
                            const __m256 v = _mm256_hadd_ps(_mm256_hadd_ps(a, b), _mm256_setzero_ps());
                            float qk[4];
                            _mm_storeu_ps(qk, _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)));
                            score[r] += MAX(qk[0], 0.0f) * w_row[h];
                            score[r] += MAX(qk[1], 0.0f) * w_row[h + 1];
                        }
                        h += 2;
                    }
                    for (; h < n_head; ++h) {
                        const float * qh = (const float *) (q_base + h*nbq1);
                        __m512 sum[4] = { _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps() };
                        for (int c = 0; c < 8; ++c) {
                            const __m512 qv = _mm512_loadu_ps(qh + 16*c);
                            for (int r = 0; r < count; ++r) {
                                if (!active[r]) continue;
                                const __m512 kv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (kp[r] + 16*c)));
                                sum[r] = _mm512_fmadd_ps(qv, kv, sum[r]);
                            }
                        }
                        for (int r = 0; r < count; ++r) {
                            if (active[r]) score[r] += MAX(_mm512_reduce_add_ps(sum[r]), 0.0f) * w_row[h];
                        }
                    }
                    for (int r = 0; r < count; ++r) if (active[r]) d_row[ik + r] = score[r] + mv[r];
                }
            }
            continue;
        }
        // Wave 26C (GGML_CPU_LID_F16_AVX512, default ON, =0 disables):
        // DS41 candidate-compact streams (F16 K, n_embd == 128, one query token per stream).
        // Converts 4 K rows to F32 once (L1-resident, 2 KiB) and computes a 2-head x 4-row tile per step:
        // each Q chunk load feeds 4 FMAs (0.75 loads/FMA vs 1.0 in the generic K-in-register path) and one
        // 8-way horizontal reduction yields 8 dots. ReLU + weighted-sum semantics are unchanged; inactive
        // (-inf masked) rows are skipped, pad slots compute on zero rows and are discarded.
        static int lid_f16_cached = -1;
        if (lid_f16_cached < 0) {
            const char * env = getenv("GGML_CPU_LID_F16_AVX512");
            lid_f16_cached = (!env || atoi(env) != 0) ? 1 : 0;
        }
        if (lid_f16_cached && !params->use_ref && n_embd == 128 && k->type == GGML_TYPE_F16 && n_tokens == 1) {
            const float       * w_row = (const float *)       ((const char *)   w->data +        s*nbw3);
            const ggml_fp16_t * m_row = (const ggml_fp16_t *) ((const char *)   m->data + (s%nem3)*nbm3);
            float             * d_row = (float *)             ((char *)       dst->data +        s*nb3 );
            const char        * q_b   = (const char *) q->data + s*nbq3;
            alignas(64) float kf[4][128];
            int   rows[4];
            float mv[4];
            int ik = ir0;
            while (ik < ir1) {
                int nr4 = 0;
                for (; ik < ir1 && nr4 < 4; ++ik) {
                    uint16_t mh;
                    memcpy(&mh, m_row + ik, sizeof(mh));
                    if (mh == 0xFC00u) {
                        d_row[ik] = -INFINITY;
                        continue;
                    }
                    const ggml_fp16_t * kp = (const ggml_fp16_t *) ((const char *) k->data + ik*nbk2 + s*nbk3);
                    for (int c = 0; c < 8; ++c) {
                        _mm512_store_ps(kf[nr4] + 16*c, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (kp + 16*c))));
                    }
                    mv[nr4]   = (mh == 0x0000u) ? 0.0f : GGML_CPU_FP16_TO_FP32(m_row[ik]);
                    rows[nr4] = ik;
                    ++nr4;
                }
                if (nr4 == 0) {
                    break;
                }
                for (int r = nr4; r < 4; ++r) {
                    for (int c = 0; c < 8; ++c) {
                        _mm512_store_ps(kf[r] + 16*c, _mm512_setzero_ps());
                    }
                }
                float score[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                int h = 0;
                for (; h + 2 <= n_head; h += 2) {
                    const float * qa = (const float *) (q_b + (h + 0)*nbq1);
                    const float * qb = (const float *) (q_b + (h + 1)*nbq1);
                    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                    __m512 b0 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps(), b2 = _mm512_setzero_ps(), b3 = _mm512_setzero_ps();
                    for (int c = 0; c < 8; ++c) {
                        const __m512 vqa = _mm512_loadu_ps(qa + 16*c);
                        const __m512 vqb = _mm512_loadu_ps(qb + 16*c);
                        const __m512 k0 = _mm512_load_ps(kf[0] + 16*c);
                        const __m512 k1 = _mm512_load_ps(kf[1] + 16*c);
                        const __m512 k2 = _mm512_load_ps(kf[2] + 16*c);
                        const __m512 k3 = _mm512_load_ps(kf[3] + 16*c);
                        a0 = _mm512_fmadd_ps(vqa, k0, a0); b0 = _mm512_fmadd_ps(vqb, k0, b0);
                        a1 = _mm512_fmadd_ps(vqa, k1, a1); b1 = _mm512_fmadd_ps(vqb, k1, b1);
                        a2 = _mm512_fmadd_ps(vqa, k2, a2); b2 = _mm512_fmadd_ps(vqb, k2, b2);
                        a3 = _mm512_fmadd_ps(vqa, k3, a3); b3 = _mm512_fmadd_ps(vqb, k3, b3);
                    }
                    // 8-way reduce: lanes [a0 a1 a2 a3 b0 b1 b2 b3]
                    const __m256 ra0 = _mm256_add_ps(_mm512_castps512_ps256(a0), _mm512_extractf32x8_ps(a0, 1));
                    const __m256 ra1 = _mm256_add_ps(_mm512_castps512_ps256(a1), _mm512_extractf32x8_ps(a1, 1));
                    const __m256 ra2 = _mm256_add_ps(_mm512_castps512_ps256(a2), _mm512_extractf32x8_ps(a2, 1));
                    const __m256 ra3 = _mm256_add_ps(_mm512_castps512_ps256(a3), _mm512_extractf32x8_ps(a3, 1));
                    const __m256 rb0 = _mm256_add_ps(_mm512_castps512_ps256(b0), _mm512_extractf32x8_ps(b0, 1));
                    const __m256 rb1 = _mm256_add_ps(_mm512_castps512_ps256(b1), _mm512_extractf32x8_ps(b1, 1));
                    const __m256 rb2 = _mm256_add_ps(_mm512_castps512_ps256(b2), _mm512_extractf32x8_ps(b2, 1));
                    const __m256 rb3 = _mm256_add_ps(_mm512_castps512_ps256(b3), _mm512_extractf32x8_ps(b3, 1));
                    const __m256 qa4 = _mm256_hadd_ps(_mm256_hadd_ps(ra0, ra1), _mm256_hadd_ps(ra2, ra3));
                    const __m256 qb4 = _mm256_hadd_ps(_mm256_hadd_ps(rb0, rb1), _mm256_hadd_ps(rb2, rb3));
                    float qka[4], qkb[4];
                    _mm_storeu_ps(qka, _mm_add_ps(_mm256_castps256_ps128(qa4), _mm256_extractf128_ps(qa4, 1)));
                    _mm_storeu_ps(qkb, _mm_add_ps(_mm256_castps256_ps128(qb4), _mm256_extractf128_ps(qb4, 1)));
                    const float wa = w_row[h + 0];
                    const float wb = w_row[h + 1];
                    for (int r = 0; r < 4; ++r) {
                        score[r] += MAX(qka[r], 0.0f) * wa;
                        score[r] += MAX(qkb[r], 0.0f) * wb;
                    }
                }
                for (; h < n_head; ++h) {
                    const float * qh = (const float *) (q_b + h*nbq1);
                    for (int r = 0; r < nr4; ++r) {
                        __m512 sh = _mm512_setzero_ps();
                        for (int c = 0; c < 8; ++c) {
                            sh = _mm512_fmadd_ps(_mm512_loadu_ps(qh + 16*c), _mm512_load_ps(kf[r] + 16*c), sh);
                        }
                        score[r] += MAX(_mm512_reduce_add_ps(sh), 0.0f) * w_row[h];
                    }
                }
                for (int r = 0; r < nr4; ++r) {
                    d_row[rows[r]] = score[r] + mv[r];
                }
            }
            continue;
        }
        // Fast path for DS41 (n_embd == 128, F16 / Q8_0 / F32 K):
        // - Keep K row resident in 8 ZMM registers (8x fewer F16 conversions / K loads)
        // - Early-exit on -inf mask (0xFC00) without touching K
        // - Block up to 4 tokens (ik outer, t inner) to reuse K across batched tokens
        if (n_embd == 128 && (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_F32)) {
            constexpr int TBLK = 8;
            for (int t0 = 0; t0 < n_tokens; t0 += TBLK) {
                const int tn = MIN(TBLK, n_tokens - t0);
                const float       * w_rows[TBLK];
                const ggml_fp16_t * m_rows[TBLK];
                float             * d_rows[TBLK];
                const char        * q_base[TBLK];
                for (int ti = 0; ti < tn; ++ti) {
                    const int t = t0 + ti;
                    w_rows[ti] = (const float *)       ((const char *)   w->data + t*nbw1 +        s*nbw3);
                    m_rows[ti] = (const ggml_fp16_t *) ((const char *)   m->data + t*nbm1 + (s%nem3)*nbm3);
                    d_rows[ti] = (float *)             ((char *)       dst->data + t*nb1  +        s*nb3 );
                    q_base[ti] = (const char *) q->data + t*nbq2 + s*nbq3;
                }
                for (int ik = ir0; ik < ir1; ++ik) {
                    uint8_t active = 0;
                    float mv[TBLK];
                    for (int ti = 0; ti < tn; ++ti) {
                        uint16_t mh;
                        memcpy(&mh, m_rows[ti] + ik, sizeof(mh));
                        if (mh == 0xFC00u) {
                            d_rows[ti][ik] = -INFINITY;
                        } else {
                            mv[ti] = (mh == 0x0000u) ? 0.0f : GGML_CPU_FP16_TO_FP32(m_rows[ti][ik]);
                            active |= (uint8_t) (1u << ti);
                        }
                    }
                    if (!active) {
                        continue;
                    }
                    const char * k_row = (const char *) k->data + ik*nbk2 + s*nbk3;
                    if (ik + 4 < ir1) {
                        __builtin_prefetch(k_row + 4*nbk2, 0, 1);
                    }
                    __m512 kv[8];
                    if (k->type == GGML_TYPE_F16) {
                        const ggml_fp16_t * kp = (const ggml_fp16_t *) k_row;
                        for (int c = 0; c < 8; ++c) {
                            kv[c] = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (kp + 16*c)));
                        }
                    } else if (k->type == GGML_TYPE_Q8_0) {
                        const fa_sp_q8blk * kb = (const fa_sp_q8blk *) k_row;
                        for (int b = 0; b < 4; ++b) {
                            const __m512 vd = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(kb[b].d));
                            kv[2*b + 0] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *) kb[b].qs))),        vd);
                            kv[2*b + 1] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *) (kb[b].qs + 16)))), vd);
                        }
                    } else {
                        const float * kp = (const float *) k_row;
                        for (int c = 0; c < 8; ++c) {
                            kv[c] = _mm512_loadu_ps(kp + 16*c);
                        }
                    }
                    for (int ti = 0; ti < tn; ++ti) {
                        if (!(active & (1u << ti))) {
                            continue;
                        }
                        const float * w_row = w_rows[ti];
                        float score = 0.0f;
                        int h = 0;
                        for (; h + 4 <= n_head; h += 4) {
                            const float * q0 = (const float *) (q_base[ti] + (h + 0)*nbq1);
                            const float * q1 = (const float *) (q_base[ti] + (h + 1)*nbq1);
                            const float * q2 = (const float *) (q_base[ti] + (h + 2)*nbq1);
                            const float * q3 = (const float *) (q_base[ti] + (h + 3)*nbq1);
                            __m512 s0 = _mm512_setzero_ps();
                            __m512 s1 = _mm512_setzero_ps();
                            __m512 s2 = _mm512_setzero_ps();
                            __m512 s3 = _mm512_setzero_ps();
                            for (int c = 0; c < 8; ++c) {
                                const __m512 vk = kv[c];
                                s0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0 + 16*c), vk, s0);
                                s1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1 + 16*c), vk, s1);
                                s2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2 + 16*c), vk, s2);
                                s3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3 + 16*c), vk, s3);
                            }
                            const __m256 a0 = _mm256_add_ps(_mm512_castps512_ps256(s0), _mm512_extractf32x8_ps(s0, 1));
                            const __m256 a1 = _mm256_add_ps(_mm512_castps512_ps256(s1), _mm512_extractf32x8_ps(s1, 1));
                            const __m256 a2 = _mm256_add_ps(_mm512_castps512_ps256(s2), _mm512_extractf32x8_ps(s2, 1));
                            const __m256 a3 = _mm256_add_ps(_mm512_castps512_ps256(s3), _mm512_extractf32x8_ps(s3, 1));
                            const __m256 q0123 = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));
                            float qk[4];
                            _mm_storeu_ps(qk, _mm_add_ps(_mm256_castps256_ps128(q0123), _mm256_extractf128_ps(q0123, 1)));
                            for (int j = 0; j < 4; ++j) {
                                score += MAX(qk[j], 0.0f) * w_row[h + j];
                            }
                        }
                        for (; h < n_head; ++h) {
                            const float * qh = (const float *) (q_base[ti] + h*nbq1);
                            __m512 sh = _mm512_setzero_ps();
                            for (int c = 0; c < 8; ++c) {
                                sh = _mm512_fmadd_ps(_mm512_loadu_ps(qh + 16*c), kv[c], sh);
                            }
                            const float qk = _mm512_reduce_add_ps(sh);
                            score += MAX(qk, 0.0f) * w_row[h];
                        }
                        d_rows[ti][ik] = score + mv[ti];
                    }
                }
            }
            continue;
        }
#endif
        for (int t = 0; t < n_tokens; ++t) {
            const float       *   w_row =       (float *) ((char *)   w->data + t*nbw1 +        s*nbw3);
            const ggml_fp16_t *   m_row = (ggml_fp16_t *) ((char *)   m->data + t*nbm1 + (s%nem3)*nbm3);
            float             * dst_row =       (float *) ((char *) dst->data + t*nb1  +        s*nb3 );
            for (int ik = ir0; ik < ir1; ++ik) {
                uint16_t mh;
                memcpy(&mh, m_row + ik, sizeof(mh));
                if (mh == 0xFC00u) {
                    dst_row[ik] = -INFINITY;
                    continue;
                }
                char * k_row = (char *) k->data + ik*nbk2 + s*nbk3;
#if defined(__AVX512F__)
                if (k->type == GGML_TYPE_F16) {
                    float score = 0.0f;
                    int h = 0;
                    for (; h + 4 <= n_head; h += 4) {
                        const float * q_rows[4];
                        for (int j = 0; j < 4; ++j) {
                            q_rows[j] = (const float *) ((const char *) q->data + (h + j)*nbq1 + t*nbq2 + s*nbq3);
                        }
                        float qk[4];
                        ggml_vec_dot_f32_f16_4_avx512(n_embd, qk, q_rows, (const ggml_fp16_t *) k_row);
                        for (int j = 0; j < 4; ++j) {
                            score += MAX(qk[j], 0.0f) * w_row[h + j];
                        }
                    }
                    if (h < n_head) {
                        k_to_float(k_row, k_row_f32, n_embd);
                        for (; h < n_head; ++h) {
                            float qk = 0.0f;
                            const float * q_row = (const float *) ((const char *) q->data + h*nbq1 + t*nbq2 + s*nbq3);
                            ggml_vec_dot_f32(n_embd, &qk, 0, q_row, 0, k_row_f32, 0, 1);
                            score += MAX(qk, 0.0f) * w_row[h];
                        }
                    }
                    dst_row[ik] = score + GGML_CPU_FP16_TO_FP32(m_row[ik]);
                    continue;
                }
#endif
                if (k_to_float) {
                    k_to_float(k_row, k_row_f32, n_embd);
                } else {
                    k_row_f32 = (float *) k_row;
                }
                float score = 0.0f;
                for (int h = 0; h < n_head; ++h) {
                    // dot product of q and k for head h
                    float qk = 0.0f;
                    const float * q_row = (float *) ((char *) q->data + h*nbq1 + t*nbq2 + s*nbq3);
                    ggml_vec_dot_f32(n_embd, &qk, 0, q_row, 0, k_row_f32, 0, 1);
                    // ReLU and weights (prescaled)
                    score += MAX(qk, 0.0f) * w_row[h];
                }
                // apply mask
                dst_row[ik] = score + GGML_CPU_FP16_TO_FP32(m_row[ik]);
            }
        }
    }
}

// [OPT-19 LID-TOPK-FUSED] GGML_CPU_LID_TOPK_FUSED=1 (default OFF): LIGHTNING_INDEXER -> TOP_K [-> CONT] in one node.
//   generic: LID kernel (all OPT-10/11/VNNI paths unchanged) | barrier | TOP_K kernel writing straight into the CONT dst
//            (drops the TOP_K->CONT barrier + the index copy).
//   decode (1 score row, the unfused TOP_K would take the TOPK_EXACT=2 radix path): pass-1 histogram is taken by each
//            thread over its own still-hot LID rows [ir0, ir1) and pass-2 uses a second histogram bank, so the
//            chain LID|B|hist|B|b1|B|cand|B|final|B|CONT (5 barriers + copy) becomes LID+hist|B|b1+cand|B|final (2).
//            Output is identical: the radix result only depends on contiguous ascending slices being concatenated in
//            ascending order (gt set, eq set, nth_element input), not on where the slice boundaries fall.
extern "C" int ggml_cpu_lid_topk_fused_enabled(void) {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_LID_TOPK_FUSED");
        v = (e != nullptr && atoi(e) == 1) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v;
}

void ggml_compute_forward_lid_topk_fused(
        const ggml_compute_params * params,
        ggml_tensor * lid,
        ggml_tensor * topk,
        ggml_tensor * out) {

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t ne00 = lid->ne[0];
    const int64_t nr   = ggml_nrows(lid);
    const int64_t k    = topk->ne[0];

    // replicate the unfused TOP_K radix-path decision exactly
    const int64_t tpr_avail = nr > 0 ? nth / nr : 0;
    const int64_t tpr = std::min<int64_t>(tpr_avail, ggml_cpu_topk_tpr_max());
    constexpr int64_t BINS = 2048;
    const bool unfused_radix = ggml_cpu_topk_exact_enabled() == 2 && tpr >= 2 && ne00 >= 4096 && k > 0 && k < ne00 &&
        ne00 <= (int64_t) INT32_MAX &&
        (size_t) nr * (size_t) (tpr * BINS + 2 * (ne00 + 16) + 2 * tpr + 32) * sizeof(int32_t) <= params->wsize;

    // fused-radix scratch lives after the LID per-thread K scratch (other threads may still be inside the LID kernel)
    const size_t lid_bytes = (size_t) nth * (size_t) (lid->src[1]->ne[0] + CACHE_LINE_SIZE_F32) * sizeof(float);
    const size_t lid_off   = (lid_bytes + 63) & ~(size_t) 63;
    const size_t fuse_i32  = (size_t) (2 * nth * BINS + 2 * (ne00 + 16) + 3 * nth + 32);
    const bool fused_radix = unfused_radix && nr == 1 && lid_off + fuse_i32 * sizeof(int32_t) <= params->wsize;

    if (!fused_radix) {
        ggml_compute_forward_lightning_indexer(params, lid);
        ggml_barrier(params->threadpool);
        if (out == topk) {
            ggml_compute_forward_top_k(params, topk);
        } else {
            ggml_tensor tk = *topk;   // same shape/strides (checked by the matcher), redirected to the CONT buffer
            tk.data = out->data;
            ggml_compute_forward_top_k(params, &tk);
        }
        return;
    }

    ggml_compute_forward_lightning_indexer(params, lid);

    int32_t * hist_a  = (int32_t *) ((char *) params->wdata + lid_off);
    int32_t * hist_b  = hist_a  + nth * BINS;
    int32_t * cand_gt = hist_b  + nth * BINS;
    int32_t * cand_eq = cand_gt + (ne00 + 16);
    int32_t * cnt_gt  = cand_eq + (ne00 + 16);
    int32_t * cnt_eq  = cnt_gt  + nth;
    int32_t * nan_f   = cnt_eq  + nth;

    const float * src_data = (const float *) lid->data;
    const int64_t dr = (ne00 + nth - 1) / nth;   // == LID row partition
    const int64_t c0 = std::min<int64_t>(dr * ith, ne00);
    const int64_t c1 = std::min<int64_t>(c0 + dr, ne00);

    // pass 1: histogram of this thread's own LID rows (L1/L2-hot)
    {
        int32_t * h = hist_a + ith * BINS;
        memset(h, 0, BINS * sizeof(int32_t));
        bool has_nan = false;
        int64_t j = c0;
#if defined(__AVX512F__)
        alignas(64) uint32_t obuf[16];
        for (; j + 16 <= c1; j += 16) {
            const __m512 vx = _mm512_loadu_ps(src_data + j);
            if (_mm512_cmp_ps_mask(vx, vx, _CMP_UNORD_Q)) { has_nan = true; break; }
            _mm512_store_si512((__m512i *) obuf, _mm512_srli_epi32(ggml_topk_f32_to_ord_512(vx), 21));
            for (int u = 0; u < 16; ++u) h[obuf[u]]++;
        }
#endif
        if (!has_nan) {
            for (; j < c1; ++j) {
                if (std::isnan(src_data[j])) { has_nan = true; break; }
                h[ggml_topk_f32_to_ord(src_data[j]) >> 21]++;
            }
        }
        nan_f[ith] = has_nan ? 1 : 0;
    }
    ggml_barrier(params->threadpool);

    bool row_nan = false;
    for (int t = 0; t < nth; ++t) if (nan_f[t]) { row_nan = true; break; }
    uint32_t b1 = 0;
    if (!row_nan) {
        int64_t acc = 0;
        for (int64_t b = BINS - 1; b >= 0; --b) {
            int64_t s = 0;
            for (int t = 0; t < nth; ++t) s += hist_a[t * BINS + b];
            if (acc + s >= k) { b1 = (uint32_t) b; break; }
            acc += s;
        }
    }
    // no barrier: pass 2 writes only hist_b / cand_* / cnt_* (hist_a and nan_f stay read-only until the node ends)
    int32_t ng = 0, neq = 0;
    if (!row_nan) {
        int32_t * h2   = hist_b + ith * BINS;
        int32_t * o_gt = cand_gt + c0;
        int32_t * o_eq = cand_eq + c0;
        memset(h2, 0, BINS * sizeof(int32_t));
        int64_t j = c0;
#if defined(__AVX512F__)
        const __m512i vb1 = _mm512_set1_epi32((int) b1);
        const __m512i v16 = _mm512_set1_epi32(16);
        __m512i vidx = _mm512_add_epi32(_mm512_set1_epi32((int32_t) c0),
                _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15));
        for (; j + 16 <= c1; j += 16) {
            const __m512i vo  = ggml_topk_f32_to_ord_512(_mm512_loadu_ps(src_data + j));
            const __m512i vhi = _mm512_srli_epi32(vo, 21);
            const __mmask16 m_gt = _mm512_cmpgt_epu32_mask(vhi, vb1);
            const __mmask16 m_eq = _mm512_cmpeq_epi32_mask(vhi, vb1);
            if (m_gt) {
                _mm512_mask_compressstoreu_epi32(o_gt + ng, m_gt, vidx);
                ng += __builtin_popcount((unsigned) m_gt);
            }
            if (m_eq) {
                _mm512_mask_compressstoreu_epi32(o_eq + neq, m_eq, vidx);
                uint32_t eq_m = (uint32_t) m_eq;
                alignas(64) uint32_t obuf[16];
                _mm512_store_si512((__m512i *) obuf, vo);
                while (eq_m) {
                    const int lane = __builtin_ctz(eq_m);
                    h2[(obuf[lane] >> 10) & 0x7ffu]++;
                    eq_m &= eq_m - 1;
                }
                neq += __builtin_popcount((unsigned) m_eq);
            }
            vidx = _mm512_add_epi32(vidx, v16);
        }
#endif
        for (; j < c1; ++j) {
            const uint32_t o  = ggml_topk_f32_to_ord(src_data[j]);
            const uint32_t hi = o >> 21;
            if (hi > b1)       o_gt[ng++] = (int32_t) j;
            else if (hi == b1) { o_eq[neq++] = (int32_t) j; h2[(o >> 10) & 0x7ffu]++; }
        }
    }
    cnt_gt[ith] = ng;
    cnt_eq[ith] = neq;
    ggml_barrier(params->threadpool);

    if (ith != 0) {
        return;
    }
    int32_t * dst_data = (int32_t *) out->data;
    if (row_nan) {
        ggml_topk_exact_row(src_data, ne00, k, (ggml_topk_pair *) cand_gt, dst_data);
        return;
    }
    int64_t out_n = 0;
    for (int t = 0; t < nth; ++t) {
        const int64_t t0 = std::min<int64_t>(dr * t, ne00);
        memcpy(dst_data + out_n, cand_gt + t0, (size_t) cnt_gt[t] * sizeof(int32_t));
        out_n += cnt_gt[t];
    }
    if (out_n < k) {
        const int64_t rem = k - out_n;
        uint32_t b2 = 0;
        int64_t acc2 = 0;
        for (int64_t b = BINS - 1; b >= 0; --b) {
            int64_t s = 0;
            for (int t = 0; t < nth; ++t) s += hist_b[t * BINS + b];
            if (acc2 + s >= rem) { b2 = (uint32_t) b; break; }
            acc2 += s;
        }
        int32_t * res = cand_gt;
        int64_t n_res = 0;
        for (int t = 0; t < nth; ++t) {
            const int64_t t0 = std::min<int64_t>(dr * t, ne00);
            const int32_t * eq = cand_eq + t0;
            const int32_t   en = cnt_eq[t];
            for (int32_t i = 0; i < en; ++i) {
                const int32_t idx = eq[i];
                const uint32_t mid = (ggml_topk_f32_to_ord(src_data[idx]) >> 10) & 0x7ffu;
                if (mid > b2)       dst_data[out_n++] = idx;
                else if (mid == b2) res[n_res++] = idx;
            }
        }
        if (out_n < k) {
            const int64_t need = k - out_n;
            if (n_res > need) {
                std::nth_element(res, res + need, res + n_res,
                    [src_data](int32_t a, int32_t b) {
                        return src_data[a] != src_data[b] ? (src_data[a] > src_data[b]) : (a < b);
                    });
            }
            memcpy(dst_data + out_n, res, (size_t) need * sizeof(int32_t));
        }
    }
}

#if defined(__AVX512F__)
// Wave11: Compile-time NC tile with BR=16-row L1D staging + 4-way SIMD horizontal reduce +
// full 64B cache-line flush. Eliminates 3x pooled re-read at ne11=20 (Q38FN MTP D5 indexer)
// AND avoids 64 KiB 20-way L1D set-aliasing conflicts on dst_stride=16384*4.
template <int NC, bool W_IS_BF16, bool NORMALIZE = false>
static inline void mul_mat_f32_avx512_tile(
        const void * w_base_v, const float * x_col0, float * y_col0,
        int64_t ne00, size_t dst_stride, int64_t r0, int64_t r1, const float * scales = nullptr) {
    static_assert(NC >= 4 && NC <= 20 && ((NC % 4) == 0 || NC == 5));
    constexpr int NC4 = NC & ~3; // columns handled by the 4-way loop (NC == 5 -> 4, plus one tail column)
    alignas(64) float tmp[NC][16];
    const size_t x_stride = (size_t) ne00;
    for (int64_t rb = r0; rb < r1; rb += 16) {
        const int64_t br = (r1 - rb) < 16 ? (r1 - rb) : 16;
        for (int64_t ri = 0; ri < br; ++ri) {
            const size_t roff = (size_t) (rb + ri) * x_stride;
            const float *       wr_f32  = W_IS_BF16 ? nullptr : (const float *) w_base_v + roff;
            const ggml_bf16_t * wr_bf16 = W_IS_BF16 ? (const ggml_bf16_t *) w_base_v + roff : nullptr;
            __m512 acc[NC];
            for (int c = 0; c < NC; ++c) {
                acc[c] = _mm512_setzero_ps();
            }
            for (int64_t k = 0; k < ne00; k += 16) {
                __m512 vw;
                if constexpr (W_IS_BF16) {
                    vw = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *) (wr_bf16 + k))), 16));
                } else {
                    vw = _mm512_loadu_ps(wr_f32 + k);
                }
                const float * xk = x_col0 + k;
                for (int c = 0; c < NC4; c += 4) {
                    __m512 x0 = _mm512_loadu_ps(xk + 0 * x_stride);
                    if constexpr (NORMALIZE) x0 = _mm512_mul_ps(x0, _mm512_set1_ps(scales[c + 0]));
                    acc[c + 0] = _mm512_fmadd_ps(vw, x0, acc[c + 0]);
                    __m512 x1 = _mm512_loadu_ps(xk + 1 * x_stride);
                    if constexpr (NORMALIZE) x1 = _mm512_mul_ps(x1, _mm512_set1_ps(scales[c + 1]));
                    acc[c + 1] = _mm512_fmadd_ps(vw, x1, acc[c + 1]);
                    __m512 x2 = _mm512_loadu_ps(xk + 2 * x_stride);
                    if constexpr (NORMALIZE) x2 = _mm512_mul_ps(x2, _mm512_set1_ps(scales[c + 2]));
                    acc[c + 2] = _mm512_fmadd_ps(vw, x2, acc[c + 2]);
                    __m512 x3 = _mm512_loadu_ps(xk + 3 * x_stride);
                    if constexpr (NORMALIZE) x3 = _mm512_mul_ps(x3, _mm512_set1_ps(scales[c + 3]));
                    acc[c + 3] = _mm512_fmadd_ps(vw, x3, acc[c + 3]);
                    xk += 4 * x_stride;
                }
                if constexpr (NC == 5) {
                    __m512 x4 = _mm512_loadu_ps(xk);
                    if constexpr (NORMALIZE) x4 = _mm512_mul_ps(x4, _mm512_set1_ps(scales[4]));
                    acc[4] = _mm512_fmadd_ps(vw, x4, acc[4]);
                }
            }
            for (int c = 0; c < NC4; c += 4) {
                const __m256 h0 = _mm256_add_ps(_mm512_castps512_ps256(acc[c + 0]), _mm512_extractf32x8_ps(acc[c + 0], 1));
                const __m256 h1 = _mm256_add_ps(_mm512_castps512_ps256(acc[c + 1]), _mm512_extractf32x8_ps(acc[c + 1], 1));
                const __m256 h2 = _mm256_add_ps(_mm512_castps512_ps256(acc[c + 2]), _mm512_extractf32x8_ps(acc[c + 2], 1));
                const __m256 h3 = _mm256_add_ps(_mm512_castps512_ps256(acc[c + 3]), _mm512_extractf32x8_ps(acc[c + 3], 1));
                const __m256 q0123 = _mm256_hadd_ps(_mm256_hadd_ps(h0, h1), _mm256_hadd_ps(h2, h3));
                float s4[4];
                _mm_storeu_ps(s4, _mm_add_ps(_mm256_castps256_ps128(q0123), _mm256_extractf128_ps(q0123, 1)));
                tmp[c + 0][ri] = s4[0];
                tmp[c + 1][ri] = s4[1];
                tmp[c + 2][ri] = s4[2];
                tmp[c + 3][ri] = s4[3];
            }
            if constexpr (NC == 5) {
                tmp[4][ri] = _mm512_reduce_add_ps(acc[4]);
            }
        }
        if (br == 16) {
            for (int c = 0; c < NC; ++c) {
                _mm512_storeu_ps(y_col0 + (size_t) c * dst_stride + rb, _mm512_load_ps(tmp[c]));
            }
        } else {
            for (int c = 0; c < NC; ++c) {
                memcpy(y_col0 + (size_t) c * dst_stride + rb, tmp[c], (size_t) br * sizeof(float));
            }
        }
    }
}

template <bool W_IS_BF16>
static inline void mul_mat_f32_avx512_tail(
        const void * w_base_v, const float * xc, float * yc, int64_t rem,
        int64_t ne00, size_t dst_stride, int64_t r0, int64_t r1) {
    const float * xp[3];
    for (int64_t c = 0; c < rem; ++c) {
        xp[c] = xc + (size_t) c * (size_t) ne00;
    }
    for (int64_t r = r0; r < r1; ++r) {
        __m512 acc[3];
        for (int64_t c = 0; c < rem; ++c) {
            acc[c] = _mm512_setzero_ps();
        }
        for (int64_t k = 0; k < ne00; k += 16) {
            __m512 vw;
            if constexpr (W_IS_BF16) {
                const ggml_bf16_t * wr = (const ggml_bf16_t *) w_base_v + (size_t) r * (size_t) ne00;
                vw = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *) (wr + k))), 16));
            } else {
                vw = _mm512_loadu_ps((const float *) w_base_v + (size_t) r * (size_t) ne00 + k);
            }
            for (int64_t c = 0; c < rem; ++c) {
                acc[c] = _mm512_fmadd_ps(vw, _mm512_loadu_ps(xp[c] + k), acc[c]);
            }
        }
        for (int64_t c = 0; c < rem; ++c) {
            yc[(size_t) c * dst_stride + r] = _mm512_reduce_add_ps(acc[c]);
        }
    }
}

template <bool W_IS_BF16>
static inline void mul_mat_f32_avx512_dispatch(
        const void * w_base, const float * x_base, float * y_base, int64_t ne11,
        int64_t ne00, size_t dst_stride, int64_t r0, int64_t r1) {
    int64_t ic = 0;
    while (ic < ne11) {
        const int64_t rem = ne11 - ic;
        const float * xc = x_base + (size_t) ic * (size_t) ne00;
        float       * yc = y_base + (size_t) ic * dst_stride;
        if (rem == 20) {
            mul_mat_f32_avx512_tile<20, W_IS_BF16>(w_base, xc, yc, ne00, dst_stride, r0, r1);
            ic += 20;
        } else if (rem >= 16) {
            mul_mat_f32_avx512_tile<16, W_IS_BF16>(w_base, xc, yc, ne00, dst_stride, r0, r1);
            ic += 16;
        } else if (rem >= 12) {
            mul_mat_f32_avx512_tile<12, W_IS_BF16>(w_base, xc, yc, ne00, dst_stride, r0, r1);
            ic += 12;
        } else if (rem >= 8) {
            mul_mat_f32_avx512_tile<8, W_IS_BF16>(w_base, xc, yc, ne00, dst_stride, r0, r1);
            ic += 8;
        } else if (rem == 5) {
            mul_mat_f32_avx512_tile<5, W_IS_BF16>(w_base, xc, yc, ne00, dst_stride, r0, r1);
            ic += 5;
        } else if (rem >= 4) {
            mul_mat_f32_avx512_tile<4, W_IS_BF16>(w_base, xc, yc, ne00, dst_stride, r0, r1);
            ic += 4;
        } else {
            mul_mat_f32_avx512_tail<W_IS_BF16>(w_base, xc, yc, rem, ne00, dst_stride, r0, r1);
            ic += rem;
        }
    }
}
#endif

extern "C" bool ggml_cpu_try_mul_mat_float_avx512(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
#if defined(__AVX512F__)
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne11 = src1->ne[1];
    if (ne00 <= 0 || ne01 <= 0 || ne11 <= 0 || (ne00 & 15) != 0 || ne11 > 32) {
        return false;
    }

    const int ith = params->ith;
    const int nth = params->nth;
    const size_t dst_stride = dst->nb[1] / sizeof(float);

    // Case 1: F32 x F32 multi-column shared weight streaming (Q38FN QSA indexer ne11=4/20, DS41F routers).
    if (src0->type == GGML_TYPE_F32 && ne11 >= 2) {
        const int64_t r0 = (ne01 * ith) / nth;
        const int64_t r1 = (ne01 * (ith + 1)) / nth;
        const float * w_base = (const float *) src0->data;
        const float * x_base = (const float *) src1->data;
        float       * y_base = (float *)       dst->data;

        const ggml_bf16_t * w_bf16 = ggml_cpu_router_bf16_lookup(src0);
        if (w_bf16 != nullptr) {
            if (ith == 0) {
                ggml_cpu_router_bf16_record_hit();
            }
            mul_mat_f32_avx512_dispatch<true>(w_bf16, x_base, y_base, ne11, ne00, dst_stride, r0, r1);
        } else {
            mul_mat_f32_avx512_dispatch<false>(w_base, x_base, y_base, ne11, ne00, dst_stride, r0, r1);
        }
        return true;
    }

    // Case 2: Skinny F16 x F32 K-split + multi-column shared weight streaming (e.g. DS41F hc_mixes 20480x24).
    if (src0->type == GGML_TYPE_F16 && ne01 < nth && ne00 >= 2048 && nth >= 2 * ne01) {
        const int64_t k_splits = nth / ne01;
        const int64_t n_active = ne01 * k_splits;
        const size_t  need_bytes = (size_t) n_active * (size_t) ne11 * sizeof(float);
        if (params->wdata == nullptr || params->wsize < need_bytes) {
            return false;
        }
        float * partials = (float *) params->wdata;
        const ggml_fp16_t * w_base = (const ggml_fp16_t *) src0->data;
        const float       * x_base = (const float *)       src1->data;
        float             * y_base = (float *)             dst->data;

        if (ith < n_active) {
            const int64_t r  = ith / k_splits;
            const int64_t ks = ith % k_splits;
            const int64_t n16 = ne00 / 16;
            const int64_t k0  = ((n16 * ks) / k_splits) * 16;
            const int64_t k1  = ((n16 * (ks + 1)) / k_splits) * 16;
            const ggml_fp16_t * wr = w_base + (size_t) r * ne00;
            float * p_out = partials + (size_t) ith * ne11;

            for (int64_t ic = 0; ic < ne11; ic += 8) {
                const int64_t nc = (ne11 - ic) > 8 ? 8 : (ne11 - ic);
                const float * xp[8];
                __m512 acc[8];
                for (int64_t c = 0; c < nc; ++c) {
                    xp[c]  = x_base + (size_t) (ic + c) * ne00;
                    acc[c] = _mm512_setzero_ps();
                }
                for (int64_t k = k0; k < k1; k += 16) {
                    const __m512 vw = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (wr + k)));
                    for (int64_t c = 0; c < nc; ++c) {
                        acc[c] = _mm512_fmadd_ps(vw, _mm512_loadu_ps(xp[c] + k), acc[c]);
                    }
                }
                for (int64_t c = 0; c < nc; ++c) {
                    p_out[ic + c] = _mm512_reduce_add_ps(acc[c]);
                }
            }
        }
        ggml_barrier(params->threadpool);
        if (ith < ne01) {
            const int64_t r = ith;
            for (int64_t c = 0; c < ne11; ++c) {
                float sum = 0.0f;
                for (int64_t ks = 0; ks < k_splits; ++ks) {
                    sum += partials[(size_t) (r * k_splits + ks) * ne11 + c];
                }
                y_base[(size_t) c * dst_stride + r] = sum;
            }
        }
        return true;
    }

    return false;
#else
    GGML_UNUSED(params);
    GGML_UNUSED(dst);
    return false;
#endif
}

bool ggml_cpu_hc_mixes_norm_fuse_enabled(void) {
    static std::atomic<int> cached{-1};
    int value = cached.load(std::memory_order_relaxed);
    if (value < 0) {
        const char * env = getenv("GGML_CPU_HC_MIXES_NORM_FUSE");
        value = env && strcmp(env, "1") == 0;
        cached.store(value, std::memory_order_relaxed);
    }
    return value == 1;
}

void ggml_compute_forward_hc_mixes_norm_fused(
        const ggml_compute_params * params, const ggml_tensor * norm, ggml_tensor * dst) {
    const ggml_tensor * src = norm->src[0];
    const ggml_tensor * weights = dst->src[0];
    const int64_t k = src->ne[0];
    const int64_t nt = src->ne[1];
    const int64_t m = weights->ne[1];
    const int64_t r0 = m * params->ith / params->nth;
    const int64_t r1 = m * (params->ith + 1) / params->nth;
#if defined(__AVX512F__)
    const bool direct_f32 = weights->type == GGML_TYPE_F32 && k % 16 == 0;
#else
    const bool direct_f32 = false;
#endif
    if (direct_f32 && r0 == r1) {
        return;
    }
    float eps;
    memcpy(&eps, norm->op_params, sizeof(eps));
    GGML_ASSERT(eps >= 0.0f);
    float scales[32];
    const float * x = (const float *) src->data;
    for (int64_t t = 0; t < nt; ++t) {
        const float * row = x + t * k;
        // Match RMS_NORM's FP32 products, except its wide-row FP64 split path.
        const bool wide = k >= 4096 && nt <= 16 && params->nth >= 2 * nt &&
            params->wdata != nullptr && params->wsize >= (size_t) params->nth * sizeof(double);
        double sum = 0.0;
        int64_t i = 0;
#if defined(__AVX512F__)
        __m512d sum0 = _mm512_setzero_pd();
        __m512d sum1 = _mm512_setzero_pd();
        for (; i + 15 < k; i += 16) {
            const __m256 lo = _mm256_loadu_ps(row + i);
            const __m256 hi = _mm256_loadu_ps(row + i + 8);
            if (wide) {
                const __m512d d0 = _mm512_cvtps_pd(lo);
                const __m512d d1 = _mm512_cvtps_pd(hi);
                sum0 = _mm512_fmadd_pd(d0, d0, sum0);
                sum1 = _mm512_fmadd_pd(d1, d1, sum1);
            } else {
                sum0 = _mm512_add_pd(sum0, _mm512_cvtps_pd(_mm256_mul_ps(lo, lo)));
                sum1 = _mm512_add_pd(sum1, _mm512_cvtps_pd(_mm256_mul_ps(hi, hi)));
            }
        }
        sum = _mm512_reduce_add_pd(_mm512_add_pd(sum0, sum1));
#else
        GGML_UNUSED(wide);
#endif
        for (; i < k; ++i) {
#if defined(__AVX512F__)
            sum += wide ? (double) row[i] * row[i] : (double) (row[i] * row[i]);
#else
            sum += (double) (row[i] * row[i]);
#endif
        }
        const float mean = sum / k;
        scales[t] = 1.0f / sqrtf(mean + eps);
    }
#if defined(__AVX512F__)
    const bool rowexact = !params->disable_rowexact && nt > 1 && nt <= ggml_cpu_rowexact_n();
    if (weights->type == GGML_TYPE_F32 && nt >= 2 && !rowexact && k % 16 == 0) {
        // Retain the existing multi-column accumulation and reduction order.
        int64_t t = 0;
        for (; t + 4 <= nt; t += 4) {
            mul_mat_f32_avx512_tile<4, false, true>(weights->data, x + t*k,
                    (float *) dst->data + t*m, k, m, r0, r1, scales + t);
        }
        for (; t < nt; ++t) {
            for (int64_t r = r0; r < r1; ++r) {
                __m512 acc = _mm512_setzero_ps();
                const float * w = (const float *) weights->data + r*k;
                const __m512 scale = _mm512_set1_ps(scales[t]);
                for (int64_t i = 0; i < k; i += 16) {
                    const __m512 a = _mm512_mul_ps(_mm512_loadu_ps(x + t*k + i), scale);
                    acc = _mm512_fmadd_ps(_mm512_loadu_ps(w + i), a, acc);
                }
                ((float *) dst->data)[t*m + r] = _mm512_reduce_add_ps(acc);
            }
        }
        return;
    }
#endif
    if (!direct_f32) {
        // Keep backend-specific conversion, tiling and reduction order intact.
        thread_local std::vector<float> normalized;
        normalized.resize(k * nt);
        for (int64_t t = 0; t < nt; ++t) {
            for (int64_t i = 0; i < k; ++i) normalized[t*k + i] = x[t*k + i] * scales[t];
        }
        ggml_tensor input = *norm;
        input.data = normalized.data();
        ggml_tensor mm = *dst;
        mm.src[1] = &input;
        ggml_compute_forward_mul_mat(params, &mm);
        return;
    }
    for (int64_t t = 0; t < nt; ++t) {
        const float * row = x + t*k;
        for (int64_t r = r0; r < r1; ++r) {
            const char * w = (const char *) weights->data + r * weights->nb[1];
            float value;
#if defined(GGML_SIMD) && !defined(__ARM_FEATURE_SVE) && !defined(__riscv_v_intrinsic)
            GGML_F32_VEC acc[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };
            const auto scale = GGML_F32_VEC_SET1(scales[t]);
            const int64_t end = k & ~(GGML_F32_STEP - 1);
            for (int64_t i = 0; i < end; i += GGML_F32_STEP) {
                for (int j = 0; j < GGML_F32_ARR; ++j) {
                    const int64_t off = i + j * GGML_F32_EPR;
                    const auto a = GGML_F32_VEC_MUL(GGML_F32_VEC_LOAD(row + off), scale);
                    acc[j] = GGML_F32_VEC_FMA(acc[j], GGML_F32_VEC_LOAD((const float *) w + off), a);
                }
            }
            value = 0.0f;
            GGML_F32_VEC_REDUCE(value, acc);
            for (int64_t i = end; i < k; ++i) value += ((const float *) w)[i] * (row[i] * scales[t]);
#else
            thread_local std::vector<float> normalized;
            normalized.resize(k);
            for (int64_t i = 0; i < k; ++i) normalized[i] = row[i] * scales[t];
            ggml_vec_dot_f32(k, &value, 0, (const float *) w, 0, normalized.data(), 0, 1);
#endif
            ((float *) dst->data)[t*m + r] = value;
        }
    }
}

// OPT-87 (GGML_CPU_INKLING_FUSE=1, default OFF): Inkling-2-Mini convolve() dynamic tap chain
//   out = out0; for l: out = ADD(out, MUL(CONT(transpose(window_l)), tap_l)); dst = SCALE(ADD(cur, out), s)
// as one dispatch. Same per-element op order as the unfused graph (no FMA contraction) -> bit-exact.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif
void ggml_compute_forward_ink2_dynconv_fused(
        const ggml_compute_params * params,
        const ggml_tensor * out0,
        const ggml_tensor * cur,
        const ggml_tensor * const * wins,
        const ggml_tensor * const * taps,
        int n_lags,
        ggml_tensor * dst,
        float s) {
#if defined(__clang__)
#pragma clang fp contract(off)  // scoped to this function body
#endif

    const int64_t C   = dst->ne[0];
    const int64_t N   = dst->ne[1];
    const int64_t nt  = wins[0]->ne[1];
    const int64_t H   = taps[0]->ne[1];
    const int64_t hd  = C / H;
    const int64_t ncb = (C + 15) / 16;

    const int64_t total = N * ncb;
    const int64_t per   = (total + params->nth - 1) / params->nth;
    const int64_t w0    = MIN(total, per * params->ith);
    const int64_t w1    = MIN(total, w0 + per);

    const float * o0p = (const float *) out0->data;
    const float * cp  = (const float *) cur->data;
    float       * yp  = (float *)       dst->data;

#if defined(__AVX512F__)
    const __m512 vs = _mm512_set1_ps(s);
    bool vec_ok = (hd % 16) == 0;
    for (int l = 0; l < n_lags; ++l) {
        vec_ok = vec_ok && (wins[l]->nb[0] % sizeof(float)) == 0 && (int64_t) (wins[l]->nb[0] / sizeof(float)) * 15 < INT32_MAX;
    }
#endif

    for (int64_t w = w0; w < w1; ++w) {
        const int64_t n  = w / ncb;
        const int64_t c0 = (w % ncb) * 16;
        const int64_t c1 = MIN(C, c0 + 16);
        const int64_t t  = n % nt;
        const int64_t sq = n / nt;
        const float * o0r = o0p + n * C;
        const float * cr  = cp  + n * C;
        float       * yr  = yp  + n * C;
#if defined(__AVX512F__)
        if (vec_ok && c1 - c0 == 16) {
            __m512 acc = _mm512_loadu_ps(o0r + c0);
            const int64_t h = c0 / hd;
            for (int l = 0; l < n_lags; ++l) {
                const ggml_tensor * wl = wins[l];
                const char  * wb  = (const char *) wl->data + c0 * wl->nb[0] + t * wl->nb[1] + sq * wl->nb[2];
                const int     stf = (int) (wl->nb[0] / sizeof(float));
                const __m512i idx = _mm512_mullo_epi32(_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15), _mm512_set1_epi32(stf));
                const __m512  wv  = _mm512_i32gather_ps(idx, (const float *) wb, 4);
                const float   tv  = *(const float *) ((const char *) taps[l]->data + h * taps[l]->nb[1] + n * taps[l]->nb[2]);
                acc = _mm512_add_ps(acc, _mm512_mul_ps(wv, _mm512_set1_ps(tv)));
            }
            _mm512_storeu_ps(yr + c0, _mm512_mul_ps(_mm512_add_ps(_mm512_loadu_ps(cr + c0), acc), vs));
            continue;
        }
#endif
        for (int64_t c = c0; c < c1; ++c) {
            float acc = o0r[c];
            const int64_t h = c / hd;
            for (int l = 0; l < n_lags; ++l) {
                const ggml_tensor * wl = wins[l];
                const float wv = *(const float *) ((const char *) wl->data + c * wl->nb[0] + t * wl->nb[1] + sq * wl->nb[2]);
                const float tv = *(const float *) ((const char *) taps[l]->data + h * taps[l]->nb[1] + n * taps[l]->nb[2]);
                const float pr = wv * tv;
                acc = acc + pr;
            }
            const float sm = cr[c] + acc;
            yr[c] = sm * s;
        }
    }
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

// OPT-128 (GGML_CPU_INKLING_RELBIAS_FA=1, default OFF): Inkling-2-Mini FA relative-position bias + mask
//   dst[k,t,h,s] = f16( table[h, idx[k, s*n_tps+t], s*n_tps+t] + f32(mask[k, t, h%, s%]) )
// replaces GET_ROWS -> CONT(PERMUTE) -> [CPY mask->F32] -> ADD -> CPY(F16): one pass, one dispatch,
// no F32 [nh, n_kv, n_tps] / [n_kv, n_tps, nh] intermediates. Single f32 add + RNE f16 store -> bit-exact.
void ggml_compute_forward_ink2_relbias_mask_fused(
        const ggml_compute_params * params,
        const ggml_tensor * table,
        const ggml_tensor * idx,
        const ggml_tensor * mask,
        ggml_tensor * dst) {
    const int64_t n_kv    = dst->ne[0];
    const int64_t n_tps   = dst->ne[1];
    const int64_t nh      = dst->ne[2];
    const int64_t streams = dst->ne[3];
    const int64_t n_bucket = table->ne[1];
    const int64_t m2 = mask->ne[2];
    const int64_t m3 = mask->ne[3];
    const bool mask_f16 = mask->type == GGML_TYPE_F16;

    constexpr int64_t CK = 1024;
    const int64_t n_chunk = (n_kv + CK - 1)/CK;
    const int64_t n_rows  = n_tps*nh*streams;
    const int64_t n_task  = n_rows*n_chunk;
    const int64_t per = (n_task + params->nth - 1)/params->nth;
    const int64_t t0 = per*params->ith;
    const int64_t t1 = std::min(n_task, t0 + per);

    const int64_t tstride = (int64_t) (table->nb[1]/sizeof(float));
    GGML_ASSERT(tstride*(n_bucket - 1) + nh <= INT32_MAX);

    float buf[CK];
    for (int64_t task = t0; task < t1; ++task) {
        const int64_t row = task/n_chunk;
        const int64_t k0  = (task - row*n_chunk)*CK;
        const int64_t k1  = std::min(n_kv, k0 + CK);
        const int64_t t = row % n_tps;
        const int64_t h = (row/n_tps) % nh;
        const int64_t s = row/(n_tps*nh);
        const int64_t tok = s*n_tps + t;

        const float   * tb = (const float *) ((const char *) table->data + h*table->nb[0] + tok*table->nb[2]);
        const int32_t * ix = (const int32_t *) ((const char *) idx->data + tok*idx->nb[1]);
        const char    * mr = (const char *) mask->data + t*mask->nb[1] + (h % m2)*mask->nb[2] + (s % m3)*mask->nb[3];
        ggml_fp16_t   * out = (ggml_fp16_t *) ((char *) dst->data + t*dst->nb[1] + h*dst->nb[2] + s*dst->nb[3]);

        int64_t k = k0;
#if defined(__AVX512F__)
        const __m512i vstr = _mm512_set1_epi32((int32_t) tstride);
        const __m512i vnb  = _mm512_set1_epi32((int32_t) n_bucket);
        for (; k + 16 <= k1; k += 16) {
            const __m512i vi = _mm512_loadu_si512((const void *) (ix + k));
            GGML_ASSERT(_mm512_cmp_epu32_mask(vi, vnb, _MM_CMPINT_NLT) == 0);
            const __m512 b = _mm512_i32gather_ps(_mm512_mullo_epi32(vi, vstr), tb, 4);
            const __m512 m = mask_f16
                ? _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) ((const ggml_fp16_t *) mr + k)))
                : _mm512_loadu_ps((const float *) mr + k);
            _mm512_storeu_ps(buf + (k - k0), _mm512_add_ps(b, m));
        }
#endif
        for (; k < k1; ++k) {
            const int32_t d = ix[k];
            GGML_ASSERT(d >= 0 && d < n_bucket);
            const float m = mask_f16 ? GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t *) mr)[k]) : ((const float *) mr)[k];
            buf[k - k0] = tb[d*tstride] + m;
        }
        ggml_cpu_fp32_to_fp16(buf, out + k0, k1 - k0);
    }
}
