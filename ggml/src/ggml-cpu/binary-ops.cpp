#include <cstring>

#include "binary-ops.h"

#include <atomic>
#include <cstdlib>
#include <type_traits>
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
#include <immintrin.h>
#endif

#if defined(GGML_USE_ACCELERATE)
#include <Accelerate/Accelerate.h>

using vDSP_fn_t = void (*)(const float *, vDSP_Stride, const float *, vDSP_Stride, float *, vDSP_Stride, vDSP_Length);
#endif

static inline float op_add(float a, float b) {
    return a + b;
}

static inline float op_sub(float a, float b) {
    return a - b;
}

static inline float op_mul(float a, float b) {
    return a * b;
}

static inline float op_div(float a, float b) {
    return a / b;
}

template <float (*op)(float, float), typename src0_t, typename src1_t, typename dst_t>
static inline void vec_binary_op_contiguous(const int64_t n, dst_t * z, const src0_t * x, const src1_t * y) {
    constexpr auto src0_to_f32 = type_conversion_table<src0_t>::to_f32;
    constexpr auto src1_to_f32 = type_conversion_table<src1_t>::to_f32;
    constexpr auto f32_to_dst  = type_conversion_table<dst_t >::from_f32;

    for (int i = 0; i < n; i++) {
        z[i] = f32_to_dst(op(src0_to_f32(x[i]), src1_to_f32(y[i])));
    }
}

template <float (*op)(float, float), typename src0_t, typename src1_t, typename dst_t>
static inline void vec_binary_op_non_contiguous(const int64_t n, const int64_t ne10, const int64_t nb10, dst_t * z, const src0_t * x, const src1_t * y, const int64_t i0_off = 0) {
    constexpr auto src0_to_f32 = type_conversion_table<src0_t>::to_f32;
    constexpr auto src1_to_f32 = type_conversion_table<src1_t>::to_f32;
    constexpr auto f32_to_dst  = type_conversion_table<dst_t >::from_f32;

    for (int i = 0; i < n; i++) {
        int i10 = (int)((i + i0_off) % ne10);
        const src1_t * y_ptr = (const src1_t *)((const char *)y + i10*nb10);
        z[i] = f32_to_dst(op(src0_to_f32(x[i]), src1_to_f32(*y_ptr)));
    }
}

// OPT-34: env-gated GGML_CPU_BINARY_SPLAT=1 (default OFF) -- AVX-512 size-1 broadcast F32 binary ops.
static bool ggml_cpu_binary_splat_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_BINARY_SPLAT");
        v = (e == nullptr || strcmp(e, "0") != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
template <float (*op)(float, float)>
static inline void vec_binary_op_splat_f32(const int64_t n, float * z, const float * x, const float s) {
    const __m512 vs = _mm512_set1_ps(s);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512 vx = _mm512_loadu_ps(x + i);
        __m512 vz;
        if constexpr (op == op_add) {
            vz = _mm512_add_ps(vx, vs);
        } else if constexpr (op == op_sub) {
            vz = _mm512_sub_ps(vx, vs);
        } else if constexpr (op == op_mul) {
            vz = _mm512_mul_ps(vx, vs);
        } else {
            vz = _mm512_div_ps(vx, vs);
        }
        _mm512_storeu_ps(z + i, vz);
    }
    for (; i < n; ++i) {
        z[i] = op(x[i], s);
    }
}
#endif


// OPT-154: env-gated GGML_CPU_BINARY_OPS_AVX512=1 (default OFF) -- AVX-512 F16 contiguous binary ops
// (bit-exact vs scalar conversions) + F16/F32 scalar broadcast (ne10 == 1) without per-element modulo.
static bool ggml_cpu_binary_ops_avx512_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_BINARY_OPS_AVX512");
        v = (e == nullptr || strcmp(e, "0") != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
template <float (*op)(float, float)>
static inline __m512 opt154_vop(__m512 a, __m512 b) {
    if constexpr (op == op_add) { return _mm512_add_ps(a, b); }
    else if constexpr (op == op_sub) { return _mm512_sub_ps(a, b); }
    else if constexpr (op == op_mul) { return _mm512_mul_ps(a, b); }
    else { return _mm512_div_ps(a, b); }
}

template <typename T> static inline __m512 opt154_load(const T * p, __mmask16 m);
template <> inline __m512 opt154_load<float>(const float * p, __mmask16 m) { return _mm512_maskz_loadu_ps(m, p); }
template <> inline __m512 opt154_load<ggml_fp16_t>(const ggml_fp16_t * p, __mmask16 m) {
    return _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(m, p));
}
template <typename T> static inline void opt154_store(T * p, __m512 v, __mmask16 m);
template <> inline void opt154_store<float>(float * p, __m512 v, __mmask16 m) { _mm512_mask_storeu_ps(p, m, v); }
template <> inline void opt154_store<ggml_fp16_t>(ggml_fp16_t * p, __m512 v, __mmask16 m) {
    // RNE matches the scalar path; scalar GGML_CPU_FP32_TO_FP16 on x86 is the portable
    // ggml_compute_fp32_to_fp16, which canonicalizes NaN to sign|0x7E00 -- do the same.
    const __m256i   h   = _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __mmask16 nan = _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q);
    const __m256i   qn  = _mm512_cvtepi32_epi16(_mm512_or_si512(
                              _mm512_and_si512(_mm512_srli_epi32(_mm512_castps_si512(v), 16), _mm512_set1_epi32(0x8000)),
                              _mm512_set1_epi32(0x7E00)));
    _mm256_mask_storeu_epi16(p, m, _mm256_mask_blend_epi16(nan, h, qn));
}
// z[i] = op(x[i], y[i]) (or op(x[i], *y) when y_splat)
template <float (*op)(float, float), typename T>
static inline void opt154_vec(const int64_t n, T * z, const T * x, const T * y, const bool y_splat) {
    const __m512 vs = y_splat ? opt154_load<T>(y, 1) : _mm512_setzero_ps();
    const __m512 vsb = _mm512_permutexvar_ps(_mm512_setzero_si512(), vs);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512 b = y_splat ? vsb : opt154_load<T>(y + i, 0xFFFF);
        opt154_store<T>(z + i, opt154_vop<op>(opt154_load<T>(x + i, 0xFFFF), b), 0xFFFF);
    }
    if (i < n) {
        const __mmask16 m = (__mmask16) ((1u << (n - i)) - 1);
        const __m512 b = y_splat ? vsb : opt154_load<T>(y + i, m);
        opt154_store<T>(z + i, opt154_vop<op>(opt154_load<T>(x + i, m), b), m);
    }
}
#endif

// OPT-273: env-gated GGML_CPU_BINARY_BCAST_AVX512=1 (default OFF) -- AVX-512 BF16 binary ops
// (bf16.bf16->bf16, bf16.f32->bf16, bf16.f32->f32) scalar broadcast (ne10 == 1); bit-exact
// vs scalar GGML_FP32_TO_BF16 (RNE, NaN -> quiet (u>>16)|64).
static bool ggml_cpu_binary_bcast_avx512_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_BINARY_BCAST_AVX512");
        v = (e == nullptr || strcmp(e, "0") != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
template <typename T> static inline __m512 opt273_load(const T * p, __mmask16 m);
template <> inline __m512 opt273_load<float>(const float * p, __mmask16 m) { return _mm512_maskz_loadu_ps(m, p); }
template <> inline __m512 opt273_load<ggml_bf16_t>(const ggml_bf16_t * p, __mmask16 m) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(m, p)), 16));
}
template <typename T> static inline void opt273_store(T * p, __m512 v, __mmask16 m);
template <> inline void opt273_store<float>(float * p, __m512 v, __mmask16 m) { _mm512_mask_storeu_ps(p, m, v); }
template <> inline void opt273_store<ggml_bf16_t>(ggml_bf16_t * p, __m512 v, __mmask16 m) {
    const __m512i u   = _mm512_castps_si512(v);
    const __m512i rne = _mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(u, _mm512_set1_epi32(0x7fff)),
                            _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1))), 16);
    const __m512i qn  = _mm512_or_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(64));
    const __mmask16 nan = _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q);
    _mm256_mask_storeu_epi16(p, m, _mm512_cvtepi32_epi16(_mm512_mask_blend_epi32(nan, rne, qn)));
}
template <float (*op)(float, float), typename src0_t, typename src1_t, typename dst_t>
static inline void opt273_vec(const int64_t n, dst_t * z, const src0_t * x, const src1_t * y, const bool y_splat) {
    const __m512 vsb = _mm512_set1_ps(y_splat ? type_conversion_table<src1_t>::to_f32(*y) : 0.0f);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512 b = y_splat ? vsb : opt273_load<src1_t>(y + i, 0xFFFF);
        opt273_store<dst_t>(z + i, opt154_vop<op>(opt273_load<src0_t>(x + i, 0xFFFF), b), 0xFFFF);
    }
    if (i < n) {
        const __mmask16 m = (__mmask16) ((1u << (n - i)) - 1);
        const __m512 b = y_splat ? vsb : opt273_load<src1_t>(y + i, m);
        const __m512 a = opt273_load<src0_t>(x + i, m);
        if constexpr (op == op_div) {
            opt273_store<dst_t>(z + i, _mm512_maskz_div_ps(m, a, b), m);
        } else {
            opt273_store<dst_t>(z + i, opt154_vop<op>(a, b), m);
        }
    }
}
#endif

template <float (*op)(float, float), typename src0_t, typename src1_t, typename dst_t>
static void apply_binary_op(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_can_repeat(src1, src0) && ggml_are_same_shape(src0, dst));

    GGML_TENSOR_BINARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(dst_t));
    GGML_ASSERT(nb00 == sizeof(src0_t));

    // INF-70 SYNC-10: split over (row, column-chunk), not rows alone -- at batch 1
    // nr == 1 and a row-only split leaves every element on thread 0.
    const int64_t nrows = ggml_nrows(src0);
    const ggml_rowcol_split split = get_rowcol_split(params, nrows, ne0, MAX(sizeof(dst_t), sizeof(src0_t)));
    const bool is_src1_contiguous_rows = ggml_is_contiguous_rows(src1);

#ifdef GGML_USE_ACCELERATE
    vDSP_fn_t vDSP_op = nullptr;
    // TODO - avoid the f32-only check using type 'trait' lookup tables and row-based src-to-float conversion functions
    if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        if (op == op_add) {
            vDSP_op = vDSP_vadd;
        } else if (op == op_sub) {
            vDSP_op = vDSP_vsub;
        } else if (op == op_mul) {
            vDSP_op = vDSP_vmul;
        } else if (op == op_div) {
            vDSP_op = vDSP_vdiv;
        }
    }
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    constexpr bool splat_types = std::is_same_v<src0_t, float> && std::is_same_v<src1_t, float> && std::is_same_v<dst_t, float>;
    const bool dst_src1_overlap =
        (const char *) dst->data  < (const char *) src1->data + ggml_nbytes(src1) &&
        (const char *) src1->data < (const char *) dst->data  + ggml_nbytes(dst);
    const bool use_splat = splat_types && ne10 == 1 && !dst_src1_overlap && ggml_cpu_binary_splat_enabled();
    constexpr bool opt154_types = std::is_same_v<src0_t, src1_t> && std::is_same_v<src0_t, dst_t> &&
                                  (std::is_same_v<dst_t, float> || std::is_same_v<dst_t, ggml_fp16_t>);
    // src1 overlapping dst: keep scalar order semantics (only exact same-shape aliasing is elementwise-safe).
    const bool opt154_alias_ok = !dst_src1_overlap || (src1->data == dst->data && ggml_are_same_shape(src1, dst) &&
                                                      ggml_is_contiguous_rows(src1) && nb11 == nb1 && nb12 == nb2 && nb13 == nb3);
    const bool use_opt154 = opt154_types && !params->use_ref && is_src1_contiguous_rows && opt154_alias_ok &&
                            (ne10 == 1 || std::is_same_v<dst_t, ggml_fp16_t>) &&
                            ggml_cpu_binary_ops_avx512_enabled();
    constexpr bool opt273_types = std::is_same_v<src0_t, ggml_bf16_t> &&
                                  (std::is_same_v<src1_t, ggml_bf16_t> || std::is_same_v<src1_t, float>) &&
                                  (std::is_same_v<dst_t, ggml_bf16_t> || std::is_same_v<dst_t, float>) &&
                                  !(std::is_same_v<src1_t, ggml_bf16_t> && std::is_same_v<dst_t, float>);
    const bool dst_src0_overlap =
        (const char *) dst->data  < (const char *) src0->data + ggml_nbytes(src0) &&
        (const char *) src0->data < (const char *) dst->data  + ggml_nbytes(dst);
    // only exact same-shape aliasing of src1 with dst is elementwise-safe
    const bool use_opt273 = opt273_types && !params->use_ref && ne10 == 1 && opt154_alias_ok &&
                            (sizeof(dst_t) == sizeof(src0_t) || !dst_src0_overlap) &&
                            ggml_cpu_binary_bcast_avx512_enabled();
#endif

    for (int64_t t = split.t0; t < split.t1; ++t) {
        int64_t ir, gc0, gc1;
        split.unpack(t, ne0, ir, gc0, gc1);
        if (gc0 >= gc1) {
            continue;
        }

        const int64_t i03 = ir/(ne02*ne01);
        const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
        const int64_t i01 = (ir - i03*ne02*ne01 - i02*ne01);

        const int64_t i13 = i03 % ne13;
        const int64_t i12 = i02 % ne12;
        const int64_t i11 = i01 % ne11;

        dst_t        * dst_ptr  = (dst_t  *)       ((char *)       dst->data  + i03*nb3  + i02*nb2  + i01*nb1 );
        const src0_t * src0_ptr = (const src0_t *) ((const char *) src0->data + i03*nb03 + i02*nb02 + i01*nb01);
        const src1_t * src1_ptr = (const src1_t *) ((const char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11);

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
        if constexpr (splat_types) {
            if (use_splat) {
                // ne10 == 1: every element of the row uses the same src1 scalar.
                vec_binary_op_splat_f32<op>(gc1 - gc0, dst_ptr + gc0, src0_ptr + gc0, *src1_ptr);
                continue;
            }
        }
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
        if constexpr (opt154_types) {
            if (use_opt154) {
                if (ne10 == 1) {
                    opt154_vec<op, dst_t>(gc1 - gc0, dst_ptr + gc0, src0_ptr + gc0, (const dst_t *) src1_ptr, true);
                } else {
                    for (int64_t r = gc0/ne10, r_last = (gc1 - 1)/ne10; r <= r_last; ++r) {
                        const int64_t c0 = MAX(gc0, r*ne10) - r*ne10;
                        const int64_t c1 = MIN(gc1, (r + 1)*ne10) - r*ne10;
                        opt154_vec<op, dst_t>(c1 - c0, dst_ptr + r*ne10 + c0, src0_ptr + r*ne10 + c0, (const dst_t *) src1_ptr + c0, false);
                    }
                }
                continue;
            }
        }
        if constexpr (opt273_types) {
            if (use_opt273) {
                // ne10 == 1: whole row uses one src1 scalar (contiguous BF16 is already auto-vectorized, ~1.1x only)
                opt273_vec<op>(gc1 - gc0, dst_ptr + gc0, src0_ptr + gc0, src1_ptr, true);
                continue;
            }
        }
#endif
        if (is_src1_contiguous_rows) {
            // src1 is broadcastable across src0 and dst in i1, i2, i3.
            // The row is nr0 = ne00/ne10 consecutive copies of the src1 row; the column
            // chunk [gc0,gc1) may straddle several of them, so walk the intersection.
            const int64_t r_first = gc0/ne10;
            const int64_t r_last  = (gc1 - 1)/ne10;

            for (int64_t r = r_first; r <= r_last; ++r) {
                const int64_t c0 = MAX(gc0, r*ne10) - r*ne10;      // within the src1 row
                const int64_t c1 = MIN(gc1, (r + 1)*ne10) - r*ne10;
                const int64_t n  = c1 - c0;
#ifdef GGML_USE_ACCELERATE
                if constexpr (std::is_same_v<src0_t, float> && std::is_same_v<src1_t, float> && std::is_same_v<dst_t, float>) {
                    if (vDSP_op != nullptr) {
                        vDSP_op(src1_ptr + c0, 1, src0_ptr + r*ne10 + c0, 1, dst_ptr + r*ne10 + c0, 1, n);
                        continue;
                    }
                }
#endif
                vec_binary_op_contiguous<op>(n, dst_ptr + r*ne10 + c0, src0_ptr + r*ne10 + c0, src1_ptr + c0);
            }
        } else {
            vec_binary_op_non_contiguous<op>(gc1 - gc0, ne10, nb10, dst_ptr + gc0, src0_ptr + gc0, src1_ptr, gc0);
        }
    }
}

// TODO: Use the 'traits' lookup table (for type conversion fns), instead of a mass of 'if' conditions with long templates
template <float (*op)(float, float)>
static void binary_op(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    /*  */ if (src0->type == GGML_TYPE_F32  && src1->type == GGML_TYPE_F32  && dst->type == GGML_TYPE_F32) { // all f32
        apply_binary_op<op, float, float, float>(params, dst);
    } else if (src0->type == GGML_TYPE_F16  && src1->type == GGML_TYPE_F16  && dst->type == GGML_TYPE_F16) { // all f16
        apply_binary_op<op, ggml_fp16_t, ggml_fp16_t, ggml_fp16_t>(params, dst);
    } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16) { // all bf16
        apply_binary_op<op, ggml_bf16_t, ggml_bf16_t, ggml_bf16_t>(params, dst);
    } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F32  && dst->type == GGML_TYPE_BF16) {
        apply_binary_op<op, ggml_bf16_t, float, ggml_bf16_t>(params, dst);
    } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F32  && dst->type == GGML_TYPE_F32) {
        apply_binary_op<op, ggml_bf16_t, float, float>(params, dst);
    } else if (src0->type == GGML_TYPE_F16  && src1->type == GGML_TYPE_F32  && dst->type == GGML_TYPE_F16) {
        apply_binary_op<op, ggml_fp16_t, float, ggml_fp16_t>(params, dst);
    } else if (src0->type == GGML_TYPE_F16  && src1->type == GGML_TYPE_F32  && dst->type == GGML_TYPE_F32) {
        apply_binary_op<op, ggml_fp16_t, float, float>(params, dst);
    } else {
        GGML_ABORT("%s: unsupported types: dst: %s, src0: %s, src1: %s\n", __func__,
            ggml_type_name(dst->type), ggml_type_name(src0->type), ggml_type_name(src1->type));
    }
}

void ggml_compute_forward_add_non_quantized(const ggml_compute_params * params, ggml_tensor * dst) {
    binary_op<op_add>(params, dst);
}

void ggml_compute_forward_sub(const ggml_compute_params * params, ggml_tensor * dst) {
    binary_op<op_sub>(params, dst);
}

void ggml_compute_forward_mul(const ggml_compute_params * params, ggml_tensor * dst) {
    binary_op<op_mul>(params, dst);
}

void ggml_compute_forward_div(const ggml_compute_params * params, ggml_tensor * dst) {
    binary_op<op_div>(params, dst);
}
