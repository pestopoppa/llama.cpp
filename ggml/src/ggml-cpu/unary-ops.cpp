#include <cstring>

#include "unary-ops.h"
#include "vec.h"
#include "opt168-avx512.h"

#include <atomic>
#include <cstdlib>
#include <cmath>

static inline float op_abs(float x) {
    return fabsf(x);
}

static inline float op_sgn(float x) {
    return (x > 0.f) ? 1.f : ((x < 0.f) ? -1.f : 0.f);
}

static inline float op_neg(float x) {
    return -x;
}

static inline float op_step(float x) {
    return (x > 0.f) ? 1.f : 0.f;
}

static inline float op_tanh(float x) {
    return tanhf(x);
}

static inline float op_elu(float x) {
    return (x > 0.f) ? x : expm1f(x);
}

static inline float op_relu(float x) {
    return (x > 0.f) ? x : 0.f;
}

static inline float op_sigmoid(float x) {
    return 1.f / (1.f + expf(-x));
}

static inline float op_hardsigmoid(float x) {
    return fminf(1.0f, fmaxf(0.0f, (x + 3.0f) / 6.0f));
}

static inline float op_exp(float x) {
    return expf(x);
}

static inline float op_hardswish(float x) {
    return x * fminf(1.0f, fmaxf(0.0f, (x + 3.0f) / 6.0f));
}

static inline float op_sqr(float x) {
    return x * x;
}

static inline float op_sqrt(float x) {
    return sqrtf(x);
}

static inline float op_xielu(float x, float alpha_n, float alpha_p, float beta, float eps) {
    if (x > 0.0f) {
        return alpha_p * x * x + beta * x;
    } else {
        const float min_x_eps = fminf(x, eps);
        return (expm1f(min_x_eps) - x) * alpha_n + beta * x;
    }
}

static inline float op_sin(float x) {
    return sinf(x);
}

static inline float op_cos(float x) {
    return cosf(x);
}

static inline float op_log(float x) {
    return logf(x);
}

static inline float op_expm1(float x) {
    return expf(x) - 1.0f;
}

static inline float op_softplus(float x) {
    return (x > 20.0f) ? x : logf(1.0f + expf(x));
}

static inline float op_floor(float x) {
    return floorf(x);
}

static inline float op_ceil(float x) {
    return ceilf(x);
}

static inline float op_round(float x) {
    return roundf(x);
}

static inline float op_trunc(float x) {
    return truncf(x);
}

template <float (*op)(float), typename src0_t, typename dst_t>
static inline void vec_unary_op(int64_t n, dst_t * y, const src0_t * x) {
    constexpr auto src0_to_f32 = type_conversion_table<src0_t>::to_f32;
    constexpr auto f32_to_dst  = type_conversion_table<dst_t >::from_f32;

    for (int i = 0; i < n; i++) {
        y[i] = f32_to_dst(op(src0_to_f32(x[i])));
    }
}

template <float (*op)(float), typename src0_t, typename dst_t>
static void apply_unary_op(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_is_contiguous_rows(src0) && ggml_is_contiguous_rows(dst) && ggml_are_same_shape(src0, dst));

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(dst_t));
    GGML_ASSERT(nb00 == sizeof(src0_t));

    // INF-70 SYNC-10: split over (row, column-chunk), not rows alone -- at batch 1
    // nr == 1 and a row-only split leaves every element on thread 0.
    const int64_t nrows = ggml_nrows(src0);
    const ggml_rowcol_split split = get_rowcol_split(params, nrows, ne0, MAX(sizeof(dst_t), sizeof(src0_t)));

    for (int64_t t = split.t0; t < split.t1; ++t) {
        int64_t ir, c0, c1;
        split.unpack(t, ne0, ir, c0, c1);
        if (c0 >= c1) {
            continue;
        }

        const int64_t i03 = ir/(ne02*ne01);
        const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
        const int64_t i01 = (ir - i03*ne02*ne01 - i02*ne01);

        dst_t        * dst_ptr  = (dst_t  *)       ((char *)       dst->data  + i03*nb3  + i02*nb2  + i01*nb1 );
        const src0_t * src0_ptr = (const src0_t *) ((const char *) src0->data + i03*nb03 + i02*nb02 + i01*nb01);

        vec_unary_op<op>(c1 - c0, dst_ptr + c0, src0_ptr + c0);
    }
}

// TODO: Use the 'traits' lookup table (for type conversion fns), instead of a mass of 'if' conditions with long templates
template <float (*op)(float)>
static void unary_op(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    /*  */ if (src0->type == GGML_TYPE_F32  && dst->type == GGML_TYPE_F32) { // all f32
        apply_unary_op<op, float, float>(params, dst);
    } else if (src0->type == GGML_TYPE_F16  && dst->type == GGML_TYPE_F16) { // all f16
        apply_unary_op<op, ggml_fp16_t, ggml_fp16_t>(params, dst);
    } else if (src0->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16) { // all bf16
        apply_unary_op<op, ggml_bf16_t, ggml_bf16_t>(params, dst);
    } else if (src0->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_F32) {
        apply_unary_op<op, ggml_bf16_t, float>(params, dst);
    } else if (src0->type == GGML_TYPE_F16  && dst->type == GGML_TYPE_F32) {
        apply_unary_op<op, ggml_fp16_t, float>(params, dst);
    } else {
        fprintf(stderr, "%s: unsupported types: dst: %s, src0: %s\n", __func__,
            ggml_type_name(dst->type), ggml_type_name(src0->type));
        GGML_ABORT("fatal error");
    }
}

template <float (*op)(float, ggml_tensor *)>
static void unary_op_params(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    /*  */ if (src0->type == GGML_TYPE_F32  && dst->type == GGML_TYPE_F32) { // all f32
        apply_unary_op<op, float, float>(params, dst);
    } else if (src0->type == GGML_TYPE_F16  && dst->type == GGML_TYPE_F16) { // all f16
        apply_unary_op<op, ggml_fp16_t, ggml_fp16_t>(params, dst);
    } else if (src0->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16) { // all bf16
        apply_unary_op<op, ggml_bf16_t, ggml_bf16_t>(params, dst);
    } else if (src0->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_F32) {
        apply_unary_op<op, ggml_bf16_t, float>(params, dst);
    } else if (src0->type == GGML_TYPE_F16  && dst->type == GGML_TYPE_F32) {
        apply_unary_op<op, ggml_fp16_t, float>(params, dst);
    } else {
        fprintf(stderr, "%s: unsupported types: dst: %s, src0: %s\n", __func__,
            ggml_type_name(dst->type), ggml_type_name(src0->type));
        GGML_ABORT("fatal error");
    }
}

// Extend vec_unary_op to support functors
template <typename Op, typename src0_t, typename dst_t>
static inline void vec_unary_op_functor(int64_t n, dst_t * y, const src0_t * x, Op op) {
    constexpr auto src0_to_f32 = type_conversion_table<src0_t>::to_f32;
    constexpr auto f32_to_dst  = type_conversion_table<dst_t >::from_f32;

    for (int i = 0; i < n; i++) {
        y[i] = f32_to_dst(op(src0_to_f32(x[i])));
    }
}

// Extend apply_unary_op to support functors
template <typename Op, typename src0_t, typename dst_t>
static void apply_unary_op_functor(const ggml_compute_params * params, ggml_tensor * dst, Op op) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_is_contiguous_1(src0) && ggml_is_contiguous_1(dst) && ggml_are_same_shape(src0, dst));

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(dst_t));
    GGML_ASSERT(nb00 == sizeof(src0_t));

    // INF-70 SYNC-10: see apply_unary_op above.
    const int64_t nrows = ggml_nrows(src0);
    const ggml_rowcol_split split = get_rowcol_split(params, nrows, ne0, MAX(sizeof(dst_t), sizeof(src0_t)));

    for (int64_t t = split.t0; t < split.t1; ++t) {
        int64_t ir, c0, c1;
        split.unpack(t, ne0, ir, c0, c1);
        if (c0 >= c1) {
            continue;
        }

        const int64_t i03 = ir/(ne02*ne01);
        const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
        const int64_t i01 = (ir - i03*ne02*ne01 - i02*ne01);

        dst_t        * dst_ptr  = (dst_t  *)       ((char *)       dst->data  + i03*nb3  + i02*nb2  + i01*nb1 );
        const src0_t * src0_ptr = (const src0_t *) ((const char *) src0->data + i03*nb03 + i02*nb02 + i01*nb01);

        vec_unary_op_functor(c1 - c0, dst_ptr + c0, src0_ptr + c0, op);
    }
}

// Generic dispatcher for functors
template <typename Op>
static void unary_op_functor(const ggml_compute_params * params, ggml_tensor * dst, Op op) {
    const ggml_tensor * src0 = dst->src[0];

    /*  */ if (src0->type == GGML_TYPE_F32  && dst->type == GGML_TYPE_F32) { // all f32
        apply_unary_op_functor<Op, float, float>(params, dst, op);
    } else if (src0->type == GGML_TYPE_F16  && dst->type == GGML_TYPE_F16) { // all f16
        apply_unary_op_functor<Op, ggml_fp16_t, ggml_fp16_t>(params, dst, op);
    } else if (src0->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16) { // all bf16
        apply_unary_op_functor<Op, ggml_bf16_t, ggml_bf16_t>(params, dst, op);
    } else if (src0->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_F32) {
        apply_unary_op_functor<Op, ggml_bf16_t, float>(params, dst, op);
    } else if (src0->type == GGML_TYPE_F16  && dst->type == GGML_TYPE_F32) {
        apply_unary_op_functor<Op, ggml_fp16_t, float>(params, dst, op);
    } else {
        fprintf(stderr, "%s: unsupported types: dst: %s, src0: %s\n", __func__,
            ggml_type_name(dst->type), ggml_type_name(src0->type));
        GGML_ABORT("fatal error");
    }
}


void ggml_compute_forward_relu(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_relu>(params, dst);
}

// INF-70 SYNC-10: same (row, column-chunk) enumeration as apply_unary_op, but the inner
// loop is a whole-row SIMD kernel instead of a per-element functor.
template <void (*rowfn)(const int, float *, const float *)>
static void apply_unary_op_rowfn(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_is_contiguous_rows(src0) && ggml_is_contiguous_rows(dst) && ggml_are_same_shape(src0, dst));

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(float));
    GGML_ASSERT(nb00 == sizeof(float));

    const int64_t nrows = ggml_nrows(src0);
    const ggml_rowcol_split split = get_rowcol_split(params, nrows, ne0, sizeof(float));

    for (int64_t t = split.t0; t < split.t1; ++t) {
        int64_t ir, c0, c1;
        split.unpack(t, ne0, ir, c0, c1);
        if (c0 >= c1) {
            continue;
        }

        const int64_t i03 = ir/(ne02*ne01);
        const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
        const int64_t i01 = (ir - i03*ne02*ne01 - i02*ne01);

        float       * dst_ptr  = (float *)       ((char *)       dst->data  + i03*nb3  + i02*nb2  + i01*nb1 );
        const float * src0_ptr = (const float *) ((const char *) src0->data + i03*nb03 + i02*nb02 + i01*nb01);

        rowfn((int) (c1 - c0), dst_ptr + c0, src0_ptr + c0);
    }
}

// OPT-139: env-gated GGML_CPU_SOFTPLUS_LOG_AVX512=1 (default OFF) AVX-512 F32 SOFTPLUS / LOG / ELU.
// logf: getexp/getmant split, mantissa folded to [sqrt(.5), sqrt(2)), Cephes minimax poly (~1 ulp);
// exact 0 -> -inf, <0 -> NaN, +inf -> +inf, NaN -> NaN. SOFTPLUS: x>20 -> x, x<-88 -> 0, else log(1+exp(x)).
// ELU: x>0 -> x, |x|<1e-2 Taylor x*(1+x*(0.5+x/6)) (no cancellation), else exp(x)-1. Elementwise, in-place safe.
static bool ggml_cpu_softplus_log_avx512_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_SOFTPLUS_LOG_AVX512");
        v = (e == nullptr || strcmp(e, "0") != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    return v != 0;
#else
    return false;
#endif
}

#if defined(__AVX512F__) && defined(__AVX512DQ__)
inline static __m512 ggml_v_logf_opt139(__m512 x) {
    __m512 e = _mm512_getexp_ps(x);
    __m512 m = _mm512_getmant_ps(x, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_zero);
    const __mmask16 big = _mm512_cmp_ps_mask(m, _mm512_set1_ps(1.41421356237f), _CMP_GT_OQ);
    m = _mm512_mask_mul_ps(m, big, m, _mm512_set1_ps(0.5f));
    e = _mm512_mask_add_ps(e, big, e, _mm512_set1_ps(1.0f));
    const __m512 f = _mm512_sub_ps(m, _mm512_set1_ps(1.0f));
    const __m512 z = _mm512_mul_ps(f, f);
    __m512 p = _mm512_set1_ps(7.0376836292E-2f);
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(-1.1514610310E-1f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps( 1.1676998740E-1f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(-1.2420140846E-1f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps( 1.4249322787E-1f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(-1.6668057665E-1f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps( 2.0000714765E-1f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(-2.4999993993E-1f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps( 3.3333331174E-1f));
    __m512 y = _mm512_mul_ps(_mm512_mul_ps(p, f), z);
    y = _mm512_fmadd_ps(e, _mm512_set1_ps(-2.12194440e-4f), y);
    y = _mm512_fmadd_ps(z, _mm512_set1_ps(-0.5f), y);
    __m512 r = _mm512_add_ps(f, y);
    r = _mm512_fmadd_ps(e, _mm512_set1_ps(0.693359375f), r);
    const __m512 zero = _mm512_setzero_ps();
    r = _mm512_mask_mov_ps(r, _mm512_cmp_ps_mask(x, zero, _CMP_EQ_OQ), _mm512_set1_ps(-INFINITY));
    r = _mm512_mask_mov_ps(r, _mm512_cmp_ps_mask(x, _mm512_set1_ps(INFINITY), _CMP_EQ_OQ), x);
    r = _mm512_mask_mov_ps(r, _mm512_cmp_ps_mask(x, zero, _CMP_LT_OQ), _mm512_set1_ps(NAN));
    r = _mm512_mask_mov_ps(r, _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q), x);
    return r;
}
#endif

static void ggml_vec_log_f32_opt139(const int n, float * y, const float * x) {
    int i = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    for (; i <= n - 16; i += 16) {
        _mm512_storeu_ps(y + i, ggml_v_logf_opt139(_mm512_loadu_ps(x + i)));
    }
    if (i < n) {
        const __mmask16 k = (__mmask16) ((1u << (n - i)) - 1);
        _mm512_mask_storeu_ps(y + i, k, ggml_v_logf_opt139(_mm512_mask_loadu_ps(_mm512_set1_ps(1.0f), k, x + i)));
        i = n;
    }
#endif
    for (; i < n; ++i) {
        y[i] = op_log(x[i]);
    }
}

#if defined(__AVX512F__) && defined(__AVX512DQ__)
inline static __m512 ggml_v_softplus_opt139(__m512 vx) {
    const __m512 r = ggml_v_logf_opt139(_mm512_add_ps(_mm512_set1_ps(1.0f), ggml_v_expf(vx)));
    __m512 o = _mm512_mask_mov_ps(r, _mm512_cmp_ps_mask(vx, _mm512_set1_ps(-88.0f), _CMP_LT_OQ), _mm512_setzero_ps());
    o = _mm512_mask_mov_ps(o, _mm512_cmp_ps_mask(vx, _mm512_set1_ps(20.0f), _CMP_GT_OQ), vx);
    return _mm512_mask_mov_ps(o, _mm512_cmp_ps_mask(vx, vx, _CMP_UNORD_Q), vx);
}

inline static __m512 ggml_v_elu_opt139(__m512 vx) {
    const __m512 em1 = _mm512_sub_ps(ggml_v_expf(vx), _mm512_set1_ps(1.0f));
    const __m512 t = _mm512_mul_ps(vx, _mm512_fmadd_ps(vx,
        _mm512_fmadd_ps(vx, _mm512_set1_ps(1.0f/6.0f), _mm512_set1_ps(0.5f)), _mm512_set1_ps(1.0f)));
    const __mmask16 tiny = _mm512_cmp_ps_mask(_mm512_abs_ps(vx), _mm512_set1_ps(1e-2f), _CMP_LT_OQ);
    __m512 o = _mm512_mask_mov_ps(em1, tiny, t);
    o = _mm512_mask_mov_ps(o, _mm512_cmp_ps_mask(vx, _mm512_setzero_ps(), _CMP_GT_OQ), vx);
    o = _mm512_mask_mov_ps(o, _mm512_cmp_ps_mask(vx, _mm512_set1_ps(-INFINITY), _CMP_EQ_OQ), _mm512_set1_ps(-1.0f));
    return _mm512_mask_mov_ps(o, _mm512_cmp_ps_mask(vx, vx, _CMP_UNORD_Q), vx);
}
#endif

static void ggml_vec_softplus_f32_opt139(const int n, float * y, const float * x) {
    int i = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    for (; i <= n - 16; i += 16) {
        _mm512_storeu_ps(y + i, ggml_v_softplus_opt139(_mm512_loadu_ps(x + i)));
    }
    if (i < n) {
        const __mmask16 k = (__mmask16) ((1u << (n - i)) - 1);
        _mm512_mask_storeu_ps(y + i, k, ggml_v_softplus_opt139(_mm512_maskz_loadu_ps(k, x + i)));
        i = n;
    }
#endif
    for (; i < n; ++i) {
        y[i] = op_softplus(x[i]);
    }
}

static void ggml_vec_elu_f32_opt139(const int n, float * y, const float * x) {
    int i = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    for (; i <= n - 16; i += 16) {
        _mm512_storeu_ps(y + i, ggml_v_elu_opt139(_mm512_loadu_ps(x + i)));
    }
    if (i < n) {
        const __mmask16 k = (__mmask16) ((1u << (n - i)) - 1);
        _mm512_mask_storeu_ps(y + i, k, ggml_v_elu_opt139(_mm512_maskz_loadu_ps(k, x + i)));
        i = n;
    }
#endif
    for (; i < n; ++i) {
        y[i] = op_elu(x[i]);
    }
}

static bool ggml_opt139_eligible(const ggml_compute_params * params, const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    return !params->use_ref && ggml_cpu_softplus_log_avx512_enabled() && src0->type == GGML_TYPE_F32 &&
           dst->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(src0) && ggml_is_contiguous_rows(dst) &&
           ggml_are_same_shape(src0, dst);
}

void ggml_compute_forward_elu(const ggml_compute_params * params, ggml_tensor * dst) {
    if (ggml_opt139_eligible(params, dst)) {
        apply_unary_op_rowfn<ggml_vec_elu_f32_opt139>(params, dst);
        return;
    }
    unary_op<op_elu>(params, dst);
}

// OPT-105: env-gated GGML_CPU_GELU_ERF_SIGMOID_AVX512=1 (default OFF) AVX-512 GELU_ERF and SIGMOID (F32).
// GELU_ERF: x*Phi(x) with Phi via erfc rational/exp approximation (rel err ~1.2e-7), |x|>10 clamped
// (x>0 -> x, x<0 -> 0); +inf -> +inf, -inf -> NaN (matches scalar), NaN propagates. SIGMOID: 1/(1+exp(-x)) with ggml_v_expf.
// Elementwise (load-then-store per lane) so in-place dst==src0 is safe.
bool ggml_cpu_gelu_erf_sigmoid_avx512_enabled(void) {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_GELU_ERF_SIGMOID_AVX512");
        v = (e && atoi(e) != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    return v != 0;
#else
    return false;
#endif
}

#if defined(__AVX512F__) && defined(__AVX512DQ__)
static inline __m512 ggml_v_gelu_erf_opt105(const __m512 vx) {
    const __m512 vrs2 = _mm512_set1_ps(0.70710678118654752f), vhalf = _mm512_set1_ps(0.5f);
    const __m512 vone = _mm512_set1_ps(1.0f), vzero = _mm512_setzero_ps(), vbig = _mm512_set1_ps(10.0f);
    const __m512 ax = _mm512_abs_ps(vx);
    const __mmask16 big = _mm512_cmp_ps_mask(ax, vbig, _CMP_GT_OQ);
    const __m512 z  = _mm512_mul_ps(_mm512_min_ps(ax, vbig), vrs2);
    const __m512 t  = _mm512_div_ps(vone, _mm512_fmadd_ps(vhalf, z, vone));
    __m512 p = _mm512_set1_ps(0.17087277f);
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(-0.82215223f));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(1.48851587f));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(-1.13520398f));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(0.27886807f));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(-0.18628806f));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(0.09678418f));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(0.37409196f));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(1.00002368f));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(-1.26551223f));
    p = _mm512_fnmadd_ps(z, z, p);                       // -z*z + poly
    const __m512 h = _mm512_mul_ps(vhalf, _mm512_mul_ps(t, ggml_v_expf(p))); // Phi(-|x|)
    const __m512 xh = _mm512_mul_ps(vx, h);
    const __mmask16 pos = _mm512_cmp_ps_mask(vx, vzero, _CMP_GT_OQ);
    __m512 r = _mm512_mask_blend_ps(pos, xh, _mm512_sub_ps(vx, xh));
    r = _mm512_mask_blend_ps(big, r, _mm512_maskz_mov_ps(pos, vx));
    // match scalar: -inf * (1 + erff(-inf)) = -inf * 0 = NaN
    r = _mm512_mask_mov_ps(r, _mm512_cmp_ps_mask(vx, _mm512_set1_ps(-INFINITY), _CMP_EQ_OQ), _mm512_set1_ps(NAN));
    return r;
}
#endif

void ggml_vec_gelu_erf_f32_opt105(const int n, float * y, const float * x) {
    int i = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(y + i, ggml_v_gelu_erf_opt105(_mm512_loadu_ps(x + i)));
    }
#endif
    for (; i < n; ++i) {
        const float xi = x[i];
        y[i] = 0.5f*xi*(1.0f + erff(xi*0.70710678118654752f));
    }
}

void ggml_vec_sigmoid_f32_opt105(const int n, float * y, const float * x) {
    int i = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    const __m512 vone = _mm512_set1_ps(1.0f), vzero = _mm512_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        const __m512 vx = _mm512_loadu_ps(x + i);
        const __m512 e = ggml_v_expf(_mm512_sub_ps(vzero, vx));
        _mm512_storeu_ps(y + i, _mm512_div_ps(vone, _mm512_add_ps(vone, e)));
    }
#endif
    for (; i < n; ++i) {
        y[i] = 1.f / (1.f + expf(-x[i]));
    }
}

// OPT-162: one contiguous F32 sigmoid row through the SAME implementation ggml_compute_forward_sigmoid
// selects for a contiguous same-shape F32 node (OPT-105 AVX-512 > GGML_VEC_SIGMOID > scalar libm).
void ggml_cpu_sigmoid_row_f32(const int n, float * y, const float * x) {
    if (ggml_cpu_gelu_erf_sigmoid_avx512_enabled()) {
        ggml_vec_sigmoid_f32_opt105(n, y, x);
        return;
    }
    if (ggml_vec_sigmoid_enabled()) {
        ggml_vec_sigmoid_f32(n, y, x);
        return;
    }
    for (int i = 0; i < n; ++i) {
        y[i] = op_sigmoid(x[i]);
    }
}

void ggml_compute_forward_sigmoid(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    if (!params->use_ref && ggml_cpu_gelu_erf_sigmoid_avx512_enabled() && src0->type == GGML_TYPE_F32 &&
            dst->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(src0) && ggml_is_contiguous_rows(dst) &&
            ggml_are_same_shape(src0, dst)) {
        apply_unary_op_rowfn<ggml_vec_sigmoid_f32_opt105>(params, dst);
        return;
    }

    if (ggml_vec_sigmoid_enabled() && src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        apply_unary_op_rowfn<ggml_vec_sigmoid_f32>(params, dst);
        return;
    }

    unary_op<op_sigmoid>(params, dst);
}

#if defined(__AVX512F__) && defined(__AVX512DQ__)
static bool ggml_cpu_tanh_avx512_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_TANH_AVX512");
        v = (e == nullptr || strcmp(e, "0") != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

static void ggml_vec_tanh_f32_avx512(const int n, float * y, const float * x) {
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 sign = _mm512_set1_ps(-0.0f);
    const __m512 nine = _mm512_set1_ps(9.0f);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512 vx = _mm512_loadu_ps(x + i);
        const __m512 ax = _mm512_andnot_ps(sign, vx);
        const __m512 bounded = _mm512_min_ps(ax, nine);
        const __m512 e = ggml_v_expf(_mm512_mul_ps(_mm512_set1_ps(-2.0f), bounded));
        __m512 r = _mm512_div_ps(_mm512_sub_ps(one, e), _mm512_add_ps(one, e));
        r = _mm512_mask_mov_ps(r, _mm512_cmp_ps_mask(ax, nine, _CMP_GE_OQ), one);
        r = _mm512_or_ps(r, _mm512_and_ps(vx, sign));
        const __mmask16 small = _mm512_cmp_ps_mask(ax, _mm512_set1_ps(0.0625f), _CMP_LT_OQ);
        const __m512 sx = _mm512_maskz_mov_ps(small, vx);
        const __m512 x2 = _mm512_mul_ps(sx, sx);
        const __m512 p = _mm512_add_ps(one, _mm512_mul_ps(x2, _mm512_add_ps(
            _mm512_set1_ps(-1.0f/3.0f), _mm512_mul_ps(x2, _mm512_set1_ps(2.0f/15.0f)))));
        r = _mm512_mask_mov_ps(r, small, _mm512_mul_ps(sx, p));
        r = _mm512_mask_mov_ps(r, _mm512_cmp_ps_mask(vx, vx, _CMP_UNORD_Q), vx);
        _mm512_storeu_ps(y + i, r);
    }
    for (; i < n; ++i) {
        y[i] = tanhf(x[i]);
    }
}
#endif

static void ggml_tanh_f32_scalar(const int n, float * y, const float * x) {
    vec_unary_op<op_tanh>(n, y, x);
}

ggml_tanh_f32_t ggml_cpu_get_tanh_f32(const ggml_compute_params * params) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (!params->use_ref && ggml_cpu_tanh_avx512_enabled()) {
        return ggml_vec_tanh_f32_avx512;
    }
#else
    GGML_UNUSED(params);
#endif
    return ggml_vec_tanh_enabled() ? ggml_vec_tanh_f32 : ggml_tanh_f32_scalar;
}

void ggml_compute_forward_tanh(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (!params->use_ref && ggml_cpu_tanh_avx512_enabled() && src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
            ggml_is_contiguous_rows(src0) && ggml_is_contiguous_rows(dst) && ggml_are_same_shape(src0, dst)) {
        apply_unary_op_rowfn<ggml_vec_tanh_f32_avx512>(params, dst);
        return;
    }
#endif
    if (ggml_vec_tanh_enabled() && src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
            ggml_is_contiguous_rows(src0) && ggml_is_contiguous_rows(dst) && ggml_are_same_shape(src0, dst)) {
        apply_unary_op_rowfn<ggml_vec_tanh_f32>(params, dst);
        return;
    }

    unary_op<op_tanh>(params, dst);
}

// OPT-161: env-gated GGML_CPU_UNARY_EXP_AVX512=1 (default OFF) AVX-512 EXP/SQRT/HARDSWISH/HARDSIGMOID (F32).
#if defined(__AVX512F__) && defined(__AVX512DQ__)
static bool ggml_cpu_unary_exp_avx512_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_UNARY_EXP_AVX512");
        v = (e == nullptr || strcmp(e, "0") != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

#define OPT161_ROWFN(name, VEXPR)                                           \
static void name(const int n, float * y, const float * x) {                 \
    if (n <= 0) { return; }                                                 \
    int64_t i = 0;                                                          \
    for (; i <= (int64_t) n - 16; i += 16) {                                \
        const __m512 v = _mm512_loadu_ps(x + i);                            \
        _mm512_storeu_ps(y + i, VEXPR);                                     \
    }                                                                       \
    if (i < n) {                                                            \
        const __mmask16 m = (__mmask16)((1u << (n - i)) - 1u);              \
        const __m512 v = _mm512_maskz_loadu_ps(m, x + i);                   \
        _mm512_mask_storeu_ps(y + i, m, VEXPR);                             \
    }                                                                       \
}

static inline __m512 opt161_hsig(__m512 v) {
    // (x + 3) / 6 then clamp; max/min with NaN in v propagates NaN like fmaxf? fmaxf(0,NaN)=0 -> match scalar.
    const __m512 t = _mm512_div_ps(_mm512_add_ps(v, _mm512_set1_ps(3.0f)), _mm512_set1_ps(6.0f));
    // _mm512_max_ps(a,b) returns b if either is NaN -> pass t as first arg so NaN yields 0, matching fmaxf(0,NaN)=0.
    return _mm512_min_ps(_mm512_max_ps(t, _mm512_setzero_ps()), _mm512_set1_ps(1.0f));
}

OPT161_ROWFN(ggml_vec_exp_f32_opt161,         ggml_v_expf(v))
OPT161_ROWFN(ggml_vec_sqrt_f32_opt161,        _mm512_sqrt_ps(v))
OPT161_ROWFN(ggml_vec_hardsigmoid_f32_opt161, opt161_hsig(v))
OPT161_ROWFN(ggml_vec_hardswish_f32_opt161,   _mm512_mul_ps(v, opt161_hsig(v)))
#undef OPT161_ROWFN

#define OPT161_DISPATCH(fn)                                                                          \
    if (!params->use_ref && ggml_cpu_unary_exp_avx512_enabled() &&                                  \
            dst->src[0]->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&                      \
            ggml_is_contiguous_rows(dst->src[0]) && ggml_is_contiguous_rows(dst) &&                  \
            ggml_are_same_shape(dst->src[0], dst)) {                                                 \
        apply_unary_op_rowfn<fn>(params, dst);                                                       \
        return;                                                                                      \
    }
#else
#define OPT161_DISPATCH(fn)
#endif

void ggml_compute_forward_hardsigmoid(const ggml_compute_params * params, ggml_tensor * dst) {
    OPT161_DISPATCH(ggml_vec_hardsigmoid_f32_opt161)
    unary_op<op_hardsigmoid>(params, dst);
}

// OPT-34: env-gated GGML_CPU_BINARY_SPLAT=1 (default OFF) -- AVX-512 ggml_v_expf rows.
#if defined(__AVX512F__) && defined(__AVX512DQ__)
static bool ggml_cpu_binary_splat_enabled_unary() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_BINARY_SPLAT");
        v = (e == nullptr || strcmp(e, "0") != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

static void ggml_vec_exp_f32_avx512(const int n, float * y, const float * x) {
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(y + i, ggml_v_expf(_mm512_loadu_ps(x + i)));
    }
    for (; i < n; ++i) {
        y[i] = expf(x[i]);
    }
}
#endif

void ggml_compute_forward_exp(const ggml_compute_params * params, ggml_tensor * dst) {
    OPT161_DISPATCH(ggml_vec_exp_f32_opt161)
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (dst->src[0]->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ggml_cpu_binary_splat_enabled_unary()) {
        apply_unary_op_rowfn<ggml_vec_exp_f32_avx512>(params, dst);
        return;
    }
#endif
    unary_op<op_exp>(params, dst);
}

void ggml_compute_forward_hardswish(const ggml_compute_params * params, ggml_tensor * dst) {
    OPT161_DISPATCH(ggml_vec_hardswish_f32_opt161)
    unary_op<op_hardswish>(params, dst);
}

void ggml_compute_forward_sqr(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_sqr>(params, dst);
}

void ggml_compute_forward_sqrt(const ggml_compute_params * params, ggml_tensor * dst) {
    OPT161_DISPATCH(ggml_vec_sqrt_f32_opt161)
    unary_op<op_sqrt>(params, dst);
}

// OPT-142: env-gated GGML_CPU_SIN_COS_AVX512=1 (default OFF) AVX-512 F32 SIN/COS.
// Cody-Waite reduction by pi/2 (3-part split) + Cephes minimax polys on [-pi/4,pi/4].
// Lanes with |x| > 8192 or non-finite fall back to scalar sinf/cosf (exact inf/NaN handling).
// Input lanes are saved before the store, so in-place dst==src0 is safe.
#if defined(__AVX512F__) && defined(__AVX512DQ__)
static bool ggml_cpu_sin_cos_avx512_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_SIN_COS_AVX512");
        v = (e != nullptr && atoi(e) != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

template <int COS>
static inline void ggml_vec_sincos_f32_avx512(const int64_t n, float * y, const float * x) {
    const __m512 two_over_pi = _mm512_set1_ps(0.636619772367581343f);
    const __m512 p1 = _mm512_set1_ps(1.5703125f);
    const __m512 p2 = _mm512_set1_ps(4.837512969970703125e-4f);
    const __m512 p3 = _mm512_set1_ps(7.54978995489188216e-8f);
    const __m512 lim = _mm512_set1_ps(8192.0f);
    const __m512 absmask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
    for (int64_t i = 0; i < n; i += 16) {
        const int cnt = (int) (n - i < 16 ? n - i : 16);
        const __mmask16 lm = (__mmask16) ((1u << cnt) - 1u);
        const __m512 vx = _mm512_maskz_loadu_ps(lm, x + i);
        const __m512 ax = _mm512_and_ps(vx, absmask);
        const __mmask16 bad = _mm512_mask_cmp_ps_mask(lm, ax, lim, _CMP_NLE_UQ);
        const __m512 xs = _mm512_mask_mov_ps(vx, bad, _mm512_setzero_ps());
        const __m512 j = _mm512_roundscale_ps(_mm512_mul_ps(xs, two_over_pi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m512 r = _mm512_fnmadd_ps(j, p1, xs);
        r = _mm512_fnmadd_ps(j, p2, r);
        r = _mm512_fnmadd_ps(j, p3, r);
        __m512i q = _mm512_cvtps_epi32(j);
        if (COS) {
            q = _mm512_add_epi32(q, _mm512_set1_epi32(1));
        }
        const __m512 z = _mm512_mul_ps(r, r);
        __m512 ps = _mm512_fmadd_ps(_mm512_set1_ps(-1.9515295891e-4f), z, _mm512_set1_ps(8.3321608736e-3f));
        ps = _mm512_fmadd_ps(ps, z, _mm512_set1_ps(-1.6666654611e-1f));
        const __m512 s = _mm512_fmadd_ps(_mm512_mul_ps(r, z), ps, r);
        __m512 pc = _mm512_fmadd_ps(_mm512_set1_ps(2.443315711809948e-5f), z, _mm512_set1_ps(-1.388731625493765e-3f));
        pc = _mm512_fmadd_ps(pc, z, _mm512_set1_ps(4.166664568298827e-2f));
        const __m512 c = _mm512_fmadd_ps(_mm512_mul_ps(z, z), pc, _mm512_fnmadd_ps(_mm512_set1_ps(0.5f), z, _mm512_set1_ps(1.0f)));
        const __mmask16 odd = _mm512_test_epi32_mask(q, _mm512_set1_epi32(1));
        const __mmask16 neg = _mm512_test_epi32_mask(q, _mm512_set1_epi32(2));
        __m512 res = _mm512_mask_mov_ps(s, odd, c);
        res = _mm512_mask_xor_ps(res, neg, res, _mm512_set1_ps(-0.0f));
        if (!COS) {
            res = _mm512_mask_mov_ps(res, _mm512_cmp_ps_mask(vx, _mm512_setzero_ps(), _CMP_EQ_OQ), vx); // sin(+-0) = +-0
        }
        if (bad) {
            alignas(64) float xt[16];
            _mm512_store_ps(xt, vx);
            _mm512_mask_storeu_ps(y + i, lm, res);
            for (int k = 0; k < cnt; ++k) {
                if (bad & (1u << k)) {
                    y[i + k] = COS ? cosf(xt[k]) : sinf(xt[k]);
                }
            }
        } else {
            _mm512_mask_storeu_ps(y + i, lm, res);
        }
    }
}

static void ggml_vec_sin_f32_opt142(const int n, float * y, const float * x) { ggml_vec_sincos_f32_avx512<0>(n, y, x); }
static void ggml_vec_cos_f32_opt142(const int n, float * y, const float * x) { ggml_vec_sincos_f32_avx512<1>(n, y, x); }
#endif

void ggml_compute_forward_sin(const ggml_compute_params * params, ggml_tensor * dst) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (!params->use_ref && ggml_cpu_sin_cos_avx512_enabled() && dst->src[0]->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
            ggml_is_contiguous_rows(dst->src[0]) && ggml_is_contiguous_rows(dst) && ggml_are_same_shape(dst->src[0], dst)) {
        apply_unary_op_rowfn<ggml_vec_sin_f32_opt142>(params, dst);
        return;
    }
#endif
    unary_op<op_sin>(params, dst);
}

void ggml_compute_forward_cos(const ggml_compute_params * params, ggml_tensor * dst) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (!params->use_ref && ggml_cpu_sin_cos_avx512_enabled() && dst->src[0]->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
            ggml_is_contiguous_rows(dst->src[0]) && ggml_is_contiguous_rows(dst) && ggml_are_same_shape(dst->src[0], dst)) {
        apply_unary_op_rowfn<ggml_vec_cos_f32_opt142>(params, dst);
        return;
    }
#endif
    unary_op<op_cos>(params, dst);
}

void ggml_compute_forward_log(const ggml_compute_params * params, ggml_tensor * dst) {
    if (ggml_opt139_eligible(params, dst)) {
        apply_unary_op_rowfn<ggml_vec_log_f32_opt139>(params, dst);
        return;
    }
    unary_op<op_log>(params, dst);
}

void ggml_compute_forward_expm1(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_expm1>(params, dst);
}

// OPT-31b: env-gated GGML_CPU_FUSE_EXPF_AVX512=1 (default OFF) AVX-512 softplus:
// max(x,0) + log1p(exp(-|x|)) via atanh series; x > 20 returns x exactly (matches scalar).
static bool ggml_cpu_fuse_expf_avx512_enabled_u() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_FUSE_EXPF_AVX512");
        v = (e == nullptr || strcmp(e, "0") != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

static void ggml_vec_softplus_f32_opt31(const int n, float * y, const float * x) {
    int i = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    const __m512 vzero = _mm512_setzero_ps(), vtwo = _mm512_set1_ps(2.0f), vone = _mm512_set1_ps(1.0f);
    const __m512 c3 = _mm512_set1_ps(1.0f/3), c5 = _mm512_set1_ps(1.0f/5), c7 = _mm512_set1_ps(1.0f/7);
    const __m512 c9 = _mm512_set1_ps(1.0f/9), c11 = _mm512_set1_ps(1.0f/11), c20 = _mm512_set1_ps(20.0f);
    for (; i + 16 <= n; i += 16) {
        const __m512 vx = _mm512_loadu_ps(x + i);
        const __m512 vu = ggml_v_expf(_mm512_sub_ps(vzero, _mm512_abs_ps(vx)));
        const __m512 vz = _mm512_div_ps(vu, _mm512_add_ps(vtwo, vu));
        const __m512 z2 = _mm512_mul_ps(vz, vz);
        __m512 p = _mm512_fmadd_ps(z2, c11, c9);
        p = _mm512_fmadd_ps(z2, p, c7);
        p = _mm512_fmadd_ps(z2, p, c5);
        p = _mm512_fmadd_ps(z2, p, c3);
        p = _mm512_fmadd_ps(z2, p, vone);
        const __m512 sp = _mm512_add_ps(_mm512_max_ps(vx, vzero), _mm512_mul_ps(_mm512_mul_ps(vtwo, vz), p));
        _mm512_storeu_ps(y + i, _mm512_mask_blend_ps(_mm512_cmp_ps_mask(vx, c20, _CMP_GT_OQ), sp, vx));
    }
#endif
    for (; i < n; ++i) {
        y[i] = op_softplus(x[i]);
    }
}

void ggml_compute_forward_softplus(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    if (ggml_opt139_eligible(params, dst)) {
        apply_unary_op_rowfn<ggml_vec_softplus_f32_opt139>(params, dst);
        return;
    }
    if (ggml_cpu_fuse_expf_avx512_enabled_u() && src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
            ggml_is_contiguous_rows(src0) && ggml_is_contiguous_rows(dst) && ggml_are_same_shape(src0, dst)) {
        apply_unary_op_rowfn<ggml_vec_softplus_f32_opt31>(params, dst);
        return;
    }
    unary_op<op_softplus>(params, dst);
}

// OPT-166: env-gated GGML_CPU_UNARY_ROUND_AVX512=1 (default OFF) AVX-512 F32 FLOOR/CEIL/TRUNC/ROUND/ABS/NEG/SGN/STEP.
// Bit-exact vs scalar: ROUND = trunc(x) + copysign(1,x) when |x - trunc(x)| >= 0.5 (half away from zero, like roundf);
// SGN/STEP use ordered compares so NaN -> 0 like the scalar ternaries. Masked tail; elementwise so in-place is safe.
static bool ggml_cpu_unary_round_avx512_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_UNARY_ROUND_AVX512");
        v = (e == nullptr || strcmp(e, "0") != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
#if defined(__AVX512F__)
    return v != 0;
#else
    return false;
#endif
}

enum opt166_kind { OPT166_FLOOR, OPT166_CEIL, OPT166_TRUNC, OPT166_ROUND, OPT166_ABS, OPT166_NEG, OPT166_SGN, OPT166_STEP };

#if defined(__AVX512F__)

template <int K>
static inline __m512 opt166_apply(__m512 v) {
    const __m512i sign = _mm512_set1_epi32(INT32_MIN);
    if (K == OPT166_FLOOR) return _mm512_roundscale_ps(v, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    if (K == OPT166_CEIL)  return _mm512_roundscale_ps(v, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
    if (K == OPT166_TRUNC) return _mm512_roundscale_ps(v, _MM_FROUND_TO_ZERO    | _MM_FROUND_NO_EXC);
    if (K == OPT166_ROUND) {
        const __m512 t = _mm512_roundscale_ps(v, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
        const __m512 d = _mm512_sub_ps(v, t); // exact; NaN for +-Inf/NaN -> compare false
        const __m512 ad = _mm512_castsi512_ps(_mm512_andnot_si512(sign, _mm512_castps_si512(d)));
        const __mmask16 m = _mm512_cmp_ps_mask(ad, _mm512_set1_ps(0.5f), _CMP_GE_OQ);
        const __m512 one = _mm512_castsi512_ps(_mm512_or_si512(_mm512_and_si512(sign, _mm512_castps_si512(v)),
                                                                _mm512_castps_si512(_mm512_set1_ps(1.0f))));
        return _mm512_mask_add_ps(t, m, t, one);
    }
    if (K == OPT166_ABS) return _mm512_castsi512_ps(_mm512_andnot_si512(sign, _mm512_castps_si512(v)));
    if (K == OPT166_NEG) return _mm512_castsi512_ps(_mm512_xor_si512(sign, _mm512_castps_si512(v)));
    const __m512 z = _mm512_setzero_ps();
    const __mmask16 gt = _mm512_cmp_ps_mask(v, z, _CMP_GT_OQ);
    __m512 r = _mm512_mask_mov_ps(z, gt, _mm512_set1_ps(1.0f));
    if (K == OPT166_SGN) r = _mm512_mask_mov_ps(r, _mm512_cmp_ps_mask(v, z, _CMP_LT_OQ), _mm512_set1_ps(-1.0f));
    return r;
}

template <int K>
static void ggml_vec_unary_f32_opt166(const int n, float * y, const float * x) {
    const int64_t nn = n;
    int64_t i = 0;
    for (; i + 16 <= nn; i += 16) {
        _mm512_storeu_ps(y + i, opt166_apply<K>(_mm512_loadu_ps(x + i)));
    }
    if (i < nn) {
        const __mmask16 m = (__mmask16) ((1u << (nn - i)) - 1u);
        _mm512_mask_storeu_ps(y + i, m, opt166_apply<K>(_mm512_maskz_loadu_ps(m, x + i)));
    }
}
#endif

template <int K, float (*op)(float)>
static void unary_op_opt166(const ggml_compute_params * params, ggml_tensor * dst) {
#if defined(__AVX512F__)
    const ggml_tensor * src0 = dst->src[0];
    if (!params->use_ref && ggml_cpu_unary_round_avx512_enabled() && src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        apply_unary_op_rowfn<ggml_vec_unary_f32_opt166<K>>(params, dst);
        return;
    }
#endif
    unary_op<op>(params, dst);
}

void ggml_compute_forward_floor(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op_opt166<OPT166_FLOOR, op_floor>(params, dst);
}

void ggml_compute_forward_ceil(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op_opt166<OPT166_CEIL, op_ceil>(params, dst);
}

void ggml_compute_forward_round(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op_opt166<OPT166_ROUND, op_round>(params, dst);
}

void ggml_compute_forward_trunc(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op_opt166<OPT166_TRUNC, op_trunc>(params, dst);
}

void ggml_compute_forward_xielu(const ggml_compute_params * params, ggml_tensor * dst) {
    const float alpha_n = ggml_get_op_params_f32(dst, 1);
    const float alpha_p = ggml_get_op_params_f32(dst, 2);
    const float beta = ggml_get_op_params_f32(dst, 3);
    const float eps = ggml_get_op_params_f32(dst, 4);

    const auto xielu_op_params = [alpha_n, alpha_p, beta, eps](float f) {
        return op_xielu(f, alpha_n, alpha_p, beta, eps);
    };

#if defined(GGML_OPT168_XIELU)
    {
        const ggml_tensor * src0 = dst->src[0];
        if (!params->use_ref && src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && opt168_enabled() && !std::isnan(eps) &&
            ggml_is_contiguous_rows(src0) && ggml_is_contiguous_rows(dst) && ggml_are_same_shape(src0, dst)) {
            GGML_TENSOR_UNARY_OP_LOCALS
            const int64_t nrows = ggml_nrows(src0);
            const ggml_rowcol_split split = get_rowcol_split(params, nrows, ne0, sizeof(float));
            for (int64_t t = split.t0; t < split.t1; ++t) {
                int64_t ir, c0, c1;
                split.unpack(t, ne0, ir, c0, c1);
                if (c0 >= c1) {
                    continue;
                }
                const int64_t i03 = ir/(ne02*ne01);
                const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
                const int64_t i01 = (ir - i03*ne02*ne01 - i02*ne01);
                float       * y = (float *)       ((char *)       dst->data  + i03*nb3  + i02*nb2  + i01*nb1 );
                const float * x = (const float *) ((const char *) src0->data + i03*nb03 + i02*nb02 + i01*nb01);
                opt168_xielu_f32(c1 - c0, y + c0, x + c0, alpha_n, alpha_p, beta, eps);
            }
            return;
        }
    }
#endif
    unary_op_functor(params, dst, xielu_op_params);
}

void ggml_compute_forward_abs(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op_opt166<OPT166_ABS, op_abs>(params, dst);
}

void ggml_compute_forward_sgn(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op_opt166<OPT166_SGN, op_sgn>(params, dst);
}

void ggml_compute_forward_neg(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op_opt166<OPT166_NEG, op_neg>(params, dst);
}

void ggml_compute_forward_step(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op_opt166<OPT166_STEP, op_step>(params, dst);
}

// OPT-258: env-gated GGML_CPU_GLU_AVX512=1 (default OFF; shared with OPT-63 SWIGLU_OAI) AVX-512 F32 GEGLU_ERF:
// y = gelu_erf(x)*g using the OPT-105 erfc approximation, masked 16-wide tail (no scalar remainder).
bool ggml_cpu_glu_opt258_enabled(void) {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_GLU_AVX512");
        v = (e == nullptr || strcmp(e, "0") != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    return v != 0;
#else
    return false;
#endif
}

void ggml_vec_geglu_erf_f32_opt258(const int n, float * y, const float * x, const float * g) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    for (int i = 0; i < n; i += 16) {
        const __mmask16 m = n - i >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << (n - i)) - 1u);
        const __m512 vx = _mm512_maskz_loadu_ps(m, x + i);
        const __m512 vg = _mm512_maskz_loadu_ps(m, g + i);
        _mm512_mask_storeu_ps(y + i, m, _mm512_mul_ps(ggml_v_gelu_erf_opt105(vx), vg));
    }
#else
    for (int i = 0; i < n; ++i) {
        const float xi = x[i];
        y[i] = 0.5f*xi*(1.0f + erff(xi*0.70710678118654752f))*g[i];
    }
#endif
}
