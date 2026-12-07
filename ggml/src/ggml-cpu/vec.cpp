#include "vec.h"

#include <cassert>
#include <atomic>
#include <cstdlib>
#include <cstring>

#if defined(__AVX512F__) && defined(__F16C__) && !defined(__AVX512FP16__)
static void ggml_vec_dot_f16_4(int n, float * GGML_RESTRICT s, size_t bs,
        const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 4);
    GGML_UNUSED(nrc);
    GGML_UNUSED(bs);
    GGML_UNUSED(by);
    const ggml_fp16_t * x[4];
    for (int r = 0; r < 4; ++r) {
        x[r] = (const ggml_fp16_t *) ((const char *) vx + r * bx);
    }
    const ggml_fp16_t * y = (const ggml_fp16_t *) vy;
    GGML_F16_VEC sum[4][GGML_F16_ARR] = {};
    const int np = n & ~(GGML_F16_STEP - 1);
    for (int i = 0; i < np; i += GGML_F16_STEP) {
        if (i + 128 < n) {
            for (int r = 0; r < 4; ++r) {
                _mm_prefetch((const char *) (x[r] + i + 128), _MM_HINT_T0);
            }
        }
        for (int j = 0; j < GGML_F16_ARR; ++j) {
            const ggml_fp16_t * p = y + i + j * GGML_F16_EPR;
            const GGML_F16_VEC ay = GGML_F16_VEC_LOAD(p, 0);
            for (int r = 0; r < 4; ++r) {
                p = x[r] + i + j * GGML_F16_EPR;
                sum[r][j] = GGML_F16_VEC_FMA(sum[r][j], GGML_F16_VEC_LOAD(p, 0), ay);
            }
        }
    }
    #if defined(__GNUC__)
    #pragma GCC unroll 4
    #endif
    for (int r = 0; r < 4; ++r) {
        ggml_float sumf = 0;
        // Match the single-row reduction and scalar tail, including accumulator precision.
        GGML_F16_VEC_REDUCE(sumf, sum[r]);
        for (int i = np; i < n; ++i) {
            sumf += (ggml_float) (GGML_CPU_FP16_TO_FP32(x[r][i]) * GGML_CPU_FP16_TO_FP32(y[i]));
        }
        s[r] = sumf;
    }
}
#endif

ggml_vec_dot_t ggml_vec_dot_float_multirow(enum ggml_type type) {
    static std::atomic<int> enabled{-1};
    int value = enabled.load(std::memory_order_relaxed);
    if (value < 0) {
        const char * env = std::getenv("GGML_CPU_FLOAT_MULTIROW_DOT");
        value = (env == nullptr || std::strcmp(env, "0") != 0);
        enabled.store(value, std::memory_order_relaxed);
    }
    if (value) {
#if defined(__AVX512F__) && defined(__F16C__) && !defined(__AVX512FP16__)
        if (type == GGML_TYPE_F16) {
            return ggml_vec_dot_f16_4;
        }
#endif
    }
    GGML_UNUSED(type);
    return nullptr;
}

// precomputed gelu table for f16 (128 KB)
ggml_fp16_t ggml_table_gelu_f16[1 << 16];

// precomputed quick gelu table for f16 (128 KB)
ggml_fp16_t ggml_table_gelu_quick_f16[1 << 16];

// OPT-264: env-gated GGML_CPU_F16_ACTIVATION_ZMM=1 (default OFF).
int ggml_cpu_f16_act_zmm_enabled(void) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__F16C__)
    static std::atomic<int> enabled{-1};
    int value = enabled.load(std::memory_order_relaxed);
    if (value < 0) {
        const char * env = std::getenv("GGML_CPU_F16_ACTIVATION_ZMM");
        value = (env == nullptr || std::strcmp(env, "0") != 0);
        enabled.store(value, std::memory_order_relaxed);
    }
    return value;
#else
    return 0;
#endif
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__F16C__)
// Exact 16-wide lookup of a 65536-entry fp16 table. To never read out of bounds (incl. idx 0xFFFF),
// gather the 32-bit word at dword index (idx >> 1) (max 32767, fully inside the 128 KB table) and
// select the low/high half by (idx & 1). Pure bit movement -> bit-identical to the scalar lookup.
static inline __m256i ggml_opt264_lookup16(const ggml_fp16_t * table, __m256i idx16) {
    const __m512i idx  = _mm512_cvtepu16_epi32(idx16);
    const __m512i w    = _mm512_i32gather_epi32(_mm512_srli_epi32(idx, 1), (const void *) table, 4);
    const __m512i sh   = _mm512_slli_epi32(_mm512_and_si512(idx, _mm512_set1_epi32(1)), 4);
    return _mm512_cvtepi32_epi16(_mm512_srlv_epi32(w, sh));
}
#endif

int ggml_vec_geglu_f16_opt264(int n, ggml_fp16_t * y, const ggml_fp16_t * x, const ggml_fp16_t * g) {
    int i = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__F16C__)
    for (; i + 16 <= n; i += 16) {
        const __m256i v  = _mm256_loadu_si256((const __m256i *) (x + i));
        const __m512  t  = _mm512_cvtph_ps(ggml_opt264_lookup16(ggml_table_gelu_f16, v));
        const __m512  gv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (g + i)));
        // single fp32 multiply + RNE fp32->fp16, same as scalar GGML_CPU_FP32_TO_FP16(t * g)
        const __m512  p  = _mm512_mul_ps(t, gv);
        __m512i h = _mm512_cvtepu16_epi32(_mm512_cvtps_ph(p, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        // scalar ggml_compute_fp32_to_fp16 canonicalizes NaN to sign|0x7E00 (no payload propagation)
        const __mmask16 nan = _mm512_cmp_ps_mask(p, p, _CMP_UNORD_Q);
        // NaN sign (x86 semantics of the scalar mulss(t, g)): first NaN operand t, else NaN g, else the
        // generated default NaN (0 * inf) which is negative. Explicit so vmulps operand order is irrelevant.
        __m512 ns = _mm512_mask_mov_ps(_mm512_set1_ps(-0.0f), _mm512_cmp_ps_mask(gv, gv, _CMP_UNORD_Q), gv);
        ns = _mm512_mask_mov_ps(ns, _mm512_cmp_ps_mask(t, t, _CMP_UNORD_Q), t);
        const __m512i qnan = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi32(_mm512_castps_si512(ns), 16), _mm512_set1_epi32(0x8000)), _mm512_set1_epi32(0x7E00));
        h = _mm512_mask_mov_epi32(h, nan, qnan);
        _mm256_storeu_si256((__m256i *) (y + i), _mm512_cvtepi32_epi16(h));
    }
#else
    GGML_UNUSED(y); GGML_UNUSED(x); GGML_UNUSED(g); GGML_UNUSED(n);
#endif
    return i;
}

void ggml_vec_dot_f32(int n, float * GGML_RESTRICT s, size_t bs, const float * GGML_RESTRICT x, size_t bx, const float * GGML_RESTRICT y, size_t by, int nrc) {
   assert(nrc == 1);
   GGML_UNUSED(nrc);
   GGML_UNUSED(bx);
   GGML_UNUSED(by);
   GGML_UNUSED(bs);

#if defined(GGML_SIMD)
    float sumf = 0.0f;

    #if defined(__ARM_FEATURE_SVE)
        const int sve_register_length = ggml_cpu_get_sve_cnt() * 8;
        const int ggml_f32_epr = sve_register_length / 32;//8;//svcntw(); // SVE128:4, SVE256:8, SVE512:16
        const int ggml_f32_step = 8 * ggml_f32_epr; // choose 8 SVE registers

        const int np = (n & ~(ggml_f32_step - 1));
        svfloat32_t sum1 = svdup_n_f32(0.0f);
        svfloat32_t sum2 = svdup_n_f32(0.0f);
        svfloat32_t sum3 = svdup_n_f32(0.0f);
        svfloat32_t sum4 = svdup_n_f32(0.0f);
        svfloat32_t sum5 = svdup_n_f32(0.0f);
        svfloat32_t sum6 = svdup_n_f32(0.0f);
        svfloat32_t sum7 = svdup_n_f32(0.0f);
        svfloat32_t sum8 = svdup_n_f32(0.0f);
        svfloat32_t ax1,ax2,ax3,ax4,ax5,ax6,ax7,ax8;
        svfloat32_t ay1,ay2,ay3,ay4,ay5,ay6,ay7,ay8;
        for (int i = 0; i < np; i += ggml_f32_step) {
            ax1 = GGML_F32_VEC_LOAD(x + i);
            ay1 = GGML_F32_VEC_LOAD(y + i);
            sum1 = GGML_F32_VEC_FMA(sum1, ax1, ay1);

            ax2 = GGML_F32_VEC_LOAD(x + i + 1*ggml_f32_epr);
            ay2 = GGML_F32_VEC_LOAD(y + i + 1*ggml_f32_epr);
            sum2 = GGML_F32_VEC_FMA(sum2, ax2, ay2);

            ax3 = GGML_F32_VEC_LOAD(x + i + 2*ggml_f32_epr);
            ay3 = GGML_F32_VEC_LOAD(y + i + 2*ggml_f32_epr);
            sum3 = GGML_F32_VEC_FMA(sum3, ax3, ay3);

            ax4 = GGML_F32_VEC_LOAD(x + i + 3*ggml_f32_epr);
            ay4 = GGML_F32_VEC_LOAD(y + i + 3*ggml_f32_epr);
            sum4 = GGML_F32_VEC_FMA(sum4, ax4, ay4);

            ax5 = GGML_F32_VEC_LOAD(x + i + 4*ggml_f32_epr);
            ay5 = GGML_F32_VEC_LOAD(y + i + 4*ggml_f32_epr);
            sum5 = GGML_F32_VEC_FMA(sum5, ax5, ay5);

            ax6 = GGML_F32_VEC_LOAD(x + i + 5*ggml_f32_epr);
            ay6 = GGML_F32_VEC_LOAD(y + i + 5*ggml_f32_epr);
            sum6 = GGML_F32_VEC_FMA(sum6, ax6, ay6);

            ax7 = GGML_F32_VEC_LOAD(x + i + 6*ggml_f32_epr);
            ay7 = GGML_F32_VEC_LOAD(y + i + 6*ggml_f32_epr);
            sum7 = GGML_F32_VEC_FMA(sum7, ax7, ay7);

            ax8 = GGML_F32_VEC_LOAD(x + i + 7*ggml_f32_epr);
            ay8 = GGML_F32_VEC_LOAD(y + i + 7*ggml_f32_epr);
            sum8 = GGML_F32_VEC_FMA(sum8, ax8, ay8);
        }
        // leftovers
        // Since 8 unrolls are done in above loop, leftovers lie in range [0, ggml_f32_step] which is handled in below loop
        const int np2 = (n & ~(ggml_f32_epr - 1));
        for (int i = np; i < np2; i += ggml_f32_epr) {
            ax1 = GGML_F32_VEC_LOAD(x + i);
            ay1 = GGML_F32_VEC_LOAD(y + i);
            sum1 = GGML_F32_VEC_FMA(sum1, ax1, ay1);
        }
        // maximum number of leftover elements will be less that ggml_f32_epr. Apply predicated svmla on available elements only
        if (np2 < n) {
            svbool_t pg = svwhilelt_b32(np2, n);
            ax1 = svld1_f32(pg, x + np2);
            ay1 = svld1_f32(pg, y + np2);
            sum1 = svmla_f32_m(pg, sum1, ax1, ay1);
        }
        // reduce sum1,sum2 to sum1
        GGML_F32_VEC_REDUCE(sumf, sum1, sum2, sum3, sum4, sum5, sum6, sum7, sum8);
    #elif defined(__riscv_v_intrinsic)
        int vl = __riscv_vsetvlmax_e32m8();
        vfloat32m1_t vs = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m8_t vsum;
        vfloat32m8_t ax;
        vfloat32m8_t ay;
        vsum = __riscv_vfmv_v_f_f32m8_tu(vsum, 0.0f, vl);
        for (int i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            ax = __riscv_vle32_v_f32m8_tu(ax, &x[i], vl);
            ay = __riscv_vle32_v_f32m8_tu(ay, &y[i], vl);
            vsum = __riscv_vfmacc_vv_f32m8_tu(vsum, ax, ay, vl);
        }
        vl = __riscv_vsetvlmax_e32m8();
        vs = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vs, vl);
        sumf += __riscv_vfmv_f_s_f32m1_f32(vs);
    #else
        const int np = (n & ~(GGML_F32_STEP - 1));

        GGML_F32_VEC sum[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };

        GGML_F32_VEC ax[GGML_F32_ARR];
        GGML_F32_VEC ay[GGML_F32_ARR];

        for (int i = 0; i < np; i += GGML_F32_STEP) {
            for (int j = 0; j < GGML_F32_ARR; j++) {
                ax[j] = GGML_F32_VEC_LOAD(x + i + j*GGML_F32_EPR);
                ay[j] = GGML_F32_VEC_LOAD(y + i + j*GGML_F32_EPR);

                sum[j] = GGML_F32_VEC_FMA(sum[j], ax[j], ay[j]);
            }
        }

        // reduce sum0..sum3 to sum0
        GGML_F32_VEC_REDUCE(sumf, sum);

        // leftovers
        for (int i = np; i < n; ++i) {
            sumf += x[i]*y[i];
        }
    #endif
#else
    // scalar
    ggml_float sumf = 0.0;
    for (int i = 0; i < n; ++i) {
        sumf += (ggml_float)(x[i]*y[i]);
    }
#endif

    *s = sumf;
}

// AK-CPU-ROUTER-BF16: mirror of the non-SVE / non-RISC-V ggml_vec_dot_f32 above. Each GGML_F32_STEP chunk of
// x is widened into an F32 staging block (exact: bf16 -> f32 is a 16-bit shift) and then fed through the
// identical load / FMA / reduce / leftover sequence, so every rounding step matches ggml_vec_dot_f32.
bool ggml_vec_dot_bf16_f32_exact_supported(void) {
#if defined(GGML_SIMD) && (defined(__ARM_FEATURE_SVE) || defined(__riscv_v_intrinsic))
    return false;
#else
    return true;
#endif
}

void ggml_vec_dot_bf16_f32_exact(int n, float * GGML_RESTRICT s, const ggml_bf16_t * GGML_RESTRICT x, const float * GGML_RESTRICT y) {
#if defined(GGML_SIMD) && !defined(__ARM_FEATURE_SVE) && !defined(__riscv_v_intrinsic)
    float sumf = 0.0f;
    const int np = (n & ~(GGML_F32_STEP - 1));

    GGML_F32_VEC sum[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };

    GGML_F32_VEC ax[GGML_F32_ARR];
    GGML_F32_VEC ay[GGML_F32_ARR];

#if defined(__AVX512F__)
    for (int i = 0; i < np; i += GGML_F32_STEP) {
        for (int j = 0; j < GGML_F32_ARR; j++) {
            ax[j] = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256((const __m256i *)(x + i + j*GGML_F32_EPR))), 16));
            ay[j] = GGML_F32_VEC_LOAD(y + i + j*GGML_F32_EPR);

            sum[j] = GGML_F32_VEC_FMA(sum[j], ax[j], ay[j]);
        }
    }
#else
    float xs[GGML_F32_STEP];

    for (int i = 0; i < np; i += GGML_F32_STEP) {
        for (int k = 0; k < GGML_F32_STEP; k++) {
            xs[k] = GGML_BF16_TO_FP32(x[i + k]);
        }
        for (int j = 0; j < GGML_F32_ARR; j++) {
            ax[j] = GGML_F32_VEC_LOAD(xs + j*GGML_F32_EPR);
            ay[j] = GGML_F32_VEC_LOAD(y + i + j*GGML_F32_EPR);

            sum[j] = GGML_F32_VEC_FMA(sum[j], ax[j], ay[j]);
        }
    }
#endif

    // reduce sum0..sum3 to sum0
    GGML_F32_VEC_REDUCE(sumf, sum);

    // leftovers
    for (int i = np; i < n; ++i) {
        sumf += GGML_BF16_TO_FP32(x[i])*y[i];
    }
    *s = sumf;
#elif defined(GGML_SIMD)
    GGML_UNUSED(n); GGML_UNUSED(x); GGML_UNUSED(y);
    *s = 0.0f;
    GGML_ABORT("ggml_vec_dot_bf16_f32_exact: unsupported SIMD target");
#else
    ggml_float sumf = 0.0;
    for (int i = 0; i < n; ++i) {
        sumf += (ggml_float)(GGML_BF16_TO_FP32(x[i])*y[i]);
    }
    *s = sumf;
#endif
}

#if defined(__AVX512BF16__) && defined(__AVX512F__)
void ggml_fp32_to_bf16_row_avx512(const float * x, ggml_bf16_t * y, int64_t n) {
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m512 lo = _mm512_loadu_ps(x + i);
        const __m512 hi = _mm512_loadu_ps(x + i + 16);
        _mm512_storeu_si512(y + i, m512i(_mm512_cvtne2ps_pbh(hi, lo)));
        // VCVTNE2PS2BF16 flushes subnormal inputs; preserve the scalar converter's result.
        const __m512i mask = _mm512_set1_epi32(0x7fffffff);
        const __m512i max_subnormal = _mm512_set1_epi32(0x007fffff);
        const __m512i one = _mm512_set1_epi32(1);
        const __m512i lo_abs = _mm512_and_si512(_mm512_castps_si512(lo), mask);
        const __m512i hi_abs = _mm512_and_si512(_mm512_castps_si512(hi), mask);
        uint32_t tiny = _mm512_cmplt_epu32_mask(_mm512_sub_epi32(lo_abs, one), max_subnormal);
        tiny |= (uint32_t) _mm512_cmplt_epu32_mask(_mm512_sub_epi32(hi_abs, one), max_subnormal) << 16;
        if (tiny) {
            for (int j = 0; j < 32; ++j) {
                if (tiny & (1u << j)) {
                    y[i + j] = GGML_FP32_TO_BF16(x[i + j]);
                }
            }
        }
    }
    for (; i < n; ++i) {
        y[i] = GGML_FP32_TO_BF16(x[i]);
    }
}

#define GGML_BF16_GEMV_ROWS(NR) \
static inline void ggml_gemv_bf16_bf16_##NR##row_avx512( \
        int n, float * s, const char * x, size_t bx, const ggml_bf16_t * y) { \
    __m512 acc[NR][4]; \
    for (int r = 0; r < NR; ++r) { \
        for (int u = 0; u < 4; ++u) { \
            acc[r][u] = _mm512_setzero_ps(); \
        } \
    } \
    int i = 0; \
    for (; i + 128 <= n; i += 128) { \
        for (int r = 0; r < NR; ++r) { \
            if (i + 256 < n) { \
                _mm_prefetch(x + r * bx + (i + 256) * sizeof(ggml_bf16_t), _MM_HINT_T0); \
            } \
        } \
        for (int u = 0; u < 4; ++u) { \
            const __m512bh vy = m512bh(_mm512_loadu_si512(y + i + 32 * u)); \
            for (int r = 0; r < NR; ++r) { \
                const ggml_bf16_t * xr = (const ggml_bf16_t *) (x + r * bx); \
                acc[r][u] = _mm512_dpbf16_ps(acc[r][u], \
                        m512bh(_mm512_loadu_si512(xr + i + 32 * u)), vy); \
            } \
        } \
    } \
    for (; i + 32 <= n; i += 32) { \
        const __m512bh vy = m512bh(_mm512_loadu_si512(y + i)); \
        for (int r = 0; r < NR; ++r) { \
            const ggml_bf16_t * xr = (const ggml_bf16_t *) (x + r * bx); \
            acc[r][0] = _mm512_dpbf16_ps(acc[r][0], m512bh(_mm512_loadu_si512(xr + i)), vy); \
        } \
    } \
    for (int r = 0; r < NR; ++r) { \
        ggml_float sum = (ggml_float) _mm512_reduce_add_ps(_mm512_add_ps( \
                _mm512_add_ps(acc[r][0], acc[r][1]), _mm512_add_ps(acc[r][2], acc[r][3]))); \
        const ggml_bf16_t * xr = (const ggml_bf16_t *) (x + r * bx); \
        for (int k = i; k < n; ++k) { \
            sum += (ggml_float) (GGML_BF16_TO_FP32(xr[k]) * GGML_BF16_TO_FP32(y[k])); \
        } \
        s[r] = sum; \
    } \
}

GGML_BF16_GEMV_ROWS(1)
GGML_BF16_GEMV_ROWS(2)
GGML_BF16_GEMV_ROWS(4)
#undef GGML_BF16_GEMV_ROWS

void ggml_gemv_bf16_bf16_avx512(int n, int nr, float * s, const void * vx, size_t bx,
        const ggml_bf16_t * y, int rows) {
    const char * x = (const char *) vx;
    int r = 0;
    if (rows == 4) {
        for (; r + 4 <= nr; r += 4) {
            ggml_gemv_bf16_bf16_4row_avx512(n, s + r, x + r * bx, bx, y);
        }
    }
    if (rows >= 2) {
        for (; r + 2 <= nr; r += 2) {
            ggml_gemv_bf16_bf16_2row_avx512(n, s + r, x + r * bx, bx, y);
        }
    }
    for (; r < nr; ++r) {
        ggml_gemv_bf16_bf16_1row_avx512(n, s + r, x + r * bx, bx, y);
    }
}

#define GGML_BF16_COLS_2(M) M(0) M(1)
#define GGML_BF16_COLS_3(M) GGML_BF16_COLS_2(M) M(2)
#define GGML_BF16_COLS_4(M) GGML_BF16_COLS_3(M) M(3)
#define GGML_BF16_COLS_5(M) GGML_BF16_COLS_4(M) M(4)
#define GGML_BF16_COLS_6(M) GGML_BF16_COLS_5(M) M(5)
#define GGML_BF16_COLS_7(M) GGML_BF16_COLS_6(M) M(6)
#define GGML_BF16_COLS_8(M) GGML_BF16_COLS_7(M) M(7)

#define GGML_BF16_GEMM_INIT(C) \
    __m512 a##C##0 = _mm512_setzero_ps(), a##C##1 = _mm512_setzero_ps(); \
    __m512 a##C##2 = _mm512_setzero_ps(), a##C##3 = _mm512_setzero_ps();
#define GGML_BF16_GEMM_STEP(C) { \
    const ggml_bf16_t * yc = (const ggml_bf16_t *) (y + C * by) + i; \
    a##C##0 = _mm512_dpbf16_ps(a##C##0, x0, m512bh(_mm512_loadu_si512(yc))); \
    a##C##1 = _mm512_dpbf16_ps(a##C##1, x1, m512bh(_mm512_loadu_si512(yc + 32))); \
    a##C##2 = _mm512_dpbf16_ps(a##C##2, x2, m512bh(_mm512_loadu_si512(yc + 64))); \
    a##C##3 = _mm512_dpbf16_ps(a##C##3, x3, m512bh(_mm512_loadu_si512(yc + 96))); \
}
#define GGML_BF16_GEMM_TAIL(C) \
    a##C##0 = _mm512_dpbf16_ps(a##C##0, vx, \
            m512bh(_mm512_loadu_si512((const ggml_bf16_t *) (y + C * by) + i)));
#define GGML_BF16_GEMM_STORE(C) { \
    /* Match the GEMV K streams and reduction order. */ \
    ggml_float sum = (ggml_float) _mm512_reduce_add_ps(_mm512_add_ps( \
            _mm512_add_ps(a##C##0, a##C##1), _mm512_add_ps(a##C##2, a##C##3))); \
    const ggml_bf16_t * yc = (const ggml_bf16_t *) (y + C * by); \
    for (int k = i; k < n; ++k) { \
        sum += (ggml_float) (GGML_BF16_TO_FP32(xr[k]) * GGML_BF16_TO_FP32(yc[k])); \
    } \
    ((float *) ((char *) s + C * bs))[r] = sum; \
}
#define GGML_BF16_GEMM_COLS(NC) \
static void ggml_gemm_bf16_bf16_##NC##col_avx512( \
        int n, int nr, float * s, size_t bs, const char * x, size_t bx, const char * y, size_t by) { \
    for (int r = 0; r < nr; ++r) { \
        const ggml_bf16_t * xr = (const ggml_bf16_t *) (x + r * bx); \
        GGML_BF16_COLS_##NC(GGML_BF16_GEMM_INIT) \
        int i = 0; \
        for (; i + 128 <= n; i += 128) { \
            if (i + 256 < n) { \
                _mm_prefetch((const char *) (xr + i + 256), _MM_HINT_T0); \
            } \
            const __m512bh x0 = m512bh(_mm512_loadu_si512(xr + i)); \
            const __m512bh x1 = m512bh(_mm512_loadu_si512(xr + i + 32)); \
            const __m512bh x2 = m512bh(_mm512_loadu_si512(xr + i + 64)); \
            const __m512bh x3 = m512bh(_mm512_loadu_si512(xr + i + 96)); \
            GGML_BF16_COLS_##NC(GGML_BF16_GEMM_STEP) \
        } \
        for (; i + 32 <= n; i += 32) { \
            const __m512bh vx = m512bh(_mm512_loadu_si512(xr + i)); \
            GGML_BF16_COLS_##NC(GGML_BF16_GEMM_TAIL) \
        } \
        GGML_BF16_COLS_##NC(GGML_BF16_GEMM_STORE) \
    } \
}

GGML_BF16_GEMM_COLS(2)
GGML_BF16_GEMM_COLS(3)
GGML_BF16_GEMM_COLS(4)
GGML_BF16_GEMM_COLS(5)
GGML_BF16_GEMM_COLS(6)
GGML_BF16_GEMM_COLS(7)
GGML_BF16_GEMM_COLS(8)
#undef GGML_BF16_GEMM_COLS
#undef GGML_BF16_GEMM_INIT
#undef GGML_BF16_GEMM_STEP
#undef GGML_BF16_GEMM_TAIL
#undef GGML_BF16_GEMM_STORE
#undef GGML_BF16_COLS_2
#undef GGML_BF16_COLS_3
#undef GGML_BF16_COLS_4
#undef GGML_BF16_COLS_5
#undef GGML_BF16_COLS_6
#undef GGML_BF16_COLS_7
#undef GGML_BF16_COLS_8


void ggml_gemm_bf16_bf16_avx512(int n, int nr, int nc, float * s, size_t bs,
        const void * x, size_t bx, const ggml_bf16_t * y, size_t by) {
    switch (nc) {
#define GGML_BF16_GEMM_CASE(NC) \
        case NC: ggml_gemm_bf16_bf16_##NC##col_avx512(n, nr, s, bs, (const char *) x, bx, (const char *) y, by); break;
        GGML_BF16_GEMM_CASE(2)
        GGML_BF16_GEMM_CASE(3)
        GGML_BF16_GEMM_CASE(4)
        GGML_BF16_GEMM_CASE(5)
        GGML_BF16_GEMM_CASE(6)
        GGML_BF16_GEMM_CASE(7)
        GGML_BF16_GEMM_CASE(8)
#undef GGML_BF16_GEMM_CASE
        default: GGML_ABORT("unsupported BF16 column count");
    }
}

#endif

void ggml_vec_dot_bf16(int n, float * GGML_RESTRICT s, size_t bs, ggml_bf16_t * GGML_RESTRICT x, size_t bx, ggml_bf16_t * GGML_RESTRICT y, size_t by, int nrc) {
    assert(nrc == 1);
    GGML_UNUSED(nrc);
    GGML_UNUSED(bx);
    GGML_UNUSED(by);
    GGML_UNUSED(bs);
    int i = 0;
    ggml_float sumf = 0;

#if defined(__AVX512BF16__)
    __m512 c1 = _mm512_setzero_ps();
    __m512 c2 = _mm512_setzero_ps();
    for (; i + 64 <= n; i += 64) {
        c1 = _mm512_dpbf16_ps(c1, m512bh(_mm512_loadu_si512((x + i))),
                             m512bh(_mm512_loadu_si512((y + i))));
        c2 = _mm512_dpbf16_ps(c2, m512bh(_mm512_loadu_si512((x + i + 32))),
                             m512bh(_mm512_loadu_si512((y + i + 32))));
    }
    sumf += (ggml_float)_mm512_reduce_add_ps(c1);
    sumf += (ggml_float)_mm512_reduce_add_ps(c2);

#elif defined(__AVX512F__)
#define LOAD(p) _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(p))), 16))
    __m512 c1 = _mm512_setzero_ps();
    __m512 c2 = _mm512_setzero_ps();
    for (; i + 32 <= n; i += 32) {
        c1 = _mm512_add_ps(_mm512_mul_ps(LOAD(x + i), LOAD(y + i)), c1);
        c2 = _mm512_add_ps(_mm512_mul_ps(LOAD(x + i + 16), LOAD(y + i + 16)), c2);
    }
    sumf += (ggml_float)_mm512_reduce_add_ps(c1);
    sumf += (ggml_float)_mm512_reduce_add_ps(c2);

#undef LOAD
#elif defined(__AVX2__) || defined(__AVX__)
#if defined(__AVX2__)
#define LOAD(p) _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(p))), 16))
#else
#define LOAD(p) _mm256_castsi256_ps(_mm256_insertf128_si256(_mm256_castsi128_si256(_mm_slli_epi32(_mm_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(p))), 16)), (_mm_slli_epi32(_mm_cvtepu16_epi32(_mm_bsrli_si128(_mm_loadu_si128((const __m128i *)(p)), 8)), 16)), 1))
#endif
    __m256 c1 = _mm256_setzero_ps();
    __m256 c2 = _mm256_setzero_ps();
    __m256 c3 = _mm256_setzero_ps();
    __m256 c4 = _mm256_setzero_ps();
    for (; i + 32 <= n; i += 32) {
        c1 = _mm256_add_ps(_mm256_mul_ps(LOAD(x + i), LOAD(y + i)), c1);
        c2 = _mm256_add_ps(_mm256_mul_ps(LOAD(x + i + 8), LOAD(y + i + 8)), c2);
        c3 = _mm256_add_ps(_mm256_mul_ps(LOAD(x + i + 16), LOAD(y + i + 16)), c3);
        c4 = _mm256_add_ps(_mm256_mul_ps(LOAD(x + i + 24), LOAD(y + i + 24)), c4);
    }
    __m128 g;
    c1 = _mm256_add_ps(_mm256_add_ps(c1, c3),
                       _mm256_add_ps(c2, c4));
    g = _mm_add_ps(_mm256_extractf128_ps(c1, 1),
                   _mm256_castps256_ps128(c1));
    g = _mm_add_ps(g, _mm_movehl_ps(g, g));
    g = _mm_add_ss(g, _mm_movehdup_ps(g));
    sumf += (ggml_float)_mm_cvtss_f32(g);

#undef LOAD
#elif defined(__riscv_v_intrinsic) && defined(__riscv_zvfbfwma)
    size_t vl = __riscv_vsetvlmax_e32m4();

    // initialize accumulators to all zeroes
    vfloat32m4_t vsum0 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
    vfloat32m4_t vsum1 = __riscv_vfmv_v_f_f32m4(0.0f, vl);

    // calculate step size
    const size_t epr = __riscv_vsetvlmax_e16m2();
    const size_t step = epr * 2;
    const int np = (n & ~(step - 1));

    // unroll by 2
    for (; i < np; i += step) {
        vbfloat16m2_t ax0 = __riscv_vle16_v_bf16m2((const __bf16 *)&x[i], epr);
        vbfloat16m2_t ay0 = __riscv_vle16_v_bf16m2((const __bf16 *)&y[i], epr);
        vsum0 = __riscv_vfwmaccbf16_vv_f32m4(vsum0, ax0, ay0, epr);
        __asm__ __volatile__ ("" ::: "memory");

        vbfloat16m2_t ax1 = __riscv_vle16_v_bf16m2((const __bf16 *)&x[i + epr], epr);
        vbfloat16m2_t ay1 = __riscv_vle16_v_bf16m2((const __bf16 *)&y[i + epr], epr);
        vsum1 = __riscv_vfwmaccbf16_vv_f32m4(vsum1, ax1, ay1, epr);
        __asm__ __volatile__ ("" ::: "memory");
    }

    // accumulate in 1 register
    vsum0 = __riscv_vfadd_vv_f32m4(vsum0, vsum1, vl);

    // leftovers
    for (i = np; i < n; i += vl) {
        vl = __riscv_vsetvl_e16m2(n - i);
        vbfloat16m2_t ax0 = __riscv_vle16_v_bf16m2((const __bf16 *)&x[i], vl);
        vbfloat16m2_t ay0 = __riscv_vle16_v_bf16m2((const __bf16 *)&y[i], vl);
        vsum0 = __riscv_vfwmaccbf16_vv_f32m4(vsum0, ax0, ay0, vl);
    }

    // reduce
    vl = __riscv_vsetvlmax_e32m4();
    vfloat32m1_t redsum = __riscv_vfredusum_vs_f32m4_f32m1(vsum0, __riscv_vfmv_v_f_f32m1(0.0f, 1), vl);
    sumf += __riscv_vfmv_f_s_f32m1_f32(redsum);

#elif defined(__POWER9_VECTOR__) || defined(__VXE__) || defined(__VXE2__)
    const int np = (n & ~(GGML_BF16_STEP - 1));
    if (np > 0) {
        GGML_F32_VEC sum[4] = {GGML_F32_VEC_ZERO};
        for (; i < np; i += GGML_BF16_STEP) {
            GGML_BF16_VEC vx0 = GGML_BF16_VEC_LOAD(x + i);
            GGML_BF16_VEC vx1 = GGML_BF16_VEC_LOAD(x + i + 8);
            GGML_BF16_VEC vy0 = GGML_BF16_VEC_LOAD(y + i);
            GGML_BF16_VEC vy1 = GGML_BF16_VEC_LOAD(y + i + 8);
            GGML_BF16_FMA_LO(sum[0], vx0, vy0);
            GGML_BF16_FMA_HI(sum[1], vx0, vy0);
            GGML_BF16_FMA_LO(sum[2], vx1, vy1);
            GGML_BF16_FMA_HI(sum[3], vx1, vy1);
        }
        GGML_F32x4_REDUCE_4(sumf, sum[0], sum[1], sum[2], sum[3]);
    }
#endif

    for (; i < n; ++i) {
        sumf += (ggml_float)(GGML_BF16_TO_FP32(x[i]) *
                             GGML_BF16_TO_FP32(y[i]));
    }
    *s = sumf;
}

void ggml_vec_dot_f16(int n, float * GGML_RESTRICT s, size_t bs, ggml_fp16_t * GGML_RESTRICT x, size_t bx, ggml_fp16_t * GGML_RESTRICT y, size_t by, int nrc) {
    assert(nrc == 1);
    GGML_UNUSED(nrc);
    GGML_UNUSED(bx);
    GGML_UNUSED(by);
    GGML_UNUSED(bs);

    ggml_float sumf = 0.0;


#if defined(GGML_SIMD)
    #if defined(__ARM_FEATURE_SVE)
        const int ggml_f16_epr = svcnth();
        const int ggml_f16_step = 8 * ggml_f16_epr;
        const int np = n - (n % ggml_f16_step);
        const int np2 = n - (n % ggml_f16_epr);

        svfloat32_t sum1_lo = svdup_n_f32(0.0f);
        svfloat32_t sum1_hi = svdup_n_f32(0.0f);
        svfloat32_t sum2_lo = svdup_n_f32(0.0f);
        svfloat32_t sum2_hi = svdup_n_f32(0.0f);
        svfloat32_t sum3_lo = svdup_n_f32(0.0f);
        svfloat32_t sum3_hi = svdup_n_f32(0.0f);
        svfloat32_t sum4_lo = svdup_n_f32(0.0f);
        svfloat32_t sum4_hi = svdup_n_f32(0.0f);

        for (int i = 0; i < np; i += ggml_f16_step) {
            ggml_sve_f16_fma_widened(&sum1_lo, &sum1_hi, GGML_F16x_VEC_LOAD(x + i + 0 * ggml_f16_epr, 0), GGML_F16x_VEC_LOAD(y + i + 0 * ggml_f16_epr, 0));
            ggml_sve_f16_fma_widened(&sum2_lo, &sum2_hi, GGML_F16x_VEC_LOAD(x + i + 1 * ggml_f16_epr, 1), GGML_F16x_VEC_LOAD(y + i + 1 * ggml_f16_epr, 1));
            ggml_sve_f16_fma_widened(&sum3_lo, &sum3_hi, GGML_F16x_VEC_LOAD(x + i + 2 * ggml_f16_epr, 2), GGML_F16x_VEC_LOAD(y + i + 2 * ggml_f16_epr, 2));
            ggml_sve_f16_fma_widened(&sum4_lo, &sum4_hi, GGML_F16x_VEC_LOAD(x + i + 3 * ggml_f16_epr, 3), GGML_F16x_VEC_LOAD(y + i + 3 * ggml_f16_epr, 3));
            ggml_sve_f16_fma_widened(&sum1_lo, &sum1_hi, GGML_F16x_VEC_LOAD(x + i + 4 * ggml_f16_epr, 4), GGML_F16x_VEC_LOAD(y + i + 4 * ggml_f16_epr, 4));
            ggml_sve_f16_fma_widened(&sum2_lo, &sum2_hi, GGML_F16x_VEC_LOAD(x + i + 5 * ggml_f16_epr, 5), GGML_F16x_VEC_LOAD(y + i + 5 * ggml_f16_epr, 5));
            ggml_sve_f16_fma_widened(&sum3_lo, &sum3_hi, GGML_F16x_VEC_LOAD(x + i + 6 * ggml_f16_epr, 6), GGML_F16x_VEC_LOAD(y + i + 6 * ggml_f16_epr, 6));
            ggml_sve_f16_fma_widened(&sum4_lo, &sum4_hi, GGML_F16x_VEC_LOAD(x + i + 7 * ggml_f16_epr, 7), GGML_F16x_VEC_LOAD(y + i + 7 * ggml_f16_epr, 7));
        }

        for (int i = np; i < np2; i += ggml_f16_epr) {
            ggml_sve_f16_fma_widened(&sum1_lo, &sum1_hi, GGML_F16x_VEC_LOAD(x + i, 0), GGML_F16x_VEC_LOAD(y + i, 0));
        }

        if (np2 < n) {
            const svbool_t pg = svwhilelt_b16(np2, n);
            const svfloat16_t rx = svld1_f16(pg, (const __fp16 *)(x + np2));
            const svfloat16_t ry = svld1_f16(pg, (const __fp16 *)(y + np2));

            ggml_sve_f16_fma_widened(&sum1_lo, &sum1_hi, rx, ry);
        }

        sum1_lo = svadd_f32_m(DEFAULT_PG32, sum1_lo, sum2_lo);
        sum1_hi = svadd_f32_m(DEFAULT_PG32, sum1_hi, sum2_hi);
        sum3_lo = svadd_f32_m(DEFAULT_PG32, sum3_lo, sum4_lo);
        sum3_hi = svadd_f32_m(DEFAULT_PG32, sum3_hi, sum4_hi);
        sum1_lo = svadd_f32_m(DEFAULT_PG32, sum1_lo, sum3_lo);
        sum1_hi = svadd_f32_m(DEFAULT_PG32, sum1_hi, sum3_hi);

        sumf = ggml_sve_sum_f32x2(sum1_lo, sum1_hi);
    #elif defined(__riscv_v_intrinsic)
        #if defined(__riscv_zvfh)
            int vl = __riscv_vsetvlmax_e32m2();
            vfloat32m1_t vs = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            vfloat32m2_t vsum;
            vfloat16m1_t ax;
            vfloat16m1_t ay;
            vsum = __riscv_vreinterpret_v_u32m2_f32m2(__riscv_vmv_v_x_u32m2(0, vl));
            for (int i = 0; i < n; i += vl) {
                vl = __riscv_vsetvl_e16m1(n - i);
                ax = __riscv_vle16_v_f16m1_tu(ax, (const _Float16 *)&x[i], vl);
                ay = __riscv_vle16_v_f16m1_tu(ay, (const _Float16 *)&y[i], vl);
                vsum = __riscv_vfwmacc_vv_f32m2_tu(vsum, ax, ay, vl);
            }
            vl = __riscv_vsetvlmax_e32m1();
            vfloat32m1_t ac0 = __riscv_vfadd_vv_f32m1(__riscv_vget_v_f32m2_f32m1(vsum, 0), __riscv_vget_v_f32m2_f32m1(vsum, 1), vl);
            vs = __riscv_vfredusum_vs_f32m1_f32m1(ac0, vs, vl);
            sumf += __riscv_vfmv_f_s_f32m1_f32(vs);
        #else
            for (int i = 0; i < n; ++i) {
                sumf += (ggml_float)(GGML_CPU_FP16_TO_FP32(x[i])*GGML_CPU_FP16_TO_FP32(y[i]));
            }
        #endif // __riscv_zvfh
    #else
        const int np = (n & ~(GGML_F16_STEP - 1));

        GGML_F16_VEC sum[GGML_F16_ARR] = { GGML_F16_VEC_ZERO };

        GGML_F16_VEC ax[GGML_F16_ARR];
        GGML_F16_VEC ay[GGML_F16_ARR];

        for (int i = 0; i < np; i += GGML_F16_STEP) {
            for (int j = 0; j < GGML_F16_ARR; j++) {
                ax[j] = GGML_F16_VEC_LOAD(x + i + j*GGML_F16_EPR, j);
                ay[j] = GGML_F16_VEC_LOAD(y + i + j*GGML_F16_EPR, j);

                sum[j] = GGML_F16_VEC_FMA(sum[j], ax[j], ay[j]);
            }
        }

        // reduce sum0..sum3 to sum0
        GGML_F16_VEC_REDUCE(sumf, sum);

        // leftovers
        for (int i = np; i < n; ++i) {
            sumf += (ggml_float)(GGML_CPU_FP16_TO_FP32(x[i])*GGML_CPU_FP16_TO_FP32(y[i]));
        }
        // if you hit this, you are likely running outside the FP range
        assert(!isnan(sumf) && !isinf(sumf));
    #endif
#else
    for (int i = 0; i < n; ++i) {
        sumf += (ggml_float)(GGML_CPU_FP16_TO_FP32(x[i])*GGML_CPU_FP16_TO_FP32(y[i]));
    }
#endif // GGML_SIMD

    *s = sumf;
}

// INF-70 SYNC-10: sigmoid was a scalar libm expf per element, while the identically shaped
// silu nodes already went through the SIMD ggml_v_expf. Measured on qwen4exp decode
// (SYNC-1 per-(node,thread) census, tip c51e4dabf, -t 48): 97 `hc_gate` sigmoid nodes of
// [10240,1,1] cost 50.0 us each = 4.85 ms/token, against 4.0 us for the same-shape
// `conv_output_silu` -- a 12.5x gap that is entirely the missing vectorisation.
// Same expf kernel as ggml_vec_silu_f32, which production already ships.
void ggml_vec_sigmoid_f32(const int n, float * y, const float * x) {
    int i = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    for (; i + 15 < n; i += 16) {
        _mm512_storeu_ps(y + i, ggml_v_sigmoid(_mm512_loadu_ps(x + i)));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(y + i, ggml_v_sigmoid(_mm256_loadu_ps(x + i)));
    }
#elif defined(__SSE2__)
    for (; i + 3 < n; i += 4) {
        _mm_storeu_ps(y + i, ggml_v_sigmoid(_mm_loadu_ps(x + i)));
    }
#elif defined(__ARM_FEATURE_SVE) && defined(__aarch64__)
    const int vlen = svcntw();
    for (; i < n; i += vlen) {
        const svbool_t pg = svwhilelt_b32_s32(i, n);
        svst1_f32(pg, y + i, ggml_v_sigmoid(pg, svld1_f32(pg, x + i)));
    }
#elif defined(__ARM_NEON) && defined(__aarch64__)
    for (; i + 3 < n; i += 4) {
        vst1q_f32(y + i, ggml_v_sigmoid(vld1q_f32(x + i)));
    }
#elif defined(__riscv_v_intrinsic)
    for (int vl; i < n; i += vl) {
        vl = __riscv_vsetvl_e32m2(n - i);
        vfloat32m2_t vx = __riscv_vle32_v_f32m2(&x[i], vl);
        vfloat32m2_t vy = ggml_v_sigmoid_m2(vx, vl);
        __riscv_vse32_v_f32m2(&y[i], vy, vl);
    }
#endif
    for (; i < n; ++i) {
        y[i] = 1.f / (1.f + expf(-x[i]));
    }
}

void ggml_vec_tanh_f32(const int n, float * y, const float * x) {
    int i = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    for (; i + 15 < n; i += 16) {
        _mm512_storeu_ps(y + i, ggml_v_tanh(_mm512_loadu_ps(x + i)));
    }
#endif
    for (; i < n; ++i) {
        y[i] = tanhf(x[i]);
    }
}

void ggml_vec_silu_f32(const int n, float * y, const float * x) {
    int i = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    for (; i + 15 < n; i += 16) {
        _mm512_storeu_ps(y + i, ggml_v_silu(_mm512_loadu_ps(x + i)));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(y + i, ggml_v_silu(_mm256_loadu_ps(x + i)));
    }
#elif defined(__SSE2__)
    for (; i + 3 < n; i += 4) {
        _mm_storeu_ps(y + i, ggml_v_silu(_mm_loadu_ps(x + i)));
    }
#elif defined(__ARM_FEATURE_SVE) && defined(__aarch64__)
    const int vlen = svcntw();
    for (; i < n; i += vlen) {
        const svbool_t pg = svwhilelt_b32_s32(i, n);
        svst1_f32(pg, y + i, ggml_v_silu(pg, svld1_f32(pg, x + i)));
    }
#elif defined(__ARM_NEON) && defined(__aarch64__)
    for (; i + 3 < n; i += 4) {
        vst1q_f32(y + i, ggml_v_silu(vld1q_f32(x + i)));
    }
#elif defined(__riscv_v_intrinsic)
    for (int vl; i < n; i += vl) {
        vl = __riscv_vsetvl_e32m2(n - i);
        vfloat32m2_t vx = __riscv_vle32_v_f32m2(&x[i], vl);
        vfloat32m2_t vy = ggml_v_silu_m2(vx, vl);
        __riscv_vse32_v_f32m2(&y[i], vy, vl);
    }
#endif
    for (; i < n; ++i) {
        y[i] = ggml_silu_f32(x[i]);
    }
}

void ggml_vec_swiglu_f32(const int n, float * y, const float * x, const float * g) {
    int i = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    for (; i + 15 < n; i += 16) {
        _mm512_storeu_ps(y + i, _mm512_mul_ps(ggml_v_silu(_mm512_loadu_ps(x + i)), _mm512_loadu_ps(g + i)));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(y + i, _mm256_mul_ps(ggml_v_silu(_mm256_loadu_ps(x + i)), _mm256_loadu_ps(g + i)));
    }
#elif defined(__SSE2__)
    for (; i + 3 < n; i += 4) {
        _mm_storeu_ps(y + i, _mm_mul_ps(ggml_v_silu(_mm_loadu_ps(x + i)), _mm_loadu_ps(g + i)));
    }
#elif defined(__ARM_FEATURE_SVE) && defined(__aarch64__)
    const int vlen = svcntw();
    for (; i < n; i += vlen) {
        const svbool_t pg = svwhilelt_b32_s32(i, n);
        svst1_f32(pg, y + i, svmul_f32_x(pg, ggml_v_silu(pg, svld1_f32(pg, x + i)), svld1_f32(pg, g + i)));
    }
#elif defined(__ARM_NEON) && defined(__aarch64__)
    for (; i + 3 < n; i += 4) {
        vst1q_f32(y + i, vmulq_f32(ggml_v_silu(vld1q_f32(x + i)), vld1q_f32(g + i)));
    }
#elif defined(__riscv_v_intrinsic)
    for (int vl; i < n; i += vl) {
        vl = __riscv_vsetvl_e32m2(n - i);
        vfloat32m2_t vx = __riscv_vle32_v_f32m2(&x[i], vl);
        vfloat32m2_t vg = __riscv_vle32_v_f32m2(&g[i], vl);
        vfloat32m2_t vy = __riscv_vfmul_vv_f32m2(ggml_v_silu_m2(vx, vl), vg, vl);
        __riscv_vse32_v_f32m2(&y[i], vy, vl);
    }
#endif
    for (; i < n; ++i) {
        y[i] = ggml_silu_f32(x[i]) * g[i];
    }
}

ggml_float ggml_vec_cvar_f32(const int n, float * y, const float * x, const float mean) {
    int i = 0;
    ggml_float sum = 0;
// TODO: optimize to process the remaining elements in groups using the smaller vector sizes from AVX2 and SSE
// ref: https://github.com/ggml-org/llama.cpp/pull/15953#pullrequestreview-3310928344
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    for (; i + 15 < n; i += 16) {
        __m512 val = _mm512_sub_ps(_mm512_loadu_ps(x + i),
                                   _mm512_set1_ps(mean));
        _mm512_storeu_ps(y + i, val);
        sum += (ggml_float)_mm512_reduce_add_ps(_mm512_mul_ps(val, val));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    for (; i + 7 < n; i += 8) {
        __m256 val = _mm256_sub_ps(_mm256_loadu_ps(x + i),
                                   _mm256_set1_ps(mean));
        _mm256_storeu_ps(y + i, val);
        val = _mm256_mul_ps(val,val);
        __m128 val2 = _mm_add_ps(_mm256_extractf128_ps(val, 1),
                                 _mm256_castps256_ps128(val));
        val2 = _mm_add_ps(val2, _mm_movehl_ps(val2, val2));
        val2 = _mm_add_ss(val2, _mm_movehdup_ps(val2));
        sum += (ggml_float)_mm_cvtss_f32(val2);
    }
#elif defined(__SSE2__)
    for (; i + 3 < n; i += 4) {
        __m128 val = _mm_sub_ps(_mm_loadu_ps(x + i),
                                _mm_set1_ps(mean));
        _mm_storeu_ps(y + i, val);
        val = _mm_mul_ps(val, val);
#if defined(__AVX__) || defined(__AVX2__) || defined(__AVX512F__)
        val = _mm_add_ps(val, _mm_movehl_ps(val, val));
        val = _mm_add_ss(val, _mm_movehdup_ps(val));
#else
        __m128 tmp = _mm_shuffle_ps(val, val, _MM_SHUFFLE(2, 3, 0, 1));
        val = _mm_add_ps(val, tmp);
        tmp = _mm_movehl_ps(tmp, val);
        val = _mm_add_ss(val, tmp);
#endif  // __AVX__ || __AVX2__ || __AVX512F__
        sum += (ggml_float)_mm_cvtss_f32(val);
    }
#elif defined(__ARM_NEON) && defined(__aarch64__)
    for (; i + 3 < n; i += 4) {
        float32x4_t val = vsubq_f32(vld1q_f32(x + i),
                                    vdupq_n_f32(mean));
        vst1q_f32(y + i, val);
        val = vmulq_f32(val, val);
        sum += (ggml_float)vaddvq_f32(val);
    }
#elif defined(__VXE__) || defined(__VXE2__)
    for (; i + 3 < n; i += 4) {
        float32x4_t val = vec_sub(vec_xl(0, x + i), vec_splats(mean));
        vec_xst(val, 0, y + i);
        val = vec_mul(val, val);
        sum += (ggml_float)vec_hsum_f32x4(val);
    }
#elif defined(__riscv_v_intrinsic)
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0, 1);
    for (int vl; i < n; i += vl) {
        vl = __riscv_vsetvl_e32m2(n - i);
        vfloat32m2_t val = __riscv_vfsub_vf_f32m2(__riscv_vle32_v_f32m2(&x[i], vl), mean, vl);
        __riscv_vse32_v_f32m2(&y[i], val, vl);
        val = __riscv_vfmul_vv_f32m2(val, val, vl);
        vsum = __riscv_vfwredusum_vs_f32m2_f64m1(val, vsum, vl);
    }
    sum = (ggml_float)__riscv_vfmv_f_s_f64m1_f64(vsum);
#endif
    for (; i < n; ++i) {
        float val = x[i] - mean;
        y[i] = val;
        val *= val;
        sum += (ggml_float)val;
    }
    return sum/n;
}

// [OPT-306] GGML_CPU_W66_VEC_FA_PACK=1 (default OFF): W66-02 fused BF16 V accumulation, W66-05 F32 K 16x16
// transpose pack in tiled FA, W66-06 4-way batched softmax sum with bounded (<=256 elem) FP32 blocks flushed to FP64.
static std::atomic<int> g_w66_vec_fa_pack{-1};

bool ggml_cpu_w66_vec_fa_pack_enabled(void) {
    int v = g_w66_vec_fa_pack.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_W66_VEC_FA_PACK");
        v = (e != nullptr && atoi(e) != 0) ? 1 : 0;
        g_w66_vec_fa_pack.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

ggml_float ggml_vec_soft_max_f32(const int n, float * y, const float * x, float max) {
    int i = 0;
    ggml_float sum = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (n >= 64 && ggml_cpu_w66_vec_fa_pack_enabled()) {
        const __m512 vmax = _mm512_set1_ps(max);
        __m512d acc = _mm512_setzero_pd();
        while (i + 63 < n) {
            const int end = (i + 256 <= n) ? i + 256 : (n & ~63);
            __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            for (; i < end; i += 64) {
                const __m512 v0 = ggml_v_expf(_mm512_sub_ps(_mm512_loadu_ps(x + i +  0), vmax));
                const __m512 v1 = ggml_v_expf(_mm512_sub_ps(_mm512_loadu_ps(x + i + 16), vmax));
                const __m512 v2 = ggml_v_expf(_mm512_sub_ps(_mm512_loadu_ps(x + i + 32), vmax));
                const __m512 v3 = ggml_v_expf(_mm512_sub_ps(_mm512_loadu_ps(x + i + 48), vmax));
                _mm512_storeu_ps(y + i +  0, v0);
                _mm512_storeu_ps(y + i + 16, v1);
                _mm512_storeu_ps(y + i + 32, v2);
                _mm512_storeu_ps(y + i + 48, v3);
                a0 = _mm512_add_ps(a0, v0);
                a1 = _mm512_add_ps(a1, v1);
                a2 = _mm512_add_ps(a2, v2);
                a3 = _mm512_add_ps(a3, v3);
            }
            const __m512 s = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
            acc = _mm512_add_pd(acc, _mm512_cvtps_pd(_mm512_castps512_ps256(s)));
            acc = _mm512_add_pd(acc, _mm512_cvtps_pd(_mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s), 1))));
        }
        sum = _mm512_reduce_add_pd(acc);
    }
    for (; i + 15 < n; i += 16) {
        __m512 val = ggml_v_expf(_mm512_sub_ps(_mm512_loadu_ps(x + i),
                                               _mm512_set1_ps(max)));
        _mm512_storeu_ps(y + i, val);
        sum += (ggml_float)_mm512_reduce_add_ps(val);
    }
#elif defined(__AVX2__) && defined(__FMA__)
    for (; i + 7 < n; i += 8) {
        __m256 val = ggml_v_expf(_mm256_sub_ps(_mm256_loadu_ps(x + i),
                                               _mm256_set1_ps(max)));
        _mm256_storeu_ps(y + i, val);
        __m128 val2 = _mm_add_ps(_mm256_extractf128_ps(val, 1),
                                 _mm256_castps256_ps128(val));
        val2 = _mm_add_ps(val2, _mm_movehl_ps(val2, val2));
        val2 = _mm_add_ss(val2, _mm_movehdup_ps(val2));
        sum += (ggml_float)_mm_cvtss_f32(val2);
    }
#elif defined(__SSE2__)
    for (; i + 3 < n; i += 4) {
        __m128 val = ggml_v_expf(_mm_sub_ps(_mm_loadu_ps(x + i),
                                            _mm_set1_ps(max)));
        _mm_storeu_ps(y + i, val);
#if defined(__AVX__) || defined(__AVX2__) || defined(__AVX512F__)
        val = _mm_add_ps(val, _mm_movehl_ps(val, val));
        val = _mm_add_ss(val, _mm_movehdup_ps(val));
#else
        __m128 tmp = _mm_shuffle_ps(val, val, _MM_SHUFFLE(2, 3, 0, 1));
        val = _mm_add_ps(val, tmp);
        tmp = _mm_movehl_ps(tmp, val);
        val = _mm_add_ss(val, tmp);
#endif
        sum += (ggml_float)_mm_cvtss_f32(val);
    }
#elif defined(__ARM_FEATURE_SVE) && defined(__aarch64__)
    const int vlen = svcntw();
    for (; i < n; i += vlen) {
        const svbool_t pg = svwhilelt_b32_s32(i, n);
        svfloat32_t val = ggml_v_expf(pg, svsub_f32_x(pg, svld1_f32(pg, x + i),
                                                svdup_n_f32_x(pg, max)));
        svst1_f32(pg, y + i, val);
        sum += (ggml_float)svaddv_f32(pg, val);
    }
#elif defined(__ARM_NEON) && defined(__aarch64__)
    for (; i + 3 < n; i += 4) {
        float32x4_t val = ggml_v_expf(vsubq_f32(vld1q_f32(x + i),
                                                vdupq_n_f32(max)));
        vst1q_f32(y + i, val);
        sum += (ggml_float)vaddvq_f32(val);
    }
#elif defined(__riscv_v_intrinsic)
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0, 1);
    for (int avl; i < n; i += avl) {
        avl = __riscv_vsetvl_e32m2(n - i);
        vfloat32m2_t val = ggml_v_expf_m2(__riscv_vfsub_vf_f32m2(__riscv_vle32_v_f32m2(&x[i], avl), max, avl), avl);
        __riscv_vse32_v_f32m2(&y[i], val, avl);
        vsum = __riscv_vfwredusum_vs_f32m2_f64m1(val, vsum, avl);
    }
    return (ggml_float)__riscv_vfmv_f_s_f64m1_f64(vsum);
#endif
    for (; i < n; ++i) {
        float val = expf(x[i] - max);
        sum += (ggml_float)val;
        y[i] = val;
    }
    return sum;
}

ggml_float ggml_vec_log_soft_max_f32(const int n, float * y, const float * x, float max) {
    // log(soft_max) = log(soft_max_i / soft_max_sum) = log(soft_max_i) - log(soft_max_sum) = (logit_i - max) - log(soft_max_i)

    int i = 0;
    ggml_float sum = 0;
    for (; i < n; ++i) {
        float val = x[i] - max;
        y[i] = val;
        sum += (ggml_float)expf(val);
    }
    return sum = (ggml_float)logf(sum);
}
