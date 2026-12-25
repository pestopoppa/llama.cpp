#include "iqk_gemm_1bit.h"

#ifdef IQK_IMPLEMENT
#ifdef HAVE_FANCY_SIMD
namespace {

// Each Q1_0 block spans four Q8_0 groups. Expand signs to 0/2 for unsigned
// VNNI and subtract each group's code sum once to recover the signed dot.
struct Q10ZmmColOps {
    __m512  dy;   // [d0 x4, d1 x4, d2 x4, d3 x4]
    __m512i ns;   // lane 4k = -isum_k, others 0
};

template <int nrc_y, int nr>
static inline void mul_mat_q1_0_zmm_rows(int nb, const block_q1_0 * const * x, const block_q8_2_x4 * const * y,
        const Q10ZmmColOps * ops, __m512 * acc) {
    const __m512i two = _mm512_set1_epi8(2);
    for (int ib = 0; ib < nb; ++ib) {
        __m512i qx[nr][2];
        __m512  dx[nr];
        for (int r = 0; r < nr; ++r) {
            uint64_t m[2];
            std::memcpy(m, x[r][ib].qs, sizeof(m));
            qx[r][0] = _mm512_maskz_mov_epi8((__mmask64) m[0], two);
            qx[r][1] = _mm512_maskz_mov_epi8((__mmask64) m[1], two);
            dx[r]    = _mm512_set1_ps(GGML_FP16_TO_FP32(x[r][ib].d));
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            const auto & yb = y[iy][ib];
            const auto & op = ops[ib*nrc_y + iy];
            const __m512i qy0 = _mm512_loadu_si512((const void *) (yb.qs +  0));
            const __m512i qy1 = _mm512_loadu_si512((const void *) (yb.qs + 64));
            for (int r = 0; r < nr; ++r) {
                const __m512i p0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), qx[r][0], qy0); // sub0 | sub1
                const __m512i p1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), qx[r][1], qy1); // sub2 | sub3
                // 128-bit chunk k of (u + v) holds the 4 partial sums of sub-block k
                const __m512i u = _mm512_shuffle_i32x4(p0, p1, 0x88);
                const __m512i v = _mm512_shuffle_i32x4(p0, p1, 0xdd);
                const __m512i w = _mm512_add_epi32(_mm512_add_epi32(u, v), op.ns);
                acc[r*nrc_y + iy] = _mm512_fmadd_ps(_mm512_mul_ps(dx[r], op.dy), _mm512_cvtepi32_ps(w), acc[r*nrc_y + iy]);
            }
        }
    }
}

template <int nrc_y>
static void mul_mat_q1_0_q8_2_x4_h(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    const int nb = n / QK1_0;
    const block_q8_2_x4 * y[nrc_y];
    for (int iy = 0; iy < nrc_y; ++iy) y[iy] = (const block_q8_2_x4 *) info.src1_row(iy);

    thread_local std::vector<Q10ZmmColOps> scratch;
    if (scratch.size() < (size_t) nb * nrc_y) scratch.resize((size_t) nb * nrc_y);
    Q10ZmmColOps * ops = scratch.data();
    const __m512i rep4 = _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);
    for (int ib = 0; ib < nb; ++ib) {
        for (int iy = 0; iy < nrc_y; ++iy) {
            const auto & yb = y[iy][ib];
            const __m128 d4 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) yb.d));
            const __m128i s4 = _mm_sub_epi32(_mm_setzero_si128(), _mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *) (yb.d + 4))));
            ops[ib*nrc_y + iy].dy = _mm512_permutexvar_ps(rep4, _mm512_castps128_ps512(d4));
            ops[ib*nrc_y + iy].ns = _mm512_maskz_permutexvar_epi32(0x1111, rep4, _mm512_castsi128_si512(s4));
        }
    }

    int ix = 0;
    if constexpr (nrc_y <= 8) {
        for (; ix + 2 <= nrc_x; ix += 2) {
            const block_q1_0 * x[2] = {
                (const block_q1_0 *) ((const char *) vx + (ix + 0)*bx),
                (const block_q1_0 *) ((const char *) vx + (ix + 1)*bx),
            };
            __m512 acc[2*nrc_y];
            for (int i = 0; i < 2*nrc_y; ++i) acc[i] = _mm512_setzero_ps();
            mul_mat_q1_0_zmm_rows<nrc_y, 2>(nb, x, y, ops, acc);
            for (int iy = 0; iy < nrc_y; ++iy) {
                info.store(ix + 0, iy, _mm512_reduce_add_ps(acc[iy]));
                info.store(ix + 1, iy, _mm512_reduce_add_ps(acc[nrc_y + iy]));
            }
        }
    }
    for (; ix < nrc_x; ++ix) {
        const block_q1_0 * x[1] = { (const block_q1_0 *) ((const char *) vx + ix*bx) };
        __m512 acc[nrc_y];
        for (int i = 0; i < nrc_y; ++i) acc[i] = _mm512_setzero_ps();
        mul_mat_q1_0_zmm_rows<nrc_y, 1>(nb, x, y, ops, acc);
        for (int iy = 0; iy < nrc_y; ++iy) info.store(ix, iy, _mm512_reduce_add_ps(acc[iy]));
    }
}

} // namespace
#endif

bool iqk_set_kernels_1bit(int ne00, int typeA, int typeB, std::array<mul_mat_t, IQK_MAX_NY>& funcs, mul_mat_t&) {
#ifdef HAVE_FANCY_SIMD
    if (typeA == GGML_TYPE_Q1_0 && typeB == GGML_TYPE_Q8_2_X4_H && ne00 % QK1_0 == 0 && iqk_q1_0_enabled()) {
        IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q1_0_q8_2_x4_h, funcs);
        return true;
    }
#else
    GGML_UNUSED(ne00);
    GGML_UNUSED(typeA);
    GGML_UNUSED(typeB);
    GGML_UNUSED(funcs);
#endif
    return false;
}
#endif
