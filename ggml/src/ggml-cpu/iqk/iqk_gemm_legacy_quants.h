#pragma once

#include "iqk_common.h"

#ifdef IQK_IMPLEMENT

#include <array>
#include <utility>

bool iqk_set_kernels_legacy_quants(int ne00, int typeA, int typeB, std::array<mul_mat_t, IQK_MAX_NY>& kernels, mul_mat_t& func16);

void iqk_gemm_legacy_fa(int D, int nq, int type_k, const char * k, size_t stride_k, DataInfo& info, int k_step);

bool iqk_convert_legacy_quants_q8_r8(int type, int n, const void * vx, size_t bx, void * vy, int nrc_x);

void iqk_convert_q80_q80_r16u(int n, const void * vx, size_t bx, void * vy, int nrc_x);

void iqk_convert_mxfp4_q80_r16u(int n, const void * vx, size_t bx, void * vy, int nrc_x);

#if defined(__AVX512F__) && defined(HAVE_FANCY_SIMD)
void iqk_convert_iq4_nl_q80_r16u(int n, const void * vx, size_t bx, void * vy, int nrc_x);
void iqk_convert_q6_k_q80_r16u(int n, const void * vx, size_t bx, void * vy, int nrc_x);
// OPT-228: lockstep 1-pass IQ4_NL up+gate GEMV dots (ny=1, Q8_2_X4_H activations read once per block).
// Returns false (nothing computed) unless the ZMM IQ4_NL kernel is active (GGML_IQK_IQ4NL_ZMM=1), so the
// result is bit-identical to the 2-pass path it replaces.
bool iqk_iq4_nl_zmm_up_gate_ny1_dots(int n, const void * vx_up, const void * vx_gate, size_t bx,
        const void * vy, float * up, float * gate, int nrc_x);
#endif

#endif
