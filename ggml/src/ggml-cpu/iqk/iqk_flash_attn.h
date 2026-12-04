// IQK-FA-MULTI-STREAM: multi-stream / multi-row decode for the iqk CPU flash attention.
//
// iqk_flash_attn_noalibi (iqk_mul_mat.h) is unchanged and source-compatible: it is now a thin wrapper
// over iqk_flash_attn_noalibi_ms with mask_nb3 = 0 (one mask shared by every q->ne[3] stream).
//
// GGML_IQK_FA_MULTI_STREAM (default 1; 0 disables both new paths for A/B and rollback):
//   - ops.cpp accepts mask->ne[3] == q->ne[3] (split KV, --no-kv-unified, n_stream > 1) and passes
//     mask_nb3 = mask->nb[3] (0 when mask->ne[3] == 1);
//   - iqk_flash_attn_noalibi_ms runs a small (neq1 <= 16, neq1*neq3 <= 32) GQA batch as one
//     neq1 = neq3 = 1 decode per (iq1, iq3) slice: per-slice -inf mask trim, GQA K/V reuse and
//     split-KV over all nth threads, with a barrier between slices (the slices reuse work_buffer).
#pragma once

#include "iqk_mul_mat.h"

#ifdef __cplusplus
extern "C" {
#endif

IQK_API bool iqk_flash_attn_noalibi_ms(int type_q, int type_mask, float max_bias,
                            int neq3, int neq2, long nbq3, long nbq2,
                            int nek3, int nek2, long nbk3, long nbk2,
                            int nev3, int nev2, long nbv3, long nbv2,
                            int ne2,  int ne1,  long nb1,
                            int type_k, int type_v, int Dk, int Dv,
                            int nq, int nk, int stride_q, int stride_k, int stride_v, int stride_m,
                            const void * q, const void * k, const void * v, const void * mask, const void * sinks,
                            float scale, float softcap, float * qkv,
                            void * work_buffer, barrier_t barrier, void * barrier_data,
                            int ith, int nth, int n_swa,
                            long mask_nb3);   // bytes between mask streams (mask->nb[3]), 0 = broadcast

// GGML_IQK_FA_MULTI_STREAM switch: the setter overrides the env (on < 0 restores the env default).
IQK_API void iqk_fa_set_multi_stream(int on);
IQK_API bool iqk_fa_multi_stream_enabled(void);
// number of FLASH_ATTN_EXT ops that took the per-slice multi-stream path (counted once, by ith == 0)
IQK_API unsigned long long iqk_fa_multi_stream_n_calls(void);

#ifdef __cplusplus
}
#endif
