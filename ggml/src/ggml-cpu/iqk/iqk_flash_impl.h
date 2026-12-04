//
// Copyright (C) 2024-2025 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#pragma once

#include <cstdint>

bool iqk_flash_attn_impl(int type_k,             // type of k
                         int type_v,             // type of v
                         int Dk,                 // K head size
                         int Dv,                 // V head size
                         int nq,                 // number of columns in q
                         int nk,                 // number of rows in k
                         int stride_q,           // distance between q columns in bytes
                         int stride_k,           // distance between k rows in bytes
                         int stride_v,           // distance between v rows in bytes
                         int stride_m,           // distance between mask rows (in bytes
                         int stride_qkv,         // distance between rows in mask (in bytes)
                         const float * q,        // q matrix.
                         const void  * k,        // k matrix. Assumed to be fp16, nq x nk elements
                         const void  * v,        // v matrix. Assumed to be fp16, nq x nk elements
                         const void  * mask,     // mask. If not null, assumed to be fp16. nq x nk elements
                         const float * sinksf,   // attention sinks
                         int           nsinks,   // number of sinks
                         float         scale,    // scale applied before softmax
                         float         softcap,  // if > 0, a "soft-cap" operation is applied before softmax
                         float       * qkv,      // v*softmax(scale*(k*q))
                         float       * M,
                         float       * S);

void * iqk_repack_k(int type_k, int nek0, int nek1, int nek2, int nek3, long nbk1, long nbk2, long nbk3,
        const void * k, void * work, int ith, int nth, int& repacked_type, uint64_t& row_size);

// OPT-236: env-gated GGML_IQK_FA_SHARED_Q_QUANT=1 (default OFF). MLA split-KV decode (P1) quantizes
// the rk2 Q rows to the Q8_0 K-helper's q8 layout ONCE, cooperatively (ith-strided rows), into the
// work buffer before a barrier, instead of every thread re-converting all rk2 rows. While a thread runs
// its KV shard, this thread-local descriptor points FlashAttn::compute (HelperQ80 K) at the shared rows;
// rows outside [q, q + nrows*stride_q) or any other stride fall back to the per-thread conversion.
struct iqk_fa_preq_t {
    const float * q        = nullptr; // float Q base the rows were quantized from
    const char  * q8       = nullptr; // nrows consecutive quantized rows, row_size bytes each
    int           nrows    = 0;
    int           stride_q = 0;       // float stride between Q rows
    int           row_size = 0;
};
extern thread_local iqk_fa_preq_t iqk_fa_preq;

// Bytes of one Dk-wide Q row in the Q8_0 K-helper q8 layout; 0 when not supported (no AVX2 / Dk%32 != 0).
int  iqk_fa_preq_row_size(int Dk);
// Quantize rows [i0, i1) of q (float stride stride_q) to dst (row_size bytes per row), exactly as
// HelperQ80::convert does per thread.
void iqk_fa_preq_convert(int Dk, int i0, int i1, int stride_q, const float * q, char * dst);
