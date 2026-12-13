#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define GGML_FATTN_ROWS_HD __host__ __device__
#else
#define GGML_FATTN_ROWS_HD
#endif

// Padding must match the zero K/V of the materialized gather, even if cell 0 is non-finite.
template <typename T>
GGML_FATTN_ROWS_HD inline T ggml_fattn_kv_row_load(const T * src, int32_t row) {
    return row < 0 ? T{} : *src;
}

#undef GGML_FATTN_ROWS_HD
