#pragma once

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx90a__)

template <int Control>
static __device__ __forceinline__ float hidraft_dpp(float score) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(score), Control, 0xf, 0xf, false));
}

#endif

// Launch 256 threads per block, one wave per full 64-token page.
static __global__ __launch_bounds__(256) void hidraft_page_score_gfx90a(
        const float * token_scores, float * page_scores, unsigned page_count) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx90a__)
    const unsigned lane = threadIdx.x % 64;
    const unsigned page = blockIdx.x * 4 + threadIdx.x / 64;
    if (page >= page_count) {
        return;
    }

    float score = token_scores[static_cast<unsigned long long>(page) * 64 + lane];
    score += hidraft_dpp<0xb1>(score);  // Exchange adjacent lanes.
    score += hidraft_dpp<0x4e>(score);  // Exchange pairs within each quad.
    score += hidraft_dpp<0x141>(score); // Mirror each half row.
    score += hidraft_dpp<0x140>(score); // Mirror each row.
    score += __shfl_xor(score, 16, 64);
    score += __shfl_xor(score, 32, 64);
    if (lane == 0) {
        page_scores[page] = score;
    }
#endif
}
