#include "../ggml/src/ggml-cuda/safety-int64-f16-check.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

using namespace ggml_cuda_safety;

static bool check_offsets() {
    constexpr int stride = 344064;
    int64_t expected = 2147303424LL;
    for (int expert = 6241; expert <= 7341; ++expert, expected += stride) {
        const int64_t offset = expert_block_offset(expert, stride);
        const uint32_t bits = uint32_t(expert)*uint32_t(stride);
        const int64_t wrapped = bits <= INT32_MAX ? int64_t(bits) : int64_t(bits) - (1LL << 32);
        if (offset != expected || offset <= 0 || (expert == 6241 ? wrapped != offset : wrapped >= 0)) {
            return false;
        }
    }
    return true;
}

static bool check_padding() {
    constexpr size_t block = 144;
    for (int rows = 1; rows <= 16; ++rows) {
        for (int j = 8; j <= 128; j += 8) {
            for (int tokens = 1; tokens <= rows; ++tokens) {
                if (rows % tokens != 0) {
                    continue;
                }
                const int64_t ids = mmq_ids_count(rows, tokens, j);
                const int last_empty_tile = rows + ((tokens - 1)/j)*j;
                if (last_empty_tile + j > ids || rows - 1 + j > ids) {
                    return false;
                }
            }
            for (size_t threads : {64, 128, 256, 512, 1024}) {
                const size_t chunk = threads*sizeof(int32_t);
                const size_t tail = mmq_tail_bytes(j, block, chunk);
                const size_t capacity = rows*block + tail;
                if (tail < j*block || tail % chunk != 0) {
                    return false;
                }
                for (size_t start = 0; start < j*block; start += chunk) {
                    if ((rows - 1)*block + start + chunk > capacity) {
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

static float fp16(float x) {
#if defined(__FLT16_MANT_DIG__)
    return static_cast<_Float16>(x);
#else
    if (x == 0 || !std::isfinite(x)) {
        return x;
    }
    const float step = std::ldexp(1.0f, std::max(-24, std::ilogb(x) - 10));
    const float rounded = std::nearbyint(x/step)*step;
    return rounded > 65504 ? std::numeric_limits<float>::infinity() : rounded;
#endif
}

static bool check_attention(int tokens) {
    constexpr int tile = 256;
    constexpr float initial = 3.0f*0.6931f;
    float maximum = initial, sum = 0, vkq = 0, naive = 0;
    double reference = 0;
    for (int start = 0; start < tokens; start += tile) {
        const float next = fattn_limit_KQ_sum(maximum, sum);
        const float scale = std::exp(maximum - next);
        maximum = next;
        const float weight = std::exp(-maximum);
        const int count = std::min(tile, tokens - start);
        float batch = 0;
        for (int i = 0; i < count; ++i) {
            const float value = i % 2 ? 512.0f : 0.0f;
            reference += value;
            batch = fp16(batch + fp16(weight)*value);
            naive = fp16(naive + fp16(std::exp(-initial))*value);
        }
        vkq = fp16(fp16(vkq*scale) + batch);
        sum = sum*scale + count*weight;
    }
    reference /= tokens;
    const double error = std::abs(vkq/sum - reference)/reference;
    if (!(error < 1e-3) || std::isfinite(naive)) {
        std::fprintf(stderr, "T=%d relative error=%g naive=%g\n", tokens, error, naive);
        return false;
    }
    return true;
}

int main() {
    static_assert(fattn_limit_KQ_sum(0, 2) == 0);
    static_assert(fattn_limit_KQ_sum(0, 3) == 0.69314718f);
    if (!check_offsets() || !check_padding()) {
        std::fprintf(stderr, "Offset or MMQ padding check failed\n");
        return 1;
    }
    for (int tokens : {4096, 8192, 16384, 32768, 65536, 131072, 262144, 380160}) {
        if (!check_attention(tokens)) {
            return 1;
        }
    }
    return 0;
}
