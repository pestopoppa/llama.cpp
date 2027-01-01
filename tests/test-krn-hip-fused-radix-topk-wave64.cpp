#include "../ggml/src/ggml-cuda/topk-radix-wave64.h"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>

static void check(bool ok, const char * message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

static float from_bits(uint32_t bits) {
    float x;
    std::memcpy(&x, &bits, sizeof(x));
    return x;
}

static void compare(const std::vector<float> & row, int k, int expected_passes = 0) {
    std::vector<int32_t> expected(row.size()), actual;
    std::iota(expected.begin(), expected.end(), 0);
    auto key = [&](int i) { return topk_float_to_ordered_u32(row[i]); };
    std::stable_sort(expected.begin(), expected.end(), [&](int a, int b) { return key(a) > key(b); });
    const bool split = k < (int) row.size() && key(expected[k - 1]) == key(expected[k]);
    expected.resize(k);
    // Whole bins emit in column order. A split cutoff puts the winning ties last.
    const uint32_t cutoff = key(expected.back());
    std::sort(expected.begin(), expected.end(), [&](int a, int b) {
        if (split && (key(a) == cutoff) != (key(b) == cutoff)) {
            return key(a) > cutoff;
        }
        return a < b;
    });
    const int passes = topk_radix_3pass_reference(row.data(), (int) row.size(), k, actual);
    check(!expected_passes || passes == expected_passes, "unexpected radix pass count");
    check(actual == expected, "selection or emission order differs from stable oracle");
}

static void set_flag(const char * value) {
#ifdef _WIN32
    _putenv_s("GGML_HIP_TOPK_RADIX_FUSED", value ? value : "");
#else
    if (value) {
        setenv("GGML_HIP_TOPK_RADIX_FUSED", value, 1);
    } else {
        unsetenv("GGML_HIP_TOPK_RADIX_FUSED");
    }
#endif
}

int main() {
    set_flag(nullptr);
    check(!ggml_hip_topk_radix_fused_enabled(), "fused radix must default off");
    set_flag("1");
    check(ggml_hip_topk_radix_fused_enabled(), "opt-in failed");
    set_flag("0");
    check(!ggml_hip_topk_radix_fused_enabled(), "explicit opt-out failed");

    const float inf = std::numeric_limits<float>::infinity();
    const float tiny = std::numeric_limits<float>::denorm_min();
    const std::vector<float> ordered = {
        from_bits(0xffc00002u), from_bits(0xffc00001u), -inf, -2, -1, -tiny, -0.0f,
        0.0f, tiny, 1, 2, inf, from_bits(0x7fc00001u), from_bits(0x7fc00002u),
    };
    for (size_t i = 1; i < ordered.size(); ++i) {
        check(topk_float_to_ordered_u32(ordered[i - 1]) < topk_float_to_ordered_u32(ordered[i]),
              "incorrect float bit order");
    }
    for (int k = 1; k <= (int) ordered.size(); ++k) {
        compare(ordered, k);
    }
    compare({ 1, 2, 1, 2, -1 }, 2, 1);
    compare({ 1, from_bits(0x3f800400u), 1 }, 1, 2);
    compare({ 1, from_bits(0x3f800001u), 1 }, 1, 3);
    compare(std::vector<float>(4099, -3), 2048, 3);
    std::vector<float> bimodal(8195, 1);
    for (size_t i = 2; i < bimodal.size(); i += 5) {
        bimodal[i] = 4;
    }
    compare(bimodal, 2048, 3);
    compare(bimodal, 64, 3);

    std::mt19937 rng(36394);
    std::uniform_real_distribution<float> dist(-10, 10);
    for (int n : { 248320, 32768, 65536 }) {
        std::vector<float> row(n);
        std::generate(row.begin(), row.end(), [&] { return dist(rng); });
        if (n == 248320) {
            compare(row, 40);
            compare(row, 64);
        } else {
            compare(row, n == 32768 ? 16 : 2048);
        }
    }
    return 0;
}
