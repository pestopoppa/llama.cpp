#include "rope-lofar.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static void check_bits(float actual, float expected, const char * check, int32_t pos, int32_t pair) {
    if (std::memcmp(&actual, &expected, sizeof(float)) != 0) {
        std::fprintf(stderr, "%s at position %d, pair %d: got %a, expected %a\n",
                     check, pos, pair, actual, expected);
        std::exit(EXIT_FAILURE);
    }
}

int main() {
    constexpr int32_t n_dims = 128;
    const ggml_hip_rope_lofar_cfg defaults;
    ggml_hip_rope_lofar_cfg empty_band = defaults;
    empty_band.enabled = true;
    ggml_hip_rope_lofar_cfg drop = empty_band;
    drop.band_lo = 32;
    drop.band_hi = 48;
    ggml_hip_rope_lofar_cfg disabled_band = drop;
    disabled_band.enabled = false;
    ggml_hip_rope_lofar_cfg attenuate = drop;
    attenuate.band_scale = 0.25f;
    ggml_hip_rope_lofar_cfg sink_only = drop;
    sink_only.near_window = 0;

    for (int32_t pair = 0; pair < n_dims / 2; ++pair) {
        const float frequency = std::pow(10000.0f, -2.0f * pair / n_dims);
        const bool in_band = pair >= 32 && pair < 48;
        for (int32_t pos = -1; pos <= 4096; ++pos) {
            const float theta = pos == 0 ? -0.0f : pos * frequency;
            const bool drop_far = in_band && pos >= 2048;
            check_bits(ggml_hip_rope_lofar_effective_theta(theta, pos, pair, defaults),
                       theta, "default off", pos, pair);
            check_bits(ggml_hip_rope_lofar_effective_theta(theta, pos, pair, disabled_band),
                       theta, "disabled configured band", pos, pair);
            check_bits(ggml_hip_rope_lofar_effective_theta(theta, pos, pair, empty_band),
                       theta, "empty band", pos, pair);
            check_bits(ggml_hip_rope_lofar_effective_theta(theta, pos, pair, sink_only),
                       in_band && pos >= 4 ? 0.0f : theta, "sink boundary", pos, pair);
            check_bits(ggml_hip_rope_lofar_effective_theta(theta, pos, pair, drop),
                       drop_far ? 0.0f : theta, "hard drop", pos, pair);
            check_bits(ggml_hip_rope_lofar_effective_theta(theta, pos, pair, attenuate),
                       drop_far ? theta * 0.25f : theta, "attenuation", pos, pair);
        }

        // At freq_scale = 0.5, YaRN blends between half and full phase across the ramp.
        const float mix = ggml_hip_rope_yarn_ramp(pair, n_dims, 1.0f, 16.0f, 48.0f);
        const float expected_mix = pair <= 16 ? 1.0f : pair >= 48 ? 0.0f : (48 - pair) / 32.0f;
        check_bits(mix, expected_mix, "YaRN extrapolation mix", 2048, pair);
        check_bits(ggml_hip_rope_lofar_effective_theta(1.0f, 2048, pair, drop),
                   in_band ? 0.0f : 1.0f, "LoFaR phase multiplier", 2048, pair);
        check_bits(0.5f * (1.0f - mix) + mix, 0.5f + 0.5f * expected_mix,
                   "YaRN phase multiplier", 2048, pair);
    }
}
