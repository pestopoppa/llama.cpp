#include "../ggml/src/ggml-cuda/fattn-wavefit.h"

#include <cstdio>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::exit(1); } } while (0)

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    CHECK(_putenv_s(name, value ? value : "") == 0);
#else
    CHECK((value ? setenv(name, value, 1) : unsetenv(name)) == 0);
#endif
}

static void check_mixed(const std::vector<int> & lengths) {
    const auto plan = ggml_hip_wavefit_plan_mixed(lengths, 16, 2, 104, {});
    const int capacity = plan.chosen_wave_budget*208;
    CHECK(plan.seq_splits.size() == lengths.size());
    CHECK(plan.total_ctas <= capacity);
    CHECK(plan.rounded_waves == (plan.total_ctas + 207)/208);

    // Independent linear search for the first feasible tile cap.
    for (int p = 1; p <= lengths.back(); ++p) {
        int total = 0;
        std::vector<int> splits;
        for (int length : lengths) {
            splits.push_back((length + p - 1)/p);
            total += 16*splits.back();
        }
        if (total <= capacity) {
            CHECK(p == plan.p_max);
            CHECK(total == plan.total_ctas);
            CHECK(splits == plan.seq_splits);
            CHECK(std::is_sorted(splits.begin(), splits.end()));
            const double us = 3.5 + plan.rounded_waves*p*0.22 + 1.8 + splits.back()*0.14;
            CHECK(std::abs(us - plan.est_us) < 1e-9);
            return;
        }
    }
    CHECK(false);
}

int main() {
    set_env("GGML_HIP_FATTN_WAVEFIT", nullptr);
    set_env("GGML_HIP_FATTN_WAVEFIT_INPLACE", nullptr);
    CHECK(!ggml_hip_fattn_wavefit_enabled());
    CHECK(!ggml_hip_fattn_wavefit_inplace_enabled());
    set_env("GGML_HIP_FATTN_WAVEFIT_INPLACE", "1");
    set_env("GGML_HIP_FATTN_WAVEFIT", "0");
    CHECK(!ggml_hip_fattn_wavefit_inplace_enabled());
    set_env("GGML_HIP_FATTN_WAVEFIT", "1");
    CHECK(ggml_hip_fattn_wavefit_inplace_enabled());
    set_env("GGML_HIP_FATTN_WAVEFIT_INPLACE", "0");
    CHECK(!ggml_hip_fattn_wavefit_inplace_enabled());

    set_env("GGML_HIP_WAVEFIT_T_FIX", "2");
    set_env("GGML_HIP_WAVEFIT_T_TILE", "0.5");
    set_env("GGML_HIP_WAVEFIT_T_RED_BASE", "nan");
    set_env("GGML_HIP_WAVEFIT_T_RED_SPLIT", "0.25");
    set_env("GGML_HIP_WAVEFIT_TIE_PCT", "0");
    const auto params = ggml_hip_wavefit_params::from_env();
    CHECK(params.t_fix_us == 2 && params.t_tile_us == 0.5 && params.t_red_base_us == 1.8);
    CHECK(params.t_red_per_split_us == 0.25 && params.tie_pct == 0);

    check_mixed({512, 1024, 8192, 65536});
    check_mixed({128, 256, 512, 32768});
    // The clipped uniform candidate saves enough reduction time to beat the tighter tile cap.
    const auto uniform = ggml_hip_wavefit_plan_mixed({43, 129}, 2, 2, 104, {});
    CHECK(uniform.seq_splits == std::vector<int>({43, 61}));
    CHECK(uniform.p_max == 3 && uniform.total_ctas == 208);

    const auto full = ggml_hip_wavefit_plan_mixed({1}, 208, 2, 104, {});
    const auto over = ggml_hip_wavefit_plan_mixed({1}, 209, 2, 104, {});
    CHECK(full.rounded_waves == 1 && over.rounded_waves == 2);
    CHECK(std::abs(over.est_us - full.est_us - 0.22) < 1e-9);

    ggml_hip_wavefit_params strict;
    strict.tie_pct = 0;
    const auto fastest = ggml_hip_wavefit_plan_mixed({697}, 24, 2, 104, strict);
    const auto tied = ggml_hip_wavefit_plan_mixed({697}, 24, 2, 104, {});
    CHECK(fastest.seq_splits[0] == 17 && tied.seq_splits[0] == 8);
    CHECK(tied.est_us > fastest.est_us && tied.est_us <= fastest.est_us*1.015);

    for (int len : {1, 2, 31, 256, 697, 8192, INT_MAX}) {
        const int splits = ggml_hip_wavefit_parallel_blocks(48, len, 2, 104, {});
        CHECK(splits >= 1 && splits <= len);
        CHECK(ggml_hip_wavefit_plan_mixed({len}, 48, 2, 104, {}).seq_splits[0] == splits);
        CHECK(ggml_hip_wavefit_plan_mixed({len, len, len}, 16, 2, 104, {}).seq_splits == std::vector<int>(3, splits));
    }
    CHECK(ggml_hip_wavefit_parallel_blocks(0, 0, 0, 0, {}) == 1);
    CHECK(ggml_hip_wavefit_plan_mixed({}, 16, 2, 104, {}).seq_splits.empty());
    const auto huge = ggml_hip_wavefit_plan_mixed(std::vector<int>(10000, 512), 16, 2, 104, {});
    CHECK(huge.seq_splits == std::vector<int>(10000, 1));
    CHECK(huge.p_max == 512 && huge.total_ctas == 160000 && huge.rounded_waves == 770);
    std::puts("WaveFit split-KV tests passed");
}
