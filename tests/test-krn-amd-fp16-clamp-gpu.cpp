#include "../ggml/src/ggml-cuda/fp16-clamp.h"
#include "../ggml/src/ggml-cuda/amd-fp16-soa-mfma.cuh"
#include "../ggml/src/ggml-cuda/amd-moe-group-offload.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed: %s\n", #expr); return 1; } } while (0)

int main() {
    unsetenv("GGML_HIP_FP16_CLAMP");
    unsetenv("GGML_HIP_AMD_SOA_FP16_MFMA");
    unsetenv("GGML_HIP_MOE_HIT_THRESH");
    CHECK(!ggml_hip_fp16_clamp_enabled() && !amd_soa::enabled());
    CHECK(amd_moe::hit_threshold() == 4);
    for (float x : {-65504.f, -1.25f, -0.f, 0.f, 3.125f, 65504.f}) {
        const float y = ggml_hip_clamp_fp16_val(x);
        CHECK(std::memcmp(&x, &y, sizeof(x)) == 0);
    }
    CHECK(std::isnan(ggml_hip_clamp_fp16_val(NAN)));
    for (float x : {-1e6f, -70000.f, 70000.f, 1e6f}) {
        const float y = float(_Float16(ggml_hip_clamp_fp16_val(x)));
        CHECK(std::isinf(float(_Float16(x))));
        CHECK(std::isfinite(y) && y == std::copysign(65504.f, x));
    }

    _Float16 x[128], scales[] = {1, 2, 3, 4};
    int8_t q[128];
    std::fill_n(x, 128, 0.5f);
    std::fill_n(q, 128, -2);
    float partial[3];
    CHECK(amd_soa::reference(x, q, scales, 4, 3, partial) == -320);
    CHECK(partial[0] == -160 && partial[1] == -64 && partial[2] == -96);
    int order[] = {0, 1, 2};
    const float values[] = {1e20f, -1e20f, 3.f};
    do {
        for (int i : order) {
            partial[i] = values[i];
        }
        CHECK(amd_soa::reduce(partial, 1, 3) == 3.f);
    } while (std::next_permutation(order, order+3));

    float gate[48], up[48], out[48] = {}, silu[48];
    for (int i = 0; i < 48; ++i) {
        gate[i] = (i-24)*0.25f;
        up[i] = i-10.f;
        silu[i] = gate[i] / (1.f + std::exp(-gate[i]));
    }
    amd_moe::swiglu_tile(gate, up, out, 16, 3);
    for (int i = 0; i < 48; ++i) {
        CHECK(std::fabs(out[i] - silu[i]*up[i]) < 1e-5f);
    }
    const int hits[] = {0, 3, 4, 17, 5};
    const int streams[] = {-1, -1, 0, 1, 0};
    int seen[5] = {};
    bool ok = true;
    amd_moe::plan_layer(hits, 5, [&](int e, int first, int count, int stream) {
        ok &= stream == streams[e] && first == seen[e] && count == std::min(16, hits[e]-first);
        seen[e] += count;
    });
    CHECK(ok && std::equal(seen, seen+5, hits));
    setenv("GGML_HIP_MOE_HIT_THRESH", "7", 1);
    CHECK(amd_moe::hit_threshold() == 7);
    return 0;
}
