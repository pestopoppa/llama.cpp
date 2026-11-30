// [C25-CPU-HC-FUSE] CPU port of the qwen4exp hyper-connection seam fusions (AK-ASM-H13b).
// Reuses the host-only C7R-hardened fixed-point planner in ../ggml-cuda/hc-fuse-plan.h and
// executes all 4 seam patterns (COMBINE, MIX_TAIL, RMS_GAMMA, SCALE_SILU) in parallel on CPU,
// eliding ~672-960 intermediate ops & threadpool barriers per Q38FN step. Default OFF
// (opt-in via GGML_CPU_HC_FUSE=1).

#include "ggml-cpu-impl.h"
#include "ggml-cpu.h"
#include "vec.h"
#include "../ggml-cuda/hc-fuse-plan.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static std::atomic<int>       g_cpu_hc_fuse_flag{-1};
static std::atomic<long long> g_cpu_hc_fuse_hits{0};

extern "C" void ggml_cpu_set_hc_fuse(int on) {
    g_cpu_hc_fuse_flag.store(on ? 1 : 0, std::memory_order_relaxed);
}

static bool ggml_cpu_hc_fuse_enabled(void) {
    int v = g_cpu_hc_fuse_flag.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_HC_FUSE");
        v = (e != nullptr && atoi(e) != 0) ? 1 : 0;
        g_cpu_hc_fuse_flag.store(v, std::memory_order_relaxed);
        if (v != 0 && getenv("GGML_CPU_HC_FUSE_QUIET") == nullptr) {
            fprintf(stderr, "[hc-fuse-cpu] GGML_CPU_HC_FUSE enabled\n");
        }
    }
    return v != 0;
}

extern "C" long long ggml_cpu_hc_fuse_count(void) {
    return g_cpu_hc_fuse_hits.load(std::memory_order_relaxed);
}

extern "C" void ggml_cpu_hc_fuse_setup(void ** plan_slot, struct ggml_cgraph * g) {
    if (!plan_slot || !g || !ggml_cpu_hc_fuse_enabled()) {
        return;
    }
    auto * plan = static_cast<ggml_cuda_hc_plan *>(*plan_slot);
    if (plan == nullptr) {
        plan = new ggml_cuda_hc_plan();
        *plan_slot = plan;
    }
    ggml_hc_fuse_plan_build(g, /*rms_enabled=*/true, *plan);
    if (plan->anchors.empty()) {
        return;
    }
    for (const ggml_tensor * t : plan->skip) {
        const_cast<ggml_tensor *>(t)->flags |= GGML_CPU_TFLAG_HC_SKIP;
    }
    for (const auto & kv : plan->anchors) {
        const_cast<ggml_tensor *>(kv.first)->flags |= GGML_CPU_TFLAG_HC_ANCHOR;
    }
    static std::atomic<int> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) == 0 && getenv("GGML_CPU_HC_FUSE_QUIET") == nullptr) {
        fprintf(stderr, "[hc-fuse-cpu] engaged: %zu anchors, %zu elided ops (unsafe_dropped=%d)\n",
                plan->anchors.size(), plan->skip.size(), plan->n_unsafe);
    }
}

extern "C" void ggml_cpu_hc_fuse_teardown(void * plan_ptr) {
    if (!plan_ptr) {
        return;
    }
    auto * plan = static_cast<ggml_cuda_hc_plan *>(plan_ptr);
    for (const ggml_tensor * t : plan->skip) {
        const_cast<ggml_tensor *>(t)->flags &= ~GGML_CPU_TFLAG_HC_SKIP;
    }
    for (const auto & kv : plan->anchors) {
        const_cast<ggml_tensor *>(kv.first)->flags &= ~GGML_CPU_TFLAG_HC_ANCHOR;
    }
    plan->skip.clear();
    plan->anchors.clear();
    plan->chains.clear();
}

extern "C" void ggml_cpu_hc_fuse_free(void * plan_ptr) {
    delete static_cast<ggml_cuda_hc_plan *>(plan_ptr);
}

extern "C"
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
void ggml_cpu_hc_fuse_run(
        const struct ggml_compute_params * params,
        struct ggml_tensor * dst,
        const void * plan_ptr) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    GGML_ASSERT(plan_ptr != nullptr);
    const auto * plan = static_cast<const ggml_cuda_hc_plan *>(plan_ptr);
    const auto it = plan->anchors.find(dst);
    GGML_ASSERT(it != plan->anchors.end());
    const ggml_cuda_hc_anchor & an = it->second;

    const int ith = params->ith;
    const int nth = params->nth;

    switch (an.kind) {
        case HC_FUSE_COMBINE: {
            const int64_t E = dst->ne[0];
            const int64_t H = dst->ne[1];
            const int64_t T = dst->ne[2];
            const int64_t N = E * H * T;
            const int64_t i0 = (N * ith) / nth;
            const int64_t i1 = (N * (ith + 1)) / nth;

            const float * res = (const float *) an.a->data;
            const float * bo  = (const float *) an.b->data;
            const float * inj = (const float *) an.c->data;
            float       * out = (float *)       dst->data;

            int64_t pos = i0;
            while (pos < i1) {
                const int64_t th  = pos / E;
                const int64_t e0  = pos - th * E;
                const int64_t len = std::min<int64_t>(E - e0, i1 - pos);
                const int64_t t   = th / H;

                float u = 0.0f;
                if (an.b1 != 0.0f) {
                    ggml_vec_mad1_f32(1, &u, &inj[th], an.s1, an.b1);
                } else {
                    u = inj[th] * an.s1;
                }
                const float sg = 1.0f / (1.0f + expf(-u));
                float w = 0.0f;
                if (an.b2 != 0.0f) {
                    ggml_vec_mad1_f32(1, &w, &sg, an.s2, an.b2);
                } else {
                    w = sg * an.s2;
                }

                const float * r_p = res + pos;
                const float * b_p = bo  + t * E + e0;
                float       * o_p = out + pos;
                for (int64_t j = 0; j < len; ++j) {
                    const float prod = b_p[j] * w;
                    o_p[j] = r_p[j] + prod;
                }
                pos += len;
            }
        } break;

        case HC_FUSE_MIX_TAIL: {
            const int64_t E = dst->ne[0];
            const int64_t T = dst->ne[2];
            const int64_t H = ggml_nelements(an.a) / (E * T);
            const int64_t N = E * T;
            const int64_t n16 = (N + 15) / 16;
            const int64_t i0 = std::min<int64_t>(N, ((n16 * ith) / nth) * 16);
            const int64_t i1 = std::min<int64_t>(N, ((n16 * (ith + 1)) / nth) * 16);

            const float * xn  = (const float *) an.a->data;
            const float * u   = (const float *) an.b->data;
            float       * out = (float *)       dst->data;
            const float   hf  = (float) H;

            constexpr int64_t TILE = 256;
            float acc[TILE];

            int64_t pos = i0;
            while (pos < i1) {
                const int64_t t   = pos / E;
                const int64_t e0  = pos - t * E;
                const int64_t len = std::min<int64_t>({ TILE, E - e0, i1 - pos });

                memset(acc, 0, (size_t) len * sizeof(float));
                for (int64_t h = 0; h < H; ++h) {
                    const int64_t off = (t * H + h) * E + e0;
                    const float * u_p = u + off;
                    const float * x_p = xn + off;
                    for (int64_t j = 0; j < len; ++j) {
                        const float sg   = 1.0f / (1.0f + expf(-u_p[j]));
                        const float prod = x_p[j] * sg;
                        acc[j] = acc[j] + prod;
                    }
                }
                float * o_p = out + pos;
                for (int64_t j = 0; j < len; ++j) {
                    o_p[j] = acc[j] / hf;
                }
                pos += len;
            }
        } break;

        case HC_FUSE_RMS_GAMMA: {
            const ggml_tensor * rms = an.c;
            const ggml_tensor * x_t = rms->src[0];
            const int64_t E  = rms->ne[0];
            const int64_t H  = rms->ne[1];
            const int64_t T  = rms->ne[2];
            const int64_t nr = H * T;

            float eps = 0.0f;
            memcpy(&eps, rms->op_params, sizeof(float));

            const float * x   = (const float *) x_t->data;
            const float * gam = (const float *) an.b->data;
            float       * out = (float *)       dst->data;

            const int64_t r0 = (nr * ith) / nth;
            const int64_t r1 = (nr * (ith + 1)) / nth;
            for (int64_t r = r0; r < r1; ++r) {
                const int64_t h   = r % H;
                const float * xr  = x   + r * E;
                const float * gr  = gam + h * E;
                float       * yr  = out + r * E;

                double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0, sum3 = 0.0;
                double sum4 = 0.0, sum5 = 0.0, sum6 = 0.0, sum7 = 0.0;
                int64_t e = 0;
                for (; e + 7 < E; e += 8) {
                    sum0 += (double) (xr[e + 0] * xr[e + 0]);
                    sum1 += (double) (xr[e + 1] * xr[e + 1]);
                    sum2 += (double) (xr[e + 2] * xr[e + 2]);
                    sum3 += (double) (xr[e + 3] * xr[e + 3]);
                    sum4 += (double) (xr[e + 4] * xr[e + 4]);
                    sum5 += (double) (xr[e + 5] * xr[e + 5]);
                    sum6 += (double) (xr[e + 6] * xr[e + 6]);
                    sum7 += (double) (xr[e + 7] * xr[e + 7]);
                }
                ggml_float sum = sum0;
                sum += sum1; sum += sum2; sum += sum3;
                sum += sum4; sum += sum5; sum += sum6; sum += sum7;
                for (; e < E; ++e) {
                    sum += (ggml_float) (xr[e] * xr[e]);
                }
                const float mean  = (float) (sum / E);
                const float scale = 1.0f / sqrtf(mean + eps);
                for (int64_t j = 0; j < E; ++j) {
                    yr[j] = (xr[j] * scale) * gr[j];
                }
            }
        } break;

        case HC_FUSE_SCALE_SILU: {
            const int64_t N  = ggml_nelements(dst);
            const int64_t n16 = (N + 15) / 16;
            const int64_t i0 = std::min<int64_t>(N, ((n16 * ith) / nth) * 16);
            const int64_t i1 = std::min<int64_t>(N, ((n16 * (ith + 1)) / nth) * 16);

            const float * x   = (const float *) an.a->data;
            float       * out = (float *)       dst->data;

            constexpr int64_t TILE = 256;
            float tmp[TILE];
            for (int64_t pos = i0; pos < i1; pos += TILE) {
                const int64_t len = std::min<int64_t>(TILE, i1 - pos);
                if (an.b1 != 0.0f) {
                    ggml_vec_mad1_f32((int) len, tmp, x + pos, an.s1, an.b1);
                } else {
                    const float * x_p = x + pos;
                    for (int64_t j = 0; j < len; ++j) {
                        tmp[j] = x_p[j] * an.s1;
                    }
                }
                ggml_vec_silu_f32((int) len, out + pos, tmp);
            }
        } break;
    }

    if (ith == 0) {
        g_cpu_hc_fuse_hits.fetch_add(1, std::memory_order_relaxed);
    }
}
