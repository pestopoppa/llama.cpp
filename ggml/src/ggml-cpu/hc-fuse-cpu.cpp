// [C25-CPU-HC-FUSE] CPU port of the qwen4exp hyper-connection seam fusions (AK-ASM-H13b).
// Reuses the host-only C7R-hardened fixed-point planner in ../ggml-cuda/hc-fuse-plan.h and
// executes all 4 seam patterns (COMBINE, MIX_TAIL, RMS_GAMMA, SCALE_SILU) in parallel on CPU,
// eliding ~672-960 intermediate ops & threadpool barriers per Q38FN step. Default OFF
// (opt-in via GGML_CPU_HC_FUSE=1).

#include "ggml-cpu-impl.h"
#include "ggml-cpu.h"
#include "vec.h"
#include "../ggml-cuda/hc-fuse-plan.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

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

namespace {

inline uint64_t hc_hash_mix(uint64_t h, uint64_t x) {
    h ^= x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

// Single linear pass over graph metadata + data addresses (covers C7R rule-2 overlap invariants).
uint64_t hc_graph_topology_hash(const ggml_cgraph * g) {
    uint64_t h = 0xcbf29ce484222325ULL;
    h = hc_hash_mix(h, (uint64_t) g->n_nodes);
    h = hc_hash_mix(h, (uint64_t) g->n_leafs);
    h = hc_hash_mix(h, (uint64_t) (uintptr_t) g->nodes);
    h = hc_hash_mix(h, (uint64_t) (uintptr_t) g->use_counts);
    for (int i = 0; i < g->n_nodes; ++i) {
        const ggml_tensor * n = g->nodes[i];
        uint64_t opp = 0;
        memcpy(&opp, n->op_params, sizeof(opp));
        const uint64_t meta =
            ((uint64_t) (uint32_t) n->op << 32) |
            ((uint64_t) (uint32_t) n->type << 16) |
            (uint64_t) (n->flags & GGML_TENSOR_FLAG_OUTPUT);
        h = hc_hash_mix(h, (uint64_t) (uintptr_t) n);
        h = hc_hash_mix(h, (uint64_t) (uintptr_t) n->data);
        h = hc_hash_mix(h, meta);
        h = hc_hash_mix(h, (uint64_t) n->ne[0] ^ ((uint64_t) n->ne[1] << 21) ^ ((uint64_t) n->ne[2] << 42));
        h = hc_hash_mix(h, (uint64_t) n->ne[3]);
        h = hc_hash_mix(h, (uint64_t) (uintptr_t) n->src[0]);
        h = hc_hash_mix(h, (uint64_t) (uintptr_t) n->src[1]);
        h = hc_hash_mix(h, opp);
    }
    return h;
}

struct ggml_cpu_hc_entry {
    struct AnchorSlot {
        const ggml_tensor * key = nullptr;
        int32_t             idx = -1;
    };

    const ggml_cgraph *              cgraph    = nullptr;
    struct ggml_tensor * const *     nodes_ptr = nullptr;
    int                              n_nodes   = 0;
    int                              n_leafs   = 0;
    uint64_t                         topo_hash = 0;
    int                              n_unsafe  = 0;
    bool                             valid     = false;

    std::vector<ggml_tensor *>       skip_nodes;
    std::vector<ggml_tensor *>       anchor_nodes;
    std::vector<ggml_cuda_hc_anchor> anchors;
    std::vector<AnchorSlot>          ht;
    size_t                           ht_mask   = 0;

    bool matches(const ggml_cgraph * g, uint64_t th) const {
        return valid && cgraph == g && nodes_ptr == g->nodes &&
               n_nodes == g->n_nodes && n_leafs == g->n_leafs && topo_hash == th;
    }

    void build_from(const ggml_cgraph * g, uint64_t th, const ggml_cuda_hc_plan & plan) {
        cgraph    = g;
        nodes_ptr = g->nodes;
        n_nodes   = g->n_nodes;
        n_leafs   = g->n_leafs;
        topo_hash = th;
        n_unsafe  = plan.n_unsafe;
        valid     = true;

        skip_nodes.clear();
        anchor_nodes.clear();
        anchors.clear();
        ht.clear();
        ht_mask = 0;

        if (plan.anchors.empty()) {
            return;
        }

        skip_nodes.reserve(plan.skip.size());
        for (const ggml_tensor * t : plan.skip) {
            skip_nodes.push_back(const_cast<ggml_tensor *>(t));
        }

        const size_t na = plan.anchors.size();
        anchor_nodes.reserve(na);
        anchors.reserve(na);
        size_t cap = 16;
        while (cap < na * 4) {
            cap <<= 1;
        }
        ht.assign(cap, AnchorSlot{nullptr, -1});
        ht_mask = cap - 1;

        for (const auto & kv : plan.anchors) {
            const int32_t idx = (int32_t) anchors.size();
            anchor_nodes.push_back(const_cast<ggml_tensor *>(kv.first));
            anchors.push_back(kv.second);
            size_t slot = (((uint64_t) (uintptr_t) kv.first * 0x9e3779b97f4a7c15ULL) >> 32) & ht_mask;
            while (ht[slot].key != nullptr) {
                slot = (slot + 1) & ht_mask;
            }
            ht[slot] = AnchorSlot{kv.first, idx};
        }
    }

    inline const ggml_cuda_hc_anchor * find_anchor(const ggml_tensor * dst) const {
        if (ht.empty()) {
            return nullptr;
        }
        size_t slot = (((uint64_t) (uintptr_t) dst * 0x9e3779b97f4a7c15ULL) >> 32) & ht_mask;
        for (;;) {
            const ggml_tensor * k = ht[slot].key;
            if (k == dst) {
                return &anchors[ht[slot].idx];
            }
            if (k == nullptr) {
                return nullptr;
            }
            slot = (slot + 1) & ht_mask;
        }
    }

    void arm_flags() const {
        for (ggml_tensor * t : skip_nodes) {
            t->flags |= GGML_CPU_TFLAG_HC_SKIP;
        }
        for (ggml_tensor * t : anchor_nodes) {
            t->flags |= GGML_CPU_TFLAG_HC_ANCHOR;
        }
    }

    void clear_flags() const {
        for (ggml_tensor * t : skip_nodes) {
            t->flags &= ~GGML_CPU_TFLAG_HC_SKIP;
        }
        for (ggml_tensor * t : anchor_nodes) {
            t->flags &= ~GGML_CPU_TFLAG_HC_ANCHOR;
        }
    }
};

struct ggml_cpu_hc_cache {
    static constexpr int MAX_ENTRIES = 8;
    ggml_cpu_hc_entry   entries[MAX_ENTRIES];
    uint64_t            last_use[MAX_ENTRIES]    = {};
    int                 active_refs[MAX_ENTRIES] = {};
    uint64_t            tick = 0;
    ggml_cuda_hc_plan   scratch;
};

// Wave10 HC_FUSE V2.1: process-wide 8-entry LRU plan cache so disposable threadpools
// (e.g. llama-server without llama_attach_threadpool) reuse planned graphs across decode steps.
static std::mutex        g_hc_cache_mu;
static ggml_cpu_hc_cache g_hc_cache;

} // namespace

extern "C" void ggml_cpu_hc_fuse_setup(void ** plan_slot, struct ggml_cgraph * g) {
    if (!plan_slot || !g) {
        return;
    }
    *plan_slot = nullptr;
    if (!ggml_cpu_hc_fuse_enabled()) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_hc_cache_mu);
    auto * cache = &g_hc_cache;

    const uint64_t th = hc_graph_topology_hash(g);
    int hit_idx = -1;
    for (int i = 0; i < ggml_cpu_hc_cache::MAX_ENTRIES; ++i) {
        if (cache->entries[i].matches(g, th)) {
            hit_idx = i;
            break;
        }
    }
    if (hit_idx < 0) {
        int victim = -1;
        for (int i = 0; i < ggml_cpu_hc_cache::MAX_ENTRIES; ++i) {
            if (cache->active_refs[i] > 0) continue;
            if (!cache->entries[i].valid) { victim = i; break; }
            if (victim < 0 || cache->last_use[i] < cache->last_use[victim]) {
                victim = i;
            }
        }
        if (victim < 0) {
            return; // all 8 slots actively executing concurrently; run unfused safely
        }
        hit_idx = victim;
        ggml_hc_fuse_plan_build(g, /*rms_enabled=*/true, cache->scratch);
        cache->entries[hit_idx].build_from(g, th, cache->scratch);
        cache->scratch.skip.clear();
        cache->scratch.anchors.clear();
        cache->scratch.chains.clear();
    }
    cache->last_use[hit_idx] = ++cache->tick;
    ggml_cpu_hc_entry * entry = &cache->entries[hit_idx];
    if (entry->anchor_nodes.empty()) {
        return;
    }
    cache->active_refs[hit_idx]++;
    entry->arm_flags();
    *plan_slot = entry;

    static std::atomic<int> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) == 0 && getenv("GGML_CPU_HC_FUSE_QUIET") == nullptr) {
        fprintf(stderr, "[hc-fuse-cpu] engaged: %zu anchors, %zu elided ops (unsafe_dropped=%d)\n",
                entry->anchor_nodes.size(), entry->skip_nodes.size(), entry->n_unsafe);
    }
}

extern "C" void ggml_cpu_hc_fuse_teardown(void * plan_ptr) {
    if (!plan_ptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_hc_cache_mu);
    auto * entry = static_cast<ggml_cpu_hc_entry *>(plan_ptr);
    entry->clear_flags();
    const ptrdiff_t idx = entry - g_hc_cache.entries;
    if (idx >= 0 && idx < ggml_cpu_hc_cache::MAX_ENTRIES && g_hc_cache.active_refs[idx] > 0) {
        g_hc_cache.active_refs[idx]--;
    }
}

extern "C" void ggml_cpu_hc_fuse_free(void * plan_ptr) {
    // Entries are owned by process-wide LRU cache g_hc_cache; plan_ptr is non-owning.
    (void) plan_ptr;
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
    const auto * entry = static_cast<const ggml_cpu_hc_entry *>(plan_ptr);
    const ggml_cuda_hc_anchor * an_ptr = entry->find_anchor(dst);
    GGML_ASSERT(an_ptr != nullptr);
    const ggml_cuda_hc_anchor & an = *an_ptr;

    const int ith = params->ith;
    const int nth = params->nth;

    switch (an.kind) {
        case HC_FUSE_COMBINE: {
            const int64_t E = dst->ne[0];
            const int64_t H = dst->ne[1];
            const int64_t T = dst->ne[2];
            const int64_t N = E * H * T;
            // 64-byte (16-float) alignment eliminates cross-core false sharing across 48T/96T
            const int64_t n16 = (N + 15) / 16;
            const int64_t i0 = std::min<int64_t>(N, ((n16 * ith) / nth) * 16);
            const int64_t i1 = std::min<int64_t>(N, ((n16 * (ith + 1)) / nth) * 16);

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
                int64_t j = 0;
#if defined(__AVX512F__)
                if (!params->use_ref) {
                    const __m512 vw = _mm512_set1_ps(w);
                    for (; j + 15 < len; j += 16) {
                        const __m512 prod = _mm512_mul_ps(_mm512_loadu_ps(b_p + j), vw);
                        _mm512_storeu_ps(o_p + j, _mm512_add_ps(_mm512_loadu_ps(r_p + j), prod));
                    }
                }
#endif
                for (; j < len; ++j) {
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
            alignas(64) float acc[TILE];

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
                    int64_t j = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                    if (!params->use_ref) {
                        for (; j + 15 < len; j += 16) {
                            const __m512 vu   = _mm512_loadu_ps(u_p + j);
                            const __m512 vx   = _mm512_loadu_ps(x_p + j);
                            const __m512 vsg  = ggml_v_sigmoid(vu);
                            const __m512 vacc = _mm512_load_ps(acc + j);
                            _mm512_store_ps(acc + j, _mm512_add_ps(vacc, _mm512_mul_ps(vx, vsg)));
                        }
                    }
#elif defined(__AVX2__) && defined(__FMA__)
                    if (!params->use_ref) {
                        for (; j + 7 < len; j += 8) {
                            const __m256 vu   = _mm256_loadu_ps(u_p + j);
                            const __m256 vx   = _mm256_loadu_ps(x_p + j);
                            const __m256 vsg  = ggml_v_sigmoid(vu);
                            const __m256 vacc = _mm256_load_ps(acc + j);
                            _mm256_store_ps(acc + j, _mm256_add_ps(vacc, _mm256_mul_ps(vx, vsg)));
                        }
                    }
#endif
                    for (; j < len; ++j) {
                        const float sg   = 1.0f / (1.0f + expf(-u_p[j]));
                        const float prod = x_p[j] * sg;
                        acc[j] = acc[j] + prod;
                    }
                }
                float * o_p = out + pos;
                int64_t j = 0;
#if defined(__AVX512F__)
                if (!params->use_ref) {
                    const __m512 vhf = _mm512_set1_ps(hf);
                    for (; j + 15 < len; j += 16) {
                        _mm512_storeu_ps(o_p + j, _mm512_div_ps(_mm512_load_ps(acc + j), vhf));
                    }
                }
#endif
                for (; j < len; ++j) {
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

#if defined(__AVX512F__)
            // K-split small-row-count RMS_GAMMA (e.g. T=1 -> nr=4 across 48/96T) with AVX-512 FP64 reduction.
            if (!params->use_ref && nr > 0 && nr <= 16 && nth >= 2 * nr && E >= 1024 &&
                    params->wdata != nullptr && params->wsize >= (size_t) nth * sizeof(double)) {
                const int64_t k_splits = nth / nr;
                const int64_t n_active = nr * k_splits;
                double * partials = (double *) params->wdata;
                if (ith < n_active) {
                    const int64_t r  = ith / k_splits;
                    const int64_t ks = ith % k_splits;
                    const float * xr = x + r * E;
                    const int64_t k0 = (E * ks) / k_splits;
                    const int64_t k1 = (E * (ks + 1)) / k_splits;

                    __m512d vsum0 = _mm512_setzero_pd();
                    __m512d vsum1 = _mm512_setzero_pd();
                    int64_t k = k0;
                    for (; k + 15 < k1; k += 16) {
                        const __m512d d0 = _mm512_cvtps_pd(_mm256_loadu_ps(xr + k));
                        const __m512d d1 = _mm512_cvtps_pd(_mm256_loadu_ps(xr + k + 8));
                        vsum0 = _mm512_fmadd_pd(d0, d0, vsum0);
                        vsum1 = _mm512_fmadd_pd(d1, d1, vsum1);
                    }
                    double sum_local = _mm512_reduce_add_pd(_mm512_add_pd(vsum0, vsum1));
                    for (; k < k1; ++k) {
                        sum_local += (double) xr[k] * (double) xr[k];
                    }
                    partials[ith] = sum_local;
                }
                ggml_barrier(params->threadpool);
                if (ith < n_active) {
                    const int64_t r  = ith / k_splits;
                    const int64_t ks = ith % k_splits;
                    const int64_t h  = r % H;
                    const float * xr = x   + r * E;
                    const float * gr = gam + h * E;
                    float       * yr = out + r * E;

                    double sum = 0.0;
                    for (int64_t s = 0; s < k_splits; ++s) {
                        sum += partials[r * k_splits + s];
                    }
                    const float mean  = (float) (sum / E);
                    const float scale = 1.0f / sqrtf(mean + eps);
                    const __m512 vscale = _mm512_set1_ps(scale);

                    const int64_t k0 = (E * ks) / k_splits;
                    const int64_t k1 = (E * (ks + 1)) / k_splits;
                    int64_t k = k0;
                    for (; k + 15 < k1; k += 16) {
                        const __m512 vx = _mm512_loadu_ps(xr + k);
                        const __m512 vg = _mm512_loadu_ps(gr + k);
                        _mm512_storeu_ps(yr + k, _mm512_mul_ps(_mm512_mul_ps(vx, vscale), vg));
                    }
                    for (; k < k1; ++k) {
                        yr[k] = (xr[k] * scale) * gr[k];
                    }
                }
                break;
            }
#endif
            const int64_t r0 = (nr * ith) / nth;
            const int64_t r1 = (nr * (ith + 1)) / nth;
            for (int64_t r = r0; r < r1; ++r) {
                const int64_t h   = r % H;
                const float * xr  = x   + r * E;
                const float * gr  = gam + h * E;
                float       * yr  = out + r * E;

                ggml_float sum = 0.0;
                int64_t e = 0;
#if defined(__AVX512F__)
                if (!params->use_ref) {
                    __m512d vsum0 = _mm512_setzero_pd();
                    __m512d vsum1 = _mm512_setzero_pd();
                    for (; e + 15 < E; e += 16) {
                        const __m512d d0 = _mm512_cvtps_pd(_mm256_loadu_ps(xr + e));
                        const __m512d d1 = _mm512_cvtps_pd(_mm256_loadu_ps(xr + e + 8));
                        vsum0 = _mm512_fmadd_pd(d0, d0, vsum0);
                        vsum1 = _mm512_fmadd_pd(d1, d1, vsum1);
                    }
                    sum = _mm512_reduce_add_pd(_mm512_add_pd(vsum0, vsum1));
                } else
#endif
                {
                    double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0, sum3 = 0.0;
                    double sum4 = 0.0, sum5 = 0.0, sum6 = 0.0, sum7 = 0.0;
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
                    sum = sum0;
                    sum += sum1; sum += sum2; sum += sum3;
                    sum += sum4; sum += sum5; sum += sum6; sum += sum7;
                }
                for (; e < E; ++e) {
                    sum += (ggml_float) (xr[e] * xr[e]);
                }
                const float mean  = (float) (sum / E);
                const float scale = 1.0f / sqrtf(mean + eps);
                int64_t j = 0;
#if defined(__AVX512F__)
                if (!params->use_ref) {
                    const __m512 vscale = _mm512_set1_ps(scale);
                    for (; j + 15 < E; j += 16) {
                        const __m512 vx = _mm512_loadu_ps(xr + j);
                        const __m512 vg = _mm512_loadu_ps(gr + j);
                        _mm512_storeu_ps(yr + j, _mm512_mul_ps(_mm512_mul_ps(vx, vscale), vg));
                    }
                }
#endif
                for (; j < E; ++j) {
                    yr[j] = (xr[j] * scale) * gr[j];
                }
            }
        } break;

        case HC_FUSE_SCALE_SILU: {
            const int64_t N  = ggml_nelements(dst);
            int64_t i0, i1;
            if (N <= 1024) {
                // Keep tiny [320, 1] HC bottleneck in core 0 L1d (avoids 20-CCD dirty line scatter)
                if (ith != 0) break;
                i0 = 0;
                i1 = N;
            } else {
                const int64_t n16 = (N + 15) / 16;
                i0 = std::min<int64_t>(N, ((n16 * ith) / nth) * 16);
                i1 = std::min<int64_t>(N, ((n16 * (ith + 1)) / nth) * 16);
            }

            const float * x   = (const float *) an.a->data;
            float       * out = (float *)       dst->data;

            constexpr int64_t TILE = 256;
            alignas(64) float tmp[TILE];
            for (int64_t pos = i0; pos < i1; pos += TILE) {
                const int64_t len = std::min<int64_t>(TILE, i1 - pos);
                if (an.b1 != 0.0f) {
                    ggml_vec_mad1_f32((int) len, tmp, x + pos, an.s1, an.b1);
                } else {
                    const float * x_p = x + pos;
                    int64_t j = 0;
#if defined(__AVX512F__)
                    if (!params->use_ref) {
                        const __m512 vs1 = _mm512_set1_ps(an.s1);
                        for (; j + 15 < len; j += 16) {
                            _mm512_store_ps(tmp + j, _mm512_mul_ps(_mm512_loadu_ps(x_p + j), vs1));
                        }
                    }
#endif
                    for (; j < len; ++j) {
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
