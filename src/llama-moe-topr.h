// MOE-TOPR-CORRECTION-KLD-PROBE-1: CPU-only, opt-in (LLAMA_MOE_TOPR_PROBE=1). The top-r routed experts of a
// token use the HIGH expert weights, the rest the LOW ones, via two masked mul_mat_id paths.
#pragma once

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace llama_moe_topr {

struct config {
    bool      on     = false;
    int       r      = 0;     // < 0: threshold mode
    float     thresh = 0.15f;
    ggml_type high   = GGML_TYPE_Q8_0;
    ggml_type low    = GGML_TYPE_Q2_K;
};

inline const config & get_config() {
    static const config c = [] {
        config c;
        const char * e = std::getenv("LLAMA_MOE_TOPR_PROBE");
        c.on = e && std::strcmp(e, "1") == 0;
        if (!c.on) {
            return c;
        }
        if ((e = std::getenv("LLAMA_MOE_TOPR_R")))      { c.r      = std::atoi(e); }
        if ((e = std::getenv("LLAMA_MOE_TOPR_THRESH"))) { c.thresh = (float) std::atof(e); }
        if ((e = std::getenv("LLAMA_MOE_TOPR_HIGH"))) {
            const std::string s = e;
            GGML_ASSERT((s == "q8_0" || s == "q4_k") && "LLAMA_MOE_TOPR_HIGH: q8_0|q4_k");
            c.high = s == "q4_k" ? GGML_TYPE_Q4_K : GGML_TYPE_Q8_0;
        }
        if ((e = std::getenv("LLAMA_MOE_TOPR_LOW"))) {
            const std::string s = e;
            GGML_ASSERT((s == "q2_k" || s == "q8_0") && "LLAMA_MOE_TOPR_LOW: q2_k|q8_0");
            c.low = s == "q8_0" ? GGML_TYPE_Q8_0 : GGML_TYPE_Q2_K;
        }
        std::fprintf(stderr, "[moe-topr] probe on: R=%d thresh=%g high=%s low=%s\n",
                c.r, c.thresh, ggml_type_name(c.high), ggml_type_name(c.low));
        return c;
    }();
    return c;
}

using key = std::pair<const ggml_tensor *, ggml_type>;

inline std::map<key, ggml_tensor *> & cache() { static std::map<key, ggml_tensor *> m; return m; }
inline std::mutex & cache_mutex() { static std::mutex m; return m; }

// the copy of w in the given type, or w itself if it already has it; nullptr if w was never prepared
inline ggml_tensor * get(ggml_tensor * w, ggml_type type) {
    std::lock_guard<std::mutex> lock(cache_mutex());
    const auto it = cache().find({ w, type });
    return it == cache().end() ? nullptr : it->second;
}

// re-quantize all expert tensors once; the copies live until process exit
inline void prepare(const std::vector<ggml_tensor *> & ws, int n_threads) {
    const config & c = get_config();
    std::lock_guard<std::mutex> lock(cache_mutex());
    for (const ggml_type type : { c.low, c.high }) {
        std::vector<ggml_tensor *> todo;
        for (ggml_tensor * w : ws) {
            if (cache().count({ w, type })) {
                continue;
            }
            GGML_ASSERT(w->type == GGML_TYPE_Q8_0 && "moe-topr needs Q8_0 expert tensors");
            if (!w->data) {
                return; // graph built before weights are loaded (load-time probe): stay on the normal path, prepare on a later build
            }
            GGML_ASSERT(w->buffer && ggml_backend_buffer_is_host(w->buffer) && ggml_is_contiguous(w));
            // repacked tensors do not have the plain Q8_0 layout
            GGML_ASSERT(!std::strstr(ggml_backend_buffer_name(w->buffer), "REPACK") && "moe-topr: disable repacking");
            if (type == w->type) {
                cache()[{ w, type }] = w;
            } else {
                todo.push_back(w);
            }
        }
        if (todo.empty()) {
            continue;
        }
        const auto t0 = std::chrono::steady_clock::now();

        ggml_context * ctx = ggml_init({ todo.size() * ggml_tensor_overhead(), nullptr, true });
        std::vector<ggml_tensor *> dst;
        for (ggml_tensor * w : todo) {
            dst.push_back(ggml_new_tensor_3d(ctx, type, w->ne[0], w->ne[1], w->ne[2]));
            ggml_format_name(dst.back(), "%s.topr_%s", w->name, ggml_type_name(type));
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
        GGML_ASSERT(buf && "moe-topr: out of memory");
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        ggml_quantize_init(type);
        const auto to_float = ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float;
        for (size_t i = 0; i < todo.size(); ++i) {
            const ggml_tensor * w = todo[i];
            const int64_t k     = w->ne[0];
            const int64_t nrows = ggml_nrows(w);
            std::atomic<int64_t> next{0};
            auto work = [&] {
                std::vector<float> row(k);
                for (int64_t j; (j = next++) < nrows; ) {
                    to_float((const char *) w->data + j * w->nb[1], row.data(), k);
                    ggml_quantize_chunk(type, row.data(), (char *) dst[i]->data + j * dst[i]->nb[1], 0, 1, k, nullptr);
                }
            };
            std::vector<std::thread> pool;
            for (int t = 1; t < n_threads; ++t) {
                pool.emplace_back(work);
            }
            work();
            for (auto & t : pool) {
                t.join();
            }
            cache()[{ w, type }] = dst[i];
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[moe-topr] quantized %zu expert tensors to %s in %.1fs\n",
                todo.size(), type == GGML_TYPE_Q2_K ? "Q2_K" : "Q4_K", s);
    }
}

// src0: weights [1, k, n_tokens]; dst: [1, k, n_tokens, 2] = { high, low }, high + low == weights
// ggml_top_k returns the experts in no particular order, so they are ranked here (ties: lower route first)
inline void split_op(ggml_tensor * dst, int ith, int /*nth*/, void * /*userdata*/) {
    if (ith != 0) {
        return;
    }
    const config & c = get_config();
    const ggml_tensor * src = dst->src[0];
    const int64_t k = src->ne[1];
    for (int64_t t = 0; t < src->ne[2]; ++t) {
        auto w = [&](int64_t i) { return *(const float *) ((const char *) src->data + i * src->nb[1] + t * src->nb[2]); };
        for (int64_t i = 0; i < k; ++i) {
            const float v = w(i);
            bool high;
            if (c.r < 0) {
                high = v >= c.thresh;
            } else {
                int64_t rank = 0;
                for (int64_t j = 0; j < k; ++j) {
                    rank += w(j) > v || (w(j) == v && j < i);
                }
                high = rank < c.r;
            }
            float * out = (float *) ((char *) dst->data + i * dst->nb[1] + t * dst->nb[2]);
            out[0]                            = high ? v : 0.0f;
            *(float *) ((char *) out + dst->nb[3]) = high ? 0.0f : v;
        }
    }
}

} // namespace llama_moe_topr
