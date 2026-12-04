#pragma once

// OPT-277: env-gated (LLAMA_RECURRENT_CKPT_MT) parallel copy of deferred host-resident
// state checkpoint transfers (llama_io_write_host / llama_io_read_host commit()).
//
// Recurrent memory (GDN / Mamba-2 / RWKV) enqueues one write_tensor/read_tensor per layer
// (r_l, s_l, p_l, ...) with buffer offsets already fixed by the serialization walk, so the
// final copies are independent and can be split across threads. The resulting bytes are
// identical to the serial path (pure memcpy, disjoint destinations).
//
//   LLAMA_RECURRENT_CKPT_MT unset / 0 -> off (serial path, 0 diff)
//   LLAMA_RECURRENT_CKPT_MT=1         -> min(8, hardware_concurrency) threads
//   LLAMA_RECURRENT_CKPT_MT=N (N>1)   -> min(N, hardware_concurrency, 64) threads
//
// Falls back to the serial path (returns false) when any tensor is not in a host buffer,
// a slice is out of bounds, total bytes < 1 MiB, or copy ranges overlap.

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

static inline int llama_ckpt_mt_threads() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v >= 0) {
        return v;
    }
    int n = 0;
    const char * e = getenv("LLAMA_RECURRENT_CKPT_MT");
    if (e != nullptr) {
        const long req = strtol(e, nullptr, 10);
        if (req > 0) {
            const int hw = std::max(1, (int) std::thread::hardware_concurrency());
            n = req == 1 ? std::min(8, hw) : (int) std::min<long>(std::min<long>(req, hw), 64);
        }
    }
    cached.store(n, std::memory_order_relaxed);
    return n;
}

struct llama_ckpt_mt_job {
    ggml_tensor * tensor;
    uint8_t     * host;   // io buffer pointer
    size_t        size;
    size_t        offset; // byte offset inside tensor
};

// to_host=true : tensor -> io buffer (state save); false: io buffer -> tensor (state restore)
// returns true if the copies were performed, false if the caller must use the serial path
static inline bool llama_ckpt_mt_copy(const std::vector<llama_ckpt_mt_job> & jobs, bool to_host) {
    const int n_thr_max = llama_ckpt_mt_threads();
    if (n_thr_max <= 1 || jobs.size() < 2) {
        return false;
    }

    using interval = std::pair<uintptr_t, uintptr_t>;
    std::vector<interval> src, dst;
    src.reserve(jobs.size());
    dst.reserve(jobs.size());
    size_t total = 0;
    const auto max_addr = std::numeric_limits<uintptr_t>::max();
    for (const auto & j : jobs) {
        if (j.tensor == nullptr || j.tensor->buffer == nullptr || j.tensor->data == nullptr ||
            !ggml_backend_buffer_is_host(j.tensor->buffer) ||
            j.offset > ggml_nbytes(j.tensor) || j.size > ggml_nbytes(j.tensor) - j.offset ||
            j.size > std::numeric_limits<size_t>::max() - total || (j.size > 0 && j.host == nullptr)) {
            return false;
        }
        total += j.size;
        if (j.size == 0) continue;
        const uintptr_t tensor = reinterpret_cast<uintptr_t>(j.tensor->data);
        const uintptr_t host = reinterpret_cast<uintptr_t>(j.host);
        if (j.offset > max_addr - tensor || j.size > max_addr - (tensor + j.offset) ||
            j.size > max_addr - host) {
            return false;
        }
        const interval ti{tensor + j.offset, tensor + j.offset + j.size};
        const interval hi{host, host + j.size};
        src.push_back(to_host ? ti : hi);
        dst.push_back(to_host ? hi : ti);
    }
    constexpr size_t min_total = 1u << 20;
    if (total < min_total) {
        return false;
    }

    std::sort(src.begin(), src.end());
    std::sort(dst.begin(), dst.end());
    for (size_t i = 1; i < dst.size(); ++i) {
        if (dst[i].first < dst[i - 1].second) return false;
    }
    size_t i = 0, k = 0;
    while (i < src.size() && k < dst.size()) {
        if (src[i].first < dst[k].second && dst[k].first < src[i].second) return false;
        if (src[i].second <= dst[k].first) ++i;
        else ++k;
    }

    // at least 256 KiB per thread so small states do not pay thread spawn cost
    const int n_thr = (int) std::max<size_t>(1, std::min<size_t>((size_t) n_thr_max, total / (256u << 10)));
    if (n_thr <= 1) {
        return false;
    }

    // split the concatenated byte stream [0, total) into n_thr equal segments
    auto worker = [&](int ith) {
        const size_t chunk = total / (size_t) n_thr;
        const size_t rem = total % (size_t) n_thr;
        const size_t seg_beg = chunk * (size_t) ith + std::min((size_t) ith, rem);
        const size_t seg_end = seg_beg + chunk + ((size_t) ith < rem);
        size_t pos = 0;
        for (const auto & j : jobs) {
            const size_t jb = pos;
            const size_t je = pos + j.size;
            pos = je;
            if (je <= seg_beg) continue;
            if (jb >= seg_end) break;
            const size_t b = std::max(jb, seg_beg) - jb;
            const size_t e = std::min(je, seg_end) - jb;
            uint8_t * t = (uint8_t *) j.tensor->data + j.offset + b;
            if (to_host) {
                memcpy(j.host + b, t, e - b);
            } else {
                memcpy(t, j.host + b, e - b);
            }
        }
    };

    std::vector<std::thread> thr;
    thr.reserve(n_thr - 1);
    int i_spawn = 1;
    try {
        for (; i_spawn < n_thr; ++i_spawn) {
            thr.emplace_back(worker, i_spawn);
        }
    } catch (...) {
        // thread creation failed: run the remaining segments inline
    }
    for (int i = i_spawn; i < n_thr; ++i) {
        worker(i);
    }
    worker(0);
    for (auto & t : thr) {
        t.join();
    }
    return true;
}
