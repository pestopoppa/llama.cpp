#pragma once

#ifdef GGML_CPU_PROF
#include "ggml.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <new>

// Fixed-volume metadata written at normal exit after the server and workers stop.
// No tensor data, new scheduler synchronization, or per-span I/O.
template <bool Server>
class llama_cpu_prof_span {
    struct record {
        const char * kind;
        unsigned long long context;
        int64_t n_rows, arg, lo, hi;
    };
    static constexpr unsigned cap = 16384;
    struct state {
        std::atomic<unsigned> count{0};
        record entries[cap];
    };

    static state * storage() {
        static state * const buffer = []() -> state * {
            if (std::getenv("GGML_CPU_PROF") == nullptr || std::getenv("GGML_CPU_PROF_EVAL_FILE") == nullptr ||
                    std::getenv(file_var()) == nullptr) {
                return nullptr;
            }
            state * value = new (std::nothrow) state;
            if (value && std::atexit(write) != 0) {
                delete value;
                return nullptr;
            }
            return value;
        }();
        return buffer;
    }

    static const char * file_var() {
        return Server ? "GGML_CPU_PROF_SERVER_SPANS" : "GGML_CPU_PROF_GRAPH_SPANS";
    }

    static void write() {
        const state * buffer = storage();
        if (FILE * f = std::fopen(std::getenv(file_var()), "w")) {
            std::fprintf(f, "# llama-cpu-prof-spans/1 clock=CLOCK_MONOTONIC units=us\n");
            const unsigned count = buffer->count.load(std::memory_order_relaxed);
            for (unsigned i = 0; i < count && i < cap; ++i) {
                const auto & r = buffer->entries[i];
                std::fprintf(f, "S\t%s\t%llu\t%lld\t%lld\t%lld\t%lld\n", r.kind, r.context,
                             (long long) r.n_rows, (long long) r.arg, (long long) r.lo, (long long) r.hi);
            }
            std::fprintf(f, "T\t%d\t%u\n", count > cap, count);
            std::fclose(f);
        }
    }

public:
    static bool enabled() { return storage() != nullptr; }

    llama_cpu_prof_span(const char * kind, const void * context, int64_t n_rows, int64_t arg)
        : buffer(storage()), entry{kind, (unsigned long long)(uintptr_t)context, n_rows, arg,
                                   buffer ? ggml_time_us() : 0, 0} {}

    ~llama_cpu_prof_span() {
        if (!buffer) {
            return;
        }
        entry.hi = ggml_time_us();
        const unsigned index = buffer->count.fetch_add(1, std::memory_order_relaxed);
        if (index < cap) {
            buffer->entries[index] = entry;
        }
    }

    llama_cpu_prof_span(const llama_cpu_prof_span &) = delete;
    llama_cpu_prof_span & operator=(const llama_cpu_prof_span &) = delete;

private:
    state * buffer;
    record entry;
};
#endif
