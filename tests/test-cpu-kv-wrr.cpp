#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#ifdef __linux__
#include <sched.h>
#include <unistd.h>

#define WRR_CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::exit(1); \
    } \
} while (0)

static size_t rss_bytes() {
    std::ifstream f("/proc/self/statm");
    size_t total = 0, resident = 0;
    f >> total >> resident;
    return resident * (size_t) sysconf(_SC_PAGESIZE);
}

static std::string read_numa_maps_line(void * ptr) {
    char key[64];
    snprintf(key, sizeof(key), "%lx ", (unsigned long) ptr);
    std::ifstream f("/proc/self/numa_maps");
    for (std::string line; std::getline(f, line);) {
        if (line.compare(0, strlen(key), key) == 0) {
            return line;
        }
    }
    return "mapping unavailable";
}

static bool pin_cores(int first) {
    cpu_set_t allowed, target;
    CPU_ZERO(&allowed);
    CPU_ZERO(&target);
    if (sched_getaffinity(0, sizeof(allowed), &allowed)) {
        return false;
    }
    for (int i = first; i < first + 8; ++i) {
        if (CPU_ISSET(i, &allowed)) {
            CPU_SET(i, &target);
        }
    }
    if (!CPU_COUNT(&target)) {
        printf("cores %d-%d unavailable in active cpuset\n", first, first + 7);
        return false;
    }
    return sched_setaffinity(0, sizeof(target), &target) == 0;
}

int main() {
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    const size_t size = 64u * 1024 * 1024;

    // (a) Default-off standard CPU buffer is never advised
    auto * normal = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), page);
    WRR_CHECK(normal != nullptr);
    WRR_CHECK(ggml_backend_cpu_buffer_madvise_dontneed(normal, 0, page) == 0);
    ggml_backend_buffer_free(normal);

    // (b) Lazy MAP_NORESERVE allocation commits ~0 RSS until touched
    const size_t rss_before = rss_bytes();
    auto * b = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_lazy_buffer_type(), size);
    WRR_CHECK(b != nullptr);
    auto * p = (unsigned char *) ggml_backend_buffer_get_base(b);
    const size_t rss_after_alloc = rss_bytes();
    printf("rss_before=%.2f MiB, rss_after_alloc=%.2f MiB (delta=%.2f MiB)\n",
           rss_before / 1048576.0, rss_after_alloc / 1048576.0,
           (double) ((ssize_t) rss_after_alloc - (ssize_t) rss_before) / 1048576.0);
    WRR_CHECK(rss_after_alloc < rss_before + 2u * 1024 * 1024);

    cpu_set_t original;
    WRR_CHECK(sched_getaffinity(0, sizeof(original), &original) == 0);

    // First-touch on Node 1 (cores 24-31)
    const bool pinned_n1 = pin_cores(24);
    memset(p, 0x5a, size);
    const size_t rss_touched = rss_bytes();
    const std::string nm_n1 = read_numa_maps_line(p);
    printf("after_touch_n1: rss=%.2f MiB | numa_maps: %s\n", rss_touched / 1048576.0, nm_n1.c_str());
    WRR_CHECK(rss_touched > rss_before + 60u * 1024 * 1024);
    if (pinned_n1) {
        WRR_CHECK(nm_n1.find("N1=") != std::string::npos);
    }

    // (c) Multi-slot page-boundary safety: release ONLY middle unaligned slice
    const size_t start = size / 3 + 17;
    const size_t end   = 2 * size / 3 + 29;
    const size_t lo    = (start + page - 1) / page * page;
    const size_t hi    = end / page * page;
    const size_t released_mid = ggml_backend_cpu_buffer_madvise_dontneed(b, start, end - start);
    WRR_CHECK(released_mid == hi - lo);
    const size_t rss_after_mid = rss_bytes();
    printf("after_mid_release: released=%.2f MiB, rss=%.2f MiB (drop=%.2f MiB)\n",
           released_mid / 1048576.0, rss_after_mid / 1048576.0,
           (double) ((ssize_t) rss_touched - (ssize_t) rss_after_mid) / 1048576.0);
    WRR_CHECK(rss_after_mid + (hi - lo) - 2u * 1024 * 1024 < rss_touched);

    // Verify middle interior reads back zero while adjacent boundary + neighbor slots are bit-exact
    for (size_t i = 0; i < size; ++i) {
        const unsigned char expected = (i >= lo && i < hi) ? 0x00 : 0x5a;
        WRR_CHECK(p[i] == expected);
    }

    // (d) Full buffer release returns RSS near baseline
    const size_t released_all = ggml_backend_cpu_buffer_madvise_dontneed(b, 0, size);
    WRR_CHECK(released_all == size);
    const size_t rss_after_full = rss_bytes();
    printf("after_full_release: released=%.2f MiB, rss=%.2f MiB\n",
           released_all / 1048576.0, rss_after_full / 1048576.0);
    WRR_CHECK(rss_after_full < rss_before + 4u * 1024 * 1024);

    // Re-touch on Node 2 (cores 48-55) if allowed in cpuset to verify NPS4 locality migration after release
    WRR_CHECK(sched_setaffinity(0, sizeof(original), &original) == 0);
    const bool pinned_n2 = pin_cores(48);
    memset(p, 0xa5, size);
    const std::string nm_n2 = read_numa_maps_line(p);
    printf("after_retouch_n2: rss=%.2f MiB | numa_maps: %s\n", rss_bytes() / 1048576.0, nm_n2.c_str());
    if (pinned_n2) {
        WRR_CHECK(nm_n2.find("N2=") != std::string::npos);
    }

    WRR_CHECK(sched_setaffinity(0, sizeof(original), &original) == 0);
    ggml_backend_buffer_free(b);
    puts("test-cpu-kv-wrr: all checks passed");
    return 0;
}
#else
int main() {
    puts("Linux RSS and NUMA checks skipped");
    return 0;
}
#endif
