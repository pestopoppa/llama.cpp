#include "mmid-counting-sort.h"

#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>

// Keep this test linkable without ggml or any backend.
void ggml_abort(const char * file, int line, const char * fmt, ...) {
    std::fprintf(stderr, "%s:%d: ", file, line);
    va_list args;
    va_start(args, fmt);
    std::vfprintf(stderr, fmt, args);
    va_end(args);
    std::fputc('\n', stderr);
    std::abort();
}

struct sort_result {
    std::vector<int32_t> to_sorted;
    std::vector<int32_t> from_sorted;
    std::vector<int32_t> counts;
    int64_t rows;
};

static sort_result check_parity(const char * name, int64_t experts, int64_t ne11, int64_t used,
        const std::vector<int32_t> & ids, size_t nb0, size_t nb1, int repeats = 1) {
    const int64_t tokens = ids.size() / used;
    std::vector<char> strided_ids(tokens*nb1);
    for (int64_t token = 0; token < tokens; ++token) {
        for (int64_t slot = 0; slot < used; ++slot) {
            std::memcpy(strided_ids.data() + token*nb1 + slot*nb0, &ids[token*used + slot], sizeof(int32_t));
        }
    }

    using clock = std::chrono::steady_clock;
    const auto run = [&](decltype(&ggml_cuda_moe_counting_sort_ids) sort, double & elapsed) {
        sort_result result{std::vector<int32_t>(ids.size()), std::vector<int32_t>(ids.size()),
                           std::vector<int32_t>(experts), 0};
        const auto start = clock::now();
        for (int i = 0; i < repeats; ++i) {
            std::fill(result.counts.begin(), result.counts.end(), 0);
            result.rows = sort(strided_ids.data(), experts, ne11, tokens, used, nb0, nb1,
                    result.to_sorted.data(), result.from_sorted.data(), result.counts.data());
        }
        elapsed = std::chrono::duration<double, std::micro>(clock::now() - start).count() / repeats;
        return result;
    };

    double counting_us, legacy_us;
    const auto counting = run(ggml_cuda_moe_counting_sort_ids, counting_us);
    const auto legacy = run(ggml_cuda_moe_legacy_scan_ids, legacy_us);
    GGML_ASSERT(counting.rows == legacy.rows);
    GGML_ASSERT(counting.to_sorted == legacy.to_sorted);
    GGML_ASSERT(counting.from_sorted == legacy.from_sorted);
    GGML_ASSERT(counting.counts == legacy.counts);
    std::printf("PASS %s", name);
    if (repeats > 1) {
        std::printf(" (counting %.2f us, legacy %.2f us, %.1fx)", counting_us, legacy_us, legacy_us / counting_us);
    }
    std::puts("");
    return counting;
}

static std::vector<int32_t> make_ids(int experts, int tokens, int used) {
    std::vector<int32_t> ids(tokens*used);
    for (int token = 0; token < tokens; ++token) {
        for (int slot = 0; slot < used; ++slot) {
            ids[token*used + slot] = (token*37 + slot*19) % experts;
        }
    }
    return ids;
}

int main() {
    const size_t nb0 = sizeof(int32_t);
    const auto qwen = make_ids(256, 512, 8);
    check_parity("Qwen4 ne11=1", 256, 1, 8, qwen, nb0, 8*nb0, 100);
    check_parity("Qwen4 ne11=8", 256, 8, 8, qwen, nb0, 8*nb0, 100);
    check_parity("DS41F", 128, 8, 8, make_ids(128, 1024, 8), nb0, 8*nb0, 100);

    const auto duplicates = check_parity("duplicates", 3, 3, 3, {2, 0, 2}, nb0, 3*nb0);
    GGML_ASSERT((duplicates.to_sorted == std::vector<int32_t>{1, 0, 2}));
    GGML_ASSERT((duplicates.from_sorted == std::vector<int32_t>{1, 0, 2}));
    GGML_ASSERT((duplicates.counts == std::vector<int32_t>{1, 0, 2}));

    const std::vector<int32_t> mixed_ids{2, -1, 2, -1, 0, 1};
    const auto mixed = check_parity("mixed skips", 3, 2, 3, mixed_ids, nb0, 3*nb0);
    GGML_ASSERT(mixed.rows == 4);
    GGML_ASSERT((mixed.to_sorted == std::vector<int32_t>{3, 2, 0, 0, 0, 0}));
    GGML_ASSERT((mixed.from_sorted == std::vector<int32_t>{2, 4, 3, 4, 0, 1}));
    GGML_ASSERT((mixed.counts == std::vector<int32_t>{1, 1, 2}));

    const auto skipped = check_parity("all skipped", 3, 2, 3, std::vector<int32_t>(6, -1), nb0, 3*nb0);
    GGML_ASSERT(skipped.rows == 0);
    GGML_ASSERT(skipped.from_sorted == std::vector<int32_t>(6, 0));

    const auto strided = check_parity("non-contiguous strides", 3, 2, 3, mixed_ids, nb0 + 1, 5*nb0 + 1);
    GGML_ASSERT(strided.rows == mixed.rows);
    GGML_ASSERT(strided.to_sorted == mixed.to_sorted);
    GGML_ASSERT(strided.from_sorted == mixed.from_sorted);
    GGML_ASSERT(strided.counts == mixed.counts);
}
