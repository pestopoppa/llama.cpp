#include "ggml-cpu/nps4-fused-reduce.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

namespace {

using namespace ggml_nps4;

int checks = 0;
#define CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); \
        std::exit(1); \
    } \
    ++checks; \
} while (0)

template<class T>
T encode(float f) {
    if constexpr (std::is_same_v<T, float>) {
        return f;
    } else {
        return ggml_fp32_to_bf16(f);
    }
}

float decode(float f)       { return f; }
float decode(ggml_bf16_t v) { return ggml_bf16_to_fp32(v); }

template<class T>
void check_reduce(int world, size_t n) {
    std::array<std::vector<T>, 4> inputs, outputs;
    const T * src[4];
    T * dst[4];
    std::vector<T> reference(n);
    std::mt19937 rng(521 + world);
    const float cancel[] = { 0x1p30f, -0x1p30f, 1, 0 };
    for (int r = 0; r < world; ++r) {
        inputs[r].resize(n);
        outputs[r].resize(n + 2);
        for (size_t i = 0; i < n; ++i) {
            float v = std::ldexp(float(int(rng() % 65536) - 32768), int(rng() % 24) - 22);
            if (i % 7 == 0) {
                v = cancel[r];
            } else if (i == 33) {
                v = r == 0 ? 0x1p-133f : 0;
            } else if (i == 3 || i == 4) {
                v = r == 0 ? 1 : r == 1 ? (i == 3 ? 1 : 3) * 0x1p-8f : 0;
            }
            inputs[r][i] = encode<T>(v);
        }
        src[r] = inputs[r].data();
        dst[r] = outputs[r].data() + 1;
    }
    for (size_t i = 0; i < n; ++i) {
        float sum = decode(src[0][i]);
        for (int r = 1; r < world; ++r) {
            sum += decode(src[r][i]);
        }
        reference[i] = encode<T>(sum);
    }
    if (world >= 3 && n > 0) {
        float local_first = decode(src[2][0]);
        for (int r = 0; r < world; ++r) {
            if (r != 2) {
                local_first += decode(src[r][0]);
            }
        }
        CHECK(decode(encode<T>(local_first)) == 0 && decode(reference[0]) == 1);
    }
    const T sentinel = encode<T>(-123);
    for (bool native : {false, true}) {
        for (int r = 0; r < world; ++r) {
            std::fill(outputs[r].begin(), outputs[r].end(), sentinel);
        }
        CHECK(reduce(src, dst, n, world, 4, native));
        for (int r = 0; r < world; ++r) {
            CHECK(n == 0 || !std::memcmp(dst[r], reference.data(), n * sizeof(T)));
            CHECK(decode(outputs[r].front()) == -123 && decode(outputs[r].back()) == -123);
        }
    }
}

void check_groups() {
    CHECK(sizeof(ThreadStateSlot) == 64 && alignof(ThreadStateSlot) == 64);
    CHECK(!distributed(2, 4u << 20));
    CHECK(!distributed(3, 262143) && distributed(3, 262144) && distributed(4, 262145));
    for (int world : {2, 3, 4}) {
        for (size_t bytes : {4096, 262144, 1048576, 4194304}) {
            check_reduce<float>(world, bytes / sizeof(float));
            check_reduce<ggml_bf16_t>(world, bytes / sizeof(ggml_bf16_t));
        }
        for (size_t n : {0, 1, 31, 33, 127, 65535, 65537, 131071, 131073}) {
            check_reduce<float>(world, n);
            check_reduce<ggml_bf16_t>(world, n);
        }
        std::printf("world=%d F32/BF16 26 cases x scalar/auto, all ranks 0 ULP%s\n",
                    world, world > 2 ? ", local-first rank 2 = 0 vs global = 1" : "");
    }
    std::array<const float *, 64> src;
    std::array<float *, 64> dst;
    std::array<float, 64> result{};
    const float one = 1;
    src.fill(&one);
    for (int i = 0; i < 64; ++i) {
        dst[i] = &result[i];
    }
    CHECK(reduce(src.data(), dst.data(), 1, 64, 4));
    CHECK(std::all_of(result.begin(), result.end(), [](float f) { return f == 64; }));
    CHECK(!reduce(src.data(), dst.data(), 1, 65, 4));
    CHECK(!reduce(src.data(), dst.data(), 1, 3, 65));
    CHECK(!reduce(src.data(), dst.data(), 1, 3, 0));

    // Force the inner team down to one worker regardless of the runtime's CPU limit.
    omp_set_max_active_levels(1);
    constexpr size_t n = 262144 / sizeof(float);
    std::vector<float> input(n, 1), output(4*n, -1);
    for (int r = 0; r < 4; ++r) {
        src[r] = input.data();
        dst[r] = output.data() + r*n;
    }
    bool accepted = true;
    #pragma omp parallel num_threads(2)
    {
        #pragma omp single
        accepted = reduce(src.data(), dst.data(), n, 4, 4);
    }
    CHECK(!accepted && std::all_of(output.begin(), output.end(), [](float f) { return f == -1; }));
    std::printf("4T short-team guard passed, native AVX512-BF16 %s\n", has_bf16() ? "tested" : "unavailable");
}

template<class W, class X>
void check_row(const std::vector<W> & weights, const std::vector<X> & activations,
               void (*unpack_w)(const W *, float *, int64_t), void (*unpack_x)(const X *, float *, int64_t), int k) {
    std::vector<float> a(k), b(k);
    unpack_w(weights.data(), a.data(), k);
    unpack_x(activations.data(), b.data(), k);
    double reference = 0;
    for (int j = 0; j < k; ++j) {
        reference += double(a[j]) * b[j];
    }
    const float scalar = row_dot(weights.data(), activations.data(), weights.size(), Tier::scalar);
    CHECK(std::abs(reference - scalar) <= 1e-5);
    for (Tier t : {Tier::avx2, Tier::bw, Tier::vnni, Tier::automatic}) {
        const float got = row_dot(weights.data(), activations.data(), weights.size(), t);
        CHECK(!std::memcmp(&scalar, &got, sizeof(float)));
    }
}

void check_experts() {
    const Tier best = best_tier();
    CHECK(dispatch() == dispatch(best));
    for (Tier available : {Tier::scalar, Tier::avx2, Tier::bw, Tier::vnni}) {
        CHECK(select_tier(Tier::automatic, available) == available);
        CHECK(select_tier(Tier::vnni, available) == available);
        CHECK(select_tier(Tier::scalar, available) == Tier::scalar);
        if (available > best) {
            CHECK(dispatch(available) == dispatch(best));
        } else if (available != Tier::scalar) {
            CHECK(dispatch(available) != dispatch(Tier::scalar));
        }
    }
    int8_t extremes[32];
    std::fill_n(extremes, 32, -128);
    for (Tier t : {Tier::scalar, Tier::avx2, Tier::bw, Tier::vnni}) {
        CHECK(dispatch(t)(extremes, extremes, Packing::q8) == 32 * 128 * 128);
    }
    std::mt19937 rng(5155);
    for (int k : {2048, 5120, 7168}) {
        std::vector<float> w(k), x(k);
        std::vector<block_q4_0> q4(k/32);
        std::vector<block_q8_0> q8(k/32), x8(k/32);
        std::vector<block_q4_K> qk(k/256);
        std::vector<block_q8_K> xk(k/256);
        for (int trial = 0; trial < 8; ++trial) {
            for (int i = 0; i < k; ++i) {
                w[i] = trial == 0 ? 0 : (int(rng() % 4096) - 2048) / 8192.f;
                x[i] = (int(rng() % 4096) - 2048) / 4096.f;
            }
            quantize_row_q4_0_ref(w.data(), q4.data(), k);
            quantize_row_q8_0_ref(w.data(), q8.data(), k);
            quantize_row_q8_0_ref(x.data(), x8.data(), k);
            quantize_row_q4_K_ref(w.data(), qk.data(), k);
            quantize_row_q8_K_ref(x.data(), xk.data(), k);
            check_row(q4, x8, dequantize_row_q4_0, dequantize_row_q8_0, k);
            check_row(q8, x8, dequantize_row_q8_0, dequantize_row_q8_0, k);
            check_row(qk, xk, dequantize_row_q4_K, dequantize_row_q8_K, k);
        }
    }
    const char * names[] = {"auto", "scalar", "AVX2", "AVX512BW", "AVX512-VNNI+VBMI+BF16"};
    std::printf("72 packed rows Q4_K/Q8_0/Q4_0, K=2048/5120/7168, %d tiers 0 ULP, auto=%s\n",
                int(best), names[int(best)]);
}

void check_arena() {
    using Bytes = std::vector<uint8_t>;
    const std::vector<Bytes> hot = {Bytes(29, 1), Bytes(41, 2), Bytes(17, 3), Bytes(14, 4)};
    SuffixArena arena(101, hot);
    size_t previous = 0;
    auto transition = [&](size_t n) {
        CHECK(arena.resize_kv(n));
        CHECK(arena.kv_bytes() == n);
        CHECK(arena.borrowed_bytes() <= 101 - n);
        CHECK(arena.free_bytes() == 101 - n - arena.borrowed_bytes());
        CHECK(std::all_of(arena.data(), arena.data() + std::min(n, previous), [](uint8_t b) { return b == 99; }));
        std::fill_n(arena.data(), n, 99);
        size_t end = 101;
        for (size_t i = 0; i < hot.size(); ++i) {
            const bool resident = n <= std::array<size_t, 4>{72, 31, 14, 0}[i];
            CHECK(arena.mask()[i] == resident);
            if (resident) {
                end -= hot[i].size();
                CHECK(end >= n && std::equal(hot[i].begin(), hot[i].end(), arena.data() + end));
            }
        }
        CHECK(end == 101 - arena.borrowed_bytes());
        previous = n;
    };
    for (size_t n = 0; n <= 101; ++n) {
        transition(n);
    }
    for (size_t n : {72, 31, 15, 14, 0, 101, 0, 32, 32}) {
        transition(n);
    }
    const auto mask = arena.mask();
    CHECK(!arena.resize_kv(SIZE_MAX) && !arena.resize_kv(102));
    CHECK(arena.kv_bytes() == 32 && arena.borrowed_bytes() == 29 && arena.mask() == mask);
    SuffixArena empty(0, hot);
    CHECK(!empty.borrowed_bytes() && !empty.resize_kv(1));
    std::puts("KV suffix: 111 growth/truncate/reset transitions, resident mask, bytes and reload passed");
}

template<class Fn>
void abba(const char * name, int reps, Fn run) {
    run(false);
    run(true);
    for (bool b : {false, true, true, false}) {
        const auto start = std::chrono::steady_clock::now();
        for (int rep = 0; rep < reps; ++rep) {
            run(b);
        }
        const auto elapsed = std::chrono::steady_clock::now() - start;
        std::printf("%s %c %.3f us/call\n", name, b ? 'B' : 'A',
                    std::chrono::duration<double, std::micro>(elapsed).count() / reps);
    }
}

void bench_48t() {
    constexpr int threads = 48;
    CHECK(omp_get_num_procs() >= threads);
    int actual = 0;
    #pragma omp parallel num_threads(threads)
    {
        #pragma omp single
        actual = omp_get_num_threads();
    }
    CHECK(actual == threads);
    std::puts("48T BF16 A=per-rank parallel regions B=fused");
    for (int world : {2, 3, 4}) {
        for (size_t bytes : {4096, 262144, 1048576, 4194304}) {
            const size_t n = bytes / 2;
            std::array<std::vector<ggml_bf16_t>, 4> input, output;
            const ggml_bf16_t * src[4];
            ggml_bf16_t * dst[4];
            for (int r = 0; r < world; ++r) {
                input[r].assign(n, encode<ggml_bf16_t>(r + 1));
                output[r].resize(n);
                src[r] = input[r].data();
                dst[r] = output[r].data();
            }
            char label[64];
            std::snprintf(label, sizeof(label), "world=%d bytes=%zu", world, bytes);
            const auto kernel = range_kernel<ggml_bf16_t>(true);
            abba(label, bytes < 1048576 ? 100 : 20, [&](bool fused) {
                if (fused) {
                    CHECK(reduce(src, dst, n, world, threads));
                } else {
                    for (int r = 0; r < world; ++r) {
                        #pragma omp parallel num_threads(threads)
                        {
                            const int t = omp_get_thread_num();
                            const size_t lines = n / 32;
                            kernel(src, world, dst[r], (lines*t/threads)*32, (lines*(t+1)/threads)*32);
                        }
                    }
                }
            });
            for (int r = 0; r < world; ++r) {
                CHECK(decode(dst[r][n-1]) == world * (world + 1) / 2);
            }
        }
    }
    std::puts("48T Q4_K A=scalar B=auto, 192 rows");
    for (int k : {2048, 5120, 7168}) {
        constexpr int rows = 192;
        std::vector<block_q4_K> w(rows*k/256);
        std::vector<block_q8_K> x(k/256);
        std::vector<float> values(rows*k), result(rows);
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = (int(i % 157) - 78) / 128.f;
        }
        quantize_row_q4_K_ref(values.data(), w.data(), rows*k);
        quantize_row_q8_K_ref(values.data(), x.data(), k);
        char label[64];
        std::snprintf(label, sizeof(label), "K=%d", k);
        abba(label, 100, [&](bool optimized) {
            #pragma omp parallel for num_threads(threads) schedule(static)
            for (int r = 0; r < rows; ++r) {
                result[r] = row_dot(w.data() + r*(k/256), x.data(), k/256, optimized ? Tier::automatic : Tier::scalar);
            }
        });
        CHECK(result[0] > 0);
    }
}

} // namespace

int main(int argc, char ** argv) {
    if (argc > 2 || (argc == 2 && std::strcmp(argv[1], "--bench-48t"))) {
        std::fprintf(stderr, "usage: %s [--bench-48t]\n", argv[0]);
        return 2;
    }
    omp_set_dynamic(0);
    check_groups();
    check_experts();
    check_arena();
    std::printf("PASS: %d checks\n", checks);
    if (argc == 2) {
        bench_48t();
    }
}
