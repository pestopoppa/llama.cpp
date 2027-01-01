#pragma once

// In-process CPU model of SGLang #62929 (Apache-2.0) and Tundra 735c6c37 (MIT).
#include "ggml-impl.h"
#include "ggml-quants.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__x86_64__) && ((defined(__GNUC__) && __GNUC__ >= 11) || (defined(__clang__) && __clang_major__ >= 14))
#define NPS4_X86
#include <immintrin.h>
#endif

namespace ggml_nps4 {

constexpr int max_group = 64;
constexpr size_t threshold = 256 * 1024;

struct alignas(64) ThreadStateSlot {
    std::atomic<uint32_t> ready{0};
};
static_assert(sizeof(ThreadStateSlot) == 64);

inline bool has_bf16() {
#ifdef NPS4_X86
    return __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512bf16");
#else
    return false;
#endif
}

inline float widen(float x)       { return x; }
inline float widen(ggml_bf16_t x) { return GGML_BF16_TO_FP32(x); }
inline void store(float & x, float v)       { x = v; }
inline void store(ggml_bf16_t & x, float v) { x = GGML_FP32_TO_BF16(v); }

template<class T>
inline void scalar_range(const T * const * data_ptr, int world, T * dst, size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i) {
        float sum = widen(data_ptr[0][i]);
        for (int r = 1; r < world; ++r) {
            sum += widen(data_ptr[r][i]);
        }
        store(dst[i], sum);
    }
}

#ifdef NPS4_X86
#define NPS4_BF16 __attribute__((target("avx512f,avx512bw,avx512dq,avx512bf16")))
NPS4_BF16 inline __m512 load16(const ggml_bf16_t * p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(
        _mm256_loadu_si256((const __m256i *) p)), 16));
}

template<class T>
NPS4_BF16 inline void vector_range(const T * const * data_ptr, int world, T * dst, size_t i, size_t end) {
    if constexpr (std::is_same_v<T, float>) {
        for (; end - i >= 16; i += 16) {
            __m512 sum = _mm512_loadu_ps(data_ptr[0] + i);
            for (int r = 1; r < world; ++r) {
                sum = _mm512_add_ps(sum, _mm512_loadu_ps(data_ptr[r] + i));
            }
            _mm512_storeu_ps(dst + i, sum);
        }
    } else {
        for (; end - i >= 32; i += 32) {
            __m512 lo = load16(data_ptr[0] + i);
            __m512 hi = load16(data_ptr[0] + i + 16);
            for (int r = 1; r < world; ++r) {
                lo = _mm512_add_ps(lo, load16(data_ptr[r] + i));
                hi = _mm512_add_ps(hi, load16(data_ptr[r] + i + 16));
            }
            // VCVTNE2PS2BF16 flushes denormals. Preserve ggml's scalar rounding.
            if (_mm512_fpclass_ps_mask(lo, 0x20) || _mm512_fpclass_ps_mask(hi, 0x20)) {
                scalar_range(data_ptr, world, dst, i, i + 32);
            } else {
                _mm512_storeu_si512(dst + i, (__m512i) _mm512_cvtne2ps_pbh(hi, lo));
            }
        }
    }
    scalar_range(data_ptr, world, dst, i, end);
}
#undef NPS4_BF16
#endif

template<class T>
inline auto range_kernel(bool native) {
#ifdef NPS4_X86
    if (native && has_bf16()) {
        return vector_range<T>;
    }
#else
    (void) native;
#endif
    return scalar_range<T>;
}

inline bool distributed(int world, size_t bytes) {
    return world > 2 && bytes >= threshold;
}

// Immutable rank inputs and disjoint outputs. Each worker owns whole cache lines.
template<class T>
bool reduce(const T * const * data_ptr, T * const * out, size_t n, int world, int requested, bool native = true) {
    if (world < 2 || world > max_group || requested < 1 || requested > max_group || n > SIZE_MAX / sizeof(T)) {
        return false;
    }
    const auto kernel = range_kernel<T>(native);
    const bool split = distributed(world, n * sizeof(T));
    constexpr size_t line = 64 / sizeof(T);
    const size_t lines = (n + line - 1) / line;
    const auto offset = [&](int t) { return std::min(n, (lines * t / requested) * line); };
    ThreadStateSlot slots[max_group];
    bool complete = true;
#ifdef _OPENMP
    #pragma omp parallel num_threads(requested)
    {
        const int tid = omp_get_thread_num();
        const int team = omp_get_num_threads();
#else
    {
        const int tid = 0, team = 1;
#endif
        // Every worker sees the same team size before any peer wait.
        if (team != requested) {
            if (tid == 0) {
                complete = false;
            }
        } else if (!split) {
            for (int r = 0; r < world; ++r) {
                kernel(data_ptr, world, out[r], offset(tid), offset(tid + 1));
            }
        } else {
            kernel(data_ptr, world, out[tid % world], offset(tid), offset(tid + 1));
            slots[tid].ready.store(1, std::memory_order_release);
            // Rotate the gather so each (destination, slice) has exactly one writer.
            for (int r = 0; r < world; ++r) {
                const int peer = (tid + r + 1) % team;
                const int owner = peer % world;
                if (r == owner) {
                    continue;
                }
                while (!slots[peer].ready.load(std::memory_order_acquire)) {
#ifdef NPS4_X86
                    _mm_pause();
#endif
                }
                const size_t start = offset(peer);
                std::memcpy(out[r] + start, out[owner] + start, (offset(peer + 1) - start) * sizeof(T));
            }
        }
    }
    return complete;
}

enum class Tier { automatic, scalar, avx2, bw, vnni };
enum class Packing { q8, q4_0, k_low, k_high };

inline Tier best_tier() {
#ifdef NPS4_X86
    if (__builtin_cpu_supports("avx2")) {
        if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")) {
            if (__builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512vbmi") && has_bf16()) {
                return Tier::vnni;
            }
            return Tier::bw;
        }
        return Tier::avx2;
    }
#endif
    return Tier::scalar;
}

inline Tier select_tier(Tier requested, Tier available) {
    return requested == Tier::automatic ? available : std::min(requested, available);
}

using Dot32 = int (*)(const void *, const int8_t *, Packing);

inline int dot_scalar(const void * w, const int8_t * x, Packing fmt) {
    const auto * q = static_cast<const uint8_t *>(w);
    int sum = 0;
    for (int j = 0; j < 32; ++j) {
        int a;
        if (fmt == Packing::q8) {
            a = static_cast<const int8_t *>(w)[j];
        } else if (fmt == Packing::q4_0) {
            a = ((q[j % 16] >> (j >= 16 ? 4 : 0)) & 15) - 8;
        } else {
            a = (q[j] >> (fmt == Packing::k_high ? 4 : 0)) & 15;
        }
        sum += a * x[j];
    }
    return sum;
}

#ifdef NPS4_X86
__attribute__((target("avx2")))
inline __m256i unpack32(const void * w, Packing fmt) {
    const __m256i mask = _mm256_set1_epi8(15);
    if (fmt == Packing::q4_0) {
        const __m128i q = _mm_loadu_si128((const __m128i *) w);
        const __m256i both = _mm256_set_m128i(_mm_srli_epi16(q, 4), q);
        return _mm256_sub_epi8(_mm256_and_si256(both, mask), _mm256_set1_epi8(8));
    }
    const __m256i q = _mm256_loadu_si256((const __m256i *) w);
    if (fmt == Packing::q8) {
        return q;
    }
    return _mm256_and_si256(fmt == Packing::k_high ? _mm256_srli_epi16(q, 4) : q, mask);
}

__attribute__((target("avx2")))
inline int dot_avx2(const void * w, const int8_t * x, Packing fmt) {
    const __m256i a = unpack32(w, fmt);
    const __m256i b = _mm256_loadu_si256((const __m256i *) x);
    const __m256i lo = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(a)),
                                        _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b)));
    const __m256i hi = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(a, 1)),
                                        _mm256_cvtepi8_epi16(_mm256_extracti128_si256(b, 1)));
    const __m256i v = _mm256_add_epi32(lo, hi);
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(s, s));
}

__attribute__((target("avx2,avx512f,avx512bw")))
inline int dot_bw(const void * w, const int8_t * x, Packing fmt) {
    const __m512i a = _mm512_cvtepi8_epi16(unpack32(w, fmt));
    const __m512i b = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *) x));
    return _mm512_reduce_add_epi32(_mm512_madd_epi16(a, b));
}

// Signed bytes are exactly representable in BF16 and the entire 32-way sum fits in FP32.
__attribute__((target("avx512f,avx512bw,avx512bf16")))
inline __m512bh signed_bytes_bf16(const int8_t * p) {
    const __m128i lo = _mm_loadu_si128((const __m128i *) p);
    const __m128i hi = _mm_loadu_si128((const __m128i *) (p + 16));
    return _mm512_cvtne2ps_pbh(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)),
                               _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)));
}

__attribute__((target("avx2,avx512f,avx512bw,avx512vnni,avx512vbmi,avx512bf16")))
inline int dot_vnni(const void * w, const int8_t * x, Packing fmt) {
    if (fmt == Packing::q8) {
        const __m512bh a = signed_bytes_bf16(static_cast<const int8_t *>(w));
        return int(_mm512_reduce_add_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), a, signed_bytes_bf16(x))));
    }
    const __m512i b = _mm512_zextsi256_si512(_mm256_loadu_si256((const __m256i *) x));
    const __m512i zero = _mm512_setzero_si512();
    if (fmt == Packing::q4_0) {
        // Extract the low and high nibbles of the same 16 bytes into successive lanes.
        constexpr int64_t lo = 0x3830282018100800, hi = 0x3c342c241c140c04;
        const __m512i shifts = _mm512_set_epi64(hi, hi, lo, lo, hi, hi, lo, lo);
        const __m512i q = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) w));
        const __m512i a = _mm512_and_si512(_mm512_multishift_epi64_epi8(shifts, q), _mm512_set1_epi8(15));
        const __m512i bias = _mm512_dpbusd_epi32(zero, _mm512_set1_epi8(8), b);
        return _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(_mm512_sub_epi32(zero, bias), a, b));
    }
    const __m512i a = _mm512_zextsi256_si512(unpack32(w, fmt));
    return _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(zero, a, b));
}
#endif

inline Dot32 dispatch(Tier requested = Tier::automatic) {
#ifdef NPS4_X86
    switch (select_tier(requested, best_tier())) {
        case Tier::avx2: return dot_avx2;
        case Tier::bw:   return dot_bw;
        case Tier::vnni: return dot_vnni;
        default: break;
    }
#else
    (void) requested;
#endif
    return dot_scalar;
}

template<class W>
float row_dot(const W * w, const block_q8_0 * x, size_t blocks, Tier tier = Tier::automatic) {
    static_assert(std::is_same_v<W, block_q4_0> || std::is_same_v<W, block_q8_0>);
    constexpr Packing fmt = std::is_same_v<W, block_q4_0> ? Packing::q4_0 : Packing::q8;
    const Dot32 dot = dispatch(tier);
    double sum = 0;
    for (size_t i = 0; i < blocks; ++i) {
        sum += double(GGML_FP16_TO_FP32(w[i].d)) * GGML_FP16_TO_FP32(x[i].d) * dot(w[i].qs, x[i].qs, fmt);
    }
    return float(sum);
}

inline float row_dot(const block_q4_K * w, const block_q8_K * x, size_t blocks, Tier tier = Tier::automatic) {
    const Dot32 dot = dispatch(tier);
    double sum = 0;
    for (size_t i = 0; i < blocks; ++i) {
        const uint8_t * s = w[i].scales;
        int weighted = 0, minimum = 0;
        for (int j = 0; j < 8; ++j) {
            const int scale = j < 4 ? s[j] & 63 : (s[j+4] & 15) | ((s[j-4] >> 6) << 4);
            const int min_q = j < 4 ? s[j+4] & 63 : (s[j+4] >> 4) | ((s[j] >> 6) << 4);
            weighted += scale * dot(w[i].qs + (j/2)*32, x[i].qs + j*32, j % 2 ? Packing::k_high : Packing::k_low);
            minimum += min_q * (x[i].bsums[2*j] + x[i].bsums[2*j+1]);
        }
        sum += x[i].d * (double(GGML_FP16_TO_FP32(w[i].d)) * weighted -
                         double(GGML_FP16_TO_FP32(w[i].dmin)) * minimum);
    }
    return float(sum);
}

// Hotness order is fixed. The hottest expert ends at the arena's high address.
class SuffixArena {
    std::vector<uint8_t> bytes;
    std::vector<std::vector<uint8_t>> source;
    std::vector<bool> resident;
    size_t used = 0, start, count = 0;

public:
    SuffixArena(size_t capacity, std::vector<std::vector<uint8_t>> hot) :
        bytes(capacity), source(std::move(hot)), resident(source.size()), start(capacity) {
        resize_kv(0);
    }

    bool resize_kv(size_t n) {
        if (n > bytes.size()) {
            return false;
        }
        while (start < n) {
            resident[--count] = false;
            start += source[count].size();
        }
        used = n;
        while (count < source.size() && source[count].size() <= start - used) {
            const auto & expert = source[count];
            start -= expert.size();
            std::copy(expert.begin(), expert.end(), bytes.begin() + start);
            resident[count++] = true;
        }
        return true;
    }

    size_t kv_bytes() const       { return used; }
    size_t free_bytes() const     { return start - used; }
    size_t borrowed_bytes() const { return bytes.size() - start; }
    const std::vector<bool> & mask() const { return resident; }
    uint8_t * data() { return bytes.data(); }
};

} // namespace ggml_nps4

#undef NPS4_X86
