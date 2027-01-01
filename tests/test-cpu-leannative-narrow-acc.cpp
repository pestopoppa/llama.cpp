#include "ggml-cpu.h"
#include "ggml-cpu/leannative-narrow-acc.h"
#include "ggml-cpu/quants.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

using namespace leannative;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::exit(1); } } while (0)

static_assert(q4.lo == -3840 && q4.hi == 3810 && q4.times(9).lo == -34560, "Q4_K");
static_assert(iq4.lo == -32258 && iq4.hi == 32512 && iq4.times(2).hi == 65024, "IQ4_XS");
static_assert(q8.lo == -32512 && q8.hi == 32768 && !q8.fits16(), "Q8_0");
static_assert(!certify(s8, s8, op::maddubs, 1).valid_operands, "unsigned first operand");
static_assert(!certify({-32768, 0}, {-32768, 0}, op::maddwd, 1).exact, "maddwd wrap");
static_assert(!certify({0, 255}, s8, op::maddubs, 1).exact, "maddubs saturation");

static void prove(interval a, interval pair, int depth, op instruction) {
    int lo = INT_MAX, hi = INT_MIN;
    for (int i = a.lo; i <= a.hi; ++i) {
        for (int j = -128; j <= 127; ++j) {
            lo = std::min(lo, i*j);
            hi = std::max(hi, i*j);
            CHECK(2*i*j*depth >= INT16_MIN && 2*i*j*depth <= INT16_MAX);
        }
    }
    // Both lanes are independent, so each extreme can occur twice.
    CHECK(2*lo == pair.lo && 2*hi == pair.hi && pair.depth16() == depth);
    CHECK(pair.times(depth).fits16() && !pair.times(depth+1).fits16());
    CHECK(2*lo*(depth+1) < INT16_MIN || 2*hi*(depth+1) > INT16_MAX);
    const int limit = instruction == op::maddubs ? depth :
        std::min(INT32_MIN/pair.lo, INT32_MAX/pair.hi);
    CHECK(certify(a, s8, instruction, limit).exact);
    CHECK(!certify(a, s8, instruction, limit+1).exact);
}

#if defined(__AVX512BW__)
static void witnesses() {
    volatile int endpoint = -128;
    const auto y = _mm512_set1_epi8(endpoint);
    const auto pairs = _mm512_maddubs_epi16(_mm512_set1_epi8(15), y);
    auto acc = _mm512_setzero_si512();
    for (int d = 1; d <= 9; ++d) {
        acc = _mm512_add_epi16(acc, pairs);
        const int16_t lane = _mm_extract_epi16(_mm512_castsi512_si128(acc), 0);
        CHECK(lane == (d <= 8 ? -3840*d : 65536-34560));
    }
    const auto iq = _mm512_maddubs_epi16(_mm512_set1_epi8(127), y);
    CHECK((int16_t) _mm_extract_epi16(_mm512_castsi512_si128(iq), 0) == -32512);
    CHECK(_mm_extract_epi16(_mm512_castsi512_si128(_mm512_add_epi16(iq, iq)), 0) == 512);
    const auto wide = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(y));
    const auto exact = _mm512_madd_epi16(wide, wide);
    CHECK(_mm_cvtsi128_si32(_mm512_castsi512_si128(exact)) == 32768);
    CHECK(_mm_extract_epi16(_mm512_castsi512_si128(_mm512_packs_epi32(exact, exact)), 0) == 32767);
}

struct stats {
    const char * name;
    float max_abs = 0, raw = 0;
    int checked = 0, discrepancies = 0;
};

template<class X, class Y, class F>
static float incumbent(F fn, int n, const X * x, const Y * y) {
    float result;
    fn(n, &result, 0, x, 0, y, 0, 1);
    return result;
}

template<class X, class Y, class F>
static void check(stats & st, int n, const std::vector<X> & x, const std::vector<Y> & y,
                  F fast, F generic, double correction) {
    const float got = dot(x.size(), x.data(), y.data());
    const float raw = incumbent(fast, n, x.data(), y.data());
    const float ref = correction == 0 ? raw : incumbent(generic, n, x.data(), y.data());
    const float err = std::abs(got - ref);
    const float diff = std::abs(got - raw);
    if (err > 1e-5f || (diff > 1e-5f && std::abs(got - raw - correction) > 1e-5)) {
        std::fprintf(stderr, "%s K=%d got=%g raw=%g ref=%g correction=%g\n", st.name, n, got, raw, ref, correction);
    }
    CHECK(err <= 1e-5f);
    CHECK(diff <= 1e-5f || std::abs(got - raw - correction) <= 1e-5);
    st.max_abs = std::max(st.max_abs, err);
    st.raw = std::max(st.raw, diff);
    st.discrepancies += diff > 1e-5f;
}

template<class X, class Y, class F>
static void bench(const char * name, int n, const std::vector<X> & x, const std::vector<Y> & y, F fn) {
    constexpr int workers = 48, reps = 4096;
    double elapsed[2] = {};
    float sink[workers] = {};
    for (int which : {0, 1, 1, 0}) {
        std::vector<std::thread> threads;
        const auto start = std::chrono::steady_clock::now();
        for (int t = 0; t < workers; ++t) {
            threads.emplace_back([&, t, which] {
                float sum = 0;
                for (int i = 0; i < reps; ++i) {
                    asm volatile("" ::: "memory");
                    sum += which ? dot(x.size(), x.data(), y.data()) : incumbent(fn, n, x.data(), y.data());
                }
                sink[t] += sum;
            });
        }
        for (auto & thread : threads) { thread.join(); }
        elapsed[which] += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
    float total = 0;
    for (float v : sink) { total += v; }
    const double count = 2.0*workers*reps/1e9;
    std::printf("%s K=%d 48t ABBA aggregate ns/dot incumbent %.2f candidate %.2f checksum %g\n",
                name, n, elapsed[0]/count, elapsed[1]/count, total);
}

static void screen(int n, int mode, stats * st, bool run_bench) {
    std::mt19937 rng(1701 + n + mode);
    std::vector<block_q4_K> a(n/QK_K);
    std::vector<block_iq4_xs> b(n/QK_K);
    std::vector<block_q8_K> y(n/QK_K);
    std::vector<block_q8_0> c(n/QK8_0), z(n/QK8_0);
    const bool random = mode >= 4;
    const int lhs = mode < 2 ? -128 : 127;
    const int rhs = mode%2 ? 127 : -128;
    auto activation = [&]() {
        if (!random) { return rhs; }
        return mode == 20 ? int(rng()%256)-128 : int(rng()%255)-127;
    };
    double iq_fix = 0, q8_fix = 0;
    for (int i = 0; i < n/QK_K; ++i) {
        auto & u = a[i];
        auto & v = b[i];
        auto & w = y[i];
        u.d = v.d = _cvtss_sh(random ? (1 + rng()%8)/16384.f : 1.f/1024, 0);
        u.dmin = _cvtss_sh(1.f/2048, 0);
        w.d = random ? (1 + rng()%17)/4096.f : 1.f/1024;
        for (auto & q : u.qs) { q = random ? rng() : (mode < 2 ? 255 : 0); }
        for (auto & q : v.qs) { q = random ? rng() : (mode < 2 ? 0 : 255); }
        for (auto & s : u.scales) { s = random ? rng() : 255; }
        for (auto & s : v.scales_l) { s = random ? rng() : 0; }
        v.scales_h = random ? rng() : 0;
        int64_t q4_sum = 0, min_sum = 0, iq_sum = 0;
        for (int j = 0; j < QK_K; ++j) {
            const int g = j/32;
            const int r = w.qs[j] = activation();
            w.bsums[j/16] += r;
            const int q = (u.qs[32*(j/64)+j%32] >> (4*(g%2))) & 15;
            const int code = (v.qs[16*g+j%16] >> (4*((j/16)%2))) & 15;
            const int val = kvalues_iq4nl[code];
            const int sc = ((v.scales_l[g/2] >> (4*(g%2))) & 15) + ((v.scales_h >> (2*g)) & 3)*16 - 32;
            const auto * s = u.scales;
            const int scale = g < 4 ? s[g]%64 : s[g+4]%16 + 16*(s[g-4]/64);
            const int minimum = g < 4 ? s[g+4]%64 : s[g+4]/16 + 16*(s[g]/64);
            q4_sum += scale*q*r;
            min_sum += minimum*r;
            iq_sum += sc*val*r;
            if (val < 0 && r == -128) { iq_fix += -256*val*sc*fp16(v.d)*w.d; }
        }
        const sums qa = block_dot(u, w);
        CHECK(qa.dot == q4_sum && qa.minimum == min_sum);
        CHECK(block_dot(v, w).dot == iq_sum);
        ++st[0].checked;
        ++st[1].checked;
    }
    for (int i = 0; i < n/QK8_0; ++i) {
        c[i].d = _cvtss_sh(random ? (1 + rng()%13)/1024.f : 1.f/1024, 0);
        z[i].d = _cvtss_sh(1.f/1024, 0);
        int64_t sum = 0;
        for (int j = 0; j < QK8_0; ++j) {
            const int l = c[i].qs[j] = random ? int(rng()%256)-128 : lhs;
            const int r = z[i].qs[j] = activation();
            sum += l*r;
            if (l < 0 && r == -128) { q8_fix += -256*l*fp16(c[i].d)*fp16(z[i].d); }
        }
        CHECK(block_dot(c[i], z[i]).dot == sum);
        ++st[2].checked;
    }
    check(st[0], n, a, y, ggml_vec_dot_q4_K_q8_K, ggml_vec_dot_q4_K_q8_K_generic, 0);
    check(st[1], n, b, y, ggml_vec_dot_iq4_xs_q8_K, ggml_vec_dot_iq4_xs_q8_K_generic, iq_fix);
    check(st[2], n, c, z, ggml_vec_dot_q8_0_q8_0, ggml_vec_dot_q8_0_q8_0_generic, q8_fix);
    if (run_bench) {
        bench(st[0].name, n, a, y, ggml_vec_dot_q4_K_q8_K);
        bench(st[1].name, n, b, y, ggml_vec_dot_iq4_xs_q8_K);
        bench(st[2].name, n, c, z, ggml_vec_dot_q8_0_q8_0);
    }
}
#endif

int main(int argc, char ** argv) {
    prove({0, 15}, q4, 8, op::maddubs);
    prove({-127, 113}, iq4, 1, op::maddwd);
    prove(s8, q8, 0, op::maddwd);
    CHECK(*std::min_element(kvalues_iq4nl, kvalues_iq4nl+16) == -127);
    CHECK(*std::max_element(kvalues_iq4nl, kvalues_iq4nl+16) == 113);
#if defined(__AVX512BW__)
    ggml_cpu_init();
    witnesses();
    const bool benchmark = argc == 2 && std::strcmp(argv[1], "--bench-48t") == 0;
    CHECK(argc == 1 || benchmark);
    stats st[] = {{"Q4_K"}, {"IQ4_XS"}, {"Q8_0"}};
    for (int n : {256, 2048, 5120, 7168}) {
        for (int mode = 0; mode < 21; ++mode) { screen(n, mode, st, benchmark && mode == 4); }
    }
    for (const auto & s : st) {
        std::printf("%s exact integer blocks=%d max_abs=%g (generic on sign overflow) raw_max_abs=%g sign mismatches=%d\n",
                    s.name, s.checked, s.max_abs, s.raw, s.discrepancies);
    }
#else
    (void) argc;
    (void) argv;
    return 77;
#endif
}
