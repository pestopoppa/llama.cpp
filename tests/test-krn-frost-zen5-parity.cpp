// SPDX-License-Identifier: MIT
#include "ggml-cpu/frost-zen5.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::exit(1); } } while (0)

static std::mt19937 rng(5203);
static float max_abs[2] = {};
static int comparisons = 0;

static frost_codebook make_book() {
    frost_codebook cb;
    for (int i = 0; i < 256; ++i) {
        cb.bank[0][i] = i - 128;
        cb.bank[1][i] = 127 - i;
    }
    return cb;
}

template<class B>
static void layout(const frost_codebook & cb) {
    constexpr int n = 1 << B::bits;
    const uint8_t t3[] = {0x20,0x88,0x41,0x8a,0x39,0x28,0xa9,0xc5,0x9a,0x7b};
    const uint8_t t4[] = {0x10,0x32,0x54,0x76,0x98,0xba,0xdc,0xfe};
    const uint8_t v3[] = {0x88,0xc6,0xfa};
    uint8_t t[16], v[128];
    for (int i = 0; i < 128; ++i) {
        t[i/8] = i/8;
        v[i] = i%n;
    }
    for (float d : {0.0f, -0.0f, 1.5f, -1.5f}) {
        B b;
        frost::encode(b, d, t, v);
        const int bank = std::signbit(d) ? 1 : 0;
        CHECK(b.d == ((bank << 15) | (d == 0 ? 0 : 0x3e00)));
        CHECK(std::memcmp(b.tables, n == 8 ? t3 : t4, sizeof(b.tables)) == 0);
        for (size_t i = 0; i < sizeof(b.qs); ++i) {
            CHECK(b.qs[i] == (n == 8 ? v3[i%3] : t4[i%8]));
        }
        float x[128], y[128];
        int8_t decoded[128];
        frost::dequantize(b, x, cb);
        for (int h = 0; h < 2; ++h) {
            _mm512_storeu_si512(decoded + 64*h, frost::decode64(b, h, cb));
        }
        for (int i = 0; i < 128; ++i) {
            const int expected = cb.bank[bank][t[i/8]*n + v[i]];
            CHECK(frost::value(b, i, cb) == expected && decoded[i] == expected);
            CHECK(x[i] == std::fabs(d)*expected);
        }
        frost::quantize(b, d, x, cb);
        CHECK((b.d >> 15) == bank);
        frost::dequantize(b, y, cb);
        CHECK(std::equal(x, x+128, y));
    }
}

template<class B>
static std::vector<B> weights(int k, bool extreme = false) {
    std::vector<B> w(k/128);
    int i = 0;
    for (B & b : w) {
        b.d = _cvtss_sh((i++%2 ? -1 : 1)*(1 + int(rng()%31))/4096.0f, 0);
        for (auto & t : b.tables) {
            t = extreme ? 0 : rng();
        }
        for (auto & v : b.qs) {
            v = extreme ? 0 : rng();
        }
    }
    return w;
}

using rows = std::vector<block_q8_0>;
static auto single_kernel(const block_frost3 *) { return ggml_vec_dot_frost3_q8_0_zen5; }
static auto single_kernel(const block_frost4 *) { return ggml_vec_dot_frost4_q8_0_zen5; }

static rows activations(int k, bool extreme) {
    rows a(16*k/32);
    for (auto & b : a) {
        b.d = _cvtss_sh((int(rng()%63)-31)/8192.0f, 0);
        for (auto & v : b.qs) {
            v = extreme ? -128 : int(rng()%256)-128;
        }
    }
    return a;
}

template<class B>
static void parity(const std::vector<B> & w, const rows & a, const frost_codebook & cb,
                   float * ref, float * tile, bool extreme = false) {
    const int k = int(w.size())*128;
    const int stride = k/32;
    std::vector<int32_t> trace(16*stride), expected(stride), single(stride);
    frost::dot_tile<16>(k, w.data(), a.data(), cb, tile, trace.data());
    for (int m = 0; m < 16; ++m) {
        const auto * x = a.data() + m*stride;
        ref[m] = frost::dot_ref(k, w.data(), x, cb, expected.data());
        const float result = single_kernel(w.data())(k, w.data(), x, cb, single.data());
        CHECK(single == expected);
        CHECK(std::equal(expected.begin(), expected.end(), trace.begin() + m*stride));
        if (extreme) {
            CHECK(expected[0] == 32*128*128);
        }
        comparisons += 2*stride;
        for (float actual : {result, tile[m]}) {
            const float err = std::fabs(actual - ref[m]);
            CHECK(err <= 1e-5f);
            float & peak = max_abs[B::bits-3];
            peak = std::max(peak, err);
        }
    }
}

// Repeat a small set of gate/up channels across the down projection.
static void swiglu(int k, const rows & a, const frost_codebook & c3, const frost_codebook & c4) {
    float gate[2][16], up[2][16], hidden[2][16][32];
    for (int j = 0; j < 32; ++j) {
        parity(weights<block_frost3>(k), a, c3, gate[0], gate[1]);
        parity(weights<block_frost3>(k), a, c3, up[0], up[1]);
        for (int s = 0; s < 2; ++s) {
            for (int m = 0; m < 16; ++m) {
                const float g = gate[s][m];
                hidden[s][m][j] = g*up[s][m]/(1 + std::exp(-g));
            }
        }
    }
    rows q[2] = {rows(a.size()), rows(a.size())};
    for (int s = 0; s < 2; ++s) {
        for (int m = 0; m < 16; ++m) {
            float peak = 0;
            for (float v : hidden[s][m]) {
                peak = std::max(peak, std::fabs(v));
            }
            CHECK(peak > 0 && std::isfinite(peak));
            block_q8_0 b;
            b.d = _cvtss_sh(peak/127, 0);
            for (int j = 0; j < 32; ++j) {
                b.qs[j] = std::lround(127*hidden[s][m][j]/peak);
            }
            std::fill_n(q[s].begin() + m*(k/32), k/32, b);
        }
    }
    CHECK(std::memcmp(q[0].data(), q[1].data(), a.size()*sizeof(block_q8_0)) == 0);
    parity(weights<block_frost4>(k), q[1], c4, gate[0], gate[1]);
}

template<class B>
static void bench(const frost_codebook & cb) {
    constexpr int k = 7168;
    const auto w = weights<B>(k);
    const auto a = activations(k, false);
    std::vector<std::thread> workers;
    double sums[48] = {};
    const auto start = std::chrono::steady_clock::now();
    for (int t = 0; t < 48; ++t) {
        workers.emplace_back([&, t]() {
            float out[16];
            for (int i = 0; i < 1000; ++i) {
                frost::dot_tile<16>(k, w.data(), a.data(), cb, out);
                sums[t] += out[i%16];
            }
        });
    }
    for (auto & worker : workers) {
        worker.join();
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    double total = 0;
    for (double s : sums) {
        total += s;
    }
    std::printf("FROST%d 48 threads M=16 %.2f Gweights/s checksum=%g\n", B::bits, 48*1000*16.0*k/sec/1e9, total);
}

int main(int argc, char ** argv) {
    CHECK(argc == 1 || (argc == 2 && std::strcmp(argv[1], "--bench-48t") == 0));
    const auto cb = make_book();
    layout<block_frost3>(cb);
    layout<block_frost4>(cb);
    auto c3 = cb, c4 = cb;
    for (int b = 0; b < 2; ++b) {
        std::shuffle(c3.bank[b], c3.bank[b]+256, rng);
        std::shuffle(c4.bank[b], c4.bank[b]+256, rng);
    }
    for (int k : {128, 256, 2048, 5120, 7168}) {
        float ref[16], tile[16];
        const rows a = activations(k, false), edge = activations(k, true);
        parity(weights<block_frost3>(k), a, c3, ref, tile);
        parity(weights<block_frost4>(k), a, c4, ref, tile);
        parity(weights<block_frost3>(k, true), edge, cb, ref, tile, true);
        parity(weights<block_frost4>(k, true), edge, cb, ref, tile, true);
        swiglu(k, a, c3, c4);
    }
    std::printf("FROST3 max_abs=%g FROST4 max_abs=%g exact Q8 sums=%d FROST3.5 SwiGLU OK\n",
                max_abs[0], max_abs[1], comparisons);
    if (argc == 2) {
        bench<block_frost3>(c3);
        bench<block_frost4>(c4);
    }
}
