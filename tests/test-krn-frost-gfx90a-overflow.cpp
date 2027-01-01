// SPDX-License-Identifier: MIT
#include "../ggml/src/ggml-cuda/frost-gfx90a.h"
#include "../ggml/src/ggml-cuda/moe-overflow-table.h"
#include "../ggml/src/ggml-cuda/lora-routed-scale.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::abort(); } } while (0)

template<int Bits>
static void test_format() {
    frost::codebook book = {};
    for (int bank = 0; bank < 2; ++bank) {
        for (int r = 0; r < 16; ++r) {
            for (int j = 0; j < 8; ++j) {
                book.bank[bank][r][j] = (j * j + r * 11 + bank * 79) % 191 - 95;
            }
        }
    }
    int8_t tmp = 42;
    CHECK(!frost::lookup<Bits>(book, 0, 0, 1 << Bits, tmp));
    CHECK(!frost::lookup<Bits>(book, 0, 128, 0, tmp));
    CHECK(!frost::lookup<Bits>(book, 2, 0, 0, tmp));
    CHECK(tmp == 42);
    int8_t y[16][128] = {};
    float ref[16][128] = {};
    for (int bank = 0; bank < 2; ++bank) {
        for (int n = 0; n < 16; ++n) {
            frost::block<Bits> b = {};
            b.scale = bank ? 0xb800 : 0x4000;
            for (int k = 0; k < 128; ++k) {
                const int code = (k + n) % (1 << Bits);
                for (int bit = 0; bit < Bits; ++bit) {
                    const int pos = k * Bits + bit;
                    b.indices[pos / 8] |= ((code >> bit) & 1) << (pos % 8);
                }
                const int idx = (k / (1 << Bits)) * (1 << Bits) + code;
                ref[n][k] = book.bank[bank][idx / 8][idx % 8] * (bank ? 0.5f : 2.0f);
            }
            float out[130] = {};
            out[0] = out[129] = 123;
            CHECK(!frost::dequantize(b, book, out + 1, 127));
            CHECK(!frost::dequantize(b, book, out + 1, 129));
            if constexpr (Bits == 3) {
                CHECK(frost::dequantize_block_frost3(b, book, out + 1, 128));
            } else {
                CHECK(frost::dequantize_block_frost4(b, book, out + 1, 128));
            }
            CHECK(out[0] == 123 && out[129] == 123);
            CHECK(frost::decode(b, book, 128) == 0);
            for (int k = 0; k < 128; ++k) {
                CHECK(out[k + 1] == ref[n][k]);
                y[n][k] = frost::decode(b, book, k);
            }
        }
        for (int rows : {4, 16, 32}) {
            int8_t x[32][128] = {};
            for (int r = 0; r < rows; ++r) {
                for (int k = 0; k < 128; ++k) {
                    x[r][k] = (r * 31 + k * 17) % 256 - 128;
                }
            }
            for (int t = 0; t < (rows == 32 ? 128 : 64); ++t) {
                int acc[4] = {};
                frost::scalar_lane(x, y, t, acc);
                for (int i = 0; i < 4; ++i) {
                    const int r = t / 16 * 4 + i;
                    const int n = t % 16;
                    float total = 0;
                    for (int k = 0; k < 128; k += 32) {
                        float part = 0;
                        for (int j = k; j < k + 32; ++j) {
                            part += x[r][j] * ref[n][j];
                        }
                        CHECK(part == frost::dot_k32(x[r] + k, y[n] + k) * (bank ? 0.5f : 2.0f));
                        total += part;
                    }
                    CHECK(total == acc[i] * (bank ? 0.5f : 2.0f));
                }
            }
        }
    }
}

static void test_overflow() {
    const unsigned routes[] = {3, 0, 1, 5, 6, 9, 8, 4, 2, 7, 9};
    const float weights[] = {0.1f, 0.7f, -0.3f, 0.6f, 0.9f, 0.2f, 0.4f, -0.8f, 1, 0.12f, 0.23f};
    float host[30], baseline[3] = {};
    for (int i = 0; i < 30; ++i) {
        host[i] = (i - 17) * 0.13f;
    }
    for (unsigned slots : {10u, 4u, 0u}) {
        unsigned resident[10], winner[10];
        float vram[30] = {};
        const float * ptr[10] = {};
        moe_overflow::address_table<float> table = {
            {resident, winner, slots}, slots ? vram : nullptr, host, ptr, 3, 10
        };
        for (unsigned s = 0; s < slots; ++s) {
            resident[s] = slots == 4 ? s + 4 : s;
            winner[s] = moe_overflow::empty;
            std::copy_n(host + 3 * resident[s], 3, vram + 3 * s);
        }
        auto slot = [slots](unsigned e) { return slots ? e % slots : moe_overflow::empty; };
        if (slots == 4) {
            table.cache.reserve(0, 8);
            table.cache.reserve(0, 0);
            table.cache.reserve(0, 8);
            CHECK(winner[0] == 1 && resident[0] == 4);
            CHECK(table.resolve(0, 0) && ptr[0] == host);
            CHECK(table.resolve(8, 0) && ptr[8] == host + 24);
        }
        for (unsigned e : routes) {
            table.cache.reserve(slot(e), e);
        }
        for (unsigned e = 0; e < 10; ++e) {
            CHECK(table.resolve(e, slot(e)));
            const bool hit = slots == 10 || (slots == 4 && e >= 4 && e < 8);
            CHECK(ptr[e] == (hit ? vram + 3 * slot(e) : host + 3 * e));
        }
        CHECK(!table.resolve(10, 0));
        for (unsigned s = 0; s < slots; ++s) {
            CHECK(winner[s] == 0);
            CHECK(resident[s] == (slots == 4 ? s + 4 : s));
            CHECK(std::memcmp(vram + 3 * s, host + 3 * resident[s], 3 * sizeof(float)) == 0);
        }
        for (int i = 0; i < 3; ++i) {
            const float result = table.routed_sum(routes, weights, 11, i);
            if (slots == 10) {
                for (unsigned j = 0; j < 11; ++j) {
                    baseline[i] += weights[j] * host[3 * routes[j] + i];
                }
            }
            CHECK(std::memcmp(&result, baseline + i, sizeof(float)) == 0);
        }
    }
}

static void set_flag(const char * value) {
#ifdef _WIN32
    CHECK(_putenv_s("GGML_HIP_FROST_MFMA", value ? value : "") == 0);
#else
    CHECK((value ? setenv("GGML_HIP_FROST_MFMA", value, 1) : unsetenv("GGML_HIP_FROST_MFMA")) == 0);
#endif
}

int main() {
    static_assert(frost::block_frost3::format_id == 160 && frost::block_frost4::format_id == 161);
    set_flag(nullptr);
    CHECK(!frost::mfma_enabled());
    set_flag("0");
    CHECK(!frost::mfma_enabled());
    set_flag("1");
    CHECK(frost::mfma_enabled());
    CHECK(frost::magnitude(0x8001) == 0x1p-24f);
    CHECK(frost::magnitude(0x7bff) == 65504);
    test_format<3>();
    test_format<4>();
    test_overflow();
    float data[20] = {};
    routed_lora::lora_scales scales{data, 2, 10};
    CHECK(scales.set(0, 7, 0.375f) && scales.set(1, 7, -1.25f));
    CHECK(!scales.set(0, 10, 1) && !scales.set(2, 0, 1));
    CHECK(scales.apply(0, 7, 2, 4) == 3.5f && scales.apply(1, 7, 2, 4) == -3);
    CHECK(scales.apply(0, 8, 2, 4) == 2);
    CHECK(scales.set(0, 7, 0));
    CHECK(std::signbit(scales.apply(0, 7, -0.0f, NAN)));
    CHECK(scales.apply(0, 7, 2, NAN) == 2 && scales.apply(1, 7, 2, 4) == -3);
    std::puts("FROST, overflow and routed LoRA CPU checks passed");
}
