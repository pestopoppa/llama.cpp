// Exhaustive CPU verifier for e4m3fn_bitwise_gfx90a.cuh (independent double/rational oracle).
#include "../ggml/src/ggml-cuda/e4m3fn-bitwise-gfx90a.cuh"

#include <algorithm>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

using namespace e4m3fn;
static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { ++g_fail; if (g_fail < 30) { std::printf("FAIL %s:%d ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)

// Oracle: exact rational value of an FN byte, computed in double from the OCP definition.
static double oracle_decode(int b, bool* is_nan) {
  const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
  *is_nan = (e == 15 && m == 7);
  double v = (e == 0) ? std::ldexp((double)m, -9) : std::ldexp(1.0 + m / 8.0, e - 7);
  return s ? -v : v;
}

static double g_pos[127];  // sorted finite non-negative values, index == code

static uint8_t oracle_encode(float f) {
  if (std::isnan(f)) return std::signbit(f) ? 0xFF : 0x7F;
  const uint8_t s = std::signbit(f) ? 0x80 : 0x00;
  const double x = std::fabs((double)f);
  if (x >= 448.0) return s | 0x7E;  // includes Inf: satfinite
  if (x == 0.0) return s;
  const int ex = std::ilogb(x);
  const double q = (ex < -6) ? std::ldexp(1.0, -9) : std::ldexp(1.0, ex - 3);
  const double r = std::nearbyint(x / q) * q;  // exact; FE_TONEAREST = RNE
  if (r > 448.0) return s | 0x7E;
  const double* p = std::lower_bound(g_pos, g_pos + 127, r);
  if (p == g_pos + 127 || *p != r) { std::printf("oracle bug %a\n", x); return 0xEE; }
  return (uint8_t)(s | (p - g_pos));
}

int main() {
  std::fesetround(FE_TONEAREST);
  for (int c = 0; c < 127; ++c) { bool n; g_pos[c] = oracle_decode(c, &n); }

  // (a) all 256 bytes decode bit-exact; LUT equivalence
  uint32_t lut[256];
  for (int b = 0; b < 256; ++b) {
    bool nan; const double v = oracle_decode(b, &nan);
    const float f = e4m3fn_to_f32_bitwise((uint8_t)b);
    lut[b] = f32_bits((float)v);
    if (nan) { CHECK(std::isnan(f) && (bool)std::signbit(f) == (b >= 128), "nan byte %02x", b); continue; }
    CHECK(f32_bits(f) == lut[b], "decode %02x got %08x want %08x", b, f32_bits(f), lut[b]);
    CHECK((uint32_t)e4m3fn_to_bf16_bits((uint8_t)b) << 16 == f32_bits(f), "bf16 exact %02x", b);
  }
  CHECK(f32_bits(e4m3fn_to_f32_bitwise(0x00)) == 0x00000000u, "+0");
  CHECK(f32_bits(e4m3fn_to_f32_bitwise(0x80)) == 0x80000000u, "-0 (not FNUZ NaN)");
  CHECK(e4m3fn_to_f32_bitwise(0x7E) == 448.0f && e4m3fn_to_f32_bitwise(0xFE) == -448.0f, "max");
  for (int k = 1; k <= 7; ++k)
    CHECK(e4m3fn_to_f32_bitwise((uint8_t)k) == std::ldexp((float)k, -9), "subnormal %d", k);

  // (b) round trip
  int rt = 0;
  for (int b = 0; b < 256; ++b) {
    const uint8_t e = f32_to_e4m3fn_sat_bitwise(e4m3fn_to_f32_bitwise((uint8_t)b));
    if ((b & 0x7F) == 0x7F) CHECK(e == b, "nan rt %02x->%02x", b, e);
    else { CHECK(e == b, "rt %02x->%02x", b, e); ++rt; }
  }
  CHECK(rt == 254, "254 finite");

  // (c) Inf + named edges
  CHECK(f32_to_e4m3fn_sat_bitwise(INFINITY) == 0x7E, "+inf");
  CHECK(f32_to_e4m3fn_sat_bitwise(-INFINITY) == 0xFE, "-inf");
  CHECK(f32_to_e4m3fn_sat_bitwise(1e30f) == 0x7E && f32_to_e4m3fn_sat_bitwise(-464.0f) == 0xFE, "sat");
  CHECK(f32_to_e4m3fn_sat_bitwise(-0.0f) == 0x80 && f32_to_e4m3fn_sat_bitwise(0.0f) == 0x00, "zeros");
  CHECK(f32_to_e4m3fn_sat_bitwise(-std::ldexp(1.0f, -10)) == 0x80, "-tie underflow keeps sign");
  CHECK(f32_to_e4m3fn_sat_bitwise(std::nextafter(std::ldexp(1.0f, -10), 1.0f)) == 0x01, "just over tie");
  CHECK(f32_to_e4m3fn_sat_bitwise(std::ldexp(15.0f, -10)) == 0x08, "7.5*2^-9 -> 2^-6 (tie even)");
  CHECK(f32_to_e4m3fn_sat_bitwise(std::ldexp(13.0f, -10)) == 0x06, "6.5*2^-9 -> 6 (tie even)");
  CHECK(f32_to_e4m3fn_sat_bitwise(std::nanf("")) == 0x7F && f32_to_e4m3fn_sat_bitwise(-std::nanf("")) == 0xFF, "nan");

  // (d) f32->e4m3fn vs oracle. Full 2^32 takes ~12 s on 2 cores, so run: (1) DENSE-exhaustive over
  // every f32 with biased exponent 112..137 (|x| in [2^-15, 2^11): all subnormal/normal/saturation
  // boundaries, both signs), (2) strided sweep (stride 61 + boundary low words) over all 2^32 patterns
  // covering every exponent / NaN / Inf / f32-denormal region.
  std::atomic<uint64_t> mism{0}, checked{0};
  auto check_one = [&](uint32_t u, uint64_t& bad) {
    const float f = bits_f32(u);
    const uint8_t got = f32_to_e4m3fn_sat_bitwise(f), want = oracle_encode(f);
    if (got != want && ++bad < 4) std::printf("mismatch %08x got %02x want %02x\n", u, got, want);
  };
  auto worker = [&](int id) {
    std::fesetround(FE_TONEAREST);
    uint64_t bad = 0, n = 0;
    for (uint32_t sgn = 0; sgn < 2; ++sgn)
      for (uint32_t ea = 112 + (uint32_t)id; ea <= 137; ea += 2)
        for (uint32_t m = 0; m < (1u << 23); ++m, ++n) check_one((sgn << 31) | (ea << 23) | m, bad);
    static const uint32_t lows[] = {0u, 1u, 2u, 0x7FFFu, 0x8000u, 0x8001u, 0xFFFEu, 0xFFFFu};
    for (uint32_t hi = (uint32_t)id; hi < 65536u; hi += 2) {
      for (uint32_t lo = 0; lo < 65536u; lo += 61u, ++n) check_one((hi << 16) | lo, bad);
      for (uint32_t lo : lows) { check_one((hi << 16) | lo, bad); ++n; }
    }
    mism += bad; checked += n;
  };
  std::thread t0(worker, 0), t1(worker, 1);
  t0.join(); t1.join();
  CHECK(mism.load() == 0, "f32 sweep mismatches=%llu", (unsigned long long)mism.load());

  // (e) FN vs FNUZ
  CHECK(e4m3fn_vs_fnuz_check() == FN_VS_FNUZ_ALL, "fn_vs_fnuz mask=%x", e4m3fn_vs_fnuz_check());
  CHECK(std::isnan(e4m3fnuz_to_f32_reference(0x80)) && !std::isnan(e4m3fn_to_f32_bitwise(0x80)), "0x80");
  int diverge = 0;
  for (int b = 0; b < 256; ++b) {
    const float a = e4m3fn_to_f32_bitwise((uint8_t)b), z = e4m3fnuz_to_f32_reference((uint8_t)b);
    if (!(a == z) || f32_bits(a) != f32_bits(z)) ++diverge;
  }
  CHECK(diverge >= 254, "FN/FNUZ must differ on (almost) every byte; diverge=%d", diverge);

  // (f) dot parity vs FP64
  std::mt19937 rng(1234);
  const int ns[] = {1, 7, 64, 128, 1000, 4096};
  for (int mode = 0; mode < 4; ++mode)
    for (int n : ns) {
      std::vector<uint8_t> q(n); std::vector<float> x(n); std::vector<uint16_t> xb(n);
      for (int i = 0; i < n; ++i) {
        uint8_t b;
        do { b = (uint8_t)rng(); } while ((b & 0x7F) == 0x7F);
        if (mode == 1) b = (uint8_t)((b & 0x80) | (b & 7));                   // subnormals
        if (mode == 2) b = (uint8_t)((b & 0x80) | (rng() & 1 ? 0x7E : 0x01)); // extremes
        q[i] = b;
        float v = std::ldexp((float)(int)(rng() % 255 - 127), (int)(rng() % 16) - 8);
        if (mode == 3) v = (i & 1) ? -std::fabs(v) : std::fabs(v);              // mixed sign
        xb[i] = (uint16_t)(f32_bits(v) >> 16); x[i] = bf16_bits_to_f32(xb[i]);
      }
      double ref = 0, mag = 0; bool nb;
      for (int i = 0; i < n; ++i) { const double p = oracle_decode(q[i], &nb) * x[i]; ref += p; mag += std::fabs(p); }
      const double tol = (n + 2) * std::ldexp(1.0, -24) * mag + 1e-30;
      const double d32 = e4m3fn_f32_dot_f32(q.data(), x.data(), n), d16 = e4m3fn_bf16_dot_f32(q.data(), xb.data(), n);
      CHECK(std::fabs(d32 - ref) <= tol, "f32 dot mode%d n%d err %g tol %g", mode, n, std::fabs(d32 - ref), tol);
      CHECK(f32_bits((float)d16) == f32_bits((float)d32), "bf16 vs f32 dot identical mode%d n%d", mode, n);
    }

  std::printf("%s: failures=%d sweep_mismatches=%llu checked=%llu roundtrip_finite=%d fn_vs_fnuz=0x%x\n",
              g_fail ? "FAIL" : "PASS", g_fail, (unsigned long long)mism.load(), (unsigned long long)checked.load(), rt, e4m3fn_vs_fnuz_check());
  return g_fail ? 1 : 0;
}
