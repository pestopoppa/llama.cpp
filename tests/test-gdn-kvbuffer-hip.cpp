#include "llama-gdn-kvbuffer.h"
#include "gdn-kvbuffer.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
using dims = llama_gdn_kvbuffer_dims;
using floats = std::vector<float>;
using blob = std::vector<uint8_t>;
constexpr int thresholds[] = { 4, 8, 16, 22, 32 };
constexpr int K = 16*128, V = 48*128, H = 48;
constexpr size_t state_bytes = V*128*sizeof(float);

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #x); std::exit(1); } } while (0)
#define HIP(x) do { hipError_t err = (x); if (err != hipSuccess) { \
    std::fprintf(stderr, "line %d: %s: %s\n", __LINE__, #x, hipGetErrorString(err)); std::exit(1); } } while (0)

struct device {
    float * p;
    explicit device(size_t bytes) {
        HIP(hipMalloc(reinterpret_cast<void **>(&p), bytes));
        HIP(hipMemset(p, 0, bytes));
    }
    device(const device &) = delete;
    device & operator=(const device &) = delete;
    ~device() { HIP(hipFree(p)); }
};

struct inputs {
    floats data;
    device gpu;
    std::vector<llama_gdn_kvbuffer_tok> cpu;
    int count;

    explicit inputs(int n) : data(n*(2*K + V + 2*H)), gpu(data.size()*4), count(n) {
        std::mt19937 rng(1234);
        std::normal_distribution<float> normal;
        std::uniform_real_distribution<float> value(-1, 1), gate(-0.3f, -0.001f);
        float * q = data.data(), * k = q + n*K, * v = k + n*K, * g = v + n*V, * beta = g + n*H;
        for (int t = 0; t < n; ++t) {
            cpu.push_back({ q, k, v, g, beta });
            for (float * vec : { q, k }) {
                for (int i = 0; i < K; i += 128) {
                    double norm = 1e-6;
                    for (int j = i; j < i + 128; ++j) {
                        vec[j] = normal(rng);
                        norm += double(vec[j])*vec[j];
                    }
                    const float inv = 1.0/std::sqrt(norm);
                    for (int j = i; j < i + 128; ++j) {
                        vec[j] *= inv;
                    }
                }
            }
            for (int i = 0; i < V; ++i) {
                v[i] = value(rng);
            }
            for (int i = 0; i < H; ++i) {
                g[i] = gate(rng);
                beta[i] = 1/(1 + std::exp(-normal(rng)));
            }
            q += K; k += K; v += V; g += H; beta += H;
        }
        HIP(hipMemcpy(gpu.p, data.data(), data.size()*4, hipMemcpyHostToDevice));
    }

    gdn_kvb_input at(int t) const {
        CHECK(t >= 0 && t < count);
        const auto & x = cpu[t];
        auto ptr = [&](const float * p) { return gpu.p + (p - data.data()); };
        return { ptr(x.q), ptr(x.k), ptr(x.v), ptr(x.g), ptr(x.beta) };
    }
};

struct pool {
    device arena, output;
    std::vector<gdn_kvb_slot> slots;
    pool(dims d, int np, bool half = false) :
        arena(np*gdn_kvb_slot{nullptr, d.H_k, d.H_v, d.m, d.W, half}.capacity_bytes()), output(np*d.W*V*4) {
        gdn_kvb_slot s{arena.p, d.H_k, d.H_v, d.m, d.W, half};
        for (int i = 0; i < np; ++i) {
            slots.push_back(s);
            s.base += s.capacity_bytes()/4;
        }
    }
};

static floats readback(const float * p, size_t n) {
    floats x(n);
    HIP(hipMemcpy(x.data(), p, n*4, hipMemcpyDeviceToHost));
    return x;
}

static float compare(const floats & x, const float * ref, float tol) {
    float peak = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        const float err = std::abs(x[i] - ref[i]);
        if (!(err <= tol)) {
            std::fprintf(stderr, "index %zu: %.9g vs %.9g, tolerance %.9g\n", i, x[i], ref[i], tol);
            std::exit(1);
        }
        peak = std::max(peak, err);
    }
    return peak;
}

struct errors {
    float output = 0, state = 0;
};

static errors parity(const inputs & in, dims d, bool half = false) {
    pool p(d, 1, half);
    auto & s = p.slots[0];
    llama_gdn_kvbuffer cpu(d, 1);
    floats ref(d.W*V);
    errors peak;
    const float tol = half ? 0.002f : 1e-6f;
    std::mt19937 rng(42 + d.m);
    const int steps = half ? 64 : 1024;
    for (int t = 0; t < steps;) {
        const int n = std::min(d.W, steps - t);
        const int a = std::uniform_int_distribution<int>(1, n)(rng);
        cpu.verify(0, &in.cpu[t], n, ref.data());
        HIP(s.verify(in.at(t), n, p.output.p));
        peak.output = std::max(peak.output, compare(readback(p.output.p, n*V), ref.data(), tol));
        cpu.accept(0, a);
        HIP(s.accept(a));
        t += a;
        CHECK(cpu.len(0) == s.len);
        if (s.len >= d.m || t == steps) {
            cpu.fold(0);
            HIP(s.fold());
            peak.state = std::max(peak.state, compare(readback(s.base, d.state_floats()), cpu.base(0), tol));
        }
    }
    return peak;
}

static blob save(const gdn_kvb_slot & s) {
    blob b;
    HIP(s.save(b));
    return b;
}

static void rollback(const inputs & in, dims d, bool half) {
    pool p(d, 2, half);
    auto & a = p.slots[0];
    auto & b = p.slots[1];
    float * out = p.output.p;
    for (int t : { 0, 8, 16 }) {
        const int n = t == 16 ? 5 : 8;
        HIP(a.verify(in.at(t), n, out));
        HIP(a.accept(n));
        if (a.len >= d.m) {
            HIP(a.fold());
        }
    }
    const blob prefix = save(a);
    HIP(a.verify(in.at(21), 8, out));
    CHECK(save(a) == prefix);
    if (!half) {
        llama_gdn_kvbuffer cpu(d, 1);
        CHECK(cpu.load(0, prefix.data(), prefix.size()));
        blob roundtrip;
        cpu.save(0, roundtrip);
        CHECK(roundtrip == prefix);
    }
    for (int j = 0; j <= 8; ++j) {
        HIP(a.load(prefix));
        HIP(b.load(prefix));
        CHECK(!a.pending && save(b) == prefix);
        HIP(a.verify(in.at(21), 8, out));
        HIP(a.accept(j));
        if (j) {
            HIP(b.verify(in.at(21), j, out + 8*V));
            compare(readback(out, j*V), readback(out + 8*V, j*V).data(), 0);
        }
        HIP(b.accept(j));
        CHECK(save(a) == save(b));
        HIP(a.verify(in.at(29), 4, out));
        HIP(b.verify(in.at(29), 4, out + 8*V));
        compare(readback(out, 4*V), readback(out + 8*V, 4*V).data(), 0);
        HIP(a.accept(4));
        HIP(b.accept(4));
        HIP(a.fold());
        HIP(b.fold());
        CHECK(save(a) == save(b));
    }
}

static void isolation(const inputs & in, dims d, int np) {
    pool p(d, np);
    std::vector<blob> checkpoints(np);
    for (int i = 0; i < np; ++i) {
        checkpoints[i] = save(p.slots[i]);
    }
    for (int r = 0; r < 5*np; ++r) {
        const int i = r%np;
        auto & s = p.slots[i];
        HIP(s.verify(in.at(8*r), 8, p.output.p));
        HIP(s.accept(3 + i%5));
        if (s.len >= d.m) {
            HIP(s.fold());
        }
        checkpoints[i] = save(s);
        for (int k = 0; k < np; ++k) {
            if (i != k) {
                CHECK(save(p.slots[k]) == checkpoints[k]);
            }
        }
    }
    for (int i = 0; i < np; ++i) {
        auto & s = p.slots[i];
        HIP(s.verify(in.at(400), 8, p.output.p));
        const auto expected = readback(p.output.p, 8*V);
        HIP(s.accept(8));
        HIP(s.fold());
        const blob final = save(s);
        HIP(hipMemset(s.base, 0xff, s.capacity_bytes()));
        HIP(s.load(checkpoints[i]));
        CHECK(save(s) == checkpoints[i]);
        HIP(s.verify(in.at(400), 8, p.output.p));
        compare(readback(p.output.p, 8*V), expected.data(), 0);
        HIP(s.accept(8));
        HIP(s.fold());
        CHECK(save(s) == final);
    }
}

struct timer {
    hipEvent_t start, stop;
    timer() {
        HIP(hipEventCreate(&start));
        HIP(hipEventCreate(&stop));
    }
    ~timer() {
        HIP(hipEventDestroy(start));
        HIP(hipEventDestroy(stop));
    }
    template<class F>
    double measure(F fn) {
        HIP(hipEventRecord(start, nullptr));
        fn();
        HIP(hipEventRecord(stop, nullptr));
        HIP(hipEventSynchronize(stop));
        float ms;
        HIP(hipEventElapsedTime(&ms, start, stop));
        return 1000.0*ms;
    }
};

// One step processes W tokens for each sequence in one layer. Start both paths
// at the same m-1 prefix, so every timed fold flushes exactly m-1+W factors.
static void benchmark(const inputs & in, dims d, int np, bool json) {
    pool p(d, np);
    const size_t stride = (1 + d.W)*state_bytes;
    device snapshots(np*stride), initial(np*state_bytes), dense_out(np*d.W*V*4);
    llama_gdn_kvbuffer cpu(d, 1);
    floats tmp(d.W*V), state(d.state_floats());
    for (int i = 0; i < np; ++i) {
        cpu.clear(0);
        for (int t = 0; t < d.m - 1;) {
            const int n = std::min(d.W, d.m - 1 - t);
            cpu.verify(0, &in.cpu[64*i + t], n, tmp.data());
            cpu.accept(0, n);
            t += n;
        }
        blob prefix;
        cpu.save(0, prefix);
        HIP(p.slots[i].load(prefix));
        cpu.materialize(0, state.data());
        HIP(hipMemcpy(initial.p + i*d.state_floats(), state.data(), state_bytes, hipMemcpyHostToDevice));
    }
    timer clock;
    double verify = 0, scan = 0;
    std::vector<double> flush;
    constexpr int samples = 100;
    for (int r = -8; r < samples; ++r) {
        for (int i = 0; i < np; ++i) {
            auto & s = p.slots[i];
            // Fold only overwrites the base, leaving the prefix records reusable.
            HIP(hipMemsetAsync(s.base, 0, state_bytes, nullptr));
            s.len = d.m - 1;
            HIP(hipMemcpyAsync(snapshots.p + i*stride/4, initial.p + i*d.state_floats(),
                               state_bytes, hipMemcpyDeviceToDevice, nullptr));
        }
        auto draft = [&](int i) { return in.at(64*i + 32 + (r + 8)%24); };
        const double v = clock.measure([&] {
            for (int i = 0; i < np; ++i) {
                HIP(p.slots[i].verify(draft(i), d.W, p.output.p + i*d.W*V));
            }
        });
        for (auto & s : p.slots) {
            HIP(s.accept(d.W));
            CHECK(s.len == d.cap());
        }
        const double f = clock.measure([&] {
            for (auto & s : p.slots) {
                HIP(s.fold());
            }
        });
        const double b = clock.measure([&] {
            for (int i = 0; i < np; ++i) {
                float * live = snapshots.p + i*stride/4;
                HIP(gdn_kvb_scan(live, d.H_k, d.H_v, draft(i), d.W, dense_out.p + i*d.W*V));
                HIP(hipMemcpyAsync(live, live + d.state_floats(), state_bytes, hipMemcpyDeviceToDevice, nullptr));
            }
        });
        if (r == -1) {
            compare(readback(p.output.p, np*d.W*V), readback(dense_out.p, np*d.W*V).data(), 1e-6f);
            for (int i = 0; i < np; ++i) {
                compare(readback(p.slots[i].base, d.state_floats()),
                        readback(snapshots.p + i*stride/4, d.state_floats()).data(), 1e-6f);
            }
        }
        if (r >= 0) {
            verify += v;
            scan += b;
            flush.push_back(f);
        }
    }
    std::sort(flush.begin(), flush.end());
    const double p99 = flush[(99*samples + 99)/100 - 1];
    CHECK(p.slots[0].capacity_bytes() == d.slot_bytes());
    const double saved = 48.0*np*(stride - d.slot_bytes())/1048576.0;
    std::printf(json ?
        "{\"m\":%d,\"W\":%d,\"np\":%d,\"verify_us\":%.4f,\"fold_p99_us\":%.4f,\"scan_copy_us\":%.4f,\"saved_MiB\":%.17g}" :
        "m=%d W=%d np=%d verify=%.4f us fold p99=%.4f us scan+copy=%.4f us saved=%.17g MiB\n",
        d.m, d.W, np, verify/samples, p99, scan/samples, saved);
}
} // namespace

int main(int argc, char ** argv) {
    bool json = false, bench = true;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--json")) {
            json = true;
        } else if (!std::strcmp(argv[i], "--no-bench")) {
            bench = false;
        } else {
            return 2;
        }
    }
    int id, wave;
    HIP(hipGetDevice(&id));
    HIP(hipDeviceGetAttribute(&wave, hipDeviceAttributeWarpSize, id));
    CHECK(wave == 64);
    inputs in(1024);
    dims d;
    d.H_v = H;
    errors max_err;
    for (int m : thresholds) {
        d.m = m;
        for (int w : { 1, 4, 8 }) {
            d.W = w;
            const auto e = parity(in, d);
            max_err.output = std::max(max_err.output, e.output);
            max_err.state = std::max(max_err.state, e.state);
        }
    }
    d.m = 16;
    d.W = 8;
    parity(in, d, true);
    rollback(in, d, false);
    rollback(in, d, true);
    for (int np : { 1, 4, 8 }) {
        isolation(in, d, np);
    }
    std::printf(json ?
        "{\"steps\":1024,\"max_output_error\":%.9g,\"max_state_error\":%.9g,\"rollback_error\":0,"
        "\"fp16_pass\":true,\"isolation_pass\":true,\"checkpoint_pass\":true,\"layers\":48,"
        "\"timing_unit\":\"one layer, W tokens per sequence, serial slots\",\"prefix\":\"m-1\",\"benchmarks\":[" :
        "PASS 1024 steps per m/W, max output %.9g state %.9g, exact rollback, isolation, checkpoints and FP16\n",
        max_err.output, max_err.state);
    bool first = true;
    if (bench) {
        for (int m : thresholds) {
            d.m = m;
            for (int w : { 4, 8 }) {
                d.W = w;
                for (int np : { 1, 4, 8 }) {
                    if (json && !first) {
                        std::printf(",");
                    }
                    benchmark(in, d, np, json);
                    first = false;
                }
            }
        }
    }
    if (json) {
        std::puts("]}");
    }
}
