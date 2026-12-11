// Model-free test of the PHOTON/Lux KV pooling math (src/llama-kv-compress.{h,cpp}): the row plan (sink / landmarks /
// protected spans / local tail), the C0-C2 mean-pool + beta, the safetensors reader and the C3 low-rank residual.
// The REF_* tables were produced by the Python reference (COLAB-PHOTON-KV-COMPRESSOR-27B-1: lexical_scores,
// split_context, pool_kv_chunks and PhotonKVCompressor.forward).

#include "../src/llama-kv-compress.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static const std::vector<float> REF_BETA = { 1.38629436f, 1.60943794f, 1.38629436f, 0.0f };
static const std::vector<llama_pos> REF_LAST = { 14, 19, 24, 27 };
static const std::vector<float> REF_MEAN = {
    0.11161833f, 0.24030788f, 0.25597686f, 0.15125595f, -0.024603005f, -0.1888908f, -0.26434028f, -0.21546641f,
    -0.065255322f, 0.11564638f, 0.24215776f, 0.25477856f, 0.14757304f, -0.029038407f, -0.19199263f, -0.26464969f,
    -0.2128379f, -0.060925126f, 0.11964174f, 0.24393918f, 0.25350821f, 0.14384842f, -0.033465579f, -0.1950402f,
    -0.26488432f, -0.21014924f, -0.056577682f, 0.12360325f, 0.24565163f, 0.25216621f, 0.1400831f, -0.037883289f,
    -0.19803259f, -0.26504403f, -0.20740117f, -0.052214265f, 0.12752981f, 0.24729463f, 0.25075293f, 0.13627818f,
    -0.042290308f, -0.20096901f, -0.26512885f, -0.20459443f, -0.047836091f, 0.13142036f, 0.24886772f, 0.24926873f,
    -0.12281207f, -0.16512506f, -0.12977715f, -0.033393003f, 0.07869637f, 0.15377361f, 0.15652874f, 0.085665926f,
    -0.025486898f, -0.1246528f, -0.16519259f, -0.12803969f, -0.030667758f, 0.081127733f, 0.1547676f, 0.1556178f,
    0.083278537f, -0.028227901f, -0.12645833f, -0.16521347f, -0.12626608f, -0.027933812f, 0.083536193f, 0.15571778f,
    0.15466289f, 0.080867611f, -0.030960953f, -0.12822813f, -0.16518757f, -0.12445675f, -0.025191963f, 0.085920982f,
    0.15662397f, 0.15366423f, 0.078433827f, -0.033685245f, -0.12996159f, -0.16511503f, -0.12261222f, -0.022442997f,
    0.088281527f, 0.15748587f, 0.15262216f, 0.075977847f, -0.03640002f, -0.13165841f, -0.16499576f, -0.12073306f,
    0.25090817f, 0.24712148f, 0.12710968f, -0.052683756f, -0.20769922f, -0.2650305f, -0.19771378f, -0.037409186f,
    0.14048952f, 0.25231382f, 0.24547097f, 0.1231793f, -0.057045542f, -0.21044096f, -0.26486272f, -0.1947154f,
    -0.032990392f, 0.14425051f, 0.25364816f, 0.24375109f, 0.1192141f, -0.06139116f, -0.2131232f, -0.26462007f,
    -0.19166197f, -0.028562263f, 0.14797072f, 0.25491077f, 0.2419623f, 0.11521518f, -0.065719433f, -0.21574517f,
    -0.26430261f, -0.18855435f, -0.024126071f, 0.15164909f, 0.25610131f, 0.24010508f, 0.1111837f, -0.070029125f,
    -0.21830615f, -0.26391038f, -0.18539342f, -0.019683052f, 0.15528458f, 0.25721943f, 0.23817997f, 0.10712076f,
    -0.40650105f, -0.89949882f, -0.96944827f, -0.58345103f, 0.076952346f, 0.70116383f, 0.99560702f, 0.82180065f,
    0.26148862f, -0.42180562f, -0.90671808f, -0.96518683f, -0.56971318f, 0.093705513f, 0.71305305f, 0.99704057f,
    0.81210434f, 0.24522276f, -0.43699092f, -0.91368097f, -0.96065253f, -0.55581427f, 0.11043219f, 0.72474062f,
    0.99819225f, 0.80217844f, 0.22888757f, -0.45205268f, -0.92038548f, -0.95584661f, -0.54175818f, 0.12712763f,
    0.73622334f, 0.99906164f, 0.79202569f, 0.21248768f, -0.46698663f, -0.92682981f, -0.9507705f, -0.52754891f,
    0.14378715f, 0.74749786f, 0.99964863f, 0.78164905f, 0.19602771f, -0.48178855f, -0.93301213f, -0.94542551f,
};
static const std::vector<float> REF_C3 = {
    0.33882761f, -0.11604176f, 0.61762381f, -0.090004414f, 0.012424931f, -0.0088178962f, -0.59893286f, 0.15736413f,
    -0.34675312f, 0.20798188f, 0.37107408f, -0.050587058f, 0.52326345f, -0.34448913f, -0.046410918f, -0.18976802f,
    -0.48215914f, 0.30923787f, -0.22271942f, 0.4395169f, 0.27268344f, -0.083415821f, 0.32290596f, -0.5566684f,
    -0.40139276f, -0.12349585f, -0.063261122f, 0.047994137f, 0.37727678f, 0.11026905f, 0.24293843f, -0.065951236f,
    -0.25450653f, -0.1436547f, -0.35151917f, 0.064546756f, 0.078704029f, 0.21121666f, 0.35919636f, -0.0068431795f,
    0.085769631f, -0.26946259f, -0.2800054f, -0.11151791f, -0.18676558f, 0.26792029f, 0.16223551f, 0.25592574f,
    -0.088078454f, -0.20553158f, -0.097740278f, -0.045926359f, 0.067370474f, 0.18502265f, 0.11621661f, 0.12103137f,
    -0.043615028f, -0.13006209f, -0.13812578f, -0.16735741f, 0.0072367359f, 0.057809539f, 0.15539569f, 0.17789811f,
    0.045832958f, 0.011369402f, -0.15444601f, -0.15856203f, -0.10926969f, -0.062671259f, 0.12394229f, 0.12368545f,
    0.083108447f, 0.18754995f, -0.13569567f, -0.061839774f, -0.17015748f, -0.18263248f, 0.07591147f, -0.022973455f,
    0.23546505f, 0.13227631f, 0.034935601f, 0.059582107f, -0.24058466f, -0.075581372f, -0.15994066f, -0.050292619f,
    0.17163058f, 0.047603905f, 0.25084955f, 0.023542255f, -0.04797928f, -0.060088456f, -0.27168351f, -0.016004935f,
    0.54613507f, -0.13334534f, 0.46059185f, -0.2232855f, -0.25926754f, -0.0092138052f, -0.5688743f, 0.32010493f,
    -0.079130441f, 0.2577146f, 0.45616636f, -0.23038872f, 0.3165189f, -0.47417605f, -0.20261344f, -0.033845276f,
    -0.36107242f, 0.52552533f, -0.048314065f, 0.36145914f, 0.22666755f, -0.35666263f, 0.16734985f, -0.59806812f,
    -0.32034236f, 0.0010520145f, 0.22771445f, 0.093522519f, 0.42890742f, -0.032317311f, -0.0088718459f, -0.16215153f,
    -0.40971205f, -0.0018636137f, -0.18721704f, 0.23446088f, 0.28234842f, 0.11392075f, 0.29345208f, -0.24503742f,
    -0.11137898f, -0.26559579f, -0.28953549f, 0.15409382f, -0.027733982f, 0.38587487f, 0.20859966f, 0.027345911f,
    -0.30937457f, -1.0932713f, -0.74637198f, -0.75830489f, 0.14281645f, 0.76717943f, 0.82065427f, 1.0448887f,
    0.067795366f, -0.32482198f, -0.8732872f, -1.1174139f, -0.35159373f, -0.11450278f, 0.83899105f, 0.99714035f,
    0.68600142f, 0.45350397f, -0.65506595f, -0.76160026f, -0.99388605f, -0.65297771f, 0.30422521f, 0.50166744f,
    0.92641234f, 0.86561763f, 0.19583632f, -0.46087569f, -0.87275445f, -1.0257323f, -0.47390532f, 0.084888697f,
    0.73816901f, 1.0380855f, 0.7255944f, 0.28323936f, -0.51747024f, -0.914159f, -0.92122507f, -0.58904266f,
    0.21585813f, 0.68989664f, 1.0227618f, 0.8010565f, 0.14084436f, -0.4100073f, -0.99644494f, -0.91238606f,
};
static const std::vector<double> REF_LEX = { 0.5, 3, 4, 0.5, 3, 3, 0, 0, 1, 1 };
static const std::vector<int> REF_EXACT = { 0, 1, 2, 3, 6, 14, 17, 25, 34, 35, 36, 37, 38, 39 };
static const std::vector<std::vector<int>> REF_CHUNKS = { { 4, 5, 7 }, { 8, 9, 10, 11 }, { 12, 13, 15 }, { 16, 18, 19 }, { 20, 21, 22, 23 }, { 24, 26, 27 }, { 28, 29, 30, 31 }, { 32, 33 } };

static int failures = 0;
#define CHECK(c) do { if (!(c)) { failures++; fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); } } while (0)

enum { N_HEAD = 2, HEAD_DIM = 24, N_EMBD = N_HEAD*HEAD_DIM, RANK = 22, CHUNK = 5 };

static std::vector<float> wave(size_t n, double a, double b, float scale = 1.0f) {
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = scale*(float) std::sin(a*(double) i + b);
    }
    return out;
}

static float max_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) {
        return INFINITY;
    }
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

static bool make_plan(const std::vector<llama_pos> & pos, const llama_kv_photon_params & p, llama_kv_photon_plan & plan,
        std::vector<double> score = {}, const std::vector<bool> & pinned = {}) {
    std::string err;
    score.resize(pos.size(), 0.0);
    const bool ok = llama_kv_photon_make_plan(pos, score, pinned, p, plan, err);
    CHECK(ok == err.empty());
    return ok;
}

static std::vector<llama_pos> iota(int n) {
    std::vector<llama_pos> out(n);
    for (int i = 0; i < n; ++i) {
        out[i] = i;
    }
    return out;
}

static void test_plan() {
    llama_kv_photon_params p;
    llama_kv_photon_plan plan;

    CHECK(llama_kv_photon_lexical({ "the", " foo_bar", " x1", "the", " camelCase", " ABC", "  ", "!", " AB", "été" }) == REF_LEX);

    // landmark selection + windows, identical to split_context() + chunk_members()
    p.sink = 4; p.local = 6; p.chunk_size = 4; p.landmark_frac = 0.12f;
    std::vector<double> score;
    for (int i = 0; i < 40; ++i) {
        score.push_back((i*7) % 11);
    }
    CHECK(make_plan(iota(40), p, plan, score));
    CHECK(plan.exact == REF_EXACT);
    CHECK(plan.chunks == REF_CHUNKS);

    // protected spans: every protected row exact, no pooled cell with a protected row between its members
    p.landmark_frac = 0.0f;
    p.protected_spans = { { 9, 10 }, { 13, 19 } };
    CHECK(make_plan(iota(40), p, plan));
    CHECK(plan.n_protected == 7);
    std::vector<int> seen(40, 0);
    for (int r : plan.exact) { seen[r]++; }
    for (const auto & c : plan.chunks) {
        for (int r : c) {
            seen[r]++;
            CHECK(r != 9 && !(r >= 13 && r < 19));
        }
        for (int r : { 9, 13, 18 }) {
            CHECK(c.back() < r || c.front() > r);
        }
    }
    for (int n : seen) { CHECK(n == 1); }
    const std::vector<std::vector<int>> split = { { 4, 5, 6, 7 }, { 8 }, { 10, 11 }, { 12 }, { 19 } };
    CHECK(std::vector<std::vector<int>>(plan.chunks.begin(), plan.chunks.begin() + 5) == split);

    // fail closed
    using spans = std::vector<std::pair<llama_pos, llama_pos>>;
    for (const spans & bad : { spans {{ -1, 5 }}, spans {{ 5, 5 }}, spans {{ 7, 3 }}, spans {{ 30, 41 }}, spans {{ 5, 6 }, { 100, 101 }} }) {
        p.protected_spans = bad;
        CHECK(!make_plan(iota(40), p, plan));
    }
    std::vector<llama_pos> gap = iota(40);
    gap.erase(gap.begin() + 20);
    p.protected_spans = { { 18, 22 } }; // position 20 is already gone
    CHECK(!make_plan(gap, p, plan));

    p.protected_spans = {};
    CHECK(!make_plan(iota(10), p, plan)); // no middle
    p.chunk_size = 0;
    CHECK(!make_plan(iota(40), p, plan));
    p.chunk_size = 4;
    p.landmark_frac = NAN;
    CHECK(!make_plan(iota(40), p, plan));

    // already pooled cells stay exact
    p.landmark_frac = 0.0f;
    std::vector<bool> pinned(40, false);
    pinned[6] = true;
    CHECK(make_plan(iota(40), p, plan, {}, pinned));
    CHECK(std::count(plan.exact.begin(), plan.exact.end(), 6) == 1);
}

static std::string st_header(const std::string & json) {
    std::string out;
    for (int i = 0; i < 8; ++i) {
        out += (char) ((uint64_t) json.size() >> (8*i) & 0xFF);
    }
    return out + json;
}

static std::string st_path() { return "test-photon-kv-compress.tmp.safetensors"; }

static bool st_load(const std::string & bytes, llama_kv_photon_tensors & t) {
    std::ofstream(st_path(), std::ios::binary).write(bytes.data(), (std::streamsize) bytes.size());
    std::string err;
    const bool ok = llama_kv_photon_load_safetensors(st_path(), t, err);
    std::remove(st_path().c_str());
    CHECK(ok == err.empty());
    return ok;
}

static std::string compressor(const std::vector<float> & down, const std::vector<float> & slot, const std::vector<float> & up) {
    const size_t a = down.size()*4, b = a + slot.size()*4, c = b + up.size()*4;
    const auto entry = [](const char * name, int r, int d, size_t o0, size_t o1) {
        return "\"3_k_" + std::string(name) + "\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(r) + "," + std::to_string(d) +
               "],\"data_offsets\":[" + std::to_string(o0) + "," + std::to_string(o1) + "]}";
    };
    std::string out = st_header("{\"__metadata__\":{\"format\":\"pt\"}, " + entry("down", RANK, HEAD_DIM, 0, a) + "," +
            entry("slot", CHUNK, RANK, a, b) + "," + entry("up", HEAD_DIM, RANK, b, c) + "}  ");
    for (const auto * v : { &down, &slot, &up }) {
        out.append((const char *) v->data(), v->size()*4);
    }
    return out;
}

static void test_pooling() {
    // rows with holes (positions 13, 22, 25, 26 are missing), plus one local row
    const std::vector<llama_pos> pos = { 10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 23, 24, 27, 28 };
    const std::vector<float> rows = wave(14*N_EMBD, 0.7, 0.3);

    llama_kv_photon_params p;
    p.sink = 0; p.local = 1; p.chunk_size = CHUNK; p.landmark_frac = 0.0f;
    llama_kv_photon_plan plan;
    CHECK(make_plan(pos, p, plan));
    CHECK(plan.chunks.size() == REF_LAST.size());
    if (failures) {
        return;
    }

    const auto pool = [&](const llama_kv_photon_residual * res) {
        std::vector<float> out(plan.chunks.size()*N_EMBD);
        for (size_t c = 0; c < plan.chunks.size(); ++c) {
            std::vector<int> slots;
            for (int r : plan.chunks[c]) {
                slots.push_back(pos[r] - plan.starts[c]);
            }
            llama_kv_photon_mean(rows.data(), N_EMBD, plan.chunks[c], out.data() + c*N_EMBD);
            if (res) {
                res->add(rows.data(), N_EMBD, plan.chunks[c], slots, out.data() + c*N_EMBD);
            }
        }
        return out;
    };

    const std::vector<float> mean = pool(nullptr);
    CHECK(max_diff(mean, REF_MEAN) < 1e-5f);

    for (size_t c = 0; c < plan.chunks.size(); ++c) {
        const int n = (int) plan.chunks[c].size();
        CHECK(pos[plan.chunks[c].back()] == REF_LAST[c]);
        p.c2_const_bias = -0.75f;
        p.rung = LLAMA_KV_PHOTON_C0; CHECK(llama_kv_photon_beta(n, p) == 0.0f);
        p.rung = LLAMA_KV_PHOTON_C1; CHECK(std::fabs(llama_kv_photon_beta(n, p) - REF_BETA[c]) < 1e-6f);
        p.rung = LLAMA_KV_PHOTON_C3; CHECK(std::fabs(llama_kv_photon_beta(n, p) - REF_BETA[c]) < 1e-6f);
        p.rung = LLAMA_KV_PHOTON_C2; CHECK(std::fabs(llama_kv_photon_beta(n, p) - (REF_BETA[c] + (n > 1 ? -0.75f : 0.0f))) < 1e-6f);
    }

    // C3 through the safetensors reader
    const auto down = wave(RANK*HEAD_DIM, 0.31, 0.1);
    const auto slot = wave(CHUNK*RANK,    0.53, 0.2);
    const auto up   = wave(HEAD_DIM*RANK, 0.17, 0.4, 0.05f);
    std::string err;
    llama_kv_photon_tensors t;
    llama_kv_photon_residual res;

    CHECK(st_load(compressor(down, slot, up), t));
    CHECK(res.init(t, 3, 'k', HEAD_DIM, CHUNK, err));
    if (failures) {
        return;
    }
    const float d3 = max_diff(pool(&res), REF_C3);
    printf("max|C0-ref|=%.3g max|C3-ref|=%.3g\n", max_diff(mean, REF_MEAN), d3);
    CHECK(d3 < 1e-5f);

    // wrong geometry / missing layer or side: fail closed
    CHECK(!res.init(t, 3, 'v', HEAD_DIM,     CHUNK,     err));
    CHECK(!res.init(t, 7, 'k', HEAD_DIM,     CHUNK,     err));
    CHECK(!res.init(t, 3, 'k', HEAD_DIM,     CHUNK + 1, err));
    CHECK(!res.init(t, 3, 'k', HEAD_DIM + 1, CHUNK,     err));

    // a zero-init up projection is exactly C1
    CHECK(st_load(compressor(down, slot, std::vector<float>(up.size(), 0.0f)), t));
    CHECK(res.init(t, 3, 'k', HEAD_DIM, CHUNK, err));
    CHECK(pool(&res) == mean);
}

static void test_safetensors() {
    llama_kv_photon_tensors t;

    // f16 1.0, -2.0 / bf16 1.0, -2.0
    CHECK(st_load(st_header(R"({"a":{"dtype":"F16","shape":[2],"data_offsets":[0,4]},"b":{"dtype":"BF16","shape":[1,2],"data_offsets":[4,8]}})")
                + std::string("\x00\x3c\x00\xc0\x80\x3f\x00\xc0", 8), t));
    const std::vector<float> ref = { 1.0f, -2.0f };
    CHECK(t["a"].data == ref && t["b"].data == ref);
    CHECK(t["b"].shape == (std::vector<int64_t> { 1, 2 }));

    const std::string four(4, '\0');
    CHECK(!st_load("", t));
    CHECK(!st_load(std::string(8, '\xff'), t));                                                                           // header length
    CHECK(!st_load(st_header("{\"a\":"), t));                                                                             // truncated
    CHECK(!st_load(st_header(R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})") + four, t));                    // past the end
    CHECK(!st_load(st_header(R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}})") + four, t));                    // size mismatch
    CHECK(!st_load(st_header(R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}})") + four, t));                    // reversed
    CHECK(!st_load(st_header(R"({"a":{"dtype":"I32","shape":[1],"data_offsets":[0,4]}})") + four, t));                    // dtype
    CHECK(!st_load(st_header(R"({"a":{"dtype":"F32","shape":[4294967296,4294967297],"data_offsets":[0,4]}})") + four, t)); // overflow
    CHECK(!st_load(st_header(R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}x)") + four, t));                   // trailing junk

    std::string err;
    CHECK(!llama_kv_photon_load_safetensors("does-not-exist.safetensors", t, err) && !err.empty());
}

int main() {
    test_plan();
    test_pooling();
    test_safetensors();

    printf("test-photon-kv-compress: %s\n", failures ? "FAILED" : "OK");
    return failures ? 1 : 0;
}
