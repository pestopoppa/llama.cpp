#include "arg.h"
#include "ggml-cpp.h"
#include "speculative-bifocal.h"
#include "testing.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <numeric>
#include <random>
#include <stdexcept>

static constexpr double base = 1000000.0;
static constexpr int dim = 128;
static constexpr int kv_heads = 8;
static constexpr int layers = 5;

static common_params_bifocal enabled() {
    common_params_bifocal p;
    p.n_far = 496;
    return p;
}

static void test_args(testing & t) {
    common_params params;
    auto & p = params.speculative.draft.bifocal;
    t.assert_equal(0, p.n_far);
    t.assert_equal(2048, p.n_near);
    t.assert_equal(4, p.refresh_stride);
    t.assert_equal(4, p.n_queries);
    std::vector<std::string> args = {"test", "-m", "unused.gguf", "--draft-bifocal-far", "496", "--draft-bifocal-near", "32",
                                     "--draft-bifocal-refresh-stride", "7", "--draft-bifocal-gguf", "anchor.gguf",
                                     "--spec-draft-full-block", "--spec-draft-adaptive", "tundra"};
    std::vector<char *> argv;
    for (auto & a : args) {
        argv.push_back(a.data());
    }
    t.assert_true(common_params_parse(int(argv.size()), argv.data(), params, LLAMA_EXAMPLE_SPECULATIVE));
    t.assert_true(p.gguf_path == "anchor.gguf");
    t.assert_true(params.speculative.spec_draft_full_block && params.speculative.spec_draft_adaptive == "tundra");
    t.assert_equal(496, p.n_far);
    t.assert_equal(32, p.n_near);
    t.assert_equal(7, p.refresh_stride);
    common_bifocal ring(p, 2, 1, base);
    const float row[2] = {};
    for (int i = 0; i < p.n_near; ++i) {
        ring.append(row, row);
    }
    t.assert_true(!ring.select(0, nullptr));
    ring.append(row, row);
    ggml_context_ptr ctx(ggml_init({4096, nullptr, false}));
    auto * mass = ggml_set_zero(ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 33));
    t.assert_true(ring.select(0, mass));
    t.assert_equal(size_t(1), ring.slots().size());
    t.assert_true(!ring.select(6, nullptr));
    t.assert_true(ring.select(7, mass));
}

static void test_selector(testing & t) {
    const auto p = enabled();
    const int n = 3072;
    ggml_context_ptr ctx(ggml_init({1 << 20, nullptr, false}));
    auto * mass = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n + 4, 5);
    float * m = ggml_get_data_f32(ggml_set_zero(mass));
    const int stride = n + 4;
    m[0] = 10000; // outside the four-query window
    std::vector<int> expected(n - p.n_near);
    std::iota(expected.begin(), expected.end(), 0);
    for (int i = 0; i < n; ++i) {
        for (int j = 1; j <= 4; ++j) {
            m[j*stride + i] = i >= n - p.n_near ? 10000 : (i*(37 + j) + j) % 1021;
        }
    }
    auto score = [&](int i) {
        return m[stride+i] + m[2*stride+i] + m[3*stride+i] + m[4*stride+i];
    };
    std::stable_sort(expected.begin(), expected.end(), [&](int a, int b) { return score(a) > score(b); });
    expected.resize(496);
    common_bifocal ring(p, 2, 1, base);
    const float row[2] = {};
    for (int i = 0; i < n; ++i) {
        ring.append(row, row);
    }
    t.assert_true(ring.select(0, mass));
    t.assert_true("exact top 496", expected == ring.slots());
    t.assert_true("exclude near", std::all_of(ring.slots().begin(), ring.slots().end(),
                  [&](int pos) { return pos >= 0 && pos < n - p.n_near; }));

    ggml_set_zero(mass);
    m[4*stride + 999] = 1;
    for (int step = 1; step <= 3; ++step) {
        ring.append(row, row);
        t.assert_true(!ring.select(step, nullptr));
        t.assert_true(expected == ring.slots());
    }
    ring.append(row, row);
    t.assert_true(ring.select(4, mass));
    t.assert_equal(999, ring.slots().at(0));
    t.assert_equal(0, ring.slots().at(1));

    const int end = p.n_near + 11;
    const int replay = ring.rollback(end);
    t.assert_true(ring.slots().empty());
    t.assert_equal(11, replay);
    try {
        ring.select(5, mass);
        t.assert_true("incomplete replay must not expose stale rows", false);
    } catch (const std::invalid_argument &) {
        t.assert_true(ring.slots().empty());
    }
    for (int i = replay; i < end; ++i) {
        ring.append(row, row);
    }
    t.assert_true(ring.select(5, mass));
    t.assert_equal(size_t(11), ring.slots().size());
    t.assert_equal(10, ring.slots().back());
    ring.reset();
    t.assert_true(ring.slots().empty());
    t.assert_true(!ring.select(6, nullptr));
    for (int i = 0; i < end; ++i) {
        ring.append(row, row);
    }
    m[3*stride + 7] = 2;
    m[4*stride + 3] = 1;
    t.assert_true(ring.select(6, mass));
    t.assert_equal(7, ring.slots().at(0));
    auto single = p;
    single.n_queries = 1;
    common_bifocal recent(single, 2, 1, base);
    for (int i = 0; i < end; ++i) {
        recent.append(row, row);
    }
    t.assert_true(recent.select(0, mass));
    t.assert_equal(3, recent.slots().at(0));
}

static void rope(const float * src, float * dst, int pos) {
    for (int i = 0; i < dim/2; ++i) {
        const double a = pos/std::pow(base, 2.0*i/dim);
        const double x = src[i], y = src[i + dim/2];
        dst[i]         = x*std::cos(a) - y*std::sin(a);
        dst[i + dim/2] = x*std::sin(a) + y*std::cos(a);
    }
}

// Explicit [near ; far] K,V from unrotated inputs. Rebuild RoPE from scratch
// with the query at zero and the compacted keys at negative relative positions.
static void test_parity(testing & t, int nq, int nk) {
    const auto p = enabled();
    const int n = 3017, width = nk*dim;
    ggml_context_ptr ctx(ggml_init({size_t(2*n*width + 2*nq*dim + n)*sizeof(float) + 16384, nullptr, false}));
    auto * k = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, dim, nk, n);
    auto * v = ggml_dup_tensor(ctx.get(), k);
    auto * q = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, dim, nq);
    auto * out = ggml_dup_tensor(ctx.get(), q);
    auto * mass = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n);
    std::mt19937 rng(5102);
    std::uniform_real_distribution<float> dist(-2, 2);
    std::vector<float> raw(n*width);
    for (float & x : raw) {
        x = dist(rng);
    }
    common_bifocal ring(p, dim, nk, base);
    for (int i = 0; i < n; ++i) {
        ggml_get_data_f32(mass)[i] = std::abs(dist(rng));
        for (int j = 0; j < width; j += dim) {
            const int off = i*width + j;
            rope(raw.data() + off, ggml_get_data_f32(k) + off, i);
        }
        for (int j = 0; j < width; ++j) {
            ggml_get_data_f32(v)[i*width + j] = dist(rng);
        }
        ring.append(ggml_get_data_f32(k) + i*width, ggml_get_data_f32(v) + i*width);
    }
    for (int i = 0; i < nq*dim; ++i) {
        ggml_get_data_f32(q)[i] = dist(rng);
    }
    t.assert_true(ring.select(0, mass));
    auto far = ring.slots();
    std::sort(far.begin(), far.end());
    const int count = p.n_near + p.n_far;
    std::vector<float> cat_k(count*width), cat_v(count*width);
    for (int i = 0; i < count; ++i) {
        const bool near = i < p.n_near;
        const int pos = near ? n - p.n_near + i : far.at(i - p.n_near);
        const int rel = near ? i - p.n_near : i - p.n_near - count;
        for (int j = 0; j < width; j += dim) {
            rope(raw.data() + pos*width + j, cat_k.data() + i*width + j, rel);
        }
        std::copy_n(ggml_get_data_f32(v) + pos*width, width, cat_v.data() + i*width);
    }
    // Only far rows may be read from target storage.
    std::fill_n(ggml_get_data_f32(k) + (n - p.n_near)*width, p.n_near*width, 0.0f);
    std::fill_n(ggml_get_data_f32(v) + (n - p.n_near)*width, p.n_near*width, 0.0f);
    const auto masses = ring.attend(q, k, v, out);
    double max_abs = 0;
    for (int h = 0; h < nq; ++h) {
        const int off = (h*nk/nq)*dim;
        const float * query = ggml_get_data_f32(q) + h*dim;
        std::vector<double> scores(count);
        for (int i = 0; i < count; ++i) {
            scores[i] = std::inner_product(query, query + dim, cat_k.data() + i*width + off, 0.0)/std::sqrt(dim);
        }
        const double mx = *std::max_element(scores.begin(), scores.end());
        for (double & s : scores) {
            s = std::exp(s - mx);
        }
        const double den = std::accumulate(scores.begin(), scores.end(), 0.0);
        const double mass_ref = std::accumulate(scores.begin() + p.n_near, scores.end(), 0.0)/den;
        t.assert_true(std::abs(mass_ref - masses[h]) <= 1e-5);
        std::vector<double> ref(dim);
        for (int i = 0; i < count; ++i) {
            for (int j = 0; j < dim; ++j) {
                ref[j] += (scores[i]/den)*cat_v[i*width + off + j];
            }
        }
        for (int j = 0; j < dim; ++j) {
            const double err = std::abs(ggml_get_data_f32(out)[h*dim + j] - ref[j]);
            if (!std::isfinite(err)) {
                throw std::runtime_error("non-finite attention");
            }
            max_abs = std::max(max_abs, err);
        }
    }
    std::printf("GQA %d/%d x %d max_abs=%.9g\n", nq, nk, dim, max_abs);
    t.assert_true(max_abs <= 1e-5);
}

static void test_needle(testing & t, int lag) {
    const int needle = 777, n = needle + lag;
    ggml_context_ptr ctx(ggml_init({size_t(2*n*dim + 4*n + 2*dim)*sizeof(float) + 16384, nullptr, false}));
    auto * k = ggml_set_zero(ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, dim, 1, n));
    auto * v = ggml_set_zero(ggml_dup_tensor(ctx.get(), k));
    auto * q = ggml_set_zero(ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, dim, 1));
    auto * out = ggml_dup_tensor(ctx.get(), q);
    auto * mass = ggml_set_zero(ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, 4));
    ggml_get_data_f32(q)[dim/2 - 1] = 13;
    rope(ggml_get_data_f32(q), ggml_get_data_f32(k) + needle*dim, needle);
    ggml_get_data_f32(v)[needle*dim] = 1; // output[0] measures just the needle

    // Four causal QSA queries. All distractor keys are zero, hence exp(logit) = 1.
    for (int j = 0; j < 4; ++j) {
        const int pos = n - 4 + j;
        float query[dim];
        rope(ggml_get_data_f32(q), query, pos);
        const double dot = std::inner_product(query, query + dim, ggml_get_data_f32(k) + needle*dim, 0.0);
        const double w = std::exp(dot/std::sqrt(dim));
        float * row = ggml_get_data_f32(mass) + j*n;
        std::fill_n(row, pos + 1, 1.0/(pos + w));
        row[needle] = w/(pos + w);
    }

    common_bifocal local({}, dim, 1, base), ring(enabled(), dim, 1, base);
    for (int i = 0; i < n; ++i) {
        const float * key = ggml_get_data_f32(k) + i*dim;
        const float * val = ggml_get_data_f32(v) + i*dim;
        local.append(key, val);
        ring.append(key, val);
    }
    t.assert_true(!local.select(0, nullptr));
    t.assert_equal(0.0f, local.attend(q, nullptr, nullptr, out).at(0));
    const float miss = ggml_get_data_f32(out)[0];
    t.assert_equal(0.0f, miss);
    t.assert_true(ring.select(0, mass));
    t.assert_equal(size_t(496), ring.slots().size());
    t.assert_equal(needle, ring.slots().at(0));
    const float far = ring.attend(q, k, v, out).at(0);
    const float hit = ggml_get_data_f32(out)[0];
    t.assert_true(hit > 0.95f && hit <= far && far <= 1);
    std::printf("lag=%d near=%.6f%% needle=%.6f%% far=%.6f%%\n", lag, 100.0*miss, 100.0*hit, 100.0*far);

    std::fill(ring.anchor.begin(), ring.anchor.end(), 0.0f);
    ring.attend(q, k, v, out);
    t.assert_true("zero projection gives uniform attention", std::abs(ggml_get_data_f32(out)[0] - 1.0/2544) < 1e-7);
}

struct profile {
    size_t bytes;
    double ms;
};

static profile init_kv(ggml_type type, int tokens) {
    using clock = std::chrono::steady_clock;
    const auto start = clock::now();
    ggml_context_ptr ctx(ggml_init({2*layers*ggml_tensor_overhead(), nullptr, true}));
    for (int i = 0; i < 2*layers; ++i) {
        ggml_new_tensor_3d(ctx.get(), type, dim, kv_heads, tokens);
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
    if (!buf) {
        throw std::bad_alloc();
    }
    ggml_backend_buffer_clear(buf.get(), 0);
    const auto elapsed = std::chrono::duration<double, std::milli>(clock::now() - start);
    return {ggml_backend_buffer_get_size(buf.get()), elapsed.count()};
}

static void test_budget(testing & t, ggml_type type) {
    const auto p = enabled();
    // Five layers of K+V. A Q8_0 block stores 32 int8s and one FP16 scale.
    const size_t bytes_per_token = type == GGML_TYPE_F16 ? 20480 : 10880;
    const double mib = 1024*1024;
    for (int n : {32768, 65536, 131072}) {
        const auto full = init_kv(type, n);
        const auto fixed = init_kv(type, p.n_near + p.n_far);
        t.assert_equal(n*bytes_per_token, full.bytes);
        t.assert_equal(2544*bytes_per_token, fixed.bytes);
        t.assert_equal((n - 2544)*bytes_per_token, full.bytes - fixed.bytes);
        t.assert_true(full.ms > 0 && fixed.ms > 0);
        std::printf("%s %dK full=%.9f MiB %.3f ms fixed=%.9f MiB %.3f ms saved=%.9f MiB\n",
                    ggml_type_name(type), n/1024, full.bytes/mib, full.ms, fixed.bytes/mib, fixed.ms,
                    (full.bytes - fixed.bytes)/mib);
    }
}

static void test_residual(testing & t) {
    ggml_context_ptr ctx(ggml_init({ 16384, nullptr, false }));
    gguf_context_ptr file(gguf_init_empty());
    gguf_set_val_str(file.get(), "general.architecture", "dflash2-bifocal-anchor");
    gguf_set_val_u32(file.get(), "bifocal.near_window", 4);
    gguf_set_val_u32(file.get(), "bifocal.far_slots", 2);
    gguf_set_val_u32(file.get(), "bifocal.refresh_stride", 3);
    gguf_set_val_u32(file.get(), "bifocal.n_kv_heads", 2);
    gguf_set_val_u32(file.get(), "bifocal.group", 2);
    gguf_set_val_u32(file.get(), "bifocal.head_dim", 2);
    gguf_set_val_u32(file.get(), "bifocal.target_layer", 0);
    gguf_set_val_f32(file.get(), "bifocal.attention_scale", 0.5f);
    auto * a = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_BF16, 2, 2, 2);
    auto * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_BF16, 8, 3);
    ggml_set_name(a, "bifocal.anchor.k_adapter");
    ggml_set_name(w, "bifocal.anchor.res_out");
    for (auto * tensor : { a, w }) {
        for (int i = 0; i < ggml_nelements(tensor); ++i) {
            static_cast<ggml_bf16_t *>(tensor->data)[i] = ggml_fp32_to_bf16((i % 9 - 3) * 0.25f);
        }
        gguf_add_tensor(file.get(), tensor);
    }
    const auto path = (std::filesystem::temp_directory_path() /
            ("bifocal-" + std::to_string(std::random_device{}()) + ".gguf")).string();
    t.assert_true(gguf_write_to_file(file.get(), path.c_str(), false));
    const auto r = common_bifocal_anchor_residual::load_gguf(path);
    std::remove(path.c_str());
    t.assert_true(r.near_window == 4 && r.far_slots == 2 && r.refresh_stride == 3 && r.target_layer == 0);
    t.assert_true(r.n_kv_heads == 2 && r.group == 2 && r.head_dim == 2 && r.hidden == 3 && r.attention_scale == 0.5f);
    t.assert_true(r.k_adapter.size() == 8 && r.res_out.size() == 24);
    float out[6];
    std::fill_n(out, 6, 1.0f);
    r.apply_residual(nullptr, 2, nullptr, 0, nullptr, nullptr, 0, out);
    for (float v : out) {
        t.assert_true(v == 0.0f);
    }

    const float q[] = { 1, 2, 0, -1, 2, 1, 0, 3, -1, 3, 2, -2, 1, 0, 1, 1 };
    const float nk[] = { 1, 0, 1, -1, 0, 2, -2, 1 };
    const float fk[] = { 0, 1, -1, 2, 2, 0, 1, 1 };
    const float fv[] = { 3, -1, 0, 1, 2, 1, 0, -2 };
    r.apply_residual(q, 2, nk, 2, fk, fv, 2, out);
    for (int b = 0; b < 2; ++b) {
        double ref[3] = {};
        for (int h = 0; h < 4; ++h) {
            const int k = h / 2;
            double den = 0, num[2] = {};
            for (int i = 0; i < 2; ++i) {
                double sn = 0, sf = 0;
                for (int e = 0; e < 2; ++e) {
                    const double x = q[8*b + 2*h + e];
                    sn += x * nk[4*i + 2*k + e];
                    for (int d = 0; d < 2; ++d) {
                        sf += x * fk[4*i + 2*k + d] * ((4*k + 2*d + e - 3) * 0.25);
                    }
                }
                den += std::exp(0.5 * sn) + std::exp(0.5 * sf);
                for (int e = 0; e < 2; ++e) {
                    num[e] += std::exp(0.5 * sf) * fv[4*i + 2*k + e];
                }
            }
            for (int m = 0; m < 3; ++m) {
                for (int e = 0; e < 2; ++e) {
                    ref[m] += num[e] / den * (((8*m + 2*h + e) % 9 - 3) * 0.25);
                }
            }
        }
        for (int m = 0; m < 3; ++m) {
            t.assert_true(std::abs(ref[m] - out[3*b + m]) < 1e-4);
        }
    }
}

static void test_real_residual(testing & t) {
    const char * path = "/mnt/raid0/llm/artifacts/bifocal_anchor_residual_df2_v1/bifocal_drafter.gguf";
    if (std::filesystem::exists(path)) {
        const auto r = common_bifocal_anchor_residual::load_gguf(path);
        t.assert_true(r.near_window == 2048 && r.far_slots == 496 && r.refresh_stride == 4);
        t.assert_true(r.attention_scale == 0.0625f && r.n_kv_heads == 2 && r.group == 8);
        t.assert_true(r.head_dim == 256 && r.target_layer == 39 && r.hidden == 2048);
        t.assert_true(r.k_adapter.size() == 2*256*256 && r.res_out.size() == 2048*4096);
    }
}

int main(int argc, char ** argv) {
    testing t;
    if (argc > 1) {
        t.set_filter(argv[1]);
    }
    t.test("draft arguments", test_args);
    t.test("synthetic anchor residual", test_residual);
    t.test("real anchor residual", test_real_residual);
    t.test("top K, refresh and rollback", test_selector);
    t.test("GQA 32/8", [](testing & s) { test_parity(s, 32, kv_heads); });
    t.test("GQA 12/4", [](testing & s) { test_parity(s, 12, 4); });
    for (int lag : {4096, 8192, 32768}) {
        t.test("needle " + std::to_string(lag), [=](testing & s) { test_needle(s, lag); });
    }
    t.test("F16 KV", [](testing & s) { test_budget(s, GGML_TYPE_F16); });
    t.test("Q8_0 KV", [](testing & s) { test_budget(s, GGML_TYPE_Q8_0); });
    return t.summary();
}
