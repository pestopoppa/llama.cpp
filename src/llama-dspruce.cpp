#include "llama-dspruce.h"
#include "llama-ext.h"

#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>

static const char * dspruce_env(void) {
    const char * e = getenv("LLAMA_DSPRUCE_HEAD");
    return (e && *e) ? e : nullptr;
}

bool llama_dspruce_is_active(void) { return dspruce_env() != nullptr; }

const llama_dspruce_host * llama_dspruce_load_host(const char * path, int64_t n_embd, std::string & err) {
    static std::mutex mtx;
    static std::map<std::string, std::unique_ptr<llama_dspruce_host>> cache;
    std::lock_guard<std::mutex> lock(mtx);
    auto it = cache.find(path);
    if (it == cache.end()) {
        auto h = std::make_unique<llama_dspruce_host>();
        h->path = path;
        gguf_context * g = nullptr;
        ggml_context * tc = nullptr;
        gguf_init_params ip = { /*no_alloc*/ true, &tc };
        g = gguf_init_from_file(path, ip);
        if (!g) { err = std::string("cannot read GGUF ") + path; return nullptr; }
        struct guard { gguf_context * g; ggml_context * c; ~guard() { gguf_free(g); ggml_free(c); } } gd{g, tc};
        auto u32 = [&](const char * k, int64_t & out) {
            const int64_t i = gguf_find_key(g, k);
            if (i < 0) { err = std::string("missing key ") + k; return false; }
            out = (int64_t) gguf_get_val_u32(g, i);
            return true;
        };
        const int64_t ia = gguf_find_key(g, "general.architecture");
        if (ia < 0 || gguf_get_kv_type(g, ia) != GGUF_TYPE_STRING || strcmp(gguf_get_val_str(g, ia), "dspruce") != 0) {
            err = "general.architecture != dspruce"; return nullptr;
        }
        int64_t M, R, tb = 0;
        if (!u32("dspruce.shortlist", M) || !u32("dspruce.rank", R)) { return nullptr; }
        if (gguf_find_key(g, "dspruce.teacher_bins") >= 0) { u32("dspruce.teacher_bins", tb); }
        ggml_tensor * t_gate = ggml_get_tensor(tc, "gate"), * t_b = ggml_get_tensor(tc, "input.bias");
        ggml_tensor * t_in = ggml_get_tensor(tc, "input.weight"), * t_out = ggml_get_tensor(tc, "output.weight");
        if (!t_gate || !t_b || !t_in || !t_out) { err = "missing tensor (gate/input.bias/input.weight/output.weight)"; return nullptr; }
        if (t_gate->type != GGML_TYPE_F32 || t_b->type != GGML_TYPE_F32 || t_gate->ne[0] != R || t_b->ne[0] != R) {
            err = "gate/input.bias must be F32 [R]"; return nullptr;
        }
        auto ok_w = [](ggml_type t) { return t == GGML_TYPE_F32 || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_F16; };
        if (!ok_w(t_in->type) || !ok_w(t_out->type)) { err = "weights must be F32/F16/Q8_0"; return nullptr; }
        if (t_in->ne[1] != R || t_out->ne[0] != R || t_out->ne[1] != M || t_in->ne[0] % 2 != 0) {
            err = "tensor shape mismatch vs dspruce.rank/shortlist"; return nullptr;
        }
        h->M = M; h->R = R; h->H2 = t_in->ne[0]; h->teacher_bins = (uint32_t) tb;
        h->w_in_type = t_in->type; h->w_out_type = t_out->type;
        FILE * f = fopen(path, "rb");
        if (!f) { err = "fopen failed"; return nullptr; }
        auto rd = [&](ggml_tensor * t, void * dst) {
            const int64_t ti = gguf_find_tensor(g, t->name);
            const size_t off = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, ti);
            return fseek(f, (long) off, SEEK_SET) == 0 && fread(dst, 1, ggml_nbytes(t), f) == ggml_nbytes(t);
        };
        h->gate.resize(R); h->b_in.resize(R); h->w_in.resize(ggml_nbytes(t_in)); h->w_out.resize(ggml_nbytes(t_out));
        const bool rok = rd(t_gate, h->gate.data()) && rd(t_b, h->b_in.data()) && rd(t_in, h->w_in.data()) && rd(t_out, h->w_out.data());
        fclose(f);
        if (!rok) { err = "short read of tensor payload"; return nullptr; }
        for (int64_t i = 0; i < R; ++i) {
            if (!std::isfinite(h->gate[i]) || !std::isfinite(h->b_in[i])) { err = "non-finite gate/input.bias"; return nullptr; }
        }
        it = cache.emplace(path, std::move(h)).first;
    }
    if (n_embd > 0 && it->second->H2 != 2 * n_embd) {
        err = "input.weight ne[0]=" + std::to_string(it->second->H2) + " != 2*n_embd=" + std::to_string(2 * n_embd);
        return nullptr;
    }
    return it->second.get();
}

int32_t llama_dspruce_shortlist_size(void) {
    const char * p = dspruce_env();
    if (!p) { return 0; }
    std::string err;
    const auto * h = llama_dspruce_load_host(p, 0, err);
    if (!h) { GGML_ABORT("LLAMA_DSPRUCE_HEAD=%s: %s (fail-closed)", p, err.c_str()); }
    return (int32_t) h->M;
}

llama_dspruce_head * llama_dspruce_head_create(const llama_dspruce_host & h, ggml_backend_buffer_type_t buft) {
    auto * d = new llama_dspruce_head();
    d->M = h.M; d->R = h.R; d->H = h.H2 / 2;
    ggml_init_params ip = { 8 * ggml_tensor_overhead(), nullptr, true };
    d->ctx = ggml_init(ip);
    // weights are dequantized to F32 once at upload (4 MiB total): ggml's Q8_0 mul_mat would also quantize the
    // activations (~1e-2 rel. error); the F32 path matches the trainer's FP32 forward to ~1e-6
    d->w_in = ggml_new_tensor_2d(d->ctx, GGML_TYPE_F32, h.H2, h.R);
    d->w_out = ggml_new_tensor_2d(d->ctx, GGML_TYPE_F32, h.R, h.M);
    d->b_in = ggml_new_tensor_1d(d->ctx, GGML_TYPE_F32, h.R);
    d->gate_sig = ggml_new_tensor_1d(d->ctx, GGML_TYPE_F32, h.R);
    d->one_minus_gate = ggml_new_tensor_1d(d->ctx, GGML_TYPE_F32, h.R);
    ggml_set_name(d->w_in, "dspruce.input.weight"); ggml_set_name(d->w_out, "dspruce.output.weight");
    ggml_set_name(d->b_in, "dspruce.input.bias"); ggml_set_name(d->gate_sig, "dspruce.gate_sig");
    ggml_set_name(d->one_minus_gate, "dspruce.one_minus_gate");
    d->buf = ggml_backend_alloc_ctx_tensors_from_buft(d->ctx, buft);
    GGML_ASSERT(d->buf != nullptr);
    ggml_backend_buffer_set_usage(d->buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<float> gs(h.R), om(h.R);
    for (int64_t i = 0; i < h.R; ++i) {
        gs[i] = 1.0f / (1.0f + std::exp(-h.gate[i]));
        om[i] = 1.0f - gs[i];
    }
    auto deq = [](ggml_type t, const std::vector<uint8_t> & raw, size_t n) {
        std::vector<float> f(n);
        if (t == GGML_TYPE_F32) { memcpy(f.data(), raw.data(), n * sizeof(float)); }
        else { ggml_get_type_traits(t)->to_float(raw.data(), f.data(), (int64_t) n); }
        return f;
    };
    const auto fin = deq(h.w_in_type, h.w_in, (size_t) (h.H2 * h.R)), fout = deq(h.w_out_type, h.w_out, (size_t) (h.R * h.M));
    ggml_backend_tensor_set(d->w_in, fin.data(), 0, fin.size() * sizeof(float));
    ggml_backend_tensor_set(d->w_out, fout.data(), 0, fout.size() * sizeof(float));
    ggml_backend_tensor_set(d->b_in, h.b_in.data(), 0, h.R * sizeof(float));
    ggml_backend_tensor_set(d->gate_sig, gs.data(), 0, h.R * sizeof(float));
    ggml_backend_tensor_set(d->one_minus_gate, om.data(), 0, h.R * sizeof(float));
    return d;
}

void llama_dspruce_head_free(llama_dspruce_head * h) {
    if (!h) { return; }
    ggml_backend_buffer_free(h->buf);
    ggml_free(h->ctx);
    delete h;
}

const llama_dspruce_head * llama_dspruce_head_get(ggml_backend_buffer_type_t buft, int64_t n_embd) {
    const char * p = dspruce_env();
    if (!p) { return nullptr; }
    static std::mutex mtx;
    static std::map<std::pair<std::string, ggml_backend_buffer_type_t>, llama_dspruce_head *> cache;
    std::lock_guard<std::mutex> lock(mtx);
    std::string err;
    const auto * h = llama_dspruce_load_host(p, n_embd, err);
    if (!h) { GGML_ABORT("LLAMA_DSPRUCE_HEAD=%s: %s (fail-closed)", p, err.c_str()); }
    auto key = std::make_pair(std::string(p), buft);
    auto it = cache.find(key);
    if (it != cache.end()) { return it->second; }
    auto * d = llama_dspruce_head_create(*h, buft);
    fprintf(stderr, "[dspruce] ACTIVE: head=%s M=%lld R=%lld H=%lld (%s/%s, buft %s)\n", p, (long long) d->M,
            (long long) d->R, (long long) d->H, ggml_type_name(h->w_in_type), ggml_type_name(h->w_out_type),
            ggml_backend_buft_name(buft));
    cache[key] = d;
    return d;
}

std::vector<ggml_tensor *> llama_dspruce_build_deltas(ggml_context * ctx, const llama_dspruce_head & h,
        const std::vector<ggml_tensor *> & feat, const std::vector<ggml_tensor *> & pred_emb) {
    GGML_ASSERT(feat.size() == pred_emb.size());
    std::vector<ggml_tensor *> out;
    ggml_tensor * s = nullptr;
    for (size_t j = 0; j < feat.size(); ++j) {
        ggml_tensor * x = ggml_concat(ctx, feat[j], pred_emb[j], 0);               // [2H, nb]
        ggml_tensor * z = ggml_tanh(ctx, ggml_add(ctx, ggml_mul_mat(ctx, h.w_in, x), h.b_in)); // [R, nb]
        ggml_tensor * u = ggml_mul(ctx, z, h.one_minus_gate);
        s = s ? ggml_add(ctx, ggml_mul(ctx, s, h.gate_sig), u) : u;
        out.push_back(ggml_mul_mat(ctx, h.w_out, s));                              // [M, nb]
    }
    return out;
}

bool llama_dspruce_select_row(const float * row, int32_t K, int32_t M, float temperature, float p_min,
        std::mt19937 & rng, llama_dspruce_pick & out) {
    const int32_t E = M + K + 1;
    const float * cand = row, * sel = row + K, * eid = row + 2 * K, * eun = eid + E, * delta = eun + E;
    struct ent { int32_t id; float v; };
    std::vector<ent> e(E);
    for (int32_t i = 0; i < E; ++i) { e[i] = { (int32_t) eid[i], eun[i] }; }
    for (int32_t c = 0; c < K; ++c) {
        const int32_t id = (int32_t) cand[c];
        auto it = std::find_if(e.begin(), e.end(), [&](const ent & x) { return x.id == id; });
        if (it == e.end()) { it = e.end() - 1; it->id = id; } // tie leftover: overwrite the lowest entry
        it->v = sel[c];
    }
    std::stable_sort(e.begin(), e.end(), [](const ent & a, const ent & b) {
        return a.v > b.v || (a.v == b.v && a.id < b.id);
    });
    for (int32_t i = 0; i < M; ++i) { e[i].v += delta[i]; }

    auto softmax = [&](int32_t n, float inv_t, std::vector<float> & p) {
        float mx = -INFINITY;
        for (int32_t i = 0; i < n; ++i) { mx = std::max(mx, e[i].v); }
        p.resize(n);
        double sum = 0.0;
        for (int32_t i = 0; i < n; ++i) { p[i] = std::exp((e[i].v - mx) * inv_t); sum += p[i]; }
        for (float & x : p) { x = (float) (x / sum); }
    };
    std::vector<float> p;
    if (temperature <= 0.0f) {
        int32_t best = 0;                                   // entries [0,M] : corrected shortlist + best off-shortlist
        for (int32_t i = 1; i <= M && i < E; ++i) {
            if (e[i].v > e[best].v || (e[i].v == e[best].v && e[i].id < e[best].id)) { best = i; }
        }
        out.token = e[best].id;
        out.prob  = 1.0f;
        if (p_min > 0.0f) {
            softmax(E, 1.0f, p);
            out.prob = p[best];
            if (out.prob < p_min) { return false; }
        }
        return true;
    }
    softmax(M, 1.0f / temperature, p);
    std::discrete_distribution<int32_t> dist(p.begin(), p.end());
    const int32_t k = dist(rng);
    out.dist_ids.resize(M); out.dist_probs = p;
    for (int32_t i = 0; i < M; ++i) { out.dist_ids[i] = e[i].id; }
    out.token = e[k].id;
    out.prob  = p[k];
    return !(p_min > 0.0f && p[k] < p_min);
}
