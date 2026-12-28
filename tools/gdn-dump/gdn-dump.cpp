// llama-gdn-dump: single-pass dump of GateSight GDN features (beta_sigmoid, gate, ||v_conv||) and, via
// llama_kv_compress_score + EA_DUMP_DIR, per-layer Expected-Attention scores and key norms.
#include "llama.h"
#include "llama-kv-compress.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

struct cap_t {
    int n_heads = 0;
    // per GDN layer il: feats[t][h][3] appended in order of ubatches
    std::map<int, std::vector<float>> feats;
    std::map<int, int> n_beta, n_gate, n_v;
    std::vector<float> buf;
};

static int layer_of(const char * name, const char * base) {
    const size_t n = strlen(base);
    if (strncmp(name, base, n) != 0 || name[n] != '-') return -1;
    return atoi(name + n + 1);
}

static void read_f32_rows(const ggml_tensor * t, std::vector<float> & out) {
    // honours nb[]: out[(i2*ne1 + i1)*ne0 + i0], supports F32 source only (others rejected by caller)
    const int64_t ne0 = t->ne[0], ne1 = t->ne[1], ne2 = t->ne[2];
    const size_t total_elems = (size_t) ne0 * ne1 * ne2;
    out.resize(total_elems);
    if (total_elems == 0) return;
    const size_t row_bytes = (size_t) ne0 * sizeof(float);
    if (ggml_is_contiguous(t)) {
        ggml_backend_tensor_get(t, out.data(), 0, total_elems * sizeof(float));
        return;
    }
    const size_t span = (size_t) (ne2 - 1) * t->nb[2] + (size_t) (ne1 - 1) * t->nb[1] + row_bytes;
    if (span <= ggml_nbytes(t)) {
        static std::vector<uint8_t> raw;
        raw.resize(span);
        ggml_backend_tensor_get(t, raw.data(), 0, span);
        for (int64_t i2 = 0; i2 < ne2; i2++) {
            for (int64_t i1 = 0; i1 < ne1; i1++) {
                std::memcpy(out.data() + (i2 * ne1 + i1) * ne0,
                            raw.data() + (size_t) i2 * t->nb[2] + (size_t) i1 * t->nb[1],
                            row_bytes);
            }
        }
        return;
    }
    for (int64_t i2 = 0; i2 < ne2; i2++) {
        for (int64_t i1 = 0; i1 < ne1; i1++) {
            ggml_backend_tensor_get(t, out.data() + (i2 * ne1 + i1) * ne0, i2 * t->nb[2] + i1 * t->nb[1], row_bytes);
        }
    }
}

static bool cb_eval(struct ggml_tensor * t, bool ask, void * ud) {
    cap_t * c = (cap_t *) ud;
    const char * nm = t->name;
    int il; int kind;
    if      ((il = layer_of(nm, "beta_sigmoid")) >= 0) kind = 0;
    else if ((il = layer_of(nm, "gate"))         >= 0) kind = 1;
    else if ((il = layer_of(nm, "v_conv_predelta")) >= 0) kind = 2;  // cb() renames the v_conv view to v_conv_predelta
    else if ((il = layer_of(nm, "v_conv"))       >= 0) kind = 2;
    else return ask ? false : true;
    if (t->type != GGML_TYPE_F32) { if (!ask) fprintf(stderr, "non-f32 %s\n", nm); return ask ? false : true; }
    if (kind < 2 && t->ne[0] != 1) return ask ? false : true;  // GDN gate/beta are [1, H, n, 1]; skip same-named FFN nodes
    if (kind == 2 && t->ne[0] != 128) return ask ? false : true;
    if (ask) return true;

    const int64_t n_ub = t->ne[2];
    const int nh = (int) t->ne[1];
    c->n_heads = nh;
    auto & f = c->feats[il];
    int & cnt = (kind == 0 ? c->n_beta : kind == 1 ? c->n_gate : c->n_v)[il];
    if (f.size() < (size_t) (cnt + n_ub) * nh * 3) f.resize((size_t) (cnt + n_ub) * nh * 3, 0.0f);
    read_f32_rows(t, c->buf);
    const int64_t d = t->ne[0];
    for (int64_t i = 0; i < n_ub; i++) {
        for (int h = 0; h < nh; h++) {
            const float * row = c->buf.data() + (i * nh + h) * d;
            float v;
            if (kind == 2) {
                double acc = 0.0;
                for (int64_t k = 0; k < d; k++) acc += (double) row[k] * row[k];
                v = (float) std::sqrt(acc);
            } else {
                v = row[0];
            }
            f[((size_t) (cnt + i) * nh + h) * 3 + kind] = v;
        }
    }
    cnt += (int) n_ub;
    return true;
}

struct item_t { std::string id, prompt_file, out_dir; };

static std::vector<llama_token> tokenize_file(const llama_vocab * vocab, const std::string & f_path, bool server_style) {
    std::ifstream f(f_path);
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<llama_token> toks(text.size() + 16);
    int n = llama_tokenize(vocab, text.data(), (int) text.size(), toks.data(), (int) toks.size(), !server_style, server_style);
    if (n < 0) { toks.resize(-n); n = llama_tokenize(vocab, text.data(), (int) text.size(), toks.data(), (int) toks.size(), !server_style, server_style); }
    toks.resize(std::max(n, 0));
    return toks;
}

static bool write_feats(const cap_t & cap, const std::string & out_dir, int n_tok, bool fp16) {
    std::vector<int> ids;
    for (auto & kv : cap.feats) ids.push_back(kv.first);
    {
        std::ofstream fo(out_dir + "/gdn_feats.bin", std::ios::binary);
        for (int il : ids) {
            const int nb = cap.n_beta.at(il), ng = cap.n_gate.at(il), nv = cap.n_v.at(il);
            if (nb != n_tok || ng != n_tok || nv != n_tok) { fprintf(stderr, "layer %d incomplete capture beta=%d gate=%d v=%d n_tok=%d\n", il, nb, ng, nv, n_tok); return false; }
            const std::vector<float> & v = cap.feats.at(il);
            if (fp16) {
                std::vector<ggml_fp16_t> h(v.size());
                ggml_fp32_to_fp16_row(v.data(), h.data(), (int64_t) v.size());
                fo.write((const char *) h.data(), (std::streamsize) (h.size() * sizeof(ggml_fp16_t)));
            } else {
                fo.write((const char *) v.data(), (std::streamsize) (v.size() * sizeof(float)));
            }
        }
    }
    std::ofstream fm(out_dir + "/gdn_meta.json");
    fm << "{\"n_gdn_layers\": " << ids.size() << ", \"gdn_layer_ids\": [";
    for (size_t i = 0; i < ids.size(); i++) fm << (i ? ", " : "") << ids[i];
    fm << "], \"n_tok\": " << n_tok << ", \"n_heads\": " << cap.n_heads
       << ", \"channels\": [\"beta_sigmoid\", \"gate\", \"v_conv_row_l2\"], \"dtype\": \"" << (fp16 ? "float16" : "float32") << "\"}\n";
    return true;
}

int main(int argc, char ** argv) {
    std::string model_path, prompt_file, out_dir = ".", batch_list;
    int n_tokens = 0, n_threads = 8, n_ub = 512, n_sink = 4, n_gpu_layers = 0;
    bool fp16 = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto nx = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "-m") model_path = nx();
        else if (a == "-f") prompt_file = nx();
        else if (a == "--n-tokens") n_tokens = atoi(nx().c_str());
        else if (a == "-t") n_threads = atoi(nx().c_str());
        else if (a == "-ub") n_ub = atoi(nx().c_str());
        else if (a == "-o") out_dir = nx();
        else if (a == "--n-sink") n_sink = atoi(nx().c_str());
        else if (a == "-ngl") n_gpu_layers = atoi(nx().c_str());
        else if (a == "--batch-list") batch_list = nx();
        else if (a == "--fp16") fp16 = true;
        else if (a == "-ctk" || a == "-ctv") nx();  // always f16
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (model_path.empty() || (batch_list.empty() && prompt_file.empty() && n_tokens <= 0)) {
        fprintf(stderr, "usage: %s -m model.gguf (-f prompt.txt [--n-tokens N] | --n-tokens N | --batch-list items.tsv) [-o outdir] [-ub 512] [-t 8] [-ngl N] [--fp16]\n"
                        "  items.tsv lines: <id>\\t<prompt_file>\\t<out_subdir>\n", argv[0]);
        return 2;
    }
    // raw gates (CAFE-5) bypass the beta_sigmoid/gate graph nodes; force the explicit graph
    setenv("LLAMA_CAFE5_RAW_GATES", "0", 1);

    std::vector<item_t> items;
    if (!batch_list.empty()) {
        std::ifstream bl(batch_list);
        std::string line;
        while (std::getline(bl, line)) {
            if (line.empty() || line[0] == '#') continue;
            const size_t t1 = line.find('\t'), t2 = t1 == std::string::npos ? t1 : line.find('\t', t1 + 1);
            if (t2 == std::string::npos) { fprintf(stderr, "bad batch line: %s\n", line.c_str()); return 2; }
            items.push_back({line.substr(0, t1), line.substr(t1 + 1, t2 - t1 - 1), line.substr(t2 + 1)});
        }
        if (items.empty()) { fprintf(stderr, "empty batch list\n"); return 2; }
    } else {
        items.push_back({"single", prompt_file, out_dir});
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    // tokenise everything up-front so one fixed n_ctx fits the longest item
    std::vector<std::vector<llama_token>> all_toks;
    size_t max_tok = 0;
    for (auto & it : items) {
        std::vector<llama_token> toks;
        if (!it.prompt_file.empty()) {
            toks = tokenize_file(vocab, it.prompt_file, !batch_list.empty())  /* batch: match llama-server /tokenize (no BOS, parse_special) */;
        } else {
            // no text: deterministic pseudo-random token ids (LCG)
            uint64_t s = 20261225;
            for (int i = 0; i < n_tokens; i++) { s = s * 6364136223846793005ULL + 1442695040888963407ULL; toks.push_back((llama_token) (1000 + (s >> 33) % 20000)); }
        }
        if (n_tokens > 0 && (int) toks.size() > n_tokens) toks.resize(n_tokens);
        if (toks.size() < 8) { fprintf(stderr, "too few tokens for %s\n", it.id.c_str()); return 1; }
        max_tok = std::max(max_tok, toks.size());
        all_toks.push_back(std::move(toks));
    }

    cap_t cap;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) max_tok + 16;
    cp.n_batch = cp.n_ubatch = n_ub;
    cp.n_threads = cp.n_threads_batch = n_threads;
    cp.type_k = GGML_TYPE_F16;
    cp.type_v = GGML_TYPE_F16;
    // flash_attn_type stays at the library default (AUTO)
    cp.cb_eval = cb_eval;
    cp.cb_eval_user_data = &cap;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "ctx failed\n"); return 1; }

    int rc = 0;
    for (size_t k = 0; k < items.size(); k++) {
        const item_t & it = items[k];
        const std::vector<llama_token> & toks = all_toks[k];
        const int n_tok = (int) toks.size();
        llama_memory_clear(llama_get_memory(ctx), true);
        cap = cap_t();  // drop anything captured by warmup / the previous item
        setenv("EA_DUMP_DIR", it.out_dir.c_str(), 1);
        {   // out dir must exist; best effort
            const std::string cmd = "mkdir -p '" + it.out_dir + "'";
            if (system(cmd.c_str()) != 0) { fprintf(stderr, "mkdir failed: %s\n", it.out_dir.c_str()); return 1; }
        }
        for (int s = 0; s < n_tok; s += n_ub) {
            const int n = std::min(n_ub, n_tok - s);
            if (llama_decode(ctx, llama_batch_get_one(const_cast<llama_token *>(toks.data()) + s, n))) { fprintf(stderr, "decode failed at %d (%s)\n", s, it.id.c_str()); return 1; }
        }
        fprintf(stderr, "[%zu/%zu] %s prefilled %d tokens\n", k + 1, items.size(), it.id.c_str(), n_tok);
        if (!write_feats(cap, it.out_dir, n_tok, fp16)) return 1;

        llama_kv_compress_params kp;
        kp.n_sink = n_sink;
        std::vector<float> sc = llama_kv_compress_score(ctx, 0, kp);
        fprintf(stderr, "  ea scores: %zu, gdn layers: %zu\n", sc.size(), cap.feats.size());
        if (sc.empty()) rc = 1;
    }

    llama_free(ctx);
    llama_model_free(model);
    return rc;
}
