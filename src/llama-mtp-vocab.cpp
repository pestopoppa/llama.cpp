// Q38FN-GEMV2 DRAFTVOCAB: MTP draft head on a fixed top-K vocabulary (see llama-mtp-vocab-ops.h).
// Env LLAMA_MTP_DRAFT_VOCAB=<token id list> (default unset = off); LLAMA_MTP_DRAFT_VOCAB_K=<n> (default 32768).
// LLAMA_MTP_DRAFT_VOCAB_CTX=<C_max> (unset/0 = off, 1 = 2048) appends C_max dynamic rows: slot K holds the prompt anchor
// token, slots [K+1, K+C_max) hold context tokens. Rows are rewritten in place between (synchronous) draft decodes.
#include "llama-mtp-vocab.h"

#include "llama-impl.h"
#include "llama.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

struct vocab_state {
    llama_mtp_vocab v = {};
    bool ok = false;
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
};

vocab_state g_vs;
std::once_flag g_vs_once;

// dynamic context rows, all guarded by g_ctx_mutex; g_C_max == 0 means off
std::mutex g_ctx_mutex;
const ggml_tensor * g_head_w = nullptr;
int64_t g_K = 0;
int64_t g_C_max = 0;
int64_t g_V = 0;
size_t  g_rs = 0;
int64_t g_ring_pos = 0;
std::vector<uint8_t> in_static;
std::vector<uint8_t> in_dyn;
// calls made before the sub-head exists, applied by vocab_build; [0] is the anchor if g_pending_anchor
std::vector<llama_token> g_pending_reset;
bool g_pending_anchor = false;
constexpr size_t PENDING_MAX = 4096; // newest tokens kept, anchor not counted

void pending_append(const llama_token * tokens, int32_t n_tokens) {
    if (n_tokens <= 0) {
        return;
    }
    const size_t head = g_pending_anchor ? 1 : 0;
    const size_t n_new = std::min<size_t>(n_tokens, PENDING_MAX);
    g_pending_reset.insert(g_pending_reset.end(), tokens + n_tokens - n_new, tokens + n_tokens);
    if (g_pending_reset.size() > head + PENDING_MAX) {
        g_pending_reset.erase(g_pending_reset.begin() + head, g_pending_reset.end() - PENDING_MAX);
    }
}

// true if t is a valid id that has no row yet
bool ctx_wants(llama_token t) {
    return t >= 0 && t < g_V && !in_static[t] && !in_dyn[t];
}

// put token t in the dynamic slot, evicting its previous owner
void ctx_set(int64_t slot, llama_token t) {
    int32_t * ix = (int32_t *) g_vs.v.idx->data;
    if (ix[slot] >= 0) {
        in_dyn[ix[slot]] = 0;
    }
    std::memcpy((char *) g_vs.v.w_sub->data + slot * g_vs.v.w_sub->nb[1],
                (const char *) g_head_w->data + (int64_t) t * g_head_w->nb[1], g_rs);
    ix[slot] = t;
    in_dyn[t] = 1;
}

void ctx_reset_locked(const llama_token * tokens, int32_t n_tokens) {
    if (g_C_max <= 0) {
        return;
    }
    int32_t * ix = (int32_t *) g_vs.v.idx->data;
    for (int64_t slot = g_K; slot < g_K + g_C_max; ++slot) {
        if (ix[slot] >= 0) {
            in_dyn[ix[slot]] = 0;
        }
        ix[slot] = -1;
    }
    g_ring_pos = 0;
    if (!tokens || n_tokens <= 0) {
        return;
    }
    if (ctx_wants(tokens[0])) {
        ctx_set(g_K, tokens[0]);
    }
    // collect the most recent unique tokens, then store them oldest first so the ring evicts in age order
    const int64_t ring_cap = g_C_max - 1;
    std::vector<llama_token> kept;
    for (int32_t i = n_tokens - 1; i >= 1 && (int64_t) kept.size() < ring_cap; --i) {
        if (ctx_wants(tokens[i])) {
            kept.push_back(tokens[i]);
            in_dyn[tokens[i]] = 1; // dedup; ctx_set below sets it again
        }
    }
    std::reverse(kept.begin(), kept.end());
    const int64_t filled = (int64_t) kept.size();
    for (int64_t j = 0; j < filled; ++j) {
        ctx_set(g_K + 1 + j, kept[j]);
    }
    g_ring_pos = filled < ring_cap ? filled : 0;
}

void ctx_add_locked(const llama_token * tokens, int32_t n_tokens) {
    if (g_C_max <= 0 || !tokens) {
        return;
    }
    for (int32_t i = 0; i < n_tokens; ++i) {
        if (!ctx_wants(tokens[i])) {
            continue;
        }
        if (g_C_max > 1) {
            ctx_set(g_K + 1 + g_ring_pos, tokens[i]);
            g_ring_pos = (g_ring_pos + 1) % (g_C_max - 1);
        } else {
            ctx_set(g_K, tokens[i]);
        }
    }
}

bool head_is_plain_host(const ggml_tensor * w, const char ** bn_out) {
    const char * bn = w->buffer ? ggml_backend_buft_name(ggml_backend_buffer_get_type(w->buffer)) : "";
    *bn_out = bn;
    return w->buffer && ggml_backend_buffer_is_host(w->buffer) && w->extra == nullptr && !ggml_is_transposed(w) &&
           ggml_is_contiguous(w) && std::strstr(bn, "REPACK") == nullptr && std::strstr(bn, "AMX") == nullptr;
}

void vocab_build(const ggml_tensor * w) {
    const char * path = getenv("LLAMA_MTP_DRAFT_VOCAB");
    if (!path || !*path) {
        return;
    }
    const char * bn = "";
    if (!head_is_plain_host(w, &bn)) {
        fprintf(stderr, "[mtp-vocab] LLAMA_MTP_DRAFT_VOCAB ignored: head in buffer '%s' is not a plain host tensor\n", bn);
        return;
    }
    int64_t kmax = 32768;
    if (const char * ks = getenv("LLAMA_MTP_DRAFT_VOCAB_K")) {
        kmax = std::max<int64_t>(1, std::atoll(ks));
    }
    const int64_t V = w->ne[1];
    std::vector<int32_t> ids;
    FILE * fp = fopen(path, "r");
    if (!fp) {
        fprintf(stderr, "[mtp-vocab] LLAMA_MTP_DRAFT_VOCAB ignored: cannot read %s\n", path);
        return;
    }
    long long t;
    while ((int64_t) ids.size() < kmax && fscanf(fp, "%lld", &t) == 1) {
        if (t >= 0 && t < V) {
            ids.push_back((int32_t) t);
        }
    }
    fclose(fp);
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    if (ids.empty()) {
        fprintf(stderr, "[mtp-vocab] LLAMA_MTP_DRAFT_VOCAB ignored: %s has no ids in [0, %lld)\n", path, (long long) V);
        return;
    }
    const int64_t K = (int64_t) ids.size();
    int64_t C_max = 0;
    if (const char * cs = getenv("LLAMA_MTP_DRAFT_VOCAB_CTX")) {
        C_max = std::max<int64_t>(0, std::atoll(cs));
        if (C_max == 1) {
            C_max = 2048;
        }
    }
    ggml_init_params ip = { 2 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * ws = ggml_new_tensor_2d(ctx, w->type, w->ne[0], K + C_max);
    ggml_tensor * ix = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, K + C_max);
    ggml_set_name(ws, "mtp_vocab.w_sub");
    ggml_set_name(ix, "mtp_vocab.idx");
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
    if (!buf) {
        fprintf(stderr, "[mtp-vocab] LLAMA_MTP_DRAFT_VOCAB ignored: buffer allocation failed\n");
        ggml_free(ctx);
        return;
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const size_t rs = ggml_row_size(w->type, w->ne[0]);
    for (int64_t j = 0; j < K; ++j) {
        std::memcpy((char *) ws->data + j * ws->nb[1], (const char *) w->data + (int64_t) ids[j] * w->nb[1], rs);
    }
    std::memcpy(ix->data, ids.data(), K * sizeof(int32_t));
    for (int64_t j = K; j < K + C_max; ++j) {
        std::memset((char *) ws->data + j * ws->nb[1], 0, rs);
        ((int32_t *) ix->data)[j] = -1;
    }
    std::lock_guard<std::mutex> lock(g_ctx_mutex);
    if (C_max > 0) {
        g_head_w = w;
        g_K = K;
        g_C_max = C_max;
        g_V = V;
        g_rs = rs;
        g_ring_pos = 0;
        in_static.assign(V, 0);
        in_dyn.assign(V, 0);
        for (int32_t id : ids) {
            in_static[id] = 1;
        }
        fprintf(stderr, "[mtp-vocab] INFO: LLAMA_MTP_DRAFT_VOCAB_CTX ACTIVE: C_max=%lld (total rows %lld of %lld)\n",
                (long long) C_max, (long long) (K + C_max), (long long) V);
    }
    g_vs.ctx = ctx;
    g_vs.buf = buf;
    g_vs.v = { ws, ix };
    g_vs.ok = true;
    if (g_pending_anchor) {
        ctx_reset_locked(g_pending_reset.data(), (int32_t) g_pending_reset.size());
    } else {
        ctx_add_locked(g_pending_reset.data(), (int32_t) g_pending_reset.size());
    }
    g_pending_reset = {};
    // stderr, not only LLAMA_LOG: llama-server drops library INFO lines, and the A/B rows prove the knob from this line
    fprintf(stderr, "[mtp-vocab] INFO: LLAMA_MTP_DRAFT_VOCAB=%s ACTIVE: K %lld of vocab %lld, head %s (%.1f MB sub-head)\n",
            path, (long long) K, (long long) V, ggml_type_name(w->type), (double) ggml_nbytes(ws) / 1e6);
    LLAMA_LOG_INFO("%s: LLAMA_MTP_DRAFT_VOCAB: %s K %lld\n", __func__, path, (long long) K);
}

} // namespace

const llama_mtp_vocab * llama_mtp_vocab_get(const ggml_tensor * head_w) {
    if (!head_w || !head_w->data || !head_w->buffer) {
        return nullptr;
    }
    const size_t buf_size = ggml_backend_buffer_get_size(head_w->buffer);
    if (buf_size == 0 || head_w->nb[1] == 0 || (size_t) head_w->ne[1] > buf_size / head_w->nb[1]) {
        return nullptr;
    }
    std::call_once(g_vs_once, vocab_build, head_w);
    return g_vs.ok ? &g_vs.v : nullptr;
}

void llama_mtp_vocab_reset_ctx(const llama_token * tokens, int32_t n_tokens) {
    std::lock_guard<std::mutex> lock(g_ctx_mutex);
    if (!g_vs.ok) {
        g_pending_reset.clear();
        g_pending_anchor = tokens && n_tokens > 0;
        if (g_pending_anchor) {
            g_pending_reset.push_back(tokens[0]);
            pending_append(tokens + 1, n_tokens - 1);
        }
        return;
    }
    ctx_reset_locked(tokens, n_tokens);
}

void llama_mtp_vocab_add_ctx(const llama_token * tokens, int32_t n_tokens) {
    std::lock_guard<std::mutex> lock(g_ctx_mutex);
    if (!g_vs.ok) {
        if (tokens) {
            pending_append(tokens, n_tokens);
        }
        return;
    }
    ctx_add_locked(tokens, n_tokens);
}
