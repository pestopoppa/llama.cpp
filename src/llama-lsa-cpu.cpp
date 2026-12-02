#include "llama-lsa-cpu.h"

#include "llama-impl.h"
#include "llama-kv-cells.h"

#if defined(__x86_64__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <sstream>

namespace llama_lsa_cpu {

static const char lsa_cpu_sparse_build_marker[] __attribute__((used)) =
    "llama-lsa-cpu: LSA-CPU-SPARSE-REHAB runtime-dispatched AVX-512 BF16 index-key cache + top-k decode mask (LLAMA_LSA_CPU, default off)";

// ---------------------------------------------------------------------------------------------
// config

static int env_int(const char * name, int def) {
    const char * s = getenv(name);
    return s && *s ? atoi(s) : def;
}

static std::string env_str(const char * name) {
    const char * s = getenv(name);
    return s ? std::string(s) : std::string();
}

const config & get_config() {
    static const config cfg = [] {
        config c;
        c.enabled    = env_int("LLAMA_LSA_CPU", 0) != 0;
        c.map_path   = env_str("LLAMA_LSA_CPU_MAP");
        c.map_sha256 = env_str("LLAMA_LSA_CPU_MAP_SHA256");
        c.top_k      = env_int("LLAMA_LSA_CPU_TOPK",   4096);
        c.window     = env_int("LLAMA_LSA_CPU_WINDOW",  512);
        c.sink       = env_int("LLAMA_LSA_CPU_SINK",      4);
        c.min_kv     = env_int("LLAMA_LSA_CPU_MIN_KV", 2*c.width());
        c.max_q      = std::min(8, std::max(1, env_int("LLAMA_LSA_CPU_MAX_Q", 1)));
        if (c.enabled && (c.top_k < 1 || c.window < 0 || c.sink < 0 || c.min_kv < 0)) {
            LLAMA_LOG_ERROR("llama_lsa_cpu: invalid budgets (top_k %d window %d sink %d min_kv %d): disabled\n",
                    c.top_k, c.window, c.sink, c.min_kv);
            c.enabled = false;
        }
        if (c.enabled && c.map_path.empty()) {
            LLAMA_LOG_ERROR("llama_lsa_cpu: LLAMA_LSA_CPU=1 without LLAMA_LSA_CPU_MAP: disabled\n");
            c.enabled = false;
        }
        return c;
    }();
    return cfg;
}

// ---------------------------------------------------------------------------------------------
// sha256 (FIPS 180-4), for the payload / file binding

static uint32_t ror(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

std::string sha256_hex(const void * data, size_t size) {
    static const uint32_t K[64] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};

    const uint8_t * in = (const uint8_t *) data;
    std::vector<uint8_t> msg(in, in + size);
    const uint64_t bits = (uint64_t) size*8;
    msg.push_back(0x80);
    while (msg.size() % 64 != 56) {
        msg.push_back(0);
    }
    for (int i = 7; i >= 0; --i) {
        msg.push_back((uint8_t) (bits >> (8*i)));
    }

    uint32_t h[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    for (size_t off = 0; off < msg.size(); off += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            const uint8_t * p = msg.data() + off + 4*i;
            w[i] = (uint32_t) p[0] << 24 | (uint32_t) p[1] << 16 | (uint32_t) p[2] << 8 | p[3];
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = ror(w[i-15], 7) ^ ror(w[i-15], 18) ^ (w[i-15] >> 3);
            const uint32_t s1 = ror(w[i-2], 17) ^ ror(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], v = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = v + (ror(e, 6) ^ ror(e, 11) ^ ror(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
            const uint32_t t2 = (ror(a, 2) ^ ror(a, 13) ^ ror(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            v = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += v;
    }

    std::ostringstream out;
    out << std::hex << std::setfill('0');
    for (int i = 0; i < 8; ++i) {
        out << std::setw(8) << h[i];
    }
    return out.str();
}

// ---------------------------------------------------------------------------------------------
// LSAMAP1 loader (ported from experimental/lsa-h12-indexer-20261106):
//   "LSAMAP1\0", u32 version=1, q_heads, kv_heads, head_dim, rope_dim, index_dim=64, n_layers, model_len, ident_len,
//   u8[32] source sha256, u8[32] payload sha256 (of everything after the header), model, ident,
//   n_layers x { u32 layer, bf16 Q[rows*64], bf16 K[rows*64] }   rows = kv_heads*(head_dim - rope_dim), row-major

static float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static std::string hex(const uint8_t * p, size_t n) {
    std::ostringstream out;
    out << std::hex << std::setfill('0');
    for (size_t i = 0; i < n; ++i) {
        out << std::setw(2) << (int) p[i];
    }
    return out.str();
}

bool load_lsamap(const std::string & path, lsamap & out, std::string & err) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        err = "cannot open map"; return false;
    }
    const std::streamoff size = in.tellg();
    if (size < 108 || size > 512LL*1024*1024) {
        err = "map size outside bounds"; return false;
    }
    std::vector<uint8_t> bytes((size_t) size);
    in.seekg(0);
    if (!in.read((char *) bytes.data(), size)) {
        err = "cannot read map"; return false;
    }

    size_t at = 0;
    auto rd = [&](void * dst, size_t n) {
        if (n > bytes.size() - at) {
            return false;
        }
        memcpy(dst, bytes.data() + at, n);
        at += n;
        return true;
    };
    auto u32 = [&](uint32_t & v) {
        uint8_t b[4];
        if (!rd(b, 4)) {
            return false;
        }
        v = (uint32_t) b[0] | (uint32_t) b[1] << 8 | (uint32_t) b[2] << 16 | (uint32_t) b[3] << 24;
        return true;
    };

    char magic[8];
    uint32_t version, q, kv, d, rope, idx, nl, mlen, ilen;
    uint8_t source[32], payload[32];
    if (!rd(magic, 8) || memcmp(magic, "LSAMAP1\0", 8) != 0 || !u32(version) || !u32(q) || !u32(kv) || !u32(d) || !u32(rope) ||
            !u32(idx) || !u32(nl) || !u32(mlen) || !u32(ilen) || !rd(source, 32) || !rd(payload, 32)) {
        err = "malformed map header"; return false;
    }
    if (version != 1 || idx != (uint32_t) index_dim || q == 0 || kv == 0 || q % kv != 0 || rope >= d || d > 1024 || nl == 0 || nl > 1024 ||
            mlen > 4096 || ilen > 4096) {
        err = "unsupported map geometry"; return false;
    }
    const std::string payload_hash = sha256_hex(bytes.data() + at, bytes.size() - at);
    if (payload_hash != hex(payload, 32)) {
        err = "map payload hash mismatch"; return false;
    }
    const uint64_t rows = (uint64_t) kv*(d - rope);
    if ((uint64_t) mlen + ilen + (uint64_t) nl*(4 + rows*index_dim*2*2) != bytes.size() - at) {
        err = "map payload size mismatch"; return false;
    }

    lsamap m;
    m.q_heads  = (int) q;
    m.kv_heads = (int) kv;
    m.head_dim = (int) d;
    m.rope_dim = (int) rope;
    m.source_sha256  = hex(source, 32);
    m.payload_sha256 = payload_hash;
    m.model_identity.assign((const char *) bytes.data() + at, mlen); at += mlen;
    m.map_identity  .assign((const char *) bytes.data() + at, ilen); at += ilen;

    for (uint32_t i = 0; i < nl; ++i) {
        uint32_t layer;
        if (!u32(layer) || layer > 4095 || m.layers.count((int) layer)) {
            err = "duplicate or malformed layer"; return false;
        }
        auto & lp = m.layers[(int) layer];
        for (auto * buf : { &lp.first, &lp.second }) {
            buf->resize(rows*index_dim);
            for (auto & x : *buf) {
                uint8_t b[2];
                if (!rd(b, 2)) {
                    err = "truncated map buffer"; return false;
                }
                x = bf16_to_f32((uint16_t) (b[0] | b[1] << 8));
                if (!std::isfinite(x)) {
                    err = "nonfinite map value"; return false;
                }
            }
        }
    }
    if (at != bytes.size()) {
        err = "trailing bytes"; return false;
    }

    out = std::move(m);
    return true;
}

bool layer_supported(const lsamap & m, int il, int n_head, int n_head_kv, int head_dim) {
    return m.layers.count(il) && m.q_heads == n_head && m.kv_heads == n_head_kv && m.head_dim == head_dim;
}

void layer_state::init(const lsamap & m, int il_, uint32_t kv_size) {
    il       = il_;
    q_heads  = m.q_heads;
    kv_heads = m.kv_heads;
    head_dim = m.head_dim;
    rope_dim = m.rope_dim;
    const auto & lp = m.layers.at(il_);
    wq = lp.first.data();
    wk = lp.second.data();
    const config & c = get_config();
    top_k  = c.top_k;
    window = c.window;
    sink   = c.sink;
    ik_pos.assign(kv_size, -1);
    score.assign(kv_size, 0.0f);
}

void layer_state::invalidate_all() {
    std::fill(ik_pos.begin(), ik_pos.end(), -1);
}

int32_t layer_state::cell_pos(int64_t cell) const {
    if (!cells) {
        return (int32_t) cell;
    }
    return cells->is_empty((uint32_t) cell) ? -1 : (int32_t) cells->pos_get((uint32_t) cell);
}

// ---------------------------------------------------------------------------------------------
// kernels

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

// out[64] = l2norm(W^T x), W row-major [rows][64]
void project(const float * w, int rows, const float * x, float * out) {
    for (int o = 0; o < index_dim; ++o) {
        out[o] = 0.0f;
    }
    for (int r = 0; r < rows; ++r) {
        const float xr = x[r];
        const float * wr = w + (size_t) r*index_dim;
        for (int o = 0; o < index_dim; ++o) {
            out[o] += xr*wr[o];
        }
    }
    float n = 0.0f;
    for (int o = 0; o < index_dim; ++o) {
        n += out[o]*out[o];
    }
    n = 1.0f/std::max(std::sqrt(n), 1e-30f);
    for (int o = 0; o < index_dim; ++o) {
        out[o] *= n;
    }
}

static void ik_write_op(ggml_tensor * dst, const ggml_tensor * idxs, const ggml_tensor * k, int ith, int nth, void * ud) {
    layer_state & st = *(layer_state *) ud;
    GGML_ASSERT(k->type == GGML_TYPE_F32 && idxs->type == GGML_TYPE_I64);
    GGML_ASSERT(k->ne[0] == st.head_dim && k->ne[1] == st.kv_heads);
    const int64_t n_tokens = k->ne[2];
    GGML_ASSERT(idxs->ne[0] == n_tokens && ggml_is_contiguous(idxs));
    const int W = st.head_dim - st.rope_dim, rows = st.kv_heads*W;
    std::vector<float> x(rows);
    float out[index_dim];
    uint16_t * ik = (uint16_t *) st.ik->data;
    const int64_t * cell = (const int64_t *) idxs->data;
    for (int64_t t = ith; t < n_tokens; t += nth) {
        for (int g = 0; g < st.kv_heads; ++g) {
            const char * kr = (const char *) k->data + t*k->nb[2] + g*k->nb[1];
            for (int d = 0; d < W; ++d) {
                x[g*W + d] = *(const float *) (kr + (size_t) (st.rope_dim + d)*k->nb[0]);
            }
        }
        project(st.wk, rows, x.data(), out);
        const int64_t c = cell[t];
        GGML_ASSERT(c >= 0 && c < (int64_t) st.ik_pos.size());
        uint16_t * row = ik + c*index_dim;
        for (int o = 0; o < index_dim; ++o) {
            row[o] = f32_to_bf16(out[o]);
        }
        st.ik_pos[c] = st.cell_pos(c);
        ((int64_t *) dst->data)[t] = c;
    }
}

void project_query(const layer_state & st, const char * q, size_t nb0, size_t nb1, float * qhat) {
    const int W = st.head_dim - st.rope_dim, G = st.q_heads/st.kv_heads, rows = st.kv_heads*W;
    std::vector<float> x(rows, 0.0f);
    for (int h = 0; h < st.q_heads; ++h) {
        const char * qr = q + (size_t) h*nb1;
        float * xg = x.data() + (size_t) (h/G)*W;
        for (int d = 0; d < W; ++d) {
            xg[d] += *(const float *) (qr + (size_t) (st.rope_dim + d)*nb0);
        }
    }
    project(st.wq, rows, x.data(), qhat);
}

// libllama is not built with -march=native: compile the AVX-512 kernel by target attribute, dispatch at runtime
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define LSA_HAVE_AVX512_KERNEL 1
__attribute__((target("avx512f")))
static void score_bf16_avx512(const uint16_t * ik, int64_t lo, int64_t hi, const float * qhat, float * out) {
    __m512 qv[4];
    for (int i = 0; i < 4; ++i) {
        qv[i] = _mm512_loadu_ps(qhat + 16*i);
    }
    for (int64_t j = lo; j < hi; ++j) {
        const uint16_t * r = ik + j*index_dim;
        __m512 a = _mm512_setzero_ps();
        for (int i = 0; i < 4; ++i) {
            const __m512i w = _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *) (r + 16*i))), 16);
            a = _mm512_fmadd_ps(_mm512_castsi512_ps(w), qv[i], a);
        }
        out[j] = _mm512_reduce_add_ps(a);
    }
}
#endif

void score_bf16(const uint16_t * ik, int64_t lo, int64_t hi, const float * qhat, float * out) {
    static_assert(index_dim == 64, "kernel assumes 64 index dims");
#ifdef LSA_HAVE_AVX512_KERNEL
    static const bool has_avx512 = __builtin_cpu_supports("avx512f");
    if (has_avx512) {
        score_bf16_avx512(ik, lo, hi, qhat, out);
        return;
    }
#endif
    for (int64_t j = lo; j < hi; ++j) {
        const uint16_t * r = ik + j*index_dim;
        float a = 0.0f;
        for (int o = 0; o < index_dim; ++o) {
            const uint32_t u = (uint32_t) r[o] << 16;
            float f;
            memcpy(&f, &u, 4);
            a += f*qhat[o];
        }
        out[j] = a;
    }
}

static inline uint32_t bin_of(float s) {
    s = std::min(1.0f, std::max(-1.0f, s));
    return (uint32_t) ((s + 1.0f)*2047.999f);
}

int64_t select_topk(const float * score, int64_t n, int top_k, uint8_t * keep) {
    std::vector<uint32_t> hist(4096, 0);
    int64_t n_cand = 0, n_kept = 0;
    for (int64_t j = 0; j < n; ++j) {
        const float s = score[j];
        keep[j] = 0;
        if (std::isfinite(s)) {
            hist[bin_of(s)]++;
            n_cand++;
        } else if (s > 0) {
            keep[j] = 1;
            n_kept++;
        }
    }
    const int64_t want = std::min<int64_t>(top_k, n_cand);
    if (want <= 0) {
        return n_kept;
    }
    int cut = 4095;
    int64_t above = 0;
    for (; cut > 0; --cut) {
        if (above + hist[cut] >= want) {
            break;
        }
        above += hist[cut];
    }
    std::vector<int64_t> tie;
    for (int64_t j = 0; j < n; ++j) {
        const float s = score[j];
        if (!std::isfinite(s)) {
            continue;
        }
        const uint32_t b = bin_of(s);
        if (b > (uint32_t) cut) {
            keep[j] = 1;
        } else if (b == (uint32_t) cut) {
            tie.push_back(j);
        }
    }
    const int64_t need = want - above;
    GGML_ASSERT(need >= 0 && need <= (int64_t) tie.size());
    std::partial_sort(tie.begin(), tie.begin() + need, tie.end(), [score](int64_t a, int64_t b) {
        return score[a] > score[b] || (score[a] == score[b] && a < b);
    });
    for (int64_t i = 0; i < need; ++i) {
        keep[tie[i]] = 1;
    }
    return n_kept + want;
}

ggml_tensor * build_ik_write(ggml_context * ctx, layer_state * st, ggml_tensor * k_cur, ggml_tensor * k_idxs) {
    GGML_ASSERT(st && st->ik);
    return ggml_map_custom2(ctx, k_idxs, k_cur, ik_write_op, GGML_N_TASKS_MAX, st);
}

// parallel: scores of every query row into st.score[qi*n_kv + j] (+inf forced, -inf excluded)
static void decode_score_op(ggml_tensor * dst, const ggml_tensor * mask, const ggml_tensor * q, const ggml_tensor * written,
                            int ith, int nth, void * ud) {
    GGML_UNUSED(dst);
    layer_state & st = *(layer_state *) ud;
    const int64_t n_kv = mask->ne[0];
    const int64_t n_q  = q->ne[2];
    GGML_ASSERT(n_q >= 1 && n_q*n_kv <= (int64_t) st.score.size());
    GGML_ASSERT(written->type == GGML_TYPE_I64 && written->ne[0] >= n_q);

    const int64_t per = (n_kv + nth - 1)/nth;
    const int64_t lo = std::min<int64_t>(n_kv, per*ith), hi = std::min<int64_t>(n_kv, lo + per);
    for (int64_t qi = 0; qi < n_q; ++qi) {
        const int32_t qpos = st.cell_pos(((const int64_t *) written->data)[qi]);
        float qhat[index_dim];
        project_query(st, (const char *) q->data + qi*q->nb[2], q->nb[0], q->nb[1], qhat);
        float * score = st.score.data() + qi*n_kv;
        score_bf16((const uint16_t *) st.ik->data, lo, hi, qhat, score);
        for (int64_t j = lo; j < hi; ++j) {
            const char * p = (const char *) mask->data + qi*mask->nb[1] + j*mask->nb[0];
            const float mv = mask->type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(*(const ggml_fp16_t *) p) : *(const float *) p;
            if (mv == -INFINITY) {
                score[j] = -INFINITY;
                continue;
            }
            const int32_t pos = st.cell_pos(j);
            if (pos < 0 || st.ik_pos[j] != pos || pos < st.sink || pos > qpos - st.window) {
                score[j] = INFINITY;
            }
        }
    }
}

// single thread: exact top-k per query row, write the masked copy (and fuse ascending kept-index list when requested)
static void decode_select_impl(ggml_tensor * dst, const ggml_tensor * mask, int64_t n_q, void * ud) {
    layer_state & st = *(layer_state *) ud;
    const int64_t n_kv = mask->ne[0];
    GGML_ASSERT(ggml_is_contiguous(mask) && ggml_are_same_shape(mask, dst) && mask->type == dst->type);
    memcpy(dst->data, mask->data, ggml_nbytes(mask));
    std::vector<uint8_t> keep(n_kv);
    const int64_t max_active = st.kept_stride;
    const bool emit_idx = max_active > 0 && (int64_t) st.kept_idx.size() >= n_q * max_active;
    st.last_eligible = 0;
    st.last_kept     = 0;
    for (int64_t qi = 0; qi < n_q; ++qi) {
        const float * score = st.score.data() + qi*n_kv;
        int64_t n_elig = 0;
        for (int64_t j = 0; j < n_kv; ++j) {
            n_elig += score[j] != -INFINITY;
        }
        const int64_t kept = select_topk(score, n_kv, st.top_k, keep.data());
        if (qi == 0) {
            st.last_eligible = n_elig;
            st.last_kept     = kept;
        }
        int32_t * idx_row = emit_idx ? st.kept_idx.data() + qi * max_active : nullptr;
        int64_t cnt = 0;
        bool overflow = false;
        const ggml_fp16_t h_ninf = ggml_fp32_to_fp16(-INFINITY);
        if (dst->type == GGML_TYPE_F16) {
            ggml_fp16_t * dp = (ggml_fp16_t *) ((char *) dst->data + qi * dst->nb[1]);
            for (int64_t j = 0; j < n_kv; ++j) {
                if (!keep[j]) {
                    dp[j] = h_ninf;
                } else if (idx_row && !overflow && score[j] != -INFINITY) {
                    if (cnt < max_active) {
                        idx_row[cnt++] = (int32_t) j;
                    } else {
                        overflow = true;
                    }
                }
            }
        } else {
            float * dp = (float *) ((char *) dst->data + qi * dst->nb[1]);
            for (int64_t j = 0; j < n_kv; ++j) {
                if (!keep[j]) {
                    dp[j] = -INFINITY;
                } else if (idx_row && !overflow && score[j] != -INFINITY) {
                    if (cnt < max_active) {
                        idx_row[cnt++] = (int32_t) j;
                    } else {
                        overflow = true;
                    }
                }
            }
        }
        if (idx_row) {
            if (overflow) {
                idx_row[0] = -2;
                cnt = 1;
            }
            for (int64_t t = cnt; t < max_active; ++t) {
                idx_row[t] = -1;
            }
        }
    }
}

static void decode_select_op(ggml_tensor * dst, const ggml_tensor * mask, const ggml_tensor * scored, int ith, int nth, void * ud) {
    GGML_UNUSED(scored);
    GGML_UNUSED(nth);
    if (ith == 0) {
        decode_select_impl(dst, mask, 1, ud);
    }
}

static void decode_select_op_n(ggml_tensor * dst, const ggml_tensor * mask, const ggml_tensor * scored, const ggml_tensor * q,
                               int ith, int nth, void * ud) {
    GGML_UNUSED(scored);
    GGML_UNUSED(nth);
    if (ith == 0) {
        decode_select_impl(dst, mask, q->ne[2], ud);
    }
}

// single thread: publish the fused ascending kept-cell list computed inside decode_select_impl
static void decode_indices_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    const layer_state & st = *(const layer_state *) ud;
    const int64_t max_active = dst->ne[0];
    const int64_t n_q = dst->ne[1];
    if (st.kept_stride == max_active && (int64_t) st.kept_idx.size() >= n_q * max_active) {
        memcpy(dst->data, st.kept_idx.data(), (size_t) (n_q * max_active) * sizeof(int32_t));
        return;
    }
    const ggml_tensor * m = dst->src[0];
    const int64_t n_kv = m->ne[0];
    int32_t * out = (int32_t *) dst->data;
    for (int64_t qi = 0; qi < n_q; ++qi) {
        int32_t * row = out + qi*max_active;
        int64_t cnt = 0;
        bool overflow = false;
        for (int64_t j = 0; j < n_kv; ++j) {
            const char * p = (const char *) m->data + qi*m->nb[1] + j*m->nb[0];
            const float mv = m->type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(*(const ggml_fp16_t *) p) : *(const float *) p;
            if (mv == -INFINITY) {
                continue;
            }
            if (cnt >= max_active) {
                overflow = true;
                break;
            }
            row[cnt++] = (int32_t) j;
        }
        if (overflow) {
            row[0] = -2;
            cnt = 1;
        }
        for (int64_t t = cnt; t < max_active; ++t) {
            row[t] = -1;
        }
    }
}

decode_sparse_result build_decode_sparse(ggml_context * ctx, layer_state * st, ggml_tensor * kq_mask,
                                         ggml_tensor * q_cur, ggml_tensor * ik_written) {
    GGML_ASSERT(st && st->ik && ik_written);
    GGML_ASSERT(kq_mask->type == GGML_TYPE_F16 || kq_mask->type == GGML_TYPE_F32);
    GGML_ASSERT(q_cur->type == GGML_TYPE_F32 && q_cur->ne[0] == st->head_dim && q_cur->ne[1] == st->q_heads);
    GGML_ASSERT(q_cur->ne[2] >= 1 && q_cur->ne[2] <= get_config().max_q && q_cur->ne[2] <= kq_mask->ne[1]);
    GGML_ASSERT(kq_mask->ne[3] == 1);
    const int64_t n_q  = q_cur->ne[2];
    const int64_t n_kv = kq_mask->ne[0];
    if ((int64_t) st->score.size() < n_q*n_kv) {
        st->score.resize(n_q*n_kv, 0.0f);
    }
    const int64_t max_active = n_kv > 1 ? std::min<int64_t>(n_kv - 1, (int64_t) st->top_k + st->window + st->sink + 64) : 1;
    st->kept_stride = max_active;
    if ((int64_t) st->kept_idx.size() < n_q * max_active) {
        st->kept_idx.resize((size_t) (n_q * max_active), -1);
    }
    ggml_tensor * scored = ggml_map_custom3(ctx, kq_mask, q_cur, ik_written, decode_score_op, GGML_N_TASKS_MAX, st);
    ggml_tensor * mask = ggml_map_custom3(ctx, kq_mask, scored, q_cur, decode_select_op_n, 1, st);

    ggml_tensor * args[1] = { mask };
    ggml_tensor * topk = ggml_custom_4d(ctx, GGML_TYPE_I32, max_active, n_q, 1, 1, args, 1, decode_indices_op, 1, st);
    return { mask, topk };
}

ggml_tensor * build_decode_mask(ggml_context * ctx, layer_state * st, ggml_tensor * kq_mask,
                                ggml_tensor * q_cur, ggml_tensor * ik_written) {
    GGML_ASSERT(st && st->ik && ik_written);
    GGML_ASSERT(kq_mask->type == GGML_TYPE_F16 || kq_mask->type == GGML_TYPE_F32);
    GGML_ASSERT(q_cur->type == GGML_TYPE_F32 && q_cur->ne[0] == st->head_dim && q_cur->ne[1] == st->q_heads && q_cur->ne[2] == 1);
    GGML_ASSERT(kq_mask->ne[3] == 1);
    ggml_tensor * scored = ggml_map_custom3(ctx, kq_mask, q_cur, ik_written, decode_score_op, GGML_N_TASKS_MAX, st);
    return ggml_map_custom2(ctx, kq_mask, scored, decode_select_op, 1, st);
}

const lsamap * get_map() {
    static std::once_flag once;
    static lsamap map;
    static bool ok = false;
    std::call_once(once, [] {
        const config & c = get_config();
        if (!c.enabled) {
            return;
        }
        std::string err;
        if (!load_lsamap(c.map_path, map, err)) {
            LLAMA_LOG_ERROR("llama_lsa_cpu: map %s: %s: disabled\n", c.map_path.c_str(), err.c_str());
            return;
        }
        if (!c.map_sha256.empty() && c.map_sha256 != map.payload_sha256) {
            LLAMA_LOG_ERROR("llama_lsa_cpu: map payload sha256 %s != pinned %s: disabled\n",
                    map.payload_sha256.c_str(), c.map_sha256.c_str());
            return;
        }
        ok = true;
        LLAMA_LOG_INFO("llama_lsa_cpu: map '%s' (%s) %d layers, geometry %d/%d/%d rope %d, top_k %d window %d sink %d min_kv %d\n",
                map.map_identity.c_str(), map.model_identity.c_str(), (int) map.layers.size(),
                map.q_heads, map.kv_heads, map.head_dim, map.rope_dim, c.top_k, c.window, c.sink, c.min_kv);
    });
    return ok ? &map : nullptr;
}

} // namespace llama_lsa_cpu
