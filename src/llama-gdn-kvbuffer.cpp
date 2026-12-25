#include "llama-gdn-kvbuffer.h"
#include "ggml.h"
#include "llama-impl.h"

#include <algorithm>
#include <cmath>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#define GDNKVB_X86_DISPATCH 1
#include <immintrin.h>
#endif

//
// env
//

bool llama_gdn_kvbuffer_enabled() {
    const char * e = std::getenv("LLAMA_GDN_KVBUFFER");
    return e != nullptr && std::atoi(e) == 1;
}

int llama_gdn_kvbuffer_m_from_env() {
    const char * e = std::getenv("LLAMA_GDN_KVBUFFER_M");
    if (e == nullptr) {
        return 16;
    }
    const int m = std::atoi(e);
    switch (m) {
        case 4: case 8: case 16: case 22: case 32: return m;
        default: return 16;
    }
}

float llama_gdn_kvbuffer_dims::sc() const {
    return scale != 0.0f ? scale : 1.0f / std::sqrt((float) dk);
}

//
// kernels: scalar reference + AVX-512 (runtime dispatched, libllama is not built with -march=native)
//

namespace {

float dot_scalar(const float * a, const float * b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

// y = a*x + y
void axpy_scalar(float * y, float a, const float * x, int n) {
    for (int i = 0; i < n; ++i) {
        y[i] += a * x[i];
    }
}

// out[c] = row_c . vecs[t] for t < n_vec, rows of S [n_rows][n] -> out [n_vec][n_rows]
void multidot_scalar(const float * S, int n_rows, int n, const float * const * vecs, int n_vec, float * out) {
    for (int c = 0; c < n_rows; ++c) {
        const float * row = S + (size_t) c * n;
        for (int t = 0; t < n_vec; ++t) {
            out[(size_t) t * n_rows + c] = dot_scalar(row, vecs[t], n);
        }
    }
}

// O[c][:] = eD*S[c][:] + sum_j (cu[j*n_rows + c]) * k_j[:]   (O may alias S)
void fold_rows_scalar(float * O, const float * S, int n_rows, int n, float eD,
                      const float * const * kj, const float * cu, int L) {
    for (int c = 0; c < n_rows; ++c) {
        float * o = O + (size_t) c * n;
        const float * s = S + (size_t) c * n;
        for (int i = 0; i < n; ++i) {
            o[i] = eD * s[i];
        }
        for (int j = 0; j < L; ++j) {
            axpy_scalar(o, cu[(size_t) j * n_rows + c], kj[j], n);
        }
    }
}

#ifdef GDNKVB_X86_DISPATCH

__attribute__((target("avx512f")))
float dot_avx512(const float * a, const float * b, int n) {
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i),      _mm512_loadu_ps(b + i),      acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
    }
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
    }
    if (i < n) {
        const __mmask16 mk = (__mmask16) ((1u << (n - i)) - 1u);
        acc1 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mk, a + i), _mm512_maskz_loadu_ps(mk, b + i), acc1);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

__attribute__((target("avx512f")))
void axpy_avx512(float * y, float a, const float * x, int n) {
    const __m512 va = _mm512_set1_ps(a);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(y + i, _mm512_fmadd_ps(va, _mm512_loadu_ps(x + i), _mm512_loadu_ps(y + i)));
    }
    if (i < n) {
        const __mmask16 mk = (__mmask16) ((1u << (n - i)) - 1u);
        _mm512_mask_storeu_ps(y + i, mk, _mm512_fmadd_ps(va, _mm512_maskz_loadu_ps(mk, x + i), _mm512_maskz_loadu_ps(mk, y + i)));
    }
}

// d_k == 128 fast path: the row lives in 8 zmm registers, every verify vector is streamed against it
__attribute__((target("avx512f")))
void multidot_avx512(const float * S, int n_rows, int n, const float * const * vecs, int n_vec, float * out) {
    if (n != 128) {
        for (int c = 0; c < n_rows; ++c) {
            for (int t = 0; t < n_vec; ++t) {
                out[(size_t) t * n_rows + c] = dot_avx512(S + (size_t) c * n, vecs[t], n);
            }
        }
        return;
    }
    for (int c = 0; c < n_rows; ++c) {
        const float * row = S + (size_t) c * 128;
        const __m512 r0 = _mm512_loadu_ps(row +   0), r1 = _mm512_loadu_ps(row +  16);
        const __m512 r2 = _mm512_loadu_ps(row +  32), r3 = _mm512_loadu_ps(row +  48);
        const __m512 r4 = _mm512_loadu_ps(row +  64), r5 = _mm512_loadu_ps(row +  80);
        const __m512 r6 = _mm512_loadu_ps(row +  96), r7 = _mm512_loadu_ps(row + 112);
        for (int t = 0; t < n_vec; ++t) {
            const float * v = vecs[t];
            __m512 a0 = _mm512_mul_ps(r0, _mm512_loadu_ps(v +  0));
            __m512 a1 = _mm512_mul_ps(r1, _mm512_loadu_ps(v + 16));
            a0 = _mm512_fmadd_ps(r2, _mm512_loadu_ps(v +  32), a0);
            a1 = _mm512_fmadd_ps(r3, _mm512_loadu_ps(v +  48), a1);
            a0 = _mm512_fmadd_ps(r4, _mm512_loadu_ps(v +  64), a0);
            a1 = _mm512_fmadd_ps(r5, _mm512_loadu_ps(v +  80), a1);
            a0 = _mm512_fmadd_ps(r6, _mm512_loadu_ps(v +  96), a0);
            a1 = _mm512_fmadd_ps(r7, _mm512_loadu_ps(v + 112), a1);
            out[(size_t) t * n_rows + c] = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
        }
    }
}

__attribute__((target("avx512f")))
void fold_rows_avx512(float * O, const float * S, int n_rows, int n, float eD,
                      const float * const * kj, const float * cu, int L) {
    if (n != 128) {
        for (int c = 0; c < n_rows; ++c) {
            float * o = O + (size_t) c * n;
            const float * s = S + (size_t) c * n;
            for (int i = 0; i < n; ++i) {
                o[i] = eD * s[i];
            }
            for (int j = 0; j < L; ++j) {
                axpy_avx512(o, cu[(size_t) j * n_rows + c], kj[j], n);
            }
        }
        return;
    }
    // rank-L update of one 128-wide row held in 8 accumulators: one load + one store of S per fold
    const __m512 ve = _mm512_set1_ps(eD);
    for (int c = 0; c < n_rows; ++c) {
        const float * s = S + (size_t) c * 128;
        __m512 a0 = _mm512_mul_ps(ve, _mm512_loadu_ps(s +   0)), a1 = _mm512_mul_ps(ve, _mm512_loadu_ps(s +  16));
        __m512 a2 = _mm512_mul_ps(ve, _mm512_loadu_ps(s +  32)), a3 = _mm512_mul_ps(ve, _mm512_loadu_ps(s +  48));
        __m512 a4 = _mm512_mul_ps(ve, _mm512_loadu_ps(s +  64)), a5 = _mm512_mul_ps(ve, _mm512_loadu_ps(s +  80));
        __m512 a6 = _mm512_mul_ps(ve, _mm512_loadu_ps(s +  96)), a7 = _mm512_mul_ps(ve, _mm512_loadu_ps(s + 112));
        for (int j = 0; j < L; ++j) {
            const __m512 cv = _mm512_set1_ps(cu[(size_t) j * n_rows + c]);
            const float * k = kj[j];
            a0 = _mm512_fmadd_ps(cv, _mm512_loadu_ps(k +   0), a0);
            a1 = _mm512_fmadd_ps(cv, _mm512_loadu_ps(k +  16), a1);
            a2 = _mm512_fmadd_ps(cv, _mm512_loadu_ps(k +  32), a2);
            a3 = _mm512_fmadd_ps(cv, _mm512_loadu_ps(k +  48), a3);
            a4 = _mm512_fmadd_ps(cv, _mm512_loadu_ps(k +  64), a4);
            a5 = _mm512_fmadd_ps(cv, _mm512_loadu_ps(k +  80), a5);
            a6 = _mm512_fmadd_ps(cv, _mm512_loadu_ps(k +  96), a6);
            a7 = _mm512_fmadd_ps(cv, _mm512_loadu_ps(k + 112), a7);
        }
        float * o = O + (size_t) c * 128;
        _mm512_storeu_ps(o +   0, a0); _mm512_storeu_ps(o +  16, a1);
        _mm512_storeu_ps(o +  32, a2); _mm512_storeu_ps(o +  48, a3);
        _mm512_storeu_ps(o +  64, a4); _mm512_storeu_ps(o +  80, a5);
        _mm512_storeu_ps(o +  96, a6); _mm512_storeu_ps(o + 112, a7);
    }
}

#endif // GDNKVB_X86_DISPATCH

struct kernels {
    float (*dot)(const float *, const float *, int);
    void  (*axpy)(float *, float, const float *, int);
    void  (*multidot)(const float *, int, int, const float * const *, int, float *);
    void  (*fold_rows)(float *, const float *, int, int, float, const float * const *, const float *, int);
    bool  avx512;
};

kernels pick_kernels() {
#ifdef GDNKVB_X86_DISPATCH
    const char * e = std::getenv("LLAMA_GDN_KVBUFFER_SCALAR");
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") && !(e && std::atoi(e) == 1)) {
        return { dot_avx512, axpy_avx512, multidot_avx512, fold_rows_avx512, true };
    }
#endif
    return { dot_scalar, axpy_scalar, multidot_scalar, fold_rows_scalar, false };
}

const kernels & K() {
    static const kernels k = pick_kernels();
    return k;
}

constexpr uint32_t KVB_MAGIC   = 0x4b564246u; // "KVBF"
constexpr uint32_t KVB_VERSION = 2u;
constexpr int      KVB_HDR_N   = 9;

} // namespace

bool llama_gdn_kvbuffer_has_avx512() {
    return K().avx512;
}

//
// engine
//

void llama_gdn_kvbuffer::aligned_free::operator()(float * p) const {
    std::free(p);
}

llama_gdn_kvbuffer::llama_gdn_kvbuffer(const llama_gdn_kvbuffer_dims & dd, int n_slots) : d(dd), np(n_slots) {
    if (np <= 0 || d.H_k <= 0 || d.H_v <= 0 || d.H_v % d.H_k != 0 || d.dk <= 0 || d.dv <= 0 || d.W <= 0 || d.W > 64 || d.m <= 0) {
        throw std::invalid_argument("llama_gdn_kvbuffer: bad dims");
    }
    auto round16 = [](size_t x) { return (x + 15) & ~(size_t) 15; }; // keep every section 64-byte aligned
    const size_t cap = d.cap();
    off_la      = round16(d.state_floats());
    off_k       = off_la + round16(cap * d.H_v);
    off_u       = off_k  + round16(cap * d.H_k * d.dk);
    slot_floats = off_u  + round16(cap * d.H_v * d.dv);

    const size_t bytes = (size_t) np * slot_floats * sizeof(float);
    float * p = static_cast<float *>(std::aligned_alloc(64, (bytes + 63) & ~(size_t) 63));
    if (p == nullptr) {
        throw std::bad_alloc();
    }
    std::memset(p, 0, bytes);
    mem.reset(p);

    lens.assign(np, 0);
    pends.assign(np, 0);

    s0kq.resize((size_t) 2 * d.W * d.dv);
    w.resize(cap);
    gk.resize((size_t) d.H_k * d.W * cap);
    gq.resize((size_t) d.H_k * d.W * cap);
    ret.resize(d.dv);
    coef.resize((size_t) cap * d.dv + cap);
}

llama_gdn_kvbuffer::~llama_gdn_kvbuffer() = default;

float * llama_gdn_kvbuffer::base(int s) { return slot(s); }
const float * llama_gdn_kvbuffer::base(int s) const { return slot(s); }

void llama_gdn_kvbuffer::verify(int s, const llama_gdn_kvbuffer_tok * tok, int n_tok, float * o) {
    if (s < 0 || s >= np || n_tok < 0 || n_tok > d.W || lens[s] > d.m - 1) {
        throw std::runtime_error("llama_gdn_kvbuffer::verify: slot/width/len out of range");
    }
    const kernels & kr = K();
    const int   L  = lens[s], dk = d.dk, dv = d.dv, cap = d.cap();
    const float sc = d.sc();

    // candidate k factors (shared by all value heads of a k head)
    for (int t = 0; t < n_tok; ++t) {
        for (int hk = 0; hk < d.H_k; ++hk) {
            std::memcpy(kf(s, L + t, hk), tok[t].k + (size_t) hk * dk, (size_t) dk * sizeof(float));
        }
    }
    // Gram rows per k head: gk[hk][t][j] = k_j . k_{L+t}, gq[hk][t][j] = k_j . q_t, j <= L+t
    for (int hk = 0; hk < d.H_k; ++hk) {
        for (int t = 0; t < n_tok; ++t) {
            const int p = L + t;
            const float * kt = kf(s, p, hk);
            const float * qt = tok[t].q + (size_t) hk * dk;
            float * gkr = &gk[((size_t) hk * d.W + t) * cap];
            float * gqr = &gq[((size_t) hk * d.W + t) * cap];
            for (int j = 0; j <= p; ++j) {
                const float * kj = kf(s, j, hk);
                gkr[j] = kr.dot(kj, kt, dk);
                gqr[j] = kr.dot(kj, qt, dk);
            }
        }
    }

    const float * vecs[2 * 64];
    for (int h = 0; h < d.H_v; ++h) {
        const int hk = h % d.H_k;
        const float * S = base(s) + (size_t) h * dv * dk;

        // the single S_0 read of this verify: S_0^T [k_0..k_{n-1} | q_0..q_{n-1}] -> s0k | s0q (contiguous)
        for (int t = 0; t < n_tok; ++t) {
            vecs[t]         = kf(s, L + t, hk);
            vecs[n_tok + t] = tok[t].q + (size_t) hk * dk;
        }
        kr.multidot(S, dv, dk, vecs, 2 * n_tok, s0kq.data());
        const float * s0k = s0kq.data();
        const float * s0q = s0kq.data() + (size_t) n_tok * dv;

        // suffix decays of the committed prefix, term by term (bounded, no cumulative-product ratio)
        float D = 0.0f;
        for (int j = L - 1; j >= 0; --j) {
            w[j] = D;
            D += lg(s, j, h);
        }
        for (int t = 0; t < n_tok; ++t) {
            const int   p = L + t;
            const float g = tok[t].g[h];
            lg(s, p, h) = g;
            D += g;
            for (int j = 0; j < p; ++j) {
                w[j] += g;
            }
            w[p] = 0.0f;
            const float * gkr = &gk[((size_t) hk * d.W + t) * cap];
            const float * gqr = &gq[((size_t) hk * d.W + t) * cap];

            // retrieval alpha_p S_{p-1}^T k_p
            const float eD = std::exp(D);
            const float * sk = &s0k[(size_t) t * dv];
            for (int c = 0; c < dv; ++c) {
                ret[c] = eD * sk[c];
            }
            for (int j = 0; j < p; ++j) {
                kr.axpy(ret.data(), std::exp(w[j]) * gkr[j], uf(s, j, h), dv);
            }
            const float   b  = tok[t].beta[h];
            const float * v  = tok[t].v + (size_t) h * dv;
            float *       up = uf(s, p, h);
            for (int c = 0; c < dv; ++c) {
                up[c] = b * (v[c] - ret[c]);
            }

            // output from the stored candidate factors
            float * oh = o + ((size_t) t * d.H_v + h) * dv;
            const float * sq = &s0q[(size_t) t * dv];
            for (int c = 0; c < dv; ++c) {
                oh[c] = eD * sq[c];
            }
            for (int j = 0; j <= p; ++j) {
                kr.axpy(oh, std::exp(w[j]) * gqr[j], uf(s, j, h), dv);
            }
            for (int c = 0; c < dv; ++c) {
                oh[c] *= sc;
            }
        }
    }
    pends[s] = n_tok;
}

void llama_gdn_kvbuffer::accept(int s, int a) {
    if (s < 0 || s >= np || a < 0 || a > pends[s]) {
        throw std::runtime_error("llama_gdn_kvbuffer::accept: a out of range");
    }
    lens[s] += a;
    pends[s] = 0;
}

void llama_gdn_kvbuffer::materialize(int s, float * out, int prefix) const {
    const kernels & kr = K();
    const int L = prefix < 0 ? lens[s] : prefix;
    const int dk = d.dk, dv = d.dv;
    GGML_ASSERT(L <= lens[s]);
    std::vector<float> cu((size_t) L * dv + 1);
    std::vector<float> cj(L + 1);
    std::vector<const float *> kp(L + 1);
    for (int h = 0; h < d.H_v; ++h) {
        const int hk = h % d.H_k;
        float D = 0.0f;
        for (int j = L - 1; j >= 0; --j) {
            cj[j] = std::exp(D);
            D += lg(s, j, h);
        }
        for (int j = 0; j < L; ++j) {
            const float * u = uf(s, j, h);
            for (int c = 0; c < dv; ++c) {
                cu[(size_t) j * dv + c] = cj[j] * u[c];
            }
            kp[j] = kf(s, j, hk);
        }
        kr.fold_rows(out + (size_t) h * dv * dk, base(s) + (size_t) h * dv * dk, dv, dk, std::exp(D), kp.data(), cu.data(), L);
    }
}

void llama_gdn_kvbuffer::fold(int s) {
    if (lens[s] == 0) {
        pends[s] = 0;
        return;
    }
    // in place: every output row only reads its own S_0 row and the factors (no full-S temporary)
    materialize(s, base(s));
    lens[s]  = 0;
    pends[s] = 0;
    ++n_folds;
}

bool llama_gdn_kvbuffer::maybe_fold(int s) {
    if (lens[s] >= d.m) {
        fold(s);
        return true;
    }
    return false;
}

void llama_gdn_kvbuffer::clear(int s) {
    std::memset(slot(s), 0, slot_floats * sizeof(float));
    lens[s]  = 0;
    pends[s] = 0;
}

void llama_gdn_kvbuffer::clear_all() {
    for (int s = 0; s < np; ++s) {
        clear(s);
    }
}

void llama_gdn_kvbuffer::copy(int s_src, int s_dst) {
    if (s_src == s_dst) {
        return;
    }
    std::memcpy(slot(s_dst), slot(s_src), slot_floats * sizeof(float));
    lens[s_dst]  = lens[s_src];
    pends[s_dst] = 0;
}

size_t llama_gdn_kvbuffer::save_size(int s) const {
    return KVB_HDR_N * sizeof(uint32_t) + (d.state_floats() + (size_t) lens[s] * d.factor_floats()) * sizeof(float);
}

void llama_gdn_kvbuffer::save(int s, std::vector<uint8_t> & out) const {
    out.resize(save_size(s));
    uint8_t * p = out.data();
    auto put = [&](const void * src, size_t n) { std::memcpy(p, src, n); p += n; };
    const uint32_t hdr[KVB_HDR_N] = { KVB_MAGIC, KVB_VERSION, (uint32_t) d.H_k, (uint32_t) d.H_v, (uint32_t) d.dk,
                                      (uint32_t) d.dv, (uint32_t) d.m, (uint32_t) d.W, (uint32_t) lens[s] };
    put(hdr, sizeof(hdr));
    put(base(s), d.state_floats() * sizeof(float));
    for (int j = 0; j < lens[s]; ++j) {
        put(&slot(s)[off_la + (size_t) j * d.H_v], (size_t) d.H_v * sizeof(float));
        put(kf(s, j, 0), (size_t) d.H_k * d.dk * sizeof(float));
        put(uf(s, j, 0), (size_t) d.H_v * d.dv * sizeof(float));
    }
}

bool llama_gdn_kvbuffer::load(int s, const uint8_t * data, size_t size) {
    if (s < 0 || s >= np || size < KVB_HDR_N * sizeof(uint32_t)) {
        return false;
    }
    uint32_t hdr[KVB_HDR_N];
    std::memcpy(hdr, data, sizeof(hdr));
    if (hdr[0] != KVB_MAGIC || hdr[1] != KVB_VERSION || (int) hdr[2] != d.H_k || (int) hdr[3] != d.H_v ||
        (int) hdr[4] != d.dk || (int) hdr[5] != d.dv || (int) hdr[8] > d.m - 1 + d.W) {
        return false;
    }
    const int L = (int) hdr[8];
    if (size != sizeof(hdr) + (d.state_floats() + (size_t) L * d.factor_floats()) * sizeof(float)) {
        return false;
    }
    clear(s);
    const uint8_t * p = data + sizeof(hdr);
    auto get = [&](void * dst, size_t n) { std::memcpy(dst, p, n); p += n; };
    get(base(s), d.state_floats() * sizeof(float));
    for (int j = 0; j < L; ++j) {
        get(&slot(s)[off_la + (size_t) j * d.H_v], (size_t) d.H_v * sizeof(float));
        get(kf(s, j, 0), (size_t) d.H_k * d.dk * sizeof(float));
        get(uf(s, j, 0), (size_t) d.H_v * d.dv * sizeof(float));
    }
    lens[s] = L; // may be >= m (saved before the deferred fold): the caller folds before the next verify
    return true;
}

// The recurrent cache owns committed state. This buffer holds factors for one graph op.
static int32_t opi(const ggml_tensor * t, int i) { return t->op_params[i]; }

bool llama_gdn_kvbuffer_cpu_hook(int ith, ggml_tensor * dst, void * ctx) {
    auto * kvb = static_cast<llama_gdn_kvbuffer *>(ctx);
    const auto & d = kvb->dims();
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * g = dst->src[3], * b = dst->src[4], * st = dst->src[5];
    if (!q || !k || !v || !g || !b || !st || dst->src[6] || opi(dst, 1) != 0 || opi(dst, 5) != 0) return false;
    const bool raw = opi(dst, 4) == 1;
    if (dst->type != GGML_TYPE_F32 || st->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F32 ||
        v->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32) return false;
    const int64_t T = v->ne[2];
    if (v->ne[3] != 1 || v->ne[0] != d.dv || d.dv != d.dk || v->ne[1] != d.H_v || q->ne[0] != d.dk || k->ne[0] != d.dk ||
        q->ne[1] != d.H_k || k->ne[1] != d.H_k || q->ne[3] != 1 || k->ne[3] != 1 || q->ne[2] != T || k->ne[2] != T ||
        T < 1 || T > d.W) return false;
    if (g->ne[0] != 1 || b->ne[0] != 1 || g->ne[1] != d.H_v || b->ne[1] != d.H_v || g->ne[2] != T || b->ne[2] != T ||
        g->ne[3] != 1 || b->ne[3] != 1 || g->nb[0] != 4 || b->nb[0] != 4 ||
        (!raw && (g->nb[1] != 4 || b->nb[1] != 4))) return false;
    if (q->nb[0] != 4 || q->nb[1] != (size_t) d.dk * 4 || k->nb[0] != 4 || k->nb[1] != (size_t) d.dk * 4 ||
        v->nb[0] != 4 || v->nb[1] != (size_t) d.dv * 4) return false;
    if (!ggml_is_contiguous(st) || (size_t) ggml_nelements(st) != d.state_floats()) return false;
    const int32_t K = opi(dst, 0);
    const ggml_tensor * snap = opi(dst, 3) != 0 ? dst->src[7] : nullptr;
    if (K < 1 || (opi(dst, 3) != 0 && (!snap || snap->type != GGML_TYPE_F32 || snap->nb[0] != 4 ||
            snap->ne[0] != (int64_t) d.state_floats() || snap->ne[1] != 1 || snap->ne[2] < std::min<int64_t>(T, K)))) return false;
    if (ith != 0) return true;

    static std::atomic_flag decode_logged = ATOMIC_FLAG_INIT;
    static std::atomic_flag verify_logged = ATOMIC_FLAG_INIT;
    if (!(T == 1 ? decode_logged : verify_logged).test_and_set(std::memory_order_relaxed)) {
        std::fprintf(stderr, "%s: CPU graph hook active (tokens = %d, snapshots = %d)\n", __func__, (int) T, K);
    }

    auto token_row = [](const ggml_tensor * tensor, int64_t t) {
        return (const float *) ((const char *) tensor->data + t * tensor->nb[2]);
    };
    llama_gdn_kvbuffer_tok tokens[64];
    for (int64_t t = 0; t < T; ++t) {
        tokens[t] = {token_row(q, t), token_row(k, t), token_row(v, t), token_row(g, t), token_row(b, t)};
    }

    constexpr int slot = 0;
    const size_t attn_stride = (size_t) d.H_v * d.dv;
    float * attn = (float *) dst->data;
    float * state_out = attn + attn_stride * T;
    kvb->reset(slot);
    std::memcpy(kvb->base(slot), st->data, d.state_floats() * sizeof(float));

    kvb->verify(slot, tokens, (int) T, attn);
    kvb->accept(slot, (int) T);
    for (int64_t ts = 0; ts < std::min<int64_t>(T, K); ++ts) {
        float * out = snap ? (float *) ((char *) snap->data + ts * snap->nb[2])
                           : state_out + ts * d.state_floats();
        kvb->materialize(slot, out, (int) (T - ts));
    }
    return true;
}
