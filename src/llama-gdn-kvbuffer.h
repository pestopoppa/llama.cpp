#pragma once

// [GDN-KVBUFFER-VERIFY-AND-FOLD-1] host-side factor-buffer (KVBuffer) engine for gated delta net recurrent state.
//
// Recurrence (llama.cpp gated_delta_net, non-KDA; decay BEFORE retrieval):
//   alpha_t = exp(g_t),  u_t = beta_t * (v_t - alpha_t * S_{t-1}^T k_t),  S_t = alpha_t S_{t-1} + k_t u_t^T,
//   o_t = scale * S_t^T q_t
// State layout matches the ggml op: per value head a [d_v rows][d_k] block (row c holds S[:, c]), heads contiguous.
//
// Each slot keeps a frozen FP32 base S_0 plus a ring of committed (log_alpha, k, u) factors:
//   S_p = exp(w_{p,-1}) S_0 + sum_{j<=p} exp(w_{p,j}) k_j u_j^T,   w_{p,j} = sum_{r=j+1}^{p} log_alpha_r <= 0
// verify() evaluates up to W draft tokens against S_0 + factors (one read of S_0, never written), accept(a) keeps
// the first a candidates in O(1) (no full-S snapshot copy), and fold() applies all len factors to S_0 in one
// rank-len pass once len >= m (deferred fold).
//
// Opt-in: LLAMA_GDN_KVBUFFER=1 (default 0), LLAMA_GDN_KVBUFFER_M in {4, 8, 16, 22, 32} (default 16).

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

bool     llama_gdn_kvbuffer_enabled();   // LLAMA_GDN_KVBUFFER=1
int      llama_gdn_kvbuffer_m_from_env(); // LLAMA_GDN_KVBUFFER_M, default 16, invalid values fall back to 16
struct ggml_tensor;
// Return false for unsupported graph nodes.
bool     llama_gdn_kvbuffer_cpu_hook(int ith, ggml_tensor * dst, void * ctx);
bool     llama_gdn_kvbuffer_has_avx512(); // runtime-dispatched SIMD path in use

struct llama_gdn_kvbuffer_dims {
    int   H_k   = 16;
    int   H_v   = 32;
    int   dk    = 128;
    int   dv    = 128;
    int   W     = 8;    // max verify width
    int   m     = 16;   // fold threshold
    float scale = 0.0f; // 0 -> 1/sqrt(dk)

    int    cap() const { return m - 1 + W; } // len <= m-1 before a verify, fold once len >= m after accept
    float  sc()  const;
    size_t state_floats() const { return (size_t) H_v * dk * dv; }
    size_t factor_floats() const { return (size_t) H_v + (size_t) H_k * dk + (size_t) H_v * dv; }
    size_t slot_bytes() const { return (state_floats() + (size_t) cap() * factor_floats()) * sizeof(float); }
};

// one token of one sequence: q,k [H_k][dk], v [H_v][dv], g (log alpha) and beta [H_v]
struct llama_gdn_kvbuffer_tok {
    const float * q;
    const float * k;
    const float * v;
    const float * g;
    const float * beta;
};

class llama_gdn_kvbuffer {
public:
    llama_gdn_kvbuffer(const llama_gdn_kvbuffer_dims & d, int n_slots);
    ~llama_gdn_kvbuffer();

    const llama_gdn_kvbuffer_dims & dims() const { return d; }
    int n_slots() const { return np; }

    // base state of a slot ([H_v][dv][dk]); writing it is only valid while len(slot) == 0
    float *       base(int s);
    const float * base(int s) const;

    int len (int s) const { return lens[s]; }
    int pend(int s) const { return pends[s]; }

    // verify n_tok <= W tokens against S_0 + committed factors; o: [n_tok][H_v][dv]. Writes candidates only.
    void verify(int s, const llama_gdn_kvbuffer_tok * tok, int n_tok, float * o);
    // keep candidates 0..a-1 (a in [0, pend]); O(1)
    void accept(int s, int a);
    // dense state S_len into out ([H_v][dv][dk]); S_0 untouched
    void materialize(int s, float * out, int prefix = -1) const;
    // S_0 <- S_len, len <- 0
    void fold(int s);
    bool maybe_fold(int s);

    void reset(int s) { lens[s] = 0; pends[s] = 0; } // drop factors, keep memory (base is rewritten by the caller)
    void clear(int s);
    void clear_all();
    void copy(int s_src, int s_dst);

    // byte-exact checkpoint of S_0 + committed factors (pending candidates dropped)
    void   save(int s, std::vector<uint8_t> & out) const;
    bool   load(int s, const uint8_t * data, size_t size);
    size_t save_size(int s) const;

    size_t pool_bytes() const { return (size_t) np * d.slot_bytes(); }
    uint64_t n_folds = 0;

private:
    llama_gdn_kvbuffer_dims d;
    int np;

    struct aligned_free { void operator()(float * p) const; };
    std::unique_ptr<float, aligned_free> mem; // [np][S_0 | la[cap][H_v] | k[cap][H_k][dk] | u[cap][H_v][dv]]
    size_t off_la = 0, off_k = 0, off_u = 0, slot_floats = 0;

    std::vector<int> lens;
    std::vector<int> pends;

    // scratch (verify is single-threaded per engine)
    std::vector<float> s0kq, w, gk, gq, ret, coef;

    float *       slot(int s)       { return mem.get() + (size_t) s * slot_floats; }
    const float * slot(int s) const { return mem.get() + (size_t) s * slot_floats; }
    float &       lg(int s, int j, int h)        { return slot(s)[off_la + (size_t) j * d.H_v + h]; }
    float         lg(int s, int j, int h)  const { return slot(s)[off_la + (size_t) j * d.H_v + h]; }
    float *       kf(int s, int j, int hk)       { return slot(s) + off_k + ((size_t) j * d.H_k + hk) * d.dk; }
    const float * kf(int s, int j, int hk) const { return slot(s) + off_k + ((size_t) j * d.H_k + hk) * d.dk; }
    float *       uf(int s, int j, int h)        { return slot(s) + off_u + ((size_t) j * d.H_v + h) * d.dv; }
    const float * uf(int s, int j, int h)  const { return slot(s) + off_u + ((size_t) j * d.H_v + h) * d.dv; }
};
