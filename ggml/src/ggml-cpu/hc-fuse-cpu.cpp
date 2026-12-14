// [C25-CPU-HC-FUSE] CPU port of the qwen4exp hyper-connection seam fusions (AK-ASM-H13b).
// Reuses the host-only C7R-hardened fixed-point planner in ../ggml-cuda/hc-fuse-plan.h and
// executes all 4 seam patterns (COMBINE, MIX_TAIL, RMS_GAMMA, SCALE_SILU) in parallel on CPU,
// eliding intermediate ops & threadpool barriers per Q38FN step. Default ON
// (GGML_CPU_HC_FUSE=0 disables). Handles both the split-weight qwen4exp graph and the merged
// hc_*_down_inject (#31028) / 2D [n_embd, hc] norm gamma graph.

#include "ggml-cpu-impl.h"
#include "ggml-lever-registry.h"
#include "ggml-cpu.h"
#include "vec.h"
#include "../ggml-cuda/hc-fuse-plan.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

static std::atomic<int>       g_cpu_hc_fuse_flag{-1};
static std::atomic<long long> g_cpu_hc_fuse_hits{0};
static std::atomic<long long> g_cpu_hc_fuse_barriers{0}; // node-internal barriers taken
static std::atomic<int>       g_cpu_hc_fuse_last_skips{0};
static std::atomic<long long> g_cpu_hc_fuse_unsafe{0};   // anchors dropped by rule 2, summed per graph compute

extern "C" void ggml_cpu_set_hc_fuse(int on) {
    g_cpu_hc_fuse_flag.store(on ? 1 : 0, std::memory_order_relaxed);
}

static bool ggml_cpu_hc_fuse_enabled(void) {
    int v = g_cpu_hc_fuse_flag.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_HC_FUSE");
        v = ((e == nullptr || e[0] == 0) ? 1 : (atoi(e) != 0)) && ggml_lever_enabled(GGML_LEVER_C3_HC_GDN_FUSE);
        if (v != 0) { ggml_lever_record_fire(GGML_LEVER_C3_HC_GDN_FUSE, 0); }
        g_cpu_hc_fuse_flag.store(v, std::memory_order_relaxed);
        if (v != 0 && getenv("GGML_CPU_HC_FUSE_VERBOSE") != nullptr && getenv("GGML_CPU_HC_FUSE_QUIET") == nullptr) {
            fprintf(stderr, "[hc-fuse-cpu] GGML_CPU_HC_FUSE enabled\n");
        }
    }
    return v != 0;
}

// merged down_inject: SCALE [E,T] -> VIEW [V<E,T] -> SILU, with SCALE elided and recomputed at the SILU anchor
static std::atomic<int> g_cpu_hc_fuse_merged_flag{-1};

extern "C" void ggml_cpu_set_hc_fuse_merged_scale_silu(int on) {
    g_cpu_hc_fuse_merged_flag.store(on ? 1 : 0, std::memory_order_relaxed);
}

static bool ggml_cpu_hc_fuse_merged_enabled(void) {
    int v = g_cpu_hc_fuse_merged_flag.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_HC_FUSE_MERGED_SCALE_SILU");
        v = (e == nullptr || e[0] == 0) ? 1 : (atoi(e) != 0);
        g_cpu_hc_fuse_merged_flag.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

extern "C" long long ggml_cpu_hc_fuse_count(void) {
    return g_cpu_hc_fuse_hits.load(std::memory_order_relaxed);
}

// test hooks
extern "C" long long ggml_cpu_hc_fuse_barrier_count(void) {
    return g_cpu_hc_fuse_barriers.load(std::memory_order_relaxed);
}

extern "C" int ggml_cpu_hc_fuse_last_skip_count(void) {
    return g_cpu_hc_fuse_last_skips.load(std::memory_order_relaxed);
}

extern "C" long long ggml_cpu_hc_fuse_unsafe_count(void) {
    return g_cpu_hc_fuse_unsafe.load(std::memory_order_relaxed);
}

namespace {

// COMBINE and MIX_TAIL may be handed a dst that reuses the memory of their own inputs.
enum hc_alias_mode {
    HC_ALIAS_NONE,    // every thread only overwrites elements it alone reads: no barrier
    HC_ALIAS_WEIGHTS, // COMBINE: dst overlaps inject: all threads read it, one barrier, then write
    HC_ALIAS_STAGE,   // general overlap: compute into scratch, barrier, copy
};

constexpr int64_t HC_COMBINE_MAX_W = 64;

// x is exactly one of the H streams [s*E, (s+1)*E) of dst, or the other way round
inline bool hc_stream_aligned(const void * inner, const void * outer, int64_t E, int64_t H) {
    const uintptr_t i = (uintptr_t) inner;
    const uintptr_t o = (uintptr_t) outer;
    const uintptr_t row = (uintptr_t) E * sizeof(float);
    return i >= o && (i - o) % row == 0 && (i - o) / row < (uintptr_t) H;
}

// Threads partition the (t, e) plane and own all H streams of their elements.
hc_alias_mode hc_alias(const ggml_tensor * dst, const ggml_cuda_hc_anchor & an) {
    using ggml_hc_plan_detail::overlaps;
    const int64_t E = dst->ne[0];
    const int64_t T = dst->ne[2];
    if (E <= 0 || T <= 0) {
        return HC_ALIAS_NONE;
    }
    if (an.kind == HC_FUSE_MIX_TAIL) {
        const int64_t H = ggml_nelements(an.a) / (E * T);
        if (H <= 0) {
            return HC_ALIAS_NONE;
        }
        for (const ggml_tensor * x : { an.a, an.b }) {
            if (overlaps(dst, x) && !(T == 1 && hc_stream_aligned(dst->data, x->data, E, H))) {
                return HC_ALIAS_STAGE;
            }
        }
        return HC_ALIAS_NONE;
    }
    if (an.kind == HC_FUSE_COMBINE) {
        const int64_t H = dst->ne[1];
        if (overlaps(dst, an.a) && dst->data != an.a->data) {
            return HC_ALIAS_STAGE;
        }
        if (overlaps(dst, an.b) && !(T == 1 && hc_stream_aligned(an.b->data, dst->data, E, H))) {
            return HC_ALIAS_STAGE;
        }
        if (overlaps(dst, an.c)) {
            return H * T <= HC_COMBINE_MAX_W ? HC_ALIAS_WEIGHTS : HC_ALIAS_STAGE;
        }
    }
    return HC_ALIAS_NONE;
}

// smallest row length for which splitting one RMS row across threads pays for the extra barrier
int64_t hc_rms_ksplit_min_e(void) {
    static const int64_t v = [] {
        const char * e = getenv("GGML_CPU_HC_RMS_KSPLIT_MIN_E");
        return (e == nullptr || e[0] == 0) ? (int64_t) 8192 : (int64_t) atoll(e);
    }();
    return v;
}

inline uint64_t hc_hash_mix(uint64_t h, uint64_t x) {
    h ^= x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

// Single linear pass over graph metadata + data addresses (covers C7R rule-2 overlap invariants).
uint64_t hc_graph_topology_hash(const ggml_cgraph * g) {
    uint64_t h = 0xcbf29ce484222325ULL;
    h = hc_hash_mix(h, (uint64_t) g->n_nodes);
    h = hc_hash_mix(h, (uint64_t) g->n_leafs);
    h = hc_hash_mix(h, (uint64_t) (uintptr_t) g->nodes);
    h = hc_hash_mix(h, (uint64_t) (uintptr_t) g->use_counts);
    for (int i = 0; i < g->n_nodes; ++i) {
        const ggml_tensor * n = g->nodes[i];
        uint64_t opp = 0;
        memcpy(&opp, n->op_params, sizeof(opp));
        const uint64_t meta =
            ((uint64_t) (uint32_t) n->op << 32) |
            ((uint64_t) (uint32_t) n->type << 16) |
            (uint64_t) (n->flags & GGML_TENSOR_FLAG_OUTPUT);
        h = hc_hash_mix(h, (uint64_t) (uintptr_t) n);
        h = hc_hash_mix(h, (uint64_t) (uintptr_t) n->data);
        h = hc_hash_mix(h, meta);
        h = hc_hash_mix(h, (uint64_t) n->ne[0] ^ ((uint64_t) n->ne[1] << 21) ^ ((uint64_t) n->ne[2] << 42));
        h = hc_hash_mix(h, (uint64_t) n->ne[3]);
        h = hc_hash_mix(h, (uint64_t) (uintptr_t) n->src[0]);
        h = hc_hash_mix(h, (uint64_t) (uintptr_t) n->src[1]);
        h = hc_hash_mix(h, opp);
    }
    return h;
}

struct ggml_cpu_hc_entry {
    struct AnchorSlot {
        const ggml_tensor * key = nullptr;
        int32_t             idx = -1;
    };

    const ggml_cgraph *              cgraph    = nullptr;
    struct ggml_tensor * const *     nodes_ptr = nullptr;
    int                              n_nodes   = 0;
    int                              n_leafs   = 0;
    uint64_t                         topo_hash = 0;
    int                              n_unsafe  = 0;
    bool                             valid     = false;

    std::vector<ggml_tensor *>       skip_nodes;
    std::vector<ggml_tensor *>       anchor_nodes;
    std::vector<ggml_cuda_hc_anchor> anchors;
    std::vector<AnchorSlot>          ht;
    size_t                           ht_mask   = 0;

    // per-chunk partial sums of the K-split RMS_GAMMA (written, barrier, read within one node)
    static constexpr int             MAX_PARTIALS = 1024;
    mutable double                   partials[MAX_PARTIALS];
    // staging for a MIX_TAIL or COMBINE whose dst reuses the memory of its own input
    mutable std::vector<float>       scratch;

    bool matches(const ggml_cgraph * g, uint64_t th) const {
        return valid && cgraph == g && nodes_ptr == g->nodes &&
               n_nodes == g->n_nodes && n_leafs == g->n_leafs && topo_hash == th;
    }

    void build_from_fast(
            const ggml_cgraph * g, uint64_t th, int n_unsafe_in,
            const std::vector<int> & skip_idxs,
            const std::vector<std::pair<int, ggml_cuda_hc_anchor>> & live_anchors) {
        cgraph    = g;
        nodes_ptr = g->nodes;
        n_nodes   = g->n_nodes;
        n_leafs   = g->n_leafs;
        topo_hash = th;
        n_unsafe  = n_unsafe_in;
        valid     = true;

        skip_nodes.clear();
        anchor_nodes.clear();
        anchors.clear();
        ht.clear();
        ht_mask = 0;

        if (live_anchors.empty()) {
            return;
        }

        skip_nodes.reserve(skip_idxs.size());
        for (int idx : skip_idxs) {
            skip_nodes.push_back(g->nodes[idx]);
        }

        const size_t na = live_anchors.size();
        anchor_nodes.reserve(na);
        anchors.reserve(na);
        size_t cap = 16;
        while (cap < na * 4) {
            cap <<= 1;
        }
        ht.assign(cap, AnchorSlot{nullptr, -1});
        ht_mask = cap - 1;

        for (const auto & kv : live_anchors) {
            ggml_tensor * node = g->nodes[kv.first];
            const int32_t idx = (int32_t) anchors.size();
            anchor_nodes.push_back(node);
            anchors.push_back(kv.second);
            if (hc_alias(node, kv.second) == HC_ALIAS_STAGE && scratch.size() < (size_t) ggml_nelements(node)) {
                scratch.resize((size_t) ggml_nelements(node));
            }
            size_t slot = (((uint64_t) (uintptr_t) node * 0x9e3779b97f4a7c15ULL) >> 32) & ht_mask;
            while (ht[slot].key != nullptr) {
                slot = (slot + 1) & ht_mask;
            }
            ht[slot] = AnchorSlot{node, idx};
        }
    }

    inline const ggml_cuda_hc_anchor * find_anchor(const ggml_tensor * dst) const {
        if (ht.empty()) {
            return nullptr;
        }
        size_t slot = (((uint64_t) (uintptr_t) dst * 0x9e3779b97f4a7c15ULL) >> 32) & ht_mask;
        for (;;) {
            const ggml_tensor * k = ht[slot].key;
            if (k == dst) {
                return &anchors[ht[slot].idx];
            }
            if (k == nullptr) {
                return nullptr;
            }
            slot = (slot + 1) & ht_mask;
        }
    }

    void arm_flags() const {
        for (ggml_tensor * t : skip_nodes) {
            t->flags |= GGML_CPU_TFLAG_HC_SKIP;
        }
        for (ggml_tensor * t : anchor_nodes) {
            t->flags |= GGML_CPU_TFLAG_HC_ANCHOR;
        }
    }

    void clear_flags() const {
        for (ggml_tensor * t : skip_nodes) {
            t->flags &= ~GGML_CPU_TFLAG_HC_SKIP;
        }
        for (ggml_tensor * t : anchor_nodes) {
            t->flags &= ~GGML_CPU_TFLAG_HC_ANCHOR;
        }
    }
};

// Wave11 HC_FUSE V2.2: zero-heap-allocation flat-array CPU planner (exact C7R rule-1/rule-2 semantics
// of hc-fuse-plan.h, but replaces std::unordered_map/set + per-anchor std::vector with flat reusable
// arrays + generation-stamped open-addressing hash table -> <0.08 ms on d64k per-token cache misses).
struct hc_fast_planner {
    struct PosSlot {
        const ggml_tensor * key = nullptr;
        int32_t             idx = -1;
        uint32_t            gen = 0;
    };
    struct FastAnchor {
        int                 dst_idx     = -1;
        int                 chain_start = 0;
        int                 n_chain     = 0;
        int                 chain[6]    = {};
        bool                alive       = false;
        ggml_cuda_hc_anchor an;
    };

    std::vector<PosSlot>                               pos_ht;
    size_t                                             pos_mask = 0;
    uint32_t                                           gen      = 0;
    std::vector<int>                                   uses;
    std::vector<uint8_t>                               skip;
    std::vector<const ggml_tensor *>                   side; // second output written by the anchor at this node
    std::vector<FastAnchor>                            f_anchors;
    std::vector<int>                                   out_skips;
    std::vector<std::pair<int, ggml_cuda_hc_anchor>>   out_anchors;

    inline int find_pos(const ggml_tensor * t) const {
        if (!t || pos_ht.empty()) return -1;
        size_t slot = (((uint64_t) (uintptr_t) t * 0x9e3779b97f4a7c15ULL) >> 32) & pos_mask;
        for (;;) {
            const PosSlot & s = pos_ht[slot];
            if (s.gen != gen) return -1;
            if (s.key == t) return s.idx;
            slot = (slot + 1) & pos_mask;
        }
    }

    inline bool inner(const ggml_cgraph * g, const ggml_tensor * t, int & out_idx) const {
        if (!t || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
        const int idx = find_pos(t);
        if (idx < 0 || uses[idx] != 1) return false;
        if (ggml_hc_plan_detail::global_uses(g, t) != 1) return false;
        out_idx = idx;
        return true;
    }

    // SILU(VIEW(SCALE(x), 0)): may the SCALE be deferred to the SILU node?
    bool merged_scale_ok(const ggml_cgraph * g, int i_silu, const ggml_tensor * v, int & i_s) const {
        using namespace ggml_hc_plan_detail;
        const ggml_tensor * dst = g->nodes[i_silu];
        const ggml_tensor * s   = v->view_src;
        const ggml_tensor * x   = s->src[0];
        float scale, bias;
        scale_params(s, scale, bias);
        i_s = find_pos(s);
        if (i_s < 0 || i_s >= i_silu || skip[i_s] || bias != 0.0f) return false;
        if (v->src[0] != s || v->view_offs != 0 || s->view_src || !f32c(s) || !f32c(x) || !ggml_are_same_shape(x, s)) return false;
        if (v->ne[0] >= s->ne[0] || v->ne[1] != s->ne[1] || v->nb[1] != s->nb[1] || s->ne[2] != 1 || s->ne[3] != 1) return false;
        if (!dst->data || !s->data || !x->data || v->data != s->data) return false;
        if (overlaps(dst, s) || overlaps(dst, x) || (s->data != x->data && overlaps(s, x))) return false;
        for (int j = i_s + 1; j < i_silu; ++j) {
            const ggml_tensor * w = g->nodes[j];
            if (is_noop(w)) continue;
            if (w->data && (overlaps(w, s) || overlaps(w, x))) return false;
            for (int k = 0; k < GGML_MAX_SRC; ++k) {
                const ggml_tensor * r = w->src[k];
                if (r && r->data && overlaps(r, s)) return false;
            }
        }
        return true;
    }

    void build(const ggml_cgraph * g, bool rms_enabled, bool merged_enabled, int & n_unsafe_out) {
        using namespace ggml_hc_plan_detail;
        out_skips.clear();
        out_anchors.clear();
        n_unsafe_out = 0;

        const int nn = g->n_nodes;
        if (nn <= 0) return;

        bool any_mean_d1 = false;
        for (int i = 0; i < nn; ++i) {
            if (g->nodes[i]->op == GGML_OP_MEAN_D1) {
                any_mean_d1 = true;
                break;
            }
        }
        if (!any_mean_d1) return;

        size_t need_cap = 64;
        while (need_cap < (size_t) nn * 2) need_cap <<= 1;
        if (pos_ht.size() < need_cap) {
            pos_ht.assign(need_cap, PosSlot{});
            pos_mask = need_cap - 1;
            gen = 1;
        } else {
            if (++gen == 0) {
                std::fill(pos_ht.begin(), pos_ht.end(), PosSlot{});
                gen = 1;
            }
        }

        uses.assign((size_t) nn, 0);
        skip.assign((size_t) nn, 0);
        side.assign((size_t) nn, nullptr);
        f_anchors.clear();

        for (int i = 0; i < nn; ++i) {
            const ggml_tensor * n = g->nodes[i];
            size_t slot = (((uint64_t) (uintptr_t) n * 0x9e3779b97f4a7c15ULL) >> 32) & pos_mask;
            while (pos_ht[slot].gen == gen && pos_ht[slot].key != n) {
                slot = (slot + 1) & pos_mask;
            }
            pos_ht[slot] = PosSlot{n, i, gen};
        }

        for (int i = 0; i < nn; ++i) {
            const ggml_tensor * n = g->nodes[i];
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (n->src[j]) {
                    const int idx = find_pos(n->src[j]);
                    if (idx >= 0) uses[idx]++;
                }
            }
        }

        auto add_anchor = [&](int dst_idx, const ggml_cuda_hc_anchor & an, const int * ch, int nch) {
            FastAnchor fa;
            fa.dst_idx = dst_idx;
            fa.an = an;
            fa.n_chain = nch;
            fa.alive = true;
            int cs = dst_idx;
            for (int k = 0; k < nch; ++k) {
                fa.chain[k] = ch[k];
                skip[ch[k]] = 1;
                if (ch[k] < cs) cs = ch[k];
            }
            fa.chain_start = cs;
            f_anchors.push_back(fa);
        };

        for (int i = 0; i < nn; ++i) {
            if (skip[i]) continue;
            const ggml_tensor * n = g->nodes[i];

            // 1) try_combine
            if (n->op == GGML_OP_ADD && f32c(n)) {
                bool matched = false;
                for (int ri = 0; ri < 2 && !matched; ++ri) {
                    const ggml_tensor * res = n->src[ri];
                    const ggml_tensor * m   = n->src[1 - ri];
                    int i_m = -1, i_rep = -1, i_wr = -1, i_s2 = -1, i_sg = -1, i_s1 = -1;
                    if (!m || m->op != GGML_OP_MUL || !inner(g, m, i_m) || !f32c(res) || !ggml_are_same_shape(res, n)) continue;
                    const ggml_tensor * rep = m->src[0];
                    const ggml_tensor * wr  = m->src[1];
                    if (!rep || rep->op != GGML_OP_REPEAT || !inner(g, rep, i_rep) || !is_reshape(wr) || !inner(g, wr, i_wr)) continue;
                    const ggml_tensor * s2 = wr->src[0];
                    if (!s2 || s2->op != GGML_OP_SCALE || !inner(g, s2, i_s2)) continue;
                    const ggml_tensor * sg = s2->src[0];
                    if (!is_unary(sg, GGML_UNARY_OP_SIGMOID) || !inner(g, sg, i_sg)) continue;
                    // optional inner SCALE: absent when the inject rows come pre-scaled (merged down_inject),
                    // then sg reads them directly (possibly a strided VIEW, which stays in the graph)
                    const ggml_tensor * s1 = sg->src[0];
                    if (!s1) continue;
                    const bool has_s1 = s1->op == GGML_OP_SCALE && inner(g, s1, i_s1);
                    const ggml_tensor * inj = has_s1 ? s1->src[0] : s1;
                    const ggml_tensor * bo  = rep->src[0];
                    const int64_t E = n->ne[0], H = n->ne[1], T = n->ne[2];
                    if (n->ne[3] != 1 || !inj || inj->type != GGML_TYPE_F32 || inj->nb[0] != sizeof(float)) continue;
                    if (!ggml_is_contiguous(inj) && (inj->ne[1] != T || inj->ne[2] != 1 || inj->ne[3] != 1)) continue;
                    if (!f32c(bo) || (has_s1 && !f32c(s1)) || !f32c(sg) || !f32c(s2)) continue;
                    if (ggml_nelements(inj) != H * T || ggml_nelements(bo) != E * T || bo->ne[0] != E || inj->ne[0] != H) continue;
                    if (H > HC_COMBINE_MAX_W) continue;
                    if (wr->ne[0] != 1 || wr->ne[1] != H || wr->ne[2] != T || !ggml_are_same_shape(rep, n)) continue;
                    ggml_cuda_hc_anchor an{HC_FUSE_COMBINE};
                    an.a = res; an.b = bo; an.c = inj;
                    if (has_s1) {
                        scale_params(s1, an.s1, an.b1);
                    }
                    scale_params(s2, an.s2, an.b2);
                    const int ch[6] = { i_m, i_rep, i_wr, i_s2, i_sg, i_s1 };
                    add_anchor(i, an, ch, has_s1 ? 6 : 5);
                    matched = true;
                }
                if (matched) continue;
            }

            // 2) try_mix_tail
            if (n->op == GGML_OP_MEAN_D1 && f32c(n) && n->ne[3] == 1) {
                const ggml_tensor * rg = n->src[0];
                int i_rg = -1, i_g = -1, i_sig = -1;
                if (is_reshape(rg) && inner(g, rg, i_rg) && ggml_is_contiguous(rg)) {
                    const ggml_tensor * gn = rg->src[0];
                    if (gn && gn->op == GGML_OP_MUL && inner(g, gn, i_g) && f32c(gn)) {
                        const ggml_tensor * xn  = gn->src[0];
                        const ggml_tensor * sig = gn->src[1];
                        if (is_unary(sig, GGML_UNARY_OP_SIGMOID) && inner(g, sig, i_sig) && f32c(sig) && f32c(xn)) {
                            const ggml_tensor * u = sig->src[0];
                            if (f32c(u) && ggml_are_same_shape(xn, gn) && ggml_are_same_shape(u, gn) &&
                                rg->ne[0] == n->ne[0] && rg->ne[2] == n->ne[2] &&
                                ggml_nelements(gn) == rg->ne[0] * rg->ne[1] * rg->ne[2]) {
                                ggml_cuda_hc_anchor an{HC_FUSE_MIX_TAIL};
                                an.a = xn; an.b = u;
                                const int ch[3] = { i_rg, i_g, i_sig };
                                add_anchor(i, an, ch, 3);
                                continue;
                            }
                        }
                    }
                }
            }

            // 3) try_rms_gamma
            if (rms_enabled && n->op == GGML_OP_MUL && f32c(n)) {
                bool matched = false;
                for (int ri = 0; ri < 2 && !matched; ++ri) {
                    const ggml_tensor * rs  = n->src[ri];
                    const ggml_tensor * gam = n->src[1 - ri];
                    int i_rs = -1, i_rms = -1;
                    // MUL(RMS_NORM(x)[E,H,T], gamma[E,H])
                    if (rs && rs->op == GGML_OP_RMS_NORM) {
                        const ggml_tensor * rms = rs;
                        if (!inner(g, rms, i_rms) || !f32c(rms) || !f32c(rms->src[0]) || !f32c(gam)) continue;
                        if (rms->ne[3] != 1 || !ggml_are_same_shape(rms, n) || !ggml_are_same_shape(rms->src[0], n)) continue;
                        if (gam->ne[0] != n->ne[0] || gam->ne[1] != n->ne[1] || gam->ne[2] != 1 || gam->ne[3] != 1) continue;
                        ggml_cuda_hc_anchor an{HC_FUSE_RMS_GAMMA};
                        an.b = gam; an.c = rms;
                        const int ch[1] = { i_rms };
                        add_anchor(i, an, ch, 1);
                        matched = true;
                        continue;
                    }
                    // MUL(RESHAPE(RMS_NORM(x)), gamma[hc*E])
                    if (!is_reshape(rs) || !inner(g, rs, i_rs) || !ggml_is_contiguous(rs)) continue;
                    const ggml_tensor * rms = rs->src[0];
                    if (!rms || rms->op != GGML_OP_RMS_NORM || !inner(g, rms, i_rms) || !f32c(rms) || !f32c(rms->src[0])) continue;
                    if (rms->ne[3] != 1 || !ggml_are_same_shape(rs, n)) continue;
                    if (!f32c(gam) || gam->ne[0] != n->ne[0] || ggml_nelements(gam) != n->ne[0]) continue;
                    if (n->ne[0] != rms->ne[0] * rms->ne[1] || ggml_nelements(rms) != ggml_nelements(n)) continue;
                    ggml_cuda_hc_anchor an{HC_FUSE_RMS_GAMMA};
                    an.b = gam; an.c = rms;
                    const int ch[2] = { i_rs, i_rms };
                    add_anchor(i, an, ch, 2);
                    matched = true;
                }
                if (matched) continue;
            }

            // 4) try_scale_silu
            if (is_unary(n, GGML_UNARY_OP_SILU) && f32c(n)) {
                const ggml_tensor * s = n->src[0];
                int i_s = -1;
                if (s && s->op == GGML_OP_SCALE && inner(g, s, i_s) && f32c(s) && f32c(s->src[0]) &&
                    ggml_nelements(s->src[0]) == ggml_nelements(n)) {
                    ggml_cuda_hc_anchor an{HC_FUSE_SCALE_SILU};
                    an.a = s->src[0];
                    scale_params(s, an.s1, an.b1);
                    const int ch[1] = { i_s };
                    add_anchor(i, an, ch, 1);
                } else if (s && s->op == GGML_OP_VIEW && s->view_src && s->view_src->op == GGML_OP_SCALE &&
                           s->type == GGML_TYPE_F32 && s->nb[0] == sizeof(float) && ggml_are_same_shape(s, n) &&
                           n->ne[2] == 1 && n->ne[3] == 1) {
                    // merged down_inject: the SCALE also feeds *inject
                    ggml_cuda_hc_anchor an{HC_FUSE_SCALE_SILU};
                    int i_sc = -1;
                    if (merged_enabled && merged_scale_ok(g, i, s, i_sc)) {
                        // elide SCALE; the anchor writes all of its rows (an.c) besides SILU's dst
                        an.a = s->view_src->src[0];
                        an.c = s->view_src;
                        scale_params(s->view_src, an.s1, an.b1);
                        side[i] = s->view_src;
                        const int ch[1] = { i_sc };
                        add_anchor(i, an, ch, 1);
                    } else {
                        // SCALE runs on its own; SILU only, nothing elided
                        an.a = s;
                        add_anchor(i, an, nullptr, 0);
                    }
                }
            }
        }

        // Sanity guard: an anchor must never also be elided
        for (const FastAnchor & fa : f_anchors) {
            if (skip[fa.dst_idx]) {
                return;
            }
        }

        // Rule-2 fixed-point safety check (f_anchors is already sorted by dst_idx!)
        const bool verbose = getenv("GGML_CPU_HC_FUSE_VERBOSE") != nullptr && getenv("GGML_CPU_HC_FUSE_QUIET") == nullptr;
        auto is_safe = [&](const FastAnchor & fa) -> bool {
            const ggml_tensor * dst = g->nodes[fa.dst_idx];
            if (!dst->data) return false;
            const ggml_cuda_hc_anchor & an = fa.an;
            const ggml_tensor * ins[3] = { an.a, an.b, 
                an.kind == HC_FUSE_RMS_GAMMA ? an.c->src[0] : an.kind == HC_FUSE_SCALE_SILU ? nullptr /* an.c is an output */ : an.c };
            const ggml_tensor * same_index_ok =
                an.kind == HC_FUSE_SCALE_SILU ? an.a :
                an.kind == HC_FUSE_RMS_GAMMA  ? an.c->src[0] : nullptr;
            for (const ggml_tensor * x : ins) {
                if (!x) continue;
                if (!x->data) return false;
                // MIX_TAIL and COMBINE may overlap dst: hc_alias() orders their reads before conflicting writes
                if (an.kind != HC_FUSE_MIX_TAIL && an.kind != HC_FUSE_COMBINE && overlaps(dst, x) &&
                    !(x == same_index_ok && dst->data == x->data && ggml_nbytes(dst) == ggml_nbytes(x))) {
                    if (verbose) {
                        fprintf(stderr, "[hc-fuse-cpu] drop kind=%d node=%d: dst overlaps input %s\n", (int) an.kind, fa.dst_idx, x->name);
                    }
                    return false;
                }
                const ggml_tensor * r = root_of(x);
                const int ip = find_pos(r);
                const int i0 = std::max(fa.chain_start + 1, ip < 0 ? 0 : ip + 1);
                for (int i = i0; i < fa.dst_idx; ++i) {
                    if (skip[i]) continue;
                    if (side[i] && side[i] != r && overlaps(side[i], x)) return false;
                    const ggml_tensor * w = g->nodes[i];
                    if (w == r || is_noop(w) || !w->data) continue;
                    if (overlaps(w, x)) {
                        if (verbose) {
                            fprintf(stderr, "[hc-fuse-cpu] drop kind=%d node=%d: node %d (%s) overwrites input %s\n",
                                    (int) an.kind, fa.dst_idx, i, ggml_op_name(w->op), x->name);
                        }
                        return false;
                    }
                }
            }
            return true;
        };

        for (bool changed = true; changed;) {
            changed = false;
            for (FastAnchor & fa : f_anchors) {
                if (!fa.alive) continue;
                if (is_safe(fa)) continue;
                for (int k = 0; k < fa.n_chain; ++k) {
                    skip[fa.chain[k]] = 0;
                }
                fa.alive = false;
                side[fa.dst_idx] = nullptr;
                n_unsafe_out++;
                changed = true;
            }
        }

        out_anchors.reserve(f_anchors.size());
        for (const FastAnchor & fa : f_anchors) {
            if (!fa.alive) continue;
            out_anchors.emplace_back(fa.dst_idx, fa.an);
            for (int k = 0; k < fa.n_chain; ++k) {
                out_skips.push_back(fa.chain[k]);
            }
        }
    }
};

struct ggml_cpu_hc_cache {
    static constexpr int MAX_ENTRIES = 8;
    ggml_cpu_hc_entry   entries[MAX_ENTRIES];
    uint64_t            last_use[MAX_ENTRIES]    = {};
    int                 active_refs[MAX_ENTRIES] = {};
    uint64_t            tick = 0;
    hc_fast_planner     planner;
};

// Wave10/11 HC_FUSE V2.2: process-wide 8-entry LRU plan cache + zero-alloc flat-array planner
// so both disposable threadpools (llama-server) AND per-token rebuilt graphs (d64k) stay <0.08 ms.
static std::mutex        g_hc_cache_mu;
static ggml_cpu_hc_cache g_hc_cache;

} // namespace

extern "C" void ggml_cpu_hc_fuse_setup(void ** plan_slot, struct ggml_cgraph * g) {
    if (!plan_slot || !g) {
        return;
    }
    *plan_slot = nullptr;
    if (!ggml_cpu_hc_fuse_enabled()) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_hc_cache_mu);
    auto * cache = &g_hc_cache;

    const bool     merged = ggml_cpu_hc_fuse_merged_enabled();
    const uint64_t th     = hc_hash_mix(hc_graph_topology_hash(g), merged);
    int hit_idx = -1;
    for (int i = 0; i < ggml_cpu_hc_cache::MAX_ENTRIES; ++i) {
        if (cache->entries[i].matches(g, th)) {
            hit_idx = i;
            break;
        }
    }
    if (hit_idx < 0) {
        int victim = -1;
        for (int i = 0; i < ggml_cpu_hc_cache::MAX_ENTRIES; ++i) {
            if (cache->active_refs[i] > 0) continue;
            if (!cache->entries[i].valid) { victim = i; break; }
            if (victim < 0 || cache->last_use[i] < cache->last_use[victim]) {
                victim = i;
            }
        }
        if (victim < 0) {
            return; // all 8 slots actively executing concurrently; run unfused safely
        }
        hit_idx = victim;
        int n_unsafe = 0;
        cache->planner.build(g, /*rms_enabled=*/true, merged, n_unsafe);
        cache->entries[hit_idx].build_from_fast(g, th, n_unsafe, cache->planner.out_skips, cache->planner.out_anchors);
    }
    cache->last_use[hit_idx] = ++cache->tick;
    ggml_cpu_hc_entry * entry = &cache->entries[hit_idx];
    g_cpu_hc_fuse_unsafe.fetch_add(entry->n_unsafe, std::memory_order_relaxed);
    g_cpu_hc_fuse_last_skips.store((int) entry->skip_nodes.size(), std::memory_order_relaxed);
    if (entry->anchor_nodes.empty()) {
        return;
    }
    cache->active_refs[hit_idx]++;
    entry->arm_flags();
    *plan_slot = entry;

    static std::atomic<int> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) == 0 && getenv("GGML_CPU_HC_FUSE_VERBOSE") != nullptr && getenv("GGML_CPU_HC_FUSE_QUIET") == nullptr) {
        fprintf(stderr, "[hc-fuse-cpu] engaged: %zu anchors, %zu elided ops (unsafe_dropped=%d)\n",
                entry->anchor_nodes.size(), entry->skip_nodes.size(), entry->n_unsafe);
    }
}

extern "C" void ggml_cpu_hc_fuse_teardown(void * plan_ptr) {
    if (!plan_ptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_hc_cache_mu);
    auto * entry = static_cast<ggml_cpu_hc_entry *>(plan_ptr);
    entry->clear_flags();
    const ptrdiff_t idx = entry - g_hc_cache.entries;
    if (idx >= 0 && idx < ggml_cpu_hc_cache::MAX_ENTRIES && g_hc_cache.active_refs[idx] > 0) {
        g_hc_cache.active_refs[idx]--;
    }
}

extern "C" void ggml_cpu_hc_fuse_free(void * plan_ptr) {
    // Entries are owned by process-wide LRU cache g_hc_cache; plan_ptr is non-owning.
    (void) plan_ptr;
}

extern "C"
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
void ggml_cpu_hc_fuse_run(
        const struct ggml_compute_params * params,
        struct ggml_tensor * dst,
        const void * plan_ptr) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    GGML_ASSERT(plan_ptr != nullptr);
    const auto * entry = static_cast<const ggml_cpu_hc_entry *>(plan_ptr);
    const ggml_cuda_hc_anchor * an_ptr = entry->find_anchor(dst);
    GGML_ASSERT(an_ptr != nullptr);
    const ggml_cuda_hc_anchor & an = *an_ptr;

    const int ith = params->ith;
    const int nth = params->nth;

    auto node_barrier = [&]() {
        if (ith == 0) {
            g_cpu_hc_fuse_barriers.fetch_add(1, std::memory_order_relaxed);
        }
        ggml_barrier(params->threadpool);
    };

    switch (an.kind) {
        case HC_FUSE_COMBINE: {
            const int64_t E = dst->ne[0];
            const int64_t H = dst->ne[1];
            const int64_t T = dst->ne[2];
            if (E <= 0 || H <= 0 || T <= 0) {
                break;
            }
            // Split the (t, e) plane, not the output: a thread owns all H streams of its elements, so bo[e] is
            // loaded once and may live in any stream of dst (T == 1). 16-float bounds avoid false sharing.
            const int64_t N   = E * T;
            const int64_t n16 = (N + 15) / 16;
            const int64_t i0  = std::min<int64_t>(N, ((n16 * ith) / nth) * 16);
            const int64_t i1  = std::min<int64_t>(N, ((n16 * (ith + 1)) / nth) * 16);

            const float * res = (const float *) an.a->data;
            const float * bo  = (const float *) an.b->data;
            const float * inj = (const float *) an.c->data;

            const hc_alias_mode mode = hc_alias(dst, an);
            float * out = mode == HC_ALIAS_STAGE ? entry->scratch.data() : (float *) dst->data;

            const bool   inj_cont = ggml_is_contiguous(an.c);
            const size_t inj_nb1  = an.c->nb[1];

            auto weights = [&](int64_t t, float * dw) {
                for (int64_t h = 0; h < H; ++h) {
                    const float * inj_p = inj_cont ? inj + t * H + h
                        : (const float *) ((const char *) inj + t * inj_nb1) + h;
                    float u = 0.0f;
                    if (an.b1 != 0.0f) {
                        ggml_vec_mad1_f32(1, &u, inj_p, an.s1, an.b1);
                    } else {
                        u = *inj_p * an.s1;
                    }
                    const float sg = 1.0f / (1.0f + expf(-u));
                    float w = 0.0f;
                    if (an.b2 != 0.0f) {
                        ggml_vec_mad1_f32(1, &w, &sg, an.s2, an.b2);
                    } else {
                        w = sg * an.s2;
                    }
                    dw[h] = w;
                }
            };

            float wbuf[HC_COMBINE_MAX_W];
            if (mode == HC_ALIAS_WEIGHTS) {
                // every thread has read inject before any thread overwrites it
                for (int64_t t = 0; t < T; ++t) {
                    weights(t, wbuf + t * H);
                }
                node_barrier();
            }

            int64_t pos = i0;
            while (pos < i1) {
                const int64_t t   = pos / E;
                const int64_t e0  = pos - t * E;
                const int64_t len = std::min<int64_t>(E - e0, i1 - pos);

                const float * w = wbuf + t * H;
                if (mode != HC_ALIAS_WEIGHTS) {
                    weights(t, wbuf);
                    w = wbuf;
                }

                const float * r_p = res + t * H * E + e0;
                const float * b_p = bo  + t * E + e0;
                float       * o_p = out + t * H * E + e0;
                int64_t j = 0;
#if defined(__AVX512F__)
                if (!params->use_ref) {
                    for (; j + 15 < len; j += 16) {
                        const __m512 vb = _mm512_loadu_ps(b_p + j);
                        for (int64_t h = 0; h < H; ++h) {
                            const __m512 prod = _mm512_mul_ps(vb, _mm512_set1_ps(w[h]));
                            _mm512_storeu_ps(o_p + h * E + j, _mm512_add_ps(_mm512_loadu_ps(r_p + h * E + j), prod));
                        }
                    }
                }
#endif
                for (; j < len; ++j) {
                    const float b = b_p[j];
                    for (int64_t h = 0; h < H; ++h) {
                        const float prod = b * w[h];
                        o_p[h * E + j] = r_p[h * E + j] + prod;
                    }
                }
                pos += len;
            }
            if (mode == HC_ALIAS_STAGE) {
                node_barrier();
                for (int64_t row = 0; row < H * T; ++row) {
                    const int64_t t  = row / H;
                    const int64_t k0 = std::max<int64_t>(i0, t * E);
                    const int64_t k1 = std::min<int64_t>(i1, (t + 1) * E);
                    if (k0 < k1) {
                        const int64_t off = row * E + (k0 - t * E);
                        memcpy((float *) dst->data + off, out + off, (size_t) (k1 - k0) * sizeof(float));
                    }
                }
            }
        } break;

        case HC_FUSE_MIX_TAIL: {
            const int64_t E = dst->ne[0];
            const int64_t T = dst->ne[2];
            if (E <= 0 || T <= 0) {
                break;
            }
            const int64_t H = ggml_nelements(an.a) / (E * T);
            if (H <= 0) {
                break;
            }
            const int64_t N = E * T;
            const int64_t n16 = (N + 15) / 16;
            const int64_t i0 = std::min<int64_t>(N, ((n16 * ith) / nth) * 16);
            const int64_t i1 = std::min<int64_t>(N, ((n16 * (ith + 1)) / nth) * 16);

            const float * xn  = (const float *) an.a->data;
            const float * u   = (const float *) an.b->data;
            const bool    staged = hc_alias(dst, an) == HC_ALIAS_STAGE;
            float       * out    = staged ? entry->scratch.data() : (float *) dst->data;
            const float   hf     = (float) H;

            constexpr int64_t TILE = 256;
            alignas(64) float acc[TILE];

            int64_t pos = i0;
            while (pos < i1) {
                const int64_t t   = pos / E;
                const int64_t e0  = pos - t * E;
                const int64_t len = std::min<int64_t>({ TILE, E - e0, i1 - pos });

                memset(acc, 0, (size_t) len * sizeof(float));
                for (int64_t h = 0; h < H; ++h) {
                    const int64_t off = (t * H + h) * E + e0;
                    const float * u_p = u + off;
                    const float * x_p = xn + off;
                    int64_t j = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                    if (!params->use_ref) {
                        for (; j + 15 < len; j += 16) {
                            const __m512 vu   = _mm512_loadu_ps(u_p + j);
                            const __m512 vx   = _mm512_loadu_ps(x_p + j);
                            const __m512 vsg  = ggml_v_sigmoid(vu);
                            const __m512 vacc = _mm512_load_ps(acc + j);
                            _mm512_store_ps(acc + j, _mm512_add_ps(vacc, _mm512_mul_ps(vx, vsg)));
                        }
                    }
#elif defined(__AVX2__) && defined(__FMA__)
                    if (!params->use_ref) {
                        for (; j + 7 < len; j += 8) {
                            const __m256 vu   = _mm256_loadu_ps(u_p + j);
                            const __m256 vx   = _mm256_loadu_ps(x_p + j);
                            const __m256 vsg  = ggml_v_sigmoid(vu);
                            const __m256 vacc = _mm256_load_ps(acc + j);
                            _mm256_store_ps(acc + j, _mm256_add_ps(vacc, _mm256_mul_ps(vx, vsg)));
                        }
                    }
#endif
                    for (; j < len; ++j) {
                        const float sg   = 1.0f / (1.0f + expf(-u_p[j]));
                        const float prod = x_p[j] * sg;
                        acc[j] = acc[j] + prod;
                    }
                }
                float * o_p = out + pos;
                int64_t j = 0;
#if defined(__AVX512F__)
                if (!params->use_ref) {
                    const __m512 vhf = _mm512_set1_ps(hf);
                    for (; j + 15 < len; j += 16) {
                        _mm512_storeu_ps(o_p + j, _mm512_div_ps(_mm512_load_ps(acc + j), vhf));
                    }
                }
#endif
                for (; j < len; ++j) {
                    o_p[j] = acc[j] / hf;
                }
                pos += len;
            }
            if (staged) {
                node_barrier();
                memcpy((float *) dst->data + i0, out + i0, (size_t) (i1 - i0) * sizeof(float));
            }
        } break;

        case HC_FUSE_RMS_GAMMA: {
            const ggml_tensor * rms = an.c;
            const ggml_tensor * x_t = rms->src[0];
            const int64_t E  = rms->ne[0];
            const int64_t H  = rms->ne[1];
            const int64_t T  = rms->ne[2];
            if (E <= 0 || H <= 0 || T <= 0) {
                break;
            }
            const int64_t nr = H * T;

            float eps = 0.0f;
            memcpy(&eps, rms->op_params, sizeof(float));

            const float * x   = (const float *) x_t->data;
            const float * gam = (const float *) an.b->data;
            float       * out = (float *)       dst->data;

#if defined(__AVX512F__)
            // Long rows, fewer than threads: split every row into k_splits chunks (costs one barrier).
            const int64_t k_splits = nr > 0 ? (nth + nr - 1) / nr : 1;
            const int64_t n_tasks  = nr * k_splits;
            if (!params->use_ref && nr > 0 && nr < nth && E >= hc_rms_ksplit_min_e() && n_tasks <= ggml_cpu_hc_entry::MAX_PARTIALS) {
                double * partials = entry->partials;
                const int64_t j0 = (n_tasks * ith) / nth;
                const int64_t j1 = (n_tasks * (ith + 1)) / nth;
                // 16-float aligned chunk bounds
                auto bound = [&](int64_t ks) { return ks == k_splits ? E : ((E * ks) / k_splits) & ~(int64_t) 15; };
                for (int64_t task = j0; task < j1; ++task) {
                    const float * xr = x + (task / k_splits) * E;
                    const int64_t k1 = bound(task % k_splits + 1);

                    __m512d vsum0 = _mm512_setzero_pd();
                    __m512d vsum1 = _mm512_setzero_pd();
                    int64_t k = bound(task % k_splits);
                    for (; k + 15 < k1; k += 16) {
                        const __m512d d0 = _mm512_cvtps_pd(_mm256_loadu_ps(xr + k));
                        const __m512d d1 = _mm512_cvtps_pd(_mm256_loadu_ps(xr + k + 8));
                        vsum0 = _mm512_fmadd_pd(d0, d0, vsum0);
                        vsum1 = _mm512_fmadd_pd(d1, d1, vsum1);
                    }
                    double sum_local = _mm512_reduce_add_pd(_mm512_add_pd(vsum0, vsum1));
                    for (; k < k1; ++k) {
                        sum_local += (double) xr[k] * (double) xr[k];
                    }
                    partials[task] = sum_local;
                }
                node_barrier();
                for (int64_t task = j0; task < j1; ++task) {
                    const int64_t r  = task / k_splits;
                    const float * xr = x   + r * E;
                    const float * gr = gam + (r % H) * E;
                    float       * yr = out + r * E;

                    double sum = 0.0;
                    for (int64_t k = 0; k < k_splits; ++k) {
                        sum += partials[r * k_splits + k];
                    }
                    const float mean  = (float) (sum / E);
                    const float scale = 1.0f / sqrtf(mean + eps);
                    const __m512 vscale = _mm512_set1_ps(scale);

                    const int64_t k1 = bound(task % k_splits + 1);
                    int64_t k = bound(task % k_splits);
                    for (; k + 15 < k1; k += 16) {
                        const __m512 vx = _mm512_loadu_ps(xr + k);
                        const __m512 vg = _mm512_loadu_ps(gr + k);
                        _mm512_storeu_ps(yr + k, _mm512_mul_ps(_mm512_mul_ps(vx, vscale), vg));
                    }
                    for (; k < k1; ++k) {
                        yr[k] = (xr[k] * scale) * gr[k];
                    }
                }
                break;
            }
#endif
            // whole rows, no barrier
            for (int64_t r = ith; r < nr; r += nth) {
                const int64_t h   = r % H;
                const float * xr  = x   + r * E;
                const float * gr  = gam + h * E;
                float       * yr  = out + r * E;

                ggml_float sum = 0.0;
                int64_t e = 0;
#if defined(__AVX512F__)
                if (!params->use_ref) {
                    __m512d vsum0 = _mm512_setzero_pd();
                    __m512d vsum1 = _mm512_setzero_pd();
                    for (; e + 15 < E; e += 16) {
                        const __m512d d0 = _mm512_cvtps_pd(_mm256_loadu_ps(xr + e));
                        const __m512d d1 = _mm512_cvtps_pd(_mm256_loadu_ps(xr + e + 8));
                        vsum0 = _mm512_fmadd_pd(d0, d0, vsum0);
                        vsum1 = _mm512_fmadd_pd(d1, d1, vsum1);
                    }
                    sum = _mm512_reduce_add_pd(_mm512_add_pd(vsum0, vsum1));
                } else
#endif
                {
                    double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0, sum3 = 0.0;
                    double sum4 = 0.0, sum5 = 0.0, sum6 = 0.0, sum7 = 0.0;
                    for (; e + 7 < E; e += 8) {
                        sum0 += (double) (xr[e + 0] * xr[e + 0]);
                        sum1 += (double) (xr[e + 1] * xr[e + 1]);
                        sum2 += (double) (xr[e + 2] * xr[e + 2]);
                        sum3 += (double) (xr[e + 3] * xr[e + 3]);
                        sum4 += (double) (xr[e + 4] * xr[e + 4]);
                        sum5 += (double) (xr[e + 5] * xr[e + 5]);
                        sum6 += (double) (xr[e + 6] * xr[e + 6]);
                        sum7 += (double) (xr[e + 7] * xr[e + 7]);
                    }
                    sum = sum0;
                    sum += sum1; sum += sum2; sum += sum3;
                    sum += sum4; sum += sum5; sum += sum6; sum += sum7;
                }
                for (; e < E; ++e) {
                    sum += (ggml_float) (xr[e] * xr[e]);
                }
                const float mean  = (float) (sum / E);
                const float scale = 1.0f / sqrtf(mean + eps);
                int64_t j = 0;
#if defined(__AVX512F__)
                if (!params->use_ref) {
                    const __m512 vscale = _mm512_set1_ps(scale);
                    for (; j + 15 < E; j += 16) {
                        const __m512 vx = _mm512_loadu_ps(xr + j);
                        const __m512 vg = _mm512_loadu_ps(gr + j);
                        _mm512_storeu_ps(yr + j, _mm512_mul_ps(_mm512_mul_ps(vx, vscale), vg));
                    }
                }
#endif
                for (; j < E; ++j) {
                    yr[j] = (xr[j] * scale) * gr[j];
                }
            }
        } break;

        case HC_FUSE_SCALE_SILU: {
            if (an.c != nullptr) {
                // merged: SCALE [E, T] into its own buffer, then SILU of the [V, T] prefix into dst.
                // Work unit = one 16-float block of one row: threads read back only what they wrote, and the
                // SIMD/tail split is the same as for the unfused per-row kernels.
                const int64_t E     = an.c->ne[0];
                const int64_t V     = dst->ne[0];
                const int64_t T     = dst->ne[1];
                const int64_t nblk  = (E + 15) / 16;
                const int64_t units = nblk * T;
                const bool    solo  = E * T <= 1024;
                const int64_t u0    = solo ? 0                     : (units * ith) / nth;
                const int64_t u1    = solo ? (ith == 0 ? units : 0) : (units * (ith + 1)) / nth;
                for (int64_t u = u0; u < u1; ++u) {
                    const int64_t row = u / nblk;
                    const int64_t k   = (u % nblk) * 16;
                    const int     len = (int) std::min<int64_t>(16, E - k);
                    const float * x_p = (const float *) ((const char *) an.a->data + row * an.a->nb[1]) + k;
                    float       * s_p = (float *) ((char *) an.c->data + row * an.c->nb[1]) + k;
                    if (s_p != x_p) {
                        memcpy(s_p, x_p, (size_t) len * sizeof(float));
                    }
                    ggml_vec_scale_f32(len, s_p, an.s1);
                    if (k < V) {
                        ggml_vec_silu_f32((int) std::min<int64_t>(len, V - k),
                                (float *) ((char *) dst->data + row * dst->nb[1]) + k, s_p);
                    }
                }
                break;
            }
            const int64_t N  = ggml_nelements(dst);
            int64_t i0, i1;
            if (N <= 1024) {
                // Keep tiny [320, 1] HC bottleneck in core 0 L1d (avoids 20-CCD dirty line scatter)
                if (ith != 0) break;
                i0 = 0;
                i1 = N;
            } else {
                const int64_t n16 = (N + 15) / 16;
                i0 = std::min<int64_t>(N, ((n16 * ith) / nth) * 16);
                i1 = std::min<int64_t>(N, ((n16 * (ith + 1)) / nth) * 16);
            }

            const float * x   = (const float *) an.a->data;
            float       * out = (float *)       dst->data;

            constexpr int64_t TILE = 256;
            alignas(64) float tmp[TILE];
            // x may be a strided VIEW [ne0, T]: never let a tile cross a row then
            const bool    x_cont = ggml_is_contiguous(an.a);
            const int64_t ne0    = x_cont ? N : an.a->ne[0];
            for (int64_t pos = i0, len = 0; pos < i1; pos += len) {
                const int64_t row = pos / ne0;
                len = std::min<int64_t>({ TILE, i1 - pos, ne0 - (pos - row * ne0) });
                const float * x_p = x_cont ? x + pos
                    : (const float *) ((const char *) x + row * an.a->nb[1]) + (pos - row * ne0);
                if (an.b1 != 0.0f) {
                    ggml_vec_mad1_f32((int) len, tmp, x_p, an.s1, an.b1);
                } else {
                    int64_t j = 0;
#if defined(__AVX512F__)
                    if (!params->use_ref) {
                        const __m512 vs1 = _mm512_set1_ps(an.s1);
                        for (; j + 15 < len; j += 16) {
                            _mm512_store_ps(tmp + j, _mm512_mul_ps(_mm512_loadu_ps(x_p + j), vs1));
                        }
                    }
#endif
                    for (; j < len; ++j) {
                        tmp[j] = x_p[j] * an.s1;
                    }
                }
                ggml_vec_silu_f32((int) len, out + pos, tmp);
            }
        } break;
    }

    if (ith == 0) {
        g_cpu_hc_fuse_hits.fetch_add(1, std::memory_order_relaxed);
    }
}
