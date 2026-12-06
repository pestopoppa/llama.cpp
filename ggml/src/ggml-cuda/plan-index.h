#pragma once

// Wave 32B-2: flat per-graph index shared by the host fusion planners (qwen4-hc-fuse-plan.h, qwen4-tail-fuse.cu,
// inkling2-fuse-plan.h), plus the node-recycling allocator of their plan containers. It replaces per-call
// std::unordered_map<tensor, ...> contexts (position / use count / consumer list) that cost a malloc/free per graph node
// and per consumer list on every planned graph.
//
// Only NODES of the graph are indexed: pos(t) is -1 for leafs, weights and nodes of other splits. slots[] maps a tensor
// to its node position by linear probing, and a hit is always confirmed with nodes[pos] == t, so the result never
// depends on the quality of the home slot:
//   - direct: the nodes of a model graph live in one ggml_context, so (t - lowest node) >> 8 is a distinct slot per
//     tensor (sizeof(ggml_tensor) >= 256) and everything outside the node address range is rejected by one compare;
//   - hashed: fallback when the node addresses are too spread out for a table proportional to n_nodes.
// The index carries nothing over between builds except buffer capacity: tensor addresses are recycled between graphs, so
// caching it by pointer would be unsound.

#include "ggml.h"
#include "../ggml-impl.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <new>
#include <unordered_map>
#include <utility>
#include <vector>

struct ggml_plan_index {
    struct info {
        int32_t uses;        // src references from this graph's nodes, self references (ggml_cast) included
        int32_t self_uses;   // ... of which self references
        int32_t head, tail;  // its non-self references in graph order (edges[])
        int32_t mark;        // planner scratch, 0 after build()
        int32_t count;       // planner scratch, 0 after build()
    };
    struct edge {
        int32_t node;
        int32_t next;
    };

    const ggml_cgraph * graph = nullptr;
    std::vector<info>   infos;  // by node position
    std::vector<edge>   edges;

    // node position of t in this graph, -1 if it is not one of its nodes
    int pos(const ggml_tensor * t) const {
        const uintptr_t d = (uintptr_t) t - lo;
        if (d > range) return -1;
        for (size_t h = home(d);; h = (h + 1) & mask) {
            const int32_t p = slots[h];
            if (p < 0 || graph->nodes[p] == t) return p;
        }
    }

    const info * get(const ggml_tensor * t) const {
        const int p = pos(t);
        return p < 0 ? nullptr : &infos[p];
    }

    // with_edges: also record the consumer lists
    void build(const ggml_cgraph * g, bool with_edges) {
        graph = g;
        const int n_nodes = g->n_nodes;
        index_nodes();
        infos.assign((size_t) n_nodes + 1, info{ 0, 0, -1, -1, 0, 0 });  // + 1: write-only sink for srcs that are not nodes
        edges.clear();
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * n = g->nodes[i];
            if (!n) continue;
            // almost every node has at most two srcs, but whether src[1] is null / a weight / a node is unpredictable:
            // count the first two without branching on it
            add_use(n, n->src[0], i, with_edges);
            add_use(n, n->src[1], i, with_edges);
            uintptr_t more = 0;
            for (int j = 2; j < GGML_MAX_SRC; ++j) more |= (uintptr_t) n->src[j];
            if (more) {
                for (int j = 2; j < GGML_MAX_SRC; ++j) {
                    if (n->src[j]) add_use(n, n->src[j], i, with_edges);
                }
            }
        }
    }

    // one index per thread: planners run one after the other, never nested
    static ggml_plan_index & scratch() {
        static thread_local ggml_plan_index idx;
        return idx;
    }

private:
    std::vector<int32_t> slots;
    uintptr_t lo     = 0;
    uintptr_t range  = 0;
    size_t    mask   = 0;
    int       shift  = 0;
    bool      direct = true;

    void add_use(const ggml_tensor * n, const ggml_tensor * s, int i, bool with_edges) {
        const int p    = direct ? pos_direct(s) : pos(s);
        const int self = s == n;
        info & e = infos[p < 0 ? graph->n_nodes : p];
        e.uses++;
        e.self_uses += self;
        if (with_edges && p >= 0 && !self) {
            const int32_t k = (int32_t) edges.size();
            edges.push_back({ i, -1 });
            if (e.head < 0) e.head = k; else edges[e.tail].next = k;
            e.tail = k;
        }
    }

    // pos() for direct slots; the only branch is the (never taken on real graphs) probe past a foreign tensor
    int pos_direct(const ggml_tensor * t) const {
        const uintptr_t d = (uintptr_t) t - lo;
        const int32_t   p = slots[d > range ? mask : (size_t) (d >> 8)];  // slots[mask] is always empty
        if ((p >= 0) & (graph->nodes[p < 0 ? 0 : p] != t)) return pos(t);
        return p;
    }

    size_t home(uintptr_t d) const {
        if (direct) return (size_t) (d >> 8);
        // mix twice: one multiply maps fixed-stride addresses onto runs of adjacent slots
        uint64_t h = (uint64_t) d * 0x9E3779B97F4A7C15ull;
        h = (h ^ (h >> 32)) * 0xD6E8FEB86659FD93ull;
        return (size_t) (h >> shift);
    }

    void index_nodes() {
        static_assert(sizeof(ggml_tensor) >= 256, "direct slots assume at most one tensor start per 256 bytes");
        const int n_nodes = graph->n_nodes;
        uintptr_t hi = 0;
        lo = UINTPTR_MAX;
        for (int i = 0; i < n_nodes; ++i) {
            const uintptr_t a = (uintptr_t) graph->nodes[i];
            if (!a) continue;
            lo = a < lo ? a : lo;
            hi = a > hi ? a : hi;
        }
        if (hi == 0) lo = hi = 1;  // no nodes: nothing is ever found
        range  = hi - lo;
        direct = (range >> 8) < (uintptr_t) n_nodes * 8 + 1024;
        // > n_nodes slots in both modes, so a probe always reaches an empty slot
        const size_t want = direct ? (size_t) (range >> 8) + (size_t) n_nodes + 2 : (size_t) n_nodes * 2 + 2;
        size_t size = 1024;
        shift = 64 - 10;
        while (size < want) { size *= 2; --shift; }
        mask = size - 1;
        slots.assign(size, -1);
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * n = graph->nodes[i];
            if (!n) continue;
            size_t h = home((uintptr_t) n - lo);
            while (slots[h] >= 0 && graph->nodes[slots[h]] != n) h = (h + 1) & mask;
            slots[h] = i;
        }
    }
};

// Allocator of the plan containers: freed blocks go to a per-thread free list by size class and are reused by the next
// plan. Every block is its own ::operator new block, so it may be freed on any thread. The containers stay std::, so
// contents AND iteration order are those of the default allocator.
struct ggml_plan_pool {
    static constexpr size_t GRAIN = 16, N_CLASS = 33, MAX_CACHED = 8192;  // blocks of up to 512 bytes
    struct block { block * next; };
    block * head[N_CLASS] = {};
    size_t  n[N_CLASS]    = {};

    ~ggml_plan_pool() {
        for (block *& b : head) {
            while (b) {
                block * next = b->next;
                ::operator delete(b);
                b = next;
            }
        }
    }
    static ggml_plan_pool & get() {
        static thread_local ggml_plan_pool p;
        return p;
    }
    static void * alloc(size_t bytes) {
        const size_t c = (bytes + GRAIN - 1) / GRAIN;
        if (c >= N_CLASS) return ::operator new(bytes);
        ggml_plan_pool & p = get();
        if (block * b = p.head[c]) {
            p.head[c] = b->next;
            p.n[c]--;
            return b;
        }
        return ::operator new(c * GRAIN);
    }
    static void release(void * ptr, size_t bytes) {
        const size_t c = (bytes + GRAIN - 1) / GRAIN;
        if (c < N_CLASS) {
            ggml_plan_pool & p = get();
            if (p.n[c] < MAX_CACHED) {
                p.head[c] = new (ptr) block{ p.head[c] };
                p.n[c]++;
                return;
            }
        }
        ::operator delete(ptr);
    }
};

template <typename T> struct ggml_plan_alloc {
    using value_type = T;
    static_assert(alignof(T) <= __STDCPP_DEFAULT_NEW_ALIGNMENT__, "over-aligned type");
    ggml_plan_alloc() = default;
    template <typename U> ggml_plan_alloc(const ggml_plan_alloc<U> &) {}
    T *  allocate(size_t n) { return (T *) ggml_plan_pool::alloc(n * sizeof(T)); }
    void deallocate(T * p, size_t n) { ggml_plan_pool::release(p, n * sizeof(T)); }
    template <typename U> bool operator==(const ggml_plan_alloc<U> &) const { return true; }
    template <typename U> bool operator!=(const ggml_plan_alloc<U> &) const { return false; }
};

using ggml_plan_vec = std::vector<const ggml_tensor *, ggml_plan_alloc<const ggml_tensor *>>;
template <typename V>
using ggml_plan_map = std::unordered_map<const ggml_tensor *, V, std::hash<const ggml_tensor *>, std::equal_to<const ggml_tensor *>,
                                         ggml_plan_alloc<std::pair<const ggml_tensor * const, V>>>;
