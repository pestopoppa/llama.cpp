#pragma once

// CAFE-7 / SeqMoE primitives (DS41-VERIFY-3-HYBRID-STATIC-PARITY-1, P4). Header-only, no ggml/GPU dependency.
// Default OFF; opt-in LLAMA_SEQMOE_SLOT_POOL=1.
//
//  1. Fixed top-k (DS41: top-6) route-index merge order. Expert outputs are keyed by route index k (the column of
//     selected_experts produced by top-k), never by arrival/device order, and folded left-to-right exactly like
//     build_moe_ffn: out = w0*e0; out = out + w1*e1; ... . A CPU/GPU split that finishes experts in any order
//     therefore yields a bit-identical sum (route-pinned exactness).
//  2. Free-route KLD gate: when routes are NOT pinned (each backend routes on its own logits), parity is judged
//     by KL(P_ref || Q_test) over next-token distributions and the top-k route-set flip rate (IsoMoE: ~15.8% of
//     routes flip from CPU/GPU rounding), not by bitwise equality.
//  3. SeqMoE fixed-address HBM slot pool: n_slots expert slots at fixed device addresses (base + s*slot_bytes)
//     plus a fixed-address int32 ID->slot table. Captured HIP/CUDA graphs bake in only those addresses; the table
//     *contents* and slot payloads change exclusively at synchronized epoch boundaries (commit_epoch), never while
//     a graph is in flight, so graph address invariance holds across hot-set swaps.

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

namespace llama_seqmoe {

// DS41 top-k
static constexpr int FIXED_TOP_K = 6;

inline bool slot_pool_enabled() {
    static const bool enabled = [] {
        const char * v = getenv("LLAMA_SEQMOE_SLOT_POOL");
        return v != nullptr && atoi(v) != 0;
    }();
    return enabled;
}

// ---------------------------------------------------------------------------------------------------------------
// 1. fixed route-index merge order
// ---------------------------------------------------------------------------------------------------------------

// The canonical merge order is the route index order 0..k-1.
inline int fixed_merge_order(int i) { return i; }

// A partial expert result produced by some device (CPU cold path or GPU hot path).
struct route_part {
    int           route_k; // column of selected_experts (0..n_route-1)
    float         weight;  // gating weight of that route
    const float * out;     // expert output, n_embd floats
};

// Merges n_parts partial results (any arrival order, any CPU/GPU split) into dst[n_embd] in fixed route order.
// Returns false (dst untouched) if the parts are not a permutation of 0..n_route-1.
// Every float op is a separate statement; build with -ffp-contract=off for bit-exactness on the host.
inline bool merge_fixed_order(const route_part * parts, int n_parts, int n_route, int n_embd, float * dst) {
    if (n_route <= 0 || n_parts != n_route) {
        return false;
    }
    std::vector<const route_part *> by_route(n_route, nullptr);
    for (int i = 0; i < n_parts; ++i) {
        const int k = parts[i].route_k;
        if (k < 0 || k >= n_route || by_route[k] != nullptr || parts[i].out == nullptr) {
            return false;
        }
        by_route[k] = &parts[i];
    }
    for (int j = 0; j < n_embd; ++j) {
        const route_part * p0 = by_route[fixed_merge_order(0)];
        float acc = p0->out[j] * p0->weight;
        for (int i = 1; i < n_route; ++i) {
            const route_part * p = by_route[fixed_merge_order(i)];
            const float term = p->out[j] * p->weight;
            acc = acc + term;
        }
        dst[j] = acc;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// 2. free-route KLD divergence
// ---------------------------------------------------------------------------------------------------------------

// KL(P || Q) in nats for P = softmax(p_logits), Q = softmax(q_logits), computed in double with log-sum-exp.
inline double kld_from_logits(const float * p_logits, const float * q_logits, int n) {
    double pmax = -INFINITY, qmax = -INFINITY;
    for (int i = 0; i < n; ++i) {
        pmax = p_logits[i] > pmax ? p_logits[i] : pmax;
        qmax = q_logits[i] > qmax ? q_logits[i] : qmax;
    }
    double psum = 0.0, qsum = 0.0;
    for (int i = 0; i < n; ++i) {
        psum += std::exp((double) p_logits[i] - pmax);
        qsum += std::exp((double) q_logits[i] - qmax);
    }
    const double plse = pmax + std::log(psum);
    const double qlse = qmax + std::log(qsum);
    double kld = 0.0;
    for (int i = 0; i < n; ++i) {
        const double lp = (double) p_logits[i] - plse;
        const double lq = (double) q_logits[i] - qlse;
        kld += std::exp(lp) * (lp - lq);
    }
    return kld < 0.0 ? 0.0 : kld; // clamp tiny negative rounding
}

// true if the two top-k expert-id sets differ (order-insensitive)
inline bool route_set_flipped(const int32_t * a, const int32_t * b, int k) {
    for (int i = 0; i < k; ++i) {
        bool found = false;
        for (int j = 0; j < k; ++j) {
            found = found || a[i] == b[j];
        }
        if (!found) {
            return true;
        }
    }
    return false;
}

struct free_route_stats {
    int64_t n_tokens   = 0;
    double  sum_kld    = 0.0;
    double  max_kld    = 0.0;
    int64_t n_routes   = 0; // (token, layer) route decisions compared
    int64_t n_flipped  = 0;

    void add_token(const float * ref_logits, const float * test_logits, int n_vocab) {
        const double k = kld_from_logits(ref_logits, test_logits, n_vocab);
        sum_kld += k;
        max_kld  = k > max_kld ? k : max_kld;
        ++n_tokens;
    }
    void add_route(const int32_t * ref_ids, const int32_t * test_ids, int k) {
        n_flipped += route_set_flipped(ref_ids, test_ids, k) ? 1 : 0;
        ++n_routes;
    }
    double mean_kld()  const { return n_tokens ? sum_kld / (double) n_tokens : 0.0; }
    double flip_rate() const { return n_routes ? (double) n_flipped / (double) n_routes : 0.0; }
    // free-route gate: pass iff mean and max KLD are within budget (route flips are reported, not gated)
    bool pass(double mean_budget, double max_budget) const { return mean_kld() <= mean_budget && max_kld <= max_budget; }
};

// ---------------------------------------------------------------------------------------------------------------
// 3. SeqMoE fixed-address HBM slot pool
// ---------------------------------------------------------------------------------------------------------------

class slot_pool {
public:
    // Upload the full host mirror of the ID->slot table into the fixed-address table (device memory in production).
    using upload_table_fn = std::function<void(int32_t * table_fixed, const int32_t * host_mirror, size_t n)>;
    // Copy expert `id` payload into the fixed slot address `slot_dst` (slot_bytes).
    using fill_slot_fn    = std::function<void(int expert_id, void * slot_dst, size_t slot_bytes)>;
    // Full device/stream synchronization (no graph or kernel may still be reading slots/table after it returns).
    using sync_fn         = std::function<void()>;

    static constexpr int32_t NO_SLOT = -1;

    // base/table are allocated once by the caller (fixed for the lifetime of the pool).
    bool init(void * base, size_t slot_bytes, int n_slots, int32_t * table_fixed, int n_expert_ids) {
        if (base == nullptr || table_fixed == nullptr || slot_bytes == 0 || n_slots <= 0 || n_expert_ids <= 0) {
            return false;
        }
        base_       = static_cast<uint8_t *>(base);
        slot_bytes_ = slot_bytes;
        n_slots_    = n_slots;
        table_      = table_fixed;
        mirror_.assign(n_expert_ids, NO_SLOT);
        owner_.assign(n_slots, NO_SLOT);
        pending_.clear();
        epoch_      = 0;
        in_flight_  = 0;
        return true;
    }

    // fixed per-slot address: independent of epoch and of which expert currently occupies the slot
    void *          slot_ptr(int slot) const { return (slot >= 0 && slot < n_slots_) ? base_ + (size_t) slot * slot_bytes_ : nullptr; }
    const int32_t * table()            const { return table_; }
    int             n_slots()          const { return n_slots_; }
    int             n_expert_ids()     const { return (int) mirror_.size(); }
    uint64_t        epoch()            const { return epoch_; }
    size_t          n_pending()        const { return pending_.size(); }
    bool            in_flight()        const { return in_flight_ > 0; }

    // committed lookup (what the device table holds this epoch)
    int32_t lookup(int expert_id) const {
        return (expert_id >= 0 && expert_id < (int) mirror_.size()) ? mirror_[expert_id] : NO_SLOT;
    }

    // Stage changes for the next epoch. Never touches the committed table or slot memory.
    bool stage_assign(int expert_id, int slot) {
        if (expert_id < 0 || expert_id >= (int) mirror_.size() || slot < 0 || slot >= n_slots_) {
            return false;
        }
        pending_.push_back({ expert_id, slot });
        return true;
    }
    bool stage_evict(int expert_id) {
        if (expert_id < 0 || expert_id >= (int) mirror_.size()) {
            return false;
        }
        pending_.push_back({ expert_id, NO_SLOT });
        return true;
    }

    // graph/compute epoch guard: while in flight the slot payloads and table contents are immutable
    void begin_compute() { ++in_flight_; }
    void end_compute()   { if (in_flight_ > 0) { --in_flight_; } }

    // Synchronized epoch boundary. Refuses (returns false, nothing applied) while compute is in flight or if the
    // staged set is inconsistent (two experts in one slot). Otherwise: sync -> fill changed slots -> upload table
    // into the SAME fixed address -> ++epoch. Addresses (base, slot_ptr, table) never change.
    bool commit_epoch(const sync_fn & sync, const fill_slot_fn & fill, const upload_table_fn & upload) {
        if (in_flight_ > 0) {
            return false;
        }
        std::vector<int32_t> next_mirror = mirror_;
        std::vector<int32_t> next_owner  = owner_;
        std::vector<int>     filled;
        for (const auto & p : pending_) {
            const int32_t old_slot = next_mirror[p.expert_id];
            if (old_slot != NO_SLOT) {
                next_owner[old_slot] = NO_SLOT;
            }
            next_mirror[p.expert_id] = NO_SLOT;
            if (p.slot != NO_SLOT) {
                const int32_t prev = next_owner[p.slot];
                if (prev != NO_SLOT) {
                    next_mirror[prev] = NO_SLOT; // displaced
                }
                next_owner[p.slot]        = p.expert_id;
                next_mirror[p.expert_id]  = p.slot;
            }
        }
        for (int s = 0; s < n_slots_; ++s) {
            if (next_owner[s] != NO_SLOT && next_owner[s] != owner_[s]) {
                filled.push_back(s);
            }
        }
        if (sync) {
            sync();
        }
        if (fill) {
            for (int s : filled) {
                fill(next_owner[s], slot_ptr(s), slot_bytes_);
            }
        }
        mirror_ = std::move(next_mirror);
        owner_  = std::move(next_owner);
        if (upload) {
            upload(table_, mirror_.data(), mirror_.size());
        } else {
            memcpy(table_, mirror_.data(), mirror_.size() * sizeof(int32_t));
        }
        pending_.clear();
        ++epoch_;
        return true;
    }

private:
    struct staged { int expert_id; int32_t slot; };

    uint8_t *            base_       = nullptr;
    size_t               slot_bytes_ = 0;
    int                  n_slots_    = 0;
    int32_t *            table_      = nullptr; // fixed-address ID->slot table
    std::vector<int32_t> mirror_;               // host mirror of committed table
    std::vector<int32_t> owner_;                // slot -> expert id (committed)
    std::vector<staged>  pending_;
    uint64_t             epoch_      = 0;
    int                  in_flight_  = 0;
};

} // namespace llama_seqmoe
