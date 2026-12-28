#include "llama-moe-cache.h"
#include "llama-hipgraph-boundary.h"
#include "ggml-lever-registry.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

// Meta accessors used for direct shard transfers.
extern "C" {
GGML_API size_t ggml_backend_meta_n_backends(ggml_backend_t backend);
GGML_API ggml_backend_t ggml_backend_meta_simple_backend(ggml_backend_t backend, size_t index);
GGML_API ggml_tensor * ggml_backend_meta_buffer_simple_tensor(const ggml_tensor * tensor, size_t index);
}

namespace {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    std::unique_ptr<llama_hip::SlotPoolState> pool;
    std::vector<int32_t> readers;
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert
    size_t n_evicted = 0;

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a key after use(): its CRF is >= 1, so log2 is >= 0 and the cast is the floor
    int class_of(int32_t key) const {
        return std::min(n_class - 1, (int) std::log2(crf[key]));
    }

    // the CRF of a key, decayed by the time since its last use
    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    void use(int32_t il, int32_t key) {
        crf[key]      = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[il];
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s]) && (!pool || pool->reclaimable(s))) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (pool) { GGML_ASSERT(pool->begin(s)); }
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
                n_evicted++;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        return true;
    }
};

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

}

struct llama_moe_cache::impl {
    ggml_tensor * parallel_ffn = nullptr;

    struct host_staging {
        ggml_backend_buffer_ptr buffer;
        std::vector<uint8_t> fallback;

        uint8_t * resize(ggml_backend_t backend, size_t size) {
            const auto buft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
            if (buft != nullptr && (!buffer || ggml_backend_buffer_get_size(buffer.get()) < size)) {
                buffer.reset(ggml_backend_buft_alloc_buffer(buft, size));
            }
            if (buffer) {
                return (uint8_t *) ggml_backend_buffer_get_base(buffer.get());
            }
            fallback.resize(size);
            return fallback.data();
        }
    };

    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget
        std::vector<ggml_backend_t> simple_backends;
        std::vector<size_t> simple_sizes;
        std::vector<host_staging> staging;

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        moe_cache_lru lru;
        bool boundary = false;
        std::vector<ggml_backend_meta_split_state> splits;
        std::vector<std::vector<ggml_tensor>> shards;
        std::vector<std::vector<host_staging>> staging;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        ggml_tensor * device_map = nullptr;
        int32_t anchor = -1;
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
        size_t evictions = 0;
        int64_t upload_us = 0;
    };

    static constexpr int64_t max_batch = 32;

    llama_meta_device_get_split_state_userdata split_ud;
    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches
    bool profile = false; // opt-in upload synchronization and periodic statistics
    size_t n_lookups = 0;

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    static ggml_tensor shard_shape(const ggml_tensor & tensor, const ggml_backend_meta_split_state & ss, size_t j, size_t n) {
        GGML_ASSERT(ss.axis == GGML_BACKEND_SPLIT_AXIS_0 || ss.axis == GGML_BACKEND_SPLIT_AXIS_1);
        ggml_tensor shard = tensor;
        shard.ne[ss.axis] = 0;
        for (size_t s = 0; s < ss.n_segments; ++s) {
            if (ss.axis == GGML_BACKEND_SPLIT_AXIS_0) {
                GGML_ASSERT(ss.ne[s*n + j] % ggml_blck_size(tensor.type) == 0);
            }
            shard.ne[ss.axis] += ss.ne[s*n + j]*ss.nr[s];
        }
        shard.nb[1] = ggml_row_size(shard.type, shard.ne[0]);
        shard.nb[2] = shard.nb[1]*shard.ne[1];
        shard.nb[3] = shard.nb[2]*shard.ne[2];
        return shard;
    }

    // Staging is retained until the next synchronization of all simple backends.
    static size_t upload_shards(device & d, const ggml_tensor * w, ggml_tensor * dst,
            const ggml_backend_meta_split_state & ss, const std::vector<moe_cache_lru::fill> & pending,
            std::vector<host_staging> & staging) {
        if (pending.empty()) {
            return 0;
        }
        GGML_ASSERT(ggml_is_contiguous(w));
        const size_t n = d.simple_backends.size();
        const bool direct = ss.axis == GGML_BACKEND_SPLIT_AXIS_1 && ss.n_segments == 1 && ss.nr[0] == 1;
        const bool interleaved = ss.axis == GGML_BACKEND_SPLIT_AXIS_0 && n == 2 &&
            ss.n_segments == 1 && ss.nr[0] == 1 && ss.ne[0] > 0 && ss.ne[1] > 0;
        std::vector<ggml_tensor *> shards(n);
        std::vector<uint8_t *> packed(n);
        std::vector<const uint8_t *> data(n);
        for (size_t j = 0; j < n; ++j) {
            ggml_tensor * shard = ggml_backend_meta_buffer_simple_tensor(dst, j);
            shards[j] = shard;
            const ggml_tensor shape = shard_shape(*dst, ss, j, n);
            GGML_ASSERT(ggml_are_same_shape(shard, &shape) && ggml_is_contiguous(shard));
            const size_t expert_size = shard->nb[2];
            GGML_ASSERT(expert_size == shape.nb[2]);
            if (expert_size == 0) {
                continue;
            }
            size_t row_start = 0;
            if (direct) {
                for (size_t k = 0; k < j; ++k) {
                    row_start += ss.ne[k];
                }
            }
            GGML_ASSERT(pending.size() <= SIZE_MAX/expert_size);
            packed[j] = direct ? nullptr : staging[j].resize(d.simple_backends[j], pending.size()*expert_size);
            data[j] = direct ? (const uint8_t *) w->data + row_start*w->nb[1] : packed[j];
            if (!direct && !interleaved) {
                size_t src_axis = 0;
                size_t dst_axis = 0;
                for (size_t s = 0; s < ss.n_segments; ++s) {
                    for (size_t r = 0; r < ss.nr[s]; ++r) {
                        for (size_t k = 0; k < n; ++k) {
                            const int64_t count = ss.ne[s*n + k];
                            if (k == j && count > 0) {
                                const size_t chunk = ss.axis == GGML_BACKEND_SPLIT_AXIS_0 ? ggml_row_size(w->type, count) : count*w->nb[1];
                                const size_t src_offset = ss.axis == GGML_BACKEND_SPLIT_AXIS_0 ? ggml_row_size(w->type, src_axis) : src_axis*w->nb[1];
                                const size_t dst_offset = ss.axis == GGML_BACKEND_SPLIT_AXIS_0 ? ggml_row_size(w->type, dst_axis) : dst_axis*w->nb[1];
                                const int64_t rows = ss.axis == GGML_BACKEND_SPLIT_AXIS_0 ? w->ne[1] : 1;
                                for (size_t i = 0; i < pending.size(); ++i) {
                                    const uint8_t * src = (const uint8_t *) w->data + pending[i].expert*w->nb[2] + src_offset;
                                    uint8_t * out = packed[j] + i*expert_size + dst_offset;
                                    for (int64_t row = 0; row < rows; ++row) {
                                        memcpy(out + row*shard->nb[1], src + row*w->nb[1], chunk);
                                    }
                                }
                                dst_axis += count;
                            }
                            src_axis += count;
                        }
                    }
                }
                GGML_ASSERT(src_axis == (size_t) w->ne[ss.axis] && dst_axis == (size_t) shard->ne[ss.axis]);
            }
        }
        if (interleaved) {
            const size_t chunk0 = shards[0]->nb[1];
            const size_t chunk1 = shards[1]->nb[1];
            GGML_ASSERT(ss.ne[0] + ss.ne[1] == w->ne[0]);
            GGML_ASSERT(chunk0 + chunk1 == w->nb[1]);
            const int64_t n_rows = w->ne[1];
            for (size_t i = 0; i < pending.size(); ++i) {
                const uint8_t * src = (const uint8_t *) w->data + pending[i].expert*w->nb[2];
                uint8_t * out0 = packed[0] + i*shards[0]->nb[2];
                uint8_t * out1 = packed[1] + i*shards[1]->nb[2];
#ifdef _OPENMP
#pragma omp parallel for num_threads(std::min(8, omp_get_max_threads())) if(n_rows >= 512) schedule(static)
#endif
                for (int64_t row = 0; row < n_rows; ++row) {
                    const uint8_t * in = src + row*w->nb[1];
                    memcpy(out0 + row*chunk0, in, chunk0);
                    memcpy(out1 + row*chunk1, in + chunk0, chunk1);
                }
            }
        }
        size_t bytes = 0;
        for (size_t i = 0; i < pending.size(); ++i) {
            for (size_t j = 0; j < n; ++j) {
                ggml_tensor * shard = shards[j];
                const size_t expert_size = shard->nb[2];
                if (expert_size == 0) {
                    continue;
                }
                const void * src = data[j] + (direct ? pending[i].expert*w->nb[2] : i*expert_size);
                ggml_backend_tensor_set_async(d.simple_backends[j], shard, src, pending[i].slot*expert_size, expert_size);
                bytes += expert_size;
            }
        }
        return bytes;
    }

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
            split_ud{0, &model}, n_expert_used(model.hparams.n_expert_used), layers(model.layers.size()), cpu_share(std::isfinite(cpu_share) ? std::clamp(cpu_share, 0.0f, 1.0f) : 0.0f) {
        if (const char * env = getenv("LLAMA_MOE_CACHE_PROFILE")) {
            profile = atoi(env) != 0;
        }
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU || dev_type == GGML_BACKEND_DEVICE_TYPE_META) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_META) {
                    const size_t n = ggml_backend_meta_n_backends(d.backend);
                    GGML_ASSERT(n > 0);
                    split_ud.n_devices = n;
                    for (size_t j = 0; j < n; ++j) {
                        d.simple_backends.push_back(ggml_backend_meta_simple_backend(d.backend, j));
                    }
                    d.simple_sizes.resize(n, 0);
                    d.staging.resize(n);
                }
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            auto experts = llama_moe_cache_layer_experts(model.layers[il]);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts); });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
            }
            it->layers.push_back(il);
            for (const ggml_tensor * t : experts) {
                it->host_bytes         += ggml_nbytes(t);
                devices[id].host_bytes += ggml_nbytes(t);
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = this->cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            const device & d = devices[g.id];
            if (d.simple_backends.empty()) {
                continue;
            }
            for (const ggml_tensor * t : g.ref) {
                ggml_tensor bank = *t;
                ggml_format_name(&bank, "moe_cache.%zu.%s", ig, t->name);
                g.splits.push_back(llama_meta_device_get_split_state(&bank, &split_ud));
                const auto & ss = g.splits.back();
                if (ss.axis != GGML_BACKEND_SPLIT_AXIS_0 && ss.axis != GGML_BACKEND_SPLIT_AXIS_1) {
                    throw std::runtime_error("MoE cache requires expert shards along axis 0 or 1");
                }
                g.shards.emplace_back();
                for (size_t j = 0; j < d.simple_backends.size(); ++j) {
                    g.shards.back().push_back(shard_shape(bank, ss, j, d.simple_backends.size()));
                }
                g.staging.emplace_back(d.simple_backends.size());
            }
        }
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const device & d = devices[g.id];
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const size_t n = d.simple_backends.empty() ? 1 : d.simple_backends.size();
                for (size_t j = 0; j < n; ++j) {
                    const auto buft = d.simple_backends.empty() ? d.buft : ggml_backend_get_default_buffer_type(d.simple_backends[j]);
                    ggml_tensor bank = d.simple_backends.empty() ? *g.ref[ip] : g.shards[ip][j];
                    bank.ne[2] = n_slots + n_zero + 1;
                    bank.nb[3] = bank.nb[2]*bank.ne[2];
                    res += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, &bank), ggml_backend_buft_get_alignment(buft));
                }
            }
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (!d.simple_backends.empty()) {
                d.split = 1.0;
            } else if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(this->cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.layers.size()*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            g.boundary = ggml_lever_enabled(GGML_LEVER_HIP_GRAPH_MOE_BOUNDARY) &&
                devices[g.id].simple_backends.empty() && strncmp(ggml_backend_name(devices[g.id].backend), "ROCm", 4) == 0;
            if (g.boundary) { n_tensors[g.id] += g.layers.size(); }
            n_tensors[g.id] += g.ref.size()*(1 + g.layers.size());
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 3 : 1); // slot maps and CPU map
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (const ggml_tensor * t : g.ref) {
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                l.experts = llama_moe_cache_layer_experts(model.layers[il]);
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached };
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                if (g.boundary) {
                    l.device_map = ggml_dup_tensor(ctx, l.slot_map);
                    ggml_format_name(l.device_map, "moe_cache.fixed_map-%d", il);
                    auto & dev = devices[g.id];
                    dev.buf_size += GGML_PAD(ggml_backend_buft_get_alloc_size(dev.buft, l.device_map),
                                             ggml_backend_buft_get_alignment(dev.buft));
                }
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            device & d = devices[g.id];
            d.buf_size += alloc_size(g, g.n_slots);
            for (size_t ip = 0; ip < g.shards.size(); ++ip) {
                for (size_t j = 0; j < d.simple_backends.size(); ++j) {
                    ggml_tensor bank = g.shards[ip][j];
                    bank.ne[2] = g.n_slots + n_zero + 1;
                    bank.nb[3] = bank.nb[2]*bank.ne[2];
                    const auto buft = ggml_backend_get_default_buffer_type(d.simple_backends[j]);
                    d.simple_sizes[j] += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, &bank), ggml_backend_buft_get_alignment(buft));
                }
            }
        }

        if (no_alloc) {
            // only used to measure the memory use, see llama_context::memory_breakdown
            for (device & d : devices) {
                if (!d.ctx) {
                    continue;
                }
                d.buf.reset(ggml_backend_buft_alloc_buffer(d.buft, 0));
                for (ggml_tensor * t = ggml_get_first_tensor(d.ctx.get()); t != nullptr; t = ggml_get_next_tensor(d.ctx.get(), t)) {
                    t->buffer = d.buf.get();
                }
            }
            buf_host.reset(ggml_backend_buft_alloc_buffer(buft_host, 0));
            for (ggml_tensor * t = ggml_get_first_tensor(ctx_host.get()); t != nullptr; t = ggml_get_next_tensor(ctx_host.get(), t)) {
                t->buffer = buf_host.get();
            }
        } else {
            for (device & d : devices) {
                if (!d.ctx) {
                    continue;
                }
                d.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(d.ctx.get(), d.buft));
                if (!d.buf) {
                    throw std::runtime_error("failed to allocate the MoE cache buffers");
                }
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
                if (!d.simple_backends.empty()) {
                    d.buf_size = 0;
                    const ggml_tensor * bank = ggml_get_first_tensor(d.ctx.get());
                    for (size_t j = 0; j < d.simple_backends.size(); ++j) {
                        const ggml_tensor * shard = ggml_backend_meta_buffer_simple_tensor(bank, j);
                        d.simple_sizes[j] = ggml_backend_buffer_get_size(shard->buffer);
                        d.buf_size += d.simple_sizes[j];
                    }
                }
            }
            buf_host.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_host.get(), buft_host));
            if (!buf_host) {
                throw std::runtime_error("failed to allocate the MoE cache buffers");
            }
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            for (group & g : groups) {
                if (g.boundary) {
                    g.lru.pool.reset(new llama_hip::SlotPoolState(g.n_slots, g.banks.front()->data));
                }
                for (int32_t il : g.layers) {
                    if (g.boundary) {
                        GGML_ASSERT(g.lru.pool->bind_map(il, layers[il].device_map->data));
                    }
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                }
            }
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*this->cpu_share);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                }
            }
        }
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT2", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64), backend padding of each bank (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT2", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                if (d.simple_backends.empty()) {
                    const ggml_tensor * t = g.ref[ip];
                    u64(ggml_backend_buft_get_alloc_size(d.buft, t) - ggml_nbytes(t));
                } else {
                    size_t padding = 0;
                    for (size_t j = 0; j < d.simple_backends.size(); ++j) {
                        const auto buft = ggml_backend_get_default_buffer_type(d.simple_backends[j]);
                        const ggml_tensor & shard = g.shards[ip][j];
                        padding += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, &shard), ggml_backend_buft_get_alignment(buft)) - ggml_nbytes(&shard);
                    }
                    u64(padding);
                }
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    ~impl() {
        log_stats();
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        const device & d = devices[g.id];
        const size_t n_backends = d.simple_backends.empty() ? 1 : d.simple_backends.size();
        for (size_t j = 0; j < n_backends; ++j) {
            ggml_tensor * src = d.simple_backends.empty() ? bank : ggml_backend_meta_buffer_simple_tensor(bank, j);
            ggml_tensor * out = d.simple_backends.empty() ? dst  : ggml_backend_meta_buffer_simple_tensor(dst,  j);
            GGML_ASSERT(src->ne[0] == out->ne[0] && src->ne[1] == out->ne[1]);
            if (src->nb[2] == 0) {
                continue;
            }
            ggml_reset(ctx_views.get());
            ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), src, src->ne[0], src->ne[1], n, src->nb[1], src->nb[2], slots[e]*src->nb[2]);
            ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), out, out->ne[0], out->ne[1], n, out->nb[1], out->nb[2], e*out->nb[2]);
            ggml_backend_view_init(src_view);
            ggml_backend_view_init(dst_view);
            const auto simple = d.simple_backends.empty() ? backend : d.simple_backends[j];
            ggml_backend_tensor_copy_async(simple, simple, src_view, dst_view);
        }

        stats_copy.hits  += n;
        stats_copy.bytes += n*bank->nb[2];

        return n;
    }

    bool copy_experts_meta(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, const std::vector<bool> & used) {
        const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return d.backend == backend; });
        if (it_dev == devices.end() || it_dev->simple_backends.empty()) {
            return false;
        }
        device & d = *it_dev;
        ggml_backend_synchronize(backend);
        GGML_ASSERT(used.size() == (size_t) w->ne[2]);
        bool mirrored = true;
        for (size_t j = 0; j < d.simple_backends.size(); ++j) {
            const ggml_tensor * shard = ggml_backend_meta_buffer_simple_tensor(dst, j);
            mirrored &= shard->ne[0] == w->ne[0] && shard->ne[1] == w->ne[1];
        }
        static const uint8_t padding[512] = {};
        for (size_t j = 0; j < d.simple_backends.size(); ++j) {
            ggml_tensor * shard = ggml_backend_meta_buffer_simple_tensor(dst, j);
            for (int64_t e = 0; e + 1 < w->ne[2]; ++e) {
                if (used[e] && !used[e + 1] && shard->nb[2] > 0) {
                    ggml_backend_tensor_set_async(d.simple_backends[j], shard, padding, (e + 1)*shard->nb[2], std::min<size_t>(sizeof(padding), shard->nb[2]));
                }
            }
        }
        std::vector<moe_cache_lru::fill> pending;
        for (int64_t e = 0; e < w->ne[2];) {
            if (!used[e]) {
                ++e;
                continue;
            }
            int64_t last = e;
            while (last + 1 < w->ne[2] && used[last + 1]) {
                ++last;
            }
            while (e <= last) {
                const int64_t n = mirrored ? 0 : copy_experts(backend, w, dst, e, last);
                if (n > 0) {
                    e += n;
                } else {
                    pending.push_back({ (int32_t) e, (int32_t) e });
                    ++e;
                }
            }
        }
        if (mirrored) {
            for (size_t j = 0; j < d.simple_backends.size(); ++j) {
                ggml_tensor * shard = ggml_backend_meta_buffer_simple_tensor(dst, j);
                for (const auto & f : pending) {
                    ggml_backend_tensor_set_async(d.simple_backends[j], shard, (const uint8_t *) w->data + f.expert*w->nb[2], f.slot*shard->nb[2], w->nb[2]);
                }
            }
        } else {
            const auto it = bindings.find(w);
            const auto ss = it == bindings.end() ? llama_meta_device_get_split_state(w, &split_ud) : groups[layers[it->second.il].ig].splits[it->second.ip];
            upload_shards(d, w, dst, ss, pending, d.staging);
        }
        return true;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[g.boundary ? 2 : 0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        // if they are selected on another backend (e.g. the loop passes of inkling2_loop), sel is the copy made by the scheduler before this callback
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        // a copy of the 1D ids has no source to read the shape from
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_tokens = ggml_nelements(sel)/n_used;

        ids.resize(ggml_nelements(sel));
        const device & d = devices[g.id];
        if (d.simple_backends.empty()) {
            ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        } else {
            ggml_backend_tensor_get_async(d.simple_backends[0], ggml_backend_meta_buffer_simple_tensor(sel, 0), ids.data(), 0, ggml_nbytes(sel));
        }
        ggml_backend_synchronize(backend);

        if (g.boundary) {
            GGML_ASSERT(g.lru.pool->bank == g.banks.front()->data && lookup->src[0] == l.device_map);
            GGML_ASSERT(g.lru.pool->bind_map(il, l.device_map->data));
            for (int32_t s : g.lru.readers) { GGML_ASSERT(g.lru.pool->release(s)); }
            g.lru.readers.clear();
            if (l.anchor >= 0) {
                GGML_ASSERT(g.lru.pool->anchor(l.anchor, false));
                l.anchor = -1;
            }
        }

        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        const size_t evictions_before = g.lru.n_evicted;
        if (!g.lru.plan(il, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        const int64_t upload_start = profile && !fills.empty() ? ggml_time_us() : 0;
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            if (!devices[g.id].simple_backends.empty()) {
                bytes += upload_shards(devices[g.id], w, bank, g.splits[ip], fills, g.staging[ip]);
                continue;
            }
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                ggml_backend_tensor_set_async(backend, bank, (const uint8_t *) w->data + fills[i].expert*expert_size, fills[i].slot*expert_size, n*expert_size);
                bytes += n*expert_size;
                i += n;
            }
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;
        st.evictions += g.lru.n_evicted - evictions_before;
        if (upload_start != 0) {
            ggml_backend_synchronize(backend);
            st.upload_us += ggml_time_us() - upload_start;
        }
        if (profile && ++n_lookups % 1024 == 0) {
            log_stats();
        }

        // the next copy synchronizes the backend before it changes the slot map again
        if (d.simple_backends.empty()) {
            if (g.boundary) {
                dst = l.device_map;
                for (const auto & f : fills) { GGML_ASSERT(g.lru.pool->finish(f.slot)); }
                // Reserve anchors only if every other layer can still admit a full route.
                const bool reserve = g.n_slots >= g.lru.n_expert + (int32_t) g.layers.size() - 1;
                float hottest = -1.0f;
                for (int32_t e : g.lru.uniq) {
                    const int32_t s = g.lru.slot_map[il][e];
                    if (s >= 0 && s < g.n_slots) {
                        GGML_ASSERT(g.lru.pool->acquire(s));
                        g.lru.readers.push_back(s);
                        const float heat = g.lru.crf[g.lru.make_key(il, e)];
                        if (reserve && heat > hottest) {
                            hottest = heat;
                            l.anchor = s;
                        }
                    }
                }
                if (l.anchor >= 0) { GGML_ASSERT(g.lru.pool->anchor(l.anchor, true)); }
            }
            ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));
        } else {
            for (size_t j = 0; j < d.simple_backends.size(); ++j) {
                ggml_backend_tensor_set_async(d.simple_backends[j], ggml_backend_meta_buffer_simple_tensor(dst, j), l.slot_map->data, 0, ggml_nbytes(l.slot_map));
            }
        }

        return true;
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB, evictions = %zu\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0, st.evictions);
            if (st.upload_us > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: %s: upload = %.2f ms (synchronized profiling)\n", name, st.upload_us/1000.0);
            }
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share)) {
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    // part of the misses may be computed from the host experts, but not with weights before the FFN or LoRAs
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return {};
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        if (ggml_type_is_exl3(w->type)) {
            return {};
        }
        ggml_tensor * experts = pimpl->get_experts(w);
        if (experts == nullptr) {
            return {};
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * b = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id(ctx0, experts, b, selected_experts))) {
            return {};
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }
    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * fixed = pimpl->layers[il].device_map;
    ggml_tensor * slots = ggml_get_rows(ctx0, fixed ? fixed : slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return {};
    }
    // GET_ROWS consumes only src[0:2]. Keep the host weight as the split trigger.
    if (fixed) { slots->src[2] = slot_map; }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // keep gate and up matmuls adjacent (views visited before either MUL_MAT_ID) so gate/up/GLU can fuse
    if (layer.gate_exps && layer.up_exps) {
        ggml_build_forward_order(g.gf, pimpl->get_experts(layer.gate_exps));
        ggml_build_forward_order(g.gf, pimpl->get_experts(layer.up_exps));
    }

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

void llama_moe_cache::set_parallel_ffn(ggml_tensor * tensor) const {
    pimpl->parallel_ffn = tensor;
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        if (pimpl->parallel_ffn != nullptr) {
            ggml_build_forward_expand(g.gf, pimpl->parallel_ffn);
        }
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        if (!pimpl->devices[pimpl->groups[pimpl->layers[lookup.il].ig].id].simple_backends.empty()) {
            // Merge after the GPU AllReduce; the CPU result is mirrored once.
            ggml_backend_sched_set_tensor_backend(g.sched, experts, pimpl->backend(lookup.il));
        }
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    if (pimpl->layers[lookup.il].device_map) {
        ggml_format_name(experts, "moe_cache.region_end-%d", lookup.il);
    }
    return experts;
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

bool llama_moe_cache::copy_experts_meta(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, const std::vector<bool> & used) {
    return pimpl->copy_experts_meta(backend, w, dst, used);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            if (d.simple_backends.empty()) {
                res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
            } else {
                for (size_t j = 0; j < d.simple_backends.size(); ++j) {
                    res[ggml_backend_get_default_buffer_type(d.simple_backends[j])] += d.simple_sizes[j];
                }
            }
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    return res;
}
