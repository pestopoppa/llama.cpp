#pragma once

#include "speculative-tree.h"
#include "../src/llama-dtree-unified.h"
#include "../src/llama-kv-cache-iswa.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <vector>

// The committed anchor occupies column zero. DFlash2 candidate IDs are unchanged.
struct common_pastree16 {
    static constexpr int width = 16;
    using columns = std::array<int32_t, width>;
    using tokens  = std::array<llama_token, width>;

    columns parent{};
    columns depth{};
    std::array<uint16_t, width> ancestor_mask{};

    bool init(const columns & parents) {
        if (parents[0] != -1) {
            return false;
        }
        for (int i = 1; i < width; ++i) {
            if (parents[i] < 0 || parents[i] >= i) {
                return false;
            }
        }
        parent = parents;
        depth[0] = 0;
        ancestor_mask[0] = 1;
        for (int i = 1; i < width; ++i) {
            depth[i] = depth[parent[i]] + 1;
            ancestor_mask[i] = uint16_t(ancestor_mask[parent[i]] | (1u << i));
        }
        return true;
    }

    bool init(const common_dtree_flat & tree, tokens & ids) {
        if (tree.tokens.size() != width || tree.parent.size() != width) {
            return false;
        }
        columns parents;
        std::copy(tree.parent.begin(), tree.parent.end(), parents.begin());
        if (!init(parents)) {
            return false;
        }
        std::copy(tree.tokens.begin(), tree.tokens.end(), ids.begin());
        return true;
    }

    // Negative key indices denote prefix positions relative to the anchor.
    bool visible(int query, int key, int window = 0) const {
        if (query < 0 || query >= width || !ancestor_mask[query] || key >= width || window < 0) {
            return false;
        }
        if (key >= 0 && !(ancestor_mask[query] & (1u << key))) {
            return false;
        }
        return !window || (key < 0 ? key : depth[key]) > depth[query] - window;
    }

    bool verify(llama_context * ctx, llama_seq_id seq, llama_pos base, const tokens & ids) const {
        if (!ctx || !ancestor_mask[0] || base < 0 || base > std::numeric_limits<llama_pos>::max() - (width - 1) ||
                llama_n_ubatch(ctx) < width || llama_n_batch(ctx) < width) {
            return false;
        }
        const auto * model = llama_get_model(ctx);
        if (llama_model_is_recurrent(model) || llama_model_is_hybrid(model)) {
            const uint32_t slots = llama_n_rs_seq(ctx) + 1;
            if (slots < width || llama_n_ubatch(ctx) <= slots) {
                return false;
            }
        }
        // The backend overlays the tree mask on the SWA prefix mask. All tree
        // ancestors must fit the window or this overlay would unmask expired keys.
        const int window = llama_model_n_swa(model);
        if (window > 0 && *std::max_element(depth.begin(), depth.end()) >= window) {
            return false;
        }
        llama_batch batch = llama_batch_init(width, 0, 1);
        columns parents = parent;
        batch.parent = parents.data();
        batch.n_tokens = width;
        for (int i = 0; i < width; ++i) {
            batch.token[i] = ids[i];
            batch.pos[i] = base + depth[i];
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = seq;
            batch.logits[i] = 1;
        }
        const int rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        return rc == 0;
    }

    // A leaf and its mask identify the complete accepted path, including the anchor.
    int greedy_leaf(llama_context * ctx, const tokens & ids, llama_token & bonus) const {
        const int n = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
        int leaf = 0;
        for (;;) {
            const float * logits = llama_get_logits_ith(ctx, leaf);
            if (!logits || n <= 0) {
                return -1;
            }
            bonus = common_dtree_row_argmax(logits, n);
            int next = leaf + 1;
            while (next < width && (parent[next] != leaf || ids[next] != bonus)) {
                ++next;
            }
            if (next == width) {
                return leaf;
            }
            leaf = next;
        }
    }

    int path(int leaf, columns & out) const {
        if (leaf < 0 || leaf >= width) {
            return 0;
        }
        int n = 0;
        for (int i = 0; i <= leaf; ++i) {
            if (ancestor_mask[leaf] & (1u << i)) {
                out[n++] = i;
            }
        }
        return n;
    }

    // Native tree_accept drops rejected KV cells and selects the leaf's recurrent snapshot.
    bool commit(llama_memory_t mem, llama_seq_id seq, int leaf) const {
        columns keep;
        const int n = path(leaf, keep);
        if (!mem || !n) {
            return false;
        }
        // split_equal normally strips parents from a chain.
        if (depth.back() == width - 1 && !llama_dtree_unified_chain_enabled()) {
            const llama_pos last = llama_memory_seq_pos_max(mem, seq);
            return last >= width - 1 && (n == width || llama_memory_seq_rm(mem, seq, last - (width - n) + 1, -1));
        }
        // The interleaved SWA wrapper does not implement tree_accept.
        if (auto * kv = dynamic_cast<llama_kv_cache_iswa *>(mem)) {
            return llama_memory_tree_accept(kv->get_base(), seq, keep.data(), n) &&
                   llama_memory_tree_accept(kv->get_swa(),  seq, keep.data(), n);
        }
        return llama_memory_tree_accept(mem, seq, keep.data(), n);
    }

    // Optional CPU compaction through the sequence format preserves packed KV blocks.
    static bool compact(llama_context * ctx, llama_seq_id seq, std::vector<uint8_t> & scratch) {
        scratch.resize(llama_state_seq_get_size(ctx, seq));
        const size_t n = scratch.size();
        return n && llama_state_seq_get_data(ctx, scratch.data(), n, seq) == n &&
                    llama_state_seq_set_data(ctx, scratch.data(), n, seq) == n;
    }
};
