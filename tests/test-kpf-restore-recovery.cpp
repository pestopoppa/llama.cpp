// Unit/regression test for KPF-RESTORE-RECOVERY:
// Destination-only error recovery for ON_DEVICE (and host) sequence state checkpoints.
//
// Verifies across pure-attention (llama_kv_cache, unified and non-unified) and
// hybrid attention+GDN (llama_memory_hybrid = llama_kv_cache + llama_memory_recurrent)
// models, in forward slot order, reverse slot order, and on a new sequence ID:
//   1. Valid restores succeed (bit-exact destination state & logits, neighbor unchanged).
//   2. Absent-storage failures return 0 cleanly (no GGML_ASSERT / GGML_ABORT), remove
//      ONLY the failed destination sequence, execute 0 deferred writes, and preserve
//      every neighbor hash + decode logits bit-identically.
//   3. Truncated-header / bad-magic failures return 0 cleanly (no uncaught exception),
//      remove ONLY the failed destination, execute 0 deferred writes, and preserve
//      every neighbor hash + decode logits bit-identically.
//   4. Partial-read / mid-stream corruption / trailing-bytes / stale-storage failures
//      return 0 cleanly (no ~llama_io_read_device flush or GGML_ASSERT(buf_size == 0)),
//      remove ONLY the failed destination across all sub-caches, execute 0 deferred
//      writes (verified byte-for-byte across every backing K/V/R/S/P tensor), and
//      preserve every neighbor hash + decode logits bit-identically.

#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"

#include "llama-arch.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-recurrent.h"
#include "llama-model-saver.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

// -----------------------------------------------------------------------------
// Minimal self-contained SHA-256 for exact survivor & tensor hashes
// -----------------------------------------------------------------------------

struct sha256_ctx {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    uint64_t total_bits = 0;
    uint8_t  buf[64]    = {};
    size_t   buf_len    = 0;

    static uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const uint8_t block[64]) {
        static constexpr uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t) block[i * 4] << 24) | ((uint32_t) block[i * 4 + 1] << 16) |
                   ((uint32_t) block[i * 4 + 2] << 8) | ((uint32_t) block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1    = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch    = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0    = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj   = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t * data, size_t len) {
        total_bits += (uint64_t) len * 8u;
        size_t i = 0;
        if (buf_len > 0) {
            const size_t take = std::min(len, 64u - buf_len);
            std::memcpy(buf + buf_len, data, take);
            buf_len += take;
            i += take;
            if (buf_len == 64) {
                compress(buf);
                buf_len = 0;
            }
        }
        while (i + 64 <= len) {
            compress(data + i);
            i += 64;
        }
        if (i < len) {
            buf_len = len - i;
            std::memcpy(buf, data + i, buf_len);
        }
    }

    std::string final_hex() {
        buf[buf_len++] = 0x80u;
        if (buf_len > 56) {
            std::memset(buf + buf_len, 0, 64 - buf_len);
            compress(buf);
            buf_len = 0;
        }
        std::memset(buf + buf_len, 0, 56 - buf_len);
        for (int i = 0; i < 8; ++i) {
            buf[56 + i] = (uint8_t) (total_bits >> (56 - 8 * i));
        }
        compress(buf);
        char hex[65];
        for (int i = 0; i < 8; ++i) {
            std::snprintf(hex + i * 8, 9, "%08x", h[i]);
        }
        hex[64] = '\0';
        return std::string(hex);
    }
};

static std::string sha256_bytes(const uint8_t * data, size_t len) {
    sha256_ctx ctx;
    if (len > 0) {
        ctx.update(data, len);
    }
    return ctx.final_hex();
}

static std::string sha256_floats(const std::vector<float> & v) {
    return sha256_bytes(reinterpret_cast<const uint8_t *>(v.data()), v.size() * sizeof(float));
}

// -----------------------------------------------------------------------------
// Synthetic CPU models (pure-attention Llama and hybrid attention+GDN Qwen3.5)
// -----------------------------------------------------------------------------

static bool silent_progress(float, void *) {
    return true;
}

static void init_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    size_t seed = *(const size_t *) userdata;
    seed ^= std::hash<std::string>{}(tensor->name);
    std::mt19937 gen(seed);

    const bool is_norm = std::strstr(tensor->name, "norm") != nullptr;
    std::normal_distribution<float> dis(is_norm ? 1.0f : 0.0f, is_norm ? 0.02f : 0.20f);

    const int64_t ne = ggml_nelements(tensor);
    if (tensor->type == GGML_TYPE_F32) {
        std::vector<float> tmp((size_t) ne);
        for (int64_t i = 0; i < ne; ++i) {
            tmp[(size_t) i] = dis(gen);
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp((size_t) ne);
        for (int64_t i = 0; i < ne; ++i) {
            tmp[(size_t) i] = ggml_fp32_to_fp16(dis(gen));
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("unexpected synthetic tensor type %d", (int) tensor->type);
    }
}

static llama_model_ptr make_synthetic_llama_model(size_t seed) {
    gguf_context_ptr gctx(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_LLAMA, gctx.get());

    const uint32_t n_vocab = 64;
    const uint32_t n_ctx   = 128;
    const uint32_t n_embd  = 64;
    const uint32_t n_head  = 2;
    const uint32_t n_ff    = 128;
    const uint32_t n_layer = 2;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                  n_vocab);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         n_ff);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     n_head);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t devs[] = { cpu_dev, nullptr };

    llama_model_params mparams = llama_model_default_params();
    mparams.progress_callback = silent_progress;
    mparams.devices           = devs;

    size_t s = seed;
    return llama_model_ptr(llama_model_init_from_user(gctx.get(), init_tensor_data, &s, mparams));
}

static llama_model_ptr make_synthetic_qwen35_model(size_t seed) {
    gguf_context_ptr gctx(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_QWEN35, gctx.get());

    const uint32_t n_vocab = 64;
    const uint32_t n_ctx   = 128;
    const uint32_t n_embd  = 64;
    const uint32_t n_head  = 2;
    const uint32_t n_ff    = 128;
    const uint32_t n_layer = 4; // il=0 GDN, il=1 FA, il=2 GDN, il=3 FA
    const uint32_t hd      = n_embd / n_head;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_QWEN35));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                  n_vocab);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         n_ff);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     n_head);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,     uint32_t(2));
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,     std::vector<uint32_t>({ hd / 4, hd / 4, hd / 4, hd / 4 }));
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,             uint32_t(4));
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,              n_embd);
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,              hd);
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,          n_head);
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,             uint32_t(2));

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t devs[] = { cpu_dev, nullptr };

    llama_model_params mparams = llama_model_default_params();
    mparams.progress_callback = silent_progress;
    mparams.devices           = devs;

    size_t s = seed;
    return llama_model_ptr(llama_model_init_from_user(gctx.get(), init_tensor_data, &s, mparams));
}

// -----------------------------------------------------------------------------
// Memory inspection helpers (direct tensor snapshots & metadata verification)
// -----------------------------------------------------------------------------

struct tensor_snapshot {
    std::string name;
    std::vector<uint8_t> bytes;
};

static void collect_kv_tensors(const llama_kv_cache * kv, std::vector<ggml_tensor *> & out) {
    if (!kv) {
        return;
    }
    kv->get_mirror_tensors(out);
}

static void collect_recr_tensors(const llama_memory_recurrent * recr, std::vector<ggml_tensor *> & out) {
    if (!recr) {
        return;
    }
    for (ggml_tensor * t : recr->r_l) {
        if (t != nullptr) {
            out.push_back(t);
        }
    }
    for (ggml_tensor * t : recr->s_l) {
        if (t != nullptr) {
            out.push_back(t);
        }
    }
    for (ggml_tensor * t : recr->p_l) {
        if (t != nullptr) {
            out.push_back(t);
        }
    }
}

static std::vector<tensor_snapshot> snapshot_memory_tensors(llama_context * ctx) {
    llama_memory_t mem = llama_get_memory(ctx);
    std::vector<ggml_tensor *> tensors;

    if (auto * kv = dynamic_cast<llama_kv_cache *>(mem)) {
        collect_kv_tensors(kv, tensors);
    } else if (auto * hyb = dynamic_cast<llama_memory_hybrid *>(mem)) {
        collect_kv_tensors(hyb->get_mem_attn(), tensors);
        collect_recr_tensors(hyb->get_mem_recr(), tensors);
    } else if (auto * recr = dynamic_cast<llama_memory_recurrent *>(mem)) {
        collect_recr_tensors(recr, tensors);
    }

    std::vector<tensor_snapshot> snaps;
    snaps.reserve(tensors.size());
    for (ggml_tensor * t : tensors) {
        tensor_snapshot s;
        s.name = t->name;
        s.bytes.resize(ggml_nbytes(t));
        ggml_backend_tensor_get(t, s.bytes.data(), 0, s.bytes.size());
        snaps.push_back(std::move(s));
    }
    return snaps;
}

struct tensor_diff {
    size_t mutated_tensors = 0;
    size_t mutated_bytes   = 0;
};

static tensor_diff diff_memory_tensors(
        const std::vector<tensor_snapshot> & before,
        const std::vector<tensor_snapshot> & after) {
    tensor_diff d;
    if (before.size() != after.size()) {
        d.mutated_tensors = std::max(before.size(), after.size());
        d.mutated_bytes   = 1;
        return d;
    }
    for (size_t i = 0; i < before.size(); ++i) {
        const auto & a = before[i].bytes;
        const auto & b = after[i].bytes;
        if (a.size() != b.size()) {
            d.mutated_tensors++;
            d.mutated_bytes += std::max(a.size(), b.size());
            continue;
        }
        size_t diff_b = 0;
        for (size_t j = 0; j < a.size(); ++j) {
            if (a[j] != b[j]) {
                diff_b++;
            }
        }
        if (diff_b > 0) {
            d.mutated_tensors++;
            d.mutated_bytes += diff_b;
        }
    }
    return d;
}

static bool is_seq_removed_in_kv(const llama_kv_cache * kv, llama_seq_id seq_id) {
    if (!kv) {
        return true;
    }
    if (kv->seq_pos_min(seq_id) != -1 || kv->seq_pos_max(seq_id) != -1) {
        return false;
    }
    const auto & cells = kv->get_cells(seq_id);
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.is_empty(i) && cells.seq_has(i, seq_id)) {
            return false;
        }
    }
    return true;
}

static bool is_seq_removed_in_recr(const llama_memory_recurrent * recr, llama_seq_id seq_id) {
    if (!recr) {
        return true;
    }
    if (recr->seq_pos_min(seq_id) != -1 || recr->seq_pos_max(seq_id) != -1) {
        return false;
    }
    if (seq_id >= 0 && (size_t) seq_id < recr->cells.size() && recr->cells[seq_id].tail != -1) {
        return false;
    }
    for (const auto & c : recr->cells) {
        if (c.has_seq_id(seq_id)) {
            return false;
        }
    }
    return true;
}

static bool is_seq_completely_removed(llama_context * ctx, llama_seq_id seq_id) {
    llama_memory_t mem = llama_get_memory(ctx);
    if (llama_memory_seq_pos_min(mem, seq_id) != -1 || llama_memory_seq_pos_max(mem, seq_id) != -1) {
        return false;
    }
    if (auto * kv = dynamic_cast<llama_kv_cache *>(mem)) {
        return is_seq_removed_in_kv(kv, seq_id);
    }
    if (auto * hyb = dynamic_cast<llama_memory_hybrid *>(mem)) {
        return is_seq_removed_in_kv(hyb->get_mem_attn(), seq_id) &&
               is_seq_removed_in_recr(hyb->get_mem_recr(), seq_id);
    }
    if (auto * recr = dynamic_cast<llama_memory_recurrent *>(mem)) {
        return is_seq_removed_in_recr(recr, seq_id);
    }
    return true;
}

static std::vector<uint8_t> save_seq_host(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags = 0) {
    const size_t sz = llama_state_seq_get_size_ext(ctx, seq_id, flags);
    std::vector<uint8_t> buf(sz);
    const size_t n = llama_state_seq_get_data_ext(ctx, buf.data(), buf.size(), seq_id, flags);
    if (n != sz) {
        return {};
    }
    return buf;
}

static std::string seq_state_hash(llama_context * ctx, llama_seq_id seq_id) {
    auto buf = save_seq_host(ctx, seq_id, LLAMA_STATE_SEQ_FLAGS_NONE);
    return sha256_bytes(buf.data(), buf.size());
}

static bool decode_tokens_seq(
        llama_context * ctx,
        llama_seq_id seq_id,
        const std::vector<llama_token> & tokens,
        llama_pos pos_start,
        std::vector<float> * logits_out = nullptr) {
    llama_batch batch = llama_batch_init((int32_t) tokens.size(), 0, 1);
    for (size_t i = 0; i < tokens.size(); ++i) {
        common_batch_add(batch, tokens[i], pos_start + (llama_pos) i, { seq_id }, i + 1 == tokens.size());
    }
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    if (rc != 0) {
        return false;
    }
    if (logits_out) {
        const auto * vocab = llama_model_get_vocab(llama_get_model(ctx));
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);
        const float * logits = llama_get_logits_ith(ctx, -1);
        if (!logits) {
            return false;
        }
        logits_out->assign(logits, logits + n_vocab);
    }
    return true;
}

static llama_context_ptr make_ctx(llama_model * model, bool kv_unified) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = 128;
    cparams.n_batch         = 32;
    cparams.n_ubatch        = 32;
    cparams.n_seq_max       = 4;
    cparams.kv_unified      = kv_unified;
    cparams.n_threads       = 2;
    cparams.n_threads_batch = 2;
    return llama_context_ptr(llama_init_from_model(model, cparams));
}

// Compute baseline next-token logits for a sequence without mutating the primary context
static std::vector<float> probe_seq_logits_cloned(
        llama_model * model,
        bool kv_unified,
        llama_context * src_ctx,
        llama_seq_id seq_id,
        llama_token probe_tok) {
    auto host_state = save_seq_host(src_ctx, seq_id, LLAMA_STATE_SEQ_FLAGS_NONE);
    const llama_pos pmax = llama_memory_seq_pos_max(llama_get_memory(src_ctx), seq_id);
    if (host_state.empty() || pmax < 0) {
        return {};
    }
    auto tmp_ctx = make_ctx(model, kv_unified);
    if (!tmp_ctx) {
        return {};
    }
    const size_t nset = llama_state_seq_set_data_ext(
            tmp_ctx.get(), host_state.data(), host_state.size(), 0, LLAMA_STATE_SEQ_FLAGS_NONE);
    if (nset != host_state.size()) {
        return {};
    }
    std::vector<float> logits;
    if (!decode_tokens_seq(tmp_ctx.get(), 0, { probe_tok }, pmax + 1, &logits)) {
        return {};
    }
    return logits;
}

static float logits_max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size() || a.empty()) {
        return INFINITY;
    }
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

// -----------------------------------------------------------------------------
// Global test accounting
// -----------------------------------------------------------------------------

struct suite_stats {
    int total_cases               = 0;
    int passed_cases              = 0;
    int failed_cases              = 0;
    int valid_count               = 0;
    int failure_cases_tested      = 0;
    bool all_failed_dest_removed  = true;
    bool all_survivor_hashes_eq   = true;
    size_t total_deferred_writes_after_failure = 0;
};

static suite_stats g_stats;

static bool check_failure_case(
        const std::string & suite_name,
        const std::string & case_name,
        llama_model * model,
        bool kv_unified,
        llama_context * ctx,
        llama_seq_id dest_seq,
        const std::vector<llama_seq_id> & neighbors,
        const uint8_t * buf,
        size_t len,
        llama_state_seq_flags flags,
        const std::map<llama_seq_id, std::string> & expected_neighbor_hashes,
        const std::map<llama_seq_id, std::vector<float>> & expected_neighbor_logits,
        llama_token probe_tok) {
    g_stats.total_cases++;
    g_stats.failure_cases_tested++;

    const auto tensors_before = snapshot_memory_tensors(ctx);

    const size_t ret = llama_state_seq_set_data_ext(ctx, buf, len, dest_seq, flags);

    const auto tensors_after = snapshot_memory_tensors(ctx);
    const auto tdiff = diff_memory_tensors(tensors_before, tensors_after);

    const bool ret_zero     = (ret == 0);
    const bool dest_removed = is_seq_completely_removed(ctx, dest_seq);
    const bool zero_writes  = (tdiff.mutated_tensors == 0 && tdiff.mutated_bytes == 0);

    bool neighbors_ok = true;
    for (llama_seq_id nseq : neighbors) {
        const std::string cur_hash = seq_state_hash(ctx, nseq);
        if (cur_hash != expected_neighbor_hashes.at(nseq)) {
            neighbors_ok = false;
            fprintf(stderr, "  FAIL [%s/%s]: neighbor seq %d hash changed (%s != %s)\n",
                    suite_name.c_str(), case_name.c_str(), nseq,
                    cur_hash.c_str(), expected_neighbor_hashes.at(nseq).c_str());
        }
        const auto cur_logits = probe_seq_logits_cloned(model, kv_unified, ctx, nseq, probe_tok);
        const float ldiff = logits_max_abs_diff(cur_logits, expected_neighbor_logits.at(nseq));
        if (!(ldiff == 0.0f) || cur_logits != expected_neighbor_logits.at(nseq)) {
            neighbors_ok = false;
            fprintf(stderr, "  FAIL [%s/%s]: neighbor seq %d logits drifted (max_abs_diff=%g)\n",
                    suite_name.c_str(), case_name.c_str(), nseq, ldiff);
        }
    }

    if (!dest_removed) {
        g_stats.all_failed_dest_removed = false;
    }
    if (!neighbors_ok) {
        g_stats.all_survivor_hashes_eq = false;
    }
    g_stats.total_deferred_writes_after_failure += tdiff.mutated_tensors;

    const bool pass = ret_zero && dest_removed && zero_writes && neighbors_ok;
    if (pass) {
        g_stats.passed_cases++;
    } else {
        g_stats.failed_cases++;
    }

    printf("CASE suite=%s name=%s kind=failure dest=%d flags=%u ret=%zu dest_removed=%d deferred_mutated_tensors=%zu deferred_mutated_bytes=%zu survivor_hash_equal=%d status=%s\n",
           suite_name.c_str(), case_name.c_str(), dest_seq, (unsigned) flags, ret,
           dest_removed ? 1 : 0, tdiff.mutated_tensors, tdiff.mutated_bytes,
           neighbors_ok ? 1 : 0, pass ? "PASS" : "FAIL");
    fflush(stdout);
    return pass;
}

static bool check_valid_case(
        const std::string & suite_name,
        const std::string & case_name,
        llama_model * model,
        bool kv_unified,
        llama_context * ctx,
        llama_seq_id dest_seq,
        const std::vector<llama_seq_id> & neighbors,
        const std::vector<uint8_t> & buf,
        llama_state_seq_flags flags,
        const std::vector<float> & expected_dest_logits,
        const std::map<llama_seq_id, std::string> & expected_neighbor_hashes,
        llama_token probe_tok) {
    g_stats.total_cases++;

    const size_t ret = llama_state_seq_set_data_ext(ctx, buf.data(), buf.size(), dest_seq, flags);
    const bool ret_ok = (ret == buf.size() && ret > 0);

    const auto dest_logits = probe_seq_logits_cloned(model, kv_unified, ctx, dest_seq, probe_tok);
    const float ldiff = logits_max_abs_diff(dest_logits, expected_dest_logits);
    const bool logits_ok = (ldiff == 0.0f && dest_logits == expected_dest_logits);

    bool neighbors_ok = true;
    for (llama_seq_id nseq : neighbors) {
        const std::string cur_hash = seq_state_hash(ctx, nseq);
        if (cur_hash != expected_neighbor_hashes.at(nseq)) {
            neighbors_ok = false;
            fprintf(stderr, "  FAIL [%s/%s]: neighbor seq %d hash changed on valid restore\n",
                    suite_name.c_str(), case_name.c_str(), nseq);
        }
    }

    if (!neighbors_ok) {
        g_stats.all_survivor_hashes_eq = false;
    }

    const bool pass = ret_ok && logits_ok && neighbors_ok;
    if (pass) {
        g_stats.passed_cases++;
        g_stats.valid_count++;
    } else {
        g_stats.failed_cases++;
        fprintf(stderr, "  FAIL [%s/%s]: ret=%zu (expected %zu) logits_diff=%g neighbors_ok=%d\n",
                suite_name.c_str(), case_name.c_str(), ret, buf.size(), ldiff, neighbors_ok ? 1 : 0);
    }

    printf("CASE suite=%s name=%s kind=valid dest=%d flags=%u ret=%zu expected=%zu dest_logits_exact=%d survivor_hash_equal=%d status=%s\n",
           suite_name.c_str(), case_name.c_str(), dest_seq, (unsigned) flags,
           ret, buf.size(), logits_ok ? 1 : 0, neighbors_ok ? 1 : 0, pass ? "PASS" : "FAIL");
    fflush(stdout);
    return pass;
}

// Helper: populate two distinct slots (seq 0 with 4 tokens, seq 1 with 6 tokens)
static bool populate_two_slots(
        llama_context * ctx,
        const std::vector<llama_token> & toks0,
        const std::vector<llama_token> & toks1) {
    llama_memory_clear(llama_get_memory(ctx), true);
    if (!decode_tokens_seq(ctx, 0, toks0, 0)) {
        return false;
    }
    if (!decode_tokens_seq(ctx, 1, toks1, 0)) {
        return false;
    }
    return true;
}

static void run_suite(
        const std::string & suite_name,
        llama_model * model,
        bool kv_unified,
        bool is_hybrid,
        const std::string & only_case) {
    printf("=== Suite: %s (kv_unified=%d, hybrid=%d) ===\n",
           suite_name.c_str(), kv_unified ? 1 : 0, is_hybrid ? 1 : 0);
    fflush(stdout);

    // Distinct token sequences of DIFFERENT lengths (4 vs 6) so reverse-order
    // restore (seq 1 [6 tok] -> seq 0 [4 tok]) exercises dest_len < src_len!
    const std::vector<llama_token> toks_seq0 = { 5, 11, 23, 37 };
    const std::vector<llama_token> toks_seq1 = { 7, 13, 19, 29, 41, 53 };
    const std::vector<llama_token> toks_seq2 = { 3, 17, 31, 47, 59 };
    const std::vector<llama_token> toks_short = { 9, 21 };
    const llama_token probe_tok = 42;

    const auto want = [&](const std::string & cat) {
        return only_case.empty() || only_case == cat;
    };

    // Build baseline context, populate seq 0 and seq 1, and capture baseline hashes & logits
    auto ctx = make_ctx(model, kv_unified);
    if (!ctx || !populate_two_slots(ctx.get(), toks_seq0, toks_seq1)) {
        fprintf(stderr, "FATAL: failed to init/populate suite %s\n", suite_name.c_str());
        g_stats.failed_cases++;
        return;
    }

    const std::string hash_seq0_base = seq_state_hash(ctx.get(), 0);
    const std::string hash_seq1_base = seq_state_hash(ctx.get(), 1);
    const auto logits_seq0_base = probe_seq_logits_cloned(model, kv_unified, ctx.get(), 0, probe_tok);
    const auto logits_seq1_base = probe_seq_logits_cloned(model, kv_unified, ctx.get(), 1, probe_tok);

    // Verify seq 0 and seq 1 are genuinely distinct states
    if (hash_seq0_base == hash_seq1_base || logits_seq0_base == logits_seq1_base) {
        fprintf(stderr, "FATAL: seq 0 and seq 1 produced identical baseline states in %s\n", suite_name.c_str());
        g_stats.failed_cases++;
        return;
    }

    // Save ON_DEVICE checkpoints for seq 0 and seq 1 (NOTE: seq 3 is NEVER saved -> absent storage!)
    const auto dev_buf_seq0 = save_seq_host(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    const auto dev_buf_seq1 = save_seq_host(ctx.get(), 1, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    const auto host_buf_seq0 = save_seq_host(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE);

    if (dev_buf_seq0.size() < 16 || dev_buf_seq1.size() < 16 || host_buf_seq0.size() < 32) {
        fprintf(stderr, "FATAL: unexpected checkpoint sizes dev0=%zu dev1=%zu host0=%zu\n",
                dev_buf_seq0.size(), dev_buf_seq1.size(), host_buf_seq0.size());
        g_stats.failed_cases++;
        return;
    }

    printf("  baseline: dev_buf_seq0=%zu bytes, dev_buf_seq1=%zu bytes, host_buf_seq0=%zu bytes, "
           "seq0_hash=%.16s..., seq1_hash=%.16s...\n",
           dev_buf_seq0.size(), dev_buf_seq1.size(), host_buf_seq0.size(),
           hash_seq0_base.c_str(), hash_seq1_base.c_str());

    // -------------------------------------------------------------------------
    // 1. VALID RESTORE CASES (forward 0->1, new seq 0->2, reverse 1->0)
    // -------------------------------------------------------------------------
    if (want("valid")) {
        // 1a: Forward order: restore seq 0 ON_DEVICE into populated seq 1 (neighbor: seq 0)
        {
            const std::map<llama_seq_id, std::string> nh = { { 0, hash_seq0_base } };
            check_valid_case(suite_name, "valid_on_device_0_to_1",
                             model, kv_unified, ctx.get(), 1, { 0 },
                             dev_buf_seq0, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE,
                             logits_seq0_base, nh, probe_tok);
        }

        // 1b: New sequence ID: restore seq 0 ON_DEVICE into fresh seq 2 (neighbors: seq 0, seq 1)
        {
            const std::string hash_seq1_now = seq_state_hash(ctx.get(), 1);
            const std::map<llama_seq_id, std::string> nh = { { 0, hash_seq0_base }, { 1, hash_seq1_now } };
            check_valid_case(suite_name, "valid_on_device_0_to_new_seq2",
                             model, kv_unified, ctx.get(), 2, { 0, 1 },
                             dev_buf_seq0, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE,
                             logits_seq0_base, nh, probe_tok);
        }

        // 1c: Reverse slot order: re-populate (seq 0=4 tok, seq 1=6 tok), restore seq 1 -> seq 0 (dest_len < src_len!)
        {
            populate_two_slots(ctx.get(), toks_seq0, toks_seq1);
            const auto dev_buf_1_rev = save_seq_host(ctx.get(), 1, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
            const std::map<llama_seq_id, std::string> nh = { { 1, hash_seq1_base } };
            check_valid_case(suite_name, "valid_on_device_reverse_1_to_0",
                             model, kv_unified, ctx.get(), 0, { 1 },
                             dev_buf_1_rev, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE,
                             logits_seq1_base, nh, probe_tok);
        }

        // 1d: Hybrid PARTIAL_ONLY | ON_DEVICE valid restore (recurrent checkpoint)
        if (is_hybrid) {
            populate_two_slots(ctx.get(), toks_seq0, toks_seq1);
            // Save seq 0 PARTIAL_ONLY|ON_DEVICE (pos_max = toks_seq0.size()-1), advance seq 0 by 1 token,
            // restore recurrent state via PARTIAL_ONLY|ON_DEVICE, then trim extra attention KV position
            // (matches canonical speculative-checkpoint order: load_tgt PARTIAL_ONLY -> seq_rm(pos_max+1, -1)).
            const auto dev_partial_0 = save_seq_host(
                    ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
            decode_tokens_seq(ctx.get(), 0, { 12 }, (llama_pos) toks_seq0.size());
            const size_t nset_p = llama_state_seq_set_data_ext(
                    ctx.get(), dev_partial_0.data(), dev_partial_0.size(), 0,
                    LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
            const bool rm_ok = llama_memory_seq_rm(
                    llama_get_memory(ctx.get()), 0, (llama_pos) toks_seq0.size(), -1);
            const auto dest_logits_p = probe_seq_logits_cloned(model, kv_unified, ctx.get(), 0, probe_tok);
            const float ldiff_p = logits_max_abs_diff(dest_logits_p, logits_seq0_base);
            const bool logits_ok_p = (ldiff_p == 0.0f && dest_logits_p == logits_seq0_base);
            const bool neighbor_ok_p = (seq_state_hash(ctx.get(), 1) == hash_seq1_base);
            const bool pass_p = (nset_p == dev_partial_0.size() && nset_p > 0 && rm_ok && logits_ok_p && neighbor_ok_p);
            g_stats.total_cases++;
            if (pass_p) {
                g_stats.passed_cases++;
                g_stats.valid_count++;
            } else {
                g_stats.failed_cases++;
                if (!neighbor_ok_p) {
                    g_stats.all_survivor_hashes_eq = false;
                }
            }
            printf("CASE suite=%s name=valid_on_device_partial_only_0_to_0 kind=valid dest=0 flags=%u ret=%zu expected=%zu dest_logits_exact=%d survivor_hash_equal=%d status=%s\n",
                   suite_name.c_str(),
                   (unsigned) (LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE),
                   nset_p, dev_partial_0.size(), logits_ok_p ? 1 : 0, neighbor_ok_p ? 1 : 0,
                   pass_p ? "PASS" : "FAIL");
            fflush(stdout);
        }
    }

    // Re-establish clean two-slot fixture with saved ON_DEVICE checkpoints for seq 0 and seq 1
    auto reset_fixture = [&]() -> std::pair<std::vector<uint8_t>, std::vector<uint8_t>> {
        ctx = make_ctx(model, kv_unified);
        populate_two_slots(ctx.get(), toks_seq0, toks_seq1);
        auto b0 = save_seq_host(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
        auto b1 = save_seq_host(ctx.get(), 1, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
        return { std::move(b0), std::move(b1) };
    };

    const std::map<llama_seq_id, std::string> nh0 = { { 0, hash_seq0_base } };
    const std::map<llama_seq_id, std::vector<float>> nl0 = { { 0, logits_seq0_base } };
    const std::map<llama_seq_id, std::string> nh1 = { { 1, hash_seq1_base } };
    const std::map<llama_seq_id, std::vector<float>> nl1 = { { 1, logits_seq1_base } };

    // -------------------------------------------------------------------------
    // 2. ABSENT-STORAGE FAILURE CASES
    // -------------------------------------------------------------------------
    if (want("absent")) {
        // 2a: Valid magic + unsaved seq_id=3 on forward dest=1 (neighbor=0)
        {
            auto [b0, b1] = reset_fixture();
            std::vector<uint8_t> absent_buf = b0;
            const llama_seq_id missing_seq = 3;
            std::memcpy(absent_buf.data() + sizeof(uint32_t), &missing_seq, sizeof(missing_seq));
            check_failure_case(suite_name, "absent_storage_unsaved_seq3_to_dest1",
                               model, kv_unified, ctx.get(), 1, { 0 },
                               absent_buf.data(), absent_buf.size(), LLAMA_STATE_SEQ_FLAGS_ON_DEVICE,
                               nh0, nl0, probe_tok);
        }

        // 2b: Reverse slot order: absent seq_id=3 onto populated dest=0 (neighbor=1)
        {
            auto [b0, b1] = reset_fixture();
            std::vector<uint8_t> absent_buf = b1;
            const llama_seq_id missing_seq = 3;
            std::memcpy(absent_buf.data() + sizeof(uint32_t), &missing_seq, sizeof(missing_seq));
            check_failure_case(suite_name, "absent_storage_reverse_unsaved_seq3_to_dest0",
                               model, kv_unified, ctx.get(), 0, { 1 },
                               absent_buf.data(), absent_buf.size(), LLAMA_STATE_SEQ_FLAGS_ON_DEVICE,
                               nh1, nl1, probe_tok);
        }

        // 2c: Fresh context with ZERO mem_storage entries at all, referencing seq_id=0
        {
            auto fresh_ctx = make_ctx(model, kv_unified);
            populate_two_slots(fresh_ctx.get(), toks_seq0, toks_seq1);
            check_failure_case(suite_name, "absent_storage_empty_map_seq0_to_dest1",
                               model, kv_unified, fresh_ctx.get(), 1, { 0 },
                               dev_buf_seq0.data(), dev_buf_seq0.size(), LLAMA_STATE_SEQ_FLAGS_ON_DEVICE,
                               nh0, nl0, probe_tok);
        }

        // 2d: Stale/mismatched mem_storage: seq 0 saved at 4 tokens (b0_4), then overwritten
        //     in mem_storage[0] with 2 tokens; restoring stale b0_4 into populated dest=1 must
        //     fail cleanly inside flush() BEFORE any ggml_backend_tensor_copy executes!
        {
            auto [b0_4, b1] = reset_fixture();
            // Overwrite seq 0 temporarily to save a 2-token ON_DEVICE checkpoint into mem_storage[0],
            // then restore seq 0 back to its 4-token baseline via host state so neighbor hash matches.
            auto host_0 = save_seq_host(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE);
            llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, -1, -1);
            decode_tokens_seq(ctx.get(), 0, toks_short, 0);
            auto b0_2 = save_seq_host(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
            GGML_UNUSED(b0_2);
            llama_state_seq_set_data_ext(ctx.get(), host_0.data(), host_0.size(), 0, LLAMA_STATE_SEQ_FLAGS_NONE);

            check_failure_case(suite_name, "absent_storage_stale_mem_storage_mismatch_to_dest1",
                               model, kv_unified, ctx.get(), 1, { 0 },
                               b0_4.data(), b0_4.size(), LLAMA_STATE_SEQ_FLAGS_ON_DEVICE,
                               nh0, nl0, probe_tok);
        }
    }

    // -------------------------------------------------------------------------
    // 3. TRUNCATED-HEADER & BAD-MAGIC FAILURE CASES
    // -------------------------------------------------------------------------
    if (want("truncated")) {
        const std::vector<size_t> trunc_sizes = { 0, 2, 4, 6 };
        for (size_t tsz : trunc_sizes) {
            auto [b0, b1] = reset_fixture();
            const std::string cname = "truncated_header_len_" + std::to_string(tsz) + "_to_dest1";
            check_failure_case(suite_name, cname,
                               model, kv_unified, ctx.get(), 1, { 0 },
                               b0.data(), tsz, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE,
                               nh0, nl0, probe_tok);
        }

        // 3e: Bad magic (0xdeadbeef) on forward dest=1
        {
            auto [b0, b1] = reset_fixture();
            std::vector<uint8_t> bad_magic = b0;
            const uint32_t bogus = 0xdeadbeefu;
            std::memcpy(bad_magic.data(), &bogus, sizeof(bogus));
            check_failure_case(suite_name, "truncated_header_bad_magic_to_dest1",
                               model, kv_unified, ctx.get(), 1, { 0 },
                               bad_magic.data(), bad_magic.size(), LLAMA_STATE_SEQ_FLAGS_ON_DEVICE,
                               nh0, nl0, probe_tok);
        }

        // 3f: Reverse slot order truncated header (4 bytes) on dest=0 (neighbor=1)
        {
            auto [b0, b1] = reset_fixture();
            check_failure_case(suite_name, "truncated_header_reverse_len_4_to_dest0",
                               model, kv_unified, ctx.get(), 0, { 1 },
                               b1.data(), 4, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE,
                               nh1, nl1, probe_tok);
        }

        // 3g: New sequence ID (populated seq 2) with truncated header (2 bytes), preserving neighbors 0 and 1
        {
            auto [b0, b1] = reset_fixture();
            decode_tokens_seq(ctx.get(), 2, toks_seq2, 0);
            const std::map<llama_seq_id, std::string> nh01 = { { 0, hash_seq0_base }, { 1, hash_seq1_base } };
            const std::map<llama_seq_id, std::vector<float>> nl01 = { { 0, logits_seq0_base }, { 1, logits_seq1_base } };
            check_failure_case(suite_name, "truncated_header_new_seq2_len_2",
                               model, kv_unified, ctx.get(), 2, { 0, 1 },
                               b0.data(), 2, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE,
                               nh01, nl01, probe_tok);
        }

        // 3h: Null pointer with non-zero size
        {
            auto [b0, b1] = reset_fixture();
            check_failure_case(suite_name, "truncated_header_null_src_to_dest1",
                               model, kv_unified, ctx.get(), 1, { 0 },
                               nullptr, 16, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE,
                               nh0, nl0, probe_tok);
        }
    }

    // -------------------------------------------------------------------------
    // 4. PARTIAL-READ FAILURE CASES (including mid-stream AFTER rinfos queued!)
    // -------------------------------------------------------------------------
    if (want("partial")) {
        // 4a: Truncated right after 8-byte header (0 metadata bytes)
        {
            auto [b0, b1] = reset_fixture();
            check_failure_case(suite_name, "partial_read_after_header_len_8_to_dest1",
                               model, kv_unified, ctx.get(), 1, { 0 },
                               b0.data(), 8, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE,
                               nh0, nl0, probe_tok);
        }

        // 4b: Truncated mid-cell-metadata (e.g. 20 bytes)
        {
            auto [b0, b1] = reset_fixture();
            const size_t mid_meta = std::min<size_t>(20, b0.size() - 1);
            check_failure_case(suite_name, "partial_read_mid_meta_to_dest1",
                               model, kv_unified, ctx.get(), 1, { 0 },
                               b0.data(), mid_meta, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE,
                               nh0, nl0, probe_tok);
        }

        // 4c: Truncated mid-data-headers AFTER layer 0+ read_tensor calls are ALREADY queued in rinfos!
        //     Using L - 20 and L - 1 ensures multiple read_tensor() calls have already pushed into rinfos
        //     before EOF hits on a later layer (or on hybrid, after ALL attention K/V tensors are queued
        //     and recurrent state truncates mid-read!).
        {
            auto [b0, b1] = reset_fixture();
            const size_t mid_tensors = b0.size() > 24 ? (b0.size() - 20) : (b0.size() - 4);
            check_failure_case(suite_name, "partial_read_after_queued_rinfos_minus20_to_dest1",
                               model, kv_unified, ctx.get(), 1, { 0 },
                               b0.data(), mid_tensors, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE,
                               nh0, nl0, probe_tok);
        }

        // 4d: Truncated 1 byte before EOF (all tensors except final one already queued into rinfos!)
        {
            auto [b0, b1] = reset_fixture();
            check_failure_case(suite_name, "partial_read_minus1_byte_to_dest1",
                               model, kv_unified, ctx.get(), 1, { 0 },
                               b0.data(), b0.size() - 1, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE,
                               nh0, nl0, probe_tok);
        }

        // 4e: Corrupted tail byte (on unified/hybrid: final layer row-size header after queued rinfos;
        //     on non-unified: trailing stream cell_count = 0xff000000 -> tests OOM/bounds guard!)
        {
            auto [b0, b1] = reset_fixture();
            std::vector<uint8_t> corrupt = b0;
            corrupt.back() ^= 0xffu;
            check_failure_case(suite_name, "partial_read_corrupted_tail_header_to_dest1",
                               model, kv_unified, ctx.get(), 1, { 0 },
                               corrupt.data(), corrupt.size(), LLAMA_STATE_SEQ_FLAGS_ON_DEVICE,
                               nh0, nl0, probe_tok);
        }

        // 4e2: On non-unified (n_stream=4), also explicitly corrupt stream 0's final V header byte
        //      (12 bytes before end, skipping 3 trailing empty stream cell_counts) after K/V rinfos queued!
        if (!kv_unified) {
            auto [b0, b1] = reset_fixture();
            std::vector<uint8_t> corrupt = b0;
            if (corrupt.size() > 16) {
                corrupt[corrupt.size() - 13] ^= 0xffu;
            }
            check_failure_case(suite_name, "partial_read_corrupted_layer_header_after_rinfos_to_dest1",
                               model, kv_unified, ctx.get(), 1, { 0 },
                               corrupt.data(), corrupt.size(), LLAMA_STATE_SEQ_FLAGS_ON_DEVICE,
                               nh0, nl0, probe_tok);
        }

        // 4f: Trailing unread bytes (valid ON_DEVICE buffer + 4 extra bytes -> catches buf_size != 0 cleanly
        //     instead of crashing on GGML_ASSERT(buf_size == 0)!)
        {
            auto [b0, b1] = reset_fixture();
            std::vector<uint8_t> trailing = b0;
            trailing.push_back(0x11);
            trailing.push_back(0x22);
            trailing.push_back(0x33);
            trailing.push_back(0x44);
            check_failure_case(suite_name, "partial_read_trailing_bytes_to_dest1",
                               model, kv_unified, ctx.get(), 1, { 0 },
                               trailing.data(), trailing.size(), LLAMA_STATE_SEQ_FLAGS_ON_DEVICE,
                               nh0, nl0, probe_tok);
        }

        // 4g: Reverse slot order partial read after queued rinfos (dest=0, neighbor=1)
        {
            auto [b0, b1] = reset_fixture();
            check_failure_case(suite_name, "partial_read_reverse_minus1_to_dest0",
                               model, kv_unified, ctx.get(), 0, { 1 },
                               b1.data(), b1.size() - 1, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE,
                               nh1, nl1, probe_tok);
        }

        // 4h: New seq ID (populated seq 2) partial read after queued rinfos (neighbors=0,1)
        {
            auto [b0, b1] = reset_fixture();
            decode_tokens_seq(ctx.get(), 2, toks_seq2, 0);
            const std::map<llama_seq_id, std::string> nh01 = { { 0, hash_seq0_base }, { 1, hash_seq1_base } };
            const std::map<llama_seq_id, std::vector<float>> nl01 = { { 0, logits_seq0_base }, { 1, logits_seq1_base } };
            check_failure_case(suite_name, "partial_read_new_seq2_minus1",
                               model, kv_unified, ctx.get(), 2, { 0, 1 },
                               b0.data(), b0.size() - 1, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE,
                               nh01, nl01, probe_tok);

            // 4i: Post-failure recovery: validly restore seq 0 ON_DEVICE into seq 2 right after the failure!
            check_valid_case(suite_name, "valid_recovery_after_failure_0_to_seq2",
                             model, kv_unified, ctx.get(), 2, { 0, 1 },
                             b0, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE,
                             logits_seq0_base, nh01, probe_tok);
        }

        // 4j: Hybrid-specific: truncate EXACTLY at the start of the recurrent section (after attention KV
        //     completely succeeded and queued all attention rinfos) to prove hybrid drops mem_attn AND
        //     discards all queued attention deferred writes!
        if (is_hybrid) {
            auto [b0, b1] = reset_fixture();
            const auto b0_partial = save_seq_host(
                    ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
            // Full ON_DEVICE buffer = 8-byte header + attn_section + recr_section.
            // PARTIAL_ONLY ON_DEVICE buffer = 8-byte header + recr_section.
            // So truncating full b0 right inside recr_section (offset = b0.size() - (b0_partial.size() - 8) + 4)
            // completes ALL of mem_attn->state_read() and fails mid-mem_recr->state_read()!
            if (b0_partial.size() > 8 && b0.size() > b0_partial.size()) {
                const size_t recr_body_len = b0_partial.size() - 8;
                const size_t cut_mid_recr  = b0.size() - recr_body_len + std::min<size_t>(4, recr_body_len - 1);
                // Re-save full ON_DEVICE checkpoint into mem_storage[0] because PARTIAL_ONLY save replaced it
                auto b0_full = save_seq_host(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
                check_failure_case(suite_name, "partial_read_hybrid_attn_done_recr_truncated_to_dest1",
                                   model, kv_unified, ctx.get(), 1, { 0 },
                                   b0_full.data(), cut_mid_recr, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE,
                                   nh0, nl0, probe_tok);
            }
        }
    }

    // -------------------------------------------------------------------------
    // 5. HOST-MODE PARTIAL-READ DEFERRED-WRITE DISCARD CASE (PR #27530)
    // -------------------------------------------------------------------------
    if (want("partial-host")) {
        auto [b0, b1] = reset_fixture();
        GGML_UNUSED(b0);
        GGML_UNUSED(b1);
        const auto h0 = save_seq_host(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE);
        // Truncate 4 bytes before EOF: every earlier K/V/R/S tensor has already been queued
        // into llama_io_read_host::rinfos; the final tensor read throws EOF.
        // Pre-fix: ~llama_io_read_host() STILL flushes all queued rinfos into dest cells!
        // Post-fix: io->discard() drops all queued rinfos -> 0 mutated tensors, 0 mutated bytes!
        check_failure_case(suite_name, "partial_read_host_deferred_discard_to_dest1",
                           model, kv_unified, ctx.get(), 1, { 0 },
                           h0.data(), h0.size() - 4, LLAMA_STATE_SEQ_FLAGS_NONE,
                           nh0, nl0, probe_tok);
    }
}

} // namespace

int main(int argc, char ** argv) {
    std::string only_case;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--case") == 0 && i + 1 < argc) {
            only_case = argv[++i];
        }
    }

    ggml_backend_load_all();

    auto llama_model  = make_synthetic_llama_model(20261201u);
    auto qwen35_model = make_synthetic_qwen35_model(20261202u);

    if (!llama_model || !qwen35_model) {
        fprintf(stderr, "FATAL: failed to construct synthetic CPU test models\n");
        return 1;
    }

    run_suite("llama_kv_unified",    llama_model.get(),  true,  false, only_case);
    run_suite("llama_kv_nonunified", llama_model.get(),  false, false, only_case);
    run_suite("qwen35_hybrid",       qwen35_model.get(), true,  true,  only_case);

    printf("\nSUMMARY total_cases=%d passed_cases=%d failed_cases=%d valid_count=%d "
           "failure_cases_tested=%d failed_destination_removed=%s survivor_hash_equal=%s "
           "deferred_writes_after_failure=%zu\n",
           g_stats.total_cases,
           g_stats.passed_cases,
           g_stats.failed_cases,
           g_stats.valid_count,
           g_stats.failure_cases_tested,
           g_stats.all_failed_dest_removed ? "true" : "false",
           g_stats.all_survivor_hashes_eq ? "true" : "false",
           g_stats.total_deferred_writes_after_failure);

    const bool ok =
        g_stats.failed_cases == 0 &&
        g_stats.total_cases > 0 &&
        (only_case.empty() ? (g_stats.valid_count >= 2 && g_stats.failure_cases_tested > 0) : true) &&
        g_stats.all_failed_dest_removed &&
        g_stats.all_survivor_hashes_eq &&
        g_stats.total_deferred_writes_after_failure == 0;

    return ok ? 0 : 1;
}
