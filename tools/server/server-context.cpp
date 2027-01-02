#include "server-pit.h"
#include "server-swa-reuse.h"
#include "server-context.h"
#include "server-mobius.h"
#include "server-chat.h"
#include "server-common.h"
#include "server-http.h"
#include "server-gen-ckpt.h"
#include "server-prefill-budget.h"
#include "server-prefill-order.h"
#include "server-task.h"
#include "server-queue.h"
#include "server-schema.h"
#include "server-stream.h"
#include "server-chunk-store.h"
#include "speculative-tree.h"
#include "server-chunk-recompute.h"
#include "server-spec-replay.h"
#include "server-spec-clamp.h"
#include "server-ckpt-policy.h"
#include "checkpoint-policy.h"
#include "server-staged-disk.hpp"

#include "build-info.h"
#include "common.h"
#include "fit.h"
#include "llama.h"
#include "../../src/llama-kv-compress.h"
#include "log.h"
#include "sampling.h"
#include "stopharm-probe.h"
#include "speculative.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <unordered_map>
#include <cerrno>
#include <numeric>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <cinttypes>
#include <exception>
#include <memory>
#include <filesystem>
#include <utility>
#include <cmath>
#include <fstream>
#include <condition_variable>
#include <mutex>
#include <atomic>
#include <thread>

// SPEC-ID-NOISE-2 Arm C: opt-in cb_eval node-hash dump. LLAMA_CB_EVAL_NODE_HASH=<jsonl path>.
// Unset/empty -> no callback is attached (zero overhead). Set -> every evaluated node of the
// target ("tgt") and draft ("dft") contexts is hashed (FNV-1a 64 over raw bytes) and appended as
// one JSONL line. `step` is a per-context graph counter: a new graph is detected when the first
// node name of the previous graph re-appears (graph order is deterministic per build).
#include "ggml-backend.h"
#include <cstdio>
namespace {
struct node_hash_state {
    std::string tag;
    std::string first_name;
    int64_t step    = -1;
    int64_t seq_idx = 0;
    std::vector<uint8_t> buf;
};
static std::mutex g_node_hash_mtx;
static FILE *     g_node_hash_fp = nullptr;

static const char * node_hash_path() {
    const char * p = getenv("LLAMA_CB_EVAL_NODE_HASH");
    return (p && *p) ? p : nullptr;
}

static bool node_hash_cb(struct ggml_tensor * t, bool ask, void * ud) {
    if (ask) {
        return true;
    }
    auto * st = static_cast<node_hash_state *>(ud);
    const size_t nb = ggml_nbytes(t);
    const uint8_t * p = nullptr;
    std::lock_guard<std::mutex> lk(g_node_hash_mtx);
    if (!g_node_hash_fp) {
        return true;
    }
    if (st->step < 0 || st->first_name == t->name) {
        st->step++;
        st->seq_idx    = 0;
        st->first_name = t->name;
    }
    if (t->buffer && !ggml_backend_buffer_is_host(t->buffer)) {
        st->buf.resize(nb);
        ggml_backend_tensor_get(t, st->buf.data(), 0, nb);
        p = st->buf.data();
    } else {
        p = static_cast<const uint8_t *>(t->data);
    }
    uint64_t h = 1469598103934665603ULL;
    if (p) {
        for (size_t i = 0; i < nb; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    }
    fprintf(g_node_hash_fp,
            "{\"ctx\":\"%s\",\"step\":%" PRId64 ",\"seq_idx\":%" PRId64 ",\"name\":\"%s\",\"op\":\"%s\","
            "\"ne\":[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "],\"bytes\":%zu,\"hash_hex\":\"%016" PRIx64 "\"}\n",
            st->tag.c_str(), st->step, st->seq_idx++, t->name, ggml_op_desc(t),
            t->ne[0], t->ne[1], t->ne[2], t->ne[3], nb, p ? h : 0);
    fflush(g_node_hash_fp);
    return true;
}

// Attaches the hook to `params` if LLAMA_CB_EVAL_NODE_HASH is set; no-op otherwise.
static void node_hash_attach(common_params & params, const char * tag) {
    const char * path = node_hash_path();
    if (!path) {
        return;
    }
    {
        std::lock_guard<std::mutex> lk(g_node_hash_mtx);
        if (!g_node_hash_fp) {
            g_node_hash_fp = fopen(path, "a");
        }
        if (!g_node_hash_fp) {
            LOG_ERR("LLAMA_CB_EVAL_NODE_HASH: cannot open '%s'\n", path);
            return;
        }
    }
    auto * st = new node_hash_state(); // lives for the process lifetime
    st->tag = tag;
    params.cb_eval           = node_hash_cb;
    params.cb_eval_user_data = st;
    LOG_INF("LLAMA_CB_EVAL_NODE_HASH: hashing %s nodes -> %s\n", tag, path);
}
} // namespace

// INF-70 E2a: exactness modes for greedy speculative verification, read once from LLAMA_SPEC_EXACT.
// On a target whose multi-token forward is not row-exact against its single-token forward (qwen4exp:
// the 36 GDN layers run the chunked kernel for n_seq_tokens > 1 and the autoregressive kernel for
// == 1, so no row of a verification batch is computed the way plain decode computes it), a batched
// row can put a different token first than plain decode would. The three shapes trade speculative
// throughput for exactness in different amounts:
//   drop     - emit the verified tokens only, never the batch's bonus row; the last verified token is
//              re-decoded as the next round's first row. On a FULL-rollback context this costs a
//              checkpoint restore plus a prefix re-decode per fully accepted round.
//   redecode - as drop, then decode the last verified token alone and take the bonus token from that
//              single-token row (one more target pass per round).
//   serial   - verify every draft token with its own single-token decode (the DSpark serial path,
//              opened to every drafter at temp 0). Exact by construction; no batching benefit.
//
// INF-77 DS41-T5/C1: the FOURTH shape runs the other way. Every mode above buys exactness by
// giving up batching; `batched-greedy-inexact` gives up exactness to get the batching back. It
// forces the BATCHED verification path at temp <= 0 even where use_serial_speculative_verify()
// would otherwise select serial (an RS-rollback context with a DSpark drafter). It changes no
// other behaviour: the path it selects is byte-for-byte the code that already runs every temp > 0
// request, rollback included. It is a MEASUREMENT INSTRUMENT for "what does greedy output actually
// cost if verification is batched", not a serving default -- greedy continuation is NOT bit-exact
// under it. Mechanism: /mnt/raid0/llm/tmp/ds41-exactness/MECHANISM.md.
//
// Deliberately awkward to enable: the token is long, it is not a prefix or typo-neighbour of any
// other accepted value, and every unrecognised value falls back to SPEC_EXACT_OFF -- which for a
// DSpark/RS target still selects the SERIAL path. A typo therefore fails SAFE (exact, slow).
//   row      - preserve ordinary prompt/decode arithmetic and enable row-exact CPU kernels only
//              for a target batch whose rows are explicitly tracked speculative verification rows.
enum spec_exact_mode {
    SPEC_EXACT_OFF = 0,
    SPEC_EXACT_DROP,
    SPEC_EXACT_REDECODE,
    SPEC_EXACT_SERIAL,
    SPEC_EXACT_BATCHED_UNSAFE,
    SPEC_EXACT_ROW,
};

static const char * spec_exact_mode_name(spec_exact_mode m) {
    switch (m) {
        case SPEC_EXACT_DROP:           return "drop";
        case SPEC_EXACT_REDECODE:       return "redecode";
        case SPEC_EXACT_SERIAL:         return "serial";
        case SPEC_EXACT_BATCHED_UNSAFE: return "batched-greedy-inexact";
        case SPEC_EXACT_ROW:            return "row";
        default:                        return "off";
    }
}

static spec_exact_mode spec_exact_mode_from_env() {
    const char * v = getenv("LLAMA_SPEC_EXACT");
    if (v == nullptr || *v == 0 || strcmp(v, "off") == 0) {
        return SPEC_EXACT_OFF;
    }
    if (strcmp(v, "drop") == 0) {
        return SPEC_EXACT_DROP;
    }
    if (strcmp(v, "redecode") == 0) {
        return SPEC_EXACT_REDECODE;
    }
    if (strcmp(v, "serial") == 0) {
        return SPEC_EXACT_SERIAL;
    }
    // INF-77 DS41-C1. Spelled out in full on purpose; there is no short alias and no bare
    // "batched", so no existing launcher or muscle-memory value can reach it.
    if (strcmp(v, "batched-greedy-inexact") == 0) {
        return SPEC_EXACT_BATCHED_UNSAFE;
    }
    if (strcmp(v, "row") == 0) {
        return SPEC_EXACT_ROW;
    }
    LOG_WRN("unknown LLAMA_SPEC_EXACT=%s (expected off|drop|redecode|serial|row|batched-greedy-inexact), "
            "ignoring -- falling back to 'off', which keeps the EXACT (serial) greedy path\n", v);
    return SPEC_EXACT_OFF;
}

// upstream a14280f (#33373, #23268): a checkpoint restore dropped tokens the target had accepted - re-accept them
// rather than verify again (at temp 0 a re-verification of a differently shaped batch can flip a near-tie argmax)
static llama_tokens server_accept_replay(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);
    return spec_replay_accept<llama_token>(idxs, draft,
            [&](int32_t idx) { return common_sampler_sample(smpl, ctx, idx); },
            [&](llama_token id) { common_sampler_accept(smpl, id, true); });
}

static bool rowexact_threshold_configured() {
    const char * value = getenv("GGML_ROWEXACT_N");
    if (value == nullptr || *value == '\0') {
        return false;
    }

    char * end = nullptr;
    errno = 0;
    const long threshold = strtol(value, &end, 10);
    return errno == 0 && end != value && *end == '\0' && threshold > 0;
}

// GPU-ZOS-2 (experimental, default OFF): one knob, three separately gated tokens, read once from LLAMA_ZOS2.
// Design: epyc-root docs/design/gpu-zos-2-one-step-lag-design-20261024.md (sections 4 and 8).
//   lazy-save       (C1)  skip the per-round common_sampler_clone in batched speculative verification when no
//                         restore can read it (no checkpoint restore and no LLAMA_SPEC_EXACT drop/redecode).
//   greedy-fast     (C2a) exact greedy fast path for verification rows (common_sampler_sample_and_accept_n_greedy_fast).
//   overlap-process (C3)  run common_speculative_process (DFlash feature injection on ctx_dft) on a worker thread
//                         while the main thread samples the verification rows of a pure-verify batch.
// Grammar: comma-separated tokens, or `all`. Unset or empty = everything off; an unknown token warns and is ignored.
// With the knob unset every guarded site executes the champion statements in its else-branch.
struct zos2_knobs {
    bool lazy_save       = false;
    bool greedy_fast     = false;
    bool overlap_process = false;
};

static zos2_knobs zos2_knobs_parse() {
    zos2_knobs k;
    const char * v = getenv("LLAMA_ZOS2");
    if (v == nullptr || *v == 0) {
        return k;
    }
    std::string s(v);
    size_t pos = 0;
    while (pos <= s.size()) {
        size_t end = s.find(',', pos);
        if (end == std::string::npos) {
            end = s.size();
        }
        std::string tok = s.substr(pos, end - pos);
        // trim spaces
        while (!tok.empty() && isspace((unsigned char) tok.front())) { tok.erase(tok.begin()); }
        while (!tok.empty() && isspace((unsigned char) tok.back()))  { tok.pop_back(); }
        if (tok == "lazy-save") {
            k.lazy_save = true;
        } else if (tok == "greedy-fast") {
            k.greedy_fast = true;
        } else if (tok == "overlap-process") {
            k.overlap_process = true;
        } else if (tok == "all") {
            k.lazy_save = k.greedy_fast = k.overlap_process = true;
        } else if (!tok.empty()) {
            LOG_WRN("unknown LLAMA_ZOS2 token '%s' (expected lazy-save|greedy-fast|overlap-process|all), ignoring it\n", tok.c_str());
        }
        pos = end + 1;
    }
    return k;
}

// parsed once per process
static const zos2_knobs & zos2_knobs_get() {
    static const zos2_knobs k = zos2_knobs_parse();
    return k;
}

// GPU-ZOS-2 C3: one persistent worker that runs common_speculative_process(spec, batch) for one step at a time.
// The batch arrays are copied at submit, so the worker never reads the server batch. The main thread owns
// `in_flight`; `has_job`/`done`/`result`/`t_us` are exchanged under `mtx`. The thread starts on first use only.
struct zos2_process_worker {
    std::mutex              mtx;
    std::condition_variable cv;
    std::thread             th;
    bool started = false;
    bool stop    = false;
    bool has_job = false;
    bool done    = true;
    bool result  = true;
    int64_t t_us = 0;

    bool in_flight = false; // main thread only

    common_speculative * spec = nullptr;

    std::vector<llama_token>    token;
    std::vector<llama_pos>      pos;
    std::vector<int32_t>        n_seq_id;
    std::vector<llama_seq_id>   seq_id_flat;
    std::vector<llama_seq_id *> seq_id;
    std::vector<int8_t>         logits;
    llama_batch                 view = {};

    void run() {
        std::unique_lock<std::mutex> lock(mtx);
        while (true) {
            cv.wait(lock, [&] { return stop || has_job; });
            if (has_job) {
                has_job = false;
                lock.unlock();
                const int64_t t0 = ggml_time_us();
                bool ok = false;
                try {
                    ok = common_speculative_process(spec, view);
                } catch (const std::exception & e) {
                    LOG_ERR("GPU-ZOS-2: common_speculative_process threw on the worker: %s\n", e.what());
                    ok = false;
                }
                const int64_t t1 = ggml_time_us();
                lock.lock();
                result = ok;
                t_us   = t1 - t0;
                done   = true;
                cv.notify_all();
                continue;
            }
            if (stop) {
                return;
            }
        }
    }

    void submit(common_speculative * s, const llama_batch & b) {
        GGML_ASSERT(!in_flight);
        GGML_ASSERT(b.token != nullptr && b.embd == nullptr);

        const int32_t n = b.n_tokens;
        token.assign(b.token, b.token + n);
        pos.assign(b.pos, b.pos + n);
        n_seq_id.assign(b.n_seq_id, b.n_seq_id + n);
        logits.assign(b.logits, b.logits + n);
        seq_id_flat.clear();
        for (int32_t i = 0; i < n; ++i) {
            for (int32_t j = 0; j < b.n_seq_id[i]; ++j) {
                seq_id_flat.push_back(b.seq_id[i][j]);
            }
        }
        seq_id.resize(n);
        size_t off = 0;
        for (int32_t i = 0; i < n; ++i) {
            seq_id[i] = seq_id_flat.data() + off;
            off += b.n_seq_id[i];
        }
        view = { n, token.data(), nullptr, pos.data(), n_seq_id.data(), seq_id.data(), logits.data(), nullptr };

        {
            std::lock_guard<std::mutex> lock(mtx);
            if (!started) {
                started = true;
                th = std::thread([this] { run(); });
            }
            spec    = s;
            done    = false;
            has_job = true;
        }
        cv.notify_all();
        in_flight = true;
    }

    // wait for the in-flight job; returns its result (true when nothing was in flight)
    bool join(int64_t & t_process_us) {
        t_process_us = 0;
        if (!in_flight) {
            return true;
        }
        std::unique_lock<std::mutex> lock(mtx);
        cv.wait(lock, [&] { return done; });
        in_flight    = false;
        t_process_us = t_us;
        return result;
    }

    void shutdown() {
        int64_t t_unused = 0;
        if (in_flight && !join(t_unused)) {
            LOG_ERR("%s", "GPU-ZOS-2: an un-joined speculative process job failed at shutdown\n");
        }
        {
            std::lock_guard<std::mutex> lock(mtx);
            if (!started) {
                return;
            }
            stop = true;
        }
        cv.notify_all();
        if (th.joinable()) {
            th.join();
        }
        std::lock_guard<std::mutex> lock(mtx);
        started = false;
        stop    = false;
    }

    ~zos2_process_worker() {
        shutdown();
    }
};

// fix problem with std::min and std::max
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

using json = nlohmann::ordered_json;

constexpr int HTTP_POLLING_SECONDS = 1;

static llama_kv_compress_params make_server_expected_attention_params(const server_task & task);

static uint32_t server_n_outputs_max(const common_params & params) {
    const uint32_t n_batch  = params.n_batch;

    if (params.embedding ||
            (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED && params.pooling_type != LLAMA_POOLING_TYPE_NONE)) {
        return n_batch;
    }

    uint32_t n_outputs_per_seq = 1 + common_speculative_n_max(&params.speculative);
    // [AK-DTREE-2] batch mode: every tree column is an output row of the slot's single sequence
    if (params.speculative.draft_tree_nodes != 0 && params.speculative.draft_tree_mode == 1) {
        const int32_t cols = params.speculative.draft_tree_nodes > 0 ? params.speculative.draft_tree_nodes
                                                                     : params.speculative.draft.n_max + 10;
        n_outputs_per_seq = std::max<uint32_t>(n_outputs_per_seq, (uint32_t) cols);
    }

    const uint64_t n_outputs = (uint64_t) params.n_parallel * n_outputs_per_seq * params.speculative.tree_seqs_per_slot();

    return std::max<uint32_t>(1, std::min<uint64_t>(n_batch, n_outputs));
}

// state diagram: https://github.com/ggml-org/llama.cpp/pull/9283
enum slot_state {
    SLOT_STATE_IDLE,
    SLOT_STATE_WAIT_OTHER, // after assigning a task, but waiting for parent slot to process prompt
    SLOT_STATE_STARTED,    // after assigning a task and about to process prompt
    SLOT_STATE_PROCESSING_PROMPT,
    SLOT_STATE_DONE_PROMPT,
    SLOT_STATE_GENERATING,
};

struct server_slot; // forward declaration

struct server_batch {
    enum class phase { unknown, prefill, decode, verify };
    llama_batch batch;
    bool batch_rendered = false;

    struct token {
        int32_t id_slot;
        llama_token token;
        llama_pos pos;
        bool output;
        int32_t parent = -2; // [AK-DTREE-2] explicit tree parent (batch index, -1 root); -2 = chain (derived)
        phase work_phase = phase::unknown;
    };

    // [AK-DTREE-2] tree parents of the rendered batch (empty when no token carries an explicit parent)
    std::vector<int32_t> parent;
    mutable std::vector<int32_t> view_parent;
    std::vector<token> tokens;
    int32_t n_tokens_alloc = 0;

    // track if given slot can be batched with slots already in the batch
    server_slot * slot_batched = nullptr;

    float  alora_scale       = -1.0f;
    size_t alora_disabled_id = 0;

    server_batch() {
        batch.token = nullptr; // sentinel: uninitialized batch
    }

    ~server_batch() {
        if (batch.token != nullptr) {
            llama_batch_free(batch);
        }
    }

    void init(int32_t n_tokens_alloc) {
        this->n_tokens_alloc = n_tokens_alloc;
        batch = llama_batch_init(n_tokens_alloc, 0, 1);
        tokens.reserve(n_tokens_alloc);
    }

    bool add(int32_t id_slot, llama_token token, llama_pos pos, bool output, int32_t parent = -2, phase work_phase = phase::unknown) {
        GGML_ASSERT(batch.token != nullptr);
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, token, pos, output, parent, work_phase });
        return true;
    }

    void clear() {
        tokens.clear();
        common_batch_clear(batch);
        slot_batched      = nullptr;
        alora_scale       = -1.0f;
        alora_disabled_id = 0;
        batch_rendered    = false;
    }

    int32_t size() const {
        return (int32_t)tokens.size();
    }

    void set_output(int32_t idx, bool output) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].output = output;
    }

    void render() {
        GGML_ASSERT(batch.token != nullptr);
        common_batch_clear(batch);
        for (int32_t i = 0; i < size(); i++) {
            const auto & t = tokens[i];
            common_batch_add(batch, t.token, t.pos, { t.id_slot }, t.output);
        }
        // [AK-DTREE-2] a batch carrying a tree: every token gets a parent; tokens without an explicit one chain
        // to the previous token of their sequence (or are roots)
        parent.clear();
        bool any_tree = false;
        for (const auto & t : tokens) {
            any_tree |= t.parent != -2;
        }
        if (any_tree) {
            parent.resize(size());
            std::unordered_map<int32_t, int32_t> last;
            for (int32_t i = 0; i < size(); i++) {
                const auto & t = tokens[i];
                if (t.parent != -2) {
                    parent[i] = t.parent;
                } else {
                    auto it = last.find(t.id_slot);
                    parent[i] = (it != last.end() && tokens[it->second].pos + 1 == t.pos) ? it->second : -1;
                }
                last[t.id_slot] = i;
            }
        }
        batch_rendered = true;
    }

    llama_batch get_view(int32_t off, int32_t n_tokens) const {
        GGML_ASSERT(batch.token != nullptr);
        GGML_ASSERT(batch_rendered);
        GGML_ASSERT(off >= 0 && off < size());
        GGML_ASSERT(n_tokens > 0 && off + n_tokens <= size());

        llama_batch view = {
            n_tokens,
            batch.token    + off,
            nullptr,
            batch.pos      + off,
            batch.n_seq_id + off,
            batch.seq_id   + off,
            batch.logits   + off,
            nullptr,
        };

        if (!parent.empty()) {
            view_parent.resize(n_tokens);
            for (int32_t i = 0; i < n_tokens; ++i) {
                const int32_t p = parent[off + i];
                view_parent[i] = p >= off ? p - off : -1;
            }
            view.parent = view_parent.data();
        }

        return view;
    }
};

struct server_stopharm_state : common_stopharm_slot_state {
    size_t suffix_len = 0;
    bool serial = false;
    // Survives a checkpoint restore. Only the replay bonus needs a new event.
    std::vector<common_stopharm_step_event> events;
    llama_tokens tree_main; // original proposals for replaying rejection draws on a winning sibling
};

struct server_slot {
    int id;
    common_stopharm_mode stopharm_mode = COMMON_STOPHARM_OFF;
    double stopharm_tau = -1;
    std::unique_ptr<server_stopharm_state> stopharm;

    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr;

    // multimodal
    mtmd_context * mctx = nullptr;
    mtmd::batch_ptr mbatch = nullptr;

    // speculative decoding
    common_speculative * spec;

    llama_tokens spec_draft;
    std::vector<common_speculative_token_dist> spec_dists;
    std::vector<float> spec_draft_p; // SPEC-CONF.1: per-token drafter top-1 probability (budget on only)
    llama_tokens spec_prompt;
    std::vector<int32_t> spec_i_batch;
    common_prompt_checkpoint spec_ckpt;

    // INF50 / upstream #33373: the draft holds tokens the target already accepted before a checkpoint restore -
    // the next verification re-accepts them instead of verifying them again
    bool spec_is_replay = false;
    // INF50: observe-only rollback-streak watchdog (consecutive no-progress restores at the same position)
    spec_replay_watchdog spec_replay_wd { spec_replay_watchdog_max_from_env() };
    // [KPF-64-SNAPSLOT-COPY] the n-4 prompt checkpoint is owed after the decode of the final prompt chunk:
    // >= 0 holds the slot.prompt.n_tokens() the checkpoint must describe (N - 4); -1 = none owed
    int64_t snap_ckpt_n_tokens = -1;

    // AK-DTREE-1 (--draft-tree-nodes, path-row tree verify after Infernix): alternative draft paths of this
    // round, each verified as its own target sequence spec_tree_seq0 + k in the same decode
    std::vector<llama_tokens> spec_tree_alts;
    std::vector<std::vector<int32_t>> spec_tree_i_batch;
    llama_seq_id spec_tree_seq0 = -1;  // first alternative sequence id (-1: tree verify off)
    bool    spec_tree_live = false;    // alternative sequences were forked this iteration (cleanup pending)
    bool    spec_tree_batch = false;   // [AK-DTREE-2] verify the tree as one batch in this slot's sequence
    int32_t spec_tree_cols  = 0;       // [AK-DTREE-2] tree columns budgeted this round (batch mode pads to it)
    bool    spec_tree_batch_round = false; // [AK-DTREE-2] this round's verify was emitted as a tree batch
    std::vector<int32_t> spec_tree_cols_pending; // [AK-DTREE-2] winner's tree columns, committed after sampling
    int32_t spec_tree_arm  = -1;       // auto arm of the current round (-1: not timed)
    int64_t t_spec_tree_round = 0;
    int32_t spec_tree_emit[common_dtree_auto::N_ARMS] = { -1, -1, -1 };  // DTREE-B: per-arm emitted tokens of this round
    common_dtree_auto spec_tree_auto;  // per slot, kept across tasks (same model, same recipe)
    int32_t n_tree_rounds    = 0;      // rounds verified with >= 1 alternative path
    int32_t n_tree_alt_wins  = 0;      // rounds an alternative path was accepted
    int32_t n_tree_alt_extra = 0;      // tokens gained over the main path in those rounds
    int64_t n_tree_rrs_alt      = 0;   // SPEC-DTREE-SAMPLED-V2: rounds the RRS walk left the main chain via a sibling
    int64_t n_tree_alts_drafted = 0;   // SPEC-DTREE-SAMPLED-V2: sibling paths verified at T > 0
    int64_t n_tree_rrs_rounds   = 0;   // SPEC-DTREE-SAMPLED-V2: rounds decided by the RRS tree accept
    int64_t n_tree_rrs_noq      = 0;   // ... of which ran WITHOUT the main-chain draft dists (sample-and-compare downgrade)
    int64_t n_draft_nodes       = 0;   // drafted verify columns: main draft + sibling columns past the shared prefix
    llama_tokens       spec_tree_rrs_tokens; // SPEC-DTREE-SAMPLED-V2: this round's tokens decided by the RRS walk
    common_sampler_ptr spec_tree_rrs_smpl;   // ... and the sampler that accepted them (adopted by the accept pass)
    std::vector<std::vector<llama_token_data>> spec_tree_rrs_dists; // SPEC-PIT.1: target post-chain dists per RRS token (only when post_sampling_probs)

    // the target refused a partial rollback: its memory for this sequence was cleared and must be rebuilt
    // from prompt.tokens before the next decode (see rs_rebuild_slots)
    bool rs_rebuild = false;

    // TODO: move members that belong to the task (such as `generated_text`, `has_new_line`) to task_results_state
    //       see https://github.com/ggml-org/llama.cpp/pull/18283#issuecomment-3710175837
    std::unique_ptr<const server_task> task;
    std::unique_ptr<const server_task> task_prev; // used for debugging

    // used to determine the slot that has been used the longest
    int64_t t_last_used = -1;

    // generation props
    int32_t n_ctx       = 0;  // context size per slot
    int32_t n_keep      = 0;
    int32_t n_decoded   = 0;
    int32_t n_remaining = -1;
    int32_t i_batch     = -1;

    int32_t n_prompt_tokens_cache     = 0;
    int32_t n_prompt_tokens_processed = 0;

    size_t last_nl_pos = 0;

    std::string  generated_text;
    std::string  debug_generated_text;
    llama_tokens generated_tokens;

    std::vector<completion_token_output> generated_token_probs;

    bool has_next_token = true;
    bool has_new_line   = false;
    bool truncated      = false;

    stop_type stop;

    std::string stopping_word;

    // state
    slot_state state = SLOT_STATE_IDLE;

    server_prompt prompt;
    // Only a successful cold prefill can arm this; it is consumed at the next task.
    llama_tokens swa_cold_prefix;
    server_gen_ckpt_state gen_ckpt;

#ifdef LLAMA_LB7_PROBES
    int64_t lb7p_t_launch_us = 0; // UFH14-LB7.1: when process_single_task launched this slot's current task
#endif
    // chunk-KV reuse outcome of the current task (null = the task sent no kv_chunks); reported under timings.kv_chunks
    json chunk_report = nullptr;

    bool prompt_save(server_prompt_cache & prompt_cache, const server_prompt_cache_state * protect = nullptr) const {
        if (prompt.tokens.size() == 0) {
            return false;
        }

#ifdef LLAMA_LB7_PROBES
        const int64_t lb7p_t0 = ggml_time_us();
#endif
        // chunk-KV: an approximate state must never seed exact-prefix reuse from the prompt cache
        if (prompt.approx) {
            SLT_DBG(*this, "%s", "chunk-KV: approximate prompt state is not saved to the prompt cache\n");
            return false;
        }

        const size_t cur_size_tgt =           llama_state_seq_get_size_ext(ctx_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t cur_size_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;

        const size_t cur_size = cur_size_tgt + cur_size_dft;

        SRV_TRC(" - saving prompt with length %d, total state size = %.3f MiB (draft: %.3f MiB)\n",
                (int) prompt.tokens.size(), cur_size / (1024.0 * 1024.0), cur_size_dft / (1024.0 * 1024.0));

#ifdef LLAMA_LB7_PROBES
        const int64_t lb7p_t1 = ggml_time_us();
#endif
        auto * cur = prompt_cache.alloc(prompt, cur_size_tgt, cur_size_dft, protect);
        if (cur == nullptr && prompt_cache.spill_requested) {
            // the protected restore entry leaves no RAM headroom: write the outgoing state straight to disk
            common_state_data d_tgt;
            common_state_data d_dft;
            bool ok_spill = llama_state_seq_get_data_ext(ctx_tgt, d_tgt.resize_for_overwrite(cur_size_tgt), cur_size_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE) == cur_size_tgt;
            if (ok_spill && ctx_dft) {
                ok_spill = llama_state_seq_get_data_ext(ctx_dft, d_dft.resize_for_overwrite(cur_size_dft), cur_size_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) == cur_size_dft;
            }
            return ok_spill && prompt_cache.spill_state(prompt, d_tgt, d_dft);
        }
        if (cur == nullptr) {
#ifdef LLAMA_LB7_PROBES
            SRV_INF("lb7p: save slot=%d n_tok=%d t0_us=%lld bytes_tgt=%zu bytes_dft=%zu size_us=%lld alloc_us=%lld tgt_us=-1 dft_us=-1 ok=0\n",
                    id, (int) prompt.tokens.size(), (long long) lb7p_t0, cur_size_tgt, cur_size_dft,
                    (long long) (lb7p_t1 - lb7p_t0), (long long) (ggml_time_us() - lb7p_t1));
#endif
            return false;
        }

#ifdef LLAMA_LB7_PROBES
        const int64_t lb7p_t2 = ggml_time_us();
#endif
        // the buffers are not zero-filled, an incomplete state must not stay in the cache
        bool ok = llama_state_seq_get_data_ext(ctx_tgt, cur->data.main.resize_for_overwrite(cur_size_tgt), cur_size_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE) == cur_size_tgt;
#ifdef LLAMA_LB7_PROBES
        const int64_t lb7p_t3 = ggml_time_us();
#endif
        if (ok && ctx_dft) {
            ok = llama_state_seq_get_data_ext(ctx_dft, cur->data.drft.resize_for_overwrite(cur_size_dft), cur_size_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) == cur_size_dft;
        }
#ifdef LLAMA_LB7_PROBES
        // UFH14-LB7.1 probe: one line per completed save (idle-slot save or LRU victim save). tgt_us / dft_us wrap
        // the target / draft llama_state_seq_get_data call; the io_write line printed inside each call splits it.
        const int64_t lb7p_t4 = ggml_time_us();
        SRV_INF("lb7p: save slot=%d n_tok=%d t0_us=%lld bytes_tgt=%zu bytes_dft=%zu size_us=%lld alloc_us=%lld tgt_us=%lld dft_us=%lld ok=%d\n",
                id, (int) prompt.tokens.size(), (long long) lb7p_t0, cur_size_tgt, cur_size_dft,
                (long long) (lb7p_t1 - lb7p_t0), (long long) (lb7p_t2 - lb7p_t1),
                (long long) (lb7p_t3 - lb7p_t2), (long long) (lb7p_t4 - lb7p_t3), (int) ok);
#endif

        if (!ok) {
            SLT_ERR(*this, "%s", "failed to save the complete prompt state, dropping the prompt cache entry\n");
            prompt_cache.erase(cur);
        }

        return ok;
    }

    bool prompt_load(server_prompt_cache & prompt_cache, const server_tokens & tokens) {
        swa_cold_prefix.clear();
        bool res = prompt_cache.load(prompt, tokens, ctx_tgt, ctx_dft, id);
        content_changed();
        if (!res) {
            SLT_WRN(*this, "%s", "failed to load prompt from cache\n");
        }

        return res;
    }

    void prompt_clear() {
        swa_cold_prefix.clear();
        SLT_TRC(*this, "clearing prompt with %zu tokens\n", prompt.tokens.size());

        common_context_seq_rm(ctx_tgt, id, -1, -1);
        if (ctx_dft) {
            common_context_seq_rm(ctx_dft, id, -1, -1);
        }

        prompt.clear();

        kv_altered = false;

        content_changed();
        gen_ckpt.reset();
    }

    std::vector<common_adapter_lora_info> lora;
    int32_t alora_invocation_start = -1;

    // sampling
    json json_schema;

    common_sampler_ptr smpl;

    // HARNESS-PHASE-SAMPLER-SEAM-1: the sampler's temperature at the start of this decode round. An accept can switch
    // the phase mid-round, but the round's verify mode (serial / batched / greedy) must not change under it.
    float temp_round = 0.0f;

    float sampling_temp() const {
        return common_sampler_phase_enabled(smpl.get()) ? temp_round : task->params.sampling.temp;
    }

    llama_token sampled; // in speculative mode, this is the last accepted token

    // stats
    size_t n_sent_text = 0; // number of sent text character

    // TODO @ngxson : move all metrics to a sub-struct for clarity
    int64_t t_start_process_prompt;
    int64_t t_start_generation;
    int64_t t_print_last = 0;
    int32_t n_decoded_last = 0;

    double t_prompt_processing = 0.0; // ms
    double t_token_generation = 0.0;  // ms

    std::function<void(int /* id_slot */)> callback_on_release;

    // Speculative decoding stats
    int32_t n_draft_total = 0;      // Total draft tokens generated
    int32_t n_draft_accepted = 0;   // Draft tokens actually accepted
    int32_t n_draft_verif_steps = 0; // Total draft token verification steps by the target model
    int32_t n_spec_exact_extra = 0;  // INF-70 E2a: extra target tokens decoded by LLAMA_SPEC_EXACT drop/redecode
    std::vector<int32_t> n_accepted_per_pos; // Accepted tokens per draft position

    // [KPF-16] cross-slot prefix fork telemetry for the current task (set at launch, cleared in reset())
    bool         fork_enabled  = false; // --slot-fork-min-tokens > 0 and the memory supports it
    int32_t      fork_n_tokens = 0;     // prompt tokens taken from the fork (0 = no fork)
    int32_t      fork_src_slot = -1;
    const char * fork_src_kind = "none"; // none | checkpoint | end | kv

    // [KPF-11] the cached cells no longer equal a fresh prefill of prompt.tokens (context shift, KV compression
    // eviction): never a fork source. Cleared when the cells are rebuilt from position 0.
    bool kv_altered = false;

    // [P2] content epoch: bumped whenever tokens this slot already holds may stop being a prefix of its
    // content (clear, truncation below the cached length, --cache-ram load, fork-into, copy from a parent,
    // context shift, KV compression, slot restore). Pure appends (prompt chunks, generated tokens) and the
    // within-step speculative tail never bump it. Starts at 0; only increases.
    uint64_t content_epoch = 0;

    void content_changed() {
        content_epoch++;
    }

    void fork_reset() {
        fork_n_tokens = 0;
        fork_src_slot = -1;
        fork_src_kind = "none";
    }

    void reset() {
        SLT_DBG(*this, "%s", "\n");

        n_prompt_tokens_cache = 0;

        last_nl_pos    = 0;
        generated_text = "";
        has_new_line   = false;
        truncated      = false;
        stop           = STOP_TYPE_NONE;
        stopping_word  = "";
        n_sent_text    = 0;

        // A slot finishing during suffix injection still owns its speculative state.
        if (spec) {
            if (stopharm) {
                spec_draft_p.clear();
                spec_prompt.clear();
                spec_tree_cols_pending.clear();
                spec_tree_cols = 0;
                spec_tree_batch_round = false;
            }
            spec_draft.clear();
            spec_dists.clear();
            spec_i_batch.clear();
            spec_ckpt.clear();
            spec_tree_alts.clear();
            spec_is_replay = false;
            spec_replay_wd.reset();
            spec_tree_i_batch.clear();
            spec_tree_arm = -1;
        }
        generated_tokens.clear();
        generated_token_probs.clear();
        json_schema = json();

        // clear speculative decoding stats
        n_draft_total = 0;
        n_draft_accepted = 0;
        n_draft_verif_steps = 0;
        n_spec_exact_extra = 0;
        n_accepted_per_pos.clear();
        n_tree_rounds    = 0;
        n_tree_alt_wins  = 0;
        n_tree_alt_extra = 0;
        n_tree_rrs_alt      = 0;
        n_tree_alts_drafted = 0;
        n_tree_rrs_rounds   = 0;
        n_tree_rrs_noq      = 0;
        n_draft_nodes       = 0;
        spec_tree_rrs_tokens.clear();
        spec_tree_rrs_smpl.reset();
        spec_tree_rrs_dists.clear();

        fork_reset();

        task_prev = std::move(task);
        stopharm.reset();
        stopharm_mode = COMMON_STOPHARM_OFF;
        stopharm_tau = -1;
        task.reset();

        llama_set_sampler(ctx_tgt, id, nullptr);

        // clear alora start
        alora_invocation_start = -1;

        // clear multimodal state
        mbatch.reset();

        chunk_report = nullptr;
        gen_ckpt.reset();
    }

    void init_sampler() const {
        common_sampler_reset(smpl.get());

        if (!task->need_sampling()) {
            return;
        }

        const int64_t t_start = ggml_time_us();

        int n_text = 0;

        const bool phase = common_sampler_phase_enabled(smpl.get());
        llama_tokens phase_prompt;

        for (int i = 0; i < (int) prompt.tokens.size(); i++) {
            const llama_token id = prompt.tokens[i];

            if (phase) {
                phase_prompt.push_back(id);
            }

            if (id != LLAMA_TOKEN_NULL) {
                common_sampler_accept(smpl.get(), id, false);
                n_text++;
            }
        }

        if (phase) {
            common_sampler_phase_init(smpl.get(), phase_prompt);
            SLT_DBG(*this, "phase sampler: in_think = %d, temp = %.3f\n",
                    common_sampler_phase_in_think(smpl.get()), (double) common_sampler_get_temp(smpl.get()));
        }

        SLT_TRC(*this, "init sampler, took %0.2f ms, tokens: text = %d, total = %d\n",
                (ggml_time_us() - t_start) / 1000.0, n_text, (int) prompt.tokens.size());
    }

    bool need_embd() const {
        GGML_ASSERT(task);
        return task->need_embd() || (spec && common_speculative_need_embd(spec));
    }

    bool need_embd_nextn() const {
        GGML_ASSERT(task);
        return spec && common_speculative_need_embd_nextn(spec);
    }

    // if the context does not have a memory module then all embeddings have to be computed within a single ubatch
    // also we cannot split if the pooling would require any past tokens
    // (MTP supports splitting — uses task->need_embd() not need_embd())
    bool can_split() const {
        GGML_ASSERT(task);

        return
            !task->need_embd() ||
            (llama_get_memory(ctx_tgt) && llama_pooling_type(ctx_tgt) == LLAMA_POOLING_TYPE_LAST);
    }

    bool can_batch_with(server_slot & other_slot) const {
        GGML_ASSERT(task);

        return task->type == other_slot.task->type && are_lora_equal(lora, other_slot.lora);
    }

    bool has_budget(const common_params & global_params) {
        GGML_ASSERT(task);

        if (task->params.n_predict == -1 && global_params.n_predict == -1) {
            return true; // limitless
        }

        n_remaining = -1;

        if (task->params.n_predict != -1) {
            n_remaining = task->params.n_predict - n_decoded;
        } else if (global_params.n_predict != -1) {
            n_remaining = global_params.n_predict - n_decoded;
        }

        return n_remaining > 0; // no budget
    }

    bool is_processing() const {
        return state != SLOT_STATE_IDLE;
    }

    bool can_speculate() const {
        if (!spec) {
            return false;
        }
        if (!stopharm) {
            return true;
        }
        // Serial verify overwrites the rows before the walk. Finish a committed replay
        // even when its last token started the forced suffix.
        if (stopharm->serial) {
            return false;
        }
        return spec_is_replay || !stopharm->is_injecting_suffix(stopharm_mode, stopharm->suffix_len);
    }

    void add_token(const completion_token_output & token) {
        if (!is_processing()) {
            SLT_WRN(*this, "%s", "slot is not processing\n");
            return;
        }

        generated_token_probs.push_back(token);
    }

    // wide=true: cap for ngram-mod drafts (per-impl width), 0 if not widened
    int get_n_draft_max(bool wide = false) const {
        GGML_ASSERT(task);

        if (!can_speculate()) {
            return 0;
        }

        // determine the max draft that fits the current slot state
        // note: slot.prompt is not yet expanded with the `id` token sampled above
        //       also, need to leave space for 1 extra token to allow context shifts
        int n_draft_max = n_ctx - prompt.n_tokens() - 2;

        // The request may reduce the launch-time speculative budget, including
        // setting it to zero to disable speculation for this request.
        if (wide) {
            const int w = common_speculative_ngram_mod_width(&task->params.speculative);
            if (w <= std::max(0, task->params.speculative.draft.n_max)) {
                return 0;
            }
            n_draft_max = std::min(n_draft_max, w);
            if (n_remaining > 0) {
                n_draft_max = std::min(n_draft_max, n_remaining - 1);
            }
            return std::max(0, n_draft_max);
        }
        n_draft_max = std::min(n_draft_max, task->params.speculative.draft.n_max);

        if (n_remaining > 0) {
            n_draft_max = std::min(n_draft_max, n_remaining - 1);
        }

        SLT_DBG(*this, "max possible draft: %d\n", n_draft_max);

        return n_draft_max;
    }

    // add sampled token of this slot to the batch, optionally add the speculative draft tokens if any
    void handle_last_sampled_token(server_batch & batch, bool serial_speculative_verify) {
        bool add_ok = true;
        i_batch = batch.size();
        if (spec_draft.empty()) {
            // no speculative decoding
            add_ok &= batch.add(id, sampled, prompt.tokens.pos_next(), true, -2, server_batch::phase::decode);

            SLT_DBG(*this, "slot decode token, id=%d, n_ctx = %d, n_tokens = %d, truncated = %d\n",
                    sampled, n_ctx, prompt.n_tokens(), truncated);
        } else {
            SLT_DBG(*this, "generate_draft: id=%d, #tokens=%zu, #draft=%zu, pos_next=%d\n",
                    sampled, prompt.tokens.size(), spec_draft.size(), prompt.tokens.pos_next());

            GGML_ASSERT(spec_i_batch.empty());

            spec_i_batch.push_back(batch.size());
            if (!serial_speculative_verify) {
                for (size_t i = 0; i < spec_draft.size(); i++) {
                    spec_i_batch.push_back(batch.size() + i + 1);
                }
            }

            auto pos0 = prompt.tokens.pos_next();

            add_ok &= batch.add(id, sampled, pos0++, true, -2, server_batch::phase::verify);
            if (!serial_speculative_verify) {
                for (auto token : spec_draft) {
                    add_ok &= batch.add(this->id, token, pos0++, true, -2, server_batch::phase::verify);
                }
            }

            // AK-DTREE-1: every alternative path is its own sequence, forked (KV + recurrent state, incl. a
            // pending rollback) from this slot's sequence, with the same anchor and positions
            spec_tree_i_batch.clear();
            spec_tree_batch_round = false;
            static const bool dtree_batch_pad = [] {
                const char * e = std::getenv("LLAMA_DTREE_BATCH_PAD");
                return e == nullptr || std::atoi(e) != 0;
            }();
            if (!serial_speculative_verify && spec_tree_batch && spec_tree_cols > 0 && !spec_draft.empty() &&
                    (dtree_batch_pad || !spec_tree_alts.empty())) {
                spec_tree_batch_round = true;
                // [AK-DTREE-2] the alternatives' unique columns join this slot's own sequence with explicit tree
                // parents; a shared prefix with the main draft reuses the main rows
                spec_tree_i_batch.resize(spec_tree_alts.size());
                const llama_pos pa = prompt.tokens.pos_next(); // anchor position
                // DTREE-TREE-QUALITY greedy tree: an alternative also shares its longest prefix with any EARLIER
                // alternative (a best-first tree branches off branches), and never exceeds the round's column budget
                const bool greedy = common_dtree_policy() == 1;
                int32_t n_cols = (int32_t) (spec_draft.size() + 1);
                std::vector<llama_tokens>         alts_kept;
                std::vector<std::vector<int32_t>> rows_kept;
                for (size_t a = 0; a < spec_tree_alts.size(); ++a) {
                    const auto & alt = spec_tree_alts[a];
                    size_t l = 0;
                    while (l < alt.size() && l < spec_draft.size() && alt[l] == spec_draft[l]) {
                        ++l;
                    }
                    const std::vector<int32_t> * src = &spec_i_batch;
                    for (size_t b = 0; greedy && b < alts_kept.size(); ++b) {
                        size_t m = 0;
                        while (m < alt.size() && m < alts_kept[b].size() && alt[m] == alts_kept[b][m]) {
                            ++m;
                        }
                        if (m > l) {
                            l   = m;
                            src = &rows_kept[b];
                        }
                    }
                    if (greedy && n_cols + (int32_t) (alt.size() - l) > spec_tree_cols) {
                        continue;
                    }
                    std::vector<int32_t> rows(src->begin(), src->begin() + l + 1);
                    for (size_t j = l; j < alt.size(); ++j) {
                        const int32_t par = rows.back();
                        rows.push_back(batch.size());
                        add_ok &= batch.add(id, alt[j], pa + 1 + (llama_pos) j, true, par, server_batch::phase::verify);
                        ++n_cols;
                    }
                    alts_kept.push_back(alt);
                    rows_kept.push_back(std::move(rows));
                }
                spec_tree_alts    = std::move(alts_kept);
                spec_tree_i_batch = std::move(rows_kept);
                // a constant verify width keeps the target graph (and its HIP graph) reusable across rounds whose
                // alternatives differ in number or length: pad to the round's column budget with dummy children of the
                // anchor (Infernix: "columns past the live count repeat the anchor"); they belong to no path.
                // LLAMA_DTREE_BATCH_PAD=0 skips dummy padding on CPU MoE where every padded column reads extra experts.
                if (dtree_batch_pad) {
                    for (int32_t c = n_cols; c < spec_tree_cols; ++c) {
                        add_ok &= batch.add(id, sampled, pa + 1, true, spec_i_batch[0], server_batch::phase::verify);
                    }
                }
            } else if (!serial_speculative_verify && !spec_tree_alts.empty() && spec_tree_seq0 >= 0) {
                spec_tree_i_batch.resize(spec_tree_alts.size());
                for (size_t a = 0; a < spec_tree_alts.size(); ++a) {
                    const llama_seq_id seq = spec_tree_seq0 + (llama_seq_id) a;
                    common_dtree_fork(ctx_tgt, id, seq);
                    spec_tree_live = true;

                    llama_pos pos1 = prompt.tokens.pos_next();
                    spec_tree_i_batch[a].push_back(batch.size());
                    add_ok &= batch.add(seq, sampled, pos1++, true, -2, server_batch::phase::verify);
                    for (auto token : spec_tree_alts[a]) {
                        spec_tree_i_batch[a].push_back(batch.size());
                        add_ok &= batch.add(seq, token, pos1++, true, -2, server_batch::phase::verify);
                    }
                }
            } else {
                spec_tree_alts.clear();
            }
        }

        GGML_ASSERT(add_ok && "batch must be large enough to hold the sampled and draft tokens");

        prompt.tokens.push_back(sampled);
        prompt.tokens.insert(spec_draft);
    }

    void release() {
        if (is_processing()) {
            GGML_ASSERT(task);

            SLT_INF(*this, "stop processing: n_tokens = %d, truncated = %d\n", prompt.n_tokens(), truncated);

            t_last_used        =  ggml_time_us();
            t_token_generation = (ggml_time_us() - t_start_generation) / 1e3;

            state = SLOT_STATE_IDLE;

            // do not keep context of the child slots - the parent's context is enough
            if (task->is_child()) {
                prompt_clear();
            } else if (ctx_tgt != nullptr) {
                // INK2-V3: finished slot no longer needs temporary recurrent rollback snapshots;
                // clearing rs_max allows remaining non-contiguous active slots to stay merged in 1 ubatch.
                llama_memory_seq_clear_rollback(llama_get_memory(ctx_tgt), id);
            }

            reset();

            callback_on_release(id);
        }
    }

    result_timings get_timings() const {
        result_timings timings;
        timings.cache_n = n_prompt_tokens_cache;

        timings.prompt_n            = n_prompt_tokens_processed;
        timings.prompt_ms           = t_prompt_processing;
        timings.prompt_per_token_ms = t_prompt_processing / n_prompt_tokens_processed;
        timings.prompt_per_second   = 1e3 / t_prompt_processing * n_prompt_tokens_processed;

        timings.predicted_n            = n_decoded;
        timings.predicted_ms           = t_token_generation;
        timings.predicted_per_token_ms = t_token_generation / n_decoded;
        timings.predicted_per_second   = 1e3 / t_token_generation * n_decoded;

        if (task && !task->params.kv_reorder_report.is_null()) {
            timings.kv_reorder = task->params.kv_reorder_report;
            timings.kv_reorder["reordered"]             = timings.kv_reorder.value("applied", false);
            timings.kv_reorder["matched_prefix_tokens"] = n_prompt_tokens_cache; // actually reused, not the plan
            timings.kv_reorder["prompt_n"]              = n_prompt_tokens_processed;
        }

        if (!chunk_report.is_null()) {
            timings.kv_chunks = chunk_report;
        }

        // Add speculative metrics
        if (n_draft_total > 0) {
            timings.draft_n          = n_draft_total;
            timings.draft_n_accepted = n_draft_accepted;
            timings.draft_rounds     = n_draft_verif_steps;
            timings.draft_nodes      = n_draft_nodes;
            timings.tree_rrs_rounds  = n_tree_rrs_rounds;
            timings.tree_rrs_noq     = n_tree_rrs_noq;
            timings.tree_rrs_alt     = n_tree_rrs_alt;
        }

        if (common_sampler_phase_enabled(smpl.get())) {
            timings.phase_enabled     = true;
            timings.phase_in_think    = common_sampler_phase_in_think(smpl.get());
            timings.phase_transitions = common_sampler_phase_n_transitions(smpl.get());
            timings.phase_temperature = common_sampler_get_temp(smpl.get());
        }

        if (fork_enabled) {
            timings.fork_enabled  = true;
            timings.n_fork_tokens = fork_n_tokens;
            timings.fork_src_slot = fork_src_slot;
            timings.fork_src_kind = fork_src_kind;
            timings.id_slot       = id;
            timings.id_task       = task ? task->id : -1;
        }

        return timings;
    }

    size_t find_stopping_strings(std::string_view text, const size_t last_token_size, bool is_full_stop) {
        GGML_ASSERT(task);

        size_t stop_pos = std::string::npos;

        for (const std::string & word : task->params.antiprompt) {
            size_t pos;

            if (is_full_stop) {
                const size_t tmp      = word.size() + last_token_size;
                const size_t from_pos = text.size() > tmp ? text.size() - tmp : 0;

                pos = text.find(word, from_pos);
            } else {
                // otherwise, partial stop
                pos = string_find_partial_stop(text, word);
            }

            if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
                if (is_full_stop) {
                    stop           = STOP_TYPE_WORD;
                    stopping_word  = word;
                    has_next_token = false;
                }
                stop_pos = pos;
            }
        }

        return stop_pos;
    }

    void print_timings_tg() {
        if (n_decoded < 100) {
            return;
        }

        const int64_t t_now = ggml_time_us();

        if (t_now - t_print_last < 3*1000*1000) {
            return;
        }

        const double n_gen_second     = 1e3 / (t_token_generation)   * (n_decoded);
        const double n_gen_second_win = 1e6 / (t_now - t_print_last) * (n_decoded - n_decoded_last);

        t_print_last = t_now;
        n_decoded_last = n_decoded;

        SLT_INF(*this, "n_decoded = %6d, tg = %6.2f t/s, tg_3s = %6.2f t/s\n", n_decoded, n_gen_second, n_gen_second_win);
    }

    void print_timings_pp() const {
        const double n_prompt_second = 1e3 / t_prompt_processing * n_prompt_tokens_processed;
        const double f_progress = (float) prompt.n_tokens() / task->n_tokens();

        if (t_prompt_processing < 3000.0) {
            return;
        }

        SLT_INF(*this, "prompt processing, n_tokens = %6d, progress = %.2f, t = %6.2f s / %.2f tokens per second\n",
                n_prompt_tokens_processed, f_progress, t_prompt_processing / 1e3, n_prompt_second);
    }

    void print_timings() const {
        const double t_prompt        =       t_prompt_processing / n_prompt_tokens_processed;
        const double n_prompt_second = 1e3 / t_prompt_processing * n_prompt_tokens_processed;

        const double t_gen        =       t_token_generation / n_decoded;
        const double n_gen_second = 1e3 / t_token_generation * n_decoded;

        SLT_INF(*this,
                "prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_prompt_processing, n_prompt_tokens_processed, t_prompt, n_prompt_second);

        SLT_INF(*this,
                "       eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_token_generation, n_decoded, t_gen, n_gen_second);

        SLT_INF(*this,
                "      total time = %10.2f ms / %5d tokens\n",
                t_prompt_processing + t_token_generation, n_prompt_tokens_processed + n_decoded);

        SLT_INF(*this,
                "   graphs reused = %10d\n",
                llama_perf_context(ctx_tgt).n_reused);

        if (n_draft_total > 0) {
            const float  draft_ratio  = (float) n_draft_accepted / n_draft_total;
            const double mean_acc_len = n_draft_verif_steps > 0 ? 1.0 + (double) n_draft_accepted / (double) n_draft_verif_steps : 1.0;

            std::string acceptance_rates_per_pos;
            if (n_draft_verif_steps > 0) {
                for (size_t i = 0; i < n_accepted_per_pos.size(); ++i) {
                    if (i > 0) {
                        acceptance_rates_per_pos += ", ";
                    }
                    acceptance_rates_per_pos += string_format("%.3f", (double) n_accepted_per_pos[i] / (double) n_draft_verif_steps);
                }
            }

            SLT_INF(*this,
                    "draft acceptance = %0.5f (%5d accepted / %5d generated), mean len = %5.2f\n",
                    draft_ratio, n_draft_accepted, n_draft_total, mean_acc_len);
            SLT_TRC(*this,
                    "     acc per pos = (%s)\n", acceptance_rates_per_pos.c_str());
            if (n_spec_exact_extra > 0) {
                SLT_INF(*this,
                    "spec_exact extra target tokens = %5d (re-decoded after %5d verification steps)\n",
                    n_spec_exact_extra, n_draft_verif_steps);
            }
            if (spec_tree_seq0 >= 0 || spec_tree_batch) {
                SLT_INF(*this,
                    "draft tree: %5d of %5d rounds verified a tree, alternative accepted in %5d (+%d tokens); "
                    "auto rate chain/w5/w9 = %.1f/%.1f/%.1f tok/s (n %d/%d/%d)\n",
                    n_tree_rounds, n_draft_verif_steps, n_tree_alt_wins, n_tree_alt_extra,
                    spec_tree_auto.rate[0], spec_tree_auto.rate[1], spec_tree_auto.rate[2],
                    spec_tree_auto.n_obs[0], spec_tree_auto.n_obs[1], spec_tree_auto.n_obs[2]);
                if (n_tree_alts_drafted > 0 || common_dtree_sampled_enabled()) {
                    SLT_INF(*this, "draft tree sampled (RRS): sibling paths drafted = %lld, alternative accepted (RRS) = %lld, "
                        "RRS rounds = %lld, sample-and-compare (no q) rounds = %lld, drafted nodes = %lld\n",
                        (long long) n_tree_alts_drafted, (long long) n_tree_rrs_alt, (long long) n_tree_rrs_rounds,
                        (long long) n_tree_rrs_noq, (long long) n_draft_nodes);
                }
            }
        }

        common_speculative_print_stats(spec);
    }

    json to_json(bool only_metrics = false) const {
        json res;

        res = {
            {"id",            id},
            {"n_ctx",         n_ctx},
            {"speculative",   can_speculate()},
            {"is_processing", is_processing()},
            // [KPF-RS-1-REFUSED-CTR] context-wide count of rollbacks refused by the recurrent-state guards
            {"n_rs_refused_rollbacks", llama_memory_rs_refused_rollbacks(llama_get_memory(ctx_tgt))},
            // INF50: times this slot's speculative replay watchdog tripped (no-progress checkpoint restore streak)
            {"n_spec_replay_watchdog_trips", spec_replay_wd.n_trips},
        };

        const auto & ptask = task ? task : task_prev;

        if (ptask) {
            res["id_task"] = ptask->id;
            res["n_prompt_tokens"]           = (int32_t) prompt.tokens.size();
            res["n_prompt_tokens_processed"] = n_prompt_tokens_processed;
            res["n_prompt_tokens_cache"]     = n_prompt_tokens_cache;
            res["params"] = ptask->params.to_json(only_metrics);
            res["next_token"] = {
                {
                    {"has_next_token", has_next_token},
                    {"has_new_line",   has_new_line},
                    {"n_remain",       n_remaining},
                    {"n_decoded",      n_decoded},
                }
            };

            if (!only_metrics) {
                res["prompt"] = ptask->tokens.detokenize(ctx_tgt, true);
                res["generated"] = generated_text.empty() ? debug_generated_text : generated_text;
            }
        }

        return res;
    }

    void copy_state_to(server_slot & other) const {
        GGML_ASSERT(state == SLOT_STATE_DONE_PROMPT);

        common_context_seq_rm(ctx_tgt, other.id,     -1, -1);
        common_context_seq_cp(ctx_tgt, id, other.id, -1, -1);

        if (ctx_dft) {
            common_context_seq_rm(ctx_dft, other.id,     -1, -1);
            common_context_seq_cp(ctx_dft, id, other.id, -1, -1);
        }

        other.n_decoded   = n_decoded;
        other.n_remaining = n_remaining;
        other.i_batch     = i_batch;

        other.t_start_process_prompt    = t_start_process_prompt;
        other.t_prompt_processing       = t_prompt_processing;
        other.n_prompt_tokens_cache     = n_prompt_tokens_cache;
        other.n_prompt_tokens_processed = n_prompt_tokens_processed;

        other.swa_cold_prefix.clear();
        other.prompt = prompt.clone();
        other.content_changed();
        other.init_sampler();
    }

    // returns 0 on success
    // caller need to update prompt.tokens after a successful call to keep track of the processing progress
    int process_mtmd_chunk(size_t idx, size_t & n_tokens_out) {
        GGML_ASSERT(mctx);
        const auto & input_tokens = task->tokens;
        const auto & chunk = input_tokens.find_chunk(idx);
        int32_t res = 0;

        auto try_decode = [&]() -> int32_t {
            if (mbatch) {
                float * embd = mtmd_batch_get_output_embd(mbatch.get(), chunk.get());
                if (embd) {
                    void * cb_data = spec;
                    static auto cb = [](llama_batch batch, void * user_data) {
                        common_speculative * spec = static_cast<common_speculative *>(user_data);
                        if (!common_speculative_process(spec, batch)) {
                            return 1;
                        }
                        return 0;
                    };

                    llama_pos new_n_past; // unused for now
                    res = mtmd_helper_decode_image_chunk(
                        mctx,
                        ctx_tgt,
                        chunk.get(),
                        embd,
                        prompt.tokens.pos_next(),
                        id,
                        llama_n_batch(ctx_tgt),
                        &new_n_past,
                        cb,
                        cb_data
                    );
                    if (res != 0) {
                        SLT_ERR(*this, "failed to decode mtmd chunk, idx = %zu, res = %d\n", idx, res);
                        return -1;
                    }
                    n_tokens_out = mtmd_input_chunk_get_n_tokens(chunk.get());
                    return 0; // success
                }
            }
            return 1; // (non-error) need to create & encode batch
        };

        // if the batch is already exist, try searching & encode
        res = try_decode();
        if (res == 0) {
            return 0;
        }
        if (res < 0) {
            // fatal error
            return res;
        }

        // otherwise, the batch is either uninitialized or is used up
        // we need to create & encode a new batch
        mbatch.reset(mtmd_batch_init(mctx));
        res = mtmd_batch_add_chunk(mbatch.get(), chunk.get());
        GGML_ASSERT(res == 0); // we should never have an empty batch

        // try batching as much as possible
        int n_added = 1;
        size_t idx_cur = idx;
        while (res == 0) {
            auto [next_chunk, next_idx] = input_tokens.find_next_media_chunk(idx_cur);
            if (next_chunk == nullptr) {
                break;
            }
            res = mtmd_batch_add_chunk(mbatch.get(), next_chunk->get());
            n_added += (res == 0 ? 1 : 0);
            idx_cur = next_idx;
            SLT_DBG(*this, "try adding media chunk idx = %zu to batch, res = %d\n", next_idx, res);
            // if res != 0, batch is full or chunk is not compatible -> this loop breaks
        }

        // TODO @ngxson : move this log line to debug when it become more stable
        SLT_TRC(*this, "encoding mtmd batch from idx = %zu, n_chunks = %d\n", idx, n_added);

        res = mtmd_batch_encode(mbatch.get());
        if (res != 0) {
            SLT_ERR(*this, "failed to encode mtmd batch for chunk idx = %zu, res = %d\n", idx, res);
            return -1;
        }

        return try_decode();
    }
};



//
// server_metrics
//

struct server_metrics {
    int64_t t_start = 0;

    uint64_t n_prompt_tokens_processed_total = 0;
    uint64_t t_prompt_processing_total       = 0;
    uint64_t n_tokens_predicted_total        = 0;
    uint64_t t_tokens_generation_total       = 0;

    uint64_t n_tokens_max = 0;

    uint64_t n_prompt_tokens_processed = 0;
    uint64_t t_prompt_processing       = 0;

    uint64_t n_tokens_predicted  = 0;
    uint64_t t_tokens_generation = 0;

    uint64_t n_decode_total     = 0;
    uint64_t n_busy_slots_total = 0;

    void init() {
        t_start = ggml_time_us();
    }

    void on_prompt_eval(const server_slot & slot) {
        n_prompt_tokens_processed_total += slot.n_prompt_tokens_processed;
        n_prompt_tokens_processed       += slot.n_prompt_tokens_processed;
        t_prompt_processing             += slot.t_prompt_processing;
        t_prompt_processing_total       += slot.t_prompt_processing;

        n_tokens_max = std::max(n_tokens_max, (uint64_t) slot.prompt.n_tokens());
    }

    void on_prediction(const server_slot & slot) {
        n_tokens_predicted_total   += slot.n_decoded;
        n_tokens_predicted         += slot.n_decoded;
        t_tokens_generation        += slot.t_token_generation;
        t_tokens_generation_total  += slot.t_token_generation;
    }

    void on_decoded(const std::vector<server_slot> & slots) {
        n_decode_total++;
        for (const auto & slot : slots) {
            if (slot.is_processing()) {
                n_busy_slots_total++;
            }
            n_tokens_max = std::max(n_tokens_max, (uint64_t) slot.prompt.n_tokens());
        }
    }

    void reset_bucket() {
        n_prompt_tokens_processed = 0;
        t_prompt_processing       = 0;
        n_tokens_predicted        = 0;
        t_tokens_generation       = 0;
    }
};


//
// server_context_impl (private implementation)
//

// KPF-STAGED-DISK-CONVERSATION-1: stream adapters so the slot appendix code can target memory
struct staged_vec_buf : std::streambuf {
    std::vector<uint8_t> & out;
    explicit staged_vec_buf(std::vector<uint8_t> & out) : out(out) {}
    std::streamsize xsputn(const char * s, std::streamsize n) override {
        out.insert(out.end(), s, s + n);
        return n;
    }
    int_type overflow(int_type c) override {
        if (c != traits_type::eof()) {
            out.push_back((uint8_t) c);
        }
        return traits_type::not_eof(c);
    }
};

struct staged_mem_buf : std::streambuf {
    explicit staged_mem_buf(const std::vector<uint8_t> * src) {
        if (src && !src->empty()) {
            char * p = const_cast<char *>(reinterpret_cast<const char *>(src->data())); // read only
            setg(p, p, p + src->size());
        }
    }
    pos_type seekoff(off_type off, std::ios::seekdir dir, std::ios::openmode) override {
        const off_type base = dir == std::ios::beg ? 0 : dir == std::ios::cur ? gptr() - eback() : egptr() - eback();
        const off_type pos  = base + off;
        if (pos < 0 || pos > egptr() - eback()) {
            return pos_type(off_type(-1));
        }
        setg(eback(), eback() + pos, egptr());
        return pos_type(pos);
    }
    pos_type seekpos(pos_type pos, std::ios::openmode mode) override {
        return seekoff(off_type(pos), std::ios::beg, mode);
    }
};

struct server_context_impl {
    friend struct server_context;

public:
    // only use these pointers outside of this class:
    //  - when not in sleeping state
    //  - and, with thread-safe APIs (e.g., tokenizer calls)
    llama_model * model_tgt = nullptr;

    mtmd_context * mctx = nullptr;
    const llama_vocab * vocab = nullptr;

    common_stopharm_mode stopharm_mode = COMMON_STOPHARM_OFF;
    common_stopharm_probe stopharm_probe;
    llama_tokens stopharm_suffix;
    double stopharm_tau = -1;
    common_stopharm_manifest stopharm_manifest;
    bool stopharm_loaded = false;

    server_queue    queue_tasks;
    server_response queue_results;

    // note: chat_params must not be refreshed upon existing sleeping state
    server_chat_params chat_params;

    server_state_callback_t callback_state = [](server_state, json) -> void {};

    server_context_impl() {
        mtmd_helper_log_set(common_log_default_callback, nullptr);
    }

    ~server_context_impl() {
        if (!sleeping) {
            // destroy() is already called when entering sleeping state
            // we don't call it again here to avoid double free
            destroy();
        }
    }

private:
    // note: accessing these fields outside of this class is not thread-safe
    // use server_context methods instead

    bool mobius = false;
    common_params params_base;

    std::unordered_map<int, common_checkpoint_allocations> checkpoint_allocations;

    int32_t spec_conf_budget = 0; // SPEC-CONF.1: effective cross-slot draft budget (0 = off)

    // note: keep these alive - they determine the lifetime of the model, context, etc.
    common_init_result_ptr llama_init;

    llama_context * ctx_tgt = nullptr;

    server_batch batch;

    llama_model   * model_dft = nullptr;
    llama_context * ctx_dft   = nullptr;

    common_speculative_init_result_ptr spec_init;

    common_context_seq_rm_type ctx_tgt_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    // [KPF-64-SNAPSLOT-COPY] LLAMA_SNAPSLOT_CKPT=1 (default off): take the n-4 prompt checkpoint from the GDN/conv
    // rollback snapshot slot 4 of the final prompt ubatch instead of cutting the batch at n-4
    bool snapslot_ckpt = false;
    struct {
        int64_t n_copied   = 0; // n-4 checkpoints taken from snapshot slot 4
        int64_t n_refused  = 0; // owed but refused after the decode (guard failed) -> no n-4 checkpoint
        int64_t n_cut_kept = 0; // final chunk too short for the copy -> classic n-4 cut kept
    } snapslot_stats;
    common_context_seq_rm_type ctx_dft_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    // INF-70 E2a
    spec_exact_mode spec_exact        = spec_exact_mode_from_env();
    bool            spec_exact_warned = false;

    // GPU-ZOS-2: LLAMA_ZOS2, parsed once per process (default: every token off)
    const zos2_knobs & zos2 = zos2_knobs_get();

    common_speculative_ptr spec;

    // GPU-ZOS-2 C3: declared after `spec` so that it is destroyed (and its thread joined) before it
    zos2_process_worker zos2_worker;

    // GPU-ZOS-2 C3: per-slot results of phase 1 (verification sampling ahead of the worker join), by slot.id
    struct zos2_pre_verify {
        bool               valid = false;
        llama_tokens       accepted;
        common_sampler_ptr smpl_save;
    };
    std::vector<zos2_pre_verify> zos2_pre;

    bool add_bos_token = true;

    int32_t n_ctx; // total context for all clients / slots

    // set to llama_model_n_swa(model)
    // if swa_full is enabled, this is set to 0 to simulate a non-SWA model
    int32_t n_swa;

    // slots / clients
    std::vector<server_slot> slots;

#ifdef LLAMA_LB7_PROBES
    int64_t lb7p_t_iter_us = 0; // UFH14-LB7.1: start of the current update_slots() iteration
#endif

    int trace = 0;
    int slots_debug = 0;
    int n_empty_consecutive = 0;

    std::unique_ptr<server_prompt_cache> prompt_cache;

    // chunk-KV reuse (P1, KPF-62.5; off unless --chunk-store-mib > 0): content-keyed store of isolated-encode K/V blobs,
    // the isolated encoder context (positions 0..n-1, no predecessor) and the model fingerprint inside every store key
    std::unique_ptr<server_chunk::store> chunk_store;
    llama_context * ctx_chunk = nullptr; // owned
    std::string     chunk_fp;
    std::string     chunk_off_reason;    // why the store is off (empty when on)

    server_metrics metrics;

    json json_ui_settings = json::object();

    // Necessary similarity of prompt for slot selection
    float slot_prompt_similarity = 0.0f;

    // [KPF-11] cross-slot prefix fork
    enum slot_fork_mode_t {
        SLOT_FORK_NONE = 0, // off (--slot-fork-min-tokens 0, the A/B control) or unsupported
        SLOT_FORK_KV,       // pure position-addressed KV: fork at any position, plain zero-copy seq_cp
        SLOT_FORK_CKPT,     // recurrent/hybrid or SWA: attention-only share + PARTIAL_ONLY state from a checkpoint
    };
    slot_fork_mode_t slot_fork_mode = SLOT_FORK_NONE;

    uint64_t n_slot_forks_total       = 0;
    uint64_t n_slot_fork_tokens_total = 0;

    std::string model_name; // name of the loaded model, to be used by API
    std::set<std::string> model_aliases; // additional names for the model
    std::set<std::string> model_tags;    // informational tags

    bool sleeping = false;

    int64_t t_last_load_progress_ms = 0;

    void destroy() {
        if (zos2.overlap_process) {
            zos2_worker.shutdown(); // GPU-ZOS-2 C3: nothing may touch spec/ctx_dft after this point
        }
        chunk_store.reset();
        if (ctx_chunk) {
            llama_free(ctx_chunk);
            ctx_chunk = nullptr;
        }

        spec.reset();
        spec_init.reset();

        ctx_dft   = nullptr;
        model_dft = nullptr;

        llama_init.reset();

        ctx_tgt = nullptr;
        model_tgt = nullptr;

        mtmd_free(mctx);
        mctx = nullptr;
    }

    void handle_sleeping_state(bool new_state) {
        GGML_ASSERT(sleeping != new_state);
        if (new_state) {
            SRV_INF("%s", "server is entering sleeping state\n");
            destroy();
        } else {
            SRV_INF("%s", "server is exiting sleeping state\n");
            if (!load_model(params_base)) {
                GGML_ABORT("failed to reload model after sleeping");
            }
        }
        sleeping = new_state;
    }

    struct load_progress_data {
        server_context_impl * ctx;
        std::string stage;
        std::vector<std::string> stages;
        int64_t t_last_load_progress_ms = 0;
        load_progress_data(server_context_impl * ctx, const std::string & stage) : ctx(ctx), stage(stage) {}
    };
    static bool load_progress_callback(float progress, void * user_data) {
        auto * d = static_cast<load_progress_data *>(user_data);
        GGML_ASSERT(d);
        // always emit the first and final sample; throttle the rest to one per 200ms
        {
            auto & t_last = d->t_last_load_progress_ms;
            const int64_t t_now = ggml_time_ms();
            const bool first = t_last == 0;
            const bool done  = progress >= 1.0f;
            const bool throttled = !first && !done && (t_now - t_last) < 200;
            if (throttled) {
                return true;
            }
            t_last = t_now;
        }
        if (d->ctx->callback_state) {
            d->ctx->callback_state(SERVER_STATE_LOADING, {
                {"stages", d->stages},
                {"current", d->stage},
                {"value", progress},
            });
        }
        return true;
    }

    // load the model and initialize llama_context
    // this may also be called to resume from sleeping state
    bool load_model(common_params & params) {
        load_progress_data load_progress_text  (this, "text_model");
        load_progress_data load_progress_mmproj(this, "mmproj_model");
        load_progress_data load_progress_spec  (this, "spec_model");

        const bool is_resume = sleeping;

        params_base = params;
        common_stopharm_mode_parse(params.stopharm_mode, stopharm_mode);
        stopharm_loaded = false;
        mobius = server_mobius_model(params_base.model.path);
        if (mobius) {
            params_base.attention_type = LLAMA_ATTENTION_TYPE_NON_CAUSAL;
            params_base.lora_init_without_apply = true;
            params_base.n_parallel = 1;
            params_base.sampling.backend_sampling = false;
            const int32_t mobius_ub = params_base.n_ctx > 0 ? std::min<int32_t>(params_base.n_ctx, 8192) : 2048;
            if (params_base.n_ubatch < mobius_ub) {
                params_base.n_ubatch = mobius_ub;
            }
            if (params_base.n_batch < params_base.n_ubatch) {
                params_base.n_batch = params_base.n_ubatch;
            }
        }
        params_base.n_outputs_max = server_n_outputs_max(params_base);

        if (params_base.speculative.draft_tree_nodes != 0) {
            // [AK-DTREE-2] batch mode: one tree batch per slot (llama_batch.parent + llama_memory_tree_accept)
            params_base.kv_unified = true; // matches common_context_params_to_llama
            SRV_INF("draft tree verify: nodes = %d (%s), mode = %s, %d sequences per slot (n_seq_max = %d)\n",
                    params_base.speculative.draft_tree_nodes,
                    params_base.speculative.draft_tree_nodes < 0 ? "auto" : "fixed",
                    params_base.speculative.draft_tree_mode == COMMON_DTREE_MODE_BATCH ? "batch" : "paths",
                    params_base.speculative.tree_seqs_per_slot(),
                    params_base.n_parallel * params_base.speculative.tree_seqs_per_slot());
            SRV_INF("draft tree policy: %s (LLAMA_DTREE_POLICY)\n", common_dtree_policy() == 1 ? "greedy" : "static");
        }

        spec_conf_budget = common_speculative_conf_budget(&params_base.speculative);
        if (spec_conf_budget > 0) {
            SRV_INF("SPEC-CONF.1: cross-slot draft confidence budget = %d tokens/step (chain drafts only)\n", spec_conf_budget);
        }

        const bool has_mmproj = !params.mmproj.path.empty();
        const bool has_draft = params_base.speculative.has_dft();
        const bool spec_mtp = std::find(params_base.speculative.types.begin(),
                                        params_base.speculative.types.end(),
                                        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end();
        const bool has_spec = has_draft || spec_mtp;

        if (callback_state) {
            std::vector<std::string> stages = {"text_model"};
            if (has_spec) {
                stages.push_back("spec_model");
            }
            if (has_mmproj) {
                stages.push_back("mmproj_model");
            }
            load_progress_text.stages   = stages;
            load_progress_mmproj.stages = stages;
            load_progress_spec.stages   = stages;

            // trigger 0% progress
            load_progress_callback(0.0f, &load_progress_text);
        }


        SRV_INF("loading model '%s'\n", params.model.get_name().c_str());
        SRV_TRC("local path '%s'\n", params.model.path.c_str());

        std::string & mmproj_path = params_base.mmproj.path;
        mtmd_context_params mparams = mtmd_context_params_default();
        if (has_mmproj) {
            mparams.use_gpu          = params_base.mmproj_use_gpu;
            mparams.print_timings    = false;
            mparams.n_threads        = params_base.cpuparams.n_threads;
            mparams.flash_attn_type  = params_base.flash_attn_type;
            mparams.warmup           = params_base.warmup;
            mparams.image_min_tokens = params_base.image_min_tokens;
            mparams.image_max_tokens = params_base.image_max_tokens;
            mparams.batch_max_tokens = params_base.mtmd_batch_max_tokens;
            mparams.media_marker     = get_media_marker();
            // progress callback
            mparams.progress_callback           = load_progress_callback;
            mparams.progress_callback_user_data = &load_progress_mmproj;
        }

        // optionally get the memory usage of mmproj
        if (has_mmproj && params_base.fit_params) {
            int64_t t_start = ggml_time_us();
            auto mmproj_mem = mtmd_get_memory_usage(mmproj_path.c_str(), mparams);
            int64_t t_elapsed = ggml_time_us() - t_start;
            if (!mmproj_mem.empty()) {
                size_t total = 0;
                for (auto & [dev, size] : mmproj_mem) {
                    total += size;
                }
                SRV_TRC("[mtmd] estimated worst-case memory usage of mmproj is %.2f MiB (took %.2f ms)\n", total / (1024.0 * 1024.0), t_elapsed / 1000.0);
                GGML_ASSERT(!params_base.fit_params_target.empty());
                for (auto & [dev, size] : mmproj_mem) {
                    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                        if (ggml_backend_dev_get(i) == dev) {
                            if (i < params_base.fit_params_target.size()) {
                                SRV_DBG("[mtmd] adding %.2f MiB to fit_params_target for device %s\n", size / (1024.0 * 1024.0), ggml_backend_dev_name(dev));
                                params_base.fit_params_target[i] += size;
                            }
                            break;
                        }
                    }
                }
            } else {
                SRV_ERR("%s", "[mtmd] failed to get memory usage of mmproj\n");
            }
        }

        // optionally reserve VRAM for the draft / MTP context before fitting the target model
        if (params_base.fit_params) {
            if (has_spec) {
                // MTP draft context lives on the target model, only context+compute are new
                bool measure_model_bytes = has_draft;

                common_params params_dft = common_base_params_to_speculative(params_base);

                auto mparams_dft = common_model_params_to_llama(params_dft);
                auto cparams_dft = common_context_params_to_llama(params_dft);
                if (spec_mtp) {
                    cparams_dft.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
                }
                cparams_dft.n_rs_seq = 0;

                std::vector<ggml_backend_dev_t> devs;
                uint32_t hp_ngl = 0;
                uint32_t hp_nct = 0;
                uint32_t hp_nex = 0;
                try {
                    auto dmd = common_get_device_memory_data(
                        params_dft.model.path.c_str(), &mparams_dft, &cparams_dft,
                        devs, hp_ngl, hp_nct, hp_nex, GGML_LOG_LEVEL_ERROR);

                    GGML_ASSERT(!params_base.fit_params_target.empty());
                    size_t total = 0;

                    std::vector<ggml_backend_dev_t> tgt_devices = params.devices;

                    if (tgt_devices.empty()) {
                        for(size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                           tgt_devices.push_back(ggml_backend_dev_get(i));
                        }
                    }

                    for (size_t j = 0; j < devs.size(); ++j) {
                        const size_t bytes = (measure_model_bytes ? dmd[j].model : 0) + dmd[j].context + dmd[j].compute;
                        total += bytes;
                        for (size_t i = 0; i < tgt_devices.size(); i++) {
                            if (tgt_devices[i] == devs[j]) {
                                SRV_DBG("[spec] adding %.2f MiB to fit_params_target for device %s\n",
                                        bytes / (1024.0 * 1024.0), ggml_backend_dev_name(devs[j]));
                                params_base.fit_params_target[i] += bytes;
                                break;
                            }
                        }
                    }
                    SRV_TRC("[spec] estimated memory usage of %s is %.2f MiB\n",
                            has_draft ? "draft model" : "MTP context",
                            total / (1024.0 * 1024.0));
                } catch (const std::exception & e) {
                    SRV_WRN("[spec] failed to measure %s memory: %s\n",
                            has_draft ? "draft model" : "MTP context", e.what());
                }
            }
        }

        // attach a progress callback
        {
            params_base.load_progress_callback = load_progress_callback;
            params_base.load_progress_callback_user_data = &load_progress_text;
        }

        node_hash_attach(params_base, "tgt");
        llama_init = common_init_from_params(params_base);
        params_base.cb_eval = nullptr; params_base.cb_eval_user_data = nullptr; // keep draft/other ctxs separate

        model_tgt = llama_init->model();
        ctx_tgt   = llama_init->context();

        if (!model_tgt || !ctx_tgt || (mobius && llama_model_n_cls_out(model_tgt) != 255)) {
            SRV_ERR("failed to load model, '%s'\n", params_base.model.path.c_str());
            return false;
        }

        vocab = llama_model_get_vocab(model_tgt);

        if (!params.stopharm_probe.empty()) {
            auto & manifest = stopharm_manifest;
            std::string err;
            const auto & weights = params.stopharm_probe;
            const auto path = params.stopharm_manifest.empty()
                ? (std::filesystem::path(weights).parent_path() / "stopharm_threshold_manifest.json").string()
                : params.stopharm_manifest;
            if (!common_stopharm_load_manifest(path, manifest, err) ||
                !common_stopharm_load_safetensors(weights, stopharm_probe, err)) {
                SRV_ERR("StopHarm load failed: %s\n", err.c_str());
                return false;
            }
            if (!manifest.weights_sha256.empty() && common_stopharm_sha256_file(weights) != manifest.weights_sha256) {
                SRV_ERR("%s", "StopHarm weights checksum mismatch\n");
                return false;
            }
            // The common loader retains tau values but drops certification flags.
            const auto metadata = json::parse(std::ifstream(path), nullptr, false);
            auto & thresholds = manifest.thresholds;
            thresholds.erase(std::remove_if(thresholds.begin(), thresholds.end(), [&](const auto & entry) {
                return !metadata.contains("thresholds") || !metadata["thresholds"].contains(entry.first) ||
                       !metadata["thresholds"][entry.first].contains("certified") ||
                       metadata["thresholds"][entry.first]["certified"] != true;
            }), thresholds.end());

            stopharm_tau = params.stopharm_tau;
            if (stopharm_tau < 0) {
                manifest.tau_for_alpha(params.stopharm_alpha, stopharm_tau);
            }
            stopharm_suffix = common_tokenize(vocab, manifest.close_suffix, false, true);
            // HF hidden_states[0] is the embedding, block indices start at zero.
            // V15P1-STOPHARM-QWEN4-HC-TAP-1: the probe width is the tap width (n_embd * hc on QWEN4EXP); the manifest
            // may state either the tap width or the model's n_embd
            if (!common_stopharm_compatible(manifest, stopharm_probe, llama_model_stopharm_tap_dim(model_tgt),
                                            llama_model_n_embd(model_tgt), llama_model_n_layer(model_tgt)) ||
                stopharm_suffix.empty()) {
                SRV_ERR("%s", "incompatible StopHarm model, layer or suffix\n");
                return false;
            }
            stopharm_loaded = true;
        }

        n_ctx = llama_n_ctx(ctx_tgt);

        // HSF-5.P host KV mirror (experimental, off unless --kv-host-mirror is given)
        if (!params_base.kv_host_mirror.empty()) {
            if (!llama_kv_mirror_enable(ctx_tgt, params_base.kv_host_mirror.c_str())) {
                SRV_ERR("failed to enable the kv host mirror '%s'\n", params_base.kv_host_mirror.c_str());
                return false;
            }
        }

        add_bos_token = llama_vocab_get_add_bos(vocab);

        if (has_spec) {
            // spec_mtp doesn't use load a model internally, so we report 0.0 and 1.0 manually
            load_progress_callback(0.0f, &load_progress_spec);
            load_progress_spec.t_last_load_progress_ms = 0;  // reset so internal cbs aren't delayed

            {
                common_params params_dft = common_base_params_to_speculative(params_base);

                // progress callback
                params_dft.load_progress_callback           = load_progress_callback;
                params_dft.load_progress_callback_user_data = &load_progress_spec;

                node_hash_attach(params_dft, "dft");
                spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
                model_dft = spec_init->model();
                ctx_dft   = spec_init->context();

                if (has_draft && model_dft == nullptr) {
                    SRV_ERR("failed to load draft model, '%s'\n", params_dft.model.path.c_str());
                    return false;
                }

                if (ctx_dft == nullptr) {
                    SRV_ERR("%s", "failed to create MTP context\n");
                    return false;
                }

                params_base.speculative.draft.ctx_tgt = ctx_tgt;
                params_base.speculative.draft.ctx_dft = ctx_dft;
            }

            load_progress_callback(1.0f, &load_progress_spec);
        }

        if (has_mmproj) {
            if (callback_state) {
                callback_state(SERVER_STATE_LOADING, {{"stage", "mmproj_model"}});
            }

            if (!is_resume) {
                mtmd_helper_log_set(common_log_default_callback, nullptr);
            }

            mctx = mtmd_init_from_file(mmproj_path.c_str(), model_tgt, mparams);
            if (mctx == nullptr) {
                SRV_ERR("failed to load multimodal model, '%s'\n", mmproj_path.c_str());
                return false;
            }
            SRV_INF("loaded multimodal model, '%s'\n", mmproj_path.c_str());

            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by multimodal, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by multimodal, it will be disabled");
            }
        }

        if (!llama_memory_can_shift(llama_get_memory(ctx_tgt))) {
            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by this context, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by this context, it will be disabled");
            }
        }

        if (llama_model_n_swa(model_tgt) == 0) {
            if (params_base.swa_full) {
                params_base.swa_full = false;
                SRV_WRN("%s\n", "swa_full is not supported by this model, it will be disabled");
            }
        }

        n_swa = params_base.swa_full ? 0 : llama_model_n_swa(model_tgt);

        // Necessary similarity of prompt for slot selection
        slot_prompt_similarity = params_base.slot_prompt_similarity;

        const int n_ctx_train = llama_model_n_ctx_train(model_tgt);

        int n_ctx_slot = llama_n_ctx_seq(ctx_tgt);
        if (n_ctx_slot > n_ctx_train) {
            SRV_WRN("the slot context (%d) exceeds the training context of the model (%d) - capping\n", n_ctx_slot, n_ctx_train);
            n_ctx_slot = n_ctx_train;
        }

        slots.clear();

        ctx_tgt_seq_rm_type = common_context_can_seq_rm(ctx_tgt);
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            SRV_WRN("%s", "speculative decoding not supported by this context\n");
        }

        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
            SRV_TRC("%s", "speculative decoding will use checkpoints\n");
        }

        // [KPF-64-SNAPSLOT-COPY] eligibility: recurrent rollback memory with >= 4 snapshot slots, no SWA, and a
        // drafter whose checkpointed state can be taken after the final chunk: none, or MTP (its draft KV is a
        // plain attention cache written with a pos cap of N-5, and it stashes no speculative state). Other
        // drafters (EAGLE3/DFlash/DSpark boundary stash, draft model) keep the classic n-4 cut.
        {
            const char * env = getenv("LLAMA_SNAPSLOT_CKPT");
            const bool want = env != nullptr && atoi(env) != 0;
            // a -md file is allowed only as an MTP sidecar head (every type MTP or none): its ctx is the same MTP context type
            bool spec_ok = true;
            for (const auto t : params_base.speculative.types) {
                // DFlash/DFlash2: the drafter keeps no speculative stash (no get_state); its draft context is a plain
                // attention KV of injected target features, so the N-5 pos cap reproduces the cut path's draft blob
                spec_ok = spec_ok && (t == COMMON_SPECULATIVE_TYPE_NONE || t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP ||
                                      t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH);
            }
            // GPU-ZOS-2 overlap-process writes ctx_dft on a worker after the decode: the copy cannot read it there
            spec_ok = spec_ok && !zos2.overlap_process;
            spec_ok = spec_ok && (ctx_dft == nullptr || llama_memory_set_state_write_pos_cap(llama_get_memory(ctx_dft), -1));
            snapslot_ckpt = want && ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS &&
                            llama_n_rs_seq(ctx_tgt) >= 4 && n_swa == 0 && spec_ok && params_base.n_ctx_checkpoints > 0;
            if (want) {
                SRV_INF("KPF-64-SNAPSLOT-COPY: LLAMA_SNAPSLOT_CKPT=1 -> %s (seq_rm_type=%d n_rs_seq=%u n_swa=%d spec_ok=%d)\n",
                        snapslot_ckpt ? "ENABLED (n-4 cut replaced by snapshot-slot copy)" : "REFUSED (classic n-4 cut)",
                        (int) ctx_tgt_seq_rm_type, llama_n_rs_seq(ctx_tgt), n_swa, (int) spec_ok);
            }
        }

        // GPU-ZOS-2: the gate reads this line (design section 8)
        SRV_INF("GPU-ZOS-2: LLAMA_ZOS2 lazy-save=%d greedy-fast=%d overlap-process=%d\n",
                (int) zos2.lazy_save, (int) zos2.greedy_fast, (int) zos2.overlap_process);

        if (spec_exact != SPEC_EXACT_OFF) {
            SRV_INF("speculative exactness mode (LLAMA_SPEC_EXACT) = %s, target seq_rm type = %d\n",
                    spec_exact_mode_name(spec_exact), (int) ctx_tgt_seq_rm_type);
        }

        // INF-77 DS41-C1: an inexact serving mode must announce itself unmissably, every launch.
        if (spec_exact == SPEC_EXACT_BATCHED_UNSAFE) {
            SRV_WRN("%s", "***************************************************************************\n");
            SRV_WRN("%s", "*** LLAMA_SPEC_EXACT=batched-greedy-inexact -- GREEDY OUTPUT IS NOT EXACT ***\n");
            SRV_WRN("%s", "*** temp<=0 requests take the BATCHED speculative verification path.     ***\n");
            SRV_WRN("%s", "*** Continuations may differ from an unaccelerated greedy run. This is a ***\n");
            SRV_WRN("%s", "*** MEASUREMENT mode (INF-77 DS41-T5/C1), not a serving default.         ***\n");
            SRV_WRN("%s", "***************************************************************************\n");
        }

        if (spec_exact == SPEC_EXACT_ROW) {
            if (!rowexact_threshold_configured()) {
                throw std::runtime_error("LLAMA_SPEC_EXACT=row requires GGML_ROWEXACT_N > 0");
            }
            if (params_base.n_parallel != 1) {
                throw std::runtime_error("LLAMA_SPEC_EXACT=row currently requires -np 1 to prevent mixed prompt/verification batches");
            }
            if (params_base.n_gpu_layers != 0) {
                throw std::runtime_error("LLAMA_SPEC_EXACT=row currently requires a CPU-only target (-ngl 0)");
            }

            // Row-exact kernels are only for target verification. Prompt tails can
            // have the same width as a verification batch, so width is not a safe
            // phase discriminator.
            llama_set_rowexact(ctx_tgt, false);
            if (ctx_dft != nullptr) {
                llama_set_rowexact(ctx_dft, false);
            }
        }

        // setup slots
        SRV_INF("initializing, n_slots = %d, n_ctx_slot = %d, kv_unified = '%s'\n",
                params_base.n_parallel, n_ctx_slot, params_base.kv_unified ? "true" : "false");

        // initialize slots
        for (int i = 0; i < params_base.n_parallel; i++) {
            slots.emplace_back();
        }

        // try speculative decoding
        if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            try {
                spec.reset(common_speculative_init(params_base.speculative, params_base.n_parallel));
            } catch (const std::exception & e) {
                SRV_ERR("failed to initialize speculative decoding context: %s\n", e.what());
            }
        }

        if (ctx_dft) {
            ctx_dft_seq_rm_type = common_context_can_seq_rm(ctx_dft);
        }

        if (spec) {
            SRV_TRC("%s", "speculative decoding context initialized\n");
        } else {
            spec_init.reset();
            ctx_dft   = nullptr;
            model_dft = nullptr;
        }

        for (int i = 0; i < params_base.n_parallel; i++) {
            server_slot & slot = slots[i];

            slot.id      = i;
            slot.ctx_tgt = ctx_tgt;
            slot.spec_tree_seq0 = params_base.speculative.tree_seqs_per_slot() > 1
                ? params_base.n_parallel + i * (params_base.speculative.tree_seqs_per_slot() - 1)
                : -1;
            slot.spec_tree_batch = params_base.speculative.draft_tree_nodes != 0 &&
                params_base.speculative.draft_tree_mode == COMMON_DTREE_MODE_BATCH;
            slot.ctx_dft = ctx_dft;
            slot.spec    = spec.get();
            slot.n_ctx   = n_ctx_slot;

            slot.mctx                   = mctx;
            slot.prompt.tokens.has_mtmd = mctx != nullptr;

            SLT_TRC(slot, "new slot, n_ctx = %d\n", slot.n_ctx);

            slot.callback_on_release = [this](int id_slot) {
                if (stopharm_loaded && llama_get_stopharm_tap_layer(ctx_tgt) >= 0 &&
                        std::none_of(slots.begin(), slots.end(), [](const server_slot & s) { return s.stopharm != nullptr; })) {
                    llama_set_stopharm_tap_layer(ctx_tgt, -1);
                }
                queue_tasks.pop_deferred_task(id_slot);
            };

            slot.reset();
        }

        {
            const char * LLAMA_TRACE = getenv("LLAMA_TRACE");
            trace = LLAMA_TRACE ? atoi(LLAMA_TRACE) : 0;

            if (trace) {
                SRV_WRN("LLAMA_TRACE = %d\n", trace);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_DEBUG = getenv("LLAMA_SERVER_SLOTS_DEBUG");
            slots_debug = LLAMA_SERVER_SLOTS_DEBUG ? atoi(LLAMA_SERVER_SLOTS_DEBUG) : 0;

            if (slots_debug) {
                SRV_WRN("LLAMA_SERVER_SLOTS_DEBUG = %d\n", slots_debug);
            }
        }

        // the update_slots() logic will always submit a maximum of n_batch or n_parallel tokens
        // note that n_batch can be > n_ctx (e.g. for non-causal attention models such as BERT where the KV cache is not used)
        {
            const int32_t n_batch = llama_n_batch(ctx_tgt);
            batch.init(std::max(n_batch, params_base.n_parallel));
        }

        chunk_init();

        // A model reload also resets the spill index.
        const bool spill_dir_clean = server_prompt_cache::cleanup_orphan_spills(params_base.slot_save_path);
        if (params_base.cache_ram_mib != 0) {
            if (params_base.cache_ram_mib < 0) {
                SRV_TRC("prompt cache is enabled, size limit: %s\n", "no limit");
            } else {
                SRV_TRC("prompt cache is enabled, size limit: %d MiB\n", params_base.cache_ram_mib);
            }
            SRV_TRC("%s", "use `--cache-ram 0` to disable the prompt cache\n");

            prompt_cache = std::make_unique<server_prompt_cache>(params_base.cache_ram_mib, n_ctx);
            prompt_cache->copy_min_lcp = params_base.cache_ram_copy_min;
            // #34873 disk-cache: evicted / no-headroom states are spilled (framed, atomic) under --slot-save-path and
            // reloaded into RAM by server_prompt_cache::load() when they are the best match
            prompt_cache->disk_dir = params_base.slot_save_path;
            prompt_cache->limit_disk_size = params_base.cache_disk_mib < 0 ? SIZE_MAX :
                std::min<uint64_t>(uint64_t(params_base.cache_disk_mib) * 1024 * 1024, SIZE_MAX - 1);
            if (!spill_dir_clean) {
                SRV_WRN("%s", "disabling prompt cache disk spill after orphan cleanup failed\n");
                prompt_cache->limit_disk_size = 0;
            }
        } else {
            SRV_TRC("%s", "prompt cache is disabled - use `--cache-ram N` to enable it\n");
        }
        SRV_TRC("%s", "for more info see https://github.com/ggml-org/llama.cpp/pull/16391\n");

        if (params_base.n_ctx_checkpoints > 0) {
            SRV_TRC("context checkpoints enabled, max = %d, min spacing = %d, gen_interval = %d, gen_tail_margin = %d, gen_boundaries = %s\n",
                    params_base.n_ctx_checkpoints, params_base.checkpoint_min_step,
                    params_base.checkpoint_gen_interval, params_base.checkpoint_gen_tail_margin,
                    params_base.checkpoint_gen_boundaries ? "on" : "off");
        } else {
            SRV_TRC("%s", "context checkpoints disabled\n");
        }

        if (!params_base.model_alias.empty()) {
            // backward compat: use first alias as model name
            model_name = *params_base.model_alias.begin();
        } else if (!params_base.model.get_name().empty()) {
            model_name = params_base.model.get_name();
        } else {
            // fallback: derive model name from file name
            auto model_path = std::filesystem::path(params_base.model.path);
            model_name = model_path.filename().string();
        }

        model_aliases = params_base.model_alias;
        model_tags    = params_base.model_tags;

        slot_fork_mode = init_slot_fork_mode();
        for (auto & slot : slots) {
            slot.fork_enabled = slot_fork_mode != SLOT_FORK_NONE;
        }

        // propagate new defaults back to caller
        params = params_base;

        if (!is_resume) {
            return init();
        }

        if (callback_state) {
            callback_state(SERVER_STATE_READY, {});
        }

        return true;
    }

    // unlike load_model(), this is only called once during initialization
    bool init() {
        GGML_ASSERT(ctx_tgt   != nullptr);
        GGML_ASSERT(model_tgt != nullptr);

        GGML_ASSERT(!sleeping);

        // wiring up server queues
        queue_tasks.on_new_task([this](server_task && task) {
            process_single_task(std::move(task));
        });
        queue_tasks.on_update_slots([this]() {
            update_slots();
        });
        queue_tasks.on_sleeping_state([this](bool sleeping) {
            handle_sleeping_state(sleeping);
        });

        metrics.init();

        if (params_base.cache_idle_slots) {
            if (params_base.cache_ram_mib == 0) {
                SRV_WRN("%s", "--cache-idle-slots requires --cache-ram, disabling\n");
                params_base.cache_idle_slots = false;
            } else {
                if (params_base.kv_unified) {
                    SRV_TRC("%s", "idle slots will be saved to prompt cache and cleared upon starting a new task\n");
                } else {
                    // without a unified KV cache, clearing a slot frees no reusable room, so we only
                    // publish a RAM-cache copy of idle slots (their KV stays in VRAM) [TAG_IDLE_SLOT_CLEAR]
                    SRV_TRC("%s", "idle slots will be saved to prompt cache upon starting a new task\n");
                }
                SRV_DBG("%s", "__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__\n");
            }
        }

        {
            const std::string & cfg = params_base.ui_config_json;
            if (!cfg.empty()) {
                try {
                    json json_settings = json::parse(cfg);
                    json_ui_settings = json_settings;
                } catch (const std::exception & e) {
                    SRV_ERR("%s: failed to parse UI config: %s\n", __func__, e.what());
                    return false;
                }
            }
        }

        // populate chat template params
        {
            common_chat_templates_ptr chat_templates;
            bool enable_thinking = false;

            try {
                chat_templates = common_chat_templates_init(model_tgt, params_base.chat_template);

                SRV_TRC("%s: chat template, example_format: '%s'\n", __func__,
                    common_chat_format_example(chat_templates.get(), params_base.use_jinja, params_base.default_template_kwargs).c_str());

                // thinking is enabled if:
                // 1. It's not explicitly disabled via --reasoning off
                // 2. The chat template supports it
                const bool template_supports_thinking = params_base.use_jinja && common_chat_templates_support_enable_thinking(chat_templates.get());
                enable_thinking = params_base.enable_reasoning != 0 && template_supports_thinking;
                SRV_TRC("%s: chat template, thinking = %d\n", __func__, enable_thinking);
            } catch (const std::exception & e) {
                SRV_ERR("%s: chat template parsing error: %s\n", __func__, e.what());
                SRV_ERR("%s: please consider disabling jinja via --no-jinja, or use a custom chat template via --chat-template\n", __func__);
                SRV_ERR("%s: for example: --no-jinja --chat-template chatml\n", __func__);
                return false;
            }

            // IMPORTANT: chat_params is reused across sleeping / resuming states,
            //            never store llama_context/llama_model pointers in chat_params,
            //            as they may be invalidated after sleeping
            chat_params = {
                /* use_jinja             */ params_base.use_jinja,
                /* prefill_assistant     */ params_base.prefill_assistant,
                /* reasoning_format      */ params_base.reasoning_format,
                /* chat_template_kwargs  */ params_base.default_template_kwargs,
                /* tmpls                 */ std::move(chat_templates),
                /* allow_image           */ mctx ? mtmd_support_vision(mctx) : false,
                /* allow_audio           */ mctx ? mtmd_support_audio (mctx) : false,
                /* allow_video           */ mctx ? mtmd_helper_support_video(mctx) : false,
                /* enable_thinking       */ enable_thinking,
                /* reasoning_budget      */ params_base.sampling.reasoning_budget_tokens,
                /* reasoning_budget_msg  */ params_base.sampling.reasoning_budget_message,
                /* media_path            */ params_base.media_path,
                /* force_pure_content    */ params_base.force_pure_content_parser
            };

            {
                auto caps = common_chat_templates_get_caps(chat_params.tmpls.get());
                auto it = params_base.default_template_kwargs.find("preserve_reasoning");
                bool supported = caps.at("supports_preserve_reasoning");
                bool enabled = it != params_base.default_template_kwargs.end();
                if (supported && !enabled) {
                    SRV_INF("%s", "chat template supports preserving reasoning, consider enabling it via --reasoning-preserve\n");
                }
                if (!supported && enabled) {
                    SRV_WRN("%s", "chat template does NOT support preserving reasoning, --reasoning-preserve has no effect\n");
                }
            }
        }

        return true;
    }

    //
    // [KPF-11..14] cross-slot prefix fork
    //

    slot_fork_mode_t init_slot_fork_mode() {
        const int32_t n_min = params_base.slot_fork_min_tokens;
        if (n_min <= 0) {
            return SLOT_FORK_NONE; // the champion path: nothing below runs
        }

        auto off = [&](const char * why) {
            SRV_WRN("--slot-fork-min-tokens %d: cross-slot prefix fork disabled: %s\n", n_min, why);
            return SLOT_FORK_NONE;
        };

        if (params_base.n_parallel < 2) {
            return off("needs --parallel >= 2");
        }
        if (!params_base.kv_unified) {
            return off("needs --kv-unified (a zero-copy share needs both sequences in one KV stream)");
        }
        if (mctx) {
            return off("not supported with multimodal");
        }
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            return off("the context has no memory");
        }

        const bool need_ckpt =
            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS   ||
            n_swa > 0;

        slot_fork_mode_t mode = SLOT_FORK_NONE;

        if (!need_ckpt) {
            if (ctx_dft && ctx_dft_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_PART) {
                return off("the draft context needs checkpoints while the target does not");
            }
            mode = SLOT_FORK_KV;
        } else {
            if (params_base.n_ctx_checkpoints <= 0) {
                return off("needs context checkpoints (--ctx-checkpoints > 0)");
            }
            // capability probes: an empty range changes nothing
            if (!llama_memory_seq_cp_ext(llama_get_memory(ctx_tgt), 0, 1, 0, 0, LLAMA_MEMORY_SEQ_CP_FLAGS_ATTN_ONLY)) {
                return off("the target memory cannot share attention cells");
            }
            if (ctx_dft && !llama_memory_seq_cp_ext(llama_get_memory(ctx_dft), 0, 1, 0, 0, LLAMA_MEMORY_SEQ_CP_FLAGS_ATTN_ONLY)) {
                return off("the draft memory cannot share attention cells");
            }
            mode = SLOT_FORK_CKPT;
        }

        SRV_INF("cross-slot prefix fork enabled: mode = %s, min tokens = %d, cache_idle_slots = %d\n",
                mode == SLOT_FORK_KV ? "kv" : "checkpoint", n_min, (int) params_base.cache_idle_slots);

        return mode;
    }

    // the reuse the dst slot already has for this task: its own LCP or checkpoint, including what a
    // --cache-ram load in get_available_slot just put there
    int32_t slot_fork_own_reuse(const server_slot & dst, const server_task & task) const {
        const int32_t lcp = dst.prompt.tokens.get_common_prefix(task.tokens);
        if (lcp <= 0) {
            return 0;
        }

        if (slot_fork_mode == SLOT_FORK_KV || lcp == dst.prompt.n_tokens()) {
            return lcp;
        }

        int32_t best = 0;
        for (const auto & ckpt : dst.prompt.checkpoints) {
            if (ckpt.n_tokens <= lcp) {
                best = std::max<int32_t>(best, ckpt.n_tokens);
            }
        }

        return best;
    }

    struct slot_fork_candidate {
        server_slot * src = nullptr;
        int32_t       p   = 0;
        const common_prompt_checkpoint * ckpt = nullptr; // kind == checkpoint
        const char *  kind = "none";
        bool          idle = false;
    };

    // [KPF-19.1] the draft context carries state that an attention-only seq_cp does not share (SWA window,
    // recurrent rows). A plain drafter KV (e.g. MTP) is fully shared by seq_cp_attn.
    bool slot_fork_dft_needs_state() const {
        return ctx_dft && (llama_model_n_swa(llama_get_model(ctx_dft)) > 0 ||
                           ctx_dft_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_PART);
    }

    // pick the largest fork position over every other slot, busy ones included.
    // ties: idle source first, then the most recently used
    slot_fork_candidate find_fork_source(const server_slot & dst, const server_task & task, const std::vector<common_adapter_lora_info> & dst_lora) {
        slot_fork_candidate best;

        const int32_t n_task = task.tokens.size();
        const int32_t n_min  = params_base.slot_fork_min_tokens;

        auto consider = [&](server_slot & src, int32_t p, const common_prompt_checkpoint * ckpt, const char * kind) {
            const bool idle = !src.is_processing();
            bool better = best.src == nullptr || p > best.p;
            if (!better && p == best.p) {
                if (idle != best.idle) {
                    better = idle;
                } else {
                    better = src.t_last_used > best.src->t_last_used;
                }
            }
            if (better) {
                best = { &src, p, ckpt, kind, idle };
            }
        };

        for (auto & src : slots) {
            if (src.id == dst.id) {
                continue;
            }
            // a child waiting for its parent is about to be overwritten by copy_state_to
            if (src.state == SLOT_STATE_WAIT_OTHER) {
                continue;
            }
            if (src.prompt.tokens.empty() || src.prompt.tokens.has_mtmd || src.kv_altered) {
                continue;
            }
            // the cached KV was computed under src's adapters
            if (!are_lora_equal(src.lora, dst_lora)) {
                continue;
            }

            const int32_t lcp = src.prompt.tokens.get_common_prefix(task.tokens);
            if (lcp < n_min) {
                continue;
            }

            const llama_pos src_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), src.id);

            if (slot_fork_mode == SLOT_FORK_KV) {
                const int32_t p = std::min(lcp, n_task - 1);
                // src must hold every position in [0, p)
                if (llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), src.id) != 0 || src_pos_max < p - 1) {
                    continue;
                }
                consider(src, p, nullptr, "kv");
                continue;
            }

            // SLOT_FORK_CKPT
            // the exact end of an idle source: snapshot its live non-rollbackable state at launch
            if (!src.is_processing() && src.prompt.n_tokens() == lcp && lcp < n_task && src_pos_max == lcp - 1 && n_swa == 0) {
                consider(src, lcp, nullptr, "end");
            }

            for (const auto & ckpt : src.prompt.checkpoints) {
                const int32_t p = (int32_t) ckpt.n_tokens;
                if (p <= 0 || p > lcp || p >= n_task || p < n_min) {
                    continue;
                }
                if (ckpt.data_tgt.empty() || (slot_fork_dft_needs_state() && ckpt.data_dft.empty())) {
                    continue;
                }
                // positions must equal token indices, and src must still hold the attention cells
                if (ckpt.pos_max + 1 != p || src_pos_max < p - 1) {
                    continue;
                }
                // SWA: the same acceptance test pre_decode applies when it restores a checkpoint, so dst does not
                // fall back to a full re-process right after the fork
                if (n_swa > 0 && !(ckpt.pos_min < std::max(0, p - n_swa) || ckpt.pos_min == 0)) {
                    continue;
                }
                consider(src, p, &ckpt, "checkpoint");
            }
        }

        return best;
    }

    // dst becomes exactly what it would be had it processed task.tokens[0, p) itself: attention cells
    // [0, p) shared with src (zero copy), non-rollbackable state at p in dst's OWN rows, prompt tokens and
    // checkpoints up to p. pre_decode then takes n_past = p through its ordinary path.
    void do_slot_fork(server_slot & dst, const server_task & task, const slot_fork_candidate & c) {
        const int64_t t_start = ggml_time_us();

        server_slot & src = *c.src;
        const int32_t p   = c.p;

        common_prompt_checkpoint snap;
        const common_prompt_checkpoint * ckpt = c.ckpt;

        if (slot_fork_mode == SLOT_FORK_CKPT && ckpt == nullptr) {
            // kind == end: the idle source's live state is the state at p
            snap.id_task = -1;
            snap.update_pos(p,
                    llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), src.id),
                    llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), src.id));
            snap.update_tgt(ctx_tgt, src.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            if (slot_fork_dft_needs_state()) {
                snap.update_dft(ctx_dft, src.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            }
            common_speculative_get_state(spec.get(), src.id, snap.data_spec);
            // the junction is what the next sibling forks from, once this idle source is purged
            snap.pinned = true;
            ckpt = &snap;
        }

        // target
        common_context_seq_rm(ctx_tgt, dst.id, -1, -1);
        if (slot_fork_mode == SLOT_FORK_KV) {
            common_context_seq_cp(ctx_tgt, src.id, dst.id, 0, p);
        } else {
            if (!common_context_seq_cp_attn(ctx_tgt, src.id, dst.id, 0, p)) {
                GGML_ABORT("attention-only seq_cp failed after a successful capability probe");
            }
            ckpt->load_tgt(ctx_tgt, dst.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        }

        // draft
        if (ctx_dft) {
            common_context_seq_rm(ctx_dft, dst.id, -1, -1);
            if (slot_fork_mode == SLOT_FORK_KV) {
                common_context_seq_cp(ctx_dft, src.id, dst.id, 0, p);
            } else {
                if (!common_context_seq_cp_attn(ctx_dft, src.id, dst.id, 0, p)) {
                    GGML_ABORT("attention-only seq_cp failed on the draft context after a successful capability probe");
                }
                if (slot_fork_dft_needs_state()) {
                    ckpt->load_dft(ctx_dft, dst.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }
            }
        }

        if (slot_fork_mode == SLOT_FORK_CKPT) {
            // the drafter's stashed boundary state (e.g. eagle3 g_embd), as the slot's own restore does
            common_speculative_set_state(spec.get(), dst.id, ckpt->data_spec);
        }

        // prompt: tokens [0, p) and the source checkpoints that lie inside them
        {
            server_tokens toks = task.tokens.clone();
            toks.keep_first(p);
            dst.prompt.tokens = std::move(toks);
        }

        dst.prompt.checkpoints.clear();
        for (const auto & cur : src.prompt.checkpoints) {
            if (cur.n_tokens <= p && cur.pos_max < p) {
                dst.prompt.checkpoints.push_back(cur);
            }
        }
        if (ckpt == &snap) {
            // the source may already carry a pinned checkpoint of this exact state (e.g. its `checkpoint_at: [-1]`):
            // that one was cloned above, so do not hold the same snapshot twice
            const bool have = std::any_of(dst.prompt.checkpoints.begin(), dst.prompt.checkpoints.end(),
                    [&](const common_prompt_checkpoint & cur) {
                        return cur.pinned && cur.n_tokens == snap.n_tokens && cur.pos_max == snap.pos_max;
                    });
            if (!have) {
                dst.prompt.checkpoints.push_back(std::move(snap));
            }
        }
        // keep the capacity bound: drop the oldest unpinned first
        while (dst.prompt.checkpoints.size() > (size_t) std::max(1, params_base.n_ctx_checkpoints)) {
            // keep the oldest checkpoint (shared-prefix anchor, index 0) when capacity > 1
            const bool keep_anchor = params_base.n_ctx_checkpoints > 1;
            auto it = std::find_if(std::next(dst.prompt.checkpoints.begin(), keep_anchor ? 1 : 0), dst.prompt.checkpoints.end(),
                    [](const common_prompt_checkpoint & cur) { return !cur.pinned; });
            if (it == dst.prompt.checkpoints.end()) {
                break;
            }
            dst.prompt.checkpoints.erase(it);
        }

        dst.kv_altered    = false;
        dst.content_changed();
        dst.fork_n_tokens = p;
        dst.fork_src_slot = src.id;
        dst.fork_src_kind = c.kind;

        n_slot_forks_total       += 1;
        n_slot_fork_tokens_total += p;

        SLT_INF(dst, "slot fork: src = %d (%s), kind = %s, n_fork_tokens = %d, task.n_tokens = %d, t = %.2f ms\n",
                src.id, c.idle ? "idle" : "busy", c.kind, p, (int) task.tokens.size(), (ggml_time_us() - t_start) / 1000.0);
    }

    bool slot_fork_eligible(const server_task & task, const std::vector<common_adapter_lora_info> & lora) const {
        if (slot_fork_mode == SLOT_FORK_NONE) {
            return false;
        }
        if (task.type != SERVER_TASK_TYPE_COMPLETION) {
            return false;
        }
        // n > 1 children copy the parent's whole state at DONE_PROMPT (copy_state_to)
        if (task.is_child()) {
            return false;
        }
        if (!task.params.cache_prompt || !task.params.slot_fork) {
            return false;
        }
        if (task.tokens.has_mtmd || lora_all_alora(lora)) {
            return false;
        }
        return (int32_t) task.tokens.size() > params_base.slot_fork_min_tokens;
    }

    // the adapters launch_slot_with_task will give the slot for this task
    std::vector<common_adapter_lora_info> task_lora(const server_task & task) const {
        return task.params.lora.empty() ? params_base.lora_adapters : construct_lora_list(task.params.lora);
    }

    void try_slot_fork(server_slot & dst, const server_task & task) {
        if (!slot_fork_eligible(task, dst.lora)) {
            return;
        }

        const slot_fork_candidate best = find_fork_source(dst, task, dst.lora);
        if (best.src == nullptr || best.p < params_base.slot_fork_min_tokens) {
            return;
        }

        const int32_t own = slot_fork_own_reuse(dst, task);
        if (best.p <= own) {
            SLT_DBG(dst, "slot fork skipped: own reuse %d >= fork %d from slot %d\n", own, best.p, best.src->id);
            return;
        }

        do_slot_fork(dst, task, best);
    }

    server_slot * get_slot_by_id(int id_slot) {
        // note: allow id_slot to be out of bounds (wrap around)
        id_slot = id_slot % slots.size();

        for (server_slot & slot : slots) {
            if (slot.id == id_slot) {
                return &slot;
            }
        }

        return nullptr;
    }

    server_slot * get_slot_by_cmpl_id(const std::string & cmpl_id) {
        if (cmpl_id.empty()) {
            return nullptr;
        }

        for (server_slot & slot : slots) {
            if (slot.is_processing() && slot.task && slot.task->params.oaicompat_cmpl_id == cmpl_id) {
                return &slot;
            }
        }

        return nullptr;
    }

    // Opt-in reorder planner (chunk-KV reuse P1a). The request marked order-insensitive segments; if those segments can
    // be rebuilt in the order of a cached prompt so that the request becomes a longer exact-prefix hit, rewrite
    // the task's tokens. Tokens outside the segments never move. Never called unless the request sent `kv_reorder`.
    // Exact for every memory type: the cached state is the true state for the (reordered) history, nothing is shifted.
    void kv_reorder_apply(server_task & task) {
        const int64_t t_start = ggml_time_us();

        json rep = json{ {"requested", true}, {"applied", false} };
        task.params.kv_reorder_report = rep;
        auto & report = task.params.kv_reorder_report;

        auto skip = [&](const char * why) {
            report["reason"] = why;
            SRV_INF("kv_reorder: not applied (%s)\n", why);
        };

        if (task.type != SERVER_TASK_TYPE_COMPLETION) { return skip("not a completion task"); }
        if (!task.params.cache_prompt)                { return skip("cache_prompt is off"); }
        if (task.is_parent() || task.params.n_cmpl > 1) { return skip("n_cmpl > 1"); }
        if (task.tokens.has_media())                  { return skip("multimodal prompt"); }

        const llama_tokens & prompt = task.tokens.get_tokens();

        std::vector<bool> pinned;
        if (!server_reorder::pinned_from_segments(prompt.size(), task.params.kv_reorder_segments, pinned)) {
            return skip("invalid segments");
        }

        // junctions of an unmodified prompt: where each marked segment starts, and where the last one ends
        auto segment_junctions = [&]() {
            std::vector<int32_t> j;
            for (const auto & sg : task.params.kv_reorder_segments) {
                j.push_back(sg.offset);
                j.push_back(sg.offset + sg.n_tokens);
            }
            std::sort(j.begin(), j.end());
            j.erase(std::unique(j.begin(), j.end()), j.end());
            j.erase(std::remove_if(j.begin(), j.end(), [&](int32_t v) { return v <= 0 || v >= (int32_t) prompt.size(); }), j.end());
            return j;
        };

        // candidates, newest first: idle slots by last use, then the prompt cache (newest state last in the list)
        const bool any_prefix = ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_PART && n_swa == 0;

        std::vector<server_reorder::candidate> cands;
        std::vector<json> cand_src;

        auto add_cand = [&](const server_prompt & sp, json src) {
            if (sp.tokens.empty() || sp.tokens.has_media() || sp.approx) {
                return;
            }
            server_reorder::candidate c;
            c.toks       = &sp.tokens.get_tokens();
            c.any_prefix = any_prefix;
            for (const auto & ck : sp.checkpoints) {
                c.ckpts.push_back((int32_t) ck.n_tokens);
            }
            cands.push_back(std::move(c));
            cand_src.push_back(std::move(src));
        };

        {
            std::vector<const server_slot *> idle;
            for (const auto & sl : slots) {
                if (!sl.is_processing() && (task.id_slot == -1 || sl.id == task.id_slot)) {
                    idle.push_back(&sl);
                }
            }
            std::stable_sort(idle.begin(), idle.end(), [](const server_slot * a, const server_slot * b) {
                return a->t_last_used > b->t_last_used;
            });
            for (const server_slot * sl : idle) {
                add_cand(sl->prompt, json{ {"slot", sl->id} });
            }
        }
        if (prompt_cache && task.id_slot == -1) {
            int idx = 0;
            for (auto it = prompt_cache->states.rbegin(); it != prompt_cache->states.rend(); ++it, ++idx) {
                add_cand(it->prompt, json{ {"cache_state", idx} });
            }
        }

        report["n_candidates"] = (int) cands.size();
        report["n_segment_tokens"] = (int) std::count(pinned.begin(), pinned.end(), false);

        server_reorder::config cfg;
        if (task.params.kv_reorder_min_gain  > 0) { cfg.min_gain  = task.params.kv_reorder_min_gain; }
        if (task.params.kv_reorder_budget_ms > 0) { cfg.budget_us = (int64_t) task.params.kv_reorder_budget_ms * 1000; }

        server_reorder::result res;
        const bool ok = !cands.empty() && server_reorder::plan(prompt, cands, pinned, cfg, res);
        report["plan_ms"] = (ggml_time_us() - t_start) / 1000.0;

        if (!ok) {
            task.params.kv_reorder_junctions = segment_junctions();
            return skip(cands.empty() ? "no cached prompt" : "no reordering beats the baseline prefix");
        }

        llama_tokens reordered(prompt.size());
        int32_t n_moved = 0;
        for (size_t k = 0; k < prompt.size(); k++) {
            reordered[k] = prompt[res.perm[k]];
            n_moved += res.perm[k] != (int32_t) k;
        }

        // message spans refer to the original token positions: drop those that start inside a movable segment
        {
            auto & spans = task.params.message_spans.spans;
            spans.erase(std::remove_if(spans.begin(), spans.end(), [&](const common_chat_msg_span & sp) {
                return sp.pos < pinned.size() && !pinned[sp.pos];
            }), spans.end());
        }

        task.tokens = server_tokens(reordered, false);
        task.params.kv_reorder_junctions = res.junctions;
        {
            // the end of the last marked segment is a junction too (start of the pinned tail)
            int32_t end = 0;
            for (const auto & sg : task.params.kv_reorder_segments) { end = std::max(end, sg.offset + sg.n_tokens); }
            if (end > 0 && end < (int32_t) prompt.size()) {
                task.params.kv_reorder_junctions.push_back(end);
            }
            std::sort(task.params.kv_reorder_junctions.begin(), task.params.kv_reorder_junctions.end());
            task.params.kv_reorder_junctions.erase(std::unique(task.params.kv_reorder_junctions.begin(), task.params.kv_reorder_junctions.end()),
                                                   task.params.kv_reorder_junctions.end());
        }

        report["applied"]          = true;
        report["candidate"]        = cand_src[res.candidate];
        report["baseline_prefix"]  = res.baseline_prefix;
        report["reordered_prefix"] = res.reordered_prefix;
        report["common_prefix"]    = res.common_prefix;
        report["n_pieces"]         = res.n_pieces;
        report["n_moved"]          = n_moved;
        report["timed_out"]        = res.timed_out;

        SRV_INF("kv_reorder: applied, candidate %s, reusable prefix %d -> %d (common %d), pieces %d, moved %d tokens, %.2f ms\n",
                cand_src[res.candidate].dump().c_str(), res.baseline_prefix, res.reordered_prefix, res.common_prefix,
                res.n_pieces, n_moved, report["plan_ms"].get<double>());
    }

    // chunk-KV reuse (P1, KPF-62.5): set up the store at load time. Off (champion behaviour) unless --chunk-store-mib > 0.
    // Refuses, with a logged reason, on memory the chunk API cannot serve (hybrid / recurrent / SWA), with a multimodal
    // projector, and with speculative decoding / MTP / DFlash (the drafter's own KV would not see the injected chunks:
    // ctx_dft coverage is a refusal in v1). The K re-rotation self-check (P0_THRESHOLDS section 2, NMSE <= 1e-6) runs and
    // is logged on every launch; a failure disables the store.
    void chunk_init() {
        chunk_store.reset();
        if (ctx_chunk) {
            llama_free(ctx_chunk);
            ctx_chunk = nullptr;
        }
        chunk_fp.clear();
        chunk_off_reason.clear();

        if (params_base.chunk_store_mib <= 0) {
            chunk_off_reason = "chunk store off (--chunk-store-mib 0)";
            return;
        }

        auto off = [&](const std::string & why) {
            chunk_off_reason = why;
            SRV_WRN("chunk-KV store DISABLED: %s; requests with kv_chunks are served as without it\n", why.c_str());
        };

        char why[256] = {0};
        if (!llama_chunk_kv_supported(ctx_tgt, why, sizeof(why))) {
            return off(std::string("memory not supported: ") + why);
        }
        if (mctx) {
            return off("a multimodal projector is loaded (mtmd chunks are excluded in v1)");
        }
        if (spec || ctx_dft) {
            return off("speculative decoding / MTP / DFlash is active (drafter KV coverage is not implemented in v1)");
        }
        // the K-shift graph re-rotates EVERY cell of every stream (a zero shift for cells that do not move). With a
        // quantized K cache that re-quantizes the cells of other slots, so an inject would change requests that carry no
        // chunk. f32/f16/bf16 K: a zero rotation is an exact identity.
        if (ggml_is_quantized(params_base.cache_type_k)) {
            return off(string_format("quantized K cache (%s): a K re-rotation would re-quantize other slots' cells; use -ctk f16 or f32",
                    ggml_type_name(params_base.cache_type_k)));
        }

        double worst = 0.0;
        for (llama_pos d : { 1, 17, 300, 4096 }) {
            double e = -1.0;
            const bool ran  = llama_chunk_kv_rope_selfcheck(ctx_tgt, d, &e);
            const bool pass = ran && e >= 0.0 && e <= 1e-6;
            SRV_INF("chunk-KV rope self-check: delta = %4d, round-trip NMSE = %.3e (limit 1e-6): %s\n", (int) d, e, pass ? "PASS" : "FAIL");
            if (!pass) {
                return off(string_format("rope self-check failed at delta %d (NMSE %.3e)", (int) d, e));
            }
            worst = std::max(worst, e);
        }

        auto cparams = common_context_params_to_llama(params_base);
        cparams.n_ctx      = (uint32_t) params_base.chunk_max_tokens;
        cparams.n_seq_max  = 1;
        cparams.kv_unified = true;
        cparams.n_rs_seq   = 0;
        cparams.n_batch    = std::min<uint32_t>(cparams.n_batch, cparams.n_ctx);
        cparams.n_ubatch   = std::min<uint32_t>(cparams.n_ubatch, cparams.n_batch);
        ctx_chunk = llama_init_from_model(model_tgt, cparams);
        if (!ctx_chunk) {
            return off("failed to create the isolated-encode context");
        }

        // everything that changes a blob's bytes (server-chunk-store.h): GGUF identity, kernel build, cache types, FA, rope
        {
            std::error_code ec;
            const auto fsize = std::filesystem::file_size(params_base.model.path, ec);
            long long mtime = 0;
            {
                std::error_code ec2;
                const auto t = std::filesystem::last_write_time(params_base.model.path, ec2);
                if (!ec2) {
                    mtime = (long long) std::chrono::duration_cast<std::chrono::seconds>(t.time_since_epoch()).count();
                }
            }
            chunk_fp = string_format("%s|size=%llu|mtime=%lld|%s|k=%s|v=%s|fa=%d|rope=%g,%g|yarn=%g,%g,%d|CKV1",
                    params_base.model.path.c_str(), ec ? 0ULL : (unsigned long long) fsize, mtime, llama_build_info(),
                    ggml_type_name(cparams.type_k), ggml_type_name(cparams.type_v), (int) cparams.flash_attn_type,
                    cparams.rope_freq_base, cparams.rope_freq_scale, cparams.yarn_ext_factor, cparams.yarn_attn_factor,
                    (int) cparams.rope_scaling_type);
        }

        chunk_store = std::make_unique<server_chunk::store>((size_t) params_base.chunk_store_mib * 1024 * 1024);
        SRV_INF("chunk-KV store enabled: budget %d MiB, max chunk %d tokens, rope self-check worst NMSE %.3e\n",
                params_base.chunk_store_mib, params_base.chunk_max_tokens, worst);
        SRV_INF("chunk-KV store fingerprint: %s\n", chunk_fp.c_str());
    }

    // isolated encode of one chunk at positions 0..n-1 in the encoder context, exported as a blob
    bool chunk_encode(const server_chunk::tokens & ct, std::vector<uint8_t> & blob) {
        if (!ctx_chunk || ct.empty() || (int32_t) ct.size() > params_base.chunk_max_tokens) {
            return false;
        }
        auto * mem = llama_get_memory(ctx_chunk);
        llama_memory_seq_rm(mem, 0, -1, -1);
        bool ok = server_chunk::decode_range(ctx_chunk, ct.data(), 0, (int32_t) ct.size(), 0, (int32_t) llama_n_batch(ctx_chunk), false) == 0;
        if (ok) {
            const size_t need = llama_chunk_kv_export(ctx_chunk, nullptr, 0, 0, 0, (llama_pos) ct.size());
            blob.resize(need);
            ok = need > 0 && llama_chunk_kv_export(ctx_chunk, blob.data(), blob.size(), 0, 0, (llama_pos) ct.size()) == need;
        }
        llama_memory_seq_rm(mem, 0, -1, -1);
        return ok;
    }

    // chunk-KV reuse (P1, KPF-62.5), opt-in per request. Called once per task when prompt processing starts, after the
    // exact common prefix is settled and the slot holds exactly [0, n_past). Assembles [n_past, end of the last chunk)
    // synchronously with server_chunk::assemble (KPF-62.4): gaps by exact prefill, chunks from the store (a miss is an
    // isolated encode in ctx_chunk, then stored) injected at their offset, the selected tokens recomputed by
    // explicit-position batches. The suffix is left to the ordinary prompt loop. Any refusal or failure leaves the slot at
    // [0, n_past) and the request is served as without the field. A state with stale (unrecomputed) chunk cells is marked
    // approximate so that it never seeds exact-prefix reuse. Mode "all" bypasses the store and decodes the
    // n_batch-aligned region by explicit-position batches: identical to the plain prefill (gate G0a).
    void kv_chunks_apply(server_slot & slot) {
        const task_params & tp = slot.task->params;
        const int64_t t_start = ggml_time_us();

        json rep = json{ {"requested", true}, {"applied", false}, {"mode", server_chunk::select_mode_name(tp.kv_chunks_mode)} };
        auto skip = [&](const std::string & why) {
            rep["reason"] = why;
            slot.chunk_report = rep;
            SLT_INF(slot, "kv_chunks: not applied (%s)\n", why.c_str());
        };

        if (!chunk_store)                                  { return skip(chunk_off_reason.empty() ? "chunk store off" : chunk_off_reason); }
        if (slot.task->type != SERVER_TASK_TYPE_COMPLETION) { return skip("not a completion task"); }
        if (slot.task->tokens.has_media())                 { return skip("multimodal prompt"); }
        if (slot.can_speculate() || slot.ctx_dft)          { return skip("speculative decoding active"); }
        if (!lora_get_enabled_ids(slot.lora).empty() || slot.alora_invocation_start > 0) {
            return skip("LoRA adapter active (adapters are not in the store key)");
        }
        if (slot.need_embd())                              { return skip("embeddings requested"); }
        if (!tp.kv_reorder_segments.empty())               { return skip("kv_reorder and kv_chunks in one request are not supported"); }

        const llama_tokens & prompt = slot.task->tokens.get_tokens();
        const int32_t n_prompt = (int32_t) prompt.size();
        const int32_t n_past   = slot.prompt.n_tokens();
        if ((int32_t) slot.prompt.tokens.pos_next() != n_past) {
            return skip("slot positions are not token indices");
        }

        // chunks sorted by offset with their pin flags; those inside the exact cached prefix (or straddling it) and
        // those longer than the encoder accepts are dropped (prefilled exactly)
        std::vector<size_t> order(tp.kv_chunks.size());
        std::iota(order.begin(), order.end(), (size_t) 0);
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return tp.kv_chunks[a].offset < tp.kv_chunks[b].offset; });
        std::vector<server_chunk::span> spans;
        std::vector<bool> pins;
        int32_t n_dropped_cached = 0, n_dropped_long = 0;
        for (size_t i : order) {
            const auto & sp = tp.kv_chunks[i];
            if (sp.offset < n_past) {
                n_dropped_cached++;
                continue;
            }
            if (sp.n_tokens > params_base.chunk_max_tokens) {
                n_dropped_long++;
                continue;
            }
            spans.push_back(sp);
            pins.push_back(i < tp.kv_chunks_pin.size() && tp.kv_chunks_pin[i]);
        }
        rep["n_chunks"]         = (int) tp.kv_chunks.size();
        rep["n_dropped_cached"] = n_dropped_cached;
        rep["n_dropped_long"]   = n_dropped_long;
        if (spans.empty()) {
            return skip("no chunk after the exact cached prefix");
        }
        {
            std::string why;
            // at least one suffix token after the last chunk: the ordinary loop must evaluate one token [TAG_PROMPT_LOGITS]
            if (!server_chunk::validate_spans(spans, n_past, n_prompt - 1, why)) {
                return skip(why);
            }
        }
        const int32_t E = spans.back().offset + spans.back().n_tokens;

        auto * mem = llama_get_memory(ctx_tgt);
        if (!llama_memory_seq_rm(mem, slot.id, n_past, -1)) {
            return skip("the memory refused the partial removal at n_past");
        }

        int32_t n_hit = 0, n_miss = 0, n_encode_failed = 0;
        size_t  hit_bytes = 0;
        double  t_encode_ms = 0.0;
        int32_t approx_from = -1;
        std::vector<std::vector<uint8_t>> local(spans.size());

        auto get_blob = [&](int32_t i) -> server_chunk::blob_ref {
            const auto & sp = spans[i];
            const server_chunk::tokens ct(prompt.begin() + sp.offset, prompt.begin() + sp.offset + sp.n_tokens);
            if (server_chunk::entry * e = chunk_store->get(chunk_fp, ct)) {
                n_hit++;
                hit_bytes += e->blob.size();
                if (pins[i]) {
                    chunk_store->pin(e->k, true);
                }
                if (approx_from < 0) {
                    approx_from = sp.offset;
                }
                return { e->blob.data(), e->blob.size() };
            }
            n_miss++;
            const int64_t t_enc = ggml_time_us();
            std::vector<uint8_t> blob;
            if (!chunk_encode(ct, blob)) {
                n_encode_failed++;
                return {};
            }
            t_encode_ms += (ggml_time_us() - t_enc) / 1e3;
            local[i] = blob;
            chunk_store->put(chunk_fp, ct, std::move(blob), pins[i]);
            if (approx_from < 0) {
                approx_from = sp.offset;
            }
            return { local[i].data(), local[i].size() };
        };

        server_chunk::assemble_stats st;
        int32_t p_done = n_past;
        const int32_t ret = server_chunk::assemble(ctx_tgt, prompt.data(), spans, n_past, E, slot.id, llama_n_batch(ctx_tgt),
                tp.kv_chunks_mode, tp.kv_chunks_window, get_blob, st, &p_done);
        if (ret != 0) {
            llama_memory_seq_rm(mem, slot.id, n_past, -1);
            return skip(string_format("assembly failed (decode/inject %d); prefilled exactly instead", ret));
        }

        for (int32_t p = n_past; p < p_done; ++p) {
            slot.prompt.tokens.push_back(prompt[p]);
        }
        slot.n_prompt_tokens_processed += st.n_gap + st.n_recomputed;

        // stale cells remain unless every injected token was recomputed
        const bool approx = st.n_injected > 0 && st.n_recomputed < st.n_injected && tp.kv_chunks_mode != server_chunk::SELECT_ALL;
        if (approx) {
            slot.prompt.approx      = true;
            slot.prompt.approx_from = approx_from >= 0 ? approx_from : n_past;
        }

        int32_t n_chunk_tokens = 0;
        for (const auto & sp : spans) {
            n_chunk_tokens += sp.n_tokens;
        }
        rep["applied"]               = true;
        rep["window"]                = tp.kv_chunks_mode == server_chunk::SELECT_HEAD ? tp.kv_chunks_window : 0;
        rep["n_chunk_used"]          = (int) spans.size();
        rep["n_chunk_tokens"]        = n_chunk_tokens;
        rep["n_chunk_hit"]           = n_hit;
        rep["n_chunk_miss"]          = n_miss;
        rep["n_encode_failed"]       = n_encode_failed;
        rep["n_chunk_injected"]      = st.n_injected;
        rep["n_chunk_recomputed"]    = st.n_recomputed;
        rep["n_gap"]                 = st.n_gap;
        rep["chunk_store_hit_bytes"] = (uint64_t) hit_bytes;
        rep["assembled_until"]       = p_done;
        rep["approx"]                = approx;
        rep["encode_ms"]             = t_encode_ms;
        rep["assemble_ms"]           = (ggml_time_us() - t_start) / 1000.0;
        rep["store_used_mib"]        = chunk_store->used_bytes() / (1024.0 * 1024.0);
        rep["store_entries"]         = (uint64_t) chunk_store->size();
        slot.chunk_report = rep;

        SLT_INF(slot, "kv_chunks: applied, mode %s, %d chunks (%d hit, %d miss), injected %d, recomputed %d, gap %d, assembled [%d, %d)%s, %.2f ms\n",
                server_chunk::select_mode_name(tp.kv_chunks_mode), (int) spans.size(), n_hit, n_miss, st.n_injected, st.n_recomputed,
                st.n_gap, n_past, p_done, approx ? ", APPROXIMATE" : "", rep["assemble_ms"].get<double>());
    }

    server_slot * get_available_slot(const server_task & task) {
#ifdef LLAMA_LB7_PROBES
        const int64_t lb7p_t0 = ggml_time_us();
        const char *  lb7p_how = "none";
        int64_t lb7p_t_sel = 0, lb7p_save_us = 0, lb7p_load_us = 0, lb7p_update_us = 0;
#endif
        server_slot * ret = nullptr;

        bool update_cache = false;

        // if a specific slot is requested, use it (still goes through cache update logic below)
        if (task.id_slot != -1) {
            ret = get_slot_by_id(task.id_slot);
            if (ret) {
                SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
#ifdef LLAMA_LB7_PROBES
                lb7p_how = "id";
#endif
            }
        }

        // find the slot that has at least n% prompt similarity
        if (slot_prompt_similarity != 0.0f) {
            float sim_best = 0;

            for (server_slot & slot : slots) {
                if (task.id_slot != -1 && slot.id != task.id_slot) {
                    continue;
                }

                // skip the slot if it is not available
                if (slot.is_processing()) {
                    continue;
                }

                const auto & tokens = slot.prompt.tokens;

                // skip the slot if it does not contains cached tokens
                if (tokens.empty()) {
                    continue;
                }

                // fraction of the Longest Common Prefix length with respect to the input prompt length
                const float sim_cur = float(tokens.get_common_prefix(task.tokens)) / task.tokens.size();

                // select the current slot if the criteria match
                if (sim_cur > sim_best && sim_cur > slot_prompt_similarity) {
                    sim_best = sim_cur;

                    ret = &slot;
                }
            }

            if (ret != nullptr) {
                const float f_keep = (sim_best*task.tokens.size()) / ret->prompt.tokens.size();

                if (task.id_slot == -1) {
                    SLT_INF(*ret, "selected slot by LCP similarity, sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                            sim_best, slot_prompt_similarity, f_keep);
#ifdef LLAMA_LB7_PROBES
                    lb7p_how = "lcp";
#endif
                }

                // if we are about to lose a large portion of the existing context - save it in the prompt cache
                // KV-PROMPTCACHE-SAVE-AND-KEEP-RESTORE-1 (#35898): also save when the new request diverges inside
                // the last user message of the slot (a different conversation) and >= 256 tokens would be lost.
                // A normal next turn / reasoning-stripped continuation keeps lcp >= last_user_end: no trigger.
                const int32_t lcp_tok  = (int32_t) (sim_best*task.tokens.size() + 0.5f);
                const bool    is_other = ret->prompt.last_user_end > 0 && lcp_tok < ret->prompt.last_user_end;
                const int32_t lost     = (int32_t) ret->prompt.tokens.size() - lcp_tok;
                if (f_keep < 0.5f || (is_other && lost >= 256)) {
                    update_cache = true;
                }
            }
        }

        // find the slot that has been least recently used
        if (ret == nullptr) {
            int64_t t_last = -1;

            for (server_slot & slot : slots) {
                // skip the slot if it is not available
                if (slot.is_processing()) {
                    continue;
                }

                // select the current slot if the criteria match
                if (!ret || slot.t_last_used <= t_last) {
                    t_last = slot.t_last_used;
                    ret = &slot;
                }
            }

            if (ret != nullptr) {
                SLT_INF(*ret, "selected slot by LRU, t_last = %" PRId64 "\n", t_last);
#ifdef LLAMA_LB7_PROBES
                lb7p_how = "lru";
#endif

                update_cache = true;
            }
        }

#ifdef LLAMA_LB7_PROBES
        lb7p_t_sel = ggml_time_us();
#endif
        if (ret) {
            update_cache = update_cache && prompt_cache;

            // cache prompts only for completion tasks
            update_cache = update_cache && task.type == SERVER_TASK_TYPE_COMPLETION;

            // LLAMA-DSV4-CACHE-CLEAR-COMPRESSED-1: a cache_prompt=false request must not save into (nor consume
            // from) the RAM prompt cache -- its slot state is never reused, so touching the cache only poisons it
            update_cache = update_cache && task.params.cache_prompt;

            if (update_cache) {
                SRV_TRC("%s", "updating prompt cache\n");

                const int64_t t_start = ggml_time_us();

                // #34873: the entry selected to restore must survive the outgoing-slot save
                const server_prompt_cache_state * protect_restore = prompt_cache->find_restore(ret->prompt, task.tokens);
                ret->prompt_save(*prompt_cache, protect_restore);
#ifdef LLAMA_LB7_PROBES
                const int64_t lb7p_t_saved = ggml_time_us();
                lb7p_save_us = lb7p_t_saved - t_start;
#endif

                // [KPF-11] a fork at least as long as the best --cache-ram hit wins: it is zero copy, and the RAM
                // entry (which load() would consume) stays in RAM. The fork itself is taken at launch.
                bool skip_load = false;
                if (slot_fork_mode != SLOT_FORK_NONE) {
                    const auto lora = task_lora(task);
                    if (slot_fork_eligible(task, lora)) {
                        const auto cand = find_fork_source(*ret, task, lora);
                        if (cand.src != nullptr && cand.p >= params_base.slot_fork_min_tokens &&
                                cand.p >= prompt_cache->best_lcp(ret->prompt, task.tokens)) {
                            SLT_DBG(*ret, "skipping --cache-ram load: fork of %d tokens from slot %d is at least as long\n",
                                    cand.p, cand.src->id);
                            skip_load = true;
                        }
                    }
                }

                while (!skip_load && !ret->prompt_load(*prompt_cache, task.tokens)) {
                    ret->prompt_clear();

                    // Each retry releases one other idle sequence in the unified pool.
                    // The save can change the RAM cache, so reselect the entry on retry.
                    if (!try_clear_idle_slots(ret)) {
                        break;
                    }
                    SRV_TRC("%s", "retrying prompt cache restore after idle pressure purge\n");
                }
#ifdef LLAMA_LB7_PROBES
                const int64_t lb7p_t_loaded = ggml_time_us();
                lb7p_load_us = lb7p_t_loaded - lb7p_t_saved;
#endif

                // load() consumed the restore entry (its address is stale now): no protection needed here
                prompt_cache->update();
#ifdef LLAMA_LB7_PROBES
                lb7p_update_us = ggml_time_us() - lb7p_t_loaded;
#endif

                SRV_TRC("prompt cache update took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
            }
        }

#ifdef LLAMA_LB7_PROBES
        // UFH14-LB7.1 probe: one line per slot selection. select_us = LCP/LRU scan; save/load/update_us = the
        // prompt-cache update (victim save, server_prompt_cache::load incl. a failed-load clear, cache trim).
        SRV_INF("lb7p: gas id_task=%d slot=%d how=%s update_cache=%d t0_us=%lld select_us=%lld save_us=%lld load_us=%lld update_us=%lld total_us=%lld\n",
                task.id, ret ? ret->id : -1, lb7p_how, (int) update_cache, (long long) lb7p_t0,
                (long long) (lb7p_t_sel - lb7p_t0), (long long) lb7p_save_us, (long long) lb7p_load_us,
                (long long) lb7p_update_us, (long long) (ggml_time_us() - lb7p_t0));
#endif
        return ret;
    }

    // return true if at least one slot has been cleared
    // TODO: improve logic
    //       - smarter decision which slot to clear (LRU or longest prompt?)
    bool try_clear_idle_slots(const server_slot * restoring = nullptr) {
        bool res = false;

        if (!params_base.kv_unified) {
            return res;
        }

        for (auto & slot : slots) {
            if (&slot == restoring || slot.is_processing()) {
                continue;
            }

            if (slot.prompt.n_tokens() > 0) {
                if (prompt_cache) {
                    const int64_t t_start = ggml_time_us();
                    const bool saved = slot.prompt_save(*prompt_cache);
                    if (saved) {
                        prompt_cache->update();
                    }
                    SRV_TRC("idle pressure save: slot = %d, tokens = %zu, saved = %d, elapsed = %.2f ms\n",
                            slot.id, slot.prompt.tokens.size(), saved, (ggml_time_us() - t_start) / 1000.0);
                }
                SRV_WRN("purging slot %d with %zu tokens\n", slot.id, slot.prompt.tokens.size());

                slot.prompt_clear();

                res = true;

                // clear slots one by one
                break;
            }
        }

        return res;
    }

    std::vector<common_adapter_lora_info> construct_lora_list(const std::map<int, float> & config) const {
        std::vector<common_adapter_lora_info> output = params_base.lora_adapters; // copy
        for (size_t i = 0; i < output.size(); ++i) {
            auto it = config.find(i);
            if (it != config.end()) {
                output[i].scale = it->second;
            } else {
                output[i].scale = 0.0f;
            }
        }
        return output;
    }

    void resolve_stopharm(server_slot & slot, const task_params & params) const {
        slot.stopharm_mode = COMMON_STOPHARM_OFF;
        slot.stopharm_tau = -1;
        auto mode = stopharm_mode;
        if (!stopharm_loaded || (!params.stopharm_mode.empty() && !common_stopharm_mode_parse(params.stopharm_mode, mode)) ||
                mode == COMMON_STOPHARM_OFF) {
            return;
        }

        double tau = stopharm_tau;
        if (std::isfinite(params.stopharm_tau) && params.stopharm_tau >= 0) {
            tau = params.stopharm_tau;
        } else if (!params.stopharm_alpha.empty()) {
            char * end = nullptr;
            std::strtod(params.stopharm_alpha.c_str(), &end);
            if (end != params.stopharm_alpha.c_str() + params.stopharm_alpha.size() ||
                    !stopharm_manifest.tau_for_alpha(params.stopharm_alpha, tau)) {
                return;
            }
        }
        if (std::isfinite(tau) && tau >= 0) {
            slot.stopharm_mode = mode;
            slot.stopharm_tau = tau;
        }
    }

    bool launch_slot_with_task(server_slot & slot, server_task && task) {
        // process per-request lora adapters
        if (!task.params.lora.empty()) {
            auto task_loras = construct_lora_list(task.params.lora);
            if (!are_lora_equal(task_loras, slot.lora)) {
                // if lora has changed, check to see if the cache should be cleared
                if (lora_should_clear_cache(slot.lora, task_loras)) {
                    slot.swa_cold_prefix.clear();
                    SLT_TRC(slot, "clearing cache for lora change. %zu loras -> %zu loras\n", slot.lora.size(), task.params.lora.size());
                    slot.prompt.clear();
                    slot.content_changed();
                } else {
                    SLT_TRC(slot, "keeping cache for alora. %zu target loras\n", task_loras.size());
                }
                slot.lora = task_loras;
            }
        } else {
            slot.lora = params_base.lora_adapters;
        }

        // if using alora, make sure it's only a single one requested and active
        size_t alora_invocation_start = task.tokens.size();
        if (lora_all_alora(slot.lora)) {
            const auto & enabled_ids = lora_get_enabled_ids(slot.lora);
            // TODO: This will error out if a user requests two aloras, but only
            // provides the activation string for one. We could, instead search
            // for all requested alora activation strings and then either keep
            // only the last one, or reject if multiple are found.
            if (enabled_ids.size() != 1) {
                send_error(task, "Cannot run multiple aLoRAs in a single request", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            const auto & lora = slot.lora[enabled_ids[0]].ptr;

            // get the pointer and count for the invocation tokens
            const uint64_t      n_invocation_tokens = llama_adapter_get_alora_n_invocation_tokens(lora);
            const llama_token * invocation_tokens   = llama_adapter_get_alora_invocation_tokens  (lora);

            // scan backwards through the prompt tokens to find the last
            // occurrence of the invocation sequence
            int match_idx = static_cast<int>(n_invocation_tokens) - 1;
            for (int i = task.tokens.size() - 1; i >= 0; --i) {
                // the token in this position matches the next token to find in
                // the invocation sequence
                if (task.tokens[i] == invocation_tokens[match_idx]) {
                    // if it's a full match, we've found the start
                    if (match_idx == 0) {
                        alora_invocation_start = i;
                        break;
                    }
                    // otherwise, check the next token in the sequence
                    --match_idx;
                } else {
                    // no match in this position, so start looking over again
                    match_idx = static_cast<int>(n_invocation_tokens) - 1;
                }
            }

            // if the activation string is not found, disable the alora
            if (alora_invocation_start == task.tokens.size()) {
                SLT_DBG(slot, "alora %zu requested, but not found. deactivating\n", enabled_ids[0]);
                slot.lora[enabled_ids[0]].scale = 0.0f;
            } else {
                SLT_DBG(slot, "alora %zu activated starting at %zu\n", enabled_ids[0], alora_invocation_start);
                slot.alora_invocation_start = alora_invocation_start;
            }
        }

        if (!task.tokens.validate(ctx_tgt)) {
            send_error(task, "Prompt contains invalid tokens", ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        SLT_DBG(slot, "launching slot : %s\n", safe_json_to_str(slot.to_json()).c_str());

        // initialize samplers
        if (task.need_sampling()) {
            resolve_stopharm(slot, task.params);
            if (slot.stopharm_mode != COMMON_STOPHARM_OFF) {
                task.params.sampling.backend_sampling = false;
            }
            try {
                slot.smpl.reset(common_sampler_init(model_tgt, task.params.sampling));
            } catch (std::exception & e) {
                std::string err_msg = std::string("Failed to initialize samplers: ") + e.what();
                send_error(task, err_msg, ERROR_TYPE_INVALID_REQUEST);
                return false;
            }

            const bool need_pre_sample_logits = task.params.sampling.n_probs > 0 && !task.params.post_sampling_probs;

            if (slot.stopharm_mode != COMMON_STOPHARM_OFF) {
                llama_set_stopharm_tap_layer(ctx_tgt, stopharm_manifest.layer_index - 1);
                slot.stopharm = std::make_unique<server_stopharm_state>();
                slot.stopharm->inside_think = common_stopharm_text_inside_think(task.tokens.detokenize(ctx_tgt, true));
                slot.stopharm->suffix_len = stopharm_suffix.size();
            }
            bool backend_sampling = !slot.stopharm;

            backend_sampling &= task.params.sampling.backend_sampling;

            // TODO: speculative decoding requires multiple samples per batch - not supported yet
            backend_sampling &= !(slot.can_speculate());

            // TODO: getting pre sampling logits is not yet supported with backend sampling
            backend_sampling &= !need_pre_sample_logits;

            // TODO: tmp until backend sampling is fully implemented
            if (backend_sampling) {
                llama_set_sampler(ctx_tgt, slot.id, common_sampler_get(slot.smpl.get()));
            } else {
                llama_set_sampler(ctx_tgt, slot.id, nullptr);
            }

            SLT_TRC(slot, "sampler chain: %s\n", common_sampler_print(slot.smpl.get()).c_str());
            SLT_TRC(slot, "sampler params: \n%s\n", task.params.sampling.print().c_str());
        } else {
            slot.smpl.reset();
        }

        // [KPF-14] the fork is taken at launch: before the [TAG_IDLE_SLOT_CLEAR] loop in process_single_task can
        // clear an idle source. Clearing the source afterwards drops only its own seq bit.
        slot.fork_reset();
        if (slot_fork_mode != SLOT_FORK_NONE) {
            try_slot_fork(slot, task);
        }

        slot.task = std::make_unique<const server_task>(std::move(task));
        if (slot.stopharm) {
            slot.temp_round = common_sampler_get_temp(slot.smpl.get());
            slot.stopharm->serial = use_serial_speculative_verify(slot);
        }

        slot.state = slot.task->is_child()
            ? SLOT_STATE_WAIT_OTHER // wait for the parent to process prompt
            : SLOT_STATE_STARTED;

        // reset server kill-switch counter
        n_empty_consecutive = 0;

        SLT_INF(slot, "processing task, is_child = %d\n", slot.task->is_child());
        return true;
    }

    bool process_token(completion_token_output & result, server_slot & slot) {
        // remember which tokens were sampled - used for repetition penalties during sampling
        const std::string token_str = result.text_to_send;
        slot.sampled = result.tok;

        slot.generated_text += token_str;
        if (slot.task->params.return_tokens) {
            slot.generated_tokens.push_back(result.tok);
        }
        slot.has_next_token = true;

        // check if there is incomplete UTF-8 character at the end
        bool incomplete = validate_utf8(slot.generated_text) < slot.generated_text.size();

        // search stop word and delete it
        if (!incomplete) {
            size_t pos = std::min(slot.n_sent_text, slot.generated_text.size());

            // OPT-245: with LLAMA_SERVER_FAST_STREAM_SCAN=1 scan a zero-copy view of the unsent tail. find_stopping_strings
            // only inspects the last (word + last_token) bytes (full stop) / last word bytes (partial stop), so the
            // result is identical to scanning the copied substring, but without the O(unsent) heap copy per token.
            std::string str_test_copy;
            std::string_view str_test;
            if (server_fast_stream_scan_enabled()) {
                str_test = std::string_view(slot.generated_text).substr(pos);
            } else {
                str_test_copy = slot.generated_text.substr(pos);
                str_test      = str_test_copy;
            }
            bool send_text = true;

            size_t stop_pos = slot.find_stopping_strings(str_test, token_str.size(), true);
            if (stop_pos != std::string::npos) {
                slot.generated_text.erase(
                    slot.generated_text.begin() + pos + stop_pos,
                    slot.generated_text.end());
                pos = std::min(slot.n_sent_text, slot.generated_text.size());
            } else if (slot.has_next_token && !llama_vocab_is_eog(vocab, result.tok) ) {
                stop_pos = slot.find_stopping_strings(str_test, token_str.size(), false);
                send_text = stop_pos == std::string::npos;
            }

            // check if there is any token to predict
            if (send_text) {
                // no send the stop word in the response
                result.text_to_send = slot.generated_text.substr(pos, std::string::npos);
                slot.n_sent_text += result.text_to_send.size();
                // add the token to slot queue and cache
            } else {
                result.text_to_send = "";
            }

            slot.add_token(result);
            if (slot.task->params.stream) {
                send_partial_response(slot, result, false);
            }
        }

        if (incomplete) {
            slot.has_next_token = true;

            // SPEC-PIT.1-fix: a token that leaves a partial UTF-8 sequence still was generated and
            // still carries its own target distribution - record it (with no text; the bytes are
            // sent with the token that completes the character) so that completion_probabilities
            // holds exactly one record per generated token. Before this, every byte-fallback token
            // but the last of a multi-byte character silently lost its prob/pit record.
            result.text_to_send = "";
            slot.add_token(result);
            if (slot.stopharm && slot.stopharm->has_new_prob && slot.task->params.stream) {
                send_partial_response(slot, result, false);
            }
        }

        // if context shifting is disabled, make sure that we don't run out of context
        if (!params_base.ctx_shift && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
            slot.truncated      = true;
            slot.stop           = STOP_TYPE_LIMIT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped due to running out of context capacity, prompt.n_tokens() = %d, task.n_tokens = %d, n_decoded = %d, n_ctx = %d\n",
                    slot.prompt.n_tokens(), slot.task->n_tokens(), slot.n_decoded, slot.n_ctx);
        }

        // check the limits
        if (slot.n_decoded > 0 && slot.has_next_token && !slot.has_budget(params_base)) {
            slot.stop           = STOP_TYPE_LIMIT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped by limit, n_decoded = %d, n_predict = %d\n", slot.n_decoded, slot.task->params.n_predict);
        }

        if (slot.has_new_line) {
            // require that each new line has a whitespace prefix (i.e. indentation) of at least slot.params.n_indent
            if (slot.task->params.n_indent > 0) {
                // check the current indentation
                // TODO: improve by not doing it more than once for each new line
                if (slot.last_nl_pos > 0) {
                    size_t pos = slot.last_nl_pos;

                    int n_indent = 0;
                    while (pos < slot.generated_text.size() && (slot.generated_text[pos] == ' ' || slot.generated_text[pos] == '\t')) {
                        n_indent++;
                        pos++;
                    }

                    if (pos < slot.generated_text.size() && n_indent < slot.task->params.n_indent) {
                        slot.stop           = STOP_TYPE_LIMIT;
                        slot.has_next_token = false;

                        // cut the last line
                        slot.generated_text.erase(pos, std::string::npos);

                        SLT_DBG(slot, "stopped by indentation limit, n_decoded = %d, n_indent = %d\n", slot.n_decoded, n_indent);
                    }
                }

                // find the next new line
                {
                    const size_t pos = slot.generated_text.find('\n', slot.last_nl_pos);

                    if (pos != std::string::npos) {
                        slot.last_nl_pos = pos + 1;
                    }
                }
            }
        }

        // check if there is a new line in the generated text
        if (result.text_to_send.find('\n') != std::string::npos) {
            slot.has_new_line = true;

            // if we have seen a new line, we stop after a certain time limit, but only upon another new line
            if (slot.task->params.t_max_predict_ms > 0 && (ggml_time_us() - slot.t_start_generation > 1000.0f*slot.task->params.t_max_predict_ms)) {
                slot.stop           = STOP_TYPE_LIMIT;
                slot.has_next_token = false;

                SLT_DBG(slot, "stopped by time limit, n_decoded = %d, t_max_predict_ms = %d ms\n", slot.n_decoded, (int) slot.task->params.t_max_predict_ms);
            }
        }

        if (llama_vocab_is_eog(vocab, result.tok)) {
            slot.stop           = STOP_TYPE_EOS;
            slot.has_next_token = false;

            SLT_DBG(slot, "%s", "stopped by EOS\n");
        }

        SLT_DBG(slot, "n_decoded = %d, n_remaining = %d, next token: %5d '%s'\n", slot.n_decoded, slot.n_remaining, result.tok, token_str.c_str());

        return slot.has_next_token; // continue
    }

    void populate_token_probs(const server_slot & slot, completion_token_output & result, bool post_sampling, bool special, int idx) const {
        const size_t n_probs_request = slot.task->params.sampling.n_probs;

        if (post_sampling) {
            // Greedy requests report the separate grammar-masked T=1 distribution.
            const auto * cur_p = common_sampler_get_candidates(slot.smpl.get(), true);
            const size_t max_probs = cur_p->size;
            const size_t n_probs = std::min(max_probs, n_probs_request);

            if (slot.task->params.pit_probs) {
                server_pit_masses(cur_p->data, cur_p->size, result.tok, result.pit_less, result.pit_tie);
            }

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                if (cur_p->data[i].id == result.tok) {
                    result.prob = cur_p->data[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                // Some samplers do return 0.0 probabilities, others don't.
                // Filter 0.0 probailities, to ensure the behavior is consistent.
                if (cur_p->data[i].p == 0.0) {
                    break;
                }

                result.probs.push_back({
                    cur_p->data[i].id,
                    common_token_to_piece(ctx_tgt, cur_p->data[i].id, special),
                    cur_p->data[i].p
                });
            }
        } else {
            std::vector<llama_token_data> cur = get_token_probabilities(ctx_tgt, idx, n_probs_request);
            const size_t max_probs = cur.size();
            const size_t n_probs = std::min(max_probs, n_probs_request);

            static const bool trace_logits = [] {
                const char * value = std::getenv("LLAMA_KPF_REPLAY_LOGITS");
                return value && std::strcmp(value, "1") == 0;
            }();
            if (trace_logits) {
                for (size_t i = 0; i < n_probs; ++i) {
                    SLT_TRC(slot, "KPF-REPLAY-LOGIT sampled=%d rank=%zu id=%d logit=%a\n",
                            result.tok, i, cur[i].id, (double) cur[i].logit);
                }
            }

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                // set probability for sampled token
                if (cur[i].id == result.tok) {
                    result.prob = cur[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                result.probs.push_back({
                    cur[i].id,
                    common_token_to_piece(ctx_tgt, cur[i].id, special),
                    cur[i].p
                });
            }
        }
    }

    void send_error(const server_task & task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(task.id, error, type);
    }

    void send_error(const server_slot & slot, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(slot.task->id, error, type, slot.task->n_tokens(), slot.n_ctx);
    }

    void send_error(const int id_task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER, const int32_t n_prompt_tokens = 0, const int32_t n_ctx = 0) {
        SRV_ERR("task id = %d, error: %s\n", id_task, error.c_str());

        if (type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
            GGML_ASSERT(n_ctx > 0 && n_prompt_tokens > 0);
        }

        auto res = std::make_unique<server_task_result_error>();
        res->id              = id_task;
        res->err_type        = type;
        res->err_msg         = error;
        res->n_prompt_tokens = n_prompt_tokens;
        res->n_ctx           = n_ctx;

        queue_results.send(std::move(res));
    }

    // Gate slot save/restore/erase on slot content (does it hold media),
    // not model capability: a multimodal model may hold a pure-text slot.
    bool check_slot_no_media(const server_slot & slot, const int id_task) {
        if (slot.prompt.tokens.has_media()) {
            send_error(id_task,
                "This operation is not supported while the slot holds image/audio tokens (a pure-text prefix is supported)",
                ERROR_TYPE_NOT_SUPPORTED);
            return false;
        }
        return true;
    }

    // OPT-176: LLAMA_SERVER_BATCH_STREAM_TOKENS=1 coalesces the partial responses of one speculative accept round
    // into a single chunk (concatenated content, all tokens, last n_decoded). Default OFF.
    static bool batch_stream_tokens_enabled() {
        static std::atomic<int> cached{-1};
        int v = cached.load(std::memory_order_relaxed);
        if (v < 0) {
            const char * e = getenv("LLAMA_SERVER_BATCH_STREAM_TOKENS");
            v = (e == nullptr || strcmp(e, "0") != 0) ? 1 : 0;
            cached.store(v, std::memory_order_relaxed);
        }
        return v == 1;
    }

    bool stream_batching = false;
    std::unique_ptr<server_task_result_cmpl_partial> stream_pending;

    void flush_stream_pending() {
        if (stream_pending) {
            queue_results.send(std::move(stream_pending));
            stream_pending.reset();
        }
    }

    void send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress, bool is_begin = false) {
        // OPT-176: the first decoded token (n_decoded == 1) is never coalesced: OAI chat / Anthropic formatters
        // emit their first-chunk header (role / message_start) only when n_decoded == 1.
        const bool can_batch = stream_batching && !is_progress && !is_begin && slot.n_decoded > 1;
        if (!can_batch) {
            flush_stream_pending();
        }
        if (can_batch && stream_pending) {
            stream_pending->content += tkn.text_to_send;
            stream_pending->tokens.push_back(tkn.tok);
            stream_pending->n_decoded = slot.n_decoded;
            if (slot.stop != STOP_TYPE_NONE) {
                stream_pending->timings = slot.get_timings();
            }
            return;
        }
        auto res = std::make_unique<server_task_result_cmpl_partial>();

        res->id    = slot.task->id;
        res->index = slot.task->index;

        if (is_progress) {
            res->is_progress        = true;
            res->progress.total     = slot.task->n_tokens();
            res->progress.cache     = slot.n_prompt_tokens_cache;
            res->progress.processed = slot.prompt.tokens.size();
            res->progress.time_ms   = (ggml_time_us() - slot.t_start_process_prompt) / 1000;
        }
        if (is_begin) {
            res->is_begin = true;
        } else {
            res->content = tkn.text_to_send;
            res->tokens  = { tkn.tok };
            if (slot.stopharm && slot.stopharm->has_new_prob) {
                res->has_stop_harm = true;
                res->stop_harm_prob = slot.stopharm->last_prob;
                res->stop_harm_triggered = slot.stopharm->last_triggered;
                slot.stopharm->has_new_prob = false;
            }
        }

        res->n_decoded             = slot.n_decoded;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.n_prompt_tokens_cache;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            res->prob_output = tkn; // copy the token probs
        }

        // populate timings if this is final response or timings_per_token is enabled
        if (slot.stop != STOP_TYPE_NONE || slot.task->params.timings_per_token) {
            res->timings = slot.get_timings();
        }

        if (can_batch && slot.stop == STOP_TYPE_NONE) {
            stream_pending = std::move(res);
            return;
        }
        queue_results.send(std::move(res));
    }

    void send_final_response(server_slot & slot) {
        auto res = std::make_unique<server_task_result_cmpl_final>();

        res->id      = slot.task->id;
        res->id_slot = slot.id;

        res->index = slot.task->index;

        // keep copy of last generated text for debugging purposes
        if (slots_debug) {
            slot.debug_generated_text = slot.generated_text;
        }

        // in stream mode, content and tokens are already in last partial chunk
        if (slot.task->params.stream) {
            res->content     = "";
            res->tokens      = llama_tokens{};
        } else {
            res->content     = std::move(slot.generated_text);
            res->tokens      = std::move(slot.generated_tokens);
        }
        res->timings         = slot.get_timings();
        res->prompt          = slot.task->tokens.detokenize(ctx_tgt, true);
        res->response_fields = std::move(slot.task->params.response_fields);

        res->truncated             = slot.truncated;
        res->n_decoded             = slot.n_decoded;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.n_prompt_tokens_cache;
        res->n_tokens_cached       = slot.prompt.n_tokens();
        res->has_new_line          = slot.has_new_line;
        res->stopping_word         = slot.stopping_word;
        res->stop                  = slot.stop;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->stream            = slot.task->params.stream;
        res->include_usage     = slot.task->params.include_usage;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            if (!slot.task->params.stream && slot.stop == STOP_TYPE_WORD) {
                const llama_tokens stop_word_toks = common_tokenize(ctx_tgt, slot.stopping_word, false);

                size_t safe_offset = std::min(slot.generated_token_probs.size(), stop_word_toks.size());
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end() - safe_offset);
            } else {
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end());
            }
        }

        res->generation_params = slot.task->params; // copy the parameters

        queue_results.send(std::move(res));
    }

    void send_embedding(const server_slot & slot, const llama_batch & batch) {
        auto res = std::make_unique<server_task_result_embd>();
        res->id        = slot.task->id;
        res->index     = slot.task->index;
        res->n_tokens  = slot.task->n_tokens();
        res->res_type  = slot.task->params.res_type;

        const int n_embd_out = llama_model_n_embd_out(model_tgt);

        std::vector<float> embd_res(n_embd_out, 0.0f);

        for (int i = 0; i < batch.n_tokens; ++i) {
            if (!batch.logits[i] || batch.seq_id[i][0] != slot.id) {
                continue;
            }

            const float * embd = nullptr;
            if (llama_pooling_type(slot.ctx_tgt) == LLAMA_POOLING_TYPE_NONE) {
                embd = llama_get_embeddings_ith(slot.ctx_tgt, i);
            } else {
                embd = llama_get_embeddings_seq(slot.ctx_tgt, batch.seq_id[i][0]);
            }

            if (embd == nullptr) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.token[i], batch.seq_id[i][0]);

                res->embedding.push_back(std::vector<float>(n_embd_out, 0.0f));
                continue;
            }

            // normalize only when there is pooling
            if (llama_pooling_type(slot.ctx_tgt) != LLAMA_POOLING_TYPE_NONE) {
                common_embd_normalize(embd, embd_res.data(), n_embd_out, slot.task->params.embd_normalize);
                res->embedding.push_back(embd_res);
                break;
            }

            res->embedding.emplace_back(embd, embd + n_embd_out);
        }

        SLT_DBG(slot, "%s", "sending embeddings\n");

        queue_results.send(std::move(res));
    }

    void send_rerank(const server_slot & slot, const llama_batch & batch) {
        auto res = std::make_unique<server_task_result_rerank>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        for (int i = 0; i < batch.n_tokens; ++i) {
            if (!batch.logits[i] || batch.seq_id[i][0] != slot.id) {
                continue;
            }

            const float * embd = llama_get_embeddings_seq(ctx_tgt, batch.seq_id[i][0]);
            if (embd == NULL) {
                embd = llama_get_embeddings_ith(ctx_tgt, i);
            }

            if (embd == NULL) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.token[i], batch.seq_id[i][0]);

                res->score = -1e6;
                continue;
            }

            res->score = embd[0];
        }

        SLT_DBG(slot, "sending rerank result, res.score = %f\n", res->score);

        queue_results.send(std::move(res));
    }

    //
    // Functions to process the task
    //

    // tokenize the input if it's set by CLI, return false on error
    bool tokenize_cli_input(server_task & task) {
        try {
            auto & prompt = task.cli_prompt;
            if (mctx != nullptr) {
                task.tokens = process_mtmd_prompt(mctx, prompt, task.cli_files);
            } else {
                task.tokens = std::move(tokenize_input_prompts(vocab, mctx, prompt, true, true)[0]);
            }
            task.cli_prompt.clear();
            task.cli_files.clear();
        } catch (const std::exception & e) {
            send_error(task, std::string("Failed to format input: ") + e.what(), ERROR_TYPE_INVALID_REQUEST);
            return false;
        }
        return true;
    }

    std::vector<server_slot *> get_free_slots(size_t n_slots_needed, int exclude_id_slot) {
        std::vector<server_slot *> free_slots;
        for (auto & slot : slots) {
            if (!slot.is_processing() && slot.id != exclude_id_slot) {
                free_slots.push_back(&slot);
            }
            if (free_slots.size() >= n_slots_needed) {
                break;
            }
        }
        return free_slots;
    }

    // launch multiple slots for parent + child tasks
    bool launch_slots_with_parent_task(server_slot & parent_slot, std::vector<server_slot *> & child_slots, server_task && parent_task) {
        GGML_ASSERT(!parent_slot.is_processing());
        GGML_ASSERT(parent_task.is_parent());
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());

        int id_parent = parent_task.id;

        SRV_TRC("launching slots for parent task id_task = %d with %zu child tasks\n", id_parent, parent_task.child_tasks.size());

        // to be called in case of failure to release all launched slots
        auto release_slots = [this, id_parent]() {
            for (auto & slot : slots) {
                if (slot.is_processing() && (
                        slot.task->id == id_parent ||
                        slot.task->id_parent == id_parent
                )) {
                    slot.release();
                }
            }
        };

        // launch all child tasks first
        size_t idx = 0;
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());
        for (auto * slot : child_slots) {
            int id_child = parent_task.child_tasks[idx].id;
            if (!launch_slot_with_task(*slot, std::move(parent_task.child_tasks[idx]))) {
                SRV_ERR("failed to launch slot with child task, id_task = %d\n", id_child);
                release_slots();
                return false;
            }
            idx++;
        }

        // finally, launch the parent task
        if (!launch_slot_with_task(parent_slot, std::move(parent_task))) {
            SRV_ERR("failed to launch slot with task, id_task = %d\n", id_parent);
            release_slots();
            return false;
        }

        return true;
    }

    server_gen_ckpt_config gen_ckpt_config() const {
        server_gen_ckpt_config cfg;
        cfg.interval    = params_base.checkpoint_gen_interval;
        cfg.tail_margin = params_base.checkpoint_gen_tail_margin;
        cfg.boundaries  = params_base.checkpoint_gen_boundaries;
        return cfg;
    }

    std::shared_ptr<const common_prompt_checkpoint> make_checkpoint_obj(
            server_slot & slot,
            const int64_t n_tokens_cur,
            llama_pos     pos_min,
            llama_pos     pos_max) {
        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        auto & cur = *ckpt;

        cur.id_task = slot.task ? slot.task->id : -1;

        // [TAG_CHECKPOINTS_FIX_POS_MIN]
        // TODO: here we incorrectly deterimne that the saved checkpoint data covers the [pos_min, pos_max] range
        //       this is not true for SWA models: https://github.com/ggml-org/llama.cpp/pull/24411#issuecomment-4677983225
        cur.update_pos(slot.prompt.n_tokens() - n_tokens_cur, pos_min, pos_max);

        cur.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        cur.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        // stash the draft's speculative state with the checkpoint
        common_speculative_get_state(spec.get(), slot.id, cur.data_spec);

        return ckpt;
    }

    // [KPF-CKPT-THINNING-25592] policy view of slot.prompt.checkpoints (same order)
    std::vector<server_ckpt_meta> ckpt_metas(const server_slot & slot) const {
        std::vector<server_ckpt_meta> metas;
        metas.reserve(slot.prompt.checkpoints.size());
        for (const auto & c : slot.prompt.checkpoints) {
            server_ckpt_meta m;
            m.n_tokens = c.n_tokens;
            m.pos_min  = c.pos_min;
            m.pos_max  = c.pos_max;
            m.id_task  = c.id_task;
            m.pinned   = c.pinned;
            m.snapslot = c.snapslot;
            metas.push_back(m);
        }
        return metas;
    }

    // n_tokens_cur: the number of tokens added to the batch for the current slot
    // pinned: [KPF-15] requested through `checkpoint_at`; the erase steps below never evict a pinned checkpoint
    // snapslot: [KPF-64] the n-4 checkpoint copied from rollback snapshot slot 4 (kept by the min-step thinning)
    // retention policy (identity / #28302 supersede / #36375 thinning / capacity): server-ckpt-policy.h
    const common_prompt_checkpoint * create_checkpoint(
            server_slot & slot, const int64_t n_tokens_cur, llama_pos pos_min, llama_pos pos_max,
            bool pinned = false, bool snapslot = false, bool preserve_tail = false) {
        const int id_task = slot.task->id;
        const bool exact = server_ckpt_state_exact((int) ctx_tgt_seq_rm_type);

        // [#25592] a hybrid/recurrent state is valid only at its exact final position (snapslot: N-5)
        server_ckpt_normalize_pos(exact, pos_min, pos_max);

        std::vector<server_ckpt_meta> metas = ckpt_metas(slot);

        server_ckpt_new nw;
        nw.n_tokens = slot.prompt.n_tokens() - n_tokens_cur;
        nw.pos_max  = pos_max;
        nw.id_task  = id_task;
        nw.pinned   = pinned;
        const auto & spans = slot.task->params.message_spans;
        for (auto & m : metas) {
            m.is_user = spans.is_user_start((int32_t) m.n_tokens);
        }
        nw.is_user = spans.is_user_start((int32_t) nw.n_tokens);
        nw.preserve_tail = preserve_tail || snapslot;

        server_ckpt_plan plan = server_ckpt_plan_create(metas, nw, params_base.checkpoint_min_step, params_base.n_ctx_checkpoints);

        if (plan.action == SERVER_CKPT_PIN_EXISTS) {
            // a checkpoint already taken at this exact point only needs the pin
            auto & existing = *std::next(slot.prompt.checkpoints.begin(), plan.existing);
            existing.pinned = true;
            SLT_TRC(slot, "pinned existing context checkpoint (n_tokens = %" PRId64 ")\n", nw.n_tokens);
            return &existing;
        }
        if (plan.action == SERVER_CKPT_SKIP) {
            // [KPF-15] a pinned checkpoint (checkpoint_at, or inherited through a fork) already holds this exact state
            SLT_TRC(slot, "context checkpoint at n_tokens = %" PRId64 " already held (pinned)\n", nw.n_tokens);
            return plan.existing >= 0 && (size_t) plan.existing < slot.prompt.checkpoints.size()
                ? &*std::next(slot.prompt.checkpoints.begin(), plan.existing) : nullptr;
        }

        // Optional per-slot admission accounting, including spare capacity and the pending copy.
        const char * budget_env = std::getenv("LLAMA_CHECKPOINT_BYTE_BUDGET");
        size_t byte_budget = 0;
        if (budget_env && *budget_env >= '0' && *budget_env <= '9') {
            char * end = nullptr;
            errno = 0;
            const auto value = std::strtoull(budget_env, &end, 10);
            if (!errno && end && !*end && value <= SIZE_MAX) {
                byte_budget = (size_t) value;
            }
        }
        common_prompt_checkpoint pending;
        if (byte_budget) {
            pending.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            pending.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            common_speculative_get_state(spec.get(), slot.id, pending.data_spec);
            common_checkpoint_bytes bytes;
            auto & allocations = checkpoint_allocations[slot.id];
            size_t live_payload = 0;
            size_t spec_capacity = 0;
            for (const auto & c : slot.prompt.checkpoints) {
                allocations.observe(c.data_tgt);
                allocations.observe(c.data_dft);
                live_payload = common_checkpoint_bytes::add(live_payload, c.data_tgt.size());
                live_payload = common_checkpoint_bytes::add(live_payload, c.data_dft.size());
                spec_capacity = common_checkpoint_bytes::add(spec_capacity, c.data_spec.capacity());
            }
            // Shared allocations are counted once; logical payload may count multiple holders.
            const size_t allocated = allocations.allocated();
            bytes.live = std::min(live_payload, allocated);
            bytes.retained = common_checkpoint_bytes::add(allocated - bytes.live, spec_capacity);
            bytes.in_flight = common_checkpoint_bytes::add(pending.data_tgt.capacity(), pending.data_dft.capacity());
            bytes.in_flight = common_checkpoint_bytes::add(bytes.in_flight, pending.data_spec.capacity());
            if (!common_checkpoint_admit(byte_budget, bytes, pinned, metas.empty(), snapslot)) {
                SLT_TRC(slot, "%s", "checkpoint byte budget refused unpinned admission\n");
                return nullptr;
            }
            allocations.observe(pending.data_tgt);
            allocations.observe(pending.data_dft);
            // Budget pressure must never turn required anchors into eviction candidates.
            plan.erase.erase(std::remove_if(plan.erase.begin(), plan.erase.end(), [&](size_t i) {
                return common_checkpoint_required(i, metas[i].pinned, metas[i].snapslot);
            }), plan.erase.end());
        }

        {
            size_t idx = 0;
            size_t e   = 0;
            for (const auto & cur : slot.prompt.checkpoints) {
                if (e < plan.erase.size() && plan.erase[e] == idx) {
                    SLT_TRC(slot, "erasing context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                            cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);
                    ++e;
                }
                ++idx;
            }
        }
        if (!byte_budget && plan.n_evicted > 0) {
            SLT_WRN(slot, "erased %zu old context checkpoint(s) for capacity (superseded = %zu, thinned = %zu)\n",
                    plan.n_evicted, plan.n_superseded, plan.n_thinned);
        }
        server_ckpt_apply_erase(slot.prompt.checkpoints, plan.erase);

        auto & cur = *slot.prompt.checkpoints.emplace(
                plan.insert_front ? slot.prompt.checkpoints.begin() : slot.prompt.checkpoints.end());

        cur.id_task = id_task;
        cur.pinned  = pinned;
        cur.snapslot = snapslot;

        // [TAG_CHECKPOINTS_FIX_POS_MIN]
        // hybrid/recurrent: pos_min == pos_max (normalized above)
        // TODO: for SWA models the saved range can still claim more than it actually covers:
        //       https://github.com/ggml-org/llama.cpp/pull/24411#issuecomment-4677983225
        cur.update_pos(nw.n_tokens, pos_min, pos_max);

        if (byte_budget) {
            cur.data_tgt = std::move(pending.data_tgt);
            cur.data_dft = std::move(pending.data_dft);
            cur.data_spec = std::move(pending.data_spec);
        } else {
            cur.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            cur.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            common_speculative_get_state(spec.get(), slot.id, cur.data_spec);
        }

        SLT_TRC(slot,
                "created context checkpoint %d of %d (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB%s, bytes = %zu)\n",
                (int) slot.prompt.checkpoints.size(), params_base.n_ctx_checkpoints, cur.pos_min,
                cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024, pinned ? ", pinned" : "", cur.size());
        return &cur;
    }

    // [KPF-15] pinned checkpoint at the end of the prompt, for `checkpoint_at` -1 or == n_tokens
    void maybe_create_end_checkpoint(server_slot & slot) {
        const auto & ckpt_at = slot.task->params.checkpoint_at;
        if (ckpt_at.empty()) {
            return;
        }

        const int32_t n_task = slot.task->n_tokens();
        const bool want = std::binary_search(ckpt_at.begin(), ckpt_at.end(), -1) ||
                          std::binary_search(ckpt_at.begin(), ckpt_at.end(), n_task);
        if (!want) {
            return;
        }

        const bool need_ckpt =
            params_base.n_ctx_checkpoints > 0 &&
            slot.task->type == SERVER_TASK_TYPE_COMPLETION &&
            (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
             ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
             n_swa > 0);
        if (!need_ckpt || slot.prompt.n_tokens() != n_task || slot.prompt.tokens.has_mtmd) {
            return;
        }

        const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
        const auto pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);
        if (pos_min < 0) {
            return;
        }

        create_checkpoint(slot, 0, pos_min, pos_max, true);
    }

    // [KPF-64-SNAPSLOT-COPY] the n-4 prompt checkpoint read from rollback snapshot slot 4 of the final prompt ubatch
    // (called right after the decode of that ubatch, before any sampling decode). A refusal leaves no n-4
    // checkpoint (the earlier ones stay valid); it never changes the live state.
    void create_snapslot_checkpoint(server_slot & slot) {
        const int64_t n_tokens_ck = slot.snap_ckpt_n_tokens;
        slot.snap_ckpt_n_tokens = -1;

        llama_memory_t mem_tgt = llama_get_memory(ctx_tgt);
        const auto pos_min = llama_memory_seq_pos_min(mem_tgt, slot.id);
        const auto pos_max = llama_memory_seq_pos_max(mem_tgt, slot.id);

        // the memory must hold exactly the prompt (N tokens, positions 0..N-1 for a text prompt)
        const bool shape_ok = pos_min >= 0 && n_tokens_ck + 4 == (int64_t) slot.prompt.n_tokens() && pos_max >= 4;
        if (!shape_ok || !llama_memory_seq_snap_begin(mem_tgt, slot.id, 4)) {
            snapslot_stats.n_refused++;
            SLT_WRN(slot, "KPF-64-SNAPSLOT-COPY: refused (pos_min = %d, pos_max = %d, n_tokens = %d, want = %" PRId64 ") -> no n-4 checkpoint\n",
                    pos_min, pos_max, slot.prompt.n_tokens(), n_tokens_ck);
            return;
        }
        // the draft (MTP) KV is a plain attention cache: keep only what the cut path's checkpoint held (pos <= N-5)
        llama_memory_t mem_dft = ctx_dft ? llama_get_memory(ctx_dft) : nullptr;
        if (mem_dft) {
            llama_memory_set_state_write_pos_cap(mem_dft, pos_max - 4);
        }
        try {
            // create_checkpoint() describes the state before the n_tokens_cur last tokens of slot.prompt
            // the cut path reads the memory before the last 4 tokens are decoded: pos_min = pos_max = N-5 for the recurrent
            // cell. The live pos_min after the decode is N-1 and would make the restore search (pos_min < pos_min_thold)
            // reject this checkpoint forever.
            create_checkpoint(slot, 4, std::min(pos_min, pos_max - 4), pos_max - 4, /*pinned =*/ false, /*snapslot =*/ true);
        } catch (...) {
            if (mem_dft) {
                llama_memory_set_state_write_pos_cap(mem_dft, -1);
            }
            llama_memory_seq_snap_end(mem_tgt, slot.id);
            throw;
        }
        if (mem_dft) {
            llama_memory_set_state_write_pos_cap(mem_dft, -1);
        }
        llama_memory_seq_snap_end(mem_tgt, slot.id);
        snapslot_stats.n_copied++;
        SLT_INF(slot, "KPF-64-SNAPSLOT-COPY: n-4 checkpoint copied from snapshot slot 4 (n_tokens = %" PRId64 ", pos_max = %d; copied=%" PRId64 " refused=%" PRId64 " cut_kept=%" PRId64 ")\n",
                n_tokens_ck, pos_max - 4, snapslot_stats.n_copied, snapslot_stats.n_refused, snapslot_stats.n_cut_kept);
    }

    // UFH14-A7-GENCKPT: periodic, structural-boundary, and causal template-stable-end checkpoints during generation
    void checkpoint_during_generation(server_slot & slot, const std::string & added_text) {
        const auto cfg = gen_ckpt_config();
        if (!cfg.enabled() || params_base.n_ctx_checkpoints <= 0 || !slot.task ||
            slot.task->type != SERVER_TASK_TYPE_COMPLETION || slot.task->is_child() || slot.rs_rebuild) {
            return;
        }
        if (!(ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL || ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS || n_swa > 0)) {
            return;
        }

        const auto act = slot.gen_ckpt.on_tokens(slot.prompt.n_tokens(), added_text, cfg);
        if (!act.save_permanent && !act.save_tail_roll) {
            return;
        }

        const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
        const auto pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);
        if (pos_min < 0 || pos_max + 1 != slot.prompt.n_tokens()) {
            SLT_DBG(slot, "skip mid-generation checkpoint (pos_min = %d, pos_max = %d, n_tokens = %d)\n",
                    pos_min, pos_max, slot.prompt.n_tokens());
            return;
        }

        std::shared_ptr<const common_prompt_checkpoint> ckpt;
        if (act.save_permanent) {
            // the copy shares data_tgt/data_dft with the stored checkpoint: no duplicate state capture
            if (const auto * stored = create_checkpoint(slot, 0, pos_min, pos_max)) {
                ckpt = std::make_shared<const common_prompt_checkpoint>(*stored);
            }
            SLT_DBG(slot, "UFH14-A7-GENCKPT: saved mid-generation checkpoint at n_tokens = %d (periodic = %d, boundary = %d)\n",
                    slot.prompt.n_tokens(), (int) act.is_periodic, (int) act.is_boundary);
        } else if (act.save_tail_roll) {
            ckpt = make_checkpoint_obj(slot, 0, pos_min, pos_max);
        }

        if (act.save_tail_roll && ckpt) {
            slot.gen_ckpt.record_tail_roll(std::move(ckpt));
        }
    }

    // PFXC-A1 + UFH14-A7-GENCKPT: promote any causal template-stable-end boundary checkpoint and checkpoint the
    // end-of-generation state so follow-up turns reuse the generated assistant output instead of rolling back to prompt-end - 4.
    void checkpoint_after_generation(server_slot & slot) {
        auto reset_guard = [&]() { slot.gen_ckpt.reset(); };
        if ((!params_base.checkpoint_after_gen && params_base.checkpoint_gen_tail_margin <= 0) ||
            params_base.n_ctx_checkpoints <= 0 || !slot.task ||
            slot.task->type != SERVER_TASK_TYPE_COMPLETION || slot.task->is_child() || slot.n_decoded <= 0) {
            reset_guard();
            return;
        }
        if (!(ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL || ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS || n_swa > 0)) {
            reset_guard();
            return;
        }

        // UFH14-A7-GENCKPT: promote causal template-stable-end checkpoint before the trailing template tokens
        if (params_base.checkpoint_gen_tail_margin > 0) {
            auto tse = slot.gen_ckpt.finalize_template_stable_end(
                    slot.prompt.n_tokens(), params_base.checkpoint_gen_tail_margin);
            if (tse) {
                const int64_t tse_tokens = tse->n_tokens;
                server_gen_ckpt_insert_sorted(slot.prompt.checkpoints, std::move(tse), params_base.n_ctx_checkpoints);
                SLT_DBG(slot, "UFH14-A7-GENCKPT: promoted template-stable-end checkpoint at n_tokens = %" PRId64 " (end = %d)\n",
                        tse_tokens, slot.prompt.n_tokens());
            }
        }
        reset_guard();

        if (!params_base.checkpoint_after_gen) {
            return;
        }
        const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
        const auto pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);
        if (pos_min < 0 || pos_max + 1 != slot.prompt.n_tokens()) {
            SLT_DBG(slot, "skip post-generation checkpoint (pos_min = %d, pos_max = %d, n_tokens = %d)\n", pos_min, pos_max, slot.prompt.n_tokens());
            return;
        }
        if (!slot.prompt.checkpoints.empty() && slot.prompt.checkpoints.back().n_tokens >= slot.prompt.n_tokens()) {
            return;
        }
        create_checkpoint(slot, 0, pos_min, pos_max);
    }

    // checkpoints are appended to the slot save file, after the llama state payload
    // they cannot be recreated from the final state alone (a recurrent state cannot be rewound)
    static constexpr uint32_t SLOT_CKPT_MAGIC   = 0x504b4353; // "SCKP"
    static constexpr uint32_t SLOT_CKPT_VERSION = 1;

    static bool ckpt_read(std::istream & ifs, void * dst, size_t size, size_t & n_read) {
        if (!ifs.read((char *) dst, size)) {
            return false;
        }
        n_read += size;
        return true;
    }

    static bool ckpt_read_buf(std::istream & ifs, std::vector<uint8_t> & buf, size_t n_avail, size_t & n_read) {
        uint64_t n = 0;
        // check the size against the bytes left in the file before allocating, the size field may be corrupted
        if (!ckpt_read(ifs, &n, sizeof(n), n_read) || n > n_avail - n_read) {
            return false;
        }
        buf.resize(n);
        return n == 0 || ckpt_read(ifs, buf.data(), n, n_read);
    }

    static bool ckpt_read_buf(std::istream & ifs, common_state_data & buf, size_t n_avail, size_t & n_read) {
        uint64_t n = 0;
        if (!ckpt_read(ifs, &n, sizeof(n), n_read) || n > n_avail - n_read) {
            return false;
        }
        return n == 0 || ckpt_read(ifs, buf.resize_for_overwrite(n), n, n_read);
    }

    static void ckpt_write(std::ostream & ofs, const void * src, size_t size, size_t & n_written) {
        ofs.write((const char *) src, size);
        n_written += size;
    }

    template <typename T> // std::vector<uint8_t> or common_state_data
    static void ckpt_write_buf(std::ostream & ofs, const T & buf, size_t & n_written) {
        const uint64_t n = buf.size();
        ckpt_write(ofs, &n, sizeof(n), n_written);
        if (n > 0) {
            ckpt_write(ofs, buf.data(), n, n_written);
        }
    }

    // returns false if the appendix could not be written completely
    // pos_cap >= 0 keeps only checkpoints with pos_max <= pos_cap (a lag-mode kv-host-mirror save, HSF-5.P)
    bool save_slot_checkpoints(const std::string & filepath, const server_slot & slot, size_t & n_written, llama_pos pos_cap = -1, std::ostream * dst = nullptr) const {
        n_written = 0;
        if (slot.prompt.checkpoints.empty()) {
            return true;
        }
        if (pos_cap >= 0) {
            size_t n_keep = 0;
            for (const auto & cur : slot.prompt.checkpoints) {
                n_keep += cur.pos_max <= pos_cap;
            }
            if (n_keep == 0) {
                return true;
            }
        }
        std::ofstream file;
        if (dst == nullptr) {
            file.open(std::filesystem::u8path(filepath), std::ios::binary | std::ios::app);
        }
        std::ostream & ofs = dst ? *dst : file;
        if (!ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_CKPT_MAGIC;
        const uint32_t version = SLOT_CKPT_VERSION;
        uint32_t count = (uint32_t) slot.prompt.checkpoints.size();
        if (pos_cap >= 0) {
            count = 0;
            for (const auto & cur : slot.prompt.checkpoints) {
                count += cur.pos_max <= pos_cap;
            }
        }
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write(ofs, &count,   sizeof(count),   n_written);
        for (const auto & cur : slot.prompt.checkpoints) {
            if (pos_cap >= 0 && cur.pos_max > pos_cap) {
                continue;
            }
            ckpt_write(ofs, &cur.n_tokens, sizeof(cur.n_tokens), n_written);
            ckpt_write(ofs, &cur.pos_min,  sizeof(cur.pos_min),  n_written);
            ckpt_write(ofs, &cur.pos_max,  sizeof(cur.pos_max),  n_written);
            ckpt_write_buf(ofs, cur.data_tgt,  n_written);
            ckpt_write_buf(ofs, cur.data_dft,  n_written);
            ckpt_write_buf(ofs, cur.data_spec, n_written);
        }
        ofs.flush();
        if (!ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s' - the appendix is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended %u context checkpoint(s) (%.3f MiB) to '%s'\n",
                count, (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable appendix
    size_t load_slot_checkpoints(const std::string & filepath, size_t offset, server_slot & slot, const std::vector<uint8_t> * mem = nullptr) const {
        std::ifstream file;
        staged_mem_buf mbuf(mem);
        std::istream mstream(&mbuf);
        if (mem == nullptr) {
            file.open(std::filesystem::u8path(filepath), std::ios::binary | std::ios::ate);
        }
        std::istream & ifs = mem ? mstream : file;
        const size_t file_size = mem ? mem->size() : ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset; // bytes after the llama state payload
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        uint32_t count   = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_CKPT_MAGIC) {
            return 0;
        }
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_CKPT_VERSION ||
            !ckpt_read(ifs, &count,   sizeof(count),   n_read)) {
            SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        std::list<common_prompt_checkpoint> checkpoints;
        for (uint32_t i = 0; i < count; ++i) {
            common_prompt_checkpoint cur;
            cur.id_task = -1; // not created by a task - marks a checkpoint restored from a slot file
            if (!ckpt_read(ifs, &cur.n_tokens, sizeof(cur.n_tokens), n_read) ||
                !ckpt_read(ifs, &cur.pos_min,  sizeof(cur.pos_min),  n_read) ||
                !ckpt_read(ifs, &cur.pos_max,  sizeof(cur.pos_max),  n_read) ||
                !ckpt_read_buf(ifs, cur.data_tgt,  n_avail, n_read) ||
                !ckpt_read_buf(ifs, cur.data_dft,  n_avail, n_read) ||
                !ckpt_read_buf(ifs, cur.data_spec, n_avail, n_read)) {
                SLT_WRN(slot, "truncated context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            // a saved checkpoint always holds a target state - an empty blob would roll back without restoring anything
            if (cur.data_tgt.empty()) {
                SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            checkpoints.push_back(std::move(cur));
            if (checkpoints.size() > (size_t) params_base.n_ctx_checkpoints) {
                checkpoints.pop_front();
            }
        }
        // the slot file does not check the draft context - test-load one draft checkpoint, drop the draft data if it does not fit
        if (ctx_dft != nullptr && !checkpoints.empty() && !checkpoints.back().data_dft.empty()) {
            const bool ok = checkpoints.back().load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
            if (!ok) {
                SLT_WRN(slot, "draft context checkpoint data in '%s' does not match the draft context - dropped\n", filepath.c_str());
                for (auto & cur : checkpoints) {
                    cur.clear_dft();
                }
            }
        }
        slot.prompt.checkpoints = std::move(checkpoints);
        SLT_INF(slot, "restored %zu context checkpoint(s) from '%s'\n", slot.prompt.checkpoints.size(), filepath.c_str());
        return n_read;
    }


    // the live draft state follows the checkpoints: the full draft context and the speculative state
    // the llama state payload holds the target context only
    static constexpr uint32_t SLOT_DRAFT_MAGIC   = 0x54464453; // "SDFT"
    static constexpr uint32_t SLOT_DRAFT_VERSION = 1;

    // returns false if the draft state could not be written completely
    bool save_slot_draft(const std::string & filepath, const server_slot & slot, size_t & n_written, std::ostream * dst = nullptr) const {
        n_written = 0;
        common_state_data    data_dft;
        std::vector<uint8_t> data_spec;
        if (ctx_dft != nullptr) {
            const size_t n = llama_state_seq_get_size_ext(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
            if (llama_state_seq_get_data_ext(ctx_dft, data_dft.resize_for_overwrite(n), n, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) != n) {
                SLT_WRN(slot, "failed to get the draft state for '%s'\n", filepath.c_str());
                return false;
            }
        }
        common_speculative_get_state(spec.get(), slot.id, data_spec);
        if (data_dft.empty() && data_spec.empty()) {
            return true;
        }
        std::ofstream file;
        if (dst == nullptr) {
            file.open(std::filesystem::u8path(filepath), std::ios::binary | std::ios::app);
        }
        std::ostream & ofs = dst ? *dst : file;
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_DRAFT_MAGIC;
        const uint32_t version = SLOT_DRAFT_VERSION;
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write_buf(ofs, data_dft,  n_written);
        ckpt_write_buf(ofs, data_spec, n_written);
        ofs.flush();
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s' - the draft state is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended the draft state (%.3f MiB) to '%s'\n", (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable draft state
    // the draft starts empty unless the file holds a draft state that fits the draft context
    size_t load_slot_draft(const std::string & filepath, size_t offset, server_slot & slot, const std::vector<uint8_t> * mem = nullptr) const {
        if (ctx_dft != nullptr) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
        }
        std::ifstream file;
        staged_mem_buf mbuf(mem);
        std::istream mstream(&mbuf);
        if (mem == nullptr) {
            file.open(std::filesystem::u8path(filepath), std::ios::binary | std::ios::ate);
        }
        std::istream & ifs = mem ? mstream : file;
        const size_t file_size = mem ? mem->size() : ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset;
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_DRAFT_MAGIC) {
            return 0;
        }
        common_state_data    data_dft;
        std::vector<uint8_t> data_spec;
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_DRAFT_VERSION ||
            !ckpt_read_buf(ifs, data_dft,  n_avail, n_read) ||
            !ckpt_read_buf(ifs, data_spec, n_avail, n_read)) {
            SLT_WRN(slot, "invalid draft state in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        if (!data_dft.empty()) {
            if (ctx_dft == nullptr ||
                llama_state_seq_set_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) != data_dft.size()) {
                if (ctx_dft != nullptr) {
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
                }
                SLT_WRN(slot, "draft state in '%s' does not match the draft context - dropped\n", filepath.c_str());
                return n_read;
            }
        }
        if (!data_spec.empty()) {
            common_speculative_set_state(spec.get(), slot.id, data_spec);
        }
        SLT_INF(slot, "restored the draft state (%.3f MiB) from '%s'\n", (float) n_read / 1024 / 1024, filepath.c_str());
        return n_read;
    }


    // KPF-STAGED-DISK-CONVERSATION-1: opt-in ("staged": true) disk save / restore, see server-staged-disk.hpp
    staged_disk::budget    staged_budget;
    staged_disk::ownership staged_ownership;

    static size_t staged_env_mib(const char * name, size_t def_mib) {
        const char * v = std::getenv(name);
        return (v && *v ? (size_t) std::strtoull(v, nullptr, 10) : def_mib) << 20;
    }

    staged_disk::config staged_config() const {
        staged_disk::config cfg;
        cfg.chunk_bytes      = std::max(staged_env_mib("LLAMA_STAGED_DISK_CHUNK_MIB", 4), size_t(1) << 20);
        cfg.max_queue_bytes  = staged_env_mib("LLAMA_STAGED_DISK_MAX_MIB",   4096);
        cfg.free_floor_bytes = staged_env_mib("LLAMA_STAGED_DISK_FLOOR_MIB", 1024);
        return cfg;
    }

    staged_disk::identity staged_identity(const server_slot & slot) const {
        auto describe = [](const llama_model * model) {
            char key[256];
            char val[1024];
            llama_model_desc(model, val, sizeof(val));
            std::string s = val;
            s += '|' + std::to_string(llama_model_size(model)) + '|' + std::to_string(llama_model_n_params(model));
            for (int32_t i = 0; i < llama_model_meta_count(model); ++i) {
                if (llama_model_meta_key_by_index(model, i, key, sizeof(key)) >= 0 &&
                    llama_model_meta_val_str_by_index(model, i, val, sizeof(val)) >= 0) {
                    s += std::string("|") + key + '=' + val;
                }
            }
            return s;
        };
        std::string geom = string_format("n_ctx=%d n_swa=%d swa_full=%d type_k=%d type_v=%d n_embd=%d n_layer=%d n_head=%d spec=",
                slot.n_ctx, n_swa, (int) params_base.swa_full, (int) params_base.cache_type_k, (int) params_base.cache_type_v,
                llama_model_n_embd(model_tgt), llama_model_n_layer(model_tgt), llama_model_n_head(model_tgt));
        for (const auto type : params_base.speculative.types) {
            geom += std::to_string((int) type) + ',';
        }
        if (ctx_dft != nullptr) {
            geom += " dft=" + describe(llama_get_model(ctx_dft));
        }
        staged_disk::identity id;
        id.model_id_hash = staged_disk::hash64(describe(model_tgt));
        id.geometry_hash = staged_disk::hash64(geom);
        id.slot_id       = slot.id;
        id.generation    = slot.content_epoch;
        return id;
    }

    // target section: [u32 n_tokens][tokens][llama_state_seq_get_data bytes]; the other two sections are the
    // same checkpoint / draft appendices as in an inline slot file
    void staged_slot_save(server_task & task, server_slot & slot) {
        const int64_t t_start = ggml_time_us();
        const std::string & filepath = task.slot_action.filepath;
        const llama_tokens tokens = slot.prompt.tokens.get_text_tokens();

        auto cfg = staged_config();
        const auto cancelled = task.slot_action.cancel;
        cfg.cancel = [cancelled]() { return cancelled && cancelled->load(); };
        int n_yields = 0;
        int64_t t_yield_us = 0;
        int64_t t_yield_max_us = 0;
        cfg.yield_cb = [this, &n_yields, &t_yield_us, &t_yield_max_us]() {
            // run one decode iteration for the other slots; the snapshot no longer reads any slot
            for (const auto & other : slots) {
                if (other.is_processing()) {
                    n_yields++;
                    const int64_t t0 = ggml_time_us();
                    update_slots();
                    const int64_t dt = ggml_time_us() - t0;
                    t_yield_us    += dt;
                    t_yield_max_us = std::max(t_yield_max_us, dt);
                    break;
                }
            }
        };

        llama_synchronize(ctx_tgt);
        const size_t n_state = llama_state_seq_get_size_ext(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
        size_t estimate = sizeof(uint32_t) + tokens.size() * sizeof(llama_token) + n_state + 4096;
        for (const auto & cur : slot.prompt.checkpoints) {
            estimate += cur.size() + cur.data_spec.size() + 128;
        }
        if (ctx_dft != nullptr) {
            estimate += llama_state_seq_get_size_ext(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
        }

        const auto fill = [&](staged_disk::snapshot & snap) {
            auto & tgt = snap.sections[staged_disk::SECTION_TARGET];
            const uint32_t n_tokens = (uint32_t) tokens.size();
            const size_t   n_head   = sizeof(n_tokens) + tokens.size() * sizeof(llama_token);
            tgt.resize(n_head + n_state);
            std::memcpy(tgt.data(), &n_tokens, sizeof(n_tokens));
            std::memcpy(tgt.data() + sizeof(n_tokens), tokens.data(), tokens.size() * sizeof(llama_token));
            if (n_state == 0 || llama_state_seq_get_data_ext(ctx_tgt, tgt.data() + n_head, n_state, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) != n_state) {
                return false;
            }
            size_t n = 0;
            staged_vec_buf ckpt_buf(snap.sections[staged_disk::SECTION_CKPT]);
            std::ostream ckpt_os(&ckpt_buf);
            staged_vec_buf dft_buf(snap.sections[staged_disk::SECTION_DRAFT]);
            std::ostream dft_os(&dft_buf);
            return save_slot_checkpoints(filepath, slot, n, -1, &ckpt_os) && save_slot_draft(filepath, slot, n, &dft_os);
        };

        staged_disk::snapshot snap;
        auto st = staged_disk::capture(cfg, staged_budget, staged_ownership, staged_identity(slot), filepath, estimate, fill, snap);
        size_t n_written = 0;
        if (st == staged_disk::status::ok) {
            st = staged_disk::publish(cfg, std::move(snap), filepath, n_written);
        }
        if (st != staged_disk::status::ok) {
            send_error(task, std::string("Unable to save slot (staged): ") + staged_disk::status_str(st), ERROR_TYPE_SERVER);
            return;
        }
        SRV_INF("staged save: slot %d, %zu tokens, %zu bytes, %.1f ms total, %d yields to other slots (%.1f ms decoding, max %.1f ms)\n",
                task.slot_action.id_slot, tokens.size(), n_written, (ggml_time_us() - t_start) / 1000.0,
                n_yields, t_yield_us / 1000.0, t_yield_max_us / 1000.0);

        auto res = std::make_unique<server_task_result_slot_save_load>();
        res->id       = task.id;
        res->id_slot  = task.slot_action.id_slot;
        res->filename = task.slot_action.filename;
        res->is_save  = true;
        res->n_tokens = tokens.size();
        res->n_bytes  = n_written;
        res->t_ms     = (ggml_time_us() - t_start) / 1000.0;
        queue_results.send(std::move(res));
    }

    void staged_slot_restore(server_task & task, server_slot & slot) {
        const int64_t t_start = ggml_time_us();
        const std::string & filepath = task.slot_action.filepath;

        // everything is validated here, before the slot is touched
        staged_disk::snapshot snap;
        auto st = staged_disk::load(filepath, staged_identity(slot), staged_config().max_queue_bytes, snap);
        const auto & tgt = snap.sections[staged_disk::SECTION_TARGET];
        uint32_t n_tokens = 0;
        size_t   n_head   = 0;
        if (st == staged_disk::status::ok) {
            if (tgt.size() >= sizeof(n_tokens)) {
                std::memcpy(&n_tokens, tgt.data(), sizeof(n_tokens));
            }
            n_head = sizeof(n_tokens) + (size_t) n_tokens * sizeof(llama_token);
            if (n_tokens > (uint32_t) slot.n_ctx || tgt.size() <= n_head) {
                st = staged_disk::status::bad_bounds;
            }
        }
        if (st != staged_disk::status::ok) {
            send_error(task, std::string("Unable to restore slot (staged): ") + staged_disk::status_str(st), ERROR_TYPE_INVALID_REQUEST);
            return;
        }
        llama_tokens tokens(n_tokens);
        std::memcpy(tokens.data(), tgt.data() + sizeof(n_tokens), n_tokens * sizeof(llama_token));

        llama_synchronize(ctx_tgt);
        llama_memory_seq_rm(llama_get_memory(ctx_tgt), slot.id, -1, -1);
        if (llama_state_seq_set_data_ext(ctx_tgt, tgt.data() + n_head, tgt.size() - n_head, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) == 0) {
            slot.prompt.clear();
            slot.content_changed();
            send_error(task, "Unable to restore slot (staged): no available space in KV cache", ERROR_TYPE_INVALID_REQUEST);
            return;
        }
        slot.prompt.clear();
        slot.prompt.tokens.insert(tokens);
        slot.content_changed();
        slot.kv_altered = true; // [KPF-11] as for an inline restore

        const auto & ckpt = snap.sections[staged_disk::SECTION_CKPT];
        const auto & dft  = snap.sections[staged_disk::SECTION_DRAFT];
        load_slot_checkpoints(filepath, 0, slot, &ckpt);
        load_slot_draft(filepath, 0, slot, &dft);

        auto res = std::make_unique<server_task_result_slot_save_load>();
        res->id       = task.id;
        res->id_slot  = task.slot_action.id_slot;
        res->filename = task.slot_action.filename;
        res->is_save  = false;
        res->n_tokens = n_tokens;
        res->n_bytes  = staged_disk::HEADER_SIZE + snap.size();
        res->t_ms     = (ggml_time_us() - t_start) / 1000.0;
        queue_results.send(std::move(res));
    }

    void process_single_task(server_task && task) {
        switch (task.type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
                {
                    if (mobius) {
                        send_error(task, "Use /v1/mobius/decide for Mobius Flash", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    // special case: if input is provided via CLI, tokenize it first
                    // otherwise, no need to tokenize as it's already done inside the HTTP thread
                    if (task.cli) {
                        if (!tokenize_cli_input(task)) {
                            break;
                        }
                    }

                    const int id_task = task.id;

#ifdef LLAMA_LB7_PROBES
                    const int64_t lb7p_t0 = ggml_time_us();
#endif
                    // opt-in reorder planner (chunk-KV reuse P1a): only for requests that mark segments
                    if (!task.params.kv_reorder_segments.empty()) {
                        kv_reorder_apply(task);
                    }

                    server_slot * slot = get_available_slot(task);
#ifdef LLAMA_LB7_PROBES
                    const int64_t lb7p_t_gas = ggml_time_us();
#endif

                    //
                    // slot scheduling logic
                    //

                    if (slot == nullptr) {
                        // if no slot is available, we defer this task for processing later
                        SRV_DBG("no slot is available, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (task.is_parent()) {
                        // try getting free slots for all child tasks
                        size_t n_child_tasks = task.child_tasks.size();
                        std::vector<server_slot *> child_slots = get_free_slots(n_child_tasks, slot->id);
                        if (child_slots.size() < n_child_tasks) {
                            SRV_DBG("not enough free slots for child tasks, n_free = %zu, n_children = %zu, defer task, id_task = %d\n", child_slots.size(), n_child_tasks, id_task);
                            queue_tasks.defer(std::move(task));
                            break;
                        }
                        if (!launch_slots_with_parent_task(*slot, child_slots, std::move(task))) {
                            SRV_ERR("failed to launch slot with parent task, id_task = %d\n", id_task);
                            break; // drop the task
                        }
                    } else if (!launch_slot_with_task(*slot, std::move(task))) {
                        SRV_ERR("failed to launch slot with task, id_task = %d\n", id_task);
                        break; // drop the task
                    }

#ifdef LLAMA_LB7_PROBES
                    const int64_t lb7p_t_launch = ggml_time_us();
                    slot->lb7p_t_launch_us = lb7p_t_launch;
                    int     lb7p_n_idle = 0, lb7p_n_saved = 0;
                    int64_t lb7p_saveupd_us = 0, lb7p_update_us = 0, lb7p_clear_us = 0;
#endif
                    if (params_base.cache_idle_slots) {
                        for (auto & slot : slots) {
                            if (!slot.is_processing()) {
                                SLT_TRC(slot, "%s", "saving idle slot to prompt cache\n");
#ifdef LLAMA_LB7_PROBES
                                const int64_t lb7p_ta = ggml_time_us();
                                lb7p_n_idle++;
#endif

                                if (slot.prompt_save(*prompt_cache)) {
#ifdef LLAMA_LB7_PROBES
                                    const int64_t lb7p_tb = ggml_time_us();
                                    lb7p_n_saved++;
#endif
                                    SLT_DBG(slot, "%s", "__TEST_TAG_CACHE_IDLE_SLOT__\n");
                                    prompt_cache->update();
#ifdef LLAMA_LB7_PROBES
                                    lb7p_update_us += ggml_time_us() - lb7p_tb;
#endif
                                }
#ifdef LLAMA_LB7_PROBES
                                const int64_t lb7p_tc = ggml_time_us();
                                lb7p_saveupd_us += lb7p_tc - lb7p_ta;
#endif

                                if (params_base.kv_unified) {
                                    // [TAG_IDLE_SLOT_CLEAR]
                                    slot.prompt_clear();
                                }
#ifdef LLAMA_LB7_PROBES
                                lb7p_clear_us += ggml_time_us() - lb7p_tc;
#endif
                            }
                        }
                    }
#ifdef LLAMA_LB7_PROBES
                    // UFH14-LB7.1 probe: one line per launched task. gas_us = get_available_slot (incl. any prompt-cache
                    // update), launch_us = launch_slot(s)_with_task, idle_* = the cache-idle-slots loop that follows
                    // every launch (save = prompt_save copies, update = cache trim, clear = seq_rm of the cleared slots).
                    {
                        const int64_t lb7p_t_end = ggml_time_us();
                        SRV_INF("lb7p: pst id_task=%d slot=%d t0_us=%lld gas_us=%lld launch_us=%lld idle_us=%lld n_idle=%d n_idle_saved=%d idle_save_us=%lld idle_update_us=%lld idle_clear_us=%lld total_us=%lld\n",
                                id_task, slot->id, (long long) lb7p_t0, (long long) (lb7p_t_gas - lb7p_t0),
                                (long long) (lb7p_t_launch - lb7p_t_gas), (long long) (lb7p_t_end - lb7p_t_launch),
                                lb7p_n_idle, lb7p_n_saved, (long long) (lb7p_saveupd_us - lb7p_update_us),
                                (long long) lb7p_update_us, (long long) lb7p_clear_us, (long long) (lb7p_t_end - lb7p_t0));
                    }
#endif
                } break;
            case SERVER_TASK_TYPE_CANCEL:
                {
                    // release slot linked with the task id
                    for (auto & slot : slots) {
                        if (slot.task && slot.task->id == task.id_target) {
                            slot.release();
                            break;
                        }
                    }
                } break;
            case SERVER_TASK_TYPE_CONTROL:
                {
                    auto res = std::make_unique<server_task_result_control>();
                    res->id = task.id;

                    server_slot * slot = get_slot_by_cmpl_id(task.params.control_cmpl_id);
                    if (slot == nullptr) {
                        SRV_WRN("control %s on unknown completion id=%s, no live slot\n",
                                task.params.control_action.c_str(), task.params.control_cmpl_id.c_str());
                        res->success = false;
                        res->message = "no active completion for this id";
                        queue_results.send(std::move(res));
                        break;
                    }

                    if (task.params.control_action == "reasoning_end") {
                        // the budget sampler only exists when reasoning control was armed
                        if (!slot->task->params.sampling.reasoning_control) {
                            res->success = false;
                            res->message = "reasoning control not enabled for this completion";
                            queue_results.send(std::move(res));
                            break;
                        }
                        // act on the live slot mid generation, never defer
                        common_sampler_reasoning_budget_force(slot->smpl.get());
                        res->success = true;
                    } else {
                        res->success = false;
                        res->message = "unknown control action";
                    }

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_NEXT_RESPONSE:
                {
                    // do nothing
                } break;
            case SERVER_TASK_TYPE_METRICS:
                {
                    json slots_data = json::array();

                    int n_idle_slots       = 0;
                    int n_processing_slots = 0;

                    // [KPF-16] one O(n_cells) pass, only when the fork is enabled (off = champion: no scan)
                    const bool kv_stats = slot_fork_mode != SLOT_FORK_NONE;
                    llama_memory_cell_stats kv_pool = { 0, 0, 0 };
                    std::vector<int64_t> kv_private(slots.size(), 0);
                    std::vector<int64_t> kv_shared (slots.size(), 0);
                    if (kv_stats) {
                        llama_memory_get_cell_stats(llama_get_memory(ctx_tgt), &kv_pool, (int32_t) slots.size(), kv_private.data(), kv_shared.data());
                    }
                    int64_t kv_logical = 0;

                    for (server_slot & slot : slots) {
                        json slot_data = slot.to_json(slots_debug == 0);

                        if (kv_stats) {
                            kv_logical += kv_private[slot.id] + kv_shared[slot.id];

                            slot_data["kv_cells"] = {
                                {"private", kv_private[slot.id]},
                                {"shared",  kv_shared[slot.id]},
                            };
                            slot_data["kv_pool"] = {
                                {"size",   kv_pool.n_size},
                                {"used",   kv_pool.n_used},
                                {"shared", kv_pool.n_shared},
                            };
                            slot_data["fork"] = {
                                {"n_fork_tokens", slot.fork_n_tokens},
                                {"src_slot",      slot.fork_src_slot},
                                {"src_kind",      slot.fork_src_kind},
                            };
                            // [P2] prefix hash ladder: FNV-1a 64 over the token ids (int32, little endian) of the
                            // first n tokens, at every checkpoint position and at the slot's full length. One pass.
                            std::vector<int64_t> marks;
                            for (const auto & cur : slot.prompt.checkpoints) {
                                marks.push_back(cur.n_tokens);
                            }
                            const int64_t n_slot_tokens = slot.prompt.n_tokens();
                            std::map<int64_t, std::string> ladder;
                            {
                                std::vector<int64_t> want = marks;
                                want.push_back(n_slot_tokens);
                                std::sort(want.begin(), want.end());
                                uint64_t hsh = 1469598103934665603ULL;
                                size_t   iw  = 0;
                                for (int64_t i = 0; i <= n_slot_tokens && iw < want.size(); ++i) {
                                    while (iw < want.size() && want[iw] == i) {
                                        ladder[i] = string_format("%016" PRIx64, hsh);
                                        iw++;
                                    }
                                    if (i == n_slot_tokens) {
                                        break;
                                    }
                                    const uint32_t t = (uint32_t) slot.prompt.tokens[i];
                                    for (int b = 0; b < 4; ++b) {
                                        hsh ^= (t >> (8*b)) & 0xffu;
                                        hsh *= 1099511628211ULL;
                                    }
                                }
                            }
                            slot_data["content_epoch"] = slot.content_epoch;
                            slot_data["prefix_hash"]   = ladder.count(n_slot_tokens) ? ladder[n_slot_tokens] : "";

                            json ckpts = json::array();
                            for (const auto & cur : slot.prompt.checkpoints) {
                                ckpts.push_back({
                                    {"n_tokens",    cur.n_tokens},
                                    {"pos_min",     cur.pos_min},
                                    {"pos_max",     cur.pos_max},
                                    {"pinned",      cur.pinned},
                                    {"size_mib",    (double) cur.size() / (1024.0 * 1024.0)},
                                    {"prefix_hash", ladder.count(cur.n_tokens) ? ladder[cur.n_tokens] : ""},
                                });
                            }
                            slot_data["checkpoints"] = std::move(ckpts);
                        }

                        if (slot.is_processing()) {
                            n_processing_slots++;
                        } else {
                            n_idle_slots++;
                        }

                        slots_data.push_back(slot_data);
                    }
                    SRV_DBG("n_idle_slots = %d, n_processing_slots = %d\n", n_idle_slots, n_processing_slots);

                    auto res = std::make_unique<server_task_result_metrics>();
                    res->id                  = task.id;
                    res->slots_data          = std::move(slots_data);
                    res->n_idle_slots        = n_idle_slots;
                    res->n_processing_slots  = n_processing_slots;
                    res->n_tasks_deferred    = queue_tasks.queue_tasks_deferred_size();
                    res->t_start             = metrics.t_start;

                    res->n_prompt_tokens_processed_total = metrics.n_prompt_tokens_processed_total;
                    res->t_prompt_processing_total       = metrics.t_prompt_processing_total;
                    res->n_tokens_predicted_total        = metrics.n_tokens_predicted_total;
                    res->t_tokens_generation_total       = metrics.t_tokens_generation_total;

                    res->n_tokens_max = metrics.n_tokens_max;

                    res->n_prompt_tokens_processed = metrics.n_prompt_tokens_processed;
                    res->t_prompt_processing       = metrics.t_prompt_processing;
                    res->n_tokens_predicted        = metrics.n_tokens_predicted;
                    res->t_tokens_generation       = metrics.t_tokens_generation;

                    res->n_decode_total          = metrics.n_decode_total;
                    res->n_busy_slots_total      = metrics.n_busy_slots_total;

                    res->kv_stats                 = kv_stats;
                    res->kv_cells_size            = kv_pool.n_size;
                    res->kv_cells_used            = kv_pool.n_used;
                    res->kv_cells_shared          = kv_pool.n_shared;
                    res->kv_cells_logical         = kv_logical;
                    res->n_slot_forks_total       = n_slot_forks_total;
                    res->n_slot_fork_tokens_total = n_slot_fork_tokens_total;

                    if (task.metrics_reset_bucket) {
                        metrics.reset_bucket();
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_SAVE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (!check_slot_no_media(*slot, task.id)) {
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }
                    if (slot->prompt.approx) {
                        send_error(task, "the slot state was built from reused chunks (chunk-KV approximation) and is not saved", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (task.slot_action.staged) {
                        staged_slot_save(task, *slot);
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    const llama_tokens tokens = slot->prompt.tokens.get_text_tokens();
                    const size_t token_count = tokens.size();

                    // HSF-5.P: with the kv host mirror on, the state comes from pinned host memory (no device read);
                    // a lag-mode save may stop at the last recurrent checkpoint (n_saved < token_count)
                    size_t nwrite  = 0;
                    size_t n_saved = token_count;
                    if (llama_kv_mirror_is_enabled(ctx_tgt)) {
                        nwrite = llama_kv_mirror_seq_save_file(ctx_tgt, filepath.c_str(), slot->id, tokens.data(), token_count, &n_saved);
                        if (nwrite == 0) {
                            SLT_WRN(*slot, "%s", "kv host mirror save failed, falling back to a device save\n");
                            n_saved = token_count;
                        }
                    }
                    if (nwrite == 0) {
                        nwrite = llama_state_seq_save_file(ctx_tgt, filepath.c_str(), slot->id, tokens.data(), token_count);
                    }
                    const bool truncated = n_saved < token_count;
                    if (llama_kv_mirror_is_enabled(ctx_tgt)) {
                        llama_kv_mirror_stats ms;
                        llama_kv_mirror_get_stats(ctx_tgt, &ms);
                        SLT_INF(*slot, "kv-host-mirror save: n_tokens=%zu/%zu fallback_bytes=%llu mirror_bytes=%llu replay_tokens=%d replay_steps=%d tail_copies=%llu ckpts=%llu/%llu\n",
                                n_saved, token_count, (unsigned long long) ms.save_fallback_bytes, (unsigned long long) ms.save_mirror_bytes,
                                ms.last_replay_tokens, ms.last_replay_steps, (unsigned long long) ms.n_tail_copies,
                                (unsigned long long) ms.n_ckpt_complete, (unsigned long long) ms.n_ckpt_issued);
                    }

                    size_t nwrite_ckpt = 0;
                    if (!save_slot_checkpoints(filepath, *slot, nwrite_ckpt, truncated ? (llama_pos) n_saved - 1 : -1)) {
                        send_error(task, "Unable to save slot: incomplete context checkpoints", ERROR_TYPE_SERVER);
                        break;
                    }

                    // a truncated (lag) save carries no draft state: the drafter is rebuilt by the replay
                    size_t nwrite_dft = 0;
                    if (!truncated && !save_slot_draft(filepath, *slot, nwrite_dft)) {
                        send_error(task, "Unable to save slot: incomplete draft state", ERROR_TYPE_SERVER);
                        break;
                    }

                    const int64_t t_end = ggml_time_us();
                    const double t_save_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = true;
                    res->n_tokens = n_saved;
                    res->n_bytes  = nwrite + nwrite_ckpt + nwrite_dft;
                    res->t_ms     = t_save_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_RESTORE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }
                    if (task.slot_action.staged) {
                        staged_slot_restore(task, *slot);
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    llama_tokens tokens;
                    tokens.resize(slot->n_ctx);
                    size_t token_count = 0;
                    // HSF-5.P: with the kv host mirror on, stage the file in pinned memory and restore by bulk H2D / gather
                    size_t nread = 0;
                    if (llama_kv_mirror_is_enabled(ctx_tgt)) {
                        nread = llama_kv_mirror_seq_load_file(ctx_tgt, filepath.c_str(), slot->id, tokens.data(), tokens.size(), &token_count);
                        if (nread == 0) {
                            SLT_WRN(*slot, "%s", "kv host mirror restore failed, falling back to a file restore\n");
                        }
                    }
                    if (nread == 0) {
                        slot->swa_cold_prefix.clear();
                        nread = llama_state_seq_load_file(ctx_tgt, filepath.c_str(), slot->id, tokens.data(), tokens.size(), &token_count);
                    }
                    if (llama_kv_mirror_is_enabled(ctx_tgt)) {
                        llama_kv_mirror_stats ms;
                        llama_kv_mirror_get_stats(ctx_tgt, &ms);
                        SLT_INF(*slot, "kv-host-mirror restore: device_bytes=%llu device_frags=%llu fallback_bytes=%llu\n",
                                (unsigned long long) ms.restore_device_bytes, (unsigned long long) ms.restore_device_frags,
                                (unsigned long long) ms.restore_fallback_bytes);
                    }
                    if (nread == 0) {
                        slot->prompt.clear(); // KV may already been invalidated?
                        slot->content_changed();
                        send_error(task, "Unable to restore slot, no available space in KV cache or invalid slot save file", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    tokens.resize(token_count);
                    slot->prompt.clear();
                    slot->prompt.tokens.insert(tokens);
                    slot->content_changed();
                    // [KPF-11] provenance of the file's cells is unknown (it may come from a shifted slot)
                    slot->kv_altered = true;

                    // nread is the end offset of the llama state payload within the file
                    const size_t nread_ckpt = load_slot_checkpoints(filepath, nread, *slot);
                    const size_t nread_dft  = load_slot_draft(filepath, nread + nread_ckpt, *slot);

                    const int64_t t_end = ggml_time_us();
                    const double t_restore_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = false;
                    res->n_tokens = token_count;
                    res->n_bytes  = nread + nread_ckpt + nread_dft;
                    res->t_ms     = t_restore_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_ERASE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    // Gate on slot content, consistent with save/restore.
                    if (!check_slot_no_media(*slot, task.id)) {
                        break;
                    }
                    if (slot->is_processing()) {
                        // F6 (ported from v5 55fa088e8 + ffcb1baf4): force-release a processing
                        // slot for erase instead of deferring, so an external timeout manager can
                        // cancel in-flight inference nobody is reading. Notify the original
                        // request's HTTP handler so it doesn't block forever (capture its task id
                        // before release() clears slot->task), then fall through to clear the KV.
                        SLT_WRN(*slot, "force-releasing processing slot for erase, id_task = %d\n", task.id);
                        if (slot->task) {
                            const int orig_task_id = slot->task->id;
                            slot->release();
                            send_error(orig_task_id, "Slot erased while processing (external timeout)");
                        } else {
                            slot->release();
                        }
                    }

                    // Erase token cache
                    const size_t n_erased = slot->prompt.tokens.size();

                    slot->prompt_clear();
                    llama_kv_compress_gatesight_invalidate(ctx_tgt, id_slot); // never mix stale GDN capture

                    auto res = std::make_unique<server_task_result_slot_erase>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->n_erased = n_erased;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_COMPACT:
                {
                    // Expected Attention KV cache compression (forward-ported from v5 894e048e3).
                    // The scorer reads raw KV tensor data without locks and evicts low-importance
                    // entries in-place via llama_memory_seq_rm. THREAD SAFETY: the slot MUST be
                    // idle (not processing inference) to avoid concurrent read/write on KV buffers.
                    // We defer (like SLOT_SAVE/RESTORE) if the slot is busy — never force-release,
                    // because EA must observe a quiescent KV cache.
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (!check_slot_no_media(*slot, task.id)) {
                        break;
                    }
                    if (slot->is_processing()) {
                        // defer until the slot is idle, so EA reads a quiescent KV cache
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (task.slot_action.selector == "photon_pool") {
                        const llama_kv_photon_params & pp = task.slot_action.photon;
                        llama_kv_photon_result pr;
                        std::string err;
                        const int n_freed = llama_kv_compress_photon_pool(ctx_tgt, id_slot, pp, &pr, &err);
                        if (n_freed < 0) {
                            send_error(task, "photon_pool: " + err, ERROR_TYPE_INVALID_REQUEST);
                            break;
                        }
                        // positions (hence the slot prompt) are unchanged, but the cells are no longer a valid fork source
                        slot->kv_altered = true;
                        slot->content_changed();

                        auto res = std::make_unique<server_task_result_slot_compact>();
                        res->id            = task.id;
                        res->id_slot       = id_slot;
                        res->n_evicted     = n_freed;
                        res->keep_ratio    = (float) pr.n_after/pr.n_before;
                        res->pos_max_after = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), id_slot);
                        res->scorer        = "photon_pool";
                        res->n_beta_set    = pp.rung == LLAMA_KV_PHOTON_C0 ? 0 : pr.n_pooled;
                        res->photon        = json {
                            { "rung",             "C" + std::to_string((int) pp.rung) },
                            { "n_before",         pr.n_before },
                            { "n_after",          pr.n_after },
                            { "n_exact",          pr.n_exact },
                            { "n_landmarks",      pr.n_landmarks },
                            { "n_protected",      pr.n_protected },
                            { "n_pooled_cells",   pr.n_pooled },
                            { "n_merged_cells",   pr.n_merged },
                        };
                        queue_results.send(std::move(res));
                        break;
                    }

                    llama_kv_compress_params ea_params = make_server_expected_attention_params(task);
                    const bool gatesight = task.slot_action.selector == "gatesight";
                    double gatesight_ms = -1.0;
                    if (gatesight) {
                        // KVC-GATESIGHT-FUSED-EXTRACT-1: score captured GDN features -> keep list (same path as keep_positions)
                        if (!llama_kv_compress_gatesight_keep(ctx_tgt, id_slot, task.slot_action.keep_ratio,
                                task.slot_action.keep_first, 8, ea_params.keep_positions, &gatesight_ms)) {
                            send_error(task, "gatesight: capture unavailable/incomplete (set LLAMA_GATESIGHT_MODEL and prefill the slot in this process)", ERROR_TYPE_INVALID_REQUEST);
                            break;
                        }
                    }

                    std::vector<llama_pos> kept;
                    if (ea_params.compact_positions) {
                        const char * why = llama_kv_compress_compact_unsupported(ctx_tgt);
                        if (!why && ctx_dft) {
                            why = "not supported with a draft context";
                        }
                        const llama_pos n_pos = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), id_slot) + 1;
                        if (!why && n_pos <= 0) {
                            why = "slot is empty";
                        }
                        // the last sampled token may not be decoded yet, so the prompt can be longer than the KV
                        if (!why && (n_pos > slot->prompt.n_tokens() || slot->prompt.tokens.pos_next() != slot->prompt.n_tokens())) {
                            why = "slot prompt does not match the KV positions";
                        }
                        if (why) {
                            send_error(task, std::string("compact_positions: ") + why, ERROR_TYPE_INVALID_REQUEST);
                            break;
                        }
                    }

                    slot->swa_cold_prefix.clear();
                    int n_evicted   = 0;
                    int n_beta_set  = 0;
                    const bool l4   = task.slot_action.selector == "uniform_l4";
                    if (l4) {
                        // Attention Matching L4 lower bound: uniform subsample + constant beta (no refit)
                        n_evicted = llama_kv_compress_uniform_l4(ctx_tgt, id_slot, task.slot_action.keep_ratio,
                                task.slot_action.keep_first, task.slot_action.keep_last, task.slot_action.beta, &n_beta_set);
                    } else {
                        n_evicted = ea_params.compact_positions
                            ? llama_kv_compress_evict_compact(ctx_tgt, id_slot, ea_params, task.slot_action.keep_recent, &kept)
                            : llama_kv_compress_evict(ctx_tgt, id_slot, ea_params);
                    }
                    if (n_evicted < 0) {
                        send_error(task, l4 ? "Attention Matching L4 compaction failed" : "Expected Attention compression failed", ERROR_TYPE_SERVER);
                        break;
                    }

                    if (gatesight && ea_params.compact_positions) {
                        llama_kv_compress_gatesight_invalidate(ctx_tgt, id_slot); // positions renumbered
                    }

                    if (n_evicted > 0) {
                        // [KPF-11] holes in the cells: this slot is no longer a valid fork source
                        if (server_slot * sl = get_slot_by_id(id_slot)) {
                            sl->kv_altered = true;
                            sl->content_changed();
                        }
                    }

                    if (ea_params.compact_positions) {
                        // rewrite the prompt so that token index == KV position (as context shift does)
                        llama_tokens new_tokens;
                        new_tokens.reserve(kept.size());
                        for (const llama_pos p : kept) {
                            new_tokens.push_back(slot->prompt.tokens[p]);
                        }
                        const bool approx = slot->prompt.approx;
                        const int32_t approx_from = approx ? (int32_t) (std::lower_bound(kept.begin(), kept.end(), slot->prompt.approx_from) - kept.begin()) : -1;

                        slot->prompt.clear(); // also drops the checkpoints, which hold pre-compaction positions
                        slot->prompt.tokens.insert(new_tokens);
                        slot->prompt.approx      = approx;
                        slot->prompt.approx_from = approx_from;
                        slot->kv_altered = true;
                        slot->content_changed();
                    }

                    const llama_pos new_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), id_slot);

                    auto res = std::make_unique<server_task_result_slot_compact>();
                    res->id            = task.id;
                    res->id_slot       = id_slot;
                    res->n_evicted     = n_evicted;
                    res->keep_ratio    = task.slot_action.keep_ratio;
                    res->pos_max_after = new_pos_max;
                    res->compact_positions = ea_params.compact_positions;
                    res->logical_context_reclaimed = ea_params.compact_positions && n_evicted > 0;
                    res->kept_positions = std::move(kept);
                    res->scorer        = l4 ? "am_l4_uniform" : gatesight ? "gatesight" : "expected_attention";
                    res->gatesight_score_ms = gatesight_ms;
                    res->beta          = l4 ? task.slot_action.beta : 0.0f;
                    res->n_beta_set    = n_beta_set;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_MOBIUS_DECIDE:
                try {
                    if (!mobius) {
                        throw std::invalid_argument("Expected a mobius-flash model with 255 codes");
                    }
                    auto res = std::make_unique<server_task_result_mobius>();
                    res->id = task.id;
                    res->data = server_mobius_decide(ctx_tgt, params_base.lora_adapters, task.mobius_request);
                    queue_results.send(std::move(res));
                } catch (const json::exception & e) {
                    send_error(task, e.what(), ERROR_TYPE_INVALID_REQUEST);
                } catch (const std::invalid_argument & e) {
                    send_error(task, e.what(), ERROR_TYPE_INVALID_REQUEST);
                } catch (const std::exception & e) {
                    send_error(task, e.what(), ERROR_TYPE_SERVER);
                }
                break;
            case SERVER_TASK_TYPE_GET_LORA:
                {
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    auto & loras = params_base.lora_adapters;
                    auto res = std::make_unique<server_task_result_get_lora>();
                    res->id = task.id;
                    for (size_t i = 0; i < loras.size(); ++i) {
                        auto & lora = loras[i];
                        std::string alora_invocation_string = "";
                        const uint64_t n_alora_tokens = llama_adapter_get_alora_n_invocation_tokens(lora.ptr);
                        llama_tokens alora_invocation_tokens;
                        if (n_alora_tokens) {
                            const llama_token * alora_tokens = llama_adapter_get_alora_invocation_tokens(lora.ptr);
                            for (uint64_t j = 0; j < n_alora_tokens; ++j) {
                                alora_invocation_string += common_token_to_piece(vocab, alora_tokens[j]);
                                alora_invocation_tokens.push_back(alora_tokens[j]);
                            }
                        }
                        res->loras.push_back(server_task_result_get_lora::lora{
                            lora,
                            alora_invocation_string,
                            alora_invocation_tokens,
                        });
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SET_LORA:
                {
                    auto new_loras = construct_lora_list(task.set_lora);
                    // logging
                    for (size_t i = 0; i < new_loras.size(); ++i) {
                        SRV_TRC("set lora adapter idx=%zu scale=%f\n", i, new_loras[i].scale);
                    }
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    params_base.lora_adapters = new_loras;
                    auto res = std::make_unique<server_task_result_apply_lora>();
                    res->id = task.id;
                    queue_results.send(std::move(res));
                } break;
        }
    }

    void iterate(std::vector<server_slot> & slots, std::function<void(server_slot &)> callback) {
        for (auto & slot : slots) {
            try {
                callback(slot);
            } catch (const std::exception & e) {
                SLT_ERR(slot, "got exception: %s\n", e.what());
                send_error(slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                slot.release();
            }
        }
    }

    void iterate(std::vector<server_slot *> & slots, std::function<void(server_slot &)> callback) {
        for (auto & slot : slots) {
            try {
                callback(*slot);
            } catch (const std::exception & e) {
                SLT_ERR(*slot, "got exception: %s\n", e.what());
                send_error(*slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                slot->release();
            }
        }
    }

    void abort_all_slots(const std::string & reason) {
        for (auto & slot : slots) {
            if (slot.is_processing()) {
                send_error(slot, reason, ERROR_TYPE_SERVER);
                slot.release();
            }
        }
    }

    // @ngxson : for debugging only
    int64_t t_pre_decode  = 0;
    int64_t t_decode      = 0;
    int64_t t_post_decode = 0;
    int64_t t_sampl       = 0;
    int64_t n_pre_decode  = 0;
    int64_t n_decode      = 0;
    int64_t n_post_decode = 0;
    int64_t n_sampl       = 0;

    // GPU-ZOS-2 sub-timers of the speculative post_decode/decode work. They accumulate only under DEBUG_TIMINGS
    // (scoped_timer is a no-op otherwise); the greedy-fast row counts accumulate whenever greedy-fast runs.
    int64_t t_zos2_verify      = 0; // verification sampling (chain or greedy-fast), per slot-round
    int64_t n_zos2_verify      = 0;
    int64_t t_zos2_clone       = 0; // common_sampler_clone (smpl_save), per slot-round
    int64_t n_zos2_clone       = 0;
    int64_t t_zos2_rollback    = 0; // common_context_seq_rm on ctx_tgt and ctx_dft, per slot-round
    int64_t n_zos2_rollback    = 0;
    int64_t t_zos2_emit        = 0; // token_to_piece + process_token loop, per slot-round
    int64_t n_zos2_emit        = 0;
    int64_t t_zos2_process     = 0; // common_speculative_process inline in decode(), per sub-batch
    int64_t n_zos2_process     = 0;
    int64_t t_zos2_process_wrk = 0; // common_speculative_process on the overlap-process worker, per step
    int64_t n_zos2_process_wrk = 0;
    int64_t t_zos2_join_wait   = 0; // main thread blocked in the worker join, per step
    int64_t n_zos2_join_wait   = 0;
    int64_t n_zos2_gf_fast     = 0; // greedy-fast rows taken by the fast path
    int64_t n_zos2_gf_fallback = 0; // greedy-fast rows routed to the chain (C2a fallback: tie, NaN, ineligible, ...)

    // decode-aware prefill budget (--prefill-budget-decoding / --prefill-budget-target-ms)
    // while any slot is generating, every server iteration carries the decode/verify rows plus a chunk of
    // a neighbour's prompt; the chunk's cost grows with the occupied KV cells, so a full n_batch chunk can
    // stall every decoding slot for seconds per step. the budget caps the prompt tokens per iteration in
    // that case only; with no slot generating, prompts still fill n_batch.
    server_prefill_budget_state pb;

    struct prefill_budget_iter {
        int32_t n_decode_rows = 0; // batch rows from generating slots (sampled + drafted tokens)
        int32_t n_generating  = 0; // slots in SLOT_STATE_GENERATING
        int32_t n_prompt      = 0; // prompt tokens added this iteration
        int32_t n_prefilling  = 0; // slots that added prompt tokens this iteration
        int32_t budget        = 0; // prompt-token budget applied this iteration (0 = none, n_batch)
    } pb_iter;

    int32_t prefill_budget_get(int32_t n_batch) const {
        return pb.compute_budget(n_batch, pb_iter.n_generating, params_base.prefill_budget_decoding,
                                 params_base.prefill_budget_target_ms);
    }

    void prefill_budget_on_iter(int64_t t_iter_us) {
        const auto & it = pb_iter;
        const double t_ms = t_iter_us / 1e3;
        pb.on_iter(t_ms, it.n_decode_rows, it.n_generating, it.n_prompt);
        if (it.n_prompt <= 0) {
            return;
        }

        // KV depth: positions held, summed over every slot (idle slots included). pos_max + 1, not
        // pos_max - pos_min + 1: hybrid (recurrent) and SWA memories report a pos_min near pos_max, while the
        // full-attention cells of the sequence still span [0, pos_max]
        int64_t n_kv_pos = 0;
        for (const auto & slot : slots) {
            const auto p1 = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);
            if (p1 >= 0) {
                n_kv_pos += p1 + 1;
            }
        }

        SRV_INF("prefill-budget: iter %" PRIu64 ": decode_rows = %d (slots %d), prompt = %d (slots %d), budget = %d, "
                "t_iter = %.1f ms, kv_pos = %" PRId64 ", ms/tok = %.3f, decode_ms = %.1f\n",
                pb.pb_n_iter, it.n_decode_rows, it.n_generating, it.n_prompt, it.n_prefilling, it.budget,
                t_ms, n_kv_pos, pb.pb_ms_per_tok, pb.pb_decode_ms);
    }

// #define DEBUG_TIMINGS
// GPU-ZOS-1a: or configure with -DLLAMA_SERVER_DEBUG_TIMINGS=ON (tools/server/CMakeLists.txt, default OFF), which defines
// DEBUG_TIMINGS for the server-context target only; every other target and the ggml/llama libraries are compiled as without it.
#ifdef DEBUG_TIMINGS
    struct scoped_timer {
        int64_t & t;
        int64_t & n;
        int64_t t_start;
        scoped_timer(int64_t & t_, int64_t & n_) : t(t_), n(n_) {
            t_start = ggml_time_us();
        }
        ~scoped_timer() {
            t += ggml_time_us() - t_start;
            n++;
        }
    };
#else
    struct scoped_timer {
        scoped_timer(int64_t &, int64_t &) {}
        ~scoped_timer() {}
    };
#endif

    int64_t n_rs_rebuild = 0;

    // Rebuild the target memory of the sequences whose partial rollback was refused. Runs where no slot still needs
    // the logits of the last decode, because the decodes below overwrite them. Refusals are rare but legitimate:
    // the snapshots may be gone (see llama_memory_recurrent::seq_rm), and the recurrent state cannot be recomputed
    // from anything but the tokens.
    void rs_rebuild_slots() {
        for (auto & slot : slots) {
            if (!slot.rs_rebuild) {
                continue;
            }
            slot.rs_rebuild = false;

            // the slot finished in the same round: nothing to continue, but the cached tokens must not outlive the memory
            if (slot.state != SLOT_STATE_GENERATING) {
                slot.prompt.tokens.keep_first(0);
                continue;
            }

            const auto fail = [&](const std::string & why) {
                SLT_ERR(slot, "%s\n", why.c_str());
                slot.prompt.tokens.keep_first(0);
                send_error(slot, why, ERROR_TYPE_SERVER);
                slot.release();
            };

            if (slot.prompt.tokens.has_mtmd) {
                fail("recurrent rollback refused and the state cannot be rebuilt for a prompt with media");
                continue;
            }

            const llama_tokens tokens = slot.prompt.tokens.get_text_tokens();
            if (slot.prompt.tokens.pos_next() != (llama_pos) tokens.size()) {
                fail("recurrent rollback refused and the token positions do not allow a rebuild");
                continue;
            }

            const int32_t n_batch_rebuild = llama_n_batch(ctx_tgt);
            llama_batch   b               = llama_batch_init(n_batch_rebuild, 0, 1);
            bool          ok              = true;
            for (size_t i = 0; ok && i < tokens.size(); ) {
                common_batch_clear(b);
                for (; i < tokens.size() && b.n_tokens < n_batch_rebuild; ++i) {
                    common_batch_add(b, tokens[i], (llama_pos) i, { slot.id }, false);
                }
                ok = llama_decode(ctx_tgt, b) == 0;
            }
            llama_batch_free(b);

            if (!ok) {
                common_context_seq_rm(ctx_tgt, slot.id, -1, -1);
                fail("failed to rebuild the recurrent state after a refused rollback");
                continue;
            }

            n_rs_rebuild++;
            SLT_WRN(slot, "rebuilt the target state from %zu tokens after a refused rollback (total rebuilds = %" PRId64 ")\n",
                    tokens.size(), n_rs_rebuild);
        }
    }

    void update_slots() {
#ifdef LLAMA_LB7_PROBES
        lb7p_t_iter_us = ggml_time_us();
#endif
#ifdef DEBUG_TIMINGS
        static int64_t t_prev = 0;
        int64_t t_start = ggml_time_us();
        if (t_start - t_prev > 5 * 1000 * 1000) { // every 5 seconds
            t_prev = t_start;
            SRV_INF("n_pre_decode      = %" PRId64 "\n", n_pre_decode);
            SRV_INF("avg t_pre_decode  = %f ms\n", (double) t_pre_decode / n_pre_decode / 1000.0);
            SRV_INF("avg t_decode      = %f ms\n", (double) t_decode / n_decode / 1000.0);
            SRV_INF("avg t_post_decode = %f ms\n", (double) t_post_decode / n_post_decode / 1000.0);
            SRV_INF("avg t_sampl       = %f ms\n", (double) t_sampl / n_sampl / 1000.0);

            // GPU-ZOS-1a: the averages above are cumulative since process start (warmup, prefill and every arm mixed in).
            // One machine-readable line with the RAW running sums and counts, the wall clock and the number of generating
            // slots, so a reader can take deltas between two lines that bracket a steady decode window.
            int n_slots_gen = 0;
            for (const auto & slot : slots) {
                if (slot.state == SLOT_STATE_GENERATING) {
                    n_slots_gen++;
                }
            }
            const int64_t t_wall_us = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count();
            SRV_INF("debug-timings: wall_us=%" PRId64 " slots_gen=%d"
                    " n_pre_decode=%" PRId64 " t_pre_decode_us=%" PRId64
                    " n_decode=%" PRId64 " t_decode_us=%" PRId64
                    " n_post_decode=%" PRId64 " t_post_decode_us=%" PRId64
                    " n_sampl=%" PRId64 " t_sampl_us=%" PRId64
                    // GPU-ZOS-2.1: sub-timers appended after the 1a fields, same raw sum/count convention
                    " n_verify=%" PRId64 " t_verify_us=%" PRId64
                    " n_clone=%" PRId64 " t_clone_us=%" PRId64
                    " n_rollback=%" PRId64 " t_rollback_us=%" PRId64
                    " n_emit=%" PRId64 " t_emit_us=%" PRId64
                    " n_process=%" PRId64 " t_process_us=%" PRId64
                    " n_process_wrk=%" PRId64 " t_process_wrk_us=%" PRId64
                    " n_join_wait=%" PRId64 " t_join_wait_us=%" PRId64
                    " n_gf_fast=%" PRId64 " n_gf_fallback=%" PRId64 "\n",
                    t_wall_us, n_slots_gen,
                    n_pre_decode, t_pre_decode, n_decode, t_decode, n_post_decode, t_post_decode, n_sampl, t_sampl,
                    n_zos2_verify, t_zos2_verify, n_zos2_clone, t_zos2_clone, n_zos2_rollback, t_zos2_rollback,
                    n_zos2_emit, t_zos2_emit, n_zos2_process, t_zos2_process, n_zos2_process_wrk, t_zos2_process_wrk,
                    n_zos2_join_wait, t_zos2_join_wait, n_zos2_gf_fast, n_zos2_gf_fallback);
        }
#endif

        // check if all slots are idle
        {
            bool all_idle = true;

            for (auto & slot : slots) {
                if (slot.is_processing()) {
                    all_idle = false;
                    break;
                }
            }

            if (all_idle) {
                SRV_TRC("%s", "all slots are idle\n");
                return; // skip further processing

            } else {
                SRV_DBG("%s", "posting NEXT_RESPONSE\n");

                server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
                task.id = queue_tasks.get_new_id();
                queue_tasks.post(std::move(task));
            }
        }

        try {
            scoped_timer t(t_pre_decode, n_pre_decode);
            pre_decode();
            batch.render();
        } catch (const std::exception & e) {
            SRV_ERR("pre_decode() failed: %s\n", e.what());
            abort_all_slots("pre_decode() failed: " + std::string(e.what()));
        }

        GGML_ASSERT(batch.slot_batched || batch.size() == 0);

        if (batch.slot_batched) {
            auto & slot_batched      = batch.slot_batched;
            auto & alora_scale       = batch.alora_scale;
            auto & alora_disabled_id = batch.alora_disabled_id;

            // TODO @ngxson : alora handling is too messy, need to refactor it to be more clear and maintainable
            // apply lora, only need to do it once per batch
            common_set_adapter_lora(ctx_tgt, slot_batched->lora);

            // if the lora is temporarily disabled for an alora, re-enable it
            // for next time
            if (alora_scale > 0.0f) {
                SRV_DBG("re-enabling alora with scale %f\n", alora_scale);
                slot_batched->lora[alora_disabled_id].scale = alora_scale;
            }

            llama_set_embeddings(ctx_tgt, slot_batched->need_embd());
        }

        llama_batch batch_view;
        int32_t off_next = 0;
        int32_t n_batch = llama_n_batch(ctx_tgt);
        const int64_t t_iter_start = ggml_time_us();
        for (int32_t off = 0; off < batch.size(); off = off_next) {
            const int32_t n_tokens = std::min(n_batch, batch.size() - off);
            try {
                scoped_timer t(t_decode, n_decode);
                // TODO @ngxson : maybe handle n_batch == 1 here instead of inside decode()

                batch_view = batch.get_view(off, n_tokens);
                bool ok = decode(n_batch, off, batch_view);
#ifdef DEBUG_TIMINGS
                llama_synchronize(ctx_tgt);
#endif

                if (ok) {
                    // move the head of the batch forward with the number of tokens we just processed
                    off_next = off + n_tokens;

                    // on successful decode, restore the original batch size
                    n_batch = llama_n_batch(ctx_tgt);
                } else {
                    // try again with the updated n_batch
                    continue;
                }
            } catch (const std::exception & e) {
                SRV_ERR("decode() failed: %s\n", e.what());
                abort_all_slots("decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }

            try {
                scoped_timer t(t_post_decode, n_post_decode);
                post_decode(n_tokens, off, batch_view);
            } catch (const std::exception & e) {
                SRV_ERR("post_decode() failed: %s\n", e.what());
                abort_all_slots("post_decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }
        }

        // GPU-ZOS-2 C3: belt and braces -- never leave update_slots with a worker job in flight
        if (zos2.overlap_process && zos2_worker.in_flight) {
            int64_t t_unused = 0;
            if (!zos2_worker.join(t_unused)) {
                SRV_ERR("%s", "GPU-ZOS-2: speculative process job failed (joined at the end of update_slots)\n");
            }
        }

        rs_rebuild_slots();

        prefill_budget_on_iter(ggml_time_us() - t_iter_start);
    }

    bool use_serial_speculative_verify(const server_slot & slot) const {
        // INF-77 DS41-C1: the one opt-out. Forces the batched verification path at temp <= 0, which
        // is exactly the path temp > 0 already takes -- so rollback, checkpointing and acceptance are
        // unchanged and only the exactness guarantee is surrendered. Checked FIRST so it also overrides
        // an explicit LLAMA_SPEC_EXACT=serial; the two are mutually exclusive by construction (one env
        // var, one value), and this ordering makes that explicit rather than order-dependent.
        if (spec_exact == SPEC_EXACT_BATCHED_UNSAFE) {
            return false;
        }

        // INF-70 E2a: LLAMA_SPEC_EXACT=serial opens the serial path to every drafter at temp 0. It never
        // decodes a rejected token, so it needs no rollback and works on every seq_rm type.
        if (spec_exact == SPEC_EXACT_SERIAL && slot.sampling_temp() <= 0.0f) {
            return true;
        }

        if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
                slot.sampling_temp() > 0.0f) {
            return false;
        }

        // Inkling-2 DSpark verifies in batches using 48-visit short-conv + KV rollback
        // (n_rs_seq snapshots); LLAMA_SPEC_EXACT=serial above still forces serial if requested.
        if (ctx_dft && llama_model_dspark_is_inkling2(llama_get_model(ctx_dft))) {
            return false;
        }

        return std::find(
                params_base.speculative.types.begin(),
                params_base.speculative.types.end(),
                COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) != params_base.speculative.types.end();
    }

    void pre_decode() {
        // apply context-shift if needed
        // TODO: simplify and improve
        iterate(slots, [&](server_slot & slot) {
            if (slot.state == SLOT_STATE_GENERATING && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
                if (!params_base.ctx_shift) {
                    // this check is redundant (for good)
                    // we should never get here, because generation should already stopped in process_token()
                    send_error(slot, "context shift is disabled", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                if (mctx) {
                    // we should never reach this because params_base.ctx_shift is automatically disabled if mmproj is loaded
                    // we don't support ctx_shift because an image chunk may contains multiple tokens
                    GGML_ABORT("not supported by multimodal");
                }

                if (slot.task->is_parent() || slot.task->is_child()) {
                    send_error(slot, "context shift cannot be used for shared prompt", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                slot.swa_cold_prefix.clear();
                // Shift context
                int n_keep = slot.task->params.n_keep < 0 ? slot.task->n_tokens() : slot.task->params.n_keep;

                if (add_bos_token) {
                    n_keep += 1;
                }

                if (slot.task->params.kv_streaming_sink > 0) {
                    n_keep = std::max(n_keep, slot.task->params.kv_streaming_sink);
                }

                n_keep = std::min(slot.n_ctx - 4, n_keep);

                const int n_left    = slot.prompt.n_tokens() - n_keep;
                int       n_discard = slot.task->params.n_discard ? slot.task->params.n_discard : (n_left / 2);

                if (slot.task->params.kv_streaming_window > 0 && n_left > 1) {
                    const int n_window = std::min(slot.task->params.kv_streaming_window, n_left - 1);
                    n_discard = n_left - n_window;
                }

                // ref: https://github.com/ggml-org/llama.cpp/pull/24786
                n_discard = std::clamp(n_discard, 0, std::max(0, n_left - 1));

                if (slot.task->params.kv_streaming_sink > 0 || slot.task->params.kv_streaming_window > 0) {
                    SLT_WRN(slot,
                            "slot context shift (streaming), n_keep = %d, n_left = %d, n_discard = %d, kv_streaming_sink = %d, kv_streaming_window = %d\n",
                            n_keep, n_left, n_discard, slot.task->params.kv_streaming_sink, slot.task->params.kv_streaming_window);
                } else {
                    SLT_WRN(slot, "slot context shift, n_keep = %d, n_left = %d, n_discard = %d\n", n_keep, n_left, n_discard);
                }

                common_context_seq_rm (ctx_tgt, slot.id, n_keep            , n_keep + n_discard);
                common_context_seq_add(ctx_tgt, slot.id, n_keep + n_discard, slot.prompt.n_tokens(), -n_discard);

                if (ctx_dft) {
                    common_context_seq_rm (ctx_dft, slot.id, n_keep            , n_keep + n_discard);
                    common_context_seq_add(ctx_dft, slot.id, n_keep + n_discard, slot.prompt.tokens.pos_next(), -n_discard);
                }

                // add generated tokens to cache
                // ref: https://github.com/ggml-org/llama.cpp/pull/16818#discussion_r2473269481
                {
                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                    llama_tokens new_tokens = slot.prompt.tokens.get_tokens(); // copy
                    for (size_t i = n_keep + n_discard; i < new_tokens.size(); i++) {
                        new_tokens[i - n_discard] = new_tokens[i];
                    }

                    new_tokens.resize(slot.prompt.tokens.size() - n_discard);

                    slot.prompt.clear();
                    slot.prompt.tokens.insert(new_tokens);
                }

                slot.truncated  = true;
                slot.kv_altered = true;
                slot.content_changed();
            }
        });

        // start populating the batch for this iteration
        // normally done at the end of the previous iteration; catches the paths that return early
        rs_rebuild_slots();

        batch.clear();
        pb_iter = {};

        // track if given slot can be batched with slots already in the batch
        auto & slot_batched = batch.slot_batched;

        std::vector<server_slot *> generating;
        std::vector<server_slot *> drafting;

        // determine which slots are generating and drafting
        iterate(slots, [&](server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING) {
                return;
            }

            if (slot.smpl) {
                slot.temp_round = common_sampler_get_temp(slot.smpl.get());
            }
            if (slot.stopharm && slot.spec_draft.empty()) {
                slot.stopharm->serial = use_serial_speculative_verify(slot);
                slot.stopharm->tree_main.clear();
            }

            // check if we can batch this slot with the previous one
            if (!slot_batched) {
                slot_batched = &slot;
            } else if (!slot_batched->can_batch_with(slot)) {
                return;
            }

            generating.push_back(&slot);

            if (spec) {
                common_speculative_get_draft_params(spec.get(), slot.id).drafting = false;

                const bool use_ckpt_tgt = ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
                const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

                const int n_draft_max = slot.get_n_draft_max();
                const int n_draft_max_ngram = slot.get_n_draft_max(true);

                if (n_draft_max > 0) {
                    GGML_ASSERT(slot.can_speculate());

                    if (!slot.spec_draft.empty()) {
                        // we have a previous (partial) draft to reuse
                        if (use_ckpt_tgt) {
                            GGML_ASSERT(!slot.spec_ckpt.empty());
                        }
                    } else {
                        GGML_ASSERT(slot.spec_i_batch.empty());

                        slot.spec_ckpt.update_pos(
                                slot.prompt.n_tokens(),
                                llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id),
                                llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id));

                        if (use_ckpt_dft) {
                            slot.spec_ckpt.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                        }

                        if (common_spec_reuse_checkpoint_buf()) {
                            slot.prompt.tokens.get_text_tokens(slot.spec_prompt); // OPT-202: reuse capacity
                        } else {
                            slot.spec_prompt = slot.prompt.tokens.get_text_tokens();
                        }

                        common_speculative_get_draft_params(spec.get(), slot.id) = {
                            /* .drafting = */ true,
                            /* .n_max    = */ n_draft_max,
                            /* .n_max_ngram_mod = */ n_draft_max_ngram > 0 ? n_draft_max_ngram : -1,
                            /* .n_past   = */ slot.prompt.n_tokens(),
                            /* .id_last  = */ slot.sampled,
                            /* .prompt   = */ &slot.spec_prompt,
                            /* .result   = */ &slot.spec_draft,
                            /* .dists    = */ &slot.spec_dists,
                            /* .result_p = */ spec_conf_budget > 0 ? &slot.spec_draft_p : nullptr,
                            /* .temperature = */ slot.sampling_temp(),
                            /* .seed     = */ common_sampler_get_seed(slot.smpl.get()),
                        };

                        slot.spec_draft_p.clear();

                        // AK-DTREE-1: tree width of this round (0 = chain)
                        slot.spec_tree_alts.clear();
                        slot.spec_tree_arm     = -1;
                        slot.t_spec_tree_round = ggml_time_us();
                        const int32_t tree_nodes = spec_tree_nodes_for(slot);
                        slot.spec_tree_cols = tree_nodes;
                        if (tree_nodes > 0) {
                            auto & dp = common_speculative_get_draft_params(spec.get(), slot.id);
                            dp.tree_nodes = tree_nodes;
                            dp.tree_alts  = &slot.spec_tree_alts;
                        }

                        drafting.push_back(&slot);
                    }
                }
            }
        });

        // generate the actual drafts (if any)
        {
            common_speculative_draft(spec.get());
        }

        // SPEC-CONF.1: cross-slot cumulative-confidence budget cut (chain drafts only), before stats/ckpt/batch
        if (spec_conf_budget > 0) {
            std::vector<server_slot *> elig;
            std::vector<const std::vector<float> *> probs;
            std::vector<int32_t> ids;
            for (server_slot * sp : drafting) {
                server_slot & slot = *sp;
                common_speculative_get_draft_params(spec.get(), slot.id).result_p = nullptr;
                if (slot.spec_tree_alts.empty() && !use_serial_speculative_verify(slot) &&
                        !slot.spec_draft.empty() && slot.spec_draft_p.size() == slot.spec_draft.size()) {
                    elig.push_back(&slot);
                    probs.push_back(&slot.spec_draft_p);
                    ids.push_back(slot.id);
                }
            }
            const std::vector<size_t> keep = common_speculative_conf_budget_cut(probs, ids, spec_conf_budget);
            for (size_t s = 0; s < elig.size(); ++s) {
                server_slot & slot = *elig[s];
                if (keep[s] < slot.spec_draft.size()) {
                    slot.spec_draft.resize(keep[s]);
                    slot.spec_draft_p.resize(keep[s]);
                    if (slot.spec_dists.size() > keep[s]) {
                        slot.spec_dists.erase(slot.spec_dists.begin() + keep[s], slot.spec_dists.end()); // keep rejection-sampling dists aligned
                    }
                }
            }
        }

        // make checkpoints if needed
        iterate(drafting, [&](server_slot & slot) {
            auto & draft = slot.spec_draft;
            auto & ckpt  = slot.spec_ckpt;

            // OPT-282: clamp the draft to the recurrent rollback depth so no full checkpoint is needed
            if (server_spec_clamp_draft_rs_enabled() && !draft.empty() && !use_serial_speculative_verify(slot)) {
                const size_t n_keep = server_spec_clamp_draft_rs_len(true,
                        ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS, llama_n_rs_seq(ctx_tgt), draft.size());
                if (n_keep < draft.size()) {
                    if (slot.spec_dists.size() == draft.size()) {
                        slot.spec_dists.resize(n_keep);
                    }
                    draft.resize(n_keep);
                }
                const uint32_t n_rs_seq = llama_n_rs_seq(ctx_tgt);
                if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_rs_seq > 0) {
                    for (auto & alt : slot.spec_tree_alts) {
                        if (alt.size() > n_keep) {
                            alt.resize(n_keep);
                        }
                    }
                }
            }

            slot.n_draft_total += draft.size();
            slot.n_draft_nodes += (int64_t) draft.size();

            // AK-DTREE-1: alternatives follow the (possibly truncated) main draft's length; duplicates of the
            // main path after truncation are dropped
            {
                common_speculative_get_draft_params(spec.get(), slot.id).tree_alts = nullptr;
                std::vector<llama_tokens> keep;
                if (!draft.empty() && !use_serial_speculative_verify(slot) && common_dtree_policy() == 1) {
                    // DTREE-TREE-QUALITY greedy tree: alternatives keep their own length (a leaf may be deeper or
                    // shallower than the main chain); drop empties, prefixes of the main draft and duplicates.
                    // The paths mode verifies one sequence per path, so it keeps only as many as it has sequences.
                    const size_t cap = slot.spec_tree_batch ? slot.spec_tree_alts.size()
                                                            : (size_t) std::max(0, params_base.speculative.tree_seqs_per_slot() - 1);
                    for (auto & a : slot.spec_tree_alts) {
                        if (keep.size() >= cap) {
                            break;
                        }
                        const bool prefix = a.size() <= draft.size() && std::equal(a.begin(), a.end(), draft.begin());
                        if (!a.empty() && !prefix && std::find(keep.begin(), keep.end(), a) == keep.end()) {
                            keep.push_back(std::move(a));
                        }
                    }
                } else if (!draft.empty() && !use_serial_speculative_verify(slot)) {
                    for (auto & a : slot.spec_tree_alts) {
                        if (a.size() < draft.size()) {
                            continue;
                        }
                        a.resize(draft.size());
                        if (a != draft && std::find(keep.begin(), keep.end(), a) == keep.end()) {
                            keep.push_back(std::move(a));
                        }
                    }
                }
                slot.spec_tree_alts = std::move(keep);
            }

            // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
            const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

            if (ctx_dft) {
                if (use_ckpt_dft) {
                    GGML_ASSERT(ckpt.load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                }

                common_context_seq_rm(ctx_dft, slot.id, ckpt.pos_max + 1, -1);
            }

            if (!draft.empty()) {
                // Enforce can cut a winning tree path back to its anchor, even on a full match.
                size_t max_rollback = draft.size();
                if (slot.stopharm) {
                    for (const auto & alt : slot.spec_tree_alts) {
                        max_rollback = std::max(max_rollback, alt.size());
                    }
                }
                const bool use_ckpt_tgt = !use_serial_speculative_verify(slot) && (
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                   (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && max_rollback > llama_n_rs_seq(ctx_tgt)));

                // A target restore rewinds the anchor too. Keep the matching recurrent draft checkpoint.
                const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS &&
                    (max_rollback > llama_n_rs_seq(ctx_dft) || (slot.stopharm && use_ckpt_tgt));

                if (use_ckpt_tgt) {
                    //const int64_t t_start = ggml_time_us();

                    ckpt.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

                    //const int64_t t_total = ggml_time_us() - t_start;
                    //printf("checkpoint total: %f ms\n", t_total / 1000.0);

                    SLT_DBG(slot, "created speculative checkpoint (pos_min = %d, pos_max = %d, n_tokens = %d, size = %.3f MiB, draft = %.3f MiB)\n",
                            ckpt.pos_min, ckpt.pos_max, slot.prompt.n_tokens(),
                            (float) ckpt.size() / 1024 / 1024,
                            (float) ckpt.data_dft.size() / 1024 / 1024);
                }

                if (use_ckpt_dft) {
                    ckpt.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }
            }
        });

        // update the batch with the sampled/drafted tokens
        iterate(generating, [&](server_slot & slot) {
            slot.handle_last_sampled_token(batch, use_serial_speculative_verify(slot));
        });

        // process in chunks of params.n_batch
        int32_t n_batch  = llama_n_batch(ctx_tgt);
        int32_t n_ubatch = llama_n_ubatch(ctx_tgt);

        // decode-aware prefill budget: while any slot is generating, cap the prompt tokens this iteration
        pb_iter.n_decode_rows = batch.size();
        for (const auto & slot : slots) {
            pb_iter.n_generating += slot.state == SLOT_STATE_GENERATING ? 1 : 0;
        }
        pb_iter.budget = prefill_budget_get(n_batch);

        // --prefill-order srpf: visit the pending prompts shortest-remaining first, and cap the prompt tokens
        // per iteration while two or more prompts are pending (--prefill-contend-cap); off = slot-index order
        std::vector<server_slot *> prompt_order;
        if (params_base.prefill_order_srpf) {
            std::vector<server_prefill_order_entry> entries;
            entries.reserve(slots.size());
            for (size_t i = 0; i < slots.size(); i++) {
                const auto & slot = slots[i];
                server_prefill_order_entry e;
                e.idx     = (int32_t) i;
                e.pending = slot.task && (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED);
                if (e.pending) {
                    e.can_split   = slot.can_split();
                    e.n_remaining = slot.state == SLOT_STATE_STARTED
                        ? slot.task->n_tokens()
                        : slot.task->n_tokens() - slot.prompt.n_tokens();
                }
                entries.push_back(e);
            }
            for (const int32_t i : server_prefill_order_srpf(entries)) {
                prompt_order.push_back(&slots[i]);
            }
            pb_iter.budget = server_prefill_contend_budget(entries, pb_iter.budget, n_batch, params_base.prefill_contend_cap);
        }

        // batch.size() limit for adding prompt tokens (prompts that cannot be split still use n_batch)
        const int32_t n_prompt_limit = pb_iter.budget > 0 ? std::min(n_batch, pb_iter.n_decode_rows + pb_iter.budget) : n_batch;

        auto & alora_scale       = batch.alora_scale;
        auto & alora_disabled_id = batch.alora_disabled_id;

        // next, batch any pending prompts without exceeding n_batch
        if (params_base.cont_batching || batch.size() == 0) {
            bool add_ok = true; // false means the batch is full, skip remaining slots

            const auto fill_prompt = [&](server_slot & slot) {
                if (!add_ok || batch.size() >= n_prompt_limit) {
                    return; // batch is full (or the prefill budget is spent), skip remaining slots
                }

                if (!slot.is_processing()) {
                    return;
                }

                // check if we can batch this slot with the previous one
                if (slot_batched && !slot_batched->can_batch_with(slot)) {
                    return;
                }

                // check if this is a child slot
                if (slot.state == SLOT_STATE_WAIT_OTHER) {
                    SLT_DBG(slot, "%s", "waiting for parent slot to complete\n");
                    return;
                }

                // this slot still has a prompt to be processed
                if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED) {
                    const auto & input_tokens = slot.task->tokens;

                    // used to determine the number of tokens added to the batch for the current slot
                    const auto n_tokens_prev = batch.size();

                    // TODO: maybe move branch to outside of this loop in the future
                    if (slot.state == SLOT_STATE_STARTED) {
                        slot.t_start_process_prompt = ggml_time_us();
                        slot.t_start_generation = 0;

                        slot.state = SLOT_STATE_PROCESSING_PROMPT;

                        SLT_TRC(slot, "new prompt, n_ctx_slot = %d, n_keep = %d, task.n_tokens = %d\n",
                                slot.n_ctx, slot.task->params.n_keep, slot.task->n_tokens());
#ifdef LLAMA_LB7_PROBES
                        // UFH14-LB7.1 probe: update_slots admission of a launched task. since_launch_us = launch ->
                        // t_start_process_prompt (other tasks' work in between + earlier iterations); since_iter_us =
                        // time spent in this update_slots() iteration before the slot was admitted.
                        SRV_INF("lb7p: admit id_task=%d slot=%d t_us=%lld n_tokens=%d since_launch_us=%lld since_iter_us=%lld\n",
                                slot.task->id, slot.id, (long long) slot.t_start_process_prompt, slot.task->n_tokens(),
                                (long long) (slot.t_start_process_prompt - slot.lb7p_t_launch_us),
                                (long long) (slot.t_start_process_prompt - lb7p_t_iter_us));
#endif

                        // print prompt tokens (for debugging)
                        /*if (1) {
                            // first 16 tokens (avoid flooding logs)
                            for (int i = 0; i < std::min<int>(16, input_tokens.size()); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        } else {
                            // all
                            for (int i = 0; i < (int) input_tokens.size(); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        }*/

                        // keep track how many tokens we can reuse from the previous state
                        int n_past = 0;

                        // empty prompt passed -> release the slot and send empty response
                        if (input_tokens.empty()) {
                            SLT_WRN(slot, "%s", "empty prompt - releasing slot\n");

                            slot.print_timings();
                            send_final_response(slot);
                            slot.release();

                            return;
                        }

                        // TODO: support memory-less logits computation
                        if (slot.task->need_logits() && !llama_get_memory(ctx_tgt)) {
                            send_error(slot, "the current context does not logits computation. skipping", ERROR_TYPE_SERVER);
                            slot.release();
                            return;
                        }

                        if (!slot.can_split()) {
                            if (slot.task->n_tokens() > n_ubatch) {
                                send_error(slot,
                                           string_format(
                                               "input (%d tokens) is too large to process. increase the physical batch "
                                               "size (current batch size: %d)",
                                               slot.task->n_tokens(), n_ubatch),
                                           ERROR_TYPE_SERVER);
                                slot.release();
                                return;
                            }

                            if (slot.task->n_tokens() > slot.n_ctx) {
                                send_error(
                                    slot,
                                    string_format(
                                        "input (%d tokens) is larger than the max context size (%d tokens). skipping",
                                        slot.task->n_tokens(), slot.n_ctx),
                                    ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }
                        } else {
                            if (slot.task->n_tokens() >= slot.n_ctx) {
                                send_error(slot,
                                           string_format("request (%d tokens) exceeds the available context size (%d "
                                                         "tokens), try increasing it",
                                                         slot.task->n_tokens(), slot.n_ctx),
                                           ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }

                            int n_prefix = 0;
                            if (slot.task->params.cache_prompt) {
                                // reuse any previously computed tokens that are common with the new prompt
                                n_past = slot.prompt.tokens.get_common_prefix(input_tokens);

                                // chunk-KV: only the exact part of an approximate state may be reused
                                if (slot.prompt.approx) {
                                    n_past = std::min(n_past, std::max(0, slot.prompt.approx_from));
                                }

                                // if there is an alora invoked, don't cache after the invocation start
                                if (slot.alora_invocation_start > 0) {
                                    SLT_DBG(slot, "only caching to alora invocation start (n_past = %d, alora_invocation_start = %d)\n", n_past, slot.alora_invocation_start);
                                    n_past = std::min(n_past, slot.alora_invocation_start - 1);
                                }

                                // Checkpoints predate any chunk shifting below and can only
                                // cover the original common prefix (including the alora bound).
                                n_prefix = n_past;

                                const auto n_cache_reuse = slot.task->params.n_cache_reuse;

                                const bool can_cache_reuse =
                                    llama_memory_can_shift(llama_get_memory(ctx_tgt)) &&
                                    !slot.prompt.tokens.has_mtmd;

                                if (!can_cache_reuse && n_cache_reuse > 0) {
                                    SLT_WRN(slot, "cache reuse is not supported - ignoring n_cache_reuse = %d\n", n_cache_reuse);
                                }

                                // reuse chunks from the cached prompt by shifting their KV cache in the new position
                                // (never the cells of an approximate chunk-KV state)
                                if (can_cache_reuse && n_cache_reuse > 0 && !slot.prompt.approx) {
                                    slot.swa_cold_prefix.clear();
                                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                                    size_t head_c = n_past; // cache
                                    size_t head_p = n_past; // current prompt

                                    if (mctx) {
                                        // we should never reach this
                                        GGML_ABORT("not supported by multimodal");
                                    }

                                    SLT_DBG(slot, "trying to reuse chunks with size > %d, n_past = %d\n", n_cache_reuse, n_past);

                                    while (head_c < slot.prompt.tokens.size() &&
                                           head_p < input_tokens.size()) {

                                        size_t n_match = 0;
                                        while (head_c + n_match < slot.prompt.tokens.size() &&
                                               head_p + n_match < input_tokens.size()       &&
                                               slot.prompt.tokens[head_c + n_match] == input_tokens[head_p + n_match]) {
                                            n_match++;
                                        }

                                        if (n_match >= (size_t) n_cache_reuse) {
                                            SLT_TRC(slot, "reusing chunk with size %zu, shifting KV cache [%zu, %zu) -> [%zu, %zu)\n", n_match, head_c, head_c + n_match, head_p, head_p + n_match);
                                            //for (size_t i = head_p; i < head_p + n_match; i++) {
                                            //    SLT_DBG(slot, "cache token %3zu: %6d '%s'\n", i, prompt_tokens[i], common_token_to_piece(ctx_tgt, prompt_tokens[i]).c_str());
                                            //}

                                            const int64_t kv_shift = (int64_t) head_p - (int64_t) head_c;

                                            common_context_seq_rm (ctx_tgt, slot.id, head_p, head_c);
                                            common_context_seq_add(ctx_tgt, slot.id, head_c, head_c + n_match, kv_shift);

                                            if (ctx_dft) {
                                                common_context_seq_rm (ctx_dft, slot.id, head_p, head_c);
                                                common_context_seq_add(ctx_dft, slot.id, head_c, head_c + n_match, kv_shift);
                                            }

                                            for (size_t i = 0; i < n_match; i++) {
                                                slot.prompt.tokens.set_token(head_p + i, slot.prompt.tokens[head_c + i]);
                                                n_past++;
                                            }

                                            head_c += n_match;
                                            head_p += n_match;
                                        } else {
                                            head_c += 1;
                                        }
                                    }

                                    SLT_DBG(slot, "after context reuse, new n_past = %d\n", n_past);
                                }
                            } else {
                                // if we don't cache the prompt, we have to remove all previous tokens
                                n_past = 0;
                            }

                            llama_pos pos_next = slot.prompt.tokens.pos_next(n_past);

                            // ref: https://github.com/ggml-org/llama.cpp/pull/24110
                            const bool has_new_tokens = (n_past < slot.task->n_tokens());

                            // #30580: SWA needs positions strictly above pos_eval - n_swa.
                            const llama_pos pos_eval = pos_next - (has_new_tokens ? 0 : 1);
                            const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);
                            // [#25592] hybrid/recurrent checkpoints are valid only at their exact saved position
                            const bool ckpt_exact = server_ckpt_state_exact((int) ctx_tgt_seq_rm_type);

                            if (n_past > 0 && n_past <= slot.prompt.n_tokens()) {
                                const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                                if (pos_min == -1) {
                                    SLT_ERR(slot, "n_past = %d, slot.prompt.tokens.size() = %d, seq_id = %d, pos_min = %d\n", n_past, (int) slot.prompt.tokens.size(), slot.id, pos_min);
                                    GGML_ABORT("pos_min == -1, but n_past > 0 - should not happen: https://github.com/ggml-org/llama.cpp/pull/13833#discussion_r2116181237");
                                }

                                // when the prompt prefix does not match, print the tokens around the mismatch
                                // this is useful for debugging prompt caching
                                if (slots_debug) {
                                    const int np0 = std::max<int>(n_past - 4, 0);
                                    const int np1 = std::min<int>(n_past + 6, std::min(slot.prompt.tokens.size(), slot.task->tokens.size()));

                                    std::stringstream ss0;
                                    std::stringstream ss1;

                                    std::stringstream st0;
                                    std::stringstream st1;

                                    ss0 << "old: ... ";
                                    ss1 << "new: ... ";

                                    for (int i = np0; i < np1; i++) {
                                        if (i == n_past) {
                                            ss0 << " | ";
                                            ss1 << " | ";
                                        }

                                        {
                                            const auto token = slot.prompt.tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss0 << piece;
                                            st0 << std::setw(8) << token;
                                        }

                                        {
                                            const auto token = slot.task->tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss1 << piece;
                                            st1 << std::setw(8) << token;
                                        }
                                    }

                                    SLT_WRN(slot, "%s\n", ss0.str().c_str());
                                    SLT_WRN(slot, "%s\n", ss1.str().c_str());

                                    SLT_WRN(slot, "%s\n", st0.str().c_str());
                                    SLT_WRN(slot, "%s\n", st1.str().c_str());
                                }

                                // The snapshot comes only from a completed cold text prefill.
                                // Restrict to plain target-only causal iSWA with no context
                                // shifts, adapters, chunk reuse or shared-prompt mutation.
                                const llama_pos eval_pos = pos_eval;
                                const server_swa_reuse_gates reuse_gates = {
                                    n_swa > 0 && server_swa_reuse_env_enabled(),
                                    !params_base.ctx_shift,
                                    !ctx_dft && !spec,
                                    !mctx && !slot.prompt.tokens.has_mtmd,
                                    slot.lora.empty(),
                                    !slot.task->is_parent() && !slot.task->is_child(),
                                    slot.task->params.n_cache_reuse == 0,
                                    pos_next == n_past,
                                    eval_pos > 0,
                                    server_swa_prefix_matches(slot.swa_cold_prefix, slot.prompt.tokens, input_tokens, (size_t) n_past),
                                    llama_context_can_reuse_full_prefix(ctx_tgt, slot.id, eval_pos),
                                };
                                const bool proven_reuse = server_swa_reuse_allowed(reuse_gates);

                                if (server_ckpt_need_restore(ckpt_exact, pos_min, pos_next, has_new_tokens, pos_min_thold) && !proven_reuse) {
                                    // search for a context checkpoint (server-ckpt-policy.h); CH-18.b: must also lie within the shared prefix
                                    // [#25592] hybrid/recurrent: only a state saved exactly inside the shared prefix,
                                    // with at least one token left to process [TAG_PROMPT_LOGITS]
                                    int i_ckpt = -1;
                                    {
                                        const std::vector<server_ckpt_meta> metas = ckpt_metas(slot);
                                        for (size_t kc = metas.size(); kc-- > 0; ) {
                                            if (!server_checkpoint_within_prefix(metas[kc].pos_max, pos_next, metas[kc].n_tokens, (int64_t) n_prefix)) {
                                                continue;
                                            }
                                            if (server_ckpt_usable(metas[kc], ckpt_exact, n_past, pos_next, has_new_tokens, pos_min_thold)) {
                                                i_ckpt = (int) kc;
                                                break;
                                            }
                                        }
                                    }
                                    const auto it = i_ckpt < 0 ? slot.prompt.checkpoints.end() : std::next(slot.prompt.checkpoints.begin(), i_ckpt);

                                    bool do_reset = it == slot.prompt.checkpoints.end();

                                    if (!do_reset) {
                                        do_reset = !common_checkpoint_try_restore([&]() {
                                            return !it->data_tgt.empty() &&
                                                (!ctx_dft || !it->data_dft.empty()) &&
                                                it->load_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) &&
                                                it->load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                                        }, [&]() {
                                            SLT_WRN(slot, "%s", "failed or missing partial checkpoint, re-processing the full prompt\n");
                                            slot.prompt_clear();
                                            slot.n_prompt_tokens_cache = 0;
                                        });
                                    }

                                    if (!do_reset) {
                                        // restore the draft's speculative state
                                        common_speculative_set_state(spec.get(), slot.id, it->data_spec);

                                        server_ckpt_meta m;
                                        m.n_tokens = it->n_tokens;
                                        m.pos_min  = it->pos_min;
                                        m.pos_max  = it->pos_max;
                                        pos_next = server_ckpt_restore_pos_next(m, ckpt_exact, pos_next);
                                        n_past   = (int32_t) server_ckpt_restore_n_past(m, (int64_t) slot.prompt.tokens.size_up_to_pos(pos_next));
                                        SLT_TRC(slot, "restored context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_past = %d, size = %.3f MiB)\n", it->pos_min, it->pos_max, it->n_tokens, n_past, (float) it->size() / 1024 / 1024);
                                    }

                                    if (do_reset) {
                                        SLT_TRC(slot, "forcing full prompt re-processing due to lack of cache data (likely due to SWA or hybrid/recurrent memory, see %s)\n",
                                                "https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055");
                                        pos_next = 0;
                                        n_past = 0;
                                    }
                                }
                            }

                            {
                                // #30666 + KPF: erase any checkpoints that are not a prefix of the shared prompt
                                // (non-exact: pos_max > pos_next; hybrid/recurrent [#25592]: pos_max >= pos_next or n_tokens > n_past)
                                for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end();) {
                                    const auto & cur = *it;
                                    server_ckpt_meta m;
                                    m.n_tokens = cur.n_tokens;
                                    m.pos_min  = cur.pos_min;
                                    m.pos_max  = cur.pos_max;
                                    if (server_ckpt_invalidated(m, ckpt_exact, n_past, pos_next) || cur.n_tokens > n_prefix) {
                                        SLT_TRC(slot, "erased invalidated context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_swa = %d, pos_next = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, n_swa, pos_next, (float) cur.size() / 1024 / 1024);
                                        it = slot.prompt.checkpoints.erase(it);
                                    } else {
                                        ++it;
                                    }
                                }
                            }
                        }

                        slot.swa_cold_prefix.clear(); // a proof is single-use, including fallback

                        // [TAG_PROMPT_LOGITS]
                        if (n_past == slot.task->n_tokens() && n_past > 0) {
                            SLT_WRN(slot, "need to evaluate at least 1 token for each active slot (n_past = %d, task.n_tokens() = %d)\n", n_past, slot.task->n_tokens());
                            n_past--;
                            SLT_WRN(slot, "n_past was set to %d\n", n_past);
                        }

                        slot.n_prompt_tokens_cache = n_past;
                        slot.n_prompt_tokens_processed = 0;

                        if (n_past < slot.prompt.n_tokens()) {
                            slot.content_changed(); // [P2] truncated below what the slot held
                        }
                        slot.prompt.tokens.keep_first(n_past);
                        if (n_past == 0) {
                            slot.kv_altered = false; // [KPF-11] the cells are rebuilt from position 0
                        }

                        if (slot.prompt.approx && n_past <= slot.prompt.approx_from) {
                            slot.prompt.approx      = false;
                            slot.prompt.approx_from = -1;
                        }

                        // chunk-KV reuse (opt-in per request; KPF-62.5): assemble [n_past, end of the last chunk) from
                        // reused chunks before the ordinary loop prefills the rest (branch beside the cache-reuse block)
                        if (!slot.task->params.kv_chunks.empty()) {
                            kv_chunks_apply(slot);
                        }

                        // this is to signal the client that the request has started processing
                        if (slot.task->params.stream) {
                            if (slot.task->params.return_progress) {
                                // send initial 0% progress update if needed
                                send_partial_response(slot, {}, true);
                            } else {
                                // otherwise, for streaming without progress, signal HTTP to send the headers (i.e. 200 status)
                                send_partial_response(slot, {}, false, true);
                            }
                        }
                    } // end of SLOT_STATE_STARTED

                    if (!slot.can_split()) {
                        // cannot fit the prompt in the current batch - will try next iter
                        if (batch.size() + slot.task->n_tokens() > n_batch) {
                            return;
                        }
                    }

                    const int64_t t_now = ggml_time_us();
                    slot.t_prompt_processing = (t_now - slot.t_start_process_prompt) / 1e3;
                    slot.print_timings_pp();

                    // truncate any tokens that are beyond n_past for this slot
                    llama_pos p0 = slot.prompt.tokens.pos_next();

                    SLT_TRC(slot, "cached n_tokens = %d, memory_seq_rm [%d, end)\n", slot.prompt.n_tokens(), p0);

                    common_checkpoint_try_rollback([&]() {
                        return llama_memory_seq_rm(llama_get_memory(ctx_tgt), slot.id, p0, -1);
                    }, [&]() {
                        return !ctx_dft || llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, p0, -1);
                    }, [&]() {
                        const char * fatal = std::getenv("LLAMA_SERVER_SEQRM_FATAL");
                        if (fatal && std::strcmp(fatal, "1") == 0) {
                            GGML_ABORT("memory refused prompt rollback to pos %d\n", p0);
                        }
                        SLT_WRN(slot, "memory refused rollback to pos %d, re-processing the full prompt\n", p0);
                        slot.prompt_clear();
                        slot.n_prompt_tokens_cache = 0;
                        slot.n_prompt_tokens_processed = 0;
                        p0 = 0;
                    });

                    // If using an alora, there may be uncached tokens that come
                    // before the invocation sequence. When this happens, the
                    // tokens before the invocation sequence need to be
                    // processed without the adapter in a separate batch, then
                    // the adapter needs to be enabled for the remaining tokens.
                    if (lora_all_alora(slot.lora) && slot.alora_invocation_start - 1 > slot.prompt.n_tokens()) {
                        SLT_DBG(slot, "processing pre-alora tokens without the adapter (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                        const auto & enabled_loras = lora_get_enabled_ids(slot.lora);
                        GGML_ASSERT(enabled_loras.size() == 1);
                        alora_scale = slot.lora[enabled_loras[0]].scale;
                        slot.lora[enabled_loras[0]].scale = 0.0f;
                        alora_disabled_id = enabled_loras[0];
                    }

                    bool do_checkpoint = params_base.n_ctx_checkpoints > 0;

                    // make checkpoints only for completion tasks
                    do_checkpoint = do_checkpoint && slot.task->type == SERVER_TASK_TYPE_COMPLETION;

                    // make a checkpoint of the parts of the memory that cannot be rolled back.
                    // checkpoints are created only if:
                    // - the model does not support partial sequence removal
                    // - the model uses SWA (and we are not using `swa_full`)
                    // - the model supports partial sequence removal but only up to a fixed bound
                    do_checkpoint = do_checkpoint && (
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
                            n_swa > 0);

                    bool has_mtmd = false;

                    // check if we should process the image
                    while (true) {
                        auto cur_token_idx = slot.prompt.n_tokens();
                        if (
                            cur_token_idx >= slot.task->n_tokens() ||
                            input_tokens[cur_token_idx] != LLAMA_TOKEN_NULL // encountered a text token
                        ) {
                            break;
                        }

                        // process the image
                        size_t n_tokens_out = 0;
                        int32_t res = slot.process_mtmd_chunk(cur_token_idx, n_tokens_out);
                        if (res != 0) {
                            SLT_ERR(slot, "failed to process image, res = %d\n", res);
                            send_error(slot, "failed to process image", ERROR_TYPE_SERVER);
                            slot.release();
                            continue;
                        }

                        slot.n_prompt_tokens_processed += n_tokens_out;

                        // add the image chunk to cache
                        {
                            const auto & chunk = input_tokens.find_chunk(cur_token_idx);
                            slot.prompt.tokens.push_back(chunk.get()); // copy
                        }

                        has_mtmd = true;
                    }

                    const auto & spans = slot.task->params.message_spans;
                    const auto last_user_pos = spans.last_user_message_pos();
                    slot.prompt.last_user_end = spans.last_user_message_end();

                    // [KPF-15] explicit junction checkpoints: end a chunk exactly at each requested position
                    const auto & ckpt_at = slot.task->params.checkpoint_at;
                    const bool want_ckpt_at = do_checkpoint && !ckpt_at.empty();
                    auto is_ckpt_at = [&](int64_t n) {
                        return want_ckpt_at && std::binary_search(ckpt_at.begin(), ckpt_at.end(), (int32_t) n);
                    };

                    // add prompt tokens for processing in the current batch
                    while (slot.prompt.n_tokens() < slot.task->n_tokens() && batch.size() < n_prompt_limit) {
                        // get next token to process
                        llama_token cur_tok = input_tokens[slot.prompt.n_tokens()];
                        if (cur_tok == LLAMA_TOKEN_NULL) {
                            break; // end of text chunk
                        }

                        // if this is an alora request with pre-invocation
                        // tokens that are not cached, we need to stop filling
                        // this batch at those pre-invocation tokens.
                        if (alora_scale > 0 && slot.prompt.n_tokens() == slot.alora_invocation_start - 1) {
                            SLT_DBG(slot, "stop prompt batch filling at (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                            break;
                        }

                        // Embedding consumers require all tokens in the batch to be output.
                        add_ok &= batch.add(slot.id,
                            cur_tok,
                            slot.prompt.tokens.pos_next(),
                            slot.need_embd(), -2, server_batch::phase::prefill);
                        slot.prompt.tokens.push_back(cur_tok);

                        slot.n_prompt_tokens_processed++;

                        // [KPF-15] the next chunk starts at a requested position, where the checkpoint is created
                        if (is_ckpt_at(slot.prompt.n_tokens()) && slot.prompt.n_tokens() < slot.task->n_tokens()) {
                            break;
                        }

                        // break at the last user message, or at user messages at least min step past the last checkpoint
                        if (do_checkpoint && spans.is_ckpt_start(slot.prompt.n_tokens())) {
                            const auto pos = slot.prompt.n_tokens();
                            const auto & checkpoints = slot.prompt.checkpoints;

                            if (pos == last_user_pos || checkpoints.empty() || pos > checkpoints.back().n_tokens + params_base.checkpoint_min_step) {
                                break;
                            }
                        }

                        // reorder planner: break at a junction of the (reordered) prompt so a checkpoint is created there
                        if (do_checkpoint && !slot.task->params.kv_reorder_junctions.empty() &&
                            std::binary_search(slot.task->params.kv_reorder_junctions.begin(), slot.task->params.kv_reorder_junctions.end(),
                                               (int32_t) slot.prompt.n_tokens())) {
                            break;
                        }

                        // process the last few tokens of the prompt separately in order to allow for a checkpoint to be created.
                        // create checkpoints that many tokens before the end of the prompt:
                        //  - 4 + n_ubatch
                        //  - 4
                        // ref: https://github.com/ggml-org/llama.cpp/pull/20288
                        if (do_checkpoint) {
                            static const int checkpoint_offsets[] = {4 + n_ubatch, 4};

                            bool should_break = false;
                            for (int offset : checkpoint_offsets) {
                                // [KPF-64-SNAPSLOT-COPY] no n-4 cut when the copy can take it: the final chunk then
                                // holds >= 4 + 1 tokens of this slot (it would hold more than 4 anyway) -- a chunk
                                // that would be shorter than K = n_rs_seq + 1 keeps the cut (snapshot slot 4 unwritten)
                                if (offset == 4 && snapslot_ckpt) {
                                    const int64_t n_final = slot.task->n_tokens() - (slot.prompt.n_tokens() - (int64_t) (batch.size() - n_tokens_prev));
                                    if (n_final >= (int64_t) llama_n_rs_seq(ctx_tgt) + 1 && (int64_t) batch.size() + 4 <= (int64_t) n_prompt_limit) {
                                        continue;
                                    }
                                }
                                const int n_last = std::min(n_batch, offset);
                                if (slot.task->n_tokens() == slot.prompt.n_tokens() + n_last) {
                                    should_break = true;
                                    break;
                                }
                            }
                            if (should_break) {
                                break;
                            }
                        }
                    }

                    // the number of tokens added to the batch for the current slot
                    const auto n_tokens_cur = batch.size() - n_tokens_prev;

                    const auto n_tokens_start = slot.prompt.n_tokens() - n_tokens_cur;

                    if (n_tokens_cur > 0) {
                        pb_iter.n_prefilling++;
                        pb_iter.n_prompt += n_tokens_cur;
                    }

                    bool near_prompt_end = slot.task->n_tokens() < slot.prompt.n_tokens() + n_ubatch;

                    // with a prefill budget, the last n_ubatch tokens of the prompt arrive in several smaller
                    // chunks, and each would make a near-end checkpoint; keep only the two that a full chunk
                    // makes (4 + n_ubatch and 4 tokens before the end, see checkpoint_offsets above)
                    if (near_prompt_end && pb_iter.budget > 0) {
                        const int n_left = slot.task->n_tokens() - n_tokens_start;
                        near_prompt_end = n_left == std::min(n_batch, 4 + n_ubatch) || n_left == std::min(n_batch, 4);
                    }

                    // reorder planner junction (always false unless the request sent `kv_reorder`)
                    const bool is_junction = !slot.task->params.kv_reorder_junctions.empty() &&
                        std::binary_search(slot.task->params.kv_reorder_junctions.begin(), slot.task->params.kv_reorder_junctions.end(),
                                           (int32_t) n_tokens_start) &&
                        std::none_of(slot.prompt.checkpoints.begin(), slot.prompt.checkpoints.end(),
                                     [&](const auto & ck) { return ck.n_tokens == (int64_t) n_tokens_start; });

                    const bool is_user_start = spans.is_ckpt_start(n_tokens_start) || is_junction;
                    const bool is_last_user_message = n_tokens_start == last_user_pos;

                    // entire prompt has been processed
                    if (slot.prompt.n_tokens() == slot.task->n_tokens()) {
                        slot.state = SLOT_STATE_DONE_PROMPT;

                        GGML_ASSERT(batch.size() > 0);

                        // extract the logits only for the last token
                        batch.set_output(batch.size() - 1, true);

                        slot.n_decoded = 0;
                        slot.i_batch   = batch.size() - 1;

                        slot.init_sampler();

                        // [KPF-64-SNAPSLOT-COPY] the n-4 cut was skipped: owe the n-4 checkpoint after this decode
                        slot.snap_ckpt_n_tokens = -1;
                        if (snapslot_ckpt && do_checkpoint && !has_mtmd) {
                            if ((int64_t) n_tokens_cur >= (int64_t) llama_n_rs_seq(ctx_tgt) + 1) {
                                slot.snap_ckpt_n_tokens = (int64_t) slot.prompt.n_tokens() - 4;
                            } else {
                                snapslot_stats.n_cut_kept++;
                            }
                        }
                    } else {
                        // skip ordinary mid-prompt checkpoints, unless the batch starts a user
                        // message or we are near the end of the prompt
                        if (!is_user_start && !near_prompt_end) {
                            do_checkpoint = false;
                        }
                    }

                    const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                    const auto pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);

                    // [KPF-15] a requested junction is checkpointed regardless of spacing or placement policy
                    const bool ckpt_pinned = is_ckpt_at(n_tokens_start) && n_tokens_start > 0;
                    if (ckpt_pinned) {
                        do_checkpoint = true;
                    }

                    // nothing to checkpoint yet
                    // TODO: is this check needed?
                    if (do_checkpoint && pos_min < 0) {
                        do_checkpoint = false;
                    }

                    // do not checkpoint after mtmd chunks
                    do_checkpoint = do_checkpoint && !has_mtmd;

                    // no need to create checkpoints that are too close together, unless it's the last user message
                    do_checkpoint = do_checkpoint && (
                            ckpt_pinned ||
                            slot.prompt.checkpoints.empty() ||
                            is_last_user_message || near_prompt_end || is_junction ||
                            n_tokens_start > slot.prompt.checkpoints.back().n_tokens + params_base.checkpoint_min_step);
                    SLT_DBG(slot, "main/do_checkpoint = %s, pos_min = %d, pos_max = %d\n", do_checkpoint ? "yes" : "no", pos_min, pos_max);

                    // note: we create the checkpoint before calling llama_decode(), so the current batch is not
                    //       yet processed and therefore it is not part of the checkpoint.
                    if (do_checkpoint) {
                        create_checkpoint(slot, n_tokens_cur, pos_min, pos_max, ckpt_pinned, false, near_prompt_end);
                    }
                }

                if (!slot_batched) {
                    slot_batched = &slot;
                }
            };

            if (params_base.prefill_order_srpf) {
                iterate(prompt_order, fill_prompt);
            } else {
                iterate(slots, fill_prompt);
            }
        }
    }

    // returns true = success ; false = retry with smaller batch size
    // throw std::runtime_error on fatal error
    // GPU-ZOS-2 C1: can any acceptance count of this round read smpl_save? Same predicate as use_ckpt_tgt in
    // post_decode with the worst case n_rollback = n_draft, plus the LLAMA_SPEC_EXACT drop/redecode bonus path.
    bool zos2_need_save(const server_slot & slot, size_t n_draft) const {
        // V15P1: a StopHarm enforce trigger inside the block rewinds the sampler to the pre-round clone (and this
        // also keeps StopHarm slots out of the GPU-ZOS-2 overlap, whose predicate requires need_save == false)
        if (slot.stopharm) {
            return true;
        }
        if (use_serial_speculative_verify(slot)) {
            return false;
        }
        return spec_exact == SPEC_EXACT_DROP || spec_exact == SPEC_EXACT_REDECODE ||
               ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
               (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_draft > llama_n_rs_seq(ctx_tgt));
    }

    // GPU-ZOS-2 C2a: engaged per slot for greedy requests that read no probabilities; the common function
    // checks the rest of the chain (grammar, reasoning budget, penalties, ...) and falls back row by row.
    bool zos2_greedy_fast_engaged(const server_slot & slot) const {
        // AK-GAP-1-SAMPLE: LLAMA_DEVICE_ACCEPT=1 also engages the greedy-fast verify, whose rows read the device
        // argmax (one int32 per row) so the chain accept never downloads the verify logits
        static const bool dev_accept = [] {
            const char * e = getenv("LLAMA_DEVICE_ACCEPT");
            return e == nullptr || e[0] != '0';   // C17: default ON (=0 disables)
        }();
        return (zos2.greedy_fast || dev_accept) && slot.sampling_temp() <= 0.0f &&
               slot.task->params.sampling.n_probs == 0 && !common_spec_pit_diag_enabled();
    }

    // GPU-ZOS-2 C3: verification sampling of one slot for phase 1 of an overlapped step. n_probs == 0 is part of
    // the overlap predicate, so this is the champion verify statement with out_dists == nullptr.
    llama_tokens zos2_verify_rows(server_slot & slot) {
        const size_t n_draft = slot.spec_draft.size();

        const bool can_rollback =
            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_PART ||
            (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_draft <= llama_n_rs_seq(ctx_tgt));

        scoped_timer t_verify(t_zos2_verify, n_zos2_verify);

        if (!slot.spec_tree_rrs_tokens.empty()) {
            // SPEC-DTREE-SAMPLED-V2: decided and accepted by the tree resolve's RRS walk
            llama_tokens acc = std::move(slot.spec_tree_rrs_tokens);
            slot.spec_tree_rrs_tokens.clear();
            slot.spec_tree_rrs_dists.clear();
            slot.smpl = std::move(slot.spec_tree_rrs_smpl);
            return acc;
        }

        if (zos2_greedy_fast_engaged(slot)) {
            return common_sampler_sample_and_accept_n_greedy_fast(
                    slot.smpl.get(), slot.ctx_tgt, slot.spec_i_batch, slot.spec_draft,
                    &n_zos2_gf_fast, &n_zos2_gf_fallback);
        }

        return can_rollback && slot.sampling_temp() > 0.0f &&
                    slot.spec_dists.size() == slot.spec_draft.size()
            ? common_sampler_sample_and_accept_n(
                    slot.smpl.get(), slot.ctx_tgt, slot.spec_i_batch, slot.spec_draft, slot.spec_dists,
                    false, nullptr)
            : common_sampler_sample_and_accept_n(
                    slot.smpl.get(), slot.ctx_tgt, slot.spec_i_batch, slot.spec_draft,
                    false, nullptr);
    }

    // GPU-ZOS-2 C3: true only for a PURE VERIFY batch that one sub-batch covers: every processing slot is a
    // generating, drafting, batched-verify slot with no possible restore and no probabilities, its rows are all in
    // this batch, there are no other rows, and the only speculative implementation is DFlash. Then nothing between
    // the worker's start and its join in post_decode touches ctx_dft or the speculative state: post_decode's first
    // loop has no prompt slot to begin(), and every accept/seq_rm(ctx_dft)/restore runs after the join.
    bool zos2_overlap_eligible(int32_t off, const llama_batch & batch_view) const {
        if (!spec || off != 0 || batch_view.n_tokens != batch.size() || spec_exact != SPEC_EXACT_OFF ||
            common_spec_pit_diag_enabled()) {
            return false;
        }
        if (batch_view.token == nullptr || batch_view.embd != nullptr) {
            return false;
        }

        bool has_dflash = false;
        for (const auto type : params_base.speculative.types) {
            if (type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) {
                has_dflash = true;
            } else if (type != COMMON_SPECULATIVE_TYPE_NONE) {
                return false;
            }
        }
        if (!has_dflash) {
            return false;
        }

        int32_t n_rows = 0;
        for (const auto & slot : slots) {
            if (!slot.is_processing()) {
                continue;
            }
            if (slot.state != SLOT_STATE_GENERATING || !slot.can_speculate() || slot.spec_draft.empty() ||
                slot.ctx_dft == nullptr || !slot.task || slot.task->params.sampling.n_probs > 0) {
                return false;
            }
            if (use_serial_speculative_verify(slot) || zos2_need_save(slot, slot.spec_draft.size())) {
                return false;
            }
            if (slot.spec_i_batch.size() != slot.spec_draft.size() + 1) {
                return false;
            }
            for (const int32_t i : slot.spec_i_batch) {
                if (i < 0 || i >= batch_view.n_tokens) {
                    return false;
                }
            }
            n_rows += (int32_t) slot.spec_i_batch.size();
        }

        return n_rows == batch_view.n_tokens;
    }

    // AK-DTREE-1: tree columns for this slot's next round (0 = verify the chain). Greedy rows that read no
    // probabilities, on the batched verify path with an in-memory rollback, only.
    int32_t spec_tree_nodes_for(server_slot & slot) {
        const int32_t cfg = params_base.speculative.draft_tree_nodes;
        if (cfg == 0 || (slot.spec_tree_seq0 < 0 && !slot.spec_tree_batch) || !slot.task) {
            return 0;
        }
        // HARNESS-PHASE-SAMPLER-SEAM-1: the tree walk cannot stop at a phase switch
        if (common_sampler_phase_enabled(slot.smpl.get())) {
            return 0;
        }
        // [AK-DTREE-2] the batch accept commits the greedy path, so constrained sampling stays on the chain
        if (slot.spec_tree_batch && !slot.task->params.sampling.grammar.grammar.empty()) {
            return 0;
        }
        // SPEC-DTREE-DICE V2: LLAMA_DTREE_SAMPLED=1 lifts the T > 0 guard (spec_tree_resolve walks the target's own
        // samples through the tree; grammar stays excluded above, probabilities / exact modes stay excluded here)
        const bool t_ok = slot.sampling_temp() <= 0.0f || common_dtree_sampled_enabled();
        if (!t_ok || slot.task->params.sampling.n_probs > 0 ||
            spec_exact != SPEC_EXACT_OFF || use_serial_speculative_verify(slot) ||
            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
            return 0;
        }
        const int32_t D = params_base.speculative.draft.n_max;
        if (cfg > 0) {
            // a greedy tree budgets its own depth (the main chain may be shorter than D), so any width >= 2 works
            if (common_dtree_policy() == 1) {
                return cfg >= 2 ? cfg : 0;
            }
            return cfg >= D + 2 ? cfg : 0;
        }
        slot.spec_tree_arm = slot.spec_tree_auto.choose(spec_tree_n_active(), slot.prompt.n_tokens());
        return common_dtree_auto::arm_nodes(slot.spec_tree_arm, D);
    }

    // DTREE-B: batch size bucket of the controller = slots currently generating
    int32_t spec_tree_n_active() const {
        int32_t n = 0;
        for (const auto & s : slots) {
            n += s.is_processing() ? 1 : 0;
        }
        return std::max<int32_t>(1, n);
    }

    // AK-DTREE-1: after the target decode of a view, choose each tree slot's winning path by greedy match
    // length, promote it to the slot's sequence (spec_draft / spec_i_batch then describe the winner, so the
    // unchanged accept path below samples and rolls back the winner), and drop the other paths. proc_view is
    // the view the drafter's process() sees: when an alternative won, its rows are relabelled to the slot's
    // sequence and the main path's rows to -1 (skipped), so the drafter is fed the accepted path's features.
    // Returns true when a tree was verified in this view (the overlapped process path is then not used).
    std::vector<llama_seq_id>   tree_seq_store;
    std::vector<llama_seq_id *> tree_seq_ptrs;

    bool spec_tree_resolve(int32_t off, const llama_batch & batch_view, llama_batch & proc_view) {
        bool any = false;
        bool relabel = false;

        for (auto & slot : slots) {
            if (slot.spec_tree_i_batch.empty() && !slot.spec_tree_batch_round) {
                continue;
            }
            slot.spec_tree_batch_round = false;
            any = true;
            slot.spec_tree_rrs_tokens.clear(); // SPEC-DTREE-SAMPLED-V2: never carry a stale round's decision
            slot.spec_tree_rrs_smpl.reset();
            slot.spec_tree_rrs_dists.clear();

            auto inside = [&](const std::vector<int32_t> & rows) {
                for (const int32_t i : rows) {
                    if (i < off || i >= off + batch_view.n_tokens) {
                        return false;
                    }
                }
                return true;
            };

            bool ok = off == 0 && inside(slot.spec_i_batch) && slot.spec_i_batch.size() == slot.spec_draft.size() + 1;
            for (const auto & rows : slot.spec_tree_i_batch) {
                ok = ok && inside(rows);
            }

            int32_t best = -1;
            int32_t best_n = 0;
            bool    dev_ok = false;
            if (ok) {
                // DTREE-DEVICE-TREE-ACCEPT: device picks only for a provably greedy sampler (else host scan, unchanged)
                dev_ok = common_sampler_device_greedy_eligible(slot.smpl.get());
                int32_t best_by_arm[common_dtree_auto::N_ARMS] = { 0, 0, 0 };
                if (slot.sampling_temp() > 0.0f && common_dtree_sampled_enabled()) {
                    // SPEC-DTREE-DICE V2: replay the accept pass on a clone of the slot's sampler (same RNG state, or
                    // the (seed, position) keyed draw with --rng-poskey), so the winner chosen here is exactly the path
                    // the unchanged accept pass below walks with the real sampler: it draws the same samples on the
                    // same rows and accepts the same prefix. Lossless: every emitted token is a target sample.
                    common_sampler_ptr probe(common_sampler_clone(slot.smpl.get()));
                    std::vector<const std::vector<int32_t> *>     prow { &slot.spec_i_batch };
                    std::vector<const std::vector<llama_token> *> ptok { &slot.spec_draft };
                    for (size_t a = 0; a < slot.spec_tree_alts.size(); ++a) {
                        prow.push_back(&slot.spec_tree_i_batch[a]);
                        ptok.push_back(&slot.spec_tree_alts[a]);
                    }
                    // SPEC-DTREE-SAMPLED-V2: recursive rejection sampling over the tree. Main-chain nodes keep the
                    // SERVED rejection step against the drafter's dists (spec_dists intact, same condition as the
                    // served verify), sibling / off-chain nodes take the served sample-and-compare draw. The probe
                    // decides AND accepts the whole round; the accept pass below adopts its tokens and sampler.
                    const bool use_q = common_dtree_rrs_q_ok(slot.spec_dists.size(), slot.spec_draft.size(),
                        ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_PART,
                        ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS, (int32_t) llama_n_rs_seq(ctx_tgt));
                    slot.n_tree_rrs_rounds += 1;
                    slot.n_tree_rrs_noq    += use_q ? 0 : 1;
                    {
                        const std::vector<int32_t> mainv(slot.spec_draft.begin(), slot.spec_draft.end());
                        for (const auto & alt : slot.spec_tree_alts) {
                            slot.n_draft_nodes += common_dtree_new_cols(mainv, std::vector<int32_t>(alt.begin(), alt.end()));
                        }
                    }
                    int32_t k = 0;
                    const bool want_rrs_dists = (slot.task->params.sampling.n_probs > 0 && slot.task->params.post_sampling_probs) ||
                                                common_spec_pit_diag_enabled();
                    slot.spec_tree_rrs_tokens = common_sampler_tree_accept(probe.get(), ctx_tgt, prow, ptok,
                                                                           use_q ? &slot.spec_dists : nullptr, &k, &slot.n_tree_rrs_alt,
                                                                           want_rrs_dists ? &slot.spec_tree_rrs_dists : nullptr);
                    slot.n_tree_alts_drafted += (int64_t) slot.spec_tree_alts.size();
                    best_n = (int32_t) slot.spec_tree_rrs_tokens.size() - 1;
                    best   = k - 1;
                    slot.spec_tree_rrs_smpl = std::move(probe);
                    // DTREE-B at T > 0: narrower arms' emission by coupling (common_dtree_arm_cover)
                    {
                        const int32_t Dm = (int32_t) slot.spec_draft.size();
                        const std::vector<int32_t> mv(slot.spec_draft.begin(), slot.spec_draft.end());
                        std::vector<std::vector<int32_t>> av;
                        for (const auto & alt : slot.spec_tree_alts) {
                            av.emplace_back(alt.begin(), alt.end());
                        }
                        const std::vector<int32_t> acc(slot.spec_tree_rrs_tokens.begin(),
                                                       slot.spec_tree_rrs_tokens.end() - (slot.spec_tree_rrs_tokens.empty() ? 0 : 1));
                        for (int32_t q = 0; q < common_dtree_auto::N_ARMS; ++q) {
                            const int32_t bud = q == 0 ? 0 : common_dtree_auto::arm_nodes(q, Dm) - (Dm + 1);
                            best_by_arm[q] = common_dtree_arm_cover(mv, av, acc, bud);
                        }
                    }
                } else {
                best_n = common_dtree_greedy_accept_len(ctx_tgt, slot.spec_i_batch, slot.spec_draft, dev_ok);
                // DTREE-B: what each narrower arm would have emitted. Paths are added best first, so arm a's tree is
                // the main path plus the alternatives whose cumulative extra columns fit arm a's budget.
                const int32_t D = (int32_t) slot.spec_draft.size();
                int32_t used_cols = 0;
                for (int32_t k = 0; k < common_dtree_auto::N_ARMS; ++k) {
                    best_by_arm[k] = best_n;
                }
                for (size_t a = 0; a < slot.spec_tree_alts.size(); ++a) {
                    const int32_t n = common_dtree_greedy_accept_len(ctx_tgt, slot.spec_tree_i_batch[a], slot.spec_tree_alts[a], dev_ok);
                    int32_t j = 0;
                    while (j < D && j < (int32_t) slot.spec_tree_alts[a].size() && slot.spec_tree_alts[a][j] == slot.spec_draft[j]) {
                        ++j;
                    }
                    used_cols += D - j;
                    for (int32_t k = 1; k < common_dtree_auto::N_ARMS; ++k) {
                        if (used_cols <= common_dtree_auto::arm_nodes(k, D) - (D + 1)) {
                            best_by_arm[k] = std::max(best_by_arm[k], n);
                        }
                    }
                    if (n > best_n) {
                        best   = (int32_t) a;
                        best_n = n;
                    }
                }
                }
                slot.n_tree_rounds++;
                if (slot.spec_tree_arm >= 0) {
                    for (int32_t k = 0; k < common_dtree_auto::N_ARMS; ++k) {
                        slot.spec_tree_emit[k] = k <= slot.spec_tree_arm ? 1 + best_by_arm[k] : -1;
                    }
                }
            }

            if (slot.spec_tree_batch) {
                // [AK-DTREE-2] commit the winner's accepted prefix (anchor + best_n columns) in place: the KV drops
                // every other tree column, the recurrent state becomes the state after the last accepted column.
                // The unchanged accept path below then samples the winner rows; its rollback is a no-op.
                const std::vector<int32_t> & win_rows = best >= 0 ? slot.spec_tree_i_batch[best] : slot.spec_i_batch;
                std::vector<int32_t> slot_rows; // this seq's batch rows in order = tree column index
                for (int32_t i = 0; i < batch_view.n_tokens; ++i) {
                    if (batch_view.seq_id[i][0] == slot.id) {
                        slot_rows.push_back(i + off);
                    }
                }
                std::vector<int32_t> cols;
                for (int32_t k = 0; ok && k <= best_n; ++k) {
                    const auto it = std::find(slot_rows.begin(), slot_rows.end(), win_rows[k]);
                    GGML_ASSERT(it != slot_rows.end());
                    cols.push_back((int32_t) (it - slot_rows.begin()));
                }
                // commit later, once the sampler has decided how many of the winner's drafts it accepts (the greedy length
                // above only picks the winner; the sampler is the authority): keep the winner's full column list
                slot.spec_tree_cols_pending.clear();
                for (size_t k = 0; ok && k < win_rows.size(); ++k) {
                    const auto it = std::find(slot_rows.begin(), slot_rows.end(), win_rows[k]);
                    GGML_ASSERT(it != slot_rows.end());
                    slot.spec_tree_cols_pending.push_back((int32_t) (it - slot_rows.begin()));
                }
                (void) cols;
            
                // the drafter's process() sees only the winner's rows as this slot's chain (the other tree columns share
                // the sequence and repeat positions): hide every non-winner column
                if (!relabel) {
                    tree_seq_store.assign(batch_view.n_tokens, 0);
                    tree_seq_ptrs.assign(batch_view.n_tokens, nullptr);
                    for (int32_t i = 0; i < batch_view.n_tokens; ++i) {
                        tree_seq_store[i] = batch_view.seq_id[i][0];
                    }
                    relabel = true;
                }
                for (const int32_t i : slot_rows) {
                    if (std::find(win_rows.begin(), win_rows.end(), i) == win_rows.end()) {
                        tree_seq_store[i - off] = -1;
                    }
                }
            }

            if (best >= 0) {
                const int32_t n_main = common_dtree_greedy_accept_len(ctx_tgt, slot.spec_i_batch, slot.spec_draft, dev_ok);
                const llama_seq_id seq_win = slot.spec_tree_seq0 + best;

                if (!slot.spec_tree_batch) {
                    common_dtree_promote(ctx_tgt, seq_win, slot.id);
                }

                if (!relabel) {
                    tree_seq_store.assign(batch_view.seq_id[0] ? batch_view.n_tokens : 0, 0);
                    tree_seq_ptrs.assign(batch_view.n_tokens, nullptr);
                    for (int32_t i = 0; i < batch_view.n_tokens; ++i) {
                        tree_seq_store[i] = batch_view.seq_id[i][0];
                    }
                    relabel = true;
                }
                for (const int32_t i : slot.spec_i_batch) {
                    tree_seq_store[i - off] = -1;
                }
                for (const int32_t i : slot.spec_tree_i_batch[best]) {
                    tree_seq_store[i - off] = slot.id;
                }

                // the prompt holds anchor + MAIN draft; the accept path rolls back by the winner's length
                common_dtree_swap_winner_draft(slot.prompt.tokens, slot.spec_draft.size(), slot.spec_tree_alts[best]);
                if (slot.stopharm && !slot.spec_tree_rrs_tokens.empty()) {
                    slot.stopharm->tree_main = std::move(slot.spec_draft);
                }
                slot.spec_draft   = slot.spec_tree_alts[best];
                slot.spec_i_batch = slot.spec_tree_i_batch[best];
                slot.n_tree_alt_wins++;
                slot.n_tree_alt_extra += best_n - n_main;
            }

            for (size_t a = 0; a < slot.spec_tree_alts.size() && !slot.spec_tree_batch; ++a) {
                if ((int32_t) a != best) {
                    common_dtree_drop(ctx_tgt, slot.spec_tree_seq0 + (llama_seq_id) a);
                }
            }
            slot.spec_tree_alts.clear();
            slot.spec_tree_i_batch.clear();
        }

        if (relabel) {
            for (int32_t i = 0; i < batch_view.n_tokens; ++i) {
                tree_seq_ptrs[i] = &tree_seq_store[i];
            }
            proc_view.seq_id = tree_seq_ptrs.data();
        }
        // [AK-DTREE-2] the drafter consumes a chain view: never forward the target's tree parents
        proc_view.parent = nullptr;

        return any;
    }

    // AK-DTREE-1: no alternative sequence outlives the iteration (a view split can leave alternative rows that
    // were decoded after their slot was resolved)
    void spec_tree_cleanup() {
        for (auto & slot : slots) {
            if (!slot.spec_tree_live) {
                continue;
            }
            for (int32_t a = 0; a < params_base.speculative.tree_seqs_per_slot() - 1; ++a) {
                common_dtree_drop(ctx_tgt, slot.spec_tree_seq0 + a);
            }
            slot.spec_tree_alts.clear();
            slot.spec_tree_i_batch.clear();
            slot.spec_tree_live = false;
        }
    }

    bool decode(int32_t & n_batch, int32_t off, llama_batch & batch_view) {
        SRV_DBG("n_batch (effective) = %d, off = %d\n", n_batch, off);

        if (batch.size() == 0) {
            SRV_WRN("%s", "no tokens to decode\n");

            if (++n_empty_consecutive > 3) {
                GGML_ABORT("fatal error - please provide logs and repro in %s\n", "https://github.com/ggml-org/llama.cpp/pull/20277");
            }

            return true; // nothing to decode
        } else {
            n_empty_consecutive = 0;
        }

        struct rowexact_reset {
            llama_context * ctx;
            bool active;
            ~rowexact_reset() {
                if (active) {
                    llama_set_rowexact(ctx, false);
                }
            }
        } reset_rowexact { ctx_tgt, spec_exact == SPEC_EXACT_ROW };

        bool rowexact_verify = false;
        if (spec_exact == SPEC_EXACT_ROW) {
            int32_t n_verification_rows = 0;
            iterate(slots, [&](server_slot & slot) {
                for (const int32_t i : slot.spec_i_batch) {
                    n_verification_rows += i >= off && i < off + batch_view.n_tokens;
                }
            });

            if (n_verification_rows != 0 && n_verification_rows != batch_view.n_tokens) {
                throw std::runtime_error("LLAMA_SPEC_EXACT=row refuses a mixed prompt/verification batch");
            }
            rowexact_verify = n_verification_rows == batch_view.n_tokens && n_verification_rows > 1;
            llama_set_rowexact(ctx_tgt, rowexact_verify);
            SRV_DBG("LLAMA_SPEC_EXACT=row verification_rows=%d batch_rows=%d enabled=%s\n",
                    n_verification_rows, batch_view.n_tokens, rowexact_verify ? "true" : "false");
        }

        // Diagnostic only. The server is the authority on whether a submitted
        // token is prompt, a sampled decode token, or part of verification.
        // Bracket the synchronous target call so mask rows can be joined by
        // sequence and position even when llama_decode splits into ubatches.
        const char * kpf30_env = std::getenv("LLAMA_KPF30_MIXED_BLOCKS");
        const bool kpf30 = kpf30_env && std::strcmp(kpf30_env, "1") == 0;
        static std::atomic<uint64_t> kpf30_next {0};
        const uint64_t kpf30_call = kpf30 ? ++kpf30_next : 0;
        if (kpf30) {
            SRV_INF("KPF30_BEGIN call=%" PRIu64 " count=%d\n", kpf30_call, batch_view.n_tokens);
            for (int32_t j = 0; j < batch_view.n_tokens; ++j) {
                const auto & item = batch.tokens.at(off + j);
                const char * label = item.work_phase == server_batch::phase::prefill ? "prefill" :
                    item.work_phase == server_batch::phase::decode ? "decode" :
                    item.work_phase == server_batch::phase::verify ? "verify" : "unknown";
                SRV_INF("KPF30_PHASE call=%" PRIu64 " index=%d seq=%d pos=%d phase=%s\n",
                        kpf30_call, j, item.id_slot, item.pos, label);
            }
        }
        struct kpf30_scope_reset {
            bool active;
            ~kpf30_scope_reset() { if (active) llama_kpf30_target_scope(false); }
        } scope_reset { kpf30 };
        if (kpf30) llama_kpf30_target_scope(true);
        const int ret = llama_decode(ctx_tgt, batch_view);
        if (scope_reset.active) {
            llama_kpf30_target_scope(false);
            scope_reset.active = false;
        }
        if (kpf30) {
            SRV_INF("KPF30_END call=%" PRIu64 " rc=%d\n", kpf30_call, ret);
        }
        if (reset_rowexact.active) {
            llama_set_rowexact(ctx_tgt, false);
            reset_rowexact.active = false;
        }

        metrics.on_decoded(slots);

        if (ret != 0) {
            {
                std::string err;

                if (n_batch == 1 && ret == 1) {
                    // TODO: try to terminate only the largest active slot/sequence and continue with the rest
                    //       need to remove the tokens from the current batch too
                    err = "Context size has been exceeded.";
                }

                if (ret == -1) {
                    err = "Invalid input batch.";
                }

                if (ret < -1) {
                    // TODO: update slot state based on llama_memory_seq_pos_min() and llama_memory_seq_pos_max()
                    err = "Compute error.";
                }

                // TODO: handle ret == 2 (abort) when we start aborting

                if (!err.empty()) {
                    SRV_ERR("%s off = %d, n_batch = %d, ret = %d\n", err.c_str(), off, n_batch, ret);

                    for (auto & slot : slots) {
                        if (slot.is_processing()) {
                            send_error(slot, err);
                            slot.release();

                            // note: it's complicated to keep track of how much of the current batch has been
                            //       processed before the error occurred, so we simply clear the entire context
                            slot.prompt_clear();
                        }
                    }

                    // stop, do not retry with smaller batch size
                    throw std::runtime_error(err);
                }
            }

            // retry with half the batch size to try to find a free slot in the KV cache
            if (!try_clear_idle_slots()) {
                n_batch /= 2;
            }

            SRV_WRN("failed to find free space in the KV cache, retrying with smaller batch size, off = %d, n_batch = %d, ret = %d\n", off, n_batch, ret);

            return false; // retry with the updated n_batch
        }

        // AK-DTREE-1: pick the winning path and promote it before the drafter consumes the target features
        llama_batch proc_view = batch_view;
        const bool tree_round = spec_tree_resolve(off, batch_view, proc_view);

        // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
        //       for now, always re-evaluate for simplicity
        //       ref: https://github.com/ggml-org/llama.cpp/pull/22728#issuecomment-4400925384
        if (!tree_round && zos2.overlap_process && zos2_overlap_eligible(off, batch_view)) {
            // GPU-ZOS-2 C3: logits and extracted hidden states to the host first, then the drafter's feature
            // injection runs on the worker while post_decode samples the verification rows; post_decode joins it
            // (and rethrows its failure) before anything reads or writes ctx_dft or the speculative state.
            // overlap_process admits DFlash only. Its worker encodes/decodes/synchronizes ctx_dft, which
            // spec_init constructs separately from ctx_tgt; this target synchronization completes before submit,
            // so the worker can read target hidden states without synchronizing ctx_tgt concurrently. Keep this
            // ordering: concurrent llama_synchronize calls on one context race even when the stream is idle.
            llama_synchronize(ctx_tgt);
            zos2_worker.submit(spec.get(), batch_view);
        } else {
            scoped_timer t_process(t_zos2_process, n_zos2_process);
        if (!common_speculative_process(spec.get(), proc_view)) {
            SRV_ERR("%s", "failed to process speculative batch\n");

            // TODO: handle error
            throw std::runtime_error("failed to process speculative batch");
        }
        }

        // [KPF-64-SNAPSLOT-COPY] owed n-4 checkpoints, once the final prompt chunk of the slot is decoded (target
        // and drafter). A slot whose final token is not in this view waits for its view.
        if (snapslot_ckpt) {
            for (auto & slot : slots) {
                if (slot.snap_ckpt_n_tokens >= 0 && slot.i_batch >= off && slot.i_batch < off + batch_view.n_tokens) {
                    create_snapslot_checkpoint(slot);
                }
            }
        }

        // handle `n_cmpl > 1` tasks - when the main prompt is processed, activate all child tasks too
        for (auto & slot : slots) {
            if (slot.state == SLOT_STATE_DONE_PROMPT && slot.task->is_parent()) {
                std::vector<server_slot *> children;
                for (auto & other : slots) {
                    if (other.state == SLOT_STATE_WAIT_OTHER && slot.task->id == other.task->id_parent) {
                        children.push_back(&other);
                    }
                }

                // all children slots should already launched by launch_slots_with_parent_task()
                // copy state to the child slots
                for (auto & child : children) {
                    SLT_TRC(slot, " - copying state to child %d\n", child->id);

                    GGML_ASSERT(child->state == SLOT_STATE_WAIT_OTHER);

                    slot.copy_state_to(*child);
                    child->state = SLOT_STATE_DONE_PROMPT;
                }
            }
        }

        return true;
    }

    // Quantized recurrent targets are not currently batch-invariant: verifying
    // several draft tokens in one target decode can change greedy argmax versus
    // decoding the same tokens one at a time (llama.cpp issue #25618).  DSpark
    // therefore verifies greedy recurrent requests serially until the kernels
    // can prove the stronger batch-invariance property.  Only accepted draft
    // tokens are decoded, so rejected tokens never enter recurrent state.
    // INF-70 E2a: LLAMA_SPEC_EXACT=serial routes every drafter through this path
    // at temp 0 (see use_serial_speculative_verify); nothing here is DSpark-specific.
    //
    // DS41-T4.1.2: when out_probs is non-null, one capture per accepted token is appended (same order
    // as the returned tokens) holding the TARGET model's prob/top-n_probs at the row that produced it.
    // Each step re-decodes ctx_tgt and overwrites its logits, so the capture has to happen inside the
    // loop -- right after sampling, before the next llama_decode -- exactly as the plain (non-
    // speculative) path calls populate_token_probs() on the row it just sampled.
    //
    // Every llama_decode() below replaces the logits of the shared batch, so with more than one busy slot
    // a serial decode destroys the rows the other slots have not read yet. post_decode() therefore takes
    // each serial slot's first sample from the shared batch (serial_first_sample) before any serial decode
    // runs, and verifies the batched slots first; this function only decodes from the second token on.
    struct serial_first_sample {
        bool                                 valid = false;
        llama_token                          id    = LLAMA_TOKEN_NULL;
        std::vector<completion_token_output> probs;
    };

    llama_token serial_sample_row(server_slot & slot, int32_t tok_idx, std::vector<completion_token_output> * out_probs) {
        // SPEC-PIT.1 diag: the device-greedy path leaves the candidates unpopulated, so take the chain
        const bool pit_diag = common_spec_pit_diag_enabled();
        llama_token id;
        {
            scoped_timer timer(t_sampl, n_sampl);
            id = pit_diag ? common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, tok_idx)
                          : common_sampler_sample_device_greedy(slot.smpl.get(), slot.ctx_tgt, tok_idx);
        }

        common_sampler_accept(slot.smpl.get(), id, true);

        if (out_probs != nullptr) {
            // logits row tok_idx is still the one id was sampled from: the next
            // llama_decode has not run yet.
            completion_token_output cap;
            cap.tok  = id;
            cap.prob = 1.0f;
            if (pit_diag) {
                cap.has_pit = common_sampler_compute_pit(common_sampler_get_candidates(slot.smpl.get(), false), id,
                                                         &cap.pit_prob, &cap.sum_smaller_probs);
            }
            if (slot.task->params.sampling.n_probs > 0) {
                populate_token_probs(slot, cap, slot.task->params.post_sampling_probs, params_base.special, tok_idx);
            }
            out_probs->push_back(std::move(cap));
        }

        return id;
    }

    llama_tokens sample_and_accept_dspark_serial(server_slot & slot, serial_first_sample & first,
                                                 std::vector<completion_token_output> * out_probs = nullptr) {
        GGML_ASSERT(use_serial_speculative_verify(slot));
        GGML_ASSERT(first.valid);
        GGML_ASSERT(!slot.spec_draft.empty());
        GGML_ASSERT(slot.spec_i_batch.size() == 1);

        const llama_tokens draft = slot.spec_draft;
        const llama_pos pos_first = slot.prompt.tokens.pos_next() - (llama_pos) draft.size() - 1;

        llama_tokens accepted;
        accepted.reserve(draft.size() + 1);

        server_batch serial_batch;
        serial_batch.init(1);

        for (size_t i = 0; i <= draft.size(); ++i) {
            llama_token id;
            if (i == 0) {
                id = first.id;
                if (out_probs != nullptr) {
                    *out_probs = std::move(first.probs);
                }
            } else {
                id = serial_sample_row(slot, 0, out_probs);
            }
            accepted.push_back(id);

            if (i == draft.size() || id != draft[i]) {
                break;
            }

            // phase switch: the remaining draft was proposed for the old phase (the first sample, taken by
            // post_decode, is also this sampler's last accepted token at i == 0)
            if (common_sampler_phase_switched(slot.smpl.get())) {
                break;
            }

            // The sampled token matched draft[i]. Decode it alone to obtain the
            // logits for the next verification step with vanilla reduction order.
            serial_batch.clear();
            const bool add_ok = serial_batch.add(slot.id, draft[i], pos_first + (llama_pos) i + 1, true);
            GGML_ASSERT(add_ok);
            serial_batch.render();

            if (const char * obs = std::getenv("LLAMA_KPF30_MIXED_BLOCKS"); obs && std::strcmp(obs, "1") == 0) {
                SRV_INF("%s", "KPF30_UNSCOPED_TARGET kind=serial_verify\n");
            }
            const int ret = llama_decode(slot.ctx_tgt, serial_batch.batch);
            metrics.on_decoded(slots);
            if (ret != 0) {
                throw std::runtime_error(string_format(
                        "serial DSpark target verification failed at draft token %zu: llama_decode returned %d",
                        i, ret));
            }

            if (!common_speculative_process(spec.get(), serial_batch.batch)) {
                throw std::runtime_error("failed to process serial DSpark target verification token");
            }
        }

        slot.spec_i_batch.clear();
        return accepted;
    }

    // INF-70 E2a: the literal "option (a)" shapes, LLAMA_SPEC_EXACT=drop|redecode. Runs after a batched
    // verification that accepted every draft token and took its bonus from the batch's last row. On a
    // FULL-rollback context the only way to obtain a row that was not computed inside a multi-token batch
    // is to restore the pre-round checkpoint and decode again, so both shapes pay a restore plus a
    // prefix re-decode per fully accepted round; 'redecode' adds one single-token decode for the bonus.
    // Returns false and leaves the round untouched when it cannot handle it (the caller proceeds as stock).
    // Like the serial path, this decodes inside post_decode and therefore assumes -np 1.
    bool spec_exact_bonus(server_slot & slot, llama_tokens & accepted, common_sampler_ptr & smpl_save) {
        const auto & draft = slot.spec_draft;
        const size_t n_draft = draft.size();

        if (accepted.size() != n_draft + 1) {
            return false; // a rejection round: the batched path's own rollback handles it
        }

        // V15P1: StopHarm reads the hidden/logits rows of this round's verify batch, which the re-decode below
        // would overwrite; such slots keep the stock bonus row
        if (slot.stopharm) {
            return false;
        }

        if (slot.spec_ckpt.empty() || params_base.n_parallel != 1 || !smpl_save) {
            if (!spec_exact_warned) {
                SLT_WRN(slot, "%s", "LLAMA_SPEC_EXACT drop/redecode needs a speculative checkpoint and -np 1; using the stock bonus row\n");
                spec_exact_warned = true;
            }
            return false;
        }

        const auto & ckpt = slot.spec_ckpt;
        const llama_pos pos_first = slot.prompt.tokens.pos_next() - (llama_pos) n_draft - 1; // position of slot.sampled

        GGML_ASSERT(ckpt.pos_max + 1 == pos_first && "speculative checkpoint does not end right before the sampled token");

        // 1. back to the state before this round's verification batch, target and draft contexts alike
        GGML_ASSERT(ckpt.load_tgt(slot.ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
        common_context_seq_rm(slot.ctx_tgt, slot.id, ckpt.pos_max + 1, -1);
        if (slot.ctx_dft) {
            GGML_ASSERT(ckpt.load_dft(slot.ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
            common_context_seq_rm(slot.ctx_dft, slot.id, ckpt.pos_max + 1, -1);
        }

        auto decode = [&](server_batch & sb, const char * what) {
            sb.render();
            if (const char * obs = std::getenv("LLAMA_KPF30_MIXED_BLOCKS"); obs && std::strcmp(obs, "1") == 0) {
                SRV_INF("%s", "KPF30_UNSCOPED_TARGET kind=spec_exact\n");
            }
            const int ret = llama_decode(slot.ctx_tgt, sb.batch);
            metrics.on_decoded(slots);
            if (ret != 0) {
                throw std::runtime_error(string_format("LLAMA_SPEC_EXACT %s decode failed: llama_decode returned %d", what, ret));
            }
            if (!common_speculative_process(spec.get(), sb.batch)) {
                throw std::runtime_error(string_format("LLAMA_SPEC_EXACT %s: failed to process speculative batch", what));
            }
            slot.n_spec_exact_extra += sb.size();
        };

        // 2. the sampled token and all but the last verified draft token, again, as one batch
        {
            server_batch b;
            b.init((int32_t) n_draft + 1);
            bool add_ok = b.add(slot.id, slot.sampled, pos_first, true);
            for (size_t i = 0; i + 1 < n_draft; ++i) {
                add_ok &= b.add(slot.id, draft[i], pos_first + (llama_pos) i + 1, true);
            }
            GGML_ASSERT(add_ok);
            decode(b, "prefix");
        }

        // the sampler saw the batched bonus: rewind to the pre-round clone and replay the kept tokens
        slot.smpl = std::move(smpl_save);
        accepted.pop_back(); // the batched bonus row is never emitted
        for (const llama_token id : accepted) {
            common_sampler_accept(slot.smpl.get(), id, true);
        }

        if (spec_exact == SPEC_EXACT_REDECODE) {
            // 3. the last verified token alone: the bonus row is now a single-token decode
            server_batch b1;
            b1.init(1);
            const bool add_ok = b1.add(slot.id, draft[n_draft - 1], pos_first + (llama_pos) n_draft, true);
            GGML_ASSERT(add_ok);
            decode(b1, "bonus");

            llama_token id;
            {
                scoped_timer timer(t_sampl, n_sampl);
                id = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, 0);
            }
            common_sampler_accept(slot.smpl.get(), id, true);
            accepted.push_back(id);
        }

        SLT_DBG(slot, "spec_exact %s: n_draft = %zu, emitted this round = %zu, extra target tokens so far = %d\n",
                spec_exact_mode_name(spec_exact), n_draft, accepted.size(), slot.n_spec_exact_extra);

        return true;
    }

    void post_decode(int32_t n_batch_tokens, int32_t off, llama_batch & batch_view) {
        // GPU-ZOS-2 C3: however post_decode exits, an in-flight worker job is joined first (no-op otherwise)
        struct zos2_join_guard {
            server_context_impl & ctx;
            ~zos2_join_guard() {
                if (ctx.zos2_worker.in_flight) {
                    int64_t t_unused = 0;
                    if (!ctx.zos2_worker.join(t_unused)) {
                        SRV_ERR("%s", "GPU-ZOS-2: speculative process job failed (joined on an error path)\n");
                    }
                }
            }
        } zos2_guard { *this };

        // for checking if a given batch index is inside batch_view
        auto is_inside_view = [&](int32_t idx) {
            return idx >= off && idx < off + n_batch_tokens;
        };

        // TODO @ngxson : it's tricky to make sub-batch compatible with common_sampler_sample_and_accept_n,
        // so for now we will throw an error in this case: https://github.com/ggml-org/llama.cpp/issues/24840
        iterate(slots, [&](server_slot & slot) {
            for (auto & i : slot.spec_i_batch) {
                if (!is_inside_view(i)) {
                    throw std::runtime_error(string_format("speculative batch index %d is not inside the current sub-batch [%d, %d)", i, off, off + n_batch_tokens));
                }
            }
        });

        auto accept_special_token = [&](server_slot & slot, llama_token token) {
            return params_base.special ||
                slot.task->params.sampling.preserved_tokens.find(token) != slot.task->params.sampling.preserved_tokens.end();
        };

        iterate(slots, [&](server_slot & slot) {
            // optionally send prompt processing progress
            if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->params.stream && slot.task->params.return_progress) {
                    send_partial_response(slot, {}, true);
                }
            }

            if (!is_inside_view(slot.i_batch)) {
                // the required token not in this sub-batch, skip
                return;
            }

            if (slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->type == SERVER_TASK_TYPE_EMBEDDING) {
                    // prompt evaluated for embedding
                    send_embedding(slot, batch_view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_RERANK) {
                    send_rerank(slot, batch_view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                GGML_ASSERT(slot.task->need_sampling());

                // [KPF-15] `checkpoint_at: [-1]` (or the prompt length): the state after the whole prompt exists
                // only now, after its last chunk is decoded
                maybe_create_end_checkpoint(slot);

                // Only after successful decode of an entirely cold prompt may its
                // exact text become provenance for one later reuse attempt.
                if (slot.n_prompt_tokens_cache == 0 && n_swa > 0 && !params_base.ctx_shift &&
                    !ctx_dft && !spec && !mctx && slot.lora.empty() &&
                    !slot.task->is_parent() && !slot.task->is_child() &&
                    slot.task->params.n_cache_reuse == 0 && !slot.prompt.tokens.has_mtmd) {
                    slot.swa_cold_prefix = slot.prompt.tokens.get_text_tokens();
                }

                // prompt evaluated for next-token prediction
                slot.state = SLOT_STATE_GENERATING;
                slot.gen_ckpt.begin_generation(slot.prompt.n_tokens(), gen_ckpt_config());

                if (slot.spec) { // a phase change can enable batched verification later
                    common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens());
                }
            } else if (slot.state != SLOT_STATE_GENERATING) {
                return;
            }

            if (slot.can_speculate() && !slot.spec_draft.empty()) {
                return; // sample using speculative decoding
            }

            // shifted according to the current sub-batch
            const int tok_idx = slot.i_batch - off;

            // SPEC-PIT.1 diag: the device-greedy path leaves the candidates unpopulated, so take the chain
            const bool pit_diag = common_spec_pit_diag_enabled();
            llama_token id = LLAMA_TOKEN_NULL;
            auto * sh = slot.stopharm.get();
            float entropy = 0;
            if (sh) {
                // V15P1: the same step the speculative verify walk takes per row (common_stopharm_walk_verify)
                common_stopharm_step_event ev;
                std::string err;
                if (!sh->begin_step(slot.stopharm_mode, stopharm_probe, slot.stopharm_tau, stopharm_suffix,
                                    [&]() { return llama_get_stopharm_tap_hidden(ctx_tgt, tok_idx); },
                                    llama_get_logits_ith(ctx_tgt, tok_idx), llama_vocab_n_tokens(vocab),
                                    ev, id, entropy, err)) {
                    send_error(*slot.task, err);
                    slot.release();
                    return;
                }
            }
            const bool forced = id != LLAMA_TOKEN_NULL;
            if (!forced) {
                scoped_timer timer(t_sampl, n_sampl);
                id = pit_diag ? common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, tok_idx)
                              : common_sampler_sample_device_greedy(slot.smpl.get(), slot.ctx_tgt, tok_idx);
            }
            if (sh) {
                sh->on_token(entropy, common_token_to_piece(ctx_tgt, id, true));
            }

            slot.i_batch = -1;

            common_sampler_accept(slot.smpl.get(), id, true);

            // here we have synchronized the llama_context (due to the sampling above), so we can do time measurement
            const int64_t t_now = ggml_time_us();

            slot.n_decoded += 1;

            if (slot.n_decoded == 1) {
                slot.t_start_generation = t_now;
                slot.t_print_last = t_now;
                slot.n_decoded_last = 0;
                slot.t_prompt_processing = (slot.t_start_generation - slot.t_start_process_prompt) / 1e3;
                metrics.on_prompt_eval(slot);
            }

            slot.t_token_generation = std::max<int64_t>(1, t_now - slot.t_start_generation) / 1e3;

            completion_token_output result;
            result.tok          = id;
            result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, forced || accept_special_token(slot, result.tok));
            result.prob         = 1.0f; // TODO: set it here instead of doing inside populate_token_probs

            if (!forced && pit_diag) {
                result.has_pit = common_sampler_compute_pit(common_sampler_get_candidates(slot.smpl.get(), false), id,
                                                            &result.pit_prob, &result.sum_smaller_probs);
            }

            if (!forced && slot.task->params.sampling.n_probs > 0) {
                populate_token_probs(slot, result, slot.task->params.post_sampling_probs, params_base.special, tok_idx);
            }

            if (!process_token(result, slot)) {
                // release slot because of stop condition
                slot.print_timings();
                send_final_response(slot);
                checkpoint_after_generation(slot);
                metrics.on_prediction(slot);
                slot.release();

                return;
            }

            checkpoint_during_generation(slot, result.text_to_send);

            slot.print_timings_tg();
        });

        // GPU-ZOS-2 C3: phase 1 -- verification sampling of every speculating slot, in slot order, while the worker
        // injects step k's features into ctx_dft; then the join. Phase 2 is the loop below, unchanged except that it
        // takes phase 1's result. Only the interleaving across independent slots changes: phase 2 of a slot never
        // writes the ctx_tgt logits that phase 1 of a later slot reads.
        bool zos2_phase1 = false;
        if (zos2.overlap_process && zos2_worker.in_flight) {
            zos2_phase1 = true;

            if (zos2_pre.size() < slots.size()) {
                zos2_pre.resize(slots.size());
            }
            for (auto & pre : zos2_pre) {
                pre.valid = false;
                pre.accepted.clear();
                pre.smpl_save.reset();
            }

            iterate(slots, [&](server_slot & slot) {
                if (slot.state != SLOT_STATE_GENERATING || !slot.can_speculate() || slot.spec_draft.empty()) {
                    return;
                }
                if (slot.spec_is_replay) {
                    return; // INF50: a replay round re-accepts in phase 2, never re-verifies
                }
                if (slot.stopharm) {
                    return; // V15P1: unreachable (need_save), phase 2 verifies with a saved sampler + verify rows
                }

                GGML_ASSERT(slot.spec_i_batch.size() == slot.spec_draft.size() + 1);

                auto & pre = zos2_pre.at(slot.id);

                // the overlap predicate guarantees need_save == false; without lazy-save the clone still runs (and is
                // timed) so that the overlap-process arm alone keeps the champion's work
                if (!zos2.lazy_save) {
                    scoped_timer t_clone(t_zos2_clone, n_zos2_clone);
                    pre.smpl_save.reset(common_sampler_clone(slot.smpl.get()));
                }

                pre.accepted = zos2_verify_rows(slot);
                pre.valid    = true;
            });

            int64_t t_process_wrk = 0;
            bool    ok_process    = false;
            {
                scoped_timer t_join(t_zos2_join_wait, n_zos2_join_wait);
                ok_process = zos2_worker.join(t_process_wrk);
            }
#ifdef DEBUG_TIMINGS
            t_zos2_process_wrk += t_process_wrk;
            n_zos2_process_wrk += 1;
#else
            GGML_UNUSED(t_process_wrk);
#endif
            if (!ok_process) {
                SRV_ERR("%s", "failed to process speculative batch\n");

                throw std::runtime_error("failed to process speculative batch");
            }
        }

        const auto is_speculating = [](const server_slot & slot) {
            return slot.state == SLOT_STATE_GENERATING && slot.can_speculate() && !slot.spec_draft.empty();
        };

        // serial verification decodes one token at a time and overwrites the shared batch's logits, so read
        // every serial slot's first row now, before the first of those decodes.
        std::vector<serial_first_sample> serial_first(slots.size());
        iterate(slots, [&](server_slot & slot) {
            if (!is_speculating(slot) || !use_serial_speculative_verify(slot)) {
                return;
            }

            GGML_ASSERT(slot.spec_i_batch.size() == 1);

            auto & first = serial_first.at(slot.id);
            first.id    = serial_sample_row(slot, slot.spec_i_batch.front() - off,
                                            slot.task->params.sampling.n_probs > 0 || common_spec_pit_diag_enabled() ? &first.probs : nullptr);
            first.valid = true;
        });

        // speculative decoding - main model sample and accept
        const auto verify_and_accept = [&](server_slot & slot) {
            // save the original draft size
            const size_t n_draft = slot.spec_draft.size();

            GGML_ASSERT(n_draft > 0);

            // TD-1d.2: the speculative-accept path used to leave every accepted token's
            // probabilities unset (result.prob = 1.0f, result.probs empty), regardless of
            // n_probs -- so a request combining speculative decoding with n_probs silently
            // got no probabilities for ~all of its tokens (only tokens sampled outside of
            // speculation, if any, went through populate_token_probs). These come from the
            // TARGET model's distribution at the verified position, never the draft's.
            const bool want_probs             = slot.task->params.sampling.n_probs > 0;
            const bool want_post_sampling_dist = want_probs && slot.task->params.post_sampling_probs;
            // SPEC-PIT.1 diag (LLAMA_SPEC_PIT_DIAG=1): capture the target post-chain dists regardless of n_probs
            const bool pit_diag  = common_spec_pit_diag_enabled();
            const bool want_dist = want_post_sampling_dist || pit_diag;

            // ctx_tgt logits row used to accept each token (raw-logits probabilities); valid
            // until the next llama_decode(), which is why it's captured before spec_i_batch
            // is cleared below.
            std::vector<int32_t> verify_idxs;
            // sorted post-chain candidate snapshot per accepted token (post-sampling
            // probabilities); the live sampler can't be replayed after the fact because it
            // has already accepted every token through the end of the round.
            std::vector<std::vector<llama_token_data>> verify_dists;
            // DS41-T4.1.2: per-token captures from the serial verify loop (one per accepted token).
            std::vector<completion_token_output> serial_probs;

            // SPEC-STALE-1 (b): this round's rollback and verify mode, read by the stop trim after the emit loop
            uint32_t n_rollback_round = 0;
            bool     serial_round     = false;

            // verify and try to accept the draft
            {
                const bool serial_verify = use_serial_speculative_verify(slot);
                llama_tokens accepted;
                bool exact_handled = false; // INF-70 E2a: drop/redecode already restored and re-decoded

                // save the sampler state only for the parallel path, where a
                // checkpoint restore may need to replay verification.
                common_sampler_ptr smpl_save;
                if (serial_verify) {
                    // TD-1d.2 / DS41-T4.1.2: the serial verify path re-decodes ctx_tgt one token
                    // at a time, overwriting its own logits every step, so it captures n_probs
                    // inside its own loop (pre- or post-sampling, as the request asks).
                    accepted = sample_and_accept_dspark_serial(slot, serial_first.at(slot.id), want_probs || pit_diag ? &serial_probs : nullptr);
                    GGML_ASSERT(!want_probs || serial_probs.size() == accepted.size());
                    common_speculative_log_round(spec.get(), slot.id, n_draft, accepted.size() - 1);
                } else if (zos2_phase1 && zos2_pre.at(slot.id).valid) {
                    // GPU-ZOS-2 C3 phase 2: phase 1 cloned (unless lazy-save) and sampled exactly as the branch below
                    // would; want_probs is false and spec_exact is off under the overlap predicate
                    auto & pre = zos2_pre.at(slot.id);
                    smpl_save = std::move(pre.smpl_save);
                    accepted  = std::move(pre.accepted);
                    pre.valid = false;
                    slot.spec_i_batch.clear();
                    common_speculative_log_round(spec.get(), slot.id, n_draft, accepted.size() - 1);
                } else {
                    if (zos2.lazy_save && !zos2_need_save(slot, n_draft)) {
                        // GPU-ZOS-2 C1: no path below can read smpl_save this round -- the checkpoint restore needs
                        // n_rollback > n_rs_seq on RS or a FULL context, and spec_exact_bonus needs drop/redecode --
                        // so the clone is skipped and smpl_save stays null (spec_exact_bonus treats null as "no").
                    } else {
                        scoped_timer t_clone(t_zos2_clone, n_zos2_clone);
                        smpl_save.reset(common_sampler_clone(slot.smpl.get()));
                    }

                    GGML_ASSERT(slot.spec_i_batch.size() == n_draft + 1);

                    // All consumers, including the sampler, index the same decode view.
                    if (slot.stopharm && off != 0) {
                        for (auto & idx : slot.spec_i_batch) {
                            idx -= off;
                        }
                    }
                    if (want_probs || slot.stopharm) {
                        verify_idxs = slot.spec_i_batch;
                    }

                    const bool can_rollback =
                        ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_PART ||
                        (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_draft <= llama_n_rs_seq(ctx_tgt));
                    std::vector<std::vector<llama_token_data>> * out_dists = want_dist ? &verify_dists : nullptr;
                    {
                        scoped_timer t_verify(t_zos2_verify, n_zos2_verify);
                    if (slot.spec_is_replay && slot.stopharm) {
                        // Re-accept the prefix even if this batch's draws differ. Forced tokens consume no draw.
                        auto & sh = *slot.stopharm;
                        GGML_ASSERT(sh.events.size() == n_draft);
                        size_t i = 0;
                        accepted = spec_replay_accept<llama_token>(verify_idxs, slot.spec_draft,
                            [&](int32_t row) {
                                if (i < n_draft && sh.events[i].forced) {
                                    return slot.spec_draft[i];
                                }
                                if (i == n_draft && sh.is_injecting_suffix(slot.stopharm_mode, sh.suffix_len)) {
                                    return stopharm_suffix[sh.suffix_pos];
                                }
                                const auto id = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, row);
                                if (out_dists) {
                                    const auto * cur = common_sampler_get_candidates(slot.smpl.get(), true);
                                    verify_dists.resize(i + 1);
                                    verify_dists[i].assign(cur->data, cur->data + cur->size);
                                }
                                return id;
                            },
                            [&](llama_token id) {
                                common_sampler_accept(slot.smpl.get(), id, true);
                                ++i;
                            });
                    } else if (slot.spec_is_replay) {
                        // upstream a14280f (#33373): every temperature, incl. temp 0 - the replayed tokens were
                        // accepted before the checkpoint restore; only the bonus row is sampled
                        accepted = server_accept_replay(slot.smpl.get(), slot.ctx_tgt, slot.spec_i_batch, slot.spec_draft);
                    } else if (zos2_greedy_fast_engaged(slot)) {
                        // GPU-ZOS-2 C2a: temp <= 0 and n_probs == 0, so the champion statement below takes its second
                        // branch with out_dists == nullptr; this returns exactly what that returns
                        accepted = common_sampler_sample_and_accept_n_greedy_fast(
                                slot.smpl.get(), slot.ctx_tgt, slot.spec_i_batch, slot.spec_draft,
                                &n_zos2_gf_fast, &n_zos2_gf_fallback);
                    } else if (!slot.spec_tree_rrs_tokens.empty()) {
                        // SPEC-DTREE-SAMPLED-V2: the tree resolve's RRS walk already decided and accepted this round
                        accepted = std::move(slot.spec_tree_rrs_tokens);
                        slot.spec_tree_rrs_tokens.clear();
                        if (want_dist) {
                            verify_dists = std::move(slot.spec_tree_rrs_dists);
                        }
                        slot.spec_tree_rrs_dists.clear();
                        slot.smpl = std::move(slot.spec_tree_rrs_smpl);
                    } else {
                    accepted = can_rollback && slot.sampling_temp() > 0.0f &&
                                    slot.spec_dists.size() == slot.spec_draft.size()
                        ? common_sampler_sample_and_accept_n(
                                slot.smpl.get(), slot.ctx_tgt, slot.spec_i_batch, slot.spec_draft, slot.spec_dists,
                                false, out_dists)
                        : common_sampler_sample_and_accept_n(
                                slot.smpl.get(), slot.ctx_tgt, slot.spec_i_batch, slot.spec_draft,
                                false, out_dists);
                    }
                    }
                    slot.spec_i_batch.clear();
                    if (!slot.stopharm) {
                        common_speculative_log_round(spec.get(), slot.id, n_draft, accepted.size() - 1);
                    }

                    if (spec_exact == SPEC_EXACT_DROP || spec_exact == SPEC_EXACT_REDECODE) {
                        exact_handled = spec_exact_bonus(slot, accepted, smpl_save);

                        if (exact_handled && spec_exact == SPEC_EXACT_REDECODE) {
                            // the bonus row was rewound and redecoded from scratch (see
                            // spec_exact_bonus): the pre-redecode capture above no longer
                            // corresponds to ctx_tgt's current state for that row, but the
                            // kept prefix rows are untouched and stay valid.
                            if (verify_idxs.size() == n_draft + 1) {
                                verify_idxs.resize(n_draft);
                            }
                            if (verify_dists.size() == n_draft + 1) {
                                verify_dists.resize(n_draft);
                            }
                        }
                    }
                }

                GGML_ASSERT(accepted.size() >= 1);

                // Cut the block before tree commit, rollback accounting and drafter acceptance.
                if (auto * sh = slot.stopharm.get()) {
                    GGML_ASSERT(!serial_verify && smpl_save && verify_idxs.size() == n_draft + 1);

                    auto & sh_events = sh->events;
                    const size_t first = slot.spec_is_replay ? n_draft : 0;
                    GGML_ASSERT(!slot.spec_is_replay || (sh_events.size() == first && accepted.size() == first + 1));

                    const int32_t n_vocab_sh = llama_vocab_n_tokens(vocab);
                    int32_t i_forced = -1;
                    std::string err;
                    const bool ok = common_stopharm_walk_verify(*sh, slot.stopharm_mode, stopharm_probe,
                        slot.stopharm_tau, stopharm_suffix, accepted, first, sh_events,
                        [&](size_t i) { return llama_get_stopharm_tap_hidden(ctx_tgt, verify_idxs[i]); },
                        [&](size_t i) { return llama_get_logits_ith(ctx_tgt, verify_idxs[i]); },
                        n_vocab_sh,
                        [&](int32_t tok) { return common_token_to_piece(ctx_tgt, tok, true); },
                        i_forced, err);
                    if (!ok) {
                        slot.prompt_clear(); // the uncommitted verify rows cannot be reused
                        send_error(*slot.task, err);
                        slot.release();
                        return;
                    }
                    if (!slot.spec_is_replay) {
                        common_speculative_log_round(spec.get(), slot.id, n_draft, accepted.size() - 1);
                    }
                    if (i_forced >= 0) {
                        verify_idxs.resize(accepted.size());
                        if (verify_dists.size() > accepted.size()) {
                            verify_dists.resize(accepted.size());
                        }
                    }
                }

                // [AK-DTREE-2] batch-mode tree round: commit exactly the anchor + the drafts the sampler accepted
                if (!slot.spec_tree_cols_pending.empty()) {
                    const size_t n_keep = std::min(accepted.size(), slot.spec_tree_cols_pending.size());
                    if (!llama_memory_tree_accept(llama_get_memory(ctx_tgt), slot.id, slot.spec_tree_cols_pending.data(), (int32_t) n_keep)) {
                        SLT_ERR(slot, "%s", "llama_memory_tree_accept failed\n");
                    }
                    slot.spec_tree_cols_pending.clear();
                }

                const uint32_t n_rollback = slot.spec_draft.size() + 1 - accepted.size();
                n_rollback_round = n_rollback;
                serial_round     = serial_verify;

                const bool use_ckpt_tgt =
                    !serial_verify && (
                        ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                        (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_rollback > llama_n_rs_seq(ctx_tgt)));

                // check for partial draft acceptance
                if (n_rollback > 0 && !exact_handled) {
                    if (use_ckpt_tgt) {
                        if (trace > 0) {
                            SLT_INF(slot, "accepted %2zu/%2zu draft tokens (restore checkpoint)\n", accepted.size() - 1, slot.spec_draft.size());
                        }

                        // partial acceptance is not supported by the context -> truncate the draft and restore the state
                        slot.spec_is_replay = true;
                        slot.spec_draft = std::move(accepted);
                        slot.spec_dists.clear();
                        if (slot.stopharm) {
                            slot.spec_tree_cols = 0; // replay only the committed chain
                        }

                        const auto & ckpt = slot.spec_ckpt;

                        SLT_DBG(slot, "restoring speculative checkpoint (pos_min = %d, pos_max = %d, size = %zu)\n", ckpt.pos_min, ckpt.pos_max, ckpt.size());

                        {
                            GGML_ASSERT(ckpt.load_tgt(slot.ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));

                            common_context_seq_rm(slot.ctx_tgt, slot.id, ckpt.pos_max + 1, -1);
                        }

                        if (slot.ctx_dft) {
                            GGML_ASSERT(ckpt.load_dft(slot.ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));

                            common_context_seq_rm(slot.ctx_dft, slot.id, ckpt.pos_max + 1, -1);
                        }

                        slot.prompt.tokens.keep_first(ckpt.n_tokens);
                        if (zos2.lazy_save || zos2_phase1) {
                            // GPU-ZOS-2: unreachable by the need_save / overlap predicates; fail loudly if not
                            GGML_ASSERT(smpl_save && "GPU-ZOS-2: checkpoint restore without a saved sampler");
                        }
                        slot.smpl = std::move(smpl_save);

                        // INF50: observe-only rollback-streak watchdog. The restore above is complete and
                        // consistent; the replay draft is NOT dropped or edited here. A trip fails the request
                        // loudly instead of letting a no-progress restore loop spin.
                        if (slot.spec_replay_wd.on_restore(ckpt.n_tokens)) {
                            const std::string why = string_format(
                                "speculative replay livelock: %d consecutive checkpoint restores at n_tokens = %d "
                                "with no progress (LLAMA_SPEC_REPLAY_WATCHDOG_MAX = %d)",
                                slot.spec_replay_wd.streak, (int) ckpt.n_tokens, slot.spec_replay_wd.max_streak);
                            SLT_ERR(slot, "%s\n", why.c_str());
                            send_error(slot, why, ERROR_TYPE_SERVER);
                            slot.release();
                        }

                        return;
                    }
                }

                // Rewind only on commit. A restore needs the original clone, and a replay
                // already injecting the suffix skipped both forced draws above.
                if (slot.stopharm && slot.stopharm->events.back().forced && slot.stopharm->suffix_pos == 1) {
                    const auto & main = slot.stopharm->tree_main.empty() ? slot.spec_draft : slot.stopharm->tree_main;
                    bool use_q = !slot.spec_is_replay && slot.sampling_temp() > 0.0f &&
                        common_dtree_rrs_q_ok(slot.spec_dists.size(), main.size(),
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_PART,
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS, llama_n_rs_seq(ctx_tgt));
                    slot.smpl = std::move(smpl_save);
                    for (size_t i = 0; i < accepted.size(); ++i) {
                        if (!slot.stopharm->events[i].forced) {
                            if (use_q && i < main.size()) {
                                bool acc;
                                common_sampler_spec_reject_step(slot.smpl.get(), ctx_tgt, verify_idxs[i],
                                                                main[i], slot.spec_dists[i], &acc);
                                use_q = accepted[i] == main[i];
                            } else {
                                common_sampler_sample(slot.smpl.get(), ctx_tgt, verify_idxs[i]);
                            }
                        }
                        common_sampler_accept(slot.smpl.get(), accepted[i], true);
                    }
                }

                if (trace > 0) {
                    SLT_INF(slot, "accepted %2zu/%2zu draft tokens\n", accepted.size() - 1, n_draft);
                }

                common_speculative_accept(spec.get(), slot.id, accepted.size() - 1);

                slot.spec_draft = std::move(accepted);
                slot.spec_dists.clear();
            }

            const int64_t t_now = ggml_time_us();

            const auto ids = std::move(slot.spec_draft);

            slot.t_token_generation = std::max<int64_t>(1, t_now - slot.t_start_generation) / 1e3;

            // update how many tokens out of those tested were accepted
            // (a replay round's last replayed token is the target's own correction, not an accepted draft)
            size_t n_accepted = ids.size() - 1;
            if (slot.spec_is_replay && n_accepted > 0) {
                n_accepted--;
            }
            slot.spec_is_replay = false;
            slot.spec_replay_wd.on_commit(ids.size());

            slot.n_draft_accepted += n_accepted;
            slot.n_draft_verif_steps += 1;

            // AK-DTREE-1 auto: time of the whole round (draft + verify + accept) and the tokens it emitted
            if (slot.spec_tree_arm >= 0) {
                // the used arm's count is the real emission; narrower arms come from spec_tree_resolve (chain
                // rounds have no alternatives: only arm 0 is known)
                int32_t emit[common_dtree_auto::N_ARMS] = { -1, -1, -1 };
                for (int32_t k = 0; k < common_dtree_auto::N_ARMS; ++k) {
                    emit[k] = k < slot.spec_tree_arm ? slot.spec_tree_emit[k] : -1;
                }
                emit[slot.spec_tree_arm] = (int32_t) ids.size();
                slot.spec_tree_auto.observe(slot.spec_tree_arm, emit, t_now - slot.t_spec_tree_round,
                                            spec_tree_n_active(), slot.prompt.n_tokens());
                slot.spec_tree_arm = -1;
                for (auto & e : slot.spec_tree_emit) {
                    e = -1;
                }
            }

            if (slot.n_accepted_per_pos.empty()) {
                slot.n_accepted_per_pos.resize(common_speculative_n_max(&params_base.speculative), 0);
            }
            for (size_t i = 0; i < n_accepted && i < slot.n_accepted_per_pos.size(); ++i) {
                slot.n_accepted_per_pos[i]++;
            }

            // add accepted tokens to the prompt
            slot.prompt.tokens.keep_first(slot.prompt.n_tokens() - n_draft);
            slot.prompt.tokens.insert({ids.begin(), ids.end() - 1});

            slot.sampled = ids.back(); // last accepted token
            SLT_DBG(slot, "add accepted tokens: sampled=%d, ids.size=%zu, n_draft=%zu\n", slot.sampled, ids.size(), n_draft);

            // SPEC-STALE-1 (b) (upstream #32771 shape): the memory is trimmed ONCE per round, at the final position,
            // after the stop check -- a recurrent partial rollback can be done only once before the next decode
            auto trim_memory = [&]() {
                scoped_timer t_rollback(t_zos2_rollback, n_zos2_rollback);
                if (!llama_memory_seq_rm(llama_get_memory(slot.ctx_tgt), slot.id, slot.prompt.tokens.pos_next(), -1)) {
                    // never continue from the unrolled state: drop it and rebuild before the next decode
                    SLT_WRN(slot, "target memory refused the rollback to pos %d, scheduling a state rebuild\n", slot.prompt.tokens.pos_next());
                    common_context_seq_rm(slot.ctx_tgt, slot.id, -1, -1);
                    slot.rs_rebuild = true;
                }
                if (slot.ctx_dft) {
                    common_context_seq_rm(slot.ctx_dft, slot.id, slot.prompt.tokens.pos_next(), -1);
                }
            };

            // true when the target (and draft) can drop n_rb decoded positions by a position trim, i.e. OUR
            // use_ckpt_tgt predicate (n_rollback-based, serial verify exempt) is false for that rollback
            auto can_trim_by_pos = [&](uint32_t n_rb) {
                const bool ckpt_tgt = !serial_round && (
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                    (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_rb > llama_n_rs_seq(ctx_tgt)));
                const bool dft_full = slot.ctx_dft && ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
                return !ckpt_tgt && !dft_full;
            };

            scoped_timer t_emit(t_zos2_emit, n_zos2_emit);
            // OPT-176: coalesce this round's streamed tokens (no per-token metadata in the chunk)
            // (V15P1: never under StopHarm -- its per-token stop_harm_prob / stop_harm_triggered go on their own chunk)
            stream_batching = ids.size() > 1 && batch_stream_tokens_enabled() && slot.task->params.stream &&
                slot.task->params.sampling.n_probs == 0 && !slot.task->params.timings_per_token &&
                slot.task->params.res_type != TASK_RESPONSE_TYPE_OAI_RESP && !slot.stopharm;
            struct stream_batch_guard {
                server_context_impl & ctx;
                ~stream_batch_guard() { ctx.flush_stream_pending(); ctx.stream_batching = false; }
            } stream_guard{*this};
            std::string gen_ckpt_round_text;
            GGML_ASSERT(!slot.stopharm || slot.stopharm->events.size() == ids.size());
            for (size_t i = 0; i < ids.size(); ++i) {
                completion_token_output result;

                // V15P1: a forced close-suffix token is rendered with special pieces and carries no probabilities,
                // exactly as on the non-speculative path
                const bool forced = slot.stopharm && slot.stopharm->events[i].forced;

                result.tok          = ids[i];
                result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, forced || accept_special_token(slot, result.tok));
                result.prob         = 1.0f; // overwritten below when n_probs > 0 and a capture is available
                if (params_base.checkpoint_gen_boundaries && i + 1 < ids.size()) {
                    gen_ckpt_round_text.append(result.text_to_send);
                }

                // SPEC-PIT.1 diag: PIT masses from the target post-chain dist that verified this token
                if (pit_diag && !forced) {
                    if (i < serial_probs.size()) {
                        result.has_pit           = serial_probs[i].has_pit;
                        result.pit_prob          = serial_probs[i].pit_prob;
                        result.sum_smaller_probs = serial_probs[i].sum_smaller_probs;
                    } else if (i < verify_dists.size()) {
                        llama_token_data_array arr = { verify_dists[i].data(), verify_dists[i].size(), -1, false };
                        result.has_pit = common_sampler_compute_pit(&arr, result.tok, &result.pit_prob, &result.sum_smaller_probs);
                    }
                }

                // TD-1d.2: mirror populate_token_probs(), but from the TARGET-model
                // distribution captured at the moment this token was verified/accepted,
                // since by now slot.smpl has moved past every token in this round.
                if (want_probs && i < serial_probs.size()) {
                    // DS41-T4.1.2: serial verify captured this row in-loop (see
                    // sample_and_accept_dspark_serial); already post- or pre-sampling as requested.
                    result.prob     = serial_probs[i].prob;
                    result.probs    = std::move(serial_probs[i].probs);
                    result.pit_less = serial_probs[i].pit_less;
                    result.pit_tie  = serial_probs[i].pit_tie;
                } else if (want_post_sampling_dist && !forced && i < verify_dists.size()) {
                    const auto & cur_p = verify_dists[i];

                    if (slot.task->params.pit_probs) {
                        server_pit_masses(cur_p.data(), cur_p.size(), result.tok, result.pit_less, result.pit_tie);
                    }

                    for (const auto & cand : cur_p) {
                        if (cand.id == result.tok) {
                            result.prob = cand.p;
                            break;
                        }
                    }

                    const size_t n_probs_request = slot.task->params.sampling.n_probs;
                    const size_t n_top = std::min(cur_p.size(), n_probs_request);
                    result.probs.reserve(n_top);
                    for (size_t k = 0; k < n_top; ++k) {
                        // see populate_token_probs(): filter 0.0 probabilities for consistency
                        if (cur_p[k].p == 0.0f) {
                            break;
                        }
                        result.probs.push_back({
                            cur_p[k].id,
                            common_token_to_piece(ctx_tgt, cur_p[k].id, params_base.special),
                            cur_p[k].p
                        });
                    }
                } else if (want_probs && !forced && !want_post_sampling_dist && i < verify_idxs.size()) {
                    populate_token_probs(slot, result, false, params_base.special, verify_idxs[i]);
                }

                slot.n_decoded += 1;

                // V15P1: this token's StopHarm event, consumed by send_partial_response on this token's chunk
                if (auto * sh = slot.stopharm.get()) {
                    const auto & ev = sh->events[i];
                    sh->has_new_prob = ev.has_prob;
                    if (ev.has_prob) {
                        sh->last_prob      = ev.prob;
                        sh->last_triggered = ev.triggered;
                    }
                }

                if (!process_token(result, slot)) {
                    // generation stopped inside the accepted draft (stop string, EOG, n_predict): ids[i..n-2] are in
                    // prompt.tokens and decoded in the memory, but the non-speculative run never caches the stopping
                    // token or anything after it -- drop them so the slot cache matches spec-off
                    const size_t n_stale = ids.size() - 1 - i;
                    if (n_stale > 0 && can_trim_by_pos(n_rollback_round + (uint32_t) n_stale)) {
                        slot.prompt.tokens.keep_first(slot.prompt.n_tokens() - n_stale);
                        SLT_DBG(slot, "stop inside accepted draft: trimmed %zu stale tokens, n_tokens = %d\n", n_stale, slot.prompt.n_tokens());
                    }
                    trim_memory();

                    slot.print_timings();
                    flush_stream_pending();
                    stream_batching = false;
                    send_final_response(slot);
                    checkpoint_after_generation(slot);
                    metrics.on_prediction(slot);
                    slot.release();

                    return;
                }
            }

            trim_memory();
            checkpoint_during_generation(slot, gen_ckpt_round_text);

            slot.print_timings_tg();

            SLT_DBG(slot, "accepted %d/%d draft tokens, new n_tokens = %d\n", (int) ids.size() - 1, (int) n_draft, slot.prompt.n_tokens());
        };

        // batched slots read rows of the shared batch, so they go before any serial decode
        iterate(slots, [&](server_slot & slot) {
            if (is_speculating(slot) && !use_serial_speculative_verify(slot)) {
                verify_and_accept(slot);
            }
        });
        iterate(slots, [&](server_slot & slot) {
            if (is_speculating(slot) && use_serial_speculative_verify(slot)) {
                verify_and_accept(slot);
            }
        });
    }

    int get_slot_n_ctx() {
        return slots.back().n_ctx;
    }

    server_response_reader get_response_reader() {
        return server_response_reader(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
    }
};

//
// server_context (public API)
//

server_context::server_context() : impl(new server_context_impl()) {}
server_context::~server_context() = default;

bool server_context::load_model(common_params & params) {
    return impl->load_model(params);
}

void server_context::start_loop() {
    auto & params = impl->params_base;
    impl->queue_tasks.start_loop(params.sleep_idle_seconds * 1000);
}

void server_context::terminate() {
    impl->queue_tasks.terminate();
}

llama_context * server_context::get_llama_context() const {
    return impl->ctx_tgt;
}

server_response_reader server_context::get_response_reader() {
    return impl->get_response_reader();
}

server_context_meta server_context::get_meta() const {
    auto bos_id = llama_vocab_bos(impl->vocab);
    auto eos_id = llama_vocab_eos(impl->vocab);
    auto bos_token_str = bos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, bos_id, true) : "";
    auto eos_token_str = eos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, eos_id, true) : "";

    const char * ftype_name = llama_ftype_name(llama_model_ftype(impl->model_tgt));

    return server_context_meta {
        /* build_info             */ std::string(llama_build_info()),
        /* model_name             */ impl->model_name,
        /* model_aliases          */ impl->model_aliases,
        /* model_tags             */ impl->model_tags,
        /* model_path             */ impl->params_base.model.path,
        /* has_mtmd               */ impl->mctx != nullptr,
        /* has_inp_image          */ impl->chat_params.allow_image,
        /* has_inp_audio          */ impl->chat_params.allow_audio,
        /* has_inp_video          */ impl->chat_params.allow_video,
        /* json_ui_settings       */ impl->json_ui_settings,
        /* slot_n_ctx             */ impl->get_slot_n_ctx(),
        /* pooling_type           */ llama_pooling_type(impl->ctx_tgt),

        /* chat_params            */ impl->chat_params,
        /* chat_template_caps     */ common_chat_templates_get_caps(impl->chat_params.tmpls.get()),

        /* bos_token_str          */ bos_token_str,
        /* eos_token_str          */ eos_token_str,
        /* fim_pre_token          */ llama_vocab_fim_pre(impl->vocab),
        /* fim_sub_token          */ llama_vocab_fim_suf(impl->vocab),
        /* fim_mid_token          */ llama_vocab_fim_mid(impl->vocab),
        /* fim_pad_token          */ llama_vocab_fim_pad(impl->vocab),
        /* fim_rep_token          */ llama_vocab_fim_rep(impl->vocab),
        /* fim_sep_token          */ llama_vocab_fim_sep(impl->vocab),

        /* logit_bias_eog         */ impl->params_base.sampling.logit_bias_eog,

        /* model_vocab_type       */ llama_vocab_type(impl->vocab),
        /* model_vocab_n_tokens   */ llama_vocab_n_tokens(impl->vocab),
        /* model_n_ctx_train      */ llama_model_n_ctx_train(impl->model_tgt),
        /* model_n_embd_inp       */ llama_model_n_embd(impl->model_tgt),
        /* model_n_params         */ llama_model_n_params(impl->model_tgt),
        /* model_size             */ llama_model_size(impl->model_tgt),
        /* model_ftype            */ ftype_name,

        /* slot_fork_min_tokens   */ impl->params_base.slot_fork_min_tokens,
        /* slot_fork_mode         */ impl->slot_fork_mode == server_context_impl::SLOT_FORK_KV   ? "kv" :
                                     impl->slot_fork_mode == server_context_impl::SLOT_FORK_CKPT ? "checkpoint" : "none",
    };
}

// generator-like API for HTTP response generation
// may have bypass_sleep = true if the task does not use ctx_server
struct server_res_generator : server_res_spipe {
    server_response_reader rd;
    server_res_generator(server_queue & queue_tasks, server_response & queue_results, int sleep_idle_seconds, bool bypass_sleep = false)
            : rd(queue_tasks, queue_results, HTTP_POLLING_SECONDS) {
        // fast path in case sleeping is disabled
        bypass_sleep |= sleep_idle_seconds < 0;
        if (!bypass_sleep) {
            queue_tasks.wait_until_no_sleep();
        }
    }
    void ok(const json & response_data) {
        status = 200;
        data = safe_json_to_str(response_data);
    }
    void error(const json & error_data) {
        status = json_value(error_data, "code", 500);
        data = safe_json_to_str({{ "error", error_data }});
    }
};

void server_context::set_state_callback(server_state_callback_t callback) {
    impl->callback_state = std::move(callback);
    impl->queue_tasks.on_sleeping_state([this](bool sleeping) {
        if (sleeping) {
            impl->callback_state(SERVER_STATE_SLEEPING, {});
        }
        // for sleeping == false, event is emitted by load_model()
    });
}

//
// server_routes
//

std::unique_ptr<server_res_generator> server_routes::handle_completions_impl(
            const server_http_req & req,
            server_task_type type,
            const json & data,
            const std::vector<raw_buffer> & files,
            task_response_type res_type) {
    GGML_ASSERT(type == SERVER_TASK_TYPE_COMPLETION || type == SERVER_TASK_TYPE_INFILL);

    auto res = create_response();
    auto completion_id = gen_chatcmplid();
    auto & rd = res->rd;
    auto & params = this->params;

    res->set_req(&req); // will also set spipe if needed

    int32_t sse_ping_interval = params.sse_ping_interval;

    try {
        std::vector<server_task> tasks;

        const auto & prompt = data.at("prompt");
        // TODO: this log can become very long, put it behind a flag or think about a more compact format
        //SRV_DBG("Prompt: %s\n", prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());

        if (!params.path_prompts_log_dir.empty()) {
            const auto file_path = std::filesystem::path(params.path_prompts_log_dir) / string_format("%012" PRId64 ".txt", ggml_time_ms());
            std::ofstream f(file_path);
            if (f) {
                f << (prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());
            } else {
                SRV_ERR("failed to create %s\n", file_path.string().c_str());
            }
        }

        // process prompt
        std::vector<server_tokens> inputs;

        // chat-templated prompt: control-token spellings inside request data are tokenized as text
        const bool is_chat = res_type == TASK_RESPONSE_TYPE_OAI_CHAT || res_type == TASK_RESPONSE_TYPE_OAI_RESP ||
                             res_type == TASK_RESPONSE_TYPE_OAI_ASR  || res_type == TASK_RESPONSE_TYPE_ANTHROPIC;
        const auto chat_input_spans = is_chat && !params.chat_input_parse_special && prompt.is_string() ?
            chat_input_spans_from_json(data) : std::vector<std::pair<size_t, size_t>>();

        if (!chat_input_spans.empty()) {
            inputs.push_back(tokenize_chat_prompt(ctx_server.vocab, ctx_server.mctx, prompt.get<std::string>(), chat_input_spans, files));
        } else if (res_type != TASK_RESPONSE_TYPE_NONE && ctx_server.mctx != nullptr) {
            // This is the case used by OAI compatible chat path with MTMD. TODO It can be moved to the path below.
            inputs.push_back(process_mtmd_prompt(ctx_server.mctx, prompt.get<std::string>(), files));
        } else {
            // Everything else, including multimodal completions.
            inputs = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, true, true);
        }

        // tasks.reserve(inputs.size()); // TODO: this is inaccurate due to child tasks

        // message delimiters for checkpointing
        auto delimiters = common_chat_msg_delimiters_parse(json_value(data, "message_delimiters", json::array()));
        delimiters.tokenize(ctx_server.vocab);

        for (size_t i = 0; i < inputs.size(); i++) {
            server_task task = server_task(type);

            task.id = rd.get_new_id();

            task.tokens = std::move(inputs[i]);
            task.params = server_schema::eval_llama_cmpl_schema(
                    ctx_server.vocab,
                    params,
                    meta->slot_n_ctx,
                    meta->logit_bias_eog,
                    data);
            task.params.parse_stopharm(data);
            common_params_sampling_phase_from_json(task.params.sampling, data, llama_vocab_n_tokens(ctx_server.vocab));

            task.params.message_spans = task.tokens.find_message_spans(delimiters);

            // [P2] checkpoint_at {"message": k}, chat endpoints: rendered message prefixes, verified at token level
            if (!task.params.checkpoint_at_msg.empty() && data.contains("checkpoint_at_prefix_text") && !task.tokens.has_mtmd) {
                const int32_t n_tok = (int32_t) task.tokens.size();
                for (const auto & pre : data.at("checkpoint_at_prefix_text")) {
                    auto toks = tokenize_input_prompts(ctx_server.vocab, nullptr, pre, true, true);
                    if (toks.size() != 1) {
                        continue;
                    }
                    const int32_t n_pre = (int32_t) toks[0].size();
                    if (n_pre > 0 && n_pre <= n_tok && (int32_t) task.tokens.get_common_prefix(toks[0]) == n_pre) {
                        task.params.checkpoint_at.push_back(n_pre == n_tok ? -1 : n_pre);
                    } else {
                        SRV_WRN("checkpoint_at: a message prefix (%d tokens) does not end on a token boundary of the prompt, ignored\n", n_pre);
                    }
                }
                auto & ca = task.params.checkpoint_at;
                std::sort(ca.begin(), ca.end());
                ca.erase(std::unique(ca.begin(), ca.end()), ca.end());
            } else if (!task.params.checkpoint_at_msg.empty()) {
                // other endpoints: the message spans found from the template's role delimiters
                const auto & spans = task.params.message_spans.spans;
                const int32_t n_spans = (int32_t) spans.size();
                const int32_t n_tok   = (int32_t) task.tokens.size();
                for (const auto & [k_req, at_end] : task.params.checkpoint_at_msg) {
                    const int32_t k = k_req < 0 ? n_spans + k_req : k_req;
                    if (k < 0 || k >= n_spans) {
                        SRV_WRN("checkpoint_at: message %d out of range (%d spans), ignored\n", k_req, n_spans);
                        continue;
                    }
                    const int32_t pos = at_end ? (int32_t) (spans[k].pos + spans[k].len) : (int32_t) spans[k].pos;
                    if (pos > 0 && pos <= n_tok) {
                        task.params.checkpoint_at.push_back(pos == n_tok ? -1 : pos);
                    }
                }
                auto & ca = task.params.checkpoint_at;
                std::sort(ca.begin(), ca.end());
                ca.erase(std::unique(ca.begin(), ca.end()), ca.end());
            }

            task.id_slot = json_value(data, "id_slot", -1);
            sse_ping_interval = task.params.sse_ping_interval;

            // OAI-compat
            task.params.res_type          = res_type;
            task.params.oaicompat_cmpl_id = completion_id;
            task.params.oaicompat_model   = meta->model_name;

            // prepare child tasks
            if (task.params.n_cmpl > 1) {
                int n_children = task.params.n_cmpl - 1;
                for (int j = 0; j < n_children; j++) {
                    task.add_child(task.id, rd.get_new_id());
                }
            }

            tasks.push_back(std::move(task));
        }

        rd.post_tasks(std::move(tasks));
    } catch (const std::exception & e) {
        res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool stream = json_value(data, "stream", false);

    if (!stream) {
        // non-stream, wait for the results
        auto all_results = rd.wait_for_all(req.should_stop);
        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        } else {
            json arr = json::array();
            for (auto & res : all_results.results) {
                GGML_ASSERT(dynamic_cast<server_task_result_cmpl_final*>(res.get()) != nullptr);
                arr.push_back(res->to_json());
            }
            GGML_ASSERT(!arr.empty() && "empty results");
            if (arr.size() == 1) {
                // if single request, return single object instead of array
                res->ok(arr[0]);
            } else if (res_type == TASK_RESPONSE_TYPE_OAI_CHAT || res_type == TASK_RESPONSE_TYPE_OAI_CMPL) {
                // if multiple results in OAI format, we need to re-format them
                json & choices = arr[0]["choices"];
                for (size_t i = 1; i < arr.size(); i++) {
                    choices.push_back(std::move(arr[i]["choices"][0]));
                }
                res->ok(arr[0]);
            } else {
                // multi-results, non-OAI compat
                res->ok(arr);
            }
        }
    } else {
        // in streaming mode, the first error must be treated as non-stream response
        // this is to match the OAI API behavior
        // ref: https://github.com/ggml-org/llama.cpp/pull/16486#discussion_r2419657309
        auto first_result = rd.next(req.should_stop);
        if (first_result == nullptr) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }

        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }

        GGML_ASSERT(
            dynamic_cast<server_task_result_cmpl_partial*>(first_result.get()) != nullptr ||
            dynamic_cast<server_task_result_cmpl_final*>  (first_result.get()) != nullptr
        );

        // next responses are streamed
        // to be sent immediately
        json first_result_json = first_result->to_json();
        if (first_result_json == nullptr) {
            // Keep the SSE body observable while the first real token/error is pending.
            // A zero-byte initial chunk can be treated as an empty stream by clients.
            res->data = ":\n\n";
        } else if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
            res->data = format_anthropic_sse(first_result_json);
        } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
            res->data = format_oai_resp_sse(first_result_json);
        } else {
            res->data = format_oai_sse(first_result_json);
        }
        res->status = 200;
        res->content_type = "text/event-stream";
        res->set_next([res_this = res.get(), res_type, sse_ping_interval](std::string & output) -> bool {
            static auto format_error = [](task_response_type res_type, const json & res_json) {
                if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                    return format_anthropic_sse({
                        {"event", "error"},
                        {"data", res_json},
                    });
                } else {
                    return format_oai_sse(json {{ "error", res_json }});
                }
            };

            auto effective_should_stop = [&res_this]() {
                return res_this->should_stop();
            };

            try {
                if (effective_should_stop()) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    return false; // should_stop condition met
                }

                if (!res_this->data.empty()) {
                    // flush the first chunk
                    output = std::move(res_this->data);
                    res_this->data.clear();
                    return true;
                }

                server_response_reader & rd = res_this->rd;

                // check if there is more data
                if (!rd.has_next()) {
                    switch (res_type) {
                        case TASK_RESPONSE_TYPE_NONE:
                        case TASK_RESPONSE_TYPE_OAI_RESP:
                        case TASK_RESPONSE_TYPE_ANTHROPIC:
                            output = "";
                            break;

                        default:
                            output = "data: [DONE]\n\n";
                            break;
                    }
                    SRV_DBG("%s", "all results received, terminating stream\n");
                    return false; // no more data, terminate
                }

                // receive subsequent results
                bool timeout = false;
                int64_t start_time = ggml_time_ms();
                auto result = rd.next([&timeout, &start_time, sse_ping_interval, &effective_should_stop]() {
                    if (effective_should_stop()) {
                        return true; // should_stop condition met
                    } else if (sse_ping_interval > 0 && ggml_time_ms() - start_time > (int64_t)sse_ping_interval * 1000) {
                        timeout = true;
                        return true; // timeout
                    }
                    return false;
                });

                if (timeout) {
                    // some clients may time out (e.g. undici) will time out if no data is received for a while, so we need to send a ping to keep the connection alive
                    SRV_DBG("%s", "sending SSE ping\n");
                    output = ":\n\n";
                    return true;
                }

                if (result == nullptr) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    GGML_ASSERT(effective_should_stop());
                    return false; // should_stop condition met
                }

                // send the results
                if (result->is_error()) {
                    json res_json = result->to_json();
                    output = format_error(res_type, res_json);
                    SRV_DBG("%s", "error received during streaming, terminating stream\n");
                    return false; // terminate on error
                } else {
                    GGML_ASSERT(
                        dynamic_cast<server_task_result_cmpl_partial*>(result.get()) != nullptr
                        || dynamic_cast<server_task_result_cmpl_final*>(result.get()) != nullptr
                    );
                    // OPT-307 (W65-03): LLAMA_SERVER_FAST_SSE_DELTA=1 direct serialization of plain chat deltas
                    if (res_type == TASK_RESPONSE_TYPE_OAI_CHAT && result->to_sse_direct(output)) {
                        return true;
                    }
                    json res_json = result->to_json();
                    if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                        output = format_anthropic_sse(res_json);
                    } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
                        output = format_oai_resp_sse(res_json);
                    } else {
                        output = format_oai_sse(res_json);
                    }
                }

                // has next data, continue
                return true;

            } catch (const common_chat_tool_parse_error & e) {
                // PFXC-TOOLPARSE: one SSE error event, then close WITHOUT "data: [DONE]"
                output = format_error(res_type, format_tool_parse_error_response(e.what(), e.raw_excerpt));
                return false;
            } catch (const std::exception & e) {
                json error_json = format_error_response(e.what(), ERROR_TYPE_SERVER);
                output = format_error(res_type, error_json);

                // terminate on exception
                return false;
            }
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::create_response(bool bypass_sleep) {
    return std::make_unique<server_res_generator>(queue_tasks, queue_results, params.sleep_idle_seconds, bypass_sleep);
}

server_routes::server_routes(const common_params & params, server_context & ctx_server)
        : params(params),
          ctx_server(*ctx_server.impl),
          queue_tasks(ctx_server.impl->queue_tasks),
          queue_results(ctx_server.impl->queue_results) {
    init_routes();
}

void server_routes::init_routes() {
    // IMPORTANT: all lambda functions must start with create_response()
    // this is to ensure that the server_res_generator can handle sleeping case correctly

    this->get_health = [this](const server_http_req &) {
        // error and loading states are handled by middleware
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        res->ok({{"status", "ok"}});
        return res;
    };

    this->get_metrics = [this](const server_http_req & req) {
        auto res = create_response();
        if (!params.endpoint_metrics) {
            res->error(format_error_response("This server does not support metrics endpoint. Start it with `--metrics`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // request slots data using task queue
        {
            server_task task(SERVER_TASK_TYPE_METRICS);
            task.id = res->rd.get_new_id();
            res->rd.post_task(std::move(task), true); // high-priority task
        }

        // get the result
        auto result = res->rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        // TODO: get rid of this dynamic_cast
        auto res_task = dynamic_cast<server_task_result_metrics*>(result.get());
        GGML_ASSERT(res_task != nullptr);

        // metrics definition: https://prometheus.io/docs/practices/naming/#metric-names
        json all_metrics_def = json {
            {"counter", {{
                    {"name",  "prompt_tokens_total"},
                    {"help",  "Number of prompt tokens processed."},
                    {"value",  (uint64_t) res_task->n_prompt_tokens_processed_total}
            }, {
                    {"name",  "prompt_seconds_total"},
                    {"help",  "Prompt process time"},
                    {"value",  (uint64_t) res_task->t_prompt_processing_total / 1.e3}
            }, {
                    {"name",  "tokens_predicted_total"},
                    {"help",  "Number of generation tokens processed."},
                    {"value",  (uint64_t) res_task->n_tokens_predicted_total}
            }, {
                    {"name",  "tokens_predicted_seconds_total"},
                    {"help",  "Predict process time"},
                    {"value",  (uint64_t) res_task->t_tokens_generation_total / 1.e3}
            }, {
                    {"name",  "n_decode_total"},
                    {"help",  "Total number of llama_decode() calls"},
                    {"value",  res_task->n_decode_total}
            }, {
                    {"name",  "n_tokens_max"},
                    {"help",  "Largest observed n_tokens."},
                    {"value",  res_task->n_tokens_max}
            }, {
                    {"name",  "spec_replay_watchdog_trips_total"},
                    {"help",  "Speculative checkpoint-replay no-progress streaks that exceeded LLAMA_SPEC_REPLAY_WATCHDOG_MAX."},
                    {"value",  (uint64_t) spec_replay_watchdog_trips_total().load(std::memory_order_relaxed)}
            }}},
            {"gauge", {{
                    {"name",  "prompt_tokens_seconds"},
                    {"help",  "Average prompt throughput in tokens/s."},
                    {"value",  res_task->n_prompt_tokens_processed ? 1.e3 / res_task->t_prompt_processing * res_task->n_prompt_tokens_processed : 0.}
            },{
                    {"name",  "predicted_tokens_seconds"},
                    {"help",  "Average generation throughput in tokens/s."},
                    {"value",  res_task->n_tokens_predicted ? 1.e3 / res_task->t_tokens_generation * res_task->n_tokens_predicted : 0.}
            },{
                    {"name",  "requests_processing"},
                    {"help",  "Number of requests processing."},
                    {"value",  (uint64_t) res_task->n_processing_slots}
            },{
                    {"name",  "requests_deferred"},
                    {"help",  "Number of requests deferred."},
                    {"value",  (uint64_t) res_task->n_tasks_deferred}
            },{
                    {"name",  "n_busy_slots_per_decode"},
                    {"help",  "Average number of busy slots per llama_decode() call"},
                    {"value",  (float) res_task->n_busy_slots_total / std::max((float) res_task->n_decode_total, 1.f)}
            }}}
        };

        // [KPF-16] only when the cross-slot prefix fork is enabled
        if (res_task->kv_stats) {
            all_metrics_def["counter"].push_back({
                    {"name",  "slot_forks_total"},
                    {"help",  "Number of cross-slot prefix forks."},
                    {"value",  res_task->n_slot_forks_total}
            });
            all_metrics_def["counter"].push_back({
                    {"name",  "slot_fork_tokens_total"},
                    {"help",  "Prompt tokens taken from cross-slot prefix forks instead of being prefilled."},
                    {"value",  res_task->n_slot_fork_tokens_total}
            });
            all_metrics_def["gauge"].push_back({
                    {"name",  "kv_cells_size"},
                    {"help",  "Attention KV cells in the pool."},
                    {"value",  res_task->kv_cells_size}
            });
            all_metrics_def["gauge"].push_back({
                    {"name",  "kv_cells_used"},
                    {"help",  "Unique attention KV cells in use (shared cells counted once)."},
                    {"value",  res_task->kv_cells_used}
            });
            all_metrics_def["gauge"].push_back({
                    {"name",  "kv_cells_shared"},
                    {"help",  "Attention KV cells referenced by two or more slots."},
                    {"value",  res_task->kv_cells_shared}
            });
            all_metrics_def["gauge"].push_back({
                    {"name",  "kv_cells_logical"},
                    {"help",  "Sum over slots of the attention KV cells each references (what the pool would hold without sharing)."},
                    {"value",  res_task->kv_cells_logical}
            });
        }

        std::stringstream prometheus;

        for (const auto & el : all_metrics_def.items()) {
            const auto & type        = el.key();
            const auto & metrics_def = el.value();

            for (const auto & metric_def : metrics_def) {
                const std::string name = metric_def.at("name");
                const std::string help = metric_def.at("help");

                auto value = json_value(metric_def, "value", 0.);
                prometheus << "# HELP llamacpp:" << name << " " << help  << "\n"
                            << "# TYPE llamacpp:" << name << " " << type  << "\n"
                            << "llamacpp:"        << name << " " << value << "\n";
            }
        }

        res->headers["Process-Start-Time-Unix"] = std::to_string(res_task->t_start);
        res->content_type = "text/plain; version=0.0.4";
        res->status = 200;
        res->data = prometheus.str();
        return res;
    };

    this->get_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (!params.endpoint_slots) {
            res->error(format_error_response("This server does not support slots endpoint. Start it with `--slots`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // request slots data using task queue
        {
            server_task task(SERVER_TASK_TYPE_METRICS);
            task.id = res->rd.get_new_id();
            res->rd.post_task(std::move(task), true); // high-priority task
        }

        // get the result
        auto result = res->rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        // TODO: get rid of this dynamic_cast
        auto * res_task = dynamic_cast<server_task_result_metrics*>(result.get());
        GGML_ASSERT(res_task != nullptr);

        // optionally return "fail_on_no_slot" error
        if (!req.get_param("fail_on_no_slot").empty()) {
            if (res_task->n_idle_slots == 0) {
                res->error(format_error_response("no slot available", ERROR_TYPE_UNAVAILABLE));
                return res;
            }
        }

        res->ok(res_task->slots_data);
        return res;
    };

    this->post_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (params.slot_save_path.empty()) {
            res->error(format_error_response("This server does not support slots action. Start it with `--slot-save-path`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::string id_slot_str = req.get_param("id_slot");

        int id_slot;
        try {
            id_slot = std::stoi(id_slot_str);
        } catch (const std::exception &) {
            res->error(format_error_response("Invalid slot ID", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        std::string action = req.get_param("action");

        if (action == "save") {
            return handle_slots_save(req, id_slot);
        }
        if (action == "restore") {
            return handle_slots_restore(req, id_slot);
        }
        if (action == "erase") {
            return handle_slots_erase(req, id_slot);
        }
        if (action == "compact") {
            return handle_slots_compact(req, id_slot);
        }

        res->error(format_error_response("Invalid action", ERROR_TYPE_INVALID_REQUEST));
        return res;
    };

    this->get_props = [this](const server_http_req &) {
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        task_params tparams;
        tparams.sampling = params.sampling;
        tparams.kv_streaming_sink   = params.kv_streaming_sink;
        tparams.kv_streaming_window = params.kv_streaming_window;
        json default_generation_settings_for_props = json {
            { "params", tparams.to_json(true) },
            { "n_ctx",  meta->slot_n_ctx },
        };

        std::string tmpl_default = common_chat_templates_source(meta->chat_params.tmpls.get(), "");
        std::string tmpl_tools   = common_chat_templates_source(meta->chat_params.tmpls.get(), "tool_use");

        json props = {
            { "default_generation_settings", default_generation_settings_for_props },
            { "total_slots",                 params.n_parallel },
            { "model_alias",                 meta->model_name },
            { "model_ftype",                 meta->model_ftype },
            { "model_path",                  meta->model_path },
            { "modalities",                  json {
                {"vision", meta->has_inp_image},
                {"video",  meta->has_inp_video},
                {"audio",  meta->has_inp_audio},
            } },
            { "media_marker",                get_media_marker() },
            { "endpoint_slots",              params.endpoint_slots },
            { "endpoint_props",              params.endpoint_props },
            { "endpoint_metrics",            params.endpoint_metrics },
            { "ui",                          params.ui },
            { "ui_settings",                 meta->json_ui_settings },
            { "chat_template",               tmpl_default },
            { "chat_template_caps",          meta->chat_template_caps },
            { "bos_token",                   meta->bos_token_str },
            { "eos_token",                   meta->eos_token_str },
            { "build_info",                  meta->build_info },
            { "is_sleeping",                 queue_tasks.is_sleeping() },
            { "cors_proxy_enabled",          params.ui_mcp_proxy },
        };
        if (params.use_jinja) {
            if (!tmpl_tools.empty()) {
                props["chat_template_tool_use"] = tmpl_tools;
            }
        }
        // [KPF-11/P2] fork capability, only when configured (the default /props stays byte-identical).
        // Live cell counts are not here: /props is served off the server thread (it works while sleeping),
        // so it cannot read the KV cells; /slots kv_pool and /metrics llamacpp:kv_cells_* are exact at request.
        if (meta->slot_fork_min_tokens > 0) {
            props["slot_fork"] = {
                {"min_tokens", meta->slot_fork_min_tokens},
                {"mode",       meta->slot_fork_mode},
                {"checkpoint_at", true},
            };
        }
        res->ok(props);
        return res;
    };

    this->post_props = [this](const server_http_req &) {
        auto res = create_response();
        if (!params.endpoint_props) {
            res->error(format_error_response("This server does not support changing global properties. Start it with `--props`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }
        // update any props here

        res->ok({{ "success", true }});
        return res;
    };

    this->post_infill = [this](const server_http_req & req) {
        auto res = create_response();
        // check model compatibility
        std::string err;
        if (llama_vocab_fim_pre(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "prefix token is missing. ";
        }
        if (llama_vocab_fim_suf(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "suffix token is missing. ";
        }
        if (llama_vocab_fim_mid(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "middle token is missing. ";
        }
        if (!err.empty()) {
            res->error(format_error_response(string_format("Infill is not supported by this model: %s", err.c_str()), ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // validate input
        json data = json::parse(req.body);
        if (data.contains("prompt") && !data.at("prompt").is_string()) {
            // prompt is optional
            res->error(format_error_response("\"prompt\" must be a string", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_prefix")) {
            res->error(format_error_response("\"input_prefix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_suffix")) {
            res->error(format_error_response("\"input_suffix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (data.contains("input_extra") && !data.at("input_extra").is_array()) {
            // input_extra is optional
            res->error(format_error_response("\"input_extra\" must be an array of {\"filename\": string, \"text\": string}", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        json input_extra = json_value(data, "input_extra", json::array());
        for (const auto & chunk : input_extra) {
            // { "text": string, "filename": string }
            if (!chunk.contains("text") || !chunk.at("text").is_string()) {
                res->error(format_error_response("extra_context chunk must contain a \"text\" field with a string value", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            // filename is optional
            if (chunk.contains("filename") && !chunk.at("filename").is_string()) {
                res->error(format_error_response("extra_context chunk's \"filename\" field must be a string", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
        }
        data["input_extra"] = input_extra; // default to empty array if it's not exist

        std::string prompt = json_value(data, "prompt", std::string());
        std::vector<server_tokens> tokenized_prompts = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, false, true);
        SRV_DBG("creating infill tasks, n_prompts = %d\n", (int) tokenized_prompts.size());
        data["prompt"] = format_prompt_infill(
            ctx_server.vocab,
            data.at("input_prefix"),
            data.at("input_suffix"),
            data.at("input_extra"),
            params.n_batch,
            params.n_predict,
            meta->slot_n_ctx,
            params.spm_infill,
            tokenized_prompts[0].get_tokens() // TODO: this could maybe be multimodal.
        );

        std::vector<raw_buffer> files; // dummy
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_INFILL,
            data,
            files,
            TASK_RESPONSE_TYPE_NONE); // infill is not OAI compatible
    };

    this->post_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_NONE);
    };

    this->post_completions_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_OAI_CMPL);
    };

    this->post_chat_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = json::parse(req.body);
        json body_parsed = oaicompat_chat_params_parse(
            body,
            meta->chat_params,
            files);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_CHAT);
    };

    this->post_chat_completions_tok = [this](const server_http_req & req) {
        return handle_count_tokens(ctx_server.vocab, ctx_server.mctx, req, TASK_RESPONSE_TYPE_OAI_CHAT);
    };

    this->post_control = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        const std::string cmpl_id = json_value(body, "id", std::string());
        const std::string action  = json_value(body, "action", std::string());
        if (cmpl_id.empty()) {
            res->error(format_error_response("missing completion id", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (action != "reasoning_end") {
            res->error(format_error_response("unknown control action", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id              = rd.get_new_id();
            task.params.control_cmpl_id = cmpl_id;
            task.params.control_action  = action;
            rd.post_task(std::move(task));
        }

        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res;
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        res->ok(result->to_json());
        return res;
    };

    this->post_responses_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_responses_to_chatcmpl(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: OpenAI Responses -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        json body_parsed = oaicompat_chat_params_parse(
            body,
            meta->chat_params,
            files);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_RESP);
    };

    this->post_responses_tok_oai = [this](const server_http_req & req) {
        return handle_count_tokens(ctx_server.vocab, ctx_server.mctx, req, TASK_RESPONSE_TYPE_OAI_RESP);
    };

    this->post_transcriptions_oai = [this](const server_http_req & req) {
        auto res = create_response();

        if (!meta->has_mtmd || !meta->chat_params.allow_audio) {
            res->error(format_error_response("The current model does not support audio input.", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::vector<raw_buffer> files;
        json body = convert_transcriptions_to_chatcmpl(
            json::parse(req.body),
            meta->chat_params.tmpls.get(),
            req.files,
            files);
        SRV_DBG("%s\n", "Request converted: OpenAI Transcriptions -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        json body_parsed = oaicompat_chat_params_parse(
            body,
            meta->chat_params,
            files);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_ASR);
    };

    this->post_anthropic_messages = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_anthropic_to_oai(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: Anthropic -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        json body_parsed = oaicompat_chat_params_parse(
            body,
            meta->chat_params,
            files);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_ANTHROPIC);
    };

    this->post_anthropic_count_tokens = [this](const server_http_req & req) {
        return handle_count_tokens(ctx_server.vocab, ctx_server.mctx, req, TASK_RESPONSE_TYPE_ANTHROPIC);
    };

    // same with handle_chat_completions, but without inference part
    this->post_apply_template = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy, unused
        json body = json::parse(req.body);
        json data = oaicompat_chat_params_parse(
            body,
            meta->chat_params,
            files);
        res->ok({{ "prompt", std::move(data.at("prompt")) }});
        return res;
    };

    this->get_models = [this](const server_http_req &) {
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        json models = {
            {"models", {
                {
                    {"name",  meta->model_name},
                    {"model", meta->model_name},
                    {"modified_at", ""},
                    {"size", ""},
                    {"digest", ""}, // dummy value, llama.cpp does not support managing model file's hash
                    {"type", "model"},
                    {"description", ""},
                    {"tags", {""}},
                    {"capabilities", meta->has_mtmd ? json({"completion","multimodal"}) : json({"completion"})},
                    {"parameters", ""},
                    {"details", {
                        {"parent_model", ""},
                        {"format", "gguf"},
                        {"family", ""},
                        {"families", {""}},
                        {"parameter_size", ""},
                        {"quantization_level", ""}
                    }}
                }
            }},
            {"object", "list"},
            {"data", {
                get_model_info(),
            }}
        };

        res->ok(models);
        return res;
    };

    this->post_tokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        json tokens_response = json::array();
        if (body.count("content") != 0) {
            const bool add_special = json_value(body, "add_special", false);
            const bool parse_special = json_value(body, "parse_special", true);
            const bool with_pieces = json_value(body, "with_pieces", false);

            llama_tokens tokens = tokenize_mixed(ctx_server.vocab, body.at("content"), add_special, parse_special);

            if (with_pieces) {
                for (const auto& token : tokens) {
                    std::string piece = common_token_to_piece(ctx_server.vocab, token);
                    json piece_json;

                    // Check if the piece is valid UTF-8
                    if (is_valid_utf8(piece)) {
                        piece_json = piece;
                    } else {
                        // If not valid UTF-8, store as array of byte values
                        piece_json = json::array();
                        for (unsigned char c : piece) {
                            piece_json.push_back(static_cast<int>(c));
                        }
                    }

                    tokens_response.push_back({
                        {"id", token},
                        {"piece", piece_json}
                    });
                }
            } else {
                tokens_response = tokens;
            }
        }

        res->ok(json{{"tokens", std::move(tokens_response)}});
        return res;
    };

    this->post_detokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        std::string content;
        if (body.count("tokens") != 0) {
            const llama_tokens tokens = body.at("tokens");
            content = tokens_to_str(ctx_server.vocab, tokens);
        }

        res->ok(json{{"content", std::move(content)}});
        return res;
    };

    this->post_embeddings = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_NONE);
    };

    this->post_embeddings_oai = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_OAI_EMBD);
    };

    this->post_rerank = [this](const server_http_req & req) {
        auto res = create_response();
        if (!params.embedding || params.pooling_type != LLAMA_POOLING_TYPE_RANK) {
            res->error(format_error_response("This server does not support reranking. Start it with `--reranking`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        const json body = json::parse(req.body);

        // if true, use TEI API format, otherwise use Jina API format
        // Jina: https://jina.ai/reranker/
        // TEI: https://huggingface.github.io/text-embeddings-inference/#/Text%20Embeddings%20Inference/rerank
        bool is_tei_format = body.contains("texts");

        json query;
        if (body.count("query") == 1) {
            query = body.at("query");
            if (!query.is_string()) {
                res->error(format_error_response("\"query\" must be a string", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
        } else {
            res->error(format_error_response("\"query\" must be provided", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        std::vector<std::string> documents = json_value(body, "documents",
                                             json_value(body, "texts", std::vector<std::string>()));
        if (documents.empty()) {
            res->error(format_error_response("\"documents\" must be a non-empty string array", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        int top_n = json_value(body, "top_n", (int)documents.size());

        // create and queue the task
        json responses = json::array();
        auto & rd = res->rd;
        {
            std::vector<server_task> tasks;
            tasks.reserve(documents.size());
            for (size_t i = 0; i < documents.size(); i++) {
                auto tmp = format_prompt_rerank(ctx_server.model_tgt, ctx_server.vocab, ctx_server.mctx, query, documents[i]);
                server_task task = server_task(SERVER_TASK_TYPE_RERANK);
                task.id     = rd.get_new_id();
                task.tokens = std::move(tmp);
                tasks.push_back(std::move(task));
            }
            rd.post_tasks(std::move(tasks));
        }

        // wait for the results
        auto all_results = rd.wait_for_all(req.should_stop);

        // collect results
        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        } else {
            for (auto & res : all_results.results) {
                GGML_ASSERT(dynamic_cast<server_task_result_rerank*>(res.get()) != nullptr);
                responses.push_back(res->to_json());
            }
        }

        // write JSON response
        json root = format_response_rerank(
            body,
            meta->model_name,
            responses,
            is_tei_format,
            documents,
            top_n);

        res->ok(root);
        return res;
    };

    this->post_mobius_decide = [this](const server_http_req & req) {
        auto res = create_response();
        std::lock_guard<std::mutex> lock(mobius_mutex);
        server_task task(SERVER_TASK_TYPE_MOBIUS_DECIDE);
        task.id = res->rd.get_new_id();
        task.mobius_request = json::parse(req.body, nullptr, false);
        if (!task.mobius_request.is_object()) {
            throw std::invalid_argument("Expected a JSON object");
        }
        res->rd.post_task(std::move(task));
        auto result = res->rd.next(req.should_stop);
        if (result) {
            if (result->is_error()) {
                res->error(result->to_json());
            } else {
                res->ok(result->to_json());
            }
        }
        return res;
    };

    this->get_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_GET_LORA);
            task.id = rd.get_new_id();
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_get_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };

    this->post_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        if (!body.is_array()) {
            res->error(format_error_response("Request body must be an array", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_SET_LORA);
            task.id = rd.get_new_id();
            task.set_lora = parse_lora_request(body);
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_apply_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };
}

json server_routes::get_model_info() const {
    return json {
        {"id",       meta->model_name},
        {"aliases",  meta->model_aliases},
        {"tags",     meta->model_tags},
        {"object",   "model"},
        {"created",  std::time(0)},
        {"owned_by", "llamacpp"},
        {"meta",     {
            {"vocab_type",  meta->model_vocab_type},
            {"n_vocab",     meta->model_vocab_n_tokens},
            {"n_ctx",       meta->slot_n_ctx},
            {"n_ctx_train", meta->model_n_ctx_train},
            {"n_embd",      meta->model_n_embd_inp},
            {"n_params",    meta->model_n_params},
            {"size",        meta->model_size},
            {"ftype",       meta->model_ftype},
        }},
    };
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_save(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto cancel = std::make_shared<std::atomic<bool>>(false);
    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_SAVE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        task.slot_action.staged   = json_value(request_data, "staged", false);
        task.slot_action.cancel   = cancel;
        rd.post_task(std::move(task));
    }

    auto result = rd.next([&]() {
        const bool stop = req.should_stop();
        if (stop) {
            cancel->store(true); // a staged save in progress polls this between chunks
        }
        return stop;
    });
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_restore(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_RESTORE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        task.slot_action.staged   = json_value(request_data, "staged", false);
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_save_load*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_erase(const server_http_req & req, int id_slot) {
    auto res = create_response();
    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_ERASE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot = id_slot;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_erase*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

static llama_kv_compress_params make_server_expected_attention_params(const server_task & task) {
    llama_kv_compress_params ea_params;
    ea_params.compression_ratio = 1.0f - task.slot_action.keep_ratio; // keep_ratio=0.5 → remove 50%
    ea_params.n_sink            = task.slot_action.keep_first;
    ea_params.n_future          = task.slot_action.n_future;
    ea_params.use_covariance    = task.slot_action.use_covariance;
    ea_params.layer_weights     = task.slot_action.layer_weights;
    ea_params.external_scores   = task.slot_action.external_scores;
    ea_params.keep_positions    = task.slot_action.keep_positions;

    // Opt-in: the SLOT_COMPACT handler then rewrites the slot prompt and drops its checkpoints.
    // Default is gapped eviction.
    ea_params.compact_positions = task.slot_action.compact_positions;

    return ea_params;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_compact(const server_http_req & req, int id_slot) {
    // Expected Attention KV cache compaction (forward-ported from v5 894e048e3).
    // POST /slots/{id}?action=compact
    // Body (all optional): keep_ratio (0.0-1.0, default 0.5), keep_first (sink tokens, default 8),
    //                      n_future (RoPE window, default 128), use_covariance (bool, default true),
    //                      layer_weights (float[], per-attention-layer weights, default uniform).
    // The legacy "knorm" scorer is not ported to v6: it depended on the v5 Attention-Matching
    // state-serialization format (per-stream flags + always-written cell ext), which is not
    // present in v6's upstream KV state layout. Expected Attention is the production default and
    // operates in-place on raw KV tensors, so it needs no state-buffer surgery.
    auto res = create_response();

    auto body = json::parse(req.body, nullptr, false);

    server_task task(SERVER_TASK_TYPE_SLOT_COMPACT);
    task.slot_action.id_slot        = id_slot;
    task.slot_action.keep_ratio     = body.is_object() && body.contains("keep_ratio")     ? body["keep_ratio"].get<float>()    : 0.5f;
    task.slot_action.keep_first     = body.is_object() && body.contains("keep_first")     ? body["keep_first"].get<int>()      : 8;
    task.slot_action.n_future       = body.is_object() && body.contains("n_future")       ? body["n_future"].get<int>()        : 128;
    task.slot_action.use_covariance = body.is_object() && body.contains("use_covariance") ? body["use_covariance"].get<bool>() : true;
    // "selector":"uniform_l4" -> Attention Matching L4 lower bound (uniform subsample + constant "beta", "keep_last");
    // beta only acts when the server runs with LLAMA_KV_AM_BETA=1. Default stays Expected Attention.
    if (body.is_object() && body.contains("selector") && body["selector"].is_string()) {
        task.slot_action.selector = body["selector"].get<std::string>();
    }
    if (task.slot_action.selector != "expected_attention" && task.slot_action.selector != "uniform_l4" && task.slot_action.selector != "photon_pool" && task.slot_action.selector != "gatesight") {
        res->error(format_error_response("selector must be 'expected_attention', 'uniform_l4', 'photon_pool' or 'gatesight'", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    // "selector":"photon_pool" -> PHOTON/Lux chunk pooling: chunk_size, sink, local, landmark_frac, rung ("C0".."C3"),
    // c2_const_bias, protected_spans ([[start, end), ...]), compressor_path
    if (task.slot_action.selector == "photon_pool") {
        try {
            llama_kv_photon_params & pp = task.slot_action.photon;
            pp.chunk_size      = body.value("chunk_size",      pp.chunk_size);
            pp.sink            = body.value("sink",            pp.sink);
            pp.local           = body.value("local",           pp.local);
            pp.landmark_frac   = body.value("landmark_frac",   pp.landmark_frac);
            pp.compressor_path = body.value("compressor_path", pp.compressor_path);

            const std::string rung = body.value("rung", std::string("C1"));
            if (rung.size() != 2 || rung[0] != 'C' || rung[1] < '0' || rung[1] > '3') {
                throw std::invalid_argument("rung must be C0, C1, C2 or C3");
            }
            pp.rung = (llama_kv_photon_rung) (rung[1] - '0');

            if (body.contains("c2_const_bias")) {
                const json & b = body["c2_const_bias"];
                if (b.is_array()) {
                    // one bias per cell reaches all layers through the shared KQ mask
                    if (b.empty() || std::any_of(b.begin(), b.end(), [&](const json & v) { return v != b[0]; })) {
                        throw std::invalid_argument("a c2_const_bias that differs per layer is not supported (the KQ mask is shared by all layers)");
                    }
                    pp.c2_const_bias = b[0].get<float>();
                } else {
                    pp.c2_const_bias = b.get<float>();
                }
            }
            if (body.contains("protected_spans")) {
                if (!body["protected_spans"].is_array()) {
                    throw std::invalid_argument("protected_spans must be an array of [start_pos, end_pos)");
                }
                for (const json & s : body["protected_spans"]) {
                    if (!s.is_array() || s.size() != 2 || !s[0].is_number_integer() || !s[1].is_number_integer()) {
                        throw std::invalid_argument("protected_spans must be an array of [start_pos, end_pos)");
                    }
                    const int64_t p0 = s[0].get<int64_t>();
                    const int64_t p1 = s[1].get<int64_t>();
                    if (p0 < 0 || p1 <= p0 || p1 > INT32_MAX) {
                        throw std::invalid_argument("protected span out of range");
                    }
                    pp.protected_spans.emplace_back((llama_pos) p0, (llama_pos) p1);
                }
            }
        } catch (const std::exception & e) {
            res->error(format_error_response(std::string("photon_pool: ") + e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }
    task.slot_action.beta      = body.is_object() && body.contains("beta")      ? body["beta"].get<float>()    : 0.1f;
    task.slot_action.keep_last = body.is_object() && body.contains("keep_last") ? body["keep_last"].get<int>() : 15;

    task.slot_action.compact_positions = body.is_object() && body.contains("compact_positions") ? body["compact_positions"].get<bool>() : false;
    task.slot_action.keep_recent       = body.is_object() && body.contains("keep_recent")       ? body["keep_recent"].get<int>()       : 1;

    // Layer-adaptive weights for autopilot tuning. Pass "layer_weights": [..] to emphasize
    // specific attention layers. If omitted, uniform weighting across all attention layers.
    if (body.is_object() && body.contains("layer_weights") && body["layer_weights"].is_array()) {
        for (const auto & w : body["layer_weights"]) {
            task.slot_action.layer_weights.push_back(w.get<float>());
        }
    }

    // KVC-GDN-SCORER-REPLAY-1: optional strict-typed injection of per-position scores / an explicit keep list
    if (body.is_object() && (body.contains("external_scores") || body.contains("keep_positions"))) {
        if (task.slot_action.selector != "expected_attention") {
            res->error(format_error_response("external_scores / keep_positions require selector 'expected_attention'", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (body.contains("external_scores")) {
            const json & a = body["external_scores"];
            if (!a.is_array() || a.empty()) {
                res->error(format_error_response("external_scores must be a non-empty array of numbers", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            for (const json & v : a) {
                if (!v.is_number() || !std::isfinite(v.get<double>())) {
                    res->error(format_error_response("external_scores must contain only finite numbers", ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
                task.slot_action.external_scores.push_back(v.get<float>());
            }
        }
        if (body.contains("keep_positions")) {
            const json & a = body["keep_positions"];
            if (!a.is_array() || a.empty()) {
                res->error(format_error_response("keep_positions must be a non-empty array of integers", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            int64_t prev = -1;
            for (const json & v : a) {
                if (!v.is_number_integer() || v.get<int64_t>() < 0 || v.get<int64_t>() > INT32_MAX || v.get<int64_t>() <= prev) {
                    res->error(format_error_response("keep_positions must be strictly ascending integers in [0, 2^31)", ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
                prev = v.get<int64_t>();
                task.slot_action.keep_positions.push_back((int32_t) prev);
            }
        }
    }

    auto & rd = res->rd;
    {
        task.id = rd.get_new_id();
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_compact*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_embeddings_impl(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    if (!params.embedding) {
        res->error(format_error_response("This server does not support embeddings. Start it with `--embeddings`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    if (res_type != TASK_RESPONSE_TYPE_NONE && meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
        res->error(format_error_response("Pooling type 'none' is not OAI compatible. Please use a different pooling type", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const json body = json::parse(req.body);

    // for the shape of input/content, see tokenize_input_prompts()
    json prompt;
    if (body.count("input") != 0) {
        prompt = body.at("input");
    } else if (body.contains("content")) {
        res_type = TASK_RESPONSE_TYPE_NONE; // "content" field is not OAI compatible
        prompt = body.at("content");
    } else {
        res->error(format_error_response("\"input\" or \"content\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool use_base64 = false;
    if (body.count("encoding_format") != 0) {
        const std::string & format = body.at("encoding_format");
        if (format == "base64") {
            use_base64 = true;
        } else if (format != "float") {
            res->error(format_error_response("The format to return the embeddings in. Can be either float or base64", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    auto tokenized_prompts = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, true, true);
    for (const auto & tokens : tokenized_prompts) {
        // this check is necessary for models that do not add BOS token to the input
        if (tokens.empty()) {
            res->error(format_error_response("Input content cannot be empty", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int embd_normalize = params.embd_normalize;
    if (body.count("embd_normalize") != 0) {
        embd_normalize = body.at("embd_normalize");
        if (meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
            SRV_DBG("embd_normalize is not supported by pooling type %d, ignoring it\n", meta->pooling_type);
        }
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        for (size_t i = 0; i < tokenized_prompts.size(); i++) {
            server_task task = server_task(SERVER_TASK_TYPE_EMBEDDING);

            task.id     = rd.get_new_id();
            task.tokens = std::move(tokenized_prompts[i]);

            // OAI-compat
            task.params.res_type = res_type;
            task.params.embd_normalize = embd_normalize;

            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_embd*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = res_type == TASK_RESPONSE_TYPE_OAI_EMBD
        ? format_embeddings_response_oaicompat(body, meta->model_name, responses, use_base64)
        : json(responses);
    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_count_tokens(const llama_vocab * vocab, mtmd_context * mctx, const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    std::vector<raw_buffer> files;
    json body = json::parse(req.body);
    bool is_oai = false;

    switch (res_type) {
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            {
                is_oai = true;
            } break;
        case TASK_RESPONSE_TYPE_OAI_RESP:
            {
                is_oai = true;
                body = server_chat_convert_responses_to_chatcmpl(body);
            } break;
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            {
                body = server_chat_convert_anthropic_to_oai(body);
            } break;
        default:
            res->error(format_error_response("invalid res_type", ERROR_TYPE_INVALID_REQUEST));
            return res;
    }

    json body_parsed = oaicompat_chat_params_parse(
            body,
            meta->chat_params,
            files);
    json prompt = body_parsed.at("prompt");
    // SRV_DBG("prompt = %s\n", prompt.dump().c_str());

    // TODO @ngxson : refactor this code block, move this to server-common and reuse it in other places
    size_t n_tokens;
    const auto chat_input_spans = !params.chat_input_parse_special && prompt.is_string() ?
        chat_input_spans_from_json(body_parsed) : std::vector<std::pair<size_t, size_t>>();
    if (!chat_input_spans.empty()) {
        n_tokens = tokenize_chat_prompt(vocab, mctx, prompt.get<std::string>(), chat_input_spans, files, true).size();
    } else if (mctx != nullptr) {
        if (!prompt.is_string()) {
            throw std::runtime_error("for mtmd, input prompt must be a string.");
        }
        n_tokens = process_mtmd_prompt(mctx, prompt.get<std::string>(), files, true).size();
    } else {
        n_tokens = tokenize_mixed(vocab, prompt, true, true).size();
    }

    json response = {{"input_tokens", static_cast<int64_t>(n_tokens)}};
    if (is_oai) {
        response["object"] = "response.input_tokens";
    }
    res->ok(response);
    return res;
}
