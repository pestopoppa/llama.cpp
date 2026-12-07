// K5 guard: LLAMA_RS_CKPT_COMP must never quantize a speculative rollback slot (rs_idx > 0).
// Round-trips llama_memory_recurrent::state_write / state_read on a synthetic recurrent memory and counts differing bits.
#include "../src/llama-memory-recurrent.h"
#include "../src/llama-io.h"
#include "../src/llama-model.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;
#define CHECK(cond) do { if (cond) { ++g_pass; } else { ++g_fail; std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } } while (0)

static constexpr uint32_t N_CELLS = 4, N_RS_SEQ = 4, N_LAYER = 2;

struct io_write_vec : llama_io_write_i {
    std::vector<uint8_t> buf;
    void write(const void * src, size_t n) override {
        const uint8_t * p = (const uint8_t *) src;
        buf.insert(buf.end(), p, p + n);
    }
    void write_tensor(ggml_tensor * t, size_t off, size_t n) override { write((const uint8_t *) t->data + off, n); }
    size_t n_bytes() override { return buf.size(); }
};

struct io_read_vec : llama_io_read_i {
    const std::vector<uint8_t> & buf;
    size_t pos = 0;
    explicit io_read_vec(const std::vector<uint8_t> & b) : buf(b) {}
    void read(void * dst, size_t n) override {
        if (n > buf.size() - pos) { throw std::runtime_error("read past end"); }
        std::memcpy(dst, buf.data() + pos, n);
        pos += n;
    }
    void read_tensor(ggml_tensor * t, size_t off, size_t n) override { read((uint8_t *) t->data + off, n); }
    size_t n_bytes() override { return pos; }
};

static std::unique_ptr<llama_memory_recurrent> make_mem(const llama_model & model) {
    return std::make_unique<llama_memory_recurrent>(model, GGML_TYPE_F32, GGML_TYPE_F32, false, N_CELLS, N_CELLS, N_RS_SEQ, false, nullptr);
}

// every plane gets distinct random values; seqs 0 and 1 own cells 0 and 1 with all rollback slots valid
static std::unique_ptr<llama_memory_recurrent> make_filled(const llama_model & model) {
    auto mem = make_mem(model);
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.1f);
    for (uint32_t il = 0; il < N_LAYER; ++il) {
        for (ggml_tensor * t : { mem->r_l[il], mem->s_l[il] }) {
            for (int64_t i = 0; i < ggml_nelements(t); ++i) { ((float *) t->data)[i] = nd(rng); }
        }
    }
    for (int s = 0; s < 2; ++s) {
        auto & c = mem->cells[s];
        c.pos = 20 + s;
        c.src = c.src0 = s;
        c.tail = s;
        c.seq_id.insert(s);
        c.rs_max = c.snap_valid = N_RS_SEQ;
    }
    mem->used = 2;
    return mem;
}

struct diff { size_t bits = 0; double max_abs = 0; };

static void add_diff(diff & d, const ggml_tensor * a, size_t row_a, const ggml_tensor * b, size_t row_b) {
    const float * x = (const float *) ((const char *) a->data + row_a * a->nb[1]);
    const float * y = (const float *) ((const char *) b->data + row_b * b->nb[1]);
    for (int64_t i = 0; i < a->ne[0]; ++i) {
        uint32_t u, v;
        std::memcpy(&u, x + i, 4);
        std::memcpy(&v, y + i, 4);
        for (uint32_t w = u ^ v; w; w &= w - 1) { ++d.bits; }
        d.max_abs = std::fmax(d.max_abs, std::fabs((double) x[i] - y[i]));
    }
}

// compare the (slot, seq) row of src with the restored tail row of seq in dst
static void compare(const llama_memory_recurrent & src, const llama_memory_recurrent & dst, int seq, uint32_t slot, diff & r, diff & s) {
    const int32_t tail = dst.cells[seq].tail;
    CHECK(tail >= 0);
    if (tail < 0) { return; }
    for (uint32_t il = 0; il < N_LAYER; ++il) {
        add_diff(r, src.r_l[il], slot * N_CELLS + seq, dst.r_l[il], tail);
        add_diff(s, src.s_l[il], slot * N_CELLS + seq, dst.s_l[il], tail);
    }
}

static std::vector<uint8_t> save(const llama_memory_recurrent & mem, llama_seq_id seq, llama_state_seq_flags flags) {
    io_write_vec w;
    mem.state_write(w, seq, flags);
    return w.buf;
}

static bool load(llama_memory_recurrent & mem, const std::vector<uint8_t> & buf, llama_seq_id seq, llama_state_seq_flags flags) {
    io_read_vec r(buf);
    try { mem.state_read(r, seq, flags); } catch (const std::exception &) { return false; }
    return r.pos == buf.size();
}

enum enter_slot { VIA_SEQ_RM, VIA_SNAPSLOT };

static void check_slot(const llama_model & model, const char * mode, uint32_t slot, enter_slot how, llama_state_seq_flags flags) {
    auto src = make_filled(model);
    if (slot > 0) {
        if (how == VIA_SEQ_RM) { CHECK(src->seq_rm(0, 20 - (llama_pos) slot + 1, -1)); }
        else                   { CHECK(src->seq_snap_begin(0, slot)); }
    }
    CHECK(src->rs_idx[0] == slot);

    const auto buf = save(*src, 0, flags);
    auto dst = make_mem(model);
    CHECK(load(*dst, buf, 0, flags));
    CHECK(dst->rs_idx[0] == 0);
    CHECK(dst->seq_pos_max(0) == 20 - (llama_pos) slot);

    diff r, s;
    compare(*src, *dst, 0, slot, r, s);
    const size_t raw_s = N_LAYER * src->s_l[0]->nb[1];
    std::printf("comp=%-5s slot=%u via=%-8s flags=%u: %zu bytes, S differing bits %zu, max_abs_err %.3e\n",
            mode, slot, how == VIA_SEQ_RM ? "seq_rm" : "snapslot", (unsigned) flags, buf.size(), s.bits, s.max_abs);
    CHECK(r.bits == 0);
    if (slot > 0 || std::strcmp(mode, "unset") == 0) {
        CHECK(s.bits == 0);
        CHECK(buf.size() > raw_s);
    } else {
        CHECK(s.bits > 0);         // really went through the lossy resting path
        CHECK(s.max_abs < 1e-2);
        CHECK(buf.size() < raw_s);
    }
}

// whole-memory save holding a resting seq and a rolled back seq: the decision is per row, not per blob
static void check_mixed(const llama_model & model, bool comp) {
    auto src = make_filled(model);
    CHECK(src->seq_rm(1, 20, -1)); // pos 21 -> 19: slot 2
    CHECK(src->rs_idx[0] == 0 && src->rs_idx[1] == 2);
    auto dst = make_mem(model);
    CHECK(load(*dst, save(*src, -1, 0), -1, 0));
    diff r, s0, s1;
    compare(*src, *dst, 0, 0, r, s0);
    compare(*src, *dst, 1, 2, r, s1);
    std::printf("mixed comp=%d: resting seq differing bits %zu, rollback seq differing bits %zu\n", comp, s0.bits, s1.bits);
    CHECK(r.bits == 0);
    CHECK(comp ? s0.bits > 0 : s0.bits == 0);
    CHECK(s1.bits == 0);
}

int main() {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_QWEN35, llama_model_default_params()));
    CHECK(model != nullptr);
    if (!model) { return 1; }
    model->hparams = {};
    model->hparams.n_layer_all = N_LAYER;
    model->hparams.n_embd      = 64;
    model->hparams.ssm_d_conv  = 4;
    model->hparams.ssm_d_state = 128;
    model->hparams.ssm_d_inner = 256;
    model->hparams.ssm_n_group = 2;

    for (const char * mode : { "unset", "int8", "bf16" }) {
        const bool comp = std::strcmp(mode, "unset") != 0;
        if (comp) { setenv("LLAMA_RS_CKPT_COMP", mode, 1); } else { unsetenv("LLAMA_RS_CKPT_COMP"); }
        CHECK((llama_rs_ckpt_comp_from_env() != LLAMA_RS_CKPT_COMP_OFF) == comp);
        for (const llama_state_seq_flags flags : { LLAMA_STATE_SEQ_FLAGS_NONE, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY }) {
            check_slot(*model, mode, 0, VIA_SEQ_RM, flags);
            for (uint32_t slot = 1; slot <= N_RS_SEQ; ++slot) {
                check_slot(*model, mode, slot, VIA_SEQ_RM,   flags);
                check_slot(*model, mode, slot, VIA_SNAPSLOT, flags);
            }
        }
        check_mixed(*model, comp);
    }

    setenv("LLAMA_RS_CKPT_COMP", "int8", 1);
    {
        // fail safe: int8 cannot encode a non-finite resting row, so it is stored raw instead of aborting
        auto src = make_filled(*model);
        for (uint32_t il = 0; il < N_LAYER; ++il) { ((float *) src->s_l[il]->data)[5] = std::numeric_limits<float>::infinity(); }
        auto dst = make_mem(*model);
        CHECK(load(*dst, save(*src, 0, 0), 0, 0));
        diff r, s;
        compare(*src, *dst, 0, 0, r, s);
        CHECK(s.bits == 0);
    }
    {
        // a raw frame with a wrong size, or a truncated one, is rejected
        auto src = make_filled(*model);
        CHECK(src->seq_rm(0, 20, -1));
        auto buf = save(*src, 0, 0);
        const size_t s_row = src->s_l[0]->nb[1];
        auto bad = buf;
        bad[bad.size() - s_row - 4] ^= 4; // n_bytes field of the last raw frame
        auto dst = make_mem(*model);
        CHECK(!load(*dst, bad, 0, 0));
        bad = buf;
        bad.pop_back();
        CHECK(!load(*dst, bad, 0, 0));
        CHECK(load(*dst, buf, 0, 0));
    }
    unsetenv("LLAMA_RS_CKPT_COMP");

    std::printf("%s: %d passed, %d failed\n", g_fail ? "FAILED" : "OK", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
