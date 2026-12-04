// BINBCAST-SIZE1-STRIDE: REPEAT/ADD/MUL/DIV on views whose size-1 dims (ne[2]==ne[3]==1)
// carry an unused byte stride > UINT32_MAX*sizeof(float). Only index 0 of those dims is ever
// addressed, so the memory footprint stays tiny. Checks: no GGML_ASSERT abort on ROCm0 and
// bit-exact parity vs CPU.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static const int64_t NE0 = 64;
static const int64_t NE1 = 8;
static const size_t  BIG = ((size_t) UINT32_MAX + 16) * sizeof(float); // > UINT32_MAX*4, 4-aligned

enum test_op { OP_REPEAT, OP_ADD, OP_MUL, OP_DIV };
static const char * op_name(test_op o) {
    switch (o) { case OP_REPEAT: return "REPEAT"; case OP_ADD: return "ADD"; case OP_MUL: return "MUL"; default: return "DIV"; }
}

// Runs op on backend; returns dst contents (NE0*NE1 floats).
static std::vector<float> run(ggml_backend_t backend, test_op op, const std::vector<float> & a, const std::vector<float> & b) {
    ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * a_base = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NE0, NE1);
    ggml_tensor * b_base = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NE0, 1);   // broadcast along dim1

    // Views: ne[2]==ne[3]==1 with huge unused nb[2]/nb[3].
    ggml_tensor * a_v = ggml_view_4d(ctx, a_base, NE0, NE1, 1, 1, a_base->nb[1], BIG, BIG, 0);
    ggml_tensor * b_v = ggml_view_4d(ctx, b_base, NE0, 1,   1, 1, b_base->nb[1], BIG, BIG, 0);
    if (a_v->nb[2] <= (size_t) UINT32_MAX * sizeof(float) || b_v->nb[2] <= (size_t) UINT32_MAX * sizeof(float)) {
        fprintf(stderr, "setup: view stride not large enough\n");
        ggml_free(ctx);
        return {};
    }

    ggml_tensor * out = nullptr;
    switch (op) {
        case OP_REPEAT: out = ggml_repeat(ctx, b_v, a_v); break;   // src has huge nb2, dst contiguous
        case OP_ADD:    out = ggml_add(ctx, a_v, b_v);    break;
        case OP_MUL:    out = ggml_mul(ctx, a_v, b_v);    break;
        case OP_DIV:    out = ggml_div(ctx, a_v, b_v);    break;
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { ggml_free(ctx); return {}; }
    ggml_backend_tensor_set(a_base, a.data(), 0, ggml_nbytes(a_base));
    ggml_backend_tensor_set(b_base, b.data(), 0, ggml_nbytes(b_base));

    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buf); ggml_free(ctx); return {};
    }

    std::vector<float> res(NE0 * NE1);
    GGML_ASSERT(ggml_nbytes(out) == res.size() * sizeof(float));
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t gdev = ggml_backend_dev_by_name("ROCm0");
    if (!gdev) { printf("SKIP: ROCm0 not available\n"); return 0; }

    ggml_backend_t gpu = ggml_backend_dev_init(gdev, nullptr);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!gpu || !cpu) { fprintf(stderr, "backend init failed\n"); return 1; }

    std::vector<float> a(NE0 * NE1), b(NE0);
    for (size_t i = 0; i < a.size(); ++i) a[i] = 0.25f * (float) ((int) (i % 97) - 48);
    for (size_t i = 0; i < b.size(); ++i) b[i] = 1.0f + 0.125f * (float) (i % 13); // nonzero for DIV

    int fails = 0;
    for (test_op op : { OP_REPEAT, OP_ADD, OP_MUL, OP_DIV }) {
        std::vector<float> rc = run(cpu, op, a, b);
        std::vector<float> rg = run(gpu, op, a, b);
        bool ok = !rc.empty() && rc.size() == rg.size();
        size_t bad = 0;
        for (size_t i = 0; ok && i < rc.size(); ++i) {
            if (std::memcmp(&rc[i], &rg[i], sizeof(float)) != 0) { ok = false; bad = i; }
        }
        if (ok) {
            printf("%-6s OK (%zu elems bit-exact)\n", op_name(op), rc.size());
        } else {
            ++fails;
            if (rc.empty() || rg.empty()) printf("%-6s FAIL (compute/alloc error)\n", op_name(op));
            else printf("%-6s FAIL at %zu: cpu=%.9g gpu=%.9g\n", op_name(op), bad, rc[bad], rg[bad]);
        }
    }

    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    printf(fails ? "FAILED (%d)\n" : "ALL PASSED\n", fails);
    return fails ? 1 : 0;
}
