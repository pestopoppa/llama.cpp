// GGML_CPU_PROF paths[expert_mul_mat_id].distinct_bytes for MUL_MAT_ID with 512 experts.
// The profiler writes its JSON at exit, so the parent re-runs itself as a child and reads the file.
#include "ggml.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#undef NDEBUG
#include <cassert>

static const int N_EMBD = 32, N_OUT = 32, N_EXPERT = 512, N_USED = 10, N_TOK = 64;

// pattern 0: all of 0..511 (with duplicates); 1: only ids >= 256; 2: a few duplicated ids incl. 0 and 511
static int32_t expert_id(int pattern, int i) {
    static const int32_t few[] = { 0, 511, 511, 255, 256, 0 };
    return pattern == 0 ? i % N_EXPERT : pattern == 1 ? 256 + (i*7) % 256 : few[i % 6];
}

static int run_child() {
    ggml_init_params ip = { 64*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * as = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N_EMBD, N_OUT, N_EXPERT);
    ggml_tensor * b  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N_EMBD, 1, N_TOK);
    memset(as->data, 0, ggml_nbytes(as));
    memset(b->data,  0, ggml_nbytes(b));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    for (int pattern = 0; pattern < 3; pattern++) {
        // non-contiguous view: rows are 2*N_USED wide, the padding holds ids that must not be counted
        ggml_tensor * full = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2*N_USED, N_TOK);
        ggml_tensor * ids  = ggml_view_2d(ctx, full, N_USED, N_TOK, full->nb[1], 0);
        assert(!ggml_is_contiguous(ids));
        for (int t = 0; t < N_TOK; t++) {
            for (int k = 0; k < 2*N_USED; k++) {
                ((int32_t *) full->data)[t*2*N_USED + k] = k < N_USED ? expert_id(pattern, t*N_USED + k) : 100 + k;
            }
        }
        ggml_build_forward_expand(gf, ggml_mul_mat_id(ctx, as, b, ids));
    }
    const ggml_status st = ggml_graph_compute_with_ctx(ctx, gf, 4);
    ggml_free(ctx);
    return st == GGML_STATUS_SUCCESS ? 0 : 1;
}

static double field(const std::string & s, const char * key) {
    const size_t at = s.find(std::string("\"") + key + "\": ");
    assert(at != std::string::npos);
    return atof(s.c_str() + at + strlen(key) + 4);
}

int main(int argc, char ** argv) {
    if (argc > 1 && strcmp(argv[1], "--child") == 0) {
        return run_child();
    }
    const std::string json = std::string(argv[0]) + ".prof.json";
    remove(json.c_str());
    const std::string cmd = "GGML_CPU_PROF=1 GGML_CPU_PROF_JSON_FILE='" + json + "' '" + argv[0] + "' --child 2>/dev/null";
    assert(system(cmd.c_str()) == 0);

    std::ifstream f(json);
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string all = ss.str();
    const size_t at = all.find("\"path\": \"expert_mul_mat_id\"");
    assert(at != std::string::npos);
    const std::string row = all.substr(at, all.find('}', at) - at);

    size_t experts = 0;
    for (int pattern = 0; pattern < 3; pattern++) {
        std::set<int32_t> seen;
        for (int i = 0; i < N_TOK*N_USED; i++) {
            seen.insert(expert_id(pattern, i));
        }
        experts += seen.size();
    }
    assert(experts == 512 + 256 + 4);
    const double slab = (double) N_EMBD*N_OUT*sizeof(float);

    printf("distinct_experts %.0f (want %zu), distinct_bytes %.0f (want %.0f)\n",
           field(row, "distinct_experts"), experts, field(row, "distinct_bytes"), experts*slab);
    assert(field(row, "distinct_experts") == (double) experts);
    assert(field(row, "distinct_bytes")   == experts*slab);
    assert(field(row, "bytes")            == 3.0*N_TOK*N_USED*slab);
    remove(json.c_str());
    printf("OK\n");
    return 0;
}
