// V15-OARSKV-PACKED-2P5BIT-KV-1: mask loading + CPU GGML_OP_OARSKV round-trip bounds + byte accounting.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama-kv-oarskv.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); exit(1); } } while (0)

static const char * MASKS = "/mnt/raid0/llm/artifacts/oarskv_static_mask_qwen4_v1/oarskv_static_masks.safetensors";
static const char * PROF  = "post_rope.uniform.2.50";

static void run(ggml_backend_t be, ggml_context * ctx, ggml_tensor * out) {
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
}

int main() {
    llama_oarskv_masks masks;
    std::string err;
    if (!llama_oarskv_load_masks(MASKS, PROF, masks, err)) {
        fprintf(stderr, "load failed: %s\n", err.c_str());
        return 1;
    }
    const uint32_t want[10] = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39};
    CHECK(masks.layers.size() == 10);
    for (uint32_t il : want) {
        CHECK(masks.layers.count(il));
        const auto & m = masks.layers.at(il);
        CHECK(m.n_head > 0 && m.prot.size() == (size_t) m.n_head*256);
        // the uniform 2.50-bit profile keeps 64 protected / 192 unprotected channels per head on average;
        // individual heads differ, the per-layer total is exactly 64*n_head
        int tot = 0;
        for (uint32_t h = 0; h < m.n_head; ++h) {
            int np = 0;
            for (int c = 0; c < 256; ++c) np += m.prot[(size_t) h*256 + c] != 0;
            CHECK(np > 0 && np < 256);
            tot += np;
        }
        CHECK(tot == 64*(int) m.n_head);
    }

    // ---- codec round trip on the CPU op (layer 3 mask) ----
    const auto & mask = masks.layers.at(3);
    const int n_head = (int) mask.n_head, n_groups = 4, n_kv_size = 32*n_groups, n_ring = 128;
    std::vector<int32_t> order((size_t) LLAMA_OARSKV_ORDER_N*n_head);
    int32_t gb = 0;
    for (int h = 0; h < n_head; ++h) {
        llama_oarskv_build_order(mask.prot.data() + (size_t) h*256, gb, order.data() + (size_t) h*LLAMA_OARSKV_ORDER_N);
        gb += (int32_t) llama_oarskv_k_head_bytes(order[(size_t) h*LLAMA_OARSKV_ORDER_N]);
    }

    ggml_init_params ip = { 64*1024*1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * kp = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, gb, n_groups);
    ggml_tensor * vp = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, 96*n_head, n_kv_size);
    ggml_tensor * kr = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 256*n_head, n_ring);
    ggml_tensor * vr = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 256*n_head, n_ring);
    ggml_tensor * ord = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, LLAMA_OARSKV_ORDER_N, n_head);
    ggml_tensor * cpk = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);  // pack: groups 0,1 (-1 skip)
    ggml_tensor * crd = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);  // read: n_sealed
    ggml_tensor * crs = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);  // restore: group, rows
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    CHECK(buf);

    const int n_tok = 80; // 2 sealed groups + 16 exact tail cells
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<ggml_fp16_t> kh((size_t) 256*n_head*n_ring), vh(kh.size());
    std::vector<float> kf(kh.size()), vf(kh.size());
    for (size_t i = 0; i < kh.size(); ++i) {
        kh[i] = ggml_fp32_to_fp16(nd(rng)); kf[i] = ggml_fp16_to_fp32(kh[i]);
        vh[i] = ggml_fp32_to_fp16(nd(rng)); vf[i] = ggml_fp16_to_fp32(vh[i]);
    }
    ggml_backend_tensor_set(kr, kh.data(), 0, ggml_nbytes(kr));
    ggml_backend_tensor_set(vr, vh.data(), 0, ggml_nbytes(vr));
    ggml_backend_tensor_set(ord, order.data(), 0, ggml_nbytes(ord));
    int32_t cp[4] = {0, 1, -1, -1}, cr[1] = {2}, cs[2] = {1, 32};
    ggml_backend_tensor_set(cpk, cp, 0, sizeof(cp));
    ggml_backend_tensor_set(crd, cr, 0, sizeof(cr));
    ggml_backend_tensor_set(crs, cs, 0, sizeof(cs));

    ggml_context * g = ggml_init({ 16*1024*1024, nullptr, true });
    ggml_tensor * pk = ggml_oarskv_pack(g, kp, kr, cpk, ord);
    ggml_tensor * pv = ggml_oarskv_pack(g, vp, vr, cpk, nullptr);
    ggml_tensor * rk = ggml_oarskv_read(g, kp, kr, crd, ord, n_tok);
    ggml_tensor * rv = ggml_oarskv_read(g, vp, vr, crd, nullptr, n_tok);
    ggml_tensor * rs = ggml_oarskv_restore(g, kr, kp, crs, ord);
    ggml_backend_buffer_t ob = ggml_backend_alloc_ctx_tensors(g, be);
    CHECK(ob);
    run(be, g, pk); run(be, g, pv);
    run(be, g, rk); run(be, g, rv);
    std::vector<ggml_fp16_t> ok(ggml_nelements(rk)), ov(ggml_nelements(rv));
    ggml_backend_tensor_get(rk, ok.data(), 0, ggml_nbytes(rk));
    ggml_backend_tensor_get(rv, ov.data(), 0, ggml_nbytes(rv));

    double worst_k4 = 0, worst_k2 = 0, worst_v = 0;
    for (int h = 0; h < n_head; ++h) {
        for (int grp = 0; grp < 2; ++grp) {
            for (int c = 0; c < 256; ++c) {
                float mn = 1e30f, mx = -1e30f;
                for (int t = 0; t < 32; ++t) {
                    const float x = kf[(size_t) (grp*32 + t)*256*n_head + h*256 + c];
                    mn = std::min(mn, x); mx = std::max(mx, x);
                }
                const float range = mx - mn, eps = 2e-2f*(std::fabs(mn) + std::fabs(mx)) + 1e-3f;
                const bool prot = mask.prot[(size_t) h*256 + c] != 0;
                const float bound = range/(prot ? 30.0f : 6.0f) + eps;
                for (int t = 0; t < 32; ++t) {
                    const int cell = grp*32 + t;
                    const float x = kf[(size_t) cell*256*n_head + h*256 + c];
                    const float y = ggml_fp16_to_fp32(ok[((size_t) cell*n_head + h)*256 + c]);
                    const double e = std::fabs(x - y);
                    CHECK(e <= bound);
                    (prot ? worst_k4 : worst_k2) = std::max(prot ? worst_k4 : worst_k2, e/std::max(range, 1e-6f));
                }
            }
        }
        for (int cell = 0; cell < 64; ++cell) {
            for (int j = 0; j < 8; ++j) {
                float mn = 1e30f, mx = -1e30f;
                for (int i = 0; i < 32; ++i) {
                    const float x = vf[(size_t) cell*256*n_head + h*256 + j*32 + i];
                    mn = std::min(mn, x); mx = std::max(mx, x);
                }
                const float bound = (mx - mn)/6.0f + 2e-2f*(std::fabs(mn) + std::fabs(mx)) + 1e-3f;
                for (int i = 0; i < 32; ++i) {
                    const int c = j*32 + i;
                    const float x = vf[(size_t) cell*256*n_head + h*256 + c];
                    const float y = ggml_fp16_to_fp32(ov[((size_t) cell*n_head + h)*256 + c]);
                    CHECK(std::fabs(x - y) <= bound);
                    worst_v = std::max(worst_v, (double) std::fabs(x - y)/std::max(mx - mn, 1e-6f));
                }
            }
        }
        for (int cell = 64; cell < n_tok; ++cell) { // exact FP16 tail
            for (int c = 0; c < 256; ++c) {
                const size_t ri = (size_t) cell*256*n_head + h*256 + c, oi = ((size_t) cell*n_head + h)*256 + c;
                CHECK(ggml_fp16_to_fp32(ok[oi]) - kf[ri] == 0.0f);
                CHECK(ggml_fp16_to_fp32(ov[oi]) - vf[ri] == 0.0f);
            }
        }
    }

    // restore: wipe ring group 1 then restore it, rows must equal the dequantized read
    std::vector<ggml_fp16_t> zero((size_t) 256*n_head*32);
    ggml_backend_tensor_set(kr, zero.data(), (size_t) 32*256*n_head*sizeof(ggml_fp16_t), zero.size()*sizeof(ggml_fp16_t));
    run(be, g, rs);
    std::vector<ggml_fp16_t> ring_after(kh.size());
    ggml_backend_tensor_get(kr, ring_after.data(), 0, ggml_nbytes(kr));
    for (int t = 0; t < 32; ++t) for (int h = 0; h < n_head; ++h) for (int c = 0; c < 256; ++c) {
        const int cell = 32 + t;
        CHECK(ring_after[(size_t) cell*256*n_head + h*256 + c] == ok[((size_t) cell*n_head + h)*256 + c]);
    }

    // ---- byte accounting per token (all layers of one head set) vs FP16 / Q8_0 / Q4_0 ----
    std::vector<uint32_t> nprot(n_head, 64);
    const auto fp = llama_oarskv_layer_footprint(nprot, 32768, 0);
    const double pk_tok = (double) (fp.packed_k + fp.packed_v)/32768;
    const double fp16 = 2.0*256*n_head*2, q8 = 2.0*256*n_head*34/32, q4 = 2.0*256*n_head*18/32;
    printf("bytes/token/layer: packed %.1f  fp16 %.1f  q8_0 %.1f  q4_0 %.1f  (%.2fx / %.2fx / %.2fx smaller)\n",
           pk_tok, fp16, q8, q4, fp16/pk_tok, q8/pk_tok, q4/pk_tok);
    printf("worst err/range: K4 %.4f (<=0.0333) K2 %.4f (<=0.1667) V2 %.4f (<=0.1667)\n", worst_k4, worst_k2, worst_v);
    CHECK(pk_tok < q4 && pk_tok < q8 && pk_tok < fp16);

    ggml_backend_buffer_free(ob); ggml_backend_buffer_free(buf);
    ggml_free(g); ggml_free(ctx); ggml_backend_free(be);
    printf("test-kv-oarskv-2p5bit: OK\n");
    return 0;
}
