// QWEN4-CTRL-TENSOR-Q8-FLOOR-1: quantize a tiny synthetic GGUF and check the resulting tensor types

#include "llama.h"
#include "ggml.h"
#include "gguf.h"

#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

static int n_pass = 0;
static int n_fail = 0;

static const char * PATH_IN  = "test-qwen4-ctrl-q8-floor-in.gguf";
static const char * PATH_OUT = "test-qwen4-ctrl-q8-floor-out.gguf";

static const std::vector<std::string> KEEP = {
    "blk.0.ssm_beta.weight", "blk.0.ssm_alpha.weight", "blk.0.ssm_beta_alpha.weight",
    "blk.0.ssm_ba.weight", "blk.0.ple_conv1d.weight",
};

static const std::vector<std::string> HC = {
    "blk.0.hc_attn_down.weight", "blk.0.hc_attn_up.weight", "blk.0.hc_attn_inject.weight",
    "blk.0.hc_attn_down_inject.weight", "blk.0.hc_ffn_down.weight", "blk.0.hc_ffn_up.weight",
    "blk.0.hc_ffn_inject.weight", "blk.0.hc_ffn_down_inject.weight", "output_hc_down.weight",
    "output_hc_up.weight", "blk.0.nextn.hc_head_down.weight", "blk.0.nextn.hc_head_up.weight",
};

static const std::vector<std::string> REGULAR = {
    "blk.0.attn_q.weight", "blk.0.attn_output.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight",
};

static std::vector<std::string> all_names() {
    std::vector<std::string> res = KEEP;
    res.insert(res.end(), HC.begin(), HC.end());
    res.insert(res.end(), REGULAR.begin(), REGULAR.end());
    return res;
}

static void write_input(const std::string & arch, ggml_type src_type) {
    ggml_context * ctx = ggml_init({ 64u*1024*1024, nullptr, false });
    gguf_context * g   = gguf_init_empty();

    auto u32 = [&](const std::string & key, uint32_t v) { gguf_set_val_u32(g, (arch + "." + key).c_str(), v); };

    gguf_set_val_str(g, "general.architecture", arch.c_str());
    u32("context_length",       128);
    u32("embedding_length",     256);
    u32("block_count",          1);
    u32("feed_forward_length",  256);
    u32("attention.head_count", 4);
    gguf_set_val_f32(g, (arch + ".attention.layer_norm_rms_epsilon").c_str(), 1e-6f);
    if (arch == "qwen4exp") {
        const int32_t sections[4] = { 8, 12, 12, 0 };
        gguf_set_arr_data(g, "qwen4exp.rope.dimension_sections", GGUF_TYPE_INT32, sections, 4);
        u32("ssm.conv_kernel",             4);
        u32("ssm.inner_size",              256);
        u32("ssm.state_size",              16);
        u32("ssm.time_step_rank",          8);
        u32("ssm.group_count",             4);
        u32("hyper_connection.count",      4);
        u32("hyper_connection.low_rank",   32);
        u32("attention.indexer.head_count", 4);
        u32("attention.indexer.key_length", 32);
        u32("attention.indexer.top_k",      4);
    }

    for (const auto & name : all_names()) {
        const bool conv = name.find("ple_conv1d") != std::string::npos;
        ggml_tensor * t = conv ? ggml_new_tensor_3d(ctx, src_type, 4, 1, 256)
                               : ggml_new_tensor_2d(ctx, src_type, 256, 32);
        ggml_set_name(t, name.c_str());
        std::vector<float> data(ggml_nelements(t));
        for (size_t i = 0; i < data.size(); ++i) {
            data[i] = (float) ((int) (i % 97) - 48) / 97.0f;
        }
        if (src_type == GGML_TYPE_F32) {
            memcpy(t->data, data.data(), ggml_nbytes(t));
        } else if (src_type == GGML_TYPE_F16) {
            ggml_fp32_to_fp16_row(data.data(), (ggml_fp16_t *) t->data, data.size());
        } else {
            ggml_fp32_to_bf16_row(data.data(), (ggml_bf16_t *) t->data, data.size());
        }
        gguf_add_tensor(g, t);
    }

    gguf_write_to_file(g, PATH_IN, false);
    gguf_free(g);
    ggml_free(ctx);
}

// returns the output tensor types, empty on failure
static std::map<std::string, ggml_type> quantize(llama_ftype ftype, bool pure, const llama_model_tensor_override * overrides) {
    std::vector<float> ones(256*256, 1.0f);
    const auto names = all_names();
    std::vector<llama_model_imatrix_data> imatrix;
    for (const auto & name : names) {
        // one value per column per expert
        const size_t n = name.find("ple_conv1d") != std::string::npos ? 4*256 : 256;
        imatrix.push_back({ name.c_str(), ones.data(), n });
    }
    imatrix.push_back({ nullptr, nullptr, 0 });

    llama_model_quantize_params params = llama_model_quantize_default_params();
    params.ftype        = ftype;
    params.pure         = pure;
    params.nthread      = 2;
    params.tt_overrides = overrides;
    params.imatrix      = imatrix.data();

    std::map<std::string, ggml_type> res;
    std::remove(PATH_OUT);
    if (llama_model_quantize(PATH_IN, PATH_OUT, &params) != 0) {
        return res;
    }
    gguf_context * g = gguf_init_from_file(PATH_OUT, { true, nullptr });
    if (g) {
        for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
            res[gguf_get_tensor_name(g, i)] = gguf_get_tensor_type(g, i);
        }
        gguf_free(g);
    }
    return res;
}

static void check(bool ok, const std::string & what) {
    if (ok) {
        ++n_pass;
    } else {
        ++n_fail;
        fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

int main() {
    const llama_ftype presets[] = { LLAMA_FTYPE_MOSTLY_Q4_K_M, LLAMA_FTYPE_MOSTLY_IQ3_XXS, LLAMA_FTYPE_MOSTLY_Q6_K };

    for (ggml_type src : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        write_input("qwen4exp", src);
        for (llama_ftype ftype : presets) {
            const std::string tag = std::string(ggml_type_name(src)) + " ftype " + std::to_string(ftype) + " ";
            auto res = quantize(ftype, false, nullptr);
            check(res.size() == all_names().size(), tag + "quantize");
            for (const auto & n : KEEP)    { check(res[n] == src,             tag + "keep "    + n); }
            for (const auto & n : HC)      { check(res[n] == GGML_TYPE_Q8_0,  tag + "floor "   + n); }
            for (const auto & n : REGULAR) { check(ggml_is_quantized(res[n]) && res[n] != GGML_TYPE_Q8_0, tag + "regular " + n); }
        }
    }

    write_input("qwen4exp", GGML_TYPE_F32);

    // --pure bypasses both rules
    {
        auto res = quantize(LLAMA_FTYPE_MOSTLY_Q4_K_M, true, nullptr);
        check(res.size() == all_names().size(), "pure quantize");
        for (const auto & n : all_names()) {
            // ple_conv1d has 4 columns, so the shape fallback turns it into F16
            const ggml_type exp = n.find("ple_conv1d") != std::string::npos ? GGML_TYPE_F16 : GGML_TYPE_Q4_K;
            check(res[n] == exp, "pure " + n);
        }
    }

    // explicit --tensor-type bypasses both rules, including an override equal to the default type
    for (llama_ftype ftype : { LLAMA_FTYPE_MOSTLY_Q4_K_M, LLAMA_FTYPE_MOSTLY_Q6_K }) {
        const llama_model_tensor_override overrides[] = {
            { "hc_attn_down\\.weight", GGML_TYPE_Q4_K },
            { "ssm_beta\\.weight",     GGML_TYPE_Q4_K },
            { "ple_conv1d",            GGML_TYPE_F16  },
            { nullptr,                 GGML_TYPE_COUNT },
        };
        auto res = quantize(ftype, false, overrides);
        check(res["blk.0.hc_attn_down.weight"] == GGML_TYPE_Q4_K, "override hc_attn_down");
        check(res["blk.0.ssm_beta.weight"]     == GGML_TYPE_Q4_K, "override ssm_beta");
        check(res["blk.0.ple_conv1d.weight"]   == GGML_TYPE_F16,  "override ple_conv1d");
        check(res["blk.0.hc_attn_up.weight"]   == GGML_TYPE_Q8_0, "non-overridden hc");
        check(res["blk.0.ssm_alpha.weight"]    == GGML_TYPE_F32,  "non-overridden ssm_alpha");
    }

    // other architectures are unaffected
    write_input("llama", GGML_TYPE_F32);
    {
        auto res = quantize(LLAMA_FTYPE_MOSTLY_Q6_K, false, nullptr);
        check(res.size() == all_names().size(), "llama quantize");
        for (const auto & n : all_names()) {
            const ggml_type exp = n.find("ple_conv1d") != std::string::npos ? GGML_TYPE_F16 : GGML_TYPE_Q6_K;
            check(res[n] == exp, "llama " + n);
        }
    }

    std::remove(PATH_IN);
    std::remove(PATH_OUT);

    printf("test-qwen4-ctrl-q8-floor: %d passed, %d failed\n", n_pass, n_fail);
    return n_fail == 0 ? 0 : 1;
}
