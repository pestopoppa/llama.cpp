#include "common.cuh"

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);

// INK2-GDN-FUSION-AUDIT: alias classification of a fused SSM_CONV(+ADD)+SILU output against the fused op's inputs.
//   NONE          : the fused output overlaps no non-elided input -> plain fused kernel.
//   INPLACE_SAFE  : the output overlaps ONLY the conv window src[0], and every element thread (s, c) writes lies inside
//                   thread (s, c)'s own window (out[c, i, s] == x[s][c][k + i], k + n_t <= d_conv - 1 + n_t, n_t <= 8):
//                   the alias-safe kernel reads the whole window into registers before writing.
//   UNSAFE        : any other overlap (weights, bias, tree inputs, or a cross-thread overlap of the window, e.g. the
//                   contiguous out == x placement, where out[c] lands in the window of thread c / d_conv) -> do not fuse.
enum ggml_cuda_ssm_conv_alias {
    GGML_CUDA_SSM_CONV_ALIAS_NONE         = 0,
    GGML_CUDA_SSM_CONV_ALIAS_INPLACE_SAFE = 1,
    GGML_CUDA_SSM_CONV_ALIAS_UNSAFE       = 2,
};

ggml_cuda_ssm_conv_alias ggml_cuda_ssm_conv_classify_alias(const ggml_tensor * conv, const ggml_tensor * bias, const ggml_tensor * out);

// GGML_HIP_SSM_CONV_FUSION_STATS=1: relaxed atomic counters (no-ops when unset), logged at graph eval
// (power-of-two eval counts, only when changed) and at process exit.
enum ggml_cuda_ssm_conv_stat {
    GGML_CUDA_SSM_CONV_STAT_HIT_SILU = 0,     // fused SSM_CONV+SILU
    GGML_CUDA_SSM_CONV_STAT_HIT_ADD_SILU,     // fused SSM_CONV+ADD+SILU
    GGML_CUDA_SSM_CONV_STAT_HIT_INPLACE,      // of the hits: alias-safe in-place kernel
    GGML_CUDA_SSM_CONV_STAT_ALIAS_REJECT,     // pattern matched but rejected by the alias classifier
    GGML_CUDA_SSM_CONV_STAT_MISS,             // SSM_CONV executed unfused (no pattern / fusion disabled / rejected)
    GGML_CUDA_SSM_CONV_STAT_VEC4,             // launches of the float4 (dwordx4) decode kernel
    GGML_CUDA_SSM_CONV_STAT_SCALAR,           // launches of the scalar kernels (incl. tree / long-token)
    GGML_CUDA_SSM_CONV_STAT_COUNT
};

bool ggml_cuda_ssm_conv_stats_enabled();
void ggml_cuda_ssm_conv_stats_add(ggml_cuda_ssm_conv_stat s);
void ggml_cuda_ssm_conv_stats_on_graph_eval();
// test witness (exported via get_proc_address "ggml_backend_cuda_ssm_conv_fusion_stats"): fills
// out[GGML_CUDA_SSM_CONV_STAT_COUNT]; counts are only maintained when GGML_HIP_SSM_CONV_FUSION_STATS=1.
void ggml_cuda_ssm_conv_fusion_stats(uint64_t * out);
