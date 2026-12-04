#pragma once

// S1-Q4-FUSE Track A: fused hyper-connection mix + merged-inject combine for qwen4exp on HIP/gfx90a (wave64).
// See qwen4-hc-fuse-plan.h for the matched graph patterns and the buffer-lifetime safety rules.
//
//   mix     (src/models/qwen4exp.cpp build_hc_mix, ~11 nodes / 8-9 launches)  -> 2 launches (k_q4hc_down, k_q4hc_up)
//                                                                                 or 1 (k_q4hc_mix1, GGML_HIP_Q4_HC_FUSE_1K=1)
//   combine (build_hc_combine, merged #31028 and un-merged forms, 5-6 launches) -> 1 launch  (k_q4hc_combine)
//
// GGML_HIP_Q4_HC_FUSE      default 1. 0 = off (the graph runs exactly as before: H13b hc-fuse + stock kernels, so one binary
//                          gives the ABBA/KLD baseline), 1 = mix + combine, 2 = mix only, 3 = combine only.
// GGML_HIP_Q4_HC_FUSE_Q8   default 1. 0 = leave mixes with Q8_0 hc weights (Qwen4 attn-side hc_attn_*) unfused.
//                          The fused Q8_0 dot is FP32-activation x dequantized-weight; the stock MMVQ path quantizes the
//                          activation to q8_1 first, so on Q8_0 layers fused-vs-unfused is NOT bit-close (it is closer to
//                          the FP32 reference). Gate it on KLD vs the A/A floor, not on bit parity.
// GGML_HIP_Q4_HC_FUSE_MAX_T default 8 (1..8). Largest n_tokens fused (decode = 1, MTP verify <= 8).
// GGML_HIP_Q4_HC_FUSE_1K  default 0. 1 = run each mix as ONE launch (k_q4hc_mix1: down + up roles, the up blocks
//                          spin on a device counter until every down block stored lo/xn; roles from a dispatch ticket,
//                          so no co-residency assumption). Needs w_down and w_up of the same type, else 2 launches.
//                          Uses one per-device counter set: do not enable if two mixes can run on concurrent streams.
// GGML_HIP_Q4_WAVE3A      default 1. 0 = wave2 kernels exactly (ABBA baseline). 1 = (a) T == 1 mixes also write the
//                          Q8_1 prequant of their output into the claimed L2-hot preq cache (ggml_cuda_q8_m1_preq_claim),
//                          so the next Q8 GEMV skips q8_prequant_vecs_f32; (b) Q8_0 weight loads stay global_load and
//                          branch-free (bit-identical weights). Per-device emission counters: same concurrent-stream
//                          caveat as _1K. Part of the HIP-graph capture key.
//
// HIP-graph capture: the plan is built on the host before the node loop (same place as H13b); the kernels take only
// device pointers that ggml-alloc already owns (no pool/malloc, no host sync, no memcpy), so they capture and replay as-is.

#include "common.cuh"

#include "qwen4-hc-fuse-plan.h"

bool     ggml_cuda_q4hc_enabled();
void     ggml_cuda_q4hc_fuse_plan(const ggml_cgraph * cgraph, ggml_cuda_q4hc_plan & plan);
uint64_t ggml_cuda_q4hc_n_calls();
int      ggml_cuda_q4hc_mode_sig();  // HIP-graph capture key: GGML_HIP_Q4_HC_FUSE mode | Q8 | MAX_T | 1K | WAVE2B | WAVE3A
// graph_optimize: keep fused inputs (x, gamma, res, bo, inj) and reused scratch nodes live until their anchor runs
void     ggml_cuda_q4hc_add_alloc_deps(ggml_cgraph * cgraph, void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
                                       void * user_data);

// Node-loop hooks. Return true when `node` belongs to a fused chain of that kind: either elided (nothing to do) or the
// anchor (the fused kernels were launched on ctx.stream()). The caller then `continue`s.
bool ggml_cuda_try_qwen4_hc_mix(ggml_backend_cuda_context & ctx, const ggml_cuda_q4hc_plan & plan, ggml_tensor * node);
bool ggml_cuda_try_qwen4_hc_combine(ggml_backend_cuda_context & ctx, const ggml_cuda_q4hc_plan & plan, ggml_tensor * node);
