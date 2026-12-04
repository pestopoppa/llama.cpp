#pragma once

// S1-Q4-FUSE Track C: qwen4exp PLE + QSA elementwise tails on the CUDA/HIP backend (gfx90a target).
// GGML_HIP_Q4_TAIL_FUSE=0 disables every fusion here (the ops then run unfused: single-binary ABBA arm).
// GGML_HIP_Q4_TAIL_FUSE_MASK=<bits> (default 0xF) selects kinds: 1 QSA_POOL, 2 PLE_GATE, 4 PLE_GATED, 8 PLE_CONV_TAIL.
//
//  Q4T_QSA_POOL      SCALE(ADD(..ADD(CONT(VIEW m_0), CONT(VIEW m_1))..CONT(VIEW m_{r-1})))   2r launches -> 1
//                    (build_qsa_top_k block mean; n_rc == 0 cache-suffix graphs launch nothing; n_stream via ne2)
//  Q4T_PLE_GATE      SIGMOID(MUL(SGN(S), SQRT(CLAMP(ABS(S))))), S = SCALE(sum_rows)          7 launches -> 1
//  Q4T_PLE_GATED     MUL(REPEAT(RESHAPE(value)), gate)                                         2 launches -> 1
//  Q4T_PLE_CONV_TAIL ADD(hidden, ADD(gated, RESHAPE(SILU(sum_k MUL(CONT(T(VIEW padded_k)), [CAST]CONT(VIEW w_k))))))
//                    4K+1 (+K casts) launches -> 1. `padded` (the concat with the conv history) is an INPUT, never
//                    elided: the per-rollback-slot CPYs into conv_states_all that build_conv_state_at expands stay
//                    untouched, so recurrent state + TAG_RECURRENT_ROLLBACK_SPLITS slots are written exactly as before.
//
// Numerics: every fused kernel evaluates the unfused per-element expressions in the same order. Ops that were separate
// kernels (mul then add) use __fmul_rn/__fadd_rn so the compiler cannot contract them into an FMA the unfused graph
// never executed; SCALE keeps scale.cu's literal `s * x + b` (same TU flags -> same contraction as scale.cu).
//
// Safety (same rules as hc-fuse-plan.h, C7R):
//  1. an intermediate is elided only if ALL its consumers in this split AND in the whole graph (cgraph->use_counts) are
//     inside the chain, and it is not a graph output;
//  2. per anchor, after planning: no node computed between the chain start and the anchor may write memory overlapping
//     a fused input; dst may overlap an input only as an exact same-index alias; failing anchors are un-elided, to a
//     fixed point;
//  3. graph_optimize registers add_alloc_dep(root(input), anchor) for every gallocr-managed input so rule 2 rarely fires;
//  4. nodes already claimed by the hc plan (Track A) are never touched; single-stream graphs only (caller gates on
//     concurrent_events.empty()); run() is launch-only: no host sync, no malloc, no memcpy -> HIP-graph-capture safe.

#include "common.cuh"

#include "hc-fuse-plan.h"

#include <unordered_map>
#include <unordered_set>
#include <vector>

#define Q4T_MAX_TAPS 16

enum ggml_cuda_q4t_kind {
    Q4T_QSA_POOL      = 1,
    Q4T_PLE_GATE      = 2,
    Q4T_PLE_GATED     = 4,
    Q4T_PLE_CONV_TAIL = 8,
};

struct ggml_cuda_q4t_anchor {
    ggml_cuda_q4t_kind kind = Q4T_QSA_POOL;
    // dense inputs: POOL -, GATE: a = sum_rows out | GATED: a = value view [E,1,T], b = gate [1,H,T]
    //               CONV_TAIL: a = hidden, b = gated
    const ggml_tensor * a = nullptr;
    const ggml_tensor * b = nullptr;
    // strided taps (POOL: member slices | CONV_TAIL: padded views in [t, c, s] order), tap k pairs with wk[k]
    int                 n_taps = 0;
    const ggml_tensor * tap[Q4T_MAX_TAPS] = {};
    const ggml_tensor * wk[Q4T_MAX_TAPS]  = {};   // CONV_TAIL: VIEW of the conv weight, [1, hc_dim], channel stride nb[1]
    float s = 1.0f, bias = 0.0f;                  // SCALE op params
    float lo = 0.0f, hi = 0.0f;                   // CLAMP op params
    const ggml_tensor * same_index_ok = nullptr;  // input dst may alias element-for-element
};

struct ggml_cuda_q4t_plan {
    std::unordered_set<const ggml_tensor *>                                  skip;
    std::unordered_map<const ggml_tensor *, ggml_cuda_q4t_anchor>             anchors;
    std::unordered_map<const ggml_tensor *, std::vector<const ggml_tensor *>> chains;  // anchor -> elided nodes
    int n_unsafe = 0;
};

bool     ggml_cuda_q4_tail_fuse_enabled();
// hc may be nullptr; its skip+anchor nodes are excluded. check_addresses=false: graph_optimize (no data yet, relaxed
// global-use check -- the result is only used to EXTEND lifetimes, which is always safe).
void     ggml_cuda_q4_tail_fuse_plan(const ggml_cgraph * cgraph, const ggml_cuda_hc_plan * hc, ggml_cuda_q4t_plan & plan,
                                     bool check_addresses = true,
                                     const std::unordered_set<const ggml_tensor *> * claimed = nullptr);  // Track A nodes
int      ggml_cuda_q4_tail_fuse_mode_sig();  // HIP-graph capture key: enabled | MASK
void     ggml_cuda_q4_tail_fuse_add_alloc_deps(ggml_cgraph * cgraph,
                                               void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
                                               void * user_data);
void     ggml_cuda_q4_tail_fuse_run(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_q4t_anchor & an);
uint64_t ggml_cuda_q4_tail_fuse_n_calls();
