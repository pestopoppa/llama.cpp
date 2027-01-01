llama_add_compile_flags()

function(llama_build source)
    set(TEST_SOURCES ${source} ${ARGN})

    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_link_libraries(${TEST_TARGET} PRIVATE llama llama-common)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
endfunction()

function(llama_set_test_library_path test_name test_target)
    if (NOT WIN32)
        set_property(TEST ${test_name} APPEND PROPERTY ENVIRONMENT_MODIFICATION
            "LD_LIBRARY_PATH=path_list_prepend:$<TARGET_FILE_DIR:${test_target}>"
        )
    endif()
endfunction()

function(llama_set_test_runtime_library_path test_name)
    if (NOT WIN32)
        set_property(TEST ${test_name} APPEND PROPERTY ENVIRONMENT_MODIFICATION
            "LD_LIBRARY_PATH=path_list_prepend:${CMAKE_RUNTIME_OUTPUT_DIRECTORY}"
        )
    endif()
endfunction()

function(llama_test target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    set(TEST_TARGET ${target})

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
    llama_set_test_library_path(${TEST_NAME} ${TEST_TARGET})
endfunction()

if (GGML_NATIVE AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND NOT MSVC)
    include(CheckCXXSourceCompiles)
    include(CMakePushCheckState)
    cmake_push_check_state(RESET)
    set(CMAKE_REQUIRED_FLAGS "-march=native")
    check_cxx_source_compiles("
        #if !defined(__AVX512VBMI__) || !defined(__AVX512VBMI2__) || !defined(__AVX512VNNI__) || !defined(__AVX512BW__) || !defined(__F16C__)
        #error Unsupported CPU
        #endif
        int main() { return 0; }" FROST_ZEN5_NATIVE)
    cmake_pop_check_state()
    if (FROST_ZEN5_NATIVE)
        find_package(Threads REQUIRED)
        add_executable(test-krn-frost-zen5-parity test-krn-frost-zen5-parity.cpp)
        target_compile_features(test-krn-frost-zen5-parity PRIVATE cxx_std_14)
        target_compile_options(test-krn-frost-zen5-parity PRIVATE -march=native)
        target_include_directories(test-krn-frost-zen5-parity PRIVATE ../ggml/src)
        target_link_libraries(test-krn-frost-zen5-parity PRIVATE Threads::Threads)
        llama_test(test-krn-frost-zen5-parity)
    endif()
endif()

function(llama_test_cmd target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND ${target}
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
    llama_set_test_runtime_library_path(${TEST_NAME})
endfunction()

# Builds and runs a test source file.
# Optional args:
# - NAME: name of the executable & test target (defaults to the source file name without extension)
# - LABEL: label for the test (defaults to main)
# - ARGS: arguments to pass to the test executable
# - WORKING_DIRECTORY
function(llama_build_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS} get-model.cpp)

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE llama-common)

    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
    llama_set_test_library_path(${TEST_TARGET} ${TEST_TARGET})
endfunction()

option(LLAMA_GLM_DSA_ORACLE_TESTS "llama: build GLM DSA oracle scaffold tests" OFF)

if (LLAMA_GLM_DSA_ORACLE_TESTS)
    add_executable(test-glm-dsa-top-k-mask test-glm-dsa-top-k-mask.cpp)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS test-glm-dsa-top-k-mask RUNTIME)
    endif()
    llama_test(test-glm-dsa-top-k-mask)
endif()

# build test-tokenizer-0 target once and add many tests
llama_build(test-tokenizer-0.cpp)

llama_test(test-tokenizer-0 NAME test-tokenizer-0-bert-bge          ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-bert-bge.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-command-r         ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-command-r.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-coder    ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-coder.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-llm      ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-llm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-falcon            ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gemma-4           ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gpt-2             ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-bpe         ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-spm         ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-mpt               ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-phi-3             ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-phi-3.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen2             ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen35            ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen35.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-refact            ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-starcoder         ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

if (NOT WIN32)
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-tokenizers-repo.sh
        NAME test-tokenizers-ggml-vocabs
        WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
        ARGS https://huggingface.co/ggml-org/vocabs ${PROJECT_SOURCE_DIR}/models/ggml-vocabs
    )
endif()

if (LLAMA_LLGUIDANCE)
    llama_build_and_test(test-grammar-llguidance.cpp ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
endif ()

llama_build_and_test(test-dflash-dev-select.cpp)
llama_build_and_test(test-kv-fa-rows-unified.cpp)
if (GGML_CPU AND NOT GGML_BACKEND_DL)
    llama_build_and_test(test-kv-lofar-rope-banddrop.cpp)
    target_include_directories(test-kv-lofar-rope-banddrop PRIVATE ../ggml/src/ggml-cpu)
    target_link_libraries(test-kv-lofar-rope-banddrop PRIVATE ggml-cpu)
    if (GGML_NATIVE AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND NOT MSVC)
        target_compile_options(test-kv-lofar-rope-banddrop PRIVATE -march=native)
    endif()
endif()
llama_build_and_test(test-cpu-fa-prefetch-headmajor.cpp)

if (TARGET ggml-cpu AND NOT GGML_BACKEND_DL)
    add_executable(test-cpu-moe-group-reuse test-cpu-moe-group-reuse.cpp)
    target_include_directories(test-cpu-moe-group-reuse PRIVATE ../ggml/src)
    target_link_libraries(test-cpu-moe-group-reuse PRIVATE ggml ggml-cpu Threads::Threads)
    if (GGML_NATIVE AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND NOT MSVC)
        target_compile_options(test-cpu-moe-group-reuse PRIVATE -march=native)
    endif()
    llama_test(test-cpu-moe-group-reuse)
endif()
target_include_directories(test-kv-fa-rows-unified PRIVATE ${PROJECT_SOURCE_DIR}/src)
llama_build_and_test(test-ngram-simple-index.cpp)
llama_build_and_test(test-spec-suffix-v5.cpp)
llama_build_and_test(test-i8gemm-asm-dispatch.cpp) # Wave 32A AITER i8gemm: BpreShuffle map, selector, kernargs (no GPU)
llama_build_and_test(test-qwen4-hc-alloc-guard.cpp) # QWEN4-HC-OVERLAP-AND-ALLOC-GUARD-1 (CPU always, GPU when visible)
llama_build_and_test(test-hip-ple-pinned.cpp) # LLAMA_PLE_PINNED mapped-host GET_ROWS parity (skips without ROCm)
llama_build(test-multiseq-ubatch.cpp)
llama_build(test-recurrent-state-rollback.cpp get-model.cpp)
add_library(test-gdn-kvbuffer-ref OBJECT ../src/llama-gdn-kvbuffer.cpp)
target_include_directories(test-gdn-kvbuffer-ref PUBLIC ../src ../ggml/include)
target_link_libraries(test-gdn-kvbuffer-ref PUBLIC ggml-base)
add_executable(test-gdn-kvbuffer-cpu test-gdn-kvbuffer-cpu.cpp)
target_link_libraries(test-gdn-kvbuffer-cpu PRIVATE test-gdn-kvbuffer-ref)
llama_test(test-gdn-kvbuffer-cpu ARGS --bench-iters 100)
if (LLAMA_TESTS_INSTALL)
    install(TARGETS test-gdn-kvbuffer-cpu RUNTIME)
endif()
if (GGML_HIP)
    add_executable(test-gdn-kvbuffer-hip test-gdn-kvbuffer-hip.cpp)
    get_target_property(gdn_archs ggml-hip-gdn-kvbuffer HIP_ARCHITECTURES)
    set_target_properties(test-gdn-kvbuffer-hip PROPERTIES LINKER_LANGUAGE CXX HIP_ARCHITECTURES "${gdn_archs}")
    target_include_directories(test-gdn-kvbuffer-hip PRIVATE ../ggml/src/ggml-cuda)
    target_link_libraries(test-gdn-kvbuffer-hip PRIVATE test-gdn-kvbuffer-ref ggml-hip-gdn-kvbuffer)
    llama_test(test-gdn-kvbuffer-hip LABEL gpu ARGS --no-bench)
endif()
llama_build(test-kshift-probe.cpp)
target_include_directories(test-kshift-probe PRIVATE ${PROJECT_SOURCE_DIR}/src)
llama_build(test-recurrent-rollback-guards.cpp get-model.cpp)
llama_build(test-rowexact-backend-toggle.cpp)
llama_build(test-memory-can-shift.cpp)
llama_build_and_test(test-k31-ea-server-reclaim.cpp)
target_include_directories(test-k31-ea-server-reclaim PRIVATE ${PROJECT_SOURCE_DIR}/src)
llama_build(test-device-accept.cpp)
llama_build(test-device-accept-multiseq.cpp)
llama_build(test-dflash-dev-inject.cpp) # Q8-SERVED-DEV-INJECT-1 ON vs OFF draft/accept identity (needs target + DFlash2 drafter)
llama_build_and_test(test-mmap-evict.cpp LABEL "main")
target_include_directories(test-mmap-evict PRIVATE ${PROJECT_SOURCE_DIR}/src)

# SPEC-GRAM.1 grammar cost microbenchmark (measurement tool, not a test; experimental)
llama_build(bench-grammar-sampler.cpp)

# AK-DTREE-1 greedy token-identity of the path-row tree verify; needs a model argument (qwen35 hybrid, e.g. Qwen3.5-0.8B-Q8_0)
llama_build(test-spec-dtree-verify.cpp)
# [AK-DTREE-2] single tree batch verify (llama_batch.parent + llama_memory_tree_accept) on a hybrid model; needs a model arg
llama_build(test-dtree-batch.cpp)
llama_build_and_test(test-dtree-greedy.cpp ARGS ${PROJECT_SOURCE_DIR}/tests/dtree-greedy-rounds.txt)

if (GGML_CPU)
    if (UNIX AND NOT GGML_BACKEND_DL)
        add_executable(test-cpu-gdn-wy2-chain-l2-chunk test-cpu-gdn-wy2-chain-l2-chunk.cpp)
        target_link_libraries(test-cpu-gdn-wy2-chain-l2-chunk PRIVATE ggml ggml-cpu)
        llama_test(test-cpu-gdn-wy2-chain-l2-chunk)
        set_tests_properties(test-cpu-gdn-wy2-chain-l2-chunk PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    add_executable(test-logit-softcap-fuse test-logit-softcap-fuse.cpp)
    target_link_libraries(test-logit-softcap-fuse PRIVATE ggml)
    add_test(NAME test-logit-softcap-fuse COMMAND test-logit-softcap-fuse)
    set_tests_properties(test-logit-softcap-fuse PROPERTIES ENVIRONMENT "GGML_CPU_LOGIT_SOFTCAP_FUSE=1")
endif()

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # these tests are disabled on Windows because they use internal functions not exported with LLAMA_API (when building with shared libraries)
    llama_build_and_test(test-sampling.cpp)
    llama_build_and_test(test-td-pretemp-grammar-probs.cpp)
    target_include_directories(test-td-pretemp-grammar-probs PRIVATE ${PROJECT_SOURCE_DIR}/src)
    # W13-B fused GDN SSM_CONV->SILU->L2 (q,k) pass == unfused graph (CPU only)
    add_executable(test-gdn-conv-l2-fuse test-gdn-conv-l2-fuse.cpp)
    target_include_directories(test-gdn-conv-l2-fuse PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cpu ${PROJECT_SOURCE_DIR}/ggml/src)
    target_link_libraries(test-gdn-conv-l2-fuse PRIVATE ggml)
    add_test(NAME test-gdn-conv-l2-fuse COMMAND $<TARGET_FILE:test-gdn-conv-l2-fuse>)
    set_property(TEST test-gdn-conv-l2-fuse PROPERTY LABELS main)
    # CPU-TINYBLAS-N67-TAIL-1: tinyBLAS_Q0_AVX column-tail fold == recursive split (bitwise) and == FP32 reference
    add_executable(test-tinyblas-n67-parity test-tinyblas-n67-parity.cpp)
    target_include_directories(test-tinyblas-n67-parity PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cpu ${PROJECT_SOURCE_DIR}/ggml/src)
    target_link_libraries(test-tinyblas-n67-parity PRIVATE ggml ggml-cpu)
    add_test(NAME test-tinyblas-n67-parity COMMAND $<TARGET_FILE:test-tinyblas-n67-parity> WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
    set_property(TEST test-tinyblas-n67-parity PROPERTY LABELS main)
    # LSA-CPU-SPARSE-REHAB: selection == brute-force top-k, all-keys == dense FA bitwise (CPU only;
    # pass the released map as argv[1] / LLAMA_LSA_CPU_TEST_MAP to also check the loader on it)
    add_executable(test-lsa-cpu test-lsa-cpu.cpp)
    target_include_directories(test-lsa-cpu PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(test-lsa-cpu PRIVATE llama ggml)
    add_test(NAME test-lsa-cpu COMMAND $<TARGET_FILE:test-lsa-cpu>)
    set_property(TEST test-lsa-cpu PROPERTY LABELS main)
    llama_build_and_test(test-sampling-greedy-fast.cpp) # GPU-ZOS-2.1 (C2a greedy-fast row kernel == sampler chain)
    llama_build_and_test(test-phase-sampler-seam.cpp) # HARNESS-PHASE-SAMPLER-SEAM-1 think / answer phase temperatures (no model)
    llama_build_and_test(test-spec-dtree-paths.cpp) # AK-DTREE-1 path decomposition (no model)
    llama_build_and_test(test-dtree-device-accept.cpp) # DTREE-DEVICE-TREE-ACCEPT device vs host tree accept, forced ties (no model)
    llama_build_and_test(test-dtree-unified-topk.cpp) # DTREE-UNIFIED-GRAPH-AND-TOPK-D2H-1 chain-parent unification + top-9 tie/rounding guard (no model)
    llama_build_and_test(test-dtree-sampled.cpp) # SPEC-DTREE-DICE V2 sampled tree walk: lossless chi-square, W=1 reduction, T=0 greedy equivalence (no model)
    llama_build_and_test(test-dtree-sampled-v2.cpp) # SPEC-DTREE-SAMPLED-V2 recursive rejection-sampling tree walk: lossless chi-square, W=1 == served rejection, siblings/alt-accepted witnesses (no model)
    llama_build_and_test(test-reasoning-budget.cpp)
    llama_build_and_test(test-grammar-parser.cpp)
    llama_build_and_test(test-grammar-integration.cpp)
    llama_build_and_test(test-grammar-prefix-trie.cpp ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
    set_property(TEST test-grammar-prefix-trie PROPERTY ENVIRONMENT "LLAMA_GRAMMAR_PREFIX_TRIE=1")
    llama_build_and_test(test-llama-grammar.cpp)
    llama_build_and_test(test-batch-alloc.cpp)
    llama_build_and_test(test-kv-host-mirror.cpp) # HSF-5.P host KV mirror, host-side logic (CPU only)
    llama_build_and_test(test-kv-seq-copy.cpp)
    target_include_directories(test-kv-seq-copy PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-kv-prev-tokens.cpp) # Q38FN-CPU-HOST-DEPTH-1 LLAMA_KV_PREV_FAST identity (host-side)
    llama_build_and_test(test-kv-find-slot-bitmap.cpp)
    set_tests_properties(test-kv-find-slot-bitmap PROPERTIES ENVIRONMENT "LLAMA_KV_FIND_SLOT_BITMAP=1")
    add_test(NAME test-kv-find-slot-bitmap-off COMMAND $<TARGET_FILE:test-kv-find-slot-bitmap>)
    set_tests_properties(test-kv-find-slot-bitmap-off PROPERTIES ENVIRONMENT "LLAMA_KV_FIND_SLOT_BITMAP=0")
    llama_build_and_test(test-server-reorder.cpp)
    target_include_directories(test-server-reorder PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    llama_build_and_test(test-server-chunk-store.cpp)
    target_include_directories(test-server-chunk-store PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    llama_build_and_test(test-kpf-staged-disk.cpp) # KPF-STAGED-DISK-CONVERSATION-1: staged persistence faults + non-stall (no model)
    target_include_directories(test-kpf-staged-disk PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    llama_build_and_test(test-kpf-ckpt-thinning-25592.cpp) # KPF-CKPT-THINNING-25592: #28302/#36375 retention + #25592 exact hybrid restore (no model)
    target_include_directories(test-kpf-ckpt-thinning-25592 PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    add_executable(test-kv-spaced-checkpoints-hybrid-prune test-kv-spaced-checkpoints-hybrid-prune.cpp)
    target_compile_features(test-kv-spaced-checkpoints-hybrid-prune PRIVATE cxx_std_17)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS test-kv-spaced-checkpoints-hybrid-prune RUNTIME)
    endif()
    llama_test(test-kv-spaced-checkpoints-hybrid-prune)
    llama_build_and_test(test-dsv41-engram-hash.cpp)
    llama_build_and_test(test-dsa-sparse-attn-oracle.cpp)
    llama_build_and_test(test-ds41-gather-decode-attn.cpp) # DS41-C123.1 gather-form decode attention parity
    llama_build_and_test(test-dsv41-engram-gate.cpp)
    llama_build_and_test(test-spec-rng-poskey.cpp)
    llama_build_and_test(test-prefill-budget-controller.cpp)
    llama_build_and_test(test-spec-dflash2-buffer-slice-arenas.cpp)
    llama_build_and_test(test-spec-bifocal-farslot-kv-budget.cpp)
    llama_build_and_test(test-v15-bifocal-gpu-resident.cpp)
    target_include_directories(test-v15-bifocal-gpu-resident PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(test-v15-bifocal-gpu-resident PRIVATE llama ggml)
    llama_build_and_test(test-spec-dists-trunc.cpp) # SPEC-DISTS-TRUNC capped draft keeps rejection verify (no model)
    llama_build_and_test(test-spec-accept-eog.cpp LABEL "model") # SPEC-STALE-1 (a): EOG stop in the accept loops; needs a model arg
    llama_build_and_test(test-cafe3-controller.cpp) # CAFE-3 online chain-width controller (no model)
    llama_build_and_test(test-dsv41-dspark-rollback.cpp)
    llama_build_and_test(test-ch18b-cells.cpp)
    llama_build_and_test(test-ch18b-policy.cpp)
    target_include_directories(test-ch18b-cells PRIVATE ${PROJECT_SOURCE_DIR})
    target_include_directories(test-ch18b-policy PRIVATE ${PROJECT_SOURCE_DIR})
    llama_build_and_test(test-kv-cache-dsv4-interleave.cpp) # LLAMA-DSV4-CACHE-CLEAR-COMPRESSED-1: 2-slot q8_0/f16 state_read/clear_compressed/rollback isolation (CPU, synthetic model)
    llama_build_and_test(test-dsv41-dspark-mask.cpp)
    llama_build_and_test(test-dsv41-dspark-width.cpp)
    llama_build_and_test(test-mtp-svd-head.cpp)
    llama_build_and_test(test-mtp-vocab-head.cpp) # Q38FN-GEMV2 DRAFTVOCAB subset draft head
    llama_build_and_test(test-mtp-vocab-top-compact.cpp) # compact LLAMA_MTP_DRAFT_VOCAB_TOP logits
    llama_build_and_test(test-q38fn-iq4nl-dispatch.cpp ARGS repack) # Q38FN-GEMV2 F1: server-shaped buffer choice + dispatch
    llama_build_and_test(test-iq4nl-gemv-zmm.cpp) # IQ4NL-GEMV-ZMM: 512-bit AVX-512 ZMM IQ4_NL 8x8 GEMV parity + --bench
    llama_build(test-q38fn-mmid-err.cpp) # Q38FN-GEMV2 KLD diagnosis: served-shape MMID error vs f64
    llama_build_and_test(test-mtp-draft-window.cpp)
    llama_build_and_test(test-mtp-input-reset.cpp)
    llama_build_and_test(test-fa-split-kv-override.cpp)
    llama_build_and_test(test-fold-guard-h12.cpp) # FOLD-GUARD-H12: FA op_params[5] n_seq slot move + H12 fusion guard
    target_include_directories(test-fold-guard-h12 PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    llama_build_and_test(test-qsa-idxk-cache.cpp)
    llama_build_and_test(test-qsa-multi-seq.cpp) # QSA block isolation between the slots of a unified KV cache (no model)
    target_include_directories(test-qsa-multi-seq PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-mixed-slot-graph-reuse.cpp)
    target_include_directories(test-mixed-slot-graph-reuse PRIVATE ${CMAKE_SOURCE_DIR}/src)
    llama_build_and_test(test-topk-exact.cpp)
    llama_build_and_test(test-fa-sparse-topk.cpp)
    llama_build_and_test(test-cpu-qsa-mask-elide.cpp) # CPU-QSA-ELIDE-ASYM-1: mask elision parity, K type != V type
    llama_build_and_test(test-kld-ear.cpp)
    target_include_directories(test-kld-ear PRIVATE ${PROJECT_SOURCE_DIR}/tools/perplexity)
    llama_build_and_test(test-kld-mask.cpp)
    target_include_directories(test-kld-mask PRIVATE ${PROJECT_SOURCE_DIR}/tools/perplexity)
    target_link_libraries(test-kld-mask PRIVATE ${CMAKE_THREAD_LIBS_INIT})
    llama_build_and_test(test-chat.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-chat PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-chat PRIVATE server-context)
    llama_build_and_test(test-chat-input-spans.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-chat-input-spans PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-chat-input-spans PRIVATE server-context)
    llama_build_and_test(test-ct12-chat-input-parse-special.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-ct12-chat-input-parse-special PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-ct12-chat-input-parse-special PRIVATE server-context)
    llama_build_and_test(test-spec-pit-probs.cpp) # SPEC-PIT.1 default-off float64 pit_probs (pit_less/pit_tie)
    target_include_directories(test-spec-pit-probs PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-spec-pit-probs PRIVATE server-context)
    llama_build_and_test(test-kpf-gen-boundary-ckpt.cpp)
    target_include_directories(test-kpf-gen-boundary-ckpt PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd)
    target_link_libraries(test-kpf-gen-boundary-ckpt PRIVATE server-context)
    llama_build_and_test(test-server-prefill-order.cpp)
    target_include_directories(test-server-prefill-order PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    # TODO: disabled on loongarch64 because the ggml-ci node lacks Python 3.8
    if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "loongarch64")
        llama_build_and_test(test-json-schema-to-grammar.cpp   WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
        target_include_directories(test-json-schema-to-grammar PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    endif()

    if (NOT GGML_BACKEND_DL)
        llama_build(test-quantize-stats.cpp)
    endif()

    llama_build(test-gbnf-validator.cpp)

    # build test-tokenizer-1-bpe target once and add many tests
    llama_build(test-tokenizer-1-bpe.cpp)

    # TODO: disabled due to slowness
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-aquila    ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-aquila.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-falcon    ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-2     ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-neox  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-neox.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-llama-bpe ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf --ignore-merges)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-mpt       ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-refact    ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-starcoder ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

    # build test-tokenizer-1-spm target once and add many tests
    llama_build(test-tokenizer-1-spm.cpp)

    llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-llama-spm ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
    #llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-baichuan  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-baichuan.gguf)

    # llama_build_and_test(test-double-float.cpp) # SLOW

    llama_build_and_test(test-llama-archs.cpp)
    llama_build_and_test(test-qwen4exp-fused-rope.cpp)
    llama_build_and_test(test-dca.cpp)
    llama_build_and_test(test-inkling2-schema.cpp)
    target_include_directories(test-inkling2-schema PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-inkling2-anchor-strided.cpp)
    llama_build_and_test(test-inkling2-dspark.cpp)
    target_include_directories(test-inkling2-dspark PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/common)
    llama_build_and_test(test-qwen35-euler-layer-inp.cpp)
    target_include_directories(test-qwen35-euler-layer-inp PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-hybrid-iswa-rs-split.cpp)
    target_include_directories(test-hybrid-iswa-rs-split PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-dflash-hc-last-layer.cpp)
    target_include_directories(test-dflash-hc-last-layer PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-qwen4-dflash-tap-source.cpp) # QWEN4-DFLASH-TAP-SOURCE-1: mean (default) vs attn_mix
    target_include_directories(test-qwen4-dflash-tap-source PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-dflash-fc-norm.cpp)
    target_include_directories(test-dflash-fc-norm PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-kpf-restore-recovery.cpp)
    target_include_directories(test-kpf-restore-recovery PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build(test-kpf-rs1-state-hash.cpp) # KPF-RS-1: needs a real hybrid GGUF (-m), run manually
    target_include_directories(test-kpf-rs1-state-hash PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_test(test-kpf-rs1-state-hash NAME test-kpf-rs1-state-hash LABEL main ARGS --ns-selftest) # model-free leg only
    llama_build_and_test(test-kpf-rs-refused-ctr.cpp) # KPF-RS-1-REFUSED-CTR: refused recurrent rollback counter API & guards
    target_include_directories(test-kpf-rs-refused-ctr PRIVATE ${PROJECT_SOURCE_DIR}/src)
    # Monitor M4 (KVQ-ROT-SPLIT-KV-1): independent LLAMA_ATTN_ROT_K / LLAMA_ATTN_ROT_V switches + DISABLE=1 precedence (runs on CPU)
    llama_build_and_test(test-m4-kvrot-split.cpp)
    target_include_directories(test-m4-kvrot-split PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-kv-tundra-exact-tail.cpp)
    target_include_directories(test-kv-tundra-exact-tail PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-kv-oarskv-2p5bit.cpp) # V15-OARSKV: mask loader + CPU op round trip (CPU only)
    target_include_directories(test-kv-oarskv-2p5bit PRIVATE ${PROJECT_SOURCE_DIR}/src)
    # P6 (DF2-SINGLE-SYNC-RING-1): single-sync dirty-bit tracking + DFlash2 accessor sync collapse (runs on CPU)
    llama_build_and_test(test-p6-df2-single-sync.cpp)
    target_include_directories(test-p6-df2-single-sync PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_test(test-llama-archs NAME test-yarn-kshift LABEL main ARGS --yarn-kshift -s 1234)

    set(MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models/")
    file(MAKE_DIRECTORY "${MODEL_DIR}")

    llama_test(
        test-llama-archs
        NAME test-generate-models
        LABEL main
        ARGS -o "${MODEL_DIR}"
    )
    set_tests_properties(test-generate-models PROPERTIES
        FIXTURES_SETUP generate-models
    )

    llama_test(
        test-recurrent-state-rollback
        LABEL main
        ARGS -m "${MODEL_DIR}/qwen35-dense.gguf"
    )
    set_tests_properties(test-recurrent-state-rollback PROPERTIES
        FIXTURES_REQUIRED generate-models
    )

    llama_test(
        test-memory-can-shift
        NAME test-memory-can-shift-qwen35
        LABEL main
        ARGS -m "${MODEL_DIR}/qwen35-dense.gguf"
    )
    set_tests_properties(test-memory-can-shift-qwen35 PROPERTIES
        FIXTURES_REQUIRED generate-models
    )

    llama_test(
        test-memory-can-shift
        NAME test-memory-can-shift-nemotron-h
        LABEL main
        ARGS -m "${MODEL_DIR}/nemotron_h-dense.gguf"
    )
    set_tests_properties(test-memory-can-shift-nemotron-h PROPERTIES
        FIXTURES_REQUIRED generate-models
    )

    llama_test(
        test-recurrent-state-rollback
        NAME test-recurrent-state-rollback-nemotron-h
        LABEL main
        ARGS -m "${MODEL_DIR}/nemotron_h-dense.gguf"
    )
    set_tests_properties(test-recurrent-state-rollback-nemotron-h PROPERTIES
        FIXTURES_REQUIRED generate-models
    )

    # PFXC-SAVE-2 (upstream #32758): a failed draft restore must leave the --cache-ram entry loadable
    llama_build(test-server-prompt-cache-restore.cpp)
    target_include_directories(test-server-prompt-cache-restore PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-prompt-cache-restore PRIVATE server-context)
    llama_test(
        test-server-prompt-cache-restore
        LABEL main
        ARGS -m "${MODEL_DIR}/qwen3-dense.gguf"
    )
    set_tests_properties(test-server-prompt-cache-restore PROPERTIES
        FIXTURES_REQUIRED generate-models
    )

    # PFXC-SAVE-2 (upstream #30137): shared checkpoint buffers, no zero-fill, --cache-ram accounting
    llama_build_and_test(test-server-prompt-cache-sharing.cpp)
    target_include_directories(test-server-prompt-cache-sharing PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-prompt-cache-sharing PRIVATE server-context)

    # KV-PROMPTCACHE-SAVE-AND-KEEP-RESTORE-1: protected restore entry, disk spill + disk->RAM reload, tight-cap direct spill
    llama_build_and_test(test-prompt-cache-save-keep.cpp)
    target_include_directories(test-prompt-cache-save-keep PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-prompt-cache-save-keep PRIVATE server-context)

    # chunk-KV reuse (P1): f32 K/V caches so the shift exactness gates are not confounded by re-quantisation
    llama_build(test-chunk-kv.cpp)
    target_include_directories(test-chunk-kv PRIVATE ${PROJECT_SOURCE_DIR}/src)
    foreach(CKV_ARCH llama qwen3 qwen3vl qwen35)
        llama_test(
            test-chunk-kv
            NAME test-chunk-kv-${CKV_ARCH}
            LABEL main
            ARGS -m "${MODEL_DIR}/${CKV_ARCH}-dense.gguf" -ctk f32 -ctv f32
        )
        set_tests_properties(test-chunk-kv-${CKV_ARCH} PROPERTIES
            FIXTURES_REQUIRED generate-models
        )
        if (CKV_ARCH STREQUAL "llama")
            # random rope_freqs in the generated model; see test-chunk-kv.cpp
            set_tests_properties(test-chunk-kv-${CKV_ARCH} PROPERTIES ENVIRONMENT "CKV_SKIP_K_GATE=1")
        endif()
    endforeach()

    # chunk-KV reuse (P1, KPF-62.4): sparse recompute by explicit-position batches, gate G0 (qwen35 = refusal path)
    llama_build(test-chunk-kv-recompute.cpp)
    target_include_directories(test-chunk-kv-recompute PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/tools/server)
    foreach(CKV_ARCH llama qwen3 qwen3vl qwen35)
        llama_test(
            test-chunk-kv-recompute
            NAME test-chunk-kv-recompute-${CKV_ARCH}
            LABEL main
            ARGS -m "${MODEL_DIR}/${CKV_ARCH}-dense.gguf" -ctk f32 -ctv f32
        )
        set_tests_properties(test-chunk-kv-recompute-${CKV_ARCH} PROPERTIES
            FIXTURES_REQUIRED generate-models
        )
    endforeach()

    # chunk-KV reuse (P1, KPF-62.6): G3 approximation-gate harness; the ctest runs only its built-in self-test
    llama_build(test-chunk-kv-g3.cpp)
    target_include_directories(test-chunk-kv-g3 PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/tools/server)
    llama_test(
        test-chunk-kv-g3
        NAME test-chunk-kv-g3-selftest
        LABEL main
        ARGS -m "${MODEL_DIR}/qwen3-dense.gguf" -ctk f32 -ctv f32 --g3-self-test
    )
    set_tests_properties(test-chunk-kv-g3-selftest PROPERTIES
        FIXTURES_REQUIRED generate-models
    )

    # [KPF-17] cross-slot prefix fork on a generated GDN hybrid (attention share + recurrent restore)
    llama_test(
        test-kv-seq-share
        NAME test-kv-seq-share-qwen35
        LABEL main
        ARGS -m "${MODEL_DIR}/qwen35-dense.gguf"
    )
    set_tests_properties(test-kv-seq-share-qwen35 PROPERTIES
        FIXTURES_REQUIRED generate-models
    )
endif()

llama_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp)
llama_build_and_test(test-jinja.cpp)
llama_test(test-jinja NAME test-jinja-py ARGS -py LABEL python)
llama_build_and_test(test-chat-auto-parser.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-chat-parse-truncation.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-chat-toolparse-strict.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-chat-template.cpp)
llama_build_and_test(test-log.cpp)
llama_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-json-serialization.cpp
    peg-parser/test-python-dict-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
)

if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "s390x")
    set(MODEL_NAME "tinyllamas/stories15M-q4_0.gguf")
    set(MODEL_HASH "SHA256=66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739")
else()
    set(MODEL_NAME "tinyllamas/stories15M-be.Q4_0.gguf")
    set(MODEL_HASH "SHA256=9aec857937849d976f30397e97eb1cabb53eb9dcb1ce4611ba8247fb5f44c65d")
endif()
set(MODEL_DEST "${CMAKE_BINARY_DIR}/${MODEL_NAME}")

add_test(NAME test-download-model COMMAND ${CMAKE_COMMAND}
    -DDEST=${MODEL_DEST}
    -DNAME=${MODEL_NAME}
    -DHASH=${MODEL_HASH}
    -P ${CMAKE_SOURCE_DIR}/cmake/download-models.cmake
)
set_tests_properties(test-download-model PROPERTIES FIXTURES_SETUP test-download-model)

llama_build_and_test(test-thread-safety.cpp ARGS -m "${MODEL_DEST}" -ngl 99 -p "The meaning of life is" -n 128 -c 256 -ub 32 -np 4 -t 2)
set_tests_properties(test-thread-safety PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-arg-parser.cpp)

# Hardware-free structural contract: llama-bench parse_cmd_params must not leave
# any scalar (notably autokernel_harden) indeterminate.  No build product needed.
find_package(Python3 COMPONENTS Interpreter QUIET)
if (Python3_Interpreter_FOUND)
    add_test(NAME test-llama-bench-params-init
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-llama-bench-params-init.py)
    set_tests_properties(test-llama-bench-params-init PROPERTIES LABELS "main;python")
endif()

if (NOT LLAMA_SANITIZE_ADDRESS AND NOT GGML_SCHED_NO_REALLOC)
  # TODO: repair known memory leaks
  llama_build_and_test(test-opt.cpp)
endif()
if (GGML_CPU)
    llama_build_and_test(test-shexp-sig-mul-add.cpp)
endif()
llama_build_and_test(test-moe-cache-swiglu-order.cpp)
target_include_directories(test-moe-cache-swiglu-order PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
llama_build_and_test(test-backend-ops.cpp)
if (GGML_HIP)
    llama_build_and_test(test-ssm-conv-fusion-hip.cpp)
    llama_build(test-topk-self-sample-hip.cpp)
    llama_test(test-topk-self-sample-hip LABEL gpu)
    llama_test(test-topk-self-sample-hip NAME test-topk-self-sample-unsorted LABEL gpu ARGS --unsorted)
    set_tests_properties(test-topk-self-sample-hip test-topk-self-sample-unsorted PROPERTIES SKIP_RETURN_CODE 77)
    llama_build_and_test(test-binbcast-size1-stride.cpp)
    add_executable(test-gv-swa-parity test-gv-swa-parity.cpp)
    target_link_libraries(test-gv-swa-parity PRIVATE ggml ggml-hip)
    add_executable(test-i8pc-f16-direct test-i8pc-f16-direct.cpp)
    target_link_libraries(test-i8pc-f16-direct PRIVATE ggml ggml-hip)
    llama_test_cmd(${CMAKE_COMMAND} NAME test-i8pc-f16-direct LABEL gpu ARGS
        -DTEST_EXECUTABLE=$<TARGET_FILE:test-i8pc-f16-direct>
        -DTEST_OUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/test-i8pc-f16-direct.cmake)
endif()
llama_build_and_test(test-fused-decode-prev-logits.cpp) # FUSED-DECODE-ZERO-ROW-LOGITS guard
llama_build(test-fused-decode-zero-row-logits.cpp)
target_include_directories(test-fused-decode-zero-row-logits PRIVATE ${PROJECT_SOURCE_DIR}/src)
llama_build(test-df2-snapshot-slot.cpp)
target_include_directories(test-df2-snapshot-slot PRIVATE ${PROJECT_SOURCE_DIR}/src)
llama_build_and_test(test-moe-fused-upgate.cpp) # CH-19 Q8_0 opt-in; external gate checks ACTIVE marker
llama_build_and_test(test-mm-sibling-fuse.cpp) # AK-Q38FN-CPU-GDNPROJ-FUSE: fused sibling MUL_MAT bit-exact vs stock
llama_build_and_test(test-mm-smalln.cpp) # GGML_Q0_RM4 (C20 default ON) bit-identical vs the two-row tails
if (GGML_HIP)
    llama_build(test-exl3-hip-parity.cpp)
    target_link_libraries(test-exl3-hip-parity PRIVATE ggml-hip)
endif()
llama_build_and_test(test-exl3.cpp)
target_include_directories(test-exl3 PRIVATE ${PROJECT_SOURCE_DIR}/src)
# [CH-LB1] CPU must refuse GATED_DELTA_NET with a BF16 recurrent state (supports_op contract)
llama_build_and_test(test-gdn-state-guard.cpp)
llama_build_and_test(test-gdn-replay-identity.cpp)
llama_build_and_test(test-gdn-replay-np48.cpp)
target_include_directories(test-gdn-replay-np48 PRIVATE ${PROJECT_SOURCE_DIR}/src)
set_tests_properties(test-gdn-replay-np48 PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=-1")
llama_build_and_test(test-conv-state-fwd.cpp) # AK-CPU-CONV-STATE-FWD: GGML_CONV_STATE_FWD=1 bit-identical vs =0
llama_build_and_test(test-moe-wsum-fold.cpp) # AK-CPU-MOE-WSUM-FOLD: GGML_MOE_WSUM_FOLD=1 bit-identical vs =0
llama_build_and_test(test-router-bf16.cpp) # AK-CPU-ROUTER-BF16: GGML_ROUTER_BF16=1 bit-identical vs =0
if (GGML_CPU)
    add_executable(test-moer-extract test-moer-extract.cpp ../src/llama-moer-extract.cpp)
    target_include_directories(test-moer-extract PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(test-moer-extract PRIVATE ggml)
    target_compile_features(test-moer-extract PRIVATE cxx_std_17)
    llama_test(test-moer-extract)
endif()
llama_build_and_test(test-cpu-hc-fuse.cpp) # C25-CPU-HC-FUSE: GGML_CPU_HC_FUSE=1 all 4 HC seam patterns vs stock
llama_build_and_test(test-hc-fuse-cpu.cpp) # qwen4exp old + merged down_inject/2D-gamma HC seam topologies
llama_build_and_test(test-hc-mixes-norm-pp.cpp) # GGML_CPU_HC_MIXES_NORM_PP: RMS_NORM -> hc_mixes MUL_MAT, 33+ tokens
llama_build_and_test(test-hc-mixes-q8-fused.cpp) # GGML_CPU_HC_MIXES_Q8_FUSED parity + microbench
llama_build_and_test(test-p2-sum-rows-mt.cpp) # CPU-SUMROWS-MT-AVX512-1: GGML_CPU_SUM_ROWS_MT=1 parity across short/med/large/non-contig shapes
llama_build_and_test(test-gdn-fused.cpp)
# [AKX-ALL-31.NATIVE] native producer of AK_NUMERICS_V1 receipts (run by the AKX row, not by ctest)
llama_build(test-akx-numerics.cpp)
# [AM-PORT-1] Attention Matching beta injection (default-off LLAMA_KV_AM_BETA), model-free vs numpy reference
llama_build_and_test(test-am-beta-injection.cpp)
# PHOTON/Lux KV pooling: plan, mean-pool/beta and C3 residual math vs the Python reference (model-free)
llama_build_and_test(test-photon-kv-compress.cpp)
llama_build_and_test(test-kv-compress-keeplist.cpp) # KVC-GDN-SCORER-REPLAY-1: keep-list/external-score planner + partial-rotary RoPE (CPU, no model)
llama_build_and_test(test-kv-compress-gatesight.cpp) # KVC-GATESIGHT-FUSED-EXTRACT-1: native GateSight scorer parity+speed (needs on-disk dumps; skips if absent)

if (UNIX AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    llama_test(test-backend-ops NAME test-backend-ops-iqk
        ARGS test -o MUL_MAT,MUL_MAT_ID -b CPU
             -p "type_a=(iq2_xxs|iq2_xs|iq2_s|iq3_xxs|iq3_s|iq4_xs)" -j 4)
    set_tests_properties(test-backend-ops-iqk PROPERTIES
        ENVIRONMENT "GGML_IQK=1"
        PASS_REGULAR_EXPRESSION "\\[iqk\\] ACTIVE:")

    # IQ3_XXS MMID is retained for single-token decode only.  Wider token axes
    # use the native kernel: n=15 crossed the independent NMSE boundary, and
    # n=16 was too close to claim a safe cutoff between them.
    foreach(n_tokens IN ITEMS 15 16)
        llama_test(test-backend-ops NAME test-backend-ops-iqk-iq3-xxs-mmid-fallback-n${n_tokens}
            ARGS test
                 -o "MUL_MAT_ID(type_a=iq3_xxs,type_b=f32,n_mats=4,n_used=2,b=0,m=512,n=${n_tokens},k=256)"
                 -b CPU --suite-seed 12980815022573307335 --autokernel-properties)
        set_tests_properties(test-backend-ops-iqk-iq3-xxs-mmid-fallback-n${n_tokens} PROPERTIES
            ENVIRONMENT "GGML_IQK=1"
            PASS_REGULAR_EXPRESSION "1/1 tests passed"
            FAIL_REGULAR_EXPRESSION "MoE mul_mat_id via ik kernels|0/1 tests passed|0/1 backends passed|FAIL")
    endforeach()
    llama_test(test-backend-ops NAME test-backend-ops-iqk-iq3-xxs-mmid-decode-n1
        ARGS test
             -o "MUL_MAT_ID(type_a=iq3_xxs,type_b=f32,n_mats=4,n_used=2,b=0,m=512,n=1,k=256)"
             -b CPU --suite-seed 12980815022573307335 --autokernel-properties)
    set_tests_properties(test-backend-ops-iqk-iq3-xxs-mmid-decode-n1 PROPERTIES
        ENVIRONMENT "GGML_IQK=1"
        PASS_REGULAR_EXPRESSION "MoE mul_mat_id via ik kernels"
        FAIL_REGULAR_EXPRESSION "0/1 tests passed|0/1 backends passed|FAIL")

    llama_build(test-iqk-ser.cpp)
    llama_test(test-iqk-ser NAME test-iqk-ser ARGS --invalid-iqk)
    set_tests_properties(test-iqk-ser PROPERTIES
        PASS_REGULAR_EXPRESSION "\\[iqk\\] ACTIVE: MoE mul_mat_id via ik kernels")
    llama_test(test-iqk-ser NAME test-iqk-numerical)
    set_tests_properties(test-iqk-numerical PROPERTIES
        PASS_REGULAR_EXPRESSION "\\[iqk\\] ACTIVE: MoE mul_mat_id via ik kernels")
    llama_test(test-iqk-ser NAME test-iqk-invalid-native ARGS --invalid-native)
    llama_test(test-iqk-ser NAME test-iqk-invalid-reference ARGS --invalid-reference)
endif()

llama_build_and_test(test-model-load-cancel.cpp LABEL "model")
llama_build_and_test(test-autorelease.cpp       LABEL "model")
llama_build_and_test(test-backend-sampler.cpp   LABEL "model")

if (UNIX)
    llama_build_and_test(test-state-seq-negative-paths.cpp)
endif()

# Test for state restore with fragmented KV cache
# Requires a model, uses same args pattern as test-thread-safety
llama_build_and_test(test-state-restore-fragmented.cpp LABEL "model" ARGS -m "${MODEL_DEST}")
set_tests_properties(test-state-restore-fragmented PROPERTIES FIXTURES_REQUIRED test-download-model)

# Test state save/load functionality
llama_build_and_test(test-save-load-state.cpp LABEL "model" ARGS -m "${MODEL_DEST}")
set_tests_properties(test-save-load-state PROPERTIES FIXTURES_REQUIRED test-download-model)

# [KPF-17] cross-slot prefix fork: shared attention cells (the generated hybrid case is registered below)
llama_build_and_test(test-kv-seq-share.cpp LABEL "model" ARGS -m "${MODEL_DEST}")
set_tests_properties(test-kv-seq-share PROPERTIES FIXTURES_REQUIRED test-download-model)

if (NOT GGML_BACKEND_DL)
    # these tests use the backends directly and cannot be built with dynamic loading
    llama_build_and_test(test-barrier.cpp)
    llama_build_and_test(test-cpy-balance.cpp)
    llama_build_and_test(test-quantize-fns.cpp)
    llama_build_and_test(test-quantize-perf.cpp)
    llama_build_and_test(test-q10-iqk-bench.cpp ARGS --quick) # AK-IQ1M-...-Q10-IQK-1: Q1_0 iqk ZMM parity + Zen 5 speedup
    llama_build_and_test(test-rope.cpp)
    # [ROPE-1M-PHASE-PRECISION-1] CPU GGML_CPU_ROPE_FP64=0/1 vs the shared FP64 oracle at 64K..2M
    set(LLAMA_ROPE_FP64_ORACLE_DIR "/mnt/raid0/llm/tmp/rope_fp64_oracle" CACHE PATH "dir holding rope_fp64_oracle.h")
    if (EXISTS "${LLAMA_ROPE_FP64_ORACLE_DIR}/rope_fp64_oracle.h")
        llama_build_and_test(test-rope-1m-precision-cpu.cpp)
        target_include_directories(test-rope-1m-precision-cpu PRIVATE ${LLAMA_ROPE_FP64_ORACLE_DIR})
    endif()
    llama_build_and_test(test-tq1-fwht-parity.cpp)
    llama_build_and_test(test-qkv-concat.cpp)    # AK-BW-27B-ATTN-KV-CONCAT arm (b): zero-copy Q|K|V alias == separate
    llama_build_and_test(test-col2im-1d.cpp)
    llama_build_and_test(test-gather-rows-e4m3-e8m0.cpp)
    # [AK-DTREE-2] tree-verification ops: chain-tree == chain and every tree path == chain, bitwise (CPU)
    llama_build_and_test(test-dtree-ops.cpp)
    llama_build_and_test(test-spec-tundra-pastree16-invariance.cpp)
    target_include_directories(test-spec-tundra-pastree16-invariance PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-spec-gguflash-tapefold.cpp)
    target_include_directories(test-spec-gguflash-tapefold PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cpu)
    # [Q38FN-GDN-SNAP] GDN snapshots written into the cache view == result + ggml_cpy (CPU, bitwise)
    llama_build_and_test(test-q38fn-gdn-snap.cpp)
    llama_build_and_test(test-gdn-deltalog-rollback.cpp) # [GDN-DELTALOG] factor-log rollback == in-place snapshots (CPU, bitwise)
    # [Q38FN-TOPK-SELECT] GGML_CPU_TOPK_SELECT top_k == the reference partial_sort (CPU; bytes, or the set under block ties)
    llama_build(test-q38fn-topk-select.cpp)
    llama_test(test-q38fn-topk-select NAME test-q38fn-topk-select-exact ARGS 1)

    # [AKX-ALL-LB4] CPU FLASH_ATTN_EXT N=1 vs N=5 row-exactness on the long-context CPU shape. A
    # measurement of the build under test (not every kernel path is row-exact), so it is built but
    # not registered with ctest; run it explicitly: test-fa-rowexact [n_kv ...]
    llama_build(test-fa-rowexact.cpp)

    # [AKX-ALL-LB4.6] the iqk FA work-buffer sizer vs the split-KV consumers it reserves for: pure
    # arithmetic over nth, n_kv and every -inf range trim, plus undersized-sizer mutants that must be
    # caught. It calls the real iqk_fa_work_buffer_size, which only the ON build's libggml-cpu exports.
    if (GGML_IQK_FLASH_ATTENTION AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        llama_build(test-iqk-fa-worksize.cpp)
        llama_test(test-iqk-fa-worksize)
    endif()

    # [IQK-FA-MULTI-STREAM] split-KV (mask->ne[3] == n_stream) and unified-KV (neq1 = n_parallel) decode:
    # GGML_IQK_FA_MULTI_STREAM=1 vs =0 parity (F16/Q8_0, GQA 32:4, 16:2, 8:8, softcap, nth 1/8/24) + speedup
    if (GGML_IQK_FLASH_ATTENTION AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        llama_build(test-iqk-fa-multistream.cpp)
        target_include_directories(test-iqk-fa-multistream PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cpu)
        llama_test(test-iqk-fa-multistream)
    endif()

    # parallel tensor repack: 1 vs N threads byte-identical for every parallelized repack
    llama_build_and_test(test-repack-parallel.cpp)
    target_include_directories(test-repack-parallel PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/src
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cpu)
    if (GGML_OPENMP)
        find_package(OpenMP)
        if (OpenMP_CXX_FOUND)
            target_link_libraries(test-repack-parallel PRIVATE OpenMP::OpenMP_CXX)
        endif()
    endif()
endif()

# libmtmd
set(LLAMA_TEST_NAME test-mtmd-c-api)
llama_build_and_test(test-mtmd-c-api.c)
target_link_libraries(${LLAMA_TEST_NAME} PRIVATE mtmd)
unset(LLAMA_TEST_NAME)

# GGUF model data fetcher library for tests that need real model metadata
# Only compile when cpp-httplib has SSL support (CPPHTTPLIB_OPENSSL_SUPPORT)
if (TARGET cpp-httplib)
    get_target_property(_cpp_httplib_defs cpp-httplib INTERFACE_COMPILE_DEFINITIONS)
    if (_cpp_httplib_defs MATCHES "CPPHTTPLIB_OPENSSL_SUPPORT")
        add_library(gguf-model-data STATIC gguf-model-data.cpp)
        target_link_libraries(gguf-model-data PRIVATE llama-common cpp-httplib)
        target_include_directories(gguf-model-data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

        add_executable(test-gguf-model-data test-gguf-model-data.cpp)
        target_link_libraries(test-gguf-model-data PRIVATE gguf-model-data llama-common)
        llama_test(test-gguf-model-data LABEL "model")

        # test-quant-type-selection requires gguf-model-data for remote model metadata
        llama_build_and_test(test-quant-type-selection.cpp LABEL "model")
        target_link_libraries(test-quant-type-selection PRIVATE gguf-model-data)
        target_compile_definitions(test-quant-type-selection PRIVATE
            SNAPSHOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/snapshots")
    endif()
endif()

# dummy executable - not installed
get_filename_component(TEST_TARGET test-c.c NAME_WE)
add_executable(${TEST_TARGET} test-c.c)
target_link_libraries(${TEST_TARGET} PRIVATE llama)

if (NOT LLAMA_USE_SYSTEM_GGML)
    # Needs non-public ggml-impl.h
    llama_build_and_test(test-gguf.cpp)

    # Needs non-public ggml{,-backend}-impl.h
    llama_build_and_test(test-alloc.cpp)

    # DF2-DRAFT-SHARED-COMPUTE-BUF-1 parent/child scheduler compute-buffer sharing (LLAMA_SHARE_COMPUTE_BUFFERS)
    llama_build_and_test(test-shared-compute-buf.cpp)

    # AK-ASM-H13b hc seam fusion planner (host-only header from ggml-cuda; runs on the CPU backend)
    llama_build_and_test(test-hc-fuse-plan.cpp)
    # C26-GDN-SUBLAYER planner + C7R buffer-lifetime guard (host-only header from ggml-cuda; runs on CPU)
    llama_build_and_test(test-gdn-sublayer-plan.cpp)
    # EVL-02 INK2-FUSE planner, C7R guard, scalar parity & 48-visit launch count audit (runs on CPU)
    llama_build_and_test(test-inkling2-fuse-plan.cpp)
    # Wave 40 Q4_K MoE kernels (GGML_HIP_Q4_MOE_W40): lane-accurate emulation vs dequantize_row_* (runs on CPU, needs _Float16)
    if (NOT MSVC)
        llama_build_and_test(test-moe-w40-cpu.cpp)
        target_include_directories(test-moe-w40-cpu PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    endif()
    # Q8-MULTICOL-GEMV-1 planner, stream-K partition & lane-accurate MFMA16 emulator (runs on CPU)
    llama_build_and_test(test-q8wv-multicol16.cpp)
    # INK2-V3 300+ tok/s travelling CPU unit tests (-Werror; runs 100% on CPU)
    llama_build_and_test(test-ink2-v3-300tps.cpp)
    target_include_directories(test-ink2-v3-300tps PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/common)
    target_compile_options(test-ink2-v3-300tps PRIVATE -Werror)
    # SHORTROW-HIP-WAVE64-1 (P3): short-row sum_rows/soft_max dispatch planner & fastdiv equivalence (runs on CPU)
    llama_build_and_test(test-p3-shortrow-plan.cpp)
    # FA-MMA-DEQ-D512-1 (P1): indexed kv_rows in vec FlashAttention dispatch & math equivalence (runs on CPU)
    llama_build_and_test(test-p1-fa-vec-kvrows-dispatch.cpp)
    # C26-GDN-SUBLAYER standalone parity + isolated op-latency test binary (run on GPU)
    llama_build(test_gdn_sublayer_parity.cpp)
    llama_build_and_test(test-tf3-norm-q8mf.cpp)
    # Q8-BW-ROOFLINE-M1-8: CPU-only planner, OOB, bit-exact determinism & accuracy suite (M=1 & M=2..8)
    llama_build_and_test(test-q8-bw-roofline-m1-8.cpp)
    # GV-MINMAX-PERSEQ-SPLIT: CPU-only per-sequence min-max KV split planner & online-softmax equivalence suite
    llama_build_and_test(test-gv-minmax-perseq-split.cpp)
    target_include_directories(test-gv-minmax-perseq-split PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
    # INK2-MMID-COMPACT-FUSION-1: CPU-only compact WPR fusion eligibility, env toggle & scalar parity suite
    llama_build_and_test(test-ink2-mmid-compact-fusion.cpp)
    target_include_directories(test-ink2-mmid-compact-fusion PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
    # CPU-35G-FUSED-UPGATE-SWIGLU-QUANTS: Zen 5 #35g fused up+gate+SwiGLU parity & 8T microbench (IQ4_XS/Q4_K/Q8_0)
    llama_build_and_test(test-cpu-35g-fused-quants.cpp)
    # KVQ-KMEAN-DUMP-HOOK-1: Opt-in zero-overhead post-RoPE K/Q full-attention .npy dump hook
    llama_build_and_test(test-kvq-kmean-dump-hook.cpp)
    target_include_directories(test-kvq-kmean-dump-hook PRIVATE ${PROJECT_SOURCE_DIR}/src)
    add_executable(test-cpu-mmid-compact-worksteal-vnni4 test-cpu-mmid-compact-worksteal-vnni4.cpp)
    target_link_libraries(test-cpu-mmid-compact-worksteal-vnni4 PRIVATE ggml ggml-cpu)
    target_include_directories(test-cpu-mmid-compact-worksteal-vnni4 PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    llama_test(test-cpu-mmid-compact-worksteal-vnni4)

    add_executable(test-mmid-inactive-skip test-mmid-inactive-skip.cpp)
    target_link_libraries(test-mmid-inactive-skip PRIVATE ggml ggml-cpu)
    foreach(iqk IN ITEMS 0 1)
        set(test_name test-mmid-inactive-skip-iqk-${iqk})
        llama_test(test-mmid-inactive-skip NAME ${test_name})
        set_tests_properties(${test_name} PROPERTIES ENVIRONMENT "GGML_IQK=${iqk}")
    endforeach()
    # MMID-UB-CEIL-2-FIX: CDNA2 MUL_MAT_ID expert MMQ + tiled-Stream-K dispatch & fast-skip planner suite
    llama_build_and_test(test-mmid-tile-dispatch.cpp)
    target_include_directories(test-mmid-tile-dispatch PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
    # Q8-SERVED-IDLE-1-Q4K-GET-ROWS: exact Q4_K/Q5_K/Q6_K GET_ROWS dequantize parity & env toggle suite
    llama_build_and_test(test-q4k-get-rows-parity.cpp)
    target_include_directories(test-q4k-get-rows-parity PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
    # Q8-SERVED-IDLE-1-DFLASH-DEV-SELECT-AND-INJECT: DFlash2 dev_select/dev_inject env-default, multi-slot bounds & parity suite
    llama_build_and_test(test-dflash-dev-select-inject.cpp)
    target_include_directories(test-dflash-dev-select-inject PRIVATE ${PROJECT_SOURCE_DIR}/src)
    # C27R6-CHAMPION-DEFAULTS-ON: verify all promoted MI210/E22 default-ON knobs, =0 kill-switches & default-OFF guards
    llama_build_and_test(test-c27r6-champion-defaults.cpp)
    target_include_directories(test-c27r6-champion-defaults PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
    # KVQ-KMEAN-STATIC-SUB-1: static post-RoPE K-mean centering shift-invariance, Q4_0 KL proof, live CPU graph & fail-closed guards
    llama_build_and_test(test-kvq-kmean-static-sub.cpp)
    target_include_directories(test-kvq-kmean-static-sub PRIVATE ${PROJECT_SOURCE_DIR}/src)
    # INK2-REL-BIAS-FA-MASK-V2-CHUNKED-FUSE: chunked SET_ROWS rel-bias planner + head-shared vectorized v2 parity
    llama_build_and_test(test-ink2-rel-bias-v2.cpp)
    target_include_directories(test-ink2-rel-bias-v2 PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
    # CUDA-CPY-STRIDED-TRANSPOSE-AND-GETROWS-SMALLROW: strided transpose + small-row get_rows packing planner & parity
    llama_build_and_test(test-wave9-cpy-getrows-plan.cpp)
    target_include_directories(test-wave9-cpy-getrows-plan PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
    # INF50-SPEC-REPLAY-LIVELOCK-AUDIT-1: temp-0 checkpoint replay re-accept & observe-only rollback-streak watchdog
    llama_build_and_test(test-spec-replay-livelock.cpp)
    target_include_directories(test-spec-replay-livelock PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    # CPU-KV-WRR-NPS4-AB-1: default-off MAP_NORESERVE lazy CPU KV commit, MADV_DONTNEED page release & NPS4 locality
    llama_build_and_test(test-cpu-kv-wrr.cpp)
    # CAFE-5: opt-in CPU GDN raw-gates fusion P1 unit equivalence (one_chunk + rowtile_avx512)
    llama_build_and_test(test-cafe5-gdn-rows.cpp)
    # RT-10: DS41 hash-layer I32 ffn_moe_topk & trunk-layer MTP filter tap test
    llama_build_and_test(test-rt10-ds41-tap.cpp)
    # DS41-INDEXER-MASK-MEM-1: PR #33495 indexer candidate mask memory reduction & bit-exact parity
    llama_build_and_test(test-ds41-indexer-mask-mem.cpp)
    # KPF-DASC-INT8-CKPT-SMOKE: opt-in BF16/INT8 + DASC sparse GDN recurrent checkpoint compression
    llama_build_and_test(test-kpf-dasc-int8-ckpt.cpp)
    target_include_directories(test-kpf-dasc-int8-ckpt PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-gdn-k5-rollback-guard.cpp) # K5: rollback slots are never quantized by LLAMA_RS_CKPT_COMP
    # K27: x86 AVX-512 VNNI Q8_0_4x8 repack GEMV/GEMM correctness & microbench
    llama_build_and_test(test-k27-x86-q8-repack.cpp)
    target_include_directories(test-k27-x86-q8-repack PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cpu)
    # K27 Part 2 + DS41-W-25: x86 AVX-512 VNNI Q5_0_4x8 repack GEMV/GEMM + CPU_REPACK mbind interleave
    llama_build_and_test(test-k27-q5-0-repack.cpp)
    target_include_directories(test-k27-q5-0-repack PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cpu)
    # NEW-6(a)+(b): iqk 16-wide IQ4_XS/IQ3_S func16 prefill + IQ2/IQ3 Q8_K_R16 opt-in repack verification
    llama_build_and_test(test-new6-iqk-prefill.cpp)
    target_include_directories(test-new6-iqk-prefill PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cpu ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cpu/iqk)
    # NEW-6(e): IQ3_XXS n_rows>=32 NMSE gate verification (direct, IQ23_REPACK, VBMI_IQ23)
    llama_build_and_test(test-new6e-iq3xxs-nmse.cpp)
    target_include_directories(test-new6e-iq3xxs-nmse PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cpu ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cpu/iqk)
    # KPF-64-SNAPSLOT-COPY: opt-in LLAMA_SNAPSLOT_CKPT=1 n-4 rollback snapshot checkpoint copy
    llama_build_and_test(test-snapslot-ckpt.cpp)
    # SPEC-PIT.1: opt-in LLAMA_SPEC_PIT_DIAG=1 sum_smaller_probs PIT/KS distribution gate
    llama_build_and_test(test-spec-pit-diag.cpp)
    llama_build_and_test(test-qwen4-ctrl-q8-floor.cpp)
    llama_build_and_test(test-kv-block-observer.cpp)
    # KPF-32: opt-in --kv-affine-chunk N per-sequence affine KV chunk allocator
    llama_build_and_test(test-kpf32-affine-chunk.cpp)
    target_include_directories(test-kpf32-affine-chunk PRIVATE ${PROJECT_SOURCE_DIR}/src)
endif()

llama_build(test-export-graph-ops.cpp)
if (TARGET gguf-model-data)
    target_link_libraries(test-export-graph-ops PRIVATE gguf-model-data)
    target_compile_definitions(test-export-graph-ops PRIVATE LLAMA_HF_FETCH)
endif()

llama_build_and_test(test-chunk-kv-selector.cpp)
llama_build_and_test(test-chunk-kv-kdev-contract.cpp)
target_include_directories(test-chunk-kv-kdev-contract PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/tools/server)

# Standalone registry contract: no backend or model dependency.
find_package(Threads REQUIRED)
add_executable(test-lever-registry test-lever-registry.cpp ../ggml/src/ggml-lever-registry.cpp)
target_include_directories(test-lever-registry PRIVATE ../ggml/include ../ggml/src)
target_compile_features(test-lever-registry PRIVATE cxx_std_17)
target_link_libraries(test-lever-registry PRIVATE Threads::Threads)
llama_test(test-lever-registry)
add_executable(test-flashhead-gather test-flashhead-gather.cpp)
target_include_directories(test-flashhead-gather PRIVATE ../ggml/src/ggml-cpu)
target_compile_features(test-flashhead-gather PRIVATE cxx_std_17)
llama_test(test-flashhead-gather)

if (GGML_CPU AND GGML_OPENMP)
    find_package(OpenMP)
    if (OpenMP_CXX_FOUND)
        add_executable(test-cpu-nps4-fused-reduce-tundra-lane test-cpu-nps4-fused-reduce-tundra-lane.cpp)
        target_include_directories(test-cpu-nps4-fused-reduce-tundra-lane PRIVATE ../ggml/src)
        target_compile_features(test-cpu-nps4-fused-reduce-tundra-lane PRIVATE cxx_std_17)
        target_link_libraries(test-cpu-nps4-fused-reduce-tundra-lane PRIVATE ggml-base OpenMP::OpenMP_CXX)
        llama_test(test-cpu-nps4-fused-reduce-tundra-lane)
    endif()
endif()

add_executable(test-kv-semantic-int4-pagemean test-kv-semantic-int4-pagemean.cpp)
target_include_directories(test-kv-semantic-int4-pagemean PRIVATE ../ggml/src)
target_compile_features(test-kv-semantic-int4-pagemean PRIVATE cxx_std_17)
target_link_libraries(test-kv-semantic-int4-pagemean PRIVATE ggml-base)
llama_test(test-kv-semantic-int4-pagemean)

# ASTRA-AUDIT-1-2-FITQ2: Zen 5 FITQ 2.0 NB=2 kernel library (x86_64 only; AVX-512 paths are #if-guarded inside).
# Not linked into ggml-cpu; only the parity test consumes it.
if (CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND NOT MSVC)
    add_library(fitq2-zen5 STATIC ../ggml/src/ggml-cpu/fitq2/fitq2_zen5_nb2.c)  # TU includes fitq2_zen5.c
    target_include_directories(fitq2-zen5 PUBLIC ../ggml/src/ggml-cpu/fitq2)
    target_compile_options(fitq2-zen5 PRIVATE -O3 -ffp-contract=off -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni -mavx512vbmi)
    set_target_properties(fitq2-zen5 PROPERTIES C_STANDARD 11 POSITION_INDEPENDENT_CODE ON)
    llama_build_and_test(test-astra-audit-1-2-fitq2.cpp)
    target_include_directories(test-astra-audit-1-2-fitq2 PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cpu ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cpu/iqk)
    target_link_libraries(test-astra-audit-1-2-fitq2 PRIVATE fitq2-zen5)
endif()

add_executable(test-q4k-hessian-scale-refit test-q4k-hessian-scale-refit.cpp)
target_include_directories(test-q4k-hessian-scale-refit PRIVATE ../src ../ggml/src)
target_compile_features(test-q4k-hessian-scale-refit PRIVATE cxx_std_17)
target_link_libraries(test-q4k-hessian-scale-refit PRIVATE ggml-base)
llama_test(test-q4k-hessian-scale-refit)

add_executable(test-kvq-sealkv test-kvq-sealkv.cpp)
target_include_directories(test-kvq-sealkv PRIVATE ../src ../ggml/src)
target_compile_features(test-kvq-sealkv PRIVATE cxx_std_17)
target_link_libraries(test-kvq-sealkv PRIVATE ggml-base)
llama_test(test-kvq-sealkv)

add_executable(test-canonical-matcher test-canonical-matcher.cpp)
target_compile_features(test-canonical-matcher PRIVATE cxx_std_17)
target_link_libraries(test-canonical-matcher PRIVATE ggml-base)
llama_test(test-canonical-matcher)

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    llama_build_and_test(test-unicode.cpp)
endif()

add_executable(test-df2-compact-vocab test-df2-compact-vocab.cpp)
target_compile_features(test-df2-compact-vocab PRIVATE cxx_std_17)
target_link_libraries(test-df2-compact-vocab PRIVATE ggml)
llama_test(test-df2-compact-vocab)

llama_build_and_test(test-muse-glimmer-phasea.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
target_link_libraries(test-muse-glimmer-phasea PRIVATE mtmd)
target_include_directories(test-muse-glimmer-phasea PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_sources(test-muse-glimmer-phasea PRIVATE test-muse-glimmer-phasea-vision.cpp)

# V141 clean-room E4M3FN bitwise codec (pure CPU, header-only; no HIP needed)
llama_build_and_test(test-e4m3fn-bitwise.cpp)
add_executable(test-hidraft test-hidraft.cpp)
target_include_directories(test-hidraft PRIVATE ../src)
target_compile_features(test-hidraft PRIVATE cxx_std_17)
llama_test(test-hidraft)
add_executable(test-moe-topr test-moe-topr.cpp)
target_include_directories(test-moe-topr PRIVATE ../src)
target_link_libraries(test-moe-topr PRIVATE ggml Threads::Threads)
llama_build_and_test(test-kv-host-layermajor-coalesce.cpp)
llama_test(test-moe-topr)
llama_test(test-moe-topr NAME test-moe-topr-rank ARGS rank)
llama_test(test-moe-topr NAME test-moe-topr-threshold ARGS threshold)

add_executable(test-krn-hip-int64-oob-fa-f16-safety test-krn-hip-int64-oob-fa-f16-safety.cpp)
target_compile_features(test-krn-hip-int64-oob-fa-f16-safety PRIVATE cxx_std_17)
llama_test(test-krn-hip-int64-oob-fa-f16-safety)
add_executable(test-kv-lofar-rope-hip test-kv-lofar-rope-hip.cpp)
target_include_directories(test-kv-lofar-rope-hip PRIVATE ../ggml/src/ggml-cuda)
target_compile_features(test-kv-lofar-rope-hip PRIVATE cxx_std_17)
llama_test(test-kv-lofar-rope-hip)
if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(test-krn-amd-fp16-clamp-gpu test-krn-amd-fp16-clamp-gpu.cpp)
    target_compile_features(test-krn-amd-fp16-clamp-gpu PRIVATE cxx_std_17)
    llama_test(test-krn-amd-fp16-clamp-gpu)
endif()
add_executable(test-krn-frost-gfx90a-overflow test-krn-frost-gfx90a-overflow.cpp)
target_compile_features(test-krn-frost-gfx90a-overflow PRIVATE cxx_std_17)
llama_test(test-krn-frost-gfx90a-overflow)

if (LLAMA_BUILD_TOOLS AND LLAMA_BUILD_SERVER AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    llama_build(test-v15-stopharm-probe-hook.cpp)
    target_link_libraries(test-v15-stopharm-probe-hook PRIVATE server-context)
    target_include_directories(test-v15-stopharm-probe-hook PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_compile_definitions(test-v15-stopharm-probe-hook PRIVATE STOPHARM_REFERENCE="${CMAKE_CURRENT_SOURCE_DIR}/stopharm-reference.py")
    llama_test(test-v15-stopharm-probe-hook)
endif()
