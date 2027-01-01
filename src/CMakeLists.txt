llama_add_compile_flags()

#
# libraries
#

# llama

file(GLOB LLAMA_MODELS_SOURCES "models/*.cpp")

add_library(llama
            ../include/llama.h
            llama.cpp
            llama-adapter.cpp
            llama-arch.cpp
            llama-batch.cpp
            llama-chat.cpp
            llama-context.cpp
            llama-cparams.cpp
            llama-dsv41-engram.cpp
            llama-grammar.cpp
            llama-graph.cpp
            llama-hparams.cpp
            llama-impl.cpp
            llama-io.cpp
            llama-kv-cache.cpp
            llama-kv-oarskv.cpp
            llama-lsa-cpu.cpp
            llama-kv-cache-iswa.cpp
            llama-kv-cache-dsa.cpp
            llama-kv-compress.cpp
            llama-kv-compress-gatesight.cpp
            llama-kv-cache-dsv4.cpp
            llama-kv-host-mirror.cpp
            llama-kv-host-mirror-bind.cpp
            llama-kvq-dump.cpp
            llama-moer-extract.cpp
            llama-kvq-kmean.cpp
            llama-memory.cpp
            llama-moe-cache.cpp
            llama-memory-hybrid.cpp
            llama-memory-hybrid-iswa.cpp
            llama-memory-hybrid-idx.cpp
            llama-memory-recurrent.cpp
            llama-gdn-kvbuffer.cpp
            llama-mmap.cpp
            llama-mmap-evict.cpp
            llama-mtp-svd.cpp
            llama-mtp-vocab.cpp
            llama-model-loader.cpp
            llama-model-saver.cpp
            llama-model.cpp
            llama-quant.cpp
            llama-sampler.cpp
            llama-vocab.cpp
            llama-vocab-regex.cpp
            unicode-data.cpp
            unicode.cpp
            unicode.h
            ${LLAMA_MODELS_SOURCES})
set_target_properties(llama PROPERTIES
    VERSION ${LLAMA_INSTALL_VERSION}
    SOVERSION 0
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
)

target_include_directories(llama PRIVATE .)
target_include_directories(llama PRIVATE ../ggml/src)
target_include_directories(llama PUBLIC ../include)
# KVC-GATESIGHT: AVX-512 scorer TU only (runs only when LLAMA_GATESIGHT_MODEL / selector=gatesight is used)
if (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_source_files_properties(llama-kv-compress-gatesight.cpp PROPERTIES COMPILE_OPTIONS "-O3;-mavx512f;-mfma;-ffast-math;-fopenmp-simd")
endif()

target_compile_features   (llama PRIVATE cxx_std_17) # don't bump

target_link_libraries(llama PUBLIC ggml)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_BUILD)

# INF-77 DS41-C4: llama-context.cpp and llama-graph.cpp carry host-side phase timers guarded by
# GGML_CPU_PROF.  That define is PRIVATE to the ggml-cpu target, so until now it could never
# reach libllama and the host-side half of the profile did not exist in any binary.
if (GGML_CPU_PROF)
    target_compile_definitions(llama PRIVATE GGML_CPU_PROF)
endif()
    target_compile_definitions(llama PUBLIC  LLAMA_SHARED)
endif()

# UFH14-LB7.1: state I/O + KV path probes (llama-context.cpp, llama-kv-cache.cpp), PRIVATE to libllama.
if (LLAMA_LB7_PROBES)
    target_compile_definitions(llama PRIVATE LLAMA_LB7_PROBES)
endif()
