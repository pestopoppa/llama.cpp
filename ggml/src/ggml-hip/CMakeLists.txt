if (NOT EXISTS $ENV{ROCM_PATH})
    if (NOT EXISTS /opt/rocm)
        set(ROCM_PATH /usr)
    else()
        set(ROCM_PATH /opt/rocm)
    endif()
else()
    set(ROCM_PATH $ENV{ROCM_PATH})
endif()

list(APPEND CMAKE_PREFIX_PATH  ${ROCM_PATH})
list(APPEND CMAKE_PREFIX_PATH "${ROCM_PATH}/lib64/cmake")

if (NOT DEFINED CMAKE_HIP_FLAGS_DEBUG)
    set(CMAKE_HIP_FLAGS_DEBUG "-g -O2")
endif()

# CMake on Windows doesn't support the HIP language yet
if (WIN32)
    set(CXX_IS_HIPCC TRUE)
else()
    string(REGEX MATCH "hipcc(\.bat)?$" CXX_IS_HIPCC "${CMAKE_CXX_COMPILER}")
endif()

if (CXX_IS_HIPCC)
    if (LINUX)
        if (NOT ${CMAKE_CXX_COMPILER_ID} MATCHES "Clang")
            message(WARNING "Only LLVM is supported for HIP, hint: CXX=/opt/rocm/llvm/bin/clang++")
        endif()

        message(WARNING "Setting hipcc as the C++ compiler is legacy behavior."
                " Prefer setting the HIP compiler directly. See README for details.")
    endif()
else()
    # Forward (AMD)GPU_TARGETS to CMAKE_HIP_ARCHITECTURES.
    if(AMDGPU_TARGETS AND NOT GPU_TARGETS)
        set(GPU_TARGETS ${AMDGPU_TARGETS})
    endif()
    if(GPU_TARGETS AND NOT CMAKE_HIP_ARCHITECTURES)
        set(CMAKE_HIP_ARCHITECTURES ${GPU_TARGETS})
    endif()
    cmake_minimum_required(VERSION 3.21)
    enable_language(HIP)
endif()

# AK-ASM-H5: FLASH_ATTN_EXT fast path on gfx90a (MI210) through the retargeted AITER FA-v3 fwd hd128 bf16 asm
# kernels (fa-asm-gfx90a/README.md). Default ON only when gfx90a is among the HIP targets; the runtime check
# (device cc == CDNA2) still gates every launch, so a multi-arch build is safe either way.
set(GGML_HIP_FA_ASM_GFX90A_DEFAULT OFF)
if ("${CMAKE_HIP_ARCHITECTURES};${GPU_TARGETS};${AMDGPU_TARGETS}" MATCHES "gfx90a")
    set(GGML_HIP_FA_ASM_GFX90A_DEFAULT ON)
endif()
option(GGML_HIP_FA_ASM_GFX90A "ggml: gfx90a AITER FA-v3 hd128 bf16 asm fast path for FLASH_ATTN_EXT" ${GGML_HIP_FA_ASM_GFX90A_DEFAULT})

# AK-CK-HD256: head_dim 256 FLASH_ATTN_EXT on gfx90a through CK-tile fmha forward instances (ck-fmha-gfx90a/), compiled
# from the composable_kernel headers in GGML_HIP_CK_FMHA_DIR (a checkout of tag rocm-6.2.4, commit pinned below: the
# CK trunk needs gfx950 builtins ROCm 6.2's clang does not have). Rides on GGML_HIP_FA_ASM_GFX90A (same dispatcher).
option(GGML_HIP_CK_FMHA_HD256 "ggml: gfx90a CK-tile fmha fwd hd256 fp16 path for FLASH_ATTN_EXT (needs GGML_HIP_CK_FMHA_DIR)" OFF)
set(GGML_HIP_CK_FMHA_DIR "" CACHE PATH "ggml: composable_kernel source checkout (tag rocm-6.2.4) for GGML_HIP_CK_FMHA_HD256")
set(GGML_HIP_CK_FMHA_COMMIT "6d90a7cf2eb64f6c956460ea94341e32ab4de7a5" CACHE STRING "ggml: required git HEAD of GGML_HIP_CK_FMHA_DIR (empty = do not check)")

# AK-ASM-H11: MoE router softmax+top-k (topk-moe fusion) on gfx90a (MI210) through the retargeted AITER
# topksoftmax asm kernels (topk-asm-gfx90a/README.md). Default ON only when gfx90a is among the HIP targets; the
# runtime check (device cc == CDNA2) still gates every launch.
set(GGML_HIP_TOPK_ASM_GFX90A_DEFAULT OFF)
if ("${CMAKE_HIP_ARCHITECTURES};${GPU_TARGETS};${AMDGPU_TARGETS}" MATCHES "gfx90a")
    set(GGML_HIP_TOPK_ASM_GFX90A_DEFAULT ON)
endif()
option(GGML_HIP_TOPK_ASM_GFX90A "ggml: gfx90a AITER topksoftmax asm fast path for the topk-moe fusion" ${GGML_HIP_TOPK_ASM_GFX90A_DEFAULT})

# Wave 32A (AITER rank 3b): retargeted AITER I8gemm_bf16_perTokenI8_BpreShuffle_* asm GEMMs (i8gemm-asm-gfx90a/) for
# I8PC-registered Q8_0 MUL_MAT. Embedded by default on gfx90a; launches stay opt-in at run time (GGML_HIP_I8GEMM_ASM=1).
option(GGML_HIP_I8GEMM_ASM_GFX90A "ggml: gfx90a AITER i8gemm bf16 perTokenI8 BpreShuffle asm path for I8PC MUL_MAT" ${GGML_HIP_TOPK_ASM_GFX90A_DEFAULT})

find_package(hip     REQUIRED)
find_package(hipblas REQUIRED)
find_package(rocblas REQUIRED)

if (GGML_HIP_RCCL)
    find_package(rccl REQUIRED)
endif()

if (${hip_VERSION} VERSION_LESS 6.1)
    message(FATAL_ERROR "At least ROCM/HIP V6.1 is required")
endif()

message(STATUS "HIP and hipBLAS found")

file(GLOB   GGML_HEADERS_ROCM "../ggml-cuda/*.cuh")
list(APPEND GGML_HEADERS_ROCM "../../include/ggml-cuda.h")

file(GLOB   GGML_SOURCES_ROCM "../ggml-cuda/*.cu")
file(GLOB   SRCS "../ggml-cuda/template-instances/fattn-tile*.cu")
list(APPEND GGML_SOURCES_ROCM ${SRCS})
file(GLOB   SRCS "../ggml-cuda/template-instances/fattn-mma*.cu")
list(APPEND GGML_SOURCES_ROCM ${SRCS})
file(GLOB   SRCS "../ggml-cuda/template-instances/mmq*.cu")
list(APPEND GGML_SOURCES_ROCM ${SRCS})
file(GLOB   SRCS "../ggml-cuda/template-instances/mmf*.cu")
list(APPEND GGML_SOURCES_ROCM ${SRCS})

if (GGML_CUDA_FA_ALL_QUANTS)
    file(GLOB   SRCS "../ggml-cuda/template-instances/fattn-vec*.cu")
    list(APPEND GGML_SOURCES_ROCM ${SRCS})
    add_compile_definitions(GGML_CUDA_FA_ALL_QUANTS)
else()
    list(APPEND GGML_SOURCES_ROCM
        ../ggml-cuda/template-instances/fattn-vec-instance-f16-f16.cu
        ../ggml-cuda/template-instances/fattn-vec-instance-q4_0-q4_0.cu
        ../ggml-cuda/template-instances/fattn-vec-instance-q8_0-q8_0.cu
        ../ggml-cuda/template-instances/fattn-vec-instance-q8_0-q4_0.cu
        ../ggml-cuda/template-instances/fattn-vec-instance-bf16-bf16.cu)
endif()

# Share the wave64 kernels with the standalone verification binary.
set(GDN_KVBUFFER_SRC ../ggml-cuda/gdn-kvbuffer.cu)
list(FILTER GGML_SOURCES_ROCM EXCLUDE REGEX "/gdn-kvbuffer[.]cu$")
if (CXX_IS_HIPCC)
    set_source_files_properties(${GDN_KVBUFFER_SRC} PROPERTIES LANGUAGE CXX)
else()
    set_source_files_properties(${GDN_KVBUFFER_SRC} PROPERTIES LANGUAGE HIP)
endif()
add_library(ggml-hip-gdn-kvbuffer OBJECT ${GDN_KVBUFFER_SRC})
set_target_properties(ggml-hip-gdn-kvbuffer PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(ggml-hip-gdn-kvbuffer PUBLIC hip::host)

ggml_add_backend_library(ggml-hip
                         $<TARGET_OBJECTS:ggml-hip-gdn-kvbuffer>
                         ${GGML_HEADERS_ROCM}
                         ${GGML_SOURCES_ROCM}
                        )

target_compile_options(ggml-hip PRIVATE -fsigned-char)

# TODO: do not use CUDA definitions for HIP
if (NOT GGML_BACKEND_DL)
    target_compile_definitions(ggml PUBLIC GGML_USE_CUDA)
endif()

add_compile_definitions(GGML_USE_HIP)

if (GGML_CUDA_FORCE_MMQ)
    add_compile_definitions(GGML_CUDA_FORCE_MMQ)
endif()

if (GGML_CUDA_FORCE_CUBLAS)
    add_compile_definitions(GGML_CUDA_FORCE_CUBLAS)
endif()

if (GGML_CUDA_NO_PEER_COPY)
    add_compile_definitions(GGML_CUDA_NO_PEER_COPY)
endif()

if (GGML_HIP_GRAPHS)
    add_compile_definitions(GGML_HIP_GRAPHS)
endif()

if (GGML_HIP_NO_VMM)
    add_compile_definitions(GGML_HIP_NO_VMM)
endif()

if (GGML_HIP_ROCWMMA_FATTN)
    add_compile_definitions(GGML_HIP_ROCWMMA_FATTN)
endif()

if (GGML_HIP_FA_ASM_GFX90A)
    # Embed the two code objects as byte arrays (relocatable store: nothing is read from disk at run time).
    # The digests bind the bytes to the AK-ASM-H5 packet's IDENTITY.json; a mismatch is a configure error.
    set(GGML_HIP_FA_ASM_DIR ${CMAKE_CURRENT_SOURCE_DIR}/fa-asm-gfx90a)
    set(GGML_HIP_FA_ASM_GEN ${CMAKE_CURRENT_BINARY_DIR}/fa-asm-gfx90a-blobs.cpp)
    set(GGML_HIP_FA_ASM_SRC
        "// generated by ggml/src/ggml-hip/CMakeLists.txt (GGML_HIP_FA_ASM_GFX90A); do not edit\n#include <stddef.h>\n\n")
    foreach(GGML_HIP_FA_ASM_ENTRY
            "fwd_hd128_bf16_rtne|404c2bf2bc814f068f6604c48416e27819061f7e49ac796dae7fb820c22661b3"
            "fwd_hd128_bf16_causal_rtne|f4cc9fce6c6cbc4cad4a5fd355f5b641dfde02c2ba99c383e8f9e4708d42725c")
        string(REPLACE "|" ";" GGML_HIP_FA_ASM_PAIR "${GGML_HIP_FA_ASM_ENTRY}")
        list(GET GGML_HIP_FA_ASM_PAIR 0 GGML_HIP_FA_ASM_NAME)
        list(GET GGML_HIP_FA_ASM_PAIR 1 GGML_HIP_FA_ASM_SHA_WANT)
        set(GGML_HIP_FA_ASM_CO ${GGML_HIP_FA_ASM_DIR}/${GGML_HIP_FA_ASM_NAME}.gfx90a.co)
        file(SHA256 ${GGML_HIP_FA_ASM_CO} GGML_HIP_FA_ASM_SHA)
        if (NOT GGML_HIP_FA_ASM_SHA STREQUAL GGML_HIP_FA_ASM_SHA_WANT)
            message(FATAL_ERROR "GGML_HIP_FA_ASM_GFX90A: ${GGML_HIP_FA_ASM_CO} sha256 ${GGML_HIP_FA_ASM_SHA} != ${GGML_HIP_FA_ASM_SHA_WANT}")
        endif()
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${GGML_HIP_FA_ASM_CO})
        file(READ ${GGML_HIP_FA_ASM_CO} GGML_HIP_FA_ASM_HEX HEX)
        string(LENGTH "${GGML_HIP_FA_ASM_HEX}" GGML_HIP_FA_ASM_HEX_LEN)
        math(EXPR GGML_HIP_FA_ASM_NBYTES "${GGML_HIP_FA_ASM_HEX_LEN} / 2")
        string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," GGML_HIP_FA_ASM_BYTES "${GGML_HIP_FA_ASM_HEX}")
        string(APPEND GGML_HIP_FA_ASM_SRC
            "// ${GGML_HIP_FA_ASM_NAME}.gfx90a.co sha256 ${GGML_HIP_FA_ASM_SHA}\n"
            "extern \"C\" alignas(256) const unsigned char ggml_hip_fa_asm_${GGML_HIP_FA_ASM_NAME}[${GGML_HIP_FA_ASM_NBYTES}] = {${GGML_HIP_FA_ASM_BYTES}};\n"
            "extern \"C\" const size_t ggml_hip_fa_asm_${GGML_HIP_FA_ASM_NAME}_size = ${GGML_HIP_FA_ASM_NBYTES};\n"
            "extern \"C\" const char ggml_hip_fa_asm_${GGML_HIP_FA_ASM_NAME}_sha256[] = \"${GGML_HIP_FA_ASM_SHA}\";\n\n")
    endforeach()
    # write through a temp file so an unchanged blob does not retrigger the compile
    file(WRITE ${GGML_HIP_FA_ASM_GEN}.tmp "${GGML_HIP_FA_ASM_SRC}")
    configure_file(${GGML_HIP_FA_ASM_GEN}.tmp ${GGML_HIP_FA_ASM_GEN} COPYONLY)
    target_sources(ggml-hip PRIVATE ${GGML_HIP_FA_ASM_GEN})
    add_compile_definitions(GGML_HIP_FA_ASM_GFX90A)
    message(STATUS "GGML_HIP_FA_ASM_GFX90A: gfx90a FA-v3 hd128 bf16 asm fast path embedded")
endif()

if (GGML_HIP_CK_FMHA_HD256)
    if (NOT GGML_HIP_FA_ASM_GFX90A)
        message(FATAL_ERROR "GGML_HIP_CK_FMHA_HD256 requires GGML_HIP_FA_ASM_GFX90A (it shares its dispatcher)")
    endif()
    set(GGML_HIP_CK_FMHA_FWD_HPP ${GGML_HIP_CK_FMHA_DIR}/example/ck_tile/01_fmha/fmha_fwd.hpp)
    if (NOT EXISTS ${GGML_HIP_CK_FMHA_DIR}/include/ck_tile/ops/fmha.hpp OR NOT EXISTS ${GGML_HIP_CK_FMHA_FWD_HPP})
        message(FATAL_ERROR "GGML_HIP_CK_FMHA_HD256: GGML_HIP_CK_FMHA_DIR='${GGML_HIP_CK_FMHA_DIR}' is not a composable_kernel checkout")
    endif()
    if (GGML_HIP_CK_FMHA_COMMIT)
        find_package(Git REQUIRED)
        execute_process(COMMAND ${GIT_EXECUTABLE} -C ${GGML_HIP_CK_FMHA_DIR} rev-parse HEAD
                        OUTPUT_VARIABLE GGML_HIP_CK_FMHA_HEAD OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE GGML_HIP_CK_FMHA_RC)
        execute_process(COMMAND ${GIT_EXECUTABLE} -C ${GGML_HIP_CK_FMHA_DIR} status --porcelain --untracked-files=no
                        OUTPUT_VARIABLE GGML_HIP_CK_FMHA_DIRTY OUTPUT_STRIP_TRAILING_WHITESPACE)
        if (NOT GGML_HIP_CK_FMHA_RC EQUAL 0 OR NOT GGML_HIP_CK_FMHA_HEAD STREQUAL GGML_HIP_CK_FMHA_COMMIT OR GGML_HIP_CK_FMHA_DIRTY)
            message(FATAL_ERROR "GGML_HIP_CK_FMHA_HD256: ${GGML_HIP_CK_FMHA_DIR} HEAD '${GGML_HIP_CK_FMHA_HEAD}' (dirty: '${GGML_HIP_CK_FMHA_DIRTY}') != clean ${GGML_HIP_CK_FMHA_COMMIT}")
        endif()
    endif()
    set(GGML_HIP_CK_FMHA_SRC ${CMAKE_CURRENT_SOURCE_DIR}/ck-fmha-gfx90a/ck_fmha_fwd_hd256_f16.cpp)
    target_sources(ggml-hip PRIVATE ${GGML_HIP_CK_FMHA_SRC})
    if (CXX_IS_HIPCC)
        set_source_files_properties(${GGML_HIP_CK_FMHA_SRC} PROPERTIES LANGUAGE CXX)
    else()
        set_source_files_properties(${GGML_HIP_CK_FMHA_SRC} PROPERTIES LANGUAGE HIP)
    endif()
    # CK headers only for this TU (they clash with ggml's half/bf16 helpers); flags as CK's 01_fmha example
    # (FAST_EXP2 is also what the aiter build that produced the AK-CK-HD256 evidence used)
    set_source_files_properties(${GGML_HIP_CK_FMHA_SRC} PROPERTIES
        INCLUDE_DIRECTORIES "${GGML_HIP_CK_FMHA_DIR}/include;${GGML_HIP_CK_FMHA_DIR}/example/ck_tile/01_fmha"
        COMPILE_OPTIONS "-DCK_TILE_FMHA_FWD_FAST_EXP2=1;-fgpu-flush-denormals-to-zero;-mllvm;-enable-post-misched=0;-Wno-undefined-func-template;-Wno-float-equal")
    add_compile_definitions(GGML_HIP_CK_FMHA_HD256)
    # C8-4-H18: embed the spill-free clang-24 build of the same two instances (ck-fmha-gfx90a/gen_co.sh) and launch it
    # with hipModuleLaunchKernel (default; GGML_HIP_FA_CK_HD256_CO=0 at run time = the in-library ROCm 6.2 instance).
    set(GGML_HIP_CK_FMHA_CO ${CMAKE_CURRENT_SOURCE_DIR}/ck-fmha-gfx90a/ck_fmha_fwd_hd256_f16.gfx90a.co)
    set(GGML_HIP_CK_FMHA_CO_SHA_WANT "2a05c29ba1561c6d5399445d5d892d213d9eab77b55af5b4974582b86460829c")
    file(SHA256 ${GGML_HIP_CK_FMHA_CO} GGML_HIP_CK_FMHA_CO_SHA)
    if (NOT GGML_HIP_CK_FMHA_CO_SHA STREQUAL GGML_HIP_CK_FMHA_CO_SHA_WANT)
        message(FATAL_ERROR "GGML_HIP_CK_FMHA_HD256: ${GGML_HIP_CK_FMHA_CO} sha256 ${GGML_HIP_CK_FMHA_CO_SHA} != ${GGML_HIP_CK_FMHA_CO_SHA_WANT}")
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${GGML_HIP_CK_FMHA_CO})
    file(READ ${GGML_HIP_CK_FMHA_CO} GGML_HIP_CK_FMHA_CO_HEX HEX)
    string(LENGTH "${GGML_HIP_CK_FMHA_CO_HEX}" GGML_HIP_CK_FMHA_CO_HEX_LEN)
    math(EXPR GGML_HIP_CK_FMHA_CO_NBYTES "${GGML_HIP_CK_FMHA_CO_HEX_LEN} / 2")
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," GGML_HIP_CK_FMHA_CO_BYTES "${GGML_HIP_CK_FMHA_CO_HEX}")
    set(GGML_HIP_CK_FMHA_CO_GEN ${CMAKE_CURRENT_BINARY_DIR}/ck-fmha-hd256-blob.cpp)
    file(WRITE ${GGML_HIP_CK_FMHA_CO_GEN}.tmp
        "// generated by ggml/src/ggml-hip/CMakeLists.txt (GGML_HIP_CK_FMHA_HD256, C8-4-H18); do not edit\n#include <stddef.h>\n\n"
        "// ck_fmha_fwd_hd256_f16.gfx90a.co sha256 ${GGML_HIP_CK_FMHA_CO_SHA}\n"
        "extern \"C\" alignas(256) const unsigned char ggml_hip_ck_fmha_hd256_co[${GGML_HIP_CK_FMHA_CO_NBYTES}] = {${GGML_HIP_CK_FMHA_CO_BYTES}};\n"
        "extern \"C\" const size_t ggml_hip_ck_fmha_hd256_co_size = ${GGML_HIP_CK_FMHA_CO_NBYTES};\n"
        "extern \"C\" const char ggml_hip_ck_fmha_hd256_co_sha256[] = \"GGML_HIP_CK_FMHA_HD256_CO sha256 ${GGML_HIP_CK_FMHA_CO_SHA}\";\n")
    configure_file(${GGML_HIP_CK_FMHA_CO_GEN}.tmp ${GGML_HIP_CK_FMHA_CO_GEN} COPYONLY)
    target_sources(ggml-hip PRIVATE ${GGML_HIP_CK_FMHA_CO_GEN})
    message(STATUS "GGML_HIP_CK_FMHA_HD256: gfx90a CK-tile fmha fwd hd256 fp16 path (CK ${GGML_HIP_CK_FMHA_HEAD} at ${GGML_HIP_CK_FMHA_DIR})")
endif()

if (GGML_HIP_TOPK_ASM_GFX90A)
    # Embed the fp32 topksoftmax code objects as byte arrays (relocatable: nothing is read from disk at run time).
    # Digests bind the bytes to the AK-ASM-T1 batch_out retarget; a mismatch is a configure error.
    set(GGML_HIP_TOPK_ASM_DIR ${CMAKE_CURRENT_SOURCE_DIR}/topk-asm-gfx90a)
    set(GGML_HIP_TOPK_ASM_GEN ${CMAKE_CURRENT_BINARY_DIR}/topk-asm-gfx90a-blobs.cpp)
    set(GGML_HIP_TOPK_ASM_SRC
        "// generated by ggml/src/ggml-hip/CMakeLists.txt (GGML_HIP_TOPK_ASM_GFX90A); do not edit\n#include <stddef.h>\n\n")
    foreach(GGML_HIP_TOPK_ASM_ENTRY
            "4x128x4|667136718fd747c109e3608277bdc4c4ec03717b64a9d41d4d097b5b9b03c6e5"
            "4x128x6|3b7d38ac0318731d1401c58c4e5fb0582db33c0dc4bf76bac9e4edcf19751682"
            "4x128x8|75e3aa9b95a85988456c88f2470e5541c666733219a8b6cec2483fd77a50c0e1"
            "4x256x6|d0087b4fc4d86c8f23f5102206cff28b6295b6312a406df9413d7ed1d6a020ab"
            "4x256x8|a3723afaa7e51598c7af83df715fab4a4b80460c6c4fbbe534e53d7d767c57fc"
            "4x384x8|10bd0008e9a6804e22bea551777d2cd3d035ccf8d100880f622e8278f6d9a253"
            "4x640x8|43fcc6e2e21dbbea0b7572fa460759f56579a265354989d3a75da6a542349594")
        string(REPLACE "|" ";" GGML_HIP_TOPK_ASM_PAIR "${GGML_HIP_TOPK_ASM_ENTRY}")
        list(GET GGML_HIP_TOPK_ASM_PAIR 0 GGML_HIP_TOPK_ASM_NAME)
        list(GET GGML_HIP_TOPK_ASM_PAIR 1 GGML_HIP_TOPK_ASM_SHA_WANT)
        set(GGML_HIP_TOPK_ASM_CO ${GGML_HIP_TOPK_ASM_DIR}/topksoftmax__topksoftmax_${GGML_HIP_TOPK_ASM_NAME}.gfx90a.co)
        file(SHA256 ${GGML_HIP_TOPK_ASM_CO} GGML_HIP_TOPK_ASM_SHA)
        if (NOT GGML_HIP_TOPK_ASM_SHA STREQUAL GGML_HIP_TOPK_ASM_SHA_WANT)
            message(FATAL_ERROR "GGML_HIP_TOPK_ASM_GFX90A: ${GGML_HIP_TOPK_ASM_CO} sha256 ${GGML_HIP_TOPK_ASM_SHA} != ${GGML_HIP_TOPK_ASM_SHA_WANT}")
        endif()
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${GGML_HIP_TOPK_ASM_CO})
        file(READ ${GGML_HIP_TOPK_ASM_CO} GGML_HIP_TOPK_ASM_HEX HEX)
        string(LENGTH "${GGML_HIP_TOPK_ASM_HEX}" GGML_HIP_TOPK_ASM_HEX_LEN)
        math(EXPR GGML_HIP_TOPK_ASM_NBYTES "${GGML_HIP_TOPK_ASM_HEX_LEN} / 2")
        string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," GGML_HIP_TOPK_ASM_BYTES "${GGML_HIP_TOPK_ASM_HEX}")
        string(APPEND GGML_HIP_TOPK_ASM_SRC
            "// topksoftmax_${GGML_HIP_TOPK_ASM_NAME}.gfx90a.co sha256 ${GGML_HIP_TOPK_ASM_SHA}\n"
            "extern \"C\" alignas(256) const unsigned char ggml_hip_topk_asm_${GGML_HIP_TOPK_ASM_NAME}[${GGML_HIP_TOPK_ASM_NBYTES}] = {${GGML_HIP_TOPK_ASM_BYTES}};\n"
            "extern \"C\" const char ggml_hip_topk_asm_${GGML_HIP_TOPK_ASM_NAME}_sha256[] = \"${GGML_HIP_TOPK_ASM_SHA}\";\n\n")
    endforeach()
    file(WRITE ${GGML_HIP_TOPK_ASM_GEN}.tmp "${GGML_HIP_TOPK_ASM_SRC}")
    configure_file(${GGML_HIP_TOPK_ASM_GEN}.tmp ${GGML_HIP_TOPK_ASM_GEN} COPYONLY)
    target_sources(ggml-hip PRIVATE ${GGML_HIP_TOPK_ASM_GEN})
    add_compile_definitions(GGML_HIP_TOPK_ASM_GFX90A)
    message(STATUS "GGML_HIP_TOPK_ASM_GFX90A: gfx90a AITER topksoftmax asm fast path embedded")
endif()

if (GGML_HIP_I8GEMM_ASM_GFX90A)
    # Same embedding as GGML_HIP_TOPK_ASM_GFX90A: byte arrays bound to the AK-ASM-T1 batch_out retarget by sha256.
    set(GGML_HIP_I8GEMM_ASM_DIR ${CMAKE_CURRENT_SOURCE_DIR}/i8gemm-asm-gfx90a)
    set(GGML_HIP_I8GEMM_ASM_GEN ${CMAKE_CURRENT_BINARY_DIR}/i8gemm-asm-gfx90a-blobs.cpp)
    set(GGML_HIP_I8GEMM_ASM_SRC
        "// generated by ggml/src/ggml-hip/CMakeLists.txt (GGML_HIP_I8GEMM_ASM_GFX90A); do not edit\n#include <stddef.h>\n\n")
    foreach(GGML_HIP_I8GEMM_ASM_ENTRY
            "112x256|8ece4d875ba71920bbb609b3fbd2d454d4347644fcc251bfa0e2180009038952"
            "128x128|2d00d4603553805d22325cc9e19bf86264323bb2a5e53d566d2d9abf075ea716"
            "160x128|1c692a2fb8208069740c90cc2edc486fe60b715d3a519f29d0832dfdccbb353a"
            "16x128|84a3146695103187e580e7828093aa1c1d570e12bac94f1db76ac3d7ba9ab069"
            "32x128|56672c8d5485be1a2e39d56b768f8ae8bee0e8aa7552ced76c0e5ca6ed68de54"
            "48x128|946d221164776ccd0e99e5e2c7c2359d4e1093baae20841701b6791d8765c2ca"
            "64x128|0a5cffdc6d72f06183d8c8dc4610ffa071815bf5a60d52b5fe02e4677a7dad05"
            "80x128|c439cd8e34add37ffcd22161beb617d046866026808248cf53e9220d4fd92a98"
            "96x128|43abb82c13c0373a6be61b7c60e9201806ea3d816ff05234cc19769cce5401b1")
        string(REPLACE "|" ";" GGML_HIP_I8GEMM_ASM_PAIR "${GGML_HIP_I8GEMM_ASM_ENTRY}")
        list(GET GGML_HIP_I8GEMM_ASM_PAIR 0 GGML_HIP_I8GEMM_ASM_NAME)
        list(GET GGML_HIP_I8GEMM_ASM_PAIR 1 GGML_HIP_I8GEMM_ASM_SHA_WANT)
        set(GGML_HIP_I8GEMM_ASM_CO ${GGML_HIP_I8GEMM_ASM_DIR}/i8gemm__I8gemm_bf16_perTokenI8_BpreShuffle_${GGML_HIP_I8GEMM_ASM_NAME}.gfx90a.co)
        file(SHA256 ${GGML_HIP_I8GEMM_ASM_CO} GGML_HIP_I8GEMM_ASM_SHA)
        if (NOT GGML_HIP_I8GEMM_ASM_SHA STREQUAL GGML_HIP_I8GEMM_ASM_SHA_WANT)
            message(FATAL_ERROR "GGML_HIP_I8GEMM_ASM_GFX90A: ${GGML_HIP_I8GEMM_ASM_CO} sha256 ${GGML_HIP_I8GEMM_ASM_SHA} != ${GGML_HIP_I8GEMM_ASM_SHA_WANT}")
        endif()
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${GGML_HIP_I8GEMM_ASM_CO})
        file(READ ${GGML_HIP_I8GEMM_ASM_CO} GGML_HIP_I8GEMM_ASM_HEX HEX)
        string(LENGTH "${GGML_HIP_I8GEMM_ASM_HEX}" GGML_HIP_I8GEMM_ASM_HEX_LEN)
        math(EXPR GGML_HIP_I8GEMM_ASM_NBYTES "${GGML_HIP_I8GEMM_ASM_HEX_LEN} / 2")
        string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," GGML_HIP_I8GEMM_ASM_BYTES "${GGML_HIP_I8GEMM_ASM_HEX}")
        string(APPEND GGML_HIP_I8GEMM_ASM_SRC
            "// I8gemm_bf16_perTokenI8_BpreShuffle_${GGML_HIP_I8GEMM_ASM_NAME}.gfx90a.co sha256 ${GGML_HIP_I8GEMM_ASM_SHA}\n"
            "extern \"C\" alignas(256) const unsigned char ggml_hip_i8gemm_asm_${GGML_HIP_I8GEMM_ASM_NAME}[${GGML_HIP_I8GEMM_ASM_NBYTES}] = {${GGML_HIP_I8GEMM_ASM_BYTES}};\n"
            "extern \"C\" const char ggml_hip_i8gemm_asm_${GGML_HIP_I8GEMM_ASM_NAME}_sha256[] = \"${GGML_HIP_I8GEMM_ASM_SHA}\";\n\n")
    endforeach()
    file(WRITE ${GGML_HIP_I8GEMM_ASM_GEN}.tmp "${GGML_HIP_I8GEMM_ASM_SRC}")
    configure_file(${GGML_HIP_I8GEMM_ASM_GEN}.tmp ${GGML_HIP_I8GEMM_ASM_GEN} COPYONLY)
    target_sources(ggml-hip PRIVATE ${GGML_HIP_I8GEMM_ASM_GEN})
    add_compile_definitions(GGML_HIP_I8GEMM_ASM_GFX90A)
    message(STATUS "GGML_HIP_I8GEMM_ASM_GFX90A: gfx90a AITER i8gemm BpreShuffle asm path embedded (GGML_HIP_I8GEMM_ASM=1 enables)")
endif()

if (NOT GGML_HIP_MMQ_MFMA)
    add_compile_definitions(GGML_HIP_NO_MMQ_MFMA)
endif()

if (GGML_HIP_RCCL)
    add_compile_definitions(GGML_USE_NCCL) # RCCL has the same interface as NCCL.
endif()

if (GGML_HIP_EXPORT_METRICS)
    set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -Rpass-analysis=kernel-resource-usage --save-temps")
endif()

# C26-SPLITK-DETERMINISTIC-PLAN-1 (#37a, intake-3216): ROCm 6.2 gfx90a -ffp-contract=on audit:
# Global -ffp-contract=on causes +32 VGPR spills / +96 B/lane scratch in mul_mat_q and
# +18 VGPR spills / +68 B/lane scratch in ck_tile FmhaFwdKernel (caught by check_hip_kernel_resources.py).
# Default global switch OFF and scope -ffp-contract=on strictly to deterministic split-K TUs (0 spills).
option(GGML_HIP_FP_CONTRACT_ON "ggml: pass -ffp-contract=on globally to HIP compiler (audit switch; regresses mul_mat_q/ck_tile)" OFF)
if (GGML_HIP_FP_CONTRACT_ON)
    set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -ffp-contract=on")
    if (CXX_IS_HIPCC)
        set_source_files_properties(${GGML_SOURCES_ROCM} APPEND PROPERTY COMPILE_OPTIONS "-ffp-contract=on")
    endif()
else()
    set_source_files_properties(../ggml-cuda/mmq-q8-skinny.cu APPEND PROPERTY COMPILE_OPTIONS "-ffp-contract=on")
endif()

# CAFE-7 (P4, DS41-VERIFY-3-HYBRID-STATIC-PARITY-1): the opt-in direct-packed MXFP4 exact-parity TU must never
# contract mul+add into FMA (it already uses __fmul_rn/__fadd_rn; this pins the remaining host/device code too).
set_source_files_properties(../ggml-cuda/cafe7-mxfp4.cu APPEND PROPERTY COMPILE_OPTIONS "-ffp-contract=off")
# V15-OARSKV: the packed KV codec must stay bit-identical to the CPU reference (explicit fmaf only).
set_source_files_properties(../ggml-cuda/oarskv.cu APPEND PROPERTY COMPILE_OPTIONS "-ffp-contract=off")

# Fast math for HIP, like CUDA's -use_fast_math. Not -ffast-math: that implies -ffinite-math-only, which breaks ggml's INFINITY masking and produces NaNs.

if (NOT GGML_CUDA_FA)
    add_compile_definitions(GGML_CUDA_NO_FA)
endif()

if (CXX_IS_HIPCC)
    set_source_files_properties(${GGML_SOURCES_ROCM} PROPERTIES LANGUAGE CXX)
    if (WIN32 AND CMAKE_BUILD_TYPE STREQUAL "Debug")
        # CMake on Windows doesn't support the HIP language yet.
        # Therefore we workaround debug build's failure on HIP backend this way.
        set_source_files_properties(${GGML_SOURCES_ROCM} PROPERTIES COMPILE_FLAGS "-O2 -g")
    endif()
    target_link_libraries(ggml-hip PRIVATE hip::device)
else()
    set_source_files_properties(${GGML_SOURCES_ROCM} PROPERTIES LANGUAGE HIP)
endif()

if (GGML_STATIC)
    message(FATAL_ERROR "Static linking not supported for HIP/ROCm")
endif()

if (GGML_HIP_RCCL)
    target_link_libraries(ggml-hip PRIVATE ggml-base roc::rccl)
endif()

target_link_libraries(ggml-hip PRIVATE ggml-base hip::host roc::rocblas roc::hipblas)

# Configuration identity for the generated FA/CK blobs and compiled attention instances.
# The checked-in gfx90a code objects remain immutable and SHA256-validated above.
get_cmake_property(GGML_HIP_FA_AOT_VARIABLES VARIABLES)
list(SORT GGML_HIP_FA_AOT_VARIABLES)
set(GGML_HIP_FA_AOT_IDENTITY "schema=1\nartifact_arch=gfx90a\nhip=${hip_VERSION}\n")
foreach(GGML_HIP_FA_AOT_VAR IN LISTS GGML_HIP_FA_AOT_VARIABLES)
    if (GGML_HIP_FA_AOT_VAR MATCHES "^(GGML_CUDA_(FA|FA_ALL_QUANTS)|GGML_HIP_(FA_ASM_GFX90A|CK_FMHA_HD256|CK_FMHA_COMMIT|CK_FMHA_DIR|ROCWMMA_FATTN|FP_CONTRACT_ON|EXPORT_METRICS)|CMAKE_(HIP|CXX)_(FLAGS.*|COMPILER.*|ARCHITECTURES)|GPU_TARGETS|AMDGPU_TARGETS|ROCM_PATH|CMAKE_BUILD_TYPE)$"
        AND NOT GGML_HIP_FA_AOT_VAR MATCHES "^GGML_HIP_FA_AOT_")
        string(APPEND GGML_HIP_FA_AOT_IDENTITY "${GGML_HIP_FA_AOT_VAR}=${${GGML_HIP_FA_AOT_VAR}}\n")
    endif()
endforeach()
if (EXISTS "${ROCM_PATH}/.info/version")
    file(READ "${ROCM_PATH}/.info/version" GGML_HIP_FA_AOT_ROCM_VERSION)
    string(APPEND GGML_HIP_FA_AOT_IDENTITY "rocm=${GGML_HIP_FA_AOT_ROCM_VERSION}\n")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${ROCM_PATH}/.info/version")
endif()
# Bind head dimensions, quantization variants, kernel ABI and per-source CK flags to the key.
file(GLOB GGML_HIP_FA_AOT_CONFIG CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda/fattn*.cuh"
    "${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda/fattn*.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda/template-instances/fattn*.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/ck-fmha-gfx90a/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/fa-asm-gfx90a/*.co"
    "${CMAKE_CURRENT_SOURCE_DIR}/ck-fmha-gfx90a/*.co")
list(APPEND GGML_HIP_FA_AOT_CONFIG "${CMAKE_CURRENT_LIST_FILE}")
list(SORT GGML_HIP_FA_AOT_CONFIG)
set(GGML_HIP_FA_AOT_CONFIG_IDENTITY "")
foreach(GGML_HIP_FA_AOT_FILE IN LISTS GGML_HIP_FA_AOT_CONFIG)
    file(SHA256 "${GGML_HIP_FA_AOT_FILE}" GGML_HIP_FA_AOT_SHA)
    file(RELATIVE_PATH GGML_HIP_FA_AOT_NAME "${CMAKE_CURRENT_SOURCE_DIR}" "${GGML_HIP_FA_AOT_FILE}")
    string(APPEND GGML_HIP_FA_AOT_CONFIG_IDENTITY "${GGML_HIP_FA_AOT_NAME}=${GGML_HIP_FA_AOT_SHA}\n")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${GGML_HIP_FA_AOT_FILE}")
endforeach()
string(SHA256 GGML_HIP_FA_AOT_CONFIG_HASH "${GGML_HIP_FA_AOT_CONFIG_IDENTITY}")
string(APPEND GGML_HIP_FA_AOT_IDENTITY "config=${GGML_HIP_FA_AOT_CONFIG_HASH}\n")
string(SHA256 GGML_HIP_FA_AOT_CACHE_KEY "${GGML_HIP_FA_AOT_IDENTITY}")
set(GGML_HIP_FA_AOT_STAMP "${CMAKE_CURRENT_BINARY_DIR}/fa-aot-cache.key")
if (EXISTS "${GGML_HIP_FA_AOT_STAMP}")
    file(READ "${GGML_HIP_FA_AOT_STAMP}" GGML_HIP_FA_AOT_OLD_KEY)
    if (NOT GGML_HIP_FA_AOT_OLD_KEY STREQUAL GGML_HIP_FA_AOT_CACHE_KEY)
        message(STATUS "HIP FA AOT cache identity changed; rebuilding attention objects and embedded blobs")
    endif()
endif()
# A changed compile command invalidates object/ccache entries, including the generated blob TUs.
# No build-tree deletion or relabeling of a precompiled HSACO is needed.
target_compile_definitions(ggml-hip PRIVATE "GGML_HIP_FA_AOT_CACHE_KEY=\"${GGML_HIP_FA_AOT_CACHE_KEY}\"")
file(WRITE "${GGML_HIP_FA_AOT_STAMP}.tmp" "${GGML_HIP_FA_AOT_CACHE_KEY}")
configure_file("${GGML_HIP_FA_AOT_STAMP}.tmp" "${GGML_HIP_FA_AOT_STAMP}" COPYONLY)
