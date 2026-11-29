foreach(arm IN ITEMS default off on graphs-off graphs-on)
    set(graph_setting GGML_CUDA_DISABLE_GRAPHS=1)
    if (arm MATCHES "^graphs-")
        set(graph_setting --unset=GGML_CUDA_DISABLE_GRAPHS)
    endif()
    if (arm STREQUAL default)
        set(setting --unset=GGML_HIP_I8PC_F16_DIRECT)
    elseif (arm STREQUAL on OR arm STREQUAL graphs-on)
        set(setting GGML_HIP_I8PC_F16_DIRECT=1)
    else()
        set(setting GGML_HIP_I8PC_F16_DIRECT=0)
    endif()
    execute_process(COMMAND "${CMAKE_COMMAND}" -E env
        --unset=GGML_CUDA_CUBLAS_COMPUTE_TYPE
        --unset=ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH
        ${setting} ${graph_setting}
        GGML_HIP_Q8_MF=6 GGML_HIP_Q8_MF_INPLACE=1 GGML_HIP_Q8_MF_MIN_BYTES=0
        GGML_HIP_Q8_MF_MIN=1 GGML_HIP_Q8_MF_WG=4 GGML_HIP_I8PC=1
        GGML_HIP_H20=1 GGML_CUDA_LOG_MMVQ_ROUTE=1
        "${TEST_EXECUTABLE}" "${arm}" "${TEST_OUTPUT_DIR}/i8pc-f16-direct-${arm}.bin"
        COMMAND_ERROR_IS_FATAL ANY)
endforeach()
execute_process(COMMAND "${CMAKE_COMMAND}" -E compare_files
    "${TEST_OUTPUT_DIR}/i8pc-f16-direct-graphs-off.bin" "${TEST_OUTPUT_DIR}/i8pc-f16-direct-graphs-on.bin"
    COMMAND_ERROR_IS_FATAL ANY)
foreach(arm IN ITEMS off on)
    execute_process(COMMAND "${CMAKE_COMMAND}" -E compare_files
        "${TEST_OUTPUT_DIR}/i8pc-f16-direct-default.bin" "${TEST_OUTPUT_DIR}/i8pc-f16-direct-${arm}.bin"
        COMMAND_ERROR_IS_FATAL ANY)
endforeach()
