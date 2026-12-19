# SPDX-License-Identifier: BSD-3-Clause

# Test of colmap_arael_gpu_runtimes (AraelGpu.cmake); run with cmake -P.

include(${CMAKE_CURRENT_LIST_DIR}/AraelGpu.cmake)

function(expect_runtimes setting is_apple expected)
    colmap_arael_gpu_runtimes(runtimes "${setting}" "${is_apple}")
    if(NOT runtimes STREQUAL expected)
        message(FATAL_ERROR
            "ARAEL_GPU '${setting}' (macOS: '${is_apple}') gives "
            "'${runtimes}', expected '${expected}'")
    endif()
endfunction()

# auto: the platform's runtimes
expect_runtimes("auto" "" "cuda,hip")
expect_runtimes("auto" "0" "cuda,hip")
expect_runtimes("auto" "1" "metal")
expect_runtimes("AUTO" "TRUE" "metal")
# none
expect_runtimes("none" "" "")
expect_runtimes("NONE" "1" "")
expect_runtimes("" "" "")
expect_runtimes("" "1" "")
# a list is taken as it is, in lower case, on either platform
expect_runtimes("cuda" "1" "cuda")
expect_runtimes("cuda,hip,cpu" "" "cuda,hip,cpu")
expect_runtimes("CUDA,Hip" "" "cuda,hip")
expect_runtimes("cuda;hip" "" "cuda;hip")
expect_runtimes("metal,cpu" "1" "metal,cpu")
# a name that is no runtime passes: the generated build file refuses it
expect_runtimes("opencl" "" "opencl")
