# SPDX-License-Identifier: BSD-3-Clause

# The GPU runtimes the arael backend is built with, from the ARAEL_GPU
# setting, as the list the backend's generated build file reads
# (src/colmap/estimators/arael/cxx/CMakeLists.txt, which checks the names):
#
#   auto            metal on macOS, cuda and hip elsewhere
#   none, or empty  no runtime
#   a list          cuda, hip, metal, cpu, separated by commas or semicolons
#
# Upper case is accepted. `is_apple` says whether the target is macOS.
#
# A runtime loads its libraries when a solve first asks for its GPU, so a
# build with cuda and hip needs neither a CUDA toolkit nor ROCm, and runs
# on a machine without them.
#
#   colmap_arael_gpu_runtimes(runtimes "auto" "${APPLE}")  # cuda,hip on Linux
function(colmap_arael_gpu_runtimes out setting is_apple)
    string(TOLOWER "${setting}" _setting)
    if(_setting STREQUAL "auto")
        if(is_apple)
            set(_setting "metal")
        else()
            set(_setting "cuda,hip")
        endif()
    elseif(_setting STREQUAL "none")
        set(_setting "")
    endif()
    set(${out} "${_setting}" PARENT_SCOPE)
endfunction()
