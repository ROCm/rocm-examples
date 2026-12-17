# MIT License
#
# Copyright (c) 2025 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

set(example_name rocprofiler-sdk_thread_trace)

cmake_minimum_required(VERSION 3.21 FATAL_ERROR)
project(${example_name} LANGUAGES CXX)

include("${CMAKE_CURRENT_LIST_DIR}/../../../cmake/FindFilesystem.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../../cmake/HipPlatform.cmake")
select_gpu_language()

if(ROCM_EXAMPLES_GPU_LANGUAGE STREQUAL "CUDA")
    message(STATUS "rocProfiler-SDK examples do not support the CUDA runtime")
    return()
endif()

enable_language(${ROCM_EXAMPLES_GPU_LANGUAGE})
select_hip_platform()

set(CMAKE_${ROCM_EXAMPLES_GPU_LANGUAGE}_STANDARD 17)
set(CMAKE_${ROCM_EXAMPLES_GPU_LANGUAGE}_EXTENSIONS OFF)
set(CMAKE_${ROCM_EXAMPLES_GPU_LANGUAGE}_STANDARD_REQUIRED ON)

detect_system_platform()
if(ROCM_EXAMPLES_SYSTEM_PLATFORM STREQUAL "Windows")
    message(STATUS "rocProfiler-SDK examples are only available on Linux")
    return()
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../../../cmake/ROCmPath.cmake")

find_package(rocprofiler-sdk REQUIRED)
find_package(rocprofiler-sdk-roctx REQUIRED)
find_package(libdw REQUIRED)
find_package(amd_comgr REQUIRED)
find_package(Threads REQUIRED)

# librocprof-trace-decoder ships alongside the rest of the ROCm install but
# isn't covered by any find_package() above. Locate it relative to
# ROCM_PATH (set by ROCmPath.cmake) instead of leaving the example to fall
# back to its hardcoded /opt/rocm/lib default, which doesn't exist on
# TheRock-style tarball/whl installs.
find_library(
    ROCPROFILER_TRACE_DECODER_LIBRARY
    NAMES rocprof-trace-decoder
    HINTS ${ROCM_PATH}
    PATHS ${ROCM_PATH}
    PATH_SUFFIXES lib)

add_executable(${example_name} main.cpp client.cpp)
# Make example runnable using ctest
add_test(NAME ${example_name} COMMAND ${example_name})

if(ROCPROFILER_TRACE_DECODER_LIBRARY)
    cmake_path(GET ROCPROFILER_TRACE_DECODER_LIBRARY PARENT_PATH ROCPROFILER_TRACE_DECODER_LIB_DIR)
    set_tests_properties(
        ${example_name} PROPERTIES
        ENVIRONMENT "ROCPROFILER_TRACE_DECODER_LIB_PATH=${ROCPROFILER_TRACE_DECODER_LIB_DIR}")
endif()

# Link to example library
target_link_libraries(${example_name} PRIVATE rocprofiler-sdk::rocprofiler-sdk Threads::Threads rocprofiler-sdk-roctx::rocprofiler-sdk-roctx libdw::libdw amd_comgr ${CXX_FS_LIBRARY})

target_include_directories(
    ${example_name}
    PRIVATE ../../../Common ../../../External
)
set_source_files_properties(main.cpp PROPERTIES LANGUAGE ${ROCM_EXAMPLES_GPU_LANGUAGE})

install(TARGETS ${example_name})
