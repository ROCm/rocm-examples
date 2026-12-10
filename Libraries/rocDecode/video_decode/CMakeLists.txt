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

set(example_name rocdecode_video_decode)

cmake_minimum_required(VERSION 3.21 FATAL_ERROR)
project(${example_name} LANGUAGES CXX)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/../../../cmake")
include("../../../cmake/HipPlatform.cmake")
include("../../../cmake/RocDecodeLinkOrder.cmake")
select_gpu_language()

enable_language(${ROCM_EXAMPLES_GPU_LANGUAGE})
set(CMAKE_${ROCM_EXAMPLES_GPU_LANGUAGE}_STANDARD 17)
set(CMAKE_${ROCM_EXAMPLES_GPU_LANGUAGE}_EXTENSIONS OFF)
set(CMAKE_${ROCM_EXAMPLES_GPU_LANGUAGE}_STANDARD_REQUIRED ON)
select_hip_platform()
verify_hip_platform(PLATFORMS "amd")

detect_system_platform()

include("../../../cmake/ROCmPath.cmake")

find_package(HIP REQUIRED)
find_package(rocdecode REQUIRED)
find_package(rocdecode-host 1.0.0 QUIET)
find_package(FFmpeg REQUIRED)
# rocprofiler-register is a Linux-only dependency of librocdecode.
if(NOT ROCM_EXAMPLES_SYSTEM_PLATFORM STREQUAL "Windows")
    find_package(rocprofiler-register REQUIRED)
endif()
find_package(Threads REQUIRED)

# rocDecode ships its shared utility sources under ${ROCM_PATH}/share/rocdecode/utils (tarball)
# and with the amdrocm-decode-test package. The files are not available with pip wheels.
# They are required to build this example; skip it if they are not installed.
if(NOT EXISTS "${ROCM_PATH}/share/rocdecode/utils/rocvideodecode/roc_video_dec.cpp")
    message(WARNING "rocDecode utility sources not found under ${ROCM_PATH}/share/rocdecode/utils, skipping ${example_name}")
    return()
endif()
if(rocdecode-host_FOUND AND NOT EXISTS "${ROCM_PATH}/share/rocdecode/utils/ffmpegvideodecode/ffmpeg_video_dec.cpp")
    message(WARNING "rocDecode host utility source ffmpeg_video_dec.cpp not found under ${ROCM_PATH}/share/rocdecode/utils, skipping ${example_name}")
    return()
endif()

set(SOURCES
    main.cpp
    "${ROCM_PATH}/share/rocdecode/utils/rocvideodecode/roc_video_dec.cpp"
)

if(rocdecode-host_FOUND)
    list(APPEND SOURCES "${ROCM_PATH}/share/rocdecode/utils/ffmpegvideodecode/ffmpeg_video_dec.cpp")
endif()

add_executable(${example_name} ${SOURCES})

link_rocdecode_first(${example_name})
target_link_libraries(${example_name}
    PRIVATE
    hip::host
    rocdecode::rocdecode
    Threads::Threads
    ${FFMPEG_LIBRARIES}
)

if(ROCM_EXAMPLES_SYSTEM_PLATFORM STREQUAL "Windows")
    # NOMINMAX keeps <windows.h> from defining min/max macros that break std::min and std::max;
    # _CRT_SECURE_NO_WARNINGS silences the CRT deprecation warnings for sscanf and friends.
    target_compile_definitions(${example_name} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
else()
    target_link_libraries(${example_name} PRIVATE rocprofiler-register::rocprofiler-register)
endif()

target_include_directories(
    ${example_name}
    PRIVATE
    "../../../Common"
    "../../../External"
    ".."
    "${ROCM_PATH}/share/rocdecode/utils"
    "${ROCM_PATH}/share/rocdecode/utils/rocvideodecode"
    "${FFMPEG_INCLUDE_DIR}"
)

# Add rocdecode host utils if host library found
if(rocdecode-host_FOUND)
    target_include_directories(${example_name} PRIVATE "${rocdecode-host_INCLUDE_DIR}" "${ROCM_PATH}/share/rocdecode/utils/ffmpegvideodecode")
    target_link_libraries(${example_name} PRIVATE rocdecode::rocdecode-host)
    target_compile_definitions(${example_name} PRIVATE ENABLE_HOST_DECODE=1)
else()
    target_compile_definitions(${example_name} PRIVATE ENABLE_HOST_DECODE=0)
endif()

# FFMPEG multi-version support
if(_FFMPEG_AVCODEC_VERSION VERSION_LESS_EQUAL 58.134.100)
    target_compile_definitions(${example_name} PRIVATE USE_AVCODEC_GREATER_THAN_58_134=0)
else()
    target_compile_definitions(${example_name} PRIVATE USE_AVCODEC_GREATER_THAN_58_134=1)
endif()

set_source_files_properties(${SOURCES} PROPERTIES LANGUAGE ${ROCM_EXAMPLES_GPU_LANGUAGE})

# Check if lib/rocm_sysdeps/lib exists in the ROCm path which indicates ROCm installation via TheRock
set(USING_THE_ROCK OFF)
if(EXISTS "${ROCM_PATH}/lib/rocm_sysdeps/lib")
  set(USING_THE_ROCK ON)
endif()

set(ROCDECODE_TEST_VIDEO_HEVC "${ROCM_PATH}/share/rocdecode/video/AMD_driving_virtual_20-H265.mp4")
if(EXISTS "${ROCDECODE_TEST_VIDEO_HEVC}")
    # As in the upstream rocDecode tests, the host backend test doesn't run on TheRock.
    if(rocdecode-host_FOUND AND NOT USING_THE_ROCK)
        add_test(NAME ${example_name}-HEVC-host COMMAND ${example_name} -i "${ROCDECODE_TEST_VIDEO_HEVC}")
    endif()
    add_test(NAME ${example_name}-HEVC COMMAND ${example_name} -i "${ROCDECODE_TEST_VIDEO_HEVC}")
else()
    message(WARNING "rocDecode test video ${ROCDECODE_TEST_VIDEO_HEVC} not found, skipping ${example_name}-HEVC test")
endif()

set(ROCDECODE_TEST_VIDEO_AVC "${ROCM_PATH}/share/rocdecode/video/AMD_driving_virtual_20-H264.mp4")
if(EXISTS "${ROCDECODE_TEST_VIDEO_AVC}")
    add_test(NAME ${example_name}-AVC COMMAND ${example_name} -i "${ROCDECODE_TEST_VIDEO_AVC}")
else()
    message(WARNING "rocDecode test video ${ROCDECODE_TEST_VIDEO_AVC} not found, skipping ${example_name}-AVC test")
endif()

set(ROCDECODE_TEST_VIDEO_AV1 "${ROCM_PATH}/share/rocdecode/video/AMD_driving_virtual_20-AV1.mp4")
if(EXISTS "${ROCDECODE_TEST_VIDEO_AV1}")
    add_test(NAME ${example_name}-AV1 COMMAND ${example_name} -i "${ROCDECODE_TEST_VIDEO_AV1}")
else()
    message(WARNING "rocDecode test video ${ROCDECODE_TEST_VIDEO_AV1} not found, skipping ${example_name}-AV1 test")
endif()

set(ROCDECODE_TEST_VIDEO_VP9 "${ROCM_PATH}/share/rocdecode/video/AMD_driving_virtual_20-VP9.ivf")
if(EXISTS "${ROCDECODE_TEST_VIDEO_VP9}")
    add_test(NAME ${example_name}-VP9 COMMAND ${example_name} -i "${ROCDECODE_TEST_VIDEO_VP9}")
else()
    message(WARNING "rocDecode test video ${ROCDECODE_TEST_VIDEO_VP9} not found, skipping ${example_name}-VP9 test")
endif()

# The example exits with skip_exit_code (77, Common/example_utils.hpp) when the GPU's video
# decoder doesn't support the stream's codec, e.g. AV1 on gfx90a. Report that as a skip.
get_directory_property(example_tests TESTS)
if(example_tests)
    set_tests_properties(${example_tests} PROPERTIES SKIP_RETURN_CODE 77)
endif()

install(TARGETS ${example_name})
