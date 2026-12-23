# MIT License
#
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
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

set(example_name rocdecode_video_decode_async)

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
find_package(FFmpeg REQUIRED)
# rocprofiler-register is a Linux-only dependency of librocdecode.
if(NOT ROCM_EXAMPLES_SYSTEM_PLATFORM STREQUAL "Windows")
    find_package(rocprofiler-register REQUIRED)
endif()
find_package(Threads REQUIRED)

# This example uses only the header-level helpers of the rocDecode utility sources
# (VideoDemuxer, MD5Generator and the surface-format helpers of roc_video_dec.h).
# rocDecode ships them under ${ROCM_PATH}/share/rocdecode/utils (tarball) and with
# the amdrocm-decode-test package. The files are not available with pip wheels.
# They are required to build this example; skip it if they are not installed.
if(NOT EXISTS "${ROCM_PATH}/share/rocdecode/utils/video_demuxer.h")
    message(WARNING "rocDecode utility sources not found under ${ROCM_PATH}/share/rocdecode/utils, skipping ${example_name}")
    return()
endif()

set(SOURCES main.cpp)

add_executable(${example_name} ${SOURCES})

link_rocdecode_first(${example_name})
target_link_libraries(${example_name}
    PRIVATE
    hip::host
    rocdecode::rocdecode
    ${FFMPEG_LIBRARIES}
    Threads::Threads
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
    "${ROCM_PATH}/share/rocdecode/utils"
    "${ROCM_PATH}/share/rocdecode/utils/rocvideodecode"
    "${FFMPEG_INCLUDE_DIR}"
)

# FFMPEG multi-version support
if(_FFMPEG_AVCODEC_VERSION VERSION_LESS_EQUAL 58.134.100)
    target_compile_definitions(${example_name} PRIVATE USE_AVCODEC_GREATER_THAN_58_134=0)
else()
    target_compile_definitions(${example_name} PRIVATE USE_AVCODEC_GREATER_THAN_58_134=1)
endif()

set_source_files_properties(${SOURCES} PROPERTIES LANGUAGE ${ROCM_EXAMPLES_GPU_LANGUAGE})

# The sync-copy runs compare against the reference MD5 digests that rocDecode installs
# next to its test videos. The no-copy control must *fail* the MD5 check (-expect_mismatch)
# to pass: it proves the check detects a decode surface that was reused before it was read.
set(ROCDECODE_TEST_VIDEO_DIR "${ROCM_PATH}/share/rocdecode/video")
set(ROCDECODE_TEST_MD5_DIR "${ROCM_PATH}/share/rocdecode/md5")
foreach(codec_pair IN ITEMS "HEVC;H265.mp4" "AVC;H264.mp4" "AV1;AV1.mp4" "VP9;VP9.ivf")
    list(GET codec_pair 0 codec)
    list(GET codec_pair 1 video_suffix)
    string(REGEX REPLACE "\\..*$" "" codec_stem "${video_suffix}")
    set(test_video "${ROCDECODE_TEST_VIDEO_DIR}/AMD_driving_virtual_20-${video_suffix}")
    set(test_md5 "${ROCDECODE_TEST_MD5_DIR}/AMD_driving_virtual_20-${codec_stem}_yuv420.md5")
    if(NOT EXISTS "${test_video}")
        message(WARNING "rocDecode test video ${test_video} not found, skipping ${example_name}-${codec} test")
    elseif(EXISTS "${test_md5}")
        add_test(NAME ${example_name}-${codec} COMMAND ${example_name} -i "${test_video}" -p sync-copy -md5_check "${test_md5}")
    else()
        add_test(NAME ${example_name}-${codec} COMMAND ${example_name} -i "${test_video}" -p sync-copy)
    endif()
endforeach()
set(ROCDECODE_TEST_VIDEO_HEVC "${ROCDECODE_TEST_VIDEO_DIR}/AMD_driving_virtual_20-H265.mp4")
set(ROCDECODE_TEST_MD5_HEVC "${ROCDECODE_TEST_MD5_DIR}/AMD_driving_virtual_20-H265_yuv420.md5")
if(EXISTS "${ROCDECODE_TEST_VIDEO_HEVC}" AND EXISTS "${ROCDECODE_TEST_MD5_HEVC}")
    add_test(NAME ${example_name}-no-copy-control COMMAND ${example_name} -i "${ROCDECODE_TEST_VIDEO_HEVC}" -p no-copy -w lag:8 -dd 0 -md5_check "${ROCDECODE_TEST_MD5_HEVC}" -expect_mismatch)
else()
    message(WARNING "rocDecode test video or reference MD5 not found, skipping ${example_name}-no-copy-control test")
endif()
get_directory_property(example_tests TESTS)
if(example_tests)
    set_tests_properties(${example_tests} PROPERTIES SKIP_RETURN_CODE 77)
endif()

install(TARGETS ${example_name})
