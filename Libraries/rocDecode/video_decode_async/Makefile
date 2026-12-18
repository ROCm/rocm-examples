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

EXAMPLE := rocdecode_video_decode_async
COMMON_INCLUDE_DIR := ../../../Common
EXTERNAL_DIR := ../../../External
GPU_RUNTIME := HIP

# Dependency checking
REQUIRED_DEPS := FFMPEG
include $(COMMON_INCLUDE_DIR)/require_deps.mk

# HIP variables
ROCM_PATH ?= /opt/rocm
UTILS_DIR := ${ROCM_PATH}/share/rocdecode/utils

# This example uses only the header-level helpers of the rocDecode utility sources
# (VideoDemuxer, MD5Generator and the surface-format helpers of roc_video_dec.h).
# rocDecode ships them under $(ROCM_PATH)/share/rocdecode/utils (tarball) and with
# the amdrocm-decode-test package. They are not available with pip wheels but are
# required to build this example; skip it if they are not installed.
ifeq ($(wildcard $(UTILS_DIR)/video_demuxer.h),)
    $(info $(EXAMPLE): Skipping build — rocDecode utility sources not found under $(UTILS_DIR))
    SKIP_BUILD := 1
endif

ifneq ($(SKIP_BUILD),1)

HIP_INCLUDE_DIR       := $(ROCM_PATH)/include
ROCDECODE_INCLUDE_DIR := $(HIP_INCLUDE_DIR)

HIPCXX ?= $(ROCM_PATH)/bin/amdclang++

# Common variables and flags
CXX_STD   := c++17
ICXXFLAGS := -std=$(CXX_STD)
ICPPFLAGS := -isystem $(ROCDECODE_INCLUDE_DIR) -I $(COMMON_INCLUDE_DIR) -I $(EXTERNAL_DIR) -I $(UTILS_DIR) -I $(UTILS_DIR)/rocvideodecode
ILDFLAGS  := -L $(ROCM_PATH)/lib
ILDLIBS   := -lrocdecode $(FFMPEG_LIBS) -lpthread
include $(COMMON_INCLUDE_DIR)/filter_hip_architectures.mk
ICXXFLAGS += -x hip -O3 $(OFFLOAD_ARCH_FLAGS)
ILDFLAGS  += --hip-link
ifeq ($(GPU_RUNTIME), HIP)
	CXXFLAGS ?= -Wall -Wextra
	CPPFLAGS += -D__HIP_PLATFORM_AMD__

	# FFmpeg version detection
	AVCODEC_VERSION := $(shell pkg-config --modversion libavcodec 2>/dev/null || echo "0")
	AVCODEC_MAJOR := $(shell echo $(AVCODEC_VERSION) | cut -d. -f1)
	AVCODEC_MINOR := $(shell echo $(AVCODEC_VERSION) | cut -d. -f2)
	AVCODEC_PATCH := $(shell echo $(AVCODEC_VERSION) | cut -d. -f3)

	# Compare version (58.134.100)
	ifeq ($(shell test $(AVCODEC_MAJOR) -lt 58 || \
	              (test $(AVCODEC_MAJOR) -eq 58 && test $(AVCODEC_MINOR) -lt 134) || \
	              (test $(AVCODEC_MAJOR) -eq 58 && test $(AVCODEC_MINOR) -eq 134 && test $(AVCODEC_PATCH) -le 100); echo $$?),0)
		CPPFLAGS += -DUSE_AVCODEC_GREATER_THAN_58_134=0
	else
		CPPFLAGS += -DUSE_AVCODEC_GREATER_THAN_58_134=1
	endif

	COMPILER := $(HIPCXX)
else
	$(error GPU_RUNTIME is set to "$(GPU_RUNTIME)". GPU_RUNTIME must be HIP; CUDA not supported)
endif

ICXXFLAGS += $(CXXFLAGS)
ICPPFLAGS += $(CPPFLAGS)
ILDFLAGS  += $(LDFLAGS)
ILDLIBS   += $(LDLIBS)

SOURCES := main.cpp

$(EXAMPLE): $(SOURCES) $(COMMON_INCLUDE_DIR)/example_utils.hpp
	$(COMPILER) $(ICXXFLAGS) $(ICPPFLAGS) $(ILDFLAGS) -o $@ $(SOURCES) $(ILDLIBS)

# Mirrors the ctest invocations: the sync-copy run checks the reference MD5 when
# rocDecode installed one, and the no-copy control must detect the mismatch. Skips
# cleanly if the test video isn't present.
test: $(EXAMPLE)
	@V=$(ROCM_PATH)/share/rocdecode/video/AMD_driving_virtual_20-H265.mp4; \
	M=$(ROCM_PATH)/share/rocdecode/md5/AMD_driving_virtual_20-H265_yuv420.md5; \
	if [ ! -e "$$V" ]; then \
	    echo "==> Skipping (not found): $$V"; \
	elif [ -e "$$M" ]; then \
	    echo "==> ./$(EXAMPLE) -i $$V -p sync-copy -md5_check $$M"; \
	    ./$(EXAMPLE) -i "$$V" -p sync-copy -md5_check "$$M"; \
	    echo "==> ./$(EXAMPLE) -i $$V -p no-copy -w lag:8 -dd 0 -md5_check $$M -expect_mismatch"; \
	    ./$(EXAMPLE) -i "$$V" -p no-copy -w lag:8 -dd 0 -md5_check "$$M" -expect_mismatch; \
	else \
	    echo "==> ./$(EXAMPLE) -i $$V -p sync-copy"; ./$(EXAMPLE) -i "$$V" -p sync-copy; \
	fi

clean:
	$(RM) $(EXAMPLE)

.PHONY: clean test

else
all:
clean:
test:
.PHONY: all clean test
endif
