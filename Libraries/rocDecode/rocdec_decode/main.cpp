/*
Copyright (c) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

#include "CmdParser/cmdparser.hpp"
#include "example_utils.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <vector>

#if (defined(_MSVC_LANG) && _MSVC_LANG >= 201703L) ||                          \
    (__cplusplus >= 201703L && __has_include(<filesystem>))
#include <filesystem>
namespace fs = std::filesystem;
#elif __has_include(<experimental/filesystem>)
#include <experimental/filesystem>
namespace fs = std::experimental::filesystem;
#else
static_assert(false, "filesystem not available");
#endif

#include <rocdecode/rocdecode.h>
#include <rocdecode/rocparser.h>
#if ENABLE_HOST_DECODE
#include <rocdecode/rocdecode_host.h>
#endif

// MSVC has no equivalent of the ELF visibility attribute; symbols are hidden by
// default.
#ifdef _MSC_VER
#define ROCDEC_HIDDEN
#else
#define ROCDEC_HIDDEN __attribute__((visibility("hidden")))
#endif

ROCDEC_HIDDEN inline bool is_error(rocDecStatus status) {
  return status != ROCDEC_SUCCESS;
}

ROCDEC_HIDDEN inline const char *error_string(rocDecStatus status) {
  return rocDecGetErrorName(status);
}

struct rect {
  int left;
  int top;
  int right;
  int bottom;
};

template <typename Status, typename... Args>
ROCDEC_HIDDEN inline void report_error(Status status, const char *function_name,
                                       const char *file_name, int line,
                                       Args &&...args) {
  ((std::cerr << "ERROR: " << error_string(status) << "; " << function_name
              << "; " << file_name << ":" << line)
   << ... << std::forward<Args>(args))
      << std::endl;
  std::exit(EXIT_FAILURE);
}

// hardcoding for this sample
#define DEFAULT_WIDTH 2912
#define DEFAULT_HEIGHT 1888

// helper functions for saving output to file

static inline float
get_chroma_height_factor(rocDecVideoSurfaceFormat surface_format) {
  float factor = 0.5;
  switch (surface_format) {
  case rocDecVideoSurfaceFormat_NV12:
  case rocDecVideoSurfaceFormat_P016:
  case rocDecVideoSurfaceFormat_YUV420:
  case rocDecVideoSurfaceFormat_YUV420_16Bit:
    factor = 0.5;
    break;
  case rocDecVideoSurfaceFormat_YUV422:
  case rocDecVideoSurfaceFormat_YUV422_16Bit:
  case rocDecVideoSurfaceFormat_YUV444:
  case rocDecVideoSurfaceFormat_YUV444_16Bit:
    factor = 1.0;
    break;
  }

  return factor;
}

static inline rocDecVideoCodec
codec_type_to_roc_dec_video_codec(int codec_type) {
  switch (codec_type) {
  case 0:
    return rocDecVideoCodec_HEVC;
  case 1:
    return rocDecVideoCodec_AVC;
  case 2:
    return rocDecVideoCodec_AV1;
  case 3:
    return rocDecVideoCodec_VP9;
  case 4:
    return rocDecVideoCodec_VP8;
  case 5:
    return rocDecVideoCodec_JPEG;
  default:
    return rocDecVideoCodec_NumCodecs;
  }
}

static inline float
get_chroma_width_factor(rocDecVideoSurfaceFormat surface_format) {
  float factor = 0.5;
  switch (surface_format) {
  case rocDecVideoSurfaceFormat_NV12:
  case rocDecVideoSurfaceFormat_P016:
  case rocDecVideoSurfaceFormat_YUV444:
  case rocDecVideoSurfaceFormat_YUV444_16Bit:
    factor = 1.0;
    break;
  case rocDecVideoSurfaceFormat_YUV420:
  case rocDecVideoSurfaceFormat_YUV420_16Bit:
  case rocDecVideoSurfaceFormat_YUV422:
  case rocDecVideoSurfaceFormat_YUV422_16Bit:
    factor = 0.5;
    break;
  }
  return factor;
}

// only 2 types of memory mode is supported in this sample for simplicity.
typedef enum output_surface_memory_type_enum {
  OUT_SURFACE_MEM_DEV_INTERNAL =
      0, /**<  Internal interopped decoded surface memory(original mapped
            decoded surface) */
  OUT_SURFACE_MEM_HOST = 2, /**<  decoded output will be in host memory (true
                               for host based decoding) **/
} output_surface_memory_type;

// Enum for decoder backend
typedef enum decoder_backend_enum {
  DECODER_BACKEND_DEVICE =
      0, /**<  Decoding using VCN hardware in the device specified by user */
  DECODER_BACKEND_HOST = 1, /**<  decoded using host and ffmpeg avcodec **/
} decoder_backend;

#define CHECK(callable, ...)                                                   \
  do {                                                                         \
    auto status__ =                                                            \
        callable; /* invoke the callable and assign the return status */       \
    if (is_error(status__)) {                                                  \
      report_error(status__, __FUNCTION__, __FILE__, __LINE__, ##__VA_ARGS__); \
    }                                                                          \
  } while (false)

/**
 * @brief Struct containing all the information for decoding and displaying
 * output
 *
 */
struct decoder_info {
  int dec_device_id;
  decoder_backend backend; // 0: device, 1: host
  rocDecDecoderHandle decoder;
  RocdecVideoParser parser;
  std::uint32_t bit_depth;
  rocDecVideoCodec rocdec_codec_id;
  int dump_decoded_frames;
  std::string output_file_path;
  output_surface_memory_type mem_type;
  rocDecVideoSurfaceFormat surf_format;
  rocDecVideoSurfaceFormat video_chroma_format;
  uint32_t coded_width, coded_height;
  uint32_t bytes_per_pixel;
  bool is_decoder_reconfigured;
  rect disp_rect;
  FILE *fp_out;
  decoder_info()
      : dec_device_id(0), backend(DECODER_BACKEND_DEVICE), decoder(nullptr),
        bit_depth(8), dump_decoded_frames(0),
        mem_type{OUT_SURFACE_MEM_DEV_INTERNAL},
        surf_format{rocDecVideoSurfaceFormat_NV12},
        video_chroma_format{rocDecVideoSurfaceFormat_NV12},
        is_decoder_reconfigured{false}, fp_out{nullptr} {}
};

/**
 * @brief Funtion to save internal frame buffer to file for device buffer :
 * chroma format is assumed to be NV12 for internal device memory
 *
 * @param p_dec_info
 * @param surf_mem  device mem pointers of luma and chroma planes
 * @param pitch  stride in bytes of luma and chroma planes
 */
void save_frame_to_file(decoder_info *p_dec_info, void *surf_mem[],
                        uint32_t *pitch) {
  uint8_t *hst_ptr = nullptr;
  uint32_t coded_chroma_height =
      static_cast<uint32_t>(get_chroma_height_factor(p_dec_info->surf_format) *
                            p_dec_info->coded_height);
  uint64_t output_image_size_luma =
      static_cast<uint64_t>(pitch[0]) * p_dec_info->coded_height;
  uint64_t output_image_size_chroma =
      static_cast<uint64_t>(pitch[1]) * coded_chroma_height;
  if (p_dec_info->mem_type == OUT_SURFACE_MEM_DEV_INTERNAL) {
    if (hst_ptr == nullptr) {
      hst_ptr = new uint8_t[output_image_size_luma + output_image_size_chroma];
    }
    hipError_t hip_status = hipSuccess;
    // copy luma
    hip_status =
        hipMemcpyDtoH((void *)hst_ptr, surf_mem[0], output_image_size_luma);
    if (hip_status != hipSuccess) {
      std::cerr << "ERROR: hipMemcpyDtoH failed for luma! ("
                << hipGetErrorName(hip_status) << ")" << std::endl;
      delete[] hst_ptr;
      return;
    }
    hip_status = hipMemcpyDtoH((void *)(hst_ptr + output_image_size_luma),
                               surf_mem[1], output_image_size_chroma);
    if (hip_status != hipSuccess) {
      std::cerr << "ERROR: hipMemcpyDtoH failed for chroma! ("
                << hipGetErrorName(hip_status) << ")" << std::endl;
      delete[] hst_ptr;
      return;
    }
  } else {
    hst_ptr = static_cast<uint8_t *>(surf_mem[0]);
  }

  if (p_dec_info->is_decoder_reconfigured) {
    if (p_dec_info->fp_out) {
      fclose(p_dec_info->fp_out);
      p_dec_info->fp_out = nullptr;
    }
    p_dec_info->is_decoder_reconfigured = false;
  }

  if (p_dec_info->fp_out == nullptr && !p_dec_info->output_file_path.empty()) {
    p_dec_info->fp_out = fopen(p_dec_info->output_file_path.c_str(), "wb");
  }

  if (p_dec_info->fp_out) {
    uint8_t *tmp_hst_ptr = hst_ptr;
    if (p_dec_info->mem_type == OUT_SURFACE_MEM_DEV_INTERNAL) {
      tmp_hst_ptr += (p_dec_info->disp_rect.top * pitch[0]) +
                     (p_dec_info->disp_rect.left * p_dec_info->bytes_per_pixel);
    }
    int img_width = p_dec_info->disp_rect.right - p_dec_info->disp_rect.left;
    int img_height = p_dec_info->disp_rect.bottom - p_dec_info->disp_rect.top;
    uint32_t output_stride = pitch[0];
    if ((img_width * p_dec_info->bytes_per_pixel) == output_stride) {
      fwrite(tmp_hst_ptr, 1, output_image_size_luma, p_dec_info->fp_out);
      tmp_hst_ptr += output_image_size_luma;
      fwrite(tmp_hst_ptr, 1, output_image_size_chroma, p_dec_info->fp_out);
    } else {
      uint32_t width = img_width * p_dec_info->bytes_per_pixel;
      if (p_dec_info->bit_depth <= 16) {
        for (int i = 0; i < img_height; i++) {
          fwrite(tmp_hst_ptr, 1, width, p_dec_info->fp_out);
          tmp_hst_ptr += output_stride;
        }
        // dump chroma
        uint8_t *uv_hst_ptr = hst_ptr + output_image_size_luma;
        uint32_t chroma_height = static_cast<int>(
            get_chroma_height_factor(p_dec_info->surf_format) * img_height);
        if (p_dec_info->mem_type == OUT_SURFACE_MEM_DEV_INTERNAL) {
          uv_hst_ptr +=
              ((p_dec_info->disp_rect.top >> 1) * output_stride) +
              (p_dec_info->disp_rect.left * p_dec_info->bytes_per_pixel);
        }
        for (uint32_t i = 0; i < chroma_height; i++) {
          fwrite(uv_hst_ptr, 1, width, p_dec_info->fp_out);
          uv_hst_ptr += pitch[1];
        }
      }
    }
  }

  if (hst_ptr != nullptr) {
    delete[] hst_ptr;
  }
}

/**
 * @brief Funtion to save internal frame buffer to file for host buffer
 *
 * @param p_dec_info
 * @param frame_mem
 * @param pitch
 */
void save_frame_to_file_host(decoder_info *p_dec_info, void *frame_mem[],
                             uint32_t *pitch) {
  if (p_dec_info->is_decoder_reconfigured) {
    if (p_dec_info->fp_out) {
      fclose(p_dec_info->fp_out);
      p_dec_info->fp_out = nullptr;
    }
    p_dec_info->is_decoder_reconfigured = false;
  }

  if (p_dec_info->fp_out == nullptr && !p_dec_info->output_file_path.empty()) {
    p_dec_info->fp_out = fopen(p_dec_info->output_file_path.c_str(), "wb");
  }

  if (p_dec_info->fp_out) {
    uint8_t *p_src_ptr_y =
        static_cast<uint8_t *>(frame_mem[0]) +
        (p_dec_info->disp_rect.top * pitch[0] +
         p_dec_info->disp_rect.left * p_dec_info->bytes_per_pixel);
    if (!p_src_ptr_y) {
      std::cerr << "save_frame_to_file_host: Invalid Memory address for src/dst"
                << std::endl;
      return;
    }
    int img_width = p_dec_info->disp_rect.right - p_dec_info->disp_rect.left;
    int img_height = p_dec_info->disp_rect.bottom - p_dec_info->disp_rect.top;
    int output_stride = pitch[0];

    uint32_t width = img_width * p_dec_info->bytes_per_pixel;
    if (p_dec_info->bit_depth <= 16) {
      for (int i = 0; i < img_height; i++) {
        fwrite(p_src_ptr_y, 1, width, p_dec_info->fp_out);
        p_src_ptr_y += output_stride;
      }
      // dump chroma
      uint8_t *p_src_ptr_uv =
          static_cast<uint8_t *>(frame_mem[1]) +
          ((p_dec_info->disp_rect.top >> 1) * pitch[1] +
           (p_dec_info->disp_rect.left >> 1) * p_dec_info->bytes_per_pixel);
      int32_t chroma_height = static_cast<int>(
          get_chroma_height_factor(p_dec_info->surf_format) * img_height);
      int32_t chroma_width =
          static_cast<int>(get_chroma_width_factor(p_dec_info->surf_format) *
                           img_width) *
          p_dec_info->bytes_per_pixel;
      for (int32_t i = 0; i < chroma_height; i++) {
        fwrite(p_src_ptr_uv, 1, chroma_width, p_dec_info->fp_out);
        p_src_ptr_uv += pitch[1];
      }
      if (frame_mem[2] != nullptr) {
        uint8_t *p_src_ptr_v =
            static_cast<uint8_t *>(frame_mem[2]) +
            p_dec_info->disp_rect.top * pitch[2] +
            (p_dec_info->disp_rect.left >> 1) * p_dec_info->bytes_per_pixel;
        for (int32_t i = 0; i < chroma_height; i++) {
          fwrite(p_src_ptr_v, 1, chroma_width, p_dec_info->fp_out);
          p_src_ptr_v += pitch[2];
        }
      }
    }
  }
}

std::vector<std::vector<uint8_t>> read_frames(std::vector<std::string> &names) {
  std::vector<std::vector<uint8_t>> frames;
  // sort the frames file so it is consecutive
  for (std::string name : names) {
    std::ifstream input_file(name.c_str(), std::ios::binary);
    if (!input_file) {
      std::cerr << "Error opening " << name << " for reading." << std::endl;
      std::abort();
    }
    std::cout << "Reading " << name << " for reading." << std::endl;
    // Determine the file size
    input_file.seekg(0, std::ios::end);
    std::streamsize file_size = input_file.tellg();
    input_file.seekg(0, std::ios::beg);

    // Read the file contents into a byte array
    std::vector<uint8_t> frame(file_size);
    if (!input_file.read(reinterpret_cast<char *>(frame.data()), file_size)) {
      std::cerr << "Error reading " << name << "." << std::endl;
      std::abort();
    }
    // Close the file
    input_file.close();
    frames.push_back(std::move(frame));
  }

  return frames;
}

void init() {}

void create_decoder(decoder_info &dec_info) {
  RocDecoderCreateInfo create_info = {};
  if (dec_info.dec_device_id < 0 || dec_info.dec_device_id > 255) {
    std::cerr << "Invalid device id: " << dec_info.dec_device_id
              << " (expected 0-255)" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  create_info.device_id = static_cast<uint8_t>(dec_info.dec_device_id);
  create_info.codec_type =
      dec_info.rocdec_codec_id; // user specified codec_type for raw files
  create_info.max_width = DEFAULT_WIDTH;
  create_info.max_height = DEFAULT_HEIGHT;
  create_info.width = DEFAULT_WIDTH;
  create_info.height = DEFAULT_HEIGHT;
  create_info.num_decode_surfaces = 6;
  create_info.target_width = DEFAULT_WIDTH;
  create_info.target_height = DEFAULT_HEIGHT;
  create_info.display_rect.left = 0;
  create_info.display_rect.right = static_cast<short>(DEFAULT_WIDTH);
  create_info.display_rect.top = 0;
  create_info.display_rect.bottom = static_cast<short>(DEFAULT_HEIGHT);
  // for decode creation: assuming chroma_format is 4:2:0 and output_format is
  // NV12. video dimensions ( width, height, max_width, max_height),
  // num_decode_surfaces, and bit_depth_minus_8 are hardcoded here this will get
  // changed in reconfigure when the sequence header is parsed from the stream
  // to detect the actual video parameters
  create_info.chroma_format = rocDecVideoChromaFormat_420;
  create_info.output_format = rocDecVideoSurfaceFormat_NV12;
  create_info.bit_depth_minus_8 = 0;
  create_info.num_output_surfaces = 1;
  CHECK(rocDecCreateDecoder(&dec_info.decoder, &create_info));
}

#if ENABLE_HOST_DECODE
int ROCDECAPI handle_video_sequence_host(void *user_data,
                                         RocdecVideoFormatHost *format_host) {
  decoder_info *p_dec_info = static_cast<decoder_info *>(user_data);
  RocdecVideoFormat *format = &format_host->video_format;
  RocdecReconfigureDecoderInfo reconfig_params = {};
  reconfig_params.width = format->coded_width;
  reconfig_params.height = format->coded_height;
  reconfig_params.num_decode_surfaces = 6;
  reconfig_params.target_width = format->coded_width;
  reconfig_params.target_height = format->coded_height;
  reconfig_params.display_rect.left = 0;
  reconfig_params.display_rect.right = static_cast<short>(format->coded_width);
  reconfig_params.display_rect.top = 0;
  reconfig_params.display_rect.bottom =
      static_cast<short>(format->coded_height);
  p_dec_info->surf_format = format_host->video_surface_format;
  p_dec_info->disp_rect.top = format->display_area.top;
  p_dec_info->disp_rect.bottom = format->display_area.bottom;
  p_dec_info->disp_rect.left = format->display_area.left;
  p_dec_info->disp_rect.right = format->display_area.right;
  CHECK(rocDecReconfigureDecoderHost(p_dec_info->decoder, &reconfig_params));
  p_dec_info->is_decoder_reconfigured = true;
  int bitdepth_minus_8 = format->bit_depth_luma_minus8;
  p_dec_info->coded_width = format->coded_width;
  p_dec_info->coded_height = format->coded_height;
  p_dec_info->bytes_per_pixel = bitdepth_minus_8 > 0 ? 2 : 1;
  std::ostringstream input_video_info_str;
  input_video_info_str.str("");
  input_video_info_str.clear();
  input_video_info_str << "Input Video Information" << std::endl
                       << "\tCodec        : " << format->codec << std::endl;
  if (format->frame_rate.numerator && format->frame_rate.denominator) {
    input_video_info_str << "\tFrame rate   : " << format->frame_rate.numerator
                         << "/" << format->frame_rate.denominator << " = "
                         << 1.0 * format->frame_rate.numerator /
                                format->frame_rate.denominator
                         << " fps" << std::endl;
  }
  input_video_info_str << "\tSequence     : "
                       << (format->progressive_sequence ? "Progressive"
                                                        : "Interlaced")
                       << std::endl
                       << "\tCoded size   : [" << format->coded_width << ", "
                       << format->coded_height << "]" << std::endl
                       << "\tDisplay area : [" << format->display_area.left
                       << ", " << format->display_area.top << ", "
                       << format->display_area.right << ", "
                       << format->display_area.bottom << "]" << std::endl
                       << "\tBit depth    : "
                       << format->bit_depth_luma_minus8 + 8;
  input_video_info_str << std::endl;
  std::cout << input_video_info_str.str();

  return 1;
}

int ROCDECAPI handle_picture_display_host(void *user_data,
                                          RocdecParserDispInfo *disp_info) {
  decoder_info *p_dec_info = static_cast<decoder_info *>(user_data);
  RocdecParserDispInfo *p_disp_info =
      static_cast<RocdecParserDispInfo *>(disp_info);
  RocdecProcParams params = {};
  params.progressive_frame = p_disp_info->progressive_frame;
  params.top_field_first = p_disp_info->top_field_first;
  void *frame_mem_ptr[3] = {nullptr};
  uint32_t pitch[3] = {0};
  CHECK(rocDecGetVideoFrameHost(p_dec_info->decoder, p_disp_info->picture_index,
                                frame_mem_ptr, pitch, &params));
  p_dec_info->mem_type = OUT_SURFACE_MEM_HOST;
  if (p_dec_info->dump_decoded_frames) {
    save_frame_to_file_host(p_dec_info, frame_mem_ptr, pitch);
  }

  return 1;
}

void create_decoder_host(decoder_info &dec_info) {
  // many of the decoder parameters are hardcoded below for just creating the
  // decoder. In the handlevideosequence callback, the decoder will get
  // reconfigured to the actual parameters in the sequence header
  RocDecoderHostCreateInfo create_info = {};
  create_info.codec_type = dec_info.rocdec_codec_id;
  create_info.num_decode_threads = 0; // default
  create_info.max_width = DEFAULT_WIDTH;
  create_info.max_height = DEFAULT_HEIGHT;
  create_info.width = DEFAULT_WIDTH;
  create_info.height = DEFAULT_HEIGHT;
  create_info.target_width = DEFAULT_WIDTH;
  create_info.target_height = DEFAULT_HEIGHT;
  create_info.display_rect.left = 0;
  create_info.display_rect.right = static_cast<short>(DEFAULT_WIDTH);
  create_info.display_rect.top = 0;
  create_info.display_rect.bottom = static_cast<short>(DEFAULT_HEIGHT);
  create_info.chroma_format = rocDecVideoChromaFormat_420;
  create_info.output_format = rocDecVideoSurfaceFormat_P016;
  create_info.bit_depth_minus_8 = 2;
  create_info.num_output_surfaces = 1;
  create_info.user_data = &dec_info;
  create_info.pfn_sequence_callback = handle_video_sequence_host;
  create_info.pfn_display_picture = handle_picture_display_host;
  CHECK(rocDecCreateDecoderHost(&dec_info.decoder, &create_info));
  dec_info.backend = DECODER_BACKEND_HOST;
}
#endif

int ROCDECAPI handle_video_sequence(void *user_data,
                                    RocdecVideoFormat *format) {
  decoder_info *p_dec_info = static_cast<decoder_info *>(user_data);
  RocdecReconfigureDecoderInfo reconfig_params = {};
  int bitdepth_minus_8 = format->bit_depth_luma_minus8;
  uint32_t target_width =
      (format->display_area.right - format->display_area.left + 1) & ~1;
  uint32_t target_height =
      (format->display_area.bottom - format->display_area.top + 1) & ~1;
  reconfig_params.width = format->coded_width;
  reconfig_params.height = format->coded_height;
  reconfig_params.bit_depth_minus_8 = bitdepth_minus_8;
  reconfig_params.num_decode_surfaces = format->min_num_decode_surfaces;
  reconfig_params.target_width = target_width;
  reconfig_params.target_height = target_height;
  reconfig_params.display_rect.left = format->display_area.left;
  reconfig_params.display_rect.right = format->display_area.right;
  reconfig_params.display_rect.top = format->display_area.top;
  reconfig_params.display_rect.bottom = format->display_area.bottom;
  CHECK(rocDecReconfigureDecoder(p_dec_info->decoder, &reconfig_params));
  p_dec_info->is_decoder_reconfigured = true;
  p_dec_info->disp_rect.top = format->display_area.top;
  p_dec_info->disp_rect.bottom = format->display_area.bottom;
  p_dec_info->disp_rect.left = format->display_area.left;
  p_dec_info->disp_rect.right = format->display_area.right;
  rocDecVideoChromaFormat video_chroma_format = format->chroma_format;
  if (video_chroma_format == rocDecVideoChromaFormat_420 ||
      rocDecVideoChromaFormat_Monochrome) {
    p_dec_info->surf_format = bitdepth_minus_8 ? rocDecVideoSurfaceFormat_P016
                                               : rocDecVideoSurfaceFormat_NV12;
  } else if (video_chroma_format == rocDecVideoChromaFormat_444) {
    p_dec_info->surf_format = bitdepth_minus_8
                                  ? rocDecVideoSurfaceFormat_YUV444_16Bit
                                  : rocDecVideoSurfaceFormat_YUV444;
  } else if (video_chroma_format == rocDecVideoChromaFormat_422) {
    p_dec_info->surf_format = bitdepth_minus_8
                                  ? rocDecVideoSurfaceFormat_YUV422_16Bit
                                  : rocDecVideoSurfaceFormat_YUV422;
  }
  p_dec_info->coded_width = format->coded_width;
  p_dec_info->coded_height = format->coded_height;
  p_dec_info->bytes_per_pixel = bitdepth_minus_8 > 0 ? 2 : 1;
  std::ostringstream input_video_info_str;
  input_video_info_str.str("");
  input_video_info_str.clear();
  input_video_info_str << "Input Video Information" << std::endl
                       << "\tCodec        : " << format->codec << std::endl;
  if (format->frame_rate.numerator && format->frame_rate.denominator) {
    input_video_info_str << "\tFrame rate   : " << format->frame_rate.numerator
                         << "/" << format->frame_rate.denominator << " = "
                         << 1.0 * format->frame_rate.numerator /
                                format->frame_rate.denominator
                         << " fps" << std::endl;
  }
  input_video_info_str << "\tSequence     : "
                       << (format->progressive_sequence ? "Progressive"
                                                        : "Interlaced")
                       << std::endl
                       << "\tCoded size   : [" << format->coded_width << ", "
                       << format->coded_height << "]" << std::endl
                       << "\tDisplay area : [" << format->display_area.left
                       << ", " << format->display_area.top << ", "
                       << format->display_area.right << ", "
                       << format->display_area.bottom << "]" << std::endl
                       << "\tBit depth    : "
                       << format->bit_depth_luma_minus8 + 8;
  input_video_info_str << std::endl;
  std::cout << input_video_info_str.str();
  return 1;
}

int ROCDECAPI handle_picture_decode(void *user_data, RocdecPicParams *params) {
  decoder_info *p_dec_info = static_cast<decoder_info *>(user_data);
  CHECK(rocDecDecodeFrame(p_dec_info->decoder, params));
  return 1;
}

int ROCDECAPI handle_picture_display(void *user_data,
                                     RocdecParserDispInfo *disp_info) {
  decoder_info *p_dec_info = static_cast<decoder_info *>(user_data);
  RocdecProcParams params = {};
  params.progressive_frame = disp_info->progressive_frame;
  params.top_field_first = disp_info->top_field_first;
  // get device memory pointer for decoded output surface
  void *dev_mem_ptr[3] = {0};
  uint32_t pitch[3] = {0};
  CHECK(rocDecGetVideoFrame(p_dec_info->decoder, disp_info->picture_index,
                            dev_mem_ptr, pitch, &params));

  if (p_dec_info->dump_decoded_frames) {
    save_frame_to_file(p_dec_info, dev_mem_ptr, pitch);
  }
  return 1;
}

void create_parser(decoder_info &dec_info) {
  RocdecParserParams params = {};
  params.codec_type = dec_info.rocdec_codec_id;
  params.max_num_decode_surfaces = 6;
  params.max_display_delay = 1; // min display delay of 1 is recommented to get
                                // optimal performance from hardware decoder
  params.user_data = &dec_info;
  params.pfn_sequence_callback = handle_video_sequence;
  params.pfn_decode_picture = handle_picture_decode;
  params.pfn_display_picture = handle_picture_display;
  CHECK(rocDecCreateVideoParser(&dec_info.parser, &params));
}

void decode_frames(decoder_info &dec_info,
                   const std::vector<std::vector<uint8_t>> &frames) {
  // gpu backend using VCN
  if (dec_info.backend == DECODER_BACKEND_DEVICE) {
    for (int i = 0; i < static_cast<int>(frames.size()); ++i) {
      RocdecSourceDataPacket packet = {};
      packet.payload_size = static_cast<uint32_t>(frames[i].size());
      packet.payload = frames[i].data();
      if (i == static_cast<int>(frames.size() - 1)) {
        packet.flags =
            ROCDEC_PKT_ENDOFPICTURE; // mark end_of_picture flag for last frame
      }
      CHECK(rocDecParseVideoData(dec_info.parser, &packet));
    }
  }
#if ENABLE_HOST_DECODE
  else if (dec_info.backend == DECODER_BACKEND_HOST) {
    for (int i = 0; i < static_cast<int>(frames.size()); ++i) {
      RocdecPicParamsHost pic_params = {};
      pic_params.bitstream_data_len = frames[i].size();
      pic_params.bitstream_data = frames[i].data();
      if (i == static_cast<int>(frames.size() - 1)) {
        pic_params.flags =
            ROCDEC_PKT_ENDOFPICTURE; // mark end_of_picture flag for last frame
      }
      CHECK(rocDecDecodeFrameHost(dec_info.decoder, &pic_params));
    }
  }
#endif
}

void destroy_decoder(decoder_info &dec_info) {
  if (dec_info.decoder == nullptr)
    return;
  if (dec_info.backend == DECODER_BACKEND_DEVICE) {
    CHECK(rocDecDestroyDecoder(dec_info.decoder));
  }
#if ENABLE_HOST_DECODE
  else if (dec_info.backend == DECODER_BACKEND_HOST) {
    CHECK(rocDecDestroyDecoderHost(dec_info.decoder));
  }
#endif
  dec_info.decoder = nullptr;
}

void destroy_parser(decoder_info &dec_info) {
  if (dec_info.backend == DECODER_BACKEND_DEVICE) {
    CHECK(rocDecDestroyVideoParser(dec_info.parser));
  }
}

// helper function for sort
std::string get_last_part(const std::string &str, char delimiter) {
  size_t pos = str.find_last_of(delimiter);
  if (pos == std::string::npos) {
    return str; // Delimiter not found, return the whole string
  }
  return str.substr(pos + 1);
}

// helper function for sort
int extract_number(const std::string &filename) {
  // Operate on basename only to avoid picking up digits from directory path
  auto sep = filename.find_last_of("/\\");
  std::string base =
      (sep == std::string::npos) ? filename : filename.substr(sep + 1);
  // Strip extension so digits in ".265" are not picked up.
  // Only treat a dot as an extension separator if it is not the leading
  // character (a leading dot marks a hidden file, not an extension).
  auto dot = base.find_last_of('.');
  if (dot != std::string::npos && dot != 0) {
    base = base.substr(0, dot);
  }
  // Find the last contiguous digit sequence in the stem
  std::string num_str;
  for (auto it = base.rbegin(); it != base.rend(); ++it) {
    if (std::isdigit(static_cast<unsigned char>(*it))) {
      num_str += *it;
    } else if (!num_str.empty()) {
      break;
    }
  }
  if (num_str.empty()) {
    return 0;
  }
  std::reverse(num_str.begin(), num_str.end());
  return std::stoi(num_str);
}

// helper function for sort
// Sort entries based on the numerical part of their filenames.
// Extract the number from the basename only: the full path may contain digits
// (e.g. a versioned install dir like /opt/rocm-10.1.0) that would otherwise
// collide every key and break decode ordering.
bool compare_filenames(const std::string &a, const std::string &b) {
  std::string name_a = get_last_part(a, '/');
  std::string name_b = get_last_part(b, '/');
  int num_a = extract_number(name_a);
  int num_b = extract_number(name_b);
  if (num_a != num_b) {
    return num_a < num_b;
  }
  return name_a < name_b; // Fallback to lexicographical comparison
}

int main(int argc, char **argv) {
  std::string input_file_path, output_file_path;
  int dump_output_frames = 0;
  int device_id = 0;
  decoder_backend backend = DECODER_BACKEND_DEVICE;
  int num_iterations = 1;
  std::vector<std::string> input_file_names;
  int codec_type = 0; // default for HEVC
  decoder_info dec_info;

  // Parse command-line arguments
  cli::Parser parser(argc, argv);
  parser.set_required<std::string>("i", "input", "Input File Path");
  parser.set_optional<std::string>(
      "o", "output", "", "Output File Path - dumps output if requested");
  parser.set_optional<int>(
      "d", "device", 0,
      "GPU device ID (0 for the first device, 1 for the second, etc.)");
  parser.set_optional<int>("b", "backend", 0,
                           "backend (0 for GPU, 1 CPU-FFMpeg)");
  parser.set_optional<int>(
      "c", "codec", 0,
      "codec (0 : HEVC, 1 : H264, 2: AV1, 3: VP9, 4: VP8, 5: JPEG)");
  parser.set_optional<int>("n", "iterations", 1,
                           "Number of iteration - specify the number of "
                           "iterations for performance evaluation");
  parser.run_and_exit_if_error();

  // Get parsed arguments
  input_file_path = parser.get<std::string>("i");
  output_file_path = parser.get<std::string>("o");
  device_id = parser.get<int>("d");
  backend = static_cast<decoder_backend>(parser.get<int>("b"));
  codec_type = parser.get<int>("c");
  num_iterations = parser.get<int>("n");

  if (!output_file_path.empty()) {
    dec_info.output_file_path = output_file_path;
    dump_output_frames = true;
  }

  bool b_sort_filenames = false;
  if (fs::is_directory(input_file_path)) {
    for (const auto &entry : fs::directory_iterator(input_file_path)) {
      if (fs::is_directory(entry.path())) {
        std::vector<std::string> file_names_sub_folder;
        for (const auto &sub_entry : fs::directory_iterator(entry.path())) {
          file_names_sub_folder.push_back(sub_entry.path().string());
        }
        std::sort(file_names_sub_folder.begin(), file_names_sub_folder.end(),
                  compare_filenames);
        input_file_names.insert(input_file_names.end(),
                                file_names_sub_folder.begin(),
                                file_names_sub_folder.end());
        file_names_sub_folder.clear();
      } else if (fs::is_regular_file(entry.path())) {
        b_sort_filenames = true;
        input_file_names.push_back(entry.path().string());
      } else {
        std::cout << "unknown file type in input folder: "
                  << entry.path().string() << '\n';
        continue;
      }
    }
    if (b_sort_filenames) {
      std::sort(input_file_names.begin(), input_file_names.end(),
                compare_filenames);
    }
  } else {
    input_file_names.push_back(input_file_path);
  }

  std::cout << "Read " << input_file_names.size() << " frames from disk."
            << std::endl;

  dec_info.rocdec_codec_id = codec_type_to_roc_dec_video_codec(codec_type);
  dec_info.dec_device_id = device_id;
  dec_info.mem_type =
      (!backend) ? OUT_SURFACE_MEM_DEV_INTERNAL : OUT_SURFACE_MEM_HOST;
  init();
  if (backend == DECODER_BACKEND_DEVICE) {
    create_parser(dec_info);
    create_decoder(dec_info);
  }
#if ENABLE_HOST_DECODE
  else {
    create_decoder_host(dec_info);
  }
#endif
  dec_info.dump_decoded_frames = dump_output_frames;
  auto input_frames = read_frames(input_file_names);
  if (input_frames.empty()) {
    std::cerr << "Error: No input frames were read!" << std::endl;
    return EXIT_FAILURE;
  }
  auto start = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < num_iterations; i++) {
    decode_frames(dec_info, input_frames);
  }
  auto end = std::chrono::high_resolution_clock::now();
  auto elapsed =
      std::chrono::duration_cast<std::chrono::microseconds>(end - start)
          .count();
  std::cout << "Decoding time: " << elapsed << " microseconds" << std::endl;
  destroy_decoder(dec_info);
  destroy_parser(dec_info);
  std::cout << "Success." << std::endl << std::endl << std::endl;
  return 0;
}
