// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "example_utils.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

/// \brief The dispersion constant for the unit system used here.
///
/// With frequencies in MHz and arrival times in milliseconds, the dispersive
/// delay of a signal arriving at frequency \p f, relative to the reference
/// frequency, is `4.148808e6 * dm * (1/f^2 - 1/f_ref^2)` milliseconds.
constexpr float dispersion_constant = 4.148808e6f;

/// \brief Converts a delay in samples into an integer sample offset.
///
/// A channel whose delay moves it completely outside the time axis contributes
/// no samples to the output. Reporting such a delay as \p n_time makes the
/// usual bounds check reject every output position, and testing the range
/// before the conversion keeps the float-to-int narrowing well defined for any
/// time resolution or dispersion measure the command line accepts.
__host__ __device__ inline int delay_in_samples(float delay, int n_time) {
  if (!(delay > -static_cast<float>(n_time)) ||
      !(delay < static_cast<float>(n_time))) {
    return n_time;
  }
  return static_cast<int>(delay);
}

/// \brief Size of the dynamic spectrum and of the dispersion-measure grid.
struct problem_size {
  int n_freq; ///< Number of frequency channels.
  int n_time; ///< Number of time samples per channel.
  int n_dm;   ///< Number of dispersion measures to dedisperse at.
};

/// \brief Describes the input and output of the dedispersion example.
struct dedispersion_data {
  std::vector<float> data;        ///< Dynamic spectrum, shape (n_freq, n_time).
  std::vector<float> inv_freq_sq; ///< Per-channel `1 / f^2`.
  std::vector<float> dm;          ///< Dispersion measures.
  float inv_time_reso;            ///< `1 / time_reso`, with time_reso in ms.
  float inv_ref_freq_sq; ///< `1 / f_ref^2`, f_ref being the last channel.
};

/// \brief Performs incoherent dedispersion (delay-and-sum) for one output
/// element.
///
/// The datatype layout is row-major, i.e. `data[i * n_time + t]` holds the
/// value of frequency channel \p i at time \p t. For each dispersion measure
/// `dm[d]`, the channel-dependent delay is computed and the shifted channel is
/// accumulated into the output row. Samples shifted in from outside the time
/// axis are dropped, which is the usual convention in radio transient search:
/// the first and last samples of a dedispersed time series lose channels.
__global__ void dedisperse_kernel(const float *__restrict__ data,
                                  const float *__restrict__ inv_freq_sq,
                                  const float *__restrict__ dm,
                                  float *__restrict__ dedispersed,
                                  problem_size size, float inv_time_reso,
                                  float inv_ref_freq_sq) {
  const int time_idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int dm_idx = blockIdx.y;
  if (time_idx >= size.n_time || dm_idx >= size.n_dm) {
    return;
  }

  // Truncation towards zero, which is what the reference implementation does.
  float sum = 0.0f;
  const float current_dm = dm[dm_idx];
  for (int freq_idx = 0; freq_idx < size.n_freq; ++freq_idx) {
    const float delay = dispersion_constant * current_dm *
                        (inv_freq_sq[freq_idx] - inv_ref_freq_sq) *
                        inv_time_reso;
    const int shifted = time_idx + delay_in_samples(delay, size.n_time);
    if (shifted >= 0 && shifted < size.n_time) {
      sum += data[static_cast<size_t>(freq_idx) * size.n_time + shifted];
    }
  }
  dedispersed[static_cast<size_t>(dm_idx) * size.n_time + time_idx] = sum;
}

/// \brief Single-threaded reference implementation of the GPU kernel.
void dedisperse_cpu(dedispersion_data const &input,
                    std::vector<float> &dedispersed, problem_size size) {
  for (int dm_idx = 0; dm_idx < size.n_dm; ++dm_idx) {
    for (int time_idx = 0; time_idx < size.n_time; ++time_idx) {
      float sum = 0.0f;
      for (int freq_idx = 0; freq_idx < size.n_freq; ++freq_idx) {
        const float delay =
            dispersion_constant * input.dm[dm_idx] *
            (input.inv_freq_sq[freq_idx] - input.inv_ref_freq_sq) *
            input.inv_time_reso;
        const int shifted = time_idx + delay_in_samples(delay, size.n_time);
        if (shifted >= 0 && shifted < size.n_time) {
          sum +=
              input.data[static_cast<size_t>(freq_idx) * size.n_time + shifted];
        }
      }
      dedispersed[static_cast<size_t>(dm_idx) * size.n_time + time_idx] = sum;
    }
  }
}

/// \brief Fills the dynamic spectrum with a synthetic dispersed pulse.
///
/// A broadband impulse is planted at the reference frequency and delayed per
/// channel according to a chosen dispersion measure, so that dedispersing at
/// that measure yields a sharp peak in the last output row.
dedispersion_data generate_input(problem_size size, float time_reso,
                                 float planted_dm) {
  dedispersion_data input;
  input.data.assign(static_cast<size_t>(size.n_freq) * size.n_time, 0.05f);
  input.dm.resize(size.n_dm);
  input.inv_freq_sq.resize(size.n_freq);

  // Frequencies decrease from 1500 MHz to 1200 MHz, as in many FRB surveys.
  constexpr float top_freq = 1500.0f;
  constexpr float bandwidth = 300.0f;
  for (int freq_idx = 0; freq_idx < size.n_freq; ++freq_idx) {
    const float freq =
        top_freq - freq_idx * bandwidth / std::max(1, size.n_freq - 1);
    input.inv_freq_sq[freq_idx] = 1.0f / (freq * freq);
  }
  const float ref_freq =
      top_freq - (size.n_freq - 1) * bandwidth / std::max(1, size.n_freq - 1);
  input.inv_ref_freq_sq = 1.0f / (ref_freq * ref_freq);
  input.inv_time_reso = 1.0f / time_reso;

  for (int dm_idx = 0; dm_idx < size.n_dm; ++dm_idx) {
    input.dm[dm_idx] = planted_dm * (dm_idx + 1);
  }

  std::mt19937 generator(1234);
  std::normal_distribution<float> noise(0.0f, 0.02f);
  for (auto &sample : input.data) {
    sample += noise(generator);
  }

  // Plant the pulse: the reference frequency keeps its arrival time, lower
  // frequencies arrive later by the same reference-relative delay the kernel
  // undoes, so dedispersing at `planted_dm` lines the pulse up in one sample.
  const int pulse_time = size.n_time / 3;
  for (int freq_idx = 0; freq_idx < size.n_freq; ++freq_idx) {
    const float delay = dispersion_constant * planted_dm *
                        (input.inv_freq_sq[freq_idx] - input.inv_ref_freq_sq) *
                        input.inv_time_reso;
    const int arrival = pulse_time + delay_in_samples(delay, size.n_time);
    if (arrival >= 0 && arrival < size.n_time) {
      input.data[static_cast<size_t>(freq_idx) * size.n_time + arrival] += 1.0f;
    }
  }
  return input;
}

void print_usage(char const *program) {
  std::cout << "Usage: " << program << " [options]\n"
            << "  -f, --n-freq <value>     number of frequency channels "
               "(default: 1024)\n"
            << "  -t, --n-time <value>     number of time samples per channel "
               "(default: 4096)\n"
            << "  -d, --n-dm <value>       number of dispersion measures "
               "(default: 64)\n"
            << "  -r, --time-reso <value>  time resolution in milliseconds "
               "(default: 0.1)\n"
            << "  -h, --help               print this help message\n";
}

bool read_argument(int argc, char **argv, int &index, int &destination) {
  if (index + 1 >= argc) {
    return false;
  }
  destination = std::atoi(argv[++index]);
  return destination > 0;
}

bool read_argument(int argc, char **argv, int &index, float &destination) {
  if (index + 1 >= argc) {
    return false;
  }
  destination = std::strtof(argv[++index], nullptr);
  return std::isfinite(destination) && destination > 0.0f;
}

} // namespace

int main(int argc, char **argv) {
  problem_size size{1024, 4096, 64};
  float time_reso = 0.1f;

  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "-h" || argument == "--help") {
      print_usage(argv[0]);
      return EXIT_SUCCESS;
    } else if (argument == "-f" || argument == "--n-freq") {
      if (!read_argument(argc, argv, index, size.n_freq)) {
        std::cerr << "Invalid value for " << argument << '\n';
        return EXIT_FAILURE;
      }
    } else if (argument == "-t" || argument == "--n-time") {
      if (!read_argument(argc, argv, index, size.n_time)) {
        std::cerr << "Invalid value for " << argument << '\n';
        return EXIT_FAILURE;
      }
    } else if (argument == "-d" || argument == "--n-dm") {
      if (!read_argument(argc, argv, index, size.n_dm)) {
        std::cerr << "Invalid value for " << argument << '\n';
        return EXIT_FAILURE;
      }
    } else if (argument == "-r" || argument == "--time-reso") {
      if (!read_argument(argc, argv, index, time_reso)) {
        std::cerr << "Invalid value for " << argument << '\n';
        return EXIT_FAILURE;
      }
    } else {
      std::cerr << "Unknown argument: " << argument << '\n';
      print_usage(argv[0]);
      return EXIT_FAILURE;
    }
  }

  // A time resolution so small that its reciprocal overflows would turn the
  // reference channel's zero delay into 0 * infinity = NaN, so every trial
  // would sum to zero and both implementations would agree on that nonsense.
  // Reject it instead of reporting a vacuous match.
  if (!std::isfinite(1.0f / time_reso)) {
    std::cerr << "Invalid value for --time-reso: its reciprocal is not "
                 "representable in float\n";
    return EXIT_FAILURE;
  }

  constexpr float planted_dm = 100.0f;
  dedispersion_data input = generate_input(size, time_reso, planted_dm);
  const size_t n_output = static_cast<size_t>(size.n_dm) * size.n_time;

  std::vector<float> expected(n_output);
  dedisperse_cpu(input, expected, size);

  float *device_data = nullptr;
  float *device_inv_freq_sq = nullptr;
  float *device_dm = nullptr;
  float *device_dedispersed = nullptr;

  const size_t data_bytes = input.data.size() * sizeof(float);
  const size_t dedispersed_bytes = n_output * sizeof(float);

  HIP_CHECK(hipMalloc(&device_data, data_bytes));
  HIP_CHECK(
      hipMalloc(&device_inv_freq_sq, input.inv_freq_sq.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&device_dm, input.dm.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&device_dedispersed, dedispersed_bytes));

  HIP_CHECK(hipMemcpy(device_data, input.data.data(), data_bytes,
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(device_inv_freq_sq, input.inv_freq_sq.data(),
                      input.inv_freq_sq.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(device_dm, input.dm.data(),
                      input.dm.size() * sizeof(float), hipMemcpyHostToDevice));

  constexpr int block_size = 256;
  const dim3 grid_size((size.n_time + block_size - 1) / block_size, size.n_dm);
  constexpr int iterations = 20;

  // Warm-up run, excluded from the measurement.
  dedisperse_kernel<<<grid_size, block_size>>>(
      device_data, device_inv_freq_sq, device_dm, device_dedispersed, size,
      input.inv_time_reso, input.inv_ref_freq_sq);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipDeviceSynchronize());

  hipEvent_t start = nullptr;
  hipEvent_t stop = nullptr;
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));

  std::vector<float> timings(iterations);
  for (int iteration = 0; iteration < iterations; ++iteration) {
    HIP_CHECK(hipEventRecord(start));
    dedisperse_kernel<<<grid_size, block_size>>>(
        device_data, device_inv_freq_sq, device_dm, device_dedispersed, size,
        input.inv_time_reso, input.inv_ref_freq_sq);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipEventRecord(stop));
    HIP_CHECK(hipEventSynchronize(stop));
    HIP_CHECK(hipEventElapsedTime(&timings[iteration], start, stop));
  }
  std::sort(timings.begin(), timings.end());
  const float best_time = timings.front();

  std::vector<float> actual(n_output);
  HIP_CHECK(hipMemcpy(actual.data(), device_dedispersed, dedispersed_bytes,
                      hipMemcpyDeviceToHost));

  float max_error = 0.0f;
  for (size_t index = 0; index < n_output; ++index) {
    max_error = std::max(max_error, std::abs(actual[index] - expected[index]));
  }

  // The kernel skips the channels whose shift moves them outside the time
  // axis, so it reads fewer samples than the nominal size of the dynamic
  // spectrum. Count the samples that are actually read, per trial dispersion
  // measure and channel, to report the real bandwidth.
  const size_t nominal_reads =
      static_cast<size_t>(size.n_dm) * size.n_freq * size.n_time;
  size_t valid_reads = 0;
  for (int dm_idx = 0; dm_idx < size.n_dm; ++dm_idx) {
    for (int freq_idx = 0; freq_idx < size.n_freq; ++freq_idx) {
      const float delay =
          dispersion_constant * input.dm[dm_idx] *
          (input.inv_freq_sq[freq_idx] - input.inv_ref_freq_sq) *
          input.inv_time_reso;
      const int valid =
          size.n_time - std::abs(delay_in_samples(delay, size.n_time));
      if (valid > 0) {
        valid_reads += static_cast<size_t>(valid);
      }
    }
  }

  // The operator reads each in-range channel once per dispersion measure, so
  // the arithmetic intensity is below one element per byte: report the
  // effective read bandwidth next to the throughput.
  const size_t read_bytes = valid_reads * sizeof(float);
  double const elements =
      static_cast<double>(valid_reads) + static_cast<double>(n_output);
  double const microseconds = best_time * 1000.0;

  std::cout << "Dedispersing " << size.n_dm << " DMs over a " << size.n_freq
            << " x " << size.n_time << " dynamic spectrum\n";
  std::cout << "  kernel time:   " << best_time << " ms\n";
  std::cout << "  throughput:    " << elements / microseconds / 1e3
            << " Gelem/s\n";
  std::cout << "  read bandwidth " << read_bytes / (best_time * 1e-3) / 1e9
            << " GB/s (" << valid_reads << " of " << nominal_reads
            << " samples in range)\n";
  std::cout << "  write bandwidth "
            << dedispersed_bytes / (best_time * 1e-3) / 1e9 << " GB/s\n";
  std::cout << "  max error:     " << max_error
            << " (compared to the single-threaded reference)\n";

  HIP_CHECK(hipFree(device_data));
  HIP_CHECK(hipFree(device_inv_freq_sq));
  HIP_CHECK(hipFree(device_dm));
  HIP_CHECK(hipFree(device_dedispersed));
  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(stop));

  return max_error < 1e-3f ? EXIT_SUCCESS : EXIT_FAILURE;
}
