# Dedispersion

## Description

This example demonstrates a GPU implementation of **incoherent dedispersion**, the
delay-and-sum operation at the heart of pulsar and fast radio burst (FRB) search
pipelines. It is a time-domain shift-and-accumulate over a two-dimensional
dynamic spectrum and is representative of a wider family of delay-and-sum
kernels, including beamforming and plane-wave time-domain imaging.

A radio signal travelling through the interstellar medium is dispersed: lower
frequencies arrive later than higher ones. For a dispersion measure `dm`, the
arrival-time delay of a channel at frequency `f`, relative to a reference
frequency `f_ref`, is

```math
\Delta t(f) = 4.148808 \cdot 10^{6} \cdot \mathrm{dm} \cdot \left( \frac{1}{f^{2}} - \frac{1}{f_\mathrm{ref}^{2}} \right)
```

with `f` in MHz and `\Delta t` in milliseconds. (The constant is `4.148808` with
`f` in GHz and `\Delta t` in ms; converting GHz to MHz multiplies it by `10^{6}`.)
Incoherent dedispersion shifts every frequency channel by its delay and sums the
channels, producing one time series per trial dispersion measure:

```math
y(d, t) = \sum_{i} x\left(i,\; t + \left\lfloor \Delta t(f_i) \right\rfloor\right)
```

Samples shifted in from outside the time axis are discarded, so the first and
last samples of a dedispersed series lose channels. This behaviour is
intentional and matches the reference implementation.

### Implementation notes

- The dynamic spectrum is stored row-major as `x[freq][time]`; one thread
  computes one output element and walks the frequency axis, so consecutive
  threads issue consecutive addresses for every channel.
- The reference frequency is the last channel of the input, and delays are
  truncated towards zero; both match the reference implementation, so results
  can be compared against existing dedispersion codes.
- The kernel is memory-bound: it reads the whole dynamic spectrum once per trial
  dispersion measure, so the reported `GB/s` is a more meaningful figure than
  the floating point throughput. The kernel deliberately stays scalar and
  readable: on a Radeon PRO W7900D it already reaches ~950 GB/s at the default
  problem size, while at much larger dispersion-measure counts (order 1000) a
  layout that loads a whole cache line per channel is measurably faster, since
  the shifts prevent wide aligned loads here.
- The time resolution is expressed in milliseconds; the value is a required
  argument of the host code, so the unit is explicit at the call site.

## Key APIs and Concepts

- The kernel (`dedisperse_kernel`) is launched in a 2-dimensional grid: the first
  dimension covers the time axis, one thread per output sample, and the second
  dimension is the trial dispersion measure, so every block of a row works on
  one DM and re-reads the same spectrum rows as its neighbours.

- Device memory is allocated with `hipMalloc` and released with `hipFree`. The
  dynamic spectrum, the per-channel `1/f^2` table, the DM grid and the output are
  separate allocations, which keeps the kernel interface flat and free of
  per-channel recomputation.

- `hipMemcpy` moves the spectrum and the DM-dependent tables from host to device
  (`hipMemcpyHostToDevice`) and the dedispersed series back
  (`hipMemcpyDeviceToHost`).

- `dedisperse_kernel<<<...>>>` queues the kernel on the default stream
  (`hipStreamDefault`), so launches execute in order. `hipGetLastError` reports
  whether a launch failed, and `hipDeviceSynchronize` waits for the work to
  complete before the result is copied back.

- `hipEventCreate`, `hipEventRecord`, `hipEventSynchronize`,
  `hipEventElapsedTime` and `hipEventDestroy` measure the kernel time: events are
  recorded before and after a launch, and the elapsed time is read in
  milliseconds. A warm-up launch is excluded from the measurement.

- `__global__` marks the kernel, `blockIdx` / `blockDim` / `threadIdx` give each
  thread its output element, and `__restrict__` on the pointer arguments tells
  the compiler the buffers do not alias.

## Demonstrated API Calls

### HIP runtime

#### Device symbols

- `blockIdx`
- `blockDim`
- `threadIdx`

#### Host symbols

- `__global__`
- `hipDeviceSynchronize`
- `hipEventCreate`
- `hipEventDestroy`
- `hipEventElapsedTime`
- `hipEventRecord`
- `hipEventSynchronize`
- `hipFree`
- `hipGetLastError`
- `hipMalloc`
- `hipMemcpy`
- `hipMemcpyDeviceToHost`
- `hipMemcpyHostToDevice`

## Prerequisites

### Linux

- [CMake](https://cmake.org/download/) (at least version 3.21) or GNU Make
- [ROCm](https://rocm.docs.amd.com/projects/HIP/en/latest/install/install.html) (at least version 6.x.x)

## Building and running

### Using CMake

```shell
cmake -S . -B build
cmake --build build
./build/applications_dedispersion
```

### Using Make

```shell
make
./applications_dedispersion
```

### Command line options

| Option | Description | Default |
| --- | --- | --- |
| `-f`, `--n-freq` | number of frequency channels | 1024 |
| `-t`, `--n-time` | number of time samples per channel | 4096 |
| `-d`, `--n-dm` | number of trial dispersion measures | 64 |
| `-r`, `--time-reso` | time resolution in milliseconds | 0.1 |

The example seeds a synthetic dispersed pulse into the dynamic spectrum,
dedisperses the spectrum on both the device and a single-threaded host
reference, and reports the largest deviation between the two. The process exits
with a non-zero status if the results differ.

### Example output

```text
Dedispersing 64 DMs over a 1024 x 4096 dynamic spectrum
  kernel time:   0.56 ms
  throughput:    478 Gelem/s
  read bandwidth 1912 GB/s
  max error:     0 (compared to the single-threaded reference)
```

Timings are taken as the best of 20 runs and vary with the GPU model and the
size of the problem. The reported bandwidth exceeds the DRAM peak of the card
because the 16 MB dynamic spectrum stays resident in cache.

## Further reading

- [Dedispersion (Wikipedia)](https://en.wikipedia.org/wiki/Dispersion_(optics))
- [SIGPROC: a pulsar signal-processing suite](https://sigproc.sourceforge.net/)
