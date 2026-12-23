# rocDecode examples

## Summary

The examples in this subdirectory showcase the functionality of the [rocDecode](https://github.com/ROCm/rocDecode) library. rocDecode is AMD's high-performance video decode SDK for AMD GPUs, providing hardware-accelerated video decoding capabilities. The examples demonstrate various use cases including basic video decoding, batch processing, color space conversion, and performance optimization. The examples support the ROCm (AMD GPU) backend only  and can be built on Linux or Windows (using a [TheRock](https://github.com/ROCm/TheRock) build of ROCm).

## Prerequisites

### Linux

- [CMake](https://cmake.org/download/) (at least version 3.21) or GNU Make (available via the distribution's package manager)
- [ROCm](https://rocm.docs.amd.com/projects/HIP/en/latest/install/install.html) (at least version 6.0)
- [rocDecode](https://github.com/ROCm/rocDecode): `rocdecode` and `rocdecode-dev` packages available from [repo.radeon.com](https://repo.radeon.com/rocm/). The repository is added during the standard ROCm [install procedure](https://rocm.docs.amd.com/projects/HIP/en/latest/install/install.html)
- rocDecode shared utility sources and sample videos, installed under `${ROCM_PATH}/share/rocdecode/`. These are required to build the examples and to run their tests; examples missing them are skipped at configure time. They ship with a rocDecode tarball install or via the `amdrocm-decode-test` package, but are **not** included in the pip wheels.
- [FFmpeg](https://ffmpeg.org/about.html) development libraries:
  - On Ubuntu: `sudo apt install libavcodec-dev libavformat-dev libavutil-dev`
  - On RHEL/SLES: Install FFmpeg development packages manually or use the [rocDecode-setup.py](https://github.com/ROCm/rocDecode/blob/develop/rocDecode-setup.py) script

### Windows

- [CMake](https://cmake.org/download/) (at least version 3.21)
- A [TheRock](https://github.com/ROCm/TheRock) build of ROCm for Windows (see its [Windows support](https://github.com/ROCm/TheRock/blob/main/docs/development/windows_support.md) page for the toolchain requirements). It provides rocDecode, which decodes through the  VA-API on D3D12 (vaon12) backend, the rocDecode shared utility sources and sample videos under `%ROCM_PATH%\share\rocdecode\`, and libva under `%ROCM_PATH%\lib\rocm_sysdeps`. rocDecode is not part of the HIP SDK for Windows.
- [FFmpeg](https://ffmpeg.org/about.html) shared libraries with headers. Add `<path-to-ffmpeg>\bin` to `PATH` before configuring, because CMake locates FFmpeg by probing `PATH`, or pass `-DFFMPEG_ROOT=<path-to-ffmpeg>` to the configure step. Keep it on `PATH` when running.

The rocDecode examples are built with CMake on Windows; no Visual Studio project files are provided and they are not part of the Visual Studio solution.

## Building

### Linux

Ensure the dependencies are installed, or use the [provided Dockerfiles](../../Dockerfiles/) to build and run the examples in a containerized environment that has all prerequisites installed.

#### Using CMake

All examples in the `rocDecode` subdirectory can either be built by a single CMake project or be built independently.

- `$ cd Libraries/rocDecode`
- `$ cmake -S . -B build`
- `$ cmake --build build`

#### Using Make

All examples can be built by a single invocation to Make or be built independently.

- `$ cd Libraries/rocDecode`
- `$ make`

### On Windows

Set `ROCM_PATH` to the TheRock installation and keep it set at run time, because libva uses it to locate the VA-API driver. Then configure and build with CMake:

```bat
set ROCM_PATH=<path-to-TheRock-build>
set PATH=%ROCM_PATH%\bin;<path-to-ffmpeg>\bin;%PATH%
cd Libraries\rocDecode
cmake -S . -B build -DROCM_PATH=%ROCM_PATH%
cmake --build build --config Release
```
