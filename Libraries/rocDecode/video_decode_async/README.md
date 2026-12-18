# rocDecode Asynchronous Decode

## Description

This example decodes a video stream with a producer thread and a consumer thread, and exists to compare ways of handing decoded frames from the decoder's display callback to another thread. The producer (the main thread) demuxes the stream with the FFMPEG demuxer, parses it, and submits pictures to the decoder; its display callback hands each decoded frame to the consumer through a bounded queue. The consumer hashes the frames in display order. The example uses the rocDecode parser and decoder APIs directly rather than the `RocVideoDecoder` utility class, because the designs under test differ exactly in the display callback that the utility hides.

How a frame is handed over is set by the display policy:

- `sync-copy` (default): the display callback gets the frame with `rocDecGetVideoFrame`, copies it into a buffer owned by the example and waits for the copy before queuing the buffer. This is safe, because the decoder may reuse the decoded surface as soon as the display callback returns.
- `no-copy`: the display callback queues the pointer returned by `rocDecGetVideoFrame` without copying, and the consumer reads it later. That pointer is an _alias_ of the decoded surface: a second reference to the same memory, not a copy. This policy is intentionally unsafe. By the time the consumer reads the frame, the parser might have reused the surface for another picture, so the output does not match the reference MD5. It serves as a control that shows a test can detect this reuse.

The consumer workload sets how long each frame is held before it is hashed. `lag:<L>` handles frame n only after frame n+L has been displayed, which holds frames for a fixed number of pictures; `hold:<min>-<max>` waits a random time instead.

## Application Flow

1. Parse command-line arguments for the input file, device ID, display policy, consumer workload, queue depth and MD5 options.
2. Open the input file with the FFMPEG demuxer and check that the GPU supports the stream's codec; exit with the skip code 77 if it does not.
3. Create the rocDecode video parser with the sequence, decode and display callbacks.
4. Start the consumer thread.
5. Producer loop: demux a packet and pass it to `rocDecParseVideoData`:
   - The sequence callback queries the decode capabilities, creates (or reconfigures) the decoder and, for `sync-copy`, allocates the buffer pool.
   - The decode callback submits the picture with `rocDecDecodeFrame`.
   - The display callback maps the frame with `rocDecGetVideoFrame` and hands it to the consumer, copying it first under `sync-copy`.
6. Consumer loop: wait as the workload asks, copy `no-copy` frames, copy each frame to the host and update the MD5 digest.
7. Drain the queue, join the consumer, destroy the parser and decoder and free the buffer pool.
8. Print the frame counts, the decode and end-to-end FPS and the time the producer spent in the display callback. With `-md5_check`, compare the digest to the reference and set the exit code accordingly (`-expect_mismatch` inverts it).

## Key APIs and Concepts

- **Producer-consumer queue**: a `std::deque` guarded by a mutex and a condition variable carries frames from the display callback to the consumer. The queue depth bounds how far the producer can run ahead; a full queue applies back-pressure to the decoder.
- **Display policies**: `sync-copy` copies the mapped frame into a pool buffer with `hipMemcpy2DAsync` and waits on the producer's stream before queuing it; `no-copy` queues the surface pointers themselves. The decoder owns the surfaces, so only `sync-copy` is correct; `no-copy` is kept as the control that demonstrates the corruption a test must catch.
- **Reconfigure handling**: on a new sequence header the producer drains the queue first, because a reconfigure unmaps the surfaces that queued `no-copy` frames point into, then resizes the buffer pool and reconfigures the decoder when it needs new surfaces.
- **MD5 verification**: the digest is computed the same way as `video_decode -md5` in its default output mode, so `-md5_check` can compare against the same reference files. MD5 hashing supports only 4:2:0 streams.

## Running the no-copy control

The commands below use the test clip and reference MD5 installed with rocDecode:

```shell
V=$ROCM_PATH/share/rocdecode/video
M=$ROCM_PATH/share/rocdecode/md5
```

A plain `no-copy` run, where the consumer reads each frame as soon as it is dequeued:

```shell
./rocdecode_video_decode_async -i $V/AMD_driving_virtual_20-H265.mp4 -p no-copy -md5_check $M/AMD_driving_virtual_20-H265_yuv420.md5
```

This prints `MD5 digest does not match the reference MD5 digest` and exits with 1. Even with no hold, the decoder has already reused many of the surfaces by the time the consumer reads them; a smaller queue (`-q 1`) reduces the damage but does not prevent it.

The following command runs the control the same way as the `rocdecode_video_decode_async-no-copy-control` CTest. Each frame is held until 8 more frames have been displayed (`-w lag:8`). Because this is a fixed number of pictures, the result does not depend on timing. The `-dd 0` option makes the decoder reuse surfaces as soon as possible:

```shell
./rocdecode_video_decode_async -i $V/AMD_driving_virtual_20-H265.mp4 -p no-copy -w lag:8 -dd 0 \
    -md5_check $M/AMD_driving_virtual_20-H265_yuv420.md5 -expect_mismatch
```

This prints `-expect_mismatch: PASSED, the mismatch was detected` and exits with 0.

To see which frames were affected, write one MD5 per frame (`<frame index> <md5>` per line) for both policies and compare them:

```shell
./rocdecode_video_decode_async -i $V/AMD_driving_virtual_20-H265.mp4 -p sync-copy -md5_frames sync.txt
./rocdecode_video_decode_async -i $V/AMD_driving_virtual_20-H265.mp4 -p no-copy -w lag:8 -dd 0 -md5_frames nocopy.txt
paste -d' ' sync.txt nocopy.txt | awk '$2 != $4 {n++} END {print n + 0 " frames differ"}'
```

With `lag:8` nearly every frame differs. The last few frames match, because they are released at the end of the stream before any further decode can reuse their surfaces.

## Command-line options

```shell
./rocdecode_video_decode_async -i <input video file [required]>
                               -d <GPU device ID - 0:device 0 / 1:device 1/ ... [optional - default:0]>
                               -p <display policy: sync-copy | no-copy [optional - default: sync-copy]>
                               -w <consumer workload: md5 | lag:<L> (L 1-255) | hold:<min>-<max> [optional - default: md5]>
                               -dd <display delay passed to the parser [optional - default: 1]>
                               -ds <max number of decode surfaces passed to the parser [optional - default: 1, the parser decides]>
                               -q <queue depth between producer and consumer, 1-256 [optional - default: 4, raised to L+1 for lag:<L>]>
                               -md5 <generate MD5 message digest on the output frames [optional]>
                               -md5_check MD5_File_Path <generate MD5 message digest and compare to the reference MD5 string in a file [optional]>
                               -md5_frames File_Path <write one MD5 digest per output frame [optional]>
                               -expect_mismatch <succeed only if the -md5_check digest does NOT match; for control runs [optional]>
```

## Demonstrated API Calls

### rocDecode APIs

- `rocDecGetDecoderCaps`
- `rocDecCreateVideoParser`
- `rocDecParseVideoData`
- `rocDecDestroyVideoParser`
- `rocDecCreateDecoder`
- `rocDecReconfigureDecoder`
- `rocDecDecodeFrame`
- `rocDecGetVideoFrame`
- `rocDecDestroyDecoder`
- `rocDecGetErrorName`

### HIP Runtime APIs

- `hipSetDevice`
- `hipStreamCreate`
- `hipStreamSynchronize`
- `hipStreamDestroy`
- `hipMalloc`
- `hipFree`
- `hipMemcpy2DAsync`
- `hipMemcpyAsync`
- `hipGetErrorName`

### FFMPEG APIs

- `avformat_open_input`
- `avformat_find_stream_info`
- `av_find_best_stream`
- `av_read_frame`
- `av_packet_unref`
- `avformat_close_input`

### C++ Standard Library (Threading)

- `std::thread`
- `std::mutex`
- `std::condition_variable`
- `std::deque`

### Data Types and Enums

- `RocdecVideoParser`
- `RocdecParserParams`
- `RocdecVideoFormat`
- `RocdecVideoFormatEx`
- `RocdecPicParams`
- `RocdecParserDispInfo`
- `RocdecProcParams`
- `RocdecSourceDataPacket`
- `rocDecDecoderHandle`
- `RocDecoderCreateInfo`
- `RocdecReconfigureDecoderInfo`
- `RocdecDecodeCaps`
- `rocDecVideoCodec`
- `rocDecVideoChromaFormat`
- `rocDecVideoSurfaceFormat`
