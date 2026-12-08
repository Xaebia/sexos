# Video decode on several cores, AVX-512 in FFmpeg (4K60 AV1/VP9/HEVC)

Mega wave lane L25, stage 1. Every video decode through sex-media's bridge
(Qupid, Kaleidoscope's `<video>` and Media Source, Splicy, thumbnails) used one
core, so 4K60 could not play in real time. Now:

- `bridge.c` `video_threads()`: a video stream gets about 1.5 workers per
  1080p30 of pixel rate (width x height x fps), at most cores - 1 and at most 16.
  Up to 1080p30 it stays at one thread, as before (the MSE sound-gap reason).
  A Media Source stream with no known rate counts as 60 fps from 1440p up.
  Sound decoders and the WebRTC/WebCodecs frame decoders stay at one thread.
- Turning pictures into pixels uses the same workers (swscale slice threads via
  `sws_scale_frame`, writing straight into the caller's buffer). One thread keeps
  the old `sws_scale` path.
- `build_ffmpeg.sh`: `--enable-pthreads` (FFmpeg's frame and slice threads for VP9,
  HEVC, H.264 on sex-libc's pthreads), AVX-512 and AVX-512 ICL asm on (runtime
  detected; the x17's i7-11800H has it; the kernel saves ZMM state), `HAVE_SYSCONF`
  on so `av_cpu_count()` sees the cores, `pthread_setname_np` off. No refused key
  bytes in the new asm.
- dav1d stays: it already carries AVX2 and AVX-512 asm; rav1d uses the same asm and
  runs a little slower, so porting it would not speed anything up.
- Host bench: `scripts/video_decode_host_bench.sh [CPUS]` (4-vCPU cloud box, 2 s
  4K60 clips, CPUS=1 vs 4 workers): AV1 25 Mbit/s 39 -> 120 fps, VP9 36 -> 89 fps,
  HEVC 29 -> 72 fps. Pixels identical (same sums) with one or several threads.
- x17 proof pending: 4K60 YouTube-like clips in Qupid and Kaleidoscope.
