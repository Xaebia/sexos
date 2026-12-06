#!/usr/bin/env bash
# Host bench for video decode speed (sex-media's bridge, with the host's FFmpeg).
# Makes 2-second 4K60 clips (AV1 ~25 Mbit/s like YouTube, VP9, HEVC) and decodes each
# into 4K pixels with one core, then with CPUS cores. Same picture sums = same pixels.
# Needs: clang, ffmpeg with libsvtav1/libvpx/libx265, libav*-dev (pkg-config).
# Usage: scripts/video_decode_host_bench.sh [CPUS]   (default: this machine's cores)
set -euo pipefail
cd "$(dirname "$0")/.."
CPUS=${1:-$(nproc)}
W=target/video-bench; mkdir -p "$W"
clang -O2 crates/sex-media/bench/host_decode.c -o "$W/host_decode" \
  $(pkg-config --cflags --libs libavformat libavcodec libswscale libswresample libavutil)
SRC="testsrc2=s=3840x2160:r=60:d=2,noise=alls=12:allf=t"
enc() { [[ -f $W/$1 ]] || ffmpeg -hide_banner -loglevel error -y -f lavfi -i "$SRC" "${@:2}" "$W/$1"; }
enc av1.mkv -c:v libsvtav1 -preset 10 -b:v 25M -pix_fmt yuv420p -svtav1-params tile-columns=2
enc vp9.webm -c:v libvpx-vp9 -deadline realtime -cpu-used 8 -b:v 20M -tile-columns 2 -row-mt 1
enc hevc.mp4 -c:v libx265 -preset ultrafast -b:v 20M -x265-params log-level=error
for f in av1.mkv vp9.webm hevc.mp4; do
  CPUS=1 "$W/host_decode" "$W/$f" 3840 2160
  CPUS=$CPUS "$W/host_decode" "$W/$f" 3840 2160
done
