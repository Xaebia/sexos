#!/usr/bin/env bash
# Host gate for the W3 owned GPU-lane slice. The x17/GPU paths are compile-
# checked for the SexOS target; actual RPC teardown order is an x17 proof.
set -euo pipefail
cd "$(dirname "$0")/.."
echo '[gate.gpu_lane_gen] host lib tests (includes USERD key release/re-reserve)'
cargo test --offline -q -p sex-gpu-nv --lib
echo '[gate.gpu_lane_gen] sexgpu-nv x86_64-sex check (default)'
RUSTFLAGS='-Zunstable-options' cargo check -q -p sexgpu-nv --target x86_64-sex.json \
  -Z build-std=core,alloc,compiler_builtins -Z build-std-features=compiler-builtins-mem --offline
echo '[gate.gpu_lane_gen] sexgpu-nv x86_64-sex check (lab fault path + rebuild trigger)'
RUSTFLAGS='-Zunstable-options' cargo check -q -p sexgpu-nv --target x86_64-sex.json \
  --features lab-nvk-fault-reset \
  -Z build-std=core,alloc,compiler_builtins -Z build-std-features=compiler-builtins-mem --offline
echo '[gate.gpu_lane_gen] PASS host+compile only; x17 teardown/rebuild unproven'
