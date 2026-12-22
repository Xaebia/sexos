#!/usr/bin/env bash
# Host gate for the W4 two-lane NVK v3 routing slice. Compile-only for the
# GPU paths; the real channel/fault/rebuild proof is the serialized x17 run.
set -euo pipefail
cd "$(dirname "$0")/.."
echo '[gate.gpu_multilane] host lib tests (lane selection + rc route)'
cargo test --offline -q -p sex-gpu-nv --lib
echo '[gate.gpu_multilane] sexgpu-nv x86_64-sex check (default single-lane)'
RUSTFLAGS='-Zunstable-options' cargo check -q -p sexgpu-nv --target x86_64-sex.json \
  -Z build-std=core,alloc,compiler_builtins -Z build-std-features=compiler-builtins-mem --offline
echo '[gate.gpu_multilane] sexgpu-nv x86_64-sex check (nvk-v3-multilane)'
RUSTFLAGS='-Zunstable-options' cargo check -q -p sexgpu-nv --target x86_64-sex.json \
  --features nvk-v3-multilane \
  -Z build-std=core,alloc,compiler_builtins -Z build-std-features=compiler-builtins-mem --offline
echo '[gate.gpu_multilane] sexgpu-nv x86_64-sex check (nvk-v3-multilane + lab reset)'
RUSTFLAGS='-Zunstable-options' cargo check -q -p sexgpu-nv --target x86_64-sex.json \
  --features nvk-v3-multilane,lab-nvk-fault-reset \
  -Z build-std=core,alloc,compiler_builtins -Z build-std-features=compiler-builtins-mem --offline
echo '[gate.gpu_multilane] PASS host+compile only; x17 dual-lane isolation unproven'
