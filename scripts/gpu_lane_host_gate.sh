#!/usr/bin/env bash
# GPU program lanes: host tests, then the driver with one lane, two lanes and the
# standalone diagnostic. The teardown and rebuild themselves are an x17 proof.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo test --offline -q -p sex-gpu-nv --lib
for features in '' nvk-v3-multilane diagnostic-nvk-program-channels,nvk-program-service; do
  RUSTFLAGS='-Zunstable-options' cargo check -q -p sexgpu-nv --target x86_64-sex.json --features "$features" \
    -Z build-std=core,alloc,compiler_builtins -Z build-std-features=compiler-builtins-mem --offline
done
echo '[gate.gpu_lane] PASS host and compile only'
