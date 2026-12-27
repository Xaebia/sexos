#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Builds rays-house-rq: the first wgpu program for SexOS (Rays House ray-query check over
# NVK). Needs the NVK driver archive: NVK_LIB_DIR=<checkout of fork branch
# vendor/nvk-lib-<commit>> (holds libvulkan_nouveau.a). Its own workspace (apps/rays-house-rq).
# Output: apps/rays-house-rq/target/x86_64-sex-std/release/rays-house-rq
set -euo pipefail
cd "$(dirname "$0")/.."
: "${NVK_LIB_DIR:?set NVK_LIB_DIR to a folder holding libvulkan_nouveau.a}"
src="$(python3 scripts/sex_std_source.py)"
bin=apps/rays-house-rq/target/x86_64-sex-std/release/rays-house-rq
(cd apps/rays-house-rq && NVK_LIB_DIR="$NVK_LIB_DIR" __CARGO_TESTS_ONLY_SRC_ROOT="$src" \
  RUSTFLAGS="-C relocation-model=pic -C link-arg=-pie" cargo build --release \
  -Z build-std=std,panic_abort -Z build-std-features=compiler-builtins-mem \
  --target ../../x86_64-sex-std.json)
python3 scripts/key_bytes.py "$bin"
size=$(stat -c %s "$bin")
[[ $size -le 33554432 ]] || { echo "rays-house-rq is $size bytes, over the 32 MiB program image" >&2; exit 1; }
ls -la "$bin"
