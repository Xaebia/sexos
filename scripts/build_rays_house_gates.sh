#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Builds rays-house-gates: fp-engine Rays House renderer + its gates as a SexOS program (wgpu over
# NVK). Needs the NVK driver archive: NVK_LIB_DIR=<checkout of fork branch
# vendor/nvk-lib-<commit>> (holds libvulkan_nouveau.a). Its own workspace (apps/rays-house-gates).
# Output: apps/rays-house-gates/target/x86_64-sex-std/release/rays-house-gates
set -euo pipefail
cd "$(dirname "$0")/.."
: "${NVK_LIB_DIR:?set NVK_LIB_DIR to a folder holding libvulkan_nouveau.a}"
src="$(python3 scripts/sex_std_source.py)"
bin=apps/rays-house-gates/target/x86_64-sex-std/release/rays-house-gates
# The loader refuses code holding WRPKRU/XRSTOR bytes (scripts/key_bytes.py): link again with
# the sections in another order (SEX_LAYOUT_SEED, read by build.rs) until none are left.
build() {
  (cd apps/rays-house-gates && SEX_LAYOUT_SEED="$1" NVK_LIB_DIR="$NVK_LIB_DIR" __CARGO_TESTS_ONLY_SRC_ROOT="$src" \
    RUSTFLAGS="-C relocation-model=pic -C link-arg=-pie" cargo build --release \
    -Z build-std=std,panic_abort -Z build-std-features=compiler-builtins-mem \
    --target ../../x86_64-sex-std.json)
}
seed=0
build "$seed"
while ! python3 scripts/key_bytes.py "$bin"; do
  seed=$((seed + 1)); [[ $seed -le 64 ]] || { echo "no clean layout found" >&2; exit 1; }
  echo "[rays-house-gates] linking again with SEX_LAYOUT_SEED=$seed"
  build "$seed"
done
size=$(stat -c %s "$bin")
[[ $size -le 33554432 ]] || { echo "rays-house-gates is $size bytes, over the 32 MiB program image" >&2; exit 1; }
ls -la "$bin"
