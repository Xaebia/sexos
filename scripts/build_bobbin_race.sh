#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Builds apps/bobbin-race for SexOS: Bobbin against Vulkan over the same scenes.
#   NVK_LIB_DIR=<checkout of fork branch vendor/nvk-lib-<commit>> scripts/build_bobbin_race.sh <out file>
set -euo pipefail
out=$(realpath -m "$1")
cd "$(dirname "$0")/.."
: "${NVK_LIB_DIR:?set NVK_LIB_DIR to a folder holding libvulkan_nouveau.a}"
src="$(python3 scripts/sex_std_source.py)"
target="${CARGO_TARGET_DIR:-$PWD/apps/bobbin-race/target}"
# The loader refuses code that holds WRPKRU/XRSTOR bytes at any offset; another layout
# moves a displacement that holds them by chance.
for seed in 0 1 2 3 4 5 6 7; do
  (cd apps/bobbin-race && SEX_LAYOUT_SEED=$seed __CARGO_TESTS_ONLY_SRC_ROOT="$src" CARGO_TARGET_DIR="$target" \
    RUSTFLAGS="-C relocation-model=pic -C link-arg=-pie" cargo build --release \
    -Z build-std=std,panic_abort -Z build-std-features=compiler-builtins-mem --target ../../x86_64-sex-std.json)
  llvm-objcopy --strip-all "$target/x86_64-sex-std/release/bobbin-race" "$out"
  if python3 scripts/key_bytes.py "$out"; then
    echo "bobbin-race: $(stat -c %s "$out") bytes, layout seed $seed"
    exit 0
  fi
done
echo "bobbin-race: no layout without refused bytes" >&2
exit 1
