#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Builds crossdress-vk for SexOS with Mesa NVK linked in and the Windows triangle
# program built in.
#   build.sh <dir with libvulkan_nouveau.a> <Vulkan include dir> <out file>
# Needs clang, lld-link and the repository's Rust toolchain.
set -euo pipefail
lib=$(realpath "$1"); include=$(realpath "$2"); out=$3
here=$(cd "$(dirname "$0")" && pwd); root=$(cd "$here/../.." && pwd)
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
bash "$root/crates/sex-crossdress-vk/guest/test/build.sh" "$work/vk_triangle.exe" "$include"
bin="$here/target/x86_64-sex-std/release/crossdress-vk"
# The loader refuses code that holds WRPKRU/XRSTOR bytes at any offset; another
# layout moves a displacement that holds them by chance.
for seed in 0 1 2 3 4 5 6 7; do
  (cd "$here" && SEX_LAYOUT_SEED=$seed CROSSDRESS_VK_TRIANGLE="$work/vk_triangle.exe" SEXOS_NVK_LIB_DIR="$lib" \
    cargo build --release --features nvk --target "$root/x86_64-sex-std.json" \
      -Zbuild-std=std,panic_abort -Zbuild-std-features=compiler-builtins-mem)
  if python3 "$root/scripts/key_bytes.py" "$bin"; then
    mkdir -p "$(dirname "$out")"; cp "$bin" "$out"
    echo "crossdress-vk: $(stat -c %s "$out") bytes, layout seed $seed"
    exit 0
  fi
done
echo "crossdress-vk: no layout without refused bytes" >&2
exit 1
