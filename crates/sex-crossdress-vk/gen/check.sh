#!/usr/bin/env bash
# Proves the checked-in generated files against a Mesa source tree:
#   check.sh <mesa tree>     (needs src/vulkan/registry/vk.xml and include/vulkan there)
# 1. src/tables.rs, guest/vulkan_stubs.c and guest/vulkan_stubs.def are what the
#    generator writes from that tree's vk.xml;
# 2. every structure size and pointer offset the generator computed is what the C
#    compiler computes from the Vulkan headers, for Linux and for Windows x64.
set -euo pipefail
MESA="$1"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
mkdir -p "$T/src" "$T/guest" "$T/inc"
python3 gen/make_vk_thunks.py "$MESA/src/vulkan/registry/vk.xml" --report --rust "$T/src/tables.rs" --guest "$T/guest/vulkan_stubs.c" --layout-check "$T/layout.c" > "$T/report.txt"
# (Not piped into head: the generator dies on the closed pipe when it loses the race.)
head -3 "$T/report.txt"
for f in src/tables.rs guest/vulkan_stubs.c guest/vulkan_stubs.def; do
  cmp -s "$f" "$T/$f" || { echo "[vk.bridge.gen] FAILED $f is stale: run gen/make_vk_thunks.py (see README.md)"; exit 1; }
done
ln -s "$MESA/include/vulkan" "$T/inc/vulkan"
ln -s "$MESA/include/vk_video" "$T/inc/vk_video"
clang --target=x86_64-unknown-linux-gnu -fsyntax-only -isystem "$T/inc" "$T/layout.c"
clang --target=x86_64-pc-windows-msvc -ffreestanding -fsyntax-only -isystem "$T/inc" "$T/layout.c"
echo "[vk.bridge.gen] ok generated files fresh, $(grep -c _Static_assert "$T/layout.c") layout assertions hold for Linux and Windows x64"
