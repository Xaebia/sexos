#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Build the whole NVK driver for SexOS as a static archive, in the build tree
# the pilot script configured (ports/mesa-nvk/mesa-port/pilot.sh).
#   build_nvk.sh <pilot output dir>
set -uo pipefail
out=$(cd "$1" && pwd)
ninja -C "$out/mesa-build" -k 0 -j "${JOBS:-4}" src/nouveau/vulkan/libnvk.a src/vulkan/wsi/libvulkan_wsi.a \
    > "$out/nvk-full.log" 2>&1
status=$?
if [[ $status -ne 0 ]]; then
    echo "NVK for SexOS did not build. Failed steps and first errors:"
    grep -E "^FAILED: " "$out/nvk-full.log" | sort -u | head -100
    grep -E "(fatal )?error[:\[]" "$out/nvk-full.log" | sed "s|$out/||g" | sort | uniq -c | sort -rn | head -150
    exit $status
fi
ls -l "$out/mesa-build/src/nouveau/vulkan/libnvk.a" "$out/mesa-build/src/vulkan/wsi/libvulkan_wsi.a"
echo "NVK for SexOS built: $(ar t "$out/mesa-build/src/nouveau/vulkan/libnvk.a" | wc -l) objects in libnvk.a"
