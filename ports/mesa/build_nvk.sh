#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Build the whole NVK driver for SexOS as a static archive, in the build tree
# the pilot script configured (ports/mesa-nvk/mesa-port/pilot.sh).
#   build_nvk.sh <pilot output dir>
set -uo pipefail
out=$(cd "$1" && pwd)
# Same libclang and arguments as the pilot: Meson hands bindgen the Rust target file.
source "$out/bindgen-env"
ninja -C "$out/mesa-build" -k 0 -j "${JOBS:-4}" src/nouveau/vulkan/libnvk.a src/nouveau/vulkan/libvulkan_sexos.a \
    > "$out/nvk-full.log" 2>&1
status=$?
if [[ $status -ne 0 ]]; then
    echo "NVK for SexOS did not build. Failed steps and first errors:"
    grep -E "^FAILED: " "$out/nvk-full.log" | sort -u | head -100
    grep -E "(fatal )?error[:\[]" "$out/nvk-full.log" | sed "s|$out/||g" | sort | uniq -c | sort -rn | head -150
    exit $status
fi
ls -l "$out/mesa-build/src/nouveau/vulkan/libnvk.a" "$out/mesa-build/src/nouveau/vulkan/libvulkan_sexos.a"
echo "NVK for SexOS built: $(ar t "$out/mesa-build/src/nouveau/vulkan/libnvk.a" | wc -l) objects in libnvk.a"

# Link it into SexOS programs: the link check (no GPU service), the device
# check (Stage N1: real GPU service client + vkCreateDevice), and the compute
# check (Stage N2: live SPIR-V -> NAK SM86 -> vkCmdDispatch). Until the program
# runtime has everything Mesa needs, this lists what is missing (for the shared
# C/C++ toolchain work) and does not fail the build; set NVK_LINK_REQUIRED=1
# once the list is empty.
if ninja -C "$out/mesa-build" -k 0 -j "${JOBS:-4}" src/nouveau/vulkan/nvk_sexos_link_check \
    src/nouveau/vulkan/nvk_sexos_device_check src/nouveau/vulkan/nvk_sexos_compute_check \
    src/nouveau/vulkan/nvk_sexos_draw_check src/nouveau/vulkan/nvk_sexos_window_check \
    src/nouveau/vulkan/nvk_sexos_scene_check src/nouveau/vulkan/nvk_sexos_swapchain_check \
    src/nouveau/vulkan/nvk_sexos_rayquery_check src/nouveau/vulkan/nvk_sexos_rtpipe_check \
    src/nouveau/vulkan/nvk_sexos_ttu_check src/nouveau/vulkan/nvk_sexos_speed_check \
    src/nouveau/vulkan/nvk_sexos_late_check src/nouveau/vulkan/nvk_sexos_scratch_check > "$out/nvk-link.log" 2>&1; then
    echo "NVK for SexOS links into programs:"
    ls -l "$out/mesa-build/src/nouveau/vulkan/nvk_sexos_link_check" \
          "$out/mesa-build/src/nouveau/vulkan/nvk_sexos_device_check" \
          "$out/mesa-build/src/nouveau/vulkan/nvk_sexos_compute_check" \
          "$out/mesa-build/src/nouveau/vulkan/nvk_sexos_draw_check" \
          "$out/mesa-build/src/nouveau/vulkan/nvk_sexos_window_check" \
          "$out/mesa-build/src/nouveau/vulkan/nvk_sexos_scene_check" \
          "$out/mesa-build/src/nouveau/vulkan/nvk_sexos_swapchain_check" \
          "$out/mesa-build/src/nouveau/vulkan/nvk_sexos_rayquery_check" \
          "$out/mesa-build/src/nouveau/vulkan/nvk_sexos_rtpipe_check" \
          "$out/mesa-build/src/nouveau/vulkan/nvk_sexos_ttu_check" \
          "$out/mesa-build/src/nouveau/vulkan/nvk_sexos_speed_check" \
          "$out/mesa-build/src/nouveau/vulkan/nvk_sexos_late_check" \
          "$out/mesa-build/src/nouveau/vulkan/nvk_sexos_scratch_check"
    # The program loader refuses code holding WRPKRU/XRSTOR bytes
    # (scripts/key_bytes.py). A call displacement can make them by chance, so
    # relink any program that has them with lld's section shuffle until clean.
    repo=$(cd "$(dirname "$0")/../.." && pwd)
    for prog in "$out"/mesa-build/src/nouveau/vulkan/nvk_sexos_*_check; do
        seed=0
        while ! python3 "$repo/scripts/key_bytes.py" "$prog"; do
            seed=$((seed + 1))
            if [[ $seed -gt 24 ]]; then
                echo "no clean layout for $(basename "$prog")" >&2
                exit 1
            fi
            target=${prog#"$out/mesa-build/"}
            cmd=$(ninja -C "$out/mesa-build" -t commands "$target" | tail -1)
            (cd "$out/mesa-build" && eval "$cmd -Wl,--shuffle-sections='*=$seed'") || exit 1
            echo "relinked $(basename "$prog") with section shuffle seed $seed"
        done
    done
else
    grep -oE "undefined symbol: .*" "$out/nvk-link.log" | sed 's/undefined symbol: //' | sort -u > "$out/nvk-link-missing.log"
    echo "NVK for SexOS does not link yet: $(wc -l < "$out/nvk-link-missing.log") symbols missing from the program runtime"
    cat "$out/nvk-link-missing.log"
    grep -E "error:" "$out/nvk-link.log" | grep -v "undefined symbol" | head -40
    [[ -z ${NVK_LINK_REQUIRED:-} ]] || exit 1
fi
