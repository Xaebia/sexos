#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later OR MIT
# Rebuilds the committed .spv files (glslang-tools and spirv-tools, 15.1).
set -e
cd "$(dirname "$0")"
for f in *.comp; do glslangValidator -V --target-env vulkan1.3 -o "${f%.comp}.spv" "$f"; done
for s in vert frag; do for f in *.$s; do glslangValidator -V --target-env vulkan1.3 -o "${f%.$s}_$s.spv" "$f"; done; done
glslangValidator -V --target-env vulkan1.3 -o lib/rays.spv lib/rays.comp
glslangValidator -V --target-env vulkan1.3 -DCORES -o lib/rays_cores.spv lib/rays.comp
for f in *.spvasm; do spirv-as --target-env vulkan1.3 -o "${f%.spvasm}.spv" "$f"; done
for f in *.spv lib/*.spv; do
    # Its fence reaches the CPU (CrossDevice scope), which Vulkan has no word for.
    env=vulkan1.3; [ "$f" = requests.spv ] && env=spv1.6
    spirv-val --target-env $env --scalar-block-layout "$f"
done
