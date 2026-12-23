#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later OR MIT
# Rebuilds the committed .spv files (glslang-tools and spirv-tools, 15.1).
set -e
cd "$(dirname "$0")"
for f in *.comp; do glslangValidator -V --target-env vulkan1.3 -o "${f%.comp}.spv" "$f" >/dev/null; done
for f in *.spvasm; do spirv-as --target-env vulkan1.3 -o "${f%.spvasm}.spv" "$f"; done
for f in *.spv; do spirv-val --target-env vulkan1.3 --scalar-block-layout "$f"; done
