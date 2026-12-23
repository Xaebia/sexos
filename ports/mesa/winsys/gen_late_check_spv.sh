#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Compiles the late check's shaders into sexos_nvk_late_check_spv.h.
set -euo pipefail
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
out=sexos_nvk_late_check_spv.h
{
    echo "/* SPDX-License-Identifier: MIT */"
    echo "/* Made by gen_late_check_spv.sh from sexos_nvk_late_check.{comp,vert,frag}. */"
    for stage in comp vert frag; do
        glslangValidator -V --target-env vulkan1.0 -Os "sexos_nvk_late_check.$stage" -o "$work/$stage.spv" >&2
        echo "static const uint32_t late_${stage}_spv[] = {"
        od -An -v -tx4 -w24 "$work/$stage.spv" | sed 's/ \([0-9a-f]\{8\}\)/ 0x\1u,/g; s/^/   /'
        echo "};"
    done
} > "$out"
