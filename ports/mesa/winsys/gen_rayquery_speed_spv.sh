#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Compiles the ray check's speed shader into sexos_nvk_rayquery_speed_spv.h.
set -euo pipefail
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
out=sexos_nvk_rayquery_speed_spv.h
{
    echo "/* SPDX-License-Identifier: MIT */"
    echo "/* Made by gen_rayquery_speed_spv.sh from sexos_nvk_rayquery_speed.comp. */"
    echo "#pragma once"
    echo "#include <stdint.h>"
    glslangValidator -V --target-env vulkan1.2 -Os sexos_nvk_rayquery_speed.comp -o "$work/speed.spv" >&2
    echo "static const uint32_t rq_speed_spv[] = {"
    od -An -v -tx4 -w24 "$work/speed.spv" | sed 's/ \([0-9a-f]\{8\}\)/ 0x\1u,/g; s/^/   /'
    echo "};"
} > "$out"
