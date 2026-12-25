#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Compiles sexos_nvk_scratch_check.comp into sexos_nvk_scratch_check_spv.h.
set -euo pipefail
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
glslangValidator -V --target-env vulkan1.0 -Os sexos_nvk_scratch_check.comp -o "$work/comp.spv" >&2
{
    echo "/* SPDX-License-Identifier: MIT */"
    echo "/* Made by gen_scratch_check_spv.sh from sexos_nvk_scratch_check.comp. */"
    echo "static const uint32_t scratch_comp_spv[] = {"
    od -An -v -tx4 -w24 "$work/comp.spv" | sed 's/ \([0-9a-f]\{8\}\)/ 0x\1u,/g; s/^/   /'
    echo "};"
} > sexos_nvk_scratch_check_spv.h
