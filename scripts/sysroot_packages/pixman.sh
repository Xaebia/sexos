#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# pixman 0.42.2 (MIT) as a static library in the SexOS sysroot, for WebCore (Kaleidoscope's
# WebKit port) and other ports. Run by scripts/build_sysroot.sh when
# SEXOS_SYSROOT_PACKAGES names it (in order), or by hand: scripts/sysroot_packages/pixman.sh SYSROOT
PKG_SCRIPT=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
source "$(dirname "$0")/common.sh" "$1"
NAME=pixman
VERSION=0.42.2
URL=http://archive.ubuntu.com/ubuntu/pool/main/p/pixman/pixman_0.42.2.orig.tar.gz
SHA256=ea1480efada2fd948bc75366f7c349e1c96d3297d09a3fe62626e38e234a625e
build() {
  # Plain C paths plus SSE2/SSSE3 (the SexOS target allows SSE, not AVX).
  pkg_meson -Dgtk=disabled -Dlibpng=disabled -Dtests=disabled -Dopenmp=disabled \
    -Dloongson-mmi=disabled -Dvmx=disabled -Darm-simd=disabled -Dneon=disabled -Da64-neon=disabled \
    -Diwmmxt=disabled -Dmips-dspr2=disabled -Dmmx=disabled
}
pkg_run build
