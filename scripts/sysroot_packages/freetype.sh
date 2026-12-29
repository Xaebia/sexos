#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# freetype 2.13.3 (FreeType License) as a static library in the SexOS sysroot, for WebCore (Kaleidoscope's
# WebKit port) and other ports. Needs: zlib libpng. Run by scripts/build_sysroot.sh when
# SEXOS_SYSROOT_PACKAGES names it (in order), or by hand: scripts/sysroot_packages/freetype.sh SYSROOT
PKG_SCRIPT=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
source "$(dirname "$0")/common.sh" "$1"
NAME=freetype
VERSION=2.13.3
URL=https://github.com/freetype/freetype/archive/refs/tags/VER-2-13-3.tar.gz
SHA256=bc5c898e4756d373e0d991bab053036c5eb2aa7c0d5c67e8662ddc6da40c4103
build() {
  # No HarfBuzz here (it needs FreeType first); HarfBuzz itself is the harfbuzz package.
  pkg_cmake -DFT_REQUIRE_ZLIB=ON -DFT_REQUIRE_PNG=ON -DFT_DISABLE_HARFBUZZ=ON -DFT_DISABLE_BZIP2=ON -DFT_DISABLE_BROTLI=ON
}
pkg_run build
