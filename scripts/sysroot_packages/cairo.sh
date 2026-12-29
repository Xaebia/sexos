#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# cairo 1.18.0 (LGPL-2.1 or MPL-1.1) as a static library in the SexOS sysroot, for WebCore (Kaleidoscope's
# WebKit port) and other ports. Needs: pixman libpng zlib freetype fontconfig. Run by scripts/build_sysroot.sh when
# SEXOS_SYSROOT_PACKAGES names it (in order), or by hand: scripts/sysroot_packages/cairo.sh SYSROOT
PKG_SCRIPT=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
source "$(dirname "$0")/common.sh" "$1"
NAME=cairo
VERSION=1.18.0
URL=http://archive.ubuntu.com/ubuntu/pool/main/c/cairo/cairo_1.18.0.orig.tar.xz
SHA256=243a0736b978a33dee29f9cca7521733b78a65b5418206fef7bd1c3d4cf10b64
build() {
  # Image surfaces and the FreeType font backend only: no X11, no GL, no Quartz.
  pkg_meson -Dxlib=disabled -Dxcb=disabled -Dquartz=disabled -Dtee=disabled -Dpng=enabled -Dzlib=enabled \
    -Dfreetype=enabled -Dfontconfig=enabled -Dglib=disabled -Dspectre=disabled -Dsymbol-lookup=disabled \
    -Dtests=disabled -Dgtk_doc=false -Dgtk2-utils=disabled -Ddwrite=disabled
}
pkg_run build
