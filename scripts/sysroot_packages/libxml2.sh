#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# libxml2 2.13.5 (MIT) as a static library in the SexOS sysroot, for WebCore (Kaleidoscope's
# WebKit port) and other ports. Needs: zlib icu. Run by scripts/build_sysroot.sh when
# SEXOS_SYSROOT_PACKAGES names it (in order), or by hand: scripts/sysroot_packages/libxml2.sh SYSROOT
PKG_SCRIPT=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
source "$(dirname "$0")/common.sh" "$1"
NAME=libxml2
VERSION=2.13.5
URL=https://github.com/GNOME/libxml2/archive/refs/tags/v2.13.5.tar.gz
SHA256=87d681718760ba42e749a61482d71b34d1d566843e9ade39a73fea92caf8293b
build() {
  pkg_cmake -DLIBXML2_WITH_PYTHON=OFF -DLIBXML2_WITH_LZMA=OFF -DLIBXML2_WITH_ZLIB=ON -DLIBXML2_WITH_ICONV=OFF \
    -DLIBXML2_WITH_ICU=ON -DLIBXML2_WITH_HTTP=OFF -DLIBXML2_WITH_FTP=OFF -DLIBXML2_WITH_PROGRAMS=OFF \
    -DLIBXML2_WITH_TESTS=OFF -DLIBXML2_WITH_THREADS=ON -DLIBXML2_WITH_MODULES=OFF
}
pkg_run build
