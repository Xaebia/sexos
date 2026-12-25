#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# fontconfig 2.15.0 (MIT-style) as a static library in the SexOS sysroot, for WebCore (Kaleidoscope's
# WebKit port) and other ports. Needs: freetype expat (and gperf on the build machine). Run by scripts/build_sysroot.sh when
# SEXOS_SYSROOT_PACKAGES names it (in order), or by hand: scripts/sysroot_packages/fontconfig.sh SYSROOT
PKG_SCRIPT=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
source "$(dirname "$0")/common.sh" "$1"
NAME=fontconfig
VERSION=2.15.0
URL=http://archive.ubuntu.com/ubuntu/pool/main/f/fontconfig/fontconfig_2.15.0.orig.tar.xz
SHA256=63a0658d0e06e0fa886106452b58ef04f21f58202ea02a94c39de0d3335d7c0e
build() {
  # Fonts and its cache live under /fonts on SexOS; nothing is scanned at build time.
  pkg_meson -Ddoc=disabled -Dtests=disabled -Dtools=disabled -Dcache-build=disabled -Dnls=disabled \
    -Diconv=disabled -Ddefault-fonts-dirs=/fonts -Dbaseconfig-dir=/config/fontconfig \
    -Dconfig-dir=/config/fontconfig/conf.d -Dcache-dir=/cache/fontconfig
}
pkg_run build
