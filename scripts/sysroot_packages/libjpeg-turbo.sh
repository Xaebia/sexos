#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# libjpeg-turbo 3.0.4 (IJG/BSD) as a static library in the SexOS sysroot, for WebCore (Kaleidoscope's
# WebKit port) and other ports. Run by scripts/build_sysroot.sh when
# SEXOS_SYSROOT_PACKAGES names it (in order), or by hand: scripts/sysroot_packages/libjpeg-turbo.sh SYSROOT
PKG_SCRIPT=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
source "$(dirname "$0")/common.sh" "$1"
NAME=libjpeg-turbo
VERSION=3.0.4
URL=https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/3.0.4/libjpeg-turbo-3.0.4.tar.gz
SHA256=99130559e7d62e8d695f2c0eaeef912c5828d5b84a0537dcb24c9678c9d5b76b
build() {
  # No SIMD: its x86 code needs nasm and AVX2 paths (the SexOS target builds with -mno-avx).
  pkg_cmake -DENABLE_SHARED=OFF -DENABLE_STATIC=ON -DWITH_SIMD=OFF -DWITH_TURBOJPEG=OFF -DWITH_JPEG8=ON
}
pkg_run build
