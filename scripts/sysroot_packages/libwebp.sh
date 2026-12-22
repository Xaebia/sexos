#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# libwebp 1.4.0 (BSD) as a static library in the SexOS sysroot, for WebCore (Kaleidoscope's
# WebKit port) and other ports. Run by scripts/build_sysroot.sh when
# SEXOS_SYSROOT_PACKAGES names it (in order), or by hand: scripts/sysroot_packages/libwebp.sh SYSROOT
PKG_SCRIPT=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
source "$(dirname "$0")/common.sh" "$1"
NAME=libwebp
VERSION=1.4.0
URL=https://github.com/webmproject/libwebp/archive/refs/tags/v1.4.0.tar.gz
SHA256=12af50c45530f0a292d39a88d952637e43fb2d4ab1883c44ae729840f7273381
build() {
  pkg_cmake -DWEBP_BUILD_ANIM_UTILS=OFF -DWEBP_BUILD_CWEBP=OFF -DWEBP_BUILD_DWEBP=OFF -DWEBP_BUILD_GIF2WEBP=OFF \
    -DWEBP_BUILD_IMG2WEBP=OFF -DWEBP_BUILD_VWEBP=OFF -DWEBP_BUILD_WEBPINFO=OFF -DWEBP_BUILD_WEBPMUX=OFF \
    -DWEBP_BUILD_EXTRAS=OFF -DWEBP_ENABLE_SIMD=OFF -DWEBP_USE_THREAD=ON -DWEBP_BUILD_LIBWEBPMUX=ON
}
pkg_run build
