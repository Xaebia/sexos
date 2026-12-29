#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# zlib 1.3.1 (Zlib) as a static library in the SexOS sysroot, for WebCore (Kaleidoscope's
# WebKit port) and other ports. Run by scripts/build_sysroot.sh when
# SEXOS_SYSROOT_PACKAGES names it (in order), or by hand: scripts/sysroot_packages/zlib.sh SYSROOT
PKG_SCRIPT=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
source "$(dirname "$0")/common.sh" "$1"
NAME=zlib
VERSION=1.3.1
URL=https://github.com/madler/zlib/releases/download/v1.3.1/zlib-1.3.1.tar.gz
SHA256=9a93b2b7dfdac77ceba5a558a580e74667dd6fede4585b91eefb60f03b72df23
build() {
  # zlib's own configure (not autoconf): its CMake build names the shared and static
  # libraries both libz.a when shared libraries are unsupported.
  (cd "$SRC" && CC=$SYSROOT/bin/x86_64-sexos-clang AR=$SYSROOT/bin/x86_64-sexos-ar \
    RANLIB=$SYSROOT/bin/x86_64-sexos-ranlib CFLAGS="-O2" ./configure --static --prefix=/usr >"$WORK/configure.log" &&
    make -j"$JOBS" libz.a >"$WORK/build.log" && make install DESTDIR="$WORK/install" >/dev/null)
}
pkg_run build
