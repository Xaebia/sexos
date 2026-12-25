#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# SQLite 3.47.2 (public domain) as a static library in the SexOS sysroot, for WebCore
# (Kaleidoscope's WebKit port) and other ports. Run by scripts/build_sysroot.sh when
# SEXOS_SYSROOT_PACKAGES names it, or by hand: scripts/sysroot_packages/sqlite.sh SYSROOT
#
# The source tree makes the one-file amalgamation (sqlite3.c) on this machine (needs
# tclsh), then the sysroot's clang compiles it. No loadable extensions (no dlopen use).
PKG_SCRIPT=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
source "$(dirname "$0")/common.sh" "$1"
NAME=sqlite
VERSION=3.47.2
URL=https://github.com/sqlite/sqlite/archive/refs/tags/version-3.47.2.tar.gz
SHA256=2d966d1b37b4035e2b86fff4ee0260b6a9c12afd1fdae54a783814de5eb62929
build() {
  mkdir -p "$WORK/host" "$WORK/install/include" "$WORK/install/lib/pkgconfig"
  (cd "$WORK/host" && CC=${HOST_CC:-cc} "$SRC/configure" >"$WORK/configure.log" && make sqlite3.c >"$WORK/build.log")
  local cc=$SYSROOT/bin/x86_64-sexos-clang
  "$cc" -O2 -c "$WORK/host/sqlite3.c" -o "$WORK/sqlite3.o" -DSQLITE_THREADSAFE=1 \
    -DSQLITE_OMIT_LOAD_EXTENSION -DSQLITE_ENABLE_FTS3 -DSQLITE_ENABLE_FTS3_PARENTHESIS \
    -DSQLITE_ENABLE_RTREE -DSQLITE_ENABLE_COLUMN_METADATA -DSQLITE_DEFAULT_FOREIGN_KEYS=1
  "$SYSROOT/bin/x86_64-sexos-ar" rcs "$WORK/install/lib/libsqlite3.a" "$WORK/sqlite3.o"
  cp "$WORK/host/sqlite3.h" "$SRC/src/sqlite3ext.h" "$WORK/install/include/"
  cat > "$WORK/install/lib/pkgconfig/sqlite3.pc" <<PC
prefix=
libdir=\${prefix}/lib
includedir=\${prefix}/include

Name: SQLite
Description: SQL database engine
Version: $VERSION
Libs: -L\${libdir} -lsqlite3
Cflags: -I\${includedir}
PC
}
pkg_run build
