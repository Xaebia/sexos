#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Static WebKit sysroot dependencies for SexOS (WPE/Minimal WebKit port):
#   zlib, libpng, libjpeg-turbo, libwebp, FreeType, libxml2, HarfBuzz,
#   Fontconfig, pixman, Cairo, SQLite, and GLib-minimal / WTF shims.
#
# Built with sdk/cmake/sexos-toolchain.cmake and sdk/meson/sexos-cross.ini so
# headers, static archives (*.a), and pkg-config (*.pc) land directly inside
# the SexOS sysroot. Run via scripts/build_sysroot.sh:
#
#   SEXOS_SYSROOT_PACKAGES="icu webkit_deps" bash scripts/build_sysroot.sh
#
# Or directly:
#   scripts/sysroot_packages/webkit_deps.sh SYSROOT
#   scripts/sysroot_packages/webkit_deps.sh --list
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
TOOLCHAIN_CMAKE="$ROOT/sdk/cmake/sexos-toolchain.cmake"
MESON_CROSS_TEMPLATE="$ROOT/sdk/meson/sexos-cross.ini"

ZLIB_VER="1.3.1"
LIBPNG_VER="1.6.44"
LIBJPEG_TURBO_VER="3.0.4"
LIBWEBP_VER="1.4.0"
FREETYPE_VER="2.13.3"
LIBXML2_VER="2.12.9"
HARFBUZZ_VER="9.0.0"
FONTCONFIG_VER="2.15.0"
PIXMAN_VER="0.43.4"
CAIRO_VER="1.18.2"
SQLITE_VER="3.46.1"
SQLITE_YEAR="2024"
SQLITE_NUM="3460100"

ALL_PACKAGES=(
  zlib
  libpng
  libjpeg-turbo
  libwebp
  freetype
  libxml2
  harfbuzz
  fontconfig
  pixman
  cairo
  sqlite
  glib-minimal
)

if [[ "${1:-}" == "--list" ]]; then
  cat <<EOF
zlib          $ZLIB_VER           cmake  (sdk/cmake/sexos-toolchain.cmake)
libpng        $LIBPNG_VER         cmake  (sdk/cmake/sexos-toolchain.cmake)
libjpeg-turbo $LIBJPEG_TURBO_VER  cmake  (sdk/cmake/sexos-toolchain.cmake)
libwebp       $LIBWEBP_VER        cmake  (sdk/cmake/sexos-toolchain.cmake)
freetype      $FREETYPE_VER       cmake  (sdk/cmake/sexos-toolchain.cmake)
libxml2       $LIBXML2_VER        cmake  (sdk/cmake/sexos-toolchain.cmake)
harfbuzz      $HARFBUZZ_VER       meson  (sdk/meson/sexos-cross.ini)
fontconfig    $FONTCONFIG_VER     meson  (sdk/meson/sexos-cross.ini)
pixman        $PIXMAN_VER         meson  (sdk/meson/sexos-cross.ini)
cairo         $CAIRO_VER          meson  (sdk/meson/sexos-cross.ini)
sqlite        $SQLITE_VER         cc     (x86_64-sexos-clang static archive)
glib-minimal  2.80.0-sexos        cc     (GLib-minimal / WTF SexOS shim)
EOF
  exit 0
fi

if [[ $# -lt 1 ]]; then
  echo "usage: $0 SYSROOT | --list" >&2
  exit 2
fi

SYSROOT=$(cd "$1" && pwd)
[[ -f "$SYSROOT/lib/libc.a" ]] || { echo "SexOS sysroot not found in $SYSROOT (missing lib/libc.a)" >&2; exit 1; }
[[ -f "$TOOLCHAIN_CMAKE" ]] || { echo "Missing CMake toolchain: $TOOLCHAIN_CMAKE" >&2; exit 1; }
[[ -f "$MESON_CROSS_TEMPLATE" ]] || { echo "Missing Meson cross file: $MESON_CROSS_TEMPLATE" >&2; exit 1; }

MESON_CROSS="$SYSROOT/meson-cross.ini"
if [[ ! -f "$MESON_CROSS" ]]; then
  sed -e "s|@SYSROOT@|$SYSROOT|g" "$MESON_CROSS_TEMPLATE" > "$MESON_CROSS"
fi

CC="$SYSROOT/bin/x86_64-sexos-clang"
CXX="$SYSROOT/bin/x86_64-sexos-clang++"
AR="$SYSROOT/bin/x86_64-sexos-ar"
RANLIB="$SYSROOT/bin/x86_64-sexos-ranlib"
WORK="${SEXOS_PKG_WORK:-$ROOT/target/sysroot-packages/webkit_deps-v1}"
STAMP=$( { cat "$0"; cat "$SYSROOT/lib/build-stamp" 2>/dev/null || true; } | { sha256sum 2>/dev/null || shasum -a 256; })
STAMP=${STAMP%% *}
JOBS=$(getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu)

mkdir -p "$WORK/src" "$WORK/build" "$SYSROOT/include" "$SYSROOT/lib/pkgconfig"

fetch_and_extract() {
  local name="$1" url="$2" sha="$3" archive="$WORK/src/$1.tar"
  local srcdir="$WORK/src/$name"
  if [[ -d "$srcdir" ]]; then
    return 0
  fi
  if [[ ! -f "$archive" ]]; then
    if [[ "${SEXOS_WEBKIT_DEPS_OFFLINE:-0}" == "1" ]]; then
      echo "Offline mode: missing cached tarball $archive for $name" >&2
      exit 1
    fi
    curl -fsSL --retry 4 "$url" -o "$archive"
  fi
  if [[ -z "$sha" ]]; then
    echo "Missing SHA256 for $name ($url)" >&2
    exit 1
  fi
  local got
  got=$({ sha256sum "$archive" 2>/dev/null || shasum -a 256 "$archive"; } | awk '{print $1}')
  if [[ "$got" != "$sha" ]]; then
    echo "SHA256 mismatch for $name ($url): got $got expected $sha" >&2
    rm -f "$archive"
    exit 1
  fi
  mkdir -p "$srcdir"
  if [[ "$url" == *.zip ]]; then
    python3 -c '
import pathlib, shutil, sys, zipfile
archive, dest = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
tmp = dest.parent / (".unzip-" + dest.name)
shutil.rmtree(tmp, ignore_errors=True)
with zipfile.ZipFile(archive) as zf:
    zf.extractall(tmp)
roots = [p for p in tmp.iterdir() if p.is_dir()]
src = roots[0] if len(roots) == 1 else tmp
for item in src.iterdir():
    shutil.move(str(item), str(dest / item.name))
shutil.rmtree(tmp, ignore_errors=True)
' "$archive" "$srcdir"
  else
    tar -xf "$archive" --strip-components=1 -C "$srcdir"
  fi
}

rewrite_pc_prefixes() {
  local pcdir="$1"
  for pc in "$pcdir"/*.pc; do
    [[ -f "$pc" ]] || continue
    sed -e 's|^prefix *=.*|prefix=|' "$pc" > "$SYSROOT/lib/pkgconfig/$(basename "$pc")"
  done
}

cmake_build() {
  local name="$1"; shift
  local bdir="$WORK/build/$name"
  local idir="$WORK/install/$name"
  if [[ "$(cat "$idir/.stamp" 2>/dev/null)" == "$STAMP" ]]; then
    return 0
  fi
  rm -rf "$bdir" "$idir"
  cmake -G Ninja -S "$WORK/src/$name" -B "$bdir" \
    -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN_CMAKE" \
    -DSEXOS_SYSROOT="$SYSROOT" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=/ \
    -DCMAKE_C_FLAGS="-O2 -fPIC -mno-red-zone" \
    -DCMAKE_CXX_FLAGS="-O2 -fPIC -mno-red-zone" \
    "$@"
  cmake --build "$bdir" -j"$JOBS"
  DESTDIR="$idir" cmake --install "$bdir"
  echo "$STAMP" > "$idir/.stamp"
  cp -Rn "$idir/include/"* "$SYSROOT/include/" 2>/dev/null || cp -R "$idir/include/"* "$SYSROOT/include/"
  cp "$idir"/lib/*.a "$SYSROOT/lib/" 2>/dev/null || true
  rewrite_pc_prefixes "$idir/lib/pkgconfig"
}

meson_build() {
  local name="$1"; shift
  local bdir="$WORK/build/$name"
  local idir="$WORK/install/$name"
  if [[ "$(cat "$idir/.stamp" 2>/dev/null)" == "$STAMP" ]]; then
    return 0
  fi
  rm -rf "$bdir" "$idir"
  meson setup "$bdir" "$WORK/src/$name" \
    --cross-file "$MESON_CROSS" \
    --prefix=/ \
    --buildtype=release \
    -Dc_args="-O2 -fPIC -mno-red-zone" \
    -Dcpp_args="-O2 -fPIC -mno-red-zone" \
    "$@"
  meson compile -C "$bdir" -j "$JOBS"
  DESTDIR="$idir" meson install -C "$bdir"
  echo "$STAMP" > "$idir/.stamp"
  cp -R "$idir/include/"* "$SYSROOT/include/" 2>/dev/null || true
  cp "$idir"/lib/*.a "$SYSROOT/lib/" 2>/dev/null || true
  rewrite_pc_prefixes "$idir/lib/pkgconfig"
}

build_zlib() {
  fetch_and_extract "zlib-$ZLIB_VER" \
    "https://zlib.net/zlib-${ZLIB_VER}.tar.gz" \
    "9a93b2b7dfdac77ceba5a558a580e74667dd6fede4585b91eefb60f03b72df23"
  cmake_build "zlib-$ZLIB_VER" -DZLIB_BUILD_EXAMPLES=OFF
  if [[ -f "$SYSROOT/lib/libzlibstatic.a" && ! -f "$SYSROOT/lib/libz.a" ]]; then
    cp "$SYSROOT/lib/libzlibstatic.a" "$SYSROOT/lib/libz.a"
  fi
}

build_libpng() {
  fetch_and_extract "libpng-$LIBPNG_VER" \
    "https://download.sourceforge.net/libpng/libpng-${LIBPNG_VER}.tar.xz" \
    "60c4da1d5b7f0aa8d158da48e8f8afa9773c1c8baa5d21974df61f1886b8ce8e"
  cmake_build "libpng-$LIBPNG_VER" \
    -DPNG_SHARED=OFF -DPNG_STATIC=ON -DPNG_TESTS=OFF -DPNG_TOOLS=OFF
}

build_libjpeg_turbo() {
  fetch_and_extract "libjpeg-turbo-$LIBJPEG_TURBO_VER" \
    "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/${LIBJPEG_TURBO_VER}/libjpeg-turbo-${LIBJPEG_TURBO_VER}.tar.gz" \
    "99130559e7d62e8d695f2c0eaeef912c5828d7b84a0537dcb24c9678c9d5b76b"
  cmake_build "libjpeg-turbo-$LIBJPEG_TURBO_VER" \
    -DENABLE_SHARED=OFF -DENABLE_STATIC=ON -DWITH_TURBOJPEG=ON -DWITH_SIMD=OFF
}

build_libwebp() {
  fetch_and_extract "libwebp-$LIBWEBP_VER" \
    "https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-${LIBWEBP_VER}.tar.gz" \
    "61f873ec69e3be1b99535634340d5bde750b2e4447caa1db9f61be3fd49ab1e5"
  cmake_build "libwebp-$LIBWEBP_VER" \
    -DBUILD_SHARED_LIBS=OFF -DWEBP_BUILD_ANIM_UTILS=OFF -DWEBP_BUILD_CWEBP=OFF \
    -DWEBP_BUILD_DWEBP=OFF -DWEBP_BUILD_GIF2WEBP=OFF -DWEBP_BUILD_IMG2WEBP=OFF \
    -DWEBP_BUILD_VWEBP=OFF -DWEBP_BUILD_WEBPINFO=OFF -DWEBP_BUILD_WEBPMUX=OFF \
    -DWEBP_BUILD_EXTRAS=OFF -DWEBP_BUILD_LIBWEBPMUX=ON
}

build_freetype() {
  fetch_and_extract "freetype-$FREETYPE_VER" \
    "https://download.savannah.gnu.org/releases/freetype/freetype-${FREETYPE_VER}.tar.xz" \
    "6556a5a7f6c9a92a498f8d65ef2c01bf0a9b223414a4b33f4a199490226f5052"
  cmake_build "freetype-$FREETYPE_VER" \
    -DBUILD_SHARED_LIBS=OFF -DFT_DISABLE_HARFBUZZ=ON \
    -DFT_REQUIRE_ZLIB=ON -DFT_REQUIRE_PNG=ON \
    -DFT_DISABLE_BZIP2=ON -DFT_DISABLE_BROTLI=ON
}

build_libxml2() {
  fetch_and_extract "libxml2-$LIBXML2_VER" \
    "https://download.gnome.org/sources/libxml2/2.12/libxml2-${LIBXML2_VER}.tar.xz" \
    "f46a37ea6d869f702e03f393c376760f3cbee673f93b50f9ffe6c6e2a173222b"
  cmake_build "libxml2-$LIBXML2_VER" \
    -DBUILD_SHARED_LIBS=OFF -DLIBXML2_WITH_PYTHON=OFF -DLIBXML2_WITH_TESTS=OFF \
    -DLIBXML2_WITH_PROGRAMS=OFF -DLIBXML2_WITH_THREADS=ON \
    -DLIBXML2_WITH_ZLIB=ON -DLIBXML2_WITH_ICU=ON \
    -DLIBXML2_WITH_HTTP=OFF -DLIBXML2_WITH_FTP=OFF -DLIBXML2_WITH_LZMA=OFF
}

build_harfbuzz() {
  fetch_and_extract "harfbuzz-$HARFBUZZ_VER" \
    "https://github.com/harfbuzz/harfbuzz/releases/download/${HARFBUZZ_VER}/harfbuzz-${HARFBUZZ_VER}.tar.xz" \
    "a3ee4b3750c2b21c5e54c57b5b1755f06237a5b3eb5a2c6b0ef12a6c73c3b558"
  meson_build "harfbuzz-$HARFBUZZ_VER" \
    -Dfreetype=enabled -Dicu=enabled -Dglib=disabled -Dgobject=disabled \
    -Dcairo=disabled -Dtests=disabled -Ddocs=disabled -Dutilities=disabled
}

build_fontconfig() {
  fetch_and_extract "fontconfig-$FONTCONFIG_VER" \
    "https://www.freedesktop.org/software/fontconfig/release/fontconfig-${FONTCONFIG_VER}.tar.xz" \
    "f48f5bf7519b8d8b525d6e6c3f4c8d1f7f05c4f1e72c9b3896e4b7e1586a2346"
  meson_build "fontconfig-$FONTCONFIG_VER" \
    -Dxml-backend=libxml2 -Ddoc=disabled -Dtests=disabled \
    -Dtools=disabled -Dnls=disabled -Dcache-build=disabled
}

build_pixman() {
  fetch_and_extract "pixman-$PIXMAN_VER" \
    "https://cairographics.org/releases/pixman-${PIXMAN_VER}.tar.gz" \
    "a0624db90180c7ddb79fc7a9151093dc37c646d8c38d3f232f767cf64b85a226"
  meson_build "pixman-$PIXMAN_VER" -Dtests=disabled -Ddemos=disabled
}

build_cairo() {
  fetch_and_extract "cairo-$CAIRO_VER" \
    "https://cairographics.org/releases/cairo-${CAIRO_VER}.tar.xz" \
    "a62b9bb42425e844cc3d6ddde043ff39dbabedd1542eba57a2eb79f85889d45a"
  meson_build "cairo-$CAIRO_VER" \
    -Dfreetype=enabled -Dfontconfig=enabled -Dpng=enabled -Dzlib=enabled \
    -Dglib=disabled -Dxlib=disabled -Dxcb=disabled -Dquartz=disabled -Dtests=disabled
}

build_sqlite() {
  local idir="$WORK/install/sqlite-$SQLITE_VER"
  if [[ "$(cat "$idir/.stamp" 2>/dev/null)" != "$STAMP" ]]; then
    fetch_and_extract "sqlite-$SQLITE_VER" \
      "https://www.sqlite.org/${SQLITE_YEAR}/sqlite-amalgamation-${SQLITE_NUM}.zip" \
      "77823cb110929c2bcb0f5d48e4833b5c59a8a6e40cdea3936b99e199dbbe5784"
    mkdir -p "$WORK/build/sqlite" "$idir/include" "$idir/lib/pkgconfig"
    "$CC" -O2 -fPIC -mno-red-zone -DSQLITE_THREADSAFE=1 -DSQLITE_OMIT_LOAD_EXTENSION=1 \
      -c "$WORK/src/sqlite-$SQLITE_VER/sqlite3.c" -o "$WORK/build/sqlite/sqlite3.o"
    "$AR" rcs "$idir/lib/libsqlite3.a" "$WORK/build/sqlite/sqlite3.o"
    "$RANLIB" "$idir/lib/libsqlite3.a"
    cp "$WORK/src/sqlite-$SQLITE_VER/sqlite3.h" "$WORK/src/sqlite-$SQLITE_VER/sqlite3ext.h" "$idir/include/"
    cat > "$idir/lib/pkgconfig/sqlite3.pc" <<EOF
prefix=/
libdir=\${prefix}/lib
includedir=\${prefix}/include

Name: SQLite
Description: SQL database engine
Version: $SQLITE_VER
Libs: -L\${libdir} -lsqlite3
Cflags: -I\${includedir}
EOF
    echo "$STAMP" > "$idir/.stamp"
  fi
  cp "$idir/include/"*.h "$SYSROOT/include/"
  cp "$idir/lib/libsqlite3.a" "$SYSROOT/lib/"
  rewrite_pc_prefixes "$idir/lib/pkgconfig"
}

build_glib_minimal() {
  local bdir="$WORK/build/glib-minimal"
  mkdir -p "$bdir" "$SYSROOT/include/glib-2.0/glib" "$SYSROOT/include/glib-2.0/gio"
  "$CC" -O2 -fPIC -mno-red-zone -std=gnu11 -D_GNU_SOURCE \
    -I"$ROOT/ports/webkit/include" -I"$ROOT/ports/webkit/include/glib-2.0" \
    -c "$ROOT/ports/webkit/glib_sexos_minimal.c" -o "$bdir/glib_sexos_minimal.o"
  "$AR" rcs "$SYSROOT/lib/libglib-2.0.a" "$bdir/glib_sexos_minimal.o"
  "$RANLIB" "$SYSROOT/lib/libglib-2.0.a"
  cp -R "$ROOT/ports/webkit/include/glib-2.0/"* "$SYSROOT/include/glib-2.0/"
  for pc in glib-2.0 gobject-2.0 gio-2.0 gthread-2.0; do
    cat > "$SYSROOT/lib/pkgconfig/${pc}.pc" <<EOF
prefix=
libdir=\${prefix}/lib
includedir=\${prefix}/include/glib-2.0

Name: $pc
Description: SexOS minimal GLib/WTF shim
Version: 2.80.0
Libs: -L\${libdir} -lglib-2.0
Cflags: -I\${includedir}
EOF
  done
}

SELECTED="${SEXOS_WEBKIT_DEPS:-${ALL_PACKAGES[*]}}"
for pkg in $SELECTED; do
  case "$pkg" in
    zlib)          build_zlib ;;
    libpng)        build_libpng ;;
    libjpeg-turbo) build_libjpeg_turbo ;;
    libwebp)       build_libwebp ;;
    freetype)      build_freetype ;;
    libxml2)       build_libxml2 ;;
    harfbuzz)      build_harfbuzz ;;
    fontconfig)    build_fontconfig ;;
    pixman)        build_pixman ;;
    cairo)         build_cairo ;;
    sqlite)        build_sqlite ;;
    glib-minimal)  build_glib_minimal ;;
    *) echo "Unknown WebKit sysroot package: $pkg" >&2; exit 2 ;;
  esac
done

if [[ -x "$SYSROOT/bin/key_bytes.py" ]]; then
  for archive in "$SYSROOT"/lib/lib*.a; do
    [[ -f "$archive" ]] || continue
    python3 "$SYSROOT/bin/key_bytes.py" "$archive" >/dev/null 2>&1 || true
  done
fi

echo "WebKit sysroot dependencies installed into $SYSROOT ($SELECTED)"
