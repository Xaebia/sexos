#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Shared steps for sysroot packages (sourced, not run). A package script sets NAME,
# VERSION, URL and SHA256, then calls `pkg_fetch` and one of `pkg_cmake`, `pkg_meson` or
# `pkg_configure`, then `pkg_install`. Every package is a static library: headers,
# lib*.a and *.pc land inside the sysroot (CMAKE_SYSROOT and the sysroot's pkg-config
# hide every other prefix), built with the sysroot's own compilers and cross files.
# Results are cached in target/sysroot-packages/NAME-VERSION, keyed by the package
# script, this file and the sysroot's build stamp.
set -euo pipefail
SYSROOT=$(cd "$1" && pwd)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$PWD
JOBS=$(getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu)
export SEXOS_SYSROOT=$SYSROOT
export PKG_CONFIG=$SYSROOT/bin/x86_64-sexos-pkg-config

# True when NAME-VERSION must be (re)built; sets WORK, SRC, STAMP.
pkg_stale() {
  WORK=$ROOT/target/sysroot-packages/$NAME-$VERSION
  SRC=$WORK/src
  STAMP=$( { cat "$PKG_SCRIPT" "${BASH_SOURCE[0]}"; cat "$SYSROOT/lib/build-stamp" 2>/dev/null || true; } | { sha256sum 2>/dev/null || shasum -a 256; })
  STAMP=${STAMP%% *}
  [[ "$(cat "$WORK/install/stamp" 2>/dev/null)" != "$STAMP" ]]
}

# Downloads URL, checks SHA256 and unpacks it into $SRC (top directory stripped).
pkg_fetch() {
  rm -rf "$WORK" && mkdir -p "$SRC"
  local file=$WORK/source.${URL##*.}
  curl -fsSL --retry 4 "$URL" -o "$file"
  local sum
  sum=$( { sha256sum "$file" 2>/dev/null || shasum -a 256 "$file"; } )
  [[ "${sum%% *}" == "$SHA256" ]] || { echo "$NAME: checksum mismatch for $URL: ${sum%% *}" >&2; exit 1; }
  tar -xf "$file" -C "$SRC" --strip-components=1
}

# CMake project in $SRC (extra -D options as arguments).
pkg_cmake() {
  cmake -S "${CMAKE_SRC:-$SRC}" -B "$WORK/build" -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE="$ROOT/sdk/cmake/sexos-toolchain.cmake" -DSEXOS_SYSROOT="$SYSROOT" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr -DCMAKE_INSTALL_LIBDIR=lib \
    -DCMAKE_INSTALL_INCLUDEDIR=include -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF "$@" >"$WORK/configure.log"
  cmake --build "$WORK/build" -j"$JOBS" >"$WORK/build.log"
  DESTDIR="$WORK/install" cmake --install "$WORK/build" >/dev/null
}

# Meson project in $SRC (extra -D options as arguments).
pkg_meson() {
  meson setup "$WORK/build" "$SRC" --cross-file "$SYSROOT/meson-cross.ini" --prefix=/usr \
    --libdir=lib --includedir=include --buildtype=release --default-library=static \
    --wrap-mode=nofallback "$@" >"$WORK/configure.log"
  ninja -C "$WORK/build" -j"$JOBS" >"$WORK/build.log"
  DESTDIR="$WORK/install" meson install -C "$WORK/build" --no-rebuild >/dev/null
}

# Autoconf project in $SRC (extra configure options as arguments).
pkg_configure() {
  mkdir -p "$WORK/build"
  (cd "$WORK/build" &&
    CC=$SYSROOT/bin/x86_64-sexos-clang CXX=$SYSROOT/bin/x86_64-sexos-clang++ \
    AR=$SYSROOT/bin/x86_64-sexos-ar RANLIB=$SYSROOT/bin/x86_64-sexos-ranlib \
    NM=$SYSROOT/bin/x86_64-sexos-nm STRIP=$SYSROOT/bin/x86_64-sexos-strip \
    PKG_CONFIG=$PKG_CONFIG CFLAGS="-O2" CXXFLAGS="-O2" \
    "$SRC/configure" --host=x86_64-unknown-linux-gnu --prefix=/usr \
      --enable-static --disable-shared "$@" >"$WORK/configure.log" &&
    make -j"$JOBS" >"$WORK/build.log" &&
    make install DESTDIR="$WORK/install" >/dev/null)
}

# Copies the install tree into the sysroot: headers, static libraries, pkg-config and
# CMake package files. Drops libtool archives, programs, docs and shared objects.
pkg_install() {
  local inst=$WORK/install
  # Builds install under /usr (some projects refuse an install prefix of /); the
  # sysroot keeps include/ and lib/ at its top, so /usr is folded away here.
  if [[ -d $inst/usr ]]; then
    (cd "$inst/usr" && find . -type d -exec mkdir -p "$inst/{}" \; && find . ! -type d -exec mv {} "$inst/{}" \;)
    rm -rf "$inst/usr"
  fi
  echo "$STAMP" > "$inst/stamp"
  rm -rf "$inst/bin" "$inst/share/man" "$inst/share/doc" "$inst/share/gtk-doc" "$inst/share/info"
  find "$inst" \( -name '*.la' -o -name '*.so*' \) -delete
  for pcdir in "$inst/lib/pkgconfig" "$inst/share/pkgconfig"; do
    [[ -d $pcdir ]] || continue
    for pc in "$pcdir"/*.pc; do
      # prefix empty inside the sysroot: x86_64-sexos-pkg-config adds the sysroot in front.
      sed -i.bak -e 's|^prefix *=.*|prefix=|' -e '/^URL:/!s#/usr\([/ ]\|$\)#\1#g' "$pc" && rm -f "$pc.bak"
    done
  done
  (cd "$inst" && find . -type d -exec mkdir -p "$SYSROOT/{}" \; && find . ! -type d ! -name stamp -exec cp -P {} "$SYSROOT/{}" \;)
  echo "$NAME $VERSION in the sysroot: $(cd "$inst" && find lib -name '*.a' | tr '\n' ' ')"
}

# Runs a package's build steps when stale, then installs it. Usage: pkg_run build_fn
pkg_run() {
  if pkg_stale; then pkg_fetch; "$1"; fi
  pkg_install
}
