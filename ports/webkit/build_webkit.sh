#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Builds ports/webkit (libwebkit_sexos.a) for SexOS using sdk/cmake/sexos-toolchain.cmake
# (or host-checks the C/C++ platform layer with clang++/clang and scans objects with
# scripts/key_bytes.py for zero WRPKRU / XRSTOR / XRSTORS violations).
#
# Usage:
#   ports/webkit/build_webkit.sh [--host-check] [BUILD_DIR]
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
SYSROOT=${SEXOS_SYSROOT:-$ROOT/target/sexos-sysroot}
MODE="auto"

if [[ "${1:-}" == "--host-check" ]]; then
  MODE="host-check"
  shift
fi

BUILD_DIR="${1:-$ROOT/target/webkit-build}"
mkdir -p "$BUILD_DIR"

if [[ "$MODE" == "host-check" || ! -f "$SYSROOT/lib/libc.a" ]]; then
  CXX=${HOST_CXX:-clang++}
  CC=${HOST_CC:-clang}
  echo "[webkit.build] Running C/C++ platform shim compile check ($CXX / $CC)"
  EXTRA_FLAGS=()
  if [[ "$(uname -s)" == "Linux" ]]; then
    EXTRA_FLAGS+=("-fPIC")
  fi
  for src in "$SCRIPT_DIR"/*.cpp; do
    obj="$BUILD_DIR/$(basename "$src" .cpp).o"
    "$CXX" -std=c++20 -O2 -Wall -Wextra -Werror "${EXTRA_FLAGS[@]}" \
      -I"$SCRIPT_DIR" -I"$SCRIPT_DIR/include" -I"$SCRIPT_DIR/include/glib-2.0" \
      -include "$SCRIPT_DIR/sexos_jsc_platform.h" \
      -c "$src" -o "$obj"
  done
  "$CC" -std=gnu11 -O2 -Wall -Wextra -Werror "${EXTRA_FLAGS[@]}" \
    -I"$SCRIPT_DIR" -I"$SCRIPT_DIR/include" -I"$SCRIPT_DIR/include/glib-2.0" \
    -c "$SCRIPT_DIR/glib_sexos_minimal.c" -o "$BUILD_DIR/glib_sexos_minimal.o"
  AR_BIN=$(command -v llvm-ar || command -v ar)
  "$AR_BIN" rcs "$BUILD_DIR/libwebkit_sexos.a" "$BUILD_DIR"/*.o
  if [[ "$(uname -s)" == "Linux" ]] && command -v llvm-readelf >/dev/null 2>&1; then
    for obj in "$BUILD_DIR"/*.o; do
      python3 "$ROOT/scripts/key_bytes.py" "$obj"
    done
  fi
  echo "[webkit.build] Host check passed: $BUILD_DIR/libwebkit_sexos.a"
  exit 0
fi

cmake -G Ninja -S "$SCRIPT_DIR" -B "$BUILD_DIR" \
  -DCMAKE_TOOLCHAIN_FILE="$ROOT/sdk/cmake/sexos-toolchain.cmake" \
  -DSEXOS_SYSROOT="$SYSROOT" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR"

# Scan every compiled object for refused WRPKRU/XRSTOR/XRSTORS bytes.
while IFS= read -r -d '' obj; do
  python3 "$ROOT/scripts/key_bytes.py" "$obj"
done < <(find "$BUILD_DIR" -name '*.o' -print0)

mkdir -p "$SYSROOT/lib" "$SYSROOT/include/sexos"
cp "$BUILD_DIR/libwebkit_sexos.a" "$SYSROOT/lib/"
cp "$SCRIPT_DIR/SexosWebView.h" "$SCRIPT_DIR/sexos_jsc_platform.h" "$SYSROOT/include/sexos/"
echo "[webkit.build] Installed $SYSROOT/lib/libwebkit_sexos.a (0 WRPKRU violations)"
