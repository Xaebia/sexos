#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Builds WebKit's page engine, WebCore, as static libraries for SexOS (ports/webkit/README.md).
#
#   ports/webkit/build_webcore.sh [WORK_DIR]
#
#   WEBKIT_BRANCH      WebKit stable branch (default webkitglib/2.54, the one ports/jsc uses)
#   SEXOS_SYSROOT      sysroot built with ICU and the WebCore libraries
#   WEBCORE_KEEP_GOING 1 = build past errors, to list them all in one run
#   WEBCORE_LOOKAHEAD  1 = go on although libraries are missing from the sysroot. Only to
#                      list the other errors early; nothing it builds is a result.
#   WEBCORE_JIT        0 = interpreter only (default 1: the JIT ports/jsc proved)
#   WEBCORE_VIDEO      0 = no <video> and <audio> (default 1: played by the host's decoders)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
WORK=${1:-$ROOT/target/webkit}
BRANCH=${WEBKIT_BRANCH:-webkitglib/2.54}
SYSROOT=${SEXOS_SYSROOT:-$ROOT/target/sexos-sysroot}
[[ -f "$SYSROOT/lib/libc.a" ]] || { echo "no sysroot in $SYSROOT: run SEXOS_SYSROOT_PACKAGES=icu bash scripts/build_sysroot.sh" >&2; exit 1; }
mkdir -p "$WORK"
SRC=$WORK/WebKit
if [[ ! -d "$SRC/.git" ]]; then
  git clone --depth 1 --filter=blob:none --sparse -b "$BRANCH" https://github.com/WebKit/WebKit.git "$SRC"
  git -C "$SRC" sparse-checkout set Source/WTF Source/bmalloc Source/JavaScriptCore Source/cmake Source/WebCore \
    Source/ThirdParty/simdutf Source/ThirdParty/unifdef Source/ThirdParty/capstone Source/ThirdParty/gtest Source/ThirdParty/gmock Source/WebGPU Source/WebKitLegacy/Storage \
    Tools/Scripts Tools/CMake Tools/TestWebKitAPI Tools/TestRunnerShared
fi
[ -d "$SRC/Source/WebKitLegacy/Storage" ] || git -C "$SRC" sparse-checkout add Source/WebKitLegacy/Storage
echo "[webcore.build] WebKit $BRANCH at $(git -C "$SRC" rev-parse --short HEAD)"
JIT=(--jit)
ENGINE=(-DENABLE_JIT=ON -DENABLE_C_LOOP=OFF -DENABLE_DFG_JIT=ON)
if [[ "${WEBCORE_JIT:-1}" == 0 ]]; then
  JIT=()
  ENGINE=(-DENABLE_JIT=OFF -DENABLE_C_LOOP=ON -DENABLE_DFG_JIT=OFF)
fi
python3 "$ROOT/ports/jsc/sexos.py" "$SRC" "${JIT[@]}"
python3 "$ROOT/ports/webkit/sexos_port.py" "$SRC"

[[ "${WEBCORE_VIDEO:-1}" == 1 ]] && ENGINE+=(-DENABLE_VIDEO=ON)
LOOK=()
[[ "${WEBCORE_LOOKAHEAD:-0}" == 1 ]] && LOOK=(-DSEXOS_ALLOW_MISSING_PACKAGES=ON)
cmake -G Ninja -S "$SRC" -B "$WORK/build" \
  -DCMAKE_TOOLCHAIN_FILE="$ROOT/sdk/cmake/sexos-toolchain.cmake" -DSEXOS_SYSROOT="$SYSROOT" \
  -DCMAKE_BUILD_TYPE=Release -DPORT=SexOS -DDEVELOPER_MODE=OFF \
  -DSEXOS_WEB_HOST_DIR="$ROOT/ports/webkit/host" \
  "${ENGINE[@]}" "${LOOK[@]}"
[[ -f "$WORK/build/sexos-missing-packages.txt" ]] && echo "[webcore.packages] missing: $(cat "$WORK/build/sexos-missing-packages.txt")"
KEEP=()
[[ "${WEBCORE_KEEP_GOING:-0}" == 1 ]] && KEEP=(-k 0)
cmake --build "$WORK/build" --target webshot -- "${KEEP[@]}"
ls -la "$WORK"/build/lib/*.a "$WORK/build/bin/webshot"
# No key-changing instruction bytes anywhere in the program (the W^X rule of the system).
# In this much code a few call distances hold bytes the loader refuses, in any link order:
# those calls are sent by way of a jump (scripts/key_bytes_fix.py), then the scan decides.
python3 "$ROOT/scripts/key_bytes_fix.py" "$WORK/build/bin/webshot" || true
python3 "$ROOT/scripts/key_bytes.py" "$WORK/build/bin/webshot"
echo "[webcore.build] built WebCore and webshot in $WORK/build"
