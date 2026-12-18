#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Builds WebKit's JavaScriptCore shell `jsc` as a SexOS program (ports/jsc/README.md).
#
#   ports/jsc/build_jsc.sh [WORK_DIR]
#
#   WEBKIT_BRANCH   WebKit stable branch (default webkitglib/2.54)
#   SEXOS_SYSROOT   sysroot built with SEXOS_SYSROOT_PACKAGES="icu"
#   JSC_KEEP_GOING  1 = build past errors, to list them all in one run
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
WORK=${1:-$ROOT/target/jsc}
BRANCH=${WEBKIT_BRANCH:-webkitglib/2.54}
SYSROOT=${SEXOS_SYSROOT:-$ROOT/target/sexos-sysroot}
[[ -f "$SYSROOT/lib/libc.a" ]] || { echo "no sysroot in $SYSROOT: run SEXOS_SYSROOT_PACKAGES=icu bash scripts/build_sysroot.sh" >&2; exit 1; }
mkdir -p "$WORK"
SRC=$WORK/WebKit
if [[ ! -d "$SRC/.git" ]]; then
  git clone --depth 1 --filter=blob:none --sparse -b "$BRANCH" https://github.com/WebKit/WebKit.git "$SRC"
  git -C "$SRC" sparse-checkout set Source/WTF Source/bmalloc Source/JavaScriptCore Source/cmake \
    Source/ThirdParty/simdutf Source/ThirdParty/unifdef Source/ThirdParty/capstone Source/ThirdParty/gtest Source/ThirdParty/gmock Source/WebGPU \
    Tools/Scripts Tools/CMake Tools/TestWebKitAPI Tools/TestRunnerShared
fi
echo "[jsc.build] WebKit $BRANCH at $(git -C "$SRC" rev-parse --short HEAD)"
python3 "$ROOT/ports/jsc/sexos.py" "$SRC"

# Interpreter only for now: no JIT, no WebAssembly, the system allocator.
cmake -G Ninja -S "$SRC" -B "$WORK/build" \
  -DCMAKE_TOOLCHAIN_FILE="$ROOT/sdk/cmake/sexos-toolchain.cmake" -DSEXOS_SYSROOT="$SYSROOT" \
  -DCMAKE_BUILD_TYPE=Release -DPORT=JSCOnly \
  -DENABLE_JIT=OFF -DENABLE_C_LOOP=ON -DENABLE_DFG_JIT=OFF -DENABLE_FTL_JIT=OFF \
  -DENABLE_WEBASSEMBLY=OFF -DENABLE_SAMPLING_PROFILER=OFF -DENABLE_REMOTE_INSPECTOR=OFF \
  -DUSE_SYSTEM_MALLOC=ON -DENABLE_STATIC_JSC=ON -DENABLE_API_TESTS=OFF \
  -DUSE_LIBBACKTRACE=OFF -DDEVELOPER_MODE=OFF
KEEP=()
[[ "${JSC_KEEP_GOING:-0}" == 1 ]] && KEEP=(-k 0)
cmake --build "$WORK/build" --target jsc -- "${KEEP[@]}"
"$SYSROOT/bin/x86_64-sexos-clang++" -std=c++20 -O2 -Wall -Wextra -Werror \
  -fPIC -mno-red-zone -fno-stack-protector -ffunction-sections -fdata-sections \
  -I"$WORK/build/JavaScriptCore/Headers" -I"$SRC/Source/JavaScriptCore/API" -I"$ROOT/ports/jsc" \
  -c "$ROOT/ports/jsc/sexos_jsc_bridge.cpp" -o "$WORK/build/sexos_jsc_bridge.o"
AR_BIN=$("$SYSROOT/bin/x86_64-sexos-ar" --version >/dev/null 2>&1 && echo "$SYSROOT/bin/x86_64-sexos-ar" || command -v llvm-ar)
# Static JSC splits LLInt and bytecode/JIT objects into CMake OBJECT subtargets
# (LowLevelInterpreterLib, JavaScriptCoreJIT) that CMake attaches only via
# INTERFACE_LINK_LIBRARIES; archive them so external Rust/Cargo builds get every JSC symbol.
JSC_SUB_OBJS=()
while IFS= read -r -d '' obj; do
  JSC_SUB_OBJS+=("$obj")
done < <(find \
  "$WORK/build/Source/JavaScriptCore/CMakeFiles/JavaScriptCoreJIT.dir" \
  "$WORK/build/Source/JavaScriptCore/CMakeFiles/LowLevelInterpreterLib.dir" \
  -type f \( -name '*.o' -o -name '*.obj' \) ! -name '*.pch' ! -name '*.gch' -print0 2>/dev/null || true)
if [[ ${#JSC_SUB_OBJS[@]} -eq 0 ]]; then
  echo "[jsc.build] ERROR: expected JavaScriptCoreJIT / LowLevelInterpreterLib objects under $WORK/build/Source/JavaScriptCore/CMakeFiles" >&2
  exit 1
fi
rm -f "$WORK/build/lib/libJavaScriptCoreJIT.a"
"$AR_BIN" qcs "$WORK/build/lib/libJavaScriptCoreJIT.a" "${JSC_SUB_OBJS[@]}"
"$AR_BIN" rcs "$WORK/build/lib/libsexos_jsc_bridge.a" "$WORK/build/sexos_jsc_bridge.o"
python3 "$ROOT/scripts/key_bytes.py" "$WORK/build/bin/jsc" "$WORK/build/sexos_jsc_bridge.o"
if [[ -n "${SEXOS_JSC_INSTALL_DIR:-}" ]]; then
  mkdir -p "$SEXOS_JSC_INSTALL_DIR/lib" "$SEXOS_JSC_INSTALL_DIR/include/sexos"
  cp "$WORK/build/lib/libsexos_jsc_bridge.a" "$WORK/build/lib/libJavaScriptCore.a" \
     "$WORK/build/lib/libJavaScriptCoreJIT.a" "$WORK/build/lib/libWTF.a" \
     "$WORK/build/lib/libbmalloc.a" "$SEXOS_JSC_INSTALL_DIR/lib/"
  cp "$ROOT/ports/jsc/sexos_jsc_bridge.h" "$ROOT/ports/jsc/sexos_jsc_platform.h" "$SEXOS_JSC_INSTALL_DIR/include/sexos/"
fi
echo "[jsc.build] built $WORK/build/bin/jsc and $WORK/build/lib/libsexos_jsc_bridge.a"
