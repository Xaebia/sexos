#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Builds WebKit's JavaScriptCore shell `jsc` as a SexOS program (ports/jsc/README.md).
#
#   ports/jsc/build_jsc.sh [WORK_DIR]
#
#   WEBKIT_BRANCH   WebKit stable branch (default webkitglib/2.54)
#   SEXOS_SYSROOT   sysroot built with SEXOS_SYSROOT_PACKAGES="icu"
#   JSC_KEEP_GOING  1 = build past errors, to list them all in one run
#   JSC_JIT         1 = with the baseline and DFG JIT (code pages through SEAL/OPEN)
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
JIT=()
[[ "${JSC_JIT:-0}" == 1 ]] && JIT=(--jit)
python3 "$ROOT/ports/jsc/sexos.py" "$SRC" "${JIT[@]}"

# abort() says where it was called from (sexos_abort.c).
"$SYSROOT/bin/x86_64-sexos-clang" -O1 -fno-omit-frame-pointer -c "$ROOT/ports/jsc/sexos_abort.c" -o "$WORK/sexos_abort.o"

# No WebAssembly, the system allocator. Interpreter only unless JSC_JIT=1.
ENGINE=(-DENABLE_JIT=OFF -DENABLE_C_LOOP=ON -DENABLE_DFG_JIT=OFF)
[[ "${JSC_JIT:-0}" == 1 ]] && ENGINE=(-DENABLE_JIT=ON -DENABLE_C_LOOP=OFF -DENABLE_DFG_JIT=ON)
cmake -G Ninja -S "$SRC" -B "$WORK/build" \
  -DCMAKE_TOOLCHAIN_FILE="$ROOT/sdk/cmake/sexos-toolchain.cmake" -DSEXOS_SYSROOT="$SYSROOT" \
  -DCMAKE_BUILD_TYPE=Release -DPORT=JSCOnly \
  "${ENGINE[@]}" -DENABLE_FTL_JIT=OFF \
  -DENABLE_WEBASSEMBLY=OFF -DENABLE_SAMPLING_PROFILER=OFF -DENABLE_REMOTE_INSPECTOR=OFF \
  -DUSE_SYSTEM_MALLOC=ON -DENABLE_STATIC_JSC=ON -DENABLE_API_TESTS=OFF \
  -DUSE_LIBBACKTRACE=OFF -DDEVELOPER_MODE=OFF \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,--wrap=abort $WORK/sexos_abort.o"
KEEP=()
[[ "${JSC_KEEP_GOING:-0}" == 1 ]] && KEEP=(-k 0)
cmake --build "$WORK/build" --target jsc -- "${KEEP[@]}"
python3 "$ROOT/scripts/key_bytes.py" "$WORK/build/bin/jsc"
echo "[jsc.build] built $WORK/build/bin/jsc"
