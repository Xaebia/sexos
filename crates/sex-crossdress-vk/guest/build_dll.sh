#!/usr/bin/env bash
# Builds vulkan-1.dll: the guest Vulkan functions as the DLL Windows programs (and DXVK,
# VKD3D) import, for Wine's loader in a Crossdress cell (`C:\windows\system32`). With a
# third argument also builds the bridge's test program against that DLL.
#   build_dll.sh <out vulkan-1.dll> [directory with vulkan/vulkan_core.h] [out vk_triangle_dll.exe]
# clang and lld-link; no Windows SDK and no C runtime. The DLL imports nothing.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
OUT="$1"
INC="${2:-/usr/include}"
EXE="${3:-}"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
# Only the Vulkan headers of that directory: never the host's C library headers.
mkdir "$T/inc"
ln -s "$INC/vulkan" "$T/inc/vulkan"
[ -d "$INC/vk_video" ] && ln -s "$INC/vk_video" "$T/inc/vk_video"
CC=(clang --target=x86_64-pc-windows-msvc -O1 -ffreestanding -fno-builtin -fno-stack-protector -mno-stack-arg-probe
    -mno-avx -Wall -Werror -DCROSSDRESS_VK_DLL -isystem "$T/inc" -I . -I test)
for f in vulkan_stubs.c vulkan_guest.c; do "${CC[@]}" -c "$f" -o "$T/$(basename "$f" .c).obj"; done
lld-link /nologo /dll /entry:_DllMainCRTStartup /nodefaultlib /base:0x180000000 /dynamicbase /Brepro \
  /def:vulkan_stubs.def /implib:"$T/vulkan-1.lib" /out:"$T/vulkan-1.dll" "$T/vulkan_stubs.obj" "$T/vulkan_guest.obj"
cp "$T/vulkan-1.dll" "$OUT"
[ -n "$EXE" ] || exit 0
llvm-dlltool -m i386:x86-64 -d ../../sex-crossdress/test/kernel32.def -l "$T/kernel32.lib"
for f in test/vk_triangle.c test/win_main.c test/mem.c; do "${CC[@]}" -c "$f" -o "$T/$(basename "$f" .c).obj"; done
lld-link /nologo /entry:start /subsystem:console /nodefaultlib /base:0x140000000 /dynamicbase /Brepro \
  /out:"$T/vk_triangle_dll.exe" "$T/vk_triangle.obj" "$T/win_main.obj" "$T/mem.obj" "$T/vulkan-1.lib" "$T/kernel32.lib"
cp "$T/vk_triangle_dll.exe" "$EXE"
