#!/usr/bin/env bash
# Builds vk_triangle.exe: the bridge's test program as a 64-bit Windows program with the
# guest Vulkan functions linked in (the same objects vulkan-1.dll is made of), using
# clang and lld-link. No Windows SDK and no C runtime.
#   build.sh <out.exe> [directory with vulkan/vulkan_core.h]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
OUT="$1"
INC="${2:-/usr/include}"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
# Only the Vulkan headers of that directory: never the host's C library headers.
mkdir "$T/inc"
ln -s "$INC/vulkan" "$T/inc/vulkan"
[ -d "$INC/vk_video" ] && ln -s "$INC/vk_video" "$T/inc/vk_video"
llvm-dlltool -m i386:x86-64 -d ../../../sex-crossdress/test/kernel32.def -l "$T/kernel32.lib"
for f in vk_triangle.c win_main.c ../vulkan_stubs.c ../vulkan_guest.c; do
  clang --target=x86_64-pc-windows-msvc -O1 -ffreestanding -fno-builtin -fno-stack-protector -mno-stack-arg-probe \
    -mno-avx -Wall -Werror -isystem "$T/inc" -I .. -I . -c "$f" -o "$T/$(basename "$f" .c).obj"
done
lld-link /nologo /entry:start /subsystem:console /nodefaultlib /base:0x140000000 /dynamicbase /Brepro \
  /out:"$OUT" "$T/vk_triangle.obj" "$T/win_main.obj" "$T/vulkan_stubs.obj" "$T/vulkan_guest.obj" "$T/kernel32.lib"
