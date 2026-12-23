#!/usr/bin/env bash
# Rebuilds wine_threads.exe (threads test program, run on Wine's kernel32) from wine_threads.c with clang and
# lld-link. No Windows SDK and no C runtime: the KERNEL32 import library is made from
# kernel32_threads.def. The output is deterministic (/Brepro), so the gate can compare it.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
OUT="${1:-wine_threads.exe}"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
llvm-dlltool -m i386:x86-64 -d kernel32_threads.def -l "$T/kernel32.lib"
clang --target=x86_64-pc-windows-msvc -O1 -ffreestanding -fno-builtin -fno-stack-protector \
  -mno-avx -c wine_threads.c -o "$T/wine_threads.obj"
lld-link /nologo /entry:start /subsystem:console /nodefaultlib /base:0x140000000 /dynamicbase \
  /Brepro /out:"$T/wine_threads.exe" "$T/wine_threads.obj" "$T/kernel32.lib"
cp "$T/wine_threads.exe" "$OUT"
