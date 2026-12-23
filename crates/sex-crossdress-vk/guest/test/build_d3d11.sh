#!/usr/bin/env bash
# Builds the Direct3D 11 test programs against DXVK's d3d11.dll and the cell's USER32.
#   build_d3d11.sh <out directory> <directory with user32.lib (guest/win/build_win.sh)> [mingw-w64 include directory]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
OUT="$1"; WIN="$2"
INC="${3:-/usr/share/mingw-w64/include}"
[ -f "$INC/d3d11.h" ] || { echo "build_d3d11: no d3d11.h in $INC" >&2; exit 2; }
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
cat > "$T/kernel32.def" <<'D'
LIBRARY KERNEL32.dll
EXPORTS
GetStdHandle
WriteFile
ExitProcess
GetLastError
D
cat > "$T/d3d11.def" <<'D'
LIBRARY d3d11.dll
EXPORTS
D3D11CreateDeviceAndSwapChain
D3D11CreateDevice
D
llvm-dlltool -m i386:x86-64 -d "$T/kernel32.def" -l "$T/kernel32.lib"
llvm-dlltool -m i386:x86-64 -d "$T/d3d11.def" -l "$T/d3d11.lib"
CC=(clang --target=x86_64-w64-mingw32 -O1 -ffreestanding -fno-builtin -fno-stack-protector -mno-stack-arg-probe
    -mno-avx -Wall -Werror -isystem "$INC")
for p in d3d11_clear d3d11_triangle d3d11_spin; do
  "${CC[@]}" -c "$p.c" -o "$T/$p.obj"
  "${CC[@]}" -c mem.c -o "$T/mem.obj"
  lld-link /nologo /entry:start /subsystem:console /nodefaultlib /base:0x140000000 /dynamicbase /Brepro \
    /out:"$T/$p.exe" "$T/$p.obj" "$T/mem.obj" "$T/d3d11.lib" "$WIN/user32.lib" "$T/kernel32.lib"
  cp "$T/$p.exe" "$OUT/$p.exe"
done
