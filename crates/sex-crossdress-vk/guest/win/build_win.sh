#!/usr/bin/env bash
# Builds the cell's own USER32.dll, GDI32.dll, ADVAPI32.dll and the stub DLLs of imports.txt
# (the window, display and registry calls DXVK, VKD3D and games make) for `C:\windows\system32` in a Crossdress cell.
#   build_win.sh <out directory> [mingw-w64 include directory]
# clang and lld-link with the mingw-w64 Windows headers (Ubuntu: mingw-w64-common).
# The DLLs import only KERNEL32.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
OUT="$1"
INC="${2:-/usr/share/mingw-w64/include}"
[ -f "$INC/windows.h" ] || { echo "build_win: no windows.h in $INC" >&2; exit 2; }
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
cat > "$T/kernel32.def" <<'D'
LIBRARY KERNEL32.dll
EXPORTS
SetLastError
GetTickCount
Sleep
LocalAlloc
LocalFree
GetModuleFileNameW
CreateDirectoryW
QueryPerformanceCounter
GetFileAttributesW
CreateThread
CreateEventW
SetEvent
WaitForSingleObject
CloseHandle
HeapAlloc
HeapFree
GetProcessHeap
GetCurrentThreadId
GetCurrentProcessId
WaitForMultipleObjects
D
llvm-dlltool -m i386:x86-64 -d "$T/kernel32.def" -l "$T/kernel32.lib"
CC=(clang --target=x86_64-w64-mingw32 -O1 -ffreestanding -fno-builtin -fno-stack-protector -mno-stack-arg-probe
    -mno-avx -Wall -Werror -isystem "$INC")
base=0x1C0000000
# The hand-written DLLs plus a named stub for every other call in imports.txt
# (make_stubs.py; `[crossdress.vk.stub]` lines name the ones a program calls).
# USER32 first: GDI32 reads its display size.
for d in $(python3 make_stubs.py gen imports.txt . "$T" | sed "/^user32$/d; 1i user32"); do
  objs=()
  if [ -f "$d.c" ]; then "${CC[@]}" -c "$d.c" -o "$T/$d.obj"; objs+=("$T/$d.obj"); fi
  "${CC[@]}" -c "$T/${d}_stubs.c" -o "$T/${d}_stubs.obj"; objs+=("$T/${d}_stubs.obj")
  lld-link /nologo /dll /entry:DllMain /nodefaultlib /base:$base /dynamicbase /Brepro \
    /def:"$T/$d.def" /implib:"$T/$d.lib" /out:"$T/$d.dll" "${objs[@]}" "$T/kernel32.lib" $([ "$d" = gdi32 ] && echo "$T/user32.lib")
  cp "$T/$d.dll" "$OUT/$d.dll"
  cp "$T/$d.lib" "$OUT/$d.lib"
  base=$(printf '0x%X' $((base + 0x1000000)))
done
