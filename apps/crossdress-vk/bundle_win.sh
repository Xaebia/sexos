#!/usr/bin/env bash
# Puts together the Windows side `crossdress-vk --wine <dir>` reads: Wine's PE DLLs and
# NLS tables, DXVK's DLLs, the bridge's vulkan-1.dll, the cell's own USER32, GDI32 and
# ADVAPI32, and the test programs.
#   bundle_win.sh <out directory> [directory with vulkan/vulkan_core.h] [mingw-w64 include directory]
# On the x17: copy the folder to the data disk, then
#   run crossdress-vk --wine /data/crossdress-win /data/crossdress-win/d3d11_triangle.exe
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
OUT="$1"
VK_INC="${2:-/usr/include}"
MINGW_INC="${3:-/usr/share/mingw-w64/include}"
mkdir -p "$OUT"
WINE="$(bash "$ROOT/scripts/fetch_wine_pe.sh")"
DXVK="$(bash "$ROOT/scripts/fetch_dxvk.sh")"
cp "$WINE"/*.dll "$WINE"/*.nls "$OUT/"
cp "$DXVK/d3d11.dll" "$DXVK/dxgi.dll" "$DXVK/d3d9.dll" "$OUT/"
G="$ROOT/crates/sex-crossdress-vk/guest"
bash "$G/build_dll.sh" "$OUT/vulkan-1.dll" "$VK_INC" "$OUT/vk_triangle_dll.exe"
bash "$G/win/build_win.sh" "$OUT" "$MINGW_INC"
bash "$G/test/build_d3d11.sh" "$OUT" "$OUT" "$MINGW_INC"
rm -f "$OUT"/*.lib
# The names, for where the folder cannot be listed.
(cd "$OUT" && ls *.dll *.nls > files.txt)
(cd "$OUT" && sha256sum *.dll *.nls *.exe > SHA256SUMS)
echo "crossdress-win: $(ls "$OUT" | wc -l) files, $(du -sk "$OUT" | cut -f1) KiB"
