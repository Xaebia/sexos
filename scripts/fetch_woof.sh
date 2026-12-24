#!/usr/bin/env bash
# Fetches the third Windows game of Crossdress lane P12 into a cache folder and prints
# it: Woof!'s own Windows build (a Doom engine, GPL-2.0, unmodified) with the Freedoom
# levels (freedoom2.wad, BSD-3-Clause), and VKD3D-Proton's Direct3D 12 DLLs (LGPL-2.1,
# unmodified) beside the game's program, where Windows looks for a program's DLLs first.
#
# Nothing of this is in the repository or in a SexOS image: it is fetched to run and
# measure the game. Pinned by SHA-256, each from its project's own release page:
# github.com/fabiangreffrath/woof (15.2.0), github.com/freedoom/freedoom (0.13.0),
# github.com/HansKristian-Work/vkd3d-proton (2.14.1).
# Listed in docs/BRIDGE_LEDGER.md's foreign-code table.
#
# Woof! draws with SDL2's renderer. With SDL_RENDER_DRIVER=direct3d12 that is Direct3D 12,
# which VKD3D-Proton's d3d12.dll and d3d12core.dll turn into Vulkan.
# SDL 2.30 asks the swap chain to set a rotation when Windows is 8 or newer and DXVK's
# DXGI (2.5.3) refuses that, so the game is told Windows 7 (`--winver win7`).
#
# Usage: scripts/fetch_woof.sh [DIR]   (default: ~/.cache/sexos/woof-15.2.0)
#   then: run crossdress-vk --wine <crossdress-win> --game <DIR> --winver win7
#           --env SDL_RENDER_DRIVER=direct3d12 <DIR>/woof.exe
set -euo pipefail
WOOF_URL="https://github.com/fabiangreffrath/woof/releases/download/woof_15.2.0/Woof-15.2.0-win64.zip"
WOOF_SHA256="0cdf5c49c464e167c0af6cf4016c89b7871d43101217e7ce64021be445b86364"
FD_URL="https://github.com/freedoom/freedoom/releases/download/v0.13.0/freedoom-0.13.0.zip"
FD_SHA256="3f9b264f3e3ce503b4fb7f6bdcb1f419d93c7b546f4df3e874dd878db9688f59"
VKD3D_URL="https://github.com/HansKristian-Work/vkd3d-proton/releases/download/v2.14.1/vkd3d-proton-2.14.1.tar.zst"
VKD3D_SHA256="ac70ccfe01d610b51ca67a0a44e4f24f5da29c665facc0c2faf47e0818d23168"
DIR="${1:-${XDG_CACHE_HOME:-$HOME/.cache}/sexos/woof-15.2.0}"
if [[ -f "$DIR/woof.exe" && -f "$DIR/freedoom2.wad" && -f "$DIR/d3d12core.dll" && -f "$DIR/.done-$WOOF_SHA256" ]]; then echo "$DIR"; exit 0; fi
command -v zstd >/dev/null || { echo "[fetch_woof] FAIL zstd is needed to unpack VKD3D-Proton" >&2; exit 1; }
mkdir -p "$DIR"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
get() { # <url> <sha256> <file>; bounded: a stalled download must not hang a gate
  curl -fsSL --connect-timeout 20 --max-time 300 --retry 2 -o "$3" "$1" >&2 || { echo "[fetch_woof] FAIL could not download $1" >&2; exit 1; }
  echo "$2  $3" | sha256sum -c --quiet - >&2 || { echo "[fetch_woof] FAIL $1 is not the pinned file" >&2; exit 1; }
}
get "$WOOF_URL" "$WOOF_SHA256" "$T/woof.zip"
get "$FD_URL" "$FD_SHA256" "$T/freedoom.zip"
get "$VKD3D_URL" "$VKD3D_SHA256" "$T/vkd3d.tar.zst"
unzip -q -o "$T/woof.zip" -d "$T/w"
unzip -q -o "$T/freedoom.zip" -d "$T/f"
mkdir "$T/v" && tar --zstd -xf "$T/vkd3d.tar.zst" -C "$T/v"
cp -r "$T/w/Woof-15.2.0-win64/." "$DIR/"
cp "$T/f/freedoom-0.13.0/freedoom2.wad" "$DIR/freedoom2.wad"
cp "$T/v/vkd3d-proton-2.14.1/x64/d3d12.dll" "$T/v/vkd3d-proton-2.14.1/x64/d3d12core.dll" "$DIR/"
touch "$DIR/.done-$WOOF_SHA256"
echo "$DIR"
