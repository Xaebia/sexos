#!/usr/bin/env bash
# Fetches the second Windows game of Crossdress lane P12 into a cache folder and prints
# it: DevilutionX's own Windows build (unmodified, with its SDL2 and other DLLs) and the
# shareware data of Diablo (spawn.mpq).
#
# Nothing of this is in the repository or in a SexOS image: it is fetched to run and
# measure the game. Pinned by SHA-256. DevilutionX: release 1.5.5 of
# https://github.com/diasurgical/DevilutionX (its licence texts are in the zip, folder LICENSE). The
# shareware spawn.mpq is the free demo data of Diablo, as the DevilutionX project
# publishes it (github.com/diasurgical/devilutionx-assets, release v4).
# Listed in docs/BRIDGE_LEDGER.md's foreign-code table.
#
# The game draws with SDL2's Direct3D 9 renderer, so it runs on DXVK's d3d9.dll.
#
# Usage: scripts/fetch_devilutionx.sh [DIR]   (default: ~/.cache/sexos/devilutionx-1.5.5)
#   then: run crossdress-vk --wine <crossdress-win> --game <DIR> <DIR>/devilutionx.exe
set -euo pipefail
VERSION="1.5.5"
URL="https://github.com/diasurgical/DevilutionX/releases/download/${VERSION}/devilutionx-windows-x86_64.zip"
SHA256="a20cfb62cd611f76aac78f9bf09a28f57794fbfe63ae6da9245deca446680b2b"
MPQ_URL="https://github.com/diasurgical/devilutionx-assets/releases/download/v4/spawn.mpq"
MPQ_SHA256="64427cd7c1ba904eaa2e0031c16a6b136d0ecef9abc888c5ff8344b459356e38"
DIR="${1:-${XDG_CACHE_HOME:-$HOME/.cache}/sexos/devilutionx-${VERSION}}"
if [[ -f "$DIR/devilutionx.exe" && -f "$DIR/spawn.mpq" && -f "$DIR/.done-$SHA256" ]]; then echo "$DIR"; exit 0; fi
mkdir -p "$DIR"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
get() { # <url> <sha256> <file>; bounded: a stalled download must not hang a gate
  curl -fsSL --connect-timeout 20 --max-time 300 --retry 2 -o "$3" "$1" >&2 || { echo "[fetch_devilutionx] FAIL could not download $1" >&2; exit 1; }
  echo "$2  $3" | sha256sum -c --quiet - >&2 || { echo "[fetch_devilutionx] FAIL $1 is not the pinned file" >&2; exit 1; }
}
get "$URL" "$SHA256" "$T/devilutionx.zip"
get "$MPQ_URL" "$MPQ_SHA256" "$T/spawn.mpq"
unzip -q -o "$T/devilutionx.zip" -d "$T/x"
# The zip holds one folder, devilutionx/.
cp -r "$T/x/devilutionx/." "$DIR/"
cp "$T/spawn.mpq" "$DIR/spawn.mpq"
touch "$DIR/.done-$SHA256"
echo "$DIR"
