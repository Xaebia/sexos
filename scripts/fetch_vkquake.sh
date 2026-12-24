#!/usr/bin/env bash
# Fetches the first Windows game of Crossdress lane P12 into a cache folder and prints
# it: vkQuake's own Windows build (GPL-2.0, unmodified, with its SDL2 and codec DLLs) and
# the shareware episode of Quake (id1/pak0.pak, version 1.06).
#
# Nothing of this is in the repository or in a SexOS image: it is fetched to run and
# measure the game. Pinned by SHA-256. vkQuake: release 1.32.2 of
# https://github.com/Novum/vkQuake. The shareware pak0.pak is id Software's free episode
# (its licence allows copying the unmodified shareware version); the pinned bytes are the
# well-known 1.06 file (MD5 5906e5998fc3d896ddaf5e6a62e03abb), from a public mirror.
# Listed in docs/BRIDGE_LEDGER.md's foreign-code table.
#
# Usage: scripts/fetch_vkquake.sh [DIR]   (default: ~/.cache/sexos/vkquake-1.32.2)
#   then: run crossdress-vk --wine <crossdress-win> --game <DIR> <DIR>/vkQuake.exe
set -euo pipefail
VERSION="1.32.2"
URL="https://github.com/Novum/vkQuake/releases/download/${VERSION}/vkquake-${VERSION}_win64.zip"
SHA256="ff0d2d1ea41151c3dcdf46ac0e2709a55d5dfbd3689ccd7ac40ba25ac93f8950"
PAK_URL="https://raw.githubusercontent.com/pweil-/origin-quake/master/id1/pak0.pak"
PAK_SHA256="35a9c55e5e5a284a159ad2a62e0e8def23d829561fe2f54eb402dbc0a9a946af"
DIR="${1:-${XDG_CACHE_HOME:-$HOME/.cache}/sexos/vkquake-${VERSION}}"
if [[ -f "$DIR/vkQuake.exe" && -f "$DIR/id1/pak0.pak" && -f "$DIR/.done-$SHA256" ]]; then echo "$DIR"; exit 0; fi
mkdir -p "$DIR/id1"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
get() { # <url> <sha256> <file>; bounded: a stalled download must not hang a gate
  curl -fsSL --connect-timeout 20 --max-time 300 --retry 2 -o "$3" "$1" >&2 || { echo "[fetch_vkquake] FAIL could not download $1" >&2; exit 1; }
  echo "$2  $3" | sha256sum -c --quiet - >&2 || { echo "[fetch_vkquake] FAIL $1 is not the pinned file" >&2; exit 1; }
}
get "$URL" "$SHA256" "$T/vkquake.zip"
get "$PAK_URL" "$PAK_SHA256" "$T/pak0.pak"
unzip -q -o "$T/vkquake.zip" -d "$DIR"
cp "$T/pak0.pak" "$DIR/id1/pak0.pak"
touch "$DIR/.done-$SHA256"
echo "$DIR"
