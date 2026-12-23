#!/usr/bin/env bash
# Fetches DXVK's 64-bit DLLs (Direct3D 8 to 11 on Vulkan, zlib licence) into a cache
# folder and prints it. Crossdress lane P12: Windows games on Mesa NVK.
#
# Pinned: DXVK 2.5.3, the project's own release archive. Its source is the tag v2.5.3 of
# https://github.com/doitsujin/dxvk, listed in docs/BRIDGE_LEDGER.md's foreign-code table.
#
# Usage: scripts/fetch_dxvk.sh [DIR]   (default: ~/.cache/sexos/dxvk-2.5.3)
set -euo pipefail
VERSION="2.5.3"
URL="https://github.com/doitsujin/dxvk/releases/download/v${VERSION}/dxvk-${VERSION}.tar.gz"
SHA256="d8e6ef7d1168095165e1f8a98c7d5a4485b080467bb573d2a9ef3e3d79ea1eb8"
DLLS=(d3d11 dxgi d3d10core d3d9 d3d8)
DIR="${1:-${XDG_CACHE_HOME:-$HOME/.cache}/sexos/dxvk-${VERSION}}"
have=1
for d in "${DLLS[@]}"; do [[ -f "$DIR/$d.dll" ]] || have=0; done
if [[ $have == 1 && -f "$DIR/.done-$SHA256" ]]; then echo "$DIR"; exit 0; fi
mkdir -p "$DIR"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
# Bounded: a stalled download must not hang a gate.
curl -fsSL --connect-timeout 20 --max-time 240 --retry 2 -o "$T/dxvk.tar.gz" "$URL" >&2 \
  || { echo "[fetch_dxvk] FAIL could not download $URL" >&2; exit 1; }
echo "$SHA256  $T/dxvk.tar.gz" | sha256sum -c --quiet - >&2 || { echo "[fetch_dxvk] FAIL the archive is not the pinned one" >&2; exit 1; }
tar -xzf "$T/dxvk.tar.gz" -C "$T"
for d in "${DLLS[@]}"; do cp "$T/dxvk-${VERSION}/x64/$d.dll" "$DIR/$d.dll"; done
touch "$DIR/.done-$SHA256"
echo "$DIR"
