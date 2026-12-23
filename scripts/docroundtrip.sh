#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Round-trips 20 real docx/xlsx/pptx files (tools/docroundtrip/corpus.txt, Apache POI test
# data at a pinned commit) through the engines Assuit, Spreadeagle and Burlesque use, and
# fails when any file keeps less than MIN_KEPT percent of its facts (default 95; all 20
# keep 100% since Burlesque has charts) or all of them together less than MIN_TOTAL
# percent (default 99). Chart facts include every series name, category and number.
#   scripts/docroundtrip.sh [OUT_DIR]      report in OUT_DIR/report.md (default docroundtrip-out)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-docroundtrip-out}"
CACHE="${DOCROUNDTRIP_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/sexos-docroundtrip}"
LIST="$ROOT/tools/docroundtrip/corpus.txt"
REV="$(sed -n 's/^# poi_commit = //p' "$LIST")"
mkdir -p "$CACHE/$REV"
while read -r sum path; do
  [[ -z "$sum" || "$sum" == \#* ]] && continue
  f="$CACHE/$REV/$(basename "$path")"
  if [[ ! -f "$f" ]] || ! echo "$sum  $f" | sha256sum -c --status; then
    for i in 1 2 3 4; do
      curl -sSfL -o "$f.part" "https://raw.githubusercontent.com/apache/poi/$REV/$path" && break
      sleep $((i * 2))
    done
    echo "$sum  $f.part" | sha256sum -c --status || { echo "docroundtrip: $path does not match its SHA-256" >&2; exit 1; }
    mv "$f.part" "$f"
  fi
done < "$LIST"
cargo run --locked --release -q -p docroundtrip -- --out "$OUT" --min-kept "${MIN_KEPT:-95}" --min-total "${MIN_TOTAL:-99}" "$CACHE/$REV"
