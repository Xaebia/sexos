#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Round-trips 27 real docx/xlsx/pptx files (Apache POI test data, including 7 tracked-changes/comments docx) and 27 real PDFs (forms, encrypted files)
# (pdf.js, pdf-lib and pypdf test files, 7 of them encrypted), all pinned in tools/docroundtrip/corpus.txt by
# commit and SHA-256, through the engines Assuit, Spreadeagle, Burlesque and Vellum use
# (PDFs: every field filled, saved as an incremental update, signed, read back by lopdf
# and hayro), and
# fails when any file keeps less than MIN_KEPT percent of its facts (default 95; all 54
# keep 100% since Burlesque has charts and Assuit keeps revisions & comments) or all of them together less than MIN_TOTAL
# percent (default 99). Chart facts include every series name, category and number.
#   scripts/docroundtrip.sh [OUT_DIR]      report in OUT_DIR/report.md (default docroundtrip-out)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-docroundtrip-out}"
CACHE="${DOCROUNDTRIP_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/sexos-docroundtrip}"
LIST="$ROOT/tools/docroundtrip/corpus.txt"
REV="$(sed -n 's/^# poi_commit = //p' "$LIST")"
mkdir -p "$CACHE/$REV"
while read -r sum path name; do
  [[ -z "$sum" || "$sum" == \#* ]] && continue
  # "test-data/x.docx" is POI's at poi_commit; "owner/repo@commit:path name" is another repository's.
  if [[ "$path" == *@*:* ]]; then
    repo="${path%%@*}"; rest="${path#*@}"; url="https://raw.githubusercontent.com/$repo/${rest%%:*}/${rest#*:}"
  else
    url="https://raw.githubusercontent.com/apache/poi/$REV/$path"
  fi
  f="$CACHE/$REV/${name:-$(basename "$path")}"
  if [[ ! -f "$f" ]] || ! echo "$sum  $f" | sha256sum -c --status; then
    for i in 1 2 3 4; do
      curl -sSfL -o "$f.part" "$url" && break
      sleep $((i * 2))
    done
    echo "$sum  $f.part" | sha256sum -c --status || { echo "docroundtrip: $path does not match its SHA-256" >&2; exit 1; }
    mv "$f.part" "$f"
  fi
done < "$LIST"
cargo run --locked --release -q -p docroundtrip -- --out "$OUT" --min-kept "${MIN_KEPT:-95}" --min-total "${MIN_TOTAL:-99}" "$CACHE/$REV"
