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
LIST="${DOCROUNDTRIP_LIST:-$ROOT/tools/docroundtrip/corpus.txt}"
REV="$(sed -n 's/^# poi_commit = //p' "$LIST")"

_DOCROUNDTRIP_ACTIVE_TMP=""

cleanup_docroundtrip_tmp() {
  if [[ -n "${_DOCROUNDTRIP_ACTIVE_TMP:-}" ]]; then
    rm -f -- "$_DOCROUNDTRIP_ACTIVE_TMP"
    _DOCROUNDTRIP_ACTIVE_TMP=""
  fi
}

trap cleanup_docroundtrip_tmp EXIT
trap 'cleanup_docroundtrip_tmp; trap - INT; kill -INT $$' INT
trap 'cleanup_docroundtrip_tmp; trap - TERM; kill -TERM $$' TERM

require_sha256_tool() {
  if command -v sha256sum >/dev/null 2>&1 || command -v shasum >/dev/null 2>&1; then
    return 0
  fi
  echo "docroundtrip: neither sha256sum nor shasum is installed" >&2
  return 1
}

validate_docroundtrip_env() {
  local max_attempts="${DOCROUNDTRIP_MAX_ATTEMPTS:-6}"
  local sleep_scale="${DOCROUNDTRIP_SLEEP_SCALE:-1}"
  local int_re='^[1-9][0-9]*$'
  local scale_re='^([0-9]+(\.[0-9]+)?|\.[0-9]+)$'

  if ! [[ "$max_attempts" =~ $int_re ]]; then
    echo "docroundtrip: DOCROUNDTRIP_MAX_ATTEMPTS must be a positive integer (got '$max_attempts')" >&2
    return 1
  fi
  if ! [[ "$sleep_scale" =~ $scale_re ]]; then
    echo "docroundtrip: DOCROUNDTRIP_SLEEP_SCALE must be a non-negative number (got '$sleep_scale')" >&2
    return 1
  fi
}

compute_sha256() {
  local file="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -- "$file" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 -- "$file" | awk '{print $1}'
  else
    echo "docroundtrip: neither sha256sum nor shasum is installed" >&2
    return 1
  fi
}

verify_sha256() {
  local expected file actual
  expected="$(printf '%s' "$1" | tr 'A-F' 'a-f')"
  file="$2"
  [[ -f "$file" ]] || return 1
  actual="$(compute_sha256 "$file" | tr 'A-F' 'a-f')" || return 1
  actual="${actual#\\}"
  [[ -n "$actual" && "$actual" == "$expected" ]]
}

sleep_backoff() {
  local attempt="$1" scale="${DOCROUNDTRIP_SLEEP_SCALE:-1}" delay
  if [[ "$scale" == "0" || "$scale" == "0.0" ]]; then
    return 0
  fi
  if [[ "$scale" =~ ^[0-9]+$ ]]; then
    delay=$((attempt * 2 * 10#$scale))
    if (( delay > 0 )); then
      sleep "$delay"
    fi
  else
    delay="$(awk -v a="$attempt" -v s="$scale" 'BEGIN { printf "%.3f", a * 2 * s }')"
    if [[ "$delay" != "0.000" ]]; then
      sleep "$delay"
    fi
  fi
}

curl_fetch_url() {
  local curl_bin="$1" url="$2" tmp="$3" mode="$4"
  local -a base_args=(-sSfL --connect-timeout 15 --max-time 60 -o "$tmp")

  if [[ "$mode" == "api" ]]; then
    local token="${GITHUB_TOKEN:-${GH_TOKEN:-}}"
    token="${token//$'\n'/}"
    token="${token//$'\r'/}"
    if [[ -n "$token" ]]; then
      local escaped_token="${token//\\/\\\\}"
      escaped_token="${escaped_token//\"/\\\"}"
      # Pass Authorization via stdin config so the token never appears in process argv.
      printf 'header = "Accept: application/vnd.github.raw"\nheader = "Authorization: Bearer %s"\n' "$escaped_token" | \
        "$curl_bin" --config - "${base_args[@]}" "$url"
    else
      "$curl_bin" "${base_args[@]}" -H "Accept: application/vnd.github.raw" "$url"
    fi
  else
    "$curl_bin" "${base_args[@]}" "$url"
  fi
}

fetch_corpus_file() {
  local repo="$1" commit="$2" subpath="$3" tmp="$4"
  local expected_sum="${5:-}" display_path="${6:-$repo@$commit:$subpath}"
  local curl_bin="${DOCROUNDTRIP_CURL:-curl}"
  local max_attempts="${DOCROUNDTRIP_MAX_ATTEMPTS:-6}"

  validate_docroundtrip_env || return 1

  local -a urls=(
    "https://raw.githubusercontent.com/$repo/$commit/$subpath"
    "https://api.github.com/repos/$repo/contents/$subpath?ref=$commit"
    "https://github.com/$repo/raw/$commit/$subpath"
  )
  local -a modes=("raw" "api" "raw")

  local attempt idx url mode saw_checksum_mismatch=0
  for (( attempt = 1; attempt <= max_attempts; attempt++ )); do
    for idx in 0 1 2; do
      url="${urls[$idx]}"
      mode="${modes[$idx]}"
      rm -f -- "$tmp"
      if curl_fetch_url "$curl_bin" "$url" "$tmp" "$mode" && [[ -f "$tmp" ]]; then
        if [[ -z "$expected_sum" ]] || verify_sha256 "$expected_sum" "$tmp"; then
          return 0
        fi
        saw_checksum_mismatch=1
      fi
      rm -f -- "$tmp"
    done
    if (( attempt < max_attempts )); then
      sleep_backoff "$attempt"
    fi
  done

  if (( saw_checksum_mismatch == 1 )); then
    echo "docroundtrip: $display_path does not match its SHA-256" >&2
  else
    echo "docroundtrip: failed to download $display_path after $max_attempts attempts" >&2
  fi
  return 1
}

require_sha256_tool
validate_docroundtrip_env
[[ -n "$REV" ]] || { echo "docroundtrip: missing poi_commit in $LIST" >&2; exit 1; }
mkdir -p "$CACHE/$REV"

while read -r sum path name || [[ -n "${sum:-}" ]]; do
  [[ -z "${sum:-}" || "$sum" == \#* ]] && continue
  # "test-data/x.docx" is POI's at poi_commit; "owner/repo@commit:path name" is another repository's.
  if [[ "$path" == *@*:* ]]; then
    repo="${path%%@*}"
    rest="${path#*@}"
    commit="${rest%%:*}"
    subpath="${rest#*:}"
  else
    repo="apache/poi"
    commit="$REV"
    subpath="$path"
  fi

  f="$CACHE/$REV/${name:-$(basename "$subpath")}"
  if [[ ! -f "$f" ]] || ! verify_sha256 "$sum" "$f"; then
    tmp="$(mktemp "$f.part.XXXXXX")"
    _DOCROUNDTRIP_ACTIVE_TMP="$tmp"
    if ! fetch_corpus_file "$repo" "$commit" "$subpath" "$tmp" "$sum" "$path"; then
      cleanup_docroundtrip_tmp
      exit 1
    fi
    mv -f -- "$tmp" "$f"
    _DOCROUNDTRIP_ACTIVE_TMP=""
  fi
done < "$LIST"

if [[ "${DOCROUNDTRIP_FETCH_ONLY:-0}" == "1" ]]; then
  exit 0
fi

cargo run --locked --release -q -p docroundtrip -- --out "$OUT" --min-kept "${MIN_KEPT:-95}" --min-total "${MIN_TOTAL:-99}" "$CACHE/$REV"
