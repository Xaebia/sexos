#!/usr/bin/env bash
# Re-pin spec/abi_inputs.d/*.sha256 after a deliberate ABI change: one shard
# file per ABI input (<path with "/" replaced by "__">.sha256), so unrelated
# ABI edits in parallel branches never conflict in the merge queue.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mapfile -t inputs < <(sed -n '/^ABI_INPUTS=(/,/^)/{
/^ *[a-z]/p
}' scripts/entrypoint_build.sh | tr -d ' ')
(( ${#inputs[@]} > 0 )) || { echo "no ABI inputs found" >&2; exit 1; }

abi_dir="spec/abi_inputs.d"
mkdir -p "$abi_dir"

declare -A expected=()
for rel in "${inputs[@]}"; do
  shard="${rel//\//__}.sha256"
  if [[ -n "${expected[$shard]+x}" ]]; then
    echo "ABI shard name collision for $rel and ${expected[$shard]} -> $shard" >&2
    exit 1
  fi
  expected["$shard"]="$rel"
done

hashes="$(sha256sum "${inputs[@]}")"

written=0
while IFS= read -r line; do
  if [[ ! "$line" =~ ^([0-9a-f]{64})\ \ ([^[:space:]]+)$ ]]; then
    echo "unexpected sha256sum output: $line" >&2
    exit 1
  fi
  rel="${BASH_REMATCH[2]}"
  shard="${rel//\//__}.sha256"
  printf '%s\n' "$line" > "$abi_dir/$shard"
  written=$((written + 1))
done <<< "$hashes"

if (( written != ${#inputs[@]} )); then
  echo "expected to write ${#inputs[@]} ABI shards, wrote $written" >&2
  exit 1
fi

shopt -s nullglob dotglob
for existing in "$abi_dir"/*.sha256; do
  base="$(basename "$existing")"
  if [[ -z "${expected[$base]+x}" ]]; then
    rm -f "$existing"
  fi
done
shopt -u nullglob dotglob

echo "pinned ${#inputs[@]} ABI inputs in $abi_dir/"
