#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Keeps programs a CI run built AND ran on a branch of this repository, for machines that
# cannot fetch CI artifacts (the x17 is fed from git): vendor/<name>-programs-<commit>.
#   publish_programs.sh NAME PROGRAM...        (needs GH_TOKEN with contents: write)
# Each program is stripped and cut into parts of 15 MiB (PROGRAM.part00, .part01, ...);
# SHA256SUMS names the whole stripped programs and every part. To put one back together:
#   cat prism.part* > prism && sha256sum -c --ignore-missing SHA256SUMS
set -euo pipefail
name="$1"; shift
work="$(mktemp -d)"
strip="$(command -v llvm-strip-20 || command -v llvm-strip || command -v strip)"
for program in "$@"; do
  [ -f "$program" ] || { echo "no program at $program" >&2; exit 1; }
  base="$(basename "$program")"
  "$strip" -o "$work/$base" "$program"
  (cd "$work" && sha256sum "$base" >> SHA256SUMS && split -b 15M -d -a 2 "$base" "$base.part" && rm "$base" && sha256sum "$base".part* >> SHA256SUMS)
done
branch="vendor/$name-programs-${GITHUB_SHA::9}"
cd "$work"
printf 'Programs for SexOS built from %s by %s run %s, after they passed their run under QEMU.\nPut one together: cat NAME.part* > NAME && sha256sum -c --ignore-missing SHA256SUMS\n' "$GITHUB_SHA" "$GITHUB_WORKFLOW" "$GITHUB_RUN_ID" > README
git init -q -b "$branch"
git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
git add -A -f .
git commit -q -m "SexOS programs ($name) built from ${GITHUB_SHA}"
git push -f "https://x-access-token:${GH_TOKEN}@github.com/${GITHUB_REPOSITORY}" "$branch"
echo "[publish] $branch"; cat SHA256SUMS
