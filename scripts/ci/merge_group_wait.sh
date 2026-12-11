#!/usr/bin/env bash
# merge_group_wait.sh — run at the start of a merge_group CI run.
#
# GitHub's merge queue starts one run per queued PR; entry k's branch holds entries
# 1..k, and with "merge when the last run passes" (HEADGREEN) only the deepest entry's
# run decides. Running every gate for every entry would spend ~30 runners per PR, so:
#
#   * the run whose branch is the deepest in the queue goes on and runs every gate;
#   * a shallower one waits on one runner until one of:
#     - a deeper entry's `build` check passed: that branch holds this one, so this run
#       passes too without repeating the gates (MQ_MIRROR=1 -> scope mirror). GitHub
#       merges entries in order and waits for each entry's own `build`, so a shallow
#       run that only waited timed out (2026-12-06: #1198 waited 145 minutes after
#       #1176's group passed, then failed and left the queue);
#     - its branch disappears (merged with a deeper group, or the queue was rebuilt):
#       the run cancels itself;
#     - it becomes the deepest (a deeper entry failed and left): it runs every gate.
#
# Env: GH_TOKEN (checks: read, actions: write), REPO, RUN_ID, REF (the group branch),
# POLL (seconds, default 60). Writes MQ_MIRROR=1 to $GITHUB_ENV when a deeper entry passed.
set -euo pipefail
POLL="${POLL:-60}"
me="refs/heads/$REF"
cancel() {
  echo "[merge-group] $1: cancelling this run"
  gh api -X POST "repos/$REPO/actions/runs/$RUN_ID/cancel" >/dev/null || true
  sleep 300; exit 1
}
first=1
while :; do
  refs="$(git ls-remote origin 'refs/heads/gh-readonly-queue/*')"
  mysha="$(awk -v r="$me" '$2 == r {print $1}' <<<"$refs")"
  [ -n "$mysha" ] || cancel "group $REF no longer exists"
  git fetch -q --depth=60 origin "$mysha" 2>/dev/null || true
  deeper=""
  while read -r sha ref; do
    [ -n "$sha" ] && [ "$ref" != "$me" ] || continue
    git cat-file -e "$sha^{commit}" 2>/dev/null || git fetch -q --depth=60 origin "$sha" 2>/dev/null || continue
    git merge-base --is-ancestor "$mysha" "$sha" 2>/dev/null || continue
    deeper="$ref"
    verdict="$(gh api "repos/$REPO/commits/$sha/check-runs?check_name=build&per_page=20" \
      --jq 'if any(.check_runs[]; .conclusion == "success") then "success" else "" end' 2>/dev/null || true)"
    if [ "$verdict" = success ]; then
      echo "[merge-group] ${ref#refs/heads/} holds $REF and its build passed: this entry passes with it"
      echo "MQ_MIRROR=1" >> "${GITHUB_ENV:-/dev/null}"
      exit 0
    fi
  done <<<"$refs"
  if [ -z "$deeper" ]; then
    echo "[merge-group] $REF is the deepest entry: running every gate"
    exit 0
  fi
  [ "$first" = 0 ] || echo "[merge-group] $REF waits: ${deeper#refs/heads/} holds it and runs the gates"
  first=0
  sleep "$POLL"
done
