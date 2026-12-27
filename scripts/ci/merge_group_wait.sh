#!/usr/bin/env bash
# merge_group_wait.sh — run at the start of a merge_group CI run.
#
# GitHub's merge queue starts one run per queued PR; entry k's branch holds entries
# 1..k, and with "merge when the last run passes" (HEADGREEN) only the deepest entry's
# run decides. Running every gate for every entry would spend ~30 runners per PR, so:
#
#   * the runs of the TWO deepest entries go on and run every gate (MQ_RUNNERS, default
#     2): if the deepest fails, the second's result is already on its way instead of
#     starting a fresh 80-minute run that overshoots the queue's 150-minute check
#     timeout (2026-12-11: #1147, deepest, failed at 03:19; #1180 only then started its
#     gates, and #1200/#1418/#1180 all timed out at 04:20 and left the queue);
#   * a shallower one waits on one runner until one of:
#     - a deeper entry's `build` check passed: that branch holds this one, so this run
#       passes too without repeating the gates (MQ_MIRROR=1 -> scope mirror). GitHub
#       merges entries in order and waits for each entry's own `build`, so a shallow
#       run that only waited timed out (2026-12-06: #1198 waited 145 minutes after
#       #1176's group passed, then failed and left the queue);
#     - its branch disappears (merged with a deeper group, or the queue was rebuilt):
#       the run cancels itself;
#     - it becomes one of the two deepest, counting a deeper entry whose `build` already
#       failed as gone: it runs every gate at once.
#   * the entry at queue position MQ_ANCHOR (default 4, 0 = off) also runs every gate:
#     when it passes, the entries ahead of it and itself merge while the deeper ones are
#     still testing, so one bad PR deep in the line no longer holds back the front
#     (2026-12-22: nothing landed for 15 hours while the two deepest groups failed in turn).
#   * a run that has waited MQ_MAX_WAIT minutes (default 120) runs every gate itself: when
#     the deeper groups keep being rebuilt (dequeues, jumps), a waiter never sees a deeper
#     result, hits the job time limit untested and GitHub drops its PR as CI_FAILURE
#     (2026-12-26: #1865 waited 5 hours at the front of the queue and was removed).
#     120 minutes of waiting plus a full run (~3 hours) stays inside the queue's 360.
#
# Env: GH_TOKEN (checks: read, actions: write), REPO, RUN_ID, REF (the group branch),
# POLL (seconds, default 60). Writes MQ_MIRROR=1 to $GITHUB_ENV when a deeper entry passed.
set -euo pipefail
POLL="${POLL:-60}"
MQ_RUNNERS="${MQ_RUNNERS:-2}"
MQ_ANCHOR="${MQ_ANCHOR:-4}"
MQ_MAX_WAIT="${MQ_MAX_WAIT:-120}"
started="$(date +%s)"
me="refs/heads/$REF"
cancel() {
  echo "[merge-group] $1: cancelling this run"
  gh api -X POST "repos/$REPO/actions/runs/$RUN_ID/cancel" >/dev/null || true
  sleep 300; exit 1
}
first=1
while :; do
  # A network blip (GitHub 503s, 2026-12-18 ~19:55-21:30Z) must not fail the wait: exit
  # 128 from ls-remote killed 1542's waiter after an hour. Try again next poll.
  if ! refs="$(git ls-remote origin 'refs/heads/gh-readonly-queue/*')"; then
    echo "[merge-group] git ls-remote failed; trying again in ${POLL}s"
    sleep "$POLL"; continue
  fi
  mysha="$(awk -v r="$me" '$2 == r {print $1}' <<<"$refs")"
  [ -n "$mysha" ] || cancel "group $REF no longer exists"
  git fetch -q --depth=60 origin "$mysha" 2>/dev/null || true
  deeper="";ndeeper=0;nahead=0;alive=0;failed=""
  while read -r sha ref; do
    [ -n "$sha" ] && [ "$ref" != "$me" ] || continue
    git cat-file -e "$sha^{commit}" 2>/dev/null || git fetch -q --depth=60 origin "$sha" 2>/dev/null || continue
    if git merge-base --is-ancestor "$sha" "$mysha" 2>/dev/null; then nahead=$((nahead+1)); continue; fi
    git merge-base --is-ancestor "$mysha" "$sha" 2>/dev/null || continue
    deeper="$ref";ndeeper=$((ndeeper+1))
    verdict="$(gh api "repos/$REPO/commits/$sha/check-runs?check_name=build&per_page=20" \
      --jq 'if any(.check_runs[]; .conclusion == "success") then "success" elif any(.check_runs[]; .conclusion == "failure") then "failure" else "" end' 2>/dev/null || true)"
    if [ "$verdict" = success ]; then
      echo "[merge-group] ${ref#refs/heads/} holds $REF and its build passed: this entry passes with it"
      echo "MQ_MIRROR=1" >> "${GITHUB_ENV:-/dev/null}"
      exit 0
    fi
    if [ "$verdict" = failure ]; then failed="$ref"; else alive=$((alive+1)); fi
  done <<<"$refs"
  if [ "$MQ_ANCHOR" -gt 0 ] && [ $((nahead+1)) -eq "$MQ_ANCHOR" ]; then
    echo "[merge-group] $REF is queue entry $MQ_ANCHOR (the anchor): running every gate so the front can land"
    exit 0
  fi
  if [ "$ndeeper" -lt "$MQ_RUNNERS" ]; then
    echo "[merge-group] $REF is among the $MQ_RUNNERS deepest entries ($ndeeper deeper): running every gate"
    exit 0
  fi
  # A deeper entry failed: it no longer counts, so the next one up starts its gates now
  # instead of after GitHub removes the failed entry (minutes to an hour later).
  if [ -n "$failed" ] && [ "$alive" -lt "$MQ_RUNNERS" ]; then
    echo "[merge-group] ${failed#refs/heads/} holds $REF and its build failed ($alive deeper still running): running every gate now"
    exit 0
  fi
  waited=$(( ($(date +%s) - started) / 60 ))
  if [ "$waited" -ge "$MQ_MAX_WAIT" ]; then
    echo "[merge-group] $REF waited ${waited} min (limit $MQ_MAX_WAIT) without a deeper result: running every gate"
    exit 0
  fi
  [ "$first" = 0 ] || echo "[merge-group] $REF waits: ${deeper#refs/heads/} holds it and runs the gates"
  first=0
  sleep "$POLL"
done
