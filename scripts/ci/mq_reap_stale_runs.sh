#!/usr/bin/env bash
# Cancel merge_group runs whose queue group no longer exists.
#
# When the merge queue rebuilds its groups (a PR dequeued, a jump, a failure ahead),
# the old gh-readonly-queue/master/pr-N-sha refs are deleted but their runs go on. The
# waiter in merge_group_wait.sh cancels itself, but a run already past it keeps every
# gate running for a group the queue will never merge. On 2026-12-12 six such runs held
# 52 of Xaebia's 60 runners; live groups waited 2+ h for runners, their checks passed
# the queue's 150 min timeout, and PRs (1453, 1179) were ejected for nothing.
#
#   REPO=Xaebia/sexos DRY_RUN=1 bash scripts/ci/mq_reap_stale_runs.sh
set -euo pipefail
REPO="${REPO:-${GITHUB_REPOSITORY:-Xaebia/sexos}}"
DRY_RUN="${DRY_RUN:-0}"
runs=""
for st in queued in_progress waiting pending; do
  for page in 1 2 3; do
    out="$(gh api "repos/$REPO/actions/runs?event=merge_group&status=$st&per_page=100&page=$page" \
      --jq '.workflow_runs[] | "\(.id) \(.head_branch)"' </dev/null)"
    [ -n "$out" ] || break
    runs+="$out"$'\n'
  done
done
n=0
while read -r id ref; do
  [ -n "${id:-}" ] || continue
  case "$ref" in gh-readonly-queue/*) ;; *) continue ;; esac
  # 404 = the queue dropped this group. Any other error: leave the run alone.
  if gh api "repos/$REPO/git/ref/heads/$ref" --silent </dev/null 2>/tmp/reap.err; then
    continue
  fi
  grep -q "HTTP 404" /tmp/reap.err || { echo "[mq-reap] $id $ref: ref lookup failed, skipped: $(head -c 200 /tmp/reap.err)"; continue; }
  if [ "$DRY_RUN" = 1 ]; then
    echo "[mq-reap] would cancel $id ($ref: group gone)"
  else
    gh api -X POST "repos/$REPO/actions/runs/$id/cancel" --silent </dev/null \
      && echo "[mq-reap] cancelled $id ($ref: group gone)" \
      || echo "[mq-reap] cancel $id failed"
  fi
  n=$((n+1))
done <<<"$(sort -u <<<"$runs")"
echo "[mq-reap] $n stale merge_group run(s)"
