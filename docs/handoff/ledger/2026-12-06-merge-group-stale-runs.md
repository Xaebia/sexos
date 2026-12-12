# Merge queue: cancel replaced group runs (2026-12-06)

Why: the merge queue tests entry k on a branch holding entries 1..k. When master moves
outside the queue (a direct merge) or an entry leaves, GitHub replaces the branches, but
the old runs stay queued and later take ~30 runners each for results nobody reads. On
2026-12-06 twelve such runs were cancelled by hand (07:16-08:15 and 08:15 batches).

Change: ci.yml's `changes` job (permissions contents read, actions write) first checks, on
merge_group events, that its group branch still exists; if not it cancels its own run.
Also: /mnt/project-files/ci/fork_gate.sh `merge` refuses while the merge queue is on
(FORCE=1 overrides): #1165's direct merge at 09:03 restarted every queued group.

## Only the deepest entry tests (11:50 UTC)
With build concurrency 8 the queue started 8 full runs (~30 jobs each, 240 jobs) on a
60-runner pool, so every run crawled (224 jobs queued at 11:43), and a direct merge at
11:12 (#1094) rebuilt the queue and threw them away. Now scripts/ci/merge_group_wait.sh
runs first in `changes` on merge_group: the deepest entry (its branch holds every entry
ahead of it) runs every gate; shallower entries wait on one runner (git ls-remote, no API
quota) and cancel themselves when their branch goes (merged with the deeper group, or
rebuilt), or run every gate if they become the deepest (a deeper entry failed). With
HEADGREEN, one full run merges the whole queue. The stale-branch check is part of it.

## Shallow entries pass with the deeper one (19:30 UTC)
First live try: #1176's group (holding #1198..#1176) passed at 18:54, but nothing merged.
GitHub merges queue entries in order and still waits for each entry's own `build`, so
#1198's waiting run sat until its 145-minute timeout (19:16), failed, and #1198 left the
queue. Now a waiting entry also reads the `build` check of each deeper branch that holds
it (permissions checks: read); once one passed it sets MQ_MIRROR=1, its scope becomes
`mirror` (every gate skipped, `build` passes) and the queue merges the group a minute later.

## Merged with master's own stale check (2026-12-07)
#1186 landed a stale-group check in `changes`; merge_group_wait.sh already does it (git
ls-remote, then cancel), so the merged ci.yml keeps the waiter only. Runs on the busy pool
took 3+ hours (8 full runs at once), past the queue's 150-minute check timeout, so groups
that passed (#1177 23:45, #1138 02:22, #1200 04:54) still never merged; one full run per
queue keeps a run near 80 minutes.
