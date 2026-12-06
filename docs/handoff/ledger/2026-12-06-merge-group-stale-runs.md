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
