# Merge queue: cancel runs of dropped groups

Date: 2026-12-12 (Andreas approved the scheduled reaper)
Files: scripts/ci/mq_reap_stale_runs.sh, .github/workflows/mq-reaper.yml

When the queue rebuilds its groups, the old gh-readonly-queue refs are deleted but
their runs continue. merge_group_wait.sh only cancels a run while it is still waiting;
a run past that point keeps all its gates running. On 2026-12-12 at 18:40Z six such
runs (1467, 1466, 1173, 1465, 1460, old 1459 head) held 52 of 60 runners. Live groups
waited over 2 h for runners, hit the queue's 150 min check timeout, and 1453 and 1179
were ejected without a real failure (those six were cancelled by hand that day).

The reaper runs every 10 minutes on one small runner: every queued or running
merge_group run whose group ref answers 404 is cancelled. Any other lookup error
leaves the run alone. `workflow_dispatch` with dry_run only lists.

mq-guardian.yml (#1425) has an orphan rule too, but every run of it has failed so far
and it also dequeues and re-enqueues PRs; this reaper does only the one safe thing.
