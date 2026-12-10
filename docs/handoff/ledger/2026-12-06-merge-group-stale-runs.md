# Merge queue: cancel replaced group runs (2026-12-06)

Why: the merge queue tests entry k on a branch holding entries 1..k. When master moves
outside the queue (a direct merge) or an entry leaves, GitHub replaces the branches, but
the old runs stay queued and later take ~30 runners each for results nobody reads. On
2026-12-06 twelve such runs were cancelled by hand (07:16-08:15 and 08:15 batches).

Change: ci.yml's `changes` job (permissions contents read, actions write) first checks, on
merge_group events, that its group branch still exists; if not it cancels its own run.
Also: /mnt/project-files/ci/fork_gate.sh `merge` refuses while the merge queue is on
(FORCE=1 overrides): #1165's direct merge at 09:03 restarted every queued group.
