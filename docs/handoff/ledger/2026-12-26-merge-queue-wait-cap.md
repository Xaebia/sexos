# Merge queue: a waiting entry runs its own gates after 2 hours

`scripts/ci/merge_group_wait.sh` gets `MQ_MAX_WAIT` (minutes, default 120). A shallow
queue entry normally waits for a deeper group's `build` result. When the deeper groups
keep being rebuilt (dequeues, jumps), it never sees one: on 2026-12-26 PR 1865 waited
five hours at the front of the queue, hit the job time limit untested, and GitHub removed
it as CI_FAILURE. After 120 minutes of waiting the entry now runs every gate itself;
120 minutes plus a full run (about 3 hours) stays inside the queue's 360-minute limit.
