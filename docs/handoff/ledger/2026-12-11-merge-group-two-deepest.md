# Merge queue: the two deepest entries run the gates

Date: 2026-12-11
File: scripts/ci/merge_group_wait.sh

## Why
On 2026-12-11 the group 1200 → 1418 → 1180 → 1147 stalled. Only #1147 (the
deepest entry) ran the full gates; it failed after ~80 min. Only then did #1180
become the deepest and start its own gates, but the shallower waiters hit the
145-minute `changes` timeout first and were cancelled. GitHub counts a
cancelled `build` as a failure, so the queue ejected #1200 with CI_FAILURE
although nothing was wrong with it.

A cancelled waiter cannot be reported as success: the queue needs each entry's
own `build` success, and passing without proof would merge untested code.

## Change
- `MQ_RUNNERS` (default 2): the two deepest live entries run the gates, the
  rest wait and pass as `mirror` once a deeper branch holding them is green.
  If the deepest fails, the next one is already well into its run.
- A deeper entry whose `build` has already failed no longer counts toward the
  deepest set, so the next entry starts its gates at once instead of waiting.

## Still needed
The queue's check timeout (150 min) should be raised to 360 in the ruleset
(Andreas; the proxy can't write rulesets). That is the real cure for long groups.
