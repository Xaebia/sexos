# Programs and services on one core take turns

Date: 2026-12-25

## What happened

Fernbank on the x17 (v652, v653) runs at 26 to 35 ms a frame, but single frames took
1 to 4.7 s. They stopped in different steps, some of them plain arithmetic. The
`[sched.latency]` counters showed no wake-to-run wait above half a second.

## Cause

Since #1740 normal programs wait in a queue of their own (`stealable`), and
`take_queued` looked there only when `runqueue` was empty. Services outside cores 0
and 1 share the program cores. One that computes without sleeping goes back to
`runqueue` at every tick, so a program thread on that core did not run again until the
service was done. Another core could not help: it leaves a queue's last task alone.
The counters missed it because they timed woken tasks only, not one switched out
while it was still ready.

That this is what stops Fernbank is an inference from the code and the logs. Which
service computes for that long is not known. The x17 run with this change decides.

## Change

- `take_queued` alternates between `runqueue` and `stealable`. Interactive and deadline
  tasks still go first. A normal service that wakes may now wait one program slice more.
- `attempt_steal` also takes a queue's last task when that core runs one that cannot move.
- `[sched.latency]` has a third row, `class=requeued`: how long tasks that were switched
  out while ready waited for their next turn.

## Checks

`tests/views_epoch_s2c.rs` (18 pass): with the old order a program beside a computing
service never runs in 2,000 ticks, with turns it waits one. Kernel code 28,968 lines
(budget 29,109), kernel-mode code 39,529 (ceiling 39,590). x17: pending.
