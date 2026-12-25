# Two busy threads of one program no longer share a core beside idle ones

Date: 2026-12-25

## What happened

Fernbank on the x17 (v655) swings between 32 and 160 ms a frame. Its log measures a fixed
piece of arithmetic on the main thread. In the slow stretches a part of it takes about 1 ms
longer (2.37 million cycles) and the whole takes twice as long, so another ready task has
every second slice of that core. Meanwhile 10 or more of the 16 cores were idle.

## Cause

Three rules together kept two busy threads on the core where they began:

- `stealable_pd` left out the domain Shell names as focused (`PRIORITY_HINT_DOMAIN`), so no
  thread of the game in front could move at all.
- A core never took another queue's last task.
- A task that was taken went back to its old home at its next turn.

## Change

- The focused program's threads may move like any other program's. The interactive services
  stay where they are.
- An idle core also takes a last task when it waits behind a ready one, and becomes its home
  (within the limits `scheduler_pair::movable` already sets).
- `take_queued` alternates between `runqueue` and `stealable`. The order was fixed, so a
  service that computes without sleeping could keep a program on its core from running. That
  gap is read from the code; it was not seen on the x17.
- `[sched.latency]` has a third row, `class=requeued`: how long tasks that were switched out
  while ready waited for their next turn.

## Checks

`tests/views_epoch_s2c.rs`: two threads that never sleep get half a core each with the old
rule and a whole core each with the new one. x17: pending. Which second thread is busy in
Fernbank is not known.
