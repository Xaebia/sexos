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
rule and a whole core each with the new one.

x17 (v656), against the same program without the change: Fernbank's 1,200 frames took 59 s
instead of 94, no frame stood still for 300 ms during play (11 before), and 2 of 42 log lines
show a shared main core (27 of 43 before). No fault or panic.

Doom's first two runs after that start fell to 285-295 fps when hot; four later runs on the
same system held 342-349, as before the change. The cause of the two slow runs is not known.
In a call 0 of 2,500 sound packets came late. The mouse was not tested by hand.

A variant that moved a task only after eight cut-off slices in a row (c11883559, v657) gave
63 s and 4 of 47 lines for Fernbank and the same Doom speed, so the simpler rule stays.
Which second thread is busy in Fernbank is not known.
