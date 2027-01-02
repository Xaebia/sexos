# A waiting thread goes to a physical core that is idle as a whole

Date: 2026-12-27

## What happened

Doom through Crossdress on the x17 (v675) runs at 551 to 595 fps in some runs and at 448 to
464 in others, with the same programs and the same heat. `[crossdress.vk.cores]` shows why the
runs differ: a second thread of the same program keeps core 5 busy 40 to 50 % of the time, and
in the slow runs the game's thread sits on core 13, the other thread of the same physical
core. In the fast runs it sits on 12, 14 or 15. Nine runs with the core known, three of them
slow, all three on 13.

The game's thread starts on core 3 and is taken over from there in the first second by
whichever idle core looks first. The kernel did not know which cores are two threads of one.

## Change

- `scheduler_pair::twin` gives the other thread of a core's physical core, from the APIC ids.
- In `attempt_steal` an idle core whose twin runs a ready task leaves a waiting thread to a
  core whose physical core is idle as a whole, as long as there is one.

## The first version was not enough

x17 v676 with only the change above, four runs: 585, 580, 465 and 562 fps. In the slow run the
game's thread was on core 13 again, 55 of 58 samples, beside the helper on core 5 (38 % busy).
The helper sleeps and wakes about 580 times a second. When the game's thread looked for a core
the helper was asleep, so core 13 looked free (from the code; the moment itself was not logged).
Afterwards nothing moves either of them: each runs alone on its core and never waits.

So a waking thread now looks too:

- `scheduler_pair::home_for_wake` counts, per core, wakes beside a running twin against wakes
  beside an idle one. At 32 more of the first kind the thread that wakes gets a home on a
  physical core that is idle as a whole, if there is one, and logs `[sched.pair.part]`.
- Only programs and apps move, by the same rules as `[sched.pair.move]`.

A game's thread that never sleeps stays where it is; the helper beside it goes away.

## Checks

`tests/views_epoch_s2c.rs`: with a busy thread on core 5 and the desktop on core 0, three of
fourteen possible first lookers put the thread beside a busy one; with the first rule none does.
A helper that wakes beside a busy thread parts after 32 wakes, and one beside a thread that runs
less than half of the time stays.

x17: the second version has not run yet. Expected in every Doom run: no core with more than about
10 % beside the game's core in `[crossdress.vk.cores]`, and 550 fps or more when hot.
