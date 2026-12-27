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

Not covered: a thread that already runs alone on its core stays there when its twin becomes
busy later. The first core of a program still follows from its number (`smp::logical_home`).

## Checks

`tests/views_epoch_s2c.rs`: with a busy thread on core 5 and the desktop on core 0, three of
fourteen possible first lookers put the thread beside a busy one; with the new rule none does.

x17: not run yet.
