## Files' check of its tree waits until requests rest (2026-12-25)

- After a start Files reads and checks its whole file tree, 16 leaves at a time, whenever no request is
  waiting. The microseconds between two requests of one program counted as such a pause.
- x17 v656: 512 reads in a row met 250 such steps of about 3.4 million cycles each. They were 98 % of the
  time between reads, and made 64 MiB in small reads take 425 ms; it is 44 ms once the check is over (v646).
  Any program using Files in that time after a start is slowed the same way.
- Now a step waits until requests have rested for 5 ticks, but at most 250 ticks after the last step, so a
  busy system is still checked (`servers/sexfiles/src/scrub_pace.rs`, tests in `sexfs_host_gate.sh`).
- Damage is still found by the same check; on a busy system it is found later than before.
- Not changed: putting misplaced records back (`heal_step`), which old disks need once.
