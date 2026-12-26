## Files' check of its tree waits until requests rest (2026-12-25)

- After a start Files reads and checks its whole file tree, 16 leaves at a time, whenever no request is
  waiting. The microseconds between two requests of one program counted as such a pause.
- x17 v656: 512 reads in a row met 250 such steps of about 3.4 million cycles each. They were 98 % of the
  time between reads, and made 64 MiB in small reads take 425 ms; it is 44 ms once the check is over (v646).
  Any program using Files in that time after a start is slowed the same way.
- Now a step is 4 leaves. It runs at every look once requests have rested for 5 ticks, and at most every 8
  ticks while they keep coming: some 5 % of the time, so a system that never rests is checked in minutes (`servers/sexfiles/src/scrub_pace.rs`, tests in `sexfs_host_gate.sh`).
- Damage is still found by the same check; on a busy system it is found later than before.
- Not changed: putting misplaced records back (`heal_step`), which old disks need once.
- A first version allowed one step of 16 leaves every 250 ticks. Reads were fast again (x17 v657: 45 ms), but
  the check had not finished after 15 minutes. `[files.fs.scrub.progress]` now says how far it is.
- It still stopped on v658: the fast replies answer and sleep in one call, and their own copy of the list of
  waiting work lacked this check and the folder layout's move. Files slept until the next request with the
  check unfinished. This was so before this change too. There is one list now (`work_waits!` in `trampoline.rs`).
