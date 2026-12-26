# RTX: a program's work list no longer looks full when it isn't (2026-12-25)

- Fernbank's submit took 12 of 12.7 ms on x17 v652 (`FP_CUTOUT_Z=1`), with 40,000 to 54,000
  kicks in 1 to 2 s: the service said that a lane's GPFIFO ring had no room, parked the
  batch, and Mesa's submit went round in kick and yield.
- x17 v653 shows that the ring was not full: a frame has at most 143 entries, and the ring had
  512. What was missing were slots for the service's own methods. There were 32, each marked
  with the ring index of its last entry, so a slot used in an older lap of the ring looked
  busy again. (Read from the code; the old counters could not tell the two apart.)
- A slot now remembers how many entries had been staged in all, so older laps don't count. A
  lane has 384 slots, in its six pages before the fence.
- The ring has 8,192 entries: 16 pages at the end of the lane's command pages,
  0x607000..0x617000. The diagnostic channels keep one page, because their shared sync page
  sits at 0x608000. `ALLOC_CHANNEL` gets the entry count from the ring's size.
- What a program has written of an unfinished batch is published after each kick, so the
  GPU starts on a long frame while the rest is still being written.
- `phase=time` ends with `parked_ms=` (a begun batch stood still for want of room), `parks=`,
  `no_slot=` (parks for want of a slot) and `most_entries=used/size`. `phase=trace` follows it:
  the newest 48 events with their age in ms, `s` batch handed over, `d` batch done, `p`
  stopped, `g` going on.
- x17 v653 (ec3ac1839): Fernbank with `FP_CUTOUT_Z=1` 20 to 36 kicks a line, no parks, submit
  3 ms. `gpu_ms` now counts the whole frame. Bobbin 56 of 56, scene right at 2,334 fps, Doom
  341 to 347 fps for 2.5 minutes, no RTX fault.
- Plain Fernbank also waited a whole GPU frame. That was Foreplay, which waited for the frame it
  had just submitted instead of the one before (fixed there).
