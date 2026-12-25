# RTX: a whole frame fits the work list (2026-12-25)

- A program's lane had a GPFIFO ring of 512 entries. Fernbank hands over about 40 rings of
  63 records a frame (x17 v652: about 1,600 kicks in 2 s), so a frame did not fit. The
  service then parked the batch, and Mesa's submit went round in kick and yield until the
  GPU had fetched all but the last 511 entries. The seal came only after that.
- Seen on x17 v652 with `FP_CUTOUT_Z=1`: the program's submit took 12 ms of a 12.7 ms GPU
  frame, with 40,000 to 54,000 kicks in 1 to 2 s. In the plain run the submit took 2 ms, but
  `gpu_ms` counted about 5 of 36 ms a frame, which fits a parked batch that is not sealed yet.
  The plain run's wait for a whole GPU frame had another cause: Foreplay waited for the
  frame it had just submitted instead of the one before (fixed there).
- The ring now has 8,192 entries: 16 pages at the end of the lane's command pages,
  0x607000..0x617000. The diagnostic channels keep one page, because their shared sync page
  sits at 0x608000. `ALLOC_CHANNEL` gets the entry count from the ring's size.
- What a program has written of an unfinished batch is published after each kick, so the
  GPU starts on a long frame while the rest is still being written.
- A second limit was closer in the plain run: 32 slots for the service's own methods, about
  three a batch, so ten batches could be under way and Fernbank hands over some 45 a frame.
  A lane now has 384 slots, in its six pages before the fence. A slot that an older lap of
  the ring had used no longer counts as busy.
- `phase=trace` follows each `phase=time` line: the newest 48 events with their age in ms,
  `s` batch handed over, `d` batch done, `p` stopped at a full ring, `g` going on.
- `phase=time` ends with `parked_ms=` (a begun batch stood still at a full ring), `parks=`,
  `no_slot=` (parks for want of a slot) and `most_entries=used/size`.
- Checks: host tests of sex-gpu-nv, among them a ring that wraps at 2,048 entries. Not run on
  the x17 yet.
