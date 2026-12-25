# RTX: a whole frame fits the work list (2026-12-25)

- A program's lane had a GPFIFO ring of 512 entries. Fernbank hands over about 40 rings of
  63 records a frame (x17 v652: about 1,600 kicks in 2 s), so a frame did not fit. The
  service then parked the batch, and Mesa's submit went round in kick and yield until the
  GPU had fetched all but the last 511 entries. The seal came only after that. This is
  probably why processor and RTX took turns on v648 and v652 (not proven before this change
  runs on the x17).
- The ring now has 8,192 entries: 16 pages at the end of the lane's command pages,
  0x607000..0x617000. The diagnostic channels keep one page, because their shared sync page
  sits at 0x608000. `ALLOC_CHANNEL` gets the entry count from the ring's size.
- What a program has written of an unfinished batch is published after each kick, so the
  GPU starts on a long frame while the rest is still being written.
- `phase=time` ends with `parked_ms=` (a begun batch stood still at a full ring), `parks=`
  and `most_entries=used/size`.
- Checks: host tests of sex-gpu-nv, among them a ring that wraps at 2,048 entries. Not run on
  the x17 yet.
