# 2026-12-25: the x17 power-cut loop reads today's Spindle

`scripts/x17/powercut_loop.py` stopped before its first cut on x17 v659: a `write` that
works says nothing over the tether now, and the loop took that for a refusal. It now reads
the file back instead.

Also changed:
- Each run has its own folder, `pc/r<RUN>`, and its files name the run. A file an earlier
  run left behind can't count as kept.
- All earlier files are read back in one go. One wait of 8 s for each file would have made
  100 cycles take about 11 hours.
- After every cut it asks the boot log for a panic, a home that did not mount, and damage
  Files found while checking its tree.
