# 2026-12-27: the x17 power-cut loop waits for the new link

`scripts/x17/powercut_loop.py` stopped at its fifth cut on x17 v675 although the x17 was
fine. After a cut nobody closes the old link, so the host still calls it connected for a
while, and the loop sent its first commands into it.

- The loop now waits until the host has a new link (`session` in `state.json`), and the
  time to be back in the table is the real one.
- Spindle runs one disk command at a time and answers the next with "The disk is busy with
  the last command." All reads sent at once made a file look lost that was there. Every
  disk command now waits for its answer and is sent again if it came too early.
- The boot log is read from the start of the new link's log.
