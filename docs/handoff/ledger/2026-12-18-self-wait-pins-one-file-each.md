# Self-wait pins: one file per pin

`scripts/self_wait_pins.py` held every pin as one line, with `merge=union` in
`.gitattributes` so local merges kept both sides. GitHub's own merges (PR
mergeability and the merge queue) ignore merge drivers, so any two PRs that
re-pinned a source conflicted there: on 2026-12-17/18 that file caused most of
the merge queue's PR-vs-PR conflicts (1504 vs 1324, 1501 vs 1324/1514/1519...).

Now each pin is its own file `scripts/self_wait_pins.d/KIND-HASH.py` (HASH = first
16 hex of sha256 of the pin tuple's repr) holding a `# why, date` comment and
`PIN = (...)`. Parallel pins are new files and never conflict; retiring a pin is
deleting its file. `self_wait_pins.py` loads the folder with `ast` (same `PINS`
tuple, so `check_self_wait.py` is unchanged) and `self_wait_pin.py add` writes a
file. The files end in `.py` so the frozen source snapshot
(`freeze_native_evidence.py` copies `scripts/**/*.py`) carries them.

Migration: all 246 distinct pins moved (the old file had 4 duplicate lines); the
loaded set equals the old `PINS` set. The `merge=union` line is gone.
Tests: scripts/tests/test_self_wait_pins_merge.py (shape, file names, a merge
of two branches with no merge driver), test_self_wait_pin_tool.py.
