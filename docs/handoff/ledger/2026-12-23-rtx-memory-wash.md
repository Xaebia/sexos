# RTX: freed video memory is cleared by the copy engine, before anyone asks for it (2026-12-23)

Before: every `VRAM_ALLOC` cleared its memory with CPU writes through PRAMIN inside the call,
at about 72 MiB/s. Zebra's 1820 MiB took about 26 s of its 34 s load on the x17, and no other
program was answered while a piece was cleared. The copy engine path existed but nothing
turned it on.

Now:
- The seventh lane belongs to the service. It alone maps the whole pool, so no program's GPU
  work can reach another program's memory through it. Programs get six lanes.
- The pool knows clean, dirty and in-the-wash chunks. Freed memory and everything the boot
  left is dirty. Each serve pass sends up to 32 MiB to the copy engine and takes back the
  last batch once its fence is there and both ends read zero.
- An allocation takes clean memory and waits for nothing. If no clean run is long enough, the
  service finishes the wash first.
- If the washing lane is lost, allocations are cleared through PRAMIN as before.

Found by the thread that loads files straight into video memory.
x17: `scripts/x17/checks/pr-rtx-memory-wash.toml`, then Zebra's load time. No speed measured yet.
