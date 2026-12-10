# 2026-12-06: the launcher shows only programs the machine has; edition names

**What changed**

- The launcher (Super panel) leaves out a tile whose program is not on the machine, so an
  edition with a small app set (SexOS Lite, Server Desktop) no longer shows tiles that
  answer "No program by that name". Grafting the app brings the tile back the next time
  the launcher opens. A machine with every program looks as before.
- Edition names (Andreas, 2026-12-06): SexOS Deluxe (`flagship`), SexOS Lite
  (`ultralight`), SexOS Server Desktop (`server`); Server Headless and SexOS Nano later.

**How**

- `sex_pdx::config::PRESENT` (verb 6, Shell only): Files answers, for 32 catalog entries
  at a time, which are programs found in none of the places a start looks (program store
  directory, `/bin`, mounted media). Files works this out at the end of each program
  start (it has just read the directory; only names the directory lacks cost a lookup)
  and answers the question from memory. Before the first program start, or when not one
  launcher program is anywhere (live boot before an install), nothing is called absent.
- `sex_pdx::spotlight`: an absent mask (`set_absent`, a bit per catalog entry) that
  `filter_catalog` skips. Only `LaunchTarget::Program` tiles can be absent; Files,
  Settings, the terminal, the browser and commands always show.
- The Shell asks after each program start and each time the launcher opens
  (`config_watch`, one request in flight as before, never while a start waits on Files), and sends the mask to Display in the
  second word of `OP_SPOTLIGHT`, so drawn tiles and hit-testing stay the same list.

**Interface changes (named)**

- New config verb `PRESENT = 6` on op `0x2F0`.
- `OP_SPOTLIGHT` word 1, unused until now, carries the absent mask while the launcher is open.

**Proof**

- `cargo test -p sex-pdx --test launcher_present` (host).
- `scripts/edition_launcher_gate.py` (CI `editions` job): boots the Lite ISO with a store
  holding three programs, starts one from the launcher and requires
  `[shell.launcher.present]` to name exactly the other 35 launcher programs.
- `[shell.desktop.memory] free_pages=N` (Shell, once per start) feeds the editions memory report:
  `scripts/ram_sizes_gate.py --memory` prints memory in use for the Lite and Server boots
  (report only until a first CI number exists; then enforce the 128 MiB Server target).
- x17: full image must show every tile as before (`[files.launcher.present] absent=0x0` after the first program start).

**Not proven here**: no QEMU boot in the cloud container; CI and the x17 are the proof.

**2026-12-10 correction**: the first version asked Files at start-up and Files read the
disk to answer. Files keeps one unsent reply per caller, so that slow answer could push
out the answer to a program start the Shell made meanwhile (merge queue run 48537778682:
Quil save, Assuit paste and window motion gates failed). Lesson: a Shell question to
Files must be answerable from memory, and must not be sent while a start is being read.
