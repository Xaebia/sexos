# Shell close requests back off and notice a run that already ended

Date: 2026-12-05. Thread: "Land the Shell split".

Seen on the x17 (image v351, 47 minutes up): the Shell sent Close to Quil (program 9,
route 41) every 16 ms without end. Each send was refused (`accepted=0`), each wrote a log
line, and the log grew by about 5 KiB a second. Quil's domain took no messages, the Shell
held no exit notice for it, and the retry had no limit.

What changed (`servers/silk-shell/src/app_custody.rs`, `shell/app_lifecycle.rs`):

- Retries are paced: 16 ms after the first Close, then doubling to one a second. The Shell
  still owns the close until the kernel attests death or the app declines; it only asks
  more slowly. Asking again while a close is pending sends nothing extra.
- A refused Close makes the Shell ask the kernel for that run's lifecycle record. If the
  kernel says the run has ended, the Shell treats that like the exit notice and runs the
  normal cleanup (`[shell.app.close.ended] reason=kernel_record`). A lost or never-sent
  exit notice no longer leaves a dead window with a close that can never finish.
- `[shell.app.close.send]` is written for the first send, a changed outcome and each
  doubling of the count, and now carries `status=`, `try=` and `next_ms=`. The status tells
  a parked or ended domain from a full inbox the next time this is seen.

Not changed: an ordinary program that ignores Close for five seconds is still ended; the
built-in apps are still never forced, because they may hold unsaved work.

Tests: `scripts/shell_app_cleanup_host_gate.sh` (two new cases in
`tests/shell_app_cleanup.rs`: pacing and log count; cleanup from the kernel's record).

Cause found on the x17 (image v369, 2026-12-06): on a quiet desktop (real hardware) the
kernel never starts the old boot Quil (`[bootgraph.boot.dormant] target=quil id=9`). The
Shell still keeps its stand-in frame (surface 201), hidden at boot. A generic "restore
this window" path brought the empty frame back, and its close button sent Close to a
program that will never run, take the message or end.

- `boot_windows::dormant(sid)`: the Linen and Quil stand-ins on a quiet desktop.
- Restoring a stand-in opens today's program instead (Loom, the Quil editor) and leaves
  the stand-in hidden (`[shell.boot.dormant.restore]`). The old reveal of Quil's boot
  frame is gone.
- Closing a stand-in removes its frame and sends nothing (`[shell.boot.dormant.close]`).
- A Shell started again after a crash hides the stand-ins too; before, only the first
  start did, so a restarted Shell showed two empty panes.

Test: `closing_a_dormant_boot_apps_stand_in_removes_the_frame_and_sends_nothing`.
The stand-ins go away for good when the old boot apps' code is deleted (clean boot thread).

Proven on the x17 (image 377, 2026-12-06): a Quil opened from the launcher closed on the
first try and its frame went away; no `[shell.app.close.send] target=9`, no stand-in
frame, no close loop.
