# No blank window tiles from programs that ended at boot

x17 v512 booted with four empty "-" tiles beside Tether: session restore had reopened
the Mesa NVK test programs (nvk_device, nvk_compute, nvk_scene, nvk_window) before the
RTX was offered to programs, each printed "no GPU offered" and exited with status 10,
and its console window then waited to be closed. Three things made that a blank tile
that came back on every boot:

- The window was blank: `Window::open` leaves the open's empty text paint with Display
  until Display answers it, and Display drops new text for the window until then. The
  program's output and its "[Finished ... Close the window to dismiss.]" line were both
  dropped. `sex_app::Window` now remembers text shown while an answer is outstanding
  and sends it again when Display's `Applied` answer comes, or after 500 ms without one
  (`[app.text.resend]`).
- The run never left the session: Shell told Spindle a run ENDED only when its window
  closed, and `sys_exit` reported the exit status only after the window was closed. Now
  `sys_exit`/`sys_abort` report the status first (`launch::report`), and Shell, hearing
  `OP_EXIT` from a run Spindle started, tells Spindle's session the run ENDED at once.
  A program that ends is never reopened at the next boot.
- A restored run that ends on its own has its window closed by Shell
  (`[shell.session.exit] ... restored=1 closing=1`): nobody started it this session.
  Programs the person ran keep the window with their output to read, now titled
  "Ended (N)" / "Finished" (with the program's name when it fits) instead of "-",
  following resizes and scrolling while it waits.

## Second pass (x17 v514)

v514 showed the first pass did nothing for the nvk_* programs: they are prebuilt
(`vendor/mesa-checks`, Mesa CI) with an older sex-std, so they never report their exit
before their window is closed. The session must not depend on the program, so:

- A restored run is saved again only if the person used it since it was restored: Shell
  sends Spindle `session_restore::USED` (once per restored run) on the first key or
  mouse button in its window (`[spindle.session.used]`). Runs the person started are
  kept as before. A restored window left untouched until shutdown does not come back.
- The x17 session file held 12 lines, nvk_device three times: restored runs were saved
  again each boot, beside new runs of the same checks. Untouched restored runs are no
  longer saved, so copies stop piling up. (Two windows of one program on one file are
  two lines on purpose, so restore does not merge equal lines.)

On the first boot with this, the old session's checks open once more; from the next
boot on they are gone (x17 v515: `programs=0`, no `-` tiles on either boot).
