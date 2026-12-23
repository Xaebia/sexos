# Spindle history is saved and loaded in one request instead of four bytes at a time

- `spindle_history` WRITE and READ move the whole snapshot (up to 4 KiB) through a page of the
  Files window that Spindle and Files already share. A full save was about 1,027 requests and is
  now 4; a full load was about 1,027 and is now 3. The four-byte steps and STAT are gone.
- The page is its own (`fs::HISTORY_AT`), not the data area: Spindle saves history right after a
  command, while that command's own file data can still be waiting in the window. Sharing the
  data area could have put history text into the user's file.
- Cost: `fs::IO_MAX` is one 4 KiB block smaller (248 -> 244 KiB per request).
- Files copies the page first, then checks and publishes the copy, so a later change to the page
  cannot reach the file. Tests: tests/spindle_history.rs.
- Booted in QEMU: three saves right after three `write` commands, reboot, history loaded and all
  three files read back unchanged.
- Replaces the drafts #1656 and #1662.
