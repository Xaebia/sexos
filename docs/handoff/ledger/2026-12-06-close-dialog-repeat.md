# Close Document dialog froze Spreadeagle/Assuit (2026-12-06)

x17 image 381: closing a modified workbook showed Discard / Cancel / Save, then nothing
responded. Cause: Shell sends its close again (16 ms backoff) until it hears the program's
decline. A repeat that arrived after the decline hit `close_declined == true`, which these
apps read as the person's second, final Close: the program quit and its last frame (the
dialog) stayed on screen. Quil re-asks on every close, so it never showed this.

Fix: `sex_app` remembers each close request's kind (`app_lifecycle::CLOSE_ASK` /
`CLOSE_CONFIRMED`); `doc::close_repeat(declined)` is true for an asking repeat after a decline,
and Assuit, Spreadeagle, Gestalt and Vellum ignore it (`[<app>.close.repeat] ignored=1`).
Only a confirmed close (Shell's next Close after the decline) is final.
