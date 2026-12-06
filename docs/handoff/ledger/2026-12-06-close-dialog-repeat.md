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

## Follow-up: a confirmed resend (x17 image 384)
After Cancel on an earlier question, Shell keeps `close_declined` and sends the next close as
CONFIRMED. The app asks again and declines, but a resend of that confirmed close (sent before
Shell saw the decline) looked like the person's second Close and the app quit at once
(`[spreadeagle.unsaved.asked]`, then the frame closed). `doc::decline_close` now notes the time,
and `close_repeat` treats any close within 700 ms of the decline as a resend.

## Shell side: an old decline no longer makes every later close final
Shell kept `close_declined` for the rest of the run, so after one Cancel every later close
went out as CONFIRMED. Now a close is CONFIRMED only within 60 s of the app's decline
(`app_custody::CONFIRM_WINDOW_MS`, `Entry::declined_at`); later closes are asked about again.
This covers every app that declines, not only the four with `doc::close_repeat`.
