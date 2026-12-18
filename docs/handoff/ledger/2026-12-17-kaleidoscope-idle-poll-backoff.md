# Kaleidoscope: an idle page no longer polls downloads every 2 ms

Date: 2026-12-17. Thread "Port WebKit into Kaleidoscope".

## Seen on the x17 (image 381)

With a page loaded and nothing to draw (`frames=0`), `[web.pace]` showed `busy_ms`
520 to 700 of every 1000 on Wikipedia and on the YouTube home page, at about 500 ticks
a second. On the host the same Wikipedia snapshot ends with no page timer at all, so
the wake-ups come from `Browser::tick_inner`: while any download queue is non-empty
(media loads, script fetches, late pictures) the next tick is asked for in 2 ms, for as
long as the queue stays non-empty. A request that stalls, or one that `send` keeps
refusing as busy, held that 2 ms pace for up to the 60 s receive deadline, and a
page that keeps one long request open held it for good.

Which queue it was on the x17 is not known yet: the `poll=` field that names it was
not in the log that came back.

## Change (apps/web/src/main.rs)

- `poll_gap`: the 2 ms pace is kept only while something moves. Each tick takes a
  mark of the downloads (queue sizes, bytes received and stage of every exchange).
  After 25 ticks with the same mark the gap becomes 8 ms, after 60 more 32 ms. Any
  change brings back 2 ms at once, so a download in flight is read as fast as before.
- `[web.pace]` gains `quiet=N`: ticks in a row with no movement.

This bounds the cost whatever the queue is. It does not remove a request that should
not be there; `poll=` in the same line still names it for a follow-up.

## Checks

- SexOS type-check of `apps/web` (x86_64-sex-app, release): clean.
- x17: `scripts/x17/checks/` file of this PR; idle `[web.pace]` should show
  `busy_ms` under 200 with `frames=0`. Not yet run.
