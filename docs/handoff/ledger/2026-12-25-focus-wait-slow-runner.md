## Desktop checks: more time for a window to take the focus (2026-12-25)

- "Every program row in use" failed in five of the queue's runs (1790, 1808, 1755, 1817, 1813) with
  "missing eventual Spindle target focus after toggle". No single pull request is in all five that is
  not also in a run that passed (1812 holds 1808 and 1755 and passed).
- All five ran on slow runners (closing all windows took 0.9 to 2.0 s; 0.4 to 0.8 s on most runs that passed).
  In 1755's log a frame with 30 windows open took 3.0 to 3.9 s and Spindle had opened
  (`last_open=153`), but the focus line had not come within the 5 s limit.
- `scripts/desktop_focus.py` now waits up to 30 s (`ACTION_SECONDS`) for one key press. The key is
  still sent once, and a focus that never comes still fails.
- Not covered: why a frame costs that much with 30 windows on a software-drawn screen.
