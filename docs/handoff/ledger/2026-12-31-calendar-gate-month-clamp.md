# Calendar gate: follow the day clamp of PageUp/PageDown

Date: 2026-12-31

Every merge queue group failed "Productivity programs" from 12-31: the
calendar gate waited for `[calendar.day] date=2026-03-16` and got 03-15.

Cause: the gate walks from today to March 2026 with PageUp/PageDown, then
moves to the 16th with the arrows. It assumed the day of the month survives
the walk (`min(today.day, days in March)`), but each step clamps the day to
that month (`Date::add_months`). On the 31st of December the walk passes
30-day months, lands on March 30, and the arrows stop one day short.

Fix: scripts/program_calendar_gate.py walks the months the same way the app
does and clamps at each step. Checked by hand for 12-29, 12-31, 01-30, 05-31
and 01-15. No app change.
