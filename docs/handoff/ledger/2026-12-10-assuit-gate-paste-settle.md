# Assuit gate: paste only after the 50 Enters are in (2026-12-10)

Why: "Programs, packages and ports" timed out at `[assuit.command] edit.paste` in queue
runs on 2026-12-06 (job 146171990582, ubuntu-26.04) and 2026-12-10 (several groups), and
on #1169 on 2026-12-08. The serial log shows why: each Enter repaints the whole Assuit
window (~300 ms on the runners), so the gate's 50 Enters, sent 80 ms apart, were still
being processed (chars 423 -> 429 ...) when page 2 first appeared and the gate sent Ctrl+V,
which then sat behind ~45 Enters past the chord timeout.

Change: scripts/program_assuit_gate.py waits until all 50 `[assuit.command]
text.newParagraph` lines have arrived (max 300 s) before Ctrl+V; Shell only lets a program paste within a few ticks of a key it just used. Same hunk as #1078 (49d10bad), so the two merge cleanly in either order. Gate-only change; the
slow full repaint per Enter is a separate performance item for Assuit.
