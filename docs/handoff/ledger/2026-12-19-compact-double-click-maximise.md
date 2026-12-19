# Double-click maximise works on Compact windows too

With title bars set to Compact (`desktop.window_title_bars = false`), windows
have no title bar, only a thin top drag strip, and the Shell's decorations
ignored every press there, so a double click on a window's top edge did
nothing (seen on the x17, 2026-12-19: `[shell.frame.topbar.all] enabled=0`,
no `[shell.decor.*]` receipts). Now a Compact window's top drag strip stands
in for its title bar: a double click toggles maximise and a right click (or
Ctrl+click) opens the window menu, the same as on a Classic title bar.
Dragging the strip still moves the window.
