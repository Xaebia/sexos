# RTX: the desktop has a GPU queue of its own and can read programs' frames (2026-12-23)

With `organza-service` (still opt-in) the desktop compositor no longer shares a program's
queue. It gets one lane that no program is ever given; programs get five. If the desktop's
lane faults it is taken down, Display draws with the CPU, and the programs go on.

New for the compositor: `LiveNvkV3::share(pd, object, offset, bytes, va, kind)` maps a
program's memory into the desktop's lane, read only, by the number the program got from
MEM_PIN or VRAM_ALLOC. So a swapchain image in video memory can be drawn from where the game
rendered it. The share ends before the program's unpin, free, close or exit takes the memory
back. `is_shared(id)` says whether one is still there; numbers are never used twice. If
taking one out fails, the desktop's lane is stopped rather than left with the view.

Nothing calls `share` yet: Display and Mesa's window system come from the game-frames thread.
Contains PR 1674. Host tested; not run on the x17.
