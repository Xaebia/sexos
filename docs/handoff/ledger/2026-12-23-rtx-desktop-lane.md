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

`rendered(pd, token, point)` says from a memory read whether a program's frame is finished, so
the serve loop, which the completion interrupt wakes, can draw it without asking anyone. The
desktop's queue does not wait for a game on the GPU: a game that needs 50 ms for a frame would
hold up every other window for as long.

With the desktop's lane open the interleave levels move down by one: desktop high, front
program medium, other programs and the memory washer low.

Nothing calls `share` yet: Display and Mesa's window system come from the game-frames thread.
Contains PR 1674. Host tested; not run on the x17.

`lend_frame` puts one of Display's frames (a loan the GPU service holds) into a program's own
GPU addresses, so a full-screen game can draw into it without any copy. `frame_back` takes it
out again once `rendered` says the program is done. The program picks a free address and can't
unbind the frame in the table; when it exits, or its lane is taken down, the frame comes back
too. If taking it back fails, only that program's lane is taken down. Not used yet.
