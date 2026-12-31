# A Windows game no longer waits for Display

On the x17 (v672, Doom at about 370 fps) the copy of a frame into the window took 1.2 to
1.3 ms of a 2.7 ms frame. Part of that was `Window::pixels`, which first waits until
Display has let go of the other page and then copies the old frame into it, although
the new one covers it. How the time splits between the two was not measured.

- `apps/crossdress-vk` now takes `Window::frame`, which skips that second copy.
- While Display still reads the page, the frame is kept in the program's own memory and
  the game goes on. It is shown as soon as Display is done (`show_held`, from
  `keep_going` and `sleep`), unless a newer frame replaces it first.
- A program that asked for FIFO still waits, so every frame is shown
  (`sexos_nvk_wsi_may_skip`).
- `[crossdress.vk.cost]` has `replaced=` (frames never shown) and `may_skip=`.
  `--display-wait` brings the wait back, to compare.

The game's fps then count frames made, as with mailbox on Linux; shown are fps minus
`replaced`.
