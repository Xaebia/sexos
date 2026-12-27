# Crossdress on the RTX: 1 ms wait steps, window call trace (2026-12-23)

x17 run of dba6bf032: Woof (Direct3D 12 through VKD3D) at 139 to 192 frames a second.
The cost line showed nearly all remaining Vulkan time in `vkQueuePresentKHR`: about 30
calls a second took 20 ms, the rest about 0.1 ms. The present path waits on the image's
fence without a limit, and a long wait in the GPU service ended up to 20 ms after the
work did, while 1 ms asks came back at once.

- `ports/mesa/winsys/nvkmd_sexos.c`: every wait asked of the service is at most
  `NVKMD_SEXOS_WAIT_STEP_NS` (1 ms) and is asked again while the point is not passed
  (sync waits and the context wait). To be dropped again when the service ends long
  waits on time (RTX thread's side).
- `apps/crossdress-vk`: the cost line gains `copy_us` and `show_us` (the copy into the
  window's pixels and the window's show call, per second).
- DevilutionX makes a new swap chain per frame on the x17 only (1.5 frames a second),
  with no error result and matching sizes. The cell's user32 now reports its first 160
  window calls (create, move, size, show, style, display mode, destroy) through host
  call 30 op 6: `[crossdress.vk.win] <call> hwnd a b c d at_ms`.
- Test host knobs: `CROSSDRESS_TEST_DISPLAY=WxH` (first display size answer) and
  `CROSSDRESS_TEST_SURFACE=WxH` (surface and later answers).

## Later the same day: x17 results and the window size fix

- x17 (v619, service fix PR 1692): Woof at a steady 340 to 344 frames a second, longest
  frame 5 to 7 ms, none over 17 ms. Same with and without the 1 ms steps above, so the
  service side was what mattered.
- DevilutionX cause: the host window was 624x358 when the game made its window and
  850x511 when the surface was made. DXVK's Direct3D 9 compares the window's client
  size with the swap chain's at each present and built a new one for every frame.
  `user32.c` `follow_display()`: before taking input, the display size is asked again;
  when it changed, every top-level window takes the new size and gets
  WM_WINDOWPOSCHANGED and WM_SIZE. Test host: `CROSSDRESS_TEST_DISPLAY_ASKS=12` gives
  the old size for the first 12 asks (4 swap chains, 114 presents in 150 s).
- Still open: the Vulkan surface keeps the size it was made with, so a host window
  resized after that is followed by the windows but not by the surface.

## Long waits of a cell's threads

x17 with the window fix: DevilutionX makes 2 swap chains and no more, but still shows
1.5 frames a second with almost no Vulkan time: it waits. `threads.rs` now tells the
host each wait of a thread that took 100 ms or longer (`Host::long_wait`, `LongWait`:
thread, kind, first object, time limit asked, time taken, status). crossdress-vk logs
the first 48 and then one a second as `[crossdress.vk.wait]`; the game test prints
them with `CROSSDRESS_TEST_WAITS=1`.
