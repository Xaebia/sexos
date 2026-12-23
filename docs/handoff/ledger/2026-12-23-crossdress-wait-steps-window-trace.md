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
