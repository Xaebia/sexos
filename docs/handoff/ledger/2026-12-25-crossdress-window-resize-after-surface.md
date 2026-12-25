# Crossdress: a window resized after its surface was made

Work by Gemini (draft PR 1724), rebuilt on master.

A game's surface kept the size the host window had when the surface was made. Now:

- `ports/mesa/winsys/sexos_nvk_wsi.c`: `sexos_nvk_wsi_sync_surface_size` takes the bound
  window's newest size; acquire and present answer out of date when the swap chain has
  another size (`test_wsi.c` covers both).
- `sex-crossdress-vk`: the bridge keeps each swap chain's size, answers
  VK_ERROR_OUT_OF_DATE_KHR for acquire (before the driver) and present (after it), and
  reports the window's current size in the surface capabilities. Several live instances
  are kept in order, so destroying the newest falls back to an older one (DXVK's DXGI
  and VKD3D each make one).
- `apps/crossdress-vk`: a resize event binds the surface's target anew.
- user32: GetWindowRect and GetClientRect follow the host window's size.

Changed from the draft: two test lines looked at the result of vkDestroyInstance,
which returns nothing.

Test host: vkQuake draws 16 frames in 200 s started at 850 by 511 and at 624 by 358
with the size-change knobs. x17: pending.
