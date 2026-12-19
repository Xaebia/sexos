## 2026-12-18 Mesa NVK: Vulkan windows through VkSurfaceKHR and VkSwapchainKHR

- Taken from Gemini's draft PR 1538 (Mesa part only): a SexOS platform inside
  Mesa's own window code (`wsi_common`), entry point `vkCreateSexosSurfaceSEX`,
  `VK_KHR_surface` + `VK_KHR_swapchain` on NVK, bridge
  `ports/mesa/winsys/sexos_nvk_wsi.{c,h}` with host test `test_wsi.c`.
- Corrected on the way in: the static Vulkan library declares
  `vkCreateSexosSurfaceSEX` before defining it (the build stopped there);
  the surface offers only the two 8-bit BGRA formats the window copy can show
  (no HDR formats yet); `supports_scanout` is false, because nothing is
  scanned out directly.
- `ports/mesa/winsys/sexos_nvk_swapchain_check.c` builds as
  `nvk_sexos_swapchain_check`: asks support, capabilities, formats and present
  modes, makes a swapchain, then acquires, clears on the GPU and presents 240
  frames, and checks that every image came round. Lines start with
  `[nvk.swapchain]`.
- Known limits: each frame is still copied by the CPU into a `sex_app` window
  at about 60 Hz; the surface always opens its own window and ignores
  `surfaceId`; one window per program; the swapchain must have the window's
  size. Presenting through Display without the copy is the next step.
- Not yet run on the x17 when this was written.
