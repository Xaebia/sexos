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

## 2026-12-19 The driver as one archive for Rust programs

- `ports/mesa/bundle_nvk.sh` (run by the Mesa workflow after the driver
  build) makes `libvulkan_nouveau.a`: NVK, NAK, libc++ and the driver's own
  private Rust std as one relocatable object whose only global names are
  `vk_icdGetInstanceProcAddr`, `vk_icdGetPhysicalDeviceProcAddr`,
  `vk_icdNegotiateLoaderICDInterfaceVersion` and `sexos_nvk_wsi_set_ops`.
  A Rust std program (wgpu/ash, Crossdress) links it next to its own std.
- The program provides sex-libc, sex-std's `sys_*` calls, `main`, and the six
  calls of `ports/mesa/service/nvk_platform.rs`; the build writes the exact
  list (190 names) to `libvulkan_nouveau.undefined.txt`.
- Runtime crates that Mesa's Rust code is built next to stay in the archive
  under private names (`nvkpriv_...`), because rustc reuses never-inlined
  generic functions from them; the script explains why at the top.
- On the fork the archive is published on branch `vendor/nvk-lib-<commit>`.
- Proven: a C program with the program runtime links it with nothing missing.
  Not yet proven: a Rust program running with it on the x17.

## 2026-12-19 A Vulkan surface on the program's own window

- `sexos_nvk_wsi_bind_surface(id, target)` binds a window the program already
  owns (size, a present call, a user pointer) to a surface id. A surface
  created with that id opens no window of its own and hands each frame to the
  target with its real row stride. Up to 16 at once; id 0 keeps the default
  window. Host test in `test_wsi.c`. Exported from `libvulkan_nouveau.a`.
- This is what SDL and Crossdress need: their window already exists.
- Not yet run on the x17.
