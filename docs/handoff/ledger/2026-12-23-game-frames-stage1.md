# Game frames without a desktop copy, stage 1 (2026-12-23)

Windowed Vulkan games: Display composes the game's swapchain image straight from
GPU memory with Organza instead of the CPU copy into the window page.

- crates/organza wire: `SourceKind::ClientImage` (program pd, NVK object id, byte offset).
- crates/sex-pdx gpu_direct: `ImageBacking::NvkObject` (handle = object << 32 | offset in pages).
- servers/sexgpu-nv organza_service: shares a client's image read-only into the Organza lane
  (lead RTX thread's `LiveNvkV3::share` API), blits it, ends shares on forget/close.
- servers/sexdisplay: `vk_swapchain::shown_image`, Organza scene source per image, present
  reply `STATUS_COMPOSED` once Organza frames passed their pixel check.
- ports/mesa winsys + nvk_wsi.c hook: each swapchain image is named by its NVK object;
  present skips the CPU copy and only shows the window when Display answers COMPOSED.
  `nvkmd_sexos_mem_object` maps a range of NVK memory to one pin/VRAM object.

The CPU copy stays the fallback for every case Display does not answer COMPOSED.
Unproven until the x17 run: the image bytes Organza reads match what cpu_map shows
(blit buffer), Display's reply reaches WSI in time (20 ms), no tearing on image reuse.

x17 v645 (after #1714): a program that ended while its window stayed kept its image in every frame, and PD53 refused each one (UNKNOWN_SOURCE, `image refused reason=no_program`). Display now turns images off for that program (`[display.organza] images off program=`) until its exit is acked: its window goes back to the page path, and its presents to the copy path. The stats line now also comes from full-screen frames (`full=`).
