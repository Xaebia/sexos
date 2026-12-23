## 2026-12-18 Mesa NVK scene check (heavier 3D than one triangle)

- `ports/mesa/winsys/sexos_nvk_scene_check.c` builds as `nvk_sexos_scene_check`:
  600 frames of 3,073 instanced textured cubes at 1920x1080 with a D32 depth
  buffer, texture uploaded through a staging buffer, colour and depth asked for
  from device-local memory. It reads the last frame back and checks the clear
  colour in the corner, the near plate's texture in the centre (depth test)
  and that cubes were drawn. Lines start with `[nvk.scene]`.
- The same file runs on any host Vulkan driver with
  `make -C ports/mesa check-scene-host`; on lavapipe it passes (59 fps there).
- Not yet run on the x17 when this was written.
