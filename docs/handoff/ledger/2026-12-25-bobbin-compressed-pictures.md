# Satin draws into compressed pictures

- `Device::add_targets(base, bytes)` gives Satin video memory bound with the compressible page
  kind (0x08, pages of 64 KiB or more). `create_target` takes color and depth pictures from
  there and switches the RTX's compression on for them. Without it nothing changes.
- Color with four samples a pixel stays uncompressed: Satin reads it as plain texels, which
  came back wrong on the RTX 3070. Its depth is compressed.
- Waits, clocks and the submission's end go through the engine that worked last, so a pass no
  longer moves between the 3D and the compute engine. Shader caches are emptied once a submission.
- `apps/bobbin-race` runs the same shaders and scenes through Bobbin or through Vulkan (NVK),
  timed by the GPU. Build: `scripts/build_bobbin_race.sh`, `NVK_LIB_DIR` = an NVK library checkout.
- x17 (v648): bobbinsuite 56 of 56. GPU microseconds for 512 / 32,768 / 524,288 triangles:
  Bobbin 15.4 / 23.6 / 328, Vulkan 12.3 / 24.6 / 329. Before, Bobbin took 55.0 / 72.7 / 358.
- The suite's case `satin_compression` needs the RTX service's large pages (branch
  claude/rtx-large-pages).
