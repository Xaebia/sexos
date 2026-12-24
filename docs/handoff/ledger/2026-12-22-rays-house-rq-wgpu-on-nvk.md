## 2026-12-22 First wgpu program for SexOS: Rays House ray-query check over NVK

- `apps/rays-house-rq` (own workspace, built by `scripts/build_rays_house_rq.sh`
  with `NVK_LIB_DIR` = a checkout of fork branch `vendor/nvk-lib-<commit>`):
  wgpu 30 with the Vulkan backend, linked to `libvulkan_nouveau.a`. It builds
  fp-engine's Rays House driver-check scene (`src/scene.json`: 2 BLAS, 3
  instances, 192 rays), traces it with WGSL `ray_query`, moves instance 1 by
  a TLAS update and checks every hit against the answers fp-engine's compute
  BVH and Vulkan ray query agreed on. Lines `[rayshouse.rq]`; exit 0 pass,
  1 wrong answers, 10 no GPU, 11 no ray query. 17 MB program.
- How wgpu reaches the driver without a loader: vendored `ash` 0.38.0
  (`Entry::load()` on Hermit = `from_static_fn(sexos_vk_get_instance_proc_addr)`,
  defined by the program over `vk_icdGetInstanceProcAddr`, answering an empty
  layer list), and `wgpu`/`wgpu-core` 30.0.2 with `target_os = "hermit"`
  added to their Vulkan cfgs. Each has a `SEXOS_CHANGES.md`.
- Proven: same program passes on a Linux host on lavapipe (136/136, 152/152).
  Not yet run on the x17 when this was written.

## 2026-12-23 The driver archive's own Rust std had no environment

- x17 v635: rays-house-rq panicked before its first line at
  `std-src/library/std/src/sys/env/hermit.rs:60` (getenv unwrap on None).
  That path is the NVK archive's private std (`ports/mesa/bundle_nvk.sh`
  keeps it as private copies): its runtime start never runs, so its
  environment map was never made, and the first Rust `env::var` inside the
  driver panicked. C programs linked from Mesa's libraries directly use the
  crt's std, which did start, so the nvk_* checks never hit this.
- Fix: four std edits (`patches/rust-std/std_edits.json`,
  `std/src/sys/env/hermit.rs`): no environment yet reads as unset/empty;
  set/unset create it. Mesa NVK now also builds on changes to
  `patches/rust-std/**` and `scripts/sex_std_source.py`, because they change
  the archive's std.
