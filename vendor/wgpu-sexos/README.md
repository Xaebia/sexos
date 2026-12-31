# wgpu 30.0.2 with Vulkan on SexOS

Upstream crates.io sources of `wgpu` 30.0.2, `wgpu-core` 30.0.2 and `wgpu-hal` 30.0.2 (MIT OR Apache-2.0, licence files kept), with one change: the Vulkan backend is built for SexOS programs (`x86_64-sex-std`, `target_os = "hermit"`).

SexOS has no Vulkan loader and no `dlopen`, so the program links the driver (Mesa NVK) and `wgpu-hal` takes the instance entry from the ICD symbol `vk_icdGetInstanceProcAddr` through `ash::Entry::from_static_fn`. `ash`'s `loaded` feature (libloading) is off on SexOS.

The whole difference from upstream is `sexos.patch` (`diff -ruN` against the crates.io sources):

- `wgpu/build.rs`, `wgpu-core/build.rs`: the `vulkan` cfg is also on for `target_os = "hermit"`.
- `wgpu-core/Cargo.toml`: on hermit, depend on `wgpu-hal` with `vulkan` (upstream does that through `wgpu-core-deps-windows-linux-android`, which hermit does not get).
- `wgpu-hal/Cargo.toml`: `ash` without default features on hermit.
- `wgpu/src/api/adapter.rs`: on hermit, a device-lost callback that panics with the reason (so the program's panic hook logs it), unless the program sets its own.
- `wgpu/src/util/device.rs`: `create_buffer_init`'s map failure names the buffer (label, size, usage) and the error, for x17 logs.
- `wgpu-hal/src/vulkan/{mod,instance}.rs`: `sexos_static::vk_icdGetInstanceProcAddr`, used as the entry on hermit.
- `wgpu-hal/src/vulkan/pipeline_file.rs` (and its calls in `mod.rs`, `device.rs`): on hermit, pipelines that bring no cache share one, read from and written back to the file `WGPU_PIPELINE_FILE` names. Without that variable nothing changes. A new driver build refuses the old file by itself.

Used by `apps/fernbank-island` (its own workspace, `[patch.crates-io]`). Other platforms build exactly as upstream. Drop this when upstream wgpu learns a "linked" Vulkan entry.
