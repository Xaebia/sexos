# ash 0.38.0+1.3.281: Vulkan entry for static SexOS programs

Source: the official crates.io `ash` 0.38.0+1.3.281 archive. Archive SHA-256:
`0bb44936d800fea8f016d7f2311c6a4f97aebd5dc86f09906139ec848cf3a46f`.
Licence unchanged (MIT OR Apache-2.0). Selected by a local Cargo patch in
`apps/rays-house-rq` (and any wgpu program for SexOS).

SexOS programs have no Vulkan loader to open: they link the NVK driver archive
(`libvulkan_nouveau.a`, fork branch `vendor/nvk-lib-<commit>`). Only
`src/entry.rs` changes, and only for `target_os = "hermit"`
(x86_64-sex-std.json):

- `Entry::load()` returns `Entry::from_static_fn` over
  `sexos_vk_get_instance_proc_addr`, which the program defines (see
  `apps/rays-house-rq/src/sexos.rs`: the driver's `vk_icdGetInstanceProcAddr`
  plus an empty layer list).
- `Entry::load_from`, the `_lib_guard` field and the `libloading::Library`
  import are left out there (crates.io libloading has no `Library` on Hermit).

Every other target builds exactly the upstream code.
