# wgpu 30.0.2: Vulkan backend on SexOS

Source: the official crates.io `wgpu` 30.0.2 archive. Archive SHA-256:
`146fc3d654250e6207921a66c87534c621bc886c70df83dcf466c1d66813810e`.
Licence unchanged (MIT OR Apache-2.0).

One change in `build.rs`: the `vulkan` cfg alias also holds for
`target_os = "hermit"` (SexOS programs, x86_64-sex-std.json), so the Vulkan
backend is compiled there. Nothing else changes. Pairs with
`vendor/wgpu-core-30.0.2` and `vendor/ash-0.38.0`.
