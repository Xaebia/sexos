# wgpu-core 30.0.2: Vulkan backend on SexOS

Source: the official crates.io `wgpu-core` 30.0.2 archive. Archive SHA-256:
`ad661da2ee99f208c30090b585284b2ab5b8bf2358ddf2d2215592808ec62f1a`.
Licence unchanged (MIT OR Apache-2.0).

Two lines change, both adding `target_os = "hermit"` (SexOS programs) next to
Windows/Linux/Android/FreeBSD: the `windows_linux_android` cfg alias in
`build.rs`, and the target cfg of the `wgpu-core-deps-windows-linux-android`
dependency in `Cargo.toml` (which turns on wgpu-hal's Vulkan backend).
