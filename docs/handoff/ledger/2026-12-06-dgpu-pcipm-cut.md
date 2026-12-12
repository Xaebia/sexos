# Kernel dGPU PCI-PM reuse

- Reuses `sex_pcipm::pm` directly in `kernel/src/hal/dgpu.rs` (zero lines added to Ring-0 crates; net-negative in both `kernel/src/` and total Ring-0 privileged code).
- Preserves `nvidia_chip()` and the `[gpu.found] ... chip=<GA104/...>` boot-log line read by the GPU threads.
- Lowered `spec/kernel_budget/` by `-70` in `spec/kernel_budget/2026-12-06-dgpu-pcipm-cut.toml`.
- Note: requires x17 hardware proof by the OTA thread before merge (touches RTX 3070 D0/D3hot transitions).
