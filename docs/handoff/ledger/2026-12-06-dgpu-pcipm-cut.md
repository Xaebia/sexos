# Kernel dGPU PCI-PM reuse and Ring-0 NVIDIA chip table removal

- Deleted the duplicated Ring-0 NVIDIA PCI chip table and custom PCI-PM helper from `kernel/src/hal/dgpu.rs`, reusing `sex_pcipm::pm` directly (`-110` formatted lines in `kernel/src/`, `0` lines added to any Ring-0 crate — net-negative on both `kernel/src/` and total Ring-0 privileged code).
- Lowered `spec/kernel_budget/` by `-100` in `spec/kernel_budget/2026-12-06-dgpu-pcipm-cut.toml`.
