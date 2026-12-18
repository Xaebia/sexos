# 2026-12-18T11-36-00Z_mw3_rtx_desktop_stack_wsi_hybrid

- **Timestamp:** `2026-12-18T11:36:00Z`
- **Teacher:** `google/gemini-frontier` (`cot_access=summary`, `effort=medium`)
- **Domain:** `rust-os-gpu-driver`
- **Verifier:** `PASS` via `cargo test -p sex-gpu-nv -p sex-laptop && make -C ports/mesa check && cargo build --release -p sexgpu-nv -p sexdisplay --target x86_64-sex.json -Z build-std=core,alloc -Z build-std-features=compiler-builtins-mem && python3 scripts/tests/test_kernel_design_guardrails.py && python3 scripts/check_architectural_truth.py` (repaired=True)

## Task
Integrate PR #1502 and Wave 2 GMMU/Compute/SM86/Ozaki modules, fix PD 53 (sexgpu-nv) 1.13 MiB user stack overflow and add FLR/reset recovery, wire VK_SEXOS_surface swapchain backing compositing + timeline retirement across sexdisplay and Mesa WSI, and implement default RTX desktop compositor offload + Hybrid H3-H6 policy.

## Context
Repo: Sex (.worktrees/mw3-rtx-desktop, branch mw3/rtx-desktop), crates: sex-gpu-nv, sexgpu-nv, sexdisplay, sex-laptop, sex-pdx, kernel, ports/mesa

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Audit stack frame sizes in sexgpu-nv and sex-gpu-nv against the 1 MiB guard-paged service stack; move ProgramVram, PinTable, PageTablePool, DynamicVas, nvk_v3_fixture::Service, and DesktopOffloadEngine::ComputeArena to zeroed heap boxes and route RM RPC frames through static BSS scratch via Session::call_with.
**Action:**
```
Updated msgq.rs, rm.rs, program_vram.rs, vas_map.rs, nvk_v3_fixture.rs, program_channel.rs, graphics_fresh_vas.rs, main.rs (HEAP_BYTES=2 MiB); built sexgpu-nv for x86_64-sex.json and inspected llvm-objdump subq %rsp.
```
**Observation:**
```
Default release ELF max stack frame is 12,920 bytes (_start 3,112 B, rm_bringup 3,544 B); nvk-program-service ELF max frame is 8,312 bytes.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Replace acknowledge_presented() stub in sexdisplay vk_swapchain.rs with real DmaLend/VramDirect backing resolution, Xrgb8888/Argb8888/A2Rgb10/Fp16LinearRec2020 pixel compositing in text_run and surface_text_fg_at_scaled, and flip-retired release_timeline_point tracking via OP_SWAPCHAIN_QUERY_TIMELINE; wire ports/mesa/winsys/sexos_nvk_wsi.{c,h} and sexos_nvk_window_check.c.
**Action:**
```
Updated vk_swapchain.rs, sexdisplay/src/main.rs, gpu_direct.rs, sexos_nvk_swapchain.h, check_wire.py, test_swapchain.c, nvk_platform.rs, sexos_nvk_platform.h, sexos_nvk_wsi.{c,h}, test_wsi.c, sexos_nvk_window_check.c, sexos-nvk-full.patch and ran make -C ports/mesa check.
```
**Observation:**
```
check_wire.py (16+35+21 constants) and all 8 C host tests including test_swapchain and test_wsi passed.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Wire Wave 2 compute/GMMU/SM86/Ozaki modules, nvidia_desktop_strip paired boot memory region, power::PROFILE CTL_DGPU_USE reporting, FLR/BAR0 reset recovery, and Hybrid H3-H6 BootProfile + ClientHoldTracker across sexgpu-nv, sexdisplay::rtx_offload, sex-laptop::dgpu_policy, kernel/src/{boot_memory,init}.rs, and limine.cfg.
**Action:**
```
Added reset.rs, desktop_offload.rs, rtx_offload.rs, kernel_budget/2026-12-18-nvidia-desktop-strip.toml, ran update_abi_hashes.sh, and verified cargo build --release -p sexgpu-nv -p sexdisplay --target x86_64-sex.json, cargo test -p sex-gpu-nv -p sex-laptop, kernel guardrails, architectural truth, and limine/editions tests.
```
**Observation:**
```
Release builds for sexgpu-nv, sexdisplay, and sex-kernel check passed with 0 errors; sex-gpu-nv + sex-laptop unit/integration tests passed; 12 kernel guardrail tests and all Python gates passed.
```

## Verifier Notes
Fixed Wave 2 struct/method mismatches in desktop_offload.rs, page-aligned backing_handle in sexos_nvk_wsi.c, and limine.cfg entry match. sexdisplay Rust host unit tests compiled for x86_64-apple-darwin with 0 errors but could not execute on ARM64 Mac without Rosetta.
