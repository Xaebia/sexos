# 2026-12-18T12-24-00Z_mw3_rtx_desktop_grill_fixes

- **Timestamp:** `2026-12-18T12:24:00Z`
- **Teacher:** `google/gemini-frontier` (`cot_access=summary`, `effort=medium`)
- **Domain:** `rust-os-gpu-driver`
- **Verifier:** `PASS` via `cargo test -p sex-gpu-nv -p sex-laptop && make -C ports/mesa check && cargo build --release -p sexgpu-nv -p sexdisplay --target x86_64-sex.json -Z build-std=core,alloc -Z build-std-features=compiler-builtins-mem && cargo test -p sexdisplay --lib --no-run --target x86_64-apple-darwin -Z build-std=std,panic_abort && python3 scripts/tests/test_kernel_design_guardrails.py && python3 scripts/check_architectural_truth.py` (repaired=True)

## Task
Resolve all 6 Gap-Auditor A items on mw3/rtx-desktop: fix SwapchainCaps C/Rust bit-layout mismatch, enable nvk-program-service in default sexgpu-nv build integrated with gpu-clean-release, retain ComputeSubmitRing in DesktopOffloadEngine with real CE2/compute/HDMI execution and deferred sexdisplay reprobe, wire VramDirect register_backing and HDR formats in vk_swapchain, handle OP_DEVICE_SLEEP in sexgpu-nv and sexdisplay, and reorder NVGSP.PAK check before NIC_BITS.

## Context
Worktree: .worktrees/mw3-rtx-desktop (branch mw3/rtx-desktop)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Aligned sexos_nvk_wsi.c and test_wsi.c with SwapchainCaps::pack ([63:48]=max_refresh_hz, [47:40]=min_image_count, [39:32]=max_image_count, [31:24]=formats_mask, [23:16]=present_modes_mask, [15:0]=cap_flags) and added 6-field parity assertions to check_wire.py. Added A2Rgb10 and Fp16LinearRec2020 to SUPPORTED_FORMATS_MASK and wired handle_register_image_with_lookup -> register_backing into OP_SWAPCHAIN_REGISTER_IMAGE.
**Action:**
```
Updated sexos_nvk_swapchain.h, sexos_nvk_wsi.c, test_wsi.c, check_wire.py, vk_swapchain.rs, and sexdisplay/src/main.rs; ran make -C ports/mesa check.
```
**Observation:**
```
check_wire.py verified 16+35+21 constants and 6 SwapchainCaps fields; all 8 C host suites including test_wsi passed.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Moved NVGSP.PAK presence/parse checks ahead of device_command(NIC_BITS) and BAR0 reads. Decoupled nvk-program-service from the x17-only diagnostic-nvk-program-channels fixture and enabled nvk-program-service in default Cargo.toml, initializing LiveNvkV3 via try_open_v3_service inside release_when_asked/serve_until_release alongside DISPLAY_OFFLOAD_OP, OP_DEVICE_SLEEP (verified caller_pd==0, no reply in sex-pdx/kernel), and RELEASE_OP.
**Action:**
```
Updated sexgpu-nv Cargo.toml, main.rs, program_channel.rs, graphics_fresh_vas.rs, nvk_v3_fixture.rs, dgpu_policy.rs, rtx_offload.rs, and sexdisplay/src/main.rs; added ComputeSubmitRing::init_in_place and flush_staging_complete in compute_ring.rs so DesktopOffloadEngine retains ComputeSubmitRing on heap without stack bloat.
```
**Observation:**
```
Initial llvm-objdump check caught a 21,040 B stack frame in init_compute_ring; switching to ComputeSubmitRing::init_in_place reduced sexgpu-nv release ELF max stack frame to 8,312 B (< 16 KiB).
```

## Verifier Notes
llvm-objdump max stack frame in sexgpu-nv release ELF = 8,312 B; diagnostic-nvk-program-channels feature check also passed; sexdisplay Rust host test binary compiled for x86_64-apple-darwin.
