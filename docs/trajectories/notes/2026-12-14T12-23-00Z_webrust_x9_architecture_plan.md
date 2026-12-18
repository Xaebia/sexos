# 2026-12-14T12-23-00Z_webrust_x9_architecture_plan

- **Timestamp:** `2026-12-14T12:23:00Z`
- **Teacher:** `google/gemini-4-carbon` (`cot_access=summary`, `effort=medium`)
- **Domain:** `architecture-x9-sexos-3d`
- **Verifier:** `PASS` via `python3 structural & cross-repo file reference verification` (repaired=False)

## Task
Evaluate whether and how to build WebRust vs. alternative Rust-in-browser models for X9, Kintsugi, and SexOS to replace Three.js and the legacy web stack, and produce an architectural report and phased execution plan.

## Context
Repos: /Users/xmacbookm5/Projects/x9 (sxp-wire, sxp-ui, sxp-wasm, sxp-sexos, kintsugi) and /Users/xmacbookm5/Projects/Sex (sex-gl, sex-3d, sex-satin, sex-bobbin, sex-pku-compartment, sex-pku-callgate).

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Survey both /Users/xmacbookm5/Projects/x9 and /Users/xmacbookm5/Projects/Sex to ground the WebRust analysis in existing zero-copy, PKU, WASM, and 3D GPU crates rather than proposing redundant abstractions.
**Action:**
```
read_file(x9/Cargo.toml, x9/crates/sxp-ui/src/lib.rs, x9/crates/sxp-wasm/src/lib.rs, x9/crates/kintsugi/src/lib.rs, Sex/ARCHITECTURE.md)
```
**Observation:**
```
Found Kintsugi already implements 7 non-POSIX pillars (PKU tab keys 2..15, WD=1 content-addressed KintsugiArena, SharedWasmCodeSlab, Sxp9Ring, sex-scanout-pacing, VK_SEXOS_surface + SXTP 240Hz teleport), and sxp-ui already reserves UiKind::Canvas3D (0x08) and WasmApp (0x11).
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Inspect SexOS native 3D and PKU call-gate crates (sex-gl, sex-3d/src/gpu, sex-satin, sex-bobbin, sex-pku-callgate) to compare fat-WASM engines vs. split host-engine + thin Rust cartridges.
**Action:**
```
read_file(Sex/crates/sex-gl/src/lib.rs, Sex/crates/sex-3d/src/gpu/sexos_native.rs, Sex/crates/sex-pku-callgate/src/lib.rs)
```
**Observation:**
```
sex-gl provides no_std PBR, WebXR, glTF parsing, and VK_SEXOS_surface (<3ms direct scanout); sex-3d provides CWBVH, ReSTIR+SVGF, physics, wgpu, and 0-syscall UsermodeSubmitRing + Syscall 90 GPUDirect DMA; sex-pku-callgate enables 84-cycle (~28ns) Ring-3 WRPKRU transitions.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Reject both client-side Rust source compilation (300MB compiler bloat) and Chrome-style fat-engine-in-WASM (25MB bundles, double copies into 32-bit linear RAM, chatty draw imports). Synthesize a 3-tier WebRust Split Runtime (Tier 1 SX3D zero-copy binary ECS, Tier 2 5-40KiB Rust->WASM batch command-ring cartridges + Naga WGSL compute, Tier 3 SexOS ~28ns PKU native cartridges) and write the full report and 6-phase plan.
**Action:**
```
write_file(webrust_architecture_report_and_plan.md) && verify referenced crates
```
**Observation:**
```
Artifact created and verified (>18 KB) with complete crate blueprint (sxp-3d, kintsugi-3d, webrust-abi, webrust-sdk) and Phases 0-5 verification gates.
```

## Verifier Notes
Verified artifact completeness and all cross-referenced x9 and SexOS crate paths.
