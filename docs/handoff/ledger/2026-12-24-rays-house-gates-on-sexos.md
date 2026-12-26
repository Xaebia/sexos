# 2026-12-24: Rays House gates as a SexOS program (fp-engine renderer over NVK)

**What.** `apps/rays-house-gates` (its own workspace, `scripts/build_rays_house_gates.sh`) links
fp-engine's whole renderer crate `foreplay-render` and the Rays House gates crate
`foreplay-rays-gate` (xirtus/Foreplay PR 466) with the NVK driver archive. It runs:
- the competitive gate: proptest invariants (160 cases), 8 pre-tonemap linear-HDR parity scenes
  (M1 point/emissive/opacity-mask on both ray backends, M2 multi-light, M3 one bounce, full
  renderer vs the reference path tracer), the A/B scorecard and the 1080p frame benchmark;
- the moonshot gate (moonshots 1 to 6).

It prints `[rayshouse.gate] ...` lines and exits 0 when every gate passes (1 a gate failed, 10 no
GPU). It needs `NVK_LIB_DIR` (fork branch `vendor/nvk-lib-<commit>`, 888fd0992 or later:
older archives swap half-float halves (PR 1806), and those before e92bb9045 also panic in their
private std on the first environment read).

**Vendored crate changes.**
- `vendor/wgpu-core-30.0.2/build.rs`: the `gles` cfg leaves out hermit. fp-engine's workspace
  turns on wgpu's default `gles` feature, and wgpu-hal has no GL backend on SexOS.
- `vendor/proptest-1.12.0` (new): the invalid-UTF-8 `OsString` strategy imports
  `std::os::hermit::ffi::OsStringExt` on hermit. See its `SEXOS_CHANGES.md`.

**Loader rule.** The first link held XRSTORS bytes by chance (a RIP-relative displacement
`0f c7 1d ...`). So `build.rs` reads `SEX_LAYOUT_SEED` (section shuffle), and the build script
links again until `scripts/key_bytes.py` is clean. Seed 1 was clean on 12-24.

**Results.** Linux lavapipe: all gates PASS in 22 s. Image size: 19.6 MB, under the 32 MiB
program image.

**x17 RTX (v640).**
- First run: ray queries work (backend WgpuRayQuery), and the frame benchmark runs 8 ms p95 at 1080p (SexOS `Instant` reads whole ms only). Three checks failed, all of them in the denoiser.
- Driver probes (`src/probe.rs`): barriers, shared memory and unpacking were exact, but the denoiser's blue was 1.0 in every pixel. The cause is a NAK half swap in `pack2x16float` with a constant; it is fixed in PR 1806 (ledger 2026-12-24-nak-f2fp-half-swap).
- Relinked against fork `vendor/nvk-lib-888fd0992`: every gate PASS (61.7 s).

Build against `vendor/nvk-lib-888fd0992` or later. Any older archive keeps the half swap.
