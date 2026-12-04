# Wave 42 Lane 9 (W42-L9) Handoff Ledger — Wave 41 Live Kernel & Peripheral Hotswap E2E Integration & Invariant Test Suite

- **Date:** 2026-12-03
- **Wave / Lane:** Wave 42 / Lane 9 (`W42-L9`)
- **Worktree:** `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l9-kvm-scoreboard`
- **Branch:** `next-wave/w42-l9-ipc-fast-conformance`
- **Base Commit:** `483caba82` (`chore(wave-41): integrate Wave 41 live kernel SXKC, Patchwork orchestrator, canary, IOMMU, dashboard & 89 CI fuzz bins (410 lanes)`)

## Deliverables

1. **`tests/e2e_w41_live_kernel_hotswap.rs`** — **Standalone E2E Integration & Invariant Test Suite (`#![forbid(unsafe_code)]`)**:
   - Directly includes (`#[path = ...]`) all 10 real Wave 41 pure-Rust modules:
     - `crates/sex-hotswap/src/sxkc_kernel_capsule.rs`
     - `crates/sex-hotswap/src/kernel_handoff_plan.rs`
     - `crates/sex-hotswap/src/shadow_canary.rs`
     - `crates/sex-hotswap/src/iommu_dma_preserve.rs`
     - `servers/patchwork/src/live_update_orchestrator.rs`
     - `apps/settings/src/hotswap_dashboard.rs`
     - `servers/sexusb/src/hotswap_state.rs`
     - `servers/sexinput/src/hotswap_state.rs`
     - `servers/sexacpi/src/hotswap_state.rs`
     - `servers/cufflinks/src/hotswap_state.rs`
   - **12 E2E Integration & Invariant Scenarios (`e2e_w41_tests`):**
     1. `e2e_01_full_zero_reboot_live_kernel_hotswap_workflow`: Full zero-reboot live kernel update workflow across `Patchwork` (2-of-3 M-of-N signatures -> `ZeroRebootKernelSxkc`), `KernelHandoffPlanner` + `HandoffStateMachine` (collision-free ELF64 `PT_LOAD` relocation against protected user PDs/DMA/framebuffer/`SXKC`/trampoline + 16-core `SmpRendezvous` park & hydration in `18_400 us < 50 ms`), `SXKC` v1 kernel capsule + `DmaPreservationTable` (`SXDM` v1) encode/decode with zero capability inflation and zero DMA overlap, `ShadowCanaryRunner` soak & `Promote`, and `HotswapDashboardState` `reboots_avoided` increment + `audit_canonical_terminology` check.
     2. `e2e_02_canary_fault_spike_instant_rollback_and_dashboard_transition`: Canary fault spike triggers immediate `RollbackFaultSpike` + `< 4 ms` (`4_000 us`) `RollbackDirective` and transitions `HotswapDashboardState` to `ServerHotswapStatus::RolledBack` with `HistoryEventKind::AutoRollback`.
     3. `e2e_03_canary_latency_regression_and_shadow_diff_instant_rollback`: Canary `p99` latency regression (`RollbackLatencyRegression`) and mirrored shadow-traffic response-hash divergence (`RollbackInvariantViolation`) trigger `< 4 ms` rollback directives and dashboard `InstantRollback`.
     4. `e2e_04_firmware_update_slot_b_reboot_vs_zero_reboot_app_server_kernel`: Sequential OTA bundles prove app (`ZeroRebootAppSwap`), `boot_dag`-ordered core servers (`ZeroRebootServerSxsx`), and `SXKC` kernel (`ZeroRebootKernelSxkc`) remain zero-reboot while firmware (`uefi-capsule` + `limine-stage2`) automatically classifies as `FirmwareRebootRequired` (`SlotB`, `reboot_required == true`) without incrementing `reboots_avoided`, followed by `confirm_slot_b_reboot`.
     5. `e2e_05_sxkc_incompatible_kernel_falls_back_to_slot_b_reboot`: `sex-kernel` with `sxkc_compatible == false` falls back to `FirmwareRebootRequired` (`sxkc_fallback_to_slot_b == true`, `SlotB`).
     6. `e2e_06_peripheral_servers_hotswap_roundtrip_all_four`: Full round-trip across `sexusb` (FIDO2 CTAPHID + HID + `verify_session_continuity`), `sexinput` (chord/layer/gesture + `AutoReleaseOnHydrate`), `sexacpi` (thermal zones + `enforce_failsafe_fan_floors`), and `cufflinks` (LE Audio multipoint + fail-closed `set_adapter_powered(false)`).
     7. `e2e_07_peripheral_servers_tamper_and_invariant_refusal`: SHA-256 tamper refusal across all 4 peripheral capsules plus domain safety refusals (`Fido2SessionLost`, `FailsafeFanFloorViolated`, `DiscoverableWhilePoweredOff`, `decode_or_fail_closed`).
     8. `e2e_08_security_refusal_forged_sxkc_epoch_rollback_and_patchwork_downgrade`: Refuses `SXKC` `RollbackEpoch` (`new <= old`), verifier `StaleEpoch`, and `Patchwork` `RollbackEpochRefused` / `InsufficientSignatures`.
     9. `e2e_09_security_refusal_sxkc_capability_inflation_and_tamper`: Refuses capability rights inflation (both raw mismatch and re-sealed forgery against pre-swap frozen capability digest) and wire bit-flip tampering (`IntegrityMismatch`).
     10. `e2e_10_security_refusal_dma_overlap_into_kernel_sxkc_and_cross_pd`: Refuses DMA overlap into `KernelImage` and `SxkcCapsule` reserved RAM, refuses writable cross-PD DMA overlap (`CrossPdDmaOverlap`), permits explicit `SharedReadOnly` cross-PD DMA, and refuses `SXDM` wire tampering.
     11. `e2e_11_security_refusal_smp_stuck_core_timeout_clean_unpark_abort`: Stuck core 15 exceeding `max_park_us` (`5_000 us`) triggers `SmpParkTimeout`, transitions `HandoffStateMachine` to `Aborted`, and cleanly unparks all 14 previously parked secondary cores (`AbortedUnparked`, `parked_mask == 0`).
     12. `e2e_12_security_refusal_elf_relocation_overlap_and_handoff_budget_overrun`: Refuses ELF64 `PT_LOAD` overlap with protected `ActiveFramebuffer` before any CPU is parked, and enforces the strict `< 50 ms` (`50_000 us`) total handoff budget (`BudgetExceeded` + clean SMP unpark).

2. **`docs/handoff/ledger/2026-12-03-w42-l9-ipc-fast-conformance.md`** (this ledger).

## Verification

Command run in `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l9-kvm-scoreboard`:

```sh
rustc --edition=2021 --test -D warnings tests/e2e_w41_live_kernel_hotswap.rs -o /tmp/w42_l9_e2e && /tmp/w42_l9_e2e
```

Results:
- **Compilation (`-D warnings`, `#![forbid(unsafe_code)]`):** `PASS` — 0 warnings, 0 errors.
- **Full suite execution (`/tmp/w42_l9_e2e`):** `PASS` — `129 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out` (12 new E2E integration & invariant scenarios + 117 included Wave 41 module unit tests).
- **Filtered E2E scenarios (`/tmp/w42_l9_e2e e2e_w41_tests`):** `PASS` — `12 passed; 0 failed; 0 ignored`.
- **Scope Check:** Only `tests/e2e_w41_live_kernel_hotswap.rs` and `docs/handoff/ledger/2026-12-03-w42-l9-ipc-fast-conformance.md` added inside `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l9-kvm-scoreboard` on branch `next-wave/w42-l9-ipc-fast-conformance`. Untouched: `kernel/src/`, `servers/sexgpu-nv/`, root `/Users/xmacbookm5/Projects/Sex`. Zero remote pushes.
