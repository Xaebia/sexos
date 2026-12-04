# Wave 42 Lane 10 Handoff Ledger — Wave 41 SXKC Kernel Handoff, IOMMU DMA, Patchwork & Peripheral Hotswap Fuzzing

- **Date**: 2026-12-03
- **Lane**: Wave 42 Lane 10 (`W42-L10`)
- **Worktree**: `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l10-fuzz-ota-hygiene`
- **Branch**: `next-wave/w42-l10-fuzz-w41-sxkc-patchwork`

## Summary of Changes

Added 2 new libFuzzer targets covering Wave 41 zero-reboot microkernel `SXKC` v1 handoff capsules, physical relocation planning, SMP rendezvous, IOMMU DMA preservation (`SXDM` v1), Patchwork live-update orchestration, shadow canary soak/rollback, Settings hotswap dashboard, and all 4 Wave 41 peripheral hotswap state binary codecs, increasing CI fuzz bins from `89 -> 91` and seeded fuzz targets from `115 -> 117` (`117/117 = 100%` seeded, zero `fuzz/Cargo.lock` churn):

1. **`fuzz/fuzz_targets/fuzz_sxkc_kernel_handoff_iommu.rs`** (5 deterministic seeds in `fuzz/seeds/fuzz_sxkc_kernel_handoff_iommu/`):
   - `SXKC` v1 microkernel state capsule (`crates/sex-hotswap/src/sxkc_kernel_capsule.rs`): raw wire fuzzing, encode/decode round-trip, order-independent `compute_capability_table_sha256`, verified decode enforcement (`ArchMismatch`, `StaleEpoch`, `CapabilityTableDigestMismatch`), tamper without re-hashing, re-signed SHA-256 deep header/record mutation, truncation/trailing-byte rejection, and arbitrary unvalidated capsule semantic checks.
   - Kernel handoff planner, SMP rendezvous & `< 50 ms` state machine (`crates/sex-hotswap/src/kernel_handoff_plan.rs`): arbitrary `ElfLoadSegment`s, `PhysRegion`s, and bounce-pool relocation planning (asserting zero overlap between any relocation move destination and any protected region at 4 KiB page granularity), randomized `SmpRendezvous` park/timeout/abort sequences, and `HandoffStateMachine` phase/budget invariants (`Hydrated` implies `total_elapsed_us < budget_us`).
   - IOMMU DMAR & PCIe device lease preservation (`crates/sex-hotswap/src/iommu_dma_preserve.rs`): raw `SXDM` v1 wire fuzzing, `DmaPreservationTable` encode/decode round-trip, tamper/re-signed SHA-256/truncation/trailing-byte checks, strict cross-PD DMA overlap enforcement (`CrossPdDmaOverlap` unless both mappings are `SharedReadOnly`), and reserved kernel/`SXKC` memory protection (`DmaIntoReservedMemory`).

2. **`fuzz/fuzz_targets/fuzz_patchwork_canary_usb_acpi.rs`** (8 deterministic seeds in `fuzz/seeds/fuzz_patchwork_canary_usb_acpi/`):
   - Cross-protocol raw byte confusion across all 4 Wave 41 peripheral capsule decoders (`SXUS`, `SXIN`, `SXAC`, `SXBT`).
   - Patchwork live update orchestrator (`servers/patchwork/src/live_update_orchestrator.rs`): automatic bundle classification, M-of-N HMAC-SHA256 verification, key revocation/expiry, anti-rollback epoch enforcement, `boot_dag` cycle rejection, zero-reboot accounting, and `SlotB` staging/confirmation.
   - Shadow canary soak & instant rollback (`crates/sex-hotswap/src/shadow_canary.rs`): `CanaryPolicy` validation, `ShadowCanaryRunner` sample & mirrored shadow-payload diffing, terminal verdict latching, `RollbackDirective` alignment, and exact integer percentile monotonicity (`min <= p50 <= p95 <= p99 <= max`).
   - Settings hotswap dashboard (`apps/settings/src/hotswap_dashboard.rs`): randomized server/kernel hotswaps, canary checks, instant rollbacks, A/B slot staging, bounded 32-entry history ring monotonicity, and canonical UI summary rendering.
   - 4 Wave 41 peripheral `hotswap_state.rs` binary codecs:
     - `sexusb` (`servers/sexusb/src/hotswap_state.rs`, `SXUS` v1): encode/decode round-trip, xHCI/HID/FIDO2 `verify_session_continuity`, tamper/re-signed/truncation checks.
     - `sexinput` (`servers/sexinput/src/hotswap_state.rs`, `SXIN` v1): encode/decode round-trip, `resolve_stuck_keys` `AutoReleaseOnHydrate` vs `PreserveHeldKeys` invariants, tamper/re-signed/truncation checks.
     - `sexacpi` (`servers/sexacpi/src/hotswap_state.rs`, `SXAC` v1): encode/decode round-trip, `enforce_failsafe_fan_floor`, fail-safe fan floor violation rejection, tamper/re-signed/truncation checks.
     - `cufflinks` (`servers/cufflinks/src/hotswap_state.rs`, `SXBT` v1): encode/decode round-trip, fail-closed discoverability enforcement when `adapter_powered == false`, tamper/re-signed/truncation checks.

3. **CI & Manifest Registration**:
   - Registered `fuzz_sxkc_kernel_handoff_iommu` and `fuzz_patchwork_canary_usb_acpi` in `fuzz/Cargo.toml`.
   - Registered both targets in `.github/workflows/assurance.yml` (`cargo check --locked` and time-capped fuzz smoke loop).

## Verification Results

- `(cd fuzz && cargo check --locked)`: **PASS** (0 errors, 0 warnings on both new targets; `fuzz/Cargo.lock` untouched).
- `ruby -ryaml -e "YAML.load_file('.github/workflows/assurance.yml'); puts 'YAML OK'"`: **PASS** (`YAML OK`).
- CI & seed coverage verification: **PASS** (**91** CI fuzz bins in both `check` and `smoke`, **117 / 117** seeded targets = `100.0%`).
