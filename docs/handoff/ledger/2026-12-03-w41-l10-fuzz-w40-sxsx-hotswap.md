# Wave 41 Lane 10 Handoff Ledger — Wave 40 SXSX Capsule, Coordinator & Server Hotswap State Fuzzing

- **Date**: 2026-12-03
- **Lane**: Wave 41 Lane 10 (`W41-L10`)
- **Worktree**: `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l10-fuzz-ota-hygiene`
- **Branch**: `next-wave/w41-l10-fuzz-w40-sxsx-hotswap`

## Summary of Changes

Added 2 new libFuzzer targets covering Wave 40 zero-drop `SXSX` v1 binary state capsules, `QuiesceGate` / `HotswapCoordinator` state machines, and all 7 server hotswap state binary codecs, increasing CI fuzz bins from `87 -> 89` and seeded fuzz targets from `113 -> 115` (`100%` seeded, zero `fuzz/Cargo.lock` churn):

1. **`fuzz/fuzz_targets/fuzz_sxsx_capsule_coordinator.rs`** (5 deterministic seeds in `fuzz/seeds/fuzz_sxsx_capsule_coordinator/`):
   - `SXSX` v1 binary capsule (`crates/sex-hotswap/src/sxsx_capsule.rs`): raw wire fuzzing, encode/decode round-trip, order/duplicate-independent `hash_capability_set`, strict zero capability-inflation refusal, tampered SHA-256 rejection, re-signed SHA-256 deep TLV/header mutation, and truncation/trailing-byte checks.
   - `QuiesceGate` FSM (`crates/sex-hotswap/src/sxsx_capsule.rs`): randomized IPC dispatch/completion, drain timeout & abort, held-IPC strict FIFO replay monotonicity, capability-inflation & tampered-capsule hydration refusal, commit/health-check failure, and rollback recovery.
   - `HotswapCoordinator` (`crates/sex-hotswap/src/quiesce_coordinator.rs`): arbitrary dependency graphs (cycles, self-loops, unknown deps) with topological-order invariant checks, plus guaranteed-acyclic multi-server transactions with injected faults (`QuiesceLatencyUs`, `CorruptExportedCapsule`, `BinarySwapFailure`, `HydrationFailure`, `CanarySampleOverride`) verifying zero-drop commits and exact pre-transaction state restoration on rollback (`reboot_required() == false`).

2. **`fuzz/fuzz_targets/fuzz_server_hotswap_states.rs`** (8 deterministic seeds in `fuzz/seeds/fuzz_server_hotswap_states/`):
   - Cross-server raw byte confusion across all 7 server binary capsule decoders.
   - `sexdisplay` (`servers/sexdisplay/src/hotswap_state.rs`): `DisplayHotswapCapsule` export/hydrate round-trip, tampered & re-signed CRC-32 + SHA-256 deep mutation, truncation rejection.
   - `sexnet` (`servers/sexnet/src/hotswap_state.rs`): `NetHotswapCapsule` export/hydrate, fail-closed SSRF policy preservation, WireGuard TX nonce-floor regression refusal, tamper/re-signed SHA-256/truncation checks.
   - `sexfiles` (`servers/sexfiles/src/hotswap_state.rs`): `FilesHotswapCapsule` export/hydrate, WAL journal replay, FDE slot preservation, tamper/re-signed SHA-256/truncation checks.
   - `sexbell` (`servers/sexbell/src/hotswap_state.rs`): `BellHotswapCapsule` export/hydrate, PCM crossfade splice, fail-closed hardware mic shutter & zeroed capture buffer invariant on tampered capsules.
   - `collar` (`servers/collar/src/hotswap_state.rs`): `CollarHotswapCapsule` export/hydrate, taint monotonicity, zero capability-inflation verification, fail-closed hydration on tampered capsules.
   - `sexdrive` (`servers/sexdrive/src/hotswap_state.rs`): `DriveHotswapCapsule` export/hydrate, strict zero-in-flight-DMA export refusal, tamper/re-signed SHA-256/truncation checks.
   - `silk-shell` (`servers/silk-shell/src/desktop_hub.rs` / `hotswap_state.rs`): `ShellHotswapCapsule` export/hydrate, WCAG AA accent verification, fail-closed `DesktopHub.lock.is_locked()` invariant on tampered capsules.

3. **CI & Manifest Registration**:
   - Registered `fuzz_sxsx_capsule_coordinator` and `fuzz_server_hotswap_states` in `fuzz/Cargo.toml`.
   - Registered both targets in `.github/workflows/assurance.yml` (`cargo check --locked` and time-capped fuzz smoke loop).

## Verification Results

- `cd fuzz && cargo check --locked`: **PASS** (0 errors, 0 warnings on both new targets; `fuzz/Cargo.lock` untouched).
- `ruby -ryaml -e "YAML.load_file('.github/workflows/assurance.yml'); puts 'YAML OK'"`: **PASS** (`YAML OK`).
- Fuzz corpus & CI coverage check (note: `scripts/tests/test_fuzz_corpus_coverage.py` does not exist in this repo; verified directly against `fuzz/Cargo.toml`, `fuzz/seeds/`, and `.github/workflows/assurance.yml`): **PASS** (**89** CI fuzz bins in both `check` and `smoke`, **115 / 115** seeded targets = `100.0%`).
- `python3 -m unittest scripts/tests/test_competitive_matrix.py scripts/tests/test_wave22_architecture_invariants.py scripts/tests/test_wave29_rc_gate.py scripts/tests/test_wave39_ga_gate.py`: **PASS** (`Ran 25 tests — OK`).
