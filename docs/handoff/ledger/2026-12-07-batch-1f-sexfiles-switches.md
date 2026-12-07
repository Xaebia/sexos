# Batch 1f: Retire 10 Zero-Reference Proof Switches in `servers/sexfiles`

- **Date:** 2026-12-07
- **Archive tag:** `archive/proof-switches-1f-2026-12-07`
- **Base:** `origin/master` (`71f20a827`)
- **Formatted code delta (`rustfmt`, excluding comments & tests):** **-970 lines**
  - `servers/sexfiles/src/proof.rs`: `3,247 → 2,338` (`-909`)
  - `servers/sexfiles/src/trampoline.rs`: `576 → 532` (`-44`)
  - `servers/sexfiles/src/gate_ping.rs`: `42 → 33` (`-9`)
  - `servers/sexfiles/build.rs`: `105 → 97` (`-8`)

## Switches Removed (0 references across `.github/workflows`, `scripts/`, `tools/`, `tests/`, `Cargo.toml`, `build.rs`)
1. `SEXFILES_RAMFS_PROOF` (`proof::run_all_proofs` + 8 private RamFS proof helpers)
2. `SEXOS_DISKFS_OBJECT_TABLE_PROOF` (`proof::run_diskfs_object_table_proofs`)
3. `SEXOS_SEXFILES_JOURNAL_PROOF` (`proof::run_sexfiles_journal_proofs`)
4. `SEXOS_SEXFILES_REPLAY_PROOF` (`proof::run_sexfiles_replay_proofs`)
5. `SEXOS_LINEN_SEXFILES_METADATA_PROOF` (`proof::run_linen_sexfiles_metadata_proofs`)
6. `SEXOS_LINEN_DISK_OBJECT_PROOF` (`proof::run_linen_disk_object_proof`)
7. `SEXOS_SEXFILES_FAULT_INJECTION_PROOF` (`proof::run_sexfiles_fault_injection_proofs` + 12 `fault_*` helpers)
8. `SEXOS_SEXFILES_CHECKPOINT_PROOF` (`proof::run_sexfiles_checkpoint_proofs` + 6 `proof_checkpoint_*` helpers)
9. `SEXFILES_ROUTE_AUDIT_ONLY` (inline branch in `trampoline.rs`)
10. `SEXOS_GATE_FAULT_PROBE` (inline block in `gate_ping.rs`)

## CI-Reachable & Referenced Switches Explicitly KEPT
- **KEPT** `SEXOS_SEXFILES_REAL_BLOCK_PROOF` — read by `scripts/master_runtime_gate.sh:683` (CI mandatory gate).
- **KEPT** `SEXOS_SEXFILES_BOOT_PROOF` — read by `scripts/master_runtime_gate.sh` (CI mandatory gate; untouched).
- **KEPT** `SEXOS_PERSISTENCE_REBOOT_PROOF` — read by `scripts/master_runtime_gate.sh` (CI mandatory gate; untouched).
- **KEPT** `sexfiles_quil_persistence_proof` — CI-reachable gate switch (untouched).
- **KEPT** `SEXOS_FILES_CRASH_PROBE` — read by `scripts/files_restart_probe.py`.
- **KEPT** `SEXOS_SEXFILES_REBOOT_PROOF` — read by `scripts/sexfiles_reboot_harness.sh`.
- **KEPT** all `SEXFILES_DISKFS_100_*`, `SEXFS_V0_*`, `SEXOBJECT_*`, `SEXOS_SEXFILES_CAP_RECORD_PROOF`, `SEXOS_SEXFILES_EXTENT_PROOF`, `SEXOS_SEXOBJECT_VIEW_PROOF` switches and their `build.rs` `cfg(sexfiles_diskfs*)` bridges — referenced by `scripts/run_daily_driver_proof.sh` (held for Batch 2).

## Verification
- `cargo check -p sexfiles --target x86_64-sex.json -Z build-std=core,alloc -Z build-std-features=compiler-builtins-mem` (with release `moanplug` staged) — passed.
- `python3 scripts/self_wait_pin.py check` — passed (`every self-wait pin matches the tree`).
