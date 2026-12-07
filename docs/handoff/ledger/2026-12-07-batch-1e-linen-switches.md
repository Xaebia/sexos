# Batch 1e: Retire 6 Zero-Reference Proof Switches in `servers/linen`

- **Date:** 2026-12-07
- **Archive tag:** `archive/proof-switches-1e-2026-12-07`
- **Base:** `origin/master` (`71f20a827`)
- **Formatted code delta (`rustfmt`, excluding comments & tests):** **-863 lines**
  - `servers/linen/src/main.rs`: `2,884 → 2,023` (`-861`)
  - `servers/linen/build.rs`: `18 → 16` (`-2`)

## Switches Removed (0 references across `.github/workflows`, `scripts/`, `tools/`, `tests/`, `Cargo.toml`, `build.rs`)
1. `SEXOS_LINEN_SEXFILES_METADATA_PROOF` (`run_metadata_bridge_proof`)
2. `SEXOS_LINEN_SEXFILES100_PROOF` (`linen_init_session`, `linen_readback_verify`)
3. `SEXOS_SEXOBJECT_OQ5_PROOF` (`run_oq5_proof`)
4. `SEXOS_LINEN_DISK_OBJECT_PROOF` (`run_linen_disk_object_proof`)
5. `cfg!(linen_diskfs_slot_proof)` / `SEXOS_LINEN_DISKFS_SLOT_PROOF` (`run_linen_diskfs_slot_proof`, `build.rs` rerun hook)
6. `SEXOS_LINEN_DISKFS_PERSISTENCE_100_AP2` (`run_linen_diskfs_ap2_proof`, `build.rs` rerun hook)

## Switches & Anchors Kept (per Rule 2)
- `LINEN_REBOOT_RESTORE_CURRENT_TIER_PROOF` (`cfg!(linen_reboot_restore_current_tier_proof)`) — referenced by `scripts/run_daily_driver_proof.sh:218,661` (held for Batch 2).
- `LINEN_OBJECT_UX_CURRENT_TIER_PROOF` (`cfg!(linen_object_ux_current_tier_proof)`) — referenced by `scripts/run_daily_driver_proof.sh:219,662` (held for Batch 2).
- `AP1B_SEXFILES100_BEGIN_MARKER` (`"linen.sexfiles100.audit.begin"`) + `core::hint::black_box` anchor and `[linen.sexfiles100.audit.skip]` default boot marker — checked by `scripts/entrypoint_build.sh:203` (`strings iso_root/servers/linen | grep "linen.sexfiles100.audit.begin"`).

## Verification
- `cargo check -p linen --target x86_64-sex.json -Z build-std=core,alloc -Z build-std-features=compiler-builtins-mem` — passed.
- `python3 scripts/self_wait_pin.py check` — passed (`every self-wait pin matches the tree`).
