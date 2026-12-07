# Batch 1g: Retire 25 Zero-Reference Proof Switches in `servers/silk-shell`

- **Date:** 2026-12-07
- **Archive tag:** `archive/proof-switches-1g-2026-12-07`
- **Base:** `origin/master` (`71f20a827`)
- **Formatted code delta (`rustfmt`, excluding comments & tests):** **-1,990 lines**
  - `servers/silk-shell/src/shell/proofs_desktop.rs`: `2,503 → 1,626` (`-877`)
  - `servers/silk-shell/src/shell/proofs_palette.rs`: `1,198 → 699` (`-499`)
  - `servers/silk-shell/src/main.rs`: `4,641 → 4,191` (`-450`)
  - `servers/silk-shell/src/shell/proofs_panels.rs`: `824 → 741` (`-83`)
  - `servers/silk-shell/src/shell/frames.rs`: `1,563 → 1,531` (`-32`)
  - `servers/silk-shell/src/shell/focus.rs`: `304 → 275` (`-29`)
  - `servers/silk-shell/src/shell/proofs_atlas.rs`: `2,077 → 2,059` (`-18`)
  - `servers/silk-shell/src/shell/consts.rs`: `430 → 428` (`-2`)

## Switches Removed (25 switches with 0 references across `.github/workflows`, `scripts/`, `tools/`, `tests/`, `Cargo.toml`, `build.rs`)
- `main.rs` inline proofs: `SEXOS_SCENE_SETTINGS_PROTOCOL_PROOF`, `SEXOS_APP_SURFACE_REQ_PROOF`, `SEXOS_APP_RUNTIME_ABI_PROOF`, `SEXOS_STORAGE_CAP_PROOF`, `SEXOS_ATLAS_OVERVIEW_PROOF`, `SEXOS_LIFECYCLE_PROOF`, `SEXOS_SPINDLE_KEYBOARD_PROOF`, `SEXUSB_SYNTHETIC_SLOT2`
- `proofs_desktop.rs`: `SEXOS_FRAME_LIGHTS_POINTER_PROOF`, `SEXOS_LIFECYCLE_MULTITAB_PROOF`, `SEXOS_WINDOW_DRAG_PROOF`, `SEXOS_SPINDLE_REAL_KEYBOARD_FOCUS_PROOF`, `SEXOS_CURSOR_AUTODEMO`, `SEXOS_VISIBLE_FOCUS_TOPBAR_PROOF` (plus `emit_chrome_diagnostics` in `frames.rs` and `focus.rs` block)
- `proofs_palette.rs`: `SEXOS_APP_LAUNCHER_PROOF`, `SEXOS_APP_LAUNCHER_HELP_PROOF`, `SEXOS_APP_LAUNCHER_HELP_PROOF_V1`, `SEXOS_APP_LAUNCHER_VISUAL_KEYS_HELP_PROOF`, `SEXOS_APP_REGISTRY_READONLY_PROOF`, `SEXOS_APP_REGISTRY_FILTER_SORT_PROOF`, `SEXOS_APP_REGISTRY_LAUNCH_INTENT_PROOF`, `SEXOS_PALETTE_REJECTS_APP_OPEN_PROOF`
- `proofs_panels.rs`: `SEXOS_LINEN_SEARCH_FILTER_PROOF`, `SEXOS_BELL_FILTER_PROOF`
- `proofs_atlas.rs`: `SEXOS_ATLAS_PREVIEW_PROOF`

## CI-Reachable & Referenced Switches Explicitly KEPT
- **KEPT** `SEXOS_SEXFILES_REAL_BLOCK_PROOF` (CI-reachable gate switch, untouched)
- **KEPT** `SEXOS_SEXFILES_BOOT_PROOF` (CI-reachable gate switch, untouched)
- **KEPT** `SEXOS_PERSISTENCE_REBOOT_PROOF` (CI-reachable gate switch, untouched)
- **KEPT** `sexfiles_quil_persistence_proof` (CI-reachable gate switch, untouched)
- **KEPT** all 104 referenced `silk-shell` switches (e.g., `SEXOS_SILK_DRAG_REJECT_PROOF`, `SEXOS_SILK_FOCUS_REJECT_PROOF`, `SEXOS_SILK_WINDOW_MOVE_PROOF`, `SEXOS_KEYBOARD_CURSOR`, `SEXOS_COLLAR_REVIEW_PROOF`, and all `scripts/run_daily_driver_proof.sh` switches held for Batch 2).

## Verification
- `cargo check -p silk-shell --target x86_64-sex.json -Z build-std=core,alloc -Z build-std-features=compiler-builtins-mem` — passed.
- `python3 scripts/self_wait_pin.py add observer servers/silk-shell/src/main.rs ...` + `python3 scripts/self_wait_pin.py check` — passed (`every self-wait pin matches the tree`).
