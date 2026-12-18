# Boot Quil (`servers/quil`) Retirement Survey — Handoff for "Remove the Old Boot Apps" (Stage 2)

- **Date:** 2026-12-07
- **Context:** Stage 1 (`#1132`) removes the legacy BOOT Linen service (`servers/linen/`). This survey captures everything needed for Stage 2: retiring the legacy BOOT Quil service (`servers/quil/`, 6,120 raw lines across 7 files) in favor of the shipped `apps/quil` (`quil-app`, 244 lines over `crates/quil-core` + `crates/quil-ui`).

## 1. What the x17 Actually Runs
- On physical hardware (`sex_pdx::display_boot::quiet_desktop() == true`), `servers/silk-shell/src/shell/builtin_windows.rs:292` runs `spotlight_glue::start_program("quil")`, which launches **`apps/quil`** (`quil-app`).
- The legacy BOOT `servers/quil` stays dormant on real machines (`a2ab7a6d9`, `5ca054da0`).

## 2. Feature Parity Check (`servers/quil` vs `apps/quil`)
- `apps/quil` already has a strict superset of `servers/quil`: find/replace, autosave with revision history (`files::save_document(..., Saved::Auto)`), clipboard, drag-and-drop, tabs, folder sidebar, multi-cursor, lazy large files, KDE/VS Code/Vim/Emacs keymaps, command palette, Go to File, project search, and unsaved-close prompt (`decline_close`).
- The **only** user-facing feature `servers/quil` had that `apps/quil` lacked was **Ctrl+Shift+U Unicode hex code-point entry** (`servers/quil/src/unicode_input.rs`), which is now ported into `crates/quil-ui/src/unicode_input.rs` in Quil Q1.

## 3. Boot-Graph, Slot, and Build Surface Owned by `servers/quil`
- **Build & workspace:**
  - `Cargo.toml` workspace member `servers/quil`
  - `sexos_build_spec.toml` (`manifest = "servers/quil/Cargo.toml"`, `dest_artifact = "iso_root/servers/quil"`)
  - `tools/sexbuild/src/checks.rs:537` (`"servers/quil/src"`)
- **PDX slots & routes:**
  - `crates/sex-pdx/src/lib.rs:523`: `pub const SLOT_QUIL: u64 = 11;`
  - `crates/sex-pdx/src/boot_routes.rs:113`: `route(Shell, SLOT_QUIL, "SLOT_QUIL", Quil, OPT)` + `route(Quil, SLOT_DISPLAY, ...)` + `crates/sex-pdx/tests/boot_routes.rs:63`
  - `servers/sexfiles/src/backends/diskfs.rs:66,2050` & `servers/sexfiles/src/proof.rs:22`: `DISKFS_OBJECT_SLOT_QUIL_LBA` / `sexfiles_quil_persistence_proof`
- **Shell glue (`servers/silk-shell/`):**
  - `servers/silk-shell/src/main.rs:77,1697,2032` (`SLOT_QUIL`, `OP_QUIL_PING`, `OP_HID_EVENT`)
  - `servers/silk-shell/src/shell/quil_panel.rs:430` (`OP_QUIL_OPEN_DISK_DOC`)
  - `servers/silk-shell/src/shell/builtin_windows.rs:292,361`
  - `servers/silk-shell/src/shell/display_client.rs:107`, `launcher_glue.rs:302`, `input.rs:286,584`, `proofs_panels.rs:492-496`

## 4. Gates & Tests Referencing `servers/quil/` (~12 gates)
These gates either hash/grep `servers/quil/src/*.rs` or compile a single module directly and will need retargeting/retirement in Stage 2 (mirroring `#1132` for Linen):
1. `scripts/quil_clipboard_host_gate.sh`
2. `scripts/quil_autosave_host_gate.sh`
3. `scripts/quil_readability_gate.py` (+ `scripts/tests/test_quil_readability_gate.py`)
4. `scripts/clipboard_workflow_gate.py` (+ `scripts/tests/test_clipboard_workflow_gate.py`)
5. `scripts/launcher_workflow_gate.py`
6. `scripts/connected_desktop_gate.py`
7. `scripts/tls_responsiveness_gate.py` (+ `scripts/tests/test_tls_responsiveness_gate.py`)
8. `scripts/alpha_evidence.py` (+ `scripts/tests/test_alpha_evidence.py`)
9. `scripts/check_quil_ui_pixels.py`
10. `scripts/service_custody_host_gate.sh`
11. `scripts/check_self_wait.py:295` (+ `scripts/tests/test_self_wait_source.py:126`)
12. `scripts/check_architectural_truth.py:200`

## 5. Estimated Savings
- Removing `servers/quil/` (6,120 raw lines) plus legacy `silk-shell` `SLOT_QUIL`/`quil_panel.rs` glue removes **~5,600+ `rustfmt` lines**.
