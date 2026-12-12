# 2026-12-07 — Lean SexOS (Batch 1d): Remove Zero-Ref Proof Switches in `spindle`, `sexdrive`, `quil`, `sexdisplay` (`-584` `rustfmt` lines)

## Summary
Batch 1d of the approved dead-switch retirement series (archived at tag `archive/proof-switches-1d-2026-12-07` on `origin/master` `71f20a827`).

### Removed (confirmed 0 references across `.github/workflows`, `scripts/`, `tools/`, `tests/`, `Cargo.toml`, and `build.rs`)
- `apps/spindle/src/main.rs`: `SEXOS_SPINDLE_ALIASES_PROOF`, `SEXOS_SPINDLE_APPS_REGISTRY_PROOF`, `SEXOS_SPINDLE_HELP_POLISH_PROOF` + `run_help_polish_proof` (`-81` fmt lines; does not touch the idle loop modified by `#1289`).
- `apps/sexdrive/src/{main,gate_ping}.rs`: `SEXOS_STORAGE_100_IO_READ_PROBE`, `SEXOS_GATE_FAULT_PROBE` (`-173` fmt lines).
- `servers/quil/src/main.rs`: `SEXOS_QUIL_DISKFS_SLOT_PROOF`, `SEXOS_STORAGE_CAP_PROOF` + `run_quil_diskfs_slot_min_proof`, `quil_storage_cap_probe` (`-128` fmt lines).
- `servers/sexdisplay/src/main.rs`: `SEXOS_SILK_RENDER_PROOF_PROFILE` + `top_strip_render_proof` (`-202` fmt lines).

### Kept (CI-reachable / non-zero-ref)
- `cfg(sexfiles_quil_persistence_proof)` in `servers/quil/src/main.rs` (referenced in `sexos_build_spec.toml`).
- All live Spindle/SexDrive/Quil/SexDisplay boot markers and runtime paths.

## Measurement (`rustfmt` code lines, comments & tests excluded)
- `apps/spindle/src/main.rs`: `5,236` → `5,155` (`-81`)
- `apps/sexdrive/src/main.rs`: `5,007` → `4,837` (`-170`)
- `apps/sexdrive/src/gate_ping.rs`: `14` → `11` (`-3`)
- `servers/quil/src/main.rs`: `5,574` → `5,446` (`-128`)
- `servers/sexdisplay/src/main.rs`: `10,186` → `9,984` (`-202`)
- **Total net delta:** **-584 `rustfmt` code lines**.

## Verification
- `cargo check -p spindle -p sexdrive -p quil -p sexdisplay --target x86_64-sex.json -Z build-std=core,alloc -Z build-std-features=compiler-builtins-mem`: **passed** (0 errors).
- `python3 scripts/self_wait_pin.py check`: **passed** (`every self-wait pin matches the tree`).
- `x17` check added in `scripts/x17/checks/pr-1301.toml` verifying Spindle `status`, desktop/display render, and zero crashes.
