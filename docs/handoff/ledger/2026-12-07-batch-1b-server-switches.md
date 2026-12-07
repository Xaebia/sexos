# 2026-12-07 — Lean SexOS (Batch 1b): Remove Zero-Ref Proof Switches in `sexstore`, `sexbell`, `sexinput`, `silkbar` (`-544` `rustfmt` lines)

## Summary
Batch 1b of the approved dead-switch retirement series (archived at tag `archive/proof-switches-1b-2026-12-07` on `origin/master` `71f20a827`).

### Removed (confirmed 0 references across `.github/workflows`, `scripts/`, `tools/`, `tests/`, `Cargo.toml`, and `build.rs`)
- `servers/sexstore/src/main.rs`: `SEXOS_SEXSTORE_KV_PROOF` + `kv_*_for_proof` + `run_kv_contract_proof_stage` (`-195` fmt lines).
- `servers/sexbell/src/main.rs`: `SEXOS_BELL_BRIDGE_STUB_PROOF`, `SEXOS_BELL_LANE_RENAME_PROOF` + `maybe_run_bell_bridge_status_stub`, `maybe_run_bell_lane_rename_proof` (`-36` fmt lines).
- `servers/sexinput/src/main.rs`: `cfg(sexos_synthetic_input_proof)`, `SEXOS_SILKBAR_CLICK_PROOF`, `SEXOS_CURSOR_AUTODEMO` + dead synthetic drag/click/autodemo blocks (preserving `[proof.gate.state]`, `[cursor.autodemo.gate]`, `[sexinput.synthetic.silkbar_click.disabled]`, and live `SEXOS_KEYBOARD_CURSOR`/`SEXOS_KEYBOARD_PROOF`) (`-257` fmt lines).
- `servers/silkbar/src/main.rs`: `SEXOS_SILKBAR_CLOCK_FORCE_STALL_PROOF` + force-stall branch (`-56` fmt lines).

### Kept (Rule 2 re-check)
- `cfg(device_model)` in `servers/sexbell/src/hda.rs`: actively emitted by `fuzz/drivers/build.rs:4` for the driver fuzzer.

## Measurement (`rustfmt` code lines, comments & tests excluded)
- `servers/sexstore/src/main.rs`: `1,006` → `811` (`-195`)
- `servers/sexbell/src/main.rs`: `1,540` → `1,504` (`-36`)
- `servers/sexinput/src/main.rs`: `1,686` → `1,429` (`-257`)
- `servers/silkbar/src/main.rs`: `950` → `894` (`-56`)
- **Total net delta:** **-544 `rustfmt` code lines**.

## Verification
- `cargo check -p sexstore -p sexbell -p sexinput -p silkbar --target x86_64-sex.json -Z build-std=core,alloc -Z build-std-features=compiler-builtins-mem`: **passed** (0 errors).
- `python3 scripts/self_wait_pin.py check`: **passed** (`every self-wait pin matches the tree`).
- `x17` check added in `scripts/x17/checks/pr-1298.toml` covering `sexbell` hotswap, live desktop/silkbar screenshot, and `crashes`.
