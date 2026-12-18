# 2026-12-07 — Lean SexOS (Batch 1c): Remove Zero-Ref Kernel Switches (`SEXOS_JITTER`, `scheduler_wake_proof`) (`-184` `rustfmt` lines)

## Summary
Batch 1c of the approved dead-switch retirement series (archived at tag `archive/proof-switches-1c-2026-12-07` on `origin/master` `71f20a827`).

### Removed (confirmed 0 references across `.github/workflows`, `scripts/`, `tools/`, `tests/`, `Cargo.toml`, and `build.rs`)
- `SEXOS_JITTER`: deleted `kernel/src/jitter.rs` (`-67` fmt lines) and removed `pub mod jitter` (`kernel/src/lib.rs`), `jitter::init()` (`kernel/src/hal/x86_64.rs`), `jitter::delay(Site::Entry)` (`kernel/src/interrupts.rs`), and `jitter::hit`/`jitter::delay` (`kernel/src/scheduler.rs`).
- `cfg(scheduler_wake_proof)`: removed `PROOF_STAGE`/`PROOF_TASK`/`PROOF_HELD*`, `begin_last_runnable_proof`, `proof_kernel_timer_wake`, `finish_last_runnable_proof`, their no-op stubs, and call sites in `kernel/src/scheduler.rs` (`-113` fmt lines) and `kernel/src/interrupts.rs`.

### Kept
- None (both switches in Batch 1c had 0 references).

## Kernel Size & Budget
- `kernel/src` formatted code lines: `28,693` → `28,509` (**-184 `rustfmt` code lines**).
- `crates/sex-kernel-rules/src`: `2,374`.
- **Total privileged (`kernel/src` + `crates/sex-kernel-rules/src`):** `31,067` → `30,883` (**-184**).
- Budget file added: `spec/kernel_budget/2026-12-07-batch-1c-kernel-switches.toml` (`change = -184`, new budget `28,551`).
- ABI input hash updated: `spec/abi_inputs.sha256` (`kernel/src/interrupts.rs` → `689c8c09c87b9e181ab844f6ba5aafd50cba11e4741c7b70df9b13c0766b7a08`).

## Verification
- `cargo check -p sex-kernel --target x86_64-sex.json -Z build-std=core,alloc -Z build-std-features=compiler-builtins-mem`: **passed** (0 errors).
- `python3 scripts/tests/test_kernel_design_guardrails.py`: **9 passed, 0 failed**.
- `cargo test --manifest-path tools/sexbuild/Cargo.toml checks::tests`: **passed**.
- `python3 scripts/self_wait_pin.py check`: **passed** (`every self-wait pin matches the tree`).
