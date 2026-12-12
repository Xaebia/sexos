# 2026-12-07 — Lean SexOS (Batch 1a): Remove Unused `weft/fallback-fonts` Feature

## Summary
Batch 1a of the approved dead-switch retirement series (archived at tag `archive/proof-switches-1a-2026-12-07` on `origin/master` `71f20a827`).

### Removed
- `fallback-fonts` feature in `crates/weft/Cargo.toml` and `crates/weft/src/text.rs` (0 references across `.github/workflows`, `scripts/`, `tools/`, `tests/`, `Cargo.toml`, and `build.rs`).

### Kept (per Rule 2 re-check)
- `jit-profile` (`crates/sex-js`, `apps/web`): referenced by `scripts/build_web_jit.sh:8` (`SEXOS_WEB_JIT_PROFILE=1`) and `crates/sex-js/tests/dom.rs:1696`.
- `profile` (`crates/sex-web`): referenced by `crates/sex-web/examples/bench.rs` (`--features profile`) and delegates to `sex-js/jit-profile`.

## Measurement (`rustfmt` code lines, comments & tests excluded)
- `crates/weft/src/text.rs`: `392` → `379` (**-13 `rustfmt` code lines**; `-2` lines in `crates/weft/Cargo.toml`).

## Verification
- `cargo test -p weft --lib`: **103 passed, 0 failed**.
- `cargo test -p weft --features color-emoji --lib`: **104 passed, 0 failed**.
- `python3 scripts/self_wait_pin.py check`: **passed** (`every self-wait pin matches the tree`).
