# Kaleidoscope Slice 4: Replace Custom `script.rs` Interpreter with `sex-js::reader_script`

- **Date:** 2026-12-07
- **Base:** `origin/master` (`71f20a827`)
- **Formatted code delta (`rustfmt`, excluding comments & tests):** **-6,543 lines**
  - `apps/kaleidoscope/src/script.rs`: `6,549 → 14` (`-6,535`)
  - `apps/kaleidoscope/src/fmath.rs`: `185 → 0` (`-185`)
  - `apps/kaleidoscope/src/lib.rs`: `7 → 5` (`-2`)
  - `apps/kaleidoscope/src/main.rs`: `3,060 → 3,059` (`-1`)
  - `apps/kaleidoscope/examples/html_text_oracle.rs`: `0 → 9` (`+9`)
  - `crates/sex-js/src/lib.rs`: `882 → 905` (`+23`)
  - `crates/sex-js/src/reader_script.rs`: `0 → 148` (`+148`)

## Summary
- Added `Script::new_bare` to `crates/sex-js/src/lib.rs` (skips the 4,600-line DOM `prelude.js` for fast, isolated evaluation; runs native machine code under `cfg(sexjs_native)` on `x86_64-sex` and lazy `wasmi` on host).
- Added `crates/sex-js/src/reader_script.rs` implementing bounded `document.write` / `document.writeln` (`MAX_SOURCE = 16384`, `MAX_OUTPUT = 4096`, `eval` disabled, virtual step budget stopping runaway loops in <1 ms).
- Replaced `apps/kaleidoscope/src/script.rs` with a 14-line wrapper over `sex_js::reader_script::run_document_write` and deleted `apps/kaleidoscope/src/fmath.rs`.
- Switched `scripts/sexnet_jobs_host_gate.sh` (`browser_script`, `browser_html_text`) and `scripts/https_html_gate.py` (`html_text_oracle`) from bare `rustc` to Cargo so CI runs them with `sex-js` linked.

## Verification
- `cargo test -p kaleidoscope --no-default-features --release --test browser_script --test browser_html_text` — 50/50 + 25/25 passed (~0.30s + 0.02s on host `wasmi`).
- `cargo test -p sex-js --lib` — 141/141 passed.
- `cargo check -p kaleidoscope --target x86_64-sex.json -Z build-std=core,alloc -Z build-std-features=compiler-builtins-mem` — passed.
- `python3 scripts/self_wait_pin.py check` — passed.
