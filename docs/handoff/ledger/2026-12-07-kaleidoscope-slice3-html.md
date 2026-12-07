# Kaleidoscope Slice 3: Unify HTML Entity Decoding & Windows-1252 onto `sex-html::entities`

- **Date:** 2026-12-07
- **Base:** `origin/master` (`71f20a827`)
- **Formatted code delta (`rustfmt`, excluding comments & tests):** **-92 lines**
  - `apps/kaleidoscope/src/html_text.rs`: `1,078 → 882` (`-196`)
  - `crates/sex-html/src/parse.rs`: `687 → 495` (`-192`)
  - `crates/sex-html/src/entities.rs`: `0 → 294` (`+294`)
  - `crates/sex-html/src/lib.rs`: `250 → 251` (`+1`)
  - `apps/kaleidoscope/src/main.rs`: `3,060 → 3,061` (`+1`)

## Summary
- Extracted a shared, `core`+`alloc`-only `crates/sex-html/src/entities.rs` module implementing HTML character reference decoding (`decode`, `named`, `decode_entity_bytes`) and Windows-1252 mapping (`windows_1252`, `cp1252`).
- Replaced duplicate entity/CP1252 tables in both `crates/sex-html/src/parse.rs` and `apps/kaleidoscope/src/html_text.rs` with the single shared implementation (`sex-html` now also gains the full Latin-1 + Greek + symbol named entity table).
- Wired `tests/browser_html_text.rs` and `scripts/https_html_gate.py` to include `crates/sex-html/src/entities.rs` for standalone `rustc --test` host gates.

## Verification
- `cargo test -p sex-html` — all unit & integration tests passed.
- `rustc --edition=2021 --test tests/browser_html_text.rs` — 28/28 passed.
- `cargo check -p kaleidoscope --target x86_64-sex.json -Z build-std=core,alloc -Z build-std-features=compiler-builtins-mem` — passed.
- `python3 scripts/self_wait_pin.py check` — passed.
