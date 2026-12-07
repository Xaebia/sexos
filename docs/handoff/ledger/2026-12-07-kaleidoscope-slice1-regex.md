# 2026-12-07 — Lean SexOS (`kaleidoscope` Slice 1): Unify `regex.rs` onto `sex-js::regexp_engine` (`-519` `rustfmt` lines)

## Summary
First consolidation slice for Kaleidoscope's duplicate web engine (`apps/kaleidoscope/src/{regex,script,html_text,web_page}.rs`).

Replaced Kaleidoscope's hand-rolled 350-line backtracking regular expression AST, compiler, and VM in `apps/kaleidoscope/src/regex.rs` with a thin adapter over the canonical linear-time Thompson NFA (PikeVM) engine in `crates/sex-js/src/regexp_engine.rs` (already linked via `sex-web`).

### Changes
- `crates/sex-web/src/lib.rs`: re-exported `pub use sex_js;` alongside `pub use sex_html;`.
- `apps/kaleidoscope/src/main.rs`: imported `use sex_web::sex_js::regexp_engine;`.
- `apps/kaleidoscope/src/regex.rs`: replaced backtracking AST/compiler/VM with a thin adapter over `crate::regexp_engine::RegExp`, preserving `MAX_PATTERN`, `CAPTURES`, `Error::{Syntax, Limit}`, `Regex::new`, `Regex::find`, and all 3 unit tests (while upgrading adversarial ReDoS handling from backtracking abort to linear-time `O(N*M)` PikeVM matching).
- `tests/browser_script.rs`, `tests/browser_html_text.rs`, `scripts/https_html_gate.py`: included `crates/sex-js/src/regexp_engine.rs` in the standalone `rustc` test/oracle harnesses.

## Measurement (`rustfmt` code lines, comments & tests excluded)
- `apps/kaleidoscope/src/regex.rs`: `572` → `51` (**-521**)
- `apps/kaleidoscope/src/main.rs` + `crates/sex-web/src/lib.rs`: `+2`
- **Total net delta:** **-519 `rustfmt` code lines** (zero new crates in `Cargo.lock`).

## Verification
- `rustc --edition=2021 --test tests/browser_script.rs`: **62 passed, 0 failed**.
- `rustc --edition=2021 --test tests/browser_html_text.rs`: **37 passed, 0 failed**.
- `cargo check -p kaleidoscope --target x86_64-sex.json -Z build-std=core,alloc -Z build-std-features=compiler-builtins-mem`: **passed** (0 errors).
- `python3 scripts/self_wait_pin.py check`: **passed** (`every self-wait pin matches the tree`).
- `x17` check added in `scripts/x17/checks/pr-1295.toml` opening real pages (`https://example.com/` and `https://en.wikipedia.org/wiki/Main_Page`) in Kaleidoscope.
