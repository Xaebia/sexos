# 2026-12-07 — Lean SexOS (`kaleidoscope` Slice 2): Unify `web_page::resolve` onto `sex-html::url` (`-67` `rustfmt` lines)

## Summary
Second consolidation slice for Kaleidoscope's duplicate web engine (`apps/kaleidoscope/src/web_page.rs`).

Replaced Kaleidoscope's hand-rolled RFC 3986 relative URL resolver and dot-segment collapser (`web_page::resolve`) with a thin wrapper over `sex_web::sex_html::url::{resolve, fragment}` (already linked via `sex-web`).

## Invariants Preserved
- Strips `#fragment` from target and resolved URL just like the original `resolve`.
- Enforces `URL_MAX` (1024-byte) output buffer bound.
- Rejects non-`http`/`https` schemes (`mailto:`, `javascript:`, etc.) via `sex_html::url::resolve`.

## Measurement (`rustfmt` code lines, comments & tests excluded)
- `apps/kaleidoscope/src/web_page.rs`: `984` → `917` (**-67 `rustfmt` code lines**; zero new crates in `Cargo.lock`).

## Verification
- `cargo test -p sex-html --lib`: **152 passed, 0 failed**.
- `cargo check -p kaleidoscope --target x86_64-sex.json -Z build-std=core,alloc -Z build-std-features=compiler-builtins-mem`: **passed** (0 errors).
- `python3 scripts/self_wait_pin.py check`: **passed** (`every self-wait pin matches the tree`).
- `x17` check added in `scripts/x17/checks/pr-1296.toml` opening real pages (`http://example.com/` redirect and `https://en.wikipedia.org/wiki/Main_Page`) in Kaleidoscope.
