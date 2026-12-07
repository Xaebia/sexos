# 2026-12-07 — Lean SexOS (`sexnet` Slice 2): Unify HTTP/1.x GET Builder, Status-Line Parser & Header Terminator onto `sex-http::h1`

## Summary
Second consolidation slice (≤ 500 lines, stacked on `lean/sexnet-slice1` / PR #1288) for the `servers/sexnet` legacy network stack row in `docs/plans/lean-sexos.md`.

Extracted the allocation-free HTTP/1.x wire helpers from `servers/sexnet/src/main.rs` into a shared, unit-tested `crates/sex-http/src/h1.rs` module and removed duplicate/dead HTTP parsing code from `servers/sexnet/src/main.rs`:

1. `crates/sex-http/src/h1.rs` (exported as `sex_http::h1`):
   - `write_get_request(out, host, path, user_agent) -> Option<usize>`
   - `parse_status_line(buf) -> Result<StatusLine, (usize, &'static str)>`
   - `find_header_end(buf) -> Option<usize>`
   - 4 unit tests covering exact wire bytes, capacity bounds, HTTP/1.0 & HTTP/1.1 with/without reason phrase, all 9 rejection reason strings, and `\r\n\r\n` body-offset detection.
2. `servers/sexnet/src/main.rs`:
   - `http_get_build` delegates to `sex_http::h1::write_get_request`.
   - Removed duplicate `parse_http_status_line` and dead `find_crlf` (zero callers).
   - Both response-parsing paths delegate to `sex_http::h1::parse_status_line` and `sex_http::h1::find_header_end`.
   - Replaced manual byte-copy loop into `HTTP_BODY_PREFIX_BUF` with `copy_from_slice` and `core::slice::from_raw_parts(_mut)` (eliminating one `static_mut_refs` warning).

## Invariants Preserved
- Byte-identical `GET / HTTP/1.1` wire bytes and `User-Agent: sexnet/phase-i`.
- All 9 status-line rejection reason strings (`empty`, `missing_line_ending`, `status_line_too_long`, `status_line_too_short`, `bad_http_prefix`, `unsupported_http_version`, `missing_status_space`, `status_digits_invalid`, `missing_reason_separator`) and all `[sexnet.http.*]` serial proof markers preserved.
- `crates/sex-http/src/codec.rs` controlled-BOOT-endpoint codec untouched.
- Zero external crates added (`sex-http` is an existing workspace crate).
- Self-wait `timed` pin refreshed via `scripts/self_wait_pin.py` (`python3 scripts/self_wait_pin.py check` passes).

## Measurement (`rustfmt` code lines, comments & tests excluded)
- `servers/sexnet/src/main.rs`: `8,999` → `8,885` (**-114** `rustfmt` code lines)
- `crates/sex-http/src/lib.rs`: `15` → `16` (`+1`)
- `crates/sex-http/src/h1.rs`: `0` → `77` (`+77`, plus `80` test lines excluded)
- **Net total:** `9,014` → `8,978` (**-36 `rustfmt` code lines**).

## Verification
- `cargo test -p sex-http --lib`: **145 passed, 0 failed** (141 existing + 4 new `h1::tests::*`).
- `cargo check -p sexnet --target x86_64-sex.json -Z build-std=core,alloc -Z build-std-features=compiler-builtins-mem`: **passed** (0 errors, warnings reduced 25 → 23).
- `python3 scripts/self_wait_pin.py check`: **passed** (`every self-wait pin matches the tree`).
- `x17` check added in `scripts/x17/checks/pr-1290.toml` covering DHCP (`net`), DNS + HTTPS fetch (`fetch https://example.com/`), and tether staying up (`shot` + `crashes`).
