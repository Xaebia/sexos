# Unify 16 hand-rolled SHA-256 copies onto locked sha2 crate (2026-12-07)

Lean SexOS PR #1 (`docs/plans/lean-sexos.md`, verified on `origin/master` `71f20a827`).

Replaced 16 standard FIPS 180-4 SHA-256 implementations across 13 crates with the already-locked `sha2 = { version = "=0.10.9", default-features = false, features = ["force-soft"] }` crate (zero new external crates added to `Cargo.lock`). Left `crates/climax-core/src/kernels.rs::bench_sha256` untouched because it XORs a synthetic `seed` into `H0` for CPU microbenchmarking rather than computing FIPS 180-4 SHA-256.

- `crates/sex-web`: `webrtc_realtime.rs`, `collar_web_permissions.rs`, `oauth_auth_flow.rs`, `downloads.rs`
- `crates/sex-js`: `webcrypto_subtle.rs`
- `crates/sex-http`: `tls13_trust_hsts.rs`
- `crates/sex-pkg`: `registry_mirror.rs`
- `crates/sex-hotswap`: `sxsx_capsule.rs`
- `crates/tether-proto`: `auth.rs`
- `servers/patchwork`: `ota_delta_server.rs`
- `servers/sexbell`: `hotswap_state.rs`
- `apps/kaleidoscope`: `x9_tab_teleport.rs`
- `apps/peek`: `main.rs`
- `apps/splicy`: `smart_ingest.rs`
- `apps/store`: `delta_patch.rs`
- `apps/pdf`: `pdf_redact.rs`

Metrics & verification:
- `rustfmt` code lines (comments and tests excluded): **16,537 → 14,632 (-1,905 lines)** across the 16 modified source files.
- Host unit tests passed across `sex-web` (264), `sex-js`, `sex-http`, `sex-pkg`, `sex-hotswap`, `patchwork`, `tether-proto`, and `kaleidoscope --no-default-features` (39), covering NIST FIPS 180-4 / HMAC / WebAuthn / OAuth / download / teleport vectors.
- `cargo check --target x86_64-sex.json` passed for `kaleidoscope`, `peek`, `splicy`, `store`, and `sexbell`.
