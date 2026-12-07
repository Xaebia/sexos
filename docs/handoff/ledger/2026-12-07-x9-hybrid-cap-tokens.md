# Dual-signed `Ed25519 + ML-DSA-87` X9 `cap://` tokens in `sexgate-core` (Item 3)

- Added `sex-crypt` (`features = ["hybrid"]`) to `crates/sexgate-core/Cargo.toml` and implemented dual-mandatory `Ed25519 + ML-DSA-87` signing and verification (`sign_cap_token`, `CapSet::parse_verified`, domain `b"x9.cap.token.v2"`, wire parameter `&hsig=<hex>`) in `crates/sexgate-core/src/caps.rs`.
- Keeps legacy unsigned `cap://` tokens readable for one release transition (`allow_legacy_unsigned = true`, tracked via `CapSet::legacy_unsigned`) while refusing any tampered signature or unverified `&hsig=`.
- Note: `xirtus/x9` is an external pinned repository; this PR lands the `sexgate-core` side using the `x9.cap.token.v2` wire format so `xirtus/x9` can adopt the identical `&hsig=` format in lockstep.
