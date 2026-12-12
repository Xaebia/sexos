# Multipass hybrid CNSA 2.0 stamp and act-grant attestation (Wave B4)

- Added `crates/sex-multipass/src/attestation.rs` using `sex-crypt::hybrid` (`Ed25519 + ML-DSA-87` + `SHA-384`), keeping `p256` strictly for external OAuth/DPoP interoperability (`dpop.rs`).
- Provides `StampAttestation` (verified account-ownership proof) and `ActGrantToken` (expiring, app-bound, host-scoped `act`-for-account grant token).
- Automatically tested by CI's `cargo test --locked -p sex-multipass` step.
