# Hybrid CNSA 2.0 & post-quantum crypto module in `sex-crypt` (Wave B1)

- Added `crates/sex-crypt/src/hybrid.rs` behind the default-enabled `hybrid` feature (keeping `servers/sexfiles` on `default-features = false` so the storage server gains zero extra dependencies).
- Enforces the hybrid policy at the type level (never classical-only, never PQ-only):
  - **Signatures (`HybridSignKey` / `HybridVerifyKey`):** `Ed25519 + ML-DSA-87` (FIPS 204, NIST Level 5), dual-mandatory verify over a domain-separated `SHA-384` transcript bound to `SuiteId::HybridSigEd25519MlDsa87`.
  - **Key Exchange (`HybridKemSecret` / `HybridKemPublic`):** `X25519 + ML-KEM-1024` (FIPS 203, NIST Level 5), rejecting non-contributory X25519 points and combining both shared secrets, public keys, ciphertexts, `SuiteId`, and domain via `HKDF-SHA384`.
  - **Update-Signing Roots (`RootSignKey` / `RootVerifyKey`):** `Ed25519 + SLH-DSA-SHAKE-256f` (FIPS 205, NIST Level 5 stateless hash-based signatures) for long-lived offline OTA root keys.
  - **Hashes & KDF:** `SHA-384`, `BLAKE3`, `HKDF-SHA384`, and `BLAKE3` keyed derivation.
- All secret key and shared secret types implement `ZeroizeOnDrop` and redact `Debug`.
- Added `slh-dsa = "=0.2.0"` to `Cargo.lock` (all other primitives — `ed25519-dalek`, `x25519-dalek`, `ml-dsa`, `ml-kem`, `blake3`, `sha2`, `hkdf`, `zeroize` — reuse the exact versions already locked in `Cargo.lock`).
- Covered automatically by CI's `scripts/core_models_host_gate.sh` (`cargo test --locked -p sex-crypt`).
