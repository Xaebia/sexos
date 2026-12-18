# Patchwork hybrid CNSA 2.0 OTA trust chain (Wave B2)

- Added `servers/patchwork/src/hybrid_ota.rs` built on `sex-crypt::hybrid` (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`), replacing shared-key HMAC-SHA256 tags with a real 2-tier public-key hierarchy:
  - **Offline Root (`Ed25519 + SLH-DSA-SHAKE-256f`):** Signs channel- and epoch-scoped `RootDelegation` certificates.
  - **Rotating Release Keys (`Ed25519 + ML-DSA-87`):** M-of-N threshold signatures over canonical `HybridOtaManifest` payloads with `SHA-384` + `BLAKE3` image digests, revocation list, and monotonic anti-rollback epoch latching.
- Wired `-p patchwork` into `scripts/core_models_host_gate.sh` so CI runs Patchwork's host regressions on every PR.
