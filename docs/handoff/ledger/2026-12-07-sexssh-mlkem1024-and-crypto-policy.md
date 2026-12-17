# SSH CNSA 2.0 `ML-KEM-1024 + X25519` hybrid KEX and crypto-policy CI guard (Wave B5)

- Added `mlkem1024x25519-sha384@sexos.org` (`Method::Mlkem1024`, FIPS 203 `MlKem1024` + `X25519` with `SHA-384` shared-secret combiner) to `crates/sex-ssh/src/hybrid.rs`, preferred ahead of `mlkem768x25519-sha256` in both client and server KEX lists while preserving full OpenSSH 9.9/10.0 interoperability.
- Note: `crates/sexgate-core` already delegates interactive shells to `xsh` (`xirtus/x9`), which already runs `ML-KEM-1024 + X25519` + `Ed25519 + ML-DSA-87` + `AES-256-GCM`; upgrading `sex-ssh` brings SFTP/SSH transport to the same Level 5 hybrid KEX bar.
- Added `scripts/tests/test_crypto_policy.py` (automatically discovered by CI's `Host proof regressions`) verifying `sex-crypt`'s hybrid CNSA 2.0 primitives and `sex-ssh`'s `ML-KEM-1024` KEX preference.
