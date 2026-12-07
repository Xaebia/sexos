# Live hybrid CNSA 2.0 signed updates in Spindle, Files, and `sexos-release` (Item 2)

- **`crates/sex-disk` (`hybrid-ota` opt-in feature):**
  - Extended `Index` with `sha384=` and `blake3=` (malformed digests are rejected as `Error::Corrupt`, never ignored).
  - Replaced single SHA-256 hashing in `apply()` with single-pass `hash_all()` + `Digests::matches()`, enforcing `sha256`, `sha384` (whenever present in index), and `blake3` (whenever present in index) on BOTH pre-write and read-back verification.
  - Added `verify_root_delegated_index()` verifying the 2-tier `Ed25519 + SLH-DSA-SHAKE-256f` offline root delegation over the `Ed25519 + ML-DSA-87` release key before verifying the manifest signature (`sexos-update.hsig`), allowing release key rotation/revocation without rebuilding machines.
  - `corset-core` keeps `hybrid-ota` off (zero added PQ deps).
- **`servers/sexfiles` (`build.rs` + `src/updater.rs`):**
  - Pins the offline root key via `SEXOS_OTA_ROOT_KEY` / `keys/root.pub` (192 hex digits = 96 bytes), falling back to pinned `SEXOS_HYBRID_RELEASE_KEY` or legacy `SEXOS_RELEASE_KEY`.
  - **Fail-closed default:** When no key is pinned, `update` returns `DENIED` (`"Not updated. This build has no release key, so it takes no updates."`), matching `master`. Unsigned acceptance is strictly gated behind build-time `SEXOS_ALLOW_UNSIGNED_UPDATES=1` (`#[cfg(sexos_allow_unsigned_updates)]`), never set on release builds.
- **`apps/spindle/src/update_command.rs`:** Downloads optional `sexos-update.hsig`, `sexos-update.hpub`, and `sexos-update.delegation` alongside `sexos-update.txt` and `sexos-update.sig` (enforced by `sexfiles` whenever a root or hybrid key is pinned).
- **`tools/sexos-release`:** Added `hybrid-keygen` (offline `Ed25519 + SLH-DSA-SHAKE-256f` root key + `Ed25519 + ML-DSA-87` release key + root delegation, `0600` perms ready for Leeloo keychain), `hybrid-sign` (reads `SEXOS_OTA_RELEASE_KEY` via Leeloo keychain `"-"`), and `hybrid-verify`.
- Labeled `x17-train` with unattended check file `scripts/x17/checks/pr-1277.toml`.
