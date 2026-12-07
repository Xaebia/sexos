# Live hybrid CNSA 2.0 signed updates in Spindle, Files, and `sexos-release` (Item 2)

- **`crates/sex-disk` (`hybrid-ota` opt-in feature):** Extended `Index` with optional `sha384=` and `blake3=` digests and added `verify_hybrid_index` (`Ed25519 + ML-DSA-87` via `sex-crypt::hybrid`). `corset-core` keeps `hybrid-ota` off (zero added PQ deps).
- **`servers/sexfiles` (`build.rs` + `src/updater.rs`):** Supports pinning a hybrid release verifying key via `SEXOS_HYBRID_RELEASE_KEY` or `keys/release-hybrid.pub`. When pinned, requires a valid `/sexos-update.hsig` (`Ed25519 + ML-DSA-87`) before writing a slot; falls back to legacy Ed25519 when only `SEXOS_RELEASE_KEY` is pinned; accepts unsigned builds **only** behind a visible `"WARNING: unsigned update"` message and `[files.update.unsigned] warning=1` log until all releases are signed.
- **`apps/spindle/src/update_command.rs`:** Downloads optional `sexos-update.hsig` alongside `sexos-update.txt` and `sexos-update.sig`.
- **`tools/sexos-release`:** Added `hybrid-keygen` (offline `Ed25519 + SLH-DSA-SHAKE-256f` root key + `Ed25519 + ML-DSA-87` release key + root delegation, `0600` perms ready for Leeloo keychain), `hybrid-sign` (reads `SEXOS_OTA_RELEASE_KEY` via Leeloo keychain `"-"`), and `hybrid-verify`.
- Labeled `x17-train` with unattended check file `scripts/x17/checks/pr-1277.toml`.
