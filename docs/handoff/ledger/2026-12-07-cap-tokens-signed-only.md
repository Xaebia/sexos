# X9 `cap://` tokens: `cap_tokens_signed_only` setting & unsigned-token logging

- **`crates/sexgate-core/src/caps.rs`:**
  - Added `CapPolicy { cap_tokens_signed_only: bool, authority: Option<Arc<HybridVerifyKey>> }` (default `cap_tokens_signed_only = false` for one transition release), `CapPolicy::parse_authority_hex()`, and `CapSet::parse_with_policy()`.
  - Recorded every unsigned `cap://` token accepted during the transition window in `CapSet.unsigned_tokens`.
  - Normalized signed non-file caps (e.g. `cap://sexshell&hsig=...`) into `CapSet.other` as the verified unsigned body (`cap://sexshell`) so shell checks work seamlessly with dual-signed tokens.
- **`crates/sexgate-core/src/lib.rs` & `crates/sexgate-core/src/xshd.rs`:**
  - Added `with_cap_policy(CapPolicy)` to both SSH `Connection` and X9 `XshConnection`, plus `parse_authorized_with_policy()`.
  - Logs `[sexgate.cap.unsigned] proto=ssh|xsh key=<key> (<note>) token=<tok>` for EVERY unsigned `cap://` token accepted while `cap_tokens_signed_only = false`, so operators can verify zero unsigned tokens remain before flipping the switch.
  - Refuses unsigned tokens when `cap_tokens_signed_only = true`.
- **`apps/sexgate/src/main.rs`:**
  - Reads `cap_tokens_signed_only=true` from `<dir>/sexgate.conf` (default `false`) or `--cap-tokens-signed-only`, plus optional `<dir>/cap_authority.hpub` (`Ed25519 + ML-DSA-87`), and wires `CapPolicy` into both SSH and xsh listeners.
- Host tests cover unsigned logging under default policy, refusal under `cap_tokens_signed_only = true`, and dual-signed `Ed25519 + ML-DSA-87` acceptance with zero unsigned warnings.
