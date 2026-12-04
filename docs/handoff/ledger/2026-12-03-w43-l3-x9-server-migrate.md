# Wave 43 Lane 3 (W43-L3) Handoff Ledger — Live Cross-Machine Server Session Migration (`X9` + `SXSX`)

- **Date:** 2026-12-03
- **Wave / Lane:** Wave 43 / Lane 3 (`W43-L3`)
- **Worktree:** `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l3-sexdisplay-simd`
- **Branch:** `next-wave/w43-l3-x9-server-migrate`
- **Base Commit:** `25711a7ed`

## Deliverables

1. **`crates/sex-hotswap/src/x9_server_migrate.rs`** — Pure-Rust `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero-dependency, pure-integer-math (`+soft-float` safe) Live Cross-Machine Server Session Migration engine (`X9` + `SXSX`):
   - **Deterministic State Machine (`MigrationSession`, `MigrationState`):**
     Implements `Idle -> MutualAttestation -> PreCopyRounds -> QuiesceStopAndCopy -> TargetHydrate -> CutoverCommit` with atomic fail-safe transition to `AbortedSourceLive` from any pre-commit stage. Guarantees `source_is_live() == true` in every state prior to `CutoverCommit`, producing a `SourceResumeReceipt { source_live: true, data_loss_bytes: 0, preserved_local_endpoints, .. }` on abort so the source server resumes uninterrupted with zero data loss.
   - **Mutual Collar Attestation & Anti-Replay (`AttestationProof`, `AttestationRole`, `ReplayTracker`, `hmac_sha256`, `ct_eq_32`):**
     Verifies both source and target Collar attestation proofs (`peer_node_id`, `policy_digest`, `nonce`, `mac_tag`) using pure-Rust RFC 2104 HMAC-SHA256 over a domain-separated canonical transcript (`SXMG-COLLAR-ATTEST-V1\0`) and constant-time 32-byte comparisons before any `SXSX` state byte leaves the source node. Bounded `ReplayTracker` rejects duplicate 64-bit nonces across attestation proofs and migration wire frames.
   - **Iterative Pre-Copy & Dirty-Delta Convergence (`submit_precopy_round`, `DirtyPageDelta`, `PreCopyRoundReport`, `ConvergenceReason`):**
     Tracks dirty page deltas, cumulative bytes transferred, and unique dirty pages across iterative rounds until `remaining_dirty_bytes <= cutover_threshold_bytes` (default `64 KiB`) or `max_precopy_rounds` (default `16`) is reached.
   - **Bounded Stop-and-Copy & Transparent `X9` Endpoint Re-Binding (`begin_quiesce_stop_and_copy`, `complete_stop_and_copy`, `commit_cutover`, `LocalEndpointBinding`, `RemoteEndpointMapping`, `X9ProxyHandle`, `CutoverReceipt`):**
     Enforces `max_cutover_us` (default `15_000 us` = 15 ms) across both stop-and-copy and target hydration, verifies constant-time equality of the hydrated `SXSX` capsule digest, and atomically installs `X9ProxyHandle`s preserving `capability_digest` (zero capability inflation) while incrementing `generation_epoch`. Any budget overrun, digest mismatch, or incomplete endpoint mapping aborts atomically to `AbortedSourceLive`.
   - **`SXMG` v1 Integrity-Protected Wire Codec (`MigrationFrame`, `FrameKind`, `FrameError`):**
     Fixed 48-byte little-endian header (`SXMG` magic, version 1) + bounded payload (up to 4 MiB) + 32-byte FIPS 180-4 SHA-256 integrity trailer with constant-time verification, strict trailing-bytes rejection, and 80-byte `AttestationProof` payload codec.
   - **Unit Tests (14 tests):** Full happy-path pre-copy + cutover migration with `X9` proxy re-binding, forged MAC refusal, policy digest mismatch refusal, wrong peer node refusal, replay nonce refusal in attestation and pre-copy, network drop during pre-copy / quiesce / target hydrate leaving source live with zero data loss, target hydrate digest mismatch abort, cutover budget overrun abort in stop-and-copy and commit, dirty-delta convergence + max-rounds cap, `SXMG` v1 wire frame round-trip + tamper/magic/trailing-bytes refusal, FIPS 180-4 SHA-256 + RFC 4231 HMAC-SHA256 test vectors, and pre-attestation / post-commit state machine immutability guards.

2. **`docs/handoff/ledger/2026-12-03-w43-l3-x9-server-migrate.md`** (this ledger).

*(Note: Per W43-L3 guardrails, `crates/sex-hotswap/src/lib.rs`, `kernel/src/`, `servers/sexgpu-nv/`, and root `/Users/xmacbookm5/Projects/Sex` were not modified.)*

## Verification

Commands run in `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l3-sexdisplay-simd`:

```sh
rustc --edition=2021 --test -D warnings crates/sex-hotswap/src/x9_server_migrate.rs -o /tmp/w43_l3_test && /tmp/w43_l3_test
```

Plus `#![no_std]` + `alloc` submodule compilation check via `rustc --edition=2021 --crate-type=lib -D warnings`.

Results:
- **`x9_server_migrate.rs` (`--test -D warnings`):** `0 warnings`, `14 passed; 0 failed` (`PASS`)
- **`#![no_std]` + `alloc` submodule compile (`-D warnings`):** `0 warnings` (`PASS`)
