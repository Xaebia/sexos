# Wave 42 Lane 1 Handoff Ledger — `seL4`/`L4`-Class Synchronous Direct-Switch IPC Fast-Path State Machine & Verifier

- **Date:** 2026-12-03
- **Wave / Lane:** Wave 42 / Lane 1 (`W42-L1`)
- **Branch:** `next-wave/w42-l1-direct-switch-ipc`
- **Worktree:** `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l1-kernel-pass2`
- **Status:** COMPLETE (0 warnings, 14/14 unit tests passed, `#![no_std]` + `#![forbid(unsafe_code)]` submodule verified)

## Deliverables

1. `crates/sex-ipc-fast/src/direct_switch_ipc.rs` — Pure `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero-dependency, pure-integer (`+soft-float`-safe) `seL4`/`L4`-class synchronous direct-switch IPC fast-path state machine & verifier:
   - **Core Domain Model (`DirectSwitchEngine`, `PdId`, `ThreadId`, `EndpointId`, `CapId`, `CoreId`, `ThreadState`, `CapRights`, `Capability`, `ReplyCap`)**: Manages protection domains, TCBs (`Running | BlockedRecv | BlockedReply | Ready`), bounded-queue endpoints, and capability badges/rights (`CALL`, `REPLY`, `GRANT_CAP`, `SEND`).
   - **Zero-Runqueue Fast-Path `call_reply_direct`**: Performs O(1) capability ownership, right (`CALL` and optional `GRANT_CAP`), revocation, and endpoint-generation validation. When the target server is `BlockedRecv` on the endpoint, core-eligible (same core or endpoint-enabled cross-core handoff), and no callers are ahead in the FIFO wait queue, transfers 6 register payload words (`[u64; 6]`) + badge directly to the server, mints a one-shot `ReplyCap` bound to `(caller, server, endpoint, generation)`, and switches `current_thread` directly to the server with **0 global runqueue touches**.
   - **Atomic `reply_recv_direct` & One-Shot `ReplyCap` Protection**: Validates and atomically consumes the one-shot `ReplyCap` against the caller TCB's authoritative `ReplySlot` (rejecting double-reply, forged tokens, missing `REPLY` right, wrong-server use, or revoked capability/endpoint generations), transfers `[u64; 6]` reply words back to the caller, and atomically returns the server to `BlockedRecv` (or immediately dequeues the next FIFO slow-path caller when queued).
   - **Bounded FIFO Slow-Path Fallback & Clean Revocation**: Enqueues callers into a bounded per-endpoint FIFO wait queue (`WaitQueueFull` on overflow) when the server is busy; `revoke_cap` and `revoke_endpoint_generation` invalidate pending `ReplyCap`s and cleanly unblock affected callers back to `Ready`.
   - **Pure-Integer Telemetry & Invariant Verifier (`TimingModel`, `IpcTelemetry`, `verify_invariants`)**: Tracks fast-path vs slow-path counts, runqueue touches, context/address-space switches, cycle/nanosecond latency (`min`/`max`/`avg`, `fast_path_ratio_permille`), and enforces structural invariants across threads, endpoints, reply slots, and the runqueue.
2. `docs/handoff/ledger/2026-12-03-w42-l1-direct-switch-ipc.md` — This handoff ledger.

## Unit Test Coverage (14/14 Passed)

1. `test_direct_switch_round_trip_six_words_zero_runqueue_touches` — Verifies full `[u64; 6]` + badge `call_reply_direct` -> `reply_recv_direct` round trip with direct `current_thread` switching, atomic server return to `BlockedRecv`, and 0 global runqueue touches.
2. `test_one_shot_reply_cap_replay_refused` — Verifies one-shot `ReplyCap` consumption rejects both stale-token replay (`InvalidReplyCap`) and exact consumed-slot double-reply (`ReplyCapAlreadyConsumed`).
3. `test_forged_and_wrong_server_reply_cap_refused` — Rejects forged tokens, missing `REPLY` right, wrong server threads, and forged server fields.
4. `test_capability_right_and_ownership_denial` — Rejects `SEND`-only capabilities (`InsufficientRights`) and capabilities owned by another PD (`CapOwnershipMismatch`).
5. `test_capability_generation_denial` — Rejects capabilities invalidated by endpoint generation bump (`StaleCapGeneration`) while accepting freshly minted capabilities.
6. `test_grant_cap_right_enforced_and_delegates` — Enforces `CapRights::GRANT_CAP` for capability transfer and verifies delegated capability creation in the server's PD.
7. `test_slow_path_fallback_when_server_busy` — Verifies slow-path enqueue when server is not `BlockedRecv`, subsequent FIFO dequeue on `server_enter_recv`, and fast-path `reply_recv_direct` once queue drains.
8. `test_multi_caller_fifo_fairness` — Enqueues 4 callers on a busy server and verifies strict FIFO dequeue order, badges, 6-word payloads, and replies.
9. `test_bounded_wait_queue_overflow_rejected` — Verifies `WaitQueueFull` rejection at exact `max_queue_depth` boundary without corrupting caller or queue state.
10. `test_cap_revocation_invalidates_pending_reply_cap_and_unblocks_caller` — Verifies mid-call `revoke_cap` unblocks the caller to `Ready` and rejects the server's stale `reply_recv_direct` with `ReplyCapRevoked`.
11. `test_endpoint_generation_revocation_drains_queued_callers` — Verifies `revoke_endpoint_generation` invalidates both in-flight `ReplyCap`s and queued slow-path callers.
12. `test_cross_core_handoff_policy` — Verifies strict same-core fast path falls back to slow path across cores unless `allow_cross_core_handoff` is enabled.
13. `test_cycle_ns_and_fast_path_ratio_telemetry` — Verifies pure-integer cycle/ns conversions, min/max/avg fast-path latency, ASID switch accounting, and `fast_path_ratio_permille`.
14. `test_state_machine_invariant_verifier_across_lifecycle` — Exercises multi-PD, multi-endpoint calls, replies, and revocations with `verify_invariants()` asserted after every transition.

## Verification Evidence

```text
$ rustc --edition=2021 --test -D warnings crates/sex-ipc-fast/src/direct_switch_ipc.rs -o /tmp/w42_l1_test && /tmp/w42_l1_test
running 14 tests
test result: ok. 14 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

$ printf '#![no_std]\n#![forbid(unsafe_code)]\nextern crate alloc;\n#[path = "%s/crates/sex-ipc-fast/src/direct_switch_ipc.rs"]\npub mod direct_switch_ipc;\n' "$(pwd)" | rustc --edition=2021 --crate-type lib -D warnings - -o /tmp/libw42_l1_nostd.rlib
NO_STD_SUBMODULE_OK
```

- Compiler warnings: **0** (`-D warnings`)
- `#![no_std]` + `#![forbid(unsafe_code)]` + `alloc` submodule build: **PASS**
- External crate dependencies: **0**
- Floating-point operations: **0** (`+soft-float` safe)
