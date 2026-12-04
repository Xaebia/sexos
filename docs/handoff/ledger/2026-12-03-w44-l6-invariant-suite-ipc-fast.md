# Wave 44 Lane 6 (W44-L6) Handoff Ledger — Standalone Deterministic Rust Invariant/Property Test Suite for `crates/sex-ipc-fast`

- **Date:** 2026-12-03
- **Wave / Lane:** Wave 44 / Lane 6 (`W44-L6`)
- **Worktree:** `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l6-toolkit-spindle`
- **Branch:** `next-wave/w44-l6-invariant-suite-ipc-fast`
- **Base Commit:** `1080de88c` (`chore(wave-43): integrate Wave 43 server superpowers, O(1) capability membrane, W42 E2E & 93 CI fuzz bins (430 lanes)`)

## Deliverables

1. **`tests/formal_ipc_fast_invariants.rs`** — **Standalone Deterministic Rust Invariant/Property Test Suite (`#![forbid(unsafe_code)]`)**:
   - Explicitly documented as a deterministic Rust invariant/property test suite (not a theorem-prover / SMT proof).
   - Directly includes `crates/sex-ipc-fast/src/lib.rs` via `#[path = "../crates/sex-ipc-fast/src/lib.rs"] mod sex_ipc_fast;` and exercises all 9 modules with **18 deterministic invariant/property tests** (`ipc_fast_invariants`):
     1. `inv_01_direct_switch_reply_cap_non_replay_and_zero_runqueue_touch`: 128 fast-path `call_reply_direct` / `reply_recv_direct` rounds proving zero global runqueue touches (`runqueue_touches` unchanged, `runqueue_len() == 0`, `total_slow_path_ops() == 0`), forged `ReplyCap` rejection, and one-shot `ReplyCap` non-replay with `verify_invariants()` after every step.
     2. `inv_02_direct_switch_strict_right_and_generation_enforcement`: Enforces `CapRights::CALL` and `CapRights::GRANT_CAP` checks, `CapOwnershipMismatch` refusal, `revoke_cap`, and `revoke_endpoint_generation` invalidating both stale endpoint capabilities and in-flight `ReplyCap`s.
     3. `inv_03_io_uring_lossless_cq_overflow_and_u32_wraparound`: Initializes SQ/CQ rings near `u32::MAX` (`u32::MAX - 5`, `u32::MAX - 3`), submits 40 batches of 12 SQEs into an 8-slot CQ to force overflow backlog across `u32::MAX -> 0` wrap-around, and verifies 100% lossless FIFO completion accounting (`cq_completed == sq_submitted`, `overflow_backlog_len() == 0`).
     4. `inv_04_io_uring_io_link_fail_fast_and_fixed_buf_bounds_epoch`: Verifies `SqFlags::IO_LINK` fail-fast cancellation across chained SQEs (preserving unlinked follow-ups), `u32::MAX` offset+len overflow `BufOutOfBounds`, read-only `BufPermissionDenied`, and `advance_epoch()` `BufEpochMismatch`.
     5. `inv_05_pe_scheduler_rt_admission_never_exceeds_800_permille`: 300-step deterministic property sweep over a 4P+4E topology plus exact `400 + 400 = 800` vs `+1` (`RtAdmissionRejected`) boundary check, asserting `rt_util_permille <= 800` on every core at every step.
     6. `inv_06_pe_scheduler_class_routing_and_thermal_evacuation_affinity`: Verifies P-core routing for `HardRealtime`/`InteractiveUi`, E-core routing for `BackgroundEfficiency`, and thermal throttling evacuation strictly honoring `affinity_mask` (pinned kept, movable `Normal` evacuated only to mask-allowed healthy core, `InteractiveUi` kept unmovable rather than violating `affinity_mask`).
     7. `inv_07_slab_zero_aba_and_slot_retirement_at_u32_max`: Proves generation bumps prevent ABA across both per-core direct-mapped lookup caches and table lookups, and `fast_forward_generation` to `u32::MAX - 1` followed by alloc+free permanently retires the slot at `RETIRED_GENERATION == u32::MAX`.
     8. `inv_08_slab_double_free_rejection_and_exact_capacity_conservation`: 400-step 4-core property sweep across `alloc`, `lookup`, local/remote `free`, `drain_remote_frees`, `rebalance_core_to_central`, and deliberate double-free probes, asserting `capacity_summary().accounting_consistent()` and exact `allocated_slots` conservation after every step.
     9. `inv_09_adaptive_poll_anti_flap_dwell_hysteresis`: Verifies `min_dwell_us` anti-flap hysteresis across `IrqSleep <-> HybridCoalesce <-> BusyPoll`, IRQ masking/re-arming invariants, and `force_irq_sleep()` immediate override.
     10. `inv_10_sgl_writable_pairwise_non_overlap_and_overflow_free_ranges`: 200-trial randomized oracle test verifying `SglError::WritableOverlap` on any pairwise physical overlap under writable policy or `SGL_FLAG_WRITABLE`, read-only overlap acceptance, and `SglError::AddressOverflow` on `u64` wrap.
     11. `inv_11_zc_splice_exclusive_rw_ownership_and_zero_bytes_copied`: 20-round 12-page ping-pong splice test verifying `verify_exclusive_rw_invariant()` at every step, duplicate registration and intra-batch aliasing refusal, `InTransit` immutability, and strict `bytes_copied == 0`.
     12. `inv_12_zc_splice_zero_leaked_frames_on_disconnect_and_abort`: Verifies zero leaked `InTransit` frames after `disconnect_consumer(ReturnToSource)` and `abort_splice(QuarantineZeroed)`, scrubbed quarantine metadata, and post-close `PipeClosed` refusal.
     13. `inv_13_tlb_shootdown_lazy_idle_never_drops_stale_flush_on_wake`: Verifies `IdleLazy` cores receive zero IPIs (`ipis_saved_lazy`), never return `LocalFlushAction::None` on wake into either same or different ASID when stale, and `Offline` cores receive `FlushAll` on wake.
     14. `inv_14_tlb_shootdown_64_core_mask_accuracy_and_coalescing`: Full 64-core (`u64::MAX`, including core 63 `1u64 << 63`) active/idle/offline mask disjointness, zero self-IPI, exact barrier completion on final ack, adjacent/overlapping range coalescing, and `FullAsidFlush` promotion.
     15. `inv_15_rt_pi_transitive_boost_3plus_hops_and_exact_restore`: 4-hop transitive priority inheritance chain plus auxiliary contended lock proving peak boost to 200 across all 4 holders, exact partial restoration to 120 while holding auxiliary lock, exact restoration to base priority on final unlock, and `verify_invariants()` throughout.
     16. `inv_16_rt_pi_deadlock_cycle_refusal_and_budget_enforcement`: Verifies self-deadlock and 3-node cycle refusal with `LockError::DeadlockCycleDetected` before mutating state, plus `RtDeadlineGuard` runtime charging, overrun throttling, period replenishment, and `verify_invariants()`.
     17. `inv_17_membrane_o1_subtree_revocation_nested_depth_8`: Builds full depth `0..=8` (`MAX_MEMBRANE_DEPTH`) membrane chain, verifies depth 9 `MaxDepthExceeded`, performs O(1) revocation at depth 2, and proves depths `2..=8` are instantaneously invalidated while `0..=1` remain live.
     18. `inv_18_membrane_monotonic_attenuation_and_recycled_slot_non_resurrection`: Verifies `PrivilegeEscalation` refusal across `derive_sub_membrane`, `delegate_cap`, and `attenuate_cap`, exhausts and recycles all `MAX_MEMBRANES` (128) slots, and proves zero stale capabilities resurrect across slot reuse (`GenerationMismatch`).

2. **`docs/handoff/ledger/2026-12-03-w44-l6-invariant-suite-ipc-fast.md`** (this ledger).

## Verification

Command run in `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l6-toolkit-spindle`:

```sh
rustc --edition=2021 --test -D warnings tests/formal_ipc_fast_invariants.rs -o /tmp/w44_l6_inv && /tmp/w44_l6_inv
```

Results:
- **Compilation (`-D warnings`, `#![forbid(unsafe_code)]`):** `PASS` — 0 warnings, 0 errors.
- **Full suite (`/tmp/w44_l6_inv`):** `PASS` — `146 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out` (18 new deterministic invariant/property tests + 128 included `crates/sex-ipc-fast` unit tests).
- **Filtered invariant suite (`/tmp/w44_l6_inv ipc_fast_invariants`):** `PASS` — `18 passed; 0 failed; 0 ignored; 0 measured; 128 filtered out`.
- **Scope Check:** Only `tests/formal_ipc_fast_invariants.rs` and `docs/handoff/ledger/2026-12-03-w44-l6-invariant-suite-ipc-fast.md` added inside `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l6-toolkit-spindle` on branch `next-wave/w44-l6-invariant-suite-ipc-fast`. Untouched: `scripts/run_formal_proofs.py`, `kernel/src/`, `servers/sexgpu-nv/`, root `/Users/xmacbookm5/Projects/Sex`. Zero remote pushes.
