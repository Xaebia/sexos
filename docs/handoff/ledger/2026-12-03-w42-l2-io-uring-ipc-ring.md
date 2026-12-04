# Wave 42 Lane 2 Handoff Ledger — `io_uring`-Class Batched Async IPC Ring Buffer Engine

- **Date:** 2026-12-03
- **Wave / Lane:** Wave 42 / Lane 2 (`W42-L2`)
- **Branch:** `next-wave/w42-l2-io-uring-ipc-ring`
- **Worktree:** `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l2-silk-shell-split`
- **Status:** COMPLETE (0 warnings, 14/14 unit tests passed, pure `#![no_std]` submodule verified)

## Deliverables

1. `crates/sex-ipc-fast/src/io_uring_ipc_ring.rs` — Pure `#![no_std]` (no `alloc` required), `#![forbid(unsafe_code)]`, zero-dependency, pure-integer (`+soft-float`-safe) `io_uring`-class batched async IPC ring buffer engine:
   - **Power-of-Two Bounded `SqRing` & `CqRing`**: Supports power-of-two capacities up to `MAX_SQ_ENTRIES = 1024` and `MAX_CQ_ENTRIES = 2048` with monotonic `u32` head/tail cursors and wrapping length/occupancy arithmetic (`tail.wrapping_sub(head)`).
   - **SQE / CQE Descriptors (`SqEntry`, `SqOp`, `SqFlags`, `CqEntry`, `CqStatus`, `CqFlags`)**: Full support for `Call | Notify | ReadFixed | WriteFixed | Splice`, `IO_LINK | FIXED_BUF | DRAIN` flags, explicit capability-epoch pinning, and completion status/flags reporting.
   - **Registered Fixed-Buffer Table (`RegisteredBufTable`, `RegisteredBuf`)**: Bounded `MAX_REGISTERED_BUFS = 64` zero-copy buffer slots with overflow-checked `(offset, len)` bounds validation, read/write direction permission enforcement, and monotonic capability-epoch revocation checking.
   - **Batched Submission, `IO_LINK`, `DRAIN` & SQPoll (`IoUringIpcEngine`, `SqPollState`, `SqRingFlags`)**: Atomic `submit_batch(&mut self, entries: &[SqEntry])`, FIFO `poll_completions(&mut self, out: &mut [CqEntry])`, `IO_LINK` fail-fast chain cancellation (`CqStatus::Cancelled`), `DRAIN` ordering barrier enforcement across async in-flight ops, and zero-syscall busy-poll (`ActivePolling` -> `IdleSleep` after `idle_timeout_us` with `NEEDS_WAKEUP` auto-wakeup).
   - **Backpressure & Lossless CQ Overflow Accounting**: Tracks `cq_overflow_count` and `SqRingFlags::CQ_OVERFLOW`, spills overflow completions into a bounded FIFO backlog (`MAX_CQ_OVERFLOW_BACKLOG = 256`) flushed seamlessly on `poll_completions`, and stalls SQ draining (`sq_backpressure_stalls`) before any completion can be silently dropped.
2. `docs/handoff/ledger/2026-12-03-w42-l2-io-uring-ipc-ring.md` — This handoff ledger.

## Unit Test Coverage (14/14 Passed)

1. `test_batch_submit_and_poll_completions_fifo` — Verifies batched submission and FIFO completion across all 5 ops (`Call`, `Notify`, `ReadFixed`, `WriteFixed`, `Splice`).
2. `test_ring_capacity_validation_power_of_two_and_bounds` — Verifies max bounds (1024/2048) and rejects 0, non-power-of-two, and over-max capacities.
3. `test_sq_and_cq_wrap_around_across_u32_max` — Verifies monotonic `u32` cursor wrap-around across `u32::MAX -> 0` for both `SqRing` and `CqRing`.
4. `test_io_link_chain_succeeds_when_all_ops_succeed` — Verifies a 3-SQE `IO_LINK` chain executes end-to-end with `CqFlags::LINKED_CHAIN`.
5. `test_io_link_chain_aborts_subsequent_ops_with_cancelled` — Verifies failing head SQE cancels subsequent linked SQEs with `CqStatus::Cancelled` while independent following SQEs still execute.
6. `test_io_link_mid_chain_handler_error_preserves_prior_ok` — Verifies mid-chain `IoError` preserves earlier `Ok`, skips handler execution for subsequent linked SQEs, and emits `Cancelled`.
7. `test_drain_barrier_waits_for_all_prior_in_flight_ops` — Verifies `DRAIN` holds dispatch until all prior in-flight ops complete and blocks post-drain ops until the `DRAIN` op itself completes.
8. `test_fixed_buffer_bounds_and_u32_overflow_rejection` — Verifies exact boundary acceptance, 1-byte overshoot rejection, and `u32::MAX` offset arithmetic overflow rejection (`BufOutOfBounds`).
9. `test_fixed_buffer_capability_epoch_validation_and_revocation` — Verifies capability-epoch revocation via `advance_epoch()` and stale SQE `cap_epoch` rejection (`BufEpochMismatch`).
10. `test_fixed_buffer_permissions_and_unregistered_slot` — Verifies read-only/write-only permission enforcement (`BufPermissionDenied`), unregistered slots, and out-of-range indices (`>= 64`).
11. `test_sqpoll_idle_sleep_and_auto_wakeup_on_needs_wakeup` — Verifies zero-syscall fast path in `ActivePolling`, transition to `IdleSleep` + `NEEDS_WAKEUP` at `idle_timeout_us`, and auto-wakeup on next `submit_batch`.
12. `test_sqpoll_non_monotonic_clock_rejected` — Verifies backwards timestamps fail with `NonMonotonicClock` without corrupting poll state.
13. `test_cq_overflow_accounting_without_silent_drops` — Verifies `cq_overflow_count`, `SqRingFlags::CQ_OVERFLOW`, `CqFlags::FROM_OVERFLOW_BACKLOG`, and strict FIFO lossless delivery when CQ overflows.
14. `test_sq_backpressure_atomic_reject_and_cq_backlog_saturation` — Verifies atomic `SqFull` rejection without partial insertion and lossless SQ drain backpressure when both CQ and overflow backlog saturate.

## Verification Evidence

```text
$ rustc --edition=2021 --test -D warnings crates/sex-ipc-fast/src/io_uring_ipc_ring.rs -o /tmp/w42_l2_test && /tmp/w42_l2_test
running 14 tests
test result: ok. 14 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

$ printf '#![no_std]\n#[path = "%s/crates/sex-ipc-fast/src/io_uring_ipc_ring.rs"]\npub mod io_uring_ipc_ring;\n' "$(pwd)" | rustc --edition=2021 --crate-type lib -D warnings - -o /tmp/libw42_l2_nostd.rlib
NO_STD_SUBMODULE_OK
```

- Compiler warnings: **0** (`-D warnings`)
- Pure `#![no_std]` submodule build: **PASS**
- `#![forbid(unsafe_code)]`: **ENFORCED**
- External crate dependencies: **0**
- Floating-point operations: **0** (`+soft-float` safe)
