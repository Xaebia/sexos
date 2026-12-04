# Wave 42 Lane 6 Handoff Ledger — Zero-Copy Page-Flipping Pipe & Ring Splice Engine (`sex-ipc-fast`)

- **Date:** 2026-12-03
- **Wave / Lane:** Wave 42 / Lane 6 (`W42-L6`)
- **Branch:** `next-wave/w42-l6-zc-pipe-splice`
- **Worktree:** `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l6-toolkit-spindle`
- **Status:** COMPLETE (0 warnings, 14/14 unit tests passed, pure `#![no_std]` submodule verified)

## Deliverables

1. `crates/sex-ipc-fast/src/zc_pipe_splice.rs` — Pure `#![no_std]` (zero `alloc`), `#![forbid(unsafe_code)]`, zero-dependency, integer-only (`+soft-float`-safe) Zero-Copy Page-Flipping Pipe & Ring Splice Engine:
   - **`ZcPageOwnershipTable` & `PageOwnershipEntry`**: Fixed-capacity physical 4 KiB page frame ownership table tracking `PhysPageFrame`, unique owning `PdId`, mapping permissions (`PagePerm::ReadWrite | ReadOnly | InTransit`), strictly monotonic `epoch`, `in_transit_dst`, and quarantine/zeroed state (`KERNEL_QUARANTINE_PD = PdId(0)`). Includes `verify_exclusive_rw_invariant()` proving no physical frame is ever `ReadWrite` in two protection domains simultaneously.
   - **`ZcSplicePipe` & `SpliceDesc`**: Bounded FIFO ring of in-transit page descriptors (`SpliceDesc { frame, len, offset, src_pd, dst_pd, epoch }`) connecting two distinct protection domains with explicit `PipeFull` backpressure accounting (`backpressure_events`).
   - **`splice_pages` & `accept_splice` / `accept_batch`**: Two-phase all-or-nothing atomic unmapping of writable pages from `src_pd` (`ReadWrite -> InTransit`) and enqueue with **zero byte copies** (`bytes_copied == 0`, `bytes_spliced += len`), followed by exclusive `ReadWrite` ownership transfer to `dst_pd` at a new monotonic epoch. Rejects double-splice (`FrameAlreadyInTransit`), aliasing (`FrameAlreadyRegistered`, `DuplicateFrameInBatch`), non-owner/read-only splices, and out-of-bounds `(offset, len)` ranges without partial mutation.
   - **`revoke_in_transit`, `abort_splice`, & `disconnect_consumer`**: Drains all in-transit descriptors on reset, abort, or consumer disconnect, either restoring `ReadWrite` ownership to `src_pd` (`RevokePolicy::ReturnToSource`) or scrubbing and isolating frames in `KERNEL_QUARANTINE_PD` (`RevokePolicy::QuarantineZeroed`) with zero leaked frames.
2. `docs/handoff/ledger/2026-12-03-w42-l6-zc-pipe-splice.md` — This handoff ledger.

## Guardrails Compliance

- Only created `crates/sex-ipc-fast/src/zc_pipe_splice.rs` and `docs/handoff/ledger/2026-12-03-w42-l6-zc-pipe-splice.md`.
- Did **not** create or edit `crates/sex-ipc-fast/src/lib.rs` or `Cargo.toml`.
- Did **not** touch `kernel/src/`, `servers/sexgpu-nv/`, root `/Users/xmacbookm5/Projects/Sex`, or push to remote.

## Unit Test Coverage (14/14 Passed)

1. `test_single_page_zero_copy_flip` — Single 4 KiB page flip from `PD_SRC` to `PD_DST`, verifying `InTransit` intermediate state, exclusive `ReadWrite` transfer, monotonic epochs, `bytes_spliced == 4096`, `bytes_copied == 0`, and invariant audit.
2. `test_batch_zero_copy_page_flip_fifo_order` — Atomic 8-page batch splice and `accept_batch` drain verifying strict FIFO ordering, monotonic epochs, and `bytes_copied == 0`.
3. `test_multi_hop_pipeline_zero_copy_handoff` — Multi-hop zero-copy transfer (`PD_SRC -> PD_DST -> PD_THIRD`) over one shared `ZcPageOwnershipTable` and two pipes, verifying former owner loses splice rights.
4. `test_exclusive_ownership_refuses_double_splice` — Refuses double-splice on both the same pipe and a competing second pipe (`FrameAlreadyInTransit`) and refuses unregistering an `InTransit` frame.
5. `test_exclusive_ownership_refuses_aliasing_and_duplicate_batch` — Refuses duplicate frame registration across PDs (`FrameAlreadyRegistered`) and atomically refuses intra-batch duplicate frames (`DuplicateFrameInBatch`).
6. `test_refuses_readonly_and_non_owner_splice` — Refuses splicing `PagePerm::ReadOnly` frames (`InvalidPermission`) and frames owned by another PD (`NotFrameOwner`).
7. `test_atomic_batch_rollback_on_late_validation_failure` — Verifies late validation failure in a 4-frame batch performs zero partial mutations to ownership, epochs, ring, or telemetry.
8. `test_offset_and_length_bounds_validation` — Rejects `len == 0`, `offset >= 4096`, `offset + len > 4096`, and `u32::MAX` overflow (`InvalidBounds`), while accepting valid tail slice `(4095, 1)`.
9. `test_pipe_full_backpressure_and_ring_wraparound` — Verifies `PipeFull` backpressure, `backpressure_events` telemetry, partial drain, and ring wraparound preserving exact FIFO order.
10. `test_consumer_disconnect_returns_frames_zero_leaks` — Verifies `disconnect_consumer(ReturnToSource)` returns all 5 in-transit frames to `PD_SRC` as `ReadWrite` with zero leaked frames and rejects subsequent operations (`PipeClosed`).
11. `test_abort_splice_quarantines_and_zeroes_frames` — Verifies `abort_splice(QuarantineZeroed)` moves all 4 in-transit frames to `KERNEL_QUARANTINE_PD` (`quarantined == true`, `zeroed == true`, `ReadOnly`) and refuses subsequent splices (`FrameQuarantined`).
12. `test_revoke_in_transit_keeps_pipe_open_for_reuse` — Verifies `revoke_in_transit` reclaims in-flight frames while keeping the pipe `PipeState::Open` for reuse.
13. `test_pd_mismatch_and_invalid_pipe_construction` — Verifies rejection of `src == dst`, `KERNEL_QUARANTINE_PD`, unaligned physical addresses, empty batches, and mismatched PDs.
14. `test_telemetry_bytes_spliced_vs_bytes_copied_invariant` — Verifies exact integer accounting across partial slices, backpressure, accept, and quarantine abort with `bytes_copied == 0` invariant.

## Verification Evidence

```text
$ rustc --edition=2021 --test -D warnings crates/sex-ipc-fast/src/zc_pipe_splice.rs -o /tmp/w42_l6_test && /tmp/w42_l6_test
running 14 tests
test result: ok. 14 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

$ printf '#![no_std]\n#[path = "%s/crates/sex-ipc-fast/src/zc_pipe_splice.rs"]\npub mod zc_pipe_splice;\n' "$(pwd)" | rustc --edition=2021 --crate-type lib -D warnings - -o /tmp/libw42_l6_nostd.rlib
NO_STD_SUBMODULE_OK
```

- Compiler warnings: **0** (`-D warnings`)
- Pure `#![no_std]` submodule build (zero `alloc`): **PASS**
- `#![forbid(unsafe_code)]`: **ENFORCED**
- External crate dependencies: **0**
- Floating-point operations: **0** (`+soft-float` safe)
