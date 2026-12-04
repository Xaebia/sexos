# Wave 43 Lane 5 (W43-L5) Handoff Ledger — Live Side-by-Side Shadow-Canary A/B Driver Runner

- **Date:** 2026-12-03
- **Wave / Lane:** Wave 43 / Lane 5 (`W43-L5`)
- **Worktree:** `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l5-collar-bell-sext`
- **Branch:** `next-wave/w43-l5-shadow-ab-driver`
- **Base Commit:** `25711a7ed` (`chore(wave-42): integrate Wave 42 sex-ipc-fast microkernel primitives, W41 E2E suite & 91 CI fuzz bins (420 lanes)`)

## Deliverables

1. **`crates/sex-hotswap/src/shadow_ab_driver.rs`** — **Live Side-by-Side Shadow-Canary A/B Driver Runner**:
   - Pure-Rust `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero external crate dependencies, pure integer math (`+soft-float` safe).
   - **Strict Shadow Side-Effect Isolation:**
     - `ShadowPolicy::DenyExternalSideEffects`, `SideEffectKind` (`MmioWrite`, `DmaCommit`, `DiskWrite`, `ExternalCommit`), `SideEffectAttempt`, and bounded 256-entry `ShadowVirtualSink`.
     - While in `Shadowing` or `ReadyToPromote`, shadow outputs are captured into `ShadowVirtualSink` with `external_commits == 0` and are never committed to hardware MMIO/DMA/disk. Any shadow side-effect attempt (either inline via `DriverResponse::attempted_side_effect` or out-of-band via `ShadowAbRunner::record_shadow_side_effect`) immediately `prune`s the shadow with `MirrorOutcome::PruneShadowSideEffectViolation` and transitions to `ShadowAbState::PrunedSideEffectViolation`.
   - **Exact A/B Parity & Bounded Latency Telemetry:**
     - Compares every mirrored request's `(status_code, response_sha256, latency_us)` between `primary` (A) and `shadow` (B), logging divergences (`StatusCodeMismatch`, `ResponseHashMismatch`, `StatusAndHashMismatch`) in a bounded 64-entry mismatch log (`MAX_MISMATCH_LOG`).
     - Maintains independent bounded 256-sample exact integer `LatencyRing` buffers (`LATENCY_RING_CAPACITY = 256`) for both A and B with nearest-rank `p50`/`p95`/`p99`/`min`/`max`/`mean` percentiles.
     - Computes exact `u128`/`i128` basis-point A/B ratios (`p50_ratio_bps`, `p95_ratio_bps`, `p99_ratio_bps`, `p99_speedup_factor_bps`, `p99_delta_bps`) and exact cross-multiplied `p99` budget checks (`shadow_p99 * 10_000 <= primary_p99 * max_p99_ratio_bps`).
   - **Promotion / Pruning State Machine (`ShadowAbRunner`):**
     - `Inactive -> Shadowing -> ReadyToPromote -> PromotedViaHotswap | PrunedMismatch | PrunedLatencyRegression | PrunedSideEffectViolation`.
     - `graft_shadow()` grafts a sandboxed candidate shadow; once `min_requests` pass with `0` mismatches, `0` side-effect violations, and `p99` within `max_p99_ratio_bps`, `promote_shadow()` atomically swaps `primary <- shadow` via `hotswap` and `prune`s the old primary without a `Reboot`, returning a `HotswapPromotionReceipt`.
     - `reset_to_inactive()` cleanly resets after a promotion or `prune` while preserving the active `primary`.
   - **14 Unit Tests** covering mirrored traffic parity + promotion via `hotswap`, payload SHA-256 hash mismatch auto-`prune`, status-code and combined mismatch classification, inline & out-of-band shadow side-effect violation immediate `prune`, `p99` latency regression auto-`prune`, exact `p99` boundary (+1 us over boundary prunes), shadow faster than primary speedup calculation, bounded 256-sample ring wrap-around, bounded virtual sink capture with zero external commits, late mismatch pruning from `ReadyToPromote`, reset-and-re-`graft` after `prune`, config validation / invalid state transitions, and zero-primary-latency overflow/div-by-zero safety.

2. **`docs/handoff/ledger/2026-12-03-w43-l5-shadow-ab-driver.md`** (this ledger).

## Verification

Commands run in `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l5-collar-bell-sext`:

```sh
rustc --edition=2021 --test -D warnings crates/sex-hotswap/src/shadow_ab_driver.rs -o /tmp/w43_l5_test && /tmp/w43_l5_test
```

And `#![no_std]` + `alloc` + `#![forbid(unsafe_code)]` submodule compilation check via `rustc --crate-type=lib --edition=2021 -D warnings` with an external `/tmp` wrapper mounting `shadow_ab_driver.rs`.

Results:
- **`shadow_ab_driver.rs` (`--test -D warnings`):** `PASS` — 0 warnings, `14 passed; 0 failed; 0 ignored`.
- **`#![no_std]` + `alloc` submodule compile (`-D warnings`):** `PASS` — 0 warnings (`NO_STD_SUBMODULE_OK`).
- **Scope Check:** Only the 2 allowed files created inside `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l5-collar-bell-sext` on branch `next-wave/w43-l5-shadow-ab-driver`; `crates/sex-hotswap/src/lib.rs`, `kernel/src/`, `servers/sexgpu-nv/`, and root repo untouched; zero remote pushes.
