# Wave 42 Lane 5 (W42-L5) Handoff Ledger — Adaptive Poll-Mode & Zero-Copy Scatter-Gather DMA Engine

- **Date:** 2026-12-03
- **Wave / Lane:** Wave 42 / Lane 5 (`W42-L5`)
- **Worktree:** `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l5-collar-bell-sext`
- **Branch:** `next-wave/w42-l5-adaptive-poll-dma`
- **Base Commit:** `483caba82` (`chore(wave-41): integrate Wave 41 live kernel SXKC, Patchwork orchestrator, canary, IOMMU, dashboard & 89 CI fuzz bins (410 lanes)`)

## Deliverables

1. **`crates/sex-ipc-fast/src/adaptive_poll_dma.rs`** — **Adaptive Poll-Mode & Zero-Copy Scatter-Gather DMA Engine for NVMe and NIC Queues**:
   - Pure-Rust `#![no_std]`-compatible (pure `core`, zero `alloc`), `#![forbid(unsafe_code)]`, zero external crate dependencies, pure integer math (`+soft-float` safe).
   - **Adaptive Poll-Mode Controller (`AdaptivePollController`):**
     - Public types: `PollMode` (`IrqSleep`, `HybridCoalesce`, `BusyPoll`), `AdaptivePollConfig` (with `nvme_default()` / `nic_default()` presets and `validate()`), `PollConfigError`, `PollTelemetrySample`, `PollDecision`, `AdaptivePollStats`, and `AdaptivePollController`.
     - Driven by observed IOPS/packet rate (`events_per_ms`), queue depth (`queue_depth`), idle streak (`idle_streak_us`), and elapsed dwell time (`dt_us`).
     - Escalates cleanly from `IrqSleep` -> `HybridCoalesce` -> zero-interrupt `BusyPoll` (with `mask_irq_now` signal) under burst load, drops cleanly back to `IrqSleep` with explicit `rearm_irq_now` during idle to save power, and enforces `min_dwell_us` anti-flap hysteresis with `suppressed_flaps` telemetry.
   - **Zero-Copy Scatter-Gather List Validator (`ScatterGatherList`):**
     - Bounded up to `MAX_SGL_SEGMENTS = 64` `SglSegment { phys_addr: u64, len: u32, flags: u32 }` entries on the stack with zero heap allocation.
     - Enforces non-zero `phys_addr`, non-zero `len`, optional 4 KiB page-boundary alignment (`require_page_alignment`), overflow-free `phys_addr + len`, cumulative total transfer cap (`max_total_bytes`), `SGL_FLAG_LAST` placement, and pairwise physical non-overlap whenever either segment is a writable DMA target (via policy `target_writable` or per-segment `SGL_FLAG_WRITABLE`), while permitting shared read-only source buffers.
   - **Coalesced Doorbell & Quiesce-Safe DMA Queue Pair (`DmaQueuePair`):**
     - Tracks submitted vs. completed descriptors across bounded NVMe/NIC queues (`MAX_DMA_QUEUE_CAPACITY = 256`), validates SGLs on submission (automatically enforcing writable non-overlap on `DmaDirection::DeviceToHost`), batches MMIO doorbell writes with `doorbell_writes` and `doorbell_writes_saved` telemetry, and implements clean live-hotswap quiesce drain (`Active` -> `Quiescing` -> `Quiesced`) with immediate pending-doorbell flush, rejection of new submissions during quiesce, `adapt_polling` integration (forcing `IrqSleep` with IRQ re-arm once `Quiesced`), and `resume_after_hotswap()`.
   - **13 Unit Tests** covering `IrqSleep`->`HybridCoalesce`->`BusyPoll` ramp-up, idle return to `IrqSleep` with IRQ re-arm, direct idle drop from `BusyPoll` to `IrqSleep`, anti-flap dwell hysteresis, config validation, SGL zero-address/zero-length/empty rejection, 4 KiB page-boundary alignment vs NIC unaligned option, `u64` address overflow and total transfer cap rejection, pairwise writable overlap rejection vs read-only allowance, 64-segment bound and `SGL_FLAG_LAST` checks, coalesced doorbell batching telemetry (`doorbell_writes_saved`), live hotswap quiesce drain & resume, and duplicate-tag / full-queue / unknown-completion error handling.

2. **`docs/handoff/ledger/2026-12-03-w42-l5-adaptive-poll-dma.md`** (this ledger).

## Verification

Commands run in `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l5-collar-bell-sext`:

```sh
rustc --edition=2021 --test -D warnings crates/sex-ipc-fast/src/adaptive_poll_dma.rs -o /tmp/w42_l5_test && /tmp/w42_l5_test
```

And pure `#![no_std]` + `#![forbid(unsafe_code)]` submodule compilation check via `rustc --crate-type=lib --edition=2021 -D warnings` with an external `/tmp` wrapper mounting `adaptive_poll_dma.rs`.

Results:
- **`adaptive_poll_dma.rs` (`--test -D warnings`):** `PASS` — 0 warnings, `13 passed; 0 failed; 0 ignored`.
- **`#![no_std]` submodule compile (`-D warnings`):** `PASS` — 0 warnings (`NO_STD_SUBMODULE_OK`).
- **Scope Check:** Only the 2 allowed files created inside `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l5-collar-bell-sext` on branch `next-wave/w42-l5-adaptive-poll-dma`; `crates/sex-ipc-fast/src/lib.rs`, `Cargo.toml`, `kernel/src/`, `servers/sexgpu-nv/`, and root repo untouched; zero remote pushes.
