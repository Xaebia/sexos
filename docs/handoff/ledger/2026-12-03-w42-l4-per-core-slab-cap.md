# Wave 42 Lane 4 (W42-L4) Handoff Ledger — Per-Core Lock-Free Slab & Generation-Tagged Capability Cache Allocator

- **Date:** 2026-12-03
- **Wave / Lane:** Wave 42 / Lane 4 (`W42-L4`)
- **Worktree:** `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l4-storage-net-speed`
- **Branch:** `next-wave/w42-l4-per-core-slab-cap`
- **Base Commit:** `483caba82`

## Deliverables

1. **`crates/sex-ipc-fast/src/per_core_slab_cap.rs`** — Pure-Rust `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero-dependency, pure-integer-math (`+soft-float` safe) Per-Core Lock-Free Slab & Generation-Tagged Capability Cache Allocator:
   - **Multi-Core Magazine & Central Refill/Rebalance (`PerCoreSlabPool`, `PoolConfig`, `PoolCapacitySummary`):** Supports `1..=64` cores (`MIN_CORES..=MAX_CORES`) with pre-allocated per-core local freelists (zero global lock on local alloc/free), bounded per-core remote-free inbox magazines (`drain_remote_frees(core_id)` when freed from a different core, with automatic overflow routing to the central pool when an inbox is full), and global central refill/rebalance only when a core's magazine empties or overflows (plus explicit `rebalance_core_to_central`).
   - **Generation-Tagged Capability Handles & ABA Retirement (`CapHandle { slot_id: u32, generation: u32, home_core: u8 }`, `CapPayload`, `SlotState`):** Every `free`/`revoke` atomically increments `generation` starting from `INITIAL_GENERATION = 1`. When `generation` saturates at `RETIRED_GENERATION = u32::MAX`, the slot transitions permanently to `SlotState::Retired` and is never returned to any freelist, eliminating ABA and wrap-around use-after-revoke.
   - **Safety & O(1) Per-Core Lookup Cache (`lookup`, `free`, `revoke`, `SlabError`, `FreeOutcome`):** Rejects local and pending-remote double-frees (`SlabError::DoubleFree`), stale generations (`SlabError::GenerationMismatch`), forged home-core tags (`SlabError::HomeCoreMismatch`), retired slots (`SlabError::SlotRetired`), and unallocated slots (`SlabError::NotAllocated`). Maintains a power-of-two direct-mapped O(1) lookup cache per core with immediate cross-core invalidation on revoke/free.
   - **Pure-Integer Per-Core Telemetry (`CoreTelemetry`, `DrainReport`):** Tracks `local_fast_allocs`, `local_fast_frees`, `remote_frees_queued`, `central_refills`, `central_flushes`, `central_lock_acquisitions`, `remote_drains`, `remote_slots_drained`, `remote_inbox_overflows`, `cache_hits`, `cache_misses`, `double_free_rejections`, `invalid_gen_rejections`, and `slots_retired`, with integer basis-point helpers (`local_alloc_hit_rate_bps`, `cache_hit_rate_bps`, `central_contention_rate_bps`) and pool-wide `aggregate_telemetry()`.
   - **Unit Tests (14 tests):** Config validation (`1..=64` cores, power-of-two cache, batch/seed bounds), local fast-path zero-contention alloc/free, cross-core remote free + `drain_remote_frees`, bounded remote-inbox overflow to central, local & remote double-free rejection, generation-bump ABA prevention, slot retirement at `u32::MAX`, central refill on magazine empty, central rebalance on magazine overflow, O(1) capability lookup cache hits/misses + cross-core revocation invalidation, 64-core multi-core capacity accounting invariant, OOM + automatic remote-inbox fallback drain, invalid core/slot/forged `home_core` rejection, and aggregate telemetry / integer basis-point math.

2. **`docs/handoff/ledger/2026-12-03-w42-l4-per-core-slab-cap.md`** (this ledger).

*(Note: Per W42-L4 guardrails, `crates/sex-ipc-fast/src/lib.rs` and `Cargo.toml` were not created or modified.)*

## Verification

Commands run in `/Users/xmacbookm5/Projects/Sex/.worktrees/next-wave/l4-storage-net-speed`:

```sh
rustc --edition=2021 --test -D warnings crates/sex-ipc-fast/src/per_core_slab_cap.rs -o /tmp/w42_l4_test && /tmp/w42_l4_test
```

Plus `#![no_std]` + `alloc` submodule compilation check via `rustc --edition=2021 --crate-type=lib -D warnings`.

Results:
- **`per_core_slab_cap.rs` (`--test -D warnings`):** `0 warnings`, `14 passed; 0 failed` (`PASS`)
- **`#![no_std]` submodule compile (`-D warnings`):** `0 warnings` (`PASS`)
