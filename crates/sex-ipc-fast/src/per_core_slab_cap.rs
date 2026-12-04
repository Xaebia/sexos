// SPDX-License-Identifier: GPL-3.0-only
#![forbid(unsafe_code)]
//! Per-Core Lock-Free Slab & Generation-Tagged Capability Cache Allocator.
//!
//! Designed for SexOS high-throughput IPC fast-path capability allocation and
//! revocation across `1..=64` logical CPU cores:
//!
//! - **Per-Core Local Freelists (`local_freelist`)**: Local `alloc` and `free`
//!   operate exclusively on the calling core's magazine with zero global lock
//!   acquisitions on the common fast path.
//! - **Bounded Remote-Free Inbox Magazines (`remote_inbox`)**: When a core
//!   frees or revokes a capability whose `home_core` differs from the caller,
//!   the slot is immediately revoked (generation incremented) and enqueued into
//!   the home core's bounded remote-free inbox. Calling
//!   [`PerCoreSlabPool::drain_remote_frees`] transfers pending remote frees
//!   back into the home core's local magazine (overflowing excess slots to the
//!   central pool). If a remote inbox is already full, the overflow slot is
//!   routed directly to the central pool so remote frees never fail.
//! - **Global Central Refill & Rebalance**: The central freelist is touched
//!   only when a core's local magazine empties (batch refill) or overflows
//!   (batch flush/rebalance), or when a bounded remote inbox overflows.
//! - **Generation-Tagged Capability Handles ([`CapHandle`])**: Every revoke or
//!   free atomically bumps the slot's 32-bit `generation`. When `generation`
//!   saturates at [`RETIRED_GENERATION`] (`u32::MAX`), the slot is permanently
//!   retired and never reissued, preventing ABA and wrap-around use-after-revoke.
//! - **Double-Free Detection & O(1) Per-Core Capability Lookup Cache**:
//!   Direct-mapped power-of-two per-core lookup caches provide O(1) capability
//!   resolution with immediate cross-core invalidation on revoke/free.
//! - **Pure Integer Telemetry**: Tracks `local_fast_allocs`, `local_fast_frees`,
//!   `remote_frees_queued`, `central_refills`, cache hits/misses, and contention
//!   rates in integer basis points (`0..=10_000`, `+soft-float` safe).
//!
//! Pure `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero external crate
//! dependencies, and pure integer arithmetic (`+soft-float` safe).

#[cfg(test)]
extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

/// Minimum supported core count.
pub const MIN_CORES: usize = 1;

/// Maximum supported core count.
pub const MAX_CORES: usize = 64;

/// Initial generation assigned to every newly created slab slot.
/// Generation `0` is never issued, ensuring zero-initialized handles are invalid.
pub const INITIAL_GENERATION: u32 = 1;

/// Sentinel generation indicating a permanently retired slot (`u32::MAX`).
/// Once a slot reaches this generation it is never reallocated, eliminating ABA.
pub const RETIRED_GENERATION: u32 = u32::MAX;

/// Default local magazine capacity per core.
pub const DEFAULT_MAGAZINE_CAP: usize = 32;

/// Default batch size moved on central refill or overflow rebalance.
pub const DEFAULT_REFILL_BATCH: usize = 16;

/// Default bounded remote-free inbox capacity per core.
pub const DEFAULT_REMOTE_INBOX_CAP: usize = 64;

/// Default O(1) direct-mapped lookup cache size per core (must be power of 2).
pub const DEFAULT_LOOKUP_CACHE_SIZE: usize = 64;

/// Basis-points denominator (`10_000 bps == 100.00%`).
pub const BPS_SCALE: u64 = 10_000;

/// Generation-tagged capability handle bound to a slab slot and home core.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CapHandle {
    pub slot_id: u32,
    pub generation: u32,
    pub home_core: u8,
}

impl CapHandle {
    /// Construct a new capability handle.
    pub const fn new(slot_id: u32, generation: u32, home_core: u8) -> Self {
        Self {
            slot_id,
            generation,
            home_core,
        }
    }

    /// Returns `true` if this handle carries the retired sentinel generation.
    pub const fn is_retired(self) -> bool {
        self.generation == RETIRED_GENERATION
    }

    /// Returns `true` if this handle carries a potentially valid non-zero,
    /// non-retired generation.
    pub const fn is_well_formed(self) -> bool {
        self.generation >= INITIAL_GENERATION && self.generation < RETIRED_GENERATION
    }
}

/// Capability payload stored inside each allocated slab slot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CapPayload {
    pub object_id: u64,
    pub badge: u64,
    pub rights: u32,
    pub kind: u16,
    pub owner_pid: u32,
}

impl CapPayload {
    /// Construct a capability payload.
    pub const fn new(
        object_id: u64,
        badge: u64,
        rights: u32,
        kind: u16,
        owner_pid: u32,
    ) -> Self {
        Self {
            object_id,
            badge,
            rights,
            kind,
            owner_pid,
        }
    }
}

/// Lifecycle state of an individual slab slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotState {
    /// Available in a per-core local magazine or the central freelist.
    Free,
    /// Currently live and resolvable via its matching [`CapHandle`].
    Allocated,
    /// Revoked/freed by a remote core; queued in `home_core`'s remote inbox
    /// awaiting [`PerCoreSlabPool::drain_remote_frees`].
    PendingRemoteDrain,
    /// Generation saturated at `u32::MAX`; permanently retired against ABA.
    Retired,
}

/// Configuration for [`PerCoreSlabPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolConfig {
    /// Number of logical CPU cores (`1..=64`).
    pub num_cores: usize,
    /// Total number of capability slab slots managed by the pool.
    pub total_slots: usize,
    /// Number of slots initially pre-seeded into each core's local magazine.
    pub initial_local_slots: usize,
    /// Maximum number of slots retained in a core's local magazine before
    /// overflowing a batch back to the central freelist.
    pub magazine_capacity: usize,
    /// Number of slots transferred per central refill or overflow flush.
    pub refill_batch: usize,
    /// Maximum number of pending remote frees held in each core's inbox.
    pub remote_inbox_capacity: usize,
    /// Number of entries in each core's O(1) direct-mapped lookup cache.
    /// Must be a non-zero power of two.
    pub lookup_cache_size: usize,
}

impl PoolConfig {
    /// Create a balanced default configuration for `num_cores` and `total_slots`.
    pub const fn balanced(num_cores: usize, total_slots: usize) -> Self {
        let per_core_share = if num_cores == 0 {
            0
        } else {
            total_slots / num_cores
        };
        let initial_local = if per_core_share / 2 > DEFAULT_MAGAZINE_CAP {
            DEFAULT_MAGAZINE_CAP
        } else {
            per_core_share / 2
        };
        Self {
            num_cores,
            total_slots,
            initial_local_slots: initial_local,
            magazine_capacity: DEFAULT_MAGAZINE_CAP,
            refill_batch: DEFAULT_REFILL_BATCH,
            remote_inbox_capacity: DEFAULT_REMOTE_INBOX_CAP,
            lookup_cache_size: DEFAULT_LOOKUP_CACHE_SIZE,
        }
    }

    /// Validate all configuration invariants.
    pub fn validate(&self) -> Result<(), SlabError> {
        if self.num_cores < MIN_CORES || self.num_cores > MAX_CORES {
            return Err(SlabError::InvalidConfig("num_cores must be in 1..=64"));
        }
        if self.total_slots == 0 || self.total_slots > u32::MAX as usize {
            return Err(SlabError::InvalidConfig(
                "total_slots must be in 1..=u32::MAX",
            ));
        }
        if self.magazine_capacity == 0 {
            return Err(SlabError::InvalidConfig("magazine_capacity must be >= 1"));
        }
        if self.refill_batch == 0 || self.refill_batch > self.magazine_capacity {
            return Err(SlabError::InvalidConfig(
                "refill_batch must be in 1..=magazine_capacity",
            ));
        }
        if self.remote_inbox_capacity == 0 {
            return Err(SlabError::InvalidConfig(
                "remote_inbox_capacity must be >= 1",
            ));
        }
        if self.lookup_cache_size == 0 || !self.lookup_cache_size.is_power_of_two() {
            return Err(SlabError::InvalidConfig(
                "lookup_cache_size must be a non-zero power of two",
            ));
        }
        if self.initial_local_slots > self.magazine_capacity {
            return Err(SlabError::InvalidConfig(
                "initial_local_slots cannot exceed magazine_capacity",
            ));
        }
        let seeded = self
            .num_cores
            .checked_mul(self.initial_local_slots)
            .ok_or(SlabError::InvalidConfig("initial_local_slots overflow"))?;
        if seeded > self.total_slots {
            return Err(SlabError::InvalidConfig(
                "num_cores * initial_local_slots cannot exceed total_slots",
            ));
        }
        Ok(())
    }
}

/// Errors returned by [`PerCoreSlabPool`] operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlabError {
    /// Pool configuration violated an invariant.
    InvalidConfig(&'static str),
    /// Caller supplied a core ID outside `0..num_cores`.
    InvalidCore(usize),
    /// Handle referenced a `slot_id` outside `0..total_slots`.
    InvalidSlot(u32),
    /// No free slots available in local magazine, central pool, or remote inbox.
    OutOfMemory,
    /// Attempted to free or revoke a slot that is already free or pending drain.
    DoubleFree,
    /// Attempted to use or free a permanently retired slot (`generation == u32::MAX`).
    SlotRetired,
    /// Attempted to look up a slot that is not currently allocated.
    NotAllocated,
    /// Handle generation did not match the slot's current generation (ABA / stale cap).
    GenerationMismatch { expected: u32, actual: u32 },
    /// Handle `home_core` did not match the slot's recorded `home_core`.
    HomeCoreMismatch { expected: u8, actual: u8 },
    /// Attempted an invalid generation fast-forward (non-monotonic or non-free slot).
    InvalidGenerationAdvance,
}

impl fmt::Display for SlabError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid slab config: {msg}"),
            Self::InvalidCore(c) => write!(f, "invalid core id: {c}"),
            Self::InvalidSlot(s) => write!(f, "invalid slot id: {s}"),
            Self::OutOfMemory => write!(f, "slab pool out of free slots"),
            Self::DoubleFree => write!(f, "double-free detected on slab slot"),
            Self::SlotRetired => write!(f, "slab slot permanently retired at u32::MAX"),
            Self::NotAllocated => write!(f, "capability slot is not currently allocated"),
            Self::GenerationMismatch { expected, actual } => {
                write!(
                    f,
                    "capability generation mismatch: expected {expected}, got {actual}"
                )
            }
            Self::HomeCoreMismatch { expected, actual } => {
                write!(
                    f,
                    "capability home_core mismatch: expected {expected}, got {actual}"
                )
            }
            Self::InvalidGenerationAdvance => {
                write!(f, "generation advance requires a free slot and higher < u32::MAX value")
            }
        }
    }
}

/// Outcome of a successful [`PerCoreSlabPool::free`] or [`PerCoreSlabPool::revoke`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FreeOutcome {
    /// Freed directly into the calling core's local magazine with zero global lock.
    LocalFast,
    /// Local magazine was full; flushed a batch to the central pool and kept the slot locally.
    LocalOverflowRebalanced { flushed_to_central: usize },
    /// Freed from a remote core and enqueued into `target_core`'s bounded remote inbox.
    RemoteQueued { target_core: u8 },
    /// Remote core's inbox was full; slot was routed directly to the central freelist.
    RemoteInboxOverflowToCentral,
    /// Generation reached `u32::MAX`; slot was permanently retired and not returned to any freelist.
    Retired { slot_id: u32 },
}

/// Result of calling [`PerCoreSlabPool::drain_remote_frees`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DrainReport {
    /// Total pending slots drained from the core's remote-free inbox.
    pub drained_total: usize,
    /// Slots placed directly into the core's local magazine.
    pub moved_to_local: usize,
    /// Excess slots overflowed into the central freelist because the local magazine was full.
    pub overflowed_to_central: usize,
}

/// Per-core contention, fast-path, cache, and safety telemetry counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoreTelemetry {
    /// Allocations satisfied directly from the local magazine without touching central.
    pub local_fast_allocs: u64,
    /// Frees satisfied directly into the local magazine without touching central.
    pub local_fast_frees: u64,
    /// Cross-core frees initiated by this core (queued to another core's remote inbox or overflowed).
    pub remote_frees_queued: u64,
    /// Number of times this core refilled its empty local magazine from the central pool.
    pub central_refills: u64,
    /// Number of times this core flushed an overflowing local magazine or drain excess to central.
    pub central_flushes: u64,
    /// Total central-pool lock acquisitions initiated by this core (refills + flushes + inbox overflows).
    pub central_lock_acquisitions: u64,
    /// Number of remote-free inbox drains performed by this core.
    pub remote_drains: u64,
    /// Total slots reclaimed from this core's remote-free inbox.
    pub remote_slots_drained: u64,
    /// Number of remote frees from this core whose target inbox was full and fell back to central.
    pub remote_inbox_overflows: u64,
    /// O(1) capability lookup cache hits on this core.
    pub cache_hits: u64,
    /// O(1) capability lookup cache misses on this core.
    pub cache_misses: u64,
    /// Rejected double-free attempts observed on this core.
    pub double_free_rejections: u64,
    /// Rejected stale-generation, retired, or unallocated lookups/frees on this core.
    pub invalid_gen_rejections: u64,
    /// Slots permanently retired at `u32::MAX` while freed by this core.
    pub slots_retired: u64,
}

impl CoreTelemetry {
    /// Total allocations served by this core (`local_fast_allocs + central_refills`
    /// where each refill satisfies the triggering alloc).
    pub const fn total_allocs(&self) -> u64 {
        self.local_fast_allocs.saturating_add(self.central_refills)
    }

    /// Local fast-path allocation hit rate in integer basis points (`0..=10_000`).
    /// Returns `0` if no allocations have occurred.
    pub const fn local_alloc_hit_rate_bps(&self) -> u32 {
        let total = self.total_allocs();
        if total == 0 {
            return 0;
        }
        ((self.local_fast_allocs as u128 * BPS_SCALE as u128) / total as u128) as u32
    }

    /// O(1) lookup cache hit rate in integer basis points (`0..=10_000`).
    /// Returns `0` if no lookups have occurred.
    pub const fn cache_hit_rate_bps(&self) -> u32 {
        let total = self.cache_hits.saturating_add(self.cache_misses);
        if total == 0 {
            return 0;
        }
        ((self.cache_hits as u128 * BPS_SCALE as u128) / total as u128) as u32
    }

    /// Central-pool contention rate across all allocs + frees in integer basis points (`0..=10_000`).
    pub const fn central_contention_rate_bps(&self) -> u32 {
        let ops = self
            .total_allocs()
            .saturating_add(self.local_fast_frees)
            .saturating_add(self.remote_frees_queued)
            .saturating_add(self.central_flushes);
        if ops == 0 {
            return 0;
        }
        let capped = if self.central_lock_acquisitions > ops {
            ops
        } else {
            self.central_lock_acquisitions
        };
        ((capped as u128 * BPS_SCALE as u128) / ops as u128) as u32
    }

    /// Add another telemetry snapshot into `self` using saturating arithmetic.
    pub fn accumulate(&mut self, other: &CoreTelemetry) {
        self.local_fast_allocs = self.local_fast_allocs.saturating_add(other.local_fast_allocs);
        self.local_fast_frees = self.local_fast_frees.saturating_add(other.local_fast_frees);
        self.remote_frees_queued = self
            .remote_frees_queued
            .saturating_add(other.remote_frees_queued);
        self.central_refills = self.central_refills.saturating_add(other.central_refills);
        self.central_flushes = self.central_flushes.saturating_add(other.central_flushes);
        self.central_lock_acquisitions = self
            .central_lock_acquisitions
            .saturating_add(other.central_lock_acquisitions);
        self.remote_drains = self.remote_drains.saturating_add(other.remote_drains);
        self.remote_slots_drained = self
            .remote_slots_drained
            .saturating_add(other.remote_slots_drained);
        self.remote_inbox_overflows = self
            .remote_inbox_overflows
            .saturating_add(other.remote_inbox_overflows);
        self.cache_hits = self.cache_hits.saturating_add(other.cache_hits);
        self.cache_misses = self.cache_misses.saturating_add(other.cache_misses);
        self.double_free_rejections = self
            .double_free_rejections
            .saturating_add(other.double_free_rejections);
        self.invalid_gen_rejections = self
            .invalid_gen_rejections
            .saturating_add(other.invalid_gen_rejections);
        self.slots_retired = self.slots_retired.saturating_add(other.slots_retired);
    }
}

/// Exact pool-wide capacity accounting snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolCapacitySummary {
    pub total_slots: usize,
    pub allocated_slots: usize,
    pub local_free_slots: usize,
    pub remote_inbox_slots: usize,
    pub central_free_slots: usize,
    pub retired_slots: usize,
}

impl PoolCapacitySummary {
    /// Returns `true` iff every slab slot is accounted for in exactly one bucket.
    pub const fn accounting_consistent(&self) -> bool {
        self.allocated_slots
            + self.local_free_slots
            + self.remote_inbox_slots
            + self.central_free_slots
            + self.retired_slots
            == self.total_slots
    }
}

#[derive(Clone, Copy, Debug)]
struct SlabSlot {
    generation: u32,
    home_core: u8,
    state: SlotState,
    payload: CapPayload,
}

#[derive(Clone, Copy, Debug)]
struct CapCacheEntry {
    valid: bool,
    handle: CapHandle,
    payload: CapPayload,
}

impl Default for CapCacheEntry {
    fn default() -> Self {
        Self {
            valid: false,
            handle: CapHandle::new(0, 0, 0),
            payload: CapPayload::default(),
        }
    }
}

#[derive(Debug)]
struct PerCoreArena {
    local_freelist: Vec<u32>,
    remote_inbox: Vec<u32>,
    lookup_cache: Vec<CapCacheEntry>,
    telemetry: CoreTelemetry,
}

impl PerCoreArena {
    fn new(magazine_cap: usize, remote_inbox_cap: usize, cache_size: usize) -> Self {
        Self {
            local_freelist: Vec::with_capacity(magazine_cap),
            remote_inbox: Vec::with_capacity(remote_inbox_cap),
            lookup_cache: vec![CapCacheEntry::default(); cache_size],
            telemetry: CoreTelemetry::default(),
        }
    }
}

/// Per-Core Lock-Free Slab & Generation-Tagged Capability Cache Allocator.
#[derive(Debug)]
pub struct PerCoreSlabPool {
    config: PoolConfig,
    cache_mask: usize,
    slots: Vec<SlabSlot>,
    cores: Vec<PerCoreArena>,
    central_freelist: Vec<u32>,
    allocated_slots: usize,
    retired_slots: usize,
}

impl PerCoreSlabPool {
    /// Construct a new [`PerCoreSlabPool`] with pre-allocated per-core magazines,
    /// bounded remote-free inboxes, O(1) lookup caches, and central freelist.
    ///
    /// Performs zero heap allocations after construction.
    pub fn new(config: PoolConfig) -> Result<Self, SlabError> {
        config.validate()?;

        let mut slots = Vec::with_capacity(config.total_slots);
        let mut cores = Vec::with_capacity(config.num_cores);
        for _ in 0..config.num_cores {
            cores.push(PerCoreArena::new(
                config.magazine_capacity,
                config.remote_inbox_capacity,
                config.lookup_cache_size,
            ));
        }

        let seeded_total = config.num_cores * config.initial_local_slots;
        let central_initial = config.total_slots - seeded_total;
        let mut central_freelist = Vec::with_capacity(config.total_slots);

        let mut next_slot_id: u32 = 0;

        // Pre-seed each core's local magazine.
        for (core_idx, arena) in cores.iter_mut().enumerate() {
            for _ in 0..config.initial_local_slots {
                let slot_id = next_slot_id;
                next_slot_id += 1;
                slots.push(SlabSlot {
                    generation: INITIAL_GENERATION,
                    home_core: core_idx as u8,
                    state: SlotState::Free,
                    payload: CapPayload::default(),
                });
                arena.local_freelist.push(slot_id);
            }
        }

        // Place remaining slots in the central freelist.
        for _ in 0..central_initial {
            let slot_id = next_slot_id;
            next_slot_id += 1;
            slots.push(SlabSlot {
                generation: INITIAL_GENERATION,
                home_core: 0,
                state: SlotState::Free,
                payload: CapPayload::default(),
            });
            central_freelist.push(slot_id);
        }

        Ok(Self {
            cache_mask: config.lookup_cache_size - 1,
            config,
            slots,
            cores,
            central_freelist,
            allocated_slots: 0,
            retired_slots: 0,
        })
    }

    /// Return the pool's immutable configuration.
    pub const fn config(&self) -> PoolConfig {
        self.config
    }

    /// Return the number of configured cores (`1..=64`).
    pub const fn num_cores(&self) -> usize {
        self.config.num_cores
    }

    /// Return the total number of slab slots in the pool.
    pub const fn total_slots(&self) -> usize {
        self.config.total_slots
    }

    /// Return the current number of slots in `core_id`'s local magazine.
    pub fn local_free_len(&self, core_id: usize) -> Result<usize, SlabError> {
        self.check_core(core_id)?;
        Ok(self.cores[core_id].local_freelist.len())
    }

    /// Return the current number of pending remote frees in `core_id`'s inbox.
    pub fn remote_inbox_len(&self, core_id: usize) -> Result<usize, SlabError> {
        self.check_core(core_id)?;
        Ok(self.cores[core_id].remote_inbox.len())
    }

    /// Return the current number of free slots in the central pool.
    pub fn central_free_len(&self) -> usize {
        self.central_freelist.len()
    }

    /// Inspect a core's telemetry counters.
    pub fn core_telemetry(&self, core_id: usize) -> Result<CoreTelemetry, SlabError> {
        self.check_core(core_id)?;
        Ok(self.cores[core_id].telemetry)
    }

    /// Aggregate telemetry counters across all configured cores.
    pub fn aggregate_telemetry(&self) -> CoreTelemetry {
        let mut agg = CoreTelemetry::default();
        for arena in &self.cores {
            agg.accumulate(&arena.telemetry);
        }
        agg
    }

    /// Return an exact pool-wide capacity accounting snapshot.
    pub fn capacity_summary(&self) -> PoolCapacitySummary {
        let mut local_free_slots = 0usize;
        let mut remote_inbox_slots = 0usize;
        for arena in &self.cores {
            local_free_slots += arena.local_freelist.len();
            remote_inbox_slots += arena.remote_inbox.len();
        }
        PoolCapacitySummary {
            total_slots: self.config.total_slots,
            allocated_slots: self.allocated_slots,
            local_free_slots,
            remote_inbox_slots,
            central_free_slots: self.central_freelist.len(),
            retired_slots: self.retired_slots,
        }
    }

    /// Inspect the current [`SlotState`] and `generation` of a slot.
    pub fn slot_info(&self, slot_id: u32) -> Result<(SlotState, u32, u8), SlabError> {
        let idx = slot_id as usize;
        let slot = self.slots.get(idx).ok_or(SlabError::InvalidSlot(slot_id))?;
        Ok((slot.state, slot.generation, slot.home_core))
    }

    /// Monotonically advance the generation of a currently `Free` slot to `new_gen`
    /// (`slot.generation < new_gen < u32::MAX`).
    ///
    /// Preserves ABA monotonicity; useful for checkpoint hydration and retirement testing.
    pub fn fast_forward_generation(&mut self, slot_id: u32, new_gen: u32) -> Result<(), SlabError> {
        let idx = slot_id as usize;
        let slot = self
            .slots
            .get_mut(idx)
            .ok_or(SlabError::InvalidSlot(slot_id))?;
        if slot.state != SlotState::Free
            || new_gen <= slot.generation
            || new_gen >= RETIRED_GENERATION
        {
            return Err(SlabError::InvalidGenerationAdvance);
        }
        slot.generation = new_gen;
        Ok(())
    }

    /// Allocate a capability slot on `core_id` and populate it with `payload`.
    ///
    /// Fast path: pops directly from `core_id`'s local magazine (zero central contention).
    /// Slow path: if the local magazine is empty, refills a batch from the central
    /// freelist; if central is also empty, drains `core_id`'s own remote-free inbox.
    pub fn alloc(&mut self, core_id: usize, payload: CapPayload) -> Result<CapHandle, SlabError> {
        self.check_core(core_id)?;

        let (slot_id, was_local_fast) = if let Some(id) = self.cores[core_id].local_freelist.pop() {
            (id, true)
        } else {
            let refilled = self.refill_local_from_central(core_id);
            if refilled > 0 {
                let id = self.cores[core_id]
                    .local_freelist
                    .pop()
                    .ok_or(SlabError::OutOfMemory)?;
                (id, false)
            } else {
                // Central pool is empty; reclaim any pending remote frees for this core.
                let report = self.drain_remote_frees(core_id)?;
                if report.moved_to_local == 0 {
                    return Err(SlabError::OutOfMemory);
                }
                let id = self.cores[core_id]
                    .local_freelist
                    .pop()
                    .ok_or(SlabError::OutOfMemory)?;
                (id, true)
            }
        };

        if was_local_fast {
            self.cores[core_id].telemetry.local_fast_allocs = self.cores[core_id]
                .telemetry
                .local_fast_allocs
                .saturating_add(1);
        }

        let slot = &mut self.slots[slot_id as usize];
        debug_assert!(slot.state == SlotState::Free);
        debug_assert!(slot.generation < RETIRED_GENERATION);

        slot.state = SlotState::Allocated;
        slot.home_core = core_id as u8;
        slot.payload = payload;
        self.allocated_slots += 1;

        let handle = CapHandle::new(slot_id, slot.generation, core_id as u8);

        // Warm the allocating core's O(1) direct-mapped lookup cache.
        let cache_idx = (slot_id as usize) & self.cache_mask;
        self.cores[core_id].lookup_cache[cache_idx] = CapCacheEntry {
            valid: true,
            handle,
            payload,
        };

        Ok(handle)
    }

    /// Resolve a [`CapHandle`] on `core_id` using the core's O(1) direct-mapped
    /// capability lookup cache, falling back to the slab table on a cache miss.
    ///
    /// Refuses stale generations, retired slots, unallocated slots, and mismatched
    /// `home_core` tags.
    pub fn lookup(&mut self, core_id: usize, handle: CapHandle) -> Result<CapPayload, SlabError> {
        self.check_core(core_id)?;
        let idx = handle.slot_id as usize;
        if idx >= self.slots.len() {
            self.cores[core_id].telemetry.invalid_gen_rejections = self.cores[core_id]
                .telemetry
                .invalid_gen_rejections
                .saturating_add(1);
            return Err(SlabError::InvalidSlot(handle.slot_id));
        }
        if (handle.home_core as usize) >= self.config.num_cores {
            self.cores[core_id].telemetry.invalid_gen_rejections = self.cores[core_id]
                .telemetry
                .invalid_gen_rejections
                .saturating_add(1);
            return Err(SlabError::InvalidCore(handle.home_core as usize));
        }

        let cache_idx = idx & self.cache_mask;
        let cached = self.cores[core_id].lookup_cache[cache_idx];
        if cached.valid && cached.handle == handle {
            // Defense-in-depth coherence check against authoritative slot state.
            let slot = self.slots[idx];
            if slot.state == SlotState::Allocated
                && slot.generation == handle.generation
                && slot.home_core == handle.home_core
            {
                self.cores[core_id].telemetry.cache_hits = self.cores[core_id]
                    .telemetry
                    .cache_hits
                    .saturating_add(1);
                return Ok(cached.payload);
            }
            // Stale entry: clear immediately and fall through to authoritative error path.
            self.cores[core_id].lookup_cache[cache_idx].valid = false;
        }

        self.cores[core_id].telemetry.cache_misses = self.cores[core_id]
            .telemetry
            .cache_misses
            .saturating_add(1);

        let slot = self.slots[idx];
        match slot.state {
            SlotState::Retired => {
                self.cores[core_id].telemetry.invalid_gen_rejections = self.cores[core_id]
                    .telemetry
                    .invalid_gen_rejections
                    .saturating_add(1);
                return Err(SlabError::SlotRetired);
            }
            SlotState::Free | SlotState::PendingRemoteDrain => {
                self.cores[core_id].telemetry.invalid_gen_rejections = self.cores[core_id]
                    .telemetry
                    .invalid_gen_rejections
                    .saturating_add(1);
                return Err(SlabError::NotAllocated);
            }
            SlotState::Allocated => {}
        }

        if slot.generation != handle.generation {
            self.cores[core_id].telemetry.invalid_gen_rejections = self.cores[core_id]
                .telemetry
                .invalid_gen_rejections
                .saturating_add(1);
            return Err(SlabError::GenerationMismatch {
                expected: slot.generation,
                actual: handle.generation,
            });
        }

        if slot.home_core != handle.home_core {
            self.cores[core_id].telemetry.invalid_gen_rejections = self.cores[core_id]
                .telemetry
                .invalid_gen_rejections
                .saturating_add(1);
            return Err(SlabError::HomeCoreMismatch {
                expected: slot.home_core,
                actual: handle.home_core,
            });
        }

        let payload = slot.payload;
        self.cores[core_id].lookup_cache[cache_idx] = CapCacheEntry {
            valid: true,
            handle,
            payload,
        };
        Ok(payload)
    }

    /// Alias for [`PerCoreSlabPool::free`] reflecting capability revocation semantics.
    pub fn revoke(&mut self, caller_core: usize, handle: CapHandle) -> Result<FreeOutcome, SlabError> {
        self.free(caller_core, handle)
    }

    /// Free and revoke a capability handle from `caller_core`.
    ///
    /// - Validates slot bounds, live allocation state (double-free rejection),
    ///   exact `generation`, and `home_core`.
    /// - Invalidates the slot across all per-core O(1) lookup caches.
    /// - Increments `generation`; if it reaches `u32::MAX`, permanently retires the slot.
    /// - If `caller_core == handle.home_core`, returns the slot to the local magazine
    ///   (rebalancing a batch to central if the local magazine is full).
    /// - If `caller_core != handle.home_core`, enqueues the slot into `home_core`'s
    ///   bounded remote-free inbox (routing directly to central if the inbox is full).
    pub fn free(&mut self, caller_core: usize, handle: CapHandle) -> Result<FreeOutcome, SlabError> {
        self.check_core(caller_core)?;

        let idx = handle.slot_id as usize;
        if idx >= self.slots.len() {
            self.cores[caller_core].telemetry.invalid_gen_rejections = self.cores[caller_core]
                .telemetry
                .invalid_gen_rejections
                .saturating_add(1);
            return Err(SlabError::InvalidSlot(handle.slot_id));
        }
        if (handle.home_core as usize) >= self.config.num_cores {
            self.cores[caller_core].telemetry.invalid_gen_rejections = self.cores[caller_core]
                .telemetry
                .invalid_gen_rejections
                .saturating_add(1);
            return Err(SlabError::InvalidCore(handle.home_core as usize));
        }

        let slot = self.slots[idx];
        match slot.state {
            SlotState::Free | SlotState::PendingRemoteDrain => {
                self.cores[caller_core].telemetry.double_free_rejections = self.cores[caller_core]
                    .telemetry
                    .double_free_rejections
                    .saturating_add(1);
                return Err(SlabError::DoubleFree);
            }
            SlotState::Retired => {
                self.cores[caller_core].telemetry.double_free_rejections = self.cores[caller_core]
                    .telemetry
                    .double_free_rejections
                    .saturating_add(1);
                return Err(SlabError::SlotRetired);
            }
            SlotState::Allocated => {}
        }

        if slot.generation != handle.generation {
            self.cores[caller_core].telemetry.invalid_gen_rejections = self.cores[caller_core]
                .telemetry
                .invalid_gen_rejections
                .saturating_add(1);
            return Err(SlabError::GenerationMismatch {
                expected: slot.generation,
                actual: handle.generation,
            });
        }

        if slot.home_core != handle.home_core {
            self.cores[caller_core].telemetry.invalid_gen_rejections = self.cores[caller_core]
                .telemetry
                .invalid_gen_rejections
                .saturating_add(1);
            return Err(SlabError::HomeCoreMismatch {
                expected: slot.home_core,
                actual: handle.home_core,
            });
        }

        // Invalidate O(1) lookup caches across all cores for immediate revocation visibility.
        self.invalidate_caches_for_slot(handle.slot_id);

        // Revoke slot and bump generation (saturating at u32::MAX to retire).
        let home_core = slot.home_core as usize;
        let next_gen = slot.generation.saturating_add(1);
        let slot_mut = &mut self.slots[idx];
        slot_mut.payload = CapPayload::default();
        slot_mut.generation = next_gen;
        self.allocated_slots -= 1;

        if next_gen == RETIRED_GENERATION {
            slot_mut.state = SlotState::Retired;
            self.retired_slots += 1;
            self.cores[caller_core].telemetry.slots_retired = self.cores[caller_core]
                .telemetry
                .slots_retired
                .saturating_add(1);
            return Ok(FreeOutcome::Retired {
                slot_id: handle.slot_id,
            });
        }

        if caller_core == home_core {
            slot_mut.state = SlotState::Free;
            if self.cores[caller_core].local_freelist.len() < self.config.magazine_capacity {
                self.cores[caller_core].local_freelist.push(handle.slot_id);
                self.cores[caller_core].telemetry.local_fast_frees = self.cores[caller_core]
                    .telemetry
                    .local_fast_frees
                    .saturating_add(1);
                Ok(FreeOutcome::LocalFast)
            } else {
                // Magazine full: flush a batch to central and retain the newly freed slot locally.
                let flushed = self.flush_local_to_central(caller_core, self.config.refill_batch);
                self.cores[caller_core].local_freelist.push(handle.slot_id);
                Ok(FreeOutcome::LocalOverflowRebalanced {
                    flushed_to_central: flushed,
                })
            }
        } else {
            self.cores[caller_core].telemetry.remote_frees_queued = self.cores[caller_core]
                .telemetry
                .remote_frees_queued
                .saturating_add(1);

            if self.cores[home_core].remote_inbox.len() < self.config.remote_inbox_capacity {
                slot_mut.state = SlotState::PendingRemoteDrain;
                self.cores[home_core].remote_inbox.push(handle.slot_id);
                Ok(FreeOutcome::RemoteQueued {
                    target_core: home_core as u8,
                })
            } else {
                // Bounded remote inbox is full: route directly to central pool.
                slot_mut.state = SlotState::Free;
                self.central_freelist.push(handle.slot_id);
                self.cores[caller_core].telemetry.remote_inbox_overflows = self.cores[caller_core]
                    .telemetry
                    .remote_inbox_overflows
                    .saturating_add(1);
                self.cores[caller_core].telemetry.central_lock_acquisitions = self.cores
                    [caller_core]
                    .telemetry
                    .central_lock_acquisitions
                    .saturating_add(1);
                Ok(FreeOutcome::RemoteInboxOverflowToCentral)
            }
        }
    }

    /// Drain all pending remote frees from `core_id`'s bounded remote-free inbox.
    ///
    /// Slots are moved into `core_id`'s local magazine up to `magazine_capacity`;
    /// any excess slots are overflowed to the central freelist.
    pub fn drain_remote_frees(&mut self, core_id: usize) -> Result<DrainReport, SlabError> {
        self.check_core(core_id)?;

        let mut report = DrainReport::default();
        let magazine_cap = self.config.magazine_capacity;

        while let Some(slot_id) = self.cores[core_id].remote_inbox.pop() {
            report.drained_total += 1;
            let slot = &mut self.slots[slot_id as usize];
            debug_assert!(slot.state == SlotState::PendingRemoteDrain);
            slot.state = SlotState::Free;

            if self.cores[core_id].local_freelist.len() < magazine_cap {
                self.cores[core_id].local_freelist.push(slot_id);
                report.moved_to_local += 1;
            } else {
                self.central_freelist.push(slot_id);
                report.overflowed_to_central += 1;
            }
        }

        let telem = &mut self.cores[core_id].telemetry;
        telem.remote_drains = telem.remote_drains.saturating_add(1);
        telem.remote_slots_drained = telem
            .remote_slots_drained
            .saturating_add(report.drained_total as u64);

        if report.overflowed_to_central > 0 {
            telem.central_flushes = telem.central_flushes.saturating_add(1);
            telem.central_lock_acquisitions = telem.central_lock_acquisitions.saturating_add(1);
        }

        Ok(report)
    }

    /// Explicitly flush excess slots from `core_id`'s local magazine to the central
    /// pool down to `target_local_len`, returning the number of slots moved.
    pub fn rebalance_core_to_central(
        &mut self,
        core_id: usize,
        target_local_len: usize,
    ) -> Result<usize, SlabError> {
        self.check_core(core_id)?;
        let current = self.cores[core_id].local_freelist.len();
        if current <= target_local_len {
            return Ok(0);
        }
        let to_flush = current - target_local_len;
        Ok(self.flush_local_to_central(core_id, to_flush))
    }

    #[inline]
    fn check_core(&self, core_id: usize) -> Result<(), SlabError> {
        if core_id >= self.config.num_cores {
            Err(SlabError::InvalidCore(core_id))
        } else {
            Ok(())
        }
    }

    fn refill_local_from_central(&mut self, core_id: usize) -> usize {
        let headroom = self
            .config
            .magazine_capacity
            .saturating_sub(self.cores[core_id].local_freelist.len());
        let want = if self.config.refill_batch < headroom {
            self.config.refill_batch
        } else {
            headroom
        };
        if want == 0 || self.central_freelist.is_empty() {
            return 0;
        }

        let mut moved = 0usize;
        while moved < want {
            if let Some(slot_id) = self.central_freelist.pop() {
                self.slots[slot_id as usize].home_core = core_id as u8;
                self.cores[core_id].local_freelist.push(slot_id);
                moved += 1;
            } else {
                break;
            }
        }

        if moved > 0 {
            let telem = &mut self.cores[core_id].telemetry;
            telem.central_refills = telem.central_refills.saturating_add(1);
            telem.central_lock_acquisitions = telem.central_lock_acquisitions.saturating_add(1);
        }

        moved
    }

    fn flush_local_to_central(&mut self, core_id: usize, count: usize) -> usize {
        let mut flushed = 0usize;
        while flushed < count {
            if let Some(slot_id) = self.cores[core_id].local_freelist.pop() {
                self.central_freelist.push(slot_id);
                flushed += 1;
            } else {
                break;
            }
        }
        if flushed > 0 {
            let telem = &mut self.cores[core_id].telemetry;
            telem.central_flushes = telem.central_flushes.saturating_add(1);
            telem.central_lock_acquisitions = telem.central_lock_acquisitions.saturating_add(1);
        }
        flushed
    }

    fn invalidate_caches_for_slot(&mut self, slot_id: u32) {
        let cache_idx = (slot_id as usize) & self.cache_mask;
        for arena in &mut self.cores {
            let entry = &mut arena.lookup_cache[cache_idx];
            if entry.valid && entry.handle.slot_id == slot_id {
                entry.valid = false;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_payload(id: u64) -> CapPayload {
        CapPayload::new(id, id ^ 0x5A5A, 0b1111, 1, 42)
    }

    #[test]
    fn test_config_validation() {
        let mut cfg = PoolConfig::balanced(0, 64);
        assert!(matches!(
            PerCoreSlabPool::new(cfg),
            Err(SlabError::InvalidConfig(_))
        ));

        cfg = PoolConfig::balanced(MAX_CORES + 1, 256);
        assert!(matches!(
            PerCoreSlabPool::new(cfg),
            Err(SlabError::InvalidConfig(_))
        ));

        cfg = PoolConfig::balanced(4, 0);
        assert!(matches!(
            PerCoreSlabPool::new(cfg),
            Err(SlabError::InvalidConfig(_))
        ));

        cfg = PoolConfig {
            num_cores: 2,
            total_slots: 32,
            initial_local_slots: 4,
            magazine_capacity: 8,
            refill_batch: 4,
            remote_inbox_capacity: 8,
            lookup_cache_size: 12, // not power of 2
        };
        assert!(matches!(
            PerCoreSlabPool::new(cfg),
            Err(SlabError::InvalidConfig(_))
        ));

        cfg.lookup_cache_size = 16;
        cfg.refill_batch = 9; // > magazine_capacity
        assert!(matches!(
            PerCoreSlabPool::new(cfg),
            Err(SlabError::InvalidConfig(_))
        ));

        cfg.refill_batch = 4;
        cfg.initial_local_slots = 20; // > magazine_capacity
        assert!(matches!(
            PerCoreSlabPool::new(cfg),
            Err(SlabError::InvalidConfig(_))
        ));

        // Valid 1-core and 64-core boundary configs.
        let p1 = PerCoreSlabPool::new(PoolConfig::balanced(1, 32)).expect("1 core valid");
        assert_eq!(p1.num_cores(), 1);
        assert!(p1.capacity_summary().accounting_consistent());

        let p64 = PerCoreSlabPool::new(PoolConfig::balanced(64, 1024)).expect("64 cores valid");
        assert_eq!(p64.num_cores(), 64);
        assert!(p64.capacity_summary().accounting_consistent());
    }

    #[test]
    fn test_local_fast_path_zero_contention() {
        let cfg = PoolConfig {
            num_cores: 4,
            total_slots: 128,
            initial_local_slots: 16,
            magazine_capacity: 32,
            refill_batch: 8,
            remote_inbox_capacity: 16,
            lookup_cache_size: 32,
        };
        let mut pool = PerCoreSlabPool::new(cfg).unwrap();

        for i in 0..100u64 {
            let h = pool.alloc(2, sample_payload(i)).unwrap();
            assert_eq!(h.home_core, 2);
            assert!(h.is_well_formed());
            let resolved = pool.lookup(2, h).unwrap();
            assert_eq!(resolved.object_id, i);
            let outcome = pool.free(2, h).unwrap();
            assert_eq!(outcome, FreeOutcome::LocalFast);
        }

        let telem = pool.core_telemetry(2).unwrap();
        assert_eq!(telem.local_fast_allocs, 100);
        assert_eq!(telem.local_fast_frees, 100);
        assert_eq!(telem.central_refills, 0);
        assert_eq!(telem.central_flushes, 0);
        assert_eq!(telem.central_lock_acquisitions, 0);
        assert_eq!(telem.local_alloc_hit_rate_bps(), 10_000);
        assert_eq!(telem.central_contention_rate_bps(), 0);
        assert!(pool.capacity_summary().accounting_consistent());
    }

    #[test]
    fn test_cross_core_remote_free_and_magazine_drain() {
        let cfg = PoolConfig {
            num_cores: 4,
            total_slots: 64,
            initial_local_slots: 8,
            magazine_capacity: 16,
            refill_batch: 4,
            remote_inbox_capacity: 16,
            lookup_cache_size: 16,
        };
        let mut pool = PerCoreSlabPool::new(cfg).unwrap();

        let h0 = pool.alloc(0, sample_payload(77)).unwrap();
        assert_eq!(pool.local_free_len(0).unwrap(), 7);

        // Core 3 frees a capability owned by Core 0.
        let outcome = pool.free(3, h0).unwrap();
        assert_eq!(outcome, FreeOutcome::RemoteQueued { target_core: 0 });
        assert_eq!(pool.remote_inbox_len(0).unwrap(), 1);
        assert_eq!(pool.local_free_len(0).unwrap(), 7);

        // Slot is already revoked even before Core 0 drains its remote inbox.
        assert_eq!(pool.lookup(0, h0), Err(SlabError::NotAllocated));
        assert_eq!(pool.lookup(3, h0), Err(SlabError::NotAllocated));
        assert_eq!(
            pool.slot_info(h0.slot_id).unwrap(),
            (SlotState::PendingRemoteDrain, h0.generation + 1, 0)
        );
        assert!(pool.capacity_summary().accounting_consistent());

        // Core 0 drains its remote-free inbox back into its local magazine.
        let report = pool.drain_remote_frees(0).unwrap();
        assert_eq!(report.drained_total, 1);
        assert_eq!(report.moved_to_local, 1);
        assert_eq!(report.overflowed_to_central, 0);
        assert_eq!(pool.remote_inbox_len(0).unwrap(), 0);
        assert_eq!(pool.local_free_len(0).unwrap(), 8);

        // Next alloc on Core 0 reuses the drained slot with bumped generation.
        let h1 = pool.alloc(0, sample_payload(88)).unwrap();
        assert_eq!(h1.slot_id, h0.slot_id);
        assert_eq!(h1.generation, h0.generation + 1);
        assert_eq!(h1.home_core, 0);

        let t3 = pool.core_telemetry(3).unwrap();
        assert_eq!(t3.remote_frees_queued, 1);
        let t0 = pool.core_telemetry(0).unwrap();
        assert_eq!(t0.remote_drains, 1);
        assert_eq!(t0.remote_slots_drained, 1);
        assert!(pool.capacity_summary().accounting_consistent());
    }

    #[test]
    fn test_remote_inbox_bounded_overflow_to_central() {
        let cfg = PoolConfig {
            num_cores: 2,
            total_slots: 32,
            initial_local_slots: 8,
            magazine_capacity: 8,
            refill_batch: 4,
            remote_inbox_capacity: 3,
            lookup_cache_size: 16,
        };
        let mut pool = PerCoreSlabPool::new(cfg).unwrap();
        let central_before = pool.central_free_len();

        let mut handles = Vec::new();
        for i in 0..5u64 {
            handles.push(pool.alloc(0, sample_payload(i)).unwrap());
        }

        // First 3 remote frees fill Core 0's bounded remote inbox.
        for &h in &handles[0..3] {
            assert_eq!(
                pool.free(1, h).unwrap(),
                FreeOutcome::RemoteQueued { target_core: 0 }
            );
        }
        assert_eq!(pool.remote_inbox_len(0).unwrap(), 3);

        // Next 2 remote frees overflow cleanly into the central freelist.
        for &h in &handles[3..5] {
            assert_eq!(
                pool.free(1, h).unwrap(),
                FreeOutcome::RemoteInboxOverflowToCentral
            );
        }
        assert_eq!(pool.remote_inbox_len(0).unwrap(), 3);
        assert_eq!(pool.central_free_len(), central_before + 2);

        let t1 = pool.core_telemetry(1).unwrap();
        assert_eq!(t1.remote_frees_queued, 5);
        assert_eq!(t1.remote_inbox_overflows, 2);
        assert_eq!(t1.central_lock_acquisitions, 2);
        assert!(pool.capacity_summary().accounting_consistent());
    }

    #[test]
    fn test_double_free_rejection_local_and_remote() {
        let cfg = PoolConfig::balanced(2, 32);
        let mut pool = PerCoreSlabPool::new(cfg).unwrap();

        // Local double-free.
        let h_local = pool.alloc(0, sample_payload(1)).unwrap();
        assert_eq!(pool.free(0, h_local).unwrap(), FreeOutcome::LocalFast);
        assert_eq!(pool.free(0, h_local), Err(SlabError::DoubleFree));
        assert_eq!(pool.core_telemetry(0).unwrap().double_free_rejections, 1);

        // Remote double-free while slot is still PendingRemoteDrain.
        let h_remote = pool.alloc(0, sample_payload(2)).unwrap();
        assert_eq!(
            pool.free(1, h_remote).unwrap(),
            FreeOutcome::RemoteQueued { target_core: 0 }
        );
        assert_eq!(pool.free(1, h_remote), Err(SlabError::DoubleFree));
        assert_eq!(pool.free(0, h_remote), Err(SlabError::DoubleFree));
        assert_eq!(pool.remote_inbox_len(0).unwrap(), 1);
        assert_eq!(pool.core_telemetry(1).unwrap().double_free_rejections, 1);
        assert_eq!(pool.core_telemetry(0).unwrap().double_free_rejections, 2);
        assert!(pool.capacity_summary().accounting_consistent());
    }

    #[test]
    fn test_generation_bump_aba_prevention() {
        let cfg = PoolConfig {
            num_cores: 2,
            total_slots: 16,
            initial_local_slots: 4,
            magazine_capacity: 8,
            refill_batch: 4,
            remote_inbox_capacity: 8,
            lookup_cache_size: 16,
        };
        let mut pool = PerCoreSlabPool::new(cfg).unwrap();

        let h_gen1 = pool.alloc(0, sample_payload(100)).unwrap();
        assert_eq!(h_gen1.generation, INITIAL_GENERATION);
        assert_eq!(pool.free(0, h_gen1).unwrap(), FreeOutcome::LocalFast);

        // LIFO local magazine immediately reissues the same slot_id with generation 2.
        let h_gen2 = pool.alloc(0, sample_payload(200)).unwrap();
        assert_eq!(h_gen2.slot_id, h_gen1.slot_id);
        assert_eq!(h_gen2.generation, 2);

        // Stale gen-1 handle must be rejected for both lookup and free (ABA blocked!).
        assert_eq!(
            pool.lookup(0, h_gen1),
            Err(SlabError::GenerationMismatch {
                expected: 2,
                actual: 1
            })
        );
        assert_eq!(
            pool.free(0, h_gen1),
            Err(SlabError::GenerationMismatch {
                expected: 2,
                actual: 1
            })
        );

        // Live gen-2 handle remains untouched and valid.
        assert_eq!(pool.lookup(0, h_gen2).unwrap().object_id, 200);
        assert_eq!(pool.free(0, h_gen2).unwrap(), FreeOutcome::LocalFast);
        assert!(pool.capacity_summary().accounting_consistent());
    }

    #[test]
    fn test_slot_retirement_at_u32_max() {
        let cfg = PoolConfig {
            num_cores: 2,
            total_slots: 8,
            initial_local_slots: 2,
            magazine_capacity: 4,
            refill_batch: 2,
            remote_inbox_capacity: 4,
            lookup_cache_size: 8,
        };
        let mut pool = PerCoreSlabPool::new(cfg).unwrap();

        // Slot 1 is at the top of Core 0's local magazine (slots 0 and 1 seeded).
        let target_slot = 1u32;
        pool.fast_forward_generation(target_slot, u32::MAX - 1)
            .unwrap();

        // Non-monotonic or u32::MAX advance must be rejected.
        assert_eq!(
            pool.fast_forward_generation(target_slot, u32::MAX),
            Err(SlabError::InvalidGenerationAdvance)
        );
        assert_eq!(
            pool.fast_forward_generation(target_slot, 5),
            Err(SlabError::InvalidGenerationAdvance)
        );

        let h = pool.alloc(0, sample_payload(999)).unwrap();
        assert_eq!(h.slot_id, target_slot);
        assert_eq!(h.generation, u32::MAX - 1);
        assert_eq!(pool.lookup(0, h).unwrap().object_id, 999);

        // Freeing bumps generation to u32::MAX -> permanently retired!
        let outcome = pool.free(0, h).unwrap();
        assert_eq!(
            outcome,
            FreeOutcome::Retired {
                slot_id: target_slot
            }
        );
        assert_eq!(
            pool.slot_info(target_slot).unwrap(),
            (SlotState::Retired, RETIRED_GENERATION, 0)
        );

        // Subsequent lookup or free is refused with SlotRetired.
        assert_eq!(pool.lookup(0, h), Err(SlabError::SlotRetired));
        assert_eq!(pool.free(0, h), Err(SlabError::SlotRetired));

        let summary = pool.capacity_summary();
        assert_eq!(summary.retired_slots, 1);
        assert!(summary.accounting_consistent());
        assert_eq!(pool.core_telemetry(0).unwrap().slots_retired, 1);

        // Pool can allocate the remaining 7 slots (5 accessible to Core 0 + 2 in Core 1's magazine),
        // then returns OutOfMemory on both cores (retired slot is never reissued).
        let mut live = Vec::new();
        for i in 0..5u64 {
            let x = pool.alloc(0, sample_payload(i)).unwrap();
            assert_ne!(x.slot_id, target_slot);
            live.push(x);
        }
        assert_eq!(pool.alloc(0, sample_payload(98)), Err(SlabError::OutOfMemory));
        for i in 5..7u64 {
            let x = pool.alloc(1, sample_payload(i)).unwrap();
            assert_ne!(x.slot_id, target_slot);
            live.push(x);
        }
        assert_eq!(pool.alloc(1, sample_payload(99)), Err(SlabError::OutOfMemory));
        assert_eq!(live.len(), 7);
        assert!(pool.capacity_summary().accounting_consistent());
    }

    #[test]
    fn test_central_refill_on_magazine_empty() {
        let cfg = PoolConfig {
            num_cores: 2,
            total_slots: 32,
            initial_local_slots: 4,
            magazine_capacity: 8,
            refill_batch: 4,
            remote_inbox_capacity: 8,
            lookup_cache_size: 16,
        };
        let mut pool = PerCoreSlabPool::new(cfg).unwrap();
        let initial_central = pool.central_free_len();
        assert_eq!(initial_central, 24);

        // First 4 allocs hit Core 0's local magazine with zero central access.
        for i in 0..4u64 {
            let _ = pool.alloc(0, sample_payload(i)).unwrap();
        }
        assert_eq!(pool.local_free_len(0).unwrap(), 0);
        assert_eq!(pool.core_telemetry(0).unwrap().central_refills, 0);

        // 5th alloc triggers a central refill of `refill_batch = 4` (1 consumed, 3 left in local).
        let _ = pool.alloc(0, sample_payload(4)).unwrap();
        assert_eq!(pool.local_free_len(0).unwrap(), 3);
        assert_eq!(pool.central_free_len(), initial_central - 4);
        assert_eq!(pool.core_telemetry(0).unwrap().central_refills, 1);
        assert_eq!(pool.core_telemetry(0).unwrap().local_fast_allocs, 4);

        // Next 3 allocs hit the refilled local magazine fast path.
        for i in 5..8u64 {
            let _ = pool.alloc(0, sample_payload(i)).unwrap();
        }
        assert_eq!(pool.core_telemetry(0).unwrap().central_refills, 1);
        assert_eq!(pool.core_telemetry(0).unwrap().local_fast_allocs, 7);
        assert!(pool.capacity_summary().accounting_consistent());
    }

    #[test]
    fn test_central_rebalance_on_magazine_overflow() {
        let cfg = PoolConfig {
            num_cores: 2,
            total_slots: 20,
            initial_local_slots: 4,
            magazine_capacity: 4,
            refill_batch: 2,
            remote_inbox_capacity: 8,
            lookup_cache_size: 16,
        };
        let mut pool = PerCoreSlabPool::new(cfg).unwrap();

        // Allocate 6 slots on Core 0 (4 local + 2 refilled from central).
        let mut handles = Vec::new();
        for i in 0..6u64 {
            handles.push(pool.alloc(0, sample_payload(i)).unwrap());
        }
        assert_eq!(pool.local_free_len(0).unwrap(), 0);

        // First 4 local frees refill Core 0's magazine to magazine_capacity (4).
        for &h in &handles[0..4] {
            assert_eq!(pool.free(0, h).unwrap(), FreeOutcome::LocalFast);
        }
        assert_eq!(pool.local_free_len(0).unwrap(), 4);

        // 5th local free overflows the magazine and flushes refill_batch (2) slots to central.
        let central_before = pool.central_free_len();
        let outcome = pool.free(0, handles[4]).unwrap();
        assert_eq!(
            outcome,
            FreeOutcome::LocalOverflowRebalanced {
                flushed_to_central: 2
            }
        );
        assert_eq!(pool.central_free_len(), central_before + 2);
        // 4 - 2 flushed + 1 newly freed = 3 in local magazine.
        assert_eq!(pool.local_free_len(0).unwrap(), 3);
        assert_eq!(pool.core_telemetry(0).unwrap().central_flushes, 1);

        // Explicit rebalance reduces Core 0's local magazine down to 1.
        let moved = pool.rebalance_core_to_central(0, 1).unwrap();
        assert_eq!(moved, 2);
        assert_eq!(pool.local_free_len(0).unwrap(), 1);
        assert!(pool.capacity_summary().accounting_consistent());
    }

    #[test]
    fn test_o1_capability_lookup_cache_and_invalidation() {
        let cfg = PoolConfig {
            num_cores: 3,
            total_slots: 32,
            initial_local_slots: 4,
            magazine_capacity: 8,
            refill_batch: 4,
            remote_inbox_capacity: 8,
            lookup_cache_size: 16,
        };
        let mut pool = PerCoreSlabPool::new(cfg).unwrap();

        let h = pool.alloc(0, sample_payload(555)).unwrap();

        // Core 0's cache was warmed on alloc -> immediate cache hit.
        assert_eq!(pool.lookup(0, h).unwrap().object_id, 555);
        assert_eq!(pool.core_telemetry(0).unwrap().cache_hits, 1);
        assert_eq!(pool.core_telemetry(0).unwrap().cache_misses, 0);

        // Core 1 misses once (populates cache), then hits on subsequent lookups.
        assert_eq!(pool.lookup(1, h).unwrap().object_id, 555);
        assert_eq!(pool.lookup(1, h).unwrap().object_id, 555);
        assert_eq!(pool.lookup(1, h).unwrap().object_id, 555);
        assert_eq!(pool.core_telemetry(1).unwrap().cache_misses, 1);
        assert_eq!(pool.core_telemetry(1).unwrap().cache_hits, 2);
        assert_eq!(pool.core_telemetry(1).unwrap().cache_hit_rate_bps(), 6_666);

        // Revoking on Core 0 invalidates Core 1's cache immediately.
        assert_eq!(pool.revoke(0, h).unwrap(), FreeOutcome::LocalFast);
        assert_eq!(pool.lookup(0, h), Err(SlabError::NotAllocated));
        assert_eq!(pool.lookup(1, h), Err(SlabError::NotAllocated));
        assert!(pool.capacity_summary().accounting_consistent());
    }

    #[test]
    fn test_multi_core_64_cores_capacity_accounting() {
        let cfg = PoolConfig {
            num_cores: 64,
            total_slots: 1024,
            initial_local_slots: 8,
            magazine_capacity: 16,
            refill_batch: 8,
            remote_inbox_capacity: 16,
            lookup_cache_size: 32,
        };
        let mut pool = PerCoreSlabPool::new(cfg).unwrap();
        assert!(pool.capacity_summary().accounting_consistent());

        // Each of the 64 cores allocates 10 capabilities (triggers central refills).
        let mut per_core_handles: Vec<Vec<CapHandle>> = Vec::with_capacity(64);
        for c in 0..64 {
            let mut hs = Vec::with_capacity(10);
            for i in 0..10u64 {
                hs.push(pool.alloc(c, sample_payload((c as u64) * 100 + i)).unwrap());
            }
            per_core_handles.push(hs);
        }
        let s1 = pool.capacity_summary();
        assert_eq!(s1.allocated_slots, 640);
        assert!(s1.accounting_consistent());

        // Half freed locally, half freed remotely by (c + 1) % 64.
        for c in 0..64 {
            for &h in &per_core_handles[c][0..5] {
                pool.free(c, h).unwrap();
            }
            let remote = (c + 1) % 64;
            for &h in &per_core_handles[c][5..10] {
                pool.free(remote, h).unwrap();
            }
        }
        let s2 = pool.capacity_summary();
        assert_eq!(s2.allocated_slots, 0);
        assert_eq!(s2.remote_inbox_slots, 320);
        assert!(s2.accounting_consistent());

        // Drain all 64 cores' remote inboxes.
        let mut total_drained = 0usize;
        for c in 0..64 {
            let rep = pool.drain_remote_frees(c).unwrap();
            total_drained += rep.drained_total;
        }
        assert_eq!(total_drained, 320);

        let s3 = pool.capacity_summary();
        assert_eq!(s3.allocated_slots, 0);
        assert_eq!(s3.remote_inbox_slots, 0);
        assert_eq!(s3.local_free_slots + s3.central_free_slots, 1024);
        assert!(s3.accounting_consistent());
    }

    #[test]
    fn test_out_of_memory_and_remote_fallback_drain() {
        let cfg = PoolConfig {
            num_cores: 2,
            total_slots: 4,
            initial_local_slots: 2,
            magazine_capacity: 4,
            refill_batch: 2,
            remote_inbox_capacity: 4,
            lookup_cache_size: 8,
        };
        let mut pool = PerCoreSlabPool::new(cfg).unwrap();
        assert_eq!(pool.central_free_len(), 0);

        let a0 = pool.alloc(0, sample_payload(1)).unwrap();
        let a1 = pool.alloc(0, sample_payload(2)).unwrap();
        let _b0 = pool.alloc(1, sample_payload(3)).unwrap();
        let _b1 = pool.alloc(1, sample_payload(4)).unwrap();

        // Pool completely exhausted.
        assert_eq!(pool.alloc(0, sample_payload(5)), Err(SlabError::OutOfMemory));

        // Core 1 remotely frees a0 -> queued in Core 0's remote inbox.
        assert_eq!(
            pool.free(1, a0).unwrap(),
            FreeOutcome::RemoteQueued { target_core: 0 }
        );
        assert_eq!(pool.remote_inbox_len(0).unwrap(), 1);

        // Core 0 alloc falls back to draining its own remote inbox and succeeds!
        let a2 = pool.alloc(0, sample_payload(6)).unwrap();
        assert_eq!(a2.slot_id, a0.slot_id);
        assert_eq!(a2.generation, a0.generation + 1);

        // Now truly exhausted again.
        assert_eq!(pool.alloc(0, sample_payload(7)), Err(SlabError::OutOfMemory));
        let _ = pool.free(0, a1).unwrap();
        assert!(pool.capacity_summary().accounting_consistent());
    }

    #[test]
    fn test_invalid_core_slot_and_home_core_mismatch() {
        let cfg = PoolConfig::balanced(2, 16);
        let mut pool = PerCoreSlabPool::new(cfg).unwrap();

        assert_eq!(pool.alloc(2, sample_payload(1)), Err(SlabError::InvalidCore(2)));
        assert_eq!(pool.drain_remote_frees(99), Err(SlabError::InvalidCore(99)));
        assert_eq!(pool.local_free_len(2), Err(SlabError::InvalidCore(2)));

        let bad_slot = CapHandle::new(999, 1, 0);
        assert_eq!(pool.lookup(0, bad_slot), Err(SlabError::InvalidSlot(999)));
        assert_eq!(pool.free(0, bad_slot), Err(SlabError::InvalidSlot(999)));

        // Forged home_core on a live capability handle must be rejected.
        let h = pool.alloc(0, sample_payload(42)).unwrap();
        let forged = CapHandle::new(h.slot_id, h.generation, 1);
        assert_eq!(
            pool.lookup(0, forged),
            Err(SlabError::HomeCoreMismatch {
                expected: 0,
                actual: 1
            })
        );
        assert_eq!(
            pool.free(0, forged),
            Err(SlabError::HomeCoreMismatch {
                expected: 0,
                actual: 1
            })
        );
        // Real handle still intact.
        assert_eq!(pool.lookup(0, h).unwrap().object_id, 42);
    }

    #[test]
    fn test_telemetry_aggregate_and_bps_integer_math() {
        let empty = CoreTelemetry::default();
        assert_eq!(empty.local_alloc_hit_rate_bps(), 0);
        assert_eq!(empty.cache_hit_rate_bps(), 0);
        assert_eq!(empty.central_contention_rate_bps(), 0);

        let cfg = PoolConfig {
            num_cores: 2,
            total_slots: 16,
            initial_local_slots: 2,
            magazine_capacity: 4,
            refill_batch: 2,
            remote_inbox_capacity: 4,
            lookup_cache_size: 8,
        };
        let mut pool = PerCoreSlabPool::new(cfg).unwrap();

        // Core 0: 2 local fast allocs + 1 central refill alloc = 3 allocs (6666 bps local hit rate).
        let h0 = pool.alloc(0, sample_payload(1)).unwrap();
        let h1 = pool.alloc(0, sample_payload(2)).unwrap();
        let h2 = pool.alloc(0, sample_payload(3)).unwrap();
        let _ = pool.free(1, h0).unwrap(); // remote free from core 1
        let _ = pool.free(0, h1).unwrap(); // local fast free on core 0
        let _ = pool.free(0, h2).unwrap(); // local fast free on core 0

        let t0 = pool.core_telemetry(0).unwrap();
        assert_eq!(t0.local_fast_allocs, 2);
        assert_eq!(t0.central_refills, 1);
        assert_eq!(t0.local_alloc_hit_rate_bps(), 6_666);

        let agg = pool.aggregate_telemetry();
        assert_eq!(agg.local_fast_allocs, 2);
        assert_eq!(agg.local_fast_frees, 2);
        assert_eq!(agg.remote_frees_queued, 1);
        assert_eq!(agg.central_refills, 1);
        assert!(pool.capacity_summary().accounting_consistent());
    }
}
