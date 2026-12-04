#![forbid(unsafe_code)]

//! Coalesced IPI TLB Shootdown & PCID/ASID Lazy-Flush Manager.
//!
//! Pure-Rust, `#![no_std]`-compatible, zero-heap, `#![forbid(unsafe_code)]`,
//! pure-integer (`+soft-float` safe) TLB shootdown batcher supporting:
//! - `1..=64` CPU cores tracked via `u64` bitmasks (no shift overflow at 64 cores).
//! - 12-bit x86_64 PCIDs (`0..=4095`) and 16-bit AArch64 ASIDs (`0..=65535`).
//! - Per-core `active_asid`, `CoreState` (`Active | IdleLazy | Offline`), and
//!   per-ASID monotonic `flush_generation: u64`.
//! - Page-aligned virtual address range validation, contiguous/overlapping range
//!   coalescing, and automatic promotion to `ShootdownOp::FullAsidFlush` once
//!   pending pages exceed `full_flush_threshold` (default 32 pages) or the
//!   fixed range table capacity.
//! - Zero-IPI lazy shootdowns for `IdleLazy` cores via deferred stale-generation
//!   tracking, caught up locally on `on_core_wake`.
//! - Ack-barrier tracking and IPI telemetry (`ipis_sent`, `ipis_saved_lazy`,
//!   `ipis_saved_coalesced`).

/// Standard 4 KiB page size in bytes.
pub const PAGE_SIZE: u64 = 4096;

/// Bitmask for sub-page offset bits (`PAGE_SIZE - 1`).
pub const PAGE_MASK: u64 = PAGE_SIZE - 1;

/// Maximum supported CPU core count (`u64` bitmask width).
pub const MAX_CORES: usize = 64;

/// Maximum 12-bit PCID value (x86_64 CR3 PCID).
pub const MAX_PCID: u16 = 0x0FFF;

/// Maximum 16-bit ASID value (AArch64 TTBR ASID).
pub const MAX_ASID: u16 = 0xFFFF;

/// Default page-count threshold above which a batch promotes to `FullAsidFlush`.
pub const DEFAULT_FULL_FLUSH_THRESHOLD: u64 = 32;

/// Maximum number of disjoint pending virtual ranges before promoting to `FullAsidFlush`.
pub const MAX_PENDING_RANGES: usize = 32;

/// Maximum number of distinct ASIDs tracked in the fixed-capacity generation table.
pub const MAX_TRACKED_ASIDS: usize = 128;

/// Hardware address-space identifier width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsidWidth {
    /// 12-bit PCID (`0..=4095`).
    Pcid12,
    /// 16-bit ASID (`0..=65535`).
    Asid16,
}

/// 12-bit PCID or 16-bit ASID identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AsidId(pub u16);

impl AsidId {
    /// Constructs a 16-bit ASID (`0..=65535`).
    #[inline]
    pub const fn new_asid(id: u16) -> Self {
        Self(id)
    }

    /// Constructs a 12-bit PCID, rejecting values above `MAX_PCID` (4095).
    #[inline]
    pub const fn new_pcid(id: u16) -> Result<Self, ShootdownError> {
        if id > MAX_PCID {
            Err(ShootdownError::PcidOutOfRange { id })
        } else {
            Ok(Self(id))
        }
    }

    /// Returns the raw numeric identifier.
    #[inline]
    pub const fn raw(self) -> u16 {
        self.0
    }

    /// Returns `true` if this identifier fits in a 12-bit PCID.
    #[inline]
    pub const fn is_valid_pcid(self) -> bool {
        self.0 <= MAX_PCID
    }
}

/// Execution and TLB residency state of a CPU core.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreState {
    /// Core is actively executing user/kernel code with live TLB entries for `active_asid`.
    Active,
    /// Core is idle (or running kernel-only idle thread) with lazy TLB retention of `active_asid`.
    IdleLazy,
    /// Core is offline; it never receives shootdown IPIs and performs a full flush upon wake.
    Offline,
}

/// A validated, 4 KiB-aligned, overflow-free virtual address range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TlbRange {
    /// 4 KiB-aligned starting virtual address.
    pub start_vaddr: u64,
    /// Non-zero number of 4 KiB pages.
    pub page_count: u64,
}

impl TlbRange {
    /// Empty placeholder range used for fixed-array initialization.
    pub const EMPTY: Self = Self {
        start_vaddr: 0,
        page_count: 0,
    };

    /// Constructs a validated `TlbRange`.
    pub const fn new(start_vaddr: u64, page_count: u64) -> Result<Self, ShootdownError> {
        if page_count == 0 {
            return Err(ShootdownError::ZeroPageCount);
        }
        if (start_vaddr & PAGE_MASK) != 0 {
            return Err(ShootdownError::UnalignedAddress { vaddr: start_vaddr });
        }
        let Some(byte_len) = page_count.checked_mul(PAGE_SIZE) else {
            return Err(ShootdownError::AddressOverflow {
                vaddr: start_vaddr,
                page_count,
            });
        };
        if start_vaddr.checked_add(byte_len).is_none() {
            return Err(ShootdownError::AddressOverflow {
                vaddr: start_vaddr,
                page_count,
            });
        }
        Ok(Self {
            start_vaddr,
            page_count,
        })
    }

    /// Byte length of this range (`page_count * PAGE_SIZE`).
    #[inline]
    pub const fn byte_len(self) -> u64 {
        self.page_count * PAGE_SIZE
    }

    /// Exclusive ending virtual address (`start_vaddr + page_count * PAGE_SIZE`).
    #[inline]
    pub const fn end_vaddr(self) -> u64 {
        self.start_vaddr + self.byte_len()
    }
}

/// TLB invalidation operation emitted by a committed shootdown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShootdownOp {
    /// Fine-grained invalidation of a minimal sorted set of disjoint virtual ranges.
    Ranges {
        /// Valid entries live in `ranges[..count]`, sorted by `start_vaddr`.
        ranges: [TlbRange; MAX_PENDING_RANGES],
        /// Number of valid coalesced ranges.
        count: usize,
        /// Total unique 4 KiB pages covered across `ranges[..count]`.
        total_pages: u64,
    },
    /// Full flush of all TLB entries tagged with the target ASID/PCID.
    FullAsidFlush,
}

/// Local TLB flush action required when a core wakes up via `on_core_wake`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalFlushAction {
    /// No local TLB flush is required.
    None,
    /// Flush only entries tagged with the specified ASID/PCID.
    FlushAsid(AsidId),
    /// Flush the entire local TLB across all ASIDs/PCIDs.
    FlushAll,
}

/// Result of acknowledging a shootdown IPI on a target core.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AckStatus {
    /// Additional cores have yet to acknowledge the shootdown barrier.
    Pending {
        /// Bitmask of cores still outstanding.
        remaining_mask: u64,
    },
    /// All targeted active cores have acknowledged; the shootdown barrier is complete.
    BarrierComplete,
}

/// Descriptor returned by `TlbShootdownBatcher::commit_shootdown`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommittedShootdown {
    /// Target ASID/PCID whose mappings were invalidated.
    pub asid: AsidId,
    /// New monotonic flush generation for `asid`.
    pub generation: u64,
    /// Core that initiated and committed the shootdown.
    pub initiator_core: u8,
    /// Resulting coalesced range list or promoted full-ASID flush.
    pub op: ShootdownOp,
    /// Exact bitmask of active cores (excluding initiator) that must receive an IPI.
    pub target_ipi_mask: u64,
    /// Bitmask of `IdleLazy` cores marked with a deferred stale-generation bit (zero IPI sent).
    pub lazy_deferred_mask: u64,
    /// Bitmask of `Offline` cores skipped with zero IPI sent.
    pub skipped_offline_mask: u64,
    /// Number of `queue_page_invalidate` requests coalesced into this commit.
    pub coalesced_requests: u64,
}

/// Cumulative IPI and lazy-flush telemetry counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ShootdownTelemetry {
    /// Total shootdown IPIs sent to `Active` target cores.
    pub ipis_sent: u64,
    /// Total IPIs avoided because target cores were in `IdleLazy` state.
    pub ipis_saved_lazy: u64,
    /// Total IPIs avoided by coalescing multiple page invalidations into one commit.
    pub ipis_saved_coalesced: u64,
    /// Total committed shootdowns.
    pub commits_total: u64,
    /// Total commits promoted to `ShootdownOp::FullAsidFlush`.
    pub full_asid_promotions: u64,
    /// Total per-core shootdown acknowledgements processed.
    pub acks_received: u64,
    /// Total non-empty IPI barriers completed.
    pub barriers_completed: u64,
    /// Total local lazy flushes executed upon `on_core_wake`.
    pub lazy_flushes_executed: u64,
}

/// Errors returned by `TlbShootdownBatcher` operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShootdownError {
    /// Core count must be in `1..=64`.
    InvalidCoreCount { core_count: u8 },
    /// Full-flush threshold must be at least 1 page.
    InvalidThreshold,
    /// Core index is out of bounds (`>= core_count`).
    InvalidCoreId { core_id: u8, core_count: u8 },
    /// Identifier exceeds 12-bit PCID maximum (`4095`).
    PcidOutOfRange { id: u16 },
    /// `page_count` must be non-zero.
    ZeroPageCount,
    /// Virtual address is not 4 KiB-aligned.
    UnalignedAddress { vaddr: u64 },
    /// `vaddr + page_count * 4096` overflows `u64`.
    AddressOverflow { vaddr: u64, page_count: u64 },
    /// Attempted to queue an invalidation for a different ASID while a batch is pending.
    AsidMismatch { pending: AsidId, requested: AsidId },
    /// Attempted to commit when no invalidations are queued.
    EmptyBatch,
    /// Previous shootdown IPI barrier still has unacknowledged cores.
    ShootdownInFlight { pending_ack_mask: u64 },
    /// Received an ack from a core not present in `pending_ack_mask`.
    UnexpectedAck { core_id: u8 },
    /// Fixed-capacity ASID generation table is full.
    AsidTableFull,
    /// Monotonic flush generation overflowed `u64::MAX`.
    GenerationOverflow,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CoreTlbSlot {
    active_asid: Option<AsidId>,
    core_state: CoreState,
    seen_generation: u64,
    stale_asid: Option<AsidId>,
}

impl CoreTlbSlot {
    const fn new_offline() -> Self {
        Self {
            active_asid: None,
            core_state: CoreState::Offline,
            seen_generation: 0,
            stale_asid: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AsidGenEntry {
    in_use: bool,
    asid: AsidId,
    flush_generation: u64,
}

impl AsidGenEntry {
    const EMPTY: Self = Self {
        in_use: false,
        asid: AsidId(0),
        flush_generation: 0,
    };
}

/// Coalesced IPI TLB Shootdown & PCID/ASID Lazy-Flush Manager.
#[derive(Debug, Clone)]
pub struct TlbShootdownBatcher {
    core_count: u8,
    asid_width: AsidWidth,
    full_flush_threshold: u64,

    cores: [CoreTlbSlot; MAX_CORES],
    asid_gens: [AsidGenEntry; MAX_TRACKED_ASIDS],

    /// Bitmask of `IdleLazy` cores with a deferred stale ASID generation.
    deferred_stale_mask: u64,
    /// Bitmask of cores that require a full TLB flush upon wake.
    deferred_flush_all_mask: u64,

    // Pending batch state
    pending_asid: Option<AsidId>,
    pending_ranges: [TlbRange; MAX_PENDING_RANGES],
    pending_range_count: usize,
    pending_total_pages: u64,
    pending_full_flush: bool,
    pending_request_count: u64,

    // Active IPI ack barrier state
    pending_ack_mask: u64,
    in_flight_asid: Option<AsidId>,
    in_flight_generation: u64,

    telemetry: ShootdownTelemetry,
}

impl TlbShootdownBatcher {
    /// Creates a new `TlbShootdownBatcher` with explicit core count, full-flush threshold,
    /// and ASID/PCID width. All cores start in `CoreState::Offline`.
    pub const fn new(
        core_count: u8,
        full_flush_threshold: u64,
        asid_width: AsidWidth,
    ) -> Result<Self, ShootdownError> {
        if core_count == 0 || (core_count as usize) > MAX_CORES {
            return Err(ShootdownError::InvalidCoreCount { core_count });
        }
        if full_flush_threshold == 0 {
            return Err(ShootdownError::InvalidThreshold);
        }
        Ok(Self {
            core_count,
            asid_width,
            full_flush_threshold,
            cores: [CoreTlbSlot::new_offline(); MAX_CORES],
            asid_gens: [AsidGenEntry::EMPTY; MAX_TRACKED_ASIDS],
            deferred_stale_mask: 0,
            deferred_flush_all_mask: 0,
            pending_asid: None,
            pending_ranges: [TlbRange::EMPTY; MAX_PENDING_RANGES],
            pending_range_count: 0,
            pending_total_pages: 0,
            pending_full_flush: false,
            pending_request_count: 0,
            pending_ack_mask: 0,
            in_flight_asid: None,
            in_flight_generation: 0,
            telemetry: ShootdownTelemetry {
                ipis_sent: 0,
                ipis_saved_lazy: 0,
                ipis_saved_coalesced: 0,
                commits_total: 0,
                full_asid_promotions: 0,
                acks_received: 0,
                barriers_completed: 0,
                lazy_flushes_executed: 0,
            },
        })
    }

    /// Creates a new batcher with `DEFAULT_FULL_FLUSH_THRESHOLD` (32 pages) and 16-bit ASIDs.
    pub const fn with_defaults(core_count: u8) -> Result<Self, ShootdownError> {
        Self::new(core_count, DEFAULT_FULL_FLUSH_THRESHOLD, AsidWidth::Asid16)
    }

    /// Returns the configured core count (`1..=64`).
    #[inline]
    pub const fn core_count(&self) -> u8 {
        self.core_count
    }

    /// Returns a bitmask with bits `0..core_count` set (safe when `core_count == 64`).
    #[inline]
    pub const fn core_mask_all(&self) -> u64 {
        if self.core_count == 64 {
            u64::MAX
        } else {
            (1u64 << self.core_count) - 1
        }
    }

    /// Returns the configured ASID/PCID width.
    #[inline]
    pub const fn asid_width(&self) -> AsidWidth {
        self.asid_width
    }

    /// Returns the page threshold above which batches promote to `FullAsidFlush`.
    #[inline]
    pub const fn full_flush_threshold(&self) -> u64 {
        self.full_flush_threshold
    }

    /// Returns the bitmask of `IdleLazy` cores with a deferred stale-generation bit set.
    #[inline]
    pub const fn deferred_stale_mask(&self) -> u64 {
        self.deferred_stale_mask
    }

    /// Returns the bitmask of active cores still owed an `ack_shootdown`.
    #[inline]
    pub const fn pending_ack_mask(&self) -> u64 {
        self.pending_ack_mask
    }

    /// Returns `true` when no shootdown IPI acknowledgements are outstanding.
    #[inline]
    pub const fn is_barrier_complete(&self) -> bool {
        self.pending_ack_mask == 0
    }

    /// Returns a snapshot of cumulative IPI and lazy-flush telemetry.
    #[inline]
    pub const fn telemetry(&self) -> ShootdownTelemetry {
        self.telemetry
    }

    /// Returns the current `CoreState` of `core_id`.
    pub fn core_state(&self, core_id: u8) -> Result<CoreState, ShootdownError> {
        self.validate_core(core_id)?;
        Ok(self.cores[core_id as usize].core_state)
    }

    /// Returns the currently loaded `active_asid` of `core_id`, if any.
    pub fn core_active_asid(&self, core_id: u8) -> Result<Option<AsidId>, ShootdownError> {
        self.validate_core(core_id)?;
        Ok(self.cores[core_id as usize].active_asid)
    }

    /// Returns the current monotonic `flush_generation` for `asid` (0 if never flushed).
    pub fn flush_generation(&self, asid: AsidId) -> u64 {
        let mut idx = 0;
        while idx < MAX_TRACKED_ASIDS {
            let entry = self.asid_gens[idx];
            if entry.in_use && entry.asid == asid {
                return entry.flush_generation;
            }
            idx += 1;
        }
        0
    }

    /// Sets the state and active ASID of a core.
    ///
    /// - Transitioning to `CoreState::Offline` clears deferred stale bits for that core.
    /// - Transitioning to `CoreState::Active` with an ASID synchronizes `seen_generation`
    ///   to that ASID's current `flush_generation`.
    /// - Transitioning `Active -> IdleLazy` with the same ASID preserves `seen_generation`.
    pub fn set_core_state(
        &mut self,
        core_id: u8,
        state: CoreState,
        active_asid: Option<AsidId>,
    ) -> Result<(), ShootdownError> {
        self.validate_core(core_id)?;
        if let Some(asid) = active_asid {
            self.validate_asid(asid)?;
        }

        let bit = 1u64 << core_id;
        let prev = self.cores[core_id as usize];
        let asid_gen = match active_asid {
            Some(asid) => self.flush_generation(asid),
            None => 0,
        };

        let slot = &mut self.cores[core_id as usize];
        match state {
            CoreState::Offline => {
                slot.core_state = CoreState::Offline;
                slot.active_asid = active_asid;
                slot.seen_generation = 0;
                slot.stale_asid = None;
                self.deferred_stale_mask &= !bit;
                self.deferred_flush_all_mask &= !bit;
            }
            CoreState::Active => {
                slot.core_state = CoreState::Active;
                slot.active_asid = active_asid;
                slot.seen_generation = asid_gen;
                slot.stale_asid = None;
                self.deferred_stale_mask &= !bit;
                self.deferred_flush_all_mask &= !bit;
            }
            CoreState::IdleLazy => {
                slot.core_state = CoreState::IdleLazy;
                if prev.active_asid == active_asid && prev.core_state != CoreState::Offline {
                    // Preserve existing seen_generation across Active -> IdleLazy.
                } else {
                    slot.active_asid = active_asid;
                    slot.seen_generation = asid_gen;
                    slot.stale_asid = None;
                    self.deferred_stale_mask &= !bit;
                    self.deferred_flush_all_mask &= !bit;
                }
            }
        }
        Ok(())
    }

    /// Convenience helper: transitions `core_id` to `CoreState::IdleLazy`, retaining its
    /// current `active_asid` and `seen_generation`.
    pub fn enter_idle_lazy(&mut self, core_id: u8) -> Result<(), ShootdownError> {
        self.validate_core(core_id)?;
        let asid = self.cores[core_id as usize].active_asid;
        self.set_core_state(core_id, CoreState::IdleLazy, asid)
    }

    /// Convenience helper: transitions `core_id` to `CoreState::Offline`.
    pub fn set_core_offline(&mut self, core_id: u8) -> Result<(), ShootdownError> {
        self.validate_core(core_id)?;
        let asid = self.cores[core_id as usize].active_asid;
        self.set_core_state(core_id, CoreState::Offline, asid)
    }

    /// Queues a 4 KiB-aligned virtual address range for invalidation on `asid`.
    ///
    /// - Validates 4 KiB alignment, non-zero `page_count`, overflow-free range, and
    ///   ASID/PCID width bounds.
    /// - Coalesces contiguous and overlapping virtual address ranges into a minimal
    ///   sorted set of disjoint `TlbRange`s.
    /// - Automatically promotes the batch to `ShootdownOp::FullAsidFlush` once total
    ///   pending pages exceed `full_flush_threshold` or disjoint ranges exceed
    ///   `MAX_PENDING_RANGES`.
    pub fn queue_page_invalidate(
        &mut self,
        asid: AsidId,
        vaddr: u64,
        page_count: u64,
    ) -> Result<(), ShootdownError> {
        self.validate_asid(asid)?;
        let new_range = TlbRange::new(vaddr, page_count)?;

        if let Some(pending) = self.pending_asid {
            if pending != asid {
                return Err(ShootdownError::AsidMismatch {
                    pending,
                    requested: asid,
                });
            }
        } else {
            self.pending_asid = Some(asid);
        }

        self.pending_request_count = self.pending_request_count.saturating_add(1);

        if self.pending_full_flush {
            return Ok(());
        }

        self.insert_and_coalesce(new_range);
        Ok(())
    }

    /// Commits the pending shootdown batch from `initiator_core`.
    ///
    /// - Advances `flush_generation` for the batch's `asid`.
    /// - Computes `target_ipi_mask` as the exact set of `Active` cores currently
    ///   running `asid`, excluding `initiator_core`.
    /// - Marks `IdleLazy` cores retaining `asid` with a deferred stale-generation bit
    ///   so they flush lazily on `on_core_wake` with **zero IPI sent**.
    /// - Skips `Offline` cores with zero IPI sent.
    /// - Updates `ipis_sent`, `ipis_saved_lazy`, `ipis_saved_coalesced`, and arms the
    ///   `pending_ack_mask` barrier.
    pub fn commit_shootdown(
        &mut self,
        initiator_core: u8,
    ) -> Result<CommittedShootdown, ShootdownError> {
        self.validate_core(initiator_core)?;
        if self.pending_ack_mask != 0 {
            return Err(ShootdownError::ShootdownInFlight {
                pending_ack_mask: self.pending_ack_mask,
            });
        }
        let Some(asid) = self.pending_asid else {
            return Err(ShootdownError::EmptyBatch);
        };

        let new_gen = self.bump_flush_generation(asid)?;

        // Initiator core performs its own local invalidation synchronously.
        let init_slot = &mut self.cores[initiator_core as usize];
        if init_slot.active_asid == Some(asid) && init_slot.core_state == CoreState::Active {
            init_slot.seen_generation = new_gen;
        }

        let mut target_ipi_mask: u64 = 0;
        let mut lazy_deferred_mask: u64 = 0;
        let mut skipped_offline_mask: u64 = 0;

        let mut core_id: u8 = 0;
        while core_id < self.core_count {
            if core_id != initiator_core {
                let bit = 1u64 << core_id;
                let slot = &mut self.cores[core_id as usize];
                match slot.core_state {
                    CoreState::Active => {
                        if slot.active_asid == Some(asid) {
                            target_ipi_mask |= bit;
                        }
                    }
                    CoreState::IdleLazy => {
                        if slot.active_asid == Some(asid) {
                            lazy_deferred_mask |= bit;
                            self.deferred_stale_mask |= bit;
                            match slot.stale_asid {
                                None => slot.stale_asid = Some(asid),
                                Some(prev_stale) if prev_stale == asid => {}
                                Some(_) => {
                                    // Multiple distinct ASIDs stale on this idle core -> full flush on wake.
                                    self.deferred_flush_all_mask |= bit;
                                }
                            }
                        }
                    }
                    CoreState::Offline => {
                        skipped_offline_mask |= bit;
                    }
                }
            }
            core_id += 1;
        }

        let op = if self.pending_full_flush {
            self.telemetry.full_asid_promotions =
                self.telemetry.full_asid_promotions.saturating_add(1);
            ShootdownOp::FullAsidFlush
        } else {
            ShootdownOp::Ranges {
                ranges: self.pending_ranges,
                count: self.pending_range_count,
                total_pages: self.pending_total_pages,
            }
        };

        let coalesced_requests = self.pending_request_count;
        let active_targets = target_ipi_mask.count_ones() as u64;
        let lazy_targets = lazy_deferred_mask.count_ones() as u64;

        self.telemetry.ipis_sent = self.telemetry.ipis_sent.saturating_add(active_targets);
        self.telemetry.ipis_saved_lazy = self
            .telemetry
            .ipis_saved_lazy
            .saturating_add(lazy_targets);
        self.telemetry.ipis_saved_coalesced = self.telemetry.ipis_saved_coalesced.saturating_add(
            coalesced_requests
                .saturating_sub(1)
                .saturating_mul(active_targets),
        );
        self.telemetry.commits_total = self.telemetry.commits_total.saturating_add(1);

        // Arm the ack barrier if any active remote cores were targeted.
        self.pending_ack_mask = target_ipi_mask;
        if target_ipi_mask != 0 {
            self.in_flight_asid = Some(asid);
            self.in_flight_generation = new_gen;
        } else {
            self.in_flight_asid = None;
            self.in_flight_generation = 0;
        }

        // Reset pending batch state.
        self.pending_asid = None;
        self.pending_range_count = 0;
        self.pending_total_pages = 0;
        self.pending_full_flush = false;
        self.pending_request_count = 0;

        Ok(CommittedShootdown {
            asid,
            generation: new_gen,
            initiator_core,
            op,
            target_ipi_mask,
            lazy_deferred_mask,
            skipped_offline_mask,
            coalesced_requests,
        })
    }

    /// Records a remote core's acknowledgement of the in-flight shootdown IPI barrier.
    pub fn ack_shootdown(&mut self, core_id: u8) -> Result<AckStatus, ShootdownError> {
        self.validate_core(core_id)?;
        let bit = 1u64 << core_id;
        if (self.pending_ack_mask & bit) == 0 {
            return Err(ShootdownError::UnexpectedAck { core_id });
        }

        self.pending_ack_mask &= !bit;
        self.telemetry.acks_received = self.telemetry.acks_received.saturating_add(1);

        let slot = &mut self.cores[core_id as usize];
        if slot.active_asid == self.in_flight_asid {
            slot.seen_generation = self.in_flight_generation;
        }

        if self.pending_ack_mask == 0 {
            self.in_flight_asid = None;
            self.in_flight_generation = 0;
            self.telemetry.barriers_completed =
                self.telemetry.barriers_completed.saturating_add(1);
            Ok(AckStatus::BarrierComplete)
        } else {
            Ok(AckStatus::Pending {
                remaining_mask: self.pending_ack_mask,
            })
        }
    }

    /// Transitions a waking core (`IdleLazy` or `Offline`) back to `Active` on `target_asid`,
    /// checking any deferred stale generation and returning the exact `LocalFlushAction`
    /// the core must execute locally before resuming user execution.
    pub fn on_core_wake(
        &mut self,
        core_id: u8,
        target_asid: AsidId,
    ) -> Result<LocalFlushAction, ShootdownError> {
        self.validate_core(core_id)?;
        self.validate_asid(target_asid)?;

        let bit = 1u64 << core_id;
        let target_gen = self.flush_generation(target_asid);
        let slot = self.cores[core_id as usize];

        let was_offline = slot.core_state == CoreState::Offline;
        let was_deferred_all = (self.deferred_flush_all_mask & bit) != 0;
        let was_deferred_stale = (self.deferred_stale_mask & bit) != 0;

        let action = if was_offline || was_deferred_all {
            LocalFlushAction::FlushAll
        } else if was_deferred_stale {
            match slot.stale_asid {
                Some(stale) if stale == target_asid => LocalFlushAction::FlushAsid(target_asid),
                Some(stale) => {
                    // Waking into a different ASID while `stale` still has invalidated entries.
                    // If `target_asid` has also been flushed previously, conservatively flush all
                    // to guarantee no stale PCID/ASID-tagged entries remain for either ASID.
                    if target_gen > 0 {
                        LocalFlushAction::FlushAll
                    } else {
                        LocalFlushAction::FlushAsid(stale)
                    }
                }
                None => LocalFlushAction::FlushAll,
            }
        } else if slot.active_asid == Some(target_asid) && target_gen > slot.seen_generation {
            LocalFlushAction::FlushAsid(target_asid)
        } else {
            LocalFlushAction::None
        };

        self.deferred_stale_mask &= !bit;
        self.deferred_flush_all_mask &= !bit;

        let slot_mut = &mut self.cores[core_id as usize];
        slot_mut.core_state = CoreState::Active;
        slot_mut.active_asid = Some(target_asid);
        slot_mut.seen_generation = target_gen;
        slot_mut.stale_asid = None;

        if action != LocalFlushAction::None && (was_deferred_stale || was_deferred_all) {
            self.telemetry.lazy_flushes_executed =
                self.telemetry.lazy_flushes_executed.saturating_add(1);
        }

        Ok(action)
    }

    #[inline]
    fn validate_core(&self, core_id: u8) -> Result<(), ShootdownError> {
        if core_id >= self.core_count {
            Err(ShootdownError::InvalidCoreId {
                core_id,
                core_count: self.core_count,
            })
        } else {
            Ok(())
        }
    }

    #[inline]
    fn validate_asid(&self, asid: AsidId) -> Result<(), ShootdownError> {
        if matches!(self.asid_width, AsidWidth::Pcid12) && !asid.is_valid_pcid() {
            Err(ShootdownError::PcidOutOfRange { id: asid.0 })
        } else {
            Ok(())
        }
    }

    fn bump_flush_generation(&mut self, asid: AsidId) -> Result<u64, ShootdownError> {
        let mut free_slot: Option<usize> = None;
        let mut idx = 0;
        while idx < MAX_TRACKED_ASIDS {
            let entry = &mut self.asid_gens[idx];
            if entry.in_use {
                if entry.asid == asid {
                    let next = entry
                        .flush_generation
                        .checked_add(1)
                        .ok_or(ShootdownError::GenerationOverflow)?;
                    entry.flush_generation = next;
                    return Ok(next);
                }
            } else if free_slot.is_none() {
                free_slot = Some(idx);
            }
            idx += 1;
        }

        let Some(slot_idx) = free_slot else {
            return Err(ShootdownError::AsidTableFull);
        };
        self.asid_gens[slot_idx] = AsidGenEntry {
            in_use: true,
            asid,
            flush_generation: 1,
        };
        Ok(1)
    }

    fn insert_and_coalesce(&mut self, new_range: TlbRange) {
        let mut merged_start = new_range.start_vaddr;
        let mut merged_end = new_range.end_vaddr();

        let mut next_ranges = [TlbRange::EMPTY; MAX_PENDING_RANGES];
        let mut next_count: usize = 0;
        let mut inserted = false;

        let mut idx = 0;
        while idx < self.pending_range_count {
            let cur = self.pending_ranges[idx];
            let cur_start = cur.start_vaddr;
            let cur_end = cur.end_vaddr();

            if cur_end < merged_start {
                // Strictly before and non-adjacent.
                if next_count >= MAX_PENDING_RANGES {
                    self.promote_to_full_flush();
                    return;
                }
                next_ranges[next_count] = cur;
                next_count += 1;
            } else if merged_end < cur_start {
                // Strictly after and non-adjacent: emit merged range first if not yet inserted.
                if !inserted {
                    if next_count >= MAX_PENDING_RANGES {
                        self.promote_to_full_flush();
                        return;
                    }
                    next_ranges[next_count] = TlbRange {
                        start_vaddr: merged_start,
                        page_count: (merged_end - merged_start) / PAGE_SIZE,
                    };
                    next_count += 1;
                    inserted = true;
                }
                if next_count >= MAX_PENDING_RANGES {
                    self.promote_to_full_flush();
                    return;
                }
                next_ranges[next_count] = cur;
                next_count += 1;
            } else {
                // Overlapping or adjacent: expand merged interval.
                if cur_start < merged_start {
                    merged_start = cur_start;
                }
                if cur_end > merged_end {
                    merged_end = cur_end;
                }
            }
            idx += 1;
        }

        if !inserted {
            if next_count >= MAX_PENDING_RANGES {
                self.promote_to_full_flush();
                return;
            }
            next_ranges[next_count] = TlbRange {
                start_vaddr: merged_start,
                page_count: (merged_end - merged_start) / PAGE_SIZE,
            };
            next_count += 1;
        }

        let mut total_pages: u64 = 0;
        let mut k = 0;
        while k < next_count {
            total_pages = total_pages.saturating_add(next_ranges[k].page_count);
            k += 1;
        }

        if total_pages > self.full_flush_threshold {
            self.promote_to_full_flush();
            return;
        }

        self.pending_ranges = next_ranges;
        self.pending_range_count = next_count;
        self.pending_total_pages = total_pages;
    }

    fn promote_to_full_flush(&mut self) {
        self.pending_full_flush = true;
        self.pending_range_count = 0;
        self.pending_total_pages = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_adjacent_and_overlapping_range_coalescing() {
        let mut batcher = TlbShootdownBatcher::with_defaults(4).unwrap();
        let asid = AsidId::new_asid(42);
        batcher
            .set_core_state(0, CoreState::Active, Some(asid))
            .unwrap();
        batcher
            .set_core_state(1, CoreState::Active, Some(asid))
            .unwrap();

        // Queue adjacent, reverse-order, overlapping, and disjoint ranges.
        batcher.queue_page_invalidate(asid, 0x2000, 2).unwrap(); // [0x2000, 0x4000)
        batcher.queue_page_invalidate(asid, 0x4000, 1).unwrap(); // adjacent -> [0x2000, 0x5000)
        batcher.queue_page_invalidate(asid, 0x1000, 1).unwrap(); // prepend -> [0x1000, 0x5000)
        batcher.queue_page_invalidate(asid, 0x10000, 2).unwrap(); // disjoint [0x10000, 0x12000)
        batcher.queue_page_invalidate(asid, 0x3000, 4).unwrap(); // overlaps -> [0x1000, 0x7000)

        let committed = batcher.commit_shootdown(0).unwrap();
        assert_eq!(committed.asid, asid);
        assert_eq!(committed.generation, 1);
        assert_eq!(committed.coalesced_requests, 5);
        assert_eq!(committed.target_ipi_mask, 1u64 << 1);

        match committed.op {
            ShootdownOp::Ranges {
                ranges,
                count,
                total_pages,
            } => {
                assert_eq!(count, 2);
                assert_eq!(total_pages, 8);
                assert_eq!(
                    ranges[0],
                    TlbRange {
                        start_vaddr: 0x1000,
                        page_count: 6
                    }
                );
                assert_eq!(
                    ranges[1],
                    TlbRange {
                        start_vaddr: 0x10000,
                        page_count: 2
                    }
                );
            }
            ShootdownOp::FullAsidFlush => panic!("expected coalesced ranges, got FullAsidFlush"),
        }
    }

    #[test]
    fn test_full_asid_promotion_above_threshold() {
        let mut batcher = TlbShootdownBatcher::new(4, 32, AsidWidth::Asid16).unwrap();
        let asid = AsidId::new_asid(10);
        batcher
            .set_core_state(0, CoreState::Active, Some(asid))
            .unwrap();
        batcher
            .set_core_state(1, CoreState::Active, Some(asid))
            .unwrap();

        // Exactly at threshold (32 pages) stays fine-grained Ranges.
        batcher.queue_page_invalidate(asid, 0x10_0000, 32).unwrap();
        let c1 = batcher.commit_shootdown(0).unwrap();
        assert!(matches!(
            c1.op,
            ShootdownOp::Ranges {
                count: 1,
                total_pages: 32,
                ..
            }
        ));
        assert_eq!(batcher.ack_shootdown(1).unwrap(), AckStatus::BarrierComplete);

        // Exceeding threshold (32 + 1 = 33 pages) promotes to FullAsidFlush.
        batcher.queue_page_invalidate(asid, 0x20_0000, 20).unwrap();
        batcher.queue_page_invalidate(asid, 0x30_0000, 13).unwrap();
        // Additional queues after promotion stay FullAsidFlush and count as coalesced.
        batcher.queue_page_invalidate(asid, 0x40_0000, 1).unwrap();

        let c2 = batcher.commit_shootdown(0).unwrap();
        assert_eq!(c2.op, ShootdownOp::FullAsidFlush);
        assert_eq!(c2.coalesced_requests, 3);
        assert_eq!(batcher.telemetry().full_asid_promotions, 1);
    }

    #[test]
    fn test_full_asid_promotion_on_range_capacity_overflow() {
        let mut batcher = TlbShootdownBatcher::new(2, 256, AsidWidth::Asid16).unwrap();
        let asid = AsidId::new_asid(3);
        batcher
            .set_core_state(0, CoreState::Active, Some(asid))
            .unwrap();

        // Insert MAX_PENDING_RANGES + 1 disjoint 1-page ranges (separated by 2 pages).
        for i in 0..=(MAX_PENDING_RANGES as u64) {
            batcher
                .queue_page_invalidate(asid, 0x1000 + i * (2 * PAGE_SIZE), 1)
                .unwrap();
        }
        let committed = batcher.commit_shootdown(0).unwrap();
        assert_eq!(committed.op, ShootdownOp::FullAsidFlush);
        assert_eq!(committed.coalesced_requests, (MAX_PENDING_RANGES + 1) as u64);
    }

    #[test]
    fn test_lazy_flush_zero_ipi_on_idle_cores() {
        let mut batcher = TlbShootdownBatcher::with_defaults(8).unwrap();
        let target_asid = AsidId::new_asid(7);
        let other_asid = AsidId::new_asid(9);

        batcher
            .set_core_state(0, CoreState::Active, Some(target_asid))
            .unwrap();
        batcher
            .set_core_state(1, CoreState::Active, Some(target_asid))
            .unwrap();
        batcher
            .set_core_state(2, CoreState::Active, Some(target_asid))
            .unwrap();
        batcher
            .set_core_state(3, CoreState::Active, Some(target_asid))
            .unwrap();
        batcher.enter_idle_lazy(3).unwrap();
        batcher
            .set_core_state(4, CoreState::IdleLazy, Some(target_asid))
            .unwrap();
        batcher
            .set_core_state(5, CoreState::IdleLazy, Some(target_asid))
            .unwrap();
        batcher
            .set_core_state(6, CoreState::Active, Some(other_asid))
            .unwrap();
        // Core 7 remains Offline.

        batcher
            .queue_page_invalidate(target_asid, 0x8000, 4)
            .unwrap();
        let committed = batcher.commit_shootdown(0).unwrap();

        // Only Active cores running target_asid (excluding initiator 0) receive IPIs.
        assert_eq!(committed.target_ipi_mask, (1u64 << 1) | (1u64 << 2));
        // IdleLazy cores running target_asid get deferred stale bits and ZERO IPIs.
        assert_eq!(
            committed.lazy_deferred_mask,
            (1u64 << 3) | (1u64 << 4) | (1u64 << 5)
        );
        assert_eq!(batcher.deferred_stale_mask(), committed.lazy_deferred_mask);
        assert_eq!(committed.skipped_offline_mask, 1u64 << 7);

        let stats = batcher.telemetry();
        assert_eq!(stats.ipis_sent, 2);
        assert_eq!(stats.ipis_saved_lazy, 3);
    }

    #[test]
    fn test_offline_core_skipping_and_wake_flush_all() {
        let mut batcher = TlbShootdownBatcher::with_defaults(4).unwrap();
        let asid = AsidId::new_asid(55);

        batcher
            .set_core_state(0, CoreState::Active, Some(asid))
            .unwrap();
        batcher
            .set_core_state(1, CoreState::Active, Some(asid))
            .unwrap();
        batcher.set_core_offline(1).unwrap();
        // Cores 2 and 3 start Offline.

        batcher.queue_page_invalidate(asid, 0x4000, 1).unwrap();
        let committed = batcher.commit_shootdown(0).unwrap();

        assert_eq!(committed.target_ipi_mask, 0);
        assert_eq!(committed.lazy_deferred_mask, 0);
        assert_eq!(
            committed.skipped_offline_mask,
            (1u64 << 1) | (1u64 << 2) | (1u64 << 3)
        );
        assert!(batcher.is_barrier_complete());

        // Waking an offline core always emits FlushAll.
        assert_eq!(
            batcher.on_core_wake(1, asid).unwrap(),
            LocalFlushAction::FlushAll
        );
        assert_eq!(batcher.core_state(1).unwrap(), CoreState::Active);
        assert_eq!(batcher.core_active_asid(1).unwrap(), Some(asid));
    }

    #[test]
    fn test_wakeup_stale_generation_catchup_same_asid() {
        let mut batcher = TlbShootdownBatcher::with_defaults(4).unwrap();
        let asid = AsidId::new_asid(12);

        batcher
            .set_core_state(0, CoreState::Active, Some(asid))
            .unwrap();
        batcher
            .set_core_state(1, CoreState::Active, Some(asid))
            .unwrap();
        batcher.enter_idle_lazy(1).unwrap();

        // Shootdown while core 1 is IdleLazy.
        batcher.queue_page_invalidate(asid, 0x1000, 2).unwrap();
        let committed = batcher.commit_shootdown(0).unwrap();
        assert_eq!(committed.target_ipi_mask, 0);
        assert_eq!(committed.lazy_deferred_mask, 1u64 << 1);

        // Waking core 1 into the same ASID requires FlushAsid(asid).
        assert_eq!(
            batcher.on_core_wake(1, asid).unwrap(),
            LocalFlushAction::FlushAsid(asid)
        );
        assert_eq!(batcher.deferred_stale_mask(), 0);
        assert_eq!(batcher.telemetry().lazy_flushes_executed, 1);

        // Go idle again with NO shootdown -> wake requires no flush.
        batcher.enter_idle_lazy(1).unwrap();
        assert_eq!(
            batcher.on_core_wake(1, asid).unwrap(),
            LocalFlushAction::None
        );
        assert_eq!(batcher.telemetry().lazy_flushes_executed, 1);
    }

    #[test]
    fn test_wakeup_different_asid_fresh_vs_stale() {
        let mut batcher = TlbShootdownBatcher::with_defaults(4).unwrap();
        let asid_a = AsidId::new_asid(1);
        let asid_b = AsidId::new_asid(2);
        let asid_c = AsidId::new_asid(3);

        batcher
            .set_core_state(0, CoreState::Active, Some(asid_a))
            .unwrap();
        batcher
            .set_core_state(1, CoreState::IdleLazy, Some(asid_a))
            .unwrap();
        batcher
            .set_core_state(2, CoreState::IdleLazy, Some(asid_a))
            .unwrap();

        // Invalidate asid_a -> cores 1 and 2 become deferred stale for asid_a.
        batcher.queue_page_invalidate(asid_a, 0x1000, 1).unwrap();
        batcher.commit_shootdown(0).unwrap();

        // Core 1 wakes into fresh asid_b (flush_generation == 0): only FlushAsid(asid_a) needed.
        assert_eq!(
            batcher.on_core_wake(1, asid_b).unwrap(),
            LocalFlushAction::FlushAsid(asid_a)
        );

        // Invalidate asid_c so asid_c has flush_generation == 1.
        batcher.queue_page_invalidate(asid_c, 0x2000, 1).unwrap();
        batcher.commit_shootdown(0).unwrap();

        // Core 2 (stale for asid_a) wakes into asid_c (also previously flushed): FlushAll.
        assert_eq!(
            batcher.on_core_wake(2, asid_c).unwrap(),
            LocalFlushAction::FlushAll
        );
    }

    #[test]
    fn test_ack_barrier_completion_and_inflight_guard() {
        let mut batcher = TlbShootdownBatcher::with_defaults(4).unwrap();
        let asid = AsidId::new_asid(21);
        for c in 0..4 {
            batcher
                .set_core_state(c, CoreState::Active, Some(asid))
                .unwrap();
        }

        batcher.queue_page_invalidate(asid, 0x5000, 3).unwrap();
        let committed = batcher.commit_shootdown(0).unwrap();
        assert_eq!(
            committed.target_ipi_mask,
            (1u64 << 1) | (1u64 << 2) | (1u64 << 3)
        );
        assert!(!batcher.is_barrier_complete());

        // Committing while barrier is in flight must fail.
        batcher.queue_page_invalidate(asid, 0x9000, 1).unwrap();
        assert_eq!(
            batcher.commit_shootdown(0),
            Err(ShootdownError::ShootdownInFlight {
                pending_ack_mask: (1u64 << 1) | (1u64 << 2) | (1u64 << 3),
            })
        );

        // Initiator core 0 is not in pending_ack_mask.
        assert_eq!(
            batcher.ack_shootdown(0),
            Err(ShootdownError::UnexpectedAck { core_id: 0 })
        );

        // Partial acks drain mask cleanly.
        assert_eq!(
            batcher.ack_shootdown(1).unwrap(),
            AckStatus::Pending {
                remaining_mask: (1u64 << 2) | (1u64 << 3),
            }
        );
        // Duplicate ack rejected.
        assert_eq!(
            batcher.ack_shootdown(1),
            Err(ShootdownError::UnexpectedAck { core_id: 1 })
        );
        assert_eq!(
            batcher.ack_shootdown(3).unwrap(),
            AckStatus::Pending {
                remaining_mask: 1u64 << 2,
            }
        );
        assert_eq!(
            batcher.ack_shootdown(2).unwrap(),
            AckStatus::BarrierComplete
        );
        assert!(batcher.is_barrier_complete());
        assert_eq!(batcher.telemetry().acks_received, 3);
        assert_eq!(batcher.telemetry().barriers_completed, 1);

        // Now the queued second batch can commit.
        let c2 = batcher.commit_shootdown(0).unwrap();
        assert_eq!(c2.generation, 2);
    }

    #[test]
    fn test_64_core_mask_edge_cases() {
        let mut batcher = TlbShootdownBatcher::with_defaults(64).unwrap();
        assert_eq!(batcher.core_mask_all(), u64::MAX);

        let asid = AsidId::new_asid(6400);
        for c in 0..61 {
            batcher
                .set_core_state(c, CoreState::Active, Some(asid))
                .unwrap();
        }
        // Core 61: Offline, Core 62: IdleLazy, Core 63 (MSB): Active.
        batcher.set_core_offline(61).unwrap();
        batcher
            .set_core_state(62, CoreState::IdleLazy, Some(asid))
            .unwrap();
        batcher
            .set_core_state(63, CoreState::Active, Some(asid))
            .unwrap();

        batcher.queue_page_invalidate(asid, 0x1000, 1).unwrap();
        let committed = batcher.commit_shootdown(0).unwrap();

        let expected_active = (((1u64 << 61) - 1) & !1u64) | (1u64 << 63);
        assert_eq!(committed.target_ipi_mask, expected_active);
        assert_eq!(committed.lazy_deferred_mask, 1u64 << 62);
        assert_eq!(committed.skipped_offline_mask, 1u64 << 61);

        // Ack core 63 (MSB) first, then cores 1..61.
        assert!(matches!(
            batcher.ack_shootdown(63).unwrap(),
            AckStatus::Pending { .. }
        ));
        for c in 1..60 {
            assert!(matches!(
                batcher.ack_shootdown(c).unwrap(),
                AckStatus::Pending { .. }
            ));
        }
        assert_eq!(
            batcher.ack_shootdown(60).unwrap(),
            AckStatus::BarrierComplete
        );

        // Wake core 62 (bit 62) and verify lazy flush catch-up.
        assert_eq!(
            batcher.on_core_wake(62, asid).unwrap(),
            LocalFlushAction::FlushAsid(asid)
        );

        // Core 63 as initiator excludes bit 63 and targets 0..61 + 62.
        batcher.queue_page_invalidate(asid, 0x2000, 1).unwrap();
        let c2 = batcher.commit_shootdown(63).unwrap();
        assert_eq!(c2.target_ipi_mask & (1u64 << 63), 0);
        assert_eq!(c2.target_ipi_mask & (1u64 << 62), 1u64 << 62);
        assert_eq!(c2.target_ipi_mask & 1u64, 1u64);
    }

    #[test]
    fn test_ipis_saved_telemetry_coalescing_and_lazy() {
        let mut batcher = TlbShootdownBatcher::with_defaults(6).unwrap();
        let asid = AsidId::new_asid(99);

        // Core 0: initiator, Cores 1 & 2: Active, Cores 3, 4, 5: IdleLazy.
        batcher
            .set_core_state(0, CoreState::Active, Some(asid))
            .unwrap();
        batcher
            .set_core_state(1, CoreState::Active, Some(asid))
            .unwrap();
        batcher
            .set_core_state(2, CoreState::Active, Some(asid))
            .unwrap();
        for c in 3..6 {
            batcher
                .set_core_state(c, CoreState::IdleLazy, Some(asid))
                .unwrap();
        }

        // 4 separate invalidations coalesced into 1 shootdown commit.
        batcher.queue_page_invalidate(asid, 0x1000, 1).unwrap();
        batcher.queue_page_invalidate(asid, 0x2000, 1).unwrap();
        batcher.queue_page_invalidate(asid, 0x3000, 1).unwrap();
        batcher.queue_page_invalidate(asid, 0x9000, 2).unwrap();

        let committed = batcher.commit_shootdown(0).unwrap();
        assert_eq!(committed.coalesced_requests, 4);

        let stats = batcher.telemetry();
        // 2 active targets -> 2 IPIs sent; 3 extra requests * 2 targets = 6 IPIs saved by coalescing;
        // 3 idle-lazy cores -> 3 IPIs saved by lazy flush.
        assert_eq!(stats.ipis_sent, 2);
        assert_eq!(stats.ipis_saved_coalesced, 6);
        assert_eq!(stats.ipis_saved_lazy, 3);
        assert_eq!(stats.commits_total, 1);
    }

    #[test]
    fn test_alignment_zero_count_and_overflow_validation() {
        let mut batcher = TlbShootdownBatcher::with_defaults(2).unwrap();
        let asid = AsidId::new_asid(1);

        assert_eq!(
            batcher.queue_page_invalidate(asid, 0x1001, 1),
            Err(ShootdownError::UnalignedAddress { vaddr: 0x1001 })
        );
        assert_eq!(
            batcher.queue_page_invalidate(asid, 0x1000, 0),
            Err(ShootdownError::ZeroPageCount)
        );
        assert_eq!(
            batcher.queue_page_invalidate(asid, u64::MAX - PAGE_MASK, 2),
            Err(ShootdownError::AddressOverflow {
                vaddr: u64::MAX - PAGE_MASK,
                page_count: 2,
            })
        );
        assert_eq!(
            batcher.queue_page_invalidate(asid, 0x1000, u64::MAX),
            Err(ShootdownError::AddressOverflow {
                vaddr: 0x1000,
                page_count: u64::MAX,
            })
        );

        // Highest valid single page below u64::MAX overflow: [u64::MAX - 0x1FFF, u64::MAX - 0xFFF).
        let top_valid = (u64::MAX - PAGE_MASK) - PAGE_SIZE;
        assert!(batcher.queue_page_invalidate(asid, top_valid, 1).is_ok());
    }

    #[test]
    fn test_pcid_12bit_and_asid_16bit_bounds() {
        assert_eq!(AsidId::new_pcid(0).unwrap().raw(), 0);
        assert_eq!(AsidId::new_pcid(4095).unwrap().raw(), 4095);
        assert_eq!(
            AsidId::new_pcid(4096),
            Err(ShootdownError::PcidOutOfRange { id: 4096 })
        );

        let mut pcid_batcher = TlbShootdownBatcher::new(2, 32, AsidWidth::Pcid12).unwrap();
        assert_eq!(
            pcid_batcher.queue_page_invalidate(AsidId(4096), 0x1000, 1),
            Err(ShootdownError::PcidOutOfRange { id: 4096 })
        );
        assert_eq!(
            pcid_batcher.set_core_state(0, CoreState::Active, Some(AsidId(5000))),
            Err(ShootdownError::PcidOutOfRange { id: 5000 })
        );
        assert!(pcid_batcher
            .queue_page_invalidate(AsidId::new_pcid(4095).unwrap(), 0x1000, 1)
            .is_ok());

        let mut asid_batcher = TlbShootdownBatcher::new(2, 32, AsidWidth::Asid16).unwrap();
        assert!(asid_batcher
            .queue_page_invalidate(AsidId::new_asid(u16::MAX), 0x1000, 1)
            .is_ok());
    }

    #[test]
    fn test_asid_mismatch_empty_batch_and_constructor_errors() {
        assert_eq!(
            TlbShootdownBatcher::with_defaults(0).unwrap_err(),
            ShootdownError::InvalidCoreCount { core_count: 0 }
        );
        assert_eq!(
            TlbShootdownBatcher::with_defaults(65).unwrap_err(),
            ShootdownError::InvalidCoreCount { core_count: 65 }
        );
        assert_eq!(
            TlbShootdownBatcher::new(4, 0, AsidWidth::Asid16).unwrap_err(),
            ShootdownError::InvalidThreshold
        );

        let mut batcher = TlbShootdownBatcher::with_defaults(4).unwrap();
        assert_eq!(batcher.commit_shootdown(0), Err(ShootdownError::EmptyBatch));
        assert_eq!(
            batcher.commit_shootdown(4),
            Err(ShootdownError::InvalidCoreId {
                core_id: 4,
                core_count: 4,
            })
        );

        let a1 = AsidId::new_asid(1);
        let a2 = AsidId::new_asid(2);
        batcher.queue_page_invalidate(a1, 0x1000, 1).unwrap();
        assert_eq!(
            batcher.queue_page_invalidate(a2, 0x2000, 1),
            Err(ShootdownError::AsidMismatch {
                pending: a1,
                requested: a2,
            })
        );
    }

    #[test]
    fn test_initiator_only_zero_ipi_immediate_barrier() {
        let mut batcher = TlbShootdownBatcher::with_defaults(4).unwrap();
        let asid = AsidId::new_asid(88);
        let other = AsidId::new_asid(89);

        batcher
            .set_core_state(0, CoreState::Active, Some(asid))
            .unwrap();
        batcher
            .set_core_state(1, CoreState::Active, Some(other))
            .unwrap();

        batcher.queue_page_invalidate(asid, 0x1000, 2).unwrap();
        let committed = batcher.commit_shootdown(0).unwrap();

        assert_eq!(committed.target_ipi_mask, 0);
        assert_eq!(committed.generation, 1);
        assert!(batcher.is_barrier_complete());
        assert_eq!(batcher.telemetry().ipis_sent, 0);
        assert_eq!(batcher.flush_generation(asid), 1);
    }

    #[test]
    fn test_monotonic_flush_generation_across_multiple_asids() {
        let mut batcher = TlbShootdownBatcher::with_defaults(2).unwrap();
        let a = AsidId::new_asid(100);
        let b = AsidId::new_asid(200);

        assert_eq!(batcher.flush_generation(a), 0);
        assert_eq!(batcher.flush_generation(b), 0);

        batcher.queue_page_invalidate(a, 0x1000, 1).unwrap();
        assert_eq!(batcher.commit_shootdown(0).unwrap().generation, 1);

        batcher.queue_page_invalidate(b, 0x1000, 1).unwrap();
        assert_eq!(batcher.commit_shootdown(0).unwrap().generation, 1);

        batcher.queue_page_invalidate(a, 0x2000, 1).unwrap();
        assert_eq!(batcher.commit_shootdown(0).unwrap().generation, 2);

        assert_eq!(batcher.flush_generation(a), 2);
        assert_eq!(batcher.flush_generation(b), 1);
    }
}
