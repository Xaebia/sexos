// SPDX-License-Identifier: GPL-3.0-only
//! Zero-Copy Page-Flipping Pipe & Ring Splice Engine (`sex-ipc-fast`).
//!
//! Pure-Rust `#![no_std]`, `#![forbid(unsafe_code)]`, zero-dependency,
//! integer-only (`+soft-float` safe) implementation of SexOS's zero-copy
//! cross-Protection-Domain (PD) page-flipping pipe and bounded FIFO ring
//! splice engine:
//!
//! - **Exclusive Physical Frame Ownership (`ZcPageOwnershipTable`):**
//!   - Tracks 4 KiB physical page frames (`PhysPageFrame`), their unique owning
//!     `PdId`, mapping permissions (`PagePerm::ReadWrite | ReadOnly | InTransit`),
//!     and a strictly monotonic ownership `epoch`.
//!   - Enforces the core microkernel memory-safety invariant: no physical frame
//!     is ever mapped `PagePerm::ReadWrite` in two protection domains
//!     simultaneously, nor spliced while already `InTransit` or `Quarantined`.
//! - **Bounded Zero-Copy Splice Ring (`ZcSplicePipe`):**
//!   - Fixed-capacity FIFO ring of in-transit page descriptors
//!     (`SpliceDesc { frame, len, offset, src_pd, dst_pd, epoch }`) connecting
//!     a source PD and destination PD with explicit ring-full backpressure.
//!   - `splice_pages`: two-phase all-or-nothing atomic unmap of writable pages
//!     from `src_pd` (`ReadWrite -> InTransit`) and enqueue into the ring with
//!     strictly **zero byte copies** (`bytes_copied == 0`, `bytes_spliced += len`).
//!   - `accept_splice`: pops the head descriptor and atomically transfers
//!     exclusive `ReadWrite` ownership to `dst_pd` at a new monotonic epoch.
//! - **Leak-Free Disconnect & Abort Recovery:**
//!   - `revoke_in_transit`, `abort_splice`, and `disconnect_consumer` drain all
//!     in-flight descriptors and either restore `ReadWrite` ownership to `src_pd`
//!     (`RevokePolicy::ReturnToSource`) or scrub and isolate frames in
//!     `KERNEL_QUARANTINE_PD` (`RevokePolicy::QuarantineZeroed`), guaranteeing
//!     zero leaked frames.

#![forbid(unsafe_code)]

/// Architectural 4 KiB page size in bytes.
pub const PAGE_SIZE_4K: usize = 4096;

/// Architectural 4 KiB page size as `u32` for descriptor bounds checks.
pub const PAGE_SIZE_4K_U32: u32 = 4096;

/// Bit shift corresponding to 4 KiB physical page frames (`1 << 12 == 4096`).
pub const PAGE_SHIFT_4K: u32 = 12;

/// Default capacity of `ZcPageOwnershipTable` when using the default const generic.
pub const DEFAULT_OWNERSHIP_CAPACITY: usize = 256;

/// Default capacity of `ZcSplicePipe` when using the default const generic.
pub const DEFAULT_RING_CAPACITY: usize = 64;

/// Reserved protection domain ID for zeroed/quarantined frames reclaimed by the kernel.
pub const KERNEL_QUARANTINE_PD: PdId = PdId(0);

/// Protection Domain identifier. `PdId(0)` is reserved for `KERNEL_QUARANTINE_PD`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PdId(pub u32);

impl PdId {
    /// Construct a new protection domain identifier.
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    /// Return the raw numeric identifier.
    pub const fn raw(self) -> u32 {
        self.0
    }

    /// Returns `true` if this identifier is the reserved kernel quarantine domain.
    pub const fn is_quarantine(self) -> bool {
        self.0 == KERNEL_QUARANTINE_PD.0
    }
}

/// Physical 4 KiB page frame number (PFN).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PhysPageFrame(pub u64);

impl PhysPageFrame {
    /// Construct a `PhysPageFrame` directly from a 4 KiB page frame number.
    pub const fn from_pfn(pfn: u64) -> Self {
        Self(pfn)
    }

    /// Construct a `PhysPageFrame` from a 4 KiB-aligned physical address.
    pub const fn from_phys_addr(phys_addr: u64) -> Result<Self, SpliceError> {
        if (phys_addr & ((PAGE_SIZE_4K as u64) - 1)) != 0 {
            return Err(SpliceError::UnalignedPhysAddr(phys_addr));
        }
        Ok(Self(phys_addr >> PAGE_SHIFT_4K))
    }

    /// Return the raw page frame number.
    pub const fn pfn(self) -> u64 {
        self.0
    }

    /// Convert back to the 4 KiB-aligned physical base address, checking for overflow.
    pub const fn phys_addr(self) -> Option<u64> {
        if self.0 > (u64::MAX >> PAGE_SHIFT_4K) {
            None
        } else {
            Some(self.0 << PAGE_SHIFT_4K)
        }
    }
}

/// Mapping permission state of a tracked physical 4 KiB page frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PagePerm {
    /// Exclusively mapped read-write in `owner_pd`.
    ReadWrite,
    /// Mapped read-only in `owner_pd` (or quarantined in `KERNEL_QUARANTINE_PD`).
    ReadOnly,
    /// Unmapped from `src_pd` and held exclusively in a `ZcSplicePipe` ring.
    InTransit,
}

/// Ownership metadata record for a single physical 4 KiB page frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageOwnershipEntry {
    /// Physical 4 KiB page frame number.
    pub frame: PhysPageFrame,
    /// Unique protection domain currently owning this frame (or source PD while `InTransit`).
    pub owner_pd: PdId,
    /// Current mapping permission state.
    pub perm: PagePerm,
    /// Monotonically increasing ownership/transition epoch.
    pub epoch: u64,
    /// Target destination PD if and only if `perm == PagePerm::InTransit`.
    pub in_transit_dst: Option<PdId>,
    /// Whether the frame has been isolated in `KERNEL_QUARANTINE_PD`.
    pub quarantined: bool,
    /// Whether the frame payload has been scrubbed to zero before quarantine.
    pub zeroed: bool,
}

/// Request describing a physical page frame and byte sub-range to splice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpliceFrameReq {
    /// Physical 4 KiB frame to flip.
    pub frame: PhysPageFrame,
    /// Byte offset within the 4 KiB page (`0..PAGE_SIZE_4K`).
    pub offset: u32,
    /// Payload byte length (`1..=PAGE_SIZE_4K - offset`).
    pub len: u32,
}

impl SpliceFrameReq {
    /// Create a request covering the entire 4 KiB page (`offset = 0`, `len = 4096`).
    pub const fn full_page(frame: PhysPageFrame) -> Self {
        Self {
            frame,
            offset: 0,
            len: PAGE_SIZE_4K_U32,
        }
    }

    /// Create a request covering a sub-range `[offset, offset + len)` within a 4 KiB page.
    pub const fn slice(frame: PhysPageFrame, offset: u32, len: u32) -> Self {
        Self { frame, offset, len }
    }

    /// Validate that `offset` and `len` define a non-empty sub-range within a 4 KiB page.
    pub const fn validate_bounds(self) -> Result<(), SpliceError> {
        if self.len == 0 || self.offset >= PAGE_SIZE_4K_U32 {
            return Err(SpliceError::InvalidBounds {
                frame: self.frame,
                offset: self.offset,
                len: self.len,
            });
        }
        match self.offset.checked_add(self.len) {
            Some(end) if end <= PAGE_SIZE_4K_U32 => Ok(()),
            _ => Err(SpliceError::InvalidBounds {
                frame: self.frame,
                offset: self.offset,
                len: self.len,
            }),
        }
    }
}

/// In-transit or accepted zero-copy page splice descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpliceDesc {
    /// Physical 4 KiB page frame transferred by page flip.
    pub frame: PhysPageFrame,
    /// Valid payload byte length within the page.
    pub len: u32,
    /// Byte offset of the payload within the page.
    pub offset: u32,
    /// Source protection domain that yielded ownership.
    pub src_pd: PdId,
    /// Destination protection domain receiving ownership.
    pub dst_pd: PdId,
    /// Monotonic ownership epoch recorded at transition time.
    pub epoch: u64,
}

/// Recovery policy applied to in-transit pages on revoke, abort, or consumer disconnect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RevokePolicy {
    /// Return every in-transit frame back to `src_pd` as `PagePerm::ReadWrite`.
    ReturnToSource,
    /// Zero and isolate every in-transit frame in `KERNEL_QUARANTINE_PD`.
    QuarantineZeroed,
}

/// Lifecycle state of a `ZcSplicePipe`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipeState {
    /// Pipe is active and accepting splices and accepts.
    Open,
    /// Consumer disconnected; in-flight frames were reclaimed and no further traffic is allowed.
    ConsumerDisconnected,
    /// Pipe was explicitly aborted; in-flight frames were reclaimed and no further traffic is allowed.
    Aborted,
}

/// Summary of frames reclaimed by `revoke_in_transit`, `abort_splice`, or `disconnect_consumer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RevokeReport {
    /// Total in-transit frames reclaimed from the ring.
    pub frames_reclaimed: usize,
    /// Number of frames restored to `src_pd` as `PagePerm::ReadWrite`.
    pub frames_returned_to_src: usize,
    /// Number of frames zeroed and quarantined in `KERNEL_QUARANTINE_PD`.
    pub frames_quarantined: usize,
    /// Total descriptor payload bytes reclaimed.
    pub bytes_reclaimed: u64,
}

/// Zero-copy splice telemetry counters (pure integer, `+soft-float` safe).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SpliceTelemetry {
    /// Total payload bytes spliced into the ring via page flips.
    pub bytes_spliced: u64,
    /// Total payload bytes copied by CPU memory copy. Strictly `0` for zero-copy splicing.
    pub bytes_copied: u64,
    /// Total payload bytes accepted by the destination protection domain.
    pub bytes_accepted: u64,
    /// Total page frames spliced into the ring.
    pub frames_spliced: u64,
    /// Total page frames accepted by the destination protection domain.
    pub frames_accepted: u64,
    /// Total in-transit frames returned to `src_pd` on revoke/abort/disconnect.
    pub frames_returned_to_src: u64,
    /// Total in-transit frames zeroed and quarantined on revoke/abort/disconnect.
    pub frames_quarantined: u64,
    /// Number of `splice_pages` calls rejected due to ring-full backpressure.
    pub backpressure_events: u64,
}

/// Errors returned by `ZcPageOwnershipTable` and `ZcSplicePipe`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpliceError {
    /// Physical address was not 4 KiB-aligned.
    UnalignedPhysAddr(u64),
    /// Reserved or invalid protection domain was supplied.
    InvalidPd,
    /// Source and destination protection domains must be distinct.
    SameProtectionDomain,
    /// Caller supplied a PD that does not match the pipe endpoint.
    PdMismatch,
    /// Splice batch was empty.
    EmptyBatch,
    /// Physical frame is already tracked in the ownership table (aliasing refusal).
    FrameAlreadyRegistered(PhysPageFrame),
    /// Physical frame is not tracked in the ownership table.
    FrameNotFound(PhysPageFrame),
    /// Frame is not owned by the claimed source protection domain.
    NotFrameOwner(PhysPageFrame),
    /// Frame does not have the required mapping permission (`ReadWrite` for splicing).
    InvalidPermission {
        frame: PhysPageFrame,
        perm: PagePerm,
    },
    /// Frame is already `InTransit` (double-splice refusal).
    FrameAlreadyInTransit(PhysPageFrame),
    /// Frame is quarantined and cannot be mapped or spliced by a user PD.
    FrameQuarantined(PhysPageFrame),
    /// The same physical frame appeared more than once in a single splice batch.
    DuplicateFrameInBatch(PhysPageFrame),
    /// Descriptor `(offset, len)` was empty or exceeded the 4 KiB page boundary.
    InvalidBounds {
        frame: PhysPageFrame,
        offset: u32,
        len: u32,
    },
    /// `ZcPageOwnershipTable` reached its fixed capacity.
    TableFull,
    /// `ZcSplicePipe` ring does not have enough free slots (backpressure).
    PipeFull { available: usize, requested: usize },
    /// `ZcSplicePipe` ring has no in-transit descriptors to accept.
    PipeEmpty,
    /// Operation attempted on a closed/disconnected/aborted pipe.
    PipeClosed(PipeState),
    /// Frame epoch in the ownership table did not match the descriptor epoch.
    EpochMismatch {
        frame: PhysPageFrame,
        expected: u64,
        actual: u64,
    },
    /// Monotonic ownership epoch counter would overflow `u64::MAX`.
    EpochOverflow,
    /// Structural exclusive-ownership invariant failed audit.
    InvariantViolation,
}

/// Fixed-capacity physical 4 KiB page frame ownership table.
///
/// Guarantees that every tracked `PhysPageFrame` appears at most once and has
/// a single unique `owner_pd`, preventing simultaneous `ReadWrite` aliasing
/// across protection domains.
#[derive(Debug, Clone)]
pub struct ZcPageOwnershipTable<const CAP: usize = DEFAULT_OWNERSHIP_CAPACITY> {
    entries: [Option<PageOwnershipEntry>; CAP],
    len: usize,
    next_epoch: u64,
}

impl<const CAP: usize> ZcPageOwnershipTable<CAP> {
    /// Create an empty ownership table with monotonic epoch starting at `1`.
    pub const fn new() -> Self {
        Self {
            entries: [None; CAP],
            len: 0,
            next_epoch: 1,
        }
    }

    /// Number of currently tracked physical frames.
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if no frames are currently tracked.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Maximum number of frames this table can track.
    pub const fn capacity(&self) -> usize {
        CAP
    }

    /// Last allocated monotonic ownership epoch (`0` before any allocation).
    pub const fn current_epoch(&self) -> u64 {
        self.next_epoch - 1
    }

    /// Look up the ownership record for `frame`.
    pub fn get(&self, frame: PhysPageFrame) -> Option<&PageOwnershipEntry> {
        self.find_index(frame)
            .and_then(|idx| self.entries[idx].as_ref())
    }

    /// Count tracked frames owned by `pd` (excluding `InTransit` frames if desired via `count_by_perm`).
    pub fn count_by_pd(&self, pd: PdId) -> usize {
        let mut count = 0;
        let mut i = 0;
        while i < CAP {
            if let Some(entry) = self.entries[i] {
                if entry.owner_pd == pd {
                    count += 1;
                }
            }
            i += 1;
        }
        count
    }

    /// Count tracked frames currently in a given `PagePerm` state.
    pub fn count_by_perm(&self, perm: PagePerm) -> usize {
        let mut count = 0;
        let mut i = 0;
        while i < CAP {
            if let Some(entry) = self.entries[i] {
                if entry.perm == perm {
                    count += 1;
                }
            }
            i += 1;
        }
        count
    }

    /// Count tracked frames currently isolated in `KERNEL_QUARANTINE_PD`.
    pub fn count_quarantined(&self) -> usize {
        let mut count = 0;
        let mut i = 0;
        while i < CAP {
            if let Some(entry) = self.entries[i] {
                if entry.quarantined {
                    count += 1;
                }
            }
            i += 1;
        }
        count
    }

    /// Register a newly owned physical 4 KiB frame for `owner_pd`.
    ///
    /// Refuses duplicate frame registration (aliasing), `KERNEL_QUARANTINE_PD`,
    /// and initial `PagePerm::InTransit` states.
    pub fn register_frame(
        &mut self,
        frame: PhysPageFrame,
        owner_pd: PdId,
        perm: PagePerm,
    ) -> Result<u64, SpliceError> {
        if owner_pd.is_quarantine() {
            return Err(SpliceError::InvalidPd);
        }
        if perm == PagePerm::InTransit {
            return Err(SpliceError::InvalidPermission { frame, perm });
        }
        if self.find_index(frame).is_some() {
            return Err(SpliceError::FrameAlreadyRegistered(frame));
        }

        let slot = self.find_free_slot().ok_or(SpliceError::TableFull)?;
        let epoch = self.alloc_epoch()?;
        self.entries[slot] = Some(PageOwnershipEntry {
            frame,
            owner_pd,
            perm,
            epoch,
            in_transit_dst: None,
            quarantined: false,
            zeroed: false,
        });
        self.len += 1;
        Ok(epoch)
    }

    /// Unregister a frame owned by `owner_pd`. Refuses to remove an `InTransit` frame.
    pub fn unregister_frame(
        &mut self,
        frame: PhysPageFrame,
        owner_pd: PdId,
    ) -> Result<PageOwnershipEntry, SpliceError> {
        let idx = self
            .find_index(frame)
            .ok_or(SpliceError::FrameNotFound(frame))?;
        let entry = self.entries[idx].ok_or(SpliceError::FrameNotFound(frame))?;
        if entry.perm == PagePerm::InTransit {
            return Err(SpliceError::FrameAlreadyInTransit(frame));
        }
        if entry.owner_pd != owner_pd {
            return Err(SpliceError::NotFrameOwner(frame));
        }
        self.entries[idx] = None;
        self.len -= 1;
        Ok(entry)
    }

    /// Audit the ownership table to verify the strict microkernel exclusive-ownership invariant:
    /// 1. Every `PhysPageFrame` appears at most once (no dual-PD `ReadWrite` aliasing).
    /// 2. `InTransit` frames always have a valid non-quarantine `in_transit_dst != owner_pd`.
    /// 3. Non-`InTransit` frames never carry a dangling `in_transit_dst`.
    /// 4. Quarantined frames are always owned by `KERNEL_QUARANTINE_PD`, `ReadOnly`, and zeroed.
    pub fn verify_exclusive_rw_invariant(&self) -> Result<(), SpliceError> {
        let mut observed = 0usize;
        let mut i = 0;
        while i < CAP {
            if let Some(a) = self.entries[i] {
                observed += 1;
                if a.epoch == 0 {
                    return Err(SpliceError::InvariantViolation);
                }
                match a.perm {
                    PagePerm::InTransit => {
                        let dst = a.in_transit_dst.ok_or(SpliceError::InvariantViolation)?;
                        if a.quarantined
                            || a.owner_pd.is_quarantine()
                            || dst.is_quarantine()
                            || dst == a.owner_pd
                        {
                            return Err(SpliceError::InvariantViolation);
                        }
                    }
                    PagePerm::ReadWrite => {
                        if a.in_transit_dst.is_some() || a.quarantined || a.owner_pd.is_quarantine()
                        {
                            return Err(SpliceError::InvariantViolation);
                        }
                    }
                    PagePerm::ReadOnly => {
                        if a.in_transit_dst.is_some() {
                            return Err(SpliceError::InvariantViolation);
                        }
                        if a.quarantined {
                            if !a.owner_pd.is_quarantine() || !a.zeroed {
                                return Err(SpliceError::InvariantViolation);
                            }
                        } else if a.owner_pd.is_quarantine() {
                            return Err(SpliceError::InvariantViolation);
                        }
                    }
                }

                // Pairwise uniqueness check: no physical frame may appear twice.
                let mut j = i + 1;
                while j < CAP {
                    if let Some(b) = self.entries[j] {
                        if a.frame == b.frame {
                            return Err(SpliceError::InvariantViolation);
                        }
                    }
                    j += 1;
                }
            }
            i += 1;
        }
        if observed != self.len {
            return Err(SpliceError::InvariantViolation);
        }
        Ok(())
    }

    fn find_index(&self, frame: PhysPageFrame) -> Option<usize> {
        let mut i = 0;
        while i < CAP {
            if let Some(entry) = self.entries[i] {
                if entry.frame == frame {
                    return Some(i);
                }
            }
            i += 1;
        }
        None
    }

    fn find_free_slot(&self) -> Option<usize> {
        let mut i = 0;
        while i < CAP {
            if self.entries[i].is_none() {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    fn has_epoch_headroom(&self, steps: usize) -> bool {
        self.next_epoch.checked_add(steps as u64).is_some()
    }

    fn alloc_epoch(&mut self) -> Result<u64, SpliceError> {
        let epoch = self.next_epoch;
        self.next_epoch = self
            .next_epoch
            .checked_add(1)
            .ok_or(SpliceError::EpochOverflow)?;
        Ok(epoch)
    }

    fn validate_spliceable(
        &self,
        frame: PhysPageFrame,
        src_pd: PdId,
        dst_pd: PdId,
    ) -> Result<(), SpliceError> {
        if src_pd.is_quarantine() || dst_pd.is_quarantine() {
            return Err(SpliceError::InvalidPd);
        }
        if src_pd == dst_pd {
            return Err(SpliceError::SameProtectionDomain);
        }
        let entry = self.get(frame).ok_or(SpliceError::FrameNotFound(frame))?;
        if entry.quarantined {
            return Err(SpliceError::FrameQuarantined(frame));
        }
        if entry.perm == PagePerm::InTransit {
            return Err(SpliceError::FrameAlreadyInTransit(frame));
        }
        if entry.owner_pd != src_pd {
            return Err(SpliceError::NotFrameOwner(frame));
        }
        if entry.perm != PagePerm::ReadWrite {
            return Err(SpliceError::InvalidPermission {
                frame,
                perm: entry.perm,
            });
        }
        Ok(())
    }

    fn begin_transit(
        &mut self,
        frame: PhysPageFrame,
        src_pd: PdId,
        dst_pd: PdId,
    ) -> Result<u64, SpliceError> {
        self.validate_spliceable(frame, src_pd, dst_pd)?;
        let idx = self
            .find_index(frame)
            .ok_or(SpliceError::FrameNotFound(frame))?;
        let epoch = self.alloc_epoch()?;
        if let Some(entry) = self.entries[idx].as_mut() {
            entry.perm = PagePerm::InTransit;
            entry.in_transit_dst = Some(dst_pd);
            entry.epoch = epoch;
            Ok(epoch)
        } else {
            Err(SpliceError::FrameNotFound(frame))
        }
    }

    fn complete_transit(
        &mut self,
        frame: PhysPageFrame,
        src_pd: PdId,
        dst_pd: PdId,
        expected_epoch: u64,
    ) -> Result<u64, SpliceError> {
        let idx = self
            .find_index(frame)
            .ok_or(SpliceError::FrameNotFound(frame))?;
        let entry = self.entries[idx].ok_or(SpliceError::FrameNotFound(frame))?;
        if entry.quarantined {
            return Err(SpliceError::FrameQuarantined(frame));
        }
        if entry.owner_pd != src_pd {
            return Err(SpliceError::NotFrameOwner(frame));
        }
        if entry.perm != PagePerm::InTransit || entry.in_transit_dst != Some(dst_pd) {
            return Err(SpliceError::InvalidPermission {
                frame,
                perm: entry.perm,
            });
        }
        if entry.epoch != expected_epoch {
            return Err(SpliceError::EpochMismatch {
                frame,
                expected: expected_epoch,
                actual: entry.epoch,
            });
        }

        let new_epoch = self.alloc_epoch()?;
        if let Some(slot) = self.entries[idx].as_mut() {
            slot.owner_pd = dst_pd;
            slot.perm = PagePerm::ReadWrite;
            slot.in_transit_dst = None;
            slot.epoch = new_epoch;
            Ok(new_epoch)
        } else {
            Err(SpliceError::FrameNotFound(frame))
        }
    }

    fn revoke_transit_to_src(
        &mut self,
        frame: PhysPageFrame,
        src_pd: PdId,
        expected_epoch: u64,
    ) -> Result<u64, SpliceError> {
        let idx = self
            .find_index(frame)
            .ok_or(SpliceError::FrameNotFound(frame))?;
        let entry = self.entries[idx].ok_or(SpliceError::FrameNotFound(frame))?;
        if entry.owner_pd != src_pd {
            return Err(SpliceError::NotFrameOwner(frame));
        }
        if entry.perm != PagePerm::InTransit {
            return Err(SpliceError::InvalidPermission {
                frame,
                perm: entry.perm,
            });
        }
        if entry.epoch != expected_epoch {
            return Err(SpliceError::EpochMismatch {
                frame,
                expected: expected_epoch,
                actual: entry.epoch,
            });
        }

        let new_epoch = self.alloc_epoch()?;
        if let Some(slot) = self.entries[idx].as_mut() {
            slot.perm = PagePerm::ReadWrite;
            slot.in_transit_dst = None;
            slot.epoch = new_epoch;
            Ok(new_epoch)
        } else {
            Err(SpliceError::FrameNotFound(frame))
        }
    }

    fn quarantine_transit_frame(
        &mut self,
        frame: PhysPageFrame,
        src_pd: PdId,
        expected_epoch: u64,
    ) -> Result<u64, SpliceError> {
        let idx = self
            .find_index(frame)
            .ok_or(SpliceError::FrameNotFound(frame))?;
        let entry = self.entries[idx].ok_or(SpliceError::FrameNotFound(frame))?;
        if entry.owner_pd != src_pd {
            return Err(SpliceError::NotFrameOwner(frame));
        }
        if entry.perm != PagePerm::InTransit {
            return Err(SpliceError::InvalidPermission {
                frame,
                perm: entry.perm,
            });
        }
        if entry.epoch != expected_epoch {
            return Err(SpliceError::EpochMismatch {
                frame,
                expected: expected_epoch,
                actual: entry.epoch,
            });
        }

        let new_epoch = self.alloc_epoch()?;
        if let Some(slot) = self.entries[idx].as_mut() {
            slot.owner_pd = KERNEL_QUARANTINE_PD;
            slot.perm = PagePerm::ReadOnly;
            slot.in_transit_dst = None;
            slot.quarantined = true;
            slot.zeroed = true;
            slot.epoch = new_epoch;
            Ok(new_epoch)
        } else {
            Err(SpliceError::FrameNotFound(frame))
        }
    }
}

impl<const CAP: usize> Default for ZcPageOwnershipTable<CAP> {
    fn default() -> Self {
        Self::new()
    }
}

/// Bounded FIFO ring of in-transit zero-copy page descriptors connecting two PDs.
#[derive(Debug, Clone)]
pub struct ZcSplicePipe<const RING_CAP: usize = DEFAULT_RING_CAPACITY> {
    src_pd: PdId,
    dst_pd: PdId,
    state: PipeState,
    ring: [Option<SpliceDesc>; RING_CAP],
    head: usize,
    tail: usize,
    count: usize,
    telemetry: SpliceTelemetry,
}

impl<const RING_CAP: usize> ZcSplicePipe<RING_CAP> {
    /// Create a new bounded zero-copy splice pipe from `src_pd` to `dst_pd`.
    pub const fn new(src_pd: PdId, dst_pd: PdId) -> Result<Self, SpliceError> {
        if RING_CAP == 0 {
            return Err(SpliceError::PipeFull {
                available: 0,
                requested: 1,
            });
        }
        if src_pd.is_quarantine() || dst_pd.is_quarantine() {
            return Err(SpliceError::InvalidPd);
        }
        if src_pd.0 == dst_pd.0 {
            return Err(SpliceError::SameProtectionDomain);
        }
        Ok(Self {
            src_pd,
            dst_pd,
            state: PipeState::Open,
            ring: [None; RING_CAP],
            head: 0,
            tail: 0,
            count: 0,
            telemetry: SpliceTelemetry {
                bytes_spliced: 0,
                bytes_copied: 0,
                bytes_accepted: 0,
                frames_spliced: 0,
                frames_accepted: 0,
                frames_returned_to_src: 0,
                frames_quarantined: 0,
                backpressure_events: 0,
            },
        })
    }

    /// Source protection domain connected to the write end of this pipe.
    pub const fn src_pd(&self) -> PdId {
        self.src_pd
    }

    /// Destination protection domain connected to the read end of this pipe.
    pub const fn dst_pd(&self) -> PdId {
        self.dst_pd
    }

    /// Current lifecycle state of this pipe.
    pub const fn state(&self) -> PipeState {
        self.state
    }

    /// Number of descriptors currently in-transit in the FIFO ring.
    pub const fn in_flight(&self) -> usize {
        self.count
    }

    /// Maximum number of descriptors the FIFO ring can hold simultaneously.
    pub const fn capacity(&self) -> usize {
        RING_CAP
    }

    /// Number of free descriptor slots currently available for splicing.
    pub const fn free_slots(&self) -> usize {
        RING_CAP - self.count
    }

    /// Returns `true` if no descriptors are currently in-transit.
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Returns `true` if the FIFO ring is completely full.
    pub const fn is_full(&self) -> bool {
        self.count == RING_CAP
    }

    /// Peek at the next in-transit descriptor without accepting it.
    pub fn peek(&self) -> Option<&SpliceDesc> {
        if self.count == 0 {
            None
        } else {
            self.ring[self.head].as_ref()
        }
    }

    /// Read-only snapshot of zero-copy splice telemetry counters.
    pub const fn telemetry(&self) -> &SpliceTelemetry {
        &self.telemetry
    }

    /// Atomically unmap a batch of writable 4 KiB pages from `src_pd` (`InTransit`)
    /// and enqueue them into the FIFO ring with **zero byte copies**.
    ///
    /// Two-phase atomic: if any frame in `frames` fails bounds, ownership,
    /// aliasing, permission, or backpressure checks, zero frames are mutated.
    pub fn splice_pages<const TABLE_CAP: usize>(
        &mut self,
        table: &mut ZcPageOwnershipTable<TABLE_CAP>,
        src_pd: PdId,
        dst_pd: PdId,
        frames: &[SpliceFrameReq],
    ) -> Result<usize, SpliceError> {
        if self.state != PipeState::Open {
            return Err(SpliceError::PipeClosed(self.state));
        }
        if src_pd != self.src_pd || dst_pd != self.dst_pd {
            return Err(SpliceError::PdMismatch);
        }
        if frames.is_empty() {
            return Err(SpliceError::EmptyBatch);
        }

        let available = self.free_slots();
        if frames.len() > available {
            self.telemetry.backpressure_events =
                self.telemetry.backpressure_events.saturating_add(1);
            return Err(SpliceError::PipeFull {
                available,
                requested: frames.len(),
            });
        }

        if !table.has_epoch_headroom(frames.len()) {
            return Err(SpliceError::EpochOverflow);
        }

        // Phase 1: full read-only validation before any state mutation.
        let mut i = 0;
        while i < frames.len() {
            let req = frames[i];
            req.validate_bounds()?;

            // Reject duplicate frames within the same batch (intra-batch aliasing).
            let mut j = 0;
            while j < i {
                if frames[j].frame == req.frame {
                    return Err(SpliceError::DuplicateFrameInBatch(req.frame));
                }
                j += 1;
            }

            table.validate_spliceable(req.frame, src_pd, dst_pd)?;
            i += 1;
        }

        // Phase 2: commit page-flip transitions (`ReadWrite -> InTransit`) and enqueue.
        let mut k = 0;
        while k < frames.len() {
            let req = frames[k];
            let epoch = table.begin_transit(req.frame, src_pd, dst_pd)?;
            let desc = SpliceDesc {
                frame: req.frame,
                len: req.len,
                offset: req.offset,
                src_pd,
                dst_pd,
                epoch,
            };
            self.ring[self.tail] = Some(desc);
            self.tail = (self.tail + 1) % RING_CAP;
            self.count += 1;
            self.telemetry.bytes_spliced = self
                .telemetry
                .bytes_spliced
                .saturating_add(req.len as u64);
            self.telemetry.frames_spliced = self.telemetry.frames_spliced.saturating_add(1);
            // Zero-copy invariant: `bytes_copied` is never incremented.
            k += 1;
        }

        Ok(frames.len())
    }

    /// Pop the next in-transit page descriptor from the FIFO ring and transfer
    /// exclusive `PagePerm::ReadWrite` ownership to `dst_pd`.
    ///
    /// Returns the accepted `SpliceDesc` updated with the new destination ownership `epoch`.
    pub fn accept_splice<const TABLE_CAP: usize>(
        &mut self,
        table: &mut ZcPageOwnershipTable<TABLE_CAP>,
        dst_pd: PdId,
    ) -> Result<SpliceDesc, SpliceError> {
        if self.state != PipeState::Open {
            return Err(SpliceError::PipeClosed(self.state));
        }
        if dst_pd != self.dst_pd {
            return Err(SpliceError::PdMismatch);
        }
        if self.count == 0 {
            return Err(SpliceError::PipeEmpty);
        }

        let mut desc = self.ring[self.head].ok_or(SpliceError::InvariantViolation)?;
        let new_epoch = table.complete_transit(desc.frame, desc.src_pd, dst_pd, desc.epoch)?;

        self.ring[self.head] = None;
        self.head = (self.head + 1) % RING_CAP;
        self.count -= 1;

        desc.epoch = new_epoch;
        self.telemetry.bytes_accepted = self
            .telemetry
            .bytes_accepted
            .saturating_add(desc.len as u64);
        self.telemetry.frames_accepted = self.telemetry.frames_accepted.saturating_add(1);
        Ok(desc)
    }

    /// Accept up to `out.len()` in-transit descriptors into `out` in FIFO order.
    pub fn accept_batch<const TABLE_CAP: usize>(
        &mut self,
        table: &mut ZcPageOwnershipTable<TABLE_CAP>,
        dst_pd: PdId,
        out: &mut [SpliceDesc],
    ) -> Result<usize, SpliceError> {
        if self.state != PipeState::Open {
            return Err(SpliceError::PipeClosed(self.state));
        }
        if dst_pd != self.dst_pd {
            return Err(SpliceError::PdMismatch);
        }
        let mut accepted = 0;
        while accepted < out.len() && self.count > 0 {
            out[accepted] = self.accept_splice(table, dst_pd)?;
            accepted += 1;
        }
        Ok(accepted)
    }

    /// Reclaim all currently in-transit descriptors without closing the pipe.
    ///
    /// Depending on `policy`, every in-flight frame is either restored to `src_pd`
    /// as `PagePerm::ReadWrite` or scrubbed and quarantined in `KERNEL_QUARANTINE_PD`.
    pub fn revoke_in_transit<const TABLE_CAP: usize>(
        &mut self,
        table: &mut ZcPageOwnershipTable<TABLE_CAP>,
        policy: RevokePolicy,
    ) -> Result<RevokeReport, SpliceError> {
        let mut report = RevokeReport::default();

        while self.count > 0 {
            let desc = self.ring[self.head].ok_or(SpliceError::InvariantViolation)?;
            match policy {
                RevokePolicy::ReturnToSource => {
                    let _ = table.revoke_transit_to_src(desc.frame, desc.src_pd, desc.epoch)?;
                    report.frames_returned_to_src += 1;
                    self.telemetry.frames_returned_to_src =
                        self.telemetry.frames_returned_to_src.saturating_add(1);
                }
                RevokePolicy::QuarantineZeroed => {
                    let _ = table.quarantine_transit_frame(desc.frame, desc.src_pd, desc.epoch)?;
                    report.frames_quarantined += 1;
                    self.telemetry.frames_quarantined =
                        self.telemetry.frames_quarantined.saturating_add(1);
                }
            }
            self.ring[self.head] = None;
            self.head = (self.head + 1) % RING_CAP;
            self.count -= 1;

            report.frames_reclaimed += 1;
            report.bytes_reclaimed = report.bytes_reclaimed.saturating_add(desc.len as u64);
        }

        Ok(report)
    }

    /// Abort the splice pipe, reclaiming all in-transit frames per `policy` and
    /// permanently transitioning the pipe to `PipeState::Aborted`.
    pub fn abort_splice<const TABLE_CAP: usize>(
        &mut self,
        table: &mut ZcPageOwnershipTable<TABLE_CAP>,
        policy: RevokePolicy,
    ) -> Result<RevokeReport, SpliceError> {
        let report = self.revoke_in_transit(table, policy)?;
        self.state = PipeState::Aborted;
        Ok(report)
    }

    /// Handle consumer disconnect by reclaiming all in-transit frames per `policy`
    /// without leaking a single frame and marking the pipe `ConsumerDisconnected`.
    pub fn disconnect_consumer<const TABLE_CAP: usize>(
        &mut self,
        table: &mut ZcPageOwnershipTable<TABLE_CAP>,
        policy: RevokePolicy,
    ) -> Result<RevokeReport, SpliceError> {
        let report = self.revoke_in_transit(table, policy)?;
        self.state = PipeState::ConsumerDisconnected;
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PD_SRC: PdId = PdId::new(10);
    const PD_DST: PdId = PdId::new(20);
    const PD_THIRD: PdId = PdId::new(30);

    #[test]
    fn test_single_page_zero_copy_flip() {
        let mut table: ZcPageOwnershipTable<16> = ZcPageOwnershipTable::new();
        let frame = PhysPageFrame::from_phys_addr(0x0010_0000).expect("4K-aligned");
        assert_eq!(frame.pfn(), 256);
        assert_eq!(frame.phys_addr(), Some(0x0010_0000));

        let reg_epoch = table
            .register_frame(frame, PD_SRC, PagePerm::ReadWrite)
            .expect("register frame");
        assert_eq!(reg_epoch, 1);

        let mut pipe: ZcSplicePipe<8> = ZcSplicePipe::new(PD_SRC, PD_DST).expect("pipe");
        let spliced = pipe
            .splice_pages(&mut table, PD_SRC, PD_DST, &[SpliceFrameReq::full_page(frame)])
            .expect("splice single page");
        assert_eq!(spliced, 1);
        assert_eq!(pipe.in_flight(), 1);

        // While in transit, frame is unmapped from src_pd (`InTransit`) and not ReadWrite anywhere.
        let in_transit = *table.get(frame).expect("tracked");
        assert_eq!(in_transit.owner_pd, PD_SRC);
        assert_eq!(in_transit.perm, PagePerm::InTransit);
        assert_eq!(in_transit.in_transit_dst, Some(PD_DST));
        assert!(in_transit.epoch > reg_epoch);
        table.verify_exclusive_rw_invariant().expect("invariant holds in transit");

        // Accept transfers exclusive ReadWrite ownership to dst_pd.
        let accepted = pipe.accept_splice(&mut table, PD_DST).expect("accept");
        assert_eq!(accepted.frame, frame);
        assert_eq!(accepted.offset, 0);
        assert_eq!(accepted.len, PAGE_SIZE_4K_U32);
        assert_eq!(accepted.src_pd, PD_SRC);
        assert_eq!(accepted.dst_pd, PD_DST);
        assert!(accepted.epoch > in_transit.epoch);

        let owned_by_dst = table.get(frame).expect("tracked");
        assert_eq!(owned_by_dst.owner_pd, PD_DST);
        assert_eq!(owned_by_dst.perm, PagePerm::ReadWrite);
        assert_eq!(owned_by_dst.in_transit_dst, None);
        assert_eq!(owned_by_dst.epoch, accepted.epoch);
        table.verify_exclusive_rw_invariant().expect("invariant holds after accept");

        // Zero-copy telemetry check.
        assert_eq!(pipe.telemetry().bytes_spliced, PAGE_SIZE_4K as u64);
        assert_eq!(pipe.telemetry().bytes_accepted, PAGE_SIZE_4K as u64);
        assert_eq!(pipe.telemetry().bytes_copied, 0);
        assert_eq!(pipe.telemetry().frames_spliced, 1);
        assert_eq!(pipe.telemetry().frames_accepted, 1);
    }

    #[test]
    fn test_batch_zero_copy_page_flip_fifo_order() {
        let mut table: ZcPageOwnershipTable<32> = ZcPageOwnershipTable::new();
        let mut reqs = [SpliceFrameReq::full_page(PhysPageFrame::from_pfn(0)); 8];
        let mut i = 0;
        while i < 8 {
            let frame = PhysPageFrame::from_pfn(100 + i as u64);
            table
                .register_frame(frame, PD_SRC, PagePerm::ReadWrite)
                .expect("register");
            reqs[i] = SpliceFrameReq::full_page(frame);
            i += 1;
        }

        let mut pipe: ZcSplicePipe<16> = ZcSplicePipe::new(PD_SRC, PD_DST).expect("pipe");
        let count = pipe
            .splice_pages(&mut table, PD_SRC, PD_DST, &reqs)
            .expect("batch splice");
        assert_eq!(count, 8);
        assert_eq!(pipe.in_flight(), 8);
        assert_eq!(table.count_by_perm(PagePerm::InTransit), 8);
        assert_eq!(table.count_by_perm(PagePerm::ReadWrite), 0);

        let mut out = [SpliceDesc {
            frame: PhysPageFrame::from_pfn(0),
            len: 0,
            offset: 0,
            src_pd: PD_SRC,
            dst_pd: PD_DST,
            epoch: 0,
        }; 8];
        let accepted = pipe
            .accept_batch(&mut table, PD_DST, &mut out)
            .expect("accept batch");
        assert_eq!(accepted, 8);
        assert!(pipe.is_empty());

        let mut prev_epoch = 0;
        let mut k = 0;
        while k < 8 {
            let expected_frame = PhysPageFrame::from_pfn(100 + k as u64);
            assert_eq!(out[k].frame, expected_frame);
            assert!(out[k].epoch > prev_epoch);
            prev_epoch = out[k].epoch;
            let entry = table.get(expected_frame).expect("entry");
            assert_eq!(entry.owner_pd, PD_DST);
            assert_eq!(entry.perm, PagePerm::ReadWrite);
            k += 1;
        }

        assert_eq!(pipe.telemetry().bytes_spliced, 8 * PAGE_SIZE_4K as u64);
        assert_eq!(pipe.telemetry().bytes_accepted, 8 * PAGE_SIZE_4K as u64);
        assert_eq!(pipe.telemetry().bytes_copied, 0);
        table.verify_exclusive_rw_invariant().expect("invariant");
    }

    #[test]
    fn test_multi_hop_pipeline_zero_copy_handoff() {
        let mut table: ZcPageOwnershipTable<16> = ZcPageOwnershipTable::new();
        let frame = PhysPageFrame::from_pfn(777);
        table
            .register_frame(frame, PD_SRC, PagePerm::ReadWrite)
            .expect("register");

        let mut hop1: ZcSplicePipe<4> = ZcSplicePipe::new(PD_SRC, PD_DST).expect("hop1");
        let mut hop2: ZcSplicePipe<4> = ZcSplicePipe::new(PD_DST, PD_THIRD).expect("hop2");

        // Hop 1: PD_SRC -> PD_DST
        hop1.splice_pages(&mut table, PD_SRC, PD_DST, &[SpliceFrameReq::slice(frame, 64, 1024)])
            .expect("hop1 splice");
        let d1 = hop1.accept_splice(&mut table, PD_DST).expect("hop1 accept");
        assert_eq!(table.get(frame).expect("tracked").owner_pd, PD_DST);

        // Original PD_SRC can no longer splice the frame.
        assert_eq!(
            hop1.splice_pages(&mut table, PD_SRC, PD_DST, &[SpliceFrameReq::full_page(frame)]),
            Err(SpliceError::NotFrameOwner(frame))
        );

        // Hop 2: PD_DST -> PD_THIRD
        hop2.splice_pages(&mut table, PD_DST, PD_THIRD, &[SpliceFrameReq::slice(frame, 64, 1024)])
            .expect("hop2 splice");
        let d2 = hop2.accept_splice(&mut table, PD_THIRD).expect("hop2 accept");
        assert!(d2.epoch > d1.epoch);
        assert_eq!(table.get(frame).expect("tracked").owner_pd, PD_THIRD);
        assert_eq!(table.get(frame).expect("tracked").perm, PagePerm::ReadWrite);
        assert_eq!(hop1.telemetry().bytes_copied, 0);
        assert_eq!(hop2.telemetry().bytes_copied, 0);
        table.verify_exclusive_rw_invariant().expect("invariant");
    }

    #[test]
    fn test_exclusive_ownership_refuses_double_splice() {
        let mut table: ZcPageOwnershipTable<16> = ZcPageOwnershipTable::new();
        let frame = PhysPageFrame::from_pfn(42);
        table
            .register_frame(frame, PD_SRC, PagePerm::ReadWrite)
            .expect("register");

        let mut pipe_a: ZcSplicePipe<4> = ZcSplicePipe::new(PD_SRC, PD_DST).expect("pipe_a");
        let mut pipe_b: ZcSplicePipe<4> = ZcSplicePipe::new(PD_SRC, PD_THIRD).expect("pipe_b");

        pipe_a
            .splice_pages(&mut table, PD_SRC, PD_DST, &[SpliceFrameReq::full_page(frame)])
            .expect("first splice");

        // Double-splice on the same pipe must fail.
        assert_eq!(
            pipe_a.splice_pages(&mut table, PD_SRC, PD_DST, &[SpliceFrameReq::full_page(frame)]),
            Err(SpliceError::FrameAlreadyInTransit(frame))
        );
        // Double-splice on a different pipe to another PD must also fail (no aliasing!).
        assert_eq!(
            pipe_b.splice_pages(&mut table, PD_SRC, PD_THIRD, &[SpliceFrameReq::full_page(frame)]),
            Err(SpliceError::FrameAlreadyInTransit(frame))
        );
        // Unregistering while in transit must also be refused.
        assert_eq!(
            table.unregister_frame(frame, PD_SRC),
            Err(SpliceError::FrameAlreadyInTransit(frame))
        );
        assert_eq!(pipe_a.in_flight(), 1);
        assert_eq!(pipe_b.in_flight(), 0);
        table.verify_exclusive_rw_invariant().expect("invariant");
    }

    #[test]
    fn test_exclusive_ownership_refuses_aliasing_and_duplicate_batch() {
        let mut table: ZcPageOwnershipTable<16> = ZcPageOwnershipTable::new();
        let f1 = PhysPageFrame::from_pfn(1);
        let f2 = PhysPageFrame::from_pfn(2);

        table
            .register_frame(f1, PD_SRC, PagePerm::ReadWrite)
            .expect("register f1");
        table
            .register_frame(f2, PD_SRC, PagePerm::ReadWrite)
            .expect("register f2");

        // Attempting to register an already-owned physical frame in another PD fails.
        assert_eq!(
            table.register_frame(f1, PD_DST, PagePerm::ReadWrite),
            Err(SpliceError::FrameAlreadyRegistered(f1))
        );
        assert_eq!(
            table.register_frame(f1, PD_DST, PagePerm::ReadOnly),
            Err(SpliceError::FrameAlreadyRegistered(f1))
        );

        // Intra-batch duplicate frame must be atomically refused without mutating f1 or f2.
        let mut pipe: ZcSplicePipe<8> = ZcSplicePipe::new(PD_SRC, PD_DST).expect("pipe");
        let batch = [
            SpliceFrameReq::full_page(f1),
            SpliceFrameReq::full_page(f2),
            SpliceFrameReq::full_page(f1),
        ];
        assert_eq!(
            pipe.splice_pages(&mut table, PD_SRC, PD_DST, &batch),
            Err(SpliceError::DuplicateFrameInBatch(f1))
        );
        assert!(pipe.is_empty());
        assert_eq!(table.get(f1).expect("f1").perm, PagePerm::ReadWrite);
        assert_eq!(table.get(f2).expect("f2").perm, PagePerm::ReadWrite);
        table.verify_exclusive_rw_invariant().expect("invariant");
    }

    #[test]
    fn test_refuses_readonly_and_non_owner_splice() {
        let mut table: ZcPageOwnershipTable<16> = ZcPageOwnershipTable::new();
        let ro_frame = PhysPageFrame::from_pfn(50);
        let other_frame = PhysPageFrame::from_pfn(51);

        table
            .register_frame(ro_frame, PD_SRC, PagePerm::ReadOnly)
            .expect("register ro");
        table
            .register_frame(other_frame, PD_THIRD, PagePerm::ReadWrite)
            .expect("register other");

        let mut pipe: ZcSplicePipe<4> = ZcSplicePipe::new(PD_SRC, PD_DST).expect("pipe");
        assert_eq!(
            pipe.splice_pages(&mut table, PD_SRC, PD_DST, &[SpliceFrameReq::full_page(ro_frame)]),
            Err(SpliceError::InvalidPermission {
                frame: ro_frame,
                perm: PagePerm::ReadOnly,
            })
        );
        assert_eq!(
            pipe.splice_pages(
                &mut table,
                PD_SRC,
                PD_DST,
                &[SpliceFrameReq::full_page(other_frame)]
            ),
            Err(SpliceError::NotFrameOwner(other_frame))
        );
        assert!(pipe.is_empty());
        assert_eq!(pipe.telemetry().bytes_spliced, 0);
        assert_eq!(pipe.telemetry().bytes_copied, 0);
    }

    #[test]
    fn test_atomic_batch_rollback_on_late_validation_failure() {
        let mut table: ZcPageOwnershipTable<16> = ZcPageOwnershipTable::new();
        let f0 = PhysPageFrame::from_pfn(10);
        let f1 = PhysPageFrame::from_pfn(11);
        let f2 = PhysPageFrame::from_pfn(12);
        let f3_unowned = PhysPageFrame::from_pfn(13);

        let e0 = table.register_frame(f0, PD_SRC, PagePerm::ReadWrite).expect("f0");
        let e1 = table.register_frame(f1, PD_SRC, PagePerm::ReadWrite).expect("f1");
        let e2 = table.register_frame(f2, PD_SRC, PagePerm::ReadWrite).expect("f2");
        table
            .register_frame(f3_unowned, PD_THIRD, PagePerm::ReadWrite)
            .expect("f3");

        let mut pipe: ZcSplicePipe<8> = ZcSplicePipe::new(PD_SRC, PD_DST).expect("pipe");
        let batch = [
            SpliceFrameReq::full_page(f0),
            SpliceFrameReq::full_page(f1),
            SpliceFrameReq::full_page(f2),
            SpliceFrameReq::full_page(f3_unowned),
        ];
        assert_eq!(
            pipe.splice_pages(&mut table, PD_SRC, PD_DST, &batch),
            Err(SpliceError::NotFrameOwner(f3_unowned))
        );

        // Zero partial mutations: f0..f2 remain ReadWrite in PD_SRC at their original epochs.
        assert!(pipe.is_empty());
        assert_eq!(table.get(f0).expect("f0").perm, PagePerm::ReadWrite);
        assert_eq!(table.get(f0).expect("f0").epoch, e0);
        assert_eq!(table.get(f1).expect("f1").perm, PagePerm::ReadWrite);
        assert_eq!(table.get(f1).expect("f1").epoch, e1);
        assert_eq!(table.get(f2).expect("f2").perm, PagePerm::ReadWrite);
        assert_eq!(table.get(f2).expect("f2").epoch, e2);
        assert_eq!(pipe.telemetry().bytes_spliced, 0);
        assert_eq!(pipe.telemetry().frames_spliced, 0);
    }

    #[test]
    fn test_offset_and_length_bounds_validation() {
        let mut table: ZcPageOwnershipTable<16> = ZcPageOwnershipTable::new();
        let f = PhysPageFrame::from_pfn(200);
        table
            .register_frame(f, PD_SRC, PagePerm::ReadWrite)
            .expect("register");

        let mut pipe: ZcSplicePipe<8> = ZcSplicePipe::new(PD_SRC, PD_DST).expect("pipe");

        // Zero-length slice rejected.
        assert_eq!(
            pipe.splice_pages(&mut table, PD_SRC, PD_DST, &[SpliceFrameReq::slice(f, 0, 0)]),
            Err(SpliceError::InvalidBounds {
                frame: f,
                offset: 0,
                len: 0,
            })
        );
        // Offset at page boundary rejected.
        assert_eq!(
            pipe.splice_pages(
                &mut table,
                PD_SRC,
                PD_DST,
                &[SpliceFrameReq::slice(f, PAGE_SIZE_4K_U32, 1)]
            ),
            Err(SpliceError::InvalidBounds {
                frame: f,
                offset: PAGE_SIZE_4K_U32,
                len: 1,
            })
        );
        // Slice overflowing 4 KiB page boundary rejected.
        assert_eq!(
            pipe.splice_pages(&mut table, PD_SRC, PD_DST, &[SpliceFrameReq::slice(f, 4000, 97)]),
            Err(SpliceError::InvalidBounds {
                frame: f,
                offset: 4000,
                len: 97,
            })
        );
        // u32 addition overflow rejected cleanly.
        assert_eq!(
            pipe.splice_pages(
                &mut table,
                PD_SRC,
                PD_DST,
                &[SpliceFrameReq::slice(f, 16, u32::MAX)]
            ),
            Err(SpliceError::InvalidBounds {
                frame: f,
                offset: 16,
                len: u32::MAX,
            })
        );

        // Exact tail byte (offset = 4095, len = 1) succeeds.
        pipe.splice_pages(&mut table, PD_SRC, PD_DST, &[SpliceFrameReq::slice(f, 4095, 1)])
            .expect("valid 1-byte tail slice");
        let desc = pipe.accept_splice(&mut table, PD_DST).expect("accept");
        assert_eq!(desc.offset, 4095);
        assert_eq!(desc.len, 1);
        assert_eq!(pipe.telemetry().bytes_spliced, 1);
        assert_eq!(pipe.telemetry().bytes_accepted, 1);
        assert_eq!(pipe.telemetry().bytes_copied, 0);
    }

    #[test]
    fn test_pipe_full_backpressure_and_ring_wraparound() {
        let mut table: ZcPageOwnershipTable<16> = ZcPageOwnershipTable::new();
        let mut i = 0;
        while i < 6 {
            table
                .register_frame(PhysPageFrame::from_pfn(300 + i), PD_SRC, PagePerm::ReadWrite)
                .expect("register");
            i += 1;
        }

        let mut pipe: ZcSplicePipe<4> = ZcSplicePipe::new(PD_SRC, PD_DST).expect("pipe");
        let batch4 = [
            SpliceFrameReq::full_page(PhysPageFrame::from_pfn(300)),
            SpliceFrameReq::full_page(PhysPageFrame::from_pfn(301)),
            SpliceFrameReq::full_page(PhysPageFrame::from_pfn(302)),
            SpliceFrameReq::full_page(PhysPageFrame::from_pfn(303)),
        ];
        pipe.splice_pages(&mut table, PD_SRC, PD_DST, &batch4)
            .expect("fill ring");
        assert!(pipe.is_full());
        assert_eq!(pipe.free_slots(), 0);

        // 5th frame triggers backpressure without modifying ownership.
        let f4 = PhysPageFrame::from_pfn(304);
        assert_eq!(
            pipe.splice_pages(&mut table, PD_SRC, PD_DST, &[SpliceFrameReq::full_page(f4)]),
            Err(SpliceError::PipeFull {
                available: 0,
                requested: 1,
            })
        );
        assert_eq!(pipe.telemetry().backpressure_events, 1);
        assert_eq!(table.get(f4).expect("f4").perm, PagePerm::ReadWrite);

        // Drain 2 frames to advance head, then enqueue 2 more across wraparound.
        assert_eq!(
            pipe.accept_splice(&mut table, PD_DST).expect("pop 300").frame,
            PhysPageFrame::from_pfn(300)
        );
        assert_eq!(
            pipe.accept_splice(&mut table, PD_DST).expect("pop 301").frame,
            PhysPageFrame::from_pfn(301)
        );
        assert_eq!(pipe.free_slots(), 2);

        let batch2 = [
            SpliceFrameReq::full_page(PhysPageFrame::from_pfn(304)),
            SpliceFrameReq::full_page(PhysPageFrame::from_pfn(305)),
        ];
        pipe.splice_pages(&mut table, PD_SRC, PD_DST, &batch2)
            .expect("wraparound enqueue");
        assert!(pipe.is_full());

        // Remaining 4 frames drain in exact FIFO order: 302, 303, 304, 305.
        let expected = [302u64, 303, 304, 305];
        let mut idx = 0;
        while idx < expected.len() {
            let desc = pipe.accept_splice(&mut table, PD_DST).expect("drain");
            assert_eq!(desc.frame, PhysPageFrame::from_pfn(expected[idx]));
            idx += 1;
        }
        assert!(pipe.is_empty());
        assert_eq!(pipe.accept_splice(&mut table, PD_DST), Err(SpliceError::PipeEmpty));
        table.verify_exclusive_rw_invariant().expect("invariant");
    }

    #[test]
    fn test_consumer_disconnect_returns_frames_zero_leaks() {
        let mut table: ZcPageOwnershipTable<16> = ZcPageOwnershipTable::new();
        let mut reqs = [SpliceFrameReq::full_page(PhysPageFrame::from_pfn(0)); 5];
        let mut i = 0;
        while i < 5 {
            let frame = PhysPageFrame::from_pfn(400 + i as u64);
            table
                .register_frame(frame, PD_SRC, PagePerm::ReadWrite)
                .expect("register");
            reqs[i] = SpliceFrameReq::slice(frame, 0, 2048);
            i += 1;
        }

        let mut pipe: ZcSplicePipe<8> = ZcSplicePipe::new(PD_SRC, PD_DST).expect("pipe");
        pipe.splice_pages(&mut table, PD_SRC, PD_DST, &reqs)
            .expect("splice 5");
        assert_eq!(table.count_by_perm(PagePerm::InTransit), 5);

        let report = pipe
            .disconnect_consumer(&mut table, RevokePolicy::ReturnToSource)
            .expect("disconnect");
        assert_eq!(report.frames_reclaimed, 5);
        assert_eq!(report.frames_returned_to_src, 5);
        assert_eq!(report.frames_quarantined, 0);
        assert_eq!(report.bytes_reclaimed, 5 * 2048);
        assert_eq!(pipe.state(), PipeState::ConsumerDisconnected);
        assert_eq!(pipe.in_flight(), 0);

        // Zero leaked frames: every frame is back in PD_SRC with ReadWrite.
        assert_eq!(table.count_by_perm(PagePerm::InTransit), 0);
        assert_eq!(table.count_by_perm(PagePerm::ReadWrite), 5);
        assert_eq!(table.count_by_pd(PD_SRC), 5);
        assert_eq!(table.count_by_pd(PD_DST), 0);
        table.verify_exclusive_rw_invariant().expect("invariant");

        // Closed pipe rejects further splices and accepts.
        assert_eq!(
            pipe.splice_pages(&mut table, PD_SRC, PD_DST, &reqs[..1]),
            Err(SpliceError::PipeClosed(PipeState::ConsumerDisconnected))
        );
        assert_eq!(
            pipe.accept_splice(&mut table, PD_DST),
            Err(SpliceError::PipeClosed(PipeState::ConsumerDisconnected))
        );
    }

    #[test]
    fn test_abort_splice_quarantines_and_zeroes_frames() {
        let mut table: ZcPageOwnershipTable<16> = ZcPageOwnershipTable::new();
        let mut reqs = [SpliceFrameReq::full_page(PhysPageFrame::from_pfn(0)); 4];
        let mut i = 0;
        while i < 4 {
            let frame = PhysPageFrame::from_pfn(500 + i as u64);
            table
                .register_frame(frame, PD_SRC, PagePerm::ReadWrite)
                .expect("register");
            reqs[i] = SpliceFrameReq::full_page(frame);
            i += 1;
        }

        let mut pipe: ZcSplicePipe<8> = ZcSplicePipe::new(PD_SRC, PD_DST).expect("pipe");
        pipe.splice_pages(&mut table, PD_SRC, PD_DST, &reqs)
            .expect("splice 4");

        let report = pipe
            .abort_splice(&mut table, RevokePolicy::QuarantineZeroed)
            .expect("abort with quarantine");
        assert_eq!(report.frames_reclaimed, 4);
        assert_eq!(report.frames_returned_to_src, 0);
        assert_eq!(report.frames_quarantined, 4);
        assert_eq!(report.bytes_reclaimed, 4 * PAGE_SIZE_4K as u64);
        assert_eq!(pipe.state(), PipeState::Aborted);
        assert_eq!(pipe.in_flight(), 0);
        assert_eq!(table.count_by_perm(PagePerm::InTransit), 0);
        assert_eq!(table.count_quarantined(), 4);
        assert_eq!(table.count_by_pd(KERNEL_QUARANTINE_PD), 4);

        let mut k = 0;
        while k < 4 {
            let frame = PhysPageFrame::from_pfn(500 + k as u64);
            let entry = table.get(frame).expect("quarantined entry");
            assert_eq!(entry.owner_pd, KERNEL_QUARANTINE_PD);
            assert_eq!(entry.perm, PagePerm::ReadOnly);
            assert!(entry.quarantined);
            assert!(entry.zeroed);
            k += 1;
        }
        table.verify_exclusive_rw_invariant().expect("invariant");

        // A new pipe cannot splice a quarantined frame.
        let mut pipe2: ZcSplicePipe<4> = ZcSplicePipe::new(PD_SRC, PD_DST).expect("pipe2");
        assert_eq!(
            pipe2.splice_pages(&mut table, PD_SRC, PD_DST, &reqs[..1]),
            Err(SpliceError::FrameQuarantined(PhysPageFrame::from_pfn(500)))
        );
    }

    #[test]
    fn test_revoke_in_transit_keeps_pipe_open_for_reuse() {
        let mut table: ZcPageOwnershipTable<8> = ZcPageOwnershipTable::new();
        let f = PhysPageFrame::from_pfn(600);
        table
            .register_frame(f, PD_SRC, PagePerm::ReadWrite)
            .expect("register");

        let mut pipe: ZcSplicePipe<4> = ZcSplicePipe::new(PD_SRC, PD_DST).expect("pipe");
        pipe.splice_pages(&mut table, PD_SRC, PD_DST, &[SpliceFrameReq::slice(f, 128, 512)])
            .expect("splice");

        let report = pipe
            .revoke_in_transit(&mut table, RevokePolicy::ReturnToSource)
            .expect("revoke");
        assert_eq!(report.frames_reclaimed, 1);
        assert_eq!(report.frames_returned_to_src, 1);
        assert_eq!(pipe.state(), PipeState::Open);
        assert!(pipe.is_empty());

        // Pipe remains open and can splice the returned frame again.
        pipe.splice_pages(&mut table, PD_SRC, PD_DST, &[SpliceFrameReq::slice(f, 0, 1024)])
            .expect("re-splice");
        let desc = pipe.accept_splice(&mut table, PD_DST).expect("accept");
        assert_eq!(desc.len, 1024);
        assert_eq!(table.get(f).expect("entry").owner_pd, PD_DST);
        table.verify_exclusive_rw_invariant().expect("invariant");
    }

    #[test]
    fn test_pd_mismatch_and_invalid_pipe_construction() {
        assert_eq!(
            ZcSplicePipe::<4>::new(PD_SRC, PD_SRC).unwrap_err(),
            SpliceError::SameProtectionDomain
        );
        assert_eq!(
            ZcSplicePipe::<4>::new(KERNEL_QUARANTINE_PD, PD_DST).unwrap_err(),
            SpliceError::InvalidPd
        );
        assert_eq!(
            ZcSplicePipe::<4>::new(PD_SRC, KERNEL_QUARANTINE_PD).unwrap_err(),
            SpliceError::InvalidPd
        );
        assert_eq!(
            PhysPageFrame::from_phys_addr(0x1001),
            Err(SpliceError::UnalignedPhysAddr(0x1001))
        );

        let mut table: ZcPageOwnershipTable<8> = ZcPageOwnershipTable::new();
        let f = PhysPageFrame::from_pfn(700);
        table
            .register_frame(f, PD_SRC, PagePerm::ReadWrite)
            .expect("register");

        let mut pipe: ZcSplicePipe<4> = ZcSplicePipe::new(PD_SRC, PD_DST).expect("pipe");
        assert_eq!(
            pipe.splice_pages(&mut table, PD_THIRD, PD_DST, &[SpliceFrameReq::full_page(f)]),
            Err(SpliceError::PdMismatch)
        );
        assert_eq!(
            pipe.splice_pages(&mut table, PD_SRC, PD_THIRD, &[SpliceFrameReq::full_page(f)]),
            Err(SpliceError::PdMismatch)
        );
        assert_eq!(
            pipe.splice_pages(&mut table, PD_SRC, PD_DST, &[]),
            Err(SpliceError::EmptyBatch)
        );

        pipe.splice_pages(&mut table, PD_SRC, PD_DST, &[SpliceFrameReq::full_page(f)])
            .expect("valid splice");
        assert_eq!(
            pipe.accept_splice(&mut table, PD_THIRD),
            Err(SpliceError::PdMismatch)
        );
        assert_eq!(pipe.peek().expect("still at head").frame, f);
    }

    #[test]
    fn test_telemetry_bytes_spliced_vs_bytes_copied_invariant() {
        let mut table: ZcPageOwnershipTable<16> = ZcPageOwnershipTable::new();
        let f1 = PhysPageFrame::from_pfn(801);
        let f2 = PhysPageFrame::from_pfn(802);
        let f3 = PhysPageFrame::from_pfn(803);
        table.register_frame(f1, PD_SRC, PagePerm::ReadWrite).expect("f1");
        table.register_frame(f2, PD_SRC, PagePerm::ReadWrite).expect("f2");
        table.register_frame(f3, PD_SRC, PagePerm::ReadWrite).expect("f3");

        let mut pipe: ZcSplicePipe<2> = ZcSplicePipe::new(PD_SRC, PD_DST).expect("pipe");
        pipe.splice_pages(
            &mut table,
            PD_SRC,
            PD_DST,
            &[
                SpliceFrameReq::slice(f1, 0, 1500),
                SpliceFrameReq::slice(f2, 100, 2500),
            ],
        )
        .expect("splice 2");

        // Trigger backpressure with f3.
        assert_eq!(
            pipe.splice_pages(&mut table, PD_SRC, PD_DST, &[SpliceFrameReq::full_page(f3)]),
            Err(SpliceError::PipeFull {
                available: 0,
                requested: 1,
            })
        );

        // Accept f1, then revoke f2 via quarantine.
        let accepted = pipe.accept_splice(&mut table, PD_DST).expect("accept f1");
        assert_eq!(accepted.len, 1500);

        let report = pipe
            .abort_splice(&mut table, RevokePolicy::QuarantineZeroed)
            .expect("abort");
        assert_eq!(report.frames_quarantined, 1);

        let t = pipe.telemetry();
        assert_eq!(t.bytes_spliced, 4000);
        assert_eq!(t.bytes_accepted, 1500);
        assert_eq!(t.bytes_copied, 0);
        assert_eq!(t.frames_spliced, 2);
        assert_eq!(t.frames_accepted, 1);
        assert_eq!(t.frames_returned_to_src, 0);
        assert_eq!(t.frames_quarantined, 1);
        assert_eq!(t.backpressure_events, 1);
        table.verify_exclusive_rw_invariant().expect("invariant");
    }
}
