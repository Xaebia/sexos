// SPDX-License-Identifier: GPL-3.0-only
//! KaPilot-style Pillar 3 Vericoding formal proofs for SexOS kernel invariants.
//!
//! Standalone `#![forbid(unsafe_code)]` verification suite providing BOTH:
//! - 6 `#[cfg(kani)] #[kani::proof]` symbolic CBMC harnesses with tight
//!   `#[kani::unwind(...)]` bounds, and
//! - 18 exhaustive host `#[test]` bounded & counterexample-rejecting negative
//!   proofs.
//!
//! Covered SexOS kernel invariants:
//! 1. **Capability Table Generation & ABA Revocation Soundness:**
//!    Allocating, revoking, and reusing a slot strictly increments its
//!    generation counter (never wrapping to `0`) and cleanly retires the slot
//!    upon generation saturation, preventing any stale handle `(slot, old_gen)`
//!    from authorizing access or revoking a successor occupant (zero ABA).
//! 2. **IPC v2 Lock-Free SPSC Ring Buffer Safety:**
//!    Across arbitrary `u64` monotonic `head`/`tail` cursors (including
//!    `u64::MAX -> 0` wraparound) and power-of-2 capacities, maintains
//!    `len = tail.wrapping_sub(head) <= CAP`, never overwrites unread messages,
//!    preserves strict FIFO ordering, and never indexes out of bounds.
//! 3. **IOMMU DMA Loan Non-Overlap & Accounting Conservation:**
//!    Strictly rejects zero-length, `u64` address wraparound, misaligned
//!    base/length, overlapping (including unsorted inserts), and cap-exceeding
//!    IOVA `[base, base + len)` loans, while conserving exact accounting
//!    (`total_lent_bytes == sum(active loans)`) across all lend/return/revoke
//!    sequences.

#![forbid(unsafe_code)]
#![allow(unexpected_cfgs)]

// ============================================================================
// Invariant 1: Capability Table Generation & ABA Revocation Soundness
// ============================================================================

pub mod cap_table {
    /// Rights bitmask mirroring SexOS v2 object capabilities.
    pub const RIGHT_READ: u32 = 1 << 0;
    pub const RIGHT_WRITE: u32 = 1 << 1;
    pub const RIGHT_GRANT: u32 = 1 << 2;
    pub const RIGHT_CALL: u32 = 1 << 3;
    pub const RIGHT_RECEIVE: u32 = 1 << 4;
    pub const RIGHTS_ALL: u32 =
        RIGHT_READ | RIGHT_WRITE | RIGHT_GRANT | RIGHT_CALL | RIGHT_RECEIVE;

    /// Unforgeable handle naming a slot and the exact generation at mint time.
    /// Generation `0` is reserved and can never be live.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct CapHandle {
        pub slot: u16,
        pub generation: u32,
    }

    /// Authority payload stored inline in a live capability slot.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct CapEntry {
        pub owner_domain: u32,
        pub object_id: u64,
        pub rights: u32,
    }

    /// Lifecycle state of a single capability slot.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum SlotState {
        /// Available for allocation with `next_gen` (`1 <= next_gen <= max_gen`).
        Free { next_gen: u32 },
        /// Currently live at `gen` (`1 <= gen <= max_gen`).
        Live { gen: u32, entry: CapEntry },
        /// Permanently retired after revoking at `max_gen`; never reallocated.
        Retired,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum CapError {
        ZeroGeneration,
        InvalidSlot,
        InvalidRights,
        SlotOccupied,
        SlotRetired,
        TableFull,
        StaleGeneration,
        RevokedOrFree,
        InsufficientRights,
    }

    /// Fixed-capacity kernel capability table with monotonic per-slot
    /// generations and saturation retirement (zero ABA).
    #[derive(Clone, Debug)]
    pub struct CapTable<const SLOTS: usize> {
        slots: [SlotState; SLOTS],
        max_gen: u32,
        live_count: usize,
        retired_count: usize,
    }

    impl<const SLOTS: usize> CapTable<SLOTS> {
        const ASSERT_SLOTS_FIT_U16: () = assert!(
            SLOTS <= (u16::MAX as usize) + 1,
            "CapTable slot count must fit in u16"
        );

        /// Create a new table using the full `u32::MAX` generation space.
        pub const fn new() -> Self {
            Self::with_max_gen(u32::MAX)
        }

        /// Create a new table with an explicit saturation bound `max_gen >= 1`.
        /// Panics if `max_gen == 0` because generation `0` is never valid.
        pub const fn with_max_gen(max_gen: u32) -> Self {
            let () = Self::ASSERT_SLOTS_FIT_U16;
            assert!(max_gen >= 1, "max_gen must be >= 1");
            Self {
                slots: [SlotState::Free { next_gen: 1 }; SLOTS],
                max_gen,
                live_count: 0,
                retired_count: 0,
            }
        }

        pub const fn max_gen(&self) -> u32 {
            self.max_gen
        }

        pub const fn live_count(&self) -> usize {
            self.live_count
        }

        pub const fn retired_count(&self) -> usize {
            self.retired_count
        }

        pub fn slot_state(&self, slot: usize) -> Option<SlotState> {
            self.slots.get(slot).copied()
        }

        /// Monotonic generation watermark for `slot`:
        /// - `Free { next_gen }` -> `next_gen`
        /// - `Live { gen, .. }` -> `gen`
        /// - `Retired` -> `max_gen`
        pub fn slot_generation_watermark(&self, slot: usize) -> Option<u32> {
            match self.slots.get(slot)? {
                SlotState::Free { next_gen } => Some(*next_gen),
                SlotState::Live { gen, .. } => Some(*gen),
                SlotState::Retired => Some(self.max_gen),
            }
        }

        /// Allocate a capability in the first available free slot.
        pub fn alloc(
            &mut self,
            owner_domain: u32,
            object_id: u64,
            rights: u32,
        ) -> Result<CapHandle, CapError> {
            if rights == 0 || (rights & !RIGHTS_ALL) != 0 {
                return Err(CapError::InvalidRights);
            }
            let mut idx = 0;
            while idx < SLOTS {
                if let SlotState::Free { next_gen } = self.slots[idx] {
                    debug_assert!(next_gen >= 1 && next_gen <= self.max_gen);
                    self.slots[idx] = SlotState::Live {
                        gen: next_gen,
                        entry: CapEntry {
                            owner_domain,
                            object_id,
                            rights,
                        },
                    };
                    self.live_count += 1;
                    return Ok(CapHandle {
                        slot: idx as u16,
                        generation: next_gen,
                    });
                }
                idx += 1;
            }
            Err(CapError::TableFull)
        }

        /// Allocate a capability at an explicit slot index.
        pub fn alloc_at(
            &mut self,
            slot: usize,
            owner_domain: u32,
            object_id: u64,
            rights: u32,
        ) -> Result<CapHandle, CapError> {
            if rights == 0 || (rights & !RIGHTS_ALL) != 0 {
                return Err(CapError::InvalidRights);
            }
            let state = self.slots.get(slot).copied().ok_or(CapError::InvalidSlot)?;
            match state {
                SlotState::Free { next_gen } => {
                    debug_assert!(next_gen >= 1 && next_gen <= self.max_gen);
                    self.slots[slot] = SlotState::Live {
                        gen: next_gen,
                        entry: CapEntry {
                            owner_domain,
                            object_id,
                            rights,
                        },
                    };
                    self.live_count += 1;
                    Ok(CapHandle {
                        slot: slot as u16,
                        generation: next_gen,
                    })
                }
                SlotState::Live { .. } => Err(CapError::SlotOccupied),
                SlotState::Retired => Err(CapError::SlotRetired),
            }
        }

        /// Validate `handle` and verify `required_rights` are all held.
        pub fn authorize(
            &self,
            handle: CapHandle,
            required_rights: u32,
        ) -> Result<CapEntry, CapError> {
            if handle.generation == 0 {
                return Err(CapError::ZeroGeneration);
            }
            let idx = handle.slot as usize;
            let state = self.slots.get(idx).copied().ok_or(CapError::InvalidSlot)?;
            match state {
                SlotState::Live { gen, entry } => {
                    if gen != handle.generation {
                        return Err(CapError::StaleGeneration);
                    }
                    if (entry.rights & required_rights) != required_rights {
                        return Err(CapError::InsufficientRights);
                    }
                    Ok(entry)
                }
                SlotState::Free { .. } => Err(CapError::RevokedOrFree),
                SlotState::Retired => Err(CapError::SlotRetired),
            }
        }

        /// Derive an attenuated capability from `parent`. Requires `RIGHT_GRANT`
        /// and strictly enforces `new_rights ⊆ parent.rights` (never widens).
        pub fn derive(
            &mut self,
            parent: CapHandle,
            new_owner_domain: u32,
            new_rights: u32,
        ) -> Result<CapHandle, CapError> {
            let parent_entry = self.authorize(parent, RIGHT_GRANT)?;
            if new_rights == 0 || (new_rights & !parent_entry.rights) != 0 {
                return Err(CapError::InvalidRights);
            }
            self.alloc(new_owner_domain, parent_entry.object_id, new_rights)
        }

        /// Revoke a live capability by exact handle `(slot, generation)`.
        ///
        /// A stale handle can never revoke a newer occupant of the same slot.
        /// Upon revocation:
        /// - If `gen < max_gen`, the slot transitions to `Free { next_gen: gen + 1 }`.
        /// - If `gen == max_gen`, the slot transitions to `Retired` and never wraps.
        pub fn revoke(&mut self, handle: CapHandle) -> Result<CapEntry, CapError> {
            if handle.generation == 0 {
                return Err(CapError::ZeroGeneration);
            }
            let idx = handle.slot as usize;
            let state = self.slots.get(idx).copied().ok_or(CapError::InvalidSlot)?;
            match state {
                SlotState::Live { gen, entry } => {
                    if gen != handle.generation {
                        return Err(CapError::StaleGeneration);
                    }
                    self.live_count -= 1;
                    if gen < self.max_gen {
                        self.slots[idx] = SlotState::Free { next_gen: gen + 1 };
                    } else {
                        self.slots[idx] = SlotState::Retired;
                        self.retired_count += 1;
                    }
                    Ok(entry)
                }
                SlotState::Free { .. } => Err(CapError::RevokedOrFree),
                SlotState::Retired => Err(CapError::SlotRetired),
            }
        }

        /// Full structural invariant check over every slot.
        pub fn check_invariants(&self) -> bool {
            if self.max_gen == 0 {
                return false;
            }
            let mut live = 0usize;
            let mut retired = 0usize;
            let mut idx = 0usize;
            while idx < SLOTS {
                match self.slots[idx] {
                    SlotState::Free { next_gen } => {
                        if next_gen == 0 || next_gen > self.max_gen {
                            return false;
                        }
                    }
                    SlotState::Live { gen, entry } => {
                        if gen == 0
                            || gen > self.max_gen
                            || entry.rights == 0
                            || (entry.rights & !RIGHTS_ALL) != 0
                        {
                            return false;
                        }
                        live += 1;
                    }
                    SlotState::Retired => {
                        retired += 1;
                    }
                }
                idx += 1;
            }
            live == self.live_count
                && retired == self.retired_count
                && live + retired <= SLOTS
        }
    }
}

// ============================================================================
// Invariant 2: IPC v2 Lock-Free SPSC Ring Buffer Safety
// ============================================================================

pub mod ipc_spsc {
    /// Fixed-size IPC v2 message payload carried across the SPSC ring.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct IpcMsg {
        pub tag: u32,
        pub payload: u64,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum IpcRingError {
        Full,
    }

    /// Lock-free single-producer single-consumer IPC v2 ring buffer with
    /// monotonic `u64` `head`/`tail` cursors and power-of-2 capacity `CAP`.
    ///
    /// Because `CAP` is a power of 2, `CAP` divides `2^64`. Therefore:
    /// - `(pos & (CAP - 1))` advances seamlessly across `u64::MAX -> 0` with
    ///   zero slot discontinuity, and
    /// - `tail.wrapping_sub(head)` yields the exact occupancy `<= CAP` even
    ///   while `tail` has wrapped past `u64::MAX` and `head` has not.
    #[derive(Clone, Debug)]
    pub struct IpcSpscRing<const CAP: usize> {
        slots: [Option<IpcMsg>; CAP],
        head: u64,
        tail: u64,
    }

    impl<const CAP: usize> IpcSpscRing<CAP> {
        const ASSERT_POWER_OF_TWO: () = assert!(
            CAP > 0 && (CAP & (CAP - 1)) == 0,
            "IpcSpscRing capacity must be a non-zero power of two"
        );
        const MASK: u64 = {
            let () = Self::ASSERT_POWER_OF_TWO;
            (CAP as u64) - 1
        };

        /// Construct an empty ring starting at cursor `0`.
        pub const fn new() -> Self {
            Self::with_initial_cursor(0)
        }

        /// Construct an empty ring initialized at an arbitrary monotonic `u64`
        /// cursor (enables direct symbolic/bounded verification across
        /// `u64::MAX` wraparound).
        pub const fn with_initial_cursor(start: u64) -> Self {
            let () = Self::ASSERT_POWER_OF_TWO;
            Self {
                slots: [None; CAP],
                head: start,
                tail: start,
            }
        }

        pub const fn capacity(&self) -> usize {
            CAP
        }

        pub const fn head(&self) -> u64 {
            self.head
        }

        pub const fn tail(&self) -> u64 {
            self.tail
        }

        /// Map any monotonic `u64` cursor to its in-bounds slot index `< CAP`.
        pub const fn slot_index(pos: u64) -> usize {
            (pos & Self::MASK) as usize
        }

        /// Number of unread messages currently queued (`tail.wrapping_sub(head)`).
        pub const fn len(&self) -> usize {
            self.tail.wrapping_sub(self.head) as usize
        }

        pub const fn is_empty(&self) -> bool {
            self.head == self.tail
        }

        pub const fn is_full(&self) -> bool {
            self.tail.wrapping_sub(self.head) >= CAP as u64
        }

        /// Enqueue a message at `tail`, returning the slot index written.
        /// Never overwrites an unread message and never accesses out of bounds.
        pub fn enqueue(&mut self, msg: IpcMsg) -> Result<usize, IpcRingError> {
            let dist = self.tail.wrapping_sub(self.head);
            if dist >= CAP as u64 {
                return Err(IpcRingError::Full);
            }
            let idx = Self::slot_index(self.tail);
            assert!(idx < CAP, "slot index out of bounds");
            assert!(
                self.slots[idx].is_none(),
                "SPSC ring invariant violation: unread slot would be overwritten"
            );
            self.slots[idx] = Some(msg);
            self.tail = self.tail.wrapping_add(1);
            Ok(idx)
        }

        /// Dequeue the oldest unread message in strict FIFO order.
        pub fn dequeue(&mut self) -> Option<IpcMsg> {
            if self.head == self.tail {
                return None;
            }
            let idx = Self::slot_index(self.head);
            assert!(idx < CAP, "slot index out of bounds");
            let msg = self.slots[idx].take();
            assert!(
                msg.is_some(),
                "SPSC ring invariant violation: live head slot was empty"
            );
            self.head = self.head.wrapping_add(1);
            msg
        }

        /// Inspect the oldest unread message without advancing `head`.
        pub fn peek(&self) -> Option<IpcMsg> {
            if self.head == self.tail {
                return None;
            }
            let idx = Self::slot_index(self.head);
            self.slots[idx]
        }

        /// Full structural invariant check:
        /// 1. `dist = tail.wrapping_sub(head) <= CAP`
        /// 2. Every live cursor position `[head, tail)` holds `Some(_)`
        /// 3. Every free cursor position `[tail, head + CAP)` holds `None`
        /// 4. When `!is_full()`, the next write slot is `None` (no overwrite).
        pub fn check_invariants(&self) -> bool {
            let dist = self.tail.wrapping_sub(self.head);
            if dist > CAP as u64 {
                return false;
            }
            let mut occupied = 0usize;
            let mut k = 0usize;
            while k < CAP {
                let idx = Self::slot_index(self.head.wrapping_add(k as u64));
                if idx >= CAP {
                    return false;
                }
                let expected_live = (k as u64) < dist;
                match self.slots[idx] {
                    Some(_) => {
                        if !expected_live {
                            return false;
                        }
                        occupied += 1;
                    }
                    None => {
                        if expected_live {
                            return false;
                        }
                    }
                }
                k += 1;
            }
            let next_write_safe =
                dist == CAP as u64 || self.slots[Self::slot_index(self.tail)].is_none();
            occupied == dist as usize && next_write_safe
        }
    }
}

// ============================================================================
// Invariant 3: IOMMU DMA Loan Non-Overlap & Accounting Conservation
// ============================================================================

pub mod iommu_loan {
    /// Standard 4 KiB IOMMU page granularity.
    pub const IOVA_PAGE_SIZE: u64 = 4096;

    /// An active half-open IOVA DMA loan `[base, base + len)`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct DmaLoan {
        pub id: u64,
        pub owner_domain: u32,
        pub base: u64,
        pub len: u64,
    }

    impl DmaLoan {
        /// Checked exclusive upper bound `base + len`.
        pub const fn end(&self) -> Option<u64> {
            self.base.checked_add(self.len)
        }

        /// True iff validated half-open interval `self` overlaps `[other_base, other_end)`.
        pub fn overlaps_range(&self, other_base: u64, other_end: u64) -> bool {
            let Some(self_end) = self.end() else {
                return true;
            };
            self.base < other_end && other_base < self_end
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum DmaLoanError {
        ZeroLength,
        MisalignedBase,
        MisalignedLength,
        AddressOverflow,
        CapExceeded,
        OverlappingRange,
        TableFull,
        LoanNotFound,
        OwnerMismatch,
    }

    /// Fixed-capacity IOMMU DMA loan table enforcing page alignment, no `u64`
    /// wraparound, pairwise non-overlap across arbitrary unsorted inserts,
    /// budget cap compliance, and exact byte accounting conservation.
    #[derive(Clone, Debug)]
    pub struct IommuLoanTable<const MAX_LOANS: usize> {
        loans: [Option<DmaLoan>; MAX_LOANS],
        max_bytes_cap: u64,
        total_lent_bytes: u64,
        active_count: usize,
        next_loan_id: u64,
    }

    impl<const MAX_LOANS: usize> IommuLoanTable<MAX_LOANS> {
        pub const fn new(max_bytes_cap: u64) -> Self {
            Self {
                loans: [None; MAX_LOANS],
                max_bytes_cap,
                total_lent_bytes: 0,
                active_count: 0,
                next_loan_id: 1,
            }
        }

        pub const fn max_bytes_cap(&self) -> u64 {
            self.max_bytes_cap
        }

        pub const fn total_lent_bytes(&self) -> u64 {
            self.total_lent_bytes
        }

        pub const fn active_count(&self) -> usize {
            self.active_count
        }

        pub fn loan_at(&self, idx: usize) -> Option<DmaLoan> {
            *self.loans.get(idx)?
        }

        /// Lend IOVA range `[base, base + len)` to `owner_domain`.
        ///
        /// Validation is atomic: on any `Err(_)`, table state is untouched.
        pub fn lend(
            &mut self,
            owner_domain: u32,
            base: u64,
            len: u64,
        ) -> Result<DmaLoan, DmaLoanError> {
            if len == 0 {
                return Err(DmaLoanError::ZeroLength);
            }
            if base % IOVA_PAGE_SIZE != 0 {
                return Err(DmaLoanError::MisalignedBase);
            }
            if len % IOVA_PAGE_SIZE != 0 {
                return Err(DmaLoanError::MisalignedLength);
            }
            let end = base.checked_add(len).ok_or(DmaLoanError::AddressOverflow)?;

            let new_total = self
                .total_lent_bytes
                .checked_add(len)
                .ok_or(DmaLoanError::CapExceeded)?;
            if new_total > self.max_bytes_cap {
                return Err(DmaLoanError::CapExceeded);
            }

            // Scan all slots regardless of address ordering to enforce strict
            // pairwise non-overlap even under arbitrary unsorted inserts.
            let mut free_slot: Option<usize> = None;
            let mut i = 0usize;
            while i < MAX_LOANS {
                match self.loans[i] {
                    Some(existing) => {
                        if existing.overlaps_range(base, end) {
                            return Err(DmaLoanError::OverlappingRange);
                        }
                    }
                    None => {
                        if free_slot.is_none() {
                            free_slot = Some(i);
                        }
                    }
                }
                i += 1;
            }

            let slot = free_slot.ok_or(DmaLoanError::TableFull)?;
            let loan = DmaLoan {
                id: self.next_loan_id,
                owner_domain,
                base,
                len,
            };
            self.next_loan_id = self.next_loan_id.wrapping_add(1);
            if self.next_loan_id == 0 {
                self.next_loan_id = 1;
            }
            self.loans[slot] = Some(loan);
            self.total_lent_bytes = new_total;
            self.active_count += 1;
            Ok(loan)
        }

        /// Return a specific active DMA loan belonging to `owner_domain`.
        pub fn return_loan(
            &mut self,
            loan_id: u64,
            owner_domain: u32,
        ) -> Result<DmaLoan, DmaLoanError> {
            let mut i = 0usize;
            while i < MAX_LOANS {
                if let Some(existing) = self.loans[i] {
                    if existing.id == loan_id {
                        if existing.owner_domain != owner_domain {
                            return Err(DmaLoanError::OwnerMismatch);
                        }
                        self.loans[i] = None;
                        self.active_count -= 1;
                        self.total_lent_bytes = self
                            .total_lent_bytes
                            .checked_sub(existing.len)
                            .expect("accounting conservation invariant violated");
                        return Ok(existing);
                    }
                }
                i += 1;
            }
            Err(DmaLoanError::LoanNotFound)
        }

        /// Revoke every active loan owned by `owner_domain`, returning
        /// `(revoked_count, revoked_bytes)`.
        pub fn revoke_domain(&mut self, owner_domain: u32) -> (usize, u64) {
            let mut count = 0usize;
            let mut bytes = 0u64;
            let mut i = 0usize;
            while i < MAX_LOANS {
                if let Some(existing) = self.loans[i] {
                    if existing.owner_domain == owner_domain {
                        self.loans[i] = None;
                        self.active_count -= 1;
                        self.total_lent_bytes = self
                            .total_lent_bytes
                            .checked_sub(existing.len)
                            .expect("accounting conservation invariant violated");
                        count += 1;
                        bytes += existing.len;
                    }
                }
                i += 1;
            }
            (count, bytes)
        }

        /// Revoke all active loans across every domain.
        pub fn revoke_all(&mut self) -> (usize, u64) {
            let mut count = 0usize;
            let mut bytes = 0u64;
            let mut i = 0usize;
            while i < MAX_LOANS {
                if let Some(existing) = self.loans[i] {
                    self.loans[i] = None;
                    self.active_count -= 1;
                    self.total_lent_bytes = self
                        .total_lent_bytes
                        .checked_sub(existing.len)
                        .expect("accounting conservation invariant violated");
                    count += 1;
                    bytes += existing.len;
                }
                i += 1;
            }
            (count, bytes)
        }

        /// Independently recompute the exact byte sum of all active loans.
        pub fn recomputed_lent_bytes(&self) -> Option<u64> {
            let mut sum = 0u64;
            let mut i = 0usize;
            while i < MAX_LOANS {
                if let Some(loan) = self.loans[i] {
                    sum = sum.checked_add(loan.len)?;
                }
                i += 1;
            }
            Some(sum)
        }

        /// Full structural & accounting conservation invariant check:
        /// - Every active loan is non-zero, page-aligned, and overflow-free.
        /// - All active loans are pairwise disjoint (`i < j`).
        /// - `active_count` equals the exact number of `Some` entries.
        /// - `total_lent_bytes` equals the exact sum of active loan lengths
        ///   and never exceeds `max_bytes_cap`.
        pub fn check_invariants(&self) -> bool {
            let mut count = 0usize;
            let mut sum = 0u64;
            let mut i = 0usize;
            while i < MAX_LOANS {
                if let Some(a) = self.loans[i] {
                    if a.len == 0
                        || a.base % IOVA_PAGE_SIZE != 0
                        || a.len % IOVA_PAGE_SIZE != 0
                    {
                        return false;
                    }
                    let Some(a_end) = a.end() else {
                        return false;
                    };
                    let Some(next_sum) = sum.checked_add(a.len) else {
                        return false;
                    };
                    sum = next_sum;
                    count += 1;

                    let mut j = i + 1;
                    while j < MAX_LOANS {
                        if let Some(b) = self.loans[j] {
                            let Some(b_end) = b.end() else {
                                return false;
                            };
                            if a.base < b_end && b.base < a_end {
                                return false;
                            }
                        }
                        j += 1;
                    }
                }
                i += 1;
            }
            count == self.active_count
                && sum == self.total_lent_bytes
                && self.total_lent_bytes <= self.max_bytes_cap
        }
    }
}

// ============================================================================
// Kani Symbolic Verification Harnesses (6 harnesses, tight unwind bounds)
// ============================================================================

#[cfg(kani)]
pub mod kani_proofs {
    use super::cap_table::*;
    use super::iommu_loan::*;
    use super::ipc_spsc::*;

    /// Harness 1: Capability slot reuse strictly increments generation and
    /// guarantees zero ABA across arbitrary symbolic alloc/revoke/reuse steps.
    #[kani::proof]
    #[kani::unwind(10)]
    pub fn kani_cap_aba_revocation_and_reuse_soundness() {
        let max_gen: u32 = kani::any();
        kani::assume(max_gen >= 1);
        let mut table = CapTable::<4>::with_max_gen(max_gen);

        let mut revoked: [Option<CapHandle>; 6] = [None; 6];
        let mut revoked_len = 0usize;
        let mut live_handles: [Option<CapHandle>; 4] = [None; 4];

        let mut step = 0usize;
        while step < 6 {
            let slot: usize = kani::any();
            kani::assume(slot < 4);
            let wm_before = table.slot_generation_watermark(slot).unwrap();

            if kani::any::<bool>() {
                // Attempt allocation at `slot`.
                let owner: u32 = kani::any();
                let obj: u64 = kani::any();
                let raw_rights: u32 = kani::any();
                let rights = (raw_rights & RIGHTS_ALL) | RIGHT_READ;

                let prev_handle = live_handles[slot];
                match table.alloc_at(slot, owner, obj, rights) {
                    Ok(h) => {
                        assert!(h.slot as usize == slot);
                        assert!(h.generation >= 1 && h.generation <= max_gen);
                        assert!(h.generation == wm_before);
                        assert!(prev_handle.is_none());
                        // Must authorize immediately with matching handle.
                        let entry = table.authorize(h, RIGHT_READ).unwrap();
                        assert!(entry.owner_domain == owner && entry.object_id == obj);
                        live_handles[slot] = Some(h);
                    }
                    Err(CapError::SlotOccupied) => {
                        assert!(prev_handle.is_some());
                    }
                    Err(CapError::SlotRetired) => {
                        assert!(prev_handle.is_none());
                        assert!(table.slot_state(slot) == Some(SlotState::Retired));
                    }
                    Err(_) => panic!("unexpected alloc_at error for valid slot and rights"),
                }
            } else if let Some(h) = live_handles[slot] {
                // Revoke live handle and record it for ongoing ABA checks.
                let res = table.revoke(h);
                assert!(res.is_ok());
                live_handles[slot] = None;
                revoked[revoked_len] = Some(h);
                revoked_len += 1;

                // Generation watermark must strictly advance unless retired.
                match table.slot_state(slot).unwrap() {
                    SlotState::Free { next_gen } => {
                        assert!(next_gen == h.generation + 1);
                        assert!(next_gen != 0);
                    }
                    SlotState::Retired => {
                        assert!(h.generation == max_gen);
                    }
                    SlotState::Live { .. } => panic!("revoked slot remained live"),
                }
            }

            let wm_after = table.slot_generation_watermark(slot).unwrap();
            assert!(wm_after >= wm_before);

            // Zero generation handle is never live.
            let zero_h = CapHandle {
                slot: slot as u16,
                generation: 0,
            };
            assert_eq!(
                table.authorize(zero_h, RIGHT_READ),
                Err(CapError::ZeroGeneration)
            );

            // Every previously revoked handle must fail BOTH authorize and revoke.
            let mut r = 0usize;
            while r < revoked_len {
                let stale = revoked[r].unwrap();
                assert!(table.authorize(stale, RIGHT_READ).is_err());
                assert!(table.revoke(stale).is_err());
                r += 1;
            }

            assert!(table.check_invariants());
            step += 1;
        }
    }

    /// Harness 2: Generation saturation cleanly retires a capability slot
    /// rather than wrapping to `0`, and rejects all past or arbitrary handles.
    #[kani::proof]
    #[kani::unwind(8)]
    pub fn kani_cap_generation_saturation_retires_cleanly() {
        let max_gen: u32 = kani::any();
        kani::assume(max_gen >= 1 && max_gen <= 4);

        let slot: usize = kani::any();
        kani::assume(slot < 4);

        let mut table = CapTable::<4>::with_max_gen(max_gen);
        let mut expected_gen = 1u32;
        let mut expected_retired = 0usize;

        while expected_gen <= max_gen {
            let owner: u32 = kani::any();
            let obj: u64 = kani::any();
            let h = table
                .alloc_at(slot, owner, obj, RIGHT_READ | RIGHT_GRANT)
                .unwrap();
            assert_eq!(h.generation, expected_gen);
            assert!(h.generation != 0);

            // Derive narrows rights and never widens.
            let wanted: u32 = kani::any();
            let child = table.derive(h, owner, wanted);
            match child {
                Ok(ch) => {
                    assert!(wanted != 0 && (wanted & !(RIGHT_READ | RIGHT_GRANT)) == 0);
                    assert!(table.revoke(ch).is_ok());
                    if ch.generation == max_gen {
                        expected_retired += 1;
                    }
                }
                Err(CapError::InvalidRights) => {
                    assert!(wanted == 0 || (wanted & !(RIGHT_READ | RIGHT_GRANT)) != 0);
                }
                Err(_) => panic!("unexpected derive failure with free slots available"),
            }

            assert!(table.revoke(h).is_ok());
            if h.generation == max_gen {
                expected_retired += 1;
            }
            assert!(table.authorize(h, RIGHT_READ).is_err());
            expected_gen += 1;
        }

        // Slot must now be permanently retired, never wrapped to 0 or 1.
        assert_eq!(table.slot_state(slot), Some(SlotState::Retired));
        assert_eq!(table.retired_count(), expected_retired);
        assert!(table.retired_count() >= 1);
        assert_eq!(
            table.alloc_at(slot, 1, 1, RIGHT_READ),
            Err(CapError::SlotRetired)
        );

        // No arbitrary generation (including 0, 1, max_gen, u32::MAX) can authorize.
        let probe_gen: u32 = kani::any();
        let probe = CapHandle {
            slot: slot as u16,
            generation: probe_gen,
        };
        assert!(table.authorize(probe, RIGHT_READ).is_err());
        assert!(table.revoke(probe).is_err());
        assert!(table.check_invariants());
    }

    /// Harness 3: IPC v2 SPSC ring preserves strict FIFO order, exact length
    /// `tail.wrapping_sub(head) <= CAP`, zero unread overwrites, and in-bounds
    /// indexing from ANY `u64` initial cursor (including `u64::MAX` wraparound).
    #[kani::proof]
    #[kani::unwind(10)]
    pub fn kani_ipc_spsc_fifo_and_wraparound_safety() {
        const CAP: usize = 4;
        let start: u64 = kani::any();
        let mut ring = IpcSpscRing::<CAP>::with_initial_cursor(start);

        let mut model = [IpcMsg { tag: 0, payload: 0 }; CAP];
        let mut m_head = 0usize;
        let mut m_len = 0usize;

        let mut step = 0usize;
        while step < 7 {
            assert!(ring.check_invariants());
            assert_eq!(ring.len(), m_len);
            assert_eq!(ring.is_empty(), m_len == 0);
            assert_eq!(ring.is_full(), m_len == CAP);
            assert!(ring.tail().wrapping_sub(ring.head()) <= CAP as u64);

            if kani::any::<bool>() {
                let msg = IpcMsg {
                    tag: kani::any(),
                    payload: kani::any(),
                };
                match ring.enqueue(msg) {
                    Ok(idx) => {
                        assert!(m_len < CAP);
                        assert!(idx < CAP);
                        model[(m_head + m_len) % CAP] = msg;
                        m_len += 1;
                    }
                    Err(IpcRingError::Full) => {
                        assert_eq!(m_len, CAP);
                    }
                }
            } else {
                let peeked = ring.peek();
                let popped = ring.dequeue();
                assert_eq!(peeked, popped);
                if m_len == 0 {
                    assert!(popped.is_none());
                } else {
                    assert_eq!(popped, Some(model[m_head]));
                    m_head = (m_head + 1) % CAP;
                    m_len -= 1;
                }
            }
            step += 1;
        }
        assert!(ring.check_invariants());
        assert_eq!(ring.len(), m_len);
    }

    /// Harness 4: Explicitly exercises `u64::MAX -> 0` wraparound crossings
    /// when `tail` has wrapped past `u64::MAX` while `head` has not yet wrapped.
    #[kani::proof]
    #[kani::unwind(12)]
    pub fn kani_ipc_spsc_u64_max_boundary_crossings() {
        const CAP: usize = 8;
        let offset: u64 = kani::any();
        kani::assume(offset <= 7);
        let start = u64::MAX - offset;

        let mut ring = IpcSpscRing::<CAP>::with_initial_cursor(start);
        let mut model = [IpcMsg { tag: 0, payload: 0 }; CAP];
        let mut m_head = 0usize;
        let mut m_len = 0usize;

        // First push enough items to cross u64::MAX with unread items in flight.
        let prefill: usize = kani::any();
        kani::assume(prefill <= CAP);
        let mut i = 0usize;
        while i < prefill {
            let msg = IpcMsg {
                tag: i as u32,
                payload: kani::any(),
            };
            let idx = ring.enqueue(msg).unwrap();
            assert!(idx < CAP);
            model[(m_head + m_len) % CAP] = msg;
            m_len += 1;
            assert!(ring.check_invariants());
            i += 1;
        }

        // Drain a symbolic number of items, then push again across wraparound.
        let drain_n: usize = kani::any();
        kani::assume(drain_n <= prefill);
        let mut d = 0usize;
        while d < drain_n {
            let got = ring.dequeue();
            assert_eq!(got, Some(model[m_head]));
            m_head = (m_head + 1) % CAP;
            m_len -= 1;
            assert!(ring.check_invariants());
            d += 1;
        }

        // Push up to 2 more items to guarantee tail wraps past u64::MAX.
        let mut extra = 0usize;
        while extra < 2 {
            let msg = IpcMsg {
                tag: 100 + extra as u32,
                payload: kani::any(),
            };
            match ring.enqueue(msg) {
                Ok(idx) => {
                    assert!(m_len < CAP);
                    assert!(idx < CAP);
                    model[(m_head + m_len) % CAP] = msg;
                    m_len += 1;
                }
                Err(IpcRingError::Full) => {
                    assert_eq!(m_len, CAP);
                }
            }
            assert!(ring.check_invariants());
            extra += 1;
        }

        // Drain everything remaining and verify exact FIFO sequence.
        while m_len > 0 {
            assert_eq!(ring.dequeue(), Some(model[m_head]));
            m_head = (m_head + 1) % CAP;
            m_len -= 1;
            assert!(ring.check_invariants());
        }
        assert!(ring.is_empty());
        assert_eq!(ring.dequeue(), None);
    }

    /// Harness 5: IOMMU DMA loan validation strictly rejects zero-length,
    /// misaligned base/len, `u64` address wraparound, cap-exceeding, and
    /// overlapping ranges (including unsorted inserts), leaving state intact.
    #[kani::proof]
    #[kani::unwind(8)]
    pub fn kani_iommu_lend_rejects_malformed_and_overlapping() {
        let cap: u64 = kani::any();
        let mut table = IommuLoanTable::<4>::new(cap);

        let base1: u64 = kani::any();
        let len1: u64 = kani::any();
        kani::assume(len1 > 0 && len1 % IOVA_PAGE_SIZE == 0);
        kani::assume(base1 % IOVA_PAGE_SIZE == 0);
        kani::assume(base1.checked_add(len1).is_some());
        kani::assume(len1 <= cap);

        let first = table.lend(1, base1, len1).unwrap();
        let end1 = first.end().unwrap();
        assert_eq!(table.total_lent_bytes(), len1);
        assert!(table.check_invariants());

        // Attempt a completely unconstrained second lend (arbitrary base/len).
        let base2: u64 = kani::any();
        let len2: u64 = kani::any();
        let res = table.lend(2, base2, len2);

        match res {
            Ok(second) => {
                let end2 = second.end().unwrap();
                assert!(len2 > 0);
                assert!(base2 % IOVA_PAGE_SIZE == 0);
                assert!(len2 % IOVA_PAGE_SIZE == 0);
                assert!(!(base1 < end2 && base2 < end1));
                assert_eq!(table.total_lent_bytes(), len1 + len2);
                assert!(table.total_lent_bytes() <= cap);
                assert_eq!(table.active_count(), 2);
            }
            Err(err) => {
                // Failed lend must leave accounting & state strictly untouched.
                assert_eq!(table.total_lent_bytes(), len1);
                assert_eq!(table.active_count(), 1);
                match err {
                    DmaLoanError::ZeroLength => assert!(len2 == 0),
                    DmaLoanError::MisalignedBase => {
                        assert!(len2 > 0 && base2 % IOVA_PAGE_SIZE != 0)
                    }
                    DmaLoanError::MisalignedLength => {
                        assert!(len2 > 0 && len2 % IOVA_PAGE_SIZE != 0)
                    }
                    DmaLoanError::AddressOverflow => assert!(base2.checked_add(len2).is_none()),
                    DmaLoanError::CapExceeded => {
                        assert!(len1.checked_add(len2).map_or(true, |s| s > cap))
                    }
                    DmaLoanError::OverlappingRange => {
                        let end2 = base2.checked_add(len2).unwrap();
                        assert!(base1 < end2 && base2 < end1);
                    }
                    DmaLoanError::TableFull
                    | DmaLoanError::LoanNotFound
                    | DmaLoanError::OwnerMismatch => panic!("unexpected error variant"),
                }
            }
        }
        assert!(table.check_invariants());
        assert_eq!(table.recomputed_lent_bytes(), Some(table.total_lent_bytes()));
    }

    /// Harness 6: Accounting conservation (`total_lent_bytes == sum(active)`)
    /// and pairwise non-overlap hold after ANY symbolic sequence of lend,
    /// return_loan, revoke_domain, and revoke_all operations.
    #[kani::proof]
    #[kani::unwind(8)]
    pub fn kani_iommu_loan_accounting_conservation_sequence() {
        let cap: u64 = kani::any();
        let mut table = IommuLoanTable::<4>::new(cap);

        let mut step = 0usize;
        while step < 5 {
            let op: u8 = kani::any();
            let domain: u32 = kani::any();
            kani::assume(domain < 3);

            match op % 4 {
                0 => {
                    let base: u64 = kani::any();
                    let len: u64 = kani::any();
                    let before_bytes = table.total_lent_bytes();
                    let before_count = table.active_count();
                    match table.lend(domain, base, len) {
                        Ok(loan) => {
                            assert_eq!(table.total_lent_bytes(), before_bytes + loan.len);
                            assert_eq!(table.active_count(), before_count + 1);
                        }
                        Err(_) => {
                            assert_eq!(table.total_lent_bytes(), before_bytes);
                            assert_eq!(table.active_count(), before_count);
                        }
                    }
                }
                1 => {
                    let slot: usize = kani::any();
                    kani::assume(slot < 4);
                    let id = table.loan_at(slot).map_or(kani::any(), |l| l.id);
                    let before_bytes = table.total_lent_bytes();
                    match table.return_loan(id, domain) {
                        Ok(ret) => {
                            assert_eq!(ret.owner_domain, domain);
                            assert_eq!(table.total_lent_bytes(), before_bytes - ret.len);
                        }
                        Err(_) => {
                            assert_eq!(table.total_lent_bytes(), before_bytes);
                        }
                    }
                }
                2 => {
                    let before_bytes = table.total_lent_bytes();
                    let (_, freed) = table.revoke_domain(domain);
                    assert_eq!(table.total_lent_bytes(), before_bytes - freed);
                    // Zero active loans may remain for `domain`.
                    let mut idx = 0usize;
                    while idx < 4 {
                        if let Some(l) = table.loan_at(idx) {
                            assert_ne!(l.owner_domain, domain);
                        }
                        idx += 1;
                    }
                }
                _ => {
                    let before_bytes = table.total_lent_bytes();
                    let (_, freed) = table.revoke_all();
                    assert_eq!(freed, before_bytes);
                    assert_eq!(table.total_lent_bytes(), 0);
                    assert_eq!(table.active_count(), 0);
                }
            }

            assert!(table.check_invariants());
            assert_eq!(table.recomputed_lent_bytes(), Some(table.total_lent_bytes()));
            assert!(table.total_lent_bytes() <= table.max_bytes_cap());
            step += 1;
        }
    }
}

// ============================================================================
// Exhaustive Host Bounded & Counterexample-Rejecting Negative Proofs (18 tests)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::cap_table::*;
    use super::iommu_loan::*;
    use super::ipc_spsc::*;

    // ------------------------------------------------------------------------
    // Subsystem 1: Capability Table Generation & ABA Revocation (6 tests)
    // ------------------------------------------------------------------------

    #[test]
    fn cap_exhaustive_reuse_and_aba_revocation_bounded() {
        // Explore all slot-action sequences of length 6 on a 2-slot table
        // (actions: 0=alloc s0, 1=revoke s0, 2=alloc s1, 3=revoke s1 => 4^6 = 4096 paths).
        const LEN: usize = 6;
        for seq in 0u32..4096 {
            let mut table = CapTable::<2>::with_max_gen(5);
            let mut live: [Option<CapHandle>; 2] = [None; 2];
            let mut revoked: Vec<CapHandle> = Vec::new();
            let mut code = seq;

            for step in 0..LEN {
                let op = code & 3;
                code >>= 2;
                let slot = (op >> 1) as usize;
                let is_alloc = (op & 1) == 0;
                let wm_before = table.slot_generation_watermark(slot).unwrap();

                if is_alloc {
                    let owner = (step as u32) + 1;
                    let obj = ((seq as u64) << 8) | (step as u64);
                    match table.alloc_at(slot, owner, obj, RIGHT_READ | RIGHT_CALL) {
                        Ok(h) => {
                            assert!(live[slot].is_none());
                            assert_eq!(h.generation, wm_before);
                            assert!(h.generation >= 1 && h.generation <= table.max_gen());
                            // Generation must strictly exceed every previously revoked
                            // handle for this slot.
                            for stale in &revoked {
                                if stale.slot == h.slot {
                                    assert!(h.generation > stale.generation);
                                }
                            }
                            let entry = table.authorize(h, RIGHT_READ).unwrap();
                            assert_eq!(entry.owner_domain, owner);
                            assert_eq!(entry.object_id, obj);
                            live[slot] = Some(h);
                        }
                        Err(CapError::SlotOccupied) => assert!(live[slot].is_some()),
                        Err(CapError::SlotRetired) => {
                            assert_eq!(table.slot_state(slot), Some(SlotState::Retired));
                        }
                        Err(other) => panic!("unexpected alloc_at error: {other:?}"),
                    }
                } else if let Some(h) = live[slot] {
                    assert!(table.revoke(h).is_ok());
                    live[slot] = None;
                    revoked.push(h);
                    let wm_after = table.slot_generation_watermark(slot).unwrap();
                    assert!(wm_after >= wm_before);
                }

                // Zero ABA: no revoked handle may ever authorize OR revoke again.
                for &stale in &revoked {
                    assert!(table.authorize(stale, RIGHT_READ).is_err());
                    assert!(table.revoke(stale).is_err());
                }
                assert!(table.check_invariants());
            }
        }
    }

    #[test]
    fn cap_generation_saturation_retires_slot_never_wraps_to_zero() {
        for max_gen in 1u32..=8 {
            let mut table = CapTable::<2>::with_max_gen(max_gen);
            let mut history = Vec::new();

            // Exhaust slot 0 across all `max_gen` generations.
            for g in 1..=max_gen {
                let h = table.alloc_at(0, 7, 0x100 + g as u64, RIGHT_READ).unwrap();
                assert_eq!(h.slot, 0);
                assert_eq!(h.generation, g);
                assert!(table.authorize(h, RIGHT_READ).is_ok());
                history.push(h);

                assert!(table.revoke(h).is_ok());
                assert!(table.check_invariants());
            }

            // Slot 0 must be Retired, never wrapped to 0 or 1.
            assert_eq!(table.slot_state(0), Some(SlotState::Retired));
            assert_eq!(table.retired_count(), 1);
            assert_eq!(table.live_count(), 0);
            assert_eq!(
                table.alloc_at(0, 9, 0x999, RIGHT_READ),
                Err(CapError::SlotRetired)
            );

            // General `alloc` skips retired slot 0 and allocates slot 1 cleanly.
            let s1 = table.alloc(9, 0x999, RIGHT_WRITE).unwrap();
            assert_eq!(s1.slot, 1);
            assert_eq!(s1.generation, 1);

            // When slot 1 is also occupied, `alloc` returns TableFull (never revives slot 0).
            assert_eq!(table.alloc(10, 0xAAA, RIGHT_READ), Err(CapError::TableFull));

            // Every historical handle plus 0 and u32::MAX must fail on slot 0.
            for &old in &history {
                assert_eq!(table.authorize(old, RIGHT_READ), Err(CapError::SlotRetired));
                assert_eq!(table.revoke(old), Err(CapError::SlotRetired));
            }
            assert_eq!(
                table.authorize(
                    CapHandle {
                        slot: 0,
                        generation: 0
                    },
                    RIGHT_READ
                ),
                Err(CapError::ZeroGeneration)
            );
            assert_eq!(
                table.authorize(
                    CapHandle {
                        slot: 0,
                        generation: u32::MAX
                    },
                    RIGHT_READ
                ),
                Err(CapError::SlotRetired)
            );
            assert!(table.check_invariants());
        }
    }

    #[test]
    fn cap_derive_monotonic_attenuation_and_zero_handle_rejection() {
        // Exhaustively check all 32 x 32 combinations of the 5 rights bits.
        for parent_bits in 1u32..=RIGHTS_ALL {
            for child_bits in 0u32..=RIGHTS_ALL {
                let mut table = CapTable::<4>::new();
                let parent = table.alloc(1, 42, parent_bits).unwrap();

                let res = table.derive(parent, 2, child_bits);
                let has_grant = (parent_bits & RIGHT_GRANT) != 0;
                let subset = child_bits != 0 && (child_bits & !parent_bits) == 0;

                if has_grant && subset {
                    let child = res.expect("valid derivation must succeed");
                    let entry = table.authorize(child, child_bits).unwrap();
                    assert_eq!(entry.object_id, 42);
                    assert_eq!(entry.owner_domain, 2);
                    assert_eq!(entry.rights, child_bits);
                    // Cannot authorize rights outside child_bits.
                    let extra = RIGHTS_ALL & !child_bits;
                    if extra != 0 {
                        assert_eq!(
                            table.authorize(child, extra),
                            Err(CapError::InsufficientRights)
                        );
                    }
                } else if !has_grant {
                    assert_eq!(res, Err(CapError::InsufficientRights));
                } else {
                    assert_eq!(res, Err(CapError::InvalidRights));
                }
                assert!(table.check_invariants());
            }
        }

        // Invalid rights (bit outside RIGHTS_ALL) and out-of-bounds slots rejected.
        let mut table = CapTable::<2>::new();
        assert_eq!(table.alloc(1, 1, 0), Err(CapError::InvalidRights));
        assert_eq!(
            table.alloc(1, 1, RIGHTS_ALL | (1 << 10)),
            Err(CapError::InvalidRights)
        );
        assert_eq!(
            table.alloc_at(2, 1, 1, RIGHT_READ),
            Err(CapError::InvalidSlot)
        );
        assert_eq!(
            table.authorize(
                CapHandle {
                    slot: 99,
                    generation: 1
                },
                RIGHT_READ
            ),
            Err(CapError::InvalidSlot)
        );
        assert_eq!(
            table.revoke(CapHandle {
                slot: 0,
                generation: 0
            }),
            Err(CapError::ZeroGeneration)
        );
        assert_eq!(
            table.revoke(CapHandle {
                slot: 0,
                generation: 1
            }),
            Err(CapError::RevokedOrFree)
        );
    }

    #[test]
    fn cap_stale_handle_cannot_revoke_new_occupant() {
        let mut table = CapTable::<2>::new();
        let alice = table.alloc_at(0, 10, 0xA11CE, RIGHT_READ | RIGHT_WRITE).unwrap();
        assert_eq!(alice.generation, 1);

        // Revoke Alice's handle and allocate the same slot to Bob.
        assert!(table.revoke(alice).is_ok());
        let bob = table.alloc_at(0, 20, 0xB0B, RIGHT_READ).unwrap();
        assert_eq!(bob.slot, 0);
        assert_eq!(bob.generation, 2);

        // Alice replays her stale handle for BOTH authorize and revoke.
        assert_eq!(
            table.authorize(alice, RIGHT_READ),
            Err(CapError::StaleGeneration)
        );
        assert_eq!(table.revoke(alice), Err(CapError::StaleGeneration));

        // Bob's capability must remain completely unaffected.
        let bob_entry = table.authorize(bob, RIGHT_READ).unwrap();
        assert_eq!(bob_entry.owner_domain, 20);
        assert_eq!(bob_entry.object_id, 0xB0B);
        assert_eq!(table.live_count(), 1);
        assert!(table.check_invariants());
    }

    #[test]
    fn cap_negative_counterexample_wrapping_gen_breaks_aba() {
        // Counterexample model: a buggy 2-bit wrapping generation counter
        // (gen = gen.wrapping_add(1) & 3) wraps through 0 back to 1.
        struct BuggyWrappingSlot {
            live: bool,
            gen: u8,
            owner: u32,
        }
        impl BuggyWrappingSlot {
            fn alloc(&mut self, owner: u32) -> u8 {
                self.live = true;
                self.owner = owner;
                self.gen
            }
            fn revoke(&mut self) {
                self.live = false;
                self.gen = self.gen.wrapping_add(1) & 3; // BUG: wraps to 0 then 1!
            }
            fn authorize(&self, g: u8) -> Option<u32> {
                (self.live && self.gen == g).then_some(self.owner)
            }
        }

        let mut buggy = BuggyWrappingSlot {
            live: false,
            gen: 1,
            owner: 0,
        };
        let stolen_gen = buggy.alloc(100);
        buggy.revoke(); // gen -> 2
        let _ = buggy.alloc(101);
        buggy.revoke(); // gen -> 3
        let _ = buggy.alloc(102);
        buggy.revoke(); // gen -> 0 (BUG: zero gen becomes live!)
        let zero_gen = buggy.alloc(103);
        assert_eq!(zero_gen, 0, "buggy counter allows generation 0");
        buggy.revoke(); // gen -> 1 (BUG: wraps back to stolen_gen!)
        let _ = buggy.alloc(999);
        assert_eq!(
            buggy.authorize(stolen_gen),
            Some(999),
            "buggy wrapping counter suffers ABA hijack"
        );

        // Now replay the EXACT same 3-generation lifecycle against CapTable:
        let mut safe = CapTable::<1>::with_max_gen(3);
        let h1 = safe.alloc_at(0, 100, 1, RIGHT_READ).unwrap();
        safe.revoke(h1).unwrap();
        let h2 = safe.alloc_at(0, 101, 2, RIGHT_READ).unwrap();
        safe.revoke(h2).unwrap();
        let h3 = safe.alloc_at(0, 102, 3, RIGHT_READ).unwrap();
        safe.revoke(h3).unwrap();

        // Safe table retires the slot instead of wrapping to 0 or 1.
        assert_eq!(safe.alloc_at(0, 103, 4, RIGHT_READ), Err(CapError::SlotRetired));
        assert_eq!(safe.authorize(h1, RIGHT_READ), Err(CapError::SlotRetired));
    }

    #[test]
    fn cap_negative_counterexample_clamped_saturation_causes_aba() {
        // Counterexample: clamping `gen = gen.saturating_add(1)` without retiring
        // leaves the slot allocatable at `max_gen` again, so the final revoked
        // handle aliases the next occupant!
        let max_gen = 3u32;
        let mut clamped_gen = 1u32;
        for _ in 1..max_gen {
            clamped_gen = clamped_gen.saturating_add(1).min(max_gen);
        }
        let revoked_at_max = clamped_gen;
        let reused_if_clamped = clamped_gen.saturating_add(1).min(max_gen);
        assert_eq!(
            revoked_at_max, reused_if_clamped,
            "clamping without retirement aliases max_gen"
        );

        // CapTable rejects reuse at saturation by retiring the slot.
        let mut table = CapTable::<1>::with_max_gen(max_gen);
        let mut last = CapHandle {
            slot: 0,
            generation: 0,
        };
        for i in 1..=max_gen {
            last = table.alloc_at(0, i, i as u64, RIGHT_READ).unwrap();
            table.revoke(last).unwrap();
        }
        assert_eq!(table.slot_state(0), Some(SlotState::Retired));
        assert_eq!(
            table.alloc_at(0, 99, 99, RIGHT_READ),
            Err(CapError::SlotRetired)
        );
        assert!(table.authorize(last, RIGHT_READ).is_err());
    }

    // ------------------------------------------------------------------------
    // Subsystem 2: IPC v2 Lock-Free SPSC Ring Buffer (6 tests)
    // ------------------------------------------------------------------------

    #[test]
    fn ipc_spsc_exhaustive_bounded_sequences_cap4() {
        const CAP: usize = 4;
        let starts = [0u64, 1, 3, u64::MAX - 5, u64::MAX - 1, u64::MAX];

        for &start in &starts {
            // Exhaustively verify all 2^10 = 1024 enqueue/dequeue schedules.
            for mask in 0u32..1024 {
                let mut ring = IpcSpscRing::<CAP>::with_initial_cursor(start);
                let mut model = [IpcMsg { tag: 0, payload: 0 }; CAP];
                let mut m_head = 0usize;
                let mut m_len = 0usize;

                for step in 0u32..10 {
                    assert!(ring.check_invariants());
                    assert_eq!(ring.len(), m_len);
                    assert!(ring.len() <= ring.capacity());

                    if ((mask >> step) & 1) == 1 {
                        let msg = IpcMsg {
                            tag: step,
                            payload: ((mask as u64) << 16) | step as u64,
                        };
                        match ring.enqueue(msg) {
                            Ok(idx) => {
                                assert!(m_len < CAP);
                                assert!(idx < CAP);
                                model[(m_head + m_len) % CAP] = msg;
                                m_len += 1;
                            }
                            Err(IpcRingError::Full) => assert_eq!(m_len, CAP),
                        }
                    } else {
                        let peeked = ring.peek();
                        let got = ring.dequeue();
                        assert_eq!(peeked, got);
                        if m_len == 0 {
                            assert!(got.is_none());
                        } else {
                            assert_eq!(got, Some(model[m_head]));
                            m_head = (m_head + 1) % CAP;
                            m_len -= 1;
                        }
                    }
                }
                assert!(ring.check_invariants());
                assert_eq!(ring.len(), m_len);
            }
        }
    }

    #[test]
    fn ipc_spsc_u64_max_wraparound_all_power_of_two_caps() {
        fn verify_wrap<const CAP: usize>() {
            // Start CAP/2 (or 1) steps before u64::MAX so tail wraps while head is pre-wrap.
            let lead = (CAP / 2).max(1) as u64;
            let start = u64::MAX - lead;
            let mut ring = IpcSpscRing::<CAP>::with_initial_cursor(start);

            // Fill completely across u64::MAX -> 0.
            for i in 0..CAP {
                let msg = IpcMsg {
                    tag: i as u32,
                    payload: 0xFACE_0000 + i as u64,
                };
                let idx = ring.enqueue(msg).unwrap();
                assert!(idx < CAP);
                assert!(ring.check_invariants());
            }
            assert!(ring.is_full());
            assert_eq!(ring.len(), CAP);
            // Confirm tail actually wrapped below head when CAP >= 2.
            if CAP >= 2 {
                assert!(ring.tail() < ring.head());
                assert_eq!(ring.tail().wrapping_sub(ring.head()), CAP as u64);
            }

            // Drain half, push half again, then drain all, verifying strict FIFO.
            let half = (CAP / 2).max(1);
            for i in 0..half {
                let got = ring.dequeue().unwrap();
                assert_eq!(got.tag, i as u32);
                assert_eq!(got.payload, 0xFACE_0000 + i as u64);
                assert!(ring.check_invariants());
            }
            for i in 0..half {
                let msg = IpcMsg {
                    tag: (CAP + i) as u32,
                    payload: 0xBEEF_0000 + i as u64,
                };
                assert!(ring.enqueue(msg).is_ok());
                assert!(ring.check_invariants());
            }
            for i in half..CAP {
                let got = ring.dequeue().unwrap();
                assert_eq!(got.tag, i as u32);
                assert_eq!(got.payload, 0xFACE_0000 + i as u64);
            }
            for i in 0..half {
                let got = ring.dequeue().unwrap();
                assert_eq!(got.tag, (CAP + i) as u32);
                assert_eq!(got.payload, 0xBEEF_0000 + i as u64);
            }
            assert!(ring.is_empty());
            assert_eq!(ring.dequeue(), None);
            assert!(ring.check_invariants());
        }

        verify_wrap::<1>();
        verify_wrap::<2>();
        verify_wrap::<4>();
        verify_wrap::<8>();
        verify_wrap::<16>();
        verify_wrap::<64>();
    }

    #[test]
    fn ipc_spsc_full_ring_never_overwrites_unread_messages() {
        let mut ring = IpcSpscRing::<4>::with_initial_cursor(u64::MAX - 1);
        let original = [
            IpcMsg { tag: 1, payload: 11 },
            IpcMsg { tag: 2, payload: 22 },
            IpcMsg { tag: 3, payload: 33 },
            IpcMsg { tag: 4, payload: 44 },
        ];
        for m in original {
            assert!(ring.enqueue(m).is_ok());
        }
        let tail_before = ring.tail();
        let head_before = ring.head();

        // Attempt 16 overflowing enqueues with distinct poison payloads.
        for p in 0u64..16 {
            let poison = IpcMsg {
                tag: 0xDEAD,
                payload: 0xBAD0_0000 + p,
            };
            assert_eq!(ring.enqueue(poison), Err(IpcRingError::Full));
            assert_eq!(ring.tail(), tail_before);
            assert_eq!(ring.head(), head_before);
            assert!(ring.check_invariants());
        }

        // All 4 original unread messages must emerge uncorrupted in FIFO order.
        for m in original {
            assert_eq!(ring.dequeue(), Some(m));
        }
        assert!(ring.is_empty());
    }

    #[test]
    fn ipc_spsc_empty_ring_dequeue_and_peek_are_noop() {
        for start in [0u64, 17, u64::MAX] {
            let mut ring = IpcSpscRing::<8>::with_initial_cursor(start);
            for _ in 0..8 {
                assert_eq!(ring.peek(), None);
                assert_eq!(ring.dequeue(), None);
                assert_eq!(ring.head(), start);
                assert_eq!(ring.tail(), start);
                assert_eq!(ring.len(), 0);
                assert!(ring.is_empty());
                assert!(ring.check_invariants());
            }
        }
        let default_ring = IpcSpscRing::<4>::new();
        assert_eq!(default_ring.head(), 0);
        assert_eq!(default_ring.tail(), 0);
        assert!(default_ring.check_invariants());
    }

    #[test]
    fn ipc_spsc_negative_counterexample_non_pow2_modulo_breaks_at_u64_max() {
        // Counterexample: a ring with non-power-of-2 capacity CAP=3 using
        // `pos % 3` collides at the u64::MAX -> 0 boundary because
        // `u64::MAX % 3 == 0` AND `0 % 3 == 0`, silently overwriting an unread slot!
        const BAD_CAP: usize = 3;
        let pos_a: u64 = u64::MAX;
        let pos_b: u64 = pos_a.wrapping_add(1); // 0
        assert_eq!(
            (pos_a % BAD_CAP as u64) as usize,
            (pos_b % BAD_CAP as u64) as usize,
            "non-power-of-2 modulo aliases consecutive cursors across u64::MAX wrap"
        );

        // In contrast, power-of-2 IpcSpscRing<4> maps consecutive wrapped cursors
        // to strictly distinct slots (3 then 0) and preserves both unread messages.
        assert_ne!(
            IpcSpscRing::<4>::slot_index(pos_a),
            IpcSpscRing::<4>::slot_index(pos_b)
        );
        let mut ring = IpcSpscRing::<4>::with_initial_cursor(u64::MAX);
        let m1 = IpcMsg { tag: 1, payload: 101 };
        let m2 = IpcMsg { tag: 2, payload: 202 };
        let idx1 = ring.enqueue(m1).unwrap();
        let idx2 = ring.enqueue(m2).unwrap();
        assert_eq!((idx1, idx2), (3, 0));
        assert_eq!(ring.dequeue(), Some(m1));
        assert_eq!(ring.dequeue(), Some(m2));
    }

    #[test]
    fn ipc_spsc_negative_counterexample_saturating_sub_breaks_on_wrap() {
        // Counterexample: computing `len = tail.saturating_sub(head)` collapses to 0
        // as soon as `tail` wraps past `u64::MAX` while `head` is still near `u64::MAX`,
        // tricking a full ring into accepting another enqueue and overwriting slot `head`.
        let head = u64::MAX - 1;
        let tail = head.wrapping_add(4); // 2 (4 messages queued in CAP=4)
        let buggy_len = tail.saturating_sub(head);
        assert_eq!(buggy_len, 0, "saturating_sub falsely reports empty on wrap");

        // IpcSpscRing uses `tail.wrapping_sub(head)` and rejects the 5th enqueue.
        let mut ring = IpcSpscRing::<4>::with_initial_cursor(head);
        for i in 0u32..4 {
            assert!(ring
                .enqueue(IpcMsg {
                    tag: i,
                    payload: i as u64
                })
                .is_ok());
        }
        assert_eq!(ring.tail(), tail);
        assert_eq!(ring.len(), 4);
        assert_eq!(
            ring.enqueue(IpcMsg {
                tag: 99,
                payload: 99
            }),
            Err(IpcRingError::Full)
        );
    }

    // ------------------------------------------------------------------------
    // Subsystem 3: IOMMU DMA Loan Non-Overlap & Accounting Conservation (6 tests)
    // ------------------------------------------------------------------------

    #[test]
    fn iommu_lend_rejects_zero_overflow_misaligned_and_cap_exceeded() {
        let cap = 16 * IOVA_PAGE_SIZE;
        let mut table = IommuLoanTable::<4>::new(cap);

        // Zero-length rejection.
        assert_eq!(table.lend(1, 0x1000, 0), Err(DmaLoanError::ZeroLength));

        // Misaligned base rejections.
        for bad_off in [1u64, 7, 512, 4095] {
            assert_eq!(
                table.lend(1, 0x10000 + bad_off, IOVA_PAGE_SIZE),
                Err(DmaLoanError::MisalignedBase)
            );
        }

        // Misaligned length rejections.
        for bad_len in [1u64, 64, 4095, 4097, 8191] {
            assert_eq!(
                table.lend(1, 0x10000, bad_len),
                Err(DmaLoanError::MisalignedLength)
            );
        }

        // u64 address wraparound rejections (exact wrap to 0 and multi-page wrap).
        let top_page = u64::MAX - (IOVA_PAGE_SIZE - 1);
        assert_eq!(
            table.lend(1, top_page, IOVA_PAGE_SIZE),
            Err(DmaLoanError::AddressOverflow)
        );
        assert_eq!(
            table.lend(1, top_page - IOVA_PAGE_SIZE, 2 * IOVA_PAGE_SIZE),
            Err(DmaLoanError::AddressOverflow)
        );

        // Cap-exceeding rejection (single loan > cap).
        assert_eq!(
            table.lend(1, 0x10000, cap + IOVA_PAGE_SIZE),
            Err(DmaLoanError::CapExceeded)
        );
        assert_eq!(table.total_lent_bytes(), 0);
        assert_eq!(table.active_count(), 0);

        // Lend up to cap, then test incremental cap overflow & u64 total overflow.
        assert!(table.lend(1, 0x10000, 12 * IOVA_PAGE_SIZE).is_ok());
        assert_eq!(
            table.lend(1, 0x100000, 5 * IOVA_PAGE_SIZE),
            Err(DmaLoanError::CapExceeded)
        );
        assert_eq!(table.total_lent_bytes(), 12 * IOVA_PAGE_SIZE);
        assert_eq!(table.active_count(), 1);
        assert!(table.check_invariants());

        // Test u64::MAX cap still rejects total_lent_bytes + len overflow.
        let mut huge = IommuLoanTable::<4>::new(u64::MAX);
        let half_aligned = (1u64 << 63) & !(IOVA_PAGE_SIZE - 1);
        assert!(huge.lend(1, 0x1000, half_aligned).is_ok());
        assert_eq!(
            huge.lend(1, half_aligned + 0x2000, half_aligned),
            Err(DmaLoanError::AddressOverflow)
        );
        // Distinct non-wrapping boundary near u64::MAX confirms checked total math.
        let mut huge2 = IommuLoanTable::<4>::new(u64::MAX);
        let big = (u64::MAX - 8 * IOVA_PAGE_SIZE) & !(IOVA_PAGE_SIZE - 1);
        assert!(huge2.lend(1, 0, big).is_ok());
        // Adding 8 pages fits right below u64::MAX without wraparound.
        assert!(huge2.lend(1, big, 8 * IOVA_PAGE_SIZE).is_ok());
        // Adding 1 more page at the top wraps u64 and is rejected with AddressOverflow.
        assert_eq!(
            huge2.lend(1, big + 8 * IOVA_PAGE_SIZE, IOVA_PAGE_SIZE),
            Err(DmaLoanError::AddressOverflow)
        );
        assert!(huge2.check_invariants());
        assert_eq!(huge2.recomputed_lent_bytes(), Some(huge2.total_lent_bytes()));
    }

    #[test]
    fn iommu_unsorted_inserts_and_all_overlap_geometries() {
        let mut table = IommuLoanTable::<6>::new(128 * IOVA_PAGE_SIZE);
        let p = IOVA_PAGE_SIZE;

        // Unsorted inserts: high range [20p, 24p), then low [4p, 8p), then middle [10p, 14p).
        assert!(table.lend(1, 20 * p, 4 * p).is_ok());
        assert!(table.lend(2, 4 * p, 4 * p).is_ok());
        assert!(table.lend(1, 10 * p, 4 * p).is_ok());
        assert_eq!(table.total_lent_bytes(), 12 * p);

        // Exact touching adjacent ranges [8p, 10p) and [14p, 20p) MUST be accepted.
        let adj_left = table.lend(3, 8 * p, 2 * p).unwrap();
        let adj_right = table.lend(3, 14 * p, 6 * p).unwrap();
        assert_eq!(table.total_lent_bytes(), 20 * p);
        assert!(table.check_invariants());

        // Free one slot to verify all 6 overlap geometries against [10p, 14p) & [20p, 24p).
        assert!(table.return_loan(adj_left.id, 3).is_ok());
        assert!(table.return_loan(adj_right.id, 3).is_ok());
        let before = table.total_lent_bytes();

        let overlaps = [
            (10 * p, 4 * p), // 1. identical to [10p, 14p)
            (9 * p, 2 * p),  // 2. left-partial overlap
            (13 * p, 2 * p), // 3. right-partial overlap
            (11 * p, 2 * p), // 4. strictly inside [10p, 14p)
            (9 * p, 6 * p),  // 5. strictly containing [10p, 14p)
            (6 * p, 16 * p), // 6. multi-span bridge across all 3 unsorted loans
        ];
        for (base, len) in overlaps {
            assert_eq!(
                table.lend(9, base, len),
                Err(DmaLoanError::OverlappingRange),
                "must reject overlapping range [{base:#x}, {:#x})",
                base + len
            );
            assert_eq!(table.total_lent_bytes(), before);
            assert!(table.check_invariants());
        }

        // Fill remaining slots and confirm TableFull on a valid non-overlapping range.
        assert!(table.lend(1, 30 * p, p).is_ok());
        assert!(table.lend(1, 40 * p, p).is_ok());
        assert!(table.lend(1, 50 * p, p).is_ok());
        assert_eq!(table.lend(1, 60 * p, p), Err(DmaLoanError::TableFull));
        assert!(table.check_invariants());
    }

    #[test]
    fn iommu_exhaustive_bounded_lend_return_revoke_conservation() {
        let p = IOVA_PAGE_SIZE;
        // Candidate ranges deliberately include disjoint, adjacent, and overlapping pairs.
        let ranges = [
            (10 * p, 2 * p), // [10p, 12p)
            (12 * p, 2 * p), // [12p, 14p) adjacent to #0
            (11 * p, 2 * p), // [11p, 13p) overlaps BOTH #0 and #1!
            (2 * p, 3 * p),  // [2p, 5p) unsorted lower address
        ];

        // Explore all 6^4 = 1296 4-step sequences of lend/return/revoke_domain/revoke_all.
        for seq in 0u32..1296 {
            let mut table = IommuLoanTable::<4>::new(6 * p);
            let mut code = seq;

            for step in 0..4 {
                let op = code % 6;
                code /= 6;
                let domain = ((step + (seq as usize)) % 2) as u32 + 1;

                match op {
                    0..=3 => {
                        let (base, len) = ranges[op as usize];
                        let prev = table.total_lent_bytes();
                        match table.lend(domain, base, len) {
                            Ok(loan) => {
                                assert_eq!(table.total_lent_bytes(), prev + loan.len);
                            }
                            Err(_) => {
                                assert_eq!(table.total_lent_bytes(), prev);
                            }
                        }
                    }
                    4 => {
                        // Return first active loan if any, testing both matching and wrong owner.
                        if let Some(loan) = (0..4).find_map(|i| table.loan_at(i)) {
                            let prev = table.total_lent_bytes();
                            match table.return_loan(loan.id, domain) {
                                Ok(ret) => {
                                    assert_eq!(ret.owner_domain, domain);
                                    assert_eq!(table.total_lent_bytes(), prev - ret.len);
                                }
                                Err(DmaLoanError::OwnerMismatch) => {
                                    assert_ne!(loan.owner_domain, domain);
                                    assert_eq!(table.total_lent_bytes(), prev);
                                }
                                Err(other) => panic!("unexpected return error: {other:?}"),
                            }
                        }
                    }
                    _ => {
                        if step % 2 == 0 {
                            let prev = table.total_lent_bytes();
                            let (_, freed) = table.revoke_domain(domain);
                            assert_eq!(table.total_lent_bytes(), prev - freed);
                        } else {
                            let prev = table.total_lent_bytes();
                            let (_, freed) = table.revoke_all();
                            assert_eq!(freed, prev);
                            assert_eq!(table.total_lent_bytes(), 0);
                            assert_eq!(table.active_count(), 0);
                        }
                    }
                }

                assert!(table.check_invariants());
                assert_eq!(
                    table.recomputed_lent_bytes(),
                    Some(table.total_lent_bytes())
                );
                assert!(table.total_lent_bytes() <= table.max_bytes_cap());
            }
        }
    }

    #[test]
    fn iommu_owner_isolation_and_domain_revocation_reclaims_space() {
        let p = IOVA_PAGE_SIZE;
        let mut table = IommuLoanTable::<4>::new(10 * p);

        let a1 = table.lend(1, 0x10_000, 3 * p).unwrap();
        let b1 = table.lend(2, 0x20_000, 4 * p).unwrap();
        let a2 = table.lend(1, 0x30_000, 2 * p).unwrap();
        assert_eq!(table.total_lent_bytes(), 9 * p);

        // Domain 2 cannot return Domain 1's loans; unknown ID fails cleanly.
        assert_eq!(table.return_loan(a1.id, 2), Err(DmaLoanError::OwnerMismatch));
        assert_eq!(table.return_loan(9999, 1), Err(DmaLoanError::LoanNotFound));

        // Revoking Domain 1 frees exactly 5 pages (a1 + a2) and leaves b1 untouched.
        let (rev_count, rev_bytes) = table.revoke_domain(1);
        assert_eq!(rev_count, 2);
        assert_eq!(rev_bytes, 5 * p);
        assert_eq!(table.total_lent_bytes(), 4 * p);
        assert_eq!(table.active_count(), 1);
        assert!(table.return_loan(a2.id, 1) == Err(DmaLoanError::LoanNotFound));

        // Freed IOVA ranges and budget can be cleanly re-lent to Domain 3.
        let c1 = table.lend(3, 0x10_000, 5 * p).unwrap();
        assert_eq!(table.total_lent_bytes(), 9 * p);
        assert!(table.check_invariants());

        // Returning remaining loans returns total_lent_bytes to exact 0.
        assert!(table.return_loan(b1.id, 2).is_ok());
        assert!(table.return_loan(c1.id, 3).is_ok());
        assert_eq!(table.total_lent_bytes(), 0);
        assert_eq!(table.active_count(), 0);
        assert!(table.check_invariants());
    }

    #[test]
    fn iommu_negative_counterexample_adjacent_only_check_misses_unsorted_overlap() {
        // Counterexample: a buggy table that only checks overlap against the
        // most recently inserted range misses an overlap with an earlier entry
        // when loans are inserted in unsorted address order.
        let p = IOVA_PAGE_SIZE;
        let mut buggy_ranges: Vec<(u64, u64)> = Vec::new();
        let mut buggy_insert = |base: u64, len: u64| -> bool {
            let end = base + len;
            if let Some(&(last_b, last_e)) = buggy_ranges.last() {
                if base < last_e && last_b < end {
                    return false;
                }
            }
            buggy_ranges.push((base, end));
            true
        };

        assert!(buggy_insert(20 * p, 4 * p)); // [20p, 24p)
        assert!(buggy_insert(4 * p, 4 * p)); // [4p, 8p) (unsorted!)
        // Overlaps the FIRST loan [20p, 24p), but NOT the last loan [4p, 8p)!
        assert!(
            buggy_insert(22 * p, 4 * p),
            "buggy last-only check falsely accepts unsorted overlap"
        );

        // IommuLoanTable rejects the exact same sequence with OverlappingRange.
        let mut safe = IommuLoanTable::<4>::new(32 * p);
        assert!(safe.lend(1, 20 * p, 4 * p).is_ok());
        assert!(safe.lend(1, 4 * p, 4 * p).is_ok());
        assert_eq!(
            safe.lend(2, 22 * p, 4 * p),
            Err(DmaLoanError::OverlappingRange)
        );
        assert!(safe.check_invariants());
    }

    #[test]
    fn iommu_negative_counterexample_wrapping_end_bypasses_overlap_check() {
        // Counterexample: computing `end = base.wrapping_add(len)` without
        // overflow checking causes a wrapping interval `[u64::MAX - 4095, 4096)`
        // to have `end == 4096 < base`, so `a.base < b_end && b.base < a_end`
        // evaluates FALSE against `[0, 4096)` and falsely permits DMA aliasing!
        let p = IOVA_PAGE_SIZE;
        let existing_base = 0u64;
        let existing_end = p;
        let wrap_base = u64::MAX - (p - 1);
        let wrap_len = 2 * p;
        let buggy_end = wrap_base.wrapping_add(wrap_len); // == p
        assert!(buggy_end < wrap_base);
        let buggy_overlap = existing_base < buggy_end && wrap_base < existing_end;
        assert!(
            !buggy_overlap,
            "wrapping end silently bypasses interval overlap predicate"
        );

        // IommuLoanTable rejects the wrapping loan with AddressOverflow before insertion.
        let mut safe = IommuLoanTable::<4>::new(32 * p);
        assert!(safe.lend(1, existing_base, p).is_ok());
        assert_eq!(
            safe.lend(2, wrap_base, wrap_len),
            Err(DmaLoanError::AddressOverflow)
        );
        assert_eq!(safe.total_lent_bytes(), p);
        assert!(safe.check_invariants());
    }
}
