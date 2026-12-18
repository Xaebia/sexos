// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Zero-bounce Direct NVMe (`sexdrive`) -> IOMMU (`SYS_DMA = 90`) -> GPU (`0xC7B5`) DMA slab ring.
//!
//! Pure `#![no_std]`, zero `alloc`. Coordinates 4 KiB-page-aligned DMA slabs across
//! `OP_OFFER` / `OP_LEND_CLIENT` / `OP_RETURN_CLIENT` (`SYS_DMA = 90`) and Ampere Copy
//! Engine (`0xC7B5`) linear copies without VFS page-cache or user-heap bounce copies.
//!
//! State machine per slot:
//! `Free -> Offered -> NvmeInFlight -> ReadyForGpu -> GpuCopyInFlight -> Free`
//! plus permanent [`SlabState::Quarantined`] on uncertain or mismatched completion
//! (matching `apps/sexdrive/src/dma_transfer.rs` strict CQE/fence custody).

use crate::dma_lend::{
    Loan, DEVICE_READ, DEVICE_WRITE, MAX_LOANS, OP_LEND, OP_LEND_CLIENT, OP_OFFER,
    OP_RETURN, OP_RETURN_CLIENT, SYS_DMA, UNCERTAIN, WINDOW_BYTES,
};
use crate::memory_region::{RegionView, PAGE_BYTES, PHYSICAL_END, USER_VA_END};

/// NVMe logical block / sector size (`BLOCK_SECTOR_SIZE`).
pub const NVME_SECTOR_BYTES: u64 = 512;
/// NVIDIA Ampere Copy Engine hardware class (`AMPERE_DMA_COPY_B`).
pub const GPU_COPY_ENGINE_CLASS: u32 = 0xC7B5;
/// Maximum single linear DMA copy chunk size on `0xC7B5` (fits in `u32` `LINE_LENGTH_IN`).
pub const MAX_GPU_COPY_CHUNK_BYTES: u64 = 256 * 1024 * 1024;

/// Re-exported `SYS_DMA = 90` constants for callers binding slab rings.
pub const DMA_SYSCALL_NR: u64 = SYS_DMA;
pub const DMA_OP_LEND: u64 = OP_LEND;
pub const DMA_OP_RETURN: u64 = OP_RETURN;
pub const DMA_OP_LEND_CLIENT: u64 = OP_LEND_CLIENT;
pub const DMA_OP_RETURN_CLIENT: u64 = OP_RETURN_CLIENT;
pub const DMA_OP_OFFER: u64 = OP_OFFER;
pub const DMA_UNCERTAIN: u64 = UNCERTAIN;

/// Lifecycle state of a single 4 KiB-page-aligned DMA ring slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlabState {
    /// Idle and owned solely by the host domain (no active device IOMMU mapping).
    Free,
    /// Offered via `OP_OFFER` (`SYS_DMA = 90`), awaiting or holding `OP_LEND_CLIENT` IOVA.
    Offered,
    /// NVMe read submitted (`cid` + expected CQE `phase` + `seq_tag` armed) to `nvme_iova`.
    NvmeInFlight,
    /// NVMe CQE validated and NVMe IOMMU loan returned; slab bytes ready for `0xC7B5`.
    ReadyForGpu,
    /// `0xC7B5` GPU linear copy launched (`dst_gpu_va <- src_bus_addr`), awaiting fence.
    GpuCopyInFlight,
    /// Uncertain/mismatched NVMe CQE, unconfirmed IOMMU flush (`UNCERTAIN`), or mismatched
    /// GPU fence. Fail-closed permanently; never reused without full controller + IOMMU reset.
    Quarantined,
}

/// Errors returned by [`DmaSlabRing`] validation and state transitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlabError {
    InvalidRingCapacity,
    InvalidSlotIndex,
    UnalignedAddress,
    UnalignedLength,
    ZeroLength,
    OutOfBounds,
    AddressOverflow,
    WindowExhausted,
    LoanTableFull,
    OverlappingBusRange,
    InvalidTransition,
    SlotQuarantined,
    NoFreeSlot,
    NoReadySlot,
    SequenceMismatch,
    DuplicateCid,
    CompletionMismatch,
    UncertainIommuFlush,
    NvmeIoError(u32),
    ChunkTooLargeForCopyEngine,
    InvalidAccessFlags,
}

/// Metadata returned when a slab enters [`SlabState::Offered`] for `OP_OFFER`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlabOffer {
    pub slot_index: usize,
    pub host_va: u64,
    pub bytes: u64,
    pub pages: u64,
    pub seq_tag: u64,
}

/// Parameters required to advance an [`SlabState::Offered`] slab into [`SlabState::NvmeInFlight`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvmeReadRequest {
    /// Monotonic sequence tag returned by [`DmaSlabRing::offer_slot`].
    pub seq_tag: u64,
    /// NVMe submission queue command identifier (`CID`).
    pub cid: u16,
    /// Expected NVMe completion queue phase bit (`0` or `1`).
    pub expected_phase: u32,
    /// Sector-aligned device/file byte offset (`% 512 == 0`).
    pub device_offset: u64,
    /// Sector-aligned NVMe transfer length (`> 0`, `<= slab_bytes`, `% 512 == 0`).
    pub nvme_read_bytes: u64,
    /// Byte offset inside the slab where the requested tensor/media slice starts.
    pub payload_offset_in_slab: u64,
    /// Valid tensor/media payload length (`payload_offset_in_slab + payload_len_bytes <= nvme_read_bytes`).
    pub payload_len_bytes: u64,
    /// Base destination GPU VRAM virtual address for the target tensor/buffer.
    pub dst_gpu_va: u64,
    /// Byte offset within the target tensor/buffer where this slice lands.
    pub tensor_offset: u64,
}

/// Armed NVMe read command ticket referencing the bound IOMMU `iova_addr`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvmeReadTicket {
    pub slot_index: usize,
    pub seq_tag: u64,
    pub cid: u16,
    pub expected_phase: u32,
    pub iova_addr: u64,
    pub device_offset: u64,
    pub len_bytes: u64,
}

/// NVMe completion & IOMMU return outcome validated before handing a slab to the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvmeCompletion {
    pub seq_tag: u64,
    pub observed_cid: u16,
    pub observed_phase: u32,
    /// NVMe CQE status field (`0` = success). Non-zero still proves DMA stopped when CID+phase match.
    pub cqe_status: u32,
    pub bytes_transferred: u64,
    /// Result of `OP_RETURN_CLIENT` (`Ok(pages_returned)` or `Err(UNCERTAIN)` / status).
    pub iommu_return_status: Result<u64, u64>,
    /// Optional GPU-visible bus address bound for `0xC7B5` reads (if not pre-bound on the ring).
    pub gpu_src_bus_addr: Option<u64>,
}

/// GPU `0xC7B5` Ampere Copy Engine linear copy descriptor emitted on [`SlabState::ReadyForGpu`] -> [`SlabState::GpuCopyInFlight`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuCopyDescriptor {
    pub slot_index: usize,
    pub engine_class: u32,
    /// GPU-visible source bus address (`slot.gpu_bus_addr + payload_offset_in_slab`).
    pub src_bus_addr: u64,
    /// Target VRAM virtual address (`tensor_base_gpu_va + tensor_offset`).
    pub dst_gpu_va: u64,
    /// Exact payload byte length (`<= u32::MAX` and `<= MAX_GPU_COPY_CHUNK_BYTES`).
    pub len_bytes: u64,
    /// Byte offset inside the destination tensor/buffer.
    pub tensor_offset: u64,
    /// Monotonic sequence tag tying NVMe completion to `0xC7B5` fence retirement.
    pub seq_tag: u64,
}

impl GpuCopyDescriptor {
    /// Returns `len_bytes` encoded for `0xC7B5` `LINE_LENGTH_IN`.
    #[inline]
    pub const fn line_length_in(self) -> u32 {
        self.len_bytes as u32
    }
}

/// Single DMA slab slot inside [`DmaSlabRing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlabSlot {
    pub index: usize,
    /// 4 KiB-aligned virtual address in the client domain (`GLOBAL_VAS`).
    pub host_va: u64,
    /// Fixed slab capacity in bytes (non-zero multiple of 4 KiB).
    pub capacity_bytes: u64,
    /// Number of 4 KiB pages (`capacity_bytes / 4096`).
    pub pages: u64,
    /// GPU-visible bus address of the slab base (`0` if unbound).
    pub gpu_bus_addr: u64,
    /// Whether `gpu_bus_addr` is statically pre-mapped across ring lifetimes.
    pub static_gpu_bus: bool,
    /// Active NVMe IOMMU device address from `OP_LEND_CLIENT` (`0` when unmapped).
    pub nvme_iova: u64,
    /// True while an NVMe IOMMU client loan is active (or leaked to quarantine).
    pub nvme_loan_active: bool,
    /// Monotonic transfer sequence tag (`0` when `Free`).
    pub seq_tag: u64,
    /// NVMe CID armed for the current read.
    pub nvme_cid: u16,
    /// Expected NVMe CQE phase (`0` or `1`).
    pub expected_phase: u32,
    /// Device/file byte offset of the active read.
    pub device_offset: u64,
    /// Sector-aligned NVMe transfer byte length.
    pub nvme_read_bytes: u64,
    /// Payload start offset inside this slab (`< nvme_read_bytes`).
    pub payload_offset_in_slab: u64,
    /// Valid tensor/media payload bytes (`payload_offset_in_slab + payload_len_bytes <= nvme_read_bytes`).
    pub payload_len_bytes: u64,
    /// Target base GPU VRAM virtual address (`dst_gpu_va + tensor_offset` is copied).
    pub dst_gpu_va: u64,
    /// Byte offset inside the destination tensor/buffer.
    pub tensor_offset: u64,
    /// Explicit slot state.
    pub state: SlabState,
}

impl SlabSlot {
    const fn empty(
        index: usize,
        host_va: u64,
        capacity_bytes: u64,
        pages: u64,
        gpu_bus_addr: u64,
        static_gpu_bus: bool,
    ) -> Self {
        Self {
            index,
            host_va,
            capacity_bytes,
            pages,
            gpu_bus_addr,
            static_gpu_bus,
            nvme_iova: 0,
            nvme_loan_active: false,
            seq_tag: 0,
            nvme_cid: 0,
            expected_phase: 0,
            device_offset: 0,
            nvme_read_bytes: 0,
            payload_offset_in_slab: 0,
            payload_len_bytes: 0,
            dst_gpu_va: 0,
            tensor_offset: 0,
            state: SlabState::Free,
        }
    }

    fn clear_transfer(&mut self) {
        self.nvme_iova = 0;
        self.nvme_loan_active = false;
        if !self.static_gpu_bus {
            self.gpu_bus_addr = 0;
        }
        self.seq_tag = 0;
        self.nvme_cid = 0;
        self.expected_phase = 0;
        self.device_offset = 0;
        self.nvme_read_bytes = 0;
        self.payload_offset_in_slab = 0;
        self.payload_len_bytes = 0;
        self.dst_gpu_va = 0;
        self.tensor_offset = 0;
    }
}

/// Fixed-capacity double/ring-buffered zero-bounce DMA slab coordinator (`#! [no_std]`, zero `alloc`).
pub struct DmaSlabRing<const N: usize> {
    slab_bytes: u64,
    slots: [SlabSlot; N],
    next_seq_tag: u64,
    active_loans: usize,
    quarantined_loans: usize,
    lent_bytes: u64,
    quarantined_bytes: u64,
    retired_count: u64,
}

#[inline]
const fn is_page_aligned(addr: u64) -> bool {
    addr != 0 && (addr & (PAGE_BYTES - 1)) == 0
}

#[inline]
const fn ranges_overlap(a_start: u64, a_len: u64, b_start: u64, b_len: u64) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    let a_end = a_start.saturating_add(a_len);
    let b_end = b_start.saturating_add(b_len);
    a_start < b_end && b_start < a_end
}

fn validate_ring_params<const N: usize>(slab_bytes: u64) -> Result<u64, SlabError> {
    if N == 0 || N > MAX_LOANS {
        return Err(SlabError::InvalidRingCapacity);
    }
    if slab_bytes == 0 {
        return Err(SlabError::ZeroLength);
    }
    if slab_bytes % PAGE_BYTES != 0 {
        return Err(SlabError::UnalignedLength);
    }
    if slab_bytes > MAX_GPU_COPY_CHUNK_BYTES {
        return Err(SlabError::ChunkTooLargeForCopyEngine);
    }
    let total_bytes = (N as u64)
        .checked_mul(slab_bytes)
        .ok_or(SlabError::AddressOverflow)?;
    if total_bytes > WINDOW_BYTES {
        return Err(SlabError::WindowExhausted);
    }
    Ok(total_bytes)
}

impl<const N: usize> DmaSlabRing<N> {
    /// Constructs a ring of `N` contiguous 4 KiB-aligned slabs starting at `base_host_va`.
    ///
    /// If `base_gpu_bus_addr` is `Some(bus)`, each slab is also statically bound to
    /// `bus + i * slab_bytes` for `0xC7B5` reads; if `None`, callers supply the GPU-visible
    /// bus address per transfer via [`Self::bind_gpu_bus_addr`] or [`NvmeCompletion::gpu_src_bus_addr`].
    pub fn new(
        base_host_va: u64,
        slab_bytes: u64,
        base_gpu_bus_addr: Option<u64>,
    ) -> Result<Self, SlabError> {
        let total_bytes = validate_ring_params::<N>(slab_bytes)?;
        if !is_page_aligned(base_host_va) {
            return Err(SlabError::UnalignedAddress);
        }
        if !base_host_va
            .checked_add(total_bytes)
            .is_some_and(|end| end <= USER_VA_END)
        {
            return Err(SlabError::OutOfBounds);
        }
        if let Some(gpu_base) = base_gpu_bus_addr {
            if !is_page_aligned(gpu_base) {
                return Err(SlabError::UnalignedAddress);
            }
            if !gpu_base
                .checked_add(total_bytes)
                .is_some_and(|end| end <= PHYSICAL_END)
            {
                return Err(SlabError::OutOfBounds);
            }
        }

        let pages = slab_bytes / PAGE_BYTES;
        let mut idx = 0usize;
        let slots = [(); N].map(|_| {
            let i = idx;
            idx += 1;
            let off = (i as u64) * slab_bytes;
            let host_va = base_host_va + off;
            let (gpu_bus_addr, static_gpu_bus) = match base_gpu_bus_addr {
                Some(bus) => (bus + off, true),
                None => (0, false),
            };
            SlabSlot::empty(i, host_va, slab_bytes, pages, gpu_bus_addr, static_gpu_bus)
        });

        Ok(Self {
            slab_bytes,
            slots,
            next_seq_tag: 1,
            active_loans: 0,
            quarantined_loans: 0,
            lent_bytes: 0,
            quarantined_bytes: 0,
            retired_count: 0,
        })
    }

    /// Constructs a ring over an authorized boot/shared [`RegionView`].
    pub fn from_region_view(view: RegionView, slab_bytes: u64) -> Result<Self, SlabError> {
        let total_bytes = validate_ring_params::<N>(slab_bytes)?;
        if view.region_id == 0 || view.length < total_bytes || view.length % PAGE_BYTES != 0 {
            return Err(SlabError::OutOfBounds);
        }
        Self::new(view.virtual_address, slab_bytes, view.dma_address)
    }

    /// Constructs a ring from `N` explicitly enumerated non-overlapping 4 KiB-aligned slabs.
    pub fn from_disjoint_slabs(
        host_vas: [u64; N],
        slab_bytes: u64,
        gpu_bus_addrs: Option<[u64; N]>,
    ) -> Result<Self, SlabError> {
        let _ = validate_ring_params::<N>(slab_bytes)?;
        for i in 0..N {
            let va = host_vas[i];
            if !is_page_aligned(va) {
                return Err(SlabError::UnalignedAddress);
            }
            if !va
                .checked_add(slab_bytes)
                .is_some_and(|end| end <= USER_VA_END)
            {
                return Err(SlabError::OutOfBounds);
            }
            for j in 0..i {
                if ranges_overlap(va, slab_bytes, host_vas[j], slab_bytes) {
                    return Err(SlabError::OverlappingBusRange);
                }
            }
            if let Some(ref buses) = gpu_bus_addrs {
                let bus = buses[i];
                if !is_page_aligned(bus) {
                    return Err(SlabError::UnalignedAddress);
                }
                if !bus
                    .checked_add(slab_bytes)
                    .is_some_and(|end| end <= PHYSICAL_END)
                {
                    return Err(SlabError::OutOfBounds);
                }
                for j in 0..i {
                    if ranges_overlap(bus, slab_bytes, buses[j], slab_bytes) {
                        return Err(SlabError::OverlappingBusRange);
                    }
                }
            }
        }

        let pages = slab_bytes / PAGE_BYTES;
        let mut idx = 0usize;
        let slots = [(); N].map(|_| {
            let i = idx;
            idx += 1;
            let (gpu_bus_addr, static_gpu_bus) = match gpu_bus_addrs {
                Some(ref buses) => (buses[i], true),
                None => (0, false),
            };
            SlabSlot::empty(
                i,
                host_vas[i],
                slab_bytes,
                pages,
                gpu_bus_addr,
                static_gpu_bus,
            )
        });

        Ok(Self {
            slab_bytes,
            slots,
            next_seq_tag: 1,
            active_loans: 0,
            quarantined_loans: 0,
            lent_bytes: 0,
            quarantined_bytes: 0,
            retired_count: 0,
        })
    }

    pub const fn capacity(&self) -> usize {
        N
    }

    pub const fn slab_bytes(&self) -> u64 {
        self.slab_bytes
    }

    pub fn slot(&self, index: usize) -> Result<&SlabSlot, SlabError> {
        self.slots.get(index).ok_or(SlabError::InvalidSlotIndex)
    }

    pub fn slots(&self) -> &[SlabSlot; N] {
        &self.slots
    }

    pub fn free_count(&self) -> usize {
        self.slots.iter().filter(|s| s.state == SlabState::Free).count()
    }

    pub fn offered_count(&self) -> usize {
        self.slots.iter().filter(|s| s.state == SlabState::Offered).count()
    }

    pub fn nvme_in_flight_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| s.state == SlabState::NvmeInFlight)
            .count()
    }

    pub fn ready_for_gpu_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| s.state == SlabState::ReadyForGpu)
            .count()
    }

    pub fn gpu_copy_in_flight_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| s.state == SlabState::GpuCopyInFlight)
            .count()
    }

    pub fn quarantined_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| s.state == SlabState::Quarantined)
            .count()
    }

    pub const fn active_loans(&self) -> usize {
        self.active_loans
    }

    pub const fn quarantined_loans(&self) -> usize {
        self.quarantined_loans
    }

    pub const fn lent_bytes(&self) -> u64 {
        self.lent_bytes
    }

    pub const fn quarantined_bytes(&self) -> u64 {
        self.quarantined_bytes
    }

    pub const fn remaining_window_bytes(&self) -> u64 {
        WINDOW_BYTES.saturating_sub(self.lent_bytes.saturating_add(self.quarantined_bytes))
    }

    pub const fn next_seq_tag(&self) -> u64 {
        self.next_seq_tag
    }

    pub const fn retired_count(&self) -> u64 {
        self.retired_count
    }

    /// Finds the first [`SlabState::Free`] slot index.
    /// Fails closed with [`SlabError::SlotQuarantined`] if all slots are quarantined.
    pub fn next_free_slot(&self) -> Result<usize, SlabError> {
        if let Some(s) = self.slots.iter().find(|s| s.state == SlabState::Free) {
            return Ok(s.index);
        }
        if self.quarantined_count() == N {
            return Err(SlabError::SlotQuarantined);
        }
        Err(SlabError::NoFreeSlot)
    }

    /// Finds the [`SlabState::ReadyForGpu`] slot with the lowest monotonic `seq_tag`.
    pub fn next_ready_slot(&self) -> Result<usize, SlabError> {
        self.slots
            .iter()
            .filter(|s| s.state == SlabState::ReadyForGpu)
            .min_by_key(|s| s.seq_tag)
            .map(|s| s.index)
            .ok_or(SlabError::NoReadySlot)
    }

    fn alloc_seq_tag(&mut self) -> Result<u64, SlabError> {
        let tag = self.next_seq_tag;
        self.next_seq_tag = self
            .next_seq_tag
            .checked_add(1)
            .ok_or(SlabError::AddressOverflow)?;
        Ok(tag)
    }

    fn check_non_quarantined(&self, slot_index: usize) -> Result<SlabState, SlabError> {
        let slot = self.slots.get(slot_index).ok_or(SlabError::InvalidSlotIndex)?;
        if slot.state == SlabState::Quarantined {
            return Err(SlabError::SlotQuarantined);
        }
        Ok(slot.state)
    }

    fn quarantine_internal(&mut self, slot_index: usize) {
        if let Some(slot) = self.slots.get_mut(slot_index) {
            if slot.state == SlabState::Quarantined {
                return;
            }
            if slot.nvme_loan_active {
                slot.nvme_loan_active = false;
                self.active_loans = self.active_loans.saturating_sub(1);
                self.lent_bytes = self.lent_bytes.saturating_sub(slot.capacity_bytes);
                self.quarantined_loans += 1;
                self.quarantined_bytes = self.quarantined_bytes.saturating_add(slot.capacity_bytes);
            } else if slot.gpu_bus_addr != 0 && !slot.static_gpu_bus {
                self.quarantined_bytes = self.quarantined_bytes.saturating_add(slot.capacity_bytes);
            }
            slot.state = SlabState::Quarantined;
        }
    }

    /// Transitions `Free -> Offered`, issuing a monotonic `seq_tag` for `OP_OFFER` (`SYS_DMA = 90`).
    pub fn offer_slot(&mut self, slot_index: usize) -> Result<SlabOffer, SlabError> {
        let state = self.check_non_quarantined(slot_index)?;
        if state != SlabState::Free {
            return Err(SlabError::InvalidTransition);
        }
        if self.active_loans + self.quarantined_loans >= MAX_LOANS {
            return Err(SlabError::LoanTableFull);
        }
        if self.lent_bytes + self.quarantined_bytes + self.slab_bytes > WINDOW_BYTES {
            return Err(SlabError::WindowExhausted);
        }
        let seq_tag = self.alloc_seq_tag()?;
        let slot = &mut self.slots[slot_index];
        slot.clear_transfer();
        slot.seq_tag = seq_tag;
        slot.state = SlabState::Offered;
        Ok(SlabOffer {
            slot_index,
            host_va: slot.host_va,
            bytes: slot.capacity_bytes,
            pages: slot.pages,
            seq_tag,
        })
    }

    /// Offers the next [`SlabState::Free`] slot.
    pub fn offer_next_free(&mut self) -> Result<SlabOffer, SlabError> {
        let idx = self.next_free_slot()?;
        self.offer_slot(idx)
    }

    /// Withdraws an `OP_OFFER` (`Offered -> Free`) before any `OP_LEND_CLIENT` loan was bound.
    pub fn withdraw_offer(&mut self, slot_index: usize, seq_tag: u64) -> Result<(), SlabError> {
        let state = self.check_non_quarantined(slot_index)?;
        if state != SlabState::Offered {
            return Err(SlabError::InvalidTransition);
        }
        let slot = &mut self.slots[slot_index];
        if slot.seq_tag != seq_tag {
            return Err(SlabError::SequenceMismatch);
        }
        if slot.nvme_loan_active || slot.nvme_iova != 0 {
            return Err(SlabError::InvalidTransition);
        }
        slot.clear_transfer();
        slot.state = SlabState::Free;
        Ok(())
    }

    /// Binds an IOMMU `Loan` (returned by `OP_LEND_CLIENT` / `OP_LEND`) onto an [`SlabState::Offered`] slot.
    pub fn bind_offered_iova(
        &mut self,
        slot_index: usize,
        seq_tag: u64,
        loan: Loan,
        access_flags: u64,
    ) -> Result<(), SlabError> {
        let state = self.check_non_quarantined(slot_index)?;
        if state != SlabState::Offered {
            return Err(SlabError::InvalidTransition);
        }
        if access_flags == 0
            || (access_flags & !(DEVICE_READ | DEVICE_WRITE)) != 0
            || (access_flags & DEVICE_WRITE) == 0
        {
            return Err(SlabError::InvalidAccessFlags);
        }
        if !is_page_aligned(loan.device_address) {
            return Err(SlabError::UnalignedAddress);
        }
        let slot_pages = self.slots[slot_index].pages;
        let slot_cap = self.slots[slot_index].capacity_bytes;
        if loan.pages != slot_pages {
            return Err(SlabError::OutOfBounds);
        }
        if !loan
            .device_address
            .checked_add(slot_cap)
            .is_some_and(|end| end <= PHYSICAL_END)
        {
            return Err(SlabError::OutOfBounds);
        }
        if self.slots[slot_index].seq_tag != seq_tag {
            return Err(SlabError::SequenceMismatch);
        }
        if self.slots[slot_index].nvme_loan_active {
            return Err(SlabError::InvalidTransition);
        }
        if self.active_loans + self.quarantined_loans >= MAX_LOANS {
            return Err(SlabError::LoanTableFull);
        }
        if self.lent_bytes + self.quarantined_bytes + slot_cap > WINDOW_BYTES {
            return Err(SlabError::WindowExhausted);
        }

        // Reject any overlap with active or permanently quarantined device bus ranges.
        for other in &self.slots {
            if other.index == slot_index {
                continue;
            }
            if other.nvme_iova != 0
                && ranges_overlap(
                    loan.device_address,
                    slot_cap,
                    other.nvme_iova,
                    other.capacity_bytes,
                )
            {
                return Err(SlabError::OverlappingBusRange);
            }
            if other.state == SlabState::Quarantined
                && other.gpu_bus_addr != 0
                && ranges_overlap(
                    loan.device_address,
                    slot_cap,
                    other.gpu_bus_addr,
                    other.capacity_bytes,
                )
            {
                return Err(SlabError::OverlappingBusRange);
            }
        }

        let slot = &mut self.slots[slot_index];
        slot.nvme_iova = loan.device_address;
        slot.nvme_loan_active = true;
        self.active_loans += 1;
        self.lent_bytes += slot_cap;
        Ok(())
    }

    /// Binds a 4 KiB-aligned GPU-visible source bus address onto a slot in `Offered` or `ReadyForGpu`.
    pub fn bind_gpu_bus_addr(
        &mut self,
        slot_index: usize,
        gpu_bus_addr: u64,
    ) -> Result<(), SlabError> {
        let state = self.check_non_quarantined(slot_index)?;
        if state != SlabState::Offered && state != SlabState::ReadyForGpu {
            return Err(SlabError::InvalidTransition);
        }
        self.validate_and_set_gpu_bus_addr(slot_index, gpu_bus_addr)
    }

    fn validate_and_set_gpu_bus_addr(
        &mut self,
        slot_index: usize,
        gpu_bus_addr: u64,
    ) -> Result<(), SlabError> {
        if !is_page_aligned(gpu_bus_addr) {
            return Err(SlabError::UnalignedAddress);
        }
        let slot_cap = self.slots[slot_index].capacity_bytes;
        if !gpu_bus_addr
            .checked_add(slot_cap)
            .is_some_and(|end| end <= PHYSICAL_END)
        {
            return Err(SlabError::OutOfBounds);
        }
        for other in &self.slots {
            if other.index == slot_index {
                continue;
            }
            if other.gpu_bus_addr != 0
                && ranges_overlap(gpu_bus_addr, slot_cap, other.gpu_bus_addr, other.capacity_bytes)
            {
                return Err(SlabError::OverlappingBusRange);
            }
        }
        self.slots[slot_index].gpu_bus_addr = gpu_bus_addr;
        Ok(())
    }

    /// Advances producer `Offered -> NvmeInFlight` after validating NVMe sector alignment,
    /// slab bounds, bound IOMMU `nvme_iova`, and monotonic `seq_tag`.
    pub fn begin_nvme_read(
        &mut self,
        slot_index: usize,
        req: NvmeReadRequest,
    ) -> Result<NvmeReadTicket, SlabError> {
        let state = self.check_non_quarantined(slot_index)?;
        if state != SlabState::Offered {
            return Err(SlabError::InvalidTransition);
        }
        let slot = &self.slots[slot_index];
        if req.seq_tag != slot.seq_tag {
            return Err(SlabError::SequenceMismatch);
        }
        if !slot.nvme_loan_active || slot.nvme_iova == 0 {
            return Err(SlabError::InvalidTransition);
        }
        if req.expected_phase > 1 {
            return Err(SlabError::InvalidTransition);
        }
        if req.nvme_read_bytes == 0 || req.payload_len_bytes == 0 {
            return Err(SlabError::ZeroLength);
        }
        if req.device_offset % NVME_SECTOR_BYTES != 0
            || req.nvme_read_bytes % NVME_SECTOR_BYTES != 0
        {
            return Err(SlabError::UnalignedLength);
        }
        if req.nvme_read_bytes > slot.capacity_bytes {
            return Err(SlabError::OutOfBounds);
        }
        let payload_end = req
            .payload_offset_in_slab
            .checked_add(req.payload_len_bytes)
            .ok_or(SlabError::AddressOverflow)?;
        if payload_end > req.nvme_read_bytes {
            return Err(SlabError::OutOfBounds);
        }
        if req.payload_len_bytes > MAX_GPU_COPY_CHUNK_BYTES {
            return Err(SlabError::ChunkTooLargeForCopyEngine);
        }
        if req.device_offset.checked_add(req.nvme_read_bytes).is_none() {
            return Err(SlabError::AddressOverflow);
        }
        if req.dst_gpu_va == 0 {
            return Err(SlabError::UnalignedAddress);
        }
        req.dst_gpu_va
            .checked_add(req.tensor_offset)
            .and_then(|base| base.checked_add(req.payload_len_bytes))
            .ok_or(SlabError::AddressOverflow)?;

        for other in &self.slots {
            if other.index != slot_index
                && other.state == SlabState::NvmeInFlight
                && other.nvme_cid == req.cid
            {
                return Err(SlabError::DuplicateCid);
            }
        }

        let slot = &mut self.slots[slot_index];
        let iova_addr = slot.nvme_iova;
        slot.nvme_cid = req.cid;
        slot.expected_phase = req.expected_phase;
        slot.device_offset = req.device_offset;
        slot.nvme_read_bytes = req.nvme_read_bytes;
        slot.payload_offset_in_slab = req.payload_offset_in_slab;
        slot.payload_len_bytes = req.payload_len_bytes;
        slot.dst_gpu_va = req.dst_gpu_va;
        slot.tensor_offset = req.tensor_offset;
        slot.state = SlabState::NvmeInFlight;

        Ok(NvmeReadTicket {
            slot_index,
            seq_tag: req.seq_tag,
            cid: req.cid,
            expected_phase: req.expected_phase,
            iova_addr,
            device_offset: req.device_offset,
            len_bytes: req.nvme_read_bytes,
        })
    }

    /// Validates NVMe CQE identity (`seq_tag`, `cid`, `phase`, byte count) and IOMMU return
    /// (`OP_RETURN_CLIENT`), transitioning `NvmeInFlight -> ReadyForGpu`.
    ///
    /// Fail-closed custody (matching `apps/sexdrive/src/dma_transfer.rs`):
    /// - Mismatched `seq_tag`, `cid`, `phase`, or `bytes_transferred` permanently quarantines
    ///   the slot and returns [`SlabError::CompletionMismatch`].
    /// - Any failed or `UNCERTAIN` IOMMU flush permanently quarantines the slot and returns
    ///   [`SlabError::UncertainIommuFlush`].
    /// - If `cid` + `phase` + IOMMU return all succeeded, a non-zero `cqe_status` proves NVMe
    ///   DMA stopped: the slot refuses GPU handoff, retires cleanly to `Free`, and returns
    ///   [`SlabError::NvmeIoError`].
    pub fn complete_nvme_read(
        &mut self,
        slot_index: usize,
        completion: NvmeCompletion,
    ) -> Result<(), SlabError> {
        let state = self.check_non_quarantined(slot_index)?;
        if state != SlabState::NvmeInFlight {
            return Err(SlabError::InvalidTransition);
        }

        let (expected_seq, expected_cid, expected_phase, expected_bytes, slot_pages, slot_cap) = {
            let s = &self.slots[slot_index];
            (
                s.seq_tag,
                s.nvme_cid,
                s.expected_phase,
                s.nvme_read_bytes,
                s.pages,
                s.capacity_bytes,
            )
        };

        if completion.seq_tag != expected_seq
            || completion.observed_cid != expected_cid
            || completion.observed_phase != expected_phase
            || completion.bytes_transferred != expected_bytes
        {
            self.quarantine_internal(slot_index);
            return Err(SlabError::CompletionMismatch);
        }

        match completion.iommu_return_status {
            Ok(returned_pages) if returned_pages == slot_pages => {
                let slot = &mut self.slots[slot_index];
                if slot.nvme_loan_active {
                    slot.nvme_loan_active = false;
                    slot.nvme_iova = 0;
                    self.active_loans = self.active_loans.saturating_sub(1);
                    self.lent_bytes = self.lent_bytes.saturating_sub(slot_cap);
                }
            }
            _ => {
                self.quarantine_internal(slot_index);
                return Err(SlabError::UncertainIommuFlush);
            }
        }

        if completion.cqe_status != 0 {
            let slot = &mut self.slots[slot_index];
            slot.clear_transfer();
            slot.state = SlabState::Free;
            return Err(SlabError::NvmeIoError(completion.cqe_status));
        }

        if let Some(bus_addr) = completion.gpu_src_bus_addr {
            if let Err(err) = self.validate_and_set_gpu_bus_addr(slot_index, bus_addr) {
                self.quarantine_internal(slot_index);
                return Err(err);
            }
        }

        self.slots[slot_index].state = SlabState::ReadyForGpu;
        Ok(())
    }

    /// Transitions consumer `ReadyForGpu -> GpuCopyInFlight` and produces the `0xC7B5`
    /// copy descriptor (`src_bus_addr`, `dst_gpu_va`, `len_bytes`, `tensor_offset`, `seq_tag`).
    pub fn begin_gpu_copy(&mut self, slot_index: usize) -> Result<GpuCopyDescriptor, SlabError> {
        let state = self.check_non_quarantined(slot_index)?;
        if state != SlabState::ReadyForGpu {
            return Err(SlabError::InvalidTransition);
        }

        let slot = &self.slots[slot_index];
        if !is_page_aligned(slot.gpu_bus_addr) {
            return Err(SlabError::UnalignedAddress);
        }
        if slot.payload_len_bytes == 0 || slot.payload_len_bytes > MAX_GPU_COPY_CHUNK_BYTES {
            return Err(SlabError::ZeroLength);
        }
        let payload_end = slot
            .payload_offset_in_slab
            .checked_add(slot.payload_len_bytes)
            .ok_or(SlabError::AddressOverflow)?;
        if payload_end > slot.nvme_read_bytes || slot.nvme_read_bytes > slot.capacity_bytes {
            return Err(SlabError::OutOfBounds);
        }
        let src_bus_addr = slot
            .gpu_bus_addr
            .checked_add(slot.payload_offset_in_slab)
            .ok_or(SlabError::AddressOverflow)?;
        let dst_gpu_va = slot
            .dst_gpu_va
            .checked_add(slot.tensor_offset)
            .ok_or(SlabError::AddressOverflow)?;

        let desc = GpuCopyDescriptor {
            slot_index,
            engine_class: GPU_COPY_ENGINE_CLASS,
            src_bus_addr,
            dst_gpu_va,
            len_bytes: slot.payload_len_bytes,
            tensor_offset: slot.tensor_offset,
            seq_tag: slot.seq_tag,
        };
        self.slots[slot_index].state = SlabState::GpuCopyInFlight;
        Ok(desc)
    }

    /// Selects the lowest-`seq_tag` [`SlabState::ReadyForGpu`] slot and starts its `0xC7B5` copy.
    pub fn begin_next_gpu_copy(&mut self) -> Result<GpuCopyDescriptor, SlabError> {
        let idx = self.next_ready_slot()?;
        self.begin_gpu_copy(idx)
    }

    /// Retires a [`SlabState::GpuCopyInFlight`] slot back to [`SlabState::Free`] after `0xC7B5`
    /// semaphore/fence confirmation. Mismatched `seq_tag` or unconfirmed fence quarantines the slot.
    pub fn retire_gpu_copy(
        &mut self,
        slot_index: usize,
        observed_seq_tag: u64,
        fence_confirmed: bool,
    ) -> Result<(), SlabError> {
        let state = self.check_non_quarantined(slot_index)?;
        if state != SlabState::GpuCopyInFlight {
            return Err(SlabError::InvalidTransition);
        }
        let expected_seq = self.slots[slot_index].seq_tag;
        if observed_seq_tag != expected_seq {
            self.quarantine_internal(slot_index);
            return Err(SlabError::CompletionMismatch);
        }
        if !fence_confirmed {
            self.quarantine_internal(slot_index);
            return Err(SlabError::UncertainIommuFlush);
        }

        let slot = &mut self.slots[slot_index];
        slot.clear_transfer();
        slot.state = SlabState::Free;
        self.retired_count = self.retired_count.saturating_add(1);
        Ok(())
    }

    /// Permanently quarantines `slot_index` (e.g., watchdog timeout or uncertain `Drop` guard).
    pub fn quarantine_slot(&mut self, slot_index: usize) -> Result<(), SlabError> {
        if slot_index >= N {
            return Err(SlabError::InvalidSlotIndex);
        }
        self.quarantine_internal(slot_index);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C, align(4096))]
    struct AlignedPool<const BYTES: usize>([u8; BYTES]);

    #[test]
    fn rejects_unaligned_zero_overflow_and_invalid_ring_bounds() {
        // Capacity 0 or > MAX_LOANS rejected.
        assert_eq!(
            DmaSlabRing::<0>::new(0x10000, PAGE_BYTES, None).err(),
            Some(SlabError::InvalidRingCapacity)
        );
        assert_eq!(
            DmaSlabRing::<65>::new(0x10000, PAGE_BYTES, None).err(),
            Some(SlabError::InvalidRingCapacity)
        );

        // Zero or unaligned host VA / slab size rejected.
        assert_eq!(
            DmaSlabRing::<2>::new(0, PAGE_BYTES, None).err(),
            Some(SlabError::UnalignedAddress)
        );
        assert_eq!(
            DmaSlabRing::<2>::new(0x1000 + 64, PAGE_BYTES, None).err(),
            Some(SlabError::UnalignedAddress)
        );
        assert_eq!(
            DmaSlabRing::<2>::new(0x10000, 0, None).err(),
            Some(SlabError::ZeroLength)
        );
        assert_eq!(
            DmaSlabRing::<2>::new(0x10000, 512, None).err(),
            Some(SlabError::UnalignedLength)
        );

        // Exceeding USER_VA_END or PHYSICAL_END or WINDOW_BYTES rejected.
        assert_eq!(
            DmaSlabRing::<2>::new(USER_VA_END - PAGE_BYTES, PAGE_BYTES, None).err(),
            Some(SlabError::OutOfBounds)
        );
        assert_eq!(
            DmaSlabRing::<2>::new(0x10000, PAGE_BYTES, Some(PHYSICAL_END - PAGE_BYTES)).err(),
            Some(SlabError::OutOfBounds)
        );
        assert_eq!(
            DmaSlabRing::<2>::new(0x10000, WINDOW_BYTES / 2 + PAGE_BYTES, None).err(),
            Some(SlabError::WindowExhausted)
        );

        // Overlapping disjoint slabs rejected.
        assert_eq!(
            DmaSlabRing::<2>::from_disjoint_slabs([0x20000, 0x20000], PAGE_BYTES, None).err(),
            Some(SlabError::OverlappingBusRange)
        );

        // Loan binding, sector alignment, and payload bounds checks.
        let mut ring = DmaSlabRing::<2>::new(0x10_0000, 2 * PAGE_BYTES, Some(0x200_0000)).unwrap();
        let offer0 = ring.offer_slot(0).unwrap();
        assert_eq!(offer0.pages, 2);
        assert_eq!(offer0.seq_tag, 1);

        // Unaligned IOVA rejected.
        assert_eq!(
            ring.bind_offered_iova(
                0,
                offer0.seq_tag,
                Loan { device_address: 0x300_0001, pages: 2 },
                DEVICE_WRITE,
            ),
            Err(SlabError::UnalignedAddress)
        );
        // Page count mismatch rejected.
        assert_eq!(
            ring.bind_offered_iova(
                0,
                offer0.seq_tag,
                Loan { device_address: 0x300_0000, pages: 1 },
                DEVICE_WRITE,
            ),
            Err(SlabError::OutOfBounds)
        );
        // Missing DEVICE_WRITE rejected.
        assert_eq!(
            ring.bind_offered_iova(
                0,
                offer0.seq_tag,
                Loan { device_address: 0x300_0000, pages: 2 },
                DEVICE_READ,
            ),
            Err(SlabError::InvalidAccessFlags)
        );

        // Valid bind on slot 0, then overlapping IOVA on slot 1 rejected.
        ring.bind_offered_iova(
            0,
            offer0.seq_tag,
            Loan { device_address: 0x300_0000, pages: 2 },
            DEVICE_WRITE,
        )
        .unwrap();
        let offer1 = ring.offer_slot(1).unwrap();
        assert_eq!(
            ring.bind_offered_iova(
                1,
                offer1.seq_tag,
                Loan { device_address: 0x300_1000, pages: 2 },
                DEVICE_WRITE,
            ),
            Err(SlabError::OverlappingBusRange)
        );

        // NVMe read validation: unaligned device offset, unaligned read len, and slab overflow.
        assert_eq!(
            ring.begin_nvme_read(
                0,
                NvmeReadRequest {
                    seq_tag: offer0.seq_tag,
                    cid: 10,
                    expected_phase: 1,
                    device_offset: 128,
                    nvme_read_bytes: 4096,
                    payload_offset_in_slab: 0,
                    payload_len_bytes: 18,
                    dst_gpu_va: 0x8000_0000,
                    tensor_offset: 0,
                },
            ),
            Err(SlabError::UnalignedLength)
        );
        assert_eq!(
            ring.begin_nvme_read(
                0,
                NvmeReadRequest {
                    seq_tag: offer0.seq_tag,
                    cid: 10,
                    expected_phase: 1,
                    device_offset: 0,
                    nvme_read_bytes: 2 * PAGE_BYTES + 512,
                    payload_offset_in_slab: 0,
                    payload_len_bytes: 18,
                    dst_gpu_va: 0x8000_0000,
                    tensor_offset: 0,
                },
            ),
            Err(SlabError::OutOfBounds)
        );
        assert_eq!(
            ring.begin_nvme_read(
                0,
                NvmeReadRequest {
                    seq_tag: offer0.seq_tag,
                    cid: 10,
                    expected_phase: 1,
                    device_offset: 0,
                    nvme_read_bytes: 4096,
                    payload_offset_in_slab: 4000,
                    payload_len_bytes: 128,
                    dst_gpu_va: 0x8000_0000,
                    tensor_offset: 0,
                },
            ),
            Err(SlabError::OutOfBounds)
        );
    }

    #[test]
    fn double_buffered_nvme_and_gpu_overlap_pipeline() {
        const SLAB_BYTES: usize = 4096;
        const CHUNK_BYTES: usize = 2048;
        const NUM_CHUNKS: usize = 6;

        // Backing simulated NVMe storage and destination GPU VRAM (zero bounce buffers).
        let mut nvme_disk = [0u8; NUM_CHUNKS * CHUNK_BYTES];
        for (i, b) in nvme_disk.iter_mut().enumerate() {
            *b = ((i * 131 + 17) & 0xFF) as u8;
        }
        let mut slab_pool = AlignedPool::<{ 2 * SLAB_BYTES }>([0u8; 2 * SLAB_BYTES]);
        let mut gpu_vram = [0u8; NUM_CHUNKS * CHUNK_BYTES];

        let base_host_va = slab_pool.0.as_ptr() as u64;
        // Align simulated host VA if host stack happened not to respect >4K, though align(4096) does.
        assert_eq!(base_host_va % PAGE_BYTES, 0);
        let base_gpu_bus = 0x5000_0000u64;
        let dst_vram_va = 0x1_0000_0000u64;

        let mut ring =
            DmaSlabRing::<2>::new(base_host_va, SLAB_BYTES as u64, Some(base_gpu_bus)).unwrap();

        // Step 0: prime NVMe read on slot 0 (chunk 0) and slot 1 (chunk 1).
        let o0 = ring.offer_next_free().unwrap();
        assert_eq!(o0.slot_index, 0);
        ring.bind_offered_iova(
            0,
            o0.seq_tag,
            Loan { device_address: 0x4000_0000, pages: 1 },
            DEVICE_WRITE,
        )
        .unwrap();
        let t0 = ring
            .begin_nvme_read(
                0,
                NvmeReadRequest {
                    seq_tag: o0.seq_tag,
                    cid: 100,
                    expected_phase: 1,
                    device_offset: 0,
                    nvme_read_bytes: CHUNK_BYTES as u64,
                    payload_offset_in_slab: 64,
                    payload_len_bytes: (CHUNK_BYTES - 64) as u64,
                    dst_gpu_va: dst_vram_va,
                    tensor_offset: 0,
                },
            )
            .unwrap();
        // Simulated NVMe DMA writes directly into slab 0.
        slab_pool.0[..CHUNK_BYTES].copy_from_slice(&nvme_disk[..CHUNK_BYTES]);

        let o1 = ring.offer_next_free().unwrap();
        assert_eq!(o1.slot_index, 1);
        ring.bind_offered_iova(
            1,
            o1.seq_tag,
            Loan { device_address: 0x4000_1000, pages: 1 },
            DEVICE_WRITE,
        )
        .unwrap();
        let t1 = ring
            .begin_nvme_read(
                1,
                NvmeReadRequest {
                    seq_tag: o1.seq_tag,
                    cid: 101,
                    expected_phase: 1,
                    device_offset: CHUNK_BYTES as u64,
                    nvme_read_bytes: CHUNK_BYTES as u64,
                    payload_offset_in_slab: 0,
                    payload_len_bytes: CHUNK_BYTES as u64,
                    dst_gpu_va: dst_vram_va,
                    tensor_offset: (CHUNK_BYTES - 64) as u64,
                },
            )
            .unwrap();
        slab_pool.0[SLAB_BYTES..SLAB_BYTES + CHUNK_BYTES]
            .copy_from_slice(&nvme_disk[CHUNK_BYTES..2 * CHUNK_BYTES]);

        assert_eq!(ring.nvme_in_flight_count(), 2);
        assert_eq!(ring.active_loans(), 2);

        // Complete NVMe for slot 0 and launch 0xC7B5 GPU copy WHILE slot 1 is still NvmeInFlight!
        ring.complete_nvme_read(
            0,
            NvmeCompletion {
                seq_tag: t0.seq_tag,
                observed_cid: t0.cid,
                observed_phase: t0.expected_phase,
                cqe_status: 0,
                bytes_transferred: t0.len_bytes,
                iommu_return_status: Ok(1),
                gpu_src_bus_addr: None,
            },
        )
        .unwrap();
        let desc0 = ring.begin_next_gpu_copy().unwrap();
        assert_eq!(desc0.engine_class, 0xC7B5);
        assert_eq!(desc0.slot_index, 0);
        assert_eq!(desc0.src_bus_addr, base_gpu_bus + 64);
        assert_eq!(desc0.dst_gpu_va, dst_vram_va);
        assert_eq!(desc0.len_bytes, (CHUNK_BYTES - 64) as u64);
        assert_eq!(desc0.tensor_offset, 0);
        assert_eq!(desc0.seq_tag, t0.seq_tag);

        // True double-buffered overlap check: slot 0 in GPU copy AND slot 1 in NVMe flight!
        assert_eq!(ring.gpu_copy_in_flight_count(), 1);
        assert_eq!(ring.nvme_in_flight_count(), 1);

        // Simulate 0xC7B5 reading directly from slab 0 into VRAM.
        let len0 = desc0.len_bytes as usize;
        gpu_vram[desc0.tensor_offset as usize..desc0.tensor_offset as usize + len0]
            .copy_from_slice(&slab_pool.0[64..64 + len0]);
        ring.retire_gpu_copy(0, desc0.seq_tag, true).unwrap();

        // Complete slot 1 NVMe, launch GPU copy on slot 1, and verify VRAM contents.
        ring.complete_nvme_read(
            1,
            NvmeCompletion {
                seq_tag: t1.seq_tag,
                observed_cid: t1.cid,
                observed_phase: t1.expected_phase,
                cqe_status: 0,
                bytes_transferred: t1.len_bytes,
                iommu_return_status: Ok(1),
                gpu_src_bus_addr: None,
            },
        )
        .unwrap();
        let desc1 = ring.begin_next_gpu_copy().unwrap();
        assert_eq!(desc1.slot_index, 1);
        assert_eq!(desc1.src_bus_addr, base_gpu_bus + SLAB_BYTES as u64);
        let off1 = desc1.tensor_offset as usize;
        let len1 = desc1.len_bytes as usize;
        gpu_vram[off1..off1 + len1]
            .copy_from_slice(&slab_pool.0[SLAB_BYTES..SLAB_BYTES + len1]);
        ring.retire_gpu_copy(1, desc1.seq_tag, true).unwrap();

        assert_eq!(ring.free_count(), 2);
        assert_eq!(ring.active_loans(), 0);
        assert_eq!(ring.retired_count(), 2);
        assert_eq!(
            &gpu_vram[..len0 + len1],
            &nvme_disk[64..64 + len0 + len1]
        );
    }

    #[test]
    fn quarantines_on_mismatched_cqe_uncertain_iommu_and_bad_fence_and_refuses_reuse() {
        let mut ring = DmaSlabRing::<2>::new(0x10_0000, PAGE_BYTES, Some(0x200_0000)).unwrap();

        // 1. Mismatched NVMe CID -> Quarantine slot 0 permanently.
        let o0 = ring.offer_slot(0).unwrap();
        ring.bind_offered_iova(
            0,
            o0.seq_tag,
            Loan { device_address: 0x300_0000, pages: 1 },
            DEVICE_WRITE,
        )
        .unwrap();
        let t0 = ring
            .begin_nvme_read(
                0,
                NvmeReadRequest {
                    seq_tag: o0.seq_tag,
                    cid: 42,
                    expected_phase: 1,
                    device_offset: 0,
                    nvme_read_bytes: 4096,
                    payload_offset_in_slab: 0,
                    payload_len_bytes: 4096,
                    dst_gpu_va: 0x1_0000_0000,
                    tensor_offset: 0,
                },
            )
            .unwrap();
        assert_eq!(
            ring.complete_nvme_read(
                0,
                NvmeCompletion {
                    seq_tag: t0.seq_tag,
                    observed_cid: 99, // wrong CID
                    observed_phase: 1,
                    cqe_status: 0,
                    bytes_transferred: 4096,
                    iommu_return_status: Ok(1),
                    gpu_src_bus_addr: None,
                },
            ),
            Err(SlabError::CompletionMismatch)
        );
        assert_eq!(ring.slot(0).unwrap().state, SlabState::Quarantined);
        assert_eq!(ring.quarantined_count(), 1);
        assert_eq!(ring.quarantined_loans(), 1);
        assert_eq!(ring.quarantined_bytes(), PAGE_BYTES);
        // Fail-closed refusal on every subsequent operation for slot 0.
        assert_eq!(ring.offer_slot(0), Err(SlabError::SlotQuarantined));
        assert_eq!(ring.begin_gpu_copy(0), Err(SlabError::SlotQuarantined));
        assert_eq!(ring.retire_gpu_copy(0, t0.seq_tag, true), Err(SlabError::SlotQuarantined));

        // 2. Healthy slot 1 still works, then fails IOMMU OP_RETURN_CLIENT with UNCERTAIN.
        let o1 = ring.offer_next_free().unwrap();
        assert_eq!(o1.slot_index, 1);
        ring.bind_offered_iova(
            1,
            o1.seq_tag,
            Loan { device_address: 0x300_1000, pages: 1 },
            DEVICE_WRITE,
        )
        .unwrap();
        let t1 = ring
            .begin_nvme_read(
                1,
                NvmeReadRequest {
                    seq_tag: o1.seq_tag,
                    cid: 43,
                    expected_phase: 0,
                    device_offset: 4096,
                    nvme_read_bytes: 4096,
                    payload_offset_in_slab: 0,
                    payload_len_bytes: 4096,
                    dst_gpu_va: 0x1_0000_0000,
                    tensor_offset: 4096,
                },
            )
            .unwrap();
        assert_eq!(
            ring.complete_nvme_read(
                1,
                NvmeCompletion {
                    seq_tag: t1.seq_tag,
                    observed_cid: 43,
                    observed_phase: 0,
                    cqe_status: 0,
                    bytes_transferred: 4096,
                    iommu_return_status: Err(UNCERTAIN),
                    gpu_src_bus_addr: None,
                },
            ),
            Err(SlabError::UncertainIommuFlush)
        );
        assert_eq!(ring.slot(1).unwrap().state, SlabState::Quarantined);
        assert_eq!(ring.next_free_slot(), Err(SlabError::SlotQuarantined));
    }

    #[test]
    fn quarantines_on_bad_gpu_fence_and_handles_valid_cqe_io_error() {
        let mut ring = DmaSlabRing::<2>::new(0x10_0000, PAGE_BYTES, Some(0x200_0000)).unwrap();

        // Valid CID + phase + IOMMU return, but non-zero CQE status: DMA stopped cleanly,
        // refuses GPU handoff, and returns slot 0 to Free.
        let o0 = ring.offer_slot(0).unwrap();
        ring.bind_offered_iova(
            0,
            o0.seq_tag,
            Loan { device_address: 0x300_0000, pages: 1 },
            DEVICE_WRITE,
        )
        .unwrap();
        let t0 = ring
            .begin_nvme_read(
                0,
                NvmeReadRequest {
                    seq_tag: o0.seq_tag,
                    cid: 1,
                    expected_phase: 1,
                    device_offset: 0,
                    nvme_read_bytes: 4096,
                    payload_offset_in_slab: 0,
                    payload_len_bytes: 4096,
                    dst_gpu_va: 0x1_0000_0000,
                    tensor_offset: 0,
                },
            )
            .unwrap();
        assert_eq!(
            ring.complete_nvme_read(
                0,
                NvmeCompletion {
                    seq_tag: t0.seq_tag,
                    observed_cid: 1,
                    observed_phase: 1,
                    cqe_status: 0x281,
                    bytes_transferred: 4096,
                    iommu_return_status: Ok(1),
                    gpu_src_bus_addr: None,
                },
            ),
            Err(SlabError::NvmeIoError(0x281))
        );
        assert_eq!(ring.slot(0).unwrap().state, SlabState::Free);
        assert_eq!(ring.ready_for_gpu_count(), 0);

        // Now complete NVMe on slot 0, begin GPU copy, and fail fence confirmation -> Quarantine.
        let o0_retry = ring.offer_slot(0).unwrap();
        assert!(o0_retry.seq_tag > o0.seq_tag);
        ring.bind_offered_iova(
            0,
            o0_retry.seq_tag,
            Loan { device_address: 0x300_0000, pages: 1 },
            DEVICE_WRITE,
        )
        .unwrap();
        let t0_retry = ring
            .begin_nvme_read(
                0,
                NvmeReadRequest {
                    seq_tag: o0_retry.seq_tag,
                    cid: 2,
                    expected_phase: 1,
                    device_offset: 0,
                    nvme_read_bytes: 4096,
                    payload_offset_in_slab: 0,
                    payload_len_bytes: 4096,
                    dst_gpu_va: 0x1_0000_0000,
                    tensor_offset: 0,
                },
            )
            .unwrap();
        ring.complete_nvme_read(
            0,
            NvmeCompletion {
                seq_tag: t0_retry.seq_tag,
                observed_cid: 2,
                observed_phase: 1,
                cqe_status: 0,
                bytes_transferred: 4096,
                iommu_return_status: Ok(1),
                gpu_src_bus_addr: None,
            },
        )
        .unwrap();
        let desc = ring.begin_gpu_copy(0).unwrap();
        assert_eq!(
            ring.retire_gpu_copy(0, desc.seq_tag, false),
            Err(SlabError::UncertainIommuFlush)
        );
        assert_eq!(ring.slot(0).unwrap().state, SlabState::Quarantined);
    }

    #[test]
    fn enforces_monotonic_seq_tags_withdraw_dynamic_gpu_bus_and_loan_table_limit() {
        // RegionView constructor validation.
        let bad_view = RegionView {
            region_id: 1,
            virtual_address: 0x40_0000,
            length: PAGE_BYTES, // too small for 2 slabs
            dma_address: Some(0x80_0000),
        };
        assert_eq!(
            DmaSlabRing::<2>::from_region_view(bad_view, PAGE_BYTES).err(),
            Some(SlabError::OutOfBounds)
        );
        let good_view = RegionView {
            region_id: 7,
            virtual_address: 0x40_0000,
            length: 2 * PAGE_BYTES,
            dma_address: None,
        };
        let mut ring = DmaSlabRing::<2>::from_region_view(good_view, PAGE_BYTES).unwrap();

        // Offer & withdraw increments seq_tag monotonically without reusing tag 1.
        let o0 = ring.offer_slot(0).unwrap();
        assert_eq!(o0.seq_tag, 1);
        ring.withdraw_offer(0, o0.seq_tag).unwrap();
        assert_eq!(ring.slot(0).unwrap().state, SlabState::Free);

        let o0_b = ring.offer_slot(0).unwrap();
        assert_eq!(o0_b.seq_tag, 2);
        ring.bind_offered_iova(
            0,
            o0_b.seq_tag,
            Loan { device_address: 0x100_0000, pages: 1 },
            DEVICE_WRITE,
        )
        .unwrap();
        // Once loan is bound, withdraw_offer must fail.
        assert_eq!(
            ring.withdraw_offer(0, o0_b.seq_tag),
            Err(SlabError::InvalidTransition)
        );

        let t0 = ring
            .begin_nvme_read(
                0,
                NvmeReadRequest {
                    seq_tag: o0_b.seq_tag,
                    cid: 7,
                    expected_phase: 1,
                    device_offset: 0,
                    nvme_read_bytes: 4096,
                    payload_offset_in_slab: 16,
                    payload_len_bytes: 512,
                    dst_gpu_va: 0x2_0000_0000,
                    tensor_offset: 128,
                },
            )
            .unwrap();
        // Supply dynamic GPU bus addr at NVMe completion; verify it clears upon retire.
        ring.complete_nvme_read(
            0,
            NvmeCompletion {
                seq_tag: t0.seq_tag,
                observed_cid: 7,
                observed_phase: 1,
                cqe_status: 0,
                bytes_transferred: 4096,
                iommu_return_status: Ok(1),
                gpu_src_bus_addr: Some(0x900_0000),
            },
        )
        .unwrap();
        let desc = ring.begin_gpu_copy(0).unwrap();
        assert_eq!(desc.src_bus_addr, 0x900_0000 + 16);
        assert_eq!(desc.dst_gpu_va, 0x2_0000_0000 + 128);
        assert_eq!(desc.len_bytes, 512);
        assert_eq!(desc.line_length_in(), 512);
        ring.retire_gpu_copy(0, desc.seq_tag, true).unwrap();
        assert_eq!(ring.slot(0).unwrap().gpu_bus_addr, 0);

        // Wrong observed phase quarantines slot 1.
        let o1 = ring.offer_slot(1).unwrap();
        ring.bind_offered_iova(
            1,
            o1.seq_tag,
            Loan { device_address: 0x100_1000, pages: 1 },
            DEVICE_WRITE,
        )
        .unwrap();
        let t1 = ring
            .begin_nvme_read(
                1,
                NvmeReadRequest {
                    seq_tag: o1.seq_tag,
                    cid: 8,
                    expected_phase: 0,
                    device_offset: 0,
                    nvme_read_bytes: 4096,
                    payload_offset_in_slab: 0,
                    payload_len_bytes: 4096,
                    dst_gpu_va: 0x2_0000_0000,
                    tensor_offset: 0,
                },
            )
            .unwrap();
        assert_eq!(
            ring.complete_nvme_read(
                1,
                NvmeCompletion {
                    seq_tag: t1.seq_tag,
                    observed_cid: 8,
                    observed_phase: 1, // mismatched phase
                    cqe_status: 0,
                    bytes_transferred: 4096,
                    iommu_return_status: Ok(1),
                    gpu_src_bus_addr: None,
                },
            ),
            Err(SlabError::CompletionMismatch)
        );
        assert_eq!(ring.slot(1).unwrap().state, SlabState::Quarantined);

        // MAX_LOANS ceiling check on a 64-slot ring.
        let mut max_ring = DmaSlabRing::<64>::new(0x1000_0000, PAGE_BYTES, None).unwrap();
        for i in 0..64 {
            let off = max_ring.offer_slot(i).unwrap();
            max_ring
                .bind_offered_iova(
                    i,
                    off.seq_tag,
                    Loan {
                        device_address: 0x2000_0000 + (i as u64) * PAGE_BYTES,
                        pages: 1,
                    },
                    DEVICE_WRITE,
                )
                .unwrap();
            let t = max_ring
                .begin_nvme_read(
                    i,
                    NvmeReadRequest {
                        seq_tag: off.seq_tag,
                        cid: i as u16,
                        expected_phase: 1,
                        device_offset: 0,
                        nvme_read_bytes: PAGE_BYTES,
                        payload_offset_in_slab: 0,
                        payload_len_bytes: PAGE_BYTES,
                        dst_gpu_va: 0x3_0000_0000,
                        tensor_offset: (i as u64) * PAGE_BYTES,
                    },
                )
                .unwrap();
            if i == 0 {
                // Quarantine slot 0; its leaked loan counts permanently against MAX_LOANS.
                let _ = max_ring.complete_nvme_read(
                    0,
                    NvmeCompletion {
                        seq_tag: t.seq_tag,
                        observed_cid: 0,
                        observed_phase: 1,
                        cqe_status: 0,
                        bytes_transferred: PAGE_BYTES,
                        iommu_return_status: Err(UNCERTAIN),
                        gpu_src_bus_addr: None,
                    },
                );
            } else {
                max_ring
                    .complete_nvme_read(
                        i,
                        NvmeCompletion {
                            seq_tag: t.seq_tag,
                            observed_cid: i as u16,
                            observed_phase: 1,
                            cqe_status: 0,
                            bytes_transferred: PAGE_BYTES,
                            iommu_return_status: Ok(1),
                            gpu_src_bus_addr: Some(0x3000_0000 + (i as u64) * PAGE_BYTES),
                        },
                    )
                    .unwrap();
                let d = max_ring.begin_gpu_copy(i).unwrap();
                max_ring.retire_gpu_copy(i, d.seq_tag, true).unwrap();
            }
        }
        // Re-offer 63 healthy slots: 63 active + 1 quarantined == MAX_LOANS (64).
        assert_eq!(max_ring.quarantined_loans(), 1);
        assert_eq!(max_ring.active_loans(), 0);
        for i in 1..64 {
            let off = max_ring.offer_slot(i).unwrap();
            max_ring
                .bind_offered_iova(
                    i,
                    off.seq_tag,
                    Loan {
                        device_address: 0x4000_0000 + (i as u64) * PAGE_BYTES,
                        pages: 1,
                    },
                    DEVICE_WRITE,
                )
                .unwrap();
        }
        assert_eq!(max_ring.active_loans(), 63);
        assert_eq!(max_ring.active_loans() + max_ring.quarantined_loans(), MAX_LOANS);
    }
}
