// SPDX-License-Identifier: GPL-3.0-only
//! Zero-bounce `DmaSlabRing` read handoff adapter for `sexdrive`.
//!
//! Pure `#![no_std]`, zero `alloc`. Coordinates `sex_pdx::dma_slab::DmaSlabRing`
//! state transitions, caller capability checks on `SLOT_BLOCK_BUFFER`, `OP_OFFER` /
//! `OP_LEND_CLIENT` / `BLOCK_READ_DEVICE` alignment rules, strict NVMe CQE +
//! IOMMU custody (`DmaTransfer`-equivalent fail-closed quarantine), and
//! `GpuCopyReadyToken` emission without touching `sexdrive`'s bounce buffers.

#![allow(dead_code)]

use sex_pdx::dma_lend::{self, DEVICE_WRITE, Loan, UNCERTAIN};
pub use sex_pdx::dma_slab::{
    DmaSlabRing, GpuCopyDescriptor, GPU_COPY_ENGINE_CLASS, NVME_SECTOR_BYTES, NvmeCompletion,
    NvmeReadRequest, NvmeReadTicket, SlabError, SlabOffer, SlabSlot, SlabState,
};
use sex_pdx::memory_region::{
    PAGE_BYTES as REGION_PAGE_BYTES, PHYSICAL_END, QUERY_VIEW, READ, RegionView, USER_VA_END,
};
use sex_pdx::{
    BLOCK_ERR_BAD_LEN, BLOCK_ERR_NO_DEVICE, MemoryRegionInfo, SLOT_BLOCK_BUFFER,
};

/// Canonical 4 KiB SexOS page / slab alignment unit.
pub const PAGE_BYTES: u64 = REGION_PAGE_BYTES;
/// Largest single direct device read bounded by SexFS (`32 MiB`).
pub const DEVICE_RUN: u64 = sex_pdx::fs::DEVICE_RUN;
/// Dedicated slab-ring direct read opcode (dispatched alongside `BLOCK_READ_DEVICE`).
pub const BLOCK_SLAB_READ: u64 = 11;
/// High-bit tag allowing `BLOCK_READ_DEVICE` requests to request slab-ring handoff
/// without colliding with valid 47-bit user VAs or 52-bit IOMMU device addresses.
pub const SLAB_TAG_FLAG: u64 = 1u64 << 63;
/// Mask extracting the 4 KiB-aligned target address from a tagged or untagged `arg2`.
pub const SLAB_ADDR_MASK: u64 = !SLAB_TAG_FLAG;

/// Returns `true` if `raw_target` carries the explicit `SLAB_TAG_FLAG` marker.
#[inline]
pub const fn is_slab_tagged(raw_target: u64) -> bool {
    (raw_target & SLAB_TAG_FLAG) != 0
}

/// Strips `SLAB_TAG_FLAG` from `raw_target`, returning the underlying target address.
#[inline]
pub const fn strip_slab_tag(raw_target: u64) -> u64 {
    raw_target & SLAB_ADDR_MASK
}

/// Decodes `(is_slab_tagged, target_address)` from a raw PDX `arg2` word.
#[inline]
pub const fn decode_slab_target(raw_target: u64) -> (bool, u64) {
    (is_slab_tagged(raw_target), strip_slab_tag(raw_target))
}

/// Pure capability provenance check matching `sexdrive::block_buffer_view` semantics:
/// the caller must be the non-zero authenticated peer of `SLOT_BLOCK_BUFFER` with a
/// valid mapped region view.
pub fn validate_caller_capability(
    caller_pd: u32,
    info: Option<MemoryRegionInfo>,
    view: Option<RegionView>,
) -> Result<RegionView, u64> {
    if caller_pd == 0 {
        return Err(BLOCK_ERR_NO_DEVICE);
    }
    let Some(info) = info else {
        return Err(BLOCK_ERR_NO_DEVICE);
    };
    if info.region_id == 0 || info.peer_pd != Some(caller_pd) {
        return Err(BLOCK_ERR_NO_DEVICE);
    }
    let Some(view) = view else {
        return Err(BLOCK_ERR_NO_DEVICE);
    };
    if view.region_id == 0
        || view.virtual_address == 0
        || view.virtual_address == u64::MAX
        || view.length < PAGE_BYTES
    {
        return Err(BLOCK_ERR_NO_DEVICE);
    }
    Ok(view)
}

/// Validates live SexOS capability provenance on `SLOT_BLOCK_BUFFER` for `caller_pd`.
pub fn validate_caller_block_cap(caller_pd: u32) -> Result<RegionView, u64> {
    let info = sex_pdx::memory_region_info(SLOT_BLOCK_BUFFER).ok();
    let view = sex_pdx::memory_region_view(
        SLOT_BLOCK_BUFFER,
        0,
        PAGE_BYTES,
        QUERY_VIEW | READ,
    )
    .ok();
    validate_caller_capability(caller_pd, info, view)
}

/// Validates `BLOCK_READ_DEVICE` / `BLOCK_SLAB_READ` geometry:
/// - non-zero 4 KiB page-aligned `slab_target` (`<= PHYSICAL_END`)
/// - non-zero 512 B LBA-sector-aligned `size` bounded by `DEVICE_RUN`
/// - 512 B LBA-sector-aligned `offset` with no arithmetic overflow
pub const fn validate_slab_read_geometry(
    offset: u64,
    size: u64,
    slab_target: u64,
) -> Result<(), u64> {
    if slab_target == 0
        || slab_target % PAGE_BYTES != 0
        || slab_target > PHYSICAL_END
        || size == 0
        || size > DEVICE_RUN
        || size % NVME_SECTOR_BYTES != 0
        || offset % NVME_SECTOR_BYTES != 0
    {
        return Err(BLOCK_ERR_BAD_LEN);
    }
    if offset.checked_add(size).is_none() {
        return Err(BLOCK_ERR_BAD_LEN);
    }
    match slab_target.checked_add(size) {
        Some(end) if end <= PHYSICAL_END => Ok(()),
        _ => Err(BLOCK_ERR_BAD_LEN),
    }
}

/// Validates `OP_OFFER` client VA/length and `OP_LEND_CLIENT` `Loan` invariants.
pub const fn validate_offer_and_lend_args(
    client_va: u64,
    bytes: u64,
    loan: Loan,
) -> Result<(), SlabError> {
    if bytes == 0 {
        return Err(SlabError::ZeroLength);
    }
    if client_va == 0 || client_va % PAGE_BYTES != 0 {
        return Err(SlabError::UnalignedAddress);
    }
    if bytes % PAGE_BYTES != 0 {
        return Err(SlabError::UnalignedLength);
    }
    if bytes > DEVICE_RUN {
        return Err(SlabError::OutOfBounds);
    }
    match client_va.checked_add(bytes) {
        Some(end) if end <= USER_VA_END => {}
        _ => return Err(SlabError::OutOfBounds),
    }
    if loan.device_address == 0 || loan.device_address % PAGE_BYTES != 0 {
        return Err(SlabError::UnalignedAddress);
    }
    if loan.pages != bytes / PAGE_BYTES {
        return Err(SlabError::OutOfBounds);
    }
    match loan.device_address.checked_add(bytes) {
        Some(end) if end <= PHYSICAL_END => Ok(()),
        _ => Err(SlabError::OutOfBounds),
    }
}

/// Token emitted once an NVMe direct read completes with matching `(cid, phase, bytes)`
/// and confirmed IOMMU return, certifying zero-bounce GPU `0xC7B5` consumption.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuCopyReadyToken {
    pub slot_index: usize,
    pub bus_addr: u64,
    pub len_bytes: u64,
    pub seq_tag: u64,
    pub dst_gpu_va: u64,
    pub tensor_offset: u64,
    pub engine_class: u32,
}

impl GpuCopyReadyToken {
    /// Returns the target GPU VRAM virtual address (`dst_gpu_va + tensor_offset`).
    #[inline]
    pub const fn gpu_dst_va(&self) -> Option<u64> {
        self.dst_gpu_va.checked_add(self.tensor_offset)
    }

    /// Returns `len_bytes` encoded for Ampere Copy Engine (`0xC7B5`) `LINE_LENGTH_IN`.
    #[inline]
    pub const fn line_length_in(&self) -> u32 {
        self.len_bytes as u32
    }
}

/// Parameters required to arm an offered/lent slab slot for a direct NVMe read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlabReadSpec {
    pub caller_pd: u32,
    pub device_offset: u64,
    pub nvme_read_bytes: u64,
    pub payload_offset_in_slab: u64,
    pub payload_len_bytes: u64,
    pub dst_gpu_va: u64,
    pub tensor_offset: u64,
    pub cid: u16,
    pub expected_phase: u32,
}

/// Maps `SYS_DMA` syscall errors into [`SlabError`].
#[inline]
const fn map_dma_err(code: u64) -> SlabError {
    if code == dma_lend::EXHAUSTED {
        SlabError::WindowExhausted
    } else if code == UNCERTAIN {
        SlabError::UncertainIommuFlush
    } else {
        SlabError::InvalidTransition
    }
}

/// Maps [`SlabError`] to the public SexDrive block protocol reply code.
#[inline]
pub const fn slab_error_to_block_status(err: SlabError) -> u64 {
    match err {
        SlabError::ZeroLength
        | SlabError::UnalignedAddress
        | SlabError::UnalignedLength
        | SlabError::OutOfBounds
        | SlabError::AddressOverflow
        | SlabError::ChunkTooLargeForCopyEngine => BLOCK_ERR_BAD_LEN,
        _ => BLOCK_ERR_NO_DEVICE,
    }
}

/// Zero-bounce adapter coordinating [`DmaSlabRing`] custody across `OP_OFFER`,
/// `OP_LEND_CLIENT`, NVMe submission/CQE verification, `OP_RETURN_CLIENT`, and
/// `GpuCopyReadyToken` emission.
pub struct SlabReadHandoff<const N: usize> {
    ring: DmaSlabRing<N>,
    slot_loans: [Option<Loan>; N],
    direct_dma_bytes: u64,
    bounce_bytes: u64,
    quarantine_events: u64,
}

impl<const N: usize> SlabReadHandoff<N> {
    /// Creates a new zero-bounce slab handoff coordinator over `N` contiguous 4 KiB-aligned slabs.
    pub fn new(
        base_host_va: u64,
        slab_bytes: u64,
        base_gpu_bus_addr: Option<u64>,
    ) -> Result<Self, SlabError> {
        let ring = DmaSlabRing::new(base_host_va, slab_bytes, base_gpu_bus_addr)?;
        Ok(Self {
            ring,
            slot_loans: [None; N],
            direct_dma_bytes: 0,
            bounce_bytes: 0,
            quarantine_events: 0,
        })
    }

    /// Creates a coordinator over an authorized [`RegionView`].
    pub fn from_region_view(view: RegionView, slab_bytes: u64) -> Result<Self, SlabError> {
        let ring = DmaSlabRing::from_region_view(view, slab_bytes)?;
        Ok(Self {
            ring,
            slot_loans: [None; N],
            direct_dma_bytes: 0,
            bounce_bytes: 0,
            quarantine_events: 0,
        })
    }

    /// Creates a coordinator over `N` disjoint 4 KiB-aligned slab addresses.
    pub fn from_disjoint_slabs(
        host_vas: [u64; N],
        slab_bytes: u64,
        gpu_bus_addrs: Option<[u64; N]>,
    ) -> Result<Self, SlabError> {
        let ring = DmaSlabRing::from_disjoint_slabs(host_vas, slab_bytes, gpu_bus_addrs)?;
        Ok(Self {
            ring,
            slot_loans: [None; N],
            direct_dma_bytes: 0,
            bounce_bytes: 0,
            quarantine_events: 0,
        })
    }

    #[inline]
    pub const fn ring(&self) -> &DmaSlabRing<N> {
        &self.ring
    }

    #[inline]
    pub fn slot(&self, slot_index: usize) -> Result<&SlabSlot, SlabError> {
        self.ring.slot(slot_index)
    }

    #[inline]
    pub const fn direct_dma_bytes(&self) -> u64 {
        self.direct_dma_bytes
    }

    /// Always `0`: `SlabReadHandoff` never routes payload bytes through bounce buffers.
    #[inline]
    pub const fn bounce_bytes(&self) -> u64 {
        self.bounce_bytes
    }

    #[inline]
    pub const fn quarantine_events(&self) -> u64 {
        self.quarantine_events
    }

    /// Transitions the next `Free` slab slot into `Offered` (`OP_OFFER` custody).
    pub fn offer_next_free(&mut self) -> Result<SlabOffer, SlabError> {
        self.ring.offer_next_free()
    }

    /// Withdraws an `Offered` slot before any IOMMU loan was bound.
    pub fn withdraw_offer(&mut self, slot_index: usize, seq_tag: u64) -> Result<(), SlabError> {
        self.ring.withdraw_offer(slot_index, seq_tag)
    }

    /// Validates and binds a pre-acquired `OP_LEND_CLIENT` / `OP_LEND` `Loan` onto an
    /// `Offered` slab slot.
    pub fn bind_client_loan(
        &mut self,
        slot_index: usize,
        seq_tag: u64,
        loan: Loan,
    ) -> Result<(), SlabError> {
        let offer_va = self.ring.slot(slot_index)?.host_va;
        let slab_bytes = self.ring.slab_bytes();
        validate_offer_and_lend_args(offer_va, slab_bytes, loan)?;
        self.ring
            .bind_offered_iova(slot_index, seq_tag, loan, DEVICE_WRITE)?;
        self.slot_loans[slot_index] = Some(loan);
        Ok(())
    }

    /// Executes `SYS_DMA OP_LEND_CLIENT` on `SLOT_BLOCK_BUFFER` for an offered slab and
    /// binds the resulting IOMMU `Loan` (withdrawing the offer cleanly on failure).
    pub fn lend_client_and_bind(
        &mut self,
        caller_pd: u32,
        offer: SlabOffer,
    ) -> Result<Loan, SlabError> {
        if caller_pd == 0 {
            let _ = self.ring.withdraw_offer(offer.slot_index, offer.seq_tag);
            return Err(SlabError::InvalidTransition);
        }
        let loan = match dma_lend::lend_client(
            SLOT_BLOCK_BUFFER,
            caller_pd,
            offer.host_va,
            offer.bytes,
        ) {
            Ok(loan) => loan,
            Err(code) => {
                let _ = self.ring.withdraw_offer(offer.slot_index, offer.seq_tag);
                return Err(map_dma_err(code));
            }
        };
        if let Err(err) = self.bind_client_loan(offer.slot_index, offer.seq_tag, loan) {
            let _ = dma_lend::give_back_client(SLOT_BLOCK_BUFFER, loan.device_address);
            let _ = self.ring.withdraw_offer(offer.slot_index, offer.seq_tag);
            return Err(err);
        }
        Ok(loan)
    }

    /// Validates caller capability provenance (`SLOT_BLOCK_BUFFER`) + sector/page
    /// geometry and arms the slab slot into `SlabState::NvmeInFlight`.
    pub fn prepare_nvme_read(
        &mut self,
        slot_index: usize,
        seq_tag: u64,
        spec: SlabReadSpec,
        cap_info: Option<MemoryRegionInfo>,
        cap_view: Option<RegionView>,
    ) -> Result<NvmeReadTicket, SlabError> {
        if validate_caller_capability(spec.caller_pd, cap_info, cap_view).is_err() {
            return Err(SlabError::InvalidTransition);
        }
        let slot_iova = self.ring.slot(slot_index)?.nvme_iova;
        if validate_slab_read_geometry(spec.device_offset, spec.nvme_read_bytes, slot_iova)
            .is_err()
        {
            return Err(SlabError::UnalignedLength);
        }
        self.ring.begin_nvme_read(
            slot_index,
            NvmeReadRequest {
                seq_tag,
                cid: spec.cid,
                expected_phase: spec.expected_phase,
                device_offset: spec.device_offset,
                nvme_read_bytes: spec.nvme_read_bytes,
                payload_offset_in_slab: spec.payload_offset_in_slab,
                payload_len_bytes: spec.payload_len_bytes,
                dst_gpu_va: spec.dst_gpu_va,
                tensor_offset: spec.tensor_offset,
            },
        )
    }

    /// Validates alignment/bounds without re-querying capability syscalls (for callers
    /// that already verified `SLOT_BLOCK_BUFFER` capability at request ingress).
    pub fn prepare_nvme_read_checked(
        &mut self,
        slot_index: usize,
        seq_tag: u64,
        spec: SlabReadSpec,
    ) -> Result<NvmeReadTicket, SlabError> {
        if spec.caller_pd == 0 {
            return Err(SlabError::InvalidTransition);
        }
        let slot_iova = self.ring.slot(slot_index)?.nvme_iova;
        if validate_slab_read_geometry(spec.device_offset, spec.nvme_read_bytes, slot_iova)
            .is_err()
        {
            return Err(SlabError::UnalignedLength);
        }
        self.ring.begin_nvme_read(
            slot_index,
            NvmeReadRequest {
                seq_tag,
                cid: spec.cid,
                expected_phase: spec.expected_phase,
                device_offset: spec.device_offset,
                nvme_read_bytes: spec.nvme_read_bytes,
                payload_offset_in_slab: spec.payload_offset_in_slab,
                payload_len_bytes: spec.payload_len_bytes,
                dst_gpu_va: spec.dst_gpu_va,
                tensor_offset: spec.tensor_offset,
            },
        )
    }

    /// Validates NVMe CQE `(seq_tag, cid, phase, bytes_transferred)` and IOMMU return
    /// outcome with fail-closed quarantine on any mismatch or uncertain flush, emitting
    /// a [`GpuCopyReadyToken`] on success (`0` bounce bytes copied).
    pub fn complete_nvme_read_with_iommu(
        &mut self,
        slot_index: usize,
        seq_tag: u64,
        observed_cid: u16,
        observed_phase: u32,
        cqe_status: u32,
        bytes_transferred: u64,
        iommu_return_status: Result<u64, u64>,
        gpu_src_bus_addr: Option<u64>,
    ) -> Result<GpuCopyReadyToken, SlabError> {
        let res = self.ring.complete_nvme_read(
            slot_index,
            NvmeCompletion {
                seq_tag,
                observed_cid,
                observed_phase,
                cqe_status,
                bytes_transferred,
                iommu_return_status,
                gpu_src_bus_addr,
            },
        );
        if let Err(err) = res {
            if let Ok(slot) = self.ring.slot(slot_index) {
                match slot.state {
                    SlabState::Quarantined => {
                        self.quarantine_events = self.quarantine_events.saturating_add(1);
                    }
                    SlabState::Free => {
                        self.slot_loans[slot_index] = None;
                    }
                    _ => {}
                }
            }
            return Err(err);
        }

        self.slot_loans[slot_index] = None;
        let slot = self.ring.slot(slot_index)?;
        if slot.gpu_bus_addr == 0 || slot.gpu_bus_addr % PAGE_BYTES != 0 {
            self.quarantine_uncertain(slot_index);
            return Err(SlabError::UnalignedAddress);
        }
        let Some(bus_addr) = slot.gpu_bus_addr.checked_add(slot.payload_offset_in_slab) else {
            self.quarantine_uncertain(slot_index);
            return Err(SlabError::AddressOverflow);
        };
        if bus_addr.checked_add(slot.payload_len_bytes).is_none() {
            self.quarantine_uncertain(slot_index);
            return Err(SlabError::AddressOverflow);
        }

        self.direct_dma_bytes = self.direct_dma_bytes.saturating_add(bytes_transferred);
        Ok(GpuCopyReadyToken {
            slot_index,
            bus_addr,
            len_bytes: slot.payload_len_bytes,
            seq_tag: slot.seq_tag,
            dst_gpu_va: slot.dst_gpu_va,
            tensor_offset: slot.tensor_offset,
            engine_class: GPU_COPY_ENGINE_CLASS,
        })
    }

    /// Calls `SYS_DMA OP_RETURN_CLIENT` for `slot_index` and completes the NVMe read
    /// fail-closed. Missing active loan or `UNCERTAIN` flush quarantines the slot.
    pub fn complete_nvme_read_and_return_client(
        &mut self,
        slot_index: usize,
        seq_tag: u64,
        observed_cid: u16,
        observed_phase: u32,
        cqe_status: u32,
        bytes_transferred: u64,
        gpu_src_bus_addr: Option<u64>,
    ) -> Result<GpuCopyReadyToken, SlabError> {
        let iommu_return_status = match self.slot_loans.get(slot_index).copied().flatten() {
            Some(loan) => dma_lend::give_back_client(SLOT_BLOCK_BUFFER, loan.device_address),
            None => Err(UNCERTAIN),
        };
        self.complete_nvme_read_with_iommu(
            slot_index,
            seq_tag,
            observed_cid,
            observed_phase,
            cqe_status,
            bytes_transferred,
            iommu_return_status,
            gpu_src_bus_addr,
        )
    }

    /// Transitions the lowest-`seq_tag` `ReadyForGpu` slot to `GpuCopyInFlight`.
    pub fn begin_next_gpu_copy(&mut self) -> Result<GpuCopyDescriptor, SlabError> {
        self.ring.begin_next_gpu_copy()
    }

    /// Transitions a specific `ReadyForGpu` slot to `GpuCopyInFlight`.
    pub fn begin_gpu_copy(&mut self, slot_index: usize) -> Result<GpuCopyDescriptor, SlabError> {
        self.ring.begin_gpu_copy(slot_index)
    }

    /// Retires a `GpuCopyInFlight` slot back to `Free` once the `0xC7B5` fence confirms.
    pub fn retire_gpu_copy(
        &mut self,
        slot_index: usize,
        observed_seq_tag: u64,
        fence_confirmed: bool,
    ) -> Result<(), SlabError> {
        let res = self
            .ring
            .retire_gpu_copy(slot_index, observed_seq_tag, fence_confirmed);
        if res.is_err()
            && self
                .ring
                .slot(slot_index)
                .is_ok_and(|s| s.state == SlabState::Quarantined)
        {
            self.quarantine_events = self.quarantine_events.saturating_add(1);
        }
        res
    }

    /// Fail-closed quarantine of `slot_index` on uncertain CQE, timeout, or drop.
    pub fn quarantine_uncertain(&mut self, slot_index: usize) {
        if self.ring.quarantine_slot(slot_index).is_ok() {
            self.quarantine_events = self.quarantine_events.saturating_add(1);
        }
    }
}

/// RAII custody guard mirroring `apps/sexdrive/src/dma_transfer.rs` for an armed
/// [`SlabReadHandoff`] slot: dropping after doorbell submission without validated
/// completion permanently quarantines the slot and triggers `on_uncertain`.
pub struct SlabSubmissionGuard<'a, const N: usize> {
    handoff: &'a mut SlabReadHandoff<N>,
    slot_index: usize,
    seq_tag: u64,
    submitted: bool,
    finished: bool,
    on_uncertain: fn(),
}

impl<'a, const N: usize> SlabSubmissionGuard<'a, N> {
    /// Wraps an already armed `NvmeInFlight` ticket with strict submission custody.
    pub fn arm(
        handoff: &'a mut SlabReadHandoff<N>,
        ticket: NvmeReadTicket,
        on_uncertain: fn(),
    ) -> Self {
        Self {
            handoff,
            slot_index: ticket.slot_index,
            seq_tag: ticket.seq_tag,
            submitted: false,
            finished: false,
            on_uncertain,
        }
    }

    /// Must be called immediately before writing the NVMe submission queue doorbell.
    #[inline]
    pub fn mark_submitted(&mut self) {
        self.submitted = true;
    }

    /// Completes the guarded NVMe transfer against an explicit IOMMU return outcome,
    /// quarantining the slot on mismatch or `UNCERTAIN` flush.
    pub fn complete_with_iommu(
        mut self,
        observed_cid: u16,
        observed_phase: u32,
        cqe_status: u32,
        bytes_transferred: u64,
        iommu_return_status: Result<u64, u64>,
        gpu_src_bus_addr: Option<u64>,
    ) -> Result<GpuCopyReadyToken, SlabError> {
        let res = self.handoff.complete_nvme_read_with_iommu(
            self.slot_index,
            self.seq_tag,
            observed_cid,
            observed_phase,
            cqe_status,
            bytes_transferred,
            iommu_return_status,
            gpu_src_bus_addr,
        );
        self.finished = true;
        if res.is_err()
            && self
                .handoff
                .slot(self.slot_index)
                .is_ok_and(|s| s.state == SlabState::Quarantined)
        {
            (self.on_uncertain)();
        }
        res
    }
}

impl<const N: usize> Drop for SlabSubmissionGuard<'_, N> {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        self.handoff.quarantine_uncertain(self.slot_index);
        if self.submitted {
            (self.on_uncertain)();
        }
    }
}
