// SPDX-License-Identifier: GPL-3.0-only
//! CPU / NVMe-side zero-bounce GGUF header parser, block-aligned chunk planner,
//! and 4 KiB-aligned slab-ring streamer for Vegavis / Zebra.
//!
//! Boundary with Satin VRAM (`#1554` / `zebra-satin` / `sex-satin`):
//! - This module stays strictly **CPU / NVMe-side**: it parses GGUF v2/v3 headers
//!   without loading tensor blobs into CPU RAM, plans page-aligned and
//!   quantization-block-safe chunk transfers (`F32`, `F16`, `Q4_0`, `Q8_0`, `Q4_K`),
//!   and drives a bounded 4 KiB-aligned DMA slab ring (`DmaSlabRing`,
//!   `FileDmaReader`, `GgufDmaStreamer`, `GgufDirectMatvecEngine`).
//! - Transfers bound for GPU VRAM cross the narrow [`GpuCopySink`] boundary using
//!   [`GpuCopyDescriptor`] (`src_bus_addr`, `dst_gpu_va`, `len_bytes`, `tensor_offset`,
//!   `seq_tag`), targeting allocations owned by Satin's VRAM heap rather than
//!   managing GPU virtual addresses, GMMU mappings, or `0xC7B5` rings here.

use std::collections::VecDeque;
use std::fmt;
use std::io::{Read, Seek, SeekFrom};

use crate::gguf_loader::{GgmlType, GgufError, GgufFile, GgufTensorInfo};
use crate::quant_matmul::{
    self, BlockQ4_0, BlockQ4_K, BlockQ8_0, Q4_0_BLOCK_BYTES, Q4_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES,
};

/// SexOS virtual/IOMMU page size (4 KiB).
pub const PAGE_BYTES: u64 = 4096;
/// NVMe logical sector alignment (`BLOCK_SECTOR_SIZE`).
pub const NVME_SECTOR_BYTES: u64 = 512;
/// Ampere Copy Engine hardware class (`AMPERE_DMA_COPY_B`).
pub const GPU_COPY_ENGINE_CLASS: u32 = 0xC7B5;
/// Maximum single linear copy chunk on `0xC7B5` (`LINE_LENGTH_IN` fits in `u32`).
pub const MAX_GPU_COPY_CHUNK_BYTES: u64 = 256 * 1024 * 1024;

pub const MAX_IOMMU_LOANS: usize = 64;
pub const IOMMU_WINDOW_BYTES: u64 = 128 * 1024 * 1024;

/// Encoded byte size of one quantization element/block for supported GGUF tensor types.
pub fn quant_block_bytes(ty: GgmlType) -> Result<usize, GgufStreamError> {
    match ty {
        GgmlType::F32 => Ok(4),
        GgmlType::F16 => Ok(2),
        GgmlType::Q4_0 => Ok(Q4_0_BLOCK_BYTES),
        GgmlType::Q8_0 => Ok(Q8_0_BLOCK_BYTES),
        GgmlType::Q4_K => Ok(Q4_K_BLOCK_BYTES),
        GgmlType::Q6_K => Err(GgufStreamError::UnsupportedQuantType(ty)),
    }
}

/// Lifecycle state of one slab slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlabState {
    Free,
    Offered,
    NvmeInFlight,
    ReadyForGpu,
    GpuCopyInFlight,
    Quarantined,
}

/// Errors produced by slab-ring state checks, GGUF planning, or DMA streaming.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GgufStreamError {
    Gguf(GgufError),
    UnsupportedQuantType(GgmlType),
    InvalidSlabSize(u64),
    InvalidRingCapacity(usize),
    UnalignedAddress(u64),
    UnalignedOffset(u64),
    OutOfBounds,
    Overflow,
    SlabTooSmallForAlignedBlock {
        slab_bytes: u64,
        head_skip: u64,
        block_bytes: usize,
    },
    InvalidStateTransition,
    SlotQuarantined(usize),
    NoFreeSlot,
    NoReadySlot,
    LoanTableFull,
    WindowExhausted,
    SequenceMismatch {
        expected: u64,
        observed: u64,
    },
    CompletionMismatch,
    UncertainIommuFlush,
    NvmeIoError(u32),
    ZeroLength,
    Io(String),
    PipelineStalled,
}

impl From<GgufError> for GgufStreamError {
    fn from(err: GgufError) -> Self {
        Self::Gguf(err)
    }
}

impl fmt::Display for GgufStreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gguf(e) => write!(f, "GGUF error: {e}"),
            Self::UnsupportedQuantType(t) => write!(f, "unsupported GGML quant type: {t:?}"),
            Self::InvalidSlabSize(s) => write!(f, "invalid DMA slab size: {s}"),
            Self::InvalidRingCapacity(n) => write!(f, "invalid DMA ring slot count: {n}"),
            Self::UnalignedAddress(a) => write!(f, "unaligned DMA address: {a:#x}"),
            Self::UnalignedOffset(o) => write!(f, "unaligned offset: {o:#x}"),
            Self::OutOfBounds => write!(f, "DMA range out of bounds"),
            Self::Overflow => write!(f, "arithmetic overflow in DMA stream"),
            Self::SlabTooSmallForAlignedBlock {
                slab_bytes,
                head_skip,
                block_bytes,
            } => write!(
                f,
                "slab_bytes={slab_bytes} minus head_skip={head_skip} cannot fit one {block_bytes}B block"
            ),
            Self::InvalidStateTransition => write!(f, "invalid DMA slab state transition"),
            Self::SlotQuarantined(idx) => write!(f, "DMA slab slot {idx} is quarantined"),
            Self::NoFreeSlot => write!(f, "no free DMA slab slot available"),
            Self::NoReadySlot => write!(f, "no ReadyForGpu DMA slab slot available"),
            Self::LoanTableFull => write!(f, "IOMMU loan table exhausted (MAX_LOANS=64)"),
            Self::WindowExhausted => write!(f, "IOMMU 128 MiB window exhausted"),
            Self::SequenceMismatch { expected, observed } => {
                write!(f, "DMA seq_tag mismatch: expected {expected}, got {observed}")
            }
            Self::CompletionMismatch => write!(f, "NVMe/GPU completion identity mismatch"),
            Self::UncertainIommuFlush => write!(f, "uncertain IOMMU flush; slot quarantined"),
            Self::NvmeIoError(code) => write!(f, "NVMe CQE I/O error status={code:#x}"),
            Self::ZeroLength => write!(f, "zero-length DMA transfer is invalid"),
            Self::Io(msg) => write!(f, "backing I/O error: {msg}"),
            Self::PipelineStalled => write!(f, "DMA pipeline stalled with no forward progress"),
        }
    }
}

impl std::error::Error for GgufStreamError {}

/// Alignment granularity used for NVMe DMA reads into 4 KiB-aligned slabs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NvmeReadAlignment {
    /// Align every NVMe read offset and length to 4 KiB pages (`4096`).
    Page4096,
    /// Align NVMe read offset and length to 512-byte LBAs (`sexdrive` `BLOCK_READ_DEVICE`).
    Sector512,
}

impl NvmeReadAlignment {
    pub const fn bytes(self) -> u64 {
        match self {
            Self::Page4096 => PAGE_BYTES,
            Self::Sector512 => NVME_SECTOR_BYTES,
        }
    }
}

/// Controls whether quantization blocks may ever span two adjacent ring slabs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockBoundaryPolicy {
    /// Every chunk must contain an exact integer number of complete quantization blocks.
    StrictWholeBlocks,
    /// Allows spanning a single quantization block across consecutive slabs when a single-page
    /// slab leaves fewer than `block_bytes` after `slab_payload_offset`, tracking exact offsets.
    #[cfg(test)]
    ContiguousSlabReassembly,
}

/// Metadata emitted for `OP_OFFER` (`SYS_DMA = 90`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlabOffer {
    pub slot_index: usize,
    pub host_va: u64,
    pub bytes: u64,
    pub pages: u64,
    pub seq_tag: u64,
}

/// Request to arm an NVMe direct read into an offered slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvmeReadRequest {
    pub seq_tag: u64,
    pub cid: u16,
    pub expected_phase: u32,
    pub device_offset: u64,
    pub nvme_read_bytes: u64,
    pub payload_offset_in_slab: u64,
    pub payload_len_bytes: u64,
    pub dst_gpu_va: u64,
    pub tensor_offset: u64,
}

/// Armed NVMe read command referencing the lent IOMMU `iova_addr`.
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

/// NVMe completion event returned by [`NvmeDmaSource::poll_cqe`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvmeCqeEvent {
    pub slot_index: usize,
    pub seq_tag: u64,
    pub observed_cid: u16,
    pub observed_phase: u32,
    pub cqe_status: u32,
    pub bytes_transferred: u64,
}

/// GPU copy engine boundary handoff descriptor targeting Satin's VRAM heap (`0xC7B5` linear copy).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuCopyDescriptor {
    pub slot_index: usize,
    pub engine_class: u32,
    pub src_bus_addr: u64,
    pub dst_gpu_va: u64,
    pub len_bytes: u64,
    pub tensor_offset: u64,
    pub seq_tag: u64,
}

/// GPU copy semaphore/fence completion event returned by [`GpuCopySink::poll_fence`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuFenceEvent {
    pub slot_index: usize,
    pub seq_tag: u64,
    pub confirmed: bool,
}

/// Adapter trait for double-buffered DMA slab rings consumed by [`GgufDmaStreamer`].
pub trait DmaSlabRingAdapter {
    fn capacity(&self) -> usize;
    fn free_count(&self) -> usize;
    fn nvme_in_flight_count(&self) -> usize;
    fn ready_for_gpu_count(&self) -> usize;
    fn gpu_copy_in_flight_count(&self) -> usize;
    fn quarantined_count(&self) -> usize;
    fn offer_next_free(&mut self) -> Result<SlabOffer, GgufStreamError>;
    fn bind_offered_iova(
        &mut self,
        slot_index: usize,
        seq_tag: u64,
        iova: u64,
        pages: u64,
    ) -> Result<(), GgufStreamError>;
    fn begin_nvme_read(
        &mut self,
        slot_index: usize,
        req: NvmeReadRequest,
    ) -> Result<NvmeReadTicket, GgufStreamError>;
    fn complete_nvme_read(
        &mut self,
        slot_index: usize,
        cqe: NvmeCqeEvent,
        iommu_return_ok: bool,
        gpu_src_bus_addr: Option<u64>,
    ) -> Result<(), GgufStreamError>;
    fn begin_next_gpu_copy(&mut self) -> Result<GpuCopyDescriptor, GgufStreamError>;
    fn retire_gpu_copy(
        &mut self,
        slot_index: usize,
        observed_seq_tag: u64,
        fence_confirmed: bool,
    ) -> Result<(), GgufStreamError>;
    /// Direct zero-bounce mutable view of the slab while `NvmeInFlight`.
    fn slab_mut_for_nvme(
        &mut self,
        slot_index: usize,
        nvme_read_bytes: u64,
    ) -> Result<&mut [u8], GgufStreamError>;
    /// Direct zero-bounce immutable view of the payload window while `GpuCopyInFlight`.
    fn slab_payload_for_gpu(&self, desc: &GpuCopyDescriptor) -> Result<&[u8], GgufStreamError>;
}

#[derive(Clone, Copy, Debug)]
struct RingSlotMeta {
    index: usize,
    host_va: u64,
    gpu_bus_addr: u64,
    nvme_iova: u64,
    nvme_loan_active: bool,
    seq_tag: u64,
    nvme_cid: u16,
    expected_phase: u32,
    nvme_read_bytes: u64,
    payload_offset_in_slab: u64,
    payload_len_bytes: u64,
    dst_gpu_va: u64,
    tensor_offset: u64,
    state: SlabState,
}

/// 4 KiB-page-aligned backing memory for `N` ring slabs (allocated once at ring creation,
/// zero per-tensor or per-chunk allocations).
pub struct AlignedSlabStorage {
    raw: Vec<u8>,
    base_ptr: usize,
    slab_bytes: usize,
    count: usize,
}

impl AlignedSlabStorage {
    /// Allocates one contiguous 4 KiB-aligned backing region holding `count * slab_bytes`.
    pub fn new(count: usize, slab_bytes: u64) -> Result<Self, GgufStreamError> {
        if count == 0 || count > MAX_IOMMU_LOANS {
            return Err(GgufStreamError::InvalidRingCapacity(count));
        }
        if slab_bytes == 0 || slab_bytes % PAGE_BYTES != 0 {
            return Err(GgufStreamError::InvalidSlabSize(slab_bytes));
        }
        let total = (count as u64)
            .checked_mul(slab_bytes)
            .ok_or(GgufStreamError::Overflow)?;
        if total > IOMMU_WINDOW_BYTES {
            return Err(GgufStreamError::WindowExhausted);
        }
        let total_usize = usize::try_from(total).map_err(|_| GgufStreamError::Overflow)?;
        let align = PAGE_BYTES as usize;
        let alloc_len = total_usize
            .checked_add(align)
            .ok_or(GgufStreamError::Overflow)?;
        let raw = vec![0u8; alloc_len];
        let raw_addr = raw.as_ptr() as usize;
        let aligned_addr = (raw_addr + (align - 1)) & !(align - 1);
        let base_offset = aligned_addr - raw_addr;
        Ok(Self {
            raw,
            base_ptr: base_offset,
            slab_bytes: slab_bytes as usize,
            count,
        })
    }

    pub fn slot_host_va(&self, index: usize) -> u64 {
        assert!(index < self.count);
        (self.raw.as_ptr() as usize + self.base_ptr + index * self.slab_bytes) as u64
    }

    fn slot_slice(&self, index: usize) -> &[u8] {
        assert!(index < self.count);
        let start = self.base_ptr + index * self.slab_bytes;
        &self.raw[start..start + self.slab_bytes]
    }

    fn slot_slice_mut(&mut self, index: usize) -> &mut [u8] {
        assert!(index < self.count);
        let start = self.base_ptr + index * self.slab_bytes;
        &mut self.raw[start..start + self.slab_bytes]
    }
}

/// Self-contained page-aligned DMA slab ring implementing [`DmaSlabRingAdapter`] and the
/// `Free -> Offered -> NvmeInFlight -> ReadyForGpu -> GpuCopyInFlight -> Free | Quarantined`
/// state machine.
pub struct DmaSlabRing {
    slab_bytes: u64,
    storage: AlignedSlabStorage,
    slots: Vec<RingSlotMeta>,
    next_seq_tag: u64,
    active_loans: usize,
    quarantined_loans: usize,
    lent_bytes: u64,
    quarantined_bytes: u64,
}

impl DmaSlabRing {
    /// Creates an `N`-slot 4 KiB-aligned DMA slab ring with pre-mapped GPU-visible bus base.
    pub fn new(
        slot_count: usize,
        slab_bytes: u64,
        base_gpu_bus_addr: u64,
    ) -> Result<Self, GgufStreamError> {
        if base_gpu_bus_addr == 0 || base_gpu_bus_addr % PAGE_BYTES != 0 {
            return Err(GgufStreamError::UnalignedAddress(base_gpu_bus_addr));
        }
        let storage = AlignedSlabStorage::new(slot_count, slab_bytes)?;
        let mut slots = Vec::with_capacity(slot_count);
        for i in 0..slot_count {
            let host_va = storage.slot_host_va(i);
            let gpu_bus_addr = base_gpu_bus_addr
                .checked_add((i as u64) * slab_bytes)
                .ok_or(GgufStreamError::Overflow)?;
            slots.push(RingSlotMeta {
                index: i,
                host_va,
                gpu_bus_addr,
                nvme_iova: 0,
                nvme_loan_active: false,
                seq_tag: 0,
                nvme_cid: 0,
                expected_phase: 0,
                nvme_read_bytes: 0,
                payload_offset_in_slab: 0,
                payload_len_bytes: 0,
                dst_gpu_va: 0,
                tensor_offset: 0,
                state: SlabState::Free,
            });
        }
        Ok(Self {
            slab_bytes,
            storage,
            slots,
            next_seq_tag: 1,
            active_loans: 0,
            quarantined_loans: 0,
            lent_bytes: 0,
            quarantined_bytes: 0,
        })
    }

    fn quarantine_internal(&mut self, slot_index: usize) {
        if let Some(slot) = self.slots.get_mut(slot_index) {
            if slot.state == SlabState::Quarantined {
                return;
            }
            if slot.nvme_loan_active {
                slot.nvme_loan_active = false;
                self.active_loans = self.active_loans.saturating_sub(1);
                self.lent_bytes = self.lent_bytes.saturating_sub(self.slab_bytes);
                self.quarantined_loans += 1;
                self.quarantined_bytes = self.quarantined_bytes.saturating_add(self.slab_bytes);
            }
            slot.state = SlabState::Quarantined;
        }
    }

    #[cfg(test)]
    pub fn active_loans(&self) -> usize {
        self.active_loans
    }

    #[cfg(test)]
    pub fn quarantined_loans(&self) -> usize {
        self.quarantined_loans
    }

    #[cfg(test)]
    pub fn slot_state(&self, slot_index: usize) -> Result<SlabState, GgufStreamError> {
        self.slots
            .get(slot_index)
            .map(|s| s.state)
            .ok_or(GgufStreamError::OutOfBounds)
    }
}

impl DmaSlabRingAdapter for DmaSlabRing {
    fn capacity(&self) -> usize {
        self.slots.len()
    }

    fn free_count(&self) -> usize {
        self.slots.iter().filter(|s| s.state == SlabState::Free).count()
    }

    fn nvme_in_flight_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| s.state == SlabState::NvmeInFlight)
            .count()
    }

    fn ready_for_gpu_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| s.state == SlabState::ReadyForGpu)
            .count()
    }

    fn gpu_copy_in_flight_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| s.state == SlabState::GpuCopyInFlight)
            .count()
    }

    fn quarantined_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| s.state == SlabState::Quarantined)
            .count()
    }

    fn offer_next_free(&mut self) -> Result<SlabOffer, GgufStreamError> {
        let Some(idx) = self
            .slots
            .iter()
            .find(|s| s.state == SlabState::Free)
            .map(|s| s.index)
        else {
            if self.quarantined_count() == self.slots.len() {
                return Err(GgufStreamError::SlotQuarantined(0));
            }
            return Err(GgufStreamError::NoFreeSlot);
        };
        if self.active_loans + self.quarantined_loans >= MAX_IOMMU_LOANS {
            return Err(GgufStreamError::LoanTableFull);
        }
        if self.lent_bytes + self.quarantined_bytes + self.slab_bytes > IOMMU_WINDOW_BYTES {
            return Err(GgufStreamError::WindowExhausted);
        }
        let seq_tag = self.next_seq_tag;
        self.next_seq_tag = self
            .next_seq_tag
            .checked_add(1)
            .ok_or(GgufStreamError::Overflow)?;
        let slot = &mut self.slots[idx];
        slot.seq_tag = seq_tag;
        slot.nvme_iova = 0;
        slot.nvme_loan_active = false;
        slot.state = SlabState::Offered;
        Ok(SlabOffer {
            slot_index: idx,
            host_va: slot.host_va,
            bytes: self.slab_bytes,
            pages: self.slab_bytes / PAGE_BYTES,
            seq_tag,
        })
    }

    fn bind_offered_iova(
        &mut self,
        slot_index: usize,
        seq_tag: u64,
        iova: u64,
        pages: u64,
    ) -> Result<(), GgufStreamError> {
        let slot = self.slots.get(slot_index).ok_or(GgufStreamError::OutOfBounds)?;
        if slot.state == SlabState::Quarantined {
            return Err(GgufStreamError::SlotQuarantined(slot_index));
        }
        if slot.state != SlabState::Offered {
            return Err(GgufStreamError::InvalidStateTransition);
        }
        if slot.seq_tag != seq_tag {
            return Err(GgufStreamError::SequenceMismatch {
                expected: slot.seq_tag,
                observed: seq_tag,
            });
        }
        if iova == 0 || iova % PAGE_BYTES != 0 {
            return Err(GgufStreamError::UnalignedAddress(iova));
        }
        if pages != self.slab_bytes / PAGE_BYTES {
            return Err(GgufStreamError::OutOfBounds);
        }
        if self.active_loans + self.quarantined_loans >= MAX_IOMMU_LOANS {
            return Err(GgufStreamError::LoanTableFull);
        }
        if self.lent_bytes + self.quarantined_bytes + self.slab_bytes > IOMMU_WINDOW_BYTES {
            return Err(GgufStreamError::WindowExhausted);
        }
        let slot = &mut self.slots[slot_index];
        slot.nvme_iova = iova;
        slot.nvme_loan_active = true;
        self.active_loans += 1;
        self.lent_bytes += self.slab_bytes;
        Ok(())
    }

    fn begin_nvme_read(
        &mut self,
        slot_index: usize,
        req: NvmeReadRequest,
    ) -> Result<NvmeReadTicket, GgufStreamError> {
        let slot = self
            .slots
            .get_mut(slot_index)
            .ok_or(GgufStreamError::OutOfBounds)?;
        if slot.state == SlabState::Quarantined {
            return Err(GgufStreamError::SlotQuarantined(slot_index));
        }
        if slot.state != SlabState::Offered || !slot.nvme_loan_active || slot.nvme_iova == 0 {
            return Err(GgufStreamError::InvalidStateTransition);
        }
        if req.seq_tag != slot.seq_tag {
            return Err(GgufStreamError::SequenceMismatch {
                expected: slot.seq_tag,
                observed: req.seq_tag,
            });
        }
        if req.nvme_read_bytes == 0 || req.payload_len_bytes == 0 {
            return Err(GgufStreamError::ZeroLength);
        }
        if req.device_offset % NVME_SECTOR_BYTES != 0
            || req.nvme_read_bytes % NVME_SECTOR_BYTES != 0
        {
            return Err(GgufStreamError::UnalignedOffset(req.device_offset));
        }
        if req.nvme_read_bytes > self.slab_bytes {
            return Err(GgufStreamError::OutOfBounds);
        }
        let payload_end = req
            .payload_offset_in_slab
            .checked_add(req.payload_len_bytes)
            .ok_or(GgufStreamError::Overflow)?;
        if payload_end > req.nvme_read_bytes {
            return Err(GgufStreamError::OutOfBounds);
        }

        slot.nvme_cid = req.cid;
        slot.expected_phase = req.expected_phase;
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
            iova_addr: slot.nvme_iova,
            device_offset: req.device_offset,
            len_bytes: req.nvme_read_bytes,
        })
    }

    fn complete_nvme_read(
        &mut self,
        slot_index: usize,
        cqe: NvmeCqeEvent,
        iommu_return_ok: bool,
        gpu_src_bus_addr: Option<u64>,
    ) -> Result<(), GgufStreamError> {
        let slot = self.slots.get(slot_index).ok_or(GgufStreamError::OutOfBounds)?;
        if slot.state == SlabState::Quarantined {
            return Err(GgufStreamError::SlotQuarantined(slot_index));
        }
        if slot.state != SlabState::NvmeInFlight {
            return Err(GgufStreamError::InvalidStateTransition);
        }
        if cqe.seq_tag != slot.seq_tag
            || cqe.observed_cid != slot.nvme_cid
            || cqe.observed_phase != slot.expected_phase
            || cqe.bytes_transferred != slot.nvme_read_bytes
        {
            self.quarantine_internal(slot_index);
            return Err(GgufStreamError::CompletionMismatch);
        }
        if !iommu_return_ok {
            self.quarantine_internal(slot_index);
            return Err(GgufStreamError::UncertainIommuFlush);
        }
        let slot = &mut self.slots[slot_index];
        if slot.nvme_loan_active {
            slot.nvme_loan_active = false;
            slot.nvme_iova = 0;
            self.active_loans = self.active_loans.saturating_sub(1);
            self.lent_bytes = self.lent_bytes.saturating_sub(self.slab_bytes);
        }
        if cqe.cqe_status != 0 {
            slot.state = SlabState::Free;
            slot.seq_tag = 0;
            return Err(GgufStreamError::NvmeIoError(cqe.cqe_status));
        }
        if let Some(bus) = gpu_src_bus_addr {
            if bus == 0 || bus % PAGE_BYTES != 0 {
                self.quarantine_internal(slot_index);
                return Err(GgufStreamError::UnalignedAddress(bus));
            }
            slot.gpu_bus_addr = bus;
        }
        slot.state = SlabState::ReadyForGpu;
        Ok(())
    }

    fn begin_next_gpu_copy(&mut self) -> Result<GpuCopyDescriptor, GgufStreamError> {
        let idx = self
            .slots
            .iter()
            .filter(|s| s.state == SlabState::ReadyForGpu)
            .min_by_key(|s| s.seq_tag)
            .map(|s| s.index)
            .ok_or(GgufStreamError::NoReadySlot)?;
        let slot = &mut self.slots[idx];
        let src_bus_addr = slot
            .gpu_bus_addr
            .checked_add(slot.payload_offset_in_slab)
            .ok_or(GgufStreamError::Overflow)?;
        let dst_gpu_va = slot
            .dst_gpu_va
            .checked_add(slot.tensor_offset)
            .ok_or(GgufStreamError::Overflow)?;
        let desc = GpuCopyDescriptor {
            slot_index: idx,
            engine_class: GPU_COPY_ENGINE_CLASS,
            src_bus_addr,
            dst_gpu_va,
            len_bytes: slot.payload_len_bytes,
            tensor_offset: slot.tensor_offset,
            seq_tag: slot.seq_tag,
        };
        slot.state = SlabState::GpuCopyInFlight;
        Ok(desc)
    }

    fn retire_gpu_copy(
        &mut self,
        slot_index: usize,
        observed_seq_tag: u64,
        fence_confirmed: bool,
    ) -> Result<(), GgufStreamError> {
        let slot = self.slots.get(slot_index).ok_or(GgufStreamError::OutOfBounds)?;
        if slot.state == SlabState::Quarantined {
            return Err(GgufStreamError::SlotQuarantined(slot_index));
        }
        if slot.state != SlabState::GpuCopyInFlight {
            return Err(GgufStreamError::InvalidStateTransition);
        }
        if observed_seq_tag != slot.seq_tag {
            self.quarantine_internal(slot_index);
            return Err(GgufStreamError::CompletionMismatch);
        }
        if !fence_confirmed {
            self.quarantine_internal(slot_index);
            return Err(GgufStreamError::UncertainIommuFlush);
        }
        let slot = &mut self.slots[slot_index];
        slot.seq_tag = 0;
        slot.nvme_cid = 0;
        slot.nvme_read_bytes = 0;
        slot.payload_offset_in_slab = 0;
        slot.payload_len_bytes = 0;
        slot.dst_gpu_va = 0;
        slot.tensor_offset = 0;
        slot.state = SlabState::Free;
        Ok(())
    }

    fn slab_mut_for_nvme(
        &mut self,
        slot_index: usize,
        nvme_read_bytes: u64,
    ) -> Result<&mut [u8], GgufStreamError> {
        let slot = self.slots.get(slot_index).ok_or(GgufStreamError::OutOfBounds)?;
        if slot.state == SlabState::Quarantined {
            return Err(GgufStreamError::SlotQuarantined(slot_index));
        }
        if slot.state != SlabState::NvmeInFlight {
            return Err(GgufStreamError::InvalidStateTransition);
        }
        if nvme_read_bytes > self.slab_bytes {
            return Err(GgufStreamError::OutOfBounds);
        }
        let len = usize::try_from(nvme_read_bytes).map_err(|_| GgufStreamError::Overflow)?;
        Ok(&mut self.storage.slot_slice_mut(slot_index)[..len])
    }

    fn slab_payload_for_gpu(&self, desc: &GpuCopyDescriptor) -> Result<&[u8], GgufStreamError> {
        let slot = self
            .slots
            .get(desc.slot_index)
            .ok_or(GgufStreamError::OutOfBounds)?;
        if slot.state == SlabState::Quarantined {
            return Err(GgufStreamError::SlotQuarantined(desc.slot_index));
        }
        if slot.state != SlabState::GpuCopyInFlight {
            return Err(GgufStreamError::InvalidStateTransition);
        }
        if slot.seq_tag != desc.seq_tag {
            return Err(GgufStreamError::SequenceMismatch {
                expected: slot.seq_tag,
                observed: desc.seq_tag,
            });
        }
        let start = usize::try_from(slot.payload_offset_in_slab)
            .map_err(|_| GgufStreamError::Overflow)?;
        let len = usize::try_from(desc.len_bytes).map_err(|_| GgufStreamError::Overflow)?;
        let end = start.checked_add(len).ok_or(GgufStreamError::Overflow)?;
        let slab = self.storage.slot_slice(desc.slot_index);
        slab.get(start..end).ok_or(GgufStreamError::OutOfBounds)
    }
}

/// One planned zero-bounce NVMe -> slab -> `0xC7B5` GPU chunk transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedChunk {
    pub chunk_index: usize,
    pub ggml_type: GgmlType,
    pub block_bytes: usize,
    /// Aligned absolute file offset for the NVMe DMA read.
    pub nvme_file_offset: u64,
    /// Aligned byte count for the NVMe DMA read (`<= slab_bytes`).
    pub nvme_read_bytes: u64,
    /// Byte offset inside the slab where the valid tensor payload begins.
    pub slab_payload_offset: u64,
    /// Valid tensor payload bytes copied via `0xC7B5` (`<= nvme_read_bytes - slab_payload_offset`).
    pub payload_bytes: u64,
    /// Byte offset inside the target tensor in GPU VRAM.
    pub tensor_offset: u64,
    /// Target GPU VRAM VA base (`dst_gpu_va_base`).
    pub dst_gpu_va_base: u64,
    /// Quantization block index containing `tensor_offset`.
    pub start_block: u64,
    /// Complete quantization blocks guaranteed resident in VRAM once this chunk lands.
    pub complete_blocks_added: u64,
    /// True only under `ContiguousSlabReassembly` when continuing a block split across slabs.
    pub starts_mid_block: bool,
    /// True only under `ContiguousSlabReassembly` when a block finishes on the next slab.
    pub ends_mid_block: bool,
}

/// Materialized chunk plan for a single GGUF tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorTransferPlan {
    pub tensor_name: String,
    pub ggml_type: GgmlType,
    pub block_bytes: usize,
    pub abs_file_offset: u64,
    pub total_bytes: u64,
    pub total_blocks: u64,
    pub dst_gpu_va_base: u64,
    pub chunks: Vec<PlannedChunk>,
}

/// Zero-allocation lazy chunk iterator over a single GGUF tensor.
pub struct TensorChunkIter {
    ggml_type: GgmlType,
    block_bytes: usize,
    abs_file_start: u64,
    total_bytes: u64,
    dst_gpu_va_base: u64,
    slab_bytes: u64,
    align_bytes: u64,
    policy: BlockBoundaryPolicy,
    tensor_cursor: u64,
    chunk_index: usize,
    failed: bool,
}

impl Iterator for TensorChunkIter {
    type Item = Result<PlannedChunk, GgufStreamError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.failed || self.tensor_cursor >= self.total_bytes {
            return None;
        }
        let res = self.next_inner();
        if res.is_err() {
            self.failed = true;
        }
        Some(res)
    }
}

impl TensorChunkIter {
    fn next_inner(&mut self) -> Result<PlannedChunk, GgufStreamError> {
        let block_u64 = self.block_bytes as u64;
        let rem = self.total_bytes - self.tensor_cursor;
        let cur_file_off = self
            .abs_file_start
            .checked_add(self.tensor_cursor)
            .ok_or(GgufStreamError::Overflow)?;
        let align_mask = self.align_bytes - 1;
        let nvme_file_offset = cur_file_off & !align_mask;
        let slab_payload_offset = cur_file_off - nvme_file_offset;
        let usable_after_skip = self
            .slab_bytes
            .checked_sub(slab_payload_offset)
            .ok_or(GgufStreamError::OutOfBounds)?;

        let in_block_offset = self.tensor_cursor % block_u64;
        let payload_bytes = if in_block_offset != 0 {
            let finish_prev = block_u64 - in_block_offset;
            let avail = usable_after_skip.min(rem);
            if avail <= finish_prev {
                avail
            } else if rem <= usable_after_skip {
                rem
            } else {
                let extra_whole = ((avail - finish_prev) / block_u64) * block_u64;
                finish_prev + extra_whole
            }
        } else if rem <= usable_after_skip {
            rem
        } else if usable_after_skip >= block_u64 {
            (usable_after_skip / block_u64) * block_u64
        } else {
            match self.policy {
                BlockBoundaryPolicy::StrictWholeBlocks => {
                    return Err(GgufStreamError::SlabTooSmallForAlignedBlock {
                        slab_bytes: self.slab_bytes,
                        head_skip: slab_payload_offset,
                        block_bytes: self.block_bytes,
                    });
                }
                #[cfg(test)]
                BlockBoundaryPolicy::ContiguousSlabReassembly => usable_after_skip,
            }
        };

        let payload_end_in_slab = slab_payload_offset
            .checked_add(payload_bytes)
            .ok_or(GgufStreamError::Overflow)?;
        let nvme_read_bytes = payload_end_in_slab
            .checked_add(align_mask)
            .map(|v| v & !align_mask)
            .ok_or(GgufStreamError::Overflow)?;
        if nvme_read_bytes > self.slab_bytes {
            return Err(GgufStreamError::OutOfBounds);
        }

        let new_cursor = self
            .tensor_cursor
            .checked_add(payload_bytes)
            .ok_or(GgufStreamError::Overflow)?;
        let start_block = self.tensor_cursor / block_u64;
        let old_complete = self.tensor_cursor / block_u64;
        let new_complete = new_cursor / block_u64;
        let complete_blocks_added = new_complete - old_complete;
        let starts_mid_block = (self.tensor_cursor % block_u64) != 0;
        let ends_mid_block = (new_cursor % block_u64) != 0;

        let chunk = PlannedChunk {
            chunk_index: self.chunk_index,
            ggml_type: self.ggml_type,
            block_bytes: self.block_bytes,
            nvme_file_offset,
            nvme_read_bytes,
            slab_payload_offset,
            payload_bytes,
            tensor_offset: self.tensor_cursor,
            dst_gpu_va_base: self.dst_gpu_va_base,
            start_block,
            complete_blocks_added,
            starts_mid_block,
            ends_mid_block,
        };

        self.tensor_cursor = new_cursor;
        self.chunk_index += 1;
        Ok(chunk)
    }
}

/// Plans page-aligned, quantization-block-safe DMA slab transfers directly from GGUF headers.
#[derive(Clone, Debug)]
pub struct GgufSlabPlanner {
    gguf: GgufFile,
    total_file_len: u64,
    slab_bytes: u64,
    nvme_align: NvmeReadAlignment,
    policy: BlockBoundaryPolicy,
}

impl GgufSlabPlanner {
    /// Parses only the GGUF header and tensor descriptor directory from `header_prefix`,
    /// validating all tensor offsets against `total_file_len` without loading tensor blobs.
    pub fn from_gguf_header_bytes(
        header_prefix: &[u8],
        total_file_len: u64,
        slab_bytes: u64,
    ) -> Result<Self, GgufStreamError> {
        let gguf = GgufFile::parse_header_with_file_len(header_prefix, total_file_len)?;
        Self::from_parsed(gguf, total_file_len, slab_bytes)
    }

    /// Creates a planner from an already-parsed [`GgufFile`].
    pub fn from_parsed(
        gguf: GgufFile,
        total_file_len: u64,
        slab_bytes: u64,
    ) -> Result<Self, GgufStreamError> {
        if slab_bytes < PAGE_BYTES || slab_bytes % PAGE_BYTES != 0 {
            return Err(GgufStreamError::InvalidSlabSize(slab_bytes));
        }
        if slab_bytes > MAX_GPU_COPY_CHUNK_BYTES {
            return Err(GgufStreamError::InvalidSlabSize(slab_bytes));
        }
        let default_align = if slab_bytes >= 2 * PAGE_BYTES {
            NvmeReadAlignment::Page4096
        } else {
            NvmeReadAlignment::Sector512
        };
        Ok(Self {
            gguf,
            total_file_len,
            slab_bytes,
            nvme_align: default_align,
            policy: BlockBoundaryPolicy::StrictWholeBlocks,
        })
    }

    #[cfg(test)]
    pub fn with_nvme_alignment(mut self, align: NvmeReadAlignment) -> Self {
        self.nvme_align = align;
        self
    }

    #[cfg(test)]
    pub fn with_block_boundary_policy(mut self, policy: BlockBoundaryPolicy) -> Self {
        self.policy = policy;
        self
    }

    pub fn gguf(&self) -> &GgufFile {
        &self.gguf
    }

    pub fn total_file_len(&self) -> u64 {
        self.total_file_len
    }

    pub fn slab_bytes(&self) -> u64 {
        self.slab_bytes
    }

    /// Returns a lazy O(1)-memory chunk iterator for `tensor_name`.
    pub fn iter_tensor_chunks(
        &self,
        tensor_name: &str,
        dst_gpu_va_base: u64,
    ) -> Result<TensorChunkIter, GgufStreamError> {
        let info = self
            .gguf
            .get_tensor(tensor_name)
            .ok_or_else(|| GgufError::TensorNotFound(tensor_name.to_string()))?;
        self.iter_tensor_info_chunks(info, dst_gpu_va_base)
    }

    /// Returns a lazy O(1)-memory chunk iterator for a specific [`GgufTensorInfo`].
    pub fn iter_tensor_info_chunks(
        &self,
        info: &GgufTensorInfo,
        dst_gpu_va_base: u64,
    ) -> Result<TensorChunkIter, GgufStreamError> {
        if dst_gpu_va_base == 0 {
            return Err(GgufStreamError::UnalignedAddress(dst_gpu_va_base));
        }
        let block_bytes = quant_block_bytes(info.ggml_type)?;
        let block_u64 = block_bytes as u64;
        if info.byte_size == 0 || info.byte_size % block_u64 != 0 {
            return Err(GgufStreamError::Gguf(GgufError::InvalidTensorByteLength {
                expected: ((info.byte_size / block_u64) * block_u64) as usize,
                actual: info.byte_size as usize,
            }));
        }
        let data_off = u64::try_from(self.gguf.data_offset).map_err(|_| GgufStreamError::Overflow)?;
        let abs_file_start = data_off
            .checked_add(info.offset)
            .ok_or(GgufStreamError::Overflow)?;
        let abs_file_end = abs_file_start
            .checked_add(info.byte_size)
            .ok_or(GgufStreamError::Overflow)?;
        if abs_file_end > self.total_file_len {
            return Err(GgufStreamError::Gguf(GgufError::TensorOutOfBounds {
                name: info.name.clone(),
                offset: info.offset,
                byte_size: info.byte_size,
            }));
        }
        dst_gpu_va_base
            .checked_add(info.byte_size)
            .ok_or(GgufStreamError::Overflow)?;

        Ok(TensorChunkIter {
            ggml_type: info.ggml_type,
            block_bytes,
            abs_file_start,
            total_bytes: info.byte_size,
            dst_gpu_va_base,
            slab_bytes: self.slab_bytes,
            align_bytes: self.nvme_align.bytes(),
            policy: self.policy,
            tensor_cursor: 0,
            chunk_index: 0,
            failed: false,
        })
    }

    /// Materializes a full [`TensorTransferPlan`] for inspection or diagnostics.
    pub fn plan_tensor(
        &self,
        tensor_name: &str,
        dst_gpu_va_base: u64,
    ) -> Result<TensorTransferPlan, GgufStreamError> {
        let info = self
            .gguf
            .get_tensor(tensor_name)
            .ok_or_else(|| GgufError::TensorNotFound(tensor_name.to_string()))?;
        self.plan_tensor_info(info, dst_gpu_va_base)
    }

    /// Materializes a full [`TensorTransferPlan`] from [`GgufTensorInfo`].
    pub fn plan_tensor_info(
        &self,
        info: &GgufTensorInfo,
        dst_gpu_va_base: u64,
    ) -> Result<TensorTransferPlan, GgufStreamError> {
        let iter = self.iter_tensor_info_chunks(info, dst_gpu_va_base)?;
        let block_bytes = iter.block_bytes;
        let abs_file_offset = iter.abs_file_start;
        let mut chunks = Vec::new();
        for item in iter {
            chunks.push(item?);
        }
        Ok(TensorTransferPlan {
            tensor_name: info.name.clone(),
            ggml_type: info.ggml_type,
            block_bytes,
            abs_file_offset,
            total_bytes: info.byte_size,
            total_blocks: info.byte_size / block_bytes as u64,
            dst_gpu_va_base,
            chunks,
        })
    }
}

/// IOMMU broker trait abstracting `SYS_DMA = 90` (`OP_OFFER` / `OP_LEND_CLIENT` / `OP_RETURN_CLIENT`).
pub trait IommuClientBroker {
    fn offer_and_lend(&mut self, offer: SlabOffer) -> Result<u64, GgufStreamError>;
    fn return_client_loan(&mut self, slot_index: usize, iova: u64, pages: u64) -> bool;
}

/// NVMe / file direct-read source writing straight into a ring slab slice without bounce copies.
pub trait NvmeDmaSource {
    fn submit_read(
        &mut self,
        ticket: NvmeReadTicket,
        dst_slab: &mut [u8],
    ) -> Result<(), GgufStreamError>;
    fn poll_cqe(&mut self) -> Option<NvmeCqeEvent>;
}

/// Boundary sink handing slab payloads off to Satin's VRAM heap (or CPU row evaluation).
pub trait GpuCopySink {
    fn launch_copy(
        &mut self,
        desc: GpuCopyDescriptor,
        src_slab_payload: &[u8],
    ) -> Result<(), GgufStreamError>;
    fn poll_fence(&mut self) -> Option<GpuFenceEvent>;
}

/// Telemetry collected by [`GgufDmaStreamer`] proving zero-bounce double-buffered overlap.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamStats {
    pub chunks_streamed: usize,
    pub nvme_bytes_dma: u64,
    pub gpu_bytes_copied: u64,
    /// Always 0: bytes move into slabs -> sink with no full-tensor CPU bounce buffer.
    pub cpu_bounce_bytes: u64,
    pub complete_blocks_streamed: u64,
    pub overlap_steps: usize,
    pub max_nvme_gpu_overlap: usize,
    pub quarantined_slots: usize,
}

/// Drives double/ring-buffered zero-bounce GGUF tensor streaming (`NVMe/File -> slab ring -> sink`).
pub struct GgufDmaStreamer {
    next_cid: u16,
    phase: u32,
}

impl GgufDmaStreamer {
    pub const fn new() -> Self {
        Self {
            next_cid: 1,
            phase: 1,
        }
    }

    /// Streams `tensor_name` from `nvme` through `ring` into `gpu` VRAM at `dst_gpu_va_base`.
    ///
    /// Uses O(1) per-tensor memory (only `ring.capacity()` small slot metadata records) and
    /// overlaps NVMe reads with `0xC7B5` GPU copies across ring slots.
    pub fn stream_tensor<R, I, S, G>(
        &mut self,
        planner: &GgufSlabPlanner,
        tensor_name: &str,
        dst_gpu_va_base: u64,
        ring: &mut R,
        iommu: &mut I,
        nvme: &mut S,
        gpu: &mut G,
    ) -> Result<StreamStats, GgufStreamError>
    where
        R: DmaSlabRingAdapter,
        I: IommuClientBroker,
        S: NvmeDmaSource,
        G: GpuCopySink,
    {
        let mut chunks = planner.iter_tensor_chunks(tensor_name, dst_gpu_va_base)?;
        let cap = ring.capacity();
        let mut slot_chunks: Vec<Option<PlannedChunk>> = vec![None; cap];
        let mut slot_loans: Vec<(u64, u64)> = vec![(0, 0); cap];
        let mut chunks_exhausted = false;
        let mut stats = StreamStats::default();
        let mut stall_ticks = 0usize;
        const MAX_STALL_TICKS: usize = 65_536;

        loop {
            let mut progressed = false;

            // 1. Producer: refill every Free slab slot with an offered + IOMMU-lent NVMe read.
            while !chunks_exhausted && ring.free_count() > 0 {
                let Some(next_item) = chunks.next() else {
                    chunks_exhausted = true;
                    break;
                };
                let chunk = next_item?;
                let offer = ring.offer_next_free()?;
                let iova = iommu.offer_and_lend(offer)?;
                ring.bind_offered_iova(offer.slot_index, offer.seq_tag, iova, offer.pages)?;

                let cid = self.next_cid;
                self.next_cid = self.next_cid.wrapping_add(1);
                if self.next_cid == 0 {
                    self.next_cid = 1;
                    self.phase ^= 1;
                }
                let ticket = ring.begin_nvme_read(
                    offer.slot_index,
                    NvmeReadRequest {
                        seq_tag: offer.seq_tag,
                        cid,
                        expected_phase: self.phase,
                        device_offset: chunk.nvme_file_offset,
                        nvme_read_bytes: chunk.nvme_read_bytes,
                        payload_offset_in_slab: chunk.slab_payload_offset,
                        payload_len_bytes: chunk.payload_bytes,
                        dst_gpu_va: chunk.dst_gpu_va_base,
                        tensor_offset: chunk.tensor_offset,
                    },
                )?;
                let slab_buf = ring.slab_mut_for_nvme(offer.slot_index, chunk.nvme_read_bytes)?;
                nvme.submit_read(ticket, slab_buf)?;
                slot_chunks[offer.slot_index] = Some(chunk);
                slot_loans[offer.slot_index] = (iova, offer.pages);
                progressed = true;
            }

            // 2. Harvest one NVMe CQE (allowing sibling NVMe slot to overlap GPU copy).
            if let Some(cqe) = nvme.poll_cqe() {
                let (iova, pages) = slot_loans
                    .get(cqe.slot_index)
                    .copied()
                    .ok_or(GgufStreamError::OutOfBounds)?;
                let iommu_ok = iommu.return_client_loan(cqe.slot_index, iova, pages);
                let res = ring.complete_nvme_read(cqe.slot_index, cqe, iommu_ok, None);
                if let Err(e) = res {
                    return Err(e);
                }
                slot_loans[cqe.slot_index] = (0, 0);
                progressed = true;
            }

            // 3. Consumer: launch 0xC7B5 GPU copy for any ReadyForGpu slabs (FIFO by seq_tag).
            while ring.ready_for_gpu_count() > 0 {
                let desc = ring.begin_next_gpu_copy()?;
                let payload = ring.slab_payload_for_gpu(&desc)?;
                gpu.launch_copy(desc, payload)?;
                progressed = true;
            }

            // 4. Observe genuine NVMe + GPU simultaneous in-flight overlap.
            let nvme_busy = ring.nvme_in_flight_count();
            let gpu_busy = ring.gpu_copy_in_flight_count();
            if nvme_busy > 0 && gpu_busy > 0 {
                stats.overlap_steps += 1;
                stats.max_nvme_gpu_overlap = stats.max_nvme_gpu_overlap.max(nvme_busy.min(gpu_busy));
            }

            // 5. Retire completed GPU 0xC7B5 copy fences back to Free.
            while let Some(fence) = gpu.poll_fence() {
                if let Err(e) = ring.retire_gpu_copy(fence.slot_index, fence.seq_tag, fence.confirmed) {
                    return Err(e);
                }
                if let Some(chunk) = slot_chunks[fence.slot_index].take() {
                    stats.chunks_streamed += 1;
                    stats.nvme_bytes_dma += chunk.nvme_read_bytes;
                    stats.gpu_bytes_copied += chunk.payload_bytes;
                    stats.complete_blocks_streamed += chunk.complete_blocks_added;
                }
                progressed = true;
            }

            let active = ring.nvme_in_flight_count()
                + ring.ready_for_gpu_count()
                + ring.gpu_copy_in_flight_count();
            if chunks_exhausted && active == 0 {
                break;
            }
            if progressed {
                stall_ticks = 0;
            } else {
                stall_ticks += 1;
                if stall_ticks > MAX_STALL_TICKS {
                    return Err(GgufStreamError::PipelineStalled);
                }
            }
        }

        stats.quarantined_slots = ring.quarantined_count();
        Ok(stats)
    }
}

/// Sequential IOVA / slab address broker for streaming GGUF files into [`DmaSlabRing`].
pub struct SequentialSlabBroker {
    next_iova: u64,
}

impl SequentialSlabBroker {
    pub fn new(iova_base: u64) -> Self {
        Self {
            next_iova: iova_base,
        }
    }
}

impl IommuClientBroker for SequentialSlabBroker {
    fn offer_and_lend(&mut self, offer: SlabOffer) -> Result<u64, GgufStreamError> {
        let iova = self.next_iova;
        self.next_iova = self
            .next_iova
            .checked_add(offer.bytes)
            .ok_or(GgufStreamError::Overflow)?;
        Ok(iova)
    }

    fn return_client_loan(&mut self, _slot_index: usize, _iova: u64, _pages: u64) -> bool {
        true
    }
}

/// Zero-bounce streaming `Read + Seek` source filling ring slabs straight from a GGUF file.
pub struct FileDmaReader<R: Read + Seek> {
    reader: R,
    file_len: u64,
    pending_cqes: VecDeque<NvmeCqeEvent>,
}

impl<R: Read + Seek> FileDmaReader<R> {
    pub fn new(mut reader: R) -> std::io::Result<Self> {
        let file_len = reader.seek(SeekFrom::End(0))?;
        reader.seek(SeekFrom::Start(0))?;
        Ok(Self {
            reader,
            file_len,
            pending_cqes: VecDeque::new(),
        })
    }

    pub fn read_ticket_into_slab(
        &mut self,
        ticket: NvmeReadTicket,
        dst_slab: &mut [u8],
    ) -> Result<(), GgufStreamError> {
        if dst_slab.len() != ticket.len_bytes as usize {
            return Err(GgufStreamError::OutOfBounds);
        }
        if ticket.device_offset > self.file_len {
            return Err(GgufStreamError::OutOfBounds);
        }
        self.reader
            .seek(SeekFrom::Start(ticket.device_offset))
            .map_err(|e| GgufStreamError::Io(e.to_string()))?;
        let available = (self.file_len - ticket.device_offset).min(ticket.len_bytes) as usize;
        self.reader
            .read_exact(&mut dst_slab[..available])
            .map_err(|e| GgufStreamError::Io(e.to_string()))?;
        if available < dst_slab.len() {
            dst_slab[available..].fill(0);
        }
        Ok(())
    }
}

impl<R: Read + Seek> NvmeDmaSource for FileDmaReader<R> {
    fn submit_read(
        &mut self,
        ticket: NvmeReadTicket,
        dst_slab: &mut [u8],
    ) -> Result<(), GgufStreamError> {
        self.read_ticket_into_slab(ticket, dst_slab)?;
        self.pending_cqes.push_back(NvmeCqeEvent {
            slot_index: ticket.slot_index,
            seq_tag: ticket.seq_tag,
            observed_cid: ticket.cid,
            observed_phase: ticket.expected_phase,
            cqe_status: 0,
            bytes_transferred: ticket.len_bytes,
        });
        Ok(())
    }

    fn poll_cqe(&mut self) -> Option<NvmeCqeEvent> {
        self.pending_cqes.pop_front()
    }
}

/// Simulated IOMMU (`SYS_DMA = 90`) loan allocator for host pipeline tests.
#[cfg(test)]
pub struct SimulatedIommuBroker {
    next_iova: u64,
    pub uncertain_next_return: bool,
}

#[cfg(test)]
impl SimulatedIommuBroker {
    pub fn new(iova_base: u64) -> Self {
        Self {
            next_iova: iova_base,
            uncertain_next_return: false,
        }
    }
}

#[cfg(test)]
impl IommuClientBroker for SimulatedIommuBroker {
    fn offer_and_lend(&mut self, offer: SlabOffer) -> Result<u64, GgufStreamError> {
        let iova = self.next_iova;
        self.next_iova = self
            .next_iova
            .checked_add(offer.bytes)
            .ok_or(GgufStreamError::Overflow)?;
        Ok(iova)
    }

    fn return_client_loan(&mut self, _slot_index: usize, _iova: u64, _pages: u64) -> bool {
        if self.uncertain_next_return {
            self.uncertain_next_return = false;
            return false;
        }
        true
    }
}

/// Simulated zero-bounce NVMe reader streaming directly from a `Read + Seek` source into slabs.
#[cfg(test)]
pub struct SimulatedNvmeReader<R: Read + Seek> {
    reader: R,
    file_len: u64,
    pending_cqes: VecDeque<NvmeCqeEvent>,
    pub corrupt_next_cid: bool,
    pub corrupt_next_phase: bool,
}

#[cfg(test)]
impl<R: Read + Seek> SimulatedNvmeReader<R> {
    pub fn new(mut reader: R) -> std::io::Result<Self> {
        let file_len = reader.seek(SeekFrom::End(0))?;
        reader.seek(SeekFrom::Start(0))?;
        Ok(Self {
            reader,
            file_len,
            pending_cqes: VecDeque::new(),
            corrupt_next_cid: false,
            corrupt_next_phase: false,
        })
    }

    pub fn file_len(&self) -> u64 {
        self.file_len
    }
}

#[cfg(test)]
impl<R: Read + Seek> NvmeDmaSource for SimulatedNvmeReader<R> {
    fn submit_read(
        &mut self,
        ticket: NvmeReadTicket,
        dst_slab: &mut [u8],
    ) -> Result<(), GgufStreamError> {
        if dst_slab.len() != ticket.len_bytes as usize {
            return Err(GgufStreamError::OutOfBounds);
        }
        if ticket.device_offset > self.file_len {
            return Err(GgufStreamError::OutOfBounds);
        }
        self.reader
            .seek(SeekFrom::Start(ticket.device_offset))
            .map_err(|e| GgufStreamError::Io(e.to_string()))?;
        let available = (self.file_len - ticket.device_offset).min(ticket.len_bytes) as usize;
        self.reader
            .read_exact(&mut dst_slab[..available])
            .map_err(|e| GgufStreamError::Io(e.to_string()))?;
        // Zero sector tail if file length was not padded up to sector/page multiple.
        if available < dst_slab.len() {
            dst_slab[available..].fill(0);
        }

        let observed_cid = if self.corrupt_next_cid {
            self.corrupt_next_cid = false;
            ticket.cid.wrapping_add(1)
        } else {
            ticket.cid
        };
        let observed_phase = if self.corrupt_next_phase {
            self.corrupt_next_phase = false;
            ticket.expected_phase ^ 1
        } else {
            ticket.expected_phase
        };

        self.pending_cqes.push_back(NvmeCqeEvent {
            slot_index: ticket.slot_index,
            seq_tag: ticket.seq_tag,
            observed_cid,
            observed_phase,
            cqe_status: 0,
            bytes_transferred: ticket.len_bytes,
        });
        Ok(())
    }

    fn poll_cqe(&mut self) -> Option<NvmeCqeEvent> {
        self.pending_cqes.pop_front()
    }
}

/// Simulated `0xC7B5` GPU VRAM destination aperture receiving linear DMA copies from slabs.
#[cfg(test)]
pub struct SimulatedGpuVram {
    pub vram_base_va: u64,
    pub vram: Vec<u8>,
    pub copy_descriptors: Vec<GpuCopyDescriptor>,
    pending_fences: VecDeque<GpuFenceEvent>,
    pub fail_next_fence: bool,
}

#[cfg(test)]
impl SimulatedGpuVram {
    pub fn new(vram_base_va: u64, vram_bytes: usize) -> Self {
        Self {
            vram_base_va,
            vram: vec![0u8; vram_bytes],
            copy_descriptors: Vec::new(),
            pending_fences: VecDeque::new(),
            fail_next_fence: false,
        }
    }

    pub fn slice(&self, offset: usize, len: usize) -> Option<&[u8]> {
        self.vram.get(offset..offset.checked_add(len)?)
    }
}

#[cfg(test)]
impl GpuCopySink for SimulatedGpuVram {
    fn launch_copy(
        &mut self,
        desc: GpuCopyDescriptor,
        src_slab_payload: &[u8],
    ) -> Result<(), GgufStreamError> {
        if desc.engine_class != GPU_COPY_ENGINE_CLASS {
            return Err(GgufStreamError::InvalidStateTransition);
        }
        let dst_off = desc
            .dst_gpu_va
            .checked_sub(self.vram_base_va)
            .ok_or(GgufStreamError::OutOfBounds)?;
        let dst_start = usize::try_from(dst_off).map_err(|_| GgufStreamError::Overflow)?;
        let len = usize::try_from(desc.len_bytes).map_err(|_| GgufStreamError::Overflow)?;
        let dst_end = dst_start.checked_add(len).ok_or(GgufStreamError::Overflow)?;
        if src_slab_payload.len() != len || dst_end > self.vram.len() {
            return Err(GgufStreamError::OutOfBounds);
        }
        // Simulates 0xC7B5 DMA pull from src_bus_addr straight into VRAM (no CPU bounce copy).
        self.vram[dst_start..dst_end].copy_from_slice(src_slab_payload);
        self.copy_descriptors.push(desc);
        let confirmed = if self.fail_next_fence {
            self.fail_next_fence = false;
            false
        } else {
            true
        };
        self.pending_fences.push_back(GpuFenceEvent {
            slot_index: desc.slot_index,
            seq_tag: desc.seq_tag,
            confirmed,
        });
        Ok(())
    }

    fn poll_fence(&mut self) -> Option<GpuFenceEvent> {
        self.pending_fences.pop_front()
    }
}

/// GPU VRAM aperture exposing a zero-copy slice over `0xC7B5`-populated tensor bytes.
#[cfg(test)]
pub trait GpuVramAperture: GpuCopySink {
    fn vram_slice(&self, dst_gpu_va: u64, len_bytes: usize) -> Result<&[u8], GgufStreamError>;
}

#[cfg(test)]
impl GpuVramAperture for SimulatedGpuVram {
    fn vram_slice(&self, dst_gpu_va: u64, len_bytes: usize) -> Result<&[u8], GgufStreamError> {
        let off = dst_gpu_va
            .checked_sub(self.vram_base_va)
            .ok_or(GgufStreamError::OutOfBounds)?;
        let start = usize::try_from(off).map_err(|_| GgufStreamError::Overflow)?;
        self.slice(start, len_bytes)
            .ok_or(GgufStreamError::OutOfBounds)
    }
}

/// Telemetry returned by [`GgufDirectMatvecEngine`] verifying zero-bounce streaming
/// and zero full-tensor host weight copies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectMatvecStats {
    pub stream: StreamStats,
    pub rows: usize,
    pub cols: usize,
    pub ggml_type: GgmlType,
    /// Peak bytes held in the single-row boundary-reassembly buffer (`<= row_bytes`).
    pub peak_host_row_scratch_bytes: usize,
    /// Always `0`: weights never materialize a full-tensor host `Vec`.
    pub cpu_full_tensor_copies: usize,
}

/// Output vector and DMA telemetry produced by [`GgufDirectMatvecEngine`].
#[derive(Clone, Debug, PartialEq)]
pub struct DirectMatvecResult {
    pub output: Vec<f32>,
    pub stats: DirectMatvecStats,
}

fn validate_matvec_shape(
    info: &GgufTensorInfo,
    x: &[f32],
) -> Result<(usize, usize, usize), GgufStreamError> {
    if info.dimensions.len() != 2 {
        return Err(GgufError::InvalidTensorRank(info.dimensions.len() as u32).into());
    }
    let cols = usize::try_from(info.dimensions[0]).map_err(|_| GgufStreamError::Overflow)?;
    let rows = usize::try_from(info.dimensions[1]).map_err(|_| GgufStreamError::Overflow)?;
    if x.len() != cols {
        return Err(GgufError::DimensionMismatch {
            role: "input vector x",
            expected: cols,
            actual: x.len(),
        }
        .into());
    }
    let block_elems = usize::try_from(info.ggml_type.block_size())
        .map_err(|_| GgufStreamError::Overflow)?;
    if cols % block_elems != 0 {
        return Err(GgufError::QuantKernel(quant_matmul::QuantError::UnalignedLength {
            len: cols,
            block_size: block_elems,
        })
        .into());
    }
    let block_bytes = quant_block_bytes(info.ggml_type)?;
    let blocks_per_row = cols / block_elems;
    let row_bytes = blocks_per_row
        .checked_mul(block_bytes)
        .ok_or(GgufStreamError::Overflow)?;
    let expected_bytes = (rows as u64)
        .checked_mul(row_bytes as u64)
        .ok_or(GgufStreamError::Overflow)?;
    if info.byte_size != expected_bytes {
        return Err(GgufError::InvalidTensorByteLength {
            expected: usize::try_from(expected_bytes).map_err(|_| GgufStreamError::Overflow)?,
            actual: usize::try_from(info.byte_size).map_err(|_| GgufStreamError::Overflow)?,
        }
        .into());
    }
    Ok((rows, cols, row_bytes))
}

fn decode_row_q4_0(row_bytes: &[u8], out: &mut Vec<BlockQ4_0>) -> Result<(), GgufStreamError> {
    out.clear();
    for chunk in row_bytes.chunks_exact(Q4_0_BLOCK_BYTES) {
        let blk = BlockQ4_0::from_bytes(chunk).ok_or(GgufStreamError::OutOfBounds)?;
        out.push(blk);
    }
    Ok(())
}

fn decode_row_q8_0(row_bytes: &[u8], out: &mut Vec<BlockQ8_0>) -> Result<(), GgufStreamError> {
    out.clear();
    for chunk in row_bytes.chunks_exact(Q8_0_BLOCK_BYTES) {
        let blk = BlockQ8_0::from_bytes(chunk).ok_or(GgufStreamError::OutOfBounds)?;
        out.push(blk);
    }
    Ok(())
}

fn decode_row_q4_k(row_bytes: &[u8], out: &mut Vec<BlockQ4_K>) -> Result<(), GgufStreamError> {
    out.clear();
    for chunk in row_bytes.chunks_exact(Q4_K_BLOCK_BYTES) {
        let blk = BlockQ4_K::from_bytes(chunk).ok_or(GgufStreamError::OutOfBounds)?;
        out.push(blk);
    }
    Ok(())
}

#[cfg(test)]
fn eval_vram_matvec(
    dtype: GgmlType,
    vram_bytes: &[u8],
    rows: usize,
    cols: usize,
    row_bytes: usize,
    x: &[f32],
) -> Result<(Vec<f32>, usize), GgufStreamError> {
    let mut out = vec![0.0f32; rows];
    let mut peak_row_scratch = 0usize;

    match dtype {
        GgmlType::Q4_0 => {
            if let Some(blocks) = BlockQ4_0::slice_from_bytes(vram_bytes) {
                quant_matmul::matvec_q4_0_fast(blocks, x, rows, cols, &mut out)
                    .map_err(GgufError::QuantKernel)?;
            } else {
                let x_q8 = quant_matmul::quantize_q8_0(x).map_err(GgufError::QuantKernel)?;
                let mut row_blocks = Vec::with_capacity(cols / quant_matmul::QK4_0);
                for (r, row_slice) in vram_bytes.chunks_exact(row_bytes).enumerate() {
                    decode_row_q4_0(row_slice, &mut row_blocks)?;
                    out[r] = quant_matmul::dot_q4_0_q8_0(&row_blocks, &x_q8)
                        .map_err(GgufError::QuantKernel)?;
                }
                peak_row_scratch = row_bytes;
            }
        }
        GgmlType::Q8_0 => {
            if let Some(blocks) = BlockQ8_0::slice_from_bytes(vram_bytes) {
                quant_matmul::matvec_q8_0_fast(blocks, x, rows, cols, &mut out)
                    .map_err(GgufError::QuantKernel)?;
            } else {
                let x_q8 = quant_matmul::quantize_q8_0(x).map_err(GgufError::QuantKernel)?;
                let mut row_blocks = Vec::with_capacity(cols / quant_matmul::QK8_0);
                for (r, row_slice) in vram_bytes.chunks_exact(row_bytes).enumerate() {
                    decode_row_q8_0(row_slice, &mut row_blocks)?;
                    out[r] = quant_matmul::dot_q8_0_q8_0(&row_blocks, &x_q8)
                        .map_err(GgufError::QuantKernel)?;
                }
                peak_row_scratch = row_bytes;
            }
        }
        GgmlType::Q4_K => {
            if let Some(blocks) = BlockQ4_K::slice_from_bytes(vram_bytes) {
                quant_matmul::matvec_q4_k_fast(blocks, x, rows, cols, &mut out)
                    .map_err(GgufError::QuantKernel)?;
            } else {
                let x_q8 = quant_matmul::quantize_q8_0(x).map_err(GgufError::QuantKernel)?;
                let mut row_blocks = Vec::with_capacity(cols / quant_matmul::QK_K);
                for (r, row_slice) in vram_bytes.chunks_exact(row_bytes).enumerate() {
                    decode_row_q4_k(row_slice, &mut row_blocks)?;
                    out[r] = quant_matmul::dot_q4_k_q8_0(&row_blocks, &x_q8)
                        .map_err(GgufError::QuantKernel)?;
                }
                peak_row_scratch = row_bytes;
            }
        }
        GgmlType::F32 | GgmlType::F16 => {
            crate::gguf_loader::matvec_tensor_bytes(dtype, vram_bytes, rows, cols, x, &mut out)?;
        }
        other => return Err(GgufStreamError::UnsupportedQuantType(other)),
    }

    Ok((out, peak_row_scratch))
}

struct RowWiseMatvecSink<'a> {
    dtype: GgmlType,
    rows: usize,
    row_bytes: usize,
    total_tensor_bytes: u64,
    x: &'a [f32],
    x_q8: Vec<BlockQ8_0>,
    out: Vec<f32>,
    rows_completed: usize,
    expected_tensor_offset: u64,
    pending_row: Vec<u8>,
    peak_row_scratch_bytes: usize,
    q4_row_scratch: Vec<BlockQ4_0>,
    q8_row_scratch: Vec<BlockQ8_0>,
    q4k_row_scratch: Vec<BlockQ4_K>,
    pending_fences: VecDeque<GpuFenceEvent>,
}

impl<'a> RowWiseMatvecSink<'a> {
    fn new(
        dtype: GgmlType,
        rows: usize,
        cols: usize,
        row_bytes: usize,
        total_tensor_bytes: u64,
        x: &'a [f32],
    ) -> Result<Self, GgufStreamError> {
        let x_q8 = match dtype {
            GgmlType::Q4_0 | GgmlType::Q8_0 | GgmlType::Q4_K => {
                quant_matmul::quantize_q8_0(x).map_err(GgufError::QuantKernel)?
            }
            GgmlType::F32 | GgmlType::F16 => Vec::new(),
            other => return Err(GgufStreamError::UnsupportedQuantType(other)),
        };
        let _ = cols;
        Ok(Self {
            dtype,
            rows,
            row_bytes,
            total_tensor_bytes,
            x,
            x_q8,
            out: vec![0.0f32; rows],
            rows_completed: 0,
            expected_tensor_offset: 0,
            pending_row: Vec::new(),
            peak_row_scratch_bytes: 0,
            q4_row_scratch: Vec::new(),
            q8_row_scratch: Vec::new(),
            q4k_row_scratch: Vec::new(),
            pending_fences: VecDeque::new(),
        })
    }

    fn eval_complete_row(&mut self, row_slice: &[u8]) -> Result<(), GgufStreamError> {
        if self.rows_completed >= self.rows || row_slice.len() != self.row_bytes {
            return Err(GgufStreamError::OutOfBounds);
        }
        let val = match self.dtype {
            GgmlType::Q4_0 => {
                if let Some(blocks) = BlockQ4_0::slice_from_bytes(row_slice) {
                    quant_matmul::dot_q4_0_q8_0(blocks, &self.x_q8)
                        .map_err(GgufError::QuantKernel)?
                } else {
                    decode_row_q4_0(row_slice, &mut self.q4_row_scratch)?;
                    quant_matmul::dot_q4_0_q8_0(&self.q4_row_scratch, &self.x_q8)
                        .map_err(GgufError::QuantKernel)?
                }
            }
            GgmlType::Q8_0 => {
                if let Some(blocks) = BlockQ8_0::slice_from_bytes(row_slice) {
                    quant_matmul::dot_q8_0_q8_0(blocks, &self.x_q8)
                        .map_err(GgufError::QuantKernel)?
                } else {
                    decode_row_q8_0(row_slice, &mut self.q8_row_scratch)?;
                    quant_matmul::dot_q8_0_q8_0(&self.q8_row_scratch, &self.x_q8)
                        .map_err(GgufError::QuantKernel)?
                }
            }
            GgmlType::Q4_K => {
                if let Some(blocks) = BlockQ4_K::slice_from_bytes(row_slice) {
                    quant_matmul::dot_q4_k_q8_0(blocks, &self.x_q8)
                        .map_err(GgufError::QuantKernel)?
                } else {
                    decode_row_q4_k(row_slice, &mut self.q4k_row_scratch)?;
                    quant_matmul::dot_q4_k_q8_0(&self.q4k_row_scratch, &self.x_q8)
                        .map_err(GgufError::QuantKernel)?
                }
            }
            GgmlType::F32 | GgmlType::F16 => {
                let mut single = [0.0f32; 1];
                crate::gguf_loader::matvec_tensor_bytes(
                    self.dtype,
                    row_slice,
                    1,
                    self.x.len(),
                    self.x,
                    &mut single,
                )?;
                single[0]
            }
            other => return Err(GgufStreamError::UnsupportedQuantType(other)),
        };
        self.out[self.rows_completed] = val;
        self.rows_completed += 1;
        Ok(())
    }
}

impl GpuCopySink for RowWiseMatvecSink<'_> {
    fn launch_copy(
        &mut self,
        desc: GpuCopyDescriptor,
        src_slab_payload: &[u8],
    ) -> Result<(), GgufStreamError> {
        if desc.engine_class != GPU_COPY_ENGINE_CLASS {
            return Err(GgufStreamError::InvalidStateTransition);
        }
        if desc.tensor_offset != self.expected_tensor_offset {
            return Err(GgufStreamError::SequenceMismatch {
                expected: self.expected_tensor_offset,
                observed: desc.tensor_offset,
            });
        }
        let len = usize::try_from(desc.len_bytes).map_err(|_| GgufStreamError::Overflow)?;
        if src_slab_payload.len() != len {
            return Err(GgufStreamError::OutOfBounds);
        }
        let next_offset = self
            .expected_tensor_offset
            .checked_add(desc.len_bytes)
            .ok_or(GgufStreamError::Overflow)?;
        if next_offset > self.total_tensor_bytes {
            return Err(GgufStreamError::OutOfBounds);
        }

        let mut pos = 0usize;
        if !self.pending_row.is_empty() {
            let need = self.row_bytes - self.pending_row.len();
            let take = need.min(src_slab_payload.len());
            self.pending_row
                .extend_from_slice(&src_slab_payload[..take]);
            self.peak_row_scratch_bytes = self.peak_row_scratch_bytes.max(self.pending_row.len());
            pos = take;
            if self.pending_row.len() == self.row_bytes {
                // Swap out temporarily so `eval_complete_row` can borrow `&mut self`.
                let mut row_buf = core::mem::take(&mut self.pending_row);
                let res = self.eval_complete_row(&row_buf);
                row_buf.clear();
                self.pending_row = row_buf;
                res?;
            }
        }

        while pos + self.row_bytes <= src_slab_payload.len() {
            self.eval_complete_row(&src_slab_payload[pos..pos + self.row_bytes])?;
            pos += self.row_bytes;
        }

        if pos < src_slab_payload.len() {
            if self.pending_row.capacity() < self.row_bytes {
                self.pending_row
                    .reserve_exact(self.row_bytes - self.pending_row.capacity());
            }
            self.pending_row
                .extend_from_slice(&src_slab_payload[pos..]);
            self.peak_row_scratch_bytes = self.peak_row_scratch_bytes.max(self.pending_row.len());
        }

        self.expected_tensor_offset = next_offset;
        self.pending_fences.push_back(GpuFenceEvent {
            slot_index: desc.slot_index,
            seq_tag: desc.seq_tag,
            confirmed: true,
        });
        Ok(())
    }

    fn poll_fence(&mut self) -> Option<GpuFenceEvent> {
        self.pending_fences.pop_front()
    }
}

/// Couples [`GgufDmaStreamer`] (NVMe/File -> IOMMU/slab ring) directly to
/// [`crate::quant_matmul`] SIMD quantized inference (`matvec_q4_0_fast`,
/// `matvec_q8_0_fast`, `matvec_q4_k_fast`), supporting both GPU-VRAM direct matvec
/// and out-of-core row-wise streaming dot evaluation with zero full-tensor host copies.
pub struct GgufDirectMatvecEngine {
    streamer: GgufDmaStreamer,
}

impl GgufDirectMatvecEngine {
    const STREAMING_ROW_SENTINEL_VA: u64 = 0x1_0000_0000;

    pub const fn new() -> Self {
        Self {
            streamer: GgufDmaStreamer::new(),
        }
    }

    /// Out-of-core row-wise `matvec` over a `Read + Seek` GGUF source using a 2-slot [`DmaSlabRing`].
    pub fn stream_matvec_file<R: Read + Seek>(
        &mut self,
        planner: &GgufSlabPlanner,
        tensor_name: &str,
        x: &[f32],
        reader: R,
        slab_bytes: u64,
    ) -> Result<DirectMatvecResult, GgufStreamError> {
        let mut ring = DmaSlabRing::new(2, slab_bytes, 0x5000_0000)?;
        let mut broker = SequentialSlabBroker::new(0x4000_0000);
        let mut source = FileDmaReader::new(reader).map_err(|e| GgufStreamError::Io(e.to_string()))?;
        self.matvec_streaming_rows(planner, tensor_name, x, &mut ring, &mut broker, &mut source)
    }

    /// Streams `tensor_name` via `GgufDmaStreamer` straight into `gpu` VRAM (`dst_gpu_va_base`)
    /// with zero CPU bounce bytes, then evaluates `quant_matmul::{matvec_q4_0_fast,
    /// matvec_q8_0_fast, matvec_q4_k_fast}` directly over the VRAM-resident bytes.
    #[cfg(test)]
    pub fn matvec_via_vram<R, I, S, G>(
        &mut self,
        planner: &GgufSlabPlanner,
        tensor_name: &str,
        dst_gpu_va_base: u64,
        x: &[f32],
        ring: &mut R,
        iommu: &mut I,
        nvme: &mut S,
        gpu: &mut G,
    ) -> Result<DirectMatvecResult, GgufStreamError>
    where
        R: DmaSlabRingAdapter,
        I: IommuClientBroker,
        S: NvmeDmaSource,
        G: GpuVramAperture,
    {
        let info = planner
            .gguf()
            .get_tensor(tensor_name)
            .ok_or_else(|| GgufError::TensorNotFound(tensor_name.to_string()))?
            .clone();
        let (rows, cols, row_bytes) = validate_matvec_shape(&info, x)?;
        let len_bytes =
            usize::try_from(info.byte_size).map_err(|_| GgufStreamError::Overflow)?;

        let stream = self.streamer.stream_tensor(
            planner,
            tensor_name,
            dst_gpu_va_base,
            ring,
            iommu,
            nvme,
            gpu,
        )?;
        let vram_bytes = gpu.vram_slice(dst_gpu_va_base, len_bytes)?;
        let (output, peak_host_row_scratch_bytes) =
            eval_vram_matvec(info.ggml_type, vram_bytes, rows, cols, row_bytes, x)?;

        Ok(DirectMatvecResult {
            output,
            stats: DirectMatvecStats {
                stream,
                rows,
                cols,
                ggml_type: info.ggml_type,
                peak_host_row_scratch_bytes,
                cpu_full_tensor_copies: 0,
            },
        })
    }

    /// Streams `tensor_name` out-of-core through the double-buffered `DmaSlabRing` and
    /// evaluates each matrix row directly from the slab payload using `quant_matmul`'s
    /// SIMD/scalar dot kernels (`dot_q4_0_q8_0`, `dot_q8_0_q8_0`, `dot_q4_k_q8_0`),
    /// never allocating full-tensor host weight storage or full-tensor VRAM.
    pub fn matvec_streaming_rows<R, I, S>(
        &mut self,
        planner: &GgufSlabPlanner,
        tensor_name: &str,
        x: &[f32],
        ring: &mut R,
        iommu: &mut I,
        nvme: &mut S,
    ) -> Result<DirectMatvecResult, GgufStreamError>
    where
        R: DmaSlabRingAdapter,
        I: IommuClientBroker,
        S: NvmeDmaSource,
    {
        let info = planner
            .gguf()
            .get_tensor(tensor_name)
            .ok_or_else(|| GgufError::TensorNotFound(tensor_name.to_string()))?
            .clone();
        let (rows, cols, row_bytes) = validate_matvec_shape(&info, x)?;

        let mut sink = RowWiseMatvecSink::new(
            info.ggml_type,
            rows,
            cols,
            row_bytes,
            info.byte_size,
            x,
        )?;
        let stream = self.streamer.stream_tensor(
            planner,
            tensor_name,
            Self::STREAMING_ROW_SENTINEL_VA,
            ring,
            iommu,
            nvme,
            &mut sink,
        )?;
        if sink.rows_completed != rows
            || !sink.pending_row.is_empty()
            || sink.expected_tensor_offset != info.byte_size
        {
            return Err(GgufStreamError::OutOfBounds);
        }

        Ok(DirectMatvecResult {
            output: sink.out,
            stats: DirectMatvecStats {
                stream,
                rows,
                cols,
                ggml_type: info.ggml_type,
                peak_host_row_scratch_bytes: sink.peak_row_scratch_bytes,
                cpu_full_tensor_copies: 0,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf_loader::{GgufBuilder, GgufValue};
    use crate::quant_matmul::{
        self, BlockQ4_0, BlockQ4_K, BlockQ8_0, QK4_0, QK8_0, QK_K,
    };
    use std::io::Cursor;

    fn gen_f32(len: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let unit = ((s & 0xFFFF) as f32) / 32768.0 - 1.0;
            out.push(unit * 1.75);
        }
        out
    }

    #[test]
    fn planner_enforces_page_alignment_and_quant_block_boundaries() {
        let q4_0_bytes = vec![0x3Cu8; Q4_0_BLOCK_BYTES * 300]; // 5400 B (spans pages, non-4K len)
        let q8_0_bytes = vec![0xA5u8; Q8_0_BLOCK_BYTES * 400]; // 13600 B
        let q4_k_bytes = vec![0x5Au8; Q4_K_BLOCK_BYTES * 40]; // 5760 B
        let f32_bytes = vec![0u8; 4 * 1024];
        let f16_bytes = vec![0u8; 2 * 1024];

        let gguf_bytes = GgufBuilder::new(3)
            .with_alignment(64)
            .add_metadata("general.architecture", GgufValue::String("llama".into()))
            .add_metadata("general.alignment", GgufValue::Uint32(64))
            .add_tensor("w.q4_0", vec![32, 300], GgmlType::Q4_0, q4_0_bytes)
            .add_tensor("w.q8_0", vec![32, 400], GgmlType::Q8_0, q8_0_bytes)
            .add_tensor("w.q4_k", vec![256, 40], GgmlType::Q4_K, q4_k_bytes)
            .add_tensor("w.f32", vec![1024], GgmlType::F32, f32_bytes)
            .add_tensor("w.f16", vec![1024], GgmlType::F16, f16_bytes)
            .build();

        // Parse header prefix only (truncate tensor data out of header slice).
        let parsed = GgufFile::parse(&gguf_bytes).unwrap();
        let header_only = &gguf_bytes[..parsed.data_offset];
        let planner =
            GgufSlabPlanner::from_gguf_header_bytes(header_only, gguf_bytes.len() as u64, 8192)
                .unwrap();

        for (name, expected_block_bytes) in [
            ("w.q4_0", Q4_0_BLOCK_BYTES),
            ("w.q8_0", Q8_0_BLOCK_BYTES),
            ("w.q4_k", Q4_K_BLOCK_BYTES),
            ("w.f32", 4),
            ("w.f16", 2),
        ] {
            let plan = planner.plan_tensor(name, 0x1_0000_0000).unwrap();
            assert_eq!(plan.block_bytes, expected_block_bytes);
            assert!(plan.chunks.len() >= 1);
            let mut covered = 0u64;
            let mut blocks_covered = 0u64;
            for c in &plan.chunks {
                assert_eq!(c.nvme_file_offset % PAGE_BYTES, 0);
                assert_eq!(c.nvme_read_bytes % PAGE_BYTES, 0);
                assert!(c.nvme_read_bytes <= 8192);
                assert_eq!(c.tensor_offset, covered);
                assert_eq!(c.payload_bytes % expected_block_bytes as u64, 0);
                assert!(!c.starts_mid_block);
                assert!(!c.ends_mid_block);
                covered += c.payload_bytes;
                blocks_covered += c.complete_blocks_added;
            }
            assert_eq!(covered, plan.total_bytes);
            assert_eq!(blocks_covered, plan.total_blocks);
        }

        // Single-page (4096 B) slab with Sector512 alignment also keeps blocks whole.
        let sector_planner = GgufSlabPlanner::from_gguf_header_bytes(
            header_only,
            gguf_bytes.len() as u64,
            PAGE_BYTES,
        )
        .unwrap();
        let q4k_plan = sector_planner.plan_tensor("w.q4_k", 0x2_0000_0000).unwrap();
        assert!(q4k_plan
            .chunks
            .iter()
            .all(|c| !c.starts_mid_block && !c.ends_mid_block && c.nvme_file_offset % 512 == 0));
    }

    #[test]
    fn streams_gguf_v3_q4_0_and_q8_0_through_double_buffered_ring_with_bit_exact_quant_matmul_parity(
    ) {
        let rows = 72usize;
        let cols = 256usize; // 8 Q4_0 / Q8_0 blocks per row, 1 Q4_K super-block per row.
        let w_f32 = gen_f32(rows * cols, 0xA11C_E5EA_1234_5678);
        let x = gen_f32(cols, 0xBEEF_CAFE_9876_5432);

        let w_q4_blocks = quant_matmul::quantize_q4_0(&w_f32).unwrap();
        let w_q8_blocks = quant_matmul::quantize_q8_0(&w_f32).unwrap();
        let w_q4k_blocks = quant_matmul::quantize_q4_k(&w_f32).unwrap();

        let w_q4_bytes: Vec<u8> = w_q4_blocks.iter().flat_map(|b| b.to_bytes()).collect();
        let w_q8_bytes: Vec<u8> = w_q8_blocks.iter().flat_map(|b| b.to_bytes()).collect();
        let w_q4k_bytes: Vec<u8> = w_q4k_blocks.iter().flat_map(|b| b.to_bytes()).collect();

        // Notice 64B GGUF alignment (non-4KiB tensor offsets) and >8 KiB payloads so every tensor
        // wraps across multiple 8 KiB ring slabs.
        let gguf_bytes = GgufBuilder::new(3)
            .with_alignment(64)
            .add_metadata("general.architecture", GgufValue::String("zebra-test".into()))
            .add_metadata("general.alignment", GgufValue::Uint32(64))
            .add_tensor(
                "blk.0.attn_q.weight",
                vec![cols as u64, rows as u64],
                GgmlType::Q4_0,
                w_q4_bytes.clone(),
            )
            .add_tensor(
                "blk.0.attn_k.weight",
                vec![cols as u64, rows as u64],
                GgmlType::Q8_0,
                w_q8_bytes.clone(),
            )
            .add_tensor(
                "blk.0.ffn_gate.weight",
                vec![cols as u64, rows as u64],
                GgmlType::Q4_K,
                w_q4k_bytes.clone(),
            )
            .build();

        // Parse ONLY a small header prefix (never passes full tensor blob to planner).
        let header_probe_len = 1024usize.min(gguf_bytes.len());
        let slab_bytes = 8192u64;
        let planner = GgufSlabPlanner::from_gguf_header_bytes(
            &gguf_bytes[..header_probe_len],
            gguf_bytes.len() as u64,
            slab_bytes,
        )
        .unwrap();

        // Double-buffered ring: only 2 x 8 KiB slabs = 16 KiB total RAM for any tensor size.
        let mut ring = DmaSlabRing::new(2, slab_bytes, 0x5000_0000).unwrap();
        let mut iommu = SimulatedIommuBroker::new(0x4000_0000);
        let mut nvme = SimulatedNvmeReader::new(Cursor::new(&gguf_bytes)).unwrap();
        let vram_base = 0x1_0000_0000u64;
        let total_vram = w_q4_bytes.len() + w_q8_bytes.len() + w_q4k_bytes.len();
        let mut gpu = SimulatedGpuVram::new(vram_base, total_vram);
        let mut streamer = GgufDmaStreamer::new();

        let q4_vram_off = 0usize;
        let q8_vram_off = w_q4_bytes.len();
        let q4k_vram_off = q8_vram_off + w_q8_bytes.len();

        let st_q4 = streamer
            .stream_tensor(
                &planner,
                "blk.0.attn_q.weight",
                vram_base + q4_vram_off as u64,
                &mut ring,
                &mut iommu,
                &mut nvme,
                &mut gpu,
            )
            .unwrap();
        let st_q8 = streamer
            .stream_tensor(
                &planner,
                "blk.0.attn_k.weight",
                vram_base + q8_vram_off as u64,
                &mut ring,
                &mut iommu,
                &mut nvme,
                &mut gpu,
            )
            .unwrap();
        let st_q4k = streamer
            .stream_tensor(
                &planner,
                "blk.0.ffn_gate.weight",
                vram_base + q4k_vram_off as u64,
                &mut ring,
                &mut iommu,
                &mut nvme,
                &mut gpu,
            )
            .unwrap();

        // Verify zero bounce bytes and true double-buffered NVMe+GPU overlap.
        assert_eq!(st_q4.cpu_bounce_bytes, 0);
        assert_eq!(st_q8.cpu_bounce_bytes, 0);
        assert_eq!(st_q4k.cpu_bounce_bytes, 0);
        assert!(st_q8.chunks_streamed >= 3);
        assert!(st_q8.overlap_steps >= 1);
        assert!(st_q8.max_nvme_gpu_overlap >= 1);
        assert_eq!(ring.free_count(), 2);
        assert_eq!(ring.active_loans(), 0);
        assert_eq!(ring.quarantined_count(), 0);

        // Verify all emitted 0xC7B5 descriptors had monotonic seq_tags and valid engine class.
        assert_eq!(nvme.file_len(), gguf_bytes.len() as u64);
        assert_eq!(planner.slab_bytes(), slab_bytes);
        for w in gpu.copy_descriptors.windows(2) {
            assert_eq!(w[0].engine_class, 0xC7B5);
            assert!(w[1].seq_tag > w[0].seq_tag);
        }

        // Bit-exact raw byte parity in GPU VRAM.
        let vram_q4 = gpu.slice(q4_vram_off, w_q4_bytes.len()).unwrap();
        let vram_q8 = gpu.slice(q8_vram_off, w_q8_bytes.len()).unwrap();
        let vram_q4k = gpu.slice(q4k_vram_off, w_q4k_bytes.len()).unwrap();
        assert_eq!(vram_q4, w_q4_bytes.as_slice());
        assert_eq!(vram_q8, w_q8_bytes.as_slice());
        assert_eq!(vram_q4k, w_q4k_bytes.as_slice());

        // Bit-exact dequantization & dot-product / matvec parity with `quant_matmul`.
        let streamed_q4_blocks = BlockQ4_0::vec_from_bytes(vram_q4).unwrap();
        let streamed_q8_blocks = BlockQ8_0::vec_from_bytes(vram_q8).unwrap();
        let streamed_q4k_blocks = BlockQ4_K::vec_from_bytes(vram_q4k).unwrap();

        let ref_deq_q4 = quant_matmul::dequantize_q4_0(&w_q4_blocks);
        let gpu_deq_q4 = quant_matmul::dequantize_q4_0(&streamed_q4_blocks);
        assert_eq!(
            ref_deq_q4.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            gpu_deq_q4.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        let ref_deq_q8 = quant_matmul::dequantize_q8_0(&w_q8_blocks);
        let gpu_deq_q8 = quant_matmul::dequantize_q8_0(&streamed_q8_blocks);
        assert_eq!(
            ref_deq_q8.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            gpu_deq_q8.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        let ref_deq_q4k = quant_matmul::dequantize_q4_k(&w_q4k_blocks);
        let gpu_deq_q4k = quant_matmul::dequantize_q4_k(&streamed_q4k_blocks);
        assert_eq!(
            ref_deq_q4k.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            gpu_deq_q4k.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        // Dot product and fast matvec bit-exact parity.
        let blocks_per_row_q4 = cols / QK4_0;
        let blocks_per_row_q8 = cols / QK8_0;
        let blocks_per_row_q4k = cols / QK_K;
        let x_q8 = quant_matmul::quantize_q8_0(&x).unwrap();

        let d_q4_ref = quant_matmul::dot_q4_0_f32(&w_q4_blocks[..blocks_per_row_q4], &x).unwrap();
        let d_q4_gpu =
            quant_matmul::dot_q4_0_f32(&streamed_q4_blocks[..blocks_per_row_q4], &x).unwrap();
        assert_eq!(d_q4_ref.to_bits(), d_q4_gpu.to_bits());

        let d_q8_ref = quant_matmul::dot_q8_0_q8_0(&w_q8_blocks[..blocks_per_row_q8], &x_q8).unwrap();
        let d_q8_gpu =
            quant_matmul::dot_q8_0_q8_0(&streamed_q8_blocks[..blocks_per_row_q8], &x_q8).unwrap();
        assert_eq!(d_q8_ref.to_bits(), d_q8_gpu.to_bits());

        let d_q4k_ref =
            quant_matmul::dot_q4_k_f32(&w_q4k_blocks[..blocks_per_row_q4k], &x).unwrap();
        let d_q4k_gpu =
            quant_matmul::dot_q4_k_f32(&streamed_q4k_blocks[..blocks_per_row_q4k], &x).unwrap();
        assert_eq!(d_q4k_ref.to_bits(), d_q4k_gpu.to_bits());

        let mut mv_q4_ref = vec![0.0f32; rows];
        let mut mv_q4_gpu = vec![0.0f32; rows];
        quant_matmul::matvec_q4_0_fast(&w_q4_blocks, &x, rows, cols, &mut mv_q4_ref).unwrap();
        quant_matmul::matvec_q4_0_fast(&streamed_q4_blocks, &x, rows, cols, &mut mv_q4_gpu).unwrap();
        assert_eq!(
            mv_q4_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            mv_q4_gpu.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        let mut mv_q8_ref = vec![0.0f32; rows];
        let mut mv_q8_gpu = vec![0.0f32; rows];
        quant_matmul::matvec_q8_0_fast(&w_q8_blocks, &x, rows, cols, &mut mv_q8_ref).unwrap();
        quant_matmul::matvec_q8_0_fast(&streamed_q8_blocks, &x, rows, cols, &mut mv_q8_gpu).unwrap();
        assert_eq!(
            mv_q8_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            mv_q8_gpu.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn contiguous_slab_reassembly_handles_straddling_quant_blocks_bit_exactly() {
        // Construct a GGUF file whose data_offset is 4080 (16 bytes before a 4 KiB page edge),
        // forcing a 34-byte Q8_0 block to span slab 0 [4080..4096) and slab 1 [4096..4114).
        let cols = 32usize;
        let rows = 150usize; // 150 * 34 = 5100 bytes (> 4096)
        let w_f32 = gen_f32(rows * cols, 0x7777_8888_9999_AAAA);
        let w_q8_blocks = quant_matmul::quantize_q8_0(&w_f32).unwrap();
        let w_q8_bytes: Vec<u8> = w_q8_blocks.iter().flat_map(|b| b.to_bytes()).collect();

        // Build GGUF with alignment=16 and exact metadata padding so `data_offset == 4080`.
        let mut pad_len = 3900usize;
        let gguf_bytes = loop {
            let candidate = GgufBuilder::new(3)
                .with_alignment(16)
                .add_metadata("general.alignment", GgufValue::Uint32(16))
                .add_metadata("pad.key", GgufValue::String("p".repeat(pad_len)))
                .add_tensor(
                    "split.q8",
                    vec![cols as u64, rows as u64],
                    GgmlType::Q8_0,
                    w_q8_bytes.clone(),
                )
                .build();
            let d_off = GgufFile::parse(&candidate).unwrap().data_offset;
            if d_off % (PAGE_BYTES as usize) == 4080 {
                break candidate;
            }
            assert!(d_off < 4080, "overshot 4080: data_offset={d_off}");
            pad_len += 16;
        };
        let parsed = GgufFile::parse(&gguf_bytes).unwrap();
        let remainder_in_page = (PAGE_BYTES as usize) - (parsed.data_offset % PAGE_BYTES as usize);
        assert!(
            remainder_in_page < Q8_0_BLOCK_BYTES,
            "expected remainder < 34B, got {remainder_in_page} (data_offset={})",
            parsed.data_offset
        );

        let planner_strict = GgufSlabPlanner::from_gguf_header_bytes(
            &gguf_bytes[..parsed.data_offset],
            gguf_bytes.len() as u64,
            PAGE_BYTES,
        )
        .unwrap()
        .with_nvme_alignment(NvmeReadAlignment::Page4096)
        .with_block_boundary_policy(BlockBoundaryPolicy::StrictWholeBlocks);
        assert!(matches!(
            planner_strict.plan_tensor("split.q8", 0x1_0000_0000),
            Err(GgufStreamError::SlabTooSmallForAlignedBlock { .. })
        ));

        let planner = planner_strict
            .with_block_boundary_policy(BlockBoundaryPolicy::ContiguousSlabReassembly);
        let plan = planner.plan_tensor("split.q8", 0x1_0000_0000).unwrap();
        assert!(plan.chunks[0].ends_mid_block);
        assert!(plan.chunks[1].starts_mid_block);

        let mut ring = DmaSlabRing::new(2, PAGE_BYTES, 0x5000_0000).unwrap();
        let mut iommu = SimulatedIommuBroker::new(0x4000_0000);
        let mut nvme = SimulatedNvmeReader::new(Cursor::new(&gguf_bytes)).unwrap();
        let mut gpu = SimulatedGpuVram::new(0x1_0000_0000, w_q8_bytes.len());
        let mut streamer = GgufDmaStreamer::new();

        let stats = streamer
            .stream_tensor(
                &planner,
                "split.q8",
                0x1_0000_0000,
                &mut ring,
                &mut iommu,
                &mut nvme,
                &mut gpu,
            )
            .unwrap();
        assert_eq!(stats.complete_blocks_streamed, rows as u64);
        assert_eq!(gpu.vram, w_q8_bytes);

        let streamed = BlockQ8_0::vec_from_bytes(&gpu.vram).unwrap();
        assert_eq!(
            quant_matmul::dequantize_q8_0(&streamed),
            quant_matmul::dequantize_q8_0(&w_q8_blocks)
        );
    }

    #[test]
    fn direct_matvec_engine_q4_0_q8_0_q4_k_bit_exact_through_2x8k_slab_ring() {
        // Multi-row matrices > 8 KiB each across all three quantized formats (`Q4_0`, `Q8_0`,
        // `Q4_K`), using non-multiple-of-4 row counts and 64 B GGUF alignment so tensors
        // span multiple slabs in a 2 x 8 KiB double-buffered ring.
        let cols = 512usize;
        let rows_q4 = 97usize; // 97 * 16 * 18 = 27,936 B (4 slabs)
        let rows_q8 = 65usize; // 65 * 16 * 34 = 35,360 B (5 slabs)
        let rows_q4k = 73usize; // 73 * 2 * 144 = 21,024 B (3 slabs)

        let w_q4_f32 = gen_f32(rows_q4 * cols, 0x1111_2222_3333_4444);
        let w_q8_f32 = gen_f32(rows_q8 * cols, 0x5555_6666_7777_8888);
        let w_q4k_f32 = gen_f32(rows_q4k * cols, 0x9999_AAAA_BBBB_CCCC);
        let x = gen_f32(cols, 0xCAFE_F00D_1234_ABCD);

        let w_q4_blocks = quant_matmul::quantize_q4_0(&w_q4_f32).unwrap();
        let w_q8_blocks = quant_matmul::quantize_q8_0(&w_q8_f32).unwrap();
        let w_q4k_blocks = quant_matmul::quantize_q4_k(&w_q4k_f32).unwrap();

        let w_q4_bytes: Vec<u8> = w_q4_blocks.iter().flat_map(|b| b.to_bytes()).collect();
        let w_q8_bytes: Vec<u8> = w_q8_blocks.iter().flat_map(|b| b.to_bytes()).collect();
        let w_q4k_bytes: Vec<u8> = w_q4k_blocks.iter().flat_map(|b| b.to_bytes()).collect();

        let mut ref_q4 = vec![0.0f32; rows_q4];
        let mut ref_q8 = vec![0.0f32; rows_q8];
        let mut ref_q4k = vec![0.0f32; rows_q4k];
        quant_matmul::matvec_q4_0_fast(&w_q4_blocks, &x, rows_q4, cols, &mut ref_q4).unwrap();
        quant_matmul::matvec_q8_0_fast(&w_q8_blocks, &x, rows_q8, cols, &mut ref_q8).unwrap();
        quant_matmul::matvec_q4_k_fast(&w_q4k_blocks, &x, rows_q4k, cols, &mut ref_q4k).unwrap();

        let gguf_bytes = GgufBuilder::new(3)
            .with_alignment(64)
            .add_metadata("general.architecture", GgufValue::String("zebra-direct".into()))
            .add_metadata("general.alignment", GgufValue::Uint32(64))
            .add_tensor(
                "blk.0.attn_q.weight",
                vec![cols as u64, rows_q4 as u64],
                GgmlType::Q4_0,
                w_q4_bytes.clone(),
            )
            .add_tensor(
                "blk.0.attn_k.weight",
                vec![cols as u64, rows_q8 as u64],
                GgmlType::Q8_0,
                w_q8_bytes.clone(),
            )
            .add_tensor(
                "blk.0.ffn_gate.weight",
                vec![cols as u64, rows_q4k as u64],
                GgmlType::Q4_K,
                w_q4k_bytes.clone(),
            )
            .build();

        let parsed_hdr_end = GgufFile::parse(&gguf_bytes).unwrap().data_offset;
        let slab_bytes = 8192u64;
        let planner = GgufSlabPlanner::from_gguf_header_bytes(
            &gguf_bytes[..parsed_hdr_end],
            gguf_bytes.len() as u64,
            slab_bytes,
        )
        .unwrap();

        let mut ring = DmaSlabRing::new(2, slab_bytes, 0x5000_0000).unwrap();
        let mut iommu = SimulatedIommuBroker::new(0x4000_0000);
        let mut nvme = SimulatedNvmeReader::new(Cursor::new(&gguf_bytes)).unwrap();
        let vram_base = 0x1_0000_0000u64;
        let total_vram = w_q4_bytes.len() + w_q8_bytes.len() + w_q4k_bytes.len();
        let mut gpu = SimulatedGpuVram::new(vram_base, total_vram);
        let mut engine = GgufDirectMatvecEngine::new();

        // 1. Direct NVMe -> 2x8 KiB Slab Ring -> 0xC7B5 GPU VRAM -> quant_matmul::*_fast.
        let vram_q4 = engine
            .matvec_via_vram(
                &planner,
                "blk.0.attn_q.weight",
                vram_base,
                &x,
                &mut ring,
                &mut iommu,
                &mut nvme,
                &mut gpu,
            )
            .unwrap();
        let vram_q8 = engine
            .matvec_via_vram(
                &planner,
                "blk.0.attn_k.weight",
                vram_base + w_q4_bytes.len() as u64,
                &x,
                &mut ring,
                &mut iommu,
                &mut nvme,
                &mut gpu,
            )
            .unwrap();
        let vram_q4k = engine
            .matvec_via_vram(
                &planner,
                "blk.0.ffn_gate.weight",
                vram_base + (w_q4_bytes.len() + w_q8_bytes.len()) as u64,
                &x,
                &mut ring,
                &mut iommu,
                &mut nvme,
                &mut gpu,
            )
            .unwrap();

        for (res, expected, min_chunks) in [
            (&vram_q4, &ref_q4, 4usize),
            (&vram_q8, &ref_q8, 5usize),
            (&vram_q4k, &ref_q4k, 3usize),
        ] {
            assert_eq!(res.stats.stream.cpu_bounce_bytes, 0);
            assert_eq!(res.stats.cpu_full_tensor_copies, 0);
            assert_eq!(res.stats.peak_host_row_scratch_bytes, 0);
            assert!(res.stats.stream.chunks_streamed >= min_chunks);
            assert!(res.stats.stream.overlap_steps >= 1);
            assert_eq!(
                res.output.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }

        // 2. Out-of-core / row-wise streaming dot evaluation straight from the 2x8 KiB slab ring.
        let row_q4 = engine
            .matvec_streaming_rows(
                &planner,
                "blk.0.attn_q.weight",
                &x,
                &mut ring,
                &mut iommu,
                &mut nvme,
            )
            .unwrap();
        let row_q8 = engine
            .matvec_streaming_rows(
                &planner,
                "blk.0.attn_k.weight",
                &x,
                &mut ring,
                &mut iommu,
                &mut nvme,
            )
            .unwrap();
        let row_q4k = engine
            .matvec_streaming_rows(
                &planner,
                "blk.0.ffn_gate.weight",
                &x,
                &mut ring,
                &mut iommu,
                &mut nvme,
            )
            .unwrap();

        for (res, expected, row_bytes) in [
            (&row_q4, &ref_q4, (cols / QK4_0) * Q4_0_BLOCK_BYTES),
            (&row_q8, &ref_q8, (cols / QK8_0) * Q8_0_BLOCK_BYTES),
            (&row_q4k, &ref_q4k, (cols / QK_K) * Q4_K_BLOCK_BYTES),
        ] {
            assert_eq!(res.stats.stream.cpu_bounce_bytes, 0);
            assert_eq!(res.stats.cpu_full_tensor_copies, 0);
            assert!(res.stats.peak_host_row_scratch_bytes <= row_bytes);
            assert!(res.stats.stream.overlap_steps >= 1);
            assert_eq!(
                res.output.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }

        assert_eq!(ring.free_count(), 2);
        assert_eq!(ring.active_loans(), 0);
        assert_eq!(ring.quarantined_count(), 0);
    }

    #[test]
    fn direct_matvec_engine_streams_wide_rows_larger_than_slab_and_quarantines_faults() {
        // Each Q8_0 row is 4096 weights = 128 blocks * 34 B = 4352 B (> 4096 B slab!).
        let cols = 4096usize;
        let rows = 5usize;
        let row_bytes = (cols / QK8_0) * Q8_0_BLOCK_BYTES;
        assert!(row_bytes > PAGE_BYTES as usize);

        let w_f32 = gen_f32(rows * cols, 0xABCD_1234_5678_90EF);
        let x = gen_f32(cols, 0x0F1E_2D3C_4B5A_6978);
        let w_blocks = quant_matmul::quantize_q8_0(&w_f32).unwrap();
        let w_bytes: Vec<u8> = w_blocks.iter().flat_map(|b| b.to_bytes()).collect();
        let mut expected = vec![0.0f32; rows];
        quant_matmul::matvec_q8_0_fast(&w_blocks, &x, rows, cols, &mut expected).unwrap();

        let gguf_bytes = GgufBuilder::new(3)
            .with_alignment(64)
            .add_metadata("general.alignment", GgufValue::Uint32(64))
            .add_tensor(
                "wide.q8",
                vec![cols as u64, rows as u64],
                GgmlType::Q8_0,
                w_bytes.clone(),
            )
            .build();
        let hdr_end = GgufFile::parse(&gguf_bytes).unwrap().data_offset;
        let planner = GgufSlabPlanner::from_gguf_header_bytes(
            &gguf_bytes[..hdr_end],
            gguf_bytes.len() as u64,
            PAGE_BYTES,
        )
        .unwrap();

        let mut ring = DmaSlabRing::new(2, PAGE_BYTES, 0x5000_0000).unwrap();
        let mut iommu = SimulatedIommuBroker::new(0x4000_0000);
        let mut nvme = SimulatedNvmeReader::new(Cursor::new(&gguf_bytes)).unwrap();
        let mut engine = GgufDirectMatvecEngine::new();

        let res = engine
            .matvec_streaming_rows(&planner, "wide.q8", &x, &mut ring, &mut iommu, &mut nvme)
            .unwrap();
        assert_eq!(res.stats.stream.cpu_bounce_bytes, 0);
        assert_eq!(res.stats.cpu_full_tensor_copies, 0);
        assert!(res.stats.peak_host_row_scratch_bytes <= row_bytes);
        assert!(res.stats.peak_host_row_scratch_bytes < w_bytes.len());
        assert_eq!(
            res.output.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        // Wrong vector length fails before touching any slab or DMA slot.
        let err_dim = engine
            .matvec_streaming_rows(
                &planner,
                "wide.q8",
                &x[..cols - 32],
                &mut ring,
                &mut iommu,
                &mut nvme,
            )
            .unwrap_err();
        assert!(matches!(err_dim, GgufStreamError::Gguf(GgufError::DimensionMismatch { .. })));
        assert_eq!(ring.free_count(), 2);

        // Corrupted CQE CID during streaming matvec quarantines slot 0 fail-closed.
        nvme.corrupt_next_cid = true;
        let err_cqe = engine
            .matvec_streaming_rows(&planner, "wide.q8", &x, &mut ring, &mut iommu, &mut nvme)
            .unwrap_err();
        assert_eq!(err_cqe, GgufStreamError::CompletionMismatch);
        assert_eq!(ring.quarantined_count(), 1);
        assert_eq!(ring.quarantined_loans(), 1);
    }

    #[test]
    fn streamer_quarantines_faulty_cqe_and_uncertain_iommu_without_corrupting_vram() {
        let w_q4_bytes = vec![0x77u8; Q4_0_BLOCK_BYTES * 600]; // 10,800 B -> multiple 8 KiB chunks
        let gguf_bytes = GgufBuilder::new(3)
            .with_alignment(64)
            .add_metadata("general.alignment", GgufValue::Uint32(64))
            .add_tensor("w.q4", vec![32, 600], GgmlType::Q4_0, w_q4_bytes.clone())
            .build();
        let parsed = GgufFile::parse(&gguf_bytes).unwrap();
        let planner = GgufSlabPlanner::from_gguf_header_bytes(
            &gguf_bytes[..parsed.data_offset],
            gguf_bytes.len() as u64,
            8192,
        )
        .unwrap();

        // Fault 1: corrupted NVMe CQE CID quarantines slot 0 and prevents VRAM write.
        let mut ring = DmaSlabRing::new(2, 8192, 0x5000_0000).unwrap();
        let mut iommu = SimulatedIommuBroker::new(0x4000_0000);
        let mut nvme = SimulatedNvmeReader::new(Cursor::new(&gguf_bytes)).unwrap();
        nvme.corrupt_next_cid = true;
        let mut gpu = SimulatedGpuVram::new(0x1_0000_0000, w_q4_bytes.len());
        let mut streamer = GgufDmaStreamer::new();

        let err = streamer
            .stream_tensor(
                &planner,
                "w.q4",
                0x1_0000_0000,
                &mut ring,
                &mut iommu,
                &mut nvme,
                &mut gpu,
            )
            .unwrap_err();
        assert_eq!(err, GgufStreamError::CompletionMismatch);
        assert_eq!(ring.slot_state(0).unwrap(), SlabState::Quarantined);
        assert_eq!(gpu.copy_descriptors.len(), 0);
        assert!(gpu.vram.iter().all(|&b| b == 0));

        // Fault 2: UNCERTAIN IOMMU return quarantines slot 0 and aborts fail-closed.
        let mut ring2 = DmaSlabRing::new(2, 8192, 0x5000_0000).unwrap();
        let mut iommu2 = SimulatedIommuBroker::new(0x4000_0000);
        iommu2.uncertain_next_return = true;
        let mut nvme2 = SimulatedNvmeReader::new(Cursor::new(&gguf_bytes)).unwrap();
        let mut gpu2 = SimulatedGpuVram::new(0x1_0000_0000, w_q4_bytes.len());
        let err2 = streamer
            .stream_tensor(
                &planner,
                "w.q4",
                0x1_0000_0000,
                &mut ring2,
                &mut iommu2,
                &mut nvme2,
                &mut gpu2,
            )
            .unwrap_err();
        assert_eq!(err2, GgufStreamError::UncertainIommuFlush);
        assert_eq!(ring2.slot_state(0).unwrap(), SlabState::Quarantined);
    }
}
