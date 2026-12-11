// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Alienware x17 NVIDIA RTX 3070 (`GA104`, `sm_86`) GPUDirect Storage, Compute
//! Dispatch, and `VK_SEXOS_surface` Swapchain Pacing.
//!
//! Pure `#![no_std]` + `alloc` (`#![forbid(unsafe_code)]`) hardware contract and
//! state machine layer. It encodes deterministic `0xC7B5` (`AMPERE_DMA_COPY_B` CE2)
//! zero-copy NVMe/`dma_lend` IOMMU-arena → VRAM descriptors, `0xC7C0` (`AMPERE_COMPUTE_B`)
//! `sm_86` QMD v03_00 + `sex-satin`/`sex-bobbin` root-table dispatches with 64-bit
//! timeline semaphores, and `VK_SEXOS_surface` acquire/present pacing without touching
//! raw pointers or hardware MMIO directly.

#![forbid(unsafe_code)]

use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;
use sex_satin::{
    push::{self, ComputeSetup, Push},
    qmd::{self, Launch, Qmd},
    root::{self, Root},
};

// ═══════════════════════════════════════════════════════════════════════════
// Shared Hardware & Wire Constants (GA104 / SexOS)
// ═══════════════════════════════════════════════════════════════════════════

/// NVIDIA Ampere Copy Engine B class (`AMPERE_DMA_COPY_B`, CE2 on RTX 3070 GA104).
pub const CE2_CLASS: u32 = push::AMPERE_DMA_COPY_B;
/// NVIDIA Ampere Compute B class (`AMPERE_COMPUTE_B`, `sm_86` on RTX 3070 GA104).
pub const COMPUTE_CLASS: u32 = push::AMPERE_COMPUTE_B;
/// NVIDIA Ampere GPFIFO Channel class (`AMPERE_CHANNEL_GPFIFO_A`).
pub const CHANNEL_CLASS: u32 = push::AMPERE_CHANNEL_GPFIFO_A;

/// Architectural page alignment for IOMMU/`dma_lend` arenas and GDDR6 targets.
pub const PAGE_BYTES: u64 = 4096;
/// Wire contract version matching `sex_pdx::gpu_direct::WIRE_VERSION_V1`.
pub const WIRE_VERSION_V1: u8 = 1;
/// 49-bit Ampere GPU virtual address upper bound (exclusive).
pub const CE_VA_LIMIT: u64 = 1u64 << 49;
/// 40-bit QMD / compute semaphore VA upper bound (exclusive).
pub const COMPUTE_VA_LIMIT: u64 = 1u64 << 40;

// ═══════════════════════════════════════════════════════════════════════════
// 1. GPUDirect Storage (`0xC7B5` CE2) NVMe / IOMMU-Arena → VRAM
// ═══════════════════════════════════════════════════════════════════════════

/// Minimum single GPUDirect Storage transfer size (4 KiB).
pub const MIN_GDS_TRANSFER_BYTES: u64 = 4 * 1024;
/// Maximum single GPUDirect Storage transfer size (64 MiB).
pub const MAX_GDS_TRANSFER_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum `dma_lend` IOMMU staging window (128 MiB).
pub const MAX_DMA_LEND_WINDOW_BYTES: u64 = 128 * 1024 * 1024;
/// Maximum concurrent in-flight CE2 GPUDirect Storage transfers.
pub const MAX_IN_FLIGHT_GDS: usize = 64;
/// Maximum 48-bit NVMe LBA supported by the PDX wire format.
pub const MAX_WIRE_LBA: u64 = (1u64 << 48) - 1;

/// Schedule transfer asynchronously on `0xC7B5` CE2 without stalling graphics.
pub const GDS_FLAG_CE2_ASYNC: u8 = 1 << 0;
/// Bypass GPU L2 cache allocation (streaming multi-GB LLM weights / textures).
pub const GDS_FLAG_BYPASS_L2: u8 = 1 << 1;
/// Emit a 64-bit CE2 release semaphore immediately after the final GDDR6 write.
pub const GDS_FLAG_FENCE_AFTER: u8 = 1 << 2;
/// Mask of all valid GPUDirect Storage request flags.
pub const GDS_FLAGS_VALID_MASK: u8 = GDS_FLAG_CE2_ASYNC | GDS_FLAG_BYPASS_L2 | GDS_FLAG_FENCE_AFTER;

// `clc7b5.h` method offsets and LAUNCH_DMA bitfields.
const NVC7B5_SET_SEMAPHORE_A: u32 = 0x0240;
const NVC7B5_LAUNCH_DMA: u32 = 0x0300;
const NVC7B5_OFFSET_IN_UPPER: u32 = 0x0400;
const NVC7B5_PITCH_IN: u32 = 0x0410;
const NVC7B5_LINE_LENGTH_IN: u32 = 0x0418;

const CE_TRANSFER_NON_PIPELINED: u32 = 2;
const CE_FLUSH_ENABLE: u32 = 1 << 2;
const CE_SEMAPHORE_RELEASE_ONE_WORD: u32 = 1 << 3;
const CE_INTERRUPT_NON_BLOCKING: u32 = 2 << 5;
const CE_SRC_LAYOUT_PITCH: u32 = 1 << 7;
const CE_DST_LAYOUT_PITCH: u32 = 1 << 8;
const CE_MULTI_LINE_ENABLE: u32 = 1 << 9;
const CE_DISABLE_PLC: u32 = 1 << 26;
const CE_SEMAPHORE_PAYLOAD_TWO_WORD: u32 = 1 << 27;

const SEC_OP_INC_METHOD: u32 = 1;

/// Errors returned by GPUDirect Storage descriptor validation, encoding, and fence tracking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdsError {
    InvalidLoanObject,
    InvalidLimits,
    UnalignedAddress,
    UnalignedLength,
    TransferSizeOutOfBounds,
    LoanWindowExceeded,
    GpuVaOutOfBounds,
    InvalidSectorSize,
    LbaOverflow,
    UnknownFlags,
    Overlap,
    QueueFull,
    ZeroFenceValue,
    NonMonotonicFence,
    UnknownFence,
    InvalidWireVersion,
    ReservedBitsNonZero,
    SegmentUnrepresentable,
}

/// Pinned IOMMU/`dma_lend` staging window visible to GA104 `0xC7B5` CE2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IommuArenaWindow {
    /// Non-zero `dma_lend` loan object identifier.
    pub loan_object: u32,
    /// Page-aligned 49-bit GPU VA base mapped to the IOMMU staging window.
    pub gpu_va_base: u64,
    /// Window length in bytes (`<= 128 MiB`, page-aligned).
    pub window_bytes: u64,
}

impl IommuArenaWindow {
    /// Validate and construct an IOMMU staging arena descriptor.
    pub fn new(loan_object: u32, gpu_va_base: u64, window_bytes: u64) -> Result<Self, GdsError> {
        if loan_object == 0 {
            return Err(GdsError::InvalidLoanObject);
        }
        if gpu_va_base == 0 || gpu_va_base % PAGE_BYTES != 0 {
            return Err(GdsError::UnalignedAddress);
        }
        if window_bytes < MIN_GDS_TRANSFER_BYTES
            || window_bytes > MAX_DMA_LEND_WINDOW_BYTES
            || window_bytes % PAGE_BYTES != 0
        {
            return Err(GdsError::LoanWindowExceeded);
        }
        let end = gpu_va_base
            .checked_add(window_bytes)
            .ok_or(GdsError::GpuVaOutOfBounds)?;
        if end > CE_VA_LIMIT {
            return Err(GdsError::GpuVaOutOfBounds);
        }
        Ok(Self {
            loan_object,
            gpu_va_base,
            window_bytes,
        })
    }

    /// Resolve a slice `(offset, byte_len)` inside this IOMMU arena to its source GPU VA.
    pub fn resolve_src_va(&self, offset: u64, byte_len: u64) -> Result<u64, GdsError> {
        if offset % PAGE_BYTES != 0 {
            return Err(GdsError::UnalignedAddress);
        }
        if byte_len == 0 || byte_len % PAGE_BYTES != 0 {
            return Err(GdsError::UnalignedLength);
        }
        let end = offset
            .checked_add(byte_len)
            .ok_or(GdsError::LoanWindowExceeded)?;
        if end > self.window_bytes {
            return Err(GdsError::LoanWindowExceeded);
        }
        self.gpu_va_base
            .checked_add(offset)
            .ok_or(GdsError::GpuVaOutOfBounds)
    }
}

/// Zero-copy NVMe → IOMMU-arena → GA104 GDDR6 VRAM transfer descriptor (`0xC7B5` CE2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdsTransferDescriptor {
    pub loan_object: u32,
    pub arena_offset: u64,
    pub src_iommu_va: u64,
    pub dst_vram_va: u64,
    pub byte_len: u64,
    pub start_lba: u64,
    pub sector_size: u16,
    pub flags: u8,
    /// 8-byte aligned 49-bit GPU VA where CE2 writes the 64-bit completion fence.
    pub fence_va: u64,
    /// Non-zero 64-bit fence value written by CE2 on completion.
    pub fence_value: u64,
}

impl GdsTransferDescriptor {
    /// Validate alignment, LBA range, 49-bit GPU VAs, and non-overlapping ranges.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        arena: &IommuArenaWindow,
        arena_offset: u64,
        dst_vram_va: u64,
        byte_len: u64,
        start_lba: u64,
        sector_size: u16,
        flags: u8,
        fence_va: u64,
        fence_value: u64,
    ) -> Result<Self, GdsError> {
        if flags & !GDS_FLAGS_VALID_MASK != 0 {
            return Err(GdsError::UnknownFlags);
        }
        if sector_size != 512 && sector_size != 4096 {
            return Err(GdsError::InvalidSectorSize);
        }
        if byte_len < MIN_GDS_TRANSFER_BYTES || byte_len > MAX_GDS_TRANSFER_BYTES {
            return Err(GdsError::TransferSizeOutOfBounds);
        }
        let src_iommu_va = arena.resolve_src_va(arena_offset, byte_len)?;

        if dst_vram_va == 0 || dst_vram_va % PAGE_BYTES != 0 {
            return Err(GdsError::UnalignedAddress);
        }
        let dst_end = dst_vram_va
            .checked_add(byte_len)
            .ok_or(GdsError::GpuVaOutOfBounds)?;
        if dst_end > CE_VA_LIMIT {
            return Err(GdsError::GpuVaOutOfBounds);
        }

        if fence_va == 0 || fence_va % 8 != 0 {
            return Err(GdsError::UnalignedAddress);
        }
        let fence_end = fence_va.checked_add(8).ok_or(GdsError::GpuVaOutOfBounds)?;
        if fence_end > CE_VA_LIMIT {
            return Err(GdsError::GpuVaOutOfBounds);
        }
        if fence_value == 0 {
            return Err(GdsError::ZeroFenceValue);
        }

        if ranges_overlap(src_iommu_va, byte_len, dst_vram_va, byte_len)
            || ranges_overlap(src_iommu_va, byte_len, fence_va, 8)
            || ranges_overlap(dst_vram_va, byte_len, fence_va, 8)
        {
            return Err(GdsError::Overlap);
        }

        if start_lba > MAX_WIRE_LBA {
            return Err(GdsError::LbaOverflow);
        }
        let sectors = byte_len / u64::from(sector_size);
        let lba_end = start_lba
            .checked_add(sectors)
            .ok_or(GdsError::LbaOverflow)?;
        if lba_end > MAX_WIRE_LBA + 1 {
            return Err(GdsError::LbaOverflow);
        }

        Ok(Self {
            loan_object: arena.loan_object,
            arena_offset,
            src_iommu_va,
            dst_vram_va,
            byte_len,
            start_lba,
            sector_size,
            flags,
            fence_va,
            fence_value,
        })
    }

    /// True if the transfer carries the L2 bypass hint for bulk streaming reads.
    pub const fn bypasses_l2(&self) -> bool {
        (self.flags & GDS_FLAG_BYPASS_L2) != 0
    }

    /// True if the transfer runs asynchronously on `0xC7B5` CE2.
    pub const fn is_async_ce2(&self) -> bool {
        (self.flags & GDS_FLAG_CE2_ASYNC) != 0
    }

    /// Encode the PDX 3×`u64` request wire format (`sex_pdx::gpu_direct::StorageToVramRequest`).
    pub fn encode_pdx_words(&self) -> [u64; 3] {
        let offset_pages = self.arena_offset / PAGE_BYTES;
        let len_pages = self.byte_len / PAGE_BYTES;
        let sector_4k: u64 = if self.sector_size == 4096 { 1 } else { 0 };
        let arg0 = (u64::from(self.loan_object) << 32)
            | ((offset_pages & 0xFFFF) << 16)
            | (((len_pages - 1) & 0x3FFF) << 2)
            | (sector_4k << 1);
        let arg1 = self.dst_vram_va;
        let arg2 = (u64::from(WIRE_VERSION_V1) << 56)
            | (u64::from(self.flags) << 48)
            | (self.start_lba & MAX_WIRE_LBA);
        [arg0, arg1, arg2]
    }

    /// Encode the `0xC7B5` (`AMPERE_DMA_COPY_B`) pushbuffer method stream and GPFIFO entry.
    ///
    /// When `push_va` is provided (4-byte aligned, `< 1 << 40`), also returns the
    /// validated 8-byte GPFIFO segment entry.
    pub fn encode_c7b5_push(
        &self,
        bind_object: bool,
        nonblocking_irq: bool,
        push_va: Option<u64>,
    ) -> Result<C7b5PushPacket, GdsError> {
        let mut words = Vec::with_capacity(24);
        let inc = |m, c| push::header(SEC_OP_INC_METHOD, push::SUBC_COPY, m, c);

        if bind_object {
            words.push(inc(push::method::SET_OBJECT, 1));
            words.push(CE2_CLASS);
        }

        // Program 64-bit semaphore target & payload (NVC7B5_SET_SEMAPHORE_A..PAYLOAD_UPPER).
        words.push(inc(NVC7B5_SET_SEMAPHORE_A, 4));
        words.push((self.fence_va >> 32) as u32);
        words.push(self.fence_va as u32);
        words.push(self.fence_value as u32);
        words.push((self.fence_value >> 32) as u32);

        // Source (IOMMU arena) and destination (GDDR6 VRAM) GPU VAs.
        words.push(inc(NVC7B5_OFFSET_IN_UPPER, 4));
        words.push((self.src_iommu_va >> 32) as u32);
        words.push(self.src_iommu_va as u32);
        words.push((self.dst_vram_va >> 32) as u32);
        words.push(self.dst_vram_va as u32);

        // Use 1D pitch for <= 4 MiB or 2D 4 KiB-line pitch for larger bulk chunks
        // so single-line counters remain comfortably within hardware limits.
        let (line_len, line_count, multi_line) = if self.byte_len <= 4 * 1024 * 1024 {
            (self.byte_len as u32, 1u32, false)
        } else {
            let lines = (self.byte_len / PAGE_BYTES) as u32;
            (PAGE_BYTES as u32, lines, true)
        };

        if multi_line {
            words.push(inc(NVC7B5_PITCH_IN, 4));
            words.push(line_len);
            words.push(line_len);
            words.push(line_len);
            words.push(line_count);
        } else {
            words.push(inc(NVC7B5_LINE_LENGTH_IN, 1));
            words.push(line_len);
        }

        let mut launch = CE_TRANSFER_NON_PIPELINED
            | CE_FLUSH_ENABLE
            | CE_SRC_LAYOUT_PITCH
            | CE_DST_LAYOUT_PITCH
            | CE_DISABLE_PLC;
        if multi_line {
            launch |= CE_MULTI_LINE_ENABLE;
        }
        if (self.flags & GDS_FLAG_FENCE_AFTER) != 0 || self.fence_value != 0 {
            launch |= CE_SEMAPHORE_RELEASE_ONE_WORD | CE_SEMAPHORE_PAYLOAD_TWO_WORD;
        }
        if nonblocking_irq {
            launch |= CE_INTERRUPT_NON_BLOCKING;
        }

        words.push(inc(NVC7B5_LAUNCH_DMA, 1));
        words.push(launch);

        let gp_fifo_entry = match push_va {
            Some(va) => Some(
                push::try_gp_entry(va, words.len() as u32)
                    .ok_or(GdsError::SegmentUnrepresentable)?,
            ),
            None => None,
        };

        Ok(C7b5PushPacket {
            words,
            gp_fifo_entry,
            fence_value: self.fence_value,
            bypass_l2: self.bypasses_l2(),
        })
    }
}

/// Encoded `0xC7B5` CE2 pushbuffer packet ready for GPFIFO submission.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct C7b5PushPacket {
    pub words: Vec<u32>,
    pub gp_fifo_entry: Option<u64>,
    pub fence_value: u64,
    pub bypass_l2: bool,
}

/// Completion state of a tracked `0xC7B5` CE2 GPUDirect Storage transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum GdsTransferStatus {
    Ok = 0,
    InvalidRequest = 1,
    NvmeIoError = 2,
    IommuFault = 3,
    CopyEngineFault = 4,
    Timeout = 5,
    LoanRevoked = 6,
}

/// Completion receipt produced once `0xC7B5` CE2 writes the 64-bit fence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdsCompletionReceipt {
    pub loan_object: u32,
    pub status: GdsTransferStatus,
    pub bytes_transferred: u64,
    pub ce_fence_value: u64,
    pub elapsed_us: u32,
}

impl GdsCompletionReceipt {
    /// Encode into the 3×`u64` PDX completion wire layout (`StorageToVramCompletion`).
    pub fn encode_pdx_words(&self) -> [u64; 3] {
        let arg0 = (u64::from(self.loan_object) << 32) | u64::from(self.elapsed_us);
        let arg1 = self.ce_fence_value;
        let arg2 = (u64::from(WIRE_VERSION_V1) << 56)
            | (u64::from(self.status as u8) << 48)
            | (self.bytes_transferred & MAX_WIRE_LBA);
        [arg0, arg1, arg2]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct InFlightCe2Transfer {
    desc: GdsTransferDescriptor,
    submitted_at_us: u64,
}

/// Bounded in-flight `0xC7B5` CE2 transfer & 64-bit fence tracker.
///
/// Enforces monotonic 64-bit fence progression, guards against active destination
/// overlap or loan exhaustion (`MAX_IN_FLIGHT_GDS = 64`), and retires IOMMU loan
/// pins in fence order (never prematurely releasing an in-flight loan).
#[derive(Clone, Debug)]
pub struct Ce2FenceTracker {
    next_fence: u64,
    completed_fence: u64,
    in_flight: VecDeque<InFlightCe2Transfer>,
    max_in_flight: usize,
    total_bytes_completed: u64,
    faulted: bool,
}

impl Default for Ce2FenceTracker {
    fn default() -> Self {
        Self::new(MAX_IN_FLIGHT_GDS)
    }
}

impl Ce2FenceTracker {
    /// Create a new CE2 fence tracker with capacity `max_in_flight` (`1..=64`).
    pub fn new(max_in_flight: usize) -> Self {
        let cap = max_in_flight.clamp(1, MAX_IN_FLIGHT_GDS);
        Self {
            next_fence: 1,
            completed_fence: 0,
            in_flight: VecDeque::with_capacity(cap),
            max_in_flight: cap,
            total_bytes_completed: 0,
            faulted: false,
        }
    }

    pub fn next_fence_value(&self) -> u64 {
        self.next_fence
    }

    pub fn completed_fence(&self) -> u64 {
        self.completed_fence
    }

    pub fn in_flight_count(&self) -> usize {
        self.in_flight.len()
    }

    pub fn total_bytes_completed(&self) -> u64 {
        self.total_bytes_completed
    }

    pub fn is_faulted(&self) -> bool {
        self.faulted
    }

    /// Allocate the next monotonic 64-bit fence value for a descriptor.
    pub fn allocate_fence(&mut self) -> Result<u64, GdsError> {
        let val = self.next_fence;
        self.next_fence = self
            .next_fence
            .checked_add(1)
            .ok_or(GdsError::NonMonotonicFence)?;
        Ok(val)
    }

    /// Submit a validated descriptor to the in-flight CE2 tracker.
    ///
    /// Rejects duplicate/non-monotonic fence values, capacity exhaustion, or
    /// destination VRAM overlap with any already in-flight transfer.
    pub fn submit(
        &mut self,
        desc: GdsTransferDescriptor,
        submitted_at_us: u64,
    ) -> Result<u64, GdsError> {
        if self.faulted {
            return Err(GdsError::InvalidLimits);
        }
        if self.in_flight.len() >= self.max_in_flight {
            return Err(GdsError::QueueFull);
        }
        if desc.fence_value == 0 {
            return Err(GdsError::ZeroFenceValue);
        }
        let min_fence = self
            .in_flight
            .back()
            .map_or(self.completed_fence, |last| last.desc.fence_value);
        if desc.fence_value <= min_fence {
            return Err(GdsError::NonMonotonicFence);
        }
        if self.in_flight.iter().any(|active| {
            ranges_overlap(
                active.desc.dst_vram_va,
                active.desc.byte_len,
                desc.dst_vram_va,
                desc.byte_len,
            )
        }) {
            return Err(GdsError::Overlap);
        }
        if desc.fence_value >= self.next_fence {
            self.next_fence = desc.fence_value.saturating_add(1);
        }
        self.in_flight.push_back(InFlightCe2Transfer {
            desc,
            submitted_at_us,
        });
        Ok(desc.fence_value)
    }

    /// Observe the hardware 64-bit CE2 fence value and retire all completed transfers.
    pub fn poll_fence(&mut self, observed_fence: u64, now_us: u64) -> Vec<GdsCompletionReceipt> {
        if observed_fence <= self.completed_fence {
            return Vec::new();
        }
        let mut completed = Vec::new();
        while let Some(front) = self.in_flight.front() {
            if front.desc.fence_value > observed_fence {
                break;
            }
            let item = self.in_flight.pop_front().unwrap();
            let elapsed = now_us.saturating_sub(item.submitted_at_us);
            let elapsed_us = u32::try_from(elapsed).unwrap_or(u32::MAX);
            self.total_bytes_completed = self
                .total_bytes_completed
                .saturating_add(item.desc.byte_len);
            self.completed_fence = item.desc.fence_value;
            completed.push(GdsCompletionReceipt {
                loan_object: item.desc.loan_object,
                status: GdsTransferStatus::Ok,
                bytes_transferred: item.desc.byte_len,
                ce_fence_value: item.desc.fence_value,
                elapsed_us,
            });
        }
        completed
    }

    /// Check whether any in-flight transfer has exceeded `timeout_us` without completing.
    ///
    /// On timeout, quarantines the tracker (`faulted = true`) and drains timed-out
    /// receipts with `GdsTransferStatus::Timeout` while preserving safety visibility.
    pub fn expire_timeouts(&mut self, now_us: u64, timeout_us: u64) -> Vec<GdsCompletionReceipt> {
        let mut timed_out = Vec::new();
        let has_expired = self
            .in_flight
            .iter()
            .any(|item| now_us.saturating_sub(item.submitted_at_us) >= timeout_us);
        if !has_expired {
            return timed_out;
        }
        self.faulted = true;
        while let Some(item) = self.in_flight.pop_front() {
            let elapsed = u32::try_from(now_us.saturating_sub(item.submitted_at_us))
                .unwrap_or(u32::MAX);
            timed_out.push(GdsCompletionReceipt {
                loan_object: item.desc.loan_object,
                status: GdsTransferStatus::Timeout,
                bytes_transferred: 0,
                ce_fence_value: item.desc.fence_value,
                elapsed_us: elapsed,
            });
        }
        timed_out
    }

    /// Fail all in-flight transfers explicitly on a hardware/IOMMU fault.
    pub fn abort_on_fault(
        &mut self,
        status: GdsTransferStatus,
        now_us: u64,
    ) -> Vec<GdsCompletionReceipt> {
        self.faulted = true;
        let mut failed = Vec::new();
        while let Some(item) = self.in_flight.pop_front() {
            let elapsed = u32::try_from(now_us.saturating_sub(item.submitted_at_us))
                .unwrap_or(u32::MAX);
            failed.push(GdsCompletionReceipt {
                loan_object: item.desc.loan_object,
                status,
                bytes_transferred: 0,
                ce_fence_value: item.desc.fence_value,
                elapsed_us: elapsed,
            });
        }
        failed
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// 2. `sm_86` Compute Launch Descriptor & QMD Builder (`sex-satin` / `sex-bobbin`)
// ═══════════════════════════════════════════════════════════════════════════

/// GA104 (`sm_86`) architectural limits for compute launches.
pub const SM86_MAX_THREADS_PER_CTA: u32 = 1024;
pub const SM86_MAX_REGS_PER_THREAD: u32 = 255;
pub const SM86_MAX_BARRIERS: u32 = 16;
pub const SM86_MAX_SHARED_BYTES: u32 = qmd::MAX_SHARED;
pub const SM86_MAX_GRID_YZ: u32 = 65_535;
pub const SM86_ROOT_BYTES: u32 = 0x280;
pub const SM86_PUSH_MAX_BYTES: u32 = 128;
pub const SM86_MAX_BINDINGS: u32 = 32;
pub const SM86_SCRATCH_TPC_ALIGN: u64 = 0x8000;
pub const GA104_NON_THROTTLED_MAX_SM: u32 = 0xff;

// `clc7c0qmd.h` QMDv03_00 64-bit release structure size.
const QMD_RELEASE_STRUCTURE_TWO_WORDS: u64 = 2;

// `clc7c0.h` 64-bit report semaphore methods (for queue-level acquire/release).
const NVC7C0_SET_REPORT_SEMAPHORE_PAYLOAD_LOWER: u32 = 0x0158;
const NVC7C0_REPORT_SEMAPHORE_OP_RELEASE: u32 = 0;
const NVC7C0_REPORT_SEMAPHORE_OP_ACQUIRE: u32 = 1;
const NVC7C0_REPORT_SEMAPHORE_AWAKEN_ENABLE: u32 = 1 << 2;
const NVC7C0_REPORT_SEMAPHORE_SIZE_TWO_WORDS: u32 = 2 << 3;

/// Errors returned while validating or building an `sm_86` compute QMD & pushbuffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComputeLaunchError {
    UnalignedProgram,
    EmptyProgram,
    ProgramOutOfBounds,
    InvalidRegisters,
    InvalidBlockDim,
    InvalidGridDim,
    SharedMemoryExceeded,
    TooManyBarriers,
    InvalidScratch,
    InvalidRootAddress,
    MissingRequiredBinding(u32),
    DuplicateBinding(u32),
    InvalidBinding(u32),
    UnalignedStorageBuffer(u32),
    PushConstantsTooLarge,
    InvalidExtraConstantBuffer(u32),
    InvalidSemaphoreAddress,
    ZeroSemaphoreValue,
    OverlappingBuffers,
    Qmd(qmd::Error),
    Push(push::Error),
    Root(root::Error),
    SegmentUnrepresentable,
}

/// Metadata describing a compiled `sex-bobbin` (`sm_86`) / `sex-satin` kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sm86KernelDesc {
    /// 256-byte aligned 40-bit GPU VA where the `sm_86` SASS machine code is uploaded.
    pub program_va: u64,
    /// Size of the compiled machine code in bytes (non-zero, 4-byte aligned).
    pub program_bytes: u32,
    /// General-purpose 32-bit registers per thread (`1..=255`).
    pub regs_per_thread: u32,
    /// Workgroup (CTA) dimensions `[x, y, z]` (`x*y*z <= 1024`).
    pub local_size: [u32; 3],
    /// Static/dynamic shared memory per CTA in bytes (`<= 48 KiB`).
    pub shared_bytes: u32,
    /// Named barriers used by the kernel (`0..=16`).
    pub barriers: u32,
    /// Descriptor set 0 storage buffer bindings required by the shader (`0..32`).
    pub required_bindings: Vec<u32>,
    /// Number of push constant bytes read by the kernel (`0..=128`, multiple of 4).
    pub push_constant_bytes: u32,
}

/// One storage buffer descriptor bound into Satin's root table (set 0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StorageBufferBinding {
    pub binding: u32,
    /// 16-byte aligned 49-bit GPU virtual address (Bobbin uses 128-bit loads).
    pub gpu_va: u64,
    pub byte_size: u32,
}

/// Optional extra constant buffer binding (`cb1..cb7`, CB0 is Satin's root table).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExtraConstantBuffer {
    /// Constant buffer slot (`1..=7`).
    pub index: u32,
    /// 256-byte aligned 49-bit GPU virtual address.
    pub gpu_va: u64,
    /// Size in bytes (rounded up to 16-byte granularity in QMD, `1..=65536`).
    pub byte_size: u32,
}

/// 64-bit timeline semaphore wait (`ACQUIRE`) or signal (`RELEASE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimelineSemaphoreOp {
    /// 8-byte aligned 40-bit GPU virtual address of the 64-bit semaphore word.
    pub gpu_va: u64,
    /// Non-zero 64-bit timeline value.
    pub value: u64,
    /// Emit `FE_SYSMEMBAR` / system memory flush before releasing.
    pub sysmem_bar: bool,
    /// Set `AWAKEN_ENABLE` on pushbuffer semaphore release (ignored on QMD release).
    pub awaken: bool,
}

/// Complete launch specification for one `sm_86` compute dispatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sm86ComputeLaunchDesc {
    pub kernel: Sm86KernelDesc,
    /// Dispatch grid dimensions `[x, y, z]` (`x >= 1`, `1 <= y,z <= 65535`).
    pub groups: [u32; 3],
    /// 256-byte aligned GPU VA for Satin's 640-byte (`0x280`) root constant table.
    pub root_va: u64,
    /// 256-byte aligned 40-bit GPU VA for the 256-byte QMD v03_00.
    pub qmd_va: u64,
    /// 4 KiB-aligned GPU VA for per-TPC shader local memory (scratch).
    pub scratch_va: u64,
    /// Scratch stride per TPC (multiple of 32 KiB, `> 0`).
    pub scratch_per_tpc: u64,
    /// Number of TPCs covered by the scratch allocation (GA104 RTX 3070 = 20 TPCs).
    pub tpc_count: u32,
    /// Storage buffers bound at set 0.
    pub bindings: Vec<StorageBufferBinding>,
    /// Push constant words written at `abi::PUSH` (`<= 32` dwords / 128 bytes).
    pub push_constants: Vec<u32>,
    /// Optional extra constant buffers (`1..=7`).
    pub extra_cbufs: Vec<ExtraConstantBuffer>,
    /// Pre-dispatch 64-bit timeline semaphore acquires (e.g. wait for CE2 GDS copy).
    pub waits: Vec<TimelineSemaphoreOp>,
    /// Post-dispatch 64-bit timeline semaphore signal encoded into QMD `RELEASE0`.
    pub signal: Option<TimelineSemaphoreOp>,
    /// Emit `COMPUTE_SETUP` preamble before `SEND_PCAS_A`.
    pub emit_compute_setup: bool,
}

/// Built `sm_86` dispatch: 256B QMD v03_00, 640B Satin root table, and `0xC7C0` pushbuffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuiltComputeDispatch {
    pub qmd: Qmd,
    pub root_words: [u32; root::WORDS],
    pub push_words: Vec<u32>,
    pub gp_fifo_entry: Option<u64>,
    pub signal: Option<TimelineSemaphoreOp>,
}

impl BuiltComputeDispatch {
    /// Serialize the 256-byte QMD v03_00 to little-endian bytes.
    pub fn qmd_bytes(&self) -> [u8; qmd::QMD_BYTES] {
        self.qmd.bytes()
    }

    /// Serialize the 640-byte (`0x280`) Satin root constant table to little-endian bytes.
    pub fn root_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(root::WORDS * 4);
        for w in self.root_words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }
}

/// Validate launch inputs and build the `sm_86` QMD v03_00, Satin root constant buffer,
/// and `0xC7C0` pushbuffer method stream.
pub fn build_sm86_compute_dispatch(
    desc: &Sm86ComputeLaunchDesc,
    push_va: Option<u64>,
) -> Result<BuiltComputeDispatch, ComputeLaunchError> {
    validate_kernel_and_dims(desc)?;
    let root = build_root_table(desc)?;
    let qmd = build_qmd_v03_00(desc)?;
    let push_words = build_c7c0_pushbuffer(desc, &root, &qmd)?;

    let gp_fifo_entry = match push_va {
        Some(va) => Some(
            push::try_gp_entry(va, push_words.len() as u32)
                .ok_or(ComputeLaunchError::SegmentUnrepresentable)?,
        ),
        None => None,
    };

    Ok(BuiltComputeDispatch {
        qmd,
        root_words: root.0,
        push_words,
        gp_fifo_entry,
        signal: desc.signal,
    })
}

fn validate_kernel_and_dims(desc: &Sm86ComputeLaunchDesc) -> Result<(), ComputeLaunchError> {
    let k = &desc.kernel;
    if k.program_va == 0 || k.program_va % 256 != 0 {
        return Err(ComputeLaunchError::UnalignedProgram);
    }
    if k.program_bytes == 0 || k.program_bytes % 4 != 0 {
        return Err(ComputeLaunchError::EmptyProgram);
    }
    let prog_end = k
        .program_va
        .checked_add(u64::from(k.program_bytes))
        .ok_or(ComputeLaunchError::ProgramOutOfBounds)?;
    if prog_end > COMPUTE_VA_LIMIT {
        return Err(ComputeLaunchError::ProgramOutOfBounds);
    }
    if k.regs_per_thread == 0 || k.regs_per_thread > SM86_MAX_REGS_PER_THREAD {
        return Err(ComputeLaunchError::InvalidRegisters);
    }
    if k.local_size.contains(&0) {
        return Err(ComputeLaunchError::InvalidBlockDim);
    }
    let threads = k
        .local_size
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(u64::from(d)));
    if !matches!(threads, Some(1..=1024)) {
        return Err(ComputeLaunchError::InvalidBlockDim);
    }
    if desc.groups[0] == 0
        || desc.groups[1] == 0
        || desc.groups[2] == 0
        || desc.groups[1] > SM86_MAX_GRID_YZ
        || desc.groups[2] > SM86_MAX_GRID_YZ
    {
        return Err(ComputeLaunchError::InvalidGridDim);
    }
    if k.shared_bytes > SM86_MAX_SHARED_BYTES {
        return Err(ComputeLaunchError::SharedMemoryExceeded);
    }
    if k.barriers > SM86_MAX_BARRIERS {
        return Err(ComputeLaunchError::TooManyBarriers);
    }
    if k.push_constant_bytes > SM86_PUSH_MAX_BYTES || k.push_constant_bytes % 4 != 0 {
        return Err(ComputeLaunchError::PushConstantsTooLarge);
    }

    if desc.root_va == 0
        || desc.root_va % 256 != 0
        || desc
            .root_va
            .checked_add(u64::from(SM86_ROOT_BYTES))
            .is_none_or(|end| end > CE_VA_LIMIT)
    {
        return Err(ComputeLaunchError::InvalidRootAddress);
    }
    if desc.qmd_va == 0
        || desc.qmd_va % 256 != 0
        || desc
            .qmd_va
            .checked_add(qmd::QMD_BYTES as u64)
            .is_none_or(|end| end > COMPUTE_VA_LIMIT)
    {
        return Err(ComputeLaunchError::InvalidRootAddress);
    }

    let scratch_bytes = desc
        .scratch_per_tpc
        .checked_mul(u64::from(desc.tpc_count))
        .ok_or(ComputeLaunchError::InvalidScratch)?;
    if desc.tpc_count == 0
        || desc.scratch_per_tpc == 0
        || desc.scratch_per_tpc % SM86_SCRATCH_TPC_ALIGN != 0
        || desc.scratch_per_tpc >= COMPUTE_VA_LIMIT
        || desc.scratch_va == 0
        || desc.scratch_va % PAGE_BYTES != 0
        || desc
            .scratch_va
            .checked_add(scratch_bytes)
            .is_none_or(|end| end > CE_VA_LIMIT)
    {
        return Err(ComputeLaunchError::InvalidScratch);
    }

    // Ensure program, root, qmd, and scratch do not overlap.
    let windows = [
        (k.program_va, u64::from(k.program_bytes)),
        (desc.root_va, u64::from(SM86_ROOT_BYTES)),
        (desc.qmd_va, qmd::QMD_BYTES as u64),
        (desc.scratch_va, scratch_bytes),
    ];
    for (i, &(a_start, a_len)) in windows.iter().enumerate() {
        for &(b_start, b_len) in windows.iter().skip(i + 1) {
            if ranges_overlap(a_start, a_len, b_start, b_len) {
                return Err(ComputeLaunchError::OverlappingBuffers);
            }
        }
    }

    for wait in &desc.waits {
        validate_semaphore_op(wait)?;
    }
    if let Some(sig) = &desc.signal {
        validate_semaphore_op(sig)?;
    }
    Ok(())
}

fn validate_semaphore_op(op: &TimelineSemaphoreOp) -> Result<(), ComputeLaunchError> {
    if op.gpu_va == 0
        || op.gpu_va % 8 != 0
        || op
            .gpu_va
            .checked_add(8)
            .is_none_or(|end| end > COMPUTE_VA_LIMIT)
    {
        return Err(ComputeLaunchError::InvalidSemaphoreAddress);
    }
    if op.value == 0 {
        return Err(ComputeLaunchError::ZeroSemaphoreValue);
    }
    Ok(())
}

fn build_root_table(desc: &Sm86ComputeLaunchDesc) -> Result<Root, ComputeLaunchError> {
    let mut root = Root::default();
    root.set_groups(desc.groups);

    let mut seen = [false; SM86_MAX_BINDINGS as usize];
    for b in &desc.bindings {
        if b.binding >= SM86_MAX_BINDINGS {
            return Err(ComputeLaunchError::InvalidBinding(b.binding));
        }
        if seen[b.binding as usize] {
            return Err(ComputeLaunchError::DuplicateBinding(b.binding));
        }
        if b.gpu_va == 0 || b.gpu_va % 16 != 0 {
            return Err(ComputeLaunchError::UnalignedStorageBuffer(b.binding));
        }
        if b.gpu_va
            .checked_add(u64::from(b.byte_size))
            .is_none_or(|end| end > CE_VA_LIMIT)
        {
            return Err(ComputeLaunchError::InvalidBinding(b.binding));
        }
        seen[b.binding as usize] = true;
        root.set_buffer(b.binding, b.gpu_va, b.byte_size)
            .map_err(ComputeLaunchError::Root)?;
    }

    for &req in &desc.kernel.required_bindings {
        if req >= SM86_MAX_BINDINGS {
            return Err(ComputeLaunchError::InvalidBinding(req));
        }
        if !seen[req as usize] {
            return Err(ComputeLaunchError::MissingRequiredBinding(req));
        }
    }

    let push_bytes = desc.push_constants.len() * 4;
    if push_bytes > SM86_PUSH_MAX_BYTES as usize
        || push_bytes < desc.kernel.push_constant_bytes as usize
    {
        return Err(ComputeLaunchError::PushConstantsTooLarge);
    }
    if !desc.push_constants.is_empty() {
        root.set_push(0, &desc.push_constants)
            .map_err(ComputeLaunchError::Root)?;
    }

    Ok(root)
}

fn build_qmd_v03_00(desc: &Sm86ComputeLaunchDesc) -> Result<Qmd, ComputeLaunchError> {
    let k = &desc.kernel;
    let mut qmd = qmd::build(&Launch {
        program: k.program_va,
        regs: k.regs_per_thread,
        local_size: k.local_size,
        groups: desc.groups,
        shared_bytes: k.shared_bytes,
        barriers: k.barriers,
        root: desc.root_va,
        root_bytes: SM86_ROOT_BYTES,
        release: None,
    })
    .map_err(ComputeLaunchError::Qmd)?;

    // Install optional extra constant buffers CB1..CB7.
    let mut seen_cb = 0u8;
    for cb in &desc.extra_cbufs {
        if !(1..=7).contains(&cb.index) || (seen_cb & (1 << cb.index)) != 0 {
            return Err(ComputeLaunchError::InvalidExtraConstantBuffer(cb.index));
        }
        if cb.gpu_va == 0
            || cb.gpu_va % 256 != 0
            || cb.byte_size == 0
            || cb.byte_size > 65_536
        {
            return Err(ComputeLaunchError::InvalidExtraConstantBuffer(cb.index));
        }
        let rounded = u64::from(cb.byte_size.div_ceil(16)) * 16;
        if cb
            .gpu_va
            .checked_add(rounded)
            .is_none_or(|end| end > CE_VA_LIMIT)
        {
            return Err(ComputeLaunchError::InvalidExtraConstantBuffer(cb.index));
        }
        seen_cb |= 1 << cb.index;
        qmd.set(qmd::cb_valid(cb.index), 1)
            .map_err(ComputeLaunchError::Qmd)?;
        qmd.set(qmd::cb_addr_lower(cb.index), cb.gpu_va & 0xffff_ffff)
            .map_err(ComputeLaunchError::Qmd)?;
        qmd.set(qmd::cb_addr_upper(cb.index), cb.gpu_va >> 32)
            .map_err(ComputeLaunchError::Qmd)?;
        qmd.set(
            qmd::cb_size_shifted4(cb.index),
            u64::from(cb.byte_size.div_ceil(16)),
        )
        .map_err(ComputeLaunchError::Qmd)?;
    }

    // Encode 64-bit timeline semaphore release directly in QMDv03_00 RELEASE0.
    if let Some(sig) = &desc.signal {
        qmd.set(qmd::RELEASE0_ADDRESS_LOWER, sig.gpu_va & 0xffff_ffff)
            .map_err(ComputeLaunchError::Qmd)?;
        qmd.set(qmd::RELEASE0_ADDRESS_UPPER, sig.gpu_va >> 32)
            .map_err(ComputeLaunchError::Qmd)?;
        qmd.set(qmd::RELEASE0_PAYLOAD_LOWER, sig.value & 0xffff_ffff)
            .map_err(ComputeLaunchError::Qmd)?;
        qmd.set(qmd::RELEASE0_PAYLOAD_UPPER, sig.value >> 32)
            .map_err(ComputeLaunchError::Qmd)?;
        qmd.set(qmd::RELEASE0_STRUCTURE_SIZE, QMD_RELEASE_STRUCTURE_TWO_WORDS)
            .map_err(ComputeLaunchError::Qmd)?;
        qmd.set(
            qmd::RELEASE0_MEMBAR_TYPE,
            if sig.sysmem_bar {
                u64::from(qmd::MEMBAR_FE_SYSMEMBAR)
            } else {
                0
            },
        )
        .map_err(ComputeLaunchError::Qmd)?;
        qmd.set(qmd::RELEASE0_ENABLE, 1)
            .map_err(ComputeLaunchError::Qmd)?;
    }

    Ok(qmd)
}

fn emit_c7c0_semaphore_op(
    push: &mut Push<'_>,
    op: &TimelineSemaphoreOp,
    is_release: bool,
) -> Result<(), ComputeLaunchError> {
    let mut exec = if is_release {
        NVC7C0_REPORT_SEMAPHORE_OP_RELEASE
    } else {
        NVC7C0_REPORT_SEMAPHORE_OP_ACQUIRE
    } | NVC7C0_REPORT_SEMAPHORE_SIZE_TWO_WORDS;
    if is_release && op.awaken {
        exec |= NVC7C0_REPORT_SEMAPHORE_AWAKEN_ENABLE;
    }
    push.inc(
        push::SUBC_COMPUTE,
        NVC7C0_SET_REPORT_SEMAPHORE_PAYLOAD_LOWER,
        &[
            op.value as u32,
            (op.value >> 32) as u32,
            op.gpu_va as u32,
            (op.gpu_va >> 32) as u32,
            exec,
        ],
    )
    .map_err(ComputeLaunchError::Push)
}

fn build_c7c0_pushbuffer(
    desc: &Sm86ComputeLaunchDesc,
    root: &Root,
    qmd: &Qmd,
) -> Result<Vec<u32>, ComputeLaunchError> {
    let capacity = 32 + root::WORDS + qmd::QMD_WORDS + desc.waits.len() * 6 + 16;
    let mut buf = vec![0u32; capacity];
    let mut push = Push::new(&mut buf);

    if desc.emit_compute_setup {
        let scratch_bytes = desc.scratch_per_tpc * u64::from(desc.tpc_count);
        push::compute_setup(
            &mut push,
            &ComputeSetup {
                local_memory: desc.scratch_va,
                local_memory_bytes: scratch_bytes,
                local_per_tpc: desc.scratch_per_tpc,
                max_sm_count: GA104_NON_THROTTLED_MAX_SM,
            },
        )
        .map_err(ComputeLaunchError::Push)?;
    }

    for wait in &desc.waits {
        emit_c7c0_semaphore_op(&mut push, wait, false)?;
    }

    push.immd(
        push::SUBC_COMPUTE,
        push::method::INVALIDATE_SKED_CACHES,
        0,
    )
    .map_err(ComputeLaunchError::Push)?;

    push::upload_inline(&mut push, desc.root_va, &root.0)
        .map_err(ComputeLaunchError::Push)?;
    push::upload_inline(&mut push, desc.qmd_va, &qmd.0)
        .map_err(ComputeLaunchError::Push)?;
    push::dispatch(&mut push, desc.qmd_va).map_err(ComputeLaunchError::Push)?;

    // If awaken interrupt is requested alongside QMD completion, also emit a
    // pushbuffer-level awaken semaphore release after SEND_SIGNALING_PCAS2_B.
    if let Some(sig) = &desc.signal {
        if sig.awaken {
            emit_c7c0_semaphore_op(&mut push, sig, true)?;
        }
    }

    let len = push.len();
    buf.truncate(len);
    Ok(buf)
}

// ═══════════════════════════════════════════════════════════════════════════
// 3. `VK_SEXOS_surface` Swapchain Acquire / Present Pacing State Machine
// ═══════════════════════════════════════════════════════════════════════════

/// Minimum double-buffered swapchain image count.
pub const MIN_SWAPCHAIN_IMAGES: u8 = 2;
/// Maximum supported swapchain image count.
pub const MAX_SWAPCHAIN_IMAGES: u8 = 8;
/// Display plane pitch alignment in bytes.
pub const SCANOUT_STRIDE_ALIGN: u32 = 64;
/// Maximum supported display refresh rate in Hz.
pub const MAX_REFRESH_HZ: u16 = 360;

/// Allow direct zero-copy hardware scanout.
pub const PRESENT_FLAG_DIRECT_SCANOUT: u8 = 1 << 0;
/// Allow tearing (valid only for `Immediate` or `Vrr`).
pub const PRESENT_FLAG_ALLOW_TEARING: u8 = 1 << 1;
/// HDR10 / Linear Rec.2020 mastering metadata updated on this frame.
pub const PRESENT_FLAG_HDR_METADATA_DIRTY: u8 = 1 << 2;
pub const PRESENT_FLAGS_VALID_MASK: u8 =
    PRESENT_FLAG_DIRECT_SCANOUT | PRESENT_FLAG_ALLOW_TEARING | PRESENT_FLAG_HDR_METADATA_DIRTY;

/// Pixel format supported by `VK_SEXOS_surface` and `sexdisplay`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SwapchainFormat {
    Xrgb8888 = 1,
    Argb8888 = 2,
    A2Rgb10 = 3,
    Fp16LinearRec2020 = 4,
}

impl SwapchainFormat {
    pub const ALL_MASK: u8 = 0b0000_1111;

    pub const fn bytes_per_pixel(self) -> u32 {
        match self {
            Self::Xrgb8888 | Self::Argb8888 | Self::A2Rgb10 => 4,
            Self::Fp16LinearRec2020 => 8,
        }
    }

    pub const fn bit_mask(self) -> u8 {
        1 << ((self as u8) - 1)
    }

    pub const fn is_hdr(self) -> bool {
        matches!(self, Self::A2Rgb10 | Self::Fp16LinearRec2020)
    }
}

/// Vulkan present mode for `VK_SEXOS_surface`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PresentMode {
    Immediate = 0,
    Mailbox = 1,
    Fifo = 2,
    Vrr = 3,
}

impl PresentMode {
    pub const ALL_MASK: u8 = 0b0000_1111;

    pub const fn bit_mask(self) -> u8 {
        1 << (self as u8)
    }

    pub const fn allows_tearing(self) -> bool {
        matches!(self, Self::Immediate | Self::Vrr)
    }
}

/// Zero-copy swapchain image memory backing class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ImageBacking {
    DmaLend = 1,
    VramDirect = 2,
}

/// Capabilities advertised by `sexdisplay` for `VK_SEXOS_surface`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfaceCaps {
    pub surface_id: u32,
    pub min_image_count: u8,
    pub max_image_count: u8,
    pub max_width: u16,
    pub max_height: u16,
    pub max_refresh_hz: u16,
    pub min_vrr_refresh_hz: u16,
    pub supported_formats_mask: u8,
    pub supported_present_modes_mask: u8,
    pub supports_direct_scanout: bool,
    pub supports_vram_scanout: bool,
}

impl SurfaceCaps {
    /// Minimum frame interval in microseconds at `max_refresh_hz`.
    pub const fn min_frame_period_us(&self) -> Option<u32> {
        if self.max_refresh_hz == 0 {
            None
        } else {
            Some(1_000_000 / (self.max_refresh_hz as u32))
        }
    }

    /// Maximum VRR frame interval in microseconds at `min_vrr_refresh_hz`.
    pub const fn max_vrr_period_us(&self) -> Option<u32> {
        if self.min_vrr_refresh_hz == 0 {
            None
        } else {
            Some(1_000_000 / (self.min_vrr_refresh_hz as u32))
        }
    }

    pub fn validate(&self) -> Result<(), SwapchainError> {
        if self.surface_id == 0 {
            return Err(SwapchainError::InvalidSurfaceId);
        }
        if self.min_image_count < MIN_SWAPCHAIN_IMAGES
            || self.max_image_count > MAX_SWAPCHAIN_IMAGES
            || self.min_image_count > self.max_image_count
        {
            return Err(SwapchainError::InvalidImageCount);
        }
        if self.max_width == 0
            || self.max_height == 0
            || self.max_width > 8192
            || self.max_height > 4320
        {
            return Err(SwapchainError::InvalidDimensions);
        }
        if self.max_refresh_hz == 0
            || self.max_refresh_hz > MAX_REFRESH_HZ
            || self.min_vrr_refresh_hz > self.max_refresh_hz
        {
            return Err(SwapchainError::InvalidRefreshRate);
        }
        if self.supported_formats_mask == 0
            || (self.supported_formats_mask & !SwapchainFormat::ALL_MASK) != 0
        {
            return Err(SwapchainError::UnsupportedFormat);
        }
        if self.supported_present_modes_mask == 0
            || (self.supported_present_modes_mask & !PresentMode::ALL_MASK) != 0
        {
            return Err(SwapchainError::UnsupportedPresentMode);
        }
        Ok(())
    }
}

/// Per-image zero-copy backing registration for `VK_SEXOS_surface`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwapchainImageSpec {
    pub image_index: u8,
    pub backing: ImageBacking,
    pub backing_handle: u64,
    pub stride_bytes: u32,
    pub byte_len: u64,
}

/// Swapchain creation configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SwapchainConfig {
    pub surface_id: u32,
    pub width: u16,
    pub height: u16,
    pub format: SwapchainFormat,
    pub present_mode: PresentMode,
    pub images: Vec<SwapchainImageSpec>,
}

/// Lifecycle state of an individual swapchain image slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwapchainSlotState {
    Free,
    Acquired {
        acquire_timeline_point: u64,
        acquired_at_us: u64,
    },
    PresentQueued {
        acquire_timeline_point: u64,
        release_timeline_point: u64,
        queued_at_us: u64,
        flags: u8,
    },
    ScanningOut {
        release_timeline_point: u64,
        scanout_started_us: u64,
        flags: u8,
    },
}

/// Result of `acquire_next_image`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcquiredImage {
    pub image_index: u8,
    pub acquire_timeline_point: u64,
    pub suboptimal: bool,
}

/// Event emitted when `sexdisplay` latches a queued swapchain image to scanout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScanoutFlip {
    pub surface_id: u32,
    pub image_index: u8,
    pub backing_handle: u64,
    pub acquire_timeline_point: u64,
    pub release_timeline_point: u64,
    pub flipped_at_us: u64,
    pub flags: u8,
    /// Previous scanout image released back to `Free` once its release point fires.
    pub released_image: Option<(u8, u64)>,
}

/// Cumulative pacing and frame telemetry for one `VK_SEXOS_surface` swapchain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct PacingTelemetry {
    pub frames_acquired: u64,
    pub frames_presented: u64,
    pub frames_dropped_mailbox: u64,
    pub missed_deadlines: u64,
    pub lfc_active_frames: u64,
    pub last_flip_us: u64,
    pub last_frame_period_us: u32,
    pub last_queue_latency_us: u32,
}

/// Errors returned by the `VK_SEXOS_surface` acquire/present pacing state machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwapchainError {
    InvalidSurfaceId,
    SurfaceMismatch,
    InvalidImageCount,
    InvalidImageIndex,
    InvalidDimensions,
    InvalidRefreshRate,
    UnsupportedFormat,
    UnsupportedPresentMode,
    InvalidBacking,
    UnalignedStride,
    UnalignedAddress,
    BufferTooSmall,
    DuplicateImageSlot,
    OverlappingBacking,
    NoImageAvailable,
    ImageNotAcquired,
    UnknownFlags,
    TearingNotAllowedForMode,
    DirectScanoutUnsupported,
    InvalidTimelineOrder,
    OutOfDate,
}

#[derive(Clone, Copy, Debug)]
struct SlotRecord {
    spec: SwapchainImageSpec,
    state: SwapchainSlotState,
}

/// `VK_SEXOS_surface` swapchain acquire / present / scanout pacing state machine.
#[derive(Clone, Debug)]
pub struct SwapchainPacer {
    caps: SurfaceCaps,
    width: u16,
    height: u16,
    format: SwapchainFormat,
    present_mode: PresentMode,
    slots: Vec<SlotRecord>,
    fifo_queue: VecDeque<u8>,
    next_timeline_point: u64,
    active_scanout_slot: Option<u8>,
    suboptimal: bool,
    out_of_date: bool,
    telemetry: PacingTelemetry,
}

impl SwapchainPacer {
    /// Validate `config` against `caps` and initialize all swapchain slots in `Free`.
    pub fn new(caps: SurfaceCaps, config: SwapchainConfig) -> Result<Self, SwapchainError> {
        caps.validate()?;
        if config.surface_id != caps.surface_id {
            return Err(SwapchainError::SurfaceMismatch);
        }
        let count = config.images.len();
        if count < usize::from(caps.min_image_count) || count > usize::from(caps.max_image_count) {
            return Err(SwapchainError::InvalidImageCount);
        }
        if config.width == 0
            || config.height == 0
            || config.width > caps.max_width
            || config.height > caps.max_height
        {
            return Err(SwapchainError::InvalidDimensions);
        }
        if (caps.supported_formats_mask & config.format.bit_mask()) == 0 {
            return Err(SwapchainError::UnsupportedFormat);
        }
        if (caps.supported_present_modes_mask & config.present_mode.bit_mask()) == 0 {
            return Err(SwapchainError::UnsupportedPresentMode);
        }

        let min_stride = u32::from(config.width)
            .checked_mul(config.format.bytes_per_pixel())
            .ok_or(SwapchainError::InvalidDimensions)?;
        let mut seen_indices = [false; MAX_SWAPCHAIN_IMAGES as usize];
        let mut slots = vec![None; count];

        for img in &config.images {
            let idx = usize::from(img.image_index);
            if idx >= count {
                return Err(SwapchainError::InvalidImageIndex);
            }
            if seen_indices[idx] {
                return Err(SwapchainError::DuplicateImageSlot);
            }
            seen_indices[idx] = true;

            if img.backing == ImageBacking::VramDirect && !caps.supports_vram_scanout {
                return Err(SwapchainError::InvalidBacking);
            }
            if img.backing_handle == 0 || img.backing_handle % PAGE_BYTES != 0 {
                return Err(SwapchainError::UnalignedAddress);
            }
            if img.stride_bytes < min_stride || img.stride_bytes % SCANOUT_STRIDE_ALIGN != 0 {
                return Err(SwapchainError::UnalignedStride);
            }
            let min_bytes = u64::from(img.stride_bytes)
                .checked_mul(u64::from(config.height))
                .ok_or(SwapchainError::BufferTooSmall)?;
            if img.byte_len == 0 || img.byte_len % PAGE_BYTES != 0 || img.byte_len < min_bytes {
                return Err(SwapchainError::BufferTooSmall);
            }
            if img.backing == ImageBacking::VramDirect
                && img
                    .backing_handle
                    .checked_add(img.byte_len)
                    .is_none_or(|end| end > CE_VA_LIMIT)
            {
                return Err(SwapchainError::UnalignedAddress);
            }
            slots[idx] = Some(SlotRecord {
                spec: *img,
                state: SwapchainSlotState::Free,
            });
        }

        let slots: Vec<SlotRecord> = slots.into_iter().map(Option::unwrap).collect();
        for (i, a) in slots.iter().enumerate() {
            for b in slots.iter().skip(i + 1) {
                if a.spec.backing == b.spec.backing
                    && ranges_overlap(
                        a.spec.backing_handle,
                        a.spec.byte_len,
                        b.spec.backing_handle,
                        b.spec.byte_len,
                    )
                {
                    return Err(SwapchainError::OverlappingBacking);
                }
            }
        }

        Ok(Self {
            caps,
            width: config.width,
            height: config.height,
            format: config.format,
            present_mode: config.present_mode,
            slots,
            fifo_queue: VecDeque::with_capacity(count),
            next_timeline_point: 1,
            active_scanout_slot: None,
            suboptimal: false,
            out_of_date: false,
            telemetry: PacingTelemetry::default(),
        })
    }

    pub fn slot_state(&self, image_index: u8) -> Option<SwapchainSlotState> {
        self.slots.get(usize::from(image_index)).map(|s| s.state)
    }

    pub fn active_scanout_image(&self) -> Option<u8> {
        self.active_scanout_slot
    }

    pub fn telemetry(&self) -> PacingTelemetry {
        self.telemetry
    }

    pub fn present_mode(&self) -> PresentMode {
        self.present_mode
    }

    pub fn is_out_of_date(&self) -> bool {
        self.out_of_date
    }

    pub fn mark_suboptimal(&mut self) {
        self.suboptimal = true;
    }

    pub fn mark_out_of_date(&mut self) {
        self.out_of_date = true;
    }

    /// Reclaim any non-active slot whose scanout release timeline has been signaled,
    /// and if `active_scanout_slot` itself was explicitly released, free it too.
    pub fn retire_completed_scanouts(&mut self, scanout_timeline_completed: u64) {
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if let SwapchainSlotState::ScanningOut {
                release_timeline_point,
                ..
            } = slot.state
            {
                if release_timeline_point <= scanout_timeline_completed {
                    slot.state = SwapchainSlotState::Free;
                    if self.active_scanout_slot == Some(idx as u8) {
                        self.active_scanout_slot = None;
                    }
                }
            }
        }
    }

    /// Acquire the next free swapchain image (`vkAcquireNextImageKHR` semantics).
    pub fn acquire_next_image(
        &mut self,
        now_us: u64,
        scanout_timeline_completed: u64,
    ) -> Result<AcquiredImage, SwapchainError> {
        if self.out_of_date {
            return Err(SwapchainError::OutOfDate);
        }
        self.retire_completed_scanouts(scanout_timeline_completed);

        let free_idx = self
            .slots
            .iter()
            .position(|s| matches!(s.state, SwapchainSlotState::Free))
            .ok_or(SwapchainError::NoImageAvailable)?;

        let acquire_point = self.allocate_timeline_point()?;
        self.slots[free_idx].state = SwapchainSlotState::Acquired {
            acquire_timeline_point: acquire_point,
            acquired_at_us: now_us,
        };
        self.telemetry.frames_acquired = self.telemetry.frames_acquired.saturating_add(1);

        Ok(AcquiredImage {
            image_index: free_idx as u8,
            acquire_timeline_point: acquire_point,
            suboptimal: self.suboptimal,
        })
    }

    /// Queue a rendered swapchain image for presentation (`vkQueuePresentKHR` semantics).
    ///
    /// Returns the assigned `(acquire_timeline_point, release_timeline_point)` pair.
    pub fn queue_present(
        &mut self,
        image_index: u8,
        flags: u8,
        now_us: u64,
    ) -> Result<(u64, u64), SwapchainError> {
        if self.out_of_date {
            return Err(SwapchainError::OutOfDate);
        }
        if flags & !PRESENT_FLAGS_VALID_MASK != 0 {
            return Err(SwapchainError::UnknownFlags);
        }
        if (flags & PRESENT_FLAG_ALLOW_TEARING) != 0 && !self.present_mode.allows_tearing() {
            return Err(SwapchainError::TearingNotAllowedForMode);
        }
        if (flags & PRESENT_FLAG_DIRECT_SCANOUT) != 0 && !self.caps.supports_direct_scanout {
            return Err(SwapchainError::DirectScanoutUnsupported);
        }

        let idx = usize::from(image_index);
        let slot = self
            .slots
            .get(idx)
            .ok_or(SwapchainError::InvalidImageIndex)?;
        let acquire_point = match slot.state {
            SwapchainSlotState::Acquired {
                acquire_timeline_point,
                ..
            } => acquire_timeline_point,
            _ => return Err(SwapchainError::ImageNotAcquired),
        };

        let release_point = self.allocate_timeline_point()?;
        if release_point <= acquire_point {
            return Err(SwapchainError::InvalidTimelineOrder);
        }

        // In Mailbox mode, a newly queued frame supersedes any un-latched queued frame,
        // freeing the stale frame immediately for zero-stall triple buffering.
        if self.present_mode == PresentMode::Mailbox {
            while let Some(old_idx) = self.fifo_queue.pop_front() {
                let old_slot = &mut self.slots[usize::from(old_idx)];
                if matches!(old_slot.state, SwapchainSlotState::PresentQueued { .. }) {
                    old_slot.state = SwapchainSlotState::Free;
                    self.telemetry.frames_dropped_mailbox =
                        self.telemetry.frames_dropped_mailbox.saturating_add(1);
                }
            }
        }

        self.slots[idx].state = SwapchainSlotState::PresentQueued {
            acquire_timeline_point: acquire_point,
            release_timeline_point: release_point,
            queued_at_us: now_us,
            flags,
        };
        self.fifo_queue.push_back(image_index);

        Ok((acquire_point, release_point))
    }

    /// Advance scanout pacing at `now_us` given the latest GPU-completed timeline point.
    ///
    /// Emits `Some(ScanoutFlip)` when the head queued frame satisfies both its GPU
    /// render fence (`acquire_timeline_point <= gpu_timeline_completed`) and the
    /// active `PresentMode` cadence window.
    pub fn tick_scanout(
        &mut self,
        now_us: u64,
        gpu_timeline_completed: u64,
    ) -> Option<ScanoutFlip> {
        let &head_idx = self.fifo_queue.front()?;
        let slot = self.slots[usize::from(head_idx)];
        let SwapchainSlotState::PresentQueued {
            acquire_timeline_point,
            release_timeline_point,
            queued_at_us,
            flags,
        } = slot.state
        else {
            self.fifo_queue.pop_front();
            return None;
        };

        if acquire_timeline_point > gpu_timeline_completed {
            return None;
        }

        let min_period = u64::from(self.caps.min_frame_period_us().unwrap_or(16_666));
        let elapsed_since_flip = now_us.saturating_sub(self.telemetry.last_flip_us);
        let has_prior_flip = self.telemetry.frames_presented > 0;

        let pacing_ready = match self.present_mode {
            PresentMode::Immediate => true,
            PresentMode::Fifo | PresentMode::Mailbox | PresentMode::Vrr => {
                !has_prior_flip || elapsed_since_flip >= min_period
            }
        };
        if !pacing_ready {
            return None;
        }

        self.fifo_queue.pop_front();

        if has_prior_flip {
            let period = u32::try_from(elapsed_since_flip).unwrap_or(u32::MAX);
            self.telemetry.last_frame_period_us = period;
            if self.present_mode == PresentMode::Fifo && elapsed_since_flip > min_period * 2 {
                self.telemetry.missed_deadlines = self.telemetry.missed_deadlines.saturating_add(1);
            }
            if self.present_mode == PresentMode::Vrr {
                if let Some(max_vrr) = self.caps.max_vrr_period_us() {
                    if period > max_vrr {
                        self.telemetry.lfc_active_frames =
                            self.telemetry.lfc_active_frames.saturating_add(1);
                    }
                }
            }
        }

        // Release previously scanning-out image back to Free when the new image latches.
        let mut released_image = None;
        if let Some(prev_idx) = self.active_scanout_slot {
            if prev_idx != head_idx {
                let prev_slot = &mut self.slots[usize::from(prev_idx)];
                if let SwapchainSlotState::ScanningOut {
                    release_timeline_point: prev_rel,
                    ..
                } = prev_slot.state
                {
                    prev_slot.state = SwapchainSlotState::Free;
                    released_image = Some((prev_idx, prev_rel));
                }
            }
        }

        self.slots[usize::from(head_idx)].state = SwapchainSlotState::ScanningOut {
            release_timeline_point,
            scanout_started_us: now_us,
            flags,
        };
        self.active_scanout_slot = Some(head_idx);
        self.telemetry.frames_presented = self.telemetry.frames_presented.saturating_add(1);
        self.telemetry.last_flip_us = now_us;
        self.telemetry.last_queue_latency_us =
            u32::try_from(now_us.saturating_sub(queued_at_us)).unwrap_or(u32::MAX);

        Some(ScanoutFlip {
            surface_id: self.caps.surface_id,
            image_index: head_idx,
            backing_handle: slot.spec.backing_handle,
            acquire_timeline_point,
            release_timeline_point,
            flipped_at_us: now_us,
            flags,
            released_image,
        })
    }

    /// Surface dimensions `(width, height)` configured on this swapchain.
    pub const fn dimensions(&self) -> (u16, u16) {
        (self.width, self.height)
    }

    /// Configured swapchain pixel format.
    pub const fn format(&self) -> SwapchainFormat {
        self.format
    }

    fn allocate_timeline_point(&mut self) -> Result<u64, SwapchainError> {
        let p = self.next_timeline_point;
        self.next_timeline_point = self
            .next_timeline_point
            .checked_add(1)
            .ok_or(SwapchainError::InvalidTimelineOrder)?;
        Ok(p)
    }
}

const fn ranges_overlap(a_start: u64, a_len: u64, b_start: u64, b_len: u64) -> bool {
    a_start < b_start.saturating_add(b_len) && b_start < a_start.saturating_add(a_len)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_arena() -> IommuArenaWindow {
        IommuArenaWindow::new(0x5001, 0x0000_0001_0000_0000, 128 * 1024 * 1024).unwrap()
    }

    #[test]
    fn ce2_gds_descriptor_and_fence_tracking() {
        let arena = test_arena();
        let mut tracker = Ce2FenceTracker::new(MAX_IN_FLIGHT_GDS);
        let fence_va = 0x0000_0002_0000_1000;
        let base_vram = 0x0000_0004_0000_0000;
        let chunk = 16 * 1024 * 1024;

        let mut packets = Vec::new();
        for i in 0..4u64 {
            let fv = tracker.allocate_fence().unwrap();
            let desc = GdsTransferDescriptor::new(
                &arena,
                (i % 2) * chunk,
                base_vram + i * chunk,
                chunk,
                1024 + i * (chunk / 4096),
                4096,
                GDS_FLAG_CE2_ASYNC | GDS_FLAG_BYPASS_L2 | GDS_FLAG_FENCE_AFTER,
                fence_va,
                fv,
            )
            .unwrap();
            let pkt = desc.encode_c7b5_push(i == 0, true, Some(0x0010_0000 + i * 0x1000)).unwrap();
            assert!(pkt.bypass_l2);
            assert!(pkt.gp_fifo_entry.is_some());
            assert_eq!(tracker.submit(desc, 100 + i * 50), Ok(fv));
            packets.push(pkt);
        }
        assert_eq!(tracker.in_flight_count(), 4);

        // Partial fence completion retires only transfers <= observed fence.
        let first_two = tracker.poll_fence(2, 500);
        assert_eq!(first_two.len(), 2);
        assert_eq!(first_two[0].ce_fence_value, 1);
        assert_eq!(first_two[0].elapsed_us, 400);
        assert_eq!(first_two[1].ce_fence_value, 2);
        assert_eq!(tracker.completed_fence(), 2);
        assert_eq!(tracker.in_flight_count(), 2);

        let rest = tracker.poll_fence(4, 700);
        assert_eq!(rest.len(), 2);
        assert_eq!(tracker.in_flight_count(), 0);
        assert_eq!(tracker.total_bytes_completed(), 4 * chunk);
    }

    #[test]
    fn ce2_gds_rejects_overlap_and_quarantines_on_timeout() {
        let arena = test_arena();
        let mut tracker = Ce2FenceTracker::new(4);
        let fv1 = tracker.allocate_fence().unwrap();
        let d1 = GdsTransferDescriptor::new(
            &arena,
            0,
            0x0000_0004_0000_0000,
            4096,
            0,
            4096,
            GDS_FLAG_CE2_ASYNC | GDS_FLAG_FENCE_AFTER,
            0x0000_0002_0000_1000,
            fv1,
        )
        .unwrap();
        assert_eq!(tracker.submit(d1, 1_000), Ok(1));

        // Overlapping VRAM destination while in-flight is rejected.
        let fv2 = tracker.allocate_fence().unwrap();
        let d2 = GdsTransferDescriptor::new(
            &arena,
            4096,
            0x0000_0004_0000_0000,
            4096,
            1,
            4096,
            GDS_FLAG_CE2_ASYNC | GDS_FLAG_FENCE_AFTER,
            0x0000_0002_0000_1000,
            fv2,
        )
        .unwrap();
        assert_eq!(tracker.submit(d2, 1_010), Err(GdsError::Overlap));

        let expired = tracker.expire_timeouts(10_000, 5_000);
        assert_eq!(expired.len(), 1);
        assert_eq!(expired[0].status, GdsTransferStatus::Timeout);
        assert!(tracker.is_faulted());
    }

    #[test]
    fn sm86_qmd_and_root_table_encode_64bit_timeline_semaphore() {
        let launch = Sm86ComputeLaunchDesc {
            kernel: Sm86KernelDesc {
                program_va: 0x0020_0000,
                program_bytes: 256,
                regs_per_thread: 24,
                local_size: [64, 1, 1],
                shared_bytes: 4096,
                barriers: 1,
                required_bindings: vec![0, 1],
                push_constant_bytes: 8,
            },
            groups: [128, 2, 1],
            root_va: 0x0021_0000,
            qmd_va: 0x0022_0000,
            scratch_va: 0x0080_0000,
            scratch_per_tpc: 0x8000,
            tpc_count: 20, // RTX 3070 GA104 has 20 TPCs
            bindings: vec![
                StorageBufferBinding {
                    binding: 0,
                    gpu_va: 0x0000_0004_0000_0000,
                    byte_size: 1024 * 1024,
                },
                StorageBufferBinding {
                    binding: 1,
                    gpu_va: 0x0000_0004_0100_0000,
                    byte_size: 1024 * 1024,
                },
            ],
            push_constants: vec![0xdead_beef, 0x0000_0042],
            extra_cbufs: vec![ExtraConstantBuffer {
                index: 1,
                gpu_va: 0x0023_0000,
                byte_size: 64,
            }],
            waits: vec![TimelineSemaphoreOp {
                gpu_va: 0x0030_0000,
                value: 0x0000_0002_0000_0007,
                sysmem_bar: true,
                awaken: false,
            }],
            signal: Some(TimelineSemaphoreOp {
                gpu_va: 0x0030_0008,
                value: 0x0000_0003_0000_0009,
                sysmem_bar: true,
                awaken: true,
            }),
            emit_compute_setup: true,
        };

        let built = build_sm86_compute_dispatch(&launch, Some(0x0024_0000)).unwrap();
        assert!(built.gp_fifo_entry.is_some());
        assert_eq!(built.qmd.get(qmd::CTA_RASTER_WIDTH), 128);
        assert_eq!(built.qmd.get(qmd::CTA_RASTER_HEIGHT), 2);
        assert_eq!(built.qmd.get(qmd::CTA_THREAD_DIMENSION0), 64);
        assert_eq!(built.qmd.get(qmd::REGISTER_COUNT_V), 24);
        assert_eq!(built.qmd.get(qmd::SHARED_MEMORY_SIZE), 4096);
        assert_eq!(built.qmd.get(qmd::cb_valid(0)), 1);
        assert_eq!(built.qmd.get(qmd::cb_valid(1)), 1);
        assert_eq!(built.qmd.get(qmd::RELEASE0_ENABLE), 1);
        assert_eq!(
            built.qmd.get(qmd::RELEASE0_STRUCTURE_SIZE),
            QMD_RELEASE_STRUCTURE_TWO_WORDS
        );
        assert_eq!(built.qmd.get(qmd::RELEASE0_PAYLOAD_LOWER), 0x0000_0009);
        assert_eq!(built.qmd.get(qmd::RELEASE0_PAYLOAD_UPPER), 0x0000_0003);
    }

    #[test]
    fn vk_sexos_surface_mailbox_and_fifo_pacing() {
        let caps = SurfaceCaps {
            surface_id: 0x1342,
            min_image_count: 2,
            max_image_count: 4,
            max_width: 2560,
            max_height: 1440,
            max_refresh_hz: 240,
            min_vrr_refresh_hz: 48,
            supported_formats_mask: SwapchainFormat::ALL_MASK,
            supported_present_modes_mask: PresentMode::ALL_MASK,
            supports_direct_scanout: true,
            supports_vram_scanout: true,
        };
        let stride = 2560 * 4;
        let byte_len = ((u64::from(stride) * 1440) + PAGE_BYTES - 1) & !(PAGE_BYTES - 1);
        let cfg = SwapchainConfig {
            surface_id: 0x1342,
            width: 2560,
            height: 1440,
            format: SwapchainFormat::A2Rgb10,
            present_mode: PresentMode::Mailbox,
            images: (0..3)
                .map(|i| SwapchainImageSpec {
                    image_index: i,
                    backing: ImageBacking::VramDirect,
                    backing_handle: 0x0000_0005_0000_0000 + u64::from(i) * 0x0200_0000,
                    stride_bytes: stride,
                    byte_len,
                })
                .collect(),
        };

        let mut pacer = SwapchainPacer::new(caps, cfg).unwrap();
        let a0 = pacer.acquire_next_image(0, 0).unwrap();
        let (acq0, _rel0) = pacer
            .queue_present(a0.image_index, PRESENT_FLAG_DIRECT_SCANOUT, 100)
            .unwrap();
        let flip0 = pacer.tick_scanout(200, acq0).unwrap();
        assert_eq!(flip0.image_index, a0.image_index);

        // Queue two frames before the next 240 Hz period (4166 us): Mailbox replaces older queued frame.
        let a1 = pacer.acquire_next_image(300, 0).unwrap();
        let (_acq1, _rel1) = pacer
            .queue_present(a1.image_index, PRESENT_FLAG_DIRECT_SCANOUT, 400)
            .unwrap();
        let a2 = pacer.acquire_next_image(500, 0).unwrap();
        let (acq2, _rel2) = pacer
            .queue_present(a2.image_index, PRESENT_FLAG_DIRECT_SCANOUT, 600)
            .unwrap();
        assert_eq!(pacer.telemetry().frames_dropped_mailbox, 1);
        assert_eq!(pacer.slot_state(a1.image_index), Some(SwapchainSlotState::Free));

        // Before 4166 us elapses after flip0 (at t=200), scanout waits.
        assert!(pacer.tick_scanout(3_000, acq2).is_none());
        let flip1 = pacer.tick_scanout(4_500, acq2).unwrap();
        assert_eq!(flip1.image_index, a2.image_index);
        assert!(flip1.released_image.is_some());
    }
}
