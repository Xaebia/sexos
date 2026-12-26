// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! GPUDirect Storage (`sexdrive` NVMe → `dma_lend` → `sexgpu-nv` `0xC7B5` CE2)
//! and Zero-Copy `VK_SEXOS_surface` Swapchain Capability Contracts.
//!
//! Pure `no_std` wire contracts and validation logic. This module holds no
//! capability authority of its own; callers must hold the underlying
//! `dma_lend`, `SLOT_BLOCK`, `sexgpu-nv`, and `sexdisplay` capabilities.

/// Wire contract version packed into PDX message headers.
pub const WIRE_VERSION_V1: u8 = 1;

/// NVIDIA Ampere Copy Engine B class (`AMPERE_DMA_COPY_B`, CE2 on RTX 3070 GA104).
pub const AMPERE_DMA_COPY_B_CLASS: u32 = 0xC7B5;

/// Architectural page alignment for `dma_lend` staging buffers and GPU VA targets.
pub const PAGE_BYTES: u64 = 4096;

/// Minimum single GPUDirect Storage transfer size (4 KiB).
pub const MIN_TRANSFER_BYTES: u64 = 4 * 1024;

/// Maximum single GPUDirect Storage transfer size (64 MiB).
pub const MAX_TRANSFER_BYTES: u64 = 64 * 1024 * 1024;

/// Default `dma_lend` staging window size (matches `dma_lend::WINDOW_BYTES` = 128 MiB).
pub const MAX_DMA_LEND_WINDOW_BYTES: u64 = 128 * 1024 * 1024;

/// Maximum concurrent in-flight loans (matches `dma_lend::MAX_LOANS`).
pub const MAX_IN_FLIGHT_LOANS: u16 = 64;

/// Maximum 48-bit NVMe LBA supported by the 3×u64 wire format.
pub const MAX_WIRE_LBA: u64 = (1u64 << 48) - 1;

/// Maximum 49-bit Ampere GPU virtual address (inclusive).
pub const MAX_GPU_VA: u64 = (1u64 << 49) - 1;

/// Display plane pitch alignment in bytes (matches `display_frames::IntelScanout` / NVK).
pub const SCANOUT_STRIDE_ALIGN: u32 = 64;

/// Maximum swapchain image width (8K UHD).
pub const MAX_SWAPCHAIN_WIDTH: u16 = 8192;

/// Maximum swapchain image height (8K UHD).
pub const MAX_SWAPCHAIN_HEIGHT: u16 = 4320;

/// Maximum supported swapchain image count per surface.
pub const MAX_SWAPCHAIN_IMAGES: u8 = 8;

/// Minimum double-buffered swapchain image count.
pub const MIN_SWAPCHAIN_IMAGES: u8 = 2;

/// Maximum supported display refresh rate in Hz.
pub const MAX_REFRESH_HZ: u16 = 360;

/// Target frame-to-photon latency ceiling for zero-copy direct scanout (3 ms).
pub const DIRECT_SCANOUT_LATENCY_BUDGET_US: u32 = 3_000;

// ── PDX Opcodes ─────────────────────────────────────────────────────────────

/// Submit a [`StorageToVramRequest`] from `sexdrive` / loader to `sexgpu-nv`.
pub const OP_GDS_SUBMIT: u64 = 0x4744_5331;
/// Deliver a [`StorageToVramCompletion`] from `sexgpu-nv` back to caller.
pub const OP_GDS_COMPLETE: u64 = 0x4744_5332;
/// Query [`SexosSurfaceCaps`] from `sexdisplay` for `VK_SEXOS_surface`.
pub const OP_SWAPCHAIN_QUERY_CAPS: u64 = 0x5357_4331;
/// Register a [`SwapchainImageDesc`] for direct scanout (`#1342`).
pub const OP_SWAPCHAIN_REGISTER_IMAGE: u64 = 0x5357_4332;
/// Present a swapchain image via [`PresentToken`] with explicit timeline points.
pub const OP_SWAPCHAIN_PRESENT: u64 = 0x5357_4333;
/// Destroy / release an active swapchain surface (`arg0 = surface_id`).
pub const OP_SWAPCHAIN_DESTROY: u64 = 0x5357_4334;

// ── GPUDirect Storage Flags ─────────────────────────────────────────────────

/// Schedule transfer asynchronously on `0xC7B5` CE2 without stalling graphics queue.
pub const GDS_FLAG_CE2_ASYNC: u8 = 1 << 0;
/// Hint to bypass GPU L2 cache allocation for streaming multi-GB LLM weights.
pub const GDS_FLAG_BYPASS_L2: u8 = 1 << 1;
/// Emit a CE2 release fence immediately after the final GDDR6 write.
pub const GDS_FLAG_FENCE_AFTER: u8 = 1 << 2;
/// Mask of all defined GPUDirect Storage request flags.
pub const GDS_FLAGS_VALID_MASK: u8 = GDS_FLAG_CE2_ASYNC | GDS_FLAG_BYPASS_L2 | GDS_FLAG_FENCE_AFTER;

// ── Surface Capability & Present Flags ──────────────────────────────────────

/// Surface supports zero-copy `sexdisplay` direct scanout (`#1342`).
pub const SURFACE_CAP_DIRECT_SCANOUT: u16 = 1 << 0;
/// Surface supports scanning out VRAM-resident images directly.
pub const SURFACE_CAP_VRAM_SCANOUT: u16 = 1 << 1;
/// Mask of all defined surface capability flags.
pub const SURFACE_CAPS_VALID_MASK: u16 = SURFACE_CAP_DIRECT_SCANOUT | SURFACE_CAP_VRAM_SCANOUT;

/// Present directly to `sexdisplay` hardware plane with 0 CPU copies.
pub const PRESENT_FLAG_DIRECT_SCANOUT: u8 = 1 << 0;
/// Allow tearing on `Immediate` or `Vrr` present modes.
pub const PRESENT_FLAG_ALLOW_TEARING: u8 = 1 << 1;
/// Notify `sexdisplay` that HDR10 / Rec.2020 mastering metadata changed.
pub const PRESENT_FLAG_HDR_METADATA_DIRTY: u8 = 1 << 2;
/// Mask of all defined present flags.
pub const PRESENT_FLAGS_VALID_MASK: u8 =
    PRESENT_FLAG_DIRECT_SCANOUT | PRESENT_FLAG_ALLOW_TEARING | PRESENT_FLAG_HDR_METADATA_DIRTY;

/// Validation and wire-decoding errors for GPUDirect Storage and Swapchain contracts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuDirectError {
    InvalidVersion,
    ReservedBitsNonZero,
    UnknownFlags,
    InvalidLoanObject,
    UnalignedAddress,
    UnalignedLength,
    UnalignedStride,
    TransferSizeOutOfBounds,
    LoanWindowExceeded,
    InvalidSectorSize,
    LbaOverflow,
    GpuVaOutOfBounds,
    InvalidLimits,
    InvalidStatus,
    InvalidSurfaceId,
    InvalidImageCount,
    InvalidDimensions,
    InvalidRefreshRate,
    UnsupportedFormat,
    UnsupportedPresentMode,
    InvalidImageIndex,
    InvalidBacking,
    BufferTooSmall,
    InvalidTimelineOrder,
    TearingNotAllowedForMode,
    DirectScanoutUnsupported,
    SurfaceMismatch,
}

// ═══════════════════════════════════════════════════════════════════════════
// 1. GPUDirect Storage Contract (sexdrive NVMe → dma_lend → sexgpu-nv 0xC7B5)
// ═══════════════════════════════════════════════════════════════════════════

/// Policy and hardware bounds governing GPUDirect Storage transfers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectTransferLimits {
    /// Minimum transfer size in bytes (page-aligned, `>= 4 KiB`).
    pub min_transfer_bytes: u64,
    /// Maximum single transfer size in bytes (page-aligned, `<= 64 MiB`).
    pub max_transfer_bytes: u64,
    /// Maximum `dma_lend` staging window in bytes (`<= 128 MiB`).
    pub max_loan_window_bytes: u64,
    /// Maximum concurrent in-flight transfers (`1..=64`).
    pub max_in_flight: u16,
    /// Total sectors on the NVMe namespace (upper bound for LBA range checks).
    pub total_sectors: u64,
    /// Target NVIDIA Copy Engine class (`0xC7B5` = `AMPERE_DMA_COPY_B`).
    pub copy_engine_class: u32,
}

impl DirectTransferLimits {
    /// Canonical limits for RTX 3070 (`GA104`, `AMPERE_DMA_COPY_B` `0xC7B5`) over `dma_lend`.
    pub const RTX3070_DEFAULT: Self = Self {
        min_transfer_bytes: MIN_TRANSFER_BYTES,
        max_transfer_bytes: MAX_TRANSFER_BYTES,
        max_loan_window_bytes: MAX_DMA_LEND_WINDOW_BYTES,
        max_in_flight: MAX_IN_FLIGHT_LOANS,
        total_sectors: MAX_WIRE_LBA,
        copy_engine_class: AMPERE_DMA_COPY_B_CLASS,
    };

    /// Validate that the limits themselves are well-formed and within contract bounds.
    pub const fn validate(&self) -> Result<(), GpuDirectError> {
        if self.min_transfer_bytes < MIN_TRANSFER_BYTES
            || self.max_transfer_bytes > MAX_TRANSFER_BYTES
            || self.min_transfer_bytes > self.max_transfer_bytes
            || self.min_transfer_bytes % PAGE_BYTES != 0
            || self.max_transfer_bytes % PAGE_BYTES != 0
            || self.max_loan_window_bytes < self.max_transfer_bytes
            || self.max_loan_window_bytes > MAX_DMA_LEND_WINDOW_BYTES
            || self.max_loan_window_bytes % PAGE_BYTES != 0
            || self.max_in_flight == 0
            || self.max_in_flight > MAX_IN_FLIGHT_LOANS
            || self.total_sectors == 0
            || self.copy_engine_class != AMPERE_DMA_COPY_B_CLASS
        {
            return Err(GpuDirectError::InvalidLimits);
        }
        Ok(())
    }
}

/// Zero-copy NVMe → `dma_lend` → RTX 3070 GDDR6 VRAM transfer descriptor.
///
/// Encodes deterministically into 3×`u64` PDX message words (`arg0`, `arg1`, `arg2`):
/// - `arg0`: `[63:32] loan_object | [31:16] offset_pages | [15:2] (len_pages - 1) | [1] sector_4k | [0] reserved(0)`
/// - `arg1`: `target_vram_va` (49-bit page-aligned Ampere GPU VA)
/// - `arg2`: `[63:56] version(1) | [55:48] flags | [47:0] start_lba`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StorageToVramRequest {
    /// Non-zero `dma_lend` staging loan object identifier.
    pub loan_object: u32,
    /// Page-aligned byte offset inside the `dma_lend` staging loan.
    pub offset: u64,
    /// Page-aligned transfer length in bytes (`4 KiB..=64 MiB`).
    pub byte_len: u64,
    /// Page-aligned destination GPU virtual address in GDDR6 VRAM.
    pub target_vram_va: u64,
    /// Starting NVMe logical block address (48-bit).
    pub start_lba: u64,
    /// NVMe namespace sector size (`512` or `4096`).
    pub sector_size: u16,
    /// Transfer hints (`GDS_FLAG_*`).
    pub flags: u8,
}

impl StorageToVramRequest {
    /// Validate alignment, chunking bounds, sector size, and overflow-safe LBA/VA ranges.
    pub fn validate(&self, limits: &DirectTransferLimits) -> Result<(), GpuDirectError> {
        limits.validate()?;

        if self.loan_object == 0 {
            return Err(GpuDirectError::InvalidLoanObject);
        }
        if self.flags & !GDS_FLAGS_VALID_MASK != 0 {
            return Err(GpuDirectError::UnknownFlags);
        }
        if self.sector_size != 512 && self.sector_size != 4096 {
            return Err(GpuDirectError::InvalidSectorSize);
        }
        if self.offset % PAGE_BYTES != 0 {
            return Err(GpuDirectError::UnalignedAddress);
        }
        if self.byte_len % PAGE_BYTES != 0 {
            return Err(GpuDirectError::UnalignedLength);
        }
        if self.byte_len < limits.min_transfer_bytes || self.byte_len > limits.max_transfer_bytes {
            return Err(GpuDirectError::TransferSizeOutOfBounds);
        }

        let loan_end = self
            .offset
            .checked_add(self.byte_len)
            .ok_or(GpuDirectError::LoanWindowExceeded)?;
        if loan_end > limits.max_loan_window_bytes {
            return Err(GpuDirectError::LoanWindowExceeded);
        }

        if self.target_vram_va == 0 || self.target_vram_va % PAGE_BYTES != 0 {
            return Err(GpuDirectError::UnalignedAddress);
        }
        let vram_last = self
            .target_vram_va
            .checked_add(self.byte_len - 1)
            .ok_or(GpuDirectError::GpuVaOutOfBounds)?;
        if vram_last > MAX_GPU_VA {
            return Err(GpuDirectError::GpuVaOutOfBounds);
        }

        if self.start_lba > MAX_WIRE_LBA {
            return Err(GpuDirectError::LbaOverflow);
        }
        let sectors = self.byte_len / (self.sector_size as u64);
        let lba_end = self
            .start_lba
            .checked_add(sectors)
            .ok_or(GpuDirectError::LbaOverflow)?;
        if lba_end > limits.total_sectors || lba_end > MAX_WIRE_LBA + 1 {
            return Err(GpuDirectError::LbaOverflow);
        }

        Ok(())
    }

    /// Number of NVMe sectors covered by this transfer.
    pub fn sector_count(&self) -> Result<u64, GpuDirectError> {
        if self.sector_size != 512 && self.sector_size != 4096 {
            return Err(GpuDirectError::InvalidSectorSize);
        }
        if self.byte_len == 0 || self.byte_len % (self.sector_size as u64) != 0 {
            return Err(GpuDirectError::UnalignedLength);
        }
        Ok(self.byte_len / (self.sector_size as u64))
    }

    /// Encode this request into 3×`u64` PDX message words after strict validation.
    pub fn encode_words(&self, limits: &DirectTransferLimits) -> Result<[u64; 3], GpuDirectError> {
        self.validate(limits)?;

        let offset_pages = self.offset / PAGE_BYTES;
        let len_pages = self.byte_len / PAGE_BYTES;
        let sector_4k: u64 = if self.sector_size == 4096 { 1 } else { 0 };

        let arg0 = ((self.loan_object as u64) << 32)
            | ((offset_pages & 0xFFFF) << 16)
            | (((len_pages - 1) & 0x3FFF) << 2)
            | (sector_4k << 1);
        let arg1 = self.target_vram_va;
        let arg2 = ((WIRE_VERSION_V1 as u64) << 56)
            | ((self.flags as u64) << 48)
            | (self.start_lba & MAX_WIRE_LBA);

        Ok([arg0, arg1, arg2])
    }

    /// Decode and strictly validate 3×`u64` PDX message words.
    pub fn decode_words(
        words: [u64; 3],
        limits: &DirectTransferLimits,
    ) -> Result<Self, GpuDirectError> {
        let [arg0, arg1, arg2] = words;

        let version = (arg2 >> 56) as u8;
        if version != WIRE_VERSION_V1 {
            return Err(GpuDirectError::InvalidVersion);
        }
        if arg0 & 1 != 0 {
            return Err(GpuDirectError::ReservedBitsNonZero);
        }

        let loan_object = (arg0 >> 32) as u32;
        let offset_pages = (arg0 >> 16) & 0xFFFF;
        let len_pages = ((arg0 >> 2) & 0x3FFF) + 1;
        let sector_size = if (arg0 >> 1) & 1 != 0 { 4096 } else { 512 };
        let flags = ((arg2 >> 48) & 0xFF) as u8;
        let start_lba = arg2 & MAX_WIRE_LBA;

        let req = Self {
            loan_object,
            offset: offset_pages * PAGE_BYTES,
            byte_len: len_pages * PAGE_BYTES,
            target_vram_va: arg1,
            start_lba,
            sector_size,
            flags,
        };
        req.validate(limits)?;
        Ok(req)
    }
}

/// Completion status of a GPUDirect Storage transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TransferStatus {
    Ok = 0,
    InvalidRequest = 1,
    NvmeIoError = 2,
    IommuFault = 3,
    CopyEngineFault = 4,
    Timeout = 5,
    LoanRevoked = 6,
}

impl TransferStatus {
    pub const fn from_wire(raw: u8) -> Result<Self, GpuDirectError> {
        match raw {
            0 => Ok(Self::Ok),
            1 => Ok(Self::InvalidRequest),
            2 => Ok(Self::NvmeIoError),
            3 => Ok(Self::IommuFault),
            4 => Ok(Self::CopyEngineFault),
            5 => Ok(Self::Timeout),
            6 => Ok(Self::LoanRevoked),
            _ => Err(GpuDirectError::InvalidStatus),
        }
    }
}

/// Completion receipt returned by `sexgpu-nv` once `0xC7B5` CE2 finishes DMA into GDDR6.
///
/// Encodes into 3×`u64` PDX message words:
/// - `arg0`: `[63:32] loan_object | [31:0] elapsed_us`
/// - `arg1`: `ce_fence_value`
/// - `arg2`: `[63:56] version(1) | [55:48] status | [47:0] bytes_transferred`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StorageToVramCompletion {
    pub loan_object: u32,
    pub status: TransferStatus,
    pub bytes_transferred: u64,
    pub ce_fence_value: u64,
    pub elapsed_us: u32,
}

impl StorageToVramCompletion {
    /// Validate completion invariants.
    pub fn validate(&self) -> Result<(), GpuDirectError> {
        if self.loan_object == 0 {
            return Err(GpuDirectError::InvalidLoanObject);
        }
        if self.bytes_transferred % PAGE_BYTES != 0 {
            return Err(GpuDirectError::UnalignedLength);
        }
        if self.bytes_transferred > MAX_TRANSFER_BYTES {
            return Err(GpuDirectError::TransferSizeOutOfBounds);
        }
        if self.status == TransferStatus::Ok && self.bytes_transferred < MIN_TRANSFER_BYTES {
            return Err(GpuDirectError::TransferSizeOutOfBounds);
        }
        Ok(())
    }

    /// Encode this completion into 3×`u64` PDX message words.
    pub fn encode_words(&self) -> Result<[u64; 3], GpuDirectError> {
        self.validate()?;
        let arg0 = ((self.loan_object as u64) << 32) | (self.elapsed_us as u64);
        let arg1 = self.ce_fence_value;
        let arg2 = ((WIRE_VERSION_V1 as u64) << 56)
            | ((self.status as u64) << 48)
            | (self.bytes_transferred & MAX_WIRE_LBA);
        Ok([arg0, arg1, arg2])
    }

    /// Decode and validate 3×`u64` PDX message words into a completion receipt.
    pub fn decode_words(words: [u64; 3]) -> Result<Self, GpuDirectError> {
        let [arg0, arg1, arg2] = words;
        let version = (arg2 >> 56) as u8;
        if version != WIRE_VERSION_V1 {
            return Err(GpuDirectError::InvalidVersion);
        }
        let status = TransferStatus::from_wire(((arg2 >> 48) & 0xFF) as u8)?;
        let completion = Self {
            loan_object: (arg0 >> 32) as u32,
            elapsed_us: arg0 as u32,
            ce_fence_value: arg1,
            status,
            bytes_transferred: arg2 & MAX_WIRE_LBA,
        };
        completion.validate()?;
        Ok(completion)
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// 2. Zero-Copy Vulkan Swapchain Contract (VK_SEXOS_surface + VK_KHR_swapchain)
// ═══════════════════════════════════════════════════════════════════════════

/// Pixel format supported by `VK_SEXOS_surface` and `sexdisplay` direct scanout (`#1342`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SwapchainFormat {
    /// 32-bit SDR XRGB8888 (opaque).
    Xrgb8888 = 1,
    /// 32-bit SDR ARGB8888 (with alpha).
    Argb8888 = 2,
    /// 32-bit HDR10 10-bit per channel (`VK_FORMAT_A2R10G10B10_UNORM_PACK32`).
    A2Rgb10 = 3,
    /// 64-bit wide-gamut linear Rec.2020 FP16 (`VK_FORMAT_R16G16B16A16_SFLOAT`).
    Fp16LinearRec2020 = 4,
}

impl SwapchainFormat {
    /// Bitmask covering all valid [`SwapchainFormat`] bits.
    pub const ALL_MASK: u8 = 0b0000_1111;

    pub const fn bytes_per_pixel(self) -> u32 {
        match self {
            Self::Xrgb8888 | Self::Argb8888 | Self::A2Rgb10 => 4,
            Self::Fp16LinearRec2020 => 8,
        }
    }

    pub const fn is_hdr(self) -> bool {
        matches!(self, Self::A2Rgb10 | Self::Fp16LinearRec2020)
    }

    pub const fn bit_mask(self) -> u8 {
        match self {
            Self::Xrgb8888 => 1 << 0,
            Self::Argb8888 => 1 << 1,
            Self::A2Rgb10 => 1 << 2,
            Self::Fp16LinearRec2020 => 1 << 3,
        }
    }

    pub const fn from_wire(raw: u8) -> Result<Self, GpuDirectError> {
        match raw {
            1 => Ok(Self::Xrgb8888),
            2 => Ok(Self::Argb8888),
            3 => Ok(Self::A2Rgb10),
            4 => Ok(Self::Fp16LinearRec2020),
            _ => Err(GpuDirectError::UnsupportedFormat),
        }
    }
}

/// Presentation scheduling mode for `VK_KHR_swapchain` on `VK_SEXOS_surface`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PresentMode {
    /// Immediate scanout flip; lowest latency, tearing allowed.
    Immediate = 0,
    /// Tear-free latest-frame replacement (triple-buffered).
    Mailbox = 1,
    /// Strict VSync FIFO presentation queue.
    Fifo = 2,
    /// Variable Refresh Rate (Adaptive-Sync / G-Sync / FreeSync).
    Vrr = 3,
}

impl PresentMode {
    /// Bitmask covering all valid [`PresentMode`] bits.
    pub const ALL_MASK: u8 = 0b0000_1111;

    pub const fn bit_mask(self) -> u8 {
        1 << (self as u8)
    }

    pub const fn allows_tearing(self) -> bool {
        matches!(self, Self::Immediate | Self::Vrr)
    }

    pub const fn from_wire(raw: u8) -> Result<Self, GpuDirectError> {
        match raw {
            0 => Ok(Self::Immediate),
            1 => Ok(Self::Mailbox),
            2 => Ok(Self::Fifo),
            3 => Ok(Self::Vrr),
            _ => Err(GpuDirectError::UnsupportedPresentMode),
        }
    }
}

/// Memory backing class for a zero-copy swapchain image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ImageBacking {
    /// `dma_lend`-pinned IOMMU-mapped system memory shared with `sexdisplay`.
    DmaLend = 1,
    /// RTX 3070 GDDR6 VRAM-resident scanout surface.
    VramDirect = 2,
    /// The program's own NVK memory object, already pinned or allocated through the
    /// GPU service: `backing_handle` = object id << 32 | offset in 4 KiB pages. The
    /// desktop compositor (Organza in PD53) maps it read-only through the service.
    NvkObject = 3,
}

impl ImageBacking {
    pub const fn from_wire(raw: u8) -> Result<Self, GpuDirectError> {
        match raw {
            1 => Ok(Self::DmaLend),
            2 => Ok(Self::VramDirect),
            3 => Ok(Self::NvkObject),
            _ => Err(GpuDirectError::InvalidBacking),
        }
    }
}

/// Surface capabilities advertised by `sexdisplay` to Mesa NVK (`VK_SEXOS_surface`).
///
/// Encodes into 3×`u64` PDX message words:
/// - `arg0`: `[63:32] surface_id | [31:16] max_width | [15:0] max_height`
/// - `arg1`: `[63:48] max_refresh_hz | [47:40] min_image_count | [39:32] max_image_count | [31:24] formats_mask | [23:16] present_modes_mask | [15:0] cap_flags`
/// - `arg2`: `[63:56] version(1) | [55:0] reserved(0)`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SexosSurfaceCaps {
    pub surface_id: u32,
    pub min_image_count: u8,
    pub max_image_count: u8,
    pub max_width: u16,
    pub max_height: u16,
    pub max_refresh_hz: u16,
    pub supported_formats_mask: u8,
    pub supported_present_modes_mask: u8,
    pub supports_direct_scanout: bool,
    pub supports_vram_scanout: bool,
}

impl SexosSurfaceCaps {
    pub const fn supports_format(&self, format: SwapchainFormat) -> bool {
        (self.supported_formats_mask & format.bit_mask()) != 0
    }

    pub const fn supports_present_mode(&self, mode: PresentMode) -> bool {
        (self.supported_present_modes_mask & mode.bit_mask()) != 0
    }

    /// Frame period in microseconds at `max_refresh_hz` (e.g. 2777 µs at 360 Hz).
    pub const fn min_frame_period_us(&self) -> Option<u32> {
        if self.max_refresh_hz == 0 {
            None
        } else {
            Some(1_000_000 / (self.max_refresh_hz as u32))
        }
    }

    pub fn validate(&self) -> Result<(), GpuDirectError> {
        if self.surface_id == 0 {
            return Err(GpuDirectError::InvalidSurfaceId);
        }
        if self.min_image_count < MIN_SWAPCHAIN_IMAGES
            || self.max_image_count > MAX_SWAPCHAIN_IMAGES
            || self.min_image_count > self.max_image_count
        {
            return Err(GpuDirectError::InvalidImageCount);
        }
        if self.max_width == 0
            || self.max_height == 0
            || self.max_width > MAX_SWAPCHAIN_WIDTH
            || self.max_height > MAX_SWAPCHAIN_HEIGHT
        {
            return Err(GpuDirectError::InvalidDimensions);
        }
        if self.max_refresh_hz == 0 || self.max_refresh_hz > MAX_REFRESH_HZ {
            return Err(GpuDirectError::InvalidRefreshRate);
        }
        if self.supported_formats_mask == 0
            || (self.supported_formats_mask & !SwapchainFormat::ALL_MASK) != 0
        {
            return Err(GpuDirectError::UnsupportedFormat);
        }
        if self.supported_present_modes_mask == 0
            || (self.supported_present_modes_mask & !PresentMode::ALL_MASK) != 0
        {
            return Err(GpuDirectError::UnsupportedPresentMode);
        }
        Ok(())
    }

    pub fn encode_words(&self) -> Result<[u64; 3], GpuDirectError> {
        self.validate()?;
        let mut cap_flags: u16 = 0;
        if self.supports_direct_scanout {
            cap_flags |= SURFACE_CAP_DIRECT_SCANOUT;
        }
        if self.supports_vram_scanout {
            cap_flags |= SURFACE_CAP_VRAM_SCANOUT;
        }

        let arg0 = ((self.surface_id as u64) << 32)
            | ((self.max_width as u64) << 16)
            | (self.max_height as u64);
        let arg1 = ((self.max_refresh_hz as u64) << 48)
            | ((self.min_image_count as u64) << 40)
            | ((self.max_image_count as u64) << 32)
            | ((self.supported_formats_mask as u64) << 24)
            | ((self.supported_present_modes_mask as u64) << 16)
            | (cap_flags as u64);
        let arg2 = (WIRE_VERSION_V1 as u64) << 56;
        Ok([arg0, arg1, arg2])
    }

    pub fn decode_words(words: [u64; 3]) -> Result<Self, GpuDirectError> {
        let [arg0, arg1, arg2] = words;
        let version = (arg2 >> 56) as u8;
        if version != WIRE_VERSION_V1 {
            return Err(GpuDirectError::InvalidVersion);
        }
        if arg2 & 0x00FF_FFFF_FFFF_FFFF != 0 {
            return Err(GpuDirectError::ReservedBitsNonZero);
        }
        let cap_flags = (arg1 & 0xFFFF) as u16;
        if cap_flags & !SURFACE_CAPS_VALID_MASK != 0 {
            return Err(GpuDirectError::UnknownFlags);
        }

        let caps = Self {
            surface_id: (arg0 >> 32) as u32,
            max_width: ((arg0 >> 16) & 0xFFFF) as u16,
            max_height: (arg0 & 0xFFFF) as u16,
            max_refresh_hz: (arg1 >> 48) as u16,
            min_image_count: ((arg1 >> 40) & 0xFF) as u8,
            max_image_count: ((arg1 >> 32) & 0xFF) as u8,
            supported_formats_mask: ((arg1 >> 24) & 0xFF) as u8,
            supported_present_modes_mask: ((arg1 >> 16) & 0xFF) as u8,
            supports_direct_scanout: (cap_flags & SURFACE_CAP_DIRECT_SCANOUT) != 0,
            supports_vram_scanout: (cap_flags & SURFACE_CAP_VRAM_SCANOUT) != 0,
        };
        caps.validate()?;
        Ok(caps)
    }
}

/// Zero-copy swapchain image registration descriptor (`sexgpu-nv` → `sexdisplay`).
///
/// Encodes into 3×`u64` PDX message words:
/// - `arg0`: `[63:32] surface_id | [31:16] width | [15:0] height`
/// - `arg1`: `backing_handle` (page-aligned `dma_lend` device address or VRAM address)
/// - `arg2`: `[63:56] version(1) | [55:48] image_index | [47:44] backing | [43:40] format | [39:24] (stride_bytes / 64) | [23:0] (byte_len / 4096)`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwapchainImageDesc {
    pub surface_id: u32,
    pub image_index: u8,
    pub backing: ImageBacking,
    pub format: SwapchainFormat,
    pub width: u16,
    pub height: u16,
    pub stride_bytes: u32,
    pub backing_handle: u64,
    pub byte_len: u64,
}

impl SwapchainImageDesc {
    /// Validate geometry, alignment, and backing bounds independently of surface caps.
    pub fn validate(&self) -> Result<(), GpuDirectError> {
        if self.surface_id == 0 {
            return Err(GpuDirectError::InvalidSurfaceId);
        }
        if self.image_index >= MAX_SWAPCHAIN_IMAGES {
            return Err(GpuDirectError::InvalidImageIndex);
        }
        if self.width == 0
            || self.height == 0
            || self.width > MAX_SWAPCHAIN_WIDTH
            || self.height > MAX_SWAPCHAIN_HEIGHT
        {
            return Err(GpuDirectError::InvalidDimensions);
        }
        if self.stride_bytes == 0 || self.stride_bytes % SCANOUT_STRIDE_ALIGN != 0 {
            return Err(GpuDirectError::UnalignedStride);
        }
        let min_stride = (self.width as u32)
            .checked_mul(self.format.bytes_per_pixel())
            .ok_or(GpuDirectError::InvalidDimensions)?;
        if self.stride_bytes < min_stride {
            return Err(GpuDirectError::UnalignedStride);
        }
        if self.stride_bytes / SCANOUT_STRIDE_ALIGN > u16::MAX as u32 {
            return Err(GpuDirectError::UnalignedStride);
        }

        if self.backing == ImageBacking::NvkObject {
            if self.backing_handle >> 32 == 0 {
                return Err(GpuDirectError::UnalignedAddress);
            }
        } else if self.backing_handle == 0 || self.backing_handle % PAGE_BYTES != 0 {
            return Err(GpuDirectError::UnalignedAddress);
        }
        if self.byte_len == 0 || self.byte_len % PAGE_BYTES != 0 {
            return Err(GpuDirectError::UnalignedLength);
        }
        let required_bytes = (self.stride_bytes as u64)
            .checked_mul(self.height as u64)
            .ok_or(GpuDirectError::BufferTooSmall)?;
        if self.byte_len < required_bytes {
            return Err(GpuDirectError::BufferTooSmall);
        }
        let pages = self.byte_len / PAGE_BYTES;
        if pages > 0x00FF_FFFF {
            return Err(GpuDirectError::TransferSizeOutOfBounds);
        }

        if self.backing == ImageBacking::VramDirect {
            let vram_last = self
                .backing_handle
                .checked_add(self.byte_len - 1)
                .ok_or(GpuDirectError::GpuVaOutOfBounds)?;
            if vram_last > MAX_GPU_VA {
                return Err(GpuDirectError::GpuVaOutOfBounds);
            }
        }

        Ok(())
    }

    /// [`ImageBacking::NvkObject`]: the NVK object id and the byte offset into it.
    pub const fn nvk_object(&self) -> Option<(u32, u64)> {
        match self.backing {
            ImageBacking::NvkObject => Some(((self.backing_handle >> 32) as u32, (self.backing_handle & 0xffff_ffff) * PAGE_BYTES)),
            _ => None,
        }
    }

    /// Validate that this image descriptor is compatible with the advertised [`SexosSurfaceCaps`].
    pub fn validate_against_caps(&self, caps: &SexosSurfaceCaps) -> Result<(), GpuDirectError> {
        caps.validate()?;
        self.validate()?;
        if self.surface_id != caps.surface_id {
            return Err(GpuDirectError::SurfaceMismatch);
        }
        if self.image_index >= caps.max_image_count {
            return Err(GpuDirectError::InvalidImageIndex);
        }
        if self.width > caps.max_width || self.height > caps.max_height {
            return Err(GpuDirectError::InvalidDimensions);
        }
        if !caps.supports_format(self.format) {
            return Err(GpuDirectError::UnsupportedFormat);
        }
        if self.backing == ImageBacking::VramDirect && !caps.supports_vram_scanout {
            return Err(GpuDirectError::InvalidBacking);
        }
        Ok(())
    }

    pub fn encode_words(&self) -> Result<[u64; 3], GpuDirectError> {
        self.validate()?;
        let stride_units = (self.stride_bytes / SCANOUT_STRIDE_ALIGN) as u64;
        let pages = self.byte_len / PAGE_BYTES;

        let arg0 = ((self.surface_id as u64) << 32)
            | ((self.width as u64) << 16)
            | (self.height as u64);
        let arg1 = self.backing_handle;
        let arg2 = ((WIRE_VERSION_V1 as u64) << 56)
            | ((self.image_index as u64) << 48)
            | (((self.backing as u64) & 0xF) << 44)
            | (((self.format as u64) & 0xF) << 40)
            | ((stride_units & 0xFFFF) << 24)
            | (pages & 0x00FF_FFFF);

        Ok([arg0, arg1, arg2])
    }

    pub fn decode_words(words: [u64; 3]) -> Result<Self, GpuDirectError> {
        let [arg0, arg1, arg2] = words;
        let version = (arg2 >> 56) as u8;
        if version != WIRE_VERSION_V1 {
            return Err(GpuDirectError::InvalidVersion);
        }
        let backing = ImageBacking::from_wire(((arg2 >> 44) & 0xF) as u8)?;
        let format = SwapchainFormat::from_wire(((arg2 >> 40) & 0xF) as u8)?;
        let stride_units = ((arg2 >> 24) & 0xFFFF) as u32;
        let pages = arg2 & 0x00FF_FFFF;

        let desc = Self {
            surface_id: (arg0 >> 32) as u32,
            width: ((arg0 >> 16) & 0xFFFF) as u16,
            height: (arg0 & 0xFFFF) as u16,
            image_index: ((arg2 >> 48) & 0xFF) as u8,
            backing,
            format,
            stride_bytes: stride_units * SCANOUT_STRIDE_ALIGN,
            backing_handle: arg1,
            byte_len: pages * PAGE_BYTES,
        };
        desc.validate()?;
        Ok(desc)
    }
}

/// Zero-copy presentation token with explicit Vulkan timeline semaphore points.
///
/// Encodes into 3×`u64` PDX message words:
/// - `arg0`: `[63:56] version(1) | [55:24] surface_id | [23:16] image_index | [15:8] present_mode | [7:0] flags`
/// - `arg1`: `acquire_timeline_point` (GPU must signal before `sexdisplay` scans out)
/// - `arg2`: `release_timeline_point` (`sexdisplay` signals when scanout completes)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PresentToken {
    pub surface_id: u32,
    pub image_index: u8,
    pub present_mode: PresentMode,
    pub flags: u8,
    /// Timeline semaphore value the GPU signals when rendering into `image_index` finishes.
    pub acquire_timeline_point: u64,
    /// Timeline semaphore value `sexdisplay` signals once `image_index` is released from scanout.
    pub release_timeline_point: u64,
}

impl PresentToken {
    pub fn validate(&self) -> Result<(), GpuDirectError> {
        if self.surface_id == 0 {
            return Err(GpuDirectError::InvalidSurfaceId);
        }
        if self.image_index >= MAX_SWAPCHAIN_IMAGES {
            return Err(GpuDirectError::InvalidImageIndex);
        }
        if self.flags & !PRESENT_FLAGS_VALID_MASK != 0 {
            return Err(GpuDirectError::UnknownFlags);
        }
        if (self.flags & PRESENT_FLAG_ALLOW_TEARING) != 0 && !self.present_mode.allows_tearing() {
            return Err(GpuDirectError::TearingNotAllowedForMode);
        }
        if self.acquire_timeline_point == 0
            || self.release_timeline_point <= self.acquire_timeline_point
        {
            return Err(GpuDirectError::InvalidTimelineOrder);
        }
        Ok(())
    }

    /// Validate that this present token is permitted by `caps`.
    pub fn validate_against_caps(&self, caps: &SexosSurfaceCaps) -> Result<(), GpuDirectError> {
        caps.validate()?;
        self.validate()?;
        if self.surface_id != caps.surface_id {
            return Err(GpuDirectError::SurfaceMismatch);
        }
        if self.image_index >= caps.max_image_count {
            return Err(GpuDirectError::InvalidImageIndex);
        }
        if !caps.supports_present_mode(self.present_mode) {
            return Err(GpuDirectError::UnsupportedPresentMode);
        }
        if (self.flags & PRESENT_FLAG_DIRECT_SCANOUT) != 0 && !caps.supports_direct_scanout {
            return Err(GpuDirectError::DirectScanoutUnsupported);
        }
        Ok(())
    }

    pub fn encode_words(&self) -> Result<[u64; 3], GpuDirectError> {
        self.validate()?;
        let arg0 = ((WIRE_VERSION_V1 as u64) << 56)
            | ((self.surface_id as u64) << 24)
            | ((self.image_index as u64) << 16)
            | ((self.present_mode as u64) << 8)
            | (self.flags as u64);
        Ok([arg0, self.acquire_timeline_point, self.release_timeline_point])
    }

    pub fn decode_words(words: [u64; 3]) -> Result<Self, GpuDirectError> {
        let [arg0, arg1, arg2] = words;
        let version = (arg0 >> 56) as u8;
        if version != WIRE_VERSION_V1 {
            return Err(GpuDirectError::InvalidVersion);
        }
        let present_mode = PresentMode::from_wire(((arg0 >> 8) & 0xFF) as u8)?;
        let token = Self {
            surface_id: ((arg0 >> 24) & 0xFFFF_FFFF) as u32,
            image_index: ((arg0 >> 16) & 0xFF) as u8,
            present_mode,
            flags: (arg0 & 0xFF) as u8,
            acquire_timeline_point: arg1,
            release_timeline_point: arg2,
        };
        token.validate()?;
        Ok(token)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_gds_request() -> StorageToVramRequest {
        StorageToVramRequest {
            loan_object: 0x000A_0001,
            offset: 4 * PAGE_BYTES,
            byte_len: 16 * 1024 * 1024, // 16 MiB LLM weight shard
            target_vram_va: 0x0000_0010_0000_0000,
            start_lba: 0x0000_0000_0020_0000,
            sector_size: 4096,
            flags: GDS_FLAG_CE2_ASYNC | GDS_FLAG_BYPASS_L2 | GDS_FLAG_FENCE_AFTER,
        }
    }

    fn sample_surface_caps() -> SexosSurfaceCaps {
        SexosSurfaceCaps {
            surface_id: 42,
            min_image_count: 2,
            max_image_count: 4,
            max_width: 3840,
            max_height: 2160,
            max_refresh_hz: 360,
            supported_formats_mask: SwapchainFormat::ALL_MASK,
            supported_present_modes_mask: PresentMode::ALL_MASK,
            supports_direct_scanout: true,
            supports_vram_scanout: true,
        }
    }

    #[test]
    fn gds_request_roundtrip_and_bounds() {
        let limits = DirectTransferLimits::RTX3070_DEFAULT;
        let req = sample_gds_request();
        assert_eq!(req.sector_count(), Ok(4096));

        let words = req.encode_words(&limits).unwrap();
        let decoded = StorageToVramRequest::decode_words(words, &limits).unwrap();
        assert_eq!(decoded, req);

        // Min boundary: 4 KiB with 512-byte sectors.
        let min_req = StorageToVramRequest {
            loan_object: 1,
            offset: 0,
            byte_len: MIN_TRANSFER_BYTES,
            target_vram_va: PAGE_BYTES,
            start_lba: 0,
            sector_size: 512,
            flags: 0,
        };
        assert_eq!(min_req.sector_count(), Ok(8));
        let w = min_req.encode_words(&limits).unwrap();
        assert_eq!(StorageToVramRequest::decode_words(w, &limits), Ok(min_req));

        // Max boundary: 64 MiB at 64 MiB offset inside 128 MiB window.
        let max_req = StorageToVramRequest {
            loan_object: u32::MAX,
            offset: MAX_TRANSFER_BYTES,
            byte_len: MAX_TRANSFER_BYTES,
            target_vram_va: (MAX_GPU_VA + 1) - MAX_TRANSFER_BYTES,
            start_lba: MAX_WIRE_LBA - (MAX_TRANSFER_BYTES / 4096),
            sector_size: 4096,
            flags: GDS_FLAG_CE2_ASYNC,
        };
        let w = max_req.encode_words(&limits).unwrap();
        assert_eq!(StorageToVramRequest::decode_words(w, &limits), Ok(max_req));
    }

    #[test]
    fn gds_request_rejects_invalid_inputs() {
        let limits = DirectTransferLimits::RTX3070_DEFAULT;
        let base = sample_gds_request();

        // Zero loan object
        assert_eq!(
            StorageToVramRequest { loan_object: 0, ..base }.validate(&limits),
            Err(GpuDirectError::InvalidLoanObject)
        );
        // Unaligned offset
        assert_eq!(
            StorageToVramRequest { offset: 512, ..base }.validate(&limits),
            Err(GpuDirectError::UnalignedAddress)
        );
        // Unaligned length
        assert_eq!(
            StorageToVramRequest { byte_len: 5000, ..base }.validate(&limits),
            Err(GpuDirectError::UnalignedLength)
        );
        // Too small / too large
        assert_eq!(
            StorageToVramRequest { byte_len: 0, ..base }.validate(&limits),
            Err(GpuDirectError::TransferSizeOutOfBounds)
        );
        assert_eq!(
            StorageToVramRequest { byte_len: MAX_TRANSFER_BYTES + PAGE_BYTES, ..base }
                .validate(&limits),
            Err(GpuDirectError::TransferSizeOutOfBounds)
        );
        // Exceeds 128 MiB loan window
        assert_eq!(
            StorageToVramRequest {
                offset: MAX_DMA_LEND_WINDOW_BYTES - PAGE_BYTES,
                byte_len: 2 * PAGE_BYTES,
                ..base
            }
            .validate(&limits),
            Err(GpuDirectError::LoanWindowExceeded)
        );
        // Bad sector size
        assert_eq!(
            StorageToVramRequest { sector_size: 1024, ..base }.validate(&limits),
            Err(GpuDirectError::InvalidSectorSize)
        );
        // LBA overflow past namespace end
        let small_disk = DirectTransferLimits { total_sectors: 100, ..limits };
        assert_eq!(
            StorageToVramRequest { start_lba: 96, byte_len: 32 * 1024, sector_size: 4096, ..base }
                .validate(&small_disk),
            Err(GpuDirectError::LbaOverflow)
        );
        // GPU VA overflow past 49-bit Ampere VA
        assert_eq!(
            StorageToVramRequest {
                target_vram_va: (MAX_GPU_VA + 1) - PAGE_BYTES,
                byte_len: 2 * PAGE_BYTES,
                ..base
            }
            .validate(&limits),
            Err(GpuDirectError::GpuVaOutOfBounds)
        );
        // Unknown flags
        assert_eq!(
            StorageToVramRequest { flags: 0x80, ..base }.validate(&limits),
            Err(GpuDirectError::UnknownFlags)
        );
        // Bad wire version & reserved bit 0
        let mut words = base.encode_words(&limits).unwrap();
        words[0] |= 1;
        assert_eq!(
            StorageToVramRequest::decode_words(words, &limits),
            Err(GpuDirectError::ReservedBitsNonZero)
        );
        let mut words = base.encode_words(&limits).unwrap();
        words[2] ^= 1u64 << 56;
        assert_eq!(
            StorageToVramRequest::decode_words(words, &limits),
            Err(GpuDirectError::InvalidVersion)
        );
    }

    #[test]
    fn gds_completion_roundtrip_and_validation() {
        let ok = StorageToVramCompletion {
            loan_object: 77,
            status: TransferStatus::Ok,
            bytes_transferred: 8 * 1024 * 1024,
            ce_fence_value: 0xDEAD_BEEF_0000_0042,
            elapsed_us: 620,
        };
        let words = ok.encode_words().unwrap();
        assert_eq!(StorageToVramCompletion::decode_words(words), Ok(ok));

        // Error completion with 0 bytes transferred is valid.
        let err = StorageToVramCompletion {
            loan_object: 77,
            status: TransferStatus::IommuFault,
            bytes_transferred: 0,
            ce_fence_value: 0,
            elapsed_us: 12,
        };
        let words = err.encode_words().unwrap();
        assert_eq!(StorageToVramCompletion::decode_words(words), Ok(err));

        // Ok with 0 bytes transferred is rejected.
        assert_eq!(
            StorageToVramCompletion { bytes_transferred: 0, ..ok }.validate(),
            Err(GpuDirectError::TransferSizeOutOfBounds)
        );
        // Unknown status wire code rejected.
        let mut bad = ok.encode_words().unwrap();
        bad[2] = (bad[2] & !(0xFFu64 << 48)) | (99u64 << 48);
        assert_eq!(StorageToVramCompletion::decode_words(bad), Err(GpuDirectError::InvalidStatus));
    }

    #[test]
    fn surface_caps_roundtrip_and_queries() {
        let caps = sample_surface_caps();
        assert!(caps.supports_format(SwapchainFormat::Xrgb8888));
        assert!(caps.supports_format(SwapchainFormat::Argb8888));
        assert!(caps.supports_format(SwapchainFormat::A2Rgb10));
        assert!(caps.supports_format(SwapchainFormat::Fp16LinearRec2020));
        assert!(caps.supports_present_mode(PresentMode::Immediate));
        assert!(caps.supports_present_mode(PresentMode::Mailbox));
        assert!(caps.supports_present_mode(PresentMode::Fifo));
        assert!(caps.supports_present_mode(PresentMode::Vrr));
        assert_eq!(caps.min_frame_period_us(), Some(2777));
        assert!(caps.min_frame_period_us().unwrap() < DIRECT_SCANOUT_LATENCY_BUDGET_US);

        let words = caps.encode_words().unwrap();
        assert_eq!(SexosSurfaceCaps::decode_words(words), Ok(caps));

        // Reject > 360 Hz refresh rate.
        assert_eq!(
            SexosSurfaceCaps { max_refresh_hz: 361, ..caps }.validate(),
            Err(GpuDirectError::InvalidRefreshRate)
        );
        // Reject reserved bits in arg2.
        let mut bad = words;
        bad[2] |= 1;
        assert_eq!(SexosSurfaceCaps::decode_words(bad), Err(GpuDirectError::ReservedBitsNonZero));
    }

    #[test]
    fn swapchain_image_desc_roundtrip_and_caps_check() {
        let caps = sample_surface_caps();

        // 4K HDR10 FP16 Linear Rec.2020 VRAM-direct image.
        let stride = 3840 * SwapchainFormat::Fp16LinearRec2020.bytes_per_pixel(); // 30720 (64-byte aligned)
        let raw_bytes = (stride as u64) * 2160;
        let byte_len = (raw_bytes + PAGE_BYTES - 1) & !(PAGE_BYTES - 1);
        let img = SwapchainImageDesc {
            surface_id: 42,
            image_index: 2,
            backing: ImageBacking::VramDirect,
            format: SwapchainFormat::Fp16LinearRec2020,
            width: 3840,
            height: 2160,
            stride_bytes: stride,
            backing_handle: 0x0000_0002_0000_0000,
            byte_len,
        };
        assert!(img.format.is_hdr());
        assert_eq!(img.validate_against_caps(&caps), Ok(()));
        let words = img.encode_words().unwrap();
        assert_eq!(SwapchainImageDesc::decode_words(words), Ok(img));

        // Buffer too small rejected.
        assert_eq!(
            SwapchainImageDesc { byte_len: byte_len - PAGE_BYTES, ..img }.validate(),
            Err(GpuDirectError::BufferTooSmall)
        );
        // Unaligned stride rejected.
        assert_eq!(
            SwapchainImageDesc { stride_bytes: stride + 4, ..img }.validate(),
            Err(GpuDirectError::UnalignedStride)
        );
        // VRAM backing rejected if surface caps disallow VRAM scanout.
        let no_vram = SexosSurfaceCaps { supports_vram_scanout: false, ..caps };
        assert_eq!(img.validate_against_caps(&no_vram), Err(GpuDirectError::InvalidBacking));
    }

    #[test]
    fn present_token_roundtrip_and_timeline_checks() {
        let caps = sample_surface_caps();
        let token = PresentToken {
            surface_id: 42,
            image_index: 1,
            present_mode: PresentMode::Vrr,
            flags: PRESENT_FLAG_DIRECT_SCANOUT | PRESENT_FLAG_ALLOW_TEARING,
            acquire_timeline_point: 1001,
            release_timeline_point: 1002,
        };
        assert_eq!(token.validate_against_caps(&caps), Ok(()));
        let words = token.encode_words().unwrap();
        assert_eq!(PresentToken::decode_words(words), Ok(token));

        // Tearing forbidden on FIFO or Mailbox.
        assert_eq!(
            PresentToken { present_mode: PresentMode::Fifo, ..token }.validate(),
            Err(GpuDirectError::TearingNotAllowedForMode)
        );
        assert_eq!(
            PresentToken { present_mode: PresentMode::Mailbox, ..token }.validate(),
            Err(GpuDirectError::TearingNotAllowedForMode)
        );
        // Release must be strictly greater than acquire, and acquire > 0.
        assert_eq!(
            PresentToken { acquire_timeline_point: 0, release_timeline_point: 1, ..token }
                .validate(),
            Err(GpuDirectError::InvalidTimelineOrder)
        );
        assert_eq!(
            PresentToken { acquire_timeline_point: 50, release_timeline_point: 50, ..token }
                .validate(),
            Err(GpuDirectError::InvalidTimelineOrder)
        );
        // Direct scanout rejected when surface doesn't support it.
        let no_direct = SexosSurfaceCaps { supports_direct_scanout: false, ..caps };
        assert_eq!(
            token.validate_against_caps(&no_direct),
            Err(GpuDirectError::DirectScanoutUnsupported)
        );
    }
}
