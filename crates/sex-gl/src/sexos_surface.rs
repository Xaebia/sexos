// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Zero-Copy `VK_SEXOS_surface` Swapchain Contract, `Canvas3dDirectSurface`,
//! and `SexGpuNvSimulator` for direct scanout (`sex-gl` -> `sexgpu-nv` / `sexdisplay`).
//!
//! Pure `#![no_std]` + `alloc` wire contracts and host-runnable simulator.

use alloc::vec::Vec;

use crate::canvas_gl_bridge::{Canvas3dContext, Canvas3dError, DisplaySurfaceView};

/// Wire contract version packed into PDX message headers.
pub const WIRE_VERSION_V1: u8 = 1;

/// Architectural page alignment for `dma_lend` staging buffers and GPU VA targets.
pub const PAGE_BYTES: u64 = 4096;

/// Maximum 49-bit Ampere GPU virtual address (inclusive).
pub const MAX_GPU_VA: u64 = (1u64 << 49) - 1;

/// Display plane pitch alignment in bytes (`display_frames::IntelScanout` / NVK).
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

/// Bounded history capacity retained by [`SexGpuNvSimulator::presented_tokens`].
pub const MAX_SIMULATOR_PRESENT_HISTORY: usize = 256;

// ── PDX Opcodes ─────────────────────────────────────────────────────────────

/// Query [`SexosSurfaceCaps`] from `sexgpu-nv` / `sexdisplay` for `VK_SEXOS_surface`.
pub const OP_SWAPCHAIN_QUERY_CAPS: u64 = 0x5357_4331;
/// Register a [`SwapchainImageDesc`] for direct scanout.
pub const OP_SWAPCHAIN_REGISTER_IMAGE: u64 = 0x5357_4332;
/// Present a swapchain image via [`PresentToken`] with explicit timeline points.
pub const OP_SWAPCHAIN_PRESENT: u64 = 0x5357_4333;

// ── Surface Capability & Present Flags ──────────────────────────────────────

/// Surface supports zero-copy `sexdisplay` direct scanout.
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

/// Validation and wire-decoding errors for `VK_SEXOS_surface` swapchain contracts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuDirectError {
    InvalidVersion,
    ReservedBitsNonZero,
    UnknownFlags,
    UnalignedAddress,
    UnalignedLength,
    UnalignedStride,
    TransferSizeOutOfBounds,
    GpuVaOutOfBounds,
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
    ImageNotRegistered,
    UnsupportedOpcode,
}

/// Alias for `VK_SEXOS_surface` errors.
pub type SexosSurfaceError = GpuDirectError;

/// Pixel format supported by `VK_SEXOS_surface` and `sexdisplay` direct scanout.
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

pub type SexosPixelFormat = SwapchainFormat;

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

pub type SexosPresentMode = PresentMode;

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
    /// GDDR6 VRAM-resident scanout surface.
    VramDirect = 2,
}

impl ImageBacking {
    pub const fn from_wire(raw: u8) -> Result<Self, GpuDirectError> {
        match raw {
            1 => Ok(Self::DmaLend),
            2 => Ok(Self::VramDirect),
            _ => Err(GpuDirectError::InvalidBacking),
        }
    }
}

/// Surface capabilities advertised by `sexdisplay`/`sexgpu-nv` (`VK_SEXOS_surface`).
///
/// Encodes into 3x`u64` PDX message words:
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

    /// Frame period in microseconds at `max_refresh_hz` (e.g. 2777 us at 360 Hz).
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

/// Zero-copy swapchain image registration descriptor (`sexgpu-nv` -> `sexdisplay`).
///
/// Encodes into 3x`u64` PDX message words:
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

        if self.backing_handle == 0 || self.backing_handle % PAGE_BYTES != 0 {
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
/// Encodes into 3x`u64` PDX message words:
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

// ── Zero-Alloc PDX Swapchain Registry (usable inside `sexgpu-nv` `#![no_std]`) ──

/// Fixed-storage `VK_SEXOS_surface` PDX swapchain state machine (`0` heap allocations).
///
/// Used directly by `servers/sexgpu-nv` for `OP_SWAPCHAIN_*` PDX dispatch hooks and
/// wrapped by [`SexGpuNvSimulator`] on the host.
#[derive(Clone, Copy, Debug)]
pub struct PdxSwapchainState {
    caps: SexosSurfaceCaps,
    registered_images: [Option<SwapchainImageDesc>; MAX_SWAPCHAIN_IMAGES as usize],
    last_acquire_point: u64,
    last_release_point: u64,
    last_presented_image: Option<u8>,
    total_presents: u64,
    direct_scanout_count: u64,
    frame_latency_us: u32,
}

impl PdxSwapchainState {
    /// Default RTX direct-scanout surface capabilities (3840x2160 @ 240 Hz).
    pub const fn default_rtx_caps() -> SexosSurfaceCaps {
        SexosSurfaceCaps {
            surface_id: 1,
            min_image_count: 2,
            max_image_count: 4,
            max_width: 3840,
            max_height: 2160,
            max_refresh_hz: 240,
            supported_formats_mask: SwapchainFormat::ALL_MASK,
            supported_present_modes_mask: PresentMode::ALL_MASK,
            supports_direct_scanout: true,
            supports_vram_scanout: true,
        }
    }

    /// Creates a new `PdxSwapchainState` in a `const` context (suitable for `static mut`).
    pub const fn new_unchecked(caps: SexosSurfaceCaps) -> Self {
        Self {
            caps,
            registered_images: [None; MAX_SWAPCHAIN_IMAGES as usize],
            last_acquire_point: 0,
            last_release_point: 0,
            last_presented_image: None,
            total_presents: 0,
            direct_scanout_count: 0,
            frame_latency_us: 0,
        }
    }

    pub fn new(caps: SexosSurfaceCaps) -> Result<Self, GpuDirectError> {
        caps.validate()?;
        Ok(Self::new_unchecked(caps))
    }

    #[inline]
    pub const fn caps(&self) -> SexosSurfaceCaps {
        self.caps
    }

    #[inline]
    pub const fn total_presents(&self) -> u64 {
        self.total_presents
    }

    #[inline]
    pub const fn direct_scanout_count(&self) -> u64 {
        self.direct_scanout_count
    }

    #[inline]
    pub const fn frame_latency_us(&self) -> u32 {
        self.frame_latency_us
    }

    #[inline]
    pub const fn last_presented_image(&self) -> Option<u8> {
        self.last_presented_image
    }

    pub fn registered_image(&self, idx: u8) -> Option<&SwapchainImageDesc> {
        self.registered_images.get(idx as usize).and_then(|o| o.as_ref())
    }

    /// Dispatches `OP_SWAPCHAIN_QUERY_CAPS`, `OP_SWAPCHAIN_REGISTER_IMAGE`, or
    /// `OP_SWAPCHAIN_PRESENT` using the 3x`u64` PDX wire contract.
    pub fn dispatch_pdx(
        &mut self,
        opcode: u64,
        words: [u64; 3],
    ) -> Result<[u64; 3], GpuDirectError> {
        match opcode {
            OP_SWAPCHAIN_QUERY_CAPS => self.caps.encode_words(),
            OP_SWAPCHAIN_REGISTER_IMAGE => {
                let desc = SwapchainImageDesc::decode_words(words)?;
                desc.validate_against_caps(&self.caps)?;
                self.registered_images[desc.image_index as usize] = Some(desc);
                desc.encode_words()
            }
            OP_SWAPCHAIN_PRESENT => {
                let token = PresentToken::decode_words(words)?;
                token.validate_against_caps(&self.caps)?;
                let Some(img) = self.registered_images[token.image_index as usize] else {
                    return Err(GpuDirectError::ImageNotRegistered);
                };
                if img.surface_id != token.surface_id {
                    return Err(GpuDirectError::SurfaceMismatch);
                }
                if token.acquire_timeline_point <= self.last_acquire_point {
                    return Err(GpuDirectError::InvalidTimelineOrder);
                }
                self.last_acquire_point = token.acquire_timeline_point;
                self.last_release_point = token.release_timeline_point;
                self.last_presented_image = Some(token.image_index);
                self.total_presents = self.total_presents.saturating_add(1);
                let direct = (token.flags & PRESENT_FLAG_DIRECT_SCANOUT) != 0;
                if direct {
                    self.direct_scanout_count = self.direct_scanout_count.saturating_add(1);
                }
                // Deterministic modeled scanout latency within the 3000 us direct-scanout ceiling.
                let base_us = if direct { 650 } else { 1_850 };
                self.frame_latency_us = base_us.min(DIRECT_SCANOUT_LATENCY_BUDGET_US);
                token.encode_words()
            }
            _ => Err(GpuDirectError::UnsupportedOpcode),
        }
    }
}

// ── Host Simulator (`SexGpuNvSimulator`) & `Canvas3dDirectSurface` ──────────

/// Deterministic host simulator for `sexgpu-nv` + `VK_SEXOS_surface` direct scanout.
#[derive(Clone, Debug)]
pub struct SexGpuNvSimulator {
    state: PdxSwapchainState,
    presented_tokens: Vec<PresentToken>,
}

impl SexGpuNvSimulator {
    pub fn new(caps: SexosSurfaceCaps) -> Result<Self, GpuDirectError> {
        Ok(Self {
            state: PdxSwapchainState::new(caps)?,
            presented_tokens: Vec::new(),
        })
    }

    pub fn default_rtx() -> Self {
        Self {
            state: PdxSwapchainState::new_unchecked(PdxSwapchainState::default_rtx_caps()),
            presented_tokens: Vec::new(),
        }
    }

    pub fn dispatch_pdx(
        &mut self,
        opcode: u64,
        words: [u64; 3],
    ) -> Result<[u64; 3], GpuDirectError> {
        let out = self.state.dispatch_pdx(opcode, words)?;
        if opcode == OP_SWAPCHAIN_PRESENT {
            let token = PresentToken::decode_words(words)?;
            if self.presented_tokens.len() >= MAX_SIMULATOR_PRESENT_HISTORY {
                self.presented_tokens.remove(0);
            }
            self.presented_tokens.push(token);
        }
        Ok(out)
    }

    pub fn query_caps(&self) -> SexosSurfaceCaps {
        self.state.caps()
    }

    pub fn register_image(&mut self, desc: SwapchainImageDesc) -> Result<(), GpuDirectError> {
        let words = desc.encode_words()?;
        self.dispatch_pdx(OP_SWAPCHAIN_REGISTER_IMAGE, words)?;
        Ok(())
    }

    pub fn present(&mut self, token: PresentToken) -> Result<u32, GpuDirectError> {
        let words = token.encode_words()?;
        self.dispatch_pdx(OP_SWAPCHAIN_PRESENT, words)?;
        Ok(self.state.frame_latency_us())
    }

    #[inline]
    pub fn presented_tokens(&self) -> &[PresentToken] {
        &self.presented_tokens
    }

    #[inline]
    pub const fn total_presents(&self) -> u64 {
        self.state.total_presents()
    }

    #[inline]
    pub const fn direct_scanout_count(&self) -> u64 {
        self.state.direct_scanout_count()
    }

    #[inline]
    pub const fn frame_latency_us(&self) -> u32 {
        self.state.frame_latency_us()
    }

    #[inline]
    pub fn registered_image(&self, idx: u8) -> Option<&SwapchainImageDesc> {
        self.state.registered_image(idx)
    }
}

/// Errors returned by [`Canvas3dDirectSurface`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Canvas3dDirectError {
    Canvas(Canvas3dError),
    Swapchain(GpuDirectError),
    NotRegistered,
}

impl From<Canvas3dError> for Canvas3dDirectError {
    fn from(err: Canvas3dError) -> Self {
        Self::Canvas(err)
    }
}

impl From<GpuDirectError> for Canvas3dDirectError {
    fn from(err: GpuDirectError) -> Self {
        Self::Swapchain(err)
    }
}

/// Direct `Canvas3dContext` (`WebGl2` | `WebGpu` | `WebXr`) swapchain surface
/// bound straight to `VK_SEXOS_surface` `PresentToken`s with zero intermediate copies.
#[derive(Clone, Debug)]
pub struct Canvas3dDirectSurface {
    canvas: Canvas3dContext,
    surface_id: u32,
    image_count: u8,
    current_image: u8,
    format: SwapchainFormat,
    present_mode: PresentMode,
    next_timeline_point: u64,
    registered: bool,
    last_caps: Option<SexosSurfaceCaps>,
    last_present_token: Option<PresentToken>,
}

impl Canvas3dDirectSurface {
    pub fn new(
        canvas: Canvas3dContext,
        surface_id: u32,
        present_mode: PresentMode,
    ) -> Result<Self, GpuDirectError> {
        if surface_id == 0 {
            return Err(GpuDirectError::InvalidSurfaceId);
        }
        Ok(Self {
            canvas,
            surface_id,
            image_count: MIN_SWAPCHAIN_IMAGES,
            current_image: 0,
            format: SwapchainFormat::Argb8888,
            present_mode,
            next_timeline_point: 1,
            registered: false,
            last_caps: None,
            last_present_token: None,
        })
    }

    /// Queries `VK_SEXOS_surface` capabilities and registers double-buffered swapchain
    /// images directly with `sexgpu-nv` (`SexGpuNvSimulator`).
    pub fn bind_and_register(
        &mut self,
        sim: &mut SexGpuNvSimulator,
        backing: ImageBacking,
        base_backing_handle: u64,
    ) -> Result<SexosSurfaceCaps, GpuDirectError> {
        let caps_words = sim.dispatch_pdx(OP_SWAPCHAIN_QUERY_CAPS, [0; 3])?;
        let caps = SexosSurfaceCaps::decode_words(caps_words)?;
        if caps.surface_id != self.surface_id {
            return Err(GpuDirectError::SurfaceMismatch);
        }
        if !caps.supports_format(self.format) {
            return Err(GpuDirectError::UnsupportedFormat);
        }
        if !caps.supports_present_mode(self.present_mode) {
            return Err(GpuDirectError::UnsupportedPresentMode);
        }

        let (bw, bh) = self.canvas.swapchain().backing_size();
        if bw > caps.max_width as u32 || bh > caps.max_height as u32 {
            return Err(GpuDirectError::InvalidDimensions);
        }
        let width = bw as u16;
        let height = bh as u16;
        let raw_stride = bw * self.format.bytes_per_pixel();
        let stride_bytes =
            raw_stride.div_ceil(SCANOUT_STRIDE_ALIGN) * SCANOUT_STRIDE_ALIGN;
        let raw_bytes = (stride_bytes as u64) * (height as u64);
        let byte_len = raw_bytes.div_ceil(PAGE_BYTES) * PAGE_BYTES;

        self.image_count = caps.min_image_count;
        self.current_image = 0;

        for idx in 0..self.image_count {
            let handle = base_backing_handle
                .checked_add((idx as u64) * byte_len)
                .ok_or(GpuDirectError::GpuVaOutOfBounds)?;
            let desc = SwapchainImageDesc {
                surface_id: self.surface_id,
                image_index: idx,
                backing,
                format: self.format,
                width,
                height,
                stride_bytes,
                backing_handle: handle,
                byte_len,
            };
            let words = desc.encode_words()?;
            sim.dispatch_pdx(OP_SWAPCHAIN_REGISTER_IMAGE, words)?;
        }

        self.registered = true;
        self.last_caps = Some(caps);
        Ok(caps)
    }

    /// Presents the `Canvas3dContext` swapchain directly via `OP_SWAPCHAIN_PRESENT`
    /// when dirty, skipping clean frames with `Ok(None)`.
    pub fn present_direct(
        &mut self,
        sim: &mut SexGpuNvSimulator,
    ) -> Result<Option<PresentToken>, Canvas3dDirectError> {
        if !self.registered {
            return Err(Canvas3dDirectError::NotRegistered);
        }
        if !self.canvas.present()? {
            return Ok(None);
        }
        let acquire = self.next_timeline_point;
        let release = acquire + 1;
        self.next_timeline_point += 2;

        let token = PresentToken {
            surface_id: self.surface_id,
            image_index: self.current_image,
            present_mode: self.present_mode,
            flags: PRESENT_FLAG_DIRECT_SCANOUT,
            acquire_timeline_point: acquire,
            release_timeline_point: release,
        };
        let words = token.encode_words()?;
        sim.dispatch_pdx(OP_SWAPCHAIN_PRESENT, words)?;

        self.current_image = (self.current_image + 1) % self.image_count;
        self.last_present_token = Some(token);
        Ok(Some(token))
    }

    #[inline]
    pub const fn canvas(&self) -> &Canvas3dContext {
        &self.canvas
    }

    #[inline]
    pub fn canvas_mut(&mut self) -> &mut Canvas3dContext {
        &mut self.canvas
    }

    #[inline]
    pub const fn surface_id(&self) -> u32 {
        self.surface_id
    }

    #[inline]
    pub const fn is_registered(&self) -> bool {
        self.registered
    }

    #[inline]
    pub const fn last_caps(&self) -> Option<SexosSurfaceCaps> {
        self.last_caps
    }

    #[inline]
    pub const fn last_present_token(&self) -> Option<PresentToken> {
        self.last_present_token
    }

    #[inline]
    pub fn front_buffer_rgba8(&self) -> &[u8] {
        self.canvas.front_buffer_rgba8()
    }

    #[inline]
    pub fn display_surface_view(&self) -> DisplaySurfaceView<'_> {
        self.canvas.display_surface_view()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::canvas_gl_bridge::{Canvas3dAttributes, CanvasContextKind, ThreeJsMesh, ThreeJsPassParams, ThreeJsVertex};
    use crate::threejs_materials::{mat4_identity, MeshBasicMaterial, SceneLights, ThreeMaterial};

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

        assert_eq!(
            SexosSurfaceCaps { max_refresh_hz: 361, ..caps }.validate(),
            Err(GpuDirectError::InvalidRefreshRate)
        );
        let mut bad = words;
        bad[2] |= 1;
        assert_eq!(
            SexosSurfaceCaps::decode_words(bad),
            Err(GpuDirectError::ReservedBitsNonZero)
        );
    }

    #[test]
    fn swapchain_image_desc_and_present_token_roundtrip() {
        let caps = sample_surface_caps();
        let stride = 3840 * SwapchainFormat::Fp16LinearRec2020.bytes_per_pixel();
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
        assert_eq!(img.validate_against_caps(&caps), Ok(()));
        let words = img.encode_words().unwrap();
        assert_eq!(SwapchainImageDesc::decode_words(words), Ok(img));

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
    }

    #[test]
    fn canvas3d_direct_surface_binds_and_presents_via_sexgpu_nv_simulator() {
        let mut sim = SexGpuNvSimulator::new(sample_surface_caps()).unwrap();
        let ctx = Canvas3dContext::new(
            CanvasContextKind::WebGpu,
            160,
            120,
            1.0,
            Canvas3dAttributes::default(),
        )
        .unwrap();
        let mut surface =
            Canvas3dDirectSurface::new(ctx, 42, PresentMode::Vrr).unwrap();
        let caps = surface
            .bind_and_register(&mut sim, ImageBacking::VramDirect, 0x0000_0001_0000_0000)
            .unwrap();
        assert_eq!(caps.surface_id, 42);
        assert!(surface.is_registered());
        assert!(sim.registered_image(0).is_some());
        assert!(sim.registered_image(1).is_some());

        // Clean canvas skips present.
        assert_eq!(surface.present_direct(&mut sim), Ok(None));

        // Render a Three.js pass and present directly.
        let verts = [
            ThreeJsVertex::new([-0.5, -0.5, 0.0], [0.0, 0.0, 1.0]),
            ThreeJsVertex::new([0.5, -0.5, 0.0], [0.0, 0.0, 1.0]),
            ThreeJsVertex::new([0.0, 0.5, 0.0], [0.0, 0.0, 1.0]),
        ];
        let idx = [[0, 1, 2]];
        let mat = ThreeMaterial::Basic(MeshBasicMaterial::default());
        let mesh = ThreeJsMesh::new(&verts, &idx, mat);
        let mut lights = SceneLights::default();
        surface
            .canvas_mut()
            .render_threejs_pass(
                &ThreeJsPassParams {
                    view_proj: mat4_identity(),
                    camera_position: [0.0, 0.0, 2.0],
                    meshes: &[mesh],
                    clear_color: Some([10, 20, 30, 255]),
                    clear_depth: true,
                    update_shadow_maps: false,
                    viewport: None,
                },
                &mut lights,
            )
            .unwrap();

        let token = surface.present_direct(&mut sim).unwrap().unwrap();
        assert_eq!(token.surface_id, 42);
        assert_eq!(token.image_index, 0);
        assert_eq!(sim.total_presents(), 1);
        assert_eq!(sim.direct_scanout_count(), 1);
        assert!(sim.frame_latency_us() <= DIRECT_SCANOUT_LATENCY_BUDGET_US);
    }
}
