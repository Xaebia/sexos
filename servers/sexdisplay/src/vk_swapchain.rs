// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Server-side `VK_SEXOS_surface` / `VK_KHR_swapchain` GPU-direct handler for `sexdisplay`.
//!
//! Handles PDX opcodes `0x5357_4331..=0x5357_4333` (`OP_SWAPCHAIN_QUERY_CAPS`,
//! `OP_SWAPCHAIN_REGISTER_IMAGE`, `OP_SWAPCHAIN_PRESENT`) defined in
//! [`sex_pdx::gpu_direct`].
//!
//! Zero heap allocation (`no_std`, fixed-size BSS tables) to keep `sexdisplay`
//! memory footprint minimal.

#![allow(dead_code)]

use sex_pdx::gpu_direct::{
    GpuDirectError, ImageBacking, PresentMode, PresentToken, SexosSurfaceCaps, SwapchainFormat,
    SwapchainImageDesc, MAX_REFRESH_HZ, MAX_SWAPCHAIN_HEIGHT, MAX_SWAPCHAIN_WIDTH,
    MIN_SWAPCHAIN_IMAGES, SURFACE_CAP_DIRECT_SCANOUT, SURFACE_CAP_VRAM_SCANOUT,
};

/// Maximum concurrent active Vulkan swapchain surfaces tracked by `sexdisplay`.
pub const MAX_SWAPCHAINS: usize = 8;

/// Maximum registered swapchain images per surface.
pub const MAX_IMAGES_PER_SWAPCHAIN: usize = 4;

/// Default maximum width advertised when framebuffer geometry is not yet initialized.
pub const DEFAULT_MAX_WIDTH: u16 = 3840;

/// Default maximum height advertised when framebuffer geometry is not yet initialized.
pub const DEFAULT_MAX_HEIGHT: u16 = 2160;

/// Fallback refresh rate advertised in Hz only when no live panel mode exists yet.
pub const DEFAULT_MAX_REFRESH_HZ: u16 = 60;

/// Resolve live swapchain maximum refresh rate in Hz from display driver mode timing
/// (`active_refresh_mhz`, e.g. `360_000` -> `360`) or connected monitor topology,
/// falling back to `60 Hz` only when neither is initialized yet.
pub fn resolve_max_refresh_hz(active_mhz: Option<u32>, topology_hz: Option<u16>) -> u16 {
    if let Some(mhz) = active_mhz.filter(|&m| m >= 1000) {
        let hz = ((mhz + 500) / 1000).clamp(1, MAX_REFRESH_HZ as u32) as u16;
        return hz;
    }
    if let Some(hz) = topology_hz.filter(|&h| h > 0) {
        return hz.min(MAX_REFRESH_HZ);
    }
    DEFAULT_MAX_REFRESH_HZ
}

/// Supported SDR BGRA8_UNORM (`Xrgb8888` | `Argb8888`) pixel formats bitmask.
pub const SUPPORTED_FORMATS_MASK: u8 =
    SwapchainFormat::Xrgb8888.bit_mask() | SwapchainFormat::Argb8888.bit_mask();

/// Supported present modes bitmask (`IMMEDIATE | MAILBOX | FIFO`).
pub const SUPPORTED_PRESENT_MODES_MASK: u8 =
    PresentMode::Immediate.bit_mask() | PresentMode::Mailbox.bit_mask() | PresentMode::Fifo.bit_mask();

// ── PDX Reply Status Codes ──────────────────────────────────────────────────
// Error codes set bit 63 so they never collide with packed `SwapchainCaps`
// replies (where `[63:48]` is `max_refresh_hz <= 360`, so bit 63 is always 0).

/// Operation succeeded.
pub const STATUS_OK: u64 = 0;
/// Error bit flag distinguishing error status replies from packed caps words.
pub const STATUS_ERR_FLAG: u64 = 1u64 << 63;
/// Malformed wire message, invalid version, reserved bits, or invalid surface id.
pub const STATUS_ERR_INVALID_ARGS: u64 = STATUS_ERR_FLAG | 1;
/// Requested pixel format is not supported by this display surface.
pub const STATUS_ERR_UNSUPPORTED_FORMAT: u64 = STATUS_ERR_FLAG | 2;
/// Requested present mode or tearing flag is not supported.
pub const STATUS_ERR_UNSUPPORTED_MODE: u64 = STATUS_ERR_FLAG | 3;
/// Caller PD is zero or does not own the target swapchain surface.
pub const STATUS_ERR_INVALID_OWNER: u64 = STATUS_ERR_FLAG | 4;
/// All `MAX_SWAPCHAINS` surface slots are currently occupied.
pub const STATUS_ERR_OUT_OF_SLOTS: u64 = STATUS_ERR_FLAG | 5;
/// Target image slot has not been registered for this surface.
pub const STATUS_ERR_IMAGE_NOT_FOUND: u64 = STATUS_ERR_FLAG | 6;
/// Target surface has no registered swapchain.
pub const STATUS_ERR_SURFACE_NOT_FOUND: u64 = STATUS_ERR_FLAG | 7;
/// Invalid or regressive timeline semaphore ordering.
pub const STATUS_ERR_INVALID_TIMELINE: u64 = STATUS_ERR_FLAG | 8;
/// Dimensions, stride, alignment, or buffer length out of bounds.
pub const STATUS_ERR_BOUNDS: u64 = STATUS_ERR_FLAG | 9;

/// Packed 64-bit capability word returned by `OP_SWAPCHAIN_QUERY_CAPS` (`0x5357_4331`).
///
/// Layout matches `SexosSurfaceCaps::encode_words()[1]`:
/// - `[63:48]` `max_refresh_hz`
/// - `[47:40]` `min_image_count` (2)
/// - `[39:32]` `max_image_count` (4)
/// - `[31:24]` `supported_formats_mask` (`Xrgb8888 | Argb8888`)
/// - `[23:16]` `supported_present_modes_mask` (`Immediate | Mailbox | Fifo`)
/// - `[15:0]`  `cap_flags` (`SURFACE_CAP_DIRECT_SCANOUT | SURFACE_CAP_VRAM_SCANOUT`)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwapchainCaps(pub u64);

impl SwapchainCaps {
    /// Pack a validated [`SexosSurfaceCaps`] into a single 64-bit PDX reply word.
    pub const fn pack(caps: &SexosSurfaceCaps) -> Self {
        let mut cap_flags: u16 = 0;
        if caps.supports_direct_scanout {
            cap_flags |= SURFACE_CAP_DIRECT_SCANOUT;
        }
        if caps.supports_vram_scanout {
            cap_flags |= SURFACE_CAP_VRAM_SCANOUT;
        }
        let word = ((caps.max_refresh_hz as u64) << 48)
            | ((caps.min_image_count as u64) << 40)
            | ((caps.max_image_count as u64) << 32)
            | ((caps.supported_formats_mask as u64) << 24)
            | ((caps.supported_present_modes_mask as u64) << 16)
            | (cap_flags as u64);
        Self(word)
    }

    pub const fn raw(self) -> u64 {
        self.0
    }

    pub const fn max_refresh_hz(self) -> u16 {
        (self.0 >> 48) as u16
    }

    pub const fn min_image_count(self) -> u8 {
        ((self.0 >> 40) & 0xFF) as u8
    }

    pub const fn max_image_count(self) -> u8 {
        ((self.0 >> 32) & 0xFF) as u8
    }

    pub const fn supported_formats_mask(self) -> u8 {
        ((self.0 >> 24) & 0xFF) as u8
    }

    pub const fn supported_present_modes_mask(self) -> u8 {
        ((self.0 >> 16) & 0xFF) as u8
    }

    pub const fn cap_flags(self) -> u16 {
        (self.0 & 0xFFFF) as u16
    }
}

/// Extract `surface_id` from a `QUERY_CAPS` request's `arg0`.
///
/// Accepts `surface_id` in the low 32 bits (standard SexOS PDX convention) or
/// high 32 bits (matching `SexosSurfaceCaps::arg0` layout).
#[inline]
pub const fn decode_query_surface_id(arg0: u64) -> u32 {
    let low = arg0 as u32;
    if low != 0 {
        low
    } else {
        (arg0 >> 32) as u32
    }
}

/// A single registered swapchain image buffer belonging to a surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageSlot {
    pub active: bool,
    pub owner_pd: u32,
    pub surface_id: u32,
    pub image_id: u8,
    pub width: u16,
    pub height: u16,
    pub stride_bytes: u32,
    pub byte_len: u64,
    pub format: SwapchainFormat,
    pub backing: ImageBacking,
    pub dma_handle: u64,
}

impl ImageSlot {
    pub const EMPTY: Self = Self {
        active: false,
        owner_pd: 0,
        surface_id: 0,
        image_id: 0,
        width: 0,
        height: 0,
        stride_bytes: 0,
        byte_len: 0,
        format: SwapchainFormat::Xrgb8888,
        backing: ImageBacking::DmaLend,
        dma_handle: 0,
    };
}

/// A presented image the desktop compositor reads straight from the program's GPU memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShownImage {
    pub object: u32,
    pub offset: u64,
    pub stride_bytes: u32,
    pub width: u16,
    pub height: u16,
}

/// Present reply (not an error, tagged "SWCC" so a program tells it from Display's
/// other answers): the desktop compositor draws this image straight from GPU
/// memory, so the program need not copy it into its window page.
pub const STATUS_COMPOSED: u64 = 0x5357_4343_0000_0001;

/// Latest presented image and Vulkan timeline semaphore points for a swapchain surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PresentedFrame {
    pub image_id: u8,
    pub present_mode: PresentMode,
    pub flags: u8,
    pub acquire_timeline_point: u64,
    pub release_timeline_point: u64,
    pub present_seq: u64,
    /// True until `sexdisplay` publishes/consumes the presented frame.
    pub dirty: bool,
}

/// Outcome of handling `OP_SWAPCHAIN_PRESENT` (`0x5357_4333`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PresentOutcome {
    pub status: u64,
    /// True when `sexdisplay` should schedule a repaint/composite pass.
    pub needs_repaint: bool,
    /// True when this present superseded an unconsumed pending frame (mailbox semantics).
    pub superseded: bool,
}

impl PresentOutcome {
    const fn err(status: u64) -> Self {
        Self {
            status,
            needs_repaint: false,
            superseded: false,
        }
    }
}

/// Per-surface swapchain state holding up to [`MAX_IMAGES_PER_SWAPCHAIN`] image slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwapchainSurface {
    pub active: bool,
    pub owner_pd: u32,
    pub surface_id: u32,
    pub images: [ImageSlot; MAX_IMAGES_PER_SWAPCHAIN],
    pub latest_present: Option<PresentedFrame>,
    pub present_count: u64,
    pub superseded_count: u64,
}

impl SwapchainSurface {
    pub const EMPTY: Self = Self {
        active: false,
        owner_pd: 0,
        surface_id: 0,
        images: [ImageSlot::EMPTY; MAX_IMAGES_PER_SWAPCHAIN],
        latest_present: None,
        present_count: 0,
        superseded_count: 0,
    };

    fn reset(&mut self) {
        *self = Self::EMPTY;
    }
}

/// Fixed-capacity registry of active `VK_SEXOS_surface` swapchains in `sexdisplay`.
pub struct SwapchainRegistry {
    surfaces: [SwapchainSurface; MAX_SWAPCHAINS],
}

impl SwapchainRegistry {
    /// Construct an empty `SwapchainRegistry` suitable for `static mut` BSS storage.
    pub const fn new() -> Self {
        Self {
            surfaces: [SwapchainSurface::EMPTY; MAX_SWAPCHAINS],
        }
    }

    /// Build [`SexosSurfaceCaps`] for `surface_id` bounded by the active display geometry.
    pub fn build_caps(
        surface_id: u32,
        max_width: u16,
        max_height: u16,
        max_refresh_hz: u16,
    ) -> Result<SexosSurfaceCaps, u64> {
        if surface_id == 0 {
            return Err(STATUS_ERR_INVALID_ARGS);
        }
        let w = if max_width == 0 {
            DEFAULT_MAX_WIDTH
        } else {
            max_width.min(MAX_SWAPCHAIN_WIDTH)
        };
        let h = if max_height == 0 {
            DEFAULT_MAX_HEIGHT
        } else {
            max_height.min(MAX_SWAPCHAIN_HEIGHT)
        };
        let hz = if max_refresh_hz == 0 {
            DEFAULT_MAX_REFRESH_HZ
        } else {
            max_refresh_hz.min(MAX_REFRESH_HZ)
        };
        let caps = SexosSurfaceCaps {
            surface_id,
            min_image_count: MIN_SWAPCHAIN_IMAGES,
            max_image_count: MAX_IMAGES_PER_SWAPCHAIN as u8,
            max_width: w,
            max_height: h,
            max_refresh_hz: hz,
            supported_formats_mask: SUPPORTED_FORMATS_MASK,
            supported_present_modes_mask: SUPPORTED_PRESENT_MODES_MASK,
            supports_direct_scanout: true,
            supports_vram_scanout: true,
        };
        caps.validate().map_err(map_gpu_direct_error)?;
        Ok(caps)
    }

    /// Handle `OP_SWAPCHAIN_QUERY_CAPS` (`0x5357_4331`) using default display bounds.
    ///
    /// Returns a packed [`SwapchainCaps`] 64-bit word (bit 63 == 0), or a
    /// `STATUS_ERR_*` code (bit 63 == 1) on invalid `surface_id`.
    pub fn handle_query_caps(&self, surface_id: u32) -> u64 {
        self.handle_query_caps_for_bounds(
            surface_id,
            DEFAULT_MAX_WIDTH,
            DEFAULT_MAX_HEIGHT,
            DEFAULT_MAX_REFRESH_HZ,
        )
    }

    /// Handle `OP_SWAPCHAIN_QUERY_CAPS` (`0x5357_4331`) using current display bounds.
    pub fn handle_query_caps_for_bounds(
        &self,
        surface_id: u32,
        max_width: u16,
        max_height: u16,
        max_refresh_hz: u16,
    ) -> u64 {
        match Self::build_caps(surface_id, max_width, max_height, max_refresh_hz) {
            Ok(caps) => SwapchainCaps::pack(&caps).raw(),
            Err(status) => status,
        }
    }

    /// Handle `OP_SWAPCHAIN_REGISTER_IMAGE` (`0x5357_4332`).
    ///
    /// Validates caller PD ownership, wire encoding, surface bounds, stride/page alignment,
    /// format support, and registers the [`ImageSlot`] for the surface.
    pub fn handle_register_image(
        &mut self,
        caller_pd: u32,
        words: [u64; 3],
        max_width: u16,
        max_height: u16,
    ) -> u64 {
        self.handle_register_image_with_refresh(
            caller_pd,
            words,
            max_width,
            max_height,
            DEFAULT_MAX_REFRESH_HZ,
        )
    }

    /// Handle `OP_SWAPCHAIN_REGISTER_IMAGE` (`0x5357_4332`) against live monitor refresh `max_refresh_hz`.
    pub fn handle_register_image_with_refresh(
        &mut self,
        caller_pd: u32,
        words: [u64; 3],
        max_width: u16,
        max_height: u16,
        max_refresh_hz: u16,
    ) -> u64 {
        if caller_pd == 0 {
            return STATUS_ERR_INVALID_OWNER;
        }
        let desc = match SwapchainImageDesc::decode_words(words) {
            Ok(d) => d,
            Err(e) => return map_gpu_direct_error(e),
        };
        let caps = match Self::build_caps(
            desc.surface_id,
            max_width,
            max_height,
            max_refresh_hz,
        ) {
            Ok(c) => c,
            Err(status) => return status,
        };
        if let Err(e) = desc.validate_against_caps(&caps) {
            return map_gpu_direct_error(e);
        }

        let slot_idx = desc.image_index as usize;
        if slot_idx >= MAX_IMAGES_PER_SWAPCHAIN {
            return STATUS_ERR_BOUNDS;
        }

        // Find existing surface or claim a free slot.
        let mut target_idx: Option<usize> = None;
        let mut free_idx: Option<usize> = None;
        for (i, surf) in self.surfaces.iter().enumerate() {
            if surf.active && surf.surface_id == desc.surface_id {
                if surf.owner_pd != caller_pd {
                    return STATUS_ERR_INVALID_OWNER;
                }
                target_idx = Some(i);
                break;
            } else if !surf.active && free_idx.is_none() {
                free_idx = Some(i);
            }
        }

        let idx = match target_idx.or(free_idx) {
            Some(i) => i,
            None => return STATUS_ERR_OUT_OF_SLOTS,
        };

        let surface = &mut self.surfaces[idx];
        if !surface.active {
            surface.active = true;
            surface.owner_pd = caller_pd;
            surface.surface_id = desc.surface_id;
            surface.latest_present = None;
            surface.present_count = 0;
            surface.superseded_count = 0;
        }

        surface.images[slot_idx] = ImageSlot {
            active: true,
            owner_pd: caller_pd,
            surface_id: desc.surface_id,
            image_id: desc.image_index,
            width: desc.width,
            height: desc.height,
            stride_bytes: desc.stride_bytes,
            byte_len: desc.byte_len,
            format: desc.format,
            backing: desc.backing,
            dma_handle: desc.backing_handle,
        };

        STATUS_OK
    }

    /// Handle `OP_SWAPCHAIN_PRESENT` (`0x5357_4333`).
    ///
    /// Validates caller ownership, registered image slot, present mode, and timeline order.
    /// Records the latest presented image + timeline points (superseding any unconsumed
    /// pending frame under mailbox semantics) and signals `needs_repaint = true`.
    pub fn handle_present(
        &mut self,
        caller_pd: u32,
        words: [u64; 3],
        max_width: u16,
        max_height: u16,
    ) -> PresentOutcome {
        self.handle_present_with_refresh(
            caller_pd,
            words,
            max_width,
            max_height,
            DEFAULT_MAX_REFRESH_HZ,
        )
    }

    /// Handle `OP_SWAPCHAIN_PRESENT` (`0x5357_4333`) against live monitor refresh `max_refresh_hz`.
    pub fn handle_present_with_refresh(
        &mut self,
        caller_pd: u32,
        words: [u64; 3],
        max_width: u16,
        max_height: u16,
        max_refresh_hz: u16,
    ) -> PresentOutcome {
        if caller_pd == 0 {
            return PresentOutcome::err(STATUS_ERR_INVALID_OWNER);
        }
        let token = match PresentToken::decode_words(words) {
            Ok(t) => t,
            Err(e) => return PresentOutcome::err(map_gpu_direct_error(e)),
        };
        let caps = match Self::build_caps(
            token.surface_id,
            max_width,
            max_height,
            max_refresh_hz,
        ) {
            Ok(c) => c,
            Err(status) => return PresentOutcome::err(status),
        };
        if let Err(e) = token.validate_against_caps(&caps) {
            return PresentOutcome::err(map_gpu_direct_error(e));
        }

        let Some(surface) = self
            .surfaces
            .iter_mut()
            .find(|s| s.active && s.surface_id == token.surface_id)
        else {
            return PresentOutcome::err(STATUS_ERR_SURFACE_NOT_FOUND);
        };

        if surface.owner_pd != caller_pd {
            return PresentOutcome::err(STATUS_ERR_INVALID_OWNER);
        }

        let slot_idx = token.image_index as usize;
        if slot_idx >= MAX_IMAGES_PER_SWAPCHAIN {
            return PresentOutcome::err(STATUS_ERR_BOUNDS);
        }
        let slot = &surface.images[slot_idx];
        if !slot.active || slot.owner_pd != caller_pd || slot.surface_id != token.surface_id {
            return PresentOutcome::err(STATUS_ERR_IMAGE_NOT_FOUND);
        }

        let mut superseded = false;
        if let Some(prev) = surface.latest_present {
            if token.acquire_timeline_point < prev.acquire_timeline_point {
                return PresentOutcome::err(STATUS_ERR_INVALID_TIMELINE);
            }
            if prev.dirty {
                superseded = true;
                surface.superseded_count = surface.superseded_count.saturating_add(1);
            }
        }

        surface.present_count = surface.present_count.saturating_add(1);
        surface.latest_present = Some(PresentedFrame {
            image_id: token.image_index,
            present_mode: token.present_mode,
            flags: token.flags,
            acquire_timeline_point: token.acquire_timeline_point,
            release_timeline_point: token.release_timeline_point,
            present_seq: surface.present_count,
            dirty: true,
        });

        PresentOutcome {
            status: STATUS_OK,
            needs_repaint: true,
            superseded,
        }
    }

    /// Release a single swapchain surface owned by `caller_pd` (`OP_SWAPCHAIN_DESTROY`).
    pub fn handle_destroy(&mut self, caller_pd: u32, surface_id: u32) -> u64 {
        if caller_pd == 0 || surface_id == 0 {
            return STATUS_ERR_INVALID_ARGS;
        }
        let Some(surface) = self
            .surfaces
            .iter_mut()
            .find(|s| s.active && s.surface_id == surface_id)
        else {
            return STATUS_ERR_SURFACE_NOT_FOUND;
        };
        if surface.owner_pd != caller_pd {
            return STATUS_ERR_INVALID_OWNER;
        }
        surface.reset();
        STATUS_OK
    }

    /// Release all swapchain surfaces and image slots owned by `caller_pd` on client disconnect.
    ///
    /// Returns the number of swapchain surfaces released.
    pub fn release_owner(&mut self, caller_pd: u32) -> usize {
        if caller_pd == 0 {
            return 0;
        }
        let mut released = 0usize;
        for surface in &mut self.surfaces {
            if surface.active && surface.owner_pd == caller_pd {
                surface.reset();
                released += 1;
            }
        }
        released
    }

    /// The image `owner_pd` presented last, when it is a GPU object the desktop
    /// compositor can read straight (`ImageBacking::NvkObject`).
    pub fn shown_image(&self, owner_pd: u32) -> Option<ShownImage> {
        let surface = self.surfaces.iter().find(|s| s.active && s.owner_pd == owner_pd && s.latest_present.is_some())?;
        let present = surface.latest_present?;
        let slot = surface.images.get(present.image_id as usize).filter(|i| i.active)?;
        if slot.backing != ImageBacking::NvkObject || slot.dma_handle >> 32 == 0 { return None; }
        Some(ShownImage {
            object: (slot.dma_handle >> 32) as u32,
            offset: (slot.dma_handle & 0xffff_ffff) * 4096,
            stride_bytes: slot.stride_bytes,
            width: slot.width,
            height: slot.height,
        })
    }

    /// Mark all dirty presented swapchain frames as consumed after a display publication.
    pub fn acknowledge_presented(&mut self) -> usize {
        let mut acked = 0usize;
        for surface in &mut self.surfaces {
            if surface.active {
                if let Some(present) = surface.latest_present.as_mut() {
                    if present.dirty {
                        present.dirty = false;
                        acked += 1;
                    }
                }
            }
        }
        acked
    }

    /// Look up an active swapchain surface by `surface_id`.
    pub fn surface(&self, surface_id: u32) -> Option<&SwapchainSurface> {
        self.surfaces
            .iter()
            .find(|s| s.active && s.surface_id == surface_id)
    }

    /// Count currently active swapchain surfaces.
    pub fn active_count(&self) -> usize {
        self.surfaces.iter().filter(|s| s.active).count()
    }
}

const fn map_gpu_direct_error(err: GpuDirectError) -> u64 {
    match err {
        GpuDirectError::UnsupportedFormat => STATUS_ERR_UNSUPPORTED_FORMAT,
        GpuDirectError::UnsupportedPresentMode
        | GpuDirectError::TearingNotAllowedForMode
        | GpuDirectError::DirectScanoutUnsupported => STATUS_ERR_UNSUPPORTED_MODE,
        GpuDirectError::InvalidTimelineOrder => STATUS_ERR_INVALID_TIMELINE,
        GpuDirectError::InvalidDimensions
        | GpuDirectError::UnalignedStride
        | GpuDirectError::UnalignedAddress
        | GpuDirectError::UnalignedLength
        | GpuDirectError::BufferTooSmall
        | GpuDirectError::TransferSizeOutOfBounds
        | GpuDirectError::GpuVaOutOfBounds
        | GpuDirectError::InvalidImageIndex
        | GpuDirectError::InvalidImageCount => STATUS_ERR_BOUNDS,
        _ => STATUS_ERR_INVALID_ARGS,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sex_pdx::gpu_direct::{
        PAGE_BYTES, PRESENT_FLAG_ALLOW_TEARING, PRESENT_FLAG_DIRECT_SCANOUT,
    };

    fn make_image_words(
        surface_id: u32,
        image_index: u8,
        width: u16,
        height: u16,
        format: SwapchainFormat,
        dma_handle: u64,
    ) -> [u64; 3] {
        let stride = (width as u32) * format.bytes_per_pixel();
        let raw = (stride as u64) * (height as u64);
        let byte_len = (raw + PAGE_BYTES - 1) & !(PAGE_BYTES - 1);
        SwapchainImageDesc {
            surface_id,
            image_index,
            backing: ImageBacking::DmaLend,
            format,
            width,
            height,
            stride_bytes: stride,
            backing_handle: dma_handle,
            byte_len,
        }
        .encode_words()
        .expect("valid test image desc")
    }

    fn make_present_words(
        surface_id: u32,
        image_index: u8,
        mode: PresentMode,
        flags: u8,
        acquire: u64,
        release: u64,
    ) -> [u64; 3] {
        PresentToken {
            surface_id,
            image_index,
            present_mode: mode,
            flags,
            acquire_timeline_point: acquire,
            release_timeline_point: release,
        }
        .encode_words()
        .expect("valid test present token")
    }

    #[test]
    fn query_caps_advertises_expected_modes_and_formats() {
        let reg = SwapchainRegistry::new();

        // Zero surface_id is rejected with error bit set.
        let err = reg.handle_query_caps(0);
        assert_eq!(err, STATUS_ERR_INVALID_ARGS);
        assert_ne!(err & STATUS_ERR_FLAG, 0);

        // Valid surface returns packed SwapchainCaps with bit 63 clear.
        let raw = reg.handle_query_caps_for_bounds(42, 1920, 1080, 120);
        assert_eq!(raw & STATUS_ERR_FLAG, 0);
        let caps = SwapchainCaps(raw);
        assert_eq!(caps.max_refresh_hz(), 120);
        assert_eq!(caps.min_image_count(), 2);
        assert_eq!(caps.max_image_count(), 4);
        assert_eq!(caps.supported_formats_mask(), SUPPORTED_FORMATS_MASK);
        assert_eq!(
            caps.supported_present_modes_mask(),
            PresentMode::Immediate.bit_mask()
                | PresentMode::Mailbox.bit_mask()
                | PresentMode::Fifo.bit_mask()
        );
        assert_ne!(caps.cap_flags() & SURFACE_CAP_DIRECT_SCANOUT, 0);
        assert_eq!(decode_query_surface_id(42), 42);
        assert_eq!(decode_query_surface_id(42u64 << 32), 42);
        assert_eq!(decode_query_surface_id(0), 0);
    }

    #[test]
    fn register_image_stores_slot_and_validates_bounds() {
        let mut reg = SwapchainRegistry::new();
        let owner_pd = 17;
        let sid = 100;

        let words = make_image_words(
            sid,
            0,
            1280,
            720,
            SwapchainFormat::Argb8888,
            0x0000_0001_0000_0000,
        );
        assert_eq!(reg.handle_register_image(owner_pd, words, 1920, 1080), STATUS_OK);
        assert_eq!(reg.active_count(), 1);

        let surf = reg.surface(sid).expect("surface registered");
        assert_eq!(surf.owner_pd, owner_pd);
        let slot = &surf.images[0];
        assert!(slot.active);
        assert_eq!(slot.owner_pd, owner_pd);
        assert_eq!(slot.surface_id, sid);
        assert_eq!(slot.image_id, 0);
        assert_eq!(slot.width, 1280);
        assert_eq!(slot.height, 720);
        assert_eq!(slot.format, SwapchainFormat::Argb8888);
        assert_eq!(slot.dma_handle, 0x0000_0001_0000_0000);

        // Image exceeding display width is rejected.
        let too_wide = make_image_words(
            sid,
            1,
            2560,
            720,
            SwapchainFormat::Argb8888,
            0x0000_0001_1000_0000,
        );
        assert_eq!(
            reg.handle_register_image(owner_pd, too_wide, 1920, 1080),
            STATUS_ERR_BOUNDS
        );

        // Image index >= 4 is rejected (max_image_count == 4).
        let bad_idx = make_image_words(
            sid,
            4,
            1280,
            720,
            SwapchainFormat::Argb8888,
            0x0000_0001_2000_0000,
        );
        assert_eq!(
            reg.handle_register_image(owner_pd, bad_idx, 1920, 1080),
            STATUS_ERR_BOUNDS
        );

        // Unsupported HDR format (A2Rgb10) is rejected.
        let hdr = make_image_words(
            sid,
            2,
            1280,
            720,
            SwapchainFormat::A2Rgb10,
            0x0000_0001_3000_0000,
        );
        assert_eq!(
            reg.handle_register_image(owner_pd, hdr, 1920, 1080),
            STATUS_ERR_UNSUPPORTED_FORMAT
        );
    }

    #[test]
    fn mailbox_present_supersedes_pending_frame_and_tracks_timeline() {
        let mut reg = SwapchainRegistry::new();
        let owner_pd = 21;
        let sid = 200;

        for idx in 0..3u8 {
            let w = make_image_words(
                sid,
                idx,
                1920,
                1080,
                SwapchainFormat::Xrgb8888,
                0x0000_0002_0000_0000 + (idx as u64) * 0x0100_0000,
            );
            assert_eq!(reg.handle_register_image(owner_pd, w, 1920, 1080), STATUS_OK);
        }

        // Unregistered image slot 3 is rejected.
        let unreg = make_present_words(sid, 3, PresentMode::Mailbox, PRESENT_FLAG_DIRECT_SCANOUT, 10, 11);
        assert_eq!(
            reg.handle_present(owner_pd, unreg, 1920, 1080),
            PresentOutcome::err(STATUS_ERR_IMAGE_NOT_FOUND)
        );

        // First present on image 0: not superseded, requests repaint.
        let p0 = make_present_words(sid, 0, PresentMode::Mailbox, PRESENT_FLAG_DIRECT_SCANOUT, 10, 11);
        let out0 = reg.handle_present(owner_pd, p0, 1920, 1080);
        assert_eq!(
            out0,
            PresentOutcome {
                status: STATUS_OK,
                needs_repaint: true,
                superseded: false,
            }
        );

        // Second present on image 1 before compositor consumes frame 0: mailbox supersedes!
        let p1 = make_present_words(sid, 1, PresentMode::Mailbox, PRESENT_FLAG_DIRECT_SCANOUT, 12, 13);
        let out1 = reg.handle_present(owner_pd, p1, 1920, 1080);
        assert_eq!(
            out1,
            PresentOutcome {
                status: STATUS_OK,
                needs_repaint: true,
                superseded: true,
            }
        );

        let surf = reg.surface(sid).unwrap();
        let latest = surf.latest_present.unwrap();
        assert_eq!(latest.image_id, 1);
        assert_eq!(latest.acquire_timeline_point, 12);
        assert_eq!(latest.release_timeline_point, 13);
        assert_eq!(latest.present_seq, 2);
        assert!(latest.dirty);
        assert_eq!(surf.superseded_count, 1);

        // Regressive timeline point is rejected.
        let stale = make_present_words(sid, 2, PresentMode::Mailbox, PRESENT_FLAG_DIRECT_SCANOUT, 11, 12);
        assert_eq!(
            reg.handle_present(owner_pd, stale, 1920, 1080),
            PresentOutcome::err(STATUS_ERR_INVALID_TIMELINE)
        );

        // Once sexdisplay acknowledges publication, the next present is not a supersede.
        assert_eq!(reg.acknowledge_presented(), 1);
        let p2 = make_present_words(
            sid,
            2,
            PresentMode::Immediate,
            PRESENT_FLAG_DIRECT_SCANOUT | PRESENT_FLAG_ALLOW_TEARING,
            20,
            21,
        );
        let out2 = reg.handle_present(owner_pd, p2, 1920, 1080);
        assert_eq!(
            out2,
            PresentOutcome {
                status: STATUS_OK,
                needs_repaint: true,
                superseded: false,
            }
        );
    }

    #[test]
    fn invalid_owner_rejected_on_register_and_present() {
        let mut reg = SwapchainRegistry::new();
        let owner_a = 10;
        let owner_b = 11;
        let sid = 300;

        // PD 0 is never a valid owner.
        let img0 = make_image_words(sid, 0, 640, 480, SwapchainFormat::Argb8888, 0x1000_0000);
        assert_eq!(
            reg.handle_register_image(0, img0, 1920, 1080),
            STATUS_ERR_INVALID_OWNER
        );

        // Owner A registers image 0 on surface 300.
        assert_eq!(
            reg.handle_register_image(owner_a, img0, 1920, 1080),
            STATUS_OK
        );

        // Owner B cannot register image 1 on Owner A's surface.
        let img1 = make_image_words(sid, 1, 640, 480, SwapchainFormat::Argb8888, 0x2000_0000);
        assert_eq!(
            reg.handle_register_image(owner_b, img1, 1920, 1080),
            STATUS_ERR_INVALID_OWNER
        );

        // Owner B cannot present on Owner A's surface.
        let pres = make_present_words(sid, 0, PresentMode::Fifo, PRESENT_FLAG_DIRECT_SCANOUT, 1, 2);
        assert_eq!(
            reg.handle_present(owner_b, pres, 1920, 1080),
            PresentOutcome::err(STATUS_ERR_INVALID_OWNER)
        );
    }

    #[test]
    fn release_owner_cleans_up_surfaces_and_frees_capacity() {
        let mut reg = SwapchainRegistry::new();

        // Fill all MAX_SWAPCHAINS slots across two owners (4 each).
        for i in 0..MAX_SWAPCHAINS {
            let owner = if i < 4 { 30 } else { 40 };
            let sid = 1000 + i as u32;
            let img = make_image_words(sid, 0, 800, 600, SwapchainFormat::Xrgb8888, 0x3000_0000);
            assert_eq!(reg.handle_register_image(owner, img, 1920, 1080), STATUS_OK);
        }
        assert_eq!(reg.active_count(), MAX_SWAPCHAINS);

        // 9th surface fails with OUT_OF_SLOTS.
        let extra = make_image_words(2000, 0, 800, 600, SwapchainFormat::Xrgb8888, 0x4000_0000);
        assert_eq!(
            reg.handle_register_image(50, extra, 1920, 1080),
            STATUS_ERR_OUT_OF_SLOTS
        );

        // Disconnect owner 30: releases 4 surfaces, leaves owner 40 untouched.
        assert_eq!(reg.release_owner(30), 4);
        assert_eq!(reg.active_count(), 4);
        assert!(reg.surface(1000).is_none());
        assert!(reg.surface(1004).is_some());

        // Presenting on a released surface now returns SURFACE_NOT_FOUND.
        let pres = make_present_words(1000, 0, PresentMode::Fifo, PRESENT_FLAG_DIRECT_SCANOUT, 1, 2);
        assert_eq!(
            reg.handle_present(30, pres, 1920, 1080),
            PresentOutcome::err(STATUS_ERR_SURFACE_NOT_FOUND)
        );

        // New owner 50 can now allocate a freed slot.
        assert_eq!(reg.handle_register_image(50, extra, 1920, 1080), STATUS_OK);
        assert_eq!(reg.active_count(), 5);
    }

    #[test]
    fn destroy_enforces_owner_and_frees_slot() {
        let mut reg = SwapchainRegistry::new();
        let owner_a = 11u32;
        let owner_b = 22u32;
        let sid = 777u32;

        // Zero caller or surface_id rejected cleanly.
        assert_eq!(reg.handle_destroy(0, sid), STATUS_ERR_INVALID_ARGS);
        assert_eq!(reg.handle_destroy(owner_a, 0), STATUS_ERR_INVALID_ARGS);
        assert_eq!(reg.handle_destroy(owner_a, sid), STATUS_ERR_SURFACE_NOT_FOUND);

        let img = make_image_words(sid, 0, 1280, 720, SwapchainFormat::Argb8888, 0x5000_0000);
        assert_eq!(reg.handle_register_image(owner_a, img, 1920, 1080), STATUS_OK);
        assert_eq!(reg.active_count(), 1);

        // Cross-PD destroy denied without removing surface.
        assert_eq!(reg.handle_destroy(owner_b, sid), STATUS_ERR_INVALID_OWNER);
        assert_eq!(reg.active_count(), 1);

        // Owning PD destroys cleanly; duplicate destroy returns SURFACE_NOT_FOUND.
        assert_eq!(reg.handle_destroy(owner_a, sid), STATUS_OK);
        assert_eq!(reg.active_count(), 0);
        assert!(reg.surface(sid).is_none());
        assert_eq!(reg.handle_destroy(owner_a, sid), STATUS_ERR_SURFACE_NOT_FOUND);
    }

    #[test]
    fn query_caps_and_present_use_live_360hz_monitor_mode() {
        let mut reg = SwapchainRegistry::new();
        let hz = resolve_max_refresh_hz(Some(360_000), Some(60));
        assert_eq!(hz, 360);
        assert_eq!(resolve_max_refresh_hz(None, Some(240)), 240);
        assert_eq!(resolve_max_refresh_hz(None, None), 60);

        let raw = reg.handle_query_caps_for_bounds(99, 2560, 1600, hz);
        assert_eq!(raw & STATUS_ERR_FLAG, 0);
        let caps = SwapchainCaps(raw);
        assert_eq!(caps.max_refresh_hz(), 360);

        let img = make_image_words(99, 0, 1280, 720, SwapchainFormat::Argb8888, 0x6000_0000);
        assert_eq!(reg.handle_register_image_with_refresh(12, img, 2560, 1600, hz), STATUS_OK);
        let pres = make_present_words(99, 0, PresentMode::Mailbox, PRESENT_FLAG_DIRECT_SCANOUT, 1, 2);
        let out = reg.handle_present_with_refresh(12, pres, 2560, 1600, hz);
        assert_eq!(out.status, STATUS_OK);
    }
}
