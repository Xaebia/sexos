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

/// Default refresh rate advertised in Hz.
pub const DEFAULT_MAX_REFRESH_HZ: u16 = 60;

/// Supported pixel formats bitmask (SDR + HDR10 + FP16 Linear Rec.2020).
pub const SUPPORTED_FORMATS_MASK: u8 = SwapchainFormat::Xrgb8888.bit_mask()
    | SwapchainFormat::Argb8888.bit_mask()
    | SwapchainFormat::A2Rgb10.bit_mask()
    | SwapchainFormat::Fp16LinearRec2020.bit_mask();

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
    pub released_timeline_point: u64,
    pub scanout_image_index: Option<u8>,
    pub pending_vram_release: Option<u64>,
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
        released_timeline_point: 0,
        scanout_image_index: None,
        pending_vram_release: None,
    };

    fn reset(&mut self) {
        *self = Self::EMPTY;
    }
}

/// Maximum explicit shared/DMA backing slices registered in [`SwapchainRegistry`].
pub const MAX_BACKINGS: usize = MAX_SWAPCHAINS * MAX_IMAGES_PER_SWAPCHAIN;

/// Callback to map a client PD's `DmaLend` handle into `sexdisplay`'s virtual address space.
pub type ProgramRegionLookup =
    fn(owner_pd: u32, dma_handle: u64, needed_bytes: usize) -> Option<(*const u8, usize)>;

/// Resolved host/display virtual backing slice for a registered swapchain image.
#[derive(Clone, Copy, Debug)]
pub struct BackingSlice {
    pub ptr: *const u8,
    pub len: usize,
    pub backing: ImageBacking,
}

#[derive(Clone, Copy)]
struct RegisteredBacking {
    active: bool,
    owner_pd: u32,
    dma_handle: u64,
    ptr: *const u8,
    len: usize,
    backing: ImageBacking,
}

impl RegisteredBacking {
    const EMPTY: Self = Self {
        active: false,
        owner_pd: 0,
        dma_handle: 0,
        ptr: core::ptr::null(),
        len: 0,
        backing: ImageBacking::DmaLend,
    };
}

/// Flip retirement notification emitted after `sexdisplay` finishes consuming or flipping a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RetiredFrame {
    pub owner_pd: u32,
    pub surface_id: u32,
    pub image_index: u8,
    pub release_timeline_point: u64,
}

/// Fixed-capacity registry of active `VK_SEXOS_surface` swapchains in `sexdisplay`.
pub struct SwapchainRegistry {
    surfaces: [SwapchainSurface; MAX_SWAPCHAINS],
    backings: [RegisteredBacking; MAX_BACKINGS],
}

impl SwapchainRegistry {
    /// Construct an empty `SwapchainRegistry` suitable for `static mut` BSS storage.
    pub const fn new() -> Self {
        Self {
            surfaces: [SwapchainSurface::EMPTY; MAX_SWAPCHAINS],
            backings: [RegisteredBacking::EMPTY; MAX_BACKINGS],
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
        self.handle_register_image_with_lookup(caller_pd, words, max_width, max_height, None)
    }

    /// Handle `OP_SWAPCHAIN_REGISTER_IMAGE` (`0x5357_4332`) and eagerly bind
    /// `VramDirect` (or `DmaLend`) backing pointers when `backing_lookup` resolves
    /// a valid readable surface or VRAM/BAR1 window.
    pub fn handle_register_image_with_lookup(
        &mut self,
        caller_pd: u32,
        words: [u64; 3],
        max_width: u16,
        max_height: u16,
        backing_lookup: Option<ProgramRegionLookup>,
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
            DEFAULT_MAX_REFRESH_HZ,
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

        if let Some(lookup) = backing_lookup {
            if let Some((ptr, len)) = lookup(caller_pd, desc.backing_handle, desc.byte_len as usize) {
                unsafe {
                    let _ = self.register_backing(
                        caller_pd,
                        desc.backing_handle,
                        desc.backing,
                        ptr,
                        len,
                    );
                }
            }
        }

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
            DEFAULT_MAX_REFRESH_HZ,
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

    /// Release all swapchain surfaces and image slots owned by `caller_pd` on client disconnect.
    ///
    /// Returns the number of swapchain surfaces released.
    pub fn release_owner(&mut self, caller_pd: u32) -> usize {
        if caller_pd == 0 {
            return 0;
        }
        for backing in &mut self.backings {
            if backing.active && backing.owner_pd == caller_pd {
                *backing = RegisteredBacking::EMPTY;
            }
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

    /// Register or replace an explicit virtual backing mapping for `(owner_pd, dma_handle)`.
    ///
    /// # Safety
    /// `ptr..ptr+len` must stay valid and readable until replaced or `release_owner(owner_pd)`.
    pub unsafe fn register_backing(
        &mut self,
        owner_pd: u32,
        dma_handle: u64,
        backing: ImageBacking,
        ptr: *const u8,
        len: usize,
    ) -> bool {
        if owner_pd == 0 || ptr.is_null() || len == 0 {
            return false;
        }
        if let Some(slot) = self
            .backings
            .iter_mut()
            .find(|b| b.active && b.owner_pd == owner_pd && b.dma_handle == dma_handle)
        {
            slot.ptr = ptr;
            slot.len = len;
            slot.backing = backing;
            return true;
        }
        if let Some(slot) = self.backings.iter_mut().find(|b| !b.active) {
            *slot = RegisteredBacking {
                active: true,
                owner_pd,
                dma_handle,
                ptr,
                len,
                backing,
            };
            return true;
        }
        false
    }

    /// Resolve a `SwapchainImage` slot's readable virtual buffer via explicit mapping or `DmaLend` lookup.
    pub fn resolve_slot_backing(
        &self,
        slot: &ImageSlot,
        program_lookup: Option<ProgramRegionLookup>,
    ) -> Option<BackingSlice> {
        if !slot.active {
            return None;
        }
        let needed = slot.byte_len as usize;
        if let Some(b) = self
            .backings
            .iter()
            .find(|b| b.active && b.owner_pd == slot.owner_pd && b.dma_handle == slot.dma_handle)
        {
            if !b.ptr.is_null() && b.len >= needed {
                return Some(BackingSlice {
                    ptr: b.ptr,
                    len: b.len,
                    backing: b.backing,
                });
            }
        }
        if slot.backing == ImageBacking::DmaLend {
            if let Some(lookup) = program_lookup {
                if let Some((ptr, len)) = lookup(slot.owner_pd, slot.dma_handle, needed) {
                    if !ptr.is_null() && len >= needed {
                        return Some(BackingSlice {
                            ptr,
                            len,
                            backing: ImageBacking::DmaLend,
                        });
                    }
                }
            }
        }
        None
    }

    /// Sample one pixel at surface-local coordinates `(lx, ly)` from the latest presented swapchain image.
    pub fn sample_surface_pixel(
        &self,
        owner_pd: u32,
        surface_id: u32,
        lx: usize,
        ly: usize,
        bg: u32,
        program_lookup: Option<ProgramRegionLookup>,
    ) -> Option<u32> {
        let surface = self.surfaces.iter().find(|s| {
            s.active
                && s.surface_id == surface_id
                && (owner_pd == 0 || s.owner_pd == owner_pd)
        })?;
        let present = surface.latest_present?;
        let slot = surface.images.get(present.image_id as usize)?;
        if !slot.active || lx >= slot.width as usize || ly >= slot.height as usize {
            return None;
        }
        let bpp = slot.format.bytes_per_pixel() as usize;
        let offset = ly
            .checked_mul(slot.stride_bytes as usize)?
            .checked_add(lx.checked_mul(bpp)?)?;
        if offset.checked_add(bpp)? > slot.byte_len as usize {
            return None;
        }
        let backing = self.resolve_slot_backing(slot, program_lookup)?;
        if offset.checked_add(bpp)? > backing.len {
            return None;
        }
        Some(unsafe { decode_pixel(backing.ptr, offset, slot.format, bg) })
    }

    /// Composite row `ly` across `[lx0..lx1]` of the latest presented swapchain image into `out`.
    ///
    /// `out` must have length `>= lx1 - lx0` and initially hold the background/underlay pixels.
    pub fn composite_surface_row(
        &self,
        owner_pd: u32,
        surface_id: u32,
        lx0: usize,
        lx1: usize,
        ly: usize,
        out: &mut [u32],
        program_lookup: Option<ProgramRegionLookup>,
    ) -> bool {
        if lx0 >= lx1 || out.len() < (lx1 - lx0) {
            return false;
        }
        let Some(surface) = self.surfaces.iter().find(|s| {
            s.active
                && s.surface_id == surface_id
                && (owner_pd == 0 || s.owner_pd == owner_pd)
        }) else {
            return false;
        };
        let Some(present) = surface.latest_present else {
            return false;
        };
        let Some(slot) = surface.images.get(present.image_id as usize) else {
            return false;
        };
        if !slot.active || ly >= slot.height as usize || lx0 >= slot.width as usize {
            return false;
        }
        let draw_end = lx1.min(slot.width as usize);
        let count = draw_end.saturating_sub(lx0);
        if count == 0 {
            return false;
        }
        let bpp = slot.format.bytes_per_pixel() as usize;
        let Some(row_off) = ly.checked_mul(slot.stride_bytes as usize) else {
            return false;
        };
        let Some(start_off) = row_off.checked_add(lx0.saturating_mul(bpp)) else {
            return false;
        };
        let Some(end_off) = row_off.checked_add(draw_end.saturating_mul(bpp)) else {
            return false;
        };
        if end_off > slot.byte_len as usize {
            return false;
        }
        let Some(backing) = self.resolve_slot_backing(slot, program_lookup) else {
            return false;
        };
        if end_off > backing.len {
            return false;
        }
        let _ = start_off;
        for (i, dst) in out[..count].iter_mut().enumerate() {
            let off = row_off + (lx0 + i) * bpp;
            *dst = unsafe { decode_pixel(backing.ptr, off, slot.format, *dst) };
        }
        true
    }

    /// Retire all presented frames whose flip/composite completed and emit timeline completions.
    ///
    /// - `DmaLend` frames have already been sampled/copied into compositor output by publication
    ///   time, so their `release_timeline_point` retires immediately.
    /// - `VramDirect` frames hold their prior scanout image until the next flip replaces it.
    pub fn retire_presented(&mut self, out: &mut [Option<RetiredFrame>]) -> usize {
        let mut retired_count = 0usize;
        for surface in &mut self.surfaces {
            if !surface.active {
                continue;
            }
            let Some(present) = surface.latest_present.as_mut() else {
                continue;
            };
            if !present.dirty {
                continue;
            }
            present.dirty = false;
            let image_idx = present.image_id;
            let release_pt = present.release_timeline_point;
            let backing = surface
                .images
                .get(image_idx as usize)
                .map(|img| img.backing)
                .unwrap_or(ImageBacking::DmaLend);
            let retired_pt = match backing {
                ImageBacking::DmaLend => {
                    surface.scanout_image_index = Some(image_idx);
                    if let Some(prev) = surface.pending_vram_release.take() {
                        surface.released_timeline_point = surface.released_timeline_point.max(prev);
                    }
                    surface.released_timeline_point =
                        surface.released_timeline_point.max(release_pt);
                    Some(surface.released_timeline_point)
                }
                ImageBacking::VramDirect => {
                    let prev_idx = surface.scanout_image_index.replace(image_idx);
                    let prev_release = surface.pending_vram_release.replace(release_pt);
                    if prev_idx != Some(image_idx) {
                        if let Some(pt) = prev_release {
                            surface.released_timeline_point =
                                surface.released_timeline_point.max(pt);
                            Some(surface.released_timeline_point)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
            };
            if let Some(pt) = retired_pt {
                if retired_count < out.len() {
                    out[retired_count] = Some(RetiredFrame {
                        owner_pd: surface.owner_pd,
                        surface_id: surface.surface_id,
                        image_index: image_idx,
                        release_timeline_point: pt,
                    });
                }
                retired_count += 1;
            }
        }
        retired_count
    }

    /// Mark all dirty presented swapchain frames as consumed after a display publication.
    pub fn acknowledge_presented(&mut self) -> usize {
        let mut acked = 0usize;
        for surface in &mut self.surfaces {
            if surface.active {
                if let Some(present) = surface.latest_present.as_mut() {
                    if present.dirty {
                        acked += 1;
                    }
                }
            }
        }
        let mut scratch = [None; MAX_SWAPCHAINS];
        let _ = self.retire_presented(&mut scratch);
        acked
    }

    /// Query the latest retired `release_timeline_point` for `(caller_pd, surface_id)`.
    pub fn handle_query_timeline(&self, caller_pd: u32, surface_id: u32) -> u64 {
        if caller_pd == 0 || surface_id == 0 {
            return STATUS_ERR_INVALID_ARGS;
        }
        let Some(surface) = self.surface(surface_id) else {
            return STATUS_ERR_SURFACE_NOT_FOUND;
        };
        if surface.owner_pd != caller_pd {
            return STATUS_ERR_INVALID_OWNER;
        }
        surface.released_timeline_point & !STATUS_ERR_FLAG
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

#[inline]
unsafe fn read_u32_le(ptr: *const u8, off: usize) -> u32 {
    let b = [
        core::ptr::read_volatile(ptr.add(off)),
        core::ptr::read_volatile(ptr.add(off + 1)),
        core::ptr::read_volatile(ptr.add(off + 2)),
        core::ptr::read_volatile(ptr.add(off + 3)),
    ];
    u32::from_le_bytes(b)
}

#[inline]
unsafe fn read_u16_le(ptr: *const u8, off: usize) -> u16 {
    let b = [
        core::ptr::read_volatile(ptr.add(off)),
        core::ptr::read_volatile(ptr.add(off + 1)),
    ];
    u16::from_le_bytes(b)
}

#[inline]
fn alpha_over(fg_a: u32, fg_r: u32, fg_g: u32, fg_b: u32, bg: u32) -> u32 {
    if fg_a == 255 {
        return 0xFF00_0000 | (fg_r << 16) | (fg_g << 8) | fg_b;
    }
    if fg_a == 0 {
        return bg | 0xFF00_0000;
    }
    let inv = 255 - fg_a;
    let br = (bg >> 16) & 0xff;
    let bgc = (bg >> 8) & 0xff;
    let bb = bg & 0xff;
    let r = (fg_r * fg_a + br * inv + 127) / 255;
    let g = (fg_g * fg_a + bgc * inv + 127) / 255;
    let b = (fg_b * fg_a + bb * inv + 127) / 255;
    0xFF00_0000 | (r << 16) | (g << 8) | b
}

/// Convert IEEE-754 binary16 linear value to fixed-point Q0.16 (`0..=65535`, clamped to `[0, 1]`).
#[inline]
fn f16_to_unorm16(h: u16) -> i32 {
    let sign = (h >> 15) & 1;
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x3ff) as i32;
    if sign != 0 || (exp == 0 && mant == 0) {
        return 0;
    }
    if exp == 0x1f {
        return if mant != 0 { 0 } else { 65535 };
    }
    // Value = (1 + mant/1024) * 2^(exp - 15), or subnormal mant * 2^-24.
    let val_q16 = if exp == 0 {
        // Subnormal: mant * 2^(-24 + 16) = mant >> 8
        mant >> 8
    } else {
        let shift = exp - 15 + 6; // base mantissa is Q10, want Q16 -> +6
        let sig = 1024 + mant;
        if shift >= 0 {
            sig.checked_shl(shift.min(16) as u32).unwrap_or(65535)
        } else {
            sig >> ((-shift).min(31) as u32)
        }
    };
    val_q16.clamp(0, 65535)
}

/// Simple integer sRGB OETF transfer from Q0.16 linear (`0..=65535`) to 8-bit `0..=255`.
#[inline]
fn linear16_to_srgb8(x: i32) -> u32 {
    let x = x.clamp(0, 65535) as u32;
    if x <= 205 {
        // Linear toe: 12.92 * x / 65535 * 255 ≈ (x * 3295) >> 16
        return ((x * 3295) >> 16).min(255);
    }
    // Integer square-root curve (`x^(1/2.2)` approximated cleanly via piecewise sqrt blend).
    // isqrt(x * 65535) gives gamma ~2.0 in [0..65535]; scaling gives monotonic sRGB.
    let scaled = x * 65535;
    let mut g = x;
    if g > 0 {
        for _ in 0..6 {
            g = (g + scaled / g) >> 1;
        }
    }
    ((g * 255 + 32767) / 65535).min(255)
}

/// Decode one swapchain pixel at `byte_offset` into `0xFFRRGGBB` composited over `bg`.
#[inline]
unsafe fn decode_pixel(ptr: *const u8, byte_offset: usize, format: SwapchainFormat, bg: u32) -> u32 {
    match format {
        SwapchainFormat::Xrgb8888 => 0xFF00_0000 | (read_u32_le(ptr, byte_offset) & 0x00FF_FFFF),
        SwapchainFormat::Argb8888 => {
            let px = read_u32_le(ptr, byte_offset);
            alpha_over((px >> 24) & 0xff, (px >> 16) & 0xff, (px >> 8) & 0xff, px & 0xff, bg)
        }
        SwapchainFormat::A2Rgb10 => {
            let px = read_u32_le(ptr, byte_offset);
            let a = ((px >> 30) & 3) * 85;
            let r = ((px >> 20) & 0x3ff) >> 2;
            let g = ((px >> 10) & 0x3ff) >> 2;
            let b = (px & 0x3ff) >> 2;
            alpha_over(a, r, g, b, bg)
        }
        SwapchainFormat::Fp16LinearRec2020 => {
            let r2020 = f16_to_unorm16(read_u16_le(ptr, byte_offset));
            let g2020 = f16_to_unorm16(read_u16_le(ptr, byte_offset + 2));
            let b2020 = f16_to_unorm16(read_u16_le(ptr, byte_offset + 4));
            let a = (f16_to_unorm16(read_u16_le(ptr, byte_offset + 6)) * 255 + 32767) / 65535;
            // ITU-R BT.2020 -> BT.709/sRGB linear matrix (scaled by 1024).
            let r709 = (1700 * r2020 - 602 * g2020 - 74 * b2020) >> 10;
            let g709 = (-127 * r2020 + 1160 * g2020 - 9 * b2020) >> 10;
            let b709 = (-19 * r2020 - 103 * g2020 + 1146 * b2020) >> 10;
            alpha_over(
                a as u32,
                linear16_to_srgb8(r709),
                linear16_to_srgb8(g709),
                linear16_to_srgb8(b709),
                bg,
            )
        }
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
    fn backing_compositing_and_timeline_retirement_end_to_end() {
        let mut reg = SwapchainRegistry::new();
        let owner_pd = 41u32;
        let sid = 900u32;
        // 64B stride aligned (width=4, XRGB8888 -> stride=64).
        let img0 = make_image_words(sid, 0, 4, 2, SwapchainFormat::Xrgb8888, 0x5555_0000);
        assert_eq!(reg.handle_register_image(owner_pd, img0, 1920, 1080), STATUS_OK);

        let mut buf0 = [0u8; 64 * 2];
        // Pixel (1, 0) = 0x00112233 -> 0xff112233
        buf0[4..8].copy_from_slice(&0x0011_2233u32.to_le_bytes());
        // Pixel (2, 1) = 0x00aabbcc -> 0xffaabbcc
        buf0[64 + 8..64 + 12].copy_from_slice(&0x00aa_bbccu32.to_le_bytes());
        unsafe {
            assert!(reg.register_backing(
                owner_pd,
                0x5555_0000,
                ImageBacking::DmaLend,
                buf0.as_ptr(),
                buf0.len()
            ));
        }

        let p0 = make_present_words(sid, 0, PresentMode::Mailbox, PRESENT_FLAG_DIRECT_SCANOUT, 1, 2);
        assert_eq!(reg.handle_present(owner_pd, p0, 1920, 1080).status, STATUS_OK);

        assert_eq!(
            reg.sample_surface_pixel(owner_pd, sid, 1, 0, 0xff00_0000, None),
            Some(0xff11_2233)
        );
        let mut row = [0xff00_0000u32; 4];
        assert!(reg.composite_surface_row(owner_pd, sid, 0, 4, 1, &mut row, None));
        assert_eq!(row[2], 0xffaa_bbcc);

        // Retire frame -> advances released_timeline_point to 2.
        let mut retired = [None; MAX_SWAPCHAINS];
        assert_eq!(reg.retire_presented(&mut retired), 1);
        assert_eq!(
            retired[0],
            Some(RetiredFrame {
                owner_pd,
                surface_id: sid,
                image_index: 0,
                release_timeline_point: 2,
            })
        );
        assert_eq!(reg.handle_query_timeline(owner_pd, sid), 2);
        assert_eq!(reg.handle_query_timeline(owner_pd + 1, sid), STATUS_ERR_INVALID_OWNER);
    }

    #[test]
    fn vram_direct_holds_release_until_next_flip_and_decodes_hdr() {
        let mut reg = SwapchainRegistry::new();
        let owner_pd = 42u32;
        let sid = 901u32;
        let caps = SexosSurfaceCaps {
            surface_id: sid,
            max_width: 1920,
            max_height: 1080,
            max_refresh_hz: 60,
            min_image_count: 2,
            max_image_count: 4,
            supported_formats_mask: SUPPORTED_FORMATS_MASK,
            supported_present_modes_mask: SUPPORTED_PRESENT_MODES_MASK,
            supports_direct_scanout: true,
            supports_vram_scanout: true,
        };
        let _caps_words = caps.encode_words().unwrap();

        let desc0 = SwapchainImageDesc {
            surface_id: sid,
            image_index: 0,
            backing: ImageBacking::VramDirect,
            format: SwapchainFormat::Fp16LinearRec2020,
            width: 2,
            height: 1,
            stride_bytes: 64,
            byte_len: 64,
            backing_handle: 0x6000_0000,
        };
        let desc1 = SwapchainImageDesc {
            image_index: 1,
            backing_handle: 0x6000_1000,
            ..desc0
        };
        let w0 = desc0.encode_words().unwrap();
        let w1 = desc1.encode_words().unwrap();
        assert_eq!(reg.handle_register_image(owner_pd, w0, 1920, 1080), STATUS_OK);
        assert_eq!(reg.handle_register_image(owner_pd, w1, 1920, 1080), STATUS_OK);

        // FP16 white (1.0 = 0x3c00)
        let mut hdr = [0u8; 64];
        for ch in 0..4 {
            hdr[ch * 2..ch * 2 + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
        }
        unsafe {
            assert!(reg.register_backing(owner_pd, 0x6000_0000, ImageBacking::VramDirect, hdr.as_ptr(), hdr.len()));
        }
        let p0 = make_present_words(sid, 0, PresentMode::Fifo, PRESENT_FLAG_DIRECT_SCANOUT, 1, 2);
        assert_eq!(reg.handle_present(owner_pd, p0, 1920, 1080).status, STATUS_OK);
        assert_eq!(
            reg.sample_surface_pixel(owner_pd, sid, 0, 0, 0xff00_0000, None),
            Some(0xffff_ffff)
        );
        let mut retired = [None; MAX_SWAPCHAINS];
        assert_eq!(reg.retire_presented(&mut retired), 0);
        assert_eq!(reg.handle_query_timeline(owner_pd, sid), 0);

        let p1 = make_present_words(sid, 1, PresentMode::Fifo, PRESENT_FLAG_DIRECT_SCANOUT, 3, 4);
        assert_eq!(reg.handle_present(owner_pd, p1, 1920, 1080).status, STATUS_OK);
        assert_eq!(reg.retire_presented(&mut retired), 1);
        assert_eq!(reg.handle_query_timeline(owner_pd, sid), 2);
    }

    #[test]
    fn register_image_with_lookup_wires_vram_direct_and_advertises_hdr_formats() {
        static mut MOCK_VRAM: [u8; 128] = [0u8; 128];
        fn mock_vram_lookup(owner_pd: u32, handle: u64, needed: usize) -> Option<(*const u8, usize)> {
            if owner_pd == 55 && handle == 0x6000_0000 && needed <= 128 {
                Some((core::ptr::addr_of!(MOCK_VRAM).cast::<u8>(), 128))
            } else {
                None
            }
        }

        let mut reg = SwapchainRegistry::new();
        let caps_word = reg.handle_query_caps(902);
        let formats = ((caps_word >> 24) & 0xff) as u8;
        assert_ne!(formats & SwapchainFormat::A2Rgb10.bit_mask(), 0);
        assert_ne!(formats & SwapchainFormat::Fp16LinearRec2020.bit_mask(), 0);

        unsafe {
            // A2Rgb10: alpha=3, r=1023, g=0, b=0 -> solid red 0xffff_0000
            let px: u32 = (3u32 << 30) | (0x3ffu32 << 20);
            MOCK_VRAM[0..4].copy_from_slice(&px.to_le_bytes());
        }
        let desc = SwapchainImageDesc {
            surface_id: 902,
            image_index: 0,
            backing: ImageBacking::VramDirect,
            format: SwapchainFormat::A2Rgb10,
            width: 2,
            height: 1,
            stride_bytes: 64,
            byte_len: 64,
            backing_handle: 0x6000_0000,
        };
        let words = desc.encode_words().unwrap();
        assert_eq!(
            reg.handle_register_image_with_lookup(55, words, 1920, 1080, Some(mock_vram_lookup)),
            STATUS_OK
        );
        let p = make_present_words(902, 0, PresentMode::Mailbox, PRESENT_FLAG_DIRECT_SCANOUT, 1, 2);
        assert_eq!(reg.handle_present(55, p, 1920, 1080).status, STATUS_OK);
        let mut row = [0xff00_0000u32; 2];
        assert!(reg.composite_surface_row(55, 902, 0, 2, 0, &mut row, None));
        assert_eq!(row[0], 0xffff_0000);
    }
}
