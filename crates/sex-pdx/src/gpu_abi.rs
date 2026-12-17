// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Canonical cross-crate GPU ABI types (`sex_pdx::gpu_abi`).
//!
//! Pure `#![no_std]`, zero-allocation, `#[repr(C)]` wire contracts shared across
//! kernel, `sexdisplay`, `sexgpu-nv`, `sex-scene-gpu`, and userspace clients:
//! - [`GpuCapHandle`]: capability-backed GPU buffer/surface handle (`slot`, `generation`, `flags`, 64-bit wire encoding)
//! - [`PixelFormat`]: canonical scanout, composition, and video pixel formats
//! - [`SyncFence`]: explicit timeline synchronization fence with engine domain and state
//! - [`GpuSurfaceDesc`]: zero-copy surface descriptor with tiling modifier and acquire/release fences

/// Capability handle flag: holder may read from the backing GPU memory.
pub const CAP_FLAG_READ: u16 = 1 << 0;
/// Capability handle flag: holder may write to the backing GPU memory.
pub const CAP_FLAG_WRITE: u16 = 1 << 1;
/// Capability handle flag: buffer is eligible for hardware display scanout.
pub const CAP_FLAG_SCANOUT: u16 = 1 << 2;
/// Capability handle flag: buffer is backed by an exported DMA-BUF / VRAM grant.
pub const CAP_FLAG_DMABUF: u16 = 1 << 3;
/// Capability handle flag: handle was imported across a protection-domain boundary.
pub const CAP_FLAG_IMPORTED: u16 = 1 << 4;
/// Capability handle flag: buffer may be concurrently shared with other engines/domains.
pub const CAP_FLAG_SHARED: u16 = 1 << 5;

/// Linear (pitch / untiled) surface memory layout modifier.
pub const MODIFIER_LINEAR: u64 = 0;
/// Invalid / unspecified surface layout modifier (matches `DRM_FORMAT_MOD_INVALID`).
pub const MODIFIER_INVALID: u64 = 0x00FF_FFFF_FFFF_FFFF;

/// Canonical capability-backed GPU object handle (VRAM allocation, DMA-BUF, or surface).
///
/// Layout (`#[repr(C)]`, 8 bytes, align 4, zero padding):
/// - `slot` (`u32`): capability table slot index
/// - `generation` (`u16`): monotonic revocation/epoch counter
/// - `flags` (`u16`): access and usage flags (`CAP_FLAG_*`)
///
/// Wire encoding (`u64`):
/// - bits `[31:0]`: `slot`
/// - bits `[47:32]`: `generation`
/// - bits `[63:48]`: `flags`
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GpuCapHandle {
    pub slot: u32,
    pub generation: u16,
    pub flags: u16,
}

impl GpuCapHandle {
    /// Null / invalid capability handle.
    pub const NULL: Self = Self {
        slot: 0,
        generation: 0,
        flags: 0,
    };

    /// Construct a new [`GpuCapHandle`] from its constituent fields.
    #[inline]
    pub const fn new(slot: u32, generation: u16, flags: u16) -> Self {
        Self {
            slot,
            generation,
            flags,
        }
    }

    /// Encode into the canonical 64-bit PDX wire representation.
    #[inline]
    pub const fn to_u64(self) -> u64 {
        (self.slot as u64)
            | ((self.generation as u64) << 32)
            | ((self.flags as u64) << 48)
    }

    /// Decode from the canonical 64-bit PDX wire representation.
    #[inline]
    pub const fn from_u64(raw: u64) -> Self {
        Self {
            slot: (raw & 0xFFFF_FFFF) as u32,
            generation: ((raw >> 32) & 0xFFFF) as u16,
            flags: ((raw >> 48) & 0xFFFF) as u16,
        }
    }

    /// Split the wire encoding into `(lo, hi)` 32-bit words for GPU SSBO / pushbuf packing.
    #[inline]
    pub const fn to_u32_pair(self) -> (u32, u32) {
        let raw = self.to_u64();
        (raw as u32, (raw >> 32) as u32)
    }

    /// Reconstruct from `(lo, hi)` 32-bit words.
    #[inline]
    pub const fn from_u32_pair(lo: u32, hi: u32) -> Self {
        Self::from_u64((lo as u64) | ((hi as u64) << 32))
    }

    /// Returns `true` if all fields are zero (`NULL`).
    #[inline]
    pub const fn is_null(self) -> bool {
        self.slot == 0 && self.generation == 0 && self.flags == 0
    }

    /// Returns `true` if this handle refers to a non-null capability slot.
    #[inline]
    pub const fn is_valid(self) -> bool {
        self.slot != 0
    }

    /// Returns `true` if every bit in `mask` is set in `self.flags`.
    #[inline]
    pub const fn has_flags(self, mask: u16) -> bool {
        (self.flags & mask) == mask
    }

    /// Return a copy of this handle with additional `flags` OR'd in.
    #[inline]
    pub const fn with_flags(self, flags: u16) -> Self {
        Self {
            slot: self.slot,
            generation: self.generation,
            flags: self.flags | flags,
        }
    }
}

/// Canonical GPU / display / media pixel format (`#[repr(u32)]`, 4 bytes).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PixelFormat {
    /// 32-bit little-endian BGRA (8 bits/channel, alpha).
    Bgra8888 = 0,
    /// 32-bit little-endian RGBA (8 bits/channel, alpha).
    Rgba8888 = 1,
    /// 32-bit little-endian RGBX (8 bits/channel, ignored alpha / opaque).
    Rgbx8888 = 2,
    /// 32-bit little-endian ARGB (8 bits/channel, alpha).
    Argb8888 = 3,
    /// Semi-planar 8-bit 4:2:0 YUV (Y plane + interleaved UV plane).
    Nv12 = 4,
    /// Semi-planar 10-bit (MSB-aligned in 16-bit) 4:2:0 HDR YUV (Y plane + interleaved UV plane).
    P010 = 5,
    /// 64-bit IEEE-754 half-float RGBA (16 bits/channel, HDR linear).
    Rgba16F = 6,
    /// 8-bit single-channel alpha / coverage mask.
    A8 = 7,
}

impl PixelFormat {
    /// Convert a raw `u32` wire discriminant into a [`PixelFormat`].
    #[inline]
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Bgra8888),
            1 => Some(Self::Rgba8888),
            2 => Some(Self::Rgbx8888),
            3 => Some(Self::Argb8888),
            4 => Some(Self::Nv12),
            5 => Some(Self::P010),
            6 => Some(Self::Rgba16F),
            7 => Some(Self::A8),
            _ => None,
        }
    }

    /// Return the raw `u32` wire discriminant.
    #[inline]
    pub const fn to_u32(self) -> u32 {
        self as u32
    }

    /// Bytes per pixel for packed formats, or bytes per luma sample (plane 0) for planar formats.
    #[inline]
    pub const fn bytes_per_pixel(self) -> u32 {
        match self {
            Self::Bgra8888 | Self::Rgba8888 | Self::Rgbx8888 | Self::Argb8888 => 4,
            Self::Nv12 | Self::A8 => 1,
            Self::P010 => 2,
            Self::Rgba16F => 8,
        }
    }

    /// Returns `true` if the format stores image data across multiple memory planes.
    #[inline]
    pub const fn is_planar(self) -> bool {
        matches!(self, Self::Nv12 | Self::P010)
    }

    /// Returns `true` if the format supports high dynamic range (>8 bpc or floating-point).
    #[inline]
    pub const fn is_hdr(self) -> bool {
        matches!(self, Self::P010 | Self::Rgba16F)
    }

    /// Number of memory planes (`1` for packed formats, `2` for semi-planar YUV).
    #[inline]
    pub const fn plane_count(self) -> u32 {
        if self.is_planar() {
            2
        } else {
            1
        }
    }

    /// Returns `true` if the format carries an active alpha channel.
    #[inline]
    pub const fn has_alpha(self) -> bool {
        matches!(
            self,
            Self::Bgra8888 | Self::Rgba8888 | Self::Argb8888 | Self::Rgba16F | Self::A8
        )
    }

    /// Minimum tight row stride in bytes for `width` pixels (`width * bytes_per_pixel()`),
    /// returning `None` on `u32` overflow.
    #[inline]
    pub const fn stride_bytes(self, width: u32) -> Option<u32> {
        width.checked_mul(self.bytes_per_pixel())
    }

    /// Row stride in bytes rounded up to `align` (must be non-zero), returning `None`
    /// if `align == 0` or arithmetic overflows.
    #[inline]
    pub const fn aligned_stride_bytes(self, width: u32, align: u32) -> Option<u32> {
        if align == 0 {
            return None;
        }
        let Some(raw) = self.stride_bytes(width) else {
            return None;
        };
        let rem = raw % align;
        if rem == 0 {
            Some(raw)
        } else {
            raw.checked_add(align - rem)
        }
    }

    /// Total byte size of a surface with the given `stride_bytes` and `height`,
    /// accounting for the chroma plane (`ceil(height / 2)` rows) on 4:2:0 planar formats.
    #[inline]
    pub const fn total_bytes(self, stride_bytes: u32, height: u32) -> Option<u64> {
        let primary = (stride_bytes as u64).checked_mul(height as u64);
        let Some(plane0) = primary else {
            return None;
        };
        if self.is_planar() {
            let uv_rows = (height as u64).div_ceil(2);
            let Some(plane1) = (stride_bytes as u64).checked_mul(uv_rows) else {
                return None;
            };
            plane0.checked_add(plane1)
        } else {
            Some(plane0)
        }
    }
}

/// Execution domain / GPU engine tag associated with a [`SyncFence`].
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GpuEngineDomain {
    #[default]
    Unknown = 0,
    Graphics = 1,
    Compute = 2,
    Copy = 3,
    VideoDecode = 4,
    VideoEncode = 5,
    Display = 6,
}

impl GpuEngineDomain {
    /// Convert a raw `u32` wire discriminant into a [`GpuEngineDomain`].
    #[inline]
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Unknown),
            1 => Some(Self::Graphics),
            2 => Some(Self::Compute),
            3 => Some(Self::Copy),
            4 => Some(Self::VideoDecode),
            5 => Some(Self::VideoEncode),
            6 => Some(Self::Display),
            _ => None,
        }
    }

    #[inline]
    pub const fn to_u32(self) -> u32 {
        self as u32
    }
}

/// Current synchronization state of a [`SyncFence`].
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SyncFenceState {
    /// Fence has not yet reached its target timeline value.
    #[default]
    Unsignaled = 0,
    /// Fence has completed and reached or passed its target timeline value.
    Signaled = 1,
    /// Fence failed (GPU hang, reset, or revoked capability).
    Error = 2,
}

impl SyncFenceState {
    /// Convert a raw `u32` wire discriminant into a [`SyncFenceState`].
    #[inline]
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Unsignaled),
            1 => Some(Self::Signaled),
            2 => Some(Self::Error),
            _ => None,
        }
    }

    #[inline]
    pub const fn to_u32(self) -> u32 {
        self as u32
    }
}

/// Explicit cross-domain GPU timeline synchronization fence.
///
/// Layout (`#[repr(C)]`, 24 bytes, align 8, zero padding):
/// - `fence_id` (`u64`): kernel/PDX fence object identifier (`0` = no fence)
/// - `timeline_value` (`u64`): monotonic timeline point to wait on or signal
/// - `domain` (`GpuEngineDomain`, `u32`): producing/consuming GPU engine tag
/// - `state` (`SyncFenceState`, `u32`): current fence state
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SyncFence {
    pub fence_id: u64,
    pub timeline_value: u64,
    pub domain: GpuEngineDomain,
    pub state: SyncFenceState,
}

impl Default for SyncFence {
    #[inline]
    fn default() -> Self {
        Self::NONE
    }
}

impl SyncFence {
    /// Sentinel representing no fence required (already signaled).
    pub const NONE: Self = Self {
        fence_id: 0,
        timeline_value: 0,
        domain: GpuEngineDomain::Unknown,
        state: SyncFenceState::Signaled,
    };

    /// Construct a [`SyncFence`] with explicit fields.
    #[inline]
    pub const fn new(
        fence_id: u64,
        timeline_value: u64,
        domain: GpuEngineDomain,
        state: SyncFenceState,
    ) -> Self {
        Self {
            fence_id,
            timeline_value,
            domain,
            state,
        }
    }

    /// Construct an unsignaled fence for `(fence_id, timeline_value, domain)`.
    #[inline]
    pub const fn unsignaled(fence_id: u64, timeline_value: u64, domain: GpuEngineDomain) -> Self {
        Self::new(fence_id, timeline_value, domain, SyncFenceState::Unsignaled)
    }

    /// Construct an already-signaled fence for `(fence_id, timeline_value, domain)`.
    #[inline]
    pub const fn signaled(fence_id: u64, timeline_value: u64, domain: GpuEngineDomain) -> Self {
        Self::new(fence_id, timeline_value, domain, SyncFenceState::Signaled)
    }

    /// Returns `true` if this fence refers to a live kernel fence object (`fence_id != 0`).
    #[inline]
    pub const fn is_valid(self) -> bool {
        self.fence_id != 0
    }

    /// Returns `true` if the fence state is [`SyncFenceState::Signaled`].
    #[inline]
    pub const fn is_signaled(self) -> bool {
        matches!(self.state, SyncFenceState::Signaled)
    }

    /// Returns `true` if the fence state is [`SyncFenceState::Error`].
    #[inline]
    pub const fn is_error(self) -> bool {
        matches!(self.state, SyncFenceState::Error)
    }

    /// Returns `true` if `current_timeline` has reached or passed `self.timeline_value`.
    #[inline]
    pub const fn is_reached(self, current_timeline: u64) -> bool {
        current_timeline >= self.timeline_value
    }

    /// Pack into 3 `u64` wire words suitable for PDX IPC registers (`arg0..arg2`).
    #[inline]
    pub const fn to_wire_words(self) -> [u64; 3] {
        let meta = (self.domain.to_u32() as u64) | ((self.state.to_u32() as u64) << 32);
        [self.fence_id, self.timeline_value, meta]
    }

    /// Unpack from 3 `u64` wire words, returning `None` if `domain` or `state` is invalid.
    #[inline]
    pub const fn from_wire_words(words: [u64; 3]) -> Option<Self> {
        let Some(domain) = GpuEngineDomain::from_u32((words[2] & 0xFFFF_FFFF) as u32) else {
            return None;
        };
        let Some(state) = SyncFenceState::from_u32((words[2] >> 32) as u32) else {
            return None;
        };
        Some(Self {
            fence_id: words[0],
            timeline_value: words[1],
            domain,
            state,
        })
    }
}

/// Canonical zero-copy GPU surface descriptor passed across PDX boundaries.
///
/// Layout (`#[repr(C)]`, 80 bytes, align 8, zero implicit padding):
/// - `handle` (`GpuCapHandle`, offset 0, 8 bytes)
/// - `width` (`u32`, offset 8, 4 bytes)
/// - `height` (`u32`, offset 12, 4 bytes)
/// - `stride_bytes` (`u32`, offset 16, 4 bytes)
/// - `format` (`PixelFormat`, offset 20, 4 bytes)
/// - `modifier` (`u64`, offset 24, 8 bytes)
/// - `acquire_fence` (`SyncFence`, offset 32, 24 bytes)
/// - `release_fence` (`SyncFence`, offset 56, 24 bytes)
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GpuSurfaceDesc {
    pub handle: GpuCapHandle,
    pub width: u32,
    pub height: u32,
    pub stride_bytes: u32,
    pub format: PixelFormat,
    pub modifier: u64,
    pub acquire_fence: SyncFence,
    pub release_fence: SyncFence,
}

impl GpuSurfaceDesc {
    /// Construct a [`GpuSurfaceDesc`] with explicit layout and synchronization fences.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        handle: GpuCapHandle,
        width: u32,
        height: u32,
        stride_bytes: u32,
        format: PixelFormat,
        modifier: u64,
        acquire_fence: SyncFence,
        release_fence: SyncFence,
    ) -> Self {
        Self {
            handle,
            width,
            height,
            stride_bytes,
            format,
            modifier,
            acquire_fence,
            release_fence,
        }
    }

    /// Construct a tightly packed linear surface descriptor with no pending fences.
    #[inline]
    pub const fn linear(
        handle: GpuCapHandle,
        width: u32,
        height: u32,
        format: PixelFormat,
    ) -> Option<Self> {
        let Some(stride_bytes) = format.stride_bytes(width) else {
            return None;
        };
        Some(Self {
            handle,
            width,
            height,
            stride_bytes,
            format,
            modifier: MODIFIER_LINEAR,
            acquire_fence: SyncFence::NONE,
            release_fence: SyncFence::NONE,
        })
    }

    /// Minimum tight row stride required for `(self.width, self.format)`.
    #[inline]
    pub const fn min_stride_bytes(&self) -> Option<u32> {
        self.format.stride_bytes(self.width)
    }

    /// Total byte footprint of the backing surface buffer.
    #[inline]
    pub const fn total_bytes(&self) -> Option<u64> {
        self.format.total_bytes(self.stride_bytes, self.height)
    }

    /// Returns `true` if `modifier == MODIFIER_LINEAR`.
    #[inline]
    pub const fn is_linear(&self) -> bool {
        self.modifier == MODIFIER_LINEAR
    }

    /// Validate structural invariants: non-null handle, non-zero dimensions, and
    /// `stride_bytes >= min_stride_bytes`.
    #[inline]
    pub const fn is_valid(&self) -> bool {
        if !self.handle.is_valid() || self.width == 0 || self.height == 0 {
            return false;
        }
        match self.min_stride_bytes() {
            Some(min_stride) => self.stride_bytes >= min_stride,
            None => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, offset_of, size_of};

    #[test]
    fn abi_sizes_alignments_and_field_offsets() {
        assert_eq!(size_of::<GpuCapHandle>(), 8);
        assert_eq!(align_of::<GpuCapHandle>(), 4);

        assert_eq!(size_of::<PixelFormat>(), 4);
        assert_eq!(align_of::<PixelFormat>(), 4);

        assert_eq!(size_of::<GpuEngineDomain>(), 4);
        assert_eq!(align_of::<GpuEngineDomain>(), 4);

        assert_eq!(size_of::<SyncFenceState>(), 4);
        assert_eq!(align_of::<SyncFenceState>(), 4);

        assert_eq!(size_of::<SyncFence>(), 24);
        assert_eq!(align_of::<SyncFence>(), 8);
        assert_eq!(offset_of!(SyncFence, fence_id), 0);
        assert_eq!(offset_of!(SyncFence, timeline_value), 8);
        assert_eq!(offset_of!(SyncFence, domain), 16);
        assert_eq!(offset_of!(SyncFence, state), 20);

        assert_eq!(size_of::<GpuSurfaceDesc>(), 80);
        assert_eq!(align_of::<GpuSurfaceDesc>(), 8);
        assert_eq!(offset_of!(GpuSurfaceDesc, handle), 0);
        assert_eq!(offset_of!(GpuSurfaceDesc, width), 8);
        assert_eq!(offset_of!(GpuSurfaceDesc, height), 12);
        assert_eq!(offset_of!(GpuSurfaceDesc, stride_bytes), 16);
        assert_eq!(offset_of!(GpuSurfaceDesc, format), 20);
        assert_eq!(offset_of!(GpuSurfaceDesc, modifier), 24);
        assert_eq!(offset_of!(GpuSurfaceDesc, acquire_fence), 32);
        assert_eq!(offset_of!(GpuSurfaceDesc, release_fence), 56);
    }

    #[test]
    fn gpu_cap_handle_wire_roundtrip_and_flags() {
        assert!(GpuCapHandle::NULL.is_null());
        assert!(!GpuCapHandle::NULL.is_valid());
        assert_eq!(GpuCapHandle::NULL.to_u64(), 0);

        let flags = CAP_FLAG_READ | CAP_FLAG_WRITE | CAP_FLAG_SCANOUT | CAP_FLAG_DMABUF;
        let h = GpuCapHandle::new(0xDEAD_BEEF, 0x1234, flags);
        assert!(!h.is_null());
        assert!(h.is_valid());
        assert!(h.has_flags(CAP_FLAG_READ | CAP_FLAG_SCANOUT));
        assert!(!h.has_flags(CAP_FLAG_IMPORTED));

        let raw = h.to_u64();
        assert_eq!(raw, 0x000F_1234_DEAD_BEEFu64);
        assert_eq!(GpuCapHandle::from_u64(raw), h);

        let (lo, hi) = h.to_u32_pair();
        assert_eq!(GpuCapHandle::from_u32_pair(lo, hi), h);

        let imported = h.with_flags(CAP_FLAG_IMPORTED | CAP_FLAG_SHARED);
        assert!(imported.has_flags(CAP_FLAG_IMPORTED | CAP_FLAG_SHARED | CAP_FLAG_SCANOUT));
        assert_eq!(GpuCapHandle::from_u64(imported.to_u64()), imported);
    }

    #[test]
    fn pixel_format_properties_and_stride_math() {
        let cases = [
            (PixelFormat::Bgra8888, 0u32, 4u32, false, false, 1u32, true),
            (PixelFormat::Rgba8888, 1, 4, false, false, 1, true),
            (PixelFormat::Rgbx8888, 2, 4, false, false, 1, false),
            (PixelFormat::Argb8888, 3, 4, false, false, 1, true),
            (PixelFormat::Nv12, 4, 1, true, false, 2, false),
            (PixelFormat::P010, 5, 2, true, true, 2, false),
            (PixelFormat::Rgba16F, 6, 8, false, true, 1, true),
            (PixelFormat::A8, 7, 1, false, false, 1, true),
        ];

        for (fmt, disc, bpp, planar, hdr, planes, alpha) in cases {
            assert_eq!(fmt.to_u32(), disc);
            assert_eq!(PixelFormat::from_u32(disc), Some(fmt));
            assert_eq!(fmt.bytes_per_pixel(), bpp);
            assert_eq!(fmt.is_planar(), planar);
            assert_eq!(fmt.is_hdr(), hdr);
            assert_eq!(fmt.plane_count(), planes);
            assert_eq!(fmt.has_alpha(), alpha);
            assert_eq!(fmt.stride_bytes(1920), Some(1920 * bpp));
        }

        assert_eq!(PixelFormat::from_u32(8), None);
        assert_eq!(PixelFormat::from_u32(u32::MAX), None);

        // Overflow and alignment checks.
        assert_eq!(PixelFormat::Rgba16F.stride_bytes(u32::MAX), None);
        assert_eq!(PixelFormat::Bgra8888.aligned_stride_bytes(100, 0), None);
        assert_eq!(PixelFormat::Bgra8888.aligned_stride_bytes(100, 64), Some(448));
        assert_eq!(PixelFormat::Bgra8888.aligned_stride_bytes(64, 256), Some(256));

        // Total buffer sizes: 4K RGBA8, 4K NV12 (4:2:0 = 1.5x), 4K P010 (1.5x of 2B/sample), 4K RGBA16F.
        assert_eq!(PixelFormat::Bgra8888.total_bytes(3840 * 4, 2160), Some(3840 * 2160 * 4));
        assert_eq!(PixelFormat::Nv12.total_bytes(3840, 2160), Some(3840 * 2160 * 3 / 2));
        assert_eq!(PixelFormat::P010.total_bytes(3840 * 2, 2160), Some(3840 * 2 * 2160 * 3 / 2));
        assert_eq!(PixelFormat::Rgba16F.total_bytes(3840 * 8, 2160), Some(3840 * 2160 * 8));
        // Odd height rounds UV plane up.
        assert_eq!(PixelFormat::Nv12.total_bytes(16, 3), Some(16 * 3 + 16 * 2));
    }

    #[test]
    fn sync_fence_wire_roundtrip_and_timeline_checks() {
        assert!(!SyncFence::NONE.is_valid());
        assert!(SyncFence::NONE.is_signaled());
        assert!(!SyncFence::NONE.is_error());

        let f = SyncFence::unsignaled(42, 1000, GpuEngineDomain::Graphics);
        assert!(f.is_valid());
        assert!(!f.is_signaled());
        assert!(!f.is_reached(999));
        assert!(f.is_reached(1000));
        assert!(f.is_reached(1001));

        let words = f.to_wire_words();
        assert_eq!(SyncFence::from_wire_words(words), Some(f));

        let err_f = SyncFence::new(7, 55, GpuEngineDomain::VideoDecode, SyncFenceState::Error);
        assert!(err_f.is_error());
        assert_eq!(SyncFence::from_wire_words(err_f.to_wire_words()), Some(err_f));

        // Invalid discriminants rejected on wire decode.
        assert_eq!(SyncFence::from_wire_words([1, 2, 0xFF]), None);
        assert_eq!(SyncFence::from_wire_words([1, 2, (99u64 << 32) | 1]), None);
    }

    #[test]
    fn gpu_surface_desc_validation_and_total_bytes() {
        let handle = GpuCapHandle::new(17, 3, CAP_FLAG_READ | CAP_FLAG_SCANOUT);
        let desc = GpuSurfaceDesc::linear(handle, 3840, 2160, PixelFormat::Bgra8888).unwrap();
        assert!(desc.is_valid());
        assert!(desc.is_linear());
        assert_eq!(desc.stride_bytes, 3840 * 4);
        assert_eq!(desc.total_bytes(), Some(3840 * 2160 * 4));

        // Undersized stride fails validation.
        let bad_stride = GpuSurfaceDesc::new(
            handle,
            1920,
            1080,
            1920 * 2,
            PixelFormat::Rgba8888,
            MODIFIER_LINEAR,
            SyncFence::NONE,
            SyncFence::NONE,
        );
        assert!(!bad_stride.is_valid());

        // Null handle or zero dimensions fail validation.
        let bad_handle = GpuSurfaceDesc::linear(GpuCapHandle::NULL, 64, 64, PixelFormat::A8).unwrap();
        assert!(!bad_handle.is_valid());
        let bad_dims = GpuSurfaceDesc::linear(handle, 0, 64, PixelFormat::A8).unwrap();
        assert!(!bad_dims.is_valid());
    }
}
