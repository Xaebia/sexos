// SPDX-License-Identifier: GPL-3.0-only
//! Retained Scene Command Lists (`SceneOp` & `AppSceneBuffer`).
//!
//! Every [`SceneOp`] is strictly 32 bytes and 32-byte aligned (`#[repr(C, align(32))]`)
//! so it maps 1:1 to a GPU SSBO stride of 32 bytes (`[u32; 8]`) with zero CPU-side
//! repacking. Each application owns a 4–64 KiB [`AppSceneBuffer`] backed by a
//! capability-shared VRAM allocation ([`GpuCapHandle`]).

use alloc::vec::Vec;
use core::mem::{align_of, size_of};

/// Exact byte size (and alignment) of a single [`SceneOp`].
pub const SCENE_OP_SIZE: usize = 32;

/// Minimum per-app retained scene buffer capacity (4 KiB = 128 ops).
pub const MIN_SCENE_BUFFER_BYTES: usize = 4 * 1024;

/// Maximum per-app retained scene buffer capacity (64 KiB = 2,048 ops).
pub const MAX_SCENE_BUFFER_BYTES: usize = 64 * 1024;

/// Default per-app retained scene buffer capacity (16 KiB = 512 ops).
pub const DEFAULT_SCENE_BUFFER_BYTES: usize = 16 * 1024;

/// Flag indicating the primitive is guaranteed fully opaque across its interior.
pub const OP_FLAG_OPAQUE: u16 = 1 << 0;

/// Flag indicating premultiplied alpha color channels.
pub const OP_FLAG_PREMULTIPLIED: u16 = 1 << 1;

/// Flag indicating anti-aliased edge coverage should be applied.
pub const OP_FLAG_ANTIALIASED: u16 = 1 << 2;

/// Capability-shared GPU VRAM / DMA-BUF / NVDEC / Vulkan surface handle.
///
/// The upper 16 bits carry a capability generation counter (for revocation
/// safety) and the lower 48 bits identify the kernel-granted VRAM object.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GpuCapHandle(pub u64);

impl GpuCapHandle {
    /// Null / invalid capability handle.
    pub const NULL: Self = Self(0);

    /// Construct a handle from a 48-bit capability ID and a 16-bit generation.
    #[inline]
    pub const fn from_parts(cap_id: u64, generation: u16) -> Self {
        Self((cap_id & 0x0000_FFFF_FFFF_FFFF) | ((generation as u64) << 48))
    }

    /// Raw 64-bit representation.
    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }

    /// Lower 48-bit capability object ID.
    #[inline]
    pub const fn capability_id(self) -> u64 {
        self.0 & 0x0000_FFFF_FFFF_FFFF
    }

    /// Upper 16-bit generation tag.
    #[inline]
    pub const fn generation(self) -> u16 {
        (self.0 >> 48) as u16
    }

    /// Returns `true` if this handle is non-null.
    #[inline]
    pub const fn is_valid(self) -> bool {
        self.0 != 0
    }

    /// Split into `(lo, hi)` 32-bit words for GPU SSBO packing.
    #[inline]
    pub const fn to_u32_pair(self) -> (u32, u32) {
        (self.0 as u32, (self.0 >> 32) as u32)
    }

    /// Reconstruct from `(lo, hi)` 32-bit words.
    #[inline]
    pub const fn from_u32_pair(lo: u32, hi: u32) -> Self {
        Self((lo as u64) | ((hi as u64) << 32))
    }
}

/// Packed RGBA8888 color (GPU `R8G8B8A8_UNORM` little-endian layout: `r | g<<8 | b<<16 | a<<24`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Rgba8 {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl Rgba8 {
    pub const TRANSPARENT: Self = Self::new(0, 0, 0, 0);
    pub const BLACK: Self = Self::new(0, 0, 0, 255);
    pub const WHITE: Self = Self::new(255, 255, 255, 255);

    #[inline]
    pub const fn new(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    #[inline]
    pub const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b, a: 255 }
    }

    #[inline]
    pub const fn to_u32(self) -> u32 {
        (self.r as u32)
            | ((self.g as u32) << 8)
            | ((self.b as u32) << 16)
            | ((self.a as u32) << 24)
    }

    #[inline]
    pub const fn from_u32(v: u32) -> Self {
        Self {
            r: (v & 0xFF) as u8,
            g: ((v >> 8) & 0xFF) as u8,
            b: ((v >> 16) & 0xFF) as u8,
            a: ((v >> 24) & 0xFF) as u8,
        }
    }

    #[inline]
    pub const fn is_opaque(self) -> bool {
        self.a == 255
    }

    #[inline]
    pub const fn is_transparent(self) -> bool {
        self.a == 0
    }
}

/// Signed integer screen-space rectangle (`x, y` origin with non-negative `w, h`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct RectI32 {
    pub x: i32,
    pub y: i32,
    pub w: u32,
    pub h: u32,
}

impl RectI32 {
    pub const EMPTY: Self = Self {
        x: 0,
        y: 0,
        w: 0,
        h: 0,
    };

    #[inline]
    pub const fn new(x: i32, y: i32, w: u32, h: u32) -> Self {
        Self { x, y, w, h }
    }

    #[inline]
    pub const fn right(self) -> i32 {
        let r = (self.x as i64) + (self.w as i64);
        if r > i32::MAX as i64 {
            i32::MAX
        } else if r < i32::MIN as i64 {
            i32::MIN
        } else {
            r as i32
        }
    }

    #[inline]
    pub const fn bottom(self) -> i32 {
        let b = (self.y as i64) + (self.h as i64);
        if b > i32::MAX as i64 {
            i32::MAX
        } else if b < i32::MIN as i64 {
            i32::MIN
        } else {
            b as i32
        }
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.w == 0 || self.h == 0
    }

    #[inline]
    pub const fn area(self) -> u64 {
        (self.w as u64) * (self.h as u64)
    }

    /// Compute the intersection of two rectangles (or `EMPTY` if disjoint).
    #[inline]
    pub fn intersect(self, other: Self) -> Self {
        if self.is_empty() || other.is_empty() {
            return Self::EMPTY;
        }
        let ax0 = self.x as i64;
        let ay0 = self.y as i64;
        let ax1 = ax0 + (self.w as i64);
        let ay1 = ay0 + (self.h as i64);
        let bx0 = other.x as i64;
        let by0 = other.y as i64;
        let bx1 = bx0 + (other.w as i64);
        let by1 = by0 + (other.h as i64);

        let x0 = if ax0 > bx0 { ax0 } else { bx0 };
        let y0 = if ay0 > by0 { ay0 } else { by0 };
        let x1 = if ax1 < bx1 { ax1 } else { bx1 };
        let y1 = if ay1 < by1 { ay1 } else { by1 };
        if x1 <= x0 || y1 <= y0 {
            Self::EMPTY
        } else {
            Self {
                x: x0 as i32,
                y: y0 as i32,
                w: (x1 - x0) as u32,
                h: (y1 - y0) as u32,
            }
        }
    }

    /// Returns `true` if `self` and `other` have non-empty overlap.
    #[inline]
    pub fn intersects(self, other: Self) -> bool {
        if self.is_empty() || other.is_empty() {
            return false;
        }
        let ax0 = self.x as i64;
        let ay0 = self.y as i64;
        let ax1 = ax0 + (self.w as i64);
        let ay1 = ay0 + (self.h as i64);
        let bx0 = other.x as i64;
        let by0 = other.y as i64;
        let bx1 = bx0 + (other.w as i64);
        let by1 = by0 + (other.h as i64);
        ax0 < bx1 && bx0 < ax1 && ay0 < by1 && by0 < ay1
    }

    /// Returns `true` if `self` completely contains `other`.
    #[inline]
    pub fn contains_rect(self, other: Self) -> bool {
        if other.is_empty() {
            return true;
        }
        if self.is_empty() {
            return false;
        }
        let ax0 = self.x as i64;
        let ay0 = self.y as i64;
        let ax1 = ax0 + (self.w as i64);
        let ay1 = ay0 + (self.h as i64);
        let bx0 = other.x as i64;
        let by0 = other.y as i64;
        let bx1 = bx0 + (other.w as i64);
        let by1 = by0 + (other.h as i64);
        ax0 <= bx0 && ay0 <= by0 && ax1 >= bx1 && ay1 >= by1
    }

    /// Returns `true` if point `(px, py)` lies inside `[x, right) × [y, bottom)`.
    #[inline]
    pub const fn contains_point(self, px: i32, py: i32) -> bool {
        let px64 = px as i64;
        let py64 = py as i64;
        let x0 = self.x as i64;
        let y0 = self.y as i64;
        px64 >= x0
            && px64 < x0 + (self.w as i64)
            && py64 >= y0
            && py64 < y0 + (self.h as i64)
    }
}

/// External surface pixel format for zero-copy `VideoSurfaceRef` / `Viewport3dRef`.
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PixelFormat {
    Rgba8Unorm = 0,
    Bgra8Unorm = 1,
    Rgba8Srgb = 2,
    A2B10G10R10Unorm = 3,
    Nv12 = 4,
    P010 = 5,
    Rgba16Float = 6,
}

impl PixelFormat {
    #[inline]
    pub const fn from_u16(v: u16) -> Self {
        match v {
            0 => Self::Rgba8Unorm,
            1 => Self::Bgra8Unorm,
            2 => Self::Rgba8Srgb,
            3 => Self::A2B10G10R10Unorm,
            4 => Self::Nv12,
            5 => Self::P010,
            6 => Self::Rgba16Float,
            _ => Self::Rgba8Unorm,
        }
    }
}

/// Opcode discriminant for [`SceneOp`].
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SceneOpKind {
    SolidRect = 0,
    RoundedRect = 1,
    LinearGradient = 2,
    MsdfGlyphRun = 3,
    DropShadow = 4,
    BackdropBlur = 5,
    VideoSurfaceRef = 6,
    Viewport3dRef = 7,
    ClipPush = 8,
    ClipPop = 9,
}

impl SceneOpKind {
    #[inline]
    pub const fn from_u16(v: u16) -> Option<Self> {
        match v {
            0 => Some(Self::SolidRect),
            1 => Some(Self::RoundedRect),
            2 => Some(Self::LinearGradient),
            3 => Some(Self::MsdfGlyphRun),
            4 => Some(Self::DropShadow),
            5 => Some(Self::BackdropBlur),
            6 => Some(Self::VideoSurfaceRef),
            7 => Some(Self::Viewport3dRef),
            8 => Some(Self::ClipPush),
            9 => Some(Self::ClipPop),
            _ => None,
        }
    }
}

/// Compact 32-byte GPU-aligned scene primitive.
///
/// Layout (32 bytes, 32-byte aligned, `[u32; 8]` on the GPU):
/// - Word 0: `opcode: u16` | `flags: u16`
/// - Word 1: `x: i16` | `y: i16`
/// - Word 2: `w: u16` | `h: u16`
/// - Words 3..8: `payload: [u32; 5]` (primitive-specific parameters)
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SceneOp {
    pub opcode: u16,
    pub flags: u16,
    pub x: i16,
    pub y: i16,
    pub w: u16,
    pub h: u16,
    pub payload: [u32; 5],
}

// Compile-time ABI guarantees for GPU SSBO compatibility.
const _: () = assert!(size_of::<SceneOp>() == SCENE_OP_SIZE);
const _: () = assert!(align_of::<SceneOp>() == SCENE_OP_SIZE);

impl SceneOp {
    /// Construct a `SolidRect` primitive.
    #[inline]
    pub const fn solid_rect(x: i16, y: i16, w: u16, h: u16, color: Rgba8) -> Self {
        let flags = if color.is_opaque() { OP_FLAG_OPAQUE } else { 0 };
        Self {
            opcode: SceneOpKind::SolidRect as u16,
            flags,
            x,
            y,
            w,
            h,
            payload: [color.to_u32(), 0, 0, 0, 0],
        }
    }

    /// Construct a `RoundedRect` primitive with corner radius (in pixels) and optional border.
    #[inline]
    pub const fn rounded_rect(
        x: i16,
        y: i16,
        w: u16,
        h: u16,
        color: Rgba8,
        corner_radius: f32,
    ) -> Self {
        let mut flags = OP_FLAG_ANTIALIASED;
        if color.is_opaque() {
            flags |= OP_FLAG_OPAQUE;
        }
        Self {
            opcode: SceneOpKind::RoundedRect as u16,
            flags,
            x,
            y,
            w,
            h,
            payload: [color.to_u32(), corner_radius.to_bits(), 0, 0, 0],
        }
    }

    /// Construct a `RoundedRect` with a border stroke.
    #[inline]
    pub const fn rounded_rect_bordered(
        x: i16,
        y: i16,
        w: u16,
        h: u16,
        color: Rgba8,
        corner_radius: f32,
        border_color: Rgba8,
        border_width: f32,
    ) -> Self {
        let mut flags = OP_FLAG_ANTIALIASED;
        if color.is_opaque() {
            flags |= OP_FLAG_OPAQUE;
        }
        Self {
            opcode: SceneOpKind::RoundedRect as u16,
            flags,
            x,
            y,
            w,
            h,
            payload: [
                color.to_u32(),
                corner_radius.to_bits(),
                border_color.to_u32(),
                border_width.to_bits(),
                0,
            ],
        }
    }

    /// Construct a `LinearGradient` primitive interpolating from `start_color` to `end_color`
    /// along normalized direction `(dir_x, dir_y)`.
    #[inline]
    pub const fn linear_gradient(
        x: i16,
        y: i16,
        w: u16,
        h: u16,
        start_color: Rgba8,
        end_color: Rgba8,
        dir_x: f32,
        dir_y: f32,
    ) -> Self {
        let flags = if start_color.is_opaque() && end_color.is_opaque() {
            OP_FLAG_OPAQUE
        } else {
            0
        };
        Self {
            opcode: SceneOpKind::LinearGradient as u16,
            flags,
            x,
            y,
            w,
            h,
            payload: [
                start_color.to_u32(),
                end_color.to_u32(),
                dir_x.to_bits(),
                dir_y.to_bits(),
                0,
            ],
        }
    }

    /// Construct an `MsdfGlyphRun` referencing a capability-shared MSDF font atlas in VRAM.
    #[inline]
    pub const fn msdf_glyph_run(
        x: i16,
        y: i16,
        w: u16,
        h: u16,
        color: Rgba8,
        atlas_cap: GpuCapHandle,
        glyph_offset: u32,
        glyph_count: u16,
        px_range_q8: u16,
    ) -> Self {
        let (cap_lo, cap_hi) = atlas_cap.to_u32_pair();
        Self {
            opcode: SceneOpKind::MsdfGlyphRun as u16,
            flags: OP_FLAG_ANTIALIASED,
            x,
            y,
            w,
            h,
            payload: [
                color.to_u32(),
                cap_lo,
                cap_hi,
                glyph_offset,
                (glyph_count as u32) | ((px_range_q8 as u32) << 16),
            ],
        }
    }

    /// Construct a `DropShadow` primitive with blur radius, corner radius, shadow offset, and spread.
    #[inline]
    pub const fn drop_shadow(
        x: i16,
        y: i16,
        w: u16,
        h: u16,
        color: Rgba8,
        blur_radius: f32,
        corner_radius: f32,
        offset_x: i16,
        offset_y: i16,
        spread: f32,
    ) -> Self {
        let packed_offset = (offset_x as u16 as u32) | ((offset_y as u16 as u32) << 16);
        Self {
            opcode: SceneOpKind::DropShadow as u16,
            flags: OP_FLAG_ANTIALIASED,
            x,
            y,
            w,
            h,
            payload: [
                color.to_u32(),
                blur_radius.to_bits(),
                corner_radius.to_bits(),
                packed_offset,
                spread.to_bits(),
            ],
        }
    }

    /// Construct a `BackdropBlur` primitive (frosted glass / acrylic effect over composited pixels).
    #[inline]
    pub const fn backdrop_blur(
        x: i16,
        y: i16,
        w: u16,
        h: u16,
        tint: Rgba8,
        blur_radius: f32,
        corner_radius: f32,
        saturation_q16: u32,
    ) -> Self {
        Self {
            opcode: SceneOpKind::BackdropBlur as u16,
            flags: OP_FLAG_ANTIALIASED,
            x,
            y,
            w,
            h,
            payload: [
                tint.to_u32(),
                blur_radius.to_bits(),
                corner_radius.to_bits(),
                saturation_q16,
                0,
            ],
        }
    }

    /// Construct a zero-copy `VideoSurfaceRef` referencing an `NVDEC` decoded VRAM surface.
    #[inline]
    pub const fn video_surface_ref(
        x: i16,
        y: i16,
        w: u16,
        h: u16,
        nvdec_cap: GpuCapHandle,
        src_w: u16,
        src_h: u16,
        format: PixelFormat,
        corner_radius: f32,
    ) -> Self {
        let (cap_lo, cap_hi) = nvdec_cap.to_u32_pair();
        let packed_dims = (src_w as u32) | ((src_h as u32) << 16);
        Self {
            opcode: SceneOpKind::VideoSurfaceRef as u16,
            flags: OP_FLAG_OPAQUE,
            x,
            y,
            w,
            h,
            payload: [
                cap_lo,
                cap_hi,
                packed_dims,
                format as u16 as u32,
                corner_radius.to_bits(),
            ],
        }
    }

    /// Construct a zero-copy `Viewport3dRef` referencing a Vulkan/3D render target in VRAM.
    #[inline]
    pub const fn viewport_3d_ref(
        x: i16,
        y: i16,
        w: u16,
        h: u16,
        vk_cap: GpuCapHandle,
        src_w: u16,
        src_h: u16,
        format: PixelFormat,
        opaque: bool,
        corner_radius: f32,
    ) -> Self {
        let (cap_lo, cap_hi) = vk_cap.to_u32_pair();
        let packed_dims = (src_w as u32) | ((src_h as u32) << 16);
        let flags = if opaque { OP_FLAG_OPAQUE } else { 0 };
        Self {
            opcode: SceneOpKind::Viewport3dRef as u16,
            flags,
            x,
            y,
            w,
            h,
            payload: [
                cap_lo,
                cap_hi,
                packed_dims,
                format as u16 as u32,
                corner_radius.to_bits(),
            ],
        }
    }

    /// Construct a `ClipPush` op defining a rectangular (optionally rounded) clip region.
    #[inline]
    pub const fn clip_push(x: i16, y: i16, w: u16, h: u16, corner_radius: f32) -> Self {
        Self {
            opcode: SceneOpKind::ClipPush as u16,
            flags: 0,
            x,
            y,
            w,
            h,
            payload: [corner_radius.to_bits(), 0, 0, 0, 0],
        }
    }

    /// Construct a `ClipPop` op restoring the previous clip region.
    #[inline]
    pub const fn clip_pop() -> Self {
        Self {
            opcode: SceneOpKind::ClipPop as u16,
            flags: 0,
            x: 0,
            y: 0,
            w: 0,
            h: 0,
            payload: [0; 5],
        }
    }

    /// Decode the typed [`SceneOpKind`].
    #[inline]
    pub const fn kind(&self) -> Option<SceneOpKind> {
        SceneOpKind::from_u16(self.opcode)
    }

    /// Bounding rectangle in the op's coordinate space.
    #[inline]
    pub const fn bounds(&self) -> RectI32 {
        RectI32 {
            x: self.x as i32,
            y: self.y as i32,
            w: self.w as u32,
            h: self.h as u32,
        }
    }

    /// Effective visual bounding box (expands `DropShadow` by blur + offset + spread).
    #[inline]
    pub fn visual_bounds(&self) -> RectI32 {
        if self.kind() == Some(SceneOpKind::DropShadow) {
            let blur_raw = f32::from_bits(self.payload[1]);
            let spread_raw = f32::from_bits(self.payload[4]);
            let blur = if blur_raw.is_finite() && blur_raw > 0.0 {
                blur_raw
            } else {
                0.0
            };
            let spread = if spread_raw.is_finite() && spread_raw > 0.0 {
                spread_raw
            } else {
                0.0
            };
            let off_x = (self.payload[3] & 0xFFFF) as u16 as i16 as i32;
            let off_y = ((self.payload[3] >> 16) & 0xFFFF) as u16 as i16 as i32;
            // Clamp padding so `pad * 2` and coordinate arithmetic can never overflow.
            let max_pad = (i32::MAX / 2) as f32;
            let sum = blur + spread + 1.0;
            let pad_u32 = if sum.is_finite() && sum > 0.0 {
                if sum > max_pad {
                    (i32::MAX / 2) as u32
                } else {
                    sum as u32
                }
            } else {
                1
            };
            let pad_i32 = pad_u32 as i32;
            let x = (self.x as i32).saturating_add(off_x).saturating_sub(pad_i32);
            let y = (self.y as i32).saturating_add(off_y).saturating_sub(pad_i32);
            let w = (self.w as u32).saturating_add(pad_u32.saturating_mul(2));
            let h = (self.h as u32).saturating_add(pad_u32.saturating_mul(2));
            RectI32::new(x, y, w, h)
        } else {
            self.bounds()
        }
    }

    /// Returns `true` if this primitive is flagged opaque.
    #[inline]
    pub const fn is_opaque(&self) -> bool {
        (self.flags & OP_FLAG_OPAQUE) != 0
    }

    /// Primary color (for ops that store RGBA8 in `payload[0]`).
    #[inline]
    pub const fn primary_color(&self) -> Rgba8 {
        Rgba8::from_u32(self.payload[0])
    }

    /// Extract the [`GpuCapHandle`] for zero-copy surface / atlas ops.
    #[inline]
    pub const fn gpu_cap_handle(&self) -> Option<GpuCapHandle> {
        match self.kind() {
            Some(SceneOpKind::VideoSurfaceRef) | Some(SceneOpKind::Viewport3dRef) => {
                Some(GpuCapHandle::from_u32_pair(self.payload[0], self.payload[1]))
            }
            Some(SceneOpKind::MsdfGlyphRun) => {
                Some(GpuCapHandle::from_u32_pair(self.payload[1], self.payload[2]))
            }
            _ => None,
        }
    }

    /// Corner radius in pixels (0.0 for ops without corner rounding).
    #[inline]
    pub fn corner_radius(&self) -> f32 {
        match self.kind() {
            Some(SceneOpKind::RoundedRect) => f32::from_bits(self.payload[1]),
            Some(SceneOpKind::DropShadow) | Some(SceneOpKind::BackdropBlur) => {
                f32::from_bits(self.payload[2])
            }
            Some(SceneOpKind::VideoSurfaceRef) | Some(SceneOpKind::Viewport3dRef) => {
                f32::from_bits(self.payload[4])
            }
            Some(SceneOpKind::ClipPush) => f32::from_bits(self.payload[0]),
            _ => 0.0,
        }
    }

    /// Returns the opaque inner rectangle guaranteed to have 100% alpha coverage,
    /// or `None` if this op cannot guarantee full tile occlusion.
    pub fn opaque_inner_rect(&self) -> Option<RectI32> {
        if !self.is_opaque() {
            return None;
        }
        match self.kind()? {
            SceneOpKind::SolidRect | SceneOpKind::LinearGradient => Some(self.bounds()),
            SceneOpKind::RoundedRect
            | SceneOpKind::VideoSurfaceRef
            | SceneOpKind::Viewport3dRef => {
                let r = self.corner_radius();
                if !r.is_finite() {
                    return None;
                }
                if r <= 0.0 {
                    return Some(self.bounds());
                }
                // Shrink by ceil(r) to obtain an inscribed rectangle
                // guaranteed to lie strictly inside the rounded corners.
                let inset = (r.min(u32::MAX as f32) as u32).saturating_add(1);
                if self.w as u32 <= inset.saturating_mul(2)
                    || self.h as u32 <= inset.saturating_mul(2)
                {
                    return None;
                }
                Some(RectI32::new(
                    (self.x as i32).saturating_add(inset as i32),
                    (self.y as i32).saturating_add(inset as i32),
                    (self.w as u32) - inset * 2,
                    (self.h as u32) - inset * 2,
                ))
            }
            SceneOpKind::MsdfGlyphRun
            | SceneOpKind::DropShadow
            | SceneOpKind::BackdropBlur
            | SceneOpKind::ClipPush
            | SceneOpKind::ClipPop => None,
        }
    }

    /// Translate this op by `(dx, dy)` into screen space (clamping to `i16`).
    #[inline]
    pub fn translated(mut self, dx: i32, dy: i32) -> Self {
        if self.kind() != Some(SceneOpKind::ClipPop) {
            let nx = (self.x as i32).saturating_add(dx);
            let ny = (self.y as i32).saturating_add(dy);
            self.x = nx.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            self.y = ny.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        }
        self
    }

    /// Pack into 8 little-endian `u32` GPU words (`[u32; 8]`).
    #[inline]
    pub const fn to_words(&self) -> [u32; 8] {
        [
            (self.opcode as u32) | ((self.flags as u32) << 16),
            (self.x as u16 as u32) | ((self.y as u16 as u32) << 16),
            (self.w as u32) | ((self.h as u32) << 16),
            self.payload[0],
            self.payload[1],
            self.payload[2],
            self.payload[3],
            self.payload[4],
        ]
    }
}

/// 64-byte GPU-aligned header placed at the start of each app's capability-shared
/// VRAM scene buffer. Moving or scrolling a window only updates this 64-byte
/// header instead of re-rasterizing megabytes of pixels.
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AppSceneHeader {
    pub app_id: u32,
    pub window_id: u32,
    pub vram_cap: GpuCapHandle,
    pub generation: u64,
    pub window_x: i32,
    pub window_y: i32,
    pub window_w: u32,
    pub window_h: u32,
    pub scroll_x: i32,
    pub scroll_y: i32,
    pub op_count: u32,
    pub capacity_ops: u32,
    pub _reserved: [u32; 2],
}

const _: () = assert!(size_of::<AppSceneHeader>() == 64);

/// Errors returned when mutating an [`AppSceneBuffer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SceneError {
    /// Capacity is outside the supported `[4 KiB, 64 KiB]` capability-shared range.
    InvalidCapacity { requested_bytes: usize },
    /// Buffer reached its configured `SceneOp` capacity.
    BufferFull { capacity_ops: usize },
}

/// Per-application 4–64 KiB retained scene list in capability-shared VRAM.
#[derive(Clone, Debug)]
pub struct AppSceneBuffer {
    header: AppSceneHeader,
    ops: Vec<SceneOp>,
    dirty_bytes: usize,
}

impl AppSceneBuffer {
    /// Create a new retained scene buffer with the given byte capacity (`4 KiB..=64 KiB`).
    pub fn new(
        app_id: u32,
        window_id: u32,
        vram_cap: GpuCapHandle,
        window_bounds: RectI32,
        capacity_bytes: usize,
    ) -> Result<Self, SceneError> {
        if !(MIN_SCENE_BUFFER_BYTES..=MAX_SCENE_BUFFER_BYTES).contains(&capacity_bytes)
            || capacity_bytes % SCENE_OP_SIZE != 0
        {
            return Err(SceneError::InvalidCapacity {
                requested_bytes: capacity_bytes,
            });
        }
        let capacity_ops = capacity_bytes / SCENE_OP_SIZE;
        Ok(Self {
            header: AppSceneHeader {
                app_id,
                window_id,
                vram_cap,
                generation: 1,
                window_x: window_bounds.x,
                window_y: window_bounds.y,
                window_w: window_bounds.w,
                window_h: window_bounds.h,
                scroll_x: 0,
                scroll_y: 0,
                op_count: 0,
                capacity_ops: capacity_ops as u32,
                _reserved: [0; 2],
            },
            ops: Vec::new(),
            dirty_bytes: size_of::<AppSceneHeader>(),
        })
    }

    /// Create a scene buffer with the default 16 KiB capacity (512 ops).
    pub fn with_default_capacity(
        app_id: u32,
        window_id: u32,
        vram_cap: GpuCapHandle,
        window_bounds: RectI32,
    ) -> Self {
        Self::new(
            app_id,
            window_id,
            vram_cap,
            window_bounds,
            DEFAULT_SCENE_BUFFER_BYTES,
        )
        .expect("DEFAULT_SCENE_BUFFER_BYTES is valid")
    }

    /// Append a [`SceneOp`] to the retained scene list.
    pub fn push_op(&mut self, op: SceneOp) -> Result<usize, SceneError> {
        let cap = self.header.capacity_ops as usize;
        if self.ops.len() >= cap {
            return Err(SceneError::BufferFull { capacity_ops: cap });
        }
        let idx = self.ops.len();
        self.ops.push(op);
        self.header.op_count = self.ops.len() as u32;
        self.header.generation = self.header.generation.wrapping_add(1);
        self.dirty_bytes = self.dirty_bytes.saturating_add(SCENE_OP_SIZE);
        Ok(idx)
    }

    /// Clear all scene ops (e.g. before recording a fresh retained frame).
    pub fn clear(&mut self) {
        self.ops.clear();
        self.header.op_count = 0;
        self.header.generation = self.header.generation.wrapping_add(1);
        self.dirty_bytes = size_of::<AppSceneHeader>();
    }

    /// Move or resize the window in-place. Only the 64-byte header is dirtied —
    /// no pixel bitmaps are re-rendered or copied.
    pub fn set_window_bounds(&mut self, bounds: RectI32) {
        self.header.window_x = bounds.x;
        self.header.window_y = bounds.y;
        self.header.window_w = bounds.w;
        self.header.window_h = bounds.h;
        self.header.generation = self.header.generation.wrapping_add(1);
        self.dirty_bytes = size_of::<AppSceneHeader>();
    }

    /// Update the scroll offset in-place (64-byte VRAM header write, zero bitmap bandwidth).
    pub fn set_scroll_offset(&mut self, scroll_x: i32, scroll_y: i32) {
        self.header.scroll_x = scroll_x;
        self.header.scroll_y = scroll_y;
        self.header.generation = self.header.generation.wrapping_add(1);
        self.dirty_bytes = size_of::<AppSceneHeader>();
    }

    /// Current shared-VRAM header.
    #[inline]
    pub const fn header(&self) -> &AppSceneHeader {
        &self.header
    }

    /// Window screen-space bounds.
    #[inline]
    pub const fn window_bounds(&self) -> RectI32 {
        RectI32 {
            x: self.header.window_x,
            y: self.header.window_y,
            w: self.header.window_w,
            h: self.header.window_h,
        }
    }

    /// Current `(scroll_x, scroll_y)` offset.
    #[inline]
    pub const fn scroll_offset(&self) -> (i32, i32) {
        (self.header.scroll_x, self.header.scroll_y)
    }

    /// Slice of retained [`SceneOp`] primitives.
    #[inline]
    pub fn ops(&self) -> &[SceneOp] {
        &self.ops
    }

    /// Number of retained ops currently in the buffer.
    #[inline]
    pub fn op_count(&self) -> usize {
        self.ops.len()
    }

    /// Active command payload size in bytes (`ops.len() * 32`).
    #[inline]
    pub fn ops_byte_size(&self) -> usize {
        self.ops.len() * SCENE_OP_SIZE
    }

    /// Total active VRAM footprint (64-byte header + active ops).
    #[inline]
    pub fn total_byte_size(&self) -> usize {
        size_of::<AppSceneHeader>() + self.ops_byte_size()
    }

    /// Configured maximum capacity in bytes (`4 KiB..=64 KiB`).
    #[inline]
    pub const fn capacity_bytes(&self) -> usize {
        (self.header.capacity_ops as usize) * SCENE_OP_SIZE
    }

    /// Bytes dirtied since the last commit / frame presentation.
    #[inline]
    pub const fn dirty_bytes(&self) -> usize {
        self.dirty_bytes
    }

    /// Mark the current generation as presented to the compositor (resets `dirty_bytes`).
    #[inline]
    pub fn mark_presented(&mut self) {
        self.dirty_bytes = 0;
    }

    /// Serialize all retained ops into packed `u32` GPU words (`8 * op_count`).
    pub fn to_gpu_words(&self) -> Vec<u32> {
        let mut words = alloc::vec![0u32; self.ops.len() * 8];
        for (dst, op) in words.chunks_exact_mut(8).zip(self.ops.iter()) {
            dst.copy_from_slice(&op.to_words());
        }
        words
    }
}
