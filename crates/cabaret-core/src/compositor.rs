//! Linear-light FP32 compositor, 2D transforms, snapping guides, 6 scalers, and 9 blend modes.

use alloc::vec;
use alloc::vec::Vec;
use core::f32::consts::PI;

use crate::math::{
    absf, bicubic_catmull_rom, clamp01, cosf, floorf, lanczos3_weight, lerp, linear_to_srgb,
    linear_to_srgb_u8, sinf, srgb_to_linear, srgb_u8_to_linear, INV_255,
};

// ---------------------------------------------------------------------------
// Exact-to-1-ULP const-built Quadratic LUT for Lanczos-3 kernel on [0.0, 3.0]
// ---------------------------------------------------------------------------

const LANCZOS3_SEGMENTS: usize = 512;

/// Compile-time `sin(x)` accurate to full f64 precision via quadrant reduction + odd Taylor series.
const fn const_sin_f64(x: f64) -> f64 {
    const TWO_PI: f64 = 2.0 * core::f64::consts::PI;
    const HALF_PI: f64 = core::f64::consts::FRAC_PI_2;
    const PI_64: f64 = core::f64::consts::PI;
    let mut r = x;
    while r > PI_64 {
        r -= TWO_PI;
    }
    while r < -PI_64 {
        r += TWO_PI;
    }
    if r > HALF_PI {
        r = PI_64 - r;
    } else if r < -HALF_PI {
        r = -PI_64 - r;
    }
    let r2 = r * r;
    let mut term = r;
    let mut sum = r;
    let mut n = 1;
    while n <= 12 {
        let denom = ((2 * n) * (2 * n + 1)) as f64;
        term = -term * r2 / denom;
        sum += term;
        n += 1;
    }
    sum
}

const fn const_lanczos3_f64(x: f64) -> f64 {
    if x < 1e-12 {
        return 1.0;
    }
    if x >= 3.0 {
        return 0.0;
    }
    let px = core::f64::consts::PI * x;
    let qx = px / 3.0;
    (const_sin_f64(px) / px) * (const_sin_f64(qx) / qx)
}

/// 512-segment 3-point Lagrange quadratic table `[c0, c1, c2]` for `lanczos3_weight(|x|)` on `[0, 3]`.
/// Max error `< 5e-8` (sub-ULP for `f32`), 6 KiB in `.rodata`, zero `sinf` calls at runtime.
const LANCZOS3_QUAD_LUT: [[f32; 3]; LANCZOS3_SEGMENTS] = {
    let mut lut = [[0.0_f32; 3]; LANCZOS3_SEGMENTS];
    let h = 3.0_f64 / (LANCZOS3_SEGMENTS as f64);
    let mut i = 0;
    while i < LANCZOS3_SEGMENTS {
        let x0 = (i as f64) * h;
        let xm = x0 + 0.5 * h;
        let x1 = ((i + 1) as f64) * h;
        let y0 = const_lanczos3_f64(x0);
        let ym = const_lanczos3_f64(xm);
        let y1 = const_lanczos3_f64(x1);
        let c0 = y0;
        let c1 = -3.0 * y0 + 4.0 * ym - y1;
        let c2 = 2.0 * y0 - 4.0 * ym + 2.0 * y1;
        lut[i] = [c0 as f32, c1 as f32, c2 as f32];
        i += 1;
    }
    lut
};

#[inline(always)]
fn lanczos3_weight_fast(x: f32) -> f32 {
    let ax = absf(x);
    if ax < 3.0 {
        let u = ax * (LANCZOS3_SEGMENTS as f32 / 3.0);
        let idx = (u as usize).min(LANCZOS3_SEGMENTS - 1);
        let t = u - idx as f32;
        let [c0, c1, c2] = LANCZOS3_QUAD_LUT[idx];
        c0 + t * (c1 + t * c2)
    } else if ax == 3.0 {
        lanczos3_weight(ax)
    } else {
        0.0
    }
}

/// Exact branchless Catmull-Rom (`a = -0.5`) 4-tap weights for fractional offset `t in [0, 1]`.
/// Weights sum identically to `1.0`.
#[inline(always)]
fn bicubic_weights_4(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    ]
}

/// Evaluates all 6 Lanczos-3 weights for fractional offset `t in [0, 1]` and normalizes them.
#[inline(always)]
fn lanczos3_weights_6(t: f32) -> [f32; 6] {
    let w0 = lanczos3_weight_fast(-2.0 - t);
    let w1 = lanczos3_weight_fast(-1.0 - t);
    let w2 = lanczos3_weight_fast(-t);
    let w3 = lanczos3_weight_fast(1.0 - t);
    let w4 = lanczos3_weight_fast(2.0 - t);
    let w5 = lanczos3_weight_fast(3.0 - t);
    let wsum = w0 + w1 + w2 + w3 + w4 + w5;
    if absf(wsum) > 1e-7 {
        let inv = 1.0 / wsum;
        [w0 * inv, w1 * inv, w2 * inv, w3 * inv, w4 * inv, w5 * inv]
    } else {
        [0.0; 6]
    }
}

/// Linear-light RGBA pixel `[r, g, b, a]`.
///
/// RGB channels are straight (unpremultiplied) linear light (`0.0..=1.0` for SDR,
/// `> 1.0` allowed for HDR), and `a` is coverage in `0.0..=1.0`.
pub type LinearRgba = [f32; 4];

/// Maximum supported dimension for a canvas or group sub-composite (16k).
pub const MAX_COMPOSITOR_DIM: u32 = 16_384;

/// Errors returned by compositor frame allocation and resampling operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompositorError {
    ZeroDimensions,
    DimensionsExceedLimit { width: u32, height: u32 },
    PixelCountMismatch { expected: usize, actual: usize },
    ByteLengthMismatch { expected: usize, actual: usize },
}

/// Linear-light FP32 RGBA image surface.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameBuffer {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<LinearRgba>,
}

impl FrameBuffer {
    /// Allocates a transparent black frame (`[0.0, 0.0, 0.0, 0.0]`).
    pub fn new(width: u32, height: u32) -> Result<Self, CompositorError> {
        Self::filled(width, height, [0.0, 0.0, 0.0, 0.0])
    }

    /// Allocates a frame filled with a single linear RGBA value.
    pub fn filled(width: u32, height: u32, rgba: LinearRgba) -> Result<Self, CompositorError> {
        validate_dims(width, height)?;
        let count = (width as usize)
            .checked_mul(height as usize)
            .ok_or(CompositorError::DimensionsExceedLimit { width, height })?;
        Ok(Self {
            width,
            height,
            pixels: vec![rgba; count],
        })
    }

    /// Wraps an existing pixel vector after checking dimension invariants.
    pub fn from_pixels(
        width: u32,
        height: u32,
        pixels: Vec<LinearRgba>,
    ) -> Result<Self, CompositorError> {
        validate_dims(width, height)?;
        let expected = (width as usize)
            .checked_mul(height as usize)
            .ok_or(CompositorError::DimensionsExceedLimit { width, height })?;
        if pixels.len() != expected {
            return Err(CompositorError::PixelCountMismatch {
                expected,
                actual: pixels.len(),
            });
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    /// Decodes an 8-bit sRGB straight RGBA buffer (`[r, g, b, a, ...]`) into linear FP32.
    pub fn from_srgb_rgba8(
        width: u32,
        height: u32,
        bytes: &[u8],
    ) -> Result<Self, CompositorError> {
        validate_dims(width, height)?;
        let count = (width as usize)
            .checked_mul(height as usize)
            .ok_or(CompositorError::DimensionsExceedLimit { width, height })?;
        let expected = count * 4;
        if bytes.len() != expected {
            return Err(CompositorError::ByteLengthMismatch {
                expected,
                actual: bytes.len(),
            });
        }
        let mut pixels = vec![[0.0_f32; 4]; count];
        for (dst, chunk) in pixels.iter_mut().zip(bytes.chunks_exact(4)) {
            *dst = [
                srgb_u8_to_linear(chunk[0]),
                srgb_u8_to_linear(chunk[1]),
                srgb_u8_to_linear(chunk[2]),
                chunk[3] as f32 * INV_255,
            ];
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    /// Reuses this frame's pixel buffer in-place when decoding an 8-bit sRGB straight RGBA slice.
    pub fn fill_from_srgb_rgba8(
        &mut self,
        width: u32,
        height: u32,
        bytes: &[u8],
    ) -> Result<(), CompositorError> {
        validate_dims(width, height)?;
        let count = (width as usize)
            .checked_mul(height as usize)
            .ok_or(CompositorError::DimensionsExceedLimit { width, height })?;
        let expected = count * 4;
        if bytes.len() != expected {
            return Err(CompositorError::ByteLengthMismatch {
                expected,
                actual: bytes.len(),
            });
        }
        self.width = width;
        self.height = height;
        self.pixels.resize(count, [0.0_f32; 4]);
        for (dst, chunk) in self.pixels.iter_mut().zip(bytes.chunks_exact(4)) {
            *dst = [
                srgb_u8_to_linear(chunk[0]),
                srgb_u8_to_linear(chunk[1]),
                srgb_u8_to_linear(chunk[2]),
                chunk[3] as f32 * INV_255,
            ];
        }
        Ok(())
    }

    /// Encodes the linear FP32 surface into 8-bit sRGB straight RGBA bytes.
    pub fn to_srgb_rgba8(&self) -> Vec<u8> {
        let mut out = vec![0_u8; self.pixels.len() * 4];
        for (&p, dst) in self.pixels.iter().zip(out.chunks_exact_mut(4)) {
            dst[0] = linear_to_srgb_u8(p[0]);
            dst[1] = linear_to_srgb_u8(p[1]);
            dst[2] = linear_to_srgb_u8(p[2]);
            dst[3] = (clamp01(p[3]) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        }
        out
    }

    /// Reads the pixel at `(x, y)` or `None` if out of bounds.
    #[inline]
    pub fn get_pixel(&self, x: u32, y: u32) -> Option<LinearRgba> {
        if x < self.width && y < self.height {
            self.pixels
                .get((y as usize) * (self.width as usize) + (x as usize))
                .copied()
        } else {
            None
        }
    }

    /// Writes the pixel at `(x, y)` if in bounds.
    #[inline]
    pub fn set_pixel(&mut self, x: u32, y: u32, rgba: LinearRgba) {
        if x < self.width && y < self.height {
            let idx = (y as usize) * (self.width as usize) + (x as usize);
            if let Some(slot) = self.pixels.get_mut(idx) {
                *slot = rgba;
            }
        }
    }

    /// Reads the nearest edge-clamped pixel at signed integer coordinates.
    #[inline]
    pub fn sample_clamped(&self, x: i32, y: i32) -> LinearRgba {
        let w = self.width as usize;
        let h = self.height as usize;
        if w == 0 || h == 0 || self.pixels.len() < w.saturating_mul(h) {
            return [0.0, 0.0, 0.0, 0.0];
        }
        let cx = x.clamp(0, self.width as i32 - 1) as usize;
        let cy = y.clamp(0, self.height as i32 - 1) as usize;
        self.pixels[cy * w + cx]
    }

    /// Fills all pixels with `rgba`.
    pub fn clear(&mut self, rgba: LinearRgba) {
        self.pixels.fill(rgba);
    }
}

#[inline]
fn validate_dims(width: u32, height: u32) -> Result<(), CompositorError> {
    if width == 0 || height == 0 {
        return Err(CompositorError::ZeroDimensions);
    }
    if width > MAX_COMPOSITOR_DIM || height > MAX_COMPOSITOR_DIM {
        return Err(CompositorError::DimensionsExceedLimit { width, height });
    }
    Ok(())
}

/// Normalized pivot/alignment anchor within a source or bounding box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Anchor {
    TopLeft,
    TopCenter,
    TopRight,
    CenterLeft,
    Center,
    CenterRight,
    BottomLeft,
    BottomCenter,
    BottomRight,
    Custom { x: f32, y: f32 },
}

impl Default for Anchor {
    fn default() -> Self {
        Self::TopLeft
    }
}

impl Anchor {
    /// Returns `[nx, ny]` in `0.0..=1.0`.
    pub const fn normalized(self) -> [f32; 2] {
        match self {
            Self::TopLeft => [0.0, 0.0],
            Self::TopCenter => [0.5, 0.0],
            Self::TopRight => [1.0, 0.0],
            Self::CenterLeft => [0.0, 0.5],
            Self::Center => [0.5, 0.5],
            Self::CenterRight => [1.0, 0.5],
            Self::BottomLeft => [0.0, 1.0],
            Self::BottomCenter => [0.5, 1.0],
            Self::BottomRight => [1.0, 1.0],
            Self::Custom { x, y } => [x, y],
        }
    }
}

/// Non-destructive source edge crop in source pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CropRect {
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
    pub left: f32,
}

/// All 8 OBS/Cabaret bounding-box scaling modes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BoundsMode {
    /// Use raw `scale` directly without bounding box fitting.
    #[default]
    None,
    /// Stretch non-uniformly to match `bounds`.
    Stretch,
    /// Scale uniformly to fit entirely inside `bounds` (letterboxed).
    Fit,
    /// Scale uniformly to fill `bounds` (may extend beyond bounds unless clipped).
    Fill,
    /// Scale uniformly to cover `bounds` and clip any overflow cleanly to `bounds`.
    Cover,
    /// Scale uniformly so width equals `bounds[0]`.
    ScaleToWidth,
    /// Scale uniformly so height equals `bounds[1]`.
    ScaleToHeight,
    /// Scale down uniformly to fit inside `bounds`, never upscaling above `1.0`.
    MaxOnly,
}

/// Complete 2D transform specification for a scene item.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform2D {
    pub pos: [f32; 2],
    pub scale: [f32; 2],
    pub rot_deg: f32,
    pub anchor: Anchor,
    pub crop: CropRect,
    pub flip_h: bool,
    pub flip_v: bool,
    pub bounds_mode: BoundsMode,
    pub bounds: [f32; 2],
    pub bounds_alignment: Anchor,
}

impl Default for Transform2D {
    fn default() -> Self {
        Self {
            pos: [0.0, 0.0],
            scale: [1.0, 1.0],
            rot_deg: 0.0,
            anchor: Anchor::TopLeft,
            crop: CropRect::default(),
            flip_h: false,
            flip_v: false,
            bounds_mode: BoundsMode::None,
            bounds: [0.0, 0.0],
            bounds_alignment: Anchor::Center,
        }
    }
}

/// Axis-aligned rectangle in canvas coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rect2D {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect2D {
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }
    pub fn right(self) -> f32 {
        self.x + self.w
    }
    pub fn bottom(self) -> f32 {
        self.y + self.h
    }
    pub fn center_x(self) -> f32 {
        self.x + self.w * 0.5
    }
    pub fn center_y(self) -> f32 {
        self.y + self.h * 0.5
    }
}

/// Precomputed affine geometry for rendering a `Transform2D` against a concrete source size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedTransform {
    /// Width and height of cropped source region in source pixels.
    pub cropped_size: [f32; 2],
    /// Effective scale factors `(sx, sy)` from cropped source pixels to canvas pixels.
    pub effective_scale: [f32; 2],
    /// Drawn box size before rotation.
    pub box_size: [f32; 2],
    /// Offset of drawn image inside `box_size` (used for bounded alignment).
    pub inner_offset: [f32; 2],
    /// Drawn image size before rotation (`cropped_size * effective_scale`).
    pub drawn_size: [f32; 2],
    /// Whether overflow outside `box_size` should be clipped (`BoundsMode::Cover`).
    pub clip_to_box: bool,
    /// Axis-aligned bounding box in canvas space after rotation.
    pub aabb: Rect2D,
}

impl Transform2D {
    /// Resolves bounds scaling, alignment, and rotated canvas AABB for a source of `(src_w, src_h)`.
    pub fn resolve(&self, src_w: f32, src_h: f32) -> ResolvedTransform {
        let empty = || ResolvedTransform {
            cropped_size: [0.0, 0.0],
            effective_scale: [0.0, 0.0],
            box_size: [0.0, 0.0],
            inner_offset: [0.0, 0.0],
            drawn_size: [0.0, 0.0],
            clip_to_box: false,
            aabb: Rect2D::new(
                if self.pos[0].is_finite() { self.pos[0] } else { 0.0 },
                if self.pos[1].is_finite() { self.pos[1] } else { 0.0 },
                0.0,
                0.0,
            ),
        };
        if !src_w.is_finite()
            || !src_h.is_finite()
            || !self.pos[0].is_finite()
            || !self.pos[1].is_finite()
            || !self.rot_deg.is_finite()
        {
            return empty();
        }
        let crop_l = self.crop.left.max(0.0);
        let crop_t = self.crop.top.max(0.0);
        let crop_r = self.crop.right.max(0.0);
        let crop_b = self.crop.bottom.max(0.0);
        let cw = (src_w - crop_l - crop_r).max(0.0);
        let ch = (src_h - crop_t - crop_b).max(0.0);

        if !cw.is_finite() || !ch.is_finite() || cw <= 0.0 || ch <= 0.0 {
            return empty();
        }

        let bw = if self.bounds[0].is_finite() {
            self.bounds[0].max(1.0)
        } else {
            1.0
        };
        let bh = if self.bounds[1].is_finite() {
            self.bounds[1].max(1.0)
        } else {
            1.0
        };
        let raw_sx = if self.scale[0].is_finite() {
            self.scale[0]
        } else {
            0.0
        };
        let raw_sy = if self.scale[1].is_finite() {
            self.scale[1]
        } else {
            0.0
        };

        let (eff_sx, eff_sy, box_w, box_h, clip_to_box) = match self.bounds_mode {
            BoundsMode::None => (
                raw_sx,
                raw_sy,
                cw * absf(raw_sx),
                ch * absf(raw_sy),
                false,
            ),
            BoundsMode::Stretch => (bw / cw, bh / ch, bw, bh, false),
            BoundsMode::Fit => {
                let s = (bw / cw).min(bh / ch);
                (s, s, bw, bh, false)
            }
            BoundsMode::Fill => {
                let s = (bw / cw).max(bh / ch);
                (s, s, bw, bh, false)
            }
            BoundsMode::Cover => {
                let s = (bw / cw).max(bh / ch);
                (s, s, bw, bh, true)
            }
            BoundsMode::ScaleToWidth => {
                let s = bw / cw;
                (s, s, bw, ch * s, false)
            }
            BoundsMode::ScaleToHeight => {
                let s = bh / ch;
                (s, s, cw * s, bh, false)
            }
            BoundsMode::MaxOnly => {
                let s = 1.0_f32.min((bw / cw).min(bh / ch));
                (s, s, bw, bh, false)
            }
        };

        let drawn_w = cw * absf(eff_sx);
        let drawn_h = ch * absf(eff_sy);

        let align = self.bounds_alignment.normalized();
        let inner_x = if self.bounds_mode == BoundsMode::None {
            0.0
        } else {
            (box_w - drawn_w) * align[0]
        };
        let inner_y = if self.bounds_mode == BoundsMode::None {
            0.0
        } else {
            (box_h - drawn_h) * align[1]
        };

        // Compute rotated AABB around `self.pos`.
        let anc = self.anchor.normalized();
        let ax = anc[0] * box_w;
        let ay = anc[1] * box_h;

        let (x0, y0, x1, y1) = if clip_to_box {
            (0.0, 0.0, box_w, box_h)
        } else {
            (
                inner_x.min(0.0),
                inner_y.min(0.0),
                (inner_x + drawn_w).max(box_w),
                (inner_y + drawn_h).max(box_h),
            )
        };
        // If `BoundsMode::None` or `ScaleToWidth` or `ScaleToHeight`, tight image box:
        let (rx0, ry0, rx1, ry1) = if matches!(
            self.bounds_mode,
            BoundsMode::None | BoundsMode::ScaleToWidth | BoundsMode::ScaleToHeight
        ) {
            (0.0, 0.0, drawn_w, drawn_h)
        } else if clip_to_box {
            (0.0, 0.0, box_w, box_h)
        } else {
            (x0, y0, x1, y1)
        };

        let rad = self.rot_deg * (PI / 180.0);
        let c = cosf(rad);
        let s = sinf(rad);

        let corners = [(rx0, ry0), (rx1, ry0), (rx1, ry1), (rx0, ry1)];
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for (lx, ly) in corners {
            let dx = lx - ax;
            let dy = ly - ay;
            let wx = self.pos[0] + dx * c - dy * s;
            let wy = self.pos[1] + dx * s + dy * c;
            min_x = min_x.min(wx);
            min_y = min_y.min(wy);
            max_x = max_x.max(wx);
            max_y = max_y.max(wy);
        }

        ResolvedTransform {
            cropped_size: [cw, ch],
            effective_scale: [eff_sx, eff_sy],
            box_size: [box_w, box_h],
            inner_offset: [inner_x, inner_y],
            drawn_size: [drawn_w, drawn_h],
            clip_to_box,
            aabb: Rect2D::new(min_x, min_y, (max_x - min_x).max(0.0), (max_y - min_y).max(0.0)),
        }
    }

    /// Rescales position and scale/bounds proportionally when canvas dimensions change.
    pub fn rescale(&mut self, sx: f32, sy: f32) {
        self.pos[0] *= sx;
        self.pos[1] *= sy;
        if self.bounds_mode == BoundsMode::None {
            self.scale[0] *= sx;
            self.scale[1] *= sy;
        } else {
            self.bounds[0] *= sx;
            self.bounds[1] *= sy;
        }
    }
}

/// Configuration for the canvas snapping guide solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SnapConfig {
    pub snap_distance: f32,
    pub snap_to_canvas_edges: bool,
    pub snap_to_canvas_center: bool,
    pub snap_to_safe_areas: bool,
    pub snap_to_sources: bool,
}

impl Default for SnapConfig {
    fn default() -> Self {
        Self {
            snap_distance: 10.0,
            snap_to_canvas_edges: true,
            snap_to_canvas_center: true,
            snap_to_safe_areas: true,
            snap_to_sources: true,
        }
    }
}

/// Category of snapping target matched by the guide solver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapGuideKind {
    CanvasEdge,
    CanvasCenter,
    SafeArea90,
    SafeArea80,
    SourceEdge,
    SourceCenter,
}

/// Visual guide line produced by the snapping solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SnapGuide {
    Vertical { x: f32, kind: SnapGuideKind },
    Horizontal { y: f32, kind: SnapGuideKind },
}

/// Result of snapping a candidate source rectangle on a canvas.
#[derive(Clone, Debug, PartialEq)]
pub struct SnapResult {
    pub dx: f32,
    pub dy: f32,
    pub snapped_rect: Rect2D,
    pub guides: Vec<SnapGuide>,
}

/// Solves axis-aligned magnetic snapping against canvas edges, centers, safe areas, and sibling sources.
pub fn solve_snap(
    candidate: Rect2D,
    canvas_w: f32,
    canvas_h: f32,
    other_sources: &[Rect2D],
    config: SnapConfig,
) -> SnapResult {
    let cap = 7 + if config.snap_to_sources {
        other_sources.len() * 3
    } else {
        0
    };
    let mut x_targets: Vec<(f32, SnapGuideKind)> = Vec::with_capacity(cap);
    let mut y_targets: Vec<(f32, SnapGuideKind)> = Vec::with_capacity(cap);

    if config.snap_to_canvas_edges {
        x_targets.push((0.0, SnapGuideKind::CanvasEdge));
        x_targets.push((canvas_w, SnapGuideKind::CanvasEdge));
        y_targets.push((0.0, SnapGuideKind::CanvasEdge));
        y_targets.push((canvas_h, SnapGuideKind::CanvasEdge));
    }
    if config.snap_to_canvas_center {
        x_targets.push((canvas_w * 0.5, SnapGuideKind::CanvasCenter));
        y_targets.push((canvas_h * 0.5, SnapGuideKind::CanvasCenter));
    }
    if config.snap_to_safe_areas {
        for (margin, kind) in [
            (0.05, SnapGuideKind::SafeArea90),
            (0.10, SnapGuideKind::SafeArea80),
        ] {
            x_targets.push((canvas_w * margin, kind));
            x_targets.push((canvas_w * (1.0 - margin), kind));
            y_targets.push((canvas_h * margin, kind));
            y_targets.push((canvas_h * (1.0 - margin), kind));
        }
    }
    if config.snap_to_sources {
        for r in other_sources {
            x_targets.push((r.x, SnapGuideKind::SourceEdge));
            x_targets.push((r.right(), SnapGuideKind::SourceEdge));
            x_targets.push((r.center_x(), SnapGuideKind::SourceCenter));
            y_targets.push((r.y, SnapGuideKind::SourceEdge));
            y_targets.push((r.bottom(), SnapGuideKind::SourceEdge));
            y_targets.push((r.center_y(), SnapGuideKind::SourceCenter));
        }
    }

    let cand_xs = [candidate.x, candidate.center_x(), candidate.right()];
    let cand_ys = [candidate.y, candidate.center_y(), candidate.bottom()];

    let mut best_dx = 0.0_f32;
    let mut best_x_dist = config.snap_distance + 1e-4;
    let mut x_matched = false;

    for &cx in &cand_xs {
        for &(tx, _) in &x_targets {
            let dist = absf(tx - cx);
            if dist <= config.snap_distance && dist < best_x_dist {
                best_x_dist = dist;
                best_dx = tx - cx;
                x_matched = true;
            }
        }
    }

    let mut best_dy = 0.0_f32;
    let mut best_y_dist = config.snap_distance + 1e-4;
    let mut y_matched = false;

    for &cy in &cand_ys {
        for &(ty, _) in &y_targets {
            let dist = absf(ty - cy);
            if dist <= config.snap_distance && dist < best_y_dist {
                best_y_dist = dist;
                best_dy = ty - cy;
                y_matched = true;
            }
        }
    }

    let snapped_rect = Rect2D::new(
        candidate.x + best_dx,
        candidate.y + best_dy,
        candidate.w,
        candidate.h,
    );

    let mut guides = Vec::new();
    if x_matched {
        let sx_pts = [
            snapped_rect.x,
            snapped_rect.center_x(),
            snapped_rect.right(),
        ];
        for &(tx, kind) in &x_targets {
            if sx_pts.iter().any(|&p| absf(p - tx) < 1e-3) {
                let g = SnapGuide::Vertical { x: tx, kind };
                if !guides.contains(&g) {
                    guides.push(g);
                }
            }
        }
    }
    if y_matched {
        let sy_pts = [
            snapped_rect.y,
            snapped_rect.center_y(),
            snapped_rect.bottom(),
        ];
        for &(ty, kind) in &y_targets {
            if sy_pts.iter().any(|&p| absf(p - ty) < 1e-3) {
                let g = SnapGuide::Horizontal { y: ty, kind };
                if !guides.contains(&g) {
                    guides.push(g);
                }
            }
        }
    }

    SnapResult {
        dx: best_dx,
        dy: best_dy,
        snapped_rect,
        guides,
    }
}

/// All 6 linear-light resampling scalers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Scaler {
    #[default]
    Auto,
    Point,
    Bilinear,
    Bicubic,
    Lanczos3,
    Area,
}

/// Resolves `Scaler::Auto` to a concrete algorithm based on effective scale factors.
#[inline]
pub fn resolve_auto_scaler(scale_x: f32, scale_y: f32) -> Scaler {
    let min_s = absf(scale_x).min(absf(scale_y));
    let max_s = absf(scale_x).max(absf(scale_y));
    if absf(scale_x - 1.0) < 1e-3 && absf(scale_y - 1.0) < 1e-3 {
        Scaler::Point
    } else if min_s < 0.5 {
        Scaler::Area
    } else if max_s > 1.0 {
        Scaler::Lanczos3
    } else {
        Scaler::Bicubic
    }
}

#[inline]
fn to_premul(p: LinearRgba) -> [f32; 4] {
    let a = clamp01(p[3]);
    [p[0] * a, p[1] * a, p[2] * a, a]
}

#[inline]
fn from_premul(acc: [f32; 4], wsum: f32) -> LinearRgba {
    if absf(wsum) < 1e-7 {
        return [0.0, 0.0, 0.0, 0.0];
    }
    let a = clamp01(acc[3] / wsum);
    if a <= 1e-6 {
        [0.0, 0.0, 0.0, 0.0]
    } else {
        let inv = 1.0 / (a * wsum);
        [
            (acc[0] * inv).max(0.0),
            (acc[1] * inv).max(0.0),
            (acc[2] * inv).max(0.0),
            a,
        ]
    }
}

#[inline(always)]
fn row_is_opaque(row: &[LinearRgba]) -> bool {
    row.iter().all(|p| p[3] == 1.0)
}

/// Samples a `FrameBuffer` in linear light at source coordinates `(sx, sy)` where
/// pixel `(0, 0)` spans `[0..1, 0..1]` with center `(0.5, 0.5)`.
pub fn sample_linear(
    frame: &FrameBuffer,
    sx: f32,
    sy: f32,
    scale_x: f32,
    scale_y: f32,
    scaler: Scaler,
) -> LinearRgba {
    let w = frame.width as usize;
    let h = frame.height as usize;
    if w == 0 || h == 0 || frame.pixels.len() < w.saturating_mul(h) || !sx.is_finite() || !sy.is_finite()
    {
        return [0.0, 0.0, 0.0, 0.0];
    }

    let mode = match scaler {
        Scaler::Auto => resolve_auto_scaler(scale_x, scale_y),
        other => other,
    };

    match mode {
        Scaler::Point => {
            let ix = floorf(sx) as i32;
            let iy = floorf(sy) as i32;
            frame.sample_clamped(ix, iy)
        }
        Scaler::Bilinear => sample_bilinear_fast(frame, sx, sy),
        Scaler::Bicubic => sample_bicubic_fast(frame, sx, sy),
        Scaler::Lanczos3 => sample_lanczos3_fast(frame, sx, sy),
        Scaler::Area => sample_area_fast(frame, sx, sy, scale_x, scale_y),
        Scaler::Auto => unreachable!(),
    }
}

#[inline(always)]
fn sample_bilinear_fast(frame: &FrameBuffer, sx: f32, sy: f32) -> LinearRgba {
    let fx = sx - 0.5;
    let fy = sy - 0.5;
    let x0 = floorf(fx) as i32;
    let y0 = floorf(fy) as i32;
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;

    let w = frame.width as usize;
    let max_x = frame.width as i32 - 1;
    let max_y = frame.height as i32 - 1;

    let (p00, p10, p01, p11) = if x0 >= 0 && x0 < max_x && y0 >= 0 && y0 < max_y {
        let r0 = (y0 as usize) * w + (x0 as usize);
        let r1 = r0 + w;
        (
            to_premul(frame.pixels[r0]),
            to_premul(frame.pixels[r0 + 1]),
            to_premul(frame.pixels[r1]),
            to_premul(frame.pixels[r1 + 1]),
        )
    } else {
        let ix0 = x0.clamp(0, max_x) as usize;
        let ix1 = (x0 + 1).clamp(0, max_x) as usize;
        let iy0 = y0.clamp(0, max_y) as usize;
        let iy1 = (y0 + 1).clamp(0, max_y) as usize;
        let r0 = iy0 * w;
        let r1 = iy1 * w;
        (
            to_premul(frame.pixels[r0 + ix0]),
            to_premul(frame.pixels[r0 + ix1]),
            to_premul(frame.pixels[r1 + ix0]),
            to_premul(frame.pixels[r1 + ix1]),
        )
    };

    let acc = [
        lerp(lerp(p00[0], p10[0], tx), lerp(p01[0], p11[0], tx), ty),
        lerp(lerp(p00[1], p10[1], tx), lerp(p01[1], p11[1], tx), ty),
        lerp(lerp(p00[2], p10[2], tx), lerp(p01[2], p11[2], tx), ty),
        lerp(lerp(p00[3], p10[3], tx), lerp(p01[3], p11[3], tx), ty),
    ];
    from_premul_unit(acc)
}

#[inline(always)]
fn sample_bicubic_fast(frame: &FrameBuffer, sx: f32, sy: f32) -> LinearRgba {
    let fx = sx - 0.5;
    let fy = sy - 0.5;
    let cx = floorf(fx) as i32;
    let cy = floorf(fy) as i32;
    let tx = fx - cx as f32;
    let ty = fy - cy as f32;

    let [wx0, wx1, wx2, wx3] = bicubic_weights_4(tx);
    let [wy0, wy1, wy2, wy3] = bicubic_weights_4(ty);

    let src_w = frame.width as usize;
    let max_x = frame.width as i32 - 1;
    let max_y = frame.height as i32 - 1;

    let iy0 = (cy - 1).clamp(0, max_y) as usize;
    let iy1 = cy.clamp(0, max_y) as usize;
    let iy2 = (cy + 1).clamp(0, max_y) as usize;
    let iy3 = (cy + 2).clamp(0, max_y) as usize;
    let ys = [(iy0, wy0), (iy1, wy1), (iy2, wy2), (iy3, wy3)];

    let mut acc = [0.0_f32; 4];
    if cx >= 1 && cx + 2 <= max_x {
        let bx = (cx - 1) as usize;
        for (iy, wy) in ys {
            let s = &frame.pixels[iy * src_w + bx..iy * src_w + bx + 4];
            let p0 = to_premul(s[0]);
            let p1 = to_premul(s[1]);
            let p2 = to_premul(s[2]);
            let p3 = to_premul(s[3]);
            acc[0] += (p0[0] * wx0 + p1[0] * wx1 + p2[0] * wx2 + p3[0] * wx3) * wy;
            acc[1] += (p0[1] * wx0 + p1[1] * wx1 + p2[1] * wx2 + p3[1] * wx3) * wy;
            acc[2] += (p0[2] * wx0 + p1[2] * wx1 + p2[2] * wx2 + p3[2] * wx3) * wy;
            acc[3] += (p0[3] * wx0 + p1[3] * wx1 + p2[3] * wx2 + p3[3] * wx3) * wy;
        }
    } else {
        let ix0 = (cx - 1).clamp(0, max_x) as usize;
        let ix1 = cx.clamp(0, max_x) as usize;
        let ix2 = (cx + 1).clamp(0, max_x) as usize;
        let ix3 = (cx + 2).clamp(0, max_x) as usize;
        for (iy, wy) in ys {
            let row = &frame.pixels[iy * src_w..(iy + 1) * src_w];
            let p0 = to_premul(row[ix0]);
            let p1 = to_premul(row[ix1]);
            let p2 = to_premul(row[ix2]);
            let p3 = to_premul(row[ix3]);
            acc[0] += (p0[0] * wx0 + p1[0] * wx1 + p2[0] * wx2 + p3[0] * wx3) * wy;
            acc[1] += (p0[1] * wx0 + p1[1] * wx1 + p2[1] * wx2 + p3[1] * wx3) * wy;
            acc[2] += (p0[2] * wx0 + p1[2] * wx1 + p2[2] * wx2 + p3[2] * wx3) * wy;
            acc[3] += (p0[3] * wx0 + p1[3] * wx1 + p2[3] * wx2 + p3[3] * wx3) * wy;
        }
    }
    from_premul_unit(acc)
}

#[inline(always)]
fn sample_lanczos3_fast(frame: &FrameBuffer, sx: f32, sy: f32) -> LinearRgba {
    let fx = sx - 0.5;
    let fy = sy - 0.5;
    let cx = floorf(fx) as i32;
    let cy = floorf(fy) as i32;
    let tx = fx - cx as f32;
    let ty = fy - cy as f32;

    let [wx0, wx1, wx2, wx3, wx4, wx5] = lanczos3_weights_6(tx);
    let [wy0, wy1, wy2, wy3, wy4, wy5] = lanczos3_weights_6(ty);

    let src_w = frame.width as usize;
    let max_x = frame.width as i32 - 1;
    let max_y = frame.height as i32 - 1;

    let mut rows = [[0.0_f32; 4]; 6];
    if cx >= 2 && cx + 3 <= max_x {
        let bx = (cx - 2) as usize;
        for (k, r_dst) in rows.iter_mut().enumerate() {
            let iy = (cy - 2 + k as i32).clamp(0, max_y) as usize;
            let s = &frame.pixels[iy * src_w + bx..iy * src_w + bx + 6];
            let p0 = to_premul(s[0]);
            let p1 = to_premul(s[1]);
            let p2 = to_premul(s[2]);
            let p3 = to_premul(s[3]);
            let p4 = to_premul(s[4]);
            let p5 = to_premul(s[5]);
            *r_dst = [
                p0[0] * wx0 + p1[0] * wx1 + p2[0] * wx2 + p3[0] * wx3 + p4[0] * wx4 + p5[0] * wx5,
                p0[1] * wx0 + p1[1] * wx1 + p2[1] * wx2 + p3[1] * wx3 + p4[1] * wx4 + p5[1] * wx5,
                p0[2] * wx0 + p1[2] * wx1 + p2[2] * wx2 + p3[2] * wx3 + p4[2] * wx4 + p5[2] * wx5,
                p0[3] * wx0 + p1[3] * wx1 + p2[3] * wx2 + p3[3] * wx3 + p4[3] * wx4 + p5[3] * wx5,
            ];
        }
    } else {
        let ix0 = (cx - 2).clamp(0, max_x) as usize;
        let ix1 = (cx - 1).clamp(0, max_x) as usize;
        let ix2 = cx.clamp(0, max_x) as usize;
        let ix3 = (cx + 1).clamp(0, max_x) as usize;
        let ix4 = (cx + 2).clamp(0, max_x) as usize;
        let ix5 = (cx + 3).clamp(0, max_x) as usize;
        for (k, r_dst) in rows.iter_mut().enumerate() {
            let iy = (cy - 2 + k as i32).clamp(0, max_y) as usize;
            let row = &frame.pixels[iy * src_w..(iy + 1) * src_w];
            let p0 = to_premul(row[ix0]);
            let p1 = to_premul(row[ix1]);
            let p2 = to_premul(row[ix2]);
            let p3 = to_premul(row[ix3]);
            let p4 = to_premul(row[ix4]);
            let p5 = to_premul(row[ix5]);
            *r_dst = [
                p0[0] * wx0 + p1[0] * wx1 + p2[0] * wx2 + p3[0] * wx3 + p4[0] * wx4 + p5[0] * wx5,
                p0[1] * wx0 + p1[1] * wx1 + p2[1] * wx2 + p3[1] * wx3 + p4[1] * wx4 + p5[1] * wx5,
                p0[2] * wx0 + p1[2] * wx1 + p2[2] * wx2 + p3[2] * wx3 + p4[2] * wx4 + p5[2] * wx5,
                p0[3] * wx0 + p1[3] * wx1 + p2[3] * wx2 + p3[3] * wx3 + p4[3] * wx4 + p5[3] * wx5,
            ];
        }
    }
    let acc = [
        rows[0][0] * wy0 + rows[1][0] * wy1 + rows[2][0] * wy2 + rows[3][0] * wy3 + rows[4][0] * wy4 + rows[5][0] * wy5,
        rows[0][1] * wy0 + rows[1][1] * wy1 + rows[2][1] * wy2 + rows[3][1] * wy3 + rows[4][1] * wy4 + rows[5][1] * wy5,
        rows[0][2] * wy0 + rows[1][2] * wy1 + rows[2][2] * wy2 + rows[3][2] * wy3 + rows[4][2] * wy4 + rows[5][2] * wy5,
        rows[0][3] * wy0 + rows[1][3] * wy1 + rows[2][3] * wy2 + rows[3][3] * wy3 + rows[4][3] * wy4 + rows[5][3] * wy5,
    ];
    from_premul_unit(acc)
}

fn sample_area_fast(frame: &FrameBuffer, sx: f32, sy: f32, scale_x: f32, scale_y: f32) -> LinearRgba {
    let inv_x = if scale_x.is_finite() && absf(scale_x) > 1e-5 {
        (1.0 / absf(scale_x)).max(1.0).min(frame.width as f32 * 2.0)
    } else {
        1.0
    };
    let inv_y = if scale_y.is_finite() && absf(scale_y) > 1e-5 {
        (1.0 / absf(scale_y)).max(1.0).min(frame.height as f32 * 2.0)
    } else {
        1.0
    };
    let half_w = 0.5 * inv_x;
    let half_h = 0.5 * inv_y;
    let rx0 = sx - half_w;
    let rx1 = sx + half_w;
    let ry0 = sy - half_h;
    let ry1 = sy + half_h;
    let x0 = floorf(rx0) as i32;
    let x1 = floorf(rx1 - 1e-5) as i32;
    let y0 = floorf(ry0) as i32;
    let y1 = floorf(ry1 - 1e-5) as i32;

    let src_w = frame.width as usize;
    let max_x = frame.width as i32 - 1;
    let max_y = frame.height as i32 - 1;

    let mut acc = [0.0_f32; 4];
    let mut wsum = 0.0_f32;
    for iy in y0..=y1 {
        let oy = (ry1.min(iy as f32 + 1.0) - ry0.max(iy as f32)).max(0.0);
        if oy <= 0.0 {
            continue;
        }
        let row = &frame.pixels[(iy.clamp(0, max_y) as usize) * src_w..][..src_w];
        let mut row_acc = [0.0_f32; 4];
        let mut row_w = 0.0_f32;
        for ix in x0..=x1 {
            let ox = (rx1.min(ix as f32 + 1.0) - rx0.max(ix as f32)).max(0.0);
            if ox <= 0.0 {
                continue;
            }
            let p = to_premul(row[ix.clamp(0, max_x) as usize]);
            row_acc[0] += p[0] * ox;
            row_acc[1] += p[1] * ox;
            row_acc[2] += p[2] * ox;
            row_acc[3] += p[3] * ox;
            row_w += ox;
        }
        acc[0] += row_acc[0] * oy;
        acc[1] += row_acc[1] * oy;
        acc[2] += row_acc[2] * oy;
        acc[3] += row_acc[3] * oy;
        wsum += row_w * oy;
    }
    if wsum <= 1e-7 {
        sample_bilinear_fast(frame, sx, sy)
    } else {
        from_premul(acc, wsum)
    }
}

#[inline(always)]
fn from_premul_unit(acc: [f32; 4]) -> LinearRgba {
    let a = clamp01(acc[3]);
    if a <= 1e-6 {
        [0.0, 0.0, 0.0, 0.0]
    } else if a >= 1.0 {
        [acc[0].max(0.0), acc[1].max(0.0), acc[2].max(0.0), 1.0]
    } else {
        let inv = 1.0 / a;
        [
            (acc[0] * inv).max(0.0),
            (acc[1] * inv).max(0.0),
            (acc[2] * inv).max(0.0),
            a,
        ]
    }
}

#[cfg(test)]
fn sample_separable_kernel(
    frame: &FrameBuffer,
    sx: f32,
    sy: f32,
    radius: i32,
    kernel: fn(f32) -> f32,
) -> LinearRgba {
    let fx = sx - 0.5;
    let fy = sy - 0.5;
    let cx = floorf(fx) as i32;
    let cy = floorf(fy) as i32;
    let tx = fx - cx as f32;
    let ty = fy - cy as f32;

    let src_w = frame.width as usize;
    let max_x = frame.width as i32 - 1;
    let max_y = frame.height as i32 - 1;

    let tap_count = (radius * 2) as usize;
    let mut wx_arr = [0.0_f32; 6];
    let mut ix_arr = [0_usize; 6];
    let mut wsum_x = 0.0_f32;
    for k in 0..tap_count {
        let dx = (1 - radius) + k as i32;
        let wx = kernel(dx as f32 - tx);
        wx_arr[k] = wx;
        ix_arr[k] = (cx + dx).clamp(0, max_x) as usize;
        wsum_x += wx;
    }

    let mut acc = [0.0_f32; 4];
    let mut wsum_y = 0.0_f32;
    for k_y in 0..tap_count {
        let dy = (1 - radius) + k_y as i32;
        let wy = kernel(dy as f32 - ty);
        if absf(wy) < 1e-7 {
            continue;
        }
        let iy = (cy + dy).clamp(0, max_y) as usize;
        let row = &frame.pixels[iy * src_w..(iy + 1) * src_w];
        let mut row_acc = [0.0_f32; 4];
        for k_x in 0..tap_count {
            let wx = wx_arr[k_x];
            if absf(wx) < 1e-7 {
                continue;
            }
            let p = to_premul(row[ix_arr[k_x]]);
            row_acc[0] += p[0] * wx;
            row_acc[1] += p[1] * wx;
            row_acc[2] += p[2] * wx;
            row_acc[3] += p[3] * wx;
        }
        acc[0] += row_acc[0] * wy;
        acc[1] += row_acc[1] * wy;
        acc[2] += row_acc[2] * wy;
        acc[3] += row_acc[3] * wy;
        wsum_y += wy;
    }
    from_premul(acc, wsum_x * wsum_y)
}

/// Compact horizontal 4-tap descriptor for edge-padded row slices (`pad = 4` on each side).
#[derive(Clone, Copy)]
struct Tap4X {
    base: usize,
    w: [f32; 4],
}

#[derive(Clone, Copy)]
struct Tap4Y {
    idx: [usize; 4],
    w: [f32; 4],
}

/// Compact horizontal 6-tap descriptor for edge-padded row slices (`pad = 6` on each side).
#[derive(Clone, Copy)]
struct Tap6X {
    base: usize,
    w: [f32; 6],
}

#[derive(Clone, Copy)]
struct Tap6Y {
    idx: [usize; 6],
    w: [f32; 6],
}

#[derive(Clone, Copy)]
struct Tap2 {
    i0: usize,
    i1: usize,
    t: f32,
}

#[derive(Clone, Copy)]
struct AreaTap {
    start: usize,
    count: usize,
    w_offset: usize,
}

fn build_taps_4_x<I: ExactSizeIterator<Item = f32>>(coords: I, src_len: usize) -> Vec<Tap4X> {
    let max_base = src_len as i32 + 4;
    let mut taps = Vec::with_capacity(coords.len());
    for s in coords {
        let f = s - 0.5;
        let c = floorf(f) as i32;
        let t = f - c as f32;
        let base = (c + 3).clamp(0, max_base) as usize;
        let w = [
            bicubic_catmull_rom(-1.0 - t),
            bicubic_catmull_rom(-t),
            bicubic_catmull_rom(1.0 - t),
            bicubic_catmull_rom(2.0 - t),
        ];
        taps.push(Tap4X { base, w });
    }
    taps
}

fn build_taps_4_y<I: ExactSizeIterator<Item = f32>>(coords: I, src_len: usize) -> Vec<Tap4Y> {
    let max_i = src_len as i32 - 1;
    let mut taps = Vec::with_capacity(coords.len());
    for s in coords {
        let f = s - 0.5;
        let c = floorf(f) as i32;
        let t = f - c as f32;
        let idx = [
            (c - 1).clamp(0, max_i) as usize,
            c.clamp(0, max_i) as usize,
            (c + 1).clamp(0, max_i) as usize,
            (c + 2).clamp(0, max_i) as usize,
        ];
        let w = [
            bicubic_catmull_rom(-1.0 - t),
            bicubic_catmull_rom(-t),
            bicubic_catmull_rom(1.0 - t),
            bicubic_catmull_rom(2.0 - t),
        ];
        taps.push(Tap4Y { idx, w });
    }
    taps
}

fn build_taps_6_x<I: ExactSizeIterator<Item = f32>>(coords: I, src_len: usize) -> Vec<Tap6X> {
    let max_base = src_len as i32 + 6;
    let mut taps = Vec::with_capacity(coords.len());
    for s in coords {
        let f = s - 0.5;
        let c = floorf(f) as i32;
        let t = f - c as f32;
        let base = (c + 4).clamp(0, max_base) as usize;
        taps.push(Tap6X {
            base,
            w: lanczos3_weights_6(t),
        });
    }
    taps
}

fn build_taps_6_y<I: ExactSizeIterator<Item = f32>>(coords: I, src_len: usize) -> Vec<Tap6Y> {
    let max_i = src_len as i32 - 1;
    let mut taps = Vec::with_capacity(coords.len());
    for s in coords {
        let f = s - 0.5;
        let c = floorf(f) as i32;
        let t = f - c as f32;
        let idx = [
            (c - 2).clamp(0, max_i) as usize,
            (c - 1).clamp(0, max_i) as usize,
            c.clamp(0, max_i) as usize,
            (c + 1).clamp(0, max_i) as usize,
            (c + 2).clamp(0, max_i) as usize,
            (c + 3).clamp(0, max_i) as usize,
        ];
        taps.push(Tap6Y {
            idx,
            w: lanczos3_weights_6(t),
        });
    }
    taps
}

fn build_taps_2<I: ExactSizeIterator<Item = f32>>(coords: I, src_len: usize) -> Vec<Tap2> {
    let max_i = src_len as i32 - 1;
    let mut taps = Vec::with_capacity(coords.len());
    for s in coords {
        let f = s - 0.5;
        let c = floorf(f) as i32;
        let t = f - c as f32;
        taps.push(Tap2 {
            i0: c.clamp(0, max_i) as usize,
            i1: (c + 1).clamp(0, max_i) as usize,
            t,
        });
    }
    taps
}

fn build_area_taps<I: ExactSizeIterator<Item = f32>>(
    coords: I,
    src_len: usize,
    scale: f32,
) -> (Vec<AreaTap>, Vec<(usize, f32)>) {
    let inv = if scale.is_finite() && absf(scale) > 1e-5 {
        (1.0 / absf(scale)).max(1.0).min(src_len as f32 * 2.0)
    } else {
        1.0
    };
    let half = 0.5 * inv;
    let max_i = src_len as i32 - 1;
    let mut taps = Vec::with_capacity(coords.len());
    let mut weights: Vec<(usize, f32)> = Vec::with_capacity(coords.len() * (inv as usize + 2));

    for s in coords {
        let r0 = s - half;
        let r1 = s + half;
        let i0 = floorf(r0) as i32;
        let i1 = floorf(r1 - 1e-5) as i32;
        let w_offset = weights.len();
        let mut wsum = 0.0_f32;
        for ii in i0..=i1 {
            let ov = (r1.min(ii as f32 + 1.0) - r0.max(ii as f32)).max(0.0);
            if ov > 0.0 {
                weights.push((ii.clamp(0, max_i) as usize, ov));
                wsum += ov;
            }
        }
        let count = weights.len() - w_offset;
        if count > 0 && wsum > 1e-7 {
            let inv_w = 1.0 / wsum;
            for entry in &mut weights[w_offset..w_offset + count] {
                entry.1 *= inv_w;
            }
        }
        taps.push(AreaTap {
            start: i0.clamp(0, max_i) as usize,
            count,
            w_offset,
        });
    }
    (taps, weights)
}

#[inline]
fn fill_premul_padded<const PAD: usize>(
    src_row: &[LinearRgba],
    dst_pad: &mut [[f32; 4]],
) -> bool {
    let w = src_row.len();
    let opaque = row_is_opaque(src_row);
    if opaque {
        dst_pad[PAD..PAD + w].copy_from_slice(src_row);
    } else {
        for (dst, &p) in dst_pad[PAD..PAD + w].iter_mut().zip(src_row.iter()) {
            *dst = to_premul(p);
        }
    }
    let left = dst_pad[PAD];
    let right = dst_pad[PAD + w - 1];
    dst_pad[..PAD].fill(left);
    dst_pad[PAD + w..PAD + w + PAD].fill(right);
    opaque
}

#[inline]
fn fill_premul_row_detect(src_row: &[LinearRgba], dst_premul: &mut [[f32; 4]]) -> bool {
    if row_is_opaque(src_row) {
        dst_premul.copy_from_slice(src_row);
        true
    } else {
        for (dst, &p) in dst_premul.iter_mut().zip(src_row.iter()) {
            *dst = to_premul(p);
        }
        false
    }
}

/// Runs L2-resident streaming 2-pass separable 4-tap (Bicubic) resampling using a 4-row
/// direct-mapped ring buffer (`~245 KiB` at 4K instead of `66 MiB`) and contiguous padded taps.
fn run_separable_4<F: FnMut(usize, &[LinearRgba])>(
    frame: &FrameBuffer,
    x_taps: &[Tap4X],
    y_taps: &[Tap4Y],
    mut emit_row: F,
) {
    let src_w = frame.width as usize;
    let dst_w = x_taps.len();
    if dst_w == 0 || y_taps.is_empty() || src_w == 0 {
        return;
    }

    let mut ring = vec![[0.0_f32; 4]; 4 * dst_w];
    let mut cached_sy = [usize::MAX; 4];
    let mut row_opaque = [false; 4];
    let mut src_pad = vec![[0.0_f32; 4]; src_w + 8];
    let mut out_row = vec![[0.0_f32; 4]; dst_w];

    for (y, tap) in y_taps.iter().enumerate() {
        for &sy in &tap.idx {
            let slot = sy & 3;
            if cached_sy[slot] != sy {
                let src_row = &frame.pixels[sy * src_w..(sy + 1) * src_w];
                let opaque = fill_premul_padded::<4>(src_row, &mut src_pad);
                row_opaque[slot] = opaque;
                cached_sy[slot] = sy;
                let dst_tmp = &mut ring[slot * dst_w..(slot + 1) * dst_w];
                if opaque {
                    for (dst, xt) in dst_tmp.iter_mut().zip(x_taps.iter()) {
                        let s = &src_pad[xt.base..xt.base + 4];
                        let [w0, w1, w2, w3] = xt.w;
                        *dst = [
                            s[0][0] * w0 + s[1][0] * w1 + s[2][0] * w2 + s[3][0] * w3,
                            s[0][1] * w0 + s[1][1] * w1 + s[2][1] * w2 + s[3][1] * w3,
                            s[0][2] * w0 + s[1][2] * w1 + s[2][2] * w2 + s[3][2] * w3,
                            1.0,
                        ];
                    }
                } else {
                    for (dst, xt) in dst_tmp.iter_mut().zip(x_taps.iter()) {
                        let s = &src_pad[xt.base..xt.base + 4];
                        let [w0, w1, w2, w3] = xt.w;
                        *dst = [
                            s[0][0] * w0 + s[1][0] * w1 + s[2][0] * w2 + s[3][0] * w3,
                            s[0][1] * w0 + s[1][1] * w1 + s[2][1] * w2 + s[3][1] * w3,
                            s[0][2] * w0 + s[1][2] * w1 + s[2][2] * w2 + s[3][2] * w3,
                            s[0][3] * w0 + s[1][3] * w1 + s[2][3] * w2 + s[3][3] * w3,
                        ];
                    }
                }
            }
        }

        let s0 = tap.idx[0] & 3;
        let s1 = tap.idx[1] & 3;
        let s2 = tap.idx[2] & 3;
        let s3 = tap.idx[3] & 3;
        let r0 = &ring[s0 * dst_w..][..dst_w];
        let r1 = &ring[s1 * dst_w..][..dst_w];
        let r2 = &ring[s2 * dst_w..][..dst_w];
        let r3 = &ring[s3 * dst_w..][..dst_w];
        let [w0, w1, w2, w3] = tap.w;

        if row_opaque[s0] && row_opaque[s1] && row_opaque[s2] && row_opaque[s3] {
            for x in 0..dst_w {
                let p0 = r0[x];
                let p1 = r1[x];
                let p2 = r2[x];
                let p3 = r3[x];
                out_row[x] = [
                    (p0[0] * w0 + p1[0] * w1 + p2[0] * w2 + p3[0] * w3).max(0.0),
                    (p0[1] * w0 + p1[1] * w1 + p2[1] * w2 + p3[1] * w3).max(0.0),
                    (p0[2] * w0 + p1[2] * w1 + p2[2] * w2 + p3[2] * w3).max(0.0),
                    1.0,
                ];
            }
        } else {
            for x in 0..dst_w {
                let p0 = r0[x];
                let p1 = r1[x];
                let p2 = r2[x];
                let p3 = r3[x];
                let acc = [
                    p0[0] * w0 + p1[0] * w1 + p2[0] * w2 + p3[0] * w3,
                    p0[1] * w0 + p1[1] * w1 + p2[1] * w2 + p3[1] * w3,
                    p0[2] * w0 + p1[2] * w1 + p2[2] * w2 + p3[2] * w3,
                    p0[3] * w0 + p1[3] * w1 + p2[3] * w2 + p3[3] * w3,
                ];
                out_row[x] = from_premul_unit(acc);
            }
        }
        emit_row(y, &out_row);
    }
}

/// Runs L2-resident streaming 2-pass separable 6-tap (Lanczos3) resampling using an 8-row
/// direct-mapped ring buffer (`~490 KiB` at 4K instead of `66 MiB`) and contiguous padded taps.
fn run_separable_6<F: FnMut(usize, &[LinearRgba])>(
    frame: &FrameBuffer,
    x_taps: &[Tap6X],
    y_taps: &[Tap6Y],
    mut emit_row: F,
) {
    let src_w = frame.width as usize;
    let dst_w = x_taps.len();
    if dst_w == 0 || y_taps.is_empty() || src_w == 0 {
        return;
    }

    let mut ring = vec![[0.0_f32; 4]; 8 * dst_w];
    let mut cached_sy = [usize::MAX; 8];
    let mut row_opaque = [false; 8];
    let mut src_pad = vec![[0.0_f32; 4]; src_w + 12];
    let mut out_row = vec![[0.0_f32; 4]; dst_w];

    for (y, tap) in y_taps.iter().enumerate() {
        for &sy in &tap.idx {
            let slot = sy & 7;
            if cached_sy[slot] != sy {
                let src_row = &frame.pixels[sy * src_w..(sy + 1) * src_w];
                let opaque = fill_premul_padded::<6>(src_row, &mut src_pad);
                row_opaque[slot] = opaque;
                cached_sy[slot] = sy;
                let dst_tmp = &mut ring[slot * dst_w..(slot + 1) * dst_w];
                if opaque {
                    for (dst, xt) in dst_tmp.iter_mut().zip(x_taps.iter()) {
                        let s = &src_pad[xt.base..xt.base + 6];
                        let [w0, w1, w2, w3, w4, w5] = xt.w;
                        *dst = [
                            s[0][0] * w0 + s[1][0] * w1 + s[2][0] * w2 + s[3][0] * w3 + s[4][0] * w4 + s[5][0] * w5,
                            s[0][1] * w0 + s[1][1] * w1 + s[2][1] * w2 + s[3][1] * w3 + s[4][1] * w4 + s[5][1] * w5,
                            s[0][2] * w0 + s[1][2] * w1 + s[2][2] * w2 + s[3][2] * w3 + s[4][2] * w4 + s[5][2] * w5,
                            1.0,
                        ];
                    }
                } else {
                    for (dst, xt) in dst_tmp.iter_mut().zip(x_taps.iter()) {
                        let s = &src_pad[xt.base..xt.base + 6];
                        let [w0, w1, w2, w3, w4, w5] = xt.w;
                        *dst = [
                            s[0][0] * w0 + s[1][0] * w1 + s[2][0] * w2 + s[3][0] * w3 + s[4][0] * w4 + s[5][0] * w5,
                            s[0][1] * w0 + s[1][1] * w1 + s[2][1] * w2 + s[3][1] * w3 + s[4][1] * w4 + s[5][1] * w5,
                            s[0][2] * w0 + s[1][2] * w1 + s[2][2] * w2 + s[3][2] * w3 + s[4][2] * w4 + s[5][2] * w5,
                            s[0][3] * w0 + s[1][3] * w1 + s[2][3] * w2 + s[3][3] * w3 + s[4][3] * w4 + s[5][3] * w5,
                        ];
                    }
                }
            }
        }

        let s0 = tap.idx[0] & 7;
        let s1 = tap.idx[1] & 7;
        let s2 = tap.idx[2] & 7;
        let s3 = tap.idx[3] & 7;
        let s4 = tap.idx[4] & 7;
        let s5 = tap.idx[5] & 7;
        let r0 = &ring[s0 * dst_w..][..dst_w];
        let r1 = &ring[s1 * dst_w..][..dst_w];
        let r2 = &ring[s2 * dst_w..][..dst_w];
        let r3 = &ring[s3 * dst_w..][..dst_w];
        let r4 = &ring[s4 * dst_w..][..dst_w];
        let r5 = &ring[s5 * dst_w..][..dst_w];
        let [w0, w1, w2, w3, w4, w5] = tap.w;

        if row_opaque[s0]
            && row_opaque[s1]
            && row_opaque[s2]
            && row_opaque[s3]
            && row_opaque[s4]
            && row_opaque[s5]
        {
            for x in 0..dst_w {
                let p0 = r0[x];
                let p1 = r1[x];
                let p2 = r2[x];
                let p3 = r3[x];
                let p4 = r4[x];
                let p5 = r5[x];
                out_row[x] = [
                    (p0[0] * w0 + p1[0] * w1 + p2[0] * w2 + p3[0] * w3 + p4[0] * w4 + p5[0] * w5).max(0.0),
                    (p0[1] * w0 + p1[1] * w1 + p2[1] * w2 + p3[1] * w3 + p4[1] * w4 + p5[1] * w5).max(0.0),
                    (p0[2] * w0 + p1[2] * w1 + p2[2] * w2 + p3[2] * w3 + p4[2] * w4 + p5[2] * w5).max(0.0),
                    1.0,
                ];
            }
        } else {
            for x in 0..dst_w {
                let p0 = r0[x];
                let p1 = r1[x];
                let p2 = r2[x];
                let p3 = r3[x];
                let p4 = r4[x];
                let p5 = r5[x];
                let acc = [
                    p0[0] * w0 + p1[0] * w1 + p2[0] * w2 + p3[0] * w3 + p4[0] * w4 + p5[0] * w5,
                    p0[1] * w0 + p1[1] * w1 + p2[1] * w2 + p3[1] * w3 + p4[1] * w4 + p5[1] * w5,
                    p0[2] * w0 + p1[2] * w1 + p2[2] * w2 + p3[2] * w3 + p4[2] * w4 + p5[2] * w5,
                    p0[3] * w0 + p1[3] * w1 + p2[3] * w2 + p3[3] * w3 + p4[3] * w4 + p5[3] * w5,
                ];
                out_row[x] = from_premul_unit(acc);
            }
        }
        emit_row(y, &out_row);
    }
}

/// Runs fast bilinear resampling with a 2-row direct-mapped horizontal ring cache (`slot = sy & 1`):
/// each source row is horizontally filtered once and reused across consecutive vertical outputs,
/// while the vertical blend is a pure stride-1 vectorizable loop.
fn run_separable_bilinear<F: FnMut(usize, &[LinearRgba])>(
    frame: &FrameBuffer,
    x_taps: &[Tap2],
    y_taps: &[Tap2],
    mut emit_row: F,
) {
    let src_w = frame.width as usize;
    let dst_w = x_taps.len();
    if dst_w == 0 || y_taps.is_empty() || src_w == 0 {
        return;
    }

    let mut ring = vec![[0.0_f32; 4]; 2 * dst_w];
    let mut cached_sy = [usize::MAX; 2];
    let mut row_opaque = [false; 2];
    let mut src_premul = vec![[0.0_f32; 4]; src_w];
    let mut out_row = vec![[0.0_f32; 4]; dst_w];

    let fill_slot = |sy: usize,
                     ring: &mut [LinearRgba],
                     cached_sy: &mut [usize; 2],
                     row_opaque: &mut [bool; 2],
                     src_premul: &mut [[f32; 4]]| {
        let slot = sy & 1;
        if cached_sy[slot] != sy {
            let src_row = &frame.pixels[sy * src_w..(sy + 1) * src_w];
            let opaque = fill_premul_row_detect(src_row, src_premul);
            row_opaque[slot] = opaque;
            cached_sy[slot] = sy;
            let dst_tmp = &mut ring[slot * dst_w..(slot + 1) * dst_w];
            if opaque {
                for (dst, xt) in dst_tmp.iter_mut().zip(x_taps.iter()) {
                    let p0 = src_premul[xt.i0];
                    let p1 = src_premul[xt.i1];
                    let tx = xt.t;
                    *dst = [
                        lerp(p0[0], p1[0], tx),
                        lerp(p0[1], p1[1], tx),
                        lerp(p0[2], p1[2], tx),
                        1.0,
                    ];
                }
            } else {
                for (dst, xt) in dst_tmp.iter_mut().zip(x_taps.iter()) {
                    let p0 = src_premul[xt.i0];
                    let p1 = src_premul[xt.i1];
                    let tx = xt.t;
                    *dst = [
                        lerp(p0[0], p1[0], tx),
                        lerp(p0[1], p1[1], tx),
                        lerp(p0[2], p1[2], tx),
                        lerp(p0[3], p1[3], tx),
                    ];
                }
            }
        }
        slot
    };

    for (y, yt) in y_taps.iter().enumerate() {
        let s0 = fill_slot(yt.i0, &mut ring, &mut cached_sy, &mut row_opaque, &mut src_premul);
        if yt.i1 == yt.i0 {
            let r0 = &ring[s0 * dst_w..][..dst_w];
            if row_opaque[s0] {
                for (dst, &p) in out_row.iter_mut().zip(r0.iter()) {
                    *dst = [p[0].max(0.0), p[1].max(0.0), p[2].max(0.0), 1.0];
                }
            } else {
                for (dst, &p) in out_row.iter_mut().zip(r0.iter()) {
                    *dst = from_premul_unit(p);
                }
            }
        } else {
            let s1 = fill_slot(yt.i1, &mut ring, &mut cached_sy, &mut row_opaque, &mut src_premul);
            let r0 = &ring[s0 * dst_w..][..dst_w];
            let r1 = &ring[s1 * dst_w..][..dst_w];
            let ty = yt.t;
            if row_opaque[s0] && row_opaque[s1] {
                for x in 0..dst_w {
                    let p0 = r0[x];
                    let p1 = r1[x];
                    out_row[x] = [
                        lerp(p0[0], p1[0], ty).max(0.0),
                        lerp(p0[1], p1[1], ty).max(0.0),
                        lerp(p0[2], p1[2], ty).max(0.0),
                        1.0,
                    ];
                }
            } else {
                for x in 0..dst_w {
                    let p0 = r0[x];
                    let p1 = r1[x];
                    let acc = [
                        lerp(p0[0], p1[0], ty),
                        lerp(p0[1], p1[1], ty),
                        lerp(p0[2], p1[2], ty),
                        lerp(p0[3], p1[3], ty),
                    ];
                    out_row[x] = from_premul_unit(acc);
                }
            }
        }
        emit_row(y, &out_row);
    }
}

/// Runs streaming 2-pass separable box-area resampling in premultiplied linear light using a
/// bounded `min(max_y_span, src_h)`-row ring buffer instead of a full-frame scratch buffer.
fn run_separable_area<F: FnMut(usize, &[LinearRgba])>(
    frame: &FrameBuffer,
    x_taps: &[AreaTap],
    x_weights: &[(usize, f32)],
    y_taps: &[AreaTap],
    y_weights: &[(usize, f32)],
    mut emit_row: F,
) {
    let src_w = frame.width as usize;
    let src_h = frame.height as usize;
    let dst_w = x_taps.len();
    if dst_w == 0 || y_taps.is_empty() || src_w == 0 || src_h == 0 {
        return;
    }

    let max_span = y_taps
        .iter()
        .map(|t| t.count)
        .max()
        .unwrap_or(1)
        .clamp(1, src_h);
    let mut ring = vec![[0.0_f32; 4]; max_span * dst_w];
    let mut cached_sy = vec![usize::MAX; max_span];
    let mut row_opaque = vec![false; max_span];
    let mut src_premul = vec![[0.0_f32; 4]; src_w];
    let mut acc_row = vec![[0.0_f32; 4]; dst_w];
    let mut out_row = vec![[0.0_f32; 4]; dst_w];

    for (y, tap) in y_taps.iter().enumerate() {
        let mut all_opaque = tap.count > 0;
        let wy_slice = &y_weights[tap.w_offset..tap.w_offset + tap.count];
        for &(sy, _) in wy_slice {
            let slot = sy % max_span;
            if cached_sy[slot] != sy {
                let src_row = &frame.pixels[sy * src_w..(sy + 1) * src_w];
                let opaque = fill_premul_row_detect(src_row, &mut src_premul);
                row_opaque[slot] = opaque;
                cached_sy[slot] = sy;
                let tmp_row = &mut ring[slot * dst_w..(slot + 1) * dst_w];
                for (dst, xtap) in tmp_row.iter_mut().zip(x_taps.iter()) {
                    let mut acc = [0.0_f32; 4];
                    if xtap.count == 0 {
                        acc = src_premul[xtap.start];
                    } else {
                        for &(ix, w) in &x_weights[xtap.w_offset..xtap.w_offset + xtap.count] {
                            let p = src_premul[ix];
                            acc[0] += p[0] * w;
                            acc[1] += p[1] * w;
                            acc[2] += p[2] * w;
                            acc[3] += p[3] * w;
                        }
                    }
                    *dst = acc;
                }
            }
            all_opaque &= row_opaque[slot];
        }

        acc_row.fill([0.0_f32; 4]);
        for &(sy, wy) in wy_slice {
            let slot = sy % max_span;
            let src_r = &ring[slot * dst_w..(slot + 1) * dst_w];
            for (dst, p) in acc_row.iter_mut().zip(src_r.iter()) {
                dst[0] += p[0] * wy;
                dst[1] += p[1] * wy;
                dst[2] += p[2] * wy;
                dst[3] += p[3] * wy;
            }
        }
        if all_opaque {
            for (dst, &acc) in out_row.iter_mut().zip(acc_row.iter()) {
                *dst = [acc[0].max(0.0), acc[1].max(0.0), acc[2].max(0.0), 1.0];
            }
        } else {
            for (dst, &acc) in out_row.iter_mut().zip(acc_row.iter()) {
                *dst = from_premul_unit(acc);
            }
        }
        emit_row(y, &out_row);
    }
}

/// Resizes `frame` to `dst_w` x `dst_h` in linear light using the specified `Scaler`.
pub fn scale_frame(
    frame: &FrameBuffer,
    dst_w: u32,
    dst_h: u32,
    scaler: Scaler,
) -> Result<FrameBuffer, CompositorError> {
    if frame.width == 0 || frame.height == 0 {
        return Err(CompositorError::ZeroDimensions);
    }
    let src_expected = (frame.width as usize)
        .checked_mul(frame.height as usize)
        .ok_or(CompositorError::DimensionsExceedLimit {
            width: frame.width,
            height: frame.height,
        })?;
    if frame.pixels.len() < src_expected {
        return Err(CompositorError::PixelCountMismatch {
            expected: src_expected,
            actual: frame.pixels.len(),
        });
    }
    let mut out = FrameBuffer::new(dst_w, dst_h)?;
    let sx_ratio = dst_w as f32 / frame.width as f32;
    let sy_ratio = dst_h as f32 / frame.height as f32;
    let effective = match scaler {
        Scaler::Auto => resolve_auto_scaler(sx_ratio, sy_ratio),
        other => other,
    };

    let src_w = frame.width as usize;
    let src_h = frame.height as usize;
    let dw = dst_w as usize;

    match effective {
        Scaler::Point => {
            if dst_w == frame.width && dst_h == frame.height {
                out.pixels.copy_from_slice(&frame.pixels[..src_expected]);
                return Ok(out);
            }
            let max_x = frame.width as i32 - 1;
            let max_y = frame.height as i32 - 1;
            let x_map: Vec<usize> = (0..dst_w)
                .map(|x| (floorf((x as f32 + 0.5) / sx_ratio) as i32).clamp(0, max_x) as usize)
                .collect();
            for y in 0..dst_h {
                let sy = (floorf((y as f32 + 0.5) / sy_ratio) as i32).clamp(0, max_y) as usize;
                let src_row = &frame.pixels[sy * src_w..(sy + 1) * src_w];
                let dst_row = &mut out.pixels[(y as usize) * dw..((y as usize) + 1) * dw];
                for (dst, &sx) in dst_row.iter_mut().zip(x_map.iter()) {
                    *dst = src_row[sx];
                }
            }
        }
        Scaler::Bilinear => {
            let x_taps = build_taps_2((0..dst_w).map(|x| (x as f32 + 0.5) / sx_ratio), src_w);
            let y_taps = build_taps_2((0..dst_h).map(|y| (y as f32 + 0.5) / sy_ratio), src_h);
            run_separable_bilinear(frame, &x_taps, &y_taps, |y, row| {
                out.pixels[y * dw..(y + 1) * dw].copy_from_slice(row);
            });
        }
        Scaler::Bicubic => {
            let x_taps = build_taps_4_x((0..dst_w).map(|x| (x as f32 + 0.5) / sx_ratio), src_w);
            let y_taps = build_taps_4_y((0..dst_h).map(|y| (y as f32 + 0.5) / sy_ratio), src_h);
            run_separable_4(frame, &x_taps, &y_taps, |y, row| {
                out.pixels[y * dw..(y + 1) * dw].copy_from_slice(row);
            });
        }
        Scaler::Lanczos3 => {
            let x_taps = build_taps_6_x((0..dst_w).map(|x| (x as f32 + 0.5) / sx_ratio), src_w);
            let y_taps = build_taps_6_y((0..dst_h).map(|y| (y as f32 + 0.5) / sy_ratio), src_h);
            run_separable_6(frame, &x_taps, &y_taps, |y, row| {
                out.pixels[y * dw..(y + 1) * dw].copy_from_slice(row);
            });
        }
        Scaler::Area => {
            let (x_taps, x_weights) =
                build_area_taps((0..dst_w).map(|x| (x as f32 + 0.5) / sx_ratio), src_w, sx_ratio);
            let (y_taps, y_weights) =
                build_area_taps((0..dst_h).map(|y| (y as f32 + 0.5) / sy_ratio), src_h, sy_ratio);
            run_separable_area(frame, &x_taps, &x_weights, &y_taps, &y_weights, |y, row| {
                out.pixels[y * dw..(y + 1) * dw].copy_from_slice(row);
            });
        }
        Scaler::Auto => unreachable!(),
    }
    Ok(out)
}

/// All 9 compositor blend modes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BlendMode {
    #[default]
    Normal,
    Additive,
    Subtract,
    Screen,
    Multiply,
    Lighten,
    Darken,
    LinearBurn,
    Overlay,
}

/// Color space used when mixing source opacity against the destination canvas.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MixColorSpace {
    #[default]
    Linear,
    Srgb,
}

#[inline]
fn blend_channel(s: f32, d: f32, mode: BlendMode) -> f32 {
    match mode {
        BlendMode::Normal => s,
        BlendMode::Additive => s + d,
        BlendMode::Subtract => (d - s).max(0.0),
        BlendMode::Screen => s + d - s * d,
        BlendMode::Multiply => s * d,
        BlendMode::Lighten => s.max(d),
        BlendMode::Darken => s.min(d),
        BlendMode::LinearBurn => (s + d - 1.0).max(0.0),
        BlendMode::Overlay => {
            if d < 0.5 {
                2.0 * s * d
            } else {
                1.0 - 2.0 * (1.0 - s) * (1.0 - d)
            }
        }
    }
}

/// Blends straight RGBA `src` onto straight RGBA `dst` using Porter-Duff alpha
/// and the chosen `BlendMode`, `opacity`, and `MixColorSpace`.
#[inline]
pub fn blend_pixel(
    dst: LinearRgba,
    src: LinearRgba,
    mode: BlendMode,
    opacity: f32,
    mix_space: MixColorSpace,
) -> LinearRgba {
    let sa = clamp01(src[3] * clamp01(opacity));
    if sa <= 1e-6 {
        return dst;
    }
    let da = clamp01(dst[3]);

    if mix_space == MixColorSpace::Linear && mode == BlendMode::Normal {
        if sa >= 1.0 {
            return [src[0].max(0.0), src[1].max(0.0), src[2].max(0.0), 1.0];
        }
        let inv_sa = 1.0 - sa;
        if da >= 1.0 {
            return [
                (sa * src[0] + inv_sa * dst[0]).max(0.0),
                (sa * src[1] + inv_sa * dst[1]).max(0.0),
                (sa * src[2] + inv_sa * dst[2]).max(0.0),
                1.0,
            ];
        }
        let w_dst = da * inv_sa;
        let out_a = sa + w_dst;
        let inv_out_a = 1.0 / out_a;
        return [
            ((sa * src[0] + w_dst * dst[0]) * inv_out_a).max(0.0),
            ((sa * src[1] + w_dst * dst[1]) * inv_out_a).max(0.0),
            ((sa * src[2] + w_dst * dst[2]) * inv_out_a).max(0.0),
            out_a,
        ];
    }

    let (sr, dr) = match mix_space {
        MixColorSpace::Linear => ([src[0], src[1], src[2]], [dst[0], dst[1], dst[2]]),
        MixColorSpace::Srgb => (
            [
                linear_to_srgb(src[0]),
                linear_to_srgb(src[1]),
                linear_to_srgb(src[2]),
            ],
            [
                linear_to_srgb(dst[0]),
                linear_to_srgb(dst[1]),
                linear_to_srgb(dst[2]),
            ],
        ),
    };

    let inv_sa = 1.0 - sa;
    let w_dst = da * inv_sa;
    let out_a = sa + w_dst;
    if out_a <= 1e-6 {
        return [0.0, 0.0, 0.0, 0.0];
    }
    let inv_out_a = 1.0 / out_a;
    let w_src = sa * (1.0 - da);
    let w_both = sa * da;

    let b0 = blend_channel(sr[0], dr[0], mode);
    let b1 = blend_channel(sr[1], dr[1], mode);
    let b2 = blend_channel(sr[2], dr[2], mode);
    let s0 = (w_src * sr[0] + w_dst * dr[0] + w_both * b0) * inv_out_a;
    let s1 = (w_src * sr[1] + w_dst * dr[1] + w_both * b1) * inv_out_a;
    let s2 = (w_src * sr[2] + w_dst * dr[2] + w_both * b2) * inv_out_a;

    match mix_space {
        MixColorSpace::Linear => [s0.max(0.0), s1.max(0.0), s2.max(0.0), out_a],
        MixColorSpace::Srgb => [
            srgb_to_linear(s0),
            srgb_to_linear(s1),
            srgb_to_linear(s2),
            out_a,
        ],
    }
}

#[inline(always)]
fn blend_row_linear_normal(dst_row: &mut [LinearRgba], src_row: &[LinearRgba], eff_op: f32) {
    if eff_op >= 1.0 {
        for (dst, &src) in dst_row.iter_mut().zip(src_row.iter()) {
            let sa = clamp01(src[3]);
            if sa <= 1e-6 {
                continue;
            }
            if sa >= 1.0 {
                *dst = [src[0].max(0.0), src[1].max(0.0), src[2].max(0.0), 1.0];
                continue;
            }
            let d = *dst;
            let da = clamp01(d[3]);
            let inv_sa = 1.0 - sa;
            if da >= 1.0 {
                *dst = [
                    (sa * src[0] + inv_sa * d[0]).max(0.0),
                    (sa * src[1] + inv_sa * d[1]).max(0.0),
                    (sa * src[2] + inv_sa * d[2]).max(0.0),
                    1.0,
                ];
            } else {
                let w_dst = da * inv_sa;
                let out_a = sa + w_dst;
                let inv_out_a = 1.0 / out_a;
                *dst = [
                    ((sa * src[0] + w_dst * d[0]) * inv_out_a).max(0.0),
                    ((sa * src[1] + w_dst * d[1]) * inv_out_a).max(0.0),
                    ((sa * src[2] + w_dst * d[2]) * inv_out_a).max(0.0),
                    out_a,
                ];
            }
        }
    } else {
        for (dst, &src) in dst_row.iter_mut().zip(src_row.iter()) {
            let sa = clamp01(src[3] * eff_op);
            if sa <= 1e-6 {
                continue;
            }
            if sa >= 1.0 {
                *dst = [src[0].max(0.0), src[1].max(0.0), src[2].max(0.0), 1.0];
                continue;
            }
            let d = *dst;
            let da = clamp01(d[3]);
            let inv_sa = 1.0 - sa;
            if da >= 1.0 {
                *dst = [
                    (sa * src[0] + inv_sa * d[0]).max(0.0),
                    (sa * src[1] + inv_sa * d[1]).max(0.0),
                    (sa * src[2] + inv_sa * d[2]).max(0.0),
                    1.0,
                ];
            } else {
                let w_dst = da * inv_sa;
                let out_a = sa + w_dst;
                let inv_out_a = 1.0 / out_a;
                *dst = [
                    ((sa * src[0] + w_dst * d[0]) * inv_out_a).max(0.0),
                    ((sa * src[1] + w_dst * d[1]) * inv_out_a).max(0.0),
                    ((sa * src[2] + w_dst * d[2]) * inv_out_a).max(0.0),
                    out_a,
                ];
            }
        }
    }
}

#[inline(always)]
fn blend_row_linear_op<F: Fn(f32, f32) -> f32>(
    dst_row: &mut [LinearRgba],
    src_row: &[LinearRgba],
    eff_op: f32,
    op: F,
) {
    for (dst, &src) in dst_row.iter_mut().zip(src_row.iter()) {
        let sa = clamp01(src[3] * eff_op);
        if sa <= 1e-6 {
            continue;
        }
        let d = *dst;
        let da = clamp01(d[3]);
        let inv_sa = 1.0 - sa;
        let w_dst = da * inv_sa;
        let out_a = sa + w_dst;
        if out_a <= 1e-6 {
            *dst = [0.0; 4];
            continue;
        }
        let inv_out_a = 1.0 / out_a;
        let w_src = sa * (1.0 - da);
        let w_both = sa * da;
        *dst = [
            ((w_src * src[0] + w_dst * d[0] + w_both * op(src[0], d[0])) * inv_out_a).max(0.0),
            ((w_src * src[1] + w_dst * d[1] + w_both * op(src[1], d[1])) * inv_out_a).max(0.0),
            ((w_src * src[2] + w_dst * d[2] + w_both * op(src[2], d[2])) * inv_out_a).max(0.0),
            out_a,
        ];
    }
}

#[inline(always)]
fn blend_row_srgb_op<F: Fn(f32, f32) -> f32>(
    dst_row: &mut [LinearRgba],
    src_row: &[LinearRgba],
    eff_op: f32,
    op: F,
) {
    for (dst, &src) in dst_row.iter_mut().zip(src_row.iter()) {
        let sa = clamp01(src[3] * eff_op);
        if sa <= 1e-6 {
            continue;
        }
        let d = *dst;
        let da = clamp01(d[3]);
        let inv_sa = 1.0 - sa;
        let w_dst = da * inv_sa;
        let out_a = sa + w_dst;
        if out_a <= 1e-6 {
            *dst = [0.0; 4];
            continue;
        }
        let sr0 = linear_to_srgb(src[0]);
        let sr1 = linear_to_srgb(src[1]);
        let sr2 = linear_to_srgb(src[2]);
        let dr0 = linear_to_srgb(d[0]);
        let dr1 = linear_to_srgb(d[1]);
        let dr2 = linear_to_srgb(d[2]);
        let inv_out_a = 1.0 / out_a;
        let w_src = sa * (1.0 - da);
        let w_both = sa * da;
        *dst = [
            srgb_to_linear((w_src * sr0 + w_dst * dr0 + w_both * op(sr0, dr0)) * inv_out_a),
            srgb_to_linear((w_src * sr1 + w_dst * dr1 + w_both * op(sr1, dr1)) * inv_out_a),
            srgb_to_linear((w_src * sr2 + w_dst * dr2 + w_both * op(sr2, dr2)) * inv_out_a),
            out_a,
        ];
    }
}

/// Hoisted row blender: dispatches `mix_space` and `mode` once per scanline instead of per pixel.
fn blend_row(
    dst_row: &mut [LinearRgba],
    src_row: &[LinearRgba],
    mode: BlendMode,
    eff_op: f32,
    mix_space: MixColorSpace,
) {
    match mix_space {
        MixColorSpace::Linear => match mode {
            BlendMode::Normal => blend_row_linear_normal(dst_row, src_row, eff_op),
            BlendMode::Additive => blend_row_linear_op(dst_row, src_row, eff_op, |s, d| s + d),
            BlendMode::Subtract => {
                blend_row_linear_op(dst_row, src_row, eff_op, |s, d| (d - s).max(0.0))
            }
            BlendMode::Screen => {
                blend_row_linear_op(dst_row, src_row, eff_op, |s, d| s + d - s * d)
            }
            BlendMode::Multiply => blend_row_linear_op(dst_row, src_row, eff_op, |s, d| s * d),
            BlendMode::Lighten => blend_row_linear_op(dst_row, src_row, eff_op, f32::max),
            BlendMode::Darken => blend_row_linear_op(dst_row, src_row, eff_op, f32::min),
            BlendMode::LinearBurn => {
                blend_row_linear_op(dst_row, src_row, eff_op, |s, d| (s + d - 1.0).max(0.0))
            }
            BlendMode::Overlay => blend_row_linear_op(dst_row, src_row, eff_op, |s, d| {
                if d < 0.5 {
                    2.0 * s * d
                } else {
                    1.0 - 2.0 * (1.0 - s) * (1.0 - d)
                }
            }),
        },
        MixColorSpace::Srgb => match mode {
            BlendMode::Normal => blend_row_srgb_op(dst_row, src_row, eff_op, |s, _| s),
            BlendMode::Additive => blend_row_srgb_op(dst_row, src_row, eff_op, |s, d| s + d),
            BlendMode::Subtract => {
                blend_row_srgb_op(dst_row, src_row, eff_op, |s, d| (d - s).max(0.0))
            }
            BlendMode::Screen => blend_row_srgb_op(dst_row, src_row, eff_op, |s, d| s + d - s * d),
            BlendMode::Multiply => blend_row_srgb_op(dst_row, src_row, eff_op, |s, d| s * d),
            BlendMode::Lighten => blend_row_srgb_op(dst_row, src_row, eff_op, f32::max),
            BlendMode::Darken => blend_row_srgb_op(dst_row, src_row, eff_op, f32::min),
            BlendMode::LinearBurn => {
                blend_row_srgb_op(dst_row, src_row, eff_op, |s, d| (s + d - 1.0).max(0.0))
            }
            BlendMode::Overlay => blend_row_srgb_op(dst_row, src_row, eff_op, |s, d| {
                if d < 0.5 {
                    2.0 * s * d
                } else {
                    1.0 - 2.0 * (1.0 - s) * (1.0 - d)
                }
            }),
        },
    }
}

/// Intersects a 1D interval `[x_lo, x_hi]` with the linear constraint `lo <= a + x * step <= hi`.
#[inline(always)]
fn clip_linear_interval(x_lo: &mut f32, x_hi: &mut f32, a: f32, step: f32, lo: f32, hi: f32) -> bool {
    if absf(step) < 1e-12 {
        return a >= lo && a < hi;
    }
    let inv = 1.0 / step;
    let t0 = (lo - a) * inv;
    let t1 = (hi - a) * inv;
    let (mn, mx) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
    *x_lo = x_lo.max(mn);
    *x_hi = x_hi.min(mx);
    *x_lo <= *x_hi
}

/// Computes the exact contiguous visible pixel range `[v0, v1)` for one axis of an axis-aligned layer.
#[inline]
fn visible_axis_range(
    min_i: u32,
    max_i: u32,
    pos: f32,
    anchor_px: f32,
    clip_to_box: bool,
    box_len: f32,
    inner_off: f32,
    abs_inv_scale: f32,
    cropped_len: f32,
) -> (usize, usize) {
    let mut lo = min_i as f32;
    let mut hi = (max_i.saturating_sub(1)) as f32;
    let b0 = 0.5 - pos + anchor_px;
    if clip_to_box {
        lo = lo.max(-b0);
        hi = hi.min(box_len - b0);
    }
    let scale = 1.0 / abs_inv_scale;
    lo = lo.max(inner_off - b0);
    hi = hi.min(inner_off + cropped_len * scale - b0);
    if lo > hi + 2.0 || !lo.is_finite() || !hi.is_finite() {
        return (0, 0);
    }
    let lo_c = lo.clamp(min_i as f32, max_i as f32);
    let hi_c = hi.clamp(min_i as f32, max_i as f32);
    let mut x0 = (floorf(lo_c) as i32).saturating_sub(1).max(min_i as i32) as u32;
    let mut x1 = (floorf(hi_c) as i32).saturating_add(2).min(max_i as i32) as u32;
    let pred = |x: u32| -> bool {
        let bx = (x as f32 + 0.5 - pos) + anchor_px;
        if clip_to_box && (bx < 0.0 || bx >= box_len) {
            return false;
        }
        let lx = (bx - inner_off) * abs_inv_scale;
        lx >= 0.0 && lx < cropped_len
    };
    while x0 < x1 && !pred(x0) {
        x0 += 1;
    }
    while x1 > x0 && !pred(x1 - 1) {
        x1 -= 1;
    }
    (x0 as usize, x1 as usize)
}

/// Input descriptor for rendering a single layer into a canvas.
#[derive(Clone, Copy, Debug)]
pub struct CompositorLayer<'a> {
    pub frame: &'a FrameBuffer,
    pub transform: Transform2D,
    pub blend_mode: BlendMode,
    pub opacity: f32,
    pub mix_space: MixColorSpace,
    pub scaler: Scaler,
    pub visible: bool,
}

/// Linear-light FP32 compositor.
#[derive(Clone, Debug, Default)]
pub struct Compositor {
    pub background: LinearRgba,
}

impl Compositor {
    pub const fn new(background: LinearRgba) -> Self {
        Self { background }
    }

    /// Renders `layers` in bottom-to-top painter's order onto a fresh `(width, height)` canvas.
    pub fn composite(
        &self,
        width: u32,
        height: u32,
        layers: &[CompositorLayer<'_>],
    ) -> Result<FrameBuffer, CompositorError> {
        let mut canvas = FrameBuffer::filled(width, height, self.background)?;
        for layer in layers {
            if !layer.visible || layer.opacity <= 0.0 {
                continue;
            }
            self.draw_layer(&mut canvas, layer);
        }
        Ok(canvas)
    }

    /// Composites a single transformed layer directly onto `canvas`.
    pub fn draw_layer(&self, canvas: &mut FrameBuffer, layer: &CompositorLayer<'_>) {
        if !layer.visible {
            return;
        }
        let eff_op = clamp01(layer.opacity);
        if eff_op <= 0.0 {
            return;
        }
        if canvas.width == 0
            || canvas.height == 0
            || layer.frame.width == 0
            || layer.frame.height == 0
            || canvas.pixels.len() < (canvas.width as usize).saturating_mul(canvas.height as usize)
            || layer.frame.pixels.len()
                < (layer.frame.width as usize).saturating_mul(layer.frame.height as usize)
        {
            return;
        }

        let res = layer
            .transform
            .resolve(layer.frame.width as f32, layer.frame.height as f32);
        if res.cropped_size[0] <= 0.0 || res.cropped_size[1] <= 0.0 {
            return;
        }
        if !res.effective_scale[0].is_finite()
            || !res.effective_scale[1].is_finite()
            || absf(res.effective_scale[0]) < 1e-6
            || absf(res.effective_scale[1]) < 1e-6
        {
            return;
        }
        if !res.aabb.x.is_finite()
            || !res.aabb.y.is_finite()
            || !res.aabb.w.is_finite()
            || !res.aabb.h.is_finite()
        {
            return;
        }

        let min_x = floorf(res.aabb.x).max(0.0).min(canvas.width as f32) as u32;
        let min_y = floorf(res.aabb.y).max(0.0).min(canvas.height as f32) as u32;
        let max_x = floorf(res.aabb.right() + 1.0)
            .max(0.0)
            .min(canvas.width as f32) as u32;
        let max_y = floorf(res.aabb.bottom() + 1.0)
            .max(0.0)
            .min(canvas.height as f32) as u32;
        if min_x >= max_x || min_y >= max_y {
            return;
        }

        let anc = layer.transform.anchor.normalized();
        let ax = anc[0] * res.box_size[0];
        let ay = anc[1] * res.box_size[1];
        let rad = layer.transform.rot_deg * (PI / 180.0);
        let c = cosf(rad);
        let s = sinf(rad);

        let crop_l = layer.transform.crop.left.max(0.0);
        let crop_t = layer.transform.crop.top.max(0.0);
        let cw = res.cropped_size[0];
        let ch = res.cropped_size[1];
        let inv_sx = 1.0 / res.effective_scale[0];
        let inv_sy = 1.0 / res.effective_scale[1];
        let abs_inv_sx = absf(inv_sx);
        let abs_inv_sy = absf(inv_sy);
        let canvas_w = canvas.width as usize;
        let effective = match layer.scaler {
            Scaler::Auto => resolve_auto_scaler(res.effective_scale[0], res.effective_scale[1]),
            other => other,
        };
        let blend_mode = layer.blend_mode;
        let mix_space = layer.mix_space;

        // Fast 2-pass separable axis-aligned path (rotation == 0 mod 360°):
        // computes O(1) visible spans and streaming L2-resident 1D taps + hoisted row blenders.
        if absf(s) < 1e-6 && absf(c - 1.0) < 1e-6 {
            let (vis_x0, vis_x1) = visible_axis_range(
                min_x,
                max_x,
                layer.transform.pos[0],
                ax,
                res.clip_to_box,
                res.box_size[0],
                res.inner_offset[0],
                abs_inv_sx,
                cw,
            );
            let (vis_y0, vis_y1) = visible_axis_range(
                min_y,
                max_y,
                layer.transform.pos[1],
                ay,
                res.clip_to_box,
                res.box_size[1],
                res.inner_offset[1],
                abs_inv_sy,
                ch,
            );
            if vis_x0 >= vis_x1 || vis_y0 >= vis_y1 {
                return;
            }

            let src_w = layer.frame.width as usize;
            let src_h = layer.frame.height as usize;
            let vis_w = vis_x1 - vis_x0;
            let pos_x = layer.transform.pos[0];
            let pos_y = layer.transform.pos[1];
            let inner_x = res.inner_offset[0];
            let inner_y = res.inner_offset[1];
            let flip_h = layer.transform.flip_h;
            let flip_v = layer.transform.flip_v;

            let x_coord = |x: usize| -> f32 {
                let bx = (x as f32 + 0.5 - pos_x) + ax;
                let lx = (bx - inner_x) * abs_inv_sx;
                let u = if flip_h { cw - lx } else { lx };
                crop_l + u
            };
            let y_coord = |y: usize| -> f32 {
                let by = (y as f32 + 0.5 - pos_y) + ay;
                let ly = (by - inner_y) * abs_inv_sy;
                let v = if flip_v { ch - ly } else { ly };
                crop_t + v
            };

            match effective {
                Scaler::Point => {
                    let max_sx = layer.frame.width as i32 - 1;
                    let max_sy = layer.frame.height as i32 - 1;
                    // Contiguous 1:1 horizontal slice fast path (zero gather, zero x_map alloc).
                    let sx_first = (floorf(x_coord(vis_x0)) as i32).clamp(0, max_sx) as usize;
                    let is_unit_x = !flip_h
                        && absf(abs_inv_sx - 1.0) < 1e-6
                        && sx_first + vis_w <= src_w
                        && (floorf(x_coord(vis_x1 - 1)) as i32).clamp(0, max_sx) as usize
                            == sx_first + vis_w - 1;
                    if is_unit_x {
                        for yi in 0..(vis_y1 - vis_y0) {
                            let sy = (floorf(y_coord(vis_y0 + yi)) as i32).clamp(0, max_sy) as usize;
                            let src_slice =
                                &layer.frame.pixels[sy * src_w + sx_first..sy * src_w + sx_first + vis_w];
                            let dst_off = (vis_y0 + yi) * canvas_w + vis_x0;
                            let dst_row = &mut canvas.pixels[dst_off..dst_off + vis_w];
                            blend_row(dst_row, src_slice, blend_mode, eff_op, mix_space);
                        }
                    } else {
                        let x_map: Vec<usize> = (vis_x0..vis_x1)
                            .map(|x| (floorf(x_coord(x)) as i32).clamp(0, max_sx) as usize)
                            .collect();
                        let mut sample_row = vec![[0.0_f32; 4]; vis_w];
                        for yi in 0..(vis_y1 - vis_y0) {
                            let sy = (floorf(y_coord(vis_y0 + yi)) as i32).clamp(0, max_sy) as usize;
                            let src_row = &layer.frame.pixels[sy * src_w..(sy + 1) * src_w];
                            for (dst, &sx) in sample_row.iter_mut().zip(x_map.iter()) {
                                *dst = src_row[sx];
                            }
                            let dst_off = (vis_y0 + yi) * canvas_w + vis_x0;
                            let dst_row = &mut canvas.pixels[dst_off..dst_off + vis_w];
                            blend_row(dst_row, &sample_row, blend_mode, eff_op, mix_space);
                        }
                    }
                }
                Scaler::Bilinear => {
                    let x_taps = build_taps_2((vis_x0..vis_x1).map(x_coord), src_w);
                    let y_taps = build_taps_2((vis_y0..vis_y1).map(y_coord), src_h);
                    run_separable_bilinear(layer.frame, &x_taps, &y_taps, |yi, row| {
                        let dst_off = (vis_y0 + yi) * canvas_w + vis_x0;
                        let dst_row = &mut canvas.pixels[dst_off..dst_off + vis_w];
                        blend_row(dst_row, row, blend_mode, eff_op, mix_space);
                    });
                }
                Scaler::Bicubic => {
                    let x_taps = build_taps_4_x((vis_x0..vis_x1).map(x_coord), src_w);
                    let y_taps = build_taps_4_y((vis_y0..vis_y1).map(y_coord), src_h);
                    run_separable_4(layer.frame, &x_taps, &y_taps, |yi, row| {
                        let dst_off = (vis_y0 + yi) * canvas_w + vis_x0;
                        let dst_row = &mut canvas.pixels[dst_off..dst_off + vis_w];
                        blend_row(dst_row, row, blend_mode, eff_op, mix_space);
                    });
                }
                Scaler::Lanczos3 => {
                    let x_taps = build_taps_6_x((vis_x0..vis_x1).map(x_coord), src_w);
                    let y_taps = build_taps_6_y((vis_y0..vis_y1).map(y_coord), src_h);
                    run_separable_6(layer.frame, &x_taps, &y_taps, |yi, row| {
                        let dst_off = (vis_y0 + yi) * canvas_w + vis_x0;
                        let dst_row = &mut canvas.pixels[dst_off..dst_off + vis_w];
                        blend_row(dst_row, row, blend_mode, eff_op, mix_space);
                    });
                }
                Scaler::Area => {
                    let (x_taps, x_weights) = build_area_taps(
                        (vis_x0..vis_x1).map(x_coord),
                        src_w,
                        res.effective_scale[0],
                    );
                    let (y_taps, y_weights) = build_area_taps(
                        (vis_y0..vis_y1).map(y_coord),
                        src_h,
                        res.effective_scale[1],
                    );
                    run_separable_area(
                        layer.frame,
                        &x_taps,
                        &x_weights,
                        &y_taps,
                        &y_weights,
                        |yi, row| {
                            let dst_off = (vis_y0 + yi) * canvas_w + vis_x0;
                            let dst_row = &mut canvas.pixels[dst_off..dst_off + vis_w];
                            blend_row(dst_row, row, blend_mode, eff_op, mix_space);
                        },
                    );
                }
                Scaler::Auto => unreachable!(),
            }
            return;
        }

        // Rotated / arbitrary affine path: analytically clip each scanline against the layer's
        // rotated box & crop half-planes, step source UV affinely with zero inner branches,
        // dispatch the scaler once per span, and blend with the hoisted row blender.
        let inner_x = res.inner_offset[0];
        let inner_y = res.inner_offset[1];
        let abs_sx = absf(res.effective_scale[0]);
        let abs_sy = absf(res.effective_scale[1]);
        let (bx_lo, bx_hi) = if res.clip_to_box {
            (inner_x.max(0.0), (inner_x + cw * abs_sx).min(res.box_size[0]))
        } else {
            (inner_x, inner_x + cw * abs_sx)
        };
        let (by_lo, by_hi) = if res.clip_to_box {
            (inner_y.max(0.0), (inner_y + ch * abs_sy).min(res.box_size[1]))
        } else {
            (inner_y, inner_y + ch * abs_sy)
        };
        if bx_lo >= bx_hi || by_lo >= by_hi {
            return;
        }

        let dsrc_x_dx = if layer.transform.flip_h {
            -c * abs_inv_sx
        } else {
            c * abs_inv_sx
        };
        let dsrc_y_dx = if layer.transform.flip_v {
            s * abs_inv_sy
        } else {
            -s * abs_inv_sy
        };

        let mut sample_row = vec![[0.0_f32; 4]; (max_x - min_x) as usize];
        let pos_x = layer.transform.pos[0];
        let pos_y = layer.transform.pos[1];
        let flip_h = layer.transform.flip_h;
        let flip_v = layer.transform.flip_v;

        for y in min_y..max_y {
            let py = y as f32 + 0.5 - pos_y;
            let bx0 = (0.5 - pos_x) * c + py * s + ax;
            let by0 = -(0.5 - pos_x) * s + py * c + ay;

            let mut xf_lo = min_x as f32;
            let mut xf_hi = (max_x - 1) as f32;
            if !clip_linear_interval(&mut xf_lo, &mut xf_hi, bx0, c, bx_lo, bx_hi) {
                continue;
            }
            if !clip_linear_interval(&mut xf_lo, &mut xf_hi, by0, -s, by_lo, by_hi) {
                continue;
            }

            let lo_c = xf_lo.clamp(min_x as f32, max_x as f32);
            let hi_c = xf_hi.clamp(min_x as f32, max_x as f32);
            let mut xs = (floorf(lo_c) as i32).saturating_sub(1).max(min_x as i32) as u32;
            let mut xe = (floorf(hi_c) as i32).saturating_add(2).min(max_x as i32) as u32;

            // Trim at most 1-2 boundary pixels using the exact predicate for bit-identical coverage.
            let inside = |x: u32| -> bool {
                let px = x as f32 + 0.5 - pos_x;
                let bx = px * c + py * s + ax;
                let by = -px * s + py * c + ay;
                if res.clip_to_box
                    && (bx < 0.0 || bx >= res.box_size[0] || by < 0.0 || by >= res.box_size[1])
                {
                    return false;
                }
                let lx = (bx - inner_x) * abs_inv_sx;
                let ly = (by - inner_y) * abs_inv_sy;
                lx >= 0.0 && lx < cw && ly >= 0.0 && ly < ch
            };
            while xs < xe && !inside(xs) {
                xs += 1;
            }
            while xe > xs && !inside(xe - 1) {
                xe -= 1;
            }
            if xs >= xe {
                continue;
            }

            let span = (xe - xs) as usize;
            let px_start = xs as f32 + 0.5 - pos_x;
            let lx0 = ((px_start * c + py * s + ax) - inner_x) * abs_inv_sx;
            let ly0 = ((-px_start * s + py * c + ay) - inner_y) * abs_inv_sy;
            let src_x0 = crop_l + if flip_h { cw - lx0 } else { lx0 };
            let src_y0 = crop_t + if flip_v { ch - ly0 } else { ly0 };

            let samples = &mut sample_row[..span];
            match effective {
                Scaler::Point => {
                    for (k, dst) in samples.iter_mut().enumerate() {
                        let kf = k as f32;
                        let sx = src_x0 + kf * dsrc_x_dx;
                        let sy = src_y0 + kf * dsrc_y_dx;
                        *dst = layer.frame.sample_clamped(floorf(sx) as i32, floorf(sy) as i32);
                    }
                }
                Scaler::Bilinear => {
                    for (k, dst) in samples.iter_mut().enumerate() {
                        let kf = k as f32;
                        *dst = sample_bilinear_fast(
                            layer.frame,
                            src_x0 + kf * dsrc_x_dx,
                            src_y0 + kf * dsrc_y_dx,
                        );
                    }
                }
                Scaler::Bicubic => {
                    for (k, dst) in samples.iter_mut().enumerate() {
                        let kf = k as f32;
                        *dst = sample_bicubic_fast(
                            layer.frame,
                            src_x0 + kf * dsrc_x_dx,
                            src_y0 + kf * dsrc_y_dx,
                        );
                    }
                }
                Scaler::Lanczos3 => {
                    for (k, dst) in samples.iter_mut().enumerate() {
                        let kf = k as f32;
                        *dst = sample_lanczos3_fast(
                            layer.frame,
                            src_x0 + kf * dsrc_x_dx,
                            src_y0 + kf * dsrc_y_dx,
                        );
                    }
                }
                Scaler::Area => {
                    let esx = res.effective_scale[0];
                    let esy = res.effective_scale[1];
                    for (k, dst) in samples.iter_mut().enumerate() {
                        let kf = k as f32;
                        *dst = sample_area_fast(
                            layer.frame,
                            src_x0 + kf * dsrc_x_dx,
                            src_y0 + kf * dsrc_y_dx,
                            esx,
                            esy,
                        );
                    }
                }
                Scaler::Auto => unreachable!(),
            }

            let dst_off = (y as usize) * canvas_w + (xs as usize);
            let dst_row = &mut canvas.pixels[dst_off..dst_off + span];
            blend_row(dst_row, samples, blend_mode, eff_op, mix_space);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_sample_separable_kernel(
        frame: &FrameBuffer,
        sx: f32,
        sy: f32,
        radius: i32,
        kernel: fn(f32) -> f32,
    ) -> LinearRgba {
        let fx = sx - 0.5;
        let fy = sy - 0.5;
        let cx = floorf(fx) as i32;
        let cy = floorf(fy) as i32;
        let tx = fx - cx as f32;
        let ty = fy - cy as f32;
        let mut acc = [0.0_f32; 4];
        let mut wsum = 0.0_f32;
        for dy in (1 - radius)..=radius {
            let wy = kernel(dy as f32 - ty);
            if absf(wy) < 1e-7 {
                continue;
            }
            for dx in (1 - radius)..=radius {
                let wx = kernel(dx as f32 - tx);
                let w = wx * wy;
                if absf(w) < 1e-7 {
                    continue;
                }
                let p = to_premul(frame.sample_clamped(cx + dx, cy + dy));
                for c in 0..4 {
                    acc[c] += p[c] * w;
                }
                wsum += w;
            }
        }
        from_premul(acc, wsum)
    }

    #[test]
    fn hoisted_sample_separable_kernel_parity() {
        let mut fb = FrameBuffer::new(11, 9).unwrap();
        for y in 0..9_u32 {
            for x in 0..11_u32 {
                fb.set_pixel(
                    x,
                    y,
                    [
                        x as f32 / 10.0,
                        y as f32 / 8.0,
                        ((x * 7 + y * 13) % 19) as f32 / 18.0,
                        0.3 + 0.7 * ((x + y) % 5) as f32 / 4.0,
                    ],
                );
            }
        }
        let mut max_err = 0.0_f32;
        for sy_i in 0..20 {
            for sx_i in 0..20 {
                let sx = sx_i as f32 * 0.55;
                let sy = sy_i as f32 * 0.45;
                for (radius, kernel) in [
                    (2_i32, bicubic_catmull_rom as fn(f32) -> f32),
                    (3_i32, lanczos3_weight as fn(f32) -> f32),
                ] {
                    let got = sample_separable_kernel(&fb, sx, sy, radius, kernel);
                    let want = ref_sample_separable_kernel(&fb, sx, sy, radius, kernel);
                    for c in 0..4 {
                        max_err = max_err.max(absf(got[c] - want[c]));
                    }
                }
            }
        }
        assert!(max_err <= 1e-6, "hoisted kernel max_err={max_err}");
    }
}
