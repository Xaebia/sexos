//! Linear-light FP32 compositor, 2D transforms, snapping guides, 6 scalers, and 9 blend modes.

use alloc::vec;
use alloc::vec::Vec;
use core::f32::consts::PI;

use crate::math::{
    absf, bicubic_catmull_rom, clamp01, cosf, floorf, lanczos3_weight, lerp, linear_to_srgb,
    linear_to_srgb_u8, sinf, srgb_to_linear, srgb_u8_to_linear, INV_255,
};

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
        let cx = x.clamp(0, self.width as i32 - 1) as u32;
        let cy = y.clamp(0, self.height as i32 - 1) as u32;
        self.pixels[(cy as usize) * (self.width as usize) + (cx as usize)]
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
        let crop_l = self.crop.left.max(0.0);
        let crop_t = self.crop.top.max(0.0);
        let cw = (src_w - crop_l - self.crop.right.max(0.0)).max(0.0);
        let ch = (src_h - crop_t - self.crop.bottom.max(0.0)).max(0.0);

        if cw <= 0.0 || ch <= 0.0 {
            return ResolvedTransform {
                cropped_size: [0.0, 0.0],
                effective_scale: [0.0, 0.0],
                box_size: [0.0, 0.0],
                inner_offset: [0.0, 0.0],
                drawn_size: [0.0, 0.0],
                clip_to_box: false,
                aabb: Rect2D::new(self.pos[0], self.pos[1], 0.0, 0.0),
            };
        }

        let bw = self.bounds[0].max(1.0);
        let bh = self.bounds[1].max(1.0);

        let (eff_sx, eff_sy, box_w, box_h, clip_to_box) = match self.bounds_mode {
            BoundsMode::None => (
                self.scale[0],
                self.scale[1],
                cw * absf(self.scale[0]),
                ch * absf(self.scale[1]),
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
    let mut x_targets: Vec<(f32, SnapGuideKind)> = Vec::new();
    let mut y_targets: Vec<(f32, SnapGuideKind)> = Vec::new();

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
        Scaler::Bilinear => {
            let fx = sx - 0.5;
            let fy = sy - 0.5;
            let x0 = floorf(fx) as i32;
            let y0 = floorf(fy) as i32;
            let tx = fx - x0 as f32;
            let ty = fy - y0 as f32;

            let p00 = to_premul(frame.sample_clamped(x0, y0));
            let p10 = to_premul(frame.sample_clamped(x0 + 1, y0));
            let p01 = to_premul(frame.sample_clamped(x0, y0 + 1));
            let p11 = to_premul(frame.sample_clamped(x0 + 1, y0 + 1));

            let mut acc = [0.0_f32; 4];
            for c in 0..4 {
                let top = lerp(p00[c], p10[c], tx);
                let bot = lerp(p01[c], p11[c], tx);
                acc[c] = lerp(top, bot, ty);
            }
            from_premul(acc, 1.0)
        }
        Scaler::Bicubic => sample_separable_kernel(frame, sx, sy, 2, bicubic_catmull_rom),
        Scaler::Lanczos3 => sample_separable_kernel(frame, sx, sy, 3, lanczos3_weight),
        Scaler::Area => {
            let inv_x = if absf(scale_x) > 1e-5 {
                (1.0 / absf(scale_x)).max(1.0)
            } else {
                1.0
            };
            let inv_y = if absf(scale_y) > 1e-5 {
                (1.0 / absf(scale_y)).max(1.0)
            } else {
                1.0
            };
            let half_w = 0.5 * inv_x;
            let half_h = 0.5 * inv_y;
            let x0 = floorf(sx - half_w) as i32;
            let x1 = floorf(sx + half_w - 1e-5) as i32;
            let y0 = floorf(sy - half_h) as i32;
            let y1 = floorf(sy + half_h - 1e-5) as i32;

            let mut acc = [0.0_f32; 4];
            let mut wsum = 0.0_f32;
            let rx0 = sx - half_w;
            let rx1 = sx + half_w;
            let ry0 = sy - half_h;
            let ry1 = sy + half_h;

            for iy in y0..=y1 {
                let oy = (ry1.min(iy as f32 + 1.0) - ry0.max(iy as f32)).max(0.0);
                if oy <= 0.0 {
                    continue;
                }
                for ix in x0..=x1 {
                    let ox = (rx1.min(ix as f32 + 1.0) - rx0.max(ix as f32)).max(0.0);
                    if ox <= 0.0 {
                        continue;
                    }
                    let w = ox * oy;
                    let p = to_premul(frame.sample_clamped(ix, iy));
                    for c in 0..4 {
                        acc[c] += p[c] * w;
                    }
                    wsum += w;
                }
            }
            if wsum <= 1e-7 {
                sample_linear(frame, sx, sy, scale_x, scale_y, Scaler::Bilinear)
            } else {
                from_premul(acc, wsum)
            }
        }
        Scaler::Auto => unreachable!(),
    }
}

#[inline]
fn from_premul_unit(acc: [f32; 4]) -> LinearRgba {
    let a = clamp01(acc[3]);
    if a <= 1e-6 {
        [0.0, 0.0, 0.0, 0.0]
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

    // Hoist horizontal weights and clamped column indices outside the `dy` loop
    // (cuts `lanczos3_weight` calls per pixel from 42 to 12 for rotated/arbitrary sampling).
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

#[derive(Clone, Copy)]
struct Tap4 {
    idx: [usize; 4],
    w: [f32; 4],
}

#[derive(Clone, Copy)]
struct Tap6 {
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

fn build_taps_4<I: ExactSizeIterator<Item = f32>>(
    coords: I,
    src_len: usize,
    kernel: fn(f32) -> f32,
) -> Vec<Tap4> {
    let max_i = src_len as i32 - 1;
    let mut taps = Vec::with_capacity(coords.len());
    for s in coords {
        let f = s - 0.5;
        let c = floorf(f) as i32;
        let t = f - c as f32;
        let mut idx = [0_usize; 4];
        let mut w = [0.0_f32; 4];
        let mut wsum = 0.0_f32;
        for k in 0..4 {
            let d = -1 + k as i32;
            idx[k] = (c + d).clamp(0, max_i) as usize;
            let wk = kernel(d as f32 - t);
            w[k] = wk;
            wsum += wk;
        }
        if absf(wsum) > 1e-7 {
            let inv = 1.0 / wsum;
            w[0] *= inv;
            w[1] *= inv;
            w[2] *= inv;
            w[3] *= inv;
        } else {
            w = [0.0; 4];
        }
        taps.push(Tap4 { idx, w });
    }
    taps
}

fn build_taps_6<I: ExactSizeIterator<Item = f32>>(
    coords: I,
    src_len: usize,
    kernel: fn(f32) -> f32,
) -> Vec<Tap6> {
    let max_i = src_len as i32 - 1;
    let mut taps = Vec::with_capacity(coords.len());
    for s in coords {
        let f = s - 0.5;
        let c = floorf(f) as i32;
        let t = f - c as f32;
        let mut idx = [0_usize; 6];
        let mut w = [0.0_f32; 6];
        let mut wsum = 0.0_f32;
        for k in 0..6 {
            let d = -2 + k as i32;
            idx[k] = (c + d).clamp(0, max_i) as usize;
            let wk = kernel(d as f32 - t);
            w[k] = wk;
            wsum += wk;
        }
        if absf(wsum) > 1e-7 {
            let inv = 1.0 / wsum;
            for wk in &mut w {
                *wk *= inv;
            }
        } else {
            w = [0.0; 6];
        }
        taps.push(Tap6 { idx, w });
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
    let inv = if absf(scale) > 1e-5 {
        (1.0 / absf(scale)).max(1.0)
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
fn fill_premul_row(src_row: &[LinearRgba], dst_premul: &mut [[f32; 4]]) {
    for (dst, &p) in dst_premul.iter_mut().zip(src_row.iter()) {
        *dst = to_premul(p);
    }
}

/// Runs 2-pass separable 4-tap (Bicubic) resampling in premultiplied linear light,
/// delivering each completed output row `(y, row_slice)` to `emit_row`.
fn run_separable_4<F: FnMut(usize, &[LinearRgba])>(
    frame: &FrameBuffer,
    x_taps: &[Tap4],
    y_taps: &[Tap4],
    mut emit_row: F,
) {
    let src_w = frame.width as usize;
    let src_h = frame.height as usize;
    let dst_w = x_taps.len();
    if dst_w == 0 || y_taps.is_empty() {
        return;
    }

    // Compact map of only the source rows referenced by `y_taps`.
    let mut row_map = vec![usize::MAX; src_h];
    let mut used_rows = Vec::with_capacity(src_h.min(y_taps.len() * 4));
    for tap in y_taps {
        for &sy in &tap.idx {
            if row_map[sy] == usize::MAX {
                row_map[sy] = used_rows.len();
                used_rows.push(sy);
            }
        }
    }

    let mut tmp = vec![[0.0_f32; 4]; used_rows.len() * dst_w];
    let mut src_premul = vec![[0.0_f32; 4]; src_w];

    // Pass 1: Horizontal 4-tap filter in premultiplied linear RGBA.
    for (compact_idx, &sy) in used_rows.iter().enumerate() {
        let src_row = &frame.pixels[sy * src_w..(sy + 1) * src_w];
        fill_premul_row(src_row, &mut src_premul);
        let tmp_row = &mut tmp[compact_idx * dst_w..(compact_idx + 1) * dst_w];
        for (dst, tap) in tmp_row.iter_mut().zip(x_taps.iter()) {
            let p0 = src_premul[tap.idx[0]];
            let p1 = src_premul[tap.idx[1]];
            let p2 = src_premul[tap.idx[2]];
            let p3 = src_premul[tap.idx[3]];
            let [w0, w1, w2, w3] = tap.w;
            *dst = [
                p0[0] * w0 + p1[0] * w1 + p2[0] * w2 + p3[0] * w3,
                p0[1] * w0 + p1[1] * w1 + p2[1] * w2 + p3[1] * w3,
                p0[2] * w0 + p1[2] * w1 + p2[2] * w2 + p3[2] * w3,
                p0[3] * w0 + p1[3] * w1 + p2[3] * w2 + p3[3] * w3,
            ];
        }
    }

    // Pass 2: Vertical 4-tap filter over contiguous stride-1 rows + unpremultiply.
    let mut out_row = vec![[0.0_f32; 4]; dst_w];
    for (y, tap) in y_taps.iter().enumerate() {
        let r0 = &tmp[row_map[tap.idx[0]] * dst_w..][..dst_w];
        let r1 = &tmp[row_map[tap.idx[1]] * dst_w..][..dst_w];
        let r2 = &tmp[row_map[tap.idx[2]] * dst_w..][..dst_w];
        let r3 = &tmp[row_map[tap.idx[3]] * dst_w..][..dst_w];
        let [w0, w1, w2, w3] = tap.w;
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
        emit_row(y, &out_row);
    }
}

/// Runs 2-pass separable 6-tap (Lanczos3) resampling in premultiplied linear light,
/// delivering each completed output row `(y, row_slice)` to `emit_row`.
fn run_separable_6<F: FnMut(usize, &[LinearRgba])>(
    frame: &FrameBuffer,
    x_taps: &[Tap6],
    y_taps: &[Tap6],
    mut emit_row: F,
) {
    let src_w = frame.width as usize;
    let src_h = frame.height as usize;
    let dst_w = x_taps.len();
    if dst_w == 0 || y_taps.is_empty() {
        return;
    }

    let mut row_map = vec![usize::MAX; src_h];
    let mut used_rows = Vec::with_capacity(src_h.min(y_taps.len() * 6));
    for tap in y_taps {
        for &sy in &tap.idx {
            if row_map[sy] == usize::MAX {
                row_map[sy] = used_rows.len();
                used_rows.push(sy);
            }
        }
    }

    let mut tmp = vec![[0.0_f32; 4]; used_rows.len() * dst_w];
    let mut src_premul = vec![[0.0_f32; 4]; src_w];

    // Pass 1: Horizontal 6-tap filter in premultiplied linear RGBA.
    for (compact_idx, &sy) in used_rows.iter().enumerate() {
        let src_row = &frame.pixels[sy * src_w..(sy + 1) * src_w];
        fill_premul_row(src_row, &mut src_premul);
        let tmp_row = &mut tmp[compact_idx * dst_w..(compact_idx + 1) * dst_w];
        for (dst, tap) in tmp_row.iter_mut().zip(x_taps.iter()) {
            let p0 = src_premul[tap.idx[0]];
            let p1 = src_premul[tap.idx[1]];
            let p2 = src_premul[tap.idx[2]];
            let p3 = src_premul[tap.idx[3]];
            let p4 = src_premul[tap.idx[4]];
            let p5 = src_premul[tap.idx[5]];
            let [w0, w1, w2, w3, w4, w5] = tap.w;
            *dst = [
                p0[0] * w0 + p1[0] * w1 + p2[0] * w2 + p3[0] * w3 + p4[0] * w4 + p5[0] * w5,
                p0[1] * w0 + p1[1] * w1 + p2[1] * w2 + p3[1] * w3 + p4[1] * w4 + p5[1] * w5,
                p0[2] * w0 + p1[2] * w1 + p2[2] * w2 + p3[2] * w3 + p4[2] * w4 + p5[2] * w5,
                p0[3] * w0 + p1[3] * w1 + p2[3] * w2 + p3[3] * w3 + p4[3] * w4 + p5[3] * w5,
            ];
        }
    }

    // Pass 2: Vertical 6-tap filter over contiguous stride-1 rows + unpremultiply.
    let mut out_row = vec![[0.0_f32; 4]; dst_w];
    for (y, tap) in y_taps.iter().enumerate() {
        let r0 = &tmp[row_map[tap.idx[0]] * dst_w..][..dst_w];
        let r1 = &tmp[row_map[tap.idx[1]] * dst_w..][..dst_w];
        let r2 = &tmp[row_map[tap.idx[2]] * dst_w..][..dst_w];
        let r3 = &tmp[row_map[tap.idx[3]] * dst_w..][..dst_w];
        let r4 = &tmp[row_map[tap.idx[4]] * dst_w..][..dst_w];
        let r5 = &tmp[row_map[tap.idx[5]] * dst_w..][..dst_w];
        let [w0, w1, w2, w3, w4, w5] = tap.w;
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
        emit_row(y, &out_row);
    }
}

/// Runs fast bilinear resampling with a 2-row premultiplied cache (zero full-frame scratch).
fn run_separable_bilinear<F: FnMut(usize, &[LinearRgba])>(
    frame: &FrameBuffer,
    x_taps: &[Tap2],
    y_taps: &[Tap2],
    mut emit_row: F,
) {
    let src_w = frame.width as usize;
    let dst_w = x_taps.len();
    if dst_w == 0 || y_taps.is_empty() {
        return;
    }

    let mut row_a = vec![[0.0_f32; 4]; src_w];
    let mut row_b = vec![[0.0_f32; 4]; src_w];
    let mut cached_a = usize::MAX;
    let mut cached_b = usize::MAX;
    let mut out_row = vec![[0.0_f32; 4]; dst_w];

    for (y, yt) in y_taps.iter().enumerate() {
        if cached_a != yt.i0 {
            let s0 = &frame.pixels[yt.i0 * src_w..(yt.i0 + 1) * src_w];
            fill_premul_row(s0, &mut row_a);
            cached_a = yt.i0;
        }
        if yt.i1 == yt.i0 {
            for (dst, xt) in out_row.iter_mut().zip(x_taps.iter()) {
                let p0 = row_a[xt.i0];
                let p1 = row_a[xt.i1];
                let tx = xt.t;
                let acc = [
                    lerp(p0[0], p1[0], tx),
                    lerp(p0[1], p1[1], tx),
                    lerp(p0[2], p1[2], tx),
                    lerp(p0[3], p1[3], tx),
                ];
                *dst = from_premul_unit(acc);
            }
        } else {
            if cached_b != yt.i1 {
                let s1 = &frame.pixels[yt.i1 * src_w..(yt.i1 + 1) * src_w];
                fill_premul_row(s1, &mut row_b);
                cached_b = yt.i1;
            }
            let ty = yt.t;
            for (dst, xt) in out_row.iter_mut().zip(x_taps.iter()) {
                let p00 = row_a[xt.i0];
                let p10 = row_a[xt.i1];
                let p01 = row_b[xt.i0];
                let p11 = row_b[xt.i1];
                let tx = xt.t;
                let acc = [
                    lerp(lerp(p00[0], p10[0], tx), lerp(p01[0], p11[0], tx), ty),
                    lerp(lerp(p00[1], p10[1], tx), lerp(p01[1], p11[1], tx), ty),
                    lerp(lerp(p00[2], p10[2], tx), lerp(p01[2], p11[2], tx), ty),
                    lerp(lerp(p00[3], p10[3], tx), lerp(p01[3], p11[3], tx), ty),
                ];
                *dst = from_premul_unit(acc);
            }
        }
        emit_row(y, &out_row);
    }
}

/// Runs 2-pass separable box-area resampling in premultiplied linear light.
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
    if dst_w == 0 || y_taps.is_empty() {
        return;
    }

    let mut row_map = vec![usize::MAX; src_h];
    let mut used_rows = Vec::with_capacity(src_h);
    for tap in y_taps {
        for &(sy, _) in &y_weights[tap.w_offset..tap.w_offset + tap.count] {
            if row_map[sy] == usize::MAX {
                row_map[sy] = used_rows.len();
                used_rows.push(sy);
            }
        }
    }

    let mut tmp = vec![[0.0_f32; 4]; used_rows.len() * dst_w];
    let mut src_premul = vec![[0.0_f32; 4]; src_w];

    for (compact_idx, &sy) in used_rows.iter().enumerate() {
        let src_row = &frame.pixels[sy * src_w..(sy + 1) * src_w];
        fill_premul_row(src_row, &mut src_premul);
        let tmp_row = &mut tmp[compact_idx * dst_w..(compact_idx + 1) * dst_w];
        for (dst, tap) in tmp_row.iter_mut().zip(x_taps.iter()) {
            let mut acc = [0.0_f32; 4];
            if tap.count == 0 {
                acc = src_premul[tap.start];
            } else {
                for &(ix, w) in &x_weights[tap.w_offset..tap.w_offset + tap.count] {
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

    let mut acc_row = vec![[0.0_f32; 4]; dst_w];
    let mut out_row = vec![[0.0_f32; 4]; dst_w];
    for (y, tap) in y_taps.iter().enumerate() {
        acc_row.fill([0.0_f32; 4]);
        for &(sy, wy) in &y_weights[tap.w_offset..tap.w_offset + tap.count] {
            let src_r = &tmp[row_map[sy] * dst_w..(row_map[sy] + 1) * dst_w];
            for (dst, p) in acc_row.iter_mut().zip(src_r.iter()) {
                dst[0] += p[0] * wy;
                dst[1] += p[1] * wy;
                dst[2] += p[2] * wy;
                dst[3] += p[3] * wy;
            }
        }
        for (dst, &acc) in out_row.iter_mut().zip(acc_row.iter()) {
            *dst = from_premul_unit(acc);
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
    let inv_sx = 1.0 / sx_ratio;
    let inv_sy = 1.0 / sy_ratio;

    match effective {
        Scaler::Point => {
            let max_x = frame.width as i32 - 1;
            let max_y = frame.height as i32 - 1;
            let x_map: Vec<usize> = (0..dst_w)
                .map(|x| (floorf((x as f32 + 0.5) * inv_sx) as i32).clamp(0, max_x) as usize)
                .collect();
            for y in 0..dst_h {
                let sy = (floorf((y as f32 + 0.5) * inv_sy) as i32).clamp(0, max_y) as usize;
                let src_row = &frame.pixels[sy * src_w..(sy + 1) * src_w];
                let dst_row = &mut out.pixels[(y as usize) * dw..((y as usize) + 1) * dw];
                for (dst, &sx) in dst_row.iter_mut().zip(x_map.iter()) {
                    *dst = src_row[sx];
                }
            }
        }
        Scaler::Bilinear => {
            let x_taps = build_taps_2((0..dst_w).map(|x| (x as f32 + 0.5) * inv_sx), src_w);
            let y_taps = build_taps_2((0..dst_h).map(|y| (y as f32 + 0.5) * inv_sy), src_h);
            run_separable_bilinear(frame, &x_taps, &y_taps, |y, row| {
                out.pixels[y * dw..(y + 1) * dw].copy_from_slice(row);
            });
        }
        Scaler::Bicubic => {
            let x_taps = build_taps_4(
                (0..dst_w).map(|x| (x as f32 + 0.5) * inv_sx),
                src_w,
                bicubic_catmull_rom,
            );
            let y_taps = build_taps_4(
                (0..dst_h).map(|y| (y as f32 + 0.5) * inv_sy),
                src_h,
                bicubic_catmull_rom,
            );
            run_separable_4(frame, &x_taps, &y_taps, |y, row| {
                out.pixels[y * dw..(y + 1) * dw].copy_from_slice(row);
            });
        }
        Scaler::Lanczos3 => {
            let x_taps = build_taps_6(
                (0..dst_w).map(|x| (x as f32 + 0.5) * inv_sx),
                src_w,
                lanczos3_weight,
            );
            let y_taps = build_taps_6(
                (0..dst_h).map(|y| (y as f32 + 0.5) * inv_sy),
                src_h,
                lanczos3_weight,
            );
            run_separable_6(frame, &x_taps, &y_taps, |y, row| {
                out.pixels[y * dw..(y + 1) * dw].copy_from_slice(row);
            });
        }
        Scaler::Area => {
            let (x_taps, x_weights) =
                build_area_taps((0..dst_w).map(|x| (x as f32 + 0.5) * inv_sx), src_w, sx_ratio);
            let (y_taps, y_weights) =
                build_area_taps((0..dst_h).map(|y| (y as f32 + 0.5) * inv_sy), src_h, sy_ratio);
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

    let out_a = sa + da * (1.0 - sa);
    if out_a <= 1e-6 {
        return [0.0, 0.0, 0.0, 0.0];
    }

    let mut out_rgb = [0.0_f32; 3];
    for c in 0..3 {
        let b = blend_channel(sr[c], dr[c], mode);
        let premul = sa * (1.0 - da) * sr[c] + da * (1.0 - sa) * dr[c] + sa * da * b;
        let straight = premul / out_a;
        out_rgb[c] = match mix_space {
            MixColorSpace::Linear => straight.max(0.0),
            MixColorSpace::Srgb => srgb_to_linear(straight),
        };
    }

    [out_rgb[0], out_rgb[1], out_rgb[2], out_a]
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
        let res = layer
            .transform
            .resolve(layer.frame.width as f32, layer.frame.height as f32);
        if res.cropped_size[0] <= 0.0 || res.cropped_size[1] <= 0.0 {
            return;
        }
        if absf(res.effective_scale[0]) < 1e-6 || absf(res.effective_scale[1]) < 1e-6 {
            return;
        }

        let min_x = floorf(res.aabb.x).max(0.0) as u32;
        let min_y = floorf(res.aabb.y).max(0.0) as u32;
        let max_x = floorf(res.aabb.right() + 1.0).min(canvas.width as f32) as u32;
        let max_y = floorf(res.aabb.bottom() + 1.0).min(canvas.height as f32) as u32;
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

        // Fast 2-pass separable axis-aligned path (rotation == 0 mod 360°):
        // computes 1D tap tables once for the visible span instead of per-pixel 2D kernels.
        if absf(s) < 1e-6 && absf(c - 1.0) < 1e-6 {
            let mut vis_x_coords: Vec<f32> = Vec::with_capacity((max_x - min_x) as usize);
            let mut vis_x0 = 0_usize;
            for x in min_x..max_x {
                let bx = (x as f32 + 0.5 - layer.transform.pos[0]) + ax;
                if res.clip_to_box && (bx < 0.0 || bx >= res.box_size[0]) {
                    continue;
                }
                let lx = (bx - res.inner_offset[0]) * abs_inv_sx;
                if lx < 0.0 || lx >= cw {
                    continue;
                }
                if vis_x_coords.is_empty() {
                    vis_x0 = x as usize;
                }
                let u = if layer.transform.flip_h { cw - lx } else { lx };
                vis_x_coords.push(crop_l + u);
            }

            let mut vis_y_coords: Vec<f32> = Vec::with_capacity((max_y - min_y) as usize);
            let mut vis_y0 = 0_usize;
            for y in min_y..max_y {
                let by = (y as f32 + 0.5 - layer.transform.pos[1]) + ay;
                if res.clip_to_box && (by < 0.0 || by >= res.box_size[1]) {
                    continue;
                }
                let ly = (by - res.inner_offset[1]) * abs_inv_sy;
                if ly < 0.0 || ly >= ch {
                    continue;
                }
                if vis_y_coords.is_empty() {
                    vis_y0 = y as usize;
                }
                let v = if layer.transform.flip_v { ch - ly } else { ly };
                vis_y_coords.push(crop_t + v);
            }

            if vis_x_coords.is_empty() || vis_y_coords.is_empty() {
                return;
            }

            let effective = match layer.scaler {
                Scaler::Auto => {
                    resolve_auto_scaler(res.effective_scale[0], res.effective_scale[1])
                }
                other => other,
            };
            let src_w = layer.frame.width as usize;
            let src_h = layer.frame.height as usize;
            let vis_w = vis_x_coords.len();
            let blend_mode = layer.blend_mode;
            let opacity = layer.opacity;
            let mix_space = layer.mix_space;

            match effective {
                Scaler::Point => {
                    let max_sx = layer.frame.width as i32 - 1;
                    let max_sy = layer.frame.height as i32 - 1;
                    let x_map: Vec<usize> = vis_x_coords
                        .iter()
                        .map(|&sx| (floorf(sx) as i32).clamp(0, max_sx) as usize)
                        .collect();
                    for (yi, &sy_f) in vis_y_coords.iter().enumerate() {
                        let sy = (floorf(sy_f) as i32).clamp(0, max_sy) as usize;
                        let src_row = &layer.frame.pixels[sy * src_w..(sy + 1) * src_w];
                        let dst_off = (vis_y0 + yi) * canvas_w + vis_x0;
                        let dst_row = &mut canvas.pixels[dst_off..dst_off + vis_w];
                        for (dst, &sx) in dst_row.iter_mut().zip(x_map.iter()) {
                            *dst = blend_pixel(*dst, src_row[sx], blend_mode, opacity, mix_space);
                        }
                    }
                }
                Scaler::Bilinear => {
                    let x_taps = build_taps_2(vis_x_coords.iter().copied(), src_w);
                    let y_taps = build_taps_2(vis_y_coords.iter().copied(), src_h);
                    run_separable_bilinear(layer.frame, &x_taps, &y_taps, |yi, row| {
                        let dst_off = (vis_y0 + yi) * canvas_w + vis_x0;
                        let dst_row = &mut canvas.pixels[dst_off..dst_off + vis_w];
                        for (dst, &sample) in dst_row.iter_mut().zip(row.iter()) {
                            *dst = blend_pixel(*dst, sample, blend_mode, opacity, mix_space);
                        }
                    });
                }
                Scaler::Bicubic => {
                    let x_taps =
                        build_taps_4(vis_x_coords.iter().copied(), src_w, bicubic_catmull_rom);
                    let y_taps =
                        build_taps_4(vis_y_coords.iter().copied(), src_h, bicubic_catmull_rom);
                    run_separable_4(layer.frame, &x_taps, &y_taps, |yi, row| {
                        let dst_off = (vis_y0 + yi) * canvas_w + vis_x0;
                        let dst_row = &mut canvas.pixels[dst_off..dst_off + vis_w];
                        for (dst, &sample) in dst_row.iter_mut().zip(row.iter()) {
                            *dst = blend_pixel(*dst, sample, blend_mode, opacity, mix_space);
                        }
                    });
                }
                Scaler::Lanczos3 => {
                    let x_taps =
                        build_taps_6(vis_x_coords.iter().copied(), src_w, lanczos3_weight);
                    let y_taps =
                        build_taps_6(vis_y_coords.iter().copied(), src_h, lanczos3_weight);
                    run_separable_6(layer.frame, &x_taps, &y_taps, |yi, row| {
                        let dst_off = (vis_y0 + yi) * canvas_w + vis_x0;
                        let dst_row = &mut canvas.pixels[dst_off..dst_off + vis_w];
                        for (dst, &sample) in dst_row.iter_mut().zip(row.iter()) {
                            *dst = blend_pixel(*dst, sample, blend_mode, opacity, mix_space);
                        }
                    });
                }
                Scaler::Area => {
                    let (x_taps, x_weights) = build_area_taps(
                        vis_x_coords.iter().copied(),
                        src_w,
                        res.effective_scale[0],
                    );
                    let (y_taps, y_weights) = build_area_taps(
                        vis_y_coords.iter().copied(),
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
                            for (dst, &sample) in dst_row.iter_mut().zip(row.iter()) {
                                *dst = blend_pixel(*dst, sample, blend_mode, opacity, mix_space);
                            }
                        },
                    );
                }
                Scaler::Auto => unreachable!(),
            }
            return;
        }

        for y in min_y..max_y {
            let py = y as f32 + 0.5 - layer.transform.pos[1];
            let row_off = (y as usize) * canvas_w;
            for x in min_x..max_x {
                let px = x as f32 + 0.5 - layer.transform.pos[0];

                // Inverse rotation: rotate (px, py) by -rad, then add anchor (ax, ay).
                let bx = px * c + py * s + ax;
                let by = -px * s + py * c + ay;

                if res.clip_to_box
                    && (bx < 0.0 || bx >= res.box_size[0] || by < 0.0 || by >= res.box_size[1])
                {
                    continue;
                }

                let lx = (bx - res.inner_offset[0]) * abs_inv_sx;
                let ly = (by - res.inner_offset[1]) * abs_inv_sy;

                if lx < 0.0 || lx >= cw || ly < 0.0 || ly >= ch {
                    continue;
                }

                let u = if layer.transform.flip_h { cw - lx } else { lx };
                let v = if layer.transform.flip_v { ch - ly } else { ly };
                let src_x = crop_l + u;
                let src_y = crop_t + v;

                let sample = sample_linear(
                    layer.frame,
                    src_x,
                    src_y,
                    res.effective_scale[0],
                    res.effective_scale[1],
                    layer.scaler,
                );

                let slot = &mut canvas.pixels[row_off + x as usize];
                *slot = blend_pixel(*slot, sample, layer.blend_mode, layer.opacity, layer.mix_space);
            }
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
