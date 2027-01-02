// SPDX-License-Identifier: GPL-3.0-only
//! Pressure-sensitive brush engine, eraser, eyedropper, and stack-bounded flood fill.

use alloc::vec::Vec;
use crate::blend::{blend_pixel, pack_argb, split_argb, BlendMode};
use crate::document::Document;
use crate::error::BatikError;
use crate::geom::Rect;
use crate::layer::{LayerKind, RasterLayer};
use crate::selection::SelectionMask;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointerSample {
    pub x: f32,
    pub y: f32,
    pub pressure: f32,
}

impl PointerSample {
    pub const fn new(x: f32, y: f32, pressure: f32) -> Self {
        Self { x, y, pressure }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BrushPreset {
    SoftAirbrush,
    HardRound,
    Calligraphy,
    Eraser,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Brush {
    pub size: f32,
    pub color: u32,
    pub opacity: f32,
    pub flow: f32,
    pub hardness: f32,
    pub spacing: f32,
    pub eraser: bool,
    pub size_dynamics: bool,
    pub opacity_dynamics: bool,
    pub chisel_angle: f32,
    pub chisel_ratio: f32,
}

impl Brush {
    pub fn preset(p: BrushPreset) -> Self {
        match p {
            BrushPreset::SoftAirbrush => Self {
                size: 24.0,
                color: 0xFF00_0000,
                opacity: 0.8,
                flow: 0.4,
                hardness: 0.05,
                spacing: 0.1,
                eraser: false,
                size_dynamics: true,
                opacity_dynamics: true,
                chisel_angle: 0.0,
                chisel_ratio: 1.0,
            },
            BrushPreset::HardRound => Self {
                size: 16.0,
                color: 0xFF00_0000,
                opacity: 1.0,
                flow: 1.0,
                hardness: 0.95,
                spacing: 0.15,
                eraser: false,
                size_dynamics: true,
                opacity_dynamics: false,
                chisel_angle: 0.0,
                chisel_ratio: 1.0,
            },
            BrushPreset::Calligraphy => Self {
                size: 20.0,
                color: 0xFF00_0000,
                opacity: 1.0,
                flow: 1.0,
                hardness: 0.9,
                spacing: 0.08,
                eraser: false,
                size_dynamics: true,
                opacity_dynamics: false,
                chisel_angle: 0.785398, // 45 degrees
                chisel_ratio: 0.25,
            },
            BrushPreset::Eraser => Self {
                size: 20.0,
                color: 0xFF00_0000,
                opacity: 1.0,
                flow: 1.0,
                hardness: 0.8,
                spacing: 0.15,
                eraser: true,
                size_dynamics: true,
                opacity_dynamics: false,
                chisel_angle: 0.0,
                chisel_ratio: 1.0,
            },
        }
    }

    pub fn from_preset(p: BrushPreset) -> Self {
        Self::preset(p)
    }

    pub fn effective_size(&self, pressure: f32) -> f32 {
        let base_size = if self.size.is_finite() && self.size > 0.0 {
            self.size
        } else {
            1.0
        };
        let p = if pressure.is_finite() {
            pressure.clamp(0.05, 1.0)
        } else {
            1.0
        };
        if self.size_dynamics {
            (base_size * p).max(1.0)
        } else {
            base_size.max(1.0)
        }
    }

    pub fn effective_opacity(&self, pressure: f32) -> f32 {
        let base_opacity = if self.opacity.is_finite() {
            self.opacity.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let p = if pressure.is_finite() {
            pressure.clamp(0.05, 1.0)
        } else {
            1.0
        };
        if self.opacity_dynamics {
            (base_opacity * p).clamp(0.0, 1.0)
        } else {
            base_opacity
        }
    }

    pub fn effective_flow(&self, pressure: f32) -> f32 {
        let base_flow = if self.flow.is_finite() {
            self.flow.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let p = if pressure.is_finite() {
            pressure.clamp(0.05, 1.0)
        } else {
            1.0
        };
        if self.opacity_dynamics {
            (base_flow * p).clamp(0.0, 1.0)
        } else {
            base_flow
        }
    }
}

impl Default for Brush {
    fn default() -> Self {
        Self {
            size: 20.0,
            color: 0xFF00_0000, // opaque black
            opacity: 1.0,
            flow: 1.0,
            hardness: 0.8,
            spacing: 0.2,
            eraser: false,
            size_dynamics: true,
            opacity_dynamics: false,
            chisel_angle: 0.0,
            chisel_ratio: 1.0,
        }
    }
}

pub struct StrokeEngine {
    pub brush: Brush,
    last_sample: Option<PointerSample>,
}

impl StrokeEngine {
    pub fn new(brush: Brush) -> Self {
        Self {
            brush,
            last_sample: None,
        }
    }

    pub fn paint_to(
        &mut self,
        raster: &mut RasterLayer,
        selection: &SelectionMask,
        sample: PointerSample,
    ) -> Result<(), BatikError> {
        if raster.pixel_lock {
            return Err(BatikError::LayerLocked);
        }
        if !sample.x.is_finite() || !sample.y.is_finite() || !sample.pressure.is_finite() {
            return Ok(());
        }

        let prev = match self.last_sample {
            Some(p) => p,
            None => {
                self.render_dab(raster, selection, sample);
                self.last_sample = Some(sample);
                return Ok(());
            }
        };

        let dx = sample.x - prev.x;
        let dy = sample.y - prev.y;
        let dist = libm::sqrtf(dx * dx + dy * dy);
        if !dist.is_finite() || dist <= 0.0 {
            return Ok(());
        }

        let eff_size = self.effective_size(sample.pressure);
        let spacing = if self.brush.spacing.is_finite() && self.brush.spacing > 0.0 {
            self.brush.spacing.max(0.05)
        } else {
            0.1
        };
        let step = (eff_size * spacing).max(1.0);

        if dist < step {
            return Ok(());
        }

        let num_steps = (libm::floorf(dist / step) as usize).min(2048);
        for i in 1..=num_steps {
            let t = (i as f32 * step) / dist;
            let interp = PointerSample {
                x: prev.x + t * dx,
                y: prev.y + t * dy,
                pressure: prev.pressure + t * (sample.pressure - prev.pressure),
            };
            self.render_dab(raster, selection, interp);
        }

        self.last_sample = Some(sample);
        Ok(())
    }

    pub fn finish_stroke(&mut self) {
        self.last_sample = None;
    }

    /// Returns the previous pointer sample in the active stroke, if any.
    #[inline]
    pub fn last_sample(&self) -> Option<PointerSample> {
        self.last_sample
    }

    /// Computes the conservative pixel-space bounding rectangle affected by a dab at `sample`.
    pub fn dab_bounds(&self, sample: PointerSample) -> Option<Rect> {
        if !sample.x.is_finite() || !sample.y.is_finite() || !sample.pressure.is_finite() {
            return None;
        }
        let radius = self.effective_size(sample.pressure) * 0.5 + 1.0;
        let min_x = libm::floorf(sample.x - radius) as i32;
        let min_y = libm::floorf(sample.y - radius) as i32;
        let max_x = libm::ceilf(sample.x + radius) as i32;
        let max_y = libm::ceilf(sample.y + radius) as i32;
        let w = (max_x - min_x).max(1) as usize;
        let h = (max_y - min_y).max(1) as usize;
        Some(Rect::new(min_x, min_y, w, h))
    }

    /// Paints a stroke step and returns the pixel-space dirty bounding rectangle touched.
    pub fn paint_to_dirty(
        &mut self,
        raster: &mut RasterLayer,
        selection: &SelectionMask,
        sample: PointerSample,
    ) -> Result<Option<Rect>, BatikError> {
        let prev = self.last_sample;
        self.paint_to(raster, selection, sample)?;
        let cur_bounds = self.dab_bounds(sample);
        Ok(match (prev.and_then(|p| self.dab_bounds(p)), cur_bounds) {
            (Some(a), Some(b)) => Some(a.union(&b)),
            (None, b) => b,
            (a, None) => a,
        })
    }

    /// Paints into the layer's 8-bit mask buffer instead of RGB pixels.
    pub fn paint_mask_to(
        &mut self,
        raster: &mut RasterLayer,
        selection: &SelectionMask,
        sample: PointerSample,
        mask_val: u8,
    ) -> Result<(), BatikError> {
        if raster.pixel_lock {
            return Err(BatikError::LayerLocked);
        }
        if raster.mask.is_none() {
            return Ok(());
        }
        if !sample.x.is_finite() || !sample.y.is_finite() || !sample.pressure.is_finite() {
            return Ok(());
        }

        let prev = match self.last_sample {
            Some(p) => p,
            None => {
                self.render_mask_dab(raster, selection, sample, mask_val);
                self.last_sample = Some(sample);
                return Ok(());
            }
        };

        let dx = sample.x - prev.x;
        let dy = sample.y - prev.y;
        let dist = libm::sqrtf(dx * dx + dy * dy);
        if !dist.is_finite() || dist <= 0.0 {
            return Ok(());
        }

        let eff_size = self.effective_size(sample.pressure);
        let spacing = if self.brush.spacing.is_finite() && self.brush.spacing > 0.0 {
            self.brush.spacing.max(0.05)
        } else {
            0.1
        };
        let step = (eff_size * spacing).max(1.0);

        if dist < step {
            return Ok(());
        }

        let num_steps = (libm::floorf(dist / step) as usize).min(2048);
        for i in 1..=num_steps {
            let t = (i as f32 * step) / dist;
            let interp = PointerSample {
                x: prev.x + t * dx,
                y: prev.y + t * dy,
                pressure: prev.pressure + t * (sample.pressure - prev.pressure),
            };
            self.render_mask_dab(raster, selection, interp, mask_val);
        }

        self.last_sample = Some(sample);
        Ok(())
    }

    pub fn effective_size(&self, pressure: f32) -> f32 {
        self.brush.effective_size(pressure)
    }

    pub fn effective_opacity(&self, pressure: f32) -> f32 {
        self.brush.effective_opacity(pressure)
    }

    pub fn effective_flow(&self, pressure: f32) -> f32 {
        self.brush.effective_flow(pressure)
    }

    pub fn render_dab(
        &self,
        raster: &mut RasterLayer,
        selection: &SelectionMask,
        sample: PointerSample,
    ) {
        if self.brush.eraser && raster.alpha_lock {
            return;
        }
        let Some(params) = self.prepare_dab_params(raster.width, raster.height, raster.offset_x, raster.offset_y, sample) else {
            return;
        };
        let required_len = (params.max_y + 1).saturating_mul(raster.width);
        if raster.pixels.len() < required_len {
            return;
        }

        let brush_color = self.brush.color;
        let (sa_raw, sr, sg, sb) = split_argb(brush_color);
        if !self.brush.eraser && !raster.alpha_lock && sa_raw == 0 {
            return;
        }

        let width = raster.width;
        let offset_x = raster.offset_x;
        let offset_y = raster.offset_y;
        let pixels = &mut raster.pixels;

        if self.brush.eraser {
            let mut sink = EraserSink::new(pixels, params.op_flow);
            dispatch_dab_spans(&params, width, offset_x, offset_y, selection, &mut sink);
        } else if raster.alpha_lock {
            let mut sink = AlphaLockSink::new(pixels, brush_color, sr, sg, sb, params.op_flow);
            dispatch_dab_spans(&params, width, offset_x, offset_y, selection, &mut sink);
        } else if sa_raw == 255 {
            let mut sink = NormalOpaqueSrcSink::new(pixels, brush_color, sr, sg, sb, params.op_flow);
            dispatch_dab_spans(&params, width, offset_x, offset_y, selection, &mut sink);
        } else {
            let mut sink = NormalTranslucentSrcSink::new(pixels, brush_color, sa_raw, sr, sg, sb, params.op_flow);
            dispatch_dab_spans(&params, width, offset_x, offset_y, selection, &mut sink);
        }
    }

    pub fn render_mask_dab(
        &self,
        raster: &mut RasterLayer,
        selection: &SelectionMask,
        sample: PointerSample,
        mask_val: u8,
    ) {
        if raster.mask.is_none() {
            return;
        }
        let Some(params) = self.prepare_dab_params(raster.width, raster.height, raster.offset_x, raster.offset_y, sample) else {
            return;
        };
        let required_len = (params.max_y + 1).saturating_mul(raster.width);
        let width = raster.width;
        let offset_x = raster.offset_x;
        let offset_y = raster.offset_y;
        let Some(ref mut mask) = raster.mask else {
            return;
        };
        if mask.len() < required_len {
            return;
        }

        let mut sink = MaskDabSink::new(mask, mask_val, params.op_flow);
        dispatch_dab_spans(&params, width, offset_x, offset_y, selection, &mut sink);
    }

    fn prepare_dab_params(
        &self,
        width: usize,
        height: usize,
        offset_x: i32,
        offset_y: i32,
        sample: PointerSample,
    ) -> Option<DabParams> {
        if !sample.x.is_finite() || !sample.y.is_finite() || !sample.pressure.is_finite() {
            return None;
        }
        if width == 0 || height == 0 {
            return None;
        }
        let size = self.effective_size(sample.pressure);
        let radius = size * 0.5;
        let opacity = self.effective_opacity(sample.pressure);
        let flow = self.effective_flow(sample.pressure);
        let op_flow = opacity * flow;
        if op_flow <= 0.0 || radius <= 0.0 {
            return None;
        }

        let lx = sample.x - offset_x as f32;
        let ly = sample.y - offset_y as f32;

        let min_x = libm::floorf(lx - radius).max(0.0) as usize;
        let max_x = libm::ceilf(lx + radius).min((width.saturating_sub(1)) as f32) as usize;
        let min_y = libm::floorf(ly - radius).max(0.0) as usize;
        let max_y = libm::ceilf(ly + radius).min((height.saturating_sub(1)) as f32) as usize;

        if min_x >= width || min_y >= height || min_x > max_x || min_y > max_y {
            return None;
        }

        let hardness = if self.brush.hardness.is_finite() {
            self.brush.hardness.clamp(0.0, 1.0)
        } else {
            0.8
        };
        let inner_radius = radius * hardness;
        let feather = radius - inner_radius;
        let hard_only = hardness >= 1.0 || feather <= 0.0;
        let inv_feather = if hard_only { 0.0 } else { 1.0 / feather };

        let is_chisel = self.brush.chisel_ratio.is_finite()
            && self.brush.chisel_ratio < 0.99
            && self.brush.chisel_ratio > 0.01;
        let (cos_a, sin_a, inv_chisel_ratio, inv_chisel_ratio_sq, chisel_a, chisel_inv_a, chisel_b_neg_inv_a) =
            if is_chisel {
                let angle = if self.brush.chisel_angle.is_finite() {
                    self.brush.chisel_angle
                } else {
                    0.0
                };
                let c = libm::cosf(angle);
                let s = libm::sinf(angle);
                let k = 1.0 / self.brush.chisel_ratio;
                let k2 = k * k;
                let a = c * c + s * s * k2;
                let inv_a = 1.0 / a;
                let b_neg_inv_a = c * s * (k2 - 1.0) * inv_a;
                (c, s, k, k2, a, inv_a, b_neg_inv_a)
            } else {
                (1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0)
            };

        Some(DabParams {
            lx,
            ly,
            min_x,
            max_x,
            min_y,
            max_y,
            radius_sq: radius * radius,
            inner_radius,
            inner_radius_sq: inner_radius * inner_radius,
            inv_feather,
            hard_only,
            is_chisel,
            cos_a,
            sin_a,
            inv_chisel_ratio,
            inv_chisel_ratio_sq,
            chisel_a,
            chisel_inv_a,
            chisel_b_neg_inv_a,
            op_flow,
        })
    }
}

const INV_255: f32 = 1.0 / 255.0;
const INV_65025: f32 = 1.0 / 65025.0;
const CHUNK: usize = 32;

struct DabParams {
    lx: f32,
    ly: f32,
    min_x: usize,
    max_x: usize,
    min_y: usize,
    max_y: usize,
    radius_sq: f32,
    inner_radius: f32,
    inner_radius_sq: f32,
    inv_feather: f32,
    hard_only: bool,
    is_chisel: bool,
    cos_a: f32,
    sin_a: f32,
    inv_chisel_ratio: f32,
    inv_chisel_ratio_sq: f32,
    chisel_a: f32,
    chisel_inv_a: f32,
    chisel_b_neg_inv_a: f32,
    op_flow: f32,
}

#[inline(always)]
fn round_clamp_u8(x: f32) -> u8 {
    (x + 0.5).clamp(0.0, 255.0) as u8
}

/// Exact nearest-integer rounding of `x / 255.0` for all `x` in `0..=65025`.
#[inline(always)]
fn div255_round(x: u32) -> u32 {
    let t = x + 128;
    (t + (t >> 8)) >> 8
}

#[inline(always)]
fn weight_to_q16(w: f32) -> u32 {
    (w.clamp(0.0, 1.0) * 65536.0 + 0.5) as u32
}

/// Branchless inline `sqrtf` for non-negative `f32` achieving full 24-bit precision
/// with zero cross-crate `libm` calls, enabling auto-vectorization over 32-pixel spans.
#[inline(always)]
fn fast_sqrt_branchless(x: f32) -> f32 {
    let v = x.max(1e-30);
    let half_v = 0.5 * v;
    let mut r = f32::from_bits(0x5F37_5A86 - (v.to_bits() >> 1));
    r = r * (1.5 - half_v * r * r);
    r = r * (1.5 - half_v * r * r);
    r = r * (1.5 - half_v * r * r);
    v * r
}

#[inline(always)]
fn cosine_falloff_fast(t: f32) -> f32 {
    // Half-angle identity: 0.5*(1 + cos(pi*t)) = 1 - sin^2(pi*t/2) for t < 0.5,
    // and sin^2(pi*(1-t)/2) for t >= 0.5. Eliminates cancellation near t = 1.0
    // with < 4e-8 max error (< 0.00001 u8).
    let s = if t >= 0.5 { 1.0 - t } else { t };
    let s2 = s * s;
    let sin_val = s * (1.5707963268 + s2 * (-0.6459640975 + s2 * (0.0796926262 + s2 * -0.0046419650)));
    let sq = sin_val * sin_val;
    let res = if t >= 0.5 { sq } else { 1.0 - sq };
    res.clamp(0.0, 1.0)
}

#[inline(always)]
fn lerp_opaque_swar(dest: u32, s_rb_op: u32, sg_op: u32, inv_op: u32) -> u32 {
    let rb = (dest & 0x00FF_00FF) * inv_op + s_rb_op;
    let rb_out = ((rb + ((rb >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
    let g = ((dest >> 8) & 0xFF) * inv_op + sg_op;
    let g_out = (g + (g >> 8)) & 0xFF00;
    0xFF00_0000 | rb_out | g_out
}

#[inline(always)]
fn classify_alpha_span(slice: &[u32]) -> (u32, u32) {
    let mut and_a = 0xFF00_0000u32;
    let mut or_a = 0u32;
    for &d in slice {
        and_a &= d;
        or_a |= d;
    }
    (and_a, or_a)
}

trait DabSink {
    fn apply_hard_span(&mut self, row_offset: usize, x0: usize, x1: usize);
    fn apply_weight_span(&mut self, row_offset: usize, x0: usize, weights: &[f32]);
}

struct NormalOpaqueSrcSink<'a> {
    pixels: &'a mut [u32],
    brush_color: u32,
    s_rgb: u32,
    s_rb: u32,
    sg: u32,
    sr_f: f32,
    sg_f: f32,
    sb_f: f32,
    hard_op: u32,
    hard_inv_op: u32,
    hard_s_rb_op: u32,
    hard_sg_op: u32,
    hard_trans_pixel: u32,
    hard_sa: f32,
    hard_oma: f32,
}

impl<'a> NormalOpaqueSrcSink<'a> {
    #[inline(always)]
    fn new(pixels: &'a mut [u32], brush_color: u32, sr: u8, sg: u8, sb: u8, op_flow: f32) -> Self {
        let hard_op = round_clamp_u8(op_flow * 255.0) as u32;
        let s_rgb = brush_color & 0x00FF_FFFF;
        let s_rb = brush_color & 0x00FF_00FF;
        let hard_inv_op = 255 - hard_op;
        let hard_s_rb_op = s_rb * hard_op + 0x0080_0080;
        let hard_sg_op = (sg as u32) * hard_op + 128;
        let hard_trans_pixel = (hard_op << 24) | s_rgb;
        let hard_sa = (hard_op as f32) * INV_255;
        Self {
            pixels,
            brush_color,
            s_rgb,
            s_rb,
            sg: sg as u32,
            sr_f: sr as f32,
            sg_f: sg as f32,
            sb_f: sb as f32,
            hard_op,
            hard_inv_op,
            hard_s_rb_op,
            hard_sg_op,
            hard_trans_pixel,
            hard_sa,
            hard_oma: 1.0 - hard_sa,
        }
    }

    #[inline(always)]
    fn blend_translucent_scalar(dest: u32, sa: f32, oma: f32, sr_f: f32, sg_f: f32, sb_f: f32) -> u32 {
        let ba = ((dest >> 24) as f32) * INV_255;
        let ra = sa + ba * oma;
        let inv_ra = 1.0 / ra;
        let w_s = sa * inv_ra;
        let w_b = (ba * oma) * inv_ra;
        let br = ((dest >> 16) & 0xFF) as f32;
        let bg = ((dest >> 8) & 0xFF) as f32;
        let bb = (dest & 0xFF) as f32;
        let nr = (w_s * sr_f + w_b * br + 0.5).min(255.0) as u32;
        let ng = (w_s * sg_f + w_b * bg + 0.5).min(255.0) as u32;
        let nb = (w_s * sb_f + w_b * bb + 0.5).min(255.0) as u32;
        let na = (ra * 255.0 + 0.5).min(255.0) as u32;
        (na << 24) | (nr << 16) | (ng << 8) | nb
    }
}

impl DabSink for NormalOpaqueSrcSink<'_> {
    #[inline(always)]
    fn apply_hard_span(&mut self, row_offset: usize, x0: usize, x1: usize) {
        if self.hard_op == 0 {
            return;
        }
        let slice = &mut self.pixels[row_offset + x0..=row_offset + x1];
        if self.hard_op == 255 {
            slice.fill(self.brush_color);
            return;
        }
        let (and_a, or_a) = classify_alpha_span(slice);
        let inv_op = self.hard_inv_op;
        let s_rb_op = self.hard_s_rb_op;
        let sg_op = self.hard_sg_op;
        let trans_pixel = self.hard_trans_pixel;

        if and_a >= 0xFF00_0000 {
            for px in slice.iter_mut() {
                *px = lerp_opaque_swar(*px, s_rb_op, sg_op, inv_op);
            }
        } else if or_a < 0x0100_0000 {
            slice.fill(trans_pixel);
        } else if and_a >= 0x0100_0000 {
            let sa = self.hard_sa;
            let oma = self.hard_oma;
            let sr_f = self.sr_f;
            let sg_f = self.sg_f;
            let sb_f = self.sb_f;
            for px in slice.iter_mut() {
                *px = Self::blend_translucent_scalar(*px, sa, oma, sr_f, sg_f, sb_f);
            }
        } else {
            let sa = self.hard_sa;
            let oma = self.hard_oma;
            let sr_f = self.sr_f;
            let sg_f = self.sg_f;
            let sb_f = self.sb_f;
            for px in slice.iter_mut() {
                let dest = *px;
                if dest >= 0xFF00_0000 {
                    *px = lerp_opaque_swar(dest, s_rb_op, sg_op, inv_op);
                } else if dest < 0x0100_0000 {
                    *px = trans_pixel;
                } else {
                    *px = Self::blend_translucent_scalar(dest, sa, oma, sr_f, sg_f, sb_f);
                }
            }
        }
    }

    #[inline(always)]
    fn apply_weight_span(&mut self, row_offset: usize, x0: usize, weights: &[f32]) {
        let slice = &mut self.pixels[row_offset + x0..row_offset + x0 + weights.len()];
        let (and_a, or_a) = classify_alpha_span(slice);
        let s_rb = self.s_rb;
        let sg = self.sg;
        let s_rgb = self.s_rgb;

        if and_a >= 0xFF00_0000 {
            // 100% branchless opaque-dest SWAR loop (handles op == 0 and op == 255 exactly)
            for (px, &w) in slice.iter_mut().zip(weights.iter()) {
                let op = (w * 255.0 + 0.5).clamp(0.0, 255.0) as u32;
                let inv_op = 255 - op;
                *px = lerp_opaque_swar(*px, s_rb * op + 0x0080_0080, sg * op + 128, inv_op);
            }
        } else if or_a < 0x0100_0000 {
            // 100% branchless transparent-dest loop
            for (px, &w) in slice.iter_mut().zip(weights.iter()) {
                let op = (w * 255.0 + 0.5).clamp(0.0, 255.0) as u32;
                let d = *px;
                let painted = (op << 24) | s_rgb;
                *px = if op == 0 { d } else { painted };
            }
        } else if and_a >= 0x0100_0000 {
            // 100% branchless translucent-dest loop (ba >= 1 guarantees ra > 0)
            let sr_f = self.sr_f;
            let sg_f = self.sg_f;
            let sb_f = self.sb_f;
            for (px, &w) in slice.iter_mut().zip(weights.iter()) {
                let op = (w * 255.0 + 0.5).clamp(0.0, 255.0) as u32;
                let sa = (op as f32) * INV_255;
                *px = Self::blend_translucent_scalar(*px, sa, 1.0 - sa, sr_f, sg_f, sb_f);
            }
        } else {
            let brush_color = self.brush_color;
            let sr_f = self.sr_f;
            let sg_f = self.sg_f;
            let sb_f = self.sb_f;
            for (px, &w) in slice.iter_mut().zip(weights.iter()) {
                let op = (w * 255.0 + 0.5).clamp(0.0, 255.0) as u32;
                if op == 0 {
                    continue;
                }
                if op == 255 {
                    *px = brush_color;
                    continue;
                }
                let dest = *px;
                if dest >= 0xFF00_0000 {
                    let inv_op = 255 - op;
                    *px = lerp_opaque_swar(dest, s_rb * op + 0x0080_0080, sg * op + 128, inv_op);
                } else if dest < 0x0100_0000 {
                    *px = (op << 24) | s_rgb;
                } else {
                    let sa = (op as f32) * INV_255;
                    *px = Self::blend_translucent_scalar(dest, sa, 1.0 - sa, sr_f, sg_f, sb_f);
                }
            }
        }
    }
}

struct NormalTranslucentSrcSink<'a> {
    pixels: &'a mut [u32],
    s_rgb: u32,
    sa_raw: u32,
    sr: u32,
    sg: u32,
    sb: u32,
    sr_f: f32,
    sg_f: f32,
    sb_f: f32,
    sa_scale: f32,
    hard_op: u32,
    hard_trans_pixel: u32,
    hard_inv_w16: u32,
    hard_sr_w16: u32,
    hard_sg_w16: u32,
    hard_sb_w16: u32,
    hard_sa: f32,
    hard_oma: f32,
}

impl<'a> NormalTranslucentSrcSink<'a> {
    #[inline(always)]
    fn new(
        pixels: &'a mut [u32],
        brush_color: u32,
        sa_raw: u8,
        sr: u8,
        sg: u8,
        sb: u8,
        op_flow: f32,
    ) -> Self {
        let sa_u32 = sa_raw as u32;
        let hard_op = round_clamp_u8(op_flow * 255.0) as u32;
        let sa_num = sa_u32 * hard_op;
        let out_a = div255_round(sa_num);
        let s_rgb = brush_color & 0x00FF_FFFF;
        let w16 = ((sa_num << 16) + 32512) / 65025;
        let inv_w16 = 65536 - w16;
        let sr_u32 = sr as u32;
        let sg_u32 = sg as u32;
        let sb_u32 = sb as u32;
        let sa_scale = (sa_u32 as f32) * INV_65025;
        let hard_sa = (sa_num as f32) * INV_65025;
        Self {
            pixels,
            s_rgb,
            sa_raw: sa_u32,
            sr: sr_u32,
            sg: sg_u32,
            sb: sb_u32,
            sr_f: sr as f32,
            sg_f: sg as f32,
            sb_f: sb as f32,
            sa_scale,
            hard_op,
            hard_trans_pixel: (out_a << 24) | s_rgb,
            hard_inv_w16: inv_w16,
            hard_sr_w16: sr_u32 * w16 + 32768,
            hard_sg_w16: sg_u32 * w16 + 32768,
            hard_sb_w16: sb_u32 * w16 + 32768,
            hard_sa,
            hard_oma: 1.0 - hard_sa,
        }
    }
}

impl DabSink for NormalTranslucentSrcSink<'_> {
    #[inline(always)]
    fn apply_hard_span(&mut self, row_offset: usize, x0: usize, x1: usize) {
        if self.hard_op == 0 {
            return;
        }
        let slice = &mut self.pixels[row_offset + x0..=row_offset + x1];
        let (and_a, or_a) = classify_alpha_span(slice);
        let inv_w16 = self.hard_inv_w16;
        let sr_w16 = self.hard_sr_w16;
        let sg_w16 = self.hard_sg_w16;
        let sb_w16 = self.hard_sb_w16;
        let trans_pixel = self.hard_trans_pixel;

        if and_a >= 0xFF00_0000 {
            for px in slice.iter_mut() {
                let dest = *px;
                let nr = (((dest >> 16) & 0xFF) * inv_w16 + sr_w16) >> 16;
                let ng = (((dest >> 8) & 0xFF) * inv_w16 + sg_w16) >> 16;
                let nb = ((dest & 0xFF) * inv_w16 + sb_w16) >> 16;
                *px = 0xFF00_0000 | (nr << 16) | (ng << 8) | nb;
            }
        } else if or_a < 0x0100_0000 {
            slice.fill(trans_pixel);
        } else if and_a >= 0x0100_0000 {
            let sa = self.hard_sa;
            let oma = self.hard_oma;
            let sr_f = self.sr_f;
            let sg_f = self.sg_f;
            let sb_f = self.sb_f;
            for px in slice.iter_mut() {
                *px = NormalOpaqueSrcSink::blend_translucent_scalar(*px, sa, oma, sr_f, sg_f, sb_f);
            }
        } else {
            let sa = self.hard_sa;
            let oma = self.hard_oma;
            let sr_f = self.sr_f;
            let sg_f = self.sg_f;
            let sb_f = self.sb_f;
            for px in slice.iter_mut() {
                let dest = *px;
                if dest >= 0xFF00_0000 {
                    let nr = (((dest >> 16) & 0xFF) * inv_w16 + sr_w16) >> 16;
                    let ng = (((dest >> 8) & 0xFF) * inv_w16 + sg_w16) >> 16;
                    let nb = ((dest & 0xFF) * inv_w16 + sb_w16) >> 16;
                    *px = 0xFF00_0000 | (nr << 16) | (ng << 8) | nb;
                } else if dest < 0x0100_0000 {
                    *px = trans_pixel;
                } else {
                    *px = NormalOpaqueSrcSink::blend_translucent_scalar(dest, sa, oma, sr_f, sg_f, sb_f);
                }
            }
        }
    }

    #[inline(always)]
    fn apply_weight_span(&mut self, row_offset: usize, x0: usize, weights: &[f32]) {
        let slice = &mut self.pixels[row_offset + x0..row_offset + x0 + weights.len()];
        let (and_a, or_a) = classify_alpha_span(slice);
        let sa_raw = self.sa_raw;
        let sr = self.sr;
        let sg = self.sg;
        let sb = self.sb;
        let s_rgb = self.s_rgb;

        if and_a >= 0xFF00_0000 {
            // 100% branchless opaque-dest Q16 loop
            let sa_scale_q16 = (sa_raw as f32) * (65536.0 / 65025.0);
            for (px, &w) in slice.iter_mut().zip(weights.iter()) {
                let op = (w * 255.0 + 0.5).clamp(0.0, 255.0) as u32;
                let w16 = ((op as f32) * sa_scale_q16 + 0.5) as u32;
                let inv_w16 = 65536 - w16;
                let dest = *px;
                let nr = (((dest >> 16) & 0xFF) * inv_w16 + sr * w16 + 32768) >> 16;
                let ng = (((dest >> 8) & 0xFF) * inv_w16 + sg * w16 + 32768) >> 16;
                let nb = ((dest & 0xFF) * inv_w16 + sb * w16 + 32768) >> 16;
                *px = 0xFF00_0000 | (nr << 16) | (ng << 8) | nb;
            }
        } else if or_a < 0x0100_0000 {
            // 100% branchless transparent-dest loop
            for (px, &w) in slice.iter_mut().zip(weights.iter()) {
                let op = (w * 255.0 + 0.5).clamp(0.0, 255.0) as u32;
                let out_a = div255_round(sa_raw * op);
                let d = *px;
                let painted = (out_a << 24) | s_rgb;
                *px = if op == 0 { d } else { painted };
            }
        } else if and_a >= 0x0100_0000 {
            // 100% branchless translucent-dest loop
            let sa_scale = self.sa_scale;
            let sr_f = self.sr_f;
            let sg_f = self.sg_f;
            let sb_f = self.sb_f;
            for (px, &w) in slice.iter_mut().zip(weights.iter()) {
                let op = (w * 255.0 + 0.5).clamp(0.0, 255.0) as u32;
                let sa = (op as f32) * sa_scale;
                *px = NormalOpaqueSrcSink::blend_translucent_scalar(*px, sa, 1.0 - sa, sr_f, sg_f, sb_f);
            }
        } else {
            let sa_scale = self.sa_scale;
            let sa_scale_q16 = (sa_raw as f32) * (65536.0 / 65025.0);
            let sr_f = self.sr_f;
            let sg_f = self.sg_f;
            let sb_f = self.sb_f;
            for (px, &w) in slice.iter_mut().zip(weights.iter()) {
                let op = (w * 255.0 + 0.5).clamp(0.0, 255.0) as u32;
                if op == 0 {
                    continue;
                }
                let dest = *px;
                if dest >= 0xFF00_0000 {
                    let w16 = ((op as f32) * sa_scale_q16 + 0.5) as u32;
                    let inv_w16 = 65536 - w16;
                    let nr = (((dest >> 16) & 0xFF) * inv_w16 + sr * w16 + 32768) >> 16;
                    let ng = (((dest >> 8) & 0xFF) * inv_w16 + sg * w16 + 32768) >> 16;
                    let nb = ((dest & 0xFF) * inv_w16 + sb * w16 + 32768) >> 16;
                    *px = 0xFF00_0000 | (nr << 16) | (ng << 8) | nb;
                } else if dest < 0x0100_0000 {
                    let out_a = div255_round(sa_raw * op);
                    *px = (out_a << 24) | s_rgb;
                } else {
                    let sa = (op as f32) * sa_scale;
                    *px = NormalOpaqueSrcSink::blend_translucent_scalar(dest, sa, 1.0 - sa, sr_f, sg_f, sb_f);
                }
            }
        }
    }
}

struct EraserSink<'a> {
    pixels: &'a mut [u32],
    hard_inv_w16: u32,
}

impl<'a> EraserSink<'a> {
    #[inline(always)]
    fn new(pixels: &'a mut [u32], op_flow: f32) -> Self {
        let hard_inv_w16 = weight_to_q16(1.0 - op_flow);
        Self {
            pixels,
            hard_inv_w16,
        }
    }
}

impl DabSink for EraserSink<'_> {
    #[inline(always)]
    fn apply_hard_span(&mut self, row_offset: usize, x0: usize, x1: usize) {
        let inv_w16 = self.hard_inv_w16;
        let slice = &mut self.pixels[row_offset + x0..=row_offset + x1];
        if inv_w16 == 0 {
            for px in slice.iter_mut() {
                *px &= 0x00FF_FFFF;
            }
        } else {
            for px in slice.iter_mut() {
                let d = *px;
                let na = ((d >> 24) * inv_w16 + 32768) >> 16;
                *px = (na << 24) | (d & 0x00FF_FFFF);
            }
        }
    }

    #[inline(always)]
    fn apply_weight_span(&mut self, row_offset: usize, x0: usize, weights: &[f32]) {
        let slice = &mut self.pixels[row_offset + x0..row_offset + x0 + weights.len()];
        for (px, &w) in slice.iter_mut().zip(weights.iter()) {
            let d = *px;
            let inv_w16 = ((1.0 - w).clamp(0.0, 1.0) * 65536.0 + 0.5) as u32;
            let na = ((d >> 24) * inv_w16 + 32768) >> 16;
            *px = (na << 24) | (d & 0x00FF_FFFF);
        }
    }
}

struct AlphaLockSink<'a> {
    pixels: &'a mut [u32],
    s_rgb: u32,
    sr: u32,
    sg: u32,
    sb: u32,
    hard_w16: u32,
    hard_inv_w16: u32,
    hard_sr_w16: u32,
    hard_sg_w16: u32,
    hard_sb_w16: u32,
}

impl<'a> AlphaLockSink<'a> {
    #[inline(always)]
    fn new(pixels: &'a mut [u32], brush_color: u32, sr: u8, sg: u8, sb: u8, op_flow: f32) -> Self {
        let hard_w16 = weight_to_q16(op_flow);
        let hard_inv_w16 = 65536 - hard_w16;
        let sr_u32 = sr as u32;
        let sg_u32 = sg as u32;
        let sb_u32 = sb as u32;
        Self {
            pixels,
            s_rgb: brush_color & 0x00FF_FFFF,
            sr: sr_u32,
            sg: sg_u32,
            sb: sb_u32,
            hard_w16,
            hard_inv_w16,
            hard_sr_w16: sr_u32 * hard_w16 + 32768,
            hard_sg_w16: sg_u32 * hard_w16 + 32768,
            hard_sb_w16: sb_u32 * hard_w16 + 32768,
        }
    }
}

impl DabSink for AlphaLockSink<'_> {
    #[inline(always)]
    fn apply_hard_span(&mut self, row_offset: usize, x0: usize, x1: usize) {
        let slice = &mut self.pixels[row_offset + x0..=row_offset + x1];
        if self.hard_w16 == 65536 {
            let s_rgb = self.s_rgb;
            for px in slice.iter_mut() {
                *px = (*px & 0xFF00_0000) | s_rgb;
            }
            return;
        }
        let inv_w16 = self.hard_inv_w16;
        let sr_w16 = self.hard_sr_w16;
        let sg_w16 = self.hard_sg_w16;
        let sb_w16 = self.hard_sb_w16;
        for px in slice.iter_mut() {
            let dest = *px;
            let nr = (((dest >> 16) & 0xFF) * inv_w16 + sr_w16) >> 16;
            let ng = (((dest >> 8) & 0xFF) * inv_w16 + sg_w16) >> 16;
            let nb = ((dest & 0xFF) * inv_w16 + sb_w16) >> 16;
            *px = (dest & 0xFF00_0000) | (nr << 16) | (ng << 8) | nb;
        }
    }

    #[inline(always)]
    fn apply_weight_span(&mut self, row_offset: usize, x0: usize, weights: &[f32]) {
        let slice = &mut self.pixels[row_offset + x0..row_offset + x0 + weights.len()];
        let sr = self.sr;
        let sg = self.sg;
        let sb = self.sb;
        for (px, &w) in slice.iter_mut().zip(weights.iter()) {
            let w16 = (w.clamp(0.0, 1.0) * 65536.0 + 0.5) as u32;
            let inv_w16 = 65536 - w16;
            let dest = *px;
            let nr = (((dest >> 16) & 0xFF) * inv_w16 + sr * w16 + 32768) >> 16;
            let ng = (((dest >> 8) & 0xFF) * inv_w16 + sg * w16 + 32768) >> 16;
            let nb = ((dest & 0xFF) * inv_w16 + sb * w16 + 32768) >> 16;
            *px = (dest & 0xFF00_0000) | (nr << 16) | (ng << 8) | nb;
        }
    }
}

struct MaskDabSink<'a> {
    mask: &'a mut [u8],
    mask_val: u8,
    target_u32: u32,
    hard_w16: u32,
    hard_inv_w16: u32,
    hard_target_w16: u32,
}

impl<'a> MaskDabSink<'a> {
    #[inline(always)]
    fn new(mask: &'a mut [u8], mask_val: u8, op_flow: f32) -> Self {
        let hard_w16 = weight_to_q16(op_flow);
        let hard_inv_w16 = 65536 - hard_w16;
        let target_u32 = mask_val as u32;
        Self {
            mask,
            mask_val,
            target_u32,
            hard_w16,
            hard_inv_w16,
            hard_target_w16: target_u32 * hard_w16 + 32768,
        }
    }
}

impl DabSink for MaskDabSink<'_> {
    #[inline(always)]
    fn apply_hard_span(&mut self, row_offset: usize, x0: usize, x1: usize) {
        let slice = &mut self.mask[row_offset + x0..=row_offset + x1];
        if self.hard_w16 == 65536 {
            slice.fill(self.mask_val);
            return;
        }
        let inv_w16 = self.hard_inv_w16;
        let target_w16 = self.hard_target_w16;
        for m in slice.iter_mut() {
            *m = (((*m as u32) * inv_w16 + target_w16) >> 16) as u8;
        }
    }

    #[inline(always)]
    fn apply_weight_span(&mut self, row_offset: usize, x0: usize, weights: &[f32]) {
        let slice = &mut self.mask[row_offset + x0..row_offset + x0 + weights.len()];
        let target_u32 = self.target_u32;
        for (m, &w) in slice.iter_mut().zip(weights.iter()) {
            let w16 = (w.clamp(0.0, 1.0) * 65536.0 + 0.5) as u32;
            let inv_w16 = 65536 - w16;
            *m = (((*m as u32) * inv_w16 + target_u32 * w16 + 32768) >> 16) as u8;
        }
    }
}

#[inline(always)]
fn circle_row_span(
    lx: f32,
    dy2: f32,
    r_sq: f32,
    clamp_min: usize,
    clamp_max: usize,
) -> Option<(usize, usize)> {
    let rem = r_sq - dy2;
    if !(rem >= 0.0) {
        return None;
    }
    let half = fast_sqrt_branchless(rem);
    let left_f = lx - 0.5 - half;
    let right_f = lx - 0.5 + half;
    if right_f < clamp_min as f32 || left_f > clamp_max as f32 {
        return None;
    }
    let mut lo = left_f.max(clamp_min as f32) as usize;
    let mut hi = (right_f.min(clamp_max as f32) as usize).saturating_add(1).min(clamp_max);
    while lo <= hi {
        let dx = lo as f32 + 0.5 - lx;
        if dx * dx + dy2 <= r_sq {
            break;
        }
        lo += 1;
    }
    if lo > hi {
        return None;
    }
    while hi > lo {
        let dx = hi as f32 + 0.5 - lx;
        if dx * dx + dy2 <= r_sq {
            break;
        }
        hi -= 1;
    }
    Some((lo, hi))
}

#[inline(always)]
fn chisel_row_span(
    params: &DabParams,
    dy: f32,
    dy_sin: f32,
    dy_cos: f32,
    r_sq: f32,
    clamp_min: usize,
    clamp_max: usize,
) -> Option<(usize, usize)> {
    let disc = params.chisel_a * r_sq - params.inv_chisel_ratio_sq * (dy * dy);
    if !(disc >= 0.0) {
        return None;
    }
    let center_dx = dy * params.chisel_b_neg_inv_a;
    let half_dx = fast_sqrt_branchless(disc) * params.chisel_inv_a;
    let left_f = params.lx - 0.5 + center_dx - half_dx;
    let right_f = params.lx - 0.5 + center_dx + half_dx;
    if right_f < clamp_min as f32 || left_f > clamp_max as f32 {
        return None;
    }
    let mut lo = left_f.max(clamp_min as f32) as usize;
    let mut hi = (right_f.min(clamp_max as f32) as usize).saturating_add(1).min(clamp_max);
    while lo <= hi {
        let dx = lo as f32 + 0.5 - params.lx;
        let rx = dx * params.cos_a + dy_sin;
        let ry_s = (-dx * params.sin_a + dy_cos) * params.inv_chisel_ratio;
        if rx * rx + ry_s * ry_s <= r_sq {
            break;
        }
        lo += 1;
    }
    if lo > hi {
        return None;
    }
    while hi > lo {
        let dx = hi as f32 + 0.5 - params.lx;
        let rx = dx * params.cos_a + dy_sin;
        let ry_s = (-dx * params.sin_a + dy_cos) * params.inv_chisel_ratio;
        if rx * rx + ry_s * ry_s <= r_sq {
            break;
        }
        hi -= 1;
    }
    Some((lo, hi))
}

#[inline(always)]
fn dispatch_dab_spans<S: DabSink>(
    params: &DabParams,
    width: usize,
    offset_x: i32,
    offset_y: i32,
    selection: &SelectionMask,
    sink: &mut S,
) {
    match (selection.active, params.is_chisel) {
        (false, false) => for_each_dab_spans::<false, false, S>(params, width, offset_x, offset_y, selection, sink),
        (false, true) => for_each_dab_spans::<false, true, S>(params, width, offset_x, offset_y, selection, sink),
        (true, false) => for_each_dab_spans::<true, false, S>(params, width, offset_x, offset_y, selection, sink),
        (true, true) => for_each_dab_spans::<true, true, S>(params, width, offset_x, offset_y, selection, sink),
    }
}

#[inline(always)]
fn sample_sel_row(sel_row: &[u8], px: usize, offset_x: i32) -> u8 {
    let doc_x = (px as i32 + offset_x).max(0) as usize;
    if doc_x < sel_row.len() {
        sel_row[doc_x]
    } else {
        0
    }
}

#[inline(always)]
fn fill_feather_weights_circle(
    w_buf: &mut [f32],
    base_dx: f32,
    dy2: f32,
    inner_radius: f32,
    inv_feather: f32,
    op_flow: f32,
) {
    for (i, w) in w_buf.iter_mut().enumerate() {
        let dx = base_dx + (i as f32);
        let d2 = dx * dx + dy2;
        let d = fast_sqrt_branchless(d2);
        let t = ((d - inner_radius) * inv_feather).clamp(0.0, 1.0);
        *w = cosine_falloff_fast(t) * op_flow;
    }
}

#[inline(always)]
fn fill_feather_weights_chisel(
    w_buf: &mut [f32],
    base_dx: f32,
    dy_sin: f32,
    dy_cos: f32,
    params: &DabParams,
) {
    let cos_a = params.cos_a;
    let sin_a = params.sin_a;
    let inv_cr = params.inv_chisel_ratio;
    let inner_radius = params.inner_radius;
    let inv_feather = params.inv_feather;
    let op_flow = params.op_flow;
    for (i, w) in w_buf.iter_mut().enumerate() {
        let dx = base_dx + (i as f32);
        let rx = dx * cos_a + dy_sin;
        let ry_s = (-dx * sin_a + dy_cos) * inv_cr;
        let d2 = rx * rx + ry_s * ry_s;
        let d = fast_sqrt_branchless(d2);
        let t = ((d - inner_radius) * inv_feather).clamp(0.0, 1.0);
        *w = cosine_falloff_fast(t) * op_flow;
    }
}

#[inline(always)]
fn apply_sel_weights(w_buf: &mut [f32], sel_row: &[u8], x: usize, offset_x: i32) -> bool {
    let n = w_buf.len();
    if offset_x >= 0 {
        let start = x + (offset_x as usize);
        if start >= sel_row.len() {
            return false;
        }
        let avail = (sel_row.len() - start).min(n);
        let sel_slice = &sel_row[start..start + avail];
        let mut any = 0u8;
        for &m in sel_slice {
            any |= m;
        }
        if any == 0 {
            return false;
        }
        for (w, &m) in w_buf[..avail].iter_mut().zip(sel_slice.iter()) {
            *w *= (m as f32) * INV_255;
        }
        for w in &mut w_buf[avail..] {
            *w = 0.0;
        }
        true
    } else {
        let mut any = 0u8;
        for (i, w) in w_buf.iter_mut().enumerate() {
            let m = sample_sel_row(sel_row, x + i, offset_x);
            any |= m;
            *w *= (m as f32) * INV_255;
        }
        any != 0
    }
}

#[inline(always)]
fn for_each_dab_spans<const SEL_ACTIVE: bool, const IS_CHISEL: bool, S: DabSink>(
    params: &DabParams,
    width: usize,
    offset_x: i32,
    offset_y: i32,
    selection: &SelectionMask,
    sink: &mut S,
) {
    if SEL_ACTIVE && (selection.width == 0 || selection.height == 0) {
        return;
    }

    let has_inner = !params.hard_only && params.inner_radius_sq > 0.0;
    let mut w_buf = [0.0f32; CHUNK];

    for py in params.min_y..=params.max_y {
        let dy = py as f32 + 0.5 - params.ly;
        let dy2 = dy * dy;
        let dy_sin = if IS_CHISEL { dy * params.sin_a } else { 0.0 };
        let dy_cos = if IS_CHISEL { dy * params.cos_a } else { 0.0 };

        let Some((row_min_x, mut row_max_x)) = (if IS_CHISEL {
            chisel_row_span(params, dy, dy_sin, dy_cos, params.radius_sq, params.min_x, params.max_x)
        } else {
            circle_row_span(params.lx, dy2, params.radius_sq, params.min_x, params.max_x)
        }) else {
            continue;
        };

        let sel_row: &[u8] = if SEL_ACTIVE {
            let doc_y = (py as i32 + offset_y).max(0) as usize;
            if doc_y >= selection.height {
                continue;
            }
            let start = doc_y * selection.width;
            let sr = &selection.mask[start..start + selection.width];
            if offset_x >= 0 {
                let ox = offset_x as usize;
                if row_min_x + ox >= sr.len() {
                    continue;
                }
                row_max_x = row_max_x.min(sr.len() - 1 - ox);
            }
            sr
        } else {
            &[]
        };

        let row_offset = py * width;

        let inner_span = if params.hard_only {
            Some((row_min_x, row_max_x))
        } else if has_inner {
            if IS_CHISEL {
                chisel_row_span(params, dy, dy_sin, dy_cos, params.inner_radius_sq, row_min_x, row_max_x)
            } else {
                circle_row_span(params.lx, dy2, params.inner_radius_sq, row_min_x, row_max_x)
            }
        } else {
            None
        };

        let apply_feather_range = |x_start: usize, x_end: usize, w_buf: &mut [f32; CHUNK], sink: &mut S| {
            let mut x = x_start;
            while x <= x_end {
                let n = (x_end - x + 1).min(CHUNK);
                let chunk = &mut w_buf[..n];
                let base_dx = x as f32 + 0.5 - params.lx;
                if SEL_ACTIVE {
                    // Check if selection is all-zero before doing sqrt+cosine work
                    if offset_x >= 0 {
                        let start = x + (offset_x as usize);
                        let sel_slice = &sel_row[start..start + n];
                        let mut any = 0u8;
                        let mut all_ff = 0xFFu8;
                        for &m in sel_slice {
                            any |= m;
                            all_ff &= m;
                        }
                        if any == 0 {
                            x += n;
                            continue;
                        }
                        if IS_CHISEL {
                            fill_feather_weights_chisel(chunk, base_dx, dy_sin, dy_cos, params);
                        } else {
                            fill_feather_weights_circle(
                                chunk,
                                base_dx,
                                dy2,
                                params.inner_radius,
                                params.inv_feather,
                                params.op_flow,
                            );
                        }
                        if all_ff != 255 {
                            for (w, &m) in chunk.iter_mut().zip(sel_slice.iter()) {
                                *w *= (m as f32) * INV_255;
                            }
                        }
                        sink.apply_weight_span(row_offset, x, chunk);
                    } else {
                        if IS_CHISEL {
                            fill_feather_weights_chisel(chunk, base_dx, dy_sin, dy_cos, params);
                        } else {
                            fill_feather_weights_circle(
                                chunk,
                                base_dx,
                                dy2,
                                params.inner_radius,
                                params.inv_feather,
                                params.op_flow,
                            );
                        }
                        if apply_sel_weights(chunk, sel_row, x, offset_x) {
                            sink.apply_weight_span(row_offset, x, chunk);
                        }
                    }
                } else {
                    if IS_CHISEL {
                        fill_feather_weights_chisel(chunk, base_dx, dy_sin, dy_cos, params);
                    } else {
                        fill_feather_weights_circle(
                            chunk,
                            base_dx,
                            dy2,
                            params.inner_radius,
                            params.inv_feather,
                            params.op_flow,
                        );
                    }
                    sink.apply_weight_span(row_offset, x, chunk);
                }
                x += n;
            }
        };

        match inner_span {
            Some((ix0, ix1)) => {
                if row_min_x < ix0 {
                    apply_feather_range(row_min_x, ix0 - 1, &mut w_buf, sink);
                }
                if SEL_ACTIVE {
                    let mut x = ix0;
                    while x <= ix1 {
                        let n = (ix1 - x + 1).min(CHUNK);
                        if offset_x >= 0 {
                            let start = x + (offset_x as usize);
                            let sel_slice = &sel_row[start..start + n];
                            let mut any = 0u8;
                            let mut all_ff = 0xFFu8;
                            for &m in sel_slice {
                                any |= m;
                                all_ff &= m;
                            }
                            if any == 0 {
                                x += n;
                                continue;
                            }
                            if all_ff == 255 {
                                sink.apply_hard_span(row_offset, x, x + n - 1);
                            } else {
                                let chunk = &mut w_buf[..n];
                                for (w, &m) in chunk.iter_mut().zip(sel_slice.iter()) {
                                    *w = params.op_flow * ((m as f32) * INV_255);
                                }
                                sink.apply_weight_span(row_offset, x, chunk);
                            }
                        } else {
                            let chunk = &mut w_buf[..n];
                            chunk.fill(params.op_flow);
                            if apply_sel_weights(chunk, sel_row, x, offset_x) {
                                sink.apply_weight_span(row_offset, x, chunk);
                            }
                        }
                        x += n;
                    }
                } else {
                    sink.apply_hard_span(row_offset, ix0, ix1);
                }
                if ix1 < row_max_x {
                    apply_feather_range(ix1 + 1, row_max_x, &mut w_buf, sink);
                }
            }
            None => {
                apply_feather_range(row_min_x, row_max_x, &mut w_buf, sink);
            }
        }
    }
}

/// Color picker (eyedropper) from document or specific layer.
pub fn eyedropper(
    doc: &Document,
    x: usize,
    y: usize,
    sample_merged: bool,
    layer_id: Option<u64>,
) -> Option<u32> {
    if x >= doc.width || y >= doc.height {
        return None;
    }

    if sample_merged {
        let mut buf = [0u32; 1];
        doc.render_region(Rect::new(x as i32, y as i32, 1, 1), &mut buf, 1);
        Some(buf[0])
    } else if let Some(id) = layer_id {
        let layer = doc.get_layer(id)?;
        if let LayerKind::Raster(ref raster) = layer.kind {
            raster.pixel_at(x as i32, y as i32)
        } else {
            None
        }
    } else {
        None
    }
}

/// Bounded scanline flood fill (zero recursion).
pub fn bucket_fill(
    raster: &mut RasterLayer,
    start_x: usize,
    start_y: usize,
    fill_color: u32,
    tolerance: u8,
    selection: &SelectionMask,
) -> Result<(), BatikError> {
    if raster.pixel_lock {
        return Err(BatikError::LayerLocked);
    }
    if start_x >= raster.width || start_y >= raster.height {
        return Ok(());
    }

    let target_color = raster.pixels[start_y * raster.width + start_x];
    if target_color == fill_color && tolerance == 0 {
        return Ok(());
    }

    let (ta, tr, tg, tb) = split_argb(target_color);
    let matches = |c: u32| -> bool {
        let (a, r, g, b) = split_argb(c);
        let da = (a as i16 - ta as i16).abs();
        let dr = (r as i16 - tr as i16).abs();
        let dg = (g as i16 - tg as i16).abs();
        let db = (b as i16 - tb as i16).abs();
        da.max(dr).max(dg).max(db) <= (tolerance as i16)
    };

    let w = raster.width;
    let h = raster.height;
    if w == 0 || h == 0 || raster.pixels.len() < w * h {
        return Ok(());
    }

    let total = w.checked_mul(h).ok_or(BatikError::TooLarge)?;
    let mut visited = Vec::new();
    visited.try_reserve_exact(total).map_err(|_| BatikError::OutOfMemory)?;
    visited.resize(total, false);

    // Stack of spans: (x_left, x_right, y, direction_y)
    let mut stack: Vec<(usize, usize, usize, i8)> = Vec::new();

    // Find initial span
    let mut x1 = start_x;
    while x1 > 0 && matches(raster.pixels[start_y * w + (x1 - 1)]) {
        x1 -= 1;
    }
    let mut x2 = start_x;
    while x2 + 1 < w && matches(raster.pixels[start_y * w + (x2 + 1)]) {
        x2 += 1;
    }

    stack.push((x1, x2, start_y, 1));
    stack.push((x1, x2, start_y, -1));

    while let Some((lx, rx, y, dy)) = stack.pop() {
        let row_start = y * w;
        for x in lx..=rx {
            let idx = row_start + x;
            if visited[idx] {
                continue;
            }
            visited[idx] = true;

            let doc_x = (x as i32 + raster.offset_x).max(0) as usize;
            let doc_y = (y as i32 + raster.offset_y).max(0) as usize;
            let m = selection.sample(doc_x, doc_y);
            if m == 0 {
                continue;
            }

            if raster.alpha_lock {
                let (da, _, _, _) = split_argb(raster.pixels[idx]);
                let (_, fr, fg, fb) = split_argb(fill_color);
                raster.pixels[idx] = pack_argb(da, fr, fg, fb);
            } else if m == 255 {
                raster.pixels[idx] = fill_color;
            } else {
                raster.pixels[idx] = blend_pixel(raster.pixels[idx], fill_color, BlendMode::Normal, 255, m);
            }
        }

        let next_y = y as isize + dy as isize;
        if next_y >= 0 && (next_y as usize) < h {
            let ny = next_y as usize;
            let mut x = lx;
            while x <= rx {
                if matches(raster.pixels[ny * w + x]) && !visited[ny * w + x] {
                    let mut nx1 = x;
                    while nx1 > 0 && matches(raster.pixels[ny * w + (nx1 - 1)]) && !visited[ny * w + (nx1 - 1)] {
                        nx1 -= 1;
                    }
                    let mut nx2 = x;
                    while nx2 + 1 < w && matches(raster.pixels[ny * w + (nx2 + 1)]) && !visited[ny * w + (nx2 + 1)] {
                        nx2 += 1;
                    }
                    stack.push((nx1, nx2, ny, dy));
                    if nx1 < lx || nx2 > rx {
                        stack.push((nx1, nx2, ny, -dy));
                    }
                    x = nx2 + 1;
                } else {
                    x += 1;
                }
            }
        }
    }

    Ok(())
}

/// Bounded scanline flood fill into layer mask buffer.
pub fn bucket_fill_mask(
    raster: &mut RasterLayer,
    start_x: usize,
    start_y: usize,
    fill_val: u8,
    tolerance: u8,
    selection: &SelectionMask,
) -> Result<(), BatikError> {
    if raster.pixel_lock {
        return Err(BatikError::LayerLocked);
    }
    let Some(ref mut mask) = raster.mask else {
        return Ok(());
    };
    if start_x >= raster.width || start_y >= raster.height {
        return Ok(());
    }
    let w = raster.width;
    let h = raster.height;
    if w == 0 || h == 0 || mask.len() < w * h {
        return Ok(());
    }
    let target_val = mask[start_y * w + start_x];
    if target_val == fill_val && tolerance == 0 {
        return Ok(());
    }
    let matches = |val: u8| -> bool {
        (val as i16 - target_val as i16).abs() <= (tolerance as i16)
    };
    let total = w.checked_mul(h).ok_or(BatikError::TooLarge)?;
    let mut visited = alloc::vec::Vec::new();
    visited.try_reserve_exact(total).map_err(|_| BatikError::OutOfMemory)?;
    visited.resize(total, false);
    let mut stack: alloc::vec::Vec<(usize, usize, usize, i8)> = alloc::vec::Vec::new();
    let mut x1 = start_x;
    while x1 > 0 && matches(mask[start_y * w + (x1 - 1)]) {
        x1 -= 1;
    }
    let mut x2 = start_x;
    while x2 + 1 < w && matches(mask[start_y * w + (x2 + 1)]) {
        x2 += 1;
    }
    stack.push((x1, x2, start_y, 1));
    stack.push((x1, x2, start_y, -1));
    while let Some((lx, rx, y, dy)) = stack.pop() {
        let row_start = y * w;
        for x in lx..=rx {
            let idx = row_start + x;
            if visited[idx] {
                continue;
            }
            visited[idx] = true;
            let doc_x = (x as i32 + raster.offset_x).max(0) as usize;
            let doc_y = (y as i32 + raster.offset_y).max(0) as usize;
            let m = selection.sample(doc_x, doc_y);
            if m == 0 {
                continue;
            }
            if m == 255 {
                mask[idx] = fill_val;
            } else {
                let cur = mask[idx] as f32;
                let w = m as f32 / 255.0;
                let res = cur + w * (fill_val as f32 - cur);
                mask[idx] = round_clamp_u8(res);
            }
        }
        let next_y = y as isize + dy as isize;
        if next_y >= 0 && (next_y as usize) < h {
            let ny = next_y as usize;
            let mut x = lx;
            while x <= rx {
                if matches(mask[ny * w + x]) && !visited[ny * w + x] {
                    let mut nx1 = x;
                    while nx1 > 0 && matches(mask[ny * w + (nx1 - 1)]) && !visited[ny * w + (nx1 - 1)] {
                        nx1 -= 1;
                    }
                    let mut nx2 = x;
                    while nx2 + 1 < w && matches(mask[ny * w + (nx2 + 1)]) && !visited[ny * w + (nx2 + 1)] {
                        nx2 += 1;
                    }
                    stack.push((nx1, nx2, ny, dy));
                    if nx1 < lx || nx2 > rx {
                        stack.push((nx1, nx2, ny, -dy));
                    }
                    x = nx2 + 1;
                } else {
                    x += 1;
                }
            }
        }
    }
    Ok(())
}

