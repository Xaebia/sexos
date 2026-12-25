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
            dispatch_dab_pixels(&params, width, offset_x, offset_y, selection, |idx, dab_weight| {
                let (da, dr, dg, db) = split_argb(pixels[idx]);
                let new_a = round_clamp_u8(da as f32 * (1.0 - dab_weight));
                pixels[idx] = pack_argb(new_a, dr, dg, db);
            });
        } else if raster.alpha_lock {
            let sr_f = sr as f32;
            let sg_f = sg as f32;
            let sb_f = sb as f32;
            dispatch_dab_pixels(&params, width, offset_x, offset_y, selection, |idx, dab_weight| {
                let (da, dr, dg, db) = split_argb(pixels[idx]);
                let nr = round_clamp_u8(dr as f32 + dab_weight * (sr_f - dr as f32));
                let ng = round_clamp_u8(dg as f32 + dab_weight * (sg_f - dg as f32));
                let nb = round_clamp_u8(db as f32 + dab_weight * (sb_f - db as f32));
                pixels[idx] = pack_argb(da, nr, ng, nb);
            });
        } else {
            let sa_base = sa_raw as f32 * INV_255;
            let sr_f = sr as f32;
            let sg_f = sg as f32;
            let sb_f = sb as f32;
            dispatch_dab_pixels(&params, width, offset_x, offset_y, selection, |idx, dab_weight| {
                let brush_opacity_u8 = round_clamp_u8(dab_weight * 255.0);
                if brush_opacity_u8 == 0 {
                    return;
                }
                if brush_opacity_u8 == 255 && sa_raw == 255 {
                    pixels[idx] = brush_color;
                    return;
                }
                let dest = pixels[idx];
                let (ba_raw, br_raw, bg_raw, bb_raw) = split_argb(dest);
                if ba_raw == 0 {
                    let out_a = if sa_raw == 255 {
                        brush_opacity_u8
                    } else {
                        round_clamp_u8(sa_raw as f32 * (brush_opacity_u8 as f32 * INV_255))
                    };
                    pixels[idx] = pack_argb(out_a, sr, sg, sb);
                    return;
                }
                let sa = sa_base * (brush_opacity_u8 as f32 * INV_255);
                if ba_raw == 255 {
                    let nr = round_clamp_u8(br_raw as f32 + sa * (sr_f - br_raw as f32));
                    let ng = round_clamp_u8(bg_raw as f32 + sa * (sg_f - bg_raw as f32));
                    let nb = round_clamp_u8(bb_raw as f32 + sa * (sb_f - bb_raw as f32));
                    pixels[idx] = pack_argb(255, nr, ng, nb);
                    return;
                }
                let ba = ba_raw as f32 * INV_255;
                let oma = 1.0 - sa;
                let ra = sa + ba * oma;
                if ra <= 0.0 {
                    pixels[idx] = 0;
                    return;
                }
                let inv_ra = 1.0 / ra;
                let w_s = sa * inv_ra;
                let w_b = (oma * ba) * inv_ra;
                let nr = round_clamp_u8(w_s * sr_f + w_b * (br_raw as f32));
                let ng = round_clamp_u8(w_s * sg_f + w_b * (bg_raw as f32));
                let nb = round_clamp_u8(w_s * sb_f + w_b * (bb_raw as f32));
                let na = round_clamp_u8(ra * 255.0);
                pixels[idx] = pack_argb(na, nr, ng, nb);
            });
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

        let target = mask_val as f32;
        dispatch_dab_pixels(&params, width, offset_x, offset_y, selection, |idx, dab_weight| {
            let cur = mask[idx] as f32;
            mask[idx] = round_clamp_u8(cur + dab_weight * (target - cur));
        });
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

        let is_chisel = self.brush.chisel_ratio < 0.99 && self.brush.chisel_ratio > 0.01;
        let (cos_a, sin_a, inv_chisel_ratio) = if is_chisel {
            (
                libm::cosf(self.brush.chisel_angle),
                libm::sinf(self.brush.chisel_angle),
                1.0 / self.brush.chisel_ratio,
            )
        } else {
            (1.0, 0.0, 1.0)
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
            op_flow,
        })
    }
}

const INV_255: f32 = 1.0 / 255.0;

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
    op_flow: f32,
}

#[inline(always)]
fn round_clamp_u8(x: f32) -> u8 {
    (x + 0.5).clamp(0.0, 255.0) as u8
}

#[inline(always)]
fn fast_sqrtf(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let half_x = 0.5 * x;
    let mut y = f32::from_bits(0x5f37_5a86 - (x.to_bits() >> 1));
    y = y * (1.5 - half_x * y * y);
    y = y * (1.5 - half_x * y * y);
    x * y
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
fn dispatch_dab_pixels<F>(
    params: &DabParams,
    width: usize,
    offset_x: i32,
    offset_y: i32,
    selection: &SelectionMask,
    apply: F,
) where
    F: FnMut(usize, f32),
{
    if selection.active {
        for_each_dab_pixel::<true, F>(params, width, offset_x, offset_y, selection, apply);
    } else {
        for_each_dab_pixel::<false, F>(params, width, offset_x, offset_y, selection, apply);
    }
}

#[inline(always)]
fn for_each_dab_pixel<const SEL_ACTIVE: bool, F>(
    params: &DabParams,
    width: usize,
    offset_x: i32,
    offset_y: i32,
    selection: &SelectionMask,
    mut apply: F,
) where
    F: FnMut(usize, f32),
{
    if SEL_ACTIVE && (selection.width == 0 || selection.height == 0) {
        return;
    }

    for py in params.min_y..=params.max_y {
        let dy = py as f32 + 0.5 - params.ly;
        let dy2 = dy * dy;
        if !params.is_chisel && dy2 > params.radius_sq {
            continue;
        }

        let sel_row: &[u8] = if SEL_ACTIVE {
            let doc_y = (py as i32 + offset_y).max(0) as usize;
            if doc_y >= selection.height {
                continue;
            }
            let start = doc_y * selection.width;
            &selection.mask[start..start + selection.width]
        } else {
            &[]
        };

        let dy_sin = dy * params.sin_a;
        let dy_cos = dy * params.cos_a;
        let row_offset = py * width;

        for px in params.min_x..=params.max_x {
            let dx = px as f32 + 0.5 - params.lx;
            let d2 = if params.is_chisel {
                let rx = dx * params.cos_a + dy_sin;
                let ry_scaled = (-dx * params.sin_a + dy_cos) * params.inv_chisel_ratio;
                rx * rx + ry_scaled * ry_scaled
            } else {
                dx * dx + dy2
            };
            if d2 > params.radius_sq {
                continue;
            }

            let mask_factor = if SEL_ACTIVE {
                let doc_x = (px as i32 + offset_x).max(0) as usize;
                let m = if doc_x < sel_row.len() { sel_row[doc_x] } else { 0 };
                if m == 0 {
                    continue;
                }
                m as f32 * INV_255
            } else {
                1.0
            };

            let falloff = if params.hard_only || d2 <= params.inner_radius_sq {
                1.0
            } else {
                let d = fast_sqrtf(d2);
                let t = ((d - params.inner_radius) * params.inv_feather).clamp(0.0, 1.0);
                cosine_falloff_fast(t)
            };

            let dab_weight = falloff * params.op_flow * mask_factor;
            if dab_weight <= 0.0 {
                continue;
            }

            apply(row_offset + px, dab_weight);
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

