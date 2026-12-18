//! Magnifier and colour filters: the Shell chooses, Display draws.
//!
//! Accessibility views that every program gets without knowing about them,
//! the way GNOME's zoom and Windows' colour filters work: Display transforms
//! the finished frame on its way to the screen, after composition and before
//! night light. Screenshots and screen capture keep the plain frame.
//!
//! The Shell sends `OP_ACCESS_VIEW` with the zoom and the filter. The zoom
//! follows the pointer proportionally: the pointer stays where it is on the
//! glass, and moving it to a screen edge shows that edge of the desktop.

use core::sync::atomic::{AtomicU16, AtomicU32, AtomicU8, Ordering};

/// Shell -> Display. arg0 = zoom in quarters (4 = 1x .. 32 = 8x), arg1 = filter,
/// arg2 = cursor scale percentage (0 = keep current, 100..=400 = explicit %).
pub const OP_ACCESS_VIEW: u64 = 0x2DD;

/// Zoom is kept in quarter steps.
pub const ZOOM_ONE: u8 = 4;
pub const ZOOM_MAX: u8 = 32;
/// One zoom key press: a quarter below 2x, a half up to 4x, then whole steps.
pub fn zoom_step(zoom: u8, up: bool) -> u8 {
    let step = if zoom < 8 || (zoom == 8 && !up) { 1 } else if zoom < 16 || (zoom == 16 && !up) { 2 } else { 4 };
    if up { zoom.saturating_add(step).min(ZOOM_MAX) } else { zoom.saturating_sub(step).max(ZOOM_ONE) }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Filter {
    None = 0,
    /// Stretched contrast and saturation: dim text gets darker, light gets lighter.
    HighContrast = 1,
    /// Inverted lightness keeping hues (Plasma's "invert", macOS "smart invert").
    Inverted = 2,
    Grayscale = 3,
    /// Red/green colour blindness aid (daltonize): shifts lost red/green
    /// difference into lightness and blue.
    RedGreen = 4,
    /// Blue/yellow colour blindness aid.
    BlueYellow = 5,
}
pub const FILTERS: [(&str, Filter); 6] = [
    ("Off", Filter::None),
    ("High contrast", Filter::HighContrast),
    ("Inverted", Filter::Inverted),
    ("Grayscale", Filter::Grayscale),
    ("Red-green aid", Filter::RedGreen),
    ("Blue-yellow aid", Filter::BlueYellow),
];
impl Filter {
    pub fn from_index(index: u64) -> Option<Self> { FILTERS.get(index as usize).map(|f| f.1) }
    pub fn name(self) -> &'static str { FILTERS[self as usize].0 }
}

static ZOOM: AtomicU8 = AtomicU8::new(ZOOM_ONE);
static FILTER: AtomicU8 = AtomicU8::new(0);
static CURSOR_SCALE_PCT: AtomicU16 = AtomicU16::new(100);
/// What the frame on screen was drawn with: zoom, filter, pointer x, y.
static PUBLISHED: AtomicU32 = AtomicU32::new(ZOOM_ONE as u32);
static POINTER: AtomicU32 = AtomicU32::new(0);

/// Takes a new view; false (and no change) when either value is out of range.
pub fn set(zoom: u64, filter: u64) -> bool {
    if !(ZOOM_ONE as u64..=ZOOM_MAX as u64).contains(&zoom) || Filter::from_index(filter).is_none() { return false; }
    ZOOM.store(zoom as u8, Ordering::Relaxed);
    FILTER.store(filter as u8, Ordering::Relaxed);
    true
}
/// Sets cursor scale percentage (`100..=400`); false when out of range.
pub fn set_cursor_scale(pct: u64) -> bool {
    if !(100..=400).contains(&pct) { return false; }
    CURSOR_SCALE_PCT.store(pct as u16, Ordering::Relaxed);
    true
}
pub fn cursor_scale() -> u16 { CURSOR_SCALE_PCT.load(Ordering::Relaxed).clamp(100, 400) }
pub fn zoom() -> u8 { ZOOM.load(Ordering::Relaxed) }
pub fn filter() -> Filter { Filter::from_index(FILTER.load(Ordering::Relaxed) as u64).unwrap_or(Filter::None) }
/// True while the output is not a plain copy of the frame.
pub fn active() -> bool { zoom() != ZOOM_ONE || filter() != Filter::None }

/// Display notes where the pointer is each time it draws it.
pub fn set_pointer(x: usize, y: usize) {
    POINTER.store((x.min(0xFFFF) as u32) << 16 | y.min(0xFFFF) as u32, Ordering::Relaxed);
}
pub fn pointer() -> (usize, usize) {
    let p = POINTER.load(Ordering::Relaxed);
    ((p >> 16) as usize, (p & 0xFFFF) as usize)
}

/// True once after anything that moves or recolours every output pixel
/// changed: the publisher then writes the whole frame again instead of only
/// the spans that differ from the previous frame.
pub fn take_change() -> bool {
    let z = zoom();
    // Under zoom the pointer moves the view, so pointer motion is a change too.
    let pointer = if z != ZOOM_ONE { POINTER.load(Ordering::Relaxed) as u64 } else { 0 };
    let now = (z as u32 | (FILTER.load(Ordering::Relaxed) as u32) << 8) ^ (pointer as u32).rotate_left(16);
    PUBLISHED.swap(now, Ordering::Relaxed) != now
}

/// The zoomed view: output pixel (x, y) shows source pixel
/// (`origin + x * step`) in 16.16 fixed point per axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct View { pub origin_x: u32, pub origin_y: u32, pub step: u32 }

/// Where the view sits for a `w` x `h` screen with the pointer at `(px, py)`.
/// The pointer's screen position shows the pointer's desktop position, so the
/// point under the pointer never jumps when zoom changes.
pub fn view(zoom: u8, w: usize, h: usize, px: usize, py: usize) -> View {
    let zoom = zoom.clamp(ZOOM_ONE, ZOOM_MAX) as u64;
    let step = ((ZOOM_ONE as u64) << 16) / zoom;
    let axis = |p: usize, len: usize| -> u32 {
        let p = p.min(len.saturating_sub(1)) as u64;
        // origin = p * (1 - 1/z), in 16.16.
        ((p << 16) - p * step) as u32
    };
    View { origin_x: axis(px, w), origin_y: axis(py, h), step: step as u32 }
}
impl View {
    #[inline]
    pub fn source_x(&self, x: usize) -> usize { ((self.origin_x as u64 + x as u64 * self.step as u64) >> 16) as usize }
    #[inline]
    pub fn source_y(&self, y: usize) -> usize { ((self.origin_y as u64 + y as u64 * self.step as u64) >> 16) as usize }
}

#[inline]
fn channels(p: u32) -> (i32, i32, i32) { ((p >> 16 & 0xFF) as i32, (p >> 8 & 0xFF) as i32, (p & 0xFF) as i32) }
#[inline]
fn pack(r: i32, g: i32, b: i32) -> u32 {
    (r.clamp(0, 255) as u32) << 16 | (g.clamp(0, 255) as u32) << 8 | b.clamp(0, 255) as u32
}
/// Rec. 709 luma, 0..=255.
#[inline]
fn luma(r: i32, g: i32, b: i32) -> i32 { (r * 54 + g * 183 + b * 19) >> 8 }

#[inline(always)]
fn apply_high_contrast_rgb(r: i32, g: i32, b: i32) -> u32 {
    // Contrast x2 around mid grey, then saturation x1.5 around luma.
    let s = |c: i32| (c - 128) * 2 + 128;
    let (r, g, b) = (s(r).clamp(0, 255), s(g).clamp(0, 255), s(b).clamp(0, 255));
    let y = luma(r, g, b);
    let t = |c: i32| y + ((c - y) * 3 >> 1);
    pack(t(r), t(g), t(b))
}

#[inline(always)]
fn apply_inverted_rgb(r: i32, g: i32, b: i32) -> u32 {
    // Fast bitwise involution when neutral gray (ir == ig == ib => y == ir => 2*y - ir == 255 - r).
    if r == g && g == b {
        let inv = (255 - r) as u32;
        return (inv << 16) | (inv << 8) | inv;
    }
    // Invert lightness, keep hue: invert, then rotate hue 180 degrees
    // by reflecting each channel about the pixel's grey level.
    let (ir, ig, ib) = (255 - r, 255 - g, 255 - b);
    let y = luma(ir, ig, ib);
    pack(2 * y - ir, 2 * y - ig, 2 * y - ib)
}

#[inline(always)]
fn apply_grayscale_rgb(r: i32, g: i32, b: i32) -> u32 {
    let y = luma(r, g, b) as u32;
    (y << 16) | (y << 8) | y
}

#[inline(always)]
fn apply_red_green_rgb(r: i32, g: i32, b: i32) -> u32 {
    // Simulate deuteranopia (Viénot 1999, LMS-free approximation),
    // then move the lost difference into lightness and blue.
    let sim_r = (r * 160 + g * 96) >> 8;
    let sim_g = (r * 179 + g * 77) >> 8;
    let (er, eg) = (r - sim_r, g - sim_g);
    pack(r, g + (er * 179 >> 8), b + ((er * 179 + eg * 179) >> 8))
}

#[inline(always)]
fn apply_blue_yellow_rgb(r: i32, g: i32, b: i32) -> u32 {
    // Simulate tritanopia, then move the lost difference into red and green.
    let sim_g = (g * 179 + b * 77) >> 8;
    let sim_b = (g * 120 + b * 136) >> 8;
    let (eg, eb) = (g - sim_g, b - sim_b);
    pack(r + ((eg * 179 + eb * 179) >> 8), g + (eb * 179 >> 8), b)
}

/// One XRGB pixel through `filter`.
#[inline]
pub fn apply(pixel: u32, filter: Filter) -> u32 {
    let (r, g, b) = channels(pixel);
    match filter {
        Filter::None => pixel & 0x00FF_FFFF,
        Filter::HighContrast => apply_high_contrast_rgb(r, g, b),
        Filter::Inverted => apply_inverted_rgb(r, g, b),
        Filter::Grayscale => apply_grayscale_rgb(r, g, b),
        Filter::RedGreen => apply_red_green_rgb(r, g, b),
        Filter::BlueYellow => apply_blue_yellow_rgb(r, g, b),
    }
}

#[inline(always)]
fn transform_span_with<const PRESERVE_ALPHA: bool>(pixels: &mut [u32], mut f: impl FnMut(i32, i32, i32) -> u32) {
    for px in pixels.iter_mut() {
        let a = if PRESERVE_ALPHA { *px & 0xFF00_0000 } else { 0 };
        let (r, g, b) = channels(*px);
        *px = a | f(r, g, b);
    }
}

#[inline(always)]
fn apply_span_inner<const PRESERVE_ALPHA: bool>(pixels: &mut [u32], filter: Filter) {
    match filter {
        Filter::None => {
            if !PRESERVE_ALPHA {
                for px in pixels.iter_mut() {
                    *px &= 0x00FF_FFFF;
                }
            }
        }
        Filter::HighContrast => transform_span_with::<PRESERVE_ALPHA>(pixels, apply_high_contrast_rgb),
        Filter::Inverted => {
            for px in pixels.iter_mut() {
                let p = *px;
                let a = if PRESERVE_ALPHA { p & 0xFF00_0000 } else { 0 };
                let (r, g, b) = channels(p);
                let rgb = if r == g && g == b {
                    (p ^ 0x00FF_FFFF) & 0x00FF_FFFF
                } else {
                    apply_inverted_rgb(r, g, b)
                };
                *px = a | rgb;
            }
        }
        Filter::Grayscale => transform_span_with::<PRESERVE_ALPHA>(pixels, apply_grayscale_rgb),
        Filter::RedGreen => transform_span_with::<PRESERVE_ALPHA>(pixels, apply_red_green_rgb),
        Filter::BlueYellow => transform_span_with::<PRESERVE_ALPHA>(pixels, apply_blue_yellow_rgb),
    }
}

/// Applies `filter` in-place across a scanline of XRGB pixels (filter dispatched once per span).
#[inline]
pub fn apply_span(pixels: &mut [u32], filter: Filter) {
    apply_span_inner::<false>(pixels, filter);
}

/// Applies `filter` in-place across a scanline while preserving the upper 8 alpha/X bits.
#[inline]
pub fn apply_span_argb(pixels: &mut [u32], filter: Filter) {
    apply_span_inner::<true>(pixels, filter);
}

/// Applies `filter` in-place over `(x, y, w, h)` in a strided XRGB framebuffer.
pub fn apply_rect(fb: &mut [u32], stride: usize, x: usize, y: usize, w: usize, h: usize, filter: Filter) {
    if stride == 0 || w == 0 || h == 0 || x >= stride {
        return;
    }
    let span_w = w.min(stride - x);
    for dy in 0..h {
        let Some(row_start) = y.checked_add(dy).and_then(|ry| ry.checked_mul(stride)) else { break };
        let Some(start) = row_start.checked_add(x) else { break };
        let Some(end) = start.checked_add(span_w) else { break };
        if end > fb.len() {
            break;
        }
        apply_span(&mut fb[start..end], filter);
    }
}

/// Writes one output row `y` of the transformed frame into `out` (len = w).
/// `frame` is the whole composed frame (w * h).
pub fn row(frame: &[u32], w: usize, h: usize, y: usize, view: &View, filter: Filter, out: &mut [u32]) {
    let sy = view.source_y(y).min(h - 1);
    let src = &frame[sy * w..(sy + 1) * w];
    if view.step == 1 << 16 {
        let n = out.len().min(src.len());
        out[..n].copy_from_slice(&src[..n]);
        apply_span(&mut out[..n], filter);
        return;
    }
    // Runs of output pixels share one source pixel: transform it once per run.
    let (mut last_sx, mut last) = (usize::MAX, 0u32);
    for (x, o) in out.iter_mut().enumerate().take(w) {
        let sx = view.source_x(x).min(w - 1);
        if sx != last_sx { last_sx = sx; last = apply(src[sx], filter); }
        *o = last;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invert_fast_path_and_neutral_axis_is_involution() {
        for v in 0u32..=255 {
            let gray = 0xCC00_0000 | (v << 16) | (v << 8) | v;
            let expected = (gray ^ 0x00FF_FFFF) & 0x00FF_FFFF;
            assert_eq!(apply(gray, Filter::Inverted), expected);
            assert_eq!(apply(expected, Filter::Inverted), gray & 0x00FF_FFFF);
            let mut span = [gray];
            apply_span_argb(&mut span, Filter::Inverted);
            assert_eq!(span[0], 0xCC00_0000 | expected);
            apply_span_argb(&mut span, Filter::Inverted);
            assert_eq!(span[0], gray);
        }
        // Coloured pixels keep hue and alpha in apply_span_argb.
        let red = 0xFF80_2020;
        let mut span = [red];
        apply_span_argb(&mut span, Filter::Inverted);
        assert_eq!(span[0] >> 24, 0xFF);
        assert_eq!(span[0], 0xFF00_0000 | apply(red, Filter::Inverted));
    }

    #[test]
    fn apply_span_and_apply_rect_match_apply_pixel_for_all_filters() {
        let base = [
            0x0010_2030, 0xFF88_C0D0, 0x80EB_BCBA, 0x00E1_1D48,
            0x00F7_F7F5, 0xFF1A_1B26, 0x007A_A2F7, 0x0000_0000,
        ];
        for (_, filter) in FILTERS {
            let mut span = base;
            apply_span(&mut span, filter);
            for i in 0..base.len() {
                assert_eq!(span[i], apply(base[i], filter), "{filter:?} span[{i}]");
            }
            let mut argb = base;
            apply_span_argb(&mut argb, filter);
            for i in 0..base.len() {
                assert_eq!(
                    argb[i],
                    (base[i] & 0xFF00_0000) | (apply(base[i], filter) & 0x00FF_FFFF),
                    "{filter:?} argb[{i}]"
                );
            }
        }

        // Rect test: 4x4 buffer, filter only inner 2x2.
        let mut fb = [0x0040_80C0u32; 16];
        apply_rect(&mut fb, 4, 1, 1, 2, 2, Filter::Inverted);
        let inv = apply(0x0040_80C0, Filter::Inverted);
        for y in 0..4 {
            for x in 0..4 {
                let inside = (1..3).contains(&x) && (1..3).contains(&y);
                assert_eq!(fb[y * 4 + x], if inside { inv } else { 0x0040_80C0 });
            }
        }
    }
}
