//! Real-time broadcast video scopes rendered directly from [`LinearFrame`] or BGRA8 slices
//! into a `0xAARRGGBB` [`ScopeSurface`]:
//! - Waveform monitor (BT.709 / BT.2020 IRE 0..100 graticule, Luma or RGB overlay)
//! - RGB Parade (side-by-side R, G, B column traces with IRE markers)
//! - Vectorscope (Cb/Cr circle, 75% SMPTE R/Mg/B/Cy/G/Yl target boxes, skin-tone I-line)
//! - 256-bin R/G/B/Luma Histogram

use alloc::vec;
use alloc::vec::Vec;
use libm::{roundf, sqrtf};

use crate::frame::LinearFrame;
use crate::space::{mul_mat3, primaries_matrix, ColorPrimaries};

const BG_COLOR: u32 = 0xFF0E_1014;
const GRATICULE_MAJOR: u32 = 0xFF48_5060;
const GRATICULE_MINOR: u32 = 0xFF28_2E38;
const SKIN_ILINE_COLOR: u32 = 0xFFD9_A048;
const TARGET_BOX_COLOR: u32 = 0xFF8C_96A8;

const BT2020_ALPHA: f32 = 1.099_296_8;
const BT2020_BETA: f32 = 0.018_053_97;
const SANITIZE_POS_INF_FALLBACK: f32 = 65_504.0;

/// Exact `(2^0.45)^e` for `e in -6..=0` (IEEE-754 biased exponents `121..=127`).
const POW045_EXP: [f32; 7] = [
    0.153_893_05,
    0.210_224_1,
    0.287_174_58,
    0.392_292_05,
    0.535_886_7,
    0.732_042_85,
    1.0,
];

/// Fast, `< 4e-7`-accurate `x^0.45` for `x in [0.018, 1.0)`.
#[inline(always)]
fn fast_pow045_unit(v: f32) -> f32 {
    let bits = v.to_bits();
    let exp_idx = (((bits >> 23) & 0xFF).saturating_sub(121) as usize).min(6);
    let m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
    let u = m - 1.5;
    // Degree-6 Chebyshev approximation to (1.5 + u)^0.45 on u in [-0.5, 0.5] (max err < 3.3e-7).
    let poly = (((((-0.002_636_25 * u + 0.005_164_64) * u - 0.009_621_25) * u + 0.022_660_42)
        * u
        - 0.066_010_41)
        * u
        + 0.360_051_99)
        * u
        + 1.200_165_3;
    POW045_EXP[exp_idx] * poly
}

#[inline(always)]
fn fast_linear_to_rec709_01(v: f32) -> f32 {
    if !(v > 0.0) {
        return 0.0;
    }
    if v >= 1.0 {
        return 1.0;
    }
    if v < 0.018 {
        4.5 * v
    } else {
        (1.099 * fast_pow045_unit(v) - 0.099).clamp(0.0, 1.0)
    }
}

#[inline(always)]
fn fast_linear_to_rec2020_01(v: f32) -> f32 {
    if !(v > 0.0) {
        return 0.0;
    }
    if v >= 1.0 {
        return 1.0;
    }
    if v < BT2020_BETA {
        4.5 * v
    } else {
        (BT2020_ALPHA * fast_pow045_unit(v) - (BT2020_ALPHA - 1.0)).clamp(0.0, 1.0)
    }
}

#[inline(always)]
fn sanitize_lin_ch(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else if v.is_nan() || v.is_sign_negative() {
        0.0
    } else {
        SANITIZE_POS_INF_FALLBACK
    }
}

/// Bit-exact `roundf(v.clamp(0.0, 1.0) * 255.0) as usize`.
#[inline(always)]
fn round_u8_unit(v: f32) -> usize {
    if !(v > 0.0) {
        return 0;
    }
    if v >= 1.0 {
        return 255;
    }
    let scaled = v * 255.0;
    let trunc = scaled as usize;
    trunc + usize::from(scaled - trunc as f32 >= 0.5)
}

/// Bit-exact `roundf(x) as usize` for finite non-negative `x < 2^23`.
#[inline(always)]
fn round_nonneg_usize(x: f32) -> usize {
    if !(x > 0.0) {
        return 0;
    }
    let trunc = x as usize;
    trunc + usize::from(x - trunc as f32 >= 0.5)
}

/// Branchless bit-exact `roundf(x) as isize` for finite `|x| < 2^23`.
#[inline(always)]
fn round_isize(x: f32) -> isize {
    let trunc = x as isize;
    let rem = x - trunc as f32;
    trunc + isize::from(rem >= 0.5) - isize::from(rem <= -0.5)
}

#[inline(always)]
fn add_color_u32(dst: u32, add_r: u8, add_g: u8, add_b: u8) -> u32 {
    let r = (((dst >> 16) & 0xFF) as u16 + add_r as u16).min(255) as u32;
    let g = (((dst >> 8) & 0xFF) as u16 + add_g as u16).min(255) as u32;
    let b = ((dst & 0xFF) as u16 + add_b as u16).min(255) as u32;
    0xFF00_0000 | (r << 16) | (g << 8) | b
}

/// Builds exact `[kr * (i/255), kg * (i/255), kb * (i/255)]` LUTs for 0-diff SDR luma.
#[inline]
fn build_u8_luma_tables(weights: [f32; 3]) -> ([f32; 256], [f32; 256], [f32; 256]) {
    let [kr, kg, kb] = weights;
    let mut lr = [0.0f32; 256];
    let mut lg = [0.0f32; 256];
    let mut lb = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        let f = i as f32 / 255.0;
        lr[i] = kr * f;
        lg[i] = kg * f;
        lb[i] = kb * f;
        i += 1;
    }
    (lr, lg, lb)
}

/// Color standard used for scope luma and Y'CbCr calculations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScopeStandard {
    /// Follow the source frame's primaries (`Rec2020` -> BT.2020, otherwise BT.709).
    Auto,
    /// ITU-R BT.709 (`0.2126 R + 0.7152 G + 0.0722 B`).
    Rec709,
    /// ITU-R BT.2020 (`0.2627 R + 0.6780 G + 0.0593 B`).
    Rec2020,
}

impl ScopeStandard {
    #[inline]
    fn resolve(self, frame_primaries: ColorPrimaries) -> ResolvedStandard {
        match self {
            Self::Rec709 => ResolvedStandard::Rec709,
            Self::Rec2020 => ResolvedStandard::Rec2020,
            Self::Auto => match frame_primaries {
                ColorPrimaries::Rec2020 => ResolvedStandard::Rec2020,
                ColorPrimaries::Rec709 | ColorPrimaries::Rec601 => ResolvedStandard::Rec709,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResolvedStandard {
    Rec709,
    Rec2020,
}

impl ResolvedStandard {
    #[inline]
    const fn primaries(self) -> ColorPrimaries {
        match self {
            Self::Rec709 => ColorPrimaries::Rec709,
            Self::Rec2020 => ColorPrimaries::Rec2020,
        }
    }

    #[inline]
    const fn weights(self) -> [f32; 3] {
        self.primaries().luma_weights()
    }
}

#[inline(always)]
fn sample_linear_encoded(
    raw: [f32; 3],
    mat: Option<&[[f32; 3]; 3]>,
    is_2020: bool,
) -> [f32; 3] {
    let rgb = match mat {
        Some(m) => {
            let s = [
                sanitize_lin_ch(raw[0]),
                sanitize_lin_ch(raw[1]),
                sanitize_lin_ch(raw[2]),
            ];
            mul_mat3(m, s)
        }
        None => raw,
    };
    if is_2020 {
        [
            fast_linear_to_rec2020_01(rgb[0]),
            fast_linear_to_rec2020_01(rgb[1]),
            fast_linear_to_rec2020_01(rgb[2]),
        ]
    } else {
        [
            fast_linear_to_rec709_01(rgb[0]),
            fast_linear_to_rec709_01(rgb[1]),
            fast_linear_to_rec709_01(rgb[2]),
        ]
    }
}

/// Waveform display mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WaveformMode {
    /// Single green-cyan luma trace.
    Luma,
    /// Overlaid R, G, and B channel traces.
    RgbOverlay,
}

/// Borrowed source image input for scope rendering.
#[derive(Clone, Copy, Debug)]
pub enum ScopeInput<'a> {
    /// Linear-light floating-point frame.
    Linear(&'a LinearFrame),
    /// Packed BGRA8 (`[B, G, R, A]` bytes) sRGB/video buffer.
    Bgra8 {
        width: usize,
        height: usize,
        data: &'a [u8],
    },
    /// Packed `0xAARRGGBB` `u32` sRGB/video buffer.
    ArgbU32 {
        width: usize,
        height: usize,
        data: &'a [u32],
    },
}

impl<'a> From<&'a LinearFrame> for ScopeInput<'a> {
    #[inline]
    fn from(frame: &'a LinearFrame) -> Self {
        Self::Linear(frame)
    }
}

impl<'a> ScopeInput<'a> {
    /// Constructs a BGRA8 byte-slice input (`[B, G, R, A]`).
    #[inline]
    pub const fn bgra8(width: usize, height: usize, data: &'a [u8]) -> Self {
        Self::Bgra8 { width, height, data }
    }

    /// Constructs a `0xAARRGGBB` `u32` slice input.
    #[inline]
    pub const fn argb_u32(width: usize, height: usize, data: &'a [u32]) -> Self {
        Self::ArgbU32 { width, height, data }
    }

    fn dimensions_and_primaries(&self) -> (usize, usize, ColorPrimaries) {
        match *self {
            Self::Linear(f) => (f.width, f.height, f.primaries),
            Self::Bgra8 { width, height, data } => {
                let avail = data.len() / 4;
                if width == 0 || avail < width.saturating_mul(height) {
                    (0, 0, ColorPrimaries::Rec709)
                } else {
                    (width, height, ColorPrimaries::Rec709)
                }
            }
            Self::ArgbU32 { width, height, data } => {
                if width == 0 || data.len() < width.saturating_mul(height) {
                    (0, 0, ColorPrimaries::Rec709)
                } else {
                    (width, height, ColorPrimaries::Rec709)
                }
            }
        }
    }
}

/// 256-bin R, G, B, and Luma histogram data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HistogramData {
    pub r: [u32; 256],
    pub g: [u32; 256],
    pub b: [u32; 256],
    pub luma: [u32; 256],
    pub total_pixels: usize,
}

impl Default for HistogramData {
    fn default() -> Self {
        Self {
            r: [0; 256],
            g: [0; 256],
            b: [0; 256],
            luma: [0; 256],
            total_pixels: 0,
        }
    }
}

/// Computes a 256-bin R/G/B/Luma histogram directly from a [`LinearFrame`] or BGRA8/ARGB32 slice.
pub fn compute_histogram<'a>(
    input: impl Into<ScopeInput<'a>>,
    standard: ScopeStandard,
) -> HistogramData {
    let input = input.into();
    let (w, h, src_prim) = input.dimensions_and_primaries();
    let mut data = HistogramData::default();
    if w == 0 || h == 0 {
        return data;
    }
    let std_resolved = standard.resolve(src_prim);
    let weights = std_resolved.weights();
    let count = w * h;
    data.total_pixels = count;

    match input {
        ScopeInput::Bgra8 { data: bytes, .. } => {
            let (lr, lg, lb) = build_u8_luma_tables(weights);
            for px in bytes[..count * 4].chunks_exact(4) {
                let b = px[0] as usize;
                let g = px[1] as usize;
                let r = px[2] as usize;
                data.r[r] += 1;
                data.g[g] += 1;
                data.b[b] += 1;
                let y = lr[r] + lg[g] + lb[b];
                data.luma[round_u8_unit(y)] += 1;
            }
        }
        ScopeInput::ArgbU32 { data: pixels, .. } => {
            let (lr, lg, lb) = build_u8_luma_tables(weights);
            for &p in &pixels[..count] {
                let r = ((p >> 16) & 0xFF) as usize;
                let g = ((p >> 8) & 0xFF) as usize;
                let b = (p & 0xFF) as usize;
                data.r[r] += 1;
                data.g[g] += 1;
                data.b[b] += 1;
                let y = lr[r] + lg[g] + lb[b];
                data.luma[round_u8_unit(y)] += 1;
            }
        }
        ScopeInput::Linear(frame) => {
            let [kr, kg, kb] = weights;
            let mat = if frame.primaries == std_resolved.primaries() {
                None
            } else {
                Some(primaries_matrix(frame.primaries, std_resolved.primaries()))
            };
            let mat_ref = mat.as_ref();
            let is_2020 = matches!(std_resolved, ResolvedStandard::Rec2020);
            for px in &frame.pixels[..count] {
                let [r, g, b] = sample_linear_encoded(px.rgb(), mat_ref, is_2020);
                let y = kr * r + kg * g + kb * b;
                data.r[round_u8_unit(r)] += 1;
                data.g[round_u8_unit(g)] += 1;
                data.b[round_u8_unit(b)] += 1;
                data.luma[round_u8_unit(y)] += 1;
            }
        }
    }

    data
}

/// Pixel surface (`0xAARRGGBB`, matching `sex-image` / `sex-graphics`) for rendering video scopes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScopeSurface {
    pub width: usize,
    pub height: usize,
    pub bgra: Vec<u32>,
}

impl ScopeSurface {
    /// Creates a new scope surface initialized to the scope background color.
    pub fn new(width: usize, height: usize) -> Self {
        let len = width.saturating_mul(height);
        Self {
            width,
            height,
            bgra: vec![BG_COLOR; len],
        }
    }

    /// Clears the surface to `color` (`0xAARRGGBB`).
    pub fn clear(&mut self, color: u32) {
        self.bgra.fill(color);
    }

    /// Reads the pixel at `(x, y)` if in bounds.
    #[inline]
    pub fn pixel(&self, x: usize, y: usize) -> Option<u32> {
        if x < self.width && y < self.height {
            self.bgra.get(y * self.width + x).copied()
        } else {
            None
        }
    }

    /// Sets the pixel at `(x, y)` if in bounds.
    #[inline]
    pub fn put_pixel(&mut self, x: usize, y: usize, color: u32) {
        if x < self.width && y < self.height {
            self.bgra[y * self.width + x] = color;
        }
    }

    #[inline]
    fn put_pixel_signed(&mut self, x: isize, y: isize, color: u32) {
        if x >= 0 && y >= 0 && (x as usize) < self.width && (y as usize) < self.height {
            self.bgra[y as usize * self.width + x as usize] = color;
        }
    }

    #[inline]
    fn add_color_pixel(&mut self, x: usize, y: usize, add_r: u8, add_g: u8, add_b: u8) {
        if x >= self.width || y >= self.height {
            return;
        }
        let idx = y * self.width + x;
        self.bgra[idx] = add_color_u32(self.bgra[idx], add_r, add_g, add_b);
    }

    /// Draws an integer Bresenham line clipped to the surface bounds.
    pub fn draw_line(&mut self, mut x0: isize, mut y0: isize, x1: isize, y1: isize, color: u32) {
        let dx = (x1 - x0).abs();
        let sx: isize = if x0 < x1 { 1 } else { -1 };
        let dy = -(y1 - y0).abs();
        let sy: isize = if y0 < y1 { 1 } else { -1 };
        let mut err = dx + dy;
        loop {
            self.put_pixel_signed(x0, y0, color);
            if x0 == x1 && y0 == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x0 += sx;
            }
            if e2 <= dx {
                err += dx;
                y0 += sy;
            }
        }
    }

    fn draw_hline(&mut self, x0: usize, x1: usize, y: usize, color: u32) {
        if y >= self.height || x0 >= self.width {
            return;
        }
        let end = x1.min(self.width - 1);
        let row = y * self.width;
        for x in x0..=end {
            self.bgra[row + x] = color;
        }
    }

    fn draw_vline(&mut self, x: usize, y0: usize, y1: usize, color: u32) {
        if x >= self.width || y0 >= self.height {
            return;
        }
        let end = y1.min(self.height - 1);
        for y in y0..=end {
            self.bgra[y * self.width + x] = color;
        }
    }

    fn draw_rect_outline(&mut self, cx: isize, cy: isize, half: isize, color: u32) {
        let x0 = cx - half;
        let y0 = cy - half;
        let x1 = cx + half;
        let y1 = cy + half;
        self.draw_line(x0, y0, x1, y0, color);
        self.draw_line(x1, y0, x1, y1, color);
        self.draw_line(x1, y1, x0, y1, color);
        self.draw_line(x0, y1, x0, y0, color);
    }

    fn draw_circle(&mut self, cx: isize, cy: isize, r: isize, color: u32) {
        if r <= 0 {
            return;
        }
        let mut x = r;
        let mut y = 0isize;
        let mut err = 1 - r;
        while x >= y {
            self.put_pixel_signed(cx + x, cy + y, color);
            self.put_pixel_signed(cx + y, cy + x, color);
            self.put_pixel_signed(cx - y, cy + x, color);
            self.put_pixel_signed(cx - x, cy + y, color);
            self.put_pixel_signed(cx - x, cy - y, color);
            self.put_pixel_signed(cx - y, cy - x, color);
            self.put_pixel_signed(cx + y, cy - x, color);
            self.put_pixel_signed(cx + x, cy - y, color);
            y += 1;
            if err < 0 {
                err += 2 * y + 1;
            } else {
                x -= 1;
                err += 2 * (y - x) + 1;
            }
        }
    }

    #[inline]
    fn ire_y_params(&self) -> (f32, f32, usize) {
        if self.height <= 1 {
            return (0.0, 0.0, 0);
        }
        let pad_y = if self.height >= 32 {
            (self.height / 16).clamp(2, 12)
        } else {
            0
        };
        let y_top = pad_y;
        let y_bot = self.height - 1 - pad_y;
        (y_bot as f32, (y_bot - y_top) as f32, self.height - 1)
    }

    /// Maps an IRE value in `[0.0, 100.0]` to its vertical pixel row on this scope surface.
    #[inline]
    pub fn ire_to_y(&self, ire: f32) -> usize {
        if self.height <= 1 {
            return 0;
        }
        let (y_bot_f, span_f, max_y) = self.ire_y_params();
        let t = (ire / 100.0).clamp(0.0, 1.0);
        round_nonneg_usize(y_bot_f - t * span_f).min(max_y)
    }

    fn build_u8_row_offsets(&self) -> [usize; 256] {
        let mut offs = [0usize; 256];
        let sw = self.width;
        let mut i = 0usize;
        while i < 256 {
            let ire = (i as f32 / 255.0) * 100.0;
            offs[i] = self.ire_to_y(ire) * sw;
            i += 1;
        }
        offs
    }

    fn draw_ire_graticule(&mut self) {
        if self.width == 0 || self.height == 0 {
            return;
        }
        for &(ire, major) in &[
            (0.0, true),
            (25.0, false),
            (50.0, true),
            (75.0, false),
            (100.0, true),
        ] {
            let y = self.ire_to_y(ire);
            let color = if major { GRATICULE_MAJOR } else { GRATICULE_MINOR };
            self.draw_hline(0, self.width - 1, y, color);
        }
    }

    /// Renders a waveform monitor (IRE 0..100 graticule, Luma or RGB overlay).
    pub fn render_waveform<'a>(
        &mut self,
        input: impl Into<ScopeInput<'a>>,
        mode: WaveformMode,
        standard: ScopeStandard,
    ) {
        self.clear(BG_COLOR);
        if self.width == 0 || self.height == 0 {
            return;
        }
        self.draw_ire_graticule();

        let input = input.into();
        let (src_w, src_h, src_prim) = input.dimensions_and_primaries();
        if src_w == 0 || src_h == 0 {
            return;
        }
        let std_resolved = standard.resolve(src_prim);
        let weights = std_resolved.weights();
        let sw = self.width;
        let sh = self.height;
        let (y_bot_f, span_f, max_y) = self.ire_y_params();

        // Precompute horizontal column mapping once (eliminates src_w * src_h divisions).
        let mut sx_map = Vec::with_capacity(src_w);
        for x in 0..src_w {
            sx_map.push((x * sw) / src_w);
        }

        match mode {
            WaveformMode::Luma => {
                let mut counts = vec![0u32; sw * sh];
                match input {
                    ScopeInput::Bgra8 { data, .. } => {
                        let (lr, lg, lb) = build_u8_luma_tables(weights);
                        for y in 0..src_h {
                            let row = &data[y * src_w * 4..(y + 1) * src_w * 4];
                            for (px, &sx) in row.chunks_exact(4).zip(sx_map.iter()) {
                                let luma =
                                    (lr[px[2] as usize] + lg[px[1] as usize] + lb[px[0] as usize])
                                        .min(1.0);
                                let sy = round_nonneg_usize(y_bot_f - luma * span_f).min(max_y);
                                counts[sy * sw + sx] += 1;
                            }
                        }
                    }
                    ScopeInput::ArgbU32 { data, .. } => {
                        let (lr, lg, lb) = build_u8_luma_tables(weights);
                        for y in 0..src_h {
                            let row = &data[y * src_w..(y + 1) * src_w];
                            for (&p, &sx) in row.iter().zip(sx_map.iter()) {
                                let r = ((p >> 16) & 0xFF) as usize;
                                let g = ((p >> 8) & 0xFF) as usize;
                                let b = (p & 0xFF) as usize;
                                let luma = (lr[r] + lg[g] + lb[b]).min(1.0);
                                let sy = round_nonneg_usize(y_bot_f - luma * span_f).min(max_y);
                                counts[sy * sw + sx] += 1;
                            }
                        }
                    }
                    ScopeInput::Linear(frame) => {
                        let [kr, kg, kb] = weights;
                        let mat = if frame.primaries == std_resolved.primaries() {
                            None
                        } else {
                            Some(primaries_matrix(frame.primaries, std_resolved.primaries()))
                        };
                        let mat_ref = mat.as_ref();
                        let is_2020 = matches!(std_resolved, ResolvedStandard::Rec2020);
                        for y in 0..src_h {
                            let row = &frame.pixels[y * src_w..(y + 1) * src_w];
                            for (px, &sx) in row.iter().zip(sx_map.iter()) {
                                let [r, g, b] = sample_linear_encoded(px.rgb(), mat_ref, is_2020);
                                let luma = (kr * r + kg * g + kb * b).clamp(0.0, 1.0);
                                let sy = round_nonneg_usize(y_bot_f - luma * span_f).min(max_y);
                                counts[sy * sw + sx] += 1;
                            }
                        }
                    }
                }

                let mut max_hit = 1u32;
                for &hit in &counts {
                    if hit > max_hit {
                        max_hit = hit;
                    }
                }
                let inv_max = 1.0 / (max_hit as f32);
                for (dst, &hit) in self.bgra.iter_mut().zip(counts.iter()) {
                    if hit > 0 {
                        let intensity = (0.35 + 0.65 * sqrtf(hit as f32 * inv_max)).clamp(0.0, 1.0);
                        let g = round_nonneg_usize(intensity * 235.0) as u8;
                        let b = round_nonneg_usize(intensity * 165.0) as u8;
                        let r = round_nonneg_usize(intensity * 55.0) as u8;
                        *dst = add_color_u32(*dst, r, g, b);
                    }
                }
            }
            WaveformMode::RgbOverlay => {
                let mut counts = vec![[0u32; 3]; sw * sh];
                match input {
                    ScopeInput::Bgra8 { data, .. } => {
                        let row_off = self.build_u8_row_offsets();
                        for y in 0..src_h {
                            let row = &data[y * src_w * 4..(y + 1) * src_w * 4];
                            for (px, &sx) in row.chunks_exact(4).zip(sx_map.iter()) {
                                counts[row_off[px[2] as usize] + sx][0] += 1;
                                counts[row_off[px[1] as usize] + sx][1] += 1;
                                counts[row_off[px[0] as usize] + sx][2] += 1;
                            }
                        }
                    }
                    ScopeInput::ArgbU32 { data, .. } => {
                        let row_off = self.build_u8_row_offsets();
                        for y in 0..src_h {
                            let row = &data[y * src_w..(y + 1) * src_w];
                            for (&p, &sx) in row.iter().zip(sx_map.iter()) {
                                counts[row_off[((p >> 16) & 0xFF) as usize] + sx][0] += 1;
                                counts[row_off[((p >> 8) & 0xFF) as usize] + sx][1] += 1;
                                counts[row_off[(p & 0xFF) as usize] + sx][2] += 1;
                            }
                        }
                    }
                    ScopeInput::Linear(frame) => {
                        let mat = if frame.primaries == std_resolved.primaries() {
                            None
                        } else {
                            Some(primaries_matrix(frame.primaries, std_resolved.primaries()))
                        };
                        let mat_ref = mat.as_ref();
                        let is_2020 = matches!(std_resolved, ResolvedStandard::Rec2020);
                        for y in 0..src_h {
                            let row = &frame.pixels[y * src_w..(y + 1) * src_w];
                            for (px, &sx) in row.iter().zip(sx_map.iter()) {
                                let [r, g, b] = sample_linear_encoded(px.rgb(), mat_ref, is_2020);
                                let sy_r = round_nonneg_usize(y_bot_f - r * span_f).min(max_y);
                                let sy_g = round_nonneg_usize(y_bot_f - g * span_f).min(max_y);
                                let sy_b = round_nonneg_usize(y_bot_f - b * span_f).min(max_y);
                                counts[sy_r * sw + sx][0] += 1;
                                counts[sy_g * sw + sx][1] += 1;
                                counts[sy_b * sw + sx][2] += 1;
                            }
                        }
                    }
                }

                let mut max_hit = 1u32;
                for &hits in &counts {
                    max_hit = max_hit.max(hits[0]).max(hits[1]).max(hits[2]);
                }
                let inv_max = 1.0 / (max_hit as f32);
                for (dst, &hits) in self.bgra.iter_mut().zip(counts.iter()) {
                    if hits[0] > 0 || hits[1] > 0 || hits[2] > 0 {
                        let r = if hits[0] > 0 {
                            round_nonneg_usize((0.35 + 0.65 * sqrtf(hits[0] as f32 * inv_max)) * 255.0)
                                as u8
                        } else {
                            0
                        };
                        let g = if hits[1] > 0 {
                            round_nonneg_usize((0.35 + 0.65 * sqrtf(hits[1] as f32 * inv_max)) * 255.0)
                                as u8
                        } else {
                            0
                        };
                        let b = if hits[2] > 0 {
                            round_nonneg_usize((0.35 + 0.65 * sqrtf(hits[2] as f32 * inv_max)) * 255.0)
                                as u8
                        } else {
                            0
                        };
                        *dst = add_color_u32(*dst, r, g, b);
                    }
                }
            }
        }
    }

    /// Renders a side-by-side R / G / B parade with IRE 0..100 graticule lines.
    pub fn render_rgb_parade<'a>(
        &mut self,
        input: impl Into<ScopeInput<'a>>,
        standard: ScopeStandard,
    ) {
        self.clear(BG_COLOR);
        if self.width < 3 || self.height == 0 {
            return;
        }
        self.draw_ire_graticule();

        let p1 = self.width / 3;
        let p2 = (self.width * 2) / 3;
        self.draw_vline(p1, 0, self.height - 1, GRATICULE_MAJOR);
        self.draw_vline(p2, 0, self.height - 1, GRATICULE_MAJOR);

        let input = input.into();
        let (src_w, src_h, src_prim) = input.dimensions_and_primaries();
        if src_w == 0 || src_h == 0 {
            return;
        }
        let std_resolved = standard.resolve(src_prim);

        let pw0 = p1.max(1);
        let pw1 = p2.max(p1 + 1) - p1;
        let pw2 = (self.width - p2).max(1);
        let mut sx_rgb = Vec::with_capacity(src_w);
        for x in 0..src_w {
            sx_rgb.push([
                (x * pw0) / src_w,
                p1 + (x * pw1) / src_w,
                p2 + (x * pw2) / src_w,
            ]);
        }

        let sw = self.width;
        let sh = self.height;
        let (y_bot_f, span_f, max_y) = self.ire_y_params();
        let mut counts = vec![0u32; sw * sh];

        match input {
            ScopeInput::Bgra8 { data, .. } => {
                let row_off = self.build_u8_row_offsets();
                for y in 0..src_h {
                    let row = &data[y * src_w * 4..(y + 1) * src_w * 4];
                    for (px, &sx) in row.chunks_exact(4).zip(sx_rgb.iter()) {
                        counts[row_off[px[2] as usize] + sx[0]] += 1;
                        counts[row_off[px[1] as usize] + sx[1]] += 1;
                        counts[row_off[px[0] as usize] + sx[2]] += 1;
                    }
                }
            }
            ScopeInput::ArgbU32 { data, .. } => {
                let row_off = self.build_u8_row_offsets();
                for y in 0..src_h {
                    let row = &data[y * src_w..(y + 1) * src_w];
                    for (&p, &sx) in row.iter().zip(sx_rgb.iter()) {
                        counts[row_off[((p >> 16) & 0xFF) as usize] + sx[0]] += 1;
                        counts[row_off[((p >> 8) & 0xFF) as usize] + sx[1]] += 1;
                        counts[row_off[(p & 0xFF) as usize] + sx[2]] += 1;
                    }
                }
            }
            ScopeInput::Linear(frame) => {
                let mat = if frame.primaries == std_resolved.primaries() {
                    None
                } else {
                    Some(primaries_matrix(frame.primaries, std_resolved.primaries()))
                };
                let mat_ref = mat.as_ref();
                let is_2020 = matches!(std_resolved, ResolvedStandard::Rec2020);
                for y in 0..src_h {
                    let row = &frame.pixels[y * src_w..(y + 1) * src_w];
                    for (px, &sx) in row.iter().zip(sx_rgb.iter()) {
                        let [r, g, b] = sample_linear_encoded(px.rgb(), mat_ref, is_2020);
                        let sy_r = round_nonneg_usize(y_bot_f - r * span_f).min(max_y);
                        let sy_g = round_nonneg_usize(y_bot_f - g * span_f).min(max_y);
                        let sy_b = round_nonneg_usize(y_bot_f - b * span_f).min(max_y);
                        counts[sy_r * sw + sx[0]] += 1;
                        counts[sy_g * sw + sx[1]] += 1;
                        counts[sy_b * sw + sx[2]] += 1;
                    }
                }
            }
        }

        let mut max_hit = 1u32;
        for &hit in &counts {
            if hit > max_hit {
                max_hit = hit;
            }
        }

        let inv_max = 1.0 / (max_hit as f32);
        for sy in 0..sh {
            let row_start = sy * sw;
            let dst_row = &mut self.bgra[row_start..row_start + sw];
            let cnt_row = &counts[row_start..row_start + sw];
            for (sx, (dst, &hit)) in dst_row.iter_mut().zip(cnt_row.iter()).enumerate() {
                if hit == 0 {
                    continue;
                }
                let intensity = (0.35 + 0.65 * sqrtf(hit as f32 * inv_max)).clamp(0.0, 1.0);
                let val = round_nonneg_usize(intensity * 255.0) as u8;
                let dim = round_nonneg_usize(intensity * 45.0) as u8;
                *dst = if sx < p1 {
                    add_color_u32(*dst, val, dim, dim)
                } else if sx < p2 {
                    add_color_u32(*dst, dim, val, dim)
                } else {
                    add_color_u32(*dst, dim, dim, val)
                };
            }
        }
    }

    /// Returns `(cx, cy, radius)` for the vectorscope circular graticule.
    #[inline]
    pub fn vectorscope_geometry(&self) -> (isize, isize, f32) {
        let cx = (self.width / 2) as isize;
        let cy = (self.height / 2) as isize;
        let r = ((self.width.min(self.height) as f32) * 0.42).max(4.0);
        (cx, cy, r)
    }

    /// Maps an OETF-encoded `[r, g, b]` color to `(x, y)` coordinates on the vectorscope.
    #[inline]
    pub fn vectorscope_coords(&self, rgb: [f32; 3], standard: ScopeStandard) -> (isize, isize) {
        let [kr, kg, kb] = match standard {
            ScopeStandard::Rec2020 => ColorPrimaries::Rec2020.luma_weights(),
            ScopeStandard::Auto | ScopeStandard::Rec709 => ColorPrimaries::Rec709.luma_weights(),
        };
        let y = kr * rgb[0] + kg * rgb[1] + kb * rgb[2];
        let cb = (rgb[2] - y) / (2.0 * (1.0 - kb));
        let cr = (rgb[0] - y) / (2.0 * (1.0 - kr));
        let (cx, cy, r) = self.vectorscope_geometry();
        let scale = r / 0.55;
        (
            cx + roundf(cb * scale) as isize,
            cy - roundf(cr * scale) as isize,
        )
    }

    /// Returns the outer endpoint `(x, y)` of the 123-degree skin-tone I-line graticule.
    #[inline]
    pub fn skin_tone_iline_endpoint(&self) -> (isize, isize) {
        // 123 deg from +Cb axis: cos(123 deg) = -0.544639, sin(123 deg) = +0.838671
        let (cx, cy, r) = self.vectorscope_geometry();
        (
            cx + roundf(r * -0.544_639) as isize,
            cy - roundf(r * 0.838_671) as isize,
        )
    }

    /// Renders a Cb/Cr vectorscope with outer & 75% circles, 75% SMPTE R/Mg/B/Cy/G/Yl target boxes,
    /// and the broadcast skin-tone I-line graticule.
    pub fn render_vectorscope<'a>(
        &mut self,
        input: impl Into<ScopeInput<'a>>,
        standard: ScopeStandard,
    ) {
        self.clear(BG_COLOR);
        if self.width < 8 || self.height < 8 {
            return;
        }
        let input = input.into();
        let (src_w, src_h, src_prim) = input.dimensions_and_primaries();
        let std_resolved = standard.resolve(src_prim);
        let eff_std = match std_resolved {
            ResolvedStandard::Rec709 => ScopeStandard::Rec709,
            ResolvedStandard::Rec2020 => ScopeStandard::Rec2020,
        };

        let (cx, cy, r) = self.vectorscope_geometry();
        let ri = roundf(r) as isize;
        let r75 = roundf(r * 0.75) as isize;

        // Crosshairs and concentric circles.
        self.draw_line(cx - ri, cy, cx + ri, cy, GRATICULE_MINOR);
        self.draw_line(cx, cy - ri, cx, cy + ri, GRATICULE_MINOR);
        self.draw_circle(cx, cy, r75, GRATICULE_MINOR);
        self.draw_circle(cx, cy, ri, GRATICULE_MAJOR);

        // Skin-tone I-line (123 degrees).
        let (ix, iy) = self.skin_tone_iline_endpoint();
        self.draw_line(cx, cy, ix, iy, SKIN_ILINE_COLOR);

        // 75% SMPTE color bar target boxes: Red, Magenta, Blue, Cyan, Green, Yellow.
        const SMPTE_75: [[f32; 3]; 6] = [
            [0.75, 0.0, 0.0],
            [0.75, 0.0, 0.75],
            [0.0, 0.0, 0.75],
            [0.0, 0.75, 0.75],
            [0.0, 0.75, 0.0],
            [0.75, 0.75, 0.0],
        ];
        let box_half = (ri / 18).clamp(2, 5);
        for target in SMPTE_75 {
            let (tx, ty) = self.vectorscope_coords(target, eff_std);
            self.draw_rect_outline(tx, ty, box_half, TARGET_BOX_COLOR);
        }

        if src_w == 0 || src_h == 0 {
            return;
        }

        let sw = self.width;
        let sh = self.height;
        let weights = std_resolved.weights();
        let [kr, kg, kb] = weights;
        let scale = r / 0.55;
        let inv_cb = scale / (2.0 * (1.0 - kb));
        let inv_cr = scale / (2.0 * (1.0 - kr));

        let mut counts = vec![0u32; sw * sh];
        let count = src_w * src_h;
        let inv_255 = 1.0 / 255.0;
        let cbr = -kr * inv_cb * inv_255;
        let cbg = -kg * inv_cb * inv_255;
        let cbb = (1.0 - kb) * inv_cb * inv_255;
        let crr = (1.0 - kr) * inv_cr * inv_255;
        let crg = -kg * inv_cr * inv_255;
        let crb = -kb * inv_cr * inv_255;

        match input {
            ScopeInput::Bgra8 { data, .. } => {
                let mut sum_rgb = vec![[0u64; 3]; sw * sh];
                for px in data[..count * 4].chunks_exact(4) {
                    let bi = px[0];
                    let gi = px[1];
                    let ri_u = px[2];
                    let rf = ri_u as f32;
                    let gf = gi as f32;
                    let bf = bi as f32;
                    let px_x = (cx + round_isize(cbr * rf + cbg * gf + cbb * bf)) as usize;
                    let px_y = (cy - round_isize(crr * rf + crg * gf + crb * bf)) as usize;
                    if px_x < sw && px_y < sh {
                        let idx = px_y * sw + px_x;
                        counts[idx] += 1;
                        sum_rgb[idx][0] += ri_u as u64;
                        sum_rgb[idx][1] += gi as u64;
                        sum_rgb[idx][2] += bi as u64;
                    }
                }
                let mut max_hit = 1u32;
                for &hit in &counts {
                    if hit > max_hit {
                        max_hit = hit;
                    }
                }
                let inv_max = 1.0 / (max_hit as f32);
                for ((dst, &hit), sum) in self
                    .bgra
                    .iter_mut()
                    .zip(counts.iter())
                    .zip(sum_rgb.iter())
                {
                    if hit > 0 {
                        let intensity = (0.45 + 0.55 * sqrtf(hit as f32 * inv_max)).clamp(0.0, 1.0);
                        let inv_h = 1.0 / (hit as f32 * 255.0);
                        let r_avg = (sum[0] as f32 * inv_h).max(0.25);
                        let g_avg = (sum[1] as f32 * inv_h).max(0.25);
                        let b_avg = (sum[2] as f32 * inv_h).max(0.25);
                        let r_u8 = round_u8_unit(r_avg * intensity) as u8;
                        let g_u8 = round_u8_unit(g_avg * intensity) as u8;
                        let b_u8 = round_u8_unit(b_avg * intensity) as u8;
                        *dst = add_color_u32(*dst, r_u8, g_u8, b_u8);
                    }
                }
            }
            ScopeInput::ArgbU32 { data, .. } => {
                let mut sum_rgb = vec![[0u64; 3]; sw * sh];
                for &p in &data[..count] {
                    let ri_u = ((p >> 16) & 0xFF) as u8;
                    let gi = ((p >> 8) & 0xFF) as u8;
                    let bi = (p & 0xFF) as u8;
                    let rf = ri_u as f32;
                    let gf = gi as f32;
                    let bf = bi as f32;
                    let px_x = (cx + round_isize(cbr * rf + cbg * gf + cbb * bf)) as usize;
                    let px_y = (cy - round_isize(crr * rf + crg * gf + crb * bf)) as usize;
                    if px_x < sw && px_y < sh {
                        let idx = px_y * sw + px_x;
                        counts[idx] += 1;
                        sum_rgb[idx][0] += ri_u as u64;
                        sum_rgb[idx][1] += gi as u64;
                        sum_rgb[idx][2] += bi as u64;
                    }
                }
                let mut max_hit = 1u32;
                for &hit in &counts {
                    if hit > max_hit {
                        max_hit = hit;
                    }
                }
                let inv_max = 1.0 / (max_hit as f32);
                for ((dst, &hit), sum) in self
                    .bgra
                    .iter_mut()
                    .zip(counts.iter())
                    .zip(sum_rgb.iter())
                {
                    if hit > 0 {
                        let intensity = (0.45 + 0.55 * sqrtf(hit as f32 * inv_max)).clamp(0.0, 1.0);
                        let inv_h = 1.0 / (hit as f32 * 255.0);
                        let r_avg = (sum[0] as f32 * inv_h).max(0.25);
                        let g_avg = (sum[1] as f32 * inv_h).max(0.25);
                        let b_avg = (sum[2] as f32 * inv_h).max(0.25);
                        let r_u8 = round_u8_unit(r_avg * intensity) as u8;
                        let g_u8 = round_u8_unit(g_avg * intensity) as u8;
                        let b_u8 = round_u8_unit(b_avg * intensity) as u8;
                        *dst = add_color_u32(*dst, r_u8, g_u8, b_u8);
                    }
                }
            }
            ScopeInput::Linear(frame) => {
                let mut sum_rgb = vec![[0f32; 3]; sw * sh];
                let mat = if frame.primaries == std_resolved.primaries() {
                    None
                } else {
                    Some(primaries_matrix(frame.primaries, std_resolved.primaries()))
                };
                let mat_ref = mat.as_ref();
                let is_2020 = matches!(std_resolved, ResolvedStandard::Rec2020);
                for px in &frame.pixels[..count] {
                    let [rf, gf, bf] = sample_linear_encoded(px.rgb(), mat_ref, is_2020);
                    let y = kr * rf + kg * gf + kb * bf;
                    let px_x = (cx + round_isize((bf - y) * inv_cb)) as usize;
                    let px_y = (cy - round_isize((rf - y) * inv_cr)) as usize;
                    if px_x < sw && px_y < sh {
                        let idx = px_y * sw + px_x;
                        counts[idx] += 1;
                        sum_rgb[idx][0] += rf;
                        sum_rgb[idx][1] += gf;
                        sum_rgb[idx][2] += bf;
                    }
                }
                let mut max_hit = 1u32;
                for &hit in &counts {
                    if hit > max_hit {
                        max_hit = hit;
                    }
                }
                let inv_max = 1.0 / (max_hit as f32);
                for ((dst, &hit), sum) in self
                    .bgra
                    .iter_mut()
                    .zip(counts.iter())
                    .zip(sum_rgb.iter())
                {
                    if hit > 0 {
                        let intensity = (0.45 + 0.55 * sqrtf(hit as f32 * inv_max)).clamp(0.0, 1.0);
                        let inv_h = 1.0 / hit as f32;
                        let r_avg = (sum[0] * inv_h).max(0.25);
                        let g_avg = (sum[1] * inv_h).max(0.25);
                        let b_avg = (sum[2] * inv_h).max(0.25);
                        let r_u8 = round_u8_unit(r_avg * intensity) as u8;
                        let g_u8 = round_u8_unit(g_avg * intensity) as u8;
                        let b_u8 = round_u8_unit(b_avg * intensity) as u8;
                        *dst = add_color_u32(*dst, r_u8, g_u8, b_u8);
                    }
                }
            }
        }
    }

    /// Renders 256-bin R, G, B, and Luma histogram curves and returns the computed [`HistogramData`].
    pub fn render_histogram<'a>(
        &mut self,
        input: impl Into<ScopeInput<'a>>,
        standard: ScopeStandard,
    ) -> HistogramData {
        self.clear(BG_COLOR);
        let hist = compute_histogram(input, standard);
        if self.width == 0 || self.height == 0 || hist.total_pixels == 0 {
            return hist;
        }

        // Quarter-level vertical graticule lines.
        for &bin in &[64usize, 128, 192] {
            let x = (bin * (self.width - 1)) / 255;
            self.draw_vline(x, 0, self.height - 1, GRATICULE_MINOR);
        }
        self.draw_hline(0, self.width - 1, self.height - 1, GRATICULE_MAJOR);

        let mut peak = 1u32;
        for i in 0..256 {
            peak = peak
                .max(hist.r[i])
                .max(hist.g[i])
                .max(hist.b[i])
                .max(hist.luma[i]);
        }
        let sw = self.width;
        let sh = self.height;
        let inv_peak = 1.0 / peak as f32;
        let max_y = (sh - 1) as f32;

        let bin_y = |count: u32| -> usize {
            let h_norm = (count as f32 * inv_peak).clamp(0.0, 1.0);
            round_nonneg_usize(max_y - h_norm * max_y).min(sh - 1)
        };

        // Soft additive fill under curves + crisp curve outline.
        let mut prev_r = bin_y(hist.r[0]);
        let mut prev_g = bin_y(hist.g[0]);
        let mut prev_b = bin_y(hist.b[0]);
        let mut prev_y = bin_y(hist.luma[0]);

        for sx in 0..sw {
            let bin = if sw > 1 { (sx * 255) / (sw - 1) } else { 0 };
            let yr = bin_y(hist.r[bin]);
            let yg = bin_y(hist.g[bin]);
            let yb = bin_y(hist.b[bin]);
            let yy = bin_y(hist.luma[bin]);

            for y in yr..sh {
                self.add_color_pixel(sx, y, 55, 0, 0);
            }
            for y in yg..sh {
                self.add_color_pixel(sx, y, 0, 55, 0);
            }
            for y in yb..sh {
                self.add_color_pixel(sx, y, 0, 0, 55);
            }

            if sx > 0 {
                self.draw_line((sx - 1) as isize, prev_r as isize, sx as isize, yr as isize, 0xFFFF_4040);
                self.draw_line((sx - 1) as isize, prev_g as isize, sx as isize, yg as isize, 0xFF40_FF55);
                self.draw_line((sx - 1) as isize, prev_b as isize, sx as isize, yb as isize, 0xFF40_90FF);
                self.draw_line((sx - 1) as isize, prev_y as isize, sx as isize, yy as isize, 0xFFE8_ECF2);
            } else {
                self.put_pixel(sx, yr, 0xFFFF_4040);
                self.put_pixel(sx, yg, 0xFF40_FF55);
                self.put_pixel(sx, yb, 0xFF40_90FF);
                self.put_pixel(sx, yy, 0xFFE8_ECF2);
            }
            prev_r = yr;
            prev_g = yg;
            prev_b = yb;
            prev_y = yy;
        }

        hist
    }
}
