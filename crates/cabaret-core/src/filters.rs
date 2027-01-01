//! All 19 OmaBroadcast video filters plus HDR tone mapping and SDR-on-HDR conversion.
//!
//! Up to [`MAX_FILTERS_PER_SOURCE`] (32) filters can be stacked per source via [`FilterChain`].

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::f32::consts::PI;

use crate::compositor::{scale_frame, FrameBuffer, LinearRgba, Scaler};
use crate::math::{
    absf, clamp01, cosf, expf, floorf, fract, lerp, powf, rec709_luma, rgb_to_ycbcr_709, sinf,
    sqrtf,
};

/// Maximum number of video filters allowed on a single source.
pub const MAX_FILTERS_PER_SOURCE: usize = 32;

/// Errors returned during filter chain management or evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilterError {
    TooManyFilters,
    IndexOutOfBounds,
    InvalidLutSize(u8),
    LutEntryCountMismatch { expected: usize, actual: usize },
    InvalidCubeSyntax,
    InvalidDimensions,
}

/// Deinterlacing algorithm variants.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DeinterlaceMode {
    Discard,
    Linear,
    Blend,
    #[default]
    MotionAdaptive,
}

/// Color wheel lift/gamma/gain/offset tuple (`r, g, b, master`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ColorWheel {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub master: f32,
}

impl ColorWheel {
    pub const ZERO: Self = Self {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        master: 0.0,
    };

    pub const ONE: Self = Self {
        r: 1.0,
        g: 1.0,
        b: 1.0,
        master: 1.0,
    };
}

/// Blending mode for `ImageMaskBlend`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MaskBlendMode {
    #[default]
    AlphaMaskAlphaChannel,
    AlphaMaskColorChannel,
    ColorMultiply,
    ColorAdd,
    ColorSubtract,
}

/// Aspect handling for `ScaleAspect`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ScaleAspectMode {
    Stretch,
    #[default]
    FitLetterbox,
    CoverCrop,
}

/// Blur algorithm variants.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BlurKind {
    Box,
    #[default]
    Gaussian,
    DualKawase,
}

/// AI background matte output mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AiMatteMode {
    #[default]
    Cutout,
    BackgroundBlur,
    DesaturateBackground,
}

/// Tone-mapping curve for `HdrToneMap`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ToneMapMethod {
    Reinhard,
    HableFilmic,
    #[default]
    AcesFitted,
    Bt2390Eetf,
}

/// Parsed 3D Look-Up Table for `ApplyLut`.
#[derive(Clone, Debug, PartialEq)]
pub struct Lut3D {
    pub size: u8,
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    pub table: Vec<[f32; 3]>,
}

impl Lut3D {
    /// Builds an identity 3D LUT of `size^3` entries.
    pub fn identity(size: u8) -> Result<Self, FilterError> {
        if !(2..=64).contains(&size) {
            return Err(FilterError::InvalidLutSize(size));
        }
        let n = size as usize;
        let mut table = Vec::with_capacity(n * n * n);
        let denom = (n - 1) as f32;
        for b in 0..n {
            for g in 0..n {
                for r in 0..n {
                    table.push([r as f32 / denom, g as f32 / denom, b as f32 / denom]);
                }
            }
        }
        Ok(Self {
            size,
            domain_min: [0.0, 0.0, 0.0],
            domain_max: [1.0, 1.0, 1.0],
            table,
        })
    }

    /// Parses an Adobe `.cube` 3D LUT text asset.
    pub fn from_cube_str(text: &str) -> Result<Self, FilterError> {
        let mut size: Option<u8> = None;
        let mut domain_min = [0.0_f32; 3];
        let mut domain_max = [1.0_f32; 3];
        let mut table = Vec::new();

        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(rest) = line.strip_prefix("LUT_3D_SIZE") {
                let s: u8 = rest
                    .trim()
                    .parse()
                    .map_err(|_| FilterError::InvalidCubeSyntax)?;
                if !(2..=64).contains(&s) {
                    return Err(FilterError::InvalidLutSize(s));
                }
                size = Some(s);
                continue;
            }
            if let Some(rest) = line.strip_prefix("DOMAIN_MIN") {
                domain_min = parse_vec3(rest)?;
                continue;
            }
            if let Some(rest) = line.strip_prefix("DOMAIN_MAX") {
                domain_max = parse_vec3(rest)?;
                continue;
            }
            if line.starts_with("TITLE") || line.starts_with("LUT_1D_SIZE") {
                continue;
            }
            table.push(parse_vec3(line)?);
        }

        let size = size.ok_or(FilterError::InvalidCubeSyntax)?;
        let n = size as usize;
        let expected = n * n * n;
        if table.len() != expected {
            return Err(FilterError::LutEntryCountMismatch {
                expected,
                actual: table.len(),
            });
        }
        Ok(Self {
            size,
            domain_min,
            domain_max,
            table,
        })
    }

    /// Evaluates the 3D LUT with trilinear interpolation.
    #[inline]
    pub fn sample_trilinear(&self, rgb: [f32; 3]) -> [f32; 3] {
        let n = self.size as usize;
        let n2 = n * n;
        if n < 2 || self.table.len() != n2 * n {
            return rgb;
        }
        let max_idx = (n - 1) as f32;
        let inv_span = [
            max_idx / (self.domain_max[0] - self.domain_min[0]).max(1e-6),
            max_idx / (self.domain_max[1] - self.domain_min[1]).max(1e-6),
            max_idx / (self.domain_max[2] - self.domain_min[2]).max(1e-6),
        ];
        sample_lut_trilinear_fast(&self.table, n, n2, n - 2, max_idx, self.domain_min, inv_span, rgb)
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn sample_lut_trilinear_fast(
    table: &[[f32; 3]],
    n: usize,
    n2: usize,
    max_cell: usize,
    max_idx: f32,
    dmin: [f32; 3],
    inv_span: [f32; 3],
    rgb: [f32; 3],
) -> [f32; 3] {
    let cr = ((rgb[0] - dmin[0]) * inv_span[0]).clamp(0.0, max_idx);
    let cg = ((rgb[1] - dmin[1]) * inv_span[1]).clamp(0.0, max_idx);
    let cb = ((rgb[2] - dmin[2]) * inv_span[2]).clamp(0.0, max_idx);
    let cr = if cr.is_nan() { 0.0 } else { cr };
    let cg = if cg.is_nan() { 0.0 } else { cg };
    let cb = if cb.is_nan() { 0.0 } else { cb };

    let r0 = (cr as usize).min(max_cell);
    let g0 = (cg as usize).min(max_cell);
    let b0 = (cb as usize).min(max_cell);
    let fr = cr - r0 as f32;
    let fg = cg - g0 as f32;
    let fb = cb - b0 as f32;

    let base = b0 * n2 + g0 * n + r0;
    let c000 = table[base];
    let c100 = table[base + 1];
    let c010 = table[base + n];
    let c110 = table[base + n + 1];
    let base1 = base + n2;
    let c001 = table[base1];
    let c101 = table[base1 + 1];
    let c011 = table[base1 + n];
    let c111 = table[base1 + n + 1];

    let l0 = lerp(
        lerp(lerp(c000[0], c100[0], fr), lerp(c010[0], c110[0], fr), fg),
        lerp(lerp(c001[0], c101[0], fr), lerp(c011[0], c111[0], fr), fg),
        fb,
    );
    let l1 = lerp(
        lerp(lerp(c000[1], c100[1], fr), lerp(c010[1], c110[1], fr), fg),
        lerp(lerp(c001[1], c101[1], fr), lerp(c011[1], c111[1], fr), fg),
        fb,
    );
    let l2 = lerp(
        lerp(lerp(c000[2], c100[2], fr), lerp(c010[2], c110[2], fr), fg),
        lerp(lerp(c001[2], c101[2], fr), lerp(c011[2], c111[2], fr), fg),
        fb,
    );
    [l0, l1, l2]
}

fn parse_vec3(s: &str) -> Result<[f32; 3], FilterError> {
    let mut parts = s.split_whitespace();
    let x: f32 = parts
        .next()
        .ok_or(FilterError::InvalidCubeSyntax)?
        .parse()
        .map_err(|_| FilterError::InvalidCubeSyntax)?;
    let y: f32 = parts
        .next()
        .ok_or(FilterError::InvalidCubeSyntax)?
        .parse()
        .map_err(|_| FilterError::InvalidCubeSyntax)?;
    let z: f32 = parts
        .next()
        .ok_or(FilterError::InvalidCubeSyntax)?
        .parse()
        .map_err(|_| FilterError::InvalidCubeSyntax)?;
    Ok([x, y, z])
}

/// All 19 OmaBroadcast video filters plus HDR tone mapping and SDR-on-HDR.
#[derive(Clone, Debug, PartialEq)]
pub enum VideoFilter {
    /// (1) Deinterlace scanline filter.
    Deinterlace {
        mode: DeinterlaceMode,
        top_field_first: bool,
    },
    /// (2) Temporal + edge-preserving guided chroma denoiser.
    Denoise {
        temporal_strength: f32,
        chroma_strength: f32,
        radius: u8,
    },
    /// (3) 4-way lift/gamma/gain/offset color wheels + saturation.
    ColorWheels4Way {
        lift: ColorWheel,
        gamma: ColorWheel,
        gain: ColorWheel,
        offset: ColorWheel,
        saturation: f32,
    },
    /// (4) Legacy OBS color correction filter.
    LegacyColor {
        brightness: f32,
        contrast: f32,
        gamma: f32,
        saturation: f32,
        hue_shift_deg: f32,
        opacity: f32,
    },
    /// (5) Unsharp-mask convolution sharpening.
    Sharpen {
        amount: f32,
    },
    /// (6) YCbCr chroma key with automatic backdrop color picker and spill suppression.
    ChromaKey {
        key_color_rgb: [f32; 3],
        auto_backdrop_pick: bool,
        similarity: f32,
        smoothness: f32,
        spill_suppression: f32,
    },
    /// (7) 3D RGB distance color key.
    ColorKey {
        key_color_rgb: [f32; 3],
        similarity: f32,
        smoothness: f32,
    },
    /// (8) Luminance key.
    LumaKey {
        luma_max: f32,
        luma_max_smooth: f32,
        luma_min: f32,
        luma_min_smooth: f32,
        invert: bool,
    },
    /// (9) 3D LUT color grading filter.
    ApplyLut {
        path: String,
        lut: Lut3D,
        intensity: f32,
    },
    /// (10) Image mask / blend compositing filter.
    ImageMaskBlend {
        mode: MaskBlendMode,
        mask: Option<FrameBuffer>,
        color: LinearRgba,
        stretch: bool,
    },
    /// (11) Pixel crop (>0) or pad (<0) filter.
    CropPad {
        top: i32,
        right: i32,
        bottom: i32,
        left: i32,
        pad_color: LinearRgba,
    },
    /// (12) Aspect-ratio scaling filter.
    ScaleAspect {
        target_width: u32,
        target_height: u32,
        scaler: Scaler,
        aspect_mode: ScaleAspectMode,
    },
    /// (13) Continuous UV scroll filter.
    Scroll {
        speed_x_px_s: f32,
        speed_y_px_s: f32,
        loop_wrap: bool,
        limit_width: Option<u32>,
        limit_height: Option<u32>,
    },
    /// (14) Separable Box / Gaussian / Dual-Kawase blur.
    Blur {
        kind: BlurKind,
        radius: f32,
        passes: u8,
    },
    /// (15) Alpha drop shadow filter.
    DropShadow {
        offset_x: f32,
        offset_y: f32,
        blur_radius: f32,
        color: LinearRgba,
        spread: f32,
    },
    /// (16) Bounded render-output delay ring.
    RenderDelay {
        delay_ms: u32,
    },
    /// (17) Bounded raw video frame ring for A/V sync.
    VideoDelay {
        delay_ms: u32,
        max_frames: usize,
    },
    /// (18) AI background segmentation with guided hair-edge refinement,
    /// temporal anti-shimmer, and fail-closed hide-on-error behavior.
    AiBackgroundMatte {
        mode: AiMatteMode,
        blur_radius: f32,
        feather: f32,
        temporal_smoothing: f32,
        edge_refine_radius: u8,
        model_id: String,
    },
    /// (19) Wraps live composited background luminance/color onto keyed foreground alpha edges.
    LightWrap {
        intensity: f32,
        radius: f32,
        luma_threshold: f32,
        soft_bleed: f32,
    },
    /// HDR scene-referred to SDR tone mapper.
    HdrToneMap {
        method: ToneMapMethod,
        source_peak_nits: f32,
        target_peak_nits: f32,
        desaturate_highlights: f32,
    },
    /// SDR content placement onto HDR canvas.
    SdrOnHdr {
        sdr_white_nits: f32,
        paper_white_scale: f32,
        expand_highlights: f32,
    },
}

/// Entry inside a source's [`FilterChain`].
#[derive(Clone, Debug, PartialEq)]
pub struct FilterEntry {
    pub id: u64,
    pub name: String,
    pub enabled: bool,
    pub filter: VideoFilter,
}

/// Ordered stack of up to 32 video filters attached to a source.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FilterChain {
    pub entries: Vec<FilterEntry>,
}

impl FilterChain {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub fn add(&mut self, entry: FilterEntry) -> Result<(), FilterError> {
        if self.entries.len() >= MAX_FILTERS_PER_SOURCE {
            return Err(FilterError::TooManyFilters);
        }
        self.entries.push(entry);
        Ok(())
    }

    pub fn remove(&mut self, index: usize) -> Result<FilterEntry, FilterError> {
        if index >= self.entries.len() {
            return Err(FilterError::IndexOutOfBounds);
        }
        Ok(self.entries.remove(index))
    }

    pub fn move_filter(&mut self, from: usize, to: usize) -> Result<(), FilterError> {
        if from >= self.entries.len() || to >= self.entries.len() {
            return Err(FilterError::IndexOutOfBounds);
        }
        let item = self.entries.remove(from);
        self.entries.insert(to, item);
        Ok(())
    }

    pub fn set_enabled(&mut self, index: usize, enabled: bool) -> Result<(), FilterError> {
        let entry = self
            .entries
            .get_mut(index)
            .ok_or(FilterError::IndexOutOfBounds)?;
        entry.enabled = enabled;
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Input segmentation prediction supplied to [`VideoFilter::AiBackgroundMatte`].
#[derive(Clone, Copy, Debug)]
pub enum AiMatteInput<'a> {
    /// Inference succeeded with per-pixel foreground alpha probability `[0.0..=1.0]`.
    Success(&'a [f32]),
    /// Inference failed or timed out — filter MUST fail closed (hide source completely).
    InferenceFailed,
    /// No model result is available — filter MUST fail closed (hide source completely).
    Unavailable,
}

/// Status emitted after evaluating `AiBackgroundMatte`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AiMatteStatus {
    NotRun,
    Applied,
    FailedClosedHidden,
}

/// Per-frame runtime inputs & persistent temporal state for evaluating a `FilterChain`.
#[derive(Clone, Debug, Default)]
pub struct FilterContext {
    pub timestamp_us: i64,
    pub frame_duration_ms: f32,
    pub prev_frame: Option<FrameBuffer>,
    pub prev_matte_alpha: Option<Vec<f32>>,
    pub render_delay_ring: VecDeque<FrameBuffer>,
    pub video_delay_ring: VecDeque<FrameBuffer>,
    pub ai_matte_status: AiMatteStatus,
    pub last_picked_chroma: Option<[f32; 3]>,
}

impl Default for AiMatteStatus {
    fn default() -> Self {
        Self::NotRun
    }
}

impl FilterContext {
    pub fn new() -> Self {
        Self {
            timestamp_us: 0,
            frame_duration_ms: 16.666_666,
            prev_frame: None,
            prev_matte_alpha: None,
            render_delay_ring: VecDeque::new(),
            video_delay_ring: VecDeque::new(),
            ai_matte_status: AiMatteStatus::NotRun,
            last_picked_chroma: None,
        }
    }
}

const EXP_LUT_N: usize = 1024;
const EXP_LUT_N_F32: f32 = EXP_LUT_N as f32;
const EXP_LUT_U_MAX: f32 = 16.0;
const EXP_LUT_SCALE: f32 = EXP_LUT_N_F32 / EXP_LUT_U_MAX; // 64.0

/// Compile-time `exp(-u)` (`u >= 0`) accurate to f64 precision via range reduction + 14-term Taylor.
const fn const_exp_neg_f64(u: f64) -> f64 {
    const LN2: f64 = core::f64::consts::LN_2;
    let k = (u / LN2 + 0.5) as i32;
    let r = u - (k as f64) * LN2;
    let x = -r;
    let mut term = 1.0_f64;
    let mut sum = 1.0_f64;
    let mut n = 1;
    while n <= 14 {
        term *= x / (n as f64);
        sum += term;
        n += 1;
    }
    let mut i = 0;
    while i < k {
        sum *= 0.5_f64;
        i += 1;
    }
    sum
}

/// Compile-time `[val, slope]` LUT for `exp(-u)` on `u in [0, 16]` with sentinel `[0, 0]` at `1024`.
/// Linear interpolation error is bounded by `(1/64)^2 / 8 = 3.05e-5` everywhere on `[0, ∞)`.
const EXP_NEG_LUT: [[f32; 2]; EXP_LUT_N + 1] = {
    let mut table = [[0.0_f32; 2]; EXP_LUT_N + 1];
    let step = (EXP_LUT_U_MAX as f64) / (EXP_LUT_N as f64);
    let mut i = 0;
    while i < EXP_LUT_N {
        let v0 = const_exp_neg_f64((i as f64) * step) as f32;
        let v1 = const_exp_neg_f64(((i + 1) as f64) * step) as f32;
        table[i] = [v0, v1 - v0];
        i += 1;
    }
    table[EXP_LUT_N] = [0.0, 0.0];
    table
};

/// Branchless LUT evaluation of `exp(-u)` from pre-scaled `t = u * EXP_LUT_SCALE` (`t >= 0`).
#[inline(always)]
fn exp_neg_lut_scaled(t: f32) -> f32 {
    let tc = t.min(EXP_LUT_N_F32);
    let idx = (tc as usize).min(EXP_LUT_N);
    let entry = EXP_NEG_LUT[idx];
    entry[0] + entry[1] * (tc - idx as f32)
}

/// Pure-arithmetic SIMD-vectorizable `2^(-x)` for `x >= 0.0` (exact endpoints, max err `6.02e-6`).
/// Uses Estrin's scheme (degree-4 minimax) for minimum critical-path latency and register pressure.
/// Clamps `x >= 32.0` (and NaN) so output is `<= 2.33e-10` without subnormals or branches.
#[inline(always)]
fn fast_exp2_neg(x: f32) -> f32 {
    let xc = x.min(32.0);
    let k = xc as u32;
    let f = xc - (k as f32);
    let f2 = f * f;
    let p01 = 1.0 - 0.693_115_773 * f;
    let p23 = 0.239_625_984 - 0.053_359_043 * f;
    let p = p01 + f2 * (p23 + 0.006_848_832 * f2);
    let pow2 = f32::from_bits(127u32.wrapping_sub(k) << 23);
    pow2 * p
}

/// Fast IEEE-754 exponent/mantissa LUT for `powf(v, exponent)` across `[2^-24, 2^15]`
/// (deep linear shadows through 32,768-nit HDR) with `< 1e-5` relative error.
const POW_EXP_MIN: i32 = -24;
const POW_EXP_MAX: i32 = 15;
const POW_EXP_LEN: usize = (POW_EXP_MAX - POW_EXP_MIN + 1) as usize;
const POW_EXP_BIAS_MIN: usize = (127 + POW_EXP_MIN) as usize;
const POW_EXP_BIAS_MAX: usize = (127 + POW_EXP_MAX) as usize;
const POW_MANT_BITS: usize = 8;
const POW_MANT_LEN: usize = 1 << POW_MANT_BITS; // 256

struct PowLut {
    exp_pow: [f32; POW_EXP_LEN],
    mant_pow: [[f32; 2]; POW_MANT_LEN],
    exponent: f32,
    is_identity: bool,
}

impl PowLut {
    fn new(exponent: f32) -> Self {
        let is_identity = absf(exponent - 1.0) <= 1e-6;
        let mut exp_pow = [1.0_f32; POW_EXP_LEN];
        let mut mant_pow = [[1.0_f32, 0.0_f32]; POW_MANT_LEN];
        if !is_identity {
            for i in 0..POW_EXP_LEN {
                let e = POW_EXP_MIN + i as i32;
                exp_pow[i] = powf(2.0, (e as f32) * exponent);
            }
            let inv_n = 1.0 / (POW_MANT_LEN as f32);
            let mut prev = 1.0_f32;
            for i in 0..POW_MANT_LEN {
                let next = powf(1.0 + ((i + 1) as f32) * inv_n, exponent);
                mant_pow[i] = [prev, next - prev];
                prev = next;
            }
        }
        Self {
            exp_pow,
            mant_pow,
            exponent,
            is_identity,
        }
    }

    #[inline(always)]
    fn eval(&self, v: f32) -> f32 {
        if self.is_identity {
            return v;
        }
        if v <= 0.0 {
            return 0.0;
        }
        let bits = v.to_bits();
        let exp_biased = (bits >> 23) as usize;
        if exp_biased >= POW_EXP_BIAS_MIN && exp_biased <= POW_EXP_BIAS_MAX {
            let e_idx = exp_biased - POW_EXP_BIAS_MIN;
            let mant = bits & 0x007F_FFFF;
            let m_idx = (mant >> (23 - POW_MANT_BITS)) as usize;
            let frac = (mant & 0x7FFF) as f32 * (1.0 / 32768.0);
            let mp = self.mant_pow[m_idx];
            self.exp_pow[e_idx] * (mp[0] + mp[1] * frac)
        } else {
            powf(v, self.exponent)
        }
    }
}

#[inline]
fn prepare_output_frame(dst: &mut FrameBuffer, width: u32, height: u32) {
    let count = (width as usize) * (height as usize);
    dst.width = width;
    dst.height = height;
    dst.pixels.resize(count, [0.0; 4]);
}

#[inline]
fn copy_frame_into_opt(dst: &mut Option<FrameBuffer>, src: &FrameBuffer) {
    if let Some(existing) = dst.as_mut() {
        existing.width = src.width;
        existing.height = src.height;
        existing.pixels.clear();
        existing.pixels.extend_from_slice(&src.pixels);
    } else {
        *dst = Some(src.clone());
    }
}

#[inline]
fn is_out_of_place_filter(filter: &VideoFilter) -> bool {
    matches!(
        filter,
        VideoFilter::Deinterlace { .. }
            | VideoFilter::Denoise { .. }
            | VideoFilter::Sharpen { .. }
            | VideoFilter::CropPad { .. }
            | VideoFilter::ScaleAspect { .. }
            | VideoFilter::Scroll { .. }
            | VideoFilter::DropShadow { .. }
            | VideoFilter::RenderDelay { .. }
            | VideoFilter::VideoDelay { .. }
    )
}

/// Evaluates an entire [`FilterChain`] over `input` with stateful temporal buffers,
/// optional AI matte inference output, and optional live composited background for `LightWrap`.
pub fn process_filter_chain(
    chain: &FilterChain,
    input: &FrameBuffer,
    ctx: &mut FilterContext,
    ai_input: AiMatteInput<'_>,
    composited_bg: Option<&FrameBuffer>,
) -> Result<FrameBuffer, FilterError> {
    ctx.ai_matte_status = AiMatteStatus::NotRun;

    let mut current: Option<FrameBuffer> = None;
    let mut scratch = FrameBuffer {
        width: 0,
        height: 0,
        pixels: Vec::new(),
    };

    for entry in &chain.entries {
        if !entry.enabled {
            continue;
        }
        if current.is_none() {
            if is_out_of_place_filter(&entry.filter) {
                current = Some(apply_video_filter(
                    &entry.filter,
                    input,
                    ctx,
                    ai_input,
                    composited_bg,
                )?);
            } else {
                let mut buf = input.clone();
                apply_video_filter_in_place(
                    &entry.filter,
                    &mut buf,
                    &mut scratch,
                    ctx,
                    ai_input,
                    composited_bg,
                )?;
                current = Some(buf);
            }
        } else if let Some(ref mut cur) = current {
            apply_video_filter_in_place(
                &entry.filter,
                cur,
                &mut scratch,
                ctx,
                ai_input,
                composited_bg,
            )?;
        }
    }

    copy_frame_into_opt(&mut ctx.prev_frame, input);
    Ok(current.unwrap_or_else(|| input.clone()))
}

/// Applies a single [`VideoFilter`] in place on `frame`, reusing `scratch` as a double buffer
/// for spatial stages so multi-filter chains avoid per-stage full-frame clones.
fn apply_video_filter_in_place(
    filter: &VideoFilter,
    frame: &mut FrameBuffer,
    scratch: &mut FrameBuffer,
    ctx: &mut FilterContext,
    ai_input: AiMatteInput<'_>,
    composited_bg: Option<&FrameBuffer>,
) -> Result<(), FilterError> {
    match filter {
        VideoFilter::Deinterlace {
            mode,
            top_field_first,
        } => {
            apply_deinterlace_into(
                frame,
                scratch,
                ctx.prev_frame.as_ref(),
                *mode,
                *top_field_first,
            );
            core::mem::swap(frame, scratch);
            Ok(())
        }
        VideoFilter::Denoise {
            temporal_strength,
            chroma_strength,
            radius,
        } => {
            apply_denoise_into(
                frame,
                scratch,
                ctx.prev_frame.as_ref(),
                *temporal_strength,
                *chroma_strength,
                *radius,
            );
            core::mem::swap(frame, scratch);
            Ok(())
        }
        VideoFilter::ColorWheels4Way {
            lift,
            gamma,
            gain,
            offset,
            saturation,
        } => {
            apply_color_wheels_in_place(frame, *lift, *gamma, *gain, *offset, *saturation);
            Ok(())
        }
        VideoFilter::LegacyColor {
            brightness,
            contrast,
            gamma,
            saturation,
            hue_shift_deg,
            opacity,
        } => {
            apply_legacy_color_in_place(
                frame,
                *brightness,
                *contrast,
                *gamma,
                *saturation,
                *hue_shift_deg,
                *opacity,
            );
            Ok(())
        }
        VideoFilter::Sharpen { amount } => {
            let k = amount.clamp(0.0, 2.0);
            if k > 1e-6 {
                apply_sharpen_into(frame, scratch, k);
                core::mem::swap(frame, scratch);
            }
            Ok(())
        }
        VideoFilter::ChromaKey {
            key_color_rgb,
            auto_backdrop_pick,
            similarity,
            smoothness,
            spill_suppression,
        } => {
            let key = if *auto_backdrop_pick {
                let picked = auto_pick_backdrop_color(frame);
                ctx.last_picked_chroma = Some(picked);
                picked
            } else {
                *key_color_rgb
            };
            apply_chroma_key_in_place(frame, key, *similarity, *smoothness, *spill_suppression);
            Ok(())
        }
        VideoFilter::ColorKey {
            key_color_rgb,
            similarity,
            smoothness,
        } => {
            apply_color_key_in_place(frame, *key_color_rgb, *similarity, *smoothness);
            Ok(())
        }
        VideoFilter::LumaKey {
            luma_max,
            luma_max_smooth,
            luma_min,
            luma_min_smooth,
            invert,
        } => {
            apply_luma_key_in_place(
                frame,
                *luma_max,
                *luma_max_smooth,
                *luma_min,
                *luma_min_smooth,
                *invert,
            );
            Ok(())
        }
        VideoFilter::ApplyLut { lut, intensity, .. } => {
            apply_lut_in_place(frame, lut, *intensity);
            Ok(())
        }
        VideoFilter::ImageMaskBlend {
            mode,
            mask,
            color,
            stretch,
        } => {
            apply_image_mask_blend_in_place(frame, *mode, mask.as_ref(), *color, *stretch);
            Ok(())
        }
        VideoFilter::CropPad {
            top,
            right,
            bottom,
            left,
            pad_color,
        } => {
            *frame = apply_crop_pad(frame, *top, *right, *bottom, *left, *pad_color)?;
            Ok(())
        }
        VideoFilter::ScaleAspect {
            target_width,
            target_height,
            scaler,
            aspect_mode,
        } => {
            *frame = apply_scale_aspect(
                frame,
                *target_width,
                *target_height,
                *scaler,
                *aspect_mode,
            )?;
            Ok(())
        }
        VideoFilter::Scroll {
            speed_x_px_s,
            speed_y_px_s,
            loop_wrap,
            limit_width,
            limit_height,
        } => {
            *frame = apply_scroll(
                frame,
                ctx.timestamp_us,
                *speed_x_px_s,
                *speed_y_px_s,
                *loop_wrap,
                *limit_width,
                *limit_height,
            )?;
            Ok(())
        }
        VideoFilter::Blur {
            kind,
            radius,
            passes,
        } => {
            apply_blur_in_place(frame, *kind, *radius, *passes);
            Ok(())
        }
        VideoFilter::DropShadow {
            offset_x,
            offset_y,
            blur_radius,
            color,
            spread,
        } => {
            *frame = apply_drop_shadow(
                frame,
                *offset_x,
                *offset_y,
                *blur_radius,
                *color,
                *spread,
            );
            Ok(())
        }
        VideoFilter::RenderDelay { delay_ms } => {
            let w = frame.width;
            let h = frame.height;
            let frame_ms = ctx.frame_duration_ms.max(1.0);
            let target_len = ((*delay_ms as f32 / frame_ms) + 0.5) as usize;
            let cap = target_len.min(60);
            let owned = core::mem::replace(
                frame,
                FrameBuffer {
                    width: 0,
                    height: 0,
                    pixels: Vec::new(),
                },
            );
            ctx.render_delay_ring.push_back(owned);
            *frame = if ctx.render_delay_ring.len() > cap {
                ctx.render_delay_ring.pop_front().unwrap()
            } else {
                FrameBuffer::new(w, h).map_err(|_| FilterError::InvalidDimensions)?
            };
            Ok(())
        }
        VideoFilter::VideoDelay {
            delay_ms,
            max_frames,
        } => {
            let w = frame.width;
            let h = frame.height;
            let frame_ms = ctx.frame_duration_ms.max(1.0);
            let target_len = (((*delay_ms as f32 / frame_ms) + 0.5) as usize).min(*max_frames);
            let owned = core::mem::replace(
                frame,
                FrameBuffer {
                    width: 0,
                    height: 0,
                    pixels: Vec::new(),
                },
            );
            ctx.video_delay_ring.push_back(owned);
            while ctx.video_delay_ring.len() > (*max_frames).max(1) {
                ctx.video_delay_ring.pop_front();
            }
            *frame = if target_len == 0 {
                ctx.video_delay_ring.pop_back().unwrap()
            } else if ctx.video_delay_ring.len() > target_len {
                ctx.video_delay_ring.pop_front().unwrap()
            } else {
                FrameBuffer::new(w, h).map_err(|_| FilterError::InvalidDimensions)?
            };
            Ok(())
        }
        VideoFilter::AiBackgroundMatte {
            mode,
            blur_radius,
            feather,
            temporal_smoothing,
            edge_refine_radius,
            ..
        } => {
            apply_ai_background_matte_in_place(
                frame,
                ai_input,
                ctx,
                *mode,
                *blur_radius,
                *feather,
                *temporal_smoothing,
                *edge_refine_radius,
            );
            Ok(())
        }
        VideoFilter::LightWrap {
            intensity,
            radius,
            luma_threshold,
            soft_bleed,
        } => {
            apply_light_wrap_in_place(
                frame,
                composited_bg,
                *intensity,
                *radius,
                *luma_threshold,
                *soft_bleed,
            );
            Ok(())
        }
        VideoFilter::HdrToneMap {
            method,
            source_peak_nits,
            target_peak_nits,
            desaturate_highlights,
        } => {
            apply_hdr_tonemap_in_place(
                frame,
                *method,
                *source_peak_nits,
                *target_peak_nits,
                *desaturate_highlights,
            );
            Ok(())
        }
        VideoFilter::SdrOnHdr {
            sdr_white_nits,
            paper_white_scale,
            expand_highlights,
        } => {
            apply_sdr_on_hdr_in_place(frame, *sdr_white_nits, *paper_white_scale, *expand_highlights);
            Ok(())
        }
    }
}

/// Evaluates a single [`VideoFilter`] onto `input`.
pub fn apply_video_filter(
    filter: &VideoFilter,
    input: &FrameBuffer,
    ctx: &mut FilterContext,
    ai_input: AiMatteInput<'_>,
    composited_bg: Option<&FrameBuffer>,
) -> Result<FrameBuffer, FilterError> {
    if !is_out_of_place_filter(filter) {
        let mut out = input.clone();
        let mut scratch = FrameBuffer {
            width: 0,
            height: 0,
            pixels: Vec::new(),
        };
        apply_video_filter_in_place(filter, &mut out, &mut scratch, ctx, ai_input, composited_bg)?;
        return Ok(out);
    }

    match filter {
        VideoFilter::Deinterlace {
            mode,
            top_field_first,
        } => {
            let mut out = FrameBuffer {
                width: 0,
                height: 0,
                pixels: Vec::new(),
            };
            apply_deinterlace_into(
                input,
                &mut out,
                ctx.prev_frame.as_ref(),
                *mode,
                *top_field_first,
            );
            Ok(out)
        }
        VideoFilter::Denoise {
            temporal_strength,
            chroma_strength,
            radius,
        } => {
            let mut out = FrameBuffer {
                width: 0,
                height: 0,
                pixels: Vec::new(),
            };
            apply_denoise_into(
                input,
                &mut out,
                ctx.prev_frame.as_ref(),
                *temporal_strength,
                *chroma_strength,
                *radius,
            );
            Ok(out)
        }
        VideoFilter::Sharpen { amount } => {
            let k = amount.clamp(0.0, 2.0);
            if k <= 1e-6 {
                return Ok(input.clone());
            }
            let mut out = FrameBuffer {
                width: 0,
                height: 0,
                pixels: Vec::new(),
            };
            apply_sharpen_into(input, &mut out, k);
            Ok(out)
        }
        VideoFilter::CropPad {
            top,
            right,
            bottom,
            left,
            pad_color,
        } => apply_crop_pad(input, *top, *right, *bottom, *left, *pad_color),
        VideoFilter::ScaleAspect {
            target_width,
            target_height,
            scaler,
            aspect_mode,
        } => apply_scale_aspect(
            input,
            *target_width,
            *target_height,
            *scaler,
            *aspect_mode,
        ),
        VideoFilter::Scroll {
            speed_x_px_s,
            speed_y_px_s,
            loop_wrap,
            limit_width,
            limit_height,
        } => apply_scroll(
            input,
            ctx.timestamp_us,
            *speed_x_px_s,
            *speed_y_px_s,
            *loop_wrap,
            *limit_width,
            *limit_height,
        ),
        VideoFilter::DropShadow {
            offset_x,
            offset_y,
            blur_radius,
            color,
            spread,
        } => Ok(apply_drop_shadow(
            input,
            *offset_x,
            *offset_y,
            *blur_radius,
            *color,
            *spread,
        )),
        VideoFilter::RenderDelay { delay_ms } => {
            let frame_ms = ctx.frame_duration_ms.max(1.0);
            let target_len = ((*delay_ms as f32 / frame_ms) + 0.5) as usize;
            let cap = target_len.min(60);
            ctx.render_delay_ring.push_back(input.clone());
            if ctx.render_delay_ring.len() > cap {
                Ok(ctx.render_delay_ring.pop_front().unwrap())
            } else {
                FrameBuffer::new(input.width, input.height)
                    .map_err(|_| FilterError::InvalidDimensions)
            }
        }
        VideoFilter::VideoDelay {
            delay_ms,
            max_frames,
        } => {
            let frame_ms = ctx.frame_duration_ms.max(1.0);
            let target_len = (((*delay_ms as f32 / frame_ms) + 0.5) as usize).min(*max_frames);
            ctx.video_delay_ring.push_back(input.clone());
            while ctx.video_delay_ring.len() > (*max_frames).max(1) {
                ctx.video_delay_ring.pop_front();
            }
            if target_len == 0 {
                Ok(ctx.video_delay_ring.pop_back().unwrap())
            } else if ctx.video_delay_ring.len() > target_len {
                Ok(ctx.video_delay_ring.pop_front().unwrap())
            } else {
                FrameBuffer::new(input.width, input.height)
                    .map_err(|_| FilterError::InvalidDimensions)
            }
        }
        _ => unreachable!("handled by in-place fast path"),
    }
}

/// Automatically detects the dominant backdrop chroma key color from image borders.
pub fn auto_pick_backdrop_color(frame: &FrameBuffer) -> [f32; 3] {
    let w = frame.width as usize;
    let h = frame.height as usize;
    if w == 0 || h == 0 || frame.pixels.len() < w.saturating_mul(h) {
        return [0.0, 0.7, 0.0];
    }

    const BINS: usize = 16;
    const INV_CB: f32 = 1.0 / 1.8556;
    const INV_CR: f32 = 1.0 / 1.5748;
    const MIN_CHROMA2: f32 = 0.04 * 0.04;
    const BIN_SCALE: f32 = BINS as f32 - 0.001;

    let mut counts = [0u32; BINS * BINS];
    let mut sums = [[0.0_f32; 3]; BINS * BINS];

    let border_x = (w / 10).max(1).min(w);
    let border_y = (h / 10).max(1).min(h);
    let bot_y0 = (h - border_y).max(border_y);
    let right_x0 = (w - border_x).max(border_x);

    let mut accumulate_slice = |slice: &[LinearRgba]| {
        for &p in slice {
            if p[3] < 0.2 {
                continue;
            }
            let y = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
            let cb = (p[2] - y) * INV_CB;
            let cr = (p[0] - y) * INV_CR;
            if cb * cb + cr * cr < MIN_CHROMA2 {
                continue;
            }
            let bx = (((cb + 0.5) * BIN_SCALE) as usize).min(BINS - 1);
            let by = (((cr + 0.5) * BIN_SCALE) as usize).min(BINS - 1);
            let bin = by * BINS + bx;
            counts[bin] += 1;
            sums[bin][0] += p[0];
            sums[bin][1] += p[1];
            sums[bin][2] += p[2];
        }
    };

    // Top border band
    accumulate_slice(&frame.pixels[..border_y * w]);
    // Left and right strips of middle rows (skips ~81% interior completely!)
    for y in border_y..bot_y0 {
        let row = &frame.pixels[y * w..(y + 1) * w];
        accumulate_slice(&row[..border_x]);
        if right_x0 < w {
            accumulate_slice(&row[right_x0..w]);
        }
    }
    // Bottom border band
    if bot_y0 < h {
        accumulate_slice(&frame.pixels[bot_y0 * w..h * w]);
    }

    let mut best_bin = 0;
    let mut best_count = 0;
    for (idx, &cnt) in counts.iter().enumerate() {
        if cnt > best_count {
            best_count = cnt;
            best_bin = idx;
        }
    }

    if best_count == 0 {
        let tl = frame.pixels[0];
        let tr = frame.pixels[w - 1];
        [
            0.5 * (tl[0] + tr[0]),
            0.5 * (tl[1] + tr[1]),
            0.5 * (tl[2] + tr[2]),
        ]
    } else {
        let inv = 1.0 / best_count as f32;
        [
            sums[best_bin][0] * inv,
            sums[best_bin][1] * inv,
            sums[best_bin][2] * inv,
        ]
    }
}

#[inline(always)]
fn smoothstep_preinv(edge0: f32, inv_span: f32, x: f32) -> f32 {
    let t = clamp01((x - edge0) * inv_span);
    t * t * (3.0 - 2.0 * t)
}

fn apply_deinterlace_into(
    frame: &FrameBuffer,
    out: &mut FrameBuffer,
    prev: Option<&FrameBuffer>,
    mode: DeinterlaceMode,
    top_field_first: bool,
) {
    let w = frame.width;
    let h = frame.height;
    prepare_output_frame(out, w, h);
    if w == 0 || h == 0 || frame.pixels.len() < (w as usize).saturating_mul(h as usize) {
        return;
    }
    let keep_parity = if top_field_first { 0 } else { 1 };
    let wu = w as usize;
    let prev_matching = prev.filter(|pf| pf.width == w && pf.height == h && pf.pixels.len() >= wu * (h as usize));
    const INV_MOTION_SPAN: f32 = 1.0 / (0.12 - 0.02);

    for y in 0..h {
        let is_kept = (y % 2) == keep_parity;
        let row_off = (y as usize) * wu;
        let dst_row = &mut out.pixels[row_off..row_off + wu];
        let src_row = &frame.pixels[row_off..row_off + wu];

        match mode {
            DeinterlaceMode::Discard => {
                if is_kept {
                    dst_row.copy_from_slice(src_row);
                } else {
                    let ref_y = if top_field_first {
                        y.saturating_sub(1)
                    } else {
                        (y + 1).min(h - 1)
                    };
                    let ref_off = (ref_y as usize) * wu;
                    dst_row.copy_from_slice(&frame.pixels[ref_off..ref_off + wu]);
                }
            }
            DeinterlaceMode::Linear => {
                if is_kept {
                    dst_row.copy_from_slice(src_row);
                } else {
                    let prev_off = (y.saturating_sub(1) as usize) * wu;
                    let next_off = ((y + 1).min(h - 1) as usize) * wu;
                    let prev_row = &frame.pixels[prev_off..prev_off + wu];
                    let next_row = &frame.pixels[next_off..next_off + wu];
                    for x in 0..wu {
                        let a = prev_row[x];
                        let b = next_row[x];
                        dst_row[x] = [
                            0.5 * (a[0] + b[0]),
                            0.5 * (a[1] + b[1]),
                            0.5 * (a[2] + b[2]),
                            0.5 * (a[3] + b[3]),
                        ];
                    }
                }
            }
            DeinterlaceMode::Blend => {
                let prev_off = (y.saturating_sub(1) as usize) * wu;
                let next_off = ((y + 1).min(h - 1) as usize) * wu;
                let prev_row = &frame.pixels[prev_off..prev_off + wu];
                let next_row = &frame.pixels[next_off..next_off + wu];
                for x in 0..wu {
                    let prev_line = prev_row[x];
                    let curr_line = src_row[x];
                    let next_line = next_row[x];
                    dst_row[x] = [
                        0.25 * prev_line[0] + 0.5 * curr_line[0] + 0.25 * next_line[0],
                        0.25 * prev_line[1] + 0.5 * curr_line[1] + 0.25 * next_line[1],
                        0.25 * prev_line[2] + 0.5 * curr_line[2] + 0.25 * next_line[2],
                        0.25 * prev_line[3] + 0.5 * curr_line[3] + 0.25 * next_line[3],
                    ];
                }
            }
            DeinterlaceMode::MotionAdaptive => {
                if is_kept {
                    dst_row.copy_from_slice(src_row);
                } else {
                    let prev_off = (y.saturating_sub(1) as usize) * wu;
                    let next_off = ((y + 1).min(h - 1) as usize) * wu;
                    let prev_row = &frame.pixels[prev_off..prev_off + wu];
                    let next_row = &frame.pixels[next_off..next_off + wu];
                    if let Some(pf) = prev_matching {
                        let pf_row = &pf.pixels[row_off..row_off + wu];
                        for x in 0..wu {
                            let curr = src_row[x];
                            let a = prev_row[x];
                            let b = next_row[x];
                            let spatial = [
                                0.5 * (a[0] + b[0]),
                                0.5 * (a[1] + b[1]),
                                0.5 * (a[2] + b[2]),
                                0.5 * (a[3] + b[3]),
                            ];
                            let p = pf_row[x];
                            let motion = absf(curr[0] - p[0])
                                .max(absf(curr[1] - p[1]))
                                .max(absf(curr[2] - p[2]));
                            let m = smoothstep_preinv(0.02, INV_MOTION_SPAN, motion);
                            dst_row[x] = [
                                lerp(curr[0], spatial[0], m),
                                lerp(curr[1], spatial[1], m),
                                lerp(curr[2], spatial[2], m),
                                lerp(curr[3], spatial[3], m),
                            ];
                        }
                    } else {
                        for x in 0..wu {
                            let a = prev_row[x];
                            let b = next_row[x];
                            dst_row[x] = [
                                0.5 * (a[0] + b[0]),
                                0.5 * (a[1] + b[1]),
                                0.5 * (a[2] + b[2]),
                                0.5 * (a[3] + b[3]),
                            ];
                        }
                    }
                }
            }
        }
    }
}

#[inline]
fn fill_denoise_padded_row(
    src_row: &[LinearRgba],
    r: usize,
    y_dst: &mut [f32],
    dr_dst: &mut [f32],
    db_dst: &mut [f32],
) {
    let w = src_row.len();
    for x in 0..w {
        let p = src_row[x];
        let luma = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
        y_dst[r + x] = luma;
        dr_dst[r + x] = p[0] - luma;
        db_dst[r + x] = p[2] - luma;
    }
    let left_y = y_dst[r];
    let left_dr = dr_dst[r];
    let left_db = db_dst[r];
    let right_y = y_dst[r + w - 1];
    let right_dr = dr_dst[r + w - 1];
    let right_db = db_dst[r + w - 1];
    for pad in 0..r {
        y_dst[pad] = left_y;
        dr_dst[pad] = left_dr;
        db_dst[pad] = left_db;
        y_dst[r + w + pad] = right_y;
        dr_dst[r + w + pad] = right_dr;
        db_dst[r + w + pad] = right_db;
    }
}

/// Const-radius specialized spatial guided chroma denoiser over an L1/L2-resident `(2R+1)`-row
/// rolling ring buffer of padded `(y, dr, db)` planes (only ~115 KiB at 1080p r=2 instead of 25 MiB).
/// Processes 8 horizontal pixels at a time with SIMD-vectorizable branchless `fast_exp2_neg`,
/// falling back to `EXP_NEG_LUT` for scalar tail pixels. Zero `expf`, zero divisions, zero
/// `sample_clamped` bounds checks.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn denoise_spatial_streaming<const R: usize>(
    w: usize,
    h: usize,
    frame_pixels: &[LinearRgba],
    prev_pixels: Option<&[LinearRgba]>,
    chroma_s: f32,
    temp_s: f32,
    out_pixels: &mut [LinearRgba],
) {
    const RANGE_SCALE: f32 = (1.0 / 0.005) * EXP_LUT_SCALE; // 12800.0
    const RANGE_LOG2_SCALE: f32 = (1.0 / 0.005) * core::f32::consts::LOG2_E;
    const G_DR_COEFF: f32 = 0.2126 / 0.7152;
    const G_DB_COEFF: f32 = 0.0722 / 0.7152;

    let win = 2 * R + 1;
    let pad_w = w + 2 * R;
    let ring_len = win * pad_w;
    let mut y_ring = vec![0.0_f32; ring_len];
    let mut dr_ring = vec![0.0_f32; ring_len];
    let mut db_ring = vec![0.0_f32; ring_len];

    // Prime initial `win` rows for `y = 0` (exact edge-clamped `sample_clamped` semantics).
    let hi_y = (h - 1) as isize;
    for dy in 0..win {
        let src_y = (dy as isize - R as isize).clamp(0, hi_y) as usize;
        let slot_off = dy * pad_w;
        fill_denoise_padded_row(
            &frame_pixels[src_y * w..(src_y + 1) * w],
            R,
            &mut y_ring[slot_off..slot_off + pad_w],
            &mut dr_ring[slot_off..slot_off + pad_w],
            &mut db_ring[slot_off..slot_off + pad_w],
        );
    }

    let mut row_offs = [0usize; 9];
    let row_span = win + 7;

    for y in 0..h {
        for dy in 0..win {
            row_offs[dy] = ((y + dy) % win) * pad_w;
        }
        let center_row_off = row_offs[R] + R;
        let row_out = y * w;
        let mut x = 0usize;

        while x + 8 <= w {
            let c_pad = center_row_off + x;
            let mut c_luma = [0.0_f32; 8];
            let mut c_dr = [0.0_f32; 8];
            let mut c_db = [0.0_f32; 8];
            c_luma.copy_from_slice(&y_ring[c_pad..c_pad + 8]);
            c_dr.copy_from_slice(&dr_ring[c_pad..c_pad + 8]);
            c_db.copy_from_slice(&db_ring[c_pad..c_pad + 8]);

            let mut sum_dr = [0.0_f32; 8];
            let mut sum_db = [0.0_f32; 8];
            let mut wsum = [0.0_f32; 8];

            for dy in 0..win {
                let row_off = row_offs[dy] + x;
                let ry = &y_ring[row_off..row_off + row_span];
                let rdr = &dr_ring[row_off..row_off + row_span];
                let rdb = &db_ring[row_off..row_off + row_span];
                for dx in 0..win {
                    let ny = &ry[dx..dx + 8];
                    let ndr = &rdr[dx..dx + 8];
                    let ndb = &rdb[dx..dx + 8];
                    for lane in 0..8 {
                        let dl = ny[lane] - c_luma[lane];
                        let wt = fast_exp2_neg((dl * dl) * RANGE_LOG2_SCALE);
                        sum_dr[lane] += ndr[lane] * wt;
                        sum_db[lane] += ndb[lane] * wt;
                        wsum[lane] += wt;
                    }
                }
            }

            let out_slice = &mut out_pixels[row_out + x..row_out + x + 8];
            let src_slice = &frame_pixels[row_out + x..row_out + x + 8];
            if let Some(pf) = prev_pixels {
                let prev_slice = &pf[row_out + x..row_out + x + 8];
                for lane in 0..8 {
                    let inv_w = if wsum[lane] > 1e-6 {
                        1.0 / wsum[lane]
                    } else {
                        0.0
                    };
                    let filt_dr = if wsum[lane] > 1e-6 {
                        sum_dr[lane] * inv_w
                    } else {
                        c_dr[lane]
                    };
                    let filt_db = if wsum[lane] > 1e-6 {
                        sum_db[lane] * inv_w
                    } else {
                        c_db[lane]
                    };
                    let new_dr = lerp(c_dr[lane], filt_dr, chroma_s);
                    let new_db = lerp(c_db[lane], filt_db, chroma_s);
                    let cl = c_luma[lane];
                    let rgb0 = cl + new_dr;
                    let rgb1 = cl - G_DR_COEFF * new_dr - G_DB_COEFF * new_db;
                    let rgb2 = cl + new_db;
                    let p = prev_slice[lane];
                    let diff = absf(rgb0 - p[0])
                        .max(absf(rgb1 - p[1]))
                        .max(absf(rgb2 - p[2]));
                    let blend = temp_s * (1.0 - smoothstep_preinv(0.03, 1.0 / 0.12, diff));
                    out_slice[lane] = [
                        lerp(rgb0, p[0], blend).max(0.0),
                        lerp(rgb1, p[1], blend).max(0.0),
                        lerp(rgb2, p[2], blend).max(0.0),
                        src_slice[lane][3],
                    ];
                }
            } else {
                for lane in 0..8 {
                    let inv_w = if wsum[lane] > 1e-6 {
                        1.0 / wsum[lane]
                    } else {
                        0.0
                    };
                    let filt_dr = if wsum[lane] > 1e-6 {
                        sum_dr[lane] * inv_w
                    } else {
                        c_dr[lane]
                    };
                    let filt_db = if wsum[lane] > 1e-6 {
                        sum_db[lane] * inv_w
                    } else {
                        c_db[lane]
                    };
                    let new_dr = lerp(c_dr[lane], filt_dr, chroma_s);
                    let new_db = lerp(c_db[lane], filt_db, chroma_s);
                    let cl = c_luma[lane];
                    out_slice[lane] = [
                        (cl + new_dr).max(0.0),
                        (cl - G_DR_COEFF * new_dr - G_DB_COEFF * new_db).max(0.0),
                        (cl + new_db).max(0.0),
                        src_slice[lane][3],
                    ];
                }
            }

            x += 8;
        }

        // Scalar tail for remaining `x..w` pixels using precomputed `EXP_NEG_LUT`.
        while x < w {
            let c_pad = center_row_off + x;
            let c_luma = y_ring[c_pad];
            let c_dr = dr_ring[c_pad];
            let c_db = db_ring[c_pad];

            let mut sum_dr = 0.0_f32;
            let mut sum_db = 0.0_f32;
            let mut wsum = 0.0_f32;

            for dy in 0..win {
                let off = row_offs[dy] + x;
                let ry = &y_ring[off..off + win];
                let rdr = &dr_ring[off..off + win];
                let rdb = &db_ring[off..off + win];
                for k in 0..win {
                    let dl = ry[k] - c_luma;
                    let wt = exp_neg_lut_scaled((dl * dl) * RANGE_SCALE);
                    sum_dr += rdr[k] * wt;
                    sum_db += rdb[k] * wt;
                    wsum += wt;
                }
            }

            let inv_w = if wsum > 1e-6 { 1.0 / wsum } else { 0.0 };
            let filt_dr = if wsum > 1e-6 { sum_dr * inv_w } else { c_dr };
            let filt_db = if wsum > 1e-6 { sum_db * inv_w } else { c_db };

            let new_dr = lerp(c_dr, filt_dr, chroma_s);
            let new_db = lerp(c_db, filt_db, chroma_s);
            let mut rgb = [
                c_luma + new_dr,
                c_luma - G_DR_COEFF * new_dr - G_DB_COEFF * new_db,
                c_luma + new_db,
            ];

            let idx = row_out + x;
            if let Some(pf) = prev_pixels {
                let p = pf[idx];
                let diff = absf(rgb[0] - p[0])
                    .max(absf(rgb[1] - p[1]))
                    .max(absf(rgb[2] - p[2]));
                let motion_gate = 1.0 - smoothstep_preinv(0.03, 1.0 / 0.12, diff);
                let blend = temp_s * motion_gate;
                rgb = [
                    lerp(rgb[0], p[0], blend),
                    lerp(rgb[1], p[1], blend),
                    lerp(rgb[2], p[2], blend),
                ];
            }

            out_pixels[idx] = [
                rgb[0].max(0.0),
                rgb[1].max(0.0),
                rgb[2].max(0.0),
                frame_pixels[idx][3],
            ];
            x += 1;
        }

        // Advance rolling ring buffer by overwriting outgoing top row `y % win` with `y + 1 + R`.
        if y + 1 < h {
            let next_src_y = (y + 1 + R).min(h - 1);
            let slot_off = (y % win) * pad_w;
            fill_denoise_padded_row(
                &frame_pixels[next_src_y * w..(next_src_y + 1) * w],
                R,
                &mut y_ring[slot_off..slot_off + pad_w],
                &mut dr_ring[slot_off..slot_off + pad_w],
                &mut db_ring[slot_off..slot_off + pad_w],
            );
        }
    }
}

fn apply_denoise_into(
    frame: &FrameBuffer,
    out: &mut FrameBuffer,
    prev: Option<&FrameBuffer>,
    temporal_strength: f32,
    chroma_strength: f32,
    radius: u8,
) {
    let w = frame.width as usize;
    let h = frame.height as usize;
    prepare_output_frame(out, frame.width, frame.height);
    if w == 0 || h == 0 {
        return;
    }

    let r = (radius as usize).clamp(1, 4);
    let temp_s = clamp01(temporal_strength);
    let chroma_s = clamp01(chroma_strength);
    let prev_pixels = if temp_s > 0.0 {
        prev.filter(|pf| pf.width == frame.width && pf.height == frame.height)
            .map(|pf| pf.pixels.as_slice())
    } else {
        None
    };

    // Fast path when spatial chroma smoothing is disabled: skip 2D window entirely.
    if chroma_s <= 1e-6 {
        if let Some(pf) = prev_pixels {
            for (dst, (&src, &p)) in out
                .pixels
                .iter_mut()
                .zip(frame.pixels.iter().zip(pf.iter()))
            {
                let diff = absf(src[0] - p[0])
                    .max(absf(src[1] - p[1]))
                    .max(absf(src[2] - p[2]));
                let motion_gate = 1.0 - smoothstep_preinv(0.03, 1.0 / 0.12, diff);
                let blend = temp_s * motion_gate;
                *dst = [
                    lerp(src[0], p[0], blend).max(0.0),
                    lerp(src[1], p[1], blend).max(0.0),
                    lerp(src[2], p[2], blend).max(0.0),
                    src[3],
                ];
            }
        } else {
            for (dst, &src) in out.pixels.iter_mut().zip(frame.pixels.iter()) {
                *dst = [src[0].max(0.0), src[1].max(0.0), src[2].max(0.0), src[3]];
            }
        }
        return;
    }

    match r {
        1 => denoise_spatial_streaming::<1>(
            w, h, &frame.pixels, prev_pixels, chroma_s, temp_s, &mut out.pixels,
        ),
        2 => denoise_spatial_streaming::<2>(
            w, h, &frame.pixels, prev_pixels, chroma_s, temp_s, &mut out.pixels,
        ),
        3 => denoise_spatial_streaming::<3>(
            w, h, &frame.pixels, prev_pixels, chroma_s, temp_s, &mut out.pixels,
        ),
        _ => denoise_spatial_streaming::<4>(
            w, h, &frame.pixels, prev_pixels, chroma_s, temp_s, &mut out.pixels,
        ),
    }
}

fn apply_color_wheels_in_place(
    frame: &mut FrameBuffer,
    lift: ColorWheel,
    gamma: ColorWheel,
    gain: ColorWheel,
    offset: ColorWheel,
    saturation: f32,
) {
    let lift_c = [
        lift.r + lift.master,
        lift.g + lift.master,
        lift.b + lift.master,
    ];
    let inv_gamma = [
        1.0 / (gamma.r + gamma.master).max(0.05),
        1.0 / (gamma.g + gamma.master).max(0.05),
        1.0 / (gamma.b + gamma.master).max(0.05),
    ];
    let gain_c = [
        (gain.r + gain.master).max(0.0),
        (gain.g + gain.master).max(0.0),
        (gain.b + gain.master).max(0.0),
    ];
    let offset_c = [
        offset.r + offset.master,
        offset.g + offset.master,
        offset.b + offset.master,
    ];

    // Algebraic fusion: (p + lift*(1 - p)) * gain + offset = p * ((1 - lift) * gain) + (lift * gain + offset)
    let slope = [
        (1.0 - lift_c[0]) * gain_c[0],
        (1.0 - lift_c[1]) * gain_c[1],
        (1.0 - lift_c[2]) * gain_c[2],
    ];
    let bias = [
        lift_c[0] * gain_c[0] + offset_c[0],
        lift_c[1] * gain_c[1] + offset_c[1],
        lift_c[2] * gain_c[2] + offset_c[2],
    ];

    let all_unit_gamma = absf(inv_gamma[0] - 1.0) <= 1e-6
        && absf(inv_gamma[1] - 1.0) <= 1e-6
        && absf(inv_gamma[2] - 1.0) <= 1e-6;

    if all_unit_gamma {
        for p in &mut frame.pixels {
            let r = (p[0] * slope[0] + bias[0]).max(0.0);
            let g = (p[1] * slope[1] + bias[1]).max(0.0);
            let b = (p[2] * slope[2] + bias[2]).max(0.0);
            let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            p[0] = (luma + (r - luma) * saturation).max(0.0);
            p[1] = (luma + (g - luma) * saturation).max(0.0);
            p[2] = (luma + (b - luma) * saturation).max(0.0);
        }
        return;
    }

    if frame.pixels.len() < 512 {
        for p in &mut frame.pixels {
            let r = powf((p[0] * slope[0] + bias[0]).max(0.0), inv_gamma[0]);
            let g = powf((p[1] * slope[1] + bias[1]).max(0.0), inv_gamma[1]);
            let b = powf((p[2] * slope[2] + bias[2]).max(0.0), inv_gamma[2]);
            let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            p[0] = (luma + (r - luma) * saturation).max(0.0);
            p[1] = (luma + (g - luma) * saturation).max(0.0);
            p[2] = (luma + (b - luma) * saturation).max(0.0);
        }
        return;
    }

    let same_gamma = absf(inv_gamma[0] - inv_gamma[1]) <= 1e-6
        && absf(inv_gamma[0] - inv_gamma[2]) <= 1e-6;

    if same_gamma {
        let lut = PowLut::new(inv_gamma[0]);
        for p in &mut frame.pixels {
            let r = lut.eval((p[0] * slope[0] + bias[0]).max(0.0));
            let g = lut.eval((p[1] * slope[1] + bias[1]).max(0.0));
            let b = lut.eval((p[2] * slope[2] + bias[2]).max(0.0));
            let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            p[0] = (luma + (r - luma) * saturation).max(0.0);
            p[1] = (luma + (g - luma) * saturation).max(0.0);
            p[2] = (luma + (b - luma) * saturation).max(0.0);
        }
    } else {
        let lut_r = PowLut::new(inv_gamma[0]);
        let lut_g = PowLut::new(inv_gamma[1]);
        let lut_b = PowLut::new(inv_gamma[2]);
        for p in &mut frame.pixels {
            let r = lut_r.eval((p[0] * slope[0] + bias[0]).max(0.0));
            let g = lut_g.eval((p[1] * slope[1] + bias[1]).max(0.0));
            let b = lut_b.eval((p[2] * slope[2] + bias[2]).max(0.0));
            let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            p[0] = (luma + (r - luma) * saturation).max(0.0);
            p[1] = (luma + (g - luma) * saturation).max(0.0);
            p[2] = (luma + (b - luma) * saturation).max(0.0);
        }
    }
}

/// Composes Rec.709 saturation matrix `S` and hue rotation matrix `H` into a single 3x3 matrix `M = H * S`.
#[inline]
fn build_sat_hue_matrix(saturation: f32, hue_shift_deg: f32) -> [[f32; 3]; 3] {
    let rad = hue_shift_deg * (PI / 180.0);
    let cos_h = cosf(rad);
    let sin_h = sinf(rad);
    let one_minus_cos = 1.0 - cos_h;
    let k = 1.0 / 3.0;
    let sqrt_k = sqrtf(k);

    let ha = cos_h + k * one_minus_cos;
    let hb = k * one_minus_cos - sqrt_k * sin_h;
    let hc = k * one_minus_cos + sqrt_k * sin_h;
    let h_mat = [[ha, hb, hc], [hc, ha, hb], [hb, hc, ha]];

    let om_s = 1.0 - saturation;
    let sr = 0.2126 * om_s;
    let sg = 0.7152 * om_s;
    let sb = 0.0722 * om_s;
    let s_mat = [
        [sr + saturation, sg, sb],
        [sr, sg + saturation, sb],
        [sr, sg, sb + saturation],
    ];

    let mut m = [[0.0_f32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = h_mat[i][0] * s_mat[0][j]
                + h_mat[i][1] * s_mat[1][j]
                + h_mat[i][2] * s_mat[2][j];
        }
    }
    m
}

#[inline(always)]
fn finish_legacy_color_loop<G: Fn(f32) -> f32>(
    pixels: &mut [LinearRgba],
    contrast: f32,
    bias: f32,
    saturation: f32,
    hue_mat: Option<[[f32; 3]; 3]>,
    opacity: f32,
    gamma_fn: G,
) {
    if let Some(m) = hue_mat {
        for p in pixels {
            let r = (gamma_fn(p[0].max(0.0)) * contrast + bias).max(0.0);
            let g = (gamma_fn(p[1].max(0.0)) * contrast + bias).max(0.0);
            let b = (gamma_fn(p[2].max(0.0)) * contrast + bias).max(0.0);
            p[0] = (m[0][0] * r + m[0][1] * g + m[0][2] * b).max(0.0);
            p[1] = (m[1][0] * r + m[1][1] * g + m[1][2] * b).max(0.0);
            p[2] = (m[2][0] * r + m[2][1] * g + m[2][2] * b).max(0.0);
            p[3] = clamp01(p[3] * opacity);
        }
    } else {
        for p in pixels {
            let r = (gamma_fn(p[0].max(0.0)) * contrast + bias).max(0.0);
            let g = (gamma_fn(p[1].max(0.0)) * contrast + bias).max(0.0);
            let b = (gamma_fn(p[2].max(0.0)) * contrast + bias).max(0.0);
            let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            p[0] = (luma + (r - luma) * saturation).max(0.0);
            p[1] = (luma + (g - luma) * saturation).max(0.0);
            p[2] = (luma + (b - luma) * saturation).max(0.0);
            p[3] = clamp01(p[3] * opacity);
        }
    }
}

fn apply_legacy_color_in_place(
    frame: &mut FrameBuffer,
    brightness: f32,
    contrast: f32,
    gamma: f32,
    saturation: f32,
    hue_shift_deg: f32,
    opacity: f32,
) {
    let inv_gamma = 1.0 / gamma.max(0.05);
    let bias = 0.5 * (1.0 - contrast) + brightness;
    let hue_mat = if absf(hue_shift_deg) > 1e-4 {
        Some(build_sat_hue_matrix(saturation, hue_shift_deg))
    } else {
        None
    };

    if absf(inv_gamma - 1.0) <= 1e-6 {
        finish_legacy_color_loop(
            &mut frame.pixels,
            contrast,
            bias,
            saturation,
            hue_mat,
            opacity,
            |v| v,
        );
    } else if frame.pixels.len() >= 512 {
        let lut = PowLut::new(inv_gamma);
        finish_legacy_color_loop(
            &mut frame.pixels,
            contrast,
            bias,
            saturation,
            hue_mat,
            opacity,
            |v| lut.eval(v),
        );
    } else {
        finish_legacy_color_loop(
            &mut frame.pixels,
            contrast,
            bias,
            saturation,
            hue_mat,
            opacity,
            |v| powf(v, inv_gamma),
        );
    }
}

fn apply_sharpen_into(frame: &FrameBuffer, out: &mut FrameBuffer, k: f32) {
    let w = frame.width as usize;
    let h = frame.height as usize;
    prepare_output_frame(out, frame.width, frame.height);
    if w == 0 || h == 0 || frame.pixels.len() < w.saturating_mul(h) {
        return;
    }
    let center_w = 1.0 + 4.0 * k;

    for y in 0..h {
        let row_c = &frame.pixels[y * w..(y + 1) * w];
        let row_n = &frame.pixels[y.saturating_sub(1) * w..(y.saturating_sub(1) + 1) * w];
        let row_s = &frame.pixels[(y + 1).min(h - 1) * w..((y + 1).min(h - 1) + 1) * w];
        let dst = &mut out.pixels[y * w..(y + 1) * w];

        if w == 1 {
            let c = row_c[0];
            let n = row_n[0];
            let s = row_s[0];
            dst[0] = [
                (c[0] * center_w - k * (n[0] + s[0] + c[0] + c[0])).max(0.0),
                (c[1] * center_w - k * (n[1] + s[1] + c[1] + c[1])).max(0.0),
                (c[2] * center_w - k * (n[2] + s[2] + c[2] + c[2])).max(0.0),
                c[3],
            ];
            continue;
        }

        // Left edge x = 0
        {
            let c = row_c[0];
            let n = row_n[0];
            let s = row_s[0];
            let e = row_c[1];
            dst[0] = [
                (c[0] * center_w - k * (n[0] + s[0] + c[0] + e[0])).max(0.0),
                (c[1] * center_w - k * (n[1] + s[1] + c[1] + e[1])).max(0.0),
                (c[2] * center_w - k * (n[2] + s[2] + c[2] + e[2])).max(0.0),
                c[3],
            ];
        }
        // Interior x in 1..(w - 1) — zipped slices eliminate all bounds checks & auto-vectorize cleanly.
        let dst_mid = &mut dst[1..w - 1];
        let c_mid = &row_c[1..w - 1];
        let w_mid = &row_c[0..w - 2];
        let e_mid = &row_c[2..w];
        let n_mid = &row_n[1..w - 1];
        let s_mid = &row_s[1..w - 1];
        for i in 0..dst_mid.len() {
            let c = c_mid[i];
            let n = n_mid[i];
            let s = s_mid[i];
            let wp = w_mid[i];
            let ep = e_mid[i];
            dst_mid[i] = [
                (c[0] * center_w - k * (n[0] + s[0] + wp[0] + ep[0])).max(0.0),
                (c[1] * center_w - k * (n[1] + s[1] + wp[1] + ep[1])).max(0.0),
                (c[2] * center_w - k * (n[2] + s[2] + wp[2] + ep[2])).max(0.0),
                c[3],
            ];
        }
        // Right edge x = w - 1
        {
            let last = w - 1;
            let c = row_c[last];
            let n = row_n[last];
            let s = row_s[last];
            let wp = row_c[last - 1];
            dst[last] = [
                (c[0] * center_w - k * (n[0] + s[0] + wp[0] + c[0])).max(0.0),
                (c[1] * center_w - k * (n[1] + s[1] + wp[1] + c[1])).max(0.0),
                (c[2] * center_w - k * (n[2] + s[2] + wp[2] + c[2])).max(0.0),
                c[3],
            ];
        }
    }
}

#[inline(always)]
fn chroma_key_loop<F: FnMut(&mut LinearRgba, f32, f32, f32)>(
    pixels: &mut [LinearRgba],
    key_cb: f32,
    key_cr: f32,
    sim: f32,
    inv_sm: f32,
    sim2: f32,
    hi2: f32,
    mut despill_fn: F,
) {
    const INV_CB: f32 = 1.0 / 1.8556;
    const INV_CR: f32 = 1.0 / 1.5748;
    for p in pixels {
        let y = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
        let cb = (p[2] - y) * INV_CB;
        let cr = (p[0] - y) * INV_CR;
        let dcb = cb - key_cb;
        let dcr = cr - key_cr;
        let dist2 = dcb * dcb + dcr * dcr;
        let key_alpha = if dist2 <= sim2 {
            0.0
        } else if dist2 >= hi2 {
            1.0
        } else {
            smoothstep_preinv(sim, inv_sm, sqrtf(dist2))
        };
        p[3] = clamp01(p[3] * key_alpha);
        despill_fn(p, y, cb, cr);
    }
}

fn apply_chroma_key_in_place(
    frame: &mut FrameBuffer,
    key_rgb: [f32; 3],
    similarity: f32,
    smoothness: f32,
    spill_suppression: f32,
) {
    let key_ycc = rgb_to_ycbcr_709(key_rgb);
    let key_cb = key_ycc[1];
    let key_cr = key_ycc[2];
    let key_mag = sqrtf(key_cb * key_cb + key_cr * key_cr);
    let key_dir = if key_mag > 1e-5 {
        [key_cb / key_mag, key_cr / key_mag]
    } else {
        [0.0, 0.0]
    };

    let sim = similarity.max(1e-4);
    let sm = smoothness.max(1e-4);
    let inv_sm = 1.0 / sm;
    let hi = sim + sm;
    let sim2 = sim * sim;
    let hi2 = hi * hi;
    let spill = clamp01(spill_suppression);

    if spill <= 0.0 || key_mag <= 1e-5 {
        chroma_key_loop(&mut frame.pixels, key_cb, key_cr, sim, inv_sm, sim2, hi2, |_, _, _, _| {});
    } else if key_rgb[1] > key_rgb[0] * 1.3 && key_rgb[1] > key_rgb[2] * 1.3 {
        chroma_key_loop(&mut frame.pixels, key_cb, key_cr, sim, inv_sm, sim2, hi2, |p, _, cb, cr| {
            if cb * key_dir[0] + cr * key_dir[1] > 0.0 {
                let cap = p[0].max(p[2]);
                if p[1] > cap {
                    p[1] = lerp(p[1], cap, spill);
                }
            }
        });
    } else if key_rgb[2] > key_rgb[0] * 1.3 && key_rgb[2] > key_rgb[1] * 1.3 {
        chroma_key_loop(&mut frame.pixels, key_cb, key_cr, sim, inv_sm, sim2, hi2, |p, _, cb, cr| {
            if cb * key_dir[0] + cr * key_dir[1] > 0.0 {
                let cap = p[0].max(p[1]);
                if p[2] > cap {
                    p[2] = lerp(p[2], cap, spill);
                }
            }
        });
    } else if key_rgb[0] > key_rgb[1] * 1.3 && key_rgb[0] > key_rgb[2] * 1.3 {
        chroma_key_loop(&mut frame.pixels, key_cb, key_cr, sim, inv_sm, sim2, hi2, |p, _, cb, cr| {
            if cb * key_dir[0] + cr * key_dir[1] > 0.0 {
                let cap = p[1].max(p[2]);
                if p[0] > cap {
                    p[0] = lerp(p[0], cap, spill);
                }
            }
        });
    } else {
        chroma_key_loop(&mut frame.pixels, key_cb, key_cr, sim, inv_sm, sim2, hi2, |p, y, cb, cr| {
            let proj = cb * key_dir[0] + cr * key_dir[1];
            if proj > 0.0 {
                let new_cb = cb - spill * proj * key_dir[0];
                let new_cr = cr - spill * proj * key_dir[1];
                let new_y = (y - spill * proj * 0.5).max(0.0);
                let despill = ycbcr_709_to_rgb([new_y, new_cb, new_cr]);
                p[0] = despill[0].max(0.0);
                p[1] = despill[1].max(0.0);
                p[2] = despill[2].max(0.0);
            }
        });
    }
}

fn apply_color_key_in_place(
    frame: &mut FrameBuffer,
    key_rgb: [f32; 3],
    similarity: f32,
    smoothness: f32,
) {
    let sim = similarity.max(1e-4);
    let sm = smoothness.max(1e-4);
    let inv_sm = 1.0 / sm;
    let hi = sim + sm;
    let sim2 = sim * sim;
    let hi2 = hi * hi;
    let kr = key_rgb[0];
    let kg = key_rgb[1];
    let kb = key_rgb[2];
    for p in &mut frame.pixels {
        let dr = p[0] - kr;
        let dg = p[1] - kg;
        let db = p[2] - kb;
        let dist2 = dr * dr + dg * dg + db * db;
        let mask = if dist2 <= sim2 {
            0.0
        } else if dist2 >= hi2 {
            1.0
        } else {
            smoothstep_preinv(sim, inv_sm, sqrtf(dist2))
        };
        p[3] = clamp01(p[3] * mask);
    }
}

fn apply_luma_key_in_place(
    frame: &mut FrameBuffer,
    luma_max: f32,
    luma_max_smooth: f32,
    luma_min: f32,
    luma_min_smooth: f32,
    invert: bool,
) {
    let min_sm = luma_min_smooth.max(1e-4);
    let max_sm = luma_max_smooth.max(1e-4);
    let inv_min_sm = 1.0 / min_sm;
    let inv_max_sm = 1.0 / max_sm;
    let max_lo = luma_max - max_sm;

    if invert {
        for p in &mut frame.pixels {
            let luma = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
            let low = smoothstep_preinv(luma_min, inv_min_sm, luma);
            let high = 1.0 - smoothstep_preinv(max_lo, inv_max_sm, luma);
            let mask = 1.0 - clamp01(low * high);
            p[3] = clamp01(p[3] * mask);
        }
    } else {
        for p in &mut frame.pixels {
            let luma = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
            let low = smoothstep_preinv(luma_min, inv_min_sm, luma);
            let high = 1.0 - smoothstep_preinv(max_lo, inv_max_sm, luma);
            let mask = clamp01(low * high);
            p[3] = clamp01(p[3] * mask);
        }
    }
}

fn apply_lut_in_place(frame: &mut FrameBuffer, lut: &Lut3D, intensity: f32) {
    let k = clamp01(intensity);
    if k <= 0.0 {
        return;
    }
    let n = lut.size as usize;
    let n2 = n * n;
    if n < 2 || lut.table.len() != n2 * n {
        return;
    }
    let max_cell = n - 2;
    let max_idx = (n - 1) as f32;
    let dmin = lut.domain_min;
    let inv_span = [
        max_idx / (lut.domain_max[0] - dmin[0]).max(1e-6),
        max_idx / (lut.domain_max[1] - dmin[1]).max(1e-6),
        max_idx / (lut.domain_max[2] - dmin[2]).max(1e-6),
    ];
    let table = lut.table.as_slice();

    if k >= 1.0 {
        for p in &mut frame.pixels {
            let mapped = sample_lut_trilinear_fast(
                table,
                n,
                n2,
                max_cell,
                max_idx,
                dmin,
                inv_span,
                [p[0], p[1], p[2]],
            );
            p[0] = mapped[0];
            p[1] = mapped[1];
            p[2] = mapped[2];
        }
    } else {
        for p in &mut frame.pixels {
            let mapped = sample_lut_trilinear_fast(
                table,
                n,
                n2,
                max_cell,
                max_idx,
                dmin,
                inv_span,
                [p[0], p[1], p[2]],
            );
            p[0] = lerp(p[0], mapped[0], k);
            p[1] = lerp(p[1], mapped[1], k);
            p[2] = lerp(p[2], mapped[2], k);
        }
    }
}

#[inline(always)]
fn mask_blend_pixel(p: &mut LinearRgba, m: LinearRgba, color: LinearRgba, mode: MaskBlendMode) {
    match mode {
        MaskBlendMode::AlphaMaskAlphaChannel => {
            p[3] = clamp01(p[3] * (m[3] * color[3]));
        }
        MaskBlendMode::AlphaMaskColorChannel => {
            let luma = 0.2126 * (m[0] * color[0])
                + 0.7152 * (m[1] * color[1])
                + 0.0722 * (m[2] * color[2]);
            p[3] = clamp01(p[3] * luma);
        }
        MaskBlendMode::ColorMultiply => {
            p[0] *= m[0] * color[0];
            p[1] *= m[1] * color[1];
            p[2] *= m[2] * color[2];
        }
        MaskBlendMode::ColorAdd => {
            p[0] += m[0] * color[0];
            p[1] += m[1] * color[1];
            p[2] += m[2] * color[2];
        }
        MaskBlendMode::ColorSubtract => {
            p[0] = (p[0] - m[0] * color[0]).max(0.0);
            p[1] = (p[1] - m[1] * color[1]).max(0.0);
            p[2] = (p[2] - m[2] * color[2]).max(0.0);
        }
    }
}

fn apply_image_mask_blend_in_place(
    frame: &mut FrameBuffer,
    mode: MaskBlendMode,
    mask: Option<&FrameBuffer>,
    color: LinearRgba,
    stretch: bool,
) {
    let w = frame.width as usize;
    let h = frame.height as usize;
    if w == 0 || h == 0 || frame.pixels.len() < w.saturating_mul(h) {
        return;
    }

    let valid_mask = mask.filter(|mf| {
        mf.width > 0
            && mf.height > 0
            && mf.pixels.len() >= (mf.width as usize).saturating_mul(mf.height as usize)
    });

    let Some(mf) = valid_mask else {
        match mode {
            MaskBlendMode::AlphaMaskAlphaChannel => {
                let c3 = color[3];
                for p in &mut frame.pixels {
                    p[3] = clamp01(p[3] * c3);
                }
            }
            MaskBlendMode::AlphaMaskColorChannel => {
                let luma = rec709_luma([color[0], color[1], color[2]]);
                for p in &mut frame.pixels {
                    p[3] = clamp01(p[3] * luma);
                }
            }
            MaskBlendMode::ColorMultiply => {
                for p in &mut frame.pixels {
                    p[0] *= color[0];
                    p[1] *= color[1];
                    p[2] *= color[2];
                }
            }
            MaskBlendMode::ColorAdd => {
                for p in &mut frame.pixels {
                    p[0] += color[0];
                    p[1] += color[1];
                    p[2] += color[2];
                }
            }
            MaskBlendMode::ColorSubtract => {
                for p in &mut frame.pixels {
                    p[0] = (p[0] - color[0]).max(0.0);
                    p[1] = (p[1] - color[1]).max(0.0);
                    p[2] = (p[2] - color[2]).max(0.0);
                }
            }
        }
        return;
    };

    let mw = mf.width as usize;
    let mh = mf.height as usize;

    // Fast 1:1 direct slice path when mask matches frame dimensions.
    if mw == w && mh == h {
        let m_slice = &mf.pixels[..w * h];
        let f_slice = &mut frame.pixels[..w * h];
        match mode {
            MaskBlendMode::AlphaMaskAlphaChannel => {
                for (p, &m) in f_slice.iter_mut().zip(m_slice.iter()) {
                    mask_blend_pixel(p, m, color, MaskBlendMode::AlphaMaskAlphaChannel);
                }
            }
            MaskBlendMode::AlphaMaskColorChannel => {
                for (p, &m) in f_slice.iter_mut().zip(m_slice.iter()) {
                    mask_blend_pixel(p, m, color, MaskBlendMode::AlphaMaskColorChannel);
                }
            }
            MaskBlendMode::ColorMultiply => {
                for (p, &m) in f_slice.iter_mut().zip(m_slice.iter()) {
                    mask_blend_pixel(p, m, color, MaskBlendMode::ColorMultiply);
                }
            }
            MaskBlendMode::ColorAdd => {
                for (p, &m) in f_slice.iter_mut().zip(m_slice.iter()) {
                    mask_blend_pixel(p, m, color, MaskBlendMode::ColorAdd);
                }
            }
            MaskBlendMode::ColorSubtract => {
                for (p, &m) in f_slice.iter_mut().zip(m_slice.iter()) {
                    mask_blend_pixel(p, m, color, MaskBlendMode::ColorSubtract);
                }
            }
        }
        return;
    }

    // Precompute x_map once per frame (eliminates per-pixel 64-bit integer divisions).
    let x_map: Vec<usize> = if stretch {
        (0..w).map(|x| ((x as u64 * mw as u64) / w as u64) as usize).collect()
    } else {
        (0..w).map(|x| x % mw).collect()
    };

    macro_rules! run_mask_mode {
        ($m:expr) => {
            for y in 0..h {
                let my = if stretch {
                    ((y as u64 * mh as u64) / h as u64) as usize
                } else {
                    y % mh
                };
                let m_row = &mf.pixels[my * mw..(my + 1) * mw];
                let f_row = &mut frame.pixels[y * w..(y + 1) * w];
                for (p, &mx) in f_row.iter_mut().zip(x_map.iter()) {
                    mask_blend_pixel(p, m_row[mx], color, $m);
                }
            }
        };
    }

    match mode {
        MaskBlendMode::AlphaMaskAlphaChannel => run_mask_mode!(MaskBlendMode::AlphaMaskAlphaChannel),
        MaskBlendMode::AlphaMaskColorChannel => run_mask_mode!(MaskBlendMode::AlphaMaskColorChannel),
        MaskBlendMode::ColorMultiply => run_mask_mode!(MaskBlendMode::ColorMultiply),
        MaskBlendMode::ColorAdd => run_mask_mode!(MaskBlendMode::ColorAdd),
        MaskBlendMode::ColorSubtract => run_mask_mode!(MaskBlendMode::ColorSubtract),
    }
}

fn apply_crop_pad(
    frame: &FrameBuffer,
    top: i32,
    right: i32,
    bottom: i32,
    left: i32,
    pad_color: LinearRgba,
) -> Result<FrameBuffer, FilterError> {
    let new_w = frame.width as i64 - left as i64 - right as i64;
    let new_h = frame.height as i64 - top as i64 - bottom as i64;
    if new_w <= 0 || new_h <= 0 || new_w > u32::MAX as i64 || new_h > u32::MAX as i64 {
        return Err(FilterError::InvalidDimensions);
    }
    let mut out = FrameBuffer::filled(new_w as u32, new_h as u32, pad_color)
        .map_err(|_| FilterError::InvalidDimensions)?;

    let sw = frame.width as i64;
    let sh = frame.height as i64;
    if sw == 0 || sh == 0 || frame.pixels.len() < (sw as usize).saturating_mul(sh as usize) {
        return Ok(out);
    }

    // Compute exact horizontal overlap once and copy each overlapping row as a single memcpy.
    let dx0 = (-(left as i64)).max(0);
    let dx1 = (sw - left as i64).min(new_w);
    if dx0 >= dx1 {
        return Ok(out);
    }
    let copy_len = (dx1 - dx0) as usize;
    let sx0 = (dx0 + left as i64) as usize;
    let dx0_u = dx0 as usize;
    let dy0 = (-(top as i64)).max(0);
    let dy1 = (sh - top as i64).min(new_h);
    let sw_u = sw as usize;
    let nw_u = new_w as usize;

    for dy in dy0..dy1 {
        let sy = (dy + top as i64) as usize;
        let src_off = sy * sw_u + sx0;
        let dst_off = (dy as usize) * nw_u + dx0_u;
        out.pixels[dst_off..dst_off + copy_len]
            .copy_from_slice(&frame.pixels[src_off..src_off + copy_len]);
    }
    Ok(out)
}

fn apply_scale_aspect(
    frame: &FrameBuffer,
    target_w: u32,
    target_h: u32,
    scaler: Scaler,
    mode: ScaleAspectMode,
) -> Result<FrameBuffer, FilterError> {
    if target_w == 0 || target_h == 0 || frame.width == 0 || frame.height == 0 {
        return Err(FilterError::InvalidDimensions);
    }
    match mode {
        ScaleAspectMode::Stretch => {
            scale_frame(frame, target_w, target_h, scaler).map_err(|_| FilterError::InvalidDimensions)
        }
        ScaleAspectMode::FitLetterbox => {
            let s = (target_w as f32 / frame.width as f32)
                .min(target_h as f32 / frame.height as f32);
            let sw = ((frame.width as f32 * s + 0.5) as u32).clamp(1, target_w);
            let sh = ((frame.height as f32 * s + 0.5) as u32).clamp(1, target_h);
            let scaled = scale_frame(frame, sw, sh, scaler)
                .map_err(|_| FilterError::InvalidDimensions)?;
            let mut out = FrameBuffer::new(target_w, target_h)
                .map_err(|_| FilterError::InvalidDimensions)?;
            let ox = ((target_w - sw) / 2) as usize;
            let oy = ((target_h - sh) / 2) as usize;
            let sw_u = sw as usize;
            let tw_u = target_w as usize;
            for y in 0..sh as usize {
                let src_row = &scaled.pixels[y * sw_u..(y + 1) * sw_u];
                let dst_off = (oy + y) * tw_u + ox;
                out.pixels[dst_off..dst_off + sw_u].copy_from_slice(src_row);
            }
            Ok(out)
        }
        ScaleAspectMode::CoverCrop => {
            let s = (target_w as f32 / frame.width as f32)
                .max(target_h as f32 / frame.height as f32);
            let sw = ((frame.width as f32 * s + 0.5) as u32).max(target_w);
            let sh = ((frame.height as f32 * s + 0.5) as u32).max(target_h);
            let scaled = scale_frame(frame, sw, sh, scaler)
                .map_err(|_| FilterError::InvalidDimensions)?;
            let mut out = FrameBuffer::new(target_w, target_h)
                .map_err(|_| FilterError::InvalidDimensions)?;
            let ox = ((sw - target_w) / 2) as usize;
            let oy = ((sh - target_h) / 2) as usize;
            let sw_u = sw as usize;
            let tw_u = target_w as usize;
            for y in 0..target_h as usize {
                let src_off = (oy + y) * sw_u + ox;
                let dst_off = y * tw_u;
                out.pixels[dst_off..dst_off + tw_u]
                    .copy_from_slice(&scaled.pixels[src_off..src_off + tw_u]);
            }
            Ok(out)
        }
    }
}

fn apply_scroll(
    frame: &FrameBuffer,
    timestamp_us: i64,
    speed_x_px_s: f32,
    speed_y_px_s: f32,
    loop_wrap: bool,
    limit_width: Option<u32>,
    limit_height: Option<u32>,
) -> Result<FrameBuffer, FilterError> {
    if frame.width == 0
        || frame.height == 0
        || frame.pixels.len() < (frame.width as usize).saturating_mul(frame.height as usize)
    {
        return Err(FilterError::InvalidDimensions);
    }
    let out_w = limit_width.unwrap_or(frame.width).max(1);
    let out_h = limit_height.unwrap_or(frame.height).max(1);
    let mut out = FrameBuffer::new(out_w, out_h).map_err(|_| FilterError::InvalidDimensions)?;
    if !speed_x_px_s.is_finite() || !speed_y_px_s.is_finite() {
        return Ok(out);
    }
    let t_s = timestamp_us as f32 / 1_000_000.0;
    let off_x = speed_x_px_s * t_s;
    let off_y = speed_y_px_s * t_s;
    let fw = frame.width as f32;
    let fh = frame.height as f32;
    let inv_fw = 1.0 / fw;
    let inv_fh = 1.0 / fh;
    let sw = frame.width as usize;
    let ow = out_w as usize;

    if loop_wrap {
        let x_map: Vec<usize> = (0..out_w)
            .map(|x| {
                let ux = fract((x as f32 + off_x) * inv_fw) * fw;
                (floorf(ux) as usize).min(sw - 1)
            })
            .collect();
        for y in 0..out_h {
            let uy = fract((y as f32 + off_y) * inv_fh) * fh;
            let iy = (floorf(uy) as usize).min(frame.height as usize - 1);
            let src_row = &frame.pixels[iy * sw..(iy + 1) * sw];
            let dst_row = &mut out.pixels[(y as usize) * ow..((y as usize) + 1) * ow];
            for (dst, &ix) in dst_row.iter_mut().zip(x_map.iter()) {
                *dst = src_row[ix];
            }
        }
    } else {
        // Precompute valid horizontal indices once (O(W) instead of O(W*H) floorf calls).
        let x_map: Vec<Option<usize>> = (0..out_w)
            .map(|x| {
                let ux = x as f32 + off_x;
                if ux >= 0.0 && ux < fw {
                    Some(floorf(ux) as usize)
                } else {
                    None
                }
            })
            .collect();
        let first_valid = x_map.iter().position(|v| v.is_some());
        let last_valid = x_map.iter().rposition(|v| v.is_some());
        let (Some(x0), Some(x1)) = (first_valid, last_valid) else {
            return Ok(out);
        };
        let sx0 = x_map[x0].unwrap();
        let span = x1 - x0 + 1;
        let is_contiguous = sx0 + span <= sw
            && x_map[x0..=x1]
                .iter()
                .enumerate()
                .all(|(i, v)| *v == Some(sx0 + i));

        for y in 0..out_h {
            let uy = y as f32 + off_y;
            if uy < 0.0 || uy >= fh {
                continue;
            }
            let iy = floorf(uy) as usize;
            let src_row = &frame.pixels[iy * sw..(iy + 1) * sw];
            let dst_row = &mut out.pixels[(y as usize) * ow..((y as usize) + 1) * ow];
            if is_contiguous {
                dst_row[x0..x0 + span].copy_from_slice(&src_row[sx0..sx0 + span]);
            } else {
                for (x, opt_ix) in x_map.iter().enumerate() {
                    if let Some(ix) = *opt_ix {
                        dst_row[x] = src_row[ix];
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Builds the half-symmetric Gaussian weight vector `[w(0), w(1), ..., w(radius)]` normalized
/// so `w(0) + 2 * sum_{k=1..=radius} w(k) == 1.0`.
fn build_gaussian_half_weights(radius: i32) -> Vec<f32> {
    let r = radius.max(0) as usize;
    let sigma = (radius as f32 * 0.5).max(0.5);
    let two_sig2 = 2.0 * sigma * sigma;
    let mut half = Vec::with_capacity(r + 1);
    let mut wsum = 0.0_f32;
    for k in 0..=r {
        let kf = k as f32;
        let wt = expf(-(kf * kf) / two_sig2);
        half.push(wt);
        wsum += if k == 0 { wt } else { 2.0 * wt };
    }
    let inv_sum = 1.0 / wsum;
    for wt in &mut half {
        *wt *= inv_sum;
    }
    half
}

/// Checks whether every pixel in `pixels` has exact `alpha == 1.0` and finite RGB (fast O(1) early-out).
#[inline]
fn pixels_opaque_and_finite(pixels: &[LinearRgba]) -> (bool, bool) {
    let mut all_opaque = true;
    let mut all_finite = true;
    for &p in pixels {
        if p[3] != 1.0 {
            all_opaque = false;
        }
        if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite() && p[3].is_finite()) {
            all_finite = false;
        }
        if !all_opaque && !all_finite {
            break;
        }
    }
    (all_opaque, all_finite)
}

/// Symmetric-folded, edge-padded horizontal Gaussian pass over premultiplied RGBA rows.
#[allow(clippy::too_many_arguments)]
fn gaussian_horizontal_premul(
    src_premul: &[LinearRgba],
    horiz: &mut [LinearRgba],
    padded_row: &mut [LinearRgba],
    w: usize,
    h: usize,
    radius: usize,
    half_w: &[f32],
    luma_gate_threshold: Option<f32>,
    is_already_premul: bool,
) {
    let w0 = half_w[0];
    let gate_hi = luma_gate_threshold.map(|t| (t + 0.25).max(t + 1e-3));
    let inv_gate_span = match (luma_gate_threshold, gate_hi) {
        (Some(lo), Some(hi)) => 1.0 / (hi - lo),
        _ => 0.0,
    };

    for y in 0..h {
        let src_row = &src_premul[y * w..(y + 1) * w];
        let dst_row = &mut horiz[y * w..(y + 1) * w];

        if let Some(lo) = luma_gate_threshold {
            for (pm, &s) in padded_row[radius..radius + w].iter_mut().zip(src_row.iter()) {
                let luma = 0.2126 * s[0] + 0.7152 * s[1] + 0.0722 * s[2];
                let gate = smoothstep_preinv(lo, inv_gate_span, luma);
                let a = clamp01(s[3]);
                let ga = gate * a;
                *pm = [s[0] * ga, s[1] * ga, s[2] * ga, a];
            }
        } else if is_already_premul {
            padded_row[radius..radius + w].copy_from_slice(src_row);
        } else {
            for (pm, &s) in padded_row[radius..radius + w].iter_mut().zip(src_row.iter()) {
                let a = clamp01(s[3]);
                *pm = [s[0] * a, s[1] * a, s[2] * a, a];
            }
        }

        let left = padded_row[radius];
        let right = padded_row[radius + w - 1];
        padded_row[..radius].fill(left);
        padded_row[radius + w..radius + w + radius].fill(right);

        for x in 0..w {
            let cx = x + radius;
            let c = padded_row[cx];
            let mut a0 = c[0] * w0;
            let mut a1 = c[1] * w0;
            let mut a2 = c[2] * w0;
            let mut a3 = c[3] * w0;
            for k in 1..=radius {
                let wk = half_w[k];
                let pl = padded_row[cx - k];
                let pr = padded_row[cx + k];
                a0 += (pl[0] + pr[0]) * wk;
                a1 += (pl[1] + pr[1]) * wk;
                a2 += (pl[2] + pr[2]) * wk;
                a3 += (pl[3] + pr[3]) * wk;
            }
            dst_row[x] = [a0, a1, a2, a3];
        }
    }
}

/// L1-tiled (`TILE_W = 64`), symmetric-folded vertical Gaussian pass over premultiplied RGBA.
/// Keeps the 1 KiB accumulator hot in L1/registers and halves row passes via `(y - k, y + k)` pairing.
#[allow(clippy::too_many_arguments)]
fn gaussian_vertical_premul_tiled(
    horiz: &[LinearRgba],
    dst_pixels: &mut [LinearRgba],
    w: usize,
    h: usize,
    radius: usize,
    half_w: &[f32],
    unpremul_final: bool,
    all_opaque: bool,
) {
    const TILE_W: usize = 64;
    let w0 = half_w[0];
    let max_y = h - 1;
    let mut acc = [[0.0_f32; 4]; TILE_W];

    for y in 0..h {
        let dst_row = &mut dst_pixels[y * w..(y + 1) * w];
        let mut x0 = 0usize;
        while x0 < w {
            let len = (w - x0).min(TILE_W);
            let center = &horiz[y * w + x0..y * w + x0 + len];
            for i in 0..len {
                let c = center[i];
                acc[i] = [c[0] * w0, c[1] * w0, c[2] * w0, c[3] * w0];
            }
            for k in 1..=radius {
                let wk = half_w[k];
                let y_lo = y.saturating_sub(k);
                let y_hi = (y + k).min(max_y);
                let r_lo = &horiz[y_lo * w + x0..y_lo * w + x0 + len];
                let r_hi = &horiz[y_hi * w + x0..y_hi * w + x0 + len];
                for i in 0..len {
                    let a = r_lo[i];
                    let b = r_hi[i];
                    acc[i][0] += (a[0] + b[0]) * wk;
                    acc[i][1] += (a[1] + b[1]) * wk;
                    acc[i][2] += (a[2] + b[2]) * wk;
                    acc[i][3] += (a[3] + b[3]) * wk;
                }
            }
            let out_tile = &mut dst_row[x0..x0 + len];
            if unpremul_final {
                if all_opaque {
                    for i in 0..len {
                        out_tile[i] = [acc[i][0], acc[i][1], acc[i][2], 1.0];
                    }
                } else {
                    for i in 0..len {
                        let a = clamp01(acc[i][3]);
                        if a <= 1e-6 {
                            out_tile[i] = [0.0, 0.0, 0.0, 0.0];
                        } else if a >= 1.0 {
                            out_tile[i] = [acc[i][0], acc[i][1], acc[i][2], 1.0];
                        } else {
                            let inv_a = 1.0 / a;
                            out_tile[i] = [acc[i][0] * inv_a, acc[i][1] * inv_a, acc[i][2] * inv_a, a];
                        }
                    }
                }
            } else if all_opaque {
                for i in 0..len {
                    out_tile[i] = [acc[i][0], acc[i][1], acc[i][2], 1.0];
                }
            } else {
                for i in 0..len {
                    let a = clamp01(acc[i][3]);
                    if a <= 1e-6 {
                        out_tile[i] = [0.0, 0.0, 0.0, 0.0];
                    } else {
                        out_tile[i] = [acc[i][0], acc[i][1], acc[i][2], a];
                    }
                }
            }
            x0 += len;
        }
    }
}

/// Exact edge-clamped O(1)-per-pixel sliding-window box blur over premultiplied linear RGBA.
/// Uses `f64` running sums for zero floating-point drift across arbitrary widths and HDR peaks.
fn box_blur_premul_sliding_pass(
    pixels: &mut [LinearRgba],
    horiz: &mut [LinearRgba],
    col_sum: &mut [[f64; 4]],
    w: usize,
    h: usize,
    r: usize,
    unpremul_final: bool,
    all_opaque: bool,
) {
    let win = (2 * r + 1) as f64;
    let inv_win = 1.0 / win;
    let max_x = w - 1;
    let max_y = h - 1;

    // Horizontal O(1) sliding pass
    for y in 0..h {
        let src_row = &pixels[y * w..(y + 1) * w];
        let dst_row = &mut horiz[y * w..(y + 1) * w];
        let p0 = src_row[0];
        let r_plus_1 = (r + 1) as f64;
        let mut acc = [
            p0[0] as f64 * r_plus_1,
            p0[1] as f64 * r_plus_1,
            p0[2] as f64 * r_plus_1,
            p0[3] as f64 * r_plus_1,
        ];
        for k in 1..=r {
            let pk = src_row[k.min(max_x)];
            acc[0] += pk[0] as f64;
            acc[1] += pk[1] as f64;
            acc[2] += pk[2] as f64;
            acc[3] += pk[3] as f64;
        }
        for x in 0..w {
            dst_row[x] = [
                (acc[0] * inv_win) as f32,
                (acc[1] * inv_win) as f32,
                (acc[2] * inv_win) as f32,
                (acc[3] * inv_win) as f32,
            ];
            let leave = src_row[x.saturating_sub(r)];
            let enter = src_row[(x + r + 1).min(max_x)];
            acc[0] += enter[0] as f64 - leave[0] as f64;
            acc[1] += enter[1] as f64 - leave[1] as f64;
            acc[2] += enter[2] as f64 - leave[2] as f64;
            acc[3] += enter[3] as f64 - leave[3] as f64;
        }
    }

    // Vertical O(1) sliding pass
    let r_plus_1 = (r + 1) as f64;
    let first_row = &horiz[..w];
    for x in 0..w {
        let p = first_row[x];
        col_sum[x] = [
            p[0] as f64 * r_plus_1,
            p[1] as f64 * r_plus_1,
            p[2] as f64 * r_plus_1,
            p[3] as f64 * r_plus_1,
        ];
    }
    for k in 1..=r {
        let rk = &horiz[k.min(max_y) * w..(k.min(max_y) + 1) * w];
        for x in 0..w {
            let p = rk[x];
            col_sum[x][0] += p[0] as f64;
            col_sum[x][1] += p[1] as f64;
            col_sum[x][2] += p[2] as f64;
            col_sum[x][3] += p[3] as f64;
        }
    }

    for y in 0..h {
        let dst_row = &mut pixels[y * w..(y + 1) * w];
        if unpremul_final {
            if all_opaque {
                for x in 0..w {
                    let s = col_sum[x];
                    dst_row[x] = [
                        (s[0] * inv_win) as f32,
                        (s[1] * inv_win) as f32,
                        (s[2] * inv_win) as f32,
                        1.0,
                    ];
                }
            } else {
                for x in 0..w {
                    let s = col_sum[x];
                    let a = clamp01((s[3] * inv_win) as f32);
                    if a <= 1e-6 {
                        dst_row[x] = [0.0, 0.0, 0.0, 0.0];
                    } else if a >= 1.0 {
                        dst_row[x] = [
                            (s[0] * inv_win) as f32,
                            (s[1] * inv_win) as f32,
                            (s[2] * inv_win) as f32,
                            1.0,
                        ];
                    } else {
                        let inv_a = inv_win / (a as f64);
                        dst_row[x] = [
                            (s[0] * inv_a) as f32,
                            (s[1] * inv_a) as f32,
                            (s[2] * inv_a) as f32,
                            a,
                        ];
                    }
                }
            }
        } else if all_opaque {
            for x in 0..w {
                let s = col_sum[x];
                dst_row[x] = [
                    (s[0] * inv_win) as f32,
                    (s[1] * inv_win) as f32,
                    (s[2] * inv_win) as f32,
                    1.0,
                ];
            }
        } else {
            for x in 0..w {
                let s = col_sum[x];
                let a = clamp01((s[3] * inv_win) as f32);
                if a <= 1e-6 {
                    dst_row[x] = [0.0, 0.0, 0.0, 0.0];
                } else {
                    dst_row[x] = [
                        (s[0] * inv_win) as f32,
                        (s[1] * inv_win) as f32,
                        (s[2] * inv_win) as f32,
                        a,
                    ];
                }
            }
        }

        if y + 1 < h {
            let leave_row = &horiz[y.saturating_sub(r) * w..(y.saturating_sub(r) + 1) * w];
            let enter_row = &horiz[(y + r + 1).min(max_y) * w..((y + r + 1).min(max_y) + 1) * w];
            for x in 0..w {
                let l = leave_row[x];
                let e = enter_row[x];
                col_sum[x][0] += e[0] as f64 - l[0] as f64;
                col_sum[x][1] += e[1] as f64 - l[1] as f64;
                col_sum[x][2] += e[2] as f64 - l[2] as f64;
                col_sum[x][3] += e[3] as f64 - l[3] as f64;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn separable_gaussian_with_luma_gate(
    src_pixels: &[LinearRgba],
    dst_pixels: &mut [LinearRgba],
    w: usize,
    h: usize,
    radius: i32,
    luma_gate_threshold: Option<f32>,
) {
    let n = w * h;
    if n == 0 {
        return;
    }
    let r = radius.max(0) as usize;
    let half_w = build_gaussian_half_weights(radius);
    let mut horiz = vec![[0.0_f32; 4]; n];
    let mut padded_row = vec![[0.0_f32; 4]; w + 2 * r];
    gaussian_horizontal_premul(
        src_pixels,
        &mut horiz,
        &mut padded_row,
        w,
        h,
        r,
        &half_w,
        luma_gate_threshold,
        false,
    );
    gaussian_vertical_premul_tiled(&horiz, dst_pixels, w, h, r, &half_w, true, false);
}

fn apply_blur_in_place(frame: &mut FrameBuffer, kind: BlurKind, radius: f32, passes: u8) {
    let r = if radius.is_finite() {
        (floorf(radius) as i32).clamp(0, 32)
    } else {
        0
    };
    let w = frame.width as usize;
    let h = frame.height as usize;
    let n = w.saturating_mul(h);
    if r == 0 || n == 0 || frame.pixels.len() < n {
        return;
    }
    let r_u = r as usize;
    let num_passes = passes.clamp(1, 6);
    let pixels = &mut frame.pixels[..n];
    let (all_opaque, all_finite) = pixels_opaque_and_finite(pixels);

    // Premultiply once before the pass loop (avoids (passes-1) full-frame divisions).
    if !all_opaque {
        for p in pixels.iter_mut() {
            let a = clamp01(p[3]);
            p[0] *= a;
            p[1] *= a;
            p[2] *= a;
            p[3] = a;
        }
    }

    let mut horiz = vec![[0.0_f32; 4]; n];

    match kind {
        BlurKind::Box => {
            if all_finite {
                let mut col_sum = vec![[0.0_f64; 4]; w];
                for pass in 0..num_passes {
                    let is_last = pass + 1 == num_passes;
                    box_blur_premul_sliding_pass(
                        pixels,
                        &mut horiz,
                        &mut col_sum,
                        w,
                        h,
                        r_u,
                        is_last,
                        all_opaque,
                    );
                }
            } else {
                // Non-finite fallback: direct symmetric convolution (immune to inf - inf = NaN).
                let inv_win = 1.0 / (2 * r_u + 1) as f32;
                let half_w = vec![inv_win; r_u + 1];
                let mut padded_row = vec![[0.0_f32; 4]; w + 2 * r_u];
                for pass in 0..num_passes {
                    let is_last = pass + 1 == num_passes;
                    gaussian_horizontal_premul(
                        pixels,
                        &mut horiz,
                        &mut padded_row,
                        w,
                        h,
                        r_u,
                        &half_w,
                        None,
                        true,
                    );
                    gaussian_vertical_premul_tiled(
                        &horiz, pixels, w, h, r_u, &half_w, is_last, all_opaque,
                    );
                }
            }
        }
        BlurKind::Gaussian => {
            let half_w = build_gaussian_half_weights(r);
            let mut padded_row = vec![[0.0_f32; 4]; w + 2 * r_u];
            for pass in 0..num_passes {
                let is_last = pass + 1 == num_passes;
                gaussian_horizontal_premul(
                    pixels,
                    &mut horiz,
                    &mut padded_row,
                    w,
                    h,
                    r_u,
                    &half_w,
                    None,
                    true,
                );
                gaussian_vertical_premul_tiled(
                    &horiz, pixels, w, h, r_u, &half_w, is_last, all_opaque,
                );
            }
        }
        BlurKind::DualKawase => {
            let r_half = (r / 2).max(1);
            let r_half_u = r_half as usize;
            let half_w_small = build_gaussian_half_weights(r_half);
            let half_w_large = build_gaussian_half_weights(r);
            let mut padded_row = vec![[0.0_f32; 4]; w + 2 * r_u];
            for pass in 0..num_passes {
                let is_last = pass + 1 == num_passes;
                gaussian_horizontal_premul(
                    pixels,
                    &mut horiz,
                    &mut padded_row[..w + 2 * r_half_u],
                    w,
                    h,
                    r_half_u,
                    &half_w_small,
                    None,
                    true,
                );
                gaussian_vertical_premul_tiled(
                    &horiz,
                    pixels,
                    w,
                    h,
                    r_half_u,
                    &half_w_small,
                    false,
                    all_opaque,
                );
                gaussian_horizontal_premul(
                    pixels,
                    &mut horiz,
                    &mut padded_row,
                    w,
                    h,
                    r_u,
                    &half_w_large,
                    None,
                    true,
                );
                gaussian_vertical_premul_tiled(
                    &horiz,
                    pixels,
                    w,
                    h,
                    r_u,
                    &half_w_large,
                    is_last,
                    all_opaque,
                );
            }
        }
    }
}

/// 1-channel symmetric-folded, L1-tiled Gaussian blur for scalar alpha planes (`DropShadow`).
fn gaussian_blur_scalar_in_place(alpha: &mut [f32], w: usize, h: usize, radius: i32) {
    let r = radius.clamp(0, 32) as usize;
    let n = w * h;
    if r == 0 || n == 0 {
        return;
    }
    let half_w = build_gaussian_half_weights(r as i32);
    let w0 = half_w[0];
    let mut horiz = vec![0.0_f32; n];
    let mut padded = vec![0.0_f32; w + 2 * r];

    for y in 0..h {
        let src_row = &alpha[y * w..(y + 1) * w];
        let dst_row = &mut horiz[y * w..(y + 1) * w];
        padded[r..r + w].copy_from_slice(src_row);
        let left = src_row[0];
        let right = src_row[w - 1];
        padded[..r].fill(left);
        padded[r + w..r + w + r].fill(right);
        for x in 0..w {
            let cx = x + r;
            let mut sum = padded[cx] * w0;
            for k in 1..=r {
                sum += (padded[cx - k] + padded[cx + k]) * half_w[k];
            }
            dst_row[x] = sum;
        }
    }

    const TILE_W: usize = 64;
    let max_y = h - 1;
    let mut acc = [0.0_f32; TILE_W];
    for y in 0..h {
        let dst_row = &mut alpha[y * w..(y + 1) * w];
        let mut x0 = 0usize;
        while x0 < w {
            let len = (w - x0).min(TILE_W);
            let center = &horiz[y * w + x0..y * w + x0 + len];
            for i in 0..len {
                acc[i] = center[i] * w0;
            }
            for k in 1..=r {
                let wk = half_w[k];
                let r_lo = &horiz[y.saturating_sub(k) * w + x0..][..len];
                let r_hi = &horiz[(y + k).min(max_y) * w + x0..][..len];
                for i in 0..len {
                    acc[i] += (r_lo[i] + r_hi[i]) * wk;
                }
            }
            dst_row[x0..x0 + len].copy_from_slice(&acc[..len]);
            x0 += len;
        }
    }
}

fn apply_drop_shadow(
    frame: &FrameBuffer,
    offset_x: f32,
    offset_y: f32,
    blur_radius: f32,
    color: LinearRgba,
    spread: f32,
) -> FrameBuffer {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let n = w.saturating_mul(h);
    if n == 0 || frame.pixels.len() < n {
        return frame.clone();
    }

    let spread_gain = 1.0 + spread.clamp(0.0, 4.0);
    let col_a = color[3];
    let ox = if offset_x.is_finite() { offset_x } else { 0.0 };
    let oy = if offset_y.is_finite() { offset_y } else { 0.0 };

    // Extract and shift ONLY the 1-channel shadow alpha plane (4x less bandwidth & FLOPs than RGBA blur).
    let mut shadow_a = vec![0.0_f32; n];
    let r_blur = if blur_radius.is_finite() {
        (floorf(blur_radius) as i32).clamp(0, 32)
    } else {
        0
    };
    let w_i = w as i64;
    let h_i = h as i64;
    // For integer x, floorf(x as f32 - ox) == x + floorf(-ox). Use i64 to avoid overflow on extreme offsets.
    let base_sx = floorf(-ox).clamp(-1e9, 1e9) as i64;
    let base_sy = floorf(-oy).clamp(-1e9, 1e9) as i64;

    // Exact horizontal active range: `0 <= x + base_sx < w_i`.
    let x_start = (-base_sx).clamp(0, w_i) as usize;
    let x_end = (w_i - base_sx).clamp(0, w_i) as usize;
    let y_start = (-base_sy).clamp(0, h_i) as usize;
    let y_end = (h_i - base_sy).clamp(0, h_i) as usize;

    if x_start < x_end && y_start < y_end {
        let span = x_end - x_start;
        let sx0 = (x_start as i64 + base_sx) as usize;
        for y in y_start..y_end {
            let sy = (y as i64 + base_sy) as usize;
            let src_row = &frame.pixels[sy * w + sx0..sy * w + sx0 + span];
            let dst_row = &mut shadow_a[y * w + x_start..y * w + x_start + span];
            if r_blur > 0 {
                // Clamp each shadow alpha before Gaussian blur to match premultiplied RGBA blur's clamp01(a).
                for (dst, &p) in dst_row.iter_mut().zip(src_row.iter()) {
                    *dst = clamp01(clamp01(p[3] * spread_gain) * col_a);
                }
            } else {
                for (dst, &p) in dst_row.iter_mut().zip(src_row.iter()) {
                    *dst = clamp01(p[3] * spread_gain) * col_a;
                }
            }
        }
    }

    if r_blur > 0 {
        gaussian_blur_scalar_in_place(&mut shadow_a, w, h, r_blur);
    }

    // Fuse shadow color expansion + foreground-OVER-shadow composite in a single pass.
    let mut out_pixels = vec![[0.0_f32; 4]; n];
    let cr = color[0];
    let cg = color[1];
    let cb = color[2];
    for i in 0..n {
        let src = frame.pixels[i];
        let sa = clamp01(src[3]);
        let raw_da = clamp01(shadow_a[i]);
        let da = if r_blur > 0 && raw_da <= 1e-6 { 0.0 } else { raw_da };
        let inv_sa = 1.0 - sa;
        let out_a = sa + da * inv_sa;
        if out_a <= 1e-6 {
            out_pixels[i] = [0.0, 0.0, 0.0, 0.0];
        } else {
            let inv_a = 1.0 / out_a;
            let w_dst = da * inv_sa;
            out_pixels[i] = [
                (src[0] * sa + cr * w_dst) * inv_a,
                (src[1] * sa + cg * w_dst) * inv_a,
                (src[2] * sa + cb * w_dst) * inv_a,
                out_a,
            ];
        }
    }
    FrameBuffer {
        width: frame.width,
        height: frame.height,
        pixels: out_pixels,
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_ai_background_matte_in_place(
    frame: &mut FrameBuffer,
    ai_input: AiMatteInput<'_>,
    ctx: &mut FilterContext,
    mode: AiMatteMode,
    blur_radius: f32,
    feather: f32,
    temporal_smoothing: f32,
    edge_refine_radius: u8,
) {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let count = w.saturating_mul(h);
    if count == 0 || frame.pixels.len() < count {
        ctx.ai_matte_status = AiMatteStatus::FailedClosedHidden;
        ctx.prev_matte_alpha = None;
        frame.pixels.fill([0.0, 0.0, 0.0, 0.0]);
        return;
    }
    let raw_mask = match ai_input {
        AiMatteInput::Success(m) if m.len() == count => m,
        // FAIL-CLOSED: Inference failure or missing prediction MUST completely hide the source
        // so private backgrounds are never leaked on air.
        AiMatteInput::Success(_) | AiMatteInput::InferenceFailed | AiMatteInput::Unavailable => {
            ctx.ai_matte_status = AiMatteStatus::FailedClosedHidden;
            ctx.prev_matte_alpha = None;
            frame.pixels.fill([0.0, 0.0, 0.0, 0.0]);
            return;
        }
    };

    ctx.ai_matte_status = AiMatteStatus::Applied;

    // 1. Guided-filter edge refinement using image luminance as guide `I`.
    let rad = (edge_refine_radius as i32).clamp(1, 8);
    let mut refined = guided_filter_alpha(frame, raw_mask, rad, 1e-3);

    // 2. Feather ramp.
    let f = clamp01(feather) * 0.45;
    if f > 1e-4 {
        let edge0 = 0.5 - f;
        let inv_span = 1.0 / (2.0 * f);
        for a in &mut refined {
            *a = smoothstep_preinv(edge0, inv_span, *a);
        }
    }

    // 3. Temporal anti-shimmer.
    let ts = clamp01(temporal_smoothing);
    if ts > 0.0 {
        if let Some(prev_a) = &ctx.prev_matte_alpha {
            if prev_a.len() == count {
                const INV_SHIMMER_SPAN: f32 = 1.0 / (0.25 - 0.05);
                for i in 0..count {
                    let delta = absf(refined[i] - prev_a[i]);
                    let shimmer_suppress = ts * (1.0 - smoothstep_preinv(0.05, INV_SHIMMER_SPAN, delta));
                    refined[i] = lerp(refined[i], prev_a[i], shimmer_suppress);
                }
            }
        }
    }
    if let Some(prev_a) = ctx.prev_matte_alpha.as_mut() {
        prev_a.clear();
        prev_a.extend_from_slice(&refined);
    } else {
        ctx.prev_matte_alpha = Some(refined.clone());
    }

    // 4. Apply matte mode in place.
    match mode {
        AiMatteMode::Cutout => {
            for (p, &a) in frame.pixels.iter_mut().zip(refined.iter()) {
                p[3] = clamp01(p[3] * a);
            }
        }
        AiMatteMode::BackgroundBlur => {
            let mut bg = frame.clone();
            apply_blur_in_place(&mut bg, BlurKind::Gaussian, blur_radius.max(2.0), 1);
            for (fg, (&b, &a)) in frame
                .pixels
                .iter_mut()
                .zip(bg.pixels.iter().zip(refined.iter()))
            {
                *fg = [
                    lerp(b[0], fg[0], a),
                    lerp(b[1], fg[1], a),
                    lerp(b[2], fg[2], a),
                    fg[3],
                ];
            }
        }
        AiMatteMode::DesaturateBackground => {
            for (p, &a) in frame.pixels.iter_mut().zip(refined.iter()) {
                let y = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
                p[0] = lerp(y, p[0], a);
                p[1] = lerp(y, p[1], a);
                p[2] = lerp(y, p[2], a);
            }
        }
    }
}

/// Fused 4-channel + 2-channel separable guided filter refining coarse AI matte `p` against
/// image luminance guide `I`. Reduces full-frame allocations from 18 down to 3 and passes from 12 to 4.
fn guided_filter_alpha(
    guide: &FrameBuffer,
    p_mask: &[f32],
    radius: i32,
    eps: f32,
) -> Vec<f32> {
    let w = guide.width as usize;
    let h = guide.height as usize;
    let n = w * h;
    if n == 0 {
        return Vec::new();
    }
    let r = radius.max(0) as usize;
    let inv_full = 1.0 / (2 * r + 1) as f64;

    // Pass 1H: Compute `i_vals` AND horizontally box-filter `[I, p, I*I, I*p]` in a single sweep.
    let mut i_vals = vec![0.0_f32; n];
    let mut horiz4 = vec![[0.0_f32; 4]; n];
    let mut pref4 = vec![[0.0_f64; 4]; w + 1];

    for y in 0..h {
        let row = y * w;
        let g_row = &guide.pixels[row..row + w];
        let p_row = &p_mask[row..row + w];
        let i_row = &mut i_vals[row..row + w];
        let h_row = &mut horiz4[row..row + w];

        let mut a0 = 0.0_f64;
        let mut a1 = 0.0_f64;
        let mut a2 = 0.0_f64;
        let mut a3 = 0.0_f64;
        pref4[0] = [0.0; 4];
        for x in 0..w {
            let px = g_row[x];
            let raw_g = 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2];
            let g = if raw_g.is_finite() { raw_g } else { 0.0 };
            let raw_p = p_row[x];
            let p_clean = if raw_p.is_finite() { raw_p } else { 0.0 };
            let pv = clamp01(p_clean);
            i_row[x] = g;
            let gd = g as f64;
            a0 += gd;
            a1 += p_clean as f64;
            a2 += (g * g) as f64;
            a3 += (g * pv) as f64;
            pref4[x + 1] = [a0, a1, a2, a3];
        }

        let left_end = r.min(w);
        for x in 0..left_end {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(w - 1);
            let inv = 1.0 / ((x1 - x0 + 1) as f64);
            let hi = pref4[x1 + 1];
            let lo = pref4[x0];
            h_row[x] = [
                ((hi[0] - lo[0]) * inv) as f32,
                ((hi[1] - lo[1]) * inv) as f32,
                ((hi[2] - lo[2]) * inv) as f32,
                ((hi[3] - lo[3]) * inv) as f32,
            ];
        }
        if w > 2 * r {
            for x in r..(w - r) {
                let hi = pref4[x + r + 1];
                let lo = pref4[x - r];
                h_row[x] = [
                    ((hi[0] - lo[0]) * inv_full) as f32,
                    ((hi[1] - lo[1]) * inv_full) as f32,
                    ((hi[2] - lo[2]) * inv_full) as f32,
                    ((hi[3] - lo[3]) * inv_full) as f32,
                ];
            }
        }
        let right_start = w.saturating_sub(r).max(left_end);
        for x in right_start..w {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(w - 1);
            let inv = 1.0 / ((x1 - x0 + 1) as f64);
            let hi = pref4[x1 + 1];
            let lo = pref4[x0];
            h_row[x] = [
                ((hi[0] - lo[0]) * inv) as f32,
                ((hi[1] - lo[1]) * inv) as f32,
                ((hi[2] - lo[2]) * inv) as f32,
                ((hi[3] - lo[3]) * inv) as f32,
            ];
        }
    }

    // Pass 1V + 2H fused: vertically slide `[mean_I, mean_p, corr_II, corr_Ip]`, compute `(a, b)`,
    // and immediately run the horizontal box filter on `(a, b)` into `horiz2` (zero intermediate a/b frame!).
    let mut horiz2 = vec![[0.0_f32; 2]; n];
    let mut col4 = vec![[0.0_f64; 4]; w];
    let mut pref2 = vec![[0.0_f64; 2]; w + 1];
    let init_end = r.min(h - 1);
    for sy in 0..=init_end {
        let row = &horiz4[sy * w..(sy + 1) * w];
        for x in 0..w {
            let v = row[x];
            col4[x][0] += v[0] as f64;
            col4[x][1] += v[1] as f64;
            col4[x][2] += v[2] as f64;
            col4[x][3] += v[3] as f64;
        }
    }

    for y in 0..h {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r).min(h - 1);
        let inv_y = 1.0 / ((y1 - y0 + 1) as f64);

        let mut sa = 0.0_f64;
        let mut sb = 0.0_f64;
        pref2[0] = [0.0, 0.0];
        for x in 0..w {
            let c = col4[x];
            let mean_i = (c[0] * inv_y) as f32;
            let mean_p = (c[1] * inv_y) as f32;
            let corr_i = (c[2] * inv_y) as f32;
            let corr_ip = (c[3] * inv_y) as f32;
            let var_i = (corr_i - mean_i * mean_i).max(0.0);
            let cov_ip = corr_ip - mean_i * mean_p;
            let a = cov_ip / (var_i + eps);
            let b = mean_p - a * mean_i;
            sa += a as f64;
            sb += b as f64;
            pref2[x + 1] = [sa, sb];
        }

        let h2_row = &mut horiz2[y * w..(y + 1) * w];
        let left_end = r.min(w);
        for x in 0..left_end {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(w - 1);
            let inv = 1.0 / ((x1 - x0 + 1) as f64);
            h2_row[x] = [
                ((pref2[x1 + 1][0] - pref2[x0][0]) * inv) as f32,
                ((pref2[x1 + 1][1] - pref2[x0][1]) * inv) as f32,
            ];
        }
        if w > 2 * r {
            for x in r..(w - r) {
                h2_row[x] = [
                    ((pref2[x + r + 1][0] - pref2[x - r][0]) * inv_full) as f32,
                    ((pref2[x + r + 1][1] - pref2[x - r][1]) * inv_full) as f32,
                ];
            }
        }
        let right_start = w.saturating_sub(r).max(left_end);
        for x in right_start..w {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(w - 1);
            let inv = 1.0 / ((x1 - x0 + 1) as f64);
            h2_row[x] = [
                ((pref2[x1 + 1][0] - pref2[x0][0]) * inv) as f32,
                ((pref2[x1 + 1][1] - pref2[x0][1]) * inv) as f32,
            ];
        }

        if y + 1 < h {
            let next_y0 = (y + 1).saturating_sub(r);
            let next_y1 = (y + 1 + r).min(h - 1);
            if next_y0 > y0 {
                let leave = &horiz4[y0 * w..(y0 + 1) * w];
                for x in 0..w {
                    let v = leave[x];
                    col4[x][0] -= v[0] as f64;
                    col4[x][1] -= v[1] as f64;
                    col4[x][2] -= v[2] as f64;
                    col4[x][3] -= v[3] as f64;
                }
            }
            if next_y1 > y1 {
                let enter = &horiz4[next_y1 * w..(next_y1 + 1) * w];
                for x in 0..w {
                    let v = enter[x];
                    col4[x][0] += v[0] as f64;
                    col4[x][1] += v[1] as f64;
                    col4[x][2] += v[2] as f64;
                    col4[x][3] += v[3] as f64;
                }
            }
        }
    }
    drop(horiz4);

    // Pass 2V: vertically slide `[mean_a, mean_b]` and directly emit `q = clamp01(mean_a * I + mean_b)`.
    let mut q = vec![0.0_f32; n];
    let mut col2 = vec![[0.0_f64; 2]; w];
    for sy in 0..=init_end {
        let row = &horiz2[sy * w..(sy + 1) * w];
        for x in 0..w {
            col2[x][0] += row[x][0] as f64;
            col2[x][1] += row[x][1] as f64;
        }
    }

    for y in 0..h {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r).min(h - 1);
        let inv_y = 1.0 / ((y1 - y0 + 1) as f64);
        let i_row = &i_vals[y * w..(y + 1) * w];
        let q_row = &mut q[y * w..(y + 1) * w];
        for x in 0..w {
            let ma = (col2[x][0] * inv_y) as f32;
            let mb = (col2[x][1] * inv_y) as f32;
            q_row[x] = clamp01(ma * i_row[x] + mb);
        }
        if y + 1 < h {
            let next_y0 = (y + 1).saturating_sub(r);
            let next_y1 = (y + 1 + r).min(h - 1);
            if next_y0 > y0 {
                let leave = &horiz2[y0 * w..(y0 + 1) * w];
                for x in 0..w {
                    col2[x][0] -= leave[x][0] as f64;
                    col2[x][1] -= leave[x][1] as f64;
                }
            }
            if next_y1 > y1 {
                let enter = &horiz2[next_y1 * w..(next_y1 + 1) * w];
                for x in 0..w {
                    col2[x][0] += enter[x][0] as f64;
                    col2[x][1] += enter[x][1] as f64;
                }
            }
        }
    }
    q
}

/// O(1)-per-pixel separable box filter via division-free interior f64 row prefix sums + vertical sliding sums.
fn box_filter_scalar(data: &[f32], w: usize, h: usize, radius: i32) -> Vec<f32> {
    let n = w * h;
    if n == 0 {
        return Vec::new();
    }
    let r = radius.max(0) as usize;
    let inv_full = 1.0 / (2 * r + 1) as f64;
    let mut horiz = vec![0.0_f32; n];
    let mut prefix = vec![0.0_f64; w + 1];

    for y in 0..h {
        let row = y * w;
        let src = &data[row..row + w];
        let dst = &mut horiz[row..row + w];
        let mut acc = 0.0_f64;
        prefix[0] = 0.0;
        for x in 0..w {
            acc += src[x] as f64;
            prefix[x + 1] = acc;
        }
        let left_end = r.min(w);
        for x in 0..left_end {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(w - 1);
            dst[x] = ((prefix[x1 + 1] - prefix[x0]) / ((x1 - x0 + 1) as f64)) as f32;
        }
        if w > 2 * r {
            for x in r..(w - r) {
                dst[x] = ((prefix[x + r + 1] - prefix[x - r]) * inv_full) as f32;
            }
        }
        let right_start = w.saturating_sub(r).max(left_end);
        for x in right_start..w {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(w - 1);
            dst[x] = ((prefix[x1 + 1] - prefix[x0]) / ((x1 - x0 + 1) as f64)) as f32;
        }
    }

    let mut out = vec![0.0_f32; n];
    let mut col_sum = vec![0.0_f64; w];
    let init_end = r.min(h - 1);
    for sy in 0..=init_end {
        let row = &horiz[sy * w..(sy + 1) * w];
        for x in 0..w {
            col_sum[x] += row[x] as f64;
        }
    }

    for y in 0..h {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r).min(h - 1);
        let inv_cnt = 1.0 / ((y1 - y0 + 1) as f64);
        let dst = &mut out[y * w..(y + 1) * w];
        for x in 0..w {
            dst[x] = (col_sum[x] * inv_cnt) as f32;
        }
        if y + 1 < h {
            let next_y0 = (y + 1).saturating_sub(r);
            let next_y1 = (y + 1 + r).min(h - 1);
            if next_y0 > y0 {
                let leave = &horiz[y0 * w..(y0 + 1) * w];
                for x in 0..w {
                    col_sum[x] -= leave[x] as f64;
                }
            }
            if next_y1 > y1 {
                let enter = &horiz[next_y1 * w..(next_y1 + 1) * w];
                for x in 0..w {
                    col_sum[x] += enter[x] as f64;
                }
            }
        }
    }
    out
}

fn apply_light_wrap_in_place(
    fg: &mut FrameBuffer,
    composited_bg: Option<&FrameBuffer>,
    intensity: f32,
    radius: f32,
    luma_threshold: f32,
    soft_bleed: f32,
) {
    let Some(bg_raw) = composited_bg else {
        return;
    };
    let intens = intensity.max(0.0);
    let w = fg.width as usize;
    let h = fg.height as usize;
    let n = w.saturating_mul(h);
    if intens <= 1e-6 || n == 0 || fg.pixels.len() < n || bg_raw.width == 0 || bg_raw.height == 0 {
        return;
    }

    let scaled_bg;
    let bg_ref: &FrameBuffer = if bg_raw.width == fg.width && bg_raw.height == fg.height {
        bg_raw
    } else {
        match scale_frame(bg_raw, fg.width, fg.height, Scaler::Bilinear) {
            Ok(scaled) => {
                scaled_bg = scaled;
                &scaled_bg
            }
            Err(_) => return,
        }
    };

    // Fuse background luma-threshold gating directly into the symmetric L1-tiled Gaussian blur.
    let rad = if radius.is_finite() {
        (floorf(radius) as i32).clamp(1, 32)
    } else {
        1
    };
    let mut bg_blur = vec![[0.0_f32; 4]; n];
    separable_gaussian_with_luma_gate(
        &bg_ref.pixels[..n],
        &mut bg_blur,
        w,
        h,
        rad,
        Some(luma_threshold),
    );

    // Compute blurred inverted foreground alpha to locate interior perimeter rim.
    let inv_alpha: Vec<f32> = fg.pixels[..n].iter().map(|p| 1.0 - clamp01(p[3])).collect();
    let blurred_inv_alpha = box_filter_scalar(&inv_alpha, w, h, rad);

    let bleed = 1.0 + soft_bleed.max(0.0);
    for i in 0..n {
        let fg_a = clamp01(fg.pixels[i][3]);
        let wrap_amt = clamp01(fg_a * blurred_inv_alpha[i] * bleed) * intens;
        if wrap_amt > 1e-6 {
            let bg_p = bg_blur[i];
            fg.pixels[i][0] += bg_p[0] * wrap_amt;
            fg.pixels[i][1] += bg_p[1] * wrap_amt;
            fg.pixels[i][2] += bg_p[2] * wrap_amt;
        }
    }
}

#[inline(always)]
fn tonemap_loop<F: Fn(f32) -> f32>(pixels: &mut [LinearRgba], desat: f32, map_ch: F) {
    // Cap huge/+inf HDR speculars at 1e15 so rational curves converge cleanly to 1.0 instead of NaN -> 0.0.
    const HDR_CAP: f32 = 1e15;
    if desat > 0.0 {
        const INV_HI_SPAN: f32 = 1.0 / (1.0 - 0.6);
        for p in pixels {
            let r = map_ch(p[0].max(0.0).min(HDR_CAP));
            let g = map_ch(p[1].max(0.0).min(HDR_CAP));
            let b = map_ch(p[2].max(0.0).min(HDR_CAP));
            let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let hi = smoothstep_preinv(0.6, INV_HI_SPAN, luma) * desat;
            p[0] = clamp01(lerp(r, luma, hi));
            p[1] = clamp01(lerp(g, luma, hi));
            p[2] = clamp01(lerp(b, luma, hi));
        }
    } else {
        for p in pixels {
            p[0] = clamp01(map_ch(p[0].max(0.0).min(HDR_CAP)));
            p[1] = clamp01(map_ch(p[1].max(0.0).min(HDR_CAP)));
            p[2] = clamp01(map_ch(p[2].max(0.0).min(HDR_CAP)));
        }
    }
}

fn apply_hdr_tonemap_in_place(
    frame: &mut FrameBuffer,
    method: ToneMapMethod,
    source_peak_nits: f32,
    target_peak_nits: f32,
    desaturate_highlights: f32,
) {
    let ratio = (source_peak_nits / target_peak_nits.max(1.0)).max(1.0);
    let inv_ratio = if ratio.is_finite() { 1.0 / ratio } else { 0.0 };
    let bt2390_scale = 1.0 + inv_ratio;
    let desat = clamp01(desaturate_highlights);

    match method {
        ToneMapMethod::Reinhard => {
            tonemap_loop(&mut frame.pixels, desat, |x| x / (1.0 + x));
        }
        ToneMapMethod::HableFilmic => {
            const A: f32 = 0.15;
            const B: f32 = 0.50;
            const C: f32 = 0.10;
            const D: f32 = 0.20;
            const E: f32 = 0.02;
            const F: f32 = 0.30;
            const CB: f32 = C * B;
            const DE: f32 = D * E;
            const DF: f32 = D * F;
            const E_OVER_F: f32 = E / F;
            let hable_fn = |v: f32| -> f32 {
                ((v * (A * v + CB) + DE) / (v * (A * v + B) + DF)) - E_OVER_F
            };
            let hable_white_inv = 1.0 / hable_fn(11.2).max(1e-4);
            tonemap_loop(&mut frame.pixels, desat, |x| hable_fn(x * 2.0) * hable_white_inv);
        }
        ToneMapMethod::AcesFitted => {
            tonemap_loop(&mut frame.pixels, desat, |x| {
                clamp01((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14))
            });
        }
        ToneMapMethod::Bt2390Eetf => {
            tonemap_loop(&mut frame.pixels, desat, |x| {
                let scaled = x * inv_ratio;
                scaled / (1.0 + scaled) * bt2390_scale
            });
        }
    }
}

fn apply_sdr_on_hdr_in_place(
    frame: &mut FrameBuffer,
    sdr_white_nits: f32,
    paper_white_scale: f32,
    expand_highlights: f32,
) {
    // Normalized relative to 100-nit or 203-nit ITU-R BT.2408 diffuse white.
    let base_scale = (sdr_white_nits.max(80.0) / 100.0) * paper_white_scale.max(0.1);
    let boost = expand_highlights.max(0.0);

    if boost > 0.0 {
        let boost_slope = boost * (1.0 / 0.15);
        for p in &mut frame.pixels {
            for c in 0..3 {
                let v = p[c].max(0.0);
                let hi = if v > 0.85 {
                    1.0 + boost_slope * (v - 0.85)
                } else {
                    1.0
                };
                p[c] = v * base_scale * hi;
            }
        }
    } else {
        for p in &mut frame.pixels {
            p[0] = p[0].max(0.0) * base_scale;
            p[1] = p[1].max(0.0) * base_scale;
            p[2] = p[2].max(0.0) * base_scale;
        }
    }
}

#[inline]
fn ycbcr_709_to_rgb(ycc: [f32; 3]) -> [f32; 3] {
    const INV_07152: f32 = 1.0 / 0.7152;
    let y = ycc[0];
    let cb = ycc[1];
    let cr = ycc[2];
    let r = y + 1.5748 * cr;
    let b = y + 1.8556 * cb;
    let g = (y - 0.2126 * r - 0.0722 * b) * INV_07152;
    [r, g, b]
}
