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
    smoothstep, sqrtf,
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
    pub fn sample_trilinear(&self, rgb: [f32; 3]) -> [f32; 3] {
        let n = self.size as usize;
        if n < 2 || self.table.len() != n * n * n {
            return rgb;
        }
        let max_idx = (n - 1) as f32;
        let mut coords = [0.0_f32; 3];
        for c in 0..3 {
            let span = (self.domain_max[c] - self.domain_min[c]).max(1e-6);
            let norm = clamp01((rgb[c] - self.domain_min[c]) / span);
            coords[c] = norm * max_idx;
        }

        let r0 = (floorf(coords[0]) as usize).min(n - 2);
        let g0 = (floorf(coords[1]) as usize).min(n - 2);
        let b0 = (floorf(coords[2]) as usize).min(n - 2);
        let fr = coords[0] - r0 as f32;
        let fg = coords[1] - g0 as f32;
        let fb = coords[2] - b0 as f32;

        let at = |r: usize, g: usize, b: usize| -> [f32; 3] {
            self.table[(b * n + g) * n + r]
        };

        let c000 = at(r0, g0, b0);
        let c100 = at(r0 + 1, g0, b0);
        let c010 = at(r0, g0 + 1, b0);
        let c110 = at(r0 + 1, g0 + 1, b0);
        let c001 = at(r0, g0, b0 + 1);
        let c101 = at(r0 + 1, g0, b0 + 1);
        let c011 = at(r0, g0 + 1, b0 + 1);
        let c111 = at(r0 + 1, g0 + 1, b0 + 1);

        let mut out = [0.0_f32; 3];
        for c in 0..3 {
            let c00 = lerp(c000[c], c100[c], fr);
            let c10 = lerp(c010[c], c110[c], fr);
            let c01 = lerp(c001[c], c101[c], fr);
            let c11 = lerp(c011[c], c111[c], fr);
            let c0 = lerp(c00, c10, fg);
            let c1 = lerp(c01, c11, fg);
            out[c] = lerp(c0, c1, fb);
        }
        out
    }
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
    if w == 0 || h == 0 {
        return [0.0, 0.7, 0.0];
    }

    const BINS: usize = 16;
    let mut counts = [0u32; BINS * BINS];
    let mut sums = [[0.0_f32; 3]; BINS * BINS];

    let border_x = (w / 10).max(1);
    let border_y = (h / 10).max(1);

    for y in 0..h {
        for x in 0..w {
            let on_border = x < border_x || x >= w - border_x || y < border_y || y >= h - border_y;
            if !on_border {
                continue;
            }
            let p = frame.pixels[y * w + x];
            if p[3] < 0.2 {
                continue;
            }
            let ycc = rgb_to_ycbcr_709([p[0], p[1], p[2]]);
            let chroma_mag = sqrtf(ycc[1] * ycc[1] + ycc[2] * ycc[2]);
            if chroma_mag < 0.04 {
                continue;
            }
            let bx = (((ycc[1] + 0.5) * (BINS as f32 - 0.001)) as usize).min(BINS - 1);
            let by = (((ycc[2] + 0.5) * (BINS as f32 - 0.001)) as usize).min(BINS - 1);
            let bin = by * BINS + bx;
            counts[bin] += 1;
            sums[bin][0] += p[0];
            sums[bin][1] += p[1];
            sums[bin][2] += p[2];
        }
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
        // Fallback: average top-left and top-right corners.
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
    let keep_parity = if top_field_first { 0 } else { 1 };
    let wu = w as usize;
    let prev_matching = prev.filter(|pf| pf.width == w && pf.height == h);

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
                            let m = smoothstep(0.02, 0.12, motion);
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
                    let blend = temp_s * (1.0 - smoothstep(0.03, 0.15, diff));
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
                let motion_gate = 1.0 - smoothstep(0.03, 0.15, diff);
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
                let motion_gate = 1.0 - smoothstep(0.03, 0.15, diff);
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

    let all_unit_gamma = absf(inv_gamma[0] - 1.0) <= 1e-6
        && absf(inv_gamma[1] - 1.0) <= 1e-6
        && absf(inv_gamma[2] - 1.0) <= 1e-6;

    if all_unit_gamma {
        for p in &mut frame.pixels {
            let mut rgb = [
                ((p[0] + lift_c[0] * (1.0 - p[0])) * gain_c[0] + offset_c[0]).max(0.0),
                ((p[1] + lift_c[1] * (1.0 - p[1])) * gain_c[1] + offset_c[1]).max(0.0),
                ((p[2] + lift_c[2] * (1.0 - p[2])) * gain_c[2] + offset_c[2]).max(0.0),
            ];
            let luma = rec709_luma(rgb);
            for c in 0..3 {
                rgb[c] = (luma + (rgb[c] - luma) * saturation).max(0.0);
            }
            p[0] = rgb[0];
            p[1] = rgb[1];
            p[2] = rgb[2];
        }
        return;
    }

    if frame.pixels.len() < 512 {
        for p in &mut frame.pixels {
            let mut rgb = [p[0], p[1], p[2]];
            for c in 0..3 {
                let v = ((rgb[c] + lift_c[c] * (1.0 - rgb[c])) * gain_c[c] + offset_c[c]).max(0.0);
                rgb[c] = powf(v, inv_gamma[c]);
            }
            let luma = rec709_luma(rgb);
            for c in 0..3 {
                rgb[c] = (luma + (rgb[c] - luma) * saturation).max(0.0);
            }
            p[0] = rgb[0];
            p[1] = rgb[1];
            p[2] = rgb[2];
        }
        return;
    }

    let same_gamma = absf(inv_gamma[0] - inv_gamma[1]) <= 1e-6
        && absf(inv_gamma[0] - inv_gamma[2]) <= 1e-6;

    if same_gamma {
        let lut = PowLut::new(inv_gamma[0]);
        for p in &mut frame.pixels {
            let v0 = ((p[0] + lift_c[0] * (1.0 - p[0])) * gain_c[0] + offset_c[0]).max(0.0);
            let v1 = ((p[1] + lift_c[1] * (1.0 - p[1])) * gain_c[1] + offset_c[1]).max(0.0);
            let v2 = ((p[2] + lift_c[2] * (1.0 - p[2])) * gain_c[2] + offset_c[2]).max(0.0);
            let mut rgb = [lut.eval(v0), lut.eval(v1), lut.eval(v2)];
            let luma = rec709_luma(rgb);
            for c in 0..3 {
                rgb[c] = (luma + (rgb[c] - luma) * saturation).max(0.0);
            }
            p[0] = rgb[0];
            p[1] = rgb[1];
            p[2] = rgb[2];
        }
    } else {
        let lut_r = PowLut::new(inv_gamma[0]);
        let lut_g = PowLut::new(inv_gamma[1]);
        let lut_b = PowLut::new(inv_gamma[2]);
        for p in &mut frame.pixels {
            let v0 = ((p[0] + lift_c[0] * (1.0 - p[0])) * gain_c[0] + offset_c[0]).max(0.0);
            let v1 = ((p[1] + lift_c[1] * (1.0 - p[1])) * gain_c[1] + offset_c[1]).max(0.0);
            let v2 = ((p[2] + lift_c[2] * (1.0 - p[2])) * gain_c[2] + offset_c[2]).max(0.0);
            let mut rgb = [lut_r.eval(v0), lut_g.eval(v1), lut_b.eval(v2)];
            let luma = rec709_luma(rgb);
            for c in 0..3 {
                rgb[c] = (luma + (rgb[c] - luma) * saturation).max(0.0);
            }
            p[0] = rgb[0];
            p[1] = rgb[1];
            p[2] = rgb[2];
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
    let do_hue = absf(hue_shift_deg) > 1e-4;
    let rad = hue_shift_deg * (PI / 180.0);
    let cos_h = cosf(rad);
    let sin_h = sinf(rad);
    let one_minus_cos = 1.0 - cos_h;
    let k = 1.0 / 3.0;
    let sqrt_k = sqrtf(k);

    let use_lut = frame.pixels.len() >= 512 && absf(inv_gamma - 1.0) > 1e-6;
    let unit_gamma = absf(inv_gamma - 1.0) <= 1e-6;
    let pow_lut = if use_lut {
        Some(PowLut::new(inv_gamma))
    } else {
        None
    };

    for p in &mut frame.pixels {
        let mut rgb = if unit_gamma {
            [p[0].max(0.0), p[1].max(0.0), p[2].max(0.0)]
        } else if let Some(ref lut) = pow_lut {
            [
                lut.eval(p[0].max(0.0)),
                lut.eval(p[1].max(0.0)),
                lut.eval(p[2].max(0.0)),
            ]
        } else {
            [
                powf(p[0].max(0.0), inv_gamma),
                powf(p[1].max(0.0), inv_gamma),
                powf(p[2].max(0.0), inv_gamma),
            ]
        };
        for c in 0..3 {
            rgb[c] = ((rgb[c] - 0.5) * contrast + 0.5 + brightness).max(0.0);
        }
        // Saturation
        let luma = rec709_luma(rgb);
        for c in 0..3 {
            rgb[c] = luma + (rgb[c] - luma) * saturation;
        }
        // Hue rotation around (1,1,1)/sqrt(3).
        if do_hue {
            let dot = (rgb[0] + rgb[1] + rgb[2]) * k;
            let cross = [
                (rgb[2] - rgb[1]) * sqrt_k,
                (rgb[0] - rgb[2]) * sqrt_k,
                (rgb[1] - rgb[0]) * sqrt_k,
            ];
            for c in 0..3 {
                rgb[c] = rgb[c] * cos_h + cross[c] * sin_h + dot * one_minus_cos;
            }
        }
        p[0] = rgb[0].max(0.0);
        p[1] = rgb[1].max(0.0);
        p[2] = rgb[2].max(0.0);
        p[3] = clamp01(p[3] * opacity);
    }
}

fn apply_sharpen_into(frame: &FrameBuffer, out: &mut FrameBuffer, k: f32) {
    let w = frame.width as usize;
    let h = frame.height as usize;
    prepare_output_frame(out, frame.width, frame.height);
    if w == 0 || h == 0 {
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
        // Interior x in 1..(w - 1) — zero clamping, zero bounds checks
        for x in 1..(w - 1) {
            let c = row_c[x];
            let n = row_n[x];
            let s = row_s[x];
            let wp = row_c[x - 1];
            let ep = row_c[x + 1];
            dst[x] = [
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
    let hi = sim + sm;
    let sim2 = sim * sim;
    let hi2 = hi * hi;
    let spill = clamp01(spill_suppression);

    let dom_idx = if key_rgb[1] > key_rgb[0] * 1.3 && key_rgb[1] > key_rgb[2] * 1.3 {
        Some(1usize)
    } else if key_rgb[2] > key_rgb[0] * 1.3 && key_rgb[2] > key_rgb[1] * 1.3 {
        Some(2usize)
    } else if key_rgb[0] > key_rgb[1] * 1.3 && key_rgb[0] > key_rgb[2] * 1.3 {
        Some(0usize)
    } else {
        None
    };

    const INV_CB: f32 = 1.0 / 1.8556;
    const INV_CR: f32 = 1.0 / 1.5748;

    for p in &mut frame.pixels {
        let y = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
        let cb = (p[2] - y) * INV_CB;
        let cr = (p[0] - y) * INV_CR;
        let dcb = cb - key_cb;
        let dcr = cr - key_cr;
        let dist2 = dcb * dcb + dcr * dcr;
        // Exact squared-distance bypass skips `sqrtf` on solid key & solid foreground pixels.
        let key_alpha = if dist2 <= sim2 {
            0.0
        } else if dist2 >= hi2 {
            1.0
        } else {
            smoothstep(sim, hi, sqrtf(dist2))
        };
        p[3] = clamp01(p[3] * key_alpha);

        if spill > 0.0 && key_mag > 1e-5 {
            let proj = cb * key_dir[0] + cr * key_dir[1];
            if proj > 0.0 {
                if let Some(dom) = dom_idx {
                    let other_a = p[(dom + 1) % 3];
                    let other_b = p[(dom + 2) % 3];
                    let cap = other_a.max(other_b);
                    if p[dom] > cap {
                        p[dom] = lerp(p[dom], cap, spill);
                    }
                } else {
                    let new_cb = cb - spill * proj * key_dir[0];
                    let new_cr = cr - spill * proj * key_dir[1];
                    let new_y = (y - spill * proj * 0.5).max(0.0);
                    let despill = ycbcr_709_to_rgb([new_y, new_cb, new_cr]);
                    p[0] = despill[0].max(0.0);
                    p[1] = despill[1].max(0.0);
                    p[2] = despill[2].max(0.0);
                }
            }
        }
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
    let hi = sim + sm;
    let sim2 = sim * sim;
    let hi2 = hi * hi;
    for p in &mut frame.pixels {
        let dr = p[0] - key_rgb[0];
        let dg = p[1] - key_rgb[1];
        let db = p[2] - key_rgb[2];
        let dist2 = dr * dr + dg * dg + db * db;
        let mask = if dist2 <= sim2 {
            0.0
        } else if dist2 >= hi2 {
            1.0
        } else {
            smoothstep(sim, hi, sqrtf(dist2))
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

    for p in &mut frame.pixels {
        let luma = rec709_luma([p[0], p[1], p[2]]);
        let low = smoothstep(luma_min, luma_min + min_sm, luma);
        let high = 1.0 - smoothstep(luma_max - max_sm, luma_max, luma);
        let mut mask = clamp01(low * high);
        if invert {
            mask = 1.0 - mask;
        }
        p[3] = clamp01(p[3] * mask);
    }
}

fn apply_lut_in_place(frame: &mut FrameBuffer, lut: &Lut3D, intensity: f32) {
    let k = clamp01(intensity);
    for p in &mut frame.pixels {
        let mapped = lut.sample_trilinear([p[0], p[1], p[2]]);
        p[0] = lerp(p[0], mapped[0], k);
        p[1] = lerp(p[1], mapped[1], k);
        p[2] = lerp(p[2], mapped[2], k);
    }
}

fn apply_image_mask_blend_in_place(
    frame: &mut FrameBuffer,
    mode: MaskBlendMode,
    mask: Option<&FrameBuffer>,
    color: LinearRgba,
    stretch: bool,
) {
    let w = frame.width;
    let h = frame.height;
    for y in 0..h {
        for x in 0..w {
            let m = if let Some(mf) = mask {
                let (mx, my) = if stretch {
                    (
                        ((x as u64 * mf.width as u64) / w as u64) as u32,
                        ((y as u64 * mf.height as u64) / h as u64) as u32,
                    )
                } else {
                    (x % mf.width, y % mf.height)
                };
                mf.get_pixel(mx, my).unwrap_or([1.0, 1.0, 1.0, 1.0])
            } else {
                [1.0, 1.0, 1.0, 1.0]
            };
            let idx = (y as usize) * (w as usize) + (x as usize);
            let p = &mut frame.pixels[idx];
            let tinted = [
                m[0] * color[0],
                m[1] * color[1],
                m[2] * color[2],
                m[3] * color[3],
            ];
            match mode {
                MaskBlendMode::AlphaMaskAlphaChannel => {
                    p[3] = clamp01(p[3] * tinted[3]);
                }
                MaskBlendMode::AlphaMaskColorChannel => {
                    let luma = rec709_luma([tinted[0], tinted[1], tinted[2]]);
                    p[3] = clamp01(p[3] * luma);
                }
                MaskBlendMode::ColorMultiply => {
                    p[0] *= tinted[0];
                    p[1] *= tinted[1];
                    p[2] *= tinted[2];
                }
                MaskBlendMode::ColorAdd => {
                    p[0] += tinted[0];
                    p[1] += tinted[1];
                    p[2] += tinted[2];
                }
                MaskBlendMode::ColorSubtract => {
                    p[0] = (p[0] - tinted[0]).max(0.0);
                    p[1] = (p[1] - tinted[1]).max(0.0);
                    p[2] = (p[2] - tinted[2]).max(0.0);
                }
            }
        }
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
    let new_w = frame.width as i32 - left - right;
    let new_h = frame.height as i32 - top - bottom;
    if new_w <= 0 || new_h <= 0 {
        return Err(FilterError::InvalidDimensions);
    }
    let mut out = FrameBuffer::filled(new_w as u32, new_h as u32, pad_color)
        .map_err(|_| FilterError::InvalidDimensions)?;

    for dy in 0..new_h {
        let sy = dy + top;
        if sy < 0 || sy >= frame.height as i32 {
            continue;
        }
        for dx in 0..new_w {
            let sx = dx + left;
            if sx < 0 || sx >= frame.width as i32 {
                continue;
            }
            if let Some(p) = frame.get_pixel(sx as u32, sy as u32) {
                out.set_pixel(dx as u32, dy as u32, p);
            }
        }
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
    if target_w == 0 || target_h == 0 {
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
            let ox = (target_w - sw) / 2;
            let oy = (target_h - sh) / 2;
            for y in 0..sh {
                for x in 0..sw {
                    if let Some(p) = scaled.get_pixel(x, y) {
                        out.set_pixel(ox + x, oy + y, p);
                    }
                }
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
            let ox = (sw - target_w) / 2;
            let oy = (sh - target_h) / 2;
            for y in 0..target_h {
                for x in 0..target_w {
                    if let Some(p) = scaled.get_pixel(ox + x, oy + y) {
                        out.set_pixel(x, y, p);
                    }
                }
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
    let out_w = limit_width.unwrap_or(frame.width).max(1);
    let out_h = limit_height.unwrap_or(frame.height).max(1);
    let mut out = FrameBuffer::new(out_w, out_h).map_err(|_| FilterError::InvalidDimensions)?;
    let t_s = timestamp_us as f32 / 1_000_000.0;
    let off_x = speed_x_px_s * t_s;
    let off_y = speed_y_px_s * t_s;
    let fw = frame.width as f32;
    let fh = frame.height as f32;

    for y in 0..out_h {
        for x in 0..out_w {
            let sx = x as f32 + off_x;
            let sy = y as f32 + off_y;
            let (ux, uy) = if loop_wrap {
                (fract(sx / fw) * fw, fract(sy / fh) * fh)
            } else {
                (sx, sy)
            };
            if ux >= 0.0 && ux < fw && uy >= 0.0 && uy < fh {
                let ix = floorf(ux) as u32;
                let iy = floorf(uy) as u32;
                if let Some(p) = frame.get_pixel(ix, iy) {
                    out.set_pixel(x, y, p);
                }
            }
        }
    }
    Ok(out)
}

fn build_blur_weights(radius: i32, gaussian: bool) -> Vec<f32> {
    let sigma = (radius as f32 * 0.5).max(0.5);
    let two_sig2 = 2.0 * sigma * sigma;
    let mut weights = Vec::with_capacity((radius * 2 + 1) as usize);
    let mut wsum = 0.0_f32;
    for k in -radius..=radius {
        let wt = if gaussian {
            expf(-(k as f32 * k as f32) / two_sig2)
        } else {
            1.0
        };
        weights.push(wt);
        wsum += wt;
    }
    let inv_sum = 1.0 / wsum;
    for wt in &mut weights {
        *wt *= inv_sum;
    }
    weights
}

#[allow(clippy::too_many_arguments)]
fn blur_horizontal_pass(
    src_pixels: &[LinearRgba],
    horiz: &mut [LinearRgba],
    premul_row: &mut [LinearRgba],
    w: usize,
    h: usize,
    radius: i32,
    weights: &[f32],
    luma_gate_threshold: Option<f32>,
) {
    let r = radius as usize;
    let win = weights.len();
    let gate_hi = luma_gate_threshold.map(|t| (t + 0.25).max(t + 1e-3));

    for y in 0..h {
        let src_row = &src_pixels[y * w..(y + 1) * w];
        let dst_row = &mut horiz[y * w..(y + 1) * w];

        if let (Some(lo), Some(hi)) = (luma_gate_threshold, gate_hi) {
            for (pm, &s) in premul_row.iter_mut().zip(src_row.iter()) {
                let luma = rec709_luma([s[0], s[1], s[2]]);
                let gate = smoothstep(lo, hi, luma);
                let a = clamp01(s[3]);
                let ga = gate * a;
                *pm = [s[0] * ga, s[1] * ga, s[2] * ga, a];
            }
        } else {
            for (pm, &s) in premul_row.iter_mut().zip(src_row.iter()) {
                let a = clamp01(s[3]);
                *pm = [s[0] * a, s[1] * a, s[2] * a, a];
            }
        }

        let left_end = r.min(w);
        for x in 0..left_end {
            let mut acc = [0.0_f32; 4];
            for (i, k) in (-radius..=radius).enumerate() {
                let cx = (x as i32 + k).clamp(0, w as i32 - 1) as usize;
                let s = premul_row[cx];
                let wt = weights[i];
                acc[0] += s[0] * wt;
                acc[1] += s[1] * wt;
                acc[2] += s[2] * wt;
                acc[3] += s[3] * wt;
            }
            dst_row[x] = acc;
        }
        if w > 2 * r {
            for x in r..(w - r) {
                let slice = &premul_row[x - r..x - r + win];
                let mut acc = [0.0_f32; 4];
                for (&s, &wt) in slice.iter().zip(weights.iter()) {
                    acc[0] += s[0] * wt;
                    acc[1] += s[1] * wt;
                    acc[2] += s[2] * wt;
                    acc[3] += s[3] * wt;
                }
                dst_row[x] = acc;
            }
        }
        let right_start = w.saturating_sub(r).max(left_end);
        for x in right_start..w {
            let mut acc = [0.0_f32; 4];
            for (i, k) in (-radius..=radius).enumerate() {
                let cx = (x as i32 + k).clamp(0, w as i32 - 1) as usize;
                let s = premul_row[cx];
                let wt = weights[i];
                acc[0] += s[0] * wt;
                acc[1] += s[1] * wt;
                acc[2] += s[2] * wt;
                acc[3] += s[3] * wt;
            }
            dst_row[x] = acc;
        }
    }
}

fn blur_vertical_pass(
    horiz: &[LinearRgba],
    dst_pixels: &mut [LinearRgba],
    row_acc: &mut [LinearRgba],
    w: usize,
    h: usize,
    radius: i32,
    weights: &[f32],
) {
    for y in 0..h {
        row_acc.fill([0.0; 4]);
        for (i, k) in (-radius..=radius).enumerate() {
            let cy = (y as i32 + k).clamp(0, h as i32 - 1) as usize;
            let wt = weights[i];
            let src_row = &horiz[cy * w..(cy + 1) * w];
            for (acc, &s) in row_acc.iter_mut().zip(src_row.iter()) {
                acc[0] += s[0] * wt;
                acc[1] += s[1] * wt;
                acc[2] += s[2] * wt;
                acc[3] += s[3] * wt;
            }
        }
        let dst_row = &mut dst_pixels[y * w..(y + 1) * w];
        for (dst, &acc) in dst_row.iter_mut().zip(row_acc.iter()) {
            let a = clamp01(acc[3]);
            if a <= 1e-6 {
                *dst = [0.0, 0.0, 0.0, 0.0];
            } else {
                let inv_a = 1.0 / a;
                *dst = [acc[0] * inv_a, acc[1] * inv_a, acc[2] * inv_a, a];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn separable_blur_with_scratch(
    src_pixels: &[LinearRgba],
    dst_pixels: &mut [LinearRgba],
    w: usize,
    h: usize,
    radius: i32,
    gaussian: bool,
    luma_gate_threshold: Option<f32>,
    horiz: &mut Vec<LinearRgba>,
    premul_row: &mut Vec<LinearRgba>,
    row_acc: &mut Vec<LinearRgba>,
) {
    let n = w * h;
    if n == 0 {
        return;
    }
    let weights = build_blur_weights(radius, gaussian);
    horiz.resize(n, [0.0; 4]);
    premul_row.resize(w, [0.0; 4]);
    row_acc.resize(w, [0.0; 4]);
    blur_horizontal_pass(
        src_pixels,
        horiz,
        premul_row,
        w,
        h,
        radius,
        &weights,
        luma_gate_threshold,
    );
    blur_vertical_pass(horiz, dst_pixels, row_acc, w, h, radius, &weights);
}

fn apply_blur_in_place(frame: &mut FrameBuffer, kind: BlurKind, radius: f32, passes: u8) {
    let r = (floorf(radius) as i32).clamp(0, 32);
    if r == 0 || frame.pixels.is_empty() {
        return;
    }
    let w = frame.width as usize;
    let h = frame.height as usize;
    let num_passes = passes.clamp(1, 6);
    let mut horiz = Vec::new();
    let mut premul_row = Vec::new();
    let mut row_acc = Vec::new();

    for _ in 0..num_passes {
        match kind {
            BlurKind::Box => separable_blur_in_place_step(
                &mut frame.pixels,
                w,
                h,
                r,
                false,
                &mut horiz,
                &mut premul_row,
                &mut row_acc,
            ),
            BlurKind::Gaussian => separable_blur_in_place_step(
                &mut frame.pixels,
                w,
                h,
                r,
                true,
                &mut horiz,
                &mut premul_row,
                &mut row_acc,
            ),
            BlurKind::DualKawase => {
                separable_blur_in_place_step(
                    &mut frame.pixels,
                    w,
                    h,
                    (r / 2).max(1),
                    true,
                    &mut horiz,
                    &mut premul_row,
                    &mut row_acc,
                );
                separable_blur_in_place_step(
                    &mut frame.pixels,
                    w,
                    h,
                    r,
                    true,
                    &mut horiz,
                    &mut premul_row,
                    &mut row_acc,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn separable_blur_in_place_step(
    pixels: &mut [LinearRgba],
    w: usize,
    h: usize,
    radius: i32,
    gaussian: bool,
    horiz: &mut Vec<LinearRgba>,
    premul_row: &mut Vec<LinearRgba>,
    row_acc: &mut Vec<LinearRgba>,
) {
    let n = w * h;
    if n == 0 {
        return;
    }
    let weights = build_blur_weights(radius, gaussian);
    horiz.resize(n, [0.0; 4]);
    premul_row.resize(w, [0.0; 4]);
    row_acc.resize(w, [0.0; 4]);
    blur_horizontal_pass(pixels, horiz, premul_row, w, h, radius, &weights, None);
    blur_vertical_pass(horiz, pixels, row_acc, w, h, radius, &weights);
}

fn apply_drop_shadow(
    frame: &FrameBuffer,
    offset_x: f32,
    offset_y: f32,
    blur_radius: f32,
    color: LinearRgba,
    spread: f32,
) -> FrameBuffer {
    let w = frame.width;
    let h = frame.height;
    let mut alpha_buf =
        FrameBuffer::filled(w, h, [0.0, 0.0, 0.0, 0.0]).unwrap_or_else(|_| frame.clone());
    let spread_gain = 1.0 + spread.clamp(0.0, 4.0);

    for y in 0..h {
        for x in 0..w {
            let sx = floorf(x as f32 - offset_x) as i32;
            let sy = floorf(y as f32 - offset_y) as i32;
            let a = if sx >= 0 && sx < w as i32 && sy >= 0 && sy < h as i32 {
                clamp01(frame.pixels[(sy as usize) * (w as usize) + (sx as usize)][3] * spread_gain)
            } else {
                0.0
            };
            alpha_buf.set_pixel(x, y, [color[0], color[1], color[2], a * color[3]]);
        }
    }

    apply_blur_in_place(&mut alpha_buf, BlurKind::Gaussian, blur_radius, 1);
    let mut out = alpha_buf;

    // Composite foreground source OVER shadow.
    for (dst, &src) in out.pixels.iter_mut().zip(frame.pixels.iter()) {
        let sa = clamp01(src[3]);
        let da = clamp01(dst[3]);
        let out_a = sa + da * (1.0 - sa);
        if out_a <= 1e-6 {
            *dst = [0.0, 0.0, 0.0, 0.0];
        } else {
            let inv_a = 1.0 / out_a;
            for c in 0..3 {
                dst[c] = (src[c] * sa + dst[c] * da * (1.0 - sa)) * inv_a;
            }
            dst[3] = out_a;
        }
    }
    out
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
    let count = (frame.width as usize) * (frame.height as usize);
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
        for a in &mut refined {
            *a = smoothstep(0.5 - f, 0.5 + f, *a);
        }
    }

    // 3. Temporal anti-shimmer.
    let ts = clamp01(temporal_smoothing);
    if ts > 0.0 {
        if let Some(prev_a) = &ctx.prev_matte_alpha {
            if prev_a.len() == count {
                for i in 0..count {
                    let delta = absf(refined[i] - prev_a[i]);
                    // Suppress subtle boundary shimmer (<0.20 delta), allow real motion through.
                    let shimmer_suppress = ts * (1.0 - smoothstep(0.05, 0.25, delta));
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
                let y = rec709_luma([p[0], p[1], p[2]]);
                p[0] = lerp(y, p[0], a);
                p[1] = lerp(y, p[1], a);
                p[2] = lerp(y, p[2], a);
            }
        }
    }
}

/// Fast separable guided filter refining coarse AI matte `p` against image luminance guide `I`.
fn guided_filter_alpha(
    guide: &FrameBuffer,
    p_mask: &[f32],
    radius: i32,
    eps: f32,
) -> Vec<f32> {
    let w = guide.width as usize;
    let h = guide.height as usize;
    let n = w * h;

    let mut i_vals = Vec::with_capacity(n);
    let mut ii_vals = Vec::with_capacity(n);
    let mut ip_vals = Vec::with_capacity(n);
    for (px, &p) in guide.pixels.iter().zip(p_mask.iter()) {
        let g = rec709_luma([px[0], px[1], px[2]]);
        let pv = clamp01(p);
        i_vals.push(g);
        ii_vals.push(g * g);
        ip_vals.push(g * pv);
    }

    let mean_i = box_filter_scalar(&i_vals, w, h, radius);
    let mean_p = box_filter_scalar(p_mask, w, h, radius);
    let corr_i = box_filter_scalar(&ii_vals, w, h, radius);
    let corr_ip = box_filter_scalar(&ip_vals, w, h, radius);

    let mut a_buf = vec![0.0_f32; n];
    let mut b_buf = vec![0.0_f32; n];
    for idx in 0..n {
        let var_i = (corr_i[idx] - mean_i[idx] * mean_i[idx]).max(0.0);
        let cov_ip = corr_ip[idx] - mean_i[idx] * mean_p[idx];
        let a = cov_ip / (var_i + eps);
        let b = mean_p[idx] - a * mean_i[idx];
        a_buf[idx] = a;
        b_buf[idx] = b;
    }

    let mean_a = box_filter_scalar(&a_buf, w, h, radius);
    let mean_b = box_filter_scalar(&b_buf, w, h, radius);

    let mut q = Vec::with_capacity(n);
    for idx in 0..n {
        q.push(clamp01(mean_a[idx] * i_vals[idx] + mean_b[idx]));
    }
    q
}

/// O(1)-per-pixel separable box filter via f64 row prefix sums + sequential vertical sliding sums.
fn box_filter_scalar(data: &[f32], w: usize, h: usize, radius: i32) -> Vec<f32> {
    let n = w * h;
    if n == 0 {
        return Vec::new();
    }
    let r = radius.max(0) as usize;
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
        for x in 0..w {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(w - 1);
            let cnt = (x1 - x0 + 1) as f64;
            dst[x] = ((prefix[x1 + 1] - prefix[x0]) / cnt) as f32;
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
    if intens <= 1e-6 {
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

    // Fuse background luma-threshold gating directly into the separable blur pass (zero bg clone).
    let w = fg.width as usize;
    let h = fg.height as usize;
    let rad = (floorf(radius) as i32).clamp(1, 32);
    let mut bg_blur = vec![[0.0_f32; 4]; w * h];
    let mut horiz = Vec::new();
    let mut premul_row = Vec::new();
    let mut row_acc = Vec::new();
    separable_blur_with_scratch(
        &bg_ref.pixels,
        &mut bg_blur,
        w,
        h,
        rad,
        true,
        Some(luma_threshold),
        &mut horiz,
        &mut premul_row,
        &mut row_acc,
    );

    // Compute blurred inverted foreground alpha to locate interior perimeter rim.
    let inv_alpha: Vec<f32> = fg.pixels.iter().map(|p| 1.0 - clamp01(p[3])).collect();
    let blurred_inv_alpha = box_filter_scalar(&inv_alpha, w, h, rad);

    let bleed = 1.0 + soft_bleed.max(0.0);
    for i in 0..fg.pixels.len() {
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

fn apply_hdr_tonemap_in_place(
    frame: &mut FrameBuffer,
    method: ToneMapMethod,
    source_peak_nits: f32,
    target_peak_nits: f32,
    desaturate_highlights: f32,
) {
    let ratio = (source_peak_nits / target_peak_nits.max(1.0)).max(1.0);
    let inv_ratio = 1.0 / ratio;
    let bt2390_scale = 1.0 + inv_ratio;
    let desat = clamp01(desaturate_highlights);

    let hable_fn = |v: f32| -> f32 {
        let a = 0.15;
        let b = 0.50;
        let c = 0.10;
        let d = 0.20;
        let e = 0.02;
        let f = 0.30;
        ((v * (a * v + c * b) + d * e) / (v * (a * v + b) + d * f)) - e / f
    };
    let hable_white_inv = 1.0 / hable_fn(11.2).max(1e-4);

    for p in &mut frame.pixels {
        let mut mapped = [0.0_f32; 3];
        for c in 0..3 {
            let x = p[c].max(0.0);
            mapped[c] = match method {
                ToneMapMethod::Reinhard => x / (1.0 + x),
                ToneMapMethod::HableFilmic => hable_fn(x * 2.0) * hable_white_inv,
                ToneMapMethod::AcesFitted => {
                    let a = 2.51;
                    let b = 0.03;
                    let c_k = 2.43;
                    let d = 0.59;
                    let e = 0.14;
                    clamp01((x * (a * x + b)) / (x * (c_k * x + d) + e))
                }
                ToneMapMethod::Bt2390Eetf => {
                    let scaled = x * inv_ratio;
                    scaled / (1.0 + scaled) * bt2390_scale
                }
            };
        }
        if desat > 0.0 {
            let luma = rec709_luma(mapped);
            let hi = smoothstep(0.6, 1.0, luma) * desat;
            for c in 0..3 {
                mapped[c] = lerp(mapped[c], luma, hi);
            }
        }
        p[0] = clamp01(mapped[0]);
        p[1] = clamp01(mapped[1]);
        p[2] = clamp01(mapped[2]);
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

    for p in &mut frame.pixels {
        for c in 0..3 {
            let v = p[c].max(0.0);
            let hi = if v > 0.85 && boost > 0.0 {
                1.0 + boost * ((v - 0.85) / 0.15)
            } else {
                1.0
            };
            p[c] = v * base_scale * hi;
        }
    }
}

#[inline]
fn ycbcr_709_to_rgb(ycc: [f32; 3]) -> [f32; 3] {
    let y = ycc[0];
    let cb = ycc[1];
    let cr = ycc[2];
    let r = y + 1.5748 * cr;
    let b = y + 1.8556 * cb;
    let g = (y - 0.2126 * r - 0.0722 * b) / 0.7152;
    [r, g, b]
}
