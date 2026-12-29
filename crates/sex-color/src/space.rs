//! Wide-gamut color spaces, ITU-R / SMPTE / IEC transfer functions,
//! 3x3 CIE gamut conversion matrices, Oklab, and HDR tone mapping.
//!
//! Linear-light spaces ([`ColorSpace::LinearRec709`] and [`ColorSpace::LinearRec2020`])
//! are referenced to [`REF_WHITE_NITS`] (`100.0` cd/m^2 = `1.0`), allowing SDR (`[0.0, 1.0]`)
//! and HDR (`> 1.0`, e.g. `10.0` = 1000 nits) to coexist in wide-gamut compositing without
//! BT.709 gamut clamping.

use libm::{cbrtf, copysignf, expf, fabsf, log10f, logf, powf};

/// Reference SDR diffuse white luminance in cd/m^2 (nits), corresponding to linear `1.0`.
pub const REF_WHITE_NITS: f32 = 100.0;

/// SMPTE ST.2084 (PQ) absolute peak luminance in cd/m^2 (nits).
pub const PQ_PEAK_NITS: f32 = 10_000.0;

/// ITU-R BT.2100 HLG nominal display peak luminance in cd/m^2 (nits).
pub const HLG_NOMINAL_PEAK_NITS: f32 = 1_000.0;

/// ITU-R BT.2408 standard SDR graphics reference white on HDR canvases (nits).
pub const BT2408_SDR_WHITE_NITS: f32 = 203.0;

/// Color gamut primaries (all sharing CIE D65 white point `(0.3127, 0.3290)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ColorPrimaries {
    /// ITU-R BT.709 / sRGB primaries.
    Rec709,
    /// ITU-R BT.2020 wide-gamut primaries.
    Rec2020,
    /// ITU-R BT.601 (SMPTE-C 525-line) primaries.
    Rec601,
}

impl ColorPrimaries {
    /// Alias for [`ColorPrimaries::Rec709`] (sRGB shares BT.709 primaries).
    pub const SRGB: Self = Self::Rec709;

    /// Returns the `[Kr, Kg, Kb]` Y'CbCr luma coefficients for these primaries.
    #[inline]
    pub const fn luma_weights(self) -> [f32; 3] {
        match self {
            Self::Rec709 => [0.2126, 0.7152, 0.0722],
            Self::Rec2020 => [0.2627, 0.6780, 0.0593],
            Self::Rec601 => [0.2990, 0.5870, 0.1140],
        }
    }
}

/// Supported color spaces and transfer encodings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ColorSpace {
    /// Standard sRGB (IEC 61966-2-1 transfer + BT.709 primaries).
    Srgb,
    /// ITU-R BT.709 OETF + BT.709 primaries.
    Rec709,
    /// ITU-R BT.601 OETF + BT.601 SMPTE-C primaries.
    Rec601,
    /// ITU-R BT.2020 12-bit OETF + BT.2020 primaries.
    Rec2020,
    /// Linear-light RGB with BT.709 / sRGB primaries (`1.0` = 100 nits).
    LinearRec709,
    /// Linear-light wide-gamut RGB with BT.2020 primaries (`1.0` = 100 nits).
    LinearRec2020,
    /// HDR10 SMPTE ST.2084 (PQ) perceptual quantizer + BT.2020 primaries.
    Hdr10Pq,
    /// Hybrid Log-Gamma (ARIB STD-B67 / BT.2100) + BT.2020 primaries.
    Hlg,
    /// Perceptual Oklab color space (`[L, a, b]`).
    Oklab,
}

impl ColorSpace {
    /// Returns the color primaries for RGB spaces, or `None` for perceptual [`ColorSpace::Oklab`].
    #[inline]
    pub const fn primaries(self) -> Option<ColorPrimaries> {
        match self {
            Self::Srgb | Self::Rec709 | Self::LinearRec709 => Some(ColorPrimaries::Rec709),
            Self::Rec601 => Some(ColorPrimaries::Rec601),
            Self::Rec2020 | Self::LinearRec2020 | Self::Hdr10Pq | Self::Hlg => {
                Some(ColorPrimaries::Rec2020)
            }
            Self::Oklab => None,
        }
    }

    /// Returns `true` if this color space stores linear-light RGB values.
    #[inline]
    pub const fn is_linear(self) -> bool {
        matches!(self, Self::LinearRec709 | Self::LinearRec2020)
    }

    /// Returns `true` if this color space is an HDR transfer space (`Hdr10Pq` or `Hlg`).
    #[inline]
    pub const fn is_hdr(self) -> bool {
        matches!(self, Self::Hdr10Pq | Self::Hlg)
    }

    /// Applies the 1D transfer function (EOTF / inverse OETF) to convert an encoded
    /// signal sample into linear light (`1.0 = 100 nits` for PQ).
    ///
    /// For [`ColorSpace::Hlg`], applies the 1D ARIB STD-B67 inverse OETF (`[0, 1] -> [0, 1]`);
    /// for full BT.2100 display luminance with OOTF, use [`hlg_to_linear_nits`] or [`convert_rgb`].
    #[inline]
    pub fn to_linear_scalar(self, v: f32) -> f32 {
        match self {
            Self::Srgb => srgb_to_linear(v),
            Self::Rec709 => rec709_to_linear(v),
            Self::Rec601 => rec601_to_linear(v),
            Self::Rec2020 => rec2020_to_linear(v),
            Self::LinearRec709 | Self::LinearRec2020 | Self::Oklab => v,
            Self::Hdr10Pq => pq_eotf_nits(v) / REF_WHITE_NITS,
            Self::Hlg => hlg_inverse_oetf(v),
        }
    }

    /// Applies the 1D OETF / inverse EOTF to convert linear light into an encoded signal.
    #[inline]
    pub fn from_linear_scalar(self, v: f32) -> f32 {
        match self {
            Self::Srgb => linear_to_srgb(v),
            Self::Rec709 => linear_to_rec709(v),
            Self::Rec601 => linear_to_rec601(v),
            Self::Rec2020 => linear_to_rec2020(v),
            Self::LinearRec709 | Self::LinearRec2020 | Self::Oklab => v,
            Self::Hdr10Pq => pq_oetf_nits(v * REF_WHITE_NITS),
            Self::Hlg => hlg_oetf(v),
        }
    }
}

// ---------------------------------------------------------------------------
// 1D Transfer Functions (EOTF & OETF)
// ---------------------------------------------------------------------------

/// IEC 61966-2-1 sRGB EOTF (sign-preserving for extended wide-gamut values).
#[inline]
pub fn srgb_to_linear(v: f32) -> f32 {
    if !v.is_finite() {
        return 0.0;
    }
    let a = fabsf(v);
    let lin = if a <= 0.04045 {
        a / 12.92
    } else {
        powf((a + 0.055) / 1.055, 2.4)
    };
    copysignf(lin, v)
}

/// IEC 61966-2-1 sRGB OETF (sign-preserving for extended wide-gamut values).
#[inline]
pub fn linear_to_srgb(v: f32) -> f32 {
    if !v.is_finite() {
        return 0.0;
    }
    let a = fabsf(v);
    let enc = if a <= 0.003_130_8 {
        a * 12.92
    } else {
        1.055 * powf(a, 1.0 / 2.4) - 0.055
    };
    copysignf(enc, v)
}

/// ITU-R BT.709 inverse OETF (sign-preserving).
#[inline]
pub fn rec709_to_linear(v: f32) -> f32 {
    if !v.is_finite() {
        return 0.0;
    }
    let a = fabsf(v);
    let lin = if a < 0.081 {
        a / 4.5
    } else {
        powf((a + 0.099) / 1.099, 1.0 / 0.45)
    };
    copysignf(lin, v)
}

/// ITU-R BT.709 OETF (sign-preserving).
#[inline]
pub fn linear_to_rec709(v: f32) -> f32 {
    if !v.is_finite() {
        return 0.0;
    }
    let a = fabsf(v);
    let enc = if a < 0.018 {
        4.5 * a
    } else {
        1.099 * powf(a, 0.45) - 0.099
    };
    copysignf(enc, v)
}

/// ITU-R BT.601 inverse OETF (identical curve to BT.709).
#[inline]
pub fn rec601_to_linear(v: f32) -> f32 {
    rec709_to_linear(v)
}

/// ITU-R BT.601 OETF (identical curve to BT.709).
#[inline]
pub fn linear_to_rec601(v: f32) -> f32 {
    linear_to_rec709(v)
}

/// ITU-R BT.2020 12-bit continuous constants.
const BT2020_ALPHA: f32 = 1.099_296_8;
const BT2020_BETA: f32 = 0.018_053_97;
const BT2020_CUTOFF: f32 = 4.5 * BT2020_BETA;

/// ITU-R BT.2020 inverse OETF (sign-preserving).
#[inline]
pub fn rec2020_to_linear(v: f32) -> f32 {
    if !v.is_finite() {
        return 0.0;
    }
    let a = fabsf(v);
    let lin = if a < BT2020_CUTOFF {
        a / 4.5
    } else {
        powf((a + (BT2020_ALPHA - 1.0)) / BT2020_ALPHA, 1.0 / 0.45)
    };
    copysignf(lin, v)
}

/// ITU-R BT.2020 OETF (sign-preserving).
#[inline]
pub fn linear_to_rec2020(v: f32) -> f32 {
    if !v.is_finite() {
        return 0.0;
    }
    let a = fabsf(v);
    let enc = if a < BT2020_BETA {
        4.5 * a
    } else {
        BT2020_ALPHA * powf(a, 0.45) - (BT2020_ALPHA - 1.0)
    };
    copysignf(enc, v)
}

// SMPTE ST.2084 (PQ) constants in f64 for exact EOTF/OETF roundtrip precision.
const PQ_M1: f64 = 2610.0 / 16384.0;
const PQ_M2: f64 = 2523.0 / 4096.0 * 128.0;
const PQ_C1: f64 = 3424.0 / 4096.0;
const PQ_C2: f64 = 2413.0 / 4096.0 * 32.0;
const PQ_C3: f64 = 2392.0 / 4096.0 * 32.0;

/// SMPTE ST.2084 PQ EOTF: maps `[0.0, 1.0]` PQ signal to normalized linear `[0.0, 1.0]` (`1.0` = 10,000 nits).
#[inline]
pub fn pq_eotf(e_prime: f32) -> f32 {
    if !e_prime.is_finite() || e_prime <= 0.0 {
        return 0.0;
    }
    let ep = (e_prime as f64).min(1.0);
    let p = libm::pow(ep, 1.0 / PQ_M2);
    let num = (p - PQ_C1).max(0.0);
    let den = (PQ_C2 - PQ_C3 * p).max(1e-15);
    libm::pow(num / den, 1.0 / PQ_M1) as f32
}

/// SMPTE ST.2084 PQ inverse EOTF (OETF): maps normalized linear `[0.0, 1.0]` (`1.0` = 10,000 nits) to `[0.0, 1.0]`.
#[inline]
pub fn pq_oetf(y: f32) -> f32 {
    if !y.is_finite() || y <= 0.0 {
        return 0.0;
    }
    let y_clamped = (y as f64).min(1.0);
    let ym = libm::pow(y_clamped, PQ_M1);
    let num = PQ_C1 + PQ_C2 * ym;
    let den = 1.0 + PQ_C3 * ym;
    libm::pow((num / den).max(0.0), PQ_M2) as f32
}

/// SMPTE ST.2084 PQ EOTF returning absolute luminance in cd/m^2 (nits, `[0.0, 10000.0]`).
#[inline]
pub fn pq_eotf_nits(e_prime: f32) -> f32 {
    pq_eotf(e_prime) * PQ_PEAK_NITS
}

/// SMPTE ST.2084 PQ inverse EOTF taking absolute luminance in cd/m^2 (nits, `[0.0, 10000.0]`).
#[inline]
pub fn pq_oetf_nits(nits: f32) -> f32 {
    pq_oetf(nits / PQ_PEAK_NITS)
}

// ARIB STD-B67 (HLG) constants.
const HLG_A: f32 = 0.178_832_77;
const HLG_B: f32 = 1.0 - 4.0 * HLG_A; // 0.28466892
const HLG_C: f32 = 0.559_910_73; // 0.5 - HLG_A * ln(4 * HLG_A)

/// ARIB STD-B67 HLG OETF: maps scene-linear `[0.0, 1.0]` to HLG signal `[0.0, 1.0]`.
#[inline]
pub fn hlg_oetf(e: f32) -> f32 {
    if !e.is_finite() || e <= 0.0 {
        return 0.0;
    }
    if e <= 1.0 / 12.0 {
        libm::sqrtf(3.0 * e)
    } else {
        HLG_A * logf((12.0 * e - HLG_B).max(1e-12)) + HLG_C
    }
}

/// ARIB STD-B67 HLG inverse OETF: maps HLG signal `[0.0, 1.0]` to scene-linear `[0.0, 1.0]`.
#[inline]
pub fn hlg_inverse_oetf(ep: f32) -> f32 {
    if !ep.is_finite() || ep <= 0.0 {
        return 0.0;
    }
    if ep <= 0.5 {
        (ep * ep) / 3.0
    } else {
        (expf((ep - HLG_C) / HLG_A) + HLG_B) / 12.0
    }
}

/// Alias for [`hlg_inverse_oetf`].
#[inline]
pub fn hlg_eotf(ep: f32) -> f32 {
    hlg_inverse_oetf(ep)
}

/// Computes the ITU-R BT.2100 HLG system gamma for a given display peak luminance (nits).
#[inline]
pub fn hlg_system_gamma(peak_nits: f32) -> f32 {
    let peak = if peak_nits.is_finite() && peak_nits > 1.0 {
        peak_nits
    } else {
        HLG_NOMINAL_PEAK_NITS
    };
    (1.2 + 0.42 * log10f(peak / HLG_NOMINAL_PEAK_NITS)).max(0.5)
}

/// Converts HLG signal RGB `[0.0, 1.0]` to display-linear RGB in nits using the BT.2100 OOTF.
pub fn hlg_to_linear_nits(rgb: [f32; 3], peak_nits: f32) -> [f32; 3] {
    let e = [
        hlg_inverse_oetf(rgb[0]),
        hlg_inverse_oetf(rgb[1]),
        hlg_inverse_oetf(rgb[2]),
    ];
    let ys = 0.2627 * e[0] + 0.6780 * e[1] + 0.0593 * e[2];
    if ys <= 0.0 || !ys.is_finite() {
        return [0.0, 0.0, 0.0];
    }
    let gamma = hlg_system_gamma(peak_nits);
    let scale = peak_nits * powf(ys, gamma - 1.0);
    [e[0] * scale, e[1] * scale, e[2] * scale]
}

/// Converts display-linear RGB in nits to HLG signal RGB `[0.0, 1.0]` using the inverse BT.2100 OOTF.
pub fn linear_nits_to_hlg(rgb_nits: [f32; 3], peak_nits: f32) -> [f32; 3] {
    let l = [
        if rgb_nits[0].is_finite() { rgb_nits[0].max(0.0) } else { 0.0 },
        if rgb_nits[1].is_finite() { rgb_nits[1].max(0.0) } else { 0.0 },
        if rgb_nits[2].is_finite() { rgb_nits[2].max(0.0) } else { 0.0 },
    ];
    let yd = 0.2627 * l[0] + 0.6780 * l[1] + 0.0593 * l[2];
    if yd <= 0.0 || peak_nits <= 0.0 {
        return [0.0, 0.0, 0.0];
    }
    let gamma = hlg_system_gamma(peak_nits);
    let inv_scale = (1.0 / peak_nits) * powf(yd / peak_nits, (1.0 - gamma) / gamma);
    [
        hlg_oetf(l[0] * inv_scale),
        hlg_oetf(l[1] * inv_scale),
        hlg_oetf(l[2] * inv_scale),
    ]
}

// ---------------------------------------------------------------------------
// 3x3 CIE D65 Gamut Matrices & Oklab
// ---------------------------------------------------------------------------

/// Multiplies a 3x3 row-major matrix by a 3-element column vector.
#[inline]
pub fn mul_mat3(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Linear Rec.709 / sRGB -> CIE XYZ (D65 `(0.3127, 0.3290)`).
pub const REC709_TO_XYZ: [[f32; 3]; 3] = [
    [0.412_390_8, 0.357_584_34, 0.180_480_79],
    [0.212_639_01, 0.715_168_7, 0.072_192_32],
    [0.019_330_82, 0.119_194_78, 0.950_532_14],
];

/// CIE XYZ (D65) -> Linear Rec.709 / sRGB.
pub const XYZ_TO_REC709: [[f32; 3]; 3] = [
    [3.240_97, -1.537_383_2, -0.498_610_76],
    [-0.969_243_65, 1.875_967_5, 0.041_555_06],
    [0.055_630_08, -0.203_976_96, 1.056_971_5],
];

/// Linear Rec.2020 -> CIE XYZ (D65 `(0.3127, 0.3290)`).
pub const REC2020_TO_XYZ: [[f32; 3]; 3] = [
    [0.636_958_06, 0.144_616_9, 0.168_880_98],
    [0.262_700_2, 0.677_998_07, 0.059_301_72],
    [0.0, 0.028_072_69, 1.060_985_1],
];

/// CIE XYZ (D65) -> Linear Rec.2020.
pub const XYZ_TO_REC2020: [[f32; 3]; 3] = [
    [1.716_651_2, -0.355_670_78, -0.253_366_29],
    [-0.666_684_33, 1.616_481_2, 0.015_768_55],
    [0.017_639_86, -0.042_770_61, 0.942_103_15],
];

/// Linear Rec.601 (SMPTE-C) -> CIE XYZ (D65).
pub const REC601_TO_XYZ: [[f32; 3]; 3] = [
    [0.393_520_9, 0.365_258_07, 0.191_676_95],
    [0.212_376_36, 0.701_059_9, 0.086_563_78],
    [0.018_739_09, 0.111_933_93, 0.958_384_75],
];

/// CIE XYZ (D65) -> Linear Rec.601 (SMPTE-C).
pub const XYZ_TO_REC601: [[f32; 3]; 3] = [
    [3.506_003_4, -1.739_790_7, -0.544_058_26],
    [-1.069_047_6, 1.977_778_9, 0.035_171_42],
    [0.056_306_59, -0.196_975_65, 1.049_952_3],
];

/// Linear Rec.709 -> Linear Rec.2020 (ITU-R BT.2087).
pub const REC709_TO_REC2020: [[f32; 3]; 3] = [
    [0.627_403_9, 0.329_283_03, 0.043_313_07],
    [0.069_097_29, 0.919_540_4, 0.011_362_32],
    [0.016_391_44, 0.088_013_31, 0.895_595_25],
];

/// Linear Rec.2020 -> Linear Rec.709 (ITU-R BT.2087).
pub const REC2020_TO_REC709: [[f32; 3]; 3] = [
    [1.660_491, -0.587_641_1, -0.072_849_86],
    [-0.124_550_47, 1.132_899_9, -0.008_349_42],
    [-0.018_150_76, -0.100_578_9, 1.118_729_7],
];

/// Linear Rec.601 (SMPTE-C) -> Linear Rec.709.
pub const REC601_TO_REC709: [[f32; 3]; 3] = [
    [0.939_542_06, 0.050_181_36, 0.010_276_58],
    [0.017_772_22, 0.965_792_84, 0.016_434_91],
    [-0.001_621_6, -0.004_369_75, 1.005_991_3],
];

/// Linear Rec.709 -> Linear Rec.601 (SMPTE-C).
pub const REC709_TO_REC601: [[f32; 3]; 3] = [
    [1.065_379, -0.055_400_87, -0.009_978_16],
    [-0.019_632_55, 1.036_363_1, -0.016_730_54],
    [0.001_632_05, 0.004_412_37, 0.993_955_6],
];

/// Linear Rec.601 (SMPTE-C) -> Linear Rec.2020.
pub const REC601_TO_REC2020: [[f32; 3]; 3] = [
    [0.595_254_2, 0.349_313_9, 0.055_431_87],
    [0.081_243_66, 0.891_503_3, 0.027_253_04],
    [0.015_512_34, 0.081_911_64, 0.902_576],
];

/// Linear Rec.2020 -> Linear Rec.601 (SMPTE-C).
pub const REC2020_TO_REC601: [[f32; 3]; 3] = [
    [1.776_133_7, -0.687_820_6, -0.088_313_02],
    [-0.161_375_52, 1.187_315_3, -0.025_939_76],
    [-0.015_880_61, -0.095_931_24, 1.111_811_8],
];

/// Returns the 3x3 linear conversion matrix between two [`ColorPrimaries`].
#[inline]
pub const fn primaries_matrix(from: ColorPrimaries, to: ColorPrimaries) -> [[f32; 3]; 3] {
    match (from, to) {
        (ColorPrimaries::Rec709, ColorPrimaries::Rec709)
        | (ColorPrimaries::Rec2020, ColorPrimaries::Rec2020)
        | (ColorPrimaries::Rec601, ColorPrimaries::Rec601) => {
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        }
        (ColorPrimaries::Rec709, ColorPrimaries::Rec2020) => REC709_TO_REC2020,
        (ColorPrimaries::Rec2020, ColorPrimaries::Rec709) => REC2020_TO_REC709,
        (ColorPrimaries::Rec601, ColorPrimaries::Rec709) => REC601_TO_REC709,
        (ColorPrimaries::Rec709, ColorPrimaries::Rec601) => REC709_TO_REC601,
        (ColorPrimaries::Rec601, ColorPrimaries::Rec2020) => REC601_TO_REC2020,
        (ColorPrimaries::Rec2020, ColorPrimaries::Rec601) => REC2020_TO_REC601,
    }
}

/// Converts linear RGB between two [`ColorPrimaries`] without gamut clipping.
#[inline]
pub fn convert_primaries(rgb: [f32; 3], from: ColorPrimaries, to: ColorPrimaries) -> [f32; 3] {
    if from == to {
        return rgb;
    }
    let m = primaries_matrix(from, to);
    mul_mat3(&m, rgb)
}

/// Converts linear Rec.709 RGB to CIE XYZ (D65).
#[inline]
pub fn linear_rec709_to_xyz(rgb: [f32; 3]) -> [f32; 3] {
    mul_mat3(&REC709_TO_XYZ, rgb)
}

/// Converts CIE XYZ (D65) to linear Rec.709 RGB.
#[inline]
pub fn xyz_to_linear_rec709(xyz: [f32; 3]) -> [f32; 3] {
    mul_mat3(&XYZ_TO_REC709, xyz)
}

/// Converts linear Rec.2020 RGB to CIE XYZ (D65).
#[inline]
pub fn linear_rec2020_to_xyz(rgb: [f32; 3]) -> [f32; 3] {
    mul_mat3(&REC2020_TO_XYZ, rgb)
}

/// Converts CIE XYZ (D65) to linear Rec.2020 RGB.
#[inline]
pub fn xyz_to_linear_rec2020(xyz: [f32; 3]) -> [f32; 3] {
    mul_mat3(&XYZ_TO_REC2020, xyz)
}

/// Converts linear Rec.709 RGB to linear Rec.2020 RGB.
#[inline]
pub fn linear_rec709_to_rec2020(rgb: [f32; 3]) -> [f32; 3] {
    mul_mat3(&REC709_TO_REC2020, rgb)
}

/// Converts linear Rec.2020 RGB to linear Rec.709 RGB (unclamped).
#[inline]
pub fn linear_rec2020_to_rec709(rgb: [f32; 3]) -> [f32; 3] {
    mul_mat3(&REC2020_TO_REC709, rgb)
}

// Oklab matrices (Bjorn Ottosson 2020).
const OKLAB_M1: [[f32; 3]; 3] = [
    [0.412_221_46, 0.536_332_55, 0.051_445_99],
    [0.211_903_5, 0.680_699_5, 0.107_396_96],
    [0.088_302_46, 0.281_718_85, 0.629_978_7],
];

const OKLAB_M2: [[f32; 3]; 3] = [
    [0.210_454_26, 0.793_617_8, -0.004_072_05],
    [1.977_998_5, -2.428_592_2, 0.450_593_7],
    [0.025_904_04, 0.782_771_77, -0.808_675_77],
];

const OKLAB_M1_INV: [[f32; 3]; 3] = [
    [4.076_741_7, -3.307_711_6, 0.230_969_94],
    [-1.268_438, 2.609_757_4, -0.341_319_4],
    [-0.004_196_09, -0.703_418_6, 1.707_614_7],
];

const OKLAB_M2_INV: [[f32; 3]; 3] = [
    [1.0, 0.396_337_78, 0.215_803_76],
    [1.0, -0.105_561_34, -0.063_854_17],
    [1.0, -0.089_484_18, -1.291_485_5],
];

/// Converts linear Rec.709 RGB to perceptual Oklab `[L, a, b]`.
#[inline]
pub fn linear_rec709_to_oklab(rgb: [f32; 3]) -> [f32; 3] {
    let lms = mul_mat3(&OKLAB_M1, rgb);
    let lms_cbrt = [cbrtf(lms[0]), cbrtf(lms[1]), cbrtf(lms[2])];
    mul_mat3(&OKLAB_M2, lms_cbrt)
}

/// Converts perceptual Oklab `[L, a, b]` to linear Rec.709 RGB.
#[inline]
pub fn oklab_to_linear_rec709(lab: [f32; 3]) -> [f32; 3] {
    let lms_cbrt = mul_mat3(&OKLAB_M2_INV, lab);
    let lms = [
        lms_cbrt[0] * lms_cbrt[0] * lms_cbrt[0],
        lms_cbrt[1] * lms_cbrt[1] * lms_cbrt[1],
        lms_cbrt[2] * lms_cbrt[2] * lms_cbrt[2],
    ];
    mul_mat3(&OKLAB_M1_INV, lms)
}

/// Converts linear Rec.2020 RGB to perceptual Oklab `[L, a, b]` without gamut clipping.
#[inline]
pub fn linear_rec2020_to_oklab(rgb: [f32; 3]) -> [f32; 3] {
    linear_rec709_to_oklab(linear_rec2020_to_rec709(rgb))
}

/// Converts perceptual Oklab `[L, a, b]` to linear Rec.2020 RGB.
#[inline]
pub fn oklab_to_linear_rec2020(lab: [f32; 3]) -> [f32; 3] {
    linear_rec709_to_rec2020(oklab_to_linear_rec709(lab))
}

/// Converts a 3-channel color triplet between any two [`ColorSpace`]s without gamut clamping.
///
/// Transformations between spaces sharing Rec.2020 primaries stay directly in [`ColorSpace::LinearRec2020`],
/// avoiding BT.709 gamut compression or clamping.
pub fn convert_rgb(rgb: [f32; 3], from: ColorSpace, to: ColorSpace) -> [f32; 3] {
    if from == to {
        return rgb;
    }

    // Fast path: keep Rec.2020-family conversions directly in LinearRec2020.
    let from_2020 = from.primaries() == Some(ColorPrimaries::Rec2020);
    let to_2020 = to.primaries() == Some(ColorPrimaries::Rec2020);
    if from_2020 && to_2020 {
        let lin2020 = to_linear_rec2020_direct(rgb, from);
        return from_linear_rec2020_direct(lin2020, to);
    }

    // Fast path: keep Rec.709-family conversions directly in LinearRec709.
    let from_709 = from.primaries() == Some(ColorPrimaries::Rec709);
    let to_709 = to.primaries() == Some(ColorPrimaries::Rec709);
    if from_709 && to_709 {
        let lin709 = [
            from.to_linear_scalar(rgb[0]),
            from.to_linear_scalar(rgb[1]),
            from.to_linear_scalar(rgb[2]),
        ];
        return [
            to.from_linear_scalar(lin709[0]),
            to.from_linear_scalar(lin709[1]),
            to.from_linear_scalar(lin709[2]),
        ];
    }

    // General path via LinearRec709 or LinearRec2020.
    if to == ColorSpace::Oklab {
        if from_2020 {
            return linear_rec2020_to_oklab(to_linear_rec2020_direct(rgb, from));
        }
        let lin709 = to_linear_rec709(rgb, from);
        return linear_rec709_to_oklab(lin709);
    }
    if from == ColorSpace::Oklab {
        if to_2020 {
            return from_linear_rec2020_direct(oklab_to_linear_rec2020(rgb), to);
        }
        let lin709 = oklab_to_linear_rec709(rgb);
        return from_linear_rec709(lin709, to);
    }

    if to_2020 {
        let lin709 = to_linear_rec709(rgb, from);
        let lin2020 = linear_rec709_to_rec2020(lin709);
        return from_linear_rec2020_direct(lin2020, to);
    }

    let lin709 = to_linear_rec709(rgb, from);
    from_linear_rec709(lin709, to)
}

fn to_linear_rec2020_direct(rgb: [f32; 3], space: ColorSpace) -> [f32; 3] {
    match space {
        ColorSpace::LinearRec2020 => rgb,
        ColorSpace::Rec2020 => [
            rec2020_to_linear(rgb[0]),
            rec2020_to_linear(rgb[1]),
            rec2020_to_linear(rgb[2]),
        ],
        ColorSpace::Hdr10Pq => [
            pq_eotf_nits(rgb[0]) / REF_WHITE_NITS,
            pq_eotf_nits(rgb[1]) / REF_WHITE_NITS,
            pq_eotf_nits(rgb[2]) / REF_WHITE_NITS,
        ],
        ColorSpace::Hlg => {
            let nits = hlg_to_linear_nits(rgb, HLG_NOMINAL_PEAK_NITS);
            [
                nits[0] / REF_WHITE_NITS,
                nits[1] / REF_WHITE_NITS,
                nits[2] / REF_WHITE_NITS,
            ]
        }
        _ => convert_primaries(
            to_linear_rec709(rgb, space),
            ColorPrimaries::Rec709,
            ColorPrimaries::Rec2020,
        ),
    }
}

fn from_linear_rec2020_direct(lin: [f32; 3], space: ColorSpace) -> [f32; 3] {
    match space {
        ColorSpace::LinearRec2020 => lin,
        ColorSpace::Rec2020 => [
            linear_to_rec2020(lin[0]),
            linear_to_rec2020(lin[1]),
            linear_to_rec2020(lin[2]),
        ],
        ColorSpace::Hdr10Pq => [
            pq_oetf_nits(lin[0].max(0.0) * REF_WHITE_NITS),
            pq_oetf_nits(lin[1].max(0.0) * REF_WHITE_NITS),
            pq_oetf_nits(lin[2].max(0.0) * REF_WHITE_NITS),
        ],
        ColorSpace::Hlg => linear_nits_to_hlg(
            [
                lin[0].max(0.0) * REF_WHITE_NITS,
                lin[1].max(0.0) * REF_WHITE_NITS,
                lin[2].max(0.0) * REF_WHITE_NITS,
            ],
            HLG_NOMINAL_PEAK_NITS,
        ),
        _ => from_linear_rec709(linear_rec2020_to_rec709(lin), space),
    }
}

fn to_linear_rec709(rgb: [f32; 3], space: ColorSpace) -> [f32; 3] {
    match space {
        ColorSpace::Srgb => [
            srgb_to_linear(rgb[0]),
            srgb_to_linear(rgb[1]),
            srgb_to_linear(rgb[2]),
        ],
        ColorSpace::Rec709 => [
            rec709_to_linear(rgb[0]),
            rec709_to_linear(rgb[1]),
            rec709_to_linear(rgb[2]),
        ],
        ColorSpace::LinearRec709 => rgb,
        ColorSpace::Rec601 => {
            let lin601 = [
                rec601_to_linear(rgb[0]),
                rec601_to_linear(rgb[1]),
                rec601_to_linear(rgb[2]),
            ];
            mul_mat3(&REC601_TO_REC709, lin601)
        }
        ColorSpace::Rec2020 | ColorSpace::LinearRec2020 | ColorSpace::Hdr10Pq | ColorSpace::Hlg => {
            linear_rec2020_to_rec709(to_linear_rec2020_direct(rgb, space))
        }
        ColorSpace::Oklab => oklab_to_linear_rec709(rgb),
    }
}

fn from_linear_rec709(lin709: [f32; 3], space: ColorSpace) -> [f32; 3] {
    match space {
        ColorSpace::Srgb => [
            linear_to_srgb(lin709[0]),
            linear_to_srgb(lin709[1]),
            linear_to_srgb(lin709[2]),
        ],
        ColorSpace::Rec709 => [
            linear_to_rec709(lin709[0]),
            linear_to_rec709(lin709[1]),
            linear_to_rec709(lin709[2]),
        ],
        ColorSpace::LinearRec709 => lin709,
        ColorSpace::Rec601 => {
            let lin601 = mul_mat3(&REC709_TO_REC601, lin709);
            [
                linear_to_rec601(lin601[0]),
                linear_to_rec601(lin601[1]),
                linear_to_rec601(lin601[2]),
            ]
        }
        ColorSpace::Rec2020 | ColorSpace::LinearRec2020 | ColorSpace::Hdr10Pq | ColorSpace::Hlg => {
            from_linear_rec2020_direct(linear_rec709_to_rec2020(lin709), space)
        }
        ColorSpace::Oklab => linear_rec709_to_oklab(lin709),
    }
}

// ---------------------------------------------------------------------------
// HDR Tone Mapping & SDR-on-HDR Scaling
// ---------------------------------------------------------------------------

/// HDR tone mapping curve algorithm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ToneMapMode {
    /// ITU-R BT.2390 EETF Hermite spline compression in PQ perceptual space.
    Bt2390,
    /// Extended Reinhard luminance-mapped compression with configurable white point.
    Reinhard,
    /// John Hable (Uncharted 2) filmic S-curve normalized to target peak.
    HableFilmic,
    /// Hard clip to `[0.0, target_peak_nits / 100.0]`.
    Clip,
}

/// Configuration for HDR-to-SDR or HDR-to-HDR tone mapping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ToneMapConfig {
    pub mode: ToneMapMode,
    /// Mastering/source peak luminance in nits (e.g. `1000.0` or `4000.0`).
    pub source_peak_nits: f32,
    /// Target display peak luminance in nits (e.g. `100.0` for SDR, `400.0` for DisplayHDR 400).
    pub target_peak_nits: f32,
}

impl Default for ToneMapConfig {
    fn default() -> Self {
        Self {
            mode: ToneMapMode::Bt2390,
            source_peak_nits: 1_000.0,
            target_peak_nits: REF_WHITE_NITS,
        }
    }
}

/// Returns the linear multiplier for compositing SDR graphics (`[0.0, 1.0]`, where `1.0` = SDR white)
/// onto an HDR linear canvas referenced at `1.0 = 100 nits`.
///
/// For example, ITU-R BT.2408 recommends `paper_white_nits = 203.0`, returning `2.03`.
#[inline]
pub fn sdr_on_hdr_scale(paper_white_nits: f32) -> f32 {
    if !paper_white_nits.is_finite() || paper_white_nits <= 0.0 {
        return 0.0;
    }
    paper_white_nits / REF_WHITE_NITS
}

#[inline]
fn hable_partial(x: f32) -> f32 {
    const A: f32 = 0.15;
    const B: f32 = 0.50;
    const C: f32 = 0.10;
    const D: f32 = 0.20;
    const E: f32 = 0.02;
    const F: f32 = 0.30;
    ((x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F)) - E / F
}

fn bt2390_map_nits(nits: f32, source_peak_nits: f32, target_peak_nits: f32) -> f32 {
    if nits <= 0.0 || !nits.is_finite() {
        return 0.0;
    }
    if source_peak_nits <= target_peak_nits {
        return nits.min(target_peak_nits);
    }
    let lw = pq_oetf_nits(source_peak_nits).max(1e-6);
    let max_lum = (pq_oetf_nits(target_peak_nits) / lw).clamp(0.0, 1.0);
    let ks = (1.5 * max_lum - 0.5).clamp(0.0, 1.0);
    let e1 = (pq_oetf_nits(nits) / lw).clamp(0.0, 1.0);
    let e2 = if e1 < ks || ks >= 1.0 - 1e-6 {
        e1
    } else {
        let t = (e1 - ks) / (1.0 - ks);
        let t2 = t * t;
        let t3 = t2 * t;
        (2.0 * t3 - 3.0 * t2 + 1.0) * ks
            + (t3 - 2.0 * t2 + t) * (1.0 - ks)
            + (-2.0 * t3 + 3.0 * t2) * max_lum
    };
    pq_eotf_nits((e2 * lw).clamp(0.0, 1.0)).min(target_peak_nits)
}

/// Applies HDR tone mapping to a linear-light RGB triplet (`1.0` = 100 nits).
///
/// Preserves chromaticity ratios (`R:G:B`) by mapping the peak channel `max(R, G, B)`
/// so all output channels remain within `[0.0, target_peak_nits / 100.0]` without hue shift.
pub fn tone_map(
    rgb: [f32; 3],
    mode: ToneMapMode,
    source_peak_nits: f32,
    target_peak_nits: f32,
) -> [f32; 3] {
    let r = if rgb[0].is_finite() { rgb[0].max(0.0) } else { 0.0 };
    let g = if rgb[1].is_finite() { rgb[1].max(0.0) } else { 0.0 };
    let b = if rgb[2].is_finite() { rgb[2].max(0.0) } else { 0.0 };

    let target_nits = if target_peak_nits.is_finite() && target_peak_nits > 0.0 {
        target_peak_nits
    } else {
        REF_WHITE_NITS
    };
    let source_nits = if source_peak_nits.is_finite() && source_peak_nits > 0.0 {
        source_peak_nits
    } else {
        target_nits
    };
    let target_lin = target_nits / REF_WHITE_NITS;
    let source_lin = source_nits / REF_WHITE_NITS;

    let max_c = r.max(g).max(b);
    if max_c <= 0.0 {
        return [0.0, 0.0, 0.0];
    }

    let mapped_max = match mode {
        ToneMapMode::Clip => max_c.min(target_lin),
        ToneMapMode::Bt2390 => {
            bt2390_map_nits(max_c * REF_WHITE_NITS, source_nits, target_nits) / REF_WHITE_NITS
        }
        ToneMapMode::Reinhard => {
            let x = (max_c / target_lin).min(source_lin / target_lin);
            let w = (source_lin / target_lin).max(1.0);
            let y = x * (1.0 + x / (w * w)) / (1.0 + x);
            (y * target_lin).min(target_lin)
        }
        ToneMapMode::HableFilmic => {
            let x = (max_c / target_lin).min(source_lin / target_lin);
            let w = (source_lin / target_lin).max(1.0);
            let denom = hable_partial(2.0 * w).max(1e-6);
            let y = hable_partial(2.0 * x) / denom;
            (y * target_lin).min(target_lin)
        }
    };

    let scale = mapped_max / max_c;
    [r * scale, g * scale, b * scale]
}

/// Applies HDR tone mapping using a [`ToneMapConfig`].
#[inline]
pub fn tone_map_rgb(rgb: [f32; 3], cfg: ToneMapConfig) -> [f32; 3] {
    tone_map(rgb, cfg.mode, cfg.source_peak_nits, cfg.target_peak_nits)
}


// ---------------------------------------------------------------------------
// Precomputed Exact EOTF & sRGB Encode LUTs (no_std, .rodata, 0 ULP)
// ---------------------------------------------------------------------------

/// Exact 8-bit sRGB EOTF lookup (`srgb_to_linear(v as f32 / 255.0)`, 0 ULP).
#[inline]
pub fn srgb_to_linear_u8(v: u8) -> f32 {
    SRGB_TO_LINEAR_U8[v as usize]
}

/// Exact 8-bit ITU-R BT.709 inverse OETF lookup (`rec709_to_linear(v as f32 / 255.0)`, 0 ULP).
#[inline]
pub fn rec709_to_linear_u8(v: u8) -> f32 {
    REC709_TO_LINEAR_U8[v as usize]
}

/// Exact 8-bit ITU-R BT.601 inverse OETF lookup (`rec601_to_linear(v as f32 / 255.0)`, 0 ULP).
#[inline]
pub fn rec601_to_linear_u8(v: u8) -> f32 {
    REC709_TO_LINEAR_U8[v as usize]
}

/// Exact 8-bit ITU-R BT.2020 inverse OETF lookup (`rec2020_to_linear(v as f32 / 255.0)`, 0 ULP).
#[inline]
pub fn rec2020_to_linear_u8(v: u8) -> f32 {
    REC2020_TO_LINEAR_U8[v as usize]
}

/// Exact 10-bit sRGB EOTF lookup (`srgb_to_linear(v.min(1023) as f32 / 1023.0)`, 0 ULP).
#[inline]
pub fn srgb_to_linear_u10(v: u16) -> f32 {
    SRGB_TO_LINEAR_U10[v.min(1023) as usize]
}

/// Exact 10-bit ITU-R BT.709 inverse OETF lookup (`rec709_to_linear(v.min(1023) as f32 / 1023.0)`, 0 ULP).
#[inline]
pub fn rec709_to_linear_u10(v: u16) -> f32 {
    REC709_TO_LINEAR_U10[v.min(1023) as usize]
}

/// Exact 10-bit ITU-R BT.601 inverse OETF lookup (`rec601_to_linear(v.min(1023) as f32 / 1023.0)`, 0 ULP).
#[inline]
pub fn rec601_to_linear_u10(v: u16) -> f32 {
    REC709_TO_LINEAR_U10[v.min(1023) as usize]
}

/// Exact 10-bit ITU-R BT.2020 inverse OETF lookup (`rec2020_to_linear(v.min(1023) as f32 / 1023.0)`, 0 ULP).
#[inline]
pub fn rec2020_to_linear_u10(v: u16) -> f32 {
    REC2020_TO_LINEAR_U10[v.min(1023) as usize]
}

/// Exact 10-bit SMPTE ST.2084 PQ EOTF lookup (`pq_eotf(v.min(1023) as f32 / 1023.0)`, 0 ULP).
#[inline]
pub fn pq_eotf_u10(v: u16) -> f32 {
    PQ_EOTF_U10[v.min(1023) as usize]
}

/// Exact 10-bit ARIB STD-B67 HLG inverse OETF lookup (`hlg_inverse_oetf(v.min(1023) as f32 / 1023.0)`, 0 ULP).
#[inline]
pub fn hlg_eotf_u10(v: u16) -> f32 {
    HLG_EOTF_U10[v.min(1023) as usize]
}

/// Exact branchless O(1) linear-to-sRGB 8-bit encoder matching
/// `libm::roundf(linear_to_srgb(v.clamp(0.0, 1.0)) * 255.0) as u8` bit-for-bit
/// across all `f32` inputs (including `NaN`, `-0.0`, negative values, and `>= 1.0` / `+inf`).
#[inline]
pub fn linear_to_srgb_u8(v: f32) -> u8 {
    if !(v > 0.0) {
        return 0;
    }
    let bits = v.to_bits();
    if bits < SRGB_U8_T0 {
        return 0;
    }
    if bits >= SRGB_U8_T254 {
        return 255;
    }
    let bucket = ((bits - SRGB_U8_T0) >> SRGB_U8_SHIFT) as usize;
    let k = SRGB_U8_HINT[bucket] as usize;
    (k + usize::from(bits >= SRGB_U8_THRESHOLDS[k])) as u8
}

#[inline]
fn lerp_lut_1024(lut: &[f32; 1024], v: f32) -> f32 {
    if !(v > 0.0) {
        return 0.0;
    }
    if v >= 1.0 {
        return lut[1023];
    }
    let pos = v * 1023.0;
    let idx = pos as usize;
    if idx >= 1023 {
        return lut[1023];
    }
    let frac = pos - idx as f32;
    let lo = lut[idx];
    lo + frac * (lut[idx + 1] - lo)
}

#[inline]
pub(crate) fn srgb_to_linear_lut(v: f32) -> f32 {
    lerp_lut_1024(&SRGB_TO_LINEAR_U10, v)
}

#[inline]
pub(crate) fn rec709_to_linear_lut(v: f32) -> f32 {
    lerp_lut_1024(&REC709_TO_LINEAR_U10, v)
}

#[inline]
pub(crate) fn rec2020_to_linear_lut(v: f32) -> f32 {
    lerp_lut_1024(&REC2020_TO_LINEAR_U10, v)
}

#[inline]
pub(crate) fn pq_eotf_linear_lut(v: f32) -> f32 {
    lerp_lut_1024(&PQ_EOTF_U10, v) * (PQ_PEAK_NITS / REF_WHITE_NITS)
}

#[inline]
pub(crate) fn hlg_inverse_oetf_lut(v: f32) -> f32 {
    lerp_lut_1024(&HLG_EOTF_U10, v)
}

const SRGB_TO_LINEAR_U8: [f32; 256] = [
    0.0_f32, 0.000303527_f32, 0.000607054_f32, 0.000910581_f32, 0.001214108_f32, 0.001517635_f32, 0.001821162_f32, 0.0021246888_f32,
    0.002428216_f32, 0.002731743_f32, 0.00303527_f32, 0.0033465356_f32, 0.003676507_f32, 0.004024717_f32, 0.004391442_f32, 0.0047769533_f32,
    0.005181517_f32, 0.005605391_f32, 0.0060488326_f32, 0.006512091_f32, 0.00699541_f32, 0.0074990317_f32, 0.008023192_f32, 0.008568125_f32,
    0.009134057_f32, 0.009721218_f32, 0.010329823_f32, 0.010960094_f32, 0.011612244_f32, 0.012286487_f32, 0.012983031_f32, 0.013702081_f32,
    0.014443844_f32, 0.015208514_f32, 0.015996292_f32, 0.016807374_f32, 0.017641952_f32, 0.018500218_f32, 0.019382361_f32, 0.020288564_f32,
    0.02121901_f32, 0.022173883_f32, 0.023153365_f32, 0.02415763_f32, 0.025186857_f32, 0.026241222_f32, 0.027320892_f32, 0.028426038_f32,
    0.029556833_f32, 0.03071344_f32, 0.03189603_f32, 0.033104762_f32, 0.034339808_f32, 0.035601314_f32, 0.036889445_f32, 0.038204364_f32,
    0.039546236_f32, 0.0409152_f32, 0.04231141_f32, 0.043735027_f32, 0.045186203_f32, 0.046665084_f32, 0.048171822_f32, 0.049706563_f32,
    0.051269464_f32, 0.052860655_f32, 0.054480284_f32, 0.056128494_f32, 0.057805434_f32, 0.05951124_f32, 0.06124607_f32, 0.06301004_f32,
    0.06480328_f32, 0.06662595_f32, 0.06847818_f32, 0.07036011_f32, 0.07227186_f32, 0.07421358_f32, 0.07618539_f32, 0.07818743_f32,
    0.08021983_f32, 0.082282715_f32, 0.084376216_f32, 0.086500466_f32, 0.088655606_f32, 0.090841725_f32, 0.09305898_f32, 0.095307484_f32,
    0.09758736_f32, 0.09989874_f32, 0.10224175_f32, 0.10461649_f32, 0.10702311_f32, 0.10946172_f32, 0.111932434_f32, 0.11443538_f32,
    0.11697067_f32, 0.119538434_f32, 0.1221388_f32, 0.12477184_f32, 0.1274377_f32, 0.13013649_f32, 0.13286833_f32, 0.13563335_f32,
    0.13843162_f32, 0.1412633_f32, 0.14412849_f32, 0.14702728_f32, 0.1499598_f32, 0.15292616_f32, 0.15592647_f32, 0.15896086_f32,
    0.1620294_f32, 0.16513222_f32, 0.1682694_f32, 0.1714411_f32, 0.17464739_f32, 0.17788841_f32, 0.18116423_f32, 0.18447497_f32,
    0.18782076_f32, 0.19120166_f32, 0.19461781_f32, 0.1980693_f32, 0.20155624_f32, 0.20507872_f32, 0.20863685_f32, 0.21223073_f32,
    0.21586053_f32, 0.21952623_f32, 0.22322798_f32, 0.22696589_f32, 0.23074007_f32, 0.23455065_f32, 0.23839766_f32, 0.2422812_f32,
    0.2462014_f32, 0.25015837_f32, 0.25415218_f32, 0.2581829_f32, 0.26225072_f32, 0.26635566_f32, 0.27049786_f32, 0.27467737_f32,
    0.27889434_f32, 0.2831488_f32, 0.2874409_f32, 0.2917707_f32, 0.29613832_f32, 0.30054384_f32, 0.30498737_f32, 0.30946898_f32,
    0.31398875_f32, 0.31854683_f32, 0.32314324_f32, 0.32777813_f32, 0.33245158_f32, 0.33716366_f32, 0.34191445_f32, 0.34670407_f32,
    0.3515327_f32, 0.35640025_f32, 0.36130688_f32, 0.3662527_f32, 0.37123775_f32, 0.37626222_f32, 0.3813261_f32, 0.38642952_f32,
    0.39157256_f32, 0.3967553_f32, 0.40197787_f32, 0.40724027_f32, 0.4125427_f32, 0.41788515_f32, 0.42326772_f32, 0.42869055_f32,
    0.4341537_f32, 0.43965724_f32, 0.44520125_f32, 0.45078585_f32, 0.45641106_f32, 0.46207705_f32, 0.46778384_f32, 0.47353154_f32,
    0.47932023_f32, 0.48514998_f32, 0.4910209_f32, 0.49693304_f32, 0.5028866_f32, 0.50888145_f32, 0.5149178_f32, 0.5209957_f32,
    0.5271152_f32, 0.5332765_f32, 0.5394796_f32, 0.5457246_f32, 0.5520115_f32, 0.5583405_f32, 0.56471163_f32, 0.5711249_f32,
    0.5775805_f32, 0.5840785_f32, 0.5906189_f32, 0.5972019_f32, 0.6038274_f32, 0.6104956_f32, 0.61720663_f32, 0.6239605_f32,
    0.6307572_f32, 0.63759696_f32, 0.64447975_f32, 0.6514057_f32, 0.6583749_f32, 0.66538733_f32, 0.6724432_f32, 0.67954254_f32,
    0.68668544_f32, 0.6938719_f32, 0.701102_f32, 0.70837593_f32, 0.71569365_f32, 0.72305524_f32, 0.7304609_f32, 0.7379105_f32,
    0.74540436_f32, 0.7529423_f32, 0.76052463_f32, 0.7681513_f32, 0.77582234_f32, 0.78353786_f32, 0.79129803_f32, 0.79910284_f32,
    0.80695236_f32, 0.81484663_f32, 0.82278585_f32, 0.83076996_f32, 0.8387991_f32, 0.8468733_f32, 0.8549927_f32, 0.8631573_f32,
    0.8713672_f32, 0.87962234_f32, 0.8879232_f32, 0.89626944_f32, 0.90466136_f32, 0.9130987_f32, 0.92158204_f32, 0.9301109_f32,
    0.9386859_f32, 0.9473066_f32, 0.9559735_f32, 0.9646863_f32, 0.9734454_f32, 0.9822506_f32, 0.9911022_f32, 1.0_f32,
];

const REC709_TO_LINEAR_U8: [f32; 256] = [
    0.0_f32, 0.0008714597_f32, 0.0017429194_f32, 0.0026143792_f32, 0.0034858389_f32, 0.004357299_f32, 0.0052287583_f32, 0.006100218_f32,
    0.0069716778_f32, 0.007843138_f32, 0.008714598_f32, 0.009586057_f32, 0.010457517_f32, 0.011328977_f32, 0.012200436_f32, 0.013071896_f32,
    0.0139433555_f32, 0.0148148155_f32, 0.015686275_f32, 0.016557734_f32, 0.017429195_f32, 0.018246133_f32, 0.019134523_f32, 0.020046197_f32,
    0.020981263_f32, 0.021939827_f32, 0.022921994_f32, 0.023927871_f32, 0.024957556_f32, 0.02601115_f32, 0.027088756_f32, 0.028190466_f32,
    0.02931638_f32, 0.030466592_f32, 0.031641196_f32, 0.032840285_f32, 0.034063946_f32, 0.035312276_f32, 0.03658536_f32, 0.037883285_f32,
    0.03920614_f32, 0.04055401_f32, 0.04192698_f32, 0.04332513_f32, 0.04474855_f32, 0.046197314_f32, 0.0476715_f32, 0.04917121_f32,
    0.050696492_f32, 0.052247457_f32, 0.05382415_f32, 0.055426676_f32, 0.057055086_f32, 0.05870948_f32, 0.060389906_f32, 0.062096465_f32,
    0.0638292_f32, 0.06558821_f32, 0.06737355_f32, 0.06918531_f32, 0.071023524_f32, 0.07288831_f32, 0.07477969_f32, 0.07669777_f32,
    0.0786426_f32, 0.08061425_f32, 0.08261276_f32, 0.084638245_f32, 0.086690724_f32, 0.088770285_f32, 0.09087701_f32, 0.09301093_f32,
    0.09517214_f32, 0.097360656_f32, 0.09957659_f32, 0.10181998_f32, 0.10409089_f32, 0.106389366_f32, 0.108715504_f32, 0.11106932_f32,
    0.11345092_f32, 0.11586032_f32, 0.118297614_f32, 0.120762825_f32, 0.12325605_f32, 0.1257773_f32, 0.12832668_f32, 0.13090421_f32,
    0.13350998_f32, 0.136144_f32, 0.13880637_f32, 0.1414971_f32, 0.14421631_f32, 0.14696398_f32, 0.14974023_f32, 0.15254505_f32,
    0.15537855_f32, 0.15824074_f32, 0.16113171_f32, 0.16405146_f32, 0.16700011_f32, 0.16997765_f32, 0.17298418_f32, 0.1760197_f32,
    0.17908432_f32, 0.18217802_f32, 0.18530092_f32, 0.18845302_f32, 0.19163437_f32, 0.19484508_f32, 0.19808513_f32, 0.20135461_f32,
    0.20465353_f32, 0.20798197_f32, 0.21133995_f32, 0.21472758_f32, 0.21814482_f32, 0.22159176_f32, 0.2250685_f32, 0.22857496_f32,
    0.23211128_f32, 0.23567748_f32, 0.23927367_f32, 0.24289976_f32, 0.24655588_f32, 0.25024205_f32, 0.2539584_f32, 0.25770485_f32,
    0.2614815_f32, 0.26528838_f32, 0.2691256_f32, 0.27299312_f32, 0.276891_f32, 0.28081927_f32, 0.2847781_f32, 0.28876734_f32,
    0.2927871_f32, 0.29683748_f32, 0.30091855_f32, 0.30503023_f32, 0.3091726_f32, 0.31334573_f32, 0.31754974_f32, 0.3217845_f32,
    0.32605013_f32, 0.3303467_f32, 0.3346742_f32, 0.33903277_f32, 0.34342232_f32, 0.34784296_f32, 0.35229468_f32, 0.35677767_f32,
    0.36129177_f32, 0.3658371_f32, 0.3704137_f32, 0.37502167_f32, 0.37966093_f32, 0.38433158_f32, 0.38903368_f32, 0.39376733_f32,
    0.3985324_f32, 0.40332898_f32, 0.40815717_f32, 0.41301703_f32, 0.41790852_f32, 0.42283165_f32, 0.42778653_f32, 0.4327733_f32,
    0.43779173_f32, 0.44284204_f32, 0.4479242_f32, 0.45303836_f32, 0.45818442_f32, 0.46336243_f32, 0.46857247_f32, 0.47381467_f32,
    0.47908887_f32, 0.48439518_f32, 0.48973367_f32, 0.49510446_f32, 0.5005074_f32, 0.5059426_f32, 0.51141006_f32, 0.51690996_f32,
    0.5224422_f32, 0.52800685_f32, 0.5336039_f32, 0.53923345_f32, 0.54489565_f32, 0.5505902_f32, 0.5563174_f32, 0.5620772_f32,
    0.5678697_f32, 0.5736949_f32, 0.5795527_f32, 0.58544326_f32, 0.59136677_f32, 0.59732294_f32, 0.60331196_f32, 0.6093338_f32,
    0.61538875_f32, 0.62147653_f32, 0.6275972_f32, 0.633751_f32, 0.6399379_f32, 0.64615774_f32, 0.6524107_f32, 0.6586968_f32,
    0.6650162_f32, 0.6713686_f32, 0.6777543_f32, 0.6841732_f32, 0.6906256_f32, 0.6971112_f32, 0.70363015_f32, 0.7101824_f32,
    0.7167683_f32, 0.72338754_f32, 0.7300402_f32, 0.7367264_f32, 0.7434461_f32, 0.75019956_f32, 0.75698644_f32, 0.763807_f32,
    0.7706612_f32, 0.7775492_f32, 0.7844708_f32, 0.7914262_f32, 0.79841536_f32, 0.8054384_f32, 0.81249535_f32, 0.8195859_f32,
    0.82671064_f32, 0.83386916_f32, 0.8410618_f32, 0.84828806_f32, 0.8555487_f32, 0.8628432_f32, 0.87017196_f32, 0.87753457_f32,
    0.8849315_f32, 0.89236253_f32, 0.89982784_f32, 0.9073272_f32, 0.91486096_f32, 0.9224289_f32, 0.9300313_f32, 0.9376677_f32,
    0.9453388_f32, 0.9530441_f32, 0.960784_f32, 0.9685581_f32, 0.9763669_f32, 0.9842101_f32, 0.9920879_f32, 1.0_f32,
];

const REC2020_TO_LINEAR_U8: [f32; 256] = [
    0.0_f32, 0.0008714597_f32, 0.0017429194_f32, 0.0026143792_f32, 0.0034858389_f32, 0.004357299_f32, 0.0052287583_f32, 0.006100218_f32,
    0.0069716778_f32, 0.007843138_f32, 0.008714598_f32, 0.009586057_f32, 0.010457517_f32, 0.011328977_f32, 0.012200436_f32, 0.013071896_f32,
    0.0139433555_f32, 0.0148148155_f32, 0.015686275_f32, 0.016557734_f32, 0.017429195_f32, 0.018301573_f32, 0.019191187_f32, 0.02010408_f32,
    0.021040358_f32, 0.022000128_f32, 0.022983499_f32, 0.023990568_f32, 0.025021438_f32, 0.026076216_f32, 0.027154993_f32, 0.02825787_f32,
    0.029384945_f32, 0.030536313_f32, 0.03171206_f32, 0.03291228_f32, 0.034137078_f32, 0.035386525_f32, 0.036660716_f32, 0.037959747_f32,
    0.039283693_f32, 0.04063265_f32, 0.042006698_f32, 0.04340592_f32, 0.044830397_f32, 0.04628021_f32, 0.047755443_f32, 0.04925619_f32,
    0.0507825_f32, 0.05233447_f32, 0.05391217_f32, 0.055515684_f32, 0.05714508_f32, 0.058800455_f32, 0.06048185_f32, 0.062189355_f32,
    0.06392304_f32, 0.06568298_f32, 0.06746925_f32, 0.06928192_f32, 0.071121044_f32, 0.07298671_f32, 0.074878976_f32, 0.07679792_f32,
    0.07874361_f32, 0.080716096_f32, 0.08271547_f32, 0.08474177_f32, 0.08679507_f32, 0.08887544_f32, 0.090982944_f32, 0.093117654_f32,
    0.09527961_f32, 0.09746891_f32, 0.09968559_f32, 0.1019297_f32, 0.10420133_f32, 0.10650052_f32, 0.108827345_f32, 0.11118187_f32,
    0.11356413_f32, 0.115974195_f32, 0.11841213_f32, 0.12087798_f32, 0.12337182_f32, 0.12589368_f32, 0.12844367_f32, 0.1310218_f32,
    0.13362813_f32, 0.13626271_f32, 0.13892561_f32, 0.1416169_f32, 0.14433663_f32, 0.14708482_f32, 0.14986154_f32, 0.15266685_f32,
    0.15550081_f32, 0.15836346_f32, 0.16125488_f32, 0.16417508_f32, 0.16712412_f32, 0.17010206_f32, 0.17310897_f32, 0.1761449_f32,
    0.17920983_f32, 0.18230395_f32, 0.18542713_f32, 0.18857959_f32, 0.19176123_f32, 0.19497225_f32, 0.19821253_f32, 0.20148231_f32,
    0.20478146_f32, 0.20811018_f32, 0.21146835_f32, 0.2148562_f32, 0.2182736_f32, 0.22172078_f32, 0.22519758_f32, 0.22870427_f32,
    0.23224074_f32, 0.23580712_f32, 0.2394033_f32, 0.24302956_f32, 0.24668571_f32, 0.25037202_f32, 0.2540883_f32, 0.25783488_f32,
    0.26161155_f32, 0.26541844_f32, 0.26925564_f32, 0.27312312_f32, 0.27702096_f32, 0.28094918_f32, 0.28490794_f32, 0.2888971_f32,
    0.2929168_f32, 0.2969671_f32, 0.30104798_f32, 0.3051595_f32, 0.30930173_f32, 0.3134747_f32, 0.31767845_f32, 0.321913_f32,
    0.32617843_f32, 0.33047476_f32, 0.33480203_f32, 0.33916038_f32, 0.34354964_f32, 0.34796998_f32, 0.3524214_f32, 0.35690397_f32,
    0.36141774_f32, 0.36596274_f32, 0.37053895_f32, 0.3751465_f32, 0.37978536_f32, 0.38445562_f32, 0.38915727_f32, 0.39389038_f32,
    0.39865506_f32, 0.40345117_f32, 0.40827888_f32, 0.41313815_f32, 0.4180291_f32, 0.4229517_f32, 0.42790604_f32, 0.4328921_f32,
    0.43790996_f32, 0.44295967_f32, 0.4480412_f32, 0.45315465_f32, 0.4583001_f32, 0.4634775_f32, 0.46868685_f32, 0.47392824_f32,
    0.4792017_f32, 0.4845073_f32, 0.48984504_f32, 0.49521497_f32, 0.5006171_f32, 0.5060515_f32, 0.5115182_f32, 0.5170172_f32,
    0.52254856_f32, 0.5281124_f32, 0.5337086_f32, 0.5393372_f32, 0.54499835_f32, 0.550692_f32, 0.55641824_f32, 0.56217706_f32,
    0.5679685_f32, 0.57379264_f32, 0.57964945_f32, 0.585539_f32, 0.5914613_f32, 0.5974164_f32, 0.6034044_f32, 0.60942525_f32,
    0.61547893_f32, 0.6215655_f32, 0.62768507_f32, 0.63383764_f32, 0.64002323_f32, 0.6462419_f32, 0.6524936_f32, 0.6587784_f32,
    0.66509646_f32, 0.67144763_f32, 0.67783207_f32, 0.6842498_f32, 0.6907007_f32, 0.6971849_f32, 0.7037025_f32, 0.7102535_f32,
    0.7168378_f32, 0.72345555_f32, 0.73010683_f32, 0.73679155_f32, 0.74350977_f32, 0.7502616_f32, 0.75704706_f32, 0.76386607_f32,
    0.7707188_f32, 0.7776051_f32, 0.78452516_f32, 0.79147893_f32, 0.7984665_f32, 0.8054878_f32, 0.8125431_f32, 0.819632_f32,
    0.8267548_f32, 0.8339117_f32, 0.8411026_f32, 0.84832716_f32, 0.85558593_f32, 0.8628788_f32, 0.8702057_f32, 0.87756646_f32,
    0.88496137_f32, 0.89239067_f32, 0.8998541_f32, 0.9073515_f32, 0.91488314_f32, 0.9224493_f32, 0.9300497_f32, 0.93768424_f32,
    0.9453532_f32, 0.95305663_f32, 0.9607945_f32, 0.96856654_f32, 0.976373_f32, 0.98421425_f32, 0.99209_f32, 1.0_f32,
];

const SRGB_TO_LINEAR_U10: [f32; 1024] = [
    0.0_f32, 7.565922e-5_f32, 0.00015131844_f32, 0.00022697766_f32, 0.00030263688_f32, 0.0003782961_f32, 0.00045395532_f32, 0.0005296145_f32,
    0.00060527376_f32, 0.00068093295_f32, 0.0007565922_f32, 0.0008322514_f32, 0.00090791064_f32, 0.0009835699_f32, 0.001059229_f32, 0.0011348883_f32,
    0.0012105475_f32, 0.0012862068_f32, 0.0013618659_f32, 0.0014375253_f32, 0.0015131844_f32, 0.0015888436_f32, 0.0016645028_f32, 0.0017401621_f32,
    0.0018158213_f32, 0.0018914805_f32, 0.0019671398_f32, 0.002042799_f32, 0.002118458_f32, 0.0021941173_f32, 0.0022697765_f32, 0.0023454358_f32,
    0.002421095_f32, 0.002496754_f32, 0.0025724135_f32, 0.0026480728_f32, 0.0027237318_f32, 0.002799391_f32, 0.0028750505_f32, 0.0029507095_f32,
    0.0030263688_f32, 0.0031020278_f32, 0.0031787017_f32, 0.003256891_f32, 0.0033361912_f32, 0.0034166067_f32, 0.003498142_f32, 0.0035808003_f32,
    0.003664587_f32, 0.0037495063_f32, 0.003835563_f32, 0.0039227614_f32, 0.0040111043_f32, 0.0041005975_f32, 0.004191244_f32, 0.004283049_f32,
    0.0043760175_f32, 0.004470152_f32, 0.004565457_f32, 0.004661937_f32, 0.0047595957_f32, 0.0048584384_f32, 0.0049584685_f32, 0.0050596884_f32,
    0.005162104_f32, 0.0052657183_f32, 0.005370537_f32, 0.005476562_f32, 0.0055837985_f32, 0.0056922496_f32, 0.0058019194_f32, 0.005912812_f32,
    0.006024932_f32, 0.006138282_f32, 0.006252866_f32, 0.006368688_f32, 0.006485752_f32, 0.0066040624_f32, 0.006723622_f32, 0.006844435_f32,
    0.0069665043_f32, 0.0070898337_f32, 0.007214428_f32, 0.00734029_f32, 0.007467426_f32, 0.0075958353_f32, 0.0077255233_f32, 0.007856494_f32,
    0.00798875_f32, 0.008122297_f32, 0.008257139_f32, 0.008393276_f32, 0.008530715_f32, 0.008669456_f32, 0.008809503_f32, 0.008950863_f32,
    0.009093536_f32, 0.009237528_f32, 0.00938284_f32, 0.009529478_f32, 0.009677444_f32, 0.009826743_f32, 0.009977375_f32, 0.010129346_f32,
    0.010282658_f32, 0.010437316_f32, 0.010593322_f32, 0.01075068_f32, 0.010909393_f32, 0.0110694645_f32, 0.011230897_f32, 0.011393699_f32,
    0.011557866_f32, 0.011723404_f32, 0.011890316_f32, 0.012058608_f32, 0.012228283_f32, 0.01239934_f32, 0.012571786_f32, 0.012745621_f32,
    0.012920851_f32, 0.013097478_f32, 0.013275509_f32, 0.01345494_f32, 0.013635782_f32, 0.013818029_f32, 0.014001691_f32, 0.014186768_f32,
    0.014373265_f32, 0.014561184_f32, 0.014750528_f32, 0.014941301_f32, 0.0151335085_f32, 0.015327148_f32, 0.015522225_f32, 0.015718741_f32,
    0.015916703_f32, 0.01611611_f32, 0.016316969_f32, 0.01651928_f32, 0.016723046_f32, 0.01692827_f32, 0.017134957_f32, 0.017343111_f32,
    0.01755273_f32, 0.01776382_f32, 0.017976383_f32, 0.018190421_f32, 0.01840594_f32, 0.01862294_f32, 0.018841427_f32, 0.0190614_f32,
    0.019282872_f32, 0.019505829_f32, 0.019730289_f32, 0.019956242_f32, 0.0201837_f32, 0.020412661_f32, 0.020643132_f32, 0.020875111_f32,
    0.021108607_f32, 0.021343617_f32, 0.021580147_f32, 0.021818198_f32, 0.02205778_f32, 0.022298884_f32, 0.02254152_f32, 0.022785686_f32,
    0.023031391_f32, 0.023278633_f32, 0.023527417_f32, 0.023777746_f32, 0.02402962_f32, 0.024283044_f32, 0.024538025_f32, 0.024794556_f32,
    0.025052646_f32, 0.025312295_f32, 0.025573507_f32, 0.025836287_f32, 0.026100634_f32, 0.02636655_f32, 0.026634043_f32, 0.02690311_f32,
    0.027173765_f32, 0.027445994_f32, 0.02771981_f32, 0.027995212_f32, 0.0282722_f32, 0.028550781_f32, 0.028830959_f32, 0.02911273_f32,
    0.029396104_f32, 0.029681081_f32, 0.02996766_f32, 0.030255849_f32, 0.030545652_f32, 0.030837065_f32, 0.03113009_f32, 0.031424735_f32,
    0.031721_f32, 0.03201889_f32, 0.032318402_f32, 0.032619543_f32, 0.032922316_f32, 0.03322672_f32, 0.033532765_f32, 0.033840444_f32,
    0.034149766_f32, 0.034460727_f32, 0.034773335_f32, 0.03508759_f32, 0.035403498_f32, 0.035721056_f32, 0.036040276_f32, 0.036361147_f32,
    0.03668369_f32, 0.037007887_f32, 0.037333746_f32, 0.037661277_f32, 0.037990473_f32, 0.038321346_f32, 0.03865389_f32, 0.038988113_f32,
    0.039324015_f32, 0.0396616_f32, 0.04000087_f32, 0.040341824_f32, 0.040684473_f32, 0.04102881_f32, 0.04137484_f32, 0.04172257_f32,
    0.042071994_f32, 0.042423137_f32, 0.042775966_f32, 0.043130502_f32, 0.043486748_f32, 0.043844704_f32, 0.044204373_f32, 0.04456576_f32,
    0.04492886_f32, 0.04529368_f32, 0.045660228_f32, 0.046028495_f32, 0.04639849_f32, 0.046770215_f32, 0.047143668_f32, 0.047518857_f32,
    0.047895797_f32, 0.04827446_f32, 0.048654865_f32, 0.049037013_f32, 0.049420904_f32, 0.049806543_f32, 0.050193947_f32, 0.050583087_f32,
    0.050973985_f32, 0.05136664_f32, 0.051761046_f32, 0.05215722_f32, 0.052555155_f32, 0.052954856_f32, 0.053356323_f32, 0.053759564_f32,
    0.054164574_f32, 0.054571357_f32, 0.05497992_f32, 0.05539026_f32, 0.05580238_f32, 0.056216285_f32, 0.056631975_f32, 0.05704945_f32,
    0.05746873_f32, 0.05788979_f32, 0.058312643_f32, 0.058737293_f32, 0.059163753_f32, 0.059592_f32, 0.060022052_f32, 0.060453907_f32,
    0.06088757_f32, 0.061323043_f32, 0.06176033_f32, 0.062199425_f32, 0.06264034_f32, 0.06308307_f32, 0.06352762_f32, 0.06397399_f32,
    0.06442219_f32, 0.06487221_f32, 0.06532407_f32, 0.06577775_f32, 0.06623326_f32, 0.06669062_f32, 0.0671498_f32, 0.06761083_f32,
    0.06807371_f32, 0.06853842_f32, 0.069004975_f32, 0.06947338_f32, 0.06994363_f32, 0.070415735_f32, 0.0708897_f32, 0.071365505_f32,
    0.07184319_f32, 0.072322726_f32, 0.072804116_f32, 0.073287375_f32, 0.0737725_f32, 0.07425949_f32, 0.07474835_f32, 0.075239085_f32,
    0.075731695_f32, 0.076226175_f32, 0.07672254_f32, 0.07722078_f32, 0.07772091_f32, 0.078222916_f32, 0.07872683_f32, 0.07923262_f32,
    0.079740286_f32, 0.08024986_f32, 0.08076132_f32, 0.08127467_f32, 0.08178993_f32, 0.08230709_f32, 0.08282615_f32, 0.08334711_f32,
    0.083869986_f32, 0.08439477_f32, 0.08492146_f32, 0.08545005_f32, 0.08598057_f32, 0.086513005_f32, 0.08704735_f32, 0.08758363_f32,
    0.08812184_f32, 0.088661954_f32, 0.089204_f32, 0.089747995_f32, 0.0902939_f32, 0.090841725_f32, 0.0913915_f32, 0.091943204_f32,
    0.09249684_f32, 0.09305243_f32, 0.09360995_f32, 0.09416942_f32, 0.09473084_f32, 0.09529419_f32, 0.095859505_f32, 0.09642677_f32,
    0.09699598_f32, 0.097567156_f32, 0.098140284_f32, 0.098715365_f32, 0.09929242_f32, 0.09987143_f32, 0.10045241_f32, 0.10103535_f32,
    0.10162028_f32, 0.102207154_f32, 0.10279601_f32, 0.10338684_f32, 0.10397965_f32, 0.10457443_f32, 0.10517119_f32, 0.10576993_f32,
    0.10637068_f32, 0.106973395_f32, 0.1075781_f32, 0.108184785_f32, 0.10879347_f32, 0.10940415_f32, 0.110016815_f32, 0.11063148_f32,
    0.11124814_f32, 0.11186681_f32, 0.11248748_f32, 0.11311015_f32, 0.11373483_f32, 0.11436153_f32, 0.11499023_f32, 0.11562093_f32,
    0.11625366_f32, 0.11688839_f32, 0.117525145_f32, 0.11816391_f32, 0.11880471_f32, 0.11944752_f32, 0.12009236_f32, 0.12073923_f32,
    0.121388115_f32, 0.12203904_f32, 0.122692_f32, 0.123346984_f32, 0.12400401_f32, 0.12466306_f32, 0.12532416_f32, 0.1259873_f32,
    0.12665251_f32, 0.12731974_f32, 0.12798901_f32, 0.12866035_f32, 0.12933372_f32, 0.13000913_f32, 0.13068661_f32, 0.13136613_f32,
    0.13204771_f32, 0.13273136_f32, 0.13341707_f32, 0.13410483_f32, 0.13479467_f32, 0.13548656_f32, 0.13618052_f32, 0.13687655_f32,
    0.13757466_f32, 0.13827482_f32, 0.13897708_f32, 0.1396814_f32, 0.1403878_f32, 0.14109628_f32, 0.14180684_f32, 0.14251952_f32,
    0.14323425_f32, 0.14395106_f32, 0.14466998_f32, 0.14539097_f32, 0.14611405_f32, 0.14683923_f32, 0.14756651_f32, 0.14829588_f32,
    0.14902738_f32, 0.14976096_f32, 0.15049663_f32, 0.1512344_f32, 0.15197429_f32, 0.15271628_f32, 0.15346038_f32, 0.15420659_f32,
    0.15495491_f32, 0.15570535_f32, 0.1564579_f32, 0.15721257_f32, 0.15796936_f32, 0.1587283_f32, 0.15948933_f32, 0.16025248_f32,
    0.16101778_f32, 0.16178519_f32, 0.16255473_f32, 0.1633264_f32, 0.1641002_f32, 0.16487613_f32, 0.16565421_f32, 0.16643442_f32,
    0.16721678_f32, 0.16800126_f32, 0.1687879_f32, 0.16957667_f32, 0.1703676_f32, 0.17116067_f32, 0.1719559_f32, 0.17275327_f32,
    0.1735528_f32, 0.1743545_f32, 0.17515834_f32, 0.17596433_f32, 0.17677249_f32, 0.1775828_f32, 0.17839527_f32, 0.17920992_f32,
    0.18002672_f32, 0.18084571_f32, 0.18166685_f32, 0.18249017_f32, 0.18331565_f32, 0.1841433_f32, 0.18497315_f32, 0.18580517_f32,
    0.18663935_f32, 0.18747573_f32, 0.18831429_f32, 0.18915503_f32, 0.18999796_f32, 0.19084306_f32, 0.19169037_f32, 0.19253986_f32,
    0.19339155_f32, 0.19424543_f32, 0.1951015_f32, 0.19595976_f32, 0.19682023_f32, 0.1976829_f32, 0.19854777_f32, 0.19941485_f32,
    0.20028418_f32, 0.20115566_f32, 0.2020294_f32, 0.20290531_f32, 0.20378342_f32, 0.20466375_f32, 0.20554629_f32, 0.20643105_f32,
    0.20731802_f32, 0.20820722_f32, 0.20909862_f32, 0.20999226_f32, 0.21088812_f32, 0.21178621_f32, 0.21268652_f32, 0.21358906_f32,
    0.21449384_f32, 0.21540084_f32, 0.21631007_f32, 0.21722154_f32, 0.21813525_f32, 0.2190512_f32, 0.21996939_f32, 0.2208898_f32,
    0.22181249_f32, 0.2227374_f32, 0.22366455_f32, 0.22459397_f32, 0.22552562_f32, 0.22645952_f32, 0.22739568_f32, 0.2283341_f32,
    0.22927476_f32, 0.23021768_f32, 0.23116286_f32, 0.2321103_f32, 0.23306002_f32, 0.23401198_f32, 0.2349662_f32, 0.23592271_f32,
    0.23688146_f32, 0.2378425_f32, 0.2388058_f32, 0.23977144_f32, 0.24073929_f32, 0.24170941_f32, 0.24268182_f32, 0.2436565_f32,
    0.24463353_f32, 0.24561276_f32, 0.24659428_f32, 0.24757808_f32, 0.24856418_f32, 0.24955256_f32, 0.25054324_f32, 0.2515362_f32,
    0.25253144_f32, 0.25352898_f32, 0.25452882_f32, 0.25553095_f32, 0.2565354_f32, 0.25754213_f32, 0.25855118_f32, 0.2595625_f32,
    0.26057613_f32, 0.2615921_f32, 0.26261035_f32, 0.2636309_f32, 0.26465377_f32, 0.26567894_f32, 0.26670644_f32, 0.26773626_f32,
    0.26876837_f32, 0.2698028_f32, 0.27083957_f32, 0.27187866_f32, 0.27292007_f32, 0.2739638_f32, 0.27500984_f32, 0.27605823_f32,
    0.27710894_f32, 0.27816197_f32, 0.27921733_f32, 0.28027502_f32, 0.28133506_f32, 0.28239742_f32, 0.2834622_f32, 0.2845292_f32,
    0.2855986_f32, 0.28667033_f32, 0.28774437_f32, 0.2888208_f32, 0.28989953_f32, 0.29098064_f32, 0.29206407_f32, 0.2931499_f32,
    0.29423803_f32, 0.29532853_f32, 0.29642138_f32, 0.29751658_f32, 0.29861414_f32, 0.2997141_f32, 0.30081636_f32, 0.301921_f32,
    0.30302802_f32, 0.30413738_f32, 0.30524912_f32, 0.30636322_f32, 0.30747968_f32, 0.30859852_f32, 0.30971974_f32, 0.31084332_f32,
    0.31196937_f32, 0.3130977_f32, 0.31422842_f32, 0.3153615_f32, 0.31649697_f32, 0.31763482_f32, 0.31877506_f32, 0.31991768_f32,
    0.32106268_f32, 0.32221007_f32, 0.32335985_f32, 0.324512_f32, 0.32566658_f32, 0.32682353_f32, 0.32798287_f32, 0.32914463_f32,
    0.33030877_f32, 0.33147538_f32, 0.3326443_f32, 0.33381566_f32, 0.3349894_f32, 0.33616555_f32, 0.3373441_f32, 0.33852506_f32,
    0.33970842_f32, 0.3408942_f32, 0.34208238_f32, 0.34327298_f32, 0.34446597_f32, 0.3456614_f32, 0.34685928_f32, 0.34805954_f32,
    0.3492622_f32, 0.3504673_f32, 0.35167482_f32, 0.35288477_f32, 0.35409713_f32, 0.35531193_f32, 0.35652918_f32, 0.3577488_f32,
    0.3589709_f32, 0.36019543_f32, 0.36142236_f32, 0.36265177_f32, 0.36388358_f32, 0.36511785_f32, 0.36635453_f32, 0.36759368_f32,
    0.36883527_f32, 0.37007928_f32, 0.37132573_f32, 0.37257463_f32, 0.373826_f32, 0.3750798_f32, 0.37633607_f32, 0.37759477_f32,
    0.37885594_f32, 0.38011962_f32, 0.38138568_f32, 0.38265422_f32, 0.3839252_f32, 0.38519865_f32, 0.38647455_f32, 0.3877529_f32,
    0.38903382_f32, 0.3903171_f32, 0.39160287_f32, 0.3928911_f32, 0.3941818_f32, 0.39547494_f32, 0.3967706_f32, 0.3980687_f32,
    0.39936927_f32, 0.40067232_f32, 0.40197787_f32, 0.40328586_f32, 0.40459636_f32, 0.40590933_f32, 0.40722477_f32, 0.40854272_f32,
    0.40986314_f32, 0.41118604_f32, 0.41251147_f32, 0.41383934_f32, 0.41516972_f32, 0.4165026_f32, 0.41783795_f32, 0.4191758_f32,
    0.42051613_f32, 0.42185897_f32, 0.42320433_f32, 0.42455217_f32, 0.42590252_f32, 0.42725536_f32, 0.4286107_f32, 0.42996857_f32,
    0.43132892_f32, 0.43269178_f32, 0.43405718_f32, 0.43542504_f32, 0.43679553_f32, 0.43816844_f32, 0.43954387_f32, 0.4409218_f32,
    0.44230226_f32, 0.44368523_f32, 0.44507074_f32, 0.44645876_f32, 0.44784927_f32, 0.44924235_f32, 0.45063794_f32, 0.45203602_f32,
    0.45343667_f32, 0.45483983_f32, 0.4562455_f32, 0.45765376_f32, 0.4590645_f32, 0.4604778_f32, 0.46189362_f32, 0.46331197_f32,
    0.4647329_f32, 0.4661563_f32, 0.4675823_f32, 0.4690108_f32, 0.47044188_f32, 0.47187546_f32, 0.47331163_f32, 0.4747503_f32,
    0.47619167_f32, 0.47763544_f32, 0.47908178_f32, 0.48053068_f32, 0.48198214_f32, 0.48343614_f32, 0.4848927_f32, 0.48635182_f32,
    0.48781347_f32, 0.48927772_f32, 0.4907445_f32, 0.49221388_f32, 0.49368578_f32, 0.49516025_f32, 0.4966373_f32, 0.49811703_f32,
    0.49959922_f32, 0.50108397_f32, 0.5025713_f32, 0.50406116_f32, 0.50555366_f32, 0.50704867_f32, 0.5085463_f32, 0.5100465_f32,
    0.5115493_f32, 0.5130546_f32, 0.51456255_f32, 0.5160731_f32, 0.5175862_f32, 0.51910186_f32, 0.52062017_f32, 0.522141_f32,
    0.5236645_f32, 0.5251905_f32, 0.5267191_f32, 0.52825034_f32, 0.52978414_f32, 0.5313206_f32, 0.53285956_f32, 0.5344012_f32,
    0.53594536_f32, 0.53749216_f32, 0.5390416_f32, 0.54059356_f32, 0.5421482_f32, 0.5437054_f32, 0.5452652_f32, 0.5468276_f32,
    0.54839265_f32, 0.5499603_f32, 0.55153054_f32, 0.55310345_f32, 0.5546789_f32, 0.556257_f32, 0.5578377_f32, 0.55942106_f32,
    0.5610071_f32, 0.56259567_f32, 0.5641869_f32, 0.56578064_f32, 0.5673771_f32, 0.56897616_f32, 0.57057786_f32, 0.5721821_f32,
    0.5737892_f32, 0.57539874_f32, 0.5770109_f32, 0.5786258_f32, 0.58024323_f32, 0.58186334_f32, 0.5834861_f32, 0.58511144_f32,
    0.5867394_f32, 0.5883701_f32, 0.5900034_f32, 0.59163934_f32, 0.5932779_f32, 0.5949191_f32, 0.596563_f32, 0.5982095_f32,
    0.59985864_f32, 0.60151047_f32, 0.6031649_f32, 0.604822_f32, 0.6064818_f32, 0.60814416_f32, 0.6098093_f32, 0.61147696_f32,
    0.6131474_f32, 0.6148204_f32, 0.6164961_f32, 0.61817443_f32, 0.6198555_f32, 0.6215392_f32, 0.6232255_f32, 0.6249145_f32,
    0.6266062_f32, 0.6283006_f32, 0.6299976_f32, 0.6316974_f32, 0.6333998_f32, 0.63510484_f32, 0.63681257_f32, 0.6385229_f32,
    0.640236_f32, 0.64195174_f32, 0.6436702_f32, 0.6453913_f32, 0.64711505_f32, 0.64884156_f32, 0.6505707_f32, 0.6523025_f32,
    0.65403706_f32, 0.65577424_f32, 0.65751415_f32, 0.65925676_f32, 0.66100204_f32, 0.66275_f32, 0.6645007_f32, 0.66625404_f32,
    0.6680101_f32, 0.66976887_f32, 0.6715303_f32, 0.6732945_f32, 0.67506135_f32, 0.6768309_f32, 0.6786031_f32, 0.6803781_f32,
    0.68215585_f32, 0.68393624_f32, 0.6857193_f32, 0.6875051_f32, 0.6892936_f32, 0.69108486_f32, 0.6928787_f32, 0.6946754_f32,
    0.69647473_f32, 0.6982768_f32, 0.7000816_f32, 0.7018891_f32, 0.70369935_f32, 0.7055123_f32, 0.7073281_f32, 0.70914644_f32,
    0.71096754_f32, 0.7127914_f32, 0.71461797_f32, 0.71644723_f32, 0.71827924_f32, 0.720114_f32, 0.7219515_f32, 0.7237917_f32,
    0.72563463_f32, 0.7274803_f32, 0.72932875_f32, 0.73117983_f32, 0.7330338_f32, 0.7348904_f32, 0.73674977_f32, 0.7386119_f32,
    0.7404767_f32, 0.7423443_f32, 0.74421465_f32, 0.74608773_f32, 0.74796355_f32, 0.74984217_f32, 0.75172347_f32, 0.7536076_f32,
    0.7554944_f32, 0.757384_f32, 0.75927633_f32, 0.76117146_f32, 0.7630693_f32, 0.7649699_f32, 0.76687324_f32, 0.7687794_f32,
    0.7706883_f32, 0.77259994_f32, 0.7745143_f32, 0.7764315_f32, 0.7783514_f32, 0.78027415_f32, 0.7821996_f32, 0.784128_f32,
    0.786059_f32, 0.78799284_f32, 0.7899294_f32, 0.7918687_f32, 0.79381084_f32, 0.79575574_f32, 0.7977034_f32, 0.7996538_f32,
    0.80160713_f32, 0.8035632_f32, 0.80552197_f32, 0.8074835_f32, 0.8094478_f32, 0.81141496_f32, 0.8133849_f32, 0.81535757_f32,
    0.8173331_f32, 0.8193114_f32, 0.8212924_f32, 0.8232763_f32, 0.82526296_f32, 0.8272524_f32, 0.8292446_f32, 0.8312397_f32,
    0.8332375_f32, 0.83523816_f32, 0.8372416_f32, 0.8392478_f32, 0.84125686_f32, 0.8432687_f32, 0.8452833_f32, 0.84730077_f32,
    0.849321_f32, 0.8513441_f32, 0.85336995_f32, 0.85539865_f32, 0.8574301_f32, 0.8594644_f32, 0.8615016_f32, 0.8635415_f32,
    0.8655842_f32, 0.86762977_f32, 0.86967826_f32, 0.8717295_f32, 0.87378347_f32, 0.8758403_f32, 0.87789994_f32, 0.87996244_f32,
    0.88202775_f32, 0.88409585_f32, 0.8861668_f32, 0.8882406_f32, 0.8903172_f32, 0.8923966_f32, 0.8944789_f32, 0.896564_f32,
    0.89865196_f32, 0.9007427_f32, 0.9028363_f32, 0.90493274_f32, 0.907032_f32, 0.9091341_f32, 0.911239_f32, 0.9133468_f32,
    0.9154575_f32, 0.91757095_f32, 0.9196873_f32, 0.92180645_f32, 0.92392844_f32, 0.9260533_f32, 0.928181_f32, 0.93031156_f32,
    0.93244493_f32, 0.93458116_f32, 0.93672025_f32, 0.93886226_f32, 0.9410071_f32, 0.9431547_f32, 0.9453052_f32, 0.9474586_f32,
    0.9496149_f32, 0.95177394_f32, 0.9539359_f32, 0.9561009_f32, 0.9582686_f32, 0.9604391_f32, 0.9626125_f32, 0.9647888_f32,
    0.96696794_f32, 0.96914995_f32, 0.9713349_f32, 0.9735226_f32, 0.97571325_f32, 0.97790676_f32, 0.98010314_f32, 0.98230237_f32,
    0.9845045_f32, 0.9867095_f32, 0.9889174_f32, 0.99112815_f32, 0.9933418_f32, 0.9955583_f32, 0.9977777_f32, 1.0_f32,
];

const REC709_TO_LINEAR_U10: [f32; 1024] = [
    0.0_f32, 0.00021722603_f32, 0.00043445206_f32, 0.00065167807_f32, 0.0008689041_f32, 0.0010861302_f32, 0.0013033561_f32, 0.0015205821_f32,
    0.0017378082_f32, 0.0019550342_f32, 0.0021722603_f32, 0.0023894862_f32, 0.0026067123_f32, 0.0028239384_f32, 0.0030411643_f32, 0.0032583904_f32,
    0.0034756165_f32, 0.0036928426_f32, 0.0039100684_f32, 0.0041272948_f32, 0.0043445206_f32, 0.0045617465_f32, 0.0047789724_f32, 0.0049961987_f32,
    0.0052134246_f32, 0.005430651_f32, 0.0056478768_f32, 0.0058651026_f32, 0.0060823285_f32, 0.006299555_f32, 0.0065167807_f32, 0.006734007_f32,
    0.006951233_f32, 0.007168459_f32, 0.007385685_f32, 0.007602911_f32, 0.007820137_f32, 0.008037362_f32, 0.0082545895_f32, 0.008471815_f32,
    0.008689041_f32, 0.008906267_f32, 0.009123493_f32, 0.009340719_f32, 0.009557945_f32, 0.009775171_f32, 0.009992397_f32, 0.010209624_f32,
    0.010426849_f32, 0.0106440745_f32, 0.010861302_f32, 0.011078527_f32, 0.0112957535_f32, 0.011512979_f32, 0.011730205_f32, 0.011947432_f32,
    0.012164657_f32, 0.012381883_f32, 0.01259911_f32, 0.012816336_f32, 0.013033561_f32, 0.013250787_f32, 0.013468014_f32, 0.0136852395_f32,
    0.013902466_f32, 0.014119691_f32, 0.014336918_f32, 0.014554143_f32, 0.01477137_f32, 0.014988597_f32, 0.015205822_f32, 0.015423048_f32,
    0.015640274_f32, 0.0158575_f32, 0.016074724_f32, 0.016291952_f32, 0.016509179_f32, 0.016726404_f32, 0.01694363_f32, 0.017160855_f32,
    0.017378082_f32, 0.017595308_f32, 0.017812533_f32, 0.0179747_f32, 0.018192181_f32, 0.0184111_f32, 0.01863146_f32, 0.01885326_f32,
    0.019076508_f32, 0.019301202_f32, 0.019527338_f32, 0.019754931_f32, 0.019983973_f32, 0.02021447_f32, 0.02044642_f32, 0.020679824_f32,
    0.020914689_f32, 0.021151012_f32, 0.021388793_f32, 0.02162804_f32, 0.02186875_f32, 0.02211093_f32, 0.022354577_f32, 0.02259969_f32,
    0.022846276_f32, 0.023094337_f32, 0.023343865_f32, 0.023594875_f32, 0.023847358_f32, 0.024101324_f32, 0.024356771_f32, 0.024613695_f32,
    0.024872106_f32, 0.025132004_f32, 0.025393384_f32, 0.025656255_f32, 0.025920616_f32, 0.02618647_f32, 0.026453815_f32, 0.026722651_f32,
    0.026992988_f32, 0.02726482_f32, 0.027538149_f32, 0.02781298_f32, 0.028089315_f32, 0.028367152_f32, 0.028646495_f32, 0.02892734_f32,
    0.029209696_f32, 0.029493555_f32, 0.029778931_f32, 0.03006582_f32, 0.030354217_f32, 0.030644134_f32, 0.030935567_f32, 0.031228514_f32,
    0.031522986_f32, 0.03181897_f32, 0.032116484_f32, 0.03241552_f32, 0.032716077_f32, 0.033018168_f32, 0.033321783_f32, 0.03362692_f32,
    0.0339336_f32, 0.034241807_f32, 0.034551542_f32, 0.03486282_f32, 0.035175625_f32, 0.035489976_f32, 0.035805866_f32, 0.036123287_f32,
    0.03644227_f32, 0.036762778_f32, 0.037084837_f32, 0.037408438_f32, 0.037733585_f32, 0.03806028_f32, 0.03838853_f32, 0.038718324_f32,
    0.039049678_f32, 0.039382577_f32, 0.039717037_f32, 0.040053055_f32, 0.040390622_f32, 0.040729757_f32, 0.04107045_f32, 0.0414127_f32,
    0.04175652_f32, 0.042101894_f32, 0.04244884_f32, 0.042797353_f32, 0.04314743_f32, 0.043499082_f32, 0.043852303_f32, 0.04420709_f32,
    0.044563457_f32, 0.04492139_f32, 0.045280907_f32, 0.045642003_f32, 0.046004668_f32, 0.04636891_f32, 0.04673475_f32, 0.047102153_f32,
    0.04747116_f32, 0.047841743_f32, 0.048213903_f32, 0.04858765_f32, 0.048962995_f32, 0.04933992_f32, 0.049718432_f32, 0.050098553_f32,
    0.05048025_f32, 0.05086354_f32, 0.05124843_f32, 0.05163493_f32, 0.05202301_f32, 0.05241269_f32, 0.052803986_f32, 0.053196866_f32,
    0.05359135_f32, 0.05398745_f32, 0.054385144_f32, 0.054784443_f32, 0.055185363_f32, 0.055587877_f32, 0.055992_f32, 0.056397747_f32,
    0.056805093_f32, 0.05721405_f32, 0.057624638_f32, 0.058036827_f32, 0.05845063_f32, 0.058866054_f32, 0.059283108_f32, 0.05970177_f32,
    0.060122065_f32, 0.060543984_f32, 0.060967512_f32, 0.06139266_f32, 0.061819453_f32, 0.062247857_f32, 0.06267789_f32, 0.06310956_f32,
    0.06354286_f32, 0.06397778_f32, 0.06441433_f32, 0.064852536_f32, 0.06529236_f32, 0.06573381_f32, 0.06617692_f32, 0.066621654_f32,
    0.067068025_f32, 0.06751605_f32, 0.0679657_f32, 0.068417_f32, 0.06886995_f32, 0.06932453_f32, 0.06978076_f32, 0.07023865_f32,
    0.07069817_f32, 0.07115934_f32, 0.07162217_f32, 0.07208665_f32, 0.07255276_f32, 0.07302054_f32, 0.07348999_f32, 0.07396107_f32,
    0.074433826_f32, 0.07490824_f32, 0.0753843_f32, 0.075862005_f32, 0.0763414_f32, 0.07682244_f32, 0.07730514_f32, 0.077789515_f32,
    0.07827554_f32, 0.07876323_f32, 0.07925259_f32, 0.07974364_f32, 0.08023633_f32, 0.08073069_f32, 0.081226744_f32, 0.08172445_f32,
    0.08222383_f32, 0.0827249_f32, 0.083227634_f32, 0.08373204_f32, 0.084238134_f32, 0.08474589_f32, 0.085255325_f32, 0.085766464_f32,
    0.08627928_f32, 0.08679376_f32, 0.08730992_f32, 0.08782779_f32, 0.088347316_f32, 0.08886853_f32, 0.089391455_f32, 0.08991604_f32,
    0.09044233_f32, 0.090970315_f32, 0.09149997_f32, 0.09203133_f32, 0.09256439_f32, 0.09309913_f32, 0.09363556_f32, 0.09417369_f32,
    0.09471354_f32, 0.09525506_f32, 0.095798284_f32, 0.09634322_f32, 0.09688984_f32, 0.097438164_f32, 0.09798821_f32, 0.09853993_f32,
    0.09909337_f32, 0.09964853_f32, 0.10020538_f32, 0.100763924_f32, 0.1013242_f32, 0.101886176_f32, 0.10244985_f32, 0.10301526_f32,
    0.10358238_f32, 0.1041512_f32, 0.104721725_f32, 0.10529399_f32, 0.105867945_f32, 0.10644362_f32, 0.107021034_f32, 0.107600145_f32,
    0.10818098_f32, 0.108763546_f32, 0.10934782_f32, 0.109933816_f32, 0.110521555_f32, 0.11111099_f32, 0.11170216_f32, 0.112295054_f32,
    0.11288969_f32, 0.11348604_f32, 0.11408411_f32, 0.11468393_f32, 0.11528547_f32, 0.11588874_f32, 0.116493754_f32, 0.117100485_f32,
    0.11770895_f32, 0.118319176_f32, 0.11893111_f32, 0.11954478_f32, 0.120160215_f32, 0.12077736_f32, 0.12139625_f32, 0.12201688_f32,
    0.12263929_f32, 0.1232634_f32, 0.12388925_f32, 0.124516875_f32, 0.12514621_f32, 0.1257773_f32, 0.12641016_f32, 0.12704474_f32,
    0.12768108_f32, 0.12831917_f32, 0.128959_f32, 0.12960058_f32, 0.13024391_f32, 0.13088901_f32, 0.13153586_f32, 0.13218445_f32,
    0.13283482_f32, 0.13348691_f32, 0.13414077_f32, 0.13479641_f32, 0.13545379_f32, 0.13611293_f32, 0.13677384_f32, 0.1374365_f32,
    0.13810092_f32, 0.13876712_f32, 0.13943507_f32, 0.14010477_f32, 0.14077628_f32, 0.14144951_f32, 0.14212452_f32, 0.1428013_f32,
    0.14347988_f32, 0.14416021_f32, 0.14484228_f32, 0.14552617_f32, 0.14621179_f32, 0.1468992_f32, 0.14758839_f32, 0.14827934_f32,
    0.14897206_f32, 0.14966659_f32, 0.15036286_f32, 0.15106092_f32, 0.15176076_f32, 0.1524624_f32, 0.15316579_f32, 0.15387097_f32,
    0.15457794_f32, 0.15528668_f32, 0.15599722_f32, 0.15670954_f32, 0.15742363_f32, 0.15813951_f32, 0.1588572_f32, 0.15957665_f32,
    0.1602979_f32, 0.16102096_f32, 0.16174579_f32, 0.1624724_f32, 0.1632008_f32, 0.16393101_f32, 0.164663_f32, 0.1653968_f32,
    0.16613242_f32, 0.16686979_f32, 0.16760896_f32, 0.16834995_f32, 0.16909271_f32, 0.1698373_f32, 0.17058368_f32, 0.17133185_f32,
    0.17208181_f32, 0.17283358_f32, 0.17358717_f32, 0.17434256_f32, 0.17509973_f32, 0.17585874_f32, 0.17661953_f32, 0.17738214_f32,
    0.17814656_f32, 0.17891277_f32, 0.1796808_f32, 0.18045065_f32, 0.18122229_f32, 0.18199575_f32, 0.18277104_f32, 0.18354812_f32,
    0.184327_f32, 0.18510775_f32, 0.18589027_f32, 0.18667461_f32, 0.18746077_f32, 0.18824875_f32, 0.18903854_f32, 0.18983015_f32,
    0.19062363_f32, 0.19141887_f32, 0.19221595_f32, 0.19301486_f32, 0.19381557_f32, 0.19461812_f32, 0.19542252_f32, 0.1962287_f32,
    0.19703671_f32, 0.19784659_f32, 0.19865826_f32, 0.19947174_f32, 0.2002871_f32, 0.20110425_f32, 0.20192325_f32, 0.20274407_f32,
    0.20356674_f32, 0.20439123_f32, 0.20521754_f32, 0.20604572_f32, 0.2068757_f32, 0.20770752_f32, 0.2085412_f32, 0.2093767_f32,
    0.21021402_f32, 0.21105322_f32, 0.21189423_f32, 0.21273707_f32, 0.21358179_f32, 0.21442829_f32, 0.21527669_f32, 0.21612693_f32,
    0.21697903_f32, 0.21783295_f32, 0.21868873_f32, 0.21954629_f32, 0.22040576_f32, 0.22126707_f32, 0.22213018_f32, 0.22299519_f32,
    0.22386205_f32, 0.22473072_f32, 0.22560127_f32, 0.22647369_f32, 0.2273479_f32, 0.22822401_f32, 0.22910199_f32, 0.22998175_f32,
    0.23086344_f32, 0.23174691_f32, 0.23263231_f32, 0.23351957_f32, 0.23440862_f32, 0.23529959_f32, 0.2361924_f32, 0.23708704_f32,
    0.23798358_f32, 0.238882_f32, 0.23978221_f32, 0.24068435_f32, 0.24158835_f32, 0.24249415_f32, 0.24340189_f32, 0.24431147_f32,
    0.24522287_f32, 0.2461362_f32, 0.24705139_f32, 0.24796839_f32, 0.24888733_f32, 0.24980813_f32, 0.25073075_f32, 0.25165528_f32,
    0.25258172_f32, 0.25350994_f32, 0.2544401_f32, 0.25537214_f32, 0.25630596_f32, 0.25724176_f32, 0.25817943_f32, 0.25911888_f32,
    0.2600603_f32, 0.2610036_f32, 0.2619487_f32, 0.26289576_f32, 0.26384464_f32, 0.26479545_f32, 0.26574814_f32, 0.26670265_f32,
    0.26765913_f32, 0.26861745_f32, 0.26957762_f32, 0.27053973_f32, 0.27150375_f32, 0.27246955_f32, 0.27343732_f32, 0.27440697_f32,
    0.27537847_f32, 0.2763519_f32, 0.2773272_f32, 0.27830437_f32, 0.27928346_f32, 0.28026447_f32, 0.2812473_f32, 0.28223208_f32,
    0.28321874_f32, 0.28420725_f32, 0.2851977_f32, 0.2861901_f32, 0.28718427_f32, 0.2881804_f32, 0.28917846_f32, 0.29017836_f32,
    0.29118025_f32, 0.29218394_f32, 0.2931896_f32, 0.29419714_f32, 0.29520652_f32, 0.29621786_f32, 0.2972311_f32, 0.2982462_f32,
    0.29926327_f32, 0.30028224_f32, 0.30130303_f32, 0.30232581_f32, 0.3033505_f32, 0.30437702_f32, 0.3054055_f32, 0.3064359_f32,
    0.30746818_f32, 0.30850238_f32, 0.3095385_f32, 0.3105765_f32, 0.31161645_f32, 0.31265834_f32, 0.31370205_f32, 0.31474775_f32,
    0.31579536_f32, 0.31684482_f32, 0.31789625_f32, 0.3189496_f32, 0.32000482_f32, 0.321062_f32, 0.3221211_f32, 0.32318208_f32,
    0.32424504_f32, 0.3253098_f32, 0.32637662_f32, 0.32744533_f32, 0.3285159_f32, 0.3295884_f32, 0.3306629_f32, 0.33173925_f32,
    0.33281755_f32, 0.33389783_f32, 0.33497992_f32, 0.336064_f32, 0.33715004_f32, 0.33823794_f32, 0.3393278_f32, 0.34041962_f32,
    0.34151328_f32, 0.34260896_f32, 0.34370658_f32, 0.34480602_f32, 0.3459075_f32, 0.3470109_f32, 0.34811616_f32, 0.3492234_f32,
    0.35033262_f32, 0.35144368_f32, 0.35255674_f32, 0.35367173_f32, 0.3547886_f32, 0.3559075_f32, 0.3570283_f32, 0.358151_f32,
    0.35927576_f32, 0.36040232_f32, 0.3615309_f32, 0.36266142_f32, 0.3637938_f32, 0.3649282_f32, 0.36606455_f32, 0.36720276_f32,
    0.36834297_f32, 0.36948514_f32, 0.3706292_f32, 0.37177527_f32, 0.37292325_f32, 0.37407315_f32, 0.37522507_f32, 0.37637892_f32,
    0.37753463_f32, 0.3786924_f32, 0.3798521_f32, 0.38101366_f32, 0.3821773_f32, 0.38334283_f32, 0.38451028_f32, 0.38567972_f32,
    0.38685113_f32, 0.38802442_f32, 0.38919973_f32, 0.39037704_f32, 0.3915562_f32, 0.3927374_f32, 0.39392045_f32, 0.39510554_f32,
    0.39629263_f32, 0.39748156_f32, 0.39867255_f32, 0.3998655_f32, 0.4010603_f32, 0.40225717_f32, 0.403456_f32, 0.4046567_f32,
    0.40585947_f32, 0.40706417_f32, 0.40827078_f32, 0.40947944_f32, 0.41069004_f32, 0.41190252_f32, 0.41311705_f32, 0.41433358_f32,
    0.41555196_f32, 0.41677243_f32, 0.41799483_f32, 0.41921914_f32, 0.4204455_f32, 0.4216738_f32, 0.422904_f32, 0.42413628_f32,
    0.4253705_f32, 0.42660666_f32, 0.42784482_f32, 0.429085_f32, 0.43032706_f32, 0.43157116_f32, 0.43281722_f32, 0.43406522_f32,
    0.4353153_f32, 0.43656725_f32, 0.43782124_f32, 0.43907723_f32, 0.4403351_f32, 0.44159502_f32, 0.4428569_f32, 0.44412073_f32,
    0.4453866_f32, 0.44665444_f32, 0.4479242_f32, 0.449196_f32, 0.45046982_f32, 0.4517455_f32, 0.45302328_f32, 0.45430306_f32,
    0.4555847_f32, 0.4568684_f32, 0.45815414_f32, 0.45944175_f32, 0.46073145_f32, 0.46202314_f32, 0.4633167_f32, 0.46461236_f32,
    0.46591002_f32, 0.46720958_f32, 0.4685112_f32, 0.46981472_f32, 0.47112036_f32, 0.47242796_f32, 0.47373748_f32, 0.47504905_f32,
    0.47636265_f32, 0.47767815_f32, 0.47899574_f32, 0.4803153_f32, 0.4816368_f32, 0.48296037_f32, 0.48428592_f32, 0.4856134_f32,
    0.48694298_f32, 0.48827454_f32, 0.48960802_f32, 0.49094358_f32, 0.49228117_f32, 0.49362063_f32, 0.49496222_f32, 0.4963058_f32,
    0.49765128_f32, 0.49899885_f32, 0.50034845_f32, 0.5016999_f32, 0.50305355_f32, 0.50440913_f32, 0.5057667_f32, 0.5071263_f32,
    0.50848794_f32, 0.50985146_f32, 0.5112171_f32, 0.51258475_f32, 0.51395434_f32, 0.515326_f32, 0.5166996_f32, 0.5180753_f32,
    0.5194531_f32, 0.5208327_f32, 0.5222145_f32, 0.5235982_f32, 0.5249839_f32, 0.52637166_f32, 0.52776146_f32, 0.52915317_f32,
    0.53054696_f32, 0.53194284_f32, 0.5333406_f32, 0.53474045_f32, 0.53614235_f32, 0.53754616_f32, 0.5389521_f32, 0.54036003_f32,
    0.5417699_f32, 0.5431819_f32, 0.54459596_f32, 0.54601187_f32, 0.5474299_f32, 0.54885006_f32, 0.55027205_f32, 0.5516962_f32,
    0.5531222_f32, 0.5545504_f32, 0.5559806_f32, 0.55741274_f32, 0.558847_f32, 0.5602833_f32, 0.5617215_f32, 0.56316185_f32,
    0.5646042_f32, 0.56604856_f32, 0.567495_f32, 0.56894344_f32, 0.57039386_f32, 0.57184637_f32, 0.57330096_f32, 0.5747574_f32,
    0.57621604_f32, 0.5776767_f32, 0.5791393_f32, 0.580604_f32, 0.58207077_f32, 0.5835395_f32, 0.5850103_f32, 0.5864832_f32,
    0.587958_f32, 0.5894349_f32, 0.5909139_f32, 0.5923948_f32, 0.5938779_f32, 0.595363_f32, 0.59685004_f32, 0.5983392_f32,
    0.59983045_f32, 0.6013236_f32, 0.6028189_f32, 0.60431623_f32, 0.60581553_f32, 0.607317_f32, 0.6088204_f32, 0.6103259_f32,
    0.6118336_f32, 0.61334306_f32, 0.6148547_f32, 0.6163684_f32, 0.6178841_f32, 0.6194019_f32, 0.62092173_f32, 0.62244356_f32,
    0.6239675_f32, 0.6254935_f32, 0.62702143_f32, 0.62855154_f32, 0.6300837_f32, 0.6316178_f32, 0.63315403_f32, 0.6346924_f32,
    0.6362326_f32, 0.63777506_f32, 0.63931954_f32, 0.6408659_f32, 0.6424145_f32, 0.6439651_f32, 0.64551777_f32, 0.6470725_f32,
    0.6486292_f32, 0.6501881_f32, 0.651749_f32, 0.65331185_f32, 0.6548769_f32, 0.656444_f32, 0.65801305_f32, 0.6595843_f32,
    0.6611576_f32, 0.66273284_f32, 0.6643102_f32, 0.6658897_f32, 0.6674711_f32, 0.66905475_f32, 0.67064035_f32, 0.672228_f32,
    0.67381775_f32, 0.6754097_f32, 0.67700344_f32, 0.6785995_f32, 0.6801975_f32, 0.6817975_f32, 0.68339974_f32, 0.685004_f32,
    0.6866102_f32, 0.6882186_f32, 0.68982905_f32, 0.69144154_f32, 0.6930561_f32, 0.6946728_f32, 0.69629145_f32, 0.6979123_f32,
    0.69953513_f32, 0.70116_f32, 0.70278704_f32, 0.7044161_f32, 0.7060473_f32, 0.7076806_f32, 0.7093158_f32, 0.71095324_f32,
    0.71259284_f32, 0.7142343_f32, 0.71587795_f32, 0.7175237_f32, 0.7191714_f32, 0.72082126_f32, 0.72247326_f32, 0.7241272_f32,
    0.72578335_f32, 0.72744155_f32, 0.7291017_f32, 0.7307641_f32, 0.73242855_f32, 0.734095_f32, 0.7357636_f32, 0.73743427_f32,
    0.739107_f32, 0.7407819_f32, 0.7424588_f32, 0.74413776_f32, 0.7458189_f32, 0.747502_f32, 0.74918735_f32, 0.75087476_f32,
    0.7525641_f32, 0.75425565_f32, 0.7559493_f32, 0.75764495_f32, 0.7593428_f32, 0.7610427_f32, 0.76274467_f32, 0.76444876_f32,
    0.766155_f32, 0.76786315_f32, 0.76957357_f32, 0.771286_f32, 0.7730005_f32, 0.77471715_f32, 0.776436_f32, 0.7781567_f32,
    0.7798796_f32, 0.7816047_f32, 0.78333175_f32, 0.785061_f32, 0.78679234_f32, 0.78852564_f32, 0.7902612_f32, 0.79199886_f32,
    0.7937385_f32, 0.7954803_f32, 0.7972243_f32, 0.79897016_f32, 0.8007183_f32, 0.80246854_f32, 0.8042208_f32, 0.8059752_f32,
    0.8077316_f32, 0.8094903_f32, 0.81125104_f32, 0.8130138_f32, 0.8147788_f32, 0.81654584_f32, 0.8183149_f32, 0.82008624_f32,
    0.82185984_f32, 0.8236352_f32, 0.8254128_f32, 0.82719254_f32, 0.82897425_f32, 0.83075815_f32, 0.8325442_f32, 0.8343322_f32,
    0.8361225_f32, 0.83791476_f32, 0.8397092_f32, 0.8415058_f32, 0.8433044_f32, 0.84510523_f32, 0.84690815_f32, 0.8487131_f32,
    0.85052025_f32, 0.8523295_f32, 0.85414076_f32, 0.8559543_f32, 0.8577699_f32, 0.85958755_f32, 0.8614074_f32, 0.86322933_f32,
    0.8650533_f32, 0.8668795_f32, 0.86870784_f32, 0.8705381_f32, 0.8723707_f32, 0.8742054_f32, 0.87604207_f32, 0.877881_f32,
    0.879722_f32, 0.8815651_f32, 0.88341033_f32, 0.8852578_f32, 0.88710713_f32, 0.8889588_f32, 0.8908126_f32, 0.89266837_f32,
    0.8945264_f32, 0.89638656_f32, 0.8982487_f32, 0.9001131_f32, 0.9019795_f32, 0.9038482_f32, 0.9057189_f32, 0.9075917_f32,
    0.90946674_f32, 0.91134393_f32, 0.9132231_f32, 0.9151045_f32, 0.9169881_f32, 0.91887367_f32, 0.92076147_f32, 0.9226514_f32,
    0.9245434_f32, 0.92643756_f32, 0.9283339_f32, 0.9302323_f32, 0.93213284_f32, 0.9340356_f32, 0.9359404_f32, 0.9378474_f32,
    0.9397565_f32, 0.9416677_f32, 0.9435811_f32, 0.9454967_f32, 0.9474142_f32, 0.949334_f32, 0.95125604_f32, 0.95317996_f32,
    0.9551062_f32, 0.9570346_f32, 0.958965_f32, 0.9608977_f32, 0.96283245_f32, 0.96476924_f32, 0.96670836_f32, 0.96864945_f32,
    0.9705928_f32, 0.97253835_f32, 0.9744859_f32, 0.97643566_f32, 0.9783876_f32, 0.98034155_f32, 0.9822978_f32, 0.98425615_f32,
    0.98621655_f32, 0.9881792_f32, 0.990144_f32, 0.99211085_f32, 0.99407995_f32, 0.9960512_f32, 0.99802446_f32, 1.0_f32,
];

const REC2020_TO_LINEAR_U10: [f32; 1024] = [
    0.0_f32, 0.00021722603_f32, 0.00043445206_f32, 0.00065167807_f32, 0.0008689041_f32, 0.0010861302_f32, 0.0013033561_f32, 0.0015205821_f32,
    0.0017378082_f32, 0.0019550342_f32, 0.0021722603_f32, 0.0023894862_f32, 0.0026067123_f32, 0.0028239384_f32, 0.0030411643_f32, 0.0032583904_f32,
    0.0034756165_f32, 0.0036928426_f32, 0.0039100684_f32, 0.0041272948_f32, 0.0043445206_f32, 0.0045617465_f32, 0.0047789724_f32, 0.0049961987_f32,
    0.0052134246_f32, 0.005430651_f32, 0.0056478768_f32, 0.0058651026_f32, 0.0060823285_f32, 0.006299555_f32, 0.0065167807_f32, 0.006734007_f32,
    0.006951233_f32, 0.007168459_f32, 0.007385685_f32, 0.007602911_f32, 0.007820137_f32, 0.008037362_f32, 0.0082545895_f32, 0.008471815_f32,
    0.008689041_f32, 0.008906267_f32, 0.009123493_f32, 0.009340719_f32, 0.009557945_f32, 0.009775171_f32, 0.009992397_f32, 0.010209624_f32,
    0.010426849_f32, 0.0106440745_f32, 0.010861302_f32, 0.011078527_f32, 0.0112957535_f32, 0.011512979_f32, 0.011730205_f32, 0.011947432_f32,
    0.012164657_f32, 0.012381883_f32, 0.01259911_f32, 0.012816336_f32, 0.013033561_f32, 0.013250787_f32, 0.013468014_f32, 0.0136852395_f32,
    0.013902466_f32, 0.014119691_f32, 0.014336918_f32, 0.014554143_f32, 0.01477137_f32, 0.014988597_f32, 0.015205822_f32, 0.015423048_f32,
    0.015640274_f32, 0.0158575_f32, 0.016074724_f32, 0.016291952_f32, 0.016509179_f32, 0.016726404_f32, 0.01694363_f32, 0.017160855_f32,
    0.017378082_f32, 0.017595308_f32, 0.017812533_f32, 0.018029759_f32, 0.018247548_f32, 0.01846677_f32, 0.018687438_f32, 0.018909542_f32,
    0.019133095_f32, 0.019358095_f32, 0.019584537_f32, 0.019812431_f32, 0.020041775_f32, 0.020272573_f32, 0.020504823_f32, 0.020738533_f32,
    0.020973695_f32, 0.021210322_f32, 0.021448405_f32, 0.021687955_f32, 0.021928964_f32, 0.022171445_f32, 0.022415388_f32, 0.022660803_f32,
    0.022907685_f32, 0.023156043_f32, 0.023405872_f32, 0.02365718_f32, 0.023909964_f32, 0.024164228_f32, 0.024419967_f32, 0.02467719_f32,
    0.024935894_f32, 0.025196087_f32, 0.025457762_f32, 0.025720928_f32, 0.025985584_f32, 0.026251731_f32, 0.026519366_f32, 0.0267885_f32,
    0.027059123_f32, 0.027331248_f32, 0.027604869_f32, 0.027879992_f32, 0.028156612_f32, 0.02843474_f32, 0.028714368_f32, 0.028995506_f32,
    0.029278146_f32, 0.0295623_f32, 0.029847959_f32, 0.030135136_f32, 0.03042382_f32, 0.030714024_f32, 0.031005738_f32, 0.031298976_f32,
    0.031593733_f32, 0.031890005_f32, 0.0321878_f32, 0.03248712_f32, 0.03278796_f32, 0.03309033_f32, 0.033394225_f32, 0.033699654_f32,
    0.034006603_f32, 0.034315094_f32, 0.03462511_f32, 0.034936666_f32, 0.035249755_f32, 0.03556438_f32, 0.035880543_f32, 0.03619825_f32,
    0.036517497_f32, 0.03683829_f32, 0.037160616_f32, 0.037484497_f32, 0.037809916_f32, 0.03813689_f32, 0.038465407_f32, 0.03879548_f32,
    0.0391271_f32, 0.03946028_f32, 0.039795004_f32, 0.040131293_f32, 0.04046914_f32, 0.040808536_f32, 0.0411495_f32, 0.04149202_f32,
    0.041836113_f32, 0.04218176_f32, 0.042528972_f32, 0.042877752_f32, 0.043228094_f32, 0.04358001_f32, 0.043933492_f32, 0.044288553_f32,
    0.044645175_f32, 0.04500338_f32, 0.045363158_f32, 0.04572451_f32, 0.046087444_f32, 0.04645195_f32, 0.046818037_f32, 0.04718572_f32,
    0.047554966_f32, 0.0479258_f32, 0.048298217_f32, 0.048672237_f32, 0.049047828_f32, 0.04942501_f32, 0.04980378_f32, 0.050184153_f32,
    0.050566107_f32, 0.050949655_f32, 0.0513348_f32, 0.051721547_f32, 0.052109882_f32, 0.052499816_f32, 0.052891348_f32, 0.053284492_f32,
    0.053679228_f32, 0.054075565_f32, 0.05447351_f32, 0.054873068_f32, 0.055274222_f32, 0.055676986_f32, 0.056081355_f32, 0.056487348_f32,
    0.05689494_f32, 0.057304144_f32, 0.05771496_f32, 0.058127407_f32, 0.058541454_f32, 0.058957122_f32, 0.059374403_f32, 0.05979332_f32,
    0.060213856_f32, 0.060636003_f32, 0.06105977_f32, 0.06148517_f32, 0.06191219_f32, 0.06234083_f32, 0.0627711_f32, 0.06320301_f32,
    0.063636534_f32, 0.06407169_f32, 0.06450848_f32, 0.06494692_f32, 0.06538697_f32, 0.065828666_f32, 0.06627199_f32, 0.06671697_f32,
    0.06716359_f32, 0.06761183_f32, 0.06806171_f32, 0.068513244_f32, 0.06896641_f32, 0.06942122_f32, 0.06987767_f32, 0.07033579_f32,
    0.070795536_f32, 0.07125693_f32, 0.071719974_f32, 0.07218468_f32, 0.07265103_f32, 0.07311902_f32, 0.07358868_f32, 0.07405999_f32,
    0.074532956_f32, 0.07500757_f32, 0.07548384_f32, 0.0759618_f32, 0.076441385_f32, 0.07692264_f32, 0.07740557_f32, 0.07789015_f32,
    0.07837639_f32, 0.0788643_f32, 0.079353884_f32, 0.07984512_f32, 0.08033803_f32, 0.08083261_f32, 0.08132887_f32, 0.08182678_f32,
    0.082326375_f32, 0.082827635_f32, 0.08333059_f32, 0.0838352_f32, 0.08434149_f32, 0.084849454_f32, 0.08535911_f32, 0.08587043_f32,
    0.08638345_f32, 0.08689813_f32, 0.08741452_f32, 0.087932564_f32, 0.088452294_f32, 0.088973716_f32, 0.089496836_f32, 0.090021625_f32,
    0.0905481_f32, 0.09107627_f32, 0.09160614_f32, 0.092137694_f32, 0.09267093_f32, 0.09320587_f32, 0.09374251_f32, 0.09428083_f32,
    0.09482085_f32, 0.09536257_f32, 0.095906_f32, 0.09645111_f32, 0.09699792_f32, 0.09754643_f32, 0.09809667_f32, 0.09864858_f32,
    0.0992022_f32, 0.09975752_f32, 0.10031457_f32, 0.10087331_f32, 0.101433754_f32, 0.1019959_f32, 0.10255978_f32, 0.103125356_f32,
    0.10369266_f32, 0.10426165_f32, 0.10483238_f32, 0.1054048_f32, 0.105978936_f32, 0.10655479_f32, 0.107132375_f32, 0.107711665_f32,
    0.10829267_f32, 0.108875394_f32, 0.10945986_f32, 0.11004603_f32, 0.11063392_f32, 0.11122353_f32, 0.11181489_f32, 0.112407945_f32,
    0.11300273_f32, 0.11359925_f32, 0.11419751_f32, 0.11479748_f32, 0.11539918_f32, 0.11600261_f32, 0.11660779_f32, 0.11721469_f32,
    0.11782332_f32, 0.1184337_f32, 0.119045794_f32, 0.119659625_f32, 0.1202752_f32, 0.120892525_f32, 0.12151157_f32, 0.12213235_f32,
    0.1227549_f32, 0.12337917_f32, 0.1240052_f32, 0.124632955_f32, 0.12526245_f32, 0.12589368_f32, 0.1265267_f32, 0.12716143_f32,
    0.12779792_f32, 0.12843616_f32, 0.12907614_f32, 0.12971786_f32, 0.13036135_f32, 0.1310066_f32, 0.13165358_f32, 0.13230231_f32,
    0.13295281_f32, 0.13360508_f32, 0.13425907_f32, 0.13491483_f32, 0.13557234_f32, 0.13623165_f32, 0.13689268_f32, 0.13755548_f32,
    0.13822003_f32, 0.13888638_f32, 0.13955446_f32, 0.1402243_f32, 0.1408959_f32, 0.1415693_f32, 0.14224444_f32, 0.14292136_f32,
    0.14360005_f32, 0.14428052_f32, 0.14496273_f32, 0.14564672_f32, 0.14633247_f32, 0.14702003_f32, 0.14770932_f32, 0.1484004_f32,
    0.14909324_f32, 0.14978789_f32, 0.1504843_f32, 0.15118247_f32, 0.15188242_f32, 0.15258418_f32, 0.1532877_f32, 0.153993_f32,
    0.15470007_f32, 0.15540895_f32, 0.15611959_f32, 0.15683201_f32, 0.15754622_f32, 0.15826224_f32, 0.15898001_f32, 0.15969959_f32,
    0.16042094_f32, 0.16114411_f32, 0.16186903_f32, 0.16259576_f32, 0.16332427_f32, 0.1640546_f32, 0.1647867_f32, 0.16552058_f32,
    0.1662563_f32, 0.1669938_f32, 0.16773307_f32, 0.16847414_f32, 0.16921702_f32, 0.1699617_f32, 0.17070816_f32, 0.17145643_f32,
    0.17220649_f32, 0.17295839_f32, 0.17371203_f32, 0.1744675_f32, 0.17522481_f32, 0.17598388_f32, 0.17674476_f32, 0.17750746_f32,
    0.17827198_f32, 0.17903829_f32, 0.1798064_f32, 0.18057632_f32, 0.18134807_f32, 0.1821216_f32, 0.18289697_f32, 0.18367413_f32,
    0.18445313_f32, 0.18523392_f32, 0.18601653_f32, 0.18680096_f32, 0.18758722_f32, 0.18837526_f32, 0.18916515_f32, 0.18995683_f32,
    0.19075039_f32, 0.19154574_f32, 0.19234289_f32, 0.19314186_f32, 0.19394267_f32, 0.19474529_f32, 0.19554973_f32, 0.19635598_f32,
    0.1971641_f32, 0.19797401_f32, 0.19878575_f32, 0.19959933_f32, 0.20041475_f32, 0.20123196_f32, 0.20205101_f32, 0.20287189_f32,
    0.20369464_f32, 0.20451918_f32, 0.20534556_f32, 0.20617378_f32, 0.20700383_f32, 0.20783572_f32, 0.20866942_f32, 0.20950499_f32,
    0.2103424_f32, 0.21118163_f32, 0.21202269_f32, 0.21286559_f32, 0.21371037_f32, 0.21455693_f32, 0.21540539_f32, 0.21625564_f32,
    0.21710783_f32, 0.21796174_f32, 0.21881758_f32, 0.21967524_f32, 0.2205347_f32, 0.22139606_f32, 0.22225927_f32, 0.22312427_f32,
    0.22399117_f32, 0.22485986_f32, 0.22573048_f32, 0.22660293_f32, 0.22747718_f32, 0.22835334_f32, 0.22923134_f32, 0.23011115_f32,
    0.23099287_f32, 0.23187637_f32, 0.23276182_f32, 0.23364909_f32, 0.23453818_f32, 0.23542918_f32, 0.23632203_f32, 0.2372167_f32,
    0.23811327_f32, 0.23901165_f32, 0.23991194_f32, 0.24081412_f32, 0.24171807_f32, 0.24262397_f32, 0.24353172_f32, 0.24444127_f32,
    0.24535275_f32, 0.24626604_f32, 0.24718125_f32, 0.24809833_f32, 0.24901722_f32, 0.24993804_f32, 0.25086072_f32, 0.25178522_f32,
    0.25271165_f32, 0.2536399_f32, 0.25457007_f32, 0.25550213_f32, 0.256436_f32, 0.25737178_f32, 0.25830945_f32, 0.25924894_f32,
    0.26019037_f32, 0.26113364_f32, 0.26207876_f32, 0.26302582_f32, 0.2639747_f32, 0.2649255_f32, 0.2658782_f32, 0.2668327_f32,
    0.26778919_f32, 0.2687475_f32, 0.26970768_f32, 0.2706698_f32, 0.2716337_f32, 0.2725996_f32, 0.27356735_f32, 0.27453694_f32,
    0.2755085_f32, 0.27648193_f32, 0.27745715_f32, 0.27843437_f32, 0.2794134_f32, 0.28039438_f32, 0.28137726_f32, 0.28236195_f32,
    0.28334862_f32, 0.28433716_f32, 0.28532755_f32, 0.28631988_f32, 0.28731406_f32, 0.2883102_f32, 0.28930822_f32, 0.2903081_f32,
    0.29130998_f32, 0.2923137_f32, 0.29331926_f32, 0.29432678_f32, 0.29533613_f32, 0.29634744_f32, 0.29736066_f32, 0.29837573_f32,
    0.29939276_f32, 0.3004117_f32, 0.30143246_f32, 0.30245522_f32, 0.3034798_f32, 0.30450633_f32, 0.3055348_f32, 0.3065651_f32,
    0.3075974_f32, 0.30863157_f32, 0.3096676_f32, 0.3107056_f32, 0.31174543_f32, 0.31278726_f32, 0.31383103_f32, 0.31487662_f32,
    0.31592417_f32, 0.31697363_f32, 0.31802496_f32, 0.31907827_f32, 0.32013345_f32, 0.32119057_f32, 0.32224965_f32, 0.32331055_f32,
    0.32437342_f32, 0.32543826_f32, 0.32650492_f32, 0.32757357_f32, 0.32864407_f32, 0.32971656_f32, 0.330791_f32, 0.33186725_f32,
    0.33294553_f32, 0.3340257_f32, 0.33510774_f32, 0.33619177_f32, 0.33727774_f32, 0.33836555_f32, 0.33945537_f32, 0.34054706_f32,
    0.3416407_f32, 0.34273633_f32, 0.3438338_f32, 0.34493324_f32, 0.34603465_f32, 0.3471379_f32, 0.34824315_f32, 0.34935027_f32,
    0.3504594_f32, 0.35157046_f32, 0.35268337_f32, 0.35379827_f32, 0.35491514_f32, 0.35603386_f32, 0.3571546_f32, 0.3582772_f32,
    0.35940188_f32, 0.36052844_f32, 0.36165684_f32, 0.3627873_f32, 0.3639196_f32, 0.3650539_f32, 0.36619014_f32, 0.36732826_f32,
    0.3684684_f32, 0.3696105_f32, 0.37075442_f32, 0.3719004_f32, 0.3730483_f32, 0.3741981_f32, 0.3753499_f32, 0.3765036_f32,
    0.3776593_f32, 0.37881696_f32, 0.37997648_f32, 0.38113803_f32, 0.3823015_f32, 0.3834669_f32, 0.38463432_f32, 0.38580358_f32,
    0.38697487_f32, 0.38814813_f32, 0.3893233_f32, 0.39050046_f32, 0.39167958_f32, 0.3928606_f32, 0.39404362_f32, 0.3952285_f32,
    0.39641547_f32, 0.39760438_f32, 0.39879516_f32, 0.399988_f32, 0.40118277_f32, 0.40237945_f32, 0.40357813_f32, 0.40477872_f32,
    0.40598136_f32, 0.40718594_f32, 0.40839243_f32, 0.40960094_f32, 0.41081142_f32, 0.41202378_f32, 0.4132382_f32, 0.4144545_f32,
    0.41567284_f32, 0.41689315_f32, 0.41811535_f32, 0.4193396_f32, 0.4205658_f32, 0.42179394_f32, 0.4230241_f32, 0.4242562_f32,
    0.42549023_f32, 0.42672628_f32, 0.42796424_f32, 0.42920426_f32, 0.43044627_f32, 0.43169013_f32, 0.43293607_f32, 0.43418398_f32,
    0.43543386_f32, 0.43668574_f32, 0.4379395_f32, 0.4391953_f32, 0.4404531_f32, 0.4417128_f32, 0.44297457_f32, 0.44423822_f32,
    0.44550392_f32, 0.44677162_f32, 0.4480412_f32, 0.44931287_f32, 0.45058653_f32, 0.45186207_f32, 0.45313966_f32, 0.45441917_f32,
    0.45570076_f32, 0.4569843_f32, 0.45826977_f32, 0.4595573_f32, 0.46084684_f32, 0.46213827_f32, 0.46343175_f32, 0.46472725_f32,
    0.46602464_f32, 0.4673241_f32, 0.46862546_f32, 0.46992892_f32, 0.47123435_f32, 0.4725417_f32, 0.4738511_f32, 0.47516254_f32,
    0.47647586_f32, 0.47779125_f32, 0.47910857_f32, 0.48042795_f32, 0.48174936_f32, 0.48307264_f32, 0.48439804_f32, 0.4857254_f32,
    0.4870547_f32, 0.4883861_f32, 0.48971936_f32, 0.49105474_f32, 0.49239212_f32, 0.4937314_f32, 0.49507278_f32, 0.49641618_f32,
    0.49776146_f32, 0.49910885_f32, 0.5004581_f32, 0.50180954_f32, 0.5031629_f32, 0.5045183_f32, 0.50587565_f32, 0.50723505_f32,
    0.5085964_f32, 0.5099598_f32, 0.5113252_f32, 0.51269263_f32, 0.51406205_f32, 0.51543343_f32, 0.5168069_f32, 0.5181824_f32,
    0.5195599_f32, 0.5209394_f32, 0.5223208_f32, 0.52370435_f32, 0.5250899_f32, 0.5264774_f32, 0.52786696_f32, 0.52925855_f32,
    0.53065205_f32, 0.5320476_f32, 0.5334452_f32, 0.5348449_f32, 0.53624654_f32, 0.5376501_f32, 0.5390558_f32, 0.54046357_f32,
    0.5418732_f32, 0.54328495_f32, 0.54469866_f32, 0.54611444_f32, 0.54753226_f32, 0.54895204_f32, 0.5503739_f32, 0.5517978_f32,
    0.5532236_f32, 0.55465156_f32, 0.5560814_f32, 0.5575134_f32, 0.55894744_f32, 0.5603834_f32, 0.56182146_f32, 0.56326157_f32,
    0.5647036_f32, 0.56614774_f32, 0.56759393_f32, 0.569042_f32, 0.57049227_f32, 0.5719445_f32, 0.57339877_f32, 0.5748551_f32,
    0.5763134_f32, 0.57777375_f32, 0.5792362_f32, 0.5807006_f32, 0.5821671_f32, 0.5836355_f32, 0.5851061_f32, 0.58657867_f32,
    0.5880532_f32, 0.58952993_f32, 0.5910086_f32, 0.5924893_f32, 0.5939721_f32, 0.5954568_f32, 0.5969437_f32, 0.5984326_f32,
    0.59992343_f32, 0.6014164_f32, 0.6029115_f32, 0.60440844_f32, 0.60590756_f32, 0.6074086_f32, 0.6089118_f32, 0.61041707_f32,
    0.61192435_f32, 0.61343366_f32, 0.61494505_f32, 0.61645836_f32, 0.61797386_f32, 0.6194913_f32, 0.62101084_f32, 0.6225324_f32,
    0.624056_f32, 0.62558174_f32, 0.62710947_f32, 0.62863916_f32, 0.63017106_f32, 0.6317048_f32, 0.6332408_f32, 0.6347788_f32,
    0.6363188_f32, 0.6378609_f32, 0.6394051_f32, 0.64095116_f32, 0.64249945_f32, 0.6440497_f32, 0.6456021_f32, 0.64715654_f32,
    0.64871293_f32, 0.6502715_f32, 0.6518321_f32, 0.6533947_f32, 0.6549594_f32, 0.6565261_f32, 0.65809494_f32, 0.6596658_f32,
    0.6612387_f32, 0.6628137_f32, 0.6643908_f32, 0.66596985_f32, 0.66755104_f32, 0.66913426_f32, 0.6707196_f32, 0.672307_f32,
    0.6738964_f32, 0.6754879_f32, 0.67708147_f32, 0.678677_f32, 0.6802748_f32, 0.6818746_f32, 0.6834763_f32, 0.68508023_f32,
    0.68668616_f32, 0.6882942_f32, 0.68990433_f32, 0.6915164_f32, 0.69313073_f32, 0.6947471_f32, 0.69636536_f32, 0.6979858_f32,
    0.6996083_f32, 0.7012329_f32, 0.70285964_f32, 0.7044883_f32, 0.7061192_f32, 0.7077521_f32, 0.70938694_f32, 0.71102405_f32,
    0.7126632_f32, 0.71430445_f32, 0.71594775_f32, 0.71759295_f32, 0.7192404_f32, 0.72088987_f32, 0.72254145_f32, 0.7241952_f32,
    0.7258508_f32, 0.72750866_f32, 0.72916865_f32, 0.73083055_f32, 0.7324946_f32, 0.7341608_f32, 0.73582894_f32, 0.7374993_f32,
    0.7391716_f32, 0.7408461_f32, 0.7425227_f32, 0.7442013_f32, 0.74588203_f32, 0.7475649_f32, 0.7492497_f32, 0.75093675_f32,
    0.7526257_f32, 0.7543169_f32, 0.7560102_f32, 0.75770545_f32, 0.75940293_f32, 0.76110244_f32, 0.76280403_f32, 0.7645077_f32,
    0.7662134_f32, 0.7679213_f32, 0.7696314_f32, 0.77134335_f32, 0.7730575_f32, 0.77477384_f32, 0.77649206_f32, 0.77821255_f32,
    0.779935_f32, 0.78165966_f32, 0.7833864_f32, 0.7851151_f32, 0.7868461_f32, 0.7885791_f32, 0.79031414_f32, 0.7920514_f32,
    0.7937906_f32, 0.79553205_f32, 0.79727554_f32, 0.7990211_f32, 0.80076885_f32, 0.80251867_f32, 0.8042705_f32, 0.80602455_f32,
    0.8077806_f32, 0.8095388_f32, 0.81129915_f32, 0.8130615_f32, 0.814826_f32, 0.8165927_f32, 0.8183613_f32, 0.82013214_f32,
    0.82190526_f32, 0.82368034_f32, 0.8254575_f32, 0.82723665_f32, 0.8290181_f32, 0.8308015_f32, 0.83258706_f32, 0.8343748_f32,
    0.83616453_f32, 0.8379564_f32, 0.8397505_f32, 0.84154654_f32, 0.8433448_f32, 0.8451452_f32, 0.84694755_f32, 0.8487522_f32,
    0.85055876_f32, 0.85236764_f32, 0.85417855_f32, 0.8559915_f32, 0.8578067_f32, 0.85962397_f32, 0.8614433_f32, 0.8632648_f32,
    0.8650883_f32, 0.86691403_f32, 0.8687419_f32, 0.8705718_f32, 0.87240386_f32, 0.87423813_f32, 0.8760743_f32, 0.8779128_f32,
    0.87975323_f32, 0.88159597_f32, 0.8834408_f32, 0.88528764_f32, 0.8871367_f32, 0.8889879_f32, 0.89084107_f32, 0.8926965_f32,
    0.8945539_f32, 0.8964136_f32, 0.89827543_f32, 0.9001392_f32, 0.9020053_f32, 0.90387344_f32, 0.90574366_f32, 0.9076161_f32,
    0.9094905_f32, 0.91136724_f32, 0.91324604_f32, 0.91512686_f32, 0.91700995_f32, 0.9188951_f32, 0.9207823_f32, 0.9226718_f32,
    0.9245634_f32, 0.926457_f32, 0.92835283_f32, 0.9302507_f32, 0.93215084_f32, 0.93405306_f32, 0.9359574_f32, 0.9378639_f32,
    0.93977255_f32, 0.9416832_f32, 0.9435961_f32, 0.94551104_f32, 0.9474282_f32, 0.94934756_f32, 0.9512689_f32, 0.9531925_f32,
    0.95511824_f32, 0.957046_f32, 0.95897603_f32, 0.96090806_f32, 0.96284235_f32, 0.9647788_f32, 0.9667172_f32, 0.9686579_f32,
    0.9706008_f32, 0.9725456_f32, 0.9744928_f32, 0.9764419_f32, 0.9783933_f32, 0.9803469_f32, 0.9823025_f32, 0.9842603_f32,
    0.98622036_f32, 0.98818237_f32, 0.99014664_f32, 0.99211293_f32, 0.9940815_f32, 0.99605227_f32, 0.998025_f32, 1.0_f32,
];

const PQ_EOTF_U10: [f32; 1024] = [
    0.0_f32, 4.042272e-9_f32, 1.31113715e-8_f32, 2.6236826e-8_f32, 4.3151495e-8_f32, 6.374689e-8_f32, 8.7982386e-8_f32, 1.1585362e-7_f32,
    1.4737819e-7_f32, 1.8258818e-7_f32, 2.2152587e-7_f32, 2.6424098e-7_f32, 3.1078906e-7_f32, 3.612302e-7_f32, 4.1562822e-7_f32, 4.7405e-7_f32,
    5.365652e-7_f32, 6.0324584e-7_f32, 6.741657e-7_f32, 7.4940095e-7_f32, 8.29029e-7_f32, 9.131292e-7_f32, 1.0017822e-6_f32, 1.0950702e-6_f32,
    1.1930764e-6_f32, 1.295886e-6_f32, 1.4035847e-6_f32, 1.51626e-6_f32, 1.634e-6_f32, 1.7568948e-6_f32, 1.8850346e-6_f32, 2.0185119e-6_f32,
    2.1574192e-6_f32, 2.3018508e-6_f32, 2.451903e-6_f32, 2.6076705e-6_f32, 2.7692515e-6_f32, 2.936745e-6_f32, 3.1102509e-6_f32, 3.289869e-6_f32,
    3.475702e-6_f32, 3.6678525e-6_f32, 3.866426e-6_f32, 4.0715263e-6_f32, 4.28326e-6_f32, 4.5017355e-6_f32, 4.727062e-6_f32, 4.9593473e-6_f32,
    5.198704e-6_f32, 5.445244e-6_f32, 5.699082e-6_f32, 5.9603303e-6_f32, 6.2291056e-6_f32, 6.505525e-6_f32, 6.789708e-6_f32, 7.081772e-6_f32,
    7.381838e-6_f32, 7.690029e-6_f32, 8.006467e-6_f32, 8.331277e-6_f32, 8.664585e-6_f32, 9.006517e-6_f32, 9.357203e-6_f32, 9.71677e-6_f32,
    1.0085351e-5_f32, 1.0463077e-5_f32, 1.0850082e-5_f32, 1.1246501e-5_f32, 1.1652473e-5_f32, 1.2068131e-5_f32, 1.2493614e-5_f32, 1.2929066e-5_f32,
    1.3374626e-5_f32, 1.3830439e-5_f32, 1.4296648e-5_f32, 1.4773401e-5_f32, 1.5260848e-5_f32, 1.5759131e-5_f32, 1.6268405e-5_f32, 1.6788821e-5_f32,
    1.7320534e-5_f32, 1.7863696e-5_f32, 1.8418466e-5_f32, 1.8985003e-5_f32, 1.956347e-5_f32, 2.0154019e-5_f32, 2.0756817e-5_f32, 2.137203e-5_f32,
    2.1999824e-5_f32, 2.2640366e-5_f32, 2.3293824e-5_f32, 2.3960372e-5_f32, 2.4640187e-5_f32, 2.5333431e-5_f32, 2.6040289e-5_f32, 2.6760936e-5_f32,
    2.7495553e-5_f32, 2.824432e-5_f32, 2.900742e-5_f32, 2.978504e-5_f32, 3.0577372e-5_f32, 3.1384592e-5_f32, 3.22069e-5_f32, 3.3044482e-5_f32,
    3.3897533e-5_f32, 3.4766254e-5_f32, 3.565084e-5_f32, 3.6551486e-5_f32, 3.746841e-5_f32, 3.8401795e-5_f32, 3.9351857e-5_f32, 4.03188e-5_f32,
    4.1302836e-5_f32, 4.230418e-5_f32, 4.3323038e-5_f32, 4.435963e-5_f32, 4.541418e-5_f32, 4.6486897e-5_f32, 4.7578007e-5_f32, 4.8687732e-5_f32,
    4.9816303e-5_f32, 5.0963943e-5_f32, 5.213089e-5_f32, 5.331737e-5_f32, 5.452363e-5_f32, 5.5749886e-5_f32, 5.6996392e-5_f32, 5.8263384e-5_f32,
    5.9551112e-5_f32, 6.0859817e-5_f32, 6.218975e-5_f32, 6.354116e-5_f32, 6.4914304e-5_f32, 6.630944e-5_f32, 6.772682e-5_f32, 6.916671e-5_f32,
    7.062939e-5_f32, 7.211508e-5_f32, 7.3624076e-5_f32, 7.515665e-5_f32, 7.671306e-5_f32, 7.829361e-5_f32, 7.989856e-5_f32, 8.152818e-5_f32,
    8.318278e-5_f32, 8.486262e-5_f32, 8.656801e-5_f32, 8.829923e-5_f32, 9.005659e-5_f32, 9.184036e-5_f32, 9.365086e-5_f32, 9.548839e-5_f32,
    9.735327e-5_f32, 9.924578e-5_f32, 0.00010116623_f32, 0.00010311496_f32, 0.00010509226_f32, 0.00010709847_f32, 0.00010913391_f32, 0.0001111989_f32,
    0.00011329376_f32, 0.00011541885_f32, 0.000117574484_f32, 0.000119761_f32, 0.00012197875_f32, 0.00012422807_f32, 0.00012650932_f32, 0.00012882282_f32,
    0.000131169_f32, 0.00013354812_f32, 0.00013596058_f32, 0.00013840676_f32, 0.000140887_f32, 0.0001434017_f32, 0.00014595121_f32, 0.00014853592_f32,
    0.00015115621_f32, 0.00015381246_f32, 0.00015650508_f32, 0.00015923442_f32, 0.0001620009_f32, 0.00016480492_f32, 0.00016764688_f32, 0.00017052719_f32,
    0.00017344629_f32, 0.00017640452_f32, 0.00017940233_f32, 0.00018244016_f32, 0.00018551841_f32, 0.00018863751_f32, 0.00019179792_f32, 0.00019500006_f32,
    0.00019824438_f32, 0.0002015313_f32, 0.00020486128_f32, 0.0002082348_f32, 0.00021165228_f32, 0.0002151142_f32, 0.000218621_f32, 0.0002221732_f32,
    0.00022577128_f32, 0.00022941563_f32, 0.00023310678_f32, 0.00023684524_f32, 0.00024063146_f32, 0.00024446598_f32, 0.00024834924_f32, 0.0002522818_f32,
    0.00025626417_f32, 0.00026029683_f32, 0.0002643803_f32, 0.00026851514_f32, 0.00027270184_f32, 0.00027694093_f32, 0.000281233_f32, 0.0002855785_f32,
    0.00028997814_f32, 0.0002944323_f32, 0.0002989416_f32, 0.00030350656_f32, 0.00030812784_f32, 0.00031280593_f32, 0.00031754145_f32, 0.00032233496_f32,
    0.00032718704_f32, 0.00033209834_f32, 0.0003370694_f32, 0.00034210083_f32, 0.00034719324_f32, 0.00035234727_f32, 0.00035756352_f32, 0.0003628426_f32,
    0.00036818525_f32, 0.00037359196_f32, 0.0003790634_f32, 0.00038460025_f32, 0.00039020315_f32, 0.00039587278_f32, 0.00040160978_f32, 0.00040741483_f32,
    0.00041328862_f32, 0.0004192318_f32, 0.00042524512_f32, 0.00043132922_f32, 0.0004374848_f32, 0.0004437126_f32, 0.00045001332_f32, 0.00045638767_f32,
    0.0004628365_f32, 0.00046936033_f32, 0.00047596_f32, 0.00048263624_f32, 0.0004893898_f32, 0.00049622153_f32, 0.00050313206_f32, 0.0005101222_f32,
    0.0005171928_f32, 0.0005243446_f32, 0.00053157844_f32, 0.000538895_f32, 0.0005462952_f32, 0.0005537798_f32, 0.0005613497_f32, 0.0005690056_f32,
    0.00057674845_f32, 0.000584579_f32, 0.00059249817_f32, 0.00060050684_f32, 0.0006086058_f32, 0.00061679597_f32, 0.0006250782_f32, 0.0006334534_f32,
    0.00064192276_f32, 0.0006504866_f32, 0.0006591462_f32, 0.0006679023_f32, 0.000676756_f32, 0.0006857082_f32, 0.0006947598_f32, 0.0007039117_f32,
    0.000713165_f32, 0.0007225206_f32, 0.0007319795_f32, 0.00074154267_f32, 0.0007512111_f32, 0.0007609858_f32, 0.00077086774_f32, 0.0007808581_f32,
    0.0007909577_f32, 0.00080116774_f32, 0.00081148924_f32, 0.0008219232_f32, 0.0008324707_f32, 0.00084313285_f32, 0.00085391075_f32, 0.0008648055_f32,
    0.00087581814_f32, 0.0008869498_f32, 0.00089820166_f32, 0.00090957485_f32, 0.00092107046_f32, 0.0009326897_f32, 0.00094443373_f32, 0.0009563037_f32,
    0.00096830114_f32, 0.0009804266_f32, 0.0009926816_f32, 0.0010050673_f32, 0.0010175849_f32, 0.0010302359_f32, 0.0010430213_f32, 0.0010559425_f32,
    0.0010690006_f32, 0.0010821971_f32, 0.001095533_f32, 0.00110901_f32, 0.001122629_f32, 0.0011363917_f32, 0.0011502992_f32, 0.0011643529_f32,
    0.0011785541_f32, 0.0011929044_f32, 0.001207405_f32, 0.0012220574_f32, 0.0012368629_f32, 0.0012518229_f32, 0.001266939_f32, 0.0012822124_f32,
    0.0012976449_f32, 0.0013132377_f32, 0.0013289924_f32, 0.0013449105_f32, 0.0013609935_f32, 0.0013772429_f32, 0.0013936602_f32, 0.0014102471_f32,
    0.0014270054_f32, 0.0014439359_f32, 0.0014610407_f32, 0.0014783214_f32, 0.0014957794_f32, 0.0015134166_f32, 0.0015312345_f32, 0.0015492348_f32,
    0.0015674193_f32, 0.0015857894_f32, 0.001604347_f32, 0.001623094_f32, 0.0016420317_f32, 0.0016611621_f32, 0.0016804871_f32, 0.0017000083_f32,
    0.0017197274_f32, 0.0017396464_f32, 0.0017597672_f32, 0.0017800914_f32, 0.0018006209_f32, 0.0018213578_f32, 0.0018423038_f32, 0.0018634608_f32,
    0.0018848308_f32, 0.0019064157_f32, 0.0019282175_f32, 0.0019502381_f32, 0.0019724795_f32, 0.001994944_f32, 0.002017633_f32, 0.0020405492_f32,
    0.0020636949_f32, 0.002087071_f32, 0.0021106806_f32, 0.002134525_f32, 0.0021586071_f32, 0.0021829286_f32, 0.002207492_f32, 0.0022322992_f32,
    0.0022573525_f32, 0.0022826542_f32, 0.0023082066_f32, 0.0023340117_f32, 0.0023600722_f32, 0.00238639_f32, 0.0024129676_f32, 0.0024398074_f32,
    0.0024669117_f32, 0.0024942828_f32, 0.0025219233_f32, 0.0025498355_f32, 0.002578022_f32, 0.0026064848_f32, 0.002635227_f32, 0.0026642508_f32,
    0.0026935588_f32, 0.0027231537_f32, 0.0027530377_f32, 0.0027832137_f32, 0.0028136843_f32, 0.002844452_f32, 0.0028755197_f32, 0.00290689_f32,
    0.0029385663_f32, 0.0029705497_f32, 0.0030028438_f32, 0.0030354518_f32, 0.0030683759_f32, 0.0031016192_f32, 0.0031351845_f32, 0.003169075_f32,
    0.0032032933_f32, 0.0032378423_f32, 0.003272725_f32, 0.0033079444_f32, 0.0033435037_f32, 0.0033794057_f32, 0.0034156537_f32, 0.0034522505_f32,
    0.0034891993_f32, 0.0035265035_f32, 0.0035641657_f32, 0.0036021897_f32, 0.0036405786_f32, 0.0036793354_f32, 0.0037184635_f32, 0.003757966_f32,
    0.0037978468_f32, 0.0038381089_f32, 0.0038787555_f32, 0.0039197905_f32, 0.003961217_f32, 0.0040030386_f32, 0.0040452587_f32, 0.004087881_f32,
    0.00413091_f32, 0.004174348_f32, 0.0042181984_f32, 0.004262465_f32, 0.0043071522_f32, 0.0043522636_f32, 0.004397803_f32, 0.004443774_f32,
    0.0044901804_f32, 0.004537026_f32, 0.004584315_f32, 0.0046320506_f32, 0.0046802377_f32, 0.0047288802_f32, 0.0047779814_f32, 0.004827546_f32,
    0.004877578_f32, 0.0049280813_f32, 0.0049790605_f32, 0.0050305193_f32, 0.005082462_f32, 0.005134893_f32, 0.0051878174_f32, 0.005241238_f32,
    0.0052951607_f32, 0.005349589_f32, 0.0054045278_f32, 0.005459981_f32, 0.005515954_f32, 0.005572451_f32, 0.0056294766_f32, 0.005687035_f32,
    0.005745134_f32, 0.0058037736_f32, 0.0058629606_f32, 0.0059227003_f32, 0.005982997_f32, 0.0060438556_f32, 0.006105282_f32, 0.00616728_f32,
    0.006229855_f32, 0.0062930128_f32, 0.0063567576_f32, 0.006421095_f32, 0.0064860308_f32, 0.006551569_f32, 0.0066177156_f32, 0.006684476_f32,
    0.006751856_f32, 0.00681986_f32, 0.0068884944_f32, 0.0069577643_f32, 0.0070276754_f32, 0.0070982333_f32, 0.0071694436_f32, 0.007241313_f32,
    0.0073138457_f32, 0.0073870486_f32, 0.007460927_f32, 0.007535488_f32, 0.007610736_f32, 0.0076866783_f32, 0.00776332_f32, 0.007840669_f32,
    0.007918731_f32, 0.00799751_f32, 0.008077014_f32, 0.008157249_f32, 0.0082382215_f32, 0.008319939_f32, 0.008402406_f32, 0.008485631_f32,
    0.00856962_f32, 0.008654378_f32, 0.008739916_f32, 0.008826236_f32, 0.008913348_f32, 0.009001258_f32, 0.009089974_f32, 0.009179501_f32,
    0.009269847_f32, 0.00936102_f32, 0.009453027_f32, 0.009545874_f32, 0.0096395705_f32, 0.009734122_f32, 0.009829537_f32, 0.009925823_f32,
    0.010022988_f32, 0.010121039_f32, 0.010219984_f32, 0.010319831_f32, 0.010420587_f32, 0.010522261_f32, 0.010624861_f32, 0.010728396_f32,
    0.010832872_f32, 0.010938299_f32, 0.011044684_f32, 0.0111520365_f32, 0.011260364_f32, 0.011369676_f32, 0.011479982_f32, 0.011591288_f32,
    0.011703605_f32, 0.011816941_f32, 0.011931305_f32, 0.012046706_f32, 0.012163154_f32, 0.012280656_f32, 0.012399224_f32, 0.012518864_f32,
    0.012639596_f32, 0.012761413_f32, 0.012884333_f32, 0.0130083645_f32, 0.013133518_f32, 0.013259804_f32, 0.01338723_f32, 0.013515809_f32,
    0.013645549_f32, 0.013776461_f32, 0.013908555_f32, 0.014041841_f32, 0.0141763305_f32, 0.014312034_f32, 0.014448961_f32, 0.014587123_f32,
    0.01472653_f32, 0.014867194_f32, 0.015009126_f32, 0.015152336_f32, 0.015296836_f32, 0.015442639_f32, 0.015589752_f32, 0.015738191_f32,
    0.015887965_f32, 0.016039087_f32, 0.016191568_f32, 0.016345419_f32, 0.016500654_f32, 0.016657285_f32, 0.016815323_f32, 0.01697478_f32,
    0.017135672_f32, 0.017298007_f32, 0.017461801_f32, 0.017627064_f32, 0.01779381_f32, 0.017962053_f32, 0.018131806_f32, 0.01830308_f32,
    0.018475892_f32, 0.018650252_f32, 0.018826175_f32, 0.019003676_f32, 0.019182768_f32, 0.019363463_f32, 0.019545777_f32, 0.019729724_f32,
    0.019915318_f32, 0.020102575_f32, 0.020291507_f32, 0.02048213_f32, 0.02067446_f32, 0.02086851_f32, 0.021064296_f32, 0.021261832_f32,
    0.021461137_f32, 0.021662222_f32, 0.021865105_f32, 0.022069803_f32, 0.022276329_f32, 0.0224847_f32, 0.022694934_f32, 0.022907045_f32,
    0.023121065_f32, 0.023336982_f32, 0.023554828_f32, 0.023774618_f32, 0.02399637_f32, 0.024220102_f32, 0.024445832_f32, 0.024673574_f32,
    0.02490335_f32, 0.025135174_f32, 0.025369067_f32, 0.025605045_f32, 0.025843129_f32, 0.026083335_f32, 0.026325684_f32, 0.026570192_f32,
    0.02681688_f32, 0.027065767_f32, 0.027316872_f32, 0.027570216_f32, 0.027825816_f32, 0.028083693_f32, 0.028343868_f32, 0.028606359_f32,
    0.02887119_f32, 0.029138377_f32, 0.029407946_f32, 0.029679915_f32, 0.029954305_f32, 0.030231137_f32, 0.030510433_f32, 0.030792218_f32,
    0.031076508_f32, 0.03136333_f32, 0.031652704_f32, 0.03194465_f32, 0.0322392_f32, 0.03253637_f32, 0.03283618_f32, 0.033138655_f32,
    0.033443827_f32, 0.03375171_f32, 0.034062333_f32, 0.034375716_f32, 0.03469189_f32, 0.035010874_f32, 0.035332695_f32, 0.035657376_f32,
    0.035984945_f32, 0.036315426_f32, 0.036648847_f32, 0.036985233_f32, 0.037324607_f32, 0.037667_f32, 0.038012438_f32, 0.038360942_f32,
    0.038712546_f32, 0.039067276_f32, 0.03942516_f32, 0.039786223_f32, 0.040150497_f32, 0.040518004_f32, 0.040888783_f32, 0.041262854_f32,
    0.041640274_f32, 0.042021025_f32, 0.04240516_f32, 0.042792708_f32, 0.0431837_f32, 0.043578167_f32, 0.04397614_f32, 0.044377647_f32,
    0.044782724_f32, 0.0451914_f32, 0.045603707_f32, 0.04601968_f32, 0.04643935_f32, 0.046862748_f32, 0.047289908_f32, 0.04772087_f32,
    0.048155654_f32, 0.048594303_f32, 0.049036853_f32, 0.049483337_f32, 0.049933787_f32, 0.05038824_f32, 0.050846733_f32, 0.051309302_f32,
    0.05177598_f32, 0.05224681_f32, 0.05272182_f32, 0.053201057_f32, 0.05368455_f32, 0.054172345_f32, 0.054664474_f32, 0.055160977_f32,
    0.055661898_f32, 0.05616727_f32, 0.056677137_f32, 0.057191536_f32, 0.05771051_f32, 0.058234096_f32, 0.05876234_f32, 0.059295285_f32,
    0.059832968_f32, 0.060375433_f32, 0.060922723_f32, 0.061474882_f32, 0.06203195_f32, 0.06259398_f32, 0.06316101_f32, 0.06373308_f32,
    0.06431024_f32, 0.06489254_f32, 0.06548002_f32, 0.06607273_f32, 0.066670716_f32, 0.06727403_f32, 0.0678827_f32, 0.0684968_f32,
    0.06911637_f32, 0.06974145_f32, 0.0703721_f32, 0.07100836_f32, 0.07165029_f32, 0.072297946_f32, 0.07295136_f32, 0.073610604_f32,
    0.074275754_f32, 0.0749468_f32, 0.07562382_f32, 0.07630687_f32, 0.07699601_f32, 0.0776913_f32, 0.07839279_f32, 0.07910053_f32,
    0.079814576_f32, 0.080534995_f32, 0.081261836_f32, 0.08199517_f32, 0.08273503_f32, 0.0834815_f32, 0.08423463_f32, 0.08499448_f32,
    0.085761115_f32, 0.08653459_f32, 0.08731497_f32, 0.088102326_f32, 0.0888967_f32, 0.08969817_f32, 0.09050681_f32, 0.09132267_f32,
    0.09214581_f32, 0.09297631_f32, 0.09381423_f32, 0.09465964_f32, 0.09551261_f32, 0.09637321_f32, 0.0972415_f32, 0.09811755_f32,
    0.09900144_f32, 0.099893235_f32, 0.10079301_f32, 0.10170084_f32, 0.102616794_f32, 0.10354094_f32, 0.10447337_f32, 0.10541414_f32,
    0.106363334_f32, 0.10732104_f32, 0.10828731_f32, 0.10926225_f32, 0.11024592_f32, 0.11123841_f32, 0.11223979_f32, 0.11325016_f32,
    0.11426958_f32, 0.115298145_f32, 0.116335936_f32, 0.11738304_f32, 0.11843954_f32, 0.11950552_f32, 0.12058107_f32, 0.121666275_f32,
    0.12276122_f32, 0.12386601_f32, 0.12498072_f32, 0.12610544_f32, 0.12724027_f32, 0.1283853_f32, 0.12954064_f32, 0.13070635_f32,
    0.13188262_f32, 0.1330694_f32, 0.13426685_f32, 0.13547508_f32, 0.1366942_f32, 0.13792428_f32, 0.13916545_f32, 0.14041777_f32,
    0.1416814_f32, 0.1429564_f32, 0.1442429_f32, 0.14554098_f32, 0.14685078_f32, 0.14817238_f32, 0.14950591_f32, 0.15085147_f32,
    0.15220916_f32, 0.15357912_f32, 0.15496144_f32, 0.15635625_f32, 0.15776365_f32, 0.15918376_f32, 0.1606167_f32, 0.1620626_f32,
    0.16352156_f32, 0.16499372_f32, 0.1664792_f32, 0.16797811_f32, 0.16949059_f32, 0.17101675_f32, 0.17255674_f32, 0.17411067_f32,
    0.17567867_f32, 0.17726088_f32, 0.17885742_f32, 0.18046844_f32, 0.18209407_f32, 0.18373443_f32, 0.18538967_f32, 0.18705994_f32,
    0.18874536_f32, 0.19044608_f32, 0.19216225_f32, 0.19389401_f32, 0.1956415_f32, 0.19740486_f32, 0.19918427_f32, 0.20097984_f32,
    0.20279175_f32, 0.20462014_f32, 0.20646517_f32, 0.208327_f32, 0.21020576_f32, 0.21210165_f32, 0.21401481_f32, 0.21594541_f32,
    0.21789359_f32, 0.21985954_f32, 0.22184342_f32, 0.2238454_f32, 0.22586565_f32, 0.22790435_f32, 0.22996165_f32, 0.23203774_f32,
    0.23413293_f32, 0.23624714_f32, 0.23838067_f32, 0.24053372_f32, 0.24270646_f32, 0.24489908_f32, 0.24711177_f32, 0.2493447_f32,
    0.25159812_f32, 0.25387216_f32, 0.25616702_f32, 0.25848293_f32, 0.26082006_f32, 0.26317865_f32, 0.26555887_f32, 0.26796094_f32,
    0.27038506_f32, 0.27283144_f32, 0.27530032_f32, 0.27779186_f32, 0.2803063_f32, 0.2828439_f32, 0.2854048_f32, 0.28798926_f32,
    0.29059753_f32, 0.29322982_f32, 0.29588637_f32, 0.29856735_f32, 0.30127308_f32, 0.30400375_f32, 0.3067596_f32, 0.30954087_f32,
    0.3123478_f32, 0.31518066_f32, 0.3180397_f32, 0.32092512_f32, 0.32383722_f32, 0.32677627_f32, 0.32974246_f32, 0.3327361_f32,
    0.33575746_f32, 0.3388068_f32, 0.34188437_f32, 0.34499046_f32, 0.34812534_f32, 0.35128927_f32, 0.35448256_f32, 0.35770544_f32,
    0.36095828_f32, 0.3642413_f32, 0.36755484_f32, 0.37089914_f32, 0.37427455_f32, 0.37768131_f32, 0.3811198_f32, 0.38459027_f32,
    0.38809305_f32, 0.39162844_f32, 0.39519677_f32, 0.39879838_f32, 0.40243354_f32, 0.40610263_f32, 0.40980592_f32, 0.4135438_f32,
    0.4173168_f32, 0.42112482_f32, 0.42496845_f32, 0.42884797_f32, 0.43276381_f32, 0.43671626_f32, 0.44070572_f32, 0.44473255_f32,
    0.44879708_f32, 0.4528997_f32, 0.45704076_f32, 0.46122068_f32, 0.4654398_f32, 0.46969855_f32, 0.47399727_f32, 0.47833636_f32,
    0.48271626_f32, 0.48713732_f32, 0.49159995_f32, 0.4961046_f32, 0.5006516_f32, 0.50524145_f32, 0.5098746_f32, 0.51455134_f32,
    0.5192722_f32, 0.5240376_f32, 0.52884793_f32, 0.53370374_f32, 0.5386054_f32, 0.54355335_f32, 0.54854804_f32, 0.55359006_f32,
    0.5586797_f32, 0.56381756_f32, 0.56900406_f32, 0.57423973_f32, 0.579525_f32, 0.5848604_f32, 0.5902464_f32, 0.5956835_f32,
    0.6011722_f32, 0.6067131_f32, 0.61230665_f32, 0.61795336_f32, 0.62365377_f32, 0.6294085_f32, 0.6352179_f32, 0.64108276_f32,
    0.6470034_f32, 0.65298057_f32, 0.6590147_f32, 0.6651064_f32, 0.6712563_f32, 0.67746496_f32, 0.6837329_f32, 0.6900608_f32,
    0.69644916_f32, 0.70289874_f32, 0.70941_f32, 0.7159837_f32, 0.7226203_f32, 0.7293206_f32, 0.7360851_f32, 0.7429146_f32,
    0.74981004_f32, 0.7567713_f32, 0.7637995_f32, 0.7708953_f32, 0.7780593_f32, 0.78529227_f32, 0.7925949_f32, 0.7999679_f32,
    0.8074119_f32, 0.81492776_f32, 0.8225161_f32, 0.83017766_f32, 0.8379133_f32, 0.8457236_f32, 0.8536095_f32, 0.8615716_f32,
    0.86961085_f32, 0.87772787_f32, 0.8859235_f32, 0.8941986_f32, 0.902554_f32, 0.91099036_f32, 0.9195087_f32, 0.9281097_f32,
    0.93679434_f32, 0.9455634_f32, 0.95441777_f32, 0.9633583_f32, 0.9723859_f32, 0.9815014_f32, 0.99070585_f32, 1.0_f32,
];

const HLG_EOTF_U10: [f32; 1024] = [
    0.0_f32, 3.1851323e-7_f32, 1.2740529e-6_f32, 2.866619e-6_f32, 5.0962117e-6_f32, 7.962831e-6_f32, 1.1466476e-5_f32, 1.560715e-5_f32,
    2.0384847e-5_f32, 2.579957e-5_f32, 3.1851323e-5_f32, 3.85401e-5_f32, 4.5865905e-5_f32, 5.382874e-5_f32, 6.24286e-5_f32, 7.1665476e-5_f32,
    8.153939e-5_f32, 9.205033e-5_f32, 0.00010319828_f32, 0.00011498329_f32, 0.00012740529_f32, 0.00014046436_f32, 0.0001541604_f32, 0.00016849353_f32,
    0.00018346362_f32, 0.00019907078_f32, 0.00021531495_f32, 0.00023219617_f32, 0.0002497144_f32, 0.00026786965_f32, 0.0002866619_f32, 0.00030609124_f32,
    0.00032615755_f32, 0.00034686088_f32, 0.00036820132_f32, 0.00039017873_f32, 0.00041279313_f32, 0.00043604462_f32, 0.00045993316_f32, 0.00048445864_f32,
    0.00050962117_f32, 0.0005354207_f32, 0.0005618574_f32, 0.00058893097_f32, 0.0006166416_f32, 0.00064498925_f32, 0.0006739741_f32, 0.00070359575_f32,
    0.0007338545_f32, 0.00076475024_f32, 0.00079628313_f32, 0.00082845293_f32, 0.0008612598_f32, 0.00089470367_f32, 0.00092878466_f32, 0.00096350256_f32,
    0.0009988575_f32, 0.0010348494_f32, 0.0010714786_f32, 0.0011087445_f32, 0.0011466476_f32, 0.0011851877_f32, 0.001224365_f32, 0.001264179_f32,
    0.0013046302_f32, 0.0013457184_f32, 0.0013874435_f32, 0.0014298059_f32, 0.0014728053_f32, 0.0015164417_f32, 0.0015607149_f32, 0.0016056253_f32,
    0.0016511725_f32, 0.0016973569_f32, 0.0017441785_f32, 0.0017916368_f32, 0.0018397326_f32, 0.0018884651_f32, 0.0019378345_f32, 0.0019878412_f32,
    0.0020384847_f32, 0.0020897652_f32, 0.002141683_f32, 0.0021942374_f32, 0.0022474297_f32, 0.0023012583_f32, 0.0023557239_f32, 0.0024108267_f32,
    0.0024665664_f32, 0.0025229433_f32, 0.002579957_f32, 0.002637608_f32, 0.0026958964_f32, 0.0027548212_f32, 0.002814383_f32, 0.002874582_f32,
    0.002935418_f32, 0.0029968908_f32, 0.003059001_f32, 0.0031217479_f32, 0.0031851325_f32, 0.0032491535_f32, 0.0033138117_f32, 0.0033791068_f32,
    0.0034450393_f32, 0.0035116083_f32, 0.0035788147_f32, 0.0036466578_f32, 0.0037151386_f32, 0.0037842558_f32, 0.0038540103_f32, 0.0039244015_f32,
    0.00399543_f32, 0.0040670955_f32, 0.0041393978_f32, 0.004212337_f32, 0.0042859144_f32, 0.0043601277_f32, 0.004434978_f32, 0.004510466_f32,
    0.0045865905_f32, 0.0046633524_f32, 0.004740751_f32, 0.0048187864_f32, 0.00489746_f32, 0.0049767694_f32, 0.005056716_f32, 0.0051373_f32,
    0.0052185208_f32, 0.0053003784_f32, 0.0053828736_f32, 0.0054660053_f32, 0.005549774_f32, 0.00563418_f32, 0.0057192235_f32, 0.0058049033_f32,
    0.005891221_f32, 0.005978175_f32, 0.006065767_f32, 0.0061539947_f32, 0.0062428596_f32, 0.006332362_f32, 0.006422501_f32, 0.006513277_f32,
    0.00660469_f32, 0.0066967406_f32, 0.0067894277_f32, 0.006882752_f32, 0.006976714_f32, 0.007071312_f32, 0.0071665472_f32, 0.0072624194_f32,
    0.0073589305_f32, 0.007456077_f32, 0.0075538605_f32, 0.007652281_f32, 0.007751338_f32, 0.0078510335_f32, 0.007951365_f32, 0.008052333_f32,
    0.008153939_f32, 0.008256181_f32, 0.008359061_f32, 0.008462577_f32, 0.008566732_f32, 0.008671522_f32, 0.00877695_f32, 0.008883015_f32,
    0.008989719_f32, 0.009097057_f32, 0.009205033_f32, 0.009313646_f32, 0.0094228955_f32, 0.009532782_f32, 0.009643307_f32, 0.009754468_f32,
    0.009866266_f32, 0.009978701_f32, 0.010091773_f32, 0.010205482_f32, 0.010319828_f32, 0.010434811_f32, 0.010550432_f32, 0.010666688_f32,
    0.010783586_f32, 0.010901116_f32, 0.011019285_f32, 0.01113809_f32, 0.011257532_f32, 0.011377611_f32, 0.011498328_f32, 0.011619681_f32,
    0.011741672_f32, 0.0118643_f32, 0.011987563_f32, 0.012111465_f32, 0.012236004_f32, 0.012361179_f32, 0.0124869915_f32, 0.012613442_f32,
    0.01274053_f32, 0.012868254_f32, 0.012996614_f32, 0.013125612_f32, 0.013255247_f32, 0.013385519_f32, 0.013516427_f32, 0.013647974_f32,
    0.013780157_f32, 0.013912976_f32, 0.014046433_f32, 0.014180527_f32, 0.014315259_f32, 0.0144506255_f32, 0.014586631_f32, 0.014723274_f32,
    0.014860555_f32, 0.01499847_f32, 0.015137023_f32, 0.015276213_f32, 0.015416041_f32, 0.015556506_f32, 0.015697606_f32, 0.015839344_f32,
    0.01598172_f32, 0.01612473_f32, 0.016268382_f32, 0.016412668_f32, 0.016557591_f32, 0.016703151_f32, 0.016849348_f32, 0.016996184_f32,
    0.017143657_f32, 0.017291766_f32, 0.01744051_f32, 0.017589895_f32, 0.017739912_f32, 0.01789057_f32, 0.018041864_f32, 0.018193794_f32,
    0.018346362_f32, 0.018499566_f32, 0.01865341_f32, 0.018807886_f32, 0.018963004_f32, 0.019118756_f32, 0.019275146_f32, 0.019432172_f32,
    0.01958984_f32, 0.01974814_f32, 0.019907078_f32, 0.020066652_f32, 0.020226864_f32, 0.020387715_f32, 0.0205492_f32, 0.020711323_f32,
    0.020874083_f32, 0.02103748_f32, 0.021201514_f32, 0.021366186_f32, 0.021531494_f32, 0.02169744_f32, 0.021864021_f32, 0.02203124_f32,
    0.022199096_f32, 0.02236759_f32, 0.02253672_f32, 0.022706488_f32, 0.022876894_f32, 0.023047933_f32, 0.023219613_f32, 0.023391927_f32,
    0.023564884_f32, 0.023738476_f32, 0.0239127_f32, 0.024087565_f32, 0.024263067_f32, 0.024439203_f32, 0.024615979_f32, 0.024793388_f32,
    0.024971439_f32, 0.025150126_f32, 0.025329448_f32, 0.025509408_f32, 0.025690004_f32, 0.025871238_f32, 0.026053108_f32, 0.026235618_f32,
    0.02641876_f32, 0.026602544_f32, 0.026786963_f32, 0.026972018_f32, 0.02715771_f32, 0.02734404_f32, 0.027531007_f32, 0.027718613_f32,
    0.027906856_f32, 0.028095732_f32, 0.028285248_f32, 0.028475398_f32, 0.028666189_f32, 0.028857613_f32, 0.029049678_f32, 0.02924238_f32,
    0.029435722_f32, 0.029629694_f32, 0.029824307_f32, 0.030019557_f32, 0.030215442_f32, 0.030411964_f32, 0.030609123_f32, 0.03080692_f32,
    0.031005353_f32, 0.031204425_f32, 0.031404134_f32, 0.031604476_f32, 0.03180546_f32, 0.032007076_f32, 0.032209333_f32, 0.032412227_f32,
    0.032615755_f32, 0.032819923_f32, 0.033024725_f32, 0.033230167_f32, 0.033436242_f32, 0.03364296_f32, 0.03385031_f32, 0.0340583_f32,
    0.034266926_f32, 0.034476187_f32, 0.03468609_f32, 0.034896627_f32, 0.0351078_f32, 0.03531961_f32, 0.03553206_f32, 0.035745144_f32,
    0.035958875_f32, 0.036173232_f32, 0.03638823_f32, 0.03660386_f32, 0.036820132_f32, 0.03703704_f32, 0.037254583_f32, 0.037472766_f32,
    0.037691582_f32, 0.03791104_f32, 0.03813113_f32, 0.03835186_f32, 0.038573228_f32, 0.03879523_f32, 0.03901787_f32, 0.039241146_f32,
    0.039465062_f32, 0.039689615_f32, 0.039914805_f32, 0.04014063_f32, 0.040367093_f32, 0.040594194_f32, 0.04082193_f32, 0.041050304_f32,
    0.041279312_f32, 0.04150896_f32, 0.041739244_f32, 0.041970167_f32, 0.042201728_f32, 0.04243392_f32, 0.042666752_f32, 0.042900223_f32,
    0.043134343_f32, 0.043369085_f32, 0.043604463_f32, 0.043840483_f32, 0.04407714_f32, 0.04431443_f32, 0.04455236_f32, 0.044790924_f32,
    0.04503013_f32, 0.045269966_f32, 0.045510445_f32, 0.04575156_f32, 0.045993313_f32, 0.0462357_f32, 0.046478722_f32, 0.046722386_f32,
    0.046966687_f32, 0.04721162_f32, 0.0474572_f32, 0.047703404_f32, 0.047950253_f32, 0.048197743_f32, 0.04844586_f32, 0.04869462_f32,
    0.048944015_f32, 0.04919405_f32, 0.049444716_f32, 0.049696025_f32, 0.049947966_f32, 0.050200548_f32, 0.050453767_f32, 0.050707623_f32,
    0.05096212_f32, 0.051217247_f32, 0.051473018_f32, 0.051729422_f32, 0.051986456_f32, 0.052244138_f32, 0.05250245_f32, 0.052761402_f32,
    0.053020988_f32, 0.053281214_f32, 0.053542078_f32, 0.053803574_f32, 0.054065708_f32, 0.054328486_f32, 0.054591894_f32, 0.054855943_f32,
    0.05512063_f32, 0.055385947_f32, 0.055651903_f32, 0.0559185_f32, 0.056185734_f32, 0.0564536_f32, 0.05672211_f32, 0.056991253_f32,
    0.057261035_f32, 0.05753145_f32, 0.057802502_f32, 0.058074195_f32, 0.058346525_f32, 0.058619488_f32, 0.058893096_f32, 0.05916733_f32,
    0.05944222_f32, 0.05971773_f32, 0.05999388_f32, 0.060270667_f32, 0.060548093_f32, 0.060826156_f32, 0.061104853_f32, 0.06138419_f32,
    0.061664164_f32, 0.06194477_f32, 0.062226024_f32, 0.062507905_f32, 0.06279042_f32, 0.06307358_f32, 0.063357376_f32, 0.06364181_f32,
    0.06392688_f32, 0.06421258_f32, 0.06449892_f32, 0.064785905_f32, 0.06507353_f32, 0.065361775_f32, 0.06565067_f32, 0.0659402_f32,
    0.066230364_f32, 0.06652117_f32, 0.066812605_f32, 0.06710468_f32, 0.06739739_f32, 0.067690745_f32, 0.06798474_f32, 0.06827936_f32,
    0.06857463_f32, 0.06887053_f32, 0.06916706_f32, 0.06946424_f32, 0.06976204_f32, 0.07006049_f32, 0.07035958_f32, 0.070659295_f32,
    0.07095965_f32, 0.07126065_f32, 0.07156228_f32, 0.07186455_f32, 0.072167456_f32, 0.072471_f32, 0.07277518_f32, 0.073079996_f32,
    0.07338545_f32, 0.07369154_f32, 0.073998265_f32, 0.07430563_f32, 0.07461364_f32, 0.07492227_f32, 0.075231545_f32, 0.07554146_f32,
    0.075852014_f32, 0.076163195_f32, 0.076475024_f32, 0.07678749_f32, 0.07710058_f32, 0.07741432_f32, 0.07772869_f32, 0.0780437_f32,
    0.07835936_f32, 0.078675635_f32, 0.07899256_f32, 0.07931012_f32, 0.07962831_f32, 0.079947144_f32, 0.08026661_f32, 0.08058672_f32,
    0.08090746_f32, 0.08122884_f32, 0.08155086_f32, 0.081873514_f32, 0.0821968_f32, 0.08252073_f32, 0.08284529_f32, 0.083170496_f32,
    0.08349648_f32, 0.083824106_f32, 0.084153526_f32, 0.084484756_f32, 0.0848178_f32, 0.08515266_f32, 0.08548936_f32, 0.08582791_f32,
    0.08616832_f32, 0.08651059_f32, 0.08685473_f32, 0.08720076_f32, 0.087548696_f32, 0.08789853_f32, 0.08825028_f32, 0.088603966_f32,
    0.08895958_f32, 0.08931715_f32, 0.08967668_f32, 0.09003818_f32, 0.09040166_f32, 0.09076712_f32, 0.09113461_f32, 0.0915041_f32,
    0.09187561_f32, 0.09224916_f32, 0.09262476_f32, 0.093002416_f32, 0.09338215_f32, 0.093763955_f32, 0.09414786_f32, 0.09453386_f32,
    0.094922006_f32, 0.09531226_f32, 0.095704645_f32, 0.09609919_f32, 0.09649589_f32, 0.09689476_f32, 0.09729582_f32, 0.09769908_f32,
    0.09810456_f32, 0.098512255_f32, 0.09892217_f32, 0.09933435_f32, 0.09974879_f32, 0.10016549_f32, 0.10058448_f32, 0.10100576_f32,
    0.101429366_f32, 0.10185528_f32, 0.102283515_f32, 0.10271412_f32, 0.10314708_f32, 0.10358241_f32, 0.104020126_f32, 0.10446024_f32,
    0.104902774_f32, 0.10534773_f32, 0.10579512_f32, 0.10624496_f32, 0.10669728_f32, 0.10715207_f32, 0.107609354_f32, 0.108069144_f32,
    0.108531445_f32, 0.108996294_f32, 0.109463684_f32, 0.10993364_f32, 0.11040616_f32, 0.11088128_f32, 0.111359_f32, 0.11183935_f32,
    0.11232232_f32, 0.11280794_f32, 0.11329622_f32, 0.11378718_f32, 0.11428083_f32, 0.114777185_f32, 0.11527627_f32, 0.11577808_f32,
    0.11628264_f32, 0.11678997_f32, 0.11730007_f32, 0.11781298_f32, 0.1183287_f32, 0.11884724_f32, 0.11936862_f32, 0.119892865_f32,
    0.12041998_f32, 0.12094998_f32, 0.1214829_f32, 0.122018725_f32, 0.1225575_f32, 0.123099215_f32, 0.123643905_f32, 0.12419158_f32,
    0.12474229_f32, 0.12529598_f32, 0.12585272_f32, 0.1264125_f32, 0.12697534_f32, 0.12754129_f32, 0.12811033_f32, 0.12868248_f32,
    0.12925778_f32, 0.12983622_f32, 0.13041784_f32, 0.13100263_f32, 0.13159065_f32, 0.13218188_f32, 0.13277635_f32, 0.13337408_f32,
    0.13397509_f32, 0.13457939_f32, 0.135187_f32, 0.13579795_f32, 0.13641225_f32, 0.1370299_f32, 0.13765095_f32, 0.1382754_f32,
    0.13890326_f32, 0.13953458_f32, 0.14016935_f32, 0.1408076_f32, 0.14144935_f32, 0.14209463_f32, 0.14274342_f32, 0.1433958_f32,
    0.14405173_f32, 0.14471126_f32, 0.1453744_f32, 0.14604118_f32, 0.14671163_f32, 0.14738573_f32, 0.14806354_f32, 0.14874506_f32,
    0.14943032_f32, 0.15011932_f32, 0.1508121_f32, 0.1515087_f32, 0.1522091_f32, 0.15291335_f32, 0.15362145_f32, 0.15433343_f32,
    0.15504932_f32, 0.15576912_f32, 0.15649289_f32, 0.15722062_f32, 0.15795232_f32, 0.15868804_f32, 0.1594278_f32, 0.16017161_f32,
    0.16091949_f32, 0.16167147_f32, 0.16242759_f32, 0.16318785_f32, 0.16395225_f32, 0.16472085_f32, 0.16549368_f32, 0.16627073_f32,
    0.1670521_f32, 0.1678377_f32, 0.1686276_f32, 0.16942184_f32, 0.17022042_f32, 0.17102338_f32, 0.17183076_f32, 0.17264254_f32,
    0.17345877_f32, 0.1742795_f32, 0.1751047_f32, 0.17593443_f32, 0.17676874_f32, 0.17760758_f32, 0.17845102_f32, 0.17929912_f32,
    0.18015184_f32, 0.18100923_f32, 0.18187134_f32, 0.18273814_f32, 0.18360972_f32, 0.18448608_f32, 0.18536723_f32, 0.18625323_f32,
    0.18714406_f32, 0.18803978_f32, 0.1889404_f32, 0.189846_f32, 0.19075651_f32, 0.19167204_f32, 0.19259258_f32, 0.19351818_f32,
    0.19444883_f32, 0.19538458_f32, 0.19632548_f32, 0.19727153_f32, 0.19822277_f32, 0.19917922_f32, 0.2001409_f32, 0.20110786_f32,
    0.20208013_f32, 0.2030577_f32, 0.20404065_f32, 0.205029_f32, 0.20602274_f32, 0.20702195_f32, 0.20802663_f32, 0.20903678_f32,
    0.2100525_f32, 0.2110738_f32, 0.21210068_f32, 0.2131332_f32, 0.21417136_f32, 0.21521522_f32, 0.21626483_f32, 0.21732016_f32,
    0.21838129_f32, 0.21944821_f32, 0.22052099_f32, 0.22159965_f32, 0.22268425_f32, 0.22377475_f32, 0.22487126_f32, 0.22597377_f32,
    0.22708237_f32, 0.228197_f32, 0.22931774_f32, 0.23044463_f32, 0.23157768_f32, 0.23271693_f32, 0.23386246_f32, 0.23501424_f32,
    0.23617236_f32, 0.2373368_f32, 0.23850763_f32, 0.23968488_f32, 0.24086858_f32, 0.2420588_f32, 0.2432555_f32, 0.24445875_f32,
    0.24566863_f32, 0.24688514_f32, 0.24810831_f32, 0.24933816_f32, 0.2505748_f32, 0.25181815_f32, 0.25306836_f32, 0.25432542_f32,
    0.2555894_f32, 0.25686026_f32, 0.2581381_f32, 0.25942296_f32, 0.26071486_f32, 0.26201382_f32, 0.2633199_f32, 0.26463315_f32,
    0.26595357_f32, 0.26728126_f32, 0.26861623_f32, 0.26995853_f32, 0.27130815_f32, 0.27266517_f32, 0.27402964_f32, 0.27540162_f32,
    0.27678105_f32, 0.27816808_f32, 0.2795627_f32, 0.280965_f32, 0.28237495_f32, 0.28379264_f32, 0.28521812_f32, 0.2866514_f32,
    0.28809252_f32, 0.28954157_f32, 0.2909985_f32, 0.29246345_f32, 0.29393646_f32, 0.29541752_f32, 0.29690668_f32, 0.298404_f32,
    0.29990956_f32, 0.3014234_f32, 0.30294546_f32, 0.30447587_f32, 0.30601472_f32, 0.30756196_f32, 0.3091177_f32, 0.310682_f32,
    0.31225494_f32, 0.31383643_f32, 0.31542656_f32, 0.31702536_f32, 0.318633_f32, 0.3202494_f32, 0.32187468_f32, 0.3235089_f32,
    0.32515204_f32, 0.3268042_f32, 0.3284654_f32, 0.33013573_f32, 0.33181515_f32, 0.3335038_f32, 0.33520174_f32, 0.33690897_f32,
    0.33862558_f32, 0.34035158_f32, 0.34208706_f32, 0.34383205_f32, 0.34558663_f32, 0.34735072_f32, 0.34912455_f32, 0.35090813_f32,
    0.35270143_f32, 0.3545046_f32, 0.3563176_f32, 0.3581406_f32, 0.35997358_f32, 0.3618166_f32, 0.36366972_f32, 0.36553296_f32,
    0.3674064_f32, 0.3692902_f32, 0.37118426_f32, 0.37308872_f32, 0.3750036_f32, 0.37692904_f32, 0.37886497_f32, 0.38081154_f32,
    0.38276872_f32, 0.3847367_f32, 0.3867154_f32, 0.38870502_f32, 0.3907055_f32, 0.39271697_f32, 0.39473948_f32, 0.396773_f32,
    0.39881775_f32, 0.40087366_f32, 0.40294084_f32, 0.4050193_f32, 0.40710926_f32, 0.4092106_f32, 0.41132352_f32, 0.41344798_f32,
    0.4155841_f32, 0.4177319_f32, 0.4198915_f32, 0.42206287_f32, 0.42424622_f32, 0.42644152_f32, 0.42864886_f32, 0.43086827_f32,
    0.43310001_f32, 0.43534386_f32, 0.4376_f32, 0.43986842_f32, 0.4421493_f32, 0.44444275_f32, 0.44674876_f32, 0.44906738_f32,
    0.45139876_f32, 0.4537429_f32, 0.45609984_f32, 0.45846975_f32, 0.4608526_f32, 0.4632485_f32, 0.4656576_f32, 0.4680799_f32,
    0.4705154_f32, 0.47296432_f32, 0.47542664_f32, 0.4779025_f32, 0.48039186_f32, 0.4828948_f32, 0.4854116_f32, 0.48794213_f32,
    0.4904866_f32, 0.49304494_f32, 0.4956173_f32, 0.49820384_f32, 0.5008045_f32, 0.5034194_f32, 0.5060487_f32, 0.50869226_f32,
    0.5113504_f32, 0.5140231_f32, 0.5167105_f32, 0.5194126_f32, 0.52212954_f32, 0.52486134_f32, 0.5276081_f32, 0.53036994_f32,
    0.53314686_f32, 0.53593904_f32, 0.53874654_f32, 0.5415694_f32, 0.5444078_f32, 0.54726166_f32, 0.55013126_f32, 0.5530165_f32,
    0.5559176_f32, 0.5588346_f32, 0.5617675_f32, 0.56471664_f32, 0.56768185_f32, 0.5706633_f32, 0.57366115_f32, 0.5766754_f32,
    0.5797062_f32, 0.58275354_f32, 0.58581764_f32, 0.5888985_f32, 0.59199625_f32, 0.59511095_f32, 0.5982428_f32, 0.6013918_f32,
    0.6045582_f32, 0.60774183_f32, 0.6109429_f32, 0.61416143_f32, 0.61739767_f32, 0.62065166_f32, 0.6239235_f32, 0.6272132_f32,
    0.630521_f32, 0.6338469_f32, 0.637191_f32, 0.6405534_f32, 0.64393437_f32, 0.6473337_f32, 0.6507518_f32, 0.6541886_f32,
    0.6576443_f32, 0.66111875_f32, 0.6646123_f32, 0.66812515_f32, 0.6716571_f32, 0.67520857_f32, 0.6787793_f32, 0.68236977_f32,
    0.68597984_f32, 0.68960977_f32, 0.6932595_f32, 0.69692916_f32, 0.70061916_f32, 0.7043292_f32, 0.7080597_f32, 0.7118105_f32,
    0.7155821_f32, 0.7193741_f32, 0.72318715_f32, 0.7270208_f32, 0.73087555_f32, 0.73475164_f32, 0.7386487_f32, 0.74256736_f32,
    0.74650735_f32, 0.750469_f32, 0.7544523_f32, 0.7584576_f32, 0.7624846_f32, 0.7665338_f32, 0.77060527_f32, 0.7746989_f32,
    0.7788151_f32, 0.78295374_f32, 0.7871153_f32, 0.79129934_f32, 0.79550654_f32, 0.7997367_f32, 0.80398995_f32, 0.8082668_f32,
    0.8125668_f32, 0.81689066_f32, 0.821238_f32, 0.82560927_f32, 0.8300044_f32, 0.8344238_f32, 0.8388672_f32, 0.84333515_f32,
    0.8478276_f32, 0.8523447_f32, 0.8568863_f32, 0.86145306_f32, 0.8660446_f32, 0.8706615_f32, 0.87530357_f32, 0.879971_f32,
    0.8846643_f32, 0.8893831_f32, 0.8941279_f32, 0.8988986_f32, 0.9036956_f32, 0.90851873_f32, 0.9133684_f32, 0.91824454_f32,
    0.9231476_f32, 0.9280773_f32, 0.933034_f32, 0.9380181_f32, 0.94302934_f32, 0.9480682_f32, 0.9531345_f32, 0.9582288_f32,
    0.9633508_f32, 0.96850103_f32, 0.9736793_f32, 0.97888595_f32, 0.9841214_f32, 0.98938537_f32, 0.99467826_f32, 1.0000001_f32,
];

const SRGB_U8_T0: u32 = 0x391f22b4;
const SRGB_U8_T254: u32 = 0x3f7edc0e;
const SRGB_U8_SHIFT: u32 = 16;
const SRGB_U8_THRESHOLDS: [u32; 255] = [
    0x391f22b4, 0x39eeb40e, 0x3a46eb61, 0x3a8b3e5d, 0x3ab3070b, 0x3adacfb7, 0x3b014c32, 0x3b153089,
    0x3b2914df, 0x3b3cf936, 0x3b50f2d1, 0x3b65fb9a, 0x3b7c3404, 0x3b89d05f, 0x3b962333, 0x3ba314be,
    0x3bb0a731, 0x3bbedcb7, 0x3bcdb76c, 0x3bdd3966, 0x3bed64ae, 0x3bfe3b44, 0x3c07df90, 0x3c10f919,
    0x3c1a6b32, 0x3c2436c7, 0x3c2e5cc7, 0x3c38de19, 0x3c43bba3, 0x3c4ef646, 0x3c5a8ee2, 0x3c668654,
    0x3c72dd74, 0x3c7f9512, 0x3c865703, 0x3c8d1490, 0x3c940396, 0x3c9b247c, 0x3ca277a8, 0x3ca9fd79,
    0x3cb1b654, 0x3cb9a299, 0x3cc1c2a9, 0x3cca16e3, 0x3cd29fa4, 0x3cdb5d4d, 0x3ce45034, 0x3ced78b7,
    0x3cf6d72f, 0x3d0035fc, 0x3d051bb6, 0x3d0a1cee, 0x3d0f39d1, 0x3d14728a, 0x3d19c745, 0x3d1f382c,
    0x3d24c56a, 0x3d2a6f24, 0x3d303586, 0x3d3618b9, 0x3d3c18e6, 0x3d423633, 0x3d4870cb, 0x3d4ec8d3,
    0x3d553e73, 0x3d5bd1d3, 0x3d628319, 0x3d69526a, 0x3d703fee, 0x3d774bce, 0x3d7e7627, 0x3d82df92,
    0x3d869374, 0x3d8a56cc, 0x3d8e29ad, 0x3d920c28, 0x3d95fe50, 0x3d9a0036, 0x3d9e11ed, 0x3da23385,
    0x3da66510, 0x3daaa6a1, 0x3daef847, 0x3db35a16, 0x3db7cc1c, 0x3dbc4e6c, 0x3dc0e115, 0x3dc5842a,
    0x3dca37ba, 0x3dcefbd6, 0x3dd3d08f, 0x3dd8b5f5, 0x3dddac19, 0x3de2b30a, 0x3de7cad9, 0x3decf395,
    0x3df22d4f, 0x3df7781a, 0x3dfcd3ff, 0x3e012088, 0x3e03dfaf, 0x3e06a77c, 0x3e0977f7, 0x3e0c5127,
    0x3e0f3314, 0x3e121dc6, 0x3e151144, 0x3e180d95, 0x3e1b12c2, 0x3e1e20d1, 0x3e2137cb, 0x3e2457b7,
    0x3e27809a, 0x3e2ab27c, 0x3e2ded67, 0x3e313160, 0x3e347e6f, 0x3e37d49d, 0x3e3b33ed, 0x3e3e9c68,
    0x3e420e14, 0x3e4588fa, 0x3e490d21, 0x3e4c9a8f, 0x3e50314b, 0x3e53d15c, 0x3e577ac9, 0x3e5b2d99,
    0x3e5ee9d2, 0x3e62af7c, 0x3e667e9d, 0x3e6a5740, 0x3e6e3964, 0x3e722512, 0x3e761a54, 0x3e7a192d,
    0x3e7e21a6, 0x3e8119e2, 0x3e8327c8, 0x3e853a86, 0x3e875222, 0x3e896e9d, 0x3e8b8ffc, 0x3e8db641,
    0x3e8fe170, 0x3e92118b, 0x3e944696, 0x3e968094, 0x3e98bf89, 0x3e9b0376, 0x3e9d4c61, 0x3e9f9a4b,
    0x3ea1ed38, 0x3ea4452a, 0x3ea6a226, 0x3ea9042c, 0x3eab6b43, 0x3eadd76b, 0x3eb048a9, 0x3eb2bf02,
    0x3eb53a72, 0x3eb7bb02, 0x3eba40b1, 0x3ebccb86, 0x3ebf5b81, 0x3ec1f0a8, 0x3ec48afa, 0x3ec72a7d,
    0x3ec9cf32, 0x3ecc791e, 0x3ecf2842, 0x3ed1dca3, 0x3ed49640, 0x3ed75521, 0x3eda1945, 0x3edce2b1,
    0x3edfb166, 0x3ee2856a, 0x3ee55ebc, 0x3ee83d62, 0x3eeb215c, 0x3eee0ab0, 0x3ef0f95d, 0x3ef3ed6a,
    0x3ef6e6d6, 0x3ef9e5a7, 0x3efce9e1, 0x3efff37e, 0x3f018146, 0x3f030b82, 0x3f049878, 0x3f062827,
    0x3f07ba92, 0x3f094fb9, 0x3f0ae7a0, 0x3f0c8244, 0x3f0e1fab, 0x3f0fbfd2, 0x3f1162be, 0x3f13086e,
    0x3f14b0e5, 0x3f165c22, 0x3f180a29, 0x3f19baf9, 0x3f1b6e96, 0x3f1d24fe, 0x3f1ede35, 0x3f209a3b,
    0x3f225913, 0x3f241abb, 0x3f25df37, 0x3f27a687, 0x3f2970ae, 0x3f2b3dab, 0x3f2d0d83, 0x3f2ee033,
    0x3f30b5be, 0x3f328e25, 0x3f346969, 0x3f36478c, 0x3f38288f, 0x3f3a0c74, 0x3f3bf33a, 0x3f3ddce5,
    0x3f3fc975, 0x3f41b8eb, 0x3f43ab48, 0x3f45a08f, 0x3f4798bf, 0x3f4993db, 0x3f4b91e2, 0x3f4d92d8,
    0x3f4f96bd, 0x3f519d92, 0x3f53a757, 0x3f55b410, 0x3f57c3bd, 0x3f59d65e, 0x3f5bebf6, 0x3f5e0485,
    0x3f60200d, 0x3f623e91, 0x3f64600b, 0x3f668486, 0x3f68abfa, 0x3f6ad671, 0x3f6d03e3, 0x3f6f345b,
    0x3f7167d0, 0x3f739e4d, 0x3f75d7ca, 0x3f781452, 0x3f7a53db, 0x3f7c9671, 0x3f7edc0e,
];

const SRGB_U8_HINT: [u8; 1632] = [
      1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,
      1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,
      1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,
      1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,
      1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,
      1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,
      1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,
      1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,
      1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,
      1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,
      1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,
      1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,
      1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,
      2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,
      2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,
      2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,
      2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,
      2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,
      2,   2,   2,   2,   2,   2,   2,   2,   3,   3,   3,   3,   3,   3,   3,   3,
      3,   3,   3,   3,   3,   3,   3,   3,   3,   3,   3,   3,   3,   3,   3,   3,
      3,   3,   3,   3,   3,   3,   3,   3,   3,   3,   3,   3,   3,   3,   3,   3,
      3,   3,   3,   3,   3,   3,   3,   3,   3,   3,   3,   3,   3,   3,   3,   3,
      3,   3,   3,   3,   3,   3,   3,   3,   3,   3,   3,   3,   3,   4,   4,   4,
      4,   4,   4,   4,   4,   4,   4,   4,   4,   4,   4,   4,   4,   4,   4,   4,
      4,   4,   4,   4,   4,   4,   4,   4,   4,   4,   4,   4,   4,   4,   4,   4,
      4,   4,   4,   4,   5,   5,   5,   5,   5,   5,   5,   5,   5,   5,   5,   5,
      5,   5,   5,   5,   5,   5,   5,   5,   5,   5,   5,   5,   5,   5,   5,   5,
      5,   5,   5,   5,   5,   5,   5,   5,   5,   5,   5,   5,   6,   6,   6,   6,
      6,   6,   6,   6,   6,   6,   6,   6,   6,   6,   6,   6,   6,   6,   6,   6,
      6,   6,   6,   6,   6,   6,   6,   6,   6,   6,   6,   6,   6,   6,   6,   6,
      6,   6,   6,   7,   7,   7,   7,   7,   7,   7,   7,   7,   7,   7,   7,   7,
      7,   7,   7,   7,   7,   7,   7,   8,   8,   8,   8,   8,   8,   8,   8,   8,
      8,   8,   8,   8,   8,   8,   8,   8,   8,   8,   9,   9,   9,   9,   9,   9,
      9,   9,   9,   9,   9,   9,   9,   9,   9,   9,   9,   9,   9,   9,  10,  10,
     10,  10,  10,  10,  10,  10,  10,  10,  10,  10,  10,  10,  10,  10,  10,  10,
     10,  10,  11,  11,  11,  11,  11,  11,  11,  11,  11,  11,  11,  11,  11,  11,
     11,  11,  11,  11,  11,  11,  11,  12,  12,  12,  12,  12,  12,  12,  12,  12,
     12,  12,  12,  12,  12,  12,  12,  12,  12,  12,  12,  12,  12,  12,  13,  13,
     13,  13,  13,  13,  13,  13,  13,  13,  13,  13,  13,  14,  14,  14,  14,  14,
     14,  14,  14,  14,  14,  14,  14,  14,  15,  15,  15,  15,  15,  15,  15,  15,
     15,  15,  15,  15,  16,  16,  16,  16,  16,  16,  16,  16,  16,  16,  16,  16,
     16,  16,  17,  17,  17,  17,  17,  17,  17,  17,  17,  17,  17,  17,  17,  17,
     18,  18,  18,  18,  18,  18,  18,  18,  18,  18,  18,  18,  18,  18,  18,  19,
     19,  19,  19,  19,  19,  19,  19,  19,  19,  19,  19,  19,  19,  19,  19,  20,
     20,  20,  20,  20,  20,  20,  20,  20,  20,  20,  20,  20,  20,  20,  20,  21,
     21,  21,  21,  21,  21,  21,  21,  21,  21,  21,  21,  21,  21,  21,  21,  21,
     22,  22,  22,  22,  22,  22,  22,  22,  22,  23,  23,  23,  23,  23,  23,  23,
     23,  23,  24,  24,  24,  24,  24,  24,  24,  24,  24,  24,  25,  25,  25,  25,
     25,  25,  25,  25,  25,  25,  26,  26,  26,  26,  26,  26,  26,  26,  26,  26,
     27,  27,  27,  27,  27,  27,  27,  27,  27,  27,  28,  28,  28,  28,  28,  28,
     28,  28,  28,  28,  28,  29,  29,  29,  29,  29,  29,  29,  29,  29,  29,  29,
     30,  30,  30,  30,  30,  30,  30,  30,  30,  30,  30,  30,  31,  31,  31,  31,
     31,  31,  31,  31,  31,  31,  31,  31,  32,  32,  32,  32,  32,  32,  32,  32,
     32,  32,  32,  32,  33,  33,  33,  33,  33,  33,  33,  33,  33,  33,  33,  33,
     33,  34,  34,  34,  34,  34,  34,  34,  35,  35,  35,  35,  35,  35,  36,  36,
     36,  36,  36,  36,  36,  37,  37,  37,  37,  37,  37,  37,  37,  38,  38,  38,
     38,  38,  38,  38,  39,  39,  39,  39,  39,  39,  39,  40,  40,  40,  40,  40,
     40,  40,  40,  41,  41,  41,  41,  41,  41,  41,  41,  42,  42,  42,  42,  42,
     42,  42,  42,  43,  43,  43,  43,  43,  43,  43,  43,  44,  44,  44,  44,  44,
     44,  44,  44,  44,  45,  45,  45,  45,  45,  45,  45,  45,  45,  46,  46,  46,
     46,  46,  46,  46,  46,  46,  47,  47,  47,  47,  47,  47,  47,  47,  47,  48,
     48,  48,  48,  48,  48,  48,  48,  48,  49,  49,  49,  49,  49,  49,  49,  49,
     49,  49,  50,  50,  50,  50,  51,  51,  51,  51,  51,  52,  52,  52,  52,  52,
     52,  53,  53,  53,  53,  53,  54,  54,  54,  54,  54,  55,  55,  55,  55,  55,
     55,  56,  56,  56,  56,  56,  57,  57,  57,  57,  57,  57,  58,  58,  58,  58,
     58,  58,  59,  59,  59,  59,  59,  60,  60,  60,  60,  60,  60,  61,  61,  61,
     61,  61,  61,  61,  62,  62,  62,  62,  62,  62,  63,  63,  63,  63,  63,  63,
     64,  64,  64,  64,  64,  64,  64,  65,  65,  65,  65,  65,  65,  66,  66,  66,
     66,  66,  66,  66,  67,  67,  67,  67,  67,  67,  67,  68,  68,  68,  68,  68,
     68,  68,  69,  69,  69,  69,  69,  69,  69,  70,  70,  70,  70,  70,  70,  70,
     71,  71,  71,  71,  72,  72,  72,  72,  73,  73,  73,  73,  74,  74,  74,  74,
     75,  75,  75,  76,  76,  76,  76,  77,  77,  77,  77,  78,  78,  78,  78,  79,
     79,  79,  79,  79,  80,  80,  80,  80,  81,  81,  81,  81,  82,  82,  82,  82,
     83,  83,  83,  83,  83,  84,  84,  84,  84,  85,  85,  85,  85,  85,  86,  86,
     86,  86,  87,  87,  87,  87,  87,  88,  88,  88,  88,  88,  89,  89,  89,  89,
     90,  90,  90,  90,  90,  91,  91,  91,  91,  91,  92,  92,  92,  92,  92,  93,
     93,  93,  93,  93,  94,  94,  94,  94,  94,  95,  95,  95,  95,  95,  96,  96,
     96,  96,  96,  96,  97,  97,  97,  97,  97,  98,  98,  98,  98,  98,  99,  99,
     99,  99, 100, 100, 100, 101, 101, 101, 102, 102, 102, 103, 103, 103, 104, 104,
    104, 105, 105, 106, 106, 106, 107, 107, 107, 108, 108, 108, 109, 109, 109, 110,
    110, 110, 110, 111, 111, 111, 112, 112, 112, 113, 113, 113, 114, 114, 114, 115,
    115, 115, 115, 116, 116, 116, 117, 117, 117, 118, 118, 118, 118, 119, 119, 119,
    120, 120, 120, 121, 121, 121, 121, 122, 122, 122, 123, 123, 123, 123, 124, 124,
    124, 124, 125, 125, 125, 126, 126, 126, 126, 127, 127, 127, 127, 128, 128, 128,
    129, 129, 129, 129, 130, 130, 130, 130, 131, 131, 131, 131, 132, 132, 132, 132,
    133, 133, 133, 133, 134, 134, 134, 135, 135, 135, 135, 136, 136, 136, 136, 137,
    137, 137, 138, 138, 138, 139, 139, 140, 140, 141, 141, 142, 142, 143, 143, 144,
    144, 145, 145, 146, 146, 146, 147, 147, 148, 148, 149, 149, 150, 150, 150, 151,
    151, 152, 152, 153, 153, 153, 154, 154, 155, 155, 156, 156, 156, 157, 157, 158,
    158, 158, 159, 159, 160, 160, 160, 161, 161, 162, 162, 162, 163, 163, 164, 164,
    164, 165, 165, 166, 166, 166, 167, 167, 167, 168, 168, 169, 169, 169, 170, 170,
    170, 171, 171, 172, 172, 172, 173, 173, 173, 174, 174, 175, 175, 175, 176, 176,
    176, 177, 177, 177, 178, 178, 178, 179, 179, 179, 180, 180, 181, 181, 181, 182,
    182, 182, 183, 183, 183, 184, 184, 184, 185, 185, 185, 186, 186, 186, 187, 187,
    187, 188, 188, 189, 190, 190, 191, 191, 192, 193, 193, 194, 195, 195, 196, 197,
    197, 198, 198, 199, 200, 200, 201, 201, 202, 203, 203, 204, 204, 205, 205, 206,
    207, 207, 208, 208, 209, 210, 210, 211, 211, 212, 212, 213, 213, 214, 215, 215,
    216, 216, 217, 217, 218, 218, 219, 219, 220, 220, 221, 222, 222, 223, 223, 224,
    224, 225, 225, 226, 226, 227, 227, 228, 228, 229, 229, 230, 230, 231, 231, 232,
    232, 233, 233, 234, 234, 235, 235, 236, 236, 237, 237, 238, 238, 239, 239, 240,
    240, 241, 241, 241, 242, 242, 243, 243, 244, 244, 245, 245, 246, 246, 247, 247,
    247, 248, 248, 249, 249, 250, 250, 251, 251, 252, 252, 252, 253, 253, 254, 254,
];
