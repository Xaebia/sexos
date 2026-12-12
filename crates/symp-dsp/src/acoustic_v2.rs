//! Project SYMP — Acoustic v2: Closed-Loop Spectrally Calibrated Physical-Modeling
//! + Measured-Formant Acoustic Instrument Suite (`SympAcousticV2Engine`).
//!
//! Covers five expressive solo acoustic instruments with zero third-party trademarks:
//!   - `AcousticV2Model::ViolinV2`   — Stick-slip bowed string + Thiran waveguide + sympathetic open strings + measured CC0 violin formants
//!   - `AcousticV2Model::CelloV2`    — Deep stick-slip bowed string + Thiran waveguide + sympathetic C2/G2/D3/A3 strings + measured CC0 cello formants
//!   - `AcousticV2Model::TrumpetV2`  — Lip-reed pressure waveguide + brass cuivré shock-wave bloom (CC11 > 0.72) + valve transient + measured CC0 trumpet formants
//!   - `AcousticV2Model::TromboneV2` — Lip-reed pressure waveguide + continuous slide glissando + brass cuivré bloom + measured CC0 trombone formants
//!   - `AcousticV2Model::TenorSaxV2` — Conical-bore reed waveguide + embouchure bite + 32 Hz vocal-tract growl + key-click + measured CC0 tenor sax formants
//!
//! Hard real-time & numerical invariants:
//!   - Zero external crate dependencies (`core`/`std` + `symp-dsp` primitives + `symp-model`).
//!   - Strict zero heap allocations in `process()`, `set_param()`, and `load_preset()`.
//!   - Every feedback loop contains `SrDcBlocker` + 1-pole loop damping + `Adaa1Tanh` soft saturation.
//!   - Sample-rate invariant across 44.1 / 48 / 96 kHz, bit-deterministic, finite output (`|y| <= 1.0`).

#[allow(unused_imports)]
use alloc::{boxed::Box, vec, vec::Vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{PI, TAU};

use symp_model::{
    midi_note_to_hz, ParamSpec, PresetMeta, SympEvent, SympEventKind, SympInstrument,
};

use crate::primitives::{Adaa1Tanh, CytomicSvf, SrDcBlocker, SvfMode};
use crate::rng::DetRng;
use crate::smoother::Smoother;
use crate::sms::{SmsModelData, ENV_BINS, ENV_FMAX, ENV_FMIN, NOISE_BANDS, TENOR_SAX_MODEL};
use crate::space::{soft_limit, FdnSpace};

const MAX_HARMONICS: usize = 48;
const MAX_WG_DELAY: usize = 4096; // Supports down to ~24 Hz at 96 kHz
const WG_MASK: usize = MAX_WG_DELAY - 1;
const SYMP_DELAY_LEN: usize = 2048;
const SYMP_MASK: usize = SYMP_DELAY_LEN - 1;

// ============================================================================
// Sample-Rate-Invariant Helpers
// ============================================================================

#[inline]
fn sr_decay(tau_s: f32, fs: f32) -> f32 {
    (-1.0 / (tau_s.max(1e-5) * fs.max(8000.0))).exp()
}

#[inline]
fn lp_pole(fc_hz: f32, fs: f32) -> f32 {
    let f = fc_hz.clamp(5.0, fs * 0.45);
    (-TAU * f / fs.max(8000.0)).exp().clamp(0.0, 0.99995)
}

// ============================================================================
// Real Measured CC0 Dynamic Formant & HPSS Residual Noise Tables
// Extracted via `scripts/extract_sms_model.py` from Versilian CC0 recordings.
// Zero audio samples stored — only smooth 64-bin harmonic & 16-band noise envelopes.
// ============================================================================

/// Measured CC0 Solo Violin 64-bin dynamic harmonic formant & 16-band rosin-noise model.
pub const VIOLIN_V2_MODEL: SmsModelData = SmsModelData {
    env_pp: [
        0.14753, 0.15445, 0.16169, 0.16927, 0.17721, 0.18551, 0.19421, 0.20331,
        0.21284, 0.22282, 0.23327, 0.24420, 0.25565, 0.26764, 0.28018, 0.29332,
        0.30707, 0.32146, 0.33653, 0.35231, 0.36882, 0.38611, 0.41194, 0.44610,
        0.48310, 0.52316, 0.56654, 0.61353, 0.66441, 0.71951, 0.77918, 0.53819,
        0.34206, 0.21740, 0.13817, 0.08782, 0.09153, 0.11292, 0.13931, 0.17375,
        0.23340, 0.31354, 0.32915, 0.20614, 0.13071, 0.12228, 0.11333, 0.09589,
        0.06463, 0.03156, 0.03488, 0.03317, 0.02193, 0.01255, 0.01153, 0.00909,
        0.00582, 0.00269, 0.00156, 0.00105, 0.00115, 0.00063, 0.00054, 0.00025,
    ],
    env_mf: [
        0.12581, 0.13170, 0.13787, 0.14433, 0.15109, 0.15816, 0.16557, 0.17332,
        0.18144, 0.18994, 0.19884, 0.20815, 0.21790, 0.22810, 0.23879, 0.24997,
        0.26168, 0.27394, 0.28677, 0.30020, 0.31426, 0.32898, 0.35360, 0.38931,
        0.42862, 0.47191, 0.51956, 0.57203, 0.62980, 0.69340, 0.76343, 0.56499,
        0.38317, 0.25986, 0.17623, 0.11952, 0.11569, 0.12784, 0.14128, 0.15953,
        0.22789, 0.32556, 0.35641, 0.20465, 0.11824, 0.10903, 0.10143, 0.10734,
        0.09168, 0.05575, 0.06183, 0.06253, 0.03901, 0.01729, 0.01732, 0.01353,
        0.00766, 0.00375, 0.00238, 0.00140, 0.00142, 0.00095, 0.00088, 0.00038,
    ],
    env_ff: [
        0.10728, 0.11230, 0.11756, 0.12306, 0.12882, 0.13484, 0.14115, 0.14776,
        0.15467, 0.16191, 0.16949, 0.17742, 0.18572, 0.19441, 0.20351, 0.21303,
        0.22300, 0.23344, 0.24436, 0.25579, 0.26776, 0.28029, 0.30352, 0.33974,
        0.38029, 0.42567, 0.47648, 0.53334, 0.59700, 0.66824, 0.74800, 0.59313,
        0.42922, 0.31061, 0.22478, 0.16266, 0.14622, 0.14474, 0.14328, 0.14647,
        0.22251, 0.33804, 0.38592, 0.20317, 0.10696, 0.09722, 0.09079, 0.12015,
        0.13005, 0.09848, 0.10959, 0.11789, 0.06941, 0.02382, 0.02602, 0.02012,
        0.01008, 0.00523, 0.00361, 0.00185, 0.00174, 0.00143, 0.00142, 0.00058,
    ],
    noise_pp: [
        0.37040, 0.42195, 0.42586, 0.41667, 0.29133, 0.14508, 0.11911, 0.15739,
        0.20353, 0.17468, 0.16110, 0.18394, 0.20974, 0.08355, 0.04035, 0.02418,
    ],
    noise_mf: [
        0.31846, 0.44939, 0.44332, 0.34223, 0.28775, 0.16283, 0.13399, 0.18007,
        0.23883, 0.18938, 0.17006, 0.20617, 0.21986, 0.09006, 0.04327, 0.02531,
    ],
    noise_ff: [
        0.26757, 0.46773, 0.45101, 0.27469, 0.27776, 0.17859, 0.14730, 0.20134,
        0.27389, 0.20066, 0.17543, 0.22582, 0.22522, 0.09486, 0.04534, 0.02590,
    ],
    noise_ratio_pp: 0.0096,
    noise_ratio_mf: 0.0131,
    noise_ratio_ff: 0.0166,
};

/// Measured CC0 Cello 64-bin dynamic harmonic formant & 16-band rosin-noise model.
pub const CELLO_V2_MODEL: SmsModelData = SmsModelData {
    env_pp: [
        0.38776, 0.41112, 0.43588, 0.46214, 0.48998, 0.51949, 0.55078, 0.58396,
        0.61914, 0.65644, 0.69598, 0.73790, 0.78235, 0.82948, 0.87944, 0.91194,
        0.76745, 0.64585, 0.54352, 0.45741, 0.38493, 0.32394, 0.27262, 0.22942,
        0.20378, 0.19759, 0.19159, 0.18578, 0.18013, 0.17408, 0.16681, 0.15985,
        0.15317, 0.12716, 0.09824, 0.07589, 0.09928, 0.14148, 0.12966, 0.08492,
        0.06569, 0.05604, 0.03154, 0.02145, 0.01981, 0.02741, 0.02810, 0.01957,
        0.01125, 0.00763, 0.00465, 0.00327, 0.00240, 0.00189, 0.00207, 0.00125,
        0.00036, 0.00025, 0.00038, 0.00025, 0.00025, 0.00025, 0.00025, 0.00025,
    ],
    env_mf: [
        0.38836, 0.41176, 0.43657, 0.46287, 0.49075, 0.52032, 0.55167, 0.58490,
        0.62014, 0.65750, 0.69711, 0.73911, 0.78364, 0.83085, 0.88090, 0.91029,
        0.74551, 0.61056, 0.50004, 0.40952, 0.33539, 0.27468, 0.22496, 0.18424,
        0.16630, 0.17530, 0.18478, 0.19478, 0.20532, 0.20378, 0.17440, 0.14926,
        0.12775, 0.11428, 0.10436, 0.09531, 0.10502, 0.11938, 0.10806, 0.08226,
        0.06765, 0.05821, 0.04684, 0.03398, 0.02434, 0.02971, 0.02861, 0.02163,
        0.01087, 0.00890, 0.00388, 0.00314, 0.00332, 0.00224, 0.00195, 0.00129,
        0.00040, 0.00027, 0.00043, 0.00025, 0.00025, 0.00025, 0.00025, 0.00025,
    ],
    env_ff: [
        0.38896, 0.41240, 0.43725, 0.46360, 0.49153, 0.52115, 0.55255, 0.58584,
        0.62114, 0.65856, 0.69825, 0.74032, 0.78492, 0.83222, 0.88236, 0.90863,
        0.72420, 0.57719, 0.46003, 0.36665, 0.29223, 0.23291, 0.18563, 0.14795,
        0.13572, 0.15552, 0.17821, 0.20422, 0.23402, 0.23855, 0.18234, 0.13938,
        0.10654, 0.10270, 0.11087, 0.11969, 0.11109, 0.10073, 0.09006, 0.07969,
        0.06966, 0.06047, 0.06955, 0.05384, 0.02991, 0.03220, 0.02914, 0.02392,
        0.01051, 0.01039, 0.00323, 0.00302, 0.00459, 0.00267, 0.00184, 0.00133,
        0.00045, 0.00030, 0.00049, 0.00025, 0.00025, 0.00025, 0.00025, 0.00025,
    ],
    noise_pp: [
        0.64143, 0.38317, 0.28795, 0.24061, 0.23024, 0.20028, 0.29539, 0.18534,
        0.19228, 0.15993, 0.11337, 0.07777, 0.05048, 0.03723, 0.02289, 0.01728,
    ],
    noise_mf: [
        0.57722, 0.36846, 0.31546, 0.23953, 0.24373, 0.23837, 0.25773, 0.19168,
        0.22102, 0.19909, 0.18291, 0.13112, 0.08757, 0.06789, 0.04777, 0.03297,
    ],
    noise_ff: [
        0.49021, 0.33438, 0.32615, 0.22503, 0.24349, 0.26775, 0.21223, 0.18710,
        0.23976, 0.23389, 0.27848, 0.20863, 0.14336, 0.11686, 0.09408, 0.05937,
    ],
    noise_ratio_pp: 0.0116,
    noise_ratio_mf: 0.0153,
    noise_ratio_ff: 0.0190,
};

/// Measured CC0 Trumpet 64-bin dynamic harmonic formant & 16-band breath-noise model.
pub const TRUMPET_V2_MODEL: SmsModelData = SmsModelData {
    env_pp: [
        0.35287, 0.36760, 0.38293, 0.39891, 0.41556, 0.43290, 0.45096, 0.46978,
        0.48938, 0.50981, 0.53108, 0.55324, 0.57633, 0.60037, 0.62543, 0.65152,
        0.67871, 0.70703, 0.73654, 0.76727, 0.79929, 0.83264, 0.86738, 0.90358,
        0.94128, 0.98056, 0.81971, 0.67236, 0.55150, 0.45236, 0.37105, 0.30435,
        0.24964, 0.20476, 0.16488, 0.12359, 0.09264, 0.06944, 0.05205, 0.03738,
        0.01879, 0.00944, 0.00474, 0.00305, 0.00253, 0.00209, 0.00191, 0.00181,
        0.00123, 0.00049, 0.00030, 0.00029, 0.00025, 0.00025, 0.00025, 0.00025,
        0.00025, 0.00025, 0.00025, 0.00025, 0.00025, 0.00025, 0.00025, 0.00025,
    ],
    env_mf: [
        0.33192, 0.34577, 0.36020, 0.37523, 0.39089, 0.40721, 0.42420, 0.44191,
        0.46035, 0.47957, 0.49958, 0.52043, 0.54215, 0.56478, 0.58835, 0.61291,
        0.63849, 0.66514, 0.69290, 0.72182, 0.75194, 0.78332, 0.81602, 0.85008,
        0.88555, 0.92251, 0.81334, 0.70745, 0.61534, 0.53523, 0.46554, 0.40493,
        0.35221, 0.30636, 0.25541, 0.18250, 0.13040, 0.09318, 0.06658, 0.04809,
        0.03680, 0.02815, 0.02154, 0.01880, 0.01880, 0.01880, 0.01676, 0.01424,
        0.00974, 0.00478, 0.00273, 0.00187, 0.00164, 0.00168, 0.00165, 0.00157,
        0.00111, 0.00080, 0.00068, 0.00059, 0.00058, 0.00037, 0.00038, 0.00025,
    ],
    env_ff: [
        0.31221, 0.32524, 0.33882, 0.35296, 0.36769, 0.38304, 0.39903, 0.41569,
        0.43304, 0.45112, 0.46995, 0.48957, 0.51001, 0.53130, 0.55348, 0.57658,
        0.60065, 0.62572, 0.65184, 0.67905, 0.70740, 0.73693, 0.76769, 0.79974,
        0.83313, 0.86790, 0.80702, 0.74437, 0.68658, 0.63327, 0.58411, 0.53876,
        0.49693, 0.45835, 0.39567, 0.26950, 0.18356, 0.12503, 0.08516, 0.06188,
        0.07207, 0.08395, 0.09778, 0.11594, 0.13991, 0.16884, 0.14738, 0.11181,
        0.07726, 0.04655, 0.02505, 0.01185, 0.01077, 0.01123, 0.01079, 0.00982,
        0.00490, 0.00258, 0.00186, 0.00139, 0.00134, 0.00055, 0.00059, 0.00025,
    ],
    noise_pp: [
        0.22607, 0.62003, 0.59779, 0.23271, 0.24670, 0.22369, 0.16801, 0.09285,
        0.05754, 0.03389, 0.02023, 0.01208, 0.00913, 0.00701, 0.00526, 0.00435,
    ],
    noise_mf: [
        0.17230, 0.57057, 0.60711, 0.25828, 0.30870, 0.28487, 0.13821, 0.07007,
        0.05122, 0.05340, 0.04687, 0.02848, 0.01541, 0.01213, 0.00969, 0.00701,
    ],
    noise_ff: [
        0.12643, 0.50550, 0.59362, 0.27599, 0.37190, 0.34927, 0.10947, 0.05091,
        0.04389, 0.08101, 0.10455, 0.06464, 0.02502, 0.02018, 0.01718, 0.01089,
    ],
    noise_ratio_pp: 0.0106,
    noise_ratio_mf: 0.0117,
    noise_ratio_ff: 0.0128,
};

/// Measured CC0 Tenor Trombone 64-bin dynamic harmonic formant & 16-band breath-noise model.
pub const TROMBONE_V2_MODEL: SmsModelData = SmsModelData {
    env_pp: [
        0.40606, 0.43051, 0.45643, 0.48391, 0.51304, 0.54393, 0.57667, 0.61139,
        0.64820, 0.68722, 0.72859, 0.77246, 0.81896, 0.86826, 0.92054, 0.94897,
        0.71718, 0.54201, 0.40963, 0.30957, 0.23396, 0.17682, 0.13363, 0.10099,
        0.09038, 0.10815, 0.12942, 0.15488, 0.18534, 0.19422, 0.14205, 0.10390,
        0.07599, 0.04725, 0.02694, 0.01537, 0.00963, 0.00614, 0.00464, 0.00403,
        0.00248, 0.00123, 0.00048, 0.00025, 0.00025, 0.00025, 0.00025, 0.00025,
        0.00025, 0.00025, 0.00025, 0.00025, 0.00025, 0.00025, 0.00025, 0.00025,
        0.00025, 0.00025, 0.00025, 0.00025, 0.00025, 0.00025, 0.00025, 0.00025,
    ],
    env_mf: [
        0.19434, 0.20605, 0.21846, 0.23162, 0.24557, 0.26037, 0.27605, 0.29268,
        0.31031, 0.32901, 0.34883, 0.36984, 0.39213, 0.41575, 0.44079, 0.44439,
        0.28229, 0.17932, 0.11391, 0.07236, 0.04596, 0.02920, 0.01855, 0.01178,
        0.01244, 0.02978, 0.07127, 0.17058, 0.40825, 0.72555, 0.61151, 0.51539,
        0.43439, 0.33920, 0.25502, 0.19173, 0.06892, 0.02203, 0.01694, 0.02527,
        0.01851, 0.00897, 0.00719, 0.00483, 0.00311, 0.00587, 0.00447, 0.00240,
        0.00056, 0.00133, 0.00075, 0.00025, 0.00025, 0.00025, 0.00025, 0.00025,
        0.00025, 0.00025, 0.00025, 0.00025, 0.00025, 0.00025, 0.00025, 0.00025,
    ],
    env_ff: [
        0.13009, 0.13793, 0.14624, 0.15505, 0.16439, 0.17430, 0.18480, 0.19593,
        0.20774, 0.22025, 0.23352, 0.24759, 0.26251, 0.27832, 0.29509, 0.30108,
        0.21672, 0.15599, 0.11228, 0.08082, 0.05817, 0.04187, 0.03014, 0.02169,
        0.02353, 0.04923, 0.10300, 0.21553, 0.45098, 0.74019, 0.66255, 0.59305,
        0.53084, 0.41926, 0.31124, 0.23105, 0.09186, 0.03308, 0.02994, 0.05417,
        0.04590, 0.02504, 0.02795, 0.02169, 0.01293, 0.02191, 0.01962, 0.01293,
        0.00620, 0.01365, 0.01000, 0.00328, 0.00431, 0.00396, 0.00088, 0.00084,
        0.00054, 0.00030, 0.00025, 0.00025, 0.00025, 0.00025, 0.00025, 0.00025,
    ],
    noise_pp: [
        0.78439, 0.42806, 0.29504, 0.23654, 0.16926, 0.11703, 0.07928, 0.05625,
        0.04538, 0.03806, 0.03231, 0.02675, 0.02288, 0.01949, 0.01695, 0.01551,
    ],
    noise_mf: [
        0.41895, 0.37738, 0.47432, 0.43152, 0.38019, 0.28038, 0.17914, 0.10169,
        0.05701, 0.03301, 0.02147, 0.01530, 0.01056, 0.00815, 0.00662, 0.00559,
    ],
    noise_ff: [
        0.23936, 0.22086, 0.37390, 0.55967, 0.53168, 0.31378, 0.17380, 0.11977,
        0.08730, 0.06226, 0.04734, 0.03140, 0.01657, 0.01093, 0.00726, 0.00537,
    ],
    noise_ratio_pp: 0.0088,
    noise_ratio_mf: 0.0111,
    noise_ratio_ff: 0.0140,
};

// ============================================================================
// Public Model Enum & Presets
// ============================================================================

/// Acoustic v2 instrument physical + measured-formant model selection.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcousticV2Model {
    ViolinV2 = 0,
    CelloV2 = 1,
    TrumpetV2 = 2,
    TromboneV2 = 3,
    TenorSaxV2 = 4,
}

impl AcousticV2Model {
    #[inline]
    pub fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::ViolinV2,
            1 => Self::CelloV2,
            2 => Self::TrumpetV2,
            3 => Self::TromboneV2,
            _ => Self::TenorSaxV2,
        }
    }

    #[inline]
    pub const fn as_index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn sms_model(self) -> &'static SmsModelData {
        match self {
            Self::ViolinV2 => &VIOLIN_V2_MODEL,
            Self::CelloV2 => &CELLO_V2_MODEL,
            Self::TrumpetV2 => &TRUMPET_V2_MODEL,
            Self::TromboneV2 => &TROMBONE_V2_MODEL,
            Self::TenorSaxV2 => &TENOR_SAX_MODEL,
        }
    }

    #[inline]
    pub const fn pitch_range_hz(self) -> (f32, f32) {
        match self {
            Self::ViolinV2 => (185.0, 3520.0),
            Self::CelloV2 => (62.0, 1100.0),
            Self::TrumpetV2 => (155.0, 1400.0),
            Self::TromboneV2 => (55.0, 750.0),
            Self::TenorSaxV2 => (100.0, 1200.0),
        }
    }

    #[inline]
    pub const fn is_string(self) -> bool {
        matches!(self, Self::ViolinV2 | Self::CelloV2)
    }

    #[inline]
    pub const fn is_brass(self) -> bool {
        matches!(self, Self::TrumpetV2 | Self::TromboneV2)
    }
}

/// Complete factory preset for `SympAcousticV2Engine`.
#[derive(Debug, Clone, Copy)]
pub struct AcousticV2Preset {
    pub name: &'static str,
    pub category: &'static str,
    pub model: AcousticV2Model,
    pub expression: f32,
    pub dynamics: f32,
    pub vibrato_depth: f32,
    pub vibrato_rate_hz: f32,
    pub breath_rosin: f32,
    pub attack_bite: f32,
    pub growl_bow_force: f32,
    pub formant_shift: f32,
    pub body_bell_reso: f32,
    pub legato_glide: f32,
    pub waveguide_mix: f32,
    pub room_mix: f32,
    pub master: f32,
}

impl AcousticV2Preset {
    pub const ALL: [AcousticV2Preset; 12] = [
        // 0: Violin Solo Concert
        AcousticV2Preset {
            name: "Violin Solo Concert",
            category: "Strings",
            model: AcousticV2Model::ViolinV2,
            expression: 0.82,
            dynamics: 0.78,
            vibrato_depth: 0.26,
            vibrato_rate_hz: 5.5,
            breath_rosin: 0.22,
            attack_bite: 0.40,
            growl_bow_force: 0.50,
            formant_shift: 0.0,
            body_bell_reso: 0.62,
            legato_glide: 0.20,
            waveguide_mix: 0.28,
            room_mix: 0.18,
            master: 0.80,
        },
        // 1: Violin Warm Intimate
        AcousticV2Preset {
            name: "Violin Warm Intimate",
            category: "Strings",
            model: AcousticV2Model::ViolinV2,
            expression: 0.68,
            dynamics: 0.64,
            vibrato_depth: 0.22,
            vibrato_rate_hz: 5.0,
            breath_rosin: 0.17,
            attack_bite: 0.26,
            growl_bow_force: 0.38,
            formant_shift: -0.07,
            body_bell_reso: 0.68,
            legato_glide: 0.28,
            waveguide_mix: 0.24,
            room_mix: 0.22,
            master: 0.80,
        },
        // 2: Violin Sul Ponticello
        AcousticV2Preset {
            name: "Violin Sul Ponticello",
            category: "Strings",
            model: AcousticV2Model::ViolinV2,
            expression: 0.74,
            dynamics: 0.70,
            vibrato_depth: 0.12,
            vibrato_rate_hz: 5.7,
            breath_rosin: 0.44,
            attack_bite: 0.56,
            growl_bow_force: 0.28,
            formant_shift: 0.16,
            body_bell_reso: 0.48,
            legato_glide: 0.14,
            waveguide_mix: 0.40,
            room_mix: 0.24,
            master: 0.78,
        },
        // 3: Cello Solo Concert
        AcousticV2Preset {
            name: "Cello Solo Concert",
            category: "Strings",
            model: AcousticV2Model::CelloV2,
            expression: 0.82,
            dynamics: 0.78,
            vibrato_depth: 0.24,
            vibrato_rate_hz: 4.7,
            breath_rosin: 0.24,
            attack_bite: 0.42,
            growl_bow_force: 0.54,
            formant_shift: 0.0,
            body_bell_reso: 0.68,
            legato_glide: 0.26,
            waveguide_mix: 0.28,
            room_mix: 0.20,
            master: 0.80,
        },
        // 4: Cello Warm Chamber
        AcousticV2Preset {
            name: "Cello Warm Chamber",
            category: "Strings",
            model: AcousticV2Model::CelloV2,
            expression: 0.66,
            dynamics: 0.65,
            vibrato_depth: 0.19,
            vibrato_rate_hz: 4.3,
            breath_rosin: 0.19,
            attack_bite: 0.28,
            growl_bow_force: 0.42,
            formant_shift: -0.06,
            body_bell_reso: 0.74,
            legato_glide: 0.32,
            waveguide_mix: 0.24,
            room_mix: 0.24,
            master: 0.80,
        },
        // 5: Trumpet Concert Heroic
        AcousticV2Preset {
            name: "Trumpet Concert Heroic",
            category: "Brass",
            model: AcousticV2Model::TrumpetV2,
            expression: 0.84,
            dynamics: 0.84,
            vibrato_depth: 0.16,
            vibrato_rate_hz: 5.4,
            breath_rosin: 0.22,
            attack_bite: 0.52,
            growl_bow_force: 0.46,
            formant_shift: 0.0,
            body_bell_reso: 0.54,
            legato_glide: 0.12,
            waveguide_mix: 0.20,
            room_mix: 0.18,
            master: 0.80,
        },
        // 6: Trumpet Jazz Expressive
        AcousticV2Preset {
            name: "Trumpet Jazz Expressive",
            category: "Brass",
            model: AcousticV2Model::TrumpetV2,
            expression: 0.78,
            dynamics: 0.80,
            vibrato_depth: 0.30,
            vibrato_rate_hz: 5.2,
            breath_rosin: 0.32,
            attack_bite: 0.48,
            growl_bow_force: 0.38,
            formant_shift: 0.04,
            body_bell_reso: 0.58,
            legato_glide: 0.22,
            waveguide_mix: 0.24,
            room_mix: 0.16,
            master: 0.80,
        },
        // 7: Trumpet Warm Ballad
        AcousticV2Preset {
            name: "Trumpet Warm Ballad",
            category: "Brass",
            model: AcousticV2Model::TrumpetV2,
            expression: 0.62,
            dynamics: 0.58,
            vibrato_depth: 0.26,
            vibrato_rate_hz: 4.8,
            breath_rosin: 0.36,
            attack_bite: 0.26,
            growl_bow_force: 0.28,
            formant_shift: -0.10,
            body_bell_reso: 0.48,
            legato_glide: 0.28,
            waveguide_mix: 0.16,
            room_mix: 0.24,
            master: 0.80,
        },
        // 8: Trombone Orchestral Tenor
        AcousticV2Preset {
            name: "Trombone Orchestral Tenor",
            category: "Brass",
            model: AcousticV2Model::TromboneV2,
            expression: 0.82,
            dynamics: 0.82,
            vibrato_depth: 0.12,
            vibrato_rate_hz: 4.8,
            breath_rosin: 0.22,
            attack_bite: 0.46,
            growl_bow_force: 0.48,
            formant_shift: 0.0,
            body_bell_reso: 0.56,
            legato_glide: 0.32,
            waveguide_mix: 0.22,
            room_mix: 0.20,
            master: 0.80,
        },
        // 9: Trombone Jazz Slide
        AcousticV2Preset {
            name: "Trombone Jazz Slide",
            category: "Brass",
            model: AcousticV2Model::TromboneV2,
            expression: 0.76,
            dynamics: 0.78,
            vibrato_depth: 0.24,
            vibrato_rate_hz: 5.0,
            breath_rosin: 0.30,
            attack_bite: 0.40,
            growl_bow_force: 0.42,
            formant_shift: 0.03,
            body_bell_reso: 0.52,
            legato_glide: 0.52,
            waveguide_mix: 0.24,
            room_mix: 0.16,
            master: 0.80,
        },
        // 10: Tenor Sax Solo Jazz
        AcousticV2Preset {
            name: "Tenor Sax Solo Jazz",
            category: "Woodwinds",
            model: AcousticV2Model::TenorSaxV2,
            expression: 0.80,
            dynamics: 0.78,
            vibrato_depth: 0.28,
            vibrato_rate_hz: 5.1,
            breath_rosin: 0.30,
            attack_bite: 0.46,
            growl_bow_force: 0.12,
            formant_shift: 0.0,
            body_bell_reso: 0.52,
            legato_glide: 0.22,
            waveguide_mix: 0.22,
            room_mix: 0.18,
            master: 0.80,
        },
        // 11: Tenor Sax Warm Subtone
        AcousticV2Preset {
            name: "Tenor Sax Warm Subtone",
            category: "Woodwinds",
            model: AcousticV2Model::TenorSaxV2,
            expression: 0.62,
            dynamics: 0.62,
            vibrato_depth: 0.24,
            vibrato_rate_hz: 4.6,
            breath_rosin: 0.52,
            attack_bite: 0.28,
            growl_bow_force: 0.22,
            formant_shift: -0.05,
            body_bell_reso: 0.58,
            legato_glide: 0.30,
            waveguide_mix: 0.18,
            room_mix: 0.24,
            master: 0.80,
        },
    ];
}

// ============================================================================
// Thiran Allpass Fractional-Delay Waveguide & Sympathetic Open Strings
// ============================================================================

/// Circular delay line with 1st-order Thiran allpass fractional delay.
/// Unity magnitude response across all frequencies, zero high-frequency pitch drift.
#[derive(Clone)]
struct ThiranDelayLine {
    buf: [f32; MAX_WG_DELAY],
    write_idx: usize,
    ap_x1: f32,
    ap_y1: f32,
    last_out: f32,
}

impl ThiranDelayLine {
    fn new() -> Self {
        Self {
            buf: [0.0; MAX_WG_DELAY],
            write_idx: 0,
            ap_x1: 0.0,
            ap_y1: 0.0,
            last_out: 0.0,
        }
    }

    fn clear(&mut self) {
        self.buf.fill(0.0);
        self.write_idx = 0;
        self.ap_x1 = 0.0;
        self.ap_y1 = 0.0;
        self.last_out = 0.0;
    }

    #[inline]
    fn push(&mut self, x: f32) {
        self.buf[self.write_idx] = x;
        self.write_idx = (self.write_idx + 1) & WG_MASK;
    }

    /// Read at fractional delay `delay_samples >= 1.5` using 1st-order Thiran allpass.
    #[inline]
    fn read_thiran(&mut self, delay_samples: f32) -> f32 {
        let d = delay_samples.clamp(1.5, (MAX_WG_DELAY - 8) as f32);
        // Split d = n_int + frac with frac in [0.5, 1.5] so |eta| <= 1/3 (unconditionally stable)
        let n_int = (d - 0.5).floor().max(1.0) as usize;
        let frac = d - n_int as f32;
        let eta = ((1.0 - frac) / (1.0 + frac)).clamp(-0.5, 0.5);

        let r_idx = self.write_idx.wrapping_sub(n_int) & WG_MASK;
        let raw = self.buf[r_idx];
        let y = eta * (raw - self.ap_y1) + self.ap_x1;
        self.ap_x1 = raw;
        self.ap_y1 = y;
        self.last_out = y;
        y
    }

    #[inline]
    fn last(&self) -> f32 {
        self.last_out
    }
}

/// Lightweight sympathetic open-string comb resonator (for Violin G3/D4/A4/E5 & Cello C2/G2/D3/A3).
#[derive(Clone)]
struct SympatheticString {
    buf: [f32; SYMP_DELAY_LEN],
    idx: usize,
    lp: f32,
}

impl SympatheticString {
    fn new() -> Self {
        Self {
            buf: [0.0; SYMP_DELAY_LEN],
            idx: 0,
            lp: 0.0,
        }
    }

    fn clear(&mut self) {
        self.buf.fill(0.0);
        self.idx = 0;
        self.lp = 0.0;
    }

    #[inline]
    fn process(&mut self, input: f32, freq_hz: f32, damp: f32, fs: f32) -> f32 {
        let f0 = freq_hz.clamp(40.0, fs * 0.25);
        let lp_fc = (f0 * 18.0).clamp(600.0, fs * 0.38);
        let pole = lp_pole(lp_fc, fs);
        let phase_delay = pole / (1.0 - pole).max(0.05);
        let d = (fs / f0 - phase_delay).clamp(3.0, (SYMP_DELAY_LEN - 4) as f32);
        let fl = d.floor();
        let i0 = self.idx.wrapping_sub(fl as usize) & SYMP_MASK;
        let i1 = self.idx.wrapping_sub(fl as usize + 1) & SYMP_MASK;
        let frac = d - fl;
        let delayed = self.buf[i0] + frac * (self.buf[i1] - self.buf[i0]);

        self.lp = (1.0 - pole) * delayed + pole * self.lp;
        // Free open-string decay: ~3 * sqrt(f0) dB/s; damped when bowed/fingered
        let per_period_gain = 10.0_f32.powf(-3.0 * f0.sqrt() / f0 / 20.0);
        let g = (per_period_gain * (1.0 - 0.45 * damp.clamp(0.0, 1.0))).clamp(0.5, 0.9992);
        let fb = (self.lp * g + input * 0.032).clamp(-1.0, 1.0);
        self.buf[self.idx] = fb;
        self.idx = (self.idx + 1) & SYMP_MASK;
        self.lp
    }
}

// ============================================================================
// 16-Band ZDF-SVF Residual Noise Filter Bank (HPSS Rosin / Breath Profile)
// ============================================================================

#[derive(Clone)]
struct NoiseFilterBank {
    a1: [f32; NOISE_BANDS],
    a2: [f32; NOISE_BANDS],
    a3: [f32; NOISE_BANDS],
    k: [f32; NOISE_BANDS],
    ic1: [f32; NOISE_BANDS],
    ic2: [f32; NOISE_BANDS],
}

impl NoiseFilterBank {
    fn new(sample_rate: f32) -> Self {
        let mut bank = Self {
            a1: [0.0; NOISE_BANDS],
            a2: [0.0; NOISE_BANDS],
            a3: [0.0; NOISE_BANDS],
            k: [0.0; NOISE_BANDS],
            ic1: [0.0; NOISE_BANDS],
            ic2: [0.0; NOISE_BANDS],
        };
        bank.set_sample_rate(sample_rate);
        bank
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        let fs = sample_rate.max(8000.0);
        let fmin = 120.0_f32;
        let fmax = 10_000.0_f32.min(fs * 0.42);
        let log_min = fmin.ln();
        let log_max = fmax.ln();
        for b in 0..NOISE_BANDS {
            let frac = b as f32 / (NOISE_BANDS - 1) as f32;
            let fc = (log_min + frac * (log_max - log_min)).exp();
            let q = 3.2;
            let g = (PI * fc / fs).tan();
            let k = 1.0 / q;
            let a1 = 1.0 / (1.0 + g * (g + k));
            self.a1[b] = a1;
            self.a2[b] = g * a1;
            self.a3[b] = g * g * a1;
            self.k[b] = k;
        }
    }

    fn clear(&mut self) {
        self.ic1.fill(0.0);
        self.ic2.fill(0.0);
    }

    #[inline]
    fn process(&mut self, white: f32, weights: &[f32; NOISE_BANDS]) -> f32 {
        let mut sum = 0.0_f32;
        for b in 0..NOISE_BANDS {
            let v3 = white - self.ic2[b];
            let v1 = self.a1[b] * self.ic1[b] + self.a2[b] * v3;
            let v2 = self.ic2[b] + self.a2[b] * self.ic1[b] + self.a3[b] * v3;
            self.ic1[b] = 2.0 * v1 - self.ic1[b];
            self.ic2[b] = 2.0 * v2 - self.ic2[b];
            sum += (v1 * self.k[b]) * weights[b];
        }
        sum
    }
}

// ============================================================================
// Coupled Nonlinear Physical Waveguide Core
// ============================================================================

#[derive(Clone)]
struct PhysicalWaveguide {
    delay_main: ThiranDelayLine,
    delay_sub: ThiranDelayLine,
    dc_block: SrDcBlocker,
    loop_lp: f32,
    corner_lp: f32,
    loop_sat: Adaa1Tanh,
    cuivre_sat: Adaa1Tanh,
    lip_svf: CytomicSvf,
    body_svf_a: CytomicSvf,
    body_svf_b: CytomicSvf,
    body_svf_c: CytomicSvf,
    body_svf_d: CytomicSvf,
    symp_strings: [SympatheticString; 4],
    out_dc: SrDcBlocker,
    env_follow: f32,
}

impl PhysicalWaveguide {
    fn new(sample_rate: f32) -> Self {
        Self {
            delay_main: ThiranDelayLine::new(),
            delay_sub: ThiranDelayLine::new(),
            dc_block: SrDcBlocker::new(sample_rate, 15.0),
            loop_lp: 0.0,
            corner_lp: 0.0,
            loop_sat: Adaa1Tanh::new(),
            cuivre_sat: Adaa1Tanh::new(),
            lip_svf: CytomicSvf::new(),
            body_svf_a: CytomicSvf::new(),
            body_svf_b: CytomicSvf::new(),
            body_svf_c: CytomicSvf::new(),
            body_svf_d: CytomicSvf::new(),
            symp_strings: [
                SympatheticString::new(),
                SympatheticString::new(),
                SympatheticString::new(),
                SympatheticString::new(),
            ],
            out_dc: SrDcBlocker::new(sample_rate, 18.0),
            env_follow: 0.0,
        }
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.dc_block.set_sample_rate(sample_rate, 15.0);
        self.out_dc.set_sample_rate(sample_rate, 18.0);
    }

    fn clear(&mut self) {
        self.delay_main.clear();
        self.delay_sub.clear();
        self.dc_block.clear();
        self.loop_lp = 0.0;
        self.corner_lp = 0.0;
        self.loop_sat.clear();
        self.cuivre_sat.clear();
        self.lip_svf.clear();
        self.body_svf_a.clear();
        self.body_svf_b.clear();
        self.body_svf_c.clear();
        self.body_svf_d.clear();
        for s in &mut self.symp_strings {
            s.clear();
        }
        self.out_dc.clear();
        self.env_follow = 0.0;
    }

    #[inline]
    fn process_sample(
        &mut self,
        model: AcousticV2Model,
        freq_hz: f32,
        fs: f32,
        drive_pressure: f32,
        force_or_growl: f32,
        body_reso: f32,
        formant_shift: f32,
        cuivre_amt: f32,
        white_noise: f32,
    ) -> (f32, f32) {
        let f0 = freq_hz.max(40.0);
        let period = (fs / f0).clamp(6.0, (MAX_WG_DELAY - 16) as f32);

        let raw = match model {
            AcousticV2Model::ViolinV2 | AcousticV2Model::CelloV2 => {
                // Calibrated bowed-string waveguide with sul ponticello <-> sul tasto bow position
                let beta = (0.11 + 0.06 * (0.5 - force_or_growl) - 0.16 * formant_shift)
                    .clamp(0.045, 0.26);
                let damp_fc = if model == AcousticV2Model::ViolinV2 {
                    (26.0 * f0 * (0.75 + 0.45 * drive_pressure)).clamp(2400.0, fs * 0.42)
                } else {
                    (22.0 * f0 * (0.75 + 0.45 * drive_pressure)).clamp(1500.0, fs * 0.40)
                };
                let pole = lp_pole(damp_fc, fs);
                let lp_delay = pole / (1.0 - pole).max(0.05);

                let eff_period = (period - lp_delay - 0.25).max(4.0);
                let bridge_d = (eff_period * beta).max(1.6);
                let neck_d = (eff_period - bridge_d).max(1.6);

                let br_raw = self.delay_sub.read_thiran(bridge_d);
                self.loop_lp = (1.0 - pole) * br_raw + pole * self.loop_lp;

                // Physical per-period string decay: loss_r0 * sqrt(f0) dB/s
                let loss_r0 = if model == AcousticV2Model::ViolinV2 { 3.4 } else { 3.0 };
                let loss_db = loss_r0 * f0.sqrt() / f0;
                let half_refl = 10.0_f32.powf(-0.5 * loss_db / 20.0).clamp(0.90, 0.9992);
                let bridge_refl = -half_refl * self.loop_lp;
                let nut_refl = -half_refl * self.delay_main.read_thiran(neck_d);

                let v_str = bridge_refl + nut_refl;
                let v_new = if drive_pressure > 1e-4 {
                    let v_bow =
                        (0.06 + 0.32 * drive_pressure) * (drive_pressure * 12.0).min(1.0)
                            + 0.015 * white_noise * drive_pressure;
                    let dv = v_bow - v_str;

                    // Stick-slip friction reflection coefficient
                    let slope = 4.6 - 3.2 * force_or_growl;
                    let x = (slope * dv + 0.001).abs() + 0.75;
                    let x2 = x * x;
                    let mu = (1.0 / (x2 * x2)).clamp(0.01, 0.98) * (drive_pressure * 8.0).min(1.0);
                    let raw_new = self.loop_sat.process(self.dc_block.process(dv * mu));

                    // Bow-position & bow-pressure Helmholtz corner-rounding LP
                    let kc = (13.0
                        * 3.0_f32.powf(force_or_growl - 0.5)
                        * (0.11 / beta).powf(1.1))
                    .clamp(2.5, 0.30 * fs / f0);
                    let cp = lp_pole((kc * f0).clamp(400.0, fs * 0.38), fs);
                    self.corner_lp = (1.0 - cp) * raw_new + cp * self.corner_lp;
                    self.corner_lp
                } else {
                    self.corner_lp *= sr_decay(0.004, fs);
                    0.0
                };

                self.delay_main.push((bridge_refl + v_new).clamp(-1.5, 1.5));
                self.delay_sub.push((nut_refl + v_new).clamp(-1.5, 1.5));

                // Calibrated 4-formant wooden body: Helmholtz A0, B1-, B1+, and Bridge Hill
                let f_scale = (1.0 + 0.35 * formant_shift).clamp(0.70, 1.45);
                let (f_a0, f_b1m, f_b1p, f_bh) = if model == AcousticV2Model::ViolinV2 {
                    (276.0 * f_scale, 464.0 * f_scale, 538.0 * f_scale, 2480.0 * f_scale)
                } else {
                    (100.0 * f_scale, 184.0 * f_scale, 265.0 * f_scale, 1180.0 * f_scale)
                };
                let beta_comp = (beta / 0.11).clamp(0.55, 1.85);
                let b_out = self.delay_sub.last() * beta_comp;
                let res_a0 = self.body_svf_a.process(b_out, f_a0, 8.0, SvfMode::Bp12, fs);
                let res_b1m = self.body_svf_b.process(b_out, f_b1m, 7.5, SvfMode::Bp12, fs);
                let res_b1p = self.body_svf_c.process(b_out, f_b1p, 7.5, SvfMode::Bp12, fs);
                let res_bh = self.body_svf_d.process(b_out, f_bh, 2.3, SvfMode::Bp12, fs);

                // Sympathetic open strings (auto-damped when bowing near that open string)
                let open_freqs: [f32; 4] = if model == AcousticV2Model::ViolinV2 {
                    [196.0, 293.66, 440.0, 659.25] // G3, D4, A4, E5
                } else {
                    [65.41, 98.0, 146.83, 220.0] // C2, G2, D3, A3
                };
                let mut symp_sum = 0.0_f32;
                for i in 0..4 {
                    let ratio = (f0 / open_freqs[i]).max(open_freqs[i] / f0);
                    let damp = if drive_pressure > 0.01 && ratio < 1.04 {
                        1.0
                    } else {
                        0.0
                    };
                    symp_sum += self.symp_strings[i].process(b_out, open_freqs[i], damp, fs);
                }
                let body_sum = res_a0 * 0.52 + res_b1m * 0.34 + res_b1p * 0.42 + res_bh * 0.30;
                b_out * 0.45 + (body_sum + symp_sum * 0.24) * body_reso
            }
            AcousticV2Model::TrumpetV2 | AcousticV2Model::TromboneV2 => {
                // Cook/Scavone lip-reed pressure-controlled brass waveguide
                let bore_d = (period - 1.0).max(2.0);
                let damp_fc = if model == AcousticV2Model::TrumpetV2 {
                    3400.0 + 4800.0 * drive_pressure
                } else {
                    2200.0 + 3400.0 * drive_pressure
                };
                let pole = lp_pole(damp_fc, fs);
                let bore_raw = self.delay_main.read_thiran(bore_d);
                self.loop_lp = (1.0 - pole) * bore_raw + pole * self.loop_lp;
                let p_bore = 0.86 * self.loop_lp;

                let breath_gate = (drive_pressure * 16.0).min(1.0);
                let p_mouth =
                    (0.35 + 0.65 * drive_pressure) * breath_gate * (1.0 + 0.03 * white_noise);
                let dp = p_mouth - p_bore;

                // Resonant lip valve tuned to f0 (slight tension offset from force_or_growl)
                let lip_fc = f0 * (0.94 + 0.14 * force_or_growl);
                let lip_pos = self.lip_svf.process(dp, lip_fc, 6.5, SvfMode::Bp12, fs);
                let area = (lip_pos * lip_pos * 2.2).clamp(0.0, 1.0);
                let scattered = area * p_mouth + (1.0 - area) * p_bore;

                let p_next = self.loop_sat.process(self.dc_block.process(scattered));
                self.delay_main.push(p_next);

                // Brass bell radiation highpass/presence + cuivré shock-wave steepening
                let bell_fc = if model == AcousticV2Model::TrumpetV2 { 1350.0 } else { 720.0 };
                let bell = self.body_svf_a.process(p_next, bell_fc, 1.6 + 1.4 * body_reso, SvfMode::Bp12, fs);
                let base = p_next * 0.65 + bell * 0.60 * body_reso;
                if cuivre_amt > 0.001 {
                    let drive = 1.0 + 2.8 * cuivre_amt;
                    let steep = self.cuivre_sat.process((base + 0.14 * cuivre_amt) * drive) / drive;
                    let flare = self.body_svf_b.process(steep, bell_fc * 1.9, 1.8, SvfMode::Bp12, fs);
                    base * (1.0 - 0.35 * cuivre_amt) + (steep + flare * 0.45) * cuivre_amt
                } else {
                    base
                }
            }
            AcousticV2Model::TenorSaxV2 => {
                // Scavone conical-bore reed waveguide ("Saxofony" reflection)
                let pos = 0.20_f32;
                let d0 = ((1.0 - pos) * period - 0.5).max(1.6);
                let d1 = (pos * period).max(1.6);

                let damp_fc = 2800.0 + 3800.0 * drive_pressure;
                let pole = lp_pole(damp_fc, fs);
                let main_raw = self.delay_main.read_thiran(d0);
                self.loop_lp = (1.0 - pole) * main_raw + pole * self.loop_lp;

                let temp = -0.93 * self.loop_lp;
                let p_bore = temp - self.delay_sub.read_thiran(d1);
                let breath_gate = (drive_pressure * 16.0).min(1.0);
                let p_mouth =
                    (0.45 + 0.55 * drive_pressure) * breath_gate * (1.0 + 0.04 * white_noise);
                let dp = p_mouth - p_bore;

                // Reed reflection table with embouchure stiffness
                let reed_offset = 0.68;
                let reed_slope = 0.24 + 0.26 * force_or_growl;
                let reed = (reed_offset + reed_slope * dp).clamp(-1.0, 1.0);
                let p_in = self.loop_sat.process(self.dc_block.process(p_mouth - dp * reed - temp));

                self.delay_sub.push(temp.clamp(-1.5, 1.5));
                self.delay_main.push(p_in);

                let sax_formant = self.body_svf_a.process(p_bore, 1050.0, 2.2, SvfMode::Bp12, fs);
                p_bore * 0.60 + sax_formant * 0.55 * body_reso
            }
        };

        let clean = self.out_dc.process(raw);
        let env_coeff = sr_decay(0.012, fs);
        self.env_follow = env_coeff * self.env_follow + (1.0 - env_coeff) * clean.abs();
        (clean, self.env_follow)
    }
}

// ============================================================================
// Parameter Specifications (14 Wired VST/CLAP Controls)
// ============================================================================

pub const ACOUSTIC_V2_PARAM_SPECS: &[ParamSpec] = &[
    ParamSpec::new(0, "Model", "Instrument", 0.0, 4.0, 0.0, "", true),
    ParamSpec::new(1, "Expression", "Articulation", 0.0, 1.0, 0.80, "", false),
    ParamSpec::new(2, "Dynamics", "Articulation", 0.0, 1.0, 0.78, "", false),
    ParamSpec::new(3, "Vibrato Depth", "Expression", 0.0, 1.0, 0.26, "", false),
    ParamSpec::new(4, "Vibrato Rate", "Expression", 2.5, 8.5, 5.2, "Hz", false),
    ParamSpec::new(5, "Breath/Rosin", "Exciter", 0.0, 1.0, 0.26, "", false),
    ParamSpec::new(6, "Attack Bite", "Exciter", 0.0, 1.0, 0.44, "", false),
    ParamSpec::new(7, "Growl/Bow Force", "Exciter", 0.0, 1.0, 0.40, "", false),
    ParamSpec::new(8, "Formant Shift", "Body", -0.5, 0.5, 0.0, "", false),
    ParamSpec::new(9, "Body/Bell Reso", "Body", 0.0, 1.0, 0.56, "", false),
    ParamSpec::new(10, "Legato Glide", "Expression", 0.0, 1.0, 0.22, "", false),
    ParamSpec::new(11, "Waveguide Mix", "Hybrid", 0.0, 1.0, 0.22, "", false),
    ParamSpec::new(12, "Room Mix", "Space", 0.0, 1.0, 0.18, "", false),
    ParamSpec::new(13, "Master", "Output", 0.0, 1.0, 0.80, "", false),
];

// ============================================================================
// SYMP Acoustic v2 Engine
// ============================================================================

/// Closed-loop spectrally calibrated physical-modeling + measured-formant acoustic engine.
#[derive(Clone)]
pub struct SympAcousticV2Engine {
    sample_rate: f32,
    model: AcousticV2Model,
    rng: DetRng,
    waveguide: PhysicalWaveguide,
    noise_bank: NoiseFilterBank,
    scratch_svf: CytomicSvf,
    cuivre_harmonic_sat: Adaa1Tanh,
    space: FdnSpace,

    // Log-frequency formant lookup constants
    log_fmin: f32,
    inv_log_span: f32,

    // Raw parameter storage (native ranges matching ACOUSTIC_V2_PARAM_SPECS)
    p_expression: f32,
    p_dynamics: f32,
    p_vibrato_depth: f32,
    p_vibrato_rate_hz: f32,
    p_breath_rosin: f32,
    p_attack_bite: f32,
    p_growl_bow_force: f32,
    p_formant_shift: f32,
    p_body_bell_reso: f32,
    p_legato_glide: f32,
    p_waveguide_mix: f32,
    p_room_mix: f32,
    p_master: f32,

    // Per-sample smoothers (zero zipper noise)
    s_expression: Smoother,
    s_dynamics: Smoother,
    s_vibrato_depth: Smoother,
    s_vibrato_rate: Smoother,
    s_breath_rosin: Smoother,
    s_growl_force: Smoother,
    s_formant_shift: Smoother,
    s_body_reso: Smoother,
    s_wg_mix: Smoother,
    s_room_mix: Smoother,
    s_master: Smoother,

    // Voice & articulation state
    active_note: Option<u8>,
    target_midi: f32,
    pitch_smoother: Smoother,
    pitch_bend_semitones: f32,
    note_velocity: f32,
    gate_env: Smoother,
    phase: f32,
    vibrato_phase: f32,
    vibrato_onset: f32,
    vib_wander_phase: f32,
    growl_phase: f32,
    human_drift_lp: f32,

    // Instrument-specific transient envelopes
    attack_transient_env: f32,
    scoop_env: f32,
    legato_dip_env: f32,
    key_or_valve_env: f32,
    key_click_lp: f32,

    // Pre-allocated noise weights (zero alloc in process)
    cached_noise_w: [f32; NOISE_BANDS],
}

impl SympAcousticV2Engine {
    pub fn new(sample_rate: f32, model: AcousticV2Model) -> Self {
        let fs = sample_rate.max(8000.0);
        let log_fmin = ENV_FMIN.ln();
        let inv_log_span = (ENV_BINS - 1) as f32 / (ENV_FMAX.ln() - log_fmin);
        let mut eng = Self {
            sample_rate: fs,
            model,
            rng: DetRng::new(0x5359_4D50_4143_5632),
            waveguide: PhysicalWaveguide::new(fs),
            noise_bank: NoiseFilterBank::new(fs),
            scratch_svf: CytomicSvf::new(),
            cuivre_harmonic_sat: Adaa1Tanh::new(),
            space: FdnSpace::new(fs),
            log_fmin,
            inv_log_span,
            p_expression: 0.80,
            p_dynamics: 0.78,
            p_vibrato_depth: 0.26,
            p_vibrato_rate_hz: 5.2,
            p_breath_rosin: 0.26,
            p_attack_bite: 0.44,
            p_growl_bow_force: 0.40,
            p_formant_shift: 0.0,
            p_body_bell_reso: 0.56,
            p_legato_glide: 0.22,
            p_waveguide_mix: 0.22,
            p_room_mix: 0.18,
            p_master: 0.80,
            s_expression: Smoother::new(0.80, 5.0, fs),
            s_dynamics: Smoother::new(0.78, 8.0, fs),
            s_vibrato_depth: Smoother::new(0.26, 8.0, fs),
            s_vibrato_rate: Smoother::new(5.2, 15.0, fs),
            s_breath_rosin: Smoother::new(0.26, 8.0, fs),
            s_growl_force: Smoother::new(0.40, 10.0, fs),
            s_formant_shift: Smoother::new(0.0, 15.0, fs),
            s_body_reso: Smoother::new(0.56, 12.0, fs),
            s_wg_mix: Smoother::new(0.22, 12.0, fs),
            s_room_mix: Smoother::new(0.18, 15.0, fs),
            s_master: Smoother::new(0.80, 5.0, fs),
            active_note: None,
            target_midi: 69.0,
            pitch_smoother: Smoother::new(69.0, 22.0, fs),
            pitch_bend_semitones: 0.0,
            note_velocity: 0.85,
            gate_env: Smoother::new(0.0, 28.0, fs),
            phase: 0.0,
            vibrato_phase: 0.0,
            vibrato_onset: 0.0,
            vib_wander_phase: 0.0,
            growl_phase: 0.0,
            human_drift_lp: 0.0,
            attack_transient_env: 0.0,
            scoop_env: 0.0,
            legato_dip_env: 0.0,
            key_or_valve_env: 0.0,
            key_click_lp: 0.0,
            cached_noise_w: model.sms_model().noise_mf,
        };
        let default_preset = match model {
            AcousticV2Model::ViolinV2 => 0,
            AcousticV2Model::CelloV2 => 3,
            AcousticV2Model::TrumpetV2 => 5,
            AcousticV2Model::TromboneV2 => 8,
            AcousticV2Model::TenorSaxV2 => 10,
        };
        eng.apply_preset_immediate(AcousticV2Preset::ALL[default_preset]);
        eng
    }

    pub fn from_preset(sample_rate: f32, preset: AcousticV2Preset) -> Self {
        let mut eng = Self::new(sample_rate, preset.model);
        eng.apply_preset_immediate(preset);
        eng
    }

    #[inline]
    pub fn model(&self) -> AcousticV2Model {
        self.model
    }

    fn apply_preset_immediate(&mut self, p: AcousticV2Preset) {
        self.model = p.model;
        self.p_expression = p.expression;
        self.p_dynamics = p.dynamics;
        self.p_vibrato_depth = p.vibrato_depth;
        self.p_vibrato_rate_hz = p.vibrato_rate_hz;
        self.p_breath_rosin = p.breath_rosin;
        self.p_attack_bite = p.attack_bite;
        self.p_growl_bow_force = p.growl_bow_force;
        self.p_formant_shift = p.formant_shift;
        self.p_body_bell_reso = p.body_bell_reso;
        self.p_legato_glide = p.legato_glide;
        self.p_waveguide_mix = p.waveguide_mix;
        self.p_room_mix = p.room_mix;
        self.p_master = p.master;

        self.s_expression.reset(p.expression);
        self.s_dynamics.reset(p.dynamics);
        self.s_vibrato_depth.reset(p.vibrato_depth);
        self.s_vibrato_rate.reset(p.vibrato_rate_hz);
        self.s_breath_rosin.reset(p.breath_rosin);
        self.s_growl_force.reset(p.growl_bow_force);
        self.s_formant_shift.reset(p.formant_shift);
        self.s_body_reso.reset(p.body_bell_reso);
        self.s_wg_mix.reset(p.waveguide_mix);
        self.s_room_mix.reset(p.room_mix);
        self.s_master.reset(p.master);
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let fs = sample_rate.max(8000.0);
        self.sample_rate = fs;
        self.waveguide.set_sample_rate(fs);
        self.noise_bank.set_sample_rate(fs);
        self.space = FdnSpace::new(fs);
        self.s_expression.set_time_ms(5.0, fs);
        self.s_dynamics.set_time_ms(8.0, fs);
        self.s_vibrato_depth.set_time_ms(8.0, fs);
        self.s_vibrato_rate.set_time_ms(15.0, fs);
        self.s_breath_rosin.set_time_ms(8.0, fs);
        self.s_growl_force.set_time_ms(10.0, fs);
        self.s_formant_shift.set_time_ms(15.0, fs);
        self.s_body_reso.set_time_ms(12.0, fs);
        self.s_wg_mix.set_time_ms(12.0, fs);
        self.s_room_mix.set_time_ms(15.0, fs);
        self.s_master.set_time_ms(5.0, fs);
        self.gate_env.set_time_ms(28.0, fs);
        self.pitch_smoother.set_time_ms(22.0, fs);
    }

    pub fn reset(&mut self) {
        self.rng = DetRng::new(0x5359_4D50_4143_5632);
        self.waveguide.clear();
        self.noise_bank.clear();
        self.scratch_svf.clear();
        self.cuivre_harmonic_sat.clear();
        self.space.clear();
        self.active_note = None;
        self.pitch_bend_semitones = 0.0;
        self.gate_env.reset(0.0);
        self.phase = 0.0;
        self.vibrato_phase = 0.0;
        self.vibrato_onset = 0.0;
        self.vib_wander_phase = 0.0;
        self.growl_phase = 0.0;
        self.human_drift_lp = 0.0;
        self.attack_transient_env = 0.0;
        self.scoop_env = 0.0;
        self.legato_dip_env = 0.0;
        self.key_or_valve_env = 0.0;
        self.key_click_lp = 0.0;
    }

    #[inline]
    fn sample_envelope(&self, sms: &SmsModelData, f_hz: f32, dyn_level: f32) -> f32 {
        let pos = ((f_hz.max(ENV_FMIN).ln() - self.log_fmin) * self.inv_log_span)
            .clamp(0.0, (ENV_BINS - 2) as f32);
        let idx = pos as usize;
        let frac = pos - idx as f32;

        let (e0, e1) = if dyn_level <= 0.5 {
            let t = dyn_level * 2.0;
            (
                sms.env_pp[idx] + t * (sms.env_mf[idx] - sms.env_pp[idx]),
                sms.env_pp[idx + 1] + t * (sms.env_mf[idx + 1] - sms.env_pp[idx + 1]),
            )
        } else {
            let t = (dyn_level - 0.5) * 2.0;
            (
                sms.env_mf[idx] + t * (sms.env_ff[idx] - sms.env_mf[idx]),
                sms.env_mf[idx + 1] + t * (sms.env_ff[idx + 1] - sms.env_mf[idx + 1]),
            )
        };
        e0 + frac * (e1 - e0)
    }

    fn note_on(&mut self, note: u8, velocity: f32) {
        let was_active = self.active_note.is_some();
        self.active_note = Some(note);
        self.target_midi = note as f32;
        self.note_velocity = velocity.clamp(0.05, 1.0);

        // Model-specific legato & attack gestures
        let glide_ms = match self.model {
            AcousticV2Model::TromboneV2 => 22.0 + 185.0 * self.p_legato_glide,
            AcousticV2Model::ViolinV2 | AcousticV2Model::CelloV2 => {
                16.0 + 120.0 * self.p_legato_glide
            }
            AcousticV2Model::TrumpetV2 => 10.0 + 65.0 * self.p_legato_glide,
            AcousticV2Model::TenorSaxV2 => 14.0 + 95.0 * self.p_legato_glide,
        };

        if was_active {
            // Legato transition: bow-change re-articulation, valve click, slide glissando, or key click
            self.pitch_smoother.set_time_ms(glide_ms, self.sample_rate);
            self.pitch_smoother.set_target(self.target_midi);
            self.legato_dip_env = match self.model {
                AcousticV2Model::ViolinV2 | AcousticV2Model::CelloV2 => 0.85, // Bow-change dip
                AcousticV2Model::TrumpetV2 => 0.65,                            // Valve transition dip
                AcousticV2Model::TromboneV2 => 0.35,                           // Smooth slide
                AcousticV2Model::TenorSaxV2 => 0.60,                           // Breath slur
            };
            self.attack_transient_env = 0.32 * self.p_attack_bite;
            self.key_or_valve_env = 1.0;
            self.vibrato_onset *= 0.45;
        } else {
            // Smooth 5 ms pitch glide if previous note is still ringing in release tail (zero click)
            if self.gate_env.current() > 0.005 || self.waveguide.env_follow > 1e-3 {
                self.pitch_smoother.set_time_ms(5.0, self.sample_rate);
                self.pitch_smoother.set_target(self.target_midi);
            } else {
                self.pitch_smoother.reset(self.target_midi);
            }
            self.scoop_env = match self.model {
                AcousticV2Model::TrumpetV2 | AcousticV2Model::TromboneV2 => 0.85,
                AcousticV2Model::TenorSaxV2 => 0.90,
                AcousticV2Model::ViolinV2 | AcousticV2Model::CelloV2 => 0.30,
            };
            self.attack_transient_env = (0.45 + 0.55 * self.note_velocity) * self.p_attack_bite;
            self.legato_dip_env = 0.0;
            self.key_or_valve_env = 0.85;
            self.vibrato_onset = 0.0;

            let base_attack_ms = match self.model {
                AcousticV2Model::ViolinV2 => 82.0 - 26.0 * self.note_velocity,
                AcousticV2Model::CelloV2 => 94.0 - 28.0 * self.note_velocity,
                AcousticV2Model::TrumpetV2 => 36.0 - 12.0 * self.note_velocity,
                AcousticV2Model::TromboneV2 => 58.0 - 18.0 * self.note_velocity,
                AcousticV2Model::TenorSaxV2 => 34.0 - 16.0 * self.note_velocity,
            };
            self.gate_env
                .set_time_ms(base_attack_ms.max(8.0), self.sample_rate);
        }
        self.gate_env.set_target(1.0);
    }

    fn note_off(&mut self, note: u8) {
        if self.active_note == Some(note) {
            self.active_note = None;
            let rel_ms = if self.model.is_string() { 75.0 } else { 42.0 };
            self.gate_env.set_time_ms(rel_ms, self.sample_rate);
            self.gate_env.set_target(0.0);
        }
    }

    #[inline]
    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => self.note_on(note, velocity),
            SympEventKind::NoteOff { note } => self.note_off(note),
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_semitones = semitones.clamp(-24.0, 24.0);
            }
            SympEventKind::ControlChange { cc, value } => {
                let v = value.clamp(0.0, 1.0);
                match cc {
                    1 => {
                        self.p_vibrato_depth = v;
                        self.s_vibrato_depth.set_target(v);
                    }
                    2 | 11 => {
                        self.p_expression = v;
                        self.s_expression.set_target(v);
                    }
                    74 => {
                        self.p_growl_bow_force = v;
                        self.s_growl_force.set_target(v);
                    }
                    _ => {}
                }
            }
            SympEventKind::ChannelPressure { pressure } => {
                let v = pressure.clamp(0.0, 1.0);
                self.p_growl_bow_force = v;
                self.s_growl_force.set_target(v);
            }
            SympEventKind::ParamSet { id, norm } => {
                let v = norm.clamp(0.0, 1.0);
                match id {
                    symp_model::ParamId::Expression => {
                        self.p_expression = v;
                        self.s_expression.set_target(v);
                    }
                    symp_model::ParamId::VibratoDepth => {
                        self.p_vibrato_depth = v;
                        self.s_vibrato_depth.set_target(v);
                    }
                    symp_model::ParamId::VibratoRate => {
                        let hz = 2.5 + 6.0 * v;
                        self.p_vibrato_rate_hz = hz;
                        self.s_vibrato_rate.set_target(hz);
                    }
                    symp_model::ParamId::RosinNoise => {
                        self.p_breath_rosin = v;
                        self.s_breath_rosin.set_target(v);
                    }
                    symp_model::ParamId::BowPressure => {
                        self.p_growl_bow_force = v;
                        self.s_growl_force.set_target(v);
                    }
                    symp_model::ParamId::BodyResonance => {
                        self.p_body_bell_reso = v;
                        self.s_body_reso.set_target(v);
                    }
                    symp_model::ParamId::PortamentoMs => {
                        self.p_legato_glide = v;
                    }
                    symp_model::ParamId::RoomMix => {
                        self.p_room_mix = v;
                        self.s_room_mix.set_target(v);
                    }
                    symp_model::ParamId::MasterGain => {
                        self.p_master = v;
                        self.s_master.set_target(v);
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    #[inline]
    fn process_voice_sample(&mut self) -> f32 {
        let fs = self.sample_rate;
        let expr = self.s_expression.next();
        let dynamics = self.s_dynamics.next();
        let vib_depth = self.s_vibrato_depth.next();
        let vib_rate = self.s_vibrato_rate.next();
        let breath_rosin = self.s_breath_rosin.next();
        let growl_force = self.s_growl_force.next();
        let formant_shift = self.s_formant_shift.next();
        let body_reso = self.s_body_reso.next();
        let wg_mix = self.s_wg_mix.next();

        let white = self.rng.next_bipolar();
        let drift_pole = lp_pole(1.8, fs);
        self.human_drift_lp = (1.0 - drift_pole) * white + drift_pole * self.human_drift_lp;
        // Scale white-noise LP RMS by sqrt(fs / 48k) for 48k/96k sample-rate invariance
        let human_drift = (self.human_drift_lp * 14.0 * (fs / 48_000.0).sqrt()).clamp(-1.0, 1.0);

        // Sample-rate-invariant transient envelope decays
        self.scoop_env *= sr_decay(0.038, fs);
        self.attack_transient_env *= sr_decay(0.026, fs);
        self.legato_dip_env *= sr_decay(0.032, fs);
        self.key_or_valve_env *= sr_decay(0.005, fs);

        // Coupled vibrato onset + CC11 bloom with natural pre-delay & subtle depth/rate wander
        if self.active_note.is_some() {
            let onset_s = if self.model.is_string() { 0.32 } else { 0.34 };
            self.vibrato_onset = (self.vibrato_onset + 1.0 / (onset_s * fs)).min(1.0);
        } else {
            self.vibrato_onset = (self.vibrato_onset - 1.0 / (0.10 * fs)).max(0.0);
        }
        self.vib_wander_phase += 0.53 / fs;
        if self.vib_wander_phase >= 1.0 {
            self.vib_wander_phase -= 1.0;
        }
        let vib_depth_wander = 1.0 + 0.14 * (self.vib_wander_phase * 0.7 * TAU).cos();
        self.vibrato_phase += (vib_rate + 0.18 * human_drift) / fs;
        if self.vibrato_phase >= 1.0 {
            self.vibrato_phase -= 1.0;
        }
        let vib_wave = (self.vibrato_phase * TAU).sin();
        let vib_u = ((self.vibrato_onset - 0.14) / 0.86).clamp(0.0, 1.0);
        let vib_env = vib_u * vib_u * (3.0 - 2.0 * vib_u);
        // Vibrato blooms slightly with CC11 expression
        let vib_bloom = (0.75 + 0.45 * expr) * vib_depth_wander;
        let vib_semi = match self.model {
            AcousticV2Model::TenorSaxV2 => (vib_wave - 0.22) * vib_depth * 0.20 * vib_env * vib_bloom,
            AcousticV2Model::ViolinV2 | AcousticV2Model::CelloV2 => {
                vib_wave * vib_depth * 0.26 * vib_env * vib_bloom
            }
            AcousticV2Model::TrumpetV2 | AcousticV2Model::TromboneV2 => {
                vib_wave * vib_depth * 0.16 * vib_env * vib_bloom
            }
        };

        // 32 Hz vocal-tract AM growl (Tenor Sax primary, subtle brass flutter/growl)
        self.growl_phase += (32.0 + 2.5 * human_drift) / fs;
        if self.growl_phase >= 1.0 {
            self.growl_phase -= 1.0;
        }
        let growl_wave = (self.growl_phase * TAU).sin();
        let growl_mod = if self.model == AcousticV2Model::TenorSaxV2 {
            1.0 - growl_force * 0.30 * (0.5 + 0.5 * growl_wave)
        } else {
            1.0
        };

        let scoop_semi = match self.model {
            AcousticV2Model::TenorSaxV2 => -0.22 * self.scoop_env,
            AcousticV2Model::TrumpetV2 | AcousticV2Model::TromboneV2 => -0.18 * self.scoop_env,
            AcousticV2Model::ViolinV2 | AcousticV2Model::CelloV2 => -0.06 * self.scoop_env,
        };

        let (fmin, fmax) = self.model.pitch_range_hz();
        let midi_pitch =
            self.pitch_smoother.next() + self.pitch_bend_semitones + vib_semi + scoop_semi;
        let freq_hz = midi_note_to_hz(midi_pitch).clamp(fmin, fmax);

        self.phase += freq_hz / fs;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
        }

        let gate = self.gate_env.next();
        if gate < 1e-5 && self.waveguide.env_follow < 1e-5 {
            return 0.0;
        }

        // Coupled CC11/CC2 articulation: drives pressure, dynamics, brightness, noise & vibrato
        let legato_scale = 1.0 - 0.18 * self.legato_dip_env;
        let dyn_level =
            (expr * (0.38 + 0.62 * self.note_velocity) * (0.45 + 0.55 * dynamics) * legato_scale)
                .clamp(0.0, 1.0);

        // Brass shock-wave cuivré brightening above CC11 > 0.72
        let cuivre_amt = if self.model.is_brass() && expr > 0.72 {
            ((expr - 0.72) / 0.28).clamp(0.0, 1.0) * dynamics
        } else {
            0.0
        };

        // 1. Coupled Nonlinear Physical Waveguide
        let (wg_sig, wg_env) = self.waveguide.process_sample(
            self.model,
            freq_hz,
            fs,
            dyn_level * gate,
            growl_force,
            body_reso,
            formant_shift,
            cuivre_amt,
            white,
        );

        // 2. Measured 48-Harmonic Phase-Synchronous Formant Bank
        let sms = self.model.sms_model();
        let formant_scale = (1.0 - 0.55 * formant_shift).clamp(0.55, 1.65);
        let phi = self.phase * TAU;
        let c1 = phi.cos();
        let s1 = phi.sin();
        let two_c1 = 2.0 * c1;
        let nyquist_limit = fs * 0.45;

        // Subtle high-dynamic brightness tilt coupled to CC11, cuivré, and bow force/embouchure
        let bright_tilt = if self.model.is_brass() {
            0.24 * cuivre_amt + 0.16 * (dyn_level - 0.45)
        } else if self.model.is_string() {
            0.34 * (growl_force - 0.25) + 0.42 * dyn_level
        } else {
            0.28 * (growl_force - 0.15) + 0.36 * dyn_level
        };

        let mut s_prev2 = 0.0_f32;
        let mut s_prev1 = s1;
        let a1 = self.sample_envelope(sms, freq_hz * formant_scale, dyn_level);
        let mut harm_sum = a1 * s1;

        for k in 2..=MAX_HARMONICS {
            let fk = freq_hz * k as f32;
            if fk >= nyquist_limit {
                break;
            }
            let s_k = two_c1 * s_prev1 - s_prev2;
            s_prev2 = s_prev1;
            s_prev1 = s_k;

            let mut a_k = self.sample_envelope(sms, fk * formant_scale, dyn_level);
            if bright_tilt.abs() > 1e-4 {
                let oct = (k as f32).log2();
                a_k *= (1.0 + bright_tilt * oct * 0.16).clamp(0.35, 2.2);
            }
            let nyq_taper = ((nyquist_limit - fk) / 1500.0).clamp(0.0, 1.0);
            harm_sum += a_k * nyq_taper * s_k;
        }

        // Apply subtle brass cuivré wave-steepening to harmonic bank when CC11 > 0.72
        let harm_shaped = if cuivre_amt > 0.001 {
            let drv = 1.0 + 1.15 * cuivre_amt;
            self.cuivre_harmonic_sat.process(harm_sum * drv) / drv
        } else {
            harm_sum
        };

        // 3. 16-Band ZDF-SVF Shaped Residual Rosin / Breath Noise
        for b in 0..NOISE_BANDS {
            self.cached_noise_w[b] = if dyn_level <= 0.5 {
                let t = dyn_level * 2.0;
                sms.noise_pp[b] + t * (sms.noise_mf[b] - sms.noise_pp[b])
            } else {
                let t = (dyn_level - 0.5) * 2.0;
                sms.noise_mf[b] + t * (sms.noise_ff[b] - sms.noise_mf[b])
            };
        }
        let base_nr = if dyn_level <= 0.5 {
            let t = dyn_level * 2.0;
            sms.noise_ratio_pp + t * (sms.noise_ratio_mf - sms.noise_ratio_pp)
        } else {
            let t = (dyn_level - 0.5) * 2.0;
            sms.noise_ratio_mf + t * (sms.noise_ratio_ff - sms.noise_ratio_mf)
        };
        let shaped_noise = self.noise_bank.process(white, &self.cached_noise_w);

        // Velocity-dependent attack transient (bow-hair scratch / lip-buzz / sax chiff)
        let trans_fc = match self.model {
            AcousticV2Model::ViolinV2 => 3200.0,
            AcousticV2Model::CelloV2 => 2200.0,
            AcousticV2Model::TrumpetV2 => 1650.0,
            AcousticV2Model::TromboneV2 => 920.0,
            AcousticV2Model::TenorSaxV2 => 2600.0,
        };
        let trans_burst =
            self.scratch_svf.process(white, trans_fc, 2.0, SvfMode::Bp12, fs) * self.attack_transient_env;

        // Key-click (Sax) or valve-click (Trumpet) micro-transient
        let click_pole = lp_pole(1200.0, fs);
        self.key_click_lp =
            (1.0 - click_pole) * (white * self.key_or_valve_env) + click_pole * self.key_click_lp;
        let mech_click = match self.model {
            AcousticV2Model::TenorSaxV2 => self.key_click_lp * 0.022,
            AcousticV2Model::TrumpetV2 => self.key_click_lp * 0.012,
            _ => 0.0,
        };

        // Coupled noise gain calibrated via closed-loop HPSS HNR matching against real CC0 WAVs
        let model_noise_cal = match self.model {
            AcousticV2Model::ViolinV2 => 13.0,
            AcousticV2Model::CelloV2 => 15.0,
            AcousticV2Model::TrumpetV2 => 5.6,
            AcousticV2Model::TromboneV2 => 7.0,
            AcousticV2Model::TenorSaxV2 => 4.2,
        };
        let noise_gain =
            base_nr * model_noise_cal * (0.45 + 1.85 * breath_rosin) * (1.20 - 0.30 * dyn_level);

        // Hybrid fusion: measured harmonic formant bank + physical waveguide + shaped residual noise
        let breath_am = 1.0 + 0.025 * human_drift + 0.04 * vib_wave * vib_depth * vib_env;
        let dyn_gain = (0.16 + 0.84 * dyn_level) * breath_am * growl_mod;
        let amp_env = gate * dyn_gain;

        // Subtle micro-modulation from physical waveguide envelope adds organic life
        let wg_life = 1.0 + 0.06 * (wg_env - 0.15).clamp(-0.15, 0.25);
        let harm_component = harm_shaped * 0.46 * wg_life * (1.0 - 0.25 * wg_mix);
        let wg_component = wg_sig * 0.18 * wg_mix;
        let trans_gain = match self.model {
            AcousticV2Model::ViolinV2 | AcousticV2Model::CelloV2 | AcousticV2Model::TenorSaxV2 => 0.12,
            AcousticV2Model::TrumpetV2 | AcousticV2Model::TromboneV2 => 0.04,
        };
        let noise_component = shaped_noise * noise_gain + trans_burst * trans_gain;

        // On bowed strings, let the physical waveguide + sympathetic open strings ring out
        // freely after bow-lift instead of hard-gating the release tail.
        let out = if self.model.is_string() {
            (harm_component + noise_component) * amp_env
                + wg_component * dyn_gain * gate.max(0.65)
                + mech_click
        } else {
            (harm_component + wg_component + noise_component) * amp_env + mech_click
        };
        if out.is_finite() {
            out
        } else {
            self.waveguide.clear();
            0.0
        }
    }

    pub fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;

        for i in 0..frames {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            let mono = self.process_voice_sample();
            let room_mix = self.s_room_mix.next();
            let master_norm = self.s_master.next();
            let master_db = -24.0 + 30.0 * master_norm;
            let master_lin = 10.0_f32.powf(master_db * 0.05);

            let (wet_l, wet_r) = self.space.process(mono);
            let dry_gain = 1.0 - room_mix * 0.34;
            out_l[i] = soft_limit((mono * dry_gain + wet_l * room_mix) * master_lin);
            out_r[i] = soft_limit((mono * dry_gain + wet_r * room_mix) * master_lin);
        }

        while ev_idx < events.len() {
            self.handle_event(events[ev_idx].kind);
            ev_idx += 1;
        }
    }
}

impl SympInstrument for SympAcousticV2Engine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.acoustic_v2"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Acoustic V2"
    }

    fn category(&self) -> &'static str {
        "Acoustic"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        ACOUSTIC_V2_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.model.as_index() as f32,
            1 => self.p_expression,
            2 => self.p_dynamics,
            3 => self.p_vibrato_depth,
            4 => self.p_vibrato_rate_hz,
            5 => self.p_breath_rosin,
            6 => self.p_attack_bite,
            7 => self.p_growl_bow_force,
            8 => self.p_formant_shift,
            9 => self.p_body_bell_reso,
            10 => self.p_legato_glide,
            11 => self.p_waveguide_mix,
            12 => self.p_room_mix,
            13 => self.p_master,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let Some(spec) = ACOUSTIC_V2_PARAM_SPECS.get(id as usize) else {
            return;
        };
        let v = spec.clamp(value);
        match id {
            0 => {
                let next_model = AcousticV2Model::from_index(v as usize);
                if next_model != self.model {
                    self.model = next_model;
                    self.waveguide.clear();
                }
            }
            1 => {
                self.p_expression = v;
                self.s_expression.set_target(v);
            }
            2 => {
                self.p_dynamics = v;
                self.s_dynamics.set_target(v);
            }
            3 => {
                self.p_vibrato_depth = v;
                self.s_vibrato_depth.set_target(v);
            }
            4 => {
                self.p_vibrato_rate_hz = v;
                self.s_vibrato_rate.set_target(v);
            }
            5 => {
                self.p_breath_rosin = v;
                self.s_breath_rosin.set_target(v);
            }
            6 => {
                self.p_attack_bite = v;
            }
            7 => {
                self.p_growl_bow_force = v;
                self.s_growl_force.set_target(v);
            }
            8 => {
                self.p_formant_shift = v;
                self.s_formant_shift.set_target(v);
            }
            9 => {
                self.p_body_bell_reso = v;
                self.s_body_reso.set_target(v);
            }
            10 => {
                self.p_legato_glide = v;
            }
            11 => {
                self.p_waveguide_mix = v;
                self.s_wg_mix.set_target(v);
            }
            12 => {
                self.p_room_mix = v;
                self.s_room_mix.set_target(v);
            }
            13 => {
                self.p_master = v;
                self.s_master.set_target(v);
            }
            _ => {}
        }
    }

    fn preset_count(&self) -> usize {
        AcousticV2Preset::ALL.len()
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(AcousticV2Preset::ALL.len() - 1);
        let p = AcousticV2Preset::ALL[idx];
        PresetMeta {
            index: idx,
            name: p.name,
            category: p.category,
            author: "SYMP Factory",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(AcousticV2Preset::ALL.len() - 1);
        let p = AcousticV2Preset::ALL[idx];
        let model_changed = p.model != self.model;
        self.model = p.model;
        self.p_expression = p.expression;
        self.p_dynamics = p.dynamics;
        self.p_vibrato_depth = p.vibrato_depth;
        self.p_vibrato_rate_hz = p.vibrato_rate_hz;
        self.p_breath_rosin = p.breath_rosin;
        self.p_attack_bite = p.attack_bite;
        self.p_growl_bow_force = p.growl_bow_force;
        self.p_formant_shift = p.formant_shift;
        self.p_body_bell_reso = p.body_bell_reso;
        self.p_legato_glide = p.legato_glide;
        self.p_waveguide_mix = p.waveguide_mix;
        self.p_room_mix = p.room_mix;
        self.p_master = p.master;

        self.s_expression.set_target(p.expression);
        self.s_dynamics.set_target(p.dynamics);
        self.s_vibrato_depth.set_target(p.vibrato_depth);
        self.s_vibrato_rate.set_target(p.vibrato_rate_hz);
        self.s_breath_rosin.set_target(p.breath_rosin);
        self.s_growl_force.set_target(p.growl_bow_force);
        self.s_formant_shift.set_target(p.formant_shift);
        self.s_body_reso.set_target(p.body_bell_reso);
        self.s_wg_mix.set_target(p.waveguide_mix);
        self.s_room_mix.set_target(p.room_mix);
        self.s_master.set_target(p.master);

        if model_changed {
            self.waveguide.clear();
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        SympAcousticV2Engine::set_sample_rate(self, sr);
    }

    fn reset(&mut self) {
        SympAcousticV2Engine::reset(self);
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        SympAcousticV2Engine::process(self, events, out_l, out_r);
    }
}

// ============================================================================
// Unit Tests (Compile & Run with `rustc --edition 2021 -D warnings --test`)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn render_blocks(eng: &mut SympAcousticV2Engine, note: u8, blocks: usize) -> (f32, f32) {
        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];
        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note,
                velocity: 0.88,
            },
        }];
        let mut peak = 0.0_f32;
        let mut energy = 0.0_f32;
        for blk in 0..blocks {
            let evs: &[SympEvent] = if blk == 0 { &note_on } else { &[] };
            eng.process(evs, &mut out_l, &mut out_r);
            for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                assert!(l.is_finite() && r.is_finite(), "Non-finite output detected!");
                peak = peak.max(l.abs()).max(r.abs());
                energy += l * l + r * r;
            }
        }
        let rms = (energy / (blocks as f32 * 128.0)).sqrt();
        (rms, peak)
    }

    #[test]
    fn all_five_models_and_twelve_presets_render_bounded_audible_audio() {
        let test_notes = [69_u8, 69, 69, 60, 60, 74, 74, 74, 60, 60, 72, 72];
        for idx in 0..AcousticV2Preset::ALL.len() {
            let mut eng = SympAcousticV2Engine::new(48_000.0, AcousticV2Model::ViolinV2);
            eng.load_preset(idx);
            let meta = eng.preset_meta(idx);
            let (rms, peak) = render_blocks(&mut eng, test_notes[idx], 320);
            assert!(rms > 0.015, "Preset {} too quiet: rms={rms}", meta.name);
            assert!(peak <= 1.0, "Preset {} exceeded 1.0: peak={peak}", meta.name);
        }
    }

    #[test]
    fn brass_cuivre_and_legato_transitions_remain_stable() {
        for &model in &[
            AcousticV2Model::ViolinV2,
            AcousticV2Model::CelloV2,
            AcousticV2Model::TrumpetV2,
            AcousticV2Model::TromboneV2,
            AcousticV2Model::TenorSaxV2,
        ] {
            let mut eng = SympAcousticV2Engine::new(48_000.0, model);
            let mut l = [0.0_f32; 64];
            let mut r = [0.0_f32; 64];
            let n1 = [SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn {
                    note: 60,
                    velocity: 0.92,
                },
            }];
            let cc_ff = [SympEvent {
                sample_offset: 8,
                kind: SympEventKind::ControlChange {
                    cc: 11,
                    value: 0.98,
                },
            }];
            let n2 = [SympEvent {
                sample_offset: 16,
                kind: SympEventKind::NoteOn {
                    note: 65,
                    velocity: 0.90,
                },
            }];
            let mut peak = 0.0_f32;
            for blk in 0..360 {
                let evs: &[SympEvent] = match blk {
                    0 => &n1,
                    100 => &cc_ff,
                    180 => &n2,
                    _ => &[],
                };
                eng.process(evs, &mut l, &mut r);
                for (&sl, &sr) in l.iter().zip(r.iter()) {
                    assert!(sl.is_finite() && sr.is_finite());
                    peak = peak.max(sl.abs()).max(sr.abs());
                }
            }
            assert!(peak <= 1.0 && peak > 0.05, "Model {:?} peak={peak}", model);
        }
    }

    #[test]
    fn bit_deterministic_across_replays_and_reset() {
        let events = [
            SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn {
                    note: 64,
                    velocity: 0.86,
                },
            },
            SympEvent {
                sample_offset: 32,
                kind: SympEventKind::ControlChange {
                    cc: 11,
                    value: 0.92,
                },
            },
        ];
        for &model in &[
            AcousticV2Model::ViolinV2,
            AcousticV2Model::CelloV2,
            AcousticV2Model::TrumpetV2,
            AcousticV2Model::TromboneV2,
            AcousticV2Model::TenorSaxV2,
        ] {
            let mut a = SympAcousticV2Engine::new(48_000.0, model);
            let mut b = SympAcousticV2Engine::new(48_000.0, model);
            let (mut al, mut ar, mut bl, mut br) =
                ([0.0; 256], [0.0; 256], [0.0; 256], [0.0; 256]);
            a.process(&events, &mut al, &mut ar);
            b.process(&events, &mut bl, &mut br);
            assert_eq!(al, bl);
            assert_eq!(ar, br);

            a.reset();
            b.reset();
            a.process(&events, &mut al, &mut ar);
            b.process(&events, &mut bl, &mut br);
            assert_eq!(al, bl);
            assert_eq!(ar, br);
        }
    }

    #[test]
    fn sample_rate_invariance_48k_and_96k() {
        for &model in &[
            AcousticV2Model::ViolinV2,
            AcousticV2Model::CelloV2,
            AcousticV2Model::TrumpetV2,
            AcousticV2Model::TromboneV2,
            AcousticV2Model::TenorSaxV2,
        ] {
            let mut eng48 = SympAcousticV2Engine::new(48_000.0, model);
            let (rms48, peak48) = render_blocks(&mut eng48, 64, 240);

            let mut eng96 = SympAcousticV2Engine::new(48_000.0, model);
            eng96.set_sample_rate(96_000.0);
            eng96.reset();
            let (rms96, peak96) = render_blocks(&mut eng96, 64, 480);

            assert!(rms48 > 0.015 && peak48 <= 1.0);
            assert!(rms96 > 0.015 && peak96 <= 1.0);
            let ratio = rms96 / rms48.max(1e-6);
            assert!(
                (0.65..=1.50).contains(&ratio),
                "Model {:?} 96k/48k RMS drift: rms48={rms48}, rms96={rms96}, ratio={ratio}",
                model
            );
        }
    }

    #[test]
    fn symp_instrument_trait_surface_and_param_roundtrip() {
        let mut eng = SympAcousticV2Engine::new(48_000.0, AcousticV2Model::ViolinV2);
        assert_eq!(eng.instrument_id(), "org.symp.acoustic_v2");
        assert_eq!(eng.display_name(), "SYMP Acoustic V2");
        assert_eq!(eng.category(), "Acoustic");
        assert_eq!(eng.param_specs().len(), 14);
        assert_eq!(eng.preset_count(), 12);

        for spec in eng.param_specs() {
            let mid = 0.5 * (spec.min + spec.max);
            let expected = spec.clamp(mid);
            eng.set_param(spec.id, mid);
            let got = eng.get_param(spec.id);
            assert!(
                (got - expected).abs() < 1e-5,
                "Param {} mismatch: expected {expected}, got {got}",
                spec.name
            );
        }
    }

    #[test]
    fn strings_release_ring_out_naturally_without_hard_gate() {
        for &model in &[AcousticV2Model::ViolinV2, AcousticV2Model::CelloV2] {
            let mut eng = SympAcousticV2Engine::new(48_000.0, model);
            eng.set_param(12, 0.0); // dry room so we test direct string/sympathetic ring-out
            let mut l = [0.0_f32; 64];
            let mut r = [0.0_f32; 64];
            let on = [SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn {
                    note: if model == AcousticV2Model::ViolinV2 { 69 } else { 50 },
                    velocity: 0.85,
                },
            }];
            let off = [SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOff {
                    note: if model == AcousticV2Model::ViolinV2 { 69 } else { 50 },
                },
            }];
            let mut tail_energy = 0.0_f32;
            for blk in 0..420 {
                let evs: &[SympEvent] = match blk {
                    0 => &on,
                    200 => &off,
                    _ => &[],
                };
                eng.process(evs, &mut l, &mut r);
                if (290..380).contains(&blk) {
                    for (&sl, &sr) in l.iter().zip(r.iter()) {
                        assert!(sl.is_finite() && sr.is_finite());
                        tail_energy += sl * sl + sr * sr;
                    }
                }
            }
            assert!(
                tail_energy > 1e-6,
                "Model {:?} expected natural dry string/sympathetic release tail, got {tail_energy}",
                model
            );
        }
    }
}
