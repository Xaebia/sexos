//! Pure-Rust Vibrational Modeling Percussion Designer DSP Engine.
//!
//! Zero-dependency, real-time-safe physical modeling percussion synthesizer
//! featuring:
//! - Dual-path Exciter (Sine/Multi-Impact FM Impulse + Granular/Dense Filtered Noise
//!   with `-20..+20 ms` time-alignment delay).
//! - 4-band coupled 2-pole resonant Modal Filters with instantaneous energy-driven
//!   membrane tension pitch modulation (`energy_pitch_mod_12` / `34`).
//! - Continuous energy-accumulating Waveguide Resonator with Harmonic delay,
//!   2D orthogonal Givens-rotation Scattering Matrices (`Matrix 1` & `Matrix 2`),
//!   4-stage cascaded Allpass Diffuser, Parallel Combs, Muffler, and energy/noise
//!   modulators.
//! - Final Processing (Body, High Boost, 12-mode Character saturation/voicing,
//!   musical drum-bus Compression, Keyboard Tracking) + 12-size Stage Room Simulator
//!   with 3 absorption sets, 2D XY stage positioning, and source delay modes.
//! - 7-Macro Expressivity & Modulation Matrix (`M1–M7`) with curve shapers and
//!   per-macro LFOs, full [`PmsInstrument`] implementation, deterministic 5-domain
//!   [`Wear`], and 24 calibrated factory presets.

use std::f64::consts::PI;

use crate::dsp::{Biquad, DcBlocker, DelayLine, OnePole, Rng, TWO_PI, midi_to_hz};
use crate::instrument::{ControlGroup, ControlSpec, PmsInstrument};
use crate::reverb::StageAmbience;
use crate::wear::{Wear, WearDomain};

const MAX_VOICES: usize = 36; // up to 32 active + 4 extra smooth fadeout voices
const NUM_MODAL_BANDS: usize = 4;
const NUM_DIFFUSER_STAGES: usize = 4;
const NUM_COMBS: usize = 3;
const MAX_MULTI_TAPS: usize = 8;

/// Per-voice strike telemetry for the 3D VRIL Resonance Pad (multi-point
/// drumhead surface indentations & interfering circular wave ripples).
#[derive(Clone, Copy, Debug, Default)]
pub struct VoiceStrikeTelemetry {
    /// Normalized strike X position on the circular head (-1.0..+1.0).
    pub x: f32,
    /// Normalized strike Y position on the circular head (-1.0..+1.0).
    pub y: f32,
    /// Instantaneous physical vibrational energy (0.0..1.0).
    pub energy: f32,
    /// Instantaneous wave propagation phase in radians (0..2π).
    pub phase: f32,
}

/// Fast, accurate Bessel functions J_0(x), J_1(x), J_2(x) for radial circular
/// membrane strike-position modal weighting (exact nodal circles & diameters).
#[inline]
fn bessel_j0(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 8.0 {
        let y = x * x;
        let ans1 = 57568490574.0
            + y * (-13362590354.0
                + y * (651619640.7
                    + y * (-11214424.18 + y * (77392.33017 + y * (-184.9052456)))));
        let ans2 = 57568490411.0
            + y * (1029532985.0
                + y * (9494680.718 + y * (59272.64853 + y * (267.8532712 + y))));
        ans1 / ans2
    } else {
        let z = 8.0 / ax;
        let y = z * z;
        let xx = ax - 0.785398164;
        let ans1 = 1.0 + y * (-0.1098628627e-2 + y * (0.2734510407e-4 + y * (-0.2073370639e-5 + y * 0.2093887211e-6)));
        let ans2 = -0.1562499995e-1 + y * (0.1430488765e-3 + y * (-0.6911147651e-5 + y * (0.7621095161e-6 - y * 0.934935152e-7)));
        (0.636619772 / ax).sqrt() * (xx.cos() * ans1 - z * xx.sin() * ans2)
    }
}

#[inline]
fn bessel_j1(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 8.0 {
        let y = x * x;
        let ans1 = x
            * (72362614232.0
                + y * (-7895059235.0
                    + y * (242396853.1
                        + y * (-2972611.439 + y * (15704.48260 + y * (-30.16036606))))));
        let ans2 = 144725228442.0
            + y * (2300535178.0
                + y * (18583304.74 + y * (99447.43394 + y * (376.9991397 + y))));
        ans1 / ans2
    } else {
        let z = 8.0 / ax;
        let y = z * z;
        let xx = ax - 2.356194491;
        let ans1 = 1.0 + y * (0.183105e-2 + y * (-0.3516396496e-4 + y * (0.2457520174e-5 + y * (-0.240337019e-6))));
        let ans2 = 0.04687499995 + y * (-0.2002690873e-3 + y * (0.8449199096e-5 + y * (-0.88228987e-6 + y * 0.105787412e-6)));
        let ans = (0.636619772 / ax).sqrt() * (xx.cos() * ans1 - z * xx.sin() * ans2);
        if x < 0.0 { -ans } else { ans }
    }
}

#[inline]
fn bessel_j2(x: f64) -> f64 {
    if x.abs() < 1e-4 {
        0.125 * x * x
    } else {
        (2.0 / x) * bessel_j1(x) - bessel_j0(x)
    }
}

#[inline]
fn bessel_j3(x: f64) -> f64 {
    if x.abs() < 1e-3 {
        (x * x * x) / 48.0
    } else {
        (4.0 / x) * bessel_j2(x) - bessel_j1(x)
    }
}

/// Bessel radial modal weights for circular membrane modes as a function of
/// normalized strike radius `r` in `0.0 (center) .. 1.0 (rim)`:
/// - Low bands (0, 1) follow `J_0` (strong at center, dropping toward rim).
/// - Upper bands (2, 3) follow `J_1`, `J_2`, `J_3` (suppressed at center, blooming toward rim).
#[inline]
fn bessel_membrane_weights(r: f64) -> [f64; NUM_MODAL_BANDS] {
    let r = r.clamp(0.0, 0.96);
    let j0 = bessel_j0(2.4048255577 * r).abs();
    let j1 = bessel_j1(3.8317059702 * r).abs();
    let j2 = bessel_j2(5.1356223018 * r).abs();
    let j3 = bessel_j3(6.3801618959 * r).abs();
    let w0 = (0.28 + 0.72 * j0).clamp(0.25, 1.05);
    let w1 = (0.35 + 0.65 * (0.75 * j0 + 0.55 * j1)).clamp(0.30, 1.15);
    let w2 = (0.28 + 1.35 * j1 + 0.95 * j2).clamp(0.28, 1.45);
    let w3 = (0.22 + 1.45 * j2 + 1.55 * j3 + 0.45 * r).clamp(0.22, 1.65);
    [w0, w1, w2, w3]
}

/// All 24 calibrated factory presets for [`PercussionDesigner`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PercDesignerPreset {
    Snare1,
    SnareBrush,
    Kick808,
    BigDrum,
    HiBongo,
    Conga1,
    HiTabla,
    MidTabla,
    LoTabla,
    Darbuka1,
    MalletTaiko,
    HiHatElectro,
    Crash,
    RideCrashMallet,
    Bell2,
    Cowbell1,
    Agogo,
    Claps1,
    CabasaShaker,
    PlasticBlock,
    EthnoCan,
    SynthBass90s,
    SynthLead,
    TimpaniHybrid,
}

impl PercDesignerPreset {
    /// All 24 factory presets in canonical order.
    pub const ALL: [PercDesignerPreset; 24] = [
        Self::Snare1,
        Self::SnareBrush,
        Self::Kick808,
        Self::BigDrum,
        Self::HiBongo,
        Self::Conga1,
        Self::HiTabla,
        Self::MidTabla,
        Self::LoTabla,
        Self::Darbuka1,
        Self::MalletTaiko,
        Self::HiHatElectro,
        Self::Crash,
        Self::RideCrashMallet,
        Self::Bell2,
        Self::Cowbell1,
        Self::Agogo,
        Self::Claps1,
        Self::CabasaShaker,
        Self::PlasticBlock,
        Self::EthnoCan,
        Self::SynthBass90s,
        Self::SynthLead,
        Self::TimpaniHybrid,
    ];

    /// Human-readable preset name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Snare1 => "Snare 1",
            Self::SnareBrush => "Snare Brush",
            Self::Kick808 => "Kick 808",
            Self::BigDrum => "Big Drum",
            Self::HiBongo => "Hi Bongo",
            Self::Conga1 => "Conga 1",
            Self::HiTabla => "Hi Tabla",
            Self::MidTabla => "Mid Tabla",
            Self::LoTabla => "Lo Tabla",
            Self::Darbuka1 => "Darbuka 1",
            Self::MalletTaiko => "Mallet Taiko",
            Self::HiHatElectro => "HiHat Electro",
            Self::Crash => "Crash",
            Self::RideCrashMallet => "Ride Crash Mallet",
            Self::Bell2 => "Bell 2",
            Self::Cowbell1 => "Cowbell 1",
            Self::Agogo => "Agogo",
            Self::Claps1 => "Claps 1",
            Self::CabasaShaker => "Cabasa Shaker",
            Self::PlasticBlock => "Plastic Block",
            Self::EthnoCan => "Ethno Can",
            Self::SynthBass90s => "Synth Bass 90s",
            Self::SynthLead => "Synth Lead",
            Self::TimpaniHybrid => "Timpani Hybrid",
        }
    }

    /// Default audition MIDI note for this preset.
    pub const fn default_note(self) -> u8 {
        match self {
            Self::Kick808 => 36,
            Self::BigDrum | Self::LoTabla | Self::MalletTaiko | Self::TimpaniHybrid => 48,
            Self::SynthBass90s => 48,
            _ => 60,
        }
    }
}

/// Look up a [`PercDesignerPreset`] by name (case-insensitive, ignores spaces/underscores/hyphens).
pub fn preset_by_name(name: &str) -> Option<PercDesignerPreset> {
    let norm: String = name
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    match norm.as_str() {
        "snare1" | "snare" => Some(PercDesignerPreset::Snare1),
        "snarebrush" | "snare1brush" | "brushsnare" => Some(PercDesignerPreset::SnareBrush),
        "kick808" | "analogkick808" | "808kick" | "kick" => Some(PercDesignerPreset::Kick808),
        "bigdrum" | "bigdrum2" | "bassdrum" => Some(PercDesignerPreset::BigDrum),
        "hibongo" | "bongo" => Some(PercDesignerPreset::HiBongo),
        "conga1" | "conga" => Some(PercDesignerPreset::Conga1),
        "hitabla" => Some(PercDesignerPreset::HiTabla),
        "midtabla" | "tabla" => Some(PercDesignerPreset::MidTabla),
        "lotabla" => Some(PercDesignerPreset::LoTabla),
        "darbuka1" | "darbuka" => Some(PercDesignerPreset::Darbuka1),
        "mallettaiko" | "taiko" => Some(PercDesignerPreset::MalletTaiko),
        "hihatelectro" | "hihatelectroacoustic" | "hihat" => Some(PercDesignerPreset::HiHatElectro),
        "crash" | "crashcymbal" => Some(PercDesignerPreset::Crash),
        "ridecrashmallet" | "ridecrash1mallet" | "ride" => Some(PercDesignerPreset::RideCrashMallet),
        "bell2" | "bell" => Some(PercDesignerPreset::Bell2),
        "cowbell1" | "cowbell" => Some(PercDesignerPreset::Cowbell1),
        "agogo" | "agogobell" => Some(PercDesignerPreset::Agogo),
        "claps1" | "claps" | "clap" => Some(PercDesignerPreset::Claps1),
        "cabasashaker" | "cabasa" | "shaker" => Some(PercDesignerPreset::CabasaShaker),
        "plasticblock" | "woodblock" | "block" => Some(PercDesignerPreset::PlasticBlock),
        "ethnocan" | "can" => Some(PercDesignerPreset::EthnoCan),
        "synthbass90s" | "synthbass" => Some(PercDesignerPreset::SynthBass90s),
        "synthlead" | "lead" => Some(PercDesignerPreset::SynthLead),
        "timpanihybrid" | "timpani" => Some(PercDesignerPreset::TimpaniHybrid),
        _ => None,
    }
}

/// Global legato / voice-stealing mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LegatoMode {
    Poly,
    Interval(u8), // 1..=12 semitones
    MonoLegato,
}

/// Note-off release behavior.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReleaseMode {
    Noise,
    NoiseAndResonator,
}

/// Exciter impulse generator mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImpulseMode {
    SineImp,
    MultiImp,
}

/// Resonator muffler damping mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MufflerMode {
    Off,
    Half,
    Full,
}

/// Diagnostic / sound-design signal-path bypass mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MultiBypass {
    Off,
    ResonatorBypass,
    FinalProcBypass,
    ExciterModalOnly,
}

/// 12 Room Sizes matching SWAM Room Simulator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoomSize {
    MediumSmall1,
    MediumSmall2,
    MediumSmall3,
    Medium1,
    Medium2,
    Medium3,
    Large1,
    Large2,
    Large3,
    ExtraLarge1,
    ExtraLarge2,
    ExtraLarge3,
}

impl RoomSize {
    pub fn from_norm(v: f64) -> Self {
        let idx = ((v.clamp(0.0, 1.0) * 11.0).round() as usize).min(11);
        match idx {
            0 => Self::MediumSmall1,
            1 => Self::MediumSmall2,
            2 => Self::MediumSmall3,
            3 => Self::Medium1,
            4 => Self::Medium2,
            5 => Self::Medium3,
            6 => Self::Large1,
            7 => Self::Large2,
            8 => Self::Large3,
            9 => Self::ExtraLarge1,
            10 => Self::ExtraLarge2,
            _ => Self::ExtraLarge3,
        }
    }

    pub fn to_norm(self) -> f64 {
        (self as usize) as f64 / 11.0
    }

    /// Exact exponential T60 ladder (ms) measured across the 12 SWAM Room Sizes:
    /// 543 -> 612 -> 672 -> 836 -> 910 -> 1104 -> 1109 -> 1538 -> 2398 -> 2537 -> 3042 -> 3532 ms.
    pub fn target_t60_ms(self) -> f64 {
        const LADDER_MS: [f64; 12] = [
            543.0, 612.0, 672.0, 836.0, 910.0, 1104.0, 1109.0, 1538.0, 2398.0, 2537.0, 3042.0, 3532.0,
        ];
        LADDER_MS[self as usize]
    }

    fn stage_scale(self) -> f64 {
        // Map 543..3532 ms exponentially onto StageAmbience room_size [0.38..1.48]
        let t = ((self.target_t60_ms() / 543.0).ln() / (3532.0_f64 / 543.0).ln()).clamp(0.0, 1.0);
        0.38 + t * 1.10
    }
}

/// 3 Room Absorption Material sets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbsorptionSet {
    High,
    Medium,
    Low,
}

impl AbsorptionSet {
    pub fn from_norm(v: f64) -> Self {
        if v < 0.33 {
            Self::High
        } else if v < 0.67 {
            Self::Medium
        } else {
            Self::Low
        }
    }

    pub fn to_norm(self) -> f64 {
        match self {
            Self::High => 0.0,
            Self::Medium => 0.5,
            Self::Low => 1.0,
        }
    }

    fn damping_factor(self) -> f64 {
        match self {
            Self::High => 0.78,
            Self::Medium => 0.48,
            Self::Low => 0.22,
        }
    }
}

/// Reverb tail modulation depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReverbMod {
    Off,
    Medium,
    High,
}

/// Direct source arrival delay mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceDelayMode {
    NoDelay,
    RealDelay,
    Nearest,
}

/// Per-band modal filter configuration.
#[derive(Clone, Copy, Debug)]
pub struct ModalBandParams {
    pub freq_hz: f64,
    pub feedback: f64,     // 0.64..1.00 (maps to modal T60 / Q)
    pub impulse_send: f64, // 0.0..1.0
    pub noise_send: f64,   // 0.0..1.0
}

/// Macro curve shaper + optional LFO for M1–M4.
#[derive(Clone, Copy, Debug)]
pub struct MacroShaper {
    pub value: f64,        // raw input 0..1
    pub shape: f64,        // -1.0..1.0 (exponential/logarithmic curve)
    pub symmetry: f64,     // 0.0..1.0 (0.5 = symmetric)
    pub in_min: f64,       // 0.0..1.0
    pub in_max: f64,       // 0.0..1.0
    pub out_min: f64,      // 0.0..1.0
    pub out_max: f64,      // 0.0..1.0
    pub invert: bool,
    pub lfo_enabled: bool,
    pub lfo_rate_hz: f64,
    pub lfo_depth: f64,
    lfo_phase: f64,
}

impl Default for MacroShaper {
    fn default() -> Self {
        Self {
            value: 0.0,
            shape: 0.0,
            symmetry: 0.5,
            in_min: 0.0,
            in_max: 1.0,
            out_min: 0.0,
            out_max: 1.0,
            invert: false,
            lfo_enabled: false,
            lfo_rate_hz: 2.0,
            lfo_depth: 0.0,
            lfo_phase: 0.0,
        }
    }
}

impl MacroShaper {
    pub fn evaluate(&mut self, dt_s: f64) -> f64 {
        let mut x = self.value;
        if self.lfo_enabled && self.lfo_depth > 0.0 {
            self.lfo_phase = (self.lfo_phase + dt_s * self.lfo_rate_hz) % 1.0;
            let lfo = 0.5 * (1.0 + (TWO_PI * self.lfo_phase).sin());
            x = (x + self.lfo_depth * (lfo - 0.5)).clamp(0.0, 1.0);
        }
        let span = (self.in_max - self.in_min).max(1e-4);
        let mut t = ((x - self.in_min) / span).clamp(0.0, 1.0);
        if self.invert {
            t = 1.0 - t;
        }
        // Symmetry bias
        let sym = self.symmetry.clamp(0.05, 0.95);
        t = if t < sym {
            0.5 * (t / sym)
        } else {
            0.5 + 0.5 * ((t - sym) / (1.0 - sym))
        };
        // Shape curve
        let exp = (2.0_f64).powf(-self.shape.clamp(-1.0, 1.0) * 2.0);
        t = t.powf(exp);
        self.out_min + t * (self.out_max - self.out_min)
    }
}

/// Target parameter for per-preset M1–M4 macro routing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MacroTarget {
    None,
    NoiseLevel,
    NoiseCutoff,
    NoiseDecay,
    ResFeedback,
    ResPitch,
    ResLpCutoff,
    DiffuserDecay,
    DiffuserDetune,
    ModalFeedback,
    BodyGain,
    HighBoostGain,
    Matrix1Rot,
    StrikePosition,
}

#[derive(Clone, Copy, Debug)]
pub struct MacroRoute {
    pub target: MacroTarget,
    pub amount: f64, // bipolar modulation depth
}

impl MacroRoute {
    pub const NONE: Self = Self { target: MacroTarget::None, amount: 0.0 };
    pub const fn new(target: MacroTarget, amount: f64) -> Self {
        Self { target, amount }
    }
}

/// Complete parameter set for [`PercussionDesigner`].
#[derive(Clone, Copy, Debug)]
pub struct PercDesignerParams {
    // 1. Global Playing
    pub random_velocity: f64, // 0.0..0.20
    pub legato_velocity: u8,  // 30..127
    pub legato_mode: LegatoMode,
    pub voices: usize,       // 4, 8, 16, or 32
    pub extra_voices: usize, // 2..4
    pub note_release: bool,
    pub note_release_amount: f64, // 0.0..1.0 release damping strength
    pub release_mode: ReleaseMode,
    pub strike_position: f64, // 0.0 (center) .. 1.0 (rim) for Bessel radial modal weighting
    pub midi_channel: u8, // 0 = Any, 1..16
    pub pitch_bend_range: f64,

    // 2. Exciter Block
    pub imp_level: f64,        // 0.01..1.0
    pub noise_level: f64,      // 0.01..1.0
    pub imp_mix: f64,          // -0.80..+0.80 (dry send)
    pub noise_mix: f64,        // -0.80..+0.80 (dry send)
    pub time_align_delay: f64, // -20.0..+20.0 ms

    // 2a. Impulse
    pub imp_mode: ImpulseMode,
    pub imp_attack: f64,      // 0.005..0.15 (fraction of decay)
    pub imp_decay_ms: f64,    // 0.5..320.0 ms
    pub imp_pitch_env: f64,   // 30..1000 Hz
    pub imp_pitch: f64,       // 30..1000 Hz
    pub imp_fm_amount: f64,   // 0.0..2.4
    pub imp_fm_seed: u8,      // 101..120
    pub imp_taps_gain: f64,   // -1.0..+1.0
    pub imp_taps_spread: f64, // -9.9..+9.9 ms
    pub imp_mid_lows: f64,    // 0.0..1.0
    pub imp_shape: f64,       // 0.01..0.50

    // 2b. Noise
    pub noise_density: f64,     // 0.03..0.80
    pub noise_attack_ms: f64,   // 1.2..500.0 ms
    pub noise_decay_ms: f64,    // 8.0..5000.0 ms
    pub noise_sustain: f64,     // 0.0..0.90
    pub noise_lpf_energy: f64,  // 0.0..1.0
    pub noise_lpf_env_amt: f64, // 0.15..0.85
    pub noise_lpf_cutoff: f64,  // 900..20000 Hz
    pub noise_lpf_reso: f64,    // 0.50..1.60
    pub noise_mid_lows: f64,    // 0.0..16.0
    pub noise_shape: f64,       // 0.30..0.80
    pub noise_hpf_hz: f64,      // 20..8000 Hz (internal shaping for crisp cymbals/shakers)

    // 3. 4-Band Modal Filters
    pub modal_bands: [ModalBandParams; NUM_MODAL_BANDS],
    pub energy_pitch_mod_12: f64, // 0.01..0.85
    pub energy_pitch_mod_34: f64, // 0.01..0.85

    // 4. Resonators
    pub dry_adjust: f64,      // 0.50..1.80
    pub modal_sends: f64,     // 0.0..1.0
    pub res_modal_blend: f64, // 0.0 (Res only) .. 0.5 (Both) .. 1.0 (Modal only)
    pub multi_bypass: MultiBypass,

    pub res_pitch_hz: f64, // 30..1000 Hz
    pub res_feedback: f64, // -1.10..+1.10
    pub res_muffler: MufflerMode,
    pub res_lp_cutoff: f64, // 900..24000 Hz
    pub res_hp_cutoff: f64, // 10..400 Hz
    pub res_sat_limit: f64, // feedback loop soft-saturation ceiling (controls roll accumulation vs saturation)

    pub harm_pitch_ratio: f64, // 0.02..0.98
    pub harm_mix: f64,         // -0.80..+0.80

    pub m1_pitch_ratio: f64, // 0.30..3.00
    pub m1_rotation: f64,    // 0.0..PI
    pub m2_pitch_ratio: f64, // 0.30..3.00
    pub m2_rotation: f64,    // 0.0..PI

    pub mod_pitch: f64,  // 0.0..0.85
    pub mod_energy: f64, // 0.01..0.40
    pub mod_m1_rot: f64, // 0.0..0.65
    pub mod_noise: f64,  // 0.0..0.65

    pub diff_detuning: f64, // 0.0..0.70
    pub diff_decay: f64,    // 0.10..0.99
    pub diff_timbre: f64,   // 0.0..8.0

    pub comb_pitch_ratio: f64, // 0.0..1.0
    pub comb_amount: f64,      // 0.0..1.0

    // 5. Final Processing & Room
    pub body_cutoff: f64,      // 55..900 Hz
    pub body_gain_db: f64,     // 0.0..12.0 dB
    pub high_boost_freq: f64,  // 1000..11000 Hz
    pub high_boost_gain: f64,  // 0.0..12.0 dB
    pub character_timbre: u8,  // 1..=12
    pub compression: f64,      // 0.15..0.95
    pub kb_track_amount: f64,    // 0.0..1.0
    pub kb_track_res_modal: f64, // 0.0 (resonator only) .. 0.5 (both) .. 1.0 (modal only)
    pub kb_pitch_offset: f64,    // -24..+24 semitones

    pub room_enabled: bool,
    pub room_size: RoomSize,
    pub absorption: AbsorptionSet,
    pub reverb_mod: ReverbMod,
    pub source_delay_mode: SourceDelayMode,
    pub stage_x: f64,          // -1.0..+1.0
    pub stage_y: f64,          // 0.0..1.0
    pub mic_position: f64,     // 0.0..1.0
    pub mic_spread: f64,       // 0.0..1.0
    pub ambience_amount: f64,  // 0.0..1.0
    pub direct_mono: bool,
    pub main_level: f64,       // 0.0..1.0 (-18..+6 dB)
    pub output_trim_db: f64,   // per-preset calibration gain trim

    // 6. Macros M5-M7 (bipolar -1..+1) and M1-M4 routes
    pub m5_tune: f64,
    pub m6_resonance: f64,
    pub m7_timbre: f64,
    pub macro_routes: [MacroRoute; 4],
}

impl PercDesignerParams {
    fn base_default() -> Self {
        Self {
            random_velocity: 0.02,
            legato_velocity: 79,
            legato_mode: LegatoMode::Poly,
            voices: 16,
            extra_voices: 2,
            note_release: false,
            note_release_amount: 0.65,
            release_mode: ReleaseMode::Noise,
            strike_position: 0.35,
            midi_channel: 0,
            pitch_bend_range: 2.0,

            imp_level: 0.80,
            noise_level: 0.35,
            imp_mix: 0.15,
            noise_mix: 0.10,
            time_align_delay: 0.0,

            imp_mode: ImpulseMode::SineImp,
            imp_attack: 0.02,
            imp_decay_ms: 18.0,
            imp_pitch_env: 240.0,
            imp_pitch: 180.0,
            imp_fm_amount: 0.25,
            imp_fm_seed: 105,
            imp_taps_gain: 0.0,
            imp_taps_spread: 0.0,
            imp_mid_lows: 0.55,
            imp_shape: 0.25,

            noise_density: 0.72,
            noise_attack_ms: 1.5,
            noise_decay_ms: 140.0,
            noise_sustain: 0.0,
            noise_lpf_energy: 0.45,
            noise_lpf_env_amt: 0.45,
            noise_lpf_cutoff: 7500.0,
            noise_lpf_reso: 0.85,
            noise_mid_lows: 2.0,
            noise_shape: 0.50,
            noise_hpf_hz: 120.0,

            modal_bands: [
                ModalBandParams { freq_hz: 202.0, feedback: 0.88, impulse_send: 0.85, noise_send: 0.15 },
                ModalBandParams { freq_hz: 360.0, feedback: 0.84, impulse_send: 0.55, noise_send: 0.20 },
                ModalBandParams { freq_hz: 524.0, feedback: 0.80, impulse_send: 0.45, noise_send: 0.30 },
                ModalBandParams { freq_hz: 1180.0, feedback: 0.74, impulse_send: 0.25, noise_send: 0.35 },
            ],
            energy_pitch_mod_12: 0.18,
            energy_pitch_mod_34: 0.12,

            dry_adjust: 1.0,
            modal_sends: 0.45,
            res_modal_blend: 0.50,
            multi_bypass: MultiBypass::Off,

            res_pitch_hz: 202.0,
            res_feedback: 0.82,
            res_muffler: MufflerMode::Off,
            res_lp_cutoff: 9000.0,
            res_hp_cutoff: 55.0,
            res_sat_limit: 0.85,

            harm_pitch_ratio: 0.50,
            harm_mix: 0.18,

            m1_pitch_ratio: 1.38,
            m1_rotation: 0.78,
            m2_pitch_ratio: 1.87,
            m2_rotation: 1.15,

            mod_pitch: 0.12,
            mod_energy: 0.20,
            mod_m1_rot: 0.12,
            mod_noise: 0.08,

            diff_detuning: 0.22,
            diff_decay: 0.45,
            diff_timbre: 1.2,

            comb_pitch_ratio: 0.42,
            comb_amount: 0.15,

            body_cutoff: 180.0,
            body_gain_db: 2.0,
            high_boost_freq: 4500.0,
            high_boost_gain: 1.5,
            character_timbre: 2,
            compression: 0.45,
            kb_track_amount: 0.0,
            kb_track_res_modal: 0.5,
            kb_pitch_offset: 0.0,

            room_enabled: true,
            room_size: RoomSize::Medium2,
            absorption: AbsorptionSet::Medium,
            reverb_mod: ReverbMod::Medium,
            source_delay_mode: SourceDelayMode::NoDelay,
            stage_x: 0.0,
            stage_y: 0.18,
            mic_position: 0.36,
            mic_spread: 0.45,
            ambience_amount: 0.22,
            direct_mono: false,
            main_level: 0.75,
            output_trim_db: 0.0,

            m5_tune: 0.0,
            m6_resonance: 0.0,
            m7_timbre: 0.0,
            macro_routes: [
                MacroRoute::new(MacroTarget::NoiseLevel, 0.45),
                MacroRoute::new(MacroTarget::StrikePosition, 0.65),
                MacroRoute::new(MacroTarget::ResLpCutoff, 0.45),
                MacroRoute::new(MacroTarget::BodyGain, 4.0),
            ],
        }
    }

    /// Build calibrated parameters for each of the 24 factory presets.
    pub fn for_preset(preset: PercDesignerPreset) -> Self {
        let mut p = Self::base_default();
        match preset {
            PercDesignerPreset::Snare1 => {
                // Ref: 202 Hz (0dB), 524 Hz (-5dB), 272 Hz (-15dB), 442 Hz (-13dB), cen~3885 Hz, t60~683ms
                p.imp_level = 0.90;
                p.noise_level = 0.78;
                p.imp_mix = 0.20;
                p.noise_mix = 0.48;
                p.imp_decay_ms = 14.0;
                p.imp_pitch = 202.0;
                p.imp_pitch_env = 320.0;
                p.imp_fm_amount = 0.35;
                p.noise_density = 0.78;
                p.noise_attack_ms = 1.2;
                p.noise_decay_ms = 230.0;
                p.noise_lpf_cutoff = 11500.0;
                p.noise_lpf_energy = 0.62;
                p.noise_lpf_env_amt = 0.48;
                p.noise_hpf_hz = 1100.0;
                p.modal_bands = [
                    ModalBandParams { freq_hz: 202.1, feedback: 0.835, impulse_send: 0.95, noise_send: 0.14 },
                    ModalBandParams { freq_hz: 272.5, feedback: 0.825, impulse_send: 0.42, noise_send: 0.10 },
                    ModalBandParams { freq_hz: 442.4, feedback: 0.805, impulse_send: 0.38, noise_send: 0.22 },
                    ModalBandParams { freq_hz: 524.4, feedback: 0.820, impulse_send: 0.62, noise_send: 0.28 },
                ];
                p.energy_pitch_mod_12 = 0.22;
                p.energy_pitch_mod_34 = 0.14;
                p.res_pitch_hz = 202.1;
                p.res_feedback = 0.52;
                p.res_lp_cutoff = 6800.0;
                p.res_hp_cutoff = 120.0;
                p.res_sat_limit = 0.42;
                p.m1_pitch_ratio = 1.35;
                p.m1_rotation = 0.92;
                p.m2_pitch_ratio = 2.19;
                p.m2_rotation = 1.22;
                p.mod_noise = 0.28;
                p.diff_detuning = 0.28;
                p.diff_decay = 0.42;
                p.diff_timbre = 1.6;
                p.res_modal_blend = 0.50;
                p.modal_sends = 0.40;
                p.body_cutoff = 205.0;
                p.body_gain_db = 3.2;
                p.high_boost_freq = 4800.0;
                p.high_boost_gain = 1.8;
                p.compression = 0.66;
                p.character_timbre = 3;
                p.ambience_amount = 0.14;
                p.room_size = RoomSize::MediumSmall3;
                p.output_trim_db = -3.0;
            }
            PercDesignerPreset::SnareBrush => {
                // Ref: 202 Hz, 524 Hz, 444 Hz, cen~5890 Hz, t60_lo~1743ms, t60_hi~3836ms
                p.imp_level = 0.45;
                p.noise_level = 0.92;
                p.imp_mix = 0.08;
                p.noise_mix = 0.62;
                p.imp_mode = ImpulseMode::MultiImp;
                p.imp_taps_gain = 0.45;
                p.imp_taps_spread = 4.2;
                p.imp_decay_ms = 24.0;
                p.imp_pitch = 202.0;
                p.imp_pitch_env = 120.0;
                p.noise_density = 0.34; // grainy wire brush bristles
                p.noise_attack_ms = 14.0;
                p.noise_decay_ms = 750.0;
                p.noise_sustain = 0.08;
                p.noise_lpf_cutoff = 16500.0;
                p.noise_lpf_energy = 0.55;
                p.noise_hpf_hz = 2400.0;
                p.modal_bands = [
                    ModalBandParams { freq_hz: 202.1, feedback: 0.860, impulse_send: 0.72, noise_send: 0.22 },
                    ModalBandParams { freq_hz: 272.5, feedback: 0.905, impulse_send: 0.35, noise_send: 0.16 },
                    ModalBandParams { freq_hz: 443.8, feedback: 0.880, impulse_send: 0.42, noise_send: 0.26 },
                    ModalBandParams { freq_hz: 524.4, feedback: 0.855, impulse_send: 0.55, noise_send: 0.32 },
                ];
                p.res_pitch_hz = 202.1;
                p.res_feedback = 0.84;
                p.res_lp_cutoff = 15500.0;
                p.res_hp_cutoff = 140.0;
                p.res_sat_limit = 0.90;
                p.diff_detuning = 0.38;
                p.diff_decay = 0.72;
                p.diff_timbre = 3.5;
                p.res_modal_blend = 0.42;
                p.high_boost_freq = 5200.0;
                p.high_boost_gain = 5.5;
                p.compression = 0.45;
                p.ambience_amount = 0.26;
                p.room_size = RoomSize::Large1;
                p.output_trim_db = -4.2;
            }
            PercDesignerPreset::Kick808 => {
                // Ref: n36 -> 55.7 Hz (0dB), 105.5 Hz (-12.8dB), cen~230 Hz, t60~705ms, mono direct, kb_track=1
                p.imp_level = 0.95;
                p.noise_level = 0.04;
                p.imp_mix = 0.52;
                p.noise_mix = 0.0;
                p.imp_attack = 0.006;
                p.imp_decay_ms = 115.0;
                p.imp_pitch = 55.7;
                p.imp_pitch_env = 190.0;
                p.imp_fm_amount = 0.08;
                p.imp_shape = 0.22;
                p.noise_decay_ms = 10.0;
                p.noise_lpf_cutoff = 900.0;
                p.modal_bands = [
                    ModalBandParams { freq_hz: 55.7, feedback: 0.830, impulse_send: 1.0, noise_send: 0.0 },
                    ModalBandParams { freq_hz: 105.5, feedback: 0.810, impulse_send: 0.26, noise_send: 0.0 },
                    ModalBandParams { freq_hz: 142.1, feedback: 0.790, impulse_send: 0.12, noise_send: 0.0 },
                    ModalBandParams { freq_hz: 189.0, feedback: 0.780, impulse_send: 0.06, noise_send: 0.0 },
                ];
                p.energy_pitch_mod_12 = 0.30;
                p.energy_pitch_mod_34 = 0.12;
                p.res_pitch_hz = 55.7;
                p.res_feedback = 0.58;
                p.res_lp_cutoff = 520.0;
                p.res_hp_cutoff = 24.0;
                p.res_sat_limit = 0.85;
                p.m1_pitch_ratio = 1.0;
                p.m1_rotation = 0.12;
                p.m2_pitch_ratio = 2.0;
                p.m2_rotation = 0.10;
                p.diff_decay = 0.10;
                p.diff_timbre = 0.0;
                p.res_modal_blend = 0.62;
                p.body_cutoff = 62.0;
                p.body_gain_db = 6.5;
                p.high_boost_gain = 0.0;
                p.character_timbre = 2;
                p.compression = 0.52;
                p.kb_track_amount = 1.0;
                p.kb_pitch_offset = 24.0; // tuned so note 36 plays 55.7 Hz
                p.direct_mono = true;
                p.room_enabled = false;
                p.ambience_amount = 0.0;
                p.output_trim_db = 0.5;
            }
            PercDesignerPreset::BigDrum => {
                // Ref: n48 -> 68.8 Hz (0dB), 104 Hz (-10dB), 151 Hz (-16dB), t60~2691ms, cen~294Hz
                p.imp_level = 0.92;
                p.noise_level = 0.14;
                p.imp_mix = 0.22;
                p.noise_mix = 0.04;
                p.imp_decay_ms = 65.0;
                p.imp_pitch = 68.8;
                p.imp_pitch_env = 140.0;
                p.imp_fm_amount = 0.18;
                p.noise_decay_ms = 85.0;
                p.noise_lpf_cutoff = 1800.0;
                p.modal_bands = [
                    ModalBandParams { freq_hz: 68.8, feedback: 0.978, impulse_send: 1.0, noise_send: 0.08 },
                    ModalBandParams { freq_hz: 104.0, feedback: 0.968, impulse_send: 0.52, noise_send: 0.08 },
                    ModalBandParams { freq_hz: 150.9, feedback: 0.955, impulse_send: 0.30, noise_send: 0.10 },
                    ModalBandParams { freq_hz: 278.3, feedback: 0.925, impulse_send: 0.22, noise_send: 0.12 },
                ];
                p.energy_pitch_mod_12 = 0.26;
                p.res_pitch_hz = 68.8;
                p.res_feedback = 0.955;
                p.res_lp_cutoff = 1600.0;
                p.res_hp_cutoff = 30.0;
                p.res_sat_limit = 0.85;
                p.m1_pitch_ratio = 1.51;
                p.m1_rotation = 0.72;
                p.m2_pitch_ratio = 2.19;
                p.m2_rotation = 0.88;
                p.diff_decay = 0.42;
                p.res_modal_blend = 0.56;
                p.body_cutoff = 85.0;
                p.body_gain_db = 4.5;
                p.high_boost_gain = 0.0;
                p.room_size = RoomSize::Large2;
                p.ambience_amount = 0.34;
                p.output_trim_db = 1.2;
            }
            PercDesignerPreset::HiBongo => {
                // Ref: 682.6 Hz (0dB), 328.1 Hz (-3.3dB), 987.3 Hz (-7.9dB), cen~1247Hz, t60~418ms
                p.imp_level = 0.92;
                p.noise_level = 0.26;
                p.imp_mix = 0.22;
                p.noise_mix = 0.08;
                p.imp_decay_ms = 11.0;
                p.imp_pitch = 328.1;
                p.imp_pitch_env = 520.0;
                p.imp_fm_amount = 0.42;
                p.noise_decay_ms = 32.0;
                p.noise_lpf_cutoff = 4200.0;
                p.noise_lpf_energy = 0.65;
                p.noise_hpf_hz = 650.0;
                p.modal_bands = [
                    ModalBandParams { freq_hz: 328.1, feedback: 0.805, impulse_send: 0.72, noise_send: 0.12 },
                    ModalBandParams { freq_hz: 682.6, feedback: 0.835, impulse_send: 1.00, noise_send: 0.22 },
                    ModalBandParams { freq_hz: 987.3, feedback: 0.820, impulse_send: 0.58, noise_send: 0.26 },
                    ModalBandParams { freq_hz: 1520.0, feedback: 0.785, impulse_send: 0.30, noise_send: 0.22 },
                ];
                p.energy_pitch_mod_12 = 0.32;
                p.energy_pitch_mod_34 = 0.22;
                p.res_pitch_hz = 328.1;
                p.res_feedback = 0.42;
                p.res_lp_cutoff = 4800.0;
                p.res_hp_cutoff = 180.0;
                p.res_sat_limit = 0.65;
                p.m1_pitch_ratio = 2.08;
                p.m1_rotation = 0.85;
                p.m2_pitch_ratio = 1.45;
                p.m2_rotation = 0.95;
                p.res_modal_blend = 0.60;
                p.body_cutoff = 340.0;
                p.body_gain_db = 2.0;
                p.high_boost_freq = 2800.0;
                p.high_boost_gain = 1.8;
                p.compression = 0.52;
                p.ambience_amount = 0.20;
                p.output_trim_db = 2.2;
            }
            PercDesignerPreset::Conga1 => {
                // Ref: 249.0 Hz (0dB), 547.9 Hz (-5.9dB), 218.3 Hz (-12dB), 735.4 Hz (-14.6dB), cen~927Hz, t60~886ms
                p.imp_level = 0.92;
                p.noise_level = 0.24;
                p.imp_mix = 0.18;
                p.noise_mix = 0.06;
                p.imp_decay_ms = 14.0;
                p.imp_pitch = 249.0;
                p.imp_pitch_env = 440.0;
                p.imp_fm_amount = 0.36;
                p.noise_decay_ms = 36.0;
                p.noise_lpf_cutoff = 3200.0;
                p.noise_lpf_energy = 0.72; // strong velocity brightness bloom
                p.noise_lpf_env_amt = 0.55;
                p.noise_hpf_hz = 450.0;
                p.modal_bands = [
                    ModalBandParams { freq_hz: 218.3, feedback: 0.885, impulse_send: 0.38, noise_send: 0.06 },
                    ModalBandParams { freq_hz: 249.0, feedback: 0.892, impulse_send: 1.00, noise_send: 0.10 },
                    ModalBandParams { freq_hz: 547.9, feedback: 0.855, impulse_send: 0.64, noise_send: 0.28 },
                    ModalBandParams { freq_hz: 735.4, feedback: 0.865, impulse_send: 0.42, noise_send: 0.32 },
                ];
                p.energy_pitch_mod_12 = 0.36;
                p.energy_pitch_mod_34 = 0.24;
                p.res_pitch_hz = 249.0;
                p.res_feedback = 0.56;
                p.res_lp_cutoff = 2800.0;
                p.res_hp_cutoff = 140.0;
                p.res_sat_limit = 0.52;
                p.m1_pitch_ratio = 2.20;
                p.m1_rotation = 0.74;
                p.m2_pitch_ratio = 1.48;
                p.m2_rotation = 0.96;
                p.res_modal_blend = 0.62;
                p.body_cutoff = 250.0;
                p.body_gain_db = 3.5;
                p.high_boost_freq = 2400.0;
                p.high_boost_gain = 1.2;
                p.compression = 0.58;
                p.ambience_amount = 0.20;
                p.output_trim_db = 3.2;
            }
            PercDesignerPreset::HiTabla => {
                // Ref: 498.0 Hz (0dB), 796.9 Hz (-30dB), 996.1 Hz (-35dB), cen~856Hz, t60~1332ms
                p.imp_level = 0.88;
                p.noise_level = 0.12;
                p.imp_mix = 0.14;
                p.noise_mix = 0.02;
                p.imp_decay_ms = 12.0;
                p.imp_pitch = 498.0;
                p.imp_pitch_env = 320.0;
                p.imp_fm_amount = 0.24;
                p.noise_decay_ms = 24.0;
                p.noise_lpf_cutoff = 2600.0;
                p.modal_bands = [
                    ModalBandParams { freq_hz: 498.0, feedback: 0.965, impulse_send: 1.00, noise_send: 0.08 },
                    ModalBandParams { freq_hz: 796.9, feedback: 0.910, impulse_send: 0.22, noise_send: 0.08 },
                    ModalBandParams { freq_hz: 996.1, feedback: 0.925, impulse_send: 0.20, noise_send: 0.10 },
                    ModalBandParams { freq_hz: 1494.0, feedback: 0.870, impulse_send: 0.12, noise_send: 0.08 },
                ];
                p.energy_pitch_mod_12 = 0.20;
                p.res_pitch_hz = 498.0;
                p.res_feedback = 0.92;
                p.res_lp_cutoff = 2800.0;
                p.res_hp_cutoff = 240.0;
                p.res_sat_limit = 0.70;
                p.m1_pitch_ratio = 1.60;
                p.m1_rotation = 0.45;
                p.res_modal_blend = 0.68;
                p.body_cutoff = 480.0;
                p.body_gain_db = 2.0;
                p.high_boost_gain = 0.0;
                p.ambience_amount = 0.22;
                p.output_trim_db = 7.5;
            }
            PercDesignerPreset::MidTabla => {
                // Ref: 372.1 Hz (0dB), 254.9 Hz (-6.8dB), 855.5 Hz (-21dB), cen~580Hz, t60~1059ms
                p.imp_level = 0.90;
                p.noise_level = 0.14;
                p.imp_mix = 0.15;
                p.noise_mix = 0.03;
                p.imp_decay_ms = 15.0;
                p.imp_pitch = 372.1;
                p.imp_pitch_env = 280.0;
                p.imp_fm_amount = 0.22;
                p.noise_decay_ms = 26.0;
                p.noise_lpf_cutoff = 2200.0;
                p.modal_bands = [
                    ModalBandParams { freq_hz: 254.9, feedback: 0.892, impulse_send: 0.56, noise_send: 0.06 },
                    ModalBandParams { freq_hz: 372.1, feedback: 0.898, impulse_send: 1.00, noise_send: 0.10 },
                    ModalBandParams { freq_hz: 744.2, feedback: 0.855, impulse_send: 0.24, noise_send: 0.12 },
                    ModalBandParams { freq_hz: 855.5, feedback: 0.845, impulse_send: 0.20, noise_send: 0.12 },
                ];
                p.energy_pitch_mod_12 = 0.28;
                p.res_pitch_hz = 372.1;
                p.res_feedback = 0.62;
                p.res_lp_cutoff = 2000.0;
                p.res_hp_cutoff = 150.0;
                p.res_sat_limit = 0.68;
                p.m1_pitch_ratio = 1.46;
                p.m1_rotation = 0.56;
                p.res_modal_blend = 0.66;
                p.body_cutoff = 360.0;
                p.body_gain_db = 2.5;
                p.high_boost_gain = 0.0;
                p.ambience_amount = 0.22;
                p.output_trim_db = 3.6;
            }
            PercDesignerPreset::LoTabla => {
                // Ref: n48 -> 133.3 Hz (0dB), 257.8 Hz (-3.3dB), 443.8 Hz (-11.6dB), cen~497Hz, t60~1113ms
                p.imp_level = 0.92;
                p.noise_level = 0.14;
                p.imp_mix = 0.18;
                p.imp_decay_ms = 24.0;
                p.imp_pitch = 133.3;
                p.imp_pitch_env = 220.0;
                p.noise_decay_ms = 32.0;
                p.noise_lpf_cutoff = 1800.0;
                p.modal_bands = [
                    ModalBandParams { freq_hz: 133.3, feedback: 0.948, impulse_send: 1.00, noise_send: 0.06 },
                    ModalBandParams { freq_hz: 257.8, feedback: 0.952, impulse_send: 0.72, noise_send: 0.10 },
                    ModalBandParams { freq_hz: 443.8, feedback: 0.930, impulse_send: 0.36, noise_send: 0.12 },
                    ModalBandParams { freq_hz: 640.0, feedback: 0.870, impulse_send: 0.18, noise_send: 0.10 },
                ];
                p.energy_pitch_mod_12 = 0.42; // classic baya pitch bend
                p.res_pitch_hz = 133.3;
                p.res_feedback = 0.90;
                p.res_lp_cutoff = 2000.0;
                p.res_hp_cutoff = 75.0;
                p.res_sat_limit = 0.70;
                p.res_modal_blend = 0.64;
                p.body_cutoff = 140.0;
                p.body_gain_db = 3.5;
                p.high_boost_gain = 0.0;
                p.ambience_amount = 0.22;
                p.output_trim_db = 2.4;
            }
            PercDesignerPreset::Darbuka1 => {
                // Ref: 142.1 Hz (0dB), 669.4 Hz (-20dB), 439.5 Hz (-24dB), cen~663Hz, t60~1012ms
                p.imp_level = 0.92;
                p.noise_level = 0.22;
                p.imp_mix = 0.20;
                p.noise_mix = 0.05;
                p.imp_decay_ms = 16.0;
                p.imp_pitch = 142.1;
                p.imp_pitch_env = 360.0;
                p.imp_fm_amount = 0.45;
                p.noise_decay_ms = 28.0;
                p.noise_lpf_cutoff = 3800.0;
                p.modal_bands = [
                    ModalBandParams { freq_hz: 142.1, feedback: 0.945, impulse_send: 1.00, noise_send: 0.08 },
                    ModalBandParams { freq_hz: 219.7, feedback: 0.920, impulse_send: 0.25, noise_send: 0.08 },
                    ModalBandParams { freq_hz: 439.5, feedback: 0.935, impulse_send: 0.28, noise_send: 0.16 },
                    ModalBandParams { freq_hz: 669.4, feedback: 0.915, impulse_send: 0.34, noise_send: 0.22 },
                ];
                p.energy_pitch_mod_12 = 0.28;
                p.res_pitch_hz = 142.1;
                p.res_feedback = 0.89;
                p.res_lp_cutoff = 3600.0;
                p.res_hp_cutoff = 90.0;
                p.res_sat_limit = 0.72;
                p.m1_pitch_ratio = 1.55;
                p.m1_rotation = 0.90;
                p.res_modal_blend = 0.62;
                p.body_cutoff = 150.0;
                p.body_gain_db = 3.2;
                p.ambience_amount = 0.26;
                p.output_trim_db = 2.2;
            }
            PercDesignerPreset::MalletTaiko => {
                // Ref: n48 -> 155.3 Hz (0dB), 338.4 Hz (-6.6dB), 257.8 Hz (-7.5dB), 117.2 Hz (-11.4dB), t60~2376ms
                p.imp_level = 0.94;
                p.noise_level = 0.16;
                p.imp_mix = 0.20;
                p.imp_decay_ms = 42.0;
                p.imp_pitch = 155.3;
                p.imp_pitch_env = 180.0;
                p.noise_decay_ms = 60.0;
                p.noise_lpf_cutoff = 2000.0;
                p.modal_bands = [
                    ModalBandParams { freq_hz: 117.2, feedback: 0.972, impulse_send: 0.55, noise_send: 0.06 },
                    ModalBandParams { freq_hz: 155.3, feedback: 0.976, impulse_send: 1.00, noise_send: 0.10 },
                    ModalBandParams { freq_hz: 257.8, feedback: 0.968, impulse_send: 0.62, noise_send: 0.12 },
                    ModalBandParams { freq_hz: 338.4, feedback: 0.958, impulse_send: 0.56, noise_send: 0.14 },
                ];
                p.energy_pitch_mod_12 = 0.24;
                p.res_pitch_hz = 155.3;
                p.res_feedback = 0.948;
                p.res_lp_cutoff = 2200.0;
                p.res_hp_cutoff = 65.0;
                p.res_sat_limit = 0.82;
                p.m1_pitch_ratio = 1.66;
                p.m1_rotation = 0.82;
                p.m2_pitch_ratio = 2.18;
                p.m2_rotation = 1.08;
                p.res_modal_blend = 0.58;
                p.body_cutoff = 150.0;
                p.body_gain_db = 3.8;
                p.room_size = RoomSize::Large3;
                p.ambience_amount = 0.36;
                p.output_trim_db = 1.4;
            }
            PercDesignerPreset::HiHatElectro => {
                // Ref: 5789, 8609, 6258, 7827 Hz, cen~8545Hz, t60~673ms, mono direct
                p.imp_level = 0.72;
                p.noise_level = 0.95;
                p.imp_mix = 0.10;
                p.noise_mix = 0.58;
                p.imp_decay_ms = 6.0;
                p.imp_pitch = 880.0;
                p.imp_pitch_env = 900.0;
                p.imp_fm_amount = 2.1;
                p.noise_density = 0.80;
                p.noise_attack_ms = 1.2;
                p.noise_decay_ms = 220.0;
                p.noise_lpf_cutoff = 18500.0;
                p.noise_lpf_energy = 0.55;
                p.noise_hpf_hz = 4200.0;
                p.modal_bands = [
                    ModalBandParams { freq_hz: 5789.0, feedback: 0.91, impulse_send: 0.65, noise_send: 0.72 },
                    ModalBandParams { freq_hz: 6258.0, feedback: 0.90, impulse_send: 0.60, noise_send: 0.68 },
                    ModalBandParams { freq_hz: 7827.0, feedback: 0.90, impulse_send: 0.55, noise_send: 0.74 },
                    ModalBandParams { freq_hz: 8609.0, feedback: 0.89, impulse_send: 0.52, noise_send: 0.78 },
                ];
                p.res_pitch_hz = 740.0;
                p.res_feedback = 0.84;
                p.res_lp_cutoff = 20000.0;
                p.res_hp_cutoff = 380.0;
                p.res_sat_limit = 0.68;
                p.m1_pitch_ratio = 1.47;
                p.m1_rotation = 1.28;
                p.m2_pitch_ratio = 2.31;
                p.m2_rotation = 1.84;
                p.mod_noise = 0.42;
                p.diff_detuning = 0.62;
                p.diff_decay = 0.78;
                p.diff_timbre = 6.5;
                p.res_modal_blend = 0.48;
                p.body_gain_db = 0.0;
                p.high_boost_freq = 6500.0;
                p.high_boost_gain = 6.0;
                p.direct_mono = true;
                p.room_enabled = false;
                p.ambience_amount = 0.0;
                p.output_trim_db = -5.4;
            }
            PercDesignerPreset::Crash => {
                // Ref: 4506, 5008, 4308, 5455 Hz, cen~7330Hz, t60~3389ms, 8-hit roll +8.5 dB RMS / +10 dB peak!
                p.imp_level = 0.48;
                p.noise_level = 0.68;
                p.imp_mix = 0.01;
                p.noise_mix = 0.02;
                p.imp_decay_ms = 8.0;
                p.imp_pitch = 680.0;
                p.imp_pitch_env = 860.0;
                p.imp_fm_amount = 2.3;
                p.noise_density = 0.78;
                p.noise_attack_ms = 2.0;
                p.noise_decay_ms = 42.0; // crisp stick-on-bronze contact -> lets 3.4s plate wash accumulate +7..+9 dB on rolls!
                p.noise_lpf_cutoff = 18500.0;
                p.noise_lpf_energy = 0.45;
                p.noise_hpf_hz = 3200.0;
                p.modal_bands = [
                    ModalBandParams { freq_hz: 4308.0, feedback: 0.976, impulse_send: 0.45, noise_send: 0.52 },
                    ModalBandParams { freq_hz: 4506.0, feedback: 0.974, impulse_send: 0.52, noise_send: 0.58 },
                    ModalBandParams { freq_hz: 5008.0, feedback: 0.972, impulse_send: 0.48, noise_send: 0.56 },
                    ModalBandParams { freq_hz: 5455.0, feedback: 0.968, impulse_send: 0.45, noise_send: 0.54 },
                ];
                p.res_pitch_hz = 520.0;
                p.res_feedback = 0.976; // exact 3.4s bronze plate decay -> +7..+9 dB 8-hit roll wash buildup!
                p.res_lp_cutoff = 22000.0;
                p.res_hp_cutoff = 380.0;
                p.res_sat_limit = 8.0;
                p.m1_pitch_ratio = 1.414;
                p.m1_rotation = 1.18;
                p.m2_pitch_ratio = 2.236;
                p.m2_rotation = 1.92;
                p.mod_m1_rot = 0.52;
                p.mod_noise = 0.44;
                p.diff_detuning = 0.66;
                p.diff_decay = 0.95;
                p.diff_timbre = 7.6;
                p.comb_pitch_ratio = 0.67;
                p.comb_amount = 0.42;
                p.res_modal_blend = 0.24;
                p.modal_sends = 0.78;
                p.body_gain_db = 0.0;
                p.high_boost_freq = 5500.0;
                p.high_boost_gain = 6.5;
                p.character_timbre = 1;
                p.compression = 0.05;
                p.room_size = RoomSize::Large2;
                p.ambience_amount = 0.34;
                p.output_trim_db = -3.8;
            }
            PercDesignerPreset::RideCrashMallet => {
                // Ref: 2622, 631, 3450, 1050 Hz, cen~3977Hz, t60~3489ms
                p.imp_level = 0.70;
                p.noise_level = 0.68;
                p.imp_mix = 0.06;
                p.noise_mix = 0.14;
                p.imp_attack = 0.08; // soft mallet swell
                p.imp_decay_ms = 26.0;
                p.imp_pitch = 631.0;
                p.imp_pitch_env = 240.0;
                p.imp_fm_amount = 1.4;
                p.noise_attack_ms = 18.0;
                p.noise_decay_ms = 1400.0;
                p.noise_lpf_cutoff = 9800.0;
                p.noise_hpf_hz = 900.0;
                p.modal_bands = [
                    ModalBandParams { freq_hz: 631.3, feedback: 0.982, impulse_send: 0.62, noise_send: 0.28 },
                    ModalBandParams { freq_hz: 1050.3, feedback: 0.978, impulse_send: 0.55, noise_send: 0.34 },
                    ModalBandParams { freq_hz: 2622.1, feedback: 0.974, impulse_send: 0.82, noise_send: 0.56 },
                    ModalBandParams { freq_hz: 3449.7, feedback: 0.976, impulse_send: 0.58, noise_send: 0.48 },
                ];
                p.res_pitch_hz = 410.0;
                p.res_feedback = 0.972;
                p.res_lp_cutoff = 11500.0;
                p.res_hp_cutoff = 300.0;
                p.res_sat_limit = 2.6;
                p.m1_pitch_ratio = 1.618;
                p.m1_rotation = 1.12;
                p.m2_pitch_ratio = 2.41;
                p.m2_rotation = 1.75;
                p.mod_m1_rot = 0.35;
                p.diff_detuning = 0.54;
                p.diff_decay = 0.91;
                p.diff_timbre = 5.2;
                p.res_modal_blend = 0.40;
                p.high_boost_freq = 3600.0;
                p.high_boost_gain = 3.5;
                p.compression = 0.26;
                p.room_size = RoomSize::Large2;
                p.ambience_amount = 0.34;
                p.output_trim_db = -2.2;
            }
            PercDesignerPreset::Bell2 => {
                // Ref: 228.5, 357.4, 634.3, 309.1 Hz, cen~801Hz, t60~3624ms (lo 3977ms, hi 1555ms), strong vel bloom!
                p.imp_level = 0.92;
                p.noise_level = 0.16;
                p.imp_mix = 0.10;
                p.noise_mix = 0.02;
                p.imp_decay_ms = 12.0;
                p.imp_pitch = 357.4;
                p.imp_pitch_env = 680.0;
                p.imp_fm_amount = 1.15;
                p.noise_decay_ms = 22.0;
                p.noise_lpf_cutoff = 3800.0;
                p.noise_lpf_energy = 0.85; // strong v40->v127 brightness bloom
                p.modal_bands = [
                    ModalBandParams { freq_hz: 228.5, feedback: 0.986, impulse_send: 0.92, noise_send: 0.05 },
                    ModalBandParams { freq_hz: 309.1, feedback: 0.985, impulse_send: 0.65, noise_send: 0.06 },
                    ModalBandParams { freq_hz: 357.4, feedback: 0.984, impulse_send: 0.94, noise_send: 0.10 },
                    ModalBandParams { freq_hz: 634.3, feedback: 0.976, impulse_send: 0.78, noise_send: 0.18 },
                ];
                p.energy_pitch_mod_12 = 0.04;
                p.energy_pitch_mod_34 = 0.04;
                p.res_pitch_hz = 228.5;
                p.res_feedback = 0.968;
                p.res_lp_cutoff = 2400.0;
                p.res_hp_cutoff = 150.0;
                p.res_sat_limit = 1.4;
                p.m1_pitch_ratio = 1.564;
                p.m1_rotation = 0.96;
                p.m2_pitch_ratio = 2.776;
                p.m2_rotation = 1.38;
                p.diff_detuning = 0.34;
                p.diff_decay = 0.72;
                p.diff_timbre = 1.8;
                p.res_modal_blend = 0.68;
                p.body_cutoff = 230.0;
                p.body_gain_db = 2.5;
                p.high_boost_freq = 2600.0;
                p.high_boost_gain = 0.5;
                p.compression = 0.34;
                p.kb_track_amount = 0.5;
                p.room_size = RoomSize::Large1;
                p.ambience_amount = 0.28;
                p.output_trim_db = 7.6;
            }
            PercDesignerPreset::Cowbell1 => {
                // Ref: 483.4, 443.8, 301.8, 509.8 Hz, cen~1316Hz, t60~980ms
                p.imp_level = 0.94;
                p.noise_level = 0.18;
                p.imp_mix = 0.16;
                p.imp_decay_ms = 9.0;
                p.imp_pitch = 483.4;
                p.imp_pitch_env = 420.0;
                p.imp_fm_amount = 1.25;
                p.noise_decay_ms = 18.0;
                p.noise_lpf_cutoff = 4500.0;
                p.modal_bands = [
                    ModalBandParams { freq_hz: 301.8, feedback: 0.935, impulse_send: 0.34, noise_send: 0.08 },
                    ModalBandParams { freq_hz: 443.8, feedback: 0.925, impulse_send: 0.56, noise_send: 0.12 },
                    ModalBandParams { freq_hz: 483.4, feedback: 0.905, impulse_send: 1.00, noise_send: 0.18 },
                    ModalBandParams { freq_hz: 1120.0, feedback: 0.870, impulse_send: 0.38, noise_send: 0.22 },
                ];
                p.energy_pitch_mod_12 = 0.05;
                p.res_pitch_hz = 483.4;
                p.res_feedback = 0.88;
                p.res_lp_cutoff = 4800.0;
                p.res_hp_cutoff = 240.0;
                p.m1_pitch_ratio = 1.48;
                p.m1_rotation = 1.05;
                p.res_modal_blend = 0.66;
                p.body_gain_db = 0.5;
                p.high_boost_freq = 3200.0;
                p.high_boost_gain = 1.5;
                p.ambience_amount = 0.22;
                p.output_trim_db = 4.6;
            }
            PercDesignerPreset::Agogo => {
                p.imp_level = 0.90;
                p.noise_level = 0.12;
                p.imp_mix = 0.14;
                p.imp_decay_ms = 8.0;
                p.imp_pitch = 680.0;
                p.imp_pitch_env = 520.0;
                p.imp_fm_amount = 1.45;
                p.noise_decay_ms = 14.0;
                p.noise_lpf_cutoff = 5500.0;
                p.modal_bands = [
                    ModalBandParams { freq_hz: 680.0, feedback: 0.955, impulse_send: 1.00, noise_send: 0.08 },
                    ModalBandParams { freq_hz: 1090.0, feedback: 0.940, impulse_send: 0.65, noise_send: 0.12 },
                    ModalBandParams { freq_hz: 1785.0, feedback: 0.925, impulse_send: 0.52, noise_send: 0.16 },
                    ModalBandParams { freq_hz: 2940.0, feedback: 0.895, impulse_send: 0.35, noise_send: 0.18 },
                ];
                p.energy_pitch_mod_12 = 0.03;
                p.res_pitch_hz = 680.0;
                p.res_feedback = 0.92;
                p.res_lp_cutoff = 7200.0;
                p.res_hp_cutoff = 360.0;
                p.m1_pitch_ratio = 1.60;
                p.m1_rotation = 1.10;
                p.res_modal_blend = 0.68;
                p.kb_track_amount = 0.5;
                p.ambience_amount = 0.24;
                p.output_trim_db = 5.0;
            }
            PercDesignerPreset::Claps1 => {
                // Ref: 936, 1160, 885, 693 Hz, cen~2222Hz, t60~1121ms, MultiImp flam burst!
                p.imp_level = 0.86;
                p.noise_level = 0.96;
                p.imp_mix = 0.22;
                p.noise_mix = 0.68;
                p.imp_mode = ImpulseMode::MultiImp;
                p.imp_taps_gain = 0.85;
                p.imp_taps_spread = 8.2; // multi-hand flam spread
                p.imp_decay_ms = 18.0;
                p.imp_pitch = 936.0;
                p.imp_pitch_env = 420.0;
                p.noise_density = 0.58;
                p.noise_attack_ms = 1.5;
                p.noise_decay_ms = 190.0;
                p.noise_lpf_cutoff = 4200.0;
                p.noise_lpf_reso = 1.25;
                p.noise_hpf_hz = 650.0;
                p.modal_bands = [
                    ModalBandParams { freq_hz: 692.9, feedback: 0.88, impulse_send: 0.45, noise_send: 0.55 },
                    ModalBandParams { freq_hz: 884.8, feedback: 0.91, impulse_send: 0.55, noise_send: 0.68 },
                    ModalBandParams { freq_hz: 936.0, feedback: 0.92, impulse_send: 0.62, noise_send: 0.78 },
                    ModalBandParams { freq_hz: 1160.2, feedback: 0.89, impulse_send: 0.50, noise_send: 0.62 },
                ];
                p.res_pitch_hz = 468.0;
                p.res_feedback = 0.78;
                p.res_lp_cutoff = 5200.0;
                p.res_hp_cutoff = 350.0;
                p.diff_detuning = 0.45;
                p.diff_decay = 0.65;
                p.res_modal_blend = 0.56;
                p.room_size = RoomSize::Medium3;
                p.ambience_amount = 0.34;
                p.output_trim_db = -3.4;
            }
            PercDesignerPreset::CabasaShaker => {
                // Ref: 10104, 9372, 9196, 8531 Hz, cen~9595Hz, t60~133ms, sparse granular bursts
                p.imp_level = 0.32;
                p.noise_level = 0.98;
                p.imp_mix = 0.04;
                p.noise_mix = 0.76;
                p.imp_mode = ImpulseMode::MultiImp;
                p.imp_taps_gain = 0.60;
                p.imp_taps_spread = 5.5;
                p.imp_decay_ms = 8.0;
                p.imp_pitch = 950.0;
                p.imp_fm_amount = 1.8;
                p.noise_density = 0.24; // beaded cabasa grains
                p.noise_attack_ms = 6.0;
                p.noise_decay_ms = 92.0;
                p.noise_lpf_cutoff = 19500.0;
                p.noise_hpf_hz = 5400.0;
                p.modal_bands = [
                    ModalBandParams { freq_hz: 6800.0, feedback: 0.80, impulse_send: 0.30, noise_send: 0.62 },
                    ModalBandParams { freq_hz: 8531.0, feedback: 0.82, impulse_send: 0.32, noise_send: 0.75 },
                    ModalBandParams { freq_hz: 9372.0, feedback: 0.82, impulse_send: 0.32, noise_send: 0.82 },
                    ModalBandParams { freq_hz: 10104.0, feedback: 0.81, impulse_send: 0.30, noise_send: 0.85 },
                ];
                p.res_pitch_hz = 880.0;
                p.res_feedback = 0.55;
                p.res_lp_cutoff = 20000.0;
                p.res_hp_cutoff = 400.0;
                p.res_modal_blend = 0.65;
                p.high_boost_freq = 7500.0;
                p.high_boost_gain = 6.5;
                p.direct_mono = true;
                p.room_enabled = false;
                p.ambience_amount = 0.0;
                p.output_trim_db = -3.0;
            }
            PercDesignerPreset::PlasticBlock => {
                p.imp_level = 0.96;
                p.noise_level = 0.14;
                p.imp_mix = 0.20;
                p.imp_decay_ms = 6.0;
                p.imp_pitch = 820.0;
                p.imp_pitch_env = 460.0;
                p.imp_fm_amount = 0.55;
                p.noise_decay_ms = 10.0;
                p.noise_lpf_cutoff = 5200.0;
                p.modal_bands = [
                    ModalBandParams { freq_hz: 820.0, feedback: 0.915, impulse_send: 1.00, noise_send: 0.12 },
                    ModalBandParams { freq_hz: 1680.0, feedback: 0.885, impulse_send: 0.58, noise_send: 0.16 },
                    ModalBandParams { freq_hz: 2490.0, feedback: 0.845, impulse_send: 0.36, noise_send: 0.18 },
                    ModalBandParams { freq_hz: 3820.0, feedback: 0.805, impulse_send: 0.22, noise_send: 0.14 },
                ];
                p.energy_pitch_mod_12 = 0.04;
                p.res_pitch_hz = 820.0;
                p.res_feedback = 0.78;
                p.res_lp_cutoff = 6800.0;
                p.res_hp_cutoff = 380.0;
                p.res_modal_blend = 0.72;
                p.kb_track_amount = 0.6;
                p.ambience_amount = 0.20;
                p.output_trim_db = 4.2;
            }
            PercDesignerPreset::EthnoCan => {
                p.imp_level = 0.90;
                p.noise_level = 0.28;
                p.imp_mix = 0.14;
                p.noise_mix = 0.06;
                p.imp_decay_ms = 12.0;
                p.imp_pitch = 340.0;
                p.imp_pitch_env = 480.0;
                p.imp_fm_amount = 1.65;
                p.noise_decay_ms = 42.0;
                p.noise_lpf_cutoff = 7200.0;
                p.modal_bands = [
                    ModalBandParams { freq_hz: 340.0, feedback: 0.935, impulse_send: 0.88, noise_send: 0.18 },
                    ModalBandParams { freq_hz: 598.0, feedback: 0.925, impulse_send: 0.74, noise_send: 0.22 },
                    ModalBandParams { freq_hz: 1185.0, feedback: 0.910, impulse_send: 0.62, noise_send: 0.28 },
                    ModalBandParams { freq_hz: 2140.0, feedback: 0.895, impulse_send: 0.48, noise_send: 0.30 },
                ];
                p.res_pitch_hz = 340.0;
                p.res_feedback = 0.90;
                p.res_lp_cutoff = 8500.0;
                p.res_hp_cutoff = 180.0;
                p.m1_pitch_ratio = 1.76;
                p.m1_rotation = 1.32;
                p.m2_pitch_ratio = 2.48;
                p.m2_rotation = 1.72;
                p.diff_detuning = 0.48;
                p.diff_decay = 0.68;
                p.diff_timbre = 4.2;
                p.comb_pitch_ratio = 0.58;
                p.comb_amount = 0.38;
                p.res_modal_blend = 0.48;
                p.ambience_amount = 0.26;
                p.output_trim_db = 1.8;
            }
            PercDesignerPreset::SynthBass90s => {
                // Ref: n48 -> 128.9, 65.9, 196.3 Hz, cen~250Hz, t60~2518ms, mono direct, kb_track=1
                p.imp_level = 0.92;
                p.noise_level = 0.08;
                p.imp_mix = 0.34;
                p.imp_decay_ms = 140.0;
                p.imp_pitch = 130.8;
                p.imp_pitch_env = 180.0;
                p.imp_fm_amount = 0.68;
                p.imp_shape = 0.42;
                p.noise_decay_ms = 22.0;
                p.noise_lpf_cutoff = 1600.0;
                p.modal_bands = [
                    ModalBandParams { freq_hz: 65.4, feedback: 0.975, impulse_send: 0.78, noise_send: 0.04 },
                    ModalBandParams { freq_hz: 130.8, feedback: 0.978, impulse_send: 1.00, noise_send: 0.06 },
                    ModalBandParams { freq_hz: 196.2, feedback: 0.962, impulse_send: 0.48, noise_send: 0.08 },
                    ModalBandParams { freq_hz: 261.6, feedback: 0.940, impulse_send: 0.30, noise_send: 0.08 },
                ];
                p.energy_pitch_mod_12 = 0.06;
                p.res_pitch_hz = 130.8;
                p.res_feedback = 0.962;
                p.res_lp_cutoff = 1800.0;
                p.res_hp_cutoff = 35.0;
                p.res_sat_limit = 0.85;
                p.harm_pitch_ratio = 0.50;
                p.harm_mix = 0.42;
                p.m1_pitch_ratio = 1.0;
                p.m1_rotation = 0.22;
                p.res_modal_blend = 0.46;
                p.body_cutoff = 110.0;
                p.body_gain_db = 4.5;
                p.high_boost_gain = 0.0;
                p.character_timbre = 6;
                p.compression = 0.50;
                p.kb_track_amount = 1.0;
                p.kb_pitch_offset = 12.0; // note 48 -> ~130 Hz
                p.note_release = true;
                p.release_mode = ReleaseMode::NoiseAndResonator;
                p.direct_mono = true;
                p.room_enabled = false;
                p.ambience_amount = 0.0;
                p.output_trim_db = -4.2;
                p.macro_routes[2] = MacroRoute::new(MacroTarget::ResLpCutoff, 0.70);
            }
            PercDesignerPreset::SynthLead => {
                p.imp_level = 0.88;
                p.noise_level = 0.14;
                p.imp_mix = 0.24;
                p.imp_decay_ms = 60.0;
                p.imp_pitch = 261.63;
                p.imp_pitch_env = 140.0;
                p.imp_fm_amount = 1.05;
                p.noise_decay_ms = 30.0;
                p.noise_lpf_cutoff = 5200.0;
                p.modal_bands = [
                    ModalBandParams { freq_hz: 261.63, feedback: 0.968, impulse_send: 1.00, noise_send: 0.08 },
                    ModalBandParams { freq_hz: 523.25, feedback: 0.955, impulse_send: 0.65, noise_send: 0.12 },
                    ModalBandParams { freq_hz: 784.88, feedback: 0.940, impulse_send: 0.45, noise_send: 0.14 },
                    ModalBandParams { freq_hz: 1046.5, feedback: 0.920, impulse_send: 0.34, noise_send: 0.16 },
                ];
                p.energy_pitch_mod_12 = 0.04;
                p.res_pitch_hz = 261.63;
                p.res_feedback = 0.955;
                p.res_lp_cutoff = 6800.0;
                p.res_hp_cutoff = 90.0;
                p.harm_pitch_ratio = 0.50;
                p.harm_mix = 0.35;
                p.m1_pitch_ratio = 2.0;
                p.m1_rotation = 0.38;
                p.diff_detuning = 0.18;
                p.diff_decay = 0.38;
                p.res_modal_blend = 0.44;
                p.high_boost_freq = 3200.0;
                p.high_boost_gain = 3.0;
                p.character_timbre = 8;
                p.kb_track_amount = 1.0;
                p.note_release = true;
                p.release_mode = ReleaseMode::NoiseAndResonator;
                p.room_size = RoomSize::Large1;
                p.ambience_amount = 0.28;
                p.output_trim_db = 0.5;
            }
            PercDesignerPreset::TimpaniHybrid => {
                p.imp_level = 0.92;
                p.noise_level = 0.14;
                p.imp_mix = 0.16;
                p.imp_attack = 0.05; // felt mallet
                p.imp_decay_ms = 34.0;
                p.imp_pitch = 130.81;
                p.imp_pitch_env = 120.0;
                p.imp_fm_amount = 0.18;
                p.noise_decay_ms = 42.0;
                p.noise_lpf_cutoff = 1900.0;
                // Classic timpani harmonic-ish kettle ratios: 1.0, 1.50, 1.98, 2.44
                p.modal_bands = [
                    ModalBandParams { freq_hz: 130.81, feedback: 0.976, impulse_send: 1.00, noise_send: 0.08 },
                    ModalBandParams { freq_hz: 196.22, feedback: 0.968, impulse_send: 0.62, noise_send: 0.10 },
                    ModalBandParams { freq_hz: 259.00, feedback: 0.955, impulse_send: 0.44, noise_send: 0.12 },
                    ModalBandParams { freq_hz: 319.18, feedback: 0.940, impulse_send: 0.30, noise_send: 0.12 },
                ];
                p.energy_pitch_mod_12 = 0.26;
                p.energy_pitch_mod_34 = 0.16;
                p.res_pitch_hz = 130.81;
                p.res_feedback = 0.952;
                p.res_lp_cutoff = 2400.0;
                p.res_hp_cutoff = 45.0;
                p.m1_pitch_ratio = 1.50;
                p.m1_rotation = 0.68;
                p.m2_pitch_ratio = 1.98;
                p.m2_rotation = 0.85;
                p.res_modal_blend = 0.56;
                p.body_cutoff = 135.0;
                p.body_gain_db = 4.0;
                p.kb_track_amount = 1.0;
                p.kb_pitch_offset = 12.0; // note 48 -> C3 (130.8 Hz)
                p.room_size = RoomSize::Large3;
                p.ambience_amount = 0.34;
                p.output_trim_db = 1.2;
            }
        }
        p
    }
}

/// Static control table for [`PercussionDesigner`]. Order is the NRPN index.
pub static PERC_DESIGNER_CONTROLS: &[ControlSpec] = &[
    // Macros (M1-M7)
    ControlSpec::new("m1", "Macro 1", ControlGroup::Performance, Some(1)),
    ControlSpec::new("m2", "Macro 2", ControlGroup::Performance, Some(2)),
    ControlSpec::new("m3", "Macro 3", ControlGroup::Performance, Some(11)),
    ControlSpec::new("m4", "Macro 4", ControlGroup::Performance, Some(74)),
    ControlSpec::bipolar("m5_tune", "Macro 5 Tune", ControlGroup::Tuning, Some(20)),
    ControlSpec::bipolar("m6_resonance", "Macro 6 Resonance", ControlGroup::Resonator, Some(21)),
    ControlSpec::bipolar("m7_timbre", "Macro 7 Timbre", ControlGroup::Resonator, Some(22)),
    // Exciter
    ControlSpec::new("imp_level", "Impulse Level", ControlGroup::Excitation, Some(23)),
    ControlSpec::new("noise_level", "Noise Level", ControlGroup::Excitation, Some(24)),
    ControlSpec::new("imp_decay", "Impulse Decay", ControlGroup::Excitation, Some(25)),
    ControlSpec::new("noise_decay", "Noise Decay", ControlGroup::Excitation, Some(26)),
    ControlSpec::new("noise_density", "Noise Density", ControlGroup::Excitation, Some(27)),
    ControlSpec::new("noise_cutoff", "Noise LPF Cutoff", ControlGroup::Excitation, Some(28)),
    ControlSpec::bipolar("time_align", "Time Align Delay", ControlGroup::Excitation, Some(29)),
    // Resonator & Modal
    ControlSpec::new("res_pitch", "Resonator Pitch", ControlGroup::Resonator, Some(30)),
    ControlSpec::bipolar("res_feedback", "Resonator Feedback", ControlGroup::Resonator, Some(31)),
    ControlSpec::new("res_lp_cutoff", "Resonator LP Cutoff", ControlGroup::Resonator, Some(71)),
    ControlSpec::new("res_hp_cutoff", "Resonator HP Cutoff", ControlGroup::Resonator, Some(72)),
    ControlSpec::new("res_modal_blend", "Res / Modal Blend", ControlGroup::Resonator, Some(73)),
    ControlSpec::new("m1_rotation", "Matrix 1 Rotation", ControlGroup::Resonator, Some(75)),
    ControlSpec::new("m2_rotation", "Matrix 2 Rotation", ControlGroup::Resonator, Some(76)),
    ControlSpec::new("diff_decay", "Diffuser Decay", ControlGroup::Resonator, Some(77)),
    ControlSpec::new("diff_detuning", "Diffuser Detuning", ControlGroup::Resonator, Some(78)),
    ControlSpec::new("muffler", "Muffler", ControlGroup::Mechanics, Some(79)),
    ControlSpec::new("multi_bypass", "Multi Bypass", ControlGroup::Mechanics, Some(80)),
    // Final Processing & Room
    ControlSpec::new("body_gain", "Body Gain", ControlGroup::Resonator, Some(81)),
    ControlSpec::new("high_boost_gain", "High Boost Gain", ControlGroup::Resonator, Some(82)),
    ControlSpec::new("character_timbre", "Character Timbre", ControlGroup::Mechanics, Some(83)),
    ControlSpec::new("compression", "Compression", ControlGroup::Mechanics, Some(84)),
    ControlSpec::new("kb_track", "Keyboard Tracking", ControlGroup::Tuning, Some(85)),
    ControlSpec::new("kb_track_res_modal", "KB Track Res/Modal", ControlGroup::Tuning, Some(86)),
    ControlSpec::new("note_release_amount", "Note Release Amount", ControlGroup::Mechanics, Some(87)),
    ControlSpec::new("strike_position", "Strike Position (Bessel)", ControlGroup::Excitation, Some(88)),
    ControlSpec::new("voices", "Voices (4/8/16/32)", ControlGroup::Performance, Some(89)),
    ControlSpec::new("room_size", "Room Size", ControlGroup::Space, Some(90)),
    ControlSpec::new("ambience", "Ambience Amount", ControlGroup::Space, Some(91)),
    ControlSpec::bipolar("stage_x", "Stage X", ControlGroup::Space, Some(10)),
    ControlSpec::new("stage_y", "Stage Y", ControlGroup::Space, Some(92)),
    ControlSpec::new("main_level", "Main Level", ControlGroup::Performance, Some(7)),
];

/// Click-free 2-pole State-Variable Modal Resonator (handles per-sample pitch modulation cleanly).
#[derive(Clone, Copy, Default)]
struct SvfModalBand {
    ic1eq: f64,
    ic2eq: f64,
    energy: f64,
}

impl SvfModalBand {
    fn reset(&mut self) {
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
        self.energy = 0.0;
    }

    /// Process one sample with target frequency `freq_hz` and `feedback` (0.64..1.00).
    #[inline]
    fn process(&mut self, x: f64, fs: f64, freq_hz: f64, feedback: f64) -> f64 {
        let fc = freq_hz.clamp(25.0, fs * 0.43);
        let g = (PI * fc / fs).tan().clamp(1e-4, 4.0);
        // Map feedback [0.64..1.00] exponentially to resonant Q [4..420]
        let fb = feedback.clamp(0.50, 0.996);
        let t60_s = 0.035 * (125.0_f64).powf((fb - 0.64).max(0.0) / 0.355);
        // For a 2-pole resonator, T60 = 6.907755 / (pi * bw) -> Q = fc / bw = pi * fc * T60 / 6.907755
        let q = (PI * fc * t60_s / 6.907755).clamp(2.5, 650.0);
        let k = 1.0 / q;

        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;

        let v3 = x - self.ic2eq;
        let v1 = a1 * self.ic1eq + a2 * v3;
        let v2 = self.ic2eq + a2 * self.ic1eq + a3 * v3;
        self.ic1eq = 2.0 * v1 - self.ic1eq;
        self.ic2eq = 2.0 * v2 - self.ic2eq;

        // Denormal flush
        if self.ic1eq.abs() < 1e-18 {
            self.ic1eq = 0.0;
        }
        if self.ic2eq.abs() < 1e-18 {
            self.ic2eq = 0.0;
        }

        // Constant-peak bandpass output is k * v1; boost moderately for physical ringing gain
        let bp = (k * v1 * (q.sqrt().min(12.0))) * 0.42;
        self.energy = self.energy * 0.995 + bp * bp * 0.005;
        bp
    }
}

/// One polyphonic (or continuously re-excited) percussion voice.
#[derive(Clone)]
struct PercVoice {
    active: bool,
    held: bool,
    fading_out: bool,
    fade_gain: f64,
    note: u8,
    age: u64,
    vel: f64,
    pitch_ratio: f64,
    modal_pitch_ratio: f64,
    note_bend_st: f64,
    note_timbre: f64,
    poly_press: f64,
    strike_x: f64,
    strike_y: f64,
    wave_phase: f64,

    // Exciter state
    imp_time_s: f64,
    imp_phase: f64,
    imp_fm_phase: f64,
    imp_active: bool,
    tap_times_s: [f64; MAX_MULTI_TAPS],
    tap_gains: [f64; MAX_MULTI_TAPS],
    tap_count: usize,

    noise_time_s: f64,
    noise_env: f64,
    noise_release_env: f64,
    noise_active: bool,
    noise_grain_hold: f64,
    noise_grain_cnt: u32,
    noise_lp: Biquad,
    noise_hp: Biquad,
    noise_mid_low: Biquad,

    // Time alignment delay lines (-20..+20 ms)
    imp_align_dl: DelayLine,
    noise_align_dl: DelayLine,

    // 4-band modal filters
    modals: [SvfModalBand; NUM_MODAL_BANDS],
    modal_energy_12: f64,
    modal_energy_34: f64,

    // Continuous Waveguide + Harmonic + 2x2 Givens Matrices + Diffuser + Parallel Combs
    main_dl: DelayLine,
    harm_dl: DelayLine,
    m1_dl_a: DelayLine,
    m1_dl_b: DelayLine,
    m2_dl_a: DelayLine,
    m2_dl_b: DelayLine,
    diff_dl: [DelayLine; NUM_DIFFUSER_STAGES],
    diff_fb: f64,
    turb_lp: f64,
    comb_dl: [DelayLine; NUM_COMBS],

    res_lp: OnePole,
    res_hp: OnePole,
    res_dc: DcBlocker,
    res_energy: f64,
    m1_energy: f64,
    m2_energy: f64,
    diff_energy: f64,
    comb_energy: f64,

    // Deterministic wear per-voice offsets
    wear_tune_mul: f64,
    wear_damp_add: f64,
    wear_rot_off: f64,
    wear_buzz: f64,

    silent_samples: u32,
}

impl PercVoice {
    fn new(fs: f64) -> Self {
        let max_align = (fs * 0.025) as usize + 16;
        let max_wg = (fs / 22.0) as usize + 64;
        let max_diff = (fs * 0.035) as usize + 32;
        let max_comb = (fs * 0.025) as usize + 32;
        Self {
            active: false,
            held: false,
            fading_out: false,
            fade_gain: 1.0,
            note: 60,
            age: 0,
            vel: 0.0,
            pitch_ratio: 1.0,
            modal_pitch_ratio: 1.0,
            note_bend_st: 0.0,
            note_timbre: 0.5,
            poly_press: 0.0,
            strike_x: 0.0,
            strike_y: 0.0,
            wave_phase: 0.0,

            imp_time_s: 0.0,
            imp_phase: 0.0,
            imp_fm_phase: 0.0,
            imp_active: false,
            tap_times_s: [0.0; MAX_MULTI_TAPS],
            tap_gains: [0.0; MAX_MULTI_TAPS],
            tap_count: 1,

            noise_time_s: 0.0,
            noise_env: 0.0,
            noise_release_env: 1.0,
            noise_active: false,
            noise_grain_hold: 0.0,
            noise_grain_cnt: 0,
            noise_lp: Biquad::lowpass(fs, 7500.0, 0.85),
            noise_hp: Biquad::highpass(fs, 120.0, 0.707),
            noise_mid_low: Biquad::peaking(fs, 320.0, 0.9, 0.0),

            imp_align_dl: DelayLine::new(max_align),
            noise_align_dl: DelayLine::new(max_align),

            modals: [SvfModalBand::default(); NUM_MODAL_BANDS],
            modal_energy_12: 0.0,
            modal_energy_34: 0.0,

            main_dl: DelayLine::new(max_wg),
            harm_dl: DelayLine::new(max_wg),
            m1_dl_a: DelayLine::new(max_wg),
            m1_dl_b: DelayLine::new(max_wg),
            m2_dl_a: DelayLine::new(max_wg),
            m2_dl_b: DelayLine::new(max_wg),
            diff_dl: std::array::from_fn(|_| DelayLine::new(max_diff)),
            diff_fb: 0.0,
            turb_lp: 0.0,
            comb_dl: std::array::from_fn(|_| DelayLine::new(max_comb)),

            res_lp: OnePole::new(),
            res_hp: OnePole::new(),
            res_dc: DcBlocker::new(fs, 18.0),
            res_energy: 0.0,
            m1_energy: 0.0,
            m2_energy: 0.0,
            diff_energy: 0.0,
            comb_energy: 0.0,

            wear_tune_mul: 1.0,
            wear_damp_add: 0.0,
            wear_rot_off: 0.0,
            wear_buzz: 0.0,

            silent_samples: 0,
        }
    }

    fn reset(&mut self) {
        self.active = false;
        self.held = false;
        self.fading_out = false;
        self.fade_gain = 1.0;
        self.imp_active = false;
        self.noise_active = false;
        self.noise_env = 0.0;
        self.noise_release_env = 1.0;
        self.imp_align_dl.clear();
        self.noise_align_dl.clear();
        for m in &mut self.modals {
            m.reset();
        }
        self.modal_energy_12 = 0.0;
        self.modal_energy_34 = 0.0;
        self.main_dl.clear();
        self.harm_dl.clear();
        self.m1_dl_a.clear();
        self.m1_dl_b.clear();
        self.m2_dl_a.clear();
        self.m2_dl_b.clear();
        for dl in &mut self.diff_dl {
            dl.clear();
        }
        self.diff_fb = 0.0;
        self.turb_lp = 0.0;
        for dl in &mut self.comb_dl {
            dl.clear();
        }
        self.res_lp.reset();
        self.res_hp.reset();
        self.res_dc.reset();
        self.res_energy = 0.0;
        self.m1_energy = 0.0;
        self.m2_energy = 0.0;
        self.diff_energy = 0.0;
        self.comb_energy = 0.0;
        self.silent_samples = 0;
    }

    #[allow(clippy::too_many_arguments)]
    fn trigger(
        &mut self,
        note: u8,
        vel: f64,
        age: u64,
        res_pitch_ratio: f64,
        modal_pitch_ratio: f64,
        strike_r: f64,
        strike_angle: f64,
        keep_resonator_energy: bool,
        params: &PercDesignerParams,
        wear: &Wear,
        fs: f64,
    ) {
        if !keep_resonator_energy {
            self.reset();
        }
        self.active = true;
        self.held = true;
        self.fading_out = false;
        self.fade_gain = 1.0;
        self.note = note;
        self.age = age;
        self.vel = vel;
        self.pitch_ratio = res_pitch_ratio;
        self.modal_pitch_ratio = modal_pitch_ratio;
        self.strike_x = strike_r * strike_angle.cos();
        self.strike_y = strike_r * strike_angle.sin();
        self.wave_phase = 0.0;
        self.silent_samples = 0;

        // Exciter re-trigger
        self.imp_time_s = 0.0;
        self.imp_phase = 0.0;
        self.imp_fm_phase = 0.0;
        self.imp_active = true;
        self.noise_time_s = 0.0;
        self.noise_release_env = 1.0;
        self.noise_active = true;
        self.noise_grain_cnt = 0;

        // Setup MultiImp taps
        if params.imp_mode == ImpulseMode::MultiImp && params.imp_taps_gain.abs() > 0.01 {
            let spread_s = params.imp_taps_spread.abs().clamp(0.5, 12.0) * 0.001;
            let n = 6usize.min(MAX_MULTI_TAPS);
            self.tap_count = n;
            let g_abs = params.imp_taps_gain.abs().clamp(0.0, 1.0);
            for i in 0..n {
                let frac = i as f64 / (n - 1).max(1) as f64;
                // Slightly non-uniform spacing for natural human flam/clap feel
                let jitter = ((i * 7 + 3) % 5) as f64 * 0.08 * spread_s;
                self.tap_times_s[i] = frac * spread_s * 3.2 + jitter;
                self.tap_gains[i] = if i == 0 {
                    1.0
                } else {
                    g_abs * (1.0 - 0.55 * frac) * if params.imp_taps_gain < 0.0 && i % 2 == 1 { -0.8 } else { 1.0 }
                };
            }
        } else {
            self.tap_count = 1;
            self.tap_times_s[0] = 0.0;
            self.tap_gains[0] = 1.0;
        }

        // Update noise filter baseline
        self.noise_hp.set_coeffs_from(Biquad::highpass(fs, params.noise_hpf_hz.clamp(20.0, 10000.0), 0.707));
        let mid_low_db = (params.noise_mid_lows * 0.5).clamp(0.0, 8.0);
        self.noise_mid_low.set_coeffs_from(Biquad::peaking(fs, 320.0, 0.9, mid_low_db));

        // Deterministic Wear (strictly neutral when wear.is_mint())
        if wear.is_mint() {
            self.wear_tune_mul = 1.0;
            self.wear_damp_add = 0.0;
            self.wear_rot_off = 0.0;
            self.wear_buzz = 0.0;
        } else {
            let tune_c = wear.part_gauss(note as u32, 11) * 14.0 * wear.level(WearDomain::Tuning);
            self.wear_tune_mul = (tune_c / 1200.0).exp2();
            self.wear_damp_add = 0.04 * wear.level(WearDomain::Loss) * (0.5 + 0.5 * wear.part(note as u32, 23).abs());
            self.wear_rot_off = wear.part(note as u32, 37) * 0.35 * wear.level(WearDomain::Structure);
            self.wear_buzz = 0.14 * wear.level(WearDomain::Noise);
        }
    }
}

/// Pure-Rust Vibrational Modeling Percussion Designer Synthesizer.
pub struct PercussionDesigner {
    fs: f64,
    dt: f64,
    preset: PercDesignerPreset,
    pub params: PercDesignerParams,
    pub macros: [MacroShaper; 4],

    voices: Vec<PercVoice>,
    voice_age_counter: u64,
    rng: Rng,
    wear: Wear,

    // Global pitch/MIDI state
    tuning_a4: f64,
    micro_tuning: [f64; 12],
    pitch_bend_st: f64,
    sustain_pedal: bool,
    channel_press: f64,

    // Final processing & room
    body_eq_l: Biquad,
    body_eq_r: Biquad,
    high_eq_l: Biquad,
    high_eq_r: Biquad,
    comp_env: f64,
    src_delay_l: DelayLine,
    src_delay_r: DelayLine,
    ambience: StageAmbience,
    dc_l: DcBlocker,
    dc_r: DcBlocker,

    // Cached macro-modulated effective values (updated per block)
    eff_noise_level: f64,
    eff_noise_cutoff: f64,
    eff_noise_decay_ms: f64,
    eff_res_feedback: f64,
    eff_res_pitch_mul: f64,
    eff_res_lp_cutoff: f64,
    eff_diff_decay: f64,
    eff_diff_detune: f64,
    eff_modal_fb_off: f64,
    eff_body_gain_db: f64,
    eff_high_gain_db: f64,
    eff_m1_rot_off: f64,
    eff_strike_pos: f64,

    // Live 8-channel telemetry + 8-point strike telemetry for 3D VRIL Resonance Pad
    telemetry_energies: [f32; 8],
    voice_strikes_tel: [VoiceStrikeTelemetry; 8],
}

impl PercussionDesigner {
    /// Create a new [`PercussionDesigner`] initialized to `preset`.
    pub fn new(preset: PercDesignerPreset, sample_rate: f64, seed: u64) -> Self {
        let fs = sample_rate.clamp(8000.0, 384_000.0);
        let params = PercDesignerParams::for_preset(preset);
        let voices = (0..MAX_VOICES).map(|_| PercVoice::new(fs)).collect();
        let max_src_dl = (fs * 0.06) as usize + 16;

        let mut engine = Self {
            fs,
            dt: 1.0 / fs,
            preset,
            params,
            macros: [MacroShaper::default(); 4],
            voices,
            voice_age_counter: 0,
            rng: Rng::new(if seed == 0 { 0x5045_5243_4445_5349 } else { seed }),
            wear: Wear::default(),
            tuning_a4: 440.0,
            micro_tuning: [0.0; 12],
            pitch_bend_st: 0.0,
            sustain_pedal: false,
            channel_press: 0.0,

            body_eq_l: Biquad::peaking(fs, params.body_cutoff, 0.85, params.body_gain_db),
            body_eq_r: Biquad::peaking(fs, params.body_cutoff, 0.85, params.body_gain_db),
            high_eq_l: Biquad::high_shelf(fs, params.high_boost_freq, 0.75, params.high_boost_gain),
            high_eq_r: Biquad::high_shelf(fs, params.high_boost_freq, 0.75, params.high_boost_gain),
            comp_env: 0.0,
            src_delay_l: DelayLine::new(max_src_dl),
            src_delay_r: DelayLine::new(max_src_dl),
            ambience: StageAmbience::new(fs),
            dc_l: DcBlocker::new(fs, 16.0),
            dc_r: DcBlocker::new(fs, 16.0),

            eff_noise_level: params.noise_level,
            eff_noise_cutoff: params.noise_lpf_cutoff,
            eff_noise_decay_ms: params.noise_decay_ms,
            eff_res_feedback: params.res_feedback,
            eff_res_pitch_mul: 1.0,
            eff_res_lp_cutoff: params.res_lp_cutoff,
            eff_diff_decay: params.diff_decay,
            eff_diff_detune: params.diff_detuning,
            eff_modal_fb_off: 0.0,
            eff_body_gain_db: params.body_gain_db,
            eff_high_gain_db: params.high_boost_gain,
            eff_m1_rot_off: 0.0,
            eff_strike_pos: params.strike_position,

            telemetry_energies: [0.0; 8],
            voice_strikes_tel: [VoiceStrikeTelemetry::default(); 8],
        };
        engine.sync_room_and_eq();
        engine
    }

    /// Current factory preset.
    pub fn preset(&self) -> PercDesignerPreset {
        self.preset
    }

    /// Switch to a new factory preset (resets voices cleanly and updates EQ/room).
    pub fn set_preset(&mut self, preset: PercDesignerPreset) {
        self.preset = preset;
        self.params = PercDesignerParams::for_preset(preset);
        for v in &mut self.voices {
            v.reset();
        }
        self.comp_env = 0.0;
        self.telemetry_energies = [0.0; 8];
        self.sync_room_and_eq();
    }

    /// Look up a preset by name (convenience wrapper around [`preset_by_name`]).
    pub fn preset_by_name(name: &str) -> Option<PercDesignerPreset> {
        preset_by_name(name)
    }

    /// Live 8-channel energy telemetry for 3D Resonance Pad visualization:
    /// `[modal0, modal1, modal2, modal3, main_wg, matrix1, matrix2, diffuser_comb]`.
    pub fn mode_energies(&self) -> [f32; 8] {
        self.telemetry_energies
    }

    /// Live per-voice strike `(x, y, energy, phase)` telemetry for multi-point
    /// 3D VRIL Resonance Pad drumhead indentations & interfering circular wave ripples.
    pub fn voice_strikes(&self) -> [VoiceStrikeTelemetry; 8] {
        self.voice_strikes_tel
    }

    fn sync_room_and_eq(&mut self) {
        self.ambience.amount = if self.params.room_enabled {
            self.params.ambience_amount.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.ambience.room_size = self.params.room_size.stage_scale();
        self.ambience.damping = self.params.absorption.damping_factor();
        self.ambience.source_angle = self.params.stage_x.clamp(-1.0, 1.0);
        self.ambience.source_distance = self.params.stage_y.clamp(0.0, 1.0);
        self.ambience.mic_spread = if self.params.direct_mono {
            0.0
        } else {
            self.params.mic_spread.clamp(0.0, 1.0)
        };
        self.ambience.update();

        let body_l = Biquad::peaking(self.fs, self.params.body_cutoff, 0.85, self.eff_body_gain_db);
        self.body_eq_l.set_coeffs_from(body_l);
        self.body_eq_r.set_coeffs_from(body_l);

        let high_l = Biquad::high_shelf(self.fs, self.params.high_boost_freq, 0.75, self.eff_high_gain_db);
        self.high_eq_l.set_coeffs_from(high_l);
        self.high_eq_r.set_coeffs_from(high_l);
    }

    fn update_macros(&mut self, block_len: usize) {
        let block_dt = block_len as f64 * self.dt;
        let mut m_vals = [0.0; 4];
        for i in 0..4 {
            m_vals[i] = self.macros[i].evaluate(block_dt);
        }

        // Start from base params + M5 (Tune), M6 (Resonance), M7 (Timbre)
        let mut noise_lvl = self.params.noise_level;
        let mut noise_cut = self.params.noise_lpf_cutoff * (2.0_f64).powf(self.params.m7_timbre * 1.2);
        let mut noise_dec = self.params.noise_decay_ms;
        let mut res_fb = self.params.res_feedback + self.params.m6_resonance * 0.14;
        let mut pitch_st = self.params.m5_tune * 12.0 + self.pitch_bend_st;
        let mut res_lp = self.params.res_lp_cutoff * (2.0_f64).powf(self.params.m7_timbre * 1.4);
        let mut diff_dec = self.params.diff_decay + self.params.m6_resonance * 0.18;
        let mut diff_det = self.params.diff_detuning;
        let mut modal_fb_off = self.params.m6_resonance * 0.045;
        let mut body_db = self.params.body_gain_db;
        let mut high_db = self.params.high_boost_gain + self.params.m7_timbre * 4.0;
        let mut m1_rot_off = 0.0;
        let mut strike_pos = self.params.strike_position;

        // Apply M1-M4 per-preset routes
        for i in 0..4 {
            let route = self.params.macro_routes[i];
            let delta = m_vals[i] * route.amount;
            match route.target {
                MacroTarget::None => {}
                MacroTarget::NoiseLevel => noise_lvl += delta,
                MacroTarget::NoiseCutoff => noise_cut *= (2.0_f64).powf(delta * 2.0),
                MacroTarget::NoiseDecay => noise_dec *= (2.0_f64).powf(delta * 2.0),
                MacroTarget::ResFeedback => res_fb += delta,
                MacroTarget::ResPitch => pitch_st += delta * 12.0,
                MacroTarget::ResLpCutoff => res_lp *= (2.0_f64).powf(delta * 2.0),
                MacroTarget::DiffuserDecay => diff_dec += delta,
                MacroTarget::DiffuserDetune => diff_det += delta,
                MacroTarget::ModalFeedback => modal_fb_off += delta * 0.08,
                MacroTarget::BodyGain => body_db += delta,
                MacroTarget::HighBoostGain => high_db += delta,
                MacroTarget::Matrix1Rot => m1_rot_off += delta * PI,
                MacroTarget::StrikePosition => strike_pos += delta,
            }
        }

        // Channel pressure subtly opens resonance & brightness
        if self.channel_press > 0.0 {
            res_lp *= 1.0 + self.channel_press * 0.35;
            high_db += self.channel_press * 2.0;
        }

        self.eff_noise_level = noise_lvl.clamp(0.0, 1.5);
        self.eff_noise_cutoff = noise_cut.clamp(400.0, self.fs * 0.44);
        self.eff_noise_decay_ms = noise_dec.clamp(5.0, 6000.0);
        self.eff_res_feedback = res_fb.clamp(-1.10, 1.10);
        self.eff_res_pitch_mul = (pitch_st / 12.0).exp2() * (self.tuning_a4 / 440.0);
        self.eff_res_lp_cutoff = res_lp.clamp(400.0, self.fs * 0.44);
        self.eff_diff_decay = diff_dec.clamp(0.05, 0.985);
        self.eff_diff_detune = diff_det.clamp(0.0, 0.95);
        self.eff_modal_fb_off = modal_fb_off.clamp(-0.18, 0.08);
        self.eff_body_gain_db = body_db.clamp(-6.0, 14.0);
        self.eff_high_gain_db = high_db.clamp(-6.0, 14.0);
        self.eff_m1_rot_off = m1_rot_off;
        self.eff_strike_pos = strike_pos.clamp(0.0, 1.0);

        self.sync_room_and_eq();
    }

    /// Returns `(resonator_pitch_ratio, modal_pitch_ratio)` honoring `kb_track_amount`
    /// and `kb_track_res_modal` (`0.0` = resonator only, `0.5` = both, `1.0` = modal only).
    fn compute_pitch_ratios(&self, note: u8) -> (f64, f64) {
        let micro_c = self.micro_tuning[(note % 12) as usize];
        let eff_note = note as f64 + micro_c / 100.0 + self.params.kb_pitch_offset;
        let base_semis = (eff_note - 60.0) * self.params.kb_track_amount.clamp(0.0, 1.0);
        let rm = self.params.kb_track_res_modal.clamp(0.0, 1.0);
        let res_w = ((1.0 - rm) * 2.0).clamp(0.0, 1.0);
        let mod_w = (rm * 2.0).clamp(0.0, 1.0);
        ((base_semis * res_w / 12.0).exp2(), (base_semis * mod_w / 12.0).exp2())
    }

    /// Trigger a percussion hit.
    pub fn trigger_note(&mut self, note: u8, velocity: u8) {
        if velocity == 0 {
            self.release_note(note);
            return;
        }
        self.voice_age_counter += 1;
        let mut vel = (velocity as f64 / 127.0).clamp(0.01, 1.0);
        if self.params.random_velocity > 0.0 {
            let jit = self.rng.next_bipolar() * self.params.random_velocity;
            vel = (vel * (1.0 + jit)).clamp(0.01, 1.0);
        }

        let (res_pitch_ratio, modal_pitch_ratio) = self.compute_pitch_ratios(note);
        let strike_r = self.eff_strike_pos.clamp(0.0, 0.96);
        let strike_ang = (self.voice_age_counter as f64 * 2.3999632297) % TWO_PI; // golden-angle spatial spread
        let max_active = self.params.voices.clamp(4, 32);
        let pool_size = (max_active + self.params.extra_voices.clamp(2, 4)).min(MAX_VOICES);

        // 1. Check for continuous energy accumulation on same-note / unpitched resonator,
        //    or LegatoMode reuse!
        let is_unpitched_single_body = self.params.kb_track_amount < 0.05;
        let reuse_idx = if is_unpitched_single_body {
            self.voices[..pool_size]
                .iter()
                .position(|v| v.active && !v.fading_out && v.note == note)
        } else {
            match self.params.legato_mode {
                LegatoMode::MonoLegato => self.voices[..pool_size]
                    .iter()
                    .position(|v| v.active && !v.fading_out),
                LegatoMode::Interval(max_iv) => {
                    if velocity <= self.params.legato_velocity {
                        self.voices[..pool_size].iter().position(|v| {
                            v.active
                                && !v.fading_out
                                && v.held
                                && (v.note as i16 - note as i16).unsigned_abs() <= max_iv as u16
                        })
                    } else {
                        None
                    }
                }
                LegatoMode::Poly => None,
            }
        };

        if let Some(idx) = reuse_idx {
            let params = self.params;
            let wear = self.wear;
            let fs = self.fs;
            self.voices[idx].trigger(
                note,
                vel,
                self.voice_age_counter,
                res_pitch_ratio,
                modal_pitch_ratio,
                strike_r,
                strike_ang,
                true, // KEEP resonator & modal energy for physical roll accumulation!
                &params,
                &wear,
                fs,
            );
            return;
        }

        // 2. Allocate free voice, or fade out oldest active voice into extra_voices pool
        let active_non_fading = self.voices[..pool_size]
            .iter()
            .filter(|v| v.active && !v.fading_out)
            .count();
        if active_non_fading >= max_active {
            if let Some((oldest_i, _)) = self.voices[..pool_size]
                .iter()
                .enumerate()
                .filter(|(_, v)| v.active && !v.fading_out)
                .min_by_key(|(_, v)| v.age)
            {
                self.voices[oldest_i].fading_out = true;
            }
        }

        let slot = self.voices[..pool_size]
            .iter()
            .position(|v| !v.active)
            .unwrap_or_else(|| {
                self.voices[..pool_size]
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, v)| v.age)
                    .map(|(i, _)| i)
                    .unwrap_or(0)
            });

        let params = self.params;
        let wear = self.wear;
        let fs = self.fs;
        self.voices[slot].trigger(
            note,
            vel,
            self.voice_age_counter,
            res_pitch_ratio,
            modal_pitch_ratio,
            strike_r,
            strike_ang,
            false,
            &params,
            &wear,
            fs,
        );
    }

    pub fn release_note(&mut self, note: u8) {
        if self.sustain_pedal {
            return;
        }
        for v in &mut self.voices {
            if v.active && v.note == note {
                v.held = false;
            }
        }
    }

    /// Character 1..=12 nonlinear saturation / harmonic voicing curve.
    #[inline]
    fn apply_character(x: f64, timbre: u8) -> f64 {
        match timbre {
            1 => x, // Transparent
            2 => (x * 1.08).tanh() / 1.08, // Soft studio tape
            3 => (x * 1.25).tanh() / 1.18, // Punchy console
            4 => {
                // Warm asymmetric tube (808 / bass)
                let y = x + 0.12 * x * x - 0.06 * x * x * x;
                (y * 1.15).tanh() / 1.10
            }
            5 => (x * 1.45).tanh() / 1.28, // Driven preamp
            6 => {
                // 90s harmonic exciter
                let y = x + 0.18 * (x * 2.2).sin() * x.abs().min(0.6);
                (y * 1.2).tanh() / 1.15
            }
            7 => (x * 1.75).tanh() / 1.40, // Crisp crunch
            8 => {
                // Synth bright edge
                let y = x + 0.14 * x * x * x.signum();
                (y * 1.35).tanh() / 1.22
            }
            9 => (x * 2.1).tanh() / 1.55, // Hard tape
            10 => x.clamp(-0.92, 0.92),   // Hard clipper
            11 => {
                // Subtle wavefold metallic sheen
                let y = (x * 1.6).sin() * 0.72 + x * 0.35;
                y.tanh()
            }
            _ => (x * 2.5).tanh() / 1.65, // Heavy saturation
        }
    }

    /// Render stereo audio block (zero heap allocation, real-time safe).
    pub fn render_stereo(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        if n == 0 {
            return;
        }
        self.update_macros(n);

        let fs = self.fs;
        let dt = self.dt;
        let params = self.params;
        let bypass = params.multi_bypass;

        // Precompute muffler T60 & nonlinear HF-partial damping (-15% at Half, -30% at Full)
        let muffler_t60_mul = match params.res_muffler {
            MufflerMode::Off => 1.0,
            MufflerMode::Half => 0.85,
            MufflerMode::Full => 0.70,
        };
        let muffler_fb_mul = match params.res_muffler {
            MufflerMode::Off => 1.0,
            MufflerMode::Half => 0.94,
            MufflerMode::Full => 0.86,
        };
        let muffler_lp_mul = match params.res_muffler {
            MufflerMode::Off => 1.0,
            MufflerMode::Half => 0.68,
            MufflerMode::Full => 0.44,
        };

        // Time-align delay samples
        let align_ms = params.time_align_delay.clamp(-20.0, 20.0);
        let imp_align_samps = if align_ms > 0.0 { (align_ms * 0.001 * fs).max(1.0) } else { 1.0 };
        let noise_align_samps = if align_ms < 0.0 { (-align_ms * 0.001 * fs).max(1.0) } else { 1.0 };

        // FM ratio from deterministic seed 101..120
        let fm_ratio = 1.414 + ((params.imp_fm_seed.saturating_sub(101)) as f64) * 0.237;

        // 12 discrete coprime delay-line length tables (ms) for Character Timbre 1..12
        // (re-voices metallic/inharmonic FDN diffuser partials while preserving overall T60)
        const CHAR_DIFF_TABLES: [[f64; NUM_DIFFUSER_STAGES]; 12] = [
            [2.71, 4.19, 6.43, 9.77],
            [2.29, 3.73, 5.87, 9.19],
            [3.11, 4.67, 7.01, 10.63],
            [1.93, 3.31, 5.41, 8.83],
            [2.57, 4.43, 6.83, 11.03],
            [2.83, 4.09, 6.17, 9.47],
            [2.11, 3.89, 6.53, 10.31],
            [3.37, 5.03, 7.39, 11.51],
            [2.39, 3.53, 5.71, 8.59],
            [2.93, 4.79, 7.19, 10.91],
            [1.79, 3.13, 5.23, 8.27],
            [3.17, 4.91, 7.61, 11.87],
        ];
        let diff_base_ms = CHAR_DIFF_TABLES[(params.character_timbre.saturating_sub(1) as usize).min(11)];
        const COMB_RATIOS: [f64; NUM_COMBS] = [1.0, 1.317, 1.732];

        // Main output gain
        let main_db = -18.0 + params.main_level.clamp(0.0, 1.0) * 24.0 + params.output_trim_db;
        let main_gain = 10.0_f64.powf(main_db / 20.0);

        // Compressor parameters (musical drum bus)
        let comp_amt = params.compression.clamp(0.0, 1.0);
        let comp_thresh = 0.42 - comp_amt * 0.24;
        let comp_ratio = 1.0 + comp_amt * 5.0;
        let comp_att = (-1.0 / (0.0015 * fs)).exp();
        let comp_rel = (-1.0 / (0.065 * fs)).exp();

        // Source delay (RealDelay / Nearest)
        let dist_m = 1.2 + params.stage_y.clamp(0.0, 1.0) * 16.8;
        let angle_pan = params.stage_x.clamp(-1.0, 1.0);
        let base_delay_samps = match params.source_delay_mode {
            SourceDelayMode::NoDelay => 1.0,
            SourceDelayMode::RealDelay => ((dist_m / 343.0) * fs).clamp(1.0, fs * 0.055),
            SourceDelayMode::Nearest => (((dist_m - 1.2) / 343.0) * fs + 1.0).clamp(1.0, fs * 0.055),
        };
        let itd_samps = if params.direct_mono { 0.0 } else { angle_pan * 0.00055 * fs };
        let dl_l_samps = (base_delay_samps + itd_samps.max(0.0)).max(1.0);
        let dl_r_samps = (base_delay_samps + (-itd_samps).max(0.0)).max(1.0);

        // Stereo pan gains
        let pan_angle = (angle_pan * 0.5 + 0.5) * (PI * 0.5);
        let (pan_l, pan_r) = if params.direct_mono {
            (0.70710678, 0.70710678)
        } else {
            (pan_angle.cos(), pan_angle.sin())
        };

        // Noise density grain length
        let density = params.noise_density.clamp(0.03, 1.0);
        let grain_period = ((1.0 - density) * 18.0).round() as u32;

        // Wear exciter softening
        let wear_exc_soft = if self.wear.is_mint() {
            0.0
        } else {
            self.wear.level(WearDomain::Exciter)
        };

        let mut tel_acc = [0.0_f64; 8];

        for i in 0..n {
            let mut sum_l = 0.0_f64;
            let mut sum_r = 0.0_f64;

            for v in &mut self.voices {
                if !v.active {
                    continue;
                }

                // Voice fade-out when stolen into extra_voices pool
                if v.fading_out {
                    v.fade_gain *= 0.9965;
                    if v.fade_gain < 1e-4 {
                        v.reset();
                        continue;
                    }
                }

                // Velocity curve: musical dynamic range (~18-22 dB from v40 to v127)
                let vel_gain = v.vel.powf(1.55);
                // Velocity-driven brightness/energy scaling (key for Bell2, Conga1, Snare1 bloom)
                let vel_bright = 0.32 + 0.68 * v.vel.powf(1.35);

                // --- 1. EXCITER: IMPULSE ---
                let mut imp_raw = 0.0;
                if v.imp_active {
                    let dec_s = (params.imp_decay_ms * 0.001).max(0.0005);
                    let att_s = (dec_s * params.imp_attack.clamp(0.005, 0.15) * (1.0 + wear_exc_soft * 1.5))
                        .max(dt * 2.0);
                    let max_t = v.tap_times_s[v.tap_count - 1] + dec_s * 6.5;

                    let mut env_sum = 0.0;
                    for t_idx in 0..v.tap_count {
                        let lt = v.imp_time_s - v.tap_times_s[t_idx];
                        if lt >= 0.0 {
                            let e = if lt < att_s {
                                lt / att_s
                            } else {
                                (-(lt - att_s) / dec_s).exp()
                            };
                            env_sum += e * v.tap_gains[t_idx];
                        }
                    }

                    let pitch_drop = (-v.imp_time_s / (dec_s * 0.45).max(0.002)).exp();
                    let note_mul = v.pitch_ratio * self.eff_res_pitch_mul * (v.note_bend_st / 12.0).exp2() * v.wear_tune_mul;
                    let inst_f = ((params.imp_pitch + params.imp_pitch_env * pitch_drop * vel_bright) * note_mul)
                        .clamp(25.0, fs * 0.42);
                    v.imp_phase += TWO_PI * inst_f * dt;
                    if v.imp_phase > TWO_PI {
                        v.imp_phase -= TWO_PI;
                    }
                    let fm_f = (inst_f * fm_ratio).clamp(25.0, fs * 0.44);
                    v.imp_fm_phase += TWO_PI * fm_f * dt;
                    if v.imp_fm_phase > TWO_PI {
                        v.imp_fm_phase -= TWO_PI;
                    }
                    let fm_idx = params.imp_fm_amount * vel_bright * pitch_drop * (1.0 - 0.35 * wear_exc_soft);
                    let osc = (v.imp_phase + fm_idx * v.imp_fm_phase.sin()).sin();

                    // Soft shape saturation on impulse
                    let sh = 1.0 + params.imp_shape * 3.5;
                    imp_raw = (osc * sh).tanh() / sh.sqrt() * env_sum * params.imp_level * vel_gain;

                    v.imp_time_s += dt;
                    if v.imp_time_s > max_t {
                        v.imp_active = false;
                    }
                }

                // --- 2. EXCITER: NOISE ---
                let mut noise_raw = 0.0;
                if v.noise_active {
                    let att_s = (params.noise_attack_ms * 0.001).max(0.0005);
                    let dec_s = (self.eff_noise_decay_ms * 0.001).max(0.004);
                    let sustain = if v.held { params.noise_sustain } else { 0.0 };

                    if v.noise_time_s < att_s {
                        v.noise_env = v.noise_time_s / att_s;
                    } else {
                        let target = sustain;
                        let dec_coeff = (-dt / dec_s).exp();
                        v.noise_env = target + (v.noise_env - target) * dec_coeff;
                    }
                    if !v.held && params.note_release {
                        let rel_tau = (0.18 - 0.16 * params.note_release_amount.clamp(0.0, 1.0)).max(0.012);
                        v.noise_release_env *= (-dt / rel_tau).exp();
                    }

                    // Granular density generator (cabasa / brush bristles vs continuous snare wires)
                    let white = if grain_period <= 1 {
                        self.rng.next_bipolar()
                    } else {
                        if v.noise_grain_cnt == 0 {
                            let prob = (density * 1.35).clamp(0.08, 1.0);
                            v.noise_grain_hold = if self.rng.next_unipolar() < prob {
                                self.rng.next_bipolar() * (1.0 / prob.sqrt())
                            } else {
                                0.0
                            };
                            v.noise_grain_cnt = grain_period;
                        } else {
                            v.noise_grain_cnt -= 1;
                            v.noise_grain_hold *= 0.88;
                        }
                        v.noise_grain_hold
                    };

                    // Dynamic LPF cutoff driven by velocity energy + noise envelope + rim strike position
                    let env_mod = 0.25 + 0.75 * (params.noise_lpf_env_amt * v.noise_env + (1.0 - params.noise_lpf_env_amt));
                    let vel_mod = (1.0 - params.noise_lpf_energy) + params.noise_lpf_energy * (0.28 + 1.15 * vel_bright);
                    let pos_mod = 0.80 + 0.45 * self.eff_strike_pos;
                    let dyn_cut = (self.eff_noise_cutoff * env_mod * vel_mod * pos_mod * (1.0 - 0.30 * wear_exc_soft))
                        .clamp(180.0, fs * 0.44);
                    // Update noise LPF every 8 samples (smooth & fast)
                    if i & 7 == 0 {
                        v.noise_lp.set_coeffs_from(Biquad::lowpass(fs, dyn_cut, params.noise_lpf_reso.clamp(0.4, 2.5)));
                    }

                    let filt = v.noise_mid_low.process(v.noise_hp.process(v.noise_lp.process(white)));
                    let shaped_env = v.noise_env.powf(0.45 + params.noise_shape) * v.noise_release_env;
                    noise_raw = filt * shaped_env * self.eff_noise_level * vel_gain;

                    v.noise_time_s += dt;
                    if !v.held && shaped_env < 1e-5 && v.noise_time_s > att_s + 0.01 {
                        v.noise_active = false;
                    }
                }

                // Time alignment delay (-20..+20 ms)
                v.imp_align_dl.write(imp_raw);
                v.noise_align_dl.write(noise_raw);
                let imp_sig = if align_ms > 0.05 {
                    v.imp_align_dl.read_linear(imp_align_samps)
                } else {
                    imp_raw
                };
                let noise_sig = if align_ms < -0.05 {
                    v.noise_align_dl.read_linear(noise_align_samps)
                } else {
                    noise_raw
                };

                // --- 3. 4-BAND COUPLED ZDF/TPT MODAL FILTERS ---
                let common_mul = self.eff_res_pitch_mul
                    * (v.note_bend_st / 12.0).exp2()
                    * v.wear_tune_mul;
                let pitch_mul = v.pitch_ratio * common_mul;
                let modal_pitch_mul = v.modal_pitch_ratio * common_mul;

                // von Kármán geometric nonlinear membrane tension stiffening: f_inst = f_0 * sqrt(1 + kappa * E)
                let tension_12 = (1.0 + params.energy_pitch_mod_12 * (v.modal_energy_12 * 14.0).min(0.95)).sqrt();
                let tension_34 = (1.0 + params.energy_pitch_mod_34 * (v.modal_energy_34 * 14.0).min(0.95)).sqrt();

                // Bessel-function radial strike-position modal weighting (J_0, J_1, J_2 nodal lines)
                let bessel_w = bessel_membrane_weights(self.eff_strike_pos);

                // Velocity excites higher modal bands relatively harder for natural brightness bloom
                let vel_hi_boost = 0.55 + 0.65 * v.vel;
                let rel_damp_mul = 1.0 - 0.12 * params.note_release_amount.clamp(0.0, 1.0);

                let mut modal_sum = 0.0;
                let mut modal_out = [0.0_f64; NUM_MODAL_BANDS];
                for b in 0..NUM_MODAL_BANDS {
                    let mb = params.modal_bands[b];
                    let band_vel_scale = if b >= 2 { vel_hi_boost } else { 1.0 };
                    let exc = (imp_sig * mb.impulse_send + noise_sig * mb.noise_send) * band_vel_scale * bessel_w[b];
                    let tens = if b < 2 { tension_12 } else { tension_34 };
                    let fb = (mb.feedback + self.eff_modal_fb_off - v.wear_damp_add) * muffler_fb_mul;
                    let fb = if !v.held && params.note_release && params.release_mode == ReleaseMode::NoiseAndResonator {
                        fb * rel_damp_mul
                    } else {
                        fb
                    };
                    let y = v.modals[b].process(exc, fs, mb.freq_hz * modal_pitch_mul * tens, fb);
                    modal_out[b] = y;
                    modal_sum += y;
                    tel_acc[b] += v.modals[b].energy;
                }
                v.modal_energy_12 = v.modal_energy_12 * 0.992 + (modal_out[0] * modal_out[0] + modal_out[1] * modal_out[1]) * 0.008;
                v.modal_energy_34 = v.modal_energy_34 * 0.992 + (modal_out[2] * modal_out[2] + modal_out[3] * modal_out[3]) * 0.008;
                // Advance wave phase for 3D VRIL Resonance Pad ripple animation
                v.wave_phase = (v.wave_phase + TWO_PI * (params.modal_bands[0].freq_hz * 0.08 * modal_pitch_mul).clamp(4.0, 90.0) * dt) % TWO_PI;

                // --- 4. RESONATORS (Continuous Waveguide + Matrices + Diffuser + Combs) ---
                let (res_l, res_r) = if matches!(bypass, MultiBypass::ResonatorBypass | MultiBypass::ExciterModalOnly) {
                    (0.0, 0.0)
                } else {
                    let res_in = imp_sig * (1.0 - params.modal_sends * 0.35)
                        + noise_sig * 0.65
                        + modal_sum * params.modal_sends;

                    // Energy-driven pitch modulation + band-limited noise micro-turbulence
                    let e_sqrt = v.res_energy.sqrt().min(1.5);
                    let mod_p = 1.0 + params.mod_pitch * e_sqrt * 0.22;
                    let turb = if params.mod_noise > 0.0 {
                        v.turb_lp = v.turb_lp * 0.992 + self.rng.next_bipolar() * 0.008;
                        v.turb_lp * params.mod_noise * 0.015
                    } else {
                        0.0
                    };
                    let f0 = (params.res_pitch_hz * pitch_mul * mod_p * (1.0 + turb)).clamp(25.0, fs * 0.25);
                    let main_d = (fs / f0).clamp(4.0, (fs / 24.0) - 8.0);

                    // Main waveguide read
                    let wg_out = v.main_dl.read_cubic(main_d);

                    // Harmonic secondary delay
                    let harm_d = (main_d * params.harm_pitch_ratio.clamp(0.02, 0.98)).clamp(2.0, (fs / 24.0) - 8.0);
                    let harm_out = v.harm_dl.read_cubic(harm_d);

                    // Matrix 1: 2D Orthogonal Givens Rotation scattering
                    let m1_d_a = (main_d / params.m1_pitch_ratio.clamp(0.30, 3.00)).clamp(3.0, (fs / 24.0) - 8.0);
                    let m1_d_b = (m1_d_a * 1.137).clamp(3.0, (fs / 24.0) - 8.0);
                    let m1_a = v.m1_dl_a.read_cubic(m1_d_a);
                    let m1_b = v.m1_dl_b.read_cubic(m1_d_b);
                    let rot1 = params.m1_rotation + self.eff_m1_rot_off + v.wear_rot_off + params.mod_m1_rot * e_sqrt * 1.4;
                    let (s1, c1) = rot1.sin_cos();
                    let m1_out_a = c1 * m1_a - s1 * m1_b;
                    let m1_out_b = s1 * m1_a + c1 * m1_b;

                    // Matrix 2: 2D Orthogonal Givens Rotation scattering
                    let m2_d_a = (main_d / params.m2_pitch_ratio.clamp(0.30, 3.00)).clamp(3.0, (fs / 24.0) - 8.0);
                    let m2_d_b = (m2_d_a * 1.273).clamp(3.0, (fs / 24.0) - 8.0);
                    let m2_a = v.m2_dl_a.read_cubic(m2_d_a);
                    let m2_b = v.m2_dl_b.read_cubic(m2_d_b);
                    let rot2 = params.m2_rotation - v.wear_rot_off * 0.7;
                    let (s2, c2) = rot2.sin_cos();
                    let m2_out_a = c2 * m2_a - s2 * m2_b;
                    let m2_out_b = s2 * m2_a + c2 * m2_b;

                    // Loop damping & muffler
                    let lp_cut = (self.eff_res_lp_cutoff * muffler_lp_mul * (1.0 - 0.25 * wear_exc_soft))
                        .clamp(300.0, fs * 0.44);
                    if i & 7 == 0 {
                        v.res_lp.set_cutoff(fs, lp_cut);
                        v.res_hp.set_cutoff(fs, params.res_hp_cutoff.clamp(10.0, 2000.0));
                    }

                    let mut fb = self.eff_res_feedback - v.wear_damp_add * self.eff_res_feedback.signum();
                    if !v.held && params.note_release && params.release_mode == ReleaseMode::NoiseAndResonator {
                        fb *= 1.0 - 0.14 * params.note_release_amount.clamp(0.0, 1.0);
                    }
                    fb = fb.clamp(-1.10, 1.10);

                    // Bipolar & super-unity (-1.10..+1.10) T60-invariant round-trip waveguide damping:
                    // - Negative fb flips phase for hollow/odd-mode wood & cylindrical resonances.
                    // - |fb| > 1.0 (up to 1.10) drives gentle super-unity self-limiting into the in-loop tanh.
                    // - Muffler damps T60 (-15% Half / -30% Full) & upper partials while preserving fundamental.
                    let fb_abs = fb.abs();
                    let t60_res = (0.04 * (95.0_f64).powf(fb_abs.min(1.0))) * muffler_t60_mul;
                    let super_unity = if fb_abs > 1.0 { 1.0 + (fb_abs - 1.0) * 0.12 } else { 1.0 };
                    let g_main = ((-6.907755 * (main_d / fs) / t60_res).exp() * super_unity).min(1.02) * fb.signum();
                    let g_m1 = ((-6.907755 * (m1_d_a / fs) / t60_res).exp() * super_unity).min(1.015);
                    let g_m2 = ((-6.907755 * (m2_d_a / fs) / t60_res).exp() * super_unity).min(1.015);

                    // Strictly unitary orthogonal coupling across the 5-line waveguide/matrix FDN:
                    // (wg_coupled^2 + m1a_coupled^2 == wg_out^2 + m1_out_a^2 — ZERO energy leak!)
                    let c_wg = 0.948683298; // cos(atan(1/3))
                    let s_wg = 0.316227766; // sin(atan(1/3))
                    let wg_coupled = c_wg * wg_out - s_wg * m1_out_a + harm_out * params.harm_mix * 0.08;
                    let m1a_coupled = s_wg * wg_out + c_wg * m1_out_a;
                    let m1b_coupled = c_wg * m1_out_b - s_wg * m2_out_a;
                    let m2a_coupled = s_wg * m1_out_b + c_wg * m2_out_a;

                    let lp_out = if lp_cut >= 18_500.0 && params.res_muffler == MufflerMode::Off {
                        wg_coupled
                    } else {
                        let lp = v.res_lp.process(wg_coupled);
                        // Muffler nonlinear HF partial damping: preserve warm fundamental, compress HF ring
                        if params.res_muffler != MufflerMode::Off {
                            let hf = wg_coupled - lp;
                            let damp_hf = hf / (1.0 + hf.abs() * (1.0 - muffler_t60_mul) * 6.0);
                            lp + damp_hf * muffler_t60_mul
                        } else {
                            lp
                        }
                    };
                    // Keep only DC blocker inside the feedback loop so HPF never kills low-loss resonance;
                    // apply `res_hp` cleanly on the resonator output below.
                    let filt_fb = v.res_dc.process(lp_out);
                    let sat = params.res_sat_limit.max(0.25);
                    let next_main = ((res_in * 0.45 + filt_fb * g_main) / sat).tanh() * sat;
                    let next_main = if next_main.abs() < 1e-18 { 0.0 } else { next_main };

                    v.main_dl.write(next_main);
                    v.harm_dl.write((res_in * 0.50 + next_main * 0.45).clamp(-6.0, 6.0));

                    // Unitary Givens scattering matrices preserve energy with exact loop gain `g_m1`/`g_m2`
                    v.m1_dl_a.write(((res_in * 0.22 + m1a_coupled * g_m1) / sat).tanh() * sat);
                    v.m1_dl_b.write(((m1b_coupled * g_m1) / sat).tanh() * sat);
                    v.m2_dl_a.write(((res_in * 0.18 + m2a_coupled * g_m2) / sat).tanh() * sat);
                    v.m2_dl_b.write(((m2_out_b * g_m2) / sat).tanh() * sat);

                    // 4-Stage Cascaded Schroeder/Gardner Allpass Diffuser wrapped in a T60-invariant
                    // energy-accumulating wash loop (uses Character Timbre 1..12 coprime delay tables!)
                    let ap_g = (0.35 + self.eff_diff_decay * 0.38).clamp(0.25, 0.72);
                    let t60_diff = (0.04 * (110.0_f64).powf(self.eff_diff_decay.clamp(0.05, 0.99))) * muffler_t60_mul;
                    let mut total_diff_ms = 0.0;
                    for s in 0..NUM_DIFFUSER_STAGES {
                        total_diff_ms += diff_base_ms[s] * (1.0 + self.eff_diff_detune * (s as f64 * 0.35 + 0.2));
                    }
                    let g_wash = (-6.907755 * (total_diff_ms * 0.001) / t60_diff).exp().min(0.985);
                    let wash_exc = next_main * 0.42 + (m1_out_b + m2_out_b) * 0.28;
                    let mut diff_sig = ((wash_exc + v.diff_fb * g_wash) / sat).tanh() * sat;
                    for s in 0..NUM_DIFFUSER_STAGES {
                        let d_ms = diff_base_ms[s] * (1.0 + self.eff_diff_detune * (s as f64 * 0.35 + 0.2));
                        let d_samps = (d_ms * 0.001 * fs).clamp(2.0, fs * 0.032);
                        let delayed = v.diff_dl[s].read_linear(d_samps);
                        // Exact unity-magnitude Schroeder allpass: H(z) = (g + z^-D) / (1 + g z^-D)
                        let v_in = diff_sig - ap_g * delayed;
                        v.diff_dl[s].write(v_in);
                        diff_sig = ap_g * v_in + delayed;
                    }
                    v.diff_fb = if diff_sig.abs() < 1e-18 { 0.0 } else { diff_sig };
                    let diff_mix = (params.diff_timbre / 8.0).clamp(0.0, 1.0);

                    // Parallel Combs
                    let mut comb_sig = 0.0;
                    if params.comb_amount > 0.01 {
                        let base_c = (main_d * (0.18 + params.comb_pitch_ratio * 0.72)).clamp(3.0, fs * 0.022);
                        for c in 0..NUM_COMBS {
                            let cd = (base_c * COMB_RATIOS[c]).clamp(3.0, fs * 0.022);
                            let co = v.comb_dl[c].read_linear(cd);
                            v.comb_dl[c].write(next_main * 0.5 + co * (fb.abs() * 0.76));
                            comb_sig += co * (1.0 / NUM_COMBS as f64);
                        }
                    }

                    // Energy followers
                    let e_coeff = (-dt / (0.005 + params.mod_energy * 0.08)).exp();
                    v.res_energy = v.res_energy * e_coeff + next_main * next_main * (1.0 - e_coeff);
                    v.m1_energy = v.m1_energy * 0.994 + (m1_out_a * m1_out_a + m1_out_b * m1_out_b) * 0.003;
                    v.m2_energy = v.m2_energy * 0.994 + (m2_out_a * m2_out_a + m2_out_b * m2_out_b) * 0.003;
                    v.diff_energy = v.diff_energy * 0.994 + diff_sig * diff_sig * 0.006;
                    v.comb_energy = v.comb_energy * 0.994 + comb_sig * comb_sig * 0.006;

                    tel_acc[4] += v.res_energy;
                    tel_acc[5] += v.m1_energy;
                    tel_acc[6] += v.m2_energy;
                    tel_acc[7] += v.diff_energy + v.comb_energy;

                    // Stereo decorrelation between Matrix A/B and Diffuser, with clean output HPF
                    let hp_sub = v.res_hp.process(next_main);
                    let main_hp = next_main - hp_sub;
                    let rl = main_hp * 0.65
                        + m1_out_a * 0.30
                        + m2_out_b * 0.22
                        + diff_sig * diff_mix * 0.65
                        + comb_sig * params.comb_amount * 0.45;
                    let rr = main_hp * 0.65
                        + m1_out_b * 0.30
                        + m2_out_a * 0.22
                        - diff_sig * diff_mix * 0.55
                        + comb_sig * params.comb_amount * 0.45;
                    (rl, rr)
                };

                // Blend Exciter Dry + Modal + Resonator
                let blend = params.res_modal_blend.clamp(0.0, 1.0);
                let res_w = if matches!(bypass, MultiBypass::ResonatorBypass | MultiBypass::ExciterModalOnly) {
                    0.0
                } else {
                    (1.0 - blend) * 1.45
                };
                let mod_w = blend * 1.55;
                let dry_sig = (imp_sig * params.imp_mix + noise_sig * params.noise_mix) * params.dry_adjust;

                // Wear mechanical rattle buzz (only when wear > 0)
                let buzz = if v.wear_buzz > 0.0 {
                    let env = (v.res_energy + v.modal_energy_12).sqrt();
                    if env > 0.015 {
                        self.rng.next_bipolar() * v.wear_buzz * env
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };

                let vl = (dry_sig + modal_sum * mod_w + res_l * res_w + buzz) * v.fade_gain;
                let vr = (dry_sig + modal_sum * mod_w + res_r * res_w + buzz) * v.fade_gain;

                sum_l += vl;
                sum_r += vr;

                // Voice silence retirement
                let inst_mag = vl.abs().max(vr.abs());
                if !v.imp_active && !v.noise_active && inst_mag < 1e-6 {
                    v.silent_samples += 1;
                    if v.silent_samples > (fs * 0.08) as u32 {
                        v.reset();
                    }
                } else {
                    v.silent_samples = 0;
                }
            }

            // --- 5. FINAL PROCESSING ---
            let (mut fl, mut fr) = if matches!(bypass, MultiBypass::FinalProcBypass | MultiBypass::ExciterModalOnly) {
                (sum_l, sum_r)
            } else {
                // Body EQ + High Boost
                let mut l = self.high_eq_l.process(self.body_eq_l.process(sum_l));
                let mut r = self.high_eq_r.process(self.body_eq_r.process(sum_r));

                // Character 1..12
                l = Self::apply_character(l, params.character_timbre);
                r = Self::apply_character(r, params.character_timbre);

                // Musical drum-bus compressor
                let peak = l.abs().max(r.abs());
                let coeff = if peak > self.comp_env { comp_att } else { comp_rel };
                self.comp_env = coeff * self.comp_env + (1.0 - coeff) * peak;
                if self.comp_env > comp_thresh && comp_amt > 0.01 {
                    let over = self.comp_env / comp_thresh.max(1e-4);
                    let gr = over.powf(1.0 / comp_ratio - 1.0);
                    l *= gr;
                    r *= gr;
                }
                (l, r)
            };

            // Direct mono compatibility or stereo pan + Source Delay
            if params.direct_mono {
                let m = 0.5 * (fl + fr);
                fl = m;
                fr = m;
            } else {
                let m = 0.5 * (fl + fr);
                let s = 0.5 * (fl - fr) * params.mic_spread.clamp(0.0, 1.0);
                fl = (m + s) * pan_l * 1.41421356;
                fr = (m - s) * pan_r * 1.41421356;
            }

            self.src_delay_l.write(fl);
            self.src_delay_r.write(fr);
            let dl_l = if params.source_delay_mode == SourceDelayMode::NoDelay {
                fl
            } else {
                self.src_delay_l.read_linear(dl_l_samps)
            };
            let dl_r = if params.source_delay_mode == SourceDelayMode::NoDelay {
                fr
            } else {
                self.src_delay_r.read_linear(dl_r_samps)
            };

            // Room simulator (bypassed if ExciterModalOnly or FinalProcBypass or room_enabled=false)
            let (rl, rr) = if params.room_enabled
                && !matches!(bypass, MultiBypass::FinalProcBypass | MultiBypass::ExciterModalOnly)
            {
                self.ambience.process_stereo(dl_l, dl_r)
            } else {
                (dl_l, dl_r)
            };

            // Main level + DC block + brickwall soft safety ceiling (0 clips!)
            let yl = (self.dc_l.process(rl) * main_gain).clamp(-0.99, 0.99);
            let yr = (self.dc_r.process(rr) * main_gain).clamp(-0.99, 0.99);
            out_l[i] = if yl.is_finite() { yl as f32 } else { 0.0 };
            out_r[i] = if yr.is_finite() { yr as f32 } else { 0.0 };
        }

        // Update 8-channel telemetry (RMS-like smoothed amplitude in 0..1)
        let inv_n = 1.0 / n as f64;
        for ch in 0..8 {
            let e = (tel_acc[ch] * inv_n).sqrt().min(1.0) as f32;
            self.telemetry_energies[ch] = self.telemetry_energies[ch] * 0.65 + e * 0.35;
        }

        // Update per-voice strike telemetry (top 8 active voices for 3D VRIL Resonance Pad)
        let mut s_idx = 0usize;
        for v in &self.voices {
            if v.active && s_idx < 8 {
                let e = (v.res_energy + v.modal_energy_12 + v.modal_energy_34).sqrt().min(1.0) as f32;
                self.voice_strikes_tel[s_idx] = VoiceStrikeTelemetry {
                    x: v.strike_x as f32,
                    y: v.strike_y as f32,
                    energy: e,
                    phase: v.wave_phase as f32,
                };
                s_idx += 1;
            }
        }
        while s_idx < 8 {
            self.voice_strikes_tel[s_idx] = VoiceStrikeTelemetry::default();
            s_idx += 1;
        }
    }
}

impl PmsInstrument for PercussionDesigner {
    fn note_on(&mut self, note: u8, velocity: u8) {
        self.trigger_note(note, velocity);
    }

    fn note_off(&mut self, note: u8) {
        self.release_note(note);
    }

    fn control_change(&mut self, cc: u8, value: u8) {
        let norm = (value as f64 / 127.0).clamp(0.0, 1.0);
        match cc {
            1 => self.macros[0].value = norm,
            2 => self.macros[1].value = norm,
            11 => self.macros[2].value = norm,
            74 => self.macros[3].value = norm,
            7 => self.params.main_level = norm,
            10 => {
                self.params.stage_x = norm * 2.0 - 1.0;
                self.sync_room_and_eq();
            }
            64 => {
                let down = value >= 64;
                if self.sustain_pedal && !down {
                    self.sustain_pedal = false;
                    for v in &mut self.voices {
                        if v.active {
                            v.held = false;
                        }
                    }
                } else {
                    self.sustain_pedal = down;
                }
            }
            90 => {
                self.params.room_size = RoomSize::from_norm(norm);
                self.sync_room_and_eq();
            }
            91 => {
                self.params.ambience_amount = norm;
                self.sync_room_and_eq();
            }
            120 | 123 => self.panic(),
            _ => {
                // Route any other mapped CC in PERC_DESIGNER_CONTROLS
                for spec in PERC_DESIGNER_CONTROLS {
                    if spec.cc == Some(cc) {
                        self.set_control(spec.id, norm);
                        break;
                    }
                }
            }
        }
    }

    fn pitch_bend(&mut self, value_14bit: u16) {
        let norm = (value_14bit as f64 - 8192.0) / 8192.0;
        self.pitch_bend_st = norm.clamp(-1.0, 1.0) * self.params.pitch_bend_range;
    }

    fn set_bend_range(&mut self, semitones: f64) {
        self.params.pitch_bend_range = semitones.clamp(0.0, 12.0);
    }

    fn channel_pressure(&mut self, v: f64) {
        self.channel_press = v.clamp(0.0, 1.0);
    }

    fn poly_pressure(&mut self, note: u8, v: f64) {
        let p = v.clamp(0.0, 1.0);
        for voice in &mut self.voices {
            if voice.active && voice.note == note {
                voice.poly_press = p;
            }
        }
    }

    fn note_bend(&mut self, note: u8, semitones: f64) {
        for voice in &mut self.voices {
            if voice.active && voice.note == note {
                voice.note_bend_st = semitones;
            }
        }
    }

    fn note_timbre(&mut self, note: u8, v: f64) {
        let t = v.clamp(0.0, 1.0);
        for voice in &mut self.voices {
            if voice.active && voice.note == note {
                voice.note_timbre = t;
            }
        }
    }

    fn controls(&self) -> &'static [ControlSpec] {
        PERC_DESIGNER_CONTROLS
    }

    fn set_control(&mut self, id: &str, norm: f64) -> bool {
        let v = norm.clamp(0.0, 1.0);
        match id {
            "m1" => self.macros[0].value = v,
            "m2" => self.macros[1].value = v,
            "m3" => self.macros[2].value = v,
            "m4" => self.macros[3].value = v,
            "m5_tune" => self.params.m5_tune = v * 2.0 - 1.0,
            "m6_resonance" => self.params.m6_resonance = v * 2.0 - 1.0,
            "m7_timbre" => self.params.m7_timbre = v * 2.0 - 1.0,
            "imp_level" => self.params.imp_level = 0.01 + v * 0.99,
            "noise_level" => self.params.noise_level = 0.01 + v * 0.99,
            "imp_decay" => self.params.imp_decay_ms = 0.5 + v * 319.5,
            "noise_decay" => self.params.noise_decay_ms = 8.0 * (625.0_f64).powf(v),
            "noise_density" => self.params.noise_density = 0.03 + v * 0.77,
            "noise_cutoff" => self.params.noise_lpf_cutoff = 900.0 * (22.222_f64).powf(v),
            "time_align" => self.params.time_align_delay = (v * 2.0 - 1.0) * 20.0,
            "res_pitch" => self.params.res_pitch_hz = 30.0 * (33.333_f64).powf(v),
            "res_feedback" => self.params.res_feedback = (v * 2.0 - 1.0) * 1.10,
            "res_lp_cutoff" => self.params.res_lp_cutoff = 900.0 * (26.667_f64).powf(v),
            "res_hp_cutoff" => self.params.res_hp_cutoff = 10.0 * (40.0_f64).powf(v),
            "res_modal_blend" => self.params.res_modal_blend = v,
            "m1_rotation" => self.params.m1_rotation = v * PI,
            "m2_rotation" => self.params.m2_rotation = v * PI,
            "diff_decay" => self.params.diff_decay = 0.10 + v * 0.89,
            "diff_detuning" => self.params.diff_detuning = v * 0.70,
            "muffler" => {
                self.params.res_muffler = if v < 0.33 {
                    MufflerMode::Off
                } else if v < 0.67 {
                    MufflerMode::Half
                } else {
                    MufflerMode::Full
                };
            }
            "multi_bypass" => {
                self.params.multi_bypass = if v < 0.25 {
                    MultiBypass::Off
                } else if v < 0.50 {
                    MultiBypass::ResonatorBypass
                } else if v < 0.75 {
                    MultiBypass::FinalProcBypass
                } else {
                    MultiBypass::ExciterModalOnly
                };
            }
            "body_gain" => self.params.body_gain_db = v * 12.0,
            "high_boost_gain" => self.params.high_boost_gain = v * 12.0,
            "character_timbre" => self.params.character_timbre = ((v * 11.0).round() as u8 + 1).clamp(1, 12),
            "compression" => self.params.compression = 0.15 + v * 0.80,
            "kb_track" => self.params.kb_track_amount = v,
            "kb_track_res_modal" => self.params.kb_track_res_modal = v,
            "note_release_amount" => self.params.note_release_amount = v,
            "strike_position" => self.params.strike_position = v,
            "voices" => {
                self.params.voices = if v < 0.25 {
                    4
                } else if v < 0.50 {
                    8
                } else if v < 0.75 {
                    16
                } else {
                    32
                };
            }
            "room_size" => self.params.room_size = RoomSize::from_norm(v),
            "ambience" => self.params.ambience_amount = v,
            "stage_x" => self.params.stage_x = v * 2.0 - 1.0,
            "stage_y" => self.params.stage_y = v,
            "main_level" => self.params.main_level = v,
            _ => return false,
        }
        self.sync_room_and_eq();
        true
    }

    fn get_control(&self, id: &str) -> Option<f64> {
        let val = match id {
            "m1" => self.macros[0].value,
            "m2" => self.macros[1].value,
            "m3" => self.macros[2].value,
            "m4" => self.macros[3].value,
            "m5_tune" => (self.params.m5_tune + 1.0) * 0.5,
            "m6_resonance" => (self.params.m6_resonance + 1.0) * 0.5,
            "m7_timbre" => (self.params.m7_timbre + 1.0) * 0.5,
            "imp_level" => (self.params.imp_level - 0.01) / 0.99,
            "noise_level" => (self.params.noise_level - 0.01) / 0.99,
            "imp_decay" => (self.params.imp_decay_ms - 0.5) / 319.5,
            "noise_decay" => (self.params.noise_decay_ms / 8.0).max(1.0).ln() / 625.0_f64.ln(),
            "noise_density" => (self.params.noise_density - 0.03) / 0.77,
            "noise_cutoff" => (self.params.noise_lpf_cutoff / 900.0).max(1.0).ln() / 22.222_f64.ln(),
            "time_align" => (self.params.time_align_delay / 20.0 + 1.0) * 0.5,
            "res_pitch" => (self.params.res_pitch_hz / 30.0).max(1.0).ln() / 33.333_f64.ln(),
            "res_feedback" => (self.params.res_feedback / 1.10 + 1.0) * 0.5,
            "res_lp_cutoff" => (self.params.res_lp_cutoff / 900.0).max(1.0).ln() / 26.667_f64.ln(),
            "res_hp_cutoff" => (self.params.res_hp_cutoff / 10.0).max(1.0).ln() / 40.0_f64.ln(),
            "res_modal_blend" => self.params.res_modal_blend,
            "m1_rotation" => self.params.m1_rotation / PI,
            "m2_rotation" => self.params.m2_rotation / PI,
            "diff_decay" => (self.params.diff_decay - 0.10) / 0.89,
            "diff_detuning" => self.params.diff_detuning / 0.70,
            "muffler" => match self.params.res_muffler {
                MufflerMode::Off => 0.0,
                MufflerMode::Half => 0.5,
                MufflerMode::Full => 1.0,
            },
            "multi_bypass" => match self.params.multi_bypass {
                MultiBypass::Off => 0.0,
                MultiBypass::ResonatorBypass => 0.33,
                MultiBypass::FinalProcBypass => 0.66,
                MultiBypass::ExciterModalOnly => 1.0,
            },
            "body_gain" => self.params.body_gain_db / 12.0,
            "high_boost_gain" => self.params.high_boost_gain / 12.0,
            "character_timbre" => (self.params.character_timbre.saturating_sub(1)) as f64 / 11.0,
            "compression" => (self.params.compression - 0.15) / 0.80,
            "kb_track" => self.params.kb_track_amount,
            "kb_track_res_modal" => self.params.kb_track_res_modal,
            "note_release_amount" => self.params.note_release_amount,
            "strike_position" => self.params.strike_position,
            "voices" => match self.params.voices {
                0..=4 => 0.0,
                5..=8 => 0.33,
                9..=16 => 0.66,
                _ => 1.0,
            },
            "room_size" => self.params.room_size.to_norm(),
            "ambience" => self.params.ambience_amount,
            "stage_x" => (self.params.stage_x + 1.0) * 0.5,
            "stage_y" => self.params.stage_y,
            "main_level" => self.params.main_level,
            _ => return None,
        };
        Some(val.clamp(0.0, 1.0))
    }

    fn set_wear(&mut self, wear: Wear) {
        self.wear = wear;
    }

    fn wear(&self) -> Wear {
        self.wear
    }

    fn set_tuning_hz(&mut self, a4: f64) {
        self.tuning_a4 = a4.clamp(380.0, 500.0);
    }

    fn set_micro_tuning(&mut self, cents: [f64; 12]) {
        self.micro_tuning = cents;
    }

    fn panic(&mut self) {
        for v in &mut self.voices {
            v.reset();
        }
        self.sustain_pedal = false;
        self.comp_env = 0.0;
        self.telemetry_energies = [0.0; 8];
        self.voice_strikes_tel = [VoiceStrikeTelemetry::default(); 8];
    }

    fn render(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        self.render_stereo(out_l, out_r);
    }
}

/// Keep `midi_to_hz` reachable for helper callers if needed.
#[allow(dead_code)]
fn _note_hz(note: u8) -> f64 {
    midi_to_hz(note as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn db(x: f32) -> f32 {
        20.0 * x.max(1e-9).log10()
    }

    fn render_hit(preset: PercDesignerPreset, fs: f64, note: u8, vel: u8, dur_s: f64) -> (Vec<f32>, Vec<f32>) {
        let mut pd = PercussionDesigner::new(preset, fs, 42);
        pd.params.random_velocity = 0.0; // deterministic test
        pd.note_on(note, vel);
        let total = (fs * dur_s) as usize;
        let mut l = vec![0.0_f32; total];
        let mut r = vec![0.0_f32; total];
        let block = 256;
        let mut pos = 0;
        while pos < total {
            let end = (pos + block).min(total);
            pd.render_stereo(&mut l[pos..end], &mut r[pos..end]);
            pos = end;
        }
        (l, r)
    }

    /// Simple DFT spectral centroid (Hz) over first `win` samples (power-of-two stride).
    fn spectral_centroid_hz(sig: &[f32], fs: f64) -> f64 {
        let n = 2048.min(sig.len());
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        // Sample 128 log/linear frequency bins up to 16 kHz for fast exact DFT centroid
        for k in 1..256 {
            let freq = (k as f64 / 256.0) * 14000.0;
            if freq >= fs * 0.45 {
                break;
            }
            let w = TWO_PI * freq / fs;
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for (i, &s) in sig[..n].iter().enumerate() {
                let win = 0.5 * (1.0 - (TWO_PI * i as f64 / n as f64).cos());
                let x = s as f64 * win;
                let ang = w * i as f64;
                re += x * ang.cos();
                im -= x * ang.sin();
            }
            let mag = (re * re + im * im).sqrt();
            num += freq * mag;
            den += mag;
        }
        if den > 1e-12 { num / den } else { 0.0 }
    }

    /// Estimate high-band (>1.5 kHz) relative RMS energy using a 2nd-order HPF.
    fn high_band_energy(sig: &[f32], fs: f64) -> f64 {
        let mut hp = Biquad::highpass(fs, 1500.0, 0.707);
        let mut sum = 0.0_f64;
        for &s in sig {
            let y = hp.process(s as f64);
            sum += y * y;
        }
        (sum / sig.len().max(1) as f64).sqrt()
    }

    /// Estimate T60 (ms) from Schroeder backward energy decay (-5 dB to -25 dB extrapolated x3).
    fn estimate_t60_ms(sig: &[f32], fs: f64) -> f64 {
        let mut sch = vec![0.0_f64; sig.len()];
        let mut acc = 0.0_f64;
        for i in (0..sig.len()).rev() {
            acc += (sig[i] as f64) * (sig[i] as f64);
            sch[i] = acc;
        }
        let e0 = sch[0].max(1e-18);
        let t5 = sch.iter().position(|&e| 10.0 * (e / e0).max(1e-12).log10() <= -5.0).unwrap_or(0);
        let t25 = sch
            .iter()
            .position(|&e| 10.0 * (e / e0).max(1e-12).log10() <= -25.0)
            .unwrap_or(sig.len() - 1);
        let dt_ms = (t25.saturating_sub(t5)) as f64 * 1000.0 / fs;
        dt_ms * 3.0
    }

    #[test]
    fn all_24_presets_finite_gain_staged_48k_and_96k() {
        assert_eq!(PercDesignerPreset::ALL.len(), 24);
        let mut out_of_range = Vec::new();
        for &fs in &[48_000.0, 96_000.0] {
            for &preset in &PercDesignerPreset::ALL {
                let (l, r) = render_hit(preset, fs, preset.default_note(), 100, 0.45);
                assert!(l.iter().all(|x| x.is_finite()), "{:?} @ {} produced non-finite L", preset, fs);
                assert!(r.iter().all(|x| x.is_finite()), "{:?} @ {} produced non-finite R", preset, fs);
                let pk = l.iter().chain(r.iter()).map(|x| x.abs()).fold(0.0_f32, f32::max);
                let pk_db = db(pk);
                if fs == 48_000.0 {
                    eprintln!("PEAK48 {:16?} = {:6.2} dBFS", preset, pk_db);
                }
                if !(pk_db >= -14.5 && pk_db <= -5.5) || pk >= 0.995 {
                    out_of_range.push(format!("{:?}@{}: {:.2} dBFS", preset, fs as u32, pk_db));
                }
            }
        }
        assert!(out_of_range.is_empty(), "Presets out of [-14.5, -5.5] dBFS: {:?}", out_of_range);
    }

    #[test]
    fn velocity_brightness_bloom_on_bell_conga_snare() {
        for &(preset, note) in &[
            (PercDesignerPreset::Bell2, 60u8),
            (PercDesignerPreset::Conga1, 60u8),
            (PercDesignerPreset::Snare1, 60u8),
        ] {
            let (l40, _) = render_hit(preset, 48_000.0, note, 40, 0.35);
            let (l127, _) = render_hit(preset, 48_000.0, note, 127, 0.35);
            let hi40 = high_band_energy(&l40, 48_000.0);
            let hi127 = high_band_energy(&l127, 48_000.0);
            let pk40 = l40.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
            let pk127 = l127.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
            // High-band energy at v127 must be significantly stronger than v40
            assert!(
                hi127 > hi40 * 2.5,
                "{:?}: expected v127 high-band energy ({:.5}) >> v40 ({:.5})",
                preset,
                hi127,
                hi40
            );
            // Normalized high-band ratio (brightness) should also bloom on v127 vs v40
            let ratio40 = hi40 / (pk40 as f64).max(1e-6);
            let ratio127 = hi127 / (pk127 as f64).max(1e-6);
            assert!(
                ratio127 > ratio40 * 1.02,
                "{:?}: expected v127 brightness ratio ({:.4}) > v40 ({:.4})",
                preset,
                ratio127,
                ratio40
            );
        }
    }

    #[test]
    fn eight_hit_roll_crash_buildup_vs_snare_saturation() {
        let fs = 48_000.0;
        let hit_samps = (fs * 0.100) as usize; // 100 ms spacing

        // 1. Crash 8-hit roll must accumulate significant wash energy (+4 dB+ RMS)
        let mut crash = PercussionDesigner::new(PercDesignerPreset::Crash, fs, 7);
        crash.params.random_velocity = 0.0;
        let mut h1_rms = 0.0_f64;
        let mut h8_rms = 0.0_f64;
        for hit in 0..8 {
            crash.note_on(60, 100);
            let mut l = vec![0.0_f32; hit_samps];
            let mut r = vec![0.0_f32; hit_samps];
            crash.render_stereo(&mut l, &mut r);
            let rms = (l.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / hit_samps as f64).sqrt();
            if hit == 0 {
                h1_rms = rms;
            }
            if hit == 7 {
                h8_rms = rms;
            }
        }
        let crash_buildup_db = 20.0 * (h8_rms / h1_rms.max(1e-9)).log10();
        eprintln!("ROLL Crash h1->h8 RMS buildup = {:+.2} dB", crash_buildup_db);
        assert!(
            crash_buildup_db >= 4.0,
            "Crash 8-hit roll should accumulate >= +4.0 dB RMS wash, got {:+.2} dB",
            crash_buildup_db
        );

        // 2. Snare1 8-hit roll must saturate cleanly (bounded buildup < +3.5 dB)
        let mut snare = PercussionDesigner::new(PercDesignerPreset::Snare1, fs, 7);
        snare.params.random_velocity = 0.0;
        let mut s1_rms = 0.0_f64;
        let mut s8_rms = 0.0_f64;
        for hit in 0..8 {
            snare.note_on(60, 100);
            let mut l = vec![0.0_f32; hit_samps];
            let mut r = vec![0.0_f32; hit_samps];
            snare.render_stereo(&mut l, &mut r);
            let rms = (l.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / hit_samps as f64).sqrt();
            if hit == 0 {
                s1_rms = rms;
            }
            if hit == 7 {
                s8_rms = rms;
            }
        }
        let snare_buildup_db = 20.0 * (s8_rms / s1_rms.max(1e-9)).log10();
        eprintln!("ROLL Snare1 h1->h8 RMS buildup = {:+.2} dB", snare_buildup_db);
        assert!(
            snare_buildup_db.abs() <= 3.5,
            "Snare1 8-hit roll should saturate cleanly within ±3.5 dB, got {:+.2} dB",
            snare_buildup_db
        );
    }

    #[test]
    fn wave_theory_bipolar_super_unity_muffler_bessel_and_32_voices() {
        let fs = 48_000.0;

        // 1. Bipolar (-1.08) and super-unity (+1.08) resonator feedback remain strictly finite & bounded
        for &fb in &[-1.08_f64, 1.08_f64] {
            let mut pd = PercussionDesigner::new(PercDesignerPreset::Conga1, fs, 77);
            pd.params.random_velocity = 0.0;
            pd.params.res_feedback = fb;
            pd.note_on(60, 110);
            let mut l = vec![0.0_f32; 24_000];
            let mut r = vec![0.0_f32; 24_000];
            pd.render_stereo(&mut l, &mut r);
            assert!(l.iter().all(|x| x.is_finite() && x.abs() <= 1.0), "fb={} blew up", fb);
        }

        // 2. Muffler Full damps T60 relative to Off
        let mut m_off = PercussionDesigner::new(PercDesignerPreset::Conga1, fs, 77);
        let mut m_full = PercussionDesigner::new(PercDesignerPreset::Conga1, fs, 77);
        m_off.params.random_velocity = 0.0;
        m_full.params.random_velocity = 0.0;
        m_full.params.res_muffler = MufflerMode::Full;
        m_off.note_on(60, 100);
        m_full.note_on(60, 100);
        let (mut l_off, mut r_off) = (vec![0.0_f32; 48_000], vec![0.0_f32; 48_000]);
        let (mut l_full, mut r_full) = (vec![0.0_f32; 48_000], vec![0.0_f32; 48_000]);
        m_off.render_stereo(&mut l_off, &mut r_off);
        m_full.render_stereo(&mut l_full, &mut r_full);
        let t60_off = estimate_t60_ms(&l_off, fs);
        let t60_full = estimate_t60_ms(&l_full, fs);
        assert!(t60_full < t60_off, "Muffler Full ({:.0}ms) should shorten T60 vs Off ({:.0}ms)", t60_full, t60_off);

        // 3. Bessel radial strike position (center r=0.05 vs rim r=0.85) shifts brightness upward
        let mut center = PercussionDesigner::new(PercDesignerPreset::Conga1, fs, 77);
        let mut rim = PercussionDesigner::new(PercDesignerPreset::Conga1, fs, 77);
        center.params.random_velocity = 0.0;
        rim.params.random_velocity = 0.0;
        center.params.strike_position = 0.05;
        rim.params.strike_position = 0.85;
        center.note_on(60, 100);
        rim.note_on(60, 100);
        let (mut lc, mut rc) = (vec![0.0_f32; 8192], vec![0.0_f32; 8192]);
        let (mut lr, mut rr) = (vec![0.0_f32; 8192], vec![0.0_f32; 8192]);
        center.render_stereo(&mut lc, &mut rc);
        rim.render_stereo(&mut lr, &mut rr);
        assert!(
            spectral_centroid_hz(&lr, fs) > spectral_centroid_hz(&lc, fs),
            "Bessel rim strike should be brighter than center strike"
        );

        // 4. 32-voice polyphony + per-voice strike telemetry
        let mut poly = PercussionDesigner::new(PercDesignerPreset::TimpaniHybrid, fs, 77);
        poly.params.voices = 32;
        for n in 36..68u8 {
            poly.note_on(n, 90);
        }
        let (mut lp, mut rp) = (vec![0.0_f32; 1024], vec![0.0_f32; 1024]);
        poly.render_stereo(&mut lp, &mut rp);
        assert!(lp.iter().all(|x| x.is_finite() && x.abs() <= 1.0));
        let strikes = poly.voice_strikes();
        assert!(strikes.iter().filter(|s| s.energy > 0.0).count() >= 4);
    }

    #[test]
    fn controls_roundtrip_macros_bypass_and_wear_contract() {
        let mut pd = PercussionDesigner::new(PercDesignerPreset::Snare1, 48_000.0, 123);
        pd.params.random_velocity = 0.0;

        // 1. Controls round-trip
        let specs = pd.controls();
        assert!(specs.len() >= 30);
        for spec in specs {
            assert!(pd.set_control(spec.id, 0.5), "set_control failed for {}", spec.id);
            let got = pd.get_control(spec.id).expect("get_control missing");
            assert!(
                (got - 0.5).abs() < 0.20,
                "control {} round-trip mismatch: set 0.5, got {}",
                spec.id,
                got
            );
        }
        assert!(!pd.set_control("nonexistent_param", 0.5));
        assert!(pd.get_control("nonexistent_param").is_none());

        // 2. Preset lookup by name + telemetry
        assert_eq!(preset_by_name("snare_1"), Some(PercDesignerPreset::Snare1));
        assert_eq!(preset_by_name("Kick808"), Some(PercDesignerPreset::Kick808));
        assert_eq!(preset_by_name("Ride Crash Mallet"), Some(PercDesignerPreset::RideCrashMallet));

        // 3. M1-M7 modulation audibly changes output
        let mut a = PercussionDesigner::new(PercDesignerPreset::Conga1, 48_000.0, 55);
        let mut b = PercussionDesigner::new(PercDesignerPreset::Conga1, 48_000.0, 55);
        a.params.random_velocity = 0.0;
        b.params.random_velocity = 0.0;
        b.set_control("m5_tune", 0.85);
        b.set_control("m6_resonance", 0.90);
        b.set_control("m7_timbre", 0.95);
        b.set_control("m1", 0.80);
        a.note_on(60, 100);
        b.note_on(60, 100);
        let (mut la, mut ra) = (vec![0.0_f32; 4096], vec![0.0_f32; 4096]);
        let (mut lb, mut rb) = (vec![0.0_f32; 4096], vec![0.0_f32; 4096]);
        a.render_stereo(&mut la, &mut ra);
        b.render_stereo(&mut lb, &mut rb);
        let diff_macro: f32 = la.iter().zip(lb.iter()).map(|(x, y)| (x - y).abs()).sum();
        assert!(diff_macro > 1.0, "M1-M7 macros should audibly alter audio, diff={}", diff_macro);
        assert!(a.mode_energies().iter().any(|&e| e > 0.0), "Telemetry energies should be non-zero");

        // 4. MultiBypass modes work and alter signal
        let mut c = PercussionDesigner::new(PercDesignerPreset::Crash, 48_000.0, 55);
        let mut d = PercussionDesigner::new(PercDesignerPreset::Crash, 48_000.0, 55);
        c.params.random_velocity = 0.0;
        d.params.random_velocity = 0.0;
        d.params.multi_bypass = MultiBypass::ExciterModalOnly;
        c.note_on(60, 100);
        d.note_on(60, 100);
        let (mut lc, mut rc) = (vec![0.0_f32; 4096], vec![0.0_f32; 4096]);
        let (mut ld, mut rd) = (vec![0.0_f32; 4096], vec![0.0_f32; 4096]);
        c.render_stereo(&mut lc, &mut rc);
        d.render_stereo(&mut ld, &mut rd);
        let diff_bps: f32 = lc.iter().zip(ld.iter()).map(|(x, y)| (x - y).abs()).sum();
        assert!(diff_bps > 0.5, "MultiBypass should audibly change output, diff={}", diff_bps);

        // 5. Wear(0.0) bit-identity & Wear(0.7) audible difference
        let mut w0a = PercussionDesigner::new(PercDesignerPreset::Snare1, 48_000.0, 999);
        let mut w0b = PercussionDesigner::new(PercDesignerPreset::Snare1, 48_000.0, 999);
        let mut w7 = PercussionDesigner::new(PercDesignerPreset::Snare1, 48_000.0, 999);
        w0a.set_wear(Wear::default());
        w0b.set_wear(Wear::new(0.0, 42));
        w7.set_wear(Wear::new(0.7, 42));
        for s in [&mut w0a, &mut w0b, &mut w7] {
            s.params.random_velocity = 0.0;
            s.note_on(60, 100);
        }
        let (mut l0a, mut r0a) = (vec![0.0_f32; 4096], vec![0.0_f32; 4096]);
        let (mut l0b, mut r0b) = (vec![0.0_f32; 4096], vec![0.0_f32; 4096]);
        let (mut l7, mut r7) = (vec![0.0_f32; 4096], vec![0.0_f32; 4096]);
        w0a.render_stereo(&mut l0a, &mut r0a);
        w0b.render_stereo(&mut l0b, &mut r0b);
        w7.render_stereo(&mut l7, &mut r7);
        assert_eq!(l0a, l0b, "Wear(0.0) must be bit-identical");
        assert_eq!(r0a, r0b, "Wear(0.0) R must be bit-identical");
        let diff_w7: f32 = l0a.iter().zip(l7.iter()).map(|(x, y)| (x - y).abs()).sum();
        assert!(diff_w7 > 0.5, "Wear(0.7) must produce audible difference, diff={}", diff_w7);
    }

    #[test]
    fn flagship_8_acoustic_calibration_report() {
        let fs = 48_000.0;
        let flagships = [
            (PercDesignerPreset::Snare1, 60u8, 1.5, 3885.0, 683.0),
            (PercDesignerPreset::SnareBrush, 60u8, 2.5, 5890.0, 2713.0),
            (PercDesignerPreset::Kick808, 36u8, 1.5, 230.8, 705.0),
            (PercDesignerPreset::Conga1, 60u8, 1.8, 926.7, 886.0),
            (PercDesignerPreset::HiBongo, 60u8, 1.2, 1246.7, 418.0),
            (PercDesignerPreset::MidTabla, 60u8, 1.8, 579.7, 1059.0),
            (PercDesignerPreset::Crash, 60u8, 3.0, 7330.5, 3389.0),
            (PercDesignerPreset::Bell2, 60u8, 3.0, 800.6, 3624.0),
        ];
        for (preset, note, dur, ref_cen, ref_t60) in flagships {
            let (l, r) = render_hit(preset, fs, note, 100, dur);
            let pk_db = db(l.iter().chain(r.iter()).map(|x| x.abs()).fold(0.0_f32, f32::max));
            let cen = spectral_centroid_hz(&l, fs);
            let t60 = estimate_t60_ms(&l, fs);
            eprintln!(
                "CALIB {:14?} | pk={:6.2} dBFS | cen={:7.1} Hz (ref {:6.1}) | t60={:6.0} ms (ref {:6.0})",
                preset, pk_db, cen, ref_cen, t60, ref_t60
            );
            assert!(pk_db >= -14.5 && pk_db <= -5.5, "{:?} pk={:.2} dBFS", preset, pk_db);
        }
    }
}
