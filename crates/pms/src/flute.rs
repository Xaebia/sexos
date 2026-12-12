//! Physical-model flutes (concert, piccolo, alto, bass, VariFlute), 2x oversampled.
//!
//! Signal path, in the order the air travels:
//!   - breath pressure (expression, velocity, aftertouch) with a tongued pressure step
//!   - jet: transit delay + saturating, offset deflection nonlinearity (lip aperture/angle)
//!   - bore: waveguide with wall/radiation loss, quadratic vortex loss at the labium,
//!     open, stopped (panpipe) or conical (traverso) termination
//!   - jet turbulence: broadband air noise, radiated at the embouchure and partly fed to
//!     the bore, modulated pitch-synchronously by the jet deflection
//!   - onset: the jet's arrival rings the pipe directly (`kick`) while the noise is
//!     already there, so a note speaks in a few periods instead of growing from nothing
//!   - radiation filters, room (`StageAmbience`)
//! Calibration lives in `FluteAcoustics`; `set_control("cal<N>", x)` overrides slot N for fitting.

use crate::bowed_string::MicroTuningPreset;
use crate::dsp::{midi_to_hz, Biquad, DcBlocker, Decimator2x, DelayLine, OnePole, PinkNoise, Rng, TWO_PI};
use crate::instrument::{ControlGroup, ControlSpec, PmsInstrument};
use crate::reverb::StageAmbience;
use crate::wear::{Wear, WearDomain};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FluteKind {
    Concert,
    Piccolo,
    Alto,
    Bass,
    VariFlute,
}

#[derive(Clone, Copy, Debug)]
pub struct FluteAcoustics {
    pub note_min: f64,
    pub note_max: f64,
    pub break_note: f64,
    pub break_width: f64,
    pub rad_hp_hz: f64,
    pub bore_lp_base_hz: f64,
    pub bore_lp_reg_mult: f64,
    pub tone_lp_mult_lo: f64,
    pub tone_lp_mult_hi: f64,
    pub f1: (f64, f64, f64), // (hz, q, gain_db)
    pub f2: (f64, f64, f64),
    pub f3: (f64, f64, f64),
    pub refl_lo: f64,
    pub refl_hi: f64,
    pub drive_lo: f64,
    pub drive_hi: f64,
    pub asym_lo: f64,
    pub asym_hi: f64,
    pub emb_even_lo: f64,
    pub emb_even_hi: f64,
    pub expr_drive_span: f64,
    pub expr_asym_span: f64,
    pub expr_gain_exp: f64,
    pub jet_gain: f64,
    pub c_vortex: f64,
    pub breath_base: f64,
    pub growl_hz: f64,
    pub out_trim: f64,
    /// Onset: pipe ring from the arriving jet, delay before it speaks, pressure rise/fall (ms).
    pub kick: f64,
    pub speak_ms: f64,
    pub atk_ms: f64,
    pub rel_ms: f64,
    /// Jet turbulence: radiated air level and rolloff, bore-coloured part, pressure law,
    /// pitch-synchronous modulation, level fed back into the bore, register tilt (dB).
    pub air_gain: f64,
    pub air_fc: f64,
    pub res_gain: f64,
    pub noise_exp: f64,
    pub noise_sync: f64,
    pub inj: f64,
    pub air_reg_db: f64,
    /// Direct radiation of the jet flow, and growth of the even (octave) drive with pressure.
    pub jet_rad: f64,
    pub even_expr: f64,
    /// Residual tuning of the loop (cents): low/high register, and per unit of expression.
    pub tune_lo: f64,
    pub tune_hi: f64,
    pub tune_dyn_lo: f64,
    pub tune_dyn_hi: f64,
    /// Tone rolloff tracking of blowing pressure.
    pub tone_expr: f64,
    /// Harmonic richness of the onset burst.
    pub kick_bright: f64,
    /// Chiff: extra turbulence while the jet is still finding the edge, and how long (ms).
    pub chiff: f64,
    pub chiff_ms: f64,
    /// Extra pipe loss once the jet no longer feeds it (the passive pipe has a low Q).
    pub rel_damp: f64,
    /// Curvature of the residual tuning over the compass (cents).
    pub tune_curv: f64,
}

const BASE: FluteAcoustics = FluteAcoustics {
    note_min: 60.0, note_max: 91.0, break_note: 75.63, break_width: 2.50,
    rad_hp_hz: 462.3, bore_lp_base_hz: 9321.1, bore_lp_reg_mult: 1.248,
    tone_lp_mult_lo: 3.527, tone_lp_mult_hi: 1.143,
    f1: (278.2, 1.30, 12.34), f2: (1424.7, 0.50, 17.88), f3: (2725.7, 1.05, -5.33),
    refl_lo: 0.980, refl_hi: 0.961, drive_lo: 1.618, drive_hi: 0.807,
    asym_lo: 0.162, asym_hi: -0.044, emb_even_lo: 1.113, emb_even_hi: 0.753,
    expr_drive_span: 1.250, expr_asym_span: 1.788, expr_gain_exp: 0.400,
    jet_gain: 0.348, c_vortex: 0.015, breath_base: 0.199, growl_hz: 175.0, out_trim: 0.14,
    kick: 0.5, speak_ms: 22.0, atk_ms: 5.0, rel_ms: 30.0,
    air_gain: 0.02, air_fc: 4000.0, res_gain: 0.05, noise_exp: 1.0, noise_sync: 0.5, inj: 0.02, air_reg_db: 0.0,
    jet_rad: 0.0, even_expr: 0.0,
    tune_lo: 0.0, tune_hi: 0.0, tune_dyn_lo: 0.0, tune_dyn_hi: 0.0, tone_expr: 0.45, kick_bright: 0.3, chiff: 1.0, chiff_ms: 25.0, rel_damp: 0.05, tune_curv: 0.0,
};

impl FluteAcoustics {
    /// Calibration port: slot `i` of the model, for the fitting tools.
    fn slot(&mut self, i: usize) -> Option<&mut f64> {
        Some(match i {
            0 => &mut self.break_note, 1 => &mut self.break_width, 2 => &mut self.rad_hp_hz,
            3 => &mut self.bore_lp_base_hz, 4 => &mut self.bore_lp_reg_mult,
            5 => &mut self.tone_lp_mult_lo, 6 => &mut self.tone_lp_mult_hi,
            7 => &mut self.f1.0, 8 => &mut self.f1.1, 9 => &mut self.f1.2,
            10 => &mut self.f2.0, 11 => &mut self.f2.1, 12 => &mut self.f2.2,
            13 => &mut self.f3.0, 14 => &mut self.f3.1, 15 => &mut self.f3.2,
            16 => &mut self.refl_lo, 17 => &mut self.refl_hi, 18 => &mut self.drive_lo, 19 => &mut self.drive_hi,
            20 => &mut self.asym_lo, 21 => &mut self.asym_hi, 22 => &mut self.emb_even_lo, 23 => &mut self.emb_even_hi,
            24 => &mut self.expr_drive_span, 25 => &mut self.expr_asym_span, 26 => &mut self.expr_gain_exp,
            27 => &mut self.jet_gain, 28 => &mut self.c_vortex, 29 => &mut self.out_trim,
            30 => &mut self.kick, 31 => &mut self.speak_ms, 32 => &mut self.atk_ms, 33 => &mut self.rel_ms,
            34 => &mut self.air_gain, 35 => &mut self.air_fc, 36 => &mut self.res_gain, 37 => &mut self.noise_exp,
            38 => &mut self.noise_sync, 39 => &mut self.inj, 40 => &mut self.air_reg_db,
            41 => &mut self.jet_rad, 42 => &mut self.even_expr,
            43 => &mut self.tune_lo, 44 => &mut self.tune_hi, 45 => &mut self.tune_dyn_lo, 46 => &mut self.tune_dyn_hi,
            47 => &mut self.tone_expr, 48 => &mut self.kick_bright, 49 => &mut self.chiff, 50 => &mut self.chiff_ms, 51 => &mut self.rel_damp, 52 => &mut self.tune_curv,
            _ => return None,
        })
    }
}

impl FluteKind {
    pub fn from_name(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "piccolo" | "picc" => Self::Piccolo,
            "alto" | "alto_flute" => Self::Alto,
            "bass" | "bass_flute" => Self::Bass,
            "variflute" | "vari" => Self::VariFlute,
            _ => Self::Concert,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Concert => "flute",
            Self::Piccolo => "piccolo",
            Self::Alto => "alto_flute",
            Self::Bass => "bass_flute",
            Self::VariFlute => "variflute",
        }
    }

    pub fn spec(self) -> FluteAcoustics {
        match self {
            Self::Concert => FluteAcoustics {
                note_min: 60.0, note_max: 91.0, break_note: 75.63, break_width: 1.228, rad_hp_hz: 531.0,
                bore_lp_base_hz: 13151.130304187442, bore_lp_reg_mult: 2.305, tone_lp_mult_lo: 2.847,
                tone_lp_mult_hi: 1.287, f1: (260.7, 0.8214, 10.64), f2: (1420.0, 0.732, 17.88),
                f3: (2909.0, 1.063, -3.13), refl_lo: 0.9811, refl_hi: 0.9732, drive_lo: 3.0, drive_hi: 0.7636,
                asym_lo: 0.1587, asym_hi: -0.2036, emb_even_lo: 1.382, emb_even_hi: 0.6928,
                expr_drive_span: 1.045, expr_asym_span: 2.222, expr_gain_exp: 0.504, jet_gain: 0.3879,
                c_vortex: 0.01273, breath_base: 0.199, growl_hz: 175.0, out_trim: 0.02492, kick: 1.985,
                speak_ms: 9.805, atk_ms: 30.77, rel_ms: 5.279, air_gain: 0.06668, air_fc: 5285.0, res_gain: 0.119,
                noise_exp: 1.114, noise_sync: 0.5423, inj: 0.004, air_reg_db: -0.6065, jet_rad: -0.05171,
                even_expr: 0.6971, tune_lo: 2.911, tune_hi: -2.126, tune_dyn_lo: 0.0, tune_dyn_hi: 0.0,
                tone_expr: 0.4821, kick_bright: 1.173, chiff: 9.133, chiff_ms: 50.71, rel_damp: 0.02762,
                tune_curv: 1.678,
            },
            Self::Piccolo => FluteAcoustics {
                note_min: 74.0, note_max: 98.0, break_note: 78.08, break_width: 1.478, rad_hp_hz: 381.3,
                bore_lp_base_hz: 10471.830675637251, bore_lp_reg_mult: 0.6848, tone_lp_mult_lo: 2.468,
                tone_lp_mult_hi: 1.764, f1: (880.6, 2.5, -12.0), f2: (1718.0, 0.8422, 6.4),
                f3: (3595.0, 2.283, -10.66), refl_lo: 0.99, refl_hi: 0.9811, drive_lo: 1.59, drive_hi: 0.6943,
                asym_lo: 0.6876, asym_hi: -0.1415, emb_even_lo: 1.165, emb_even_hi: 0.533, expr_drive_span: 0.572,
                expr_asym_span: 1.495, expr_gain_exp: 0.1, jet_gain: 0.4971, c_vortex: 0.02166,
                breath_base: 0.193, growl_hz: 150.0, out_trim: 0.1024, kick: 4.797, speak_ms: 2.0, atk_ms: 28.81,
                rel_ms: 7.709, air_gain: 0.03911, air_fc: 6371.0, res_gain: 0.0, noise_exp: 1.322,
                noise_sync: 0.9, inj: 0.004, air_reg_db: 5.416, jet_rad: 0.3195, even_expr: -0.3298,
                tune_lo: -1.414, tune_hi: 0.6293, tune_dyn_lo: 0.0, tune_dyn_hi: -12.0, tone_expr: 0.367,
                kick_bright: 0.6952, chiff: 8.104, chiff_ms: 39.51, rel_damp: 0.0488, tune_curv: -7.656,
            },
            Self::Alto => FluteAcoustics {
                note_min: 55.0, note_max: 84.0, break_note: 76.8, break_width: 1.2, rad_hp_hz: 293.2,
                bore_lp_base_hz: 7468.0, bore_lp_reg_mult: 0.6934, tone_lp_mult_lo: 3.784, tone_lp_mult_hi: 1.909,
                f1: (641.6, 2.358, 12.0), f2: (1411.0, 0.9298, 12.0), f3: (1800.0, 2.5, -4.647), refl_lo: 0.9777,
                refl_hi: 0.982, drive_lo: 1.082, drive_hi: 0.9742, asym_lo: 0.6121, asym_hi: 0.4271,
                emb_even_lo: 1.084, emb_even_hi: 0.151, expr_drive_span: 0.6579, expr_asym_span: 1.355,
                expr_gain_exp: 0.4777, jet_gain: 0.5006, c_vortex: 0.02483, breath_base: 0.2, growl_hz: 160.0,
                out_trim: 0.0252, kick: 1.759, speak_ms: 10.03, atk_ms: 51.74, rel_ms: 14.21, air_gain: 0.1308,
                air_fc: 2337.0, res_gain: 0.0, noise_exp: 0.9667, noise_sync: 0.4393, inj: 0.004,
                air_reg_db: 2.852, jet_rad: 0.09946, even_expr: 0.924, tune_lo: 2.692, tune_hi: -5.506,
                tune_dyn_lo: 0.0, tune_dyn_hi: 0.0, tone_expr: 0.45, kick_bright: 0.8149, chiff: 9.137,
                chiff_ms: 51.83, rel_damp: 0.02677, tune_curv: 0.3835,
            },
            Self::Bass => FluteAcoustics {
                note_min: 48.0, note_max: 79.0, break_note: 60.64, break_width: 5.571, rad_hp_hz: 248.9,
                bore_lp_base_hz: 3151.0, bore_lp_reg_mult: 2.5, tone_lp_mult_lo: 3.036, tone_lp_mult_hi: 0.8232,
                f1: (422.3, 0.5, 2.312), f2: (800.0, 2.5, -9.975), f3: (1346.0, 0.5054, 8.429), refl_lo: 0.9467,
                refl_hi: 0.99, drive_lo: 1.869, drive_hi: 1.234, asym_lo: 0.8, asym_hi: 0.7974,
                emb_even_lo: 0.7452, emb_even_hi: 0.4094, expr_drive_span: 0.0, expr_asym_span: 3.0,
                expr_gain_exp: 0.1, jet_gain: 0.6351, c_vortex: 0.01102, breath_base: 0.155, growl_hz: 130.0,
                out_trim: 0.0704, kick: 1.335, speak_ms: 9.225, atk_ms: 47.82, rel_ms: 5.0, air_gain: 0.034,
                air_fc: 2980.0, res_gain: 0.8255, noise_exp: 1.387, noise_sync: 0.5734, inj: 0.004,
                air_reg_db: 1.687, jet_rad: 0.1357, even_expr: 3.0, tune_lo: 2.802, tune_hi: -2.789,
                tune_dyn_lo: 0.0, tune_dyn_hi: 0.0, tone_expr: 0.106, kick_bright: 1.271, chiff: 11.39,
                chiff_ms: 58.22, rel_damp: 0.0131, tune_curv: 1.04,
            },
            Self::VariFlute => FluteAcoustics {
                note_min: 60.0, note_max: 84.0, break_note: 72.3, break_width: 8.807, rad_hp_hz: 253.7,
                bore_lp_base_hz: 7115.0, bore_lp_reg_mult: 2.173, tone_lp_mult_lo: 3.094, tone_lp_mult_hi: 3.07,
                f1: (243.4, 1.794, -7.72), f2: (2042.0, 2.413, 1.857), f3: (3163.0, 1.28, -10.21),
                refl_lo: 0.9362, refl_hi: 0.9569, drive_lo: 0.7028, drive_hi: 0.926, asym_lo: 0.01706,
                asym_hi: -0.096, emb_even_lo: 0.5963, emb_even_hi: 0.1983, expr_drive_span: 1.045,
                expr_asym_span: 2.222, expr_gain_exp: 0.504, jet_gain: 0.2498, c_vortex: 0.06094,
                breath_base: 0.183, growl_hz: 170.0, out_trim: 0.2352, kick: 0.5685, speak_ms: 10.0,
                atk_ms: 15.64, rel_ms: 56.52, air_gain: 0.04013, air_fc: 2457.0, res_gain: 0.212,
                noise_exp: 1.114, noise_sync: 0.8132, inj: 0.004, air_reg_db: 4.746, jet_rad: -0.04235,
                even_expr: 0.6971, tune_lo: -1.853, tune_hi: 2.693, tune_dyn_lo: 0.0, tune_dyn_hi: 0.0,
                tone_expr: 0.4821, kick_bright: 1.192, chiff: 9.312, chiff_ms: 15.48, rel_damp: 0.04678,
                tune_curv: -3.368,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TubeType {
    /// Open-open cylindrical bore (concert flute, bansuri, shakuhachi)
    OpenCylinder,
    /// Closed-open cylindrical bore (panpipe / stopped pipe: odd harmonics)
    ClosedCylinder,
    /// Conical bore (baroque traverso / recorder / fife)
    Conical,
}

#[derive(Clone, Copy, Debug)]
pub struct FluteParams {
    pub kind: FluteKind,
    /// Breath pressure [0..1]
    pub expression: f64,
    /// Pitch following of blowing pressure [0..1] (0.5: about -6 cents at pp, scoop on the attack)
    pub dynamic_pitch: f64,
    /// How readily hard blowing flips to the upper register [0..1]
    pub overblow_sens: f64,
    /// Forced overblow to the octave [0..1] (CC26)
    pub overblow: f64,
    /// Speed of speech [0..1]
    pub reactivity: f64,
    pub vibrato_rate: f64,
    /// Vibrato depth in cents
    pub vibrato_depth: f64,
    /// Irregularity of vibrato and of the held pitch [0..1]
    pub vibrato_random: f64,
    /// Flutter tongue [0..1] (CC20) and its rate in Hz
    pub flutter_tongue: f64,
    pub flutter_rate: f64,
    /// Throat growl [0..1] (CC21) and its rate relative to the instrument's default
    pub growl: f64,
    pub growl_rate: f64,
    /// Sing-and-play: voiced hum modulating the jet [0..1]
    pub sing: f64,
    /// Bipolar formant shift [0..1] (CC22, neutral 0.5)
    pub formant: f64,
    /// Added breath noise [0..1] (CC23)
    pub breath_noise: f64,
    /// Air-to-tone balance [0..1], neutral 0.5
    pub air_tone: f64,
    /// High-frequency air hiss at the lip plate [0..1]
    pub breath_hiss: f64,
    /// Key / pad noise [0..1] (CC24)
    pub holes_noise: f64,
    /// Lip aperture: jet width, odd/even balance [0..1]
    pub aperture: f64,
    /// Jet angle against the edge [0..1], neutral 0.5
    pub jet_angle: f64,
    /// Lip coverage of the embouchure hole [0..1], neutral 0.5 (more: flatter, darker)
    pub lip_coverage: f64,
    /// Tongue hardness of the attack [0..1]
    pub tongue: f64,
    /// Jet whistle (air sweep through the tube) and whisper tones [0..1]
    pub jet_whistle: f64,
    pub whisper: f64,
    /// Half-holing: shades the note down by up to a semitone [0..1]
    pub half_hole: f64,
    pub tube_type: TubeType,
    pub pipe_diameter: f64,
    pub pipe_length: f64,
    pub material_absrb: f64,
    pub hi_eq_boost: f64,
    pub compression: f64,
    pub random_expression: f64,
    pub portamento_ms: f64,
    pub tuning_hz: f64,
    /// Live pitch bend in semitones
    pub pitch_bend: f64,
    pub micro_tuning_cents: [f64; 12],
    pub ambience: f64,
    pub room_size: f64,
    pub distance: f64,
    /// Player position across the stage [-1..1]
    pub mic_angle: f64,
    pub mic_spread: f64,
    pub volume: f64,
}

impl Default for FluteParams {
    fn default() -> Self {
        Self {
            kind: FluteKind::Concert,
            expression: 0.74,
            dynamic_pitch: 0.40,
            overblow_sens: 0.30,
            overblow: 0.0,
            reactivity: 0.50,
            vibrato_rate: 5.13,
            vibrato_depth: 0.0,
            vibrato_random: 0.50,
            flutter_tongue: 0.0,
            flutter_rate: 26.0,
            growl: 0.0,
            growl_rate: 1.0,
            sing: 0.0,
            formant: 0.50,
            breath_noise: 0.0,
            air_tone: 0.50,
            breath_hiss: 0.18,
            holes_noise: 0.0,
            aperture: 0.50,
            jet_angle: 0.50,
            lip_coverage: 0.50,
            tongue: 0.50,
            jet_whistle: 0.0,
            whisper: 0.0,
            half_hole: 0.0,
            tube_type: TubeType::OpenCylinder,
            pipe_diameter: 0.50,
            pipe_length: 0.50,
            material_absrb: 0.50,
            hi_eq_boost: 0.50,
            compression: 0.0,
            random_expression: 0.50,
            portamento_ms: 4.0,
            tuning_hz: 440.0,
            pitch_bend: 0.0,
            micro_tuning_cents: [0.0; 12],
            ambience: 0.55,
            room_size: 1.40,
            distance: 0.38,
            mic_angle: 0.0,
            mic_spread: 1.15,
            volume: 1.0,
        }
    }
}

#[inline]
fn dc_phase_delay(r: f64, fs: f64, f: f64) -> f64 {
    let w = TWO_PI * f / fs;
    if w < 1e-6 {
        return 0.0;
    }
    ((r * w.sin()).atan2(1.0 - r * w.cos()) - w.sin().atan2(1.0 - w.cos())) / w
}

/// What wear does to the note being fingered (all neutral when mint).
#[derive(Clone, Copy)]
struct WearFx {
    on: bool,
    cents: f64,
    refl: f64,
    noise: f64,
    jet: f64,
    kick: f64,
    slow: f64,
    key: f64,
    dull: f64,
    dent_db: f64,
    dent_hz: f64,
    wobble: f64,
}

const MINT: WearFx = WearFx {
    on: false, cents: 0.0, refl: 1.0, noise: 1.0, jet: 1.0, kick: 1.0, slow: 1.0, key: 0.0, dull: 1.0,
    dent_db: 0.0, dent_hz: 1000.0, wobble: 0.0,
};

fn wear_fx(w: &Wear, note: f64, reg_s: f64) -> WearFx {
    if w.is_mint() {
        return MINT;
    }
    let n = note.round().clamp(0.0, 127.0) as u32;
    let (tu, ex, lo, no, st) = (
        w.level(WearDomain::Tuning), w.level(WearDomain::Exciter), w.level(WearDomain::Loss),
        w.level(WearDomain::Noise), w.level(WearDomain::Structure),
    );
    // A pad that no longer seals: that fingering turns weak and breathy.
    let leak = w.fault(n, 2, WearDomain::Loss, 0.3);
    WearFx {
        on: true,
        // uneven tone holes (per note) + a shifted cork (octaves stretch with register)
        cents: tu * (9.0 * w.part_gauss(n, 1) + 28.0 * w.part(0, 7) * (reg_s - 0.3)),
        refl: 1.0 - 0.035 * lo - 0.07 * leak,
        noise: 1.0 + 1.0 * ex + 0.8 * lo + 3.0 * leak,
        jet: 1.0 - 0.22 * ex,
        kick: 1.0 - 0.55 * ex,
        slow: 1.0 + 1.6 * ex + 1.5 * leak,
        key: 0.9 * no,
        dull: 1.0 - 0.4 * st,
        dent_db: -10.0 * st,
        dent_hz: 700.0 * 4f64.powf(0.5 + 0.5 * w.part(1, 9)),
        wobble: ex,
    }
}

/// Everything the audio loop needs that only changes at control rate.
#[derive(Clone, Copy, Default)]
struct Coefs {
    cents: f64,
    tune_ratio: f64,
    oct: f64,
    comp: f64,
    lp_delay_fund: f64,
    jet_frac: f64,
    closed: bool,
    end_sign: f64,
    jet_fb: f64,
    drive: f64,
    asym: f64,
    asym_t: f64,
    refl: f64,
    jet_gain: f64,
    emb_k: f64,
    expr_amp: f64,
    jet_rad: f64,
    c_v: f64,
    lfo_amp: f64,
    g_air: f64,
    g_res: f64,
    g_inj: f64,
    g_hiss: f64,
    g_whistle: f64,
    sync: f64,
    growl_d: f64,
    growl_inc: f64,
    sing_d: f64,
    sing_inc: f64,
    out_trim: f64,
}

const CTL: u32 = 16;

pub struct FluteVoice {
    fs_os: f64,
    sp: FluteAcoustics,
    sp_kind: Option<FluteKind>,
    k: Coefs,
    wx: WearFx,
    wear: Wear,
    bore_delay: DelayLine,
    jet_delay: DelayLine,
    bore_lp: OnePole,
    bore_dc: DcBlocker,
    dc_r: f64,
    rad_hp: Biquad,
    f1: Biquad,
    f2: Biquad,
    f3: Biquad,
    tone_lp: Biquad,
    hi_shelf: Biquad,
    dent: Biquad,
    max_jet: usize,

    noise: PinkNoise,
    rng: Rng,
    breath_bp: Biquad,
    air_hp: Biquad,
    air_lp: OnePole,
    hiss_hp: Biquad,
    air_top: Biquad,
    hole_bp: Biquad,
    whistle_bp: Biquad,

    decimator: Decimator2x,
    ambience: StageAmbience,

    active: bool,
    releasing: bool,
    note: f64,
    target_note: f64,
    velocity: f64,
    rel_vel: f64,
    p_env: f64,
    atk_c: f64,
    rel_c: f64,
    hole_env: f64,
    chiff_env: f64,
    chiff_c: f64,
    legato_dip: f64,
    porta_c: f64,
    kick_wait: u32,
    kick_on: bool,
    kick_ph: f64,
    kick_inc: f64,
    kick_osc: f64,
    kick_amp: f64,
    tube: TubeType,
    xf: f64,

    vib_phase: f64,
    wander: f64,
    flutter_phase: f64,
    growl_phase: f64,
    sing_phase: f64,
    breath_wander: f64,
    expr_smooth: f64,
    cents_s: f64,
    bend_s: f64,
    vol_s: f64,
    room_s: f64,
    comp_env: f64,
    comp_s: f64,
    energy: f64,
    tail_left: u32,
    ctl: u32,
    pressure: f64,
    note_bend: f64,
    timbre: f64,
    stat: [f64; 5],
    last_f0_band: f64,
}

impl FluteVoice {
    pub fn new(fs_out: f64, seed: u64) -> Self {
        let fs_os = fs_out * 2.0;
        let max_len = (fs_os / 58.0) as usize + 32;
        let dc_r = (1.0 - TWO_PI * 10.0 / fs_os).clamp(0.95, 0.9999);
        Self {
            fs_os,
            sp: BASE,
            sp_kind: None,
            k: Coefs { tune_ratio: 1.0, oct: 1.0, jet_frac: 0.5, end_sign: 1.0, jet_fb: 0.72, c_v: 0.015, ..Coefs::default() },
            wx: MINT,
            wear: Wear::default(),
            bore_delay: DelayLine::new(max_len),
            jet_delay: DelayLine::new(max_len),
            bore_lp: OnePole::new(),
            bore_dc: DcBlocker::new(fs_os, 10.0),
            dc_r,
            rad_hp: Biquad::highpass(fs_os, 462.3, 0.707),
            f1: Biquad::bypass(),
            f2: Biquad::bypass(),
            f3: Biquad::bypass(),
            tone_lp: Biquad::lowpass(fs_os, 2200.0, 0.707),
            hi_shelf: Biquad::bypass(),
            dent: Biquad::bypass(),
            max_jet: max_len,
            noise: PinkNoise::new(seed),
            rng: Rng::new(seed ^ 0x51F1_77E5),
            breath_bp: Biquad::bandpass_peak(fs_os, 900.0, 1.3),
            air_hp: Biquad::highpass(fs_os, 280.0, 0.6),
            air_lp: OnePole::new(),
            hiss_hp: Biquad::highpass(fs_os, 4200.0, 0.707),
            air_top: Biquad::lowpass(fs_os, 9500.0, 0.9),
            hole_bp: Biquad::bandpass_peak(fs_os, 520.0, 3.0),
            whistle_bp: Biquad::bandpass_peak(fs_os, 2000.0, 14.0),
            decimator: Decimator2x::new(fs_os),
            ambience: {
                let mut a = StageAmbience::new(fs_out);
                a.update();
                a
            },
            active: false,
            releasing: false,
            note: 72.0,
            target_note: 72.0,
            velocity: 0.8,
            rel_vel: 0.5,
            p_env: 0.0,
            atk_c: 0.002,
            rel_c: 0.0003,
            hole_env: 0.0,
            chiff_env: 0.0,
            chiff_c: 0.999,
            legato_dip: 0.0,
            porta_c: 1.0,
            kick_wait: 0,
            kick_on: false,
            kick_ph: 0.0,
            kick_inc: 0.01,
            kick_osc: 0.0,
            kick_amp: 0.0,
            tube: TubeType::OpenCylinder,
            xf: 1.0,
            vib_phase: 0.0,
            wander: 0.3,
            flutter_phase: 0.0,
            growl_phase: 0.0,
            sing_phase: 0.0,
            breath_wander: 1.1,
            expr_smooth: 0.74,
            cents_s: 0.0,
            bend_s: 0.0,
            vol_s: 1.0,
            room_s: 1.4,
            comp_env: 0.0,
            comp_s: 0.0,
            energy: 0.0,
            tail_left: 0,
            ctl: 0,
            pressure: 0.0,
            note_bend: 0.0,
            timbre: 0.5,
            stat: [-1.0; 5],
            last_f0_band: -1.0,
        }
    }

    fn load_kind(&mut self, kind: FluteKind) {
        if self.sp_kind != Some(kind) {
            self.sp = kind.spec();
            self.sp_kind = Some(kind);
            self.stat = [-1.0; 5];
            self.last_f0_band = -1.0;
        }
    }

    fn reg_s(&self, note: f64) -> f64 {
        1.0 / (1.0 + (-(note - self.sp.break_note) / self.sp.break_width.max(1.2)).exp())
    }

    fn set_wear(&mut self, w: Wear) {
        self.wear = w;
        self.wx = wear_fx(&w, self.target_note, self.reg_s(self.target_note));
    }

    fn sounding(&self) -> bool {
        self.active || self.energy >= 1e-6
    }

    fn clear_loop(&mut self) {
        self.bore_delay.clear();
        self.jet_delay.clear();
        self.bore_lp.reset();
        self.bore_dc.reset();
    }

    /// The jet reaches the edge: after `wait` the pipe is rung at about its playing amplitude.
    fn arm_kick(&mut self, p: &FluteParams, scale: f64) {
        let v = self.velocity;
        let quick = (1.5 - p.reactivity.clamp(0.0, 1.0)) * (1.5 - 0.63 * v) * self.wx.slow;
        self.kick_wait = ((self.sp.speak_ms * 0.001 * quick * self.fs_os) as u32).max(1);
        self.kick_amp = self.sp.kick * scale * (0.3 + 1.4 * p.tongue.clamp(0.0, 1.0)) * (0.45 + 0.7 * v) * self.wx.kick;
        self.kick_inc = 1.0 / (self.sp.atk_ms.max(1.0) * 0.001 * quick * self.fs_os);
        self.atk_c = 1.0 - (-1.0 / (0.003 * quick * self.fs_os)).exp();
    }

    pub fn note_on(&mut self, note: f64, velocity: f64, p: &FluteParams) {
        self.load_kind(p.kind);
        if !self.sounding() {
            self.clear_loop();
            self.rad_hp.reset();
            self.tone_lp.reset();
            self.decimator.reset();
            self.p_env = 0.0;
            self.note = note;
            self.energy = 0.0;
            self.tube = p.tube_type;
            self.xf = 1.0;
        } else if (note - self.note).abs() > 0.01 {
            self.porta_c = 1.0 - (-1.0 / (0.004 * self.fs_os)).exp();
        }
        self.active = true;
        self.releasing = false;
        self.target_note = note;
        self.velocity = velocity.clamp(0.05, 1.0);
        self.wx = wear_fx(&self.wear, note, self.reg_s(note));
        self.hole_env = (p.holes_noise.clamp(0.0, 1.0) + self.wx.key).min(2.0);
        self.arm_kick(p, 1.0);
        self.chiff_env = self.sp.chiff * (0.3 + 1.4 * p.tongue.clamp(0.0, 1.0)) * (0.45 + 0.7 * self.velocity);
        self.chiff_c = (-1.0 / (self.sp.chiff_ms.max(1.0) * 0.001 * self.fs_os)).exp();
        self.ctl = 0;
    }

    pub fn glide_to(&mut self, note: f64, p: &FluteParams) {
        if self.active && !self.releasing {
            self.target_note = note;
            self.wx = wear_fx(&self.wear, note, self.reg_s(note));
            self.hole_env = (p.holes_noise.clamp(0.0, 1.0) + self.wx.key).min(2.0);
            // Fingers move, breath stays: a short dip while the new air column settles.
            self.legato_dip = 0.15;
            self.arm_kick(p, 0.5);
            self.kick_wait = ((0.004 * self.fs_os) as u32).max(1);
            self.porta_c = 1.0 - (-1.0 / ((p.portamento_ms.max(1.0) * 0.001) * self.fs_os)).exp();
        }
    }

    pub fn note_off(&mut self) {
        self.note_off_velocity(0.5);
    }

    pub fn note_off_velocity(&mut self, rel_vel: f64) {
        if self.active && !self.releasing {
            self.releasing = true;
            self.rel_vel = rel_vel.clamp(0.0, 1.0);
            let tau = self.sp.rel_ms.max(1.0) * 0.001 * (1.7 - 1.4 * self.rel_vel);
            self.rel_c = 1.0 - (-1.0 / (tau * self.fs_os)).exp();
            self.kick_wait = 0;
            self.hole_env = self.hole_env.max(0.6 * self.wx.key); // worn pads slap shut
        }
    }

    fn update_ctl(&mut self, p: &FluteParams, f0: f64) {
        self.load_kind(p.kind);
        let (sp, wx, e, fs) = (self.sp, self.wx, self.expr_smooth, self.fs_os);
        let dt = CTL as f64 / fs;
        let reg_norm = ((self.note - sp.note_min) / (sp.note_max - sp.note_min).max(12.0)).clamp(0.0, 1.0);
        let reg_s = self.reg_s(self.note);
        let (absrb, diam, cov) = (p.material_absrb.clamp(0.0, 1.0), p.pipe_diameter.clamp(0.0, 1.0), p.lip_coverage.clamp(0.0, 1.0));
        let (hh, whisper, fl) = (p.half_hole.clamp(0.0, 1.0), p.whisper.clamp(0.0, 1.0), p.flutter_tongue.clamp(0.0, 1.0));

        // Radiation / formant filters: only when something moved.
        let fshift = (p.formant + (self.timbre - 0.5) * 0.5).clamp(0.0, 1.0);
        let stat = [fshift, p.pipe_length, p.hi_eq_boost, wx.dent_db, wx.dent_hz];
        if stat != self.stat {
            self.stat = stat;
            // a longer pipe carries its resonances lower
            let fscale = 2.0_f64.powf((fshift - 0.5) * 0.65 + (0.5 - p.pipe_length.clamp(0.0, 1.0)) * 0.8);
            self.rad_hp.set_coeffs_from(Biquad::highpass(fs, sp.rad_hp_hz, 0.707));
            for (bq, f) in [(&mut self.f1, sp.f1), (&mut self.f2, sp.f2), (&mut self.f3, sp.f3)] {
                bq.set_coeffs_from(Biquad::peaking(fs, (f.0 * fscale).clamp(60.0, fs * 0.42), f.1, f.2));
            }
            let len_scale = 1.32 - 0.64 * p.pipe_length.clamp(0.0, 1.0);
            let hi_db = (p.hi_eq_boost.clamp(0.0, 1.0) - 0.5) * 10.0;
            self.hi_shelf.set_coeffs_from(Biquad::high_shelf(fs, 3200.0 * len_scale, 0.7, hi_db));
            if wx.on {
                self.dent.set_coeffs_from(Biquad::peaking(fs, wx.dent_hz, 3.0, wx.dent_db));
            }
        }

        // Slow modulators.
        let rr = p.vibrato_rate.max(0.1);
        self.wander += TWO_PI * 0.119 * rr * dt;
        let rand_w = p.vibrato_random.clamp(0.0, 1.0);
        let vib_rate = rr * (1.0 + 0.08 * rand_w * self.wander.sin());
        let vib_depth = p.vibrato_depth * (1.0 + 0.15 * rand_w * (self.wander * 0.7).cos());
        self.vib_phase += TWO_PI * vib_rate * dt;
        if self.vib_phase >= TWO_PI {
            self.vib_phase -= TWO_PI;
        }
        let vs = self.vib_phase.sin();
        let drift = rand_w * (1.2 * (self.wander * 1.31).sin() + 0.8 * (self.wander * 2.93 + 1.0).sin());
        self.flutter_phase += TWO_PI * p.flutter_rate.clamp(8.0, 60.0) * dt;
        if self.flutter_phase >= TWO_PI {
            self.flutter_phase -= TWO_PI;
        }
        let fpulse = 0.5 - 0.5 * self.flutter_phase.sin();
        self.breath_wander += TWO_PI * 0.22 * rr * dt;
        let bw = self.breath_wander;
        let rand_expr = 1.0 + (0.040 * p.random_expression.clamp(0.0, 1.0) + 0.10 * wx.wobble) * (bw.sin() + 0.5 * (bw * 1.73).cos());
        let vib_amp = 1.0 + 0.08 * (p.vibrato_depth / 20.0).min(1.5) * vs;
        let air = p.air_tone.clamp(0.0, 1.0);
        let support = (0.58 + 0.42 * e) * (1.0 - 0.7 * whisper) * (1.0 - 0.6 * (air - 0.5).max(0.0));
        self.k.lfo_amp = support * (1.0 - fl * 0.5 * fpulse) * vib_amp * rand_expr;

        // Pitch: pressure pulls it (flat when soft and while the breath rises), lips and half-holes shade it.
        let pc = (self.note.round() as i32).rem_euclid(12) as usize;
        let dyn_cents = (e * self.p_env - 0.75) * 20.0 * p.dynamic_pitch.clamp(0.0, 1.0);
        let jet_ang = p.jet_angle.clamp(0.0, 1.0) - 0.5;
        let x = (self.note - sp.note_min) / (sp.note_max - sp.note_min).max(12.0);
        let tune_c = sp.tune_lo + (sp.tune_hi - sp.tune_lo) * x + sp.tune_curv * x * x
            + (e - 0.75) * (sp.tune_dyn_lo + (sp.tune_dyn_hi - sp.tune_dyn_lo) * reg_norm);
        self.k.cents = p.micro_tuning_cents[pc] + dyn_cents + vib_depth * self.p_env * vs + drift + wx.cents
            - 60.0 * (cov - 0.5) - 100.0 * hh - 16.0 * jet_ang + tune_c;
        self.k.tune_ratio = (p.tuning_hz / 440.0).clamp(0.85, 1.15);

        // Register: hard blowing, or the overblow control, flips the pipe to its octave.
        let thr = 1.25 - 0.65 * p.overblow_sens.clamp(0.0, 1.0);
        let push = ((e - thr) / 0.10).clamp(0.0, 1.0);
        let ob = ((p.overblow.clamp(0.0, 1.0).max(push) - 0.20) / 0.68).clamp(0.0, 1.0); // flips near CC 69, as SWAM does
        // (a stopped pipe has no octave: it jumps a twelfth)
        let stopped = self.tube == TubeType::ClosedCylinder;
        self.k.oct = if ob <= 0.5 { 1.0 } else if stopped { 3.0 } else { 2.0 };
        let f_eff = f0 * self.k.oct;

        // Bore loss filter and its compensation.
        let mat_scale = (1.18 - 0.36 * absrb) * (1.12 - 0.24 * diam) * wx.dull * (1.15 - 0.30 * cov);
        let bore_fc = (sp.bore_lp_base_hz * (1.0 + (sp.bore_lp_reg_mult - 1.0) * reg_norm) * mat_scale)
            .clamp(1200.0, 18_000.0)
            .max(1.6 * f_eff);
        self.bore_lp.set_cutoff(fs, bore_fc);
        let a = (-TWO_PI * bore_fc.min(fs * 0.48) / fs).exp();
        let w = TWO_PI * f_eff / fs;
        let g_lp = (1.0 - a) / (1.0 - 2.0 * a * w.cos() + a * a).sqrt();
        self.k.comp = self.bore_lp.phase_delay(fs, f_eff) + 0.45 * dc_phase_delay(self.dc_r, fs, f_eff) - 0.12;
        self.k.lp_delay_fund = self.bore_lp.phase_delay(fs, f0);
        self.k.jet_frac = (0.500 - 0.250 * ob) / (1.0 + 2.0 * whisper) * (1.0 + 0.12 * jet_ang);
        self.k.closed = stopped;
        self.k.end_sign = if stopped { -1.0 } else { 1.0 };
        // the stopped end inverts the returning wave, so the jet must push on the other half-cycle
        self.k.jet_fb = if stopped { -0.72 } else { 0.72 };

        // Jet nonlinearity.
        let ed = e - 0.65;
        let tube_k = match self.tube {
            TubeType::Conical => 1.35,
            TubeType::ClosedCylinder => 0.12,
            TubeType::OpenCylinder => 1.0,
        };
        let ap = (p.aperture + (self.timbre - 0.5) * 0.6).clamp(0.0, 1.0);
        let asym = ((ap - 0.5) * 0.65 + jet_ang * 0.8 + sp.asym_lo + (sp.asym_hi - sp.asym_lo) * reg_s
            + sp.expr_asym_span * ed * 0.35) * tube_k;
        let drive = (sp.drive_lo + (sp.drive_hi - sp.drive_lo) * reg_s + sp.expr_drive_span * ed).clamp(0.20, 3.20);
        let asym_t = (drive * asym).tanh();
        let refl = ((sp.refl_lo + (sp.refl_hi - sp.refl_lo) * reg_s - 0.020 * (absrb - 0.5)) * wx.refl * (1.0 - 0.06 * hh))
            .clamp(0.80, 0.992);
        // The player keeps the note alive: never let the small-signal loop gain sink below speaking.
        let mut jet_gain = sp.jet_gain * wx.jet / g_lp.max(0.25);
        let ss = support * drive * (1.0 - asym_t * asym_t) * 0.72 * jet_gain * g_lp;
        let need = 1.12 - g_lp * refl;
        if ss < need {
            jet_gain *= need / ss.max(1e-6);
        }
        self.k.drive = drive;
        self.k.asym = asym;
        self.k.asym_t = asym_t;
        self.k.refl = refl;
        self.k.jet_gain = jet_gain;
        self.k.emb_k = (sp.emb_even_lo + (sp.emb_even_hi - sp.emb_even_lo) * reg_s) * (sp.even_expr * ed).exp() * tube_k * (0.4 + 1.2 * ap);
        // A lip bend drags the jet off the pipe's resonance: the tone thins, more so downwards.
        let lip = self.bend_s - self.note_bend;
        let bend_db = (4.0 * lip.max(0.0) + 5.5 * (-lip).max(0.0)).min(24.0);
        self.k.expr_amp = e.max(0.02).powf(sp.expr_gain_exp) * 10f64.powf(-bend_db / 20.0);
        self.k.jet_rad = sp.jet_rad;
        self.k.c_v = sp.c_vortex.max(1e-4);
        self.k.out_trim = sp.out_trim;

        // Turbulence: grows with pressure; flutter chops it, worn lip plates and leaks add to it.
        let nlev = e.max(0.02).powf(sp.noise_exp)
            * (1.0 + 1.5 * p.breath_noise.clamp(0.0, 1.0))
            * 4f64.powf(2.0 * (air - 0.5))
            * wx.noise
            * (1.0 + 2.5 * fl * fpulse)
            * 10f64.powf(sp.air_reg_db * (reg_norm - 0.5) / 20.0)
            * (1.3 - 0.6 * cov);
        self.k.g_air = sp.air_gain * nlev;
        self.k.g_res = sp.res_gain * nlev;
        self.k.g_inj = sp.inj * nlev;
        self.k.g_hiss = sp.air_gain * nlev * 2.0 * p.breath_hiss.clamp(0.0, 1.0);
        self.k.g_whistle = 0.5 * p.jet_whistle.clamp(0.0, 1.0) * e;
        self.k.sync = sp.noise_sync;
        self.air_lp.set_cutoff(fs, sp.air_fc * (1.3 - 0.6 * cov));
        if self.k.g_whistle > 0.0 {
            self.whistle_bp.set_coeffs_from(Biquad::bandpass_peak(fs, (f0 * (2.0 + 4.0 * e)).min(9000.0), 14.0));
        }
        self.k.growl_d = 0.38 * p.growl.clamp(0.0, 1.0);
        self.k.growl_inc = TWO_PI * sp.growl_hz * p.growl_rate.clamp(0.3, 3.0) / fs;
        self.k.sing_d = p.sing.clamp(0.0, 1.0);
        let mut fv = f0;
        while fv > 330.0 {
            fv *= 0.5;
        }
        self.k.sing_inc = TWO_PI * fv / fs;

        if (f0 - self.last_f0_band).abs() > 0.004 * f0 {
            self.last_f0_band = f0;
            let reg_q = ((f0 - 260.0) / 700.0).clamp(0.0, 1.0);
            let bp_fc = (f0 * (1.40 - 0.25 * reg_q)).clamp(120.0, 5200.0);
            self.breath_bp.set_coeffs_from(Biquad::bandpass_peak(fs, bp_fc, 1.3 + 2.3 * reg_q));
            self.hole_bp.set_coeffs_from(Biquad::bandpass_peak(fs, (950.0 + 650.0 * reg_q).clamp(900.0, 1800.0), 2.5));
        }
        let tone_mult = sp.tone_lp_mult_lo + (sp.tone_lp_mult_hi - sp.tone_lp_mult_lo) * (0.45 * reg_norm + 0.55 * reg_s);
        let tone_fc = (f0 * tone_mult * (1.0 + sp.tone_expr * (e - 0.711)).max(0.3) * (1.2 - 0.4 * cov) * (1.15 - 0.3 * diam)).clamp(300.0, 16_000.0);
        self.tone_lp.set_coeffs_from(Biquad::lowpass(fs, tone_fc, 0.80));
    }

    #[inline]
    pub fn process_stereo(&mut self, p: &FluteParams) -> (f32, f32) {
        let mut mono = 0.0;
        if self.sounding() {
            let s0 = self.tick_os(p);
            let s1 = self.tick_os(p);
            self.vol_s += 0.002 * (p.volume - self.vol_s);
            mono = self.decimator.decimate(s0, s1) * self.vol_s;
            // Smooth RMS compressor
            self.comp_s += 0.0005 * (p.compression.clamp(0.0, 1.0) - self.comp_s);
            let comp = self.comp_s;
            if comp > 1e-4 {
                self.comp_env = self.comp_env * 0.996 + mono.abs() * 0.004;
                let thresh = 0.02;
                let makeup = 1.0 + 1.2 * comp;
                if self.comp_env > thresh {
                    let ratio = 1.0 + 3.0 * comp;
                    mono *= (thresh / self.comp_env).powf(1.0 - 1.0 / ratio) * makeup;
                } else {
                    mono *= makeup;
                }
            }
            self.tail_left = (self.fs_os * 2.5) as u32; // 5 s of room after the last breath
        } else if self.tail_left == 0 {
            return (0.0, 0.0);
        } else {
            self.tail_left -= 1;
        }

        self.room_s += 0.0005 * (p.room_size - self.room_s);
        // a wider pair stands further off the axis and hears a little more room
        self.ambience.amount = (p.ambience * (1.0 + 0.25 * (p.mic_spread - 1.15))).clamp(0.0, 1.0);
        self.ambience.room_size = self.room_s;
        self.ambience.mic_spread = p.mic_spread;
        self.ambience.source_distance = p.distance;
        self.ambience.source_angle = p.mic_angle;
        let (al, ar) = self.ambience.process_stereo(mono, mono);
        (soft_limit(al as f32), soft_limit(ar as f32))
    }

    #[inline]
    fn tick_os(&mut self, p: &FluteParams) -> f64 {
        // Breath pressure, key click and legato dip envelopes.
        let tgt = if self.releasing || !self.active { 0.0 } else { 1.0 };
        let c = if tgt > self.p_env { self.atk_c } else { self.rel_c };
        self.p_env += c * (tgt - self.p_env);
        self.hole_env *= 0.9993;
        self.chiff_env *= self.chiff_c;
        self.legato_dip *= 0.99958;
        self.expr_smooth += 0.0018 * ((p.expression + 0.5 * self.pressure).clamp(0.0, 1.0) - self.expr_smooth);

        // Pitch.
        self.note += self.porta_c * (self.target_note - self.note);
        self.cents_s += 0.02 * (self.k.cents - self.cents_s);
        self.bend_s += 0.004 * (p.pitch_bend + self.note_bend - self.bend_s);
        let f0 = (midi_to_hz(self.note + self.bend_s + self.cents_s * 0.01) * self.k.tune_ratio).clamp(62.0, 5000.0);
        if self.ctl == 0 {
            self.update_ctl(p, f0);
            self.ctl = CTL;
        }
        self.ctl -= 1;

        // Changing the bore type re-voices the pipe: fade, swap, speak again.
        if self.tube != p.tube_type {
            self.xf -= 1.0 / (0.006 * self.fs_os);
            if self.xf <= 0.0 {
                self.xf = 0.0;
                self.tube = p.tube_type;
                self.clear_loop();
                self.arm_kick(p, 0.6);
                self.kick_wait = 1;
                self.ctl = 0;
            }
        } else if self.xf < 1.0 {
            self.xf = (self.xf + 1.0 / (0.012 * self.fs_os)).min(1.0);
        }

        let f_eff = f0 * self.k.oct;
        let bore_len = ((if self.k.closed { 0.5 } else { 1.0 }) * self.fs_os / f_eff - self.k.comp).max(4.0);
        let jet_len = ((self.fs_os / f0 - self.k.lp_delay_fund).max(4.0) * self.k.jet_frac).clamp(2.0, (self.max_jet - 8) as f64);

        let bore_ret = self.bore_dc.process(self.bore_lp.process(self.bore_delay.read_cubic(bore_len)));

        // Throat (growl) and voice (sing-and-play) modulate the supply pressure.
        let mut throat = 1.0;
        let mut hum = 0.0;
        if self.k.growl_d > 0.0 {
            self.growl_phase += self.k.growl_inc;
            if self.growl_phase >= TWO_PI {
                self.growl_phase -= TWO_PI;
            }
            throat += self.k.growl_d * (self.growl_phase.sin() + 0.35 * (2.0 * self.growl_phase).sin());
        }
        if self.k.sing_d > 0.0 {
            self.sing_phase += self.k.sing_inc;
            if self.sing_phase >= TWO_PI {
                self.sing_phase -= TWO_PI;
            }
            let v = self.sing_phase.sin() + 0.4 * (2.0 * self.sing_phase).sin();
            throat += 0.45 * self.k.sing_d * v;
            hum = 0.05 * self.k.sing_d * v * self.p_env;
        }
        let osc_p = self.k.lfo_amp * self.p_env * (1.0 - self.legato_dip) * throat;

        let n_w = self.rng.next_bipolar();
        let res_n = self.breath_bp.process(self.noise.next());
        let n_env = self.p_env * throat * (1.0 + self.chiff_env);

        let jet_in = res_n * self.k.g_inj * n_env - bore_ret * self.k.jet_fb;
        self.jet_delay.write(jet_in);
        let jet_out = self.jet_delay.read_cubic(jet_len);
        let t1 = (self.k.drive * (jet_out + self.k.asym)).tanh();
        let jet_nl = osc_p * (t1 - self.k.asym_t);

        let mut kick = 0.0;
        if self.kick_wait > 0 {
            self.kick_wait -= 1;
            if self.kick_wait == 0 {
                self.kick_on = true;
                self.kick_ph = 0.0;
                self.kick_osc = 0.0;
            }
        }
        if self.kick_on {
            // The establishing jet drives the pipe at its own frequency for a few ms: a smooth
            // swell into the note (no thump), sized per period so every pitch speaks alike.
            let w = TWO_PI * f_eff / self.fs_os;
            self.kick_osc += w;
            if self.kick_osc >= TWO_PI {
                self.kick_osc -= TWO_PI;
            }
            // Low pipes grow slowly per period and lean on it; high ones speak by themselves.
            let low = (400.0 / f_eff) * (400.0 / f_eff);
            // the edge tone of the arriving jet is rich: the attack starts bright, then settles
            let (o, b) = (self.kick_osc, self.sp.kick_bright);
            let burst = o.sin() + b * ((2.0 * o).sin() + 0.7 * (3.0 * o).sin() + 0.5 * (4.0 * o).sin());
            kick = self.kick_amp * low * self.k.lfo_amp * self.kick_inc / w * 12.0 * (1.0 - (TWO_PI * self.kick_ph).cos()) * burst;
            self.kick_ph += self.kick_inc;
            self.kick_on = self.kick_ph < 1.0;
        }

        // Quadratic vortex-shedding loss at the labium, solved in closed form.
        let passive = 1.0 - self.sp.rel_damp * (1.0 - self.p_env);
        let f_rhs = bore_ret * (self.k.end_sign * self.k.refl * passive) + jet_nl * self.k.jet_gain + kick;
        let c_v = self.k.c_v;
        let u_vort = f_rhs.signum() * (-1.0 + (1.0 + 4.0 * c_v * f_rhs.abs()).sqrt()) / (2.0 * c_v);
        self.bore_delay.write(u_vort.clamp(-4.0, 4.0));

        // Radiation: pipe wave + octave-rich embouchure flow, then the air itself.
        let emb_even = jet_out * jet_out * self.k.emb_k * osc_p;
        let tone = self.tone_lp.process(bore_ret * 0.52 + emb_even * 0.50 + jet_nl * self.k.jet_rad) * self.k.expr_amp;
        let air = self.air_lp.process(self.air_hp.process(n_w));
        let hiss = self.air_top.process(air * self.k.g_air * (1.0 + self.k.sync * t1) + self.hiss_hp.process(n_w) * self.k.g_hiss);
        let mut breath = (hiss + res_n * self.k.g_res) * n_env;
        if self.k.g_whistle > 0.0 {
            breath += self.whistle_bp.process(n_w) * self.k.g_whistle * n_env;
        }
        let click = self.hole_bp.process(n_w) * self.hole_env * 2.5;

        let raw = self.rad_hp.process((tone + breath + click + hum) * self.k.out_trim);
        let mut radiated = self.hi_shelf.process(self.f3.process(self.f2.process(self.f1.process(raw))));
        if self.wx.on {
            radiated = self.dent.process(radiated);
        }
        radiated *= self.xf;

        self.energy = self.energy * 0.9994 + radiated.abs() * 0.0006;
        if self.releasing && self.p_env < 1e-4 && self.energy < 1e-5 {
            self.active = false;
        }
        radiated
    }
}

/// Monophonic MIDI flute: legato fingering, sustain pedal, SWAM-compatible CC map.
pub struct FluteSynth {
    voice: FluteVoice,
    pub params: FluteParams,
    /// Upward bend range in semitones; downward is `bend_down_range`. A lip bend goes
    /// further down than up, so the native ranges are asymmetric (measured on the references).
    pub pitch_bend_range: f64,
    pub bend_down_range: f64,
    bend_norm: f64,
    held_notes: Vec<u8>,
    sustained_notes: Vec<u8>,
    sustain_down: bool,
    wear: Wear,
}

const MAX_HELD: usize = 16;

fn push_note(v: &mut Vec<u8>, note: u8) {
    v.retain(|&n| n != note);
    if v.len() >= MAX_HELD {
        v.remove(0); // never grows: no allocation on the audio thread
    }
    v.push(note);
}

impl FluteSynth {
    pub fn new(sample_rate: f64, seed: u64) -> Self {
        Self::with_kind(FluteKind::Concert, sample_rate, seed)
    }

    pub fn with_kind(kind: FluteKind, sample_rate: f64, seed: u64) -> Self {
        let params = FluteParams { kind, ..FluteParams::default() };
        let (up, down) = match kind {
            FluteKind::Piccolo => (1.3, 1.3),
            FluteKind::VariFlute => (0.68, 0.68),
            _ => (2.0, 3.0),
        };
        let mut voice = FluteVoice::new(sample_rate, seed);
        voice.load_kind(kind);
        Self {
            voice,
            params,
            pitch_bend_range: up,
            bend_down_range: down,
            bend_norm: 0.0,
            held_notes: Vec::with_capacity(MAX_HELD),
            sustained_notes: Vec::with_capacity(MAX_HELD),
            sustain_down: false,
            wear: Wear::default(),
        }
    }

    pub fn set_micro_tuning(&mut self, preset: MicroTuningPreset) {
        self.params.micro_tuning_cents = preset.cents();
    }

    fn legato_to(&mut self, note: u8, vel: f64) {
        // Keys snap; only a soft, slow finger slides (half-hole portamento).
        let mut q = self.params;
        q.portamento_ms += (0.35 - vel).max(0.0) * 140.0;
        self.voice.glide_to(note as f64, &q);
    }

    pub fn note_on(&mut self, note: u8, velocity: u8) {
        if velocity == 0 {
            self.note_off(note);
            return;
        }
        let vel = (velocity as f64 / 127.0).clamp(0.05, 1.0);
        let was_sounding = !self.held_notes.is_empty() || !self.sustained_notes.is_empty();
        self.sustained_notes.retain(|&n| n != note);
        push_note(&mut self.held_notes, note);
        if was_sounding {
            self.legato_to(note, vel);
        } else {
            self.voice.note_on(note as f64, vel, &self.params);
        }
    }

    pub fn note_off(&mut self, note: u8) {
        self.release(note, 64);
    }

    fn release(&mut self, note: u8, velocity: u8) {
        let was_top = self.held_notes.last() == Some(&note);
        self.held_notes.retain(|&n| n != note);
        if self.sustain_down {
            push_note(&mut self.sustained_notes, note);
            return;
        }
        if let Some(&last) = self.held_notes.last().or_else(|| self.sustained_notes.last()) {
            if was_top {
                self.legato_to(last, 0.5);
            }
        } else {
            self.voice.note_off_velocity(velocity as f64 / 127.0);
        }
    }

    pub fn control_change(&mut self, cc: u8, value: u8) {
        let norm = (value as f64 / 127.0).clamp(0.0, 1.0);
        match cc {
            64 => {
                let down = value >= 64;
                if self.sustain_down && !down {
                    self.sustain_down = false;
                    self.sustained_notes.clear();
                    if self.held_notes.is_empty() {
                        self.voice.note_off();
                    }
                } else {
                    self.sustain_down = down;
                }
            }
            120 | 123 => self.panic(),
            _ => {
                if let Some(c) = CONTROLS.iter().find(|c| c.cc == Some(cc)) {
                    self.set_control(c.id, norm);
                }
            }
        }
    }

    pub fn pitch_bend(&mut self, value_14bit: u16) {
        self.bend_norm = ((value_14bit.min(16383) as f64) - 8192.0) / 8192.0;
        self.apply_bend();
    }

    fn apply_bend(&mut self) {
        let range = if self.bend_norm >= 0.0 { self.pitch_bend_range } else { self.bend_down_range };
        self.params.pitch_bend = self.bend_norm * range;
    }

    pub fn panic(&mut self) {
        self.held_notes.clear();
        self.sustained_notes.clear();
        self.sustain_down = false;
        self.voice.note_off();
    }

    pub fn render_stereo(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        let len = out_l.len().min(out_r.len());
        for i in 0..len {
            let (l, r) = self.voice.process_stereo(&self.params);
            out_l[i] += l;
            out_r[i] += r;
        }
    }
}

#[inline]
fn soft_limit(x: f32) -> f32 {
    let ax = x.abs();
    if ax <= 0.85 {
        x
    } else {
        x.signum() * (0.85 + 0.14 * ((ax - 0.85) / 0.14).tanh())
    }
}

// ---------------------------------------------------------------------------
// Suite interface
// ---------------------------------------------------------------------------

macro_rules! controls {
    ($( $id:literal, $name:literal, $grp:ident, $cc:expr, $bip:literal, $field:ident, $lo:expr, $hi:expr; )*) => {
        /// CC20-24 and 26 follow SWAM; CC25 and 27-30 do nothing there and stay unassigned here.
        pub static CONTROLS: &[ControlSpec] = &[
            $( ControlSpec { id: $id, name: $name, group: ControlGroup::$grp, cc: $cc, bipolar: $bip }, )*
        ];
        fn ctl_get(p: &FluteParams, id: &str) -> Option<f64> {
            match id {
                $( $id => Some(((p.$field - $lo) / ($hi - $lo)).clamp(0.0, 1.0)), )*
                _ => None,
            }
        }
        fn ctl_set(p: &mut FluteParams, id: &str, v: f64) -> bool {
            match id {
                $( $id => p.$field = $lo + ($hi - $lo) * v.clamp(0.0, 1.0), )*
                _ => return false,
            }
            true
        }
    };
}

controls! {
    "expression", "Breath pressure", Performance, Some(11), false, expression, 0.0, 1.0;
    "volume", "Volume", Performance, Some(7), false, volume, 0.05, 1.2;
    "vibrato_depth", "Vibrato depth", Performance, Some(1), false, vibrato_depth, 0.0, 29.2;
    "vibrato_rate", "Vibrato rate", Performance, Some(76), false, vibrato_rate, 3.0, 8.0;
    "vibrato_random", "Vibrato / pitch irregularity", Performance, Some(77), false, vibrato_random, 0.0, 1.0;
    "dynamic_pitch", "Pitch follows breath", Tuning, None, false, dynamic_pitch, 0.0, 1.0;
    "portamento", "Finger slide time", Performance, Some(5), false, portamento_ms, 1.0, 150.0;
    "random_expression", "Breath unsteadiness", Performance, None, false, random_expression, 0.0, 1.0;
    "compression", "Dynamics compression", Performance, None, false, compression, 0.0, 1.0;
    "breath_noise", "Breath noise", Excitation, Some(23), false, breath_noise, 0.0, 1.0;
    "air_tone", "Air / tone ratio", Excitation, Some(12), true, air_tone, 0.0, 1.0;
    "breath_hiss", "Lip-plate hiss", Excitation, None, false, breath_hiss, 0.0, 1.0;
    "jet_angle", "Jet angle", Excitation, Some(13), true, jet_angle, 0.0, 1.0;
    "aperture", "Embouchure aperture", Excitation, Some(14), true, aperture, 0.0, 1.0;
    "lip_coverage", "Lip coverage", Excitation, Some(15), true, lip_coverage, 0.0, 1.0;
    "overblow", "Overblow / harmonics", Excitation, Some(26), false, overblow, 0.0, 1.0;
    "overblow_sens", "Overblow sensitivity", Excitation, None, false, overblow_sens, 0.0, 1.0;
    "flutter", "Flutter tongue", Excitation, Some(20), false, flutter_tongue, 0.0, 1.0;
    "flutter_rate", "Flutter rate", Excitation, Some(16), false, flutter_rate, 14.0, 40.0;
    "growl", "Growl", Excitation, Some(21), false, growl, 0.0, 1.0;
    "growl_rate", "Growl rate", Excitation, Some(17), false, growl_rate, 0.5, 2.0;
    "sing", "Sing and play", Excitation, Some(18), false, sing, 0.0, 1.0;
    "tongue", "Tongue hardness", Excitation, Some(73), false, tongue, 0.0, 1.0;
    "reactivity", "Speed of speech", Excitation, None, false, reactivity, 0.0, 1.0;
    "jet_whistle", "Jet whistle", Excitation, Some(19), false, jet_whistle, 0.0, 1.0;
    "whisper", "Whisper tones", Excitation, Some(85), false, whisper, 0.0, 1.0;
    "formant", "Formant", Resonator, Some(22), true, formant, 0.0, 1.0;
    "bore_type", "Bore: open / panpipe / traverso", Resonator, Some(86), false, pipe_diameter, 0.0, 1.0;
    "bore_diameter", "Bore diameter", Resonator, Some(87), false, pipe_diameter, 0.0, 1.0;
    "bore_length", "Bore length", Resonator, Some(88), false, pipe_length, 0.0, 1.0;
    "material", "Wall material", Resonator, Some(89), false, material_absrb, 0.0, 1.0;
    "half_hole", "Half-holing", Resonator, Some(90), false, half_hole, 0.0, 1.0;
    "brightness", "Brightness", Resonator, Some(74), true, hi_eq_boost, 0.0, 1.0;
    "key_noise", "Key noise", Mechanics, Some(24), false, holes_noise, 0.0, 1.0;
    "room", "Room amount", Space, Some(91), false, ambience, 0.0, 1.0;
    "room_size", "Room size", Space, None, false, room_size, 0.35, 1.5;
    "distance", "Distance", Space, None, false, distance, 0.0, 1.0;
    "mic_angle", "Stage position", Space, Some(10), true, mic_angle, -1.0, 1.0;
    "mic_spread", "Mic spread", Space, None, false, mic_spread, 0.0, 1.25;
}

impl PmsInstrument for FluteSynth {
    fn note_on(&mut self, note: u8, velocity: u8) {
        FluteSynth::note_on(self, note, velocity);
    }
    fn note_off(&mut self, note: u8) {
        FluteSynth::note_off(self, note);
    }
    fn note_off_velocity(&mut self, note: u8, velocity: u8) {
        self.release(note, velocity);
    }
    fn control_change(&mut self, cc: u8, value: u8) {
        FluteSynth::control_change(self, cc, value);
    }
    fn pitch_bend(&mut self, value_14bit: u16) {
        FluteSynth::pitch_bend(self, value_14bit);
    }
    fn set_bend_range(&mut self, semitones: f64) {
        self.pitch_bend_range = semitones;
        self.bend_down_range = semitones;
        self.apply_bend();
    }
    /// Aftertouch is extra breath.
    fn channel_pressure(&mut self, v: f64) {
        self.voice.pressure = v.clamp(0.0, 1.0);
    }
    fn poly_pressure(&mut self, _note: u8, v: f64) {
        self.voice.pressure = v.clamp(0.0, 1.0);
    }
    fn note_bend(&mut self, _note: u8, semitones: f64) {
        self.voice.note_bend = semitones;
    }
    /// MPE timbre opens or closes the lips (aperture and formant together).
    fn note_timbre(&mut self, _note: u8, v: f64) {
        self.voice.timbre = v.clamp(0.0, 1.0);
    }
    fn controls(&self) -> &'static [ControlSpec] {
        CONTROLS
    }
    fn set_control(&mut self, id: &str, norm: f64) -> bool {
        if id == "bore_type" {
            // three positions; the generic row above only reserves the table slot
            self.params.tube_type = match (norm.clamp(0.0, 1.0) * 3.0) as u32 {
                0 => TubeType::OpenCylinder,
                1 => TubeType::ClosedCylinder,
                _ => TubeType::Conical,
            };
            return true;
        }
        if let Some(i) = id.strip_prefix("cal").and_then(|s| s.parse::<usize>().ok()) {
            self.voice.load_kind(self.params.kind);
            return match self.voice.sp.slot(i) {
                Some(x) => {
                    *x = norm;
                    self.voice.stat = [-1.0; 5];
                    true
                }
                None => false,
            };
        }
        ctl_set(&mut self.params, id, norm)
    }
    fn get_control(&self, id: &str) -> Option<f64> {
        if id == "bore_type" {
            return Some(match self.params.tube_type {
                TubeType::OpenCylinder => 0.0,
                TubeType::ClosedCylinder => 0.5,
                TubeType::Conical => 1.0,
            });
        }
        ctl_get(&self.params, id)
    }
    fn set_wear(&mut self, wear: Wear) {
        self.wear = wear;
        self.voice.set_wear(wear);
    }
    fn wear(&self) -> Wear {
        self.wear
    }
    fn set_tuning_hz(&mut self, a4: f64) {
        self.params.tuning_hz = a4;
    }
    fn set_micro_tuning(&mut self, cents: [f64; 12]) {
        self.params.micro_tuning_cents = cents;
    }
    fn panic(&mut self) {
        FluteSynth::panic(self);
    }
    fn render(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        out_l.fill(0.0);
        out_r.fill(0.0);
        self.render_stereo(out_l, out_r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KINDS: [(FluteKind, u8, u8); 5] = [
        (FluteKind::Concert, 59, 98),
        (FluteKind::Piccolo, 74, 108),
        (FluteKind::Alto, 55, 91),
        (FluteKind::Bass, 48, 84),
        (FluteKind::VariFlute, 55, 98),
    ];

    fn render(s: &mut FluteSynth, n: usize) -> Vec<f32> {
        let (mut l, mut r) = (vec![0f32; n], vec![0f32; n]);
        PmsInstrument::render(s, &mut l, &mut r);
        assert!(l.iter().chain(&r).all(|x| x.is_finite() && x.abs() < 0.999), "NaN or clipping");
        l
    }

    fn rms(x: &[f32]) -> f64 {
        (x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len() as f64).sqrt()
    }

    /// Hann-windowed power at one frequency.
    fn power_at(x: &[f32], f: f64) -> f64 {
        let (w, n) = (TWO_PI * f / 48_000.0, x.len() as f64);
        let (mut re, mut im) = (0.0, 0.0);
        for (i, &v) in x.iter().enumerate() {
            let a = w * i as f64;
            let h = v as f64 * (0.5 - 0.5 * (TWO_PI * i as f64 / n).cos());
            re += h * a.cos();
            im += h * a.sin();
        }
        re * re + im * im
    }

    /// Pitch error in cents against `f` (fundamental + octave partial, parabolic peak).
    fn cents_off(x: &[f32], f: f64) -> f64 {
        let p: Vec<f64> = (-12..=12)
            .map(|k| {
                let g = f * 2f64.powf(k as f64 * 4.0 / 1200.0);
                power_at(x, g) + power_at(x, 2.0 * g)
            })
            .collect();
        let i = (1..p.len() - 1).max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap();
        let (a, b, c) = (p[i - 1], p[i], p[i + 1]);
        ((i as f64 - 12.0) + 0.5 * (a - c) / (a - 2.0 * b + c)) * 4.0
    }

    #[test]
    fn every_note_speaks_in_tune_at_pp_mf_ff() {
        let step = if cfg!(debug_assertions) { 5 } else { 1 };
        for (kind, lo, hi) in KINDS {
            for note in (lo..=hi).step_by(step) {
                for (dynamic, cc11, vel) in [("pp", 30, 35), ("mf", 90, 85), ("ff", 127, 122)] {
                    let mut s = FluteSynth::with_kind(kind, 48_000.0, 7);
                    s.control_change(11, cc11);
                    s.note_on(note, vel);
                    render(&mut s, 12_000);
                    let x = render(&mut s, 14_400);
                    let tag = format!("{} {note} {dynamic}", kind.name());
                    assert!(rms(&x) > 3e-4, "{tag} does not speak");
                    let f = 440.0 * 2f64.powf((note as f64 - 69.0) / 12.0);
                    let c = cents_off(&x, f);
                    // mf is the tuning reference; soft and loud blowing pull the pitch by a
                    // few cents on purpose (the references sit 5-6 cents flat at pp).
                    let tol = if dynamic == "mf" { 5.0 } else { 7.0 };
                    assert!(c.abs() < tol, "{tag} is {c:.1} cents off");
                    let own = power_at(&x, f) + power_at(&x, 2.0 * f);
                    let other = power_at(&x, 0.5 * f) + power_at(&x, 1.5 * f);
                    assert!(own > 4.0 * other, "{tag} speaks in the wrong register");
                    s.note_off(note);
                    let tail = render(&mut s, 48_000);
                    assert!(rms(&tail[43_200..]) < 0.3 * rms(&x), "{tag} does not stop");
                }
            }
        }
    }

    #[test]
    fn wear_is_identical_at_zero_deterministic_and_playable() {
        for (kind, lo, hi) in KINDS {
            let play = |wear: Option<Wear>, note: u8| {
                let mut s = FluteSynth::with_kind(kind, 48_000.0, 3);
                if let Some(w) = wear {
                    s.set_wear(w);
                }
                s.note_on(note, 100);
                let mut x = render(&mut s, 9_600);
                s.note_on(note + 2, 90);
                s.note_off(note);
                x.extend(render(&mut s, 9_600));
                x
            };
            let mid = (lo + hi) / 2;
            let mint = play(None, mid);
            assert!(mint == play(Some(Wear::new(0.0, 11)), mid), "{}: wear 0 changes the sound", kind.name());
            let worn = play(Some(Wear::new(0.6, 11)), mid);
            assert!(worn != mint && worn == play(Some(Wear::new(0.6, 11)), mid), "{}: wear not deterministic", kind.name());
            assert!(worn != play(Some(Wear::new(0.6, 12)), mid), "{}: seed ignored", kind.name());
            for note in [lo, mid, hi - 2] {
                let wreck = play(Some(Wear::new(1.0, 5)), note);
                assert!(rms(&wreck[4_800..]) > 3e-4, "{} {note}: a wreck must still play", kind.name());
            }
        }
    }

    #[test]
    fn controls_round_trip_and_defaults_are_neutral() {
        assert!(CONTROLS.len() >= 30);
        let base = {
            let mut s = FluteSynth::new(48_000.0, 9);
            s.note_on(72, 100);
            render(&mut s, 4_800)
        };
        let mut s = FluteSynth::new(48_000.0, 9);
        for c in CONTROLS {
            let v = s.get_control(c.id).unwrap();
            assert!(s.set_control(c.id, v));
            assert!((s.get_control(c.id).unwrap() - v).abs() < 1e-9, "{}", c.id);
        }
        s.note_on(72, 100);
        assert!(render(&mut s, 4_800) == base, "writing every control back to itself changed the sound");
        for c in CONTROLS {
            for v in [0.0, 1.0] {
                let mut s = FluteSynth::new(48_000.0, 9);
                assert!(s.set_control(c.id, v));
                assert!((s.get_control(c.id).unwrap() - v).abs() < 1e-9, "{} does not reach {v}", c.id);
                s.note_on(72, 100);
                render(&mut s, 9_600);
                s.note_on(76, 80);
                s.note_off(72);
                render(&mut s, 9_600);
            }
        }
    }

    #[test]
    fn cc_map_matches_swam() {
        let id = |cc: u8| CONTROLS.iter().find(|c| c.cc == Some(cc)).map(|c| c.id);
        assert_eq!(
            [id(20), id(21), id(22), id(23), id(24), id(26)],
            [Some("flutter"), Some("growl"), Some("formant"), Some("breath_noise"), Some("key_noise"), Some("overblow")]
        );
        assert!(CONTROLS.iter().find(|c| c.id == "formant").unwrap().bipolar);
        let play = |cc: Option<u8>| {
            let mut s = FluteSynth::new(48_000.0, 4);
            s.note_on(72, 100);
            let mut x = render(&mut s, 4_800);
            if let Some(cc) = cc {
                s.control_change(cc, 127);
            }
            x.extend(render(&mut s, 9_600));
            x
        };
        let base = play(None);
        for cc in [25, 27, 28, 29, 30] {
            assert!(play(Some(cc)) == base, "CC{cc} is inactive in SWAM and must stay so");
        }
        for cc in [20, 21, 22, 23, 26] {
            assert!(play(Some(cc)) != base, "CC{cc} does nothing");
        }
        // CC26 at full lifts the note an octave
        let mut s = FluteSynth::new(48_000.0, 4);
        s.control_change(26, 127);
        s.note_on(72, 100);
        render(&mut s, 12_000);
        let x = render(&mut s, 14_400);
        assert!(power_at(&x, 1046.5) > 20.0 * power_at(&x, 523.25), "overblow did not reach the octave");
    }

    #[test]
    fn bore_types_bend_pressure_and_retrigger() {
        for tube in [TubeType::OpenCylinder, TubeType::ClosedCylinder, TubeType::Conical] {
            let mut s = FluteSynth::with_kind(FluteKind::VariFlute, 48_000.0, 2);
            s.params.tube_type = tube;
            s.note_on(67, 100);
            render(&mut s, 12_000);
            let x = render(&mut s, 14_400);
            assert!(rms(&x) > 3e-4 && cents_off(&x, 392.0).abs() < 8.0, "{tube:?}");
        }
        // the stopped pipe is odd-harmonic
        let h2 = |tube| {
            let mut s = FluteSynth::with_kind(FluteKind::VariFlute, 48_000.0, 2);
            s.params.tube_type = tube;
            s.note_on(67, 100);
            render(&mut s, 12_000);
            let x = render(&mut s, 14_400);
            power_at(&x, 784.0) / power_at(&x, 392.0)
        };
        assert!(h2(TubeType::ClosedCylinder) < 0.5 * h2(TubeType::OpenCylinder));

        let mut s = FluteSynth::new(48_000.0, 2);
        s.note_on(72, 100);
        render(&mut s, 12_000);
        let quiet = rms(&render(&mut s, 9_600));
        s.channel_pressure(1.0);
        render(&mut s, 4_800);
        assert!(rms(&render(&mut s, 9_600)) > 1.1 * quiet, "aftertouch adds no breath");
        s.channel_pressure(0.0);
        s.pitch_bend(16_383);
        render(&mut s, 9_600);
        let c = cents_off(&render(&mut s, 14_400), 523.25 * 2f64.powf(2.0 / 12.0));
        assert!(c.abs() < 8.0, "bend lands {c:.1} cents off");
        s.pitch_bend(8_192);
        // staccato retriggers and a pile of held notes never grow the note stack
        for k in 0..40u8 {
            s.note_on(60 + k % 24, 90);
            render(&mut s, 600);
            if k % 3 == 0 {
                s.note_off(60 + k % 24);
            }
        }
        assert!(s.held_notes.capacity() == MAX_HELD && s.held_notes.len() <= MAX_HELD);
        s.panic();
        let tail = render(&mut s, 96_000);
        assert!(rms(&tail[90_000..]) < 1e-3);
    }
}
