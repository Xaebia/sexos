//! 8-Band Dynamic Parametric EQ (FabFilter Pro-Q 4 / Blue Cat Triple EQ inspired).
//! Pure zero-dependency Rust DSP with zero heap allocations in `process()`.

use crate::dsp::{db_to_lin, fast_tanh, flush_denormal, lin_to_db, Biquad, BiquadKind, DcBlocker, Smoother};
use crate::effect::{ControlGroup, ControlSpec, VoltEffect};

pub const NUM_BANDS: usize = 8;

/// Odd-length Type-I symmetric FIR kernel for zero-alloc linear-phase EQ mode.
/// Group delay = `LP_FIR_HALF` = 127 samples (~2.65 ms at 48 kHz), exact linear phase.
const LP_FIR_HALF: usize = 127;
const LP_FIR_TAPS: usize = 2 * LP_FIR_HALF + 1;
const LP_FIR_RING: usize = 256;
const LP_FIR_RING_MASK: usize = LP_FIR_RING - 1;

pub const DEFAULT_BAND_FREQS: [f32; NUM_BANDS] = [
    40.0, 110.0, 280.0, 750.0, 1800.0, 4200.0, 8500.0, 14000.0,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BandKind {
    Bell,
    LowShelf,
    HighShelf,
    LowCut,
    HighCut,
    Notch,
}

impl BandKind {
    pub fn from_norm(v: f32) -> Self {
        let idx = (v.clamp(0.0, 1.0) * 5.0).round() as usize;
        match idx {
            0 => Self::Bell,
            1 => Self::LowShelf,
            2 => Self::HighShelf,
            3 => Self::LowCut,
            4 => Self::HighCut,
            _ => Self::Notch,
        }
    }

    pub fn to_norm(self) -> f32 {
        match self {
            Self::Bell => 0.0,
            Self::LowShelf => 0.2,
            Self::HighShelf => 0.4,
            Self::LowCut => 0.6,
            Self::HighCut => 0.8,
            Self::Notch => 1.0,
        }
    }

    fn to_biquad_kind(self) -> BiquadKind {
        match self {
            Self::Bell => BiquadKind::Peak,
            Self::LowShelf => BiquadKind::LowShelf,
            Self::HighShelf => BiquadKind::HighShelf,
            Self::LowCut => BiquadKind::HighPass,
            Self::HighCut => BiquadKind::LowPass,
            Self::Notch => BiquadKind::Notch,
        }
    }

    fn supports_gain(self) -> bool {
        matches!(self, Self::Bell | Self::LowShelf | Self::HighShelf)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BandPlacement {
    Stereo,
    Mid,
    Side,
    Left,
    Right,
}

impl BandPlacement {
    pub fn from_norm(v: f32) -> Self {
        let idx = (v.clamp(0.0, 1.0) * 4.0).round() as usize;
        match idx {
            0 => Self::Stereo,
            1 => Self::Mid,
            2 => Self::Side,
            3 => Self::Left,
            _ => Self::Right,
        }
    }

    pub fn to_norm(self) -> f32 {
        match self {
            Self::Stereo => 0.0,
            Self::Mid => 0.25,
            Self::Side => 0.5,
            Self::Left => 0.75,
            Self::Right => 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EqVoicing {
    Clean,
    PultecTube,
    IronInductor,
}

impl EqVoicing {
    pub fn from_norm(v: f32) -> Self {
        let idx = (v.clamp(0.0, 1.0) * 2.0).round() as usize;
        match idx {
            0 => Self::Clean,
            1 => Self::PultecTube,
            _ => Self::IronInductor,
        }
    }

    pub fn to_norm(self) -> f32 {
        match self {
            Self::Clean => 0.0,
            Self::PultecTube => 0.5,
            Self::IronInductor => 1.0,
        }
    }
}

#[inline]
pub fn norm_to_freq(n: f32) -> f32 {
    20.0 * (1000.0_f32).powf(n.clamp(0.0, 1.0))
}

#[inline]
pub fn freq_to_norm(freq: f32) -> f32 {
    ((freq.clamp(20.0, 20000.0) / 20.0).log10() / 3.0).clamp(0.0, 1.0)
}

#[inline]
fn norm_to_gain_db(n: f32) -> f32 {
    -18.0 + n.clamp(0.0, 1.0) * 36.0
}

#[inline]
fn gain_db_to_norm(db: f32) -> f32 {
    ((db.clamp(-18.0, 18.0) + 18.0) / 36.0).clamp(0.0, 1.0)
}

#[inline]
fn norm_to_q(n: f32) -> f32 {
    // 0.25 to 16.0 log-spaced; at n = 1/3 -> Q = 1.0
    0.25 * (64.0_f32).powf(n.clamp(0.0, 1.0))
}

#[inline]
fn q_to_norm(q: f32) -> f32 {
    ((q.clamp(0.25, 16.0) / 0.25).log2() / 6.0).clamp(0.0, 1.0)
}

#[inline]
fn norm_to_dyn_range_db(n: f32) -> f32 {
    -12.0 + n.clamp(0.0, 1.0) * 24.0
}

#[inline]
fn norm_to_dyn_thresh_db(n: f32) -> f32 {
    -48.0 + n.clamp(0.0, 1.0) * 48.0
}

#[inline]
fn norm_to_output_gain_db(n: f32) -> f32 {
    -12.0 + n.clamp(0.0, 1.0) * 24.0
}

const CONTROLS: &[ControlSpec] = &[
    // Global controls
    ControlSpec::new("voicing", "Voicing", ControlGroup::Eq, 0.0, false, ""),
    ControlSpec::new("ms_mode", "M/S Mode", ControlGroup::Eq, 0.0, false, ""),
    ControlSpec::new("output_gain", "Output Gain", ControlGroup::Eq, 0.5, true, "dB"),
    ControlSpec::new("bypass", "Bypass", ControlGroup::Global, 0.0, false, ""),
    // Band 0 (40 Hz LowShelf)
    ControlSpec::new("b0_on", "Band 1 On", ControlGroup::Eq, 1.0, false, ""),
    ControlSpec::new("b0_type", "Band 1 Type", ControlGroup::Eq, 0.2, false, ""),
    ControlSpec::new("b0_freq", "Band 1 Freq", ControlGroup::Eq, 0.10034333, false, "Hz"),
    ControlSpec::new("b0_gain", "Band 1 Gain", ControlGroup::Eq, 0.5, true, "dB"),
    ControlSpec::new("b0_q", "Band 1 Q", ControlGroup::Eq, 1.0 / 3.0, false, ""),
    ControlSpec::new("b0_dyn", "Band 1 Dyn Range", ControlGroup::Eq, 0.5, true, "dB"),
    ControlSpec::new("b0_thresh", "Band 1 Dyn Thresh", ControlGroup::Eq, 0.625, false, "dB"),
    ControlSpec::new("b0_place", "Band 1 Placement", ControlGroup::Eq, 0.0, false, ""),
    // Band 1 (110 Hz Bell)
    ControlSpec::new("b1_on", "Band 2 On", ControlGroup::Eq, 1.0, false, ""),
    ControlSpec::new("b1_type", "Band 2 Type", ControlGroup::Eq, 0.0, false, ""),
    ControlSpec::new("b1_freq", "Band 2 Freq", ControlGroup::Eq, 0.24678756, false, "Hz"),
    ControlSpec::new("b1_gain", "Band 2 Gain", ControlGroup::Eq, 0.5, true, "dB"),
    ControlSpec::new("b1_q", "Band 2 Q", ControlGroup::Eq, 1.0 / 3.0, false, ""),
    ControlSpec::new("b1_dyn", "Band 2 Dyn Range", ControlGroup::Eq, 0.5, true, "dB"),
    ControlSpec::new("b1_thresh", "Band 2 Dyn Thresh", ControlGroup::Eq, 0.625, false, "dB"),
    ControlSpec::new("b1_place", "Band 2 Placement", ControlGroup::Eq, 0.0, false, ""),
    // Band 2 (280 Hz Bell)
    ControlSpec::new("b2_on", "Band 3 On", ControlGroup::Eq, 1.0, false, ""),
    ControlSpec::new("b2_type", "Band 3 Type", ControlGroup::Eq, 0.0, false, ""),
    ControlSpec::new("b2_freq", "Band 3 Freq", ControlGroup::Eq, 0.38204268, false, "Hz"),
    ControlSpec::new("b2_gain", "Band 3 Gain", ControlGroup::Eq, 0.5, true, "dB"),
    ControlSpec::new("b2_q", "Band 3 Q", ControlGroup::Eq, 1.0 / 3.0, false, ""),
    ControlSpec::new("b2_dyn", "Band 3 Dyn Range", ControlGroup::Eq, 0.5, true, "dB"),
    ControlSpec::new("b2_thresh", "Band 3 Dyn Thresh", ControlGroup::Eq, 0.625, false, "dB"),
    ControlSpec::new("b2_place", "Band 3 Placement", ControlGroup::Eq, 0.0, false, ""),
    // Band 3 (750 Hz Bell)
    ControlSpec::new("b3_on", "Band 4 On", ControlGroup::Eq, 1.0, false, ""),
    ControlSpec::new("b3_type", "Band 4 Type", ControlGroup::Eq, 0.0, false, ""),
    ControlSpec::new("b3_freq", "Band 4 Freq", ControlGroup::Eq, 0.52467713, false, "Hz"),
    ControlSpec::new("b3_gain", "Band 4 Gain", ControlGroup::Eq, 0.5, true, "dB"),
    ControlSpec::new("b3_q", "Band 4 Q", ControlGroup::Eq, 1.0 / 3.0, false, ""),
    ControlSpec::new("b3_dyn", "Band 4 Dyn Range", ControlGroup::Eq, 0.5, true, "dB"),
    ControlSpec::new("b3_thresh", "Band 4 Dyn Thresh", ControlGroup::Eq, 0.625, false, "dB"),
    ControlSpec::new("b3_place", "Band 4 Placement", ControlGroup::Eq, 0.0, false, ""),
    // Band 4 (1800 Hz Bell)
    ControlSpec::new("b4_on", "Band 5 On", ControlGroup::Eq, 1.0, false, ""),
    ControlSpec::new("b4_type", "Band 5 Type", ControlGroup::Eq, 0.0, false, ""),
    ControlSpec::new("b4_freq", "Band 5 Freq", ControlGroup::Eq, 0.65141417, false, "Hz"),
    ControlSpec::new("b4_gain", "Band 5 Gain", ControlGroup::Eq, 0.5, true, "dB"),
    ControlSpec::new("b4_q", "Band 5 Q", ControlGroup::Eq, 1.0 / 3.0, false, ""),
    ControlSpec::new("b4_dyn", "Band 5 Dyn Range", ControlGroup::Eq, 0.5, true, "dB"),
    ControlSpec::new("b4_thresh", "Band 5 Dyn Thresh", ControlGroup::Eq, 0.625, false, "dB"),
    ControlSpec::new("b4_place", "Band 5 Placement", ControlGroup::Eq, 0.0, false, ""),
    // Band 5 (4200 Hz Bell)
    ControlSpec::new("b5_on", "Band 6 On", ControlGroup::Eq, 1.0, false, ""),
    ControlSpec::new("b5_type", "Band 6 Type", ControlGroup::Eq, 0.0, false, ""),
    ControlSpec::new("b5_freq", "Band 6 Freq", ControlGroup::Eq, 0.77407310, false, "Hz"),
    ControlSpec::new("b5_gain", "Band 6 Gain", ControlGroup::Eq, 0.5, true, "dB"),
    ControlSpec::new("b5_q", "Band 6 Q", ControlGroup::Eq, 1.0 / 3.0, false, ""),
    ControlSpec::new("b5_dyn", "Band 6 Dyn Range", ControlGroup::Eq, 0.5, true, "dB"),
    ControlSpec::new("b5_thresh", "Band 6 Dyn Thresh", ControlGroup::Eq, 0.625, false, "dB"),
    ControlSpec::new("b5_place", "Band 6 Placement", ControlGroup::Eq, 0.0, false, ""),
    // Band 6 (8500 Hz Bell)
    ControlSpec::new("b6_on", "Band 7 On", ControlGroup::Eq, 1.0, false, ""),
    ControlSpec::new("b6_type", "Band 7 Type", ControlGroup::Eq, 0.0, false, ""),
    ControlSpec::new("b6_freq", "Band 7 Freq", ControlGroup::Eq, 0.87612960, false, "Hz"),
    ControlSpec::new("b6_gain", "Band 7 Gain", ControlGroup::Eq, 0.5, true, "dB"),
    ControlSpec::new("b6_q", "Band 7 Q", ControlGroup::Eq, 1.0 / 3.0, false, ""),
    ControlSpec::new("b6_dyn", "Band 7 Dyn Range", ControlGroup::Eq, 0.5, true, "dB"),
    ControlSpec::new("b6_thresh", "Band 7 Dyn Thresh", ControlGroup::Eq, 0.625, false, "dB"),
    ControlSpec::new("b6_place", "Band 7 Placement", ControlGroup::Eq, 0.0, false, ""),
    // Band 7 (14000 Hz HighShelf)
    ControlSpec::new("b7_on", "Band 8 On", ControlGroup::Eq, 1.0, false, ""),
    ControlSpec::new("b7_type", "Band 8 Type", ControlGroup::Eq, 0.4, false, ""),
    ControlSpec::new("b7_freq", "Band 8 Freq", ControlGroup::Eq, 0.94836601, false, "Hz"),
    ControlSpec::new("b7_gain", "Band 8 Gain", ControlGroup::Eq, 0.5, true, "dB"),
    ControlSpec::new("b7_q", "Band 8 Q", ControlGroup::Eq, 1.0 / 3.0, false, ""),
    ControlSpec::new("b7_dyn", "Band 8 Dyn Range", ControlGroup::Eq, 0.5, true, "dB"),
    ControlSpec::new("b7_thresh", "Band 8 Dyn Thresh", ControlGroup::Eq, 0.625, false, "dB"),
    ControlSpec::new("b7_place", "Band 8 Placement", ControlGroup::Eq, 0.0, false, ""),
];

#[derive(Debug, Clone)]
struct EqBand {
    // Normalized params
    on: bool,
    type_norm: f32,
    freq_norm: f32,
    gain_norm: f32,
    q_norm: f32,
    dyn_norm: f32,
    thresh_norm: f32,
    place_norm: f32,

    // Decoded params
    kind: BandKind,
    freq_hz: f32,
    gain_db: f32,
    q: f32,
    dyn_range_db: f32,
    dyn_thresh_db: f32,
    placement: BandPlacement,

    // Processing biquads (channel A = L/M, channel B = R/S)
    flt_a: Biquad,
    flt_b: Biquad,

    // Dynamic detector bandpass + envelope
    det_flt: Biquad,
    det_env: f32,
    live_dyn_gain_db: f32,
    applied_gain_db: f32,
}

impl EqBand {
    fn new(freq_hz: f32, kind: BandKind, sr: f32, voicing: EqVoicing) -> Self {
        let freq_norm = freq_to_norm(freq_hz);
        let q_norm = 1.0 / 3.0;
        let mut band = Self {
            on: true,
            type_norm: kind.to_norm(),
            freq_norm,
            gain_norm: 0.5,
            q_norm,
            dyn_norm: 0.5,
            thresh_norm: 0.625,
            place_norm: 0.0,
            kind,
            freq_hz,
            gain_db: 0.0,
            q: norm_to_q(q_norm),
            dyn_range_db: 0.0,
            dyn_thresh_db: norm_to_dyn_thresh_db(0.625),
            placement: BandPlacement::Stereo,
            flt_a: Biquad::bypass(),
            flt_b: Biquad::bypass(),
            det_flt: Biquad::bypass(),
            det_env: 0.0,
            live_dyn_gain_db: 0.0,
            applied_gain_db: 0.0,
        };
        band.update_detector(sr);
        band.update_filter(sr, voicing);
        band
    }

    fn reset(&mut self) {
        self.flt_a.reset();
        self.flt_b.reset();
        self.det_flt.reset();
        self.det_env = 0.0;
        self.live_dyn_gain_db = 0.0;
    }

    fn effective_q(&self, total_gain_db: f32, voicing: EqVoicing) -> f32 {
        match voicing {
            EqVoicing::Clean => self.q,
            EqVoicing::PultecTube => {
                // Proportional-Q feel: broader at subtle boosts, more focused at deeper settings
                let scale = 0.85 + 0.025 * total_gain_db.abs();
                (self.q * scale).clamp(0.25, 16.0)
            }
            EqVoicing::IronInductor => {
                // Slightly tighter resonant inductor Q
                (self.q * 1.12).clamp(0.25, 16.0)
            }
        }
    }

    fn update_detector(&mut self, sr: f32) {
        let det_q = self.q.clamp(0.7, 6.0);
        self.det_flt
            .set_params(BiquadKind::BandPass, self.freq_hz, det_q, 0.0, sr);
    }

    fn update_filter(&mut self, sr: f32, voicing: EqVoicing) {
        let total_gain = if self.kind.supports_gain() {
            (self.gain_db + self.live_dyn_gain_db).clamp(-24.0, 24.0)
        } else {
            0.0
        };
        let eff_q = self.effective_q(total_gain, voicing);
        let bq_kind = self.kind.to_biquad_kind();
        self.flt_a
            .set_params(bq_kind, self.freq_hz, eff_q, total_gain, sr);
        self.flt_b
            .set_params(bq_kind, self.freq_hz, eff_q, total_gain, sr);
        self.applied_gain_db = total_gain;
    }
}

pub struct DynamicEq {
    sr: f32,

    // Global normalized parameters
    voicing_norm: f32,
    ms_mode_norm: f32,
    output_gain_norm: f32,
    bypass: bool,

    // Decoded global parameters
    voicing: EqVoicing,
    ms_mode: bool,
    output_gain_db: f32,
    output_gain_sm: Smoother,

    // Voicing DC blockers
    dc_l: DcBlocker,
    dc_r: DcBlocker,

    // Dynamic detector envelope coefficients
    dyn_att_coeff: f32,
    dyn_rel_coeff: f32,
    control_counter: usize,

    // 8 independent bands
    bands: [EqBand; NUM_BANDS],

    // Zero-alloc Type-I symmetric FIR linear-phase EQ engine
    linear_phase: bool,
    lp_dirty: bool,
    fir_a: [f32; LP_FIR_TAPS],
    fir_b: [f32; LP_FIR_TAPS],
    fir_buf_a: [f32; LP_FIR_RING],
    fir_buf_b: [f32; LP_FIR_RING],
    fir_pos: usize,
}

impl Default for DynamicEq {
    fn default() -> Self {
        Self::new(44100.0)
    }
}

impl DynamicEq {
    pub fn new(sr: f32) -> Self {
        let sr = sr.max(8000.0);
        let voicing = EqVoicing::Clean;
        let bands = [
            EqBand::new(DEFAULT_BAND_FREQS[0], BandKind::LowShelf, sr, voicing),
            EqBand::new(DEFAULT_BAND_FREQS[1], BandKind::Bell, sr, voicing),
            EqBand::new(DEFAULT_BAND_FREQS[2], BandKind::Bell, sr, voicing),
            EqBand::new(DEFAULT_BAND_FREQS[3], BandKind::Bell, sr, voicing),
            EqBand::new(DEFAULT_BAND_FREQS[4], BandKind::Bell, sr, voicing),
            EqBand::new(DEFAULT_BAND_FREQS[5], BandKind::Bell, sr, voicing),
            EqBand::new(DEFAULT_BAND_FREQS[6], BandKind::Bell, sr, voicing),
            EqBand::new(DEFAULT_BAND_FREQS[7], BandKind::HighShelf, sr, voicing),
        ];

        let mut fir_init = [0.0_f32; LP_FIR_TAPS];
        fir_init[LP_FIR_HALF] = 1.0;

        let mut eq = Self {
            sr,
            voicing_norm: 0.0,
            ms_mode_norm: 0.0,
            output_gain_norm: 0.5,
            bypass: false,
            voicing,
            ms_mode: false,
            output_gain_db: 0.0,
            output_gain_sm: Smoother::new(1.0, 12.0, sr),
            dc_l: DcBlocker::new(sr),
            dc_r: DcBlocker::new(sr),
            dyn_att_coeff: 0.0,
            dyn_rel_coeff: 0.0,
            control_counter: 0,
            bands,
            linear_phase: false,
            lp_dirty: true,
            fir_a: fir_init,
            fir_b: fir_init,
            fir_buf_a: [0.0; LP_FIR_RING],
            fir_buf_b: [0.0; LP_FIR_RING],
            fir_pos: 0,
        };
        eq.update_dyn_coeffs();
        eq
    }

    /// Enable or disable zero-allocation Type-I symmetric FIR linear-phase EQ mode.
    /// When enabled, the 8-band magnitude response is synthesized into a strictly symmetric
    /// odd-length FIR kernel (`h[M - k] == h[M + k]`), guaranteeing exact zero phase distortion
    /// around the constant `latency_samples()` group delay.
    pub fn set_linear_phase(&mut self, enabled: bool) {
        if self.linear_phase != enabled {
            self.linear_phase = enabled;
            self.fir_buf_a.fill(0.0);
            self.fir_buf_b.fill(0.0);
            self.fir_pos = 0;
        }
        if enabled {
            self.lp_dirty = true;
            self.rebuild_linear_phase_fir();
        }
    }

    /// Returns whether linear-phase FIR mode is currently enabled.
    #[inline]
    pub fn linear_phase(&self) -> bool {
        self.linear_phase
    }

    /// Processing latency in samples (`127` in linear-phase mode, `0` in minimum-phase mode).
    #[inline]
    pub fn latency_samples(&self) -> usize {
        if self.linear_phase {
            LP_FIR_HALF
        } else {
            0
        }
    }

    /// Synthesizes strictly symmetric Type-I FIR kernels (`fir_a`, `fir_b`) from the active
    /// 8-band magnitude response via frequency sampling + centered Blackman window.
    /// Zero heap allocations.
    fn rebuild_linear_phase_fir(&mut self) {
        const N_FFT: usize = 256;
        const HALF_FFT: usize = N_FFT / 2;
        const INV_N: f32 = 1.0 / (N_FFT as f32);

        let sr = self.sr;
        let ms_mode = self.ms_mode;
        let all_stereo = self
            .bands
            .iter()
            .all(|b| !b.on || b.placement == BandPlacement::Stereo);

        let synthesize = |is_ch_a: bool, out_fir: &mut [f32; LP_FIR_TAPS]| {
            let mut mags = [1.0_f32; HALF_FFT + 1];
            for (k, mag) in mags.iter_mut().enumerate() {
                let freq = (k as f32) * sr * INV_N;
                let mut m = 1.0_f32;
                for b in &self.bands {
                    if !b.on {
                        continue;
                    }
                    let applies = if ms_mode {
                        match b.placement {
                            BandPlacement::Stereo => true,
                            BandPlacement::Mid | BandPlacement::Left => is_ch_a,
                            BandPlacement::Side | BandPlacement::Right => !is_ch_a,
                        }
                    } else {
                        match b.placement {
                            BandPlacement::Stereo | BandPlacement::Mid | BandPlacement::Side => true,
                            BandPlacement::Left => is_ch_a,
                            BandPlacement::Right => !is_ch_a,
                        }
                    };
                    if applies {
                        m *= b.flt_a.mag_response(freq, sr);
                    }
                }
                *mag = m;
            }

            // Type-I symmetric inverse cosine transform + centered Blackman window
            for d in 0..=LP_FIR_HALF {
                let nyq_sign = if (d & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
                let mut acc = mags[0] + mags[HALF_FFT] * nyq_sign;
                let base_w = core::f32::consts::TAU * (d as f32) * INV_N;
                for (k, &mk) in mags.iter().enumerate().take(HALF_FFT).skip(1) {
                    acc += 2.0 * mk * (base_w * k as f32).cos();
                }
                let raw = acc * INV_N;
                // Symmetric Hann window centered at d = 0 (w(0) = 1.0, w(M) = 0.0)
                let theta = core::f32::consts::PI * (d as f32) / (LP_FIR_HALF as f32);
                let win = 0.5 + 0.5 * theta.cos();
                let tap = raw * win;
                if d == 0 {
                    out_fir[LP_FIR_HALF] = tap;
                } else {
                    out_fir[LP_FIR_HALF - d] = tap;
                    out_fir[LP_FIR_HALF + d] = tap;
                }
            }
        };

        let mut fir_a = [0.0_f32; LP_FIR_TAPS];
        synthesize(true, &mut fir_a);
        self.fir_a = fir_a;
        if all_stereo {
            self.fir_b = fir_a;
        } else {
            let mut fir_b = [0.0_f32; LP_FIR_TAPS];
            synthesize(false, &mut fir_b);
            self.fir_b = fir_b;
        }
        self.lp_dirty = false;
    }

    fn update_dyn_coeffs(&mut self) {
        let att_samples = (0.008 * self.sr).max(1.0);
        let rel_samples = (0.085 * self.sr).max(1.0);
        self.dyn_att_coeff = (-1.0 / att_samples).exp();
        self.dyn_rel_coeff = (-1.0 / rel_samples).exp();
    }

    /// Direct fast setter for per-band parameters without string formatting.
    pub fn set_band_param(&mut self, band: usize, field: &str, norm: f32) -> bool {
        if band >= NUM_BANDS {
            return false;
        }
        let v = norm.clamp(0.0, 1.0);
        let sr = self.sr;
        let voicing = self.voicing;
        let b = &mut self.bands[band];
        let changed = match field {
            "on" => {
                b.on = v >= 0.5;
                true
            }
            "type" => {
                b.type_norm = v;
                b.kind = BandKind::from_norm(v);
                b.update_filter(sr, voicing);
                true
            }
            "freq" => {
                b.freq_norm = v;
                b.freq_hz = norm_to_freq(v);
                b.update_detector(sr);
                b.update_filter(sr, voicing);
                true
            }
            "gain" => {
                b.gain_norm = v;
                b.gain_db = norm_to_gain_db(v);
                b.update_filter(sr, voicing);
                true
            }
            "q" => {
                b.q_norm = v;
                b.q = norm_to_q(v);
                b.update_detector(sr);
                b.update_filter(sr, voicing);
                true
            }
            "dyn" => {
                b.dyn_norm = v;
                b.dyn_range_db = norm_to_dyn_range_db(v);
                if b.dyn_range_db.abs() < 0.01 && b.live_dyn_gain_db != 0.0 {
                    b.live_dyn_gain_db = 0.0;
                    b.update_filter(sr, voicing);
                }
                true
            }
            "thresh" => {
                b.thresh_norm = v;
                b.dyn_thresh_db = norm_to_dyn_thresh_db(v);
                true
            }
            "place" => {
                b.place_norm = v;
                b.placement = BandPlacement::from_norm(v);
                true
            }
            _ => false,
        };
        if changed {
            self.lp_dirty = true;
        }
        changed
    }

    fn get_band_param(&self, band: usize, field: &str) -> Option<f32> {
        let b = self.bands.get(band)?;
        match field {
            "on" => Some(if b.on { 1.0 } else { 0.0 }),
            "type" => Some(b.type_norm),
            "freq" => Some(b.freq_norm),
            "gain" => Some(b.gain_norm),
            "q" => Some(b.q_norm),
            "dyn" => Some(b.dyn_norm),
            "thresh" => Some(b.thresh_norm),
            "place" => Some(b.place_norm),
            _ => None,
        }
    }

    /// 1-click Reference Match EQ: computes the level-normalized spectral delta
    /// `(target_db[i] - source_db[i])` (mean-centered so overall loudness stays neutral),
    /// scales by `strength.clamp(0.0, 1.0)`, clamps each band gain to `[-12.0, +12.0]` dB,
    /// and configures all 8 bands at [`crate::profiler::BAND_FREQS`] (LowShelf on band 0,
    /// Bell on bands 1..7, HighShelf on band 7) with zero heap allocations.
    pub fn match_spectral_profile(
        &mut self,
        source_db: &[f32; NUM_BANDS],
        target_db: &[f32; NUM_BANDS],
        strength: f32,
    ) {
        let strength = if strength.is_finite() {
            strength.clamp(0.0, 1.0)
        } else {
            0.0
        };

        let mut deltas = [0.0_f32; NUM_BANDS];
        let mut sum = 0.0_f32;
        for i in 0..NUM_BANDS {
            let d = target_db[i] - source_db[i];
            let clean = if d.is_finite() { d } else { 0.0 };
            deltas[i] = clean;
            sum += clean;
        }
        let mean_delta = sum / (NUM_BANDS as f32);

        let sr = self.sr;
        let voicing = self.voicing;
        for i in 0..NUM_BANDS {
            let gain_db = ((deltas[i] - mean_delta) * strength).clamp(-12.0, 12.0);
            let kind = match i {
                0 => BandKind::LowShelf,
                7 => BandKind::HighShelf,
                _ => BandKind::Bell,
            };
            let freq_hz = crate::profiler::BAND_FREQS[i];
            let q = match i {
                0 | 7 => 1.0,
                _ => 1.15,
            };

            let b = &mut self.bands[i];
            b.on = true;
            b.kind = kind;
            b.type_norm = kind.to_norm();
            b.freq_hz = freq_hz;
            b.freq_norm = freq_to_norm(freq_hz);
            b.gain_db = gain_db;
            b.gain_norm = gain_db_to_norm(gain_db);
            b.q = q;
            b.q_norm = q_to_norm(q);
            b.dyn_norm = 0.5;
            b.dyn_range_db = 0.0;
            b.live_dyn_gain_db = 0.0;
            b.place_norm = 0.0;
            b.placement = BandPlacement::Stereo;
            b.update_detector(sr);
            b.update_filter(sr, voicing);
        }
        self.lp_dirty = true;
    }

    /// Returns the live dynamic gain offset in dB currently applied to `band`.
    pub fn band_dynamic_gain_db(&self, band: usize) -> f32 {
        self.bands
            .get(band)
            .map(|b| b.live_dyn_gain_db)
            .unwrap_or(0.0)
    }

    /// Fills `out_db` with log-spaced 20 Hz .. 20 kHz total EQ magnitude response in dB,
    /// including live dynamic gain offsets and global output gain.
    pub fn fill_response_curve(&self, out_db: &mut [f32]) {
        let len = out_db.len();
        if len == 0 {
            return;
        }
        if self.bypass {
            out_db.fill(0.0);
            return;
        }
        let denom = (len.saturating_sub(1)).max(1) as f32;
        let out_lin = db_to_lin(self.output_gain_db);
        for (i, slot) in out_db.iter_mut().enumerate() {
            let t = i as f32 / denom;
            let freq = 20.0 * (1000.0_f32).powf(t);
            let mut mag = out_lin;
            for b in &self.bands {
                if b.on {
                    mag *= b.flt_a.mag_response(freq, self.sr);
                }
            }
            *slot = lin_to_db(mag).clamp(-48.0, 36.0);
        }
    }

    #[inline]
    fn parse_band_id(id: &str) -> Option<(usize, &str)> {
        let bytes = id.as_bytes();
        if bytes.len() >= 4 && bytes[0] == b'b' && bytes[2] == b'_' {
            let digit = bytes[1];
            if (b'0'..=b'7').contains(&digit) {
                let idx = (digit - b'0') as usize;
                return Some((idx, &id[3..]));
            }
        }
        None
    }

    #[inline(always)]
    fn apply_voicing(&self, x: f32, dc: &mut DcBlocker) -> f32 {
        match self.voicing {
            EqVoicing::Clean => x,
            EqVoicing::PultecTube => {
                // Warm tube makeup stage with gentle 2nd-harmonic asymmetry
                let asym = x * 0.9 + 0.035 * x * x;
                dc.tick(fast_tanh(asym) / 0.9)
            }
            EqVoicing::IronInductor => {
                // Subtle iron-core transformer odd-harmonic sheen
                fast_tanh(x * 1.15) / 1.15
            }
        }
    }
}

impl VoltEffect for DynamicEq {
    fn id(&self) -> &'static str {
        "dynamic_eq"
    }

    fn name(&self) -> &'static str {
        "Dynamic EQ"
    }

    fn family(&self) -> &'static str {
        "EQ"
    }

    fn controls(&self) -> &'static [ControlSpec] {
        CONTROLS
    }

    fn set_control(&mut self, id: &str, norm: f32) -> bool {
        let v = norm.clamp(0.0, 1.0);
        match id {
            "voicing" => {
                self.voicing_norm = v;
                self.voicing = EqVoicing::from_norm(v);
                let sr = self.sr;
                let voicing = self.voicing;
                for b in &mut self.bands {
                    b.update_filter(sr, voicing);
                }
                self.lp_dirty = true;
                true
            }
            "ms_mode" => {
                self.ms_mode_norm = v;
                self.ms_mode = v >= 0.5;
                self.lp_dirty = true;
                true
            }
            "output_gain" => {
                self.output_gain_norm = v;
                self.output_gain_db = norm_to_output_gain_db(v);
                self.output_gain_sm.set_target(db_to_lin(self.output_gain_db));
                true
            }
            "bypass" => {
                self.bypass = v >= 0.5;
                true
            }
            _ => {
                if let Some((band, field)) = Self::parse_band_id(id) {
                    self.set_band_param(band, field, v)
                } else {
                    false
                }
            }
        }
    }

    fn get_control(&self, id: &str) -> Option<f32> {
        match id {
            "voicing" => Some(self.voicing_norm),
            "ms_mode" => Some(self.ms_mode_norm),
            "output_gain" => Some(self.output_gain_norm),
            "bypass" => Some(if self.bypass { 1.0 } else { 0.0 }),
            _ => {
                let (band, field) = Self::parse_band_id(id)?;
                self.get_band_param(band, field)
            }
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.output_gain_sm.set_time(12.0, self.sr);
        self.dc_l.set_sample_rate(self.sr);
        self.dc_r.set_sample_rate(self.sr);
        self.update_dyn_coeffs();
        let sr = self.sr;
        let voicing = self.voicing;
        for b in &mut self.bands {
            b.update_detector(sr);
            b.update_filter(sr, voicing);
        }
        self.lp_dirty = true;
    }

    fn reset(&mut self) {
        self.dc_l.reset();
        self.dc_r.reset();
        self.output_gain_sm.snap(db_to_lin(self.output_gain_db));
        self.control_counter = 0;
        self.fir_buf_a.fill(0.0);
        self.fir_buf_b.fill(0.0);
        self.fir_pos = 0;
        let sr = self.sr;
        let voicing = self.voicing;
        for b in &mut self.bands {
            b.reset();
            b.update_filter(sr, voicing);
        }
        self.lp_dirty = true;
    }

    fn bypassed(&self) -> bool {
        self.bypass
    }

    fn set_bypassed(&mut self, bypassed: bool) {
        self.bypass = bypassed;
    }

    fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        let n = left.len().min(right.len());
        if n == 0 || self.bypass {
            return;
        }

        const SQRT_1_2: f32 = core::f32::consts::FRAC_1_SQRT_2;
        const CTRL_STRIDE: usize = 16;

        let sr = self.sr;
        let voicing = self.voicing;
        let ms_mode = self.ms_mode;
        let att_c = self.dyn_att_coeff;
        let rel_c = self.dyn_rel_coeff;

        if self.linear_phase {
            if self.lp_dirty {
                self.rebuild_linear_phase_fir();
            }
            for i in 0..n {
                let (in_a, in_b) = if ms_mode {
                    ((left[i] + right[i]) * SQRT_1_2, (left[i] - right[i]) * SQRT_1_2)
                } else {
                    (left[i], right[i])
                };

                let pos = self.fir_pos;
                self.fir_buf_a[pos] = in_a;
                self.fir_buf_b[pos] = in_b;

                let center = pos.wrapping_sub(LP_FIR_HALF) & LP_FIR_RING_MASK;
                let mut out_a = self.fir_a[LP_FIR_HALF] * self.fir_buf_a[center];
                let mut out_b = self.fir_b[LP_FIR_HALF] * self.fir_buf_b[center];
                for d in 1..=LP_FIR_HALF {
                    let i_early = pos.wrapping_sub(LP_FIR_HALF - d) & LP_FIR_RING_MASK;
                    let i_late = pos.wrapping_sub(LP_FIR_HALF + d) & LP_FIR_RING_MASK;
                    let c_a = self.fir_a[LP_FIR_HALF - d];
                    let c_b = self.fir_b[LP_FIR_HALF - d];
                    out_a += c_a * (self.fir_buf_a[i_early] + self.fir_buf_a[i_late]);
                    out_b += c_b * (self.fir_buf_b[i_early] + self.fir_buf_b[i_late]);
                }
                self.fir_pos = (pos + 1) & LP_FIR_RING_MASK;

                let (mut l, mut r) = if ms_mode {
                    ((out_a + out_b) * SQRT_1_2, (out_a - out_b) * SQRT_1_2)
                } else {
                    (out_a, out_b)
                };

                let out_g = self.output_gain_sm.next();
                let mut dc_l = self.dc_l;
                let mut dc_r = self.dc_r;
                l = self.apply_voicing(l * out_g, &mut dc_l);
                r = self.apply_voicing(r * out_g, &mut dc_r);
                self.dc_l = dc_l;
                self.dc_r = dc_r;

                left[i] = 8.0 * fast_tanh(l * 0.125);
                right[i] = 8.0 * fast_tanh(r * 0.125);
            }
            return;
        }

        for i in 0..n {
            let mut l = left[i];
            let mut r = right[i];

            let do_coeff_update = (self.control_counter & (CTRL_STRIDE - 1)) == 0;
            self.control_counter = self.control_counter.wrapping_add(1);

            if ms_mode {
                let mut m = (l + r) * SQRT_1_2;
                let mut s = (l - r) * SQRT_1_2;

                for b in &mut self.bands {
                    if !b.on {
                        continue;
                    }
                    // Dynamic detector feed according to band placement
                    if b.dyn_range_db.abs() > 0.01 && b.kind.supports_gain() {
                        let det_in = match b.placement {
                            BandPlacement::Stereo => 0.5 * (m + s),
                            BandPlacement::Mid | BandPlacement::Left => m,
                            BandPlacement::Side | BandPlacement::Right => s,
                        };
                        let bp = b.det_flt.tick(det_in).abs();
                        let c = if bp > b.det_env { att_c } else { rel_c };
                        b.det_env = flush_denormal(c * b.det_env + (1.0 - c) * bp);
                        if do_coeff_update {
                            let env_db = lin_to_db(b.det_env);
                            let over = env_db - b.dyn_thresh_db;
                            let target_dyn = if over > 0.0 {
                                (over / 12.0).clamp(0.0, 1.0) * b.dyn_range_db
                            } else {
                                0.0
                            };
                            b.live_dyn_gain_db = target_dyn;
                            let desired = (b.gain_db + b.live_dyn_gain_db).clamp(-24.0, 24.0);
                            if (desired - b.applied_gain_db).abs() > 0.04 {
                                b.update_filter(sr, voicing);
                            }
                        }
                    }

                    match b.placement {
                        BandPlacement::Stereo => {
                            m = b.flt_a.tick(m);
                            s = b.flt_b.tick(s);
                        }
                        BandPlacement::Mid | BandPlacement::Left => {
                            m = b.flt_a.tick(m);
                        }
                        BandPlacement::Side | BandPlacement::Right => {
                            s = b.flt_b.tick(s);
                        }
                    }
                }

                l = (m + s) * SQRT_1_2;
                r = (m - s) * SQRT_1_2;
            } else {
                for b in &mut self.bands {
                    if !b.on {
                        continue;
                    }
                    if b.dyn_range_db.abs() > 0.01 && b.kind.supports_gain() {
                        let det_in = match b.placement {
                            BandPlacement::Stereo => 0.5 * (l + r),
                            BandPlacement::Left => l,
                            BandPlacement::Right => r,
                            BandPlacement::Mid => (l + r) * SQRT_1_2,
                            BandPlacement::Side => (l - r) * SQRT_1_2,
                        };
                        let bp = b.det_flt.tick(det_in).abs();
                        let c = if bp > b.det_env { att_c } else { rel_c };
                        b.det_env = flush_denormal(c * b.det_env + (1.0 - c) * bp);
                        if do_coeff_update {
                            let env_db = lin_to_db(b.det_env);
                            let over = env_db - b.dyn_thresh_db;
                            let target_dyn = if over > 0.0 {
                                (over / 12.0).clamp(0.0, 1.0) * b.dyn_range_db
                            } else {
                                0.0
                            };
                            b.live_dyn_gain_db = target_dyn;
                            let desired = (b.gain_db + b.live_dyn_gain_db).clamp(-24.0, 24.0);
                            if (desired - b.applied_gain_db).abs() > 0.04 {
                                b.update_filter(sr, voicing);
                            }
                        }
                    }

                    match b.placement {
                        BandPlacement::Stereo => {
                            l = b.flt_a.tick(l);
                            r = b.flt_b.tick(r);
                        }
                        BandPlacement::Left => {
                            l = b.flt_a.tick(l);
                        }
                        BandPlacement::Right => {
                            r = b.flt_b.tick(r);
                        }
                        BandPlacement::Mid => {
                            let m = b.flt_a.tick((l + r) * SQRT_1_2);
                            let s = (l - r) * SQRT_1_2;
                            l = (m + s) * SQRT_1_2;
                            r = (m - s) * SQRT_1_2;
                        }
                        BandPlacement::Side => {
                            let m = (l + r) * SQRT_1_2;
                            let s = b.flt_b.tick((l - r) * SQRT_1_2);
                            l = (m + s) * SQRT_1_2;
                            r = (m - s) * SQRT_1_2;
                        }
                    }
                }
            }

            let out_g = self.output_gain_sm.next();
            let mut dc_l = self.dc_l;
            let mut dc_r = self.dc_r;
            l = self.apply_voicing(l * out_g, &mut dc_l);
            r = self.apply_voicing(r * out_g, &mut dc_r);
            self.dc_l = dc_l;
            self.dc_r = dc_r;

            left[i] = 8.0 * fast_tanh(l * 0.125);
            right[i] = 8.0 * fast_tanh(r * 0.125);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::f32::consts::PI;

    #[test]
    fn eq_frequency_response_matches_boost_and_cut() {
        let sr = 48000.0;
        let mut eq = DynamicEq::new(sr);

        // Default response should be completely flat (0 dB across 20 Hz..20 kHz)
        let mut flat_curve = [0.0_f32; 128];
        eq.fill_response_curve(&mut flat_curve);
        for (i, &db) in flat_curve.iter().enumerate() {
            assert!(
                db.abs() < 0.05,
                "default EQ curve should be flat, bin {} = {} dB",
                i,
                db
            );
        }

        // Boost band 3 (1000 Hz) by +6 dB (norm = (6+18)/36 = 2/3)
        let f_1k = freq_to_norm(1000.0);
        assert!(eq.set_band_param(3, "type", BandKind::Bell.to_norm()));
        assert!(eq.set_band_param(3, "freq", f_1k));
        assert!(eq.set_band_param(3, "gain", (6.0 + 18.0) / 36.0));
        assert!(eq.set_band_param(3, "q", 0.4));

        // Verify curve peak near 1 kHz is ~ +6 dB
        let mut curve = [0.0_f32; 128];
        eq.fill_response_curve(&mut curve);
        let idx_1k = ((freq_to_norm(1000.0) * 127.0).round() as usize).min(127);
        assert!(
            (curve[idx_1k] - 6.0).abs() < 0.4,
            "expected ~+6 dB at 1 kHz, got {} dB",
            curve[idx_1k]
        );

        // Verify actual audio processing matches +6 dB (~2.0x) at 1 kHz
        let n = 4096;
        let mut l: Vec<f32> = (0..n)
            .map(|i| 0.2 * (2.0 * PI * 1000.0 * i as f32 / sr).sin())
            .collect();
        let mut r = l.clone();
        eq.process(&mut l, &mut r);

        let rms_out: f32 =
            (l[n / 2..].iter().map(|x| x * x).sum::<f32>() / (n / 2) as f32).sqrt();
        let rms_in = 0.2 * core::f32::consts::FRAC_1_SQRT_2;
        let measured_db = lin_to_db(rms_out / rms_in);
        assert!(
            (measured_db - 6.0).abs() < 0.35,
            "measured 1 kHz audio gain should be ~+6.0 dB, got {} dB",
            measured_db
        );
    }

    #[test]
    fn dynamic_band_modulates_gain_when_energy_exceeds_threshold() {
        let sr = 48000.0;
        let mut eq = DynamicEq::new(sr);

        // Configure band 4 at 1800 Hz with 0 dB static gain, -12 dB dynamic cut, -24 dB threshold
        assert!(eq.set_control("b4_type", BandKind::Bell.to_norm()));
        assert!(eq.set_control("b4_freq", freq_to_norm(1800.0)));
        assert!(eq.set_control("b4_gain", 0.5)); // 0 dB static
        assert!(eq.set_control("b4_dyn", 0.0)); // -12 dB dynamic range
        assert!(eq.set_control("b4_thresh", 0.5)); // -24 dB threshold

        // Feed a loud 1800 Hz sine (-6 dBFS -> well above -24 dB threshold)
        let n = 4800;
        let mut l: Vec<f32> = (0..n)
            .map(|i| 0.5 * (2.0 * PI * 1800.0 * i as f32 / sr).sin())
            .collect();
        let mut r = l.clone();
        eq.process(&mut l, &mut r);

        let dyn_gain = eq.band_dynamic_gain_db(4);
        assert!(
            dyn_gain < -6.0,
            "expected dynamic cut > 6 dB on loud 1800 Hz signal, got {} dB",
            dyn_gain
        );

        // Response curve should reflect the live dynamic dip around 1800 Hz
        let mut curve = [0.0_f32; 128];
        eq.fill_response_curve(&mut curve);
        let idx_1800 = ((freq_to_norm(1800.0) * 127.0).round() as usize).min(127);
        assert!(
            curve[idx_1800] < -6.0,
            "response curve should include live dynamic dip at 1800 Hz, got {} dB",
            curve[idx_1800]
        );

        // Audio tail should be attenuated relative to input
        let rms_out: f32 =
            (l[n / 2..].iter().map(|x| x * x).sum::<f32>() / (n / 2) as f32).sqrt();
        let rms_in = 0.5 * core::f32::consts::FRAC_1_SQRT_2;
        assert!(
            rms_out < rms_in * 0.55,
            "dynamic EQ should attenuate loud 1800 Hz band: out={} vs in={}",
            rms_out,
            rms_in
        );
    }

    #[test]
    fn controls_table_and_get_set_roundtrip() {
        let mut eq = DynamicEq::new(44100.0);
        assert_eq!(eq.controls().len(), 4 + NUM_BANDS * 8);
        assert!(eq.set_control("b7_gain", 0.75));
        assert!((eq.get_control("b7_gain").unwrap() - 0.75).abs() < 1e-6);
        assert!(eq.set_control("voicing", EqVoicing::PultecTube.to_norm()));
        assert!((eq.get_control("voicing").unwrap() - 0.5).abs() < 1e-6);
        assert!(!eq.set_control("b9_gain", 0.5));
        assert_eq!(eq.get_control("b9_gain"), None);
    }

    #[test]
    fn match_spectral_profile_reduces_tilted_noise_mae_over_60_percent() {
        let sr = 48000.0;
        let n = 32768;

        // Generate deterministic broadband pink noise and apply a pronounced spectral tilt
        // (muddy bass boost + dark high-end roll-off) as the source signal.
        let (mut src_l, mut src_r) = crate::profiler::generate_test_signal(n, sr);
        let mut tilt_lp_l = Biquad::bypass();
        let mut tilt_lp_r = Biquad::bypass();
        tilt_lp_l.set_params(BiquadKind::HighShelf, 2500.0, 0.8, -8.0, sr);
        tilt_lp_r.set_params(BiquadKind::HighShelf, 2500.0, 0.8, -8.0, sr);
        let mut tilt_lo_l = Biquad::bypass();
        let mut tilt_lo_r = Biquad::bypass();
        tilt_lo_l.set_params(BiquadKind::LowShelf, 180.0, 0.8, 7.0, sr);
        tilt_lo_r.set_params(BiquadKind::LowShelf, 180.0, 0.8, 7.0, sr);

        for i in 0..n {
            src_l[i] = tilt_lp_l.tick(tilt_lo_l.tick(src_l[i]));
            src_r[i] = tilt_lp_r.tick(tilt_lo_r.tick(src_r[i]));
        }

        let source_prof = crate::profiler::analyze_stereo(&src_l, &src_r, sr);
        // Reference target: bright studio curve (shifted by +6 dB to test level-neutrality)
        let mut target_db = crate::profiler::genre_target_curve("Funk / Disco");
        for v in &mut target_db {
            *v += 6.0;
        }

        let mae_before = crate::profiler::spectral_error_db(&source_prof.band_db, &target_db);
        assert!(
            mae_before > 4.0,
            "tilted source should have significant initial MAE, got {:.2} dB",
            mae_before
        );

        let mut eq = DynamicEq::new(sr);
        eq.match_spectral_profile(&source_prof.band_db, &target_db, 1.0);

        // Verify band configuration (types, centers, gains clamped to [-12, +12], Q in 1.0..=1.2)
        for i in 0..NUM_BANDS {
            let b = &eq.bands[i];
            assert!(b.on);
            assert!((b.freq_hz - crate::profiler::BAND_FREQS[i]).abs() < 1e-3);
            assert!(b.gain_db.is_finite() && (-12.0..=12.0).contains(&b.gain_db));
            assert!((1.0..=1.2).contains(&b.q));
        }
        assert_eq!(eq.bands[0].kind, BandKind::LowShelf);
        for i in 1..7 {
            assert_eq!(eq.bands[i].kind, BandKind::Bell);
        }
        assert_eq!(eq.bands[7].kind, BandKind::HighShelf);

        // Process the tilted signal through the matched EQ
        let mut out_l = src_l.clone();
        let mut out_r = src_r.clone();
        eq.process(&mut out_l, &mut out_r);
        assert!(out_l.iter().all(|x| x.is_finite()));
        assert!(out_r.iter().all(|x| x.is_finite()));

        let matched_prof = crate::profiler::analyze_stereo(&out_l, &out_r, sr);
        let mae_after = crate::profiler::spectral_error_db(&matched_prof.band_db, &target_db);
        let reduction_pct = ((mae_before - mae_after) / mae_before) * 100.0;

        assert!(
            reduction_pct > 60.0,
            "expected >60% spectral MAE reduction, got {:.1}% (before={:.2} dB, after={:.2} dB)",
            reduction_pct,
            mae_before,
            mae_after
        );
    }

    #[test]
    fn linear_phase_eq_zero_phase_distortion_and_impulse_symmetry() {
        let sr = 48000.0_f32;
        let mut eq = DynamicEq::new(sr);
        assert!(!eq.linear_phase());
        assert_eq!(eq.latency_samples(), 0);

        // Configure an asymmetric multi-band EQ curve (+6 dB bell at 1 kHz, -4 dB high shelf at 8 kHz)
        assert!(eq.set_band_param(3, "type", BandKind::Bell.to_norm()));
        assert!(eq.set_band_param(3, "freq", freq_to_norm(1000.0)));
        assert!(eq.set_band_param(3, "gain", gain_db_to_norm(6.0)));
        assert!(eq.set_band_param(3, "q", q_to_norm(1.2)));
        assert!(eq.set_band_param(7, "type", BandKind::HighShelf.to_norm()));
        assert!(eq.set_band_param(7, "freq", freq_to_norm(8000.0)));
        assert!(eq.set_band_param(7, "gain", gain_db_to_norm(-4.0)));

        eq.set_linear_phase(true);
        assert!(eq.linear_phase());
        let delay = eq.latency_samples();
        assert_eq!(delay, LP_FIR_HALF);

        // 1. Feed a unit-scaled impulse (0.25 at sample 0) and verify exact time-domain symmetry
        //    around the group delay `delay`: h[delay - k] == h[delay + k] (exact linear phase).
        let n = LP_FIR_TAPS + 16;
        let mut l = vec![0.0_f32; n];
        l[0] = 0.25;
        let mut r = l.clone();
        eq.process(&mut l, &mut r);

        assert!(l.iter().all(|x| x.is_finite()));
        assert!(l[delay] > 0.15, "center tap at group delay should carry main peak, got {}", l[delay]);
        for k in 1..=delay {
            let diff = (l[delay - k] - l[delay + k]).abs();
            assert!(
                diff < 1e-6,
                "impulse asymmetry at offset {k}: h[M-{k}]={} vs h[M+{k}]={} (diff={diff})",
                l[delay - k],
                l[delay + k]
            );
        }

        // 2. Verify zero phase distortion across passband frequencies (DFT imaginary part relative
        //    to center tap `delay` is identically 0 for any symmetric real impulse).
        for &freq in &[250.0_f64, 1000.0, 3500.0, 8000.0, 12000.0] {
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for (i, &h) in l.iter().take(LP_FIR_TAPS).enumerate() {
                let offset = i as f64 - delay as f64;
                let ang = 2.0 * core::f64::consts::PI * freq * offset / sr as f64;
                re += (h as f64) * ang.cos();
                im -= (h as f64) * ang.sin();
            }
            let phase_rad = im.atan2(re).abs();
            assert!(
                phase_rad < 1e-5,
                "expected zero phase distortion at {freq} Hz, got {phase_rad} rad"
            );
        }

        // 3. Verify magnitude response matches +6 dB boost at 1 kHz in linear-phase mode
        eq.reset();
        let n_sine = 4096usize;
        let mut sl: Vec<f32> = (0..n_sine)
            .map(|i| 0.2 * (2.0 * PI * 1000.0 * i as f32 / sr).sin())
            .collect();
        let mut sr_buf = sl.clone();
        eq.process(&mut sl, &mut sr_buf);
        let rms_out: f32 =
            (sl[n_sine / 2..].iter().map(|x| x * x).sum::<f32>() / (n_sine / 2) as f32).sqrt();
        let rms_in = 0.2 * core::f32::consts::FRAC_1_SQRT_2;
        let measured_db = lin_to_db(rms_out / rms_in);
        assert!(
            (measured_db - 6.0).abs() < 0.6,
            "expected ~+6 dB at 1 kHz in linear-phase mode, got {measured_db:.2} dB"
        );
    }
}
