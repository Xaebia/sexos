//! Project SYMP — SYMP Synchronous-Wave (SMS) + Physical Articulation Engine.
//!
//! Architecture (Julius O. Smith & Xavier Serra SMS):
//!   1. 48-Harmonic Phase-Synchronous Bank computed with ONE `sin/cos` per sample
//!      via Chebyshev angle-addition recurrence (`s_k = 2*cos(phi)*s_{k-1} - s_{k-2}`).
//!      Zero aliasing (automatically skips harmonics above 0.92 * Nyquist).
//!   2. Stationary 64-bin Log-Frequency Acoustic Formant Envelope `E(f_k, CC11)` extracted
//!      from real CC0 public-domain acoustic studio recordings (Versilian VCSL).
//!      Harmonics glide smoothly across stationary body/bell formants during vibrato,
//!      pitch-bend, and legato slurs — impossible with static sample playback!
//!   3. 16-Band ZDF-SVF Shaped Residual Breath/Reed Noise Bank matching the real HPSS
//!      noise spectrum, dynamically coupled to CC11, tongued attacks, and 28 Hz growl.
//!   4. Zero external dependencies, zero heap allocations in `process()`, bit-deterministic.

#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{PI, TAU};

use symp_model::{
    midi_note_to_hz, CurveMap, ParamId, ParamValues, SympEvent, SympEventKind,
};

use crate::rng::DetRng;
use crate::smoother::{ParamBank, Smoother};
use crate::space::{soft_limit, FdnSpace};

pub const ENV_BINS: usize = 64;
pub const ENV_FMIN: f32 = 80.0;
pub const ENV_FMAX: f32 = 12_000.0;
pub const NOISE_BANDS: usize = 16;
const MAX_HARMONICS: usize = 48;

#[derive(Debug, Clone, Copy)]
pub struct SmsModelData {
    pub env_pp: [f32; ENV_BINS],
    pub env_mf: [f32; ENV_BINS],
    pub env_ff: [f32; ENV_BINS],
    pub noise_pp: [f32; NOISE_BANDS],
    pub noise_mf: [f32; NOISE_BANDS],
    pub noise_ff: [f32; NOISE_BANDS],
    pub noise_ratio_pp: f32,
    pub noise_ratio_mf: f32,
    pub noise_ratio_ff: f32,
}

/// Real Tenor Saxophone acoustic formant & breath-noise model extracted from CC0
/// Versilian Community Sample Library (VCSL) studio Non-Vibrato recordings.
/// Zero audio samples stored — only smooth 64-bin harmonic & 16-band residual envelopes.
pub const TENOR_SAX_MODEL: SmsModelData = SmsModelData {
    env_pp: [
        0.16124, 0.17095, 0.18125, 0.19217, 0.20374, 0.21601, 0.22902, 0.24282,
        0.25744, 0.27295, 0.28939, 0.30682, 0.32530, 0.34490, 0.36567, 0.38918,
        0.42980, 0.47465, 0.52419, 0.57889, 0.63930, 0.70602, 0.77970, 0.86107,
        0.77237, 0.49261, 0.31419, 0.20039, 0.12781, 0.08114, 0.05090, 0.03193,
        0.02003, 0.01932, 0.02317, 0.02780, 0.03058, 0.03315, 0.03044, 0.02460,
        0.01967, 0.01562, 0.02234, 0.01608, 0.00557, 0.00323, 0.00410, 0.00894,
        0.00336, 0.00484, 0.00285, 0.00216, 0.00178, 0.00090, 0.00033, 0.00050,
        0.00025, 0.00025, 0.00025, 0.00025, 0.00025, 0.00025, 0.00025, 0.00025,
    ],
    env_mf: [
        0.34768, 0.36286, 0.37870, 0.39523, 0.41248, 0.43049, 0.44928, 0.46889,
        0.48936, 0.51072, 0.53302, 0.55629, 0.58057, 0.60591, 0.63236, 0.65997,
        0.68878, 0.71884, 0.75022, 0.78297, 0.81715, 0.85282, 0.89005, 0.92890,
        0.88573, 0.72912, 0.60020, 0.49407, 0.40671, 0.33480, 0.27560, 0.22687,
        0.18675, 0.17815, 0.18301, 0.18800, 0.19314, 0.19841, 0.17979, 0.14806,
        0.12193, 0.10042, 0.08657, 0.07482, 0.06310, 0.04608, 0.03366, 0.03543,
        0.03975, 0.02382, 0.01559, 0.01646, 0.02318, 0.02929, 0.02257, 0.00898,
        0.00628, 0.00370, 0.00195, 0.00380, 0.00276, 0.00304, 0.00220, 0.00185,
    ],
    env_ff: [
        0.24527, 0.26005, 0.27571, 0.29232, 0.30993, 0.32860, 0.34840, 0.36939,
        0.39164, 0.41523, 0.44025, 0.46677, 0.49489, 0.52470, 0.55631, 0.58737,
        0.59679, 0.60636, 0.61608, 0.62596, 0.63599, 0.64619, 0.65655, 0.66708,
        0.58997, 0.41723, 0.29508, 0.20868, 0.14758, 0.12463, 0.16427, 0.21652,
        0.28538, 0.25753, 0.19249, 0.14387, 0.10508, 0.07646, 0.07708, 0.09937,
        0.14112, 0.21205, 0.09389, 0.04804, 0.03178, 0.02460, 0.03689, 0.02167,
        0.02488, 0.00633, 0.00903, 0.01500, 0.01047, 0.00577, 0.01043, 0.00873,
        0.00347, 0.00078, 0.00058, 0.00089, 0.00176, 0.00284, 0.00025, 0.00025,
    ],
    noise_pp: [
        0.32407, 0.60660, 0.53510, 0.25714, 0.18221, 0.15476, 0.15345, 0.18200,
        0.16914, 0.11420, 0.08817, 0.06694, 0.05853, 0.04883, 0.02684, 0.01736,
    ],
    noise_mf: [
        0.36039, 0.65963, 0.49513, 0.24198, 0.21106, 0.12367, 0.13996, 0.09613,
        0.08478, 0.11144, 0.09555, 0.07440, 0.06576, 0.05738, 0.02443, 0.01186,
    ],
    noise_ff: [
        0.49005, 0.51932, 0.43675, 0.30022, 0.26234, 0.20340, 0.19894, 0.15806,
        0.12554, 0.07202, 0.06664, 0.06790, 0.05022, 0.03606, 0.02183, 0.01494,
    ],
    noise_ratio_pp: 0.0140,
    noise_ratio_mf: 0.0104,
    noise_ratio_ff: 0.0143,
};

/// 16-band Mel-spaced ZDF-SVF noise shaper (pre-computed coefficients, zero alloc).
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
        let fmin = 120.0_f32;
        let fmax = 10_000.0_f32.min(sample_rate * 0.42);
        let log_min = fmin.ln();
        let log_max = fmax.ln();
        for b in 0..NOISE_BANDS {
            let frac = b as f32 / (NOISE_BANDS - 1) as f32;
            let fc = (log_min + frac * (log_max - log_min)).exp();
            let q = 3.2;
            let g = (PI * fc / sample_rate).tan();
            let k = 1.0 / q;
            let a1 = 1.0 / (1.0 + g * (g + k));
            bank.a1[b] = a1;
            bank.a2[b] = g * a1;
            bank.a3[b] = g * g * a1;
            bank.k[b] = k;
        }
        bank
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

/// SYMP Synchronous-Wave Solo Instrument Voice.
#[derive(Clone)]
pub struct SmsVoice {
    sample_rate: f32,
    model: SmsModelData,
    rng: DetRng,
    noise_bank: NoiseFilterBank,

    // Pre-computed log-frequency lookup constants
    log_fmin: f32,
    inv_log_span: f32,

    // Continuous phase & articulation state
    phase: f32,
    active_note: Option<u8>,
    target_midi: f32,
    pitch_smoother: Smoother,
    pitch_bend_semitones: f32,
    scoop_env: f32,
    tongue_chiff_env: f32,
    legato_dip_env: f32,
    key_click_env: f32,
    key_click_lp: f32,
    vibrato_phase: f32,
    vibrato_onset: f32,
    growl_phase: f32,
    human_drift_lp: f32,
    breath_env: Smoother,
    note_velocity: f32,

    // Cached harmonic amplitudes updated smoothly every sample
    cached_noise_w: [f32; NOISE_BANDS],
}

impl SmsVoice {
    pub fn new(sample_rate: f32, model: SmsModelData, seed: u64) -> Self {
        let log_fmin = ENV_FMIN.ln();
        let inv_log_span = (ENV_BINS - 1) as f32 / (ENV_FMAX.ln() - log_fmin);
        Self {
            sample_rate,
            model,
            rng: DetRng::new(seed),
            noise_bank: NoiseFilterBank::new(sample_rate),
            log_fmin,
            inv_log_span,
            phase: 0.0,
            active_note: None,
            target_midi: 62.0,
            pitch_smoother: Smoother::new(62.0, 20.0, sample_rate),
            pitch_bend_semitones: 0.0,
            scoop_env: 0.0,
            tongue_chiff_env: 0.0,
            legato_dip_env: 0.0,
            key_click_env: 0.0,
            key_click_lp: 0.0,
            vibrato_phase: 0.0,
            vibrato_onset: 0.0,
            growl_phase: 0.0,
            human_drift_lp: 0.0,
            breath_env: Smoother::new(0.0, 28.0, sample_rate),
            note_velocity: 0.8,
            cached_noise_w: model.noise_mf,
        }
    }

    pub fn reset(&mut self) {
        self.noise_bank.clear();
        self.phase = 0.0;
        self.active_note = None;
        self.breath_env.reset(0.0);
        self.scoop_env = 0.0;
        self.tongue_chiff_env = 0.0;
        self.legato_dip_env = 0.0;
        self.key_click_env = 0.0;
        self.key_click_lp = 0.0;
        self.vibrato_onset = 0.0;
    }

    pub fn note_on(&mut self, note: u8, velocity: f32, portamento_ms: f32) {
        let was_active = self.active_note.is_some();
        self.active_note = Some(note);
        self.target_midi = note as f32;
        self.note_velocity = velocity.clamp(0.05, 1.0);
        self.key_click_env = 1.0;

        if was_active {
            // Smooth legato transition with subtle breath dip
            self.pitch_smoother
                .set_time_ms(portamento_ms.max(16.0), self.sample_rate);
            self.pitch_smoother.set_target(self.target_midi);
            self.legato_dip_env = 1.0;
            self.tongue_chiff_env = 0.25;
            self.vibrato_onset *= 0.45;
        } else {
            // Fresh tongued jazz attack: subtle jaw scoop + breath chiff
            self.pitch_smoother.reset(self.target_midi);
            self.scoop_env = 1.0;
            self.tongue_chiff_env = 1.0;
            self.legato_dip_env = 0.0;
            self.vibrato_onset = 0.0;
            let attack_ms = 48.0 - 32.0 * self.note_velocity;
            self.breath_env
                .set_time_ms(attack_ms.max(10.0), self.sample_rate);
        }
        self.breath_env.set_target(1.0);
    }

    pub fn note_off(&mut self, note: u8) {
        if self.active_note == Some(note) {
            self.active_note = None;
            self.breath_env.set_time_ms(40.0, self.sample_rate);
            self.breath_env.set_target(0.0);
        }
    }

    pub fn set_pitch_bend(&mut self, semitones: f32) {
        self.pitch_bend_semitones = semitones.clamp(-24.0, 24.0);
    }

    /// Evaluate the stationary measured body/bell harmonic formant envelope at frequency `f_hz`
    /// and continuous dynamic `dyn_level` in `[0.0, 1.0]` (`0 = pp`, `0.5 = mf`, `1.0 = ff`).
    #[inline]
    fn sample_envelope(&self, f_hz: f32, dyn_level: f32) -> f32 {
        let pos = ((f_hz.max(ENV_FMIN).ln() - self.log_fmin) * self.inv_log_span)
            .clamp(0.0, (ENV_BINS - 2) as f32);
        let idx = pos as usize;
        let frac = pos - idx as f32;

        let (e0, e1) = if dyn_level <= 0.5 {
            let t = dyn_level * 2.0;
            let a0 = self.model.env_pp[idx] + t * (self.model.env_mf[idx] - self.model.env_pp[idx]);
            let a1 = self.model.env_pp[idx + 1]
                + t * (self.model.env_mf[idx + 1] - self.model.env_pp[idx + 1]);
            (a0, a1)
        } else {
            let t = (dyn_level - 0.5) * 2.0;
            let a0 = self.model.env_mf[idx] + t * (self.model.env_ff[idx] - self.model.env_mf[idx]);
            let a1 = self.model.env_mf[idx + 1]
                + t * (self.model.env_ff[idx + 1] - self.model.env_mf[idx + 1]);
            (a0, a1)
        };
        e0 + frac * (e1 - e0)
    }

    #[inline]
    pub fn process_sample(&mut self, params: &mut ParamBank, expr_curve: &CurveMap) -> f32 {
        let expr = expr_curve.map(params.next(ParamId::Expression));
        let breath_boost = params.next(ParamId::RosinNoise);
        let vib_depth = params.next(ParamId::VibratoDepth);
        let vib_rate = 3.8 + 2.8 * params.next(ParamId::VibratoRate);
        let growl_amt = params.next(ParamId::Dispersion);
        let body_size = params.next(ParamId::BodySize); // 0.5 = Tenor, 0.25 = Alto, 0.8 = Bari!

        let white = self.rng.next_bipolar();
        self.human_drift_lp += (1.5 / self.sample_rate) * (white - self.human_drift_lp);
        let human_drift = (self.human_drift_lp * 15.0).clamp(-1.0, 1.0);

        self.scoop_env *= 1.0 - (1.0 / (0.042 * self.sample_rate));
        self.tongue_chiff_env *= 1.0 - (1.0 / (0.025 * self.sample_rate));
        self.legato_dip_env *= 1.0 - (1.0 / (0.032 * self.sample_rate));
        self.key_click_env *= 1.0 - (1.0 / (0.004 * self.sample_rate));

        // Authentic Asymmetric Jaw Vibrato (delayed onset ~360 ms)
        if self.active_note.is_some() {
            self.vibrato_onset = (self.vibrato_onset + 1.0 / (0.36 * self.sample_rate)).min(1.0);
        } else {
            self.vibrato_onset = (self.vibrato_onset - 1.0 / (0.09 * self.sample_rate)).max(0.0);
        }
        self.vibrato_phase += (vib_rate + 0.20 * human_drift) / self.sample_rate;
        if self.vibrato_phase >= 1.0 {
            self.vibrato_phase -= 1.0;
        }
        let vib_wave = (self.vibrato_phase * TAU).sin();
        let vib_env = self.vibrato_onset * self.vibrato_onset;
        let vib_semi = (vib_wave - 0.28) * vib_depth * 0.22 * vib_env;

        // 28 Hz jazz throat growl (AM + slight harmonic roughness)
        self.growl_phase += (28.0 + 3.0 * human_drift) / self.sample_rate;
        if self.growl_phase >= 1.0 {
            self.growl_phase -= 1.0;
        }
        let growl_wave = (self.growl_phase * TAU).sin();
        let growl_mod = 1.0 - growl_amt * 0.26 * (0.5 + 0.5 * growl_wave);

        let scoop_semi = -0.24 * self.scoop_env;
        let midi_pitch =
            self.pitch_smoother.next() + self.pitch_bend_semitones + vib_semi + scoop_semi;
        let freq_hz = midi_note_to_hz(midi_pitch).clamp(55.0, 2400.0);

        self.phase += freq_hz / self.sample_rate;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
        }
        let phi = self.phase * TAU;

        let gate = self.breath_env.next();
        if gate < 1e-5 {
            return 0.0;
        }

        let legato_scale = 1.0 - 0.16 * self.legato_dip_env;
        let breath_am = 1.0 + 0.03 * human_drift + 0.05 * vib_wave * vib_depth * vib_env;
        let dyn_level = (expr * (0.45 + 0.55 * self.note_velocity) * legato_scale).clamp(0.0, 1.0);
        let amp_env = gate * (0.18 + 0.82 * dyn_level) * breath_am * growl_mod;

        // Body-size formant shift: 0.5 = 1.0x (Tenor), 0.2 = 1.24x (Alto), 0.85 = 0.72x (Baritone)
        let formant_scale = 1.40 - 0.80 * body_size;

        // ====================================================================
        // 48-Harmonic Phase-Synchronous Bank (1 sin/cos + Chebyshev recurrence!)
        // ====================================================================
        let c1 = phi.cos();
        let s1 = phi.sin();
        let two_c1 = 2.0 * c1;
        let nyquist_limit = self.sample_rate * 0.45;

        let mut s_prev2 = 0.0_f32; // sin(0 * phi)
        let mut s_prev1 = s1;      // sin(1 * phi)
        let mut harm_sum = 0.0_f32;

        // Harmonic 1
        let a1 = self.sample_envelope(freq_hz * formant_scale, dyn_level);
        harm_sum += a1 * s1;

        // Harmonics 2..=48
        for k in 2..=MAX_HARMONICS {
            let fk = freq_hz * k as f32;
            if fk >= nyquist_limit {
                break;
            }
            let s_k = two_c1 * s_prev1 - s_prev2;
            s_prev2 = s_prev1;
            s_prev1 = s_k;
            // Read stationary measured body formant at fk * formant_scale
            let a_k = self.sample_envelope(fk * formant_scale, dyn_level);
            // Gentle anti-alias taper near Nyquist
            let nyq_taper = ((nyquist_limit - fk) / 1500.0).clamp(0.0, 1.0);
            harm_sum += a_k * nyq_taper * s_k;
        }

        // ====================================================================
        // 16-Band Shaped Residual Breath/Reed Noise + Tongued Chiff + Key Click
        // ====================================================================
        for b in 0..NOISE_BANDS {
            self.cached_noise_w[b] = if dyn_level <= 0.5 {
                let t = dyn_level * 2.0;
                self.model.noise_pp[b] + t * (self.model.noise_mf[b] - self.model.noise_pp[b])
            } else {
                let t = (dyn_level - 0.5) * 2.0;
                self.model.noise_mf[b] + t * (self.model.noise_ff[b] - self.model.noise_mf[b])
            };
        }
        let base_nr = if dyn_level <= 0.5 {
            let t = dyn_level * 2.0;
            self.model.noise_ratio_pp + t * (self.model.noise_ratio_mf - self.model.noise_ratio_pp)
        } else {
            let t = (dyn_level - 0.5) * 2.0;
            self.model.noise_ratio_mf + t * (self.model.noise_ratio_ff - self.model.noise_ratio_mf)
        };

        let shaped_noise = self.noise_bank.process(white, &self.cached_noise_w);
        // Sub-tone air is slightly more audible at pp, plus crisp tongued "ta" attack chiff
        let noise_gain =
            base_nr * (1.2 + 2.4 * breath_boost) * (1.35 - 0.5 * dyn_level) + 0.08 * self.tongue_chiff_env;

        self.key_click_lp += 0.16 * (white * self.key_click_env - self.key_click_lp);
        let key_click = self.key_click_lp * 0.022;

        let out = (harm_sum * 0.42 + shaped_noise * noise_gain * 1.8) * amp_env + key_click;
        if out.is_finite() {
            out
        } else {
            self.reset();
            0.0
        }
    }
}

/// Top-level SYMP SMS Engine wrapper with integrated FDN Space (zero-alloc `process`).
#[derive(Clone)]
pub struct SmsEngine {
    params: ParamBank,
    expr_curve: CurveMap,
    voice: SmsVoice,
    space: FdnSpace,
}

impl SmsEngine {
    pub fn tenor_sax(sample_rate: f32) -> Self {
        let mut initial = ParamValues::default();
        initial.set(ParamId::Expression, 0.72);
        initial.set(ParamId::RosinNoise, 0.30);  // Sub-tone breathiness
        initial.set(ParamId::VibratoDepth, 0.26);
        initial.set(ParamId::VibratoRate, 0.44);
        initial.set(ParamId::BodySize, 0.50);    // 1.0x Tenor Sax
        initial.set(ParamId::Dispersion, 0.06);  // Subtle throat growl
        initial.set(ParamId::RoomMix, 0.24);
        initial.set(ParamId::MasterGain, 0.80);
        Self {
            params: ParamBank::new(&initial, sample_rate),
            expr_curve: CurveMap {
                gamma: 1.05,
                min_out: 0.0,
                max_out: 1.0,
            },
            voice: SmsVoice::new(sample_rate, TENOR_SAX_MODEL, 0x534D_5353_0001_0001),
            space: FdnSpace::new(sample_rate),
        }
    }

    pub fn alto_sax(sample_rate: f32) -> Self {
        let mut eng = Self::tenor_sax(sample_rate);
        eng.params.set_target(ParamId::BodySize, 0.24); // Shift formants up to Alto Sax!
        eng
    }

    #[inline]
    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => {
                let port_ms = self.params.current(ParamId::PortamentoMs) * 180.0;
                self.voice.note_on(note, velocity, port_ms);
            }
            SympEventKind::NoteOff { note } => self.voice.note_off(note),
            SympEventKind::PitchBend { semitones } => self.voice.set_pitch_bend(semitones),
            SympEventKind::ControlChange { cc, value } => match cc {
                1 => self.params.set_target(ParamId::VibratoDepth, value),
                2 | 11 => self.params.set_target(ParamId::Expression, value),
                74 => self.params.set_target(ParamId::Dispersion, value),
                _ => {}
            },
            SympEventKind::ChannelPressure { pressure } => {
                self.params.set_target(ParamId::Dispersion, pressure);
            }
            SympEventKind::ParamSet { id, norm } => self.params.set_target(id, norm),
            _ => {}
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

            let mono = self.voice.process_sample(&mut self.params, &self.expr_curve);
            let room_mix = self.params.next(ParamId::RoomMix);
            let master_norm = self.params.next(ParamId::MasterGain);
            let master_db = -24.0 + 30.0 * master_norm;
            let master_lin = 10.0_f32.powf(master_db * 0.05);

            let (wet_l, wet_r) = self.space.process(mono);
            let dry_gain = 1.0 - room_mix * 0.36;
            out_l[i] = soft_limit((mono * dry_gain + wet_l * room_mix) * master_lin);
            out_r[i] = soft_limit((mono * dry_gain + wet_r * room_mix) * master_lin);
        }

        while ev_idx < events.len() {
            self.handle_event(events[ev_idx].kind);
            ev_idx += 1;
        }
    }
}
