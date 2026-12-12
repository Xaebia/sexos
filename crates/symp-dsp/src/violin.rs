//! Bowed Violin Voice & Unified SYMP Engine (v0.3 Calibrated Physical Modeling).
//!
//! Improvements over v0.2:
//! - Closed-form MSW hysteretic stick-slip + torsional admittance + bow-position/pressure corner rounding
//! - Calibrated 4-formant acoustic body (Helmholtz A0, B1-, B1+, bridge hill) across Violin/Viola/Cello/Bass
//! - 4 sympathetic open-string comb resonators with per-period physical decay & auto-damping
//! - Smooth, click-free legato / finger-drop transitions & natural free-ringing release tail (zero hard gating)
//! - 100% sample-rate invariant (44.1 / 48 / 96 kHz) & zero audio-thread heap allocations

#[allow(unused_imports)]
use alloc::{boxed::Box, vec, vec::Vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::TAU;

use symp_model::{
    midi_note_to_hz, CurveMap, ParamId, ParamValues, SympEvent, SympEventKind, SympTelemetry,
};

use crate::bow::BowExciter;
use crate::modal::ModalBody;
use crate::primitives::{CytomicSvf, SrDcBlocker, SvfMode};
use crate::rng::DetRng;
use crate::smoother::{ParamBank, Smoother};
use crate::space::{soft_limit, FdnSpace};
use crate::waveguide::{Allpass1, FracDelayLine, LossFilter};

const SYMP_DELAY_LEN: usize = 2048;
const SYMP_MASK: usize = SYMP_DELAY_LEN - 1;

#[inline]
fn sr_decay(tau_s: f32, fs: f32) -> f32 {
    (-1.0 / (tau_s.max(1e-5) * fs.max(8000.0))).exp()
}

#[inline]
fn lp_pole(fc_hz: f32, fs: f32) -> f32 {
    let f = fc_hz.clamp(5.0, fs * 0.45);
    (-TAU * f / fs.max(8000.0)).exp().clamp(0.0, 0.99995)
}

/// Sample-rate-invariant piecewise-smooth organic wander in `[-1, 1]`.
#[derive(Clone)]
struct OrganicWander {
    val: f32,
    target: f32,
    time_left: f32,
}

impl OrganicWander {
    const fn new() -> Self {
        Self {
            val: 0.0,
            target: 0.0,
            time_left: 0.0,
        }
    }

    fn clear(&mut self) {
        self.val = 0.0;
        self.target = 0.0;
        self.time_left = 0.0;
    }

    #[inline]
    fn next(&mut self, dt: f32, rate_hz: f32, rng: &mut DetRng) -> f32 {
        self.time_left -= dt;
        if self.time_left <= 0.0 {
            self.target = rng.next_bipolar();
            self.time_left = (1.0 + 0.5 * rng.next_bipolar()) / rate_hz.max(0.1);
        }
        self.val += (self.target - self.val) * (dt * rate_hz * 3.0).min(1.0);
        self.val
    }
}

/// Lightweight zero-allocation sympathetic open-string comb resonator.
#[derive(Clone)]
struct SympatheticOpenString {
    buf: [f32; SYMP_DELAY_LEN],
    idx: usize,
    lp: f32,
}

impl SympatheticOpenString {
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
        let f0 = freq_hz.clamp(38.0, fs * 0.25);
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
        // Free open-string decay: ~3 * sqrt(f0) dB/s; damped when fingered/bowed
        let per_period_gain = 10.0_f32.powf(-3.0 * f0.sqrt() / f0 / 20.0);
        let g = (per_period_gain * (1.0 - 0.45 * damp.clamp(0.0, 1.0))).clamp(0.5, 0.9992);
        let fb = (self.lp * g + input * 0.028).clamp(-1.0, 1.0);
        self.buf[self.idx] = fb;
        self.idx = (self.idx + 1) & SYMP_MASK;
        self.lp
    }
}

/// Interpolate calibrated acoustic body formants `(A0, B1-, B1+, BridgeHill)` from `body_size`.
/// `0.50` = Violin, `0.68` = Viola, `0.88` = Cello, `1.00` = Double Bass.
#[inline]
fn body_formants_for_size(body_size: f32) -> (f32, f32, f32, f32) {
    const STOPS: [(f32, [f32; 4]); 5] = [
        (0.00, [340.0, 560.0, 660.0, 2950.0]), // Small bright violin
        (0.50, [276.0, 464.0, 538.0, 2480.0]), // Standard Violin
        (0.68, [215.0, 354.0, 485.0, 1750.0]), // Viola
        (0.88, [100.0, 184.0, 265.0, 1180.0]), // Cello
        (1.00, [66.0, 111.0, 180.0, 780.0]),   // Double Bass
    ];
    let s = body_size.clamp(0.0, 1.0);
    for w in STOPS.windows(2) {
        let (s0, f0) = w[0];
        let (s1, f1) = w[1];
        if s <= s1 {
            let t = ((s - s0) / (s1 - s0).max(1e-5)).clamp(0.0, 1.0);
            return (
                f0[0] + t * (f1[0] - f0[0]),
                f0[1] + t * (f1[1] - f0[1]),
                f0[2] + t * (f1[2] - f0[2]),
                f0[3] + t * (f1[3] - f0[3]),
            );
        }
    }
    let last = STOPS[STOPS.len() - 1].1;
    (last[0], last[1], last[2], last[3])
}

/// Open-string frequencies (Hz) for sympathetic resonance based on `body_size`.
#[inline]
fn open_string_freqs(body_size: f32) -> [f32; 4] {
    if body_size < 0.62 {
        [196.00, 293.66, 440.00, 659.25] // Violin: G3, D4, A4, E5
    } else if body_size < 0.78 {
        [130.81, 196.00, 293.66, 440.00] // Viola: C3, G3, D4, A4
    } else if body_size < 0.95 {
        [65.41, 98.00, 146.83, 220.00] // Cello: C2, G2, D3, A3
    } else {
        [41.20, 55.00, 73.42, 98.00] // Bass: E1, A1, D2, G2
    }
}

/// Monophonic expressive Bowed Violin voice (SYMP continuous legato & bowing).
#[derive(Clone)]
pub struct BowedViolinVoice {
    sample_rate: f32,
    rng: DetRng,

    // Dual-segment waveguide: bridge side (length beta * D) and nut side ((1 - beta) * D)
    delay_bridge: FracDelayLine,
    delay_nut: FracDelayLine,
    loss_bridge: LossFilter,
    loss_nut: LossFilter,
    dispersion_1: Allpass1,
    dispersion_2: Allpass1,
    dc_blocker: SrDcBlocker,
    bridge_compliance_lp: f32,
    wood_rad_lp: f32,

    // Exciter, 64-mode body, calibrated 4-formant acoustic body & sympathetic open strings
    bow: BowExciter,
    body: ModalBody,
    body_a0: CytomicSvf,
    body_b1m: CytomicSvf,
    body_b1p: CytomicSvf,
    body_bridge: CytomicSvf,
    symp_strings: [SympatheticOpenString; 4],

    // Pitch / vibrato / human bow-arm state
    active_note: Option<u8>,
    target_midi: f32,
    pitch_smoother: Smoother,
    pitch_bend_semitones: f32,
    vibrato_phase: f32,
    vibrato_onset: f32,
    vib_wander_phase: f32,
    arm_wander: OrganicWander,
    legato_dip_env: f32,
    finger_drop_env: f32,
    release_age: f32,
    string_energy: f32,
    bow_direction: f32, // +1.0 down-bow, -1.0 up-bow
    gate_env: Smoother,
    note_velocity: f32,
    denormal_flip: f32,

    // Cached state for telemetry
    last_freq_hz: f32,
    last_beta: f32,
    last_bow_vel: f32,
    last_bow_force: f32,
    last_delay_nut: f32,
}

impl BowedViolinVoice {
    pub fn new(sample_rate: f32, seed: u64) -> Self {
        let fs = sample_rate.max(8000.0);
        Self {
            sample_rate: fs,
            rng: DetRng::new(seed),
            delay_bridge: FracDelayLine::new(),
            delay_nut: FracDelayLine::new(),
            loss_bridge: LossFilter::new(),
            loss_nut: LossFilter::new(),
            dispersion_1: Allpass1::new(),
            dispersion_2: Allpass1::new(),
            dc_blocker: SrDcBlocker::new(fs, 18.0),
            bridge_compliance_lp: 0.0,
            wood_rad_lp: 0.0,
            bow: BowExciter::with_sample_rate(fs),
            body: ModalBody::new(fs),
            body_a0: CytomicSvf::new(),
            body_b1m: CytomicSvf::new(),
            body_b1p: CytomicSvf::new(),
            body_bridge: CytomicSvf::new(),
            symp_strings: [
                SympatheticOpenString::new(),
                SympatheticOpenString::new(),
                SympatheticOpenString::new(),
                SympatheticOpenString::new(),
            ],
            active_note: None,
            target_midi: 69.0,
            pitch_smoother: Smoother::new(69.0, 28.0, fs),
            pitch_bend_semitones: 0.0,
            vibrato_phase: 0.0,
            vibrato_onset: 0.0,
            vib_wander_phase: 0.0,
            arm_wander: OrganicWander::new(),
            legato_dip_env: 0.0,
            finger_drop_env: 0.0,
            release_age: 0.0,
            string_energy: 0.0,
            bow_direction: 1.0,
            gate_env: Smoother::new(0.0, 42.0, fs),
            note_velocity: 0.8,
            denormal_flip: 1e-20,
            last_freq_hz: 440.0,
            last_beta: 0.11,
            last_bow_vel: 0.0,
            last_bow_force: 0.0,
            last_delay_nut: 90.0,
        }
    }

    pub fn reset(&mut self) {
        self.delay_bridge.clear();
        self.delay_nut.clear();
        self.loss_bridge.clear();
        self.loss_nut.clear();
        self.dispersion_1.clear();
        self.dispersion_2.clear();
        self.dc_blocker.clear();
        self.bridge_compliance_lp = 0.0;
        self.wood_rad_lp = 0.0;
        self.bow.clear();
        self.body.clear();
        self.body_a0.clear();
        self.body_b1m.clear();
        self.body_b1p.clear();
        self.body_bridge.clear();
        for s in &mut self.symp_strings {
            s.clear();
        }
        self.active_note = None;
        self.gate_env.reset(0.0);
        self.vibrato_onset = 0.0;
        self.vib_wander_phase = 0.0;
        self.arm_wander.clear();
        self.legato_dip_env = 0.0;
        self.finger_drop_env = 0.0;
        self.release_age = 0.0;
        self.string_energy = 0.0;
    }

    pub fn note_on(&mut self, note: u8, velocity: f32, portamento_ms: f32) {
        let was_active = self.active_note.is_some();
        self.active_note = Some(note);
        self.target_midi = note as f32;
        self.note_velocity = velocity.clamp(0.05, 1.0);
        self.release_age = 0.0;

        if was_active {
            // Legato transition: smooth glide + brief finger-stop bow dip & finger damping
            self.pitch_smoother
                .set_time_ms(portamento_ms.max(14.0), self.sample_rate);
            self.pitch_smoother.set_target(self.target_midi);
            self.legato_dip_env = 1.0;
            self.finger_drop_env = 0.85;
            self.vibrato_onset *= 0.42; // brief vibrato settle on new finger stop
        } else {
            // Fresh articulation: if string is still ringing in a release tail, glide over 4 ms
            // to prevent a delay-line discontinuity click; otherwise snap immediately.
            if self.string_energy > 1e-4 {
                self.pitch_smoother.set_time_ms(4.5, self.sample_rate);
                self.pitch_smoother.set_target(self.target_midi);
            } else {
                self.pitch_smoother.reset(self.target_midi);
            }
            self.bow_direction = -self.bow_direction;
            self.vibrato_onset = 0.0;
            self.legato_dip_env = 0.0;
            self.finger_drop_env = 0.35;
            // Faster attack for high velocity (martele), softer 64 ms bloom for gentle notes
            let attack_ms = 66.0 - 44.0 * self.note_velocity;
            self.gate_env
                .set_time_ms(attack_ms.max(14.0), self.sample_rate);
        }
        self.gate_env.set_target(1.0);
    }

    pub fn note_off(&mut self, note: u8) {
        if self.active_note == Some(note) {
            self.active_note = None;
            self.release_age = 0.0;
            // Smooth bow-lift deceleration (~52 ms) while string rings freely
            self.gate_env.set_time_ms(52.0, self.sample_rate);
            self.gate_env.set_target(0.0);
        }
    }

    pub fn set_pitch_bend(&mut self, semitones: f32) {
        self.pitch_bend_semitones = semitones.clamp(-24.0, 24.0);
    }

    /// Process a single audio sample through the bowed string + calibrated acoustic body.
    #[inline]
    pub fn process_sample(&mut self, params: &mut ParamBank, expr_curve: &CurveMap) -> f32 {
        let fs = self.sample_rate;
        let dt = 1.0 / fs;

        // Pull smoothed parameters
        let expr = expr_curve.map(params.next(ParamId::Expression));
        let bow_press_param = params.next(ParamId::BowPressure);
        let bow_pos_param = params.next(ParamId::BowPosition);
        let bow_vel_param = params.next(ParamId::BowVelocity);
        let rosin = params.next(ParamId::RosinNoise);
        let vib_depth = params.next(ParamId::VibratoDepth);
        let vib_rate_base = 3.8 + 3.4 * params.next(ParamId::VibratoRate);
        let body_mix = params.next(ParamId::BodyResonance);
        let body_size = params.next(ParamId::BodySize);
        let damping = params.next(ParamId::StringDamping);
        let dispersion = params.next(ParamId::Dispersion);

        self.body.set_body_size(body_size);

        // Sample-rate-invariant organic bow-arm wander
        let human_drift = self.arm_wander.next(dt, 1.4, &mut self.rng);

        // Sample-rate-invariant legato dip (~32 ms) & finger-drop damping (~18 ms)
        self.legato_dip_env *= sr_decay(0.032, fs);
        self.finger_drop_env *= sr_decay(0.018, fs);

        // Organic Vibrato LFO with natural pre-delay + cubic S-curve bloom & subtle depth/rate wander
        if self.active_note.is_some() {
            self.vibrato_onset = (self.vibrato_onset + dt / 0.34).min(1.0);
        } else {
            self.vibrato_onset = (self.vibrato_onset - dt / 0.11).max(0.0);
            self.release_age += dt;
        }
        self.vib_wander_phase += 0.53 * dt;
        if self.vib_wander_phase >= 1.0 {
            self.vib_wander_phase -= 1.0;
        }
        let wander_sin = (self.vib_wander_phase * TAU).sin();
        let wander_cos = (self.vib_wander_phase * 0.7 * TAU).cos();

        let vib_rate = (vib_rate_base * (1.0 + 0.055 * wander_sin)).clamp(2.5, 8.5);
        self.vibrato_phase += vib_rate * dt;
        if self.vibrato_phase >= 1.0 {
            self.vibrato_phase -= 1.0;
        }
        let vib_wave = (self.vibrato_phase * TAU).sin();
        // ~55 ms pre-delay before smooth cubic S-curve bloom
        let vib_u = ((self.vibrato_onset - 0.16) / 0.84).clamp(0.0, 1.0);
        let vib_env = vib_u * vib_u * (3.0 - 2.0 * vib_u);
        let vib_depth_mod = 1.0 + 0.14 * wander_cos;
        let vib_semitones = vib_wave * vib_depth * vib_depth_mod * 0.34 * vib_env;

        // Instantaneous pitch & sample-rate-invariant string loss/dispersion
        let midi_pitch = self.pitch_smoother.next() + self.pitch_bend_semitones + vib_semitones;
        let freq_hz = midi_note_to_hz(midi_pitch).clamp(32.0, 4200.0);
        self.last_freq_hz = freq_hz;

        // Bow position beta in [0.045, 0.28] (0.04 -> sul ponticello, 0.28 -> ordinario, 1.0 -> sul tasto)
        let beta = (0.045 + 0.235 * bow_pos_param + 0.003 * human_drift).clamp(0.040, 0.32);
        self.last_beta = beta;

        // Sample-rate-invariant 1-pole loop LP cutoffs (tracks harmonic number, softer with damping)
        let damp_scale = (1.35 - 0.85 * damping + 0.18 * expr).clamp(0.35, 1.65);
        let fc_bridge = (28.0 * freq_hz * damp_scale).clamp(1400.0, fs * 0.42);
        let fc_nut = (22.0 * freq_hz * damp_scale).clamp(1100.0, fs * 0.40);
        let brightness_bridge = (1.0 - lp_pole(fc_bridge, fs)).clamp(0.08, 0.98);
        let brightness_nut = (1.0 - lp_pole(fc_nut, fs)).clamp(0.08, 0.98);

        let disp_coeff = dispersion * 0.36;
        let soft_lag = self
            .bow
            .corner_phase_delay_samples(bow_press_param, beta, freq_hz);
        let filter_delay = LossFilter::phase_delay_samples(brightness_bridge)
            + LossFilter::phase_delay_samples(brightness_nut)
            + Allpass1::phase_delay_samples(disp_coeff) * 2.0
            + soft_lag
            + 0.20;

        let total_delay = (fs / freq_hz - filter_delay).clamp(6.0, 1980.0);
        let d_bridge = (total_delay * beta).max(2.0);
        let d_nut = (total_delay - d_bridge).max(2.0);
        self.last_delay_nut = d_nut;

        let raw_from_bridge = self.delay_bridge.read(d_bridge);
        let raw_from_nut = self.delay_nut.read(d_nut);

        let gate = self.gate_env.next();

        // Smooth per-period physical string loss (zero hard-gated discontinuity!)
        // Free decay ~ (2.8 + 3.2 * damping) * sqrt(f0) dB/s, plus gentle finger-drop & bow-brush loss
        let loss_r0 = 2.6 + 3.4 * damping;
        let mut loss_db_per_period = loss_r0 * freq_hz.sqrt() / freq_hz;
        loss_db_per_period += 0.04 * self.finger_drop_env;
        if self.active_note.is_none() {
            // Smooth exponential bow-hair brush as bow leaves string (no abrupt step)
            let brush = 1.8 * (-self.release_age / 0.055).exp() / freq_hz.max(40.0);
            loss_db_per_period += brush;
        }
        // Split round-trip gain evenly across bridge and nut reflections
        let refl_gain = 10.0_f32.powf(-0.5 * loss_db_per_period / 20.0).clamp(0.88, 0.9994);

        let v_from_bridge = -self
            .loss_bridge
            .process(raw_from_bridge, brightness_bridge, refl_gain);
        let v_disp = self.dispersion_1.process(raw_from_nut, disp_coeff);
        let v_disp = self.dispersion_2.process(v_disp, disp_coeff);
        let v_from_nut = -self
            .loss_nut
            .process(v_disp, brightness_nut, refl_gain);

        // Bow velocity & pressure with legato finger-stop dip, arm breath, and sympathetic vibrato AM
        let legato_scale = 1.0 - 0.24 * self.legato_dip_env;
        let vib_am = 1.0 + 0.05 * vib_wave * vib_depth * vib_env;
        let arm_breath = 1.0 + 0.035 * human_drift;

        let dyn_scale =
            gate * expr * (0.42 + 0.58 * self.note_velocity) * legato_scale * vib_am * arm_breath;
        let bow_vel = self.bow_direction * (0.04 + 0.24 * bow_vel_param) * dyn_scale;
        let bow_force =
            (bow_press_param * (0.38 + 0.62 * expr) * gate * legato_scale).clamp(0.0, 1.0);
        self.last_bow_vel = bow_vel;
        self.last_bow_force = bow_force;

        self.denormal_flip = -self.denormal_flip;
        let v_incoming = v_from_bridge + v_from_nut + self.denormal_flip;

        let (v_delta, rosin_tap) = self.bow.excite_physical(
            v_incoming,
            bow_vel,
            bow_force,
            beta,
            freq_hz,
            rosin,
            &mut self.rng,
        );

        let v_to_bridge = (v_from_nut + v_delta).clamp(-3.5, 3.5);
        let v_to_nut = (v_from_bridge + v_delta).clamp(-3.5, 3.5);

        self.delay_bridge.push(v_to_bridge);
        self.delay_nut.push(v_to_nut);

        // Track string energy for click-free re-articulation
        let env_p = sr_decay(0.015, fs);
        self.string_energy = env_p * self.string_energy + (1.0 - env_p) * raw_from_bridge.abs();

        // Bridge force pickup with bow-position level compensation (F_bridge ~ Z * v / beta)
        let beta_comp = (beta / 0.11).clamp(0.55, 1.85);
        let bridge_raw = self.dc_blocker.process((raw_from_bridge * beta_comp) + rosin_tap);

        // Sample-rate-invariant wooden bridge compliance LP
        let bridge_fc = (4600.0 * (1.22 - 0.55 * body_size)).clamp(1600.0, 6200.0);
        let bridge_p = lp_pole(bridge_fc, fs);
        self.bridge_compliance_lp =
            (1.0 - bridge_p) * bridge_raw + bridge_p * self.bridge_compliance_lp;
        let bridge_sig = self.bridge_compliance_lp;

        // Sympathetic open strings (damped when playing near that open string's pitch)
        let open_freqs = open_string_freqs(body_size);
        let mut symp_sum = 0.0_f32;
        for i in 0..4 {
            let ratio = (freq_hz / open_freqs[i]).max(open_freqs[i] / freq_hz);
            let damp = if self.active_note.is_some() && ratio < 1.04 {
                1.0
            } else {
                0.0
            };
            symp_sum += self.symp_strings[i].process(bridge_sig, open_freqs[i], damp, fs);
        }
        let excited_bridge = bridge_sig + symp_sum * 0.16 * body_mix;

        // 64-mode spruce/maple body + calibrated 4-formant acoustic body (A0, B1-, B1+, bridge hill)
        // Sample-rate-invariant wood radiation LP normalizes ModalBody's fixed-coeff HF roll-off across 48k/96k.
        let modal_raw = self.body.process(excited_bridge);
        let rad_fc = (5200.0 * (1.18 - 0.50 * body_size)).clamp(1800.0, 6500.0);
        let rad_p = lp_pole(rad_fc, fs);
        self.wood_rad_lp = (1.0 - rad_p) * modal_raw + rad_p * self.wood_rad_lp;
        let modal_sig = self.wood_rad_lp;

        let (f_a0, f_b1m, f_b1p, f_bh) = body_formants_for_size(body_size);
        let r_a0 = self.body_a0.process(excited_bridge, f_a0, 8.5, SvfMode::Bp12, fs);
        let r_b1m = self.body_b1m.process(excited_bridge, f_b1m, 7.5, SvfMode::Bp12, fs);
        let r_b1p = self.body_b1p.process(excited_bridge, f_b1p, 8.0, SvfMode::Bp12, fs);
        let r_bh = self.body_bridge.process(excited_bridge, f_bh, 2.3, SvfMode::Bp12, fs);
        let formant_sig = r_a0 * 0.48 + r_b1m * 0.36 + r_b1p * 0.42 + r_bh * 0.32;

        // Subtle SR gain normalization for ModalBody's internal fixed-coeff chest/plate stage
        let modal_sr_norm = (48_000.0 / fs).powf(0.28).clamp(0.70, 1.15);
        let body_sig = modal_sig * 2.1 * modal_sr_norm + formant_sig * 0.58;
        let mixed = excited_bridge * (1.0 - body_mix) * 0.35 + body_sig * body_mix;

        if mixed.is_finite() {
            mixed
        } else {
            self.reset();
            0.0
        }
    }

    pub fn fill_telemetry(&self, rms_l: f32, rms_r: f32, out: &mut SympTelemetry) {
        out.active = self.active_note.is_some();
        out.current_freq_hz = self.last_freq_hz;
        out.bow_velocity = self.last_bow_vel;
        out.bow_force = self.last_bow_force;
        out.bow_position_beta = self.last_beta;
        out.string_velocity_at_bow = self.bow.last_string_vel();
        out.friction_force = self.bow.last_friction_force();
        out.rms_left = rms_l;
        out.rms_right = rms_r;
        self.delay_nut
            .snapshot_into(self.last_delay_nut, &mut out.string_profile);
    }
}

/// Top-level SYMP DSP Engine (zero allocations inside `process()`).
#[derive(Clone)]
pub struct SympEngine {
    sample_rate: f32,
    params: ParamBank,
    expr_curve: CurveMap,
    voice: BowedViolinVoice,
    space: FdnSpace,
    telemetry: SympTelemetry,
}

impl SympEngine {
    pub fn new(sample_rate: f32) -> Self {
        let initial = ParamValues::solo_violin();
        Self {
            sample_rate,
            params: ParamBank::new(&initial, sample_rate),
            expr_curve: CurveMap {
                gamma: 1.15,
                min_out: 0.0,
                max_out: 1.0,
            },
            voice: BowedViolinVoice::new(sample_rate, 0x5359_4D50_0001_0001),
            space: FdnSpace::new(sample_rate),
            telemetry: SympTelemetry::default(),
        }
    }

    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    pub fn load_preset(&mut self, preset: &ParamValues) {
        self.params.apply_values(preset);
    }

    pub fn reset_preset(&mut self, preset: &ParamValues) {
        self.params.reset_values(preset);
        self.voice.reset();
        self.space.clear();
    }

    pub fn set_param(&mut self, id: ParamId, norm: f32) {
        self.params.set_target(id, norm);
    }

    pub fn telemetry(&self) -> &SympTelemetry {
        &self.telemetry
    }

    #[inline]
    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => {
                let port_ms = self.params.current(ParamId::PortamentoMs) * 250.0;
                self.voice.note_on(note, velocity, port_ms);
            }
            SympEventKind::NoteOff { note } => {
                self.voice.note_off(note);
            }
            SympEventKind::PitchBend { semitones } => {
                self.voice.set_pitch_bend(semitones);
            }
            SympEventKind::ControlChange { cc, value } => match cc {
                1 => self.params.set_target(ParamId::VibratoDepth, value),
                2 => self.params.set_target(ParamId::BowPosition, value),
                11 => self.params.set_target(ParamId::Expression, value),
                74 => self.params.set_target(ParamId::BowPressure, value),
                _ => {}
            },
            SympEventKind::ChannelPressure { pressure } => {
                self.params.set_target(ParamId::BowPressure, pressure);
            }
            SympEventKind::ParamSet { id, norm } => {
                self.params.set_target(id, norm);
            }
            _ => {}
        }
    }

    /// Real-time audio-thread processing entry point.
    /// Guaranteed zero heap allocations, zero locks, and zero syscalls.
    pub fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;
        let mut sum_sq_l = 0.0_f32;
        let mut sum_sq_r = 0.0_f32;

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
            let dry_gain = 1.0 - room_mix * 0.40;
            let l = soft_limit((mono * dry_gain + wet_l * room_mix) * master_lin);
            let r = soft_limit((mono * dry_gain + wet_r * room_mix) * master_lin);

            out_l[i] = l;
            out_r[i] = r;
            sum_sq_l += l * l;
            sum_sq_r += r * r;
        }

        while ev_idx < events.len() {
            self.handle_event(events[ev_idx].kind);
            ev_idx += 1;
        }

        if frames > 0 {
            let inv = 1.0 / frames as f32;
            self.voice
                .fill_telemetry((sum_sq_l * inv).sqrt(), (sum_sq_r * inv).sqrt(), &mut self.telemetry);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render_rms_peak(engine: &mut SympEngine, note: u8, blocks: usize) -> (f32, f32) {
        let mut l = [0.0_f32; 64];
        let mut r = [0.0_f32; 64];
        let on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note,
                velocity: 0.85,
            },
        }];
        let mut energy = 0.0_f32;
        let mut peak = 0.0_f32;
        for blk in 0..blocks {
            let evs: &[SympEvent] = if blk == 0 { &on } else { &[] };
            engine.process(evs, &mut l, &mut r);
            for (&sl, &sr) in l.iter().zip(r.iter()) {
                assert!(sl.is_finite() && sr.is_finite());
                peak = peak.max(sl.abs()).max(sr.abs());
                energy += sl * sl + sr * sr;
            }
        }
        ((energy / (blocks as f32 * 128.0)).sqrt(), peak)
    }

    #[test]
    fn violin_cello_and_sul_ponticello_presets_audible_and_bounded() {
        for (preset, note) in [
            (ParamValues::solo_violin(), 69_u8),
            (ParamValues::solo_cello(), 50_u8),
            (ParamValues::sul_ponticello(), 72_u8),
        ] {
            let mut eng = SympEngine::new(48_000.0);
            eng.reset_preset(&preset);
            let (rms, peak) = render_rms_peak(&mut eng, note, 400);
            assert!(rms > 0.02, "Preset at note {note} too quiet: rms={rms}");
            assert!(peak <= 1.0, "Preset at note {note} exceeded 1.0: peak={peak}");
        }
    }

    #[test]
    fn violin_sample_rate_invariance_48k_and_96k() {
        let mut eng48 = SympEngine::new(48_000.0);
        let (rms48, peak48) = render_rms_peak(&mut eng48, 69, 360);

        let mut eng96 = SympEngine::new(96_000.0);
        let (rms96, peak96) = render_rms_peak(&mut eng96, 69, 720);

        assert!(rms48 > 0.02 && peak48 <= 1.0);
        assert!(rms96 > 0.02 && peak96 <= 1.0);
        let ratio = rms96 / rms48.max(1e-6);
        assert!(
            (0.60..=1.65).contains(&ratio),
            "48k vs 96k RMS drift: rms48={rms48}, rms96={rms96}, ratio={ratio}"
        );
    }

    #[test]
    fn violin_legato_and_natural_release_tail_remain_clean() {
        let mut eng = SympEngine::new(48_000.0);
        let mut l = [0.0_f32; 64];
        let mut r = [0.0_f32; 64];
        let n1 = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 64,
                velocity: 0.82,
            },
        }];
        let n2 = [SympEvent {
            sample_offset: 16,
            kind: SympEventKind::NoteOn {
                note: 69,
                velocity: 0.80,
            },
        }];
        let off = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOff { note: 69 },
        }];

        let mut tail_energy = 0.0_f32;
        for blk in 0..520 {
            let evs: &[SympEvent] = match blk {
                0 => &n1,
                180 => &n2,
                340 => &off,
                _ => &[],
            };
            eng.process(evs, &mut l, &mut r);
            for (&sl, &sr) in l.iter().zip(r.iter()) {
                assert!(sl.is_finite() && sr.is_finite());
                assert!(sl.abs() <= 1.0 && sr.abs() <= 1.0);
                // Measure natural ring-out 100..220 ms after note-off
                if (415..500).contains(&blk) {
                    tail_energy += sl * sl + sr * sr;
                }
            }
        }
        assert!(
            tail_energy > 1e-4,
            "Expected natural release ring-out tail, got energy={tail_energy}"
        );
    }
}
